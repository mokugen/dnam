//! `Op-T v4` integration contracts (`ADR-0024`): per-quad `QuadCtrlRoute`, `m_tap` attention,
//! causal `M_series` & `alpha_sum_fb`, convex `M_fb(alpha, beta)`, bipolar `g_loop`, `±64 Hz` ramp,
//! `0.25` delay slew, 3-phase B-spline, quadrature AM, zero-DC `eta_even` shimmer, unitary
//! `freeze_ortho_mix`, crossbar latency invariance (`tau_ring_cb = tau_eff - D_os >= 5.0`), and
//! Core-only zero-alloc `set_render_mode`.

#![forbid(unsafe_code)]

use zerocopy::FromZeros;
use zerocopy::byteorder::little_endian::{F32, U16, U32};

use dnam_vm::bin::{
    Arena1FullDeltaWire, DNBN_FLAG_STEREO_OUT, DnamBinBuildInput, PIPE_CANONICAL_V4_SONA,
    SONA_META_SENSORY_QUAD, SONA_META_TRANSPORT_LFO, SONA_META_TRANSPORT_TAP_GAINS,
    TRANSPORT_FLAG_EXT_F32, encode_dnam_bin,
};
use dnam_vm::graph::oversample::RenderMode;
use dnam_vm::graph::transport::{
    PartitionedSchroederBank, QuadColdMeta, QuadColdRuntime, QuadCtrlRoute, QuadEffectiveTargets,
    QuadRingMut, TRANSPORT_INLINE_QUAD0_CAP, TransportExtRing, TransportModSlots,
    TransportQuadHotCompact, apply_transport_mod_slots, latch_quad_nonslew_targets,
};
use dnam_vm::math::TANK_DC_BLOCKER_48K_F32;
use dnam_vm::{DefaultMathBackend, SonaVm, Tier};

use super::helpers::{fp16_arr, fp16_val, le_f32};

fn make_passthrough_core_arena0(
    q0: dnam_vm::TransportQuadWire,
    opt_to_lr_q0: [[f32; 2]; 4],
    op_t_gain: f32,
) -> dnam_vm::Arena0LiteWire {
    let mut a0 = DnamBinBuildInput::default_arena0_lite();
    a0.crossbar.pipeline_flags = U32::new(PIPE_CANONICAL_V4_SONA);
    a0.crossbar.sona_meta_flags =
        U32::new(SONA_META_SENSORY_QUAD | SONA_META_TRANSPORT_LFO | SONA_META_TRANSPORT_TAP_GAINS);
    a0.crossbar.cell_desc.cell_flags = a0.crossbar.sona_meta_flags;
    a0.crossbar.crossbar_op_gains_fp16 = [fp16_val(0.0), fp16_val(op_t_gain)];
    for (k, &[wl, wr]) in opt_to_lr_q0.iter().enumerate() {
        a0.control_bus_lite.rho_head_and_ctrl_tail[24 + k * 2] = F32::new(wl);
        a0.control_bus_lite.rho_head_and_ctrl_tail[24 + k * 2 + 1] = F32::new(wr);
    }
    a0.core_quads[0].g0_fp16 = fp16_arr([1.0; 4]);
    a0.core_quads[0].g_inf_fp16 = fp16_arr([1.0; 4]);
    a0.core_quads[0].c_u_fp16 = fp16_arr([1.0, 0.0, 0.0, 0.0]);
    a0.core_quads[0].out_gain_fp16 = fp16_arr([1.0, 0.0, 0.0, 0.0]);
    a0.core_quads[0].in_mid_weight_fp16 = fp16_arr([1.0, 0.0, 0.0, 0.0]);
    a0.core_quads[0].lin_mix_fp16 = fp16_arr([1.0, 0.0, 0.0, 0.0]);
    a0.linear_readout_lite.direct_s2_u_gain = [F32::new(1.0), F32::new(1.0)];
    a0.transport_lite = q0;
    a0
}

fn encode_v4_two_quad_bin(
    q0: dnam_vm::TransportQuadWire,
    q1: dnam_vm::TransportQuadWire,
    opt_to_lr_q0: [[f32; 2]; 4],
    op_t_gain: f32,
) -> Vec<u8> {
    let mut a0 = make_passthrough_core_arena0(q0, opt_to_lr_q0, op_t_gain);
    a0.crossbar.cell_desc.tier_flags = U16::new(0x0003);
    let mut a1 = Arena1FullDeltaWire::new_zeroed();
    a1.transport_full = q1;
    for (k, &[wl, wr]) in opt_to_lr_q0.iter().enumerate() {
        a1.crossbar_full.opt_to_lr_fp16[k] = [fp16_val(wl), fp16_val(wr)];
    }
    // Full tier ro_gains live at w_ro_and_mods_fp16[24 * 12..24 * 12 + 8]; indices 4,5 = direct_s2_u_gain.
    a1.linear_readout_full.w_ro_and_mods_fp16[288 + 4] = fp16_val(1.0);
    a1.linear_readout_full.w_ro_and_mods_fp16[288 + 5] = fp16_val(1.0);
    for q in 0..2 {
        a1.core_quads[q].g0_fp16 = fp16_arr([1.0; 4]);
        a1.core_quads[q].g_inf_fp16 = fp16_arr([1.0; 4]);
    }
    encode_dnam_bin(&DnamBinBuildInput {
        reference_sample_rate_hz: 48_000,
        header_flags: DNBN_FLAG_STEREO_OUT,
        ext_ring_pow2_frames: 9,
        ext_ring_lines: 8,
        ext_ring_format: 1,
        declared_max_delay_48k: 256,
        dc_blocker_pole_5hz: TANK_DC_BLOCKER_48K_F32,
        tail_time_ms: 0.0,
        ro_pole_48k: 0.0,
        switch_xfade_samples: 0,
        content_hash_prefix: [0; 8],
        controls: &[],
        cp1_overflow: &[],
        tsyn: &[],
        cext: None,
        arena0: &a0,
        arena1: Some(&a1),
        arena2: None,
        arena3: None,
    })
    .expect("encode v4 2-quad fixture")
}

/// verify[dsp.op-t.routing.per-quad-and-series]
#[test]
fn test_op_t_v4_crossbar_latency_invariance_set_render_mode_and_series_routing() {
    // 1. Crossbar latency invariance: serialized tau_eff = 48.0 gives exact 48-sample round-trip
    // peak across Live (D_os=7) and Master (D_os=37) at 48 kHz, and 192-sample round-trip at
    // 192 kHz Master (D_os=31).
    let mut q_cb = dnam_vm::TransportQuadWire::new_zeroed();
    q_cb.delay_samples = le_f32([48.0, 56.0, 64.0, 72.0]);
    q_cb.r_dc = F32::new(0.9999);
    q_cb.input_gains_fp16 = fp16_arr([1.0, 0.0, 0.0, 0.0]);
    q_cb.m_tap_fp16 = fp16_arr([1.0; 4]);
    q_cb.m_fb_alpha_fp16 = fp16_val(1.0);
    q_cb.sigma_knee_fp16 = fp16_val(4.0);
    q_cb.flags = TRANSPORT_FLAG_EXT_F32;

    let bin_cb = encode_v4_two_quad_bin(
        q_cb,
        q_cb,
        [[0.5, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]],
        1.0,
    );
    let run_cb_peak = |rate: f32, mode: RenderMode, len: usize| -> usize {
        let mut vm =
            SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(&bin_cb, Tier::Lite, rate).unwrap();
        vm.set_render_mode(mode).unwrap();
        let d_os = vm.get_latency_samples();
        let mut out_l = vec![0.0_f32; len];
        for (i, dst) in out_l.iter_mut().enumerate() {
            let x = if i == 0 { 0.5 } else { 0.0 };
            *dst = vm.step_frame(x, 0.0).unwrap().0;
        }
        // First pass passes Core (+D_os); second pass loops via crossbar (+tau_eff) at D_os + 48.
        let search_start = d_os + 16;
        out_l[search_start..]
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.abs().total_cmp(&b.abs()))
            .map(|(off, _)| (search_start + off) - d_os)
            .unwrap()
    };

    let lag_live_48 = run_cb_peak(48_000.0, RenderMode::Live, 128);
    let lag_master_48 = run_cb_peak(48_000.0, RenderMode::Master, 128);
    let lag_master_192 = run_cb_peak(192_000.0, RenderMode::Master, 320);
    assert_eq!(lag_live_48, 48, "Live 48k crossbar lag");
    assert_eq!(lag_master_48, 48, "Master 48k crossbar lag must match Live");
    assert_eq!(
        lag_master_192, 192,
        "Master 192k crossbar lag scales 4x cleanly"
    );

    // 2. Core-only set_render_mode preserves perimeter Op-T ring/runtime while switching D_os.
    let mut q_wet = dnam_vm::TransportQuadWire::new_zeroed();
    q_wet.delay_samples = le_f32([48.0, 56.0, 64.0, 72.0]);
    q_wet.g_loop = F32::new(0.75);
    q_wet.r_dc = F32::new(0.999);
    q_wet.input_gains_fp16 = fp16_arr([1.0, 0.0, 0.0, 0.0]);
    q_wet.wet_tap_l_fp16 = fp16_arr([0.5, 0.0, 0.0, 0.0]);
    q_wet.m_tap_fp16 = fp16_arr([1.0; 4]);
    q_wet.m_fb_alpha_fp16 = fp16_val(1.0);
    q_wet.sigma_knee_fp16 = fp16_val(4.0);
    q_wet.flags = TRANSPORT_FLAG_EXT_F32;

    let mut q1_series = dnam_vm::TransportQuadWire::new_zeroed();
    q1_series.delay_samples = le_f32([10.0, 14.0, 18.0, 22.0]);
    q1_series.r_dc = F32::new(0.999);
    q1_series.input_gains_fp16 = fp16_arr([1.0, 0.0, 0.0, 0.0]);
    q1_series.wet_tap_r_fp16 = fp16_arr([0.8, 0.0, 0.0, 0.0]);
    q1_series.m_tap_fp16 = fp16_arr([1.0; 4]);
    q1_series.m_fb_alpha_fp16 = fp16_val(1.0);
    q1_series.m_series_fp16[0] = fp16_val(0.6); // M_series[dst=1][src=0] = 0.6
    q1_series.sigma_knee_fp16 = fp16_val(4.0);
    q1_series.flags = TRANSPORT_FLAG_EXT_F32;

    let bin_series = encode_v4_two_quad_bin(q_wet, q1_series, [[0.0; 2]; 4], 0.0);
    let mut vm_sw =
        SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(&bin_series, Tier::Full, 48_000.0)
            .unwrap();
    for i in 0..80 {
        let x = if i < 16 { 0.4 } else { 0.0 };
        let _ = vm_sw.step_frame(x, 0.0).unwrap();
    }
    let wr_before = vm_sw.slab().lite.transport_quad0.write_ptr;
    let d_curr_before = vm_sw.slab().cold().transport_quad_runtime[0].d_curr;
    assert_eq!(vm_sw.get_latency_samples(), 7);
    vm_sw.set_render_mode(RenderMode::Master).unwrap();
    assert_eq!(vm_sw.get_latency_samples(), 37);
    assert_eq!(vm_sw.slab().lite.transport_quad0.write_ptr, wr_before);
    assert_eq!(
        vm_sw.slab().cold().transport_quad_runtime[0].d_curr,
        d_curr_before
    );
    let (_, wet_after_switch) = {
        let _ = vm_sw.step_frame(0.0, 0.0).unwrap();
        vm_sw.last_wdw_partition()
    };
    assert!(
        wet_after_switch[0].abs() > 1.0e-3 && wet_after_switch[1].abs() > 1.0e-3,
        "M_series q0 -> q1 and perimeter wet tail must survive set_render_mode: {wet_after_switch:?}"
    );

    // 3. Per-tap soft-attention m_tap and QuadCtrlRoute independent per-quad modulation.
    let mut rt0 = QuadColdRuntime::default();
    let mut rt1 = QuadColdRuntime::default();
    let (h0, m0) = dnam_vm::TransportQuadHotCompact::from_wire(
        &q_wet,
        &dnam_vm::QuadHydrateConfig {
            quad_idx: 0,
            fs_vm: 48_000.0,
            rho_vm: 1.0,
            declared_max_delay_48k: 256,
            ext_ring_pow2_frames: 9,
            dc_blocker_pole_5hz: TANK_DC_BLOCKER_48K_F32,
        },
    )
    .unwrap();
    rt0.init_from_quad_and_meta(&h0, &m0);
    rt1.init_from_quad_and_meta(&h0, &m0);
    let mut q_a = h0;
    let mut q_b = h0;
    let mut e_a = QuadEffectiveTargets::from_quad_and_meta(&q_a, &m0);
    let mut e_b = QuadEffectiveTargets::from_quad_and_meta(&q_b, &m0);
    let slots = TransportModSlots::default();
    let r_a = QuadCtrlRoute::from_op_t_q4([1.0, -0.5, 0.2, 0.0]);
    let r_b = QuadCtrlRoute::from_op_t_q4([-1.0, 0.1, 0.0, 0.0]);
    latch_quad_nonslew_targets(
        &mut q_a,
        &m0,
        &slots,
        &r_a,
        (None, None),
        &mut e_a,
        &mut rt0,
    );
    latch_quad_nonslew_targets(
        &mut q_b,
        &m0,
        &slots,
        &r_b,
        (None, None),
        &mut e_b,
        &mut rt1,
    );
    assert!((e_a.delay_scale_pow2 - 2.0).abs() < 1.0e-6);
    assert!((e_b.delay_scale_pow2 - 0.5).abs() < 1.0e-6);
    assert!((q_a.g_loop - 0.25).abs() < 1.0e-6);
    assert!((q_b.g_loop - 0.85).abs() < 1.0e-6);
}

/// verify[dsp.op-t.loop.convex-shimmer-freeze]
#[test]
fn test_op_t_v4_convex_mfb_bipolar_gloop_shimmer_am_bspline_freeze_and_0ulp_parity() {
    // Construct a full v4 Ultra-style 2-quad wire exercising bipolar g_loop, M_fb(alpha, beta),
    // eta_even shimmer, alpha_sum_fb, +/-64 Hz ramp, 3-phase B-spline, quadrature AM,
    // lfo_rate_ratio, freeze_ortho_mix, and mixed crossbar + self-FB dual reads.
    let mut q0 = dnam_vm::TransportQuadWire::new_zeroed();
    q0.delay_samples = le_f32([48.0, 56.0, 64.0, 72.0]);
    q0.ramp_spans_samples = le_f32([8.0, 8.0, 8.0, 0.0]);
    q0.ramp_phase_off_q16 = [0, 0x5555, 0xAAAB, 0].map(U16::new);
    q0.g_loop = F32::new(-0.82); // Bipolar negative feedback.
    q0.r_dc = F32::new(0.999);
    q0.damp_pole = F32::new(0.15);
    q0.lfo_rate_hz = F32::new(5.0);
    q0.ramp_rate_hz = F32::new(48.0); // > 16 Hz, within [-64, +64] Hz.
    q0.lfo_depths_fp16 = fp16_arr([2.0, 1.5, 1.0, 0.5]);
    q0.input_gains_fp16 = fp16_arr([0.8, 0.6, 0.4, 0.2]);
    q0.wet_tap_l_fp16 = fp16_arr([0.5, 0.25, 0.25, 0.0]);
    q0.wet_tap_r_fp16 = fp16_arr([0.0, 0.25, 0.25, 0.5]);
    q0.sigma_knee_fp16 = fp16_val(4.0);
    q0.window_depth_fp16 = fp16_val(1.0);
    q0.lfo_rate_ratio_fp16 = fp16_arr([1.0, 1.5, 2.0, 0.75]);
    q0.m_tap_fp16 = fp16_arr([1.0, 0.5, 0.5, 0.25]);
    q0.m_fb_alpha_fp16 = fp16_val(0.35);
    q0.m_fb_beta_fp16 = fp16_val(0.8);
    q0.am_depth_fp16 = fp16_val(0.45);
    q0.eta_even_fp16 = fp16_val(0.25);
    q0.alpha_sum_fb_fp16 = fp16_val(0.3);
    q0.freeze_ortho_mix_fp16 = fp16_val(0.6);
    q0.flags = TRANSPORT_FLAG_EXT_F32;

    let mut q1 = q0;
    q1.m_series_fp16[0] = fp16_val(0.4);
    q1.freeze_mix_fp16 = fp16_val(1.0); // Full unitary freeze with freeze_ortho_mix = 0.6!

    let bin = encode_v4_two_quad_bin(
        q0,
        q1,
        [[0.2, -0.1], [0.1, 0.2], [0.0, 0.0], [0.0, 0.0]],
        0.5,
    );
    let mut vm_blk =
        SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(&bin, Tier::Full, 48_000.0).unwrap();
    let mut vm_stp =
        SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(&bin, Tier::Full, 48_000.0).unwrap();
    assert!(vm_blk.slab().cold().transport_quad_meta[0].use_bspline_window);

    // 0-ULP block(4) + block(16) vs step_frame parity across Live & Master.
    let n = 128_usize;
    let in_l: Vec<f32> = (0..n).map(|i| 0.35 * ((i as f32) * 0.17).sin()).collect();
    let in_r: Vec<f32> = (0..n).map(|i| -0.3 * ((i as f32) * 0.23).cos()).collect();
    let (mut bl, mut br) = (vec![0.0_f32; n], vec![0.0_f32; n]);
    vm_blk
        .process_block(&in_l[..16], &in_r[..16], &mut bl[..16], &mut br[..16])
        .unwrap();
    vm_blk
        .process_block(
            &in_l[16..20],
            &in_r[16..20],
            &mut bl[16..20],
            &mut br[16..20],
        )
        .unwrap();
    vm_blk.set_render_mode(RenderMode::Master).unwrap();
    vm_blk
        .process_block(&in_l[20..], &in_r[20..], &mut bl[20..], &mut br[20..])
        .unwrap();
    for i in 0..n {
        if i == 20 {
            vm_stp.set_render_mode(RenderMode::Master).unwrap();
        }
        let (sl, sr) = vm_stp.step_frame(in_l[i], in_r[i]).unwrap();
        assert_eq!(bl[i].to_bits(), sl.to_bits(), "0-ULP L mismatch at {i}");
        assert_eq!(br[i].to_bits(), sr.to_bits(), "0-ULP R mismatch at {i}");
    }
    assert!(bl.iter().all(|v| v.is_finite()) && br.iter().all(|v| v.is_finite()));
    let max_out = bl
        .iter()
        .chain(br.iter())
        .map(|v| v.abs())
        .fold(0.0_f32, f32::max);
    assert!(max_out > 1.0e-3, "v4 Full VM produced silent output");

    // Bipolar negative g_loop flips consecutive echo polarity on pure negative-FB quad.
    let mut q_neg = dnam_vm::TransportQuadWire::new_zeroed();
    q_neg.delay_samples = le_f32([16.0; 4]);
    q_neg.g_loop = F32::new(-0.8);
    q_neg.r_dc = F32::new(0.9999);
    q_neg.input_gains_fp16 = fp16_arr([1.0, 0.0, 0.0, 0.0]);
    q_neg.wet_tap_l_fp16 = fp16_arr([1.0, 0.0, 0.0, 0.0]);
    q_neg.m_tap_fp16 = fp16_arr([1.0; 4]);
    q_neg.m_fb_alpha_fp16 = fp16_val(0.0); // identity SO(4) with beta=0 so sign flips purely via g_loop
    q_neg.sigma_knee_fp16 = fp16_val(4.0);
    q_neg.flags = TRANSPORT_FLAG_EXT_F32;
    let bin_neg = encode_v4_two_quad_bin(q_neg, q_neg, [[0.0; 2]; 4], 0.0);
    let mut vm_neg =
        SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(&bin_neg, Tier::Lite, 48_000.0).unwrap();
    let mut wet_hist = Vec::with_capacity(64);
    for i in 0..64 {
        let x = if i == 0 { 0.25 } else { 0.0 };
        let _ = vm_neg.step_frame(x, 0.0).unwrap();
        wet_hist.push(vm_neg.last_wdw_partition().1[0]);
    }
    // First echo at n=16+7(D_os)-? Wait: direct_s2 arrives at Core latency D_os=7, written at 7, read 16 samples later at 23 (+), second echo at 39 (-).
    assert!(
        wet_hist[23] > 0.05 && wet_hist[39] < -0.02,
        "bipolar g_loop must invert echo sign: e1={}, e2={}",
        wet_hist[23],
        wet_hist[39]
    );
}

#[test]
fn test_op_t_v4_pure_crossbar_unitary_freeze_period_invariance_and_0ulp_parity() {
    let run_period = |rate: f32, mode: RenderMode, expected_period: usize, mu_freeze: f32| {
        let mut q_frz = dnam_vm::TransportQuadWire::new_zeroed();
        q_frz.delay_samples = le_f32([48.0, 56.0, 64.0, 72.0]);
        q_frz.g_loop = F32::new(0.0);
        q_frz.r_dc = F32::new(0.9999);
        q_frz.input_gains_fp16 = fp16_arr([1.0, 0.0, 0.0, 0.0]);
        q_frz.wet_tap_l_fp16 = fp16_arr([0.0; 4]);
        q_frz.wet_tap_r_fp16 = fp16_arr([0.0; 4]);
        q_frz.m_tap_fp16 = fp16_arr([1.0; 4]);
        q_frz.m_fb_alpha_fp16 = fp16_val(1.0);
        q_frz.sigma_knee_fp16 = fp16_val(4.0);
        // Start at 0.0 for full unitary freeze (1.0) so the t=0 impulse enters the ring at t=d_os
        // before engaging unitary freeze at t=40 (< 48); partial freeze (0.5) is active from t=0.
        q_frz.freeze_mix_fp16 = fp16_val(if mu_freeze >= 1.0 { 0.0 } else { mu_freeze });
        q_frz.freeze_ortho_mix_fp16 = fp16_val(0.5);
        q_frz.flags = TRANSPORT_FLAG_EXT_F32;

        let a0 = make_passthrough_core_arena0(
            q_frz,
            [[0.5, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]],
            1.0,
        );
        let bin = encode_dnam_bin(&DnamBinBuildInput {
            reference_sample_rate_hz: 48_000,
            header_flags: DNBN_FLAG_STEREO_OUT,
            ext_ring_pow2_frames: 9,
            ext_ring_lines: 4,
            ext_ring_format: 1,
            declared_max_delay_48k: 256,
            dc_blocker_pole_5hz: TANK_DC_BLOCKER_48K_F32,
            tail_time_ms: 0.0,
            ro_pole_48k: 0.0,
            switch_xfade_samples: 0,
            content_hash_prefix: [0; 8],
            controls: &[],
            cp1_overflow: &[],
            tsyn: &[],
            cext: None,
            arena0: &a0,
            arena1: None,
            arena2: None,
            arena3: None,
        })
        .expect("encode pure-crossbar freeze fixture");

        let len = expected_period * 5 + 64;
        let mut vm_s =
            SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(&bin, Tier::Lite, rate).unwrap();
        let mut vm_b =
            SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(&bin, Tier::Lite, rate).unwrap();
        vm_s.set_render_mode(mode).unwrap();
        vm_b.set_render_mode(mode).unwrap();
        let d_os = vm_s.get_latency_samples();

        let mut in_l = vec![0.0_f32; len];
        let in_r = vec![0.0_f32; len];
        in_l[0] = 0.5;
        let (mut out_s_l, mut out_s_r) = (vec![0.0_f32; len], vec![0.0_f32; len]);
        let (mut out_b_l, mut out_b_r) = (vec![0.0_f32; len], vec![0.0_f32; len]);
        let engage_freeze_at = 40_usize;
        for i in 0..engage_freeze_at {
            let (sl, sr) = vm_s.step_frame(in_l[i], in_r[i]).unwrap();
            out_s_l[i] = sl;
            out_s_r[i] = sr;
        }
        vm_b.process_block(
            &in_l[..engage_freeze_at],
            &in_r[..engage_freeze_at],
            &mut out_b_l[..engage_freeze_at],
            &mut out_b_r[..engage_freeze_at],
        )
        .unwrap();
        if mu_freeze >= 1.0 {
            for vm in [&mut vm_s, &mut vm_b] {
                let slab = vm.slab_mut();
                let mut quad_q0 = [slab.lite.transport_quad0];
                let cold = slab.cold.as_mut_slice();
                apply_transport_mod_slots(
                    &mut quad_q0,
                    &cold[0].transport_quad_meta[..1],
                    1,
                    &TransportModSlots {
                        op_t_freeze_mix_delta: 1.0,
                        ..Default::default()
                    },
                    &[],
                    (&mut cold[0].transport_ext, &mut cold[0].transport_schroeder),
                    (
                        &mut cold[0].transport_quad_eff[..1],
                        &mut cold[0].transport_quad_runtime[..1],
                    ),
                );
                slab.lite.transport_quad0 = quad_q0[0];
            }
        }
        for i in engage_freeze_at..len {
            let (sl, sr) = vm_s.step_frame(in_l[i], in_r[i]).unwrap();
            out_s_l[i] = sl;
            out_s_r[i] = sr;
        }
        vm_b.process_block(
            &in_l[engage_freeze_at..],
            &in_r[engage_freeze_at..],
            &mut out_b_l[engage_freeze_at..],
            &mut out_b_r[engage_freeze_at..],
        )
        .unwrap();
        for i in 0..len {
            assert_eq!(
                out_b_l[i].to_bits(),
                out_s_l[i].to_bits(),
                "0-ULP L mismatch at {i} ({rate} Hz {mode:?})"
            );
            assert_eq!(
                out_b_r[i].to_bits(),
                out_s_r[i].to_bits(),
                "0-ULP R mismatch at {i} ({rate} Hz {mode:?})"
            );
        }
        assert!(
            (vm_s.slab().cold().transport_quad_eff[0].mu_freeze - mu_freeze).abs() < 1.0e-5,
            "mu_freeze mismatch"
        );
        let base_t = d_os;
        let find_peak = |lo: usize, hi: usize| -> usize {
            out_s_l[lo..hi]
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| a.abs().total_cmp(&b.abs()))
                .map(|(off, _)| lo + off)
                .unwrap()
        };
        let p1 = find_peak(
            base_t + expected_period / 2,
            base_t + expected_period + expected_period / 2,
        );
        let p2 = find_peak(
            p1 + expected_period / 2,
            p1 + expected_period + expected_period / 2,
        );
        assert_eq!(p1 - base_t, expected_period, "first crossbar echo lag");
        assert_eq!(
            p2 - p1,
            expected_period,
            "freeze recirculation period ({rate} Hz {mode:?} mu={mu_freeze})"
        );
    };

    run_period(48_000.0, RenderMode::Live, 48, 1.0);
    run_period(48_000.0, RenderMode::Master, 48, 1.0);
    run_period(192_000.0, RenderMode::Live, 192, 1.0);
    run_period(192_000.0, RenderMode::Master, 192, 1.0);
    run_period(48_000.0, RenderMode::Live, 48, 0.5);
    run_period(48_000.0, RenderMode::Master, 48, 0.5);

    // Also verify stage_targets[16] = 1.0 via TransportModSlots triggers dual-read period = 48.
    let mut q_slot16 = dnam_vm::TransportQuadWire::new_zeroed();
    q_slot16.delay_samples = le_f32([48.0, 56.0, 64.0, 72.0]);
    q_slot16.r_dc = F32::new(0.9999);
    q_slot16.input_gains_fp16 = fp16_arr([1.0, 0.0, 0.0, 0.0]);
    q_slot16.m_tap_fp16 = fp16_arr([1.0; 4]);
    q_slot16.m_fb_alpha_fp16 = fp16_val(1.0);
    q_slot16.sigma_knee_fp16 = fp16_val(4.0);
    q_slot16.freeze_ortho_mix_fp16 = fp16_val(0.5);
    q_slot16.flags = TRANSPORT_FLAG_EXT_F32;
    let cfg = dnam_vm::QuadHydrateConfig {
        quad_idx: 0,
        fs_vm: 48_000.0,
        rho_vm: 1.0,
        declared_max_delay_48k: 128,
        ext_ring_pow2_frames: 7,
        dc_blocker_pole_5hz: TANK_DC_BLOCKER_48K_F32,
    };
    for d_os in [7.0_f32, 37.0] {
        let (mut q, mut m) = TransportQuadHotCompact::from_wire(&q_slot16, &cfg).unwrap();
        m.cb_tap_mask = 0x01;
        m.d_os = d_os;
        m.d_os_tap = [d_os, 0.0, 0.0, 0.0];
        let mut quads = [q];
        let metas = [m];
        let mut effs = [QuadEffectiveTargets::from_quad_and_meta(&q, &m)];
        let mut rts = [QuadColdRuntime::default()];
        rts[0].init_from_quad_and_meta(&q, &m);
        let mut ring_buf = vec![0.0_f32; 128 * 4];
        let mut ext_rings =
            [
                TransportExtRing::from_f32_buf(
                    dnam_vm::types::ColdBuf::borrowed(&mut ring_buf),
                    128,
                )
                .unwrap(),
            ];
        let mut cb_hits = Vec::new();
        for i in 0..160 {
            if i == 1 {
                quads[0] = q;
                apply_transport_mod_slots(
                    &mut quads,
                    &metas,
                    1,
                    &TransportModSlots {
                        op_t_freeze_mix_delta: 1.0,
                        ..Default::default()
                    },
                    &[],
                    (&mut ext_rings, &mut []),
                    (&mut effs, &mut rts),
                );
                q = quads[0];
            }
            let top = q.step_top_of_frame_read::<DefaultMathBackend>(
                QuadRingMut::Ext(&mut ext_rings[0]),
                None,
                &effs[0],
                &mut rts[0],
            );
            if top.cb_v_read[0].abs() > 0.05 {
                cb_hits.push(i);
            }
            let x = if i == 0 { 0.5 } else { 0.0 };
            let _ = q.step_end_of_frame_write::<DefaultMathBackend>(
                QuadRingMut::Ext(&mut ext_rings[0]),
                &effs[0],
                top.as_top_read(),
                (x, 0.0),
                (0.0, 0.0),
                &mut rts[0],
            );
        }
        assert_eq!(cb_hits[0], 48 - (d_os as usize));
        assert_eq!(cb_hits[1] - cb_hits[0], 48, "slot16 period d_os={d_os}");
    }
}

#[test]
fn test_op_t_v4_cb_v_read_schroeder_consistency_across_gloop_and_sample_rates() {
    let make_sch_bin = |g_loop: f32, allpass_delays: [u8; 4]| {
        let mut q = dnam_vm::TransportQuadWire::new_zeroed();
        q.delay_samples = le_f32([48.0, 56.0, 64.0, 72.0]);
        q.g_loop = F32::new(g_loop);
        q.r_dc = F32::new(0.9999);
        q.input_gains_fp16 = fp16_arr([1.0, 0.0, 0.0, 0.0]);
        q.m_tap_fp16 = fp16_arr([1.0; 4]);
        q.m_fb_alpha_fp16 = fp16_val(1.0);
        q.sigma_knee_fp16 = fp16_val(4.0);
        q.scat_psi_fp16 = fp16_val(0.6);
        q.allpass_delays = allpass_delays;
        q.allpass_g_fp16 = fp16_arr([0.6, -0.5, 0.4, -0.3]);
        q.flags = TRANSPORT_FLAG_EXT_F32;
        encode_v4_two_quad_bin(q, q, [[0.5, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]], 1.0)
    };

    let bin_pure = make_sch_bin(0.0, [11, 17, 23, 31]);
    let bin_mixed = make_sch_bin(0.01, [11, 17, 23, 31]);
    for mode in [RenderMode::Live, RenderMode::Master] {
        for rate in [48_000.0, 192_000.0, 384_000.0] {
            let mut vm_pure =
                SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(&bin_pure, Tier::Lite, rate)
                    .unwrap();
            let mut vm_mix =
                SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(&bin_mixed, Tier::Lite, rate)
                    .unwrap();
            let mut vm_pure_blk =
                SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(&bin_pure, Tier::Lite, rate)
                    .unwrap();
            vm_pure.set_render_mode(mode).unwrap();
            vm_mix.set_render_mode(mode).unwrap();
            vm_pure_blk.set_render_mode(mode).unwrap();
            let d_os = vm_pure.get_latency_samples();
            let scale = ((rate / 48_000.0).round() as usize).max(1);
            let pre_fb_frames = d_os + 48 * scale + 2;
            let mut in_l = vec![0.0_f32; pre_fb_frames];
            let in_r = vec![0.0_f32; pre_fb_frames];
            in_l[0] = 0.5;
            let (mut bl, mut br) = (vec![0.0_f32; pre_fb_frames], vec![0.0_f32; pre_fb_frames]);
            vm_pure_blk
                .process_block(&in_l, &in_r, &mut bl, &mut br)
                .unwrap();
            let mut max_echo = 0.0_f32;
            for i in 0..pre_fb_frames {
                let (pl, pr) = vm_pure.step_frame(in_l[i], in_r[i]).unwrap();
                let (ml, mr) = vm_mix.step_frame(in_l[i], in_r[i]).unwrap();
                assert_eq!(pl.to_bits(), bl[i].to_bits(), "0-ULP chunk4 parity L@{i}");
                assert_eq!(pr.to_bits(), br[i].to_bits(), "0-ULP chunk4 parity R@{i}");
                assert_eq!(
                    pl.to_bits(),
                    ml.to_bits(),
                    "crossbar L divergence g_loop=0 vs 0.01 at {rate} Hz {mode:?} frame {i}"
                );
                assert_eq!(
                    pr.to_bits(),
                    mr.to_bits(),
                    "crossbar R divergence g_loop=0 vs 0.01 at {rate} Hz {mode:?} frame {i}"
                );
                if i >= 40 * scale {
                    max_echo = max_echo.max(pl.abs());
                }
            }
            assert!(max_echo > 0.05, "crossbar echo must arrive before loop FB");
        }
    }

    // Verify QuadTopRead::cb_v_read applies identical memoryless SO(4) scattering across
    // <= 192 kHz (d_os > 0) and 384 kHz (d_os == 0) regardless of need_dual or Schroeder delays.
    let run_cb_seq = |d_os: f32, g_loop: f32, ap_delays: [u8; 4]| -> Vec<[f32; 4]> {
        let mut ap_wire = dnam_vm::TransportQuadWire::new_zeroed();
        ap_wire.allpass_delays = ap_delays;
        ap_wire.allpass_g_fp16 = fp16_arr([0.6, -0.5, 0.4, -0.3]);
        let mut ap_buf = vec![0.0_f32; 256];
        let mut ap = PartitionedSchroederBank::from_slice(&mut ap_buf, &ap_wire, 1.0).unwrap();
        let mut ring = [[0_u16; 4]; TRANSPORT_INLINE_QUAD0_CAP];
        let mut quad = TransportQuadHotCompact {
            delay_samples: [24.0, 28.0, 32.0, 36.0],
            g_loop,
            ..Default::default()
        };
        let meta = QuadColdMeta {
            base_g_loop: g_loop,
            base_scat_psi: 0.6,
            cb_tap_mask: 0x0F,
            d_os,
            d_os_tap: [d_os; 4],
            ..Default::default()
        };
        let mut eff = QuadEffectiveTargets::from_quad_and_meta(&quad, &meta);
        eff.input_gains_eff = [1.0, 0.0, 0.0, 0.0];
        let mut rt = QuadColdRuntime::default();
        rt.init_from_quad_and_meta(&quad, &meta);
        let mut out = Vec::with_capacity(40);
        for i in 0..40 {
            let top = quad.step_top_of_frame_read::<DefaultMathBackend>(
                QuadRingMut::Inline(&mut ring),
                Some(&mut ap),
                &eff,
                &mut rt,
            );
            out.push(top.cb_v_read);
            let x = if i == 0 { 0.5 } else { 0.0 };
            let _ = quad.step_end_of_frame_write::<DefaultMathBackend>(
                QuadRingMut::Inline(&mut ring),
                &eff,
                top.as_top_read(),
                (x, 0.0),
                (0.0, 0.0),
                &mut rt,
            );
        }
        out
    };
    let cb_48_pure_ap = run_cb_seq(7.0, 0.0, [11, 17, 23, 31]);
    let cb_48_pure_no_ap = run_cb_seq(7.0, 0.0, [0; 4]);
    let cb_384_pure_ap = run_cb_seq(0.0, 0.0, [11, 17, 23, 31]);
    let cb_384_mix_ap = run_cb_seq(0.0, 0.01, [11, 17, 23, 31]);
    assert_eq!(cb_48_pure_ap, cb_48_pure_no_ap);
    assert_eq!(&cb_384_pure_ap[..25], &cb_384_mix_ap[..25]);
    assert_eq!(cb_384_pure_ap, run_cb_seq(0.0, 0.0, [0; 4]));
}
