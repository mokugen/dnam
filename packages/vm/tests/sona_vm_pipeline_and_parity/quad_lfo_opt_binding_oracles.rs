//! Unified Quad-LFO & `Op-T` Lane-Binding Oracles & Contracts (`ADR-0028`):
//! - Unified Quad-LFO `ControlBus` bank, Log-`u8` inertia LUT across `44.1..192 kHz`, `0.0 Hz` Brake,
//!   causal LFO-FM, `0`-ns idle skip, and `O(P+M)` `12`-ch x `67`-row BIBO audit (`dsp.ctrl.lfo.quad-bank`)
//! - Per-block `z_stage` SVF (`Bi-Phase`), `GRA_DYN_WIRE_SLOTS = 67` (`Harmonic Tremolo`), and
//!   `REQ-5.4` live tier continuity (`dsp.ctrl.dispatch.per-block-svf-and-slots`)
//! - Polyrhythmic `TSYN` locking (`dsp.tempo.polyrhythmic-lock`)
//! - Per-lane `Op-T` `48 kHz` LFO binding, Hilbert-partner Chebyshev-2 skew continuity, `0`-sample
//!   `SVF <-> Op-T` coherence, `5.0 s` (`240,000`-sample / `2^20`) delay & tamper guards (`dsp.op-t.lfo.lane-binding`)

#![forbid(unsafe_code)]

use core::f64::consts::TAU;

use dnam_vm::bin::{
    Arena1FullDeltaWire, Arena2ProDeltaWire, Arena3UltraDeltaWire, DNBN_FLAG_STEREO_OUT,
    DnamBinBuildInput, DnamBinView, TRANSPORT_FLAG_EXT_F32, encode_dnam_bin_into,
};
use dnam_vm::control::bus::load::wire_gra::encode_overflow_gra_stream_into;
use dnam_vm::control::gra::{
    GraStageTargetBoundsF32, audit_gra_bibo_hull_12ch_f32, quad_lfo_q2_bounds,
};
use dnam_vm::control::{
    ControlBus, ControlBusBacking, ControlClampDescriptor, Cp1ContributorSlot, GraBaseWeights,
    GraTierProfile, TransportJumpPolicy,
};
use dnam_vm::graph::compute_quad_ext_requirements;
use dnam_vm::math::{LOG_INERTIA_ALPHA_3K_LUT, f32_to_fp16, hydrate_inertia_alpha_from_3k_f64};
use dnam_vm::types::VmError;
use dnam_vm::{DefaultMathBackend, DynamicSonaVm, ScalarBackend, SonaVm, Tier};
use zerocopy::byteorder::little_endian::{F32, U16, U32};
use zerocopy::{FromZeros, IntoBytes};

use super::helpers::{make_core_quad, make_transport_quad};

fn rms_db(err_sq: f64, ref_sq: f64) -> f64 {
    if ref_sq <= 1.0e-24 {
        return 0.0;
    }
    let ratio = (err_sq / ref_sq).max(1.0e-20);
    10.0 * ratio.log10()
}

struct QuadLfoFixtureSpec<'a> {
    include_ultra: bool,
    gra: &'a GraBaseWeights,
    lfo_dphi_01: [f32; 2],
    lfo_skew_01: [f32; 2],
    lfo_src_packed: u16,
    lfo_phase_off_q16: [u16; 4],
    op_t_delay_48k: [f32; 4],
    op_t_ramp_span_48k: [f32; 4],
    op_t_lfo_depth_48k: [f32; 4],
    ext_pow2: u8,
}

fn build_quad_lfo_bin(spec: QuadLfoFixtureSpec<'_>) -> Vec<u8> {
    let QuadLfoFixtureSpec {
        include_ultra,
        gra,
        lfo_dphi_01,
        lfo_skew_01,
        lfo_src_packed,
        lfo_phase_off_q16,
        op_t_delay_48k,
        op_t_ramp_span_48k,
        op_t_lfo_depth_48k,
        ext_pow2,
    } = spec;
    let mut a0 = DnamBinBuildInput::default_arena0_lite();
    a0.crossbar.cell_desc.tier_flags = U16::new(if include_ultra { 0x000F } else { 0x0001 });
    a0.core_quads[0] = make_core_quad(0);
    a0.conv_fir_lite.fir_l[0] = F32::new(0.5);
    a0.conv_fir_lite.fir_r[0] = F32::new(0.5);

    let mut tq = make_transport_quad(0);
    tq.delay_samples = op_t_delay_48k.map(F32::new);
    tq.ramp_spans_samples = op_t_ramp_span_48k.map(F32::new);
    tq.lfo_depths_fp16 = op_t_lfo_depth_48k.map(|v| U16::new(f32_to_fp16(v)));
    tq.lfo_phase_off_q16 = lfo_phase_off_q16.map(U16::new);
    tq.lfo_lane_src_packed = U16::new(lfo_src_packed);
    if ext_pow2 >= 7 {
        tq.flags |= TRANSPORT_FLAG_EXT_F32;
    }
    a0.transport_lite = tq;

    a0.linear_readout_lite.direct_s2_u_gain = [F32::new(0.5), F32::new(0.5)];
    a0.control_bus_lite.tank_dry_mix_fp16 = U16::new(f32_to_fp16(1.0));
    a0.control_bus_lite.lfo_dphi_train = lfo_dphi_01.map(F32::new);
    a0.control_bus_lite.lfo_skew_fp16 = lfo_skew_01.map(|v| U16::new(f32_to_fp16(v)));

    let mut a1 = Arena1FullDeltaWire::new_zeroed();
    let mut a2 = Arena2ProDeltaWire::new_zeroed();
    let mut a3 = Arena3UltraDeltaWire::new_zeroed();
    if include_ultra {
        a1.core_quads[0] = make_core_quad(4);
        a1.transport_full = make_transport_quad(1);
        a2.core_quads[0] = make_core_quad(6);
        a2.transport_pro[0] = make_transport_quad(2);
        a3.core_quads[0] = make_core_quad(8);
        a3.transport_ultra[0] = make_transport_quad(3);
    }

    let mut gra_stream = [0_u8; 8_192];
    let gra_len = encode_overflow_gra_stream_into(Some(gra), None, &mut gra_stream)
        .expect("encode Quad-LFO GRA stream");

    let ctrl0 = ControlClampDescriptor::range(0.0, 1.0, 0.0, 1, [0.0; 3]).to_wire();
    let controls = [ctrl0];
    let decl_max = op_t_delay_48k
        .iter()
        .copied()
        .fold(128.0_f32, f32::max)
        .ceil() as u32;

    let input = DnamBinBuildInput {
        reference_sample_rate_hz: 48_000,
        header_flags: DNBN_FLAG_STEREO_OUT,
        ext_ring_pow2_frames: ext_pow2,
        ext_ring_lines: if ext_pow2 >= 7 { 4 } else { 0 },
        ext_ring_format: u8::from(ext_pow2 >= 7),
        declared_max_delay_48k: decl_max,
        dc_blocker_pole_5hz: dnam_vm::math::TANK_DC_BLOCKER_48K_F32,
        tail_time_ms: 500.0,
        ro_pole_48k: 0.995,
        switch_xfade_samples: 0,
        content_hash_prefix: [7_u8; 8],
        controls: &controls,
        cp1_overflow: &gra_stream[..gra_len],
        tsyn: &[],
        cext: None,
        arena0: &a0,
        arena1: include_ultra.then_some(&a1),
        arena2: include_ultra.then_some(&a2),
        arena3: include_ultra.then_some(&a3),
    };
    let mut bin = vec![0_u8; 65_536];
    let len = encode_dnam_bin_into(&input, &mut bin).expect("encode dnam-bin");
    bin.truncate(len);
    bin
}

/// verify[dsp.ctrl.lfo.quad-bank]
#[test]
fn verify_quad_lfo_horn_inertia_brake_causal_fm_and_bibo_12ch() {
    let mut gra = GraBaseWeights::zeros(GraTierProfile::Lite);
    gra.active = true;
    gra.xi_dim = 1;
    gra.trust_radius = 4.0;
    gra.anchor_margin = 1.0;
    gra.w_in[0][0] = 2.0;
    gra.w_g[0][0] = 1.5;
    gra.w_v[0][0] = 1.5;
    gra.w_o[0][0] = 0.5;
    gra.dyn_gate.quad_lfo_active = true;
    gra.dyn_gate.log_inertia_active = true;
    // LFO 0: Horn rotor (1 Hz -> ~6 Hz w/ asymmetric Log-u8 inertia); LFO 1: 4 Hz w/ brake;
    // LFO 2: 2 Hz w/ causal FM from LFO 0; LFO 3: disabled bit (0-ns idle).
    gra.dyn_gate.lfo_active_mask = 0b0111;
    gra.dyn_gate.lfo_rate_oct_mask = 0;
    gra.dyn_gate.lfo_dphi_train_ext = [(TAU * 2.0 / 3000.0) as f32, (TAU * 8.0 / 3000.0) as f32];
    gra.dyn_gate.lfo_alpha_up_3k = [
        LOG_INERTIA_ALPHA_3K_LUT[130], // ~200 ms slow horn spin-up
        1.0,
        1.0,
        1.0,
    ];
    gra.dyn_gate.lfo_alpha_dn_3k = [
        LOG_INERTIA_ALPHA_3K_LUT[165], // ~20 ms fast horn spin-down
        1.0,
        1.0,
        1.0,
    ];
    gra.dyn_gate.lfo_rate_knob[0] = 3.0;
    gra.dyn_gate.lfo_rate_knobs_ext[0][0] = -10.0; // Brakes LFO 1 strictly to 0.0 Hz when knob=1.0
    gra.dyn_gate.lfo_fm_lt[1] = 1.5; // Causal LFO 0 -> LFO 2 FM
    gra.dyn_gate.w_lfo_base = [1.0, 1.0, 1.0, 1.0];
    gra.dyn_gate.w_lfo_base_ext = [1.0, 1.0, 1.0, 1.0];
    gra.dyn_gate.dyn_to_out[0][1] = 1.0; // sin(LFO 0) -> slot 0
    gra.dyn_gate.dyn_to_out_lfo_ext[2][0] = 1.0; // cos(LFO 2) -> slot 2
    gra.enforce_anchor_invariant();

    let bin = build_quad_lfo_bin(QuadLfoFixtureSpec {
        include_ultra: false,
        gra: &gra,
        lfo_dphi_01: [(TAU * 1.0 / 3000.0) as f32, (TAU * 4.0 / 3000.0) as f32],
        lfo_skew_01: [0.0, 0.25],
        lfo_src_packed: 0,
        lfo_phase_off_q16: [0; 4],
        op_t_delay_48k: [16.0; 4],
        op_t_ramp_span_48k: [0.0; 4],
        op_t_lfo_depth_48k: [0.0; 4],
        ext_pow2: 0,
    });
    let view = DnamBinView::parse(&bin).unwrap();

    // 1. Horn asymmetric inertia invariance across 44.1 / 48 / 96 / 192 kHz (<= -45 dB vs 48k ref).
    let mut ref_trace_1ms = Vec::new();
    for (rate_idx, &fs) in [48_000.0_f32, 44_100.0, 96_000.0, 192_000.0]
        .iter()
        .enumerate()
    {
        let mut descs = [ControlClampDescriptor::empty(); 1];
        let (mut r, mut c, mut n, mut s) = ([0.0; 1], [0.0; 1], [0.0; 1], [0_u8; 1]);
        let mut slots = [Cp1ContributorSlot::zero(); 8];
        let backing = ControlBusBacking::from_slices(
            &mut descs,
            &mut r,
            &mut c,
            &mut n,
            &mut s,
            &mut slots,
            &[],
        )
        .unwrap();
        let mut bus =
            ControlBus::<ScalarBackend>::from_dnam_bin(&view, Tier::Lite, fs, backing).unwrap();
        let total_frames = (fs * 1.2) as usize;
        let step_up = (fs * 0.15) as usize;
        let step_dn = (fs * 0.70) as usize;
        let mut rate_ms = Vec::with_capacity(1200);
        let mut next_sample_frame = 0_usize;
        let mut m = 0_usize;
        for f in 0..total_frames {
            if f == step_up {
                bus.set_control_physical(0, 1.0).unwrap();
            } else if f == step_dn {
                bus.set_control_physical(0, 0.0).unwrap();
            }
            let _ = bus.step_frame(None);
            if f == next_sample_frame && m < 1_000 {
                rate_ms.push(bus.lfo_rate_delta_state[0]);
                m += 1;
                next_sample_frame = ((m as f64) * 0.001 * f64::from(fs)).round() as usize;
            }
        }
        // Check 0-ns idle LFO 3 remained completely inert.
        assert_eq!(bus.lfo_inc_vm_q32[3], 0);
        assert_eq!(bus.lfo_phase_q32[3], 0);
        assert_eq!(bus.lfo_phasors[3], [1.0, 0.0]);
        // Verify log-inertia hydration matches exact analytic continuous-time alpha formula.
        let expected_up = hydrate_inertia_alpha_from_3k_f64(
            gra.dyn_gate.lfo_alpha_up_3k[0],
            fs / (bus.ctrl_stride as f32),
        );
        assert!((bus.lfo_alpha_up_eff[0] - expected_up).abs() < 1.0e-7);

        if rate_idx == 0 {
            ref_trace_1ms = rate_ms;
        } else {
            let mut err_sq = 0.0_f64;
            let mut ref_sq = 0.0_f64;
            for (&a, &b) in rate_ms.iter().zip(ref_trace_1ms.iter()) {
                let d = f64::from(a) - f64::from(b);
                err_sq += d * d;
                ref_sq += f64::from(b) * f64::from(b);
            }
            let db = rms_db(err_sq, ref_sq);
            assert!(
                db <= -45.0,
                "Horn inertia SR mismatch at fs={fs}: {db:.2} dB > -45 dB"
            );
        }
    }

    // 2. 0.0 Hz Brake holds phase identically, then resumes cleanly; causal FM drives LFO 2.
    let mut descs = [ControlClampDescriptor::empty(); 1];
    let (mut r, mut c, mut n, mut s) = ([0.0; 1], [0.0; 1], [0.0; 1], [0_u8; 1]);
    let mut slots = [Cp1ContributorSlot::zero(); 8];
    let backing =
        ControlBusBacking::from_slices(&mut descs, &mut r, &mut c, &mut n, &mut s, &mut slots, &[])
            .unwrap();
    let mut bus =
        ControlBus::<ScalarBackend>::from_dnam_bin(&view, Tier::Lite, 48_000.0, backing).unwrap();
    for _ in 0..30 {
        bus.tick_control_boundary(None);
    }
    let pre_brake_p1 = bus.lfo_phase_q32[1];
    assert_ne!(pre_brake_p1, 0);
    // Engage brake on LFO 1 via knob 0 = 1.0.
    bus.set_control_physical(0, 1.0).unwrap();
    bus.tick_control_boundary(None);
    let frozen_p1 = bus.lfo_phase_q32[1];
    assert_eq!(
        bus.lfo_inc_vm_q32[1], 0,
        "0.0 Hz Brake must emit zero VM inc"
    );
    let mut lfo2_incs = Vec::new();
    for _ in 0..40 {
        bus.tick_control_boundary(None);
        assert_eq!(
            bus.lfo_phase_q32[1], frozen_p1,
            "0.0 Hz Brake must freeze phase"
        );
        lfo2_incs.push(bus.lfo_inc_vm_q32[2]);
    }
    let min_inc2 = *lfo2_incs.iter().min().unwrap();
    let max_inc2 = *lfo2_incs.iter().max().unwrap();
    assert!(
        max_inc2 > min_inc2,
        "Causal FM from LFO 0 must modulate LFO 2 increment"
    );
    // Release brake -> resumes cleanly from frozen phase.
    bus.set_control_physical(0, 0.0).unwrap();
    bus.tick_control_boundary(None);
    assert!(bus.lfo_inc_vm_q32[1] > 0);
    assert_ne!(bus.lfo_phase_q32[1], frozen_p1);

    // 3. O(P + M) 12-ch x 67-row BIBO check including skewed LFOs and slot 12 = 240_000.0.
    let mut bibo_w = GraBaseWeights::zeros(GraTierProfile::Lite);
    bibo_w.active = true;
    bibo_w.xi_dim = 2;
    bibo_w.dyn_gate.quad_lfo_active = true;
    bibo_w.dyn_gate.lfo_skew_ext = [0.5, -0.5];
    bibo_w.dyn_gate.w_lfo_base = [0.4; 4];
    bibo_w.dyn_gate.w_lfo_base_ext = [0.4; 4];
    bibo_w.dyn_gate.dyn_to_out[12][0] = 100_000.0; // slot 12 <= 240_000
    bibo_w.dyn_gate.dyn_to_out[dnam_vm::control::gra::GRA_OFF_G_STRIP][0] = 0.25;
    bibo_w.dyn_gate.dyn_to_out_lfo_ext[dnam_vm::control::gra::GRA_OFF_OP_T_Q + 4][2] = 0.5;
    bibo_w.enforce_anchor_invariant();
    let bounds = GraStageTargetBoundsF32::canonical_v4(5.0);
    let (q01_max, q23_max) = quad_lfo_q2_bounds([0.5, 0.0, 0.5, -0.5]);
    let rep_ok = audit_gra_bibo_hull_12ch_f32(&bibo_w, &bounds, q01_max, q23_max, [1.0; 4]);
    assert!(rep_ok.is_bibo_safe);
    bibo_w.dyn_gate.dyn_to_out_lfo_ext[dnam_vm::control::gra::GRA_OFF_OP_T_Q + 4][2] = 10.0; // exceeds |op_t_q| <= 4.0
    let rep_bad = audit_gra_bibo_hull_12ch_f32(&bibo_w, &bounds, q01_max, q23_max, [1.0; 4]);
    assert!(
        !rep_bad.is_bibo_safe && rep_bad.violating_slots[dnam_vm::control::gra::GRA_OFF_OP_T_Q + 4]
    );
}

/// verify[dsp.ctrl.dispatch.per-block-svf-and-slots]
#[test]
fn verify_per_block_svf_bi_phase_67_slot_harm_trem_and_live_tier() {
    let mut gra = GraBaseWeights::zeros(GraTierProfile::Lite);
    gra.active = true;
    gra.xi_dim = 1;
    gra.trust_radius = 2.0;
    gra.anchor_margin = 1.0;
    gra.dyn_gate.quad_lfo_active = true;
    gra.dyn_gate.log_inertia_active = true;
    gra.dyn_gate.lfo_active_mask = 0x0F;
    gra.dyn_gate.lfo_dphi_train_ext = [(TAU * 4.0 / 3000.0) as f32, (TAU * 7.0 / 3000.0) as f32];
    gra.dyn_gate.w_lfo_base = [1.0; 4];
    gra.dyn_gate.w_lfo_base_ext = [1.0; 4];
    // Independent per-block z_stage SVF scaling (`Bi-Phase`):
    // row 33 = z_stage[0] (Block 0 g), row 34 = z_stage[1] (Block 1 g),
    // row 37 = z_stage[4] (Block 0 k), row 38 = z_stage[5] (Block 1 k).
    gra.dyn_gate.dyn_to_out[33][0] = 1.5; // LFO 0 cos -> Block 0 SVF g
    gra.dyn_gate.dyn_to_out[34][2] = -1.2; // LFO 1 cos -> Block 1 SVF g
    gra.dyn_gate.dyn_to_out[37][1] = 0.4; // LFO 0 sin -> Block 0 SVF k
    gra.dyn_gate.dyn_to_out[38][3] = -0.35; // LFO 1 sin -> Block 1 SVF k
    // Harmonic Tremolo 81-slot dynamic coupling (`g_strip[0..2]` rows 57..58, `op_t_q[0, 15]` rows 65, 80):
    gra.dyn_gate.dyn_to_out[dnam_vm::control::gra::GRA_OFF_G_STRIP][0] = 0.5;
    gra.dyn_gate.dyn_to_out[dnam_vm::control::gra::GRA_OFF_G_STRIP + 1][0] = -0.5;
    gra.dyn_gate.dyn_to_out_lfo_ext[dnam_vm::control::gra::GRA_OFF_OP_T_Q][0] = 0.75; // LFO 2 cos -> op_t_q[0]
    gra.dyn_gate.dyn_to_out_lfo_ext[dnam_vm::control::gra::GRA_OFF_OP_T_Q + 15][3] = -0.6; // LFO 3 sin -> op_t_q[15]
    gra.enforce_anchor_invariant();

    let bin = build_quad_lfo_bin(QuadLfoFixtureSpec {
        include_ultra: true,
        gra: &gra,
        lfo_dphi_01: [(TAU * 3.0 / 3000.0) as f32, (TAU * 5.0 / 3000.0) as f32],
        lfo_skew_01: [0.0, 0.0],
        lfo_src_packed: 0,
        lfo_phase_off_q16: [0; 4],
        op_t_delay_48k: [32.0; 4],
        op_t_ramp_span_48k: [0.0; 4],
        op_t_lfo_depth_48k: [0.0; 4],
        ext_pow2: 0,
    });
    let mut vm =
        SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(&bin, Tier::Lite, 48_000.0).unwrap();

    // Verify independent Block 0 vs Block 1 SVF g/k scaling & Harmonic Tremolo 67-slot anti-phase match (<= -60 dB).
    let mut err_svf_sq = 0.0_f64;
    let mut ref_svf_sq = 0.0_f64;
    let mut err_trem_sq = 0.0_f64;
    let mut ref_trem_sq = 0.0_f64;
    let mut block_diff_count = 0_usize;
    let in_l = [0.05_f32; 16];
    let in_r = [-0.04_f32; 16];
    let (mut out_l, mut out_r) = ([0.0_f32; 16], [0.0_f32; 16]);

    for tick in 0..80 {
        vm.process_block(&in_l, &in_r, &mut out_l, &mut out_r)
            .unwrap();
        let cold = vm.slab().cold();
        let g0 = cold.lane_g_scale[0]; // CoreQuad 0 (Block 0)
        let g1 = cold.lane_g_scale[4]; // CoreQuad 1 (Block 1)
        let k0 = cold.lane_k_delta[0];
        let k1 = cold.lane_k_delta[4];
        if (g0 - g1).abs() > 1.0e-3 || (k0 - k1).abs() > 1.0e-3 {
            block_diff_count += 1;
        }
        // Check Block 0 FrontSvf lockstep (quads 0, 4, 8 -> lane bases 0, 16, 32).
        assert_eq!(
            cold.lane_g_scale[0].to_bits(),
            cold.lane_g_scale[16].to_bits()
        );
        assert_eq!(
            cold.lane_g_scale[0].to_bits(),
            cold.lane_g_scale[32].to_bits()
        );

        let bus = cold.ctrl_bus.as_ref().unwrap();
        let ref_g0 = 2.0_f64.powf(1.5 * f64::from(bus.lfo_phasors[0][0]));
        let ref_g1 = 2.0_f64.powf(-1.2 * f64::from(bus.lfo_phasors[1][0]));
        err_svf_sq += (f64::from(g0) - ref_g0).powi(2) + (f64::from(g1) - ref_g1).powi(2);
        ref_svf_sq += ref_g0.powi(2) + ref_g1.powi(2);

        // Harmonic tremolo edge gain `clamp(1.0 + g_edge, 0.0, 2.0)` and `op_t_q[15]`.
        let ge0 = cold.g_edge_eff[0];
        let ge1 = cold.g_edge_eff[1];
        let ref_ge0 = (1.0_f64 + 0.5 * f64::from(bus.lfo_phasors[0][0])).clamp(0.0, 2.0);
        let ref_ge1 = (1.0_f64 - 0.5 * f64::from(bus.lfo_phasors[0][0])).clamp(0.0, 2.0);
        let otq15 = cold.latched_op_t_q[15];
        let ref_otq15 = -0.6 * f64::from(bus.lfo_phasors[3][1]);
        err_trem_sq += (f64::from(ge0) - ref_ge0).powi(2)
            + (f64::from(ge1) - ref_ge1).powi(2)
            + (f64::from(otq15) - ref_otq15).powi(2);
        ref_trem_sq += ref_ge0.powi(2) + ref_ge1.powi(2) + ref_otq15.powi(2);

        // Exercise REQ-5.4 live tier switching mid-stream (`Lite <-> Ultra`) without resetting LFO phase.
        if tick == 30 {
            let p_before = bus.lfo_phases_q192;
            vm.switch_tier(Tier::Ultra).unwrap();
            let p_after = vm.slab().cold().ctrl_bus.as_ref().unwrap().lfo_phases_q192;
            assert_eq!(
                p_before, p_after,
                "Live tier switch must preserve LFO Q0.192 phase"
            );
        } else if tick == 55 {
            let p_before = bus.lfo_phases_q192;
            vm.switch_tier(Tier::Lite).unwrap();
            let p_after = vm.slab().cold().ctrl_bus.as_ref().unwrap().lfo_phases_q192;
            assert_eq!(
                p_before, p_after,
                "Live tier switch must preserve LFO Q0.192 phase"
            );
        }
    }
    assert!(
        block_diff_count > 10,
        "Block 0 & Block 1 SVFs must sweep independently"
    );
    let svf_db = rms_db(err_svf_sq, ref_svf_sq);
    let trem_db = rms_db(err_trem_sq, ref_trem_sq);
    assert!(
        svf_db <= -60.0,
        "Per-block SVF error {svf_db:.2} dB > -60 dB"
    );
    assert!(
        trem_db <= -60.0,
        "Harmonic tremolo 67-slot error {trem_db:.2} dB > -60 dB"
    );
}

/// verify[dsp.tempo.polyrhythmic-lock]
#[test]
fn verify_polyrhythmic_tsyn_quad_lfo_and_op_t_lock() {
    let mut gra = GraBaseWeights::zeros(GraTierProfile::Lite);
    gra.active = true;
    gra.xi_dim = 1;
    gra.dyn_gate.quad_lfo_active = true;
    gra.dyn_gate.lfo_active_mask = 0x0F;
    gra.enforce_anchor_invariant();

    // Bind all 4 Op-T lanes independently to ControlBus LFO 0..3 (`0x4321`).
    let bin = build_quad_lfo_bin(QuadLfoFixtureSpec {
        include_ultra: false,
        gra: &gra,
        lfo_dphi_01: [0.01, 0.02],
        lfo_skew_01: [0.0, 0.0],
        lfo_src_packed: 0x4321,
        lfo_phase_off_q16: [0, 0, 0, 0],
        op_t_delay_48k: [64.0; 4],
        op_t_ramp_span_48k: [0.0; 4],
        op_t_lfo_depth_48k: [2.0; 4],
        ext_pow2: 8,
    });
    let mut vm =
        SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(&bin, Tier::Lite, 48_000.0).unwrap();
    // Subdivisions: 0 -> 1/4 (idx 4, ratio 1/1), 1 -> 1/8. (idx 6, 4/3), 2 -> 1/4T (idx 5, 3/2), 3 -> 1/2 (idx 1, 1/2).
    let subs = [Some(4), Some(6), Some(5), Some(1)];
    let locked = vm.sync_transport_beat_phases_poly(
        0.75,
        120.0,
        subs,
        0x0F,
        [0, 0, 0, 0],
        TransportJumpPolicy::ImmediatePhaseLock,
    );
    // At beat 0.75: 1/4 = 0.75 turns (0xC000_0000); 1/8. (3/4 beat -> 1/0.75=4/3) = 0.0;
    // 1/4T (2/3 beat -> 3/2) = 0.125 turns (0x2000_0000); 1/2 (2 beats -> 1/2) = 0.375 turns (0x6000_0000).
    assert_eq!(locked[0], 0xC000_0000);
    assert_eq!(locked[1], 0x0000_0000);
    assert_eq!(locked[2], 0x2000_0000);
    assert_eq!(locked[3], 0x6000_0000);

    // Step 1 control tick (16 frames) and verify ControlBus <-> Op-T 0-sample phase lock across all 4 polyrhythmic lanes.
    let (mut out_l, mut out_r) = ([0.0_f32; 16], [0.0_f32; 16]);
    vm.process_block(&[0.0; 16], &[0.0; 16], &mut out_l, &mut out_r)
        .unwrap();
    {
        let cold = vm.slab().cold();
        let bus = cold.ctrl_bus.as_ref().unwrap();
        let expected_lanes: [u32; 4] = core::array::from_fn(|k| {
            bus.lfo_phase_q32[k].wrapping_add(bus.lfo_inc_vm_q32[k].wrapping_mul(16))
        });
        assert_eq!(
            cold.transport_quad_runtime[0].lfo_phase_lanes_q32,
            expected_lanes
        );
        assert_eq!(
            cold.transport_quad_runtime[0].lfo_inc_lanes_q32,
            bus.lfo_inc_vm_q32
        );
        assert_ne!(bus.lfo_inc_vm_q32[0], bus.lfo_inc_vm_q32[2]);
        assert_ne!(bus.lfo_inc_vm_q32[2], bus.lfo_inc_vm_q32[3]);
    }

    // DynamicSonaVm dispatch smoke test for apply_tempo_bpm_with_subdivs & sync_transport_beat_phases_poly.
    let mut dyn_vm = DynamicSonaVm::open_dnam_bin(&bin, Tier::Lite, 96_000.0).unwrap();
    let _ = dyn_vm.apply_tempo_bpm_with_subdivs(135.0, subs);
    let dyn_locked = dyn_vm.sync_transport_beat_phases_poly(
        0.75,
        135.0,
        subs,
        0x0F,
        [0; 4],
        TransportJumpPolicy::ImmediatePhaseLock,
    );
    assert_eq!(
        dyn_locked, locked,
        "Beat phase lock must be invariant across 48 <-> 96 kHz"
    );
}

/// verify[dsp.op-t.lfo.lane-binding]
#[test]
fn verify_op_t_lane_binding_chain07_coherence_5s_delay_and_tamper_guards() {
    // 1. Chain-07 Stereo Quad-LFO + Per-Lane Op-T Binding + Hilbert-partner Chebyshev-2 skew.
    let mut gra = GraBaseWeights::zeros(GraTierProfile::Lite);
    gra.active = true;
    gra.xi_dim = 1;
    gra.trust_radius = 4.0;
    gra.anchor_margin = 1.0;
    gra.w_in[0][0] = 2.0;
    gra.w_g[0][0] = 1.5;
    gra.w_v[0][0] = 1.5;
    gra.w_o[0][0] = 0.5;
    gra.dyn_gate.quad_lfo_active = true;
    gra.dyn_gate.log_inertia_active = true;
    gra.dyn_gate.lfo_active_mask = 0b0001;
    gra.dyn_gate.lfo_alpha_up_3k[0] = LOG_INERTIA_ALPHA_3K_LUT[185];
    gra.dyn_gate.lfo_alpha_dn_3k[0] = LOG_INERTIA_ALPHA_3K_LUT[185];
    gra.dyn_gate.lfo_rate_knob[0] = 3.0;
    gra.dyn_gate.w_lfo_base = [1.0, 1.0, 0.0, 0.0];
    gra.dyn_gate.dyn_to_out[0][0] = 1.0; // Shared SVF sweeps with skewed cos(LFO 0)
    gra.enforce_anchor_invariant();

    // Lanes 0 & 1 bound to ControlBus LFO 0 (`src = 1`, `0°` and `90°` quadrature); lanes 2 & 3 stay local (`src = 0`).
    let bin = build_quad_lfo_bin(QuadLfoFixtureSpec {
        include_ultra: false,
        gra: &gra,
        lfo_dphi_01: [(TAU * 0.8 / 3000.0) as f32, 0.0],
        lfo_skew_01: [0.35, 0.0],
        lfo_src_packed: 0x0011,
        lfo_phase_off_q16: [0, 0x4000, 0, 0],
        op_t_delay_48k: [24.0, 24.0, 16.0, 16.0],
        op_t_ramp_span_48k: [0.0; 4],
        op_t_lfo_depth_48k: [6.0, 6.0, 0.0, 0.0],
        ext_pow2: 8,
    });
    let mut vm =
        SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(&bin, Tier::Lite, 48_000.0).unwrap();
    let local_inc2_expected = vm.slab().cold().transport_quad_runtime[0].lfo_inc_lanes_q32[2];
    vm.set_control_physical(0, 1.0).unwrap();

    let (mut out_l, mut out_r) = ([0.0_f32; 16], [0.0_f32; 16]);
    let mut err_coh_sq = 0.0_f64;
    let mut ref_coh_sq = 0.0_f64;
    let beta = f64::from(dnam_vm::math::fp16_to_f32(f32_to_fp16(0.35)));
    let beta_f32 = beta as f32;
    for _tick in 0..100 {
        vm.process_block(&[0.1; 16], &[-0.1; 16], &mut out_l, &mut out_r)
            .unwrap();
        let cold = vm.slab().cold();
        let bus = cold.ctrl_bus.as_ref().unwrap();
        let rt = &cold.transport_quad_runtime[0];

        // Bound lanes track ControlBus phase (0-sample coherence at boundary) and skew.
        let expected_p1 = bus.lfo_phase_q32[0].wrapping_add(0x4000_0000);
        // After 16 samples of stepping, lane phase advanced by `16 * bus.lfo_inc_vm_q32[0]`.
        let adv16 = bus.lfo_inc_vm_q32[0].wrapping_mul(16);
        let diff0 =
            rt.lfo_phase_lanes_q32[0].wrapping_sub(bus.lfo_phase_q32[0].wrapping_add(adv16)) as i32;
        let diff1 = rt.lfo_phase_lanes_q32[1].wrapping_sub(expected_p1.wrapping_add(adv16)) as i32;
        assert!(
            diff0.abs() <= 2 && diff1.abs() <= 2,
            "0-sample coherence drift: {diff0}, {diff1}"
        );
        assert_eq!(rt.lfo_lane_skew[0], beta_f32);
        assert_eq!(rt.lfo_lane_skew[1], beta_f32);
        // Unbound lane 2 stays strictly on its independent local 48 kHz oscillator with zero skew.
        assert_eq!(rt.lfo_lane_skew[2], 0.0);
        assert_eq!(rt.lfo_inc_lanes_q32[2], local_inc2_expected);
        assert_ne!(rt.lfo_inc_lanes_q32[2], bus.lfo_inc_vm_q32[0]);

        // Verify Chebyshev-2 Hilbert partner s_mod = sin(theta) + beta * sin(2*theta) stays continuous.
        let theta = (f64::from(bus.lfo_phase_q32[0]) / 4_294_967_296.0) * TAU;
        let s_hilbert = theta.sin() + beta * (2.0 * theta).sin();
        let c_cheb = theta.cos() + beta * (2.0 * theta).cos();
        let ck = f64::from(bus.lfo_phasors[0][0]);
        let sk = f64::from(bus.lfo_phasors[0][1]);
        let c_eval = ck + beta * (2.0 * ck * ck - 1.0);
        let s_eval = sk + beta * (2.0 * ck * sk);
        err_coh_sq += (c_eval - c_cheb).powi(2) + (s_eval - s_hilbert).powi(2);
        ref_coh_sq += c_cheb.powi(2) + s_hilbert.powi(2);
    }
    let coh_db = rms_db(err_coh_sq, ref_coh_sq);
    assert!(
        coh_db <= -50.0,
        "Chain-07 Hilbert skew coherence {coh_db:.2} dB > -50 dB"
    );

    // 2. §3.5 5.0 s (240,000 samples @ 48 kHz) & 192 kHz (960,000 <= 2^20 = 1,048,576) + decoupled 48k ramp span.
    let zero_gra = GraBaseWeights::zeros(GraTierProfile::Lite);
    let bin_5s = build_quad_lfo_bin(QuadLfoFixtureSpec {
        include_ultra: false,
        gra: &zero_gra,
        lfo_dphi_01: [0.0, 0.0],
        lfo_skew_01: [0.0, 0.0],
        lfo_src_packed: 0,
        lfo_phase_off_q16: [0; 4],
        op_t_delay_48k: [240_000.0, 240_000.0, 120_000.0, 60_000.0],
        op_t_ramp_span_48k: [90_000.0; 4], // Intentionally exceeds 48,000.0 to prove decoupled 48k clamp!
        op_t_lfo_depth_48k: [0.0; 4],
        ext_pow2: 20,
    });
    let view_5s = DnamBinView::parse(&bin_5s).unwrap();
    assert_eq!(view_5s.runtime_meta.ext_ring_pow2_frames, 20);
    assert_eq!(view_5s.runtime_meta.declared_max_delay_48k.get(), 240_000);

    let vm_48k =
        SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(&bin_5s, Tier::Lite, 48_000.0).unwrap();
    let tq48 = &vm_48k.slab().lite.transport_quad0;
    assert_eq!(tq48.delay_samples[0], 240_000.0);
    assert_eq!(
        tq48.ramp_spans_samples[0], 48_000.0,
        "ramp_spans_samples must remain clamped <= 48,000.0"
    );

    let vm_192k =
        SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(&bin_5s, Tier::Lite, 192_000.0).unwrap();
    assert_eq!(
        vm_192k.slab().lite.transport_quad0.delay_samples[0],
        960_000.0
    );
    assert_eq!(vm_192k.slab().cold().transport_ext[0].cap, 1_048_576);

    // Memory admission guard: short 1,024-sample model stays compact at 48 kHz.
    let mut short_wire = make_transport_quad(0);
    short_wire.delay_samples = [1_024.0; 4].map(F32::new);
    let (_, short_cap) = compute_quad_ext_requirements(&short_wire, 0, 1.0, 1_024, 0);
    assert!(
        short_cap <= 2_048,
        "short model inflated unexpectedly to {short_cap}"
    );

    // 3. Reject pow2=21, declared_max_delay_48k=240_001, and nibble > 4.
    let mut bad_pow2 = bin_5s.clone();
    bad_pow2[64 + 28] = 21; // ext_ring_pow2_frames = 21 > 20
    assert_eq!(
        DnamBinView::parse(&bad_pow2).unwrap_err(),
        VmError::InvalidHeaderFlagsOrReserved
    );

    let mut bad_delay = bin_5s.clone();
    let _ = U32::new(240_001).write_to_prefix(&mut bad_delay[64 + 32..]);
    assert_eq!(
        DnamBinView::parse(&bad_delay).unwrap_err(),
        VmError::InvalidHeaderFlagsOrReserved
    );

    let mut bad_a0 = DnamBinBuildInput::default_arena0_lite();
    bad_a0.crossbar.cell_desc.tier_flags = U16::new(0x0001);
    bad_a0.core_quads[0] = make_core_quad(0);
    bad_a0.transport_lite = make_transport_quad(0);
    bad_a0.transport_lite.lfo_lane_src_packed = U16::new(0x0005); // selector 5 > 4
    let mut bad_nibble = vec![0_u8; 16_384];
    let bad_res = encode_dnam_bin_into(
        &DnamBinBuildInput {
            reference_sample_rate_hz: 48_000,
            header_flags: DNBN_FLAG_STEREO_OUT,
            ext_ring_pow2_frames: 0,
            ext_ring_lines: 0,
            ext_ring_format: 0,
            declared_max_delay_48k: 128,
            dc_blocker_pole_5hz: dnam_vm::math::TANK_DC_BLOCKER_48K_F32,
            tail_time_ms: 0.0,
            ro_pole_48k: 0.99,
            switch_xfade_samples: 0,
            content_hash_prefix: [0; 8],
            controls: &[],
            cp1_overflow: &[],
            tsyn: &[],
            cext: None,
            arena0: &bad_a0,
            arena1: None,
            arena2: None,
            arena3: None,
        },
        &mut bad_nibble,
    );
    assert_eq!(bad_res.unwrap_err(), VmError::InvalidArenaHeader);
}
