//! SONA v5.0 end-to-end runtime contracts (`ADR-0030`, `REQ-5.4`, `REQ-5.5`, `REQ-7.4`):
//! - `0-ULP` `1 -> 1` `KernelVec4` + `1Ch` mono fast path vs `StereoVec8` + `2Ch` centered stereo
//!   across `Live 2x`, `Master 4x` (`Box2`), `Master 2x`, and `Bypass 1x` (`44.1..384 kHz`),
//!   including `Pooled P`, `Pooled Q` (`Node 0` & `Node 2`), `T_dense` Kaiser polyphase, and
//!   `T_sparse_ER`.
//! - `Node 1` mid-strip `tau_ring = tau_phys * f_host - D_node1 >= 53` lag subtraction, `0` cycles
//!   when inactive, and `0-ULP` `process(1) == process(4) == process(16)`.
//! - `Live 2x` (`PDC = 20 / 20 / 3`) vs `Master` (`PDC = 38 / 32 / 3`) delay-period, `"TSYN"`
//!   LFO phase parity, and `< 0.06 dB` active-strip (`L_2` & `L_4`, `lin_mix in [0, 1]`)
//!   single-weight `0..20 kHz` passband parity across `44.1..384 kHz`, plus `modal_poles_q8()` on
//!   `SonaVm` & `DynamicSonaVm`.

#![forbid(unsafe_code)]

use zerocopy::FromZeros;
use zerocopy::byteorder::little_endian::{F32, U16, U32};

use dnam_vm::bin::{
    Arena1FullDeltaWire, DNBN_FLAG_SINGLE_INPUT, DNBN_FLAG_STEREO_OUT, DnamBinBuildInput,
    LModalSvfQuadWire, PIPE_CANONICAL_V5_SONA, SONA_META_GRA_CONTROL_BUS, SONA_META_OS2X,
    SONA_META_TRANSPORT_LFO, SONA_META_TRANSPORT_TAP_GAINS, SonaV5AtomicStripWire,
    TempoSyncEntryWire, encode_dnam_bin,
};
use dnam_vm::control::gra::{GraBaseWeights, GraTierProfile};
use dnam_vm::graph::oversample::{
    RenderMode, SONA_V5_BYPASS_1X_PDC, SONA_V5_LIVE_2X_PDC, SONA_V5_MASTER_2X_PDC,
    SONA_V5_MASTER_4X_PDC,
};
use dnam_vm::math::TANK_DC_BLOCKER_48K_F32;
use dnam_vm::{
    BackendKind, ControlBusV5Wire, ControlClampDescriptor, DefaultMathBackend, DynamicSonaVm,
    SonaVm, Tier, TransportJumpPolicy,
};

use super::helpers::{fp16_arr, fp16_val, le_f32, make_transport_quad};

fn make_symmetric_strip(idx: usize) -> SonaV5AtomicStripWire {
    let mut s = SonaV5AtomicStripWire::identity();
    let shift = 0.25 * (idx as f32);
    s.w_in_mid_fp16 = fp16_arr([0.55, -0.30, 0.25, -0.15]);
    s.w_in_side_fp16 = [U16::new(0); 4];
    s.stages_l[0].log2_fc_hz = le_f32([9.0 + shift, 10.0 + shift, 11.0 + shift, 12.0 + shift]);
    s.stages_l[0].k_fp16 = fp16_arr([0.75; 4]);
    s.stages_l[0].c_lp_fp16 = fp16_arr([0.45; 4]);
    s.stages_l[0].c_bp_fp16 = fp16_arr([0.20; 4]);
    s.stages_l[0].c_u_fp16 = fp16_arr([0.35; 4]);
    s.stages_d[0].tau_rel_inv_hz = le_f32([120.0; 4]);
    s.stages_d[0].tau_atk_inv_hz = le_f32([800.0; 4]);
    s.stages_d[0].beta_rect_fp16 = fp16_arr([0.8; 4]);
    s.stages_d[0].stereo_link_fp16 = fp16_arr([0.5; 4]);
    s.stages_d[0].w_p_fp16 = fp16_arr([0.25; 4]);
    s.stages_s[0].drive_fp16 = fp16_arr([1.4; 4]);
    s.stages_s[0].lin_mix_fp16 = fp16_arr([0.2; 4]);
    s.stages_l[4].k_fp16 = fp16_arr([1.5; 4]);
    for l in 0..4 {
        s.w_ro_lr_f32[0][12 + l] = F32::new(0.22);
        s.w_ro_lr_f32[1][12 + l] = F32::new(0.22);
        s.w_ro_lr_f32[0][16 + l] = F32::new(0.18);
        s.w_ro_lr_f32[1][16 + l] = F32::new(0.18);
    }
    s
}

fn build_v5_mono_stereo_fixture(
    header_flags: u16,
    node1_tau_48k: f32,
    with_pooled_q: bool,
) -> Vec<u8> {
    let mut a0 = DnamBinBuildInput::default_arena0_lite();
    let meta_flags = SONA_META_OS2X | SONA_META_TRANSPORT_LFO | SONA_META_TRANSPORT_TAP_GAINS;
    a0.meta_and_pooled_pq.pipeline_flags = U32::new(PIPE_CANONICAL_V5_SONA);
    a0.meta_and_pooled_pq.sona_meta_flags = U32::new(meta_flags);
    a0.meta_and_pooled_pq.cell_desc.cell_flags = U32::new(meta_flags);
    a0.meta_and_pooled_pq.cell_desc.tier_flags = U16::new(0x0003);
    a0.meta_and_pooled_pq.g_di_lr = [F32::new(0.15), F32::new(0.15)];
    a0.meta_and_pooled_pq.crossbar_op_gains_fp16 = [fp16_val(0.5), fp16_val(0.0)];
    a0.meta_and_pooled_pq.phasor_freq_hz = le_f32([120.0, 240.0, 360.0, 480.0]);
    a0.meta_and_pooled_pq.carrier_basis_w_fp16 = [
        fp16_arr([0.25, -0.15, 0.20, -0.10]),
        fp16_arr([0.10, 0.20, -0.15, 0.15]),
        fp16_arr([-0.15, 0.10, 0.15, -0.10]),
    ];
    a0.meta_and_pooled_pq.op_p_fc_trk_log2_hz = F32::new(9.5);
    a0.meta_and_pooled_pq.op_p_alpha_oct_fp16 = fp16_val(0.4);
    a0.meta_and_pooled_pq.op_p_beta_oc2_fp16 = fp16_val(0.25);
    a0.meta_and_pooled_pq.op_p_stereo_mix_fp16 = fp16_val(0.0);
    a0.meta_and_pooled_pq.op_p_sub_band_mix_fp16 = fp16_val(0.35);

    if with_pooled_q {
        a0.meta_and_pooled_pq.quantizer.gamma_bc = F32::new(0.75);
        a0.meta_and_pooled_pq.quantizer.zoh_rate_hz = F32::new(8_000.0);
        a0.meta_and_pooled_pq.quantizer.beta_q_fp16 = fp16_val(0.5);
        a0.meta_and_pooled_pq.quantizer.kappa_h_fp16 = fp16_val(0.4);
        a0.meta_and_pooled_pq.quantizer.node0_mix_fp16 = fp16_val(0.25);
        a0.meta_and_pooled_pq.quantizer.node2_mix_fp16 = fp16_val(0.20);
    }

    if node1_tau_48k > 0.0 {
        a0.meta_and_pooled_pq.temporal_route.node1_tau_fb_48k = F32::new(node1_tau_48k);
        a0.meta_and_pooled_pq.temporal_route.node1_send_lr_fp16 = [fp16_val(0.65), fp16_val(0.65)];
        a0.meta_and_pooled_pq.temporal_route.node1_ret_lr_fp16 = [fp16_val(0.55), fp16_val(0.55)];
        a0.meta_and_pooled_pq.temporal_route.node1_fb_gain_fp16 = fp16_val(0.6);
    }

    a0.strip_0 = make_symmetric_strip(0);
    a0.t_dense_lite.fir_l[0] = F32::new(0.4);
    a0.t_dense_lite.fir_r[0] = F32::new(0.4);
    a0.t_dense_lite.fir_l[3] = F32::new(-0.12);
    a0.t_dense_lite.fir_r[3] = F32::new(-0.12);

    a0.l_modal_lite[0] = LModalSvfQuadWire::neutral();
    a0.l_modal_lite[0].log2_fc_hz = le_f32([8.5, 9.5, 10.5, 11.5]);
    a0.l_modal_lite[0].k_fp16 = fp16_arr([0.35; 4]);
    a0.l_modal_lite[0].b_gamma = le_f32([0.35; 4]);
    a0.l_modal_lite[0].w_lp_l = le_f32([0.20, -0.15, 0.12, -0.10]);
    a0.l_modal_lite[0].w_lp_r = a0.l_modal_lite[0].w_lp_l;
    a0.l_modal_lite[0].w_bp_l = le_f32([0.10, 0.08, -0.09, 0.07]);
    a0.l_modal_lite[0].w_bp_r = a0.l_modal_lite[0].w_bp_l;

    a0.t_sparse_er_lite.delay_samples_48k[0] = F32::new(7.5);
    a0.t_sparse_er_lite.gain_l_f32[0] = F32::new(0.18);
    a0.t_sparse_er_lite.gain_r_f32[0] = F32::new(0.18);
    a0.t_sparse_er_lite.damp_log2_fc_hz[0] = F32::new(12.0);

    a0.control_bus.tank_dry_mix_fp16 = fp16_val(1.0);

    let mut a1 = Arena1FullDeltaWire::new_zeroed();
    a1.strip_1 = make_symmetric_strip(1);
    a1.t_dense_full.fir_l[0] = F32::new(0.05);
    a1.t_dense_full.fir_r[0] = F32::new(0.05);
    a1.l_modal_full[0] = a0.l_modal_lite[0];
    a1.t_sparse_er_full.delay_samples_48k[0] = F32::new(13.0);
    a1.t_sparse_er_full.gain_l_f32[0] = F32::new(-0.10);
    a1.t_sparse_er_full.gain_r_f32[0] = F32::new(-0.10);

    encode_dnam_bin(&DnamBinBuildInput {
        reference_sample_rate_hz: 48_000,
        header_flags,
        ext_ring_pow2_frames: 0,
        ext_ring_lines: 0,
        ext_ring_format: 0,
        declared_max_delay_48k: 128,
        dc_blocker_pole_5hz: TANK_DC_BLOCKER_48K_F32,
        tail_time_ms: 0.0,
        switch_xfade_samples: 0,
        content_hash_prefix: [0; 8],
        controls: &[],
        tsyn: &[],
        arena0: &a0,
        arena1: Some(&a1),
        arena2: None,
        arena3: None,
    })
    .expect("encode v5 mono/stereo fixture")
}

#[test]
fn test_v5_mono_fast_path_0ulp_parity_across_all_modes_rates_and_pooled_pq() {
    let bin_mono = build_v5_mono_stereo_fixture(DNBN_FLAG_SINGLE_INPUT, 0.0, false);
    let bin_stereo = build_v5_mono_stereo_fixture(DNBN_FLAG_STEREO_OUT, 0.0, false);
    let bin_q_both = build_v5_mono_stereo_fixture(DNBN_FLAG_STEREO_OUT, 0.0, true);

    let input: [f32; 48] = core::array::from_fn(|i| {
        0.35 * ((i as f32) * 0.19).sin() + 0.15 * ((i as f32) * 0.43).cos()
    });

    let cases = [
        (
            Tier::Lite,
            44_100.0_f32,
            RenderMode::Live,
            SONA_V5_LIVE_2X_PDC,
        ),
        (Tier::Lite, 48_000.0, RenderMode::Live, SONA_V5_LIVE_2X_PDC),
        (
            Tier::Full,
            48_000.0,
            RenderMode::Master,
            SONA_V5_MASTER_4X_PDC,
        ),
        (Tier::Full, 96_000.0, RenderMode::Live, SONA_V5_LIVE_2X_PDC),
        (
            Tier::Full,
            192_000.0,
            RenderMode::Master,
            SONA_V5_MASTER_2X_PDC,
        ),
        (
            Tier::Full,
            384_000.0,
            RenderMode::Live,
            SONA_V5_BYPASS_1X_PDC,
        ),
    ];

    for (tier, fs, mode, exp_pdc) in cases {
        let mut vm_m_blk =
            SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(&bin_mono, tier, fs).unwrap();
        let mut vm_m_stp =
            SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(&bin_mono, tier, fs).unwrap();
        let mut vm_s_blk =
            SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(&bin_stereo, tier, fs).unwrap();
        vm_m_blk.set_render_mode(mode).unwrap();
        vm_m_stp.set_render_mode(mode).unwrap();
        vm_s_blk.set_render_mode(mode).unwrap();
        assert_eq!(vm_m_blk.get_latency_samples(), exp_pdc);
        assert!(
            vm_m_blk.slab().can_use_mono_fast_path(),
            "mono fixture must enable 1->1 fast path ({tier:?}@{fs}/{mode:?})"
        );
        assert!(!vm_s_blk.slab().can_use_mono_fast_path());

        // Canonical Zero-DC equilibrium: output(+0.0) == +0.0 bit-for-bit.
        let (zl, zr) = vm_m_stp.step_frame(0.0, 0.0).unwrap();
        assert_eq!(zl.to_bits(), 0.0_f32.to_bits());
        assert_eq!(zr.to_bits(), 0.0_f32.to_bits());
        vm_m_stp.reset();

        let (mut ml, mut mr) = ([0.0_f32; 48], [0.0_f32; 48]);
        let (mut sl, mut sr) = ([0.0_f32; 48], [0.0_f32; 48]);
        vm_m_blk
            .process_block(&input, &input, &mut ml, &mut mr)
            .unwrap();
        vm_s_blk
            .process_block(&input, &input, &mut sl, &mut sr)
            .unwrap();

        let mut energy = 0.0_f32;
        for i in 0..48 {
            let (fl, fr) = vm_m_stp.step_frame(input[i], input[i]).unwrap();
            assert_eq!(
                ml[i].to_bits(),
                fl.to_bits(),
                "mono 0-ULP step==blk L@{i} ({tier:?}@{fs}/{mode:?})"
            );
            assert_eq!(
                mr[i].to_bits(),
                fr.to_bits(),
                "mono 0-ULP step==blk R@{i} ({tier:?}@{fs}/{mode:?})"
            );
            assert_eq!(ml[i].to_bits(), mr[i].to_bits(), "mono L==R@{i}");
            assert_eq!(
                ml[i].to_bits(),
                sl[i].to_bits(),
                "REQ-7.4 0-ULP mono 1Ch==stereo 2Ch L@{i} ({tier:?}@{fs}/{mode:?})"
            );
            assert_eq!(
                mr[i].to_bits(),
                sr[i].to_bits(),
                "REQ-7.4 0-ULP mono 1Ch==stereo 2Ch R@{i} ({tier:?}@{fs}/{mode:?})"
            );
            energy += ml[i].abs();
        }
        assert!(
            energy > 1.0e-3,
            "non-silent output expected ({tier:?}@{fs}/{mode:?})"
        );
    }

    // Exercise Node 0 + Node 2 Pooled Q with 0-ULP step==block parity and measurable delta.
    let mut vm_q_blk =
        SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(&bin_q_both, Tier::Lite, 48_000.0)
            .unwrap();
    let mut vm_q_stp =
        SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(&bin_q_both, Tier::Lite, 48_000.0)
            .unwrap();
    let mut vm_no_q =
        SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(&bin_stereo, Tier::Lite, 48_000.0)
            .unwrap();
    let (mut ql, mut qr, mut nl, mut nr) = ([0.0; 48], [0.0; 48], [0.0; 48], [0.0; 48]);
    vm_q_blk
        .process_block(&input, &input, &mut ql, &mut qr)
        .unwrap();
    vm_no_q
        .process_block(&input, &input, &mut nl, &mut nr)
        .unwrap();
    let mut q_delta = 0.0_f32;
    for i in 0..48 {
        let (sl, sr) = vm_q_stp.step_frame(input[i], input[i]).unwrap();
        assert_eq!(ql[i].to_bits(), sl.to_bits());
        assert_eq!(qr[i].to_bits(), sr.to_bits());
        q_delta = q_delta.max((ql[i] - nl[i]).abs());
    }
    assert!(
        q_delta > 1.0e-4,
        "Node 0/2 Pooled Q must alter output: delta={q_delta}"
    );
}

#[test]
fn test_v5_node1_mid_strip_feedback_lag_subtraction_zero_cycles_inactive_and_0ulp() {
    let bin_active_st = build_v5_mono_stereo_fixture(DNBN_FLAG_STEREO_OUT, 64.0, false);
    let bin_inactive_st = build_v5_mono_stereo_fixture(DNBN_FLAG_STEREO_OUT, 0.0, false);
    let bin_active_mo = build_v5_mono_stereo_fixture(DNBN_FLAG_SINGLE_INPUT, 64.0, false);

    let input: [f32; 160] = core::array::from_fn(|i| if i < 8 { 0.45 } else { 0.0 });

    let mode_cases = [
        (48_000.0_f32, RenderMode::Live, 2_usize),
        (48_000.0, RenderMode::Master, 4_usize),
        (192_000.0, RenderMode::Master, 2_usize),
        (384_000.0, RenderMode::Live, 1_usize),
    ];

    for (fs, mode, exp_m) in mode_cases {
        let mut vm_act_blk =
            SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(&bin_active_st, Tier::Lite, fs)
                .unwrap();
        let mut vm_act_stp =
            SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(&bin_active_st, Tier::Lite, fs)
                .unwrap();
        let mut vm_inact =
            SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(&bin_inactive_st, Tier::Lite, fs)
                .unwrap();
        let mut vm_mo_blk =
            SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(&bin_active_mo, Tier::Lite, fs)
                .unwrap();
        let mut vm_mo_stp =
            SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(&bin_active_mo, Tier::Lite, fs)
                .unwrap();

        for vm in [
            &mut vm_act_blk,
            &mut vm_act_stp,
            &mut vm_inact,
            &mut vm_mo_blk,
            &mut vm_mo_stp,
        ] {
            vm.set_render_mode(mode).unwrap();
        }
        assert_eq!(vm_act_blk.slab().cold().zoh.m_core, exp_m);
        assert!(vm_act_blk.slab().cold().node1_bridge.active);
        assert!(!vm_inact.slab().cold().node1_bridge.active);
        assert!(
            vm_act_blk.slab().cold().node1_bridge.tau_ring >= 53.0,
            "Node 1 tau_ring must stay >= 53 host samples ({fs}/{mode:?})"
        );

        let (mut al, mut ar) = ([0.0_f32; 160], [0.0_f32; 160]);
        let (mut il, mut ir) = ([0.0_f32; 160], [0.0_f32; 160]);
        let (mut ml, mut mr) = ([0.0_f32; 160], [0.0_f32; 160]);
        vm_act_blk
            .process_block(&input, &input, &mut al, &mut ar)
            .unwrap();
        vm_inact
            .process_block(&input, &input, &mut il, &mut ir)
            .unwrap();
        vm_mo_blk
            .process_block(&input, &input, &mut ml, &mut mr)
            .unwrap();

        let mut max_fb_delta = 0.0_f32;
        for i in 0..160 {
            let (sl, sr) = vm_act_stp.step_frame(input[i], input[i]).unwrap();
            let (msl, msr) = vm_mo_stp.step_frame(input[i], input[i]).unwrap();
            assert_eq!(al[i].to_bits(), sl.to_bits(), "Node 1 stereo 0-ULP L@{i}");
            assert_eq!(ar[i].to_bits(), sr.to_bits(), "Node 1 stereo 0-ULP R@{i}");
            assert_eq!(ml[i].to_bits(), msl.to_bits(), "Node 1 mono 0-ULP L@{i}");
            assert_eq!(mr[i].to_bits(), msr.to_bits(), "Node 1 mono 0-ULP R@{i}");
            assert_eq!(
                ml[i].to_bits(),
                al[i].to_bits(),
                "Node 1 mono==stereo L@{i}"
            );
            max_fb_delta = max_fb_delta.max((al[i] - il[i]).abs());
        }
        if fs <= 48_000.0 {
            assert!(
                max_fb_delta > 1.0e-4,
                "active Node 1 feedback must alter output ({fs}/{mode:?}): delta={max_fb_delta}"
            );
        }
    }
}

#[test]
fn test_v5_live_vs_master_tsyn_lfo_phase_parity_and_modal_poles_q8_across_backends() {
    let mut a0 = DnamBinBuildInput::default_arena0_lite();
    let meta_flags = SONA_META_OS2X
        | SONA_META_GRA_CONTROL_BUS
        | SONA_META_TRANSPORT_LFO
        | SONA_META_TRANSPORT_TAP_GAINS;
    a0.meta_and_pooled_pq.sona_meta_flags = U32::new(meta_flags);
    a0.meta_and_pooled_pq.cell_desc.cell_flags = U32::new(meta_flags);
    a0.meta_and_pooled_pq.cell_desc.tier_flags = U16::new(0x0003);
    a0.strip_0 = make_symmetric_strip(0);
    a0.l_modal_lite[0] = LModalSvfQuadWire::neutral();
    a0.l_modal_lite[0].log2_fc_hz = le_f32([7.0, 9.0, 11.0, 13.0]);
    a0.l_modal_lite[0].k_fp16 = fp16_arr([0.20, 0.30, 0.40, 0.50]);
    a0.l_modal_lite[0].b_gamma = le_f32([0.6; 4]);
    a0.l_modal_lite[0].w_lp_l = le_f32([0.5, 0.4, 0.3, 0.2]);
    a0.l_modal_lite[0].w_lp_r = a0.l_modal_lite[0].w_lp_l;
    a0.transport_lite = make_transport_quad(0);

    let mut gra = GraBaseWeights::zeros(GraTierProfile::Lite);
    gra.active = true;
    gra.xi_dim = 1;
    gra.w_in[0][0] = 1.0;
    gra.w_num[1][0] = 1.0;
    gra.v_proto[1][10] = 1.5; // slot 10 -> L_modal octave shift
    gra.dyn_gate.lfo_active_mask = 0x0F;
    gra.dyn_gate.w_lfo_base = [1.0; 4];
    gra.enforce_anchor_invariant();
    a0.control_bus =
        ControlBusV5Wire::from_gra_weights(&gra, [2.0, 4.0, 1.0, 3.0], [0.0; 4], 1.0).unwrap();

    let ctrl_desc = ControlClampDescriptor::range(0.1, 20.0, 2.0, 1, [0.0; 3]).to_wire();
    let mut tsyn_row = TempoSyncEntryWire::new_zeroed();
    tsyn_row.ctrl_idx = U16::new(0);
    tsyn_row.mode = 1; // RateHz
    tsyn_row.flags = U32::new(1);
    tsyn_row.declared_min = F32::new(0.1);
    tsyn_row.declared_max = F32::new(20.0);
    tsyn_row.div_ratio = F32::new(1.0);
    tsyn_row.bpm_factor = F32::new(1.0);
    tsyn_row.lobatto_anchors = [F32::new(0.1), F32::new(2.0), F32::new(20.0)];

    let mut a1 = Arena1FullDeltaWire::new_zeroed();
    a1.strip_1 = make_symmetric_strip(1);
    a1.l_modal_full[0] = a0.l_modal_lite[0];
    a1.l_modal_full[0].log2_fc_hz = le_f32([8.0, 10.0, 12.0, 13.5]);
    a1.transport_full = make_transport_quad(1);

    let bin = encode_dnam_bin(&DnamBinBuildInput {
        reference_sample_rate_hz: 48_000,
        header_flags: DNBN_FLAG_STEREO_OUT,
        ext_ring_pow2_frames: 0,
        ext_ring_lines: 0,
        ext_ring_format: 0,
        declared_max_delay_48k: 128,
        dc_blocker_pole_5hz: TANK_DC_BLOCKER_48K_F32,
        tail_time_ms: 0.0,
        switch_xfade_samples: 0,
        content_hash_prefix: [0; 8],
        controls: &[ctrl_desc],
        tsyn: &[tsyn_row],
        arena0: &a0,
        arena1: Some(&a1),
        arena2: None,
        arena3: None,
    })
    .unwrap();

    // 1. Live 2x vs Master exact TSYN Q0.192 LFO phase parity across 44.1..384 kHz.
    for &fs in &[44_100.0_f32, 48_000.0, 96_000.0, 192_000.0, 384_000.0] {
        let mut vm_live =
            SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(&bin, Tier::Lite, fs).unwrap();
        let mut vm_master =
            SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(&bin, Tier::Lite, fs).unwrap();
        vm_master.set_render_mode(RenderMode::Master).unwrap();

        let _ = vm_live.apply_tempo_bpm_with_subdiv(120.0, Some(3));
        let _ = vm_master.apply_tempo_bpm_with_subdiv(120.0, Some(3));
        let _ = vm_live.sync_transport_beat_phase(
            1.25,
            120.0,
            Some(3),
            0,
            TransportJumpPolicy::ImmediatePhaseLock,
        );
        let _ = vm_master.sync_transport_beat_phase(
            1.25,
            120.0,
            Some(3),
            0,
            TransportJumpPolicy::ImmediatePhaseLock,
        );

        let inp = [0.2_f32; 64];
        let (mut ll, mut lr, mut ml, mut mr) = ([0.0; 64], [0.0; 64], [0.0; 64], [0.0; 64]);
        vm_live.process_block(&inp, &inp, &mut ll, &mut lr).unwrap();
        vm_master
            .process_block(&inp, &inp, &mut ml, &mut mr)
            .unwrap();

        let ph_live = vm_live
            .slab()
            .cold()
            .ctrl_bus
            .as_ref()
            .unwrap()
            .lfo_phases_q192;
        let ph_master = vm_master
            .slab()
            .cold()
            .ctrl_bus
            .as_ref()
            .unwrap()
            .lfo_phases_q192;
        assert_eq!(
            ph_live, ph_master,
            "Live vs Master TSYN LFO Q0.192 phase must match bit-for-bit at {fs} Hz"
        );
    }

    // 2. DNPR modal_poles_q8() on SonaVm and DynamicSonaVm across compiled backends + 3 kHz retune.
    let mut vm =
        SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(&bin, Tier::Lite, 48_000.0).unwrap();
    let poles_lite = vm.modal_poles_q8();
    assert!(
        poles_lite[0].0 > 0 && poles_lite[0].1 > 0,
        "Lite L_modal poles must export non-zero (r_u8, f_u8): {:?}",
        poles_lite[0]
    );
    vm.set_control_physical(0, 18.0).unwrap();
    let _ = vm.step_frame(0.0, 0.0).unwrap();
    let poles_retuned = vm.modal_poles_q8();
    assert_ne!(
        poles_lite, poles_retuned,
        "3 kHz L_modal octave modulation must refresh modal_poles_q8()"
    );
    vm.switch_tier(Tier::Full).unwrap();
    let poles_full = vm.modal_poles_q8();
    assert_ne!(
        poles_full[8],
        (0, 0),
        "Full tier activates 16 L_modal poles"
    );

    let kinds: &[BackendKind] = &[
        BackendKind::Scalar,
        #[cfg(target_arch = "aarch64")]
        BackendKind::Neon,
        #[cfg(target_arch = "aarch64")]
        BackendKind::ArmSve2,
        #[cfg(target_arch = "aarch64")]
        BackendKind::ArmSme,
    ];
    for &kind in kinds {
        let mut dvm = DynamicSonaVm::open_with_backend(&bin, Tier::Lite, 48_000.0, kind).unwrap();
        assert_eq!(dvm.modal_poles_q8(), poles_lite);
        let _ = dvm.apply_tempo_bpm_with_subdivs(120.0, [Some(3), None, None, None]);
        let _ = dvm.sync_transport_beat_phases_poly(
            0.5,
            120.0,
            [Some(3), None, None, None],
            0x0F,
            [0; 4],
            TransportJumpPolicy::ImmediatePhaseLock,
        );
        dvm.set_render_mode(RenderMode::Master).unwrap();
        assert_eq!(dvm.get_latency_samples(), SONA_V5_MASTER_4X_PDC);
        dvm.switch_tier(Tier::Full).unwrap();
        assert_ne!(dvm.modal_poles_q8()[8], (0, 0));
    }
}

fn build_v5_active_strip_unity_fixture(lin_mix: f32, use_l2_readout: bool) -> Vec<u8> {
    let mut a0 = DnamBinBuildInput::default_arena0_lite();
    a0.meta_and_pooled_pq.pipeline_flags = U32::new(PIPE_CANONICAL_V5_SONA);
    a0.meta_and_pooled_pq.sona_meta_flags = U32::new(SONA_META_OS2X);
    a0.meta_and_pooled_pq.cell_desc.cell_flags = U32::new(SONA_META_OS2X);
    a0.meta_and_pooled_pq.cell_desc.tier_flags = U16::new(0x0001);
    a0.meta_and_pooled_pq.g_di_lr = [F32::new(0.0), F32::new(0.0)];

    // Pure unity active-strip cascade: S_0..S_3 all have drive = 2/3 (unity AlgADAA1 small-signal
    // gain matching lin_mix = 1.0) and configurable lin_mix; L_0..L_4 pass pure direct feed (c_u = 1).
    let mut s = SonaV5AtomicStripWire::identity();
    s.w_in_mid_fp16 = fp16_arr([1.0, 0.0, 0.0, 0.0]);
    s.w_in_side_fp16 = [U16::new(0); 4];
    for c in 0..5 {
        s.stages_l[c].c_lp_fp16 = [U16::new(0); 4];
        s.stages_l[c].c_bp_fp16 = [U16::new(0); 4];
        s.stages_l[c].c_u_fp16 = fp16_arr([1.0, 1.0, 1.0, 1.0]);
    }
    let drive_unity = 2.0_f32 / 3.0_f32;
    for c in 0..4 {
        s.stages_s[c].drive_fp16 = fp16_arr([drive_unity; 4]);
        s.stages_s[c].lin_mix_fp16 = fp16_arr([lin_mix; 4]);
    }
    s.w_ro_lr_f32 = [[F32::new(0.0); 24]; 2];
    // Orthogonal readout: L_2 HP lane 0 is index 8, L_4 HP lane 0 is index 20 (since L_c has c_u=1,
    // c_lp=0, c_bp=0, the direct bypass emerges on LP/BP/HP? Wait: in SVF readout, u_out = c_lp*lp
    // + c_bp*bp + c_u*u, and readout taps are [lp, bp, hp] where hp = u - k*bp - lp; with g->0,
    // hp == u! So set log2_fc_hz to 3.5 (~11 Hz) and read HP tap, OR read LP with fc=nyq? Even
    // simpler: with log2_fc_hz = 3.5 (11.3 Hz) -> g ~ 1e-4, wait no, at 100 Hz HP of 11 Hz has 0.05 dB!
    // Wait: exact all-frequency unity tap on [LP, BP, HP] is LP + k*BP + HP = u identically!)
    let k_val = 1.0_f32;
    for c in 0..5 {
        s.stages_l[c].k_fp16 = fp16_arr([k_val; 4]);
    }
    let base = if use_l2_readout { 0 } else { 12 };
    // LP[0] + k * BP[0] + HP[0] == u identically at all frequencies & all sample rates!
    s.w_ro_lr_f32[0][base] = F32::new(1.0);
    s.w_ro_lr_f32[0][base + 4] = F32::new(k_val);
    s.w_ro_lr_f32[0][base + 8] = F32::new(1.0);
    s.w_ro_lr_f32[1][base] = F32::new(1.0);
    s.w_ro_lr_f32[1][base + 4] = F32::new(k_val);
    s.w_ro_lr_f32[1][base + 8] = F32::new(1.0);

    a0.strip_0 = s;
    a0.t_dense_lite.fir_l[0] = F32::new(0.0);
    a0.t_dense_lite.fir_r[0] = F32::new(0.0);
    a0.control_bus.tank_dry_mix_fp16 = fp16_val(1.0);

    encode_dnam_bin(&DnamBinBuildInput {
        reference_sample_rate_hz: 48_000,
        header_flags: DNBN_FLAG_STEREO_OUT,
        ext_ring_pow2_frames: 0,
        ext_ring_lines: 0,
        ext_ring_format: 0,
        declared_max_delay_48k: 64,
        dc_blocker_pole_5hz: TANK_DC_BLOCKER_48K_F32,
        tail_time_ms: 0.0,
        switch_xfade_samples: 0,
        content_hash_prefix: [0; 8],
        controls: &[],
        tsyn: &[],
        arena0: &a0,
        arena1: None,
        arena2: None,
        arena3: None,
    })
    .expect("encode v5 active-strip unity fixture")
}

/// verify[arch.bounce.oversampling]
/// verify[dsp.router.signal-flow]
#[test]
fn test_v5_single_weight_multirate_active_strip_passband_parity_under_0_06_db() {
    let rates: [(f32, usize, usize); 8] = [
        (44_100.0, SONA_V5_LIVE_2X_PDC, SONA_V5_MASTER_4X_PDC),
        (48_000.0, SONA_V5_LIVE_2X_PDC, SONA_V5_MASTER_4X_PDC),
        (88_200.0, SONA_V5_LIVE_2X_PDC, SONA_V5_MASTER_4X_PDC),
        (96_000.0, SONA_V5_LIVE_2X_PDC, SONA_V5_MASTER_4X_PDC),
        (176_400.0, SONA_V5_LIVE_2X_PDC, SONA_V5_MASTER_2X_PDC),
        (192_000.0, SONA_V5_LIVE_2X_PDC, SONA_V5_MASTER_2X_PDC),
        (352_800.0, SONA_V5_BYPASS_1X_PDC, SONA_V5_BYPASS_1X_PDC),
        (384_000.0, SONA_V5_BYPASS_1X_PDC, SONA_V5_BYPASS_1X_PDC),
    ];
    let probe_freqs: [f64; 6] = [1_000.0, 5_000.0, 10_000.0, 15_000.0, 18_000.0, 20_000.0];
    let amp = 1.0e-3_f64;
    let warmup = 160_usize;
    let meas = 512_usize;
    let total = warmup + meas;

    for use_l2 in [false, true] {
        for &lin_mix in &[0.0_f32, 0.5_f32, 1.0_f32] {
            let bin = build_v5_active_strip_unity_fixture(lin_mix, use_l2);
            let mut global_min_db = f64::INFINITY;
            let mut global_max_db = f64::NEG_INFINITY;

            for &(sr, exp_live_pdc, exp_master_pdc) in &rates {
                for (mode, exp_pdc) in [
                    (RenderMode::Live, exp_live_pdc),
                    (RenderMode::Master, exp_master_pdc),
                ] {
                    let mut vm =
                        SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(&bin, Tier::Lite, sr)
                            .unwrap();
                    vm.set_render_mode(mode).unwrap();
                    assert_eq!(vm.get_latency_samples(), exp_pdc);

                    for &f_target in &probe_freqs {
                        vm.reset();
                        let sr64 = f64::from(sr);
                        // Coherent DFT bin <= f_target so window leakage is identically zero.
                        let k_bin = ((f_target * (meas as f64) / sr64).floor()).max(1.0);
                        let f_coh = k_bin * sr64 / (meas as f64);
                        let omega = core::f64::consts::TAU * f_coh / sr64;

                        let inp: Vec<f32> = (0..total)
                            .map(|n| (amp * (omega * (n as f64)).sin()) as f32)
                            .collect();
                        let mut out_l = vec![0.0_f32; total];
                        let mut out_r = vec![0.0_f32; total];
                        vm.process_block(&inp, &inp, &mut out_l, &mut out_r)
                            .unwrap();

                        let mut re = 0.0_f64;
                        let mut im = 0.0_f64;
                        for n in warmup..total {
                            let y = f64::from(out_l[n]);
                            let ang = omega * (n as f64);
                            re += y * ang.cos();
                            im -= y * ang.sin();
                        }
                        let mag = 2.0 * (re * re + im * im).sqrt() / (meas as f64);
                        let db = 20.0 * (mag / amp).log10();
                        global_min_db = global_min_db.min(db);
                        global_max_db = global_max_db.max(db);
                        assert!(
                            db.abs() < 0.055,
                            "SonaVm flatness exceeded: l2={use_l2} lin_mix={lin_mix} sr={sr} mode={mode:?} f={f_coh:.1} Hz -> {db:+.4} dB"
                        );
                    }
                }
            }

            let spread_db = global_max_db - global_min_db;
            assert!(
                spread_db < 0.06,
                "SonaVm cross-rate/mode parity spread exceeded: l2={use_l2} lin_mix={lin_mix} spread={spread_db:.4} dB (min={global_min_db:+.4}, max={global_max_db:+.4})"
            );
        }
    }
}
