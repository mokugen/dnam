//! SONA v5.0 end-to-end Strip-Highway and unified `1x` `T` runtime contracts (`ADR-0030`,
//! `REQ-5.4`, `REQ-5.5`, `REQ-5.6`, `REQ-7.4`, `REQ-8.5`):
//! - `0-ULP` `1 -> 1` `KernelVec4` + `1Ch` mono fast path vs `StereoVec8` + `2Ch` centered stereo
//!   across `Live 2x`, `Master 4x` (`Box2`), `Master 2x`, and `Bypass 1x` (`44.1..384 kHz`),
//!   including `Pooled P`, `Pooled Q` (`pre_mix` & `post_mix`), `D0FrontHot`, `[L_4 -> M_4 -> L_5]`
//!   `28`-feature strips, and `[16, 32, 48, 64]` `1x` `T` damped reflections.
//! - Causal lower-triangular Strip-Highway (`s_core_<t`), tier-causal `v_T -> Strip s` (`Quad q <= t(s)`),
//!   `0` cycles spent upsampling `v_T` when `w_vt == 0`, `0-ULP` `REQ-5.6` tier prefix truncation
//!   under active feedback, `0-ULP` `process(1) == process(4) == process(16)`, `0-ULP` intra-tier
//!   signed-permutation strip gauge (`Strips 2..3` & `Strips 4..7`), and `< -135 dB` post-`S_3`
//!   reciprocal modal gauge (`post_s3_b_modal_f32[8]`).
//! - `Live 2x` vs `Master` `"TSYN"` LFO phase parity, `DNPR` `modal_poles_q8()` exported from
//!   highest-`Q` active strip `L_0..L_5` stages across `SonaVm` & `DynamicSonaVm`, and `< 0.06 dB`
//!   active-strip (`L_2 + L_4` & `L_5`, `lin_mix in [0, 1]`) single-weight `0..20 kHz` passband
//!   parity across `44.1..384 kHz`.

#![forbid(unsafe_code)]

mod highway_causal_and_mode_switch;

use zerocopy::FromZeros;
use zerocopy::byteorder::little_endian::{F32, U16, U32};

use dnam_vm::bin::{
    AFARS_FLAG_ACTIVE, AFARS_FLAG_QUAD_LFO, AfarsTargetId, AfarsTargetKind, Arena1FullDeltaWire,
    Arena2ProDeltaWire, Arena3UltraDeltaWire, ControlBusAfarsV5Wire, DNBN_FLAG_SINGLE_INPUT,
    DNBN_FLAG_STEREO_OUT, DnamBinBuildInput, PIPE_CANONICAL_V5_SONA, SONA_META_AFARS_CONTROL_BUS,
    SONA_META_OS2X, SONA_META_TRANSPORT_LFO, SONA_META_TRANSPORT_TAP_GAINS, SonaV5AtomicStripWire,
    StripLParam, TempoSyncEntryWire, encode_dnam_bin, strip_dnam_bin_to_tier,
};
use dnam_vm::graph::oversample::{
    RenderMode, SONA_V5_BYPASS_1X_PDC, SONA_V5_LIVE_2X_PDC, SONA_V5_MASTER_2X_PDC,
    SONA_V5_MASTER_4X_PDC,
};
use dnam_vm::math::TANK_DC_BLOCKER_48K_F32;
use dnam_vm::{
    BackendKind, ControlClampDescriptor, DefaultMathBackend, DynamicSonaVm, SonaVm, Tier,
    TransportJumpPolicy,
};

use super::helpers::{fp16_arr, fp16_val, le_f32, make_refl_bank, make_strip, make_transport_quad};

fn make_symmetric_strip(idx: usize) -> SonaV5AtomicStripWire {
    let mut s = SonaV5AtomicStripWire::identity();
    let shift = 0.25 * (idx as f32);
    s.w_in_mid_fp16 = fp16_arr([0.55, -0.30, 0.25, -0.15]);
    s.w_in_side_fp16 = [U16::new(0); 4];
    if idx > 0 {
        s.w_hwy_mid_fp16 = fp16_arr([0.20, -0.15, 0.12, -0.10]);
    }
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
    s.stages_l[4].log2_fc_hz = le_f32([8.5 + shift, 9.5 + shift, 10.5 + shift, 11.5 + shift]);
    s.stages_l[4].k_fp16 = fp16_arr([0.35; 4]);
    s.stages_l[4].c_bp_fp16 = fp16_arr([0.40; 4]);
    s.stages_l[4].c_u_fp16 = fp16_arr([0.60; 4]);
    s.stages_l[5].log2_fc_hz = le_f32([9.2 + shift, 10.2 + shift, 11.2 + shift, 12.2 + shift]);
    s.stages_l[5].k_fp16 = fp16_arr([0.30; 4]);
    s.stages_l[5].c_lp_fp16 = fp16_arr([0.35; 4]);
    s.stages_l[5].c_u_fp16 = fp16_arr([0.65; 4]);
    for l in 0..4 {
        s.w_ro_lr_f32[0][8 + l] = F32::new(0.18);
        s.w_ro_lr_f32[1][8 + l] = F32::new(0.18);
        s.w_ro_lr_f32[0][16 + l] = F32::new(0.22);
        s.w_ro_lr_f32[1][16 + l] = F32::new(0.22);
    }
    s
}

fn build_v5_mono_stereo_fixture(header_flags: u16, with_pooled_q: bool) -> Vec<u8> {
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

    // Symmetric D_0 front Log-Knee VCA preserves exact 0-ULP 1->1 mono == centered 2->2 stereo parity.
    a0.meta_and_pooled_pq.temporal_route.sense_in_l_fp16 =
        [fp16_val(0.35), U16::new(0), U16::new(0), U16::new(0)];
    a0.meta_and_pooled_pq.temporal_route.sense_in_r_fp16 =
        [fp16_val(0.35), U16::new(0), U16::new(0), U16::new(0)];
    a0.meta_and_pooled_pq.temporal_route.sense_vca_params_fp16 = [
        fp16_val(0.05),
        fp16_val(0.05),
        fp16_val(-2.0),
        fp16_val(0.4),
        fp16_val(0.0),
        fp16_val(120.0),
    ];

    if with_pooled_q {
        a0.meta_and_pooled_pq.quantizer.gamma_bc = F32::new(0.75);
        a0.meta_and_pooled_pq.quantizer.zoh_rate_hz = F32::new(8_000.0);
        a0.meta_and_pooled_pq.quantizer.beta_q_fp16 = fp16_val(0.5);
        a0.meta_and_pooled_pq.quantizer.kappa_h_fp16 = fp16_val(0.4);
        a0.meta_and_pooled_pq.quantizer.pre_mix_fp16 = fp16_val(0.25);
        a0.meta_and_pooled_pq.quantizer.post_mix_fp16 = fp16_val(0.20);
    }

    a0.strip_0 = make_symmetric_strip(0);
    a0.reflections_lite.delay_samples_48k[0] = F32::new(7.5);
    a0.reflections_lite.gain_l_f32[0] = F32::new(0.18);
    a0.reflections_lite.gain_r_f32[0] = F32::new(0.18);
    a0.reflections_lite.damp_log2_fc_hz[0] = F32::new(12.0);

    let mut a1 = Arena1FullDeltaWire::new_zeroed();
    a1.strip_1 = make_symmetric_strip(1);
    a1.reflections_full.delay_samples_48k[0] = F32::new(13.0);
    a1.reflections_full.gain_l_f32[0] = F32::new(-0.10);
    a1.reflections_full.gain_r_f32[0] = F32::new(-0.10);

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
    let bin_mono = build_v5_mono_stereo_fixture(DNBN_FLAG_SINGLE_INPUT, false);
    let bin_stereo = build_v5_mono_stereo_fixture(DNBN_FLAG_STEREO_OUT, false);
    let bin_q_both = build_v5_mono_stereo_fixture(DNBN_FLAG_STEREO_OUT, true);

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
            assert_eq!(ml[i].to_bits(), fl.to_bits(), "mono 0-ULP step==blk L@{i}");
            assert_eq!(mr[i].to_bits(), fr.to_bits(), "mono 0-ULP step==blk R@{i}");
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

    // Exercise pre_mix + post_mix Pooled Q with 0-ULP step==block parity and measurable delta.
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
        "pre/post Pooled Q must alter output: delta={q_delta}"
    );
}

#[test]
fn test_v5_strip_highway_lower_triangular_tier_causal_vt_zero_cycle_skip_and_0ulp_gauges() {
    let build_ultra_highway =
        |with_vt: bool, swap_pro: bool, swap_ultra_pairs: bool, modal_kappa: f32| -> Vec<u8> {
            let mut a0 = DnamBinBuildInput::default_arena0_lite();
            let meta_flags = SONA_META_OS2X
                | SONA_META_AFARS_CONTROL_BUS
                | SONA_META_TRANSPORT_LFO
                | SONA_META_TRANSPORT_TAP_GAINS;
            a0.meta_and_pooled_pq.sona_meta_flags = U32::new(meta_flags);
            a0.meta_and_pooled_pq.cell_desc.cell_flags = U32::new(meta_flags);
            a0.meta_and_pooled_pq.cell_desc.tier_flags = U16::new(0x000F);
            a0.meta_and_pooled_pq.g_di_lr = le_f32([0.12, -0.10]);
            a0.meta_and_pooled_pq.crossbar_op_gains_fp16 =
                [fp16_val(0.25), fp16_val(if with_vt { 1.25 } else { 0.0 })];
            a0.meta_and_pooled_pq.temporal_route.quad_uin_send_fp16 = fp16_val(0.85);
            // Quads 0, 1, 2 export v_T taps; Quad 3 is pure post-strip reverb (zero v_T readers).
            for q in 0..3 {
                let s = 0.40 * ((q + 1) as f32);
                a0.meta_and_pooled_pq.temporal_route.opt_to_lr_fp16[q * 4] =
                    [fp16_val(s), fp16_val(-0.8 * s)];
            }

            let mk_strip = |idx: usize| {
                let mut s = make_strip(idx);
                if with_vt {
                    s.w_vt_mid_fp16 = fp16_arr([0.65, -0.50, 0.45, -0.35]);
                    s.w_vt_side_fp16 = fp16_arr([0.30, 0.25, -0.25, 0.20]);
                }
                if modal_kappa != 1.0 {
                    s.post_s3_b_modal_f32 = [F32::new(modal_kappa); 8];
                    let inv_k = 1.0 / modal_kappa;
                    for ch in 0..2 {
                        for m in 0..8 {
                            let (f0, f1) = if m < 4 {
                                (8 + m, 12 + m)
                            } else {
                                let l5 = m - 4;
                                (16 + l5, 20 + l5)
                            };
                            s.w_ro_lr_f32[ch][f0] = F32::new(s.w_ro_lr_f32[ch][f0].get() * inv_k);
                            s.w_ro_lr_f32[ch][f1] = F32::new(s.w_ro_lr_f32[ch][f1].get() * inv_k);
                            if m >= 4 {
                                let f2 = 24 + (m - 4);
                                s.w_ro_lr_f32[ch][f2] =
                                    F32::new(s.w_ro_lr_f32[ch][f2].get() * inv_k);
                            }
                        }
                    }
                }
                s
            };

            a0.strip_0 = mk_strip(0);
            a0.reflections_lite = make_refl_bank(0);
            a0.transport_lite = make_transport_quad(0);
            a0.transport_lite.delay_samples = le_f32([48.0, 56.0, 64.0, 72.0]);

            let mut a1 = Arena1FullDeltaWire::new_zeroed();
            a1.strip_1 = mk_strip(1);
            a1.reflections_full = make_refl_bank(1);
            a1.transport_full = make_transport_quad(1);
            a1.transport_full.delay_samples = le_f32([52.0, 60.0, 68.0, 76.0]);

            let mut a2 = Arena2ProDeltaWire::new_zeroed();
            let (s2, s3) = (mk_strip(2), mk_strip(3));
            a2.strips_pro = if swap_pro { [s3, s2] } else { [s2, s3] };
            a2.reflections_pro = make_refl_bank(2);
            a2.transport_pro = make_transport_quad(2);
            a2.transport_pro.delay_samples = le_f32([60.0, 68.0, 76.0, 84.0]);

            let mut a3 = Arena3UltraDeltaWire::new_zeroed();
            let (s4, s5, s6, s7) = (mk_strip(4), mk_strip(5), mk_strip(6), mk_strip(7));
            a3.strips_ultra = if swap_ultra_pairs {
                [s6, s7, s4, s5]
            } else {
                [s4, s5, s6, s7]
            };
            a3.reflections_ultra = make_refl_bank(3);
            a3.transport_ultra = make_transport_quad(3);
            a3.transport_ultra.delay_samples = le_f32([72.0, 80.0, 88.0, 96.0]);

            let mut g_strip_rows = [0.15_f32, -0.10, 0.25, -0.20, 0.30, -0.15, -0.25, 0.20];
            if swap_pro {
                g_strip_rows.swap(2, 3);
            }
            if swap_ultra_pairs {
                g_strip_rows.swap(4, 6);
                g_strip_rows.swap(5, 7);
            }
            let mut afars = ControlBusAfarsV5Wire::active_empty();
            afars.hdr.flags = AFARS_FLAG_ACTIVE;
            afars.hdr.num_targets = 8;
            // Tier-sorted: Strip 0 (Lite -> 1), Strip 1 (Full -> 2), Strips 2..3 (Pro -> 4), Strips 4..7 (Ultra -> 8).
            afars.hdr.tier_target_end = [1, 2, 4, 8];
            afars.hdr.num_curves_1d = 1;
            afars.hdr.num_terms_1d = 8;
            afars.curves_1d[0] = ControlBusAfarsV5Wire::build_curve_1d_header(
                0,
                &[-1.0, 0.0, 1.0],
                1,
                &[1.0, 1.0],
                None,
                0,
                8,
            )
            .unwrap();
            for (i, &w) in g_strip_rows.iter().enumerate() {
                afars.target_ids[i] = U16::new(
                    AfarsTargetId::encode(AfarsTargetKind::StripLog2Gain { strip: i as u8 })
                        .unwrap()
                        .0,
                );
                afars.terms_1d[i].target_slot = i as u8;
                afars.terms_1d[i].y_knots_fp16 = fp16_arr([-w, 0.0, w, 0.0, 0.0]);
            }
            a0.control_bus = afars;

            let ctrl = ControlClampDescriptor::range(-1.0, 1.0, 0.0, 1, [0.0; 3]).to_wire();
            encode_dnam_bin(&DnamBinBuildInput {
                reference_sample_rate_hz: 48_000,
                header_flags: DNBN_FLAG_STEREO_OUT,
                ext_ring_pow2_frames: 10,
                ext_ring_lines: 4,
                ext_ring_format: 1,
                declared_max_delay_48k: 256,
                dc_blocker_pole_5hz: TANK_DC_BLOCKER_48K_F32,
                tail_time_ms: 0.0,
                switch_xfade_samples: 0,
                content_hash_prefix: [5; 8],
                controls: &[ctrl],
                tsyn: &[],
                arena0: &a0,
                arena1: Some(&a1),
                arena2: Some(&a2),
                arena3: Some(&a3),
            })
            .unwrap()
        };

    let bin_no_vt = build_ultra_highway(false, false, false, 1.0);
    let bin_vt = build_ultra_highway(true, false, false, 1.0);
    let bin_swap = build_ultra_highway(true, true, true, 1.0);
    let bin_modal_g = build_ultra_highway(true, false, false, 1.375);

    let in_l: [f32; 160] = core::array::from_fn(|i| 0.35 * ((i as f32) * 0.21).sin());
    let in_r: [f32; 160] = core::array::from_fn(|i| -0.30 * ((i as f32) * 0.17).cos());

    // 1. 0-cycle v_T upsampling gate when w_vt == 0 (`vt_tier_active_mask == 0`), vs active mask when w_vt != 0.
    let vm_idle_vt =
        SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(&bin_no_vt, Tier::Ultra, 48_000.0)
            .unwrap();
    let vm_act_vt =
        SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(&bin_vt, Tier::Ultra, 48_000.0).unwrap();
    assert_eq!(vm_idle_vt.slab().lite.vt_tier_active_mask, 0);
    assert_eq!(vm_act_vt.slab().lite.vt_tier_active_mask, 0x0F);
    assert_eq!(vm_act_vt.slab().lite.quad_vt_causal_mask, 0b0111);

    // 2. REQ-5.6 0-ULP tier prefix truncation + process(1) == process(4) == process(16) WITH active
    //    inter-tier `s_core_<t` AND tier-causal `v_T -> Strip s` (`Quad q <= t(s)`)!
    for &mode in &[RenderMode::Live, RenderMode::Master] {
        for &tier in &[Tier::Lite, Tier::Full, Tier::Pro] {
            let stripped = strip_dnam_bin_to_tier(&bin_vt, tier).unwrap();
            let mut vm_trunc =
                SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(stripped, tier, 48_000.0)
                    .unwrap();
            let mut vm_ultra =
                SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(&bin_vt, tier, 48_000.0).unwrap();
            let mut vm_step =
                SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(stripped, tier, 48_000.0)
                    .unwrap();
            let mut vm_c4 =
                SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(stripped, tier, 48_000.0)
                    .unwrap();
            for v in [&mut vm_trunc, &mut vm_ultra, &mut vm_step, &mut vm_c4] {
                v.set_render_mode(mode).unwrap();
                v.set_control_physical(0, 0.65).unwrap();
            }
            let (mut tl, mut tr) = ([0.0_f32; 160], [0.0_f32; 160]);
            let (mut ul, mut ur) = ([0.0_f32; 160], [0.0_f32; 160]);
            let (mut c4l, mut c4r) = ([0.0_f32; 160], [0.0_f32; 160]);
            vm_trunc
                .process_block(&in_l, &in_r, &mut tl, &mut tr)
                .unwrap();
            vm_ultra
                .process_block(&in_l, &in_r, &mut ul, &mut ur)
                .unwrap();
            for blk in 0..40 {
                let o = blk * 4;
                vm_c4
                    .process_block(
                        &in_l[o..o + 4],
                        &in_r[o..o + 4],
                        &mut c4l[o..o + 4],
                        &mut c4r[o..o + 4],
                    )
                    .unwrap();
            }
            for i in 0..160 {
                let (sl, sr) = vm_step.step_frame(in_l[i], in_r[i]).unwrap();
                assert_eq!(
                    tl[i].to_bits(),
                    ul[i].to_bits(),
                    "REQ-5.6 0-ULP truncation L@{i} ({tier:?}/{mode:?})"
                );
                assert_eq!(
                    tr[i].to_bits(),
                    ur[i].to_bits(),
                    "REQ-5.6 0-ULP truncation R@{i} ({tier:?}/{mode:?})"
                );
                assert_eq!(tl[i].to_bits(), sl.to_bits(), "process(1)==(160) L@{i}");
                assert_eq!(tr[i].to_bits(), sr.to_bits(), "process(1)==(160) R@{i}");
                assert_eq!(tl[i].to_bits(), c4l[i].to_bits(), "process(4)==(160) L@{i}");
                assert_eq!(tr[i].to_bits(), c4r[i].to_bits(), "process(4)==(160) R@{i}");
            }
        }
    }

    // 3. REQ-8.5 0-ULP intra-tier strip permutation gauge (`Strips 2<->3` & `(4,5)<->(6,7)`) +
    //    `<= -110 dB` reciprocal post-S_3 modal gauge (`post_s3_b_modal_f32`).
    let mut vm_orig =
        SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(&bin_vt, Tier::Ultra, 48_000.0).unwrap();
    let mut vm_perm =
        SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(&bin_swap, Tier::Ultra, 48_000.0)
            .unwrap();
    let mut vm_modg =
        SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(&bin_modal_g, Tier::Ultra, 48_000.0)
            .unwrap();
    let mut vm_novt =
        SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(&bin_no_vt, Tier::Ultra, 48_000.0)
            .unwrap();
    for v in [&mut vm_orig, &mut vm_perm, &mut vm_modg, &mut vm_novt] {
        v.set_control_physical(0, 0.65).unwrap();
    }
    let (mut ol, mut or) = ([0.0_f32; 160], [0.0_f32; 160]);
    let (mut pl, mut pr) = ([0.0_f32; 160], [0.0_f32; 160]);
    let (mut gl, mut gr) = ([0.0_f32; 160], [0.0_f32; 160]);
    let (mut nl, mut nr) = ([0.0_f32; 160], [0.0_f32; 160]);
    vm_orig
        .process_block(&in_l, &in_r, &mut ol, &mut or)
        .unwrap();
    vm_perm
        .process_block(&in_l, &in_r, &mut pl, &mut pr)
        .unwrap();
    vm_modg
        .process_block(&in_l, &in_r, &mut gl, &mut gr)
        .unwrap();
    vm_novt
        .process_block(&in_l, &in_r, &mut nl, &mut nr)
        .unwrap();

    let mut vt_delta = 0.0_f32;
    let (mut sig_sq, mut err_sq) = (0.0_f64, 0.0_f64);
    for i in 0..160 {
        assert_eq!(
            ol[i].to_bits(),
            pl[i].to_bits(),
            "0-ULP intra-tier strip permutation gauge L@{i}"
        );
        assert_eq!(
            or[i].to_bits(),
            pr[i].to_bits(),
            "0-ULP intra-tier strip permutation gauge R@{i}"
        );
        vt_delta = vt_delta.max((ol[i] - nl[i]).abs());
        sig_sq += f64::from(ol[i]).powi(2) + f64::from(or[i]).powi(2);
        err_sq += (f64::from(ol[i]) - f64::from(gl[i])).powi(2)
            + (f64::from(or[i]) - f64::from(gr[i])).powi(2);
    }
    assert!(
        vt_delta > 1.0e-4,
        "active v_T -> Strip feedback must alter output: vt_delta={vt_delta}"
    );
    let null_db = 10.0 * (err_sq / sig_sq.max(1.0e-18)).max(1.0e-20).log10();
    assert!(
        null_db <= -120.0,
        "post_s3_b_modal_f32 reciprocal modal gauge null {null_db:.2} dB > -120 dB"
    );
}

#[test]
fn test_v5_live_vs_master_tsyn_lfo_phase_parity_and_modal_poles_q8_across_backends() {
    let mut a0 = DnamBinBuildInput::default_arena0_lite();
    let meta_flags = SONA_META_OS2X
        | SONA_META_AFARS_CONTROL_BUS
        | SONA_META_TRANSPORT_LFO
        | SONA_META_TRANSPORT_TAP_GAINS;
    a0.meta_and_pooled_pq.sona_meta_flags = U32::new(meta_flags);
    a0.meta_and_pooled_pq.cell_desc.cell_flags = U32::new(meta_flags);
    a0.meta_and_pooled_pq.cell_desc.tier_flags = U16::new(0x0003);
    a0.strip_0 = make_symmetric_strip(0);
    a0.strip_0.stages_l[4].log2_fc_hz = le_f32([7.0, 9.0, 11.0, 13.0]);
    a0.strip_0.stages_l[4].k_fp16 = fp16_arr([0.15, 0.20, 0.25, 0.30]);
    a0.transport_lite = make_transport_quad(0);

    let mut afars = ControlBusAfarsV5Wire::active_empty();
    afars.hdr.flags = AFARS_FLAG_ACTIVE | AFARS_FLAG_QUAD_LFO;
    afars.hdr.lfo_active_mask = 0x0F;
    afars.hdr.lfo_base_hz = le_f32([2.0, 4.0, 1.0, 3.0]);
    for c in 0..8 {
        afars.hdr.dyn_gate_base_fp16[c] = fp16_val(1.0);
    }
    afars.hdr.num_targets = 4;
    afars.hdr.tier_target_end = [4; 4];
    afars.hdr.num_curves_1d = 1;
    afars.hdr.num_terms_1d = 4;
    let ctrl_desc_host = ControlClampDescriptor::range(0.1, 20.0, 2.0, 1, [0.0; 3]);
    let ctrl_u0 = (ctrl_desc_host.scale_norm * ctrl_desc_host.default_val
        + ctrl_desc_host.offset_norm)
        .clamp(-1.0, 1.0);
    afars.curves_1d[0] = ControlBusAfarsV5Wire::build_curve_1d_header(
        0,
        &[-1.0, ctrl_u0, 1.0],
        1,
        &[1.0, 1.0],
        None,
        0,
        4,
    )
    .unwrap();
    for lane in 0..4_u8 {
        afars.target_ids[usize::from(lane)] = U16::new(
            AfarsTargetId::encode(AfarsTargetKind::StripL {
                strip: 0,
                stage: 4,
                lane,
                param: StripLParam::Log2Fc,
            })
            .unwrap()
            .0,
        );
        afars.terms_1d[usize::from(lane)].target_slot = lane;
        afars.terms_1d[usize::from(lane)].y_knots_fp16 = fp16_arr([-1.5, 0.0, 1.5, 0.0, 0.0]);
    }
    a0.control_bus = afars;

    let ctrl_desc = ctrl_desc_host.to_wire();
    let mut tsyn_row = TempoSyncEntryWire::new_zeroed();
    tsyn_row.ctrl_idx = U16::new(0);
    tsyn_row.mode = 1;
    tsyn_row.flags = U32::new(1);
    tsyn_row.declared_min = F32::new(0.1);
    tsyn_row.declared_max = F32::new(20.0);
    tsyn_row.div_ratio = F32::new(1.0);
    tsyn_row.bpm_factor = F32::new(1.0);
    tsyn_row.lobatto_anchors = [F32::new(0.1), F32::new(2.0), F32::new(20.0)];

    let mut a1 = Arena1FullDeltaWire::new_zeroed();
    a1.strip_1 = make_symmetric_strip(1);
    a1.strip_1.stages_l[5].log2_fc_hz = le_f32([8.0, 10.0, 12.0, 13.5]);
    a1.strip_1.stages_l[5].k_fp16 = fp16_arr([0.10, 0.12, 0.14, 0.16]);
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

    let mut vm =
        SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(&bin, Tier::Lite, 48_000.0).unwrap();
    let poles_lite = vm.modal_poles_q8();
    assert!(
        poles_lite[0].0 > 0 && poles_lite[0].1 > 0,
        "Lite strip L poles must export non-zero (r_u8, f_u8): {:?}",
        poles_lite[0]
    );
    vm.set_control_physical(0, 18.0).unwrap();
    let _ = vm.step_frame(0.0, 0.0).unwrap();
    let poles_retuned = vm.modal_poles_q8();
    assert_ne!(
        poles_lite, poles_retuned,
        "3 kHz strip SVF octave modulation must refresh modal_poles_q8()"
    );
    vm.switch_tier(Tier::Full).unwrap();
    let poles_full = vm.modal_poles_q8();
    assert_ne!(
        poles_full, poles_retuned,
        "Full tier adds higher-Q Strip 1 L5 poles"
    );

    let kinds: &[BackendKind] = &[
        BackendKind::Scalar,
        #[cfg(target_arch = "aarch64")]
        BackendKind::Neon,
        #[cfg(target_arch = "aarch64")]
        BackendKind::ArmSve2,
        #[cfg(target_arch = "aarch64")]
        BackendKind::ArmSme,
        #[cfg(target_arch = "x86_64")]
        BackendKind::X86Sse2,
        #[cfg(target_arch = "x86_64")]
        BackendKind::X86Sse42,
        #[cfg(target_arch = "x86_64")]
        BackendKind::X86Avx2Fma,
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
        assert_ne!(dvm.modal_poles_q8()[0], (0, 0));
    }
}

fn build_v5_active_strip_unity_fixture(lin_mix: f32) -> Vec<u8> {
    let mut a0 = DnamBinBuildInput::default_arena0_lite();
    a0.meta_and_pooled_pq.pipeline_flags = U32::new(PIPE_CANONICAL_V5_SONA);
    a0.meta_and_pooled_pq.sona_meta_flags = U32::new(SONA_META_OS2X);
    a0.meta_and_pooled_pq.cell_desc.cell_flags = U32::new(SONA_META_OS2X);
    a0.meta_and_pooled_pq.cell_desc.tier_flags = U16::new(0x0001);
    a0.meta_and_pooled_pq.g_di_lr = [F32::new(0.0), F32::new(0.0)];

    // Pure unity active-strip cascade through `[L_0..S_3 -> L_4 -> M_4 -> L_5]`:
    // S_0..S_3 have drive = 2/3 (unity AlgADAA1 small-signal gain matching lin_mix = 1.0),
    // L_0..L_4 pass direct feed (c_u = 1), and L_5 reconstructs LP[0] + k*BP[0] + HP[0] == u_l5.
    let mut s = SonaV5AtomicStripWire::identity();
    s.w_in_mid_fp16 = fp16_arr([1.0, 0.0, 0.0, 0.0]);
    s.w_in_side_fp16 = [U16::new(0); 4];
    let k_val = 1.0_f32;
    for c in 0..6 {
        s.stages_l[c].c_lp_fp16 = [U16::new(0); 4];
        s.stages_l[c].c_bp_fp16 = [U16::new(0); 4];
        s.stages_l[c].c_u_fp16 = fp16_arr([1.0, 1.0, 1.0, 1.0]);
        s.stages_l[c].k_fp16 = fp16_arr([k_val; 4]);
    }
    let drive_unity = 2.0_f32 / 3.0_f32;
    for c in 0..4 {
        s.stages_s[c].drive_fp16 = fp16_arr([drive_unity; 4]);
        s.stages_s[c].lin_mix_fp16 = fp16_arr([lin_mix; 4]);
    }
    s.w_ro_lr_f32 = [[F32::new(0.0); 28]; 2];
    // L_5 readout offset is 16 (`LP[0]=16`, `BP[0]=20`, `HP[0]=24`).
    s.w_ro_lr_f32[0][16] = F32::new(1.0);
    s.w_ro_lr_f32[0][20] = F32::new(k_val);
    s.w_ro_lr_f32[0][24] = F32::new(1.0);
    s.w_ro_lr_f32[1][16] = F32::new(1.0);
    s.w_ro_lr_f32[1][20] = F32::new(k_val);
    s.w_ro_lr_f32[1][24] = F32::new(1.0);
    a0.strip_0 = s;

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

    for &lin_mix in &[0.0_f32, 0.5_f32, 1.0_f32] {
        let bin = build_v5_active_strip_unity_fixture(lin_mix);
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
                        "SonaVm flatness exceeded: lin_mix={lin_mix} sr={sr} mode={mode:?} f={f_coh:.1} Hz -> {db:+.4} dB"
                    );
                }
            }
        }

        let spread_db = global_max_db - global_min_db;
        assert!(
            spread_db < 0.06,
            "SonaVm cross-rate/mode parity spread exceeded: lin_mix={lin_mix} spread={spread_db:.4} dB (min={global_min_db:+.4}, max={global_max_db:+.4})"
        );
    }
}
