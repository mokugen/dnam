//! SONA v4.0 operator verification & `44.1..192 kHz` sample-rate invariance tests (`ADR-0024`, `ADR-0026`):
//! - `Op-P v4` native `f_{s,core}` `H1` + `T1+` 8-feature projection + `wet_scale` decoupling
//! - `ModalConvolver v4` `ErSparseBank` (`8`/`16` MIMO) + `onset_delay_samp`/`c_cross` + `HighSrKaiser`
//! - `Op-N[Pre] v4` (`zoh_hold_depth <= 1.0`, `kappa_h`), `SensoryQuad v4` (`Log-Knee VCA`, `Peak/RMS`)
//! - `CoreQuad v4` (`Master` `Box2` on `(o_nonlin, e_tilde)` + unaveraged `o_lin` `lin_mix` parity)

#![forbid(unsafe_code)]

use dnam_kernels::{
    CORE_OS_LIVE_LATENCY_1X, CORE_OS_MASTER_2X_LATENCY_1X, CORE_OS_MASTER_4X_LATENCY_1X,
    interpolate_hilbert_h1_alphas,
};
use dnam_vm::bin::{
    DNBN_FLAG_STEREO_OUT, DnamBinBuildInput, FrontSvfWire, SONA_META_GRA_CONTROL_BUS,
    SONA_META_OS_EXT_PRESENT, SONA_META_OS2X, SONA_META_SENSORY_QUAD, encode_dnam_bin_into,
};
use dnam_vm::graph::{ConvolverHighSrMode, FLAG_FRONT_SVF_ACTIVE, RenderMode};
use dnam_vm::{
    Arena1FullDeltaWire, Arena2ProDeltaWire, Arena3UltraDeltaWire, ControlClampDescriptor,
    DefaultMathBackend, SonaVm, Tier, VmReloadHeadroom,
};
use proptest::prelude::*;
use zerocopy::FromZeros;
use zerocopy::byteorder::little_endian::{F32, U16, U32};

use super::helpers::{
    assert_finite_non_silent, encode_lite_fixture, fp16_arr, fp16_val, le_f32, make_core_quad,
    stereo_test_signal,
};

/// verify[dsp.op-m.tracker.t1-plus]
#[test]
fn test_v4_opp_native_core_rate_t1_plus_and_wet_scale_decoupling() {
    let mut a0 = DnamBinBuildInput::default_arena0_lite();
    let meta = SONA_META_OS2X | SONA_META_SENSORY_QUAD | SONA_META_OS_EXT_PRESENT;
    a0.crossbar.sona_meta_flags = U32::new(meta);
    a0.crossbar.cell_desc.cell_flags = U32::new(meta);
    a0.crossbar.cell_desc.oversample_factor = U16::new(2);
    a0.crossbar.crossbar_op_gains_fp16 = fp16_arr([1.0, 0.0]);
    a0.crossbar.phasor_freq_hz = le_f32([180.0, 360.0, 540.0, 720.0]);
    a0.crossbar.carrier_basis_w_fp16 = [
        fp16_arr([0.3, -0.2, 0.15, -0.1]),
        fp16_arr([-0.15, 0.25, -0.1, 0.2]),
        fp16_arr([0.1, 0.15, -0.2, 0.1]),
    ];
    a0.core_quads[0] = make_core_quad(0);
    a0.linear_readout_lite.stage_latent_mods_fp16[80..84].fill(fp16_val(0.75));
    a0.linear_readout_lite.w_ro_fp16[192..196].fill(fp16_val(0.5));
    for l in 0..16 {
        a0.linear_readout_lite.w_ro_fp16[l * 12] = fp16_val(0.2);
        a0.linear_readout_lite.w_ro_fp16[l * 12 + 1] = fp16_val(0.2);
        a0.linear_readout_lite.w_ro_fp16[l * 12 + 6] = fp16_val(0.2);
        a0.linear_readout_lite.w_ro_fp16[l * 12 + 7] = fp16_val(0.2);
    }
    a0.conv_fir_lite.fir_l[0] = F32::new(1.0);
    a0.conv_fir_lite.fir_r[0] = F32::new(1.0);
    a0.control_bus_lite.tank_dry_mix_fp16 = fp16_val(1.0);

    let bin_t1_v3 = encode_lite_fixture(&a0, DNBN_FLAG_STEREO_OUT, 0.99, &[], None);

    let mut a0_plus = a0;
    a0_plus.crossbar.op_p_pole_trk = F32::new(0.08);
    a0_plus.crossbar.op_p_alpha_oct_fp16 = fp16_val(1.25);
    a0_plus.crossbar.op_p_beta_oc2_fp16 = fp16_val(0.75);
    a0_plus.crossbar.op_p_stereo_mix_fp16 = fp16_val(0.9);
    a0_plus.crossbar.op_p_sub_band_mix_fp16 = fp16_val(0.6);
    let bin_t1_plus = encode_lite_fixture(&a0_plus, DNBN_FLAG_STEREO_OUT, 0.99, &[], None);

    // 1. Native f_{s,core} H1 coefficients: Live 48k -> 96k core, Master 48k -> 192k core.
    let mut vm_live =
        SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(&bin_t1_plus, Tier::Lite, 48_000.0)
            .unwrap();
    let (exp_ai_96, exp_aq_96) = interpolate_hilbert_h1_alphas(96_000.0);
    assert_eq!(vm_live.slab().lite.hilbert.alpha_i, exp_ai_96);
    assert_eq!(vm_live.slab().lite.hilbert.alpha_q, exp_aq_96);

    vm_live.set_offline_bounce(true).unwrap();
    let (exp_ai_192, exp_aq_192) = interpolate_hilbert_h1_alphas(192_000.0);
    assert_eq!(vm_live.slab().lite.hilbert.alpha_i, exp_ai_192);
    assert_eq!(vm_live.slab().lite.hilbert.alpha_q, exp_aq_192);

    // 2. T1+ changes output relative to zeroed T1+ fields and preserves 0-ULP step==block parity.
    let (in_l, in_r) = stereo_test_signal(160, 41);
    let (mut l_v3, mut r_v3) = ([0.0_f32; 160], [0.0_f32; 160]);
    let (mut l_p, mut r_p) = ([0.0_f32; 160], [0.0_f32; 160]);
    let mut vm_v3 =
        SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(&bin_t1_v3, Tier::Lite, 48_000.0)
            .unwrap();
    let mut vm_plus_blk =
        SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(&bin_t1_plus, Tier::Lite, 48_000.0)
            .unwrap();
    let mut vm_plus_stp =
        SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(&bin_t1_plus, Tier::Lite, 48_000.0)
            .unwrap();
    vm_v3
        .process_block(&in_l, &in_r, &mut l_v3, &mut r_v3)
        .unwrap();
    vm_plus_blk
        .process_block(&in_l, &in_r, &mut l_p, &mut r_p)
        .unwrap();
    assert_finite_non_silent(&l_p, &r_p, "T1+ live block");

    let mut t1_plus_delta = 0.0_f32;
    for i in 0..160 {
        let (sl, sr) = vm_plus_stp.step_frame(in_l[i], in_r[i]).unwrap();
        assert_eq!(sl.to_bits(), l_p[i].to_bits(), "T1+ 0-ULP L@{i}");
        assert_eq!(sr.to_bits(), r_p[i].to_bits(), "T1+ 0-ULP R@{i}");
        t1_plus_delta = t1_plus_delta.max((l_p[i] - l_v3[i]).abs());
    }
    assert!(
        t1_plus_delta > 1.0e-4,
        "T1+ extension must modulate core path: delta={t1_plus_delta}"
    );

    // 3. Op-P & carrier crossbar paths are decoupled from Op-T wet_scale (stage_targets[15]).
    let mut vm_ref =
        SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(&bin_t1_plus, Tier::Lite, 48_000.0)
            .unwrap();
    let mut vm_wet =
        SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(&bin_t1_plus, Tier::Lite, 48_000.0)
            .unwrap();
    vm_ref.slab_mut().cold_mut().ctrl_bus = None;
    vm_wet.slab_mut().cold_mut().ctrl_bus = None;
    vm_wet.slab_mut().cold_mut().latched_stage_params[15] = -1.0;

    let (mut l_a, mut r_a, mut l_b, mut r_b) =
        ([0.0_f32; 64], [0.0_f32; 64], [0.0_f32; 64], [0.0_f32; 64]);
    vm_ref
        .process_block(&in_l[..64], &in_r[..64], &mut l_a, &mut r_a)
        .unwrap();
    vm_wet
        .process_block(&in_l[..64], &in_r[..64], &mut l_b, &mut r_b)
        .unwrap();
    for i in 0..64 {
        assert_eq!(l_a[i].to_bits(), l_b[i].to_bits(), "Op-P decoupled L@{i}");
        assert_eq!(r_a[i].to_bits(), r_b[i].to_bits(), "Op-P decoupled R@{i}");
    }
}

/// verify[dsp.op-m.kautz.er-sparse-bank]
#[test]
fn test_v4_modal_convolver_er_sparse_kautz_onset_cross_and_high_sr_kaiser() {
    let mut a0_base = DnamBinBuildInput::default_arena0_lite();
    let meta = SONA_META_OS2X | SONA_META_SENSORY_QUAD | SONA_META_OS_EXT_PRESENT;
    a0_base.crossbar.sona_meta_flags = U32::new(meta);
    a0_base.crossbar.cell_desc.cell_flags = U32::new(meta);
    a0_base.crossbar.cell_desc.tier_flags = U16::new(0x0003);
    a0_base.core_quads[0] = make_core_quad(0);
    a0_base.linear_readout_lite.pre_conv_u_gain = le_f32([1.0, 1.0]);
    a0_base.linear_readout_lite.direct_s2_u_gain = le_f32([0.5, 0.5]);
    a0_base.control_bus_lite.tank_dry_mix_fp16 = fp16_val(1.0);
    a0_base.conv_fir_lite.fir_l[0] = F32::new(0.1);
    a0_base.conv_fir_lite.fir_r[0] = F32::new(0.1);
    a0_base.conv_kautz_lite[0].r_low = le_f32([0.82; 4]);
    a0_base.conv_kautz_lite[0].theta = le_f32([0.22; 4]);
    a0_base.conv_kautz_lite[0].b_gamma = le_f32([0.3; 4]);
    a0_base.conv_kautz_lite[0].c_re_l = le_f32([0.4; 4]);
    a0_base.conv_kautz_lite[0].c_re_r = le_f32([0.35; 4]);

    let mut a0_er = a0_base;
    // Lite ErSparse MIMO tap 0 (L->L = 0.5, L->R = -0.35 at 48k delay = 6 samples).
    a0_er.conv_er_lite.tap_delay_48k[0] = U16::new(6);
    a0_er.conv_er_lite.tap_gain_ll_fp16[0] = fp16_val(0.5);
    a0_er.conv_er_lite.tap_gain_rl_fp16[0] = fp16_val(-0.35);
    a0_er.conv_kautz_lite[0].onset_delay_samp =
        [U16::new(4), U16::new(12), U16::new(4), U16::new(4)];
    a0_er.conv_kautz_lite[0].c_cross_fp16 = [fp16_val(0.5); 4];

    let mut a1_er = Arena1FullDeltaWire::new_zeroed();
    a1_er.core_quads[0] = make_core_quad(4);
    a1_er.core_quads[1] = make_core_quad(5);
    a1_er.conv_er_full.tap_delay_48k[0] = U16::new(10);
    a1_er.conv_er_full.tap_gain_rl_fp16[0] = fp16_val(0.45);
    a1_er.conv_er_full.tap_gain_rr_fp16[0] = fp16_val(0.45);

    let encode_pair = |a0: &dnam_vm::Arena0LiteWire, a1: Option<&Arena1FullDeltaWire>| -> Vec<u8> {
        let mut a0_local = *a0;
        a0_local.crossbar.cell_desc.tier_flags =
            U16::new(if a1.is_some() { 0x0003 } else { 0x0001 });
        let mut buf = vec![0_u8; 32_768];
        let len = encode_dnam_bin_into(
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
                arena0: &a0_local,
                arena1: a1,
                arena2: None,
                arena3: None,
            },
            &mut buf,
        )
        .unwrap();
        buf.truncate(len);
        buf
    };

    let bin_base = encode_pair(&a0_base, None);
    let bin_er_lite = encode_pair(&a0_er, None);
    let bin_er_full = encode_pair(&a0_er, Some(&a1_er));

    // Left-only excitation tests ErSparseBank MIMO L->R cross-tap & Kautz c_cross L->R bleed.
    let mut in_l = [0.0_f32; 96];
    let in_r = [0.0_f32; 96];
    for (i, slot) in in_l.iter_mut().enumerate() {
        *slot = 0.5 * (0.23 * (i as f32)).sin();
    }

    for &fs in &[48_000.0_f32, 96_000.0, 192_000.0] {
        let mut vm_b =
            SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(&bin_base, Tier::Lite, fs).unwrap();
        let mut vm_l =
            SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(&bin_er_lite, Tier::Lite, fs)
                .unwrap();
        let mut vm_f =
            SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(&bin_er_full, Tier::Full, fs)
                .unwrap();
        let mut vm_f_step =
            SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(&bin_er_full, Tier::Full, fs)
                .unwrap();

        if fs > 48_000.0 {
            assert_eq!(
                vm_f.slab().cold().convolver_fir_ext.mode(),
                ConvolverHighSrMode::HighSrKaiser
            );
        }

        let (mut lb, mut rb) = ([0.0_f32; 96], [0.0_f32; 96]);
        let (mut ll, mut rl) = ([0.0_f32; 96], [0.0_f32; 96]);
        let (mut lf, mut rf) = ([0.0_f32; 96], [0.0_f32; 96]);
        vm_b.process_block(&in_l, &in_r, &mut lb, &mut rb).unwrap();
        vm_l.process_block(&in_l, &in_r, &mut ll, &mut rl).unwrap();
        vm_f.process_block(&in_l, &in_r, &mut lf, &mut rf).unwrap();

        let er_diff_r = rl
            .iter()
            .zip(rb.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            er_diff_r > 1.0e-3,
            "fs={fs} ErSparse L->R + c_cross too small: {er_diff_r}"
        );

        let full_diff = lf
            .iter()
            .zip(ll.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            full_diff > 1.0e-3,
            "fs={fs} Full ErSparse +8 taps diff too small: {full_diff}"
        );

        for i in 0..96 {
            let (sl, sr) = vm_f_step.step_frame(in_l[i], in_r[i]).unwrap();
            assert_eq!(
                sl.to_bits(),
                lf[i].to_bits(),
                "fs={fs} ErSparse 0-ULP L@{i}"
            );
            assert_eq!(
                sr.to_bits(),
                rf[i].to_bits(),
                "fs={fs} ErSparse 0-ULP R@{i}"
            );
        }
    }
}

#[test]
fn test_v4_master_box2_lin_mix_phase_parity_across_zero_mid_and_full() {
    for &lin_val in &[0.0_f32, 0.5, 1.0] {
        let mut a0 = DnamBinBuildInput::default_arena0_lite();
        let meta = SONA_META_OS2X | SONA_META_OS_EXT_PRESENT;
        a0.crossbar.sona_meta_flags = U32::new(meta);
        a0.crossbar.cell_desc.cell_flags = U32::new(meta);
        a0.crossbar.cell_desc.oversample_factor = U16::new(2);
        a0.core_quads[0] = make_core_quad(0);
        a0.core_quads[0].lin_mix_fp16 = fp16_arr([lin_val; 4]);
        a0.core_quads[0].adaa_drive_fp16 = fp16_arr([1.2; 4]);
        a0.core_quads[0].in_mid_weight_fp16 = fp16_arr([1.0; 4]);
        for l in 0..4 {
            a0.linear_readout_lite.w_ro_fp16[l * 12] = fp16_val(0.25);
            a0.linear_readout_lite.w_ro_fp16[l * 12 + 1] = fp16_val(0.25);
        }
        a0.conv_fir_lite.fir_l[0] = F32::new(1.0);
        a0.conv_fir_lite.fir_r[0] = F32::new(1.0);
        a0.control_bus_lite.tank_dry_mix_fp16 = fp16_val(1.0);

        let bin = encode_lite_fixture(&a0, DNBN_FLAG_STEREO_OUT, 0.99, &[], None);
        let n_frames = 256;
        let in_sig: Vec<f32> = (0..n_frames)
            .map(|n| 0.35 * (2.0 * core::f32::consts::PI * 100.0 * (n as f32) / 48_000.0).sin())
            .collect();

        let mut vm_live =
            SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(&bin, Tier::Lite, 48_000.0).unwrap();
        let mut vm_master =
            SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(&bin, Tier::Lite, 48_000.0).unwrap();
        vm_master.set_offline_bounce(true).unwrap();
        assert_eq!(vm_master.slab().cold().render_mode, RenderMode::Master);
        assert_eq!(vm_live.get_latency_samples(), CORE_OS_LIVE_LATENCY_1X);
        assert_eq!(
            vm_master.get_latency_samples(),
            CORE_OS_MASTER_4X_LATENCY_1X
        );

        let (mut ll, mut lr) = (vec![0.0_f32; n_frames], vec![0.0_f32; n_frames]);
        let (mut ml, mut mr) = (vec![0.0_f32; n_frames], vec![0.0_f32; n_frames]);
        vm_live
            .process_block(&in_sig, &in_sig, &mut ll, &mut lr)
            .unwrap();
        vm_master
            .process_block(&in_sig, &in_sig, &mut ml, &mut mr)
            .unwrap();

        let pdc_delta = CORE_OS_MASTER_4X_LATENCY_1X - CORE_OS_LIVE_LATENCY_1X;
        let mut max_err = 0.0_f32;
        for i in 120..(n_frames - pdc_delta) {
            max_err = max_err.max((ll[i] - ml[i + pdc_delta]).abs());
        }
        assert!(
            max_err < 0.015,
            "lin_mix={lin_val} Live 2x vs Master 4x phase-aligned error too high: {max_err}"
        );
    }

    // Confirm 192 kHz Master activates 2x (PDC = 31).
    let bin = encode_lite_fixture(
        &DnamBinBuildInput::default_arena0_lite(),
        DNBN_FLAG_STEREO_OUT,
        0.99,
        &[],
        None,
    );
    let mut vm_192 =
        SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(&bin, Tier::Lite, 192_000.0).unwrap();
    vm_192.set_offline_bounce(true).unwrap();
    assert_eq!(vm_192.get_latency_samples(), CORE_OS_MASTER_2X_LATENCY_1X);
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(24))]

    #[test]
    fn prop_v4_sr_invariance_44k1_to_192k_across_operators(
        fs_idx in 0_usize..6,
        zoh_depth in 0.0_f32..=1.0,
        kappa_h in 0.0_f32..=1.0,
        peak_rms in 0.0_f32..=1.0,
        lin_mix in 0.0_f32..=1.0,
        alpha_oct in -1.0_f32..=1.0,
    ) {
        const RATES: [f32; 6] = [44_100.0, 48_000.0, 88_200.0, 96_000.0, 176_400.0, 192_000.0];
        let fs = RATES[fs_idx];

        let mut a0 = DnamBinBuildInput::default_arena0_lite();
        let meta = SONA_META_OS2X | SONA_META_SENSORY_QUAD | SONA_META_OS_EXT_PRESENT;
        a0.crossbar.sona_meta_flags = U32::new(meta);
        a0.crossbar.cell_desc.cell_flags = U32::new(meta);
        a0.crossbar.cell_desc.oversample_factor = U16::new(2);
        a0.crossbar.op_n_pre_base.gamma_bc = F32::new(0.45);
        a0.crossbar.op_n_pre_base.zoh_hold_depth = F32::new(zoh_depth);
        a0.crossbar.op_n_pre_base.beta_q_fp16 = fp16_val(2.0);
        a0.crossbar.op_n_pre_base.kappa_h_fp16 = fp16_val(kappa_h);
        a0.crossbar.sense_in_l_fp16 = fp16_arr([0.5; 4]);
        a0.crossbar.sense_in_r_fp16 = fp16_arr([0.5; 4]);
        a0.crossbar.sense_tone_lp_fp16 = fp16_arr([0.8; 4]);
        a0.crossbar.sense_lru_alpha_rel = le_f32([0.92; 4]);
        a0.crossbar.sense_lru_alpha_atk = le_f32([0.25; 4]);
        a0.crossbar.sense_vca_c_knee = F32::new(0.05);
        a0.crossbar.sense_vca_s_slope_fp16 = fp16_val(0.5);
        a0.crossbar.sense_vca_l_scale_fp16 = fp16_val(-1.0);
        a0.crossbar.sense_peak_rms_mix_fp16 = fp16_val(peak_rms);
        a0.crossbar.sense_vca_w_fp16 = fp16_arr([0.5; 4]);
        a0.crossbar.crossbar_op_gains_fp16 = fp16_arr([0.5, 0.0]);
        a0.crossbar.op_p_pole_trk = F32::new(0.05);
        a0.crossbar.op_p_alpha_oct_fp16 = fp16_val(alpha_oct);
        a0.core_quads[0] = make_core_quad(0);
        a0.core_quads[0].lin_mix_fp16 = fp16_arr([lin_mix; 4]);
        a0.conv_fir_lite.fir_l[0] = F32::new(0.6);
        a0.conv_fir_lite.fir_r[0] = F32::new(0.6);
        a0.conv_er_lite.tap_delay_48k[0] = U16::new(3);
        a0.conv_er_lite.tap_gain_ll_fp16[0] = fp16_val(0.2);
        a0.conv_er_lite.tap_gain_rr_fp16[0] = fp16_val(0.2);
        a0.linear_readout_lite.pre_conv_u_gain = le_f32([0.5, 0.5]);
        a0.linear_readout_lite.direct_s2_u_gain = le_f32([0.5, 0.5]);
        a0.linear_readout_lite.stage_latent_mods_fp16[80..84].fill(fp16_val(0.4));
        a0.control_bus_lite.tank_dry_mix_fp16 = fp16_val(1.0);

        let bin = encode_lite_fixture(&a0, DNBN_FLAG_STEREO_OUT, 0.99, &[], None);
        let n_frames = (0.01 * f64::from(fs)).round() as usize;
        let in_sig: Vec<f32> = (0..n_frames)
            .map(|n| 0.3 * (2.0 * core::f32::consts::PI * 100.0 * (n as f32) / fs).sin())
            .collect();

        let mut vm_blk =
            SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(&bin, Tier::Lite, fs).unwrap();
        let mut vm_stp =
            SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(&bin, Tier::Lite, fs).unwrap();
        let (mut bl, mut br) = (vec![0.0_f32; n_frames], vec![0.0_f32; n_frames]);
        vm_blk.process_block(&in_sig, &in_sig, &mut bl, &mut br).unwrap();

        for i in 0..n_frames {
            let (sl, sr) = vm_stp.step_frame(in_sig[i], in_sig[i]).unwrap();
            prop_assert!(sl.is_finite() && sl.abs() <= 100.0);
            prop_assert!(sr.is_finite() && sr.abs() <= 100.0);
            prop_assert_eq!(sl.to_bits(), bl[i].to_bits());
            prop_assert_eq!(sr.to_bits(), br[i].to_bits());
        }

        let rms: f64 = bl[n_frames / 2..]
            .iter()
            .map(|&v| f64::from(v) * f64::from(v))
            .sum::<f64>()
            / ((n_frames - n_frames / 2) as f64);
        prop_assert!(rms.is_finite() && rms > 1.0e-8 && rms < 10.0);
    }
}

#[test]
fn test_v4_er_sparse_two_bank_full_pro_ultra_zero_ulp_parity_and_lifecycle() {
    let mut a0 = DnamBinBuildInput::default_arena0_lite();
    let meta = SONA_META_OS2X | SONA_META_SENSORY_QUAD | SONA_META_OS_EXT_PRESENT;
    a0.crossbar.sona_meta_flags = U32::new(meta);
    a0.crossbar.cell_desc.cell_flags = U32::new(meta);
    a0.crossbar.cell_desc.tier_flags = U16::new(0x000F);
    for q in 0..4 {
        a0.core_quads[q] = make_core_quad(q);
    }
    a0.linear_readout_lite.pre_conv_u_gain = le_f32([0.85, 0.85]);
    a0.linear_readout_lite.direct_s2_u_gain = le_f32([0.45, 0.45]);
    for l in 0..16 {
        a0.linear_readout_lite.w_ro_fp16[l * 12] = fp16_val(0.12);
        a0.linear_readout_lite.w_ro_fp16[l * 12 + 1] = fp16_val(0.12);
    }
    a0.control_bus_lite.tank_dry_mix_fp16 = fp16_val(1.0);
    a0.conv_fir_lite.fir_l[0] = F32::new(0.15);
    a0.conv_fir_lite.fir_r[0] = F32::new(0.15);
    a0.conv_kautz_lite[0].r_low = le_f32([0.82; 4]);
    a0.conv_kautz_lite[0].theta = le_f32([0.22; 4]);
    a0.conv_kautz_lite[0].b_gamma = le_f32([0.28; 4]);
    a0.conv_kautz_lite[0].c_re_l = le_f32([0.35; 4]);
    a0.conv_kautz_lite[0].c_re_r = le_f32([0.30; 4]);

    let populate_tier_ro = |words: &mut [U16], num_lanes: usize| {
        let w_count = num_lanes * 12;
        for l in 0..num_lanes {
            words[l * 12] = fp16_val(0.10);
            words[l * 12 + 1] = fp16_val(0.10);
        }
        let ro_gains = [0.85_f32, 0.85, 0.05, 0.05, 0.45, 0.45, 0.05, 0.05];
        for (idx, &g) in ro_gains.iter().enumerate() {
            words[w_count + idx] = fp16_val(g);
        }
    };

    let mut a1 = Arena1FullDeltaWire::new_zeroed();
    a1.core_quads[0] = make_core_quad(4);
    a1.core_quads[1] = make_core_quad(5);
    populate_tier_ro(&mut a1.linear_readout_full.w_ro_and_mods_fp16, 24);
    let mut a2 = Arena2ProDeltaWire::new_zeroed();
    a2.core_quads[0] = make_core_quad(6);
    a2.core_quads[1] = make_core_quad(7);
    populate_tier_ro(&mut a2.linear_readout_pro.w_ro_and_mods_fp16, 32);
    let mut a3 = Arena3UltraDeltaWire::new_zeroed();
    a3.core_quads[0] = make_core_quad(8);
    a3.core_quads[1] = make_core_quad(9);
    populate_tier_ro(&mut a3.linear_readout_ultra.w_ro_and_mods_fp16, 40);

    for i in 0..8 {
        let g = 0.08 + 0.015 * (i as f32);
        let g_x = -0.05 + 0.012 * (i as f32);
        a0.conv_er_lite.tap_delay_48k[i] = U16::new((i as u16) * 3 + 2);
        a0.conv_er_lite.tap_gain_ll_fp16[i] = fp16_val(g);
        a0.conv_er_lite.tap_gain_lr_fp16[i] = fp16_val(g_x);
        a0.conv_er_lite.tap_gain_rl_fp16[i] = fp16_val(-g_x);
        a0.conv_er_lite.tap_gain_rr_fp16[i] = fp16_val(g * 0.9);

        a1.conv_er_full.tap_delay_48k[i] = U16::new((i as u16) * 4 + 3);
        a1.conv_er_full.tap_gain_ll_fp16[i] = fp16_val(-g * 0.7);
        a1.conv_er_full.tap_gain_lr_fp16[i] = fp16_val(g_x * 1.1);
        a1.conv_er_full.tap_gain_rl_fp16[i] = fp16_val(g_x * 0.8);
        a1.conv_er_full.tap_gain_rr_fp16[i] = fp16_val(g * 0.65);
    }

    let mut bin_buf = vec![0_u8; 32_768];
    let bin_len = encode_dnam_bin_into(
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
            arena0: &a0,
            arena1: Some(&a1),
            arena2: Some(&a2),
            arena3: Some(&a3),
        },
        &mut bin_buf,
    )
    .unwrap();
    let bin = &bin_buf[..bin_len];

    let (in_l, in_r) = stereo_test_signal(256, 77);
    let assert_zero_ulp = |vm_blk: &mut SonaVm<'_, DefaultMathBackend>,
                           vm_stp: &mut SonaVm<'_, DefaultMathBackend>,
                           n_frames: usize,
                           label: &str| {
        let (mut bl, mut br) = (vec![0.0_f32; n_frames], vec![0.0_f32; n_frames]);
        vm_blk
            .process_block(&in_l[..n_frames], &in_r[..n_frames], &mut bl, &mut br)
            .unwrap();
        assert_finite_non_silent(&bl, &br, label);
        for i in 0..n_frames {
            let (sl, sr) = vm_stp.step_frame(in_l[i], in_r[i]).unwrap();
            assert_eq!(sl.to_bits(), bl[i].to_bits(), "{label} L@{i}");
            assert_eq!(sr.to_bits(), br[i].to_bits(), "{label} R@{i}");
        }
    };

    // Verify the fixture actually drives both ErSparse banks (non-vacuous Full/Pro/Ultra deltas).
    let mut a1_no_er = a1;
    a1_no_er.conv_er_full = Default::default();
    let mut bin_no_full_buf = vec![0_u8; 32_768];
    let bin_no_full_len = encode_dnam_bin_into(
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
            arena0: &a0,
            arena1: Some(&a1_no_er),
            arena2: Some(&a2),
            arena3: Some(&a3),
        },
        &mut bin_no_full_buf,
    )
    .unwrap();
    let (mut l_both, mut r_both) = ([0.0_f32; 128], [0.0_f32; 128]);
    let (mut l_no_full, mut r_no_full) = ([0.0_f32; 128], [0.0_f32; 128]);
    let mut vm_both =
        SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(bin, Tier::Full, 48_000.0).unwrap();
    let mut vm_no_full = SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(
        &bin_no_full_buf[..bin_no_full_len],
        Tier::Full,
        48_000.0,
    )
    .unwrap();
    vm_both
        .process_block(&in_l[..128], &in_r[..128], &mut l_both, &mut r_both)
        .unwrap();
    vm_no_full
        .process_block(&in_l[..128], &in_r[..128], &mut l_no_full, &mut r_no_full)
        .unwrap();
    assert_eq!(vm_both.slab().cold().core_cache.er_lite_count, 8);
    assert_eq!(vm_both.slab().cold().core_cache.er_count, 16);
    let er_full_delta = l_both
        .iter()
        .zip(l_no_full.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        er_full_delta > 1.0e-3,
        "ErSparse full bank must actively contribute to output: delta={er_full_delta}"
    );

    for &tier in &[Tier::Full, Tier::Pro, Tier::Ultra] {
        for &fs in &[44_100.0_f32, 48_000.0, 96_000.0, 192_000.0] {
            for &offline in &[false, true] {
                let mut vm_blk =
                    SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(bin, tier, fs).unwrap();
                let mut vm_stp =
                    SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(bin, tier, fs).unwrap();
                vm_blk.set_offline_bounce(offline).unwrap();
                vm_stp.set_offline_bounce(offline).unwrap();
                assert_zero_ulp(
                    &mut vm_blk,
                    &mut vm_stp,
                    256,
                    &format!("{tier:?}@{fs}/offline={offline}"),
                );
            }
        }
    }

    // Tier switching lifecycle: Lite -> Ultra -> Lite -> Full at 0 ULP.
    let mut vm_sw_blk =
        SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(bin, Tier::Lite, 48_000.0).unwrap();
    let mut vm_sw_stp =
        SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(bin, Tier::Lite, 48_000.0).unwrap();
    for &next_tier in &[Tier::Ultra, Tier::Lite, Tier::Full] {
        vm_sw_blk.switch_tier(next_tier).unwrap();
        vm_sw_stp.switch_tier(next_tier).unwrap();
        assert_zero_ulp(
            &mut vm_sw_blk,
            &mut vm_sw_stp,
            64,
            &format!("switch->{next_tier:?}"),
        );
    }

    // Sample-rate retiming lifecycle: 48k -> 96k -> 44.1k -> 192k -> 48k at 0 ULP.
    let headroom = VmReloadHeadroom::for_live_engine().with_transport_headroom(1024, 1024, 1024);
    let mut vm_rt_blk = SonaVm::<DefaultMathBackend>::open_dnam_bin_with_headroom_owned(
        bin,
        Tier::Full,
        48_000.0,
        headroom,
    )
    .unwrap();
    let mut vm_rt_stp = SonaVm::<DefaultMathBackend>::open_dnam_bin_with_headroom_owned(
        bin,
        Tier::Full,
        48_000.0,
        headroom,
    )
    .unwrap();
    for &next_fs in &[96_000.0_f32, 44_100.0, 192_000.0, 48_000.0] {
        vm_rt_blk.retime_sample_rate(next_fs).unwrap();
        vm_rt_stp.retime_sample_rate(next_fs).unwrap();
        assert_zero_ulp(
            &mut vm_rt_blk,
            &mut vm_rt_stp,
            64,
            &format!("retime->{next_fs}"),
        );
    }
}

/// verify[dsp.op-n.core.matryoshka-blocks]
#[test]
fn test_v4_block0_matched_front_svf_pre_bank_e2e_parity_lockstep_and_lifecycle() {
    let make_front = |base_g: f32, c_lp: f32, c_bp: f32, c_u: f32| FrontSvfWire {
        front_svf_g: le_f32([base_g, base_g * 1.2, base_g * 1.4, base_g * 1.6]),
        front_svf_k_fp16: fp16_arr([0.65, 0.72, 0.78, 0.85]),
        front_c_lp_fp16: fp16_arr([c_lp; 4]),
        front_c_bp_fp16: fp16_arr([c_bp; 4]),
        front_c_u_fp16: fp16_arr([c_u; 4]),
    };

    let build_bin = |active_fronts: bool| -> Vec<u8> {
        let mut a0 = DnamBinBuildInput::default_arena0_lite();
        let meta = SONA_META_OS2X | SONA_META_GRA_CONTROL_BUS;
        a0.crossbar.sona_meta_flags = U32::new(meta);
        a0.crossbar.cell_desc.cell_flags = U32::new(meta);
        a0.crossbar.cell_desc.tier_flags = U16::new(0x000F);
        a0.crossbar.cell_desc.oversample_factor = U16::new(2);
        a0.core_quads = core::array::from_fn(make_core_quad);
        let fill_w_ro = |words: &mut [U16], lanes: usize| {
            for r in words[..lanes * 12].as_chunks_mut::<12>().0 {
                r[0] = fp16_val(0.18);
                r[1] = fp16_val(0.18);
                r[6] = fp16_val(0.22);
                r[7] = fp16_val(0.22);
            }
        };
        fill_w_ro(&mut a0.linear_readout_lite.w_ro_fp16, 16);
        a0.conv_fir_lite.fir_l[0] = F32::new(0.75);
        a0.conv_fir_lite.fir_r[0] = F32::new(0.75);
        a0.control_bus_lite.tank_dry_mix_fp16 = fp16_val(1.0);
        a0.control_bus_lite.cp1_dir.cp1_dir_count = U16::new(1);
        a0.control_bus_lite.cp1_dir.entries[0] = [0, 0x01, 0xFF];
        super::helpers::encode_gra_lite_inline(&mut a0.control_bus_lite, &[(0, 1.5)]);
        a0.linear_readout_lite.stage_latent_mods_fp16[8..16].fill(fp16_val(0.2));

        let mut a1 = Arena1FullDeltaWire::new_zeroed();
        a1.core_quads = [make_core_quad(4), make_core_quad(5)];
        fill_w_ro(&mut a1.linear_readout_full.w_ro_and_mods_fp16, 24);
        let mut a2 = Arena2ProDeltaWire::new_zeroed();
        a2.core_quads = [make_core_quad(6), make_core_quad(7)];
        fill_w_ro(&mut a2.linear_readout_pro.w_ro_and_mods_fp16, 32);
        let mut a3 = Arena3UltraDeltaWire::new_zeroed();
        a3.core_quads = [make_core_quad(8), make_core_quad(9)];
        fill_w_ro(&mut a3.linear_readout_ultra.w_ro_and_mods_fp16, 40);
        if active_fronts {
            a0.front_svf_lite = make_front(0.14, 0.55, 0.25, 0.20);
            a1.front_svf_full = make_front(0.26, -0.35, 0.45, 0.55);
            a3.front_svf_ultra = make_front(0.42, 0.30, -0.40, 0.65);
        }

        let desc = ControlClampDescriptor::range(0.0, 1.0, 0.2, 1, [0.0; 3]).to_wire();
        let mut buf = vec![0_u8; 65_536];
        let len = encode_dnam_bin_into(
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
                controls: &[desc],
                cp1_overflow: &[],
                tsyn: &[],
                cext: None,
                arena0: &a0,
                arena1: Some(&a1),
                arena2: Some(&a2),
                arena3: Some(&a3),
            },
            &mut buf,
        )
        .unwrap();
        buf.truncate(len);
        buf
    };

    let bin_bypass = build_bin(false);
    let bin_active = build_bin(true);
    let (in_l, in_r) = stereo_test_signal(96, 17);

    // 1. Active vs Bypass measurable delta & 0-ULP block-vs-step parity across tiers, SRs, modes.
    for &tier in &[Tier::Lite, Tier::Full, Tier::Pro, Tier::Ultra] {
        for &fs in &[44_100.0_f32, 48_000.0, 96_000.0, 192_000.0] {
            for &offline in &[false, true] {
                let mut vm_blk =
                    SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(&bin_active, tier, fs)
                        .unwrap();
                let mut vm_stp =
                    SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(&bin_active, tier, fs)
                        .unwrap();
                vm_blk.set_offline_bounce(offline).unwrap();
                vm_stp.set_offline_bounce(offline).unwrap();
                assert_ne!(vm_blk.slab().lite.flags & FLAG_FRONT_SVF_ACTIVE, 0);
                let (mut bl, mut br) = (vec![0.0_f32; 96], vec![0.0_f32; 96]);
                vm_blk
                    .process_block(&in_l, &in_r, &mut bl, &mut br)
                    .unwrap();
                assert_finite_non_silent(&bl, &br, &format!("{tier:?}@{fs}/m={offline}"));
                for i in 0..96 {
                    let (sl, sr) = vm_stp.step_frame(in_l[i], in_r[i]).unwrap();
                    assert_eq!(bl[i].to_bits(), sl.to_bits());
                    assert_eq!(br[i].to_bits(), sr.to_bits());
                }
            }
        }
        let mut vm_byp =
            SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(&bin_bypass, tier, 48_000.0).unwrap();
        let mut vm_act =
            SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(&bin_active, tier, 48_000.0).unwrap();
        assert_eq!(vm_byp.slab().lite.flags & FLAG_FRONT_SVF_ACTIVE, 0);
        let (mut lb, mut rb) = (vec![0.0_f32; 96], vec![0.0_f32; 96]);
        let (mut la, mut ra) = (vec![0.0_f32; 96], vec![0.0_f32; 96]);
        vm_byp
            .process_block(&in_l, &in_r, &mut lb, &mut rb)
            .unwrap();
        vm_act
            .process_block(&in_l, &in_r, &mut la, &mut ra)
            .unwrap();
        let diff = la
            .iter()
            .zip(lb.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            diff > 1.0e-3,
            "{tier:?} Front SVF Pre-Bank delta too small: {diff}"
        );
    }

    // 2. Lifecycle: switch_tier, retime_sample_rate ZOH rescaling, reset(), and control modulation.
    let headroom = VmReloadHeadroom::for_live_engine().with_transport_headroom(1024, 1024, 1024);
    let mut vm_a = SonaVm::<DefaultMathBackend>::open_dnam_bin_with_headroom_owned(
        &bin_active,
        Tier::Lite,
        48_000.0,
        headroom,
    )
    .unwrap();
    let mut vm_b = SonaVm::<DefaultMathBackend>::open_dnam_bin_with_headroom_owned(
        &bin_active,
        Tier::Lite,
        48_000.0,
        headroom,
    )
    .unwrap();
    let g_lite_48k = vm_a.slab().lite.front_svf_lite.svf_g[0];
    vm_a.switch_tier(Tier::Ultra).unwrap();
    vm_b.switch_tier(Tier::Ultra).unwrap();
    assert_eq!(vm_a.slab().cold().front_svf_active_mask, 0b111);
    vm_a.retime_sample_rate(96_000.0).unwrap();
    vm_b.retime_sample_rate(96_000.0).unwrap();
    assert!(
        (vm_a.slab().lite.front_svf_lite.svf_g[0] - g_lite_48k).abs() > 1.0e-4,
        "retime_sample_rate must ZOH-rescale front_svf_lite.svf_g"
    );
    vm_a.set_controls_batch(&[(0, 0.95)]).unwrap();
    vm_b.set_controls_batch(&[(0, 0.95)]).unwrap();
    let (mut la, mut ra) = (vec![0.0_f32; 64], vec![0.0_f32; 64]);
    vm_a.process_block(&in_l[..64], &in_r[..64], &mut la, &mut ra)
        .unwrap();
    for i in 0..64 {
        let (sl, sr) = vm_b.step_frame(in_l[i], in_r[i]).unwrap();
        assert_eq!(la[i].to_bits(), sl.to_bits());
        assert_eq!(ra[i].to_bits(), sr.to_bits());
    }
    vm_a.reset();
    vm_b.reset();
    for s8 in vm_a
        .slab()
        .lite
        .front_state_lite
        .iter()
        .chain(vm_a.slab().full_delta.front_state_full.iter())
        .chain(vm_a.slab().ultra_delta.front_state_ultra.iter())
    {
        let (sl, sr) = dnam_kernels::StereoVec8::into_lr(*s8);
        assert_eq!(
            dnam_kernels::KernelVec4::to_array(sl).map(f32::to_bits),
            [0; 4]
        );
        assert_eq!(
            dnam_kernels::KernelVec4::to_array(sr).map(f32::to_bits),
            [0; 4]
        );
    }
    let (mut la2, mut ra2) = (vec![0.0_f32; 64], vec![0.0_f32; 64]);
    vm_a.process_block(&in_l[..64], &in_r[..64], &mut la2, &mut ra2)
        .unwrap();
    for i in 0..64 {
        let (sl2, sr2) = vm_b.step_frame(in_l[i], in_r[i]).unwrap();
        assert_eq!(la2[i].to_bits(), sl2.to_bits());
        assert_eq!(ra2[i].to_bits(), sr2.to_bits());
    }
    vm_a.reset();
    let (mut la3, mut ra3) = (vec![0.0_f32; 64], vec![0.0_f32; 64]);
    vm_a.process_block(&in_l[..64], &in_r[..64], &mut la3, &mut ra3)
        .unwrap();
    for i in 0..64 {
        assert_eq!(la2[i].to_bits(), la3[i].to_bits());
        assert_eq!(ra2[i].to_bits(), ra3[i].to_bits());
    }
}
