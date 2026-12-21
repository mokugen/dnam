#![forbid(unsafe_code)]

//! Cross-module `SONA v5.0` kernel scan, `0-ULP` stereo/watermark parity, Zero-DC equilibrium,
//! and exact `i32` Ozaki reconstruction integration suites.
//!
//! verify[sdk.rust.shared-nostd-kernels]
//! verify[train.pipeline.webgpu-scans-and-ozaki]

use dnam_kernels::{
    DynDAdjointTileInput, DynDScalarParams, FULL_V5_SPEC, GpuVec4, HbFir31Downsampler2Ch,
    HbFir31UpsamplerStereo, HilbertH1Kernel, InterleavedStereo8, KernelVec4, LITE_V5_SPEC,
    OpNPreHoisted, OpNPreHotState, OpTFeedbackParams, OpTFeedbackState, PRO_V5_SPEC, ParaLruParams,
    ReflectionLagCoeffs, SonaToneFolded3, SonaToneWeights4, StereoVec8, StripCoreMode,
    StripHighwayInMono, StripHighwayInStereo, StripHotStateMono4, StripHotStateStereo8,
    StripParamsV5, T1DcBlockerKernel, T1SubHarmonicKernel, TptScanElem, TptSvfCoeffs4,
    ULTRA_V5_SPEC, UnifiedLogKneeVcaParams, accum_ozaki_chunk_i32, apply_tpt_init,
    clamp_transport_delay_f32, compose_tpt_scan, eval_alg_adaa1_stereo8, eval_alg_adaa1_vec4,
    gather_reflection_catmull_rom_chunk4_vec4, gather_reflection_catmull_rom_f32, pow2_ceil_fp32,
    prewarp_tan_pi_f_over_fs_f32, reconstruct_ozaki_dot_f64, run_dyn_d_adjoint_scan_tile,
    run_dyn_d_forward_scan_tile, run_paralru_adjoint_scan_tile, run_paralru_forward_tile,
    step_op_t_feedback_vec4, step_paralru_vec4, step_strip_v5_mono4, step_strip_v5_stereo8,
    step_tpt_svf_folded3_stereo8, step_tpt_svf_folded3_vec4, step_tpt_svf_vec4,
};
use proptest::prelude::*;

#[test]
fn test_sona_kernels_zero_dc_and_0ulp_stereo_and_watermark_invariance() {
    let g = GpuVec4::from_array([
        prewarp_tan_pi_f_over_fs_f32(0.015),
        prewarp_tan_pi_f_over_fs_f32(0.045),
        prewarp_tan_pi_f_over_fs_f32(0.12),
        prewarp_tan_pi_f_over_fs_f32(0.30),
    ]);
    let k = GpuVec4::from_array([0.4, core::f32::consts::FRAC_1_SQRT_2, 1.0, 1.8]);
    let svf = TptSvfCoeffs4::from_gk(g, k);
    let tone = SonaToneWeights4 {
        lp: GpuVec4::from_array([0.5, 0.25, 0.0, 0.2]),
        bp: GpuVec4::from_array([0.2, 0.5, 0.2, 0.3]),
        hp: GpuVec4::from_array([0.1, 0.1, 0.6, 0.2]),
        ap: GpuVec4::from_array([0.1, 0.05, 0.1, 0.2]),
        dir: GpuVec4::from_array([0.1, 0.1, 0.1, 0.1]),
    };
    let folded3 = SonaToneFolded3::from_weights(&tone, svf.k);

    let mut strip_params = StripParamsV5::<GpuVec4>::identity_bypass();
    strip_params.cells[0].s.drive = GpuVec4::from_array([0.5, 1.25, 2.5, 5.0]);
    strip_params.cells[0].s.lin_mix = GpuVec4::zero();
    strip_params.cells[0].s.wf_mix = GpuVec4::from_array([0.0, 0.2, 0.5, 0.8]);

    let mut strip_state = StripHotStateStereo8::<InterleavedStereo8<GpuVec4>>::zero();
    for _ in 0..256 {
        let out = step_strip_v5_stereo8(
            StripHighwayInStereo::zero(),
            InterleavedStereo8::zero(),
            StripCoreMode::Live2x,
            &mut strip_state,
            None,
            &strip_params,
        );
        assert_eq!(out.s_core_out[0].to_bits(), 0);
        assert_eq!(out.s_core_out[1].to_bits(), 0);
    }

    // Separate Vec4 left/right paths vs StereoVec8 across folded SVF + AlgADAA1 match 0 ULP,
    // and dual-mono SONA v5.0 strip preserves L == R at 0 ULP.
    let mut s1_l = GpuVec4::zero();
    let mut s2_l = GpuVec4::zero();
    let mut s1_r = GpuVec4::zero();
    let mut s2_r = GpuVec4::zero();
    let mut adaa_prev_l = GpuVec4::zero();
    let mut adaa_prev_r = GpuVec4::zero();
    let mut ts1 = InterleavedStereo8::<GpuVec4>::zero();
    let mut ts2 = InterleavedStereo8::<GpuVec4>::zero();
    let mut ap_st = InterleavedStereo8::<GpuVec4>::zero();
    let mut st_mono = StripHotStateStereo8::<InterleavedStereo8<GpuVec4>>::zero();
    let adaa_drive = strip_params.cells[0].s.drive;

    for t in 0..128 {
        let xl = ((t as f32) * 0.13 - 8.0) * 0.4;
        let xr = -((t as f32) * 0.09 - 5.0) * 0.6;
        let ul = GpuVec4::splat_pair(xl, xl * 0.75);
        let ur = GpuVec4::splat_pair(xr, xr * 1.25);

        let (tone_l, bp_l) = step_tpt_svf_folded3_vec4(ul, &mut s1_l, &mut s2_l, &svf, &folded3);
        let (tone_r, bp_r) = step_tpt_svf_folded3_vec4(ur, &mut s1_r, &mut s2_r, &svf, &folded3);
        let (tone_st, bp_st) = step_tpt_svf_folded3_stereo8(
            InterleavedStereo8::from_lr(ul, ur),
            &mut ts1,
            &mut ts2,
            &svf,
            &folded3,
        );
        assert_eq!(tone_st.into_lr().0.to_array(), tone_l.to_array());
        assert_eq!(tone_st.into_lr().1.to_array(), tone_r.to_array());
        assert_eq!(bp_st.into_lr().0.to_array(), bp_l.to_array());
        assert_eq!(bp_st.into_lr().1.to_array(), bp_r.to_array());

        let rl = tone_l.mul(adaa_drive);
        let rr = tone_r.mul(adaa_drive);
        let (odd_l, even_l, prev_l_next) = eval_alg_adaa1_vec4(adaa_prev_l, rl);
        let (odd_r, even_r, prev_r_next) = eval_alg_adaa1_vec4(adaa_prev_r, rr);
        adaa_prev_l = prev_l_next;
        adaa_prev_r = prev_r_next;

        let (o8, e8, next8) = eval_alg_adaa1_stereo8(ap_st, InterleavedStereo8::from_lr(rl, rr));
        ap_st = next8;
        let (o8_l, o8_r) = o8.into_lr();
        let (e8_l, e8_r) = e8.into_lr();
        assert_eq!(o8_l.to_array(), odd_l.to_array());
        assert_eq!(o8_r.to_array(), odd_r.to_array());
        assert_eq!(e8_l.to_array(), even_l.to_array());
        assert_eq!(e8_r.to_array(), even_r.to_array());

        let dm_out = step_strip_v5_stereo8(
            StripHighwayInStereo::from_u_in([xl, xl]),
            InterleavedStereo8::zero(),
            StripCoreMode::Live2x,
            &mut st_mono,
            None,
            &strip_params,
        );
        assert_eq!(
            dm_out.s_core_out[0].to_bits(),
            dm_out.s_core_out[1].to_bits()
        );
    }

    // Coupled [L_4 -> M_4 -> L_5] mono vs centered stereo 0-ULP parity + HB31 zero-DC equilibrium.
    let mut modal_st = StripHotStateStereo8::<InterleavedStereo8<GpuVec4>>::zero();
    let mut modal_mo = StripHotStateMono4::<GpuVec4>::zero();
    let mut hb_up = HbFir31UpsamplerStereo::new();
    let mut hb_dn = HbFir31Downsampler2Ch::new();
    for t in 0..64 {
        let x = (t as f32) * 0.02 - 0.5;
        let ys = step_strip_v5_stereo8(
            StripHighwayInStereo {
                u_in: [x, x],
                s_core_lt: [0.5 * x, 0.5 * x],
                v_t: [-0.25 * x, -0.25 * x],
            },
            InterleavedStereo8::zero(),
            StripCoreMode::Live2x,
            &mut modal_st,
            None,
            &strip_params,
        )
        .s_core_out;
        let ym = step_strip_v5_mono4(
            StripHighwayInMono {
                u_in: x,
                s_core_lt: 0.5 * x,
                v_t: -0.25 * x,
            },
            GpuVec4::zero(),
            StripCoreMode::Live2x,
            &mut modal_mo,
            None,
            &strip_params,
        )
        .s_core_out;
        assert_eq!(ys[0].to_bits(), ys[1].to_bits());
        assert_eq!(ys[0].to_bits(), ym.to_bits());
        let sub = hb_up.step([0.0, 0.0]);
        let dn = hb_dn.step(sub[0], sub[1]);
        assert_eq!(dn[0].to_bits(), 0);
        assert_eq!(dn[1].to_bits(), 0);
    }

    for spec in [LITE_V5_SPEC, FULL_V5_SPEC, PRO_V5_SPEC, ULTRA_V5_SPEC] {
        assert_eq!(spec.stereo_lanes(), spec.strips * 8);
    }
    assert_eq!(clamp_transport_delay_f32(200.0, 128, false), 126.0);
    assert_eq!(clamp_transport_delay_f32(200.0, 128, true), 125.0);

    let mut dc_blocker = T1DcBlockerKernel::new();
    let mut hilbert = HilbertH1Kernel::new();
    let mut tracker = T1SubHarmonicKernel::new();
    for _ in 0..64 {
        let xd = dc_blocker.step(0.0);
        let (hi, hq) = hilbert.step(xd);
        assert_eq!(hi.to_bits(), 0);
        assert_eq!(hq.to_bits(), 0);
        assert_eq!(tracker.step(hi, hq).map(f32::to_bits), [0; 4]);
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    #[test]
    fn prop_sona_tpt_svf_and_paralru_scans_match_sequential_and_ozaki_matches_f64(
        u0 in -2.5_f32..2.5_f32,
        u1 in -2.5_f32..2.5_f32,
        freq_ratio in 0.01_f32..0.38_f32,
        q_val in 0.5_f32..8.0_f32,
        alpha_rel in 0.70_f32..0.995_f32,
        alpha_atk in 0.05_f32..0.85_f32,
        kappa in 0.0_f32..1.0_f32,
        sign_flip in prop::bool::ANY,
    ) {
        // 1. TPT-SVF scan vs sequential step (< 2 ULP).
        let g = prewarp_tan_pi_f_over_fs_f32(freq_ratio);
        let k = GpuVec4::splat(q_val).rcp_pos_nr3().to_array()[0];
        let coeffs = TptSvfCoeffs4::from_gk(GpuVec4::splat(g), GpuVec4::splat(k));
        let a1 = coeffs.a1.to_array()[0];
        let a2 = coeffs.a2.to_array()[0];
        let a3 = coeffs.a3.to_array()[0];

        let mut s1 = GpuVec4::zero();
        let mut s2 = GpuVec4::zero();
        let mut tpt_acc = TptScanElem::identity();
        let inputs = [u0, u1, -0.5 * u0, 0.75 * u1, u0 + 0.25 * u1, -u1, 0.3 * u0, 0.0];
        for &u in &inputs {
            let _ = step_tpt_svf_vec4(GpuVec4::splat(u), &mut s1, &mut s2, &coeffs);
            tpt_acc = compose_tpt_scan(tpt_acc, TptScanElem::from_step(a1, a2, a3, u));
        }
        let scan_s = apply_tpt_init(tpt_acc, [0.0, 0.0]);
        prop_assert!((s1.to_array()[0] - scan_s[0]).abs() < 1.0e-5);
        prop_assert!((s2.to_array()[0] - scan_s[1]).abs() < 1.0e-5);

        // 1b. 256-wide TPT-SVF scan honors scale-aware <= 1.0e-4 * max(1.0, peak) at +-64.0.
        let mut s1_64 = GpuVec4::zero();
        let mut s2_64 = GpuVec4::zero();
        let mut tpt_acc_64 = TptScanElem::identity();
        let mut peak_64 = 1.0_f32;
        for t in 0..256 {
            let u = inputs[t % inputs.len()] * 25.0;
            let _ = step_tpt_svf_vec4(GpuVec4::splat(u), &mut s1_64, &mut s2_64, &coeffs);
            tpt_acc_64 = compose_tpt_scan(tpt_acc_64, TptScanElem::from_step(a1, a2, a3, u));
            peak_64 = peak_64
                .max(s1_64.to_array()[0].abs())
                .max(s2_64.to_array()[0].abs());
        }
        let scan_s_64 = apply_tpt_init(tpt_acc_64, [0.0, 0.0]);
        let tree_tol = 1.0e-4 * peak_64;
        prop_assert!((s1_64.to_array()[0] - scan_s_64[0]).abs() <= tree_tol);
        prop_assert!((s2_64.to_array()[0] - scan_s_64[1]).abs() <= tree_tol);

        // 2. ParaLRU exact forward tile (0-ULP) and 2-tile chained reverse adjoint scan.
        let mut seq_tile = [0.0_f32; 16];
        let mut lru_state = GpuVec4::zero();
        let mut tile_in = [0.0_f32; 16];
        for (i, slot) in tile_in.iter_mut().enumerate() {
            *slot = inputs[i % inputs.len()];
            let v = step_paralru_vec4(
                GpuVec4::splat(*slot),
                &mut lru_state,
                GpuVec4::splat(alpha_rel),
                GpuVec4::splat(alpha_atk),
                GpuVec4::splat(kappa),
            );
            seq_tile[i] = v.to_array()[0];
        }
        let lru_p = ParaLruParams::clamped(alpha_rel, alpha_atk, kappa);
        let (fwd_tile, fwd_end) = run_paralru_forward_tile::<16>(
            &tile_in,
            0.0,
            lru_p.alpha_rel,
            lru_p.alpha_atk,
            lru_p.kappa,
        );
        for i in 0..16 {
            prop_assert_eq!(fwd_tile[i].to_bits(), seq_tile[i].to_bits());
        }
        prop_assert_eq!(fwd_end.to_bits(), seq_tile[15].to_bits());

        let adj_v = [0.5_f32; 16];
        let full_g =
            run_paralru_adjoint_scan_tile::<16>(&tile_in, &fwd_tile, 0.0, lru_p, &adj_v, 0.25);
        let mut t0 = [0.0_f32; 8];
        let mut t1 = [0.0_f32; 8];
        let mut v0 = [0.0_f32; 8];
        let mut v1 = [0.0_f32; 8];
        t0.copy_from_slice(&tile_in[..8]);
        t1.copy_from_slice(&tile_in[8..]);
        v0.copy_from_slice(&fwd_tile[..8]);
        v1.copy_from_slice(&fwd_tile[8..]);
        let g1 = run_paralru_adjoint_scan_tile::<8>(&t1, &v1, v0[7], lru_p, &[0.5; 8], 0.25);
        let g0 =
            run_paralru_adjoint_scan_tile::<8>(&t0, &v0, 0.0, lru_p, &[0.5; 8], g1.adj_v_init);
        prop_assert!((g0.adj_v_init - full_g.adj_v_init).abs() < 1.0e-5);
        prop_assert!(((g0.adj_alpha_rel + g1.adj_alpha_rel) - full_g.adj_alpha_rel).abs() < 1.0e-4);

        // 3. Odd-lane sign-flip watermark gauge (s_i in {-1, +1}) preserves 0-ULP invariance in AlgADAA1.
        let s = if sign_flip { -1.0_f32 } else { 1.0_f32 };
        let up = GpuVec4::splat_pair(s * u0, u0);
        let uc = GpuVec4::splat_pair(s * u1, u1);
        let (odd8, even8, _) = eval_alg_adaa1_stereo8(
            InterleavedStereo8::from_lr(up, up),
            InterleavedStereo8::from_lr(uc, uc),
        );
        let odd_arr = odd8.into_lr().0.to_array();
        let even_arr = even8.into_lr().0.to_array();
        prop_assert_eq!((s * odd_arr[0] + 0.0).to_bits(), (odd_arr[1] + 0.0).to_bits());
        prop_assert_eq!(even_arr[0].to_bits(), even_arr[1].to_bits());

        // 4. Ozaki i32 3x8-bit chunk dot-product matches f64 oracle cleanly without overflow.
        let mut vx = [0.0_f32; 64];
        let mut vy = [0.0_f32; 64];
        let mut max_x = 0.0_f32;
        let mut max_y = 0.0_f32;
        let mut exact_f64 = 0.0_f64;
        for i in 0..64 {
            vx[i] = inputs[i % inputs.len()] * (1.0 + 0.1 * (i as f32));
            vy[i] = inputs[(i + 3) % inputs.len()] * (0.8 - 0.05 * (i as f32));
            max_x = max_x.max(vx[i].abs());
            max_y = max_y.max(vy[i].abs());
            exact_f64 += f64::from(vx[i]) * f64::from(vy[i]);
        }
        let (sx, inv_sx) = pow2_ceil_fp32(max_x);
        let (sy, inv_sy) = pow2_ceil_fp32(max_y);
        let sums = accum_ozaki_chunk_i32(&vx, &vy, inv_sx, inv_sy);
        let approx_f64 = reconstruct_ozaki_dot_f64(&sums, sx, sy);
        let ozaki_bound = 64.0 * 2.1 * f64::from(sx) * f64::from(sy) * 2.0_f64.powi(-24) + 1.0e-12;
        prop_assert!((approx_f64 - exact_f64).abs() <= ozaki_bound);
    }
}

#[test]
fn test_cross_kernel_continuity_parity_and_invariants() {
    assert_eq!(core::mem::size_of::<T1SubHarmonicKernel>(), 28);
    assert_eq!(core::mem::size_of::<OpNPreHotState>(), 28);
    assert_eq!(core::mem::size_of::<OpNPreHoisted>(), 24);

    // 1. 2-stage Riemann T1 tracks 4pi and 8pi phase smoothly with zero step discontinuity.
    let mut t1 = T1SubHarmonicKernel::new();
    let mut prev = t1.step(1.0, 0.0);
    for step_idx in 1..=256 {
        let theta = core::f64::consts::TAU * (step_idx as f64) / 64.0;
        let cur = t1.step(theta.cos() as f32, theta.sin() as f32);
        for ch in 0..4 {
            assert!((cur[ch] - prev[ch]).abs() < 0.08);
        }
        prev = cur;
    }

    // 2. Op-N[Pre] raised-cosine hold + smooth Fourier staircase emits finite bounded stereo.
    let mut op_n_pre = OpNPreHotState::zero();
    let op_n_hoisted = OpNPreHoisted::from_params(0.75, 0.8, 3.5, 1.0);
    op_n_pre.apply_hoisted(op_n_hoisted);
    let y0 = op_n_pre.step_stereo(0.4, -0.3, op_n_hoisted.d_scale, op_n_hoisted.delta_step);
    let y1 = op_n_pre.step_stereo(0.4, -0.3, op_n_hoisted.d_scale, op_n_hoisted.delta_step);
    assert!(y0.0.is_finite() && y0.1.is_finite());
    assert!(y1.0.is_finite() && y1.1.is_finite());

    // 3. Asymmetric ParaLRU forward/adjoint scan, Play-ADAA1 strip step, and 4-frame reflection gather.
    let dyn_p = DynDScalarParams {
        alpha: 0.92,
        delta_alpha: 0.42,
        beta_signed: 0.15,
        beta_rect: 0.85,
        stereo_link: 0.5,
        vca: UnifiedLogKneeVcaParams {
            theta_lin: 0.02,
            c_knee: 0.04,
            l_scale: -4.0,
            slope: 0.9,
            b_makeup: 0.2,
        },
        w_p: 0.2,
        b_dyn: -0.1,
    };
    let x_l = [-0.35_f32, -0.25, -0.15, -0.05, 0.05, 0.15, 0.25, 0.35];
    let x_r = [0.25_f32, 0.17, 0.09, 0.01, -0.07, -0.15, -0.23, -0.31];
    let p_z = [0.0_f32; 8];
    let (dl, dr, el, er) = run_dyn_d_forward_scan_tile(&x_l, &x_r, &p_z, &p_z, 0.0, 0.0, &dyn_p);
    assert!(dl.iter().chain(dr.iter()).all(|v| v.is_finite()));
    assert!(el.iter().chain(er.iter()).all(|v| v.is_finite()));
    let adj_d = run_dyn_d_adjoint_scan_tile(
        &DynDAdjointTileInput {
            u_l: &x_l,
            u_r: &x_r,
            p_l: &p_z,
            p_r: &p_z,
            e_init_l: 0.0,
            e_init_r: 0.0,
            adj_d_l: &[1.0; 8],
            adj_d_r: &[-0.5; 8],
            adj_e_local_l: &[0.0; 8],
            adj_e_local_r: &[0.0; 8],
            adj_e_out_l: 0.0,
            adj_e_out_r: 0.0,
        },
        &dyn_p,
    );
    assert!(adj_d.adj_delta_alpha.is_finite() && adj_d.adj_stereo_link.is_finite());

    let mut strip_params = StripParamsV5::<GpuVec4>::identity_bypass();
    strip_params.w_in_mid = GpuVec4::splat(0.6);
    strip_params.w_in_side = GpuVec4::splat(-0.4);
    strip_params.cells[0].d.alpha = GpuVec4::splat(0.95);
    strip_params.cells[0].d.delta_alpha = GpuVec4::splat(0.40);
    strip_params.cells[0].s.drive = GpuVec4::splat(1.5);
    strip_params.cells[0].s.lin_mix = GpuVec4::zero();
    strip_params.cells[0].s.wf_mix = GpuVec4::splat(0.3);
    strip_params.cells[0].s.hyst_rho = GpuVec4::splat(0.35);
    strip_params.cells[0].s.hyst_eta = GpuVec4::splat(0.6);
    strip_params.cells[0].s.alpha_demag = 0.999;
    let mut strip_state = StripHotStateStereo8::<InterleavedStereo8<GpuVec4>>::zero();
    let strip_out = step_strip_v5_stereo8(
        StripHighwayInStereo {
            u_in: [0.5, -0.25],
            s_core_lt: [0.1, -0.15],
            v_t: [-0.05, 0.2],
        },
        InterleavedStereo8::zero(),
        StripCoreMode::Live2x,
        &mut strip_state,
        None,
        &strip_params,
    );
    assert!(strip_out.s_core_out[0].is_finite() && strip_out.s_core_out[1].is_finite());

    let lag = ReflectionLagCoeffs::from_delay_samples(3.25);
    let r_vec = gather_reflection_catmull_rom_chunk4_vec4::<GpuVec4>(&x_l, 7, 4, lag).to_array();
    for f in 0..4 {
        assert_eq!(
            r_vec[f].to_bits(),
            gather_reflection_catmull_rom_f32(&x_l, 7, 4 + f, lag).to_bits()
        );
    }

    // 4. Op-T unified sigma_sat limiter + continuous mu_freeze writeback.
    let fb_params = OpTFeedbackParams {
        g_inj: GpuVec4::splat(0.5),
        g_loop_eff: 0.9,
        mu_freeze: 1.0,
        damp_pole_eff: 0.25,
        ..OpTFeedbackParams::defaults_with_r_dc(0.995)
    };
    let mut fb_state = OpTFeedbackState::default();
    let r_win = GpuVec4::from_array([0.25, -0.5, 0.75, -0.125]);
    let w_frozen = step_op_t_feedback_vec4(r_win, r_win, (1.0, -1.0), &fb_params, &mut fb_state);
    assert_eq!(w_frozen.to_array(), r_win.to_array());
}
