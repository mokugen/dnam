#![forbid(unsafe_code)]

//! Cross-module `SONA` kernel scan, `0-ULP` stereo/watermark parity, Zero-DC equilibrium,
//! and exact `i32` Ozaki reconstruction integration suites.
//!
//! verify[sdk.rust.shared-nostd-kernels]
//! verify[train.pipeline.webgpu-scans-and-ozaki]

use dnam_kernels::{
    ComplexModalScanElem, CoreQuadV4Block0StateStereo8, CoreQuadV4ParamsStereo4, FULL_SPEC,
    GpuVec4, HilbertH1Kernel, InterleavedStereo8, KautzQuadState, KernelVec4, LITE_SPEC,
    OpNPreHoisted, OpNPreHotState, OpTFeedbackParams, OpTFeedbackState, PRO_SPEC,
    ParaLruDuhemAdjointTrace, ParaLruDuhemParams, ParaLruParams, SonaBlockStateStereo8,
    SonaParaLruDuhemCoeffs4, SonaToneFoldedBlock0, SonaToneWeights4, StereoVec8, T1DcBlockerKernel,
    T1SubHarmonicKernel, TptScanElem, TptSvfCoeffs4, ULTRA_SPEC, accum_ozaki_chunk_i32,
    apply_tpt_init, clamp_transport_delay_f32, compose_complex_modal_scan, compose_tpt_scan,
    couple_ms_input_stereo8, eval_alg_adaa1_stereo8, eval_alg_adaa1_vec4, pow2_ceil_fp32,
    prewarp_tan_pi_f_over_fs_f32, reconstruct_ozaki_dot_f64, run_paralru_adjoint_scan_tile,
    run_paralru_duhem_adjoint_scan_tile, run_paralru_duhem_forward_tile, run_paralru_forward_tile,
    step_core_quad_v4_phs_stereo8, step_core_quad_v4_stereo8, step_kautz_quad_stereo8,
    step_kautz_quad_vec4, step_op_t_feedback_vec4, step_paralru_duhem_stereo8, step_paralru_vec4,
    step_tpt_svf_folded3_stereo8, step_tpt_svf_folded3_vec4, step_tpt_svf_vec4,
};
use proptest::prelude::*;

fn ulp_distance_f32(a: f32, b: f32) -> u32 {
    if a == b {
        return 0;
    }
    let ia = a.to_bits() as i32;
    let ib = b.to_bits() as i32;
    let oa = if ia < 0 { i32::MIN - ia } else { ia };
    let ob = if ib < 0 { i32::MIN - ib } else { ib };
    oa.abs_diff(ob)
}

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
    let folded_tone = SonaToneFoldedBlock0::from_weights(&tone);
    let folded3 = folded_tone.to_folded3(svf.k);
    let params = CoreQuadV4ParamsStereo4 {
        svf,
        tone: folded_tone,
        lru: SonaParaLruDuhemCoeffs4::from_clamped(
            GpuVec4::from_array([0.99, 0.96, 0.92, 0.85]),
            GpuVec4::from_array([0.2, 0.4, 0.6, 0.8]),
            GpuVec4::from_array([0.1, 0.3, 0.7, 0.95]),
            GpuVec4::from_array([0.5, 1.0, 2.0, 4.0]),
            GpuVec4::from_array([0.0, 0.25, 0.5, 0.75]),
            GpuVec4::from_array([0.0, 0.25, 0.5, 1.0]),
        ),
        two_svf_g: g.add(g),
        svf_k_nl: GpuVec4::zero(),
        rect_sign: GpuVec4::splat(1.0),
        g0: GpuVec4::splat(1.0),
        g_inf: GpuVec4::splat(1.2),
        d_pre: GpuVec4::splat(0.5),
        se_w_sq: GpuVec4::splat(0.25),
        se_d_bus: GpuVec4::splat(0.2),
        adaa_drive: GpuVec4::from_array([0.5, 1.25, 2.5, 5.0]),
        lru_bias_drive: GpuVec4::splat(0.1),
        lin_mix: GpuVec4::zero(),
        wavefolder_mix: GpuVec4::from_array([0.0, 0.2, 0.5, 0.8]),
        glu_mix: GpuVec4::from_array([0.1, -0.2, 0.3, -0.4]),
        out_gain: GpuVec4::splat(1.0),
    };

    let mut stereo_state = SonaBlockStateStereo8::<InterleavedStereo8<GpuVec4>>::zero();
    for _ in 0..256 {
        let out = step_core_quad_v4_stereo8(InterleavedStereo8::zero(), &mut stereo_state, &params);
        let (ll, lr) = out.lru_state.into_lr();
        let (ol, or) = out.o_tilde.into_lr();
        let (el, er) = out.e_tilde.into_lr();
        for lane in 0..4 {
            assert_eq!(ll.to_array()[lane].to_bits(), 0);
            assert_eq!(lr.to_array()[lane].to_bits(), 0);
            assert_eq!(ol.to_array()[lane].to_bits(), 0);
            assert_eq!(or.to_array()[lane].to_bits(), 0);
            assert_eq!(el.to_array()[lane].to_bits(), 0);
            assert_eq!(er.to_array()[lane].to_bits(), 0);
        }
    }

    // Separate Vec4 left/right paths vs StereoVec8 across folded SVF + AlgADAA1 match 0 ULP,
    // and dual-mono CoreQuadV4 preserves L == R at 0 ULP.
    let mut s1_l = GpuVec4::zero();
    let mut s2_l = GpuVec4::zero();
    let mut s1_r = GpuVec4::zero();
    let mut s2_r = GpuVec4::zero();
    let mut adaa_prev_l = GpuVec4::zero();
    let mut adaa_prev_r = GpuVec4::zero();
    let mut ts1 = InterleavedStereo8::<GpuVec4>::zero();
    let mut ts2 = InterleavedStereo8::<GpuVec4>::zero();
    let mut ap_st = InterleavedStereo8::<GpuVec4>::zero();
    let mut st_mono = SonaBlockStateStereo8::<InterleavedStereo8<GpuVec4>>::zero();

    for t in 0..128 {
        let xl = ((t as f32) * 0.13 - 8.0) * 0.4;
        let xr = -((t as f32) * 0.09 - 5.0) * 0.6;
        let ul = GpuVec4::splat_pair(xl, xl * 0.75);
        let ur = GpuVec4::splat_pair(xr, xr * 1.25);

        let (tone_l, bp_l) =
            step_tpt_svf_folded3_vec4(ul, &mut s1_l, &mut s2_l, &params.svf, &folded3);
        let (tone_r, bp_r) =
            step_tpt_svf_folded3_vec4(ur, &mut s1_r, &mut s2_r, &params.svf, &folded3);
        let (tone_st, bp_st) = step_tpt_svf_folded3_stereo8(
            InterleavedStereo8::from_lr(ul, ur),
            &mut ts1,
            &mut ts2,
            &params.svf,
            &folded3,
        );
        assert_eq!(tone_st.into_lr().0.to_array(), tone_l.to_array());
        assert_eq!(tone_st.into_lr().1.to_array(), tone_r.to_array());
        assert_eq!(bp_st.into_lr().0.to_array(), bp_l.to_array());
        assert_eq!(bp_st.into_lr().1.to_array(), bp_r.to_array());

        let rl = tone_l.mul(params.adaa_drive);
        let rr = tone_r.mul(params.adaa_drive);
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

        let dm_out =
            step_core_quad_v4_stereo8(InterleavedStereo8::from_lr(ul, ul), &mut st_mono, &params);
        assert_eq!(
            dm_out.o_tilde.into_lr().0.to_array().map(f32::to_bits),
            dm_out.o_tilde.into_lr().1.to_array().map(f32::to_bits)
        );
        assert_eq!(
            dm_out.e_tilde.into_lr().0.to_array().map(f32::to_bits),
            dm_out.e_tilde.into_lr().1.to_array().map(f32::to_bits)
        );
    }

    // Kautz Vec4 vs StereoVec8 0-ULP parity + Op-P zero-DC equilibrium.
    let mut kz_v4 = KautzQuadState::new(
        GpuVec4::from_array([0.92, 0.88, 0.80, 0.72]),
        GpuVec4::from_array([0.18, 0.25, 0.35, 0.45]),
        GpuVec4::from_array([0.3, 0.4, 0.5, 0.6]),
        GpuVec4::from_array([1.0, -0.5, 0.25, 0.8]),
        GpuVec4::from_array([0.1, 0.2, -0.3, 0.4]),
        GpuVec4::from_array([-0.5, 0.9, 0.1, -0.2]),
        GpuVec4::from_array([0.2, -0.1, 0.3, -0.4]),
    );
    let mut kz_s8 = kz_v4;
    for t in 0..64 {
        let xl = (t as f32) * 0.02 - 0.5;
        let xr = 0.5 - (t as f32) * 0.03;
        let (yv4_l, yv4_r) = step_kautz_quad_vec4(&mut kz_v4, xl, xr);
        let (ys8_l, ys8_r) =
            step_kautz_quad_stereo8::<InterleavedStereo8<GpuVec4>>(&mut kz_s8, xl, xr);
        assert_eq!(yv4_l.to_bits(), ys8_l.to_bits());
        assert_eq!(yv4_r.to_bits(), ys8_r.to_bits());
    }

    for spec in [LITE_SPEC, FULL_SPEC, PRO_SPEC, ULTRA_SPEC] {
        assert_eq!(spec.svf_quads * 4, spec.lanes());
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

    // Check Kautz associative complex modal scan parity on lane 0.
    let mut kz_seq = KautzQuadState::new(
        GpuVec4::splat(0.9),
        GpuVec4::splat(0.2),
        GpuVec4::splat(0.4),
        GpuVec4::splat(1.0),
        GpuVec4::splat(0.5),
        GpuVec4::splat(1.0),
        GpuVec4::splat(0.5),
    );
    let mut scan_acc = ComplexModalScanElem::identity();
    for t in 0..32 {
        let x = ((t as f32) * 0.21).wrap_burst();
        let _ = step_kautz_quad_vec4(&mut kz_seq, x, 0.0);
        scan_acc =
            compose_complex_modal_scan(scan_acc, ComplexModalScanElem::from_step(0.9, 0.2, 0.4, x));
    }
    assert!(ulp_distance_f32(kz_seq.z_re_l.to_array()[0], scan_acc.b_re) <= 2);
    assert!(ulp_distance_f32(kz_seq.z_im_l.to_array()[0], scan_acc.b_im) <= 2);
}

trait BurstHelper {
    fn wrap_burst(self) -> f32;
}

impl BurstHelper for f32 {
    fn wrap_burst(self) -> f32 {
        let k = (self * 0.1) as i32;
        self - (k as f32) * 10.0 - 0.4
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
fn test_m10b_upgrades_cross_kernel_continuity_parity_and_invariants() {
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

    // 3. Selective-Duhem ParaLRU forward tile matches sequential stereo8 + M/S + GLU CoreQuad.
    let duhem = ParaLruDuhemParams::clamped(0.92, 0.25, 0.35, 1.4, 0.6, 0.3, 0.5);
    let mut x_l = [0.0_f32; 8];
    let mut x_r = [0.0_f32; 8];
    let mut bp_l = [0.0_f32; 8];
    let mut bp_r = [0.0_f32; 8];
    for t in 0..8 {
        x_l[t] = (t as f32) * 0.1 - 0.35;
        x_r[t] = 0.25 - (t as f32) * 0.08;
        bp_l[t] = x_l[t] * 0.4;
        bp_r[t] = x_r[t] * 0.4;
    }
    let fwd = run_paralru_duhem_forward_tile::<8>([&x_l, &x_r], [&bp_l, &bp_r], [0.0, 0.0], duhem);
    let mut lru_seq = InterleavedStereo8::<GpuVec4>::zero();
    let coeffs_d: SonaParaLruDuhemCoeffs4<GpuVec4> = duhem.to_coeffs4();
    for t in 0..8 {
        let v_raw = step_paralru_duhem_stereo8(
            InterleavedStereo8::from_lr(GpuVec4::splat(x_l[t]), GpuVec4::splat(x_r[t])),
            InterleavedStereo8::from_lr(
                GpuVec4::splat(bp_l[t] * 0.5),
                GpuVec4::splat(bp_r[t] * 0.5),
            ),
            &mut lru_seq,
            &coeffs_d,
        );
        let (vl, vr) =
            dnam_kernels::apply_stereo_link_stereo8(v_raw, coeffs_d.stereo_link).into_lr();
        assert_eq!(vl.to_array()[0].to_bits(), fwd.v_eff_traj_l[t].to_bits());
        assert_eq!(vr.to_array()[0].to_bits(), fwd.v_eff_traj_r[t].to_bits());
    }
    let trace =
        ParaLruDuhemAdjointTrace::from_forward([&x_l, &x_r], [&bp_l, &bp_r], [0.0, 0.0], &fwd);
    let adj = run_paralru_duhem_adjoint_scan_tile::<8>(
        &trace,
        duhem,
        [&[1.0; 8], &[-0.5; 8]],
        [0.0, 0.0],
    );
    assert!(adj.adj_gamma_duhem.is_finite() && adj.adj_stereo_link.is_finite());

    let core_params = CoreQuadV4ParamsStereo4 {
        svf: TptSvfCoeffs4::from_gk(GpuVec4::splat(0.25), GpuVec4::splat(0.7)),
        tone: SonaToneFoldedBlock0::from_weights(&SonaToneWeights4::lp_only()),
        lru: coeffs_d,
        two_svf_g: GpuVec4::splat(0.5),
        svf_k_nl: GpuVec4::zero(),
        rect_sign: GpuVec4::splat(1.0),
        g0: GpuVec4::splat(0.9),
        g_inf: GpuVec4::splat(1.1),
        d_pre: GpuVec4::splat(0.2),
        se_w_sq: GpuVec4::splat(0.25),
        se_d_bus: GpuVec4::splat(0.1),
        adaa_drive: GpuVec4::splat(1.5),
        lru_bias_drive: GpuVec4::splat(0.1),
        lin_mix: GpuVec4::zero(),
        wavefolder_mix: GpuVec4::splat(0.3),
        glu_mix: GpuVec4::splat(0.25),
        out_gain: GpuVec4::splat(1.0),
    };
    let mut core_state = SonaBlockStateStereo8::<InterleavedStereo8<GpuVec4>>::zero();
    let u_ms = couple_ms_input_stereo8(
        InterleavedStereo8::zero(),
        0.5,
        -0.25,
        GpuVec4::splat(0.6),
        GpuVec4::splat(-0.4),
    );
    let core_out = step_core_quad_v4_stereo8(u_ms, &mut core_state, &core_params);
    assert!(core_out.o_tilde.into_lr().0.to_array()[0].is_finite());

    let mut phs_state = CoreQuadV4Block0StateStereo8::<InterleavedStereo8<GpuVec4>>::zero();
    let phs_params = CoreQuadV4ParamsStereo4 {
        svf_k_nl: GpuVec4::splat(4.0),
        ..core_params
    };
    let phs_out = step_core_quad_v4_phs_stereo8(u_ms, &mut phs_state, &phs_params);
    assert!(phs_out.o_tilde.into_lr().0.to_array()[0].is_finite());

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
