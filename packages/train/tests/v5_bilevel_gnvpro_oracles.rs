#![forbid(unsafe_code)]
//! Integration verification suite for next-generation bi-level `VarPro` / `GNvpro` solvers
//! (`ADR-0030`, `REQ-5.5`, `REQ-5.6`, `REQ-8.5`, `verify[train.pipeline.backbone-trajectory-opt]`,
//! `verify[train.pipeline.nested-varpro-schur]`, `verify[train.pipeline.joint-qat-monotone-and-stat]`):
//!
//! 1. Incoherent (`gamma_phase^2 = 0.02`) `Lite..Ultra` matrix-free `GNvpro` wakeup & monotone `UATT`,
//! 2. `Q = 20` Poincaré $\mathbb{H}^2$ SVF convergence speedup (`< 1/3` steps) + `< 1e-6` central FD,
//! 3. `< 1e-7` macro-frozen equivariant column-energy ridge Envelope-Theorem FD + `a^2` equivariance,
//! 4. Dark `-30 dB` post-clip cabinet `S_3` wave-splitting pre-clip harmonic recovery (`2x` & `1x`),
//! 5. Multi-RHS (`K_rep <= 4`) shared-backbone `M_c` co-training + `0-ULP` pivot readout lock,
//! 6. `< 0.06 dB` analytical `64`-bin `H_diff` `REQ-5.5` dual-rate parity (`G_di === 0`), and
//! 7. Curvature-ordered Babai/`GPTQ` `<` RNE on `f32`/`fp16` + `0-ULP` prefix & `Head 0` linear mute.

mod v5_bilevel_gnvpro_oracles {
    pub(crate) mod helpers;
}

use std::time::Instant;

use dnam_kernels::SONA_V5_FEATURES_PER_STRIP;
use dnam_train::{
    CORE_PDC_BYPASS_1X, CORE_PDC_LIVE_2X, ConstructiveBoosterConfig, EmpiricalFisherLbfgs,
    GNVPRO_MAX_JE_BYTES, GnVproConfig, H_DIFF_DEFAULT_REL_WEIGHT, H_DIFF_NUM_BINS, MultiRhsAuxStem,
    MultiRhsVarProContext, POINCARE_H2_MAX_K, POINCARE_H2_MIN_K, ParallelRunnerConfig,
    PreweightedVarProContext, S3_HOMOTOPY_PLATEAU_BETAS, S3HomotopyContext, SONA_V5_AUX_COL,
    SONA_V5_G_DI_COL, SonaV5EvalConfig, SonaV5ModelF64, SonaV5StripF64, SparseErTapF64,
    StereoTrainingPairs, TierParamMask, UattEvaluator, UattLossConfig, UattLossEvaluator,
    UattLossWeights, VarProConfig, babai_nearest_plane_uplo_u_f32,
    build_analytical_h_diff_gram_uplo_u, build_dry_guide_signal, check_uatt_adjacent_monotone,
    decode_contractive_m4, encode_v5_model_to_arenas, encode_v5_model_to_dnam_bin,
    eval_v5_model_chunked_bptt, eval_v5_model_forward, extract_v5_basis_matrix_1x,
    filter_basis_by_t_reflections, gram_quantization_loss_uplo_u, pack_model_readout_weights,
    pack_tier_grads, pack_tier_params, pack_tier_poincare_h0_scales, poincare_h0_scale_for_k,
    project_readout_perceptual_gn_vpro, quantize_strip_w_ro_head_babai_fp16, quantize_wire_f32,
    quantize_wire_fp16, run_constructive_strip_booster, s3_homotopy_beta_for_step,
    safeguarded_quadratic_armijo_step, set_strip_unity_passthrough, snap_tier_to_exact_wire_babai,
    solve_h_diff_regularized_varpro_readout, tier_basis_dim, unpack_tier_params, uplo_u_index,
    uplo_u_packed_len,
};
use dnam_vm::Tier;
use dnam_vm::bin::{DNBN_FLAG_SINGLE_INPUT, DNBN_FLAG_STEREO_OUT};
use zerocopy::IntoBytes;

use v5_bilevel_gnvpro_oracles::helpers::{
    build_dark_cab_overdrive_truth, build_multi_rhs_truth_triplet, make_correlated_gram,
    make_incoherent_target, make_multisine_dry, measure_live_vs_master_parity_db, render_vm_mono,
    run_poincare_q20_svf_valley, shift_right_pdc,
};

#[test]
fn oracle_incoherent_gnvpro_lite_to_ultra_wakeup_and_monotone_uatt() {
    // verify[train.pipeline.nested-varpro-schur]
    // verify[train.pipeline.joint-qat-monotone-and-stat]
    let sr = 48_000.0;
    let n = 2_048_usize;
    let warmup = 96_usize;
    let dry = make_multisine_dry(n, sr, 0.2);
    let target = make_incoherent_target(n, sr);

    // 1. Direct matrix-free `GNvpro` wakeup from exact zero readout (`y^(0) === 0`) on `Lite`.
    let mut model = SonaV5ModelF64::new(sr);
    model.oversample_factor = 1;
    model.header_flags = DNBN_FLAG_SINGLE_INPUT;
    model.strips[0].w_ro_lr = [[0.0; SONA_V5_FEATURES_PER_STRIP]; 2];
    model.g_di_lr = [0.0; 2];
    let eval_cfg = SonaV5EvalConfig {
        tier: Tier::Lite,
        sample_rate_hz: sr,
        oversample_factor: 1,
        ..SonaV5EvalConfig::default()
    };
    let phi = extract_v5_basis_matrix_1x(&model, &dry, &dry, &eval_cfg).expect("phi");
    let psi = filter_basis_by_t_reflections(&phi, &model, &eval_cfg);
    let pairs = StereoTrainingPairs {
        in_l: &dry,
        in_r: &dry,
        target_l: &target,
        target_r: &target,
    };
    let vp_ctx = PreweightedVarProContext::build(pairs, sr, warmup, 1.0e-5, 0.02, 0).expect("vp");
    let dry_guide = build_dry_guide_signal(&dry, &dry, false);
    let mut loss_eval = UattLossEvaluator::new(
        &dry_guide,
        &target,
        &target,
        UattLossConfig {
            sample_rate_hz: sr,
            warmup,
            is_stereo: false,
            ..UattLossConfig::default()
        },
    )
    .expect("loss_eval");
    let uatt_eval = UattEvaluator::new(&dry_guide, &target, &target, sr, 0.0, false).expect("uatt");

    let gn_res = project_readout_perceptual_gn_vpro(
        &mut model,
        &psi,
        &vp_ctx,
        &mut loss_eval,
        &UattLossWeights::default(),
        &eval_cfg,
        &GnVproConfig {
            mean_gamma_phase_sq: 0.02,
            unlock_from_col: 0,
            lock_g_di_zero: false,
            max_steps: 2,
        },
        Some(&uatt_eval),
    )
    .expect("gn_vpro");
    assert!(
        gn_res.je_bytes <= GNVPRO_MAX_JE_BYTES,
        "J_E footprint {} exceeded 260 KiB budget",
        gn_res.je_bytes
    );
    assert!(
        gn_res.symmetry_broken && gn_res.accepted && gn_res.steps_taken >= 1,
        "expected GNvpro to wake incoherent Lite readout: {gn_res:?}"
    );
    assert!(
        gn_res.final_uatt_loss < gn_res.initial_uatt_loss,
        "GNvpro must strictly lower UATT loss ({} -> {})",
        gn_res.initial_uatt_loss,
        gn_res.final_uatt_loss
    );

    // 2. Full `Lite -> Full -> Pro -> Ultra` constructive booster under `gamma_phase^2 = 0.02`.
    let booster_cfg = ConstructiveBoosterConfig {
        sample_rate_hz: sr,
        oversample_factor: 1,
        warmup_frames: warmup,
        is_stereo: false,
        run_erb_vector_fit: false,
        lite_lbfgs_steps: 4,
        tier_lbfgs_steps: 2,
        ste_polish_steps: 1,
        candidates_per_tier: 1,
        mean_gamma_phase_sq: 0.02,
        parallel: ParallelRunnerConfig::single_thread(),
        ..ConstructiveBoosterConfig::default()
    };
    let boosted = run_constructive_strip_booster(&dry, &dry, &target, &target, &booster_cfg, None)
        .expect("incoherent booster");
    let fwd_lite = eval_v5_model_forward(
        &boosted.model,
        &dry,
        &dry,
        &SonaV5EvalConfig {
            tier: Tier::Lite,
            sample_rate_hz: sr,
            oversample_factor: 1,
            ..SonaV5EvalConfig::default()
        },
    )
    .expect("fwd lite");
    let out_e: f64 = fwd_lite.out_l[warmup..].iter().map(|&v| v * v).sum();
    assert!(
        out_e > 1.0e-3,
        "incoherent Lite booster must produce non-zero output (energy={out_e:.4e})"
    );
    assert!(
        check_uatt_adjacent_monotone(&boosted.tier_summaries),
        "Lite..Ultra incoherent booster must satisfy monotone UATT across all 4 tiers"
    );
}

#[test]
fn oracle_poincare_h2_q20_svf_speedup_and_central_fd_below_1e6() {
    // verify[train.pipeline.backbone-trajectory-opt]
    let sr = 48_000.0;
    let dry = make_multisine_dry(256, sr, 0.5);
    let warmup = 32_usize;
    let eval_cfg = SonaV5EvalConfig {
        tier: Tier::Lite,
        sample_rate_hz: sr,
        oversample_factor: 1,
        ..SonaV5EvalConfig::default()
    };

    assert!(
        (poincare_h0_scale_for_k(POINCARE_H2_MIN_K) - 2.0 * POINCARE_H2_MIN_K * POINCARE_H2_MIN_K)
            .abs()
            < 1.0e-12
    );
    assert!((poincare_h0_scale_for_k(POINCARE_H2_MAX_K) - 1.0).abs() < 1.0e-12);
    assert!((poincare_h0_scale_for_k(1.0) - 1.0).abs() < 1.0e-12);
    assert!((poincare_h0_scale_for_k(3.5) - 1.0).abs() < 1.0e-12);

    // 1. Exact `< 1e-6` central FD on `LogBox` `k` + Euclidean `log2_fc_hz` in `pack_tier_grads`.
    let mut fd_model = SonaV5ModelF64::new(sr);
    fd_model.oversample_factor = 1;
    fd_model.header_flags = DNBN_FLAG_SINGLE_INPUT;
    set_strip_unity_passthrough(&mut fd_model.strips[0]);
    fd_model.strips[0].stages_l[0].log2_fc_hz = [7.5, 8.8, 10.1, 11.4];
    fd_model.strips[0].stages_l[0].k = [0.06, 0.25, 0.85, 2.4];
    fd_model.strips[0].stages_l[0].c_bp = [0.65, -0.45, 0.55, -0.35];
    let mask = TierParamMask {
        tier: Tier::Lite,
        is_stereo: false,
        opt_dynamics: false,
        opt_acoustic: false,
        lock_post_clip_tail: false,
        min_svf_k: POINCARE_H2_MIN_K,
    };
    let (x0, lo, hi) = pack_tier_params(&fd_model, mask);
    // Project onto the exact `pack -> unpack` contractive manifold (`sigma_max(M_c) <= 0.99`)
    // before computing analytic BPTT so `mp`/`mm` perturb smoothly around `fd_model`.
    unpack_tier_params(&mut fd_model, mask, &x0);
    let h0_scales = pack_tier_poincare_h0_scales(&fd_model, mask);
    assert_eq!(h0_scales.len(), x0.len());
    let fwd0 = eval_v5_model_forward(&fd_model, &dry, &dry, &eval_cfg).expect("fwd");
    let adj_l: Vec<f64> = fwd0
        .out_l
        .iter()
        .enumerate()
        .map(|(i, &y)| if i >= warmup { y - dry[i] } else { 0.0 })
        .collect();
    let zero_r = vec![0.0_f64; dry.len()];
    let bptt = eval_v5_model_chunked_bptt(&fd_model, &dry, &dry, &adj_l, &zero_r, &eval_cfg)
        .expect("bptt");
    let g_ana = pack_tier_grads(&fd_model, &bptt.grads, mask);
    let eps = 1.0e-6;
    let mut max_rel = 0.0_f64;
    for idx in 4..12 {
        let mut xp = x0.clone();
        let mut xm = x0.clone();
        xp[idx] = (x0[idx] + eps).min(hi[idx]);
        xm[idx] = (x0[idx] - eps).max(lo[idx]);
        let h_eff = xp[idx] - xm[idx];
        let mut mp = fd_model.clone();
        let mut mm = fd_model.clone();
        unpack_tier_params(&mut mp, mask, &xp);
        unpack_tier_params(&mut mm, mask, &xm);
        let fp = eval_v5_model_forward(&mp, &dry, &dry, &eval_cfg).expect("fp");
        let fm = eval_v5_model_forward(&mm, &dry, &dry, &eval_cfg).expect("fm");
        let lp: f64 = (warmup..dry.len())
            .map(|i| 0.5 * (fp.out_l[i] - dry[i]).powi(2))
            .sum();
        let lm: f64 = (warmup..dry.len())
            .map(|i| 0.5 * (fm.out_l[i] - dry[i]).powi(2))
            .sum();
        let g_fd = (lp - lm) / h_eff;
        let denom = g_ana[idx].abs().max(g_fd.abs()).max(1.0e-7);
        max_rel = max_rel.max((g_ana[idx] - g_fd).abs() / denom);
    }
    assert!(
        max_rel < 1.0e-6,
        "LogBox k + Euclidean log2_fc_hz central FD error {max_rel:.3e} >= 1e-6"
    );

    // 2. `Q = 20` Poincaré H^2 speedup (`< 1/3` steps vs unpreconditioned).
    let steps_unprecond = run_poincare_q20_svf_valley(false);
    let steps_poincare = run_poincare_q20_svf_valley(true);
    assert!(
        steps_poincare * 3 < steps_unprecond,
        "Poincare H^2 must converge in < 1/3 steps at Q=20 (poincare={steps_poincare}, unprecond={steps_unprecond})"
    );
}

#[test]
fn oracle_macro_frozen_equivariant_ridge_envelope_fd_below_1e7_and_scale_equivariance() {
    // verify[train.pipeline.nested-varpro-schur]
    let sr = 48_000.0;
    let n = 256_usize;
    let warmup = 32_usize;
    let dry = make_multisine_dry(n, sr, 0.9);
    let target: Vec<f64> = dry.iter().map(|&x| (2.3 * x).tanh() * 0.72).collect();

    let mut model = SonaV5ModelF64::new(sr);
    model.oversample_factor = 1;
    model.header_flags = DNBN_FLAG_SINGLE_INPUT;
    model.strips[0].stages_s[0].drive = [1.8, 1.5, 1.3, 1.6];
    model.t_reflections[0] = SparseErTapF64 {
        delay_samples_48k: 14.5,
        gain_l: 0.12,
        gain_r: 0.12,
        damp_log2_fc_hz: 11.4,
    };
    let eval_cfg = SonaV5EvalConfig {
        tier: Tier::Lite,
        sample_rate_hz: sr,
        oversample_factor: 1,
        ..SonaV5EvalConfig::default()
    };
    let pairs = StereoTrainingPairs {
        in_l: &dry,
        in_r: &dry,
        target_l: &target,
        target_r: &target,
    };
    let mut vp_ctx =
        PreweightedVarProContext::build(pairs, sr, warmup, 1.0e-4, 0.95, 0).expect("vp");
    vp_ctx
        .freeze_equivariant_column_ridge_for_model(&model, &dry, &dry, &eval_cfg, None)
        .expect("freeze ridge");

    // 1. Verify exact `a^2` scale equivariance on frozen column ridges above `fixed_ridge` floor.
    let mut lin_a = SonaV5ModelF64::new(sr);
    lin_a.oversample_factor = 1;
    lin_a.header_flags = DNBN_FLAG_SINGLE_INPUT;
    set_strip_unity_passthrough(&mut lin_a.strips[0]);
    for l in 0..4 {
        lin_a.strips[0].w_in_mid[l] *= 4.0;
    }
    let mut lin_b = lin_a.clone();
    for l in 0..4 {
        lin_b.strips[0].w_in_mid[l] *= 3.0;
    }
    let mut vp_a = PreweightedVarProContext::build(pairs, sr, warmup, 1.0e-3, 0.95, 0).expect("va");
    let mut vp_b = vp_a.clone();
    vp_a.freeze_equivariant_column_ridge_for_model(&lin_a, &dry, &dry, &eval_cfg, None)
        .expect("fa");
    vp_b.freeze_equivariant_column_ridge_for_model(&lin_b, &dry, &dry, &eval_cfg, None)
        .expect("fb");
    let sa = vp_a.frozen_col_ridge_l.as_ref().expect("fa")[16];
    let sb = vp_b.frozen_col_ridge_l.as_ref().expect("fb")[16];
    let ratio = sb / sa;
    assert!(
        (ratio - 9.0).abs() < 1.0e-5,
        "frozen equivariant ridge on strip column must scale by a^2 = 9.0 (got {ratio:.9})"
    );
    let dry_3x: Vec<f64> = dry.iter().map(|&v| 3.0 * v).collect();
    let mut vp_all = vp_a.clone();
    vp_all
        .freeze_equivariant_column_ridge_for_model(&lin_a, &dry_3x, &dry_3x, &eval_cfg, None)
        .expect("fall");
    let s_all = vp_all.frozen_col_ridge_l.as_ref().expect("fall")[16];
    assert!(
        (s_all / sa - 9.0).abs() < 1.0e-11,
        "full-basis 3x scaling must yield exact a^2 = 9.0 to 1e-11 (got {:.12})",
        s_all / sa
    );

    // 2. Verify `< 1e-7` central FD Envelope-Theorem accuracy across `L_0`, `S_0`, and `t_refl`.
    let mut m_proj = model.clone();
    let proj = vp_ctx
        .project_readout_exact_cholesky(&mut m_proj, &dry, &dry, &eval_cfg)
        .expect("proj");
    let mut gl = vec![0.0_f64; n];
    let mut gr = vec![0.0_f64; n];
    vp_ctx.compute_vp_output_adjoints(&proj.out_l, &proj.out_r, &mut gl, &mut gr);
    let bptt = eval_v5_model_chunked_bptt(&m_proj, &dry, &dry, &gl, &gr, &eval_cfg).expect("bptt");

    let check_fd = |analytic: f64, perturb: &dyn Fn(&mut SonaV5ModelF64, f64)| -> f64 {
        let eps = 1.0e-6;
        let mut mp = model.clone();
        let mut mm = model.clone();
        perturb(&mut mp, eps);
        perturb(&mut mm, -eps);
        let lp = vp_ctx
            .project_readout_exact_cholesky(&mut mp, &dry, &dry, &eval_cfg)
            .expect("lp")
            .vp_loss;
        let lm = vp_ctx
            .project_readout_exact_cholesky(&mut mm, &dry, &dry, &eval_cfg)
            .expect("lm")
            .vp_loss;
        let fd = (lp - lm) / (2.0 * eps);
        (analytic - fd).abs() / analytic.abs().max(fd.abs()).max(1.0e-7)
    };
    let rel_fc = check_fd(bptt.grads.strips[0].stages_l[0].log2_fc_hz[1], &|m, d| {
        m.strips[0].stages_l[0].log2_fc_hz[1] += d;
    });
    let rel_drive = check_fd(bptt.grads.strips[0].stages_s[0].drive[0], &|m, d| {
        m.strips[0].stages_s[0].drive[0] += d;
    });
    let rel_trefl = check_fd(bptt.grads.t_reflections[0].delay_samples_48k, &|m, d| {
        m.t_reflections[0].delay_samples_48k += d;
    });
    assert!(
        rel_fc < 1.0e-7 && rel_drive < 1.0e-7 && rel_trefl < 1.0e-7,
        "macro-frozen equivariant ridge Envelope FD exceeded 1e-7 (fc={rel_fc:.2e}, drive={rel_drive:.2e}, t_refl={rel_trefl:.2e})"
    );
}

#[test]
fn oracle_dark_30db_cab_s3_wave_splitting_recovers_pre_clip_harmonics() {
    // verify[train.pipeline.backbone-trajectory-opt]
    let sr = 48_000.0;
    let n = 1_024_usize;
    let warmup = 64_usize;
    let dry = make_multisine_dry(n, sr, 0.3);
    let truth = build_dark_cab_overdrive_truth(sr);

    assert_eq!(S3_HOMOTOPY_PLATEAU_BETAS, [0.25, 0.08, 0.0]);
    assert_eq!(s3_homotopy_beta_for_step(0, 12), 0.25);
    assert_eq!(s3_homotopy_beta_for_step(4, 12), 0.08);
    assert_eq!(s3_homotopy_beta_for_step(11, 12), 0.0);

    for (os, pdc) in [(2_u16, CORE_PDC_LIVE_2X), (1_u16, CORE_PDC_BYPASS_1X)] {
        let mut t_os = truth.clone();
        t_os.oversample_factor = os;
        let cfg = SonaV5EvalConfig {
            tier: Tier::Lite,
            sample_rate_hz: sr,
            oversample_factor: os,
            ..SonaV5EvalConfig::default()
        };
        let fwd_t = eval_v5_model_forward(&t_os, &dry, &dry, &cfg).expect("fwd truth");
        let pairs = StereoTrainingPairs {
            in_l: &dry,
            in_r: &dry,
            target_l: &fwd_t.out_l,
            target_r: &fwd_t.out_r,
        };
        let vp_ctx = PreweightedVarProContext::build(pairs, sr, warmup + pdc, 1.0e-5, 0.95, 0)
            .expect("vp_ctx");

        let mut student = t_os.clone();
        for c in 0..4 {
            student.strips[0].stages_s[c].drive = [0.65; 4];
            student.strips[0].stages_s[c].g_even = [0.02; 4];
        }
        let (gate, ctx_opt) =
            S3HomotopyContext::try_build(&student, pairs, &cfg, &vp_ctx, warmup + pdc)
                .expect("build s3");
        assert!(
            gate.active && gate.post_hf_rolloff_db > 20.0 && gate.g_di_energy_frac < 0.01,
            "S_3 gate must fire on dark -30 dB cab (os={os}, gate={gate:?})"
        );
        let s3_ctx = ctx_opt.expect("active s3_ctx");

        // Verify combined BPTT central FD on `S_2.drive[0]` at `beta = 0.25`.
        let beta = 0.25;
        let eval_s3_obj = |m: &SonaV5ModelF64| -> f64 {
            let mut mc = m.clone();
            let proj = vp_ctx
                .project_readout_exact_cholesky(&mut mc, &dry, &dry, &cfg)
                .expect("p");
            let s3e = s3_ctx
                .project_s3_virtual_wave(&mc, &dry, &dry, &cfg)
                .expect("s3");
            proj.vp_loss + beta * s3e.s3_loss
        };
        let mut m_proj = student.clone();
        let proj = vp_ctx
            .project_readout_exact_cholesky(&mut m_proj, &dry, &dry, &cfg)
            .expect("p");
        let s3e = s3_ctx
            .project_s3_virtual_wave(&m_proj, &dry, &dry, &cfg)
            .expect("s3");
        let mut gl = vec![0.0_f64; n];
        let mut gr = vec![0.0_f64; n];
        vp_ctx.compute_vp_output_adjoints(&proj.out_l, &proj.out_r, &mut gl, &mut gr);
        let bptt = s3_ctx
            .eval_combined_bptt_grads(&m_proj, &dry, &dry, &gl, &gr, &s3e, beta, &cfg)
            .expect("s3 bptt");
        let eps = 1.0e-6;
        let mut mp = student.clone();
        let mut mm = student.clone();
        mp.strips[0].stages_s[2].drive[0] += eps;
        mm.strips[0].stages_s[2].drive[0] -= eps;
        let g_fd = (eval_s3_obj(&mp) - eval_s3_obj(&mm)) / (2.0 * eps);
        let g_ana = bptt.grads.strips[0].stages_s[2].drive[0];
        let rel = (g_ana - g_fd).abs() / g_ana.abs().max(g_fd.abs()).max(1.0e-6);
        assert!(
            rel < 1.0e-5,
            "S_3 combined FD mismatch at os={os}: ana={g_ana:.6e}, fd={g_fd:.6e}, rel={rel:.2e}"
        );

        if os == 2 {
            let init_s3_loss = s3e.s3_loss;
            let mut cur = student.clone();
            for step in 0..8 {
                let b = s3_homotopy_beta_for_step(step, 12).max(0.08);
                let mut mc = cur.clone();
                let p = vp_ctx
                    .project_readout_exact_cholesky(&mut mc, &dry, &dry, &cfg)
                    .expect("p");
                let e = s3_ctx
                    .project_s3_virtual_wave(&mc, &dry, &dry, &cfg)
                    .expect("s3");
                vp_ctx.compute_vp_output_adjoints(&p.out_l, &p.out_r, &mut gl, &mut gr);
                let g = s3_ctx
                    .eval_combined_bptt_grads(&mc, &dry, &dry, &gl, &gr, &e, b, &cfg)
                    .expect("bptt")
                    .grads;
                let mut norm_sq = 0.0_f64;
                for c in 0..4 {
                    for l in 0..4 {
                        norm_sq += g.strips[0].stages_s[c].drive[l].powi(2)
                            + g.strips[0].stages_s[c].g_even[l].powi(2);
                    }
                }
                let lr = 0.25 / (norm_sq.sqrt() + 1.0);
                for c in 0..4 {
                    for l in 0..4 {
                        cur.strips[0].stages_s[c].drive[l] = (cur.strips[0].stages_s[c].drive[l]
                            - lr * g.strips[0].stages_s[c].drive[l])
                            .clamp(0.1, 8.0);
                        cur.strips[0].stages_s[c].g_even[l] = (cur.strips[0].stages_s[c].g_even[l]
                            - lr * g.strips[0].stages_s[c].g_even[l])
                            .clamp(-1.5, 1.5);
                    }
                }
            }
            let final_s3 = s3_ctx
                .project_s3_virtual_wave(&cur, &dry, &dry, &cfg)
                .expect("s3 final")
                .s3_loss;
            let mean_drive: f64 = (0..4)
                .map(|c| cur.strips[0].stages_s[c].drive[0])
                .sum::<f64>()
                / 4.0;
            assert!(
                final_s3 < 0.75 * init_s3_loss && mean_drive > 0.75,
                "S_3 homotopy must recover pre-clip saturation under -30 dB cab (init_s3={init_s3_loss:.4e}, final_s3={final_s3:.4e}, mean_drive={mean_drive:.3})"
            );
        }
    }
}

#[test]
fn oracle_multi_rhs_shared_backbone_co_trains_mc_and_locks_pivot_readout() {
    // verify[train.pipeline.backbone-trajectory-opt]
    let sr = 48_000.0;
    let n = 512_usize;
    let warmup = 48_usize;
    let dry = make_multisine_dry(n, sr, 0.7);
    let eval_cfg = SonaV5EvalConfig {
        tier: Tier::Lite,
        sample_rate_hz: sr,
        oversample_factor: 1,
        ..SonaV5EvalConfig::default()
    };
    let (truth, m_aux1, m_aux2) = build_multi_rhs_truth_triplet(sr);
    let y_pivot = eval_v5_model_forward(&truth, &dry, &dry, &eval_cfg).expect("y0");
    let y_aux1 = eval_v5_model_forward(&m_aux1, &dry, &dry, &eval_cfg).expect("y1");
    let y_aux2 = eval_v5_model_forward(&m_aux2, &dry, &dry, &eval_cfg).expect("y2");

    let pairs = StereoTrainingPairs {
        in_l: &dry,
        in_r: &dry,
        target_l: &y_pivot.out_l,
        target_r: &y_pivot.out_r,
    };
    let vp_ctx = PreweightedVarProContext::build(pairs, sr, warmup, 1.0e-5, 0.95, 0).expect("vp");
    let mrhs = MultiRhsVarProContext::build(
        &vp_ctx,
        &[
            MultiRhsAuxStem {
                target_l: y_aux1.out_l,
                target_r: y_aux1.out_r,
            },
            MultiRhsAuxStem {
                target_l: y_aux2.out_l,
                target_r: y_aux2.out_r,
            },
        ],
    );

    let mut student = truth.clone();
    student.strips[0].stages_m[1].cols = decode_contractive_m4(&[0.0; 16]);

    let mut m_single = student.clone();
    let mut m_multi = student.clone();
    let p_single = vp_ctx
        .project_readout_exact_cholesky(&mut m_single, &dry, &dry, &eval_cfg)
        .expect("single");
    let p_multi = mrhs
        .project_readout_multi_rhs_cached(&vp_ctx, &mut m_multi, &dry, &dry, &eval_cfg, None)
        .expect("multi");
    assert_eq!(
        m_multi.strips[0].w_ro_lr, m_single.strips[0].w_ro_lr,
        "Multi-RHS must lock model w_ro_lr strictly to ReferencePivot stem 0"
    );
    assert!((p_multi.pivot.vp_loss - p_single.vp_loss).abs() < 1.0e-12);

    // Exact `< 1e-7` Multi-RHS Envelope-Theorem central FD on shared `M_1`.
    let g_multi = mrhs
        .eval_multi_rhs_bptt_grads_cached(
            &vp_ctx,
            &m_multi,
            &p_multi,
            (&dry, &dry),
            &eval_cfg,
            None,
        )
        .expect("grads");
    let eps = 1.0e-6;
    let mut mp = student.clone();
    let mut mm = student.clone();
    mp.strips[0].stages_m[1].cols[0][2] += eps;
    mm.strips[0].stages_m[1].cols[0][2] -= eps;
    let lp = mrhs
        .project_readout_multi_rhs_cached(&vp_ctx, &mut mp, &dry, &dry, &eval_cfg, None)
        .expect("lp")
        .joint_loss;
    let lm = mrhs
        .project_readout_multi_rhs_cached(&vp_ctx, &mut mm, &dry, &dry, &eval_cfg, None)
        .expect("lm")
        .joint_loss;
    let g_fd = (lp - lm) / (2.0 * eps);
    let g_ana = g_multi.strips[0].stages_m[1].cols[0][2];
    let rel = (g_ana - g_fd).abs() / g_ana.abs().max(g_fd.abs()).max(1.0e-7);
    assert!(
        rel < 1.0e-7,
        "Multi-RHS Envelope-Theorem FD on M_1 failed: ana={g_ana:.6e}, fd={g_fd:.6e}, rel={rel:.2e}"
    );

    // Multi-RHS co-training lowers joint off-pivot loss strictly below initial.
    let init_joint = p_multi.joint_loss;
    let mask = TierParamMask {
        tier: Tier::Lite,
        is_stereo: false,
        opt_dynamics: false,
        opt_acoustic: false,
        lock_post_clip_tail: false,
        min_svf_k: POINCARE_H2_MIN_K,
    };
    let (mut x, lo, hi) = pack_tier_params(&student, mask);
    let mut opt = EmpiricalFisherLbfgs::new(x.len());
    let mut cur_m = student.clone();
    let mut cur_proj = mrhs
        .project_readout_multi_rhs_cached(&vp_ctx, &mut cur_m, &dry, &dry, &eval_cfg, None)
        .expect("init");
    for _ in 0..10 {
        let g_eval = mrhs
            .eval_multi_rhs_bptt_grads_cached(
                &vp_ctx,
                &cur_m,
                &cur_proj,
                (&dry, &dry),
                &eval_cfg,
                None,
            )
            .expect("g");
        let grad = pack_tier_grads(&cur_m, &g_eval, mask);
        opt.set_poincare_h0_scales(&pack_tier_poincare_h0_scales(&cur_m, mask));
        let dir = opt.compute_direction(&grad);
        let g0: f64 = grad.iter().zip(&dir).map(|(&a, &b)| a * b).sum();
        if g0 >= 0.0 {
            opt.reset_history();
            continue;
        }
        let mut alpha = 1.0_f64;
        let mut accepted = false;
        let mut bt = 0_usize;
        for _ in 0..10 {
            let cand: Vec<f64> = (0..x.len())
                .map(|i| (x[i] + alpha * dir[i]).clamp(lo[i], hi[i]))
                .collect();
            let mut m_try = cur_m.clone();
            unpack_tier_params(&mut m_try, mask, &cand);
            let p_try = mrhs
                .project_readout_multi_rhs_cached(&vp_ctx, &mut m_try, &dry, &dry, &eval_cfg, None)
                .expect("try");
            if p_try.joint_loss < cur_proj.joint_loss {
                let s: Vec<f64> = (0..x.len()).map(|i| cand[i] - x[i]).collect();
                let g_next = mrhs
                    .eval_multi_rhs_bptt_grads_cached(
                        &vp_ctx,
                        &m_try,
                        &p_try,
                        (&dry, &dry),
                        &eval_cfg,
                        None,
                    )
                    .expect("gn");
                let gn_vec = pack_tier_grads(&m_try, &g_next, mask);
                let y: Vec<f64> = (0..x.len()).map(|i| gn_vec[i] - grad[i]).collect();
                opt.record_curvature(s, y);
                x = cand;
                cur_m = m_try;
                cur_proj = p_try;
                accepted = true;
                break;
            }
            bt += 1;
            alpha =
                safeguarded_quadratic_armijo_step(cur_proj.joint_loss, p_try.joint_loss, g0, alpha);
        }
        opt.record_tr_outcome(accepted, bt);
        if !accepted {
            opt.reset_history();
        }
    }
    assert!(
        cur_proj.joint_loss < 0.70 * init_joint,
        "Multi-RHS co-training must substantially reduce joint M_c loss ({init_joint:.4e} -> {:.4e})",
        cur_proj.joint_loss
    );
}

#[test]
fn oracle_h_diff_analytical_dual_rate_gram_clears_req_5_5_below_0_06_db() {
    // verify[train.pipeline.nested-varpro-schur]
    let sr = 48_000.0;
    let n = 2_048_usize;
    let warmup = 64_usize;
    assert_eq!(H_DIFF_NUM_BINS, 64);

    let mut model = SonaV5ModelF64::new(sr);
    model.oversample_factor = 2;
    model.header_flags = DNBN_FLAG_SINGLE_INPUT;
    set_strip_unity_passthrough(&mut model.strips[0]);
    model.strips[0].stages_l[2].log2_fc_hz = [11.6, 12.1, 12.6, 13.1];
    model.strips[0].stages_l[2].k = [0.65, 0.55, 0.70, 0.60];
    model.strips[0].stages_l[4].log2_fc_hz = [11.8, 12.3, 12.8, 13.2];
    model.strips[0].stages_l[4].k = [0.70, 0.65, 0.75, 0.60];
    model.g_di_lr = [0.35, 0.35];

    let t0 = Instant::now();
    let (h_l, h_r) = build_analytical_h_diff_gram_uplo_u(&model, Tier::Lite, sr, false);
    assert!(t0.elapsed().as_secs_f64() < 0.25);
    let dim = tier_basis_dim(Tier::Lite);
    assert_eq!(h_l.len(), uplo_u_packed_len(dim));
    assert_eq!(h_l, h_r);
    for c in 0..dim {
        assert!(h_l[uplo_u_index(c, c)] >= 0.0 && h_l[uplo_u_index(c, c)].is_finite());
        for &zero_col in &[SONA_V5_G_DI_COL, SONA_V5_AUX_COL] {
            let (r, col) = if c <= zero_col {
                (c, zero_col)
            } else {
                (zero_col, c)
            };
            assert_eq!(
                h_l[uplo_u_index(r, col)].to_bits(),
                0.0_f64.to_bits(),
                "H_diff must be identically 0.0 on G_di/AUX ({r},{col})"
            );
        }
    }

    let dry = make_multisine_dry(n, sr, 0.4);
    let target = shift_right_pdc(&dry, CORE_PDC_LIVE_2X);
    let eval_cfg = SonaV5EvalConfig {
        tier: Tier::Lite,
        sample_rate_hz: sr,
        oversample_factor: 2,
        ..SonaV5EvalConfig::default()
    };
    let vp_cfg = VarProConfig {
        warmup_frames: warmup + CORE_PDC_LIVE_2X,
        ridge_rel: 1.0e-5,
        unlock_from_col: 0,
        ..VarProConfig::default()
    };
    let solved = solve_h_diff_regularized_varpro_readout(
        &model,
        &model,
        StereoTrainingPairs {
            in_l: &dry,
            in_r: &dry,
            target_l: &target,
            target_r: &target,
        },
        &eval_cfg,
        &vp_cfg,
        H_DIFF_DEFAULT_REL_WEIGHT,
    )
    .expect("h_diff solve")
    .expect("h_diff model");

    let bin = encode_v5_model_to_dnam_bin(&solved, Tier::Ultra).expect("encode bin");
    let (y_live, pdc_live) = render_vm_mono(&bin, Tier::Lite, sr, false, &dry);
    let (y_master, pdc_master) = render_vm_mono(&bin, Tier::Lite, sr, true, &dry);

    let (parity_db, spec_parity_db) =
        measure_live_vs_master_parity_db(&y_live, pdc_live, &y_master, pdc_master, warmup);
    assert!(
        parity_db < 0.06 && spec_parity_db < 0.06,
        "H_diff must clear REQ-5.5 < 0.06 dB Live 2x vs Master 4x parity (rms={parity_db:.4} dB, spec={spec_parity_db:.4} dB)"
    );
}

#[test]
fn oracle_babai_gptq_beats_rne_on_f32_and_fp16_with_0ulp_prefix_and_head0_mute() {
    // verify[train.pipeline.nested-varpro-schur]
    // verify[train.pipeline.joint-qat-monotone-and-stat]
    let dim = SONA_V5_FEATURES_PER_STRIP;
    let gram = make_correlated_gram(dim);

    // 1. `f64 -> f32` Babai strictly beats RNE while pinning lower-tier prefix `0..14` at `0-ULP`.
    let w_f64: Vec<f64> = (0..dim)
        .map(|i| {
            let sgn = if i % 2 == 0 { 1.0 } else { -1.0 };
            sgn * (0.314159265358979 + 0.0718281828459 * (i as f64))
        })
        .collect();
    let unlock_col = 14_usize;
    let q_babai_f32 = babai_nearest_plane_uplo_u_f32(&gram, &w_f64, unlock_col).expect("babai f32");
    let mut q_rne_f32 = w_f64.clone();
    for v in &mut q_rne_f32[unlock_col..] {
        *v = quantize_wire_f32(*v);
    }
    for i in 0..unlock_col {
        assert_eq!(q_babai_f32[i].to_bits(), w_f64[i].to_bits());
    }
    let loss_babai_f32 = gram_quantization_loss_uplo_u(&gram, &w_f64, &q_babai_f32);
    let loss_rne_f32 = gram_quantization_loss_uplo_u(&gram, &w_f64, &q_rne_f32);
    assert!(
        loss_babai_f32 < loss_rne_f32,
        "Babai f32 must strictly beat RNE (babai={loss_babai_f32:.3e} vs rne={loss_rne_f32:.3e})"
    );

    // 2. `f64 -> fp16` Babai on `w_ro_head[1..8]` strictly beats RNE AND pins `Head 0` at `0-ULP`
    // for exact `z_head[0] = -1.0` linear mute (`REQ-8.5`).
    let mut strip_babai = SonaV5StripF64::identity();
    for f in 0..dim {
        let base_v = f64::from((0.25 * ((f as f64) * 0.37).sin()) as f32);
        strip_babai.w_ro_lr[0][f] = base_v;
        strip_babai.w_ro_lr[1][f] = base_v;
        strip_babai.w_ro_head[0][0][f] = base_v;
        strip_babai.w_ro_head[0][1][f] = base_v;
        for k in 1..8 {
            let v = 0.65 * (((f as f64) * 0.43 + (k as f64) * 1.17).cos())
                + 0.123456789 * ((k as f64) - 3.5);
            strip_babai.w_ro_head[k][0][f] = v;
            strip_babai.w_ro_head[k][1][f] = v;
        }
    }
    let strip_orig = strip_babai;
    quantize_strip_w_ro_head_babai_fp16(&mut strip_babai, &gram, None, false, true)
        .expect("babai fp16 heads");

    for f in 0..dim {
        assert_eq!(
            strip_babai.w_ro_head[0][0][f].to_bits(),
            strip_orig.w_ro_head[0][0][f].to_bits(),
            "Head 0 Left col {f} must be 0-ULP pinned"
        );
        let z_head_mute = -1.0_f64;
        assert_eq!(
            strip_babai.w_ro_lr[0][f] + z_head_mute * strip_babai.w_ro_head[0][0][f],
            0.0,
            "z_head[0] = -1.0 linear mute must cancel identically to 0.0"
        );
    }
    let mut sum_babai_fp16 = 0.0_f64;
    let mut sum_rne_fp16 = 0.0_f64;
    for k in 1..8 {
        let w_k = &strip_orig.w_ro_head[k][0];
        let q_b = &strip_babai.w_ro_head[k][0];
        let q_r: Vec<f64> = w_k.iter().map(|&v| quantize_wire_fp16(v)).collect();
        sum_babai_fp16 += gram_quantization_loss_uplo_u(&gram, w_k, q_b);
        sum_rne_fp16 += gram_quantization_loss_uplo_u(&gram, w_k, &q_r);
    }
    assert!(
        sum_babai_fp16 < sum_rne_fp16,
        "Babai fp16 w_ro_head[1..8] must strictly beat RNE (babai={sum_babai_fp16:.3e} vs rne={sum_rne_fp16:.3e})"
    );

    // 3. `snap_tier_to_exact_wire_babai` on `Tier::Full` leaves `Arena 0` `0-ULP` untouched!
    let sr = 48_000.0;
    let n = 512_usize;
    let dry = make_multisine_dry(n, sr, 0.1);
    let mut model = SonaV5ModelF64::new(sr);
    model.oversample_factor = 1;
    model.header_flags = DNBN_FLAG_STEREO_OUT;
    set_strip_unity_passthrough(&mut model.strips[0]);
    set_strip_unity_passthrough(&mut model.strips[1]);
    model.strips[1].w_ro_lr[0][16] = 0.31415926535;
    model.strips[1].w_ro_lr[1][17] = -0.27182818284;
    let eval_cfg = SonaV5EvalConfig {
        tier: Tier::Full,
        sample_rate_hz: sr,
        oversample_factor: 1,
        ..SonaV5EvalConfig::default()
    };
    let phi = extract_v5_basis_matrix_1x(&model, &dry, &dry, &eval_cfg).expect("phi full");
    let vp_ctx = PreweightedVarProContext::build(
        StereoTrainingPairs {
            in_l: &dry,
            in_r: &dry,
            target_l: &dry,
            target_r: &dry,
        },
        sr,
        32,
        1.0e-5,
        0.95,
        tier_basis_dim(Tier::Lite),
    )
    .expect("vp full");
    let arena0_before = encode_v5_model_to_arenas(&model, Tier::Ultra)
        .arena0
        .as_bytes()
        .to_vec();
    let (wl_before, _) = pack_model_readout_weights(&model, Tier::Lite);
    snap_tier_to_exact_wire_babai(&mut model, Tier::Full, &phi, &vp_ctx, &eval_cfg)
        .expect("snap babai full");
    let arena0_after = encode_v5_model_to_arenas(&model, Tier::Ultra)
        .arena0
        .as_bytes()
        .to_vec();
    let (wl_after, _) = pack_model_readout_weights(&model, Tier::Lite);
    assert_eq!(
        arena0_before, arena0_after,
        "snap_tier_to_exact_wire_babai(Full) must preserve Arena 0 at 0-ULP"
    );
    assert_eq!(wl_before, wl_after);
}
