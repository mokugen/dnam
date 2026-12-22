//! Direct-submodule integration oracle suite verifying Observable Rank-$r$ `PiSSA` `Subspace-LM`,
//! `(I - U_r U_r^T)` nullspace consensus priors, stratified 4-regime warm-carry multiple-shooting
//! across `> 85 ms` (`350 ms` echo, `250 ms` optical release, and `R2` hot `-12 -> -1.5 dBFS`
//! steps), and `1`-vs-`4` worker `0-ULP` SHA-256 `"CTLC"` determinism (`ADR-0030`, `REQ-4.3`,
//! `ref[train.pipeline.control-projection-fit]`).

#![forbid(unsafe_code)]

use core::f64::consts::TAU;

use dnam_train::perceptual::loss::{
    AdaptiveDualWeights, UattLossConfig, UattLossEvaluator, UattLossWeights, build_dry_guide_signal,
};
use dnam_train::runner::parallel::ParallelRunnerConfig;
use dnam_train::solver::afars::{
    AfarsControlMeta, AfarsControlStem, AfarsHomotopyConfig, CircuitUnionBoardConfig,
    MULTIPLE_SHOOTING_TOTAL_FRAMES, ObservableSubspaceBasis, SubspaceLmSolveOptions,
    apply_afars_targets_to_model_f64, build_four_regime_shooting_plan,
    build_simo_circuit_union_board, latch_multiple_shooting_carries, pullback_afars_targets_f64,
    route_controls_from_audio_observables, solve_single_setting_with_options,
    solve_stems_two_wave_homotopy,
};
use dnam_train::solver::booster::set_strip_unity_passthrough;
use dnam_train::solver::eval::{
    SonaV5EvalConfig, eval_v5_model_chunked_bptt, eval_v5_model_forward,
    eval_v5_model_forward_carrying_state,
};
use dnam_train::solver::model::SonaV5ModelF64;
use dnam_vm::Tier;
use dnam_vm::bin::{
    AFARS_Z_HEAD_DIM, AfarsTargetId, AfarsTargetKind, DNBN_FLAG_STEREO_OUT, OpTQuadParam,
    StripDParam, StripLParam, StripSParam,
};
use dnam_vm::control::ControlClampDescriptor;
use sha2::{Digest, Sha256};
use zerocopy::IntoBytes;

fn broadband_multisine(
    n: usize,
    sr: f64,
    seed_phase: f64,
    amp_fn: impl Fn(usize) -> f64,
) -> Vec<f64> {
    let freqs = [
        73.0, 131.0, 233.0, 415.0, 740.0, 1_318.0, 2_349.0, 4_186.0, 7_458.0, 12_800.0,
    ];
    let mut out = vec![0.0_f64; n];
    for (i, dst) in out.iter_mut().enumerate() {
        let a = amp_fn(i);
        if a == 0.0 {
            continue;
        }
        let t = (i as f64) / sr;
        let mut s = 0.0_f64;
        for (fi, &f) in freqs.iter().enumerate() {
            s += (TAU * f * t + seed_phase + (fi as f64) * 1.19).sin();
        }
        *dst = a * s;
    }
    out
}

fn phase_lock_db(pred: &[f64], tgt: &[f64], start: usize) -> f64 {
    let mut err = 0.0_f64;
    let mut ref_e = 1.0e-12_f64;
    for (&p, &t) in pred[start..].iter().zip(&tgt[start..]) {
        let d = p - t;
        err += d * d;
        ref_e += t * t;
    }
    10.0 * (err / ref_e).max(1.0e-12).log10()
}

fn mk_stem<'a>(
    stem_index: u16,
    is_reference_pivot: bool,
    u0: f32,
    dry: &'a [f64],
    tgt: &'a dnam_train::solver::eval::SonaV5ForwardOutput,
) -> AfarsControlStem<'a> {
    let mut u_norm = [0.0_f32; 16];
    u_norm[0] = u0;
    AfarsControlStem {
        stem_index,
        is_reference_pivot,
        is_sweep: false,
        enabled: true,
        stem_weight: 1.0,
        switch_opts: [0; 16],
        u_norm,
        dry_l: dry,
        dry_r: dry,
        target_l: &tgt.out_l,
        target_r: &tgt.out_r,
        sweep_windows: &[],
        freeze_hold_window: None,
    }
}

fn make_strip0_board(sr: f64) -> SonaV5ModelF64 {
    let mut board = SonaV5ModelF64::new(sr);
    board.oversample_factor = 1;
    board.header_flags &= !DNBN_FLAG_STEREO_OUT;
    set_strip_unity_passthrough(&mut board.strips[0]);
    board.strips[0].w_in_mid = [0.65, 0.0, 0.0, 0.0];
    board.strips[0].stages_l[0].log2_fc_hz = [10.0, 10.0, 10.0, 10.0];
    board.strips[0].stages_l[0].k = [0.8, 0.8, 0.8, 0.8];
    board.strips[0].stages_l[0].c_lp = [1.0, 0.0, 0.0, 0.0];
    board.strips[0].stages_l[0].c_u = [0.0; 4];
    board.strips[0].stages_s[0].drive = [2.2, 1.0, 1.0, 1.0];
    board.strips[0].stages_s[0].lin_mix = [0.0, 1.0, 1.0, 1.0];
    board.strips[0].w_ro_lr[0][16] = 0.85;
    board.strips[0].w_ro_lr[1][16] = 0.85;
    board.g_di_lr = [0.05, 0.05];
    board
}

#[test]
fn test_subspace_lm_zero_nullspace_drift_and_prior_projection_hook() {
    let sr = 48_000.0;
    let n = 4_096;
    let dry = broadband_multisine(n, sr, 0.3, |_| 0.045);
    let board = make_strip0_board(sr);
    let eval_cfg = SonaV5EvalConfig {
        tier: Tier::Lite,
        sample_rate_hz: sr,
        oversample_factor: 1,
        ..SonaV5EvalConfig::default()
    };

    // Coords 0..3 act on active Strip 0 lane 0; coords 3..6 act on silent Strip 0 lane 3 (`w_in=0`).
    let target_kinds = vec![
        AfarsTargetKind::StripL {
            strip: 0,
            stage: 0,
            lane: 0,
            param: StripLParam::Log2Fc,
        },
        AfarsTargetKind::StripS {
            strip: 0,
            cell: 0,
            lane: 0,
            param: StripSParam::Log2Drive,
        },
        AfarsTargetKind::Slot31 { ch: 0 },
        AfarsTargetKind::StripL {
            strip: 0,
            stage: 0,
            lane: 3,
            param: StripLParam::Log2Fc,
        },
        AfarsTargetKind::StripS {
            strip: 0,
            cell: 0,
            lane: 3,
            param: StripSParam::Log2Drive,
        },
        AfarsTargetKind::StripS {
            strip: 0,
            cell: 0,
            lane: 3,
            param: StripSParam::GEven,
        },
    ];
    let target_ids: Vec<AfarsTargetId> = target_kinds
        .iter()
        .map(|&k| AfarsTargetId::encode(k).unwrap())
        .collect();

    let true_delta = vec![-0.85, 0.55, 0.25, 0.0, 0.0, 0.0];
    let app_true = apply_afars_targets_to_model_f64(
        &board,
        &eval_cfg,
        &target_kinds,
        &true_delta,
        &[0.0; AFARS_Z_HEAD_DIM],
    );
    let y_tgt = eval_v5_model_forward(&app_true.model, &dry, &dry, &app_true.eval_cfg).unwrap();

    let stem = mk_stem(1, false, 0.0, &dry, &y_tgt);
    let cfg = AfarsHomotopyConfig {
        tier: Tier::Lite,
        sample_rate_hz: sr,
        oversample_factor: 1,
        is_stereo: false,
        max_iters_per_setting: 16,
        max_eval_frames: n,
        ..AfarsHomotopyConfig::default()
    };

    // 1. Default solve (`lambda_nullspace == 0`): zero orthogonal nullspace drift (`< 1e-12`).
    let pred_init = vec![0.0, 0.0, 0.0, 0.35, -0.45, 0.15];
    let (res_free, _) = solve_single_setting_with_options(
        &board,
        &stem,
        &target_ids,
        &target_kinds,
        &pred_init,
        &[0.0; AFARS_Z_HEAD_DIM],
        None,
        false,
        &cfg,
        &SubspaceLmSolveOptions::default(),
    )
    .unwrap();
    for k in 3..6 {
        assert!(
            (res_free.theta_hat_delta[k] - pred_init[k]).abs() < 1.0e-12,
            "orthogonal nullspace coord {k} drifted: init={} got={}",
            pred_init[k],
            res_free.theta_hat_delta[k]
        );
    }
    let app_free = apply_afars_targets_to_model_f64(
        &board,
        &eval_cfg,
        &target_kinds,
        &res_free.theta_hat_delta,
        &res_free.z_head_hat_per_strip[0].map(f64::from),
    );
    let y_free = eval_v5_model_forward(&app_free.model, &dry, &dry, &app_free.eval_cfg).unwrap();
    let pl_free = phase_lock_db(&y_free.out_l, &y_tgt.out_l, 256);
    assert!(
        pl_free <= -30.0,
        "Subspace-LM expected <= -30 dB fit, got {pl_free:.2} dB"
    );

    // 2. Explicit `(theta_prior, lambda_nullspace = 3.0)` hook pulls ONLY `(I - U_r U_r^T)`
    //    nullspace coordinates toward `theta_prior` with zero observable-subspace bias.
    let prior = vec![2.5, -2.5, -2.0, -0.85, 0.75, -0.25];
    let pred_zero_obs = vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let (res_prior, _) = solve_single_setting_with_options(
        &board,
        &stem,
        &target_ids,
        &target_kinds,
        &pred_zero_obs,
        &[0.0; AFARS_Z_HEAD_DIM],
        None,
        false,
        &cfg,
        &SubspaceLmSolveOptions {
            theta_prior: Some(&prior),
            lambda_nullspace: 3.0,
            ..SubspaceLmSolveOptions::default()
        },
    )
    .unwrap();
    for k in 3..6 {
        let expected = 0.75 * prior[k];
        assert!(
            (res_prior.theta_hat_delta[k] - expected).abs() < 1.0e-11,
            "nullspace prior pull mismatch on coord {k}: expected={expected} got={}",
            res_prior.theta_hat_delta[k]
        );
    }
    let app_prior = apply_afars_targets_to_model_f64(
        &board,
        &eval_cfg,
        &target_kinds,
        &res_prior.theta_hat_delta,
        &res_prior.z_head_hat_per_strip[0].map(f64::from),
    );
    let y_prior = eval_v5_model_forward(&app_prior.model, &dry, &dry, &app_prior.eval_cfg).unwrap();
    let pl_prior = phase_lock_db(&y_prior.out_l, &y_tgt.out_l, 256);
    assert!(
        pl_prior <= -30.0,
        "nullspace prior must not bias observable fit: pl_prior={pl_prior:.2} dB"
    );
    assert!(!res_prior.pullback_b_rows.is_empty() && res_prior.pullback_b_rows.len() <= 8);
}

#[test]
fn test_subspace_lm_outperforms_first_order_steepest_descent_on_coupled_uatt() {
    let sr = 48_000.0;
    let n = 4_096;
    let dry = broadband_multisine(n, sr, 0.7, |_| 0.05);
    let board = make_strip0_board(sr);
    let eval_cfg = SonaV5EvalConfig {
        tier: Tier::Lite,
        sample_rate_hz: sr,
        oversample_factor: 1,
        ..SonaV5EvalConfig::default()
    };

    let target_kinds = vec![
        AfarsTargetKind::StripL {
            strip: 0,
            stage: 0,
            lane: 0,
            param: StripLParam::Log2Fc,
        },
        AfarsTargetKind::StripL {
            strip: 0,
            stage: 0,
            lane: 0,
            param: StripLParam::K,
        },
        AfarsTargetKind::StripS {
            strip: 0,
            cell: 0,
            lane: 0,
            param: StripSParam::Log2Drive,
        },
        AfarsTargetKind::Slot31 { ch: 0 },
    ];
    let target_ids: Vec<AfarsTargetId> = target_kinds
        .iter()
        .map(|&k| AfarsTargetId::encode(k).unwrap())
        .collect();
    let true_delta = vec![-1.35, -0.45, 0.85, 0.35];
    let app_true = apply_afars_targets_to_model_f64(
        &board,
        &eval_cfg,
        &target_kinds,
        &true_delta,
        &[0.0; AFARS_Z_HEAD_DIM],
    );
    let y_tgt = eval_v5_model_forward(&app_true.model, &dry, &dry, &app_true.eval_cfg).unwrap();

    let budget_iters = 16;
    let stem = mk_stem(2, false, 0.0, &dry, &y_tgt);
    let cfg = AfarsHomotopyConfig {
        tier: Tier::Lite,
        sample_rate_hz: sr,
        oversample_factor: 1,
        is_stereo: false,
        max_iters_per_setting: budget_iters,
        max_eval_frames: n,
        ..AfarsHomotopyConfig::default()
    };
    let (lm_res, _) = solve_single_setting_with_options(
        &board,
        &stem,
        &target_ids,
        &target_kinds,
        &[0.0; 4],
        &[0.0; AFARS_Z_HEAD_DIM],
        None,
        false,
        &cfg,
        &SubspaceLmSolveOptions::default(),
    )
    .unwrap();
    let app_lm = apply_afars_targets_to_model_f64(
        &board,
        &eval_cfg,
        &target_kinds,
        &lm_res.theta_hat_delta,
        &lm_res.z_head_hat_per_strip[0].map(f64::from),
    );
    let y_lm = eval_v5_model_forward(&app_lm.model, &dry, &dry, &app_lm.eval_cfg).unwrap();
    let pl_lm = phase_lock_db(&y_lm.out_l, &y_tgt.out_l, 256);

    // First-order steepest-descent baseline with backtracking line search on the identical
    // iter=0 Ultra-calibrated UATT objective and iteration budget.
    let dry_guide = build_dry_guide_signal(&dry, &dry, true);
    let mut uatt = UattLossEvaluator::new(
        &dry_guide,
        &y_tgt.out_l,
        &y_tgt.out_r,
        UattLossConfig {
            sample_rate_hz: sr,
            warmup: 256,
            is_stereo: false,
            weights: UattLossWeights::homotopy_at(0.75),
            ..UattLossConfig::default()
        },
    )
    .unwrap();
    let mut dual = AdaptiveDualWeights::new(Tier::Ultra, uatt.active_domain_mask());
    let init_w = dual.to_uatt_weights();
    let y0 = eval_v5_model_forward(&board, &dry, &dry, &eval_cfg).unwrap();
    let bd0 = uatt
        .eval_and_adjoint(&y0.out_l, &y0.out_r, &init_w, None, None)
        .unwrap();
    dual.step_outer(&bd0.raw);
    let fixed_w = dual.to_uatt_weights();

    let mut th_gd = vec![0.0_f64; 4];
    let mut best_l = uatt
        .eval_and_adjoint(&y0.out_l, &y0.out_r, &fixed_w, None, None)
        .unwrap()
        .total;
    let mut adj_l = vec![0.0_f64; n];
    let mut adj_r = vec![0.0_f64; n];
    for _ in 0..budget_iters {
        let app = apply_afars_targets_to_model_f64(
            &board,
            &eval_cfg,
            &target_kinds,
            &th_gd,
            &[0.0; AFARS_Z_HEAD_DIM],
        );
        let fwd = eval_v5_model_forward(&app.model, &dry, &dry, &app.eval_cfg).unwrap();
        adj_l.fill(0.0);
        adj_r.fill(0.0);
        let _ = uatt
            .eval_and_adjoint(
                &fwd.out_l,
                &fwd.out_r,
                &fixed_w,
                Some(&mut adj_l),
                Some(&mut adj_r),
            )
            .unwrap();
        let bptt =
            eval_v5_model_chunked_bptt(&app.model, &dry, &dry, &adj_l, &adj_r, &app.eval_cfg)
                .unwrap();
        let (g_th, _) =
            pullback_afars_targets_f64(&board, &app, &bptt.grads, &target_kinds, &th_gd);
        let gnorm = g_th.iter().map(|&v| v * v).sum::<f64>().sqrt().max(1.0e-12);
        let mut alpha = 0.25;
        for _bt in 0..8 {
            let cand: Vec<f64> = th_gd
                .iter()
                .zip(&g_th)
                .map(|(&x, &g)| (x - alpha * (g / gnorm)).clamp(-3.0, 3.0))
                .collect();
            let c_app = apply_afars_targets_to_model_f64(
                &board,
                &eval_cfg,
                &target_kinds,
                &cand,
                &[0.0; AFARS_Z_HEAD_DIM],
            );
            let c_fwd = eval_v5_model_forward(&c_app.model, &dry, &dry, &c_app.eval_cfg).unwrap();
            let c_l = uatt
                .eval_and_adjoint(&c_fwd.out_l, &c_fwd.out_r, &fixed_w, None, None)
                .unwrap()
                .total;
            if c_l < best_l {
                th_gd = cand;
                best_l = c_l;
                break;
            }
            alpha *= 0.35;
        }
    }
    let app_gd = apply_afars_targets_to_model_f64(
        &board,
        &eval_cfg,
        &target_kinds,
        &th_gd,
        &[0.0; AFARS_Z_HEAD_DIM],
    );
    let y_gd = eval_v5_model_forward(&app_gd.model, &dry, &dry, &app_gd.eval_cfg).unwrap();
    let pl_gd = phase_lock_db(&y_gd.out_l, &y_tgt.out_l, 256);

    assert!(
        pl_lm + 6.0 < pl_gd && pl_lm <= -22.0,
        "Subspace-LM must converge deeper than first-order GD: pl_lm={pl_lm:.2} dB vs pl_gd={pl_gd:.2} dB"
    );
}

#[test]
fn test_warm_carry_multiple_shooting_recovers_350ms_echo_beyond_85ms() {
    let sr = 48_000.0;

    // `350 ms` (`16,800`-sample) echo loop off-pivot control (strictly invisible in 85 ms R1).
    let n_echo = 48_000;
    let dry_echo = broadband_multisine(n_echo, sr, 0.2, |i| {
        if i < 12_000 {
            0.045
        } else if i < 18_000 {
            0.030
        } else if i < 22_000 {
            0.125
        } else if i < 36_000 {
            0.0
        } else {
            0.045
        }
    });
    let mut echo_board = SonaV5ModelF64::new(sr);
    echo_board.oversample_factor = 1;
    echo_board.header_flags &= !DNBN_FLAG_STEREO_OUT;
    echo_board.g_di_lr = [0.6, 0.6];
    echo_board.transport_quads[0].delay_samples = [16_800.0; 4]; // 350 ms
    echo_board.transport_quads[0].input_gains = [0.75, 0.0, 0.0, 0.0];
    echo_board.transport_quads[0].wet_tap_l = [0.45, 0.0, 0.0, 0.0];
    echo_board.transport_quads[0].wet_tap_r = [0.45, 0.0, 0.0, 0.0];
    echo_board.transport_quads[0].g_loop = 0.20;
    echo_board.temporal_route.quad_uin_send = 1.0;

    let eval_cfg = SonaV5EvalConfig {
        tier: Tier::Lite,
        sample_rate_hz: sr,
        oversample_factor: 1,
        ..SonaV5EvalConfig::default()
    };
    let echo_kinds = vec![
        AfarsTargetKind::OpTQuad {
            quad: 0,
            param: OpTQuadParam::GLoop,
        },
        AfarsTargetKind::OpTQuad {
            quad: 0,
            param: OpTQuadParam::InputGainOct,
        },
    ];
    let echo_ids: Vec<AfarsTargetId> = echo_kinds
        .iter()
        .map(|&k| AfarsTargetId::encode(k).unwrap())
        .collect();
    let app_echo_tgt = apply_afars_targets_to_model_f64(
        &echo_board,
        &eval_cfg,
        &echo_kinds,
        &[0.45, 0.35],
        &[0.0; AFARS_Z_HEAD_DIM],
    );
    let y_echo_tgt = eval_v5_model_forward(
        &app_echo_tgt.model,
        &dry_echo,
        &dry_echo,
        &app_echo_tgt.eval_cfg,
    )
    .unwrap();
    let y_echo_base = eval_v5_model_forward(&echo_board, &dry_echo, &dry_echo, &eval_cfg).unwrap();
    let echo_pl_base = phase_lock_db(
        &y_echo_base.out_l[22_000..36_000],
        &y_echo_tgt.out_l[22_000..36_000],
        0,
    );

    let echo_stem = mk_stem(1, false, 0.0, &dry_echo, &y_echo_tgt);

    // 4,096-frame (85 ms) R1-only truncation cannot see a 350 ms echo at all.
    let cfg_trunc = AfarsHomotopyConfig {
        tier: Tier::Lite,
        sample_rate_hz: sr,
        oversample_factor: 1,
        is_stereo: false,
        max_iters_per_setting: 8,
        max_eval_frames: 4_096,
        enable_multiple_shooting: false,
        ..AfarsHomotopyConfig::default()
    };
    let (res_trunc, _) = solve_single_setting_with_options(
        &echo_board,
        &echo_stem,
        &echo_ids,
        &echo_kinds,
        &[0.0; 2],
        &[0.0; AFARS_Z_HEAD_DIM],
        None,
        false,
        &cfg_trunc,
        &SubspaceLmSolveOptions::default(),
    )
    .unwrap();
    assert_eq!(
        res_trunc.theta_hat_delta,
        vec![0.0, 0.0],
        "85ms R1 prefix truncation is blind to 350ms echoes"
    );

    // Full 4-regime warm-carry multiple-shooting + macro-horizon polish recovers the 350 ms echo.
    let cfg_shoot = AfarsHomotopyConfig {
        tier: Tier::Lite,
        sample_rate_hz: sr,
        oversample_factor: 1,
        is_stereo: false,
        max_iters_per_setting: 8,
        max_eval_frames: 0,
        enable_multiple_shooting: true,
        enable_macro_polish: true,
        ..AfarsHomotopyConfig::default()
    };
    let (res_echo, _) = solve_single_setting_with_options(
        &echo_board,
        &echo_stem,
        &echo_ids,
        &echo_kinds,
        &[0.0; 2],
        &[0.0; AFARS_Z_HEAD_DIM],
        None,
        false,
        &cfg_shoot,
        &SubspaceLmSolveOptions::default(),
    )
    .unwrap();
    let app_echo_fit = apply_afars_targets_to_model_f64(
        &echo_board,
        &eval_cfg,
        &echo_kinds,
        &res_echo.theta_hat_delta,
        &[0.0; AFARS_Z_HEAD_DIM],
    );
    let y_echo_fit = eval_v5_model_forward(
        &app_echo_fit.model,
        &dry_echo,
        &dry_echo,
        &app_echo_fit.eval_cfg,
    )
    .unwrap();
    let echo_pl_fit = phase_lock_db(
        &y_echo_fit.out_l[22_000..36_000],
        &y_echo_tgt.out_l[22_000..36_000],
        0,
    );
    assert!(
        echo_pl_fit + 12.0 < echo_pl_base && echo_pl_fit <= -18.0,
        "warm-carry multiple-shooting + macro polish failed 350ms echo: base={echo_pl_base:.2}dB fit={echo_pl_fit:.2}dB th={:?}",
        res_echo.theta_hat_delta
    );
}

#[test]
fn test_warm_carry_multiple_shooting_recovers_250ms_optical_release_and_r2_step() {
    let sr = 48_000.0;
    let eval_cfg = SonaV5EvalConfig {
        tier: Tier::Lite,
        sample_rate_hz: sr,
        oversample_factor: 1,
        ..SonaV5EvalConfig::default()
    };
    let cfg_shoot = AfarsHomotopyConfig {
        tier: Tier::Lite,
        sample_rate_hz: sr,
        oversample_factor: 1,
        is_stereo: false,
        max_iters_per_setting: 8,
        max_eval_frames: 0,
        enable_multiple_shooting: true,
        enable_macro_polish: true,
        ..AfarsHomotopyConfig::default()
    };

    // `250 ms` optical release + `R2` hot `-12 -> -1.5 dBFS` compression step.
    let n_dyn = 40_000;
    let dry_dyn = broadband_multisine(n_dyn, sr, 0.5, |i| {
        if i < 10_800 {
            0.015 // R1 quiet (-26 dBFS, strictly below compressor knee threshold)
        } else if i < 16_000 {
            0.035 // R2 -12 dBFS lead-in
        } else if i < 21_000 {
            0.140 // R2 hot -1.5 dBFS burst driving deep gain reduction
        } else if i < 33_000 {
            0.020 // 250 ms optical release recovery tail
        } else {
            0.040
        }
    });
    let mut dyn_board = SonaV5ModelF64::new(sr);
    dyn_board.oversample_factor = 1;
    dyn_board.header_flags &= !DNBN_FLAG_STEREO_OUT;
    set_strip_unity_passthrough(&mut dyn_board.strips[0]);
    dyn_board.strips[0].w_in_mid = [0.9, 0.0, 0.0, 0.0];
    dyn_board.strips[0].w_ro_lr[0][16] = 0.9;
    dyn_board.strips[0].w_ro_lr[1][16] = 0.9;
    dyn_board.strips[0].stages_d[0].tau_atk_inv_hz = [100.0; 4]; // 10 ms attack
    dyn_board.strips[0].stages_d[0].tau_rel_inv_hz = [16.0; 4]; // 62.5 ms baseline release
    dyn_board.strips[0].stages_d[0].beta_rect = [2.0; 4];
    dyn_board.strips[0].stages_d[0].vca_theta_lin = [0.08; 4];
    dyn_board.strips[0].stages_d[0].vca_c_knee = [0.04; 4];
    dyn_board.strips[0].stages_d[0].vca_l_scale = [0.04_f64.log2(); 4];
    dyn_board.strips[0].stages_d[0].vca_slope = [0.45; 4];

    let dyn_kinds = vec![
        AfarsTargetKind::StripD {
            strip: 0,
            cell: 0,
            lane: 0,
            param: StripDParam::Log2TauRel,
        },
        AfarsTargetKind::StripD {
            strip: 0,
            cell: 0,
            lane: 0,
            param: StripDParam::VcaSlope,
        },
    ];
    let dyn_ids: Vec<AfarsTargetId> = dyn_kinds
        .iter()
        .map(|&k| AfarsTargetId::encode(k).unwrap())
        .collect();
    // Off-pivot: slower 250 ms release (`+2.0` octaves) + deeper compression slope (`+0.95`).
    let app_dyn_tgt = apply_afars_targets_to_model_f64(
        &dyn_board,
        &eval_cfg,
        &dyn_kinds,
        &[2.0, 0.95],
        &[0.0; AFARS_Z_HEAD_DIM],
    );
    let y_dyn_tgt = eval_v5_model_forward(
        &app_dyn_tgt.model,
        &dry_dyn,
        &dry_dyn,
        &app_dyn_tgt.eval_cfg,
    )
    .unwrap();
    let y_dyn_base = eval_v5_model_forward(&dyn_board, &dry_dyn, &dry_dyn, &eval_cfg).unwrap();
    let dyn_pl_base = phase_lock_db(
        &y_dyn_base.out_l[16_000..33_000],
        &y_dyn_tgt.out_l[16_000..33_000],
        0,
    );
    assert!(
        dyn_pl_base > -15.0,
        "test fixture must exhibit substantial R2/release compression contrast: base={dyn_pl_base:.2} dB"
    );

    let dyn_stem = mk_stem(2, false, 0.0, &dry_dyn, &y_dyn_tgt);
    let (res_dyn, _) = solve_single_setting_with_options(
        &dyn_board,
        &dyn_stem,
        &dyn_ids,
        &dyn_kinds,
        &[0.0; 2],
        &[0.0; AFARS_Z_HEAD_DIM],
        None,
        false,
        &cfg_shoot,
        &SubspaceLmSolveOptions::default(),
    )
    .unwrap();
    let app_dyn_fit = apply_afars_targets_to_model_f64(
        &dyn_board,
        &eval_cfg,
        &dyn_kinds,
        &res_dyn.theta_hat_delta,
        &[0.0; AFARS_Z_HEAD_DIM],
    );
    let y_dyn_fit = eval_v5_model_forward(
        &app_dyn_fit.model,
        &dry_dyn,
        &dry_dyn,
        &app_dyn_fit.eval_cfg,
    )
    .unwrap();
    let dyn_pl_fit = phase_lock_db(
        &y_dyn_fit.out_l[16_000..33_000],
        &y_dyn_tgt.out_l[16_000..33_000],
        0,
    );
    assert!(
        dyn_pl_fit + 10.0 < dyn_pl_base && dyn_pl_fit <= -20.0,
        "warm-carry multiple-shooting failed 250ms optical release + R2 hot step: base={dyn_pl_base:.2}dB fit={dyn_pl_fit:.2}dB th={:?}",
        res_dyn.theta_hat_delta
    );
}

#[test]
fn test_1w_vs_4w_subspace_lm_and_multiple_shooting_0ulp_sha256_parity() {
    let sr = 48_000.0;
    let n = 20_480; // > 16,384 triggers 4-regime warm-carry multiple-shooting on every stem!
    let dry = broadband_multisine(n, sr, 0.9, |i| if i < 12_000 { 0.045 } else { 0.095 });

    // Confirm plan + 0-ULP carry latching on this 20,480-frame stem.
    let plan = build_four_regime_shooting_plan(&dry, &dry, n, None).expect("plan");
    assert_eq!(plan.total_frames, MULTIPLE_SHOOTING_TOTAL_FRAMES);

    let mut base = make_strip0_board(sr);
    let descs = vec![
        ControlClampDescriptor {
            ctrl_kind: 0,
            lobatto_degree: 2,
            safe_min_base: -1.0,
            safe_max_base: 1.0,
            scale_norm: 1.0,
            ..ControlClampDescriptor::default()
        }
        .to_wire(),
    ];
    let meta = AfarsControlMeta::from_descriptors(&descs);
    base.controls = descs;

    let eval_cfg = SonaV5EvalConfig {
        tier: Tier::Lite,
        sample_rate_hz: sr,
        oversample_factor: 1,
        ..SonaV5EvalConfig::default()
    };
    let carries =
        latch_multiple_shooting_carries(&base, &eval_cfg, &dry, &dry, &plan.shots).unwrap();
    let mono = eval_v5_model_forward(&base, &dry, &dry, &eval_cfg).unwrap();
    let (s3, _) = eval_v5_model_forward_carrying_state(
        &base,
        &dry[plan.shots[3].start..plan.shots[3].end()],
        &dry[plan.shots[3].start..plan.shots[3].end()],
        &eval_cfg,
        Some(&carries[3]),
    )
    .unwrap();
    assert_eq!(
        s3.out_l,
        mono.out_l[plan.shots[3].start..plan.shots[3].end()]
    );

    let mk_target = |fc_shift: f64, drive_scale: f64| {
        let mut m = base.clone();
        m.strips[0].stages_l[0].log2_fc_hz[0] += fc_shift;
        m.strips[0].stages_s[0].drive[0] *= drive_scale;
        eval_v5_model_forward(&m, &dry, &dry, &eval_cfg).unwrap()
    };
    let y0 = mk_target(0.0, 1.0);
    let y1 = mk_target(-0.6, 1.25);
    let y2 = mk_target(0.5, 0.85);
    let y3 = mk_target(-1.0, 1.5);

    let stems = [
        mk_stem(0, true, 0.0, &dry, &y0),
        mk_stem(1, false, 0.5, &dry, &y1),
        mk_stem(2, false, -0.5, &dry, &y2),
        mk_stem(3, false, 1.0, &dry, &y3),
    ];

    let board = build_simo_circuit_union_board(
        Some(&base),
        &stems,
        &meta,
        CircuitUnionBoardConfig {
            tier: Tier::Lite,
            sample_rate_hz: sr,
            oversample_factor: 1,
            is_stereo: false,
            ..CircuitUnionBoardConfig::default()
        },
    )
    .unwrap();
    let routing = route_controls_from_audio_observables(&board, &stems, &meta, Tier::Lite, false);

    let cfg_1w = AfarsHomotopyConfig {
        tier: Tier::Lite,
        sample_rate_hz: sr,
        oversample_factor: 1,
        is_stereo: false,
        max_iters_per_setting: 4,
        max_eval_frames: 0,
        num_controls_hint: 1,
        enable_multiple_shooting: true,
        enable_macro_polish: false,
        pool_cfg: ParallelRunnerConfig::single_thread(),
        ..AfarsHomotopyConfig::default()
    };
    let cfg_4w = AfarsHomotopyConfig {
        pool_cfg: ParallelRunnerConfig::with_threads(4),
        ..cfg_1w
    };

    let r1 = solve_stems_two_wave_homotopy(&board.board_model, &stems, &meta, &routing, &cfg_1w)
        .unwrap();
    let r4 = solve_stems_two_wave_homotopy(&board.board_model, &stems, &meta, &routing, &cfg_4w)
        .unwrap();

    let hash_ctlc = |res: &dnam_train::solver::afars::TwoWaveHomotopyResult| -> [u8; 32] {
        let mut hasher = Sha256::new();
        for s in &res.settings {
            let cap = s
                .to_ctlc_capsule(meta.num_controls, Tier::Lite, board.board_digest)
                .unwrap();
            cap.validate().unwrap();
            hasher.update(cap.as_ref().as_bytes());
        }
        hasher.finalize().into()
    };
    assert_eq!(r1.settings.len(), 4);
    assert_eq!(r4.settings.len(), 4);
    assert_eq!(
        hash_ctlc(&r1),
        hash_ctlc(&r4),
        "1-worker vs 4-worker Subspace-LM + multiple-shooting CTLC SHA-256 must match 0-ULP"
    );

    // Confirm observable basis orthonormality helper stays re-exported cleanly.
    let basis = ObservableSubspaceBasis::build(
        4,
        1,
        &[],
        &[1.0, 0.0, 0.0, 0.0],
        &[],
        &[0.0, 1.0, 0.0, 0.0],
        &[(-2.0, 2.0); 4],
    );
    assert_eq!(basis.rank(), 2);
    assert!(basis.max_orthogonality_error() < 1.0e-13);
}
