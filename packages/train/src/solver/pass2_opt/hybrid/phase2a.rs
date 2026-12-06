//! Phase-2A prescreening, short candidate exploration, and pure-linear fast-path detection
//! (`ref[train.pipeline.backbone-trajectory-opt]`, `REQ-1.9`).

mod linear_gate;

use crate::error::TrainError;
use crate::perceptual::loss::UattLossWeights;
use crate::perceptual::loss::dual_weights::MAX_ULTRA_UATT_SCORE_REGRESSION_DB;

use super::super::super::model::{SonaModelF64, StereoTrainingPairs, snap_non_readout_fp16};
use super::super::super::pass3_varpro::{
    Pass3VarProOptions, run_pass3_varpro_readout_with_options,
};
use super::super::prescreen::{
    PrescreenCandidate, build_clean_broadband_polyadaa_candidate,
    prescreen_top_k_diverse_with_options, seed_pass1_inert_defaults,
};
use super::super::varpro_sync::{VarProSyncCtx, optimize_varpro_orthogonal_core_readouts};
use super::windows::{
    HybridCtx, build_dry_stratified_windows, build_representative_window,
    compute_two_scale_schedule, eval_full_capsule_metrics, explore_candidate_short,
    is_pass2_metrics_acceptable, is_pure_linear_pass1_model, refresh_active_tiers_varpro,
    sync_tier_overrides_readouts_from_model,
};
use linear_gate::{
    PURE_LINEAR_MAX_DYN_ENV_DB, PURE_LINEAR_MAX_PHASE_LOCK_DB, eval_model_pure_linear_uatt,
};

pub(super) fn run_phase2a(
    ctx: &HybridCtx<'_>,
    base_model: &SonaModelF64,
) -> Result<(SonaModelF64, usize, bool), TrainError> {
    let use_joint = ctx.config.use_progressive_matryoshka && ctx.max_tier > 0;
    let weights_final = [UattLossWeights::homotopy_at(1.0); 4];
    let allow_linear_only = !ctx.has_contrastive();
    let pure_linear_pass1 = allow_linear_only && is_pure_linear_pass1_model(base_model);
    let pre_lin_check = if pure_linear_pass1 {
        let mut lin_base = Box::new(base_model.clone());
        let mut base_m = eval_full_capsule_metrics(ctx, &lin_base, use_joint, weights_final)?;
        let mut lin_check = eval_model_pure_linear_uatt(ctx, &lin_base)?;
        if !base_m.top_tier_phase_lock_db.is_finite()
            || base_m.top_tier_phase_lock_db > -55.0
            || !lin_check.is_pure_linear()
        {
            let mut lin_p3 = lin_base.clone();
            if run_pass3_varpro_readout_with_options(
                ctx.runner,
                &mut lin_p3,
                &ctx.pairs,
                ctx.warmup,
                Pass3VarProOptions {
                    suppress_direct_s2_linear: false,
                    suppress_post_core_lane_mask: u64::MAX,
                    skip_spectral_refine: ctx.fast_mode,
                    ..Pass3VarProOptions::default()
                },
            )
            .is_ok()
                && let Ok(p3_m) = eval_full_capsule_metrics(ctx, &lin_p3, use_joint, weights_final)
                && p3_m.top_tier_phase_lock_db.is_finite()
                && (!base_m.top_tier_phase_lock_db.is_finite()
                    || p3_m.top_tier_phase_lock_db < base_m.top_tier_phase_lock_db - 0.5)
            {
                lin_check = eval_model_pure_linear_uatt(ctx, &lin_p3).unwrap_or(lin_check);
                lin_base = lin_p3;
                base_m = p3_m;
            }
        }
        Some((lin_base, base_m, lin_check))
    } else {
        None
    };
    let lin_perceptual_ok = pre_lin_check
        .as_ref()
        .is_some_and(|(_, _, lc)| lc.is_pure_linear());

    let top_k = if ctx.fast_mode {
        let base_k = ctx.config.top_k_seeds.clamp(1, 2);
        if pre_lin_check.is_some() && !lin_perceptual_ok {
            base_k.max(2)
        } else {
            base_k
        }
    } else {
        ctx.config.top_k_seeds.clamp(1, 8)
    };
    let mut cands = prescreen_top_k_diverse_with_options(
        ctx.runner,
        base_model,
        ctx.pairs,
        ctx.config,
        top_k,
        ctx.noise_pair,
        ctx.repeatability,
    )?;
    if cands.is_empty() {
        return Ok((base_model.clone(), 0, false));
    }
    let has_pass1_modal_for_clean =
        base_model.active_fir_taps > 0 || base_model.active_kautz_pairs > 0;
    if has_pass1_modal_for_clean {
        let ins_idx = usize::from(!cands.is_empty());
        cands.insert(
            ins_idx,
            PrescreenCandidate {
                model: build_clean_broadband_polyadaa_candidate(
                    base_model,
                    ctx.config.sample_rate_hz,
                ),
                seed_index: usize::MAX,
                loss: f64::INFINITY,
            },
        );
    }

    let skip_explore_in_fast =
        ctx.fast_mode && !ctx.has_contrastive() && !(pre_lin_check.is_some() && !lin_perceptual_ok);
    let (mut best_cand, best_seed) = if (skip_explore_in_fast && !has_pass1_modal_for_clean)
        || cands.len() == 1
    {
        let win = cands.remove(0);
        (Box::new(win.model), win.seed_index)
    } else {
        let explore_cap = if skip_explore_in_fast {
            1
        } else if ctx.fast_mode
            || pre_lin_check.as_ref().is_some_and(|(_, bm, _)| {
                bm.top_tier_phase_lock_db.is_finite()
                    && bm.top_tier_phase_lock_db < PURE_LINEAR_MAX_PHASE_LOCK_DB
            })
        {
            2
        } else {
            4
        };
        let explore_n = cands.len().min(top_k.min(explore_cap));
        let sched = compute_two_scale_schedule(
            ctx.config.sample_rate_hz,
            ctx.pairs.aligned_len(),
            ctx.config.fast_threshold_stop,
        );
        let explore_wins = if ctx.pairs.aligned_len() >= 8_192 {
            build_dry_stratified_windows(ctx, sched.n_fast, sched.k_fast_windows)?
        } else {
            vec![build_representative_window(
                ctx,
                ctx.config.chunk_frames.min(2_048),
            )?]
        };
        let init_ti = if use_joint { 0 } else { ctx.max_tier };
        if cands.len() >= 2 && cands[1].seed_index == usize::MAX {
            cands.swap(0, 1);
        }
        let mut picked = Box::new(cands[0].model.clone());
        let mut picked_seed = cands[0].seed_index;
        let mut best_score = f64::INFINITY;
        for cand in cands.iter_mut().take(explore_n) {
            let sc = if cand.seed_index == usize::MAX {
                let ortho_ti = ctx.max_tier.min(3);
                if ctx.pairs.aligned_len() <= 8_192 {
                    let ortho_ctx = VarProSyncCtx {
                        runner: ctx.runner,
                        pairs: ctx.pairs,
                        loss_eval: ctx.full_loss,
                        weights: weights_final[0],
                        warmup: ctx.warmup,
                    };
                    let _ = optimize_varpro_orthogonal_core_readouts(
                        &ortho_ctx,
                        &mut cand.model,
                        ortho_ti,
                        true,
                    );
                } else {
                    let ortho_win =
                        build_representative_window(ctx, ctx.pairs.aligned_len().min(8_192))?;
                    let ortho_pairs = StereoTrainingPairs {
                        in_l: &ctx.pairs.in_l[ortho_win.start..ortho_win.end],
                        in_r: &ctx.pairs.in_r[ortho_win.start..ortho_win.end],
                        target_l: &ctx.pairs.target_l[ortho_win.start..ortho_win.end],
                        target_r: &ctx.pairs.target_r[ortho_win.start..ortho_win.end],
                    };
                    let ortho_ctx = VarProSyncCtx {
                        runner: ctx.runner,
                        pairs: ortho_pairs,
                        loss_eval: ortho_win.loss_eval.as_ref().unwrap_or(ctx.full_loss),
                        weights: weights_final[0],
                        warmup: ortho_win.warmup,
                    };
                    let _ = optimize_varpro_orthogonal_core_readouts(
                        &ortho_ctx,
                        &mut cand.model,
                        ortho_ti,
                        true,
                    );
                }
                sync_tier_overrides_readouts_from_model(&mut cand.model, ctx.max_tier);
                let _ = refresh_active_tiers_varpro(
                    ctx,
                    None,
                    weights_final[0],
                    &mut cand.model,
                    ctx.max_tier,
                    true,
                );
                let mut scored = Box::new(cand.model.clone());
                snap_non_readout_fp16(&mut scored);
                let full_m = eval_full_capsule_metrics(ctx, &scored, use_joint, weights_final)?;
                if use_joint && full_m.accept_obj.is_finite() {
                    full_m.accept_obj
                } else if full_m.top_tier_uatt_score_db.is_finite() {
                    full_m.top_tier_uatt_score_db
                } else {
                    f64::INFINITY
                }
            } else {
                let steps = if !ctx.has_contrastive() { 8 } else { 4 };
                let mut cand_sc =
                    explore_candidate_short(ctx, &mut cand.model, &explore_wins, init_ti, steps)?;
                if !ctx.has_contrastive() && use_joint && init_ti < ctx.max_tier {
                    let _ = refresh_active_tiers_varpro(
                        ctx,
                        None,
                        weights_final[0],
                        &mut cand.model,
                        ctx.max_tier,
                        true,
                    );
                    let mut scored = Box::new(cand.model.clone());
                    snap_non_readout_fp16(&mut scored);
                    let _ = refresh_active_tiers_varpro(
                        ctx,
                        None,
                        weights_final[0],
                        &mut scored,
                        ctx.max_tier,
                        true,
                    );
                    let full_m = eval_full_capsule_metrics(ctx, &scored, use_joint, weights_final)?;
                    if full_m.accept_obj.is_finite() {
                        cand_sc = full_m.accept_obj;
                    } else if full_m.top_tier_uatt_score_db.is_finite() {
                        cand_sc = full_m.top_tier_uatt_score_db;
                    }
                }
                cand_sc
            };
            if sc.is_finite() && sc < best_score {
                best_score = sc;
                *picked = cand.model.clone();
                picked_seed = cand.seed_index;
            }
        }
        (picked, picked_seed)
    };

    if allow_linear_only
        && lin_perceptual_ok
        && let Some((lin_base, base_m, lin_check)) = pre_lin_check.as_ref()
    {
        let cand_m = eval_full_capsule_metrics(ctx, &best_cand, use_joint, weights_final)?;
        let cand_lin = eval_model_pure_linear_uatt(ctx, &best_cand)?;
        let dyn_safe = cand_lin.dyn_env_db.is_finite()
            && cand_lin.dyn_env_db <= PURE_LINEAR_MAX_DYN_ENV_DB
            && cand_lin.dyn_env_db <= lin_check.dyn_env_db + 0.15;
        if base_m.top_tier_phase_lock_db <= -40.0 && lin_check.is_pure_linear() {
            if !dyn_safe
                || !cand_m.top_tier_phase_lock_db.is_finite()
                || cand_m.top_tier_phase_lock_db > base_m.top_tier_phase_lock_db - 3.0
            {
                return Ok((lin_base.as_ref().clone(), 0, true));
            }
        } else {
            let cand_beats_base_obj = cand_m.accept_obj.is_finite()
                && base_m.accept_obj.is_finite()
                && cand_m.accept_obj < base_m.accept_obj - 0.75;
            if !dyn_safe
                || ((!cand_m.top_tier_uatt_score_db.is_finite()
                    || cand_m.top_tier_uatt_score_db > base_m.top_tier_uatt_score_db - 1.5)
                    && !cand_beats_base_obj)
            {
                return Ok((lin_base.as_ref().clone(), 0, true));
            }
        }
    }

    let has_pass1_modal =
        allow_linear_only && (base_model.active_fir_taps > 0 || base_model.active_kautz_pairs > 0);
    if has_pass1_modal && best_seed != usize::MAX {
        let pass1_seeded = if let Some((lin_base, _, _)) = pre_lin_check {
            lin_base
        } else {
            Box::new(seed_pass1_inert_defaults(
                base_model,
                None,
                best_seed,
                (
                    ctx.config.num_prescreen_seeds,
                    ctx.config.prescreen_seed_offset,
                    ctx.config.sample_rate_hz,
                ),
            ))
        };
        let p1_m = eval_full_capsule_metrics(ctx, &pass1_seeded, use_joint, weights_final)?;
        let cand_m = eval_full_capsule_metrics(ctx, &best_cand, use_joint, weights_final)?;
        let p1_lin = eval_model_pure_linear_uatt(ctx, &pass1_seeded)?;
        let cand_lin = eval_model_pure_linear_uatt(ctx, &best_cand)?;
        let acceptable = is_pass2_metrics_acceptable(p1_m, cand_m, use_joint, false);
        let uatt_safe = cand_m.top_tier_uatt_score_db.is_finite()
            && (!p1_m.top_tier_uatt_score_db.is_finite()
                || cand_m.top_tier_uatt_score_db
                    <= p1_m.top_tier_uatt_score_db + MAX_ULTRA_UATT_SCORE_REGRESSION_DB);
        let cand_improves_dyn = uatt_safe
            && cand_lin.dyn_env_db.is_finite()
            && p1_lin.dyn_env_db.is_finite()
            && cand_lin.dyn_env_db < p1_lin.dyn_env_db - 0.05;
        let dyn_regressed_sharply = cand_lin.dyn_env_db.is_finite()
            && p1_lin.dyn_env_db.is_finite()
            && cand_lin.dyn_env_db > p1_lin.dyn_env_db + 0.35
            && (!p1_m.top_tier_uatt_score_db.is_finite()
                || cand_m.top_tier_uatt_score_db >= p1_m.top_tier_uatt_score_db - 1.5);
        if (!acceptable && !cand_improves_dyn) || dyn_regressed_sharply {
            best_cand = pass1_seeded;
        }
    }
    let linear_only = allow_linear_only
        && is_pure_linear_pass1_model(&best_cand)
        && eval_model_pure_linear_uatt(ctx, &best_cand).is_ok_and(|c| c.is_pure_linear());

    Ok((*best_cand, best_seed, linear_only))
}

#[cfg(test)]
mod tests {
    use core::f64::consts::TAU;

    use crate::perceptual::loss::{SharedUattLossEvaluator, UattLossConfig};
    use crate::runner::TrainRunner;
    use crate::solver::model::{KautzPairF64, StereoTrainingPairs, TransportQuadF64};
    use crate::solver::pass1_probe::synth_kautz_unit_mode;
    use crate::solver::pass2_opt::{Pass2OptConfig, run_pass2_optimize};

    use super::*;

    #[test]
    #[ignore = "heavy Phase-2A + Pass-2 convergence test; run via moon run train:qualify"]
    fn test_phase2a_selects_linear_only_under_negative_joint_log_loss() {
        let runner = TrainRunner::cpu();
        let n = 1_536_usize;
        let sr = 48_000.0_f64;
        let warmup = 64_usize;
        let mut x_l = vec![0.0_f64; n];
        let mut rng = 0x9E37_79B9_7F4A_7C15_u64;
        for (i, dst) in x_l.iter_mut().enumerate() {
            rng = rng
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let white = ((rng >> 33) as f64) / ((1_u64 << 31) as f64) - 1.0;
            let t = (i as f64) / sr;
            *dst = 0.25 * white + 0.20 * (TAU * 180.0 * t).sin();
        }
        let x_r = x_l.clone();

        // Linear modal + feedforward Op-T target matching Pass-1 accuracy (< -30 dB, negative log-loss).
        let r = 0.965_f64;
        let th = TAU * 320.0 / sr;
        let bg = (1.0 - r * r).sqrt();
        let mut onset = vec![0.0_f64; n];
        onset[16..].copy_from_slice(&x_l[..(n - 16)]);
        let (mr, _) = synth_kautz_unit_mode(r, th, &onset);
        let mut base_sig = vec![0.0_f64; n];
        for t in 0..n {
            let f5 = if t >= 5 { 0.22 * x_l[t - 5] } else { 0.0 };
            base_sig[t] = 0.45 * x_l[t] + f5 + 2.0 * bg * 0.28 * mr[t];
        }
        let mut model = SonaModelF64::new(sr);
        model.active_fir_taps = 32;
        model.fir_l[0] = 0.45;
        model.fir_r[0] = 0.45;
        model.fir_l[5] = 0.22;
        model.fir_r[5] = 0.22;
        model.pre_conv_u_gain = [1.0, 1.0];
        model.direct_s2_u_gain = [0.0, 0.0];
        model.active_kautz_pairs = 1;
        model.kautz[0] = KautzPairF64 {
            r_low: r,
            onset_delay_samp: 16,
            c_cross: 0.0,
            theta: th,
            b_gamma: bg,
            c_re_l: 0.28,
            c_im_l: 0.0,
            c_re_r: 0.28,
            c_im_r: 0.0,
        };
        model.transport_quads[0] = TransportQuadF64 {
            delay_samples: [64.0, 96.0, 64.0, 96.0],
            input_gains: [1.0, 1.0, 0.0, 0.0],
            wet_tap_l: [0.24, 0.0, 0.0, 0.0],
            wet_tap_r: [0.0, -0.18, 0.0, 0.0],
            allpass_delays: [0; 4],
            ext_f32: true,
            ..TransportQuadF64::default()
        };
        let (wet_l, wet_r, _) =
            crate::solver::pass2_opt::op_t_quad::eval_op_t_quad_stereo_and_adjoint(
                &base_sig,
                &base_sig,
                &model.transport_quads[0],
                sr,
                None,
            );
        let tgt_l: Vec<f64> = base_sig.iter().zip(&wet_l).map(|(&b, &w)| b + w).collect();
        let tgt_r: Vec<f64> = base_sig.iter().zip(&wet_r).map(|(&b, &w)| b + w).collect();

        let pairs = StereoTrainingPairs {
            in_l: &x_l,
            in_r: &x_r,
            target_l: &tgt_l,
            target_r: &tgt_r,
        };
        let loss_eval = SharedUattLossEvaluator::from_stereo_pairs_and_repeatability(
            pairs,
            None,
            None,
            UattLossConfig {
                sample_rate_hz: sr,
                warmup,
                ..UattLossConfig::default()
            },
        )
        .unwrap();
        let cfg = Pass2OptConfig {
            num_prescreen_seeds: 16,
            top_k_seeds: 2,
            max_epochs: 8,
            sample_rate_hz: sr,
            warmup_frames: warmup,
            active_quads: 10,
            use_progressive_matryoshka: true,
            adamw_steps: 12,
            ssbroyden_block_iters: 4,
            qat_polish_steps: 2,
            ..Pass2OptConfig::default()
        };
        let hctx = HybridCtx {
            runner: &runner,
            pairs,
            noise_pair: None,
            repeatability: None,
            contrastive: None,
            full_loss: &loss_eval,
            config: cfg,
            warmup,
            max_tau: 512.0,
            kautz_r_max: 0.9992,
            max_tier: 3,
            fast_mode: false,
            progress: None,
        };

        let base_m =
            eval_full_capsule_metrics(&hctx, &model, true, [UattLossWeights::homotopy_at(1.0); 4])
                .unwrap();
        assert!(
            base_m.accept_obj < 0.0,
            "expected negative UattScore, got {}",
            base_m.accept_obj
        );
        let (picked, _, linear_only) = run_phase2a(&hctx, &model).unwrap();
        assert!(
            linear_only,
            "run_phase2a must select linear_only under negative UattScore (base_m={base_m:?})"
        );
        assert!(is_pure_linear_pass1_model(&picked));

        let mut opt_model = model.clone();
        let outcome = run_pass2_optimize(&runner, &mut opt_model, &pairs, cfg, None).unwrap();
        assert!(
            outcome.best_phase_lock_db <= base_m.top_tier_phase_lock_db + 0.1
                || outcome.best_phase_lock_db <= -60.0,
            "PhaseLock_dB regressed excessively: before={:.2} after={:.2}",
            base_m.top_tier_phase_lock_db,
            outcome.best_phase_lock_db
        );
        assert!(
            opt_model
                .w_ro
                .iter()
                .all(|row| row.iter().all(|&v| v == 0.0))
        );
        assert!(opt_model.core_quads.iter().all(|q| {
            q.adaa_drive.iter().all(|&v| v.abs() <= 1.0e-12)
                && q.wavefolder_mix.iter().all(|&v| v.abs() <= 1.0e-12)
        }));
    }

    #[test]
    #[ignore = "heavy Phase-2A + Pass-2 convergence test; run via moon run train:qualify"]
    fn test_phase2a_picks_clean_broadband_polyadaa_over_random_seeds_on_cubic() {
        let runner = TrainRunner::cpu();
        let n = 4_096_usize;
        let sr = 48_000.0_f64;
        let warmup = 64_usize;
        let centers = crate::losses::canonical_ltas_33_centers_hz();
        let in_l: Vec<f64> = (0..n)
            .map(|t| {
                let sec = (t as f64) / sr;
                let env = 0.25 + 0.75 * (0.5 - 0.5 * (TAU * 3.0 * sec).cos());
                env * centers
                    .iter()
                    .enumerate()
                    .map(|(b, &fc)| 0.14 * (TAU * fc * sec + 0.37 * (b as f64)).sin())
                    .sum::<f64>()
            })
            .collect();
        let in_r = in_l.clone();
        let tgt_l: Vec<f64> = in_l
            .iter()
            .map(|&x| {
                let d = 1.25 * x;
                d - 0.15 * d * d * d
            })
            .collect();
        let tgt_r = tgt_l.clone();
        let base_model =
            crate::solver::pass1_probe::run_pass1_probe(&in_l, &in_r, &tgt_l, &tgt_r, sr, 128, 32)
                .unwrap()
                .1;
        let pairs = StereoTrainingPairs {
            in_l: &in_l,
            in_r: &in_r,
            target_l: &tgt_l,
            target_r: &tgt_r,
        };
        let full_loss = SharedUattLossEvaluator::from_stereo_pairs_and_repeatability(
            pairs,
            None,
            None,
            UattLossConfig {
                sample_rate_hz: sr,
                warmup,
                ..UattLossConfig::default()
            },
        )
        .unwrap();
        let cfg = Pass2OptConfig {
            num_prescreen_seeds: 16,
            top_k_seeds: 2,
            max_epochs: 1,
            adamw_steps: 1,
            ssbroyden_block_iters: 1,
            diminishing_patience: 1,
            qat_polish_steps: 0,
            ..Pass2OptConfig::browser_webgpu(sr, warmup)
        };
        let ctx = HybridCtx {
            runner: &runner,
            pairs,
            noise_pair: None,
            repeatability: None,
            contrastive: None,
            full_loss: &full_loss,
            config: cfg,
            warmup,
            max_tau: 512.0,
            kautz_r_max: 0.9992,
            max_tier: 3,
            fast_mode: true,
            progress: None,
        };
        let (picked, seed_idx, linear_only) = run_phase2a(&ctx, &base_model).unwrap();
        assert!(!linear_only);
        assert_eq!(seed_idx, usize::MAX, "picked w_ro0={}", picked.w_ro[0][6]);
        let m =
            eval_full_capsule_metrics(&ctx, &picked, true, [UattLossWeights::homotopy_at(1.0); 4])
                .unwrap();
        assert!(
            m.top_tier_phase_lock_db < -36.0,
            "expected ultra PhaseLock_dB < -36 dB, got {m:?}"
        );
    }

    #[test]
    #[ignore = "heavy Phase-2A + Pass-2 convergence test; run via moon run train:qualify"]
    fn test_phase2a_and_pass2_clear_weak_cubic_4x_at_065_gain() {
        let runner = TrainRunner::cpu();
        let n = 4_096_usize;
        let sr = 48_000.0_f64;
        let warmup = 64_usize;
        let centers = crate::losses::canonical_ltas_33_centers_hz();
        let in_l: Vec<f64> = (0..n)
            .map(|t| {
                let sec = (t as f64) / sr;
                let env = 0.25 + 0.75 * (0.5 - 0.5 * (TAU * 3.0 * sec).cos());
                env * centers
                    .iter()
                    .enumerate()
                    .map(|(b, &fc)| 0.09 * (TAU * fc * sec + 0.37 * (b as f64)).sin())
                    .sum::<f64>()
            })
            .collect();
        let in_r = in_l.clone();
        let tgt_l: Vec<f64> = in_l
            .iter()
            .map(|&x| {
                let d = 0.65 * x;
                d - 0.04 * d * d * d
            })
            .collect();
        let tgt_r = tgt_l.clone();
        let base_model =
            crate::solver::pass1_probe::run_pass1_probe(&in_l, &in_r, &tgt_l, &tgt_r, sr, 128, 32)
                .unwrap()
                .1;
        let pairs = StereoTrainingPairs {
            in_l: &in_l,
            in_r: &in_r,
            target_l: &tgt_l,
            target_r: &tgt_r,
        };
        let cfg = Pass2OptConfig {
            num_prescreen_seeds: 16,
            top_k_seeds: 2,
            max_epochs: 2,
            adamw_steps: 4,
            ssbroyden_block_iters: 2,
            diminishing_patience: 1,
            qat_polish_steps: 0,
            ..Pass2OptConfig::browser_webgpu(sr, warmup)
        };
        let full_loss = SharedUattLossEvaluator::from_stereo_pairs_and_repeatability(
            pairs,
            None,
            None,
            UattLossConfig {
                sample_rate_hz: sr,
                warmup,
                ..UattLossConfig::default()
            },
        )
        .unwrap();
        let hctx = HybridCtx {
            runner: &runner,
            pairs,
            noise_pair: None,
            repeatability: None,
            contrastive: None,
            full_loss: &full_loss,
            config: cfg,
            warmup,
            max_tau: 512.0,
            kautz_r_max: 0.9992,
            max_tier: 3,
            fast_mode: true,
            progress: None,
        };
        let (p2a_m, p2a_seed, p2a_lin) = run_phase2a(&hctx, &base_model).unwrap();
        let p2a_eval =
            eval_full_capsule_metrics(&hctx, &p2a_m, true, [UattLossWeights::homotopy_at(1.0); 4])
                .unwrap();
        assert!(
            !p2a_lin,
            "run_phase2a returned linear_only=true! p2a_seed={p2a_seed} p2a_eval={p2a_eval:?}"
        );
        let mut opt_model = base_model.clone();
        let outcome = crate::solver::pass2_opt::run_pass2_optimize(
            &runner,
            &mut opt_model,
            &pairs,
            cfg,
            None,
        )
        .unwrap();
        assert!(
            outcome.best_phase_lock_db < -48.5,
            "expected Ultra PhaseLock_dB < -48.5 dB on weak cubic, got {:.2}",
            outcome.best_phase_lock_db
        );
    }

    #[test]
    fn test_phase2a_linear_only_and_clean_candidate_fast_smoke() {
        let runner = TrainRunner::cpu();
        let n = 512_usize;
        let sr = 48_000.0_f64;
        let warmup = 32_usize;
        let in_l: Vec<f64> = (0..n)
            .map(|t| {
                let sec = (t as f64) / sr;
                0.28 * (TAU * 180.0 * sec).sin()
                    + 0.22 * (TAU * 620.0 * sec + 0.4).sin()
                    + 0.16 * (TAU * 2_400.0 * sec + 1.1).sin()
            })
            .collect();
        let in_r = in_l.clone();
        let mut tgt_lin_l = vec![0.0_f64; n];
        for t in 0..n {
            tgt_lin_l[t] = 0.72 * in_l[t] + if t >= 2 { 0.18 * in_l[t - 2] } else { 0.0 };
        }
        let mut lin_model = SonaModelF64::new(sr);
        lin_model.active_fir_taps = 4;
        lin_model.fir_l[0] = 0.20;
        lin_model.fir_r[0] = 0.20;
        lin_model.pre_conv_u_gain = [0.5, 0.5];
        lin_model.direct_s2_u_gain = [0.0, 0.0];

        let pairs_lin = StereoTrainingPairs {
            in_l: &in_l,
            in_r: &in_r,
            target_l: &tgt_lin_l,
            target_r: &tgt_lin_l,
        };
        let loss_lin = SharedUattLossEvaluator::from_stereo_pairs_and_repeatability(
            pairs_lin,
            None,
            None,
            UattLossConfig {
                sample_rate_hz: sr,
                warmup,
                ..UattLossConfig::default()
            },
        )
        .unwrap();
        let cfg_lin = Pass2OptConfig {
            num_prescreen_seeds: 2,
            top_k_seeds: 1,
            max_epochs: 7,
            sample_rate_hz: sr,
            warmup_frames: warmup,
            active_quads: 4,
            use_progressive_matryoshka: true,
            adamw_steps: 2,
            ssbroyden_block_iters: 2,
            diminishing_patience: 1,
            qat_polish_steps: 0,
            ..Pass2OptConfig::default()
        };
        let hctx_lin = HybridCtx {
            runner: &runner,
            pairs: pairs_lin,
            noise_pair: None,
            repeatability: None,
            contrastive: None,
            full_loss: &loss_lin,
            config: cfg_lin,
            warmup,
            max_tau: 256.0,
            kautz_r_max: 0.999,
            max_tier: 1,
            fast_mode: false,
            progress: None,
        };
        let (picked_lin, _, linear_only) = run_phase2a(&hctx_lin, &lin_model).unwrap();
        assert!(linear_only && is_pure_linear_pass1_model(&picked_lin));

        let mut opt_lin = lin_model.clone();
        let out_lin = run_pass2_optimize(&runner, &mut opt_lin, &pairs_lin, cfg_lin, None).unwrap();
        assert!(out_lin.best_loss.is_finite());

        // Exercise `usize::MAX` clean broadband PolyADAA candidate path under `has_pass1_modal_for_clean`.
        let tgt_nl: Vec<f64> = in_l
            .iter()
            .map(|&x| {
                let d = 1.15 * x;
                d - 0.12 * d * d * d
            })
            .collect();
        let pairs_nl = StereoTrainingPairs {
            in_l: &in_l,
            in_r: &in_r,
            target_l: &tgt_nl,
            target_r: &tgt_nl,
        };
        let loss_nl = SharedUattLossEvaluator::from_stereo_pairs_and_repeatability(
            pairs_nl,
            None,
            None,
            UattLossConfig {
                sample_rate_hz: sr,
                warmup,
                ..UattLossConfig::default()
            },
        )
        .unwrap();
        let cfg_nl = Pass2OptConfig {
            num_prescreen_seeds: 4,
            top_k_seeds: 2,
            max_epochs: 2,
            sample_rate_hz: sr,
            warmup_frames: warmup,
            active_quads: 4,
            use_progressive_matryoshka: true,
            adamw_steps: 2,
            ssbroyden_block_iters: 1,
            diminishing_patience: 1,
            qat_polish_steps: 1,
            ..Pass2OptConfig::browser_webgpu(sr, warmup)
        };
        let hctx_nl = HybridCtx {
            runner: &runner,
            pairs: pairs_nl,
            noise_pair: None,
            repeatability: None,
            contrastive: None,
            full_loss: &loss_nl,
            config: cfg_nl,
            warmup,
            max_tau: 256.0,
            kautz_r_max: 0.999,
            max_tier: 1,
            fast_mode: false,
            progress: None,
        };
        let mut nl_model = SonaModelF64::new(sr);
        nl_model.active_fir_taps = 4;
        nl_model.fir_l[0] = 1.15;
        nl_model.fir_r[0] = 1.15;
        let (_picked_nl, _, is_lin_nl) = run_phase2a(&hctx_nl, &nl_model).unwrap();
        assert!(!is_lin_nl);
        let mut opt_nl = nl_model.clone();
        let out_nl = run_pass2_optimize(&runner, &mut opt_nl, &pairs_nl, cfg_nl, None).unwrap();
        assert!(out_nl.best_loss.is_finite());
    }
}
