//! Phase-2A prescreening, short candidate exploration, and pure-linear fast-path detection
//! (`ref[train.pipeline.backbone-trajectory-opt]`, `REQ-1.9`).

mod baseline_guard;
mod explore;
mod linear_gate;
mod ortho_seed;

use crate::error::TrainError;
use crate::perceptual::loss::UattLossWeights;

use super::super::super::model::SonaModelF64;
use super::super::prescreen::{
    PrescreenCandidate, build_clean_broadband_polyadaa_candidate,
    prescreen_top_k_diverse_with_options,
};
use super::windows::{HybridCtx, eval_full_capsule_metrics, is_pure_linear_pass1_model};
use baseline_guard::{check_linear_pass1_baseline, guard_pass1_modal_candidate};
use explore::explore_phase2a_candidates;
use linear_gate::{eval_model_pure_linear_uatt, should_keep_linear_base_over_cand};

pub(super) fn run_phase2a(
    ctx: &HybridCtx<'_>,
    base_model: &SonaModelF64,
) -> Result<(SonaModelF64, usize, bool), TrainError> {
    let use_joint = ctx.config.use_progressive_matryoshka && ctx.max_tier > 0;
    let weights_final = [UattLossWeights::homotopy_at(1.0); 4];
    let allow_linear_only = !ctx.has_contrastive();
    let pure_linear_pass1 = allow_linear_only && is_pure_linear_pass1_model(base_model);
    let pre_lin_check = if pure_linear_pass1 {
        Some(check_linear_pass1_baseline(
            ctx,
            base_model,
            use_joint,
            weights_final,
        )?)
    } else {
        None
    };
    let lin_perceptual_ok = pre_lin_check
        .as_ref()
        .is_some_and(|(_, _, lc)| lc.is_pure_linear());
    if lin_perceptual_ok
        && let Some((lin_base, base_m, lin_check)) = pre_lin_check.as_ref()
        && base_m.active_mask[0]
        && lin_check.is_coherent
        && base_m.top_tier_phase_lock_db.is_finite()
        && base_m.top_tier_phase_lock_db <= -60.0
        && base_m.top_tier_uatt_score_db.is_finite()
        && base_m.top_tier_uatt_score_db <= 0.0
    {
        return Ok((lin_base.as_ref().clone(), 0, true));
    }

    let skip_random_seeds_near_linear = lin_perceptual_ok
        && pre_lin_check.as_ref().is_some_and(|(_, bm, lc)| {
            bm.active_mask[0]
                && lc.is_coherent
                && bm.top_tier_phase_lock_db.is_finite()
                && bm.top_tier_phase_lock_db <= -40.0
        });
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
    let mut cands = if skip_random_seeds_near_linear {
        vec![PrescreenCandidate {
            model: build_clean_broadband_polyadaa_candidate(base_model, ctx.config.sample_rate_hz),
            seed_index: usize::MAX,
            loss: f64::INFINITY,
        }]
    } else {
        let mut seeded = prescreen_top_k_diverse_with_options(
            ctx.runner,
            base_model,
            ctx.pairs,
            ctx.config,
            top_k,
            ctx.noise_pair,
            ctx.repeatability,
        )?;
        if seeded.is_empty() {
            return Ok((base_model.clone(), 0, false));
        }
        let has_pass1_modal_for_clean =
            base_model.active_fir_taps > 0 || base_model.active_kautz_pairs > 0;
        if has_pass1_modal_for_clean {
            let ortho_src = seeded
                .first()
                .filter(|c| {
                    c.model.op_n_pre_beta_q > base_model.op_n_pre_beta_q + 1.0e-6
                        || c.model.op_n_pre_kappa_h > base_model.op_n_pre_kappa_h + 1.0e-6
                        || c.model.op_n_pre_zoh_hold_depth
                            > base_model.op_n_pre_zoh_hold_depth + 1.0e-6
                })
                .map_or(base_model, |c| &c.model);
            let ins_idx = usize::from(!seeded.is_empty());
            seeded.insert(
                ins_idx,
                PrescreenCandidate {
                    model: build_clean_broadband_polyadaa_candidate(
                        ortho_src,
                        ctx.config.sample_rate_hz,
                    ),
                    seed_index: usize::MAX,
                    loss: f64::INFINITY,
                },
            );
        }
        seeded
    };
    let has_pass1_modal_for_clean =
        base_model.active_fir_taps > 0 || base_model.active_kautz_pairs > 0;

    let skip_explore_in_fast =
        ctx.fast_mode && !ctx.has_contrastive() && !(pre_lin_check.is_some() && !lin_perceptual_ok);
    let (mut best_cand, best_seed) = if !skip_random_seeds_near_linear
        && ((skip_explore_in_fast && !has_pass1_modal_for_clean) || cands.len() == 1)
    {
        let win = cands.remove(0);
        (Box::new(win.model), win.seed_index)
    } else {
        explore_phase2a_candidates(
            ctx,
            &mut cands,
            top_k,
            use_joint,
            weights_final,
            skip_random_seeds_near_linear,
            skip_explore_in_fast,
            pre_lin_check
                .as_ref()
                .map(|(_, bm, _)| bm.top_tier_phase_lock_db),
        )?
    };

    if allow_linear_only
        && lin_perceptual_ok
        && let Some((lin_base, base_m, lin_check)) = pre_lin_check.as_ref()
    {
        let cand_m = eval_full_capsule_metrics(ctx, &best_cand, use_joint, weights_final)?;
        let cand_lin = eval_model_pure_linear_uatt(ctx, &best_cand)?;
        if should_keep_linear_base_over_cand(base_m, &cand_m, *lin_check, cand_lin) {
            return Ok((lin_base.as_ref().clone(), 0, true));
        }
    }

    let has_pass1_modal =
        allow_linear_only && (base_model.active_fir_taps > 0 || base_model.active_kautz_pairs > 0);
    if has_pass1_modal {
        best_cand = guard_pass1_modal_candidate(
            ctx,
            base_model,
            pre_lin_check,
            best_cand,
            best_seed,
            use_joint,
            weights_final,
        )?;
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

    #[test]
    fn test_phase2a_near_linear_skip_fast_explore_and_joint_tier_refresh() {
        let runner = TrainRunner::cpu();
        let sr = 48_000.0_f64;
        let warmup = 64_usize;
        let n_short = 1_024_usize;
        let mut in_short: Vec<f64> = (0..n_short)
            .map(|t| {
                let s = (t as f64) / sr;
                0.28 * (TAU * 180.0 * s).sin()
                    + 0.22 * (TAU * 620.0 * s + 0.4).sin()
                    + 0.16 * (TAU * 2_400.0 * s + 1.1).sin()
            })
            .collect();
        for k in 0..16 {
            let w = 0.5 * (1.0 + (core::f64::consts::PI * ((k + 1) as f64) / 16.0).cos());
            in_short[n_short - 16 + k] *= w;
        }

        // 1. Near-linear (`-60 < PhaseLock <= -40`, `lin_perceptual_ok = true`): hits
        //    `skip_random_seeds_near_linear`, `run_clean_polyadaa_ortho_seed`, and
        //    `should_keep_linear_base_over_cand` returning `true`.
        let mut tgt_near_lin = vec![0.0_f64; n_short];
        for t in 0..n_short {
            let unmodeled = if t >= 8 {
                0.0025 * in_short[t - 8]
            } else {
                0.0
            };
            tgt_near_lin[t] = 0.72 * in_short[t] + unmodeled;
        }
        let pairs_near = StereoTrainingPairs {
            in_l: &in_short,
            in_r: &in_short,
            target_l: &tgt_near_lin,
            target_r: &tgt_near_lin,
        };
        let loss_near = SharedUattLossEvaluator::from_stereo_pairs_and_repeatability(
            pairs_near,
            None,
            None,
            UattLossConfig {
                sample_rate_hz: sr,
                warmup,
                ..UattLossConfig::default()
            },
        )
        .unwrap();
        let cfg_near = Pass2OptConfig {
            num_prescreen_seeds: 2,
            top_k_seeds: 1,
            sample_rate_hz: sr,
            warmup_frames: warmup,
            active_quads: 4,
            ..Pass2OptConfig::default()
        };
        let hctx_near = HybridCtx {
            runner: &runner,
            pairs: pairs_near,
            noise_pair: None,
            repeatability: None,
            contrastive: None,
            full_loss: &loss_near,
            config: cfg_near,
            warmup,
            max_tau: 256.0,
            kautz_r_max: 0.999,
            max_tier: 0,
            fast_mode: true,
            progress: None,
        };
        let mut base_near = SonaModelF64::new(sr);
        base_near.active_fir_taps = 4;
        base_near.fir_l[0] = 0.72;
        base_near.fir_r[0] = 0.72;
        base_near.pre_conv_u_gain = [1.0, 1.0];
        base_near.direct_s2_u_gain = [0.0, 0.0];
        let (picked_near, seed_near, lin_near) = run_phase2a(&hctx_near, &base_near).unwrap();
        let near_chk = eval_model_pure_linear_uatt(&hctx_near, &picked_near).unwrap();
        let base_chk = eval_model_pure_linear_uatt(&hctx_near, &base_near).unwrap();
        assert!(
            lin_near,
            "lin_near=false seed={seed_near} base_chk={base_chk:?} near_chk={near_chk:?}"
        );

        // 2. No Pass-1 modal (`active_fir_taps == 0`), `fast_mode = true`: hits `skip_explore_in_fast`.
        let tgt_nl: Vec<f64> = in_short
            .iter()
            .map(|&x| {
                let d = 1.15 * x;
                d - 0.14 * d * d * d
            })
            .collect();
        let pairs_nl = StereoTrainingPairs {
            in_l: &in_short,
            in_r: &in_short,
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
        let cfg_fast_skip = Pass2OptConfig {
            num_prescreen_seeds: 2,
            top_k_seeds: 2,
            sample_rate_hz: sr,
            warmup_frames: warmup,
            active_quads: 4,
            ..Pass2OptConfig::default()
        };
        let hctx_fast_skip = HybridCtx {
            runner: &runner,
            pairs: pairs_nl,
            noise_pair: None,
            repeatability: None,
            contrastive: None,
            full_loss: &loss_nl,
            config: cfg_fast_skip,
            warmup,
            max_tau: 256.0,
            kautz_r_max: 0.999,
            max_tier: 0,
            fast_mode: true,
            progress: None,
        };
        let empty_base = SonaModelF64::new(sr);
        let (_picked_fast, _, lin_fast) = run_phase2a(&hctx_fast_skip, &empty_base).unwrap();
        assert!(!lin_fast);

        // 3. `use_joint = true`, `max_tier = 1`, `fast_mode = false`, no Pass-1 modal:
        //    hits `explore_candidate_short` + `refresh_active_tiers_varpro` branch.
        let cfg_joint = Pass2OptConfig {
            use_progressive_matryoshka: true,
            active_quads: 6,
            ..cfg_fast_skip
        };
        let hctx_joint = HybridCtx {
            config: cfg_joint,
            max_tier: 1,
            fast_mode: false,
            ..hctx_fast_skip
        };
        let (_picked_joint, _, lin_joint) = run_phase2a(&hctx_joint, &empty_base).unwrap();
        assert!(!lin_joint);

        // 4. `aligned_len() >= 8_192` with `fast_mode = true` and `active_fir_taps > 0`:
        //    hits `build_dry_stratified_windows` in `Phase 2A`.
        let n_long = 8_192_usize;
        let in_long: Vec<f64> = (0..n_long)
            .map(|t| {
                let s = (t as f64) / sr;
                0.28 * (TAU * 180.0 * s).sin() + 0.16 * (TAU * 900.0 * s + 0.3).sin()
            })
            .collect();
        let tgt_long: Vec<f64> = in_long.iter().map(|&x| (1.25 * x).tanh()).collect();
        let pairs_long = StereoTrainingPairs {
            in_l: &in_long,
            in_r: &in_long,
            target_l: &tgt_long,
            target_r: &tgt_long,
        };
        let loss_long = SharedUattLossEvaluator::from_stereo_pairs_and_repeatability(
            pairs_long,
            None,
            None,
            UattLossConfig {
                sample_rate_hz: sr,
                warmup,
                ..UattLossConfig::default()
            },
        )
        .unwrap();
        let cfg_long = Pass2OptConfig {
            num_prescreen_seeds: 2,
            top_k_seeds: 1,
            sample_rate_hz: sr,
            warmup_frames: warmup,
            active_quads: 4,
            use_progressive_matryoshka: false,
            ..Pass2OptConfig::default()
        };
        let hctx_long = HybridCtx {
            runner: &runner,
            pairs: pairs_long,
            noise_pair: None,
            repeatability: None,
            contrastive: None,
            full_loss: &loss_long,
            config: cfg_long,
            warmup,
            max_tau: 256.0,
            kautz_r_max: 0.999,
            max_tier: 0,
            fast_mode: true,
            progress: None,
        };
        let mut fir_nl_base = SonaModelF64::new(sr);
        fir_nl_base.active_fir_taps = 2;
        fir_nl_base.fir_l[0] = 1.0;
        fir_nl_base.fir_r[0] = 1.0;
        let (_picked_long, _, lin_long) = run_phase2a(&hctx_long, &fir_nl_base).unwrap();
        assert!(!lin_long);
    }
}
