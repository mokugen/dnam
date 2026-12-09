//! Pass-1 linear baseline Pass-3 warm-start check and Pass-1 modal candidate regression guard
//! for [`super::run_phase2a`] (`ref[train.pipeline.backbone-trajectory-opt]`, `REQ-1.9`).

use crate::error::TrainError;
use crate::perceptual::loss::UattLossWeights;
use crate::perceptual::loss::dual_weights::MAX_ULTRA_UATT_SCORE_REGRESSION_DB;

use super::super::windows::{
    HybridCtx, UattCapsuleMetrics, eval_full_capsule_metrics, is_pass2_metrics_acceptable,
};
use super::linear_gate::{PureLinearUattCheck, eval_model_pure_linear_uatt};
use crate::solver::model::SonaModelF64;
use crate::solver::pass2_opt::prescreen::seed_pass1_inert_defaults;
use crate::solver::pass3_varpro::{Pass3VarProOptions, run_pass3_varpro_readout_with_options};

pub(super) type LinearBaselineTuple = (Box<SonaModelF64>, UattCapsuleMetrics, PureLinearUattCheck);

/// Evaluates `base_model` as a pure-linear baseline and optionally runs a single Pass-3 VarPro
/// readout refresh when `PhaseLock_dB > -55` or perceptual linear indicators fail.
pub(super) fn check_linear_pass1_baseline(
    ctx: &HybridCtx<'_>,
    base_model: &SonaModelF64,
    use_joint: bool,
    weights_final: [UattLossWeights; 4],
) -> Result<LinearBaselineTuple, TrainError> {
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
                skip_spectral_refine: false,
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
    Ok((lin_base, base_m, lin_check))
}

/// Guards Pass-1 modal baselines against unacceptable Phase-2A candidates or sharp `DynEnv`
/// regressions, reverting to `pass1_seeded` when warranted.
#[allow(clippy::too_many_arguments)]
pub(super) fn guard_pass1_modal_candidate(
    ctx: &HybridCtx<'_>,
    base_model: &SonaModelF64,
    pre_lin_check: Option<LinearBaselineTuple>,
    mut best_cand: Box<SonaModelF64>,
    best_seed: usize,
    use_joint: bool,
    weights_final: [UattLossWeights; 4],
) -> Result<Box<SonaModelF64>, TrainError> {
    if best_seed >= usize::MAX - 1 {
        return Ok(best_cand);
    }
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
    Ok(best_cand)
}

#[cfg(test)]
mod tests {
    use core::f64::consts::TAU;

    use super::*;
    use crate::perceptual::loss::{SharedUattLossEvaluator, UattLossConfig};
    use crate::runner::TrainRunner;
    use crate::solver::model::StereoTrainingPairs;
    use crate::solver::pass2_opt::Pass2OptConfig;

    #[test]
    fn test_baseline_guard_pass3_refinement_and_modal_fallback() {
        let runner = TrainRunner::cpu();
        let sr = 48_000.0_f64;
        let n = 512_usize;
        let warmup = 32_usize;
        let in_l: Vec<f64> = (0..n)
            .map(|t| {
                let s = (t as f64) / sr;
                0.3 * (TAU * 180.0 * s).sin()
                    + 0.22 * (TAU * 620.0 * s + 0.4).sin()
                    + 0.16 * (TAU * 2_400.0 * s + 1.1).sin()
            })
            .collect();
        let mut tgt_l = vec![0.0_f64; n];
        for t in 0..n {
            tgt_l[t] = 0.72 * in_l[t] + if t >= 2 { 0.18 * in_l[t - 2] } else { 0.0 };
        }
        let pairs = StereoTrainingPairs {
            in_l: &in_l,
            in_r: &in_l,
            target_l: &tgt_l,
            target_r: &tgt_l,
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
            sample_rate_hz: sr,
            warmup_frames: warmup,
            active_quads: 4,
            ..Pass2OptConfig::default()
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
            max_tau: 256.0,
            kautz_r_max: 0.999,
            max_tier: 0,
            fast_mode: false,
            progress: None,
        };
        let weights_final = [UattLossWeights::homotopy_at(1.0); 4];

        let mut base = SonaModelF64::new(sr);
        base.active_fir_taps = 4;
        base.fir_l[0] = 0.20;
        base.fir_r[0] = 0.20;
        base.pre_conv_u_gain = [0.2, 0.2];
        base.direct_s2_u_gain = [0.0, 0.0];

        let (lin_base, base_m, lin_chk) =
            check_linear_pass1_baseline(&ctx, &base, false, weights_final).unwrap();
        assert!(base_m.top_tier_phase_lock_db < -40.0);
        assert!(lin_chk.is_pure_linear());

        let mut bad_cand = Box::new(SonaModelF64::new(sr));
        bad_cand.core_quads[0].in_mid_weight = [1.0; 4];
        bad_cand.core_quads[0].tone_dir = [1.0; 4];
        bad_cand.core_quads[0].adaa_drive = [4.0; 4];
        bad_cand.w_ro[0][6] = 1.5;
        bad_cand.w_ro[0][7] = -1.2;

        let kept_some = guard_pass1_modal_candidate(
            &ctx,
            &base,
            Some((lin_base.clone(), base_m, lin_chk)),
            bad_cand.clone(),
            0,
            false,
            weights_final,
        )
        .unwrap();
        assert_eq!(kept_some.fir_l[0], lin_base.fir_l[0]);

        let mut exact_base = SonaModelF64::new(sr);
        exact_base.active_fir_taps = 4;
        exact_base.fir_l[0] = 0.72;
        exact_base.fir_r[0] = 0.72;
        exact_base.fir_l[2] = 0.18;
        exact_base.fir_r[2] = 0.18;
        exact_base.pre_conv_u_gain = [1.0, 1.0];
        exact_base.direct_s2_u_gain = [0.0, 0.0];
        let kept_none = guard_pass1_modal_candidate(
            &ctx,
            &exact_base,
            None,
            bad_cand.clone(),
            0,
            false,
            weights_final,
        )
        .unwrap();
        assert_eq!(kept_none.fir_l[0], exact_base.fir_l[0]);

        let kept_unmodified = guard_pass1_modal_candidate(
            &ctx,
            &exact_base,
            None,
            bad_cand,
            usize::MAX,
            false,
            weights_final,
        )
        .unwrap();
        assert!((kept_unmodified.w_ro[0][6] - 1.5).abs() <= 1.0e-12);
    }
}
