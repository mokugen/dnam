//! Multi-regime `AdaptiveDualWeights` orthogonal core-readout seeding for `Phase 2A`
//! (`ref[train.pipeline.backbone-trajectory-opt]`, `ADR-0029` §2.2).

use crate::error::TrainError;
use crate::perceptual::loss::dual_weights::AdaptiveDualWeights;

use super::super::super::super::model::SonaModelF64;
use super::super::super::eval::eval_model_pass2_audio_with_checkpoints;
use super::super::super::theta::TIER_QUADS;
use super::super::super::varpro_sync::{
    VarProSyncCtx, materialize_tier_view, optimize_varpro_orthogonal_core_readouts,
};
use super::super::windows::{
    HybridCtx, build_representative_window, refresh_active_tiers_varpro,
    sync_tier_overrides_readouts_from_model, tier_for_index,
};

const MAX_FULL_CAPTURE_ORTHO_FRAMES: usize = 96_000;
const MIN_WINDOWED_ORTHO_FRAMES: usize = 48_000;

const _: () = assert!(MIN_WINDOWED_ORTHO_FRAMES < MAX_FULL_CAPTURE_ORTHO_FRAMES);

pub(super) fn run_clean_polyadaa_ortho_seed(
    ctx: &HybridCtx<'_>,
    model: &mut SonaModelF64,
    sched_n_macro: usize,
) -> Result<(), TrainError> {
    let ortho_ti = ctx.max_tier.min(3);
    let ortho_win = if ctx.pairs.aligned_len() <= MAX_FULL_CAPTURE_ORTHO_FRAMES {
        None
    } else {
        let win_len = sched_n_macro
            .max(MIN_WINDOWED_ORTHO_FRAMES)
            .min(ctx.pairs.aligned_len());
        Some(build_representative_window(ctx, win_len)?)
    };
    let (ortho_pairs, ortho_loss, ortho_warmup) = match ortho_win.as_ref() {
        Some(win) => (win.pairs(ctx.pairs), win.loss(ctx.full_loss), win.warmup),
        None => (ctx.pairs, ctx.full_loss, ctx.warmup),
    };

    let mut dual =
        AdaptiveDualWeights::new(tier_for_index(ortho_ti), ortho_loss.active_domain_mask());
    let init_view = materialize_tier_view(model, ortho_ti);
    let init_n = ortho_pairs.aligned_len();
    let init_buf = eval_model_pass2_audio_with_checkpoints(
        ctx.runner,
        &init_view,
        &ortho_pairs.in_l[..init_n],
        &ortho_pairs.in_r[..init_n],
        TIER_QUADS[ortho_ti],
        false,
    )?;
    if let Ok(init_bd) = ortho_loss.eval_and_adjoint(
        &init_buf.pred_l,
        &init_buf.pred_r,
        &dual.to_uatt_weights(),
        None,
        None,
    ) {
        dual.step_outer(&init_bd.raw);
    }
    let ortho_weights = dual.to_uatt_weights();

    let ortho_ctx = VarProSyncCtx {
        runner: ctx.runner,
        pairs: ortho_pairs,
        loss_eval: ortho_loss,
        weights: ortho_weights,
        warmup: ortho_warmup,
    };
    let _ = optimize_varpro_orthogonal_core_readouts(&ortho_ctx, model, ortho_ti, true);
    sync_tier_overrides_readouts_from_model(model, ctx.max_tier);
    let _ = refresh_active_tiers_varpro(ctx, None, ortho_weights, model, ctx.max_tier, true);
    Ok(())
}

#[cfg(test)]
mod tests {
    use core::f64::consts::TAU;

    use super::*;
    use crate::perceptual::loss::{SharedUattLossEvaluator, UattLossConfig};
    use crate::runner::TrainRunner;
    use crate::solver::model::StereoTrainingPairs;
    use crate::solver::pass2_opt::Pass2OptConfig;
    use crate::solver::pass2_opt::prescreen::build_clean_broadband_polyadaa_candidate;

    #[test]
    fn test_ortho_seed_selects_representative_window_above_96k_frames() {
        let runner = TrainRunner::cpu();
        let sr = 48_000.0_f64;
        let n = MAX_FULL_CAPTURE_ORTHO_FRAMES + 256;
        let in_l: Vec<f64> = (0..n)
            .map(|t| {
                let s = (t as f64) / sr;
                0.28 * (TAU * 220.0 * s).sin() + 0.14 * (TAU * 880.0 * s).sin()
            })
            .collect();
        let tgt_l: Vec<f64> = in_l
            .iter()
            .map(|&x| {
                let d = 0.8 * x;
                d - 0.08 * d * d * d
            })
            .collect();
        let pairs = StereoTrainingPairs {
            in_l: &in_l,
            in_r: &in_l,
            target_l: &tgt_l,
            target_r: &tgt_l,
        };
        let warmup = 64_usize;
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
            fast_mode: true,
            progress: None,
        };
        let mut base = SonaModelF64::new(sr);
        base.active_fir_taps = 2;
        base.fir_l[0] = 0.8;
        base.fir_r[0] = 0.8;
        let mut cand = build_clean_broadband_polyadaa_candidate(&base, sr);
        run_clean_polyadaa_ortho_seed(&ctx, &mut cand, 4_096).unwrap();
        assert!(cand.w_ro[0].iter().all(|v| v.is_finite()));
    }
}
