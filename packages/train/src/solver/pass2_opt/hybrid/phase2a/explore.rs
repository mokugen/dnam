//! Short Phase-2A candidate exploration loop over Sobol basins and clean broadband PolyADAA
//! (`ref[train.pipeline.backbone-trajectory-opt]`, `REQ-1.9`).

use crate::error::TrainError;
use crate::perceptual::loss::UattLossWeights;
use crate::solver::model::{SonaModelF64, snap_non_readout_fp16};
use crate::solver::pass2_opt::prescreen::PrescreenCandidate;

use super::super::windows::{
    HybridCtx, build_dry_stratified_windows, build_representative_window,
    compute_two_scale_schedule, eval_full_capsule_metrics, explore_candidate_short,
    refresh_active_tiers_varpro,
};
use super::linear_gate::PURE_LINEAR_MAX_PHASE_LOCK_DB;
use super::ortho_seed::run_clean_polyadaa_ortho_seed;

#[allow(clippy::too_many_arguments)]
pub(super) fn explore_phase2a_candidates(
    ctx: &HybridCtx<'_>,
    cands: &mut [PrescreenCandidate],
    top_k: usize,
    use_joint: bool,
    weights_final: [UattLossWeights; 4],
    skip_random_seeds_near_linear: bool,
    skip_explore_in_fast: bool,
    pre_lin_phase_lock_db: Option<f64>,
) -> Result<(Box<SonaModelF64>, usize), TrainError> {
    let explore_cap = if skip_random_seeds_near_linear || skip_explore_in_fast {
        1
    } else if ctx.fast_mode
        || pre_lin_phase_lock_db
            .is_some_and(|db| db.is_finite() && db < PURE_LINEAR_MAX_PHASE_LOCK_DB)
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
    let mut clean_sense_best: Option<(f64, Box<SonaModelF64>, usize)> = None;
    for cand in cands.iter_mut().take(explore_n) {
        let sc = if cand.seed_index == usize::MAX {
            run_clean_polyadaa_ortho_seed(ctx, &mut cand.model, sched.n_macro)?;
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
        if cand.seed_index == usize::MAX - 1 && sc.is_finite() {
            clean_sense_best = Some((sc, Box::new(cand.model.clone()), cand.seed_index));
        }
        if sc.is_finite() && sc < best_score {
            best_score = sc;
            *picked = cand.model.clone();
            picked_seed = cand.seed_index;
        }
    }
    // Protect pure-SensoryQuad clean_sense against short-window CoreQuad[0] overfitting:
    // require a Sobol seed to reduce the exploration objective by >= 20% to displace it.
    if picked_seed < usize::MAX - 1
        && let Some((cs_sc, cs_model, cs_seed)) = clean_sense_best
        && best_score >= cs_sc * 0.80
    {
        return Ok((cs_model, cs_seed));
    }
    Ok((picked, picked_seed))
}
