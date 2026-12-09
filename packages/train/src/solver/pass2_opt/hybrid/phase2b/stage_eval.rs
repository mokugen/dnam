//! Stage-boundary evaluation helpers and mono L/R parameter tying for [`super`].

use crate::error::TrainError;
use crate::perceptual::loss::UattLossWeights;
use crate::perceptual::loss::dual_weights::AdaptiveDualWeights;

use super::super::super::super::model::SonaModelF64;
use super::super::super::matryoshka::{
    MatryoshkaEvalCtx, eval_joint_matryoshka_and_grad, expand_model_to_tier,
};
use super::super::super::theta::ThetaLayout;
use super::super::windows::{
    HybridCtx, UattCapsuleMetrics, WindowEval, eval_full_capsule_metrics,
    eval_single_tier_with_grad, eval_tier_prefix_metrics, is_pass2_metrics_acceptable,
    refresh_active_tiers_varpro_per_tier, sync_tier_override_from_top_level,
    sync_top_level_from_tier_override,
};

const LINEAR_ONLY_EARLY_EXIT_PHASE_LOCK_DB: f64 = -40.0;
const _: () = assert!(LINEAR_ONLY_EARLY_EXIT_PHASE_LOCK_DB <= -40.0);

#[inline]
pub(super) fn maybe_update_stage_best(
    cand_loss: f64,
    work_model: &SonaModelF64,
    best_stage_loss: &mut f64,
    best_stage_model: &mut SonaModelF64,
) {
    if cand_loss.is_finite() && cand_loss < *best_stage_loss {
        *best_stage_loss = cand_loss;
        *best_stage_model = work_model.clone();
    }
}

#[inline]
#[must_use]
pub(super) fn should_skip_linear_phase2b(
    linear_only: bool,
    phase_lock_db: f64,
    uatt_score_db: f64,
) -> bool {
    linear_only
        && phase_lock_db.is_finite()
        && phase_lock_db <= LINEAR_ONLY_EARLY_EXIT_PHASE_LOCK_DB
        && uatt_score_db.is_finite()
        && uatt_score_db <= 0.0
}

#[inline]
pub(super) fn dual_tier_weights(dual_tiers: &[AdaptiveDualWeights; 4]) -> [UattLossWeights; 4] {
    [
        dual_tiers[0].to_uatt_weights(),
        dual_tiers[1].to_uatt_weights(),
        dual_tiers[2].to_uatt_weights(),
        dual_tiers[3].to_uatt_weights(),
    ]
}

#[inline]
fn sym_pair(p: &mut [f64; 2]) {
    let avg = 0.5 * (p[0] + p[1]);
    p[0] = avg;
    p[1] = avg;
}

/// Symmetrizes all L/R readout pairs on `model` and `model.tier_overrides` so single-input
/// mono-output captures never accumulate destructive `L != R` cancellation across Pass 2.
pub(in super::super) fn symmetrize_mono_model_in_pass2(model: &mut SonaModelF64) {
    sym_pair(&mut model.pre_conv_u_gain);
    sym_pair(&mut model.pre_conv_hp_gain);
    sym_pair(&mut model.direct_s2_u_gain);
    sym_pair(&mut model.direct_s2_hp_gain);
    for row in &mut model.w_ro {
        for p in 0..6 {
            let avg = 0.5 * (row[2 * p] + row[2 * p + 1]);
            row[2 * p] = avg;
            row[2 * p + 1] = avg;
        }
    }
    for (l, r) in model.fir_l.iter_mut().zip(model.fir_r.iter_mut()) {
        let avg = 0.5 * (*l + *r);
        *l = avg;
        *r = avg;
    }
    for kz in &mut model.kautz {
        let re = 0.5 * (kz.c_re_l + kz.c_re_r);
        let im = 0.5 * (kz.c_im_l + kz.c_im_r);
        kz.c_re_l = re;
        kz.c_re_r = re;
        kz.c_im_l = im;
        kz.c_im_r = im;
    }
    for tq in &mut model.transport_quads {
        for lane in 0..4 {
            let avg = 0.5 * (tq.wet_tap_l[lane] + tq.wet_tap_r[lane]);
            tq.wet_tap_l[lane] = avg;
            tq.wet_tap_r[lane] = avg;
        }
    }
    for ov in model.tier_overrides.iter_mut().flatten() {
        sym_pair(&mut ov.pre_conv_u_gain);
        sym_pair(&mut ov.pre_conv_hp_gain);
        sym_pair(&mut ov.direct_s2_u_gain);
        sym_pair(&mut ov.direct_s2_hp_gain);
        for row in &mut ov.w_ro {
            for p in 0..6 {
                let avg = 0.5 * (row[2 * p] + row[2 * p + 1]);
                row[2 * p] = avg;
                row[2 * p + 1] = avg;
            }
        }
        for (l, r) in ov.fir_l.iter_mut().zip(ov.fir_r.iter_mut()) {
            let avg = 0.5 * (*l + *r);
            *l = avg;
            *r = avg;
        }
        for k in 0..ov.kautz_c_re_l.len() {
            let re = 0.5 * (ov.kautz_c_re_l[k] + ov.kautz_c_re_r[k]);
            let im = 0.5 * (ov.kautz_c_im_l[k] + ov.kautz_c_im_r[k]);
            ov.kautz_c_re_l[k] = re;
            ov.kautz_c_re_r[k] = re;
            ov.kautz_c_im_l[k] = im;
            ov.kautz_c_im_r[k] = im;
        }
    }
}

pub(super) fn expand_with_guarded_varpro_full(
    ctx: &HybridCtx<'_>,
    base_stage: &SonaModelF64,
    from_ti: usize,
    use_joint: bool,
    weights: [UattLossWeights; 4],
) -> Result<(UattCapsuleMetrics, SonaModelF64), TrainError> {
    let mut cand = base_stage.clone();
    for rem in (from_ti + 1)..=ctx.max_tier {
        expand_model_to_tier(&mut cand, rem - 1, rem);
    }
    let pre_ref = cand.clone();
    let pre_m = eval_full_capsule_metrics(ctx, &pre_ref, use_joint, weights)?;
    refresh_active_tiers_varpro_per_tier(ctx, None, weights, &mut cand, ctx.max_tier, use_joint)?;
    sync_top_level_from_tier_override(&mut cand, ctx.max_tier);
    if ctx.config.single_input && !ctx.config.is_stereo {
        symmetrize_mono_model_in_pass2(&mut cand);
    }
    let post_m = eval_full_capsule_metrics(ctx, &cand, use_joint, weights)?;
    if is_pass2_metrics_acceptable(pre_m, post_m, use_joint, false) {
        Ok((post_m, cand))
    } else {
        Ok((pre_m, pre_ref))
    }
}

pub(super) fn track_full_stage_best(
    ctx: &HybridCtx<'_>,
    work_model: &SonaModelF64,
    stage_ti: usize,
    use_joint: bool,
    weights: [UattLossWeights; 4],
    stage_entry_m: UattCapsuleMetrics,
    best_full: &mut Option<(UattCapsuleMetrics, SonaModelF64)>,
) -> Result<(), TrainError> {
    let cand_m = eval_tier_prefix_metrics(ctx, work_model, stage_ti, use_joint, weights)?;
    if !cand_m.accept_obj.is_finite() {
        return Ok(());
    }
    let cand_ok = is_pass2_metrics_acceptable(stage_entry_m, cand_m, use_joint, false);
    let replace = match best_full.as_ref() {
        None => true,
        Some((prev_m, _)) => {
            let prev_ok = is_pass2_metrics_acceptable(stage_entry_m, *prev_m, use_joint, false);
            (cand_ok && !prev_ok) || (cand_ok == prev_ok && cand_m.accept_obj < prev_m.accept_obj)
        }
    };
    if replace {
        *best_full = Some((cand_m, work_model.clone()));
    }
    Ok(())
}

pub(super) fn select_preferred_full_stage_model(
    stage_entry_m: UattCapsuleMetrics,
    end_m: UattCapsuleMetrics,
    best_stage_model: SonaModelF64,
    best_full: Option<(UattCapsuleMetrics, SonaModelF64)>,
    use_joint: bool,
) -> (UattCapsuleMetrics, SonaModelF64) {
    let Some((full_m, full_model)) = best_full else {
        return (end_m, best_stage_model);
    };
    let end_ok = is_pass2_metrics_acceptable(stage_entry_m, end_m, use_joint, false);
    let full_ok = is_pass2_metrics_acceptable(stage_entry_m, full_m, use_joint, false);
    let pick_full = (full_ok && (!end_ok || full_m.accept_obj < end_m.accept_obj))
        || (!end_ok && full_m.accept_obj.is_finite() && full_m.accept_obj < end_m.accept_obj);
    if pick_full {
        (full_m, full_model)
    } else {
        (end_m, best_stage_model)
    }
}

/// Scales down AdamW steps on already-converged lower arenas (`arena < stage_arena`)
/// after `adamw.step_u` so upper-stage `CoreQuad[4..9]` updates do not collapse `Lite` (`Arena 0`).
pub(super) fn shield_lower_arena_steps(
    arena_of_param: &[u8],
    stage_arena: u8,
    u_prev: &[f64],
    u: &mut [f64],
) {
    const LOWER_ARENA_STEP_SCALE: f64 = 0.15;
    for ((&arena, &prev), cur) in arena_of_param.iter().zip(u_prev.iter()).zip(u.iter_mut()) {
        if arena < stage_arena {
            *cur = prev + LOWER_ARENA_STEP_SCALE * (*cur - prev);
        }
    }
}

/// Runs a guarded `1-2`-block `Lite`-only (`max_tier = 0`) `L-SSBroyden` polish immediately after
/// `Stage 0` so `Lite` (`CoreQuad[0..4]`) enters `Stage 1..3` well-converged.
pub(super) fn polish_stage0_lite_with_ssbroyden(
    ctx: &HybridCtx<'_>,
    model: &mut SonaModelF64,
    global_epochs: &mut usize,
    weights: [UattLossWeights; 4],
) -> Result<bool, TrainError> {
    let mut lite_cfg = ctx.config;
    lite_cfg.max_epochs = 4;
    lite_cfg.ssbroyden_block_iters = ctx.config.ssbroyden_block_iters.min(10);
    lite_cfg.use_progressive_matryoshka = false;
    let lite_ctx = HybridCtx {
        config: lite_cfg,
        max_tier: 0,
        fast_mode: false,
        progress: None,
        ..*ctx
    };
    let mut cand = model.clone();
    sync_tier_override_from_top_level(&mut cand, 0);
    let pre_m = eval_tier_prefix_metrics(&lite_ctx, &cand, 0, false, weights)?;
    let _ = super::super::phase2c::run_phase2c_ssbroyden(
        &lite_ctx,
        &mut cand,
        global_epochs,
        pre_m,
        false,
        None,
    )?;
    if ctx.config.single_input && !ctx.config.is_stereo {
        symmetrize_mono_model_in_pass2(&mut cand);
    }
    let post_m = eval_tier_prefix_metrics(&lite_ctx, &cand, 0, false, weights)?;
    if is_pass2_metrics_acceptable(pre_m, post_m, false, false)
        && post_m.accept_obj < pre_m.accept_obj
    {
        sync_tier_override_from_top_level(&mut cand, 0);
        *model = cand;
        Ok(true)
    } else {
        Ok(false)
    }
}

pub(super) fn eval_post_refresh_chunk_loss(
    ctx: &HybridCtx<'_>,
    chunks: &[WindowEval],
    layout: &ThetaLayout,
    work_model: &SonaModelF64,
    stage_ti: usize,
    use_joint: bool,
    tier_weights: [UattLossWeights; 4],
) -> Result<f64, TrainError> {
    let inv_chunks = 1.0 / (chunks.len().max(1) as f64);
    let mut post_loss = 0.0_f64;
    for win in chunks {
        let pairs_w = win.pairs(ctx.pairs);
        let loss_w = win.loss(ctx.full_loss);
        let chunk_post = if use_joint && stage_ti > 0 {
            eval_joint_matryoshka_and_grad(
                &MatryoshkaEvalCtx {
                    runner: ctx.runner,
                    pairs: pairs_w,
                    loss_eval: loss_w,
                    tier_weights,
                    layout,
                    space_jac: None,
                    max_tier: stage_ti,
                    use_pcgrad: false,
                },
                work_model,
                false,
            )?
            .joint_loss
        } else {
            eval_single_tier_with_grad(
                ctx,
                win,
                work_model,
                tier_weights[stage_ti],
                None,
                stage_ti,
            )?
            .0
        };
        post_loss += chunk_post;
    }
    Ok(post_loss * inv_chunks)
}

#[cfg(test)]
mod tests {
    use dnam_vm::Tier;

    use crate::perceptual::loss::UattDomainRawLoss;
    use crate::perceptual::loss::dual_weights::N_DUAL_DOMAINS;

    use super::*;

    fn synthetic_metrics(accept_obj: f64, top_pl_db: f64, raw_scale: f64) -> UattCapsuleMetrics {
        let arr = [raw_scale * 1.0e-4; N_DUAL_DOMAINS];
        let raw = UattDomainRawLoss::from_dual_array(&arr);
        UattCapsuleMetrics {
            accept_obj,
            top_tier_loss: accept_obj,
            top_tier_phase_lock_db: top_pl_db,
            top_tier_uatt_score_db: accept_obj,
            top_tier_max_ratio: raw_scale,
            top_tier_raw: raw,
            all_tier_raws: [raw; 4],
            active_mask: [true; N_DUAL_DOMAINS],
            top_tier: Tier::Ultra,
        }
    }

    #[test]
    fn test_select_preferred_full_stage_model_avoids_late_chunk_overfit() {
        let sr = 48_000.0_f64;
        let entry_m = synthetic_metrics(2.50, -18.0, 2.0);
        let full_m = synthetic_metrics(1.276, -24.5, 0.4);
        let overfit_end_m = synthetic_metrics(3.127, -19.0, 3.0);

        let mut full_model = SonaModelF64::new(sr);
        full_model.direct_s2_u_gain = [0.75, 0.75];
        let mut overfit_model = SonaModelF64::new(sr);
        overfit_model.direct_s2_u_gain = [1.45, 1.45];

        let (chosen_m, chosen_model) = select_preferred_full_stage_model(
            entry_m,
            overfit_end_m,
            overfit_model,
            Some((full_m, full_model.clone())),
            true,
        );
        assert_eq!(chosen_m.accept_obj, full_m.accept_obj);
        assert_eq!(chosen_model.direct_s2_u_gain, full_model.direct_s2_u_gain);
    }

    #[test]
    fn test_shield_lower_arena_steps_attenuates_only_lower_arenas() {
        let arena_of_param = [0_u8, 0, 1, 2, 3];
        let u_prev = [1.0, -2.0, 0.5, 0.25, -0.5];
        let mut u = [2.0, -1.0, 1.5, 1.25, 0.5];
        shield_lower_arena_steps(&arena_of_param, 2, &u_prev, &mut u);
        assert!((u[0] - 1.15).abs() < 1.0e-12);
        assert!((u[1] - (-1.85)).abs() < 1.0e-12);
        assert!((u[2] - 0.65).abs() < 1.0e-12);
        assert!((u[3] - 1.25).abs() < 1.0e-12);
        assert!((u[4] - 0.5).abs() < 1.0e-12);
    }
}
