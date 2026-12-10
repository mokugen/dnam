//! Stage-boundary evaluation helpers and mono L/R parameter tying for [`super`].

use crate::error::TrainError;
use crate::perceptual::loss::dual_weights::AdaptiveDualWeights;
use crate::perceptual::loss::{UattDomainRawLoss, UattLossWeights};

use super::super::super::super::model::{SonaModelF64, TierReadoutPrefixF64};
use super::super::super::matryoshka::hinge::count_core_pair_monotone_violations;
use super::super::super::matryoshka::{
    MatryoshkaEvalCtx, eval_joint_matryoshka_and_grad, expand_model_to_tier,
};
use super::super::super::theta::ThetaLayout;
use super::super::windows::{
    HybridCtx, UattCapsuleMetrics, WindowEval, eval_full_capsule_metrics,
    eval_single_tier_with_hinge_and_grad, eval_tier_prefix_metrics, is_pass2_metrics_acceptable,
    refresh_active_tiers_varpro_per_tier, sync_tier_override_from_top_level,
    sync_top_level_from_tier_override,
};
use crate::linalg::coords::ScaledCoordSpace;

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
    symmetrize_mono_top_level_readouts(model);
    for ov in model.tier_overrides.iter_mut().flatten() {
        symmetrize_mono_override(ov);
    }
}

/// Symmetrizes L/R readout pairs only on top-level `model` and `model.tier_overrides[ti]`,
/// leaving lower `tier_overrides[0..ti]` bit-for-bit untouched during isolated upper-tier stages.
pub(in super::super) fn symmetrize_mono_top_and_single_tier(model: &mut SonaModelF64, ti: usize) {
    symmetrize_mono_top_level_readouts(model);
    if let Some(ov) = model.tier_overrides[ti.min(3)].as_deref_mut() {
        symmetrize_mono_override(ov);
    }
}

fn symmetrize_mono_top_level_readouts(model: &mut SonaModelF64) {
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
}

fn symmetrize_mono_override(ov: &mut crate::solver::model::TierReadoutPrefixF64) {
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

pub(super) fn expand_stage_with_guarded_varpro(
    ctx: &HybridCtx<'_>,
    model: &mut SonaModelF64,
    prev_ti: usize,
    stage_ti: usize,
    use_joint: bool,
    expand_weights: [UattLossWeights; 4],
    symmetrize_single: bool,
) -> Result<(), TrainError> {
    if model.tier_overrides[prev_ti.min(3)].is_none() {
        model.tier_overrides[prev_ti.min(3)] = Some(Box::new(TierReadoutPrefixF64::default()));
        sync_tier_override_from_top_level(model, prev_ti);
    }
    expand_model_to_tier(model, prev_ti, stage_ti);
    let pre_exp_model = model.clone();
    let pre_exp_m =
        eval_tier_prefix_metrics(ctx, &pre_exp_model, stage_ti, use_joint, expand_weights)?;
    refresh_active_tiers_varpro_per_tier(ctx, None, expand_weights, model, stage_ti, false)?;
    sync_top_level_from_tier_override(model, stage_ti);
    if symmetrize_single {
        symmetrize_mono_top_and_single_tier(model, stage_ti);
    }
    let post_exp_m = eval_tier_prefix_metrics(ctx, model, stage_ti, use_joint, expand_weights)?;
    if !is_pass2_metrics_acceptable(pre_exp_m, post_exp_m, use_joint, false) {
        *model = pre_exp_model;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn guard_post_stage_varpro_refresh(
    ctx: &HybridCtx<'_>,
    best_stage_model: &mut SonaModelF64,
    stage_ti: usize,
    use_joint: bool,
    freeze_lower: bool,
    is_mono_tied: bool,
    tier_weights: [UattLossWeights; 4],
) -> Result<(), TrainError> {
    let pre_post_model = best_stage_model.clone();
    let pre_post_m =
        eval_tier_prefix_metrics(ctx, &pre_post_model, stage_ti, use_joint, tier_weights)?;
    refresh_active_tiers_varpro_per_tier(
        ctx,
        None,
        tier_weights,
        best_stage_model,
        stage_ti,
        use_joint && !freeze_lower,
    )?;
    sync_top_level_from_tier_override(best_stage_model, stage_ti);
    if is_mono_tied {
        if freeze_lower {
            symmetrize_mono_top_and_single_tier(best_stage_model, stage_ti);
        } else {
            symmetrize_mono_model_in_pass2(best_stage_model);
        }
    }
    let post_post_m =
        eval_tier_prefix_metrics(ctx, best_stage_model, stage_ti, use_joint, tier_weights)?;
    if !is_pass2_metrics_acceptable(pre_post_m, post_post_m, use_joint, false) {
        *best_stage_model = pre_post_model;
    }
    Ok(())
}

pub(super) fn refresh_final_varpro_guarded(
    ctx: &HybridCtx<'_>,
    model: &mut SonaModelF64,
    use_joint: bool,
    linear_only: bool,
    is_mono_tied: bool,
    final_weights: [UattLossWeights; 4],
) -> Result<UattCapsuleMetrics, TrainError> {
    let pre_final_varpro = model.clone();
    let pre_final_m = eval_full_capsule_metrics(ctx, &pre_final_varpro, use_joint, final_weights)?;
    let isolate_final = use_joint && !linear_only && ctx.max_tier > 0;
    refresh_active_tiers_varpro_per_tier(
        ctx,
        None,
        final_weights,
        model,
        ctx.max_tier,
        use_joint && !isolate_final,
    )?;
    if is_mono_tied {
        if isolate_final {
            symmetrize_mono_top_and_single_tier(model, ctx.max_tier);
        } else {
            symmetrize_mono_model_in_pass2(model);
        }
    }
    let post_final_m = eval_full_capsule_metrics(ctx, model, use_joint, final_weights)?;
    if is_pass2_metrics_acceptable(pre_final_m, post_final_m, use_joint, false) {
        Ok(post_final_m)
    } else {
        *model = pre_final_varpro;
        Ok(pre_final_m)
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
    if cand.tier_overrides[from_ti.min(3)].is_none() {
        cand.tier_overrides[from_ti.min(3)] = Some(Box::new(TierReadoutPrefixF64::default()));
        sync_tier_override_from_top_level(&mut cand, from_ti);
    }
    for rem in (from_ti + 1)..=ctx.max_tier {
        expand_model_to_tier(&mut cand, rem - 1, rem);
    }
    let pre_ref = cand.clone();
    let pre_m = eval_full_capsule_metrics(ctx, &pre_ref, use_joint, weights)?;
    for rem in (from_ti + 1)..=ctx.max_tier {
        refresh_active_tiers_varpro_per_tier(ctx, None, weights, &mut cand, rem, false)?;
    }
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
    let cand_viol = if use_joint && stage_ti > 0 {
        count_core_pair_monotone_violations(&cand_m.all_tier_raws, cand_m.active_mask, stage_ti)
    } else {
        0
    };
    let replace = match best_full.as_ref() {
        None => true,
        Some((prev_m, _)) => {
            let prev_ok = is_pass2_metrics_acceptable(stage_entry_m, *prev_m, use_joint, false);
            let prev_viol = if use_joint && stage_ti > 0 {
                count_core_pair_monotone_violations(
                    &prev_m.all_tier_raws,
                    prev_m.active_mask,
                    stage_ti,
                )
            } else {
                0
            };
            (cand_ok && !prev_ok)
                || (cand_ok == prev_ok
                    && (cand_viol < prev_viol
                        || (cand_viol == prev_viol && cand_m.accept_obj < prev_m.accept_obj)))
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
    stage_ti: usize,
    use_joint: bool,
) -> (UattCapsuleMetrics, SonaModelF64) {
    let Some((full_m, full_model)) = best_full else {
        return (end_m, best_stage_model);
    };
    let end_ok = is_pass2_metrics_acceptable(stage_entry_m, end_m, use_joint, false);
    let full_ok = is_pass2_metrics_acceptable(stage_entry_m, full_m, use_joint, false);
    let (end_viol, full_viol) = if use_joint && stage_ti > 0 {
        (
            count_core_pair_monotone_violations(&end_m.all_tier_raws, end_m.active_mask, stage_ti),
            count_core_pair_monotone_violations(
                &full_m.all_tier_raws,
                full_m.active_mask,
                stage_ti,
            ),
        )
    } else {
        (0, 0)
    };
    let full_better =
        full_viol < end_viol || (full_viol == end_viol && full_m.accept_obj < end_m.accept_obj);
    let pick_full = (full_ok && (!end_ok || full_better))
        || (!end_ok && full_m.accept_obj.is_finite() && full_better);
    if pick_full {
        (full_m, full_model)
    } else {
        (end_m, best_stage_model)
    }
}

/// Freezes already-converged lower arenas (`arena < stage_arena`) by clamping `u` back to
/// `u_prev` (`0.0x` step scale) and zeroing lower-arena gradients so `CoreQuad[4..9]` updates
/// cannot perturb `Lite` (`Arena 0`) or lower tiers.
pub(super) fn shield_lower_arena_steps(
    arena_of_param: &[u8],
    stage_arena: u8,
    u_prev: &[f64],
    u: &mut [f64],
) {
    const LOWER_ARENA_STEP_SCALE: f64 = 0.0;
    for ((&arena, &prev), cur) in arena_of_param.iter().zip(u_prev.iter()).zip(u.iter_mut()) {
        if arena < stage_arena {
            *cur = prev + LOWER_ARENA_STEP_SCALE * (*cur - prev);
        }
    }
}

/// Zeroes gradients on frozen lower arenas (`arena < stage_arena`) prior to `adamw.step_u` so
/// AdamW first/second moments remain zero on lower-tier parameters.
pub(in super::super) fn zero_lower_arena_grads(
    arena_of_param: &[u8],
    stage_arena: u8,
    gu: &mut [f64],
) {
    for (&arena, g) in arena_of_param.iter().zip(gu.iter_mut()) {
        if arena < stage_arena {
            *g = 0.0;
        }
    }
}

/// Restores decoded physical parameters on frozen lower arenas (`arena < stage_arena`) to
/// `init_phys` verbatim so `ScaledCoordSpace` roundtrips never introduce 1-ULP drift.
pub(in super::super) fn restore_frozen_lower_arena_phys(
    arena_of_param: &[u8],
    stage_arena: u8,
    init_phys: &[f64],
    phys: &mut [f64],
) {
    for ((&arena, &frozen), dst) in arena_of_param
        .iter()
        .zip(init_phys.iter())
        .zip(phys.iter_mut())
    {
        if arena < stage_arena {
            *dst = frozen;
        }
    }
}

/// Restores frozen lower-arena `FrontSvf` and `CoreQuad` fields directly from `frozen_src`
/// so `tan(pi * fc / sr)` pack/unpack roundtrips never introduce 1-ULP drift.
pub(in super::super) fn restore_frozen_lower_arena_fields(
    frozen_src: &SonaModelF64,
    model: &mut SonaModelF64,
    stage_ti: usize,
) {
    if stage_ti >= 1 {
        model.front_svf[0] = frozen_src.front_svf[0];
        model.core_quads[..4].copy_from_slice(&frozen_src.core_quads[..4]);
    }
    if stage_ti >= 2 {
        model.front_svf[1] = frozen_src.front_svf[1];
        model.core_quads[4..6].copy_from_slice(&frozen_src.core_quads[4..6]);
    }
    if stage_ti >= 3 {
        model.core_quads[6..8].copy_from_slice(&frozen_src.core_quads[6..8]);
    }
}

pub(super) struct AdamwChunkStepArgs<'a> {
    pub ctx: &'a HybridCtx<'a>,
    pub chunks: &'a [WindowEval],
    pub layout: &'a ThetaLayout,
    pub space: &'a ScaledCoordSpace<'a>,
    pub jac: &'a [f64],
    pub work_model: &'a SonaModelF64,
    pub stage_ti: usize,
    pub use_joint_inner: bool,
    pub tier_weights: [UattLossWeights; 4],
    pub prev_chunk_raws: Option<&'a [UattDomainRawLoss]>,
}

pub(super) fn eval_adamw_chunks_step(
    args: &AdamwChunkStepArgs<'_>,
    gu: &mut [f64],
    gu_acc: &mut [f64],
    gu_tmp: &mut [f64],
) -> Result<f64, TrainError> {
    let inv_chunks = 1.0 / (args.chunks.len().max(1) as f64);
    let mut step_loss = 0.0_f64;
    gu_acc.fill(0.0);
    for (ci, win) in args.chunks.iter().enumerate() {
        let pairs_w = win.pairs(args.ctx.pairs);
        let loss_w = win.loss(args.ctx.full_loss);
        let chunk_loss = if args.use_joint_inner && args.stage_ti > 0 {
            let res = eval_joint_matryoshka_and_grad(
                &MatryoshkaEvalCtx {
                    runner: args.ctx.runner,
                    pairs: pairs_w,
                    loss_eval: loss_w,
                    tier_weights: args.tier_weights,
                    layout: args.layout,
                    space_jac: Some((args.space, args.jac)),
                    max_tier: args.stage_ti,
                    use_pcgrad: args.ctx.config.use_pcgrad,
                },
                args.work_model,
                true,
            )?;
            if args.ctx.config.use_pcgrad {
                gu_tmp.copy_from_slice(&res.grad_out);
            } else {
                args.space.pullback_grad(&res.grad_out, args.jac, gu_tmp);
            }
            res.joint_loss
        } else {
            let prev_raw = args.prev_chunk_raws.and_then(|s| s.get(ci));
            let (l_val, gx) = eval_single_tier_with_hinge_and_grad(
                args.ctx,
                win,
                args.work_model,
                args.tier_weights[args.stage_ti],
                Some(args.layout),
                args.stage_ti,
                prev_raw,
            )?;
            args.space.pullback_grad(&gx, args.jac, gu_tmp);
            l_val
        };
        step_loss += chunk_loss;
        for (dst, &g) in gu_acc.iter_mut().zip(gu_tmp.iter()) {
            *dst += g;
        }
    }
    for (dst, &g) in gu.iter_mut().zip(gu_acc.iter()) {
        *dst = g * inv_chunks;
    }
    Ok(step_loss * inv_chunks)
}

#[inline]
#[must_use]
pub(super) fn should_accept_phase2b_stage(
    stage_entry_m: UattCapsuleMetrics,
    stage_end_m: UattCapsuleMetrics,
    use_joint: bool,
) -> bool {
    is_pass2_metrics_acceptable(stage_entry_m, stage_end_m, use_joint, false)
}

/// Runs a guarded up-to-`4`-block `Lite`-only (`max_tier = 0`) `L-SSBroyden` polish immediately after
/// `Stage 0` so `Lite` (`CoreQuad[0..4]`) enters `Stage 1..3` well-converged.
pub(super) fn polish_stage0_lite_with_ssbroyden(
    ctx: &HybridCtx<'_>,
    model: &mut SonaModelF64,
    global_epochs: &mut usize,
    weights: [UattLossWeights; 4],
) -> Result<bool, TrainError> {
    let mut lite_cfg = ctx.config;
    lite_cfg.max_epochs = 8;
    lite_cfg.ssbroyden_block_iters = ctx.config.ssbroyden_block_iters.min(16);
    lite_cfg.use_progressive_matryoshka = false;
    let lite_ctx = HybridCtx {
        config: lite_cfg,
        max_tier: 0,
        fast_mode: false,
        progress: None,
        ..*ctx
    };
    let mut cand = model.clone();
    if cand.tier_overrides[0].is_some() {
        sync_top_level_from_tier_override(&mut cand, 0);
    } else {
        cand.tier_overrides[0] = Some(Box::new(TierReadoutPrefixF64::default()));
        sync_tier_override_from_top_level(&mut cand, 0);
    }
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
        if cand.tier_overrides[0].is_some() {
            sync_top_level_from_tier_override(&mut cand, 0);
        } else {
            cand.tier_overrides[0] = Some(Box::new(TierReadoutPrefixF64::default()));
            sync_tier_override_from_top_level(&mut cand, 0);
        }
        *model = cand;
        Ok(true)
    } else {
        Ok(false)
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn eval_post_refresh_chunk_loss(
    ctx: &HybridCtx<'_>,
    chunks: &[WindowEval],
    layout: &ThetaLayout,
    work_model: &SonaModelF64,
    stage_ti: usize,
    use_joint: bool,
    tier_weights: [UattLossWeights; 4],
    prev_chunk_raws: Option<&[UattDomainRawLoss]>,
) -> Result<f64, TrainError> {
    let inv_chunks = 1.0 / (chunks.len().max(1) as f64);
    let mut post_loss = 0.0_f64;
    for (ci, win) in chunks.iter().enumerate() {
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
            let prev_raw = prev_chunk_raws.and_then(|s| s.get(ci));
            eval_single_tier_with_hinge_and_grad(
                ctx,
                win,
                work_model,
                tier_weights[stage_ti],
                None,
                stage_ti,
                prev_raw,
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
            0,
            true,
        );
        assert_eq!(chosen_m.accept_obj, full_m.accept_obj);
        assert_eq!(chosen_model.direct_s2_u_gain, full_model.direct_s2_u_gain);
    }

    #[test]
    fn test_shield_lower_arena_steps_freezes_lower_arenas_and_zeros_grads() {
        let arena_of_param = [0_u8, 0, 1, 2, 3];
        let u_prev = [1.0, -2.0, 0.5, 0.25, -0.5];
        let mut u = [2.0, -1.0, 1.5, 1.25, 0.5];
        let mut gu = [0.7, -0.3, 0.4, 0.2, -0.1];
        zero_lower_arena_grads(&arena_of_param, 2, &mut gu);
        shield_lower_arena_steps(&arena_of_param, 2, &u_prev, &mut u);
        assert_eq!(gu[0], 0.0);
        assert_eq!(gu[1], 0.0);
        assert_eq!(gu[2], 0.0);
        assert_eq!(gu[3], 0.2);
        assert_eq!(gu[4], -0.1);
        assert_eq!(u[0], u_prev[0]);
        assert_eq!(u[1], u_prev[1]);
        assert_eq!(u[2], u_prev[2]);
        assert_eq!(u[3], 1.25);
        assert_eq!(u[4], 0.5);
    }

    #[test]
    fn test_phase2b_stage3_rejects_regression_against_stage_entry() {
        let entry_m = synthetic_metrics(-2.0, -24.0, 0.5);
        let regressed_end_m = synthetic_metrics(1.5, -16.0, 2.5);
        assert!(!should_accept_phase2b_stage(entry_m, regressed_end_m, true));
        let improved_end_m = synthetic_metrics(-2.4, -26.0, 0.4);
        assert!(should_accept_phase2b_stage(entry_m, improved_end_m, true));
    }

    #[test]
    fn test_phase2b_stages1_to_3_keep_lower_arenas_and_tier_overrides_bit_exact() {
        use crate::perceptual::loss::{SharedUattLossEvaluator, UattLossConfig};
        use crate::runner::TrainRunner;
        use crate::solver::model::StereoTrainingPairs;
        use crate::solver::pass2_opt::Pass2OptConfig;
        use crate::solver::pass2_opt::prescreen::init_universal_multiscale_core_quads;
        use crate::solver::pass2_opt::varpro_sync::refresh_tier_readouts_varpro;
        use crate::solver::pass2_opt::varpro_sync::{VarProSyncCtx, materialize_tier_view};
        use core::f64::consts::TAU;

        let runner = TrainRunner::cpu();
        let n = 1_024_usize;
        let sr = 48_000.0_f64;
        let warmup = 64_usize;
        let in_l: Vec<f64> = (0..n)
            .map(|t| {
                let s = (t as f64) / sr;
                0.35 * (TAU * 220.0 * s).sin() + 0.25 * (TAU * 1_100.0 * s).cos()
            })
            .collect();
        let in_r = in_l.clone();
        let tgt_l: Vec<f64> = in_l.iter().map(|&x| (2.8 * x).tanh()).collect();
        let tgt_r = tgt_l.clone();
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
                single_input: true,
                is_stereo: false,
                ..UattLossConfig::default()
            },
        )
        .expect("full_loss");
        let cfg = Pass2OptConfig {
            adamw_steps: 12,
            max_epochs: 4,
            varpro_refresh_interval: 2,
            use_progressive_matryoshka: true,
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
            fast_mode: false,
            progress: None,
        };
        let mut model = SonaModelF64::new(sr);
        model.active_fir_taps = 32;
        init_universal_multiscale_core_quads(&mut model, sr);
        model.core_quads[0].adaa_drive = [2.4; 4];
        model.core_quads[0].tone_dir = [1.0; 4];
        let vp_ctx = VarProSyncCtx {
            runner: &runner,
            pairs,
            loss_eval: &full_loss,
            weights: UattLossWeights::homotopy_at(1.0),
            warmup,
        };
        let _ = refresh_tier_readouts_varpro(&vp_ctx, &mut model, 0, true).expect("lite varpro");
        let snap = model.clone();
        let ovr0_before = snap.tier_overrides[0]
            .as_deref()
            .expect("lite override")
            .clone();
        let lite_view_before = materialize_tier_view(&snap, 0);

        let mut epochs = 0_usize;
        let _ = super::super::run_phase2b_progressive_adamw_from_stage(
            &ctx,
            &mut model,
            &mut epochs,
            false,
            false,
            1,
        )
        .expect("phase2b stages 1..3");

        let ovr0_after = model.tier_overrides[0]
            .as_deref()
            .expect("lite override after");
        let lite_view_after = materialize_tier_view(&model, 0);
        assert_eq!(model.front_svf[0], snap.front_svf[0]);
        assert_eq!(model.core_quads[0..4], snap.core_quads[0..4]);
        assert_eq!(ovr0_after.w_ro, ovr0_before.w_ro);
        assert_eq!(ovr0_after.pre_conv_u_gain, ovr0_before.pre_conv_u_gain);
        assert_eq!(ovr0_after.direct_s2_u_gain, ovr0_before.direct_s2_u_gain);
        assert_eq!(ovr0_after.fir_l, ovr0_before.fir_l);
        assert_eq!(ovr0_after.fir_r, ovr0_before.fir_r);
        assert_eq!(lite_view_after.fir_l[..32], lite_view_before.fir_l[..32]);
        assert_eq!(lite_view_after.w_ro[..16], lite_view_before.w_ro[..16]);
    }

    #[test]
    fn test_polish_stage0_lite_preserves_lite_override_against_divergent_top_level() {
        use crate::perceptual::loss::{SharedUattLossEvaluator, UattLossConfig};
        use crate::runner::TrainRunner;
        use crate::solver::model::StereoTrainingPairs;
        use crate::solver::pass2_opt::Pass2OptConfig;
        use crate::solver::pass2_opt::varpro_sync::{VarProSyncCtx, refresh_tier_readouts_varpro};
        use core::f64::consts::TAU;

        let runner = TrainRunner::cpu();
        let n = 1_024_usize;
        let sr = 48_000.0_f64;
        let warmup = 64_usize;
        let in_l: Vec<f64> = (0..n)
            .map(|t| 0.35 * (TAU * 220.0 * (t as f64) / sr).sin())
            .collect();
        let in_r = in_l.clone();
        let tgt_l: Vec<f64> = in_l.iter().map(|&x| (2.8 * x).tanh() * 0.5).collect();
        let tgt_r = tgt_l.clone();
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
                single_input: true,
                is_stereo: false,
                ..UattLossConfig::default()
            },
        )
        .expect("full_loss");
        let cfg = Pass2OptConfig {
            max_epochs: 2,
            ssbroyden_block_iters: 4,
            use_progressive_matryoshka: true,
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
            max_tau: 256.0,
            kautz_r_max: 0.999,
            max_tier: 3,
            fast_mode: false,
            progress: None,
        };
        let mut model = SonaModelF64::new(sr);
        model.active_fir_taps = 32;
        model.core_quads[0].adaa_drive = [2.2; 4];
        model.core_quads[0].tone_dir = [1.0; 4];
        let vp_ctx = VarProSyncCtx {
            runner: &runner,
            pairs,
            loss_eval: &full_loss,
            weights: UattLossWeights::homotopy_at(1.0),
            warmup,
        };
        let _ = refresh_tier_readouts_varpro(&vp_ctx, &mut model, 0, false).expect("lite varpro");
        let good_fir0 = model.tier_overrides[0].as_ref().expect("ovr0").fir_l[0];
        // Corrupt top-level readouts (simulating stale Ultra readouts) before calling Stage 0 polish.
        model.fir_l[0] = -4.0;
        model.fir_r[0] = -4.0;
        model.direct_s2_u_gain = [-3.0, -3.0];

        let mut epochs = 0_usize;
        let _ = polish_stage0_lite_with_ssbroyden(
            &ctx,
            &mut model,
            &mut epochs,
            [UattLossWeights::homotopy_at(1.0); 4],
        )
        .expect("polish");
        let after_fir0 = model.tier_overrides[0].as_ref().expect("ovr0 after").fir_l[0];
        assert!(
            (after_fir0 - (-4.0)).abs() > 1.0 && after_fir0.signum() == good_fir0.signum(),
            "Stage 0 polish must evaluate/preserve Lite tier_overrides[0] instead of clobbering with top-level (-4.0): good={good_fir0} after={after_fir0}"
        );
    }
}
