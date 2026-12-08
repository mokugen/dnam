//! Phase 2B progressive `4 -> 6 -> 8 -> 10` core-quad growth, chunked `AdamW` optimization with
//! repeatability-budget-normalized dual shares, periodic `uplo='U'` VarPro refresh, and `PCGrad`
//! (`ADR-0029`, `ref[train.pipeline.backbone-trajectory-opt]`).

use dnam_vm::Tier;

use crate::error::TrainError;
use crate::linalg::adamw::{AdamWConfig, AdamWState, cosine_lr_with_warmup};
use crate::linalg::coords::ScaledCoordSpace;
use crate::perceptual::loss::UattLossWeights;
use crate::perceptual::loss::dual_weights::AdaptiveDualWeights;

use super::super::super::model::SonaModelF64;
use super::super::matryoshka::{
    MatryoshkaEvalCtx, eval_joint_matryoshka_and_grad, expand_model_to_tier,
};
use super::super::prescreen::init_universal_multiscale_core_quads;
use super::super::theta::{TIER_QUADS, has_active_op_t};
use super::windows::{
    HybridCtx, UattCapsuleMetrics, allocate_stage_steps, build_dry_stratified_windows,
    compute_two_scale_schedule, eval_full_capsule_metrics, eval_single_tier_with_grad,
    eval_tier_prefix_metrics, is_pass2_metrics_acceptable, phase2_layout_for_tier,
    publish_progress, refresh_active_tiers_varpro_per_tier, refresh_lower_tiers_varpro_full,
    sync_tier_overrides_readouts_from_model, tier_for_index,
};

fn maybe_update_stage_best(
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

const LINEAR_ONLY_EARLY_EXIT_PHASE_LOCK_DB: f64 = -40.0;
const _: () = assert!(LINEAR_ONLY_EARLY_EXIT_PHASE_LOCK_DB <= -40.0);

#[inline]
#[must_use]
fn should_skip_linear_phase2b(linear_only: bool, phase_lock_db: f64, uatt_score_db: f64) -> bool {
    linear_only
        && phase_lock_db.is_finite()
        && phase_lock_db <= LINEAR_ONLY_EARLY_EXIT_PHASE_LOCK_DB
        && uatt_score_db.is_finite()
        && uatt_score_db <= 0.0
}

#[inline]
fn dual_tier_weights(dual_tiers: &[AdaptiveDualWeights; 4]) -> [UattLossWeights; 4] {
    [
        dual_tiers[0].to_uatt_weights(),
        dual_tiers[1].to_uatt_weights(),
        dual_tiers[2].to_uatt_weights(),
        dual_tiers[3].to_uatt_weights(),
    ]
}

pub(super) fn run_phase2b_progressive_adamw(
    ctx: &HybridCtx<'_>,
    model: &mut SonaModelF64,
    global_epochs: &mut usize,
    linear_only: bool,
    keep_clean_quad0: bool,
) -> Result<UattCapsuleMetrics, TrainError> {
    let use_joint = ctx.config.use_progressive_matryoshka && ctx.max_tier > 0;
    let stages: Vec<usize> = if linear_only || !use_joint {
        vec![ctx.max_tier]
    } else {
        (0..=ctx.max_tier).collect()
    };
    let mut total_steps = if ctx.fast_mode {
        ctx.config
            .adamw_steps
            .min(ctx.config.max_epochs.max(2) * 4)
            .max(stages.len() * 3)
    } else {
        ctx.config.adamw_steps.max(stages.len() * 4)
    };
    if linear_only {
        total_steps = total_steps.min(16);
    }
    let stage_plan = allocate_stage_steps(&stages, total_steps);
    let sched = compute_two_scale_schedule(
        ctx.config.sample_rate_hz,
        ctx.pairs.aligned_len(),
        ctx.config.fast_threshold_stop,
    );
    let chunks = build_dry_stratified_windows(ctx, sched.n_fast, sched.k_fast_windows)?;
    let refresh_every = ctx.config.varpro_refresh_interval.max(1);

    let active_mask = ctx.full_loss.active_domain_mask();
    let mut dual_tiers = [
        AdaptiveDualWeights::new(tier_for_index(0), active_mask),
        AdaptiveDualWeights::new(tier_for_index(1), active_mask),
        AdaptiveDualWeights::new(tier_for_index(2), active_mask),
        AdaptiveDualWeights::new(tier_for_index(3), active_mask),
    ];
    let init_weights = dual_tier_weights(&dual_tiers);
    let init_m = eval_full_capsule_metrics(ctx, model, use_joint, init_weights)?;
    if should_skip_linear_phase2b(
        linear_only,
        init_m.top_tier_phase_lock_db,
        init_m.top_tier_uatt_score_db,
    ) {
        return Ok(init_m);
    }
    let initial_snapshot = model.clone();

    let adamw_cfg = AdamWConfig {
        lr_max: if ctx.has_contrastive() {
            3.0e-3
        } else {
            6.0e-3
        },
        lr_min: if ctx.has_contrastive() {
            1.0e-4
        } else {
            5.0e-4
        },
        warmup_steps: (total_steps / 10).min(4),
        beta1: 0.9,
        beta2: 0.999,
        eps: 1.0e-8,
        weight_decay: 0.0,
        grad_clip_norm: 10.0,
    };

    if !linear_only
        && !keep_clean_quad0
        && use_joint
        && model.core_quads[1..]
            .iter()
            .all(|q| q.adaa_drive.iter().all(|&d| d.abs() < 1.0e-9))
    {
        init_universal_multiscale_core_quads(model, ctx.config.sample_rate_hz);
    }

    let single_chunk = chunks.len() == 1;
    let mut global_step = 0_usize;
    let mut prev_stage: Option<usize> = None;
    for (stage_ti, stage_steps) in stage_plan {
        if let Some(pt) = prev_stage {
            expand_model_to_tier(model, pt, stage_ti);
            let expand_weights = dual_tier_weights(&dual_tiers);
            refresh_active_tiers_varpro_per_tier(
                ctx,
                None,
                expand_weights,
                model,
                stage_ti,
                false,
            )?;
        }
        prev_stage = Some(stage_ti);

        let stage_entry_model = model.clone();
        let entry_weights = dual_tier_weights(&dual_tiers);
        let stage_entry_m =
            eval_tier_prefix_metrics(ctx, model, stage_ti, use_joint, entry_weights)?;
        for (ti, dt) in dual_tiers.iter_mut().enumerate().take(stage_ti + 1) {
            if use_joint || ti == stage_ti {
                dt.step_outer(&stage_entry_m.all_tier_raws[ti]);
            }
        }

        let q_t = TIER_QUADS[stage_ti];
        let has_op_t = has_active_op_t(model, q_t);
        let include_extras = has_op_t || model.active_kautz_pairs > 0;
        let include_readouts = keep_clean_quad0;
        let layout = phase2_layout_for_tier(
            model,
            stage_ti,
            linear_only,
            include_extras,
            include_readouts,
            ctx.max_tau,
            ctx.kautz_r_max,
        );
        let (init_phys, bounds) = layout.pack(model);
        let scales = layout.coord_scales(chunks.first().map_or(0, |c| c.len()));
        let (space, mut u) = ScaledCoordSpace::new(
            "run_phase2b_progressive_adamw",
            &init_phys,
            &bounds,
            Some(&scales),
        )?;
        let ro_mask = layout.readout_coupled_mask();
        let dim = layout.dim();
        let mut x = vec![0.0_f64; dim];
        let mut jac = vec![0.0_f64; dim];
        let mut gu = vec![0.0_f64; dim];
        let mut gu_acc = vec![0.0_f64; dim];
        let mut gu_tmp = vec![0.0_f64; dim];
        let mut adamw = AdamWState::new(dim);

        let mut work_model = model.clone();
        let mut best_stage_model = model.clone();
        let mut best_stage_loss = f64::INFINITY;
        let tier_weights = dual_tier_weights(&dual_tiers);
        let n_chunks = chunks.len().max(1);
        let inv_chunks = 1.0 / (n_chunks as f64);

        for local_step in 0..stage_steps {
            space.decode(&u, &mut x, &mut jac);
            layout.unpack(&x, &mut work_model);
            sync_tier_overrides_readouts_from_model(&mut work_model, stage_ti);
            let mut step_loss = 0.0_f64;
            gu_acc.fill(0.0);
            for win in &chunks {
                let pairs_w = win.pairs(ctx.pairs);
                let loss_w = win.loss(ctx.full_loss);
                let chunk_loss = if use_joint && stage_ti > 0 {
                    let res = eval_joint_matryoshka_and_grad(
                        &MatryoshkaEvalCtx {
                            runner: ctx.runner,
                            pairs: pairs_w,
                            loss_eval: loss_w,
                            tier_weights,
                            layout: &layout,
                            space_jac: Some((&space, &jac)),
                            max_tier: stage_ti,
                            use_pcgrad: ctx.config.use_pcgrad,
                        },
                        &work_model,
                        true,
                    )?;
                    if ctx.config.use_pcgrad {
                        gu_tmp.copy_from_slice(&res.grad_out);
                    } else {
                        space.pullback_grad(&res.grad_out, &jac, &mut gu_tmp);
                    }
                    res.joint_loss
                } else {
                    let (l_val, gx) = eval_single_tier_with_grad(
                        ctx,
                        win,
                        &work_model,
                        tier_weights[stage_ti],
                        Some(&layout),
                        stage_ti,
                    )?;
                    space.pullback_grad(&gx, &jac, &mut gu_tmp);
                    l_val
                };
                step_loss += chunk_loss;
                for (dst, &g) in gu_acc.iter_mut().zip(gu_tmp.iter()) {
                    *dst += g;
                }
            }
            step_loss *= inv_chunks;
            for (dst, &g) in gu.iter_mut().zip(gu_acc.iter()) {
                *dst = g * inv_chunks;
            }

            maybe_update_stage_best(
                step_loss,
                &work_model,
                &mut best_stage_loss,
                &mut best_stage_model,
            );

            let local_warm = (((local_step + 1) as f64) / 3.0).min(1.0);
            let lr = cosine_lr_with_warmup(global_step, total_steps, &adamw_cfg) * local_warm;
            adamw.step_u(&mut u, &mut gu, lr, &adamw_cfg, Some(space.scales()));
            *global_epochs += 1;
            global_step += 1;

            if (local_step + 1) % refresh_every == 0 || local_step + 1 == stage_steps {
                space.decode(&u, &mut x, &mut jac);
                layout.unpack(&x, &mut work_model);
                sync_tier_overrides_readouts_from_model(&mut work_model, stage_ti);
                let first_win = chunks.first();
                let first_win_len = first_win.map_or(0, |c| c.len());
                let win_covers_signal = first_win_len * 2 >= ctx.pairs.aligned_len();
                let refresh_win = if single_chunk && win_covers_signal {
                    first_win
                } else {
                    None
                };
                if win_covers_signal || !single_chunk {
                    refresh_active_tiers_varpro_per_tier(
                        ctx,
                        refresh_win,
                        tier_weights,
                        &mut work_model,
                        stage_ti,
                        use_joint,
                    )?;
                    adamw.reset_moments_mask(&ro_mask);
                    if include_readouts {
                        let (re_x, _) = layout.pack(&work_model);
                        space.encode(&re_x, &mut u);
                    }
                }
                let mut post_loss = 0.0_f64;
                for win in &chunks {
                    let pairs_w = win.pairs(ctx.pairs);
                    let loss_w = win.loss(ctx.full_loss);
                    let chunk_post = if use_joint && stage_ti > 0 {
                        eval_joint_matryoshka_and_grad(
                            &MatryoshkaEvalCtx {
                                runner: ctx.runner,
                                pairs: pairs_w,
                                loss_eval: loss_w,
                                tier_weights,
                                layout: &layout,
                                space_jac: None,
                                max_tier: stage_ti,
                                use_pcgrad: false,
                            },
                            &work_model,
                            false,
                        )?
                        .joint_loss
                    } else {
                        eval_single_tier_with_grad(
                            ctx,
                            win,
                            &work_model,
                            tier_weights[stage_ti],
                            None,
                            stage_ti,
                        )?
                        .0
                    };
                    post_loss += chunk_post;
                }
                post_loss *= inv_chunks;
                maybe_update_stage_best(
                    post_loss,
                    &work_model,
                    &mut best_stage_loss,
                    &mut best_stage_model,
                );
            }

            let perm = ((global_step * 500) / total_steps.max(1)).clamp(50, 500) as u16;
            publish_progress(
                ctx.progress,
                perm,
                global_step,
                total_steps,
                best_stage_loss,
                Tier::Ultra,
            );
        }

        let first_win_len = chunks.first().map_or(0, |c| c.len());
        if !single_chunk && first_win_len * 2 < ctx.pairs.aligned_len() {
            refresh_active_tiers_varpro_per_tier(
                ctx,
                None,
                tier_weights,
                &mut best_stage_model,
                stage_ti,
                use_joint,
            )?;
        }
        let stage_end_m =
            eval_tier_prefix_metrics(ctx, &best_stage_model, stage_ti, use_joint, tier_weights)?;
        if stage_end_m.accept_obj.is_finite()
            && (!stage_entry_m.accept_obj.is_finite()
                || stage_end_m.accept_obj <= stage_entry_m.accept_obj)
        {
            *model = best_stage_model;
        } else {
            *model = stage_entry_model;
        }
    }

    let final_weights = dual_tier_weights(&dual_tiers);
    let varpro_weights = UattLossWeights::homotopy_at(1.0);
    refresh_active_tiers_varpro_per_tier(ctx, None, final_weights, model, ctx.max_tier, use_joint)?;
    let final_m = eval_full_capsule_metrics(ctx, model, use_joint, final_weights)?;
    if !is_pass2_metrics_acceptable(init_m, final_m, use_joint, false) {
        *model = initial_snapshot;
        if use_joint {
            refresh_lower_tiers_varpro_full(ctx, varpro_weights, model)?;
            return eval_full_capsule_metrics(ctx, model, use_joint, final_weights);
        }
        Ok(init_m)
    } else {
        Ok(final_m)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_should_skip_linear_phase2b_at_hb15_causal_floor() {
        assert!(should_skip_linear_phase2b(true, -41.61, -1.25));
        assert!(!should_skip_linear_phase2b(false, -41.61, -1.25));
        assert!(!should_skip_linear_phase2b(true, -41.61, 0.05));
        assert!(!should_skip_linear_phase2b(true, -39.5, -0.5));
        assert!(!should_skip_linear_phase2b(true, f64::NAN, -0.5));
    }
}
