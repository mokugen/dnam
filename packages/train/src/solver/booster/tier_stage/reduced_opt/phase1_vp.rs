//! Phase-1 Exact Envelope-Theorem reduced-manifold `VarPro` `L-BFGS` driver combining:
//! - macro-block-frozen (`8`-step) scale-equivariant column-energy ridge weights (`< 1e-7` FD),
//! - Multi-RHS (`K_rep <= 4`) shared-backbone `M_0..M_4` & `L/D/S` co-training on `Tier::Lite`,
//! - `DECIM47_LIVE` / `SHARP3`-aligned stereo `G_di`-subtracted `S_3` Wiener virtual-internal-wave
//!   homotopy across piecewise-constant `beta = 0.25 -> 0.08 -> 0.0` plateaus (`vp_opt.reset_history()`
//!   at transitions, `beta === 0.0` before Phase 2 & `STE` wire-snap),
//! - Poincaré `\mathbb{H}^2` SVF `H_0` preconditioning and 4-band sketched Kaufman `TR-LM` damping
//!   (`ADR-0030`, `ref[train.pipeline.backbone-trajectory-opt]`).

use dnam_vm::Tier;

use crate::error::TrainError;
use crate::solver::model::{SonaV5ModelF64, StereoTrainingPairs};
use crate::solver::varpro::{
    MultiRhsProjectedEval, MultiRhsVarProContext, PreweightedVarProContext, ProjectedVarProEval,
    VarProConfig,
};

use super::super::super::params::{
    EmpiricalFisherLbfgs, TierParamMask, pack_tier_grads, pack_tier_params,
    pack_tier_poincare_h0_scales, safeguarded_quadratic_armijo_step, unpack_tier_params,
};
use super::super::super::wire_snap::enforce_lower_tier_lock;
use super::super::TierCandidateCtx;
use super::super::s3_homotopy::{S3HomotopyContext, S3HomotopyEval, s3_homotopy_beta_for_step};
use super::eval_helpers::{
    build_4band_kaufman_vp_sketch, eval_multi_rhs_vp_grad, eval_multi_rhs_vp_trial, eval_vp_grad,
    eval_vp_trial, refresh_closed_form_readouts,
};

/// Macro-block refresh cadence (`8` steps) for freezing scale-equivariant column-energy ridge
/// weights `s_c = ridge_rel * (||psi_{W,c}(theta_block)||_2^2 + eps_0)` during Phase-1 `VarPro`.
const EQUIV_RIDGE_MACRO_CADENCE: usize = 8;

struct Phase1TrialEval {
    model: SonaV5ModelF64,
    total_loss: f64,
    pivot_proj: ProjectedVarProEval,
    multi_rhs_proj: Option<MultiRhsProjectedEval>,
    s3_eval: Option<S3HomotopyEval>,
}

#[allow(clippy::too_many_arguments)]
fn eval_phase1_trial(
    template: &SonaV5ModelF64,
    ctx: &TierCandidateCtx<'_>,
    vp_ctx: &PreweightedVarProContext,
    multi_rhs: Option<&MultiRhsVarProContext>,
    s3_ctx: Option<&S3HomotopyContext>,
    beta: f64,
    vp_mask: TierParamMask,
    x_vec: &[f64],
) -> Result<Phase1TrialEval, TrainError> {
    let (model, base_loss, pivot_proj, multi_rhs_proj) = if let Some(mr) = multi_rhs {
        let (m, p) = eval_multi_rhs_vp_trial(template, ctx, vp_ctx, mr, vp_mask, x_vec)?;
        let jl = p.joint_loss;
        let pv = p.pivot.clone();
        (m, jl, pv, Some(p))
    } else {
        let (m, p) = eval_vp_trial(template, ctx, vp_ctx, vp_mask, x_vec)?;
        let vl = p.vp_loss;
        (m, vl, p, None)
    };
    let (s3_eval, s3_term) = if let Some(s3) = s3_ctx
        && beta > 0.0
    {
        let ev = s3.project_s3_virtual_wave(&model, ctx.dry_l, ctx.dry_r, &ctx.eval_cfg)?;
        let term = beta * ev.s3_loss;
        (Some(ev), term)
    } else {
        (None, 0.0)
    };
    Ok(Phase1TrialEval {
        model,
        total_loss: base_loss + s3_term,
        pivot_proj,
        multi_rhs_proj,
        s3_eval,
    })
}

#[allow(clippy::too_many_arguments)]
fn eval_phase1_grad(
    trial: &Phase1TrialEval,
    ctx: &TierCandidateCtx<'_>,
    vp_ctx: &PreweightedVarProContext,
    multi_rhs: Option<&MultiRhsVarProContext>,
    s3_ctx: Option<&S3HomotopyContext>,
    beta: f64,
    vp_mask: TierParamMask,
    gl_buf: &mut [f64],
    gr_buf: &mut [f64],
) -> Result<Vec<f64>, TrainError> {
    if let Some(mr) = multi_rhs {
        let mut g = eval_multi_rhs_vp_grad(
            &trial.model,
            trial
                .multi_rhs_proj
                .as_ref()
                .expect("multi-rhs projection present"),
            ctx,
            vp_ctx,
            mr,
            vp_mask,
        )?;
        if let (Some(s3), Some(s3_ev)) = (s3_ctx, trial.s3_eval.as_ref())
            && beta > 0.0
        {
            let zeros = vec![0.0_f64; ctx.target_l.len()];
            let bptt_s3 = s3.eval_combined_bptt_grads(
                &trial.model,
                ctx.dry_l,
                ctx.dry_r,
                &zeros,
                &zeros,
                s3_ev,
                beta,
                &ctx.eval_cfg,
            )?;
            let g_s3 = pack_tier_grads(&trial.model, &bptt_s3.grads, vp_mask);
            for (dst, &add) in g.iter_mut().zip(&g_s3) {
                *dst += add;
            }
        }
        return Ok(g);
    }

    if let (Some(s3), Some(s3_ev)) = (s3_ctx, trial.s3_eval.as_ref())
        && beta > 0.0
    {
        vp_ctx.compute_vp_output_adjoints(
            &trial.pivot_proj.out_l,
            &trial.pivot_proj.out_r,
            gl_buf,
            gr_buf,
        );
        let bptt = s3.eval_combined_bptt_grads(
            &trial.model,
            ctx.dry_l,
            ctx.dry_r,
            gl_buf,
            gr_buf,
            s3_ev,
            beta,
            &ctx.eval_cfg,
        )?;
        return Ok(pack_tier_grads(&trial.model, &bptt.grads, vp_mask));
    }

    eval_vp_grad(
        &trial.model,
        &trial.pivot_proj,
        ctx,
        vp_ctx,
        vp_mask,
        gl_buf,
        gr_buf,
    )
}

/// Runs Phase-1 reduced-manifold `VarPro` `L-BFGS` over `0..switch_step` and returns repacked
/// Phase-2 manifold coordinates `x`.
#[allow(clippy::too_many_arguments)]
pub(super) fn run_phase1_varpro_lbfgs(
    cand: &mut SonaV5ModelF64,
    ctx: &TierCandidateCtx<'_>,
    vp_ctx: &PreweightedVarProContext,
    vp_cfg: &VarProConfig,
    mask: TierParamMask,
    switch_step: usize,
    gl_buf: &mut [f64],
    gr_buf: &mut [f64],
) -> Result<Vec<f64>, TrainError> {
    let tier = ctx.eval_cfg.tier;
    let vp_mask = TierParamMask {
        opt_acoustic: mask.opt_acoustic,
        ..mask
    };
    let (mut x_vp, lo_vp, hi_vp) = pack_tier_params(cand, vp_mask);
    let vp_dim = x_vp.len();
    if switch_step == 0 || vp_dim == 0 {
        return Ok(pack_tier_params(cand, mask).0);
    }

    let mut vp_ctx_local = vp_ctx.clone();
    vp_ctx_local.freeze_equivariant_column_ridge_for_model(
        cand,
        ctx.dry_l,
        ctx.dry_r,
        &ctx.eval_cfg,
        ctx.lower_cache,
    )?;
    let multi_rhs = (!ctx.multi_rhs_stems.is_empty())
        .then(|| {
            MultiRhsVarProContext::build_with_locked_lower(
                &vp_ctx_local,
                ctx.multi_rhs_stems,
                ctx.multi_rhs_locked_lower,
            )
        })
        .filter(MultiRhsVarProContext::is_multi_rhs);
    let s3_ctx = if tier == Tier::Lite && switch_step >= 9 {
        S3HomotopyContext::try_build(
            cand,
            StereoTrainingPairs {
                in_l: ctx.dry_l,
                in_r: ctx.dry_r,
                target_l: ctx.target_l,
                target_r: ctx.target_r,
            },
            &ctx.eval_cfg,
            &vp_ctx_local,
            ctx.warmup,
        )?
        .1
    } else {
        None
    };

    let mut vp_opt = EmpiricalFisherLbfgs::new(vp_dim);
    let mut cur_beta = if s3_ctx.is_some() {
        s3_homotopy_beta_for_step(0, switch_step)
    } else {
        0.0
    };
    let mut cur_trial = eval_phase1_trial(
        cand,
        ctx,
        &vp_ctx_local,
        multi_rhs.as_ref(),
        s3_ctx.as_ref(),
        cur_beta,
        vp_mask,
        &x_vp,
    )?;
    let mut cur_grad = eval_phase1_grad(
        &cur_trial,
        ctx,
        &vp_ctx_local,
        multi_rhs.as_ref(),
        s3_ctx.as_ref(),
        cur_beta,
        vp_mask,
        gl_buf,
        gr_buf,
    )?;
    let mut best_x_vp = x_vp.clone();
    let mut best_vp_loss = cur_trial.total_loss;
    *cand = cur_trial.model.clone();
    let mut clean_streak = 0_usize;
    let mut kaufman_refreshes = 0_usize;

    for step in 0..switch_step {
        let next_beta = if s3_ctx.is_some() {
            s3_homotopy_beta_for_step(step, switch_step)
        } else {
            0.0
        };
        let beta_changed = (next_beta - cur_beta).abs() > 1.0e-12;
        let macro_refresh = step > 0 && step % EQUIV_RIDGE_MACRO_CADENCE == 0;
        if beta_changed || macro_refresh {
            cur_beta = next_beta;
            if macro_refresh {
                vp_ctx_local.freeze_equivariant_column_ridge_for_model(
                    cand,
                    ctx.dry_l,
                    ctx.dry_r,
                    &ctx.eval_cfg,
                    ctx.lower_cache,
                )?;
            }
            vp_opt.reset_history();
            cur_trial = eval_phase1_trial(
                cand,
                ctx,
                &vp_ctx_local,
                multi_rhs.as_ref(),
                s3_ctx.as_ref(),
                cur_beta,
                vp_mask,
                &x_vp,
            )?;
            cur_grad = eval_phase1_grad(
                &cur_trial,
                ctx,
                &vp_ctx_local,
                multi_rhs.as_ref(),
                s3_ctx.as_ref(),
                cur_beta,
                vp_mask,
                gl_buf,
                gr_buf,
            )?;
            *cand = cur_trial.model.clone();
            best_vp_loss = cur_trial.total_loss;
            best_x_vp.clone_from(&x_vp);
        }

        vp_opt.set_poincare_h0_scales(&pack_tier_poincare_h0_scales(cand, vp_mask));
        let dir = vp_opt.compute_direction(&cur_grad);
        let mut alpha = 1.0_f64;
        let mut accepted = false;
        let mut ls_backtracks = 0_usize;
        let mut x_next = vec![0.0_f64; vp_dim];
        for ls in 0..8 {
            for k in 0..vp_dim {
                x_next[k] = (x_vp[k] + alpha * dir[k]).clamp(lo_vp[k], hi_vp[k]);
            }
            let g0_eff = if alpha > 0.0 {
                (0..vp_dim)
                    .map(|k| cur_grad[k] * (x_next[k] - x_vp[k]))
                    .sum::<f64>()
                    / alpha
            } else {
                0.0
            };
            let tr = eval_phase1_trial(
                cand,
                ctx,
                &vp_ctx_local,
                multi_rhs.as_ref(),
                s3_ctx.as_ref(),
                cur_beta,
                vp_mask,
                &x_next,
            )?;
            if tr.total_loss.is_finite() && tr.total_loss < cur_trial.total_loss {
                let new_grad = eval_phase1_grad(
                    &tr,
                    ctx,
                    &vp_ctx_local,
                    multi_rhs.as_ref(),
                    s3_ctx.as_ref(),
                    cur_beta,
                    vp_mask,
                    gl_buf,
                    gr_buf,
                )?;
                let s_vec: Vec<f64> = (0..vp_dim).map(|k| x_next[k] - x_vp[k]).collect();
                let y_vec: Vec<f64> = (0..vp_dim).map(|k| new_grad[k] - cur_grad[k]).collect();
                vp_opt.record_curvature(s_vec, y_vec);
                x_vp = x_next;
                cur_grad = new_grad;
                *cand = tr.model.clone();
                if tr.total_loss < best_vp_loss {
                    best_vp_loss = tr.total_loss;
                    best_x_vp = x_vp.clone();
                }
                cur_trial = tr;
                ls_backtracks = ls;
                accepted = true;
                break;
            }
            alpha = safeguarded_quadratic_armijo_step(
                cur_trial.total_loss,
                tr.total_loss,
                g0_eff,
                alpha,
            );
        }
        vp_opt.record_tr_outcome(accepted, ls_backtracks);
        if accepted && ls_backtracks == 0 {
            clean_streak += 1;
            if clean_streak >= 2 {
                vp_opt.clear_kaufman_sketch();
            }
        } else {
            clean_streak = 0;
            if (!accepted || ls_backtracks >= 4) && kaufman_refreshes < 2 {
                let sketch = build_4band_kaufman_vp_sketch(
                    cand,
                    &cur_trial.pivot_proj,
                    ctx,
                    &vp_ctx_local,
                    vp_mask,
                    vp_dim,
                )?;
                vp_opt.set_kaufman_sketch(sketch);
                kaufman_refreshes += 1;
                if !accepted {
                    vp_opt.reset_history();
                    continue;
                }
            }
        }
        if !accepted && cur_beta == 0.0 {
            break;
        }
    }

    unpack_tier_params(cand, vp_mask, &best_x_vp);
    enforce_lower_tier_lock(cand, ctx.locked_base, tier);
    refresh_closed_form_readouts(cand, ctx, vp_ctx, vp_cfg)?;
    Ok(pack_tier_params(cand, mask).0)
}
