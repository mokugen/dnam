//! Two-phase 7-atom reduced-manifold optimizer for a single constructive strip candidate:
//!
//! 1. **Exact Envelope-Theorem `VarPro` Phase (`0..switch_step`):** Eliminates `[W_ro, G_di]` in
//!    `< 0.5 ms` closed-form Zone+ERB `uplo='U'` Cholesky on every trial evaluation and pulls back
//!    the exact self-adjoint reduced-manifold gradient $\nabla_{\boldsymbol{\theta}} \tilde{\mathcal{L}}_{\mathrm{VP}}$
//!    into [`EmpiricalFisherLbfgs`].
//! 2. **Perceptual `8-Domain UATT` (`w_mse = 0.0`) + Wire-Snapped `STE` Polish (`switch_step..total_steps`):**
//!    Refines higher-order perceptual domains with periodic closed-form `VarPro` readout refreshes
//!    and terminal Straight-Through Estimator (`fp16` / `from_cols_contractive`) wire polish
//!    (`ADR-0030`, `ref[train.pipeline.backbone-trajectory-opt]`, `ref[train.pipeline.joint-qat-monotone-and-stat]`).

use crate::error::TrainError;
use crate::perceptual::loss::{UattLossConfig, UattLossEvaluator, UattLossWeights};
use crate::solver::eval::{eval_v5_model_chunked_bptt, eval_v5_model_forward};
use crate::solver::model::{SonaV5ModelF64, StereoTrainingPairs};
use crate::solver::varpro::{
    PreweightedVarProContext, ProjectedVarProEval, VarProConfig, extract_v5_basis_matrix_1x,
    solve_alternating_monic_varpro,
};

use super::super::params::{
    EmpiricalFisherLbfgs, TierParamMask, pack_tier_grads, pack_tier_params, unpack_tier_params,
};
use super::super::wire_snap::{enforce_lower_tier_lock, snap_tier_to_exact_wire};
use super::TierCandidateCtx;

pub(super) fn run_reduced_manifold_candidate_opt(
    cand: &mut SonaV5ModelF64,
    ctx: &TierCandidateCtx<'_>,
    vp_ctx: &PreweightedVarProContext,
    vp_cfg: &VarProConfig,
    mask: TierParamMask,
) -> Result<(), TrainError> {
    let tier = ctx.eval_cfg.tier;
    let (mut x, lo, hi) = pack_tier_params(cand, mask);
    let dim = x.len();
    let total_steps = ctx.lbfgs_steps + ctx.ste_polish_steps;
    if dim == 0 || total_steps == 0 {
        return Ok(());
    }

    let n = ctx.target_l.len();
    let mut gl_buf = vec![0.0_f64; n];
    let mut gr_buf = vec![0.0_f64; n];
    let coherent = ctx.mean_gamma_phase_sq > 0.15;
    let switch_step = if coherent && ctx.lbfgs_steps > 0 {
        ((ctx.lbfgs_steps * 2) / 3).max(1)
    } else {
        0
    };

    // =========================================================================
    // Phase 1: Exact Envelope-Theorem Reduced-Manifold VarPro L-BFGS
    // =========================================================================
    let mut opt = EmpiricalFisherLbfgs::new(dim);
    if switch_step > 0 {
        let mut best_x = x.clone();
        let (m0, proj0) = eval_vp_trial(cand, ctx, vp_ctx, mask, &x)?;
        let mut cur_vp_loss = proj0.vp_loss;
        let mut best_vp_loss = cur_vp_loss;
        *cand = m0;
        let mut cur_grad = eval_vp_grad(cand, &proj0, ctx, vp_ctx, mask, &mut gl_buf, &mut gr_buf)?;

        for _step in 0..switch_step {
            let dir = opt.compute_direction(&cur_grad);
            let mut alpha = 1.0_f64;
            let mut accepted = false;
            let mut x_next = vec![0.0_f64; dim];
            for _ls in 0..8 {
                for k in 0..dim {
                    x_next[k] = (x[k] + alpha * dir[k]).clamp(lo[k], hi[k]);
                }
                let (m_tr, proj_tr) = eval_vp_trial(cand, ctx, vp_ctx, mask, &x_next)?;
                if proj_tr.vp_loss.is_finite() && proj_tr.vp_loss < cur_vp_loss {
                    let new_grad =
                        eval_vp_grad(&m_tr, &proj_tr, ctx, vp_ctx, mask, &mut gl_buf, &mut gr_buf)?;
                    let s_vec: Vec<f64> = (0..dim).map(|k| x_next[k] - x[k]).collect();
                    let y_vec: Vec<f64> = (0..dim).map(|k| new_grad[k] - cur_grad[k]).collect();
                    opt.record_curvature(s_vec, y_vec);
                    x = x_next;
                    cur_vp_loss = proj_tr.vp_loss;
                    cur_grad = new_grad;
                    if cur_vp_loss < best_vp_loss {
                        best_vp_loss = cur_vp_loss;
                        best_x = x.clone();
                        *cand = m_tr;
                    }
                    accepted = true;
                    break;
                }
                alpha *= 0.40;
            }
            if !accepted {
                break;
            }
        }
        x = best_x;
        unpack_tier_params(cand, mask, &x);
        enforce_lower_tier_lock(cand, ctx.locked_base, tier);
        refresh_closed_form_readouts(cand, ctx, vp_ctx, vp_cfg)?;
    }

    // =========================================================================
    // Phase 2 + Terminal STE Wire-Snap Polish: 8-Domain UATT (w_mse = 0.0)
    // =========================================================================
    if switch_step >= total_steps {
        return Ok(());
    }
    let loss_cfg = UattLossConfig {
        sample_rate_hz: ctx.eval_cfg.sample_rate_hz,
        warmup: ctx.warmup,
        is_stereo: ctx.is_stereo,
        ..UattLossConfig::default()
    };
    let mut loss_eval =
        UattLossEvaluator::new(ctx.dry_guide, ctx.target_l, ctx.target_r, loss_cfg)?;
    let full_weights = build_uatt_refinement_weights(coherent, ctx.is_stereo);

    opt.reset_history();
    let mut ro_template = cand.clone();
    let init_ste = switch_step >= ctx.lbfgs_steps;
    let (m0, ol0, or0) = eval_uatt_fwd(&ro_template, ctx, mask, &x, init_ste)?;
    let (mut cur_loss, mut cur_grad) = eval_uatt_grad(
        &m0,
        (&ol0, &or0),
        &full_weights,
        ctx,
        mask,
        &mut loss_eval,
        (&mut gl_buf, &mut gr_buf),
    )?;
    let mut best_x = x.clone();
    let mut best_template = ro_template.clone();
    let mut best_loss = cur_loss;
    let mut steps_since_vp = 0_usize;

    for step in switch_step..total_steps {
        let ste = step >= ctx.lbfgs_steps;
        if step == ctx.lbfgs_steps && switch_step < ctx.lbfgs_steps {
            // Transition into wire-snapped STE polish from best continuous UATT iterate.
            opt.reset_history();
            x = best_x.clone();
            ro_template = best_template.clone();
            let (ms, ols, ors) = eval_uatt_fwd(&ro_template, ctx, mask, &x, true)?;
            let (ls, gs) = eval_uatt_grad(
                &ms,
                (&ols, &ors),
                &full_weights,
                ctx,
                mask,
                &mut loss_eval,
                (&mut gl_buf, &mut gr_buf),
            )?;
            cur_loss = ls;
            cur_grad = gs;
            best_loss = ls;
        }

        let dir = opt.compute_direction(&cur_grad);
        let mut alpha = if ste { 0.35 } else { 1.0 };
        let mut accepted = false;
        let mut x_next = vec![0.0_f64; dim];
        for _ls in 0..8 {
            for k in 0..dim {
                x_next[k] = (x[k] + alpha * dir[k]).clamp(lo[k], hi[k]);
            }
            let (m_tr, ol_tr, or_tr) = eval_uatt_fwd(&ro_template, ctx, mask, &x_next, ste)?;
            let trial = loss_eval
                .eval_and_adjoint(&ol_tr, &or_tr, &full_weights, None, None)?
                .total;
            if trial.is_finite() && trial < cur_loss {
                let (new_loss, new_grad) = eval_uatt_grad(
                    &m_tr,
                    (&ol_tr, &or_tr),
                    &full_weights,
                    ctx,
                    mask,
                    &mut loss_eval,
                    (&mut gl_buf, &mut gr_buf),
                )?;
                let s_vec: Vec<f64> = (0..dim).map(|k| x_next[k] - x[k]).collect();
                let y_vec: Vec<f64> = (0..dim).map(|k| new_grad[k] - cur_grad[k]).collect();
                opt.record_curvature(s_vec, y_vec);
                x = x_next;
                cur_loss = new_loss;
                cur_grad = new_grad;
                steps_since_vp += 1;
                if cur_loss < best_loss {
                    best_loss = cur_loss;
                    best_x = x.clone();
                    best_template = ro_template.clone();
                }
                accepted = true;
                break;
            }
            alpha *= 0.40;
        }

        if (!accepted || (!ste && steps_since_vp >= 4)) && !ste {
            steps_since_vp = 0;
            let mut refreshed = best_template.clone();
            unpack_tier_params(&mut refreshed, mask, &best_x);
            enforce_lower_tier_lock(&mut refreshed, ctx.locked_base, tier);
            refresh_closed_form_readouts(&mut refreshed, ctx, vp_ctx, vp_cfg)?;
            let (m_pr, ol_pr, or_pr) = eval_uatt_fwd(&refreshed, ctx, mask, &best_x, false)?;
            let proj_loss = loss_eval
                .eval_and_adjoint(&ol_pr, &or_pr, &full_weights, None, None)?
                .total;
            if proj_loss.is_finite() && proj_loss < best_loss {
                opt.reset_history();
                ro_template = refreshed;
                best_template = ro_template.clone();
                x = best_x.clone();
                let (nl, ng) = eval_uatt_grad(
                    &m_pr,
                    (&ol_pr, &or_pr),
                    &full_weights,
                    ctx,
                    mask,
                    &mut loss_eval,
                    (&mut gl_buf, &mut gr_buf),
                )?;
                cur_loss = nl;
                cur_grad = ng;
                best_loss = nl;
            } else if !accepted {
                break;
            }
        } else if !accepted {
            break;
        }
    }

    *cand = best_template;
    unpack_tier_params(cand, mask, &best_x);
    enforce_lower_tier_lock(cand, ctx.locked_base, tier);
    Ok(())
}

pub(super) fn refresh_closed_form_readouts(
    cand: &mut SonaV5ModelF64,
    ctx: &TierCandidateCtx<'_>,
    vp_ctx: &PreweightedVarProContext,
    vp_cfg: &VarProConfig,
) -> Result<(), TrainError> {
    let tier = ctx.eval_cfg.tier;
    let phi = extract_v5_basis_matrix_1x(cand, ctx.dry_l, ctx.dry_r, &ctx.eval_cfg)?;
    let _ = solve_alternating_monic_varpro(
        cand,
        &phi,
        StereoTrainingPairs {
            in_l: ctx.dry_l,
            in_r: ctx.dry_r,
            target_l: ctx.target_l,
            target_r: ctx.target_r,
        },
        &ctx.eval_cfg,
        vp_cfg,
        false,
    )?;
    if ctx.opt_acoustic {
        let _ = vp_ctx.project_active_er_gains_uplo_u(cand, &phi, &ctx.eval_cfg)?;
    }
    enforce_lower_tier_lock(cand, ctx.locked_base, tier);
    Ok(())
}

fn eval_vp_trial(
    template: &SonaV5ModelF64,
    ctx: &TierCandidateCtx<'_>,
    vp_ctx: &PreweightedVarProContext,
    mask: TierParamMask,
    x_vec: &[f64],
) -> Result<(SonaV5ModelF64, ProjectedVarProEval), TrainError> {
    let mut m_tmp = template.clone();
    unpack_tier_params(&mut m_tmp, mask, x_vec);
    enforce_lower_tier_lock(&mut m_tmp, ctx.locked_base, ctx.eval_cfg.tier);
    let proj =
        vp_ctx.project_readout_exact_cholesky(&mut m_tmp, ctx.dry_l, ctx.dry_r, &ctx.eval_cfg)?;
    Ok((m_tmp, proj))
}

fn eval_vp_grad(
    m_tmp: &SonaV5ModelF64,
    proj: &ProjectedVarProEval,
    ctx: &TierCandidateCtx<'_>,
    vp_ctx: &PreweightedVarProContext,
    mask: TierParamMask,
    gl: &mut [f64],
    gr: &mut [f64],
) -> Result<Vec<f64>, TrainError> {
    vp_ctx.compute_vp_output_adjoints(&proj.out_l, &proj.out_r, gl, gr);
    let bptt = eval_v5_model_chunked_bptt(m_tmp, ctx.dry_l, ctx.dry_r, gl, gr, &ctx.eval_cfg)?;
    Ok(pack_tier_grads(m_tmp, &bptt.grads, mask))
}

fn eval_uatt_fwd(
    ro_template: &SonaV5ModelF64,
    ctx: &TierCandidateCtx<'_>,
    mask: TierParamMask,
    x_vec: &[f64],
    ste_snap: bool,
) -> Result<(SonaV5ModelF64, Vec<f64>, Vec<f64>), TrainError> {
    let tier = ctx.eval_cfg.tier;
    let mut m_tmp = ro_template.clone();
    unpack_tier_params(&mut m_tmp, mask, x_vec);
    enforce_lower_tier_lock(&mut m_tmp, ctx.locked_base, tier);
    let eval_m = if ste_snap {
        let mut snapped = m_tmp.clone();
        snap_tier_to_exact_wire(&mut snapped, tier)?;
        snapped
    } else {
        m_tmp.clone()
    };
    let fwd = eval_v5_model_forward(&eval_m, ctx.dry_l, ctx.dry_r, &ctx.eval_cfg)?;
    Ok((m_tmp, fwd.out_l, fwd.out_r))
}

fn eval_uatt_grad(
    m_tmp: &SonaV5ModelF64,
    out_lr: (&[f64], &[f64]),
    w_cur: &UattLossWeights,
    ctx: &TierCandidateCtx<'_>,
    mask: TierParamMask,
    loss_ev: &mut UattLossEvaluator,
    g_lr: (&mut [f64], &mut [f64]),
) -> Result<(f64, Vec<f64>), TrainError> {
    let (out_l, out_r) = out_lr;
    let (gl, gr) = g_lr;
    let bd = loss_ev.eval_and_adjoint(out_l, out_r, w_cur, Some(gl), Some(gr))?;
    let bptt = eval_v5_model_chunked_bptt(m_tmp, ctx.dry_l, ctx.dry_r, gl, gr, &ctx.eval_cfg)?;
    let grad = pack_tier_grads(m_tmp, &bptt.grads, mask);
    Ok((bd.total, grad))
}

fn build_uatt_refinement_weights(coherent: bool, is_stereo: bool) -> UattLossWeights {
    let mut w = UattLossWeights::homotopy_at(1.0);
    w.w_mse = 0.0;
    w.w_phase_lock = if coherent { 250.0 } else { 0.0 };
    w.w_ltas_erb = 1.5;
    w.w_harm_fine *= 0.25;
    w.w_skew_5view *= 0.25;
    w.w_dyn_env *= 0.25;
    w.w_mod_am *= 0.25;
    w.w_bispectrum *= 0.25;
    w.w_fm_spin *= 0.25;
    w.w_env_ot *= 0.25;
    w.w_rba *= 0.25;
    w.w_oob = 0.35;
    w.w_stereo = if is_stereo { 0.15 } else { 0.0 };
    w
}
