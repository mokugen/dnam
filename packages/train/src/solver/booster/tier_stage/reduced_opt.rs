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

mod eval_helpers;

use crate::error::TrainError;
use crate::perceptual::loss::{
    AdaptiveDualWeights, N_DUAL_DOMAINS, PI_MAX, PI_MIN, UattDualDomain, UattLossConfig,
    UattLossEvaluator, project_capped_simplex, tier_budget_variances,
};
use crate::solver::model::SonaV5ModelF64;
use crate::solver::varpro::{MultiRhsVarProContext, PreweightedVarProContext, VarProConfig};

use super::super::params::{
    EmpiricalFisherLbfgs, TierParamMask, pack_tier_params, pack_tier_poincare_h0_scales,
    safeguarded_quadratic_armijo_step, unpack_tier_params,
};
use super::super::wire_snap::enforce_lower_tier_lock;
use super::TierCandidateCtx;
pub(super) use eval_helpers::refresh_closed_form_readouts;
use eval_helpers::{
    build_4band_kaufman_vp_sketch, eval_multi_rhs_vp_grad, eval_multi_rhs_vp_trial, eval_uatt_fwd,
    eval_uatt_grad, eval_vp_grad, eval_vp_trial, refresh_perceptual_gn_vpro_readouts,
};

/// Periodic closed-form `VarPro` readout refresh cadence during continuous `UATT` `L-BFGS` (`4` steps).
const VARPRO_REFRESH_CADENCE: usize = 4;

/// Macro-block refresh cadence (`8` steps) for freezing scale-equivariant column-energy ridge
/// weights `s_c = ridge_rel * (||psi_{W,c}(theta_block)||_2^2 + eps_0)` during Phase-1 `VarPro`.
const EQUIV_RIDGE_MACRO_CADENCE: usize = 8;

/// Outer macro-epoch cadence for [`AdaptiveDualWeights::step_outer`] updates (`12` steps).
const DUAL_WEIGHTS_OUTER_CADENCE: usize = 12;

/// Minimum host-rate signal length required before enabling the `Bispectrum` dual domain (`16_384`).
const BISPECTRUM_MIN_FRAMES: usize = 16_384;

const _: () = assert!(
    VARPRO_REFRESH_CADENCE >= 2
        && DUAL_WEIGHTS_OUTER_CADENCE >= 2 * VARPRO_REFRESH_CADENCE
        && BISPECTRUM_MIN_FRAMES == 16_384
);

/// Diagnostic statistics recorded during reduced-manifold `VarPro` + `UATT` + `STE` optimization.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ReducedManifoldOptStats {
    /// Peak `L-BFGS` secant history length observed during the `UATT` refinement loop (`0..=7`).
    pub max_lbfgs_history_len: usize,
    /// Number of `4`-step closed-form `VarPro` readout refreshes across which non-empty `L-BFGS`
    /// secant history was preserved via the Envelope Theorem.
    pub varpro_refreshes_preserved: usize,
    /// Number of outer-boundary [`AdaptiveDualWeights::step_outer`] updates (`12`-step macro-epochs
    /// and continuous -> `STE` wire-polish transition).
    pub dual_outer_updates: usize,
    /// Number of loss-weight mutations inside an active `L-BFGS` secant segment (invariant: `0`).
    pub mid_segment_weight_mutations: usize,
    /// Final capped-simplex dual domain shares after optimization.
    pub final_dual_shares: [f64; N_DUAL_DOMAINS],
}

impl Default for ReducedManifoldOptStats {
    fn default() -> Self {
        Self {
            max_lbfgs_history_len: 0,
            varpro_refreshes_preserved: 0,
            dual_outer_updates: 0,
            mid_segment_weight_mutations: 0,
            final_dual_shares: [0.0; N_DUAL_DOMAINS],
        }
    }
}

/// Builds the active `12`-domain mask for [`AdaptiveDualWeights`], masking `PhaseLock` when
/// `!coherent`, `Stereo` when `!is_stereo`, and `Bispectrum` when `sig_len < 16_384`.
#[must_use]
pub const fn build_uatt_dual_active_mask(
    coherent: bool,
    is_stereo: bool,
    sig_len: usize,
) -> [bool; N_DUAL_DOMAINS] {
    let mut active = [true; N_DUAL_DOMAINS];
    active[UattDualDomain::PhaseLock as usize] = coherent;
    active[UattDualDomain::Stereo as usize] = is_stereo;
    active[UattDualDomain::Bispectrum as usize] = sig_len >= BISPECTRUM_MIN_FRAMES;
    active
}

pub(super) fn run_reduced_manifold_candidate_opt(
    cand: &mut SonaV5ModelF64,
    ctx: &TierCandidateCtx<'_>,
    vp_ctx: &PreweightedVarProContext,
    vp_cfg: &VarProConfig,
    mask: TierParamMask,
) -> Result<(), TrainError> {
    let _ = run_reduced_manifold_candidate_opt_with_stats(cand, ctx, vp_ctx, vp_cfg, mask)?;
    Ok(())
}

pub(super) fn run_reduced_manifold_candidate_opt_with_stats(
    cand: &mut SonaV5ModelF64,
    ctx: &TierCandidateCtx<'_>,
    vp_ctx: &PreweightedVarProContext,
    vp_cfg: &VarProConfig,
    mask: TierParamMask,
) -> Result<ReducedManifoldOptStats, TrainError> {
    let mut stats = ReducedManifoldOptStats::default();
    let tier = ctx.eval_cfg.tier;
    let (mut x, lo, hi) = pack_tier_params(cand, mask);
    let dim = x.len();
    let total_steps = ctx.lbfgs_steps + ctx.ste_polish_steps;
    if dim == 0 || total_steps == 0 {
        return Ok(stats);
    }

    let n = ctx.target_l.len();
    let mut gl_buf = vec![0.0_f64; n];
    let mut gr_buf = vec![0.0_f64; n];
    let coherent = ctx.mean_gamma_phase_sq > 0.15;
    let switch_step = if coherent && ctx.lbfgs_steps >= 4 {
        ((ctx.lbfgs_steps * 2) / 3).max(1)
    } else {
        0
    };

    // =========================================================================
    // Phase 1: Exact Envelope-Theorem Reduced-Manifold VarPro L-BFGS
    // Freeze scale-equivariant column-energy ridge weights at macro-block boundaries (8 steps)
    // so intra-block FD stays exact (< 1e-7) while restoring T_refl scale equivariance. On
    // `Tier::Lite` with multi-RHS off-pivot stems, pull back joint `0.55 * L_0 + 0.45 * L_aux`
    // Envelope-Theorem gradients into shared `M_0..M_4` and `L/D/S` while locking `w_ro_lr` to
    // stem `0` (`ReferencePivot`).
    // =========================================================================
    let vp_mask = TierParamMask {
        opt_acoustic: mask.opt_acoustic,
        ..mask
    };
    let (mut x_vp, lo_vp, hi_vp) = pack_tier_params(cand, vp_mask);
    let vp_dim = x_vp.len();
    if switch_step > 0 && vp_dim > 0 {
        let mut vp_ctx_local = vp_ctx.clone();
        vp_ctx_local.freeze_equivariant_column_ridge_for_model(
            cand,
            ctx.dry_l,
            ctx.dry_r,
            &ctx.eval_cfg,
            ctx.lower_cache,
        )?;
        let multi_rhs = (tier == dnam_vm::Tier::Lite && !ctx.multi_rhs_stems.is_empty())
            .then(|| MultiRhsVarProContext::build(&vp_ctx_local, ctx.multi_rhs_stems))
            .filter(MultiRhsVarProContext::is_multi_rhs);

        let mut vp_opt = EmpiricalFisherLbfgs::new(vp_dim);
        let mut best_x_vp = x_vp.clone();
        let (m0, mut cur_proj, mut cur_vp_loss, mut cur_grad) = if let Some(ref mr) = multi_rhs {
            let (m0, p0) = eval_multi_rhs_vp_trial(cand, ctx, &vp_ctx_local, mr, vp_mask, &x_vp)?;
            let g0 = eval_multi_rhs_vp_grad(&m0, &p0, ctx, &vp_ctx_local, mr, vp_mask)?;
            let loss0 = p0.joint_loss;
            (m0, p0.pivot, loss0, g0)
        } else {
            let (m0, p0) = eval_vp_trial(cand, ctx, &vp_ctx_local, vp_mask, &x_vp)?;
            let g0 = eval_vp_grad(
                &m0,
                &p0,
                ctx,
                &vp_ctx_local,
                vp_mask,
                &mut gl_buf,
                &mut gr_buf,
            )?;
            let loss0 = p0.vp_loss;
            (m0, p0, loss0, g0)
        };
        let mut best_vp_loss = cur_vp_loss;
        *cand = m0;
        let mut clean_streak = 0_usize;
        let mut kaufman_refreshes = 0_usize;

        for step in 0..switch_step {
            if step > 0 && step % EQUIV_RIDGE_MACRO_CADENCE == 0 {
                vp_ctx_local.freeze_equivariant_column_ridge_for_model(
                    cand,
                    ctx.dry_l,
                    ctx.dry_r,
                    &ctx.eval_cfg,
                    ctx.lower_cache,
                )?;
                vp_opt.reset_history();
                if let Some(ref mr) = multi_rhs {
                    let (mr_m, mr_p) =
                        eval_multi_rhs_vp_trial(cand, ctx, &vp_ctx_local, mr, vp_mask, &x_vp)?;
                    cur_grad =
                        eval_multi_rhs_vp_grad(&mr_m, &mr_p, ctx, &vp_ctx_local, mr, vp_mask)?;
                    cur_vp_loss = mr_p.joint_loss;
                    cur_proj = mr_p.pivot;
                    *cand = mr_m;
                } else {
                    let (mr_m, mr_p) = eval_vp_trial(cand, ctx, &vp_ctx_local, vp_mask, &x_vp)?;
                    cur_grad = eval_vp_grad(
                        &mr_m,
                        &mr_p,
                        ctx,
                        &vp_ctx_local,
                        vp_mask,
                        &mut gl_buf,
                        &mut gr_buf,
                    )?;
                    cur_vp_loss = mr_p.vp_loss;
                    cur_proj = mr_p;
                    *cand = mr_m;
                }
                best_vp_loss = cur_vp_loss;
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
                if let Some(ref mr) = multi_rhs {
                    let (m_tr, proj_tr) =
                        eval_multi_rhs_vp_trial(cand, ctx, &vp_ctx_local, mr, vp_mask, &x_next)?;
                    if proj_tr.joint_loss.is_finite() && proj_tr.joint_loss < cur_vp_loss {
                        let new_grad = eval_multi_rhs_vp_grad(
                            &m_tr,
                            &proj_tr,
                            ctx,
                            &vp_ctx_local,
                            mr,
                            vp_mask,
                        )?;
                        let s_vec: Vec<f64> = (0..vp_dim).map(|k| x_next[k] - x_vp[k]).collect();
                        let y_vec: Vec<f64> =
                            (0..vp_dim).map(|k| new_grad[k] - cur_grad[k]).collect();
                        vp_opt.record_curvature(s_vec, y_vec);
                        x_vp = x_next;
                        cur_vp_loss = proj_tr.joint_loss;
                        cur_grad = new_grad;
                        cur_proj = proj_tr.pivot;
                        *cand = m_tr;
                        if cur_vp_loss < best_vp_loss {
                            best_vp_loss = cur_vp_loss;
                            best_x_vp = x_vp.clone();
                        }
                        ls_backtracks = ls;
                        accepted = true;
                        break;
                    }
                    alpha = safeguarded_quadratic_armijo_step(
                        cur_vp_loss,
                        proj_tr.joint_loss,
                        g0_eff,
                        alpha,
                    );
                } else {
                    let (m_tr, proj_tr) =
                        eval_vp_trial(cand, ctx, &vp_ctx_local, vp_mask, &x_next)?;
                    if proj_tr.vp_loss.is_finite() && proj_tr.vp_loss < cur_vp_loss {
                        let new_grad = eval_vp_grad(
                            &m_tr,
                            &proj_tr,
                            ctx,
                            &vp_ctx_local,
                            vp_mask,
                            &mut gl_buf,
                            &mut gr_buf,
                        )?;
                        let s_vec: Vec<f64> = (0..vp_dim).map(|k| x_next[k] - x_vp[k]).collect();
                        let y_vec: Vec<f64> =
                            (0..vp_dim).map(|k| new_grad[k] - cur_grad[k]).collect();
                        vp_opt.record_curvature(s_vec, y_vec);
                        x_vp = x_next;
                        cur_vp_loss = proj_tr.vp_loss;
                        cur_grad = new_grad;
                        cur_proj = proj_tr;
                        *cand = m_tr;
                        if cur_vp_loss < best_vp_loss {
                            best_vp_loss = cur_vp_loss;
                            best_x_vp = x_vp.clone();
                        }
                        ls_backtracks = ls;
                        accepted = true;
                        break;
                    }
                    alpha = safeguarded_quadratic_armijo_step(
                        cur_vp_loss,
                        proj_tr.vp_loss,
                        g0_eff,
                        alpha,
                    );
                }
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
                        &cur_proj,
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
            if !accepted {
                break;
            }
        }
        unpack_tier_params(cand, vp_mask, &best_x_vp);
        enforce_lower_tier_lock(cand, ctx.locked_base, tier);
        refresh_closed_form_readouts(cand, ctx, vp_ctx, vp_cfg)?;
        let (x_repacked, _, _) = pack_tier_params(cand, mask);
        x = x_repacked;
    }

    // =========================================================================
    // Phase 2 + Terminal STE Wire-Snap Polish: 8-Domain UATT (w_mse = 0.0)
    // Preserve `m = 7` L-BFGS curvature across `4`-step closed-form VarPro readout refreshes via
    // the Envelope Theorem, updating `AdaptiveDualWeights` strictly on `12`-step outer macro-epoch
    // boundaries and at the continuous -> STE wire-polish transition (never mid-secant).
    // =========================================================================
    if switch_step >= total_steps {
        return Ok(stats);
    }
    let mut opt = EmpiricalFisherLbfgs::new(dim);
    let loss_cfg = UattLossConfig {
        sample_rate_hz: ctx.eval_cfg.sample_rate_hz,
        warmup: ctx.warmup,
        is_stereo: ctx.is_stereo,
        ..UattLossConfig::default()
    };
    let mut loss_eval =
        UattLossEvaluator::new(ctx.dry_guide, ctx.target_l, ctx.target_r, loss_cfg)?;
    let sig_len = n.saturating_sub(ctx.warmup);
    let mut active_mask = build_uatt_dual_active_mask(coherent, ctx.is_stereo, sig_len);
    let cache_mask = loss_eval.active_domain_mask();
    for d in 0..N_DUAL_DOMAINS {
        active_mask[d] &= cache_mask[d];
    }
    let mut dual = AdaptiveDualWeights::new(tier, active_mask);
    if coherent && active_mask[UattDualDomain::PhaseLock as usize] {
        // Anchor initial capped-simplex shares on coherent PhaseLock while keeping every active
        // domain strictly inside `[PI_MIN, PI_MAX]` (`sum == 1.0`) prior to outer `step_outer`
        // adaptation, preventing sparse-band `2D-RBA` (`1 / mean_y`) from hijacking Pass-1
        // Wiener-Hammerstein post-clip modal stages during the initial L-BFGS steps.
        let mut prior = [0.0_f64; N_DUAL_DOMAINS];
        for d in 0..N_DUAL_DOMAINS {
            if active_mask[d] {
                prior[d] = 1.0;
            }
        }
        prior[UattDualDomain::PhaseLock as usize] = 100.0;
        if active_mask[UattDualDomain::LtasErb as usize] {
            prior[UattDualDomain::LtasErb as usize] = 4.0;
        }
        if active_mask[UattDualDomain::Rba as usize] {
            prior[UattDualDomain::Rba as usize] = 0.20;
        }
        dual.shares = project_capped_simplex(&prior, active_mask, PI_MIN, PI_MAX);
        let tau_sq = tier_budget_variances(tier);
        for d in 0..N_DUAL_DOMAINS {
            dual.weights[d] = if active_mask[d] {
                dual.shares[d] / tau_sq[d]
            } else {
                0.0
            };
        }
    }
    let mut full_weights = dual.to_uatt_weights();
    stats.final_dual_shares = dual.shares;

    opt.reset_history();
    let mut ro_template = cand.clone();
    let init_ste = switch_step >= ctx.lbfgs_steps;
    if !coherent && !init_ste {
        // Wake incoherent readouts immediately under matrix-free perceptual `GNvpro` before L-BFGS.
        let _ = refresh_perceptual_gn_vpro_readouts(
            &mut ro_template,
            ctx,
            vp_ctx,
            vp_cfg,
            &mut loss_eval,
            &full_weights,
        )?;
    }
    let (m0, eval_m0, ol0, or0) = eval_uatt_fwd(&ro_template, ctx, mask, &x, init_ste)?;
    let (mut cur_loss, mut cur_grad, cur_raw) = eval_uatt_grad(
        &m0,
        &eval_m0,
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
    let mut best_raw = cur_raw;
    let mut steps_since_vp = 0_usize;
    let mut steps_since_dual = 0_usize;

    for step in switch_step..total_steps {
        let ste = step >= ctx.lbfgs_steps;
        if step == ctx.lbfgs_steps && switch_step < ctx.lbfgs_steps {
            // Genuine objective transition: continuous UATT -> wire-snapped STE polish.
            dual.step_outer(&best_raw);
            full_weights = dual.to_uatt_weights();
            stats.dual_outer_updates += 1;
            steps_since_dual = 0;
            opt.reset_history();
            x = best_x.clone();
            ro_template = best_template.clone();
            let (ms, eval_ms, ols, ors) = eval_uatt_fwd(&ro_template, ctx, mask, &x, true)?;
            let (ls, gs, rs) = eval_uatt_grad(
                &ms,
                &eval_ms,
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
            best_raw = rs;
        } else if !ste && steps_since_dual >= DUAL_WEIGHTS_OUTER_CADENCE {
            // Outer 12-step macro-epoch boundary: update dual weights and reset L-BFGS history.
            dual.step_outer(&best_raw);
            full_weights = dual.to_uatt_weights();
            stats.dual_outer_updates += 1;
            steps_since_dual = 0;
            opt.reset_history();
            x = best_x.clone();
            ro_template = best_template.clone();
            let (md, eval_md, old, ord) = eval_uatt_fwd(&ro_template, ctx, mask, &x, false)?;
            let (ld, gd, rd) = eval_uatt_grad(
                &md,
                &eval_md,
                (&old, &ord),
                &full_weights,
                ctx,
                mask,
                &mut loss_eval,
                (&mut gl_buf, &mut gr_buf),
            )?;
            cur_loss = ld;
            cur_grad = gd;
            best_loss = ld;
            best_raw = rd;
        }

        let weights_at_step_start = full_weights;
        let mut m_poinc = ro_template.clone();
        unpack_tier_params(&mut m_poinc, mask, &x);
        opt.set_poincare_h0_scales(&pack_tier_poincare_h0_scales(&m_poinc, mask));
        let dir = opt.compute_direction(&cur_grad);
        let mut alpha = if ste { 0.35 } else { 1.0 };
        let mut accepted = false;
        let mut ls_backtracks = 0_usize;
        let mut x_next = vec![0.0_f64; dim];
        for ls in 0..8 {
            for k in 0..dim {
                x_next[k] = (x[k] + alpha * dir[k]).clamp(lo[k], hi[k]);
            }
            let g0_eff = if alpha > 0.0 {
                (0..dim)
                    .map(|k| cur_grad[k] * (x_next[k] - x[k]))
                    .sum::<f64>()
                    / alpha
            } else {
                0.0
            };
            let (m_tr, eval_mtr, ol_tr, or_tr) =
                eval_uatt_fwd(&ro_template, ctx, mask, &x_next, ste)?;
            let trial = loss_eval
                .eval_and_adjoint(&ol_tr, &or_tr, &full_weights, None, None)?
                .total;
            if trial.is_finite() && trial < cur_loss {
                let (new_loss, new_grad, new_raw) = eval_uatt_grad(
                    &m_tr,
                    &eval_mtr,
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
                stats.max_lbfgs_history_len = stats.max_lbfgs_history_len.max(opt.history_len());
                x = x_next;
                cur_loss = new_loss;
                cur_grad = new_grad;
                steps_since_vp += 1;
                steps_since_dual += 1;
                if cur_loss < best_loss {
                    best_loss = cur_loss;
                    best_x = x.clone();
                    best_template = ro_template.clone();
                    best_raw = new_raw;
                }
                ls_backtracks = ls;
                accepted = true;
                break;
            }
            alpha = safeguarded_quadratic_armijo_step(cur_loss, trial, g0_eff, alpha);
        }
        opt.record_tr_outcome(accepted, ls_backtracks);
        if full_weights != weights_at_step_start {
            stats.mid_segment_weight_mutations += 1;
        }

        if (!accepted || (!ste && steps_since_vp >= VARPRO_REFRESH_CADENCE)) && !ste {
            steps_since_vp = 0;
            let mut refreshed = best_template.clone();
            unpack_tier_params(&mut refreshed, mask, &best_x);
            enforce_lower_tier_lock(&mut refreshed, ctx.locked_base, tier);
            let gn_res = refresh_perceptual_gn_vpro_readouts(
                &mut refreshed,
                ctx,
                vp_ctx,
                vp_cfg,
                &mut loss_eval,
                &full_weights,
            )?;
            if !gn_res.accepted && coherent {
                refresh_closed_form_readouts(&mut refreshed, ctx, vp_ctx, vp_cfg)?;
            }
            let (m_pr, eval_mpr, ol_pr, or_pr) =
                eval_uatt_fwd(&refreshed, ctx, mask, &best_x, false)?;
            let proj_loss = loss_eval
                .eval_and_adjoint(&ol_pr, &or_pr, &full_weights, None, None)?
                .total;
            if proj_loss.is_finite() && proj_loss < best_loss {
                // Envelope Theorem: retain `L-BFGS` secant pairs `(s_hist, y_hist, rho_hist)`
                // across closed-form readout re-projections; `compute_direction` resets history
                // automatically if `-cur_grad . dir <= 0`.
                if opt.history_len() > 0 {
                    stats.varpro_refreshes_preserved += 1;
                }
                ro_template = refreshed;
                best_template = ro_template.clone();
                x = best_x.clone();
                let (nl, ng, nr) = eval_uatt_grad(
                    &m_pr,
                    &eval_mpr,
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
                best_raw = nr;
            } else if !accepted {
                if opt.history_len() > 0 {
                    opt.reset_history();
                    continue;
                }
                break;
            }
        } else if !accepted {
            if opt.history_len() > 0 {
                opt.reset_history();
                continue;
            }
            break;
        }
    }

    stats.final_dual_shares = dual.shares;
    *cand = best_template;
    unpack_tier_params(cand, mask, &best_x);
    enforce_lower_tier_lock(cand, ctx.locked_base, tier);
    Ok(stats)
}

#[cfg(test)]
mod tests {
    use core::f64::consts::TAU;

    use dnam_vm::Tier;
    use dnam_vm::bin::DNBN_FLAG_SINGLE_INPUT;

    use crate::perceptual::loss::build_dry_guide_signal;
    use crate::solver::booster::seeding::seed_broadband_modulatable_strip;
    use crate::solver::eval::{SonaV5EvalConfig, eval_v5_model_forward};
    use crate::solver::model::{SparseErTapF64, StereoTrainingPairs};

    use super::*;

    #[test]
    fn test_reduced_manifold_opt_preserves_t_refl_gauge_and_reprojects_after_er() {
        let sr = 48_000.0;
        let n = 512;
        let dry: Vec<f64> = (0..n)
            .map(|i| {
                let t = (i as f64) / sr;
                0.4 * (TAU * 220.0 * t).sin() + 0.25 * (TAU * 910.0 * t).cos()
            })
            .collect();
        let eval_cfg = SonaV5EvalConfig {
            tier: Tier::Lite,
            sample_rate_hz: sr,
            oversample_factor: 1,
            allow_mono_4lane: true,
            ..SonaV5EvalConfig::default()
        };
        let mut ref_m = SonaV5ModelF64::new(sr);
        ref_m.oversample_factor = 1;
        ref_m.header_flags = DNBN_FLAG_SINGLE_INPUT;
        seed_broadband_modulatable_strip(&mut ref_m.strips[0], sr);
        ref_m.strips[0].w_ro_lr[0][16..20].copy_from_slice(&[0.25; 4]);
        ref_m.strips[0].w_ro_lr[1][16..20].copy_from_slice(&[0.25; 4]);
        ref_m.t_reflections[0] = SparseErTapF64 {
            delay_samples_48k: 48.0,
            gain_l: 0.28,
            gain_r: 0.28,
            damp_log2_fc_hz: 0.0,
        };
        let ref_fwd = eval_v5_model_forward(&ref_m, &dry, &dry, &eval_cfg).unwrap();
        let target = ref_fwd.out_l;
        let dry_guide = build_dry_guide_signal(&dry, &dry, true);

        let mut base = SonaV5ModelF64::new(sr);
        base.oversample_factor = 1;
        base.header_flags = DNBN_FLAG_SINGLE_INPUT;
        base.t_reflections[0] = SparseErTapF64 {
            delay_samples_48k: 48.0,
            gain_l: 0.0,
            gain_r: 0.0,
            damp_log2_fc_hz: 0.0,
        };

        let mut cand = base.clone();
        seed_broadband_modulatable_strip(&mut cand.strips[0], sr);
        let ctx = TierCandidateCtx {
            locked_base: &base,
            lower_cache: None,
            dry_guide: &dry_guide,
            dry_l: &dry,
            dry_r: &dry,
            target_l: &target,
            target_r: &target,
            eval_cfg,
            uatt_live: None,
            uatt_master: None,
            er_pool: &[],
            multi_rhs_stems: &[],
            warmup: 32,
            is_stereo: false,
            opt_acoustic: true,
            lock_g_di_zero: false,
            lock_dynamics_dormant: false,
            lock_post_clip_tail: false,
            min_svf_k: 0.05,
            lbfgs_steps: 5,
            ste_polish_steps: 1,
            ridge_rel: 1.0e-5,
            mean_gamma_phase_sq: 0.95,
        };
        let vp_ctx = PreweightedVarProContext::build(
            StereoTrainingPairs {
                in_l: &dry,
                in_r: &dry,
                target_l: &target,
                target_r: &target,
            },
            sr,
            32,
            1.0e-5,
            0.95,
            0,
        )
        .unwrap();
        let vp_cfg = VarProConfig {
            warmup_frames: 32,
            ridge_rel: 1.0e-5,
            mean_gamma_phase_sq: 0.95,
            alternating_rounds: 1,
            gauss_seidel_polish: true,
            unlock_from_col: 0,
            lock_g_di_zero: false,
        };
        refresh_closed_form_readouts(&mut cand, &ctx, &vp_ctx, &vp_cfg).unwrap();
        assert!(cand.t_reflections[0].gain_l.abs() > 0.05);

        let mask = TierParamMask {
            tier: Tier::Lite,
            is_stereo: false,
            opt_acoustic: true,
            opt_dynamics: true,
            min_svf_k: 0.05,
            lock_post_clip_tail: false,
        };
        run_reduced_manifold_candidate_opt(&mut cand, &ctx, &vp_ctx, &vp_cfg, mask).unwrap();
        let max_g = cand.t_reflections[..16]
            .iter()
            .fold(0.0_f64, |a, t| a.max(t.gain_l.abs()));
        assert!(
            max_g < 1.5,
            "t_reflections gains must not blow up to box boundary under Phase 1 VarPro: max_g={max_g}"
        );
    }

    #[test]
    fn test_envelope_lbfgs_persists_across_varpro_refreshes_and_steps_dual_outer_boundaries() {
        let sr = 48_000.0;
        let n = 1_024;
        let dry: Vec<f64> = (0..n)
            .map(|i| {
                let t = (i as f64) / sr;
                let env = if i < n / 2 { 0.35 } else { 0.95 };
                env * (0.45 * (TAU * 220.0 * t).sin()
                    + 0.30 * (TAU * 830.0 * t).cos()
                    + 0.20 * (TAU * 2_450.0 * t).sin())
            })
            .collect();
        let target: Vec<f64> = dry.iter().map(|&x| (2.8 * x).tanh() * 0.72).collect();
        let dry_guide = build_dry_guide_signal(&dry, &dry, true);

        let mut base = SonaV5ModelF64::new(sr);
        base.oversample_factor = 1;
        base.header_flags = DNBN_FLAG_SINGLE_INPUT;
        let mut cand = base.clone();
        seed_broadband_modulatable_strip(&mut cand.strips[0], sr);
        // Perturb drive/cutoff so continuous UATT L-BFGS takes >= 13 productive steps across
        // 4-step VarPro refreshes and the 12-step outer dual-weight boundary.
        cand.strips[0].stages_s[0].drive = [0.6, 0.7, 0.8, 0.9];
        cand.strips[0].stages_s[0].lin_mix = [0.4, 0.4, 0.4, 0.4];

        let eval_cfg = SonaV5EvalConfig {
            tier: Tier::Lite,
            sample_rate_hz: sr,
            oversample_factor: 1,
            allow_mono_4lane: true,
            ..SonaV5EvalConfig::default()
        };
        let ctx = TierCandidateCtx {
            locked_base: &base,
            lower_cache: None,
            dry_guide: &dry_guide,
            dry_l: &dry,
            dry_r: &dry,
            target_l: &target,
            target_r: &target,
            eval_cfg,
            uatt_live: None,
            uatt_master: None,
            er_pool: &[],
            multi_rhs_stems: &[],
            warmup: 64,
            is_stereo: false,
            opt_acoustic: false,
            lock_g_di_zero: false,
            lock_dynamics_dormant: false,
            lock_post_clip_tail: false,
            min_svf_k: 0.05,
            lbfgs_steps: 14,
            ste_polish_steps: 2,
            ridge_rel: 1.0e-5,
            // Force direct Phase-2 UATT L-BFGS (`switch_step = 0`) so all 14 continuous steps
            // exercise 4-step VarPro refreshes and 12-step outer dual updates cleanly.
            mean_gamma_phase_sq: 0.10,
        };
        let vp_ctx = PreweightedVarProContext::build(
            StereoTrainingPairs {
                in_l: &dry,
                in_r: &dry,
                target_l: &target,
                target_r: &target,
            },
            sr,
            64,
            1.0e-5,
            0.10,
            0,
        )
        .unwrap();
        let vp_cfg = VarProConfig {
            warmup_frames: 64,
            ridge_rel: 1.0e-5,
            mean_gamma_phase_sq: 0.10,
            alternating_rounds: 1,
            gauss_seidel_polish: true,
            unlock_from_col: 0,
            lock_g_di_zero: false,
        };
        refresh_closed_form_readouts(&mut cand, &ctx, &vp_ctx, &vp_cfg).unwrap();
        let mask = TierParamMask {
            tier: Tier::Lite,
            is_stereo: false,
            opt_acoustic: false,
            opt_dynamics: true,
            min_svf_k: 0.05,
            lock_post_clip_tail: false,
        };
        let stats =
            run_reduced_manifold_candidate_opt_with_stats(&mut cand, &ctx, &vp_ctx, &vp_cfg, mask)
                .unwrap();

        assert_eq!(stats.mid_segment_weight_mutations, 0);
        assert!(
            stats.max_lbfgs_history_len >= 5,
            "L-BFGS history must persist past 4-step VarPro refreshes: got {}",
            stats.max_lbfgs_history_len
        );
        assert!(
            stats.dual_outer_updates >= 1,
            "expected outer dual weight update at 12-step / STE boundary: got {}",
            stats.dual_outer_updates
        );

        // Verify active mask gating for incoherent/mono/short vs coherent/stereo/long signals.
        let m_short = build_uatt_dual_active_mask(false, false, 1_024);
        assert!(!m_short[UattDualDomain::PhaseLock as usize]);
        assert!(!m_short[UattDualDomain::Stereo as usize]);
        assert!(!m_short[UattDualDomain::Bispectrum as usize]);
        let m_long = build_uatt_dual_active_mask(true, true, 16_384);
        assert!(m_long.iter().all(|&a| a));
    }
}
