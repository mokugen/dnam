//! Single-tier constructive boosting stage (`K <= 4` deterministic `0-ULP` parallel candidate
//! evaluation via `runner::parallel`, Empirical-Fisher `L-BFGS` + wire-snapped `STE` polish,
//! mode-matched `Master 4x` `VarPro` readout projection, and JND-guarded `is_uatt_pair_monotone`
//! acceptance; `ADR-0030`, `REQ-5.5`, `ref[train.pipeline.joint-qat-monotone-and-stat]`).

use dnam_vm::Tier;

use crate::error::TrainError;
use crate::perceptual::loss::{UattLossConfig, UattLossEvaluator, UattLossWeights};
use crate::perceptual::uatt::{UattEvaluator, UattTierSummary, is_uatt_pair_monotone};
use crate::runner::parallel::{ParallelRunnerConfig, deterministic_map_ordered};
use crate::solver::eval::{SonaV5EvalConfig, eval_v5_model_chunked_bptt, eval_v5_model_forward};
use crate::solver::model::{SonaV5ModelF64, StereoTrainingPairs};
use crate::solver::varpro::{
    VarProConfig, extract_v5_basis_matrix_1x, solve_alternating_monic_varpro, tier_basis_dim,
};

use super::params::{
    EmpiricalFisherLbfgs, TierParamMask, pack_tier_grads, pack_tier_params, unpack_tier_params,
};
use super::seeding::{
    dual_mode_score, eval_master4x_aligned_uatt, find_top_erb_residual_peaks,
    seed_strip_at_erb_peak, solve_master4x_varpro_readout,
};
use super::wire_snap::{
    enforce_lower_tier_lock, snap_tier_to_exact_wire, tier_new_strip_range, zero_init_additive_tier,
};

/// Context passed into single-candidate Empirical-Fisher `L-BFGS` + STE wire polish.
#[derive(Clone, Copy)]
pub(super) struct TierCandidateCtx<'a> {
    pub locked_base: &'a SonaV5ModelF64,
    pub dry_guide: &'a [f64],
    pub dry_l: &'a [f64],
    pub dry_r: &'a [f64],
    pub target_l: &'a [f64],
    pub target_r: &'a [f64],
    pub eval_cfg: SonaV5EvalConfig,
    pub uatt_master: Option<&'a UattEvaluator>,
    pub warmup: usize,
    pub is_stereo: bool,
    pub opt_acoustic: bool,
    pub lbfgs_steps: usize,
    pub ste_polish_steps: usize,
    pub ridge_rel: f64,
    pub mean_gamma_phase_sq: f64,
}

/// Evaluates one candidate seed for `tier`, returning the wire-snapped model and its `UattTierSummary`.
pub(super) fn optimize_single_tier_candidate(
    mut cand: SonaV5ModelF64,
    ctx: &TierCandidateCtx<'_>,
    uatt_eval: &UattEvaluator,
    prev_summary: Option<&UattTierSummary>,
    prev_master_summary: Option<&UattTierSummary>,
) -> Result<(SonaV5ModelF64, UattTierSummary), TrainError> {
    let tier = ctx.eval_cfg.tier;
    let unlock_col = match tier {
        Tier::Lite => 0,
        Tier::Full => tier_basis_dim(Tier::Lite),
        Tier::Pro => tier_basis_dim(Tier::Full),
        Tier::Ultra => tier_basis_dim(Tier::Pro),
    };

    // 1. Immediate closed-form Zone/ERB VarPro readout projection on newly unlocked columns.
    let phi0 = extract_v5_basis_matrix_1x(&cand, ctx.dry_l, ctx.dry_r, &ctx.eval_cfg)?;
    let vp_cfg = VarProConfig {
        warmup_frames: ctx.warmup,
        ridge_rel: ctx.ridge_rel.max(1.0e-6),
        mean_gamma_phase_sq: ctx.mean_gamma_phase_sq,
        alternating_rounds: 1,
        gauss_seidel_polish: true,
        unlock_from_col: unlock_col,
    };
    let _ = solve_alternating_monic_varpro(
        &mut cand,
        &phi0,
        StereoTrainingPairs {
            in_l: ctx.dry_l,
            in_r: ctx.dry_r,
            target_l: ctx.target_l,
            target_r: ctx.target_r,
        },
        &ctx.eval_cfg,
        &vp_cfg,
        false,
    )?;
    enforce_lower_tier_lock(&mut cand, ctx.locked_base, tier);
    let cand_init_m4 = solve_master4x_varpro_readout(
        &cand,
        ctx.locked_base,
        ctx.dry_l,
        ctx.dry_r,
        ctx.target_l,
        ctx.target_r,
        &ctx.eval_cfg,
        &vp_cfg,
    )?;

    // 2. Empirical-Fisher L-BFGS minimizing coherence-gated 8-Domain UATT perceptual objective
    //    (w_mse = 0.0 per ref[train.pipeline.control-projection-fit]), followed by STE fp16 polish.
    let loss_cfg = UattLossConfig {
        sample_rate_hz: ctx.eval_cfg.sample_rate_hz,
        warmup: ctx.warmup,
        is_stereo: ctx.is_stereo,
        ..UattLossConfig::default()
    };
    let mut loss_eval =
        UattLossEvaluator::new(ctx.dry_guide, ctx.target_l, ctx.target_r, loss_cfg)?;
    let smooth_weights = UattLossWeights {
        w_mse: 0.0,
        w_phase_lock: if ctx.mean_gamma_phase_sq > 0.15 {
            250.0
        } else {
            0.0
        },
        w_ltas_erb: 1.5,
        w_dyn_env: 0.10,
        w_oob: 0.25,
        w_stereo: if ctx.is_stereo { 0.15 } else { 0.0 },
        ..UattLossWeights::zero()
    };
    let mut full_weights = UattLossWeights::homotopy_at(1.0);
    full_weights.w_mse = 0.0;
    full_weights.w_phase_lock = if ctx.mean_gamma_phase_sq > 0.15 {
        250.0
    } else {
        0.0
    };
    full_weights.w_ltas_erb = 1.5;
    full_weights.w_harm_fine *= 0.25;
    full_weights.w_skew_5view *= 0.25;
    full_weights.w_dyn_env *= 0.25;
    full_weights.w_mod_am *= 0.25;
    full_weights.w_bispectrum *= 0.25;
    full_weights.w_fm_spin *= 0.25;
    full_weights.w_env_ot *= 0.25;
    full_weights.w_rba *= 0.25;
    full_weights.w_oob = 0.35;
    full_weights.w_stereo = if ctx.is_stereo { 0.15 } else { 0.0 };
    let switch_step = (ctx.lbfgs_steps * 2) / 3;

    let mask = TierParamMask {
        tier,
        is_stereo: ctx.is_stereo,
        opt_acoustic: ctx.opt_acoustic,
    };
    let (mut x, lo, hi) = pack_tier_params(&cand, mask);
    let dim = x.len();
    let n = ctx.target_l.len();
    let mut gl_buf = vec![0.0_f64; n];
    let mut gr_buf = vec![0.0_f64; n];

    let total_steps = ctx.lbfgs_steps + ctx.ste_polish_steps;
    if dim > 0 && total_steps > 0 {
        let template = cand.clone();
        let eval_fwd = |x_vec: &[f64],
                        ste_snap: bool|
         -> Result<(SonaV5ModelF64, Vec<f64>, Vec<f64>), TrainError> {
            let mut m_tmp = template.clone();
            unpack_tier_params(&mut m_tmp, mask, x_vec);
            enforce_lower_tier_lock(&mut m_tmp, ctx.locked_base, tier);
            if ste_snap {
                snap_tier_to_exact_wire(&mut m_tmp, tier)?;
            }
            let fwd = eval_v5_model_forward(&m_tmp, ctx.dry_l, ctx.dry_r, &ctx.eval_cfg)?;
            Ok((m_tmp, fwd.out_l, fwd.out_r))
        };

        let lambda_ro = 2.0e-5_f64;
        let ro_l2_pen = |m_tmp: &SonaV5ModelF64| -> f64 {
            let mut sum = 0.0_f64;
            for s in tier_new_strip_range(tier) {
                for f in 0..24 {
                    let wl = m_tmp.strips[s].w_ro_lr[0][f];
                    sum += wl * wl;
                    if ctx.is_stereo {
                        let wr = m_tmp.strips[s].w_ro_lr[1][f];
                        sum += wr * wr;
                    }
                }
            }
            0.5 * lambda_ro * sum
        };

        let eval_grad_from_fwd = |m_tmp: &SonaV5ModelF64,
                                  out_l: &[f64],
                                  out_r: &[f64],
                                  w_cur: &UattLossWeights,
                                  loss_ev: &mut UattLossEvaluator,
                                  gl: &mut [f64],
                                  gr: &mut [f64]|
         -> Result<(f64, Vec<f64>), TrainError> {
            let bd = loss_ev.eval_and_adjoint(out_l, out_r, w_cur, Some(gl), Some(gr))?;
            let mut bptt =
                eval_v5_model_chunked_bptt(m_tmp, ctx.dry_l, ctx.dry_r, gl, gr, &ctx.eval_cfg)?;
            for s in tier_new_strip_range(tier) {
                for f in 0..24 {
                    bptt.grads.strips[s].w_ro_lr[0][f] += lambda_ro * m_tmp.strips[s].w_ro_lr[0][f];
                    if ctx.is_stereo {
                        bptt.grads.strips[s].w_ro_lr[1][f] +=
                            lambda_ro * m_tmp.strips[s].w_ro_lr[1][f];
                    }
                }
            }
            let grad = pack_tier_grads(m_tmp, &bptt.grads, mask);
            Ok((bd.total + ro_l2_pen(m_tmp), grad))
        };

        let mut opt = EmpiricalFisherLbfgs::new(dim);
        let mut active_w = if switch_step > 0 {
            smooth_weights
        } else {
            full_weights
        };
        let (m0, ol0, or0) = eval_fwd(&x, false)?;
        let (mut cur_loss, mut cur_grad) = eval_grad_from_fwd(
            &m0,
            &ol0,
            &or0,
            &active_w,
            &mut loss_eval,
            &mut gl_buf,
            &mut gr_buf,
        )?;
        let mut best_x = x.clone();
        let mut best_loss = cur_loss;

        for step in 0..total_steps {
            let ste = step >= ctx.lbfgs_steps;
            if step == switch_step && switch_step > 0 {
                unpack_tier_params(&mut cand, mask, &best_x);
                enforce_lower_tier_lock(&mut cand, ctx.locked_base, tier);
                let phi_mid =
                    extract_v5_basis_matrix_1x(&cand, ctx.dry_l, ctx.dry_r, &ctx.eval_cfg)?;
                let _ = solve_alternating_monic_varpro(
                    &mut cand,
                    &phi_mid,
                    StereoTrainingPairs {
                        in_l: ctx.dry_l,
                        in_r: ctx.dry_r,
                        target_l: ctx.target_l,
                        target_r: ctx.target_r,
                    },
                    &ctx.eval_cfg,
                    &vp_cfg,
                    false,
                )?;
                enforce_lower_tier_lock(&mut cand, ctx.locked_base, tier);
                let (x_mid, _, _) = pack_tier_params(&cand, mask);
                active_w = full_weights;
                opt.reset_history();
                let (ms0, ols0, ors0) = eval_fwd(&best_x, ste)?;
                let l0 = loss_eval
                    .eval_and_adjoint(&ols0, &ors0, &active_w, None, None)?
                    .total
                    + ro_l2_pen(&ms0);
                let (msm, olsm, orsm) = eval_fwd(&x_mid, ste)?;
                let lm = loss_eval
                    .eval_and_adjoint(&olsm, &orsm, &active_w, None, None)?
                    .total
                    + ro_l2_pen(&msm);
                let (ms, ols, ors, x_pick) = if lm.is_finite() && lm < l0 {
                    (msm, olsm, orsm, x_mid)
                } else {
                    (ms0, ols0, ors0, best_x.clone())
                };
                let (nl, ng) = eval_grad_from_fwd(
                    &ms,
                    &ols,
                    &ors,
                    &active_w,
                    &mut loss_eval,
                    &mut gl_buf,
                    &mut gr_buf,
                )?;
                x = x_pick.clone();
                best_x = x_pick;
                cur_loss = nl;
                cur_grad = ng;
                best_loss = nl;
            }
            let dir = opt.compute_direction(&cur_grad);
            let mut alpha = if ste { 0.35 } else { 1.0 };
            let mut accepted = false;
            let mut x_next = vec![0.0_f64; dim];
            for _ls in 0..10 {
                for k in 0..dim {
                    x_next[k] = (x[k] + alpha * dir[k]).clamp(lo[k], hi[k]);
                }
                let (m_tr, ol_tr, or_tr) = eval_fwd(&x_next, ste)?;
                let trial = loss_eval
                    .eval_and_adjoint(&ol_tr, &or_tr, &active_w, None, None)?
                    .total
                    + ro_l2_pen(&m_tr);
                if trial.is_finite() && trial < cur_loss {
                    let (new_loss, new_grad) = eval_grad_from_fwd(
                        &m_tr,
                        &ol_tr,
                        &or_tr,
                        &active_w,
                        &mut loss_eval,
                        &mut gl_buf,
                        &mut gr_buf,
                    )?;
                    let s_vec: Vec<f64> = (0..dim).map(|k| x_next[k] - x[k]).collect();
                    let y_vec: Vec<f64> = (0..dim).map(|k| new_grad[k] - cur_grad[k]).collect();
                    opt.record_curvature(s_vec, y_vec);
                    x = x_next;
                    cur_loss = new_loss;
                    cur_grad = new_grad;
                    if cur_loss < best_loss {
                        best_loss = cur_loss;
                        best_x = x.clone();
                    }
                    accepted = true;
                    break;
                }
                alpha *= 0.40;
            }
            if !accepted {
                opt.reset_history();
                unpack_tier_params(&mut cand, mask, &best_x);
                enforce_lower_tier_lock(&mut cand, ctx.locked_base, tier);
                let phi_p = extract_v5_basis_matrix_1x(&cand, ctx.dry_l, ctx.dry_r, &ctx.eval_cfg)?;
                let _ = solve_alternating_monic_varpro(
                    &mut cand,
                    &phi_p,
                    StereoTrainingPairs {
                        in_l: ctx.dry_l,
                        in_r: ctx.dry_r,
                        target_l: ctx.target_l,
                        target_r: ctx.target_r,
                    },
                    &ctx.eval_cfg,
                    &vp_cfg,
                    false,
                )?;
                enforce_lower_tier_lock(&mut cand, ctx.locked_base, tier);
                let (x_proj, _, _) = pack_tier_params(&cand, mask);
                let (m_pr, ol_pr, or_pr) = eval_fwd(&x_proj, ste)?;
                let proj_loss = loss_eval
                    .eval_and_adjoint(&ol_pr, &or_pr, &active_w, None, None)?
                    .total
                    + ro_l2_pen(&m_pr);
                if proj_loss.is_finite() && proj_loss < best_loss {
                    best_loss = proj_loss;
                    best_x = x_proj.clone();
                    x = x_proj;
                    let (nl, ng) = eval_grad_from_fwd(
                        &m_pr,
                        &ol_pr,
                        &or_pr,
                        &active_w,
                        &mut loss_eval,
                        &mut gl_buf,
                        &mut gr_buf,
                    )?;
                    cur_loss = nl;
                    cur_grad = ng;
                } else {
                    break;
                }
            }
        }
        unpack_tier_params(&mut cand, mask, &best_x);
        enforce_lower_tier_lock(&mut cand, ctx.locked_base, tier);
    }

    // 3. Final closed-form VarPro readout lock across BOTH Live 2x and mode-matched Master 4x
    //    bases (`REQ-5.5`), exact wire-snap, and dual-mode JND-monotone selection.
    let cand_fin_m4 = solve_master4x_varpro_readout(
        &cand,
        ctx.locked_base,
        ctx.dry_l,
        ctx.dry_r,
        ctx.target_l,
        ctx.target_r,
        &ctx.eval_cfg,
        &vp_cfg,
    )?;
    let mut cand_vp = cand.clone();
    let phi_fin = extract_v5_basis_matrix_1x(&cand_vp, ctx.dry_l, ctx.dry_r, &ctx.eval_cfg)?;
    let _ = solve_alternating_monic_varpro(
        &mut cand_vp,
        &phi_fin,
        StereoTrainingPairs {
            in_l: ctx.dry_l,
            in_r: ctx.dry_r,
            target_l: ctx.target_l,
            target_r: ctx.target_r,
        },
        &ctx.eval_cfg,
        &vp_cfg,
        false,
    )?;
    enforce_lower_tier_lock(&mut cand_vp, ctx.locked_base, tier);
    snap_tier_to_exact_wire(&mut cand, tier)?;
    snap_tier_to_exact_wire(&mut cand_vp, tier)?;

    let mut raw_models = vec![cand.clone(), cand_vp];
    if let Some(m) = cand_fin_m4 {
        raw_models.push(m);
    }
    if let Some(m) = cand_init_m4 {
        raw_models.push(m);
    }

    let mut candidates = Vec::with_capacity(raw_models.len());
    for m in raw_models {
        let fwd = eval_v5_model_forward(&m, ctx.dry_l, ctx.dry_r, &ctx.eval_cfg)?;
        let s_live = uatt_eval.evaluate(tier, &fwd.out_l, &fwd.out_r, false)?;
        let s_m4 = eval_master4x_aligned_uatt(
            &m,
            tier,
            ctx.dry_l,
            ctx.dry_r,
            ctx.eval_cfg.sample_rate_hz,
            ctx.eval_cfg.oversample_factor,
            ctx.uatt_master,
        );
        candidates.push((m, s_live, s_m4));
    }

    if let Some(prev) = prev_summary {
        let mut best_dual: Option<(SonaV5ModelF64, UattTierSummary, f64)> = None;
        let mut best_live: Option<(SonaV5ModelF64, UattTierSummary, f64)> = None;
        for (m, s, m4) in &candidates {
            if !is_uatt_pair_monotone(prev, s) {
                continue;
            }
            let sc = dual_mode_score(s, m4.as_ref(), ctx.is_stereo);
            let m4_ok = match (prev_master_summary, m4.as_ref()) {
                (Some(pm), Some(cm)) => {
                    is_uatt_pair_monotone(pm, cm)
                        && cm.composite_score(ctx.is_stereo, false)
                            <= pm.composite_score(ctx.is_stereo, false) * 0.995
                }
                _ => true,
            };
            if m4_ok && best_dual.as_ref().is_none_or(|(_, _, bs)| sc < *bs) {
                best_dual = Some((m.clone(), s.clone(), sc));
            }
            if best_live.as_ref().is_none_or(|(_, _, bs)| sc < *bs) {
                best_live = Some((m.clone(), s.clone(), sc));
            }
        }
        if let Some((m, s, _)) = best_dual {
            return Ok((m, s));
        }
        if let Some((m, s, _)) = best_live {
            return Ok((m, s));
        }
        let base_pick = candidates
            .iter()
            .min_by(|(_, sa, ma), (_, sb, mb)| {
                dual_mode_score(sa, ma.as_ref(), ctx.is_stereo).total_cmp(&dual_mode_score(
                    sb,
                    mb.as_ref(),
                    ctx.is_stereo,
                ))
            })
            .map(|(m, _, _)| m)
            .unwrap_or(&cand);
        let new_strips = tier_new_strip_range(tier);
        for gamma in [0.75_f64, 0.50, 0.25] {
            let mut damped = base_pick.clone();
            for s_idx in new_strips.clone() {
                for ch in 0..2 {
                    for f in 0..24 {
                        damped.strips[s_idx].w_ro_lr[ch][f] *= gamma;
                    }
                }
            }
            enforce_lower_tier_lock(&mut damped, ctx.locked_base, tier);
            snap_tier_to_exact_wire(&mut damped, tier)?;
            let fd = eval_v5_model_forward(&damped, ctx.dry_l, ctx.dry_r, &ctx.eval_cfg)?;
            let sd = uatt_eval.evaluate(tier, &fd.out_l, &fd.out_r, false)?;
            if is_uatt_pair_monotone(prev, &sd) {
                return Ok((damped, sd));
            }
        }
    }

    let (best_m, best_s, _) = candidates
        .into_iter()
        .min_by(|(_, sa, ma), (_, sb, mb)| {
            dual_mode_score(sa, ma.as_ref(), ctx.is_stereo).total_cmp(&dual_mode_score(
                sb,
                mb.as_ref(),
                ctx.is_stereo,
            ))
        })
        .expect("non-empty candidates");
    Ok((best_m, best_s))
}

/// Evaluates `K <= 4` residual-seeded candidates in parallel with exact `0-ULP` `1`-thread ==
/// `N`-thread parity via [`deterministic_map_ordered`], returning the best JND-monotone wire-snapped
/// model and summary (or exact zero-delta fallback if no candidate improves monotonically).
#[allow(clippy::too_many_arguments)]
pub(super) fn run_incremental_tier_stage(
    prev_summary: &UattTierSummary,
    prev_master_summary: Option<&UattTierSummary>,
    res_l: &[f64],
    res_r: &[f64],
    ctx: &TierCandidateCtx<'_>,
    uatt_eval: &UattEvaluator,
    num_candidates: usize,
    parallel_cfg: ParallelRunnerConfig,
) -> Result<(SonaV5ModelF64, UattTierSummary), TrainError> {
    let locked_base = ctx.locked_base;
    let tier = ctx.eval_cfg.tier;
    let k_cand = num_candidates.clamp(1, 4);
    let peaks = find_top_erb_residual_peaks(res_l, res_r, ctx.eval_cfg.sample_rate_hz, ctx.warmup);
    let new_strips = tier_new_strip_range(tier);

    // Step-0 exact zero-delta baseline (guaranteed 0.000000 dB / 0-ULP parity with tier t - 1).
    let mut zero_fallback = locked_base.clone();
    zero_init_additive_tier(&mut zero_fallback, tier);
    snap_tier_to_exact_wire(&mut zero_fallback, tier)?;
    let fwd_zero = eval_v5_model_forward(&zero_fallback, ctx.dry_l, ctx.dry_r, &ctx.eval_cfg)?;
    let sum_zero = uatt_eval.evaluate(tier, &fwd_zero.out_l, &fwd_zero.out_r, false)?;
    let m4_zero = eval_master4x_aligned_uatt(
        &zero_fallback,
        tier,
        ctx.dry_l,
        ctx.dry_r,
        ctx.eval_cfg.sample_rate_hz,
        ctx.eval_cfg.oversample_factor,
        ctx.uatt_master,
    );

    let results = deterministic_map_ordered(k_cand, parallel_cfg, |c_idx| {
        let mut cand = zero_fallback.clone();
        for (local_i, s) in new_strips.clone().enumerate() {
            let peak_fc = peaks[(c_idx + local_i) % peaks.len()];
            seed_strip_at_erb_peak(
                &mut cand.strips[s],
                peak_fc,
                c_idx + local_i,
                ctx.eval_cfg.sample_rate_hz,
                true,
            );
            if c_idx == 1 {
                cand.strips[s].stages_l[0] = locked_base.strips[0].stages_l[0];
                cand.strips[s].stages_l[2] = locked_base.strips[0].stages_l[2];
                cand.strips[s].stages_l[4] = locked_base.strips[0].stages_l[4];
            }
        }
        optimize_single_tier_candidate(
            cand,
            ctx,
            uatt_eval,
            Some(prev_summary),
            prev_master_summary,
        )
    })?;

    let mut best_model = zero_fallback;
    let mut best_summary = sum_zero;
    let mut best_score = dual_mode_score(&best_summary, m4_zero.as_ref(), ctx.is_stereo);
    let zero_live_score = best_summary.composite_score(ctx.is_stereo, false);
    for (m, s) in results {
        if !is_uatt_pair_monotone(prev_summary, &s)
            || s.composite_score(ctx.is_stereo, false) + 5.0e-4 > zero_live_score
        {
            continue;
        }
        let m4 = eval_master4x_aligned_uatt(
            &m,
            tier,
            ctx.dry_l,
            ctx.dry_r,
            ctx.eval_cfg.sample_rate_hz,
            ctx.eval_cfg.oversample_factor,
            ctx.uatt_master,
        );
        let m4_ok = match (prev_master_summary, m4.as_ref()) {
            (Some(pm), Some(cm)) => {
                is_uatt_pair_monotone(pm, cm)
                    && cm.composite_score(ctx.is_stereo, false)
                        <= pm.composite_score(ctx.is_stereo, false) * 0.995
            }
            _ => true,
        };
        let sc = dual_mode_score(&s, m4.as_ref(), ctx.is_stereo);
        if m4_ok && sc + 1.0e-6 < best_score {
            best_model = m;
            best_summary = s;
            best_score = sc;
        }
    }
    enforce_lower_tier_lock(&mut best_model, locked_base, tier);
    Ok((best_model, best_summary))
}

#[cfg(test)]
mod tests {
    use core::f64::consts::TAU;

    use crate::perceptual::loss::build_dry_guide_signal;

    use super::*;

    #[test]
    fn test_tier_param_pack_and_grad_match_central_fd_mono_and_stereo() {
        let sr = 48_000.0;
        let n = 512;
        let in_l: Vec<f64> = (0..n)
            .map(|i| {
                let t = (i as f64) / sr;
                0.5 * (TAU * 240.0 * t).sin() + 0.3 * (TAU * 1_100.0 * t).cos()
            })
            .collect();
        let in_r: Vec<f64> = (0..n)
            .map(|i| {
                let t = (i as f64) / sr;
                0.45 * (TAU * 310.0 * t).cos() + 0.25 * (TAU * 1_450.0 * t).sin()
            })
            .collect();
        let target_l: Vec<f64> = in_l.iter().map(|&x| (2.4 * x).tanh() * 0.6).collect();
        let target_r: Vec<f64> = in_r.iter().map(|&x| (2.1 * x).tanh() * 0.55).collect();

        for is_stereo in [false, true] {
            let (dl, dr, tl, tr) = if is_stereo {
                (&in_l, &in_r, &target_l, &target_r)
            } else {
                (&in_l, &in_l, &target_l, &target_l)
            };
            let dry_guide = build_dry_guide_signal(dl, dr, !is_stereo);
            let mut loss_eval = UattLossEvaluator::new(
                &dry_guide,
                tl,
                tr,
                UattLossConfig {
                    sample_rate_hz: sr,
                    warmup: 32,
                    is_stereo,
                    ..UattLossConfig::default()
                },
            )
            .unwrap();
            let weights = UattLossWeights {
                w_phase_lock: 1.0,
                w_ltas_erb: 0.5,
                w_mse: 0.0,
                ..UattLossWeights::zero()
            };

            let mut model = SonaV5ModelF64::new(sr);
            model.oversample_factor = 1;
            model.header_flags = if is_stereo {
                dnam_vm::bin::DNBN_FLAG_STEREO_OUT
            } else {
                dnam_vm::bin::DNBN_FLAG_SINGLE_INPUT
            };
            seed_strip_at_erb_peak(&mut model.strips[0], 600.0, 0, sr, false);
            for c in 0..4 {
                model.strips[0].stages_s[c].wf_mix = [0.15; 4];
                model.strips[0].stages_s[c].lin_mix = [0.25; 4];
            }
            model.strips[0].w_ro_lr[0][12] = 0.35;
            model.strips[0].w_ro_lr[1][12] = if is_stereo { 0.28 } else { 0.35 };
            model.g_di_lr = [0.25, if is_stereo { 0.20 } else { 0.25 }];

            let eval_cfg = SonaV5EvalConfig {
                tier: Tier::Lite,
                sample_rate_hz: sr,
                oversample_factor: 1,
                ..SonaV5EvalConfig::default()
            };
            let mask = TierParamMask {
                tier: Tier::Lite,
                is_stereo,
                opt_acoustic: false,
            };
            let (x, _, _) = pack_tier_params(&model, mask);
            let fwd = eval_v5_model_forward(&model, dl, dr, &eval_cfg).unwrap();
            let mut gl = vec![0.0_f64; n];
            let mut gr = vec![0.0_f64; n];
            let _ = loss_eval
                .eval_and_adjoint(
                    &fwd.out_l,
                    &fwd.out_r,
                    &weights,
                    Some(&mut gl),
                    Some(&mut gr),
                )
                .unwrap();
            let bptt = eval_v5_model_chunked_bptt(&model, dl, dr, &gl, &gr, &eval_cfg).unwrap();
            let grad = pack_tier_grads(&model, &bptt.grads, mask);
            assert_eq!(grad.len(), x.len());

            let eps = 1.0e-6;
            let mut max_rel = 0.0_f64;
            let mut worst_idx = 0_usize;
            let mut worst_pair = (0.0, 0.0);
            for k in (0..x.len()).step_by(7) {
                let mut xp = x.clone();
                let mut xm = x.clone();
                xp[k] += eps;
                xm[k] -= eps;
                let mut mp = model.clone();
                let mut mm = model.clone();
                unpack_tier_params(&mut mp, mask, &xp);
                unpack_tier_params(&mut mm, mask, &xm);
                let fp = eval_v5_model_forward(&mp, dl, dr, &eval_cfg).unwrap();
                let fm = eval_v5_model_forward(&mm, dl, dr, &eval_cfg).unwrap();
                let lp = loss_eval
                    .eval_and_adjoint(&fp.out_l, &fp.out_r, &weights, None, None)
                    .unwrap()
                    .total;
                let lm = loss_eval
                    .eval_and_adjoint(&fm.out_l, &fm.out_r, &weights, None, None)
                    .unwrap()
                    .total;
                let fd = (lp - lm) / (2.0 * eps);
                let rel = (grad[k] - fd).abs() / fd.abs().max(grad[k].abs()).max(1.0e-7);
                if rel > max_rel {
                    max_rel = rel;
                    worst_idx = k;
                    worst_pair = (grad[k], fd);
                }
            }
            assert!(
                max_rel < 1.0e-4,
                "is_stereo={is_stereo}: grad mismatch at idx={worst_idx} analytic={:.6e} fd={:.6e} rel={max_rel:.3e}",
                worst_pair.0,
                worst_pair.1
            );
        }
    }
}
