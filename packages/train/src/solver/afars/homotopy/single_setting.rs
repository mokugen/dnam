//! Single-setting `P = 0` natural-coordinate optimizer (`8-Domain UATT`, `w_mse == 0.0`),
//! closed-form `8 x 8` `VarPro` `z_head[0..8]` readout projection, nullspace-projected proximal
//! gauge anchoring, and rank-`<= 8` Gauss-Newton pullback factor construction (`ADR-0030`).

use dnam_kernels::{
    MAX_DYN_D_B_DYN, MAX_DYN_D_BETA, MAX_DYN_D_W_P, MAX_LTV_OCT_WEIGHT, MAX_LTV_TPT_K_BASE,
    MAX_LTV_TPT_W_K, MAX_SHAPE_S_G_EVEN, OP_N_PRE_MAX_BETA_Q, OP_N_PRE_V4_MAX_ZOH_HOLD_DEPTH,
    SONA_V5_MAX_STRIPS,
};
use dnam_vm::bin::{
    AFARS_MAX_TARGETS, AFARS_Z_HEAD_DIM, AfarsTargetId, AfarsTargetKind, OpTQuadParam,
    PooledQParam, ReflTapParam, StripDParam, StripLParam, StripSParam,
};

use crate::error::TrainError;
use crate::perceptual::loss::{
    UattLossConfig, UattLossEvaluator, UattLossWeights, build_dry_guide_signal,
};
use crate::solver::eval::{
    SonaV5CarryState, SonaV5EvalConfig, SonaV5ForwardOutput,
    eval_v5_model_chunked_bptt_carrying_state, eval_v5_model_forward_carrying_state,
};
use crate::solver::model::SonaV5ModelF64;

use super::super::ctrl_latch::{
    AppliedAfarsModelF64, apply_afars_targets_to_model_f64, pullback_afars_targets_f64,
};
use super::super::gras_capsule::GRAS_MAX_RANK;
use super::super::stem::AfarsControlStem;
use super::z_head_varpro::project_z_head_varpro_closed_form;
use super::{AfarsHomotopyConfig, PerSettingSolveResult};

const MAX_Z_HEAD_ABS_F64: f64 = 15.5;
const MIN_STEP_SCALE: f64 = 1.0e-4;
const MAX_STEP_NORM: f64 = 4.0;
const LBFGS_HISTORY: usize = 10;

/// Returns physical trust-region delta bounds `(min_delta, max_delta)` for one [`AfarsTargetKind`].
#[must_use]
pub fn afars_target_trust_bounds(kind: AfarsTargetKind) -> (f64, f64) {
    match kind {
        AfarsTargetKind::StripL { param, .. } => match param {
            StripLParam::Log2Fc => (-3.5, 3.5),
            StripLParam::K => (
                -f64::from(MAX_LTV_TPT_K_BASE),
                f64::from(MAX_LTV_TPT_K_BASE),
            ),
            StripLParam::CLp | StripLParam::CBp | StripLParam::CU => (-8.0, 8.0),
            StripLParam::EnvWG | StripLParam::PWG => (
                -f64::from(MAX_LTV_OCT_WEIGHT),
                f64::from(MAX_LTV_OCT_WEIGHT),
            ),
            StripLParam::EnvWK => (-f64::from(MAX_LTV_TPT_W_K), f64::from(MAX_LTV_TPT_W_K)),
        },
        AfarsTargetKind::StripS { param, .. } => match param {
            StripSParam::Log2Drive => (-3.0, 3.0),
            StripSParam::GEven => (
                -f64::from(MAX_SHAPE_S_G_EVEN),
                f64::from(MAX_SHAPE_S_G_EVEN),
            ),
            StripSParam::WfMix | StripSParam::LinMix => (-1.0, 1.0),
        },
        AfarsTargetKind::StripD { param, .. } => match param {
            StripDParam::Log2TauAtk | StripDParam::Log2TauRel => (-3.5, 3.5),
            StripDParam::VcaThreshold | StripDParam::VcaBMakeup => (-6.0, 6.0),
            StripDParam::VcaSlope => (-3.5, 3.5),
            StripDParam::BDyn => (-f64::from(MAX_DYN_D_B_DYN), f64::from(MAX_DYN_D_B_DYN)),
            StripDParam::WP => (-f64::from(MAX_DYN_D_W_P), f64::from(MAX_DYN_D_W_P)),
            StripDParam::BetaSigned | StripDParam::BetaRect => {
                (-f64::from(MAX_DYN_D_BETA), f64::from(MAX_DYN_D_BETA))
            }
            StripDParam::StereoLink => (-1.0, 1.0),
        },
        AfarsTargetKind::StripLog2Gain { .. }
        | AfarsTargetKind::GlobalReflGainMod
        | AfarsTargetKind::ReflBankGain { .. }
        | AfarsTargetKind::Slot31 { .. }
        | AfarsTargetKind::PooledPPhasorRateOct
        | AfarsTargetKind::D0SenseVcaLogBias => (-3.0, 3.0),
        AfarsTargetKind::OpTQuad { param, .. } => match param {
            OpTQuadParam::DelayOct | OpTQuadParam::InputGainOct | OpTQuadParam::LfoDepthOct => {
                (-2.5, 2.5)
            }
            OpTQuadParam::DelaySamp => (-512.0, 512.0),
            OpTQuadParam::GLoop | OpTQuadParam::FbPsi | OpTQuadParam::AllpassG => (-0.95, 0.95),
            OpTQuadParam::WetScale => (-2.0, 2.0),
            OpTQuadParam::DampPole => (-0.95, 0.95),
            OpTQuadParam::FreezeMix => (-1.0, 1.0),
            OpTQuadParam::LfoRateHz => (-8.0, 8.0),
            OpTQuadParam::WindowDepth => (-0.5, 0.5),
            OpTQuadParam::RampRateHz | OpTQuadParam::RampSpanOct => (-4.0, 4.0),
            OpTQuadParam::MTap(_) => (-2.0, 2.0),
        },
        AfarsTargetKind::PooledQ { param } => match param {
            PooledQParam::GammaBc => (-2.0, 2.0),
            PooledQParam::ZohHoldDepth => (
                -f64::from(OP_N_PRE_V4_MAX_ZOH_HOLD_DEPTH),
                f64::from(OP_N_PRE_V4_MAX_ZOH_HOLD_DEPTH),
            ),
            PooledQParam::BetaQ => (
                -f64::from(OP_N_PRE_MAX_BETA_Q),
                f64::from(OP_N_PRE_MAX_BETA_Q),
            ),
        },
        AfarsTargetKind::GDi { .. } => (-4.0, 4.0),
        AfarsTargetKind::ReflTap { param, .. } => match param {
            ReflTapParam::GainL | ReflTapParam::GainR => (-2.0, 2.0),
            ReflTapParam::DampLog2Fc => (-3.0, 3.0),
        },
        AfarsTargetKind::LfoRateDelta { .. } => (-8.0, 8.0),
        AfarsTargetKind::LfoSkewDelta { .. } => (-1.0, 1.0),
        AfarsTargetKind::DynGateCh { .. } => (-2.0, 2.0),
        AfarsTargetKind::GlobalHighwayIntertier
        | AfarsTargetKind::GlobalHighwayVtReturn
        | AfarsTargetKind::StripHighwayIntertier { .. }
        | AfarsTargetKind::StripHighwayVtReturn { .. } => (-2.5, 2.5),
    }
}

struct DampedZHeadResult {
    z_head: [f64; AFARS_Z_HEAD_DIM],
    applied: AppliedAfarsModelF64,
    fwd: SonaV5ForwardOutput,
    carry: SonaV5CarryState,
    uatt_total: f64,
}

/// Evaluates closed-form `z_head` `VarPro` projection with damped backtracking
/// (`alpha in [1.0, 0.5, 0.25, 0.125]`) toward `z_vp` under `UATT`, returning the refreshed
/// precision vector and the best strictly improving candidate (or `alpha = 1.0` within `1.5%`
/// slack when `allow_dual_mode_slack` locks terminal `Live 2x <-> Master 4x` parity).
#[allow(clippy::too_many_arguments)]
fn try_damped_z_head_varpro_update(
    board_model: &SonaV5ModelF64,
    base_eval_cfg: &SonaV5EvalConfig,
    target_kinds: &[AfarsTargetKind],
    theta: &[f64],
    cur_z_head: &[f64; AFARS_Z_HEAD_DIM],
    baseline_uatt: f64,
    dry_l: &[f64],
    dry_r: &[f64],
    tgt_l: &[f64],
    tgt_r: &[f64],
    warmup: usize,
    carry_in: Option<&SonaV5CarryState>,
    uatt_eval: &mut UattLossEvaluator,
    uatt_weights: &UattLossWeights,
    allow_dual_mode_slack: bool,
) -> ([f32; AFARS_Z_HEAD_DIM], Option<DampedZHeadResult>) {
    let app_z0 = apply_afars_targets_to_model_f64(
        board_model,
        base_eval_cfg,
        target_kinds,
        theta,
        &[0.0; AFARS_Z_HEAD_DIM],
    );
    let (z_vp, prec_vp) =
        project_z_head_varpro_closed_form(&app_z0, dry_l, dry_r, tgt_l, tgt_r, warmup, cur_z_head);
    let mut best_loss = baseline_uatt;
    let mut best: Option<DampedZHeadResult> = None;
    for alpha in [1.0_f64, 0.5, 0.25, 0.125] {
        let mut z_cand = [0.0_f64; AFARS_Z_HEAD_DIM];
        for k in 0..AFARS_Z_HEAD_DIM {
            z_cand[k] = ((1.0 - alpha) * cur_z_head[k] + alpha * z_vp[k])
                .clamp(-MAX_Z_HEAD_ABS_F64, MAX_Z_HEAD_ABS_F64);
        }
        let cand_applied = apply_afars_targets_to_model_f64(
            board_model,
            base_eval_cfg,
            target_kinds,
            theta,
            &z_cand,
        );
        let Ok((cand_fwd, cand_carry)) = eval_v5_model_forward_carrying_state(
            &cand_applied.model,
            dry_l,
            dry_r,
            &cand_applied.eval_cfg,
            carry_in,
        ) else {
            continue;
        };
        let Ok(cand_bd) =
            uatt_eval.eval_and_adjoint(&cand_fwd.out_l, &cand_fwd.out_r, uatt_weights, None, None)
        else {
            continue;
        };
        if !cand_bd.total.is_finite() {
            continue;
        }
        if allow_dual_mode_slack && alpha == 1.0 && cand_bd.total <= baseline_uatt * 1.015 {
            return (
                prec_vp,
                Some(DampedZHeadResult {
                    z_head: z_cand,
                    applied: cand_applied,
                    fwd: cand_fwd,
                    carry: cand_carry,
                    uatt_total: cand_bd.total,
                }),
            );
        }
        if cand_bd.total < best_loss {
            best_loss = cand_bd.total;
            best = Some(DampedZHeadResult {
                z_head: z_cand,
                applied: cand_applied,
                fwd: cand_fwd,
                carry: cand_carry,
                uatt_total: cand_bd.total,
            });
            if alpha == 1.0 && cand_bd.total < baseline_uatt * 0.85 {
                break;
            }
        }
    }
    (prec_vp, best)
}

fn project_nullspace(v: &[f64], q_basis: &[Vec<f64>]) -> Vec<f64> {
    let mut out = v.to_vec();
    for q in q_basis {
        let dot: f64 = out.iter().zip(q).map(|(&a, &b)| a * b).sum();
        for (o, &qi) in out.iter_mut().zip(q) {
            *o -= dot * qi;
        }
    }
    out
}

fn push_orthonormal_dir(q_basis: &mut Vec<Vec<f64>>, vec: &[f64], max_rank: usize) {
    if q_basis.len() >= max_rank || vec.is_empty() {
        return;
    }
    let mut w = project_nullspace(vec, q_basis);
    let norm = w.iter().map(|&x| x * x).sum::<f64>().sqrt();
    if norm > 1.0e-8 && norm.is_finite() {
        for x in &mut w {
            *x /= norm;
        }
        q_basis.push(w);
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn build_uatt_pullback_factors(
    board_model: &SonaV5ModelF64,
    applied: &AppliedAfarsModelF64,
    dry_l: &[f64],
    dry_r: &[f64],
    out_l: &[f64],
    out_r: &[f64],
    uatt_eval: &mut UattLossEvaluator,
    base_weights: &UattLossWeights,
    target_kinds: &[AfarsTargetKind],
    theta: &[f64],
    carry_in: Option<&SonaV5CarryState>,
    secant_rows: &[Vec<f32>],
) -> (Vec<f64>, Vec<Vec<f32>>) {
    let n_coords = target_kinds.len();
    let n = dry_l.len().min(dry_r.len());
    let mut hess_diag = vec![1.0e-4_f64; n_coords];
    let mut b_rows: Vec<Vec<f32>> = Vec::with_capacity(GRAS_MAX_RANK);

    let domain_groups: [UattLossWeights; 2] = [
        UattLossWeights {
            w_ltas_erb: base_weights.w_ltas_erb,
            w_harm_fine: base_weights.w_harm_fine,
            w_skew_5view: base_weights.w_skew_5view,
            w_rba: base_weights.w_rba,
            ..UattLossWeights::zero()
        },
        UattLossWeights {
            w_phase_lock: base_weights.w_phase_lock,
            w_oob: base_weights.w_oob,
            w_dyn_env: base_weights.w_dyn_env,
            w_env_ot: base_weights.w_env_ot,
            w_mod_am: base_weights.w_mod_am,
            w_fm_spin: base_weights.w_fm_spin,
            w_stereo: base_weights.w_stereo,
            ..UattLossWeights::zero()
        },
    ];

    let mut adj_l = vec![0.0_f64; n];
    let mut adj_r = vec![0.0_f64; n];
    for grp_w in &domain_groups {
        if b_rows.len() >= GRAS_MAX_RANK {
            break;
        }
        adj_l.fill(0.0);
        adj_r.fill(0.0);
        let Ok(bd) =
            uatt_eval.eval_and_adjoint(out_l, out_r, grp_w, Some(&mut adj_l), Some(&mut adj_r))
        else {
            continue;
        };
        if !bd.total.is_finite() || bd.total <= 1.0e-12 {
            continue;
        }
        let Ok((bptt, _)) = eval_v5_model_chunked_bptt_carrying_state(
            &applied.model,
            dry_l,
            dry_r,
            &adj_l,
            &adj_r,
            &applied.eval_cfg,
            carry_in,
        ) else {
            continue;
        };
        let (g_theta, _) =
            pullback_afars_targets_f64(board_model, applied, &bptt.grads, target_kinds, theta);
        let inv_scale = 1.0 / (2.0 * bd.total).sqrt().max(1.0e-6);
        let mut row = vec![0.0_f32; n_coords];
        let mut row_norm_sq = 0.0_f64;
        for i in 0..n_coords {
            let v = (g_theta[i] * inv_scale).clamp(-1.0e4, 1.0e4);
            let vf = if v.is_finite() { v } else { 0.0 };
            row[i] = vf as f32;
            row_norm_sq += vf * vf;
            hess_diag[i] += vf * vf;
        }
        if row_norm_sq > 1.0e-10 {
            b_rows.push(row);
        }
    }

    for srow in secant_rows {
        if b_rows.len() >= GRAS_MAX_RANK {
            break;
        }
        if srow.len() == n_coords {
            for (h, &v) in hess_diag.iter_mut().zip(srow) {
                *h += f64::from(v) * f64::from(v);
            }
            b_rows.push(srow.clone());
        }
    }

    (hess_diag, b_rows)
}

/// Solves one control setting on frozen `Theta_board` directly against `8-Domain UATT`
/// (`w_mse == 0.0`) with optional warm-state carry, returning both the converged
/// [`PerSettingSolveResult`] and the post-window [`SonaV5CarryState`].
#[allow(clippy::too_many_arguments)]
pub fn solve_single_setting_with_carry(
    board_model: &SonaV5ModelF64,
    stem: &AfarsControlStem<'_>,
    target_ids: &[AfarsTargetId],
    target_kinds: &[AfarsTargetKind],
    theta_pred: &[f64],
    z_head_pred: &[f64; AFARS_Z_HEAD_DIM],
    carry_in: Option<SonaV5CarryState>,
    is_switch_flip: bool,
    cfg: &AfarsHomotopyConfig,
) -> Result<(PerSettingSolveResult, SonaV5CarryState), TrainError> {
    let n_coords = target_ids
        .len()
        .min(target_kinds.len())
        .min(AFARS_MAX_TARGETS);
    let n_full = stem.aligned_len();
    let n = if cfg.max_eval_frames > 0 && !stem.is_sweep {
        n_full.min(cfg.max_eval_frames)
    } else {
        n_full
    };
    if n < 128 {
        return Err(TrainError::InvalidDimensions {
            context: "afars.homotopy.stem_frames",
            expected: 128,
            actual: n,
        });
    }

    let dry_l = &stem.dry_l[..n];
    let dry_r = &stem.dry_r[..n];
    let tgt_l = &stem.target_l[..n];
    let tgt_r = &stem.target_r[..n];

    let mut uatt_weights = cfg.uatt_weights;
    uatt_weights.w_mse = 0.0;
    let warmup = cfg.warmup_frames.min(n.saturating_sub(64));
    let dry_guide = build_dry_guide_signal(dry_l, dry_r, !cfg.is_stereo);
    let mut uatt_eval = UattLossEvaluator::new(
        &dry_guide,
        tgt_l,
        tgt_r,
        UattLossConfig {
            sample_rate_hz: cfg.sample_rate_hz,
            warmup,
            is_stereo: cfg.is_stereo,
            weights: uatt_weights,
            ..UattLossConfig::default()
        },
    )?;

    let base_eval_cfg = SonaV5EvalConfig {
        tier: cfg.tier,
        sample_rate_hz: cfg.sample_rate_hz,
        oversample_factor: cfg.oversample_factor.max(1),
        ..SonaV5EvalConfig::default()
    };

    let bounds: Vec<(f64, f64)> = target_kinds[..n_coords]
        .iter()
        .map(|&k| afars_target_trust_bounds(k))
        .collect();
    let mut theta = vec![0.0_f64; n_coords];
    let mut anchor = vec![0.0_f64; n_coords];
    for i in 0..n_coords {
        let p = theta_pred.get(i).copied().unwrap_or(0.0);
        let clamped = if p.is_finite() {
            p.clamp(bounds[i].0, bounds[i].1)
        } else {
            0.0
        };
        theta[i] = clamped;
        anchor[i] = clamped;
    }

    let lock_z_head_zero = n_coords > 0
        && target_kinds[..n_coords]
            .iter()
            .all(|k| matches!(k, AfarsTargetKind::Slot31 { .. }));
    let mut z_head = if lock_z_head_zero {
        [0.0; AFARS_Z_HEAD_DIM]
    } else {
        *z_head_pred
    };
    let mut z_head_prec = [1.0_f32; AFARS_Z_HEAD_DIM];
    if !lock_z_head_zero {
        let app_pred = apply_afars_targets_to_model_f64(
            board_model,
            &base_eval_cfg,
            &target_kinds[..n_coords],
            &theta,
            &z_head,
        );
        let l_pred = eval_v5_model_forward_carrying_state(
            &app_pred.model,
            dry_l,
            dry_r,
            &app_pred.eval_cfg,
            carry_in.as_ref(),
        )
        .ok()
        .and_then(|(f, _)| {
            uatt_eval
                .eval_and_adjoint(&f.out_l, &f.out_r, &uatt_weights, None, None)
                .ok()
        })
        .map_or(f64::INFINITY, |b| b.total);
        let (prec0, damped0) = try_damped_z_head_varpro_update(
            board_model,
            &base_eval_cfg,
            &target_kinds[..n_coords],
            &theta,
            &z_head,
            l_pred,
            dry_l,
            dry_r,
            tgt_l,
            tgt_r,
            warmup,
            carry_in.as_ref(),
            &mut uatt_eval,
            &uatt_weights,
            false,
        );
        z_head_prec = prec0;
        if let Some(upd) = damped0 {
            z_head = upd.z_head;
        }
    }

    let mut adj_l = vec![0.0_f64; n];
    let mut adj_r = vec![0.0_f64; n];
    let mut q_basis: Vec<Vec<f64>> = Vec::with_capacity(GRAS_MAX_RANK);
    let mut secant_rows: Vec<Vec<f32>> = Vec::with_capacity(6);
    let dim_all = n_coords + AFARS_Z_HEAD_DIM;
    let mut lbfgs_s: Vec<Vec<f64>> = Vec::with_capacity(LBFGS_HISTORY);
    let mut lbfgs_y: Vec<Vec<f64>> = Vec::with_capacity(LBFGS_HISTORY);
    let mut lbfgs_rho: Vec<f64> = Vec::with_capacity(LBFGS_HISTORY);
    let mut prev_x: Option<Vec<f64>> = None;
    let mut prev_g: Option<Vec<f64>> = None;

    let mut applied = apply_afars_targets_to_model_f64(
        board_model,
        &base_eval_cfg,
        &target_kinds[..n_coords],
        &theta,
        &z_head,
    );
    let (mut fwd, mut final_carry) = eval_v5_model_forward_carrying_state(
        &applied.model,
        dry_l,
        dry_r,
        &applied.eval_cfg,
        carry_in.as_ref(),
    )?;
    let mut bd = uatt_eval.eval_and_adjoint(
        &fwd.out_l,
        &fwd.out_r,
        &uatt_weights,
        Some(&mut adj_l),
        Some(&mut adj_r),
    )?;
    let mut best_uatt = bd.total;

    for iter in 0..cfg.max_iters_per_setting {
        let (bptt, _) = eval_v5_model_chunked_bptt_carrying_state(
            &applied.model,
            dry_l,
            dry_r,
            &adj_l,
            &adj_r,
            &applied.eval_cfg,
            carry_in.as_ref(),
        )?;
        let (mut g_theta, mut g_z) = pullback_afars_targets_f64(
            board_model,
            &applied,
            &bptt.grads,
            &target_kinds[..n_coords],
            &theta,
        );
        if lock_z_head_zero {
            g_z = [0.0; AFARS_Z_HEAD_DIM];
        }

        push_orthonormal_dir(&mut q_basis, &g_theta, GRAS_MAX_RANK);
        if cfg.proximal_lambda > 0.0 && n_coords > 0 {
            let diff: Vec<f64> = theta.iter().zip(&anchor).map(|(&t, &a)| t - a).collect();
            let null_diff = project_nullspace(&diff, &q_basis);
            for i in 0..n_coords {
                g_theta[i] += cfg.proximal_lambda * null_diff[i];
            }
        }

        let mut cur_x = Vec::with_capacity(dim_all);
        cur_x.extend_from_slice(&theta);
        cur_x.extend_from_slice(&z_head);
        let mut cur_g = Vec::with_capacity(dim_all);
        cur_g.extend_from_slice(&g_theta);
        cur_g.extend_from_slice(&g_z);

        let g_norm: f64 = cur_g.iter().map(|&g| g * g).sum::<f64>().sqrt();
        if !g_norm.is_finite() || g_norm < 1.0e-7 {
            break;
        }

        if let (Some(px), Some(pg)) = (&prev_x, &prev_g) {
            let s_vec: Vec<f64> = cur_x.iter().zip(px).map(|(&a, &b)| a - b).collect();
            let y_vec: Vec<f64> = cur_g.iter().zip(pg).map(|(&a, &b)| a - b).collect();
            let sy: f64 = s_vec.iter().zip(&y_vec).map(|(&a, &b)| a * b).sum();
            let yy: f64 = y_vec.iter().map(|&v| v * v).sum();
            if sy > 1.0e-12 && yy > 1.0e-16 {
                if lbfgs_s.len() >= LBFGS_HISTORY {
                    lbfgs_s.remove(0);
                    lbfgs_y.remove(0);
                    lbfgs_rho.remove(0);
                }
                if secant_rows.len() < 6 && n_coords > 0 {
                    let inv_root_sy = 1.0 / sy.sqrt();
                    let row: Vec<f32> = (0..n_coords)
                        .map(|i| (y_vec[i] * inv_root_sy).clamp(-1.0e4, 1.0e4) as f32)
                        .collect();
                    secant_rows.push(row);
                }
                lbfgs_s.push(s_vec);
                lbfgs_y.push(y_vec);
                lbfgs_rho.push(1.0 / sy);
            }
        }

        let build_steepest_dir = |grad: &[f64]| -> Vec<f64> {
            let mut max_g_span = 1.0e-12_f64;
            for (i, &g) in grad.iter().enumerate() {
                let sp = if i < n_coords {
                    0.25 * (bounds[i].1 - bounds[i].0).abs().clamp(0.25, 2.0)
                } else {
                    let pr = f64::from(z_head_prec[(i - n_coords).min(AFARS_Z_HEAD_DIM - 1)]);
                    0.5 / (1.0 + pr).sqrt()
                };
                max_g_span = max_g_span.max(g.abs() * sp);
            }
            let scale = (0.35 / max_g_span).min(2.0);
            grad.iter()
                .enumerate()
                .map(|(i, &g)| {
                    let sp = if i < n_coords {
                        0.25 * (bounds[i].1 - bounds[i].0).abs().clamp(0.25, 2.0)
                    } else {
                        let pr = f64::from(z_head_prec[(i - n_coords).min(AFARS_Z_HEAD_DIM - 1)]);
                        0.5 / (1.0 + pr).sqrt()
                    };
                    -scale * sp * sp * g
                })
                .collect()
        };

        // L-BFGS two-loop search direction with trust-normalized steepest descent on iter 0.
        let mut dir = if lbfgs_s.is_empty() {
            build_steepest_dir(&cur_g)
        } else {
            let mut q = cur_g.clone();
            let m = lbfgs_s.len();
            let mut alphas = vec![0.0_f64; m];
            for k in (0..m).rev() {
                let a = lbfgs_rho[k]
                    * lbfgs_s[k]
                        .iter()
                        .zip(&q)
                        .map(|(&s, &qv)| s * qv)
                        .sum::<f64>();
                alphas[k] = a;
                for (qv, &yv) in q.iter_mut().zip(&lbfgs_y[k]) {
                    *qv -= a * yv;
                }
            }
            let last_sy: f64 = 1.0 / lbfgs_rho[m - 1];
            let last_yy: f64 = lbfgs_y[m - 1]
                .iter()
                .map(|&v| v * v)
                .sum::<f64>()
                .max(1.0e-12);
            let gamma = (last_sy / last_yy).clamp(1.0e-3, 64.0);
            let mut r: Vec<f64> = q.iter().map(|&qv| gamma * qv).collect();
            for k in 0..m {
                let beta = lbfgs_rho[k]
                    * lbfgs_y[k]
                        .iter()
                        .zip(&r)
                        .map(|(&yv, &rv)| yv * rv)
                        .sum::<f64>();
                let diff = alphas[k] - beta;
                for (rv, &sv) in r.iter_mut().zip(&lbfgs_s[k]) {
                    *rv += sv * diff;
                }
            }
            r.into_iter().map(|v| -v).collect::<Vec<f64>>()
        };

        let dg: f64 = dir.iter().zip(&cur_g).map(|(&d, &g)| d * g).sum();
        if !dg.is_finite() || dg >= 0.0 {
            lbfgs_s.clear();
            lbfgs_y.clear();
            lbfgs_rho.clear();
            dir = build_steepest_dir(&cur_g);
        }
        let d_norm: f64 = dir.iter().map(|&d| d * d).sum::<f64>().sqrt();
        if d_norm > MAX_STEP_NORM && d_norm.is_finite() {
            let sc = MAX_STEP_NORM / d_norm;
            for d in &mut dir {
                *d *= sc;
            }
        }

        let mut accepted = false;
        let had_lbfgs = !lbfgs_s.is_empty();
        'search: for attempt in 0..=usize::from(had_lbfgs) {
            if attempt == 1 {
                lbfgs_s.clear();
                lbfgs_y.clear();
                lbfgs_rho.clear();
                dir = build_steepest_dir(&cur_g);
            }
            let mut alpha = 1.0_f64;
            for _bt in 0..8 {
                let mut cand_theta = vec![0.0_f64; n_coords];
                for i in 0..n_coords {
                    cand_theta[i] = (theta[i] + alpha * dir[i]).clamp(bounds[i].0, bounds[i].1);
                }
                let mut cand_z = [0.0_f64; AFARS_Z_HEAD_DIM];
                if !lock_z_head_zero {
                    for k in 0..AFARS_Z_HEAD_DIM {
                        cand_z[k] = (z_head[k] + alpha * dir[n_coords + k])
                            .clamp(-MAX_Z_HEAD_ABS_F64, MAX_Z_HEAD_ABS_F64);
                    }
                }
                let cand_applied = apply_afars_targets_to_model_f64(
                    board_model,
                    &base_eval_cfg,
                    &target_kinds[..n_coords],
                    &cand_theta,
                    &cand_z,
                );
                let (cand_fwd, cand_carry) = eval_v5_model_forward_carrying_state(
                    &cand_applied.model,
                    dry_l,
                    dry_r,
                    &cand_applied.eval_cfg,
                    carry_in.as_ref(),
                )?;
                let mut cand_adj_l = vec![0.0_f64; n];
                let mut cand_adj_r = vec![0.0_f64; n];
                let cand_bd = uatt_eval.eval_and_adjoint(
                    &cand_fwd.out_l,
                    &cand_fwd.out_r,
                    &uatt_weights,
                    Some(&mut cand_adj_l),
                    Some(&mut cand_adj_r),
                )?;
                if cand_bd.total.is_finite() && cand_bd.total < best_uatt {
                    prev_x = Some(cur_x);
                    prev_g = Some(cur_g);
                    theta = cand_theta;
                    z_head = cand_z;
                    applied = cand_applied;
                    fwd = cand_fwd;
                    final_carry = cand_carry;
                    adj_l = cand_adj_l;
                    adj_r = cand_adj_r;
                    bd = cand_bd;
                    best_uatt = bd.total;
                    accepted = true;
                    break 'search;
                }
                alpha *= 0.35;
                if alpha < MIN_STEP_SCALE * 0.1 {
                    break;
                }
            }
        }
        if !accepted {
            break;
        }
        if !lock_z_head_zero && iter + 1 == cfg.max_iters_per_setting / 2 {
            let (prec_vp, damped_mid) = try_damped_z_head_varpro_update(
                board_model,
                &base_eval_cfg,
                &target_kinds[..n_coords],
                &theta,
                &z_head,
                best_uatt,
                dry_l,
                dry_r,
                tgt_l,
                tgt_r,
                warmup,
                carry_in.as_ref(),
                &mut uatt_eval,
                &uatt_weights,
                false,
            );
            z_head_prec = prec_vp;
            if let Some(upd) = damped_mid {
                let mut cand_adj_l = vec![0.0_f64; n];
                let mut cand_adj_r = vec![0.0_f64; n];
                if uatt_eval
                    .eval_and_adjoint(
                        &upd.fwd.out_l,
                        &upd.fwd.out_r,
                        &uatt_weights,
                        Some(&mut cand_adj_l),
                        Some(&mut cand_adj_r),
                    )
                    .is_ok()
                {
                    z_head = upd.z_head;
                    applied = upd.applied;
                    fwd = upd.fwd;
                    final_carry = upd.carry;
                    adj_l = cand_adj_l;
                    adj_r = cand_adj_r;
                    best_uatt = upd.uatt_total;
                    lbfgs_s.clear();
                    lbfgs_y.clear();
                    lbfgs_rho.clear();
                    prev_x = None;
                    prev_g = None;
                }
            }
        }
    }

    // End-of-solve damped `z_head` VarPro refresh (using dual-mode `0.25 * Live 2x + 0.75 *
    // Master 4x` normal equations at `sr <= 96 kHz` so `Pro@Master4x` stays aligned with
    // `Full@Live2x`, `REQ-5.5`, while backtracking strictly under `UATT`).
    if !lock_z_head_zero {
        let dual_mode_slack = cfg.oversample_factor >= 2 && cfg.sample_rate_hz <= 100_000.0;
        let (prec_vp, damped_end) = try_damped_z_head_varpro_update(
            board_model,
            &base_eval_cfg,
            &target_kinds[..n_coords],
            &theta,
            &z_head,
            best_uatt,
            dry_l,
            dry_r,
            tgt_l,
            tgt_r,
            warmup,
            carry_in.as_ref(),
            &mut uatt_eval,
            &uatt_weights,
            dual_mode_slack,
        );
        if let Some(upd) = damped_end {
            z_head = upd.z_head;
            z_head_prec = prec_vp;
            applied = upd.applied;
            fwd = upd.fwd;
            final_carry = upd.carry;
            best_uatt = upd.uatt_total;
        }
    }

    let (hess_diag, pullback_b_rows) = build_uatt_pullback_factors(
        board_model,
        &applied,
        dry_l,
        dry_r,
        &fwd.out_l,
        &fwd.out_r,
        &mut uatt_eval,
        &uatt_weights,
        &target_kinds[..n_coords],
        &theta,
        carry_in.as_ref(),
        &secant_rows,
    );

    let mut z_head_hat_per_strip = [[0.0_f32; AFARS_Z_HEAD_DIM]; SONA_V5_MAX_STRIPS];
    let mut z_head_prec_all = [[0.0_f32; AFARS_Z_HEAD_DIM]; SONA_V5_MAX_STRIPS];
    for k in 0..AFARS_Z_HEAD_DIM {
        z_head_hat_per_strip[0][k] = z_head[k] as f32;
        z_head_prec_all[0][k] = z_head_prec[k].max(1.0e-3);
    }

    Ok((
        PerSettingSolveResult {
            stem_index: stem.stem_index,
            is_star_center: stem.is_star_center,
            is_sweep: stem.is_sweep,
            is_switch_flip,
            enabled: stem.enabled,
            stem_weight: stem.stem_weight,
            switch_opts: stem.switch_opts,
            u_norm: stem.u_norm,
            uatt_loss: best_uatt,
            target_ids: target_ids[..n_coords].to_vec(),
            theta_hat_delta: theta,
            z_head_hat_per_strip,
            z_head_prec: z_head_prec_all,
            hess_diag,
            pullback_b_rows,
        },
        final_carry,
    ))
}
