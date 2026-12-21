//! `iter = 0` `Ultra`-tier `AdaptiveDualWeights` calibration and `4`-group `8-Domain UATT`
//! root-loss Jacobian pullback helpers for `Subspace-LM` and `"GRAS"` capsule emission
//! (`ADR-0030`, `ref[train.pipeline.control-projection-fit]`).

use dnam_vm::Tier;
use dnam_vm::bin::{AFARS_Z_HEAD_DIM, AfarsTargetKind};

use crate::perceptual::loss::{
    AdaptiveDualWeights, N_DUAL_DOMAINS, UattDomainRawLoss, UattLossEvaluator, UattLossWeights,
};
use crate::solver::eval::{SonaV5CarryState, eval_v5_model_chunked_bptt_carrying_state};
use crate::solver::model::SonaV5ModelF64;

use super::super::super::ctrl_latch::{AppliedAfarsModelF64, pullback_afars_targets_f64};
use super::super::super::gras_capsule::GRAS_MAX_RANK;
use super::super::subspace_lm::{
    SUBSPACE_LM_GROUP_COUNT, group_weights_active, split_uatt_four_domain_groups,
};

/// Intersects `active_eval_mask` with active positive entries of `cfg_weights` (`w_mse` ignored).
#[must_use]
pub(super) fn intersect_active_dual_mask(
    active_eval_mask: [bool; N_DUAL_DOMAINS],
    cfg_weights: &UattLossWeights,
) -> [bool; N_DUAL_DOMAINS] {
    let cfg_w = [
        cfg_weights.w_phase_lock,
        cfg_weights.w_ltas_erb,
        cfg_weights.w_harm_fine,
        cfg_weights.w_skew_5view,
        cfg_weights.w_dyn_env,
        cfg_weights.w_mod_am,
        cfg_weights.w_bispectrum,
        cfg_weights.w_fm_spin,
        cfg_weights.w_stereo,
        cfg_weights.w_env_ot,
        cfg_weights.w_oob,
        cfg_weights.w_rba,
    ];
    let mut mask = [false; N_DUAL_DOMAINS];
    for d in 0..N_DUAL_DOMAINS {
        mask[d] = active_eval_mask[d] && cfg_w[d].is_finite() && cfg_w[d] > 0.0;
    }
    if !mask.iter().any(|&a| a) {
        active_eval_mask
    } else {
        mask
    }
}

/// Steps `AdaptiveDualWeights::new(Tier::Ultra, active_mask)` once on the initial warm-start
/// residual `init_raw`, returning fixed `Ultra`-JND-calibrated weights (`w_mse == 0.0`) held
/// constant through `Subspace-LM` convergence and `"GRAS"` pullback export.
#[must_use]
pub(super) fn calibrate_iter0_ultra_dual_weights(
    active_eval_mask: [bool; N_DUAL_DOMAINS],
    cfg_weights: &UattLossWeights,
    init_raw: &UattDomainRawLoss,
) -> UattLossWeights {
    let active_mask = intersect_active_dual_mask(active_eval_mask, cfg_weights);
    let mut dual = AdaptiveDualWeights::new(Tier::Ultra, active_mask);
    dual.step_outer(init_raw);
    dual.to_uatt_weights()
}

/// Output of a `4`-group `8-Domain UATT` root-loss Jacobian pullback evaluation.
pub(super) struct FourGroupPullback {
    /// Root-loss Jacobian rows wrt `theta` (`b_g = g_g / sqrt(2 * L_g)`).
    pub(super) b_theta: [Vec<f64>; SUBSPACE_LM_GROUP_COUNT],
    /// Root-loss Jacobian rows wrt `z_head[0..8]`.
    pub(super) b_z: [[f64; AFARS_Z_HEAD_DIM]; SUBSPACE_LM_GROUP_COUNT],
    /// Exact total `theta` gradient (`sum_g g_theta_g`).
    pub(super) total_g_theta: Vec<f64>,
    /// Exact total `z_head` gradient (`sum_g g_z_g`).
    pub(super) total_g_z: [f64; AFARS_Z_HEAD_DIM],
}

/// Evaluates the `4`-group `8-Domain UATT` root-loss Jacobian (`Spectral`, `Nonlinear`,
/// `Dynamic/Temporal`, `Mod/Spatial`) and exact summed gradient at `(applied, out_l, out_r)`.
#[allow(clippy::too_many_arguments)]
pub(super) fn eval_four_group_uatt_pullback(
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
) -> FourGroupPullback {
    let n_coords = target_kinds.len();
    let n = dry_l.len().min(dry_r.len());
    let groups = split_uatt_four_domain_groups(base_weights);
    let mut b_theta = core::array::from_fn(|_| vec![0.0_f64; n_coords]);
    let mut b_z = [[0.0_f64; AFARS_Z_HEAD_DIM]; SUBSPACE_LM_GROUP_COUNT];
    let mut total_g_theta = vec![0.0_f64; n_coords];
    let mut total_g_z = [0.0_f64; AFARS_Z_HEAD_DIM];
    let mut adj_l = vec![0.0_f64; n];
    let mut adj_r = vec![0.0_f64; n];

    for (g_idx, grp_w) in groups.iter().enumerate() {
        if !group_weights_active(grp_w) {
            continue;
        }
        adj_l.fill(0.0);
        adj_r.fill(0.0);
        let Ok(bd) =
            uatt_eval.eval_and_adjoint(out_l, out_r, grp_w, Some(&mut adj_l), Some(&mut adj_r))
        else {
            continue;
        };
        if !bd.total.is_finite() || bd.total <= 0.0 {
            continue;
        }
        let r_g = (2.0 * bd.total).sqrt();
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
        let (g_theta, g_z) =
            pullback_afars_targets_f64(board_model, applied, &bptt.grads, target_kinds, theta);
        for i in 0..n_coords {
            if g_theta[i].is_finite() {
                total_g_theta[i] += g_theta[i];
            }
        }
        for k in 0..AFARS_Z_HEAD_DIM {
            if g_z[k].is_finite() {
                total_g_z[k] += g_z[k];
            }
        }
        if bd.total > 1.0e-12 {
            let inv_r = 1.0 / r_g.max(1.0e-6);
            for i in 0..n_coords {
                let v = g_theta[i] * inv_r;
                b_theta[g_idx][i] = if v.is_finite() {
                    v.clamp(-1.0e4, 1.0e4)
                } else {
                    0.0
                };
            }
            for k in 0..AFARS_Z_HEAD_DIM {
                let v = g_z[k] * inv_r;
                b_z[g_idx][k] = if v.is_finite() {
                    v.clamp(-1.0e4, 1.0e4)
                } else {
                    0.0
                };
            }
        }
    }

    FourGroupPullback {
        b_theta,
        b_z,
        total_g_theta,
        total_g_z,
    }
}

/// Builds rank-`<= 8` `8-Domain UATT` Gauss-Newton `"GRAS"` pullback factors `(hess_diag, b_rows)`
/// across the `4` disjoint physical domain groups plus optional secant curvature rows.
#[allow(clippy::too_many_arguments)]
pub(in super::super) fn build_uatt_pullback_factors(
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
    let mut hess_diag = vec![1.0e-4_f64; n_coords];
    let mut b_rows: Vec<Vec<f32>> = Vec::with_capacity(GRAS_MAX_RANK);

    let pb = eval_four_group_uatt_pullback(
        board_model,
        applied,
        dry_l,
        dry_r,
        out_l,
        out_r,
        uatt_eval,
        base_weights,
        target_kinds,
        theta,
        carry_in,
    );
    for b_g in &pb.b_theta {
        if b_rows.len() >= GRAS_MAX_RANK {
            break;
        }
        let mut row = vec![0.0_f32; n_coords];
        let mut row_norm_sq = 0.0_f64;
        for i in 0..n_coords {
            let vf = b_g[i];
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::perceptual::loss::{UattDualDomain, tier_budget_variances};

    #[test]
    fn test_calibrate_iter0_ultra_dual_weights_intersects_mask_and_boosts_high_residual_domain() {
        let mut eval_mask = [true; N_DUAL_DOMAINS];
        eval_mask[UattDualDomain::Bispectrum as usize] = false;
        eval_mask[UattDualDomain::Stereo as usize] = false;

        let mut cfg_w = UattLossWeights::homotopy_at(0.75);
        cfg_w.w_mse = 0.5;
        cfg_w.w_mod_am = 0.0;

        let tau_ultra = tier_budget_variances(Tier::Ultra);
        let mut raw = UattDomainRawLoss::from_dual_array(&tau_ultra);
        raw.ltas_erb = 16.0 * tau_ultra[UattDualDomain::LtasErb as usize];

        let calibrated = calibrate_iter0_ultra_dual_weights(eval_mask, &cfg_w, &raw);
        assert_eq!(calibrated.w_mse, 0.0, "w_mse must remain strictly zero");
        assert_eq!(calibrated.w_stereo, 0.0, "inactive eval domain stays zero");
        assert_eq!(
            calibrated.w_bispectrum, 0.0,
            "inactive eval domain stays zero"
        );
        assert_eq!(calibrated.w_mod_am, 0.0, "disabled cfg domain stays zero");

        let unstepped =
            AdaptiveDualWeights::new(Tier::Ultra, intersect_active_dual_mask(eval_mask, &cfg_w))
                .to_uatt_weights();
        assert!(
            calibrated.w_ltas_erb > unstepped.w_ltas_erb,
            "single iter=0 step_outer must raise weight of 16x-budget domain"
        );
        // Empty intersection falls back cleanly to `eval_mask`.
        let fallback =
            calibrate_iter0_ultra_dual_weights(eval_mask, &UattLossWeights::zero(), &raw);
        assert!(fallback.w_phase_lock > 0.0 && fallback.w_stereo == 0.0);
    }

    #[test]
    fn test_build_uatt_pullback_factors_appends_secant_rows_and_respects_rank_cap() {
        use crate::perceptual::loss::{UattLossConfig, build_dry_guide_signal};
        use crate::solver::afars::ctrl_latch::apply_afars_targets_to_model_f64;
        use crate::solver::eval::{SonaV5EvalConfig, eval_v5_model_forward};
        let sr = 48_000.0;
        let n = 512;
        let dry: Vec<f64> = (0..n)
            .map(|i| 0.25 * (core::f64::consts::TAU * 440.0 * (i as f64) / sr).sin())
            .collect();
        let mut board = SonaV5ModelF64::new(sr);
        board.oversample_factor = 1;
        board.g_di_lr = [0.8, 0.8];
        let eval_cfg = SonaV5EvalConfig {
            tier: Tier::Lite,
            sample_rate_hz: sr,
            oversample_factor: 1,
            ..SonaV5EvalConfig::default()
        };
        let kinds = [AfarsTargetKind::Slot31 { ch: 0 }];
        let app_tgt = apply_afars_targets_to_model_f64(
            &board,
            &eval_cfg,
            &kinds,
            &[0.3],
            &[0.0; AFARS_Z_HEAD_DIM],
        );
        let y_tgt = eval_v5_model_forward(&app_tgt.model, &dry, &dry, &app_tgt.eval_cfg).unwrap();
        let app0 = apply_afars_targets_to_model_f64(
            &board,
            &eval_cfg,
            &kinds,
            &[0.0],
            &[0.0; AFARS_Z_HEAD_DIM],
        );
        let y0 = eval_v5_model_forward(&app0.model, &dry, &dry, &app0.eval_cfg).unwrap();
        let guide = build_dry_guide_signal(&dry, &dry, true);
        let mut weights = UattLossWeights::zero();
        weights.w_phase_lock = 1.0;
        let mut uatt = UattLossEvaluator::new(
            &guide,
            &y_tgt.out_l,
            &y_tgt.out_r,
            UattLossConfig {
                sample_rate_hz: sr,
                warmup: 64,
                is_stereo: false,
                weights,
                ..UattLossConfig::default()
            },
        )
        .unwrap();
        let secants = vec![vec![0.5_f32]; GRAS_MAX_RANK + 2];
        let (h_diag, b_rows) = build_uatt_pullback_factors(
            &board,
            &app0,
            &dry,
            &dry,
            &y0.out_l,
            &y0.out_r,
            &mut uatt,
            &weights,
            &kinds,
            &[0.0],
            None,
            &secants,
        );
        assert_eq!(h_diag.len(), 1);
        assert!(h_diag[0] > 0.25);
        assert_eq!(b_rows.len(), GRAS_MAX_RANK);
    }
}
