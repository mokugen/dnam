//! Contiguous `>= 32,768`-frame macro-horizon polish runner executing `Subspace-LM`
//! trust-region iterations strictly inside the frozen orthonormal subspace `U_r` with periodic
//! exact `4`-group Gauss-Newton Hessian refreshes (`ADR-0030`, `REQ-4.3`).

use dnam_vm::bin::{AFARS_Z_HEAD_DIM, AfarsTargetKind};

use crate::error::TrainError;
use crate::perceptual::loss::{
    UattLossConfig, UattLossEvaluator, UattLossWeights, build_dry_guide_signal,
};
use crate::solver::eval::{
    SonaV5CarryState, SonaV5EvalConfig, SonaV5ForwardOutput,
    eval_v5_model_chunked_bptt_carrying_state, eval_v5_model_forward_carrying_state,
};
use crate::solver::model::SonaV5ModelF64;

use super::super::super::super::ctrl_latch::{
    AppliedAfarsModelF64, apply_afars_targets_to_model_f64, pullback_afars_targets_f64,
};
use super::super::super::AfarsHomotopyConfig;
use super::super::super::subspace_lm::{
    ObservableSubspaceBasis, SubspaceLmState, uatt_four_group_root_residuals,
};
use super::super::bounds::pack_subspace_grad;
use super::super::pullback::eval_four_group_uatt_pullback;
use super::super::shooting::{MACRO_POLISH_STEPS, ShootingWindow, latch_prefix_carry};

const MAX_Z_HEAD_ABS_F64: f64 = 15.5;
const MAX_LM_TRIAL_RETRIES: usize = 10;
const MACRO_POLISH_JACOBIAN_REFRESH_CADENCE: usize = 2;
const MACRO_POLISH_MAX_STEPS: usize = MACRO_POLISH_STEPS * 3;
const MACRO_POLISH_CONTINUE_REL_DROP: f64 = 0.002;

const _: () = assert!(
    MACRO_POLISH_JACOBIAN_REFRESH_CADENCE >= 1
        && MACRO_POLISH_MAX_STEPS >= MACRO_POLISH_STEPS
        && MACRO_POLISH_MAX_STEPS <= 16
        && MACRO_POLISH_CONTINUE_REL_DROP > 0.0
        && MACRO_POLISH_CONTINUE_REL_DROP < 0.25
);

pub(super) struct MacroPolishOutput {
    pub(super) hess_diag: Vec<f64>,
    pub(super) pullback_b_rows: Vec<Vec<f32>>,
    pub(super) final_carry: SonaV5CarryState,
}

/// Runs `MACRO_POLISH_STEPS` (`4`) baseline contiguous `Subspace-LM` iterations (extending up to
/// `MACRO_POLISH_MAX_STEPS` while relative loss reduction stays above
/// `MACRO_POLISH_CONTINUE_REL_DROP`) over `macro_win` (`>= 32,768` frames) warm-carried from
/// `0..macro_win.start`, building its frozen observable basis `U_r^(macro)` from the
/// macro-horizon `4`-group Jacobian and refreshing the Gauss-Newton Hessian every
/// `MACRO_POLISH_JACOBIAN_REFRESH_CADENCE` accepted steps (and once on Broyden stall) so
/// strongly curved valleys and long-horizon parameters are cleanly optimized with zero drift on
/// unobservable coordinates.
#[allow(clippy::too_many_arguments)]
pub(super) fn run_macro_horizon_polish(
    board_model: &SonaV5ModelF64,
    base_eval_cfg: &SonaV5EvalConfig,
    dry_l: &[f64],
    dry_r: &[f64],
    tgt_l: &[f64],
    tgt_r: &[f64],
    macro_win: ShootingWindow,
    target_kinds: &[AfarsTargetKind],
    trust_bounds: &[(f64, f64)],
    num_controls: usize,
    sweep_tangents: &[Vec<f64>],
    z_indices: &[usize],
    z_head_prec: &[f32; AFARS_Z_HEAD_DIM],
    lock_z_head_zero: bool,
    uatt_weights: &UattLossWeights,
    cfg: &AfarsHomotopyConfig,
    init_theta: &[f64],
    init_z_head: &[f64; AFARS_Z_HEAD_DIM],
    theta: &mut Vec<f64>,
    z_head: &mut [f64; AFARS_Z_HEAD_DIM],
) -> Result<Option<MacroPolishOutput>, TrainError> {
    let n_coords = target_kinds.len();
    let dl = &dry_l[macro_win.start..macro_win.end()];
    let dr = &dry_r[macro_win.start..macro_win.end()];
    let tl = &tgt_l[macro_win.start..macro_win.end()];
    let tr = &tgt_r[macro_win.start..macro_win.end()];
    let warmup = if macro_win.start >= 256 {
        0
    } else {
        cfg.warmup_frames.min(macro_win.len.saturating_sub(64))
    };
    let guide = build_dry_guide_signal(dl, dr, !cfg.is_stereo);
    let mut macro_eval = UattLossEvaluator::new(
        &guide,
        tl,
        tr,
        UattLossConfig {
            sample_rate_hz: cfg.sample_rate_hz,
            warmup,
            is_stereo: cfg.is_stereo,
            weights: *uatt_weights,
            ..UattLossConfig::default()
        },
    )?;

    let mut applied =
        apply_afars_targets_to_model_f64(board_model, base_eval_cfg, target_kinds, theta, z_head);
    let mut macro_carry = latch_prefix_carry(
        &applied.model,
        &applied.eval_cfg,
        dry_l,
        dry_r,
        macro_win.start,
    )?;
    let (mut fwd, mut final_carry) = eval_v5_model_forward_carrying_state(
        &applied.model,
        dl,
        dr,
        &applied.eval_cfg,
        Some(&macro_carry),
    )?;
    let mut bd0 = macro_eval.eval_and_adjoint(&fwd.out_l, &fwd.out_r, uatt_weights, None, None)?;
    let mut any_accepted = false;

    // Monotonicity guard on the true contiguous macro horizon: when long-horizon feedback delays
    // (`> 128 ms`) had zero shot-local gradient, shorter shots can overfit nuisance gains against
    // stale carries. Fall back to the uncorrupted `(init_theta, init_z_head)` if it scores lower
    // on the full contiguous `>= 32,768`-frame horizon.
    if init_theta.len() == n_coords
        && (init_theta
            .iter()
            .zip(theta.iter())
            .any(|(&a, &b)| (a - b).abs() > 1.0e-12)
            || init_z_head
                .iter()
                .zip(z_head.iter())
                .any(|(&a, &b)| (a - b).abs() > 1.0e-12))
    {
        let init_app = apply_afars_targets_to_model_f64(
            board_model,
            base_eval_cfg,
            target_kinds,
            init_theta,
            init_z_head,
        );
        let init_carry = latch_prefix_carry(
            &init_app.model,
            &init_app.eval_cfg,
            dry_l,
            dry_r,
            macro_win.start,
        )?;
        let (init_fwd, init_final) = eval_v5_model_forward_carrying_state(
            &init_app.model,
            dl,
            dr,
            &init_app.eval_cfg,
            Some(&init_carry),
        )?;
        let init_bd = macro_eval.eval_and_adjoint(
            &init_fwd.out_l,
            &init_fwd.out_r,
            uatt_weights,
            None,
            None,
        )?;
        if init_bd.total.is_finite() && (!bd0.total.is_finite() || init_bd.total < bd0.total) {
            theta.copy_from_slice(init_theta);
            *z_head = *init_z_head;
            applied = init_app;
            macro_carry = init_carry;
            fwd = init_fwd;
            final_carry = init_final;
            bd0 = init_bd;
            any_accepted = true;
        }
    }
    let mut best_macro = bd0.total;
    let mut cur_r_groups = uatt_four_group_root_residuals(&bd0);

    let pb0 = eval_four_group_uatt_pullback(
        board_model,
        &applied,
        dl,
        dr,
        &fwd.out_l,
        &fwd.out_r,
        &mut macro_eval,
        uatt_weights,
        target_kinds,
        theta,
        Some(&macro_carry),
    );
    let macro_basis = ObservableSubspaceBasis::build(
        n_coords,
        num_controls,
        sweep_tangents,
        theta,
        &pb0.b_theta,
        &pb0.total_g_theta,
        trust_bounds,
    );
    let macro_anchor = theta.clone();
    let mut macro_xi = vec![0.0_f64; macro_basis.rank()];
    let mut cur_g_theta = pb0.total_g_theta;
    let mut cur_g_z = if lock_z_head_zero {
        [0.0; AFARS_Z_HEAD_DIM]
    } else {
        pb0.total_g_z
    };
    let mut lm = SubspaceLmState::new(
        &macro_basis,
        z_indices.to_vec(),
        z_head_prec,
        &pb0.b_theta,
        &pb0.b_z,
    );
    let mut adj_l = vec![0.0_f64; macro_win.len];
    let mut adj_r = vec![0.0_f64; macro_win.len];
    let mut accepted_steps = 0_usize;
    let mut exact_jac_fresh = true;
    let refresh_ctx = MacroHorizonRefreshCtx {
        board_model,
        macro_basis: &macro_basis,
        dl,
        dr,
        uatt_weights,
        target_kinds,
        macro_carry: &macro_carry,
        lock_z_head_zero,
    };

    for step in 0..MACRO_POLISH_MAX_STEPS {
        if lm.dim == 0 {
            break;
        }
        let grad_sub = pack_subspace_grad(&macro_basis, &cur_g_theta, &cur_g_z, &lm.z_indices);
        let g_norm = grad_sub.iter().map(|&g| g * g).sum::<f64>().sqrt();
        if !g_norm.is_finite() || g_norm < 1.0e-7 {
            break;
        }
        let prev_best_macro = best_macro;
        let mut accepted = false;
        let mut refreshed_on_stall = false;
        loop {
            for _tr in 0..MAX_LM_TRIAL_RETRIES {
                let Some((delta_sub, _)) = lm.solve_trust_step(&grad_sub) else {
                    lm.update_lambda(false, 0.0);
                    continue;
                };
                let (tau_box, step_xi, cand_xi, cand_theta) = macro_basis
                    .project_box_feasible_step(
                        &macro_anchor,
                        theta,
                        &macro_xi,
                        &delta_sub[..lm.r_theta],
                        &grad_sub[..lm.r_theta],
                        trust_bounds,
                    );
                let z_scale = if lm.r_theta > 0 && tau_box > 1.0e-3 {
                    tau_box
                } else {
                    1.0
                };
                let mut cand_z = *z_head;
                for (pos, &zk) in lm.z_indices.iter().enumerate() {
                    cand_z[zk] = (z_head[zk] + z_scale * delta_sub[lm.r_theta + pos])
                        .clamp(-MAX_Z_HEAD_ABS_F64, MAX_Z_HEAD_ABS_F64);
                }
                let mut actual_step = Vec::with_capacity(lm.dim);
                actual_step.extend_from_slice(&step_xi);
                for &zk in &lm.z_indices {
                    actual_step.push(cand_z[zk] - z_head[zk]);
                }
                if actual_step.iter().map(|&v| v * v).sum::<f64>() <= 1.0e-24 {
                    break;
                }
                let q_pred = lm.predicted_reduction(&actual_step, &grad_sub);
                let cand_app = apply_afars_targets_to_model_f64(
                    board_model,
                    base_eval_cfg,
                    target_kinds,
                    &cand_theta,
                    &cand_z,
                );
                let (cand_fwd, cand_carry) = eval_v5_model_forward_carrying_state(
                    &cand_app.model,
                    dl,
                    dr,
                    &cand_app.eval_cfg,
                    Some(&macro_carry),
                )?;
                let cand_bd = macro_eval.eval_and_adjoint(
                    &cand_fwd.out_l,
                    &cand_fwd.out_r,
                    uatt_weights,
                    None,
                    None,
                )?;
                if cand_bd.total.is_finite() && cand_bd.total < best_macro {
                    let rho_tr = (best_macro - cand_bd.total) / q_pred;
                    lm.update_lambda(true, rho_tr);
                    let new_r_groups = uatt_four_group_root_residuals(&cand_bd);
                    let prev_r = cur_r_groups;
                    let delta_r = core::array::from_fn(|g| new_r_groups[g] - prev_r[g]);
                    macro_xi = cand_xi;
                    *theta = cand_theta;
                    *z_head = cand_z;
                    applied = cand_app;
                    fwd = cand_fwd;
                    final_carry = cand_carry;
                    best_macro = cand_bd.total;
                    cur_r_groups = new_r_groups;
                    any_accepted = true;
                    accepted = true;
                    accepted_steps += 1;

                    let do_exact_refresh = accepted_steps
                        .is_multiple_of(MACRO_POLISH_JACOBIAN_REFRESH_CADENCE)
                        && step + 1 < MACRO_POLISH_MAX_STEPS;
                    if do_exact_refresh {
                        let (ng_th, ng_z) = refresh_ctx.refresh_lm_state(
                            &mut lm,
                            &applied,
                            &fwd,
                            &mut macro_eval,
                            theta,
                        );
                        cur_g_theta = ng_th;
                        cur_g_z = ng_z;
                        exact_jac_fresh = true;
                    } else {
                        adj_l.fill(0.0);
                        adj_r.fill(0.0);
                        let _ = macro_eval.eval_and_adjoint(
                            &fwd.out_l,
                            &fwd.out_r,
                            uatt_weights,
                            Some(&mut adj_l),
                            Some(&mut adj_r),
                        )?;
                        let (bptt, _) = eval_v5_model_chunked_bptt_carrying_state(
                            &applied.model,
                            dl,
                            dr,
                            &adj_l,
                            &adj_r,
                            &applied.eval_cfg,
                            Some(&macro_carry),
                        )?;
                        let (ng_th, ng_z_raw) = pullback_afars_targets_f64(
                            board_model,
                            &applied,
                            &bptt.grads,
                            target_kinds,
                            theta,
                        );
                        let ng_z = if lock_z_head_zero {
                            [0.0; AFARS_Z_HEAD_DIM]
                        } else {
                            ng_z_raw
                        };
                        let new_grad_sub =
                            pack_subspace_grad(&macro_basis, &ng_th, &ng_z, &lm.z_indices);
                        let delta_g: Vec<f64> = new_grad_sub
                            .iter()
                            .zip(&grad_sub)
                            .map(|(&a, &b)| a - b)
                            .collect();
                        lm.update_broyden_and_secant(&actual_step, &prev_r, &delta_r, &delta_g);
                        cur_g_theta = ng_th;
                        cur_g_z = ng_z;
                        exact_jac_fresh = false;
                    }
                    break;
                }
                lm.update_lambda(false, 0.0);
            }
            if accepted || exact_jac_fresh || refreshed_on_stall {
                break;
            }
            let (ng_th, ng_z) =
                refresh_ctx.refresh_lm_state(&mut lm, &applied, &fwd, &mut macro_eval, theta);
            cur_g_theta = ng_th;
            cur_g_z = ng_z;
            exact_jac_fresh = true;
            refreshed_on_stall = true;
        }
        if !accepted {
            break;
        }
        if step + 1 >= MACRO_POLISH_STEPS {
            let rel_drop = (prev_best_macro - best_macro) / prev_best_macro.abs().max(1.0e-12);
            if !rel_drop.is_finite() || rel_drop < MACRO_POLISH_CONTINUE_REL_DROP {
                break;
            }
        }
    }

    if any_accepted && n_coords > 0 {
        let pb_end = eval_four_group_uatt_pullback(
            board_model,
            &applied,
            dl,
            dr,
            &fwd.out_l,
            &fwd.out_r,
            &mut macro_eval,
            uatt_weights,
            target_kinds,
            theta,
            Some(&macro_carry),
        );
        lm.refresh_group_rows(&macro_basis, &pb_end.b_theta, &pb_end.b_z);
        let (hess_diag, pullback_b_rows) =
            lm.export_gras_pullback(&macro_basis, Some(&pb_end.b_theta));
        Ok(Some(MacroPolishOutput {
            hess_diag,
            pullback_b_rows,
            final_carry,
        }))
    } else {
        Ok(None)
    }
}

struct MacroHorizonRefreshCtx<'a> {
    board_model: &'a SonaV5ModelF64,
    macro_basis: &'a ObservableSubspaceBasis,
    dl: &'a [f64],
    dr: &'a [f64],
    uatt_weights: &'a UattLossWeights,
    target_kinds: &'a [AfarsTargetKind],
    macro_carry: &'a SonaV5CarryState,
    lock_z_head_zero: bool,
}

impl MacroHorizonRefreshCtx<'_> {
    fn refresh_lm_state(
        &self,
        lm: &mut SubspaceLmState,
        applied: &AppliedAfarsModelF64,
        fwd: &SonaV5ForwardOutput,
        macro_eval: &mut UattLossEvaluator,
        theta: &[f64],
    ) -> (Vec<f64>, [f64; AFARS_Z_HEAD_DIM]) {
        let pb = eval_four_group_uatt_pullback(
            self.board_model,
            applied,
            self.dl,
            self.dr,
            &fwd.out_l,
            &fwd.out_r,
            macro_eval,
            self.uatt_weights,
            self.target_kinds,
            theta,
            Some(self.macro_carry),
        );
        lm.refresh_group_rows(self.macro_basis, &pb.b_theta, &pb.b_z);
        lm.reset_secant_history();
        let ng_z = if self.lock_z_head_zero {
            [0.0; AFARS_Z_HEAD_DIM]
        } else {
            pb.total_g_z
        };
        (pb.total_g_theta, ng_z)
    }
}

#[cfg(test)]
mod tests {
    use dnam_vm::Tier;

    use super::*;
    use crate::perceptual::loss::UattLossWeights;
    use crate::solver::eval::eval_v5_model_forward;

    #[test]
    fn test_macro_horizon_polish_zero_gradient_locked_z_returns_none() {
        let sr = 48_000.0;
        let n = 1_024;
        let dry: Vec<f64> = (0..n)
            .map(|i| 0.15 * (core::f64::consts::TAU * 330.0 * (i as f64) / sr).sin())
            .collect();
        let mut board = SonaV5ModelF64::new(sr);
        board.oversample_factor = 1;
        board.g_di_lr = [0.7, 0.7];
        let eval_cfg = SonaV5EvalConfig {
            tier: Tier::Lite,
            sample_rate_hz: sr,
            oversample_factor: 1,
            ..SonaV5EvalConfig::default()
        };
        let y = eval_v5_model_forward(&board, &dry, &dry, &eval_cfg).unwrap();
        let kinds = [AfarsTargetKind::Slot31 { ch: 0 }];
        let mut theta = vec![0.0_f64];
        let mut z_head = [0.0_f64; AFARS_Z_HEAD_DIM];
        let cfg = AfarsHomotopyConfig {
            tier: Tier::Lite,
            sample_rate_hz: sr,
            oversample_factor: 1,
            ..AfarsHomotopyConfig::default()
        };
        let out = run_macro_horizon_polish(
            &board,
            &eval_cfg,
            &dry,
            &dry,
            &y.out_l,
            &y.out_r,
            ShootingWindow {
                regime_index: 0,
                start: 256,
                len: 512,
            },
            &kinds,
            &[(-3.0, 3.0)],
            1,
            &[],
            &[],
            &[1.0; AFARS_Z_HEAD_DIM],
            true,
            &UattLossWeights::homotopy_at(0.75),
            &cfg,
            &[0.0],
            &[0.0; AFARS_Z_HEAD_DIM],
            &mut theta,
            &mut z_head,
        )
        .unwrap();
        assert!(out.is_none());
    }
}
