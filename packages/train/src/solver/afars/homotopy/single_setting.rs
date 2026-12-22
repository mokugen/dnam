//! Single-setting `P = 0` observable rank-$r$ `PiSSA` `Subspace-LM` natural-coordinate optimizer
//! (`8-Domain UATT`, `w_mse == 0.0`), `iter = 0` `Ultra`-tier `AdaptiveDualWeights` calibration,
//! closed-form directional `z_head[1..8]` `VarPro` readout projection (preserving `-12 dB`
//! `PiSSA-DoRA` Head `0` absorption), `(I - U_r U_r^T)` nullspace prior projection, and direct
//! rank-`<= 8` `"CTLC"` pullback factor export (`ADR-0030`,
//! `ref[train.pipeline.control-projection-fit]`).

mod bounds;
mod pullback;
mod shooting;
mod shooting_exec;

pub use bounds::afars_target_trust_bounds;
pub(super) use bounds::solve_stationary_batch_with_wave1_tangents;
pub(super) use pullback::build_uatt_pullback_factors;
pub use shooting::{
    MACRO_POLISH_MAX_FRAMES, MACRO_POLISH_MIN_FRAMES, MACRO_POLISH_STEPS,
    MULTIPLE_SHOOTING_NUM_SHOTS, MULTIPLE_SHOOTING_TOTAL_FRAMES, MultipleShootingPlan, SHOT_LEN_R1,
    SHOT_LEN_R2, SHOT_LEN_R3, SHOT_LEN_R4, ShootingWindow, build_four_regime_shooting_plan,
    latch_multiple_shooting_carries, latch_prefix_carry, requires_macro_horizon_polish,
};
use shooting_exec::solve_single_setting_multiple_shooting;

use dnam_kernels::SONA_V5_MAX_STRIPS;
use dnam_vm::Tier;
use dnam_vm::bin::{AFARS_MAX_TARGETS, AFARS_Z_HEAD_DIM, AfarsTargetId, AfarsTargetKind};

use crate::error::TrainError;
use crate::perceptual::loss::{
    AdaptiveDualWeights, UattLossConfig, UattLossEvaluator, build_dry_guide_signal,
};
use crate::solver::eval::{
    SonaV5CarryState, SonaV5EvalConfig, eval_v5_model_chunked_bptt_carrying_state,
    eval_v5_model_forward_carrying_state,
};
use crate::solver::model::SonaV5ModelF64;

use super::super::ctrl_latch::{apply_afars_targets_to_model_f64, pullback_afars_targets_f64};
use super::super::stem::AfarsControlStem;
use super::muted_setting::{MUTED_SETTING_RMS_THRESHOLD, try_solve_muted_setting_closed_form};
use super::subspace_lm::{
    ObservableSubspaceBasis, SubspaceLmSolveOptions, SubspaceLmState,
    uatt_four_group_root_residuals,
};
use super::z_head_varpro::try_damped_z_head_varpro_update;
use super::{AfarsHomotopyConfig, PerSettingSolveResult};
use bounds::{
    nullspace_drift_norm, pack_subspace_grad, should_lock_dora_head0, stereo_rms,
    try_polish_dual_mode_single_setting,
};
use pullback::{
    calibrate_iter0_ultra_dual_weights, eval_four_group_uatt_pullback, intersect_active_dual_mask,
};

const MAX_Z_HEAD_ABS_F64: f64 = 15.5;
const EXACT_JACOBIAN_REFRESH_CADENCE: usize = 4;
const MAX_LM_TRIAL_RETRIES: usize = 10;
const NULLSPACE_DRIFT_GUARD_TOL: f64 = 1.0e-10;

/// Solves one control setting on frozen `Theta_board` directly against `8-Domain UATT`
/// (`w_mse == 0.0`) with optional warm-state carry using the Observable Rank-$r$ `PiSSA`
/// `Subspace-LM` trust-region solver, returning both the converged [`PerSettingSolveResult`] and
/// the post-window [`SonaV5CarryState`].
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
    solve_single_setting_with_options(
        board_model,
        stem,
        target_ids,
        target_kinds,
        theta_pred,
        z_head_pred,
        carry_in,
        is_switch_flip,
        cfg,
        &SubspaceLmSolveOptions::default(),
    )
}

/// Solves one control setting via Observable Rank-$r$ `PiSSA` `Subspace-LM` with explicit Wave-1
/// sweep tangents and optional `(theta_prior, lambda_nullspace)` `(I - U_r U_r^T)` nullspace prior
/// projection (`ADR-0030`, `ref[train.pipeline.control-projection-fit]`).
#[allow(clippy::too_many_arguments)]
pub fn solve_single_setting_with_options(
    board_model: &SonaV5ModelF64,
    stem: &AfarsControlStem<'_>,
    target_ids: &[AfarsTargetId],
    target_kinds: &[AfarsTargetKind],
    theta_pred: &[f64],
    z_head_pred: &[f64; AFARS_Z_HEAD_DIM],
    carry_in: Option<SonaV5CarryState>,
    is_switch_flip: bool,
    cfg: &AfarsHomotopyConfig,
    opts: &SubspaceLmSolveOptions<'_>,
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

    if !stem.is_sweep
        && carry_in.is_none()
        && cfg.enable_multiple_shooting
        && n > MULTIPLE_SHOOTING_TOTAL_FRAMES
        && let Some(plan) = build_four_regime_shooting_plan(
            &stem.dry_l[..n],
            &stem.dry_r[..n],
            n,
            cfg.coreset_regime_offsets,
        )
    {
        return solve_single_setting_multiple_shooting(
            board_model,
            stem,
            n,
            &plan,
            &target_ids[..n_coords],
            &target_kinds[..n_coords],
            theta_pred,
            z_head_pred,
            is_switch_flip,
            cfg,
            opts,
        );
    }

    let dry_l = &stem.dry_l[..n];
    let dry_r = &stem.dry_r[..n];
    let tgt_l = &stem.target_l[..n];
    let tgt_r = &stem.target_r[..n];

    let mut cfg_weights = cfg.uatt_weights;
    cfg_weights.w_mse = 0.0;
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
            weights: cfg_weights,
            ..UattLossConfig::default()
        },
    )?;

    let base_eval_cfg = SonaV5EvalConfig {
        tier: cfg.tier,
        sample_rate_hz: cfg.sample_rate_hz,
        oversample_factor: cfg.oversample_factor.max(1),
        ..SonaV5EvalConfig::default()
    };

    let trust_bounds: Vec<(f64, f64)> = target_kinds[..n_coords]
        .iter()
        .map(|&k| afars_target_trust_bounds(k))
        .collect();
    let mut theta = vec![0.0_f64; n_coords];
    for i in 0..n_coords {
        let p = theta_pred.get(i).copied().unwrap_or(0.0);
        theta[i] = if p.is_finite() {
            p.clamp(trust_bounds[i].0, trust_bounds[i].1)
        } else {
            0.0
        };
    }

    let lock_z_head_zero = opts.lock_z_head_zero
        || (n_coords > 0
            && target_kinds[..n_coords]
                .iter()
                .all(|k| matches!(k, AfarsTargetKind::Slot31 { .. })));
    let tgt_rms = stereo_rms(&tgt_l[warmup..n], &tgt_r[warmup..n], cfg.is_stereo);
    if !lock_z_head_zero
        && tgt_rms < MUTED_SETTING_RMS_THRESHOLD
        && let Some(muted_sol) = try_solve_muted_setting_closed_form(
            board_model,
            &base_eval_cfg,
            stem,
            &target_ids[..n_coords],
            &target_kinds[..n_coords],
            dry_l,
            dry_r,
            warmup,
            carry_in.as_ref(),
            is_switch_flip,
        )
    {
        return Ok(muted_sol);
    }

    let mut z_head = if lock_z_head_zero {
        [0.0; AFARS_Z_HEAD_DIM]
    } else {
        *z_head_pred
    };

    // Iter-0 `AdaptiveDualWeights::new(Tier::Ultra, active_mask)` stepped once on warm-start
    // residual `bd_0`, then held strictly fixed across convergence and `"CTLC"` export.
    let app_init = apply_afars_targets_to_model_f64(
        board_model,
        &base_eval_cfg,
        &target_kinds[..n_coords],
        &theta,
        &z_head,
    );
    let (fwd_init, _) = eval_v5_model_forward_carrying_state(
        &app_init.model,
        dry_l,
        dry_r,
        &app_init.eval_cfg,
        carry_in.as_ref(),
    )?;
    let init_mask = intersect_active_dual_mask(uatt_eval.active_domain_mask(), &cfg_weights);
    let init_dual_w = AdaptiveDualWeights::new(Tier::Ultra, init_mask).to_uatt_weights();
    let bd_0 =
        uatt_eval.eval_and_adjoint(&fwd_init.out_l, &fwd_init.out_r, &init_dual_w, None, None)?;
    let uatt_weights =
        calibrate_iter0_ultra_dual_weights(uatt_eval.active_domain_mask(), &cfg_weights, &bd_0.raw);

    let mut z_head_prec = [1.0_f32; AFARS_Z_HEAD_DIM];
    if !lock_z_head_zero {
        let l_pred = uatt_eval
            .eval_and_adjoint(&fwd_init.out_l, &fwd_init.out_r, &uatt_weights, None, None)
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
            theta = upd.theta;
            z_head = upd.z_head;
        }
    }

    let z_indices: Vec<usize> = if lock_z_head_zero {
        Vec::new()
    } else if should_lock_dora_head0(
        board_model,
        &base_eval_cfg,
        &target_kinds[..n_coords],
        dry_l,
        dry_r,
        tgt_rms,
        warmup,
        cfg.is_stereo,
    ) {
        (1..AFARS_Z_HEAD_DIM).collect()
    } else {
        (0..AFARS_Z_HEAD_DIM).collect()
    };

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
    let mut bd = uatt_eval.eval_and_adjoint(&fwd.out_l, &fwd.out_r, &uatt_weights, None, None)?;
    let mut best_uatt = bd.total;
    let mut cur_r_groups = uatt_four_group_root_residuals(&bd);

    let mut pb = eval_four_group_uatt_pullback(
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
    );
    let num_controls = opts.num_controls_hint.unwrap_or(cfg.num_controls_hint);
    let basis = ObservableSubspaceBasis::build(
        n_coords,
        num_controls,
        opts.sweep_tangents,
        &theta,
        &pb.b_theta,
        &pb.total_g_theta,
        &trust_bounds,
    );

    let anchor = basis.apply_nullspace_prior(
        &theta,
        opts.theta_prior,
        opts.lambda_nullspace,
        &trust_bounds,
    );
    let nullspace_shifted = anchor
        .iter()
        .zip(&theta)
        .any(|(&a, &b)| (a - b).abs() > 1.0e-14);
    if nullspace_shifted {
        theta.clone_from(&anchor);
        applied = apply_afars_targets_to_model_f64(
            board_model,
            &base_eval_cfg,
            &target_kinds[..n_coords],
            &theta,
            &z_head,
        );
        let (nf, nc) = eval_v5_model_forward_carrying_state(
            &applied.model,
            dry_l,
            dry_r,
            &applied.eval_cfg,
            carry_in.as_ref(),
        )?;
        fwd = nf;
        final_carry = nc;
        bd = uatt_eval.eval_and_adjoint(&fwd.out_l, &fwd.out_r, &uatt_weights, None, None)?;
        best_uatt = bd.total;
        cur_r_groups = uatt_four_group_root_residuals(&bd);
        pb = eval_four_group_uatt_pullback(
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
        );
    }

    let mut cur_g_theta = pb.total_g_theta;
    let mut cur_g_z = if lock_z_head_zero {
        [0.0; AFARS_Z_HEAD_DIM]
    } else {
        pb.total_g_z
    };
    let mut last_exact_b_theta = pb.b_theta;
    let mut exact_b_is_fresh = true;
    let mut lm = SubspaceLmState::new(
        &basis,
        z_indices,
        &z_head_prec,
        &last_exact_b_theta,
        &pb.b_z,
    );
    let mut xi = vec![0.0_f64; basis.rank()];
    let mut adj_l = vec![0.0_f64; n];
    let mut adj_r = vec![0.0_f64; n];
    let mut accepted_steps = 0_usize;

    for iter in 0..cfg.max_iters_per_setting {
        if lm.dim == 0 {
            break;
        }
        let grad_sub = pack_subspace_grad(&basis, &cur_g_theta, &cur_g_z, &lm.z_indices);
        let g_norm = grad_sub.iter().map(|&g| g * g).sum::<f64>().sqrt();
        if !g_norm.is_finite() || g_norm < 1.0e-7 {
            break;
        }

        let mut accepted = false;
        for _tr in 0..MAX_LM_TRIAL_RETRIES {
            let Some((delta_sub, _raw_q_pred)) = lm.solve_trust_step(&grad_sub) else {
                lm.update_lambda(false, 0.0);
                continue;
            };
            let (tau_box, step_xi, cand_xi, cand_theta) = basis.project_box_feasible_step(
                &anchor,
                &theta,
                &xi,
                &delta_sub[..lm.r_theta],
                &grad_sub[..lm.r_theta],
                &trust_bounds,
            );
            let z_scale = if lm.r_theta > 0 && tau_box > 1.0e-3 {
                tau_box
            } else {
                1.0
            };
            let mut cand_z = z_head;
            for (pos, &zk) in lm.z_indices.iter().enumerate() {
                cand_z[zk] = (z_head[zk] + z_scale * delta_sub[lm.r_theta + pos])
                    .clamp(-MAX_Z_HEAD_ABS_F64, MAX_Z_HEAD_ABS_F64);
            }
            let mut actual_step = Vec::with_capacity(lm.dim);
            actual_step.extend_from_slice(&step_xi);
            for &zk in &lm.z_indices {
                actual_step.push(cand_z[zk] - z_head[zk]);
            }
            let step_norm_sq: f64 = actual_step.iter().map(|&v| v * v).sum();
            if !step_norm_sq.is_finite() || step_norm_sq <= 1.0e-24 {
                break;
            }
            let q_pred = lm.predicted_reduction(&actual_step, &grad_sub);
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
            let cand_bd = uatt_eval.eval_and_adjoint(
                &cand_fwd.out_l,
                &cand_fwd.out_r,
                &uatt_weights,
                None,
                None,
            )?;
            if cand_bd.total.is_finite() && cand_bd.total < best_uatt {
                let rho_tr = (best_uatt - cand_bd.total) / q_pred;
                lm.update_lambda(true, rho_tr);

                let new_r_groups = uatt_four_group_root_residuals(&cand_bd);
                let prev_r_groups = cur_r_groups;
                let delta_r = core::array::from_fn(|g| new_r_groups[g] - prev_r_groups[g]);

                xi = cand_xi;
                theta = cand_theta;
                z_head = cand_z;
                applied = cand_applied;
                fwd = cand_fwd;
                final_carry = cand_carry;
                best_uatt = cand_bd.total;
                cur_r_groups = new_r_groups;
                accepted_steps += 1;
                accepted = true;

                let do_exact_refresh = accepted_steps
                    .is_multiple_of(EXACT_JACOBIAN_REFRESH_CADENCE)
                    && iter + 1 < cfg.max_iters_per_setting;
                if do_exact_refresh {
                    let pb_ref = eval_four_group_uatt_pullback(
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
                    );
                    let new_g_z = if lock_z_head_zero {
                        [0.0; AFARS_Z_HEAD_DIM]
                    } else {
                        pb_ref.total_g_z
                    };
                    let new_grad_sub =
                        pack_subspace_grad(&basis, &pb_ref.total_g_theta, &new_g_z, &lm.z_indices);
                    let delta_g: Vec<f64> = new_grad_sub
                        .iter()
                        .zip(&grad_sub)
                        .map(|(&a, &b)| a - b)
                        .collect();
                    lm.update_broyden_and_secant(&actual_step, &prev_r_groups, &delta_r, &delta_g);
                    lm.refresh_group_rows(&basis, &pb_ref.b_theta, &pb_ref.b_z);
                    cur_g_theta = pb_ref.total_g_theta;
                    cur_g_z = new_g_z;
                    last_exact_b_theta = pb_ref.b_theta;
                    exact_b_is_fresh = true;
                } else {
                    adj_l.fill(0.0);
                    adj_r.fill(0.0);
                    let _ = uatt_eval.eval_and_adjoint(
                        &fwd.out_l,
                        &fwd.out_r,
                        &uatt_weights,
                        Some(&mut adj_l),
                        Some(&mut adj_r),
                    )?;
                    let (bptt, _) = eval_v5_model_chunked_bptt_carrying_state(
                        &applied.model,
                        dry_l,
                        dry_r,
                        &adj_l,
                        &adj_r,
                        &applied.eval_cfg,
                        carry_in.as_ref(),
                    )?;
                    let (new_g_th, new_g_z_raw) = pullback_afars_targets_f64(
                        board_model,
                        &applied,
                        &bptt.grads,
                        &target_kinds[..n_coords],
                        &theta,
                    );
                    let new_g_z = if lock_z_head_zero {
                        [0.0; AFARS_Z_HEAD_DIM]
                    } else {
                        new_g_z_raw
                    };
                    let new_grad_sub =
                        pack_subspace_grad(&basis, &new_g_th, &new_g_z, &lm.z_indices);
                    let delta_g: Vec<f64> = new_grad_sub
                        .iter()
                        .zip(&grad_sub)
                        .map(|(&a, &b)| a - b)
                        .collect();
                    lm.update_broyden_and_secant(&actual_step, &prev_r_groups, &delta_r, &delta_g);
                    cur_g_theta = new_g_th;
                    cur_g_z = new_g_z;
                    exact_b_is_fresh = false;
                }
                break;
            }
            lm.update_lambda(false, 0.0);
        }
        if !accepted {
            break;
        }

        if !lock_z_head_zero
            && cfg.max_iters_per_setting >= 4
            && iter + 1 == cfg.max_iters_per_setting / 2
        {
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
            if let Some(upd) = damped_mid
                && nullspace_drift_norm(&basis, &anchor, &upd.theta) <= NULLSPACE_DRIFT_GUARD_TOL
            {
                let d_anc: Vec<f64> = upd
                    .theta
                    .iter()
                    .zip(&anchor)
                    .map(|(&a, &b)| a - b)
                    .collect();
                theta = upd.theta;
                z_head = upd.z_head;
                xi = basis.project_vector(&d_anc);
                applied = upd.applied;
                fwd = upd.fwd;
                final_carry = upd.carry;
                best_uatt = upd.uatt_total;
                if let Ok(mid_bd) = uatt_eval.eval_and_adjoint(
                    &fwd.out_l,
                    &fwd.out_r,
                    &uatt_weights,
                    Some(&mut adj_l),
                    Some(&mut adj_r),
                ) && let Ok((bptt, _)) = eval_v5_model_chunked_bptt_carrying_state(
                    &applied.model,
                    dry_l,
                    dry_r,
                    &adj_l,
                    &adj_r,
                    &applied.eval_cfg,
                    carry_in.as_ref(),
                ) {
                    let (g_th, g_z) = pullback_afars_targets_f64(
                        board_model,
                        &applied,
                        &bptt.grads,
                        &target_kinds[..n_coords],
                        &theta,
                    );
                    cur_g_theta = g_th;
                    cur_g_z = g_z;
                    cur_r_groups = uatt_four_group_root_residuals(&mid_bd);
                    lm.reset_secant_history();
                    exact_b_is_fresh = false;
                }
            }
        }
    }

    let dual_mode_slack = cfg.oversample_factor >= 2 && cfg.sample_rate_hz <= 100_000.0;
    if dual_mode_slack
        && let Some((pol_app, pol_live, pf, pc)) = try_polish_dual_mode_single_setting(
            board_model,
            &base_eval_cfg,
            &basis,
            &anchor,
            &target_kinds[..n_coords],
            &trust_bounds,
            dry_l,
            dry_r,
            carry_in.as_ref(),
            &mut uatt_eval,
            &uatt_weights,
            NULLSPACE_DRIFT_GUARD_TOL,
            &mut theta,
            &z_head,
        )
    {
        applied = pol_app;
        best_uatt = pol_live;
        fwd = pf;
        final_carry = pc;
        exact_b_is_fresh = false;
    }

    if !lock_z_head_zero {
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
        if let Some(upd) = damped_end
            && nullspace_drift_norm(&basis, &anchor, &upd.theta) <= NULLSPACE_DRIFT_GUARD_TOL
        {
            theta = upd.theta;
            z_head = upd.z_head;
            z_head_prec = prec_vp;
            applied = upd.applied;
            fwd = upd.fwd;
            final_carry = upd.carry;
            best_uatt = upd.uatt_total;
            exact_b_is_fresh = false;
        }
    }

    if !exact_b_is_fresh && n_coords > 0 {
        let pb_end = eval_four_group_uatt_pullback(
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
        );
        lm.refresh_group_rows(&basis, &pb_end.b_theta, &pb_end.b_z);
        last_exact_b_theta = pb_end.b_theta;
    }
    let (hess_diag, pullback_b_rows) = lm.export_ctlc_pullback(&basis, Some(&last_exact_b_theta));

    let mut z_head_hat_per_strip = [[0.0_f32; AFARS_Z_HEAD_DIM]; SONA_V5_MAX_STRIPS];
    let mut z_head_prec_all = [[0.0_f32; AFARS_Z_HEAD_DIM]; SONA_V5_MAX_STRIPS];
    for k in 0..AFARS_Z_HEAD_DIM {
        z_head_hat_per_strip[0][k] = z_head[k] as f32;
        z_head_prec_all[0][k] = z_head_prec[k].max(1.0e-3);
    }

    Ok((
        PerSettingSolveResult {
            stem_index: stem.stem_index,
            is_reference_pivot: stem.is_reference_pivot,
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

#[cfg(test)]
mod tests {
    use dnam_vm::Tier;

    use super::*;

    #[test]
    fn test_single_setting_short_stem_error_muted_closed_form_and_nonfinite_pred() {
        let sr = 48_000.0;
        let board = SonaV5ModelF64::new(sr);
        let kinds = [AfarsTargetKind::StripLog2Gain { strip: 0 }];
        let ids = [AfarsTargetId::encode(kinds[0]).unwrap()];
        let cfg = AfarsHomotopyConfig {
            tier: Tier::Lite,
            sample_rate_hz: sr,
            oversample_factor: 1,
            max_iters_per_setting: 2,
            ..AfarsHomotopyConfig::default()
        };

        let short = vec![0.1_f64; 64];
        let short_stem = AfarsControlStem {
            stem_index: 0,
            is_reference_pivot: false,
            is_sweep: false,
            enabled: true,
            stem_weight: 1.0,
            switch_opts: [0; 16],
            u_norm: [0.0; 16],
            dry_l: &short,
            dry_r: &short,
            target_l: &short,
            target_r: &short,
            sweep_windows: &[],
            freeze_hold_window: None,
        };
        assert!(matches!(
            solve_single_setting_with_options(
                &board,
                &short_stem,
                &ids,
                &kinds,
                &[0.0],
                &[0.0; AFARS_Z_HEAD_DIM],
                None,
                false,
                &cfg,
                &SubspaceLmSolveOptions::default(),
            ),
            Err(TrainError::InvalidDimensions { .. })
        ));

        let dry = vec![0.2_f64; 512];
        let silence = vec![0.0_f64; 512];
        let muted_stem = AfarsControlStem {
            dry_l: &dry,
            dry_r: &dry,
            target_l: &silence,
            target_r: &silence,
            ..short_stem
        };
        let (muted_res, _) = solve_single_setting_with_options(
            &board,
            &muted_stem,
            &ids,
            &kinds,
            &[f64::NAN],
            &[0.0; AFARS_Z_HEAD_DIM],
            None,
            false,
            &cfg,
            &SubspaceLmSolveOptions::default(),
        )
        .unwrap();
        assert!(muted_res.theta_hat_delta[0].is_finite());

        // Exercise dual-mode Master-4x analytical cutoff pre-warp acceptance inside single_setting.
        use crate::solver::booster::set_strip_unity_passthrough;
        use crate::solver::eval::eval_v5_model_forward;
        use dnam_vm::bin::StripLParam;
        let n_dm = 2_048;
        let dry_dm: Vec<f64> = (0..n_dm)
            .map(|i| {
                let t = (i as f64) / sr;
                0.18 * (core::f64::consts::TAU * 1_200.0 * t).sin()
                    + 0.18 * (core::f64::consts::TAU * 6_500.0 * t + 0.3).cos()
                    + 0.18 * (core::f64::consts::TAU * 12_000.0 * t + 0.7).sin()
                    + 0.14 * (core::f64::consts::TAU * 16_000.0 * t + 1.1).cos()
            })
            .collect();
        let mut dm_board = SonaV5ModelF64::new(sr);
        dm_board.oversample_factor = 2;
        set_strip_unity_passthrough(&mut dm_board.strips[0]);
        dm_board.strips[0].stages_l[4].log2_fc_hz = [10_000.0_f64.log2(); 4];
        dm_board.strips[0].stages_l[4].k = [0.25; 4];
        dm_board.strips[0].stages_l[4].c_lp = [1.0; 4];
        dm_board.strips[0].stages_l[4].c_u = [0.0; 4];
        dm_board.strips[0].w_ro_lr = [[0.0; 28]; 2];
        dm_board.strips[0].w_ro_lr[0][8] = 1.0;
        dm_board.strips[0].w_ro_lr[1][8] = 1.0;
        let dm_k = [AfarsTargetKind::StripL {
            strip: 0,
            stage: 4,
            lane: 0,
            param: StripLParam::Log2Fc,
        }];
        let dm_id = [AfarsTargetId::encode(dm_k[0]).unwrap()];
        let dm_ecfg = SonaV5EvalConfig {
            tier: Tier::Lite,
            sample_rate_hz: sr,
            oversample_factor: 2,
            ..SonaV5EvalConfig::default()
        };
        let app_l = apply_afars_targets_to_model_f64(
            &dm_board,
            &dm_ecfg,
            &dm_k,
            &[0.50],
            &[0.0; AFARS_Z_HEAD_DIM],
        );
        let y_l = eval_v5_model_forward(&app_l.model, &dry_dm, &dry_dm, &dm_ecfg).unwrap();
        let dm_stem = AfarsControlStem {
            dry_l: &dry_dm,
            dry_r: &dry_dm,
            target_l: &y_l.out_l,
            target_r: &y_l.out_r,
            ..short_stem
        };
        let dm_cfg = AfarsHomotopyConfig {
            oversample_factor: 2,
            max_iters_per_setting: 0,
            max_eval_frames: n_dm,
            ..cfg
        };
        let (dm_res, _) = solve_single_setting_with_options(
            &dm_board,
            &dm_stem,
            &dm_id,
            &dm_k,
            &[0.58],
            &[0.0; AFARS_Z_HEAD_DIM],
            None,
            false,
            &dm_cfg,
            &SubspaceLmSolveOptions::default(),
        )
        .unwrap();
        assert!(dm_res.theta_hat_delta[0] < 0.58);
    }
}
