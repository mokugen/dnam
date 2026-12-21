//! Stratified 4-regime warm-carry multiple-shooting driver for `Subspace-LM` single-setting
//! solves (`ADR-0030`, `REQ-4.3`, `ref[train.pipeline.control-projection-fit]`).

mod bundle;
mod macro_polish;

use dnam_vm::Tier;
use dnam_vm::bin::{AFARS_Z_HEAD_DIM, AfarsTargetId, AfarsTargetKind};

use crate::error::TrainError;
use crate::perceptual::loss::AdaptiveDualWeights;
use crate::solver::eval::{SonaV5CarryState, SonaV5EvalConfig};
use crate::solver::model::SonaV5ModelF64;

use super::super::super::ctrl_latch::apply_afars_targets_to_model_f64;
use super::super::super::stem::AfarsControlStem;
use super::super::muted_setting::{
    MUTED_SETTING_RMS_THRESHOLD, try_solve_muted_setting_closed_form,
};
use super::super::subspace_lm::{ObservableSubspaceBasis, SubspaceLmSolveOptions, SubspaceLmState};
use super::super::{AfarsHomotopyConfig, PerSettingSolveResult};
use super::bounds::{
    afars_target_trust_bounds, pack_subspace_grad, should_lock_dora_head0, stereo_rms,
};
use super::pullback::{calibrate_iter0_ultra_dual_weights, intersect_active_dual_mask};
use super::shooting::{
    MultipleShootingPlan, latch_multiple_shooting_carries, requires_macro_horizon_polish,
};
use bundle::{
    MultiShotEvaluators, finalize_multiple_shooting_result, relatch_and_refresh_shooting_state,
    run_multiple_shooting_z_head_varpro_init, try_polish_dual_mode_multiple_shooting,
};
use macro_polish::run_macro_horizon_polish;

const MAX_Z_HEAD_ABS_F64: f64 = 15.5;
const EXACT_JACOBIAN_REFRESH_CADENCE: usize = 4;
const MAX_LM_TRIAL_RETRIES: usize = 10;
const NULLSPACE_DRIFT_GUARD_TOL: f64 = 1.0e-10;

/// Solves a stationary stem (`eval_len > 16,384`) via Stratified 4-Regime Warm-Carry
/// Multiple-Shooting (`16,384` composite frames + optional `4`-step `>= 32,768`-frame contiguous
/// macro-horizon polish) inside the Observable Rank-$r$ `PiSSA` `Subspace-LM` trust-region solver.
#[allow(clippy::too_many_arguments)]
pub(super) fn solve_single_setting_multiple_shooting(
    board_model: &SonaV5ModelF64,
    stem: &AfarsControlStem<'_>,
    eval_len: usize,
    plan: &MultipleShootingPlan,
    target_ids: &[AfarsTargetId],
    target_kinds: &[AfarsTargetKind],
    theta_pred: &[f64],
    z_head_pred: &[f64; AFARS_Z_HEAD_DIM],
    is_switch_flip: bool,
    cfg: &AfarsHomotopyConfig,
    opts: &SubspaceLmSolveOptions<'_>,
) -> Result<(PerSettingSolveResult, SonaV5CarryState), TrainError> {
    let n_coords = target_ids.len().min(target_kinds.len());
    let dry_l = &stem.dry_l[..eval_len];
    let dry_r = &stem.dry_r[..eval_len];
    let tgt_l = &stem.target_l[..eval_len];
    let tgt_r = &stem.target_r[..eval_len];

    let mut cfg_weights = cfg.uatt_weights;
    cfg_weights.w_mse = 0.0;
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

    let lock_z_head_zero = n_coords > 0
        && target_kinds[..n_coords]
            .iter()
            .all(|k| matches!(k, AfarsTargetKind::Slot31 { .. }));
    let s0 = plan.shots[0];
    let s0_warmup = if s0.start >= 256 {
        0
    } else {
        cfg.warmup_frames.min(s0.len.saturating_sub(64))
    };
    let tgt_rms = stereo_rms(
        &tgt_l[s0.start + s0_warmup..s0.end()],
        &tgt_r[s0.start + s0_warmup..s0.end()],
        cfg.is_stereo,
    );
    if !lock_z_head_zero
        && tgt_rms < MUTED_SETTING_RMS_THRESHOLD
        && let Some(muted_sol) = try_solve_muted_setting_closed_form(
            board_model,
            &base_eval_cfg,
            stem,
            &target_ids[..n_coords],
            &target_kinds[..n_coords],
            &dry_l[..s0.len],
            &dry_r[..s0.len],
            cfg.warmup_frames.min(s0.len.saturating_sub(64)),
            None,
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

    let mut ms = MultiShotEvaluators::build(plan, dry_l, dry_r, tgt_l, tgt_r, cfg, cfg_weights)?;
    let app_init = apply_afars_targets_to_model_f64(
        board_model,
        &base_eval_cfg,
        &target_kinds[..n_coords],
        &theta,
        &z_head,
    );
    let mut carries = latch_multiple_shooting_carries(
        &app_init.model,
        &app_init.eval_cfg,
        dry_l,
        dry_r,
        &plan.shots,
    )?;

    // Calibrate `AdaptiveDualWeights::new(Tier::Ultra, active_mask)` once at `iter = 0` on
    // the warm-carried 4-regime composite residual, then hold fixed across convergence & GRAS.
    let init_mask = intersect_active_dual_mask(ms.union_mask, &cfg_weights);
    let init_dual_w = AdaptiveDualWeights::new(Tier::Ultra, init_mask).to_uatt_weights();
    let fwd_init = ms.eval_forward(&app_init, dry_l, dry_r, &carries, &init_dual_w)?;
    let uatt_weights =
        calibrate_iter0_ultra_dual_weights(ms.union_mask, &cfg_weights, &fwd_init.raw);

    let z_head_prec = if lock_z_head_zero {
        [1.0_f32; AFARS_Z_HEAD_DIM]
    } else {
        run_multiple_shooting_z_head_varpro_init(
            &mut ms,
            board_model,
            &base_eval_cfg,
            &app_init,
            &fwd_init,
            &target_kinds[..n_coords],
            dry_l,
            dry_r,
            tgt_l,
            tgt_r,
            s0,
            s0_warmup,
            &carries,
            &uatt_weights,
            &mut theta,
            &mut z_head,
        )
    };

    let z_indices: Vec<usize> = if lock_z_head_zero {
        Vec::new()
    } else if should_lock_dora_head0(
        board_model,
        &base_eval_cfg,
        &target_kinds[..n_coords],
        &dry_l[s0.start..s0.end()],
        &dry_r[s0.start..s0.end()],
        tgt_rms,
        s0_warmup,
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
    let mut comp = ms.eval_forward(&applied, dry_l, dry_r, &carries, &uatt_weights)?;
    let mut best_uatt = comp.total;
    let mut cur_r_groups = comp.r_groups;
    let mut final_carry = core::mem::take(&mut comp.last_carry);

    let mut pb = ms.eval_four_group_pullback(
        board_model,
        &applied,
        dry_l,
        dry_r,
        &comp.shot_out_l,
        &comp.shot_out_r,
        &carries,
        &uatt_weights,
        &target_kinds[..n_coords],
        &theta,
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
    let init_z_for_macro = z_head;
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
        let (nc, nf, npb) = relatch_and_refresh_shooting_state(
            &mut ms,
            board_model,
            &applied,
            dry_l,
            dry_r,
            &plan.shots,
            &uatt_weights,
            &target_kinds[..n_coords],
            &theta,
        )?;
        carries = nc;
        comp = nf;
        best_uatt = comp.total;
        cur_r_groups = comp.r_groups;
        final_carry = core::mem::take(&mut comp.last_carry);
        pb = npb;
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
        z_indices.clone(),
        &z_head_prec,
        &last_exact_b_theta,
        &pb.b_z,
    );
    let mut xi = vec![0.0_f64; basis.rank()];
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
            let Some((delta_sub, _)) = lm.solve_trust_step(&grad_sub) else {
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
            if actual_step.iter().map(|&v| v * v).sum::<f64>() <= 1.0e-24 {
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
            let cand_comp =
                ms.eval_forward(&cand_applied, dry_l, dry_r, &carries, &uatt_weights)?;
            if cand_comp.total.is_finite() && cand_comp.total < best_uatt {
                let rho_tr = (best_uatt - cand_comp.total) / q_pred;
                lm.update_lambda(true, rho_tr);
                let prev_r = cur_r_groups;
                let delta_r = core::array::from_fn(|g| cand_comp.r_groups[g] - prev_r[g]);
                xi = cand_xi;
                theta = cand_theta;
                z_head = cand_z;
                applied = cand_applied;
                best_uatt = cand_comp.total;
                cur_r_groups = cand_comp.r_groups;
                comp = cand_comp;
                final_carry = core::mem::take(&mut comp.last_carry);
                accepted_steps += 1;
                accepted = true;

                let do_exact_refresh = accepted_steps
                    .is_multiple_of(EXACT_JACOBIAN_REFRESH_CADENCE)
                    && iter + 1 < cfg.max_iters_per_setting;
                if do_exact_refresh {
                    let pb_ref = ms.eval_four_group_pullback(
                        board_model,
                        &applied,
                        dry_l,
                        dry_r,
                        &comp.shot_out_l,
                        &comp.shot_out_r,
                        &carries,
                        &uatt_weights,
                        &target_kinds[..n_coords],
                        &theta,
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
                    lm.update_broyden_and_secant(&actual_step, &prev_r, &delta_r, &delta_g);
                    lm.refresh_group_rows(&basis, &pb_ref.b_theta, &pb_ref.b_z);
                    cur_g_theta = pb_ref.total_g_theta;
                    cur_g_z = new_g_z;
                    last_exact_b_theta = pb_ref.b_theta;
                    exact_b_is_fresh = true;
                } else {
                    let (new_g_th, new_g_z_raw) = ms.eval_grad(
                        board_model,
                        &applied,
                        dry_l,
                        dry_r,
                        &comp.shot_out_l,
                        &comp.shot_out_r,
                        &carries,
                        &uatt_weights,
                        &target_kinds[..n_coords],
                        &theta,
                    )?;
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
                    lm.update_broyden_and_secant(&actual_step, &prev_r, &delta_r, &delta_g);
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

        if cfg.max_iters_per_setting >= 4 && iter + 1 == cfg.max_iters_per_setting / 2 {
            let (nc, refreshed, pb_mid) = relatch_and_refresh_shooting_state(
                &mut ms,
                board_model,
                &applied,
                dry_l,
                dry_r,
                &plan.shots,
                &uatt_weights,
                &target_kinds[..n_coords],
                &theta,
            )?;
            carries = nc;
            comp = refreshed;
            best_uatt = comp.total;
            cur_r_groups = comp.r_groups;
            final_carry = core::mem::take(&mut comp.last_carry);
            lm.refresh_group_rows(&basis, &pb_mid.b_theta, &pb_mid.b_z);
            lm.reset_secant_history();
            cur_g_theta = pb_mid.total_g_theta;
            cur_g_z = if lock_z_head_zero {
                [0.0; AFARS_Z_HEAD_DIM]
            } else {
                pb_mid.total_g_z
            };
            last_exact_b_theta = pb_mid.b_theta;
            exact_b_is_fresh = true;
        }
    }

    let mut macro_gras: Option<(Vec<f64>, Vec<Vec<f32>>)> = None;
    let do_macro = opts.force_macro_polish.unwrap_or_else(|| {
        cfg.enable_macro_polish && requires_macro_horizon_polish(&target_kinds[..n_coords])
    });
    if do_macro
        && let Some(macro_win) = plan.macro_window
        && let Some(macro_out) = run_macro_horizon_polish(
            board_model,
            &base_eval_cfg,
            dry_l,
            dry_r,
            tgt_l,
            tgt_r,
            macro_win,
            &target_kinds[..n_coords],
            &trust_bounds,
            num_controls,
            opts.sweep_tangents,
            &z_indices,
            &z_head_prec,
            lock_z_head_zero,
            &uatt_weights,
            cfg,
            &anchor,
            &init_z_for_macro,
            &mut theta,
            &mut z_head,
        )?
    {
        applied = apply_afars_targets_to_model_f64(
            board_model,
            &base_eval_cfg,
            &target_kinds[..n_coords],
            &theta,
            &z_head,
        );
        carries = latch_multiple_shooting_carries(
            &applied.model,
            &applied.eval_cfg,
            dry_l,
            dry_r,
            &plan.shots,
        )?;
        comp = ms.eval_forward(&applied, dry_l, dry_r, &carries, &uatt_weights)?;
        best_uatt = comp.total;
        final_carry = macro_out.final_carry;
        macro_gras = Some((macro_out.hess_diag, macro_out.pullback_b_rows));
        exact_b_is_fresh = true;
    }

    let dual_mode_slack = cfg.oversample_factor >= 2 && cfg.sample_rate_hz <= 100_000.0;
    if dual_mode_slack
        && let Some((pol_app, pf)) = try_polish_dual_mode_multiple_shooting(
            &mut ms,
            board_model,
            &base_eval_cfg,
            &basis,
            &anchor,
            &target_kinds[..n_coords],
            &trust_bounds,
            dry_l,
            dry_r,
            s0,
            &carries,
            &uatt_weights,
            NULLSPACE_DRIFT_GUARD_TOL,
            &mut theta,
            &z_head,
        )
    {
        applied = pol_app;
        comp = pf;
        best_uatt = comp.total;
        final_carry = core::mem::take(&mut comp.last_carry);
        exact_b_is_fresh = false;
        macro_gras = None;
    }

    let res = finalize_multiple_shooting_result(
        &mut ms,
        board_model,
        &applied,
        &basis,
        &mut lm,
        stem,
        &target_ids[..n_coords],
        &target_kinds[..n_coords],
        dry_l,
        dry_r,
        &comp,
        &carries,
        &uatt_weights,
        is_switch_flip,
        best_uatt,
        theta,
        z_head,
        z_head_prec,
        macro_gras,
        exact_b_is_fresh,
        last_exact_b_theta,
    );
    Ok((res, final_carry))
}

#[cfg(test)]
mod tests {
    use core::f64::consts::TAU;

    use dnam_vm::bin::{OpTQuadParam, StripSParam};

    use super::super::solve_single_setting_with_options;
    use super::*;
    use crate::solver::eval::eval_v5_model_forward;

    #[test]
    fn test_multiple_shooting_recovers_long_horizon_delay_and_macro_polish_with_zero_nullspace_drift()
     {
        let sr = 48_000.0;
        let n = 36_000;
        let freqs = [
            110.0, 196.0, 330.0, 587.0, 1_046.0, 1_864.0, 3_322.0, 5_919.0, 10_548.0,
        ];
        let mut dry = vec![0.0_f64; n];
        // Broadband multisine R1 + hot burst [14_000..18_000) + silent 200 ms echo decay gap [18_000..26_000).
        for (i, d) in dry.iter_mut().enumerate() {
            let t = (i as f64) / sr;
            let amp = if i < 9_600 {
                0.045
            } else if i < 14_000 {
                0.030
            } else if i < 18_000 {
                0.115
            } else if i < 26_000 {
                0.0
            } else {
                0.045
            };
            if amp > 0.0 {
                let mut s = 0.0;
                for (fi, &f) in freqs.iter().enumerate() {
                    s += (TAU * f * t + (fi as f64) * 1.17).sin();
                }
                *d = amp * s;
            }
        }

        let mut board = SonaV5ModelF64::new(sr);
        board.oversample_factor = 1;
        board.g_di_lr = [0.6, 0.6];
        board.transport_quads[0].delay_samples = [9_600.0; 4]; // 200 ms (> 85 ms R1 window!)
        board.transport_quads[0].input_gains = [0.8, 0.0, 0.0, 0.0];
        board.transport_quads[0].wet_tap_l = [0.45, 0.0, 0.0, 0.0];
        board.transport_quads[0].wet_tap_r = [0.45, 0.0, 0.0, 0.0];
        board.transport_quads[0].g_loop = 0.25;
        board.temporal_route.quad_uin_send = 1.0;
        board.temporal_route.opt_to_lr[0] = [0.6, 0.6];

        let eval_cfg = SonaV5EvalConfig {
            tier: Tier::Lite,
            sample_rate_hz: sr,
            oversample_factor: 1,
            ..SonaV5EvalConfig::default()
        };
        let target_kinds = vec![
            AfarsTargetKind::OpTQuad {
                quad: 0,
                param: OpTQuadParam::GLoop,
            },
            AfarsTargetKind::OpTQuad {
                quad: 0,
                param: OpTQuadParam::InputGainOct,
            },
            AfarsTargetKind::Slot31 { ch: 0 },
            AfarsTargetKind::StripS {
                strip: 0,
                cell: 0,
                lane: 0,
                param: StripSParam::Log2Drive,
            },
        ];
        let target_ids: Vec<AfarsTargetId> = target_kinds
            .iter()
            .map(|&k| AfarsTargetId::encode(k).unwrap())
            .collect();

        // Off-pivot target increases feedback loop gain + quad input send (visible past 200 ms!).
        let true_delta = vec![0.42, 0.35, 0.0, 0.0];
        let app_true = apply_afars_targets_to_model_f64(
            &board,
            &eval_cfg,
            &target_kinds,
            &true_delta,
            &[0.0; AFARS_Z_HEAD_DIM],
        );
        let y_tgt = eval_v5_model_forward(&app_true.model, &dry, &dry, &app_true.eval_cfg).unwrap();
        let y_base = eval_v5_model_forward(&board, &dry, &dry, &eval_cfg).unwrap();
        let tail_err_base: f64 = y_base.out_l[18_000..26_000]
            .iter()
            .zip(&y_tgt.out_l[18_000..26_000])
            .map(|(&a, &b)| (a - b) * (a - b))
            .sum();
        assert!(
            tail_err_base > 1.0,
            "echo tail must separate base vs target"
        );

        let stem = AfarsControlStem {
            stem_index: 1,
            is_reference_pivot: false,
            is_sweep: false,
            enabled: true,
            stem_weight: 1.0,
            switch_opts: [0; 16],
            u_norm: [0.0; 16],
            dry_l: &dry,
            dry_r: &dry,
            target_l: &y_tgt.out_l,
            target_r: &y_tgt.out_r,
            sweep_windows: &[],
            freeze_hold_window: None,
        };
        let cfg = AfarsHomotopyConfig {
            tier: Tier::Lite,
            sample_rate_hz: sr,
            oversample_factor: 1,
            is_stereo: false,
            max_iters_per_setting: 8,
            max_eval_frames: 0,
            enable_multiple_shooting: true,
            enable_macro_polish: true,
            ..AfarsHomotopyConfig::default()
        };
        let (res, _) = solve_single_setting_with_options(
            &board,
            &stem,
            &target_ids,
            &target_kinds,
            &[0.0; 4],
            &[0.0; AFARS_Z_HEAD_DIM],
            None,
            false,
            &cfg,
            &SubspaceLmSolveOptions::default(),
        )
        .unwrap();

        assert_eq!(
            res.theta_hat_delta[3], 0.0,
            "truly unobservable StripS coordinate must exhibit 0-ULP nullspace drift"
        );
        let z64 = res.z_head_hat_per_strip[0].map(f64::from);
        let app_fit = apply_afars_targets_to_model_f64(
            &board,
            &eval_cfg,
            &target_kinds,
            &res.theta_hat_delta,
            &z64,
        );
        let y_fit = eval_v5_model_forward(&app_fit.model, &dry, &dry, &app_fit.eval_cfg).unwrap();
        let tail_err_fit: f64 = y_fit.out_l[18_000..26_000]
            .iter()
            .zip(&y_tgt.out_l[18_000..26_000])
            .map(|(&a, &b)| (a - b) * (a - b))
            .sum();
        assert!(
            tail_err_fit < 0.05 * tail_err_base,
            "multiple-shooting + macro polish failed to recover 200ms echo tail: base={tail_err_base:.3} fit={tail_err_fit:.3} th={:?}",
            res.theta_hat_delta
        );
        assert!(!res.pullback_b_rows.is_empty());
    }

    #[test]
    fn test_multiple_shooting_muted_nullspace_prior_and_dual_mode_polish_branches() {
        use crate::solver::booster::set_strip_unity_passthrough;
        use dnam_vm::bin::StripLParam;

        let sr = 48_000.0;
        let n = 17_408;
        let dry: Vec<f64> = (0..n)
            .map(|i| {
                let t = (i as f64) / sr;
                0.18 * (TAU * 1_200.0 * t).sin()
                    + 0.18 * (TAU * 6_500.0 * t + 0.3).cos()
                    + 0.18 * (TAU * 12_000.0 * t + 0.7).sin()
                    + 0.14 * (TAU * 16_000.0 * t + 1.1).cos()
            })
            .collect();
        let silence = vec![0.0_f64; n];
        let mut board = SonaV5ModelF64::new(sr);
        board.oversample_factor = 2;
        set_strip_unity_passthrough(&mut board.strips[0]);
        board.strips[0].stages_l[4].log2_fc_hz = [10_000.0_f64.log2(); 4];
        board.strips[0].stages_l[4].k = [0.25; 4];
        board.strips[0].stages_l[4].c_lp = [1.0; 4];
        board.strips[0].stages_l[4].c_u = [0.0; 4];
        board.strips[0].w_ro_lr = [[0.0; 28]; 2];
        board.strips[0].w_ro_lr[0][8] = 1.0;
        board.strips[0].w_ro_lr[1][8] = 1.0;

        fn mk_stem<'a>(dry: &'a [f64], tgt: &'a [f64]) -> AfarsControlStem<'a> {
            AfarsControlStem {
                stem_index: 2,
                is_reference_pivot: false,
                is_sweep: false,
                enabled: true,
                stem_weight: 1.0,
                switch_opts: [0; 16],
                u_norm: [0.0; 16],
                dry_l: dry,
                dry_r: dry,
                target_l: tgt,
                target_r: tgt,
                sweep_windows: &[],
                freeze_hold_window: None,
            }
        }
        let base_cfg = AfarsHomotopyConfig {
            tier: Tier::Lite,
            sample_rate_hz: sr,
            oversample_factor: 2,
            is_stereo: false,
            max_iters_per_setting: 1,
            max_eval_frames: 0,
            enable_multiple_shooting: true,
            enable_macro_polish: false,
            ..AfarsHomotopyConfig::default()
        };

        // 1. Muted setting takes closed-form early exit inside multiple-shooting.
        let k_fc = [
            AfarsTargetKind::StripL {
                strip: 0,
                stage: 4,
                lane: 0,
                param: StripLParam::Log2Fc,
            },
            AfarsTargetKind::StripS {
                strip: 0,
                cell: 0,
                lane: 3,
                param: StripSParam::Log2Drive,
            },
        ];
        let id_fc = [
            AfarsTargetId::encode(k_fc[0]).unwrap(),
            AfarsTargetId::encode(k_fc[1]).unwrap(),
        ];
        let (r_mut, _) = solve_single_setting_with_options(
            &board,
            &mk_stem(&dry, &silence),
            &id_fc,
            &k_fc,
            &[f64::NAN, 0.0],
            &[0.0; AFARS_Z_HEAD_DIM],
            None,
            false,
            &base_cfg,
            &SubspaceLmSolveOptions::default(),
        )
        .unwrap();
        assert!(r_mut.theta_hat_delta[0].is_finite());

        // 2. Dual-mode Master-4x pre-warp + nullspace consensus prior hook (`lambda_nullspace > 0`).
        let eval_cfg = SonaV5EvalConfig {
            tier: Tier::Lite,
            sample_rate_hz: sr,
            oversample_factor: 2,
            ..SonaV5EvalConfig::default()
        };
        let app_live = apply_afars_targets_to_model_f64(
            &board,
            &eval_cfg,
            &k_fc,
            &[0.50, 0.0],
            &[0.0; AFARS_Z_HEAD_DIM],
        );
        let y_live = eval_v5_model_forward(&app_live.model, &dry, &dry, &eval_cfg).unwrap();
        let prior = [0.0, -0.80];
        let (r_dm, _) = solve_single_setting_with_options(
            &board,
            &mk_stem(&dry, &y_live.out_l),
            &id_fc,
            &k_fc,
            &[0.50, 0.0],
            &[0.0; AFARS_Z_HEAD_DIM],
            None,
            false,
            &base_cfg,
            &SubspaceLmSolveOptions {
                theta_prior: Some(&prior),
                lambda_nullspace: 3.0,
                ..SubspaceLmSolveOptions::default()
            },
        )
        .unwrap();
        assert!((r_dm.theta_hat_delta[1] - (-0.60)).abs() < 1.0e-9);
        assert!(r_dm.theta_hat_delta[0] > 0.50);

        // 3. Slot31-only target exercises `lock_z_head_zero` path in multiple-shooting.
        let k_s31 = [AfarsTargetKind::Slot31 { ch: 0 }];
        let id_s31 = [AfarsTargetId::encode(k_s31[0]).unwrap()];
        let (r_s31, _) = solve_single_setting_with_options(
            &board,
            &mk_stem(&dry, &y_live.out_l),
            &id_s31,
            &k_s31,
            &[0.0],
            &[0.0; AFARS_Z_HEAD_DIM],
            None,
            false,
            &AfarsHomotopyConfig {
                oversample_factor: 1,
                ..base_cfg
            },
            &SubspaceLmSolveOptions::default(),
        )
        .unwrap();
        assert_eq!(r_s31.z_head_hat_per_strip[0], [0.0; AFARS_Z_HEAD_DIM]);
    }
}
