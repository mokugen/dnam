//! Pass A coupled global linear / affine tangent solver for single-axis `MODE_A_SWEEP` stems
//! (`ADR-0030`, `REQ-1.6`, `ref[train.pipeline.control-projection-fit]`).
//!
//! Supports both zero-anchored star-ray sweeps (`theta(u) = c1 * (u - anchor_u)`) and hub-free
//! interior-anchored sweeps whose companion knobs or switch strata differ from the Reference Pivot
//! (`theta(u) = c0 + c1 * (u - anchor_u)`).

use dnam_vm::bin::{AFARS_Z_HEAD_DIM, AfarsTargetKind};

use crate::error::TrainError;
use crate::perceptual::loss::UattLossWeights;
use crate::solver::eval::{
    SonaV5EvalConfig, eval_v5_model_chunked_bptt_carrying_state,
    eval_v5_model_forward_carrying_state,
};
use crate::solver::model::SonaV5ModelF64;

use super::super::super::ctrl_latch::{
    apply_afars_targets_to_model_f64, pullback_afars_targets_f64,
};
use super::super::lbfgs::run_lbfgs_coupled;
use super::axis::PreparedSweepWindow;
use super::linear_amp_seed::dora_concave_gain_knot_delta;

const MAX_Z_HEAD_ABS_F64: f64 = 15.5;
const LINEAR_L2_LAMBDA: f64 = 1.0e-4;

/// Output of Pass A coupled sweep tangent estimation (`theta(u) = c0 + c1 * (u - anchor_u)`).
pub(super) struct PassATangentResult {
    /// Constant offset at `anchor_u` (strictly zeros when `pin_anchor_zero == true`).
    pub c0: Vec<f64>,
    /// Linear slope across `u - anchor_u`.
    pub c1: Vec<f64>,
}

/// Solves Pass A's global linear (`pin_anchor_zero == true`) or affine (`pin_anchor_zero == false`)
/// tangent jointly across all prepared sweep windows.
#[allow(clippy::too_many_arguments)]
pub(super) fn solve_sweep_pass_a_tangent(
    board_model: &SonaV5ModelF64,
    prep_windows: &mut [PreparedSweepWindow<'_>],
    base_eval_cfg: &SonaV5EvalConfig,
    target_kinds: &[AfarsTargetKind],
    bounds: &[(f64, f64)],
    uatt_weights: &UattLossWeights,
    z_dim: usize,
    lock_dora_head0: bool,
    dora_concave_taper: Option<(f64, f64, f64, f64)>,
    pin_anchor_zero: bool,
    init_c0: &[f64],
    init_c1: &[f64],
    max_iters_a: usize,
) -> Result<PassATangentResult, TrainError> {
    let n_coords = bounds.len();
    let per_knot_dim = n_coords + z_dim;
    let mut single_lo = Vec::with_capacity(per_knot_dim);
    let mut single_hi = Vec::with_capacity(per_knot_dim);
    let mut single_sp = Vec::with_capacity(per_knot_dim);
    for &(lo, hi) in bounds {
        single_lo.push(lo);
        single_hi.push(hi);
        single_sp.push(0.25 * (hi - lo).abs().clamp(0.25, 2.0));
    }
    for m in 0..z_dim {
        if lock_dora_head0 && m == 0 {
            single_lo.push(0.0);
            single_hi.push(0.0);
            single_sp.push(0.0);
        } else {
            single_lo.push(-MAX_Z_HEAD_ABS_F64);
            single_hi.push(MAX_Z_HEAD_ABS_F64);
            single_sp.push(0.5);
        }
    }

    if pin_anchor_zero {
        let mut x = init_c1[..per_knot_dim].to_vec();
        if lock_dora_head0 && z_dim > 0 {
            x[n_coords] = 0.0;
        }
        let _ = run_lbfgs_coupled(
            &mut x,
            &single_lo,
            &single_hi,
            &single_sp,
            max_iters_a,
            |x_cur, grad_out| {
                grad_out.fill(0.0);
                let mut total_loss = 0.0_f64;
                let mut theta_w = vec![0.0_f64; n_coords];
                let mut z_w = [0.0_f64; AFARS_Z_HEAD_DIM];
                for pw in prep_windows.iter_mut() {
                    for i in 0..n_coords {
                        let d_conc = dora_concave_gain_knot_delta(
                            target_kinds,
                            i,
                            pw.du,
                            dora_concave_taper,
                        );
                        theta_w[i] = (x_cur[i] * pw.du + d_conc).clamp(bounds[i].0, bounds[i].1);
                    }
                    for m in 0..z_dim {
                        z_w[m] = (x_cur[n_coords + m] * pw.du)
                            .clamp(-MAX_Z_HEAD_ABS_F64, MAX_Z_HEAD_ABS_F64);
                    }
                    let applied = apply_afars_targets_to_model_f64(
                        board_model,
                        base_eval_cfg,
                        target_kinds,
                        &theta_w,
                        &z_w,
                    );
                    let (fwd, _) = eval_v5_model_forward_carrying_state(
                        &applied.model,
                        pw.dry_l,
                        pw.dry_r,
                        &applied.eval_cfg,
                        pw.carry_in.as_ref(),
                    )?;
                    let n = pw.dry_l.len();
                    let mut adj_l = vec![0.0_f64; n];
                    let mut adj_r = vec![0.0_f64; n];
                    let win_loss = pw.eval_window_loss_and_adjoint(
                        &fwd.out_l,
                        &fwd.out_r,
                        uatt_weights,
                        Some(&mut adj_l),
                        Some(&mut adj_r),
                    )?;
                    total_loss += pw.norm_weight * win_loss;
                    let (bptt, _) = eval_v5_model_chunked_bptt_carrying_state(
                        &applied.model,
                        pw.dry_l,
                        pw.dry_r,
                        &adj_l,
                        &adj_r,
                        &applied.eval_cfg,
                        pw.carry_in.as_ref(),
                    )?;
                    let (g_th, g_z) = pullback_afars_targets_f64(
                        board_model,
                        &applied,
                        &bptt.grads,
                        target_kinds,
                        &theta_w,
                    );
                    let scale = pw.norm_weight * pw.du;
                    for i in 0..n_coords {
                        grad_out[i] += scale * g_th[i];
                    }
                    for m in 0..z_dim {
                        grad_out[n_coords + m] += scale * g_z[m];
                    }
                }
                for i in 0..per_knot_dim {
                    total_loss += 0.5 * LINEAR_L2_LAMBDA * x_cur[i] * x_cur[i];
                    grad_out[i] += LINEAR_L2_LAMBDA * x_cur[i];
                }
                if lock_dora_head0 && z_dim > 0 {
                    grad_out[n_coords] = 0.0;
                }
                Ok(total_loss)
            },
        )?;
        return Ok(PassATangentResult {
            c0: vec![0.0_f64; per_knot_dim],
            c1: x,
        });
    }

    // Hub-free interior-anchored sweep: jointly optimize constant companion offset `c0` and
    // slope `c1` (`theta(u) = c0 + c1 * du`) warm-started from `init_c0`.
    let total_dim = 2 * per_knot_dim;
    let mut x = vec![0.0_f64; total_dim];
    for i in 0..per_knot_dim {
        x[i] = init_c0
            .get(i)
            .copied()
            .unwrap_or(0.0)
            .clamp(single_lo[i], single_hi[i]);
        x[per_knot_dim + i] = init_c1
            .get(i)
            .copied()
            .unwrap_or(0.0)
            .clamp(single_lo[i], single_hi[i]);
    }
    let mut lo = Vec::with_capacity(total_dim);
    let mut hi = Vec::with_capacity(total_dim);
    let mut sp = Vec::with_capacity(total_dim);
    for _ in 0..2 {
        lo.extend_from_slice(&single_lo);
        hi.extend_from_slice(&single_hi);
        sp.extend_from_slice(&single_sp);
    }

    let _ = run_lbfgs_coupled(&mut x, &lo, &hi, &sp, max_iters_a, |x_cur, grad_out| {
        grad_out.fill(0.0);
        let mut total_loss = 0.0_f64;
        let mut theta_w = vec![0.0_f64; n_coords];
        let mut z_w = [0.0_f64; AFARS_Z_HEAD_DIM];
        for pw in prep_windows.iter_mut() {
            for i in 0..n_coords {
                let d_conc =
                    dora_concave_gain_knot_delta(target_kinds, i, pw.du, dora_concave_taper);
                theta_w[i] = (x_cur[i] + x_cur[per_knot_dim + i] * pw.du + d_conc)
                    .clamp(bounds[i].0, bounds[i].1);
            }
            for m in 0..z_dim {
                let off = n_coords + m;
                z_w[m] = (x_cur[off] + x_cur[per_knot_dim + off] * pw.du)
                    .clamp(-MAX_Z_HEAD_ABS_F64, MAX_Z_HEAD_ABS_F64);
            }
            let applied = apply_afars_targets_to_model_f64(
                board_model,
                base_eval_cfg,
                target_kinds,
                &theta_w,
                &z_w,
            );
            let (fwd, _) = eval_v5_model_forward_carrying_state(
                &applied.model,
                pw.dry_l,
                pw.dry_r,
                &applied.eval_cfg,
                pw.carry_in.as_ref(),
            )?;
            let n = pw.dry_l.len();
            let mut adj_l = vec![0.0_f64; n];
            let mut adj_r = vec![0.0_f64; n];
            let win_loss = pw.eval_window_loss_and_adjoint(
                &fwd.out_l,
                &fwd.out_r,
                uatt_weights,
                Some(&mut adj_l),
                Some(&mut adj_r),
            )?;
            total_loss += pw.norm_weight * win_loss;
            let (bptt, _) = eval_v5_model_chunked_bptt_carrying_state(
                &applied.model,
                pw.dry_l,
                pw.dry_r,
                &adj_l,
                &adj_r,
                &applied.eval_cfg,
                pw.carry_in.as_ref(),
            )?;
            let (g_th, g_z) = pullback_afars_targets_f64(
                board_model,
                &applied,
                &bptt.grads,
                target_kinds,
                &theta_w,
            );
            let w0 = pw.norm_weight;
            let w1 = pw.norm_weight * pw.du;
            for i in 0..n_coords {
                grad_out[i] += w0 * g_th[i];
                grad_out[per_knot_dim + i] += w1 * g_th[i];
            }
            for m in 0..z_dim {
                let off = n_coords + m;
                grad_out[off] += w0 * g_z[m];
                grad_out[per_knot_dim + off] += w1 * g_z[m];
            }
        }
        for i in 0..per_knot_dim {
            let dc0 = x_cur[i] - init_c0.get(i).copied().unwrap_or(0.0);
            total_loss += 0.5 * LINEAR_L2_LAMBDA * dc0 * dc0;
            grad_out[i] += LINEAR_L2_LAMBDA * dc0;
            let c1 = x_cur[per_knot_dim + i];
            total_loss += 0.5 * LINEAR_L2_LAMBDA * c1 * c1;
            grad_out[per_knot_dim + i] += LINEAR_L2_LAMBDA * c1;
        }
        if lock_dora_head0 && z_dim > 0 {
            grad_out[n_coords] = 0.0;
            grad_out[per_knot_dim + n_coords] = 0.0;
        }
        Ok(total_loss)
    })?;

    Ok(PassATangentResult {
        c0: x[..per_knot_dim].to_vec(),
        c1: x[per_knot_dim..total_dim].to_vec(),
    })
}

#[cfg(test)]
mod tests {
    use core::f64::consts::TAU;

    use dnam_vm::Tier;

    use super::super::axis::{SweepAxis1D, build_canonical_knots, prepare_sweep_windows};
    use super::*;
    use crate::solver::afars::homotopy::AfarsHomotopyConfig;
    use crate::solver::afars::stem::{AfarsControlStem, SweepWindowSlice};
    use crate::solver::booster::set_strip_unity_passthrough;

    #[test]
    fn test_solve_sweep_pass_a_affine_companion_offset_and_slope() {
        let sr = 48_000.0;
        let n = 2_048;
        let dry: Vec<f64> = (0..n)
            .map(|i| {
                let t = (i as f64) / sr;
                0.20 * (TAU * 260.0 * t).sin() + 0.16 * (TAU * 1_120.0 * t + 0.4).cos()
            })
            .collect();
        let mut board = SonaV5ModelF64::new(sr);
        board.oversample_factor = 1;
        set_strip_unity_passthrough(&mut board.strips[0]);
        board.strips[0].w_ro_lr = [[0.0; 28]; 2];
        board.g_di_lr = [0.6, 0.6];

        let eval_cfg = SonaV5EvalConfig {
            tier: Tier::Lite,
            sample_rate_hz: sr,
            oversample_factor: 1,
            ..SonaV5EvalConfig::default()
        };
        let (base_fwd, _) =
            eval_v5_model_forward_carrying_state(&board, &dry, &dry, &eval_cfg, None).unwrap();
        let tgt: Vec<f64> = base_fwd
            .out_l
            .iter()
            .enumerate()
            .map(|(i, &y)| {
                let u = if i < 1_024 { -0.5_f64 } else { 0.5_f64 };
                (0.25 + 0.30 * u).exp2() * y
            })
            .collect();
        let wins = [
            SweepWindowSlice {
                start_frame: 0,
                end_frame: 1_024,
                switch_opts: [0; 16],
                u_norm: {
                    let mut u = [0.0_f32; 16];
                    u[0] = -0.5;
                    u[1] = 0.3;
                    u
                },
                weight: 1.0,
            },
            SweepWindowSlice {
                start_frame: 1_024,
                end_frame: 2_048,
                switch_opts: [0; 16],
                u_norm: {
                    let mut u = [0.0_f32; 16];
                    u[0] = 0.5;
                    u[1] = 0.3;
                    u
                },
                weight: 1.0,
            },
        ];
        let stem = AfarsControlStem {
            stem_index: 1,
            is_reference_pivot: false,
            is_sweep: true,
            enabled: true,
            stem_weight: 1.0,
            switch_opts: [0; 16],
            u_norm: wins[0].u_norm,
            dry_l: &dry,
            dry_r: &dry,
            target_l: &tgt,
            target_r: &tgt,
            sweep_windows: &wins,
            freeze_hold_window: None,
        };
        let axis = SweepAxis1D {
            ctrl_idx: 0,
            switch_opts: [0; 16],
            base_u_norm: wins[0].u_norm,
            u_lo: -1.0,
            anchor_u: 0.0,
            u_hi: 1.0,
        };
        let (knots, _) = build_canonical_knots(-1.0, 0.0, 1.0);
        let cfg = AfarsHomotopyConfig {
            tier: Tier::Lite,
            sample_rate_hz: sr,
            oversample_factor: 1,
            is_stereo: false,
            ..AfarsHomotopyConfig::default()
        };
        let mut pws = prepare_sweep_windows(
            &board,
            &stem,
            &wins,
            &axis,
            &knots,
            &eval_cfg,
            &UattLossWeights::default(),
            &cfg,
        )
        .unwrap();
        let kinds = [AfarsTargetKind::Slot31 { ch: 0 }];
        let bounds = [(-3.0, 3.0)];
        let init_c0 = vec![0.0; 1 + AFARS_Z_HEAD_DIM];
        let init_c1 = vec![0.0; 1 + AFARS_Z_HEAD_DIM];
        let res = solve_sweep_pass_a_tangent(
            &board,
            &mut pws,
            &eval_cfg,
            &kinds,
            &bounds,
            &UattLossWeights::default(),
            AFARS_Z_HEAD_DIM,
            false,
            None,
            false,
            &init_c0,
            &init_c1,
            4,
        )
        .expect("affine Pass A");
        assert!(res.c0[0].is_finite() && res.c1[0] > 0.10);
    }
}
