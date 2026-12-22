//! Coupled 2-pass smooth 1D spline curve solver for continuous single-axis `MODE_A_SWEEP` stems
//! (`ADR-0030`, `REQ-1.6`, `ref[train.pipeline.control-projection-fit]`).
//!
//! Solves a shared global linear tangent (Pass A) followed by a second-difference curvature-
//! regularized multi-knot spline (Pass B) jointly across all active windows of the sweep stem,
//! preventing narrowband high-frequency nullspace overfitting on single-tone or two-tone sweep
//! segments while emitting canonical `AFARS` knots covering the full audited control span.

mod axis;
mod linear_amp_seed;
mod pass_a;

pub(super) use axis::{SweepAxis1D, detect_1d_sweep_axis};

use dnam_kernels::SONA_V5_MAX_STRIPS;
use dnam_vm::Tier;
use dnam_vm::bin::{AFARS_MAX_TARGETS, AFARS_Z_HEAD_DIM, AfarsTargetId, AfarsTargetKind};

use crate::error::TrainError;
use crate::perceptual::loss::UattLossWeights;
use crate::solver::eval::{
    SonaV5EvalConfig, eval_v5_model_chunked_bptt_carrying_state,
    eval_v5_model_forward_carrying_state,
};
use crate::solver::model::SonaV5ModelF64;

use super::super::ctrl_latch::{apply_afars_targets_to_model_f64, pullback_afars_targets_f64};
use super::super::stem::{AfarsControlMeta, AfarsControlStem, SweepWindowSlice};
use super::lbfgs::run_lbfgs_coupled;
use super::single_setting::{afars_target_trust_bounds, build_uatt_pullback_factors};
use super::{AfarsHomotopyConfig, PerSettingSolveResult};
use axis::{
    build_canonical_knots, estimate_closed_form_slot31_windows, prepare_sweep_windows,
    seed_slot31_knots_from_windows,
};
use linear_amp_seed::{
    dora_concave_gain_knot_delta, is_dora_scalar_gain_coord, seed_linear_amplitude_pass_a,
};
use pass_a::solve_sweep_pass_a_tangent;

const MAX_Z_HEAD_ABS_F64: f64 = 15.5;
const SPLINE_CURV_LAMBDA: f64 = 5.0e-3;
const SPLINE_ANCHOR_LAMBDA: f64 = 5.0e-4;
const MIN_KNOT_BW_FLOOR: f64 = 0.08;

/// Solves a single-axis continuous `MODE_A_SWEEP` stem via 2-pass coupled smooth spline fitting
/// (Pass A: global linear/affine tangent across all windows -> Pass B: curvature-regularized
/// canonical `AFARS` knots spanning `[u_lo, u_hi]`), pooling forward and return legs of `9`-knot
/// symmetric V-fold sweeps onto `5` canonical knots to cancel first-order `-du/dt * tau` slew lag.
#[allow(clippy::too_many_arguments)]
pub(super) fn solve_mode_a_sweep_coupled_1d_curve(
    board_model: &SonaV5ModelF64,
    stem: &AfarsControlStem<'_>,
    meta: &AfarsControlMeta,
    windows: &[SweepWindowSlice],
    axis: &SweepAxis1D,
    target_ids: &[AfarsTargetId],
    target_kinds: &[AfarsTargetKind],
    initial_theta_pred: &[f64],
    initial_z_head: &[f64; AFARS_Z_HEAD_DIM],
    pin_anchor_zero: bool,
    uatt_weights: &UattLossWeights,
    cfg: &AfarsHomotopyConfig,
) -> Result<Vec<PerSettingSolveResult>, TrainError> {
    let n_coords = target_ids
        .len()
        .min(target_kinds.len())
        .min(AFARS_MAX_TARGETS);
    let (knots, anchor_idx) = build_canonical_knots(axis.u_lo, axis.anchor_u, axis.u_hi);
    let n_knots = knots.len();
    let free_knot_idxs: Vec<usize> = if pin_anchor_zero {
        (0..n_knots).filter(|&k| k != anchor_idx).collect()
    } else {
        (0..n_knots).collect()
    };
    if free_knot_idxs.is_empty() {
        return Ok(Vec::new());
    }
    let mut knot_to_free = vec![None; n_knots];
    for (fi, &ki) in free_knot_idxs.iter().enumerate() {
        knot_to_free[ki] = Some(fi);
    }

    let mut base_eval_cfg = SonaV5EvalConfig {
        tier: cfg.tier,
        sample_rate_hz: cfg.sample_rate_hz,
        oversample_factor: cfg.oversample_factor.max(1),
        ..SonaV5EvalConfig::default()
    };
    if base_eval_cfg.tier == Tier::Lite && cfg.oversample_factor == 0 {
        base_eval_cfg.oversample_factor = 2;
    }

    let mut prep_windows = prepare_sweep_windows(
        board_model,
        stem,
        windows,
        axis,
        &knots,
        &base_eval_cfg,
        uatt_weights,
        cfg,
    )?;
    if prep_windows.is_empty() {
        return Ok(Vec::new());
    }

    let lock_z_head_zero = n_coords > 0
        && target_kinds[..n_coords]
            .iter()
            .all(|k| matches!(k, AfarsTargetKind::Slot31 { .. }));
    let z_dim = if lock_z_head_zero {
        0
    } else {
        AFARS_Z_HEAD_DIM
    };
    let bounds: Vec<(f64, f64)> = target_kinds[..n_coords]
        .iter()
        .map(|&k| afars_target_trust_bounds(k))
        .collect();
    let per_knot_dim = n_coords + z_dim;

    // Estimate each canonical knot's excitation bandwidth coverage `knot_bw[k] in [0.08, 1.0]`
    // from adjacent windows so narrowband outer segments cannot bend HF filter/readout coordinates
    // away from Pass A's broadband linear tangent.
    let mut knot_bw_num = vec![0.0_f64; n_knots];
    let mut knot_bw_den = vec![0.0_f64; n_knots];
    for pw in &prep_windows {
        let w0 = (1.0 - pw.seg_alpha).max(0.0);
        let w1 = pw.seg_alpha.max(0.0);
        knot_bw_num[pw.seg_lo] += w0 * pw.bw_score;
        knot_bw_den[pw.seg_lo] += w0;
        knot_bw_num[pw.seg_hi] += w1 * pw.bw_score;
        knot_bw_den[pw.seg_hi] += w1;
    }
    let knot_bw: Vec<f64> = (0..n_knots)
        .map(|k| {
            if knot_bw_den[k] > 1.0e-6 {
                (knot_bw_num[k] / knot_bw_den[k]).clamp(MIN_KNOT_BW_FLOOR, 1.0)
            } else {
                MIN_KNOT_BW_FLOOR
            }
        })
        .collect();

    // Pass A: global linear/affine tangent `theta(u) = c0 + c1 * (u - anchor_u)` jointly across
    // all windows. For pure scalar output gain (`Slot31`-only) sweeps, compute exact closed-form
    // per-window octave gain ratios to seed Pass A & B directly.
    let mut lin_c0 = vec![0.0_f64; per_knot_dim];
    if !pin_anchor_zero {
        for i in 0..n_coords {
            lin_c0[i] = initial_theta_pred.get(i).copied().unwrap_or(0.0);
        }
        lin_c0[n_coords..(n_coords + z_dim)].copy_from_slice(&initial_z_head[..z_dim]);
    }
    let mut lin_c1 = vec![0.0_f64; per_knot_dim];
    let mut lock_dora_head0 = false;
    let mut dora_concave_taper: Option<(f64, f64, f64, f64)> = None;
    let mut closed_form_slot31_wins = if lock_z_head_zero {
        estimate_closed_form_slot31_windows(
            board_model,
            &prep_windows,
            &base_eval_cfg,
            &target_kinds[..n_coords],
            &bounds,
            cfg.is_stereo,
            &mut lin_c1,
        )
    } else {
        if z_dim == AFARS_Z_HEAD_DIM {
            let outcome = seed_linear_amplitude_pass_a(
                board_model,
                &prep_windows,
                &base_eval_cfg,
                &target_kinds[..n_coords],
                &bounds,
                pin_anchor_zero,
                cfg.is_stereo,
                &mut lin_c0,
                &mut lin_c1,
            );
            lock_dora_head0 = outcome.lock_dora_head0;
            dora_concave_taper = outcome.dora_concave_taper;
        }
        Vec::new()
    };
    let mut lin_sp = Vec::with_capacity(per_knot_dim);
    for &(lo, hi) in &bounds {
        lin_sp.push(0.25 * (hi - lo).abs().clamp(0.25, 2.0));
    }
    lin_sp.extend(core::iter::repeat_n(0.5, z_dim));

    let exact_closed_form_slot31 =
        lock_z_head_zero && pin_anchor_zero && closed_form_slot31_wins.len() >= 2;
    let max_iters_a = cfg.max_iters_per_setting.clamp(1, 12);
    if !exact_closed_form_slot31 {
        let pass_a = solve_sweep_pass_a_tangent(
            board_model,
            &mut prep_windows,
            &base_eval_cfg,
            &target_kinds[..n_coords],
            &bounds,
            uatt_weights,
            z_dim,
            lock_dora_head0,
            dora_concave_taper,
            pin_anchor_zero,
            &lin_c0,
            &lin_c1,
            max_iters_a,
        )?;
        lin_c0 = pass_a.c0;
        lin_c1 = pass_a.c1;
    }

    // Pass B: coupled multi-knot smooth spline warm-started from Pass A's global tangent.
    let n_free = free_knot_idxs.len();
    let total_dim = n_free * per_knot_dim;
    let mut sp_x = vec![0.0_f64; total_dim];
    let mut sp_anchor = vec![0.0_f64; total_dim];
    let mut sp_lo = Vec::with_capacity(total_dim);
    let mut sp_hi = Vec::with_capacity(total_dim);
    let mut sp_spans = Vec::with_capacity(total_dim);
    for (fi, &ki) in free_knot_idxs.iter().enumerate() {
        let du_k = knots[ki] - axis.anchor_u;
        let base = fi * per_knot_dim;
        for i in 0..n_coords {
            let delta = dora_concave_gain_knot_delta(
                &target_kinds[..n_coords],
                i,
                du_k,
                dora_concave_taper,
            );
            let v = (lin_c0[i] + lin_c1[i] * du_k + delta).clamp(bounds[i].0, bounds[i].1);
            sp_x[base + i] = v;
            sp_anchor[base + i] = v;
            sp_lo.push(bounds[i].0);
            sp_hi.push(bounds[i].1);
            sp_spans.push(lin_sp[i]);
        }
        for m in 0..z_dim {
            if lock_dora_head0 && m == 0 {
                sp_x[base + n_coords] = 0.0;
                sp_anchor[base + n_coords] = 0.0;
                sp_lo.push(0.0);
                sp_hi.push(0.0);
                sp_spans.push(0.0);
            } else {
                let v = (lin_c0[n_coords + m] + lin_c1[n_coords + m] * du_k)
                    .clamp(-MAX_Z_HEAD_ABS_F64, MAX_Z_HEAD_ABS_F64);
                sp_x[base + n_coords + m] = v;
                sp_anchor[base + n_coords + m] = v;
                sp_lo.push(-MAX_Z_HEAD_ABS_F64);
                sp_hi.push(MAX_Z_HEAD_ABS_F64);
                sp_spans.push(0.5);
            }
        }
    }

    // For pure `Slot31` sweeps, refine each free knot's initial value directly from the nearest
    // closed-form window octave gain ratio (interpolated linearly between flanking windows),
    // mirroring `ch 0` onto `ch 1` on mono rigs so `mono_4lane` remains active.
    if lock_z_head_zero {
        seed_slot31_knots_from_windows(
            &mut closed_form_slot31_wins,
            &knots,
            &free_knot_idxs,
            pin_anchor_zero.then_some(axis.anchor_u),
            &target_kinds[..n_coords],
            &bounds,
            per_knot_dim,
            &mut sp_x,
            &mut sp_anchor,
        );
    }

    let max_iters_b = cfg.max_iters_per_setting.clamp(1, 16);
    if !exact_closed_form_slot31 {
        let _ = run_lbfgs_coupled(
            &mut sp_x,
            &sp_lo,
            &sp_hi,
            &sp_spans,
            max_iters_b,
            |x_cur, grad_out| {
                grad_out.fill(0.0);
                let mut total_loss = 0.0_f64;
                let mut theta_w = vec![0.0_f64; n_coords];
                let mut z_w = [0.0_f64; AFARS_Z_HEAD_DIM];
                let knot_val = |k_idx: usize, off: usize| -> f64 {
                    knot_to_free[k_idx].map_or(0.0, |fi| x_cur[fi * per_knot_dim + off])
                };
                for pw in &mut prep_windows {
                    let w0 = 1.0 - pw.seg_alpha;
                    let w1 = pw.seg_alpha;
                    for i in 0..n_coords {
                        theta_w[i] = (w0 * knot_val(pw.seg_lo, i) + w1 * knot_val(pw.seg_hi, i))
                            .clamp(bounds[i].0, bounds[i].1);
                    }
                    for m in 0..z_dim {
                        let off = n_coords + m;
                        z_w[m] = (w0 * knot_val(pw.seg_lo, off) + w1 * knot_val(pw.seg_hi, off))
                            .clamp(-MAX_Z_HEAD_ABS_F64, MAX_Z_HEAD_ABS_F64);
                    }
                    let applied = apply_afars_targets_to_model_f64(
                        board_model,
                        &base_eval_cfg,
                        &target_kinds[..n_coords],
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
                        &target_kinds[..n_coords],
                        &theta_w,
                    );
                    if let Some(fi0) = knot_to_free[pw.seg_lo] {
                        let base = fi0 * per_knot_dim;
                        let s0 = pw.norm_weight * w0;
                        for i in 0..n_coords {
                            grad_out[base + i] += s0 * g_th[i];
                        }
                        for m in 0..z_dim {
                            grad_out[base + n_coords + m] += s0 * g_z[m];
                        }
                    }
                    if let Some(fi1) = knot_to_free[pw.seg_hi] {
                        let base = fi1 * per_knot_dim;
                        let s1 = pw.norm_weight * w1;
                        for i in 0..n_coords {
                            grad_out[base + i] += s1 * g_th[i];
                        }
                        for m in 0..z_dim {
                            grad_out[base + n_coords + m] += s1 * g_z[m];
                        }
                    }
                }

                // Bandwidth-weighted second-difference curvature smoothness regularizer: stiffens
                // inversely with minimum knot bandwidth `knot_bw` on frequency/harmonic-sensitive
                // coordinates (`StripL`, `StripS`, `z_head`), leaving pure frequency-flat scalar gains
                // (`Slot31`, `StripLog2Gain`) free to track nonlinear gain tapers on narrowband outer
                // segments without HF nullspace overfitting.
                for j in 1..n_knots.saturating_sub(1) {
                    let h0 = (knots[j] - knots[j - 1]).max(1.0e-3);
                    let h1 = (knots[j + 1] - knots[j]).max(1.0e-3);
                    let inv_h0 = 1.0 / h0;
                    let inv_h1 = 1.0 / h1;
                    let min_bw = knot_bw[j - 1].min(knot_bw[j]).min(knot_bw[j + 1]);
                    let curv_hf = SPLINE_CURV_LAMBDA / min_bw.max(MIN_KNOT_BW_FLOOR);
                    for off in 0..per_knot_dim {
                        let hf_sens = off >= n_coords
                            || matches!(
                                target_kinds[off],
                                AfarsTargetKind::StripL { .. } | AfarsTargetKind::StripS { .. }
                            );
                        let lam = if hf_sens {
                            if min_bw < 0.35 {
                                curv_hf * 2.5
                            } else {
                                curv_hf
                            }
                        } else if lock_z_head_zero
                            || is_dora_scalar_gain_coord(
                                &target_kinds[..n_coords],
                                off,
                                lock_dora_head0,
                            )
                        {
                            SPLINE_CURV_LAMBDA * 0.25
                        } else {
                            SPLINE_CURV_LAMBDA
                        };
                        let ym = knot_val(j - 1, off);
                        let y0 = knot_val(j, off);
                        let yp = knot_val(j + 1, off);
                        let diff = (yp - y0) * inv_h1 - (y0 - ym) * inv_h0;
                        total_loss += 0.5 * lam * diff * diff;
                        let c = lam * diff;
                        if let Some(fi) = knot_to_free[j + 1] {
                            grad_out[fi * per_knot_dim + off] += c * inv_h1;
                        }
                        if let Some(fi) = knot_to_free[j] {
                            grad_out[fi * per_knot_dim + off] += c * (-inv_h1 - inv_h0);
                        }
                        if let Some(fi) = knot_to_free[j - 1] {
                            grad_out[fi * per_knot_dim + off] += c * inv_h0;
                        }
                    }
                }
                for (fi, &ki) in free_knot_idxs.iter().enumerate() {
                    let inv_bw = 1.0 / knot_bw[ki].max(MIN_KNOT_BW_FLOOR);
                    let anc_hf = SPLINE_ANCHOR_LAMBDA * inv_bw * inv_bw;
                    let base = fi * per_knot_dim;
                    for off in 0..per_knot_dim {
                        let hf_sens = off >= n_coords
                            || matches!(
                                target_kinds[off],
                                AfarsTargetKind::StripL { .. } | AfarsTargetKind::StripS { .. }
                            );
                        let anc_lam = if hf_sens {
                            anc_hf
                        } else if lock_z_head_zero
                            || is_dora_scalar_gain_coord(
                                &target_kinds[..n_coords],
                                off,
                                lock_dora_head0,
                            )
                        {
                            SPLINE_ANCHOR_LAMBDA * 0.1
                        } else {
                            SPLINE_ANCHOR_LAMBDA
                        };
                        let i = base + off;
                        let d = x_cur[i] - sp_anchor[i];
                        total_loss += 0.5 * anc_lam * d * d;
                        grad_out[i] += anc_lam * d;
                    }
                }
                if lock_dora_head0 && z_dim > 0 {
                    for fi in 0..n_free {
                        grad_out[fi * per_knot_dim + n_coords] = 0.0;
                    }
                }
                Ok(total_loss)
            },
        )?;
    }

    // Emit canonical `AFARS` knot `PerSettingSolveResult`s with exact pullback factors evaluated
    // at each knot's nearest active sweep window.
    let mut results = Vec::with_capacity(n_free);
    for (fi, &ki) in free_knot_idxs.iter().enumerate() {
        let base = fi * per_knot_dim;
        let mut theta_k: Vec<f64> = sp_x[base..base + n_coords].to_vec();
        if lock_z_head_zero && !cfg.is_stereo {
            let slot0 = target_kinds[..n_coords]
                .iter()
                .position(|k| matches!(k, AfarsTargetKind::Slot31 { ch: 0 }))
                .map(|idx| theta_k[idx]);
            if let Some(v0) = slot0 {
                for (idx, k) in target_kinds[..n_coords].iter().enumerate() {
                    if matches!(k, AfarsTargetKind::Slot31 { ch: 1 }) {
                        theta_k[idx] = v0;
                    }
                }
            }
        }
        let mut z_k = [0.0_f64; AFARS_Z_HEAD_DIM];
        if z_dim > 0 {
            z_k.copy_from_slice(&sp_x[base + n_coords..base + per_knot_dim]);
        }

        let u_k = knots[ki];
        let nearest_idx = prep_windows
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| (a.u_val - u_k).abs().total_cmp(&(b.u_val - u_k).abs()))
            .map_or(0, |(idx, _)| idx);
        let pw = &mut prep_windows[nearest_idx];
        let applied = apply_afars_targets_to_model_f64(
            board_model,
            &base_eval_cfg,
            &target_kinds[..n_coords],
            &theta_k,
            &z_k,
        );
        let (fwd, _) = eval_v5_model_forward_carrying_state(
            &applied.model,
            pw.dry_l,
            pw.dry_r,
            &applied.eval_cfg,
            pw.carry_in.as_ref(),
        )?;
        let win_loss =
            pw.eval_window_loss_and_adjoint(&fwd.out_l, &fwd.out_r, uatt_weights, None, None)?;
        let (mut hess_diag, pullback_b_rows) = if pw.is_muted {
            (vec![1.0_f64; n_coords], Vec::new())
        } else {
            build_uatt_pullback_factors(
                board_model,
                &applied,
                pw.dry_l,
                pw.dry_r,
                &fwd.out_l,
                &fwd.out_r,
                &mut pw.uatt_eval,
                uatt_weights,
                &target_kinds[..n_coords],
                &theta_k,
                pw.carry_in.as_ref(),
                &[],
            )
        };
        if lock_z_head_zero {
            for h in &mut hess_diag {
                *h = h.max(1.0);
            }
        }

        let mut u_norm = axis.base_u_norm;
        u_norm[axis.ctrl_idx] = u_k as f32;
        let mut z_head_hat_per_strip = [[0.0_f32; AFARS_Z_HEAD_DIM]; SONA_V5_MAX_STRIPS];
        let mut z_head_prec = [[0.0_f32; AFARS_Z_HEAD_DIM]; SONA_V5_MAX_STRIPS];
        let z_prec_val = if lock_z_head_zero {
            1.0e-4_f32
        } else {
            1.0_f32
        };
        for m in 0..AFARS_Z_HEAD_DIM {
            z_head_hat_per_strip[0][m] = z_k[m] as f32;
            z_head_prec[0][m] = z_prec_val;
        }
        let is_switch_flip = (0..meta.num_controls.min(16))
            .any(|c| meta.is_switch(c) && axis.switch_opts[c] != meta.default_switch_opts[c]);
        results.push(PerSettingSolveResult {
            stem_index: stem.stem_index,
            is_reference_pivot: false,
            is_sweep: true,
            is_switch_flip,
            enabled: stem.enabled,
            stem_weight: stem.stem_weight,
            switch_opts: axis.switch_opts,
            u_norm,
            uatt_loss: win_loss,
            target_ids: target_ids[..n_coords].to_vec(),
            theta_hat_delta: theta_k,
            z_head_hat_per_strip,
            z_head_prec,
            hess_diag,
            pullback_b_rows,
        });
    }

    Ok(results)
}

#[cfg(test)]
mod tests {
    use core::f64::consts::TAU;

    use dnam_vm::bin::{ControlClampDescriptorWire, DNBN_FLAG_STEREO_OUT};
    use dnam_vm::control::ControlClampDescriptor;

    use super::super::super::stem::AfarsControlMeta;
    use super::*;
    use crate::solver::afars::assemble::{
        AfarsAssemblyConfig, assemble_afars_from_solved_settings,
    };
    use crate::solver::afars::board::{CircuitUnionBoardConfig, build_simo_circuit_union_board};
    use crate::solver::afars::ctrl_latch::eval_v5_afars_stationary_forward;
    use crate::solver::afars::homotopy::solve_stems_two_wave_homotopy;
    use crate::solver::afars::router::route_controls_from_audio_observables;
    use crate::solver::booster::set_strip_unity_passthrough;

    fn make_broadband_multisine(n: usize, sr: f64, seed: u64) -> Vec<f64> {
        let mut out = vec![0.0_f64; n];
        let mut state = seed;
        let freqs = [
            63.0, 110.0, 196.0, 330.0, 587.0, 1_046.0, 1_864.0, 3_322.0, 5_919.0, 10_548.0,
            15_800.0,
        ];
        for &f in &freqs {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            let phi = ((state >> 33) as f64 / (u32::MAX as f64)) * TAU;
            for (i, dst) in out.iter_mut().enumerate() {
                *dst += (0.045) * (TAU * f * (i as f64) / sr + phi).sin();
            }
        }
        out
    }

    fn synth_parametric_drive(
        dry: &[f64],
        u0_fn: impl Fn(usize) -> f64,
        u1_fn: impl Fn(usize) -> f64,
        sw: u8,
    ) -> Vec<f64> {
        let pdc = crate::CORE_PDC_BYPASS_1X;
        let mut out = vec![0.0_f64; dry.len()];
        let pole = if sw == 1 { 0.45 } else { 0.0 };
        let mut lp = 0.0_f64;
        for (i, &x) in dry.iter().enumerate() {
            let gain = 0.65 + 0.25 * u0_fn(i);
            let trim = 0.85 + 0.15 * u1_fn(i);
            let d = gain * x;
            let nl = trim * (d - 0.04 * d * d * d);
            lp = (1.0 - pole) * nl + pole * lp;
            if i + pdc < out.len() {
                out[i + pdc] = lp;
            }
        }
        out
    }

    fn phase_lock_db(pred: &[f64], tgt: &[f64], warmup: usize) -> f64 {
        let mut err = 0.0_f64;
        let mut ref_e = 1.0e-12_f64;
        for (&p, &t) in pred[warmup..].iter().zip(&tgt[warmup..]) {
            let d = p - t;
            err += d * d;
            ref_e += t * t;
        }
        10.0 * (err / ref_e).max(1.0e-12).log10()
    }

    fn make_desc_wire(is_sw: bool) -> ControlClampDescriptorWire {
        let d = if is_sw {
            ControlClampDescriptor {
                ctrl_kind: 1,
                active_options_mask: 0b11,
                default_val: 0.0,
                safe_min_base: 0.0,
                safe_max_base: 1.0,
                scale_norm: 1.0,
                offset_norm: 0.0,
                ..ControlClampDescriptor::default()
            }
        } else {
            ControlClampDescriptor {
                ctrl_kind: 0,
                lobatto_degree: 2,
                safe_min_base: -1.0,
                safe_max_base: 1.0,
                scale_norm: 1.0,
                offset_norm: 0.0,
                ..ControlClampDescriptor::default()
            }
        };
        d.to_wire()
    }

    #[test]
    fn test_coupled_1d_sweep_prevents_narrowband_hf_overfit_and_fits_holdout() {
        let sr = 48_000.0;
        let n = 16_000;
        // 4-regime dry excitation: broadband [0..10_000), chirp [10_000..13_000), narrowband 196/293 Hz [13_000..16_000).
        let bb = make_broadband_multisine(n, sr, 0xCAFE_BABE_0001);
        let mut dry = vec![0.0_f64; n];
        for i in 0..n {
            let t = (i as f64) / sr;
            dry[i] = if i < 10_000 {
                bb[i]
            } else if i < 13_000 {
                0.28 * (TAU * (220.0 + 1_200.0 * ((i - 10_000) as f64 / 3_000.0)) * t).sin()
            } else {
                0.25 * (TAU * 196.0 * t).sin() + 0.20 * (TAU * 293.0 * t).sin()
            };
        }

        let y_star = synth_parametric_drive(&dry, |_| 0.0, |_| 0.0, 0);
        let y_sw1 = synth_parametric_drive(&dry[..4_096], |_| 0.0, |_| 0.0, 1);
        let y_swp0 = synth_parametric_drive(
            &dry,
            |i| -1.0 + 2.0 * (i as f64) / ((n - 1) as f64),
            |_| 0.0,
            0,
        );
        let y_swp1 = synth_parametric_drive(
            &dry,
            |_| 0.0,
            |i| -1.0 + 2.0 * (i as f64) / ((n - 1) as f64),
            0,
        );

        let mk_wins = |ctrl_idx: usize| -> Vec<SweepWindowSlice> {
            let starts = [0_usize, 2_400, 5_000, 7_600, 11_000, 14_400];
            starts
                .into_iter()
                .map(|s| {
                    let e = (s + 1_536).min(n);
                    let mid = (s + e) / 2;
                    let u_val = (-1.0 + 2.0 * (mid as f64) / ((n - 1) as f64)) as f32;
                    let mut u = [0.0_f32; 16];
                    u[ctrl_idx] = u_val;
                    SweepWindowSlice {
                        start_frame: s,
                        end_frame: e,
                        switch_opts: [0; 16],
                        u_norm: u,
                        weight: 1.0,
                    }
                })
                .collect()
        };
        let wins0 = mk_wins(0);
        let wins1 = mk_wins(1);

        let descs = vec![
            make_desc_wire(false),
            make_desc_wire(false),
            make_desc_wire(true),
        ];
        let meta = AfarsControlMeta::from_descriptors(&descs);

        // Converged ReferencePivot seed (exact linear direct dry `0.5525` + staggered Strip 0).
        let mut seed = SonaV5ModelF64::new(sr);
        seed.oversample_factor = 1;
        seed.header_flags &= !DNBN_FLAG_STEREO_OUT;
        set_strip_unity_passthrough(&mut seed.strips[0]);
        seed.strips[0].w_ro_lr = [[0.0; 28]; 2];
        seed.g_di_lr = [0.5525, 0.5525];
        seed.controls = descs;

        let stems = [
            AfarsControlStem {
                stem_index: 0,
                is_reference_pivot: true,
                is_sweep: false,
                enabled: true,
                stem_weight: 1.0,
                switch_opts: [0; 16],
                u_norm: [0.0; 16],
                dry_l: &dry[..4_096],
                dry_r: &dry[..4_096],
                target_l: &y_star[..4_096],
                target_r: &y_star[..4_096],
                sweep_windows: &[],
                freeze_hold_window: None,
            },
            AfarsControlStem {
                stem_index: 1,
                is_reference_pivot: false,
                is_sweep: false,
                enabled: true,
                stem_weight: 1.0,
                switch_opts: {
                    let mut sw = [0_u8; 16];
                    sw[2] = 1;
                    sw
                },
                u_norm: [0.0; 16],
                dry_l: &dry[..4_096],
                dry_r: &dry[..4_096],
                target_l: &y_sw1,
                target_r: &y_sw1,
                sweep_windows: &[],
                freeze_hold_window: None,
            },
            AfarsControlStem {
                stem_index: 2,
                is_reference_pivot: false,
                is_sweep: true,
                enabled: true,
                stem_weight: 1.0,
                switch_opts: [0; 16],
                u_norm: [0.0; 16],
                dry_l: &dry,
                dry_r: &dry,
                target_l: &y_swp0,
                target_r: &y_swp0,
                sweep_windows: &wins0,
                freeze_hold_window: None,
            },
            AfarsControlStem {
                stem_index: 3,
                is_reference_pivot: false,
                is_sweep: true,
                enabled: true,
                stem_weight: 1.0,
                switch_opts: [0; 16],
                u_norm: [0.0; 16],
                dry_l: &dry,
                dry_r: &dry,
                target_l: &y_swp1,
                target_r: &y_swp1,
                sweep_windows: &wins1,
                freeze_hold_window: None,
            },
        ];

        let board = build_simo_circuit_union_board(
            Some(&seed),
            &stems,
            &meta,
            CircuitUnionBoardConfig {
                tier: Tier::Lite,
                sample_rate_hz: sr,
                oversample_factor: 1,
                is_stereo: false,
                target_pdc_samples: crate::CORE_PDC_BYPASS_1X,
                ..CircuitUnionBoardConfig::default()
            },
        )
        .unwrap();
        let routing =
            route_controls_from_audio_observables(&board, &stems, &meta, Tier::Lite, false);
        let h_cfg = AfarsHomotopyConfig {
            tier: Tier::Lite,
            sample_rate_hz: sr,
            oversample_factor: 1,
            is_stereo: false,
            max_iters_per_setting: 32,
            ..AfarsHomotopyConfig::default()
        };
        let mut h_res =
            solve_stems_two_wave_homotopy(&board.board_model, &stems, &meta, &routing, &h_cfg)
                .unwrap();
        for s in &mut h_res.settings {
            if s.is_reference_pivot {
                s.theta_hat_delta.fill(0.0);
                s.z_head_hat_per_strip = [[0.0; AFARS_Z_HEAD_DIM]; SONA_V5_MAX_STRIPS];
            }
        }
        let asm = assemble_afars_from_solved_settings(
            &board.board_model,
            &h_res.settings,
            &meta,
            &h_res.sweep_summaries,
            &AfarsAssemblyConfig {
                tier: Tier::Lite,
                verify_board_digest: true,
                enable_cliques: true,
                enable_origin_shift: false,
            },
        )
        .unwrap();

        // Evaluate unseen broadband holdout across L4 interior/corners, switch, and L6 corners.
        let hold_dry = make_broadband_multisine(4_096, sr, 0xDEAD_BEEF_9999);
        let eval_cfg = SonaV5EvalConfig {
            tier: Tier::Lite,
            sample_rate_hz: sr,
            oversample_factor: 1,
            ..SonaV5EvalConfig::default()
        };
        let cases: &[(&str, f32, f32, u8, f64)] = &[
            ("l4_drive_hi", 0.57, 0.0, 0, -28.0),
            ("l4_drive_corner", 1.0, 0.0, 0, -28.0),
            ("l4_trim_hi", 0.0, 0.57, 0, -32.0),
            ("l4_trim_corner", 0.0, 1.0, 0, -32.0),
            ("l3_switch_1", 0.0, 0.0, 1, -23.0),
            ("l6_same", 1.0, 1.0, 0, -24.0),
            ("l6_opposed", 1.0, -1.0, 0, -24.0),
            ("l6_switch_drive_trim", 0.62, 0.62, 1, -23.0),
        ];
        let mut summary = String::new();
        let mut any_fail = false;
        for &(name, u0, u1, sw, gate_db) in cases {
            let tgt = synth_parametric_drive(&hold_dry, |_| f64::from(u0), |_| f64::from(u1), sw);
            let mut u = [0.0_f32; 16];
            u[0] = u0;
            u[1] = u1;
            let mut sw_opts = [0_u8; 16];
            sw_opts[2] = sw;
            let fwd = eval_v5_afars_stationary_forward(
                &asm.model, &sw_opts, &u, &hold_dry, &hold_dry, &eval_cfg,
            )
            .unwrap();
            let pl = phase_lock_db(&fwd.out_l, &tgt, 256);
            summary.push_str(&format!("{name}={pl:.2}dB (gate {gate_db:.1}dB); "));
            if pl > gate_db {
                any_fail = true;
            }
        }
        assert!(!any_fail, "coupled 1D sweep holdout failed: {summary}");
    }
}
