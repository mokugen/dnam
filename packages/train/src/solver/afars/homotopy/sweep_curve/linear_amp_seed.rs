//! Closed-form linear-amplitude `z_head` + `GDi` pre-seeding for `MODE_A_SWEEP` stems
//! (`ADR-0030`, `REQ-1.6`, `ref[train.pipeline.control-projection-fit]`).
//!
//! When a sweep stem varies overall output amplitude (such as a deep-mute `Master = 0%..100%`
//! taper or an interior-anchored Halton sweep whose companion `Master` departs from the Reference
//! Pivot `w*`), projects `w_ro_board[0]` onto `w_ro_head[0..8]` and regresses per-window
//! board-to-target amplitude ratios `alpha_w - 1.0 = a0 + a1 * du` in closed form (`< 1 ms`)
//! before Pass A L-BFGS runs—only activating when the linear-amplitude fit reduces multi-window
//! waveform MSE by at least `50%`.

use dnam_kernels::SONA_V5_FEATURES_PER_STRIP;
use dnam_vm::bin::{AFARS_Z_HEAD_DIM, AfarsTargetKind};

use crate::linalg::cholesky::solve_uplo_u_cholesky;
use crate::solver::eval::{SonaV5EvalConfig, eval_v5_model_forward_carrying_state};
use crate::solver::model::SonaV5ModelF64;
use crate::wide_gram::{uplo_u_index, uplo_u_packed_len};

use super::axis::PreparedSweepWindow;

const MAX_Z_HEAD_ABS_F64: f64 = 15.5;
const MIN_MSE_REDUCTION_RATIO: f64 = 0.50;

/// Solves `W_head^T W_head * z = W_head^T * w_ro_lr` on `Strip 0` (`< 0.02 ms`). Returns `Some(z)`
/// when `w_ro_lr` lies accurately inside `span(w_ro_head)` (`relative residual <= 15%`).
fn solve_strip0_unit_scale_z_dir(board_model: &SonaV5ModelF64) -> Option<[f64; AFARS_Z_HEAD_DIM]> {
    let st0 = &board_model.strips[0];
    let base_sq: f64 = st0.w_ro_lr.iter().flatten().map(|&v| v * v).sum();
    if base_sq <= 1.0e-12 {
        return None;
    }
    let mut gram = vec![0.0_f64; uplo_u_packed_len(AFARS_Z_HEAD_DIM)];
    let mut rhs = [0.0_f64; AFARS_Z_HEAD_DIM];
    let mut max_d = 0.0_f64;
    for c in 0..AFARS_Z_HEAD_DIM {
        let mut r_dot = 0.0_f64;
        for ch in 0..2 {
            for f in 0..SONA_V5_FEATURES_PER_STRIP {
                r_dot += st0.w_ro_head[c][ch][f] * st0.w_ro_lr[ch][f];
            }
        }
        rhs[c] = r_dot;
        for r in 0..=c {
            let mut dot = 0.0_f64;
            for ch in 0..2 {
                for f in 0..SONA_V5_FEATURES_PER_STRIP {
                    dot += st0.w_ro_head[r][ch][f] * st0.w_ro_head[c][ch][f];
                }
            }
            gram[uplo_u_index(r, c)] = dot;
            if r == c {
                max_d = max_d.max(dot);
            }
        }
    }
    if max_d <= 1.0e-12 {
        return None;
    }
    let sol = solve_uplo_u_cholesky(&gram, &rhs, (max_d * 1.0e-8).max(1.0e-12)).ok()?;
    let mut z_dir = [0.0_f64; AFARS_Z_HEAD_DIM];
    for m in 0..AFARS_Z_HEAD_DIM {
        if !sol[m].is_finite() {
            return None;
        }
        z_dir[m] = sol[m];
    }
    let mut err_sq = 0.0_f64;
    for ch in 0..2 {
        for f in 0..SONA_V5_FEATURES_PER_STRIP {
            let mut recon = 0.0_f64;
            for (m, &zm) in z_dir.iter().enumerate() {
                recon += zm * st0.w_ro_head[m][ch][f];
            }
            let d = recon - st0.w_ro_lr[ch][f];
            err_sq += d * d;
        }
    }
    (err_sq <= 0.0225 * base_sq).then_some(z_dir)
}

/// Seeds Pass A's `(lin_c0, lin_c1)` along the exact `Strip 0` linear-amplitude direction in
/// `z_head[0..8]` and `GDi[0..2]` whenever a linear-amplitude affine model `alpha(u) = 1 + a0 + a1 * du`
/// explains at least `50%` of the multi-window board-to-target waveform MSE (`< 1 ms`).
#[allow(clippy::too_many_arguments)]
pub(super) fn seed_linear_amplitude_pass_a(
    board_model: &SonaV5ModelF64,
    prep_windows: &[PreparedSweepWindow<'_>],
    base_eval_cfg: &SonaV5EvalConfig,
    target_kinds: &[AfarsTargetKind],
    bounds: &[(f64, f64)],
    pin_anchor_zero: bool,
    is_stereo: bool,
    lin_c0: &mut [f64],
    lin_c1: &mut [f64],
) -> bool {
    let n_coords = target_kinds.len().min(bounds.len());
    if lin_c0.len() < n_coords + AFARS_Z_HEAD_DIM || lin_c1.len() < n_coords + AFARS_Z_HEAD_DIM {
        return false;
    }
    let Some(z_dir) = solve_strip0_unit_scale_z_dir(board_model) else {
        return false;
    };

    let mut samples: Vec<(f64, f64, f64, f64, f64, f64)> = Vec::with_capacity(prep_windows.len());
    // Each entry: (du, norm_weight, delta_alpha, num_yb_yt, den_yb_yb, err0_sq)
    for pw in prep_windows {
        let Ok((fwd0, _)) = eval_v5_model_forward_carrying_state(
            board_model,
            pw.dry_l,
            pw.dry_r,
            base_eval_cfg,
            pw.carry_in.as_ref(),
        ) else {
            continue;
        };
        let n_out = fwd0.out_l.len().min(pw.tgt_l.len());
        let w = pw.warmup.min(n_out);
        if n_out.saturating_sub(w) < 64 {
            continue;
        }
        let mut num = 0.0_f64;
        let mut den = 0.0_f64;
        let mut err0 = 0.0_f64;
        let mut yt_sq = 0.0_f64;
        for i in w..n_out {
            let bl = fwd0.out_l[i];
            let tl = if pw.is_muted { 0.0 } else { pw.tgt_l[i] };
            num += bl * tl;
            den += bl * bl;
            yt_sq += tl * tl;
            err0 += (tl - bl) * (tl - bl);
            if is_stereo {
                let br = fwd0.out_r[i];
                let tr = if pw.is_muted { 0.0 } else { pw.tgt_r[i] };
                num += br * tr;
                den += br * br;
                yt_sq += tr * tr;
                err0 += (tr - br) * (tr - br);
            }
        }
        if den <= 1.0e-12 {
            continue;
        }
        let alpha = if pw.is_muted {
            0.0
        } else {
            (num / den).clamp(0.0, 4.0)
        };
        let corr = if pw.is_muted || yt_sq <= 1.0e-12 {
            1.0
        } else {
            num / (den.sqrt() * yt_sq.sqrt())
        };
        if !pw.is_muted && corr < 0.45 {
            continue;
        }
        samples.push((pw.du, pw.norm_weight, alpha - 1.0, num, den, err0));
    }
    if samples.len() < 2 {
        return false;
    }

    // Weighted linear regression: `delta_alpha(du) = a0 + a1 * du` (with `a0 = 0` if pinned).
    let (a0, a1) = if pin_anchor_zero {
        let mut s_dd = 0.0_f64;
        let mut s_dy = 0.0_f64;
        for &(du, wt, da, _, _, _) in &samples {
            s_dd += wt * du * du;
            s_dy += wt * du * da;
        }
        if s_dd <= 1.0e-8 {
            return false;
        }
        (0.0, (s_dy / s_dd).clamp(-4.0, 4.0))
    } else {
        let mut s00 = 0.0_f64;
        let mut s01 = 0.0_f64;
        let mut s11 = 0.0_f64;
        let mut r0 = 0.0_f64;
        let mut r1 = 0.0_f64;
        for &(du, wt, da, _, _, _) in &samples {
            s00 += wt;
            s01 += wt * du;
            s11 += wt * du * du;
            r0 += wt * da;
            r1 += wt * du * da;
        }
        let det = s00 * s11 - s01 * s01;
        if det.abs() <= 1.0e-10 {
            return false;
        }
        let c0 = ((s11 * r0 - s01 * r1) / det).clamp(-4.0, 4.0);
        let c1 = ((s00 * r1 - s01 * r0) / det).clamp(-4.0, 4.0);
        (c0, c1)
    };

    if a0.abs() + a1.abs() < 0.05 {
        return false;
    }

    // Accept the closed-form linear-amplitude seed strictly when it reduces weighted waveform MSE
    // relative to the unshifted board by >= 50%.
    let mut err_base_total = 0.0_f64;
    let mut err_fit_total = 0.0_f64;
    for &(du, wt, _, num, den, err0) in &samples {
        let a_pred = (1.0 + a0 + a1 * du).clamp(0.0, 4.0);
        // `||yt - a * yb||^2 = ||yt - yb||^2 + (a - 1)^2 * ||yb||^2 - 2*(a - 1)*(dot(yb, yt) - ||yb||^2)`.
        let da = a_pred - 1.0;
        let err_pred = (err0 + da * da * den - 2.0 * da * (num - den)).max(0.0);
        err_base_total += wt * err0;
        err_fit_total += wt * err_pred;
    }
    if err_base_total <= 1.0e-12 || err_fit_total > (1.0 - MIN_MSE_REDUCTION_RATIO) * err_base_total
    {
        return false;
    }

    for m in 0..AFARS_Z_HEAD_DIM {
        if !pin_anchor_zero {
            lin_c0[n_coords + m] = (a0 * z_dir[m]).clamp(-MAX_Z_HEAD_ABS_F64, MAX_Z_HEAD_ABS_F64);
        }
        lin_c1[n_coords + m] = (a1 * z_dir[m]).clamp(-MAX_Z_HEAD_ABS_F64, MAX_Z_HEAD_ABS_F64);
    }
    for (i, &kind) in target_kinds.iter().enumerate().take(n_coords) {
        if let AfarsTargetKind::GDi { ch } = kind
            && usize::from(ch) < 2
            && board_model.g_di_lr[usize::from(ch)].abs() > 1.0e-6
        {
            let g_base = board_model.g_di_lr[usize::from(ch)];
            if !pin_anchor_zero {
                lin_c0[i] = (a0 * g_base).clamp(bounds[i].0, bounds[i].1);
            }
            lin_c1[i] = (a1 * g_base).clamp(bounds[i].0, bounds[i].1);
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::solver::afars::assemble::origin_shift::ensure_strip_linear_mute_head_span;

    #[test]
    fn test_solve_strip0_unit_scale_z_dir_recovers_exact_linear_mute_basis() {
        let mut board = SonaV5ModelF64::new(48_000.0);
        board.strips[0].w_ro_lr[0][16] = 0.8;
        board.strips[0].w_ro_lr[1][16] = 0.8;
        board.strips[0].w_ro_lr[0][20] = -0.25;
        ensure_strip_linear_mute_head_span(&mut board.strips[0]);
        let z_dir = solve_strip0_unit_scale_z_dir(&board).expect("unit scale dir");
        assert!((z_dir[0] - 1.0).abs() < 1.0e-6);
        for &zk in &z_dir[1..] {
            assert!(zk.abs() < 1.0e-6);
        }
    }
}
