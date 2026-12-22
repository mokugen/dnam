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

use super::super::z_head_varpro::{
    RADIAL_GATE_LOCK_DB, find_strip0_log2_gain_index, has_scalar_gain_target,
    head0_base_alignment_ratio,
};
use super::axis::{PreparedSweepWindow, normalized_linear_fit_rmse};

const MAX_Z_HEAD_ABS_F64: f64 = 15.5;
const MIN_MSE_REDUCTION_RATIO: f64 = 0.50;

/// Outcome of [`seed_linear_amplitude_pass_a`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct LinearAmpSeedOutcome {
    /// True when `PiSSA-DoRA` Head `0` must be pinned to `0.0` across Pass A and Pass B so radial
    /// gain rides multiplicative `StripLog2Gain` / `Slot31` instead of colliding additively with
    /// spectral switch voicings (`ADR-0030`).
    pub lock_dora_head0: bool,
    /// True when closed-form linear-amplitude regression reduced multi-window MSE by `>= 50%`
    /// and wrote initial values into `(lin_c0, lin_c1)`.
    pub seeded: bool,
    /// When `lock_dora_head0 && seeded` and the observed sweep taper is closer to linear amplitude
    /// than log2-linear, holds `(a0, a1, o0, o1)` so Pass B initializes scalar-gain knots along
    /// the exact concave `log2(1 + a0 + a1 * du)` curve instead of Pass A's straight-line tangent.
    pub dora_concave_taper: Option<(f64, f64, f64, f64)>,
}

/// Adjusts Pass B's scalar-gain free-knot initialization and anchor from Pass A's straight-line
/// log2 tangent onto the exact concave `log2(1 + a0 + a1 * du)` taper curve when `PiSSA-DoRA`
/// Head-0 radial locking maps a linear-amplitude sweep onto multiplicative log2 gain (`ADR-0030`).
#[inline]
pub(super) fn dora_concave_gain_knot_delta(
    target_kinds: &[AfarsTargetKind],
    coord_idx: usize,
    du_k: f64,
    taper: Option<(f64, f64, f64, f64)>,
) -> f64 {
    let Some((a0, a1, o0, o1)) = taper else {
        return 0.0;
    };
    let is_gain_coord = find_strip0_log2_gain_index(target_kinds).map_or(
        matches!(target_kinds[coord_idx], AfarsTargetKind::Slot31 { .. }),
        |g0| coord_idx == g0,
    );
    if !is_gain_coord {
        return 0.0;
    }
    (1.0 + a0 + a1 * du_k).max(0.125).log2() - (o0 + o1 * du_k)
}

/// Returns `true` when `coord_idx` is a frequency-flat scalar gain target whose curvature/anchor
/// stiffness should match `Slot31` sweeps under `PiSSA-DoRA` Head-0 locking.
#[inline]
pub(super) fn is_dora_scalar_gain_coord(
    target_kinds: &[AfarsTargetKind],
    coord_idx: usize,
    lock_dora_head0: bool,
) -> bool {
    lock_dora_head0
        && coord_idx < target_kinds.len()
        && matches!(
            target_kinds[coord_idx],
            AfarsTargetKind::StripLog2Gain { .. } | AfarsTargetKind::Slot31 { .. }
        )
}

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

/// Regresses weighted linear `(c0, c1)` for `y(du) = c0 + c1 * du` (`c0 = 0` when pinned).
fn fit_weighted_line(pts: &[(f64, f64, f64)], pin_anchor_zero: bool) -> Option<(f64, f64)> {
    if pin_anchor_zero {
        let mut s_dd = 0.0_f64;
        let mut s_dy = 0.0_f64;
        for &(du, wt, y) in pts {
            s_dd += wt * du * du;
            s_dy += wt * du * y;
        }
        if s_dd <= 1.0e-8 {
            return None;
        }
        Some((0.0, (s_dy / s_dd).clamp(-4.0, 4.0)))
    } else {
        let (mut s00, mut s01, mut s11, mut r0, mut r1) = (0.0_f64, 0.0, 0.0, 0.0, 0.0);
        for &(du, wt, y) in pts {
            s00 += wt;
            s01 += wt * du;
            s11 += wt * du * du;
            r0 += wt * y;
            r1 += wt * du * y;
        }
        let det = s00 * s11 - s01 * s01;
        if det.abs() <= 1.0e-10 {
            return None;
        }
        let c0 = ((s11 * r0 - s01 * r1) / det).clamp(-4.0, 4.0);
        let c1 = ((s00 * r1 - s01 * r0) / det).clamp(-4.0, 4.0);
        Some((c0, c1))
    }
}

/// Evaluates `PiSSA-DoRA` Head-`0` radial-lock eligibility across all sweep windows and seeds
/// Pass A's `(lin_c0, lin_c1)` along the exact `Strip 0` amplitude direction whenever a
/// linear-amplitude affine model explains `>= 50%` of the multi-window waveform MSE (`< 1 ms`).
///
/// On unmuted non-inverting sweeps (`>= -12 dB` vs board on every window) with `PiSSA-DoRA`
/// Head `0` and `StripLog2Gain { strip: 0 }` / `Slot31` routed, seeds multiplicative log2 gain
/// directly and returns `lock_dora_head0 = true` so `z_head[0]` remains pinned at `0.0`.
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
) -> LinearAmpSeedOutcome {
    let n_coords = target_kinds.len().min(bounds.len());
    if lin_c0.len() < n_coords + AFARS_Z_HEAD_DIM || lin_c1.len() < n_coords + AFARS_Z_HEAD_DIM {
        return LinearAmpSeedOutcome {
            lock_dora_head0: false,
            seeded: false,
            dora_concave_taper: None,
        };
    }

    let companion_z0_active = !pin_anchor_zero && lin_c0[n_coords].abs() > 1.0e-6;
    let dora_eligible = !prep_windows.is_empty()
        && !companion_z0_active
        && has_scalar_gain_target(&target_kinds[..n_coords])
        && head0_base_alignment_ratio(board_model).is_some();
    let mut all_windows_dora_safe = dora_eligible;

    let mut samples: Vec<(f64, f64, f64, f64, f64, f64)> = Vec::with_capacity(prep_windows.len());
    // Each entry: (du, norm_weight, alpha, num_yb_yt, den_yb_yb, err0_sq)
    for pw in prep_windows {
        if pw.is_muted {
            all_windows_dora_safe = false;
        }
        let Ok((fwd0, _)) = eval_v5_model_forward_carrying_state(
            board_model,
            pw.dry_l,
            pw.dry_r,
            base_eval_cfg,
            pw.carry_in.as_ref(),
        ) else {
            all_windows_dora_safe = false;
            continue;
        };
        let n_out = fwd0.out_l.len().min(pw.tgt_l.len());
        let w = pw.warmup.min(n_out);
        if n_out.saturating_sub(w) < 64 {
            all_windows_dora_safe = false;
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
        if all_windows_dora_safe {
            let rel_db = if yt_sq > 1.0e-18 {
                10.0 * (yt_sq / den).log10()
            } else {
                -120.0
            };
            if !rel_db.is_finite() || rel_db < RADIAL_GATE_LOCK_DB || num < 0.0 {
                all_windows_dora_safe = false;
            }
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
        samples.push((pw.du, pw.norm_weight, alpha, num, den, err0));
    }
    let lock_dora_head0 = all_windows_dora_safe;
    if lock_dora_head0 {
        lin_c0[n_coords] = 0.0;
        lin_c1[n_coords] = 0.0;
    }
    if samples.len() < 2 {
        return LinearAmpSeedOutcome {
            lock_dora_head0,
            seeded: false,
            dora_concave_taper: None,
        };
    }

    let z_dir_opt = if lock_dora_head0 {
        None
    } else {
        let Some(z_dir) = solve_strip0_unit_scale_z_dir(board_model) else {
            return LinearAmpSeedOutcome {
                lock_dora_head0: false,
                seeded: false,
                dora_concave_taper: None,
            };
        };
        Some(z_dir)
    };

    // Weighted linear regression: `delta_alpha(du) = a0 + a1 * du` (with `a0 = 0` if pinned).
    let lin_pts: Vec<(f64, f64, f64)> = samples
        .iter()
        .map(|&(du, wt, alpha, _, _, _)| (du, wt, alpha - 1.0))
        .collect();
    let Some((a0, a1)) = fit_weighted_line(&lin_pts, pin_anchor_zero) else {
        return LinearAmpSeedOutcome {
            lock_dora_head0,
            seeded: false,
            dora_concave_taper: None,
        };
    };
    if a0.abs() + a1.abs() < 0.05 {
        return LinearAmpSeedOutcome {
            lock_dora_head0,
            seeded: false,
            dora_concave_taper: None,
        };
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
        return LinearAmpSeedOutcome {
            lock_dora_head0,
            seeded: false,
            dora_concave_taper: None,
        };
    }

    if lock_dora_head0 {
        // Seed multiplicative octave gain (`StripLog2Gain { strip: 0 }`, or `Slot31` if absent)
        // while keeping `z_head[0] === 0.0` so radial gain commutes with spectral switch voicings.
        let oct_pts: Vec<(f64, f64, f64)> = samples
            .iter()
            .map(|&(du, wt, alpha, _, _, _)| (du, wt, alpha.max(0.125).log2()))
            .collect();
        let (o0, o1) = fit_weighted_line(&oct_pts, pin_anchor_zero)
            .unwrap_or_else(|| ((1.0 + a0).max(0.125).log2(), a1 / core::f64::consts::LN_2));
        if let Some(g0_idx) = find_strip0_log2_gain_index(&target_kinds[..n_coords]) {
            if !pin_anchor_zero {
                lin_c0[g0_idx] = o0.clamp(bounds[g0_idx].0, bounds[g0_idx].1);
            }
            lin_c1[g0_idx] = o1.clamp(bounds[g0_idx].0, bounds[g0_idx].1);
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
        } else {
            for (i, &kind) in target_kinds.iter().enumerate().take(n_coords) {
                if matches!(kind, AfarsTargetKind::Slot31 { .. }) {
                    if !pin_anchor_zero {
                        lin_c0[i] = o0.clamp(bounds[i].0, bounds[i].1);
                    }
                    lin_c1[i] = o1.clamp(bounds[i].0, bounds[i].1);
                }
            }
        }
        let pts_r: Vec<(f64, f64)> = samples.iter().map(|&(du, _, a, _, _, _)| (du, a)).collect();
        let pts_o: Vec<(f64, f64)> = samples
            .iter()
            .map(|&(du, _, a, _, _, _)| (du, a.max(0.125).log2()))
            .collect();
        let is_linear_amp_taper = samples.len() < 3
            || normalized_linear_fit_rmse(&pts_r) <= normalized_linear_fit_rmse(&pts_o);
        return LinearAmpSeedOutcome {
            lock_dora_head0: true,
            seeded: true,
            dora_concave_taper: is_linear_amp_taper.then_some((a0, a1, o0, o1)),
        };
    }

    if let Some(z_dir) = z_dir_opt {
        for m in 0..AFARS_Z_HEAD_DIM {
            if !pin_anchor_zero {
                lin_c0[n_coords + m] =
                    (a0 * z_dir[m]).clamp(-MAX_Z_HEAD_ABS_F64, MAX_Z_HEAD_ABS_F64);
            }
            lin_c1[n_coords + m] = (a1 * z_dir[m]).clamp(-MAX_Z_HEAD_ABS_F64, MAX_Z_HEAD_ABS_F64);
        }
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
    LinearAmpSeedOutcome {
        lock_dora_head0: false,
        seeded: true,
        dora_concave_taper: None,
    }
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

    #[test]
    fn test_seed_linear_amplitude_pass_a_pinned_affine_stereo_and_rejection() {
        use core::f64::consts::TAU;

        use dnam_vm::Tier;
        use dnam_vm::bin::AfarsTargetKind;

        use crate::perceptual::loss::UattLossWeights;
        use crate::solver::afars::homotopy::AfarsHomotopyConfig;
        use crate::solver::afars::homotopy::sweep_curve::axis::{
            SweepAxis1D, build_canonical_knots, prepare_sweep_windows,
        };
        use crate::solver::afars::stem::{AfarsControlStem, SweepWindowSlice};
        use crate::solver::booster::set_strip_unity_passthrough;

        let sr = 48_000.0;
        let n = 4_096;
        let dry: Vec<f64> = (0..n)
            .map(|i| {
                let t = (i as f64) / sr;
                0.22 * (TAU * 220.0 * t).sin()
                    + 0.18 * (TAU * 880.0 * t + 0.5).cos()
                    + 0.14 * (TAU * 3_100.0 * t + 1.1).sin()
            })
            .collect();
        let mut board = SonaV5ModelF64::new(sr);
        board.oversample_factor = 1;
        set_strip_unity_passthrough(&mut board.strips[0]);
        board.strips[0].w_ro_lr[0][16] = 0.6;
        board.strips[0].w_ro_lr[1][16] = 0.6;
        ensure_strip_linear_mute_head_span(&mut board.strips[0]);
        board.g_di_lr = [0.2, 0.2];

        let eval_cfg = SonaV5EvalConfig {
            tier: Tier::Lite,
            sample_rate_hz: sr,
            oversample_factor: 1,
            ..SonaV5EvalConfig::default()
        };
        let (base_fwd, _) =
            eval_v5_model_forward_carrying_state(&board, &dry, &dry, &eval_cfg, None).unwrap();
        // Linear amplitude taper `alpha(u) = 0.5 * (u + 1.0)` (muted at u=-1, unity at u=0, 1.5 at u=+1).
        let u_of = |i: usize| -1.0 + 2.0 * (i as f64) / ((n - 1) as f64);
        let tgt: Vec<f64> = base_fwd
            .out_l
            .iter()
            .enumerate()
            .map(|(i, &y)| {
                let u = u_of(i);
                let a = if u < -0.75 {
                    0.0
                } else {
                    (1.0 + 0.5 * u).max(0.0)
                };
                a * y
            })
            .collect();
        let wins: Vec<SweepWindowSlice> = (0..4)
            .map(|k| {
                let s = k * 1_024;
                let e = s + 1_024;
                let mut u = [0.0_f32; 16];
                u[0] = u_of(s + 512) as f32;
                SweepWindowSlice {
                    start_frame: s,
                    end_frame: e,
                    switch_opts: [0; 16],
                    u_norm: u,
                    weight: 1.0,
                }
            })
            .collect();
        let stem = AfarsControlStem {
            stem_index: 1,
            is_reference_pivot: false,
            is_sweep: true,
            enabled: true,
            stem_weight: 1.0,
            switch_opts: [0; 16],
            u_norm: [0.0; 16],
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
            base_u_norm: [0.0; 16],
            u_lo: -1.0,
            anchor_u: 0.0,
            u_hi: 1.0,
        };
        let (knots, _) = build_canonical_knots(-1.0, 0.0, 1.0);
        let cfg = AfarsHomotopyConfig {
            tier: Tier::Lite,
            sample_rate_hz: sr,
            oversample_factor: 1,
            is_stereo: true,
            ..AfarsHomotopyConfig::default()
        };
        let pws = prepare_sweep_windows(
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
        let kinds = [
            AfarsTargetKind::GDi { ch: 0 },
            AfarsTargetKind::GDi { ch: 1 },
        ];
        let bounds = [(-2.0, 2.0), (-2.0, 2.0)];
        let mut c0 = vec![0.0; 2 + AFARS_Z_HEAD_DIM];
        let mut c1 = vec![0.0; 2 + AFARS_Z_HEAD_DIM];
        let out_mute = seed_linear_amplitude_pass_a(
            &board, &pws, &eval_cfg, &kinds, &bounds, true, true, &mut c0, &mut c1,
        );
        assert!(out_mute.seeded && !out_mute.lock_dora_head0);
        assert!(c1[2] > 0.25 && c1[0] > 0.05);

        let mut c0_aff = vec![0.0; 2 + AFARS_Z_HEAD_DIM];
        let mut c1_aff = vec![0.0; 2 + AFARS_Z_HEAD_DIM];
        let out_aff = seed_linear_amplitude_pass_a(
            &board,
            &pws,
            &eval_cfg,
            &kinds,
            &bounds,
            false,
            false,
            &mut c0_aff,
            &mut c1_aff,
        );
        assert!(out_aff.seeded && !out_aff.lock_dora_head0);
        assert!(c1_aff[2] > 0.25);

        // Unmuted sweep (>= -12 dB) with `StripLog2Gain { strip: 0 }` locks DoRA Head 0 at 0.0
        // and seeds multiplicative octave gain instead of `z_head[0]`.
        let tgt_unmuted: Vec<f64> = base_fwd
            .out_l
            .iter()
            .enumerate()
            .map(|(i, &y)| (1.0 + 0.35 * u_of(i)) * y)
            .collect();
        let stem_unmuted = AfarsControlStem {
            target_l: &tgt_unmuted,
            target_r: &tgt_unmuted,
            ..stem
        };
        let pws_unmuted = prepare_sweep_windows(
            &board,
            &stem_unmuted,
            &wins,
            &axis,
            &knots,
            &eval_cfg,
            &UattLossWeights::default(),
            &cfg,
        )
        .unwrap();
        let kinds_dora = [
            AfarsTargetKind::StripLog2Gain { strip: 0 },
            AfarsTargetKind::GDi { ch: 0 },
        ];
        let bounds_dora = [(-3.0, 3.0), (-2.0, 2.0)];
        let mut c0_dora = vec![0.0; 2 + AFARS_Z_HEAD_DIM];
        let mut c1_dora = vec![0.0; 2 + AFARS_Z_HEAD_DIM];
        let out_dora = seed_linear_amplitude_pass_a(
            &board,
            &pws_unmuted,
            &eval_cfg,
            &kinds_dora,
            &bounds_dora,
            true,
            false,
            &mut c0_dora,
            &mut c1_dora,
        );
        assert!(out_dora.seeded && out_dora.lock_dora_head0);
        assert_eq!(c0_dora[2], 0.0);
        assert_eq!(c1_dora[2], 0.0);
        assert!(
            c1_dora[0] > 0.30,
            "expected StripLog2Gain slope, got {}",
            c1_dora[0]
        );
        let taper = out_dora
            .dora_concave_taper
            .expect("linear-amplitude DoRA sweep must emit concave taper correction");
        let (a0, a1, o0, o1) = taper;
        for du in [-1.0_f64, 0.0, 1.0] {
            let d_g0 = dora_concave_gain_knot_delta(&kinds_dora, 0, du, Some(taper));
            let expected_oct = (1.0 + a0 + a1 * du).max(0.125).log2();
            assert!(
                ((o0 + o1 * du + d_g0) - expected_oct).abs() < 1.0e-12,
                "concave taper must reconstruct exact log2(1 + a0 + a1 * du)"
            );
            assert_eq!(
                dora_concave_gain_knot_delta(&kinds_dora, 1, du, Some(taper)),
                0.0
            );
            assert_eq!(dora_concave_gain_knot_delta(&kinds_dora, 0, du, None), 0.0);
        }
        let slot_kinds = [
            AfarsTargetKind::Slot31 { ch: 0 },
            AfarsTargetKind::GDi { ch: 0 },
        ];
        assert!(dora_concave_gain_knot_delta(&slot_kinds, 0, 1.0, Some(taper)).abs() > 1.0e-4);
        assert!(is_dora_scalar_gain_coord(&kinds_dora, 0, true));
        assert!(is_dora_scalar_gain_coord(&slot_kinds, 0, true));
        assert!(!is_dora_scalar_gain_coord(&kinds_dora, 1, true));
        assert!(!is_dora_scalar_gain_coord(&kinds_dora, 0, false));
        assert!(!is_dora_scalar_gain_coord(&kinds_dora, 9, true));

        // Silent dry-gap sweep windows (e.g., R2 decay pauses) are excluded by `prepare_sweep_windows`
        // so they never trigger false `is_muted` flags or unlock DoRA Head 0.
        let mut dry_gap = dry.clone();
        let mut tgt_gap = tgt_unmuted.clone();
        for i in 2_048..3_072 {
            dry_gap[i] = 0.0;
            tgt_gap[i] = 0.0;
        }
        let stem_gap = AfarsControlStem {
            dry_l: &dry_gap,
            dry_r: &dry_gap,
            target_l: &tgt_gap,
            target_r: &tgt_gap,
            ..stem_unmuted
        };
        let pws_gap = prepare_sweep_windows(
            &board,
            &stem_gap,
            &wins,
            &axis,
            &knots,
            &eval_cfg,
            &UattLossWeights::default(),
            &cfg,
        )
        .unwrap();
        assert_eq!(pws_gap.len(), 3);
        assert!(pws_gap.iter().all(|pw| !pw.is_muted));
        let mut c0_gap = vec![0.0; 2 + AFARS_Z_HEAD_DIM];
        let mut c1_gap = vec![0.0; 2 + AFARS_Z_HEAD_DIM];
        let out_gap = seed_linear_amplitude_pass_a(
            &board,
            &pws_gap,
            &eval_cfg,
            &kinds_dora,
            &bounds_dora,
            true,
            false,
            &mut c0_gap,
            &mut c1_gap,
        );
        assert!(out_gap.seeded && out_gap.lock_dora_head0);
        assert_eq!(c0_gap[2], 0.0);
        assert_eq!(c1_gap[2], 0.0);

        // Unspanned board (`w_ro_head = 0`) cleanly declines seeding.
        let mut zero_head = board;
        zero_head.strips[0].w_ro_head = [[[0.0; 28]; 2]; 8];
        let out_zero = seed_linear_amplitude_pass_a(
            &zero_head, &pws, &eval_cfg, &kinds, &bounds, true, false, &mut c0, &mut c1,
        );
        assert!(!out_zero.seeded && !out_zero.lock_dora_head0);
    }
}
