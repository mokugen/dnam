//! Orthonormal Helmert primary ANOVA design matrix (`Psi_prim`, `M_prim <= 85`), varying-axis
//! normalization, `uplo='U'` Cholesky inverse `P_prim`, and companion clamping
//! (`ref[train.audit.report.prescription]`).

pub(super) mod potential;

use std::collections::BTreeSet;

use dnam_vm::bin::DnamBinView;
use dnam_vm::control::ControlClampDescriptor;

use crate::error::TrainError;
use crate::linalg::{checked_uplo_u_packed_len, factorize_uplo_u_cholesky};
use crate::wide_gram::uplo_u_index;

use super::{
    PAFA_DELTA_TOL, PAFA_MAX_PRIMARY_DIM, PAFA_PRIM_RIDGE, PAFA_SMOOTH_MU, PafaControlDesc,
    PafaControlKind,
};

pub(super) use potential::PotentialBasisSet;

/// Canonical 5-knot continuous Helmert grid matching symmetric V-fold sweeps.
pub(super) const CANON_5_KNOTS: [f64; 5] = [-1.0, -0.5, 0.0, 0.5, 1.0];
pub(super) const HALF_SPAN_MIN: f64 = 1.0e-6;
const MAX_SWITCH_HELMERT_OPTS: usize = 5;

/// Normalized varying axis descriptor (`0..P_var` sorted strictly ascending by `control_id`).
#[derive(Clone, Debug)]
pub(super) struct VaryingAxis {
    pub orig_idx: usize,
    pub wire_ctrl_idx: usize,
    pub control_id: String,
    pub pivot_val: f64,
    pub kind: AxisKind,
}

#[derive(Clone, Debug)]
pub(super) enum AxisKind {
    Range {
        safe_min: f64,
        safe_max: f64,
        inv_span: f64,
        u_pivot_norm: f64,
        span_neg: f64,
        span_pos: f64,
    },
    Switch {
        sorted_active_opts: Vec<u8>,
        pivot_opt: u8,
    },
}

/// Symmetric half-away-from-zero integer rounding: `sign(x) * floor(|x| + 0.5)`.
#[inline]
pub(super) fn round_half_away_i64(x: f64) -> i64 {
    if x >= 0.0 {
        (x + 0.5).floor() as i64
    } else {
        -(x.abs() + 0.5).floor() as i64
    }
}

#[inline]
pub(super) fn decode_switch_opt(v: f64) -> u8 {
    round_half_away_i64(v).clamp(0, i64::from(u8::MAX)) as u8
}

/// Maps physical range value `v in [safe_min, safe_max]` to normalized `u_norm in [-1, +1]`.
#[inline]
pub(super) fn phys_to_u_norm(v: f64, safe_min: f64, safe_max: f64) -> f64 {
    let span = safe_max - safe_min;
    if span > 0.0 {
        (2.0 * (v - safe_min) / span - 1.0).clamp(-1.0, 1.0)
    } else {
        0.0
    }
}

/// Maps normalized `u_norm in [-1, +1]` to physical value inside `[safe_min, safe_max]`.
#[inline]
pub(super) fn u_norm_to_phys(u_norm: f64, safe_min: f64, safe_max: f64) -> f64 {
    let alpha = 0.5 * (u_norm.clamp(-1.0, 1.0) + 1.0);
    safe_min + (safe_max - safe_min) * alpha
}

/// Normalizes physical value `v` into `[0, 1]` along `axis`.
#[inline]
pub(super) fn normalize_axis_01(axis: &VaryingAxis, v: f64) -> f64 {
    match &axis.kind {
        AxisKind::Range {
            safe_min, inv_span, ..
        } => {
            if *inv_span > 0.0 {
                ((v - safe_min) * inv_span).clamp(0.0, 1.0)
            } else {
                0.0
            }
        }
        AxisKind::Switch {
            sorted_active_opts, ..
        } => {
            let opt = decode_switch_opt(v);
            let k = sorted_active_opts.len();
            if k <= 1 {
                return 0.0;
            }
            let rank = sorted_active_opts
                .iter()
                .position(|&o| o == opt)
                .unwrap_or(0);
            (rank as f64) / ((k - 1) as f64)
        }
    }
}

/// Computes `Delta_c(a, b)` in `[0, 1]` (`|z_c(a) - z_c(b)|` for range, `0`/`1` for switch).
#[inline]
pub(super) fn delta_axis(axis: &VaryingAxis, a: f64, b: f64) -> f64 {
    match &axis.kind {
        AxisKind::Range { .. } => (normalize_axis_01(axis, a) - normalize_axis_01(axis, b)).abs(),
        AxisKind::Switch { .. } => {
            if decode_switch_opt(a) == decode_switch_opt(b) {
                0.0
            } else {
                1.0
            }
        }
    }
}

/// Computes normalized `Delta_default` for any [`PafaControlDesc`] (including non-varying controls).
#[inline]
pub(super) fn delta_control_from_default(ctrl: &PafaControlDesc, v: f64) -> f64 {
    match &ctrl.kind {
        PafaControlKind::Range {
            safe_min,
            safe_max,
            default_val,
            ..
        } => {
            let span = (safe_max - safe_min).abs();
            if span > PAFA_DELTA_TOL {
                ((v - default_val) / span).abs()
            } else {
                (v - default_val).abs()
            }
        }
        PafaControlKind::Switch { default_option, .. } => {
            if decode_switch_opt(v) == *default_option {
                0.0
            } else {
                1.0
            }
        }
    }
}

/// Half-axis vanishing-boundary coordinate `t_p^(sign)(u_norm) in [0, 1]` anchored at `u_pivot`.
#[inline]
pub(super) fn eval_half_axis(axis: &VaryingAxis, u_norm: f64, positive: bool) -> f64 {
    match axis.kind {
        AxisKind::Range {
            u_pivot_norm,
            span_neg,
            span_pos,
            ..
        } => {
            let diff = u_norm - u_pivot_norm;
            if positive {
                if diff > 0.0 && span_pos > HALF_SPAN_MIN {
                    (diff / span_pos).clamp(0.0, 1.0)
                } else {
                    0.0
                }
            } else if diff < 0.0 && span_neg > HALF_SPAN_MIN {
                ((-diff) / span_neg).clamp(0.0, 1.0)
            } else {
                0.0
            }
        }
        AxisKind::Switch { .. } => 0.0,
    }
}

/// Validated varying axes, fixed `ReferencePivot` physical values aligned to `controls`, and
/// parsed `.dnam-bin` `ControlClampDescriptor` handles when a `DnamBinView` is supplied.
pub(super) struct VaryingAxesSpec {
    pub axes: Vec<VaryingAxis>,
    pub fixed_pivots: Vec<f64>,
    pub wire_descs: Vec<ControlClampDescriptor>,
}

/// Validates controls and builds sorted varying axes (`0..P_var` ascending by `control_id`) plus
/// fixed pivot physical values aligned to `controls` and clamped descriptor handles when `view`
/// is present.
pub(super) fn build_varying_axes(
    view: Option<&DnamBinView<'_>>,
    controls: &[PafaControlDesc],
) -> Result<VaryingAxesSpec, TrainError> {
    let n_wire = view.map_or(usize::MAX, |v| v.control_descriptors.len());
    let mut seen_ids = BTreeSet::new();
    let mut seen_wires = BTreeSet::new();
    let mut fixed_pivots = Vec::with_capacity(controls.len());
    let mut axes = Vec::new();

    for (orig_idx, ctrl) in controls.iter().enumerate() {
        if ctrl.control_id.is_empty() || !seen_ids.insert(ctrl.control_id.as_str()) {
            return Err(TrainError::InvalidControlSpec {
                context: "pafa",
                detail: "PAFA control_id must be non-empty and unique",
            });
        }
        if ctrl.wire_ctrl_idx >= 16
            || ctrl.wire_ctrl_idx >= n_wire
            || !seen_wires.insert(ctrl.wire_ctrl_idx)
        {
            return Err(TrainError::InvalidControlSpec {
                context: "pafa",
                detail: "PAFA wire_ctrl_idx out of range or duplicated",
            });
        }
        match &ctrl.kind {
            PafaControlKind::Range {
                safe_min,
                safe_max,
                default_val,
                pivot_val,
            } => {
                if !safe_min.is_finite()
                    || !safe_max.is_finite()
                    || !default_val.is_finite()
                    || !pivot_val.is_finite()
                    || safe_max < safe_min
                {
                    return Err(TrainError::InvalidControlSpec {
                        context: "pafa",
                        detail: "PAFA range bounds, default_val, or pivot_val invalid",
                    });
                }
                let piv = pivot_val.clamp(*safe_min, *safe_max);
                fixed_pivots.push(piv);
                if safe_max - safe_min > PAFA_DELTA_TOL {
                    let u_piv = phys_to_u_norm(piv, *safe_min, *safe_max);
                    axes.push(VaryingAxis {
                        orig_idx,
                        wire_ctrl_idx: ctrl.wire_ctrl_idx,
                        control_id: ctrl.control_id.clone(),
                        pivot_val: piv,
                        kind: AxisKind::Range {
                            safe_min: *safe_min,
                            safe_max: *safe_max,
                            inv_span: 1.0 / (*safe_max - *safe_min),
                            u_pivot_norm: u_piv,
                            span_neg: (u_piv + 1.0).max(0.0),
                            span_pos: (1.0 - u_piv).max(0.0),
                        },
                    });
                }
            }
            PafaControlKind::Switch {
                active_options,
                pivot_option,
                ..
            } => {
                let mut opts = active_options.clone();
                opts.sort_unstable();
                opts.dedup();
                if opts.is_empty() {
                    return Err(TrainError::InvalidControlSpec {
                        context: "pafa",
                        detail: "PAFA switch must have >= 1 active option",
                    });
                }
                let piv_opt = if opts.contains(pivot_option) {
                    *pivot_option
                } else {
                    opts[0]
                };
                fixed_pivots.push(f64::from(piv_opt));
                if opts.len() >= 2 {
                    axes.push(VaryingAxis {
                        orig_idx,
                        wire_ctrl_idx: ctrl.wire_ctrl_idx,
                        control_id: ctrl.control_id.clone(),
                        pivot_val: f64::from(piv_opt),
                        kind: AxisKind::Switch {
                            sorted_active_opts: opts,
                            pivot_opt: piv_opt,
                        },
                    });
                }
            }
        }
    }

    axes.sort_by(|a, b| a.control_id.cmp(&b.control_id));
    let wire_descs: Vec<ControlClampDescriptor> = view.map_or_else(Vec::new, |v| {
        v.control_descriptors
            .iter()
            .map(ControlClampDescriptor::from_wire)
            .collect()
    });
    Ok(VaryingAxesSpec {
        axes,
        fixed_pivots,
        wire_descs,
    })
}

/// Orthonormal Helmert sum-to-zero contrast matrix `H_K` (`K x (K - 1)`):
/// `H_K^T H_K == I_{K-1}` and `1_K^T H_K == 0`.
pub(super) fn build_orthonormal_helmert(k: usize) -> Vec<Vec<f64>> {
    if k <= 1 {
        return Vec::new();
    }
    let m = k - 1;
    let mut h = vec![vec![0.0_f64; m]; k];
    for j in 0..m {
        let jf = (j + 1) as f64;
        let denom = (jf * (jf + 1.0)).sqrt();
        for row in h.iter_mut().take(j + 1) {
            row[j] = 1.0 / denom;
        }
        h[j + 1][j] = -jf / denom;
    }
    h
}

/// Second-difference penalty `(D_2 H_K)^T (D_2 H_K)` in Helmert coordinates (`(K - 1) x (K - 1)`).
fn build_d2_penalty(k: usize, h: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let m = k.saturating_sub(1);
    let mut pen = vec![vec![0.0_f64; m]; m];
    if k < 3 {
        return pen;
    }
    for j in 1..(k - 1) {
        let mut row = vec![0.0_f64; m];
        for c in 0..m {
            row[c] = h[j + 1][c] - 2.0 * h[j][c] + h[j - 1][c];
        }
        for r in 0..m {
            for c in 0..m {
                pen[r][c] += row[r] * row[c];
            }
        }
    }
    pen
}

#[inline]
fn hat_weights_5(u_norm: f64) -> (usize, usize, f64) {
    let uc = u_norm.clamp(-1.0, 1.0);
    let mut lo = 0_usize;
    while lo + 1 < CANON_5_KNOTS.len() - 1 && uc >= CANON_5_KNOTS[lo + 1] {
        lo += 1;
    }
    let hi = lo + 1;
    let h = CANON_5_KNOTS[hi] - CANON_5_KNOTS[lo];
    let alpha = ((uc - CANON_5_KNOTS[lo]) / h).clamp(0.0, 1.0);
    (lo, hi, alpha)
}

#[derive(Clone, Debug)]
pub(super) struct AxisHelmertBlock {
    pub col_start: usize,
    pub col_count: usize,
    pub helmert: Vec<Vec<f64>>,
    pub d2_pen: Vec<Vec<f64>>,
    pub switch_opts: Vec<u8>,
}

/// Orthonormal Helmert main-effect + switch primary design (`M_prim <= 85`).
#[derive(Clone, Debug)]
pub(super) struct PrimaryDesign {
    pub total_cols: usize,
    pub blocks: Vec<AxisHelmertBlock>,
    pub pivot_psi: Vec<f64>,
    pub obs_psi_rows: Vec<Vec<f64>>,
    pub obs_pi_weights: Vec<f64>,
    pub p_prim_inv: Vec<f64>,
}

impl PrimaryDesign {
    /// Builds `Psi_prim`, regularized Gram `G_prim = Psi^T W_pi Psi + R_smooth`, `uplo='U'`
    /// Cholesky factor `R`, and exact symmetric inverse `P_prim = G_prim^-1`.
    pub(super) fn build(
        axes: &[VaryingAxis],
        obs_poses: &[([u8; 16], [f64; 16], f64)],
    ) -> Result<Self, TrainError> {
        let mut col_cursor = 1_usize;
        let mut blocks = Vec::with_capacity(axes.len());

        for ax in axes {
            match &ax.kind {
                AxisKind::Range { .. } => {
                    let h = build_orthonormal_helmert(CANON_5_KNOTS.len());
                    let d2 = build_d2_penalty(CANON_5_KNOTS.len(), &h);
                    let cols = h[0].len();
                    blocks.push(AxisHelmertBlock {
                        col_start: col_cursor,
                        col_count: cols,
                        helmert: h,
                        d2_pen: d2,
                        switch_opts: Vec::new(),
                    });
                    col_cursor += cols;
                }
                AxisKind::Switch {
                    sorted_active_opts,
                    pivot_opt,
                    ..
                } => {
                    let rem_budget = PAFA_MAX_PRIMARY_DIM.saturating_sub(col_cursor);
                    let max_opts = (rem_budget + 1).clamp(2, MAX_SWITCH_HELMERT_OPTS);
                    let mut kept: Vec<u8> = Vec::with_capacity(max_opts);
                    kept.push(*pivot_opt);
                    for &o in sorted_active_opts {
                        if o != *pivot_opt && kept.len() < max_opts {
                            kept.push(o);
                        }
                    }
                    kept.sort_unstable();
                    let h = build_orthonormal_helmert(kept.len());
                    let cols = kept.len().saturating_sub(1);
                    blocks.push(AxisHelmertBlock {
                        col_start: col_cursor,
                        col_count: cols,
                        helmert: h,
                        d2_pen: Vec::new(),
                        switch_opts: kept,
                    });
                    col_cursor += cols;
                }
            }
        }
        if col_cursor > PAFA_MAX_PRIMARY_DIM {
            return Err(TrainError::InvalidDimensions {
                context: "pafa.primary_design",
                expected: PAFA_MAX_PRIMARY_DIM,
                actual: col_cursor,
            });
        }

        let mut pivot_u = [0.0_f64; 16];
        let mut pivot_sw = [0_u8; 16];
        for ax in axes {
            match ax.kind {
                AxisKind::Range { u_pivot_norm, .. } => pivot_u[ax.wire_ctrl_idx] = u_pivot_norm,
                AxisKind::Switch { pivot_opt, .. } => pivot_sw[ax.wire_ctrl_idx] = pivot_opt,
            }
        }

        let eval_pose = |sw: &[u8; 16], u: &[f64; 16]| -> Vec<f64> {
            let mut psi = vec![0.0_f64; col_cursor];
            psi[0] = 1.0;
            for (ax, blk) in axes.iter().zip(&blocks) {
                if blk.col_count == 0 {
                    continue;
                }
                match &ax.kind {
                    AxisKind::Range { .. } => {
                        let (lo, hi, alpha) = hat_weights_5(u[ax.wire_ctrl_idx]);
                        let w0 = 1.0 - alpha;
                        for j in 0..blk.col_count {
                            psi[blk.col_start + j] =
                                w0 * blk.helmert[lo][j] + alpha * blk.helmert[hi][j];
                        }
                    }
                    AxisKind::Switch { .. } => {
                        let sw_val = sw[ax.wire_ctrl_idx];
                        let pos = blk
                            .switch_opts
                            .iter()
                            .position(|&o| o == sw_val)
                            .unwrap_or(0);
                        for j in 0..blk.col_count {
                            psi[blk.col_start + j] = blk.helmert[pos][j];
                        }
                    }
                }
            }
            psi
        };

        let pivot_psi = eval_pose(&pivot_sw, &pivot_u);
        let mut obs_psi_rows = Vec::with_capacity(obs_poses.len());
        let mut obs_pi_weights = Vec::with_capacity(obs_poses.len());
        let w_sum: f64 = obs_poses
            .iter()
            .map(|(_, _, w)| if w.is_finite() && *w > 0.0 { *w } else { 0.0 })
            .sum();
        let w_scale = if !obs_poses.is_empty() && w_sum > 1.0e-12 {
            (obs_poses.len() as f64) / w_sum
        } else {
            1.0
        };

        let packed_len =
            checked_uplo_u_packed_len(col_cursor).ok_or(TrainError::InvalidDimensions {
                context: "pafa.primary_gram",
                expected: usize::MAX,
                actual: col_cursor,
            })?;
        let mut gram = vec![0.0_f64; packed_len];

        for &(ref sw, ref u, w_raw) in obs_poses {
            let pi = if w_raw.is_finite() && w_raw > 0.0 {
                w_raw * w_scale
            } else {
                0.0
            };
            let psi = eval_pose(sw, u);
            if pi > 0.0 {
                let mut nz_cols = [0_usize; 85];
                let mut nz_len = 0_usize;
                for (c, &val) in psi.iter().enumerate() {
                    if val != 0.0 {
                        nz_cols[nz_len] = c;
                        nz_len += 1;
                    }
                }
                for b in 0..nz_len {
                    let j = nz_cols[b];
                    let pj = pi * psi[j];
                    let col_j = uplo_u_index(0, j);
                    for &i in nz_cols.iter().take(b + 1) {
                        gram[col_j + i] += psi[i] * pj;
                    }
                }
            }
            obs_psi_rows.push(psi);
            obs_pi_weights.push(pi);
        }

        gram[uplo_u_index(0, 0)] += 1.0e-6;
        for blk in &blocks {
            for c in 0..blk.col_count {
                let col_c = blk.col_start + c;
                gram[uplo_u_index(col_c, col_c)] += PAFA_PRIM_RIDGE;
                if !blk.d2_pen.is_empty() {
                    for r in 0..=c {
                        gram[uplo_u_index(blk.col_start + r, col_c)] +=
                            PAFA_SMOOTH_MU * blk.d2_pen[r][c];
                    }
                }
            }
        }

        let r_chol_upper = factorize_uplo_u_cholesky(col_cursor, &gram, 0.0)?;
        let p_prim_inv = invert_from_uplo_u_cholesky(col_cursor, &r_chol_upper)?;

        Ok(Self {
            total_cols: col_cursor,
            blocks,
            pivot_psi,
            obs_psi_rows,
            obs_pi_weights,
            p_prim_inv,
        })
    }

    /// Evaluates sparse delta `(col_idx, delta_val)` of `psi(cand) - psi(pivot)` for a candidate
    /// whose displaced axes are given by `moved_phys = &[(ax_idx, phys_val)]`.
    pub(super) fn eval_sparse_delta_into(
        &self,
        axes: &[VaryingAxis],
        moved_phys: &[(usize, f64)],
        out: &mut Vec<(usize, f64)>,
    ) {
        out.clear();
        for &(ax_idx, phys_val) in moved_phys {
            let ax = &axes[ax_idx];
            let blk = &self.blocks[ax_idx];
            if blk.col_count == 0 {
                continue;
            }
            match &ax.kind {
                AxisKind::Range {
                    safe_min, safe_max, ..
                } => {
                    let u = phys_to_u_norm(phys_val, *safe_min, *safe_max);
                    let (lo, hi, alpha) = hat_weights_5(u);
                    let w0 = 1.0 - alpha;
                    for j in 0..blk.col_count {
                        let col = blk.col_start + j;
                        let val = w0 * blk.helmert[lo][j] + alpha * blk.helmert[hi][j];
                        let d = val - self.pivot_psi[col];
                        if d != 0.0 {
                            out.push((col, d));
                        }
                    }
                }
                AxisKind::Switch { .. } => {
                    let sw = decode_switch_opt(phys_val);
                    let pos = blk.switch_opts.iter().position(|&o| o == sw).unwrap_or(0);
                    for j in 0..blk.col_count {
                        let col = blk.col_start + j;
                        let d = blk.helmert[pos][j] - self.pivot_psi[col];
                        if d != 0.0 {
                            out.push((col, d));
                        }
                    }
                }
            }
        }
    }

    /// Builds dense `psi(cand)` from `pivot_psi + sparse_delta`.
    pub(super) fn materialize_psi(&self, delta: &[(usize, f64)]) -> Vec<f64> {
        let mut psi = self.pivot_psi.clone();
        for &(col, d) in delta {
            psi[col] += d;
        }
        psi
    }
}

/// Computes exact dense symmetric inverse `P = (R^T R)^-1` from `uplo='U'` Cholesky factor `R`.
pub(super) fn invert_from_uplo_u_cholesky(
    dim: usize,
    r_upper: &[f64],
) -> Result<Vec<f64>, TrainError> {
    let mut u_inv = vec![0.0_f64; dim * dim];
    for j in 0..dim {
        let diag = r_upper[uplo_u_index(j, j)];
        if !diag.is_finite() || diag <= 0.0 {
            return Err(TrainError::SingularMatrix {
                context: "pafa.invert_cholesky",
                pivot_index: j,
            });
        }
        u_inv[j * dim + j] = 1.0 / diag;
        for i in (0..j).rev() {
            let mut sum = 0.0_f64;
            for k in (i + 1)..=j {
                sum += r_upper[uplo_u_index(i, k)] * u_inv[k * dim + j];
            }
            let r_ii = r_upper[uplo_u_index(i, i)];
            u_inv[i * dim + j] = -sum / r_ii;
        }
    }
    let mut p_inv = vec![0.0_f64; dim * dim];
    for i in 0..dim {
        for j in i..dim {
            let mut dot = 0.0_f64;
            for k in j..dim {
                dot += u_inv[i * dim + k] * u_inv[j * dim + k];
            }
            p_inv[i * dim + j] = dot;
            p_inv[j * dim + i] = dot;
        }
    }
    Ok(p_inv)
}

/// Clamps unmoved companion continuous controls (anchored at `ReferencePivot`) to their
/// `conditional_bounds` under the candidate's active switches.
pub(super) fn clamp_companion_to_cond_bounds(
    wire_descs: &[ControlClampDescriptor],
    controls: &[PafaControlDesc],
    all_vals: &mut [f64],
    moved_orig_mask: u32,
) {
    if wire_descs.is_empty() {
        return;
    }
    let mut active_switches = [0_u8; 16];
    for (idx, ctrl) in controls.iter().enumerate() {
        if matches!(ctrl.kind, PafaControlKind::Switch { .. }) && ctrl.wire_ctrl_idx < 16 {
            active_switches[ctrl.wire_ctrl_idx] = decode_switch_opt(all_vals[idx]);
        }
    }
    for (idx, ctrl) in controls.iter().enumerate() {
        let is_moved = idx < 32 && (moved_orig_mask & (1_u32 << idx)) != 0;
        if is_moved || !matches!(ctrl.kind, PafaControlKind::Range { .. }) {
            continue;
        }
        if let Some(desc) = wire_descs.get(ctrl.wire_ctrl_idx) {
            let (eff_min, eff_max) = desc.effective_bounds(&active_switches);
            let lo = f64::from(eff_min);
            let hi = f64::from(eff_max).max(lo);
            all_vals[idx] = all_vals[idx].clamp(lo, hi);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_range(id: &str, idx: usize, def: f64, piv: f64) -> PafaControlDesc {
        PafaControlDesc {
            control_id: id.into(),
            wire_ctrl_idx: idx,
            kind: PafaControlKind::Range {
                safe_min: 0.0,
                safe_max: 1.0,
                default_val: def,
                pivot_val: piv,
            },
        }
    }

    #[test]
    fn test_helmert_orthonormality_and_sparse_delta_parity() {
        let h5 = build_orthonormal_helmert(5);
        assert_eq!(h5.len(), 5);
        for c in 0..4 {
            let sum: f64 = h5.iter().map(|r| r[c]).sum();
            assert!(sum.abs() < 1.0e-12);
            for c2 in 0..4 {
                let dot: f64 = h5.iter().map(|r| r[c] * r[c2]).sum();
                assert!((dot - if c == c2 { 1.0 } else { 0.0 }).abs() < 1.0e-12);
            }
        }

        let ctrls = vec![mk_range("a", 0, 0.5, 0.5), mk_range("b", 1, 0.5, 0.5)];
        let spec = build_varying_axes(None, &ctrls).unwrap();
        let axes = spec.axes;
        let prim = PrimaryDesign::build(&axes, &[]).unwrap();
        assert_eq!(prim.total_cols, 9);
        let mut delta = Vec::new();
        prim.eval_sparse_delta_into(&axes, &[(0, 0.875), (1, 0.125)], &mut delta);
        let psi_sparse = prim.materialize_psi(&delta);
        assert!((psi_sparse[0] - 1.0).abs() < 1.0e-12);
    }

    #[test]
    fn test_build_varying_axes_validation_errors() {
        let dup = vec![mk_range("x", 0, 0.5, 0.5), mk_range("x", 1, 0.5, 0.5)];
        assert!(build_varying_axes(None, &dup).is_err());
        let dup_wire = vec![mk_range("a", 0, 0.5, 0.5), mk_range("b", 0, 0.5, 0.5)];
        assert!(build_varying_axes(None, &dup_wire).is_err());
        let bad_bounds = vec![PafaControlDesc {
            control_id: "bad".into(),
            wire_ctrl_idx: 0,
            kind: PafaControlKind::Range {
                safe_min: 1.0,
                safe_max: 0.0,
                default_val: 0.5,
                pivot_val: 0.5,
            },
        }];
        assert!(build_varying_axes(None, &bad_bounds).is_err());
        let empty_sw = vec![PafaControlDesc {
            control_id: "sw".into(),
            wire_ctrl_idx: 0,
            kind: PafaControlKind::Switch {
                active_options: vec![],
                declared_option_names: vec![],
                default_option: 0,
                pivot_option: 0,
            },
        }];
        assert!(build_varying_axes(None, &empty_sw).is_err());
    }

    #[test]
    fn test_switch_axis_helpers_cholesky_singular_and_dim_cap() {
        assert_eq!(round_half_away_i64(-2.6), -3);
        assert_eq!(phys_to_u_norm(0.5, 0.5, 0.5), 0.0);
        let sw_one = VaryingAxis {
            orig_idx: 0,
            wire_ctrl_idx: 0,
            control_id: "sw1".into(),
            pivot_val: 2.0,
            kind: AxisKind::Switch {
                sorted_active_opts: vec![2],
                pivot_opt: 2,
            },
        };
        assert_eq!(normalize_axis_01(&sw_one, 2.0), 0.0);
        let sw_multi = VaryingAxis {
            orig_idx: 0,
            wire_ctrl_idx: 0,
            control_id: "swm".into(),
            pivot_val: 0.0,
            kind: AxisKind::Switch {
                sorted_active_opts: vec![0, 1, 2],
                pivot_opt: 0,
            },
        };
        assert!((normalize_axis_01(&sw_multi, 1.0) - 0.5).abs() < 1.0e-12);
        assert_eq!(delta_axis(&sw_multi, 1.0, 1.0), 0.0);
        assert_eq!(delta_axis(&sw_multi, 0.0, 2.0), 1.0);
        assert_eq!(eval_half_axis(&sw_multi, 0.5, true), 0.0);
        assert!(build_orthonormal_helmert(0).is_empty());

        let ctrls_sw = vec![PafaControlDesc {
            control_id: "mode".into(),
            wire_ctrl_idx: 0,
            kind: PafaControlKind::Switch {
                active_options: vec![0, 1, 2],
                declared_option_names: vec!["a".into(), "b".into(), "c".into()],
                default_option: 0,
                pivot_option: 0,
            },
        }];
        let axes_sw = build_varying_axes(None, &ctrls_sw).unwrap().axes;
        let prim_sw = PrimaryDesign::build(&axes_sw, &[]).unwrap();
        let mut delta = Vec::new();
        prim_sw.eval_sparse_delta_into(&axes_sw, &[(0, 2.0)], &mut delta);
        assert!(!delta.is_empty());

        // Singular Cholesky upper matrix must return SingularMatrix error.
        let mut singular = vec![0.0_f64; 3];
        singular[0] = 1.0;
        assert!(invert_from_uplo_u_cholesky(2, &singular).is_err());

        // 10 switches with 11 options each gracefully caps columns within PAFA_MAX_PRIMARY_DIM.
        let many_sw: Vec<PafaControlDesc> = (0..10)
            .map(|i| PafaControlDesc {
                control_id: format!("s{i}"),
                wire_ctrl_idx: i,
                kind: PafaControlKind::Switch {
                    active_options: (0..11_u8).collect(),
                    declared_option_names: (0..11).map(|o| format!("o{o}")).collect(),
                    default_option: 0,
                    pivot_option: 0,
                },
            })
            .collect();
        let axes_many = build_varying_axes(None, &many_sw).unwrap().axes;
        let prim_many = PrimaryDesign::build(&axes_many, &[]).unwrap();
        assert!(prim_many.total_cols <= PAFA_MAX_PRIMARY_DIM);

        // Passing > 21 synthetic range axes exceeds PAFA_MAX_PRIMARY_DIM (85) -> InvalidDimensions.
        let overflow_axes: Vec<VaryingAxis> = (0..22)
            .map(|i| VaryingAxis {
                orig_idx: i,
                wire_ctrl_idx: i % 16,
                control_id: format!("r{i:02}"),
                pivot_val: 0.5,
                kind: AxisKind::Range {
                    safe_min: 0.0,
                    safe_max: 1.0,
                    inv_span: 1.0,
                    u_pivot_norm: 0.0,
                    span_neg: 1.0,
                    span_pos: 1.0,
                },
            })
            .collect();
        assert!(PrimaryDesign::build(&overflow_axes, &[]).is_err());
    }
}
