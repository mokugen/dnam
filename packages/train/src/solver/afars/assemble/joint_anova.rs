//! Helmert sum-to-zero Joint Sparse Functional-ANOVA solver for arbitrary scattered hub-free
//! control designs (`ADR-0030`, `REQ-1.6`, `REQ-5.3`, `ref[train.pipeline.control-projection-fit]`).
//!
//! Solves global intercept `c_0`, discrete switch marginals & observed 2-switch interactions, and
//! `K_p <= 5`-knot continuous main-effect splines jointly in orthonormal Helmert sum-to-zero gauge
//! (`H_K^T H_K = I`, `1^T H_K = 0`) via `f64` `uplo='U'` Cholesky normal equations (`< 2 ms`) with
//! adaptive second-difference smoothness regularization, algebraically shifts to `(s_0, u_0)`, and
//! screens residual switch-conditioned 1D curves (`cond_sw`) by BIC.

mod bgs_polish;
mod design;
mod pack_wire;

use dnam_vm::bin::{AFARS_MAX_KNOTS, AFARS_Z_HEAD_DIM};

use crate::linalg::cholesky::solve_uplo_u_cholesky;
use crate::wide_gram::{uplo_u_index, uplo_u_packed_len};

use super::super::stem::AfarsControlMeta;
use super::OwnedSettingInput;
pub use bgs_polish::{BGS_MAX_PULLBACK_RANK, BGS_SWEEP_COUNT};
use bgs_polish::{
    CachedHelmertChannel, factorize_and_solve_helmert_channel, polish_helmert_coupled_rank4_bgs,
};
pub(super) use design::is_complete_star_ray_design;
use design::{HelmertDesign, build_helmert_design};
pub(super) use pack_wire::pack_joint_helmert_into_wire;

/// Smoothness penalty weight for weakly supported knots (`D_2 y = 0` linear fill).
const SECOND_DIFF_MU_SPARSE: f64 = 1.0e-2;
/// Light smoothness weight for well-supported knots (preserves sharp nonlinear tapers).
const SECOND_DIFF_MU_DENSE: f64 = 1.0e-4;

/// Solves a single scalar channel (`theta[i]` or `z_head[m]`) via `uplo='U'` Cholesky in Helmert
/// sum-to-zero gauge with adaptive second-difference smoothness penalty and per-column sparsity
/// masking (`active_cols[j] == false` pins `beta[j] === 0.0` cleanly with `0` cross-control leak).
fn solve_helmert_scalar_channel(
    design: &HelmertDesign,
    values: &[f64],
    weights: &[f64],
    active_cols: &[bool],
    anchor_default_zero: bool,
) -> Vec<f64> {
    let m = design.total_cols;
    if m == 0 || values.is_empty() {
        return vec![0.0_f64; m];
    }
    let max_abs = values.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
    if max_abs <= 1.0e-10 {
        return vec![0.0_f64; m];
    }

    let mut gram = vec![0.0_f64; uplo_u_packed_len(m)];
    let mut rhs = vec![0.0_f64; m];
    let mut w_sum = 0.0_f64;
    let mut max_w = 0.0_f64;
    for (row, (&y, &w)) in design.rows.iter().zip(values.iter().zip(weights)) {
        if !y.is_finite() || !w.is_finite() || w <= 0.0 {
            continue;
        }
        w_sum += w;
        max_w = max_w.max(w);
        for c in 0..m {
            if !active_cols[c] {
                continue;
            }
            let wc = w * row[c];
            if wc == 0.0 {
                continue;
            }
            rhs[c] += wc * y;
            for r in 0..=c {
                if active_cols[r] && row[r] != 0.0 {
                    gram[uplo_u_index(r, c)] += row[r] * wc;
                }
            }
        }
    }
    if w_sum <= 1.0e-12 {
        return vec![0.0_f64; m];
    }

    // Measure true data-term diagonals, apply adaptive second-difference smoothness penalty, and
    // add tiny relative ridge BEFORE imposing any `anchor_default_zero` rank-1 constraint so
    // `w_anc` cannot inflate `max_diag` and over-shrink active spline knots.
    let mean_w = (w_sum / (values.len().max(1) as f64)).max(1.0e-6);
    let mut max_diag = 0.0_f64;
    for j in 0..m {
        if active_cols[j] {
            max_diag = max_diag.max(gram[uplo_u_index(j, j)]);
        }
    }

    // Adaptive second-difference penalty per active continuous control in Helmert coordinates.
    for cb in &design.cont_blocks {
        let cols = cb.knots.len() - 1;
        if cols == 0 || !active_cols[cb.col_start] {
            continue;
        }
        let mut min_block_diag = f64::INFINITY;
        for j in 0..cols {
            min_block_diag =
                min_block_diag.min(gram[uplo_u_index(cb.col_start + j, cb.col_start + j)]);
        }
        let mu = if min_block_diag < 0.1 * mean_w {
            SECOND_DIFF_MU_SPARSE * mean_w
        } else {
            SECOND_DIFF_MU_DENSE * mean_w
        };
        for c in 0..cols {
            for r in 0..=c {
                gram[uplo_u_index(cb.col_start + r, cb.col_start + c)] += mu * cb.d2_pen[r][c];
            }
        }
    }

    let ridge = (max_diag * 1.0e-6).max(1.0e-10);
    for j in 1..m {
        if active_cols[j] {
            gram[uplo_u_index(j, j)] += ridge;
        } else {
            gram[uplo_u_index(j, j)] = 1.0;
            rhs[j] = 0.0;
        }
    }
    gram[uplo_u_index(0, 0)] += 1.0e-12;

    // When `anchor_default_zero == true` (default-centered solve or Path-1 zero-WAV GRAS re-solve
    // on pre-shifted records), enforce `f(s_0, u_0) == 0` via rank-1 penalty AFTER computing
    // data-only `max_diag` and `ridge` so Arena 0..3 stay 0-ULP invariant without knot shrinkage.
    if anchor_default_zero {
        let w_anc = (max_diag.max(max_w) * 1.0e4).max(1.0e2);
        let drow = &design.default_row;
        for c in 0..m {
            if !active_cols[c] {
                continue;
            }
            let wc = w_anc * drow[c];
            if wc == 0.0 {
                continue;
            }
            for r in 0..=c {
                if active_cols[r] && drow[r] != 0.0 {
                    gram[uplo_u_index(r, c)] += drow[r] * wc;
                }
            }
        }
    }

    let mut sol = solve_uplo_u_cholesky(&gram, &rhs, 0.0).unwrap_or_else(|_| vec![0.0_f64; m]);
    for j in 0..m {
        if !active_cols[j] {
            sol[j] = 0.0;
        }
    }
    sol
}

/// Solved switch row `(match_mask, match_opts, deltas, z_head)` shifted so `sw(s_0) === 0`.
pub(super) struct JointSwitchRowSolved {
    pub match_mask: u16,
    pub match_opts: [u8; 16],
    pub deltas: Vec<f64>,
    pub z_head: [f64; AFARS_Z_HEAD_DIM],
}

/// Result of Joint Helmert-ANOVA estimation prior to wire packing.
pub(super) struct JointHelmertSolution {
    /// Predicted default-pose `(s_0, u_0)` target deltas (relative to `Theta_board`).
    pub default_theta: Vec<f64>,
    /// Predicted default-pose `(s_0, u_0)` `z_head[0..8]`.
    pub default_z_head: [f64; AFARS_Z_HEAD_DIM],
    /// Switch rows shifted to `s_0 === 0`.
    pub sw_rows: Vec<JointSwitchRowSolved>,
    /// Continuous 1D curves shifted to `y[anchor_idx] === 0`.
    pub curves_1d: Vec<JointCurve1DSolved>,
}

pub(super) struct JointCurve1DSolved {
    pub ctrl_idx: u8,
    pub knots: Vec<f32>,
    pub anchor_idx: u8,
    pub y_theta: Vec<Vec<f64>>,
    pub y_z: [[f64; AFARS_MAX_KNOTS]; AFARS_Z_HEAD_DIM],
    pub importance: Vec<f64>,
}

/// Sentinel threshold separating unrouted `expand_subset_result` placeholder entries (`1.0e-4`)
/// from genuinely routed Hessian diagonals (`> 1.5e-4`).
const UNROUTED_PREC_THRESHOLD: f64 = 1.5e-4;

/// Computes median of genuinely routed positive finite precisions (`v > UNROUTED_PREC_THRESHOLD`,
/// `1.0` fallback) so unrouted `1.0e-4` placeholders never collapse the median or get lifted into
/// fake zero anchors, while bounding cross-setting ERB-whitened `d / target_energy` scale ratios.
fn median_routed(vals: &[f64]) -> f64 {
    let mut pos: Vec<f64> = vals
        .iter()
        .copied()
        .filter(|&v| v.is_finite() && v > UNROUTED_PREC_THRESHOLD)
        .collect();
    if pos.is_empty() {
        return 1.0;
    }
    pos.sort_by(|a, b| a.total_cmp(b));
    let mid = pos.len() / 2;
    if pos.len().is_multiple_of(2) {
        0.5 * (pos[mid - 1] + pos[mid])
    } else {
        pos[mid]
    }
}

/// Level-2 additive main-effect multiplier per setting: keeps `1.0` on single-axis sweeps,
/// `ReferencePivot`, declared default, and 1-control stops/switches, while down-weighting multi-knob
/// continuous interaction probes (`>= 2` continuous knobs off pivot) to `0.25` during additive
/// Level-2 fitting (leaving them at full `1.0` weight in Level-3 `cliques.rs`).
fn level2_additive_setting_scale(
    s: &OwnedSettingInput,
    pivot_u: &[f32; 16],
    meta: &AfarsControlMeta,
) -> f64 {
    if s.is_sweep || s.is_reference_pivot {
        return 1.0;
    }
    if meta
        .moved_controls_from_default(&s.switch_opts, &s.u_norm)
        .is_empty()
    {
        return 1.0;
    }
    let p = meta.num_controls.min(16);
    let moved_cont = (0..p)
        .filter(|&c| !meta.is_switch(c) && (s.u_norm[c] - pivot_u[c]).abs() > 1.0e-3)
        .count();
    if moved_cont >= 2 { 0.25 } else { 1.0 }
}

/// Groups 1D axis observation indices per control `c in 0..P` purely from `settings` (`0-ULP`
/// identical across Path-2 direct assembly and Path-1 zero-WAV `"GRAS"` re-solve):
/// - For continuous controls: every sweep group sharing constant companion controls & switches
///   while varying strictly along `c` (including nonzero Halton companions) plus 1-knob stops.
/// - For switch controls: 1-switch stationary anchors where only `c` departs from pivot/default.
fn collect_1d_axis_observations(
    settings: &[&OwnedSettingInput],
    meta: &AfarsControlMeta,
    pivot_sw: &[u8; 16],
    pivot_u: &[f32; 16],
) -> Vec<Vec<usize>> {
    let p = meta.num_controls.min(16);
    let mut obs = vec![Vec::new(); p];
    // 1. Identify single-axis sweep groups (same switches + same companion u_norm, varying in `c`).
    for (idx, s) in settings.iter().enumerate() {
        if !s.is_sweep {
            continue;
        }
        for c in 0..p {
            if meta.is_switch(c) {
                continue;
            }
            let has_axis_partner = settings.iter().enumerate().any(|(j, other)| {
                j != idx
                    && other.is_sweep
                    && other.switch_opts == s.switch_opts
                    && (other.u_norm[c] - s.u_norm[c]).abs() > 0.05
                    && (0..p).all(|q| {
                        q == c || meta.is_switch(q) || (other.u_norm[q] - s.u_norm[q]).abs() <= 1e-3
                    })
            });
            if has_axis_partner {
                obs[c].push(idx);
            }
        }
    }
    // 2. Include 1-control stationary settings differing from pivot strictly in `c`.
    for (idx, s) in settings.iter().enumerate() {
        if s.is_sweep || s.is_reference_pivot {
            continue;
        }
        let mut diff_c = None;
        let mut count = 0_usize;
        for c in 0..p {
            let differs = if meta.is_switch(c) {
                s.switch_opts[c] != pivot_sw[c]
            } else {
                (s.u_norm[c] - pivot_u[c]).abs() > 1.0e-3
            };
            if differs {
                diff_c = Some(c);
                count += 1;
            }
        }
        if count == 1
            && let Some(c) = diff_c
        {
            obs[c].push(idx);
        }
    }
    for v in &mut obs {
        v.sort_unstable();
        v.dedup();
    }
    obs
}

/// Builds a per-channel column-activity mask for `design`, pinning a control block's Helmert
/// columns to `0.0` whenever its 1D axis observations leave this channel unrouted (`max prec <=
/// UNROUTED_PREC_THRESHOLD` and within-axis knot span `<= 1e-9`), preventing multi-knob probes
/// (`dopt_probe_*`) from leaking residuals onto unrouted controls (e.g. `GDi`/`z_head` onto
/// `PureOutputGain`).
fn build_channel_active_cols(
    design: &HelmertDesign,
    axis_obs: &[Vec<usize>],
    vals_buf: &[f64],
    raw_prec: &[f64],
) -> Vec<bool> {
    let mut active = vec![true; design.total_cols];
    for cb in &design.cont_blocks {
        let obs = &axis_obs[cb.ctrl_idx];
        if obs.is_empty() {
            continue;
        }
        let mut max_p = 0.0_f64;
        let mut vmin = f64::INFINITY;
        let mut vmax = f64::NEG_INFINITY;
        for &idx in obs {
            max_p = max_p.max(raw_prec[idx]);
            let v = vals_buf[idx];
            vmin = vmin.min(v);
            vmax = vmax.max(v);
        }
        let span = if vmin.is_finite() && vmax.is_finite() {
            vmax - vmin
        } else {
            0.0
        };
        if max_p <= UNROUTED_PREC_THRESHOLD && span <= 1.0e-9 {
            let cols = cb.knots.len() - 1;
            for j in 0..cols {
                active[cb.col_start + j] = false;
            }
        }
    }
    for sb in &design.sw_blocks {
        let obs = &axis_obs[sb.ctrl_idx];
        if obs.is_empty() {
            continue;
        }
        let mut max_p = 0.0_f64;
        let mut max_abs = 0.0_f64;
        for &idx in obs {
            max_p = max_p.max(raw_prec[idx]);
            max_abs = max_abs.max(vals_buf[idx].abs());
        }
        if max_p <= UNROUTED_PREC_THRESHOLD && max_abs <= 1.0e-9 {
            let cols = sb.opts.len() - 1;
            for j in 0..cols {
                active[sb.col_start + j] = false;
            }
        }
    }
    active
}

/// Runs Joint Sparse Functional-ANOVA in orthonormal Helmert sum-to-zero gauge across all enabled
/// scattered settings (`< 2 ms`, `f64` `uplo='U'` Cholesky).
#[must_use]
pub(super) fn solve_joint_helmert_anova(
    settings: &[&OwnedSettingInput],
    meta: &AfarsControlMeta,
    n_coords: usize,
    anchor_default_zero: bool,
) -> JointHelmertSolution {
    let design = build_helmert_design(settings, meta);
    let m = design.total_cols;
    let w_cnt = settings.len();
    let (pivot_sw, pivot_u) = settings
        .iter()
        .find(|s| s.is_reference_pivot)
        .map_or((meta.default_switch_opts, meta.default_u_norm), |s| {
            (s.switch_opts, s.u_norm)
        });
    let axis_obs = collect_1d_axis_observations(settings, meta, &pivot_sw, &pivot_u);
    let has_sweeps = settings.iter().any(|s| s.is_sweep);
    let setting_scales: Vec<f64> = settings
        .iter()
        .map(|s| {
            if has_sweeps {
                level2_additive_setting_scale(s, &pivot_u, meta)
            } else {
                1.0
            }
        })
        .collect();

    let mut beta_theta: Vec<Vec<f64>> = Vec::with_capacity(n_coords);
    let mut cached_chans: Vec<CachedHelmertChannel> = Vec::with_capacity(n_coords);
    let mut vals_buf = vec![0.0_f64; w_cnt];
    let mut raw_prec = vec![0.0_f64; w_cnt];
    let mut clamped_prec = vec![0.0_f64; w_cnt];
    let mut wts_buf = vec![0.0_f64; w_cnt];
    let mut coord_mean_prec = vec![1.0_f64; n_coords];
    let alpha_w: Vec<f64> = settings
        .iter()
        .enumerate()
        .map(|(idx, s)| s.stem_weight * setting_scales[idx])
        .collect();

    for i in 0..n_coords {
        for (idx, s) in settings.iter().enumerate() {
            vals_buf[idx] = s.theta.get(i).copied().unwrap_or(0.0);
            raw_prec[idx] = s.diag_prec.get(i).copied().unwrap_or(1.0e-4).max(1.0e-4);
        }
        let active_cols = build_channel_active_cols(&design, &axis_obs, &vals_buf, &raw_prec);
        let med = median_routed(&raw_prec);
        let lo_p = (0.25 * med).max(1.0e-3);
        let hi_p = (2.5 * med).max(lo_p);
        let mut p_sum = 0.0_f64;
        for (idx, s) in settings.iter().enumerate() {
            let pr = if raw_prec[idx] > UNROUTED_PREC_THRESHOLD {
                raw_prec[idx].clamp(lo_p, hi_p)
            } else {
                1.0e-4
            };
            clamped_prec[idx] = pr;
            p_sum += s.stem_weight * raw_prec[idx];
        }
        coord_mean_prec[i] = (p_sum / (w_cnt.max(1) as f64)).max(1.0e-4);
        let (beta_i, chan_i) = factorize_and_solve_helmert_channel(
            &design,
            &vals_buf,
            &alpha_w,
            &clamped_prec,
            &raw_prec,
            &active_cols,
            anchor_default_zero,
        );
        beta_theta.push(beta_i);
        cached_chans.push(chan_i);
    }

    // 2-sweep cached-Cholesky coupled rank-4 `B_w` Block-Gauss-Seidel polish (`< 0.1 ms`).
    let _ = polish_helmert_coupled_rank4_bgs(
        &design,
        settings,
        &setting_scales,
        &cached_chans,
        &mut beta_theta,
        BGS_SWEEP_COUNT,
    );

    let mut beta_z: Vec<Vec<f64>> = Vec::with_capacity(AFARS_Z_HEAD_DIM);
    for z_idx in 0..AFARS_Z_HEAD_DIM {
        for (idx, s) in settings.iter().enumerate() {
            vals_buf[idx] = s.z_head[z_idx];
            raw_prec[idx] = f64::from(s.z_prec[z_idx]).max(1.0e-4);
        }
        let active_cols = build_channel_active_cols(&design, &axis_obs, &vals_buf, &raw_prec);
        let med = median_routed(&raw_prec);
        let lo_p = (0.25 * med).max(1.0e-3);
        let hi_p = (2.5 * med).max(lo_p);
        for (idx, s) in settings.iter().enumerate() {
            let pr = if raw_prec[idx] > UNROUTED_PREC_THRESHOLD {
                raw_prec[idx].clamp(lo_p, hi_p)
            } else {
                1.0e-4
            };
            wts_buf[idx] = s.stem_weight * setting_scales[idx] * pr;
        }
        beta_z.push(solve_helmert_scalar_channel(
            &design,
            &vals_buf,
            &wts_buf,
            &active_cols,
            anchor_default_zero,
        ));
    }

    let eval_at_default = |beta: &[f64]| -> f64 {
        design
            .default_row
            .iter()
            .zip(beta)
            .take(m)
            .map(|(&d, &b)| d * b)
            .sum()
    };
    let default_theta: Vec<f64> = beta_theta.iter().map(|b| eval_at_default(b)).collect();
    let mut default_z_head = [0.0_f64; AFARS_Z_HEAD_DIM];
    for z_idx in 0..AFARS_Z_HEAD_DIM {
        default_z_head[z_idx] = eval_at_default(&beta_z[z_idx]);
    }

    // Extract Level 1 switch rows shifted so `sw(s_0) === 0`.
    let mut sw_rows = Vec::new();
    for sb in &design.sw_blocks {
        let cols = sb.opts.len() - 1;
        for (pos, &opt) in sb.opts.iter().enumerate() {
            if pos == sb.default_pos {
                continue;
            }
            let mut row_th = vec![0.0_f64; n_coords];
            let mut row_z = [0.0_f64; AFARS_Z_HEAD_DIM];
            for i in 0..n_coords {
                let mut v_opt = 0.0_f64;
                let mut v_def = 0.0_f64;
                for j in 0..cols {
                    let bj = beta_theta[i][sb.col_start + j];
                    v_opt += sb.helmert[pos][j] * bj;
                    v_def += sb.helmert[sb.default_pos][j] * bj;
                }
                row_th[i] = v_opt - v_def;
            }
            for z_idx in 0..AFARS_Z_HEAD_DIM {
                let mut v_opt = 0.0_f64;
                let mut v_def = 0.0_f64;
                for j in 0..cols {
                    let bj = beta_z[z_idx][sb.col_start + j];
                    v_opt += sb.helmert[pos][j] * bj;
                    v_def += sb.helmert[sb.default_pos][j] * bj;
                }
                row_z[z_idx] = v_opt - v_def;
            }
            let mut match_opts = [0_u8; 16];
            match_opts[sb.ctrl_idx] = opt;
            sw_rows.push(JointSwitchRowSolved {
                match_mask: 1_u16 << sb.ctrl_idx,
                match_opts,
                deltas: row_th,
                z_head: row_z,
            });
        }
    }
    for sp in &design.sw_pairs {
        let row_th: Vec<f64> = (0..n_coords).map(|i| beta_theta[i][sp.col_idx]).collect();
        let mut row_z = [0.0_f64; AFARS_Z_HEAD_DIM];
        for z_idx in 0..AFARS_Z_HEAD_DIM {
            row_z[z_idx] = beta_z[z_idx][sp.col_idx];
        }
        sw_rows.push(JointSwitchRowSolved {
            match_mask: sp.mask,
            match_opts: sp.opts,
            deltas: row_th,
            z_head: row_z,
        });
    }

    // Extract Level 2 continuous 1D curves shifted so `y[anchor_idx] === 0.0`.
    let mut curves_1d = Vec::with_capacity(design.cont_blocks.len());
    for cb in &design.cont_blocks {
        let k_cnt = cb.knots.len();
        let cols = k_cnt - 1;
        let mut y_theta = vec![vec![0.0_f64; k_cnt]; n_coords];
        let mut importance = vec![0.0_f64; n_coords];
        for i in 0..n_coords {
            let mut raw = vec![0.0_f64; k_cnt];
            for k in 0..k_cnt {
                let mut v = 0.0_f64;
                for j in 0..cols {
                    v += cb.helmert[k][j] * beta_theta[i][cb.col_start + j];
                }
                raw[k] = v;
            }
            let anc_v = raw[cb.anchor_idx];
            for k in 0..k_cnt {
                let shifted = if k == cb.anchor_idx {
                    0.0
                } else {
                    raw[k] - anc_v
                };
                y_theta[i][k] = shifted;
                importance[i] += shifted * shifted * coord_mean_prec[i];
            }
        }
        let mut y_z = [[0.0_f64; AFARS_MAX_KNOTS]; AFARS_Z_HEAD_DIM];
        for z_idx in 0..AFARS_Z_HEAD_DIM {
            let mut raw = [0.0_f64; AFARS_MAX_KNOTS];
            for k in 0..k_cnt {
                let mut v = 0.0_f64;
                for j in 0..cols {
                    v += cb.helmert[k][j] * beta_z[z_idx][cb.col_start + j];
                }
                raw[k] = v;
            }
            let anc_v = raw[cb.anchor_idx];
            for k in 0..k_cnt {
                y_z[z_idx][k] = if k == cb.anchor_idx {
                    0.0
                } else {
                    raw[k] - anc_v
                };
            }
        }
        curves_1d.push(JointCurve1DSolved {
            ctrl_idx: cb.ctrl_idx as u8,
            knots: cb.knots.clone(),
            anchor_idx: cb.anchor_idx as u8,
            y_theta,
            y_z,
            importance,
        });
    }

    JointHelmertSolution {
        default_theta,
        default_z_head,
        sw_rows,
        curves_1d,
    }
}

#[cfg(test)]
mod tests {
    use dnam_vm::bin::{AfarsTargetId, AfarsTargetKind, ControlBusAfarsV5Wire, StripLParam};

    use super::super::ShiftedSettingView;
    use super::design::build_orthonormal_helmert;
    use super::*;

    #[test]
    fn test_helmert_orthonormality_and_scattered_hub_free_anova_recovery() {
        for k in 2..=5 {
            let h = build_orthonormal_helmert(k);
            assert_eq!(h.len(), k);
            for c in 0..(k - 1) {
                let col_sum: f64 = h.iter().map(|r| r[c]).sum();
                assert!(col_sum.abs() < 1.0e-12, "sum-to-zero failed for k={k}");
                for c2 in 0..(k - 1) {
                    let dot: f64 = h.iter().map(|r| r[c] * r[c2]).sum();
                    let expected = if c == c2 { 1.0 } else { 0.0 };
                    assert!((dot - expected).abs() < 1.0e-12);
                }
            }
        }

        // Purely hub-free scattered dataset (zero star-rays at u_0 = [-1, -1], sw_0 = 0):
        // f(s, u0, u1) = -0.3 + 0.6 * I(s==1) + 0.8*(u0 + 1) + 0.1*(u0 + 1)^2 - 0.5*(u1 + 1).
        let mut meta = AfarsControlMeta {
            num_controls: 3,
            switch_ctrl_mask: 1 << 2,
            ..AfarsControlMeta::default()
        };
        meta.default_u_norm[0] = -1.0;
        meta.default_u_norm[1] = -1.0;
        meta.default_switch_opts[2] = 0;

        let ground_truth = |sw: u8, u0: f32, u1: f32| -> f64 {
            let x0 = f64::from(u0 + 1.0);
            let x1 = f64::from(u1 + 1.0);
            let sw_v = if sw == 1 { 0.6 } else { 0.0 };
            -0.3 + sw_v + 0.8 * x0 + 0.1 * x0 * x0 - 0.5 * x1
        };

        // Antithetic interior-anchored 5-knot V-fold sweeps + OA switch anchors (ZERO star-rays!).
        let mut poses: Vec<(u8, f32, f32)> = vec![(0, 0.0, 0.0), (1, 0.5, -0.5), (1, -0.5, 0.5)];
        for &k in &[-1.0_f32, -0.5, 0.0, 0.5, 1.0] {
            poses.push((0, k, 0.35)); // sweep u0 at u1 = +0.35
            poses.push((1, -0.5, k)); // sweep u1 at u0 = -0.50, sw = 1
        }

        let owned: Vec<OwnedSettingInput> = poses
            .iter()
            .enumerate()
            .map(|(idx, &(sw, u0, u1))| {
                let mut u = [0.0_f32; 16];
                u[0] = u0;
                u[1] = u1;
                let mut s = [0_u8; 16];
                s[2] = sw;
                let v = ground_truth(sw, u0, u1);
                OwnedSettingInput {
                    is_reference_pivot: idx == 0,
                    is_sweep: idx >= 3,
                    enabled: true,
                    stem_weight: 1.0,
                    switch_opts: s,
                    u_norm: u,
                    theta: vec![v, 0.5 * v],
                    z_head: [v, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                    z_prec: [5.0; AFARS_Z_HEAD_DIM],
                    diag_prec: vec![5.0, 5.0],
                    pullback_b_rows: Vec::new(),
                }
            })
            .collect();
        let refs: Vec<&OwnedSettingInput> = owned.iter().collect();
        assert!(!is_complete_star_ray_design(&refs, &meta));

        let sol = solve_joint_helmert_anova(&refs, &meta, 2, false);
        let gt_def = ground_truth(0, -1.0, -1.0);
        assert!(
            (sol.default_theta[0] - gt_def).abs() < 2.0e-3,
            "default prediction mismatch: {} vs {gt_def}",
            sol.default_theta[0]
        );
        assert_eq!(sol.sw_rows.len(), 1);
        assert!(
            (sol.sw_rows[0].deltas[0] - 0.6).abs() < 2.0e-3,
            "switch marginal mismatch: {}",
            sol.sw_rows[0].deltas[0]
        );
        assert_eq!(sol.curves_1d.len(), 2);
        let c0 = &sol.curves_1d[0];
        let hi_k = c0.knots.len() - 1;
        assert!(
            (c0.y_theta[0][hi_k] - 2.0).abs() < 5.0e-3,
            "u0 main effect at +1 mismatch: {}",
            c0.y_theta[0][hi_k]
        );

        // Pack into wire + verify BIC `cond_sw` screening runs cleanly and `anchor_default_zero`
        // pins `default_theta` to `0.0` on pre-shifted records.
        let shifted_owned: Vec<OwnedSettingInput> = owned
            .iter()
            .map(|o| {
                let mut z = o.z_head;
                z[0] -= sol.default_z_head[0];
                OwnedSettingInput {
                    is_reference_pivot: o.is_reference_pivot,
                    is_sweep: o.is_sweep,
                    enabled: o.enabled,
                    stem_weight: o.stem_weight,
                    switch_opts: o.switch_opts,
                    u_norm: o.u_norm,
                    theta: vec![
                        o.theta[0] - sol.default_theta[0],
                        o.theta[1] - sol.default_theta[1],
                    ],
                    z_head: z,
                    z_prec: o.z_prec,
                    diag_prec: o.diag_prec.clone(),
                    pullback_b_rows: o.pullback_b_rows.clone(),
                }
            })
            .collect();
        let shifted_refs: Vec<&OwnedSettingInput> = shifted_owned.iter().collect();
        let sol_anc = solve_joint_helmert_anova(&shifted_refs, &meta, 2, true);
        assert!(sol_anc.default_theta[0].abs() < 1.0e-4);

        let views: Vec<ShiftedSettingView<'_>> = shifted_owned
            .iter()
            .map(|o| ShiftedSettingView {
                is_sweep: o.is_sweep,
                switch_opts: o.switch_opts,
                u_norm: o.u_norm,
                theta: o.theta.clone(),
                z_head: o.z_head,
                z_prec: o.z_prec,
                diag_prec: o.diag_prec.clone(),
                effective_weight: 1.0,
                _marker: core::marker::PhantomData,
            })
            .collect();
        let mut wire = ControlBusAfarsV5Wire::active_empty();
        wire.hdr.num_targets = 2;
        wire.hdr.switch_ctrl_mask =
            zerocopy::byteorder::little_endian::U16::new(meta.switch_ctrl_mask);
        wire.hdr.default_switch_opts = meta.default_switch_opts;
        let tid0 = AfarsTargetId::encode(AfarsTargetKind::StripL {
            strip: 0,
            stage: 4,
            lane: 0,
            param: StripLParam::Log2Fc,
        });
        let tid1 = AfarsTargetId::encode(AfarsTargetKind::StripL {
            strip: 0,
            stage: 4,
            lane: 1,
            param: StripLParam::Log2Fc,
        });
        wire.target_ids[0] = zerocopy::byteorder::little_endian::U16::new(tid0.unwrap().0);
        wire.target_ids[1] = zerocopy::byteorder::little_endian::U16::new(tid1.unwrap().0);
        wire.recompute_tier_target_ends().unwrap();
        let (n_sw, n_c1d) =
            pack_joint_helmert_into_wire(&mut wire, &sol_anc, &views, &meta, 2).unwrap();
        assert_eq!((n_sw, n_c1d), (1, 2));
    }
}
