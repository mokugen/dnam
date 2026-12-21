//! Orthonormal Helmert sum-to-zero design matrix construction for Joint Sparse Functional-ANOVA
//! (`ADR-0030`, `REQ-1.6`, `REQ-5.3`, `ref[train.pipeline.control-projection-fit]`).

use std::collections::BTreeMap;

use dnam_vm::bin::{AFARS_MAX_KNOTS, AFARS_MAX_SW_ROWS};

use super::super::super::stem::AfarsControlMeta;
use super::super::OwnedSettingInput;
use super::super::de_boor::{estimate_ray_curvature_density, select_de_boor_free_knots};

pub(super) const KNOT_EPS: f32 = 1.0e-3;
const MIN_SPAN_F32: f32 = 1.0e-3;

/// Orthonormal Helmert sum-to-zero contrast matrix `H_K` (`K x (K - 1)`):
/// `H_K^T H_K == I_{K-1}` and `1_K^T H_K == 0`.
#[must_use]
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

/// Evaluates piecewise-linear hat interpolation weights on ascending `knots` at `u`.
fn hat_weights(knots: &[f32], u: f32) -> (usize, usize, f64) {
    let last = knots.len().saturating_sub(1);
    if last == 0 {
        return (0, 0, 0.0);
    }
    let uc = u.clamp(knots[0], knots[last]);
    let mut lo = 0_usize;
    while lo + 1 < last && uc >= knots[lo + 1] {
        lo += 1;
    }
    let hi = lo + 1;
    let h = f64::from(knots[hi] - knots[lo]).max(1.0e-9);
    let alpha = (f64::from(uc - knots[lo]) / h).clamp(0.0, 1.0);
    (lo, hi, alpha)
}

/// Builds `2..=5` ascending knots for continuous control `c` containing `anchor_u`, using
/// De Boor curvature-equidistributed free-knot placement whenever pure 1D axis observations along
/// `c` (holding companion controls constant) contain `> 5` distinct values.
fn build_control_knots(settings: &[&OwnedSettingInput], c: usize, anchor_u: f32) -> Vec<f32> {
    let mut vals = vec![anchor_u.clamp(-1.0, 1.0)];
    for s in settings {
        vals.push(s.u_norm[c].clamp(-1.0, 1.0));
    }
    vals.sort_by(|a, b| a.total_cmp(b));
    let mut uniq: Vec<f32> = Vec::with_capacity(vals.len());
    for v in vals {
        if uniq.last().is_none_or(|&prev| (v - prev).abs() > KNOT_EPS) {
            uniq.push(v);
        }
    }
    if uniq.len() <= 1 || (*uniq.last().unwrap() - uniq[0]) <= MIN_SPAN_F32 {
        return Vec::new();
    }
    if uniq.len() <= AFARS_MAX_KNOTS {
        if let Some(pos) = uniq.iter().position(|&v| (v - anchor_u).abs() <= KNOT_EPS) {
            uniq[pos] = anchor_u;
        }
        return uniq;
    }

    // Group pure 1D axis samples where control `c` varies while all companion controls stay fixed
    // (avoiding cross-control confounding from Halton companion offsets on other controls' sweeps).
    let n_coords = settings.first().map_or(0, |s| s.theta.len());
    let mut axis_samples: Vec<(f32, &OwnedSettingInput)> = Vec::new();
    for (idx, s) in settings.iter().enumerate() {
        let is_axis_partner = settings.iter().enumerate().any(|(j, other)| {
            j != idx
                && other.switch_opts == s.switch_opts
                && (other.u_norm[c] - s.u_norm[c]).abs() > 0.05
                && (0..16).all(|q| q == c || (other.u_norm[q] - s.u_norm[q]).abs() <= 1.0e-3)
        });
        if is_axis_partner {
            axis_samples.push((s.u_norm[c].clamp(-1.0, 1.0), s));
        }
    }
    axis_samples.sort_by(|a, b| a.0.total_cmp(&b.0));

    let mut grouped: Vec<(f32, Vec<f64>, Vec<f64>)> = Vec::new();
    for (v, s) in axis_samples {
        if let Some(last) = grouped.last_mut()
            && (v - last.0).abs() <= KNOT_EPS
        {
            for i in 0..n_coords.min(s.theta.len()) {
                let p = s.stem_weight * s.diag_prec.get(i).copied().unwrap_or(1.0).max(1.0e-4);
                let p_new = last.2[i] + p;
                if p_new > 0.0 {
                    last.1[i] = (last.2[i] * last.1[i] + p * s.theta[i]) / p_new;
                    last.2[i] = p_new;
                }
            }
            continue;
        }
        let mut th = vec![0.0_f64; n_coords];
        let mut pr = vec![0.0_f64; n_coords];
        for i in 0..n_coords.min(s.theta.len()) {
            th[i] = s.theta[i];
            pr[i] = s.stem_weight * s.diag_prec.get(i).copied().unwrap_or(1.0).max(1.0e-4);
        }
        grouped.push((v, th, pr));
    }

    if grouped.len() > AFARS_MAX_KNOTS {
        let axis_u: Vec<f32> = grouped.iter().map(|g| g.0).collect();
        let th_refs: Vec<&[f64]> = grouped.iter().map(|g| g.1.as_slice()).collect();
        let pr_refs: Vec<&[f64]> = grouped.iter().map(|g| g.2.as_slice()).collect();
        let curv = estimate_ray_curvature_density(&axis_u, &th_refs, &pr_refs);
        return select_de_boor_free_knots(&axis_u, &curv, anchor_u);
    }

    // Canonical 5-knot grid spanning `[u_lo, u_hi]` and containing `anchor_u` when extra unique
    // coordinates arise strictly from Halton companion offsets on other controls' sweeps.
    let u_lo = f64::from(uniq[0]);
    let u_hi = f64::from(*uniq.last().unwrap());
    let anc = f64::from(anchor_u.clamp(uniq[0], *uniq.last().unwrap()));
    let mut knots = Vec::with_capacity(AFARS_MAX_KNOTS);
    let has_left = u_lo < anc - 0.05;
    let has_right = u_hi > anc + 0.05;
    let span = u_hi - u_lo;
    if has_left {
        knots.push(u_lo as f32);
        let dl = anc - u_lo;
        if !has_right && span > 1.2 {
            knots.push((u_lo + 0.25 * dl) as f32);
            knots.push((u_lo + 0.50 * dl) as f32);
            knots.push((u_lo + 0.75 * dl) as f32);
        } else if dl > 0.35 {
            knots.push((0.5 * (u_lo + anc)) as f32);
        }
    }
    knots.push(anc as f32);
    if has_right {
        let dr = u_hi - anc;
        if !has_left && span > 1.2 {
            knots.push((anc + 0.25 * dr) as f32);
            knots.push((anc + 0.50 * dr) as f32);
            knots.push((anc + 0.75 * dr) as f32);
        } else if dr > 0.35 {
            knots.push((0.5 * (anc + u_hi)) as f32);
        }
        knots.push(u_hi as f32);
    }
    knots
}

pub(super) struct SwitchBlock {
    pub(super) ctrl_idx: usize,
    pub(super) opts: Vec<u8>,
    pub(super) default_pos: usize,
    pub(super) helmert: Vec<Vec<f64>>,
    pub(super) col_start: usize,
}

pub(super) struct ContBlock {
    pub(super) ctrl_idx: usize,
    pub(super) knots: Vec<f32>,
    pub(super) anchor_idx: usize,
    pub(super) helmert: Vec<Vec<f64>>,
    pub(super) col_start: usize,
    /// `(K - 1) x (K - 1)` second-difference smoothness matrix `(D_2 H_K)^T (D_2 H_K)`.
    pub(super) d2_pen: Vec<Vec<f64>>,
}

pub(super) struct SwitchPairCol {
    pub(super) mask: u16,
    pub(super) opts: [u8; 16],
    pub(super) col_idx: usize,
}

pub(super) struct HelmertDesign {
    pub(super) total_cols: usize,
    pub(super) sw_blocks: Vec<SwitchBlock>,
    pub(super) sw_pairs: Vec<SwitchPairCol>,
    pub(super) cont_blocks: Vec<ContBlock>,
    /// Pre-evaluated design row for each enabled setting (`W x M`).
    pub(super) rows: Vec<Vec<f64>>,
    /// Evaluated design row at declared default pose `(s_0, u_0)` (`M`).
    pub(super) default_row: Vec<f64>,
}

fn build_d2_penalty_in_helmert(k: usize, h: &[Vec<f64>]) -> Vec<Vec<f64>> {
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

fn eval_design_at(
    sw_opts: &[u8; 16],
    u_norm: &[f32; 16],
    sw_blocks: &[SwitchBlock],
    sw_pairs: &[SwitchPairCol],
    cont_blocks: &[ContBlock],
    total_cols: usize,
) -> Vec<f64> {
    let mut phi = vec![0.0_f64; total_cols];
    phi[0] = 1.0;
    for sb in sw_blocks {
        let opt = sw_opts[sb.ctrl_idx];
        let pos = sb
            .opts
            .iter()
            .position(|&o| o == opt)
            .unwrap_or(sb.default_pos);
        let cols = sb.opts.len() - 1;
        for j in 0..cols {
            phi[sb.col_start + j] = sb.helmert[pos][j];
        }
    }
    for sp in sw_pairs {
        let mut rem = sp.mask;
        let mut matched = rem != 0;
        while rem != 0 {
            let c = rem.trailing_zeros() as usize;
            rem &= rem - 1;
            if sw_opts[c] != sp.opts[c] {
                matched = false;
                break;
            }
        }
        if matched {
            phi[sp.col_idx] = 1.0;
        }
    }
    for cb in cont_blocks {
        let (lo, hi, alpha) = hat_weights(&cb.knots, u_norm[cb.ctrl_idx]);
        let w0 = 1.0 - alpha;
        let w1 = alpha;
        let cols = cb.knots.len() - 1;
        for j in 0..cols {
            phi[cb.col_start + j] = w0 * cb.helmert[lo][j] + w1 * cb.helmert[hi][j];
        }
    }
    phi
}

pub(super) fn build_helmert_design(
    settings: &[&OwnedSettingInput],
    meta: &AfarsControlMeta,
) -> HelmertDesign {
    let p = meta.num_controls.min(16);
    let mut col_cursor = 1_usize; // col 0 = intercept c_0
    let mut sw_blocks = Vec::new();
    let mut cont_blocks = Vec::new();

    for c in 0..p {
        if meta.is_switch(c) {
            let def_opt = meta.default_switch_opts[c];
            let mut opts = vec![def_opt];
            for s in settings {
                opts.push(s.switch_opts[c]);
            }
            opts.sort_unstable();
            opts.dedup();
            if opts.len() >= 2 {
                let default_pos = opts.iter().position(|&o| o == def_opt).unwrap_or(0);
                let helmert = build_orthonormal_helmert(opts.len());
                let cols = opts.len() - 1;
                sw_blocks.push(SwitchBlock {
                    ctrl_idx: c,
                    opts,
                    default_pos,
                    helmert,
                    col_start: col_cursor,
                });
                col_cursor += cols;
            }
        } else {
            let anchor_u = meta.default_u_norm[c];
            let knots = build_control_knots(settings, c, anchor_u);
            if knots.len() >= 2 {
                let anchor_idx = knots
                    .iter()
                    .position(|&k| (k - anchor_u).abs() <= KNOT_EPS)
                    .unwrap_or(0);
                let helmert = build_orthonormal_helmert(knots.len());
                let d2_pen = build_d2_penalty_in_helmert(knots.len(), &helmert);
                let cols = knots.len() - 1;
                cont_blocks.push(ContBlock {
                    ctrl_idx: c,
                    knots,
                    anchor_idx,
                    helmert,
                    col_start: col_cursor,
                    d2_pen,
                });
                col_cursor += cols;
            }
        }
    }

    // Add observed 2-switch interaction rows when >= 2 switches vary and row budget permits.
    let mut sw_pairs = Vec::new();
    let mut marginal_sw_rows: usize = sw_blocks.iter().map(|b| b.opts.len() - 1).sum();
    if sw_blocks.len() >= 2 && settings.len() > col_cursor + 2 {
        let mut pair_counts: BTreeMap<(u16, [u8; 16]), usize> = BTreeMap::new();
        for s in settings {
            let moved_sw: Vec<usize> = sw_blocks
                .iter()
                .map(|b| b.ctrl_idx)
                .filter(|&c| s.switch_opts[c] != meta.default_switch_opts[c])
                .collect();
            if moved_sw.len() == 2 {
                let mask = (1_u16 << moved_sw[0]) | (1_u16 << moved_sw[1]);
                let mut opts = [0_u8; 16];
                opts[moved_sw[0]] = s.switch_opts[moved_sw[0]];
                opts[moved_sw[1]] = s.switch_opts[moved_sw[1]];
                *pair_counts.entry((mask, opts)).or_insert(0) += 1;
            }
        }
        for ((mask, opts), _) in pair_counts {
            if marginal_sw_rows >= AFARS_MAX_SW_ROWS || col_cursor + 2 > settings.len() {
                break;
            }
            sw_pairs.push(SwitchPairCol {
                mask,
                opts,
                col_idx: col_cursor,
            });
            col_cursor += 1;
            marginal_sw_rows += 1;
        }
    }

    let rows: Vec<Vec<f64>> = settings
        .iter()
        .map(|s| {
            eval_design_at(
                &s.switch_opts,
                &s.u_norm,
                &sw_blocks,
                &sw_pairs,
                &cont_blocks,
                col_cursor,
            )
        })
        .collect();
    let default_row = eval_design_at(
        &meta.default_switch_opts,
        &meta.default_u_norm,
        &sw_blocks,
        &sw_pairs,
        &cont_blocks,
        col_cursor,
    );

    HelmertDesign {
        total_cols: col_cursor,
        sw_blocks,
        sw_pairs,
        cont_blocks,
        rows,
        default_row,
    }
}

/// Returns `true` when `settings` form a classic complete star-ray dataset anchored directly at
/// `(s_0, u_0)` (every active continuous control has pure 1-control rays on `s_0`, every active
/// switch control has a pure switch-only stem at `u_0`, and an enabled setting sits at `(s_0, u_0)`).
#[must_use]
pub(in super::super) fn is_complete_star_ray_design(
    settings: &[&OwnedSettingInput],
    meta: &AfarsControlMeta,
) -> bool {
    let p = meta.num_controls.min(16);
    if settings.is_empty() || p == 0 {
        return true;
    }
    let has_default_pose = settings.iter().any(|s| {
        meta.moved_controls_from_default(&s.switch_opts, &s.u_norm)
            .is_empty()
    });
    if !has_default_pose {
        return false;
    }
    for c in 0..p {
        let mut varies = false;
        let mut has_pure_ray = false;
        for s in settings {
            let moved = meta.moved_controls_from_default(&s.switch_opts, &s.u_norm);
            if moved.contains(&c) {
                varies = true;
                if meta.is_switch(c) {
                    if moved.iter().all(|&m| meta.is_switch(m)) {
                        has_pure_ray = true;
                    }
                } else if moved.len() == 1 && moved[0] == c {
                    has_pure_ray = true;
                }
            }
        }
        if varies && !has_pure_ray {
            return false;
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use dnam_vm::bin::{AFARS_Z_HEAD_DIM, ControlClampDescriptorWire};
    use zerocopy::FromZeros;
    use zerocopy::byteorder::little_endian::{F32, U16};

    use super::*;

    fn mk_meta_two_switches_three_cont() -> AfarsControlMeta {
        let mut sw0 = ControlClampDescriptorWire::new_zeroed();
        sw0.ctrl_kind = 1;
        sw0.active_options_mask = U16::new(0b11);
        let mut sw1 = ControlClampDescriptorWire::new_zeroed();
        sw1.ctrl_kind = 1;
        sw1.active_options_mask = U16::new(0b11);
        let mut c2 = ControlClampDescriptorWire::new_zeroed();
        c2.scale_norm = F32::new(2.0);
        c2.offset_norm = F32::new(-1.0);
        c2.default_val = F32::new(1.0); // left-only span
        let mut c3 = ControlClampDescriptorWire::new_zeroed();
        c3.scale_norm = F32::new(2.0);
        c3.offset_norm = F32::new(-1.0);
        c3.default_val = F32::new(0.0); // right-only span
        let mut c4 = ControlClampDescriptorWire::new_zeroed();
        c4.scale_norm = F32::new(2.0);
        c4.offset_norm = F32::new(-1.0);
        c4.default_val = F32::new(0.5); // interior span
        AfarsControlMeta::from_descriptors(&[sw0, sw1, c2, c3, c4])
    }

    fn mk_setting(sw: [u8; 16], u: [f32; 16]) -> OwnedSettingInput {
        OwnedSettingInput {
            is_reference_pivot: false,
            is_sweep: false,
            enabled: true,
            stem_weight: 1.0,
            switch_opts: sw,
            u_norm: u,
            theta: vec![0.0; 2],
            z_head: [0.0; AFARS_Z_HEAD_DIM],
            z_prec: [1.0; AFARS_Z_HEAD_DIM],
            diag_prec: vec![1.0; 2],
            pullback_b_rows: Vec::new(),
        }
    }

    #[test]
    fn test_helmert_orthonormality_and_control_knot_grid_branches() {
        assert!(build_orthonormal_helmert(1).is_empty());
        let h4 = build_orthonormal_helmert(4);
        assert_eq!(h4.len(), 4);
        for c in 0..3 {
            let sum: f64 = h4.iter().map(|r| r[c]).sum();
            assert!(sum.abs() < 1.0e-12, "sum-to-zero violated: {sum}");
            for c2 in 0..3 {
                let dot: f64 = h4.iter().map(|r| r[c] * r[c2]).sum();
                let expected = if c == c2 { 1.0 } else { 0.0 };
                assert!((dot - expected).abs() < 1.0e-12);
            }
        }
        assert_eq!(hat_weights(&[0.0], 0.5), (0, 0, 0.0));
        let (lo, hi, alpha) = hat_weights(&[-1.0, 0.0, 1.0], 0.25);
        assert_eq!((lo, hi), (1, 2));
        assert!((alpha - 0.25).abs() < 1.0e-9);

        // Build >5 distinct values for left-only (+1), right-only (-1), interior (0), and constant.
        let mut owned = Vec::new();
        for &v in &[-1.0_f32, -0.7, -0.4, -0.1, 0.2, 0.6, 1.0] {
            let mut u = [0.0_f32; 16];
            u[2] = v;
            u[3] = v;
            u[4] = v;
            owned.push(mk_setting([0; 16], u));
        }
        let refs: Vec<&OwnedSettingInput> = owned.iter().collect();
        assert!(build_control_knots(&refs, 5, 0.0).is_empty());
        let k_left = build_control_knots(&refs, 2, 1.0);
        assert_eq!(k_left.len(), AFARS_MAX_KNOTS);
        assert!(
            (k_left[0] - (-1.0)).abs() < 1.0e-6 && (*k_left.last().unwrap() - 1.0).abs() < 1.0e-6
        );
        let k_right = build_control_knots(&refs, 3, -1.0);
        assert_eq!(k_right.len(), AFARS_MAX_KNOTS);
        assert!(
            (k_right[0] - (-1.0)).abs() < 1.0e-6 && (*k_right.last().unwrap() - 1.0).abs() < 1.0e-6
        );
        let k_mid = build_control_knots(&refs, 4, 0.0);
        assert_eq!(k_mid.len(), AFARS_MAX_KNOTS);
        assert!(k_mid.iter().any(|&x| x.abs() < 1.0e-6));
    }

    #[test]
    fn test_helmert_design_switch_pairs_and_star_ray_classifier() {
        let meta = mk_meta_two_switches_three_cont();
        let def_u = meta.default_u_norm;
        let mut settings = Vec::new();
        // Default pose + 2 single-switch stems + 1 two-switch stem + 1D rays on c2, c3, c4.
        settings.push(mk_setting([0; 16], def_u));
        let mut sw_a = [0_u8; 16];
        sw_a[0] = 1;
        settings.push(mk_setting(sw_a, def_u));
        let mut sw_b = [0_u8; 16];
        sw_b[1] = 1;
        settings.push(mk_setting(sw_b, def_u));
        let mut sw_ab = [0_u8; 16];
        sw_ab[0] = 1;
        sw_ab[1] = 1;
        settings.push(mk_setting(sw_ab, def_u));
        for &(c, vals) in &[
            (2_usize, [-1.0_f32, -0.5, 0.0, 0.5, 0.8]),
            (3_usize, [-0.5, 0.0, 0.25, 0.5, 1.0]),
            (4_usize, [-1.0, -0.5, 0.5, 1.0, 0.2]),
        ] {
            for v in vals {
                let mut u = def_u;
                u[c] = v;
                settings.push(mk_setting([0; 16], u));
            }
        }
        let refs: Vec<&OwnedSettingInput> = settings.iter().collect();
        let design = build_helmert_design(&refs, &meta);
        assert_eq!(design.sw_blocks.len(), 2);
        assert_eq!(design.sw_pairs.len(), 1);
        assert_eq!(design.cont_blocks.len(), 3);
        let pair_col = design.sw_pairs[0].col_idx;
        assert_eq!(design.rows[0][pair_col], 0.0);
        assert_eq!(design.rows[3][pair_col], 1.0);
        assert!(is_complete_star_ray_design(&[], &meta));
        assert!(is_complete_star_ray_design(&refs, &meta));

        // Removing the default pose or pure single-axis rays flips classifier to false.
        assert!(!is_complete_star_ray_design(&refs[1..], &meta));
        let mut non_star = vec![mk_setting([0; 16], def_u)];
        let mut u_both = def_u;
        u_both[2] = -0.5;
        u_both[3] = 0.5;
        non_star.push(mk_setting([0; 16], u_both));
        let non_star_refs: Vec<&OwnedSettingInput> = non_star.iter().collect();
        assert!(!is_complete_star_ray_design(&non_star_refs, &meta));
    }
}
