//! Deterministic Wave-1 synchronization barrier and sub-millisecond provisional Level-1/2
//! Helmert Functional-ANOVA consensus predictor for Wave-2/3 `Subspace-LM` solves (`ADR-0030`,
//! `REQ-4.3`, `ref[train.pipeline.control-projection-fit]`).
//!
//! Reduces all Wave-1 records (Reference Pivot, 1-control stationary stops, 1-switch anchors,
//! and 1D V-fold sweeps) in canonical ascending `(stem_index, window_idx)` order, solves
//! orthonormal Helmert sum-to-zero normal equations in host `f64` (`uplo='U'` Cholesky, `< 1 ms`),
//! and supplies `(theta_ANOVA, z_ANOVA)` warm-starts together with a nullspace consensus prior
//! projected strictly onto `(I - U_r U_r^T)` inside `Subspace-LM` (`0` suppression of observable
//! 2D/3D nonlinear interactions; `0-ULP` `1`-vs-`N` worker determinism).

use dnam_vm::bin::{AFARS_MAX_KNOTS, AFARS_Z_HEAD_DIM};

use crate::linalg::cholesky::solve_uplo_u_cholesky;
use crate::wide_gram::{uplo_u_index, uplo_u_packed_len};

use super::super::router::AfarsRoutingPlan;
use super::super::stem::AfarsControlMeta;
use super::PerSettingSolveResult;

/// Default proximal weight `lambda_nullspace` pulling `(I - U_r U_r^T) theta` toward provisional
/// Wave-1 Level-1/2 Helmert-ANOVA `theta_ANOVA` (`weight = lambda / (1 + lambda) = 0.75`).
pub const DEFAULT_ANOVA_NULLSPACE_LAMBDA: f64 = 3.0;

const KNOT_MERGE_EPS: f32 = 1.0e-3;
const MIN_SPAN_F32: f32 = 1.0e-3;
const SECOND_DIFF_MU_SPARSE: f64 = 1.0e-2;
const SECOND_DIFF_MU_DENSE: f64 = 1.0e-4;
const UNROUTED_PREC_THRESHOLD: f64 = 1.5e-4;

const _: () = assert!(DEFAULT_ANOVA_NULLSPACE_LAMBDA > 0.0);
const _: () = assert!(SECOND_DIFF_MU_DENSE > 0.0 && SECOND_DIFF_MU_SPARSE > SECOND_DIFF_MU_DENSE);

/// One Wave-1 solved setting record tagged with its canonical ascending `(stem_index, window_idx)`
/// reduction key for `0-ULP` multi-thread determinism (`REQ-4.3`).
#[derive(Clone, Copy, Debug)]
pub struct Wave1BarrierRecord<'a> {
    /// Deterministic stem index matching `.dnam-proj` `stems_registry[*].chunk_id`.
    pub stem_index: u16,
    /// Canonical per-stem window ordinal (`0` for stationary stems; `0..W_s` for sweeps).
    pub window_idx: u16,
    /// Converged Wave-1 natural-coordinate optimum and pullback precision record.
    pub result: &'a PerSettingSolveResult,
}

#[derive(Clone, Debug)]
struct AnovaSwitchBlock {
    ctrl_idx: usize,
    opts: Vec<u8>,
    default_pos: usize,
    helmert: Vec<Vec<f64>>,
    col_start: usize,
}

#[derive(Clone, Debug)]
struct AnovaContBlock {
    ctrl_idx: usize,
    knots: Vec<f32>,
    helmert: Vec<Vec<f64>>,
    col_start: usize,
    d2_pen: Vec<Vec<f64>>,
}

/// Sub-millisecond provisional Level-1/2 orthonormal Helmert Functional-ANOVA predictor assembled
/// deterministically at the Wave-1 barrier (`c_0 + sum_s f_s(sw_s) + sum_c f_c(u_c)`).
#[derive(Clone, Debug)]
pub struct ProvisionalHelmertAnova {
    n_coords: usize,
    total_cols: usize,
    covered_ctrl_mask: u16,
    sw_blocks: Vec<AnovaSwitchBlock>,
    cont_blocks: Vec<AnovaContBlock>,
    beta_theta: Vec<Vec<f64>>,
    beta_z: Vec<Vec<f64>>,
}

fn build_orthonormal_helmert(k: usize) -> Vec<Vec<f64>> {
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

fn build_wave1_knots(
    records: &[Wave1BarrierRecord<'_>],
    ctrl_idx: usize,
    anchor_u: f32,
) -> Vec<f32> {
    let mut vals = Vec::with_capacity(records.len() + 1);
    vals.push(anchor_u.clamp(-1.0, 1.0));
    for rec in records {
        let u = rec.result.u_norm[ctrl_idx];
        if u.is_finite() {
            vals.push(u.clamp(-1.0, 1.0));
        }
    }
    vals.sort_by(|a, b| a.total_cmp(b));
    let mut uniq: Vec<f32> = Vec::with_capacity(vals.len());
    for v in vals {
        if uniq
            .last()
            .is_none_or(|&prev| (v - prev).abs() > KNOT_MERGE_EPS)
        {
            uniq.push(v);
        }
    }
    if uniq.len() <= 1 || (*uniq.last().unwrap() - uniq[0]) <= MIN_SPAN_F32 {
        return Vec::new();
    }
    if uniq.len() <= AFARS_MAX_KNOTS {
        if let Some(pos) = uniq
            .iter()
            .position(|&v| (v - anchor_u).abs() <= KNOT_MERGE_EPS)
        {
            uniq[pos] = anchor_u;
        }
        return uniq;
    }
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

fn eval_row(
    sw_opts: &[u8; 16],
    u_norm: &[f32; 16],
    sw_blocks: &[AnovaSwitchBlock],
    cont_blocks: &[AnovaContBlock],
    total_cols: usize,
) -> Vec<f64> {
    let mut phi = vec![0.0_f64; total_cols];
    if total_cols == 0 {
        return phi;
    }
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

fn solve_compact_channel(
    rows: &[Vec<f64>],
    cont_blocks: &[AnovaContBlock],
    total_cols: usize,
    active_mask: &[bool],
    values: &[f64],
    weights: &[f64],
) -> Vec<f64> {
    let mut full = vec![0.0_f64; total_cols];
    if total_cols == 0 || values.is_empty() {
        return full;
    }
    let max_abs = values.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
    if !max_abs.is_finite() || max_abs <= 1.0e-10 {
        return full;
    }
    let act_cols: Vec<usize> = (0..total_cols).filter(|&j| active_mask[j]).collect();
    let m_act = act_cols.len();
    if m_act == 0 {
        return full;
    }
    let mut full_to_act = vec![usize::MAX; total_cols];
    for (pos, &col) in act_cols.iter().enumerate() {
        full_to_act[col] = pos;
    }

    let mut gram = vec![0.0_f64; uplo_u_packed_len(m_act)];
    let mut rhs = vec![0.0_f64; m_act];
    let mut w_sum = 0.0_f64;
    for (row, (&y, &w)) in rows.iter().zip(values.iter().zip(weights)) {
        if !y.is_finite() || !w.is_finite() || w <= 0.0 {
            continue;
        }
        w_sum += w;
        for c_act in 0..m_act {
            let fc = act_cols[c_act];
            let wc = w * row[fc];
            if wc == 0.0 {
                continue;
            }
            rhs[c_act] += wc * y;
            for r_act in 0..=c_act {
                let rv = row[act_cols[r_act]];
                if rv != 0.0 {
                    gram[uplo_u_index(r_act, c_act)] += rv * wc;
                }
            }
        }
    }
    if w_sum <= 1.0e-12 {
        return full;
    }

    let mean_w = (w_sum / (values.len().max(1) as f64)).max(1.0e-6);
    let mut max_diag = 0.0_f64;
    for j in 0..m_act {
        max_diag = max_diag.max(gram[uplo_u_index(j, j)]);
    }

    for cb in cont_blocks {
        let cols = cb.knots.len() - 1;
        if cols == 0 || !active_mask[cb.col_start] {
            continue;
        }
        let mut min_block_diag = f64::INFINITY;
        for j in 0..cols {
            let aj = full_to_act[cb.col_start + j];
            if aj < m_act {
                min_block_diag = min_block_diag.min(gram[uplo_u_index(aj, aj)]);
            }
        }
        let mu = if min_block_diag < 0.1 * mean_w {
            SECOND_DIFF_MU_SPARSE * mean_w
        } else {
            SECOND_DIFF_MU_DENSE * mean_w
        };
        for c in 0..cols {
            let ac = full_to_act[cb.col_start + c];
            if ac >= m_act {
                continue;
            }
            for r in 0..=c {
                let ar = full_to_act[cb.col_start + r];
                if ar <= ac {
                    gram[uplo_u_index(ar, ac)] += mu * cb.d2_pen[r][c];
                }
            }
        }
    }

    let ridge = (max_diag * 1.0e-6).max(1.0e-10);
    for (j, &orig_col) in act_cols.iter().enumerate() {
        gram[uplo_u_index(j, j)] += if orig_col == 0 { 1.0e-12 } else { ridge };
    }

    if let Ok(sol_act) = solve_uplo_u_cholesky(&gram, &rhs, 0.0) {
        for (j, &orig_col) in act_cols.iter().enumerate() {
            if sol_act[j].is_finite() {
                full[orig_col] = sol_act[j];
            }
        }
    }
    full
}

/// Collects all enabled Wave-1 results (Reference Pivot, 1-control stationary stops, 1-switch
/// anchors, and 1D V-fold sweep windows) reduced strictly in canonical ascending
/// `(stem_index, window_idx)` order for `0-ULP` `1`-vs-`N` worker determinism.
#[must_use]
pub fn collect_canonical_wave1_records<'a>(
    solved_by_idx: &'a [Option<PerSettingSolveResult>],
    sweep_settings: &'a [PerSettingSolveResult],
) -> Vec<Wave1BarrierRecord<'a>> {
    let mut records: Vec<Wave1BarrierRecord<'a>> =
        Vec::with_capacity(solved_by_idx.len() + sweep_settings.len());
    for res in solved_by_idx.iter().flatten() {
        if res.enabled && res.stem_weight.is_finite() && res.stem_weight > 0.0 {
            records.push(Wave1BarrierRecord {
                stem_index: res.stem_index,
                window_idx: 0,
                result: res,
            });
        }
    }

    // Group sweep windows per `stem_index` in canonical pose order so `(stem_index, window_idx)`
    // is invariant to input stem ordering or parallel completion order.
    let mut sweep_refs: Vec<&'a PerSettingSolveResult> = sweep_settings
        .iter()
        .filter(|r| r.enabled && r.stem_weight.is_finite() && r.stem_weight > 0.0)
        .collect();
    sweep_refs.sort_by(|a, b| {
        a.stem_index
            .cmp(&b.stem_index)
            .then_with(|| a.switch_opts.cmp(&b.switch_opts))
            .then_with(|| {
                for c in 0..16 {
                    let ord = a.u_norm[c].total_cmp(&b.u_norm[c]);
                    if ord != core::cmp::Ordering::Equal {
                        return ord;
                    }
                }
                core::cmp::Ordering::Equal
            })
    });
    let mut prev_stem: Option<u16> = None;
    let mut cur_win: u16 = 0;
    for res in sweep_refs {
        if prev_stem == Some(res.stem_index) {
            cur_win = cur_win.saturating_add(1);
        } else {
            prev_stem = Some(res.stem_index);
            cur_win = 0;
        }
        records.push(Wave1BarrierRecord {
            stem_index: res.stem_index,
            window_idx: cur_win,
            result: res,
        });
    }

    records.sort_by(|a, b| {
        a.stem_index
            .cmp(&b.stem_index)
            .then_with(|| a.window_idx.cmp(&b.window_idx))
            .then_with(|| a.result.is_sweep.cmp(&b.result.is_sweep))
    });
    records
}

impl ProvisionalHelmertAnova {
    /// Fits the provisional Level-1/2 orthonormal Helmert Functional-ANOVA predictor in `< 1 ms`
    /// over canonical ascending `(stem_index, window_idx)` Wave-1 records.
    #[must_use]
    pub fn fit(
        records: &[Wave1BarrierRecord<'_>],
        meta: &AfarsControlMeta,
        routing: Option<&AfarsRoutingPlan>,
        pivot_sw: &[u8; 16],
        pivot_u: &[f32; 16],
        n_coords: usize,
    ) -> Self {
        let mut sorted: Vec<Wave1BarrierRecord<'_>> = records
            .iter()
            .copied()
            .filter(|r| {
                r.result.enabled && r.result.stem_weight.is_finite() && r.result.stem_weight > 0.0
            })
            .collect();
        sorted.sort_by(|a, b| {
            a.stem_index
                .cmp(&b.stem_index)
                .then_with(|| a.window_idx.cmp(&b.window_idx))
                .then_with(|| a.result.is_sweep.cmp(&b.result.is_sweep))
        });

        if sorted.is_empty() {
            return Self {
                n_coords,
                total_cols: 0,
                covered_ctrl_mask: 0,
                sw_blocks: Vec::new(),
                cont_blocks: Vec::new(),
                beta_theta: Vec::new(),
                beta_z: Vec::new(),
            };
        }

        let p = meta.num_controls.min(16);
        let mut col_cursor = 1_usize;
        let mut covered_ctrl_mask = 0_u16;
        let mut sw_blocks = Vec::new();
        let mut cont_blocks = Vec::new();

        for c in 0..p {
            if meta.is_switch(c) {
                let mut opts = vec![pivot_sw[c]];
                for rec in &sorted {
                    opts.push(rec.result.switch_opts[c]);
                }
                opts.sort_unstable();
                opts.dedup();
                if opts.len() >= 2 {
                    let default_pos = opts.iter().position(|&o| o == pivot_sw[c]).unwrap_or(0);
                    let helmert = build_orthonormal_helmert(opts.len());
                    let cols = opts.len() - 1;
                    sw_blocks.push(AnovaSwitchBlock {
                        ctrl_idx: c,
                        opts,
                        default_pos,
                        helmert,
                        col_start: col_cursor,
                    });
                    col_cursor += cols;
                    covered_ctrl_mask |= 1_u16 << c;
                }
            } else {
                let knots = build_wave1_knots(&sorted, c, pivot_u[c]);
                if knots.len() >= 2 {
                    let helmert = build_orthonormal_helmert(knots.len());
                    let d2_pen = build_d2_penalty(knots.len(), &helmert);
                    let cols = knots.len() - 1;
                    cont_blocks.push(AnovaContBlock {
                        ctrl_idx: c,
                        knots,
                        helmert,
                        col_start: col_cursor,
                        d2_pen,
                    });
                    col_cursor += cols;
                    covered_ctrl_mask |= 1_u16 << c;
                }
            }
        }

        let rows: Vec<Vec<f64>> = sorted
            .iter()
            .map(|r| {
                eval_row(
                    &r.result.switch_opts,
                    &r.result.u_norm,
                    &sw_blocks,
                    &cont_blocks,
                    col_cursor,
                )
            })
            .collect();

        let w_cnt = sorted.len();
        let mut vals_buf = vec![0.0_f64; w_cnt];
        let mut raw_prec = vec![0.0_f64; w_cnt];
        let mut wts_buf = vec![0.0_f64; w_cnt];
        let mut active_mask = vec![true; col_cursor];

        let mut beta_theta = Vec::with_capacity(n_coords);
        for i in 0..n_coords {
            for (idx, rec) in sorted.iter().enumerate() {
                let s = rec.result;
                vals_buf[idx] = s.theta_hat_delta.get(i).copied().unwrap_or(0.0);
                let mut pr = s.hess_diag.get(i).copied().unwrap_or(1.0e-4).max(1.0e-4);
                for brow in &s.pullback_b_rows {
                    if let Some(&b) = brow.get(i) {
                        pr += f64::from(b) * f64::from(b);
                    }
                }
                raw_prec[idx] = pr;
            }
            active_mask.fill(true);
            if let Some(rp) = routing {
                for sb in &sw_blocks {
                    let routed = rp
                        .per_ctrl_slots
                        .get(sb.ctrl_idx)
                        .is_some_and(|sl| sl.contains(&i));
                    if !routed {
                        for j in 0..(sb.opts.len() - 1) {
                            active_mask[sb.col_start + j] = false;
                        }
                    }
                }
                for cb in &cont_blocks {
                    let routed = rp
                        .per_ctrl_slots
                        .get(cb.ctrl_idx)
                        .is_some_and(|sl| sl.contains(&i));
                    if !routed {
                        for j in 0..(cb.knots.len() - 1) {
                            active_mask[cb.col_start + j] = false;
                        }
                    }
                }
            }
            let med = median_routed(&raw_prec);
            let lo_p = (0.25 * med).max(1.0e-3);
            let hi_p = (2.5 * med).max(lo_p);
            for (idx, rec) in sorted.iter().enumerate() {
                let pr = if raw_prec[idx] > UNROUTED_PREC_THRESHOLD {
                    raw_prec[idx].clamp(lo_p, hi_p)
                } else {
                    1.0e-4
                };
                wts_buf[idx] = rec.result.stem_weight * pr;
            }
            beta_theta.push(solve_compact_channel(
                &rows,
                &cont_blocks,
                col_cursor,
                &active_mask,
                &vals_buf,
                &wts_buf,
            ));
        }

        // Mask `PureOutputGain` controls out of `beta_z` so Halton companion offsets on other
        // sweeps never leak directional readout `z_head` variance onto pure linear output trim.
        let mut z_active = vec![true; col_cursor];
        if let Some(rp) = routing {
            for sb in &sw_blocks {
                if rp
                    .per_ctrl_effects
                    .get(sb.ctrl_idx)
                    .is_some_and(|e| e.pure_output_gain)
                {
                    for j in 0..(sb.opts.len() - 1) {
                        z_active[sb.col_start + j] = false;
                    }
                }
            }
            for cb in &cont_blocks {
                if rp
                    .per_ctrl_effects
                    .get(cb.ctrl_idx)
                    .is_some_and(|e| e.pure_output_gain)
                {
                    for j in 0..(cb.knots.len() - 1) {
                        z_active[cb.col_start + j] = false;
                    }
                }
            }
        }
        let mut beta_z = Vec::with_capacity(AFARS_Z_HEAD_DIM);
        for m in 0..AFARS_Z_HEAD_DIM {
            for (idx, rec) in sorted.iter().enumerate() {
                vals_buf[idx] = f64::from(rec.result.z_head_hat_per_strip[0][m]);
                raw_prec[idx] = f64::from(rec.result.z_head_prec[0][m]).max(1.0e-4);
            }
            let med = median_routed(&raw_prec);
            let lo_p = (0.25 * med).max(1.0e-3);
            let hi_p = (2.5 * med).max(lo_p);
            for (idx, rec) in sorted.iter().enumerate() {
                let pr = if raw_prec[idx] > UNROUTED_PREC_THRESHOLD {
                    raw_prec[idx].clamp(lo_p, hi_p)
                } else {
                    1.0e-4
                };
                wts_buf[idx] = rec.result.stem_weight * pr;
            }
            beta_z.push(solve_compact_channel(
                &rows,
                &cont_blocks,
                col_cursor,
                &z_active,
                &vals_buf,
                &wts_buf,
            ));
        }

        Self {
            n_coords,
            total_cols: col_cursor,
            covered_ctrl_mask,
            sw_blocks,
            cont_blocks,
            beta_theta,
            beta_z,
        }
    }

    /// Returns `true` when at least one switch or continuous main effect was estimated in Wave 1.
    #[inline]
    #[must_use]
    pub const fn is_active(&self) -> bool {
        self.total_cols > 1
    }

    /// Bitmask of controls (`0..16`) whose Level-1/2 main effects were estimated at the Wave-1 barrier.
    #[inline]
    #[must_use]
    pub const fn covered_ctrl_mask(&self) -> u16 {
        self.covered_ctrl_mask
    }

    /// Returns `true` when every control index in `ctrls` is covered by the Wave-1 ANOVA model.
    #[inline]
    #[must_use]
    pub fn covers_controls(&self, ctrls: &[usize]) -> bool {
        !ctrls.is_empty()
            && ctrls
                .iter()
                .all(|&c| c < 16 && (self.covered_ctrl_mask & (1_u16 << c)) != 0)
    }

    /// Predicts provisional Level-1/2 Helmert-ANOVA `(theta_ANOVA, z_ANOVA)` at pose `(sw, u)`.
    #[must_use]
    pub fn predict(
        &self,
        sw_opts: &[u8; 16],
        u_norm: &[f32; 16],
    ) -> (Vec<f64>, [f64; AFARS_Z_HEAD_DIM]) {
        if self.total_cols == 0 {
            return (vec![0.0_f64; self.n_coords], [0.0_f64; AFARS_Z_HEAD_DIM]);
        }
        let phi = eval_row(
            sw_opts,
            u_norm,
            &self.sw_blocks,
            &self.cont_blocks,
            self.total_cols,
        );
        let mut theta = vec![0.0_f64; self.n_coords];
        for (dst, beta) in theta.iter_mut().zip(&self.beta_theta) {
            let val: f64 = phi.iter().zip(beta).map(|(&p, &b)| p * b).sum();
            *dst = if val.is_finite() { val } else { 0.0 };
        }
        let mut z = [0.0_f64; AFARS_Z_HEAD_DIM];
        for (dst, beta) in z.iter_mut().zip(&self.beta_z) {
            let val: f64 = phi.iter().zip(beta).map(|(&p, &b)| p * b).sum();
            *dst = if val.is_finite() { val } else { 0.0 };
        }
        (theta, z)
    }
}

/// Convenience entrypoint assembling [`ProvisionalHelmertAnova`] at the Wave-1 barrier.
#[must_use]
pub fn assemble_provisional_wave1_anova(
    records: &[Wave1BarrierRecord<'_>],
    meta: &AfarsControlMeta,
    routing: Option<&AfarsRoutingPlan>,
    pivot_sw: &[u8; 16],
    pivot_u: &[f32; 16],
    n_coords: usize,
) -> ProvisionalHelmertAnova {
    ProvisionalHelmertAnova::fit(records, meta, routing, pivot_sw, pivot_u, n_coords)
}

#[cfg(test)]
mod tests {
    use dnam_kernels::SONA_V5_MAX_STRIPS;
    use dnam_vm::bin::{AfarsTargetId, AfarsTargetKind, StripLParam, StripSParam};

    use super::*;

    fn mk_rec(
        stem_index: u16,
        is_sweep: bool,
        sw: [u8; 16],
        u: [f32; 16],
        theta: Vec<f64>,
        z0: f32,
    ) -> PerSettingSolveResult {
        let mut zh = [[0.0_f32; AFARS_Z_HEAD_DIM]; SONA_V5_MAX_STRIPS];
        let mut zp = [[1.0_f32; AFARS_Z_HEAD_DIM]; SONA_V5_MAX_STRIPS];
        zh[0][0] = z0;
        zp[0] = [5.0; AFARS_Z_HEAD_DIM];
        let tids = vec![
            AfarsTargetId::encode(AfarsTargetKind::StripS {
                strip: 0,
                cell: 0,
                lane: 0,
                param: StripSParam::Log2Drive,
            })
            .unwrap(),
            AfarsTargetId::encode(AfarsTargetKind::StripL {
                strip: 0,
                stage: 4,
                lane: 0,
                param: StripLParam::Log2Fc,
            })
            .unwrap(),
        ];
        PerSettingSolveResult {
            stem_index,
            is_reference_pivot: stem_index == 0,
            is_sweep,
            is_switch_flip: sw != [0; 16],
            enabled: true,
            stem_weight: 1.0,
            switch_opts: sw,
            u_norm: u,
            uatt_loss: 0.01,
            target_ids: tids,
            theta_hat_delta: theta,
            z_head_hat_per_strip: zh,
            z_head_prec: zp,
            hess_diag: vec![4.0, 4.0],
            pullback_b_rows: vec![vec![1.0, 0.5]],
        }
    }

    #[test]
    fn test_provisional_wave1_anova_recovers_additive_corner_and_is_order_invariant_0ulp() {
        let mut meta = AfarsControlMeta {
            num_controls: 3,
            switch_ctrl_mask: 1 << 2,
            ..AfarsControlMeta::default()
        };
        meta.default_switch_opts[2] = 0;

        let u_pt = |u0: f32, u1: f32| {
            let mut u = [0.0_f32; 16];
            u[0] = u0;
            u[1] = u1;
            u
        };
        let mut sw1 = [0_u8; 16];
        sw1[2] = 1;

        // Ground truth: th0 = 0.2 + 0.8*u0 - 0.3*u1 + 0.5*I(sw=1), th1 = -0.1 + 0.4*u0 + 0.6*u1.
        let gt = |sw: u8, u0: f32, u1: f32| -> (Vec<f64>, f32) {
            let s = if sw == 1 { 0.5 } else { 0.0 };
            let t0 = 0.2 + 0.8 * f64::from(u0) - 0.3 * f64::from(u1) + s;
            let t1 = -0.1 + 0.4 * f64::from(u0) + 0.6 * f64::from(u1);
            let z0 = (0.3 * f64::from(u0) + 0.2 * f64::from(u1) + 0.4 * s) as f32;
            (vec![t0, t1], z0)
        };

        let (t, z) = gt(0, 0.0, 0.0);
        let pivot = mk_rec(0, false, [0; 16], u_pt(0.0, 0.0), t, z);
        let (t, z) = gt(1, 0.0, 0.0);
        let sw_anc = mk_rec(1, false, sw1, u_pt(0.0, 0.0), t, z);

        let mut sweeps = Vec::new();
        for &u0 in &[-1.0_f32, -0.5, 0.0, 0.5, 1.0] {
            let (t, z) = gt(0, u0, 0.0);
            sweeps.push(mk_rec(2, true, [0; 16], u_pt(u0, 0.0), t, z));
        }
        for &u1 in &[-1.0_f32, -0.5, 0.0, 0.5, 1.0] {
            let (t, z) = gt(0, 0.0, u1);
            sweeps.push(mk_rec(3, true, [0; 16], u_pt(0.0, u1), t, z));
        }

        let stat_a = vec![Some(pivot.clone()), Some(sw_anc.clone())];
        let stat_b = vec![Some(sw_anc), Some(pivot)];
        let mut sweeps_rev = sweeps.clone();
        sweeps_rev.reverse();

        let recs_a = collect_canonical_wave1_records(&stat_a, &sweeps);
        let recs_b = collect_canonical_wave1_records(&stat_b, &sweeps_rev);
        assert_eq!(recs_a.len(), recs_b.len());

        let anova_a =
            assemble_provisional_wave1_anova(&recs_a, &meta, None, &[0; 16], &[0.0; 16], 2);
        let anova_b =
            assemble_provisional_wave1_anova(&recs_b, &meta, None, &[0; 16], &[0.0; 16], 2);
        assert!(anova_a.is_active());
        assert!(anova_a.covers_controls(&[0, 1, 2]));
        assert_eq!(anova_a.covered_ctrl_mask(), 0b111);

        let (pred_a, zp_a) = anova_a.predict(&sw1, &u_pt(0.75, -0.5));
        let (pred_b, zp_b) = anova_b.predict(&sw1, &u_pt(0.75, -0.5));
        // Exact 0-ULP order invariance across arbitrary input permutations.
        assert_eq!(pred_a[0].to_bits(), pred_b[0].to_bits());
        assert_eq!(pred_a[1].to_bits(), pred_b[1].to_bits());
        assert_eq!(zp_a[0].to_bits(), zp_b[0].to_bits());

        let (gt_th, gt_z) = gt(1, 0.75, -0.5);
        assert!(
            (pred_a[0] - gt_th[0]).abs() < 2.0e-3,
            "pred[0]={} vs gt={}",
            pred_a[0],
            gt_th[0]
        );
        assert!(
            (pred_a[1] - gt_th[1]).abs() < 2.0e-3,
            "pred[1]={} vs gt={}",
            pred_a[1],
            gt_th[1]
        );
        assert!(
            (zp_a[0] - f64::from(gt_z)).abs() < 2.0e-3,
            "zp[0]={} vs gt={gt_z}",
            zp_a[0]
        );

        // Masking `PureOutputGain` controls out of `beta_z` prevents `z_head` variance leakage.
        let pg_fx = crate::solver::afars::router::ControlEffectMask {
            pure_output_gain: true,
            ..Default::default()
        };
        let routing_pg = AfarsRoutingPlan {
            target_ids: recs_a[0].result.target_ids.clone(),
            target_kinds: vec![
                AfarsTargetKind::Slot31 { ch: 0 },
                AfarsTargetKind::Slot31 { ch: 1 },
            ],
            per_ctrl_slots: vec![vec![0, 1], vec![0], vec![1]],
            per_ctrl_effects: vec![Default::default(), pg_fx, pg_fx],
            enable_gdi: false,
            enable_lfo_dyn: false,
            enable_freeze_mix: false,
        };
        let anova_pg = assemble_provisional_wave1_anova(
            &recs_a,
            &meta,
            Some(&routing_pg),
            &[0; 16],
            &[0.0; 16],
            2,
        );
        let (_, zp_base) = anova_pg.predict(&[0; 16], &u_pt(0.0, 0.0));
        let (_, zp_pg) = anova_pg.predict(&sw1, &u_pt(0.0, 1.0));
        assert!((zp_pg[0] - zp_base[0]).abs() < 1.0e-10);

        // Degenerate empty guard.
        let empty = assemble_provisional_wave1_anova(&[], &meta, None, &[0; 16], &[0.0; 16], 2);
        assert!(!empty.is_active());
        assert_eq!(
            empty.predict(&[0; 16], &[0.0; 16]),
            (vec![0.0; 2], [0.0; 8])
        );
    }
}
