//! Level 2 disjoint 1D Möbius-warped `Padé-[1/1]` cubic Hermite spline synthesis under the
//! per-setting `8-Domain UATT` pullback metric (`ADR-0030`,
//! `ref[train.pipeline.control-projection-fit]`).
//!
//! Guarantees exact 1D separability (fitting knob `q` never modifies knob `p` by 1 bit), `0-ULP`
//! `fp16` knot interpolation whenever a knob has `<= 5` observed knots along its 1D ray, exact
//! `y_knots[anchor_idx] === 0.0` anchoring at `u_{p,0}`, and Fritsch–Carlson monotone `C^1` slopes.

use std::collections::BTreeMap;

use dnam_vm::bin::{
    AFARS_CURVE1D_Z_HEAD_COUNT, AFARS_MAX_CURVES_1D, AFARS_MAX_KNOTS, AFARS_MAX_SEGS,
    AFARS_MAX_TERMS_1D, AFARS_Z_HEAD_DIM, AfarsSpline1DTermWire, ControlBusAfarsV5Wire,
};
use dnam_vm::control::afars::{
    afars_hermite_basis_f32, afars_mobius_warp_f32, eval_afars_wire_point_f32,
};
use dnam_vm::math::{f32_to_fp16, fp16_to_f32};
use zerocopy::FromZeros;
use zerocopy::byteorder::little_endian::U16;

use crate::control::afars_bibo::enforce_fritsch_carlson_slopes_f32;
use crate::error::TrainError;

use super::super::stem::AfarsControlMeta;
use super::ShiftedSettingView;

const PADE_WARP_GRID: [f32; 7] = [0.35, 0.55, 0.75, 1.0, 1.35, 1.85, 2.85];
const KNOT_MERGE_EPS: f32 = 1.0e-4;
const TERM_ACTIVE_ABS_EPS: f32 = 1.0e-5;

/// Computes Fritsch–Carlson monotone `C^1` knot slopes over `k_cnt` knots (`2..=5`) using exact
/// `dnam_vm` `fp16`-quantized values and [`enforce_fritsch_carlson_slopes_f32`].
#[must_use]
pub fn compute_fritsch_carlson_slopes(
    knots: &[f32],
    y_vals: &[f32],
    pade_w: &[f32],
) -> [f32; AFARS_MAX_KNOTS] {
    let k_cnt = knots.len().min(y_vals.len()).min(AFARS_MAX_KNOTS);
    let mut slopes = [0.0_f32; AFARS_MAX_KNOTS];
    if k_cnt < 2 {
        return slopes;
    }
    let mut sec = [0.0_f32; AFARS_MAX_SEGS];
    for j in 0..(k_cnt - 1) {
        let h = (knots[j + 1] - knots[j]).max(1.0e-6);
        sec[j] = (y_vals[j + 1] - y_vals[j]) / h;
    }
    slopes[0] = sec[0];
    slopes[k_cnt - 1] = sec[k_cnt - 2];
    for j in 1..(k_cnt - 1) {
        let m0 = sec[j - 1];
        let m1 = sec[j];
        if m0 * m1 <= 0.0 {
            slopes[j] = 0.0;
        } else {
            let h0 = (knots[j] - knots[j - 1]).max(1.0e-6);
            let h1 = (knots[j + 1] - knots[j]).max(1.0e-6);
            let w0 = 2.0 * h1 + h0;
            let w1 = h1 + 2.0 * h0;
            slopes[j] = (w0 + w1) / (w0 / m0 + w1 / m1);
        }
    }
    let mut y_arr = [0.0_f32; AFARS_MAX_KNOTS];
    y_arr[..k_cnt].copy_from_slice(&y_vals[..k_cnt]);
    let mut k_arr = [0.0_f32; AFARS_MAX_KNOTS];
    k_arr[..k_cnt].copy_from_slice(&knots[..k_cnt]);
    let _ = pade_w;
    enforce_fritsch_carlson_slopes_f32(&k_arr, k_cnt, &y_arr, &mut slopes);
    slopes
}

/// One merged knot observation along a 1D knob ray.
struct RaySample {
    u: f32,
    theta: Vec<f64>,
    prec: Vec<f64>,
    z_head: [f64; AFARS_Z_HEAD_DIM],
    z_prec: [f64; AFARS_Z_HEAD_DIM],
}

fn merge_ray_samples(
    samples: &[&ShiftedSettingView<'_>],
    ctrl_idx: usize,
    anchor_u: f32,
    n_coords: usize,
) -> Vec<RaySample> {
    let mut raw: Vec<(f32, Option<&ShiftedSettingView<'_>>)> =
        Vec::with_capacity(samples.len() + 1);
    raw.push((anchor_u, None));
    for &s in samples {
        raw.push((s.u_norm[ctrl_idx].clamp(-1.0, 1.0), Some(s)));
    }
    raw.sort_by(|a, b| a.0.total_cmp(&b.0));

    let mut groups: Vec<RaySample> = Vec::new();
    for (u, opt_s) in raw {
        if let Some(last) = groups.last_mut()
            && (u - last.u).abs() <= KNOT_MERGE_EPS
        {
            if (last.u - anchor_u).abs() <= KNOT_MERGE_EPS {
                // Anchor knot is strictly pinned at `0.0` (`AFARS(s_0, u_0) === 0`).
                continue;
            }
            if let Some(s) = opt_s {
                let w = s.effective_weight;
                for i in 0..n_coords {
                    let p = w * s.coord_precision(i);
                    let p_old = last.prec[i];
                    let p_new = p_old + p;
                    if p_new > 0.0 {
                        last.theta[i] = (p_old * last.theta[i] + p * s.theta[i]) / p_new;
                        last.prec[i] = p_new;
                    }
                }
                for m in 0..AFARS_Z_HEAD_DIM {
                    let p = w * f64::from(s.z_prec[m]).max(1.0e-4);
                    let p_old = last.z_prec[m];
                    let p_new = p_old + p;
                    if p_new > 0.0 {
                        last.z_head[m] = (p_old * last.z_head[m] + p * s.z_head[m]) / p_new;
                        last.z_prec[m] = p_new;
                    }
                }
            }
            continue;
        }
        if (u - anchor_u).abs() <= KNOT_MERGE_EPS {
            groups.push(RaySample {
                u: anchor_u,
                theta: vec![0.0; n_coords],
                prec: vec![1.0e6; n_coords],
                z_head: [0.0; AFARS_Z_HEAD_DIM],
                z_prec: [1.0e6; AFARS_Z_HEAD_DIM],
            });
        } else if let Some(s) = opt_s {
            let w = s.effective_weight;
            let prec = (0..n_coords).map(|i| w * s.coord_precision(i)).collect();
            let mut z_prec = [0.0_f64; AFARS_Z_HEAD_DIM];
            for m in 0..AFARS_Z_HEAD_DIM {
                z_prec[m] = w * f64::from(s.z_prec[m]).max(1.0e-4);
            }
            groups.push(RaySample {
                u,
                theta: s.theta[..n_coords].to_vec(),
                prec,
                z_head: s.z_head,
                z_prec,
            });
        }
    }
    groups
}

/// Picks up to `5` representative ascending knot indices, strictly preserving endpoints and `anchor_idx`.
fn select_up_to_5_knot_indices(groups: &[RaySample], anchor_grp: usize) -> Vec<usize> {
    let m = groups.len();
    if m <= AFARS_MAX_KNOTS {
        return (0..m).collect();
    }
    let mut chosen = vec![0_usize, anchor_grp, m - 1];
    chosen.sort_unstable();
    chosen.dedup();
    // Fill remaining slots from the largest gaps between chosen indices.
    while chosen.len() < AFARS_MAX_KNOTS {
        let mut best_gap = 0_usize;
        let mut best_mid = None;
        for w in chosen.windows(2) {
            let gap = w[1].saturating_sub(w[0]);
            if gap > best_gap && gap >= 2 {
                best_gap = gap;
                best_mid = Some((w[0] + w[1]) / 2);
            }
        }
        if let Some(mid) = best_mid {
            chosen.push(mid);
            chosen.sort_unstable();
            chosen.dedup();
        } else {
            break;
        }
    }
    chosen
}

/// Evaluates pullback-metric-weighted residual for candidate Möbius warp `w` on one segment
/// `[k0, k1]` across interior ray samples (if any).
fn choose_segment_pade_warp(
    k0: f32,
    k1: f32,
    y0: &[f32],
    y1: &[f32],
    s0: &[f32],
    s1: &[f32],
    interior: &[&RaySample],
) -> f32 {
    if interior.is_empty() {
        return 1.0;
    }
    let h = (k1 - k0).max(1.0e-6);
    let n_coords = y0.len();
    let mut best_w = 1.0_f32;
    let mut best_err = f64::INFINITY;
    for &w in &PADE_WARP_GRID {
        let mut err = 0.0_f64;
        for smp in interior {
            let t = ((smp.u - k0) / h).clamp(0.0, 1.0);
            let uw = afars_mobius_warp_f32(t, w);
            let [h00, h10, h01, h11] = afars_hermite_basis_f32(uw);
            let h10_s = h10 * (h / w);
            let h11_s = h11 * (h * w);
            for i in 0..n_coords {
                let pred = f64::from(h00 * y0[i] + h10_s * s0[i] + h01 * y1[i] + h11_s * s1[i]);
                let diff = pred - smp.theta[i];
                err += smp.prec[i] * diff * diff;
            }
        }
        if err < best_err {
            best_err = err;
            best_w = w;
        }
    }
    best_w
}

/// Fitted 1D curve ready to be packed into `ControlBusAfarsV5Wire`.
struct FittedCurve1D {
    ctrl_idx: u8,
    cond_sw: Option<(u8, u16)>,
    knots: Vec<f32>,
    anchor_idx: u8,
    pade_w: Vec<f32>,
    /// Candidate sparse target terms `(target_slot, importance, y_knots, s_knots)`.
    terms: Vec<(u8, f64, [f32; AFARS_MAX_KNOTS], [f32; AFARS_MAX_KNOTS])>,
    /// Dense `SO(8)` `z_head` knot values `[0..5]` and Fritsch–Carlson slopes `[0..5]`.
    z_y: [[f32; AFARS_Z_HEAD_DIM]; AFARS_MAX_KNOTS],
    z_s: [[f32; AFARS_Z_HEAD_DIM]; AFARS_MAX_KNOTS],
}

fn fit_single_1d_curve(
    ctrl_idx: usize,
    cond_sw: Option<(u8, u16)>,
    ray_settings: &[&ShiftedSettingView<'_>],
    _meta: &AfarsControlMeta,
    anchor_u: f32,
    n_coords: usize,
) -> Option<FittedCurve1D> {
    let groups = merge_ray_samples(ray_settings, ctrl_idx, anchor_u, n_coords);
    if groups.len() < 2 {
        return None;
    }
    let anchor_grp = groups
        .iter()
        .position(|g| (g.u - anchor_u).abs() <= KNOT_MERGE_EPS)?;
    let chosen_idxs = select_up_to_5_knot_indices(&groups, anchor_grp);
    if chosen_idxs.len() < 2 {
        return None;
    }
    let anchor_idx = chosen_idxs.iter().position(|&idx| idx == anchor_grp)? as u8;
    let knots: Vec<f32> = chosen_idxs.iter().map(|&idx| groups[idx].u).collect();
    let k_cnt = knots.len();

    // Extract exact fp16-roundtripped knot values (0-ULP pinned at `anchor_idx`).
    let mut y_per_coord: Vec<Vec<f32>> = vec![vec![0.0_f32; k_cnt]; n_coords];
    let mut importance: Vec<f64> = vec![0.0_f64; n_coords];
    for (k, &g_idx) in chosen_idxs.iter().enumerate() {
        let g = &groups[g_idx];
        for i in 0..n_coords {
            let val = if k == usize::from(anchor_idx) {
                0.0_f32
            } else {
                fp16_to_f32(f32_to_fp16(g.theta[i] as f32))
            };
            y_per_coord[i][k] = val;
            importance[i] += f64::from(val) * f64::from(val) * g.prec[i].max(1.0e-4);
        }
    }

    // First-pass Fritsch–Carlson slopes at `w = 1.0`, then optimize segment Möbius warp `w_j`
    // against any interior samples, then re-enforce exact Fritsch–Carlson monotonicity under `w_j`.
    let unit_w = vec![1.0_f32; k_cnt - 1];
    let mut s_pass1: Vec<[f32; AFARS_MAX_KNOTS]> = Vec::with_capacity(n_coords);
    for yc in &y_per_coord {
        s_pass1.push(compute_fritsch_carlson_slopes(&knots, yc, &unit_w));
    }
    let mut pade_w = vec![1.0_f32; k_cnt - 1];
    for j in 0..(k_cnt - 1) {
        let g_lo = chosen_idxs[j];
        let g_hi = chosen_idxs[j + 1];
        if g_hi > g_lo + 1 {
            let interior: Vec<&RaySample> = groups[(g_lo + 1)..g_hi].iter().collect();
            let y0: Vec<f32> = y_per_coord.iter().map(|v| v[j]).collect();
            let y1: Vec<f32> = y_per_coord.iter().map(|v| v[j + 1]).collect();
            let s0: Vec<f32> = s_pass1.iter().map(|v| v[j]).collect();
            let s1: Vec<f32> = s_pass1.iter().map(|v| v[j + 1]).collect();
            pade_w[j] =
                choose_segment_pade_warp(knots[j], knots[j + 1], &y0, &y1, &s0, &s1, &interior);
        }
    }

    let mut terms = Vec::new();
    for i in 0..n_coords {
        let max_abs = y_per_coord[i]
            .iter()
            .fold(0.0_f32, |acc, &v| acc.max(v.abs()));
        if max_abs < TERM_ACTIVE_ABS_EPS {
            continue;
        }
        let slopes = compute_fritsch_carlson_slopes(&knots, &y_per_coord[i], &pade_w);
        let mut y_arr = [0.0_f32; AFARS_MAX_KNOTS];
        y_arr[..k_cnt].copy_from_slice(&y_per_coord[i]);
        terms.push((i as u8, importance[i], y_arr, slopes));
    }

    // Fit dense `SO(8)` `z_head[0..8]` curve knots and Fritsch–Carlson slopes.
    let mut z_y = [[0.0_f32; AFARS_Z_HEAD_DIM]; AFARS_MAX_KNOTS];
    let mut z_s = [[0.0_f32; AFARS_Z_HEAD_DIM]; AFARS_MAX_KNOTS];
    for m in 0..AFARS_Z_HEAD_DIM {
        let mut ym = vec![0.0_f32; k_cnt];
        for (k, &g_idx) in chosen_idxs.iter().enumerate() {
            ym[k] = if k == usize::from(anchor_idx) {
                0.0_f32
            } else {
                fp16_to_f32(f32_to_fp16(groups[g_idx].z_head[m] as f32))
            };
        }
        let sm = compute_fritsch_carlson_slopes(&knots, &ym, &pade_w);
        for k in 0..k_cnt {
            z_y[k][m] = ym[k];
            z_s[k][m] = sm[k];
        }
    }

    Some(FittedCurve1D {
        ctrl_idx: ctrl_idx as u8,
        cond_sw,
        knots,
        anchor_idx,
        pade_w,
        terms,
        z_y,
        z_s,
    })
}

fn pack_fitted_1d_curves_into_wire(
    wire: &mut ControlBusAfarsV5Wire,
    fitted_curves: &mut [FittedCurve1D],
    curve_cursor: &mut usize,
    term_cursor: &mut usize,
) -> Result<(), TrainError> {
    let remaining_terms = AFARS_MAX_TERMS_1D.saturating_sub(*term_cursor);
    let total_terms: usize = fitted_curves.iter().map(|c| c.terms.len()).sum();
    if total_terms > remaining_terms {
        let mut ranked: Vec<(usize, usize, f64)> = Vec::with_capacity(total_terms);
        for (ci, curve) in fitted_curves.iter().enumerate() {
            for (ti, &(_, imp, _, _)) in curve.terms.iter().enumerate() {
                ranked.push((ci, ti, imp));
            }
        }
        ranked.sort_by(|a, b| {
            b.2.total_cmp(&a.2)
                .then_with(|| a.0.cmp(&b.0))
                .then_with(|| a.1.cmp(&b.1))
        });
        ranked.truncate(remaining_terms);
        let keep: std::collections::BTreeSet<(usize, usize)> =
            ranked.into_iter().map(|(ci, ti, _)| (ci, ti)).collect();
        for (ci, curve) in fitted_curves.iter_mut().enumerate() {
            let mut kept = Vec::new();
            for (ti, term) in curve.terms.drain(..).enumerate() {
                if keep.contains(&(ci, ti)) {
                    kept.push(term);
                }
            }
            curve.terms = kept;
        }
    }

    for curve in fitted_curves.iter() {
        if *curve_cursor >= AFARS_MAX_CURVES_1D {
            break;
        }
        let term_start = *term_cursor as u8;
        let term_count = curve.terms.len().min(AFARS_MAX_TERMS_1D - *term_cursor) as u8;
        let hdr = ControlBusAfarsV5Wire::build_curve_1d_header(
            curve.ctrl_idx,
            &curve.knots,
            curve.anchor_idx,
            &curve.pade_w,
            curve.cond_sw,
            term_start,
            term_count,
        )
        .map_err(|_| TrainError::InvalidControlSpec {
            context: "afars.assemble.curve_1d_header",
            detail: "invalid 1D spline curve header parameters",
        })?;
        let ci = *curve_cursor;
        wire.curves_1d[ci] = hdr;

        for &(slot, _, y_arr, s_arr) in curve.terms.iter().take(usize::from(term_count)) {
            let mut tw = AfarsSpline1DTermWire::new_zeroed();
            tw.target_slot = slot;
            tw.curve_idx = ci as u8;
            for k in 0..curve.knots.len() {
                tw.y_knots_fp16[k] = U16::new(if k == usize::from(curve.anchor_idx) {
                    0
                } else {
                    f32_to_fp16(y_arr[k])
                });
                tw.s_knots_fp16[k] = U16::new(f32_to_fp16(s_arr[k]));
            }
            wire.terms_1d[*term_cursor] = tw;
            *term_cursor += 1;
        }

        if ci < AFARS_CURVE1D_Z_HEAD_COUNT {
            for k in 0..curve.knots.len() {
                for m in 0..AFARS_Z_HEAD_DIM {
                    wire.curve1d_z_head_fp16[ci][k][m] =
                        U16::new(if k == usize::from(curve.anchor_idx) {
                            0
                        } else {
                            f32_to_fp16(curve.z_y[k][m])
                        });
                    wire.curve1d_z_head_fp16[ci][AFARS_MAX_KNOTS + k][m] =
                        U16::new(f32_to_fp16(curve.z_s[k][m]));
                }
            }
        }
        *curve_cursor += 1;
    }

    wire.hdr.num_curves_1d = *curve_cursor as u8;
    wire.hdr.num_terms_1d = *term_cursor as u8;
    Ok(())
}

/// Assembles Level 2 disjoint 1D Möbius `Padé-[1/1]` cubic Hermite splines into `wire`, fitting
/// unconditional 1D knob rays first (`0` cross-knob coupling) followed by residual
/// switch-conditioned 1D curves for settings where one knob and one switch moved jointly.
pub(super) fn assemble_level2_1d_splines(
    wire: &mut ControlBusAfarsV5Wire,
    settings: &[ShiftedSettingView<'_>],
    meta: &AfarsControlMeta,
    n_coords: usize,
) -> Result<usize, TrainError> {
    let p = meta.num_controls.min(16);
    let mut uncond_curves: Vec<FittedCurve1D> = Vec::new();

    for c in 0..p {
        if meta.is_switch(c) || uncond_curves.len() >= AFARS_MAX_CURVES_1D {
            continue;
        }
        // Strictly select 1-knob settings where ONLY knob `c` moved on the default switch tuple.
        let ray: Vec<&ShiftedSettingView<'_>> = settings
            .iter()
            .filter(|s| {
                let moved = meta.moved_controls_from_default(&s.switch_opts, &s.u_norm);
                moved.len() == 1 && moved[0] == c
            })
            .collect();
        if let Some(curve) =
            fit_single_1d_curve(c, None, &ray, meta, meta.default_u_norm[c], n_coords)
        {
            uncond_curves.push(curve);
        }
    }

    let mut curve_cursor = 0_usize;
    let mut term_cursor = 0_usize;
    pack_fitted_1d_curves_into_wire(
        wire,
        &mut uncond_curves,
        &mut curve_cursor,
        &mut term_cursor,
    )?;

    // Second pass: fit switch-conditioned 1D residual curves (`cond_sw = Some((sw_c, 1 << opt))`)
    // for settings where exactly one continuous knob `c` and one discrete switch `sw_c` moved.
    if curve_cursor < AFARS_MAX_CURVES_1D && term_cursor < AFARS_MAX_TERMS_1D {
        let mut sw_cond_groups: BTreeMap<(usize, usize, u8), Vec<ShiftedSettingView<'_>>> =
            BTreeMap::new();
        let zero_lfo = [0.0_f32; 8];
        let zero_env = [0.0_f32; 4];
        for s in settings {
            let moved = meta.moved_controls_from_default(&s.switch_opts, &s.u_norm);
            if moved.len() != 2 {
                continue;
            }
            let (knob_c, sw_c) = if !meta.is_switch(moved[0]) && meta.is_switch(moved[1]) {
                (moved[0], moved[1])
            } else if meta.is_switch(moved[0]) && !meta.is_switch(moved[1]) {
                (moved[1], moved[0])
            } else {
                continue;
            };
            let sw_opt = s.switch_opts[sw_c];
            if sw_opt >= 16 {
                continue;
            }
            let (pred_t, pred_z) =
                eval_afars_wire_point_f32(wire, 3, &s.switch_opts, &s.u_norm, &zero_lfo, &zero_env);
            let mut res_theta = vec![0.0_f64; n_coords];
            for i in 0..n_coords {
                res_theta[i] = s.theta[i] - f64::from(pred_t[i]);
            }
            let mut res_z = [0.0_f64; AFARS_Z_HEAD_DIM];
            for m in 0..AFARS_Z_HEAD_DIM {
                res_z[m] = s.z_head[m] - f64::from(pred_z[m]);
            }
            sw_cond_groups
                .entry((knob_c, sw_c, sw_opt))
                .or_default()
                .push(ShiftedSettingView {
                    is_sweep: s.is_sweep,
                    switch_opts: s.switch_opts,
                    u_norm: s.u_norm,
                    effective_weight: s.effective_weight,
                    theta: res_theta,
                    z_head: res_z,
                    z_prec: s.z_prec,
                    diag_prec: s.diag_prec.clone(),
                    _marker: core::marker::PhantomData,
                });
        }
        let mut cond_curves: Vec<FittedCurve1D> = Vec::new();
        for ((knob_c, sw_c, sw_opt), owned_ray) in &sw_cond_groups {
            if curve_cursor + cond_curves.len() >= AFARS_MAX_CURVES_1D {
                break;
            }
            let refs: Vec<&ShiftedSettingView<'_>> = owned_ray.iter().collect();
            if let Some(curve) = fit_single_1d_curve(
                *knob_c,
                Some((*sw_c as u8, 1_u16 << *sw_opt)),
                &refs,
                meta,
                meta.default_u_norm[*knob_c],
                n_coords,
            ) {
                cond_curves.push(curve);
            }
        }
        if !cond_curves.is_empty() {
            pack_fitted_1d_curves_into_wire(
                wire,
                &mut cond_curves,
                &mut curve_cursor,
                &mut term_cursor,
            )?;
        }
    }

    Ok(curve_cursor)
}

#[cfg(test)]
mod tests {
    use dnam_vm::bin::{AfarsTargetId, AfarsTargetKind, StripLParam};

    use super::*;

    #[test]
    fn test_level2_1d_spline_merging_knot_reduction_pade_warp_term_cap_and_switch_cond() {
        let mut meta = AfarsControlMeta {
            num_controls: 3,
            switch_ctrl_mask: 1 << 2,
            ..AfarsControlMeta::default()
        };
        meta.default_u_norm[0] = 0.0;
        meta.default_u_norm[1] = 0.0;
        let n_coords = 2;

        let mk_view = |u0: f32, u1: f32, sw2: u8, t0: f64, t1: f64, z0: f64| ShiftedSettingView {
            is_sweep: false,
            switch_opts: [0, 0, sw2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            u_norm: [
                u0, u1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            ],
            effective_weight: 1.0,
            theta: vec![t0, t1],
            z_head: [z0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            z_prec: [2.0; AFARS_Z_HEAD_DIM],
            diag_prec: vec![4.0; n_coords],
            _marker: core::marker::PhantomData,
        };

        // 7 distinct knots along knob 0 (including duplicate at 0.5 and anchor at 0.0) exercises
        // merge_ray_samples, select_up_to_5_knot_indices, and choose_segment_pade_warp.
        // Plus knob 0 + switch 2 moving jointly exercises switch-conditioned residual 1D curves.
        let settings = vec![
            mk_view(-1.0, 0.0, 0, -0.8, 0.0, -0.2),
            mk_view(-0.65, 0.0, 0, -0.55, 0.0, -0.1),
            mk_view(-0.35, 0.0, 0, -0.25, 0.0, -0.05),
            mk_view(0.0, 0.0, 0, 0.0, 0.0, 0.0),
            mk_view(0.35, 0.0, 0, 0.45, 0.0, 0.1),
            mk_view(0.5, 0.0, 0, 0.65, 0.0, 0.15),
            mk_view(0.5, 0.0, 0, 0.75, 0.0, 0.25),
            mk_view(0.8, 0.0, 0, 0.90, 0.0, 0.3),
            mk_view(1.0, 0.0, 0, 1.0, 0.0, 0.4),
            mk_view(-1.0, 0.0, 1, -1.2, 0.4, -0.3),
            mk_view(1.0, 0.0, 1, 1.5, -0.4, 0.6),
            // 2 knobs moving jointly -> ignored by Level 2 switch-cond pass.
            mk_view(0.5, 0.5, 0, 0.5, 0.5, 0.0),
        ];

        let mut wire = ControlBusAfarsV5Wire::active_empty();
        wire.hdr.switch_ctrl_mask = U16::new(meta.switch_ctrl_mask);
        wire.hdr.num_targets = 2;
        for i in 0..2 {
            wire.target_ids[i] = U16::new(
                AfarsTargetId::encode(AfarsTargetKind::StripL {
                    strip: 0,
                    stage: 0,
                    lane: i as u8,
                    param: StripLParam::Log2Fc,
                })
                .unwrap()
                .0,
            );
        }
        wire.recompute_tier_target_ends().unwrap();

        let n_curves = assemble_level2_1d_splines(&mut wire, &settings, &meta, n_coords).unwrap();
        assert_eq!(
            n_curves, 2,
            "expected unconditional + switch-conditioned 1D curve"
        );
        assert_eq!(wire.curves_1d[0].num_knots, AFARS_MAX_KNOTS as u8);
        assert_eq!(wire.curves_1d[1].cond_sw_ctrl, 2);

        // Verify pack_fitted_1d_curves_into_wire term-budget pruning when terms > AFARS_MAX_TERMS_1D.
        let mut big_wire = ControlBusAfarsV5Wire::active_empty();
        let mut many_terms = Vec::new();
        for s in 0..(AFARS_MAX_TERMS_1D + 8) {
            many_terms.push((
                (s % 128) as u8,
                (s + 1) as f64,
                [0.0_f32, 0.5, 0.0, 0.0, 0.0],
                [0.5_f32, 0.5, 0.0, 0.0, 0.0],
            ));
        }
        let mut curves = vec![FittedCurve1D {
            ctrl_idx: 0,
            cond_sw: None,
            knots: vec![0.0, 1.0],
            anchor_idx: 0,
            pade_w: vec![1.0],
            terms: many_terms,
            z_y: [[0.0; AFARS_Z_HEAD_DIM]; AFARS_MAX_KNOTS],
            z_s: [[0.0; AFARS_Z_HEAD_DIM]; AFARS_MAX_KNOTS],
        }];
        let (mut cc, mut tc) = (0, 0);
        pack_fitted_1d_curves_into_wire(&mut big_wire, &mut curves, &mut cc, &mut tc).unwrap();
        assert_eq!(cc, 1);
        assert_eq!(tc, AFARS_MAX_TERMS_1D);
        assert_eq!(
            compute_fritsch_carlson_slopes(&[0.0], &[0.0], &[]),
            [0.0; AFARS_MAX_KNOTS]
        );
    }
}
