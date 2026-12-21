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
use dnam_vm::control::afars::eval_afars_wire_point_f32;
use dnam_vm::math::{f32_to_fp16, fp16_to_f32};
use zerocopy::FromZeros;
use zerocopy::byteorder::little_endian::U16;

use crate::error::TrainError;

use super::super::stem::AfarsControlMeta;
use super::ShiftedSettingView;
use super::de_boor::{
    PADE_WARP_GRID_EXTENDED, enforce_warped_fritsch_carlson_slopes_f32,
    estimate_ray_curvature_density, eval_hermite_segment_warped_f32,
    fit_de_boor_cubic_bspline_to_hermite, select_de_boor_free_knots,
};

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
    enforce_warped_fritsch_carlson_slopes_f32(&k_arr, k_cnt, &y_arr, pade_w, &mut slopes);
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

/// Evaluates pullback-metric-weighted wire residual for candidate Möbius warp `w in [0.125, 8.0]`
/// on one segment `[k0, k1]` across interior ray samples using exact warped Fritsch–Carlson slope
/// limiting so every selected warp strictly improves true wire accuracy.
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
    let k_pair = [k0, k1, 0.0, 0.0, 0.0];
    let n_coords = y0.len();
    let eval_w = |w: f32| -> (f64, f64) {
        let mut s0_lim = vec![0.0_f32; n_coords];
        let mut s1_lim = vec![0.0_f32; n_coords];
        for i in 0..n_coords {
            let y_pair = [y0[i], y1[i], 0.0, 0.0, 0.0];
            let mut s_pair = [s0[i], s1[i], 0.0, 0.0, 0.0];
            enforce_warped_fritsch_carlson_slopes_f32(&k_pair, 2, &y_pair, &[w], &mut s_pair);
            s0_lim[i] = fp16_to_f32(f32_to_fp16(s_pair[0]));
            s1_lim[i] = fp16_to_f32(f32_to_fp16(s_pair[1]));
        }
        let mut err = 0.0_f64;
        let mut sw = 0.0_f64;
        for smp in interior {
            for i in 0..n_coords {
                let pred = f64::from(eval_hermite_segment_warped_f32(
                    [k0, k1],
                    [y0[i], y1[i]],
                    [s0_lim[i], s1_lim[i]],
                    w,
                    smp.u,
                ));
                let diff = pred - smp.theta[i];
                err += smp.prec[i] * diff * diff;
                sw += smp.prec[i];
            }
        }
        (err, sw.max(1.0e-12))
    };
    let (err_unit, sum_w) = eval_w(1.0);
    if err_unit <= 2.5e-5 * sum_w {
        return 1.0;
    }
    let mut best_w = 1.0_f32;
    let mut best_err = err_unit;
    for &w in &PADE_WARP_GRID_EXTENDED {
        if (w - 1.0).abs() < 1.0e-6 {
            continue;
        }
        let (err, _) = eval_w(w);
        if err < best_err {
            best_err = err;
            best_w = w;
        }
    }
    if best_err < 0.90 * err_unit {
        best_w
    } else {
        1.0
    }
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
    let mut y_per_coord: Vec<Vec<f32>> = vec![vec![0.0_f32; AFARS_MAX_KNOTS]; n_coords];
    let mut s_pass1: Vec<[f32; AFARS_MAX_KNOTS]> = vec![[0.0_f32; AFARS_MAX_KNOTS]; n_coords];
    let mut importance: Vec<f64> = vec![0.0_f64; n_coords];
    let mut z_y = [[0.0_f32; AFARS_Z_HEAD_DIM]; AFARS_MAX_KNOTS];
    let mut z_s_init = [[0.0_f32; AFARS_Z_HEAD_DIM]; AFARS_MAX_KNOTS];

    let (knots, anchor_idx, use_de_boor) = if groups.len() <= AFARS_MAX_KNOTS {
        let anc_g = groups
            .iter()
            .position(|g| (g.u - anchor_u).abs() <= KNOT_MERGE_EPS)?;
        let ks: Vec<f32> = groups.iter().map(|g| g.u).collect();
        (ks, anc_g as u8, false)
    } else {
        let u_vals: Vec<f32> = groups.iter().map(|g| g.u).collect();
        let th_refs: Vec<&[f64]> = groups.iter().map(|g| g.theta.as_slice()).collect();
        let pr_refs: Vec<&[f64]> = groups.iter().map(|g| g.prec.as_slice()).collect();
        let curv = estimate_ray_curvature_density(&u_vals, &th_refs, &pr_refs);
        let ks = select_de_boor_free_knots(&u_vals, &curv, anchor_u);
        if ks.len() < 2 {
            return None;
        }
        let anc_pos = ks
            .iter()
            .position(|&k| (k - anchor_u).abs() <= 1.0e-3)
            .unwrap_or(0) as u8;
        (ks, anc_pos, true)
    };
    let k_cnt = knots.len();
    let mut k_arr = [0.0_f32; AFARS_MAX_KNOTS];
    k_arr[..k_cnt].copy_from_slice(&knots);
    let unit_w = vec![1.0_f32; k_cnt - 1];

    if !use_de_boor {
        // Exact `0-ULP` fp16 knot interpolation when `<= 5` observed ray knots exist.
        for (k, g) in groups.iter().enumerate() {
            for i in 0..n_coords {
                let val = if k == usize::from(anchor_idx) {
                    0.0_f32
                } else {
                    fp16_to_f32(f32_to_fp16(g.theta[i] as f32))
                };
                y_per_coord[i][k] = val;
                importance[i] += f64::from(val) * f64::from(val) * g.prec[i].max(1.0e-4);
            }
            for m in 0..AFARS_Z_HEAD_DIM {
                z_y[k][m] = if k == usize::from(anchor_idx) {
                    0.0_f32
                } else {
                    fp16_to_f32(f32_to_fp16(g.z_head[m] as f32))
                };
            }
        }
        for i in 0..n_coords {
            s_pass1[i] = compute_fritsch_carlson_slopes(&knots, &y_per_coord[i][..k_cnt], &unit_w);
        }
        for m in 0..AFARS_Z_HEAD_DIM {
            let mut ym = [0.0_f32; AFARS_MAX_KNOTS];
            for k in 0..k_cnt {
                ym[k] = z_y[k][m];
            }
            let sm = compute_fritsch_carlson_slopes(&knots, &ym[..k_cnt], &unit_w);
            for k in 0..k_cnt {
                z_s_init[k][m] = sm[k];
            }
        }
    } else {
        // Dense ray (`> 5` samples): fit analytic clamped cubic B-spline on De Boor free knots and
        // convert analytically to wire Hermite `(y_knots, s_knots)` with `y[anchor_idx] === 0.0`.
        let u_obs: Vec<f32> = groups.iter().map(|g| g.u).collect();
        let mut y_obs = vec![0.0_f64; groups.len()];
        let mut w_obs = vec![0.0_f64; groups.len()];
        for i in 0..n_coords {
            let mut p_mean = 0.0_f64;
            for (g_idx, g) in groups.iter().enumerate() {
                y_obs[g_idx] = g.theta[i];
                w_obs[g_idx] = g.prec[i].max(1.0e-4);
                p_mean += w_obs[g_idx];
            }
            p_mean /= groups.len().max(1) as f64;
            let (yk, mut sk) = fit_de_boor_cubic_bspline_to_hermite(
                &u_obs,
                &y_obs,
                &w_obs,
                &knots,
                usize::from(anchor_idx),
            );
            let mut yq = [0.0_f32; AFARS_MAX_KNOTS];
            for k in 0..k_cnt {
                let val = if k == usize::from(anchor_idx) {
                    0.0_f32
                } else {
                    fp16_to_f32(f32_to_fp16(yk[k]))
                };
                yq[k] = val;
                y_per_coord[i][k] = val;
                importance[i] += f64::from(val) * f64::from(val) * p_mean;
            }
            enforce_warped_fritsch_carlson_slopes_f32(&k_arr, k_cnt, &yq, &unit_w, &mut sk);
            s_pass1[i] = sk;
        }
        for m in 0..AFARS_Z_HEAD_DIM {
            for (g_idx, g) in groups.iter().enumerate() {
                y_obs[g_idx] = g.z_head[m];
                w_obs[g_idx] = g.z_prec[m].max(1.0e-4);
            }
            let (yk, mut sk) = fit_de_boor_cubic_bspline_to_hermite(
                &u_obs,
                &y_obs,
                &w_obs,
                &knots,
                usize::from(anchor_idx),
            );
            let mut yq = [0.0_f32; AFARS_MAX_KNOTS];
            for k in 0..k_cnt {
                let val = if k == usize::from(anchor_idx) {
                    0.0_f32
                } else {
                    fp16_to_f32(f32_to_fp16(yk[k]))
                };
                yq[k] = val;
                z_y[k][m] = val;
            }
            enforce_warped_fritsch_carlson_slopes_f32(&k_arr, k_cnt, &yq, &unit_w, &mut sk);
            for k in 0..k_cnt {
                z_s_init[k][m] = sk[k];
            }
        }
    }

    // Optimize per-segment Möbius warp `pade_w[j] in [0.125, 8.0]` on interior samples, then
    // re-limit analytic slopes with warped Fritsch–Carlson monotonicity under `pade_w`.
    let mut pade_w = vec![1.0_f32; k_cnt - 1];
    for j in 0..(k_cnt - 1) {
        let interior: Vec<&RaySample> = groups
            .iter()
            .filter(|g| g.u > knots[j] + KNOT_MERGE_EPS && g.u < knots[j + 1] - KNOT_MERGE_EPS)
            .collect();
        if !interior.is_empty() {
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
        let max_abs = y_per_coord[i][..k_cnt]
            .iter()
            .fold(0.0_f32, |acc, &v| acc.max(v.abs()));
        if max_abs < TERM_ACTIVE_ABS_EPS {
            continue;
        }
        let mut y_arr = [0.0_f32; AFARS_MAX_KNOTS];
        y_arr[..k_cnt].copy_from_slice(&y_per_coord[i][..k_cnt]);
        let mut slopes = s_pass1[i];
        enforce_warped_fritsch_carlson_slopes_f32(&k_arr, k_cnt, &y_arr, &pade_w, &mut slopes);
        terms.push((i as u8, importance[i], y_arr, slopes));
    }

    let mut z_s = [[0.0_f32; AFARS_Z_HEAD_DIM]; AFARS_MAX_KNOTS];
    for m in 0..AFARS_Z_HEAD_DIM {
        let mut ym = [0.0_f32; AFARS_MAX_KNOTS];
        let mut sm = [0.0_f32; AFARS_MAX_KNOTS];
        for k in 0..k_cnt {
            ym[k] = z_y[k][m];
            sm[k] = z_s_init[k][m];
        }
        enforce_warped_fritsch_carlson_slopes_f32(&k_arr, k_cnt, &ym, &pade_w, &mut sm);
        for k in 0..k_cnt {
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
