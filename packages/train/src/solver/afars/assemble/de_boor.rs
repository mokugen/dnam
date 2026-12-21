//! De Boor curvature-equidistributed free-knot selection, analytic clamped cubic B-spline to wire
//! Hermite `(y_knots, s_knots)` conversion, and Möbius-warped Fritsch–Carlson slope limiting
//! (`ADR-0030`, `REQ-5.6`, `ref[train.pipeline.control-projection-fit]`,
//! `ref[dsp.ctrl.afars.bibo-convex-hull]`).
//!
//! Zero wire-format changes (`+0 B`): every fitted clamped cubic B-spline converts analytically
//! into exact `ControlBusAfarsV5Wire` `(y_knots_fp16, s_knots_fp16, pade_w_fp16)` fields while
//! preserving `y_knots[anchor_idx] === 0.0` (`0-ULP`) and zero cubic-Bernstein hull overshoot.

use dnam_vm::bin::{AFARS_MAX_KNOTS, AFARS_MAX_SEGS};
use dnam_vm::control::afars::{afars_hermite_basis_f32, afars_mobius_warp_f32};

use crate::linalg::cholesky::solve_uplo_u_cholesky;
use crate::wide_gram::{uplo_u_index, uplo_u_packed_len};

/// Minimum allowed Möbius `Padé-[1/1]` half-axis / segment warp (`2^{-3} = 0.125`).
pub const PADE_WARP_MIN: f32 = 1.0_f32 / 8.0_f32;
/// Maximum allowed Möbius `Padé-[1/1]` half-axis / segment warp (`2^{+3} = 8.0`).
pub const PADE_WARP_MAX: f32 = 8.0_f32;
/// Symmetric half-octave Möbius warp search grid spanning `[0.125, 8.0]` (`13` nodes).
pub const PADE_WARP_GRID_EXTENDED: [f32; 13] = [
    1.0_f32 / 8.0_f32,
    core::f32::consts::SQRT_2 / 8.0_f32,
    1.0_f32 / 4.0_f32,
    core::f32::consts::SQRT_2 / 4.0_f32,
    1.0_f32 / 2.0_f32,
    core::f32::consts::FRAC_1_SQRT_2,
    1.0_f32,
    core::f32::consts::SQRT_2,
    2.0_f32,
    2.0_f32 * core::f32::consts::SQRT_2,
    4.0_f32,
    4.0_f32 * core::f32::consts::SQRT_2,
    8.0_f32,
];

const KNOT_SNAP_EPS: f32 = 1.0e-3;
const MIN_KNOT_GAP_FRAC: f64 = 0.05;
const DE_BOOR_CURV_EXPONENT: f64 = 2.0 / 5.0;
const BSPLINE_D2_REG_REL: f64 = 1.0e-5;
const BSPLINE_RIDGE_REL: f64 = 1.0e-7;

const _: () = {
    assert!(PADE_WARP_MIN == 0.125_f32 && PADE_WARP_MAX == 8.0_f32);
    assert!(PADE_WARP_MIN * PADE_WARP_MAX == 1.0_f32);
    assert!(PADE_WARP_GRID_EXTENDED[0] == PADE_WARP_MIN);
    assert!(PADE_WARP_GRID_EXTENDED[6] == 1.0_f32);
    assert!(PADE_WARP_GRID_EXTENDED[12] == PADE_WARP_MAX);
    let mut i = 0;
    while i < 12 {
        assert!(PADE_WARP_GRID_EXTENDED[i] < PADE_WARP_GRID_EXTENDED[i + 1]);
        i += 1;
    }
    let mut j = 0;
    while j < 6 {
        let prod = PADE_WARP_GRID_EXTENDED[j] * PADE_WARP_GRID_EXTENDED[12 - j];
        assert!(prod > 0.999_99_f32 && prod < 1.000_01_f32);
        j += 1;
    }
};

/// Evaluates a single Möbius-warped cubic Hermite segment `k = [k0, k1]` with values `y = [y0, y1]`
/// and slopes `s = [s0, s1]` at `u`, matching `dnam_vm` (`b1 = y0 + (h/(3w)) s0`, `b2 = y1 - (h*w/3) s1`).
#[inline]
#[must_use]
pub fn eval_hermite_segment_warped_f32(
    k: [f32; 2],
    y: [f32; 2],
    s: [f32; 2],
    w: f32,
    u: f32,
) -> f32 {
    let h = (k[1] - k[0]).max(1.0e-6);
    let wc = w.clamp(PADE_WARP_MIN, PADE_WARP_MAX);
    let t = ((u - k[0]) / h).clamp(0.0, 1.0);
    let uw = afars_mobius_warp_f32(t, wc);
    let [h00, h10, h01, h11] = afars_hermite_basis_f32(uw);
    h00 * y[0] + h10 * (h / wc) * s[0] + h01 * y[1] + h11 * (h * wc) * s[1]
}

/// Enforces Möbius-warped Fritsch–Carlson monotone cubic Hermite slope bounds on `s[0..n_knots]`
/// so every warped cubic-Bernstein control point (`b1 = y0 + (h/(3w)) s0`, `b2 = y1 - (h*w/3) s1`)
/// lies strictly inside `[min(y0, y1), max(y0, y1)]` for every `w in [0.125, 8.0]`, while also
/// satisfying standard `w == 1.0` Fritsch–Carlson bounds so BIBO projection leaves `s` invariant.
pub fn enforce_warped_fritsch_carlson_slopes_f32(
    knots: &[f32; AFARS_MAX_KNOTS],
    n_knots: usize,
    y: &[f32; AFARS_MAX_KNOTS],
    pade_w: &[f32],
    s: &mut [f32; AFARS_MAX_KNOTS],
) {
    let n = n_knots.clamp(2, AFARS_MAX_KNOTS);
    let mut sec = [0.0_f32; AFARS_MAX_SEGS];
    let mut seg_w = [1.0_f32; AFARS_MAX_SEGS];
    for i in 0..(n - 1) {
        let h = (knots[i + 1] - knots[i]).max(1.0e-6);
        sec[i] = (y[i + 1] - y[i]) / h;
        let w_raw = pade_w.get(i).copied().unwrap_or(1.0);
        seg_w[i] = if w_raw.is_finite() {
            w_raw.clamp(PADE_WARP_MIN, PADE_WARP_MAX)
        } else {
            1.0
        };
    }

    // Clamp interior knots against both adjacent segments (right endpoint of seg `k-1` uses `1/w`,
    // left endpoint of seg `k` uses `w`, intersected with unwarped `1.0` for BIBO stability).
    for k in 1..(n - 1) {
        let d_prev = sec[k - 1];
        let d_next = sec[k];
        if d_prev * d_next <= 0.0 || !s[k].is_finite() || s[k] * d_prev < 0.0 {
            s[k] = 0.0;
        } else {
            let lim_prev = 3.0 * 1.0_f32.min(1.0 / seg_w[k - 1]) * d_prev.abs();
            let lim_next = 3.0 * 1.0_f32.min(seg_w[k]) * d_next.abs();
            let lim = lim_prev.min(lim_next);
            s[k] = s[k].clamp(-lim, lim);
        }
    }

    // Clamp endpoints `0` (left of seg `0`) and `n - 1` (right of seg `n - 2`).
    if !s[0].is_finite() || s[0] * sec[0] < 0.0 {
        s[0] = 0.0;
    } else {
        let lim0 = 3.0 * 1.0_f32.min(seg_w[0]) * sec[0].abs();
        s[0] = s[0].clamp(-lim0, lim0);
    }
    let last_sec = sec[n - 2];
    if !s[n - 1].is_finite() || s[n - 1] * last_sec < 0.0 {
        s[n - 1] = 0.0;
    } else {
        let lim_last = 3.0 * 1.0_f32.min(1.0 / seg_w[n - 2]) * last_sec.abs();
        s[n - 1] = s[n - 1].clamp(-lim_last, lim_last);
    }

    // Enforce both warped and unwarped Fritsch–Carlson circle bounds `alpha^2 + beta^2 <= 9`.
    for i in 0..(n - 1) {
        let d = sec[i];
        if d.abs() <= 1.0e-12 {
            s[i] = 0.0;
            s[i + 1] = 0.0;
            continue;
        }
        let w = seg_w[i];
        let a0 = s[i] / d;
        let b0 = s[i + 1] / d;
        let aw = a0 / w;
        let bw = b0 * w;
        let r2 = (a0 * a0 + b0 * b0).max(aw * aw + bw * bw);
        if r2 > 9.0 {
            let tau = 3.0 / r2.sqrt();
            s[i] *= tau;
            s[i + 1] *= tau;
        }
    }
    for slot in s.iter_mut().skip(n) {
        *slot = 0.0;
    }
}

/// Estimates per-sample curvature density `kappa(u_i)` (weighted RMS second divided difference
/// across active coordinates) along ascending 1D ray coordinates `u_vals`.
#[must_use]
pub fn estimate_ray_curvature_density(
    u_vals: &[f32],
    samples_theta: &[&[f64]],
    samples_prec: &[&[f64]],
) -> Vec<f64> {
    let n = u_vals
        .len()
        .min(samples_theta.len())
        .min(samples_prec.len());
    let mut kappa = vec![0.0_f64; n];
    if n < 3 {
        return kappa;
    }
    for i in 1..(n - 1) {
        let h0 = f64::from(u_vals[i] - u_vals[i - 1]).max(1.0e-5);
        let h1 = f64::from(u_vals[i + 1] - u_vals[i]).max(1.0e-5);
        let h_sum = h0 + h1;
        let n_coords = samples_theta[i]
            .len()
            .min(samples_theta[i - 1].len())
            .min(samples_theta[i + 1].len());
        let mut num = 0.0_f64;
        let mut den = 0.0_f64;
        for c in 0..n_coords {
            let y0 = samples_theta[i - 1][c];
            let y1 = samples_theta[i][c];
            let y2 = samples_theta[i + 1][c];
            if !y0.is_finite() || !y1.is_finite() || !y2.is_finite() {
                continue;
            }
            let p = samples_prec[i].get(c).copied().unwrap_or(1.0).max(1.0e-4);
            let s0 = (y1 - y0) / h0;
            let s1 = (y2 - y1) / h1;
            let d2 = 2.0 * (s1 - s0) / h_sum;
            num += p * d2 * d2;
            den += p;
        }
        if den > 0.0 {
            kappa[i] = (num / den).sqrt();
        }
    }
    kappa[0] = kappa[1];
    kappa[n - 1] = kappa[n - 2];
    kappa
}

/// Inverts a strictly increasing piecewise-linear CDF `(u_vals, cdf)` at target `q`.
fn invert_monotone_cdf(u_vals: &[f32], cdf: &[f64], q: f64) -> f64 {
    let n = u_vals.len();
    if n == 0 {
        return 0.0;
    }
    if q <= cdf[0] {
        return f64::from(u_vals[0]);
    }
    if q >= cdf[n - 1] {
        return f64::from(u_vals[n - 1]);
    }
    let mut hi = 1_usize;
    while hi + 1 < n && cdf[hi] < q {
        hi += 1;
    }
    let lo = hi - 1;
    let dc = (cdf[hi] - cdf[lo]).max(1.0e-15);
    let t = ((q - cdf[lo]) / dc).clamp(0.0, 1.0);
    f64::from(u_vals[lo]) + t * f64::from(u_vals[hi] - u_vals[lo])
}

/// Evaluates the piecewise-linear CDF `(u_vals, cdf)` at arbitrary `u`.
fn eval_monotone_cdf(u_vals: &[f32], cdf: &[f64], u: f64) -> f64 {
    let n = u_vals.len();
    if n == 0 {
        return 0.0;
    }
    if u <= f64::from(u_vals[0]) {
        return cdf[0];
    }
    if u >= f64::from(u_vals[n - 1]) {
        return cdf[n - 1];
    }
    let mut hi = 1_usize;
    while hi + 1 < n && f64::from(u_vals[hi]) < u {
        hi += 1;
    }
    let lo = hi - 1;
    let du = f64::from(u_vals[hi] - u_vals[lo]).max(1.0e-15);
    let t = ((u - f64::from(u_vals[lo])) / du).clamp(0.0, 1.0);
    cdf[lo] + t * (cdf[hi] - cdf[lo])
}

/// Selects up to `5` (`AFARS_MAX_KNOTS`) ascending De Boor curvature-equidistributed free knots
/// (`rho(u) = (kappa(u) + eps)^{2/5}`) strictly preserving endpoints `[u_lo, u_hi]`, exact
/// `anchor_u`, and minimum knot spacing `>= 0.05 * span`.
#[must_use]
pub fn select_de_boor_free_knots(u_vals: &[f32], curv_density: &[f64], anchor_u: f32) -> Vec<f32> {
    let n = u_vals.len();
    if n == 0 {
        return Vec::new();
    }
    if n <= AFARS_MAX_KNOTS {
        let mut out = u_vals.to_vec();
        if let Some(pos) = out
            .iter()
            .position(|&v| (v - anchor_u).abs() <= KNOT_SNAP_EPS)
        {
            out[pos] = anchor_u;
        }
        return out;
    }

    let u_lo = f64::from(u_vals[0]);
    let u_hi = f64::from(u_vals[n - 1]);
    let span = u_hi - u_lo;
    if span <= 1.0e-4 {
        return vec![u_vals[0], u_vals[n - 1]];
    }
    let anc = f64::from(anchor_u).clamp(u_lo, u_hi);
    let min_gap = (MIN_KNOT_GAP_FRAC * span).max(1.0e-3);

    // Build De Boor optimal asymptotic L2 cubic-spline density `(kappa + eps)^{2/5}`.
    let mean_k = if curv_density.len() == n {
        curv_density
            .iter()
            .map(|&v| if v.is_finite() { v.max(0.0) } else { 0.0 })
            .sum::<f64>()
            / (n as f64)
    } else {
        0.0
    };
    let eps = (1.0e-2 * mean_k).max(1.0e-6);
    let mut rho = vec![0.0_f64; n];
    for i in 0..n {
        let k = curv_density
            .get(i)
            .copied()
            .filter(|v| v.is_finite())
            .unwrap_or(0.0)
            .max(0.0);
        rho[i] = (k + eps).powf(DE_BOOR_CURV_EXPONENT);
    }

    // Trapezoidal cumulative integral `F(u)` normalized to `[0, 1]`.
    let mut cdf = vec![0.0_f64; n];
    for i in 1..n {
        let du = f64::from(u_vals[i] - u_vals[i - 1]).max(0.0);
        cdf[i] = cdf[i - 1] + 0.5 * (rho[i - 1] + rho[i]) * du;
    }
    let total = cdf[n - 1].max(1.0e-12);
    for c in &mut cdf {
        *c /= total;
    }

    let has_left = anc - u_lo > min_gap;
    let has_right = u_hi - anc > min_gap;
    let anc_cdf = eval_monotone_cdf(u_vals, &cdf, anc);

    let (n_left_int, n_right_int) = match (has_left, has_right) {
        (true, true) => {
            // 3 mandatory knots (`u_lo`, `anc`, `u_hi`) -> 2 interior free knots.
            let left_mass = anc_cdf.clamp(0.0, 1.0);
            let right_mass = (1.0 - anc_cdf).clamp(0.0, 1.0);
            let can_2_left = (anc - u_lo) >= 3.2 * min_gap;
            let can_2_right = (u_hi - anc) >= 3.2 * min_gap;
            if left_mass >= 0.72 && can_2_left {
                (2_usize, 0_usize)
            } else if right_mass >= 0.72 && can_2_right {
                (0_usize, 2_usize)
            } else {
                (
                    usize::from((anc - u_lo) >= 2.1 * min_gap),
                    usize::from((u_hi - anc) >= 2.1 * min_gap),
                )
            }
        }
        (true, false) => (3_usize, 0_usize),
        (false, true) => (0_usize, 3_usize),
        (false, false) => (0_usize, 0_usize),
    };

    let mut out = Vec::with_capacity(AFARS_MAX_KNOTS);
    if has_left {
        out.push(u_lo as f32);
        let segs = n_left_int + 1;
        for j in 1..=n_left_int {
            let q = anc_cdf * (j as f64) / (segs as f64);
            let lo_lim = u_lo + (j as f64) * min_gap;
            let hi_lim = anc - ((segs - j) as f64) * min_gap;
            if hi_lim >= lo_lim {
                let uk = invert_monotone_cdf(u_vals, &cdf, q).clamp(lo_lim, hi_lim);
                out.push(uk as f32);
            }
        }
        out.push(anc as f32);
    } else {
        out.push(anc as f32);
    }

    if has_right {
        let segs = n_right_int + 1;
        for j in 1..=n_right_int {
            let q = anc_cdf + (1.0 - anc_cdf) * (j as f64) / (segs as f64);
            let lo_lim = anc + (j as f64) * min_gap;
            let hi_lim = u_hi - ((segs - j) as f64) * min_gap;
            if hi_lim >= lo_lim {
                let uk = invert_monotone_cdf(u_vals, &cdf, q).clamp(lo_lim, hi_lim);
                out.push(uk as f32);
            }
        }
        out.push(u_hi as f32);
    }

    out.sort_by(|a, b| a.total_cmp(b));
    out.dedup_by(|a, b| (*a - *b).abs() <= 1.0e-5);
    if let Some(pos) = out
        .iter()
        .position(|&v| (f64::from(v) - anc).abs() <= 1.0e-4)
    {
        out[pos] = anchor_u.clamp(u_vals[0], u_vals[n - 1]);
    }
    out
}

/// Evaluates clamped cubic B-spline basis `B_0..B_{N_B-1}(u)` and exact analytic derivatives
/// `B'_0..B'_{N_B-1}(u)` (`N_B = knots.len() + 2`) on ascending wire breakpoints `knots`.
#[must_use]
pub fn eval_clamped_cubic_bspline_and_deriv(knots: &[f32], u: f64) -> (Vec<f64>, Vec<f64>) {
    let k_cnt = knots.len();
    if k_cnt < 2 {
        return (Vec::new(), Vec::new());
    }
    let n_b = k_cnt + 2;
    let mut t = Vec::with_capacity(k_cnt + 6);
    let k0 = f64::from(knots[0]);
    let k_last = f64::from(knots[k_cnt - 1]);
    t.extend_from_slice(&[k0, k0, k0, k0]);
    for &kv in &knots[1..(k_cnt - 1)] {
        t.push(f64::from(kv));
    }
    t.extend_from_slice(&[k_last, k_last, k_last, k_last]);

    let uc = u.clamp(k0, k_last);
    let at_right = uc >= k_last - 1.0e-15;

    // Degree-0 basis `N_{j,0}` over `n_b + 3` spans (`t[j] <= u < t[j+1]`, or last active span).
    let n0_len = n_b + 3;
    let mut n0 = vec![0.0_f64; n0_len];
    if at_right {
        n0[n_b - 1] = 1.0;
    } else {
        for j in 0..n0_len {
            if t[j] <= uc && uc < t[j + 1] {
                n0[j] = 1.0;
                break;
            }
        }
    }

    // Cox–de Boor elevation: degree 0 -> 1 -> 2 -> 3.
    let step_up = |prev: &[f64], deg: usize, out_len: usize| -> Vec<f64> {
        let mut next = vec![0.0_f64; out_len];
        for j in 0..out_len {
            let d1 = t[j + deg] - t[j];
            if d1 > 1.0e-15 && prev[j] != 0.0 {
                next[j] += ((uc - t[j]) / d1) * prev[j];
            }
            let d2 = t[j + deg + 1] - t[j + 1];
            if d2 > 1.0e-15 && prev[j + 1] != 0.0 {
                next[j] += ((t[j + deg + 1] - uc) / d2) * prev[j + 1];
            }
        }
        next
    };

    let n1 = step_up(&n0, 1, n_b + 2);
    let n2 = step_up(&n1, 2, n_b + 1);
    let n3 = step_up(&n2, 3, n_b);

    let mut d3 = vec![0.0_f64; n_b];
    for j in 0..n_b {
        let d1 = t[j + 3] - t[j];
        if d1 > 1.0e-15 && n2[j] != 0.0 {
            d3[j] += (3.0 / d1) * n2[j];
        }
        let d2 = t[j + 4] - t[j + 1];
        if d2 > 1.0e-15 && n2[j + 1] != 0.0 {
            d3[j] -= (3.0 / d2) * n2[j + 1];
        }
    }
    (n3, d3)
}

/// Builds an orthonormal `N x (N - 1)` nullspace basis `Z` for `ker(a^T)` (`a^T Z === 0`,
/// `Z^T Z === I`) via deterministic Householder reflection.
fn nullspace_basis_of_vector(a: &[f64]) -> Vec<Vec<f64>> {
    let n = a.len();
    if n <= 1 {
        return Vec::new();
    }
    let norm_a = a.iter().map(|&v| v * v).sum::<f64>().sqrt();
    if norm_a <= 1.0e-15 {
        let mut z = vec![vec![0.0_f64; n - 1]; n];
        for i in 0..(n - 1) {
            z[i][i] = 1.0;
        }
        return z;
    }
    let mut v = a.to_vec();
    let sign = if v[0] >= 0.0 { 1.0 } else { -1.0 };
    v[0] += sign * norm_a;
    let v_sq: f64 = v.iter().map(|&x| x * x).sum();
    let beta = if v_sq > 1.0e-30 { 2.0 / v_sq } else { 0.0 };

    // Columns `1..n` of Householder matrix `H = I - beta v v^T` span `ker(a^T)`.
    let mut z = vec![vec![0.0_f64; n - 1]; n];
    for col in 1..n {
        let scale = beta * v[col];
        for row in 0..n {
            let delta = if row == col { 1.0 } else { 0.0 };
            z[row][col - 1] = delta - scale * v[row];
        }
    }
    z
}

/// Fits a clamped cubic B-spline on `knots` (`2 <= K <= 5`) to weighted 1D ray observations
/// `(u_obs, y_obs, w_obs)` subject to the exact nullspace anchor constraint `f(knots[anchor_idx])
/// === 0.0`, and analytically converts it into wire cubic Hermite `(y_knots, s_knots)` (`0-ULP`
/// zero at `anchor_idx`).
#[must_use]
pub fn fit_de_boor_cubic_bspline_to_hermite(
    u_obs: &[f32],
    y_obs: &[f64],
    w_obs: &[f64],
    knots: &[f32],
    anchor_idx: usize,
) -> ([f32; AFARS_MAX_KNOTS], [f32; AFARS_MAX_KNOTS]) {
    let k_cnt = knots.len().min(AFARS_MAX_KNOTS);
    let mut y_out = [0.0_f32; AFARS_MAX_KNOTS];
    let mut s_out = [0.0_f32; AFARS_MAX_KNOTS];
    if k_cnt < 2 || u_obs.is_empty() || anchor_idx >= k_cnt {
        return (y_out, s_out);
    }

    let n_b = k_cnt + 2;
    let dim = n_b - 1;
    let (a_anc, _) = eval_clamped_cubic_bspline_and_deriv(knots, f64::from(knots[anchor_idx]));
    let z = nullspace_basis_of_vector(&a_anc);

    // Accumulate `(N_B - 1) x (N_B - 1)` reduced normal equations `Z^T (B^T W B) Z`.
    let mut gram = vec![0.0_f64; uplo_u_packed_len(dim)];
    let mut rhs = vec![0.0_f64; dim];
    let mut w_sum = 0.0_f64;
    let mut phi_z = vec![0.0_f64; dim];
    let n_obs = u_obs.len().min(y_obs.len()).min(w_obs.len());
    for idx in 0..n_obs {
        let w = w_obs[idx];
        let y = y_obs[idx];
        if !w.is_finite() || w <= 0.0 || !y.is_finite() {
            continue;
        }
        w_sum += w;
        let (b, _) = eval_clamped_cubic_bspline_and_deriv(knots, f64::from(u_obs[idx]));
        for d in 0..dim {
            let mut acc = 0.0_f64;
            for j in 0..n_b {
                acc += b[j] * z[j][d];
            }
            phi_z[d] = acc;
        }
        for c in 0..dim {
            let wc = w * phi_z[c];
            rhs[c] += wc * y;
            for r in 0..=c {
                gram[uplo_u_index(r, c)] += phi_z[r] * wc;
            }
        }
    }
    if w_sum <= 1.0e-12 {
        return (y_out, s_out);
    }

    // Light second-difference smoothness penalty on B-spline control polygon `D_2 c` + tiny ridge.
    let mean_w = (w_sum / (n_obs.max(1) as f64)).max(1.0e-6);
    let mu_d2 = BSPLINE_D2_REG_REL * mean_w;
    for j in 1..(n_b - 1) {
        let mut d2_row = vec![0.0_f64; dim];
        for d in 0..dim {
            d2_row[d] = z[j + 1][d] - 2.0 * z[j][d] + z[j - 1][d];
        }
        for c in 0..dim {
            for r in 0..=c {
                gram[uplo_u_index(r, c)] += mu_d2 * d2_row[r] * d2_row[c];
            }
        }
    }
    let mut max_diag = 0.0_f64;
    for i in 0..dim {
        max_diag = max_diag.max(gram[uplo_u_index(i, i)]);
    }
    let ridge = (max_diag * BSPLINE_RIDGE_REL).max(1.0e-12);
    for i in 0..dim {
        gram[uplo_u_index(i, i)] += ridge;
    }

    let Ok(alpha) = solve_uplo_u_cholesky(&gram, &rhs, 0.0) else {
        return (y_out, s_out);
    };
    let mut coeffs = vec![0.0_f64; n_b];
    for j in 0..n_b {
        let mut acc = 0.0_f64;
        for d in 0..dim {
            acc += z[j][d] * alpha[d];
        }
        coeffs[j] = acc;
    }

    // Analytic evaluation of `(B(k_i), B'(k_i))` -> wire Hermite `(y_knots, s_knots)`.
    for i in 0..k_cnt {
        let (b, db) = eval_clamped_cubic_bspline_and_deriv(knots, f64::from(knots[i]));
        let val: f64 = b.iter().zip(&coeffs).map(|(&bj, &cj)| bj * cj).sum();
        let drv: f64 = db.iter().zip(&coeffs).map(|(&dj, &cj)| dj * cj).sum();
        y_out[i] = if i == anchor_idx || !val.is_finite() {
            0.0_f32
        } else {
            val as f32
        };
        s_out[i] = if drv.is_finite() { drv as f32 } else { 0.0_f32 };
    }
    (y_out, s_out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_clamped_cubic_bspline_reproduces_cubic_and_converts_exact_to_hermite() {
        let knots = [-1.0_f32, -0.3, 0.0, 0.45, 1.0];
        let anchor_idx = 2;
        // Exact cubic `f(u) = 0.7 u + 0.5 u^2 - 0.35 u^3`, `f(0) === 0`.
        let gt = |u: f64| 0.7 * u + 0.5 * u * u - 0.35 * u * u * u;
        let gt_d = |u: f64| 0.7 + 1.0 * u - 1.05 * u * u;

        // Verify partition of unity and derivative partition of zero across the domain.
        for s in 0..=20 {
            let u = -1.0 + 2.0 * (s as f64) / 20.0;
            let (b, db) = eval_clamped_cubic_bspline_and_deriv(&knots, u);
            let sum_b: f64 = b.iter().sum();
            let sum_db: f64 = db.iter().sum();
            assert!((sum_b - 1.0).abs() < 1.0e-12, "B-spline sum={sum_b}");
            assert!(sum_db.abs() < 1.0e-12, "B'-spline sum={sum_db}");
        }

        let u_obs: Vec<f32> = (0..=20).map(|i| -1.0 + 0.1 * (i as f32)).collect();
        let y_obs: Vec<f64> = u_obs.iter().map(|&u| gt(f64::from(u))).collect();
        let w_obs = vec![10.0_f64; u_obs.len()];
        let (y_k, s_k) =
            fit_de_boor_cubic_bspline_to_hermite(&u_obs, &y_obs, &w_obs, &knots, anchor_idx);
        assert_eq!(y_k[anchor_idx].to_bits(), 0.0_f32.to_bits());
        for i in 0..knots.len() {
            let u = f64::from(knots[i]);
            assert!((f64::from(y_k[i]) - gt(u)).abs() < 2.0e-3);
            assert!((f64::from(s_k[i]) - gt_d(u)).abs() < 5.0e-3);
        }
        // Check exact interior reproduction via wire Hermite evaluator (`w = 1.0`).
        for &u in &[-0.65_f32, -0.15, 0.22, 0.78] {
            let mut seg = 0;
            while seg + 2 < knots.len() && u > knots[seg + 1] {
                seg += 1;
            }
            let pred = eval_hermite_segment_warped_f32(
                [knots[seg], knots[seg + 1]],
                [y_k[seg], y_k[seg + 1]],
                [s_k[seg], s_k[seg + 1]],
                1.0,
                u,
            );
            assert!(
                (f64::from(pred) - gt(f64::from(u))).abs() < 2.5e-3,
                "u={u}: pred={pred} gt={}",
                gt(f64::from(u))
            );
        }
    }

    #[test]
    fn test_de_boor_free_knots_cluster_at_audio_taper_cliff_and_warped_slopes_bound_bernstein() {
        // Sharp audio-taper knee concentrated around `u in [0.55, 1.0]`, flat on `[-1.0, 0.3]`.
        let u_vals: Vec<f32> = (0..=20).map(|i| -1.0 + 0.1 * (i as f32)).collect();
        let y_vals: Vec<Vec<f64>> = u_vals
            .iter()
            .map(|&u| {
                let x = f64::from(u);
                vec![((x - 0.65) * 8.0).tanh() - ((-0.65) * 8.0_f64).tanh()]
            })
            .collect();
        let prec_vals: Vec<Vec<f64>> = vec![vec![1.0]; u_vals.len()];
        let th_refs: Vec<&[f64]> = y_vals.iter().map(Vec::as_slice).collect();
        let pr_refs: Vec<&[f64]> = prec_vals.iter().map(Vec::as_slice).collect();
        let curv = estimate_ray_curvature_density(&u_vals, &th_refs, &pr_refs);
        let knots = select_de_boor_free_knots(&u_vals, &curv, -1.0);
        assert_eq!(knots.len(), AFARS_MAX_KNOTS);
        assert_eq!(knots[0], -1.0);
        assert_eq!(*knots.last().unwrap(), 1.0);
        // Free knots must shift rightward toward the cliff compared to uniform `[-1, -0.5, 0, 0.5, 1]`.
        assert!(
            knots[2] > 0.15,
            "De Boor knots should migrate toward high-curvature region: {knots:?}"
        );

        // Verify warped Fritsch–Carlson keeps Bernstein control points inside `[min(y), max(y)]`
        // for extreme `pade_w in {0.125, 8.0}`!
        let k_arr = [-1.0_f32, 0.0, 1.0, 0.0, 0.0];
        let y_arr = [-1.0_f32, 0.0, 1.0, 0.0, 0.0];
        for &w in &[PADE_WARP_MIN, 0.25_f32, 4.0_f32, PADE_WARP_MAX] {
            let mut s = [5.0_f32, 5.0, 5.0, 0.0, 0.0];
            let pw = [w, 1.0 / w];
            enforce_warped_fritsch_carlson_slopes_f32(&k_arr, 3, &y_arr, &pw, &mut s);
            for seg in 0..2 {
                let h = k_arr[seg + 1] - k_arr[seg];
                let b1 = y_arr[seg] + (h / (3.0 * pw[seg])) * s[seg];
                let b2 = y_arr[seg + 1] - (h * pw[seg] / 3.0) * s[seg + 1];
                let lo = y_arr[seg].min(y_arr[seg + 1]) - 1.0e-5;
                let hi = y_arr[seg].max(y_arr[seg + 1]) + 1.0e-5;
                assert!(
                    b1 >= lo && b1 <= hi && b2 >= lo && b2 <= hi,
                    "Bernstein overshoot at w={}: b1={b1}, b2={b2} not in [{lo}, {hi}]",
                    pw[seg]
                );
            }
        }
    }
}
