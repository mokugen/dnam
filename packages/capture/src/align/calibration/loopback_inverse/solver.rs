#![forbid(unsafe_code)]
#![warn(missing_docs, missing_debug_implementations)]
//! Analytical-Jacobian Bilinear Log-Space Levenberg–Marquardt Solver for `4` minimum-phase +
//! `2` time-reversed allpass biquads stabilized by the `-24 dB` Wiener regularization ceiling
//! (`align::calibration::loopback_inverse::solver`).

use crate::proj::schema::CalibrationBiquad;
use crate::stimulus::fft::Complex64;

/// Maximum bilinear natural-frequency exponent (`s_0^2 <= e^9.0`), guaranteeing finite transform.
const MAX_LN_W0: f64 = 9.0;
/// Minimum bilinear natural-frequency exponent (`s_0^2 >= e^-18.0`), preserving `5 Hz` poles at `192 kHz`.
const MIN_LN_W0: f64 = -18.0;
/// Maximum damping-factor exponent (`2 * zeta <= e^3.5`).
const MAX_LN_ZETA: f64 = 3.5;
/// Minimum damping-factor exponent (`2 * zeta >= e^-5.0`), guaranteeing strict `|p| < 1` stability.
const MIN_LN_ZETA: f64 = -5.0;

#[inline]
pub(super) fn c_add(a: Complex64, b: Complex64) -> Complex64 {
    Complex64::new(a.re + b.re, a.im + b.im)
}

#[inline]
pub(super) fn c_sub(a: Complex64, b: Complex64) -> Complex64 {
    Complex64::new(a.re - b.re, a.im - b.im)
}

#[inline]
pub(super) fn c_conj(a: Complex64) -> Complex64 {
    Complex64::new(a.re, -a.im)
}

#[inline]
pub(super) fn c_scale(a: Complex64, s: f64) -> Complex64 {
    Complex64::new(a.re * s, a.im * s)
}

#[inline]
pub(super) fn c_div(a: Complex64, b: Complex64) -> Complex64 {
    let d = b.norm_sqr();
    if d <= 1.0e-30 {
        Complex64::default()
    } else {
        Complex64::new(
            (a.re * b.re + a.im * b.im) / d,
            (a.im * b.re - a.re * b.im) / d,
        )
    }
}

/// Exact bilinear transform of `(s^2 + u1*s + u0) / (s^2 + v1*s + v0)` at `s = (1 - z^-1)/(1 + z^-1)`.
#[inline]
#[must_use]
pub(super) fn bilinear_quadratic_to_biquad(num: (f64, f64), den: (f64, f64)) -> CalibrationBiquad {
    let (u1, u0) = num;
    let (v1, v0) = den;
    let a0 = (1.0 + v1 + v0).max(1.0e-12);
    CalibrationBiquad {
        b0: (1.0 + u1 + u0) / a0,
        b1: 2.0 * (u0 - 1.0) / a0,
        b2: (1.0 - u1 + u0) / a0,
        a1: 2.0 * (v0 - 1.0) / a0,
        a2: (1.0 - v1 + v0) / a0,
    }
}

/// Solves a small dense real linear system `A x = b` (`n x n`) via Gaussian elimination with
/// partial pivoting.
pub(super) fn solve_linear_system(a_in: &[f64], b_in: &[f64], n: usize) -> Option<Vec<f64>> {
    if n == 0 || a_in.len() != n * n || b_in.len() != n {
        return None;
    }
    let mut a = a_in.to_vec();
    let mut b = b_in.to_vec();
    for col in 0..n {
        let mut piv_row = col;
        let mut piv_abs = a[col * n + col].abs();
        for row in (col + 1)..n {
            let v = a[row * n + col].abs();
            if v > piv_abs {
                piv_abs = v;
                piv_row = row;
            }
        }
        if !piv_abs.is_finite() || piv_abs < 1.0e-24 {
            return None;
        }
        if piv_row != col {
            for k in col..n {
                a.swap(col * n + k, piv_row * n + k);
            }
            b.swap(col, piv_row);
        }
        let diag = a[col * n + col];
        for row in (col + 1)..n {
            let factor = a[row * n + col] / diag;
            a[row * n + col] = 0.0;
            for k in (col + 1)..n {
                a[row * n + k] -= factor * a[col * n + k];
            }
            b[row] -= factor * b[col];
        }
    }
    let mut x = vec![0.0_f64; n];
    for row in (0..n).rev() {
        let mut rhs = b[row];
        for k in (row + 1)..n {
            rhs -= a[row * n + k] * x[k];
        }
        let v = rhs / a[row * n + row];
        if !v.is_finite() {
            return None;
        }
        x[row] = v;
    }
    Some(x)
}

/// Unpacked positive bilinear parameters for the `4` minimum-phase sections + scalar gain.
#[derive(Debug, Clone, Copy)]
pub(super) struct UnpackedMinPhase {
    pub(super) sections: [((f64, f64), (f64, f64)); 4],
    pub(super) gain: f64,
}

/// Unpacked positive bilinear parameters for all `4` minimum-phase + `2` time-reversed allpass
/// sections, scalar gain, and signed delay refinement.
#[derive(Debug, Clone, Copy)]
pub(super) struct UnpackedFullModel {
    pub(super) mp: UnpackedMinPhase,
    pub(super) allpass: [(f64, f64); 2],
    pub(super) delay: f64,
}

impl UnpackedFullModel {
    #[must_use]
    pub(super) fn to_biquads(self) -> ([CalibrationBiquad; 4], [CalibrationBiquad; 2]) {
        let mut mp_bqs = [CalibrationBiquad::identity(); 4];
        for (dst, &(num, den)) in mp_bqs.iter_mut().zip(&self.mp.sections) {
            *dst = bilinear_quadratic_to_biquad(num, den);
        }
        let mut ap_bqs = [CalibrationBiquad::identity(); 2];
        for (dst, &(w1, w0)) in ap_bqs.iter_mut().zip(&self.allpass) {
            *dst = bilinear_quadratic_to_biquad((-w1, w0), (w1, w0));
        }
        (mp_bqs, ap_bqs)
    }
}

#[must_use]
pub(super) fn unpack_min_phase(p: &[f64; 17]) -> UnpackedMinPhase {
    let mut sections = [((1.0, 1.0), (1.0, 1.0)); 4];
    for (m, slot) in sections.iter_mut().enumerate() {
        let b = 4 * m;
        let u0 = p[b].clamp(MIN_LN_W0, MAX_LN_W0).exp();
        let u1 = p[b + 1].clamp(MIN_LN_ZETA, MAX_LN_ZETA).exp() * u0.sqrt();
        let v0 = p[b + 2].clamp(MIN_LN_W0, MAX_LN_W0).exp();
        let v1 = p[b + 3].clamp(MIN_LN_ZETA, MAX_LN_ZETA).exp() * v0.sqrt();
        *slot = ((u1, u0), (v1, v0));
    }
    let gain = p[16].clamp(-6.0, 6.0).exp();
    UnpackedMinPhase { sections, gain }
}

#[must_use]
pub(super) fn unpack_full_model(p: &[f64; 22]) -> UnpackedFullModel {
    let mut p17 = [0.0_f64; 17];
    p17[..16].copy_from_slice(&p[..16]);
    p17[16] = p[20];
    let mp = unpack_min_phase(&p17);
    let mut allpass = [(1.0, 1.0); 2];
    for (a, slot) in allpass.iter_mut().enumerate() {
        let b = 16 + 2 * a;
        let w0 = p[b].clamp(MIN_LN_W0, MAX_LN_W0).exp();
        let w1 = p[b + 1].clamp(MIN_LN_ZETA, MAX_LN_ZETA).exp() * w0.sqrt();
        *slot = (w1, w0);
    }
    let delay = p[21].clamp(-32.0, 32.0);
    UnpackedFullModel { mp, allpass, delay }
}

/// Evaluates `4` minimum-phase biquads and exact analytical log-derivatives `d(ln H)/dp[0..17]`.
pub(super) fn eval_min_phase_and_dlog(
    mp: &UnpackedMinPhase,
    s: Complex64,
) -> (Complex64, [Complex64; 17]) {
    let s2 = s.cmul(s);
    let mut h = Complex64::new(mp.gain, 0.0);
    let mut dlog = [Complex64::default(); 17];
    for (m, &((u1, u0), (v1, v0))) in mp.sections.iter().enumerate() {
        let b = 4 * m;
        let num = Complex64::new(s2.re + u1 * s.re + u0, s2.im + u1 * s.im);
        let den = Complex64::new(s2.re + v1 * s.re + v0, s2.im + v1 * s.im);
        h = h.cmul(c_div(num, den));
        dlog[b] = c_div(Complex64::new(0.5 * u1 * s.re + u0, 0.5 * u1 * s.im), num);
        dlog[b + 1] = c_div(Complex64::new(u1 * s.re, u1 * s.im), num);
        dlog[b + 2] = c_scale(
            c_div(Complex64::new(0.5 * v1 * s.re + v0, 0.5 * v1 * s.im), den),
            -1.0,
        );
        dlog[b + 3] = c_scale(c_div(Complex64::new(v1 * s.re, v1 * s.im), den), -1.0);
    }
    dlog[16] = Complex64::new(1.0, 0.0);
    (h, dlog)
}

/// Evaluates the full `4` min-phase + `2` time-reversed allpass + delay model and exact analytical
/// complex derivatives `dH/dp[0..22]`.
pub(super) fn eval_full_and_jac(
    model: &UnpackedFullModel,
    omega: f64,
    s: Complex64,
) -> (Complex64, [Complex64; 22]) {
    let (mut h, dlog_mp) = eval_min_phase_and_dlog(&model.mp, s);
    let mut dlog = [Complex64::default(); 22];
    dlog[..16].copy_from_slice(&dlog_mp[..16]);
    let s2 = s.cmul(s);
    for (a, &(w1, w0)) in model.allpass.iter().enumerate() {
        let b = 16 + 2 * a;
        // Time-reversed allpass evaluated at -s: (s^2 + w1*s + w0) / (s^2 - w1*s + w0).
        let num = Complex64::new(s2.re + w1 * s.re + w0, s2.im + w1 * s.im);
        let den = Complex64::new(s2.re - w1 * s.re + w0, s2.im - w1 * s.im);
        h = h.cmul(c_div(num, den));
        let t_num = c_div(Complex64::new(0.5 * w1 * s.re + w0, 0.5 * w1 * s.im), num);
        let t_den = c_div(Complex64::new(-0.5 * w1 * s.re + w0, -0.5 * w1 * s.im), den);
        dlog[b] = c_sub(t_num, t_den);
        let w1s = Complex64::new(w1 * s.re, w1 * s.im);
        dlog[b + 1] = c_add(c_div(w1s, num), c_div(w1s, den));
    }
    if model.delay != 0.0 {
        let ang = omega * model.delay;
        h = h.cmul(Complex64::new(ang.cos(), ang.sin()));
    }
    dlog[20] = Complex64::new(1.0, 0.0);
    dlog[21] = Complex64::new(0.0, omega);
    let mut dh = [Complex64::default(); 22];
    for (dst, &dl) in dh.iter_mut().zip(&dlog) {
        *dst = dl.cmul(h);
    }
    (h, dh)
}

/// Runs decoupled log-magnitude Levenberg–Marquardt optimization over the `4` minimum-phase
/// biquads + scalar gain (`17` parameters), enforcing the `+24 dB` Wiener ceiling on `bar_s`.
pub(super) fn fit_min_phase_magnitude_lm(
    s_vals: &[Complex64],
    targets: &[Complex64],
    weights: &[f64],
    bar_s: &[Complex64],
    boost_cap_lin: f64,
    p_init: &[f64; 17],
    max_iters: usize,
) -> [f64; 17] {
    let eval_cn = |pv: &[f64; 17], need_normal: bool| -> (f64, [f64; 17 * 17], [f64; 17]) {
        let mp = unpack_min_phase(pv);
        let mut cost = 0.0_f64;
        let mut jtj = [0.0_f64; 17 * 17];
        let mut jtr = [0.0_f64; 17];
        for ((&s, &t), &w) in s_vals.iter().zip(targets).zip(weights) {
            let (h, dlog) = eval_min_phase_and_dlog(&mp, s);
            let e = h.abs().max(1.0e-12).ln() - t.abs().max(1.0e-12).ln();
            cost += w * e * e;
            if need_normal {
                for i in 0..17 {
                    let gi = dlog[i].re;
                    jtr[i] += w * gi * e;
                    for j in i..17 {
                        jtj[i * 17 + j] += w * gi * dlog[j].re;
                    }
                }
            }
        }
        let bw = 80.0_f64;
        for &s in bar_s {
            let (h, dlog) = eval_min_phase_and_dlog(&mp, s);
            let mag = h.abs();
            if mag > boost_cap_lin {
                let ex = (mag / boost_cap_lin).ln();
                cost += bw * ex * ex;
                if need_normal {
                    for i in 0..17 {
                        let gi = dlog[i].re;
                        jtr[i] += bw * gi * ex;
                        for j in i..17 {
                            jtj[i * 17 + j] += bw * gi * dlog[j].re;
                        }
                    }
                }
            }
        }
        if need_normal {
            for i in 0..17 {
                for j in 0..i {
                    jtj[i * 17 + j] = jtj[j * 17 + i];
                }
            }
        }
        (cost, jtj, jtr)
    };

    let mut p = *p_init;
    let mut lam = 1.0e-2_f64;
    for _ in 0..max_iters {
        let (mut cost, jtj, jtr) = eval_cn(&p, true);
        let rhs: Vec<f64> = jtr.iter().map(|&v| -v).collect();
        let mut accepted = false;
        for _ in 0..12 {
            let mut a = jtj.to_vec();
            for i in 0..17 {
                let diag = a[i * 17 + i];
                a[i * 17 + i] += lam * diag.max(1.0e-4) + 1.0e-10;
            }
            if let Some(step) = solve_linear_system(&a, &rhs, 17) {
                let max_abs = step.iter().fold(0.0_f64, |m, &v| m.max(v.abs()));
                let scale = if max_abs > 1.2 { 1.2 / max_abs } else { 1.0 };
                let mut p_new = p;
                for i in 0..17 {
                    p_new[i] += step[i] * scale;
                }
                let (c_new, _, _) = eval_cn(&p_new, false);
                if c_new < cost {
                    p = p_new;
                    cost = c_new;
                    lam = (lam * 0.35).max(1.0e-11);
                    accepted = true;
                    break;
                }
            }
            lam = (lam * 5.0).min(1.0e9);
        }
        if !accepted || cost < 1.0e-12 {
            break;
        }
    }
    p
}

/// Runs joint analytical-Jacobian complex Levenberg–Marquardt optimization over all `22`
/// parameters (`4` min-phase + `2` time-reversed allpass + scalar gain + signed delay offset).
#[allow(clippy::too_many_arguments)]
pub(super) fn fit_joint_complex_lm(
    freqs_omega: &[f64],
    s_vals: &[Complex64],
    h_meas: &[Complex64],
    targets: &[Complex64],
    weights: &[f64],
    bar_oms: &[f64],
    bar_s: &[Complex64],
    boost_cap_lin: f64,
    p_init: &[f64; 22],
    max_iters: usize,
) -> ([f64; 22], f64) {
    let eval_cn = |pv: &[f64; 22], need_normal: bool| -> (f64, [f64; 22 * 22], [f64; 22]) {
        let model = unpack_full_model(pv);
        let mut cost = 0.0_f64;
        let mut jtj = [0.0_f64; 22 * 22];
        let mut jtr = [0.0_f64; 22];
        for ((((&om, &s), &hm), &t), &w) in freqs_omega
            .iter()
            .zip(s_vals)
            .zip(h_meas)
            .zip(targets)
            .zip(weights)
        {
            let (h, dh) = eval_full_and_jac(&model, om, s);
            let e = hm.cmul(c_sub(h, t));
            cost += w * e.norm_sqr();
            if need_normal {
                let mut de = [Complex64::default(); 22];
                for (dst, &d) in de.iter_mut().zip(&dh) {
                    *dst = hm.cmul(d);
                }
                for i in 0..22 {
                    let (dri, dii) = (de[i].re, de[i].im);
                    jtr[i] += w * (dri * e.re + dii * e.im);
                    for j in i..22 {
                        jtj[i * 22 + j] += w * (dri * de[j].re + dii * de[j].im);
                    }
                }
            }
        }
        let bw = 40.0_f64;
        for (&om, &s) in bar_oms.iter().zip(bar_s) {
            let (h, dh) = eval_full_and_jac(&model, om, s);
            let mag = h.abs();
            if mag > boost_cap_lin {
                let ex = mag - boost_cap_lin;
                cost += bw * ex * ex;
                if need_normal {
                    let inv_m = 1.0 / mag.max(1.0e-12);
                    let mut grad = [0.0_f64; 22];
                    for (dst, &d) in grad.iter_mut().zip(&dh) {
                        *dst = (h.re * d.re + h.im * d.im) * inv_m;
                    }
                    for i in 0..22 {
                        jtr[i] += bw * grad[i] * ex;
                        for j in i..22 {
                            jtj[i * 22 + j] += bw * grad[i] * grad[j];
                        }
                    }
                }
            }
        }
        if need_normal {
            for i in 0..22 {
                for j in 0..i {
                    jtj[i * 22 + j] = jtj[j * 22 + i];
                }
            }
        }
        (cost, jtj, jtr)
    };

    let mut p = *p_init;
    let mut lam = 1.0e-2_f64;
    let mut cost = eval_cn(&p, false).0;
    for _ in 0..max_iters {
        let (c_cur, jtj, jtr) = eval_cn(&p, true);
        cost = c_cur;
        let rhs: Vec<f64> = jtr.iter().map(|&v| -v).collect();
        let mut accepted = false;
        for _ in 0..12 {
            let mut a = jtj.to_vec();
            for i in 0..22 {
                let diag = a[i * 22 + i];
                a[i * 22 + i] += lam * diag.max(1.0e-4) + 1.0e-10;
            }
            if let Some(step) = solve_linear_system(&a, &rhs, 22) {
                let max_abs = step.iter().fold(0.0_f64, |m, &v| m.max(v.abs()));
                let scale = if max_abs > 1.2 { 1.2 / max_abs } else { 1.0 };
                let mut p_new = p;
                for i in 0..22 {
                    p_new[i] += step[i] * scale;
                }
                let (c_new, _, _) = eval_cn(&p_new, false);
                if c_new < cost {
                    p = p_new;
                    cost = c_new;
                    lam = (lam * 0.35).max(1.0e-11);
                    accepted = true;
                    break;
                }
            }
            lam = (lam * 5.0).min(1.0e9);
        }
        if !accepted || cost < 1.0e-13 {
            break;
        }
    }
    (p, cost)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_analytical_jacobian_matches_central_finite_difference() {
        let mut p = [0.0_f64; 22];
        for m in 0..4 {
            let base = -4.0 + 2.0 * (m as f64);
            p[4 * m] = base;
            p[4 * m + 1] = 0.25;
            p[4 * m + 2] = base + 0.35;
            p[4 * m + 3] = 0.45;
        }
        p[16] = -3.0;
        p[17] = 0.2;
        p[18] = 0.8;
        p[19] = 0.4;
        p[20] = -0.15;
        p[21] = -0.62;

        let omega = 0.85_f64;
        let s = Complex64::new(0.0, (0.5 * omega).tan());
        let model = unpack_full_model(&p);
        let (h0, dh) = eval_full_and_jac(&model, omega, s);

        let (mp_bqs, ap_bqs) = model.to_biquads();
        assert!(mp_bqs.iter().all(CalibrationBiquad::is_stable));
        assert!(ap_bqs.iter().all(CalibrationBiquad::is_allpass));

        let eps = 1.0e-6;
        for j in 0..22 {
            let mut pp = p;
            let mut pm = p;
            pp[j] += eps;
            pm[j] -= eps;
            let (hp, _) = eval_full_and_jac(&unpack_full_model(&pp), omega, s);
            let (hm, _) = eval_full_and_jac(&unpack_full_model(&pm), omega, s);
            let fd = c_scale(c_sub(hp, hm), 0.5 / eps);
            let rel_err = c_sub(dh[j], fd).abs() / (dh[j].abs().max(h0.abs()) + 1.0e-12);
            assert!(
                rel_err < 1.0e-6,
                "param {j} analytical Jacobian mismatch: rel_err={rel_err:.3e}"
            );
        }
        assert!(solve_linear_system(&[0.0], &[1.0], 1).is_none());
        assert!(solve_linear_system(&[], &[], 0).is_none());
    }
}
