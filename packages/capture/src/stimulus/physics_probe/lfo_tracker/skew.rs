#![forbid(unsafe_code)]
//! Joint `[1, cos(wt), sin(wt), cos(2wt), sin(2wt)]` OLS complex-phasor skew estimator
//! (`lfo_tracker::skew`).

use core::f64::consts::TAU;

use super::super::super::fft::Complex64;
use super::observables::SR_DECIM_HZ;

const MAX_SKEW_MAG: f64 = 0.95;
const MIN_SECOND_HARMONIC_RATIO: f64 = 0.12;

const _: () = assert!(MAX_SKEW_MAG <= 1.0 && MIN_SECOND_HARMONIC_RATIO > 0.05);

#[inline]
fn cmul(a: Complex64, b: Complex64) -> Complex64 {
    Complex64::new(a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re)
}

fn solve_5x5(mut a: [[f64; 5]; 5], mut b: [f64; 5]) -> Option<[f64; 5]> {
    for c in 0..5 {
        let piv = (c..5).max_by(|&r1, &r2| a[r1][c].abs().total_cmp(&a[r2][c].abs()))?;
        if a[piv][c].abs() <= 1.0e-12 {
            return None;
        }
        a.swap(c, piv);
        b.swap(c, piv);
        for r in (c + 1)..5 {
            let f = a[r][c] / a[c][c];
            (c..5).for_each(|k| a[r][k] -= f * a[c][k]);
            b[r] -= f * b[c];
        }
    }
    let mut x = [0.0_f64; 5];
    for i in (0..5).rev() {
        x[i] = (b[i] - (i + 1..5).map(|k| a[i][k] * x[k]).sum::<f64>()) / a[i][i];
    }
    Some(x)
}

fn two_freq_hann_ols(values: &[f64], f1_hz: f64, f2_hz: f64) -> Option<[f64; 5]> {
    let n = values.len();
    if n < 16 {
        return None;
    }
    let (nf, w1, w2) = (
        (n - 1).max(1) as f64,
        TAU * f1_hz / SR_DECIM_HZ,
        TAU * f2_hz / SR_DECIM_HZ,
    );
    let (mut ata, mut aty) = ([[0.0_f64; 5]; 5], [0.0_f64; 5]);
    for (i, &y) in values.iter().enumerate() {
        let t = i as f64;
        let w = 0.5 - 0.5 * (TAU * t / nf).cos();
        let ((s2, c2), (s1, c1)) = ((w2 * t).sin_cos(), (w1 * t).sin_cos());
        let row = [1.0, c1, s1, c2, s2];
        for r in 0..5 {
            aty[r] += w * row[r] * y;
            (0..5).for_each(|c| ata[r][c] += w * row[r] * row[c]);
        }
    }
    (0..5).for_each(|r| ata[r][r] += 1.0e-9);
    solve_5x5(ata, aty)
}

fn unwrap_log_am(values: &[f64]) -> Vec<f64> {
    let raw: Vec<f64> = values
        .iter()
        .map(|&v| (0.5 * v.clamp(-8.0, 8.0)).exp())
        .collect();
    let mean = raw.iter().sum::<f64>() / (raw.len().max(1) as f64);
    raw.into_iter().map(|v| v - mean).collect()
}

/// Estimates signed Chebyshev-2 / quadrature `2f` skew `[-0.95, 0.95]`, unwrapping `O1` log-AM.
#[must_use]
pub(super) fn estimate_skew_from_stream(values: &[f64], is_log_am: bool, freq_hz: f64) -> f64 {
    let f2 = 2.0 * freq_hz;
    if f2 > 24.0 || values.len() < 48 {
        return 0.0;
    }
    let unw = is_log_am.then(|| unwrap_log_am(values));
    let Some(x) = two_freq_hann_ols(unw.as_deref().unwrap_or(values), freq_hz, f2) else {
        return 0.0;
    };
    let (z1, z2) = (Complex64::new(x[1], -x[2]), Complex64::new(x[3], -x[4]));
    let (n1, n2) = (z1.norm_sqr().sqrt(), z2.norm_sqr().sqrt());
    if n1 <= 1.0e-12 || n2 < MIN_SECOND_HARMONIC_RATIO * n1 {
        return 0.0;
    }
    let u1 = Complex64::new(z1.re / n1, z1.im / n1);
    let b = cmul(cmul(u1, u1), Complex64::new(z2.re / n2, -z2.im / n2));
    let s = if b.re.abs() >= b.im.abs() {
        b.re
    } else {
        -b.im
    };
    s.signum() * (n2 / n1).clamp(0.0, MAX_SKEW_MAG)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_skew_signs_cos_and_sin_plus_minus() {
        for &(beta, is_sin) in &[(0.72, false), (-0.72, true), (-0.72, false), (0.72, true)] {
            let f = if is_sin { f64::sin } else { f64::cos };
            let raw: Vec<f64> = (0..5_684)
                .map(|i| {
                    let p = TAU * 1.65 * (i as f64) / SR_DECIM_HZ + 1.3;
                    2.0 * (1.0 + 0.30 * (f(p) + beta * f(2.0 * p))).ln()
                })
                .collect();
            let est = estimate_skew_from_stream(&raw, true, 1.65);
            assert!(
                (est - beta).abs() < 0.18 && est * beta > 0.0,
                "beta={beta} is_sin={is_sin} est={est}"
            );
        }
        assert_eq!(estimate_skew_from_stream(&[0.0; 16], false, 1.0), 0.0);
        assert_eq!(estimate_skew_from_stream(&[0.0; 100], false, 15.0), 0.0);
    }
}
