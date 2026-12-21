#![forbid(unsafe_code)]
#![warn(missing_docs, missing_debug_implementations)]
//! Unwrapped excess-phase estimation and Lang–Laakso iterative weighted least-squares order-2
//! allpass initializer for complex loopback deconvolution (`align::calibration::loopback_inverse::allpass_init`).

use std::f64::consts::{PI, TAU};

use super::solver::solve_linear_system;

/// Unwraps a slice of principal-branch phase angles in radians (`(-pi, pi]`).
#[must_use]
pub(super) fn unwrap_phase_slice(raw: &[f64]) -> Vec<f64> {
    if raw.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(raw.len());
    out.push(raw[0]);
    for &ph in &raw[1..] {
        let prev = *out.last().unwrap();
        let mut delta = ph - prev;
        while delta > PI {
            delta -= TAU;
        }
        while delta <= -PI {
            delta += TAU;
        }
        out.push(prev + delta);
    }
    out
}

/// Estimates negative midband phase slope (`-d(phi)/d(omega)`) across `[300 Hz, min(3 kHz, 0.3*fs)]`
/// as an initial signed fractional delay refinement `extra_delay_samples`.
#[must_use]
pub(super) fn estimate_midband_delay_samples(
    freqs_omega: &[f64],
    unwrapped_phase: &[f64],
    sample_rate_hz: f64,
) -> f64 {
    let f_hi_mid = (0.30 * sample_rate_hz).min(3_000.0);
    let mut sx = 0.0_f64;
    let mut sy = 0.0_f64;
    let mut sxx = 0.0_f64;
    let mut sxy = 0.0_f64;
    let mut cnt = 0.0_f64;
    for (&om, &ph) in freqs_omega.iter().zip(unwrapped_phase) {
        let f_hz = om * sample_rate_hz / TAU;
        if (300.0..=f_hi_mid).contains(&f_hz) {
            sx += om;
            sy += ph;
            sxx += om * om;
            sxy += om * ph;
            cnt += 1.0;
        }
    }
    let denom = cnt * sxx - sx * sx;
    if cnt >= 2.0 && denom > 1.0e-12 {
        (-(cnt * sxy - sx * sy) / denom).clamp(-24.0, 24.0)
    } else {
        0.0
    }
}

/// Fits a strictly stable order-2 causal allpass denominator `1 + a1 z^-1 + a2 z^-2` to unwrapped
/// target phase `target_phase` via Lang–Laakso iterative weighted least squares, returning exact
/// bilinear parameters `(w1, w0)` of `(s^2 - w1 s + w0) / (s^2 + w1 s + w0)`.
#[must_use]
pub(super) fn fit_allpass_order2_bilinear(
    freqs_omega: &[f64],
    target_phase: &[f64],
    weights: &[f64],
) -> Option<(f64, f64)> {
    if freqs_omega.len() < 4
        || freqs_omega.len() != target_phase.len()
        || freqs_omega.len() != weights.len()
    {
        return None;
    }
    let mut d = [0.0_f64; 2];
    for _iter in 0..6 {
        let mut ata = [0.0_f64; 4];
        let mut atb = [0.0_f64; 2];
        for ((&om, &phi), &w_base) in freqs_omega.iter().zip(target_phase).zip(weights) {
            let dr = 1.0 + d[0] * om.cos() + d[1] * (2.0 * om).cos();
            let di = -d[0] * om.sin() - d[1] * (2.0 * om).sin();
            let w = w_base / (dr * dr + di * di).max(1.0e-4);
            let beta = -0.5 * (2.0 * om + phi);
            let r0 = (om + beta).sin();
            let r1 = (2.0 * om + beta).sin();
            let rhs = -beta.sin();
            ata[0] += w * r0 * r0;
            ata[1] += w * r0 * r1;
            ata[3] += w * r1 * r1;
            atb[0] += w * r0 * rhs;
            atb[1] += w * r1 * rhs;
        }
        ata[2] = ata[1];
        let sol = solve_linear_system(&ata, &atb, 2)?;
        d[0] = sol[0];
        d[1] = sol[1];
    }
    let (a1, a2) = (d[0], d[1]);
    if !a1.is_finite() || !a2.is_finite() || a2.abs() >= 0.996 || a1.abs() >= 1.0 + a2 - 1.0e-4 {
        return None;
    }
    let denom = (1.0 - a1 + a2).max(1.0e-12);
    let w0 = (1.0 + a1 + a2) / denom;
    let w1 = 2.0 * (1.0 - a2) / denom;
    if w0.is_finite() && w1.is_finite() && w0 > 1.0e-9 && w1 > 1.0e-9 {
        Some((w1, w0))
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::proj::schema::CalibrationBiquad;

    #[test]
    fn test_lang_laakso_recovers_exact_second_order_allpass_and_midband_delay() {
        let sr = 48_000.0_f64;
        let true_ap = CalibrationBiquad {
            b0: 0.55,
            b1: -0.90,
            b2: 1.0,
            a1: -0.90,
            a2: 0.55,
        };
        let mut oms = Vec::with_capacity(128);
        let mut raw_ph = Vec::with_capacity(128);
        let mut ws = Vec::with_capacity(128);
        for i in 0..128 {
            let f = 25.0 * ((20_000.0_f64 / 25.0).ln() * (i as f64) / 127.0).exp();
            let om = TAU * f / sr;
            let (re, im) = true_ap.eval_freq(om);
            oms.push(om);
            raw_ph.push(im.atan2(re));
            ws.push(1.0);
        }
        let unw = unwrap_phase_slice(&raw_ph);
        let (w1, w0) = fit_allpass_order2_bilinear(&oms, &unw, &ws).unwrap();
        let a0 = 1.0 + w1 + w0;
        let a1_hat = 2.0 * (w0 - 1.0) / a0;
        let a2_hat = (1.0 - w1 + w0) / a0;
        assert!((a1_hat - true_ap.a1).abs() < 1.0e-5, "a1_hat={a1_hat}");
        assert!((a2_hat - true_ap.a2).abs() < 1.0e-5, "a2_hat={a2_hat}");

        // Pure linear phase slope phi = +1.75 * omega -> estimated delay refinement = -1.75
        let lin_ph: Vec<f64> = oms.iter().map(|&om| 1.75 * om).collect();
        let d_hat = estimate_midband_delay_samples(&oms, &lin_ph, sr);
        assert!((d_hat + 1.75).abs() < 1.0e-9, "d_hat={d_hat}");
        assert!(unwrap_phase_slice(&[]).is_empty());
        assert!(fit_allpass_order2_bilinear(&[0.1], &[0.0], &[1.0]).is_none());
    }
}
