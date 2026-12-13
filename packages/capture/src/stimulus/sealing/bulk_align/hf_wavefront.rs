#![forbid(unsafe_code)]
//! Asymptotic high-frequency (`10.0..19.5 kHz`) signed Fourier phase-delay upper-bound preventing
//! low/mid minimum-phase pole group delay from pulling sub-sample bulk alignment past the true
//! converter / transport arrival time (`stimulus::sealing::bulk_align::hf_wavefront`).
//!
//! Canonical References:
//! - `docs/specs/training/capture_and_alignment.md`
//!   (`ref[train.capture.alignment.multi-regime]`, `ref[train.capture.invariants]`)

use core::f64::consts::{PI, TAU};

use crate::CANONICAL_TRAINER_SAMPLE_RATE_HZ;
use crate::align::realign_fractional_kaiser64;
use crate::stimulus::fft::{Complex64, fft_radix2_in_place};

/// Minimum broadband linear coherence required before applying the asymptotic HF phase-delay
/// upper-bound.
const MIN_BROADBAND_COHERENCE_FOR_HF_BOUND: f64 = 0.80;

/// Minimum signed Cauchy–Schwarz cross-spectral coherence across `[10.0, 19.5] kHz` confirming
/// phase-locked linear high-frequency transmission rather than distortion harmonics or stopband noise.
const MIN_HF_FOURIER_COHERENCE: f64 = 0.85;

/// Minimum normalized `[10.0, 19.5] kHz` power transmission ratio $(E_{y,\text{HF}}/E_y) /
/// (E_{u,\text{HF}}/E_u)$ confirming an active upper-octave passband.
const MIN_HF_PASSBAND_POWER_RATIO: f64 = 5.0e-3;

/// Maximum group-delay over-shift (`samples`) corrected by the continuous sub-sample HF wavefront
/// upper-bound (dispersive lags `> 3.5` samples are handled by `DispersiveAllPass`).
const MAX_SUBSAMPLE_DISPERSION_CLAMP_SAMPLES: f64 = 3.5;

const _: () = {
    assert!(
        MIN_BROADBAND_COHERENCE_FOR_HF_BOUND >= 0.50 && MIN_BROADBAND_COHERENCE_FOR_HF_BOUND < 1.0
    );
    assert!(MIN_HF_FOURIER_COHERENCE >= 0.75 && MIN_HF_FOURIER_COHERENCE < 1.0);
    assert!(MIN_HF_PASSBAND_POWER_RATIO > 0.0 && MIN_HF_PASSBAND_POWER_RATIO < 0.1);
    assert!(MAX_SUBSAMPLE_DISPERSION_CLAMP_SAMPLES >= 1.0);
};

/// Clamps `candidate_lag` from above to the signed `[10.0, 19.5] kHz` Fourier phase-delay arrival
/// time $\tau_{\text{HF}} = \text{candidate\_lag} - \epsilon^*$ whenever both broadband and upper
/// audio octaves are linearly phase-coherent (`lin_coh >= 0.80`, `hf_coh >= 0.85`).
///
/// By Bode's minimum-phase causality relation, low- and mid-frequency causal poles contribute
/// strictly non-negative group delay $\tau_g(\omega) \ge 0$ while vanishing at high frequencies.
/// Evaluating inside `[10.0, 19.5] kHz` stays strictly inside Kaiser-64's flat passband (`0.000 dB`
/// roll-off, zero Nyquist sign ambiguity), leaving pure fractional delays (`37.25`, `37.38`)
/// untouched to `< 1e-4` samples while preventing cabinet resonances from over-shifting the direct
/// wavefront and integer room reflections into acausal negative time ($t < 0$).
#[must_use]
pub(crate) fn clamp_lag_to_coherent_hf_wavefront(
    dry_48k: &[f32],
    wet_48k: &[f32],
    candidate_lag: f64,
    polarity_inverted: bool,
    linear_coherence: f64,
    clock_drift_ppm: f64,
) -> f64 {
    let n = dry_48k.len().min(wet_48k.len());
    if !candidate_lag.is_finite()
        || candidate_lag <= 0.0
        || linear_coherence < MIN_BROADBAND_COHERENCE_FOR_HF_BOUND
        || n < 2_048
    {
        return candidate_lag;
    }

    let first_act = dry_48k[..n]
        .iter()
        .position(|&x| x.abs() >= 1.0e-3)
        .unwrap_or(0);
    let max_shift = (candidate_lag.ceil().max(0.0) as usize) + 64;
    let avail = n.saturating_sub(first_act + max_shift + 64);
    let n_fft = if avail >= 16_384 {
        16_384
    } else if avail >= 8_192 {
        8_192
    } else if avail >= 4_096 {
        4_096
    } else if avail >= 2_048 {
        2_048
    } else {
        return candidate_lag;
    };

    let guard = 64_usize;
    let wet_slice_end = (first_act + guard + n_fft + max_shift + guard).min(n);
    let aligned_wet = realign_fractional_kaiser64(
        &wet_48k[first_act..wet_slice_end],
        candidate_lag,
        if clock_drift_ppm.is_finite() {
            clock_drift_ppm
        } else {
            0.0
        },
        polarity_inverted,
    );
    if aligned_wet.len() < guard + n_fft {
        return candidate_lag;
    }
    let dry_seg = &dry_48k[first_act + guard..first_act + guard + n_fft];
    let wet_seg = &aligned_wet[guard..guard + n_fft];

    let mut u_fft = vec![Complex64::default(); n_fft];
    let mut y_fft = vec![Complex64::default(); n_fft];
    let inv_n = 1.0 / (n_fft as f64);
    for i in 0..n_fft {
        let win = 0.5 * (1.0 - (TAU * (i as f64) * inv_n).cos());
        u_fft[i] = Complex64::new(f64::from(dry_seg[i]) * win, 0.0);
        y_fft[i] = Complex64::new(f64::from(wet_seg[i]) * win, 0.0);
    }
    fft_radix2_in_place(&mut u_fft, false);
    fft_radix2_in_place(&mut y_fft, false);

    let sr = f64::from(CANONICAL_TRAINER_SAMPLE_RATE_HZ);
    let df = sr / (n_fft as f64);
    let half = n_fft / 2;
    let k_lo = ((10_000.0 / df).ceil() as usize).max(1);
    let k_hi = ((19_500.0 / df).floor() as usize).min(half.saturating_sub(2));
    if k_hi <= k_lo + 32 {
        return candidate_lag;
    }

    let (mut tot_u_e, mut tot_y_e, mut hf_u_max) = (0.0_f64, 0.0_f64, 0.0_f64);
    for k in 1..half {
        tot_u_e += u_fft[k].norm_sqr();
        tot_y_e += y_fft[k].norm_sqr();
        if (k_lo..=k_hi).contains(&k) {
            hf_u_max = hf_u_max.max(u_fft[k].norm_sqr());
        }
    }
    if tot_u_e <= 1.0e-18 || tot_y_e <= 1.0e-18 || hf_u_max <= 1.0e-18 {
        return candidate_lag;
    }

    let u_floor = 1.0e-3 * hf_u_max;
    let mut bins: Vec<(f64, f64, f64)> = Vec::with_capacity(k_hi - k_lo + 1);
    let (mut hf_u_e, mut hf_y_e) = (0.0_f64, 0.0_f64);
    for k in k_lo..=k_hi {
        let pu = u_fft[k].norm_sqr();
        if pu < u_floor {
            continue;
        }
        let py = y_fft[k].norm_sqr();
        hf_u_e += pu;
        hf_y_e += py;
        let omega = TAU * (k as f64) * inv_n;
        let c_re = y_fft[k].re * u_fft[k].re + y_fft[k].im * u_fft[k].im;
        let c_im = y_fft[k].im * u_fft[k].re - y_fft[k].re * u_fft[k].im;
        bins.push((omega, c_re, c_im));
    }
    if bins.len() < 32 || hf_u_e <= 1.0e-18 || hf_y_e <= 1.0e-18 {
        return candidate_lag;
    }
    let hf_ratio = (hf_y_e / tot_y_e) / (hf_u_e / tot_u_e);
    if !hf_ratio.is_finite() || hf_ratio < MIN_HF_PASSBAND_POWER_RATIO {
        return candidate_lag;
    }

    let norm_den = (hf_u_e * hf_y_e).sqrt();
    let eval_coh = |eps: f64| -> f64 {
        let mut acc = 0.0_f64;
        for &(w, cr, ci) in &bins {
            let (s, c) = (w * eps).sin_cos();
            acc += cr * c + ci * s;
        }
        acc / norm_den
    };

    let eps_max = MAX_SUBSAMPLE_DISPERSION_CLAMP_SAMPLES.min(candidate_lag);
    let mut best_grid_eps = 0.0_f64;
    let mut best_grid_coh = eval_coh(0.0);
    let n_grid = (((eps_max + 0.5) / 0.05).ceil() as usize).max(8);
    for g in 0..=n_grid {
        let eps = -0.5 + (eps_max + 0.5) * ((g as f64) / (n_grid as f64));
        let coh = eval_coh(eps);
        if coh > best_grid_coh {
            best_grid_coh = coh;
            best_grid_eps = eps;
        }
    }

    let mut a = (best_grid_eps - 0.08).max(-0.5);
    let mut b = (best_grid_eps + 0.08).min(eps_max).max(a);
    const INV_PHI: f64 = 1.0 / core::f64::consts::GOLDEN_RATIO;
    const INV_PHI2: f64 = 1.0 - INV_PHI;
    let mut c = a + INV_PHI2 * (b - a);
    let mut d = a + INV_PHI * (b - a);
    let mut fc = eval_coh(c);
    let mut fd = eval_coh(d);
    for _ in 0..24 {
        if fc >= fd {
            b = d;
            d = c;
            fd = fc;
            c = a + INV_PHI2 * (b - a);
            fc = eval_coh(c);
        } else {
            a = c;
            c = d;
            fc = fd;
            d = a + INV_PHI * (b - a);
            fd = eval_coh(d);
        }
    }
    let eps_star = 0.5 * (a + b);
    let hf_coh = fc.max(fd);
    if hf_coh >= MIN_HF_FOURIER_COHERENCE
        && eps_star > 1.0e-3
        && eps_star <= MAX_SUBSAMPLE_DISPERSION_CLAMP_SAMPLES + PI * 1.0e-6
    {
        (candidate_lag - eps_star).max(0.0)
    } else {
        candidate_lag
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn prng_broadband(n: usize) -> Vec<f32> {
        let mut s = 0x9E37_79B9_7F4A_7C15_u64;
        (0..n)
            .map(|_| {
                s = s
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                let u = ((s >> 11) as f64) / ((1_u64 << 53) as f64);
                (0.45 * (2.0 * u - 1.0)) as f32
            })
            .collect()
    }

    #[test]
    fn test_hf_wavefront_clamps_cabinet_group_delay_without_perturbing_fractional_delay() {
        let dry = prng_broadband(20_480);

        // 1. Exact 37.0-sample transport + causal cabinet modes (55..4450 Hz) + room reflections:
        //    broadband correlation pulls lag to ~37.06, while HF Fourier phase delay recovers 37.000.
        let radii = [0.9940_f64, 0.9760, 0.9560, 0.9400, 0.9240, 0.9040];
        let freqs = [55.0_f64, 140.0, 1_250.0, 2_150.0, 3_300.0, 4_450.0];
        let weights = [0.35_f64, 0.20, 0.28, -0.18, 0.22, -0.15];
        let mut mre = [0.0_f64; 6];
        let mut mim = [0.0_f64; 6];
        let mut cab = vec![0.0_f32; dry.len()];
        for i in 0..dry.len() {
            let u = if i >= 37 { f64::from(dry[i - 37]) } else { 0.0 };
            let mut acc = 0.20 * u;
            for m in 0..6 {
                let (s, c) = (2.0 * PI * freqs[m] / 48_000.0).sin_cos();
                let r = radii[m];
                let nr = r * (c * mre[m] - s * mim[m]) + u;
                let ni = r * (s * mre[m] + c * mim[m]);
                mre[m] = nr;
                mim[m] = ni;
                acc += weights[m] * (1.0 - r) * nr;
            }
            let er1 = if i >= 89 {
                0.24 * f64::from(cab[i - 89])
            } else {
                0.0
            };
            let er2 = if i >= 233 {
                -0.14 * f64::from(cab[i - 233])
            } else {
                0.0
            };
            cab[i] = (acc + er1 + er2) as f32;
        }
        let clamped_cab = clamp_lag_to_coherent_hf_wavefront(&dry, &cab, 37.062, false, 0.95, 0.0);
        assert!(
            (clamped_cab - 37.0).abs() < 0.012,
            "expected HF wavefront clamp near 37.000 on 37-sample transport + cabinet, got {clamped_cab:.5}"
        );

        // 2. Pure fractional transport delays 37.25 and 37.38 (normal & inverted polarity):
        //    preserved to < 0.002 samples!
        let wet_frac = realign_fractional_kaiser64(&dry, -37.25, 0.0, false);
        let clamped_frac =
            clamp_lag_to_coherent_hf_wavefront(&dry, &wet_frac, 37.25, false, 0.99, 0.0);
        assert!(
            (clamped_frac - 37.25).abs() < 0.002,
            "expected pure fractional delay 37.25 preserved, got {clamped_frac:.5}"
        );
        let wet_inv = realign_fractional_kaiser64(&dry, -37.38, 0.0, true);
        let clamped_inv =
            clamp_lag_to_coherent_hf_wavefront(&dry, &wet_inv, 37.38, true, 0.99, 0.0);
        assert!(
            (clamped_inv - 37.38).abs() < 0.002,
            "expected inverted pure fractional delay 37.38 preserved, got {clamped_inv:.5}"
        );
    }
}
