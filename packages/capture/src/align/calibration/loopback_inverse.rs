#![forbid(unsafe_code)]
#![warn(missing_docs, missing_debug_implementations)]
//! Complex Interface Loopback Inverse Filter Fitter (`align::calibration::loopback_inverse`):
//! fits `4` minimum-phase + `2` time-reversed allpass biquads stabilized by a `-24 dB` Wiener
//! regularization floor with unconditionally stable poles (`|p| < 1`) directly to the `0.5 s`
//! Phase-0 `CALB` log chirp (`25 Hz..min(20 kHz, 0.45 * fs)`).
//!
//! Canonical Reference: `docs/specs/training/capture_and_alignment.md`
//! (`ref[train.capture.calib.loopback]`).

mod allpass_init;
mod solver;

use std::f64::consts::{PI, TAU};

use crate::proj::schema::LoopbackInverseFilter;
use crate::stimulus::fft::{Complex64, rfft_bins};

use self::allpass_init::{
    estimate_midband_delay_samples, fit_allpass_order2_bilinear, unwrap_phase_slice,
};
use self::solver::{
    c_conj, c_div, c_scale, c_sub, eval_min_phase_and_dlog, fit_joint_complex_lm,
    fit_min_phase_magnitude_lm, unpack_full_model, unpack_min_phase,
};

/// Canonical `-24.0 dB` Wiener regularization floor for complex loopback deconvolution.
pub const CALB_WIENER_FLOOR_DB: f64 = -24.0;

const fn const_exp_neg(x: f64) -> f64 {
    let mut sum = 1.0_f64;
    let mut term = 1.0_f64;
    let mut k = 1_usize;
    while k <= 24 {
        term = -term * x / (k as f64);
        sum += term;
        k += 1;
    }
    sum
}

/// Exact compile-time `10^(-24/20) = 0.1 * exp(-0.2 * ln(10))` amplitude floor (`-24.0 dB`).
const WIENER_FLOOR_LIN: f64 = 0.1 * const_exp_neg(0.2 * core::f64::consts::LN_10);
/// Maximum allowed inverse filter magnitude boost (`+24.0 dB` = `1 / WIENER_FLOOR_LIN`).
const MAX_INVERSE_BOOST_LIN: f64 = 1.0 / WIENER_FLOOR_LIN;
/// Lower `CALB` chirp evaluation edge in Hz (`25 Hz`).
const CALB_BAND_LO_HZ: f64 = 25.0;

const _: () = assert!(WIENER_FLOOR_LIN > 0.063_095_7 && WIENER_FLOOR_LIN < 0.063_095_8);
const _: () = assert!(MAX_INVERSE_BOOST_LIN > 15.848 && MAX_INVERSE_BOOST_LIN < 15.850);

/// Measures active-band (`25 Hz..min(20 kHz, 0.45 * fs)`) complex loopback null error in dB
/// (`10 * log10(sum_k |Y_deconv[k] - X[k]|^2 / sum_k |X[k]|^2)` via Parseval's theorem), falling
/// back to full-buffer time-domain energy ratio when `dry.len() < 256`.
#[must_use]
pub fn measure_loopback_null_db(dry: &[f32], deconv: &[f32], sample_rate_hz: u32) -> f64 {
    let n = dry.len().min(deconv.len());
    if n == 0 {
        return 0.0;
    }
    if n < 256 {
        let mut e_sig = 0.0_f64;
        let mut e_err = 0.0_f64;
        for (&d, &y) in dry[..n].iter().zip(&deconv[..n]) {
            let df = f64::from(d);
            let yf = if y.is_finite() { f64::from(y) } else { 0.0 };
            e_sig += df * df;
            let diff = yf - df;
            e_err += diff * diff;
        }
        if e_sig <= 1.0e-18 {
            return 0.0;
        }
        return (10.0 * (e_err / e_sig).max(1.0e-16).log10()).clamp(-160.0, 40.0);
    }

    let sr = f64::from(sample_rate_hz.clamp(8_000, 384_000));
    let n_fft = n.max(2_048).next_power_of_two();
    let mut dry_pad = vec![0.0_f32; n_fft];
    let mut err_pad = vec![0.0_f32; n_fft];
    for i in 0..n {
        let d = if dry[i].is_finite() { dry[i] } else { 0.0 };
        let y = if deconv[i].is_finite() {
            deconv[i]
        } else {
            0.0
        };
        dry_pad[i] = d;
        err_pad[i] = y - d;
    }
    let x_spec = rfft_bins(&dry_pad);
    let e_spec = rfft_bins(&err_pad);
    let df = sr / (n_fft as f64);
    let f_hi = (0.45 * sr).clamp(300.0, 20_000.0);
    let k_lo = ((CALB_BAND_LO_HZ / df).ceil() as usize).max(1);
    let k_hi = ((f_hi / df).floor() as usize).min(x_spec.len().saturating_sub(1));
    let mut e_sig = 0.0_f64;
    let mut e_err = 0.0_f64;
    for k in k_lo..=k_hi {
        e_sig += x_spec[k].norm_sqr();
        e_err += e_spec[k].norm_sqr();
    }
    if e_sig <= 1.0e-18 {
        return 0.0;
    }
    (10.0 * (e_err / e_sig).max(1.0e-16).log10()).clamp(-160.0, 40.0)
}

fn build_barrier_grid(sr_hz: f64, f_hi_hz: f64) -> (Vec<f64>, Vec<Complex64>) {
    let mut bar_oms = Vec::with_capacity(26);
    bar_oms.push(0.0_f64);
    for &f_sub in &[0.5_f64, 1.5, 3.0, 6.0, 10.0, 15.0, 20.0] {
        bar_oms.push(TAU * f_sub / sr_hz);
    }
    let f_nyq_top = 0.4995 * sr_hz;
    if f_nyq_top > f_hi_hz {
        for k in 1..=16 {
            let f = f_hi_hz + (k as f64) * (f_nyq_top - f_hi_hz) / 16.0;
            bar_oms.push(TAU * f / sr_hz);
        }
    }
    bar_oms.push(0.9995 * PI);
    let bar_s = bar_oms
        .iter()
        .map(|&om| Complex64::new(0.0, (0.5 * om).tan()))
        .collect();
    (bar_oms, bar_s)
}

fn build_joint_seed(p17: &[f64; 17], ap0: (f64, f64), ap1: (f64, f64), delay: f64) -> [f64; 22] {
    let mut p22 = [0.0_f64; 22];
    p22[..16].copy_from_slice(&p17[..16]);
    p22[16] = ap0.1.max(1.0e-8).ln();
    p22[17] = (ap0.0 / ap0.1.max(1.0e-8).sqrt()).max(1.0e-3).ln();
    p22[18] = ap1.1.max(1.0e-8).ln();
    p22[19] = (ap1.0 / ap1.1.max(1.0e-8).sqrt()).max(1.0e-3).ln();
    p22[20] = p17[16];
    p22[21] = delay;
    p22
}

/// Fits a complex interface loopback inverse filter $H_{\mathrm{CALB}}^{-1}(e^{j\omega})$
/// (`4` minimum-phase + `2` time-reversed allpass biquads, `-24 dB` Wiener floor, unconditionally
/// stable `|p| < 1`) directly to the lag-aligned `0.5 s` Phase-0 `CALB` log chirp
/// `(dry, aligned_wet)` (`ref[train.capture.calib.loopback]`).
#[must_use]
pub fn fit_loopback_inverse_filter(
    dry: &[f32],
    aligned_wet: &[f32],
    sample_rate_hz: u32,
) -> LoopbackInverseFilter {
    let sr = sample_rate_hz.clamp(8_000, 384_000);
    let sr_f = f64::from(sr);
    let n = dry.len().min(aligned_wet.len());
    if n < 256 {
        return LoopbackInverseFilter::identity(sr);
    }

    let n_fft = n.max(2_048).next_power_of_two();
    let mut dry_pad = vec![0.0_f32; n_fft];
    let mut wet_pad = vec![0.0_f32; n_fft];
    dry_pad[..n].copy_from_slice(&dry[..n]);
    wet_pad[..n].copy_from_slice(&aligned_wet[..n]);

    let x_spec = rfft_bins(&dry_pad);
    let y_spec = rfft_bins(&wet_pad);
    let df = sr_f / (n_fft as f64);
    let f_lo = CALB_BAND_LO_HZ;
    let f_hi = (0.45 * sr_f).clamp(300.0, 20_000.0);
    let k_lo = ((f_lo / df).ceil() as usize).max(2);
    let k_hi = ((f_hi / df).floor() as usize).min(x_spec.len().saturating_sub(2));
    if k_hi <= k_lo + 8 {
        return LoopbackInverseFilter::identity(sr);
    }

    let mid_hi = (0.35 * sr_f).min(4_000.0);
    let mut mid_x_pow: Vec<f64> = (k_lo..=k_hi)
        .filter_map(|k| {
            let f = (k as f64) * df;
            (200.0..=mid_hi).contains(&f).then(|| x_spec[k].norm_sqr())
        })
        .collect();
    if mid_x_pow.is_empty() {
        return LoopbackInverseFilter::identity(sr);
    }
    mid_x_pow.sort_by(f64::total_cmp);
    let med_x_pow = mid_x_pow[mid_x_pow.len() / 2];
    if med_x_pow <= 1.0e-18 {
        return LoopbackInverseFilter::identity(sr);
    }
    let min_x_pow = 1.0e-6 * med_x_pow;

    let mut mid_mags = Vec::new();
    for k in k_lo..=k_hi {
        let f = (k as f64) * df;
        if (200.0..=mid_hi).contains(&f) && x_spec[k].norm_sqr() >= min_x_pow {
            mid_mags.push(c_div(y_spec[k], x_spec[k]).abs());
        }
    }
    if mid_mags.is_empty() {
        return LoopbackInverseFilter::identity(sr);
    }
    mid_mags.sort_by(f64::total_cmp);
    let g_ref = mid_mags[mid_mags.len() / 2];
    if !g_ref.is_finite() || g_ref <= 1.0e-9 {
        return LoopbackInverseFilter::identity(sr);
    }

    const GRID_POINTS: usize = 200;
    let ln_ratio = (f_hi / f_lo).ln().max(1.0e-6);
    let mut sampled_bins = Vec::with_capacity(GRID_POINTS);
    let mut prev_k = 0_usize;
    for i in 0..GRID_POINTS {
        let frac = (i as f64) / ((GRID_POINTS - 1) as f64);
        let f = f_lo * (frac * ln_ratio).exp();
        let k = ((f / df).round() as usize).clamp(k_lo, k_hi);
        if k != prev_k && x_spec[k].norm_sqr() >= min_x_pow {
            sampled_bins.push(k);
            prev_k = k;
        }
    }
    if sampled_bins.len() < 16 {
        return LoopbackInverseFilter::identity(sr);
    }

    let mut freqs_omega = Vec::with_capacity(sampled_bins.len());
    let mut s_vals = Vec::with_capacity(sampled_bins.len());
    let mut h_meas = Vec::with_capacity(sampled_bins.len());
    let mut targets = Vec::with_capacity(sampled_bins.len());
    let mut max_dev = 0.0_f64;
    let mut max_mag_dev = 0.0_f64;

    let gamma4 = WIENER_FLOOR_LIN.powi(4);
    let gamma6 = WIENER_FLOOR_LIN.powi(6);
    for &k in &sampled_bins {
        let om = TAU * (k as f64) / (n_fft as f64);
        let hm = c_scale(c_div(y_spec[k], x_spec[k]), 1.0 / g_ref);
        max_dev = max_dev.max(c_sub(hm, Complex64::new(1.0, 0.0)).abs());
        // Smooth 6th-order `-24 dB` Wiener regularization: exact passband inversion with strict
        // `< +24 dB` inverse ceiling in converter stopbands.
        let r2 = hm.norm_sqr();
        let lam = gamma6 / (r2 * r2 + gamma4);
        let t = c_scale(c_conj(hm), 1.0 / (r2 + lam).max(1.0e-18));
        max_mag_dev = max_mag_dev.max((t.abs() - 1.0).abs());
        freqs_omega.push(om);
        s_vals.push(Complex64::new(0.0, (0.5 * om).tan()));
        h_meas.push(hm);
        targets.push(t);
    }

    if max_dev < 2.0e-4 {
        let mut flat = LoopbackInverseFilter::identity(sr);
        flat.gain = 1.0 / g_ref;
        let deconv = flat.deconvolve_aligned(aligned_wet);
        flat.loopback_null_db = measure_loopback_null_db(dry, &deconv, sr);
        return flat;
    }

    let weights = vec![1.0_f64; freqs_omega.len()];
    let (bar_oms, bar_s) = build_barrier_grid(sr_f, f_hi);
    let boost_cap = 0.985 * MAX_INVERSE_BOOST_LIN;

    // Decoupled minimum-phase magnitude pre-fit (`4` biquads + gain, immune to phase wraps).
    let init_z_hz = [
        (0.60 * f_lo).clamp(4.0, 0.48 * sr_f),
        (8.00 * f_lo).clamp(40.0, 0.48 * sr_f),
        (0.85 * f_hi).clamp(200.0, 0.48 * sr_f),
        (0.95 * f_hi).clamp(250.0, 0.48 * sr_f),
    ];
    let init_p_hz = [
        (0.25 * f_lo).clamp(2.0, 0.48 * sr_f),
        (7.20 * f_lo).clamp(36.0, 0.48 * sr_f),
        (1.05 * f_hi).min(0.47 * sr_f),
        (1.08 * f_hi).min(0.48 * sr_f),
    ];
    let mut p17 = [0.0_f64; 17];
    for m in 0..4 {
        let wz = (PI * init_z_hz[m] / sr_f).tan().max(1.0e-5);
        let wp = (PI * init_p_hz[m] / sr_f).tan().max(1.0e-5);
        p17[4 * m] = 2.0 * wz.ln();
        p17[4 * m + 1] = 1.4_f64.ln();
        p17[4 * m + 2] = 2.0 * wp.ln();
        p17[4 * m + 3] = 1.4_f64.ln();
    }
    if max_mag_dev > 5.0e-4 {
        p17 = fit_min_phase_magnitude_lm(&s_vals, &targets, &weights, &bar_s, boost_cap, &p17, 35);
    } else {
        for m in 0..4 {
            p17[4 * m + 2] = p17[4 * m];
            p17[4 * m + 3] = p17[4 * m + 1];
        }
    }

    // Residual excess phase + allpass initialization (edge seed + Lang–Laakso WLS dispersive seed).
    let mp0 = unpack_min_phase(&p17);
    let raw_res_ph: Vec<f64> = s_vals
        .iter()
        .zip(&h_meas)
        .map(|(&s, &hm)| {
            let (h_mp, _) = eval_min_phase_and_dlog(&mp0, s);
            hm.cmul(h_mp).arg()
        })
        .collect();
    let unw_res_ph = unwrap_phase_slice(&raw_res_ph);
    let d_mid = estimate_midband_delay_samples(&freqs_omega, &unw_res_ph, sr_f);

    let wl = (PI * (0.18 * f_lo).max(1.0) / sr_f).tan().max(1.0e-5);
    let wh = (PI * (0.465 * sr_f) / sr_f).tan().max(1.0e-5);
    let mut seeds = vec![build_joint_seed(
        &p17,
        (0.70 * wl, wl * wl),
        (0.80 * wh, wh * wh),
        d_mid,
    )];

    let om_last = *freqs_omega.last().unwrap_or(&PI);
    let d_ap2 = ((-2.0 * om_last - (unw_res_ph[unw_res_ph.len() - 1] - unw_res_ph[0]))
        / om_last.max(1.0e-6))
    .clamp(-24.0, 24.0);
    let ph_rem: Vec<f64> = unw_res_ph
        .iter()
        .zip(&freqs_omega)
        .map(|(&ph, &om)| ph - unw_res_ph[0] + om * d_ap2)
        .collect();
    if let Some(ap_w) = fit_allpass_order2_bilinear(&freqs_omega, &ph_rem, &weights) {
        seeds.push(build_joint_seed(&p17, ap_w, (5.0e-6, 1.0e-8), d_ap2));
    }

    // Joint 22-parameter analytical-Jacobian complex Levenberg–Marquardt refinement.
    let mut best_p = seeds[0];
    let mut best_cost = f64::INFINITY;
    for seed in &seeds {
        let (cand_p, cand_cost) = fit_joint_complex_lm(
            &freqs_omega,
            &s_vals,
            &h_meas,
            &targets,
            &weights,
            &bar_oms,
            &bar_s,
            boost_cap,
            seed,
            65,
        );
        if cand_cost < best_cost {
            best_cost = cand_cost;
            best_p = cand_p;
        }
    }

    let model = unpack_full_model(&best_p);
    let (mp_biquads, ap_biquads) = model.to_biquads();
    let mut filter = LoopbackInverseFilter {
        sample_rate_hz: sr,
        gain: (model.mp.gain / g_ref).clamp(1.0e-4, 1.0e4),
        min_phase_biquads: mp_biquads,
        allpass_biquads: ap_biquads,
        wiener_floor_db: CALB_WIENER_FLOOR_DB,
        extra_delay_samples: model.delay,
        loopback_null_db: 0.0,
    };

    let deconv = filter.deconvolve_aligned(aligned_wet);
    let fitted_null = measure_loopback_null_db(dry, &deconv, sr);
    let raw_null = measure_loopback_null_db(dry, aligned_wet, sr);
    if fitted_null <= raw_null + 0.5 && filter.validate().is_ok() {
        filter.loopback_null_db = fitted_null;
        filter
    } else {
        let mut fallback = LoopbackInverseFilter::identity(sr);
        fallback.gain = 1.0 / g_ref;
        let fb_deconv = fallback.deconvolve_aligned(aligned_wet);
        fallback.loopback_null_db = measure_loopback_null_db(dry, &fb_deconv, sr);
        fallback
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::align::calibration::{calibrate_loopback_calb, generate_calb_loopback_stimulus};
    use crate::align::realign_fractional_kaiser64;
    use crate::proj::schema::CalibrationBiquad;
    use crate::targets::CaptureBitDepth;

    fn butterworth_hpf_2nd(fc_hz: f64, sr_hz: f64) -> CalibrationBiquad {
        let k = (PI * fc_hz / sr_hz).tan();
        let k2 = k * k;
        let norm = 1.0 / (1.0 + std::f64::consts::SQRT_2 * k + k2);
        CalibrationBiquad {
            b0: norm,
            b1: -2.0 * norm,
            b2: norm,
            a1: 2.0 * (k2 - 1.0) * norm,
            a2: (1.0 - std::f64::consts::SQRT_2 * k + k2) * norm,
        }
    }

    fn butterworth_lpf_4th(fc_hz: f64, sr_hz: f64) -> [CalibrationBiquad; 2] {
        let k = (PI * fc_hz / sr_hz).tan();
        let k2 = k * k;
        let q_inv = [2.0 * (PI / 8.0).cos(), 2.0 * (3.0 * PI / 8.0).cos()];
        q_inv.map(|qi| {
            let norm = 1.0 / (1.0 + qi * k + k2);
            CalibrationBiquad {
                b0: k2 * norm,
                b1: 2.0 * k2 * norm,
                b2: k2 * norm,
                a1: 2.0 * (k2 - 1.0) * norm,
                a2: (1.0 - qi * k + k2) * norm,
            }
        })
    }

    fn apply_converter_15hz_hpf_18khz_lpf(
        dry: &[f32],
        sr_hz: f64,
        lag_samples: f64,
        gain: f64,
    ) -> Vec<f32> {
        let hpf = butterworth_hpf_2nd(15.0, sr_hz);
        let [lpf0, lpf1] = butterworth_lpf_4th(18_000.0, sr_hz);
        let mut work: Vec<f64> = dry.iter().map(|&x| f64::from(x) * gain).collect();
        hpf.process_in_place(&mut work);
        lpf0.process_in_place(&mut work);
        lpf1.process_in_place(&mut work);
        let wet_f32: Vec<f32> = work.into_iter().map(|v| v as f32).collect();
        if lag_samples.abs() > 1.0e-12 {
            realign_fractional_kaiser64(&wet_f32, -lag_samples, 0.0, false)
        } else {
            wet_f32
        }
    }

    #[test]
    fn test_h_calb_inverse_15hz_hpf_18khz_lpf_loopback_null_below_minus_50db() {
        let dry = generate_calb_loopback_stimulus(48_000).unwrap();
        let wet = apply_converter_15hz_hpf_18khz_lpf(&dry, 48_000.0, 42.37, 0.85);
        let rep = calibrate_loopback_calb(&dry, &wet, 48_000, CaptureBitDepth::Float32, -20.5, 256)
            .unwrap();
        let inv = rep.loopback_inverse;
        assert!(inv.validate().is_ok());
        assert_eq!(inv.wiener_floor_db, CALB_WIENER_FLOOR_DB);

        let aligned_wet = realign_fractional_kaiser64(
            &wet,
            rep.alignment.total_lag_samples,
            rep.alignment.clock_drift_ppm,
            rep.alignment.polarity_inverted,
        );
        let raw_null_db = measure_loopback_null_db(&dry, &aligned_wet, 48_000);
        let deconv = inv.deconvolve_aligned(&aligned_wet);
        let deconv_null_db = measure_loopback_null_db(&dry, &deconv, 48_000);
        assert!(
            raw_null_db > -20.0,
            "uncompensated converter should show significant error, got {raw_null_db:.2} dB"
        );
        assert!(
            deconv_null_db < -50.0,
            "expected < -50 dB converter loopback null, got {deconv_null_db:.2} dB (raw={raw_null_db:.2} dB, extra_d={}, gain={})",
            inv.extra_delay_samples,
            inv.gain
        );
        assert!((inv.loopback_null_db - deconv_null_db).abs() < 0.1);
        assert!(
            inv.min_phase_biquads
                .iter()
                .all(CalibrationBiquad::is_stable)
        );
        assert!(
            inv.allpass_biquads
                .iter()
                .all(CalibrationBiquad::is_allpass)
        );

        // Verify maximum inverse boost stays bounded near the +24 dB Wiener ceiling across 0..Nyquist.
        let mut max_rel_boost = 0.0_f64;
        for k in 0..=256 {
            let om = PI * (k as f64) / 256.0;
            let (re, im) = inv.eval_freq(om);
            max_rel_boost = max_rel_boost.max(re.hypot(im) * 0.85);
        }
        assert!(
            max_rel_boost <= 1.05 * MAX_INVERSE_BOOST_LIN,
            "max_rel_boost={max_rel_boost:.2} exceeded +24 dB Wiener ceiling"
        );
    }

    #[test]
    fn test_h_calb_inverse_identity_short_guard_and_allpass_disperse_converter() {
        let dry = generate_calb_loopback_stimulus(48_000).unwrap();
        let id_inv = fit_loopback_inverse_filter(&dry, &dry, 48_000);
        assert!(id_inv.is_identity());
        assert!(id_inv.loopback_null_db < -120.0);

        let short_inv = fit_loopback_inverse_filter(&[0.1; 32], &[0.1; 32], 48_000);
        assert!(short_inv.is_identity());
        assert_eq!(measure_loopback_null_db(&[], &[], 48_000), 0.0);
        assert!(measure_loopback_null_db(&[0.5; 16], &[0.5; 16], 48_000) < -120.0);

        let ap_conv = CalibrationBiquad {
            b0: 0.55,
            b1: -0.90,
            b2: 1.0,
            a1: -0.90,
            a2: 0.55,
        };
        let mut work: Vec<f64> = dry.iter().map(|&x| f64::from(x)).collect();
        ap_conv.process_in_place(&mut work);
        let wet_ap: Vec<f32> = work.into_iter().map(|v| v as f32).collect();
        let rep_ap =
            calibrate_loopback_calb(&dry, &wet_ap, 48_000, CaptureBitDepth::Float32, -20.5, 128)
                .unwrap();
        assert!(rep_ap.loopback_inverse.validate().is_ok());
        assert!(
            rep_ap.loopback_inverse.loopback_null_db < -50.0,
            "allpass converter null={:.2} dB",
            rep_ap.loopback_inverse.loopback_null_db
        );
    }
}
