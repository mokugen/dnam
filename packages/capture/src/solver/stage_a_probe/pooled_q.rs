#![forbid(unsafe_code)]
//! 100% Audio-Driven Stage A `PooledBusQ` (`Op-N[Pre]`) Probe (`REQ-1.6`, `REQ-1.9`,
//! `ADR-0030`, `ref[dsp.op-n.bitcrusher.quantizer]`, `ref[train.pipeline.physics-probe]`).
//!
//! Detects clocked ZOH track-and-hold sample-rate reduction (`zoh_rate_hz in [500 Hz, 24 kHz]`)
//! and discrete staircase amplitude quantization (`beta_q in [2.0, 16.0]`, step `2^{-beta_q}`),
//! distinguishing pre-core (`H * Q(u)`) vs. post-core (`Q(H * u)`) placement strictly from
//! observed dry/wet audio with zero false positives on smooth analog waveshapers, clean LTI
//! cabinets/rooms, or modulated chorus/echo.

mod staircase;

use core::f64::consts::TAU;

use dnam_train::PooledQuantizerF64;

use crate::stimulus::fft::{Complex64, fft_radix2_in_place};

use staircase::{
    abs_quantile, decide_post_vs_pre_placement, detect_direct_output_staircase_lattice,
    detect_filtered_staircase_sawtooth, estimate_bulk_lag, first_diff, fit_causal_fir_prediction,
    measure_interior_slewing_plateau_fraction, median_slice, rms_slice, second_diff,
    simulate_ideal_zoh,
};

pub(super) const MIN_ZOH_RATE_HZ: f64 = 500.0;
pub(super) const MAX_ZOH_RATE_HZ: f64 = 24_000.0;
pub(super) const MIN_STAIRCASE_BITS: f64 = 2.0;
pub(super) const MAX_STAIRCASE_BITS: f64 = 16.0;
const MAX_ANALYSIS_FRAMES: usize = 16_384;
pub(super) const LIN_FIR_TAPS: usize = 24;
pub(super) const MATCH_FIR_TAPS: usize = 8;

/// Strict interior mix (`0 < mix < 1`) keeping `PooledTpqMask::from_model` coordinates open.
const SEEDED_ACTIVE_Q_MIX: f64 = 0.92;
const SEEDED_ACTIVE_Q_KAPPA: f64 = 0.68;

const _: () = {
    assert!(MIN_ZOH_RATE_HZ >= 100.0 && MAX_ZOH_RATE_HZ <= 24_000.0);
    assert!(MIN_STAIRCASE_BITS >= 1.0 && MAX_STAIRCASE_BITS <= 16.0);
    assert!(SEEDED_ACTIVE_Q_MIX > 0.0 && SEEDED_ACTIVE_Q_MIX < 1.0);
    assert!(SEEDED_ACTIVE_Q_KAPPA > 0.0 && SEEDED_ACTIVE_Q_KAPPA < 1.0);
};

/// Audio-driven `PooledBusQ` (`Op-N[Pre]`) detection summary.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct PooledBusQProbeSummary {
    /// `true` when clocked ZOH hold and/or discrete staircase quantization is detected.
    pub detected: bool,
    /// Estimated ZOH sample-and-hold clock rate in Hz (`[500.0, 24_000.0]`).
    pub zoh_rate_hz: Option<f64>,
    /// Estimated staircase quantization bit-depth exponent `beta_q` (`[2.0, 16.0]`, `delta = 2^{-beta_q}`).
    pub beta_q: Option<f64>,
    /// `true` when post-core (`Q(H * u)`) placement outperforms pre-core (`H * Q(u)`).
    pub place_at_post: bool,
    /// Detection confidence in `[0.0, 1.0]`.
    pub confidence: f64,
}

/// Probes aligned or lightly delayed `(dry_l, target_l)` audio for clocked ZOH sample-rate
/// reduction (`500 Hz .. 24 kHz`) and staircase quantization (`2 .. 16 bits`).
#[must_use]
pub fn probe_pooled_bus_q_from_audio(
    dry_l: &[f64],
    target_l: &[f64],
    sample_rate_hz: f64,
) -> PooledBusQProbeSummary {
    let sr = if sample_rate_hz.is_finite() && sample_rate_hz >= 8_000.0 {
        sample_rate_hz
    } else {
        48_000.0
    };
    let n_raw = dry_l.len().min(target_l.len());
    if n_raw < 256 {
        return PooledBusQProbeSummary::default();
    }
    let lag = estimate_bulk_lag(dry_l, target_l, 128);
    let n = (n_raw - lag).min(MAX_ANALYSIS_FRAMES);
    if n < 256 {
        return PooledBusQProbeSummary::default();
    }
    let u = &dry_l[..n];
    let y = &target_l[lag..lag + n];

    let y_peak99 = abs_quantile(y, 0.99);
    let u_rms = rms_slice(u);
    if y_peak99 < 1.0e-5 || u_rms < 1.0e-5 {
        return PooledBusQProbeSummary::default();
    }

    // 1. Direct discrete-lattice characteristic-function probe (`2..16 bits`) on interior output
    //    levels `[0.025, 0.68] * y_peak99`.
    let (direct_beta, direct_lattice_coh) = detect_direct_output_staircase_lattice(y, y_peak99);

    // 2. Fit 24-tap causal linear FIR `y_lin = H_lin * u`, `d1_res` (flat clock-comb response up
    //    to exact Nyquist `sr / 2`), and `d2_res` (curvature innovation).
    let y_lin = fit_causal_fir_prediction(u, y, LIN_FIR_TAPS);
    let d1_u = first_diff(u);
    let d1_y = first_diff(y);
    let d1_y_hat = fit_causal_fir_prediction(&d1_u, &d1_y, LIN_FIR_TAPS);
    let d1_res: Vec<f64> = (0..n).map(|i| d1_y[i] - d1_y_hat[i]).collect();
    let d2_u = second_diff(u);
    let d2_y = second_diff(y);
    let d2_y_hat = fit_causal_fir_prediction(&d2_u, &d2_y, LIN_FIR_TAPS);
    let d2_res: Vec<f64> = (0..n).map(|i| d2_y[i] - d2_y_hat[i]).collect();
    let d2_y_pow: f64 = d2_y[24..].iter().map(|&v| v * v).sum();
    let d2_res_pow: f64 = d2_res[24..].iter().map(|&v| v * v).sum();
    let rel_d2_innov = d2_res_pow / d2_y_pow.max(1.0e-24);

    // 3. Clocked ZOH detector (`[500 Hz, 24 kHz]`).
    let held_frac = measure_interior_slewing_plateau_fraction(u, y, y_peak99);
    let (zoh_rate_hz, zoh_conf) = if rel_d2_innov >= 3.0e-3 {
        detect_zoh_clock_rate(u, (&d1_y, &d1_res), (&d2_u, &d2_res), sr, held_frac)
    } else {
        (None, 0.0)
    };

    // 4. Polynomial-orthogonalized sawtooth innovation probe (`2..10 bits`) catching pre-filtered
    //    pre-core staircase quantizers (`y = H_cab * Q(u)`) and partial-mix bitcrushers.
    let (beta_q, beta_conf) = if let Some(b) = direct_beta {
        (Some(b), direct_lattice_coh)
    } else if rel_d2_innov >= 2.0e-3 {
        detect_filtered_staircase_sawtooth(u, y, &y_lin, zoh_rate_hz, sr)
    } else {
        (None, 0.0)
    };

    if zoh_rate_hz.is_none() && beta_q.is_none() {
        return PooledBusQProbeSummary::default();
    }

    // 5. Disambiguate pre-core (`H_lin * Q(u)`) vs. post-core (`Q(H_lin * u)`).
    let place_at_post = decide_post_vs_pre_placement(
        (u, y, &y_lin),
        (zoh_rate_hz, beta_q, sr),
        (direct_lattice_coh, held_frac),
    );

    PooledBusQProbeSummary {
        detected: true,
        zoh_rate_hz,
        beta_q,
        place_at_post,
        confidence: zoh_conf.max(beta_conf).clamp(0.0, 1.0),
    }
}

/// Applies a detected [`PooledBusQProbeSummary`] onto `dst` using strictly interior `(0, 1)` mix
/// and sharpness values so downstream `PooledTpqMask::from_model` unlocks every active coordinate.
pub fn apply_pooled_q_probe_to_quantizer(
    dst: &mut PooledQuantizerF64,
    probe: &PooledBusQProbeSummary,
    sample_rate_hz: f64,
) {
    if !probe.detected {
        return;
    }
    let sr = sample_rate_hz.max(8_000.0);
    dst.zoh_rate_hz = probe.zoh_rate_hz.unwrap_or(sr).clamp(MIN_ZOH_RATE_HZ, sr);
    dst.beta_q = probe.beta_q.unwrap_or(0.0).clamp(0.0, MAX_STAIRCASE_BITS);
    dst.gamma_bc = if probe.beta_q.is_some() {
        SEEDED_ACTIVE_Q_MIX
    } else {
        0.50
    };
    dst.kappa_h = SEEDED_ACTIVE_Q_KAPPA;
    if probe.place_at_post {
        dst.pre_mix = 0.0;
        dst.post_mix = SEEDED_ACTIVE_Q_MIX;
    } else {
        dst.pre_mix = SEEDED_ACTIVE_Q_MIX;
        dst.post_mix = 0.0;
    }
}

fn detect_zoh_clock_rate(
    u: &[f64],
    d1_pair: (&[f64], &[f64]),
    d2_pair: (&[f64], &[f64]),
    sr: f64,
    held_frac: f64,
) -> (Option<f64>, f64) {
    let (d1_y, d1_res) = d1_pair;
    let (d2_u, d2_res) = d2_pair;
    let n = u.len().min(d1_res.len()).min(d2_res.len());
    let s0 = LIN_FIR_TAPS.min(n);
    let len_act = n - s0;
    if len_act < 256 {
        return (None, 0.0);
    }
    let n_fft = len_act.prev_power_of_two_at_least_256().min(8_192);
    let half = n_fft / 2;
    let mean_abs = d1_res[s0..s0 + n_fft].iter().map(|v| v.abs()).sum::<f64>() / (n_fft as f64);
    if mean_abs <= 1.0e-15 {
        return (None, 0.0);
    }

    let mut buf = vec![Complex64::default(); n_fft];
    for i in 0..n_fft {
        let w = 0.5 - 0.5 * (TAU * (i as f64) / (n_fft as f64)).cos();
        buf[i] = Complex64::new((d1_res[s0 + i].abs() - mean_abs) * w, 0.0);
    }
    fft_radix2_in_place(&mut buf, false);
    let pow: Vec<f64> = buf[..=half].iter().map(|c| c.norm_sqr()).collect();

    // At exact Nyquist (`f_zoh = sr / 2`, 2-sample hold), `d1_y_hat` fills held slots with `-0.5 * d1_u`
    // so `|d1_res|` has equal even/odd amplitude; direct alternating `[0, |Δ|, 0, |Δ|]` modulation on
    // `|d1_y|` preserves the exact `(-1)^t` Nyquist clock line.
    let nyquist_alt: f64 = d1_y[s0..s0 + n_fft]
        .iter()
        .enumerate()
        .map(|(i, v)| if i % 2 == 0 { v.abs() } else { -v.abs() })
        .sum::<f64>()
        .abs();
    let d1y_tot: f64 = d1_y[s0..s0 + n_fft].iter().map(|v| v.abs()).sum();
    let has_nyquist_clock = d1y_tot > 1.0e-15 && nyquist_alt >= 0.45 * d1y_tot;

    let df = sr / (n_fft as f64);
    let k_lo = ((MIN_ZOH_RATE_HZ / df).ceil() as usize).max(2);
    let k_hi = ((MAX_ZOH_RATE_HZ / df).round() as usize).min(half);
    if k_hi <= k_lo {
        return (None, 0.0);
    }

    let mut line_snrs = vec![0.0_f64; half + 1];
    let mut raw_peaks: Vec<(f64, f64)> = Vec::new();
    let mut med_scratch = Vec::with_capacity(64);
    for k in k_lo..=k_hi {
        let is_local_max =
            (k == k_lo || pow[k] >= pow[k - 1]) && (k == k_hi || pow[k] >= pow[k + 1]);
        if !is_local_max {
            continue;
        }
        let w_lo = k.saturating_sub(28).max(2);
        let w_hi = (k + 28).min(half);
        med_scratch.clear();
        for j in w_lo..=w_hi {
            if j.abs_diff(k) > 2 {
                med_scratch.push(pow[j]);
            }
        }
        let noise_med = median_slice(&mut med_scratch).max(1.0e-30);
        let line_snr = pow[k] / noise_med;
        line_snrs[k] = line_snr;
        if line_snr >= 14.0 {
            let f_est = if k > 0 && k < half && pow[k - 1] > 0.0 && pow[k + 1] > 0.0 {
                let a = pow[k - 1].ln();
                let b = pow[k].ln();
                let c = pow[k + 1].ln();
                let den = a - 2.0 * b + c;
                let delta = if den.abs() > 1.0e-12 {
                    (0.5 * (a - c) / den).clamp(-0.5, 0.5)
                } else {
                    0.0
                };
                ((k as f64) + delta) * df
            } else {
                (k as f64) * df
            };
            raw_peaks.push((f_est.clamp(MIN_ZOH_RATE_HZ, MAX_ZOH_RATE_HZ), line_snr));
        }
    }

    // Score each candidate line by harmonic comb sum (`f0, 2*f0, ..., 6*f0`).
    let mut comb_peaks: Vec<(f64, f64)> = raw_peaks
        .iter()
        .map(|&(f0, snr0)| {
            let mut sum = snr0;
            let mut cnt = 1_usize;
            for m in 2..=6_usize {
                let km = ((f0 * (m as f64)) / df).round() as usize;
                if km <= half {
                    let near = ((km.saturating_sub(1))..=(km + 1).min(half))
                        .map(|j| line_snrs[j])
                        .fold(0.0_f64, f64::max);
                    sum += near;
                    cnt += 1;
                }
            }
            (f0, sum / (cnt as f64).sqrt())
        })
        .collect();
    comb_peaks.sort_by(|a, b| b.1.total_cmp(&a.1));

    let mut trial_freqs: Vec<f64> = Vec::with_capacity(16);
    let mut push_unique = |fm: f64| {
        if (MIN_ZOH_RATE_HZ..=MAX_ZOH_RATE_HZ).contains(&fm)
            && fm <= 0.5 * sr + 1.0
            && trial_freqs.iter().all(|&e| (e - fm).abs() > 0.006 * fm)
        {
            trial_freqs.push(fm);
        }
    };
    // Push high-precision (`±0.02%`) FFT spectral clock lines before the coarse (`±1.5%`) plateau
    // dwell estimate so `f_dwell` never shadows an exact FFT clock harmonic.
    if has_nyquist_clock {
        push_unique((0.5 * sr).min(MAX_ZOH_RATE_HZ));
    }
    if let Some(&(f_low, _)) = raw_peaks.iter().find(|&&(_, snr)| snr >= 18.0) {
        push_unique(f_low);
    }
    for &(f0, _) in comb_peaks.iter().take(4) {
        for mult in [1.0_f64, 0.5, 2.0] {
            push_unique(f0 * mult);
        }
    }
    if held_frac >= 0.35 {
        let f_dwell = (sr * (1.0 - held_frac)).clamp(MIN_ZOH_RATE_HZ, MAX_ZOH_RATE_HZ);
        for off in [0.0_f64, -0.010, 0.010] {
            push_unique((f_dwell * (1.0 + off)).min(0.5 * sr));
        }
    }
    if trial_freqs.is_empty() {
        return (None, 0.0);
    }

    let n_eval = n.min(1_536);
    let mut best_f = 0.0_f64;
    let mut best_r2 = 0.0_f64;
    for f_cand in trial_freqs {
        for fine in [-0.0025_f64, 0.0, 0.0025] {
            let f_try =
                (f_cand * (1.0 + fine)).clamp(MIN_ZOH_RATE_HZ, (0.5 * sr).min(MAX_ZOH_RATE_HZ));
            let r2 =
                eval_zoh_innovation_r2(&u[..n_eval], &d2_u[..n_eval], &d2_res[..n_eval], f_try, sr);
            if r2 > best_r2 {
                best_r2 = r2;
                best_f = f_try;
            }
        }
    }

    let min_r2 = if held_frac >= 0.42 { 0.14 } else { 0.22 };
    if best_r2 < min_r2 {
        return (None, 0.0);
    }

    for div in [4_usize, 3, 2] {
        let f_sub = best_f / (div as f64);
        if f_sub < MIN_ZOH_RATE_HZ {
            continue;
        }
        // When direct interior plateau dwell is cleanly observable (`held_frac >= 0.45`), reject
        // subharmonics whose implied dwell `(1 - f_sub / sr)` contradicts `held_frac` by > 12%.
        if held_frac >= 0.45 && ((1.0 - f_sub / sr) - held_frac).abs() > 0.12 {
            continue;
        }
        let r2_sub =
            eval_zoh_innovation_r2(&u[..n_eval], &d2_u[..n_eval], &d2_res[..n_eval], f_sub, sr);
        if r2_sub >= min_r2 && r2_sub >= 0.85 * best_r2 {
            best_f = f_sub;
            best_r2 = r2_sub;
            break;
        }
    }

    (Some(best_f), best_r2.sqrt().clamp(0.35, 1.0))
}

fn eval_zoh_innovation_r2(
    u_src: &[f64],
    d2_u_src: &[f64],
    d2_res: &[f64],
    f_zoh_hz: f64,
    sr: f64,
) -> f64 {
    let n = d2_res.len();
    let s0 = LIN_FIR_TAPS.min(n);
    let rho = (f_zoh_hz / sr).clamp(1.0e-4, 1.0);
    let period = 1.0 / rho;
    // Cap match FIR strictly below one clock period (`< period`) so a `2 * f0` superharmonic cannot
    // sum two adjacent half-periods (`h[0] + h[period]`) to synthesize an `f0` hold.
    let match_taps = MATCH_FIR_TAPS.min((period.ceil() as usize).saturating_sub(1).max(2));

    let mut phases = Vec::with_capacity(16);
    if period <= 16.5 {
        let n_ph = (period.round() as usize).clamp(2, 16);
        for p in 0..n_ph {
            phases.push((p as f64) / (n_ph as f64));
        }
    } else {
        let (mut re, mut im) = (0.0_f64, 0.0_f64);
        for (t, &v) in d2_res.iter().enumerate().skip(s0) {
            let (s, c) = (TAU * rho * (t as f64)).sin_cos();
            let a = v.abs();
            re += a * c;
            im -= a * s;
        }
        let t_spike = ((-im.atan2(re)) / TAU).rem_euclid(1.0) * period;
        for delta in -3..=10_i32 {
            let t_latch = t_spike - (delta as f64);
            phases.push((-t_latch * rho).rem_euclid(1.0));
        }
    }

    let mut best = 0.0_f64;
    for ph0 in phases {
        let z = simulate_ideal_zoh(u_src, rho, ph0);
        let d2_z = second_diff(&z);
        let d2_z_lin = fit_causal_fir_prediction(d2_u_src, &d2_z, 10);
        let q_innov: Vec<f64> = (0..n).map(|i| d2_z[i] - d2_z_lin[i]).collect();
        let pred = fit_causal_fir_prediction(&q_innov, d2_res, match_taps);
        let (mut num, mut den_y, mut den_p) = (0.0_f64, 0.0_f64, 0.0_f64);
        for i in s0..n {
            num += d2_res[i] * pred[i];
            den_y += d2_res[i] * d2_res[i];
            den_p += pred[i] * pred[i];
        }
        if den_y > 1.0e-20 && den_p > 1.0e-20 && num > 0.0 {
            let r2 = (num * num) / (den_y * den_p);
            best = best.max(r2);
        }
    }
    best
}

trait Pow2FloorExt {
    fn prev_power_of_two_at_least_256(self) -> usize;
}

impl Pow2FloorExt for usize {
    fn prev_power_of_two_at_least_256(self) -> usize {
        let mut p = 256_usize;
        while p.saturating_mul(2) <= self {
            p *= 2;
        }
        p
    }
}

#[cfg(test)]
mod tests {
    use core::f64::consts::PI;

    use super::*;

    fn synth_broadband_probe(sr: f64, n: usize) -> Vec<f64> {
        let mut rng = 0x5EED_CAFE_9876_5432_u64;
        (0..n)
            .map(|i| {
                let t = (i as f64) / sr;
                rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                let wn = (((rng >> 11) as f64) / ((1_u64 << 53) as f64) - 0.5) * 0.28;
                let env = 0.35 + 0.60 * (0.5 * (1.0 + (TAU * 3.5 * t).sin()));
                env * (0.38 * (TAU * 165.0 * t).sin()
                    + 0.28 * (TAU * 620.0 * t).cos()
                    + 0.22 * (TAU * 1_950.0 * t).sin()
                    + 0.16 * (TAU * 5_400.0 * t).cos()
                    + wn)
            })
            .collect()
    }

    fn apply_cab_lpf(sig: &[f64], fc_hz: f64, sr: f64) -> Vec<f64> {
        let g = (PI * fc_hz / sr).tan();
        let k = 0.85;
        let a1 = 1.0 / (1.0 + g * (g + k));
        let a2 = g * a1;
        let a3 = g * a2;
        let (mut s1, mut s2) = (0.0_f64, 0.0_f64);
        sig.iter()
            .map(|&u| {
                let v3 = u - s2;
                let v1 = a1 * s1 + a2 * v3;
                let v2 = s2 + a2 * s1 + a3 * v3;
                s1 = 2.0 * v1 - s1;
                s2 = 2.0 * v2 - s2;
                v2 + 0.35 * v1
            })
            .collect()
    }

    #[test]
    fn test_pooled_q_probe_detects_zoh_staircase_and_pre_vs_post_with_zero_false_positives() {
        let sr = 48_000.0;
        let n = 8_192;
        let dry = synth_broadband_probe(sr, n);

        // Short and silent buffers return non-detected defaults cleanly.
        assert!(!probe_pooled_bus_q_from_audio(&dry[..64], &dry[..64], 0.0).detected);
        assert!(!probe_pooled_bus_q_from_audio(&dry, &vec![0.0; n], sr).detected);

        // 1. Zero false positives on pure LTI cab + room echo, smooth/asymmetric/hard analog clippers, and LFO chorus.
        let cab = apply_cab_lpf(&dry, 3_400.0, sr);
        let cab_room: Vec<f64> = (0..n)
            .map(|i| cab[i] + if i >= 340 { 0.28 * cab[i - 340] } else { 0.0 })
            .collect();
        assert!(!probe_pooled_bus_q_from_audio(&dry, &cab_room, sr).detected);

        let smooth_tanh: Vec<f64> = dry
            .iter()
            .map(|&x| (5.0 * x + 0.18).tanh() - 0.18_f64.tanh())
            .collect();
        let smooth_cab = apply_cab_lpf(&smooth_tanh, 3_800.0, sr);
        assert!(!probe_pooled_bus_q_from_audio(&dry, &smooth_cab, sr).detected);

        let hard_rail: Vec<f64> = dry.iter().map(|&x| (3.5 * x).clamp(-0.65, 0.65)).collect();
        assert!(!probe_pooled_bus_q_from_audio(&dry, &hard_rail, sr).detected);

        let chorus: Vec<f64> = (0..n)
            .map(|i| {
                let d = 140.0 + 18.0 * (TAU * 1.9 * (i as f64) / sr).sin();
                let di = d.floor() as usize;
                let frac = d - (di as f64);
                let delayed = if i > di + 1 {
                    (1.0 - frac) * dry[i - di] + frac * dry[i - di - 1]
                } else {
                    0.0
                };
                0.7 * dry[i] + 0.5 * delayed
            })
            .collect();
        assert!(!probe_pooled_bus_q_from_audio(&dry, &chorus, sr).detected);

        // 2. ZOH rates across [750 Hz, 4,000 Hz, 16,000 Hz, 24,000 Hz].
        for &true_fz in &[750.0_f64, 4_000.0, 16_000.0, 24_000.0] {
            let z_sig = simulate_ideal_zoh(&dry, true_fz / sr, 0.0);
            let p = probe_pooled_bus_q_from_audio(&dry, &z_sig, sr);
            assert!(p.detected, "missed ZOH at {true_fz} Hz");
            let est_fz = p.zoh_rate_hz.expect("expected zoh_rate_hz");
            assert!(
                (est_fz - true_fz).abs() <= 0.06 * true_fz,
                "expected ZOH ~ {true_fz} Hz, got {est_fz:.1} Hz"
            );
        }

        // 3. Staircase bit-depths across [3, 6, 12, 16 bits].
        for &bits in &[3.0_f64, 6.0, 12.0, 16.0] {
            let sc = bits.exp2();
            let q_sig: Vec<f64> = dry.iter().map(|&x| (x * sc).round() / sc).collect();
            let p = probe_pooled_bus_q_from_audio(&dry, &q_sig, sr);
            assert!(p.detected, "missed {bits}-bit staircase");
            let est_b = p.beta_q.expect("expected beta_q");
            assert!(
                (est_b - bits).abs() <= 0.35,
                "expected beta_q ~ {bits}, got {est_b:.2}"
            );
        }

        // 4. Pre-core (`Q(u) -> cab`) vs. Post-core (`cab -> Q(.)`) disambiguation.
        let q4 = |s: &[f64]| -> Vec<f64> {
            let z = simulate_ideal_zoh(s, 3_200.0 / sr, 0.0);
            z.into_iter().map(|x| (x * 16.0).round() / 16.0).collect()
        };
        let wet_pre = apply_cab_lpf(&q4(&dry), 1_800.0, sr);
        let p_pre = probe_pooled_bus_q_from_audio(&dry, &wet_pre, sr);
        assert!(
            p_pre.detected && !p_pre.place_at_post,
            "expected pre-core placement: {p_pre:?}"
        );
        let mut pq_pre = PooledQuantizerF64::default();
        apply_pooled_q_probe_to_quantizer(&mut pq_pre, &p_pre, sr);
        assert!(pq_pre.pre_mix > 0.0 && pq_pre.pre_mix < 1.0 && pq_pre.post_mix == 0.0);

        let wet_post = q4(&apply_cab_lpf(&dry, 1_800.0, sr));
        let p_post = probe_pooled_bus_q_from_audio(&dry, &wet_post, sr);
        assert!(
            p_post.detected && p_post.place_at_post,
            "expected post-core placement: {p_post:?}"
        );

        let mut pq = PooledQuantizerF64::default();
        apply_pooled_q_probe_to_quantizer(&mut pq, &PooledBusQProbeSummary::default(), sr);
        assert_eq!(pq.pre_mix, 0.0);
        apply_pooled_q_probe_to_quantizer(&mut pq, &p_post, sr);
        assert!(pq.post_mix > 0.0 && pq.post_mix < 1.0 && pq.pre_mix == 0.0);
    }
}
