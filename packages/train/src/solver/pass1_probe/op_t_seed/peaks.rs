//! GCC-PHAT, power-envelope cepstrum delay peak detection, and chunk envelope modulation
//! statistics for `Op-T` residual seeding (`ref[train.pipeline.physics-probe]`).

use crate::control::stability::MIN_DELAY_CROSSBAR_SAMP;
use crate::losses::Radix2FftPlan;

pub(super) const GCC_MAX_LAG_48K: usize = 240_000;
pub(super) const GCC_MAX_FFT_LEN: usize = 524_288;
pub(super) const GCC_LS_EVAL_CAP: usize = 16_384;
const _: () = assert!(
    GCC_MAX_FFT_LEN.is_power_of_two()
        && GCC_MAX_FFT_LEN > 2 * GCC_MAX_LAG_48K
        && GCC_MAX_LAG_48K == 5 * 48_000
        && GCC_LS_EVAL_CAP.is_power_of_two()
);

pub(super) fn scaled_gcc_max_lag(avail_samples: usize, sample_rate_hz: f64) -> usize {
    let sr = if sample_rate_hz.is_finite() && sample_rate_hz >= 8_000.0 {
        sample_rate_hz
    } else {
        48_000.0
    };
    let sr_lag = ((GCC_MAX_LAG_48K as f64) * (sr / 48_000.0)).round() as usize;
    avail_samples
        .saturating_sub(16)
        .min(sr_lag)
        .min(GCC_MAX_FFT_LEN / 2 - 1_024)
}

pub(super) struct GccPeakStats {
    pub peaks: Vec<(f64, f64)>,
    pub top_lag: usize,
    pub phat_z: f64,
    pub dry_rho_at_top_lag: f64,
    pub res_xy_rho_at_top_lag: f64,
    pub excess_mod_cv: f64,
    pub env_corr: f64,
    pub hf_ratio: f64,
}

fn pair_bin_rms(l: &[f64], r: &[f64]) -> f64 {
    let ss: f64 = l.iter().zip(r).map(|(a, b)| a * a + b * b).sum();
    (ss / (2.0 * (l.len() as f64))).sqrt()
}

/// Compute Pearson correlation between two aligned envelope slices, returning `0.0`
/// when either envelope lacks length or normalized variation.
fn pearson_env_corr(a: &[f64], b: &[f64]) -> f64 {
    if a.len() < 2 || a.len() != b.len() {
        return 0.0;
    }
    let inv_n = 1.0 / (a.len() as f64);
    let a_mean = a.iter().sum::<f64>() * inv_n;
    let b_mean = b.iter().sum::<f64>() * inv_n;
    let (mut a_var, mut b_var, mut cov) = (0.0_f64, 0.0_f64, 0.0_f64);
    for (&av, &bv) in a.iter().zip(b) {
        let da = av - a_mean;
        let db = bv - b_mean;
        a_var += da * da;
        b_var += db * db;
        cov += da * db;
    }
    let a_std = (a_var * inv_n).sqrt();
    let b_std = (b_var * inv_n).sqrt();
    if a_std <= 1.0e-6 * a_mean.max(1.0e-12) || b_std <= 1.0e-6 * b_mean.max(1.0e-12) {
        return 0.0;
    }
    ((cov * inv_n) / (a_std * b_std)).clamp(-1.0, 1.0)
}

fn chunk_env_mod_stats(
    in_l: &[f64],
    in_r: &[f64],
    res_l: &[f64],
    res_r: &[f64],
    start: usize,
    win_n: usize,
) -> (f64, f64) {
    let chunk = 64_usize.min(win_n / 4).max(8);
    let mut dry_env = Vec::new();
    let mut res_env = Vec::new();
    let mut s_pos = start;
    while s_pos + chunk <= start + win_n {
        dry_env.push(pair_bin_rms(
            &in_l[s_pos..s_pos + chunk],
            &in_r[s_pos..s_pos + chunk],
        ));
        res_env.push(pair_bin_rms(
            &res_l[s_pos..s_pos + chunk],
            &res_r[s_pos..s_pos + chunk],
        ));
        s_pos += chunk;
    }
    if dry_env.is_empty() {
        return (0.0, 0.0);
    }
    let dry_max = dry_env.iter().copied().fold(0.0_f64, f64::max);
    if dry_max <= 0.0 {
        return (0.0, 0.0);
    }
    let dry_thresh = 0.05 * dry_max;
    let mut active_dry = Vec::with_capacity(dry_env.len());
    let mut active_res = Vec::with_capacity(res_env.len());
    for (&d, &r) in dry_env.iter().zip(&res_env) {
        if d >= dry_thresh {
            active_dry.push(d);
            active_res.push(r);
        }
    }
    if active_dry.is_empty() {
        return (0.0, 0.0);
    }

    let inv_m = 1.0 / (active_dry.len() as f64);
    let dry_mean = active_dry.iter().sum::<f64>() * inv_m;
    let res_mean = active_res.iter().sum::<f64>() * inv_m;
    let (mut dry_var, mut res_var) = (0.0_f64, 0.0_f64);
    for (&d, &r) in active_dry.iter().zip(&active_res) {
        let dd = d - dry_mean;
        let dr = r - res_mean;
        dry_var += dd * dd;
        res_var += dr * dr;
    }
    let dry_std = (dry_var * inv_m).sqrt();
    let res_std = (res_var * inv_m).sqrt();
    // Smooth LFOs (<= 16 Hz) remain coherent across adjacent 64-sample chunks (lag-1 autocorr > 0.45),
    // distinguishing true time-varying Op-T modulation from random bin-level noise in filtered audio.
    let res_lag1_ac = if active_res.len() >= 3 && res_var > 1.0e-12 {
        let mut num = 0.0_f64;
        let mut pair_count = 0_usize;
        for i in 0..(dry_env.len() - 1) {
            if dry_env[i] >= dry_thresh && dry_env[i + 1] >= dry_thresh {
                num += (res_env[i] - res_mean) * (res_env[i + 1] - res_mean);
                pair_count += 1;
            }
        }
        if pair_count >= 2 {
            ((num * (active_res.len() as f64)) / ((pair_count as f64) * res_var)).clamp(-1.0, 1.0)
        } else {
            0.0
        }
    } else {
        0.0
    };
    let excess_mod_cv = if res_lag1_ac > 0.45 {
        (res_std / res_mean.max(1.0e-12) - dry_std / dry_mean.max(1.0e-12)).max(0.0)
    } else {
        0.0
    };
    // Compare both linear and squared dry envelopes against the residual envelope across shifts
    // `0..=max_delay_chunks` (excluding dry-silence gap chunks) so coherent waveshaper harmonics
    // and static delayed LTI reflections correlate with dry amplitude bursts without mimicking LFOs.
    let dry_sq_env: Vec<f64> = dry_env.iter().map(|&d| d * d).collect();
    let max_delay_chunks = (dry_env.len() / 4).min(64);
    let mut env_corr = 0.0_f64;
    let mut shifted_dry = Vec::with_capacity(dry_env.len());
    let mut shifted_dry_sq = Vec::with_capacity(dry_env.len());
    let mut shifted_res = Vec::with_capacity(res_env.len());
    for shift in 0..=max_delay_chunks {
        let m_shift = dry_env.len().saturating_sub(shift);
        if m_shift < 2 {
            break;
        }
        shifted_dry.clear();
        shifted_dry_sq.clear();
        shifted_res.clear();
        for i in 0..m_shift {
            if dry_env[i] >= dry_thresh {
                shifted_dry.push(dry_env[i]);
                shifted_dry_sq.push(dry_sq_env[i]);
                shifted_res.push(res_env[i + shift]);
            }
        }
        let lin_c = pearson_env_corr(&shifted_dry, &shifted_res);
        let sq_c = pearson_env_corr(&shifted_dry_sq, &shifted_res);
        env_corr = env_corr.max(lin_c).max(sq_c);
    }
    (excess_mod_cv, env_corr)
}

/// Computes FFT GCC-PHAT + power-envelope cepstrum delay candidates `>= 5.0` samples along with
/// MAD-calibrated peak Z-score, dry autocorrelation at `top_lag`, and excess envelope modulation CV.
pub(super) fn detect_gcc_phat_cepstrum_peaks(
    in_l: &[f64],
    in_r: &[f64],
    res_l: &[f64],
    res_r: &[f64],
    start: usize,
    max_lag: usize,
) -> GccPeakStats {
    let n = in_l.len().min(in_r.len()).min(res_l.len()).min(res_r.len());
    let avail = n.saturating_sub(start);
    let lag_lo = MIN_DELAY_CROSSBAR_SAMP as usize;
    let lag_hi = max_lag
        .min(avail.saturating_sub(16))
        .min(GCC_MAX_FFT_LEN / 2 - 1_024);
    if avail < lag_lo + 16 || lag_hi < lag_lo {
        return GccPeakStats {
            peaks: Vec::new(),
            top_lag: 0,
            phat_z: 0.0,
            dry_rho_at_top_lag: 0.0,
            res_xy_rho_at_top_lag: 0.0,
            excess_mod_cv: 0.0,
            env_corr: 0.0,
            hf_ratio: 0.0,
        };
    }
    let win_n = avail.min(GCC_MAX_FFT_LEN - lag_hi);
    if win_n < lag_lo + 16 || lag_hi >= win_n {
        return GccPeakStats {
            peaks: Vec::new(),
            top_lag: 0,
            phat_z: 0.0,
            dry_rho_at_top_lag: 0.0,
            res_xy_rho_at_top_lag: 0.0,
            excess_mod_cv: 0.0,
            env_corr: 0.0,
            hf_ratio: 0.0,
        };
    }

    let l_fft = (win_n + lag_hi).next_power_of_two().min(GCC_MAX_FFT_LEN);
    let Ok(plan) = Radix2FftPlan::new(l_fft) else {
        return GccPeakStats {
            peaks: Vec::new(),
            top_lag: 0,
            phat_z: 0.0,
            dry_rho_at_top_lag: 0.0,
            res_xy_rho_at_top_lag: 0.0,
            excess_mod_cv: 0.0,
            env_corr: 0.0,
            hf_ratio: 0.0,
        };
    };

    let dry_mono: Vec<f64> = (0..win_n)
        .map(|t| 0.5 * (in_l[start + t] + in_r[start + t]))
        .collect();
    let res_mono: Vec<f64> = (0..win_n)
        .map(|t| 0.5 * (res_l[start + t] + res_r[start + t]))
        .collect();
    let xm_mean = dry_mono.iter().sum::<f64>() / (win_n as f64);
    let ym_mean = res_mono.iter().sum::<f64>() / (win_n as f64);

    let mut xr = vec![0.0_f64; l_fft];
    let mut xi = vec![0.0_f64; l_fft];
    let mut yr = vec![0.0_f64; l_fft];
    let mut yi = vec![0.0_f64; l_fft];
    for t in 0..win_n {
        xr[t] = dry_mono[t] - xm_mean;
        yr[t] = res_mono[t] - ym_mean;
    }
    plan.fft_in_place(&mut xr, &mut xi);
    plan.fft_in_place(&mut yr, &mut yi);

    let mut avg_p = 0.0_f64;
    let mut phat_re = vec![0.0_f64; l_fft];
    let mut phat_im = vec![0.0_f64; l_fft];
    let mut cep_re = vec![0.0_f64; l_fft];
    let mut cep_im = vec![0.0_f64; l_fft];
    for k in 0..l_fft {
        let cr = yr[k] * xr[k] + yi[k] * xi[k];
        let ci = yi[k] * xr[k] - yr[k] * xi[k];
        let mag = cr.hypot(ci);
        avg_p += mag;
        let pyr = yr[k] * yr[k] + yi[k] * yi[k];
        cep_re[k] = (pyr + 1.0e-12).ln();
        phat_re[k] = cr;
        phat_im[k] = ci;
    }
    let reg = 1.0e-3 * (avg_p / (l_fft as f64)).max(1.0e-12);
    for k in 0..l_fft {
        let den = phat_re[k].hypot(phat_im[k]) + reg;
        phat_re[k] /= den;
        phat_im[k] /= den;
    }
    plan.ifft_in_place(&mut phat_re, &mut phat_im);
    plan.ifft_in_place(&mut cep_re, &mut cep_im);

    let (excess_mod_cv, env_corr) = chunk_env_mod_stats(in_l, in_r, res_l, res_r, start, win_n);

    let (mut hf_res, mut tot_res) = (0.0_f64, 0.0_f64);
    for k in 1..(l_fft / 2) {
        let p = yr[k] * yr[k] + yi[k] * yi[k];
        tot_res += p;
        if k > l_fft / 4 {
            hf_res += p;
        }
    }
    let hf_ratio = hf_res / tot_res.max(1.0e-12);

    let mut phat_mags = Vec::with_capacity(lag_hi - lag_lo + 1);
    let mut scored = Vec::with_capacity(lag_hi - lag_lo + 1);
    let mut top_p = 0.0_f64;
    let mut top_lag = lag_lo;
    for lag in lag_lo..=lag_hi {
        let p_mag = phat_re[lag].abs();
        if p_mag.is_finite() {
            phat_mags.push(p_mag);
            if p_mag > top_p {
                top_p = p_mag;
                top_lag = lag;
            }
        }
        let score = p_mag + 0.35 * cep_re[lag].abs();
        if score.is_finite() {
            scored.push((lag as f64, score));
        }
    }
    phat_mags.sort_by(f64::total_cmp);
    let phat_z = if let Some(&med_p) = phat_mags.get(phat_mags.len() / 2) {
        let sigma_mad = (med_p / 0.674_489_75).max(1.0e-12);
        top_p / sigma_mad
    } else {
        0.0
    };
    let dry_e0: f64 = dry_mono
        .iter()
        .map(|&v| {
            let d = v - xm_mean;
            d * d
        })
        .sum::<f64>()
        .max(1.0e-12);
    let dry_lag_dot: f64 = (top_lag..win_n)
        .map(|t| (dry_mono[t] - xm_mean) * (dry_mono[t - top_lag] - xm_mean))
        .sum();
    let dry_rho_at_top_lag = dry_lag_dot.abs() / dry_e0;
    let res_e0: f64 = res_mono
        .iter()
        .map(|&v| {
            let d = v - ym_mean;
            d * d
        })
        .sum::<f64>()
        .max(1.0e-12);
    let res_lag_dot: f64 = (top_lag..win_n)
        .map(|t| (res_mono[t] - ym_mean) * (dry_mono[t - top_lag] - xm_mean))
        .sum();
    let res_xy_rho_at_top_lag = res_lag_dot.abs() / (dry_e0 * res_e0).sqrt().max(1.0e-12);
    scored.sort_by(|a, b| b.1.total_cmp(&a.1));

    let mut peaks: Vec<(f64, f64)> = Vec::new();
    for (lag, sc) in scored {
        if peaks.iter().all(|&(pl, _)| (pl - lag).abs() >= 3.0) {
            peaks.push((lag, sc));
            if peaks.len() >= 16 {
                break;
            }
        }
    }
    GccPeakStats {
        peaks,
        top_lag,
        phat_z,
        dry_rho_at_top_lag,
        res_xy_rho_at_top_lag,
        excess_mod_cv,
        env_corr,
        hf_ratio,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_gcc_phat_short_window_and_env_mod_lag1_guard() {
        let tiny = [0.1_f64; 12];
        let stats = detect_gcc_phat_cepstrum_peaks(&tiny, &tiny, &tiny, &tiny, 0, 8);
        assert!(stats.peaks.is_empty());
        assert_eq!(stats.top_lag, 0);
        assert_eq!(stats.res_xy_rho_at_top_lag, 0.0);
        assert_eq!(
            chunk_env_mod_stats(&tiny, &tiny, &tiny, &tiny, 0, 4),
            (0.0, 0.0)
        );
        assert_eq!(pearson_env_corr(&[1.0], &[1.0]), 0.0);
        assert_eq!(pearson_env_corr(&[1.0, 1.0], &[2.0, 3.0]), 0.0);

        let n = 4_096_usize;
        let mut dry = vec![0.0_f64; n];
        let mut rng_state = 0x517c_c1b7_2722_0a95_u64;
        for dst in &mut dry {
            rng_state = rng_state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            *dst = ((rng_state >> 32) as f64) / (u32::MAX as f64) * 2.0 - 1.0;
        }
        let mut echo_res = vec![0.0_f64; n];
        for t in 180..n {
            echo_res[t] = 0.25 * dry[t - 73] - 0.10 * dry[t - 109] + 0.08 * dry[t - 157];
        }
        let echo_stats = detect_gcc_phat_cepstrum_peaks(&dry, &dry, &echo_res, &echo_res, 64, 512);
        assert_eq!(echo_stats.top_lag, 73);
        assert!(
            echo_stats.res_xy_rho_at_top_lag >= 0.40,
            "genuine linear echo must have strong unwhitened rho: {}",
            echo_stats.res_xy_rho_at_top_lag
        );
    }

    #[test]
    fn test_chunk_env_mod_distinguishes_waveshaper_bursts_from_chorus_lfo() {
        let sr = 48_000.0;
        let n_am = 8192_usize;
        let mut am_in = vec![0.0_f64; n_am];
        let mut am_res = vec![0.0_f64; n_am];
        for (t, dst) in am_in.iter_mut().enumerate() {
            let env = 0.08
                + 0.92
                    * (0.5 - 0.5 * (2.0 * std::f64::consts::PI * 3.0 * t as f64 / sr).cos())
                        .powi(2);
            let carrier = (2.0 * std::f64::consts::PI * 440.0 * t as f64 / sr).sin();
            *dst = env * carrier;
        }
        for t in 16..n_am {
            let x = am_in[t - 16];
            am_res[t] = x * x * x;
        }
        let (_am_cv, am_corr) =
            chunk_env_mod_stats(&am_in, &am_in, &am_res, &am_res, 64, n_am - 128);
        assert!(
            am_corr >= 0.70,
            "bursty AM + cubic shaper + 16-sample delay should correlate with dry envelope: env_corr={am_corr}"
        );

        let n_lfo = 48_000_usize;
        let mut lfo_in = vec![0.0_f64; n_lfo];
        let mut lfo_res = vec![0.0_f64; n_lfo];
        let mut rng_state = 0x1234_5678_9abc_def0_u64;
        for t in 0..n_lfo {
            rng_state = rng_state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((rng_state >> 32) as f64) / (u32::MAX as f64) * 2.0 - 1.0;
            let lfo = 0.55 + 0.45 * (2.0 * std::f64::consts::PI * 1.2 * t as f64 / sr).sin();
            lfo_in[t] = u;
            lfo_res[t] = u * lfo;
        }
        let (lfo_cv, lfo_corr) =
            chunk_env_mod_stats(&lfo_in, &lfo_in, &lfo_res, &lfo_res, 64, n_lfo - 128);
        assert!(
            lfo_cv > 0.18 && lfo_corr < 0.65,
            "stationary noise + 1.2 Hz chorus should trigger mod stats: cv={lfo_cv}, corr={lfo_corr}"
        );
    }

    #[test]
    fn test_gcc_phat_recovers_200k_sample_delay_without_oom() {
        let n = 250_000_usize;
        let delay = 200_000_usize;
        let mut dry = vec![0.0_f64; n];
        let mut rng_state = 0x9e37_79b9_7f4a_7c15_u64;
        for dst in &mut dry {
            rng_state = rng_state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            *dst = ((rng_state >> 32) as f64) / (u32::MAX as f64) * 2.0 - 1.0;
        }
        let mut echo_res = vec![0.0_f64; n];
        for t in delay..n {
            echo_res[t] = 0.45 * dry[t - delay];
        }
        let max_lag = scaled_gcc_max_lag(n, 48_000.0);
        assert!(max_lag >= delay);
        let stats = detect_gcc_phat_cepstrum_peaks(&dry, &dry, &echo_res, &echo_res, 0, max_lag);
        assert_eq!(stats.top_lag, delay);
        assert!(
            stats.phat_z > 6.5,
            "200k delay Z-score too low: {}",
            stats.phat_z
        );

        let sr192_lag = scaled_gcc_max_lag(400_000, 192_000.0);
        assert!(sr192_lag <= GCC_MAX_FFT_LEN / 2 - 1_024);
    }

    #[test]
    fn test_120k_multiregime_lti_reflections_not_locked_out_as_modulation() {
        use super::super::super::{Pass1PhysicsHint, Pass1ProbeConfig, run_pass1_probe_with_hint};

        let n = 120_000_usize;
        let sr = 48_000.0_f64;
        let mut dry = vec![0.0_f64; n];
        let mut rng = 0x517C_C1B7_2722_0A95_u64;
        let mut next_u = || {
            rng = rng
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((rng >> 33) as f64) / ((1_u64 << 30) as f64) - 1.0
        };

        // Regime 1 [0..32768): stationary broadband.
        for v in &mut dry[..32_768] {
            *v = 0.25 * next_u();
        }
        // Regime 2 [32768..73568): 4 bursts + dry-silence decay gaps (60% active, 40% silence).
        let r2_block = (73_568 - 32_768) / 4;
        for b in 0..4 {
            let b0 = 32_768 + b * r2_block;
            let act = (r2_block * 6) / 10;
            for v in &mut dry[b0..b0 + act] {
                *v = 0.38 * next_u();
            }
        }
        // Regime 3 [73568..99968): swept broadband chirp + noise.
        for t in 73_568..99_968 {
            let frac = ((t - 73_568) as f64) / ((99_968 - 73_568) as f64);
            let f_hz = 80.0 + 4_200.0 * frac * frac;
            let phase = core::f64::consts::TAU * f_hz * ((t - 73_568) as f64) / sr;
            dry[t] = 0.22 * phase.sin() + 0.10 * next_u();
        }
        // Regime 4 [99968..120000): 5 contrast amplitude zones.
        let zone_len = (120_000 - 99_968) / 5;
        let gains = [0.08_f64, 0.20, 0.35, 0.14, 0.42];
        for (z, &g) in gains.iter().enumerate() {
            let z0 = 99_968 + z * zone_len;
            let z1 = if z == 4 { 120_000 } else { z0 + zone_len };
            for v in &mut dry[z0..z1] {
                *v = g * next_u();
            }
        }

        // Modal cabinet body (55 Hz + 1250 Hz) + stereo early reflections at [89, 144, 233, 377].
        let mut body_l = vec![0.0_f64; n];
        let mut body_r = vec![0.0_f64; n];
        let (r0, th0) = (0.994_f64, core::f64::consts::TAU * 55.0 / sr);
        let (r1, th1) = (0.960_f64, core::f64::consts::TAU * 1_250.0 / sr);
        let (s0, c0) = th0.sin_cos();
        let (s1, c1) = th1.sin_cos();
        let (mut m0_re, mut m0_im, mut m1_re, mut m1_im) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
        for t in 0..n {
            let x = dry[t];
            let n0_re = r0 * (c0 * m0_re - s0 * m0_im) + x;
            let n0_im = r0 * (s0 * m0_re + c0 * m0_im);
            (m0_re, m0_im) = (n0_re, n0_im);
            let n1_re = r1 * (c1 * m1_re - s1 * m1_im) + x;
            let n1_im = r1 * (s1 * m1_re + c1 * m1_im);
            (m1_re, m1_im) = (n1_re, n1_im);
            let base = 0.20 * x + 0.35 * (1.0 - r0) * m0_re;
            body_l[t] = base + 0.28 * (1.0 - r1) * m1_re;
            body_r[t] = base - 0.22 * (1.0 - r1) * m1_re;
        }
        let mut tgt_l = vec![0.0_f64; n];
        let mut tgt_r = vec![0.0_f64; n];
        for t in 0..n {
            let el1 = if t >= 89 { 0.24 * body_l[t - 89] } else { 0.0 };
            let el2 = if t >= 233 {
                -0.14 * body_l[t - 233]
            } else {
                0.0
            };
            let er1 = if t >= 144 {
                0.24 * body_r[t - 144]
            } else {
                0.0
            };
            let er2 = if t >= 377 {
                0.14 * body_r[t - 377]
            } else {
                0.0
            };
            tgt_l[t] = body_l[t] + el1 + el2;
            tgt_r[t] = body_r[t] + er1 + er2;
        }

        let lti_hint = Pass1PhysicsHint {
            confirmed_time_invariant: true,
            ..Pass1PhysicsHint::default()
        };
        for (label, hint_opt) in [("unhinted", None), ("confirmed_lti", Some(&lti_hint))] {
            let res = run_pass1_probe_with_hint(
                &dry,
                &dry,
                &tgt_l,
                &tgt_r,
                Pass1ProbeConfig {
                    sample_rate_hz: sr,
                    max_fir_taps: 128,
                    max_kautz_pairs: 32,
                    hint: hint_opt,
                },
            )
            .expect("120k multi-regime LTI probe must succeed");
            assert!(
                res.report.initial_esr_lin < 1.0e-4,
                "{label}: expected initial_esr_lin < 1e-4, got {}",
                res.report.initial_esr_lin
            );
            assert_eq!(
                res.report.estimated_loop_gain, 0.0,
                "{label}: passive FF reflections must keep g_loop == 0.0"
            );
            assert_eq!(res.model.transport_quads[0].g_loop, 0.0);
            assert_eq!(res.model.transport_quads[0].lfo_rate_hz, 0.0);
            let dl = [
                res.model.transport_quads[0].delay_samples[0],
                res.model.transport_quads[0].delay_samples[2],
            ];
            let dr = [
                res.model.transport_quads[0].delay_samples[1],
                res.model.transport_quads[0].delay_samples[3],
            ];
            assert!(
                dl.iter().any(|&d| (d - 89.0).abs() <= 1.0),
                "{label}: dl={dl:?}"
            );
            assert!(
                dl.iter().any(|&d| (d - 233.0).abs() <= 1.0),
                "{label}: dl={dl:?}"
            );
            assert!(
                dr.iter().any(|&d| (d - 144.0).abs() <= 1.0),
                "{label}: dr={dr:?}"
            );
            assert!(
                dr.iter().any(|&d| (d - 377.0).abs() <= 1.0),
                "{label}: dr={dr:?}"
            );
        }
    }
}
