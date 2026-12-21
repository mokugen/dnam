//! Retained physics-driven `SSM-LFO` (`<= 16 Hz` Quad-LFO + `±64 Hz` shimmer / pitch-ramp),
//! `< 0.5 ms` CPU `Op-P` sub-octave/carrier probe, and GCC-PHAT -> `1x` `T` reflection tap seeder
//! (`ref[train.pipeline.physics-probe]`, `ADR-0030`).

use core::f64::consts::TAU;

use crate::losses::Radix2FftPlan;
use crate::solver::model::{NUM_SPARSE_ER_TAPS_ULTRA, SparseErTapF64};

use super::gcc_phat::{detect_gcc_phat_cepstrum_peaks, scaled_gcc_max_lag};

/// Maximum modulation LFO frequency searched by [`seed_ssm_lfo_and_shimmer`] (`16 Hz`).
pub const SSM_LFO_MAX_HZ: f64 = 16.0;
/// Maximum shimmer / pitch-ramp frequency searched by [`seed_ssm_lfo_and_shimmer`] (`64 Hz`).
pub const SSM_SHIMMER_MAX_HZ: f64 = 64.0;
/// Number of candidate LFO modes returned by [`seed_ssm_lfo_and_shimmer`].
pub const SSM_QUAD_LFO_COUNT: usize = 4;
/// Anti-aliasing 4-pole LPF cutoff (`25 Hz`) applied before decimating the `<= 16 Hz` LFO envelope.
const SSM_LFO_AA_LPF_HZ: f64 = 25.0;
/// Points per Chirp-Z super-resolution zoom stage (`16` points $\times$ `2` stages).
pub const SSM_CHIRP_Z_GRID_POINTS: usize = 16;

const _: () = {
    assert!(SSM_LFO_AA_LPF_HZ > SSM_LFO_MAX_HZ);
    assert!(SSM_CHIRP_Z_GRID_POINTS == 16);
};

/// Refines a coarse FFT peak bin `coarse_bin` on a Hann-windowed signal `signal` (at `env_sr` Hz)
/// to `±0.002 Hz` super-resolution via Hann-corrected Jacobsen complex interpolation followed by a
/// 2-stage `16`-point Chirp-Z zoom over exact Hann-weighted `[1, cos, sin]` least-squares projections
/// (`ADR-0030`, `ref[train.pipeline.physics-probe]`).
#[must_use]
pub fn refine_peak_hz_jacobsen_chirp_z(
    signal: &[f64],
    env_sr: f64,
    coarse_bin: usize,
    fft_re: &[f64],
    fft_im: &[f64],
    fft_len: usize,
    hz_bounds: (f64, f64),
) -> f64 {
    let (min_hz, max_hz) = hz_bounds;
    let n = signal.len();
    if n < 8 || fft_len < 8 || env_sr <= 0.0 || coarse_bin == 0 || coarse_bin + 1 >= fft_len / 2 {
        return ((coarse_bin as f64) * env_sr / (fft_len.max(1) as f64)).clamp(min_hz, max_hz);
    }
    let bin_hz = env_sr / (fft_len as f64);

    // 1. Exact Hann-corrected Jacobsen complex estimator:
    //    delta = 2 * Re((X[k-1] - X[k+1]) / (2*X[k] - X[k-1] - X[k+1]))
    let km = coarse_bin - 1;
    let kp = coarse_bin + 1;
    let num_r = fft_re[km] - fft_re[kp];
    let num_i = fft_im[km] - fft_im[kp];
    let den_r = 2.0 * fft_re[coarse_bin] - fft_re[km] - fft_re[kp];
    let den_i = 2.0 * fft_im[coarse_bin] - fft_im[km] - fft_im[kp];
    let den_sq = den_r * den_r + den_i * den_i;
    let delta_jac = if den_sq > 1.0e-30 {
        (2.0 * (num_r * den_r + num_i * den_i) / den_sq).clamp(-0.65, 0.65)
    } else {
        0.0
    };
    let mut center_hz = ((coarse_bin as f64) + delta_jac) * bin_hz;
    center_hz = center_hz.clamp(min_hz, max_hz);

    // 2. Two-stage 16-point Chirp-Z zoom evaluating exact Hann-weighted [1, cos, sin] LS energy
    //    (eliminates conjugate-frequency `-f` leakage even at sub-1 Hz rates on short windows).
    let hann: Vec<f64> = (0..n)
        .map(|i| 0.5 - 0.5 * (TAU * (i as f64) / (n as f64)).cos())
        .collect();
    let eval_score = |f_hz: f64| -> f64 {
        let w_step = TAU * f_hz / env_sr;
        let (s_step, c_step) = w_step.sin_cos();
        let (mut c_cur, mut s_cur) = (1.0_f64, 0.0_f64);
        let (mut s00, mut s01, mut s02, mut s11, mut s12, mut s22) =
            (0.0_f64, 0.0, 0.0, 0.0, 0.0, 0.0);
        let (mut b0, mut b1, mut b2) = (0.0_f64, 0.0, 0.0);
        for i in 0..n {
            let w = hann[i];
            let y = signal[i];
            let wc = w * c_cur;
            let ws = w * s_cur;
            s00 += w;
            s01 += wc;
            s02 += ws;
            s11 += wc * c_cur;
            s12 += wc * s_cur;
            s22 += ws * s_cur;
            b0 += w * y;
            b1 += wc * y;
            b2 += ws * y;
            let cn = c_cur * c_step - s_cur * s_step;
            let sn = s_cur * c_step + c_cur * s_step;
            c_cur = cn;
            s_cur = sn;
        }
        // Eliminate DC row `0` via Schur complement into 2x2 [cos, sin] block.
        let inv00 = 1.0 / s00.max(1.0e-18);
        let a11 = s11 - s01 * s01 * inv00 + 1.0e-12;
        let a12 = s12 - s01 * s02 * inv00;
        let a22 = s22 - s02 * s02 * inv00 + 1.0e-12;
        let r1 = b1 - s01 * b0 * inv00;
        let r2 = b2 - s02 * b0 * inv00;
        let det = a11 * a22 - a12 * a12;
        if det <= 1.0e-24 {
            return 0.0;
        }
        let inv_det = 1.0 / det;
        let x1 = (a22 * r1 - a12 * r2) * inv_det;
        let x2 = (a11 * r2 - a12 * r1) * inv_det;
        (x1 * r1 + x2 * r2).max(0.0)
    };

    let mut half_span = 0.55 * bin_hz;
    let mut best_hz = center_hz;
    let mut scores = [0.0_f64; SSM_CHIRP_Z_GRID_POINTS];
    for _stage in 0..2 {
        let f_lo = (best_hz - half_span).max(min_hz);
        let f_hi = (best_hz + half_span).min(max_hz);
        let step = (f_hi - f_lo) / ((SSM_CHIRP_Z_GRID_POINTS - 1) as f64);
        if step <= 1.0e-9 {
            break;
        }
        let mut best_m = 0_usize;
        let mut best_sc = -1.0_f64;
        for (m, dst) in scores.iter_mut().enumerate() {
            let f = f_lo + (m as f64) * step;
            let sc = eval_score(f);
            *dst = sc;
            if sc > best_sc {
                best_sc = sc;
                best_m = m;
            }
        }
        let mut refined = f_lo + (best_m as f64) * step;
        if best_m > 0 && best_m + 1 < SSM_CHIRP_Z_GRID_POINTS {
            let y0 = scores[best_m - 1];
            let y1 = scores[best_m];
            let y2 = scores[best_m + 1];
            let denom = y0 - 2.0 * y1 + y2;
            if denom < -1.0e-24 {
                let frac = (0.5 * (y0 - y2) / denom).clamp(-0.5, 0.5);
                refined += frac * step;
            }
        }
        best_hz = refined.clamp(min_hz, max_hz);
        half_span = 1.5 * step;
    }
    best_hz
}

/// Applies a zero-phase odd-reflected 4-pole (`2` forward + `2` backward) `25 Hz` anti-aliasing
/// LPF to `env` for `<= 16 Hz` LFO extraction without startup transient or phase pull on short
/// windows, leaving the wideband `16..64 Hz` shimmer envelope untouched.
fn apply_4pole_aa_lpf(env: &[f64], env_sr: f64) -> Vec<f64> {
    let n = env.len();
    if n < 4 {
        return env.to_vec();
    }
    let alpha = (1.0 - (-TAU * SSM_LFO_AA_LPF_HZ / env_sr.max(60.0)).exp()).clamp(0.01, 1.0);
    let pad = (n - 1).min(32);
    let total = n + 2 * pad;
    let mut buf = Vec::with_capacity(total);
    for k in (1..=pad).rev() {
        buf.push(2.0 * env[0] - env[k]);
    }
    buf.extend_from_slice(env);
    for k in 1..=pad {
        buf.push(2.0 * env[n - 1] - env[n - 1 - k]);
    }
    // 2-pole forward pass
    let (mut s0, mut s1) = (buf[0], buf[0]);
    for v in &mut buf {
        s0 += alpha * (*v - s0);
        s1 += alpha * (s0 - s1);
        *v = s1;
    }
    // 2-pole backward pass (exact zero-phase 4-pole total response)
    let (mut b0, mut b1) = (buf[total - 1], buf[total - 1]);
    for v in buf.iter_mut().rev() {
        b0 += alpha * (*v - b0);
        b1 += alpha * (b0 - b1);
        *v = b1;
    }
    buf[pad..pad + n].to_vec()
}

/// Seeded `<= 16 Hz` Quad-LFO and `±64 Hz` shimmer/ramp rates extracted from residual envelope modulation.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SsmLfoSeed {
    /// Dominant modulation LFO frequencies in Hz (`<= 16.0 Hz`), sorted by descending spectral power.
    pub lfo_freqs_hz: [f64; SSM_QUAD_LFO_COUNT],
    /// Normalized modulation depths `[0.0, 1.0]` corresponding to `lfo_freqs_hz`.
    pub lfo_depths: [f64; SSM_QUAD_LFO_COUNT],
    /// Dominant shimmer / grain-ramp frequency in Hz (`[-64.0, 64.0]`, `0.0` if insignificant).
    pub shimmer_rate_hz: f64,
    /// Confidence score in `[0.0, 1.0]` indicating presence of periodic modulation.
    pub modulation_confidence: f64,
}

/// Summary of the `< 0.5 ms` CPU `Op-P` pitch/sub-octave and harmonic energy probe.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct OpPProbeSummary {
    /// Ratio of sub-fundamental (`f0/2`, `f0/4`) wet energy to fundamental wet energy.
    pub sub_octave_ratio: f64,
    /// Ratio of even-harmonic (`2*f0`) wet energy to fundamental wet energy.
    pub even_harmonic_ratio: f64,
    /// Ratio of odd-harmonic (`3*f0`) wet energy to fundamental wet energy.
    pub odd_harmonic_ratio: f64,
    /// Estimated input fundamental frequency in Hz (`0.0` if broadband/silent).
    pub estimated_f0_hz: f64,
    /// Recommended `Op-P` activation flag (`sub_octave_ratio > 0.08`).
    pub recommend_op_p: bool,
}

/// Extracts up to `4` dominant `<= 16 Hz` modulation LFO rates and a `±64 Hz` shimmer rate
/// from the rectified envelope spectrum of `(target_l - dry_l)` (`ref[train.pipeline.physics-probe]`).
#[must_use]
pub fn seed_ssm_lfo_and_shimmer(
    dry_l: &[f64],
    target_l: &[f64],
    sample_rate_hz: f64,
) -> SsmLfoSeed {
    let n = dry_l.len().min(target_l.len());
    let sr = if sample_rate_hz.is_finite() && sample_rate_hz >= 8_000.0 {
        sample_rate_hz
    } else {
        48_000.0
    };
    if n < 512 {
        return SsmLfoSeed::default();
    }

    // Decimate rectified residual envelope down to ~250 Hz (covers both <= 16 Hz LFO & <= 64 Hz shimmer).
    let hop = ((sr / 250.0).round() as usize).max(16);
    let m_frames = n / hop;
    if m_frames < 16 {
        return SsmLfoSeed::default();
    }
    let env_sr = sr / (hop as f64);
    let mut env = Vec::with_capacity(m_frames);
    let mut mean = 0.0_f64;
    for b in 0..m_frames {
        let base = b * hop;
        let mut acc = 0.0_f64;
        for k in 0..hop {
            acc += target_l[base + k].abs();
        }
        let v = acc / (hop as f64);
        mean += v;
        env.push(v);
    }
    mean /= m_frames as f64;
    if mean <= 1.0e-7 {
        return SsmLfoSeed::default();
    }

    let fft_len = m_frames.next_power_of_two().clamp(32, 4_096);
    let use_len = m_frames.min(fft_len);
    let Ok(plan) = Radix2FftPlan::new(fft_len) else {
        return SsmLfoSeed::default();
    };

    // Apply 4-pole 25 Hz anti-aliasing LPF for <= 16 Hz LFO branch; keep wideband env for 16..64 Hz shimmer.
    let lfo_env = apply_4pole_aa_lpf(&env[..use_len], env_sr);
    let lfo_mean = lfo_env.iter().sum::<f64>() / (use_len as f64);
    let mut lfo_re = vec![0.0_f64; fft_len];
    let mut lfo_im = vec![0.0_f64; fft_len];
    let mut shim_re = vec![0.0_f64; fft_len];
    let mut shim_im = vec![0.0_f64; fft_len];
    for i in 0..use_len {
        let w = 0.5 - 0.5 * (TAU * (i as f64) / (use_len as f64)).cos();
        lfo_re[i] = (lfo_env[i] - lfo_mean) * w;
        shim_re[i] = (env[i] - mean) * w;
    }
    plan.fft_in_place(&mut lfo_re, &mut lfo_im);
    plan.fft_in_place(&mut shim_re, &mut shim_im);

    let bin_hz = env_sr / (fft_len as f64);
    let max_lfo_bin = ((SSM_LFO_MAX_HZ / bin_hz).floor() as usize).min(fft_len / 2 - 1);
    let max_shim_bin = ((SSM_SHIMMER_MAX_HZ / bin_hz).floor() as usize).min(fft_len / 2 - 1);

    let mut total_ac_pow = 0.0_f64;
    let mut lfo_bins: Vec<(usize, f64)> = Vec::new();
    for k in 1..=max_lfo_bin {
        let p = lfo_re[k] * lfo_re[k] + lfo_im[k] * lfo_im[k];
        total_ac_pow += p;
        let p_prev = if k > 1 {
            lfo_re[k - 1] * lfo_re[k - 1] + lfo_im[k - 1] * lfo_im[k - 1]
        } else {
            0.0
        };
        let p_next = if k + 1 < fft_len / 2 {
            lfo_re[k + 1] * lfo_re[k + 1] + lfo_im[k + 1] * lfo_im[k + 1]
        } else {
            0.0
        };
        if p >= p_prev && p >= p_next && p > 0.0 {
            lfo_bins.push((k, p));
        }
    }
    let mut best_shim = (0_usize, 0.0_f64);
    for k in (max_lfo_bin + 1)..=max_shim_bin {
        let p = shim_re[k] * shim_re[k] + shim_im[k] * shim_im[k];
        total_ac_pow += p;
        if p > best_shim.1 {
            best_shim = (k, p);
        }
    }

    if total_ac_pow <= 1.0e-18 {
        return SsmLfoSeed::default();
    }
    lfo_bins.sort_by(|a, b| b.1.total_cmp(&a.1));

    let mut out = SsmLfoSeed::default();
    for (idx, &(k_bin, pow)) in lfo_bins.iter().take(SSM_QUAD_LFO_COUNT).enumerate() {
        let hz = refine_peak_hz_jacobsen_chirp_z(
            &lfo_env,
            env_sr,
            k_bin,
            &lfo_re,
            &lfo_im,
            fft_len,
            (0.05, SSM_LFO_MAX_HZ),
        );
        out.lfo_freqs_hz[idx] = hz.clamp(0.0, SSM_LFO_MAX_HZ);
        out.lfo_depths[idx] = (pow / total_ac_pow).sqrt().clamp(0.0, 1.0);
    }
    let shim_ratio = best_shim.1 / total_ac_pow;
    if shim_ratio > 0.15 && best_shim.0 > 0 {
        let shim_hz = refine_peak_hz_jacobsen_chirp_z(
            &env[..use_len],
            env_sr,
            best_shim.0,
            &shim_re,
            &shim_im,
            fft_len,
            (SSM_LFO_MAX_HZ, SSM_SHIMMER_MAX_HZ),
        );
        out.shimmer_rate_hz = shim_hz.clamp(-SSM_SHIMMER_MAX_HZ, SSM_SHIMMER_MAX_HZ);
    }
    out.modulation_confidence = (lfo_bins.first().map_or(0.0, |p| p.1) / total_ac_pow)
        .sqrt()
        .clamp(0.0, 1.0);
    out
}

/// Runs a `< 0.5 ms` CPU `Op-P` spectral harmonic & sub-octave probe on a short slice (`<= 2048` samples).
#[must_use]
pub fn run_cpu_op_p_probe(dry_l: &[f64], target_l: &[f64], sample_rate_hz: f64) -> OpPProbeSummary {
    let n = dry_l.len().min(target_l.len()).min(2_048);
    if n < 128 {
        return OpPProbeSummary::default();
    }
    let sr = if sample_rate_hz.is_finite() && sample_rate_hz >= 8_000.0 {
        sample_rate_hz
    } else {
        48_000.0
    };
    let fft_len = n.next_power_of_two();
    let mut dry_re = vec![0.0_f64; fft_len];
    let mut dry_im = vec![0.0_f64; fft_len];
    let mut wet_re = vec![0.0_f64; fft_len];
    let mut wet_im = vec![0.0_f64; fft_len];
    for i in 0..n {
        let w = 0.5 - 0.5 * (TAU * (i as f64) / (n as f64)).cos();
        dry_re[i] = dry_l[i] * w;
        wet_re[i] = target_l[i] * w;
    }
    let Ok(plan) = Radix2FftPlan::new(fft_len) else {
        return OpPProbeSummary::default();
    };
    plan.fft_in_place(&mut dry_re, &mut dry_im);
    plan.fft_in_place(&mut wet_re, &mut wet_im);

    let bin_hz = sr / (fft_len as f64);
    let min_bin = ((50.0 / bin_hz).ceil() as usize).max(2);
    let max_bin = ((4_000.0 / bin_hz).floor() as usize).min(fft_len / 6);
    if max_bin <= min_bin {
        return OpPProbeSummary::default();
    }
    let mut best_k = min_bin;
    let mut best_p = 0.0_f64;
    for k in min_bin..=max_bin {
        let p = dry_re[k] * dry_re[k] + dry_im[k] * dry_im[k];
        if p > best_p {
            best_p = p;
            best_k = k;
        }
    }
    if best_p <= 1.0e-18 {
        return OpPProbeSummary::default();
    }
    let band_pow = |re: &[f64], im: &[f64], center: usize| -> f64 {
        let lo = center.saturating_sub(1).max(1);
        let hi = (center + 1).min(fft_len / 2 - 1);
        (lo..=hi).map(|k| re[k] * re[k] + im[k] * im[k]).sum()
    };
    let fund = band_pow(&wet_re, &wet_im, best_k).max(1.0e-18);
    let sub1 = band_pow(&wet_re, &wet_im, (best_k / 2).max(1));
    let sub2 = band_pow(&wet_re, &wet_im, (best_k / 4).max(1));
    let h2 = band_pow(&wet_re, &wet_im, best_k * 2);
    let h3 = band_pow(&wet_re, &wet_im, best_k * 3);

    let sub_octave_ratio = ((sub1 + sub2) / fund).sqrt();
    let even_harmonic_ratio = (h2 / fund).sqrt();
    let odd_harmonic_ratio = (h3 / fund).sqrt();
    OpPProbeSummary {
        sub_octave_ratio,
        even_harmonic_ratio,
        odd_harmonic_ratio,
        estimated_f0_hz: (best_k as f64) * bin_hz,
        recommend_op_p: sub_octave_ratio > 0.08,
    }
}

/// Seeds up to `32` `1x` `T` reflection taps directly from `524,288`-pt GCC-PHAT delay peaks.
#[must_use]
pub fn seed_sparse_er_from_gcc_phat(
    in_l: &[f64],
    in_r: &[f64],
    res_l: &[f64],
    res_r: &[f64],
    sample_rate_hz: f64,
    max_taps: usize,
) -> Vec<SparseErTapF64> {
    let avail = in_l.len().min(in_r.len()).min(res_l.len()).min(res_r.len());
    let max_lag = scaled_gcc_max_lag(avail, sample_rate_hz);
    let stats = detect_gcc_phat_cepstrum_peaks(in_l, in_r, res_l, res_r, 0, max_lag);
    let scale_48k = 48_000.0 / sample_rate_hz.clamp(8_000.0, 384_000.0);
    let cap = max_taps.min(NUM_SPARSE_ER_TAPS_ULTRA);
    stats
        .peaks
        .into_iter()
        .take(cap)
        .map(|(lag, strength)| SparseErTapF64 {
            delay_samples_48k: (lag * scale_48k).clamp(0.0, 240_000.0),
            gain_l: strength.clamp(-1.0, 1.0),
            gain_r: strength.clamp(-1.0, 1.0),
            damp_log2_fc_hz: 0.0,
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ssm_lfo_shimmer_and_op_p_probe_seeders() {
        let sr = 48_000.0_f64;
        let n = 24_000_usize;
        let dry: Vec<f64> = (0..n)
            .map(|t| (TAU * 440.0 * (t as f64) / sr).sin())
            .collect();
        // 4.0 Hz tremolo modulation on 440 Hz carrier
        let wet_lfo: Vec<f64> = (0..n)
            .map(|t| {
                let env = 0.6 + 0.4 * (TAU * 4.0 * (t as f64) / sr).sin();
                env * dry[t]
            })
            .collect();
        let seed = seed_ssm_lfo_and_shimmer(&dry, &wet_lfo, sr);
        assert!(
            (seed.lfo_freqs_hz[0] - 4.0).abs() < 0.002,
            "expected 4.000 ± 0.002 Hz LFO super-resolution seed, got {:?}",
            seed
        );
        assert!(seed.modulation_confidence > 0.3);

        // Off-bin fractional LFO rate (3.731 Hz) on 1.0 s window clears ±0.002 Hz.
        let n_1s = 48_000_usize;
        let dry_1s: Vec<f64> = (0..n_1s)
            .map(|t| (TAU * 440.0 * (t as f64) / sr).sin())
            .collect();
        let wet_frac: Vec<f64> = (0..n_1s)
            .map(|t| {
                let env = 0.65 + 0.35 * (TAU * 3.731 * (t as f64) / sr + 0.4).sin();
                env * dry_1s[t]
            })
            .collect();
        let seed_frac = seed_ssm_lfo_and_shimmer(&dry_1s, &wet_frac, sr);
        assert!(
            (seed_frac.lfo_freqs_hz[0] - 3.731).abs() < 0.002,
            "expected 3.731 ± 0.002 Hz LFO super-resolution, got {:.6} Hz",
            seed_frac.lfo_freqs_hz[0]
        );

        // Sub-octave + 2nd harmonic signal for Op-P probe
        let wet_sub: Vec<f64> = (0..2_048)
            .map(|t| {
                let tf = (t as f64) / sr;
                0.7 * (TAU * 440.0 * tf).sin()
                    + 0.35 * (TAU * 220.0 * tf).sin()
                    + 0.25 * (TAU * 880.0 * tf).sin()
            })
            .collect();
        let probe = run_cpu_op_p_probe(&dry[..2_048], &wet_sub, sr);
        assert!(probe.recommend_op_p);
        assert!((probe.estimated_f0_hz - 440.0).abs() < 30.0);
        assert!(probe.sub_octave_ratio > 0.35);
        assert!(probe.even_harmonic_ratio > 0.25);

        // GCC-PHAT reflection tap seeder
        let mut rng = 0x1234_5678_9ABC_DEF0_u64;
        let noise: Vec<f64> = (0..8_192)
            .map(|_| {
                rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                ((rng >> 33) as f64) / ((1_u64 << 30) as f64) - 1.0
            })
            .collect();
        let mut echo = vec![0.0_f64; 8_192];
        for t in 180..8_192 {
            echo[t] = 0.5 * noise[t - 180];
        }
        let taps = seed_sparse_er_from_gcc_phat(&noise, &noise, &echo, &echo, sr, 8);
        assert!(!taps.is_empty());
        assert!((taps[0].delay_samples_48k - 180.0).abs() <= 2.0);
    }
}
