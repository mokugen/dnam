//! Pass-1 Kautz candidate generation, dry-silent `T60` physical radius ceilings,
//! BIBO steady-state projection, and $\mathcal{H}_2$ pole normalization helpers
//! (`ref[dsp.op-m.init.log-octave-h2]`, `ref[dsp.op-m.kautz.pole-extraction]`).

use core::f64::consts::{LN_10, PI, TAU};

use crate::losses::certification::{GAP_PRERING_TRIM_MAX_SAMPLES, MIN_POST_T60_GAP_SAMPLES};
use crate::losses::{DRY_SILENCE_EPS, MIN_DRY_SILENT_GAP_SECS, POST_T60_GAP_AMP_RATIO};

use super::super::super::model::NUM_KAUTZ_PAIRS_ULTRA;

/// Minimum Kautz pole radius admitted by Pass-1 modal initialization.
pub(in super::super) const MIN_PASS1_KAUTZ_R: f64 = 0.25;
/// Maximum Kautz pole radius admitted by Pass-1 modal initialization (`ref[dsp.op-m.kautz.pole-extraction]`).
pub(crate) const MAX_PASS1_KAUTZ_R: f64 = 0.9992;
/// Minimum audible frequency boundary (Hz) for Pass-1/2 Kautz poles (`ref[train.pipeline.physics-probe]`).
pub(crate) const MIN_AUDIBLE_KAUTZ_HZ: f64 = 20.0;
/// Maximum audible frequency ceiling (Hz) for Pass-1/2 Kautz poles (`ref[train.pipeline.physics-probe]`).
pub(crate) const MAX_AUDIBLE_KAUTZ_HZ: f64 = 19_500.0;
/// Maximum Nyquist fraction for Pass-1/2 Kautz poles.
pub(crate) const MAX_AUDIBLE_KAUTZ_NYQ_FRAC: f64 = 0.42;
pub(super) const MIN_PHYS_KAUTZ_R_CEIL: f64 = 0.95;
const PHYS_DECAY_MARGIN_FACTOR: f64 = 2.0;
const MIN_PHYS_DECAY_BUDGET_SECS: f64 = 0.008;
pub(super) const MIN_BOUNDARY_POLE_R: f64 = 0.85;
/// Minimum modal residue norm magnitude required to retain a Kautz pair.
pub(super) const MIN_KAUTZ_RESIDUE_NORM: f64 = 5.0e-4;
/// Maximum probe window frames used for Pass-1 joint Kautz Cholesky fitting.
pub(super) const MAX_PASS1_KAUTZ_PROBE_FRAMES: usize = 24_000;
/// Maximum BIBO steady-state resonant peak gain `2 * b_gamma * |c| / (1 - r)` per Pass-1 Kautz pair (`< RAIL_OUTPUT_CEIL = 100.0`).
pub(super) const MAX_PASS1_KAUTZ_PEAK_GAIN: f64 = 48.0;
const _: () = assert!(
    MAX_PASS1_KAUTZ_PEAK_GAIN > 0.0
        && MAX_PASS1_KAUTZ_PEAK_GAIN < 100.0
        && MIN_AUDIBLE_KAUTZ_HZ >= 20.0
        && MAX_AUDIBLE_KAUTZ_HZ < 20_000.0
        && MAX_AUDIBLE_KAUTZ_NYQ_FRAC > 0.35
        && MAX_AUDIBLE_KAUTZ_NYQ_FRAC < 0.49
        && MIN_PHYS_KAUTZ_R_CEIL > 0.90
        && MIN_PHYS_KAUTZ_R_CEIL < MAX_PASS1_KAUTZ_R
        && PHYS_DECAY_MARGIN_FACTOR >= 1.5
        && MIN_PHYS_DECAY_BUDGET_SECS > 0.0
        && MIN_BOUNDARY_POLE_R > 0.5
        && MIN_BOUNDARY_POLE_R < MIN_PHYS_KAUTZ_R_CEIL
);

/// Returns canonical audible `(theta_min, theta_max)` bounds for Kautz modal pairs at `sample_rate_hz`.
#[inline]
#[must_use]
pub(crate) fn audible_kautz_theta_bounds(sample_rate_hz: f64) -> (f64, f64) {
    let sr = if sample_rate_hz.is_finite() && sample_rate_hz >= 8_000.0 {
        sample_rate_hz
    } else {
        48_000.0
    };
    let th_min = (TAU * MIN_AUDIBLE_KAUTZ_HZ / sr).clamp(0.0025, 0.25);
    let f_hi = MAX_AUDIBLE_KAUTZ_HZ.min(MAX_AUDIBLE_KAUTZ_NYQ_FRAC * sr);
    let th_max = (TAU * f_hi / sr).clamp(th_min + 0.05, PI - 0.05);
    (th_min, th_max)
}

/// Estimates a universal data-driven upper Kautz pole-radius ceiling from dry-silent gap `T60`
/// decay spans across both stereo channels so short-decay systems never hallucinate `0.9992`
/// phantom tails into silent gaps while genuinely long-tail systems keep `MAX_PASS1_KAUTZ_R`.
#[must_use]
pub(crate) fn estimate_physical_kautz_r_ceil(
    input_l: &[f64],
    input_r: &[f64],
    target_l: &[f64],
    target_r: &[f64],
    warmup: usize,
    sample_rate_hz: f64,
) -> f64 {
    let sr = if sample_rate_hz.is_finite() && sample_rate_hz >= 8_000.0 {
        sample_rate_hz
    } else {
        return MAX_PASS1_KAUTZ_R;
    };
    let min_gap = (sr * MIN_DRY_SILENT_GAP_SECS).round().max(1.0) as usize;
    let mut saw_gap = false;
    let mut max_decay_samples = 0_usize;

    for (dry, tgt) in [(input_l, target_l), (input_r, target_r)] {
        let n = dry.len().min(tgt.len());
        if n <= warmup {
            continue;
        }
        let (mut act_sum, mut act_cnt) = (0.0_f64, 0_usize);
        for i in warmup..n {
            let (d, y) = (dry[i], tgt[i]);
            if !d.is_finite() || !y.is_finite() {
                return MAX_PASS1_KAUTZ_R;
            }
            if d.abs() > DRY_SILENCE_EPS {
                act_sum += y;
                act_cnt += 1;
            }
        }
        if act_cnt == 0 {
            continue;
        }
        let act_mean = act_sum / (act_cnt as f64);
        let mut act_sq = 0.0_f64;
        for i in warmup..n {
            if dry[i].abs() > DRY_SILENCE_EPS {
                let d_ac = tgt[i] - act_mean;
                act_sq += d_ac * d_ac;
            }
        }
        let act_rms = (act_sq / (act_cnt as f64)).sqrt();
        if !act_rms.is_finite() || act_rms <= 1.0e-12 {
            continue;
        }
        let tau60 = POST_T60_GAP_AMP_RATIO * act_rms;
        let mut i = warmup;
        while i < n {
            if dry[i].abs() <= DRY_SILENCE_EPS {
                let s_dry = i;
                while i < n && dry[i].abs() <= DRY_SILENCE_EPS {
                    i += 1;
                }
                let e_dry = i;
                if e_dry - s_dry >= min_gap {
                    saw_gap = true;
                    let tail_e = if e_dry < n {
                        e_dry
                            .saturating_sub(GAP_PRERING_TRIM_MAX_SAMPLES)
                            .max(s_dry)
                    } else {
                        e_dry
                    };
                    let half = MIN_POST_T60_GAP_SAMPLES;
                    let span = 2 * half;
                    let tail_s = tail_e.saturating_sub(span);
                    let gap_dc = if tail_s >= s_dry && tail_e - tail_s == span {
                        let mid = tail_s + half;
                        let m1 = tgt[tail_s..mid].iter().sum::<f64>() / (half as f64);
                        let m2 = tgt[mid..tail_e].iter().sum::<f64>() / (half as f64);
                        let (mut lo_v, mut hi_v) = (f64::INFINITY, f64::NEG_INFINITY);
                        for &v in &tgt[tail_s..tail_e] {
                            lo_v = lo_v.min(v);
                            hi_v = hi_v.max(v);
                        }
                        let p2p = hi_v - lo_v;
                        if (m1 - m2).abs() <= 1.0e-5 * act_rms && p2p <= 0.1 * tau60 {
                            m2
                        } else {
                            0.0
                        }
                    } else {
                        0.0
                    };
                    let mut e_end = e_dry;
                    if e_dry < n {
                        let ring_lo = e_dry
                            .saturating_sub(GAP_PRERING_TRIM_MAX_SAMPLES)
                            .max(s_dry);
                        if let Some(first_ring) =
                            (ring_lo..e_dry).find(|&j| (tgt[j] - gap_dc).abs() > tau60)
                        {
                            e_end = first_ring;
                        }
                    }
                    let last_above = (s_dry..e_end)
                        .rev()
                        .find(|&j| (tgt[j] - gap_dc).abs() > tau60);
                    let s_t60 = last_above.map_or(s_dry, |idx| idx + 1);
                    if e_end.saturating_sub(s_t60) < MIN_POST_T60_GAP_SAMPLES {
                        return MAX_PASS1_KAUTZ_R;
                    }
                    max_decay_samples = max_decay_samples.max(s_t60 - s_dry);
                }
            } else {
                i += 1;
            }
        }
    }

    if !saw_gap {
        return MAX_PASS1_KAUTZ_R;
    }
    let budget = ((max_decay_samples as f64) * PHYS_DECAY_MARGIN_FACTOR)
        .max(MIN_PHYS_DECAY_BUDGET_SECS * sr);
    (-(3.0 * LN_10) / budget)
        .exp()
        .clamp(MIN_PHYS_KAUTZ_R_CEIL, MAX_PASS1_KAUTZ_R)
}

pub(super) fn kautz_sol_within_bibo_bounds(sol: &[f64], sanitized: &[(f64, f64, f64)]) -> bool {
    if sol.len() < 2 * sanitized.len() || sol.iter().any(|&v| !v.is_finite() || v.abs() > 4.0) {
        return false;
    }
    for (idx, &(r_eff, _, b_gamma)) in sanitized.iter().enumerate() {
        let c_mag = sol[2 * idx].hypot(sol[2 * idx + 1]);
        let peak_gain = 2.0 * b_gamma * c_mag / (1.0 - r_eff).max(1.0e-6);
        if !peak_gain.is_finite() || peak_gain > MAX_PASS1_KAUTZ_PEAK_GAIN {
            return false;
        }
    }
    true
}

pub(super) fn project_kautz_sol_bibo(sol: &[f64], sanitized: &[(f64, f64, f64)]) -> Vec<f64> {
    let mut out: Vec<f64> = sol
        .iter()
        .map(|&v| {
            if v.is_finite() {
                v.clamp(-4.0, 4.0)
            } else {
                0.0
            }
        })
        .collect();
    for (idx, &(r_eff, _, b_gamma)) in sanitized.iter().enumerate() {
        if 2 * idx + 1 >= out.len() {
            break;
        }
        let c_mag = out[2 * idx].hypot(out[2 * idx + 1]);
        let one_minus_r = (1.0 - r_eff).max(1.0e-6);
        let peak_gain = 2.0 * b_gamma * c_mag / one_minus_r;
        if peak_gain > MAX_PASS1_KAUTZ_PEAK_GAIN {
            let scale =
                MAX_PASS1_KAUTZ_PEAK_GAIN * one_minus_r / (2.0 * b_gamma * c_mag).max(1.0e-12);
            out[2 * idx] *= scale;
            out[2 * idx + 1] *= scale;
        }
    }
    out
}

/// Computes the $\mathcal{H}_2$-normalized input gain $b_\gamma = \sqrt{1 - r_{\text{eff}}^2}$
/// for a complex-conjugate Kautz pair (`ref[dsp.op-m.init.log-octave-h2]`).
#[inline]
#[must_use]
pub(in super::super) fn h2_norm_b_gamma(r_eff: f64) -> f64 {
    (1.0 - r_eff * r_eff).clamp(1.0e-4, 1.0).sqrt()
}

/// Evaluates one unit-excitation complex conjugate Kautz basis waveform `[0..n]` for `(r, theta)`.
#[must_use]
pub fn synth_kautz_unit_mode(r: f64, theta: f64, input: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let n = input.len();
    let (mut out_re, mut out_im) = (vec![0.0_f64; n], vec![0.0_f64; n]);
    let ar = r * theta.cos();
    let ai = r * theta.sin();
    let (mut sr, mut si) = (0.0_f64, 0.0_f64);
    for t in 0..n {
        let next_r = ar * sr - ai * si + input[t];
        let next_i = ai * sr + ar * si;
        sr = next_r;
        si = next_i;
        out_re[t] = sr;
        out_im[t] = si;
    }
    (out_re, out_im)
}

/// Complex-plane separation guard rejecting collinear duplicate poles (`|z1 - z2| < 0.012`).
#[inline]
#[must_use]
pub(crate) fn poles_too_close(r1: f64, th1: f64, r2: f64, th2: f64) -> bool {
    (r1 * th1.cos() - r2 * th2.cos()).hypot(r1 * th1.sin() - r2 * th2.sin()) < 0.012
}

/// Appends universal log-octave $\mathcal{H}_2$ Kautz candidate poles (`[40 Hz .. 0.38*fs]`
/// with band radii `0.975 / 0.92 / 0.86`) up to `k_cap`, skipping poles already close to an
/// existing candidate (`ref[dsp.op-m.init.log-octave-h2]`).
pub(crate) fn append_log_octave_h2_candidates(
    poles: &mut Vec<(f64, f64)>,
    sample_rate_hz: f64,
    k_cap: usize,
) {
    if poles.len() >= k_cap || k_cap == 0 {
        return;
    }
    let sr = sample_rate_hz.max(8_000.0);
    let f_lo = 40.0_f64;
    let f_hi = (0.38 * sr).min(MAX_AUDIBLE_KAUTZ_HZ).max(f_lo * 2.0);
    let (th_min, th_max) = audible_kautz_theta_bounds(sr);
    let ratio = f_hi / f_lo;
    let n_grid = k_cap.max(NUM_KAUTZ_PAIRS_ULTRA);
    for idx in 0..n_grid {
        if poles.len() >= k_cap {
            break;
        }
        let frac = if n_grid <= 1 {
            0.0
        } else {
            (idx as f64) / ((n_grid - 1) as f64)
        };
        let fc_hz = f_lo * ratio.powf(frac);
        let theta = (TAU * fc_hz / sr).clamp(th_min, th_max);
        let r = if fc_hz < 180.0 {
            0.975
        } else if fc_hz < 1_500.0 {
            0.92
        } else {
            0.86
        };
        if !poles.iter().any(|&(pr, pt)| {
            poles_too_close(pr, pt, r, theta)
                || ((pt - theta).abs() < 0.025 && (pr - r).abs() < 0.12)
        }) {
            poles.push((r, theta));
        }
    }
}
