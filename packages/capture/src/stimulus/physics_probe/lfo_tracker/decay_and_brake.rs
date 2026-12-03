#![forbid(unsafe_code)]
//! Monotone optical-compressor settling decay basis `[1, e^{-t/tau}, e^{-2t/tau}]` + golden-section
//! `tau` detrender and steady-state `[M/2..M)` tail-retry `0 Hz` Brake guard
//! (`lfo_tracker::decay_and_brake`).

use core::f64::consts::TAU;

use super::glrt_ols::{StreamPeak, extract_stream_peaks_glrt, solve_ols};
use super::observables::{SR_DECIM_HZ, StreamKind};

const MONOTONE_BINS: usize = 16;
const MONOTONE_UNIFORM_FRAC: f64 = 0.90;
const DECAY_DETREND_MIN_R2: f64 = 0.85;
const DECAY_TAU_MIN_S: f64 = 0.03;
const DECAY_TAU_MAX_S: f64 = 8.0;
const BRAKE_TAIL_PERSIST_MIN_RATIO: f64 = 0.15;
const BRAKE_MIN_HEAD_AMP: f64 = 0.06;
const BRAKE_MIN_HEAD_REL_MAX: f64 = 0.20;
const BRAKE_MIN_WET_TAIL_ENERGY_RATIO: f64 = 0.20;

const _: () = assert!(
    MONOTONE_BINS >= 12
        && MONOTONE_UNIFORM_FRAC >= 0.85
        && DECAY_DETREND_MIN_R2 >= 0.75
        && DECAY_TAU_MIN_S < DECAY_TAU_MAX_S
        && BRAKE_TAIL_PERSIST_MIN_RATIO == 0.15
        && BRAKE_MIN_HEAD_AMP > 0.0
);

fn demean_slice(vals: &[f64]) -> Vec<f64> {
    let mean = vals.iter().sum::<f64>() / (vals.len().max(1) as f64);
    vals.iter().map(|&v| v - mean).collect()
}

fn solve_3x3(mut a: [[f64; 3]; 3], mut b: [f64; 3]) -> Option<[f64; 3]> {
    for col in 0..3 {
        let piv = (col..3).max_by(|&r1, &r2| a[r1][col].abs().total_cmp(&a[r2][col].abs()))?;
        if a[piv][col].abs() <= 1.0e-14 {
            return None;
        }
        a.swap(col, piv);
        b.swap(col, piv);
        let inv = 1.0 / a[col][col];
        for row in (col + 1)..3 {
            let f = a[row][col] * inv;
            for k in col..3 {
                a[row][k] -= f * a[col][k];
            }
            b[row] -= f * b[col];
        }
    }
    let x2 = b[2] / a[2][2];
    let x1 = (b[1] - a[1][2] * x2) / a[1][1];
    let x0 = (b[0] - a[0][1] * x1 - a[0][2] * x2) / a[0][0];
    Some([x0, x1, x2])
}

fn fit_double_exp_tau(
    vals: &[f64],
    mean_y: f64,
    var_sum: f64,
    tau_s: f64,
) -> (f64, Option<[f64; 3]>) {
    let n = vals.len();
    let (mut a, mut b) = ([[0.0_f64; 3]; 3], [0.0_f64; 3]);
    let mut sy2 = 0.0_f64;
    for (i, &y) in vals.iter().enumerate() {
        let e1 = (-(i as f64) / (SR_DECIM_HZ * tau_s)).exp();
        let row = [1.0, e1, e1 * e1];
        sy2 += (y - mean_y) * (y - mean_y);
        for r in 0..3 {
            b[r] += row[r] * y;
            for c in 0..3 {
                a[r][c] += row[r] * row[c];
            }
        }
    }
    let _ = sy2;
    for (r, row) in a.iter_mut().enumerate() {
        row[r] += 1.0e-9 * (n as f64);
    }
    let Some(c) = solve_3x3(a, b) else {
        return (0.0, None);
    };
    let mut rss = 0.0_f64;
    for (i, &y) in vals.iter().enumerate() {
        let e1 = (-(i as f64) / (SR_DECIM_HZ * tau_s)).exp();
        let pred = c[0] + c[1] * e1 + c[2] * e1 * e1;
        let err = y - pred;
        rss += err * err;
    }
    let r2 = 1.0 - rss / var_sum.max(1.0e-18);
    (r2, Some(c))
}

/// Checks coarse monotonicity (`>= 90%` uniform step sign across 16 windows) and removes
/// `[1, e^{-t/tau}, e^{-2t/tau}]` settling curves (`R^2 >= 0.85`), leaving oscillating slow LFOs intact.
#[must_use]
pub(super) fn detrend_monotone_settling_decay(vals: &[f64]) -> Vec<f64> {
    let n = vals.len();
    if n < 128 {
        return vals.to_vec();
    }
    let mean_y = vals.iter().sum::<f64>() / (n as f64);
    let var_sum: f64 = vals.iter().map(|&y| (y - mean_y) * (y - mean_y)).sum();
    let std_y = (var_sum / (n as f64)).sqrt();
    if std_y <= 1.0e-12 {
        return vals.to_vec();
    }

    let step = n / MONOTONE_BINS;
    let bin_means: Vec<f64> = (0..MONOTONE_BINS)
        .map(|k| {
            let s = &vals[k * step..(k + 1) * step];
            s.iter().sum::<f64>() / (s.len() as f64)
        })
        .collect();
    let eps = 1.0e-3 * std_y;
    let (mut pos, mut neg) = (0_usize, 0_usize);
    for w in bin_means.windows(2) {
        let d = w[1] - w[0];
        if d > eps {
            pos += 1;
        } else if d < -eps {
            neg += 1;
        }
    }
    let tot = pos + neg;
    if tot < 6 || (pos.max(neg) as f64) < MONOTONE_UNIFORM_FRAC * (tot as f64) {
        return vals.to_vec();
    }

    let mut lo = DECAY_TAU_MIN_S.ln();
    let mut hi = DECAY_TAU_MAX_S.ln();
    let inv_phi = 0.5 * (5.0_f64.sqrt() - 1.0);
    let mut c = hi - inv_phi * (hi - lo);
    let mut d = lo + inv_phi * (hi - lo);
    let mut fc = fit_double_exp_tau(vals, mean_y, var_sum, c.exp()).0;
    let mut fd = fit_double_exp_tau(vals, mean_y, var_sum, d.exp()).0;
    for _ in 0..16 {
        if fc < fd {
            lo = c;
            c = d;
            fc = fd;
            d = lo + inv_phi * (hi - lo);
            fd = fit_double_exp_tau(vals, mean_y, var_sum, d.exp()).0;
        } else {
            hi = d;
            d = c;
            fd = fc;
            c = hi - inv_phi * (hi - lo);
            fc = fit_double_exp_tau(vals, mean_y, var_sum, c.exp()).0;
        }
    }
    let best_tau = (0.5 * (lo + hi)).exp();
    let (r2, Some(coeffs)) = fit_double_exp_tau(vals, mean_y, var_sum, best_tau) else {
        return vals.to_vec();
    };
    if r2 < DECAY_DETREND_MIN_R2 {
        return vals.to_vec();
    }
    let resid: Vec<f64> = vals
        .iter()
        .enumerate()
        .map(|(i, &y)| {
            let e1 = (-(i as f64) / (SR_DECIM_HZ * best_tau)).exp();
            y - (coeffs[0] + coeffs[1] * e1 + coeffs[2] * e1 * e1)
        })
        .collect();
    demean_slice(&resid)
}

fn joint_amps_on_slice(slice: &[f64], freqs_hz: &[f64]) -> Vec<f64> {
    let dem = demean_slice(slice);
    solve_ols(&dem, freqs_hz).map_or_else(|| vec![0.0; freqs_hz.len()], |s| s.amps)
}

/// Evaluates pre-detrended `vals` for GLRT peaks and checks steady-state tail persistence (`a_tail >= 0.15 * a_head`).
/// When any early tone decays away while wet energy persists, marks `brake_detected = true` and
/// retries GLRT/BIC cleanly on the steady-state tail `[M/2..M)`.
pub(super) fn extract_stream_peaks_with_brake_guard(
    vals: &[f64],
    wet_p_dec: &[f64],
    min_std: f64,
    stream_idx: usize,
    stream_kind: StreamKind,
    dry_band_logs: Option<&[Vec<f64>; 4]>,
    check_dry_coherence: bool,
) -> (Vec<StreamPeak>, bool, bool) {
    let initial = extract_stream_peaks_glrt(
        vals,
        min_std,
        stream_idx,
        stream_kind,
        dry_band_logs,
        check_dry_coherence,
    );
    let m = vals.len();
    if initial.is_empty() || m < 192 || wet_p_dec.len() < m {
        return (initial, false, false);
    }
    let third = m / 3;
    let wp_h: f64 = wet_p_dec[..third].iter().sum();
    let wp_t: f64 = wet_p_dec[m - third..].iter().sum();
    if wp_t < BRAKE_MIN_WET_TAIL_ENERGY_RATIO * wp_h.max(1.0e-12) {
        return (initial, false, false);
    }

    let init_freqs: Vec<f64> = initial.iter().map(|p| p.freq_hz).collect();
    let a_head = joint_amps_on_slice(&vals[..m / 2], &init_freqs);
    let a_tail = joint_amps_on_slice(&vals[m / 2..], &init_freqs);
    let a_t3 = joint_amps_on_slice(&vals[2 * third..], &init_freqs);
    let max_a_head = a_head.iter().copied().fold(0.0_f64, f64::max);
    let accel_up_flags: Vec<bool> = (0..init_freqs.len())
        .map(|k| {
            init_freqs.iter().enumerate().any(|(j, &fj)| {
                j != k
                    && fj > init_freqs[k]
                    && fj <= 1.35 * init_freqs[k]
                    && a_t3[j] >= BRAKE_TAIL_PERSIST_MIN_RATIO * a_head[j]
            })
        })
        .collect();
    let braked = (0..init_freqs.len()).any(|k| {
        !accel_up_flags[k]
            && a_head[k] >= BRAKE_MIN_HEAD_AMP
            && a_head[k] >= BRAKE_MIN_HEAD_REL_MAX * max_a_head
            && (a_tail[k] < BRAKE_TAIL_PERSIST_MIN_RATIO * a_head[k]
                || a_t3[k] < BRAKE_TAIL_PERSIST_MIN_RATIO * a_head[k])
    });
    if !braked {
        let filtered: Vec<StreamPeak> = initial
            .into_iter()
            .enumerate()
            .filter(|&(k, _)| !(accel_up_flags[k] && a_t3[k] < 0.30 * a_head[k]))
            .map(|(_, p)| p)
            .collect();
        return (filtered, false, false);
    }

    let tail_dem = demean_slice(&vals[m / 2..]);
    let tail_dry: Option<[Vec<f64>; 4]> =
        dry_band_logs.map(|d| core::array::from_fn(|b| demean_slice(&d[b][m / 2..])));
    let mut steady = extract_stream_peaks_glrt(
        &tail_dem,
        min_std,
        stream_idx,
        stream_kind,
        tail_dry.as_ref(),
        check_dry_coherence,
    );
    // Reject residual decelerating chirp fragments inside [M/2..M) that vanish before [3M/4..M).
    let q = tail_dem.len() / 2;
    if q >= 48 && !steady.is_empty() {
        let steady_freqs: Vec<f64> = steady.iter().map(|p| p.freq_hz).collect();
        let aq3 = joint_amps_on_slice(&tail_dem[..q], &steady_freqs);
        let aq4 = joint_amps_on_slice(&tail_dem[q..], &steady_freqs);
        let mut keep = Vec::with_capacity(steady.len());
        for (k, pk) in steady.into_iter().enumerate() {
            if aq3[k] <= 1.0e-9 || aq4[k] >= BRAKE_TAIL_PERSIST_MIN_RATIO * aq3[k] {
                keep.push(pk);
            }
        }
        steady = keep;
    }
    let _ = TAU;
    (steady, true, true)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_exp_decay_vs_slow_018hz_lfo_separation() {
        let n = 5_684_usize;
        for tau_s in [0.25_f64, 0.80, 1.80] {
            let curve: Vec<f64> = (0..n)
                .map(|i| {
                    let t = (i as f64) / SR_DECIM_HZ;
                    (0.5 + 0.5 * (-t / tau_s).exp()).ln()
                })
                .collect();
            let det = detrend_monotone_settling_decay(&curve);
            let peaks = extract_stream_peaks_glrt(&det, 0.004, 0, StreamKind::O1LogAm, None, false);
            assert!(
                peaks.is_empty(),
                "ExpDecay tau={tau_s} leaked {:?}",
                peaks.iter().map(|p| p.freq_hz).collect::<Vec<_>>()
            );
        }
        for phi0 in [0.0_f64, 0.8, 1.6, 2.4] {
            let slow: Vec<f64> = (0..n)
                .map(|i| {
                    let t = (i as f64) / SR_DECIM_HZ;
                    0.30 * (TAU * 0.18 * t + phi0).sin()
                })
                .collect();
            let det = detrend_monotone_settling_decay(&slow);
            let peaks = extract_stream_peaks_glrt(&det, 0.004, 0, StreamKind::O1LogAm, None, false);
            assert!(
                peaks.iter().any(|p| (p.freq_hz - 0.18).abs() < 0.06),
                "SlowLFO 0.18 Hz phi0={phi0} lost: {:?}",
                peaks.iter().map(|p| p.freq_hz).collect::<Vec<_>>()
            );
        }
    }

    #[test]
    fn test_brake_solo_and_braked_with_steady_tri_tail_retry() {
        let n = 5_684_usize;
        let wet_p = vec![1.0_f64; n];
        for head_frac in [0.30_f64, 0.35, 0.40] {
            let mut ph = 0.4_f64;
            let brk_solo: Vec<f64> = (0..n)
                .map(|i| {
                    let frac = (i as f64) / (n as f64);
                    let f_inst = if frac < head_frac {
                        2.0
                    } else if frac < head_frac + 0.30 {
                        2.0 * (1.0 - (frac - head_frac) / 0.30)
                    } else {
                        0.0
                    };
                    ph += TAU * f_inst / SR_DECIM_HZ;
                    0.35 * ph.sin()
                })
                .collect();
            let (peaks, brk, _) = extract_stream_peaks_with_brake_guard(
                &brk_solo,
                &wet_p,
                0.004,
                0,
                StreamKind::O1LogAm,
                None,
                false,
            );
            assert!(
                brk && peaks.is_empty(),
                "head_frac={head_frac} got {peaks:?}"
            );
        }

        // Braked 0.4 Hz sin + steady 2.3 Hz carrier
        let mut ph = 0.4_f64;
        let brk_mix: Vec<f64> = (0..n)
            .map(|i| {
                let frac = (i as f64) / (n as f64);
                let f_inst = if frac < 0.35 {
                    0.4
                } else if frac < 0.65 {
                    0.4 * (1.0 - (frac - 0.35) / 0.30)
                } else {
                    0.0
                };
                ph += TAU * f_inst / SR_DECIM_HZ;
                let steady = 0.25 * (TAU * 2.30 * (i as f64) / SR_DECIM_HZ + 0.5).cos();
                0.35 * ph.sin() + steady
            })
            .collect();
        let (peaks, brk, tail_used) = extract_stream_peaks_with_brake_guard(
            &brk_mix,
            &wet_p,
            0.004,
            0,
            StreamKind::O1LogAm,
            None,
            false,
        );
        assert!(
            brk && tail_used && peaks.len() == 1,
            "brk={brk} tail_used={tail_used} peaks={:?}",
            peaks.iter().map(|p| (p.freq_hz, p.snr)).collect::<Vec<_>>()
        );
        assert!((peaks[0].freq_hz - 2.30).abs() < 0.05);
    }
}
