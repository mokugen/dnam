//! Prominence-peak (`AAA`-style) initial pole seeding and peak-preserving ERB subsampling for
//! Gustavsen Relaxed Vector Fitting (`R-VF`, `ADR-0030`, `ref[train.pipeline.physics-probe]`).

use super::{RelocatedModalPole, SPlanePair};

/// Minimum topographic log-magnitude prominence (`0.35` nepers $\approx 3.0\text{ dB}$) required
/// to place an initial pole directly at a local spectral peak before log-gap filling, rejecting
/// shallow room-echo comb ripples while locking onto genuine resonances (`ref[train.pipeline.physics-probe]`).
const MIN_PEAK_PROMINENCE_NP: f64 = 0.35;

/// Minimum log2 frequency separation (`0.04` octaves $\approx 2.8\%$) between prominence-seeded
/// starting poles so tight resonance clusters resolve cleanly without duplicate-bin collapse.
const MIN_PEAK_SEP_OCT: f64 = 0.04;

/// Half-power (`-3 dB`) natural-log drop $\ln(\sqrt{2}) = \frac{1}{2}\ln 2$ used to estimate
/// initial peak damping ratio $k = \Delta f_{-3\text{dB}} / f_0$.
const HALF_POWER_DROP_NP: f64 = 0.5 * core::f64::consts::LN_2;

/// Maximum estimated fractional bandwidth `bw / f0 = 1 / Q` (`Q >= 2.0`) for a local extremum
/// to qualify as a narrowband resonance seed; broad humps and shelves (`Q < 2`) retain symmetric
/// logarithmic starting poles for unbiased global convergence (`ref[train.pipeline.physics-probe]`).
const MAX_RESONANT_SEED_BW_RATIO: f64 = 0.50;

/// Maximum depth below the active-band spectral peak (`20 dB` = `ln(10)` nepers, `10:1`
/// amplitude ratio) for a local peak (or a dip's passband shoulder `v + prom`) to qualify as a
/// resonant seed, preventing `-30..-60 dB` stopband noise spikes from stealing modal pole slots
/// (`ref[train.pipeline.physics-probe]`).
const MAX_SEED_DEPTH_BELOW_PEAK_NP: f64 = core::f64::consts::LN_10;

const _: () = {
    assert!(MIN_PEAK_PROMINENCE_NP >= 0.30 && MIN_PEAK_PROMINENCE_NP <= 0.50);
    assert!(MIN_PEAK_SEP_OCT > 0.01 && MIN_PEAK_SEP_OCT < 0.10);
    assert!(HALF_POWER_DROP_NP > 0.34 && HALF_POWER_DROP_NP < 0.35);
    assert!(MAX_RESONANT_SEED_BW_RATIO >= 0.35 && MAX_RESONANT_SEED_BW_RATIO <= 0.75);
    assert!(MAX_SEED_DEPTH_BELOW_PEAK_NP >= 1.5 && MAX_SEED_DEPTH_BELOW_PEAK_NP <= 3.5);
};

/// Selects up to `num_biquads` prominence-ranked initial poles (`AAA`-style) from an active ERB
/// spectrum `(freqs_hz, h_l, h_r_opt, active_indices)` and fills any remaining slots by greedy
/// farthest-point log-frequency gap insertion across `[f_lo, f_hi]`.
///
/// Returns `(initial_pairs, peak_active_positions)` where `peak_active_positions` indexes into
/// `active_indices` so subsampling preserves sharp high-`Q` peaks.
pub(super) fn init_peak_seeded_poles_and_anchors(
    freqs_hz: &[f64],
    h_l: &[[f64; 2]],
    h_r: Option<&[[f64; 2]]>,
    active_indices: &[usize],
    num_biquads: usize,
    sample_rate_hz: f64,
) -> (Vec<SPlanePair>, Vec<usize>) {
    let m = num_biquads.clamp(1, 32);
    let n_act = active_indices.len();
    if n_act < 4 || m < 2 {
        return (
            init_uniform_log_poles(freqs_hz, m, sample_rate_hz),
            Vec::new(),
        );
    }

    let mut raw_log_mag = Vec::with_capacity(n_act);
    let mut act_freqs = Vec::with_capacity(n_act);
    let mut max_p = 0.0_f64;
    for &idx in active_indices {
        let pl = h_l[idx][0] * h_l[idx][0] + h_l[idx][1] * h_l[idx][1];
        let pr = h_r.map_or(0.0, |hr| hr[idx][0] * hr[idx][0] + hr[idx][1] * hr[idx][1]);
        let p = pl.max(pr);
        max_p = max_p.max(p);
        act_freqs.push(freqs_hz[idx].clamp(20.0, 0.46 * sample_rate_hz));
        raw_log_mag.push(p);
    }
    let floor_p = (max_p * 1.0e-12).max(1.0e-24);
    for v in &mut raw_log_mag {
        *v = 0.5 * (*v + floor_p).ln();
    }
    // 3-bin median suppresses single-bin unexcited/Welch DFT spikes while preserving Q <= 25 peaks.
    let mut log_mag = vec![0.0_f64; n_act];
    for i in 0..n_act {
        let a = raw_log_mag[i.saturating_sub(1)];
        let b = raw_log_mag[i];
        let c = raw_log_mag[(i + 1).min(n_act - 1)];
        log_mag[i] = a.max(b).min(b.max(c)).min(a.max(c));
    }

    let max_log_mag = log_mag.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let min_seed_log_mag = max_log_mag - MAX_SEED_DEPTH_BELOW_PEAK_NP;

    // Detect sharp local maxima on `log_mag` (resonant peaks) and deep local minima (narrow dips)
    // using exact topographic prominence over the active ERB support.
    let mut candidates: Vec<(usize, f64, f64)> = Vec::new();
    for pos in 1..(n_act - 1) {
        let v = log_mag[pos];
        if v >= log_mag[pos - 1]
            && v >= log_mag[pos + 1]
            && (v > log_mag[pos - 1] || v > log_mag[pos + 1])
        {
            if v < min_seed_log_mag {
                continue;
            }
            let prom = topographic_prominence(&log_mag, pos, 1.0);
            if prom >= MIN_PEAK_PROMINENCE_NP {
                let bw_ratio = estimate_peak_bw_ratio(&act_freqs, &log_mag, pos, 1.0);
                if bw_ratio <= MAX_RESONANT_SEED_BW_RATIO {
                    candidates.push((pos, prom, bw_ratio.clamp(0.03, 0.25)));
                }
            }
        } else if v <= log_mag[pos - 1]
            && v <= log_mag[pos + 1]
            && (v < log_mag[pos - 1] || v < log_mag[pos + 1])
        {
            let prom = topographic_prominence(&log_mag, pos, -1.0);
            if prom >= MIN_PEAK_PROMINENCE_NP * 2.0 && v + prom >= min_seed_log_mag {
                let bw_ratio = estimate_peak_bw_ratio(&act_freqs, &log_mag, pos, -1.0);
                if bw_ratio <= MAX_RESONANT_SEED_BW_RATIO {
                    // Discount dips relative to resonant magnitude peaks so true pole peaks win first.
                    candidates.push((pos, 0.65 * prom, bw_ratio.clamp(0.03, 0.25)));
                }
            }
        }
    }
    candidates.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let max_peak_seeds = if m <= 4 { m } else { (m * 3) / 4 };
    let mut chosen: Vec<(f64, f64)> = Vec::with_capacity(m);
    let mut peak_anchors: Vec<usize> = Vec::with_capacity(max_peak_seeds);
    for (pos, _prom, k_est) in candidates {
        if chosen.len() >= max_peak_seeds {
            break;
        }
        let fc = act_freqs[pos];
        let log2_fc = fc.log2();
        if chosen
            .iter()
            .all(|&(c_fc, _)| (c_fc.log2() - log2_fc).abs() >= MIN_PEAK_SEP_OCT)
        {
            chosen.push((fc, k_est));
            peak_anchors.push(pos);
        }
    }

    // Fill remaining pole slots via greedy farthest-point log-frequency gap insertion across [f_lo, f_hi].
    // Preserve `1.65x` upper-band Padé headroom for SIMO stereo delay relocation (`core_sr > sr`).
    let f_lo = act_freqs[0].clamp(25.0, 500.0);
    let f_hi_raw = if h_r.is_some() {
        act_freqs[n_act - 1] * 1.65
    } else {
        act_freqs[n_act - 1]
    };
    let f_hi = f_hi_raw.min(0.45 * sample_rate_hz).max(f_lo * 2.0);
    let log2_lo = f_lo.log2();
    let log2_hi = f_hi.log2();
    if chosen.is_empty() {
        return (
            init_uniform_log_poles(&[f_lo, f_hi], m, sample_rate_hz),
            peak_anchors,
        );
    }
    while chosen.len() < m {
        let mut pts: Vec<f64> = chosen.iter().map(|&(fc, _)| fc.log2()).collect();
        pts.sort_by(f64::total_cmp);
        let mut best_log2 = 0.5 * (log2_lo + log2_hi);
        let mut best_gap = -1.0_f64;

        // Left boundary gap (midpoint between log2_lo and first pole).
        let left_gap = pts[0] - log2_lo;
        if left_gap > best_gap {
            best_gap = left_gap;
            best_log2 = log2_lo + 0.5 * left_gap;
        }
        // Interior gaps between consecutive existing poles.
        for w in pts.windows(2) {
            let g = 0.5 * (w[1] - w[0]);
            if g > best_gap {
                best_gap = g;
                best_log2 = 0.5 * (w[0] + w[1]);
            }
        }
        // Right boundary gap.
        let right_gap = log2_hi - pts[pts.len() - 1];
        if right_gap > best_gap {
            best_log2 = pts[pts.len() - 1] + 0.5 * right_gap;
        }
        let fc = 2.0_f64.powf(best_log2.clamp(log2_lo, log2_hi));
        chosen.push((fc, 0.05));
    }

    chosen.sort_by(|a, b| a.0.total_cmp(&b.0));
    let pairs = chosen
        .into_iter()
        .map(|(fc, k)| SPlanePair::from_fc_k(fc, k, sample_rate_hz))
        .collect();
    peak_anchors.sort_unstable();
    peak_anchors.dedup();
    (pairs, peak_anchors)
}

/// Public prominence-peak initial pole seeder returning passive [`RelocatedModalPole`]s ordered by
/// ascending center frequency (`ADR-0030`, `ref[train.pipeline.physics-probe]`).
#[must_use]
pub fn seed_prominence_peak_poles(
    freqs_hz: &[f64],
    h_target: &[[f64; 2]],
    weights: &[f64],
    sample_rate_hz: f64,
    num_biquads: usize,
) -> Vec<RelocatedModalPole> {
    let n = freqs_hz.len().min(h_target.len()).min(weights.len());
    let active: Vec<usize> = (0..n).filter(|&i| weights[i] > 1.0e-9).collect();
    let (pairs, _) = init_peak_seeded_poles_and_anchors(
        freqs_hz,
        h_target,
        None,
        &active,
        num_biquads,
        sample_rate_hz,
    );
    let mut out: Vec<RelocatedModalPole> = pairs
        .into_iter()
        .map(|p| p.to_modal_pole(sample_rate_hz))
        .collect();
    out.sort_by(|a, b| a.log2_fc_hz.total_cmp(&b.log2_fc_hz));
    out
}

/// Builds a peak-preserving subsampled index list (`<= ~256 + 5 * peaks` bins) into `active_indices`
/// so sharp clustered resonances are never skipped by uniform stride subsampling.
pub(super) fn build_peak_aware_subsample(
    active_indices: &[usize],
    peak_anchors: &[usize],
) -> Vec<usize> {
    let n_act = active_indices.len();
    let stride = (n_act / 256).max(1);
    let mut pos_list = Vec::with_capacity(n_act.div_ceil(stride) + peak_anchors.len() * 5);
    let mut a_pos = 0_usize;
    while a_pos < n_act {
        pos_list.push(a_pos);
        a_pos += stride;
    }
    if n_act > 0 && pos_list.last().copied() != Some(n_act - 1) {
        pos_list.push(n_act - 1);
    }
    for &p in peak_anchors {
        let lo = p.saturating_sub(2);
        let hi = (p + 2).min(n_act.saturating_sub(1));
        for q in lo..=hi {
            pos_list.push(q);
        }
    }
    pos_list.sort_unstable();
    pos_list.dedup();
    pos_list.into_iter().map(|p| active_indices[p]).collect()
}

pub(super) fn init_uniform_log_poles(
    freqs_hz: &[f64],
    num_biquads: usize,
    sample_rate_hz: f64,
) -> Vec<SPlanePair> {
    let f_lo = freqs_hz.first().copied().unwrap_or(40.0).clamp(25.0, 500.0);
    let f_hi = freqs_hz
        .last()
        .copied()
        .unwrap_or(18_000.0)
        .clamp(f_lo * 2.0, 0.45 * sample_rate_hz);
    let log_lo = f_lo.ln();
    let log_hi = f_hi.ln();
    (0..num_biquads)
        .map(|m| {
            let frac = ((m as f64) + 0.5) / (num_biquads.max(1) as f64);
            let fc = (log_lo + frac * (log_hi - log_lo)).exp();
            SPlanePair::from_fc_k(fc, 0.05, sample_rate_hz)
        })
        .collect()
}

fn topographic_prominence(curve: &[f64], peak_idx: usize, sign: f64) -> f64 {
    let peak_v = sign * curve[peak_idx];
    let mut left_min = peak_v;
    for j in (0..peak_idx).rev() {
        let v = sign * curve[j];
        if v > peak_v {
            break;
        }
        left_min = left_min.min(v);
    }
    let mut right_min = peak_v;
    for &raw in &curve[(peak_idx + 1)..] {
        let v = sign * raw;
        if v > peak_v {
            break;
        }
        right_min = right_min.min(v);
    }
    (peak_v - left_min.max(right_min)).max(0.0)
}

fn estimate_peak_bw_ratio(freqs: &[f64], curve: &[f64], peak_idx: usize, sign: f64) -> f64 {
    let f0 = freqs[peak_idx].max(20.0);
    let thresh = sign * curve[peak_idx] - HALF_POWER_DROP_NP;
    let mut f_lo = freqs[0];
    for j in (0..peak_idx).rev() {
        if sign * curve[j] <= thresh {
            f_lo = freqs[j];
            break;
        }
    }
    let mut f_hi = freqs[freqs.len() - 1];
    for j in (peak_idx + 1)..freqs.len() {
        if sign * curve[j] <= thresh {
            f_hi = freqs[j];
            break;
        }
    }
    let bw = (f_hi - f_lo).max(0.01 * f0);
    bw / f0
}

#[cfg(test)]
mod tests {
    use core::f64::consts::PI;

    use super::*;
    use crate::solver::vector_fit::erb_grid::build_erb_frequency_grid;

    #[test]
    fn test_prominence_peak_seeder_locks_onto_clustered_four_peaks_and_handles_flat() {
        let sr = 48_000.0;
        let freqs = build_erb_frequency_grid(sr, 1_024);
        let cluster = [460.0_f64, 590.0, 740.0, 920.0];
        let mut h = vec![[1.0_f64, 0.0]; freqs.len()];
        for (i, &f) in freqs.iter().enumerate() {
            let om = (PI * f / sr).tan();
            for &fc in &cluster {
                let g = (PI * fc / sr).tan();
                let k = 0.06;
                let dr = g * g - om * om;
                let di = k * g * om;
                let inv = 1.0 / (dr * dr + di * di);
                h[i][0] += 0.35 * (g * om * di) * inv;
                h[i][1] += 0.35 * (g * om * dr) * inv;
            }
        }
        let weights = vec![1.0_f64; freqs.len()];
        let seeded = seed_prominence_peak_poles(&freqs, &h, &weights, sr, 4);
        assert_eq!(seeded.len(), 4);
        let fcs: Vec<f64> = seeded.iter().map(|p| 2.0_f64.powf(p.log2_fc_hz)).collect();
        for &target_fc in &cluster {
            assert!(
                fcs.iter()
                    .any(|&fc| (fc - target_fc).abs() / target_fc < 0.03),
                "prominence seeder missed clustered peak {target_fc} Hz: got {fcs:?}"
            );
        }

        // Flat spectrum falls back smoothly to uniform log spacing across band.
        let flat = vec![[1.0_f64, 0.0]; freqs.len()];
        let flat_poles = seed_prominence_peak_poles(&freqs, &flat, &weights, sr, 4);
        assert_eq!(flat_poles.len(), 4);
        assert!(
            flat_poles
                .windows(2)
                .all(|w| w[0].log2_fc_hz < w[1].log2_fc_hz)
        );
    }
}
