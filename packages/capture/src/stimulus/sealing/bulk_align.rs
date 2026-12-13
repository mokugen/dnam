#![forbid(unsafe_code)]
//! Causal Bulk Latency, Polarity & Idle-DC Alignment with Universal Linear-Phase Pre-Ringing vs.
//! Minimum-Phase Dispersion Discrimination (`stimulus::sealing::bulk_align`).
//!
//! Canonical References:
//! - `docs/specs/training/capture_and_alignment.md`
//!   (`ref[train.capture.alignment.multi-regime]`, `ref[train.capture.invariants]`)

use crate::align::{estimate_hybrid_multiregime_alignment, estimate_subsample_lag_and_gain};

use super::SETTLE_PAD_SAMPLES_48K;

mod hf_wavefront;
pub(crate) use hf_wavefront::clamp_lag_to_coherent_hf_wavefront;

pub(super) fn steady_silent_dc(
    dry_48k: &[f32],
    wet_48k: &[f32],
    start: usize,
    end: usize,
) -> Option<f64> {
    let mut vals = Vec::new();
    for i in start..end {
        if dry_48k[i].abs() < 1.0e-4 {
            vals.push(f64::from(wet_48k[i]));
        }
    }
    if vals.len() < 64 {
        return None;
    }
    let tail = &vals[vals.len().saturating_sub(512)..];
    let mean = tail.iter().sum::<f64>() / (tail.len() as f64);
    if mean.abs() <= 1.0e-3 {
        return None;
    }
    let max_dev = tail.iter().fold(0.0_f64, |m, &v| m.max((v - mean).abs()));
    (max_dev < 0.25 * mean.abs()).then_some(mean)
}

fn estimate_quiet_tail_peak(
    dry_48k: &[f32],
    wet_centered: &[f32],
    n: usize,
    settle_start: usize,
    first_dry_active: usize,
) -> f64 {
    if first_dry_active >= 64 {
        return wet_centered[..first_dry_active]
            .iter()
            .fold(0.0_f64, |m, &w| m.max(f64::from(w).abs()));
    }
    let tail_start = n.saturating_sub(512).max(settle_start);
    let tail_dry_silent =
        tail_start < n && dry_48k[tail_start..n].iter().all(|&x| x.abs() < 1.0e-4);
    if !tail_dry_silent {
        return 0.0;
    }
    let mid = tail_start + (n - tail_start) / 2;
    let tail_late = wet_centered[mid..n]
        .iter()
        .fold(0.0_f64, |m, &w| m.max(f64::from(w).abs()));
    let tail_early = wet_centered[tail_start..mid]
        .iter()
        .fold(0.0_f64, |m, &w| m.max(f64::from(w).abs()));
    if tail_early > 2.0 * tail_late && tail_late < 5.0e-3 {
        0.0
    } else {
        tail_late
    }
}

fn estimate_causal_onset_gap(dry_48k: &[f32], wet_centered: &[f32], quiet_peak: f64) -> f64 {
    let n = dry_48k.len().min(wet_centered.len());
    let dry_peak = dry_48k[..n]
        .iter()
        .fold(0.0_f64, |m, &x| m.max(f64::from(x).abs()));
    let wet_peak = wet_centered[..n]
        .iter()
        .fold(0.0_f64, |m, &x| m.max(f64::from(x).abs()));
    if dry_peak <= 1.0e-4 || wet_peak <= 1.0e-4 {
        return 0.0;
    }
    let dry_thresh = (0.002 * dry_peak).max(2.5e-4);
    let n_dry_idx = dry_48k[..n]
        .iter()
        .position(|&x| f64::from(x).abs() >= dry_thresh)
        .unwrap_or(0);
    let m_init = (n_dry_idx + 6).clamp(4, n);
    let e_d_init: f64 = dry_48k[..m_init]
        .iter()
        .map(|&x| f64::from(x).powi(2))
        .sum();
    let e_w_init: f64 = wet_centered[..m_init]
        .iter()
        .map(|&x| f64::from(x).powi(2))
        .sum();
    let g_init = if e_d_init > 1.0e-12 {
        (e_w_init / e_d_init).sqrt()
    } else {
        1.0
    };
    let min_wet_floor = if g_init < 0.30 { 1.0e-4 } else { 2.5e-4 };
    let wet_thresh = (3.5 * quiet_peak).max(min_wet_floor).max(1.0e-4 * wet_peak);
    let n_wet_onset = wet_centered[..n]
        .iter()
        .position(|&x| f64::from(x).abs() >= wet_thresh)
        .unwrap_or(0) as f64;
    (n_wet_onset - (n_dry_idx as f64)).max(0.0)
}

/// Pascal binomial coefficients $\binom{8}{k} (-1)^k$ for the causal 8th-order high-pass
/// wavefront operator $\Delta^8 s[n] = \sum_{k=0}^8 (-1)^k \binom{8}{k} s[n - k]$.
const fn build_eighth_diff_binom() -> [f32; 9] {
    let mut coeffs = [0.0_f32; 9];
    let mut binom = 1_i32;
    let mut k = 0_usize;
    while k <= 8 {
        let sign = if k.is_multiple_of(2) { 1 } else { -1 };
        coeffs[k] = (sign * binom) as f32;
        if k < 8 {
            binom = (binom * ((8 - k) as i32)) / ((k + 1) as i32);
        }
        k += 1;
    }
    coeffs
}

const EIGHTH_DIFF_BINOM: [f32; 9] = build_eighth_diff_binom();

/// Minimum normalized high-frequency transmission ratio
/// $(E_{\Delta^8 y} / E_y) / (E_{\Delta^8 x} / E_x)$ required for a broadband converter /
/// anti-aliasing oversampler passband (rejecting steep HF-extinguishing minimum-phase LPFs).
const MIN_BROADBAND_HF_SURVIVAL_RATIO: f64 = 5.0e-4;

/// Maximum normalized pre-main-lobe causal gain ratio squared
/// $\gamma_{\text{pre}}^2 = (E_{y,\text{pre}} / E_{x,\text{onset}}) / (E_y / E_x)$ allowed for
/// symmetric linear-phase FIR pre-ringing side-lobes (`-18.2 dB`), rejecting direct causal feeds
/// followed by louder reflections or dispersive tails.
const MAX_PRE_RINGING_GAIN_RATIO_SQ: f64 = 1.5e-2;

const _: () = {
    assert!(EIGHTH_DIFF_BINOM[0] as i32 == 1);
    assert!(EIGHTH_DIFF_BINOM[4] as i32 == 70);
    assert!(EIGHTH_DIFF_BINOM[8] as i32 == 1);
    assert!(MIN_BROADBAND_HF_SURVIVAL_RATIO > 0.0 && MIN_BROADBAND_HF_SURVIVAL_RATIO < 1.0e-2);
    assert!(MAX_PRE_RINGING_GAIN_RATIO_SQ > 0.0 && MAX_PRE_RINGING_GAIN_RATIO_SQ < 5.0e-2);
};

fn causal_eighth_diff(sig: &[f32]) -> Vec<f32> {
    (0..sig.len())
        .map(|i| {
            let mut acc = 0.0_f32;
            for (k, &c) in EIGHTH_DIFF_BINOM.iter().enumerate() {
                if i >= k {
                    acc += c * sig[i - k];
                }
            }
            acc
        })
        .collect()
}

fn causal_fourth_diff_abs_centered(sig: &[f32]) -> Vec<f32> {
    const BINOM_4: [f32; 5] = [1.0, -4.0, 6.0, -4.0, 1.0];
    let mut env: Vec<f32> = (0..sig.len())
        .map(|i| {
            let mut acc = 0.0_f32;
            for (k, &c) in BINOM_4.iter().enumerate() {
                if i >= k {
                    acc += c * sig[i - k];
                }
            }
            acc.abs()
        })
        .collect();
    if !env.is_empty() {
        let mean = env.iter().map(|&v| f64::from(v)).sum::<f64>() / (env.len() as f64);
        for v in &mut env {
            *v = (f64::from(*v) - mean) as f32;
        }
    }
    env
}

fn normalized_corr_at_shift(a: &[f32], b: &[f32], shift: usize) -> f64 {
    let n = a.len().min(b.len());
    if shift >= n {
        return 0.0;
    }
    let (mut num, mut ea, mut eb) = (0.0_f64, 0.0_f64, 0.0_f64);
    for t in 0..(n - shift) {
        let da = f64::from(a[t]);
        let db = f64::from(b[t + shift]);
        num += da * db;
        ea += da * da;
        eb += db * db;
    }
    let denom = (ea * eb).sqrt();
    if denom > 1.0e-18 { num / denom } else { 0.0 }
}

/// Minimum normalized upper-band (`HP2`: `(1 - 0.96 z^-1)^2`, `2..12 kHz`) transmission ratio
/// required when musical dry stimuli lack energy above `12 kHz`, rejecting steep dark multi-pole
/// low-pass IIR filters (`< 1 kHz`) while accepting oversampled drives with post-clipper tone LPFs.
const MIN_UPPER_BAND_HP2_SURVIVAL_RATIO: f64 = 4.0e-2;

fn causal_second_diff_hp(sig: &[f32]) -> Vec<f32> {
    (0..sig.len())
        .map(|i| {
            let x0 = sig[i];
            let x1 = if i >= 1 { sig[i - 1] } else { 0.0 };
            let x2 = if i >= 2 { sig[i - 2] } else { 0.0 };
            x0 - 1.92 * x1 + 0.9216 * x2
        })
        .collect()
}

/// Estimates the high-frequency wavefront arrival lag $\tau_{\text{HF}}$ when `wet` preserves
/// converter/oversampler upper-band or high-frequency content:
/// 1. $\Delta^8$ (`8..22 kHz`) linear correlation when broadband HF is excited,
/// 2. `(1 - 0.96 z^-1)^2` (`2..12 kHz`) linear correlation for musical stimuli (e.g. `A5` plucks)
///    whose dry spectrum rolls off below `12 kHz`,
/// 3. $|\Delta^4|$ transient envelope correlation when even-order rectification suppresses linear coherence.
fn estimate_broadband_hf_wavefront_lag(
    dry: &[f32],
    wet_centered: &[f32],
    max_lag_samples: usize,
) -> Option<(f64, bool)> {
    let n = dry.len().min(wet_centered.len());
    if n < 128 {
        return None;
    }
    let dry_e: f64 = dry[16..n]
        .iter()
        .map(|&x| f64::from(x) * f64::from(x))
        .sum();
    let wet_e: f64 = wet_centered[16..n]
        .iter()
        .map(|&x| f64::from(x) * f64::from(x))
        .sum();
    if dry_e <= 1.0e-18 || wet_e <= 1.0e-18 {
        return None;
    }

    let search_span = max_lag_samples.clamp(16, (n / 2).max(16));
    let hf_dry = causal_eighth_diff(&dry[..n]);
    let hf_wet = causal_eighth_diff(&wet_centered[..n]);
    let hf_dry_e: f64 = hf_dry[16..n]
        .iter()
        .map(|&x| f64::from(x) * f64::from(x))
        .sum();
    let hf_wet_e: f64 = hf_wet[16..n]
        .iter()
        .map(|&x| f64::from(x) * f64::from(x))
        .sum();
    let has_hf8 = hf_dry_e > 1.0e-12 * dry_e && {
        let surv = (hf_wet_e / wet_e) / (hf_dry_e / dry_e);
        surv.is_finite() && surv >= MIN_BROADBAND_HF_SURVIVAL_RATIO
    };
    if has_hf8
        && let Ok(hc) = estimate_subsample_lag_and_gain(&hf_dry[16..n], &hf_wet[16..n], search_span)
        && hc.total_lag_samples.is_finite()
        && hc.total_lag_samples >= -0.5
    {
        let shift = hc.total_lag_samples.round().max(0.0) as usize;
        let coh = normalized_corr_at_shift(&hf_dry[16..n], &hf_wet[16..n], shift).abs();
        if coh >= 0.25 {
            return Some((hc.total_lag_samples.max(0.0), true));
        }
    }

    let hp2_dry = causal_second_diff_hp(&dry[..n]);
    let hp2_wet = causal_second_diff_hp(&wet_centered[..n]);
    let hp2_dry_e: f64 = hp2_dry[16..n]
        .iter()
        .map(|&x| f64::from(x) * f64::from(x))
        .sum();
    let hp2_wet_e: f64 = hp2_wet[16..n]
        .iter()
        .map(|&x| f64::from(x) * f64::from(x))
        .sum();
    if hp2_dry_e > 1.0e-10 * dry_e {
        let hp2_surv = (hp2_wet_e / wet_e) / (hp2_dry_e / dry_e);
        if hp2_surv.is_finite()
            && hp2_surv >= MIN_UPPER_BAND_HP2_SURVIVAL_RATIO
            && let Ok(hc2) =
                estimate_subsample_lag_and_gain(&hp2_dry[16..n], &hp2_wet[16..n], search_span)
            && hc2.total_lag_samples.is_finite()
            && hc2.total_lag_samples >= -0.5
        {
            let shift = hc2.total_lag_samples.round().max(0.0) as usize;
            let coh2 = normalized_corr_at_shift(&hp2_dry[16..n], &hp2_wet[16..n], shift).abs();
            if coh2 >= 0.25 {
                return Some((hc2.total_lag_samples.max(0.0), false));
            }
        }
    }

    if has_hf8 {
        let env_dry = causal_fourth_diff_abs_centered(&dry[..n]);
        let env_wet = causal_fourth_diff_abs_centered(&wet_centered[..n]);
        if let Ok(ec) =
            estimate_subsample_lag_and_gain(&env_dry[16..n], &env_wet[16..n], search_span)
            && ec.total_lag_samples.is_finite()
            && ec.total_lag_samples >= -0.5
        {
            let shift = ec.total_lag_samples.round().max(0.0) as usize;
            let ecoh = normalized_corr_at_shift(&env_dry[16..n], &env_wet[16..n], shift);
            if ecoh >= 0.30 {
                return Some((ec.total_lag_samples.max(0.0), false));
            }
        }
    }
    None
}

/// Tests whether the wet onset prior to `cand_lag`'s main FIR lobe (`[0 .. round(cand_lag) - 3]`
/// after dry onset + `causal_gap`) carries only tiny pre-ringing side-lobe energy
/// ($\gamma_{\text{pre}}^2 \le \text{MAX\_PRE\_RINGING\_GAIN\_RATIO\_SQ}$) relative to the device's
/// broadband energy gain $E_y / E_x$.
fn is_pre_main_lobe_energy_side_lobe_only(
    dry: &[f32],
    wet_centered: &[f32],
    cand_lag: f64,
) -> bool {
    let n = dry.len().min(wet_centered.len());
    let dry_peak = dry[..n]
        .iter()
        .fold(0.0_f64, |m, &x| m.max(f64::from(x).abs()));
    let wet_peak = wet_centered[..n]
        .iter()
        .fold(0.0_f64, |m, &x| m.max(f64::from(x).abs()));
    if dry_peak <= 1.0e-4 || wet_peak <= 1.0e-4 {
        return false;
    }
    let dry_thresh = (0.002 * dry_peak).max(2.5e-4);
    let n_dry_idx = dry[..n]
        .iter()
        .position(|&x| f64::from(x).abs() >= dry_thresh)
        .unwrap_or(0);

    let cand_idx = cand_lag.round().max(0.0) as usize;
    let pre_span = cand_idx.saturating_sub(3).min(n.saturating_sub(n_dry_idx));
    if pre_span < 2 {
        return false;
    }

    let dry_total_e: f64 = dry[..n].iter().map(|&x| f64::from(x) * f64::from(x)).sum();
    let wet_total_e: f64 = wet_centered[..n]
        .iter()
        .map(|&x| f64::from(x) * f64::from(x))
        .sum();
    if dry_total_e <= 1.0e-18 || wet_total_e <= 1.0e-18 {
        return false;
    }
    let global_gain_sq = wet_total_e / dry_total_e;

    let dry_onset_e: f64 = dry[n_dry_idx..n_dry_idx + pre_span]
        .iter()
        .map(|&x| f64::from(x) * f64::from(x))
        .sum();
    let wet_pre_e: f64 = wet_centered[n_dry_idx..n_dry_idx + pre_span]
        .iter()
        .map(|&x| f64::from(x) * f64::from(x))
        .sum();
    if dry_onset_e <= 1.0e-18 {
        return wet_pre_e <= 1.0e-4 * wet_total_e;
    }
    let pre_gain_sq = wet_pre_e / dry_onset_e;
    pre_gain_sq <= MAX_PRE_RINGING_GAIN_RATIO_SQ * global_gain_sq
}

fn causal_polarity_at_lag(dry: &[f32], wet_centered: &[f32], lag: f64) -> bool {
    let shift =
        (lag.round().max(0.0) as usize).min(dry.len().min(wet_centered.len()).saturating_sub(1));
    normalized_corr_at_shift(dry, wet_centered, shift) < -0.05
}

/// Estimates `(bulk_lag_samples, polarity_inverted, dc_offset)` causally across dry & wet `48 kHz` stems.
pub(crate) fn estimate_causal_bulk_alignment(dry_48k: &[f32], wet_48k: &[f32]) -> (f64, bool, f64) {
    let n = dry_48k.len().min(wet_48k.len());
    if n < 64 {
        return (0.0, false, 0.0);
    }
    let settle_start = n.saturating_sub(SETTLE_PAD_SAMPLES_48K);
    let first_dry_active = dry_48k[..n]
        .iter()
        .position(|&x| x.abs() >= 1.0e-3)
        .unwrap_or(0);
    let dc_offset = steady_silent_dc(dry_48k, wet_48k, settle_start, n)
        .or_else(|| {
            (first_dry_active >= 64)
                .then(|| steady_silent_dc(dry_48k, wet_48k, 0, first_dry_active))
                .flatten()
        })
        .unwrap_or(0.0);

    let wet_centered_buf: Vec<f32>;
    let wet_centered: &[f32] = if dc_offset.abs() > 0.0 {
        wet_centered_buf = wet_48k[..n].iter().map(|&w| w - dc_offset as f32).collect();
        &wet_centered_buf
    } else {
        &wet_48k[..n]
    };

    let quiet_peak =
        estimate_quiet_tail_peak(dry_48k, wet_centered, n, settle_start, first_dry_active);
    let causal_gap = estimate_causal_onset_gap(dry_48k, wet_centered, quiet_peak);

    let (raw_lag, raw_inv_pol, _lin_coh) = match estimate_hybrid_multiregime_alignment(
        &dry_48k[..n],
        wet_centered,
        48_000,
        1_024,
        None,
        false,
    ) {
        Ok(al) => (
            al.total_lag_samples,
            al.polarity_inverted,
            al.linear_coherence,
        ),
        Err(_) => (0.0, false, 0.0),
    };
    // Distinguish symmetric linear-phase FIR converter / oversampler pre-ringing (where broadband
    // HF wavefront energy arrives at `tau_hf` and pre-main-lobe energy is tiny side-lobe ringing)
    // from minimum-phase IIR / resonant cabinet group delay (where direct causal energy arrives at
    // `causal_gap` or `tau_hf << raw_lag`).
    let upper = causal_gap + 1.0;
    let (bulk_lag, inv_pol) = if raw_lag > upper {
        let max_hf_search = (raw_lag.ceil().max(0.0) as usize + 16).clamp(32, 1_024);
        if let Some((tau_hf, _)) =
            estimate_broadband_hf_wavefront_lag(&dry_48k[..n], wet_centered, max_hf_search)
            && tau_hf > 1.5
            && tau_hf + 0.5 >= causal_gap
        {
            let cand_lag = if (raw_lag - tau_hf).abs() <= 2.5 {
                raw_lag.max(0.0)
            } else {
                tau_hf.max(causal_gap).max(0.0)
            };
            if is_pre_main_lobe_energy_side_lobe_only(&dry_48k[..n], wet_centered, cand_lag) {
                let resolved_pol = if (cand_lag - raw_lag).abs() <= 1.5 {
                    raw_inv_pol
                } else {
                    causal_polarity_at_lag(&dry_48k[..n], wet_centered, cand_lag)
                };
                (cand_lag, resolved_pol)
            } else {
                let causal_inv = causal_polarity_at_lag(&dry_48k[..n], wet_centered, causal_gap);
                (causal_gap, causal_inv)
            }
        } else {
            let causal_inv = causal_polarity_at_lag(&dry_48k[..n], wet_centered, causal_gap);
            (causal_gap, causal_inv)
        }
    } else {
        (raw_lag.max(0.0), raw_inv_pol)
    };
    let bulk_lag = clamp_lag_to_coherent_hf_wavefront(
        &dry_48k[..n],
        wet_centered,
        bulk_lag,
        inv_pol,
        _lin_coh,
        0.0,
    );
    (bulk_lag, inv_pol, dc_offset)
}

/// Refines a zero-preceded causal-probe onset `raw_causal_lag` when symmetric linear-phase FIR
/// converter / anti-aliasing oversampler pre-ringing side-lobes trigger early (`raw_causal_lag <<
/// ten_pct_lag`), returning `Some(tau_coarse)` only when broadband/upper-band HF wavefront arrival
/// `tau_hf` and pre-main-lobe energy prove symmetric FIR pre-ringing rather than minimum-phase
/// IIR group delay or direct+reflection dispersion.
pub(crate) fn refine_causal_wavefront_against_pre_ringing(
    dry_48k: &[f32],
    wet_48k: &[f32],
    raw_causal_lag: f64,
) -> Option<f64> {
    let n = dry_48k.len().min(wet_48k.len());
    if n < 512 {
        return None;
    }
    let dry_peak = dry_48k[..n]
        .iter()
        .map(|&v| {
            if v.is_finite() {
                f64::from(v.abs())
            } else {
                0.0
            }
        })
        .fold(0.0_f64, f64::max);
    let dry_onset = dry_48k[..n]
        .iter()
        .position(|&v| v.is_finite() && f64::from(v.abs()) > dry_peak * 1.0e-4)?;
    if dry_onset < 64 || dry_onset + 32 >= n {
        return None;
    }
    let dc: f64 = wet_48k[..dry_onset]
        .iter()
        .map(|&v| if v.is_finite() { f64::from(v) } else { 0.0 })
        .sum::<f64>()
        / (dry_onset as f64);
    let wet_centered: Vec<f32> = wet_48k[..n]
        .iter()
        .map(|&v| {
            if v.is_finite() {
                (f64::from(v) - dc) as f32
            } else {
                0.0
            }
        })
        .collect();
    let wet_ac_peak = wet_centered[dry_onset..n]
        .iter()
        .fold(0.0_f64, |m, &v| m.max(f64::from(v.abs())));
    if wet_ac_peak <= 1.0e-8 {
        return None;
    }
    let raw_lag_idx = raw_causal_lag.round().max(0.0) as usize;
    let max_scan = n.min(dry_onset + 4_096);
    let ten_pct_lag = (dry_onset..max_scan)
        .find(|&t| f64::from(wet_centered[t].abs()) >= 0.10 * wet_ac_peak)
        .map_or(raw_lag_idx, |t| t - dry_onset);
    if ten_pct_lag == 0 && raw_lag_idx == 0 {
        return Some(0.0);
    }
    let max_hf_search = (ten_pct_lag.max(raw_lag_idx) + 64).clamp(32, 2_048);
    let (tau_hf, _) =
        estimate_broadband_hf_wavefront_lag(&dry_48k[..n], &wet_centered, max_hf_search)?;
    let raw_lag = estimate_hybrid_multiregime_alignment(
        &dry_48k[..n],
        &wet_centered,
        48_000,
        max_hf_search,
        None,
        false,
    )
    .map_or(tau_hf, |al| al.total_lag_samples);
    let cand_lag = if (raw_lag - tau_hf).abs() <= 2.5 {
        raw_lag.max(0.0)
    } else {
        tau_hf.max(0.0)
    };
    if cand_lag > 1.5
        && cand_lag + 1.5 >= raw_causal_lag
        && is_pre_main_lobe_energy_side_lobe_only(&dry_48k[..n], &wet_centered, cand_lag)
    {
        Some(cand_lag.round().max(raw_causal_lag).max(0.0))
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use core::f64::consts::PI;

    use super::*;
    use crate::stimulus::waveforms::synthesize_a5_musical_transient_coreset;

    /// Builds a symmetric Kaiser-windowed half-band linear-phase FIR (`2 * radius + 1` taps at `2x`
    /// rate, normalized to unity DC sum) matching `4x` converter / anti-aliasing oversamplers.
    fn build_symmetric_halfband_fir(radius: usize, beta: f64) -> Vec<f64> {
        fn bessel_i0(x: f64) -> f64 {
            let mut sum = 1.0_f64;
            let mut term = 1.0_f64;
            let half_sq = 0.25 * x * x;
            for k in 1..=24 {
                let kf = f64::from(k);
                term *= half_sq / (kf * kf);
                sum += term;
            }
            sum
        }
        let inv_i0 = 1.0 / bessel_i0(beta);
        let len = 2 * radius + 1;
        let mut h = vec![0.0_f64; len];
        let mut sum = 0.0_f64;
        for (i, slot) in h.iter_mut().enumerate() {
            let m = (i as isize) - (radius as isize);
            let v = if m == 0 {
                0.5
            } else if m % 2 == 0 {
                0.0
            } else {
                let mf = m as f64;
                let sinc = (0.5 * PI * mf).sin() / (PI * mf);
                let r = (mf.abs() / (radius as f64)).clamp(0.0, 1.0);
                let win = bessel_i0(beta * (1.0 - r * r).sqrt()) * inv_i0;
                sinc * win
            };
            *slot = v;
            sum += v;
        }
        for slot in &mut h {
            *slot /= sum;
        }
        h
    }

    /// Processes `dry` through a two-stage (`63`-tap `1x<->2x` + `23`-tap `2x<->4x`) symmetric
    /// linear-phase `4x` oversampler (`37.0`-sample total group delay at `1x`) around `nl_4x`.
    fn run_linear_phase_4x_oversampler<F>(
        dry: &[f32],
        beta1: f64,
        beta2: f64,
        mut nl_4x: F,
    ) -> Vec<f32>
    where
        F: FnMut(f64) -> f64,
    {
        let hb63 = build_symmetric_halfband_fir(31, beta1);
        let hb23 = build_symmetric_halfband_fir(11, beta2);
        let mut up2 = vec![0.0_f64; dry.len() * 2];
        let mut hist_u2 = vec![0.0_f64; hb63.len()];
        for (i, slot) in up2.iter_mut().enumerate() {
            let x2 = if i % 2 == 0 {
                2.0 * f64::from(dry[i / 2])
            } else {
                0.0
            };
            hist_u2.rotate_right(1);
            hist_u2[0] = x2;
            *slot = hb63.iter().zip(&hist_u2).map(|(&c, &s)| c * s).sum();
        }
        let mut down2 = vec![0.0_f64; up2.len()];
        let mut hist_u4 = vec![0.0_f64; hb23.len()];
        let mut hist_d4 = vec![0.0_f64; hb23.len()];
        for (i2, &u2) in up2.iter().enumerate() {
            let mut dec = 0.0_f64;
            for sub in 0..2 {
                let x4 = if sub == 0 { 2.0 * u2 } else { 0.0 };
                hist_u4.rotate_right(1);
                hist_u4[0] = x4;
                let y4_in: f64 = hb23.iter().zip(&hist_u4).map(|(&c, &s)| c * s).sum();
                let y4_nl = nl_4x(y4_in);
                hist_d4.rotate_right(1);
                hist_d4[0] = y4_nl;
                if sub == 0 {
                    dec = hb23.iter().zip(&hist_d4).map(|(&c, &s)| c * s).sum();
                }
            }
            down2[i2] = dec;
        }
        // `HB63 + z^-1@2x + HB23` integer-delay alignment (`(31 + 1 + 11 + 31) / 2 = 37.0` samples).
        let mut out = Vec::with_capacity(dry.len());
        let mut prev_d2 = 0.0_f64;
        let mut hist_d2 = vec![0.0_f64; hb63.len()];
        for (i2, &d2) in down2.iter().enumerate() {
            hist_d2.rotate_right(1);
            hist_d2[0] = prev_d2;
            prev_d2 = d2;
            if i2 % 2 == 0 {
                let y1: f64 = hb63.iter().zip(&hist_d2).map(|(&c, &s)| c * s).sum();
                out.push(y1 as f32);
            }
        }
        out
    }

    #[test]
    fn test_steady_silent_dc_and_causal_bulk_alignment_paths() {
        assert!(steady_silent_dc(&[0.0; 16], &[0.1; 16], 0, 16).is_none());
        assert!(steady_silent_dc(&[0.0; 128], &[1.0e-4; 128], 0, 128).is_none());
        let mut noisy = vec![0.1; 128];
        noisy[127] = 0.25;
        assert!(steady_silent_dc(&[0.0; 128], &noisy, 0, 128).is_none());
        let dc_found = steady_silent_dc(&[0.0; 128], &[0.05; 128], 0, 128).unwrap();
        assert!((dc_found - 0.05).abs() < 1.0e-6);

        assert_eq!(
            estimate_causal_bulk_alignment(&[0.0; 16], &[0.0; 16]),
            (0.0, false, 0.0)
        );

        let seed = [0x42u8; 256];
        let (core, _) = synthesize_a5_musical_transient_coreset(&seed, 8_192, 1, 48_000);
        let mut dry = vec![0.0_f32; 512];
        dry.extend_from_slice(&core);
        dry.resize(dry.len() + SETTLE_PAD_SAMPLES_48K, 0.0);

        let delay = 24_usize;
        let dc = 0.02_f32;
        let mut wet = vec![dc; dry.len()];
        for i in delay..dry.len() {
            wet[i] = dc - 0.8 * dry[i - delay];
        }
        let (lag, inv, dc_est) = estimate_causal_bulk_alignment(&dry, &wet);
        assert!((dc_est - f64::from(dc)).abs() < 1.0e-3);
        assert!(inv);
        assert!((lag - (delay as f64)).abs() < 2.0);
    }

    #[test]
    fn test_linear_phase_oversampler_vs_minimum_phase_cabinet_and_deadtime_bulk_lag() {
        // Sharp-onset broadband burst + lead-in silence (models broadband step/multisine onset where
        // symmetric FIR pre-ringing side-lobes cross `wet_thresh` at `causal_gap << 37`).
        let mut dry_step = vec![0.0_f32; 256];
        let mut rng = 0x9E37_79B9_7F4A_7C15_u64;
        let mut lp_dry = 0.0_f64;
        for _ in 0..8_192 {
            rng = rng
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let white = (((rng >> 11) as f64) / ((1_u64 << 53) as f64)) * 2.0 - 1.0;
            lp_dry = 0.65 * lp_dry + 0.35 * white;
            let v = 0.55 * lp_dry + 0.25 * white;
            dry_step.push(v as f32);
        }
        dry_step.resize(dry_step.len() + SETTLE_PAD_SAMPLES_48K, 0.0);

        // (a1) Symmetric linear-phase 4x FIR oversampler (37-sample bulk delay, -65 dB early
        //      side-lobe pre-ringing at causal_gap = 0..5) + nonlinear clipper + 2.8 kHz post-LPF.
        let mut hp_st = 0.0_f64;
        let mut lp_st = 0.0_f64;
        let a_hp = 1.0 - (-2.0 * PI * 220.0 / 192_000.0).exp();
        let a_lp = 1.0 - (-2.0 * PI * 2_800.0 / 192_000.0).exp();
        let wet_step_os = run_linear_phase_4x_oversampler(&dry_step, 4.2, 4.0, |u| {
            hp_st += a_hp * (u - hp_st);
            let clipped = (3.8 * (u - hp_st)).tanh();
            lp_st += a_lp * (clipped - lp_st);
            lp_st
        });
        let early_gap = estimate_causal_onset_gap(&dry_step, &wet_step_os, 0.0);
        assert!(
            early_gap < 20.0,
            "expected pre-ringing side-lobe to trigger raw causal_gap < 20 (<< 37), got {early_gap}"
        );
        let (lag_step_os, inv_step_os, _) = estimate_causal_bulk_alignment(&dry_step, &wet_step_os);
        assert!(!inv_step_os);
        assert!(
            (lag_step_os - 37.0).abs() <= 1.25,
            "expected ~37-sample linear-phase oversampler bulk_lag recovery on sharp onset, got {lag_step_os}"
        );

        // (a2) Smooth-attack A5 musical coreset through high-stopband (`-85 dB`) 4x oversampler + clipper.
        let seed = [0x5A_u8; 256];
        let (core, _) = synthesize_a5_musical_transient_coreset(&seed, 12_000, 1, 48_000);
        let mut dry = core;
        dry.resize(dry.len() + SETTLE_PAD_SAMPLES_48K, 0.0);
        hp_st = 0.0;
        lp_st = 0.0;
        let wet_os_clip = run_linear_phase_4x_oversampler(&dry, 8.6, 7.8, |u| {
            hp_st += a_hp * (u - hp_st);
            let clipped = (3.8 * (u - hp_st)).tanh();
            lp_st += a_lp * (clipped - lp_st);
            lp_st
        });
        let (lag_os, inv_os, _) = estimate_causal_bulk_alignment(&dry, &wet_os_clip);
        assert!(!inv_os);
        assert!(
            (lag_os - 37.0).abs() <= 1.25,
            "expected ~37-sample linear-phase oversampler bulk_lag recovery on A5 coreset, got {lag_os}"
        );

        // (b) Minimum-phase resonant cabinet + early room reflections (direct causal onset at t = 0,
        //     4 resonant low/mid modes + reflections at +89/+173/+281 samples, plus dark steep
        //     6-pole minimum-phase low-pass variant): bulk_lag must stay at direct causal onset!
        let modes = [
            (125.0_f64, 0.22_f64, 0.55_f64),
            (340.0, 0.35, -0.35),
            (1_150.0, 0.28, 0.45),
            (3_100.0, 0.40, 0.30),
        ];
        let mut bq_state = [[0.0_f64; 2]; 4];
        let mut room_hist = vec![0.0_f64; 320];
        let mut wet_cab = Vec::with_capacity(dry.len());
        for &x_f32 in &dry {
            let x = f64::from(x_f32);
            let mut acc = 0.20 * x;
            for (m_idx, &(fc, two_r, gain)) in modes.iter().enumerate() {
                let g = (PI * fc / 48_000.0).tan();
                let a1 = 1.0 / (1.0 + g * (g + two_r));
                let a2 = g * a1;
                let a3 = g * a2;
                let st = &mut bq_state[m_idx];
                let v3 = x - st[1];
                let v1 = a1 * st[0] + a2 * v3;
                let v2 = st[1] + a2 * st[0] + a3 * v3;
                st[0] = 2.0 * v1 - st[0];
                st[1] = 2.0 * v2 - st[1];
                acc += gain * v1;
            }
            room_hist.rotate_right(1);
            room_hist[0] = acc;
            let y = acc + 0.34 * room_hist[89] - 0.22 * room_hist[173] + 0.14 * room_hist[281];
            wet_cab.push(y as f32);
        }
        let (lag_cab, inv_cab, _) = estimate_causal_bulk_alignment(&dry, &wet_cab);
        assert!(!inv_cab);
        assert!(
            lag_cab <= 1.0,
            "minimum-phase cabinet + room reflections must stay at direct causal onset (<= 1.0), got {lag_cab}"
        );

        let a_dark = 1.0 - (-2.0 * PI * 900.0 / 48_000.0).exp();
        let mut dark_poles = [0.0_f64; 4];
        let wet_dark: Vec<f32> = dry_step
            .iter()
            .map(|&x| {
                let mut v = f64::from(x);
                for p in &mut dark_poles {
                    *p += a_dark * (v - *p);
                    v = *p;
                }
                v as f32
            })
            .collect();
        let dark_causal_gap = estimate_causal_onset_gap(&dry_step, &wet_dark, 0.0);
        let (lag_dark, _, _) = estimate_causal_bulk_alignment(&dry_step, &wet_dark);
        assert!(
            lag_dark <= dark_causal_gap + 1.0e-6 && lag_dark <= 6.0,
            "dark 4-pole minimum-phase IIR low-pass must not pre-shift past causal_gap ({dark_causal_gap}), got {lag_dark}"
        );

        // (c) Pure integer deadtime (+24 samples) + 37-sample symmetric linear-phase converter FIR
        //     (inverted polarity, total bulk delay = 61.0 samples).
        let conv_lin = run_linear_phase_4x_oversampler(&dry_step, 5.8, 5.4, |u| -0.85 * u);
        let deadtime = 24_usize;
        let mut wet_dead_conv = vec![0.0_f32; dry_step.len()];
        wet_dead_conv[deadtime..].copy_from_slice(&conv_lin[..dry_step.len() - deadtime]);
        let (lag_dc, inv_dc, _) = estimate_causal_bulk_alignment(&dry_step, &wet_dead_conv);
        assert!(inv_dc);
        assert!(
            (lag_dc - 61.0).abs() <= 1.0,
            "expected 24 + 37 = 61-sample deadtime + converter delay, got {lag_dc}"
        );
    }
}
