#![forbid(unsafe_code)]
#![warn(missing_docs, missing_debug_implementations)]
//! Stage-A Stepped-Level Empirical Differential-Gain Knee Probe & Straddle Level Planner
//! (`stimulus::pipeline::schoukens::knee_probe`).
//!
//! Measures the empirical input-to-output differential-gain curvature peak $A^*$ (dBFS peak)
//! on a `0.45 s` broadband stepped probe using the exact Regime-2 harmonic stack so two `150 ms`
//! (`7,200`-sample) Regime-2 bursts can straddle $A^* \pm 2.0\text{ dB}$ without crest-factor bias,
//! falling back cleanly to `None` on linear/flat targets.

use std::f64::consts::TAU;

use crate::CANONICAL_TRAINER_SAMPLE_RATE_HZ;
use crate::stimulus::fft::ADC_PEAK_GOVERNOR_FS;

use super::regimes::{REGIME2_HARMONICS, hann_fade};

/// Half-width (`+/- 2.0 dB`) placed symmetrically around Stage-A's empirical differential-gain
/// knee peak $A^*$ for the two active `150 ms` Regime-2 knee-straddling bursts.
pub const KNEE_STRADDLE_HALF_WIDTH_DB: f64 = 2.0;

/// Duration (`150 ms` = `7,200` frames at `48 kHz`) of each Stage-A knee-straddling burst
/// embedded in `SPCM` Regime-2 Blocks `1` and `2`.
pub const KNEE_BURST_SAMPLES_48K: usize = (CANONICAL_TRAINER_SAMPLE_RATE_HZ as usize * 3) / 20;

/// Nine `5.0 dB` stepped broadband probe peak levels (`-42 .. -2 dBFS`) spanning dynamic range.
pub const KNEE_PROBE_LEVELS_DB: [f64; 9] =
    [-42.0, -37.0, -32.0, -27.0, -22.0, -17.0, -12.0, -7.0, -2.0];

/// Samples per level step (`50 ms` = `2,400` frames at `48 kHz`) in [`synthesize_stage_a_level_probe_48k`].
pub const KNEE_PROBE_STEP_SAMPLES_48K: usize = (CANONICAL_TRAINER_SAMPLE_RATE_HZ as usize) / 20;

const KNEE_PROBE_SETTLE_OFFSET: usize = 600;
const KNEE_PROBE_WINDOW_LEN: usize = 1_600;
const KNEE_CURVATURE_MIN_THRESHOLD: f64 = 0.08;
const KNEE_LEVEL_MIN_DBFS: f64 = -42.0;
const KNEE_LEVEL_MAX_DBFS: f64 = -1.5;

const _: () = assert!(
    KNEE_BURST_SAMPLES_48K == 7_200
        && KNEE_PROBE_STEP_SAMPLES_48K == 2_400
        && KNEE_PROBE_SETTLE_OFFSET + KNEE_PROBE_WINDOW_LEN < KNEE_PROBE_STEP_SAMPLES_48K
        && KNEE_STRADDLE_HALF_WIDTH_DB > 0.0
);

/// Clamps and returns `[A* - 2.0 dB, A* + 2.0 dB]` inside `[-42.0, -1.5] dBFS` (`Law 0.D`).
#[must_use]
pub fn knee_straddle_levels_db(knee_peak_dbfs: f64) -> [f64; 2] {
    if !knee_peak_dbfs.is_finite() {
        return [-24.0, -12.0];
    }
    let lo = (knee_peak_dbfs - KNEE_STRADDLE_HALF_WIDTH_DB)
        .clamp(KNEE_LEVEL_MIN_DBFS, KNEE_LEVEL_MAX_DBFS);
    let hi = (knee_peak_dbfs + KNEE_STRADDLE_HALF_WIDTH_DB)
        .clamp(KNEE_LEVEL_MIN_DBFS, KNEE_LEVEL_MAX_DBFS);
    [lo, hi]
}

/// Synthesizes a `0.45 s` (`21,600`-sample @ `48 kHz`) 9-step broadband level probe (`-42..-2 dBFS`
/// peak) using the canonical Regime-2 harmonic stack (`<= ADC_PEAK_GOVERNOR_FS`).
#[must_use]
pub fn synthesize_stage_a_level_probe_48k() -> Vec<f32> {
    let sr = f64::from(CANONICAL_TRAINER_SAMPLE_RATE_HZ);
    let step_len = KNEE_PROBE_STEP_SAMPLES_48K;
    let mut unit = Vec::with_capacity(step_len);
    let mut max_raw = 1.0e-12_f64;
    for k in 0..step_len {
        let t = (k as f64) / sr;
        let mut s = 0.0_f64;
        for (h_i, &(freq, w)) in REGIME2_HARMONICS.iter().enumerate() {
            let ph = (h_i as f64) * 0.61;
            s += w * (TAU * freq * t + ph).sin();
        }
        let val = hann_fade(k, step_len, 48) * s;
        max_raw = max_raw.max(val.abs());
        unit.push(val);
    }

    let mut out = Vec::with_capacity(KNEE_PROBE_LEVELS_DB.len() * step_len);
    for &level_db in &KNEE_PROBE_LEVELS_DB {
        let target_peak = 10.0_f64.powf(level_db / 20.0).min(ADC_PEAK_GOVERNOR_FS);
        let scale = target_peak / max_raw;
        for &val in &unit {
            out.push((val * scale) as f32);
        }
    }
    out
}

/// Estimates Stage-A's empirical differential-gain curvature peak $A^*$ (in `dBFS` peak) from an
/// aligned `(dry_48k, wet_48k)` response to [`synthesize_stage_a_level_probe_48k`].
///
/// Returns `None` when the target is linear/flat (`max |Delta slope| < 0.08`), silent, or truncated,
/// signaling Regime 2 to preserve default staircase amplitudes bit-identically.
#[must_use]
pub fn estimate_empirical_knee_peak_dbfs(dry_48k: &[f32], wet_48k: &[f32]) -> Option<f64> {
    let n_steps = KNEE_PROBE_LEVELS_DB.len();
    let step_len = KNEE_PROBE_STEP_SAMPLES_48K;
    let required = n_steps * step_len;
    if dry_48k.len() < required || wet_48k.len() < required {
        return None;
    }

    let mut in_db = [0.0_f64; 9];
    let mut out_db = [0.0_f64; 9];
    let mut max_wet_rms = 0.0_f64;
    for s in 0..n_steps {
        let ws = s * step_len + KNEE_PROBE_SETTLE_OFFSET;
        let we = ws + KNEE_PROBE_WINDOW_LEN;
        let mut e_d = 0.0_f64;
        let mut e_w = 0.0_f64;
        for i in ws..we {
            let d = f64::from(dry_48k[i]);
            let w = f64::from(wet_48k[i]);
            e_d += d * d;
            e_w += w * w;
        }
        let rms_d = (e_d / (KNEE_PROBE_WINDOW_LEN as f64)).sqrt();
        let rms_w = (e_w / (KNEE_PROBE_WINDOW_LEN as f64)).sqrt();
        if !rms_d.is_finite() || !rms_w.is_finite() || rms_d <= 1.0e-12 {
            return None;
        }
        max_wet_rms = max_wet_rms.max(rms_w);
        in_db[s] = 20.0 * rms_d.log10();
        out_db[s] = 20.0 * rms_w.max(1.0e-7).log10();
    }
    if max_wet_rms <= 1.0e-6 {
        return None;
    }

    let mut slopes = [0.0_f64; 8];
    for k in 0..8 {
        let di = (in_db[k + 1] - in_db[k]).max(0.5);
        slopes[k] = (out_db[k + 1] - out_db[k]) / di;
    }

    let mut curv = [0.0_f64; 9];
    let mut best_idx = 0_usize;
    let mut best_curv = 0.0_f64;
    for k in 1..8 {
        let c = (slopes[k] - slopes[k - 1]).abs();
        curv[k] = c;
        if c > best_curv {
            best_curv = c;
            best_idx = k;
        }
    }
    if !best_curv.is_finite() || best_curv < KNEE_CURVATURE_MIN_THRESHOLD || best_idx == 0 {
        return None;
    }

    // Weighted 3-point local centroid around the peak-curvature knot for sub-step accuracy.
    let lo_i = best_idx.saturating_sub(1).max(1);
    let hi_i = (best_idx + 1).min(7);
    let mut w_sum = 0.0_f64;
    let mut lv_sum = 0.0_f64;
    for i in lo_i..=hi_i {
        let w = curv[i];
        w_sum += w;
        lv_sum += w * KNEE_PROBE_LEVELS_DB[i];
    }
    if w_sum <= 1.0e-12 {
        return None;
    }
    Some((lv_sum / w_sum).clamp(KNEE_LEVEL_MIN_DBFS, KNEE_LEVEL_MAX_DBFS))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_stage_a_knee_probe_detects_soft_clipper_gate_and_linear_none_fallback() {
        let dry = synthesize_stage_a_level_probe_48k();
        assert_eq!(
            dry.len(),
            KNEE_PROBE_LEVELS_DB.len() * KNEE_PROBE_STEP_SAMPLES_48K
        );
        let peak = dry.iter().fold(0.0_f64, |m, &v| m.max(f64::from(v).abs()));
        assert!(peak <= ADC_PEAK_GOVERNOR_FS + 1.0e-6);

        // 1. Pure linear gain returns None (clean fallback to default staircase levels).
        let linear_wet: Vec<f32> = dry.iter().map(|&x| 0.72 * x).collect();
        assert!(estimate_empirical_knee_peak_dbfs(&dry, &linear_wet).is_none());

        // 2. Soft clipper whose RMS saturation knee sits at -18 dBFS peak (`thresh = 0.45 * 10^(-18/20)`
        //    matching the Regime-2 harmonic stack's crest factor): detects A* within +/- 3.0 dB of -18 dBFS.
        let thresh_18 = 10.0_f64.powf(-18.0 / 20.0) * 0.45;
        let clip_wet: Vec<f32> = dry
            .iter()
            .map(|&x| (thresh_18 * (f64::from(x) / thresh_18).tanh()) as f32)
            .collect();
        let a_clip = estimate_empirical_knee_peak_dbfs(&dry, &clip_wet)
            .expect("soft clipper must trigger empirical knee");
        assert!(
            (a_clip - (-18.0)).abs() <= 3.0,
            "expected knee near -18 dBFS, got {a_clip:.2}"
        );
        let [lo_c, hi_c] = knee_straddle_levels_db(a_clip);
        assert!(((hi_c - lo_c) - 4.0).abs() < 1.0e-9);

        // 3. Noise gate opening around -24 dBFS peak -> detects A* near -24 dBFS.
        let thresh_24 = 10.0_f64.powf(-24.0 / 20.0) * 0.45; // RMS threshold matching -24 dBFS peak
        let mut env = 0.0_f64;
        let gate_wet: Vec<f32> = dry
            .iter()
            .map(|&x| {
                let ax = f64::from(x).abs();
                env = 0.992 * env + 0.008 * ax;
                let g = if env >= thresh_24 { 1.0 } else { 0.01 };
                (f64::from(x) * g) as f32
            })
            .collect();
        let a_gate = estimate_empirical_knee_peak_dbfs(&dry, &gate_wet)
            .expect("noise gate must trigger empirical knee");
        assert!(
            (a_gate - (-24.0)).abs() <= 4.5,
            "expected gate knee near -24 dBFS, got {a_gate:.2}"
        );

        // 4. Short / silent / NaN guards return None / defaults cleanly.
        assert!(estimate_empirical_knee_peak_dbfs(&dry[..512], &dry[..512]).is_none());
        let silent = vec![0.0_f32; dry.len()];
        assert!(estimate_empirical_knee_peak_dbfs(&dry, &silent).is_none());
        assert_eq!(knee_straddle_levels_db(f64::NAN), [-24.0, -12.0]);
    }
}
