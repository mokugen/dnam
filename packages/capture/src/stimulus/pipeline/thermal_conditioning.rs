#![forbid(unsafe_code)]
#![warn(missing_docs, missing_debug_implementations)]
//! High-Memory (`> 300 ms`) `250 ms` Pre-Soak Conditioning and Periodic `150 ms`
//! `ReferencePivot` Thermal Pilot Drift Measurement & Piecewise-Linear Detrending
//! (`stimulus::pipeline::thermal_conditioning`).
//!
//! Canonical Reference: `docs/specs/training/capture_and_alignment.md`
//! (`ref[train.capture.alignment.multi-regime]`, `ref[train.capture.planner.schedule]`).

use std::collections::BTreeMap;
use std::f64::consts::{PI, TAU};

use dnam_engine::schema::DnamError;
use zerocopy::byteorder::little_endian::F32;
use zerocopy::{FromBytes, IntoBytes};

use crate::CANONICAL_TRAINER_SAMPLE_RATE_HZ;
use crate::align::compute_pcm_sha256;
use crate::proj::vault::VaultCaptureSpec;
use crate::stimulus::fft::{ADC_PEAK_GOVERNOR_FS, rfft_bins};
use crate::stimulus::laws::TopologyProbeMode;
use crate::stimulus::waveforms::compute_stmc_psd_88_and_spectral_4096;
use crate::targets::DistillationTarget;

mod presoak;

use presoak::hann_fade;
pub use presoak::{
    HIGH_MEMORY_PRESOAK_FRAMES_48K, HIGH_MEMORY_RECOVERY_THRESHOLD_S, needs_high_memory_presoak,
    synthesize_high_memory_presoak_250ms_48k,
};

use super::fullband::{StemRenderRequest, render_stem_48k};

/// Periodic `ReferencePivot` thermal pilot duration (`150 ms` = `7,200` frames at `48 kHz`).
pub const THERMAL_PILOT_SAMPLES_48K: usize = (CANONICAL_TRAINER_SAMPLE_RATE_HZ as usize * 3) / 20;

/// Physical stem interval between interleaved `150 ms` `ReferencePivot` thermal pilot pulses.
pub const THERMAL_PILOT_INTERVAL_STEMS: usize = 8;

const THERMAL_PILOT_FFT_LEN: usize = 4_096;
const THERMAL_PILOT_WINDOW_START: usize = 1_552;
const THERMAL_PILOT_FADE_SAMPLES: usize = 256;
const THERMAL_TILT_PIVOT_HZ: f64 = 1_000.0;
const THERMAL_DRIFT_NOOP_EPS_DB: f64 = 1.0e-4;
const THERMAL_DRIFT_MAX_ABS_DB: f64 = 6.0;

/// Low-band integer FFT bins (`164..668 Hz`, geometric mean `~345 Hz`, avoiding `50/60 Hz` hum).
const PILOT_LOW_BINS: [usize; 8] = [14, 19, 23, 28, 33, 40, 48, 57];

/// High-band integer FFT bins (`1,500..6,094 Hz`, geometric mean `~2,896 Hz`, symmetric about `1 kHz`).
const PILOT_HIGH_BINS: [usize; 8] = [128, 152, 182, 221, 260, 317, 383, 520];

const fn const_tan_small_angle(x: f64) -> f64 {
    let x2 = x * x;
    let mut sin_x = x;
    let mut cos_x = 1.0;
    let mut term_s = x;
    let mut term_c = 1.0;
    let mut k = 1usize;
    while k <= 10 {
        let m1 = (2 * k) as f64;
        let m2 = (2 * k + 1) as f64;
        term_c = -term_c * x2 / ((m1 - 1.0) * m1);
        cos_x += term_c;
        term_s = -term_s * x2 / (m1 * m2);
        sin_x += term_s;
        k += 1;
    }
    sin_x / cos_x
}

/// Bilinear pre-warped pivot `k = tan(pi * 1000 / 48000)` for the 1st-order symmetric tilt filter.
const THERMAL_TILT_PIVOT_K: f64 =
    const_tan_small_angle(PI * THERMAL_TILT_PIVOT_HZ / (CANONICAL_TRAINER_SAMPLE_RATE_HZ as f64));

const _: () = assert!(
    HIGH_MEMORY_PRESOAK_FRAMES_48K == 12_000
        && THERMAL_PILOT_SAMPLES_48K == 7_200
        && THERMAL_PILOT_INTERVAL_STEMS == 8
        && THERMAL_PILOT_FFT_LEN.is_power_of_two()
        && THERMAL_PILOT_WINDOW_START >= THERMAL_PILOT_FADE_SAMPLES
        && THERMAL_PILOT_WINDOW_START + THERMAL_PILOT_FFT_LEN + THERMAL_PILOT_FADE_SAMPLES
            <= THERMAL_PILOT_SAMPLES_48K
        && THERMAL_TILT_PIVOT_K > 0.065
        && THERMAL_TILT_PIVOT_K < 0.066
);

/// Slow thermal gain and high-vs-low spectral-tilt drift measured on a periodic `150 ms`
/// `ReferencePivot` pilot pulse relative to the baseline session pilot.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ThermalPilotMeasurement {
    /// Zero-based captured physical stem index anchored by this pilot measurement.
    pub stem_index: usize,
    /// Mid-band (`1 kHz`) broadband gain drift in dB (`current - baseline`).
    pub gain_drift_db: f64,
    /// High-minus-low band spectral-tilt drift in dB (`delta_high_db - delta_low_db`).
    pub tilt_drift_db: f64,
}

/// Synthesizes a deterministic `150 ms` (`7,200`-frame @ `48 kHz`) two-band Schroeder-phase
/// thermal pilot (`PILOT_LOW_BINS` + `PILOT_HIGH_BINS` exact integer bins of `N = 4,096`) at
/// `-14 dBFS` RMS for periodic `ReferencePivot` broadband gain and spectral-tilt drift tracking.
#[must_use]
pub fn synthesize_thermal_pilot_150ms_48k() -> Vec<f32> {
    let n = THERMAL_PILOT_SAMPLES_48K;
    let n_fft = THERMAL_PILOT_FFT_LEN as f64;
    let mut all_bins = [0_usize; 16];
    all_bins[..8].copy_from_slice(&PILOT_LOW_BINS);
    all_bins[8..].copy_from_slice(&PILOT_HIGH_BINS);

    let mut raw = Vec::with_capacity(n);
    let mut sum_sq = 0.0_f64;
    let mut peak = 1.0e-12_f64;
    for i in 0..n {
        let mut s = 0.0_f64;
        for (k, &bin) in all_bins.iter().enumerate() {
            let schroeder = -PI * ((k * (k + 1)) as f64) / (all_bins.len() as f64);
            let angle = TAU * (bin as f64) * (i as f64) / n_fft + schroeder;
            s += angle.sin();
        }
        let v = hann_fade(i, n, THERMAL_PILOT_FADE_SAMPLES) * s;
        if (THERMAL_PILOT_WINDOW_START..THERMAL_PILOT_WINDOW_START + THERMAL_PILOT_FFT_LEN)
            .contains(&i)
        {
            sum_sq += v * v;
        }
        peak = peak.max(v.abs());
        raw.push(v);
    }
    let rms = (sum_sq / n_fft).sqrt().max(1.0e-12);
    let target_rms = 10.0_f64.powf(-14.0 / 20.0);
    let scale = (target_rms / rms).min((0.50 * ADC_PEAK_GOVERNOR_FS) / peak);
    raw.into_iter().map(|v| (v * scale) as f32).collect()
}

fn pilot_band_energies(pilot_48k: &[f32]) -> Option<(f64, f64)> {
    let end = THERMAL_PILOT_WINDOW_START + THERMAL_PILOT_FFT_LEN;
    if pilot_48k.len() < end {
        return None;
    }
    let spec = rfft_bins(&pilot_48k[THERMAL_PILOT_WINDOW_START..end]);
    let e_low: f64 = PILOT_LOW_BINS.iter().map(|&b| spec[b].norm_sqr()).sum();
    let e_high: f64 = PILOT_HIGH_BINS.iter().map(|&b| spec[b].norm_sqr()).sum();
    if !e_low.is_finite() || !e_high.is_finite() || e_low <= 1.0e-18 || e_high <= 1.0e-18 {
        return None;
    }
    Some((e_low, e_high))
}

/// Measures mid-band (`1 kHz`) broadband gain drift and high-vs-low spectral-tilt drift in dB
/// between a baseline `150 ms` `ReferencePivot` pilot and a later periodic pilot pulse.
///
/// Because every pilot carrier sits on an exact integer bin of the settled `4,096`-sample interior
/// window, band-energy ratios are invariant to constant fractional converter/DSP lag.
#[must_use]
pub fn measure_thermal_pilot_drift(
    baseline_pilot_48k: &[f32],
    current_pilot_48k: &[f32],
    stem_index: usize,
) -> ThermalPilotMeasurement {
    let (Some((base_l, base_h)), Some((curr_l, curr_h))) = (
        pilot_band_energies(baseline_pilot_48k),
        pilot_band_energies(current_pilot_48k),
    ) else {
        return ThermalPilotMeasurement {
            stem_index,
            gain_drift_db: 0.0,
            tilt_drift_db: 0.0,
        };
    };
    let delta_l_db = 10.0 * (curr_l / base_l).log10();
    let delta_h_db = 10.0 * (curr_h / base_h).log10();
    let gain_drift_db = (0.5 * (delta_l_db + delta_h_db))
        .clamp(-THERMAL_DRIFT_MAX_ABS_DB, THERMAL_DRIFT_MAX_ABS_DB);
    let tilt_drift_db =
        (delta_h_db - delta_l_db).clamp(-THERMAL_DRIFT_MAX_ABS_DB, THERMAL_DRIFT_MAX_ABS_DB);
    ThermalPilotMeasurement {
        stem_index,
        gain_drift_db: if gain_drift_db.is_finite() {
            gain_drift_db
        } else {
            0.0
        },
        tilt_drift_db: if tilt_drift_db.is_finite() {
            tilt_drift_db
        } else {
            0.0
        },
    }
}

#[inline]
fn first_order_tilt_coeffs(alpha: f64) -> (f64, f64, f64) {
    let k = THERMAL_TILT_PIVOT_K;
    let a0 = 1.0 + k * alpha;
    ((alpha + k) / a0, (k - alpha) / a0, (k * alpha - 1.0) / a0)
}

fn tilt_filter_band_response_db(alpha: f64) -> (f64, f64) {
    let (b0, b1, a1) = first_order_tilt_coeffs(alpha);
    let n_fft = THERMAL_PILOT_FFT_LEN as f64;
    let avg_sq = |bins: &[usize; 8]| -> f64 {
        let sum: f64 = bins
            .iter()
            .map(|&m| {
                let w = TAU * (m as f64) / n_fft;
                let (s, c) = w.sin_cos();
                let nr = b0 + b1 * c;
                let ni = -b1 * s;
                let dr = 1.0 + a1 * c;
                let di = -a1 * s;
                (nr * nr + ni * ni) / (dr * dr + di * di).max(1.0e-30)
            })
            .sum();
        sum / (bins.len() as f64)
    };
    let g_l_db = 10.0 * avg_sq(&PILOT_LOW_BINS).max(1.0e-30).log10();
    let g_h_db = 10.0 * avg_sq(&PILOT_HIGH_BINS).max(1.0e-30).log10();
    (0.5 * (g_l_db + g_h_db), g_h_db - g_l_db)
}

fn solve_calibrated_tilt_alpha(target_tilt_db: f64) -> f64 {
    let mut lo = -1.6_f64;
    let mut hi = 1.6_f64;
    for _ in 0..32 {
        let mid = 0.5 * (lo + hi);
        let (_, tilt_mid) = tilt_filter_band_response_db(mid.exp());
        if tilt_mid < target_tilt_db {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    (0.5 * (lo + hi)).exp()
}

/// Subtracts measured slow broadband gain drift (`gain_drift_db`) and spectral-tilt drift
/// (`tilt_drift_db`) in-place at `48 kHz` using an unconditionally stable 1st-order bilinear
/// symmetric tilt filter (`|a1| < 1`) calibrated analytically over the pilot bands.
pub fn detrend_audio_thermal_drift(
    samples_48k: &mut [f32],
    gain_drift_db: f64,
    tilt_drift_db: f64,
) {
    if samples_48k.is_empty() || !gain_drift_db.is_finite() || !tilt_drift_db.is_finite() {
        return;
    }
    let g_db = gain_drift_db.clamp(-THERMAL_DRIFT_MAX_ABS_DB, THERMAL_DRIFT_MAX_ABS_DB);
    let t_db = tilt_drift_db.clamp(-THERMAL_DRIFT_MAX_ABS_DB, THERMAL_DRIFT_MAX_ABS_DB);
    if g_db.abs() < THERMAL_DRIFT_NOOP_EPS_DB && t_db.abs() < THERMAL_DRIFT_NOOP_EPS_DB {
        return;
    }
    if t_db.abs() < THERMAL_DRIFT_NOOP_EPS_DB {
        let gain_lin = 10.0_f64.powf(-g_db / 20.0);
        for s in samples_48k.iter_mut() {
            *s = (f64::from(*s) * gain_lin) as f32;
        }
        return;
    }
    let alpha = solve_calibrated_tilt_alpha(-t_db);
    let (mid_offset_db, _) = tilt_filter_band_response_db(alpha);
    let gain_lin = 10.0_f64.powf((-g_db - mid_offset_db) / 20.0);
    let (b0, b1, a1) = first_order_tilt_coeffs(alpha);
    let mut z1 = 0.0_f64;
    for s in samples_48k.iter_mut() {
        let x = f64::from(*s) * gain_lin;
        let y = b0 * x + z1;
        z1 = b1 * x - a1 * y;
        *s = y as f32;
    }
}

fn interpolate_pilot_drift(pilots: &[ThermalPilotMeasurement], stem_index: usize) -> (f64, f64) {
    if pilots.is_empty() {
        return (0.0, 0.0);
    }
    if stem_index <= pilots[0].stem_index || pilots.len() == 1 {
        return (pilots[0].gain_drift_db, pilots[0].tilt_drift_db);
    }
    let last = pilots[pilots.len() - 1];
    if stem_index >= last.stem_index {
        return (last.gain_drift_db, last.tilt_drift_db);
    }
    for pair in pilots.windows(2) {
        let (p0, p1) = (pair[0], pair[1]);
        if stem_index >= p0.stem_index && stem_index <= p1.stem_index {
            let span = (p1.stem_index - p0.stem_index).max(1) as f64;
            let frac = ((stem_index - p0.stem_index) as f64 / span).clamp(0.0, 1.0);
            let g = p0.gain_drift_db + frac * (p1.gain_drift_db - p0.gain_drift_db);
            let t = p0.tilt_drift_db + frac * (p1.tilt_drift_db - p0.tilt_drift_db);
            return (g, t);
        }
    }
    (last.gain_drift_db, last.tilt_drift_db)
}

/// Applies piecewise-linear thermal gain and spectral-tilt drift detrending across captured
/// `VaultCaptureSpec` stems ahead of `AFARS` / `VarPro` assembly, updating interleaved `fp32`
/// coresets via `zerocopy` along with `band_psd_summary_88`, `spectral_summary_4096`, and
/// `provenance.target_pcm_sha256`. Returns the number of modified stems.
pub fn detrend_vault_specs_with_thermal_pilots(
    specs: &mut [VaultCaptureSpec],
    pilots: &[ThermalPilotMeasurement],
) -> usize {
    if specs.is_empty() || pilots.len() < 2 {
        return 0;
    }
    let mut by_idx: BTreeMap<usize, ThermalPilotMeasurement> = BTreeMap::new();
    for &p in pilots {
        by_idx.insert(p.stem_index, p);
    }
    let ordered: Vec<ThermalPilotMeasurement> = by_idx.into_values().collect();
    if ordered.len() < 2 {
        return 0;
    }
    let any_nonzero = ordered.iter().any(|p| {
        p.gain_drift_db.abs() >= THERMAL_DRIFT_NOOP_EPS_DB
            || p.tilt_drift_db.abs() >= THERMAL_DRIFT_NOOP_EPS_DB
    });
    if !any_nonzero {
        return 0;
    }

    let mut detrended_count = 0_usize;
    for (stem_idx, spec) in specs.iter_mut().enumerate() {
        let (g_db, t_db) = interpolate_pilot_drift(&ordered, stem_idx);
        if g_db.abs() < THERMAL_DRIFT_NOOP_EPS_DB && t_db.abs() < THERMAL_DRIFT_NOOP_EPS_DB {
            continue;
        }
        let Ok(words) = <[F32] as FromBytes>::ref_from_bytes(&spec.wet_coreset_fp32) else {
            continue;
        };
        if words.is_empty() {
            continue;
        }
        if spec.is_stereo {
            let n_frames = words.len() / 2;
            let mut wet_l = Vec::with_capacity(n_frames);
            let mut wet_r = Vec::with_capacity(n_frames);
            for frame in words.as_chunks::<2>().0 {
                wet_l.push(frame[0].get());
                wet_r.push(frame[1].get());
            }
            detrend_audio_thermal_drift(&mut wet_l, g_db, t_db);
            detrend_audio_thermal_drift(&mut wet_r, g_db, t_db);
            let mut encoded = Vec::with_capacity(n_frames * 2);
            for (&l, &r) in wet_l.iter().zip(&wet_r) {
                encoded.push(F32::new(if l.is_finite() { l } else { 0.0 }));
                encoded.push(F32::new(if r.is_finite() { r } else { 0.0 }));
            }
            spec.wet_coreset_fp32 = encoded.as_bytes().to_vec();
            let (psd_88, spec_4096) = compute_stmc_psd_88_and_spectral_4096(&wet_l, Some(&wet_r));
            spec.band_psd_summary_88 = psd_88;
            spec.spectral_summary_4096 = spec_4096;
            spec.provenance.target_pcm_sha256 = compute_pcm_sha256(&wet_l);
        } else {
            let mut wet_l: Vec<f32> = words.iter().map(|w| w.get()).collect();
            detrend_audio_thermal_drift(&mut wet_l, g_db, t_db);
            let encoded: Vec<F32> = wet_l
                .iter()
                .map(|&v| F32::new(if v.is_finite() { v } else { 0.0 }))
                .collect();
            spec.wet_coreset_fp32 = encoded.as_bytes().to_vec();
            let (psd_88, spec_4096) = compute_stmc_psd_88_and_spectral_4096(&wet_l, None);
            spec.band_psd_summary_88 = psd_88;
            spec.spectral_summary_4096 = spec_4096;
            spec.provenance.target_pcm_sha256 = compute_pcm_sha256(&wet_l);
        }
        spec.user_metadata.insert(
            "thermal_detrend_gain_db".to_string(),
            serde_json::json!(g_db),
        );
        spec.user_metadata.insert(
            "thermal_detrend_tilt_db".to_string(),
            serde_json::json!(t_db),
        );
        detrended_count += 1;
    }
    detrended_count
}

/// Tracks periodic `150 ms` `ReferencePivot` thermal pilot pulses across a multi-stem Mode-1
/// capture session (`every 8` physical stems) and detrends captured stems before `AFARS` assembly.
#[derive(Debug)]
pub(super) struct PeriodicThermalPilotSession {
    pilot_dry_48k: Vec<f32>,
    baseline_wet_48k: Vec<f32>,
    measurements: Vec<ThermalPilotMeasurement>,
    stems_since_pilot: usize,
    sample_rate_hz: u32,
    topology_mode: TopologyProbeMode,
    pivot_ctrls: Vec<f32>,
    tail_pad_48k: usize,
}

impl PeriodicThermalPilotSession {
    fn render_pilot(
        target: &mut dyn DistillationTarget,
        pilot_dry_48k: &[f32],
        sample_rate_hz: u32,
        topology_mode: TopologyProbeMode,
        pivot_ctrls: &[f32],
        tail_pad_48k: usize,
        stem_id: &str,
    ) -> Result<Vec<f32>, DnamError> {
        let dry_r =
            matches!(topology_mode, TopologyProbeMode::TrueStereo2To2).then_some(pilot_dry_48k);
        let (wet_l, _) = render_stem_48k(
            target,
            StemRenderRequest {
                stem_id,
                sample_rate_hz,
                topology_mode,
                dry_l_48k: pilot_dry_48k,
                dry_r_48k: dry_r,
                aux_in_3_48k: None,
                ctrl_start: pivot_ctrls,
                ctrl_end: None,
                tail_pad_48k,
                presoak_48k: None,
            },
        )?;
        Ok(wet_l)
    }

    pub(super) fn start(
        target: &mut dyn DistillationTarget,
        sample_rate_hz: u32,
        topology_mode: TopologyProbeMode,
        pivot_ctrls: &[f32],
        tail_pad_48k: usize,
    ) -> Result<Self, DnamError> {
        let pilot_dry_48k = synthesize_thermal_pilot_150ms_48k();
        let baseline_wet_48k = Self::render_pilot(
            target,
            &pilot_dry_48k,
            sample_rate_hz,
            topology_mode,
            pivot_ctrls,
            tail_pad_48k,
            "thermal_pilot_0",
        )?;
        Ok(Self {
            pilot_dry_48k,
            baseline_wet_48k,
            measurements: vec![ThermalPilotMeasurement {
                stem_index: 0,
                gain_drift_db: 0.0,
                tilt_drift_db: 0.0,
            }],
            stems_since_pilot: 0,
            sample_rate_hz,
            topology_mode,
            pivot_ctrls: pivot_ctrls.to_vec(),
            tail_pad_48k,
        })
    }

    pub(super) fn on_physical_stem_captured(
        &mut self,
        target: &mut dyn DistillationTarget,
        total_stems_captured: usize,
    ) -> Result<(), DnamError> {
        self.stems_since_pilot += 1;
        if self.stems_since_pilot >= THERMAL_PILOT_INTERVAL_STEMS {
            let stem_idx = total_stems_captured.saturating_sub(1);
            let wet = Self::render_pilot(
                target,
                &self.pilot_dry_48k,
                self.sample_rate_hz,
                self.topology_mode,
                &self.pivot_ctrls,
                self.tail_pad_48k,
                &format!("thermal_pilot_{stem_idx}"),
            )?;
            self.measurements.push(measure_thermal_pilot_drift(
                &self.baseline_wet_48k,
                &wet,
                stem_idx,
            ));
            self.stems_since_pilot = 0;
        }
        Ok(())
    }

    pub(super) fn finish_and_detrend(
        mut self,
        target: &mut dyn DistillationTarget,
        specs: &mut [VaultCaptureSpec],
    ) -> Result<usize, DnamError> {
        if self.stems_since_pilot > 0 && specs.len() > 1 {
            let last_idx = specs.len() - 1;
            let wet = Self::render_pilot(
                target,
                &self.pilot_dry_48k,
                self.sample_rate_hz,
                self.topology_mode,
                &self.pivot_ctrls,
                self.tail_pad_48k,
                &format!("thermal_pilot_{last_idx}"),
            )?;
            self.measurements.push(measure_thermal_pilot_drift(
                &self.baseline_wet_48k,
                &wet,
                last_idx,
            ));
        }
        Ok(detrend_vault_specs_with_thermal_pilots(
            specs,
            &self.measurements,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::align::realign_fractional_kaiser64;
    use crate::proj::schema::StemProvenance;
    use crate::targets::{StemResponse, StemStimulus};

    #[test]
    fn test_thermal_pilot_150ms_measures_and_detrends_gain_and_tilt_drift() {
        let pilot = synthesize_thermal_pilot_150ms_48k();
        assert_eq!(pilot.len(), THERMAL_PILOT_SAMPLES_48K);
        let peak = pilot
            .iter()
            .fold(0.0_f64, |m, &v| m.max(f64::from(v).abs()));
        assert!(peak <= 0.50 * ADC_PEAK_GOVERNOR_FS + 1.0e-6);

        // Inject +0.12 dB broadband gain drift + +0.24 dB spectral tilt + 17.35-sample lag.
        let mut drifted = realign_fractional_kaiser64(&pilot, -17.35, 0.0, false);
        detrend_audio_thermal_drift(&mut drifted, -0.12, -0.24);
        let meas = measure_thermal_pilot_drift(&pilot, &drifted, 8);
        assert!(
            (meas.gain_drift_db - 0.12).abs() < 0.005,
            "gain_drift_db={}",
            meas.gain_drift_db
        );
        assert!(
            (meas.tilt_drift_db - 0.24).abs() < 0.005,
            "tilt_drift_db={}",
            meas.tilt_drift_db
        );

        let mut corrected = drifted.clone();
        detrend_audio_thermal_drift(&mut corrected, meas.gain_drift_db, meas.tilt_drift_db);
        let residual = measure_thermal_pilot_drift(&pilot, &corrected, 8);
        assert!(
            residual.gain_drift_db.abs() < 0.005 && residual.tilt_drift_db.abs() < 0.005,
            "residual={residual:?}"
        );

        // Piecewise-linear vault detrending across 9 mono + stereo stems with periodic pilot at stem 8.
        let mk_spec = |idx: usize, stereo: bool, g_db: f64, t_db: f64| -> VaultCaptureSpec {
            let mut l = pilot.clone();
            detrend_audio_thermal_drift(&mut l, -g_db, -t_db);
            let r_opt = stereo.then(|| l.clone());
            let mut words = Vec::with_capacity(l.len() * if stereo { 2 } else { 1 });
            for i in 0..l.len() {
                words.push(F32::new(l[i]));
                if let Some(ref r) = r_opt {
                    words.push(F32::new(r[i]));
                }
            }
            let (psd_88, spec_4096) = compute_stmc_psd_88_and_spectral_4096(&l, r_opt.as_deref());
            VaultCaptureSpec {
                stem_id: format!("stem_{idx}"),
                is_reference_pivot: idx == 0,
                enabled: true,
                is_stereo: stereo,
                pad_gain_f32: 1.0,
                fractional_lag_samples_f32: 0.0,
                controls_meta: BTreeMap::new(),
                provenance: StemProvenance {
                    input_pcm_sha256: compute_pcm_sha256(&pilot),
                    target_pcm_sha256: compute_pcm_sha256(&l),
                    num_frames: l.len() as u64,
                },
                user_metadata: BTreeMap::new(),
                extracted_physics: None,
                windows: Vec::new(),
                band_psd_summary_88: psd_88,
                n_comb_bins: 16,
                spectral_summary_4096: spec_4096,
                wet_coreset_fp32: words.as_bytes().to_vec(),
                optional_spcm: None,
            }
        };

        let mut specs: Vec<VaultCaptureSpec> = (0..=8)
            .map(|i| {
                let frac = (i as f64) / 8.0;
                mk_spec(i, i % 2 == 1, 0.12 * frac, 0.24 * frac)
            })
            .collect();
        let pilots = [
            ThermalPilotMeasurement {
                stem_index: 0,
                gain_drift_db: 0.0,
                tilt_drift_db: 0.0,
            },
            meas,
        ];
        let modified = detrend_vault_specs_with_thermal_pilots(&mut specs, &pilots);
        assert_eq!(modified, 8);
        for (idx, spec) in specs.iter().enumerate() {
            let words = <[F32] as FromBytes>::ref_from_bytes(&spec.wet_coreset_fp32).unwrap();
            let wet_l: Vec<f32> = if spec.is_stereo {
                words
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|c| c[0].get())
                    .collect()
            } else {
                words.iter().map(|w| w.get()).collect()
            };
            let res = measure_thermal_pilot_drift(&pilot, &wet_l, idx);
            assert!(
                res.gain_drift_db.abs() < 0.008 && res.tilt_drift_db.abs() < 0.008,
                "stem {idx} residual={res:?}"
            );
            assert_eq!(
                spec.provenance.target_pcm_sha256,
                compute_pcm_sha256(&wet_l)
            );
        }
    }

    #[test]
    fn test_thermal_pilot_edge_guards_silent_short_and_zero_drift_noop() {
        let short = vec![0.1_f32; 512];
        let z = measure_thermal_pilot_drift(&short, &short, 3);
        assert_eq!((z.gain_drift_db, z.tilt_drift_db), (0.0, 0.0));
        let silent = vec![0.0_f32; THERMAL_PILOT_SAMPLES_48K];
        let zs = measure_thermal_pilot_drift(&silent, &silent, 4);
        assert_eq!((zs.gain_drift_db, zs.tilt_drift_db), (0.0, 0.0));

        let mut empty = Vec::<f32>::new();
        detrend_audio_thermal_drift(&mut empty, 0.5, 0.5);
        let mut buf = vec![0.25_f32; 16];
        detrend_audio_thermal_drift(&mut buf, f64::NAN, 0.1);
        assert_eq!(buf[0], 0.25);
        detrend_audio_thermal_drift(&mut buf, 1.0e-6, 0.0);
        assert_eq!(buf[0], 0.25);
        detrend_audio_thermal_drift(&mut buf, 0.20, 0.0);
        assert!((buf[0] - (0.25 * 10.0_f64.powf(-0.20 / 20.0)) as f32).abs() < 1.0e-6);

        let mut no_specs: Vec<VaultCaptureSpec> = Vec::new();
        assert_eq!(
            detrend_vault_specs_with_thermal_pilots(&mut no_specs, &[]),
            0
        );
        assert_eq!(interpolate_pilot_drift(&[], 0), (0.0, 0.0));
    }

    #[test]
    fn test_periodic_thermal_pilot_session_interleaves_every_8_stems_and_detrends() {
        struct DriftingPilotTarget {
            pilot_calls: usize,
        }
        impl DistillationTarget for DriftingPilotTarget {
            fn reset_state(&mut self) {}
            fn render_stem(&mut self, stim: &StemStimulus) -> Result<StemResponse, DnamError> {
                let g_db = 0.06 * (self.pilot_calls as f64);
                let t_db = 0.10 * (self.pilot_calls as f64);
                self.pilot_calls += 1;
                let mut out_1 = stim.in_1.clone();
                detrend_audio_thermal_drift(&mut out_1, -g_db, -t_db);
                Ok(StemResponse {
                    stem_id: stim.stem_id.clone(),
                    sample_rate_hz: stim.sample_rate_hz,
                    out_1,
                    out_2: None,
                    out_3: None,
                    out_4: None,
                    internal_nodes: BTreeMap::new(),
                })
            }
        }

        let mut target = DriftingPilotTarget { pilot_calls: 0 };
        let mut session = PeriodicThermalPilotSession::start(
            &mut target,
            48_000,
            TopologyProbeMode::Mono1To1,
            &[0.5],
            0,
        )
        .unwrap();
        assert_eq!(target.pilot_calls, 1);

        let pilot = synthesize_thermal_pilot_150ms_48k();
        let mut specs: Vec<VaultCaptureSpec> = (0..11)
            .map(|idx| {
                let mut l = pilot.clone();
                let g_db = 0.06 * (idx as f64) / 8.0;
                let t_db = 0.10 * (idx as f64) / 8.0;
                detrend_audio_thermal_drift(&mut l, -g_db, -t_db);
                let words: Vec<F32> = l.iter().map(|&v| F32::new(v)).collect();
                let (psd_88, spec_4096) = compute_stmc_psd_88_and_spectral_4096(&l, None);
                VaultCaptureSpec {
                    stem_id: format!("s_{idx}"),
                    is_reference_pivot: idx == 0,
                    enabled: true,
                    is_stereo: false,
                    pad_gain_f32: 1.0,
                    fractional_lag_samples_f32: 0.0,
                    controls_meta: BTreeMap::new(),
                    provenance: StemProvenance {
                        input_pcm_sha256: compute_pcm_sha256(&pilot),
                        target_pcm_sha256: compute_pcm_sha256(&l),
                        num_frames: l.len() as u64,
                    },
                    user_metadata: BTreeMap::new(),
                    extracted_physics: None,
                    windows: Vec::new(),
                    band_psd_summary_88: psd_88,
                    n_comb_bins: 16,
                    spectral_summary_4096: spec_4096,
                    wet_coreset_fp32: words.as_bytes().to_vec(),
                    optional_spcm: None,
                }
            })
            .collect();

        for total in 2..=11 {
            session
                .on_physical_stem_captured(&mut target, total)
                .unwrap();
        }
        assert_eq!(target.pilot_calls, 2);
        let modified = session.finish_and_detrend(&mut target, &mut specs).unwrap();
        assert_eq!(target.pilot_calls, 3);
        assert_eq!(modified, 10);
        assert!(
            specs[8]
                .user_metadata
                .contains_key("thermal_detrend_gain_db")
        );
    }
}
