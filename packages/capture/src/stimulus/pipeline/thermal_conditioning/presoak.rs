#![forbid(unsafe_code)]
#![warn(missing_docs, missing_debug_implementations)]
//! High-Memory (`> 300 ms`) `250 ms` Pre-Soak Detection and Broadband Conditioning Waveform
//! (`stimulus::pipeline::thermal_conditioning::presoak`).

use std::collections::BTreeMap;
use std::f64::consts::{PI, TAU};

use crate::CANONICAL_TRAINER_SAMPLE_RATE_HZ;
use crate::proj::schema::ExtractedPhysics;
use crate::stimulus::fft::ADC_PEAK_GOVERNOR_FS;

/// Stage-A decay/release threshold (`0.30 s` = `300 ms`) above which stationary stems prepend
/// `250 ms` of broadband pre-soak conditioning for optical/thermal state settling.
pub const HIGH_MEMORY_RECOVERY_THRESHOLD_S: f64 = 0.30;

/// High-memory pre-soak conditioning length (`250 ms` = `12,000` frames at `48 kHz`), chosen so
/// every standard audio sample rate (`44.1..=384 kHz`) maps `0.25 s` to an exact integer frame count.
pub const HIGH_MEMORY_PRESOAK_FRAMES_48K: usize = (CANONICAL_TRAINER_SAMPLE_RATE_HZ as usize) / 4;

const _: () = assert!(HIGH_MEMORY_PRESOAK_FRAMES_48K == 12_000);

#[inline]
pub(super) fn hann_fade(i: usize, total: usize, ramp: usize) -> f64 {
    if total == 0 || ramp == 0 {
        return 1.0;
    }
    let r = ramp.min(total / 2).max(1);
    if i < r {
        0.5 * (1.0 - (PI * (i as f64) / (r as f64)).cos())
    } else if i + r >= total {
        let rem = total - 1 - i;
        0.5 * (1.0 - (PI * (rem as f64) / (r as f64)).cos())
    } else {
        1.0
    }
}

/// Returns `true` when Stage-A physics descriptors or metadata report decay/release memory
/// exceeding `300 ms` (`0.30 s`), activating `250 ms` stationary stem pre-soak conditioning.
#[must_use]
pub fn needs_high_memory_presoak(
    ep: Option<&ExtractedPhysics>,
    user_metadata: &BTreeMap<String, serde_json::Value>,
) -> bool {
    if ep.is_some_and(|p| {
        p.edc_t60_s.is_finite() && f64::from(p.edc_t60_s) > HIGH_MEMORY_RECOVERY_THRESHOLD_S
    }) {
        return true;
    }
    let threshold_ms = HIGH_MEMORY_RECOVERY_THRESHOLD_S * 1_000.0;
    let meta_f64 = |key: &str| -> Option<f64> {
        user_metadata
            .get(key)
            .and_then(serde_json::Value::as_f64)
            .filter(|v| v.is_finite())
    };
    meta_f64("phys_rt60_s").is_some_and(|s| s > HIGH_MEMORY_RECOVERY_THRESHOLD_S)
        || meta_f64("phys_rt60_ms").is_some_and(|ms| ms > threshold_ms)
        || meta_f64("phys_dyn_release_ms").is_some_and(|ms| ms > threshold_ms)
        || meta_f64("phys_recovery_tau_ms").is_some_and(|ms| ms > threshold_ms)
}

/// Synthesizes a deterministic `250 ms` (`12,000`-frame @ `48 kHz`) `-12 dBFS` RMS broadband
/// pink-tilted pre-soak burst capped strictly `<= ADC_PEAK_GOVERNOR_FS` to pre-condition slow
/// optical/thermal cells (`> 300 ms`) ahead of stationary capture stems.
#[must_use]
pub fn synthesize_high_memory_presoak_250ms_48k() -> Vec<f32> {
    const TONES_HZ: [f64; 12] = [
        82.406_89,
        130.812_78,
        196.0,
        293.664_77,
        440.0,
        659.255_11,
        987.766_60,
        1_479.977_69,
        2_217.461_05,
        3_322.437_58,
        4_978.031_74,
        7_458.620_18,
    ];
    let n = HIGH_MEMORY_PRESOAK_FRAMES_48K;
    let sr = f64::from(CANONICAL_TRAINER_SAMPLE_RATE_HZ);
    let mut raw = Vec::with_capacity(n);
    let mut sum_sq = 0.0_f64;
    let mut peak = 1.0e-12_f64;
    for i in 0..n {
        let t = (i as f64) / sr;
        let mut s = 0.0_f64;
        for (k, &f_hz) in TONES_HZ.iter().enumerate() {
            let weight = (1.0 + (f_hz / 1_200.0).powi(2)).powf(-0.25);
            let phase = -PI * ((k * (k + 1)) as f64) / (TONES_HZ.len() as f64);
            s += weight * (TAU * f_hz * t + phase).sin();
        }
        let v = hann_fade(i, n, 48) * s;
        sum_sq += v * v;
        peak = peak.max(v.abs());
        raw.push(v);
    }
    let rms = (sum_sq / (n as f64)).sqrt().max(1.0e-12);
    let target_rms = 10.0_f64.powf(-12.0 / 20.0);
    let scale = (target_rms / rms).min((0.92 * ADC_PEAK_GOVERNOR_FS) / peak);
    raw.into_iter().map(|v| (v * scale) as f32).collect()
}

#[cfg(test)]
mod tests {
    use dnam_engine::schema::DnamError;

    use super::*;
    use crate::stimulus::laws::TopologyProbeMode;
    use crate::stimulus::pipeline::fullband::{StemRenderRequest, render_stem_48k};
    use crate::targets::{DistillationTarget, StemResponse, StemStimulus};

    #[test]
    fn test_high_memory_presoak_detection_and_250ms_optical_settling() {
        let mut meta = BTreeMap::new();
        assert!(!needs_high_memory_presoak(None, &meta));
        let short_ep = ExtractedPhysics {
            edc_t60_s: 0.25,
            ..ExtractedPhysics::default()
        };
        assert!(!needs_high_memory_presoak(Some(&short_ep), &meta));
        let long_ep = ExtractedPhysics {
            edc_t60_s: 0.45,
            ..ExtractedPhysics::default()
        };
        assert!(needs_high_memory_presoak(Some(&long_ep), &meta));
        meta.insert("phys_dyn_release_ms".to_string(), serde_json::json!(500.0));
        assert!(needs_high_memory_presoak(Some(&short_ep), &meta));

        let presoak = synthesize_high_memory_presoak_250ms_48k();
        assert_eq!(presoak.len(), HIGH_MEMORY_PRESOAK_FRAMES_48K);
        let peak = presoak
            .iter()
            .fold(0.0_f64, |m, &v| m.max(f64::from(v).abs()));
        assert!(peak <= ADC_PEAK_GOVERNOR_FS + 1.0e-6, "peak={peak}");

        struct OpticalTarget {
            env: f64,
        }
        impl DistillationTarget for OpticalTarget {
            fn reset_state(&mut self) {
                self.env = 0.0;
            }
            fn render_stem(&mut self, stim: &StemStimulus) -> Result<StemResponse, DnamError> {
                let sr = f64::from(stim.sample_rate_hz.max(1));
                let a_att = (-1.0 / (0.04 * sr)).exp();
                let a_rel = (-1.0 / (0.50 * sr)).exp();
                let mut out_1 = Vec::with_capacity(stim.in_1.len());
                for &x in &stim.in_1 {
                    let lv = f64::from(x).abs();
                    let coef = if lv > self.env { a_att } else { a_rel };
                    self.env = coef * self.env + (1.0 - coef) * lv;
                    let gr = 1.0 / (1.0 + 6.0 * self.env);
                    out_1.push((f64::from(x) * gr) as f32);
                }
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

        let probe = synthesize_high_memory_presoak_250ms_48k();
        let mut target = OpticalTarget { env: 0.0 };
        let (cold, _) = render_stem_48k(
            &mut target,
            StemRenderRequest {
                stem_id: "cold",
                sample_rate_hz: 48_000,
                topology_mode: TopologyProbeMode::Mono1To1,
                dry_l_48k: &probe,
                dry_r_48k: None,
                aux_in_3_48k: None,
                ctrl_start: &[],
                ctrl_end: None,
                tail_pad_48k: 0,
                presoak_48k: None,
            },
        )
        .unwrap();
        let (warm, _) = render_stem_48k(
            &mut target,
            StemRenderRequest {
                stem_id: "warm",
                sample_rate_hz: 48_000,
                topology_mode: TopologyProbeMode::Mono1To1,
                dry_l_48k: &probe,
                dry_r_48k: None,
                aux_in_3_48k: None,
                ctrl_start: &[],
                ctrl_end: None,
                tail_pad_48k: 0,
                presoak_48k: Some(&presoak),
            },
        )
        .unwrap();
        assert_eq!(warm.len(), probe.len());
        let rms = |s: &[f32]| -> f64 {
            (s.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / (s.len() as f64)).sqrt()
        };
        let cold_err_db = (20.0 * (rms(&cold[..2_400]) / rms(&cold[9_600..])).log10()).abs();
        let warm_err_db = (20.0 * (rms(&warm[..2_400]) / rms(&warm[9_600..])).log10()).abs();
        assert!(
            warm_err_db < cold_err_db * 0.35 && warm_err_db < 0.8,
            "cold_err_db={cold_err_db:.2} warm_err_db={warm_err_db:.2}"
        );
    }
}
