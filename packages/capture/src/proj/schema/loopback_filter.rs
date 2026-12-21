#![forbid(unsafe_code)]
//! Complex interface loopback inverse filter schema (`CalibrationBiquad`,
//! `LoopbackInverseFilter`) persisted optionally inside `DnamProjManifest::calibration_summary`
//! (`ref[train.capture.calib.loopback]`, `0` new `.dnam-proj` FourCCs).

use dnam_engine::schema::DnamError;
use serde::{Deserialize, Serialize};

const fn default_wiener_floor_db() -> f64 {
    -24.0
}

/// Second-order Direct Form II biquad section (`a0 = 1.0`) stored in [`LoopbackInverseFilter`].
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct CalibrationBiquad {
    /// Feedforward tap `b0`.
    pub b0: f64,
    /// Feedforward tap `b1`.
    pub b1: f64,
    /// Feedforward tap `b2`.
    pub b2: f64,
    /// Feedback tap `a1`.
    pub a1: f64,
    /// Feedback tap `a2`.
    pub a2: f64,
}

impl CalibrationBiquad {
    /// Exact identity section $H(z) = 1$.
    #[must_use]
    pub const fn identity() -> Self {
        Self {
            b0: 1.0,
            b1: 0.0,
            b2: 0.0,
            a1: 0.0,
            a2: 0.0,
        }
    }

    /// True iff all coefficients are finite and both poles lie strictly inside the unit circle
    /// (`|a2| < 1` and `|a1| < 1 + a2`, Jury stability criterion).
    #[must_use]
    pub fn is_stable(&self) -> bool {
        self.b0.is_finite()
            && self.b1.is_finite()
            && self.b2.is_finite()
            && self.a1.is_finite()
            && self.a2.is_finite()
            && self.a2.abs() < 1.0
            && self.a1.abs() < 1.0 + self.a2
    }

    /// True iff this section is strictly stable and satisfies unit-magnitude allpass symmetry
    /// (`b0 == a2`, `b1 == a1`, `b2 == 1` or exact identity `b = [1, 0, 0], a = [0, 0]`).
    #[must_use]
    pub fn is_allpass(&self) -> bool {
        if !self.is_stable() {
            return false;
        }
        let is_id = (self.b0 - 1.0).abs() <= 1.0e-12
            && self.b1.abs() <= 1.0e-12
            && self.b2.abs() <= 1.0e-12
            && self.a1.abs() <= 1.0e-12
            && self.a2.abs() <= 1.0e-12;
        let is_ap = (self.b0 - self.a2).abs() <= 1.0e-6
            && (self.b1 - self.a1).abs() <= 1.0e-6
            && (self.b2 - 1.0).abs() <= 1.0e-6;
        is_id || is_ap
    }

    /// Evaluates complex frequency response $H(e^{j\omega})$ at normalized radian frequency `omega`.
    #[must_use]
    pub fn eval_freq(&self, omega: f64) -> (f64, f64) {
        let c1 = omega.cos();
        let s1 = -omega.sin();
        let c2 = (2.0 * omega).cos();
        let s2 = -(2.0 * omega).sin();
        let nr = self.b0 + self.b1 * c1 + self.b2 * c2;
        let ni = self.b1 * s1 + self.b2 * s2;
        let dr = 1.0 + self.a1 * c1 + self.a2 * c2;
        let di = self.a1 * s1 + self.a2 * s2;
        let denom = (dr * dr + di * di).max(1.0e-30);
        ((nr * dr + ni * di) / denom, (ni * dr - nr * di) / denom)
    }

    /// Filters `buf` causally in place (`0..len`) using Direct Form II Transposed in IEEE-754 `f64`.
    pub fn process_in_place(&self, buf: &mut [f64]) {
        if (self.b0 - 1.0).abs() <= 1.0e-15
            && self.b1 == 0.0
            && self.b2 == 0.0
            && self.a1 == 0.0
            && self.a2 == 0.0
        {
            return;
        }
        let mut s1 = 0.0_f64;
        let mut s2 = 0.0_f64;
        for sample in buf.iter_mut() {
            let x = *sample;
            let y = self.b0 * x + s1;
            s1 = self.b1 * x - self.a1 * y + s2;
            s2 = self.b2 * x - self.a2 * y;
            *sample = y;
        }
    }

    /// Filters `buf` anti-causally in place (`(0..len).rev()`) using Direct Form II Transposed in
    /// IEEE-754 `f64`, realizing the exact inverse allpass response $A(e^{-j\omega}) = A^{-1}(e^{j\omega})$
    /// with unconditional stability (`|p| < 1`) during offline stem sealing.
    pub fn process_reversed_in_place(&self, buf: &mut [f64]) {
        if (self.b0 - 1.0).abs() <= 1.0e-15
            && self.b1 == 0.0
            && self.b2 == 0.0
            && self.a1 == 0.0
            && self.a2 == 0.0
        {
            return;
        }
        let mut s1 = 0.0_f64;
        let mut s2 = 0.0_f64;
        for sample in buf.iter_mut().rev() {
            let x = *sample;
            let y = self.b0 * x + s1;
            s1 = self.b1 * x - self.a1 * y + s2;
            s2 = self.b2 * x - self.a2 * y;
            *sample = y;
        }
    }
}

/// Complex interface loopback inverse filter $H_{\mathrm{CALB}}^{-1}(e^{j\omega})$ fitted to the
/// `0.5 s` Phase-0 `CALB` log chirp (`4` minimum-phase + `2` allpass biquads, `-24 dB` Wiener
/// floor, unconditionally stable `|p| < 1`, `ref[train.capture.calib.loopback]`).
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct LoopbackInverseFilter {
    /// Sample rate in Hz at which the biquads were fitted (`8,000..=384,000`).
    pub sample_rate_hz: u32,
    /// Scalar passband gain normalization factor (`> 0.0`).
    pub gain: f64,
    /// Four unconditionally stable (`|p| < 1`) minimum-phase biquad sections (`R-VF`).
    pub min_phase_biquads: [CalibrationBiquad; 4],
    /// Two unconditionally stable (`|p| < 1`) allpass biquad sections equalizing residual phase.
    pub allpass_biquads: [CalibrationBiquad; 2],
    /// Wiener regularization floor in dB (canonical `-24.0`).
    #[serde(default = "default_wiener_floor_db")]
    pub wiener_floor_db: f64,
    /// Signed fractional delay refinement in samples compensating converter group-delay alignment
    /// offset (`-64.0..=64.0`).
    #[serde(default)]
    pub extra_delay_samples: f64,
    /// Measured loopback residual null over the active `CALB` chirp in dB.
    #[serde(default)]
    pub loopback_null_db: f64,
}

impl LoopbackInverseFilter {
    /// Exact identity loopback inverse at `sample_rate_hz`.
    #[must_use]
    pub const fn identity(sample_rate_hz: u32) -> Self {
        Self {
            sample_rate_hz,
            gain: 1.0,
            min_phase_biquads: [CalibrationBiquad::identity(); 4],
            allpass_biquads: [CalibrationBiquad::identity(); 2],
            wiener_floor_db: default_wiener_floor_db(),
            extra_delay_samples: 0.0,
            loopback_null_db: -160.0,
        }
    }

    /// Validates sample rate, finite gains, strict biquad stability (`|p| < 1`), and allpass symmetry.
    pub fn validate(&self) -> Result<(), DnamError> {
        if !(8_000..=384_000).contains(&self.sample_rate_hz) {
            return Err(DnamError::InvalidSampleRate(self.sample_rate_hz));
        }
        if !self.gain.is_finite()
            || self.gain <= 0.0
            || !self.wiener_floor_db.is_finite()
            || !self.extra_delay_samples.is_finite()
            || !(-64.0..=64.0).contains(&self.extra_delay_samples)
            || !self.loopback_null_db.is_finite()
        {
            return Err(DnamError::SchemaValidationError(
                "loopback_inverse contains invalid or non-finite scalar field".to_string(),
            ));
        }
        if !self
            .min_phase_biquads
            .iter()
            .all(CalibrationBiquad::is_stable)
        {
            return Err(DnamError::SchemaValidationError(
                "loopback_inverse min_phase_biquads contains unstable pole (|p| >= 1)".to_string(),
            ));
        }
        if !self
            .allpass_biquads
            .iter()
            .all(CalibrationBiquad::is_allpass)
        {
            return Err(DnamError::SchemaValidationError(
                "loopback_inverse allpass_biquads contains unstable or non-allpass section"
                    .to_string(),
            ));
        }
        Ok(())
    }

    /// True when the inverse filter is exact unity identity (no filtering required).
    #[must_use]
    pub fn is_identity(&self) -> bool {
        let is_id_bq = |b: &CalibrationBiquad| {
            (b.b0 - 1.0).abs() <= 1.0e-12
                && b.b1.abs() <= 1.0e-12
                && b.b2.abs() <= 1.0e-12
                && b.a1.abs() <= 1.0e-12
                && b.a2.abs() <= 1.0e-12
        };
        (self.gain - 1.0).abs() <= 1.0e-12
            && self.extra_delay_samples.abs() <= 1.0e-12
            && self.min_phase_biquads.iter().all(is_id_bq)
            && self.allpass_biquads.iter().all(is_id_bq)
    }

    /// Evaluates complex transfer function $H_{\mathrm{CALB}}^{-1}(e^{j\omega})$ at `omega`
    /// (`min_phase_biquads` forward at `+omega`, `allpass_biquads` time-reversed at `-omega`,
    /// and fractional phase shift `e^{+j * omega * extra_delay_samples}`).
    #[must_use]
    pub fn eval_freq(&self, omega: f64) -> (f64, f64) {
        let (mut re, mut im) = (self.gain, 0.0_f64);
        for bq in &self.min_phase_biquads {
            let (hr, hi) = bq.eval_freq(omega);
            let nr = re * hr - im * hi;
            let ni = re * hi + im * hr;
            re = nr;
            im = ni;
        }
        for bq in &self.allpass_biquads {
            let (hr, hi) = bq.eval_freq(-omega);
            let nr = re * hr - im * hi;
            let ni = re * hi + im * hr;
            re = nr;
            im = ni;
        }
        if self.extra_delay_samples.abs() > 1.0e-12 {
            let ang = omega * self.extra_delay_samples;
            let (ca, sa) = (ang.cos(), ang.sin());
            let nr = re * ca - im * sa;
            let ni = re * sa + im * ca;
            re = nr;
            im = ni;
        }
        (re, im)
    }

    /// Applies the `4` causal minimum-phase biquads, `2` time-reversed stable allpass biquads,
    /// and scalar gain to `samples` at `self.sample_rate_hz`.
    #[must_use]
    pub fn apply_biquads(&self, samples: &[f32]) -> Vec<f32> {
        if samples.is_empty() || self.is_identity() {
            return samples.to_vec();
        }
        let mut work: Vec<f64> = samples
            .iter()
            .map(|&s| {
                if s.is_finite() {
                    f64::from(s) * self.gain
                } else {
                    0.0
                }
            })
            .collect();
        for bq in &self.min_phase_biquads {
            bq.process_in_place(&mut work);
        }
        for bq in &self.allpass_biquads {
            bq.process_reversed_in_place(&mut work);
        }
        work.into_iter()
            .map(|v| if v.is_finite() { v as f32 } else { 0.0 })
            .collect()
    }

    /// Deconvolves an already lag-aligned wet buffer at `self.sample_rate_hz`, compensating any
    /// non-zero `extra_delay_samples` absorbed during allpass equalization.
    #[must_use]
    pub fn deconvolve_aligned(&self, aligned_wet: &[f32]) -> Vec<f32> {
        let filtered = self.apply_biquads(aligned_wet);
        if self.extra_delay_samples.abs() > 1.0e-9 && !filtered.is_empty() {
            crate::align::realign_fractional_kaiser64(
                &filtered,
                self.extra_delay_samples,
                0.0,
                false,
            )
        } else {
            filtered
        }
    }

    /// Deconvolves an aligned wet buffer captured at `sample_rate_hz`, resampling cleanly if
    /// `sample_rate_hz != self.sample_rate_hz`.
    #[must_use]
    pub fn deconvolve_aligned_at_rate(&self, aligned_wet: &[f32], sample_rate_hz: u32) -> Vec<f32> {
        if aligned_wet.is_empty() || self.is_identity() {
            return aligned_wet.to_vec();
        }
        let sr = sample_rate_hz.clamp(8_000, 384_000);
        if sr == self.sample_rate_hz {
            return self.deconvolve_aligned(aligned_wet);
        }
        let mid_len =
            crate::resampler::resampled_frame_len(aligned_wet.len(), sr, self.sample_rate_hz);
        let at_calb_sr = crate::resampler::resample_arbitrary_rate(
            aligned_wet,
            sr,
            self.sample_rate_hz,
            Some(mid_len),
        );
        let deconv = self.deconvolve_aligned(&at_calb_sr);
        crate::resampler::resample_arbitrary_rate(
            &deconv,
            self.sample_rate_hz,
            sr,
            Some(aligned_wet.len()),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_loopback_inverse_filter_validation_allpass_identity_and_serde_defaults() {
        let id = LoopbackInverseFilter::identity(48_000);
        assert!(id.validate().is_ok());
        assert!(id.is_identity());
        assert_eq!(id.apply_biquads(&[0.25, -0.5]), vec![0.25, -0.5]);
        assert_eq!(
            id.deconvolve_aligned_at_rate(&[0.25, -0.5], 96_000),
            vec![0.25, -0.5]
        );
        let (re, im) = id.eval_freq(0.4);
        assert!((re - 1.0).abs() < 1.0e-12 && im.abs() < 1.0e-12);

        // Unstable min-phase pole rejected
        let mut bad_mp = id;
        bad_mp.min_phase_biquads[0].a2 = 1.05;
        assert!(bad_mp.validate().is_err());

        // Non-allpass allpass section rejected
        let mut bad_ap = id;
        bad_ap.allpass_biquads[0] = CalibrationBiquad {
            b0: 0.5,
            b1: 0.1,
            b2: 0.2,
            a1: 0.1,
            a2: 0.3,
        };
        assert!(bad_ap.validate().is_err());

        // Valid 2nd-order allpass preserves unit magnitude across all frequencies
        let mut good_ap = id;
        good_ap.allpass_biquads[0] = CalibrationBiquad {
            b0: 0.45,
            b1: -0.60,
            b2: 1.0,
            a1: -0.60,
            a2: 0.45,
        };
        assert!(good_ap.validate().is_ok());
        assert!(!good_ap.is_identity());
        for k in 1..20 {
            let omega = (k as f64) * 0.15;
            let (hr, hi) = good_ap.eval_freq(omega);
            let mag = hr.hypot(hi);
            assert!((mag - 1.0).abs() < 1.0e-12, "allpass mag={mag}");
        }

        // Invalid sample rate / out-of-range extra_delay / non-positive gain rejected
        let mut bad_sr = id;
        bad_sr.sample_rate_hz = 4_000;
        assert!(bad_sr.validate().is_err());
        let mut bad_g = id;
        bad_g.gain = 0.0;
        assert!(bad_g.validate().is_err());
        let mut bad_d = id;
        bad_d.extra_delay_samples = -65.0;
        assert!(bad_d.validate().is_err());
        let mut neg_d = id;
        neg_d.extra_delay_samples = -0.68;
        assert!(neg_d.validate().is_ok());

        // Resampled path + non-zero extra_delay_samples + NaN sanitization
        let mut delayed = good_ap;
        delayed.extra_delay_samples = 0.5;
        let out_96k = delayed
            .deconvolve_aligned_at_rate(&[0.2, f32::NAN, -0.3, 0.1, 0.0, 0.0, 0.0, 0.0], 96_000);
        assert_eq!(out_96k.len(), 8);
        assert!(out_96k.iter().all(|v| v.is_finite()));

        // JSON defaults when optional scalar fields omitted
        let id_mp = [CalibrationBiquad::identity(); 4];
        let id_ap = [CalibrationBiquad::identity(); 2];
        let min_json = serde_json::json!({
            "sample_rate_hz": 48000,
            "gain": 1.0,
            "min_phase_biquads": id_mp,
            "allpass_biquads": id_ap
        });
        let parsed: LoopbackInverseFilter = serde_json::from_value(min_json).unwrap();
        assert_eq!(parsed.wiener_floor_db, -24.0);
        assert_eq!(parsed.extra_delay_samples, 0.0);
        assert!(parsed.validate().is_ok());
    }
}
