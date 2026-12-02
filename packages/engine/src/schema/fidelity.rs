//! Non-blocking `8-Domain UATT` perceptual fidelity telemetry (`TierFidelityProfile`) and
//! progressive plain-English creator advisory schema (`FidelityAdvisoryReport`).
//!
//! Canonical Reference: `docs/specs/containers/dnam_binary_format.md` (§5.2b) and
//! `docs/specs/architecture/psychoacoustic_quality_and_tiers.md` (`r[qual.advisory.non-blocking]`).

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use serde::{Deserialize, Serialize};

use super::error::DnamError;

/// Canonical schema version for [`TierFidelityProfile`] and [`FidelityAdvisoryReport`].
pub const FIDELITY_SCHEMA_VERSION: u32 = 1;

#[inline]
fn check_finite(field: &'static str, value: f32) -> Result<(), DnamError> {
    if !value.is_finite() {
        return Err(DnamError::SchemaValidationError(format!(
            "{field} ({value}) must be finite"
        )));
    }
    Ok(())
}

#[inline]
fn check_finite_non_neg(field: &'static str, value: f32) -> Result<(), DnamError> {
    if !value.is_finite() || value < 0.0 {
        return Err(DnamError::SchemaValidationError(format!(
            "{field} ({value}) must be finite and >= 0.0"
        )));
    }
    Ok(())
}

/// Domain 1 spectral balance × input-level telemetry (`dnam_binary_format.md` §5.2b).
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TierToneFidelity {
    /// Global 36-ERB max deviation in dB.
    pub ltas_max_db: f32,
    /// Worst input-level zone (`Zone 0..3`) RMS deviation in dB.
    pub zone_worst_db: f32,
    /// Per-zone (`Zone 0..3`) ERB RMS deviations in dB.
    pub zone_rms_db: [f32; 4],
    /// Center frequency in Hz of the ERB band with largest deviation.
    pub worst_erb_hz: f32,
}

impl TierToneFidelity {
    /// Validates finite non-negative spectral balance metrics.
    pub fn validate(&self) -> Result<(), DnamError> {
        check_finite_non_neg("fidelity_profile.tone.ltas_max_db", self.ltas_max_db)?;
        check_finite_non_neg("fidelity_profile.tone.zone_worst_db", self.zone_worst_db)?;
        for value in self.zone_rms_db {
            check_finite_non_neg("fidelity_profile.tone.zone_rms_db", value)?;
        }
        check_finite_non_neg("fidelity_profile.tone.worst_erb_hz", self.worst_erb_hz)?;
        Ok(())
    }
}

/// Domain 2 narrowband harmonics and `5-View` signed skewness telemetry.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TierWaveshapeFidelity {
    /// Two-sided narrowband harmonic fine-structure RMS error in dB.
    pub harm_fine_db: f32,
    /// Worst `5-View` repeatability-guarded signed amplitude skewness excess.
    pub skew_amp_err: f32,
    /// Worst `5-View` repeatability-guarded signed slope skewness excess.
    pub skew_slope_err: f32,
}

impl TierWaveshapeFidelity {
    /// Validates finite non-negative waveshape metrics.
    pub fn validate(&self) -> Result<(), DnamError> {
        check_finite_non_neg("fidelity_profile.waveshape.harm_fine_db", self.harm_fine_db)?;
        check_finite_non_neg("fidelity_profile.waveshape.skew_amp_err", self.skew_amp_err)?;
        check_finite_non_neg(
            "fidelity_profile.waveshape.skew_slope_err",
            self.skew_slope_err,
        )?;
        Ok(())
    }
}

/// Domain 3 dynamics and Zone-3 transient crest telemetry.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TierDynamicsFidelity {
    /// Native ERBlet log-envelope RMS excess in dB.
    pub env_rms_db: f32,
    /// Zone-3 `99.9%`-ile peak crest factor error in dB.
    pub crest_err_db: f32,
}

impl TierDynamicsFidelity {
    /// Validates finite non-negative dynamics metrics.
    pub fn validate(&self) -> Result<(), DnamError> {
        check_finite_non_neg("fidelity_profile.dynamics.env_rms_db", self.env_rms_db)?;
        check_finite_non_neg("fidelity_profile.dynamics.crest_err_db", self.crest_err_db)?;
        Ok(())
    }
}

/// Domain 4 amplitude modulation and fuzz texture telemetry.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TierModulationAmFidelity {
    /// `0.75..16 Hz` slow transfer modulation error in dB.
    pub am_slow_db: f32,
    /// `16..150 Hz` roughness / fuzz sputter modulation error in dB.
    pub am_rough_db: f32,
}

impl TierModulationAmFidelity {
    /// Validates finite non-negative amplitude modulation metrics.
    pub fn validate(&self) -> Result<(), DnamError> {
        check_finite_non_neg("fidelity_profile.modulation_am.am_slow_db", self.am_slow_db)?;
        check_finite_non_neg(
            "fidelity_profile.modulation_am.am_rough_db",
            self.am_rough_db,
        )?;
        Ok(())
    }
}

/// Domain 5 pitch, tuning, and spectral sweep motion telemetry.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TierPitchMotionFidelity {
    /// `1..16 Hz` vibrato modulation depth error in cents.
    pub fm_vib_cents: f32,
    /// Static energy-weighted pitch detune error in cents.
    pub fm_detune_cents: f32,
    /// Antisymmetric cross-band temporal sweep flux error (`Spin ±`).
    pub spin_2d_db: f32,
}

impl TierPitchMotionFidelity {
    /// Validates finite non-negative pitch and sweep motion metrics.
    pub fn validate(&self) -> Result<(), DnamError> {
        check_finite_non_neg(
            "fidelity_profile.pitch_motion.fm_vib_cents",
            self.fm_vib_cents,
        )?;
        check_finite_non_neg(
            "fidelity_profile.pitch_motion.fm_detune_cents",
            self.fm_detune_cents,
        )?;
        check_finite_non_neg("fidelity_profile.pitch_motion.spin_2d_db", self.spin_2d_db)?;
        Ok(())
    }
}

/// Domain 6 stereo spatial field telemetry.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TierStereoFidelity {
    /// Global `25 ms` inter-channel coherence `IC` error.
    pub ic_err: f32,
    /// Zone-0 decay-tail `IC` error.
    pub tail_ic_err: f32,
    /// Signed complex cross-coherence `IPD/ITD` error.
    pub ipd_err: f32,
    /// Active-frame static `ILD` error in dB.
    pub ild_stat_db: f32,
    /// `0.75..32 Hz` dynamic `ILD` modulation error in dB.
    pub ild_mod_db: f32,
}

impl TierStereoFidelity {
    /// Validates finite non-negative stereo spatial field metrics.
    pub fn validate(&self) -> Result<(), DnamError> {
        check_finite_non_neg("fidelity_profile.stereo.ic_err", self.ic_err)?;
        check_finite_non_neg("fidelity_profile.stereo.tail_ic_err", self.tail_ic_err)?;
        check_finite_non_neg("fidelity_profile.stereo.ipd_err", self.ipd_err)?;
        check_finite_non_neg("fidelity_profile.stereo.ild_stat_db", self.ild_stat_db)?;
        check_finite_non_neg("fidelity_profile.stereo.ild_mod_db", self.ild_mod_db)?;
        Ok(())
    }
}

/// Domain 8 out-of-band and Zwicker aliasing telemetry.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TierArtifactsFidelity {
    /// Subsonic (`< 20 Hz`) excess in dB.
    pub subsonic_db: f32,
    /// Max in-band Zwicker-masked aliasing excess in dB.
    pub alias_zwicker_db: f32,
    /// Frequency in Hz of the peak Zwicker aliasing excess (`0.0` when clean).
    pub alias_peak_hz: f32,
    /// Ultrasonic (`> 20 kHz`) excess in dB.
    pub ultrasonic_db: f32,
}

impl TierArtifactsFidelity {
    /// Validates finite non-negative out-of-band and aliasing metrics.
    pub fn validate(&self) -> Result<(), DnamError> {
        check_finite_non_neg("fidelity_profile.artifacts.subsonic_db", self.subsonic_db)?;
        check_finite_non_neg(
            "fidelity_profile.artifacts.alias_zwicker_db",
            self.alias_zwicker_db,
        )?;
        check_finite_non_neg(
            "fidelity_profile.artifacts.alias_peak_hz",
            self.alias_peak_hz,
        )?;
        check_finite_non_neg(
            "fidelity_profile.artifacts.ultrasonic_db",
            self.ultrasonic_db,
        )?;
        Ok(())
    }
}

/// Label-free `R = 3` repeatability baseline summary (`dnam_binary_format.md` §5.2b).
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TierRepeatabilityFidelity {
    /// Mean coherence `gamma_phase^2` in `[0.0, 1.0]`.
    pub phase_coherence: f32,
    /// Repeatability envelope self-distance RMS in dB.
    pub env_repeat_db: f32,
}

impl TierRepeatabilityFidelity {
    /// Validates finite repeatability bounds (`phase_coherence` in `[0.0, 1.0]`).
    pub fn validate(&self) -> Result<(), DnamError> {
        if !self.phase_coherence.is_finite() || !(0.0..=1.0).contains(&self.phase_coherence) {
            return Err(DnamError::SchemaValidationError(format!(
                "fidelity_profile.repeatability.phase_coherence ({}) must be finite and in [0.0, 1.0]",
                self.phase_coherence
            )));
        }
        check_finite_non_neg(
            "fidelity_profile.repeatability.env_repeat_db",
            self.env_repeat_db,
        )?;
        Ok(())
    }
}

/// Canonical `.dnam` JCS `TierFidelityProfile` (`schema_version = 1`, `dnam_binary_format.md` §5.2b).
///
/// Informational creator telemetry only — `meets_reference_profile == false` NEVER blocks
/// signing, sealing, stripping, loading, or publishing (`r[qual.advisory.non-blocking]`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TierFidelityProfile {
    /// Schema version (`1`).
    pub schema_version: u32,
    /// Domain 1 spectral balance × level.
    pub tone: TierToneFidelity,
    /// Domain 2 harmonics and `5-View` waveform asymmetry.
    pub waveshape: TierWaveshapeFidelity,
    /// Domain 3 dynamics and Zone-3 peak crest.
    pub dynamics: TierDynamicsFidelity,
    /// Domain 4 amplitude modulation and fuzz texture.
    pub modulation_am: TierModulationAmFidelity,
    /// Domain 5 pitch, tuning, and sweep motion.
    pub pitch_motion: TierPitchMotionFidelity,
    /// Domain 6 stereo spatial field.
    pub stereo: TierStereoFidelity,
    /// Domain 7 coherence-gated waveform phase lock in dB (`-120.0` when incoherent).
    pub phase_lock_db: f32,
    /// Domain 8 out-of-band and Zwicker aliasing artifacts.
    pub artifacts: TierArtifactsFidelity,
    /// Label-free `R = 3` repeatability baseline.
    pub repeatability: TierRepeatabilityFidelity,
    /// Informational reference badge (`false` never blocks signing, export, or publishing).
    pub meets_reference_profile: bool,
}

impl Default for TierFidelityProfile {
    fn default() -> Self {
        Self {
            schema_version: FIDELITY_SCHEMA_VERSION,
            tone: TierToneFidelity::default(),
            waveshape: TierWaveshapeFidelity::default(),
            dynamics: TierDynamicsFidelity::default(),
            modulation_am: TierModulationAmFidelity::default(),
            pitch_motion: TierPitchMotionFidelity::default(),
            stereo: TierStereoFidelity::default(),
            phase_lock_db: -120.0,
            artifacts: TierArtifactsFidelity::default(),
            repeatability: TierRepeatabilityFidelity::default(),
            meets_reference_profile: true,
        }
    }
}

impl TierFidelityProfile {
    /// Validates schema version and finite numeric invariants while explicitly allowing
    /// `meets_reference_profile == false` (`r[qual.advisory.non-blocking]`).
    pub fn validate(&self) -> Result<(), DnamError> {
        if self.schema_version != FIDELITY_SCHEMA_VERSION {
            return Err(DnamError::SchemaValidationError(format!(
                "fidelity_profile.schema_version ({}) must equal {FIDELITY_SCHEMA_VERSION}",
                self.schema_version
            )));
        }
        self.tone.validate()?;
        self.waveshape.validate()?;
        self.dynamics.validate()?;
        self.modulation_am.validate()?;
        self.pitch_motion.validate()?;
        self.stereo.validate()?;
        check_finite("fidelity_profile.phase_lock_db", self.phase_lock_db)?;
        self.artifacts.validate()?;
        self.repeatability.validate()?;
        Ok(())
    }
}

/// Non-blocking severity level for a plain-English creator advisory callout.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FidelityAdvisorySeverity {
    /// Informational observation (e.g., hardware cycle-to-cycle variation).
    Info,
    /// Subtle perceptual divergence noticeable on isolated stems or headphones.
    Notice,
    /// Clear perceptual divergence from target hardware (creator decides whether to export).
    Advisory,
}

/// Single plain-English creator advisory callout emitted for a diverged perceptual domain.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FidelityAdvisoryCallout {
    /// Domain identifier (e.g., `"tone"`, `"waveshape"`, `"modulation_am"`, `"stereo"`, `"artifacts"`).
    pub domain: String,
    /// Non-blocking severity classification.
    pub severity: FidelityAdvisorySeverity,
    /// Short plain-English headline.
    pub title: String,
    /// Plain-English explanation free of solver/DSP jargon.
    pub message: String,
    /// Measured divergence value in the domain's physical unit.
    pub metric_value: f32,
    /// Reference threshold value in the domain's physical unit.
    pub reference_value: f32,
    /// Optional actionable suggestion for the creator.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub action_hint: Option<String>,
}

impl FidelityAdvisoryCallout {
    /// Validates non-empty strings and finite metric/reference numbers.
    pub fn validate(&self) -> Result<(), DnamError> {
        if self.domain.trim().is_empty() {
            return Err(DnamError::SchemaValidationError(
                "fidelity_advisory.callouts[].domain must not be empty".into(),
            ));
        }
        if self.title.trim().is_empty() {
            return Err(DnamError::SchemaValidationError(
                "fidelity_advisory.callouts[].title must not be empty".into(),
            ));
        }
        if self.message.trim().is_empty() {
            return Err(DnamError::SchemaValidationError(
                "fidelity_advisory.callouts[].message must not be empty".into(),
            ));
        }
        check_finite("fidelity_advisory.callout.metric_value", self.metric_value)?;
        check_finite(
            "fidelity_advisory.callout.reference_value",
            self.reference_value,
        )?;
        Ok(())
    }
}

/// Non-blocking creator fidelity advisory report (`dnam_binary_format.md` §5.2b,
/// `r[qual.advisory.non-blocking]`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FidelityAdvisoryReport {
    /// Schema version (`1`).
    pub schema_version: u32,
    /// Informational badge (`false` never blocks signing, export, or publishing).
    pub meets_reference_profile: bool,
    /// Optional flag indicating the target hardware exhibited non-deterministic cycle-to-cycle variation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub has_hardware_repeatability_notice: Option<bool>,
    /// Plain-English callouts emitted strictly for diverged domains (or repeatability notices).
    #[serde(default)]
    pub callouts: Vec<FidelityAdvisoryCallout>,
    /// Optional 8-domain telemetry snapshot for the expandable breakdown view.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub domains: Option<TierFidelityProfile>,
}

impl Default for FidelityAdvisoryReport {
    fn default() -> Self {
        Self {
            schema_version: FIDELITY_SCHEMA_VERSION,
            meets_reference_profile: true,
            has_hardware_repeatability_notice: None,
            callouts: Vec::new(),
            domains: None,
        }
    }
}

impl FidelityAdvisoryReport {
    /// Validates schema version, callout invariants, and optional domain telemetry while
    /// explicitly allowing `meets_reference_profile == false` and non-empty `callouts`.
    pub fn validate(&self) -> Result<(), DnamError> {
        if self.schema_version != FIDELITY_SCHEMA_VERSION {
            return Err(DnamError::SchemaValidationError(format!(
                "fidelity_advisory.schema_version ({}) must equal {FIDELITY_SCHEMA_VERSION}",
                self.schema_version
            )));
        }
        for callout in &self.callouts {
            callout.validate()?;
        }
        if let Some(ref domains) = self.domains {
            domains.validate()?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::provenance::compute_immutable_header_sha256;
    use crate::schema::DnamJsonHeader;
    use alloc::vec;

    fn sample_non_reference_profile() -> TierFidelityProfile {
        TierFidelityProfile {
            schema_version: 1,
            tone: TierToneFidelity {
                ltas_max_db: 1.35,
                zone_worst_db: 2.1,
                zone_rms_db: [1.8, 2.1, 0.4, 0.5],
                worst_erb_hz: 2800.0,
            },
            waveshape: TierWaveshapeFidelity {
                harm_fine_db: 1.9,
                skew_amp_err: 0.73,
                skew_slope_err: 0.21,
            },
            dynamics: TierDynamicsFidelity {
                env_rms_db: 0.9,
                crest_err_db: 0.45,
            },
            modulation_am: TierModulationAmFidelity {
                am_slow_db: 0.3,
                am_rough_db: 1.8,
            },
            pitch_motion: TierPitchMotionFidelity {
                fm_vib_cents: 22.0,
                fm_detune_cents: 1.5,
                spin_2d_db: 0.12,
            },
            stereo: TierStereoFidelity {
                ic_err: 0.04,
                tail_ic_err: 0.17,
                ipd_err: 0.03,
                ild_stat_db: 0.2,
                ild_mod_db: 5.6,
            },
            phase_lock_db: -120.0,
            artifacts: TierArtifactsFidelity {
                subsonic_db: 0.0,
                alias_zwicker_db: 13.4,
                alias_peak_hz: 7300.0,
                ultrasonic_db: 0.0,
            },
            repeatability: TierRepeatabilityFidelity {
                phase_coherence: 0.12,
                env_repeat_db: 1.4,
            },
            meets_reference_profile: false,
        }
    }

    #[test]
    fn test_fidelity_profile_roundtrip_jcs_invariance_and_non_blocking_advisory() {
        // verify[qual.advisory.non-blocking]
        let profile = sample_non_reference_profile();
        assert!(profile.validate().is_ok());

        let json = serde_json::to_string(&profile).unwrap();
        let decoded: TierFidelityProfile = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded, profile);
        assert!(!decoded.meets_reference_profile);

        let report = FidelityAdvisoryReport {
            schema_version: 1,
            meets_reference_profile: false,
            has_hardware_repeatability_notice: Some(true),
            callouts: vec![FidelityAdvisoryCallout {
                domain: "tone".into(),
                severity: FidelityAdvisorySeverity::Advisory,
                title: "Quiet breakup differs slightly".into(),
                message: "Quiet playing differs by 2.1 dB near 2.8 kHz; nominal playing matches within 0.4 dB.".into(),
                metric_value: 2.1,
                reference_value: 0.9,
                action_hint: Some("Audition Target vs. Model A/B before exporting.".into()),
            }],
            domains: Some(profile),
        };
        assert!(report.validate().is_ok());
        let report_json = serde_json::to_string(&report).unwrap();
        let report_roundtrip: FidelityAdvisoryReport = serde_json::from_str(&report_json).unwrap();
        assert_eq!(report_roundtrip, report);

        // Omitted fidelity_profile preserves exact legacy JCS immutable_header_sha256.
        let mut hdr_none = DnamJsonHeader::default_reference();
        let mut hdr_with_null_json = hdr_none.to_json_string().unwrap();
        assert!(!hdr_with_null_json.contains("fidelity_profile"));
        let sha_omitted = compute_immutable_header_sha256(&hdr_none).unwrap();
        hdr_with_null_json = hdr_with_null_json.replace(
            "\"prefix_crc32c\":0",
            "\"prefix_crc32c\":0,\"fidelity_profile\":null",
        );
        let normalized_null =
            DnamJsonHeader::validate_and_normalize_json_str(&hdr_with_null_json).unwrap();
        assert!(!normalized_null.contains("fidelity_profile"));
        let hdr_from_null = DnamJsonHeader::from_json_str(&normalized_null).unwrap();
        assert_eq!(
            compute_immutable_header_sha256(&hdr_from_null).unwrap(),
            sha_omitted
        );

        // Populated fidelity_profile with meets_reference_profile == false validates and shifts JCS digest.
        hdr_none.slimmable_tiers.lite.fidelity_profile = Some(profile);
        assert!(hdr_none.validate().is_ok());
        let sha_with_profile = compute_immutable_header_sha256(&hdr_none).unwrap();
        assert_ne!(sha_with_profile, sha_omitted);
        let hdr_norm =
            DnamJsonHeader::validate_and_normalize_json_str(&hdr_none.to_json_string().unwrap())
                .unwrap();
        assert!(hdr_norm.contains("\"meets_reference_profile\":false"));
    }

    #[test]
    fn test_fidelity_profile_and_advisory_validation_rejects_bad_inputs() {
        let bad_ver = TierFidelityProfile {
            schema_version: 2,
            ..Default::default()
        };
        assert!(bad_ver.validate().is_err());

        let bad_nan = TierFidelityProfile {
            phase_lock_db: f32::NAN,
            ..Default::default()
        };
        assert!(bad_nan.validate().is_err());

        let mut bad_neg = TierFidelityProfile::default();
        bad_neg.tone.ltas_max_db = -0.1;
        assert!(bad_neg.validate().is_err());

        let mut bad_coh = TierFidelityProfile::default();
        bad_coh.repeatability.phase_coherence = 1.2;
        assert!(bad_coh.validate().is_err());

        let bad_report = FidelityAdvisoryReport {
            schema_version: 9,
            ..Default::default()
        };
        assert!(bad_report.validate().is_err());

        let mut bad_callout_report = FidelityAdvisoryReport::default();
        bad_callout_report.callouts.push(FidelityAdvisoryCallout {
            domain: " ".into(),
            severity: FidelityAdvisorySeverity::Info,
            title: "Title".into(),
            message: "Message".into(),
            metric_value: 0.0,
            reference_value: 0.0,
            action_hint: None,
        });
        assert!(bad_callout_report.validate().is_err());

        // Unknown fields fail closed via #[serde(deny_unknown_fields)].
        let raw_bad = r#"{"schema_version":1,"meets_reference_profile":true,"unknown_extra":1}"#;
        assert!(serde_json::from_str::<FidelityAdvisoryReport>(raw_bad).is_err());
    }
}
