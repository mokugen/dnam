//! Audio I/O topologies, leveling configurations, and slimmable `SONA v5.0` tier profiles.
//!
//! Canonical Reference: `docs/specs/containers/dnam_binary_format.md` and
//! `docs/specs/architecture/psychoacoustic_quality_and_tiers.md`.

use alloc::string::{String, ToString};
use serde::{Deserialize, Serialize};

use super::error::DnamError;
use super::fidelity::TierFidelityProfile;

pub const fn default_true() -> bool {
    true
}

pub const fn default_blend_one() -> f32 {
    1.0
}

pub const fn default_input_ref_dbfs() -> f32 {
    -20.5
}

pub const fn default_inputs() -> u8 {
    2
}

pub fn default_output_mode() -> String {
    "stereo".into()
}

/// Host dry/wet blend capability mode (`IoConfig::capabilities.blend_mode`).
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum BlendMode {
    /// No separate host parallel dry/wet blend control should be exposed.
    #[default]
    None,
    /// Host/UI should expose a parallel Dry/Wet `Blend` knob driving `DnamEngine`'s `mix_dry_gain` / `mix_wet_gain`.
    HostParallel,
    /// Dry/Wet `Blend` or `Mix` is already modeled as a parametric control in `controls_schema`.
    ModeledControl,
}

/// Model-level physical capabilities (`IoConfig::capabilities`, covered by `immutable_header_sha256`).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct ModelCapabilities {
    /// Dry/Wet parallel blend configuration (`"none"`, `"host_parallel"`, or `"modeled_control"`).
    #[serde(default)]
    pub blend_mode: BlendMode,
    /// Default wet blend ratio $b \in [0.0, 1.0]$ when `blend_mode == "host_parallel"` (`1.0` = 100% wet).
    #[serde(default = "default_blend_one")]
    pub default_blend: f32,
    /// `true` if the modeled hardware inverts signal polarity (`-1`) relative to the dry input.
    #[serde(default)]
    pub wet_polarity_inverted: bool,
    /// `true` if spillover bypass (`DnamEngine::set_bypass(true, true)`) is supported.
    #[serde(default)]
    pub supports_trails: bool,
    /// `true` if one or more controls in `controls_schema` carry `DelayTimeMs`, `GrainSizeMs`, or `LfoRateHz` calibration for MIDI tempo sync.
    #[serde(default)]
    pub tempo_sync_capable: bool,
}

impl Default for ModelCapabilities {
    fn default() -> Self {
        Self {
            blend_mode: BlendMode::None,
            default_blend: 1.0,
            wet_polarity_inverted: false,
            supports_trails: false,
            tempo_sync_capable: false,
        }
    }
}

/// Loudness measurement metric used for auto-unity leveling (`LevelingConfig::leveling_metric`).
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum LevelingMetric {
    /// Gated unweighted broadband RMS in dBFS (`"rms_dbfs"`, default for pedal-to-pedal `Vrms` gain staging).
    #[default]
    RmsDbfs,
    /// Gated ITU-R BS.1770-4 K-weighted LUFS (`"k_weighted_lufs"`, optional for full-rig + cab models).
    KWeightedLufs,
}

/// Auto-unity gain leveling calibration anchored at the default control settings (`controls_schema[*].default`, $\mathbf{u} = \mathbf{0}$).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct LevelingConfig {
    /// Whether auto-unity leveling is enabled by default for this model.
    #[serde(default = "default_true")]
    pub auto_unity_enabled: bool,
    /// Loudness metric used to compute `unity_gain_offset_db` (`"rms_dbfs"` default or `"k_weighted_lufs"`).
    #[serde(default)]
    pub leveling_metric: LevelingMetric,
    /// Measured dry excitation reference level in dB (`dBFS` RMS or `LUFS`).
    #[serde(default = "default_input_ref_dbfs")]
    pub reference_input_level_db: f32,
    /// Measured model wet output level in dB at the default control settings ($\mathbf{u} = \mathbf{0}$).
    #[serde(default = "default_input_ref_dbfs")]
    pub measured_default_output_level_db: f32,
    /// Gain offset in dB required to match unity at default control settings (`reference_input_level_db - measured_default_output_level_db`).
    #[serde(default)]
    pub unity_gain_offset_db: f32,
    /// Creator-configured target gain offset in dB relative to unity (`0.0` = exact unity; e.g. `+3.0` for a boost).
    #[serde(default)]
    pub target_gain_db: f32,
    /// Total calibrated output trim in dB (`unity_gain_offset_db + target_gain_db` when `auto_unity_enabled`, else `target_gain_db`).
    #[serde(default)]
    pub calibrated_trim_db: f32,
}

impl Default for LevelingConfig {
    fn default() -> Self {
        Self {
            auto_unity_enabled: true,
            leveling_metric: LevelingMetric::RmsDbfs,
            reference_input_level_db: default_input_ref_dbfs(),
            measured_default_output_level_db: default_input_ref_dbfs(),
            unity_gain_offset_db: 0.0,
            target_gain_db: 0.0,
            calibrated_trim_db: 0.0,
        }
    }
}

/// Audio I/O topology, host PDC / tail configuration, model capabilities, and auto-unity leveling.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct IoConfig {
    /// Number of input channels (`1` or `2`).
    #[serde(default = "default_inputs")]
    pub inputs: u8,
    /// Output topology mode (`"stereo"` or `"mono"`).
    #[serde(default = "default_output_mode")]
    pub output_mode: String,
    /// Algorithmic lookahead latency in samples (always `0` for DNAM).
    #[serde(default)]
    pub latency_samples: u32,
    /// Estimated $T_{60}$ reverb/delay tail time in milliseconds for DAW sleep management.
    #[serde(default)]
    pub tail_time_ms: f32,
    /// Model-level capabilities (parallel blend, polarity inversion, trails, tempo sync).
    #[serde(default)]
    pub capabilities: ModelCapabilities,
    /// Auto-unity leveling calibration anchored at default control settings ($\mathbf{u} = \mathbf{0}$).
    #[serde(default)]
    pub leveling: LevelingConfig,
}

impl Default for IoConfig {
    fn default() -> Self {
        Self {
            inputs: 2,
            output_mode: default_output_mode(),
            latency_samples: 0,
            tail_time_ms: 0.0,
            capabilities: ModelCapabilities::default(),
            leveling: LevelingConfig::default(),
        }
    }
}

pub const fn default_oversample_factor() -> u8 {
    2
}

pub fn default_pro_tier_profile() -> TierProfile {
    TierProfile::reference_for_tier(crate::Tier::Pro)
}

/// Slimmable tier profiles (`lite`, `full`, `pro`, `ultra`).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct SlimmableTiersConfig {
    /// `Lite` (`15,552 B`) tier profile.
    pub lite: TierProfile,
    /// `Full` (`18,624 B`) tier profile.
    pub full: TierProfile,
    /// `Pro` (`24,320 B`) tier profile.
    #[serde(default = "default_pro_tier_profile")]
    pub pro: TierProfile,
    /// `Ultra` (`35,264 B`) tier profile.
    pub ultra: TierProfile,
}

impl SlimmableTiersConfig {
    /// Constructs the canonical compile-time derived `SONA v5.0` four-tier profile map.
    #[inline]
    #[must_use]
    pub const fn reference_v5() -> Self {
        Self {
            lite: TierProfile::reference_for_tier(crate::Tier::Lite),
            full: TierProfile::reference_for_tier(crate::Tier::Full),
            pro: TierProfile::reference_for_tier(crate::Tier::Pro),
            ultra: TierProfile::reference_for_tier(crate::Tier::Ultra),
        }
    }
}

/// Metadata, topological capacity, and prefix checksum for an individual slimmable `SONA v5.0` tier
/// (`ref[container.dnam.jcs-header-schema]`).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct TierProfile {
    /// Cumulative active `SONA v5.0` seven-atom strips (`1 | 2 | 4 | 8`).
    pub strips: u8,
    /// Active core stereo lanes (`8 | 16 | 32 | 64`, `8 * strips`).
    pub stereo_lanes: u8,
    /// Cumulative convex `VarPro` / `STAT` column count (`30 | 58 | 114 | 226`, `28 * strips + 2`).
    pub varpro_cols: u16,
    /// Core oversampling factor (`2` Live `HB31_LIVE`, `4` Master `HB63+23`).
    #[serde(default = "default_oversample_factor")]
    pub oversample_factor: u8,
    /// Total coupled `TPT-SVF` biquads per channel across `L_0..L_5` (`24 | 48 | 96 | 192`).
    pub coupled_biquads_per_ch: u8,
    /// Cumulative continuous-lag damped `1x` `T` reflection taps (`16 | 32 | 48 | 64`).
    pub t_reflection_taps: u8,
    /// Active unified `1x` `Op-T` transport delay lines (`4..=16`).
    pub transport_lines: u8,
    /// Integrated loudness in LUFS (`-20.5` target).
    #[serde(default = "default_input_ref_dbfs")]
    pub loudness_lufs: f32,
    /// Linear output loudness trim in dB (`0.0` default).
    #[serde(default)]
    pub output_trim_db: f32,
    /// End byte offset of this tier's cumulative prefix relative to `tier_start`.
    pub arena_end_byte_offset: u32,
    /// Castagnoli `CRC-32C` over `arena[0 .. arena_end_byte_offset]`.
    pub prefix_crc32c: u32,
    /// Optional non-blocking `8-Domain UATT` perceptual fidelity telemetry (`schema_version = 1`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fidelity_profile: Option<TierFidelityProfile>,
}

const _: () = {
    let lite = TierProfile::reference_for_tier(crate::Tier::Lite);
    let full = TierProfile::reference_for_tier(crate::Tier::Full);
    let pro = TierProfile::reference_for_tier(crate::Tier::Pro);
    let ultra = TierProfile::reference_for_tier(crate::Tier::Ultra);
    assert!(lite.strips == 1 && full.strips == 2 && pro.strips == 4 && ultra.strips == 8);
    assert!(
        lite.stereo_lanes == 8
            && full.stereo_lanes == 16
            && pro.stereo_lanes == 32
            && ultra.stereo_lanes == 64
    );
    assert!(
        lite.varpro_cols == 30
            && full.varpro_cols == 58
            && pro.varpro_cols == 114
            && ultra.varpro_cols == 226
    );
    assert!(
        lite.coupled_biquads_per_ch == 24
            && full.coupled_biquads_per_ch == 48
            && pro.coupled_biquads_per_ch == 96
            && ultra.coupled_biquads_per_ch == 192
    );
    assert!(
        lite.t_reflection_taps == 16
            && full.t_reflection_taps == 32
            && pro.t_reflection_taps == 48
            && ultra.t_reflection_taps == 64
    );
    assert!(
        lite.transport_lines == 4
            && full.transport_lines == 8
            && pro.transport_lines == 12
            && ultra.transport_lines == 16
    );
    assert!(
        lite.arena_end_byte_offset == 15_552
            && full.arena_end_byte_offset == 18_624
            && pro.arena_end_byte_offset == 24_320
            && ultra.arena_end_byte_offset == 35_264
    );
};

impl TierProfile {
    /// Constructs the canonical compile-time derived `SONA v5.0` [`TierProfile`] for `tier`
    /// (`ref[container.dnam.jcs-header-schema]`, `ref[repo.code.constant-eval-and-derivations]`).
    #[inline]
    #[must_use]
    pub const fn reference_for_tier(tier: crate::Tier) -> Self {
        let spec = tier.v5_spec();
        Self {
            strips: spec.strips as u8,
            stereo_lanes: spec.stereo_lanes() as u8,
            varpro_cols: tier.varpro_columns() as u16,
            oversample_factor: default_oversample_factor(),
            coupled_biquads_per_ch: tier.coupled_biquads_per_ch() as u8,
            t_reflection_taps: spec.t_reflection_taps as u8,
            transport_lines: (spec.t_mod_quads * dnam_kernels::SONA_V5_LANES_PER_CHANNEL) as u8,
            loudness_lufs: default_input_ref_dbfs(),
            output_trim_db: 0.0,
            arena_end_byte_offset: tier.expected_arena_bytes() as u32,
            prefix_crc32c: 0,
            fidelity_profile: None,
        }
    }

    /// Validates all topological, oversampling, and loudness invariants for a `SONA v5.0` tier.
    pub fn validate(&self) -> Result<(), DnamError> {
        if !matches!(self.strips, 1 | 2 | 4 | 8) {
            return Err(DnamError::SchemaValidationError(
                "TierProfile.strips must be 1, 2, 4, or 8".to_string(),
            ));
        }
        if self.stereo_lanes != self.strips * (dnam_kernels::SONA_V5_STEREO_LANES_PER_STRIP as u8) {
            return Err(DnamError::SchemaValidationError(
                "TierProfile.stereo_lanes must equal 8 * strips (8, 16, 32, or 64)".to_string(),
            ));
        }
        let expected_varpro = u16::from(self.strips)
            * (dnam_kernels::SONA_V5_FEATURES_PER_STRIP as u16)
            + (dnam_kernels::SONA_V5_DRY_COLUMNS as u16);
        if self.varpro_cols != expected_varpro {
            return Err(DnamError::SchemaValidationError(
                "TierProfile.varpro_cols must equal 28 * strips + 2 (30, 58, 114, or 226)"
                    .to_string(),
            ));
        }
        if !matches!(self.oversample_factor, 2 | 4) {
            return Err(DnamError::SchemaValidationError(
                "TierProfile.oversample_factor must be 2 or 4".to_string(),
            ));
        }
        let biquads_per_strip =
            (dnam_kernels::SONA_V5_STAGES_L * dnam_kernels::SONA_V5_LANES_PER_CHANNEL) as u8;
        if self.coupled_biquads_per_ch != self.strips * biquads_per_strip {
            return Err(DnamError::SchemaValidationError(
                "TierProfile.coupled_biquads_per_ch must equal 24 * strips (24, 48, 96, or 192)"
                    .to_string(),
            ));
        }
        if !matches!(self.t_reflection_taps, 16 | 32 | 48 | 64) {
            return Err(DnamError::SchemaValidationError(
                "TierProfile.t_reflection_taps must be 16, 32, 48, or 64".to_string(),
            ));
        }
        if !(4..=16).contains(&self.transport_lines) {
            return Err(DnamError::SchemaValidationError(
                "TierProfile.transport_lines must be in 4..=16".to_string(),
            ));
        }
        if !self.loudness_lufs.is_finite() || !self.output_trim_db.is_finite() {
            return Err(DnamError::SchemaValidationError(
                "TierProfile loudness_lufs and output_trim_db must be finite".to_string(),
            ));
        }
        if let Some(ref profile) = self.fidelity_profile {
            profile.validate()?;
        }
        Ok(())
    }

    /// Continuous-lag `1x` `T` reflection tap count accessor (`t_reflection_taps`).
    #[inline]
    pub const fn reflection_taps(&self) -> u8 {
        self.t_reflection_taps
    }

    /// Unified `1x` `Op-T` transport delay lines accessor (`transport_lines`).
    #[inline]
    pub const fn fdn_lines(&self) -> u8 {
        self.transport_lines
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    /// verify[container.dnam.jcs-header-schema]
    #[test]
    fn test_io_and_tiers_defaults_and_validation() {
        assert!(default_true());
        assert_eq!(default_blend_one(), 1.0);
        assert_eq!(default_input_ref_dbfs(), -20.5);
        assert_eq!(default_inputs(), 2);
        assert_eq!(default_output_mode(), "stereo");

        let mc = ModelCapabilities::default();
        assert_eq!(mc.blend_mode, BlendMode::None);
        assert_eq!(mc.default_blend, 1.0);

        let lc = LevelingConfig::default();
        assert!(lc.auto_unity_enabled);
        assert_eq!(lc.leveling_metric, LevelingMetric::RmsDbfs);

        let io = IoConfig::default();
        assert_eq!(io.inputs, 2);
        assert_eq!(io.latency_samples, 0);

        let tiers = SlimmableTiersConfig::reference_v5();
        for profile in [&tiers.lite, &tiers.full, &tiers.pro, &tiers.ultra] {
            assert!(profile.validate().is_ok());
        }

        let pro = default_pro_tier_profile();
        assert_eq!(pro.strips, 4);
        assert_eq!(pro.stereo_lanes, 32);
        assert_eq!(pro.varpro_cols, 114);
        assert_eq!(pro.oversample_factor, 2);
        assert_eq!(pro.coupled_biquads_per_ch, 96);
        assert_eq!(pro.t_reflection_taps, 48);
        assert_eq!(pro.reflection_taps(), 48);
        assert_eq!(pro.transport_lines, 12);
        assert_eq!(pro.fdn_lines(), 12);
        assert_eq!(
            pro.arena_end_byte_offset,
            crate::container::ARENA_OFFSET_PRO_END
        );

        let mut bad = pro.clone();
        bad.strips = 3;
        assert!(bad.validate().is_err());

        let mut bad = pro.clone();
        bad.stereo_lanes = 16;
        assert!(bad.validate().is_err());

        let mut bad = pro.clone();
        bad.varpro_cols = 100;
        assert!(bad.validate().is_err());

        let mut bad = pro.clone();
        bad.oversample_factor = 8;
        assert!(bad.validate().is_err());

        let mut bad = pro.clone();
        bad.coupled_biquads_per_ch = 48;
        assert!(bad.validate().is_err());

        let mut bad = pro.clone();
        bad.t_reflection_taps = 20;
        assert!(bad.validate().is_err());

        let mut bad = pro.clone();
        bad.transport_lines = 2;
        assert!(bad.validate().is_err());

        let mut bad = pro.clone();
        bad.loudness_lufs = f32::NAN;
        assert!(bad.validate().is_err());

        // Retired v4 TierProfile JSON keys must fail closed under deny_unknown_fields.
        for retired_key in [
            "early_fir_taps",
            "er_sparse_taps",
            "kautz_modes",
            "feature_bus_dim",
            "tiles",
            "channels",
            "tank_lines",
            "head_svd_rank",
        ] {
            let mut val = serde_json::to_value(&pro).unwrap();
            val[retired_key] = serde_json::json!(8);
            assert!(
                serde_json::from_value::<TierProfile>(val).is_err(),
                "retired key `{retired_key}` must fail closed"
            );
        }
    }

    proptest! {
        #[test]
        fn prop_tier_profile_json_roundtrip(
            tier_idx in 0u8..=3u8,
            use_master_os in any::<bool>(),
            transport_lines in 4u8..=16u8,
            trim_db in -24.0f32..=24.0f32,
            crc in any::<u32>(),
        ) {
            let mut profile = TierProfile::reference_for_tier(crate::Tier::from_u8(tier_idx));
            profile.oversample_factor = if use_master_os { 4 } else { 2 };
            profile.transport_lines = transport_lines;
            profile.output_trim_db = trim_db;
            profile.prefix_crc32c = crc;
            prop_assert!(profile.validate().is_ok());

            let raw = serde_json::to_string(&profile).unwrap();
            let decoded: TierProfile = serde_json::from_str(&raw).unwrap();
            prop_assert_eq!(decoded.strips, profile.strips);
            prop_assert_eq!(decoded.stereo_lanes, profile.stereo_lanes);
            prop_assert_eq!(decoded.varpro_cols, profile.varpro_cols);
            prop_assert_eq!(decoded.oversample_factor, profile.oversample_factor);
            prop_assert_eq!(decoded.coupled_biquads_per_ch, profile.coupled_biquads_per_ch);
            prop_assert_eq!(decoded.t_reflection_taps, profile.t_reflection_taps);
            prop_assert_eq!(decoded.transport_lines, profile.transport_lines);
            prop_assert_eq!(decoded.prefix_crc32c, profile.prefix_crc32c);
        }
    }
}
