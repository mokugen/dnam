//! `8-Domain UATT` tier thresholds, `TierFidelityProfile` (`schema_version = 1` per
//! `dnam_binary_format.md` §5.2b), `UattSummary`, adjacent-tier monotonicity checks, and
//! `DNPR` 32-band `Q20 i8` ERBlet projection (`ref[qual.uatt.eight-domains]`,
//! `ref[qual.tiers.benchmark-matrix]`, `ref[container.proj.jcs-manifest]`).

use dnam_vm::Tier;

use crate::perceptual::erblet::{N_ERB_BANDS, dnpr_erb_bin_index};
use crate::perceptual::uatt::domains::UattDomainMetrics;

/// Minimum target repeatability phase coherence (`gamma_phase^2`) treated as phase-coherent.
pub const PHASE_COHERENCE_COHERENT_MIN: f64 = 0.15;

/// Fail-closed phase-coherence gate: non-finite values (`NaN`, `±inf`) and values `<= 0.15`
/// return `false` (`incoherent`).
#[inline]
#[must_use]
pub const fn is_phase_coherent(phase_coherence: f64) -> bool {
    phase_coherence.is_finite() && phase_coherence > PHASE_COHERENCE_COHERENT_MIN
}

/// Single-precision (`f32`) fail-closed phase-coherence gate matching `0.15_f32` manifest fields
/// without upward `f32 -> f64` rounding flipping the `<= 0.15` boundary.
#[inline]
#[must_use]
pub const fn is_phase_coherent_f32(phase_coherence: f32) -> bool {
    phase_coherence.is_finite() && phase_coherence > (PHASE_COHERENCE_COHERENT_MIN as f32)
}

const _: () = assert!(PHASE_COHERENCE_COHERENT_MIN > 0.0 && PHASE_COHERENCE_COHERENT_MIN < 1.0);

/// Normative internal CI ceilings for one SONA v4.0 tier across all 8 UATT domains
/// (`psychoacoustic_quality_and_tiers.md` §4).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UattThresholds {
    /// Target tier.
    pub tier: Tier,
    /// Domain 1a: Global 36-ERB max `LTAS` deviation ceiling in dB (`0.75 / 0.35 / 0.15 / 0.10`).
    pub ltas_max_db: f64,
    /// Domain 1b: Worst input-level `L_in` Zone RMS ceiling in dB (`1.50 / 0.90 / 0.50 / 0.30`).
    pub zone_worst_db: f64,
    /// Domain 2a: Narrowband harmonic fine-structure ceiling in dB (`3.0 / 2.0 / 1.2 / 0.8`).
    pub harm_fine_db: f64,
    /// Domain 2b: `5-View` signed amplitude skewness excess ceiling (`0.35 / 0.22 / 0.12 / 0.08`).
    pub skew_amp_err: f64,
    /// Domain 2b: `5-View` signed slope skewness excess ceiling (`0.80 / 0.50 / 0.25 / 0.15`).
    pub skew_slope_err: f64,
    /// Domain 3a: ERBlet envelope RMS ceiling in dB (`2.00 / 1.20 / 0.75 / 0.45`).
    pub dyn_env_db: f64,
    /// Domain 3b: Zone-3 `99.9%` peak crest factor error ceiling in dB (`1.50 / 0.90 / 0.50 / 0.30`).
    pub crest_err_db: f64,
    /// Domain 4: `AM_Slow` and `AM_Rough` modulation ceiling in dB (`1.20 / 0.75 / 0.45 / 0.30`).
    pub am_mod_db: f64,
    /// Domain 5a: `FM_Vib` and `FM_Detune` pitch ceiling in cents (`15.0 / 10.0 / 6.0 / 4.0`).
    pub fm_cents: f64,
    /// Domain 5b: `Spin ±` antisymmetric temporal cross-flux ceiling (`0.80 / 0.50 / 0.30 / 0.15`).
    pub spin_2d_db: f64,
    /// Domain 6a: `IC` and `Tail_IC` error ceiling (`0.10 / 0.06 / 0.03 / 0.02`).
    pub ic_err: f64,
    /// Domain 6b: Signed complex cross-coherence `IPD/ITD` ceiling (`0.25 / 0.15 / 0.08 / 0.05`).
    pub ipd_err: f64,
    /// Domain 6c: Static & modulated `ILD` ceiling in dB (`1.5 / 0.9 / 0.5 / 0.3`).
    pub ild_db: f64,
    /// Domain 7: Coherence-gated `PhaseLock_dB` ceiling (`-18 / -23 / -30 / -34`).
    pub phase_lock_db: f64,
    /// Domain 7 unseen-holdout ceiling (`-16 / -21 / -27 / -32`).
    pub phase_lock_holdout_db: f64,
    /// Domain 8: Out-of-band / Zwicker aliasing excess ceiling in dB (`9.0 / 6.0 / 3.0 / 1.5`).
    pub artifacts_db: f64,
}

impl UattThresholds {
    /// Returns the normative 8-Domain UATT ceilings for `tier`.
    #[must_use]
    pub const fn for_tier(tier: Tier) -> Self {
        match tier {
            Tier::Lite => Self {
                tier,
                ltas_max_db: 0.75,
                zone_worst_db: 1.50,
                harm_fine_db: 3.0,
                skew_amp_err: 0.35,
                skew_slope_err: 0.80,
                dyn_env_db: 2.00,
                crest_err_db: 1.50,
                am_mod_db: 1.20,
                fm_cents: 15.0,
                spin_2d_db: 0.80,
                ic_err: 0.10,
                ipd_err: 0.25,
                ild_db: 1.5,
                phase_lock_db: -18.0,
                phase_lock_holdout_db: -16.0,
                artifacts_db: 9.0,
            },
            Tier::Full => Self {
                tier,
                ltas_max_db: 0.35,
                zone_worst_db: 0.90,
                harm_fine_db: 2.0,
                skew_amp_err: 0.22,
                skew_slope_err: 0.50,
                dyn_env_db: 1.20,
                crest_err_db: 0.90,
                am_mod_db: 0.75,
                fm_cents: 10.0,
                spin_2d_db: 0.50,
                ic_err: 0.06,
                ipd_err: 0.15,
                ild_db: 0.9,
                phase_lock_db: -23.0,
                phase_lock_holdout_db: -21.0,
                artifacts_db: 6.0,
            },
            Tier::Pro => Self {
                tier,
                ltas_max_db: 0.15,
                zone_worst_db: 0.50,
                harm_fine_db: 1.2,
                skew_amp_err: 0.12,
                skew_slope_err: 0.25,
                dyn_env_db: 0.75,
                crest_err_db: 0.50,
                am_mod_db: 0.45,
                fm_cents: 6.0,
                spin_2d_db: 0.30,
                ic_err: 0.03,
                ipd_err: 0.08,
                ild_db: 0.5,
                phase_lock_db: -30.0,
                phase_lock_holdout_db: -27.0,
                artifacts_db: 3.0,
            },
            Tier::Ultra => Self {
                tier,
                ltas_max_db: 0.10,
                zone_worst_db: 0.30,
                harm_fine_db: 0.8,
                skew_amp_err: 0.08,
                skew_slope_err: 0.15,
                dyn_env_db: 0.45,
                crest_err_db: 0.30,
                am_mod_db: 0.30,
                fm_cents: 4.0,
                spin_2d_db: 0.15,
                ic_err: 0.02,
                ipd_err: 0.05,
                ild_db: 0.3,
                phase_lock_db: -34.0,
                phase_lock_holdout_db: -32.0,
                artifacts_db: 1.5,
            },
        }
    }
}

/// Domain 1 spectral balance × input-level telemetry (`dnam_binary_format.md` §5.2b).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TierToneFidelity {
    /// Global 36-ERB max deviation in dB.
    pub ltas_max_db: f32,
    /// Worst zone RMS deviation in dB.
    pub zone_worst_db: f32,
    /// Per-zone (`Zone 0..3`) ERB RMS deviations in dB.
    pub zone_rms_db: [f32; 4],
    /// Center frequency in Hz of the ERB band with largest `LTAS` error.
    pub worst_erb_hz: f32,
}

/// Domain 2 narrowband harmonics and `5-View` signed skewness telemetry.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TierWaveshapeFidelity {
    /// Two-sided narrowband harmonic fine-structure RMS error in dB.
    pub harm_fine_db: f32,
    /// Worst `5-View` repeatability-guarded signed amplitude skewness excess.
    pub skew_amp_err: f32,
    /// Worst `5-View` repeatability-guarded signed slope skewness excess.
    pub skew_slope_err: f32,
}

/// Domain 3 dynamics and Zone-3 transient crest telemetry.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TierDynamicsFidelity {
    /// Native ERBlet log-envelope RMS excess in dB.
    pub env_rms_db: f32,
    /// Zone-3 `99.9%`-ile peak crest factor error in dB.
    pub crest_err_db: f32,
}

/// Domain 4 amplitude modulation and fuzz texture telemetry.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TierModulationAmFidelity {
    /// `0.75..16 Hz` slow transfer modulation error in dB.
    pub am_slow_db: f32,
    /// `16..150 Hz` roughness / fuzz sputter modulation error in dB.
    pub am_rough_db: f32,
}

/// Domain 5 pitch, tuning, and spectral sweep motion telemetry.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TierPitchMotionFidelity {
    /// `1..16 Hz` vibrato modulation depth error in cents.
    pub fm_vib_cents: f32,
    /// Static energy-weighted pitch detune error in cents.
    pub fm_detune_cents: f32,
    /// Antisymmetric cross-band temporal sweep flux error (`Spin ±`).
    pub spin_2d_db: f32,
}

/// Domain 6 stereo spatial field telemetry.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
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

/// Domain 8 out-of-band and Zwicker aliasing telemetry.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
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

/// Label-free `R = 3` repeatability baseline summary (`dnam_binary_format.md` §5.2b).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TierRepeatabilityFidelity {
    /// Mean coherence `gamma_phase^2` in `[0.0, 1.0]`.
    pub phase_coherence: f32,
    /// Repeatability envelope self-distance RMS in dB.
    pub env_repeat_db: f32,
}

/// Exact field-for-field Rust representation of `.dnam` JCS `TierFidelityProfile`
/// (`schema_version = 1`, `dnam_binary_format.md` lines 731–743).
#[derive(Clone, Copy, Debug, PartialEq)]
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
            schema_version: 1,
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

/// Complete `f64` UATT evaluation summary for one rendered tier.
#[derive(Clone, Debug, PartialEq)]
pub struct UattSummary {
    /// Evaluated tier.
    pub tier: Tier,
    /// Full `f64` 8-domain measurements.
    pub domains: UattDomainMetrics,
    /// Mean phase coherence `gamma_phase^2` in `[0.0, 1.0]`.
    pub phase_coherence: f64,
    /// Repeatability envelope self-distance RMS in dB.
    pub env_repeat_db: f64,
    /// Whether all applicable 8-domain ceilings in [`UattThresholds::for_tier`] are satisfied.
    pub meets_reference_profile: bool,
    /// Canonical `.dnam` JCS `TierFidelityProfile` (`schema_version = 1`).
    pub profile: TierFidelityProfile,
}

impl UattSummary {
    /// Builds a [`UattSummary`] and checks tier thresholds (`is_stereo` enables Domain 6 stereo gates;
    /// `is_holdout` relaxes Domain 1a `LTAS` by `1.5x` and Domain 7 to `phase_lock_holdout_db`).
    #[must_use]
    pub fn from_domains(
        tier: Tier,
        domains: UattDomainMetrics,
        phase_coherence: f64,
        env_repeat_db: f64,
        is_stereo: bool,
        is_holdout: bool,
    ) -> Self {
        let th = UattThresholds::for_tier(tier);
        let ltas_ceil = if is_holdout {
            1.5 * th.ltas_max_db
        } else {
            th.ltas_max_db
        };
        let phase_ceil = if is_holdout {
            th.phase_lock_holdout_db
        } else {
            th.phase_lock_db
        };
        let stereo_ok = !is_stereo
            || (domains.stereo_ic_err <= th.ic_err
                && domains.stereo_tail_ic_err <= th.ic_err
                && domains.stereo_ipd_err <= th.ipd_err
                && domains.stereo_ild_stat_db <= th.ild_db
                && domains.stereo_ild_mod_db <= th.ild_db);
        let phase_ok = !is_phase_coherent(phase_coherence) || domains.phase_lock_db <= phase_ceil;
        let meets = domains.tone_ltas_db <= ltas_ceil
            && domains.tone_zmax_db <= th.zone_worst_db
            && domains.harm_fine_db <= th.harm_fine_db
            && domains.skew_amp_err <= th.skew_amp_err
            && domains.skew_slope_err <= th.skew_slope_err
            && domains.dyn_env_db <= th.dyn_env_db
            && domains.crest_err_db <= th.crest_err_db
            && domains.am_slow_db <= th.am_mod_db
            && domains.am_rough_db <= th.am_mod_db
            && domains.fm_vib_cents <= th.fm_cents
            && domains.fm_detune_cents <= th.fm_cents
            && domains.spin_2d_db <= th.spin_2d_db
            && stereo_ok
            && phase_ok
            && domains.subsonic_db <= th.artifacts_db
            && domains.alias_zwicker_db <= th.artifacts_db
            && domains.ultrasonic_db <= th.artifacts_db;

        let profile = TierFidelityProfile {
            schema_version: 1,
            tone: TierToneFidelity {
                ltas_max_db: domains.tone_ltas_db as f32,
                zone_worst_db: domains.tone_zmax_db as f32,
                zone_rms_db: domains.tone_zones.map(|v| v as f32),
                worst_erb_hz: domains.worst_erb_hz as f32,
            },
            waveshape: TierWaveshapeFidelity {
                harm_fine_db: domains.harm_fine_db as f32,
                skew_amp_err: domains.skew_amp_err as f32,
                skew_slope_err: domains.skew_slope_err as f32,
            },
            dynamics: TierDynamicsFidelity {
                env_rms_db: domains.dyn_env_db as f32,
                crest_err_db: domains.crest_err_db as f32,
            },
            modulation_am: TierModulationAmFidelity {
                am_slow_db: domains.am_slow_db as f32,
                am_rough_db: domains.am_rough_db as f32,
            },
            pitch_motion: TierPitchMotionFidelity {
                fm_vib_cents: domains.fm_vib_cents as f32,
                fm_detune_cents: domains.fm_detune_cents as f32,
                spin_2d_db: domains.spin_2d_db as f32,
            },
            stereo: TierStereoFidelity {
                ic_err: domains.stereo_ic_err as f32,
                tail_ic_err: domains.stereo_tail_ic_err as f32,
                ipd_err: domains.stereo_ipd_err as f32,
                ild_stat_db: domains.stereo_ild_stat_db as f32,
                ild_mod_db: domains.stereo_ild_mod_db as f32,
            },
            phase_lock_db: domains.phase_lock_db as f32,
            artifacts: TierArtifactsFidelity {
                subsonic_db: domains.subsonic_db as f32,
                alias_zwicker_db: domains.alias_zwicker_db as f32,
                alias_peak_hz: domains.alias_peak_hz as f32,
                ultrasonic_db: domains.ultrasonic_db as f32,
            },
            repeatability: TierRepeatabilityFidelity {
                phase_coherence: if phase_coherence.is_finite() {
                    phase_coherence.clamp(0.0, 1.0) as f32
                } else {
                    0.0
                },
                env_repeat_db: env_repeat_db as f32,
            },
            meets_reference_profile: meets,
        };

        Self {
            tier,
            domains,
            phase_coherence,
            env_repeat_db,
            meets_reference_profile: meets,
            profile,
        }
    }
}

/// Sub-`1e-4 dB` float and `fp16` wire-rounding tolerance for adjacent-tier monotonicity checks.
pub const MONOTONE_PAIR_ROUNDING_TOL: f64 = 1.0e-4;
const _: () = assert!(MONOTONE_PAIR_ROUNDING_TOL > 0.0 && MONOTONE_PAIR_ROUNDING_TOL <= 1.0e-4);

/// Checks adjacent-tier monotone non-regression (`hi <= lo + 1e-4`) across UATT core fidelity
/// metrics (`PhaseLock_dB` when coherent, `LTAS_max`, `Tone_ZMax`, `Dyn_env`, `Harm_Fine`, and
/// `Skew`), rejecting any `NaN` unconditionally (`ref[qual.tiers.benchmark-matrix]`).
#[must_use]
pub fn is_uatt_pair_monotone(lo: &UattSummary, hi: &UattSummary) -> bool {
    let l = &lo.domains;
    let h = &hi.domains;
    let vals = [
        l.tone_ltas_db,
        h.tone_ltas_db,
        l.tone_zmax_db,
        h.tone_zmax_db,
        l.dyn_env_db,
        h.dyn_env_db,
        l.harm_fine_db,
        h.harm_fine_db,
        l.skew_amp_err,
        h.skew_amp_err,
        l.skew_slope_err,
        h.skew_slope_err,
        l.phase_lock_db,
        h.phase_lock_db,
    ];
    if vals.iter().any(|v| v.is_nan()) {
        return false;
    }
    let tol = MONOTONE_PAIR_ROUNDING_TOL;
    h.tone_ltas_db <= l.tone_ltas_db + tol
        && h.tone_zmax_db <= l.tone_zmax_db + tol
        && h.dyn_env_db <= l.dyn_env_db + tol
        && h.harm_fine_db <= l.harm_fine_db + tol
        && h.skew_amp_err <= l.skew_amp_err + tol
        && h.skew_slope_err <= l.skew_slope_err + tol
        && h.phase_lock_db <= l.phase_lock_db + tol
}

/// Checks zero-slack 4-tier monotonicity (`Lite -> Full -> Pro -> Ultra`) across [`UattSummary`].
#[must_use]
pub fn check_uatt_adjacent_monotone(summaries: &[UattSummary; 4]) -> bool {
    const EXPECTED: [Tier; 4] = [Tier::Lite, Tier::Full, Tier::Pro, Tier::Ultra];
    for (idx, s) in summaries.iter().enumerate() {
        if s.tier != EXPECTED[idx] {
            return false;
        }
    }
    (0..3).all(|i| is_uatt_pair_monotone(&summaries[i], &summaries[i + 1]))
}

/// Projects 36-band ERBlet model/target band powers onto 32 signed `0.05 dB` `Q20 i8`
/// `DNPR` display slots (`[-127, 127]`, `±6.35 dB`) via [`dnpr_erb_bin_index`]
/// (`project_container_format.md` lines 154–156).
#[must_use]
pub fn project_36erb_to_dnpr_q20_i8(
    model_band_power: &[f64; N_ERB_BANDS],
    target_band_power: &[f64; N_ERB_BANDS],
    floor_power: f64,
) -> [i8; 32] {
    let fl = floor_power.max(1.0e-18);
    let mut out = [0_i8; 32];
    for (slot, dst) in out.iter_mut().enumerate() {
        let b = dnpr_erb_bin_index(slot);
        let num = (model_band_power[b].max(0.0) + fl).max(1.0e-30);
        let den = (target_band_power[b].max(0.0) + fl).max(1.0e-30);
        let db = 10.0 * (num / den).log10();
        let q = (db * 20.0).round().clamp(-127.0, 127.0);
        *dst = if q.is_finite() { q as i8 } else { 0 };
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_uatt_thresholds_monotonicity_and_dnpr_projection() {
        let l = UattThresholds::for_tier(Tier::Lite);
        let f = UattThresholds::for_tier(Tier::Full);
        let p = UattThresholds::for_tier(Tier::Pro);
        let u = UattThresholds::for_tier(Tier::Ultra);
        assert!(
            l.ltas_max_db > f.ltas_max_db
                && f.ltas_max_db > p.ltas_max_db
                && p.ltas_max_db > u.ltas_max_db
        );
        assert!(
            l.phase_lock_db > f.phase_lock_db
                && f.phase_lock_db > p.phase_lock_db
                && p.phase_lock_db > u.phase_lock_db
        );
        assert!(
            l.skew_amp_err > f.skew_amp_err
                && f.skew_amp_err > p.skew_amp_err
                && p.skew_amp_err > u.skew_amp_err
        );

        let mut tgt_p = [1.0_f64; N_ERB_BANDS];
        let mut mdl_p = [1.0_f64; N_ERB_BANDS];
        mdl_p[0] = 10.0_f64.powf(0.15); // +1.5 dB -> +30 q20
        mdl_p[35] = 10.0_f64.powf(-0.20); // -2.0 dB -> -40 q20
        tgt_p[17] = 1.0;
        let q20 = project_36erb_to_dnpr_q20_i8(&mdl_p, &tgt_p, 1.0e-12);
        assert_eq!(q20[0], 30);
        assert_eq!(q20[31], -40);
        assert_eq!(q20[15], 0);

        let d_good = UattDomainMetrics {
            phase_lock_db: -36.0,
            ..UattDomainMetrics::default()
        };
        let s_u = UattSummary::from_domains(Tier::Ultra, d_good.clone(), 1.0, 0.0, true, false);
        assert!(s_u.meets_reference_profile);
        assert_eq!(s_u.profile.schema_version, 1);

        let tiers = [Tier::Lite, Tier::Full, Tier::Pro, Tier::Ultra];
        let sums: [UattSummary; 4] = core::array::from_fn(|i| {
            let d = UattDomainMetrics {
                tone_ltas_db: 0.5 - 0.1 * (i as f64),
                phase_lock_db: -20.0 - 5.0 * (i as f64),
                ..UattDomainMetrics::default()
            };
            UattSummary::from_domains(tiers[i], d, 1.0, 0.0, true, false)
        });
        assert!(check_uatt_adjacent_monotone(&sums));

        // Sub-1e-4 float/fp16 rounding micro-deltas pass without triggering cascade collapse.
        let mut micro_delta = sums.clone();
        micro_delta[1].domains.harm_fine_db = micro_delta[0].domains.harm_fine_db + 2.0e-5;
        micro_delta[1].domains.tone_ltas_db = micro_delta[0].domains.tone_ltas_db + 1.0e-5;
        assert!(is_uatt_pair_monotone(&micro_delta[0], &micro_delta[1]));

        // Real regressions (> 1e-4 dB) still fail cleanly.
        let mut real_reg = sums.clone();
        real_reg[1].domains.tone_ltas_db = real_reg[0].domains.tone_ltas_db + 0.05;
        assert!(!is_uatt_pair_monotone(&real_reg[0], &real_reg[1]));

        let mut bad_skew_amp = sums.clone();
        bad_skew_amp[1].domains.skew_amp_err = bad_skew_amp[0].domains.skew_amp_err + 0.05;
        assert!(!is_uatt_pair_monotone(&bad_skew_amp[0], &bad_skew_amp[1]));
        assert!(!check_uatt_adjacent_monotone(&bad_skew_amp));

        let mut bad_skew_slope = sums.clone();
        bad_skew_slope[1].domains.skew_slope_err = bad_skew_slope[0].domains.skew_slope_err + 0.10;
        assert!(!is_uatt_pair_monotone(
            &bad_skew_slope[0],
            &bad_skew_slope[1]
        ));

        let mut nan_skew = sums;
        nan_skew[1].domains.skew_amp_err = f64::NAN;
        assert!(!is_uatt_pair_monotone(&nan_skew[0], &nan_skew[1]));
        nan_skew[1].domains.skew_amp_err = 0.0;
        nan_skew[0].domains.skew_slope_err = f64::NAN;
        assert!(!is_uatt_pair_monotone(&nan_skew[0], &nan_skew[1]));

        assert!(!is_phase_coherent(f64::NAN));
        assert!(!is_phase_coherent(f64::INFINITY));
        assert!(!is_phase_coherent(f64::NEG_INFINITY));
        assert!(!is_phase_coherent(PHASE_COHERENCE_COHERENT_MIN));
        assert!(is_phase_coherent(PHASE_COHERENCE_COHERENT_MIN + 1.0e-6));
        assert!(!is_phase_coherent_f32(f32::NAN));
        assert!(!is_phase_coherent_f32(PHASE_COHERENCE_COHERENT_MIN as f32));
        assert!(is_phase_coherent_f32(
            (PHASE_COHERENCE_COHERENT_MIN as f32) + 1.0e-4
        ));
        let bad_phase_domains = UattDomainMetrics {
            phase_lock_db: -5.0,
            ..Default::default()
        };
        let nan_sum =
            UattSummary::from_domains(Tier::Lite, bad_phase_domains, f64::NAN, 0.0, true, false);
        assert_eq!(nan_sum.profile.repeatability.phase_coherence, 0.0);
        assert!(nan_sum.meets_reference_profile);
    }
}
