#![forbid(unsafe_code)]
//! Unified `8-Domain UATT` Perceptual Certification, Non-Blocking Creator Advisory,
//! `R = 3` Repeatability Profiling & Generic 3-Band Interval Audits (`metrics`).
//!
//! Canonical Reference: `docs/specs/architecture/psychoacoustic_quality_and_tiers.md` (`r[qual.*]`).

pub mod advisory;
pub mod certification;
pub mod intervals;
pub mod repeatability;

pub use advisory::{build_fidelity_advisory_report, to_engine_tier_fidelity_profile};
pub use certification::{
    BitDepthUattCertSpec, SIX_DB_POWER_FACTOR, UniversalAllTiersUattSpec, UniversalUattEvalSpec,
    apply_repeatability_profile_to_domains, certify_fast_cached_stereo,
    certify_uatt_all_tiers_universal, certify_uatt_universal, certify_uatt_with_bit_depth,
    classify_and_verify_quiet_or_muted_stem, classify_and_verify_quiet_or_muted_with_evidence,
    verify_cross_tier_loudness_parity,
};
pub use dnam_train::losses::{
    Welch33TargetCache, canonical_ltas_33_centers_hz, canonical_ltas_33_intervals_hz,
};
pub use dnam_train::perceptual::{
    MinPhaseErbletBank, UattCertTargetCache, UattDomainMetrics, UattEvaluator, UattFastCertMetrics,
    UattThresholds, UattTierSummary as UattSummary, check_uatt_adjacent_monotone,
    is_uatt_pair_monotone, project_36erb_to_dnpr_q20_i8,
};
pub use intervals::{
    BESR_WORST_BAND_OFFSET_DB, BesrReport, IntervalAuditDecision, JointIntervalAuditReport,
    NoiseQualifiedBesrEvaluation, check_noise_qualified_besr_acceptance,
    evaluate_besr_from_band_energies, evaluate_joint_energy_interval_audit,
    evaluate_noise_qualified_besr, evaluate_uncertain_noise_interval_bounds,
};
pub use repeatability::{
    R3RepeatabilityBundle, TargetRepeatabilityProfile, apply_chi_guard_excess,
    build_r3_repeatability_probe_stream, build_r3_uatt_evaluator,
};

use dnam_engine::Tier;

/// Maximum allowed loudness step between adjacent tiers at `StarCenter`: `0.05 LU`
/// (`ref[qual.tiers.benchmark-matrix]`).
pub const MAX_TIER_LOUDNESS_STEP_LU: f64 = 0.05;

/// Stem activity classification (`ref[qual.eval.quiet-vs-muted]`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StemActivityClass {
    /// Genuinely muted output (`<= +6.0 dB` above validated floor with independent mute evidence).
    MutedGateClosed,
    /// Active signal below `+6.0 dB` over floor (e.g., quiet tail without mute evidence).
    QuietTail,
    /// Active output (`> +6.0 dB` above validated floor, or positive signal on exact zero floor).
    ActiveSignal,
    /// Missing/invalid noise evidence or empty/non-finite selection (`r[qual.eval.quiet-vs-muted]`).
    Unavailable,
}

/// Informational hardware/effect archetype label (never used to relax §4 tier thresholds;
/// DNAM enforces zero subjective carve-outs per `ref[qual.tiers.benchmark-matrix]`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArchetypeFamily {
    /// Clean / edge-of-breakup pedals & preamps.
    CleanPedalPreamp,
    /// Crunch / high-gain tube amps & bi-amp bass rigs.
    CrunchHighGainAmp,
    /// Full rigs with modulation, BBD/tape delay, FDN shimmer, or stereo routing.
    FullRigModDelayReverb,
    /// Gated fuzz, analog octave dividers, and ring modulators.
    FuzzOctaveChaos,
}

impl ArchetypeFamily {
    /// Device-agnostic `(phase_lock_db, phase_lock_holdout_db)` ceilings for `tier`
    /// (`ref[qual.tiers.benchmark-matrix]`).
    #[must_use]
    pub const fn uatt_phase_thresholds_db(self, tier: Tier) -> (f64, f64) {
        let th = UattThresholds::for_tier(tier);
        (th.phase_lock_db, th.phase_lock_holdout_db)
    }

    /// Device-agnostic `LTAS_max` threshold in dB for `tier` (`ref[qual.tiers.benchmark-matrix]`).
    #[must_use]
    pub const fn ltas_threshold_db(tier: Tier) -> f64 {
        UattThresholds::for_tier(tier).ltas_max_db
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_uatt_reexports_thresholds_and_archetype_bounds() {
        let ths = [
            UattThresholds::for_tier(Tier::Lite),
            UattThresholds::for_tier(Tier::Full),
            UattThresholds::for_tier(Tier::Pro),
            UattThresholds::for_tier(Tier::Ultra),
        ];
        for pair in ths.windows(2) {
            assert!(pair[1].phase_lock_db < pair[0].phase_lock_db);
            assert!(pair[1].phase_lock_holdout_db < pair[0].phase_lock_holdout_db);
            assert!(pair[1].ltas_max_db < pair[0].ltas_max_db);
        }
        let (p_db, h_db) = ArchetypeFamily::CrunchHighGainAmp.uatt_phase_thresholds_db(Tier::Ultra);
        assert_eq!(p_db, -34.0);
        assert_eq!(h_db, -32.0);
        assert_eq!(ArchetypeFamily::ltas_threshold_db(Tier::Ultra), 0.10);
    }
}
