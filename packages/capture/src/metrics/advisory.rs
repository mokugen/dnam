#![forbid(unsafe_code)]
//! Non-Blocking Plain-English Creator Fidelity Advisory Builder (`metrics::advisory`).
//!
//! Converts canonical `dnam_train::perceptual::UattSummary` metrics into
//! [`dnam_engine::schema::TierFidelityProfile`] and progressive plain-English
//! [`dnam_engine::schema::FidelityAdvisoryReport`] callouts (`r[qual.advisory.non-blocking]`).
//! Perceptual advisories NEVER block `.dnam` signing, sealing, export, or publishing.

use dnam_engine::Tier;
use dnam_engine::schema::{
    FIDELITY_SCHEMA_VERSION, FidelityAdvisoryCallout, FidelityAdvisoryReport,
    FidelityAdvisorySeverity, TierArtifactsFidelity, TierDynamicsFidelity, TierFidelityProfile,
    TierModulationAmFidelity, TierPitchMotionFidelity, TierRepeatabilityFidelity,
    TierStereoFidelity, TierToneFidelity, TierWaveshapeFidelity,
};
use dnam_train::perceptual::{UattThresholds, UattTierSummary, is_phase_coherent};

#[inline]
fn clean_nonneg_f32(v: f64) -> f32 {
    if !v.is_finite() || v <= 1.0e-7 {
        0.0
    } else {
        let f = v as f32;
        if f <= 1.0e-7 { 0.0 } else { f }
    }
}

#[inline]
fn clean_signed_f32(v: f64) -> f32 {
    if !v.is_finite() {
        0.0
    } else {
        let f = v as f32;
        if f.abs() <= 1.0e-7 { 0.0 } else { f }
    }
}

/// Converts a `dnam_train::perceptual` [`UattTierSummary`] into a canonical serializable
/// [`TierFidelityProfile`] (`schema_version = 1`, `dnam_binary_format.md` §5.2b).
#[must_use]
pub fn to_engine_tier_fidelity_profile(summary: &UattTierSummary) -> TierFidelityProfile {
    let p = &summary.profile;
    TierFidelityProfile {
        schema_version: p.schema_version,
        tone: TierToneFidelity {
            ltas_max_db: clean_nonneg_f32(f64::from(p.tone.ltas_max_db)),
            zone_worst_db: clean_nonneg_f32(f64::from(p.tone.zone_worst_db)),
            zone_rms_db: p.tone.zone_rms_db.map(|v| clean_nonneg_f32(f64::from(v))),
            worst_erb_hz: clean_nonneg_f32(f64::from(p.tone.worst_erb_hz)),
        },
        waveshape: TierWaveshapeFidelity {
            harm_fine_db: clean_nonneg_f32(f64::from(p.waveshape.harm_fine_db)),
            skew_amp_err: clean_nonneg_f32(f64::from(p.waveshape.skew_amp_err)),
            skew_slope_err: clean_nonneg_f32(f64::from(p.waveshape.skew_slope_err)),
        },
        dynamics: TierDynamicsFidelity {
            env_rms_db: clean_nonneg_f32(f64::from(p.dynamics.env_rms_db)),
            crest_err_db: clean_nonneg_f32(f64::from(p.dynamics.crest_err_db)),
        },
        modulation_am: TierModulationAmFidelity {
            am_slow_db: clean_nonneg_f32(f64::from(p.modulation_am.am_slow_db)),
            am_rough_db: clean_nonneg_f32(f64::from(p.modulation_am.am_rough_db)),
        },
        pitch_motion: TierPitchMotionFidelity {
            fm_vib_cents: clean_nonneg_f32(f64::from(p.pitch_motion.fm_vib_cents)),
            fm_detune_cents: clean_nonneg_f32(f64::from(p.pitch_motion.fm_detune_cents)),
            spin_2d_db: clean_nonneg_f32(f64::from(p.pitch_motion.spin_2d_db)),
        },
        stereo: TierStereoFidelity {
            ic_err: clean_nonneg_f32(f64::from(p.stereo.ic_err)),
            tail_ic_err: clean_nonneg_f32(f64::from(p.stereo.tail_ic_err)),
            ipd_err: clean_nonneg_f32(f64::from(p.stereo.ipd_err)),
            ild_stat_db: clean_nonneg_f32(f64::from(p.stereo.ild_stat_db)),
            ild_mod_db: clean_nonneg_f32(f64::from(p.stereo.ild_mod_db)),
        },
        phase_lock_db: clean_signed_f32(f64::from(p.phase_lock_db)),
        artifacts: TierArtifactsFidelity {
            subsonic_db: clean_nonneg_f32(f64::from(p.artifacts.subsonic_db)),
            alias_zwicker_db: clean_nonneg_f32(f64::from(p.artifacts.alias_zwicker_db)),
            alias_peak_hz: clean_nonneg_f32(f64::from(p.artifacts.alias_peak_hz)),
            ultrasonic_db: clean_nonneg_f32(f64::from(p.artifacts.ultrasonic_db)),
        },
        repeatability: TierRepeatabilityFidelity {
            phase_coherence: clean_nonneg_f32(f64::from(p.repeatability.phase_coherence)),
            env_repeat_db: clean_nonneg_f32(f64::from(p.repeatability.env_repeat_db)),
        },
        meets_reference_profile: p.meets_reference_profile,
    }
}

#[inline]
fn fmt_hz(hz: f64) -> String {
    if hz >= 1_000.0 {
        format!("{:.1} kHz", hz * 1.0e-3)
    } else {
        format!("{:.0} Hz", hz.max(0.0))
    }
}

fn push_domain_callouts(summary: &UattTierSummary, callouts: &mut Vec<FidelityAdvisoryCallout>) {
    let d = &summary.domains;
    let th = UattThresholds::for_tier(summary.tier);

    // Domain 1: Spectral Balance x Input Level
    if d.tone_zmax_db > th.zone_worst_db || d.tone_ltas_db > th.ltas_max_db {
        let severity = if d.tone_zmax_db > th.zone_worst_db * 1.5 || d.tone_ltas_db > 0.75 {
            FidelityAdvisorySeverity::Advisory
        } else {
            FidelityAdvisorySeverity::Notice
        };
        let worst_zone = d
            .tone_zones
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map_or(2, |(idx, _)| idx);
        let zone_desc = match worst_zone {
            0 => "Quiet decay & noise-gate tail",
            1 => "Quiet & edge-of-breakup playing (-30 to -18 dBFS)",
            2 => "Nominal playing (-18 to -6 dBFS)",
            _ => "Loud transient peaks (above -6 dBFS)",
        };
        let nominal_db = d.tone_zones[2];
        let peak_db = d.tone_zmax_db.max(d.tone_ltas_db);
        let ref_db = if d.tone_zmax_db > th.zone_worst_db {
            th.zone_worst_db
        } else {
            th.ltas_max_db
        };
        callouts.push(FidelityAdvisoryCallout {
            domain: "tone".to_string(),
            severity,
            title: "Tonal balance varies with playing dynamics".to_string(),
            message: format!(
                "{zone_desc} differs by {peak_db:.1} dB (most noticeable near {}); nominal playing matches within {nominal_db:.2} dB.",
                fmt_hz(d.worst_erb_hz)
            ),
            metric_value: peak_db as f32,
            reference_value: ref_db as f32,
            action_hint: Some(
                "Audition Target vs. Model A/B across soft and hard picking before exporting."
                    .to_string(),
            ),
        });
    }

    // Domain 2: Harmonics & Waveshape Integrity
    if d.harm_fine_db > th.harm_fine_db
        || d.skew_amp_err > th.skew_amp_err
        || d.skew_slope_err > th.skew_slope_err
    {
        let (metric, reference, msg) = if d.skew_amp_err > th.skew_amp_err
            || d.skew_slope_err > th.skew_slope_err
        {
            (
                d.skew_amp_err.max(d.skew_slope_err),
                th.skew_amp_err.max(th.skew_slope_err),
                format!(
                    "Asymmetric clipping polarity or peak shape differs from the hardware (shape asymmetry diff {:.2}), even when coarse tonal balance matches.",
                    d.skew_amp_err.max(d.skew_slope_err)
                ),
            )
        } else {
            (
                d.harm_fine_db,
                th.harm_fine_db,
                format!(
                    "Upper overtone character differs by {:.1} dB from the captured hardware.",
                    d.harm_fine_db
                ),
            )
        };
        callouts.push(FidelityAdvisoryCallout {
            domain: "waveshape".to_string(),
            severity: FidelityAdvisorySeverity::Notice,
            title: "Overtones or asymmetric clipping character differ slightly".to_string(),
            message: msg,
            metric_value: metric as f32,
            reference_value: reference as f32,
            action_hint: Some(
                "Listen closely to sustained chords and single-note breakup.".to_string(),
            ),
        });
    }

    // Domain 3: Dynamics & Transient Punch
    if d.dyn_env_db > th.dyn_env_db || d.crest_err_db > th.crest_err_db {
        let metric = d.dyn_env_db.max(d.crest_err_db);
        let reference = if d.crest_err_db > th.crest_err_db {
            th.crest_err_db
        } else {
            th.dyn_env_db
        };
        callouts.push(FidelityAdvisoryCallout {
            domain: "dynamics".to_string(),
            severity: FidelityAdvisorySeverity::Notice,
            title: "Transient attack or dynamic compression feel differs".to_string(),
            message: format!(
                "Envelope dynamics differ by {:.1} dB and peak transient punch differs by {:.1} dB.",
                d.dyn_env_db, d.crest_err_db
            ),
            metric_value: metric as f32,
            reference_value: reference as f32,
            action_hint: Some("Compare palm-muted transients and sustain recovery in A/B.".to_string()),
        });
    }

    // Domain 4: Amplitude Modulation & Fuzz Texture
    if d.am_slow_db > th.am_mod_db || d.am_rough_db > th.am_mod_db {
        let metric = d.am_slow_db.max(d.am_rough_db);
        let msg = if d.am_rough_db >= d.am_slow_db {
            format!(
                "Fuzz sputter / pick texture (16-150 Hz modulation) differs from the hardware by {:.1} dB.",
                d.am_rough_db
            )
        } else {
            format!(
                "Slow tremolo or sag swell depth (0.75-16 Hz modulation) differs by {:.1} dB.",
                d.am_slow_db
            )
        };
        callouts.push(FidelityAdvisoryCallout {
            domain: "modulation_am".to_string(),
            severity: FidelityAdvisorySeverity::Advisory,
            title: "Modulation depth or fuzz texture differs".to_string(),
            message: msg,
            metric_value: metric as f32,
            reference_value: th.am_mod_db as f32,
            action_hint: Some(
                "Check tremolo sweep depth and decaying fuzz texture by ear.".to_string(),
            ),
        });
    }

    // Domain 5: Pitch & Sweep Motion
    if d.fm_vib_cents > th.fm_cents
        || d.fm_detune_cents > th.fm_cents
        || d.spin_2d_db > th.spin_2d_db
    {
        let metric = d.fm_vib_cents.max(d.fm_detune_cents);
        let msg = if d.spin_2d_db > th.spin_2d_db {
            format!(
                "Spectral sweep direction or phaser motion differs from the hardware ({:.2} dB-eq sweep flux).",
                d.spin_2d_db
            )
        } else {
            format!(
                "Pitch modulation or shimmer detuning differs by ~{:.1} cents from the hardware.",
                metric
            )
        };
        callouts.push(FidelityAdvisoryCallout {
            domain: "pitch_motion".to_string(),
            severity: FidelityAdvisorySeverity::Advisory,
            title: "Pitch vibrato or filter sweep motion differs".to_string(),
            message: msg,
            metric_value: metric.max(d.spin_2d_db) as f32,
            reference_value: th.fm_cents as f32,
            action_hint: None,
        });
    }

    // Domain 6: Stereo Spatial Field
    if d.stereo_ic_err > th.ic_err
        || d.stereo_tail_ic_err > th.ic_err
        || d.stereo_ipd_err > th.ipd_err
        || d.stereo_ild_stat_db > th.ild_db
        || d.stereo_ild_mod_db > th.ild_db
    {
        let metric = d
            .stereo_ild_mod_db
            .max(d.stereo_ild_stat_db)
            .max(d.stereo_tail_ic_err);
        let msg = if d.stereo_tail_ic_err > th.ic_err {
            format!(
                "Decay-tail stereo width differs from the hardware (tail coherence diff {:.2}); rotary/panning modulation differs by {:.1} dB.",
                d.stereo_tail_ic_err, d.stereo_ild_mod_db
            )
        } else if d.stereo_ild_mod_db > th.ild_db {
            format!(
                "Rotary or stereo panning modulation depth differs by {:.1} dB.",
                d.stereo_ild_mod_db
            )
        } else {
            format!(
                "Left/right stereo imaging differs slightly (phase/delay diff {:.2}, level balance {:.1} dB).",
                d.stereo_ipd_err, d.stereo_ild_stat_db
            )
        };
        callouts.push(FidelityAdvisoryCallout {
            domain: "stereo".to_string(),
            severity: FidelityAdvisorySeverity::Advisory,
            title: "Stereo width or spatial motion differs".to_string(),
            message: msg,
            metric_value: metric as f32,
            reference_value: th.ild_db as f32,
            action_hint: Some(
                "Listen in headphones or stereo monitors to verify spatial width.".to_string(),
            ),
        });
    }

    // Domain 7: Coherence-Gated Waveform Phase Lock
    if is_phase_coherent(summary.phase_coherence) && d.phase_lock_db > th.phase_lock_db {
        callouts.push(FidelityAdvisoryCallout {
            domain: "phase_lock".to_string(),
            severity: FidelityAdvisorySeverity::Notice,
            title: "Fine waveform phase alignment differs slightly".to_string(),
            message: format!(
                "Phase-locked waveform residual is {:.1} dB (reference target {:.1} dB).",
                d.phase_lock_db, th.phase_lock_db
            ),
            metric_value: d.phase_lock_db as f32,
            reference_value: th.phase_lock_db as f32,
            action_hint: None,
        });
    }

    // Domain 8: Out-of-Band & Aliasing Artifacts
    if d.subsonic_db > th.artifacts_db
        || d.alias_zwicker_db > th.artifacts_db
        || d.ultrasonic_db > th.artifacts_db
    {
        let metric = d.alias_zwicker_db.max(d.subsonic_db).max(d.ultrasonic_db);
        let msg = if d.alias_zwicker_db > th.artifacts_db && d.alias_peak_hz > 0.0 {
            format!(
                "Faint aliasing tone detected near {} (+{:.1} dB above masking floor) — try Master 4x render mode or Ultra tier.",
                fmt_hz(d.alias_peak_hz),
                d.alias_zwicker_db
            )
        } else if d.subsonic_db > th.artifacts_db {
            format!(
                "Subsonic low-frequency rumble below 20 Hz (+{:.1} dB above reference).",
                d.subsonic_db
            )
        } else {
            format!(
                "Ultrasonic high-band energy above 20 kHz (+{:.1} dB above reference).",
                d.ultrasonic_db
            )
        };
        callouts.push(FidelityAdvisoryCallout {
            domain: "artifacts".to_string(),
            severity: FidelityAdvisorySeverity::Notice,
            title: "High-band or subsonic cleanliness note".to_string(),
            message: msg,
            metric_value: metric as f32,
            reference_value: th.artifacts_db as f32,
            action_hint: Some(
                "Switch to Master 4x mode for offline bounces when critical.".to_string(),
            ),
        });
    }
}

/// Builds a progressive, strictly non-blocking [`FidelityAdvisoryReport`] from `[Lite, Full, Pro, Ultra]`
/// [`UattTierSummary`] evaluations (`r[qual.advisory.non-blocking]`).
#[must_use]
pub fn build_fidelity_advisory_report(
    summaries: &[UattTierSummary; 4],
    reference_tier: Tier,
) -> FidelityAdvisoryReport {
    let ref_summary = &summaries[reference_tier.index().min(3)];
    let mut callouts = Vec::new();
    push_domain_callouts(ref_summary, &mut callouts);

    let has_repeat_notice =
        !is_phase_coherent(ref_summary.phase_coherence) || ref_summary.env_repeat_db > 0.25;

    FidelityAdvisoryReport {
        schema_version: FIDELITY_SCHEMA_VERSION,
        meets_reference_profile: ref_summary.meets_reference_profile,
        has_hardware_repeatability_notice: has_repeat_notice.then_some(true),
        callouts,
        domains: Some(to_engine_tier_fidelity_profile(ref_summary)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dnam_train::perceptual::UattDomainMetrics;

    #[test]
    fn test_advisory_report_covers_diverging_domains_with_zero_dsp_jargon() {
        // verify[qual.advisory.non-blocking]
        let clean = UattTierSummary::from_domains(
            Tier::Ultra,
            UattDomainMetrics {
                phase_lock_db: -38.0,
                ..UattDomainMetrics::default()
            },
            1.0,
            0.0,
            true,
            false,
        );
        let clean_arr = [clean.clone(), clean.clone(), clean.clone(), clean];
        let clean_report = build_fidelity_advisory_report(&clean_arr, Tier::Ultra);
        assert!(clean_report.validate().is_ok());
        assert!(clean_report.meets_reference_profile);
        assert!(clean_report.callouts.is_empty());
        assert!(clean_report.has_hardware_repeatability_notice.is_none());

        let diverged = UattTierSummary::from_domains(
            Tier::Ultra,
            UattDomainMetrics {
                tone_ltas_db: 1.35,
                tone_zmax_db: 2.1,
                tone_zones: [0.3, 2.1, 0.05, 0.4],
                worst_erb_hz: 2_800.0,
                harm_fine_db: 1.9,
                skew_amp_err: 0.73,
                skew_slope_err: 0.21,
                dyn_env_db: 1.2,
                crest_err_db: 0.8,
                am_slow_db: 0.3,
                am_rough_db: 1.8,
                fm_vib_cents: 22.0,
                fm_detune_cents: 1.5,
                spin_2d_db: 0.35,
                stereo_ic_err: 0.04,
                stereo_tail_ic_err: 0.17,
                stereo_ipd_err: 0.03,
                stereo_ild_stat_db: 0.2,
                stereo_ild_mod_db: 5.6,
                phase_lock_db: -120.0,
                subsonic_db: 0.0,
                alias_zwicker_db: 13.4,
                alias_peak_hz: 7_300.0,
                ultrasonic_db: 0.0,
                ..UattDomainMetrics::default()
            },
            0.12,
            1.4,
            true,
            false,
        );
        let div_arr = [
            diverged.clone(),
            diverged.clone(),
            diverged.clone(),
            diverged,
        ];
        let report = build_fidelity_advisory_report(&div_arr, Tier::Ultra);
        assert!(report.validate().is_ok());
        assert!(!report.meets_reference_profile);
        assert_eq!(report.has_hardware_repeatability_notice, Some(true));
        assert!(report.callouts.len() >= 6);

        let forbidden_terms = [
            "ESR",
            "bESR",
            "MR-IIR",
            "LTAS",
            "VarPro",
            "Kautz",
            "RG-LRU",
            "UFDN",
            "Kronecker",
            "r_max",
            "||U||_2",
        ];
        for c in &report.callouts {
            let combined = format!(
                "{} {} {}",
                c.title,
                c.message,
                c.action_hint.as_deref().unwrap_or("")
            );
            for term in forbidden_terms {
                assert!(
                    !combined.contains(term),
                    "callout '{}' leaked internal DSP jargon '{term}': {combined}",
                    c.domain
                );
            }
        }
    }
}
