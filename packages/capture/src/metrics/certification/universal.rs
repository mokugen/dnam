#![forbid(unsafe_code)]
//! Universal Label-Free `8-Domain UATT` Certification (`metrics::certification::universal`).
//!
//! Applies ONE uniform perceptual contract across every target without `ArchetypeFamily`
//! carve-outs, parameterizing repeatability baselines strictly from [`TargetRepeatabilityProfile`]
//! (`ref[qual.uatt.eight-domains]`, `ref[qual.uatt.repeatability]`).

use dnam_engine::Tier;
use dnam_train::error::TrainError;
use dnam_train::perceptual::{
    UattDomainMetrics, UattEvaluator, UattTierSummary, is_phase_coherent,
};

use super::super::repeatability::{TargetRepeatabilityProfile, apply_chi_guard_excess};

/// Applies a calibrated [`TargetRepeatabilityProfile`] (from `R = 3` probes) to raw
/// [`UattDomainMetrics`] evaluated on an arbitrary `L1`/`L2`/`L3` signal.
#[must_use]
pub fn apply_repeatability_profile_to_domains(
    mut domains: UattDomainMetrics,
    profile: &TargetRepeatabilityProfile,
) -> UattDomainMetrics {
    if !profile.is_incoherent() {
        return domains;
    }
    domains.tone_ltas_db = apply_chi_guard_excess(domains.tone_ltas_db, profile.tone_ltas_rep_db);
    domains.tone_zmax_db = apply_chi_guard_excess(domains.tone_zmax_db, profile.tone_zmax_rep_db);
    for z in 0..4 {
        domains.tone_zones[z] =
            apply_chi_guard_excess(domains.tone_zones[z], profile.tone_zmax_rep_db);
    }
    domains.harm_fine_db = apply_chi_guard_excess(domains.harm_fine_db, profile.harm_fine_rep_db);
    domains.skew_amp_err = apply_chi_guard_excess(domains.skew_amp_err, profile.skew_amp_rep);
    domains.skew_slope_err = apply_chi_guard_excess(domains.skew_slope_err, profile.skew_slope_rep);
    domains.dyn_env_db = apply_chi_guard_excess(domains.dyn_env_db, profile.dyn_env_rep_db);
    domains.crest_err_db = apply_chi_guard_excess(domains.crest_err_db, profile.crest_rep_db);
    domains.am_slow_db = apply_chi_guard_excess(domains.am_slow_db, profile.am_slow_rep_db);
    domains.am_rough_db = apply_chi_guard_excess(domains.am_rough_db, profile.am_rough_rep_db);
    domains.fm_vib_cents = apply_chi_guard_excess(domains.fm_vib_cents, profile.fm_vib_rep_cents);
    domains.fm_detune_cents =
        apply_chi_guard_excess(domains.fm_detune_cents, profile.fm_detune_rep_cents);
    domains.spin_2d_db = apply_chi_guard_excess(domains.spin_2d_db, profile.spin_2d_rep_db);
    domains.stereo_ic_err = apply_chi_guard_excess(domains.stereo_ic_err, profile.ic_rep);
    domains.stereo_tail_ic_err =
        apply_chi_guard_excess(domains.stereo_tail_ic_err, profile.tail_ic_rep);
    domains.stereo_ipd_err = apply_chi_guard_excess(domains.stereo_ipd_err, profile.ipd_rep);
    domains.stereo_ild_stat_db =
        apply_chi_guard_excess(domains.stereo_ild_stat_db, profile.ild_stat_rep_db);
    domains.stereo_ild_mod_db =
        apply_chi_guard_excess(domains.stereo_ild_mod_db, profile.ild_mod_rep_db);

    for r in 0..3 {
        if !profile.reg_coherent[r] {
            domains.macro_phase_lock_db[r] = -120.0;
        }
    }
    if !is_phase_coherent(profile.phase_coherence) {
        domains.phase_lock_db = -120.0;
        domains.macro_phase_lock_db = [-120.0; 3];
    }
    domains
}

/// Inputs for universal 8-Domain UATT single-tier evaluation.
#[derive(Clone, Copy, Debug)]
pub struct UniversalUattEvalSpec<'a> {
    /// Target tier (`Lite`, `Full`, `Pro`, `Ultra`).
    pub tier: Tier,
    /// Dry input guide (`L` or mid).
    pub dry: &'a [f64],
    /// Target left channel.
    pub target_l: &'a [f64],
    /// Target right channel (pass `target_l` for mono).
    pub target_r: &'a [f64],
    /// Model left channel.
    pub model_l: &'a [f64],
    /// Model right channel (pass `model_l` for mono).
    pub model_r: &'a [f64],
    /// Repeatability profile calibrated from `R = 3` probes.
    pub profile: &'a TargetRepeatabilityProfile,
    /// Sample rate in Hz.
    pub sample_rate_hz: f64,
    /// Warmup samples to skip.
    pub warmup_samples: usize,
    /// True when evaluating true stereo output (`1->2` / `2->2`).
    pub is_stereo: bool,
    /// True on unseen holdout evaluation (`1.5x` LTAS and holdout phase-lock ceilings).
    pub is_holdout: bool,
}

/// Evaluates all 8 perceptual domains via [`UattEvaluator`] for a single tier using `profile`.
pub fn certify_uatt_universal(
    spec: UniversalUattEvalSpec<'_>,
) -> Result<UattTierSummary, TrainError> {
    let n = spec
        .dry
        .len()
        .min(spec.target_l.len())
        .min(spec.target_r.len())
        .min(spec.model_l.len())
        .min(spec.model_r.len());
    if n <= spec.warmup_samples + 8 {
        return Err(TrainError::InvalidDimensions {
            context: "certify_uatt_universal",
            expected: spec.warmup_samples + 9,
            actual: n,
        });
    }
    let w = spec.warmup_samples;
    let eval = UattEvaluator::new(
        &spec.dry[w..n],
        &spec.target_l[w..n],
        &spec.target_r[w..n],
        spec.sample_rate_hz,
        spec.profile.effective_noise_sq(),
        spec.is_stereo,
    )?;
    let raw = eval.evaluate(
        spec.tier,
        &spec.model_l[w..n],
        &spec.model_r[w..n],
        spec.is_holdout,
    )?;
    if !spec.profile.is_incoherent() {
        return Ok(raw);
    }
    let domains = apply_repeatability_profile_to_domains(raw.domains, spec.profile);
    Ok(UattTierSummary::from_domains(
        spec.tier,
        domains,
        spec.profile.phase_coherence,
        spec.profile.env_repeat_db,
        spec.is_stereo,
        spec.is_holdout,
    ))
}

/// Parameters for [`certify_uatt_all_tiers_universal`].
#[derive(Clone, Copy, Debug)]
pub struct UniversalAllTiersUattSpec<'a> {
    /// Dry input guide (`L` or mid).
    pub dry: &'a [f64],
    /// Target left channel.
    pub target_l: &'a [f64],
    /// Target right channel (pass `target_l` for mono).
    pub target_r: &'a [f64],
    /// Stereo model renders `[Lite, Full, Pro, Ultra]`.
    pub models_lr: &'a [(&'a [f64], &'a [f64]); 4],
    /// Repeatability profile calibrated from `R = 3` probes.
    pub profile: &'a TargetRepeatabilityProfile,
    /// Sample rate in Hz.
    pub sample_rate_hz: f64,
    /// Warmup samples to skip.
    pub warmup_samples: usize,
    /// True when evaluating true stereo output (`1->2` / `2->2`).
    pub is_stereo: bool,
    /// True on unseen holdout evaluation.
    pub is_holdout: bool,
}

/// Evaluates all 4 tiers (`[Lite, Full, Pro, Ultra]`) reusing a single [`UattEvaluator`] and
/// [`UattEvalWorkspace`] across all tiers (eliminating redundant FFT/filterbank construction).
pub fn certify_uatt_all_tiers_universal(
    spec: UniversalAllTiersUattSpec<'_>,
) -> Result<[UattTierSummary; 4], TrainError> {
    let mut n = spec
        .dry
        .len()
        .min(spec.target_l.len())
        .min(spec.target_r.len());
    for &(ml, mr) in spec.models_lr {
        n = n.min(ml.len()).min(mr.len());
    }
    if n <= spec.warmup_samples + 8 {
        return Err(TrainError::InvalidDimensions {
            context: "certify_uatt_all_tiers_universal",
            expected: spec.warmup_samples + 9,
            actual: n,
        });
    }
    let w = spec.warmup_samples;
    let eval = UattEvaluator::new(
        &spec.dry[w..n],
        &spec.target_l[w..n],
        &spec.target_r[w..n],
        spec.sample_rate_hz,
        spec.profile.effective_noise_sq(),
        spec.is_stereo,
    )?;
    let mut ws = eval.new_workspace();
    let tiers = [Tier::Lite, Tier::Full, Tier::Pro, Tier::Ultra];
    let mut out = Vec::with_capacity(4);
    for (idx, &tier) in tiers.iter().enumerate() {
        let (ml, mr) = spec.models_lr[idx];
        let raw =
            eval.evaluate_with_workspace(tier, &ml[w..n], &mr[w..n], spec.is_holdout, &mut ws)?;
        let summary = if spec.profile.is_incoherent() {
            let domains = apply_repeatability_profile_to_domains(raw.domains, spec.profile);
            UattTierSummary::from_domains(
                tier,
                domains,
                spec.profile.phase_coherence,
                spec.profile.env_repeat_db,
                spec.is_stereo,
                spec.is_holdout,
            )
        } else {
            raw
        };
        out.push(summary);
    }
    out.try_into().map_err(|_| TrainError::InvalidDimensions {
        context: "certify_uatt_all_tiers_universal",
        expected: 4,
        actual: 0,
    })
}

#[cfg(test)]
mod tests {
    use core::f64::consts::PI;

    use super::*;
    use dnam_train::perceptual::check_uatt_adjacent_monotone;

    #[test]
    fn test_universal_uatt_all_tiers_and_incoherent_repeatability_profile() {
        let sr = 48_000.0;
        let n = 16_384;
        let dry: Vec<f64> = (0..n)
            .map(|i| {
                let t = (i as f64) / sr;
                0.35 * ((2.0 * PI * 110.0 * t).sin() + 0.5 * (2.0 * PI * 880.0 * t).sin())
            })
            .collect();
        let tgt: Vec<f64> = dry.iter().map(|&v| (1.5 * v).tanh() * 0.75).collect();
        let scales = [0.95_f64, 0.98, 0.995, 0.999];
        let models: Vec<Vec<f64>> = scales
            .iter()
            .map(|&s| tgt.iter().map(|&v| v * s).collect())
            .collect();
        let pairs: [(&[f64], &[f64]); 4] = [
            (&models[0], &models[0]),
            (&models[1], &models[1]),
            (&models[2], &models[2]),
            (&models[3], &models[3]),
        ];
        let det = TargetRepeatabilityProfile::deterministic();
        let summaries = certify_uatt_all_tiers_universal(UniversalAllTiersUattSpec {
            dry: &dry,
            target_l: &tgt,
            target_r: &tgt,
            models_lr: &pairs,
            profile: &det,
            sample_rate_hz: sr,
            warmup_samples: 128,
            is_stereo: false,
            is_holdout: false,
        })
        .unwrap();
        assert!(check_uatt_adjacent_monotone(&summaries));
        assert!(summaries[3].meets_reference_profile);

        // Phase-shifted incoherent target relaxes PhaseLock when profile.phase_coherence <= 0.15.
        let shifted: Vec<f64> = tgt.iter().map(|&v| -v).collect();
        let mut inc_prof = TargetRepeatabilityProfile::deterministic();
        inc_prof.phase_coherence = 0.05;
        inc_prof.reg_coherent = [false; 3];
        let s_inc = certify_uatt_universal(UniversalUattEvalSpec {
            tier: Tier::Ultra,
            dry: &dry,
            target_l: &tgt,
            target_r: &tgt,
            model_l: &shifted,
            model_r: &shifted,
            profile: &inc_prof,
            sample_rate_hz: sr,
            warmup_samples: 128,
            is_stereo: false,
            is_holdout: false,
        })
        .unwrap();
        assert_eq!(s_inc.domains.phase_lock_db, -120.0);
        assert_eq!(s_inc.phase_coherence, 0.05);

        // Error guards on short buffers for both single-tier and all-tier evaluators.
        assert!(
            certify_uatt_universal(UniversalUattEvalSpec {
                tier: Tier::Lite,
                dry: &dry[..100],
                target_l: &tgt[..100],
                target_r: &tgt[..100],
                model_l: &tgt[..100],
                model_r: &tgt[..100],
                profile: &det,
                sample_rate_hz: sr,
                warmup_samples: 128,
                is_stereo: false,
                is_holdout: false,
            })
            .is_err()
        );
        assert!(
            certify_uatt_all_tiers_universal(UniversalAllTiersUattSpec {
                dry: &dry[..100],
                target_l: &tgt[..100],
                target_r: &tgt[..100],
                models_lr: &pairs,
                profile: &det,
                sample_rate_hz: sr,
                warmup_samples: 128,
                is_stereo: false,
                is_holdout: false,
            })
            .is_err()
        );

        // Coherent single-tier early return & all-tiers incoherent partial-region masking.
        let s_coh = certify_uatt_universal(UniversalUattEvalSpec {
            tier: Tier::Ultra,
            dry: &dry,
            target_l: &tgt,
            target_r: &tgt,
            model_l: &models[3],
            model_r: &models[3],
            profile: &det,
            sample_rate_hz: sr,
            warmup_samples: 128,
            is_stereo: false,
            is_holdout: false,
        })
        .unwrap();
        assert!(s_coh.meets_reference_profile);

        let mut part_inc = TargetRepeatabilityProfile::deterministic();
        part_inc.phase_coherence = 0.50;
        part_inc.reg_coherent = [true, false, true];
        part_inc.env_repeat_db = 0.25;
        let all_inc = certify_uatt_all_tiers_universal(UniversalAllTiersUattSpec {
            dry: &dry,
            target_l: &tgt,
            target_r: &tgt,
            models_lr: &pairs,
            profile: &part_inc,
            sample_rate_hz: sr,
            warmup_samples: 128,
            is_stereo: true,
            is_holdout: true,
        })
        .unwrap();
        assert_eq!(all_inc[0].domains.macro_phase_lock_db[1], -120.0);
        assert!(all_inc[3].domains.phase_lock_db > -120.0);

        let mut nan_prof = TargetRepeatabilityProfile::deterministic();
        nan_prof.phase_coherence = f64::NAN;
        let nan_dom = UattDomainMetrics {
            phase_lock_db: -4.0,
            ..Default::default()
        };
        let masked_nan = apply_repeatability_profile_to_domains(nan_dom, &nan_prof);
        assert_eq!(masked_nan.phase_lock_db, -120.0);
        assert_eq!(masked_nan.macro_phase_lock_db, [-120.0; 3]);
    }
}
