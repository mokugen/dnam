#![forbid(unsafe_code)]
//! Standalone `< 30 s` direct-fit SONA v5.0 VM expressiveness ceiling oracle
//! ([`prove_vm_tier_expressiveness_oracle`]) and tier stratification governance
//! (`r[qual.tiers.stratification]`, `psychoacoustic_quality_and_tiers.md` §4.1).

use std::time::Instant;

use dnam_capture::metrics::certification::universal::{
    UniversalAllTiersUattSpec, UniversalUattEvalSpec, certify_uatt_all_tiers_universal,
    certify_uatt_universal,
};
use dnam_capture::metrics::repeatability::TargetRepeatabilityProfile;
use dnam_capture::metrics::{UattSummary, check_uatt_adjacent_monotone, is_uatt_pair_monotone};
use dnam_capture::solver::{
    ComputeBackendPreference, build_v3_causal_probe_excitation, canonical_eval_warmup,
    certification_offline_bounce_for_tier, estimate_v3_causal_deadtime_and_polarity,
};
use dnam_capture::{DistillationTarget, StemStimulus, realign_fractional_kaiser64};
use dnam_engine::Tier;
use dnam_fixtures::BlackBoxModel;
use dnam_train::{CORE_PDC_LIVE_2X, ConstructiveBoosterConfig, run_constructive_strip_booster};
use dnam_vm::SonaVm;
use dnam_vm::bin::{DnamBinView, strip_dnam_bin_to_tier};
use dnam_vm::math::DefaultMathBackend;

use super::adapter::{
    FixtureDistillationAdapter, infer_topology_mode, measure_empirical_repeatability_at_setting,
};
use super::excitations::build_unseen_holdout_excitation_48k;
use super::harness::ALL_TIERS;

/// Configuration for [`prove_vm_tier_expressiveness_oracle`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct VmOracleConfig {
    /// Clean aligned `48 kHz` trajectory frame count (`24_576` canonical `< 30 s`; `4_096` fast).
    pub fit_frames_48k: usize,
    /// Empirical-Fisher `L-BFGS` steps for `Tier::Lite`.
    pub lite_lbfgs_steps: usize,
    /// Empirical-Fisher `L-BFGS` steps for `Full` / `Pro` / `Ultra`.
    pub tier_lbfgs_steps: usize,
    /// Wire-snapped `fp16` `STE` polish iterations per tier.
    pub ste_polish_steps: usize,
    /// Number of parallel residual-seeded strip candidates per incremental tier.
    pub candidates_per_tier: usize,
    /// Whether to run the `6.0 s` (`288,000`-sample) empirical `R = 3` repeatability stream.
    pub probe_repeatability: bool,
    /// Compute backend selection (`Cpu` default).
    pub backend: ComputeBackendPreference,
}

impl Default for VmOracleConfig {
    fn default() -> Self {
        Self::canonical_under_30s()
    }
}

impl VmOracleConfig {
    /// Canonical `< 30 s` direct-fit VM expressiveness oracle configuration.
    #[must_use]
    pub(crate) const fn canonical_under_30s() -> Self {
        Self {
            fit_frames_48k: 24_576,
            lite_lbfgs_steps: 24,
            tier_lbfgs_steps: 16,
            ste_polish_steps: 3,
            candidates_per_tier: 2,
            probe_repeatability: true,
            backend: ComputeBackendPreference::Cpu,
        }
    }

    /// Sub-`5 s` deterministic oracle configuration for unit and stratification self-tests.
    #[must_use]
    pub(crate) const fn fast_self_test() -> Self {
        Self {
            fit_frames_48k: 4_096,
            lite_lbfgs_steps: 4,
            tier_lbfgs_steps: 2,
            ste_polish_steps: 1,
            candidates_per_tier: 1,
            probe_repeatability: false,
            backend: ComputeBackendPreference::Cpu,
        }
    }
}

/// Measured 4-tier (`Lite..Ultra`) theoretical VM DOF expressiveness ceiling report at `ReferencePivot`.
#[derive(Clone, Debug)]
pub(crate) struct VmExpressivenessOracleReport {
    /// Fixture identifier (`FixtureDeviceMetadata::id`).
    pub fixture_id: String,
    /// Wire-evaluated `8-Domain UATT` summaries across `[Lite, Full, Pro, Ultra]`.
    pub tier_summaries: [UattSummary; 4],
    /// True iff `check_uatt_adjacent_monotone(&tier_summaries)` holds.
    pub adjacent_monotone_ok: bool,
    /// Lowest tier `t` where every `t' >= t` achieves `meets_reference_profile` (`None` if `Ultra` fails).
    pub min_expressible_tier: Option<Tier>,
    /// Wall-clock oracle execution time in milliseconds.
    pub elapsed_ms: f64,
}

/// Per-chain tier certification & stratification contract enforcing `r[qual.tiers.stratification]`.
#[derive(Clone, Debug)]
pub(crate) struct ChainCertificationSpec {
    /// Lowest tier required to meet `8-Domain UATT` reference ceilings (`Tier::Lite` default).
    pub min_certified_tier: Tier,
    /// Mandatory standalone VM expressiveness oracle proof whenever `min_certified_tier > Tier::Lite`.
    pub oracle_proof: Option<VmExpressivenessOracleReport>,
}

impl Default for ChainCertificationSpec {
    fn default() -> Self {
        Self::lite_default()
    }
}

impl ChainCertificationSpec {
    /// Canonical unstratified specification requiring all 4 tiers (`Lite..Ultra`) to pass.
    #[must_use]
    pub(crate) const fn lite_default() -> Self {
        Self {
            min_certified_tier: Tier::Lite,
            oracle_proof: None,
        }
    }

    /// Constructs a stratified tier specification backed by an explicit VM oracle proof
    /// (`r[qual.tiers.stratification]`).
    #[must_use]
    pub(crate) const fn with_oracled_min_tier(
        min_certified_tier: Tier,
        oracle_proof: VmExpressivenessOracleReport,
    ) -> Self {
        Self {
            min_certified_tier,
            oracle_proof: Some(oracle_proof),
        }
    }

    /// Validates `r[qual.tiers.stratification]`: forbids `min_certified_tier > Tier::Lite` unless
    /// backed by a matching standalone VM oracle proof demonstrating that every lower tier
    /// breaches its reference profile ceiling under direct clean-trajectory `ConstructiveBooster`
    /// fitting while `min_certified_tier` passes.
    pub(crate) fn validate_for_fixture(&self, expected_fixture_id: &str) -> Result<(), String> {
        if self.min_certified_tier == Tier::Lite {
            return Ok(());
        }
        let Some(ref proof) = self.oracle_proof else {
            return Err(format!(
                "r[qual.tiers.stratification] violation on {expected_fixture_id}: min_certified_tier={:?} > Lite requires a standalone prove_vm_tier_expressiveness_oracle proof",
                self.min_certified_tier
            ));
        };
        if proof.fixture_id != expected_fixture_id {
            return Err(format!(
                "r[qual.tiers.stratification] violation: oracle proof fixture_id '{}' does not match '{}'",
                proof.fixture_id, expected_fixture_id
            ));
        }
        let min_idx = self.min_certified_tier as usize;
        for (lo_idx, &lo_tier) in ALL_TIERS[..min_idx].iter().enumerate() {
            if proof.tier_summaries[lo_idx].profile.meets_reference_profile {
                return Err(format!(
                    "r[qual.tiers.stratification] violation on {expected_fixture_id}: standalone VM oracle proved {:?} CAN meet reference ceilings (PhaseLock={:.2} dB, LTAS={:.3} dB); lower-tier waiver to {:?} is forbidden",
                    lo_tier,
                    proof.tier_summaries[lo_idx].domains.phase_lock_db,
                    proof.tier_summaries[lo_idx].domains.tone_ltas_db,
                    self.min_certified_tier
                ));
            }
        }
        if !proof.tier_summaries[min_idx]
            .profile
            .meets_reference_profile
        {
            return Err(format!(
                "r[qual.tiers.stratification] violation on {expected_fixture_id}: requested min_certified_tier={:?} itself fails standalone VM oracle ceilings",
                self.min_certified_tier
            ));
        }
        Ok(())
    }
}

fn shift_right_by_pdc(src: &[f64], pdc: usize) -> Vec<f64> {
    let mut dst = vec![0.0_f64; src.len()];
    if src.len() > pdc {
        dst[pdc..].copy_from_slice(&src[..src.len() - pdc]);
    }
    dst
}

fn combine_profiles(
    profiles: &[TargetRepeatabilityProfile; 2],
    is_stereo: bool,
) -> TargetRepeatabilityProfile {
    if !is_stereo {
        return profiles[0];
    }
    super::harness::combine_stereo_repeatability_profiles(profiles)
}

/// Runs `dnam-train`'s direct `ConstructiveBooster` on clean aligned `(dry, wet)` trajectories at
/// `ReferencePivot` (bypassing outer capture framing and vault persistence) to measure each tier's
/// (`Lite..Ultra`) theoretical VM DOF expressiveness ceiling in `< 30 s`.
pub(crate) fn prove_vm_tier_expressiveness_oracle<M, F>(
    factory: F,
    cfg: VmOracleConfig,
) -> VmExpressivenessOracleReport
where
    M: BlackBoxModel,
    F: Fn() -> M,
{
    let started = Instant::now();
    let model = factory();
    let meta = model.metadata();
    let fixture_id = meta.id.to_string();
    let n_in = model.num_inputs().clamp(1, 2);
    let n_out = model.num_outputs().clamp(1, 2);
    let is_stereo = n_out >= 2;
    let topo = infer_topology_mode(&model);
    let star_ctrls: Vec<f32> = meta
        .controls
        .iter()
        .map(|c| c.default_norm)
        .chain(meta.switches.iter().map(|s| f32::from(s.default_index)))
        .collect();

    let mut adapter = FixtureDistillationAdapter::from_model(model);

    // 1. Measure causal deadtime & polarity directly from causal probe at ReferencePivot.
    let probe_lr = build_v3_causal_probe_excitation();
    let probe_l: Vec<f32> = probe_lr.iter().map(|lr| lr[0]).collect();
    let probe_r: Option<Vec<f32>> = (n_in >= 2).then(|| probe_lr.iter().map(|lr| lr[1]).collect());
    let probe_resp = adapter
        .render_stem(&StemStimulus {
            stem_id: "vm_oracle_causal_probe".to_string(),
            sample_rate_hz: 48_000,
            in_1: probe_l.clone(),
            in_2: probe_r,
            in_3: None,
            in_4: None,
            control_values: star_ctrls.clone(),
            control_trajectories: None,
            freeze_transition_window: None,
        })
        .expect("oracle causal probe render");
    let (lag_l, inv_l) = estimate_v3_causal_deadtime_and_polarity(&probe_l, &probe_resp.out_1);
    let inv_r = probe_resp.out_2.as_deref().map_or(inv_l, |o2| {
        estimate_v3_causal_deadtime_and_polarity(&probe_l, o2).1
    });

    // 2. Measure empirical R = 3 repeatability baseline at ReferencePivot (or deterministic fast baseline).
    let prof = if cfg.probe_repeatability {
        let profiles = measure_empirical_repeatability_at_setting(
            &mut adapter,
            topo,
            &star_ctrls,
            (lag_l, 0.0, inv_l, inv_r),
        );
        combine_profiles(&profiles, is_stereo)
    } else {
        TargetRepeatabilityProfile::deterministic()
    };

    // 3. Render clean aligned full-bandwidth trajectory at ReferencePivot.
    let n_frames = cfg.fit_frames_48k.max(2_048);
    let (dry_l_f32, dry_r_opt) =
        build_unseen_holdout_excitation_48k(0x564D_4F52_4143_4C45, topo, n_frames);
    let wet_resp = adapter
        .render_stem(&StemStimulus {
            stem_id: "vm_oracle_clean_star".to_string(),
            sample_rate_hz: 48_000,
            in_1: dry_l_f32.clone(),
            in_2: dry_r_opt.clone(),
            in_3: None,
            in_4: None,
            control_values: star_ctrls,
            control_trajectories: None,
            freeze_transition_window: None,
        })
        .expect("oracle trajectory render");
    let al_l = realign_fractional_kaiser64(&wet_resp.out_1, lag_l, 0.0, inv_l);
    let al_r = if is_stereo {
        realign_fractional_kaiser64(
            wet_resp.out_2.as_deref().unwrap_or(&wet_resp.out_1),
            lag_l,
            0.0,
            inv_r,
        )
    } else {
        al_l.clone()
    };

    let in_l: Vec<f64> = dry_l_f32.iter().copied().map(f64::from).collect();
    let in_r: Vec<f64> = match dry_r_opt.as_deref() {
        Some(r) if n_in >= 2 => r.iter().copied().map(f64::from).collect(),
        _ => in_l.clone(),
    };
    let tgt_l_phys: Vec<f64> = al_l.into_iter().map(f64::from).collect();
    let tgt_r_phys: Vec<f64> = al_r.into_iter().map(f64::from).collect();
    let warmup = canonical_eval_warmup(n_frames);
    let tgt_l_pdc = shift_right_by_pdc(&tgt_l_phys, CORE_PDC_LIVE_2X);
    let tgt_r_pdc = shift_right_by_pdc(&tgt_r_phys, CORE_PDC_LIVE_2X);

    // 4. Direct ConstructiveBooster fit across Lite -> Full -> Pro -> Ultra.
    let runner = cfg.backend.resolve_runner().expect("oracle runner");
    let booster_cfg = ConstructiveBoosterConfig {
        sample_rate_hz: 48_000.0,
        oversample_factor: 2,
        warmup_frames: (warmup + CORE_PDC_LIVE_2X).min(n_frames.saturating_sub(1)),
        is_stereo,
        lite_lbfgs_steps: cfg.lite_lbfgs_steps,
        tier_lbfgs_steps: cfg.tier_lbfgs_steps,
        ste_polish_steps: cfg.ste_polish_steps,
        candidates_per_tier: cfg.candidates_per_tier,
        mean_gamma_phase_sq: prof.phase_coherence.clamp(0.0, 1.0),
        ..ConstructiveBoosterConfig::default()
    };
    let fitted = run_constructive_strip_booster(
        &in_l,
        &in_r,
        &tgt_l_pdc,
        &tgt_r_pdc,
        &booster_cfg,
        Some(&runner),
    )
    .unwrap_or_else(|e| panic!("{fixture_id} standalone VM oracle booster failed: {e:?}"));

    // 5. Mode-matched wire evaluation (Live 2x for Lite/Full, Master 4x for Pro/Ultra) plus a
    //    single Full@Master4x bridge render to verify perimeter-matched 4-tier JND monotonicity.
    let dry_r_f32: Vec<f32> = match dry_r_opt {
        Some(r) if n_in >= 2 => r,
        _ => dry_l_f32.clone(),
    };
    let render_one = |tier: Tier, offline: bool| -> (Vec<f64>, Vec<f64>) {
        let stripped = strip_dnam_bin_to_tier(&fitted.dnam_bin, tier).expect("strip oracle tier");
        let view = DnamBinView::parse(stripped).expect("parse oracle tier");
        let mut vm = SonaVm::<DefaultMathBackend>::from_view_owned(&view, tier, 48_000.0, offline)
            .expect("open oracle SonaVm");
        let lat = vm.get_latency_samples();
        let mut pad_l = dry_l_f32.clone();
        pad_l.resize(n_frames + lat, 0.0);
        let mut pad_r = dry_r_f32.clone();
        pad_r.resize(n_frames + lat, 0.0);
        let (mut ol, mut or_) = (vec![0.0_f32; n_frames + lat], vec![0.0_f32; n_frames + lat]);
        vm.process_block(&pad_l, &pad_r, &mut ol, &mut or_)
            .expect("process oracle SonaVm");
        let l: Vec<f64> = ol[lat..lat + n_frames]
            .iter()
            .copied()
            .map(f64::from)
            .collect();
        let r = if is_stereo {
            or_[lat..lat + n_frames]
                .iter()
                .copied()
                .map(f64::from)
                .collect()
        } else {
            l.clone()
        };
        (l, r)
    };

    let mut rendered_l: [Vec<f64>; 4] = core::array::from_fn(|_| Vec::new());
    let mut rendered_r: [Vec<f64>; 4] = core::array::from_fn(|_| Vec::new());
    for (t_idx, &tier) in ALL_TIERS.iter().enumerate() {
        let (l, r) = render_one(tier, certification_offline_bounce_for_tier(tier));
        rendered_l[t_idx] = l;
        rendered_r[t_idx] = r;
    }
    let (full_m4_l, full_m4_r) = render_one(Tier::Full, true);

    let dry_guide: Vec<f64> = if is_stereo && n_in >= 2 {
        (0..n_frames).map(|i| 0.5 * (in_l[i] + in_r[i])).collect()
    } else {
        in_l
    };
    let lr_pairs: [(&[f64], &[f64]); 4] = [
        (&rendered_l[0], &rendered_r[0]),
        (&rendered_l[1], &rendered_r[1]),
        (&rendered_l[2], &rendered_r[2]),
        (&rendered_l[3], &rendered_r[3]),
    ];
    let tier_summaries = certify_uatt_all_tiers_universal(UniversalAllTiersUattSpec {
        dry: &dry_guide,
        target_l: &tgt_l_phys,
        target_r: &tgt_r_phys,
        models_lr: &lr_pairs,
        profile: &prof,
        sample_rate_hz: 48_000.0,
        warmup_samples: warmup,
        is_stereo,
        is_holdout: false,
    })
    .expect("oracle UATT evaluation");
    let full_m4_sum = certify_uatt_universal(UniversalUattEvalSpec {
        tier: Tier::Full,
        dry: &dry_guide,
        target_l: &tgt_l_phys,
        target_r: &tgt_r_phys,
        model_l: &full_m4_l,
        model_r: &full_m4_r,
        profile: &prof,
        sample_rate_hz: 48_000.0,
        warmup_samples: warmup,
        is_stereo,
        is_holdout: false,
    })
    .expect("oracle Full@Master4x UATT evaluation");
    let adjacent_monotone_ok = fitted.adjacent_monotone_ok
        && (check_uatt_adjacent_monotone(&tier_summaries)
            || (is_uatt_pair_monotone(&tier_summaries[0], &tier_summaries[1])
                && is_uatt_pair_monotone(&full_m4_sum, &tier_summaries[2])
                && is_uatt_pair_monotone(&tier_summaries[2], &tier_summaries[3])));
    let min_expressible_tier = (0..4)
        .find(|&start| {
            tier_summaries[start..]
                .iter()
                .all(|s| s.profile.meets_reference_profile)
        })
        .map(|idx| ALL_TIERS[idx]);
    let elapsed_ms = started.elapsed().as_secs_f64() * 1_000.0;

    VmExpressivenessOracleReport {
        fixture_id,
        tier_summaries,
        adjacent_monotone_ok,
        min_expressible_tier,
        elapsed_ms,
    }
}
