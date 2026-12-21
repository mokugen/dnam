#![forbid(unsafe_code)]
//! Unified 1-Capture-Per-Chain SONA v5.0 Symmetric 6-Level (`L1`–`L6`) Black-Box Qualification
//! Harness (`ADR-0030`, `psychoacoustic_quality_and_tiers.md` §4).
//!
//! Because SONA v5.0 guarantees `GRA(0) === 0` (`0-ULP` `ReferencePivot` invariance), one canonical
//! `.dnam-proj` v5.0 container per fixture simultaneously certifies:
//! - `L1` (`0` knobs, in-sample `ReferencePivot`),
//! - `L2` (`0` knobs, out-of-sample unseen holdout + `-24..-36 dBFS` quiet probe),
//! - `L3` (`1` knob, in-sample stored single-knob/switch `STMC` stems),
//! - `L4` (`1` knob, out-of-sample single-knob corners, interior off-knot points & 1-D `MODE_A_SWEEP`),
//! - `L5` (`>= 2` knobs, in-sample stored multi-knob Hadamard diagonal `STMC` stems),
//! - `L6` (`>= 2` knobs, out-of-sample simultaneous multi-knob corners, interior, switch+range & Lissajous `MODE_A_SWEEP`),
//!
//! alongside `< 20 ms` per-container structural assertions.

#[path = "harness/eval.rs"]
mod eval;
#[path = "harness/in_sample_stems.rs"]
mod in_sample_stems;
#[path = "harness/structural.rs"]
mod structural;
#[path = "harness/unseen_control_levels.rs"]
mod unseen_control_levels;

pub(crate) use eval::{
    ALL_TIERS, EvalMatrixConfig, FixtureQualificationReport, LevelEvaluationReport,
    ParametricCaseReport, assert_qualification_passed, combine_stereo_repeatability_profiles,
    evaluate_tier_outputs_uatt, evaluate_tier_outputs_uatt_with_bridge, log_level_summary,
    render_dnam_tiers,
};
pub(crate) use structural::verify_sona_v5_container_structural_invariants;

use dnam_capture::metrics::certification::classify_and_verify_quiet_or_muted_with_evidence;
use dnam_capture::proj::STMC_FLAG_WET_POLARITY_INVERTED;
use dnam_capture::proj::bundle::{DnamProjView, export_runtime_dnam};
use dnam_capture::proj::capsules::{
    decode_proj_inpc_f32, decode_proj_stmc_f32, verify_proj_inpc_capsule, verify_proj_stmc_capsule,
};
use dnam_capture::proj::directory::ProjChunkKind;
use dnam_capture::realign_fractional_kaiser64;
use dnam_capture::solver::{
    ComputeBackendPreference, SolverQualityMode, canonical_eval_warmup,
    default_origin_control_values, resolve_eval_active_len,
};
use dnam_capture::{
    AdaptiveTrainingOptions, CORESET_FP32_CANONICAL_25S_FRAMES, CORESET_FP32_MIN_FRAMES_PER_STEM,
    DistillationTarget, StemStimulus, train_adaptive_target,
};
use dnam_engine::Tier;
use dnam_engine::container::strip_container_to_tier;
use dnam_engine::provenance::DefaultCryptoProvider;
use dnam_engine::schema::DnamError;
use dnam_fixtures::BlackBoxModel;

use super::adapter::{
    FixtureDistillationAdapter, build_canonical_manifest_for_model, build_star_manifest_for_model,
    infer_topology_mode, measure_empirical_repeatability_at_setting,
};
use super::excitations::{
    AuditedControlDomain, build_l4_single_knob_cases, build_l6_multi_knob_cases,
    build_unseen_holdout_excitation_48k, parse_manifest_stem_controls, quiet_probe_frame_range,
};
use super::oracle::ChainCertificationSpec;
use in_sample_stems::{InSampleStemsContext, evaluate_stored_l3_and_l5_stems};
use unseen_control_levels::{OutOfSampleLevelInput, evaluate_out_of_sample_control_cases};

/// Extracted `ReferencePivot` subsample alignment parameters stored in `.dnam-proj`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct StarAlignmentParams {
    pub lag_samples: f64,
    pub clock_drift_ppm: f64,
    pub invert_l: bool,
    pub invert_r: bool,
}

/// Execution configuration for unified 1-capture SONA v5.0 6-level (`L1`–`L6`) qualification.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct QualifyConfig {
    pub backend: ComputeBackendPreference,
    pub quality_mode: SolverQualityMode,
    pub max_frames_per_stem: usize,
    pub coreset_frames_48k: usize,
    pub run_live_null_test: bool,
    pub holdout_frames_48k: usize,
    pub allow_diag_stop_after_l2: bool,
    pub max_level_override: Option<u8>,
    pub star_only_manifest: bool,
}

impl QualifyConfig {
    /// Full canonical SONA v5.0 qualification configuration (`BestUntilDiminishingReturns`, `120k` coreset).
    #[must_use]
    pub(crate) fn canonical(backend: ComputeBackendPreference) -> Self {
        Self {
            backend,
            quality_mode: SolverQualityMode::BestUntilDiminishingReturns,
            max_frames_per_stem: 16,
            coreset_frames_48k: CORESET_FP32_CANONICAL_25S_FRAMES,
            run_live_null_test: true,
            holdout_frames_48k: 48_000,
            allow_diag_stop_after_l2: true,
            max_level_override: None,
            star_only_manifest: false,
        }
    }

    /// Bounded `ThresholdStop` configuration used by fast synthetic self-tests and bounded
    /// representative `CPU <-> wgpu` E2E parity checks.
    #[must_use]
    pub(crate) fn fast_self_test(backend: ComputeBackendPreference) -> Self {
        Self {
            backend,
            quality_mode: SolverQualityMode::ThresholdStop {
                target_slack_milli_db: 0,
                max_polish_iters: 1,
            },
            max_frames_per_stem: 6,
            coreset_frames_48k: CORESET_FP32_MIN_FRAMES_PER_STEM,
            run_live_null_test: false,
            holdout_frames_48k: 16_384,
            allow_diag_stop_after_l2: false,
            max_level_override: None,
            star_only_manifest: false,
        }
    }

    /// Resolves the highest generalization level (`1..=6`) to execute, honoring
    /// [`Self::max_level_override`], `DNAM_DIAG_MAX_LEVEL=1..6`, and `DNAM_DIAG_STOP_AFTER_L2=1`.
    #[must_use]
    pub(crate) fn effective_max_level(self) -> u8 {
        if let Some(ov) = self.max_level_override {
            return ov.clamp(1, 6);
        }
        if !self.allow_diag_stop_after_l2 {
            return 6;
        }
        if let Ok(raw) = std::env::var("DNAM_DIAG_MAX_LEVEL")
            && let Ok(parsed) = raw.trim().parse::<u8>()
        {
            return parsed.clamp(1, 6);
        }
        if std::env::var("DNAM_DIAG_STOP_AFTER_L2")
            .is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        {
            return 2;
        }
        6
    }

    fn into_training_options(
        self,
        topology_mode: dnam_capture::TopologyProbeMode,
    ) -> AdaptiveTrainingOptions {
        AdaptiveTrainingOptions {
            sample_rate_hz: 48_000,
            topology_mode,
            fixed_duration: false,
            prefer_mode_b: false,
            max_frames_per_stem: self.max_frames_per_stem,
            run_live_null_test: self.run_live_null_test,
            null_test_autopatch_threshold_db: -36.0,
            calb: None,
            use_spcm_tier1: false,
            coreset_frames_48k: self.coreset_frames_48k,
            quality_mode: self.quality_mode,
            backend_preference: self.backend,
        }
    }
}

/// Complete qualification report paired with the single canonical trained `.dnam-proj` v5.0 container.
#[derive(Clone, Debug)]
pub(crate) struct QualifyWithProjOutput {
    pub report: FixtureQualificationReport,
    pub proj_bytes: Vec<u8>,
}

/// Extracts `ReferencePivot` alignment parameters (`lag`, `ppm`, `invert_l`, `invert_r`) from `.dnam-proj`.
pub(crate) fn extract_star_alignment(proj_bytes: &[u8]) -> Result<StarAlignmentParams, DnamError> {
    let crypto = DefaultCryptoProvider::default();
    let proj_view = DnamProjView::from_bytes(proj_bytes, &crypto)?;
    let star_entry = proj_view
        .manifest
        .stems_registry
        .iter()
        .find(|s| s.enabled && s.is_reference_pivot)
        .ok_or_else(|| {
            DnamError::SchemaValidationError(
                "missing enabled ReferencePivot stem in manifest".into(),
            )
        })?;
    let star_stmc = verify_proj_stmc_capsule(
        proj_view
            .chunk_slice(ProjChunkKind::Stmc, star_entry.chunk_id)
            .ok_or_else(|| {
                DnamError::SchemaValidationError("missing ReferencePivot STMC chunk".into())
            })?,
    )?;
    let lag_samples = f64::from(star_stmc.fractional_lag_samples_f32);
    let invert_l = (star_stmc.flags & STMC_FLAG_WET_POLARITY_INVERTED) != 0;
    let invert_r = star_entry
        .user_metadata
        .get("wet_r_polarity_inverted")
        .and_then(serde_json::Value::as_bool)
        .unwrap_or(invert_l);
    let clock_drift_ppm = star_entry
        .user_metadata
        .get("clock_drift_ppm")
        .and_then(serde_json::Value::as_f64)
        .unwrap_or(0.0);
    Ok(StarAlignmentParams {
        lag_samples,
        clock_drift_ppm,
        invert_l,
        invert_r,
    })
}

pub(crate) fn align_live_response(
    out_1: &[f32],
    out_2: Option<&[f32]>,
    n_out: usize,
    align: StarAlignmentParams,
) -> Vec<Vec<f64>> {
    let mut channels = Vec::with_capacity(n_out.clamp(1, 2));
    let al_l = realign_fractional_kaiser64(
        out_1,
        align.lag_samples,
        align.clock_drift_ppm,
        align.invert_l,
    );
    channels.push(al_l.into_iter().map(f64::from).collect());
    if n_out >= 2 {
        let raw_r = out_2.unwrap_or(out_1);
        let al_r = realign_fractional_kaiser64(
            raw_r,
            align.lag_samples,
            align.clock_drift_ppm,
            align.invert_r,
        );
        channels.push(al_r.into_iter().map(f64::from).collect());
    }
    channels
}

/// Trailing zero-flush guard appended to live target stems before `realign_fractional_kaiser64`
/// (`32`-tap half-width Kaiser-64 sinc + safety margin) so `lag_samples`-delayed target frames
/// through `n - 1` are never zero-truncated at the end of the evaluation window (mirroring
/// `eval.rs::render_single_dnam_container`'s `+ lat` flush).
const KAISER64_TRAILING_FLUSH_GUARD_SAMPLES: usize = 64;

pub(crate) struct FlushedLiveStemSpec<'a> {
    pub stem_id: String,
    pub dry_l: &'a [f32],
    pub dry_r: Option<&'a [f32]>,
    pub control_values: &'a [f32],
    pub control_trajectories: Option<&'a [Vec<f32>]>,
    pub n_out: usize,
    pub align: StarAlignmentParams,
}

pub(crate) fn render_and_align_flushed_live_stem<T: DistillationTarget>(
    adapter: &mut T,
    spec: FlushedLiveStemSpec<'_>,
) -> Vec<Vec<f64>> {
    let n = spec.dry_l.len();
    let flush_pad =
        (spec.align.lag_samples.ceil().max(0.0) as usize) + KAISER64_TRAILING_FLUSH_GUARD_SAMPLES;
    let mut in_1 = Vec::with_capacity(n + flush_pad);
    in_1.extend_from_slice(spec.dry_l);
    in_1.resize(n + flush_pad, 0.0);
    let in_2 = spec.dry_r.map(|r| {
        let mut v = Vec::with_capacity(r.len() + flush_pad);
        v.extend_from_slice(r);
        v.resize(r.len() + flush_pad, 0.0);
        v
    });
    let padded_trajs = spec.control_trajectories.map(|trajs| {
        trajs
            .iter()
            .map(|tr| {
                let hold = tr.last().copied().unwrap_or(0.0);
                let mut v = Vec::with_capacity(tr.len() + flush_pad);
                v.extend_from_slice(tr);
                v.resize(tr.len() + flush_pad, hold);
                v
            })
            .collect::<Vec<Vec<f32>>>()
    });
    let live = adapter
        .render_stem(&StemStimulus {
            stem_id: spec.stem_id,
            sample_rate_hz: 48_000,
            in_1,
            in_2,
            in_3: None,
            in_4: None,
            control_values: spec.control_values.to_vec(),
            control_trajectories: padded_trajs,
            freeze_transition_window: None,
        })
        .expect("flushed live qualification stem render");
    let mut channels =
        align_live_response(&live.out_1, live.out_2.as_deref(), spec.n_out, spec.align);
    for ch in &mut channels {
        ch.truncate(n);
    }
    channels
}

/// Runs the unified 1-capture-per-chain SONA v5.0 6-level (`L1`–`L6`) qualification pipeline with
/// default `min_certified_tier = Tier::Lite`.
pub(crate) fn qualify_fixture_v5<M, F>(
    factory: F,
    config: QualifyConfig,
) -> FixtureQualificationReport
where
    M: BlackBoxModel,
    F: Fn() -> M,
{
    qualify_fixture_v5_with_proj(factory, config, ChainCertificationSpec::lite_default()).report
}

/// Runs the unified 1-capture-per-chain SONA v5.0 symmetric 6-level (`L1`–`L6`) qualification
/// pipeline under an explicit [`ChainCertificationSpec`] (enforcing `r[qual.tiers.stratification]`)
/// and returns both [`FixtureQualificationReport`] and the trained `.dnam-proj` v5.0 container.
pub(crate) fn qualify_fixture_v5_with_proj<M, F>(
    factory: F,
    config: QualifyConfig,
    spec: ChainCertificationSpec,
) -> QualifyWithProjOutput
where
    M: BlackBoxModel,
    F: Fn() -> M,
{
    let crypto = DefaultCryptoProvider::default();
    let model = factory();
    let meta = model.metadata();
    let fixture_id = meta.id.to_string();
    spec.validate_for_fixture(&fixture_id)
        .unwrap_or_else(|msg| panic!("{msg}"));

    let max_level = config.effective_max_level();
    let min_certified_tier = spec.min_certified_tier;
    let n_in = model.num_inputs().clamp(1, 2);
    let n_out = model.num_outputs().clamp(1, 2);
    let num_controls = if config.star_only_manifest {
        0
    } else {
        meta.controls.len() + meta.switches.len()
    };
    let topo = infer_topology_mode(&model);

    // ONE unified .dnam-proj v5.0 capture per chain (parametric when P > 0, fixed when P == 0).
    let manifest = if config.star_only_manifest {
        build_star_manifest_for_model(&model)
    } else {
        build_canonical_manifest_for_model(&model)
    };
    let mut adapter = FixtureDistillationAdapter::from_model(model);
    let opts = config.into_training_options(topo);
    let trained = train_adaptive_target(manifest, &mut adapter, &opts)
        .unwrap_or_else(|e| panic!("{fixture_id} unified train_adaptive_target failed: {e:?}"));

    let proj_view = DnamProjView::from_bytes(&trained.proj_bytes, &crypto).unwrap();
    let star_align = extract_star_alignment(&trained.proj_bytes).unwrap();
    let default_ctrls = default_origin_control_values(&proj_view.manifest);
    let star_entry = proj_view
        .manifest
        .stems_registry
        .iter()
        .find(|s| s.enabled && s.is_reference_pivot)
        .unwrap();
    let star_ctrls = parse_manifest_stem_controls(
        &proj_view.manifest,
        &star_entry.controls_meta,
        &default_ctrls,
    );
    let star_profiles = measure_empirical_repeatability_at_setting(
        &mut adapter,
        topo,
        &star_ctrls,
        (
            star_align.lag_samples,
            star_align.clock_drift_ppm,
            star_align.invert_l,
            star_align.invert_r,
        ),
    );
    let is_passive_l1 = star_profiles.iter().all(|p| !p.is_incoherent());

    // Per-container SONA v5.0 structural assertions (< 20 ms).
    let structural = verify_sona_v5_container_structural_invariants(
        &trained.proj_bytes,
        num_controls,
        n_out,
        &star_ctrls,
    );

    // L1 (0 Knobs Moved, In-Sample Active Reference Pivot `w*` from the single unified .dnam-proj).
    let inpc_view =
        verify_proj_inpc_capsule(proj_view.chunk_slice(ProjChunkKind::Inpc, 0).unwrap()).unwrap();
    let (inpc_l, inpc_r) = decode_proj_inpc_f32(&inpc_view);
    let stmc_view = verify_proj_stmc_capsule(
        proj_view
            .chunk_slice(ProjChunkKind::Stmc, star_entry.chunk_id)
            .unwrap(),
    )
    .unwrap();
    let (stmc_l, stmc_r) = decode_proj_stmc_f32(&stmc_view);
    let n_common = inpc_l.len().min(stmc_l.len());
    let dry_lr: Vec<[f32; 2]> = (0..n_common)
        .map(|i| [inpc_l[i], inpc_r.as_deref().map_or(inpc_l[i], |r| r[i])])
        .collect();
    let wet_lr: Vec<[f32; 2]> = (0..n_common)
        .map(|i| [stmc_l[i], stmc_r.as_deref().map_or(stmc_l[i], |r| r[i])])
        .collect();
    let n_eval_l1 = resolve_eval_active_len(&proj_view.manifest, &dry_lr, Some(&wet_lr), n_common);
    let warmup_l1 = canonical_eval_warmup(n_eval_l1);
    let mut l1_targets = vec![
        stmc_l[..n_eval_l1]
            .iter()
            .copied()
            .map(f64::from)
            .collect::<Vec<f64>>(),
    ];
    let mut l1_dry = vec![
        inpc_l[..n_eval_l1]
            .iter()
            .copied()
            .map(f64::from)
            .collect::<Vec<f64>>(),
    ];
    if n_out >= 2 {
        let r_sl = stmc_r.as_deref().unwrap_or(&stmc_l);
        l1_targets.push(r_sl[..n_eval_l1].iter().copied().map(f64::from).collect());
        let dry_r_sl = if n_in >= 2 {
            inpc_r.as_deref().unwrap_or(&inpc_l)
        } else {
            &inpc_l
        };
        l1_dry.push(
            dry_r_sl[..n_eval_l1]
                .iter()
                .copied()
                .map(f64::from)
                .collect(),
        );
    }
    let l1_render = render_dnam_tiers(
        &trained.proj_bytes,
        n_out,
        &inpc_l[..n_eval_l1],
        (n_in >= 2)
            .then(|| inpc_r.as_deref().map(|r| &r[..n_eval_l1]))
            .flatten(),
        &star_ctrls,
        warmup_l1,
        is_passive_l1,
    )
    .unwrap();
    let level1 = evaluate_tier_outputs_uatt_with_bridge(
        EvalMatrixConfig {
            level_name: "L1",
            min_certified_tier,
            is_holdout_eval: false,
            require_reference_ceilings: true,
            require_monotone: true,
            require_lufs_parity: true,
            sample_rate_hz: 48_000.0,
            warmup: warmup_l1,
            zero_dc_ok: l1_render.zero_dc_ok,
        },
        &l1_targets,
        Some(&l1_dry),
        &l1_render.models_by_channel,
        Some(&l1_render.full_master4x_by_channel),
        &star_profiles,
        &l1_render.lufs_by_channel,
    );
    log_level_summary(&fixture_id, &level1, "");

    // L2 (0 Knobs Moved, Out-of-Sample Unseen Holdout + -24..-36 dBFS Quiet Probe at ReferencePivot).
    let level2 = if max_level < 2 {
        LevelEvaluationReport::skipped("L2", min_certified_tier)
    } else {
        let (holdout_l, holdout_r) = build_unseen_holdout_excitation_48k(
            0x534F_4E41_5635_4C32,
            topo,
            config.holdout_frames_48k,
        );
        let warmup_l2 = canonical_eval_warmup(holdout_l.len());
        let l2_targets = render_and_align_flushed_live_stem(
            &mut adapter,
            FlushedLiveStemSpec {
                stem_id: "qualify_l2_holdout_and_quiet_probe".to_string(),
                dry_l: &holdout_l,
                dry_r: holdout_r.as_deref(),
                control_values: &star_ctrls,
                control_trajectories: None,
                n_out,
                align: star_align,
            },
        );
        let mut l2_dry = vec![
            holdout_l
                .iter()
                .copied()
                .map(f64::from)
                .collect::<Vec<f64>>(),
        ];
        if n_out >= 2 {
            let dry_r_sl = if n_in >= 2 {
                holdout_r.as_deref().unwrap_or(&holdout_l)
            } else {
                &holdout_l
            };
            l2_dry.push(dry_r_sl.iter().copied().map(f64::from).collect());
        }
        let l2_render = render_dnam_tiers(
            &trained.proj_bytes,
            n_out,
            &holdout_l,
            holdout_r.as_deref(),
            &star_ctrls,
            warmup_l2,
            false,
        )
        .unwrap();
        let mut l2_eval = evaluate_tier_outputs_uatt_with_bridge(
            EvalMatrixConfig {
                level_name: "L2",
                min_certified_tier,
                is_holdout_eval: true,
                require_reference_ceilings: true,
                require_monotone: true,
                require_lufs_parity: false,
                sample_rate_hz: 48_000.0,
                warmup: warmup_l2,
                zero_dc_ok: true,
            },
            &l2_targets,
            Some(&l2_dry),
            &l2_render.models_by_channel,
            Some(&l2_render.full_master4x_by_channel),
            &star_profiles,
            &l2_render.lufs_by_channel,
        );

        let q_range = quiet_probe_frame_range(holdout_l.len());
        if q_range.end > q_range.start + 64 {
            let min_idx = min_certified_tier as usize;
            for c in 0..n_out.clamp(1, 2) {
                let q_tgt = &l2_targets[c][q_range.clone()];
                let noise_rms = star_profiles
                    .get(c)
                    .map_or(0.0, |p| p.quiet_noise_rms.max(p.noise_rms));
                let exact_zero_tgt = q_tgt.iter().all(|&v| v == 0.0);
                for t_idx in min_idx..4 {
                    let q_mdl = &l2_render.models_by_channel[c][t_idx][q_range.clone()];
                    let (cls, q_ok) = classify_and_verify_quiet_or_muted_with_evidence(
                        q_tgt,
                        q_mdl,
                        Some(noise_rms),
                        exact_zero_tgt,
                    );
                    if !q_ok {
                        l2_eval.failure_reasons.push(format!(
                            "L2 {:?} ch{c}: -24..-36 dBFS quiet probe failed r[qual.eval.quiet-vs-muted] ({cls:?})",
                            ALL_TIERS[t_idx]
                        ));
                        l2_eval.passes = false;
                    }
                }
            }
        }
        log_level_summary(&fixture_id, &l2_eval, "");
        l2_eval
    };

    // L3..L6 (Symmetric 1-Knob -> >= 2-Knob In-Sample & Out-of-Sample Generalization, P >= 1).
    let (level3, level4, level5, level6) = if num_controls == 0 || max_level < 3 {
        (None, None, None, None)
    } else {
        let ultra_dnam = export_runtime_dnam(&trained.proj_bytes, Some(Tier::Ultra)).unwrap();
        let lite_stripped_dnam = strip_container_to_tier(&ultra_dnam, Tier::Lite).unwrap();
        let domain = AuditedControlDomain::from_proj_view(&proj_view);

        let (l3, l5) = evaluate_stored_l3_and_l5_stems(&InSampleStemsContext {
            fixture_id: &fixture_id,
            proj_bytes: &trained.proj_bytes,
            proj_view: &proj_view,
            lite_stripped_dnam: &lite_stripped_dnam,
            min_certified_tier,
            n_in,
            n_out,
            star_ctrls: &star_ctrls,
            star_profiles: &star_profiles,
            inpc_l: &inpc_l,
            inpc_r: inpc_r.as_deref(),
            star_stmc_l: &stmc_l,
            star_stmc_r: stmc_r.as_deref(),
            eval_l3: max_level >= 3,
            eval_l5: max_level >= 5,
        });

        let l4 = if max_level >= 4 {
            let l4_cases = build_l4_single_knob_cases(&domain, config.holdout_frames_48k);
            evaluate_out_of_sample_control_cases(
                &mut adapter,
                OutOfSampleLevelInput {
                    level_prefix: "L4",
                    seed_tag: 0x534F_4E41_5635_4C34,
                    check_zero_ulp_reset: true,
                    fixture_id: &fixture_id,
                    proj_bytes: &trained.proj_bytes,
                    ultra_dnam: &ultra_dnam,
                    lite_stripped_dnam: &lite_stripped_dnam,
                    min_certified_tier,
                    topo,
                    n_in,
                    n_out,
                    holdout_frames_48k: config.holdout_frames_48k,
                    star_align,
                    default_ctrls: &default_ctrls,
                    star_ctrls: &star_ctrls,
                    star_profiles: &star_profiles,
                    cases: &l4_cases,
                },
            )
        } else {
            None
        };

        let l6 = if max_level >= 6 && num_controls >= 2 {
            let l6_cases = build_l6_multi_knob_cases(&domain, config.holdout_frames_48k);
            evaluate_out_of_sample_control_cases(
                &mut adapter,
                OutOfSampleLevelInput {
                    level_prefix: "L6",
                    seed_tag: 0x534F_4E41_5635_4C36,
                    check_zero_ulp_reset: false,
                    fixture_id: &fixture_id,
                    proj_bytes: &trained.proj_bytes,
                    ultra_dnam: &ultra_dnam,
                    lite_stripped_dnam: &lite_stripped_dnam,
                    min_certified_tier,
                    topo,
                    n_in,
                    n_out,
                    holdout_frames_48k: config.holdout_frames_48k,
                    star_align,
                    default_ctrls: &default_ctrls,
                    star_ctrls: &star_ctrls,
                    star_profiles: &star_profiles,
                    cases: &l6_cases,
                },
            )
        } else {
            None
        };

        (l3, l4, l5, l6)
    };

    let opt_level_ok = |opt: &Option<Vec<ParametricCaseReport>>| -> bool {
        opt.as_ref()
            .is_none_or(|rows| rows.iter().all(|r| r.eval.passes))
    };
    let overall_pass = structural.passes
        && level1.passes
        && level2.passes
        && opt_level_ok(&level3)
        && opt_level_ok(&level4)
        && opt_level_ok(&level5)
        && opt_level_ok(&level6);

    QualifyWithProjOutput {
        report: FixtureQualificationReport {
            fixture_id,
            num_controls,
            min_certified_tier,
            backend: config.backend,
            max_evaluated_level: max_level,
            structural,
            level1,
            level2,
            level3,
            level4,
            level5,
            level6,
            overall_pass,
        },
        proj_bytes: trained.proj_bytes,
    }
}
