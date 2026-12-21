#![forbid(unsafe_code)]
#![warn(missing_docs, missing_debug_implementations)]
//! Mode 1 Closed-Loop Streaming Distillation (`train_adaptive_target`), Signal-Measured
//! Endpoint Probing (`REQ-1.6`), and Freeze-Transition Capture (`stimulus::pipeline`).
//!
//! Canonical References:
//! - `docs/specs/training/capture_and_alignment.md`
//!   (`ref[train.capture.excitation.codesigned]`, `ref[train.capture.planner.schedule]`,
//!   `ref[train.capture.planner.freeze-transition]`, `ref[train.capture.invariants]`)
//! - `docs/specs/training/iterative_resume_and_caching.md` (`ref[train.cache.proj-vault]`)

mod causal_probe;
pub(crate) mod fullband;
pub(crate) mod hub_free_plan;
pub mod schoukens;
mod stems;
mod sweeps;
pub mod thermal_conditioning;

pub use causal_probe::{
    build_v3_causal_probe_excitation, estimate_v3_causal_deadtime_and_polarity,
};
pub use fullband::{StudioPrecheckReport, evaluate_studio_active_signal_precheck_400ms};
pub use hub_free_plan::{
    PlannedStationaryStem, WAVE_A_ERB_BANDS, WAVE_A_FOLDED_KNOTS, WaveAVFoldProfile,
    extract_wave_a_vfold_profile_from_stem, plan_gray_code_minimum_turn_walk,
    select_pafa_closed_loop_wave_b_probes,
};
pub use thermal_conditioning::{
    HIGH_MEMORY_PRESOAK_FRAMES_48K, HIGH_MEMORY_RECOVERY_THRESHOLD_S, THERMAL_PILOT_INTERVAL_STEMS,
    THERMAL_PILOT_SAMPLES_48K, ThermalPilotMeasurement, detrend_audio_thermal_drift,
    detrend_vault_specs_with_thermal_pilots, measure_thermal_pilot_drift,
    needs_high_memory_presoak, synthesize_high_memory_presoak_250ms_48k,
    synthesize_thermal_pilot_150ms_48k,
};

use std::collections::BTreeSet;

use dnam_engine::schema::DnamError;

use crate::proj::bundle::{
    ProjChunkInput, build_dnam_proj_container_with_dnam_bin, export_runtime_dnam,
};
use crate::proj::capsules::CalbChunk64B;
use crate::proj::directory::ProjChunkKind;
use crate::proj::schema::{CalibrationSummary, DnamProjManifest};
use crate::proj::vault::{
    initialize_backbone_dnam_bin_if_needed, solve_captures_batch_with_progress,
};
use crate::solver::{
    ComputeBackendPreference, SolverOptions, SolverQualityMode, TrainerProgressHandle,
    TrainingPhase, TrainingStatus,
};
use crate::targets::DistillationTarget;

use super::StimulusConfig;
use super::fft::{
    ADAPTIVE_FRAME_SAMPLES, ADC_PEAK_GOVERNOR_FS, PEDESTAL_BIN_MONO, build_disjoint_comb_schedule,
    synthesize_cyclic_comb_frame,
};
use super::laws::TopologyProbeMode;
pub use super::null_test::{LiveNullTestReport, run_live_null_test_and_autopatch};
use super::safeguards::CaptureWarning;
use super::sealing::SharedStemAlignment;
use super::waveforms::deterministic_seed_256;
use crate::CORESET_FP32_CANONICAL_25S_FRAMES;
use stems::run_single_closed_loop_stem;
use sweeps::{
    SweepCaptureContext, capture_hadamard_diagonal_stems, capture_range_and_switch_stems,
};

/// Options controlling Mode-1 closed-loop adaptive capture and distillation (`train_adaptive_target`).
#[derive(Debug, Clone)]
pub struct AdaptiveTrainingOptions {
    /// Sample rate in Hz (`48_000` canonical; `8_000..=384_000` supported).
    pub sample_rate_hz: u32,
    /// Multi-port / multi-channel probe topology.
    pub topology_mode: TopologyProbeMode,
    /// `--fixed-duration`: disables 4-Gate Cramér-Rao early stopping when `true`.
    pub fixed_duration: bool,
    /// `"Prefer Stationary Stops (Mode B)"` override toggle (`r[train.capture.control-sweeps]`).
    pub prefer_mode_b: bool,
    /// Maximum `96 ms` frames per stem (`default = 16`).
    pub max_frames_per_stem: usize,
    /// Automatically execute the `1.0s` Live Null-Test & `< 5 ms` Auto-Patch at capture end.
    pub run_live_null_test: bool,
    /// Null-test `PhaseLock_dB` threshold in dB above which the `< 5 ms` sufficient-statistic auto-patch runs.
    pub null_test_autopatch_threshold_db: f32,
    /// Optional Phase-0 `CALB` loopback calibration chunk to embed in `.dnam-proj`.
    pub calb: Option<CalbChunk64B>,
    /// Capture full Tier-1 `9.0 s` (`432,000`-frame) `SPCM` on `ReferencePivot` ahead of compaction (`default = false`).
    pub use_spcm_tier1: bool,
    /// Condensed coreset frame length (`96_000..=120_000`, `% 16 == 0`; `default = 120_000` / `2.5 s`).
    pub coreset_frames_48k: usize,
    /// Convergence vs. early-threshold stopping policy for `Stage B` / `Stage IV`.
    pub quality_mode: SolverQualityMode,
    /// Compute backend preference (`Auto`, `Cpu`, or fail-closed `Wgpu`) for `Stage B`.
    pub backend_preference: ComputeBackendPreference,
}

impl Default for AdaptiveTrainingOptions {
    fn default() -> Self {
        Self {
            sample_rate_hz: 48_000,
            topology_mode: TopologyProbeMode::Mono1To1,
            fixed_duration: false,
            prefer_mode_b: false,
            max_frames_per_stem: 16,
            run_live_null_test: true,
            null_test_autopatch_threshold_db: -36.0,
            calb: None,
            use_spcm_tier1: false,
            coreset_frames_48k: CORESET_FP32_CANONICAL_25S_FRAMES,
            quality_mode: SolverQualityMode::BestUntilDiminishingReturns,
            backend_preference: ComputeBackendPreference::Auto,
        }
    }
}

/// Complete output of [`train_adaptive_target`].
#[derive(Debug, Clone)]
pub struct AdaptiveTrainingReport {
    /// Validated single-file `.dnam-proj` (`DNPJ`) container bytes.
    pub proj_bytes: Vec<u8>,
    /// Exported runtime `.dnam` (`v2.0`) container bytes.
    pub runtime_dnam_bytes: Vec<u8>,
    /// Accumulated non-blocking hardware safeguard warnings across all stems.
    pub warnings: Vec<CaptureWarning>,
    /// Optional `1.0s` Live Null-Test & `< 5 ms` Auto-Patch report.
    pub null_test: Option<LiveNullTestReport>,
    /// Total stems sealed into the `.dnam-proj` vault.
    pub stem_count: usize,
    /// Number of Hadamard cross-term diagonal sweeps executed (`<= 2` orthogonal diagonals).
    pub hadamard_diagonals_run: usize,
    /// Number of decoupled Hadamard diagonals skipped via `Law 4D` commutator pruning.
    pub hadamard_diagonals_pruned: usize,
}

/// Mode 1 (Streaming Closed-Loop): Drives `target` frame-by-frame via [`AdaptiveStimulusController`],
/// sealing `INPC`, `STMC`, `STAT`, and `WGHT` into a single-file `.dnam-proj` container and
/// optionally executing [`run_live_null_test_and_autopatch`].
pub fn train_adaptive_target(
    manifest: DnamProjManifest,
    target: &mut dyn DistillationTarget,
    options: &AdaptiveTrainingOptions,
) -> Result<AdaptiveTrainingReport, DnamError> {
    train_adaptive_target_with_progress(
        manifest,
        target,
        options,
        &TrainerProgressHandle::default(),
    )
}

/// Variant of [`train_adaptive_target`] emitting coarse capture & solver milestones into
/// [`TrainerProgressHandle`].
pub fn train_adaptive_target_with_progress(
    mut manifest: DnamProjManifest,
    target: &mut dyn DistillationTarget,
    options: &AdaptiveTrainingOptions,
    progress: &TrainerProgressHandle,
) -> Result<AdaptiveTrainingReport, DnamError> {
    if !(8_000..=384_000).contains(&options.sample_rate_hz) {
        return Err(DnamError::InvalidSampleRate(options.sample_rate_hz));
    }
    manifest.stems_registry.clear();
    let mut init_chunks = Vec::new();
    let loopback_inverse = manifest
        .calibration_summary
        .as_ref()
        .and_then(|c| c.loopback_inverse);
    if let Some(calb) = options.calb {
        init_chunks.push(ProjChunkInput {
            kind: ProjChunkKind::Calb,
            chunk_id: 0,
            payload: calb.to_bytes().to_vec(),
        });
        if manifest.calibration_summary.is_none() {
            manifest.calibration_summary = Some(CalibrationSummary {
                loopback_lag_samples: calb.loopback_lag_samples,
                signed_gain: calb.signed_gain,
                polarity_inverted: calb.polarity_inverted,
                input_reference_dbfs: calb.input_reference_dbfs,
                noise_floor_dbfs: calb.noise_floor_dbfs,
                loopback_inverse: None,
            });
        }
    }
    let seeded_dbin = initialize_backbone_dnam_bin_if_needed(None)?;
    let mut proj_bytes =
        build_dnam_proj_container_with_dnam_bin(&mut manifest, &init_chunks, &seeded_dbin)?;

    let seed_256 = deterministic_seed_256(0xACE5_2026_0001);
    let noise_floor_dbfs = options.calb.map_or(-100.0, |c| c.noise_floor_dbfs);
    let mut all_warnings = Vec::new();

    let empty_mask = BTreeSet::new();
    let probe_sched =
        build_disjoint_comb_schedule(48_000, false, Some(PEDESTAL_BIN_MONO), &empty_mask, &[]);
    let probe_amps: Vec<(usize, f64)> =
        probe_sched.carrier_bins.iter().map(|&b| (b, 1.0)).collect();
    let probe_comb = synthesize_cyclic_comb_frame(
        &probe_amps,
        Some(PEDESTAL_BIN_MONO),
        0.05,
        0.16,
        ADC_PEAK_GOVERNOR_FS,
        &[0.0; 64],
    );
    let mut probe_dry_l_48k = probe_comb.samples;
    probe_dry_l_48k.resize(10 * ADAPTIVE_FRAME_SAMPLES, 0.0);

    // 0. Active Alignment Probe Cascade selecting max-observability Reference Pivot `w*` immune
    //    to muted `-inf dBFS` or dry-bypassed defaults (`ref[train.capture.alignment.multi-regime]`).
    let pivot_probe = fullband::run_active_alignment_probe_cascade(
        target,
        &manifest,
        options.sample_rate_hz,
        options.topology_mode,
        &probe_dry_l_48k,
    )?;
    let base_ctrls = pivot_probe.pivot_ctrls;
    let star_meta = pivot_probe.pivot_meta;
    let star_probe_wet_l = pivot_probe.probe_wet_l;
    let star_probe_wet_r = pivot_probe.probe_wet_r;

    let is_stereo_out = manifest.base.io_config.output_mode != "mono";
    let hub_plan = hub_free_plan::build_hub_free_capture_plan(
        &manifest,
        &base_ctrls,
        is_stereo_out,
        options.coreset_frames_48k,
    );

    // 1. Capture active Reference Pivot `w*` (`STMC_FLAG_REFERENCE_PIVOT`)
    progress.emit_phase(TrainingStatus::Running, TrainingPhase::Capture, 20);
    let use_fullband = options.max_frames_per_stem >= 6;
    let (
        full_dry_pair,
        full_dry_aux,
        inpc_bytes,
        star_spec,
        star_tilt,
        shared_align_stereo,
        shared_align,
        rep_profiles,
    ) = if use_fullband {
        let star_cap = fullband::capture_fullband_reference_pivot_schoukens(
            target,
            fullband::ReferencePivotCaptureRequest {
                sample_rate_hz: options.sample_rate_hz,
                topology_mode: options.topology_mode,
                seed_256: &seed_256,
                carrier_bins: &probe_sched.carrier_bins,
                valid_frames: options.max_frames_per_stem.max(6),
                base_ctrls: &base_ctrls,
                star_meta,
                probe_comb_dry_l: &probe_dry_l_48k,
                probe_comb_wet_l: &star_probe_wet_l,
                probe_comb_wet_r: star_probe_wet_r.as_deref(),
                use_spcm_tier1: options.use_spcm_tier1,
                coreset_frames_48k: hub_plan.recommended_coreset_frames_48k,
                calb_noise_floor_dbfs: noise_floor_dbfs,
                loopback_inverse: loopback_inverse.as_ref(),
            },
        )?;
        let sa = star_cap.shared_align_stereo;
        (
            Some((star_cap.dry_l_48k, star_cap.dry_r_48k)),
            star_cap.aux_in_3_48k,
            star_cap.inpc_bytes,
            star_cap.star_spec,
            star_cap.star_tilt,
            sa,
            Some((sa.lag_samples, sa.invert_l)),
            star_cap.rep_profiles,
        )
    } else {
        let star_cfg = StimulusConfig {
            stem_id: "reference_pivot".to_string(),
            sample_rate_hz: options.sample_rate_hz,
            topology_mode: options.topology_mode,
            control_values: base_ctrls.clone(),
            sweep_end_control_values: None,
            active_control_id: 0,
            is_master_volume_sweep: false,
            fixed_duration: options.fixed_duration,
            max_frames: options.max_frames_per_stem.max(6),
            max_tail_frames: 3,
            noise_floor_dbfs,
            seed_256,
        };
        let (bytes, spec, warns, tilt, star_lag, star_pol) = run_single_closed_loop_stem(
            target,
            star_cfg,
            true,
            star_meta,
            None,
            Some((
                &probe_dry_l_48k,
                &star_probe_wet_l,
                star_probe_wet_r.as_deref(),
                &probe_sched.carrier_bins,
            )),
        )?;
        all_warnings.extend(warns);
        (
            None,
            None,
            bytes,
            spec,
            tilt,
            SharedStemAlignment {
                lag_samples: star_lag,
                clock_drift_ppm: 0.0,
                invert_l: star_pol,
                invert_r: star_pol,
            },
            Some((star_lag, star_pol)),
            None,
        )
    };
    let mut captured_specs = vec![star_spec];

    let presoak_buf = (use_fullband
        && thermal_conditioning::needs_high_memory_presoak(
            captured_specs[0].extracted_physics.as_ref(),
            &captured_specs[0].user_metadata,
        ))
    .then(thermal_conditioning::synthesize_high_memory_presoak_250ms_48k);
    let mut thermal_pilots = if use_fullband
        && hub_plan.total_planned_stems() >= thermal_conditioning::THERMAL_PILOT_INTERVAL_STEMS
    {
        Some(thermal_conditioning::PeriodicThermalPilotSession::start(
            target,
            options.sample_rate_hz,
            options.topology_mode,
            &base_ctrls,
            fullband::latency_tail_pad_48k(shared_align_stereo.lag_samples),
        )?)
    } else {
        None
    };
    let mut stem_counter = captured_specs.len();

    // 2. Capture 1D Range sweeps/stops & Switch options + Law 4D Hadamard diagonals via `sweeps`.
    let sweep_ctx = SweepCaptureContext {
        manifest: &manifest,
        options,
        base_ctrls: &base_ctrls,
        seed_256: &seed_256,
        probe_sched: &probe_sched,
        probe_dry_l_48k: &probe_dry_l_48k,
        star_probe_wet_l: &star_probe_wet_l,
        full_dry_pair: &full_dry_pair,
        full_dry_aux: &full_dry_aux,
        shared_align_stereo,
        shared_align,
        star_tilt,
        noise_floor_dbfs,
        loopback_inverse: loopback_inverse.as_ref(),
        presoak_48k: presoak_buf.as_deref(),
    };
    let sweep_out = capture_range_and_switch_stems(
        target,
        &sweep_ctx,
        thermal_pilots.as_mut(),
        &mut stem_counter,
    )?;
    all_warnings.extend(sweep_out.warnings);
    captured_specs.extend(sweep_out.specs);

    let (had_specs, had_warns, hadamard_run, pruned_count) = capture_hadamard_diagonal_stems(
        target,
        &sweep_ctx,
        &sweep_out.active_range_indices,
        &sweep_out.shape_spread_by_ctrl,
        &sweep_out.wave_a_profiles,
        thermal_pilots.as_mut(),
        &mut stem_counter,
    )?;
    all_warnings.extend(had_warns);
    captured_specs.extend(had_specs);

    if let Some(session) = thermal_pilots {
        let _ = session.finish_and_detrend(target, &mut captured_specs)?;
    }

    let stem_count = captured_specs.len();
    progress.emit_phase(TrainingStatus::Running, TrainingPhase::Capture, 380);
    proj_bytes = solve_captures_batch_with_progress(
        &proj_bytes,
        captured_specs,
        Some(&inpc_bytes),
        SolverOptions {
            quality_mode: options.quality_mode,
            backend_preference: options.backend_preference,
            rep_profiles,
            ..SolverOptions::default()
        },
        &progress.subrange(400, if options.run_live_null_test { 920 } else { 980 }),
    )?;

    let mut runtime_dnam_bytes = export_runtime_dnam(&proj_bytes, None)?;
    let null_test = if options.run_live_null_test {
        progress.emit_phase(TrainingStatus::Running, TrainingPhase::LiveNullTest, 940);
        let (updated_proj, updated_dnam, report) = run_live_null_test_and_autopatch(
            &proj_bytes,
            target,
            options.null_test_autopatch_threshold_db,
        )?;
        proj_bytes = updated_proj;
        runtime_dnam_bytes = updated_dnam;
        Some(report)
    } else {
        None
    };
    progress.emit_phase(TrainingStatus::Completed, TrainingPhase::Completed, 1_000);

    Ok(AdaptiveTrainingReport {
        proj_bytes,
        runtime_dnam_bytes,
        warnings: all_warnings,
        null_test,
        stem_count,
        hadamard_diagonals_run: hadamard_run,
        hadamard_diagonals_pruned: pruned_count,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::targets::{StemResponse, StemStimulus};
    use std::collections::BTreeMap;

    struct DummyTarget;
    impl DistillationTarget for DummyTarget {
        fn reset_state(&mut self) {}
        fn render_stem(&mut self, s: &StemStimulus) -> Result<StemResponse, DnamError> {
            Ok(StemResponse {
                stem_id: s.stem_id.clone(),
                sample_rate_hz: s.sample_rate_hz,
                out_1: s.in_1.iter().map(|&x| 0.8 * x).collect(),
                out_2: None,
                out_3: None,
                out_4: None,
                internal_nodes: BTreeMap::new(),
            })
        }
        fn render_frame(
            &mut self,
            f: &crate::targets::StimulusFrame,
        ) -> Result<StemResponse, DnamError> {
            Ok(StemResponse {
                stem_id: format!("frame_{}", f.frame_index),
                sample_rate_hz: f.sample_rate_hz,
                out_1: f.in_1.iter().map(|&x| 0.8 * x).collect(),
                out_2: None,
                out_3: None,
                out_4: None,
                internal_nodes: BTreeMap::new(),
            })
        }
    }

    #[test]
    fn test_train_adaptive_target_rejects_invalid_sample_rate_and_runs_closed_loop_calb() {
        let mut target = DummyTarget;
        let bad = AdaptiveTrainingOptions {
            sample_rate_hz: 4_000,
            ..Default::default()
        };
        assert!(matches!(
            train_adaptive_target(DnamProjManifest::default_reference(), &mut target, &bad),
            Err(DnamError::InvalidSampleRate(4_000))
        ));

        let calb = CalbChunk64B {
            sample_rate_device_hz: 48_000,
            bit_depth_code: 4,
            polarity_inverted: false,
            loopback_lag_samples: 0.0,
            signed_gain: 1.0,
            input_reference_dbfs: -18.0,
            noise_floor_dbfs: -100.0,
        };
        let opts = AdaptiveTrainingOptions {
            max_frames_per_stem: 2,
            run_live_null_test: false,
            calb: Some(calb),
            quality_mode: SolverQualityMode::ThresholdStop {
                target_slack_milli_db: 0,
                max_polish_iters: 1,
            },
            backend_preference: ComputeBackendPreference::Cpu,
            ..Default::default()
        };
        let rep = train_adaptive_target(DnamProjManifest::default_reference(), &mut target, &opts)
            .unwrap();
        assert_eq!(rep.stem_count, 1);
        assert!(rep.null_test.is_none());
        assert!(!rep.runtime_dnam_bytes.is_empty());
    }

    fn run_parametric_drive_capture_fixture(
        full_convergence: bool,
    ) -> (
        f64,
        f64,
        bool,
        dnam_train::perceptual::UattFastCertMetrics,
        dnam_train::perceptual::UattFastCertMetrics,
    ) {
        use crate::proj::bundle::DnamProjView;
        use crate::proj::capsules::{verify_proj_inpc_capsule, verify_proj_stmc_capsule};
        use dnam_engine::container::extract_dnam_bin;
        use dnam_engine::provenance::DefaultCryptoProvider;
        use dnam_engine::schema::ControlSchemaDef;

        struct SynthDriveTarget;
        impl DistillationTarget for SynthDriveTarget {
            fn reset_state(&mut self) {}
            fn render_stem(&mut self, s: &StemStimulus) -> Result<StemResponse, DnamError> {
                let mut os = crate::test_utils::TestOversampler4x::default();
                let mut lp = 0.0_f64;
                let mut out = Vec::with_capacity(s.in_1.len());
                for (i, &x) in s.in_1.iter().enumerate() {
                    let u0 = s
                        .control_trajectories
                        .as_ref()
                        .and_then(|t| t.first())
                        .and_then(|v| v.get(i).copied())
                        .unwrap_or_else(|| s.control_values.first().copied().unwrap_or(0.0));
                    let sw = s
                        .control_trajectories
                        .as_ref()
                        .and_then(|t| t.get(1))
                        .and_then(|v| v.get(i).copied())
                        .unwrap_or_else(|| s.control_values.get(1).copied().unwrap_or(0.0));
                    let gain = 0.65 + 0.25 * f64::from(u0.clamp(-1.0, 1.0));
                    let [nl, _] = os.process_frame_4x(f64::from(x), 0.0, |_sub, u, _| {
                        let g = gain * u;
                        [g - 0.04 * g * g * g, 0.0]
                    });
                    let pole = if sw.round() as u8 == 1 { 0.45 } else { 0.0 };
                    lp = (1.0 - pole) * nl + pole * lp;
                    out.push(lp as f32);
                }
                Ok(StemResponse {
                    stem_id: s.stem_id.clone(),
                    sample_rate_hz: s.sample_rate_hz,
                    out_1: out,
                    out_2: None,
                    out_3: None,
                    out_4: None,
                    internal_nodes: BTreeMap::new(),
                })
            }
            fn render_frame(
                &mut self,
                f: &crate::targets::StimulusFrame,
            ) -> Result<StemResponse, DnamError> {
                self.render_stem(&StemStimulus {
                    stem_id: format!("frame_{}", f.frame_index),
                    sample_rate_hz: f.sample_rate_hz,
                    in_1: f.in_1.clone(),
                    in_2: None,
                    in_3: None,
                    in_4: None,
                    control_values: f.control_values.clone(),
                    control_trajectories: None,
                    freeze_transition_window: None,
                })
            }
        }

        let mut manifest = DnamProjManifest::default_reference();
        manifest.base.io_config.inputs = 1;
        manifest.base.io_config.output_mode = "mono".to_string();
        let ctrl_def: ControlSchemaDef = serde_json::from_value(serde_json::json!({
            "id": "level_tilt",
            "name": "Level Tilt",
            "type": "range",
            "lobatto_degree": 3,
            "declared_range": [-1.0, 1.0],
            "safe_clamped_range": [-1.0, 1.0],
            "default": 0.0
        }))
        .unwrap();
        let sw_def: ControlSchemaDef = serde_json::from_value(serde_json::json!({
            "id": "voicing",
            "name": "Voicing",
            "type": "switch",
            "declared_options": ["Flat", "Warm"],
            "active_options": ["Flat", "Warm"],
            "default": "Flat"
        }))
        .unwrap();
        manifest.base.controls_schema = vec![ctrl_def, sw_def];

        let mut target = SynthDriveTarget;
        let opts = AdaptiveTrainingOptions {
            max_frames_per_stem: 6,
            coreset_frames_48k: crate::CORESET_FP32_MIN_FRAMES_PER_STEM,
            prefer_mode_b: !full_convergence,
            run_live_null_test: false,
            quality_mode: SolverQualityMode::ThresholdStop {
                target_slack_milli_db: 0,
                max_polish_iters: usize::from(full_convergence),
            },
            backend_preference: ComputeBackendPreference::Cpu,
            ..Default::default()
        };
        let rep = train_adaptive_target(manifest, &mut target, &opts).unwrap();
        let crypto = DefaultCryptoProvider::default();
        let view = DnamProjView::from_bytes(&rep.proj_bytes, &crypto).unwrap();
        let star = view
            .manifest
            .stems_registry
            .iter()
            .find(|s| s.enabled && s.is_reference_pivot)
            .unwrap();
        let stmc_bytes = view
            .chunk_slice(ProjChunkKind::Stmc, star.chunk_id)
            .unwrap();
        let cap = verify_proj_stmc_capsule(stmc_bytes).unwrap();
        let lag = f64::from(cap.fractional_lag_samples_f32);
        let ppm = star
            .user_metadata
            .get("clock_drift_ppm")
            .and_then(serde_json::Value::as_f64)
            .unwrap_or(0.0);
        let (wet_star, _) = crate::proj::capsules::decode_proj_stmc_f32(&cap);
        let mut stmc_map = BTreeMap::new();
        for stem in &view.manifest.stems_registry {
            if let Some(b) = view.chunk_slice(ProjChunkKind::Stmc, stem.chunk_id) {
                stmc_map.insert(stem.chunk_id, b.to_vec());
            }
        }
        let dbin = extract_dnam_bin(&rep.runtime_dnam_bytes).unwrap();
        let dec = dnam_train::decode_dnam_bin_to_v5_model(dbin).unwrap();
        let has_active_readout = dec.strips[0].w_ro_lr[0].iter().any(|&v| v.abs() > 1e-4);
        let inpc_id = view
            .directory
            .iter()
            .find(|e| e.kind() == Ok(ProjChunkKind::Inpc))
            .map(|e| e.chunk_id)
            .unwrap_or(0);
        let inpc = view.chunk_slice(ProjChunkKind::Inpc, inpc_id).unwrap();
        let inpc_cap = verify_proj_inpc_capsule(inpc).unwrap();
        let (inpc_l, _) = crate::proj::capsules::decode_proj_inpc_f32(&inpc_cap);
        let n_eval_full = inpc_l.len().min(wet_star.len());
        let n_eval = if full_convergence {
            n_eval_full
        } else {
            n_eval_full.min(8_192)
        };
        let dry_f64: Vec<f64> = inpc_l[..n_eval].iter().copied().map(f64::from).collect();
        let wet_f64: Vec<f64> = wet_star[..n_eval].iter().copied().map(f64::from).collect();
        let dbin_view = dnam_vm::bin::DnamBinView::parse(dbin).unwrap();
        let mut vm = dnam_vm::SonaVm::<dnam_vm::math::DefaultMathBackend>::from_view_owned(
            &dbin_view,
            dnam_vm::Tier::Ultra,
            48_000.0,
            true,
        )
        .unwrap();
        let def_ctrls = crate::solver::default_origin_control_values(&view.manifest);
        let star_ctrls = crate::solver::stage_c_knobs::parse_stem_control_values(
            &view.manifest,
            &star.controls_meta,
            &def_ctrls,
        );
        let star_pairs: Vec<(usize, f32)> = star_ctrls.iter().copied().enumerate().collect();
        vm.reset_and_set_controls_immediate(&star_pairs).unwrap();
        let vm_lat = vm.get_latency_samples();
        let mut pad = inpc_l[..n_eval].to_vec();
        pad.resize(n_eval + vm_lat, 0.0);
        let (mut ol, mut or) = (
            vec![0.0_f32; n_eval + vm_lat],
            vec![0.0_f32; n_eval + vm_lat],
        );
        vm.process_block(&pad, &pad, &mut ol, &mut or).unwrap();
        let pred_f64: Vec<f64> = ol[vm_lat..vm_lat + n_eval]
            .iter()
            .copied()
            .map(f64::from)
            .collect();
        let w = crate::solver::canonical_eval_warmup(n_eval);
        let mut cache = dnam_train::perceptual::UattCertTargetCache::new(
            &dry_f64[w..],
            &wet_f64[w..],
            &wet_f64[w..],
            48_000.0,
            0.0,
        )
        .unwrap();
        let sum_u = cache
            .eval_fast_cert_cached(&pred_f64[w..], &pred_f64[w..])
            .unwrap();
        // Evaluate Stage C with fast_mode = false on Mono1To1 dry_lr ([x, x]) so point_gn runs
        // full 32 iters (stationary Mode-B stops keep default test < 20 s; full 96k MODE_A_SWEEP is #[ignore]).
        let mut dbin_sc = dbin.to_vec();
        crate::solver::stage_c_knobs::clear_dnam_bin_control_bus_state(&mut dbin_sc).unwrap();
        let inpc_lr: Vec<[f32; 2]> = inpc_l.iter().map(|&x| [x, x]).collect();
        let _sc_out = crate::solver::stage_c_knobs::solve_stage_c_knobs_with_options(
            &view.manifest,
            &mut dbin_sc,
            &stmc_map,
            &inpc_lr,
            crate::solver::stage_c_knobs::StageCKnobsOptions {
                active_frames_hint: if full_convergence { 0 } else { 2_048 },
                fast_mode: false,
                ..Default::default()
            },
        )
        .unwrap();
        let mut vm_sc = dnam_vm::SonaVm::<dnam_vm::math::DefaultMathBackend>::open_dnam_bin_owned(
            &dbin_sc,
            dnam_vm::Tier::Ultra,
            48_000.0,
        )
        .unwrap();
        vm_sc
            .reset_and_set_controls_immediate(&[(0, 0.0), (1, 1.0)])
            .unwrap();
        let sw_dry_f32: Vec<f32> = inpc_l[..n_eval.min(16_384)].to_vec();
        let mut sw_os = crate::test_utils::TestOversampler4x::default();
        let mut sw_lp = 0.0_f64;
        let sw_tgt: Vec<f64> = sw_dry_f32
            .iter()
            .map(|&x| {
                let [nl, _] = sw_os.process_frame_4x(f64::from(x), 0.0, |_sub, u, _| {
                    let g = 0.65 * u;
                    [g - 0.04 * g * g * g, 0.0]
                });
                sw_lp = 0.55 * nl + 0.45 * sw_lp;
                sw_lp
            })
            .collect();
        let eng_lat = vm_sc.get_latency_samples();
        let mut sw_pad = sw_dry_f32.clone();
        sw_pad.resize(sw_dry_f32.len() + eng_lat, 0.0);
        let (mut sw_ol, mut sw_or) = (vec![0.0_f32; sw_pad.len()], vec![0.0_f32; sw_pad.len()]);
        vm_sc
            .process_block(&sw_pad, &sw_pad, &mut sw_ol, &mut sw_or)
            .unwrap();
        let sw_pred: Vec<f64> = sw_ol[eng_lat..eng_lat + sw_dry_f32.len()]
            .iter()
            .copied()
            .map(f64::from)
            .collect();
        let sw_dry_f64: Vec<f64> = sw_dry_f32.iter().copied().map(f64::from).collect();
        let sw_w = crate::solver::canonical_eval_warmup(sw_dry_f64.len());
        let mut sw_cache = dnam_train::perceptual::UattCertTargetCache::new(
            &sw_dry_f64[sw_w..],
            &sw_tgt[sw_w..],
            &sw_tgt[sw_w..],
            48_000.0,
            0.0,
        )
        .unwrap();
        let sum_sw = sw_cache
            .eval_fast_cert_cached(&sw_pred[sw_w..], &sw_pred[sw_w..])
            .unwrap();
        (lag, ppm, has_active_readout, sum_u, sum_sw)
    }

    #[test]
    fn test_train_adaptive_target_parametric_drive_and_voicing_switch_lpf_convergence() {
        let (lag, ppm, has_active_readout, sum_u, sum_sw) =
            run_parametric_drive_capture_fixture(false);
        assert!(
            lag.abs() < 0.25
                && ppm.abs() < 0.5
                && has_active_readout
                && sum_u.phase_lock_db < -20.0
                && sum_u.tone_ltas_db < 1.5
                && sum_sw.phase_lock_db < -16.0
                && sum_sw.tone_ltas_db < 2.0,
            "parametric capture diagnostic: lag={lag}, ppm={ppm}, sum_u={sum_u:?}, sum_sw={sum_sw:?}",
        );
    }

    #[test]
    #[ignore = "full-span 96k MODE_A_SWEEP Stage C convergence check; run via cargo test -p dnam-capture --lib -- --ignored"]
    fn test_train_adaptive_target_parametric_drive_and_voicing_switch_lpf_full_convergence() {
        let (lag, ppm, has_active_readout, sum_u, sum_sw) =
            run_parametric_drive_capture_fixture(true);
        assert!(
            lag.abs() < 0.25
                && ppm.abs() < 0.5
                && has_active_readout
                && sum_u.phase_lock_db < -20.0
                && sum_u.tone_ltas_db < 1.5
                && sum_sw.phase_lock_db < -16.0
                && sum_sw.tone_ltas_db < 2.0,
            "full parametric capture diagnostic: lag={lag}, ppm={ppm}, sum_u={sum_u:?}, sum_sw={sum_sw:?}",
        );
    }
}
