#![forbid(unsafe_code)]
//! Fast synthetic self-tests for the SONA v5.0 unified 1-capture symmetric 6-level (`L1`–`L6`)
//! qualification harness, standalone `< 30 s` direct-fit VM expressiveness ceiling oracle,
//! `r[qual.tiers.stratification]` governance, and `< 20 ms` per-container structural assertions
//! (`0` dependencies on `Chain-01..18`).

use dnam_capture::metrics::UattSummary;
use dnam_capture::metrics::repeatability::TargetRepeatabilityProfile;
use dnam_capture::proj::bundle::DnamProjView;
use dnam_capture::proj::capsules::{
    decode_proj_stmc_f32, verify_proj_inpc_capsule, verify_proj_stat_uplo_u,
    verify_proj_stmc_capsule,
};
use dnam_capture::proj::directory::ProjChunkKind;
use dnam_capture::proj::verify_proj_gras_slice;
use dnam_capture::solver::{ComputeBackendPreference, SolverQualityMode, canonical_eval_warmup};
use dnam_capture::stimulus::TopologyProbeMode;
use dnam_capture::{
    CORESET_FP32_CANONICAL_25S_FRAMES, CORESET_FP32_MIN_FRAMES_PER_STEM, DistillationTarget,
    StemStimulus,
};
use dnam_engine::Tier;
use dnam_engine::provenance::DefaultCryptoProvider;
use dnam_engine::schema::DnamError;
use dnam_fixtures::{
    BlackBoxModel, FixtureBitDepth, FixtureControlSpec, FixtureDeviceMetadata, FixtureSwitchSpec,
};
use dnam_train::perceptual::UattDomainMetrics;

use super::adapter::{
    FixtureDistillationAdapter, build_canonical_manifest_for_model,
    build_parametric_manifest_for_model, build_star_manifest_for_model, infer_topology_mode,
};
use super::excitations::{
    AuditedControlDomain, build_l4_single_knob_cases, build_l6_multi_knob_cases,
    build_unseen_holdout_excitation_48k, quiet_probe_frame_range,
};
use super::harness::{
    EvalMatrixConfig, QualifyConfig, assert_qualification_passed, evaluate_tier_outputs_uatt,
    qualify_fixture_v5, qualify_fixture_v5_with_proj, render_dnam_tiers,
};
use super::oracle::{
    ChainCertificationSpec, VmExpressivenessOracleReport, VmOracleConfig,
    prove_vm_tier_expressiveness_oracle,
};

#[derive(Clone, Debug)]
struct SynthLtiStereoModel {
    sample_rate_hz: u32,
    bit_depth: FixtureBitDepth,
    hist: [f32; 4],
}

impl SynthLtiStereoModel {
    fn new() -> Self {
        Self {
            sample_rate_hz: 48_000,
            bit_depth: FixtureBitDepth::Float32,
            hist: [0.0; 4],
        }
    }
}

impl BlackBoxModel for SynthLtiStereoModel {
    fn reset(&mut self) {
        self.hist = [0.0; 4];
    }

    fn metadata(&self) -> FixtureDeviceMetadata {
        FixtureDeviceMetadata {
            id: "Synth-LTI-Stereo",
            name: "Synthetic LTI Stereo Self-Test Model",
            category: "self_test",
            sample_rate_hz: self.sample_rate_hz,
            bit_depth: self.bit_depth,
            expected_tail_ms: 2.0,
            supports_tempo_sync: false,
            controls: &[],
            switches: &[],
        }
    }

    fn set_sample_rate_hz(&mut self, sample_rate_hz: u32) {
        self.sample_rate_hz = sample_rate_hz;
        self.reset();
    }

    fn set_bit_depth(&mut self, bit_depth: FixtureBitDepth) {
        self.bit_depth = bit_depth;
        self.reset();
    }

    fn num_inputs(&self) -> usize {
        1
    }

    fn num_outputs(&self) -> usize {
        2
    }

    fn process_frame(
        &mut self,
        inputs: &[f32],
        outputs: &mut [f32],
        _controls: &[f32],
        _switches: &[u8],
    ) {
        let x0 = inputs.first().copied().unwrap_or(0.0);
        let y_l = 0.72 * x0 + 0.14 * self.hist[1];
        let y_r = 0.68 * self.hist[0] - 0.11 * self.hist[2];
        self.hist = [x0, self.hist[0], self.hist[1], self.hist[2]];
        if let Some(o0) = outputs.get_mut(0) {
            *o0 = y_l;
        }
        if let Some(o1) = outputs.get_mut(1) {
            *o1 = y_r;
        }
    }
}

const PARAM_CONTROLS: [FixtureControlSpec; 2] = [
    FixtureControlSpec {
        id: "drive",
        name: "Drive",
        unit: "%",
        default_norm: 0.0,
        min_physical: 0.0,
        max_physical: 100.0,
    },
    FixtureControlSpec {
        id: "level_trim",
        name: "Level Trim",
        unit: "%",
        default_norm: 0.0,
        min_physical: 0.0,
        max_physical: 100.0,
    },
];

const PARAM_SWITCHES: [FixtureSwitchSpec; 1] = [FixtureSwitchSpec {
    id: "voicing",
    name: "Voicing",
    options: &["Flat", "Warm"],
    default_index: 0,
}];

#[derive(Clone, Debug)]
struct SynthParametricDriveModel {
    sample_rate_hz: u32,
    lp_state: f64,
    os: dnam_fixtures::chains::Oversampler4xF64,
}

impl SynthParametricDriveModel {
    fn new() -> Self {
        Self {
            sample_rate_hz: 48_000,
            lp_state: 0.0,
            os: dnam_fixtures::chains::Oversampler4xF64::default(),
        }
    }
}

impl BlackBoxModel for SynthParametricDriveModel {
    fn reset(&mut self) {
        self.lp_state = 0.0;
        self.os.reset();
    }

    fn metadata(&self) -> FixtureDeviceMetadata {
        FixtureDeviceMetadata {
            id: "Synth-Parametric-Drive",
            name: "Synthetic 2-Knob + Switch Self-Test Model",
            category: "self_test",
            sample_rate_hz: self.sample_rate_hz,
            bit_depth: FixtureBitDepth::Float32,
            expected_tail_ms: 5.0,
            supports_tempo_sync: false,
            controls: &PARAM_CONTROLS,
            switches: &PARAM_SWITCHES,
        }
    }

    fn set_sample_rate_hz(&mut self, sample_rate_hz: u32) {
        self.sample_rate_hz = sample_rate_hz;
        self.reset();
    }

    fn num_inputs(&self) -> usize {
        1
    }

    fn num_outputs(&self) -> usize {
        1
    }

    fn process_frame(
        &mut self,
        inputs: &[f32],
        outputs: &mut [f32],
        controls: &[f32],
        switches: &[u8],
    ) {
        let x = f64::from(inputs.first().copied().unwrap_or(0.0));
        let u0 = f64::from(controls.first().copied().unwrap_or(0.0).clamp(-1.0, 1.0));
        let u1 = f64::from(controls.get(1).copied().unwrap_or(0.0).clamp(-1.0, 1.0));
        let sw = switches.first().copied().unwrap_or(0);
        let gain = 0.65 + 0.25 * u0;
        let out_trim = 0.85 + 0.15 * u1;
        let [nl, _] = self.os.process_frame_4x(x, 0.0, |_sub, u, _| {
            let drive_in = gain * u;
            [out_trim * (drive_in - 0.04 * drive_in.powi(3)), 0.0]
        });
        let pole = if sw == 1 { 0.45 } else { 0.0 };
        self.lp_state = (1.0 - pole) * nl + pole * self.lp_state;
        if let Some(o0) = outputs.get_mut(0) {
            *o0 = self.lp_state as f32;
        }
    }
}

#[derive(Clone, Debug)]
struct SynthAuxKeyModel {
    sample_rate_hz: u32,
}

impl BlackBoxModel for SynthAuxKeyModel {
    fn reset(&mut self) {}

    fn metadata(&self) -> FixtureDeviceMetadata {
        FixtureDeviceMetadata {
            id: "Synth-AuxKey",
            name: "Synthetic Dual-In Mono AuxKey Self-Test",
            category: "self_test",
            sample_rate_hz: self.sample_rate_hz,
            bit_depth: FixtureBitDepth::Float32,
            expected_tail_ms: 1.0,
            supports_tempo_sync: false,
            controls: &PARAM_CONTROLS,
            switches: &PARAM_SWITCHES,
        }
    }

    fn num_inputs(&self) -> usize {
        2
    }

    fn num_outputs(&self) -> usize {
        1
    }

    fn process_frame(
        &mut self,
        inputs: &[f32],
        outputs: &mut [f32],
        controls: &[f32],
        switches: &[u8],
    ) {
        let x1 = inputs.first().copied().unwrap_or(0.0);
        let x2 = inputs.get(1).copied().unwrap_or(0.0);
        let u0 = controls.first().copied().unwrap_or(0.0);
        let g = if switches.first().copied().unwrap_or(0) == 1 {
            0.5
        } else {
            1.0
        };
        if let Some(o0) = outputs.get_mut(0) {
            *o0 = g * (x1 + 0.25 * (1.0 + u0) * x2);
        }
    }
}

#[test]
fn test_sona_v5_adapter_canonical_manifest_quiet_probe_and_symmetric_generators() {
    let lti = SynthLtiStereoModel::new();
    assert_eq!(
        infer_topology_mode(&lti),
        TopologyProbeMode::MonoToStereo1To2
    );
    let star_manifest = build_star_manifest_for_model(&lti);
    let canon_fixed = build_canonical_manifest_for_model(&lti);
    assert!(star_manifest.base.controls_schema.is_empty());
    assert!(canon_fixed.base.controls_schema.is_empty());
    assert_eq!(canon_fixed.base.io_config.output_mode, "stereo");

    let aux = SynthAuxKeyModel {
        sample_rate_hz: 44_100,
    };
    assert_eq!(
        infer_topology_mode(&aux),
        TopologyProbeMode::DualInToMono2To1
    );
    let param_manifest = build_parametric_manifest_for_model(&aux);
    let canon_param = build_canonical_manifest_for_model(&aux);
    assert_eq!(param_manifest.base.controls_schema.len(), 3);
    assert_eq!(canon_param.base.controls_schema.len(), 3);
    assert_eq!(canon_param.base.io_config.inputs, 2);
    assert_eq!(canon_param.base.io_config.output_mode, "mono");

    // Verify 44.1 kHz resampling + in_3 Aux-Key routing + switch trajectories.
    let mut adapter = FixtureDistillationAdapter::from_model(aux);
    let n = 480;
    let in_1 = vec![0.4_f32; n];
    let in_3 = vec![0.2_f32; n];
    let trajs = vec![vec![1.0_f32; n], vec![0.0_f32; n], vec![1.0_f32; n]];
    let resp = adapter
        .render_stem(&StemStimulus {
            stem_id: "aux_44k1".to_string(),
            sample_rate_hz: 48_000,
            in_1,
            in_2: None,
            in_3: Some(in_3),
            in_4: None,
            control_values: vec![1.0, 0.0, 1.0],
            control_trajectories: Some(trajs),
            freeze_transition_window: None,
        })
        .unwrap();
    assert_eq!(resp.out_1.len(), n);
    assert!(resp.out_2.is_none());
    let mid_val = resp.out_1[n / 2];
    assert!((mid_val - 0.25).abs() < 0.02, "mid_val={mid_val}");

    // Holdout stereo vs mono generation + -24..-36 dBFS quiet probe verification.
    let (h_l, h_r) =
        build_unseen_holdout_excitation_48k(99, TopologyProbeMode::TrueStereo2To2, 16_384);
    assert_eq!(h_l.len(), 16_384);
    assert_eq!(h_r.as_ref().map(Vec::len), Some(16_384));
    let q_range = quiet_probe_frame_range(16_384);
    let q_slice = &h_l[q_range];
    let q_rms = (q_slice
        .iter()
        .map(|&v| f64::from(v) * f64::from(v))
        .sum::<f64>()
        / (q_slice.len() as f64))
        .sqrt();
    let q_dbfs = 20.0 * q_rms.log10();
    assert!(
        (-36.5..=-23.5).contains(&q_dbfs),
        "quiet probe RMS {q_dbfs:.2} dBFS must lie within [-36.5, -23.5] dBFS"
    );

    let (h_m, h_mr) = build_unseen_holdout_excitation_48k(99, TopologyProbeMode::Mono1To1, 2_048);
    assert_eq!(h_m.len(), 2_048);
    assert!(h_mr.is_none());

    let can = QualifyConfig::canonical(ComputeBackendPreference::Auto);
    assert_eq!(can.max_frames_per_stem, 16);
    assert_eq!(can.coreset_frames_48k, CORESET_FP32_CANONICAL_25S_FRAMES);
    assert!(can.run_live_null_test);
    assert_eq!(can.holdout_frames_48k, 48_000);
    assert_eq!(
        can.quality_mode,
        SolverQualityMode::BestUntilDiminishingReturns
    );
}

#[test]
fn test_sona_v5_backend_resolution_and_uatt_negative_falsification() {
    let cpu_ok = ComputeBackendPreference::Cpu.resolve_runner();
    assert!(cpu_ok.is_ok());
    if cfg!(all(target_os = "macos", feature = "gpu-wgpu")) {
        assert!(ComputeBackendPreference::Wgpu.resolve_runner().is_ok());
    } else if let Err(err) = ComputeBackendPreference::Wgpu.resolve_runner() {
        assert!(matches!(err, DnamError::SchemaValidationError(_)));
    }

    // Negative falsification (inverted holdout): MUST fail evaluate_tier_outputs_uatt.
    let (sig_f32, _) = build_unseen_holdout_excitation_48k(7, TopologyProbeMode::Mono1To1, 4_096);
    let tgt: Vec<f64> = sig_f32.iter().copied().map(f64::from).collect();
    let inv: Vec<f64> = tgt.iter().map(|&v| -v).collect();
    let bad_tiers = [inv.clone(), inv.clone(), inv.clone(), inv];
    let profiles = [TargetRepeatabilityProfile::deterministic()];
    let bad_eval = evaluate_tier_outputs_uatt(
        EvalMatrixConfig {
            level_name: "NEG",
            min_certified_tier: Tier::Lite,
            is_holdout_eval: false,
            require_reference_ceilings: true,
            require_monotone: true,
            require_lufs_parity: true,
            sample_rate_hz: 48_000.0,
            warmup: canonical_eval_warmup(tgt.len()),
            zero_dc_ok: true,
        },
        &[tgt],
        None,
        &[bad_tiers],
        &profiles,
        &[[-20.0; 4]],
    );
    assert!(!bad_eval.passes);
    assert!(!bad_eval.failure_reasons.is_empty());

    // Negative falsification (ringing above -60 dB inside dry-silent gap): MUST fail.
    let mut dry_gap = vec![0.0_f64; 16_384];
    let mut tgt_gap = vec![0.0_f64; 16_384];
    for i in 0..16_384 {
        if !(2_400..14_400).contains(&i) {
            let s = 0.25 * (core::f64::consts::TAU * 440.0 * (i as f64) / 48_000.0).sin();
            dry_gap[i] = s;
            tgt_gap[i] = s;
        }
    }
    let mut ring = tgt_gap.clone();
    for (i, slot) in ring.iter_mut().enumerate().take(14_000).skip(2_600) {
        *slot = 1.0e-2 * (core::f64::consts::TAU * 880.0 * (i as f64) / 48_000.0).sin();
    }
    let ring_tiers = [ring.clone(), ring.clone(), ring.clone(), ring];
    let ring_eval = evaluate_tier_outputs_uatt(
        EvalMatrixConfig {
            level_name: "NEG_GAP_RING",
            min_certified_tier: Tier::Lite,
            is_holdout_eval: false,
            require_reference_ceilings: true,
            require_monotone: true,
            require_lufs_parity: true,
            sample_rate_hz: 48_000.0,
            warmup: 64,
            zero_dc_ok: true,
        },
        &[tgt_gap],
        Some(&[dry_gap]),
        &[ring_tiers],
        &profiles,
        &[[-20.0; 4]],
    );
    assert!(!ring_eval.passes);
    assert!(!ring_eval.failure_reasons.is_empty());
}

#[test]
fn test_sona_v5_vm_expressiveness_oracle_and_stratification_governance() {
    // verify[qual.tiers.stratification]
    let oracle_rep = prove_vm_tier_expressiveness_oracle(
        SynthLtiStereoModel::new,
        VmOracleConfig::fast_self_test(),
    );
    assert_eq!(oracle_rep.fixture_id, "Synth-LTI-Stereo");
    let budget_ms = if cfg!(debug_assertions) {
        120_000.0
    } else {
        30_000.0
    };
    assert!(
        oracle_rep.elapsed_ms < budget_ms,
        "standalone VM expressiveness oracle exceeded {budget_ms:.0} ms budget: {:.1} ms",
        oracle_rep.elapsed_ms
    );
    assert!(
        oracle_rep.adjacent_monotone_ok,
        "standalone VM oracle must be JND-monotone across Lite..Ultra: {:#?}",
        oracle_rep.tier_summaries
    );
    assert_eq!(oracle_rep.min_expressible_tier, Some(Tier::Lite));

    // 1. Default Tier::Lite requires no oracle waiver.
    assert!(
        ChainCertificationSpec::lite_default()
            .validate_for_fixture("Synth-LTI-Stereo")
            .is_ok()
    );

    // 2. Setting min_certified_tier > Lite WITHOUT an oracle proof is strictly prohibited.
    let unoracled = ChainCertificationSpec {
        min_certified_tier: Tier::Full,
        oracle_proof: None,
    };
    let err_missing = unoracled
        .validate_for_fixture("Synth-LTI-Stereo")
        .expect_err("un-oracled min_certified_tier > Lite waiver must fail closed");
    assert!(err_missing.contains("r[qual.tiers.stratification]"));

    // 3. Waiving Tier::Lite when the standalone VM oracle proves Lite CAN pass is prohibited.
    let unjustified_waiver =
        ChainCertificationSpec::with_oracled_min_tier(Tier::Full, oracle_rep.clone());
    let err_unjustified = unjustified_waiver
        .validate_for_fixture("Synth-LTI-Stereo")
        .expect_err("waiving Lite when VM oracle proved Lite passes must fail closed");
    assert!(err_unjustified.contains("CAN meet reference ceilings"));

    // 4. Fixture ID mismatch is rejected.
    assert!(
        unjustified_waiver
            .validate_for_fixture("Other-Fixture")
            .is_err()
    );

    // 5. Genuine VM DOF ceiling (Lite breaches, Full..Ultra pass) validates cleanly.
    let make_sum = |tier: Tier, ltas_db: f64, pl_db: f64| {
        UattSummary::from_domains(
            tier,
            UattDomainMetrics {
                tone_ltas_db: ltas_db,
                phase_lock_db: pl_db,
                ..UattDomainMetrics::default()
            },
            1.0,
            0.0,
            true,
            false,
        )
    };
    let genuine_dof_oracle = VmExpressivenessOracleReport {
        fixture_id: "Complex-DOF-Rig".to_string(),
        tier_summaries: [
            make_sum(Tier::Lite, 1.20, -12.0),
            make_sum(Tier::Full, 0.30, -25.0),
            make_sum(Tier::Pro, 0.12, -31.0),
            make_sum(Tier::Ultra, 0.07, -36.0),
        ],
        adjacent_monotone_ok: true,
        min_expressible_tier: Some(Tier::Full),
        elapsed_ms: 120.0,
    };
    let valid_stratified =
        ChainCertificationSpec::with_oracled_min_tier(Tier::Full, genuine_dof_oracle);
    assert!(
        valid_stratified
            .validate_for_fixture("Complex-DOF-Rig")
            .is_ok()
    );
}

#[test]
fn test_qualify_config_diag_max_level_flags() {
    let fast = QualifyConfig::fast_self_test(ComputeBackendPreference::Cpu);
    assert!(!fast.allow_diag_stop_after_l2);
    assert_eq!(fast.effective_max_level(), 6);
    let canonical = QualifyConfig::canonical(ComputeBackendPreference::Cpu);
    assert!(canonical.allow_diag_stop_after_l2);
}

#[test]
fn test_sona_v5_unified_single_capture_l1_to_l6_plumbing_and_structural_contract() {
    // verify[qual.tiers.benchmark-matrix]
    let cfg = QualifyConfig {
        backend: ComputeBackendPreference::Cpu,
        quality_mode: SolverQualityMode::ThresholdStop {
            target_slack_milli_db: 500,
            max_polish_iters: 1,
        },
        max_frames_per_stem: 1,
        coreset_frames_48k: CORESET_FP32_MIN_FRAMES_PER_STEM,
        run_live_null_test: false,
        holdout_frames_48k: 4_096,
        allow_diag_stop_after_l2: false,
        max_level_override: None,
        star_only_manifest: false,
    };
    let out = qualify_fixture_v5_with_proj(
        SynthParametricDriveModel::new,
        cfg,
        ChainCertificationSpec::lite_default(),
    );
    assert_eq!(out.report.fixture_id, "Synth-Parametric-Drive");
    assert_eq!(out.report.num_controls, 3);
    assert_eq!(out.report.min_certified_tier, Tier::Lite);
    assert_eq!(out.report.backend, ComputeBackendPreference::Cpu);
    assert_eq!(out.report.max_evaluated_level, 6);
    assert_eq!(out.report.level1.level_name, "L1");
    assert_eq!(out.report.level1.tiers_by_channel.len(), 1);
    assert_eq!(out.report.level2.level_name, "L2");
    assert_eq!(out.report.level2.tiers_by_channel.len(), 1);

    // L3: 1 Knob Moved, In-Sample stored single-knob/switch stems.
    let l3 = out
        .report
        .level3
        .as_ref()
        .expect("L3 must execute for P >= 1");
    assert!(!l3.is_empty());
    assert!(l3.iter().all(|row| row.active_control_arity == 1));

    // L4: 1 Knob Moved, Out-of-Sample single-knob corners, interior off-knot points & 1-D MODE_A_SWEEP.
    let l4 = out
        .report
        .level4
        .as_ref()
        .expect("L4 must execute for P >= 1");
    assert!(l4.iter().all(|row| row.active_control_arity == 1));
    assert!(
        l4.iter().any(|row| row.is_continuous_sweep),
        "L4 must evaluate 1-D single-knob MODE_A_SWEEP"
    );

    // L5 (when Hadamard diagonal stems exist) must all have arity >= 2.
    if let Some(ref l5) = out.report.level5 {
        assert!(l5.iter().all(|row| row.active_control_arity >= 2));
    }

    // L6: >= 2 Knobs Moved, Out-of-Sample simultaneous multi-knob corners, interior & Lissajous MODE_A_SWEEP.
    let l6 = out
        .report
        .level6
        .as_ref()
        .expect("L6 must execute for P >= 2");
    assert!(l6.iter().all(|row| row.active_control_arity >= 2));
    assert!(
        l6.iter().any(|row| row.is_continuous_sweep),
        "L6 must evaluate simultaneous multi-knob Lissajous MODE_A_SWEEP"
    );
    for row in l4.iter().chain(l6.iter()) {
        assert!(row.frozen_ultra_phase_lock_db.is_finite());
        assert!(row.frozen_lite_score.is_finite());
        assert!(row.active_lite_stripped_score.is_finite());
        assert!(row.active_ultra_score.is_finite());
        let _ = row.active_control_response_ok;
        assert_eq!(row.eval.tiers_by_channel.len(), 1);
        assert_eq!(row.eval.tiers_by_channel[0][3].tier, Tier::Ultra);
        assert!(
            row.eval.tiers_by_channel[0]
                .iter()
                .all(|t| t.is_certified_tier)
        );
    }
    assert!(out.report.level1.zero_dc_ok);
    assert!(out.report.level2.zero_dc_ok);

    // Structural invariants on the single unified .dnam-proj v5.0 container.
    assert!(
        out.report.structural.core_container_invariants_ok,
        "core structural invariants failed: {:?}",
        out.report.structural.failure_reasons
    );
    assert!(
        out.report
            .structural
            .live_master_parity_db
            .iter()
            .all(|v| v.is_finite())
    );
    let _ = out.report.structural.req_5_5_passband_parity_ok;
    assert!(out.report.structural.stat_resolve_ms < 0.20 || cfg!(debug_assertions));
    assert!(out.report.structural.zero_wav_vault_ok);
    assert!(out.report.structural.pqc_auth_and_dau2_ok);
    assert!(out.report.structural.gra_bibo_81_ok);
    assert!(out.report.structural.gras_resolve_ms.is_some());

    let crypto = DefaultCryptoProvider::default();
    let view = DnamProjView::from_bytes(&out.proj_bytes, &crypto).expect("valid .dnam-proj v5.0");
    let domain = AuditedControlDomain::from_proj_view(&view);
    let l4_gen = build_l4_single_knob_cases(&domain, 16_384);
    let l6_gen = build_l6_multi_knob_cases(&domain, 16_384);
    assert!(!l4_gen.is_empty());
    assert!(!l6_gen.is_empty());
    // Verify 1-D and multi-knob MODE_A_SWEEP trajectories span genuine interior excursion within bounds.
    let sweep_1d = l4_gen
        .iter()
        .find(|c| c.is_continuous_sweep)
        .expect("1-D sweep");
    let max_excursion = sweep_1d
        .control_trajectories
        .as_ref()
        .unwrap()
        .iter()
        .map(|tr| {
            let lo = tr.iter().copied().fold(f32::INFINITY, f32::min);
            let hi = tr.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            hi - lo
        })
        .fold(0.0_f32, f32::max);
    assert!(
        max_excursion > 0.40,
        "1-D MODE_A_SWEEP must span > 0.40 excursion across active swept axis: {max_excursion}"
    );

    let inpc_entry = view
        .directory
        .iter()
        .find(|e| e.kind() == Ok(ProjChunkKind::Inpc))
        .expect("INPC chunk");
    let inpc = verify_proj_inpc_capsule(
        view.chunk_slice(ProjChunkKind::Inpc, inpc_entry.chunk_id)
            .unwrap(),
    )
    .unwrap();
    assert_eq!(inpc.num_frames as usize, CORESET_FP32_MIN_FRAMES_PER_STEM);

    let stmc_entries: Vec<_> = view
        .directory
        .iter()
        .filter(|e| e.kind() == Ok(ProjChunkKind::Stmc))
        .collect();
    assert!(stmc_entries.len() >= 2);
    for stmc_entry in stmc_entries {
        let stmc = verify_proj_stmc_capsule(
            view.chunk_slice(ProjChunkKind::Stmc, stmc_entry.chunk_id)
                .unwrap(),
        )
        .unwrap();
        let (stmc_l, _) = decode_proj_stmc_f32(&stmc);
        assert_eq!(stmc_l.len(), CORESET_FP32_MIN_FRAMES_PER_STEM);
    }
    let stat_entry = view
        .directory
        .iter()
        .find(|e| e.kind() == Ok(ProjChunkKind::Stat))
        .expect("STAT chunk");
    let stat_dim = verify_proj_stat_uplo_u(
        view.chunk_slice(ProjChunkKind::Stat, stat_entry.chunk_id)
            .unwrap(),
    )
    .unwrap();
    assert_eq!(stat_dim, 256);

    let gras_entries: Vec<_> = view
        .directory
        .iter()
        .filter(|e| e.kind() == Ok(ProjChunkKind::Gras))
        .collect();
    assert!(!gras_entries.is_empty());
    for gras_entry in gras_entries {
        let _ = verify_proj_gras_slice(
            view.chunk_slice(ProjChunkKind::Gras, gras_entry.chunk_id)
                .unwrap(),
        )
        .unwrap();
    }

    let (probe_dry, _) = build_unseen_holdout_excitation_48k(
        0x534F_4E41_504C_0001,
        TopologyProbeMode::Mono1To1,
        4_096,
    );
    let warmup = canonical_eval_warmup(probe_dry.len());
    let rendered = render_dnam_tiers(
        &out.proj_bytes,
        1,
        &probe_dry,
        None,
        &[0.35, -0.25, 0.0],
        warmup,
        false,
    )
    .unwrap();
    assert_eq!(rendered.models_by_channel.len(), 1);
}

#[test]
#[ignore = "opt-in SONA v5.0 synthetic stereo LTI L1/L2 + WDW/4CM E2E self-test; run via moon run capture:qualify"]
fn test_sona_v5_harness_l1_l2_fixed_stereo_lti_e2e() {
    let rep_lti = qualify_fixture_v5(
        SynthLtiStereoModel::new,
        QualifyConfig::fast_self_test(ComputeBackendPreference::Cpu),
    );
    assert!(rep_lti.level3.is_none());
    assert!(rep_lti.level4.is_none());
    assert!(rep_lti.level5.is_none());
    assert!(rep_lti.level6.is_none());
    assert_eq!(rep_lti.structural.wdw_4cm_partition_ok, Some(true));
    assert_qualification_passed(&rep_lti);
}

#[test]
#[ignore = "opt-in SONA v5.0 unified 1-capture L1->L6 + MODE_A_SWEEP E2E self-test; run via moon run capture:qualify"]
fn test_sona_v5_harness_unified_1capture_l1_to_l6_and_mode_a_sweep_e2e() {
    let e2e_cfg = QualifyConfig {
        quality_mode: SolverQualityMode::BestUntilDiminishingReturns,
        ..QualifyConfig::fast_self_test(ComputeBackendPreference::Cpu)
    };
    let rep_param = qualify_fixture_v5(SynthParametricDriveModel::new, e2e_cfg);
    assert!(rep_param.level3.is_some(), "L3 must execute for P >= 1");
    let l4 = rep_param
        .level4
        .as_ref()
        .expect("L4 must execute for P >= 1");
    let l6 = rep_param
        .level6
        .as_ref()
        .expect("L6 must execute for P >= 2");
    assert!(l4.iter().any(|s| s.is_continuous_sweep));
    assert!(l6.iter().any(|s| s.is_continuous_sweep));
    assert!(
        l4.iter()
            .chain(l6.iter())
            .any(|s| s.target_diverged_from_star
                && s.active_ultra_score < s.frozen_ultra_score
                && s.active_lite_stripped_score < s.frozen_lite_score),
        "expected active ControlBus improvement on both Ultra and REQ-5.6 Lite-stripped .dnam"
    );
    assert_qualification_passed(&rep_param);
}
