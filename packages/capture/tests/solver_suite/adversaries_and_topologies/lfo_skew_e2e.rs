#![forbid(unsafe_code)]

#[path = "lfo_skew_e2e/direct_t1_matrix.rs"]
mod direct_t1_matrix;
#[path = "lfo_skew_e2e/direct_t1_models.rs"]
mod direct_t1_models;
#[path = "lfo_skew_e2e/targets.rs"]
pub(crate) mod targets;

use dnam_capture::proj::{
    DnamProjView, ProjChunkKind, export_runtime_dnam, export_runtime_dnam_bin,
    verify_proj_inpc_capsule, verify_wght_zero_dc,
};
use dnam_capture::stimulus::{
    BatchStimulusOptions, TopologyProbeMode, generate_stimulus_batch, solve_from_responses,
};
use dnam_capture::{
    DistillationTarget, SolverOptions, StemResponse, solve_from_responses_with_options,
};
use dnam_engine::Tier;
use dnam_engine::provenance::DefaultCryptoProvider;
use dnam_fixtures::{
    Chain01SymmetricOd, Chain05PureLtiCabAndRoom, Chain07StereoChorusAndRotary,
    Chain09La2aOpticalCompressor,
};
use dnam_kernels::fp16_to_f32;
use dnam_vm::bin::DnamBinView;
use dnam_vm::control::bus::load::wire_gra::decode_gra_weights;
use dnam_vm::control::{GraBaseWeights, GraTierProfile, GraUltraWeights};

use super::{BlackBoxDistillationAdapter, manifest_for_fixture};
use targets::{
    SyntheticStaticNonlinearTiltHaasTarget, verify_hardclip_tilt_37haas_e2e,
    verify_quad_lfo_skew_solve_from_responses_case,
};

#[test]
#[ignore = "full 4-tier E2E LFO skew solve; run via moon run capture:qualify"]
fn test_pure_4lfo_0ctrl_solve_from_responses_e2e() {
    verify_quad_lfo_skew_solve_from_responses_case(
        "pure_4lfo_0ctrl",
        [0.4, 1.3, 3.7, 6.4],
        0.0,
        false,
        0,
    );
}

#[test]
#[ignore = "full 4-tier E2E LFO skew solve; run via moon run capture:qualify"]
fn test_quad_4lfo_1ctrl_solve_from_responses_e2e() {
    verify_quad_lfo_skew_solve_from_responses_case(
        "quad_4lfo_1ctrl",
        [0.4, 1.3, 3.7, 6.4],
        0.0,
        false,
        1,
    );
}

#[test]
#[ignore = "full 4-tier E2E LFO skew solve; run via moon run capture:qualify"]
fn test_skew_sin_1p3_0ctrl_solve_from_responses_e2e() {
    verify_quad_lfo_skew_solve_from_responses_case(
        "skew_sin_1p3_0ctrl",
        [1.3, 0.0, 0.0, 0.0],
        -0.72,
        true,
        0,
    );
}

#[test]
#[ignore = "full 4-tier E2E LFO skew solve; run via moon run capture:qualify"]
fn test_skew_cos_1p3_1ctrl_solve_from_responses_e2e() {
    verify_quad_lfo_skew_solve_from_responses_case(
        "skew_cos_1p3_1ctrl",
        [1.3, 0.0, 0.0, 0.0],
        0.72,
        false,
        1,
    );
}

#[test]
#[ignore = "full 4-tier E2E LFO skew solve; run via moon run capture:qualify"]
fn test_skew_sin_pos_and_cos_neg_solve_from_responses_e2e() {
    verify_quad_lfo_skew_solve_from_responses_case(
        "skew_sin_pos_1ctrl",
        [1.3, 0.0, 0.0, 0.0],
        0.72,
        true,
        1,
    );
    verify_quad_lfo_skew_solve_from_responses_case(
        "skew_cos_neg_0ctrl",
        [1.3, 0.0, 0.0, 0.0],
        -0.72,
        false,
        0,
    );
}

#[test]
#[ignore = "full 4-tier E2E Chain07 stereo rotary LFO extraction; run via moon run capture:qualify"]
fn test_chain07_stereo_rotary_lfo_extraction_e2e() {
    let crypto = DefaultCryptoProvider::default();
    let model = Chain07StereoChorusAndRotary::new();
    let manifest = manifest_for_fixture(&model, 0);
    let batch = generate_stimulus_batch(
        &manifest,
        &BatchStimulusOptions {
            sample_rate_hz: 48_000,
            topology_mode: TopologyProbeMode::TrueStereo2To2,
            prefer_mode_b: false,
            master_seed: 0xC707_0001,
        },
    )
    .unwrap();
    let mut adapter = BlackBoxDistillationAdapter::from_model(model);
    let resps: Vec<StemResponse> = batch
        .stems
        .iter()
        .map(|s| adapter.render_stem(s).unwrap())
        .collect();
    let solved = solve_from_responses(manifest, &[(&batch, &resps)], None).unwrap();
    let rt = export_runtime_dnam(&solved.proj_bytes, Some(Tier::Ultra)).unwrap();
    verify_wght_zero_dc(&rt).unwrap();
    let view = DnamProjView::from_bytes(&solved.proj_bytes, &crypto).unwrap();
    let star = view
        .manifest
        .stems_registry
        .iter()
        .find(|s| s.enabled && s.is_star_center)
        .unwrap();
    let ep = star.extracted_physics.as_ref().unwrap();
    assert!(
        ep.lfo_freqs_hz.len() == 3
            && [0.8_f64, 2.0, 3.0].iter().all(|&tgt| {
                ep.lfo_freqs_hz
                    .iter()
                    .any(|&f| (f64::from(f) - tgt).abs() <= 0.15)
            }),
        "Chain07StereoChorusAndRotary expected [0.8, 2.0, 3.0] without 2f leakage, got {:?}",
        ep.lfo_freqs_hz
    );
}

#[test]
#[ignore = "full 4-tier E2E static TI cascade vs LFO false-positive guard; run via moon run capture:qualify"]
fn test_static_ti_cascades_zero_lfos_e2e() {
    let crypto = DefaultCryptoProvider::default();
    fn check_static<M: dnam_fixtures::BlackBoxModel>(
        crypto: &DefaultCryptoProvider,
        label: &str,
        model: M,
        mode: TopologyProbeMode,
        seed: u64,
    ) {
        let manifest = manifest_for_fixture(&model, 0);
        let batch = generate_stimulus_batch(
            &manifest,
            &BatchStimulusOptions {
                sample_rate_hz: 48_000,
                topology_mode: mode,
                prefer_mode_b: false,
                master_seed: seed,
            },
        )
        .unwrap();
        let mut adapter = BlackBoxDistillationAdapter::from_model(model);
        let resps: Vec<StemResponse> = batch
            .stems
            .iter()
            .map(|s| adapter.render_stem(s).unwrap())
            .collect();
        let solved = solve_from_responses(manifest, &[(&batch, &resps)], None)
            .unwrap_or_else(|e| panic!("{label} solve_from_responses failed: {e}"));
        let view = DnamProjView::from_bytes(&solved.proj_bytes, crypto).unwrap();
        let star = view
            .manifest
            .stems_registry
            .iter()
            .find(|s| s.enabled && s.is_star_center)
            .unwrap();
        let ep = star.extracted_physics.as_ref().unwrap();
        assert!(
            ep.lfo_freqs_hz.is_empty(),
            "{label}: static TI rig falsely detected LFOs {:?}",
            ep.lfo_freqs_hz
        );
        let phys_skew_0 = star
            .user_metadata
            .get("phys_lfo_skew_0")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0);
        assert!(
            phys_skew_0.abs() < 1.0e-6,
            "{label}: expected phys_lfo_skew_0 == 0.0, got {phys_skew_0}"
        );
    }
    check_static(
        &crypto,
        "static_tanh_tilt_haas",
        SyntheticStaticNonlinearTiltHaasTarget::new(),
        TopologyProbeMode::TrueStereo2To2,
        0x51A0_7777,
    );
    check_static(
        &crypto,
        "chain01_symmetric_od",
        Chain01SymmetricOd::new(),
        TopologyProbeMode::Mono1To1,
        0x51A0_7778,
    );
    check_static(
        &crypto,
        "chain05_pure_lti_cab",
        Chain05PureLtiCabAndRoom::new(),
        TopologyProbeMode::Mono1To1,
        0x51A0_7779,
    );
}

#[test]
#[ignore = "full 4-tier E2E hardclip tilt/Haas LFO guard; run via moon run capture:qualify"]
fn test_static_asym_hardclip_tilt_37haas_zero_lfos_e2e() {
    verify_hardclip_tilt_37haas_e2e("hardclip_37haas_0lfo", None);
}

#[test]
#[ignore = "full 4-tier E2E hardclip tilt/Haas genuine LFO guard; run via moon run capture:qualify"]
fn test_hardclip_tilt_37haas_genuine_1p3hz_lfo_preserved_e2e() {
    verify_hardclip_tilt_37haas_e2e("hardclip_37haas_1p3hz_lfo", Some(1.3));
}

#[test]
fn test_quad_lfo_skew_and_static_ti_fast_contract() {
    use dnam_capture::{SolverOptions, solve_from_responses_with_options};
    let crypto = DefaultCryptoProvider::default();
    let model = targets::SyntheticQuadSkewTarget::new([1.3, 0.0, 0.0, 0.0], -0.72, true, 0);
    let manifest = manifest_for_fixture(&model, 0);
    let batch = generate_stimulus_batch(
        &manifest,
        &BatchStimulusOptions {
            sample_rate_hz: 48_000,
            topology_mode: TopologyProbeMode::TrueStereo2To2,
            prefer_mode_b: false,
            master_seed: 0x1F05_9901,
        },
    )
    .unwrap();
    let mut adapter = BlackBoxDistillationAdapter::from_model(model);
    let resps: Vec<StemResponse> = batch
        .stems
        .iter()
        .map(|s| adapter.render_stem(s).unwrap())
        .collect();
    let solved = solve_from_responses_with_options(
        manifest,
        &[(&batch, &resps)],
        None,
        SolverOptions::fast_threshold_stop(),
    )
    .unwrap();
    let view = DnamProjView::from_bytes(&solved.proj_bytes, &crypto).unwrap();
    let star = view
        .manifest
        .stems_registry
        .iter()
        .find(|s| s.enabled && s.is_star_center)
        .unwrap();
    let ep = star.extracted_physics.as_ref().unwrap();
    assert!(
        ep.lfo_freqs_hz
            .iter()
            .any(|&f| (f64::from(f) - 1.3).abs() < 0.20),
        "missing extracted LFO 1.3 Hz in {:?}",
        ep.lfo_freqs_hz
    );
    let phys_skew_0 = star
        .user_metadata
        .get("phys_lfo_skew_0")
        .and_then(|v| v.as_f64())
        .unwrap_or(0.0);
    assert!(
        phys_skew_0 < 0.0,
        "expected negative phys_lfo_skew_0, got {phys_skew_0}"
    );
    let dbin_bytes = export_runtime_dnam_bin(&solved.proj_bytes, Some(Tier::Ultra)).unwrap();
    let dbin = DnamBinView::parse(&dbin_bytes).unwrap();
    assert!(dbin.arena0.control_bus_lite.lfo_dphi_train[0].get() > 0.0);
    let wire_skew = fp16_to_f32(dbin.arena0.control_bus_lite.lfo_skew_fp16[0].get());
    assert!(
        wire_skew < 0.0,
        "expected negative lfo_skew_fp16[0], got {wire_skew}"
    );
}

#[test]
fn test_t2_leslie122_control_bus_plumbing_fast() {
    let crypto = DefaultCryptoProvider::default();
    let model = direct_t1_matrix::Leslie122Target::new(0.8, 6.7, true);
    let manifest = manifest_for_fixture(&model, 0);
    let batch = generate_stimulus_batch(
        &manifest,
        &BatchStimulusOptions {
            sample_rate_hz: 48_000,
            topology_mode: TopologyProbeMode::TrueStereo2To2,
            prefer_mode_b: false,
            master_seed: 0xBB00_1001,
        },
    )
    .unwrap();
    let mut adapter = BlackBoxDistillationAdapter::from_model(model);
    let resps: Vec<StemResponse> = batch
        .stems
        .iter()
        .map(|s| adapter.render_stem(s).unwrap())
        .collect();
    let solved = solve_from_responses_with_options(
        manifest,
        &[(&batch, &resps)],
        None,
        SolverOptions::fast_threshold_stop(),
    )
    .unwrap();
    let view = DnamProjView::from_bytes(&solved.proj_bytes, &crypto).unwrap();
    let inpc_raw = view.chunk_slice(ProjChunkKind::Inpc, 0).unwrap();
    assert_eq!(inpc_raw.len(), 768_640);
    verify_proj_inpc_capsule(inpc_raw).unwrap();
    let star = view
        .manifest
        .stems_registry
        .iter()
        .find(|s| s.enabled && s.is_star_center)
        .unwrap();
    let ep = star.extracted_physics.as_ref().unwrap();
    assert_eq!(ep.lfo_freqs_hz.len(), 2, "got {:?}", ep.lfo_freqs_hz);
    assert!(
        [0.8_f64, 6.7].iter().all(|&w| ep
            .lfo_freqs_hz
            .iter()
            .any(|&f| (f64::from(f) - w).abs() <= 0.15)),
        "Leslie122 T2 got {:?}",
        ep.lfo_freqs_hz
    );
    let dbin_bytes = export_runtime_dnam_bin(&solved.proj_bytes, Some(Tier::Ultra)).unwrap();
    let dbin = DnamBinView::parse(&dbin_bytes).unwrap();
    assert!(dbin.arena0.control_bus_lite.lfo_dphi_train[0].get() > 0.0);
    assert!(dbin.arena0.control_bus_lite.lfo_dphi_train[1].get() > 0.0);
}

#[test]
fn test_t2_chain07_polyrhythm_and_inertia_plumbing_fast() {
    let crypto = DefaultCryptoProvider::default();
    let model = Chain07StereoChorusAndRotary::new();
    let manifest = manifest_for_fixture(&model, 0);
    let batch = generate_stimulus_batch(
        &manifest,
        &BatchStimulusOptions {
            sample_rate_hz: 48_000,
            topology_mode: TopologyProbeMode::TrueStereo2To2,
            prefer_mode_b: false,
            master_seed: 0xC707_1001,
        },
    )
    .unwrap();
    let mut adapter = BlackBoxDistillationAdapter::from_model(model);
    let resps: Vec<StemResponse> = batch
        .stems
        .iter()
        .map(|s| adapter.render_stem(s).unwrap())
        .collect();
    let solved = solve_from_responses_with_options(
        manifest,
        &[(&batch, &resps)],
        None,
        SolverOptions::fast_threshold_stop(),
    )
    .unwrap();
    let view = DnamProjView::from_bytes(&solved.proj_bytes, &crypto).unwrap();
    let star = view
        .manifest
        .stems_registry
        .iter()
        .find(|s| s.enabled && s.is_star_center)
        .unwrap();
    let ep = star.extracted_physics.as_ref().unwrap();
    assert!(
        ep.lfo_freqs_hz.len() == 3
            && [0.8_f64, 2.0, 3.0].iter().all(|&w| ep
                .lfo_freqs_hz
                .iter()
                .any(|&f| (f64::from(f) - w).abs() <= 0.16)),
        "Chain07 T2 got {:?}",
        ep.lfo_freqs_hz
    );
    let dbin_bytes = export_runtime_dnam_bin(&solved.proj_bytes, Some(Tier::Ultra)).unwrap();
    let dbin = DnamBinView::parse(&dbin_bytes).unwrap();
    assert!(dbin.arena0.control_bus_lite.lfo_dphi_train[0].get() > 0.0);
    let mut gra_base = GraBaseWeights::zeros(GraTierProfile::Lite);
    let mut gra_ultra = GraUltraWeights::zeros(GraTierProfile::Ultra);
    let mut has_ultra = false;
    decode_gra_weights(
        &dbin.arena0.control_bus_lite,
        dbin.arena3.map(|a| &a.control_bus_ultra_delta),
        dbin.cp1_overflow,
        &mut gra_base,
        &mut gra_ultra,
        &mut has_ultra,
    )
    .unwrap();
    assert!(gra_base.dyn_gate.lfo_dphi_train_ext[0] > 0.0);
    assert!(gra_base.dyn_gate.lfo_active_mask != 0);
}

#[test]
fn test_t2_chain01_chain09_static_ti_zero_lfo_plumbing_fast() {
    let crypto = DefaultCryptoProvider::default();
    fn assert_static<M: dnam_fixtures::BlackBoxModel>(
        crypto: &DefaultCryptoProvider,
        model: M,
        mode: TopologyProbeMode,
        expected_inpc_bytes: usize,
        seed: u64,
    ) {
        let manifest = manifest_for_fixture(&model, 0);
        let batch = generate_stimulus_batch(
            &manifest,
            &BatchStimulusOptions {
                sample_rate_hz: 48_000,
                topology_mode: mode,
                prefer_mode_b: false,
                master_seed: seed,
            },
        )
        .unwrap();
        let mut adapter = BlackBoxDistillationAdapter::from_model(model);
        let resps: Vec<StemResponse> = batch
            .stems
            .iter()
            .map(|s| adapter.render_stem(s).unwrap())
            .collect();
        let solved = solve_from_responses_with_options(
            manifest,
            &[(&batch, &resps)],
            None,
            SolverOptions::fast_threshold_stop(),
        )
        .unwrap();
        let view = DnamProjView::from_bytes(&solved.proj_bytes, crypto).unwrap();
        let inpc_raw = view.chunk_slice(ProjChunkKind::Inpc, 0).unwrap();
        assert_eq!(inpc_raw.len(), expected_inpc_bytes);
        verify_proj_inpc_capsule(inpc_raw).unwrap();
        let star = view
            .manifest
            .stems_registry
            .iter()
            .find(|s| s.enabled && s.is_star_center)
            .unwrap();
        let ep = star.extracted_physics.as_ref().unwrap();
        assert!(ep.lfo_freqs_hz.is_empty(), "got {:?}", ep.lfo_freqs_hz);
        let dbin_bytes = export_runtime_dnam_bin(&solved.proj_bytes, Some(Tier::Ultra)).unwrap();
        let dbin = DnamBinView::parse(&dbin_bytes).unwrap();
        assert_eq!(dbin.arena0.control_bus_lite.lfo_dphi_train[0].get(), 0.0);
        assert_eq!(dbin.arena0.control_bus_lite.lfo_dphi_train[1].get(), 0.0);
    }
    assert_static(
        &crypto,
        Chain01SymmetricOd::new(),
        TopologyProbeMode::Mono1To1,
        384_640,
        0x51A0_2001,
    );
    assert_static(
        &crypto,
        Chain09La2aOpticalCompressor::new(),
        TopologyProbeMode::Mono1To1,
        384_640,
        0x51A0_2002,
    );
}
