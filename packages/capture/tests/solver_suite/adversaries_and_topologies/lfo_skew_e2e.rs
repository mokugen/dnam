#![forbid(unsafe_code)]

#[path = "lfo_skew_e2e/direct_t1_matrix.rs"]
mod direct_t1_matrix;
#[path = "lfo_skew_e2e/direct_t1_models.rs"]
mod direct_t1_models;
#[path = "lfo_skew_e2e/targets.rs"]
pub(crate) mod targets;

use dnam_capture::proj::{
    DnamProjView, ProjChunkKind, export_runtime_dnam_bin, verify_proj_inpc_capsule,
};
use dnam_capture::stimulus::{BatchStimulusOptions, TopologyProbeMode, generate_stimulus_batch};
use dnam_capture::{
    DistillationTarget, SolverOptions, StemResponse, solve_from_responses_with_options,
};
use dnam_engine::Tier;
use dnam_engine::provenance::DefaultCryptoProvider;
use dnam_fixtures::{
    Chain01SymmetricOd, Chain07StereoChorusAndRotary, Chain09La2aOpticalCompressor,
};
use dnam_kernels::fp16_to_f32;
use dnam_train::GraParamsF64;
use dnam_vm::bin::DnamBinView;

use super::{BlackBoxDistillationAdapter, manifest_for_fixture};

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
    assert!(dbin.arena0.control_bus.lfo_base_hz[0].get() > 0.0);
    let wire_skew = fp16_to_f32(dbin.arena0.control_bus.lfo_skew_fp16[0].get());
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
    assert!(dbin.arena0.control_bus.lfo_base_hz[0].get() > 0.0);
    assert!(dbin.arena0.control_bus.lfo_base_hz[1].get() > 0.0);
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
    assert!(dbin.arena0.control_bus.lfo_base_hz[0].get() > 0.0);
    let gra = GraParamsF64::from_wire(&dbin.arena0.control_bus).unwrap();
    assert!(gra.lfo_base_hz[2] > 0.0);
    assert!(gra.mat.dyn_gate.lfo_active_mask != 0);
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
        assert_eq!(dbin.arena0.control_bus.lfo_base_hz[0].get(), 0.0);
        assert_eq!(dbin.arena0.control_bus.lfo_base_hz[1].get(), 0.0);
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
