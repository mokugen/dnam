#![forbid(unsafe_code)]
//! `T4` `CPU <-> wgpu` 3-level qualification and direct holdout waveform parity across all `18/18`
//! canonical signal chains (`Chain-01..18`).

use dnam_capture::solver::{ComputeBackendPreference, canonical_eval_warmup};
use dnam_engine::schema::DnamError;
use dnam_fixtures::{
    BlackBoxModel, Chain01SymmetricOd, Chain02GatedAsymmetricFuzz, Chain03ParallelCleanBlend,
    Chain04TubeAmpFmv4x12, Chain05PureLtiCabAndRoom, Chain06EnvelopeResonantSvf,
    Chain07StereoChorusAndRotary, Chain08LongBbdEchoAnd30sShimmer, Chain09La2aOpticalCompressor,
    Chain10Oc2OctaveDividerAndRingMod, Chain11BiAmpBassAndOutputIron, Chain12FullEndToEndStereoRig,
    Chain12RigMode, Chain13TriBandVcaCompressor, Chain14TriBandCompDistortion,
    Chain15TubeAmpHeadDi, Chain16GranularPitchShimmer, Chain17BarberpoleSweep,
    Chain18ZohQuantizerBitcrusher,
};

use super::super::adapter::infer_topology_mode;
use super::super::excitations::{
    build_unseen_control_vectors, build_unseen_holdout_excitation_48k,
};
use super::super::harness::{
    LevelEvaluationReport, QualifyConfig, assert_qualification_passed,
    qualify_fixture_3level_with_proj, render_dnam_tiers,
};

const MAX_BACKEND_PHASE_LOCK_DELTA_DB: f64 = 0.25;
const MAX_BACKEND_WAVEFORM_NMSE_DB: f64 = -20.0;

fn assert_ultra_phase_lock_parity(
    fixture_id: &str,
    level_label: &str,
    cpu_eval: &LevelEvaluationReport,
    gpu_eval: &LevelEvaluationReport,
) {
    assert_eq!(
        cpu_eval.tiers_by_channel.len(),
        gpu_eval.tiers_by_channel.len(),
        "{fixture_id} {level_label} channel count mismatch"
    );
    for (ch, (c_row, g_row)) in cpu_eval
        .tiers_by_channel
        .iter()
        .zip(gpu_eval.tiers_by_channel.iter())
        .enumerate()
    {
        let cpu_db = c_row[3].summary.domains.phase_lock_db;
        let gpu_db = g_row[3].summary.domains.phase_lock_db;
        let delta = (cpu_db - gpu_db).abs();
        assert!(
            delta <= MAX_BACKEND_PHASE_LOCK_DELTA_DB,
            "{fixture_id} {level_label} ch{ch} Ultra phase_lock_db CPU={cpu_db:.3} dB vs Wgpu={gpu_db:.3} dB (delta={delta:.3} > {MAX_BACKEND_PHASE_LOCK_DELTA_DB:.2} dB)"
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn assert_rendered_waveform_parity(
    fixture_id: &str,
    level_label: &str,
    cpu_proj: &[u8],
    gpu_proj: &[u8],
    n_out: usize,
    dry_l: &[f32],
    dry_r: Option<&[f32]>,
    ctrls: &[f32],
    warmup: usize,
) {
    let cpu_render = render_dnam_tiers(cpu_proj, n_out, dry_l, dry_r, ctrls, warmup, false)
        .unwrap_or_else(|e| panic!("{fixture_id} {level_label} CPU render failed: {e:?}"));
    let gpu_render = render_dnam_tiers(gpu_proj, n_out, dry_l, dry_r, ctrls, warmup, false)
        .unwrap_or_else(|e| panic!("{fixture_id} {level_label} Wgpu render failed: {e:?}"));
    for ch in 0..n_out.clamp(1, 2) {
        let c_sig = &cpu_render.models_by_channel[ch][3];
        let g_sig = &gpu_render.models_by_channel[ch][3];
        let len = c_sig.len().min(g_sig.len());
        assert!(
            len > warmup + 8,
            "{fixture_id} {level_label} render too short"
        );
        let mut sig_e = 0.0_f64;
        let mut err_e = 0.0_f64;
        for i in warmup..len {
            let cv = c_sig[i];
            let gv = g_sig[i];
            assert!(
                cv.is_finite() && gv.is_finite(),
                "{fixture_id} {level_label} ch{ch} non-finite sample at {i}"
            );
            let d = cv - gv;
            sig_e += cv * cv;
            err_e += d * d;
        }
        if sig_e > 1.0e-12 {
            let nmse_db = 10.0 * (err_e / sig_e).max(1.0e-18).log10();
            assert!(
                nmse_db < MAX_BACKEND_WAVEFORM_NMSE_DB,
                "{fixture_id} {level_label} ch{ch} CPU vs Wgpu waveform NMSE {nmse_db:.2} dB >= {MAX_BACKEND_WAVEFORM_NMSE_DB:.1} dB"
            );
        } else {
            assert!(
                err_e <= 1.0e-10,
                "{fixture_id} {level_label} ch{ch} silent diff energy {err_e:.3e} > 1e-10"
            );
        }
    }
}

fn verify_chain_cpu_vs_wgpu_parity<M: BlackBoxModel>(factory: fn() -> M, expected_id: &str) {
    ComputeBackendPreference::Cpu
        .resolve_runner()
        .expect("CPU backend must resolve");

    if !cfg!(feature = "gpu-wgpu") {
        let err = ComputeBackendPreference::Wgpu
            .resolve_runner()
            .expect_err("Wgpu without gpu-wgpu feature must fail closed");
        assert!(matches!(err, DnamError::SchemaValidationError(_)));
        return;
    }

    ComputeBackendPreference::Wgpu
        .resolve_runner()
        .unwrap_or_else(|err| {
            panic!("T4 fail-closed Wgpu runner unavailable for {expected_id}: {err:?}")
        });

    let cfg = |backend| QualifyConfig {
        allow_diag_stop_after_l2: false,
        ..QualifyConfig::canonical(backend)
    };
    let cpu_out = qualify_fixture_3level_with_proj(factory, cfg(ComputeBackendPreference::Cpu));
    let gpu_out = qualify_fixture_3level_with_proj(factory, cfg(ComputeBackendPreference::Wgpu));

    assert_eq!(cpu_out.report.fixture_id, expected_id);
    assert_eq!(gpu_out.report.fixture_id, expected_id);
    assert_eq!(cpu_out.l1_proj_bytes, cpu_out.l2_proj_bytes);
    assert_eq!(gpu_out.l1_proj_bytes, gpu_out.l2_proj_bytes);
    assert_qualification_passed(&cpu_out.report);
    assert_qualification_passed(&gpu_out.report);

    assert_ultra_phase_lock_parity(
        expected_id,
        "L1",
        &cpu_out.report.level1,
        &gpu_out.report.level1,
    );
    assert_ultra_phase_lock_parity(
        expected_id,
        "L2",
        &cpu_out.report.level2,
        &gpu_out.report.level2,
    );

    let probe_model = factory();
    let meta = probe_model.metadata();
    let topo = infer_topology_mode(&probe_model);
    let n_out = probe_model.num_outputs().clamp(1, 2);
    let (dry_l, dry_r) = build_unseen_holdout_excitation_48k(0x5434_5747_5055_0001, topo, 16_384);
    let warmup = canonical_eval_warmup(dry_l.len());

    assert_rendered_waveform_parity(
        expected_id,
        "L2",
        &cpu_out.l2_proj_bytes,
        &gpu_out.l2_proj_bytes,
        n_out,
        &dry_l,
        dry_r.as_deref(),
        &[],
        warmup,
    );

    let unseen = build_unseen_control_vectors(&meta);
    if !unseen.is_empty() {
        let cpu_l3 = cpu_out
            .report
            .level3
            .as_ref()
            .expect("CPU L3 must execute for P > 0");
        let gpu_l3 = gpu_out
            .report
            .level3
            .as_ref()
            .expect("Wgpu L3 must execute for P > 0");
        assert_eq!(cpu_l3.len(), gpu_l3.len());
        for (c_row, g_row) in cpu_l3.iter().zip(gpu_l3.iter()) {
            assert_eq!(c_row.label, g_row.label);
            assert_ultra_phase_lock_parity(
                expected_id,
                &format!("L3:{}", c_row.label),
                &c_row.eval,
                &g_row.eval,
            );
        }
        let cpu_l3_proj = cpu_out
            .l3_proj_bytes
            .as_deref()
            .expect("CPU L3 .dnam-proj required for P > 0");
        let gpu_l3_proj = gpu_out
            .l3_proj_bytes
            .as_deref()
            .expect("Wgpu L3 .dnam-proj required for P > 0");
        for setting in &unseen {
            assert_rendered_waveform_parity(
                expected_id,
                &format!("L3:{}", setting.label),
                cpu_l3_proj,
                gpu_l3_proj,
                n_out,
                &dry_l,
                dry_r.as_deref(),
                &setting.control_values,
                warmup,
            );
        }
    }
}

#[test]
#[ignore = "T4 CPU <-> wgpu parity; run via moon run capture:qualify"]
fn test_t4_cpu_vs_wgpu_chain01_symmetric_od() {
    verify_chain_cpu_vs_wgpu_parity(Chain01SymmetricOd::new, "Chain-01-Symmetric-OD");
}

#[test]
#[ignore = "T4 CPU <-> wgpu parity; run via moon run capture:qualify"]
fn test_t4_cpu_vs_wgpu_chain02_gated_fuzz() {
    verify_chain_cpu_vs_wgpu_parity(
        Chain02GatedAsymmetricFuzz::new,
        "Chain-02-Gated-Asymmetric-Fuzz",
    );
}

#[test]
#[ignore = "T4 CPU <-> wgpu parity; run via moon run capture:qualify"]
fn test_t4_cpu_vs_wgpu_chain03_parallel_clean() {
    verify_chain_cpu_vs_wgpu_parity(
        Chain03ParallelCleanBlend::new,
        "Chain-03-Parallel-Clean-Blend",
    );
}

#[test]
#[ignore = "T4 CPU <-> wgpu parity; run via moon run capture:qualify"]
fn test_t4_cpu_vs_wgpu_chain04_tube_amp_fmv() {
    verify_chain_cpu_vs_wgpu_parity(Chain04TubeAmpFmv4x12::new, "Chain-04-Tube-Amp-FMV-4x12");
}

#[test]
#[ignore = "T4 CPU <-> wgpu parity; run via moon run capture:qualify"]
fn test_t4_cpu_vs_wgpu_chain05_lti_cab_room() {
    verify_chain_cpu_vs_wgpu_parity(
        Chain05PureLtiCabAndRoom::new,
        "Chain-05-Pure-LTI-Cab-And-Room",
    );
}

#[test]
#[ignore = "T4 CPU <-> wgpu parity; run via moon run capture:qualify"]
fn test_t4_cpu_vs_wgpu_chain06_env_resonant_svf() {
    verify_chain_cpu_vs_wgpu_parity(
        Chain06EnvelopeResonantSvf::new,
        "Chain-06-Envelope-Resonant-SVF",
    );
}

#[test]
#[ignore = "T4 CPU <-> wgpu parity; run via moon run capture:qualify"]
fn test_t4_cpu_vs_wgpu_chain07_chorus_rotary() {
    verify_chain_cpu_vs_wgpu_parity(
        Chain07StereoChorusAndRotary::new,
        "Chain-07-Stereo-Chorus-And-Rotary",
    );
}

#[test]
#[ignore = "T4 CPU <-> wgpu parity; run via moon run capture:qualify"]
fn test_t4_cpu_vs_wgpu_chain08_bbd_shimmer() {
    verify_chain_cpu_vs_wgpu_parity(
        Chain08LongBbdEchoAnd30sShimmer::new,
        "Chain-08-Long-BBD-Echo-And-30s-Shimmer",
    );
}

#[test]
#[ignore = "T4 CPU <-> wgpu parity; run via moon run capture:qualify"]
fn test_t4_cpu_vs_wgpu_chain09_la2a_comp() {
    verify_chain_cpu_vs_wgpu_parity(
        Chain09La2aOpticalCompressor::new,
        "Chain-09-LA2A-Optical-Compressor",
    );
}

#[test]
#[ignore = "T4 CPU <-> wgpu parity; run via moon run capture:qualify"]
fn test_t4_cpu_vs_wgpu_chain10_oc2_ring_mod() {
    verify_chain_cpu_vs_wgpu_parity(
        Chain10Oc2OctaveDividerAndRingMod::new,
        "Chain-10-OC2-Octave-Divider-And-RingMod",
    );
}

#[test]
#[ignore = "T4 CPU <-> wgpu parity; run via moon run capture:qualify"]
fn test_t4_cpu_vs_wgpu_chain11_biamp_bass_iron() {
    verify_chain_cpu_vs_wgpu_parity(
        Chain11BiAmpBassAndOutputIron::new,
        "Chain-11-BiAmp-Bass-And-Output-Iron",
    );
}

#[test]
#[ignore = "T4 CPU <-> wgpu parity; run via moon run capture:qualify"]
fn test_t4_cpu_vs_wgpu_chain12_full_rig_parametric() {
    verify_chain_cpu_vs_wgpu_parity(
        || Chain12FullEndToEndStereoRig::new(Chain12RigMode::Parametric16),
        "Chain-12-Full-EndToEnd-Stereo-Rig-P16",
    );
}

#[test]
#[ignore = "T4 CPU <-> wgpu parity; run via moon run capture:qualify"]
fn test_t4_cpu_vs_wgpu_chain13_triband_vca_comp() {
    verify_chain_cpu_vs_wgpu_parity(
        Chain13TriBandVcaCompressor::new,
        "Chain-13-TriBand-VCA-Compressor",
    );
}

#[test]
#[ignore = "T4 CPU <-> wgpu parity; run via moon run capture:qualify"]
fn test_t4_cpu_vs_wgpu_chain14_triband_comp_distortion() {
    verify_chain_cpu_vs_wgpu_parity(
        Chain14TriBandCompDistortion::new,
        "Chain-14-TriBand-Comp-Distortion",
    );
}

#[test]
#[ignore = "T4 CPU <-> wgpu parity; run via moon run capture:qualify"]
fn test_t4_cpu_vs_wgpu_chain15_tube_amp_head_di() {
    verify_chain_cpu_vs_wgpu_parity(Chain15TubeAmpHeadDi::new, "Chain-15-Tube-Amp-Head-DI");
}

#[test]
#[ignore = "T4 CPU <-> wgpu parity; run via moon run capture:qualify"]
fn test_t4_cpu_vs_wgpu_chain16_granular_pitch_shimmer() {
    verify_chain_cpu_vs_wgpu_parity(
        Chain16GranularPitchShimmer::new,
        "Chain-16-Granular-Pitch-Shimmer",
    );
}

#[test]
#[ignore = "T4 CPU <-> wgpu parity; run via moon run capture:qualify"]
fn test_t4_cpu_vs_wgpu_chain17_barberpole_sweep() {
    verify_chain_cpu_vs_wgpu_parity(Chain17BarberpoleSweep::new, "Chain-17-Barberpole-Sweep");
}

#[test]
#[ignore = "T4 CPU <-> wgpu parity; run via moon run capture:qualify"]
fn test_t4_cpu_vs_wgpu_chain18_zoh_bitcrusher() {
    verify_chain_cpu_vs_wgpu_parity(
        Chain18ZohQuantizerBitcrusher::new,
        "Chain-18-ZOH-Quantizer-Bitcrusher",
    );
}
