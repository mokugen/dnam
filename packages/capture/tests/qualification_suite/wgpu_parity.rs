#![forbid(unsafe_code)]
//! Right-sized `T4` `CPU <-> wgpu` end-to-end `.dnam-proj` v5.0 & rendered holdout waveform
//! parity gate across 4 bounded representative signal chains (`Chain-01` nonlinear drive,
//! `Chain-05` `P == 0` LTI cab + room, `Chain-07` modulated spatial stereo, and `Chain-04`
//! multi-knob tube amp + 4x12).

use dnam_capture::proj::bundle::DnamProjView;
use dnam_capture::solver::{
    ComputeBackendPreference, canonical_eval_warmup, default_origin_control_values,
};
use dnam_engine::provenance::DefaultCryptoProvider;
use dnam_engine::schema::DnamError;
use dnam_fixtures::{
    BlackBoxModel, Chain01SymmetricOd, Chain04TubeAmpFmv4x12, Chain05PureLtiCabAndRoom,
    Chain07StereoChorusAndRotary,
};

use super::adapter::infer_topology_mode;
use super::excitations::{
    AuditedControlDomain, build_l4_single_knob_cases, build_l6_multi_knob_cases,
    build_unseen_holdout_excitation_48k,
};
use super::harness::{
    LevelEvaluationReport, ParametricCaseReport, QualifyConfig, qualify_fixture_v5_with_proj,
    render_dnam_tiers,
};
use super::oracle::ChainCertificationSpec;

const MAX_BACKEND_PHASE_LOCK_DELTA_DB: f64 = 0.25;
const MAX_BACKEND_UATT_SCORE_DELTA: f64 = 0.05;
const MAX_BACKEND_WAVEFORM_NMSE_DB: f64 = -20.0;

fn assert_level_backend_parity(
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
        for t in 0..4 {
            let cpu_db = c_row[t].summary.domains.phase_lock_db;
            let gpu_db = g_row[t].summary.domains.phase_lock_db;
            let delta_db = (cpu_db - gpu_db).abs();
            assert!(
                delta_db <= MAX_BACKEND_PHASE_LOCK_DELTA_DB,
                "{fixture_id} {level_label} ch{ch} {:?} phase_lock_db CPU={cpu_db:.3} dB vs Wgpu={gpu_db:.3} dB (delta={delta_db:.3} > {MAX_BACKEND_PHASE_LOCK_DELTA_DB:.2} dB)",
                c_row[t].tier
            );
            let cpu_sc = c_row[t].composite_score;
            let gpu_sc = g_row[t].composite_score;
            let delta_sc = (cpu_sc - gpu_sc).abs();
            assert!(
                delta_sc <= MAX_BACKEND_UATT_SCORE_DELTA,
                "{fixture_id} {level_label} ch{ch} {:?} UattScore CPU={cpu_sc:.4} vs Wgpu={gpu_sc:.4} (delta={delta_sc:.4} > {MAX_BACKEND_UATT_SCORE_DELTA:.2})",
                c_row[t].tier
            );
        }
    }
}

fn assert_parametric_cases_parity(
    fixture_id: &str,
    level_label: &str,
    cpu_cases: Option<&[ParametricCaseReport]>,
    gpu_cases: Option<&[ParametricCaseReport]>,
) {
    assert_eq!(
        cpu_cases.map(<[ParametricCaseReport]>::len),
        gpu_cases.map(<[ParametricCaseReport]>::len),
        "{fixture_id} {level_label} parametric case count mismatch"
    );
    if let (Some(cs), Some(gs)) = (cpu_cases, gpu_cases) {
        for (c_case, g_case) in cs.iter().zip(gs.iter()) {
            assert_eq!(c_case.label, g_case.label);
            assert_level_backend_parity(
                fixture_id,
                &format!("{level_label}:{}", c_case.label),
                &c_case.eval,
                &g_case.eval,
            );
        }
    }
}

struct WaveformParityCheck<'a> {
    fixture_id: &'a str,
    level_label: &'a str,
    cpu_proj: &'a [u8],
    gpu_proj: &'a [u8],
    n_out: usize,
    dry_l: &'a [f32],
    dry_r: Option<&'a [f32]>,
    ctrls: &'a [f32],
    warmup: usize,
}

fn assert_rendered_waveform_parity(chk: WaveformParityCheck<'_>) {
    let cpu_render = render_dnam_tiers(
        chk.cpu_proj,
        chk.n_out,
        chk.dry_l,
        chk.dry_r,
        chk.ctrls,
        chk.warmup,
        false,
    )
    .unwrap_or_else(|e| {
        panic!(
            "{} {} CPU render failed: {e:?}",
            chk.fixture_id, chk.level_label
        )
    });
    let gpu_render = render_dnam_tiers(
        chk.gpu_proj,
        chk.n_out,
        chk.dry_l,
        chk.dry_r,
        chk.ctrls,
        chk.warmup,
        false,
    )
    .unwrap_or_else(|e| {
        panic!(
            "{} {} Wgpu render failed: {e:?}",
            chk.fixture_id, chk.level_label
        )
    });
    for ch in 0..chk.n_out.clamp(1, 2) {
        for tier_idx in [0_usize, 3] {
            let c_sig = &cpu_render.models_by_channel[ch][tier_idx];
            let g_sig = &gpu_render.models_by_channel[ch][tier_idx];
            let len = c_sig.len().min(g_sig.len());
            assert!(
                len > chk.warmup + 8,
                "{} {} render too short",
                chk.fixture_id,
                chk.level_label
            );
            let mut sig_e = 0.0_f64;
            let mut err_e = 0.0_f64;
            for i in chk.warmup..len {
                let cv = c_sig[i];
                let gv = g_sig[i];
                assert!(
                    cv.is_finite() && gv.is_finite(),
                    "{} {} ch{ch} tier_idx={tier_idx} non-finite sample at {i}",
                    chk.fixture_id,
                    chk.level_label
                );
                let d = cv - gv;
                sig_e += cv * cv;
                err_e += d * d;
            }
            if sig_e > 1.0e-12 {
                let nmse_db = 10.0 * (err_e / sig_e).max(1.0e-18).log10();
                assert!(
                    nmse_db < MAX_BACKEND_WAVEFORM_NMSE_DB,
                    "{} {} ch{ch} tier_idx={tier_idx} CPU vs Wgpu waveform NMSE {nmse_db:.2} dB >= {MAX_BACKEND_WAVEFORM_NMSE_DB:.1} dB",
                    chk.fixture_id,
                    chk.level_label
                );
            } else {
                assert!(
                    err_e <= 1.0e-10,
                    "{} {} ch{ch} tier_idx={tier_idx} silent diff energy {err_e:.3e} > 1e-10",
                    chk.fixture_id,
                    chk.level_label
                );
            }
        }
    }
}

fn verify_bounded_cpu_vs_wgpu_e2e_parity<M: BlackBoxModel>(
    factory: fn() -> M,
    expected_id: &str,
    expect_zero_controls: bool,
    star_only_manifest: bool,
) {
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

    let eff_zero_controls = expect_zero_controls || star_only_manifest;
    let cfg = |backend| QualifyConfig {
        holdout_frames_48k: 4_096,
        max_level_override: Some(2),
        star_only_manifest,
        ..QualifyConfig::fast_self_test(backend)
    };
    let cpu_out = qualify_fixture_v5_with_proj(
        factory,
        cfg(ComputeBackendPreference::Cpu),
        ChainCertificationSpec::lite_default(),
    );
    let gpu_out = qualify_fixture_v5_with_proj(
        factory,
        cfg(ComputeBackendPreference::Wgpu),
        ChainCertificationSpec::lite_default(),
    );

    assert_eq!(cpu_out.report.fixture_id, expected_id);
    assert_eq!(gpu_out.report.fixture_id, expected_id);
    assert!(
        cpu_out.report.structural.core_container_invariants_ok,
        "{expected_id} CPU structural invariants failed: {:?}",
        cpu_out.report.structural.failure_reasons
    );
    assert!(
        gpu_out.report.structural.core_container_invariants_ok,
        "{expected_id} Wgpu structural invariants failed: {:?}",
        gpu_out.report.structural.failure_reasons
    );
    assert!(cpu_out.report.level1.zero_dc_ok && gpu_out.report.level1.zero_dc_ok);
    assert!(cpu_out.report.level2.zero_dc_ok && gpu_out.report.level2.zero_dc_ok);
    let cpu_lufs_step = cpu_out.report.level1.lufs_step_lu[0];
    let gpu_lufs_step = gpu_out.report.level1.lufs_step_lu[0];
    assert!(
        (cpu_lufs_step - gpu_lufs_step).abs() <= 0.01,
        "{expected_id} L1 cross-backend LUFS step mismatch: cpu={cpu_lufs_step:.4} vs wgpu={gpu_lufs_step:.4}"
    );

    if eff_zero_controls {
        assert_eq!(cpu_out.report.num_controls, 0);
        assert!(cpu_out.report.level3.is_none() && gpu_out.report.level3.is_none());
        if expect_zero_controls {
            assert!(
                cpu_out.report.structural.req_5_5_passband_parity_ok
                    && gpu_out.report.structural.req_5_5_passband_parity_ok,
                "{expected_id} pure LTI chain must clear REQ-5.5 < 0.06 dB Live 2x <-> Master 4x parity"
            );
            assert!(
                cpu_out.report.level1.lufs_ok.iter().all(|&ok| ok)
                    && gpu_out.report.level1.lufs_ok.iter().all(|&ok| ok),
                "{expected_id} pure LTI chain failed <= 0.05 LU cross-tier parity"
            );
        }
    } else {
        assert!(cpu_out.report.num_controls > 0);
        assert!(cpu_out.report.structural.ctlc_resolve_ms.is_some());
        assert!(gpu_out.report.structural.ctlc_resolve_ms.is_some());
    }

    assert_level_backend_parity(
        expected_id,
        "L1",
        &cpu_out.report.level1,
        &gpu_out.report.level1,
    );
    assert_level_backend_parity(
        expected_id,
        "L2",
        &cpu_out.report.level2,
        &gpu_out.report.level2,
    );
    assert_parametric_cases_parity(
        expected_id,
        "L3",
        cpu_out.report.level3.as_deref(),
        gpu_out.report.level3.as_deref(),
    );
    assert_parametric_cases_parity(
        expected_id,
        "L4",
        cpu_out.report.level4.as_deref(),
        gpu_out.report.level4.as_deref(),
    );
    assert_parametric_cases_parity(
        expected_id,
        "L5",
        cpu_out.report.level5.as_deref(),
        gpu_out.report.level5.as_deref(),
    );
    assert_parametric_cases_parity(
        expected_id,
        "L6",
        cpu_out.report.level6.as_deref(),
        gpu_out.report.level6.as_deref(),
    );

    let probe_model = factory();
    let topo = infer_topology_mode(&probe_model);
    let n_out = probe_model.num_outputs().clamp(1, 2);
    let (dry_l, dry_r) = build_unseen_holdout_excitation_48k(0x5434_5747_5055_0005, topo, 8_192);
    let warmup = canonical_eval_warmup(dry_l.len());
    let crypto = DefaultCryptoProvider::default();
    let cpu_view = DnamProjView::from_bytes(&cpu_out.proj_bytes, &crypto).unwrap();
    let star_ctrls = default_origin_control_values(&cpu_view.manifest);

    assert_rendered_waveform_parity(WaveformParityCheck {
        fixture_id: expected_id,
        level_label: "L2_ReferencePivot",
        cpu_proj: &cpu_out.proj_bytes,
        gpu_proj: &gpu_out.proj_bytes,
        n_out,
        dry_l: &dry_l,
        dry_r: dry_r.as_deref(),
        ctrls: &star_ctrls,
        warmup,
    });

    if !eff_zero_controls {
        let domain = AuditedControlDomain::from_proj_view(&cpu_view);
        if let Some(l4_case) = build_l4_single_knob_cases(&domain, 8_192)
            .into_iter()
            .find(|c| !c.is_continuous_sweep)
        {
            assert_rendered_waveform_parity(WaveformParityCheck {
                fixture_id: expected_id,
                level_label: &format!("L4_{}", l4_case.label),
                cpu_proj: &cpu_out.proj_bytes,
                gpu_proj: &gpu_out.proj_bytes,
                n_out,
                dry_l: &dry_l,
                dry_r: dry_r.as_deref(),
                ctrls: &l4_case.control_values,
                warmup,
            });
        }
        if let Some(l6_case) = build_l6_multi_knob_cases(&domain, 8_192)
            .into_iter()
            .find(|c| !c.is_continuous_sweep)
        {
            assert_rendered_waveform_parity(WaveformParityCheck {
                fixture_id: expected_id,
                level_label: &format!("L6_{}", l6_case.label),
                cpu_proj: &cpu_out.proj_bytes,
                gpu_proj: &gpu_out.proj_bytes,
                n_out,
                dry_l: &dry_l,
                dry_r: dry_r.as_deref(),
                ctrls: &l6_case.control_values,
                warmup,
            });
        }
    }
}

#[test]
#[ignore = "T4 bounded CPU <-> wgpu E2E parity (nonlinear drive + parametric GRA); run via moon run capture:qualify"]
fn test_cpu_vs_wgpu_e2e_chain01_symmetric_od() {
    // verify[train.pipeline.isomorphism-parity]
    verify_bounded_cpu_vs_wgpu_e2e_parity(
        Chain01SymmetricOd::new,
        "Chain-01-Symmetric-OD",
        false,
        false,
    );
}

#[test]
#[ignore = "T4 bounded CPU <-> wgpu E2E parity (P=0 LTI cab+room); run via moon run capture:qualify"]
fn test_cpu_vs_wgpu_e2e_chain05_lti_cab_room() {
    // verify[train.pipeline.isomorphism-parity]
    verify_bounded_cpu_vs_wgpu_e2e_parity(
        Chain05PureLtiCabAndRoom::new,
        "Chain-05-Pure-LTI-Cab-And-Room",
        true,
        false,
    );
}

#[test]
#[ignore = "T4 bounded CPU <-> wgpu E2E parity (modulated spatial stereo + Quad-LFO); run via moon run capture:qualify"]
fn test_cpu_vs_wgpu_e2e_chain07_chorus_rotary() {
    // verify[train.pipeline.isomorphism-parity]
    verify_bounded_cpu_vs_wgpu_e2e_parity(
        Chain07StereoChorusAndRotary::new,
        "Chain-07-Stereo-Chorus-And-Rotary",
        false,
        true,
    );
}

#[test]
#[ignore = "T4 bounded CPU <-> wgpu E2E parity (tube amp + 4x12 backbone); run via moon run capture:qualify"]
fn test_cpu_vs_wgpu_e2e_chain04_tube_amp_fmv() {
    // verify[train.pipeline.isomorphism-parity]
    verify_bounded_cpu_vs_wgpu_e2e_parity(
        Chain04TubeAmpFmv4x12::new,
        "Chain-04-Tube-Amp-FMV-4x12",
        false,
        true,
    );
}
