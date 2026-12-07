#![forbid(unsafe_code)]
//! Phase B coupled-rig fixture qualification (`Waves 4–5`, `L1 -> L2 -> L3`, CPU) and `T4`
//! `192 kHz` multirate + `CPU <-> wgpu` certification tests.

#[path = "phase_b/wgpu_parity.rs"]
mod wgpu_parity;

use dnam_capture::metrics::certification::universal::{
    UniversalAllTiersUattSpec, certify_uatt_all_tiers_universal,
};
use dnam_capture::metrics::{MAX_TIER_LOUDNESS_STEP_LU, check_uatt_adjacent_monotone};
use dnam_capture::proj::bundle::{DnamProjView, export_runtime_dnam};
use dnam_capture::solver::{
    ComputeBackendPreference, canonical_eval_warmup, compute_integrated_lufs,
    star_center_control_values,
};
use dnam_capture::{
    AdaptiveTrainingOptions, DistillationTarget, StemStimulus, TopologyProbeMode,
    realign_fractional_kaiser64, resample_arbitrary_rate, train_adaptive_target,
};
use dnam_engine::provenance::DefaultCryptoProvider;
use dnam_engine::{DnamEngine, Tier};
use dnam_fixtures::{
    BlackBoxModel, Chain01SymmetricOd, Chain04TubeAmpFmv4x12, Chain11BiAmpBassAndOutputIron,
    Chain12FullEndToEndStereoRig, Chain12RigMode, Chain13TriBandVcaCompressor,
    Chain14TriBandCompDistortion, Chain15TubeAmpHeadDi, FixtureBitDepth,
};
use dnam_vm::math::DefaultMathBackend;

use super::adapter::{
    FixtureDistillationAdapter, build_parametric_manifest_for_model,
    measure_empirical_repeatability_at_setting,
};
use super::excitations::build_unseen_holdout_excitation_48k;
use super::harness::{
    QualifyConfig, assert_qualification_passed, extract_star_alignment, qualify_fixture_3level,
};

fn diag_stop_after_l2_enabled() -> bool {
    std::env::var("DNAM_DIAG_STOP_AFTER_L2")
        .is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
}

fn run_phase_b_chain<M: BlackBoxModel>(factory: fn() -> M, expected_id: &str) {
    let report = qualify_fixture_3level(
        factory,
        QualifyConfig::canonical(ComputeBackendPreference::Cpu),
    );
    assert_eq!(report.fixture_id, expected_id);
    assert!(report.num_controls > 0);
    if diag_stop_after_l2_enabled() {
        assert!(
            report.level3.is_none(),
            "DNAM_DIAG_STOP_AFTER_L2 must short-circuit Level 3"
        );
    } else {
        assert!(
            report.level3.is_some(),
            "P>0 fixture must execute Level 3 when DNAM_DIAG_STOP_AFTER_L2 is unset"
        );
    }
    assert_qualification_passed(&report);
}

#[test]
#[ignore = "Phase B Wave 4 qualification; run via moon run capture:qualify"]
fn test_wave4_b01_chain15_tube_amp_head_di() {
    run_phase_b_chain(Chain15TubeAmpHeadDi::new, "Chain-15-Tube-Amp-Head-DI");
}

#[test]
#[ignore = "Phase B Wave 4 qualification; run via moon run capture:qualify"]
fn test_wave4_b02_chain04_tube_amp_fmv() {
    run_phase_b_chain(Chain04TubeAmpFmv4x12::new, "Chain-04-Tube-Amp-FMV-4x12");
}

#[test]
#[ignore = "Phase B Wave 4 qualification; run via moon run capture:qualify"]
fn test_wave4_b03_chain13_triband_vca_comp() {
    run_phase_b_chain(
        Chain13TriBandVcaCompressor::new,
        "Chain-13-TriBand-VCA-Compressor",
    );
}

#[test]
#[ignore = "Phase B Wave 4 qualification; run via moon run capture:qualify"]
fn test_wave4_b04_chain14_triband_comp_distortion() {
    run_phase_b_chain(
        Chain14TriBandCompDistortion::new,
        "Chain-14-TriBand-Comp-Distortion",
    );
}

#[test]
#[ignore = "Phase B Wave 5 qualification; run via moon run capture:qualify"]
fn test_wave5_b05_chain11_biamp_bass_iron() {
    run_phase_b_chain(
        Chain11BiAmpBassAndOutputIron::new,
        "Chain-11-BiAmp-Bass-And-Output-Iron",
    );
}

#[test]
#[ignore = "Phase B Wave 5 qualification; run via moon run capture:qualify"]
fn test_wave5_b06_chain12_full_rig_parametric() {
    run_phase_b_chain(
        || Chain12FullEndToEndStereoRig::new(Chain12RigMode::Parametric16),
        "Chain-12-Full-EndToEnd-Stereo-Rig-P16",
    );
}

fn render_engine_drained(
    dnam_bytes: &[u8],
    tier: Tier,
    host_sr: u32,
    offline_bounce: bool,
    ctrls: &[f32],
    dry_in: &[f32],
    check_zero_dc: bool,
) -> Vec<f64> {
    let mut eng = DnamEngine::<DefaultMathBackend>::from_bytes_owned(dnam_bytes, tier, host_sr)
        .unwrap_or_else(|e| panic!("from_bytes_owned({tier:?}, {host_sr}) failed: {e:?}"));
    eng.set_offline_bounce(offline_bounce);
    eng.reset_to_dc_equilibrium();
    for (p, &v) in ctrls.iter().enumerate() {
        eng.set_control_immediate(p, v);
    }
    if check_zero_dc {
        for i in 0..256 {
            let yz = eng.step_frame_sona(0.0, 0.0, true);
            assert!(
                yz[0].is_finite() && yz[0].abs() < 1.0e-5,
                "zero-DC silence instability at {tier:?} {host_sr} Hz sample {i}: {}",
                yz[0]
            );
        }
        eng.reset_to_dc_equilibrium();
        for (p, &v) in ctrls.iter().enumerate() {
            eng.set_control_immediate(p, v);
        }
    }
    let lat = eng.latency_samples();
    let n = dry_in.len();
    let mut out = Vec::with_capacity(n);
    for i in 0..(n + lat) {
        let dl = if i < n { dry_in[i] } else { 0.0 };
        let y = eng.step_frame_sona(dl, dl, true);
        assert!(
            y[0].is_finite() && y[0].abs() < 16.0,
            "non-finite or runaway output at {tier:?} {host_sr} Hz bounce={offline_bounce}: {}",
            y[0]
        );
        if i >= lat {
            out.push(f64::from(y[0]));
        }
    }
    out
}

#[test]
#[ignore = "T4 192 kHz fixture SR invariance; run via moon run capture:qualify"]
fn test_t4_multirate_192khz_fixture_qualification() {
    let model = Chain01SymmetricOd::with_format(192_000, FixtureBitDepth::Float32);
    let manifest = build_parametric_manifest_for_model(&model);
    let mut adapter = FixtureDistillationAdapter::from_model(model);
    let opts = AdaptiveTrainingOptions {
        sample_rate_hz: 192_000,
        topology_mode: TopologyProbeMode::Mono1To1,
        ..AdaptiveTrainingOptions::default()
    };
    let trained = train_adaptive_target(manifest, &mut adapter, &opts)
        .expect("192 kHz Chain01 train_adaptive_target must succeed");

    let crypto = DefaultCryptoProvider::default();
    let view = DnamProjView::from_bytes(&trained.proj_bytes, &crypto).unwrap();
    let star_ctrls = star_center_control_values(&view.manifest);
    let align = extract_star_alignment(&trained.proj_bytes).unwrap();
    let prof = measure_empirical_repeatability_at_setting(
        &mut adapter,
        TopologyProbeMode::Mono1To1,
        &star_ctrls,
        (
            align.lag_samples,
            align.clock_drift_ppm,
            align.invert_l,
            align.invert_r,
        ),
    )[0];

    let (dry_48k, _) = build_unseen_holdout_excitation_48k(
        0x5434_3139_324B_0001,
        TopologyProbeMode::Mono1To1,
        48_000,
    );
    let dry_192k = resample_arbitrary_rate(&dry_48k, 48_000, 192_000, Some(192_000));
    let dry_192k_f64: Vec<f64> = dry_192k.iter().copied().map(f64::from).collect();
    let live_resp = adapter
        .render_stem(&StemStimulus {
            stem_id: "t4_192k_holdout".to_string(),
            sample_rate_hz: 192_000,
            in_1: dry_192k.clone(),
            in_2: None,
            in_3: None,
            in_4: None,
            control_values: star_ctrls.clone(),
            control_trajectories: None,
            freeze_transition_window: None,
        })
        .unwrap();
    let aligned_wet = realign_fractional_kaiser64(
        &live_resp.out_1,
        align.lag_samples,
        align.clock_drift_ppm,
        align.invert_l,
    );
    let tgt_192k: Vec<f64> = aligned_wet.into_iter().map(f64::from).collect();

    let tiers = [Tier::Lite, Tier::Full, Tier::Pro, Tier::Ultra];
    let mut rendered_tiers: [Vec<f64>; 4] = Default::default();
    for (idx, &tier) in tiers.iter().enumerate() {
        let tier_dnam = export_runtime_dnam(&trained.proj_bytes, Some(tier)).unwrap();
        rendered_tiers[idx] = render_engine_drained(
            &tier_dnam,
            tier,
            192_000,
            false,
            &star_ctrls,
            &dry_192k,
            true,
        );
    }
    let model_pairs: [(&[f64], &[f64]); 4] = [
        (&rendered_tiers[0], &rendered_tiers[0]),
        (&rendered_tiers[1], &rendered_tiers[1]),
        (&rendered_tiers[2], &rendered_tiers[2]),
        (&rendered_tiers[3], &rendered_tiers[3]),
    ];
    let warmup_192k = canonical_eval_warmup(dry_192k_f64.len());
    let summaries = certify_uatt_all_tiers_universal(UniversalAllTiersUattSpec {
        dry: &dry_192k_f64,
        target_l: &tgt_192k,
        target_r: &tgt_192k,
        models_lr: &model_pairs,
        profile: &prof,
        sample_rate_hz: 192_000.0,
        warmup_samples: warmup_192k,
        is_stereo: false,
        is_holdout: true,
    })
    .expect("192 kHz universal UATT evaluation must succeed");
    assert!(
        check_uatt_adjacent_monotone(&summaries),
        "192 kHz 4-tier UATT monotone non-regression failed: {summaries:?}"
    );
    assert!(
        summaries[3].domains.phase_lock_db < -10.0,
        "192 kHz Ultra phase_lock_db={} >= -10.0 dB",
        summaries[3].domains.phase_lock_db
    );
    assert!(
        summaries[3].domains.tone_ltas_db <= 1.125,
        "192 kHz Ultra tone_ltas_db={} > 1.125 dB",
        summaries[3].domains.tone_ltas_db
    );

    // Playback across all 5 host sample rates in both live (1x/2x) and 4x offline bounce modes.
    for host_sr in [44_100_u32, 48_000, 88_200, 96_000, 192_000] {
        let host_len = (host_sr as usize) / 2;
        let host_dry = resample_arbitrary_rate(&dry_48k[..24_000], 48_000, host_sr, Some(host_len));
        let host_warmup = canonical_eval_warmup(host_dry.len());
        let mut live_lufs = [0.0_f64; 4];
        let mut bounce_lufs = [0.0_f64; 4];
        for (idx, &tier) in tiers.iter().enumerate() {
            let tier_dnam = export_runtime_dnam(&trained.proj_bytes, Some(tier)).unwrap();
            for (bounce, dst_lufs) in [(false, &mut live_lufs), (true, &mut bounce_lufs)] {
                let y = render_engine_drained(
                    &tier_dnam,
                    tier,
                    host_sr,
                    bounce,
                    &star_ctrls,
                    &host_dry,
                    false,
                );
                let frames: Vec<[f32; 2]> = y[host_warmup..]
                    .iter()
                    .map(|&v| [v as f32, v as f32])
                    .collect();
                dst_lufs[idx] = compute_integrated_lufs(&frames, host_sr);
                assert!(
                    dst_lufs[idx].is_finite() && dst_lufs[idx] > -65.0,
                    "192k model silent/non-finite at host_sr={host_sr}, tier={tier:?}, bounce={bounce}: {}",
                    dst_lufs[idx]
                );
            }
        }
        for (mode_label, row) in [("live", &live_lufs), ("bounce_4x", &bounce_lufs)] {
            for t in 0..3 {
                let step_lu = (row[t + 1] - row[t]).abs();
                assert!(
                    step_lu <= MAX_TIER_LOUDNESS_STEP_LU,
                    "192k host_sr={host_sr} {mode_label} tier step {t}->{}: {step_lu:.4} > {MAX_TIER_LOUDNESS_STEP_LU:.2} LU ({row:?})",
                    t + 1
                );
            }
        }
        let bounce_delta = (live_lufs[3] - bounce_lufs[3]).abs();
        assert!(
            bounce_delta <= 0.25,
            "192k host_sr={host_sr} Ultra live ({:.3}) vs 4x bounce ({:.3}) LUFS delta {bounce_delta:.4} > 0.25 LU",
            live_lufs[3],
            bounce_lufs[3]
        );
    }
}
