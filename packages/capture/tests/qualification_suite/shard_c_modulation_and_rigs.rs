#![forbid(unsafe_code)]
//! Downstream parallel qualification Shard C (`Chain-06, 07, 08, 11, 12, 17`: envelope SVF,
//! stereo chorus & rotary, long BBD echo & 30 s shimmer, bi-amp bass & output iron, full `4CM`/`WDW`
//! `P = 16` stereo rig, and Barberpole sweep) evaluated through the unified 1-capture SONA v5.0
//! symmetric 6-level (`L1`–`L6`) qualification harness.

use dnam_capture::solver::ComputeBackendPreference;
use dnam_fixtures::{
    BlackBoxModel, Chain06EnvelopeResonantSvf, Chain07StereoChorusAndRotary,
    Chain08LongBbdEchoAnd30sShimmer, Chain11BiAmpBassAndOutputIron, Chain12FullEndToEndStereoRig,
    Chain12RigMode, Chain17BarberpoleSweep,
};

use super::harness::{
    FixtureQualificationReport, QualifyConfig, assert_qualification_passed, qualify_fixture_v5,
};

fn run_shard_c_chain<M, F>(factory: F, expected_id: &str) -> FixtureQualificationReport
where
    M: BlackBoxModel,
    F: Fn() -> M,
{
    let cfg = QualifyConfig::canonical(ComputeBackendPreference::Cpu);
    let max_lvl = cfg.effective_max_level();
    let report = qualify_fixture_v5(factory, cfg);
    assert_eq!(report.fixture_id, expected_id);
    assert_eq!(report.max_evaluated_level, max_lvl);
    assert!(report.num_controls > 0);
    if max_lvl < 3 {
        assert!(report.level3.is_none());
        assert!(report.level4.is_none());
    } else {
        assert!(report.level3.is_some());
        if max_lvl >= 4 {
            assert!(report.level4.is_some());
        }
    }
    if report.num_controls >= 2 && max_lvl >= 6 {
        assert!(report.level6.is_some());
    }
    assert_qualification_passed(&report);
    report
}

#[test]
#[ignore = "SONA v5.0 Shard C L1-L6 qualification; run via moon run capture:qualify"]
fn test_shard_c_chain06_envelope_resonant_svf() {
    // verify[train.pipeline.fixtures-matrix]
    let _ = run_shard_c_chain(
        Chain06EnvelopeResonantSvf::new,
        "Chain-06-Envelope-Resonant-SVF",
    );
}

#[test]
#[ignore = "SONA v5.0 Shard C L1-L6 qualification; run via moon run capture:qualify"]
fn test_shard_c_chain07_stereo_chorus_and_rotary() {
    // verify[train.pipeline.physics-probe]
    // verify[train.pipeline.fixtures-matrix]
    let _ = run_shard_c_chain(
        Chain07StereoChorusAndRotary::new,
        "Chain-07-Stereo-Chorus-And-Rotary",
    );
}

#[test]
#[ignore = "SONA v5.0 Shard C L1-L6 qualification; run via moon run capture:qualify"]
fn test_shard_c_chain08_long_bbd_echo_and_30s_shimmer() {
    // verify[train.pipeline.fixtures-matrix]
    let _ = run_shard_c_chain(
        Chain08LongBbdEchoAnd30sShimmer::new,
        "Chain-08-Long-BBD-Echo-And-30s-Shimmer",
    );
}

#[test]
#[ignore = "SONA v5.0 Shard C L1-L6 qualification; run via moon run capture:qualify"]
fn test_shard_c_chain11_biamp_bass_and_output_iron() {
    // verify[train.pipeline.fixtures-matrix]
    let _ = run_shard_c_chain(
        Chain11BiAmpBassAndOutputIron::new,
        "Chain-11-BiAmp-Bass-And-Output-Iron",
    );
}

#[test]
#[ignore = "SONA v5.0 Shard C L1-L6 P=16 WDW/4CM stereo rig qualification; run via moon run capture:qualify"]
fn test_shard_c_chain12_full_end_to_end_stereo_rig_p16() {
    // verify[train.pipeline.fixtures-matrix]
    let report = run_shard_c_chain(
        || Chain12FullEndToEndStereoRig::new(Chain12RigMode::Parametric16),
        "Chain-12-Full-EndToEnd-Stereo-Rig-P16",
    );
    assert_eq!(
        report.structural.wdw_4cm_partition_ok,
        Some(true),
        "Chain-12 stereo rig must pass 0-ULP s_cab + wet_delta WDW/4CM partition check"
    );
}

#[test]
#[ignore = "SONA v5.0 Shard C L1-L6 qualification; run via moon run capture:qualify"]
fn test_shard_c_chain17_barberpole_sweep() {
    // verify[train.pipeline.fixtures-matrix]
    let _ = run_shard_c_chain(Chain17BarberpoleSweep::new, "Chain-17-Barberpole-Sweep");
}
