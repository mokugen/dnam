#![forbid(unsafe_code)]
//! Downstream parallel qualification Shard B (`Chain-04, 09, 10, 13, 15, 16`: tube amps, optical
//! & tri-band VCA compressors, octave/ring-mod, and granular pitch shimmer) evaluated through the
//! unified 1-capture SONA v5.0 symmetric 6-level (`L1`–`L6`) qualification harness.

use dnam_capture::solver::ComputeBackendPreference;
use dnam_fixtures::{
    BlackBoxModel, Chain04TubeAmpFmv4x12, Chain09La2aOpticalCompressor,
    Chain10Oc2OctaveDividerAndRingMod, Chain13TriBandVcaCompressor, Chain15TubeAmpHeadDi,
    Chain16GranularPitchShimmer,
};

use super::harness::{QualifyConfig, assert_qualification_passed, qualify_fixture_v5};

fn run_shard_b_chain<M: BlackBoxModel>(factory: fn() -> M, expected_id: &str) {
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
}

#[test]
#[ignore = "SONA v5.0 Shard B L1-L6 qualification; run via moon run capture:qualify"]
fn test_shard_b_chain04_tube_amp_fmv_4x12() {
    // verify[train.pipeline.physics-probe]
    // verify[train.pipeline.fixtures-matrix]
    run_shard_b_chain(Chain04TubeAmpFmv4x12::new, "Chain-04-Tube-Amp-FMV-4x12");
}

#[test]
#[ignore = "SONA v5.0 Shard B L1-L6 qualification; run via moon run capture:qualify"]
fn test_shard_b_chain09_la2a_optical_compressor() {
    // verify[train.pipeline.fixtures-matrix]
    run_shard_b_chain(
        Chain09La2aOpticalCompressor::new,
        "Chain-09-LA2A-Optical-Compressor",
    );
}

#[test]
#[ignore = "SONA v5.0 Shard B L1-L6 qualification; run via moon run capture:qualify"]
fn test_shard_b_chain10_oc2_octave_divider_and_ringmod() {
    // verify[train.pipeline.fixtures-matrix]
    run_shard_b_chain(
        Chain10Oc2OctaveDividerAndRingMod::new,
        "Chain-10-OC2-Octave-Divider-And-RingMod",
    );
}

#[test]
#[ignore = "SONA v5.0 Shard B L1-L6 qualification; run via moon run capture:qualify"]
fn test_shard_b_chain13_triband_vca_compressor() {
    // verify[train.pipeline.fixtures-matrix]
    run_shard_b_chain(
        Chain13TriBandVcaCompressor::new,
        "Chain-13-TriBand-VCA-Compressor",
    );
}

#[test]
#[ignore = "SONA v5.0 Shard B L1-L6 qualification; run via moon run capture:qualify"]
fn test_shard_b_chain15_tube_amp_head_di() {
    // verify[train.pipeline.fixtures-matrix]
    run_shard_b_chain(Chain15TubeAmpHeadDi::new, "Chain-15-Tube-Amp-Head-DI");
}

#[test]
#[ignore = "SONA v5.0 Shard B L1-L6 qualification; run via moon run capture:qualify"]
fn test_shard_b_chain16_granular_pitch_shimmer() {
    // verify[train.pipeline.fixtures-matrix]
    run_shard_b_chain(
        Chain16GranularPitchShimmer::new,
        "Chain-16-Granular-Pitch-Shimmer",
    );
}
