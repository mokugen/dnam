#![forbid(unsafe_code)]
//! Downstream parallel qualification Shard A (`Chain-01, 02, 03, 05, 14, 18`: nonlinear drives,
//! bitcrusher, tri-band comp-distortion, and `P == 0` pure LTI cab + room) evaluated through the
//! unified 1-capture SONA v5.0 symmetric 6-level (`L1`–`L6`) qualification harness.

use dnam_capture::solver::ComputeBackendPreference;
use dnam_fixtures::{
    BlackBoxModel, Chain01SymmetricOd, Chain02GatedAsymmetricFuzz, Chain03ParallelCleanBlend,
    Chain05PureLtiCabAndRoom, Chain14TriBandCompDistortion, Chain18ZohQuantizerBitcrusher,
};

use super::harness::{QualifyConfig, assert_qualification_passed, qualify_fixture_v5};

fn run_shard_a_chain<M: BlackBoxModel>(
    factory: fn() -> M,
    expected_id: &str,
    expect_zero_controls: bool,
) {
    let cfg = QualifyConfig::canonical(ComputeBackendPreference::Cpu);
    let max_lvl = cfg.effective_max_level();
    let report = qualify_fixture_v5(factory, cfg);
    assert_eq!(report.fixture_id, expected_id);
    assert_eq!(report.max_evaluated_level, max_lvl);
    if expect_zero_controls {
        assert_eq!(report.num_controls, 0);
        assert!(report.level3.is_none(), "P=0 chain must omit Level 3");
        assert!(report.level4.is_none(), "P=0 chain must omit Level 4");
        assert!(report.level5.is_none(), "P=0 chain must omit Level 5");
        assert!(report.level6.is_none(), "P=0 chain must omit Level 6");
    } else {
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
    }
    assert_qualification_passed(&report);
}

#[test]
#[ignore = "SONA v5.0 Shard A L1-L6 qualification; run via moon run capture:qualify"]
fn test_shard_a_chain01_symmetric_od() {
    // verify[train.pipeline.physics-probe]
    // verify[train.pipeline.fixtures-matrix]
    run_shard_a_chain(Chain01SymmetricOd::new, "Chain-01-Symmetric-OD", false);
}

#[test]
#[ignore = "SONA v5.0 Shard A L1-L6 qualification; run via moon run capture:qualify"]
fn test_shard_a_chain02_gated_asymmetric_fuzz() {
    // verify[train.pipeline.fixtures-matrix]
    run_shard_a_chain(
        Chain02GatedAsymmetricFuzz::new,
        "Chain-02-Gated-Asymmetric-Fuzz",
        false,
    );
}

#[test]
#[ignore = "SONA v5.0 Shard A L1-L6 qualification; run via moon run capture:qualify"]
fn test_shard_a_chain03_parallel_clean_blend() {
    // verify[train.pipeline.fixtures-matrix]
    run_shard_a_chain(
        Chain03ParallelCleanBlend::new,
        "Chain-03-Parallel-Clean-Blend",
        false,
    );
}

#[test]
#[ignore = "SONA v5.0 Shard A L1-L2 P=0 LTI qualification; run via moon run capture:qualify"]
fn test_shard_a_chain05_pure_lti_cab_and_room() {
    // verify[train.pipeline.physics-probe]
    // verify[train.pipeline.fixtures-matrix]
    run_shard_a_chain(
        Chain05PureLtiCabAndRoom::new,
        "Chain-05-Pure-LTI-Cab-And-Room",
        true,
    );
}

#[test]
#[ignore = "SONA v5.0 Shard A L1-L6 qualification; run via moon run capture:qualify"]
fn test_shard_a_chain14_triband_comp_distortion() {
    // verify[train.pipeline.fixtures-matrix]
    run_shard_a_chain(
        Chain14TriBandCompDistortion::new,
        "Chain-14-TriBand-Comp-Distortion",
        false,
    );
}

#[test]
#[ignore = "SONA v5.0 Shard A L1-L6 qualification; run via moon run capture:qualify"]
fn test_shard_a_chain18_zoh_quantizer_bitcrusher() {
    // verify[train.pipeline.fixtures-matrix]
    run_shard_a_chain(
        Chain18ZohQuantizerBitcrusher::new,
        "Chain-18-ZOH-Quantizer-Bitcrusher",
        false,
    );
}
