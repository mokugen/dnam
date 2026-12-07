#![forbid(unsafe_code)]
//! Phase A component-isolating fixture qualification tests (`Waves 1–3`, `L1 -> L2 -> L3`, CPU).

use dnam_capture::solver::ComputeBackendPreference;
use dnam_fixtures::{
    BlackBoxModel, Chain01SymmetricOd, Chain02GatedAsymmetricFuzz, Chain03ParallelCleanBlend,
    Chain05PureLtiCabAndRoom, Chain06EnvelopeResonantSvf, Chain07StereoChorusAndRotary,
    Chain08LongBbdEchoAnd30sShimmer, Chain09La2aOpticalCompressor,
    Chain10Oc2OctaveDividerAndRingMod, Chain16GranularPitchShimmer, Chain17BarberpoleSweep,
    Chain18ZohQuantizerBitcrusher,
};

use super::harness::{QualifyConfig, assert_qualification_passed, qualify_fixture_3level};

fn diag_stop_after_l2_enabled() -> bool {
    std::env::var("DNAM_DIAG_STOP_AFTER_L2")
        .is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
}

fn run_phase_a_chain<M: BlackBoxModel>(
    factory: fn() -> M,
    expected_id: &str,
    expect_zero_controls: bool,
) {
    let report = qualify_fixture_3level(
        factory,
        QualifyConfig::canonical(ComputeBackendPreference::Cpu),
    );
    assert_eq!(report.fixture_id, expected_id);
    if expect_zero_controls {
        assert_eq!(report.num_controls, 0);
        assert!(report.level3.is_none(), "P=0 fixture must skip Level 3");
    } else {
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
    }
    assert_qualification_passed(&report);
}

#[test]
#[ignore = "Phase A Wave 1 qualification; run via moon run capture:qualify"]
fn test_wave1_a01_chain05_lti_cab_room() {
    run_phase_a_chain(
        Chain05PureLtiCabAndRoom::new,
        "Chain-05-Pure-LTI-Cab-And-Room",
        true,
    );
}

#[test]
#[ignore = "Phase A Wave 1 qualification; run via moon run capture:qualify"]
fn test_wave1_a02_chain01_symmetric_od() {
    run_phase_a_chain(Chain01SymmetricOd::new, "Chain-01-Symmetric-OD", false);
}

#[test]
#[ignore = "Phase A Wave 1 qualification; run via moon run capture:qualify"]
fn test_wave1_a03_chain03_parallel_clean() {
    run_phase_a_chain(
        Chain03ParallelCleanBlend::new,
        "Chain-03-Parallel-Clean-Blend",
        false,
    );
}

#[test]
#[ignore = "Phase A Wave 1 qualification; run via moon run capture:qualify"]
fn test_wave1_a04_chain09_la2a_comp() {
    run_phase_a_chain(
        Chain09La2aOpticalCompressor::new,
        "Chain-09-LA2A-Optical-Compressor",
        false,
    );
}

#[test]
#[ignore = "Phase A Wave 1 qualification; run via moon run capture:qualify"]
fn test_wave1_a05_chain02_gated_fuzz() {
    run_phase_a_chain(
        Chain02GatedAsymmetricFuzz::new,
        "Chain-02-Gated-Asymmetric-Fuzz",
        false,
    );
}

#[test]
#[ignore = "Phase A Wave 1 qualification; run via moon run capture:qualify"]
fn test_wave1_a06_chain18_zoh_bitcrusher() {
    run_phase_a_chain(
        Chain18ZohQuantizerBitcrusher::new,
        "Chain-18-ZOH-Quantizer-Bitcrusher",
        false,
    );
}

#[test]
#[ignore = "Phase A Wave 2 qualification; run via moon run capture:qualify"]
fn test_wave2_a07_chain06_env_resonant_svf() {
    run_phase_a_chain(
        Chain06EnvelopeResonantSvf::new,
        "Chain-06-Envelope-Resonant-SVF",
        false,
    );
}

#[test]
#[ignore = "Phase A Wave 2 qualification; run via moon run capture:qualify"]
fn test_wave2_a08_chain10_oc2_ring_mod() {
    run_phase_a_chain(
        Chain10Oc2OctaveDividerAndRingMod::new,
        "Chain-10-OC2-Octave-Divider-And-RingMod",
        false,
    );
}

#[test]
#[ignore = "Phase A Wave 2 qualification; run via moon run capture:qualify"]
fn test_wave2_a09_chain16_granular_pitch_shimmer() {
    run_phase_a_chain(
        Chain16GranularPitchShimmer::new,
        "Chain-16-Granular-Pitch-Shimmer",
        false,
    );
}

#[test]
#[ignore = "Phase A Wave 3 qualification; run via moon run capture:qualify"]
fn test_wave3_a10_chain07_chorus_rotary() {
    run_phase_a_chain(
        Chain07StereoChorusAndRotary::new,
        "Chain-07-Stereo-Chorus-And-Rotary",
        false,
    );
}

#[test]
#[ignore = "Phase A Wave 3 qualification; run via moon run capture:qualify"]
fn test_wave3_a11_chain08_bbd_shimmer() {
    run_phase_a_chain(
        Chain08LongBbdEchoAnd30sShimmer::new,
        "Chain-08-Long-BBD-Echo-And-30s-Shimmer",
        false,
    );
}

#[test]
#[ignore = "Phase A Wave 3 qualification; run via moon run capture:qualify"]
fn test_wave3_a12_chain17_barberpole_sweep() {
    run_phase_a_chain(
        Chain17BarberpoleSweep::new,
        "Chain-17-Barberpole-Sweep",
        false,
    );
}
