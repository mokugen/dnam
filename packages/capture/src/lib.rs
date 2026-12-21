#![forbid(unsafe_code)]
//! `dnam-capture` — Pure IO-Buffer Capture, Alignment, Single-File `.dnam-proj` (`DNPJ`) Container,
//! and Analytical Variable-Projection (`VarPro`) System-ID Engine.
//!
//! Shares the exact `#![no_std]` + `alloc` DSP operators (`Op-T`, `Op-M`, `Op-N`),
//! `3 kHz` Parametric Control Bus, `uplo='U'` Gram matrix packer, and `.dnam`
//! container primitives with [`dnam_engine`] (`ref[arch.isomorphism.two-sweep]`,
//! `ref[arch.isomorphism.audit-wiring]`).

pub mod align;
pub mod audit;
pub mod metrics;
pub mod proj;
pub mod resampler;
pub mod solver;
pub mod stimulus;
pub mod targets;
#[cfg(test)]
pub(crate) mod test_utils;
#[cfg(not(target_arch = "wasm32"))]
pub mod whitebox;

pub use align::{
    AlignmentRegime, CALB_WIENER_FLOOR_DB, DifferentialPadCalibration, LoopbackCalibrationReport,
    MultiRegimeAlignment, NullHomingReport, PPM_DEADBAND_MIN, PPM_HIGH_COHERENCE_THRESHOLD,
    PPM_MODERATE_COHERENCE_DEADBAND_MIN, PpmDriftEstimate, ThermalRecoveryReport, WavData,
    calibrate_loopback_calb, compute_pcm_sha256, decode_wav_bytes, effective_ppm_deadband_min,
    encode_wav_12bit, encode_wav_16bit, encode_wav_24bit, encode_wav_32bit_float,
    encode_wav_32bit_int, encode_wav_with_bit_depth, estimate_hybrid_multiregime_alignment,
    estimate_multiregime_alignment, estimate_ppm_clock_drift, estimate_subsample_lag_and_gain,
    evaluate_acoustic_null_homing, evaluate_acoustic_null_homing_with_coherence,
    evaluate_live_decay_tail, evaluate_thermal_recovery_gate,
    evaluate_thermal_recovery_gate_with_coherence, fit_loopback_inverse_filter,
    generate_calb_loopback_stimulus, generate_mic_pad_probe_400ms, measure_differential_pad_ratio,
    measure_loopback_null_db, realign_fractional_kaiser64, rescale_padded_stem,
};
pub use resampler::{
    CANONICAL_TRAINER_SAMPLE_RATE_HZ, resample_48k_to_arbitrary_rate, resample_arbitrary_rate,
    resample_arbitrary_rate_to_48k, resample_control_trajectory, resampled_frame_len,
    scale_freeze_window,
};
pub use solver::{
    AtomicTrainerProgress, BuyerWatermarkConfig, ComputeBackendPreference, PROGRESS_MAGIC_DNPR,
    PROGRESS_WIRE_BYTES, PROGRESS_WIRE_WORDS, REQ_5_5_LIVE_MASTER_PARITY_MAX_DB, SolverOptions,
    SolverQualityMode, StageAConfig, StageAReport, StageBOutputs, StageBSolveConfig,
    StageCKnobsOutput, StageDAuditOptions, StageDFinalizeInputs, StageDSolveOutput,
    TrainerProgressHandle, TrainerProgressSnapshot, TrainingPhase, TrainingStatus, Wide192Accum,
    accumulate_uplo_u_wide192, canonical_eval_warmup, certification_offline_bounce_for_tier,
    compute_integrated_lufs, contract_256d_gram_tiled_wide192, derive_buyer_gauge_params,
    derive_buyer_phase_seed, derive_buyer_so8_gauge, derive_buyer_tardos_codebook,
    export_runtime_dnam_preview, export_runtime_dnam_watermarked, extract_arena_pole_angles_16,
    extract_arena_pole_angles_32, extract_arena_pole_angles_34, finalize_stage_d_and_audit,
    finalize_stage_d_and_audit_with_gras, has_populated_v5_backbone,
    identify_pole_angles_blackbox_from_audio, measure_live_master_passband_parity_db,
    render_blackbox_probe_response, run_stage_a_physics_probe, serialize_v3_stat_chunk_ultra,
    solve_stage_b_backbone, solve_stage_b_backbone_with_progress, solve_stage_c_knobs,
};
pub use stimulus::pipeline::schoukens::{
    KNEE_BURST_SAMPLES_48K, KNEE_PROBE_LEVELS_DB, KNEE_PROBE_STEP_SAMPLES_48K,
    KNEE_STRADDLE_HALF_WIDTH_DB, LAW0A_MIN_PERIOD_COHERENCE, LAW0A_REL_MISMATCH_FLOOR,
    OddRandomMultisinePlan, Regime2DecayInput, SCHOUKENS_CORESET_20S_OFFSETS,
    SCHOUKENS_CORESET_25S_OFFSETS, SCHOUKENS_PEAK_CEILING_FS, SCHOUKENS_R1_MAX_CREST_FACTOR_LIN,
    SCHOUKENS_R1_PERIOD_SAMPLES, SCHOUKENS_R1_SPCM_PERIODS, SCHOUKENS_SPCM_CANONICAL_FRAMES,
    SCHOUKENS_SPCM_REGIME_OFFSETS, SchoukensAnalysisConfig, SchoukensExcitation,
    SchoukensPhysicsResult, SpcmHeader64BWire, analyze_schoukens_pintelon_physics,
    build_odd_random_multisine_plan, build_schoukens_pintelon_coreset_48k,
    build_schoukens_pintelon_coreset_48k_with_knee, build_schoukens_pintelon_spcm_48k,
    build_schoukens_pintelon_spcm_48k_with_knee, compute_schroeder_edc_t60_s,
    condense_spcm_to_coreset, condense_spcm_to_coreset_for_topology, coreset_offsets_for_frames,
    encode_spcm_chunk, estimate_empirical_knee_peak_dbfs, knee_straddle_levels_db,
    regime2_gap_ranges, synthesize_odd_random_multisine_period,
    synthesize_regime2_staircase_and_gaps, synthesize_regime2_staircase_and_gaps_with_knee,
    synthesize_regime3_chirp_and_imd, synthesize_regime4_topology_contrast,
    synthesize_stage_a_level_probe_48k,
};
pub use stimulus::{
    AdaptiveStimulusController, AdaptiveTrainingOptions, AdaptiveTrainingReport, BatchSolveReport,
    BatchStimulusOptions, CaptureWarning, HIGH_MEMORY_PRESOAK_FRAMES_48K,
    HIGH_MEMORY_RECOVERY_THRESHOLD_S, LiveNullTestReport, PlannedStationaryStem, StimulusConfig,
    THERMAL_PILOT_INTERVAL_STEMS, THERMAL_PILOT_SAMPLES_48K, ThermalPilotMeasurement,
    TopologyProbeMode, WAVE_A_ERB_BANDS, WAVE_A_FOLDED_KNOTS, WaveAVFoldProfile,
    detrend_audio_thermal_drift, detrend_vault_specs_with_thermal_pilots,
    extract_wave_a_vfold_profile_from_stem, generate_refinement_stimulus_batch,
    generate_stimulus_batch, measure_thermal_pilot_drift, needs_high_memory_presoak,
    recapture_clipped_stem, run_live_null_test_and_autopatch,
    select_pafa_closed_loop_wave_b_probes, solve_from_responses, solve_from_responses_with_options,
    solve_from_responses_with_options_and_progress, solve_from_responses_with_progress,
    synthesize_high_memory_presoak_250ms_48k, synthesize_thermal_pilot_150ms_48k,
    train_adaptive_target, train_adaptive_target_with_progress,
};
pub use targets::{
    CaptureBitDepth, DistillationTarget, StemResponse, StemStimulus, StemStimulusBatch,
    StimulusFrame,
};

use dnam_engine::Tier;
use sha2::{Digest, Sha256};

/// Canonical reference sample rate (`48,000 Hz`) for Two-Sweep / `VarPro` system identification.
pub const REFERENCE_SAMPLE_RATE_HZ: u32 = 48_000;

/// Minimum canonical `2.0 s` `fp32` (`<f4`) coreset length (`96,000` frames at `48 kHz`).
pub const CORESET_FP32_MIN_FRAMES_PER_STEM: usize = 96_000;

/// Maximum canonical `2.5 s` `fp32` (`<f4`) coreset length (`120,000` frames at `48 kHz`).
pub const CORESET_FP32_MAX_FRAMES_PER_STEM: usize = 120_000;

/// Canonical `2.5 s` condensed 4-regime `Schoukens–Pintelon` coreset length (`120,000` frames at `48 kHz`).
pub const CORESET_FP32_CANONICAL_25S_FRAMES: usize = CORESET_FP32_MAX_FRAMES_PER_STEM;

/// Canonical `2.0 s` full-bandwidth `fp32` coreset window length (`96,000` frames at `48 kHz`, `ref[container.proj.inpc-capsule]`).
pub const CORESET_FP32_FRAMES_PER_STEM: usize = 96_000;

/// Canonical mono (`C = 1`) `2.0 s` `fp32` coreset byte size (`96,000 * 1 * 4 B = 384,000 B`, `64 B`-aligned).
pub const CORESET_FP32_MONO_BYTES: usize = CORESET_FP32_FRAMES_PER_STEM * 4;

/// Canonical stereo (`C = 2`) `2.0 s` `fp32` coreset byte size (`96,000 * 2 * 4 B = 768,000 B`, `64 B`-aligned).
pub const CORESET_FP32_STEREO_BYTES: usize = CORESET_FP32_FRAMES_PER_STEM * 8;

/// Parses a case-insensitive tier identifier (`lite`, `full`, `pro`, `ultra`) into [`Tier`].
pub fn parse_tier_name(name: &str) -> Result<Tier, String> {
    match name.trim().to_ascii_lowercase().as_str() {
        "lite" => Ok(Tier::Lite),
        "full" => Ok(Tier::Full),
        "pro" => Ok(Tier::Pro),
        "ultra" => Ok(Tier::Ultra),
        other => Err(format!("unknown slimmable tier '{other}'")),
    }
}

/// Computes the deterministic `DNAM-GRAM-INPUT-V3` SHA-256 fingerprint over ordered frames
/// (`ref[container.proj.stat-uplo-u]`).
#[must_use]
pub fn compute_gram_input_fingerprint(feature_dim: u32, frames: &[(u64, f64, &[f64])]) -> [u8; 32] {
    use zerocopy::IntoBytes;
    use zerocopy::byteorder::little_endian::{F64, U32, U64};

    let expected_len = feature_dim as usize;
    let mut prev_frame_idx: Option<u64> = None;
    let mut hasher = Sha256::new();
    hasher.update(b"DNAM-GRAM-INPUT-V3\0");
    hasher.update(U32::new(feature_dim).as_bytes());
    hasher.update([2u8, 2u8]); // feature_type=2 (f64), weight_type=2 (f64)
    for (frame_idx, weight, row) in frames {
        assert_eq!(
            row.len(),
            expected_len,
            "compute_gram_input_fingerprint requires row.len() ({}) == feature_dim ({expected_len})",
            row.len()
        );
        assert!(
            weight.is_finite() && *weight >= 0.0,
            "compute_gram_input_fingerprint requires finite nonnegative weight, got {weight}"
        );
        if let Some(prev) = prev_frame_idx {
            assert!(
                *frame_idx > prev,
                "compute_gram_input_fingerprint requires strictly increasing frame_idx ({frame_idx} <= {prev})"
            );
        }
        prev_frame_idx = Some(*frame_idx);
        let canon_w = if *weight == 0.0 { 0.0_f64 } else { *weight };
        hasher.update([1u8]);
        hasher.update(U64::new(*frame_idx).as_bytes());
        hasher.update(F64::new(canon_w).as_bytes());
        for &val in *row {
            assert!(
                val.is_finite(),
                "compute_gram_input_fingerprint requires finite feature values, got {val}"
            );
            let canon_v = if val == 0.0 { 0.0_f64 } else { val };
            hasher.update(F64::new(canon_v).as_bytes());
        }
    }
    hasher.update([0u8]);
    hasher.update(U64::new(frames.len() as u64).as_bytes());
    hasher.finalize().into()
}

/// Quantizes an `f32` scalar to IEEE-754 binary16 (`fp16`) bits using round-to-nearest-even (`RNE`)
/// and full 10-bit subnormal encoding (`ref[container.proj.stmc-capsule]`).
#[must_use]
pub fn f32_to_fp16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;
    if exp == 0xff {
        if mant == 0 {
            return sign | 0x7c00;
        }
        return sign | 0x7e00 | ((mant >> 13) as u16);
    }
    if exp == 0 {
        return sign;
    }
    let half_exp = exp - 127 + 15;
    if half_exp >= 0x1f {
        return sign | 0x7c00;
    }
    if half_exp <= 0 {
        if half_exp < -10 {
            return sign;
        }
        let sig = mant | 0x0080_0000;
        let shift = (14 - half_exp) as u32;
        let half_way = 1_u32 << (shift - 1);
        let lsb = (sig >> shift) & 1;
        let sub_mant = ((sig + (half_way - 1) + lsb) >> shift) as u16;
        return sign | sub_mant;
    }
    let lsb = (mant >> 13) & 1;
    let rounded_mant = ((mant + 0x0000_0fff + lsb) >> 13) as u16;
    sign | (((half_exp as u16) << 10) + rounded_mant)
}

/// Converts IEEE-754 binary16 (`fp16`) bits back to `f32` (`ref[container.proj.stmc-capsule]`).
#[must_use]
pub fn fp16_bits_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x001f);
    let mant = u32::from(bits & 0x03ff);
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let val = (mant as f32) * 2.0_f32.powi(-24);
        return if sign != 0 { -val } else { val };
    }
    if exp == 0x1f {
        return f32::from_bits(sign | 0x7f80_0000 | (mant << 13));
    }
    let f32_exp = (exp + 127 - 15) << 23;
    f32::from_bits(sign | f32_exp | (mant << 13))
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    #[test]
    fn test_tier_parsing() {
        for (name, tier, dim) in [
            ("lite", Tier::Lite, 64),
            ("full", Tier::Full, 128),
            ("pro", Tier::Pro, 192),
            ("ultra", Tier::Ultra, 256),
        ] {
            let parsed = parse_tier_name(name).expect("tier parse should succeed");
            assert_eq!(parsed, tier);
            assert_eq!(solver::tier_feature_dimension(parsed), dim);
        }
        assert!(parse_tier_name("unknown").is_err());
    }

    #[test]
    fn test_gram_fingerprint_and_fp16_edge_cases() {
        let row0 = [1.0_f64, -0.5_f64];
        let row1 = [0.25_f64, 0.75_f64];
        let fp_a = compute_gram_input_fingerprint(2, &[(0, 1.0, &row0), (1, 0.5, &row1)]);
        let fp_b = compute_gram_input_fingerprint(2, &[(0, 1.0, &row0), (1, 0.5, &row1)]);
        let fp_c = compute_gram_input_fingerprint(2, &[(0, 1.0, &row0), (2, 0.5, &row1)]);
        assert_eq!(fp_a, fp_b);
        assert_ne!(fp_a, fp_c);

        assert_eq!(fp16_bits_to_f32(f32_to_fp16_bits(0.0)), 0.0);
        assert_eq!(
            fp16_bits_to_f32(f32_to_fp16_bits(-0.0)).to_bits(),
            (-0.0_f32).to_bits()
        );
        assert!(fp16_bits_to_f32(f32_to_fp16_bits(f32::INFINITY)).is_infinite());
        assert!(fp16_bits_to_f32(f32_to_fp16_bits(f32::NAN)).is_nan());
        assert!(fp16_bits_to_f32(f32_to_fp16_bits(1.0e6)).is_infinite());
        assert_eq!(f32_to_fp16_bits(2.0_f32.powi(-24)), 0x0001);
        assert_eq!(f32_to_fp16_bits(-2.0_f32.powi(-24)), 0x8001);
        assert_eq!(
            fp16_bits_to_f32(f32_to_fp16_bits(2.0_f32.powi(-20))),
            2.0_f32.powi(-20)
        );
        assert_eq!(f32_to_fp16_bits(2.0_f32.powi(-25)), 0x0000);
        assert_eq!(f32_to_fp16_bits(3.0 * 2.0_f32.powi(-25)), 0x0002);
        assert_eq!(f32_to_fp16_bits(1.0 + 2.0_f32.powi(-11)), 0x3c00);
        assert_eq!(f32_to_fp16_bits(1.0 + 3.0 * 2.0_f32.powi(-11)), 0x3c02);
        assert_eq!(fp16_bits_to_f32(0x0001), 2.0_f32.powi(-24));
        assert_eq!(fp16_bits_to_f32(0x8001), -2.0_f32.powi(-24));
    }

    #[test]
    #[should_panic(expected = "finite feature values")]
    fn test_gram_fingerprint_rejects_nan_feature() {
        let bad_row = [f64::NAN];
        let _ = compute_gram_input_fingerprint(1, &[(0, 1.0, &bad_row)]);
    }

    proptest! {
        #[test]
        fn prop_fp16_roundtrip_bounded_relative_error(x in -100.0_f32..100.0_f32) {
            let bits = f32_to_fp16_bits(x);
            let y = fp16_bits_to_f32(bits);
            if x.abs() >= 1.0e-3 {
                let rel_err = ((y - x) / x).abs();
                prop_assert!(rel_err <= 1.0e-3, "rel_err={} for x={}", rel_err, x);
            } else {
                prop_assert!((y - x).abs() <= 1.0e-3);
            }
        }
    }
}
