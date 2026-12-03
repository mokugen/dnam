#![forbid(unsafe_code)]
//! Quiet vs. Muted Stem Classification (`r[qual.eval.quiet-vs-muted]`), Cross-Tier Loudness Parity,
//! and Cached `8-Domain UATT` Benchmark Certification (`metrics::certification`).

pub mod universal;

pub use universal::{
    UniversalAllTiersUattSpec, UniversalUattEvalSpec, apply_repeatability_profile_to_domains,
    certify_uatt_all_tiers_universal, certify_uatt_universal,
};

use dnam_engine::Tier;
use dnam_train::error::TrainError;
use dnam_train::losses::{
    ONE_DB_POWER_FACTOR, StereoCertTargetCache, certify_tier_audio_with_cache,
};
use dnam_train::perceptual::{UattEvaluator, UattTierSummary};

use super::{MAX_TIER_LOUDNESS_STEP_LU, StemActivityClass};
use crate::targets::CaptureBitDepth;

/// Minimum `+6.0 dB` power ratio ($10^{0.6} \approx 3.981$) above floor distinguishing active audio
/// from quiet tail / muted segments (`r[qual.eval.quiet-vs-muted]`).
pub const SIX_DB_POWER_FACTOR: f64 = 3.981_071_705_534_972_2;

/// Classifies a stem output relative to its validated broadband `noise_rms` floor and verifies the
/// muted-output residual rule (`rms_err <= noise_rms`) when genuinely muted, the `+1.0 dB` quiet-tail
/// residual bound when unconfirmed, and bounded residual sanity (`rms_err <= rms_t + n_rms`) when
/// active (`ref[qual.eval.quiet-vs-muted]`).
#[must_use]
pub fn classify_and_verify_quiet_or_muted_with_evidence(
    target: &[f64],
    model: &[f64],
    noise_rms: Option<f64>,
    confirmed_mute_evidence: bool,
) -> (StemActivityClass, bool) {
    let Some(n_rms) = noise_rms else {
        return (StemActivityClass::Unavailable, false);
    };
    if target.is_empty()
        || target.len() != model.len()
        || !n_rms.is_finite()
        || n_rms < 0.0
        || !target.iter().all(|v| v.is_finite())
        || !model.iter().all(|v| v.is_finite())
    {
        return (StemActivityClass::Unavailable, false);
    }

    let n = target.len() as f64;
    let (mut sum_sq_t, mut sum_sq_err) = (0.0_f64, 0.0_f64);
    let (mut nz_t, mut nz_err) = (false, false);
    for (&yt, &ym) in target.iter().zip(model.iter()) {
        let d = ym - yt;
        sum_sq_t += yt * yt;
        sum_sq_err += d * d;
        nz_t |= yt != 0.0;
        nz_err |= d != 0.0;
    }
    if n_rms == 0.0 && !nz_t {
        return if confirmed_mute_evidence {
            (StemActivityClass::MutedGateClosed, !nz_err)
        } else {
            (StemActivityClass::Unavailable, false)
        };
    }
    if (nz_t && sum_sq_t == 0.0) || (nz_err && sum_sq_err == 0.0) {
        return (StemActivityClass::Unavailable, false);
    }
    let rms_t = (sum_sq_t / n).sqrt();
    let rms_err = (sum_sq_err / n).sqrt();
    if !rms_t.is_finite() || !rms_err.is_finite() {
        return (StemActivityClass::Unavailable, false);
    }

    if n_rms == 0.0 {
        return (
            StemActivityClass::ActiveSignal,
            rms_err.is_finite() && rms_err <= rms_t,
        );
    }

    let six_db_rms_ratio = SIX_DB_POWER_FACTOR.sqrt();
    if rms_t > six_db_rms_ratio * n_rms {
        (
            StemActivityClass::ActiveSignal,
            rms_err.is_finite() && rms_err <= rms_t + n_rms,
        )
    } else if confirmed_mute_evidence {
        (StemActivityClass::MutedGateClosed, rms_err <= n_rms)
    } else {
        (
            StemActivityClass::QuietTail,
            rms_err <= ONE_DB_POWER_FACTOR.sqrt() * n_rms,
        )
    }
}

/// Classifies and verifies a stem given a validated `noise_rms` floor without independent mute
/// evidence (`confirmed_mute_evidence = false`, per `r[qual.eval.quiet-vs-muted]`).
#[must_use]
pub fn classify_and_verify_quiet_or_muted_stem(
    target: &[f64],
    model: &[f64],
    noise_rms: f64,
) -> (StemActivityClass, bool) {
    classify_and_verify_quiet_or_muted_with_evidence(target, model, Some(noise_rms), false)
}

/// Verifies cross-tier loudness parity (`<= 0.05 LU` step across `Lite`, `Full`, `Pro`, `Ultra`
/// at `StarCenter`, rejecting zero/negative/non-finite RMS levels, `ref[qual.tiers.benchmark-matrix]`).
#[must_use]
pub fn verify_cross_tier_loudness_parity(tier_rms_levels: [f64; 4]) -> (f64, bool) {
    if !tier_rms_levels.iter().all(|&r| r.is_finite() && r > 0.0) {
        return (f64::INFINITY, false);
    }
    let mut max_step_lu = 0.0_f64;
    for t in 0..3 {
        let step_lu = (20.0 * (tier_rms_levels[t + 1] / tier_rms_levels[t]).log10()).abs();
        if step_lu > max_step_lu {
            max_step_lu = step_lu;
        }
    }
    (max_step_lu, max_step_lu <= MAX_TIER_LOUDNESS_STEP_LU)
}

/// Inputs for [`certify_uatt_with_bit_depth`].
#[derive(Clone, Copy, Debug)]
pub struct BitDepthUattCertSpec<'a> {
    /// Target tier (`Lite`, `Full`, `Pro`, `Ultra`).
    pub tier: Tier,
    /// Dry input guide.
    pub dry: &'a [f64],
    /// Target left channel.
    pub target_l: &'a [f64],
    /// Target right channel.
    pub target_r: &'a [f64],
    /// Model left channel.
    pub model_l: &'a [f64],
    /// Model right channel.
    pub model_r: &'a [f64],
    /// Converter bit depth (`Int12`..`Float32`).
    pub bit_depth: CaptureBitDepth,
    /// Calibrated analog noise RMS (`0.0` when ideal).
    pub analog_floor_rms: f64,
    /// Sample rate in Hz.
    pub sample_rate_hz: f64,
    /// Warmup samples to skip.
    pub warmup_samples: usize,
    /// True when evaluating stereo output.
    pub is_stereo: bool,
}

/// Evaluates `8-Domain UATT` certification for one tier against a calibrated converter floor
/// derived from `bit_depth` and `analog_floor_rms` (`ref[qual.uatt.eight-domains]`).
pub fn certify_uatt_with_bit_depth(
    spec: BitDepthUattCertSpec<'_>,
) -> Result<UattTierSummary, TrainError> {
    let n = spec
        .dry
        .len()
        .min(spec.target_l.len())
        .min(spec.target_r.len())
        .min(spec.model_l.len())
        .min(spec.model_r.len());
    if n <= spec.warmup_samples + 8
        || !spec.analog_floor_rms.is_finite()
        || spec.analog_floor_rms < 0.0
        || !(8_000.0..=384_000.0).contains(&spec.sample_rate_hz)
    {
        return Err(TrainError::InvalidDimensions {
            context: "certify_uatt_with_bit_depth",
            expected: spec.warmup_samples + 9,
            actual: n,
        });
    }
    let q_rms = spec.bit_depth.quantization_noise_rms();
    let ext_noise_sq = q_rms * q_rms + spec.analog_floor_rms * spec.analog_floor_rms;
    let w = spec.warmup_samples;
    let eval = UattEvaluator::new(
        &spec.dry[w..n],
        &spec.target_l[w..n],
        &spec.target_r[w..n],
        spec.sample_rate_hz,
        ext_noise_sq,
        spec.is_stereo,
    )?;
    eval.evaluate(spec.tier, &spec.model_l[w..n], &spec.model_r[w..n], false)
}

/// Fast cached single-tier phase/LTAS check backed by [`StereoCertTargetCache`].
pub fn certify_fast_cached_stereo(
    cache: &mut StereoCertTargetCache,
    tier: Tier,
    pred_l: &[f64],
    pred_r: &[f64],
    target_l: &[f64],
    target_r: &[f64],
) -> Result<(f64, f64, bool), TrainError> {
    let rep_l = certify_tier_audio_with_cache(cache, tier, 0, pred_l, target_l, None, None)?;
    let rep_r = if pred_l == pred_r && target_l == target_r {
        rep_l
    } else {
        certify_tier_audio_with_cache(cache, tier, 1, pred_r, target_r, None, None)?
    };
    Ok((
        rep_l.besr_db.max(rep_r.besr_db),
        rep_l.ltas_max_db.max(rep_r.ltas_max_db),
        rep_l.meets_floor && rep_r.meets_floor,
    ))
}

#[cfg(test)]
mod tests {
    use core::f64::consts::PI;

    use super::*;

    #[test]
    fn test_quiet_muted_loudness_parity_and_bit_depth_uatt_cert() {
        assert_eq!(
            classify_and_verify_quiet_or_muted_with_evidence(&[0.0; 8], &[0.0; 8], None, false),
            (StemActivityClass::Unavailable, false)
        );
        assert_eq!(
            classify_and_verify_quiet_or_muted_with_evidence(&[0.0; 8], &[0.0; 8], Some(0.0), true),
            (StemActivityClass::MutedGateClosed, true)
        );
        assert_eq!(
            classify_and_verify_quiet_or_muted_stem(&[0.0; 8], &[0.0; 8], 1.0e-5),
            (StemActivityClass::QuietTail, true)
        );
        assert_eq!(
            classify_and_verify_quiet_or_muted_stem(&[0.2; 8], &[0.2; 8], 1.0e-5),
            (StemActivityClass::ActiveSignal, true)
        );

        let (lu_ok, pass_lu) = verify_cross_tier_loudness_parity([0.5, 0.500_5, 0.501, 0.501_2]);
        assert!(pass_lu && lu_ok <= MAX_TIER_LOUDNESS_STEP_LU);
        assert!(!verify_cross_tier_loudness_parity([0.0, 0.0, 0.0, 0.0]).1);

        let sr = 48_000.0;
        let n = 8_192;
        let dry: Vec<f64> = (0..n)
            .map(|i| 0.35 * (2.0 * PI * 440.0 * (i as f64) / sr).sin())
            .collect();
        let mdl: Vec<f64> = dry.iter().map(|&v| v * 0.999).collect();
        let sum = certify_uatt_with_bit_depth(BitDepthUattCertSpec {
            tier: Tier::Pro,
            dry: &dry,
            target_l: &dry,
            target_r: &dry,
            model_l: &mdl,
            model_r: &mdl,
            bit_depth: CaptureBitDepth::Int16,
            analog_floor_rms: 1.0e-5,
            sample_rate_hz: sr,
            warmup_samples: 128,
            is_stereo: false,
        })
        .unwrap();
        assert!(sum.meets_reference_profile);

        let mut cache = StereoCertTargetCache::new(&dry, &dry, None, sr, 128).unwrap();
        let (phase_db, ltas_db, ok) =
            certify_fast_cached_stereo(&mut cache, Tier::Pro, &mdl, &mdl, &dry, &dry).unwrap();
        assert!(ok && phase_db < -40.0 && ltas_db < 0.05);

        // Additional branch coverage: mismatch/non-finite/unconfirmed zero-noise, active with
        // zero noise, confirmed mute with low floor, invalid bit-depth inputs, and asymmetric stereo.
        assert_eq!(
            classify_and_verify_quiet_or_muted_with_evidence(
                &[0.0; 4],
                &[0.0; 8],
                Some(0.0),
                false
            ),
            (StemActivityClass::Unavailable, false)
        );
        assert_eq!(
            classify_and_verify_quiet_or_muted_with_evidence(
                &[0.0; 4],
                &[0.0; 4],
                Some(0.0),
                false
            ),
            (StemActivityClass::Unavailable, false)
        );
        assert_eq!(
            classify_and_verify_quiet_or_muted_with_evidence(
                &[0.2; 4],
                &[0.2; 4],
                Some(0.0),
                false
            ),
            (StemActivityClass::ActiveSignal, true)
        );
        assert_eq!(
            classify_and_verify_quiet_or_muted_with_evidence(
                &[1.0e-5; 4],
                &[1.5e-5; 4],
                Some(1.0e-4),
                true
            ),
            (StemActivityClass::MutedGateClosed, true)
        );
        assert!(
            certify_uatt_with_bit_depth(BitDepthUattCertSpec {
                tier: Tier::Lite,
                dry: &dry[..64],
                target_l: &dry[..64],
                target_r: &dry[..64],
                model_l: &mdl[..64],
                model_r: &mdl[..64],
                bit_depth: CaptureBitDepth::Int16,
                analog_floor_rms: 0.0,
                sample_rate_hz: sr,
                warmup_samples: 128,
                is_stereo: false,
            })
            .is_err()
        );
        let mdl_r: Vec<f64> = dry.iter().map(|&v| v * 0.995).collect();
        let mut st_cache = StereoCertTargetCache::new(&dry, &dry, Some(&dry), sr, 128).unwrap();
        let (st_phase, _, st_ok) =
            certify_fast_cached_stereo(&mut st_cache, Tier::Pro, &mdl, &mdl_r, &dry, &dry).unwrap();
        assert!(st_ok && st_phase < -35.0);
    }
}
