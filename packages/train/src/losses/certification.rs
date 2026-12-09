//! 4-tier UATT quality floor contracts, `DrySilentGapMask` safety guards, and zero-slack
//! adjacent-tier monotone non-regression checks
//! (`ref[qual.uatt.eight-domains]`, `ref[qual.tiers.benchmark-matrix]`).

use dnam_vm::Tier;

use crate::error::TrainError;
use crate::perceptual::erblet::N_ERB_BANDS;
use crate::perceptual::{UattCertTargetCache, UattThresholds};

/// Schroeder `T60` (`-60 dB`) amplitude completion threshold $10^{-60/20} = 10^{-3}$ relative to
/// active target RMS used to detect dead-silent post-decay interiors inside dry-silent gaps.
pub const POST_T60_GAP_AMP_RATIO: f64 = 1.0 / 1_000.0;

/// Minimum contiguous dry-silence duration (`20 ms`) eligible for post-`T60` gap detection inside
/// multi-regime stimuli such as `Schoukens–Pintelon` `Regime 2`.
pub const MIN_DRY_SILENT_GAP_SECS: f64 = 1.0 / 50.0;

/// Exact/numeric silence floor on dry stimulus samples (`|dry| <= DRY_SILENCE_EPS`).
pub const DRY_SILENCE_EPS: f64 = 1.0e-9;

pub(crate) const MIN_POST_T60_GAP_SAMPLES: usize = 256;
pub(crate) const GAP_PRERING_TRIM_MAX_SAMPLES: usize = 64;

const _: () = assert!(
    POST_T60_GAP_AMP_RATIO > 0.0
        && POST_T60_GAP_AMP_RATIO <= 1.0e-3
        && MIN_DRY_SILENT_GAP_SECS > 0.0
        && DRY_SILENCE_EPS > 0.0
        && MIN_POST_T60_GAP_SAMPLES == 256
        && GAP_PRERING_TRIM_MAX_SAMPLES == 64
        && GAP_PRERING_TRIM_MAX_SAMPLES < MIN_POST_T60_GAP_SAMPLES
);

/// Post-`T60` dead-silent `[start, end)` sample intervals detected purely from `(dry, target)` inside
/// `>= 20 ms` dry-silent gaps where target output has decayed below `-60 dB` of active RMS.
///
/// Used exclusively on noiseless (`noise == None`) captures so `f32` IIR sub-`-100 dBFS` DC-blocker /
/// modal tails inside zero-excitation `Regime 2` decay gaps do not trigger spurious log-underflow
/// penalties while enforcing a strict `-60 dB` residual ceiling throughout every gap.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DrySilentGapMask {
    /// Sorted disjoint `[start, end)` sample spans inside `[warmup, n)`.
    pub spans: Vec<(usize, usize)>,
    /// Post-warmup target RMS computed across active (`|dry| > DRY_SILENCE_EPS`) samples.
    pub active_target_rms: f64,
}

impl DrySilentGapMask {
    /// Detects post-`T60` dead-silent intervals strictly from aligned `(dry, target)` pairs.
    #[must_use]
    pub fn detect(dry: &[f64], target: &[f64], warmup: usize, sample_rate_hz: f64) -> Self {
        let n = dry.len().min(target.len());
        if n <= warmup
            || !(8_000.0..=1_536_000.0).contains(&sample_rate_hz)
            || !sample_rate_hz.is_finite()
        {
            return Self::default();
        }
        let mut active_sq_sum = 0.0_f64;
        let mut active_count = 0_usize;
        for i in warmup..n {
            let d = dry[i];
            let y = target[i];
            if !d.is_finite() || !y.is_finite() {
                return Self::default();
            }
            if d.abs() > DRY_SILENCE_EPS {
                active_sq_sum += y * y;
                active_count += 1;
            }
        }
        if active_count == 0 || !active_sq_sum.is_finite() {
            return Self::default();
        }
        let active_target_rms = (active_sq_sum / (active_count as f64)).sqrt();
        if !active_target_rms.is_finite() || active_target_rms <= 1.0e-12 {
            return Self::default();
        }

        let min_gap = (sample_rate_hz * MIN_DRY_SILENT_GAP_SECS).round().max(1.0) as usize;
        let t60_thresh = POST_T60_GAP_AMP_RATIO * active_target_rms;
        let mut spans = Vec::new();
        let mut i = warmup;
        while i < n {
            if dry[i].abs() <= DRY_SILENCE_EPS {
                let s_dry = i;
                while i < n && dry[i].abs() <= DRY_SILENCE_EPS {
                    i += 1;
                }
                let e_dry = i;
                if e_dry - s_dry >= min_gap {
                    let mut e_end = e_dry;
                    if e_dry < n {
                        let ring_lo = e_dry
                            .saturating_sub(GAP_PRERING_TRIM_MAX_SAMPLES)
                            .max(s_dry);
                        if let Some(first_ring) =
                            (ring_lo..e_dry).find(|&j| target[j].abs() > t60_thresh)
                        {
                            e_end = first_ring;
                        }
                    }
                    let mut last_above = None;
                    for j in (s_dry..e_end).rev() {
                        if target[j].abs() > t60_thresh {
                            last_above = Some(j);
                            break;
                        }
                    }
                    let s_t60 = last_above.map_or(s_dry, |idx| idx + 1);
                    if e_end.saturating_sub(s_t60) >= MIN_POST_T60_GAP_SAMPLES {
                        spans.push((s_t60, e_end));
                    }
                }
            } else {
                i += 1;
            }
        }
        Self {
            spans,
            active_target_rms,
        }
    }

    /// Returns `true` when no post-`T60` dead-silent gap spans were detected.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.spans.is_empty()
            || !self.active_target_rms.is_finite()
            || self.active_target_rms <= 0.0
    }

    /// Returns the first span `(s, e)` overlapping half-open `[start, end)`, if any.
    #[must_use]
    pub fn overlap_span(&self, start: usize, end: usize) -> Option<(usize, usize)> {
        if start >= end {
            return None;
        }
        self.spans
            .iter()
            .copied()
            .find(|&(s, e)| end > s && start < e)
    }
}

/// Complete 36-ERB UATT certification summary for one rendered tier channel
/// (`ref[qual.uatt.eight-domains]`, `ref[qual.tiers.benchmark-matrix]`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TierCertificationReport {
    /// Evaluated tier.
    pub tier: Tier,
    /// Weighted global phase-lock residual (`PhaseLock_dB`) in dB.
    pub phase_lock_db: f64,
    /// Per-macro-band phase-lock `[LF, MF, HF]` in dB.
    pub macro_phase_lock_db: [f64; 3],
    /// Native ERBlet log-envelope RMS excess (`Dyn_env`) in dB.
    pub dyn_env_db: f64,
    /// Maximum 36-band ERBlet `LTAS` tone deviation in dB.
    pub ltas_max_db: f64,
    /// Unexcited 36-ERB band mask (`!band_excited(b)`).
    pub excluded_bands: [bool; N_ERB_BANDS],
    /// Residual 36-ERB band power (`W`) for unexcited-band monotone checks.
    pub excluded_band_residuals: [f64; N_ERB_BANDS],
    /// Whether this report meets its [`UattThresholds`].
    pub meets_floor: bool,
}

/// Checks whether `pred` violates a post-`T60` dead-silent gap ceiling, leaks energy into an
/// unmasked zero-target `20 ms` window, or emits non-silent audio on a completely muted target
/// when `noise.is_none()` (`ref[train.pipeline.host-parity-and-export]`).
#[must_use]
pub fn has_dry_silent_gap_violation(
    pred: &[f64],
    target: &[f64],
    noise: Option<&[f64]>,
    sample_rate_hz: f64,
    warmup: usize,
    eff_gaps: Option<&DrySilentGapMask>,
) -> bool {
    let n = pred.len().min(target.len());
    if n <= warmup {
        return true;
    }
    if let Some(gaps) = eff_gaps {
        let gap_ceil = POST_T60_GAP_AMP_RATIO * gaps.active_target_rms;
        for &(s, e) in &gaps.spans {
            let ss = s.max(warmup).min(n);
            let ee = e.min(n);
            if ee > ss {
                let p_rms =
                    (pred[ss..ee].iter().map(|&v| v * v).sum::<f64>() / ((ee - ss) as f64)).sqrt();
                if !p_rms.is_finite() || p_rms > gap_ceil {
                    return true;
                }
            }
        }
    }
    if noise.is_some() {
        return false;
    }

    let active_gap_ceil = eff_gaps
        .filter(|g| g.active_target_rms.is_finite() && g.active_target_rms > 1.0e-12)
        .map(|g| POST_T60_GAP_AMP_RATIO * g.active_target_rms);

    let win = ((0.020 * sample_rate_hz).round() as usize).max(16);
    let hop = (win / 2).max(8);
    let mut start = warmup;
    let mut any_active_win = false;
    while start < n {
        let end = (start + win).min(n);
        if end - start < 8 {
            break;
        }
        if let Some(gaps) = eff_gaps
            && gaps.overlap_span(start, end).is_some()
        {
            start += hop;
            continue;
        }
        let mut tgt_e = 0.0_f64;
        let mut err_e = 0.0_f64;
        for i in start..end {
            let y = target[i];
            let e = pred[i] - y;
            tgt_e += y * y;
            err_e += e * e;
        }
        if tgt_e <= 1.0e-18 {
            if let Some(gap_ceil) = active_gap_ceil {
                let win_err_rms = (err_e / ((end - start) as f64)).sqrt();
                if !win_err_rms.is_finite() || win_err_rms > gap_ceil {
                    return true;
                }
            } else if err_e > 0.0 {
                return true;
            }
        } else {
            any_active_win = true;
        }
        start += hop;
    }
    if !any_active_win {
        let post_tgt_rms =
            (target[warmup..n].iter().map(|&v| v * v).sum::<f64>() / ((n - warmup) as f64)).sqrt();
        let post_pred_rms =
            (pred[warmup..n].iter().map(|&v| v * v).sum::<f64>() / ((n - warmup) as f64)).sqrt();
        if !post_pred_rms.is_finite() || (post_tgt_rms <= 1.0e-12 && post_pred_rms > 1.0e-12) {
            return true;
        }
    }
    false
}

/// Precomputed single-channel `UattCertTargetCache` wrapper bound to `(dry, target)` and `warmup`.
#[derive(Clone, Debug)]
pub struct ChannelCertTargetCache {
    /// Precomputed fast 36-ERB UATT target certification cache.
    pub uatt: UattCertTargetCache,
}

impl ChannelCertTargetCache {
    /// Builds a single-channel certification cache bound to `(dry[..n], target[..n])` and `warmup`.
    pub fn new(
        dry: &[f64],
        target: &[f64],
        noise: Option<&[f64]>,
        sample_rate_hz: f64,
        warmup: usize,
    ) -> Result<Self, TrainError> {
        let n = dry.len().min(target.len());
        if n <= warmup {
            return Err(TrainError::InvalidDimensions {
                context: "ChannelCertTargetCache::new",
                expected: warmup + 1,
                actual: n,
            });
        }
        let noise_sq = noise.map_or(0.0, |ns| {
            let len = n.min(ns.len());
            if len <= warmup {
                0.0
            } else {
                ns[warmup..len].iter().map(|&v| v * v).sum::<f64>() / ((len - warmup) as f64)
            }
        });
        let uatt = UattCertTargetCache::new(
            &dry[warmup..n],
            &target[warmup..n],
            &target[warmup..n],
            sample_rate_hz,
            noise_sq,
        )?;
        Ok(Self { uatt })
    }
}

/// Precomputed stereo target certification cache reused across all tiers and monotone repair loops.
#[derive(Clone, Debug)]
pub struct StereoCertTargetCache {
    /// Precomputed left/mono channel certification cache.
    pub left: ChannelCertTargetCache,
    /// Optional right channel cache (`None` when `dry_r == dry_l && target_r == target_l`).
    pub right: Option<ChannelCertTargetCache>,
    /// Number of aligned samples covered by the cache.
    pub n: usize,
    /// Sample rate in Hz.
    pub sample_rate_hz: f64,
    /// Warmup prefix sample count skipped by metric accumulators.
    pub warmup: usize,
}

impl StereoCertTargetCache {
    /// Builds a stereo certification cache, sharing channel 0 when `dry_l == dry_r && target_l == target_r`.
    pub fn new(
        dry_l: &[f64],
        dry_r: &[f64],
        target_l: &[f64],
        target_r: &[f64],
        noise: Option<&[f64]>,
        sample_rate_hz: f64,
        warmup: usize,
    ) -> Result<Self, TrainError> {
        let n = dry_l
            .len()
            .min(dry_r.len())
            .min(target_l.len())
            .min(target_r.len());
        if n <= warmup {
            return Err(TrainError::InvalidDimensions {
                context: "StereoCertTargetCache::new",
                expected: warmup + 1,
                actual: n,
            });
        }
        let left = ChannelCertTargetCache::new(
            &dry_l[..n],
            &target_l[..n],
            noise,
            sample_rate_hz,
            warmup,
        )?;
        let right = if dry_l[..n] == dry_r[..n] && target_l[..n] == target_r[..n] {
            None
        } else {
            Some(ChannelCertTargetCache::new(
                &dry_r[..n],
                &target_r[..n],
                noise,
                sample_rate_hz,
                warmup,
            )?)
        };
        Ok(Self {
            left,
            right,
            n,
            sample_rate_hz,
            warmup,
        })
    }

    /// Builds a mono certification cache (`right == None`, reused for channel 0).
    pub fn new_mono(
        dry: &[f64],
        target: &[f64],
        noise: Option<&[f64]>,
        sample_rate_hz: f64,
        warmup: usize,
    ) -> Result<Self, TrainError> {
        Self::new(dry, dry, target, target, noise, sample_rate_hz, warmup)
    }
}

/// Evaluates tier audio fidelity for channel `channel` (`0 = L`, `1 = R`) reusing a precomputed
/// [`StereoCertTargetCache`] without rebuilding target FFT plans or target `Erblet` transforms.
pub fn certify_tier_audio_with_cache(
    cache: &mut StereoCertTargetCache,
    tier: Tier,
    channel: usize,
    pred: &[f64],
    target: &[f64],
    noise: Option<&[f64]>,
    gap_mask: Option<&DrySilentGapMask>,
) -> Result<TierCertificationReport, TrainError> {
    let n = pred.len().min(target.len()).min(cache.n);
    let warmup = cache.warmup;
    if n <= warmup {
        return Err(TrainError::InvalidDimensions {
            context: "certify_tier_audio_with_cache",
            expected: warmup + 1,
            actual: n,
        });
    }
    let eff_gaps = if noise.is_some() {
        None
    } else {
        gap_mask.filter(|g| g.active_target_rms.is_finite() && g.active_target_rms > 1.0e-12)
    };
    let thresh = UattThresholds::for_tier(tier);
    let ch_cache = if channel == 1 {
        cache.right.as_mut().unwrap_or(&mut cache.left)
    } else {
        &mut cache.left
    };
    let fast = ch_cache
        .uatt
        .eval_fast_cert_cached(&pred[warmup..n], &pred[warmup..n])?;
    let excluded_bands = core::array::from_fn(|b| !ch_cache.uatt.band_excited(b));
    let excluded_band_residuals = ch_cache.uatt.last_residual_erb_power();
    if has_dry_silent_gap_violation(
        &pred[..n],
        &target[..n],
        noise,
        cache.sample_rate_hz,
        warmup,
        eff_gaps,
    ) {
        return Ok(TierCertificationReport {
            tier,
            phase_lock_db: 0.0,
            macro_phase_lock_db: [0.0; 3],
            dyn_env_db: f64::INFINITY,
            ltas_max_db: fast.tone_ltas_db,
            excluded_bands,
            excluded_band_residuals,
            meets_floor: false,
        });
    }

    let phase_lock_db = fast.phase_lock_db;
    let macro_phase_lock_db = fast.macro_phase_lock_db;
    let dyn_env_db = fast.dyn_env_db;
    let ltas_max_db = fast.tone_ltas_db;
    let meets_floor = phase_lock_db <= thresh.phase_lock_db
        && dyn_env_db <= thresh.dyn_env_db
        && ltas_max_db <= thresh.ltas_max_db;

    Ok(TierCertificationReport {
        tier,
        phase_lock_db,
        macro_phase_lock_db,
        dyn_env_db,
        ltas_max_db,
        excluded_bands,
        excluded_band_residuals,
        meets_floor,
    })
}

/// Borrowed channel signal bundle for [`certify_tier_audio_with_gaps`].
#[derive(Clone, Copy, Debug)]
pub struct TierCertSignals<'a> {
    /// Dry excitation input channel.
    pub dry: &'a [f64],
    /// Predicted model output channel.
    pub pred: &'a [f64],
    /// Measured hardware target channel.
    pub target: &'a [f64],
    /// Optional ambient noise trace.
    pub noise: Option<&'a [f64]>,
}

/// Evaluates tier audio fidelity (`36-ERB` UATT PhaseLock/Tone/Dynamics) for a single tier output
/// channel, optionally gating noiseless post-`T60` dry-silent gaps via `gap_mask`.
pub fn certify_tier_audio_with_gaps(
    tier: Tier,
    signals: &TierCertSignals<'_>,
    sample_rate_hz: f64,
    warmup: usize,
    gap_mask: Option<&DrySilentGapMask>,
) -> Result<TierCertificationReport, TrainError> {
    let TierCertSignals {
        dry,
        pred,
        target,
        noise,
    } = *signals;
    let n = dry.len().min(pred.len()).min(target.len());
    if n <= warmup {
        return Err(TrainError::InvalidDimensions {
            context: "certify_tier_audio",
            expected: warmup + 1,
            actual: n,
        });
    }
    let mut cache =
        StereoCertTargetCache::new_mono(&dry[..n], &target[..n], noise, sample_rate_hz, warmup)?;
    certify_tier_audio_with_cache(
        &mut cache,
        tier,
        0,
        &pred[..n],
        &target[..n],
        noise,
        gap_mask,
    )
}

/// Evaluates `36-ERB` UATT PhaseLock/Tone/Dynamics certification for a single tier output channel.
pub fn certify_tier_audio(
    tier: Tier,
    dry: &[f64],
    pred: &[f64],
    target: &[f64],
    noise: Option<&[f64]>,
    sample_rate_hz: f64,
    warmup: usize,
) -> Result<TierCertificationReport, TrainError> {
    certify_tier_audio_with_gaps(
        tier,
        &TierCertSignals {
            dry,
            pred,
            target,
            noise,
        },
        sample_rate_hz,
        warmup,
        None,
    )
}

const TIER_PAIR_ROUNDING_TOL_DB: f64 = 1.0e-4;
const _: () = assert!(TIER_PAIR_ROUNDING_TOL_DB > 0.0 && TIER_PAIR_ROUNDING_TOL_DB <= 1.0e-4);

/// Checks monotone non-regression for a single adjacent tier pair `(lo, hi)` across
/// composite/macro `PhaseLock`, `Dyn_env`, max `LTAS`, and excluded-band `LTAS` residuals
/// (`ref[qual.tiers.benchmark-matrix]`), rejecting any `NaN` unconditionally.
#[must_use]
pub fn is_tier_pair_monotone(lo: &TierCertificationReport, hi: &TierCertificationReport) -> bool {
    let tol = TIER_PAIR_ROUNDING_TOL_DB;
    if lo.phase_lock_db.is_nan()
        || hi.phase_lock_db.is_nan()
        || lo.dyn_env_db.is_nan()
        || hi.dyn_env_db.is_nan()
        || lo.ltas_max_db.is_nan()
        || hi.ltas_max_db.is_nan()
        || hi.phase_lock_db > lo.phase_lock_db + tol
        || hi.dyn_env_db > lo.dyn_env_db + tol
        || hi.ltas_max_db > lo.ltas_max_db + tol
        || hi
            .macro_phase_lock_db
            .iter()
            .zip(&lo.macro_phase_lock_db)
            .any(|(h, l)| h.is_nan() || l.is_nan() || *h > l + tol)
    {
        return false;
    }
    for b in 0..N_ERB_BANDS {
        if lo.excluded_bands[b]
            && (!hi.excluded_band_residuals[b].is_finite()
                || !lo.excluded_band_residuals[b].is_finite()
                || hi.excluded_band_residuals[b]
                    > lo.excluded_band_residuals[b] * (1.0 + 1.0e-5) + 1.0e-12)
        {
            return false;
        }
    }
    true
}

/// Checks zero-slack adjacent-tier monotone non-regression (`Lite <= Full <= Pro <= Ultra`) across
/// composite/macro `PhaseLock`, `Dyn_env`, max `LTAS`, and excluded-band `LTAS` residuals
/// (`ref[qual.tiers.benchmark-matrix]`).
#[must_use]
pub fn check_adjacent_tier_monotone(reports: &[TierCertificationReport; 4]) -> bool {
    const EXPECTED: [Tier; 4] = [Tier::Lite, Tier::Full, Tier::Pro, Tier::Ultra];
    for (idx, rep) in reports.iter().enumerate() {
        if rep.tier != EXPECTED[idx]
            || rep.phase_lock_db.is_nan()
            || rep.dyn_env_db.is_nan()
            || rep.ltas_max_db.is_nan()
            || rep.macro_phase_lock_db.iter().any(|v| v.is_nan())
        {
            return false;
        }
    }
    (0..3).all(|i| is_tier_pair_monotone(&reports[i], &reports[i + 1]))
}

#[cfg(test)]
mod tests {
    use super::super::ltas::canonical_ltas_33_centers_hz;
    use super::*;

    #[test]
    fn test_uatt_tier_certification_and_monotone_checks() {
        let n = 1_200_usize;
        let sr = 48_000.0_f64;
        let tau = core::f64::consts::TAU;
        let centers = canonical_ltas_33_centers_hz();
        let tgt_l: Vec<f64> = (0..n)
            .map(|i| {
                let t = (i as f64) / sr;
                let mut s = 0.02 * (tau * 22_200.0 * t).sin();
                for (b, &fc) in centers.iter().enumerate() {
                    s += 0.07 * (tau * fc * t + 0.37 * (b as f64)).sin();
                }
                s
            })
            .collect();

        let scales = [0.04_f64, 0.02, 0.008, 0.002];
        let mut reports = Vec::with_capacity(4);
        for (tier, sc) in [Tier::Lite, Tier::Full, Tier::Pro, Tier::Ultra]
            .into_iter()
            .zip(scales)
        {
            let p: Vec<f64> = tgt_l.iter().map(|&v| v * (1.0 - sc)).collect();
            reports.push(certify_tier_audio(tier, &tgt_l, &p, &tgt_l, None, 48_000.0, 64).unwrap());
        }
        let mut arr: [TierCertificationReport; 4] = reports.try_into().unwrap();
        assert!(arr[3].meets_floor);
        assert!(check_adjacent_tier_monotone(&arr));

        arr[0].excluded_bands[0] = true;
        arr[0].excluded_band_residuals[0] = 1.0e-6;
        arr[1].excluded_band_residuals[0] = 2.0e-6;
        assert!(!check_adjacent_tier_monotone(&arr));
    }

    #[test]
    fn test_dry_silent_gap_mask_detection_and_guards() {
        let sr = 48_000.0_f64;
        let tau = core::f64::consts::TAU;
        let n = 16_384_usize;
        let warmup = 64_usize;

        // Burst -> 250 ms exact-zero gap -> burst.
        let mut dry = vec![0.0_f64; n];
        let mut target = vec![0.0_f64; n];
        for i in 0..n {
            if !(2_400..14_400).contains(&i) {
                let s = 0.25 * (tau * 440.0 * (i as f64) / sr).sin()
                    + 0.15 * (tau * 1_650.0 * (i as f64) / sr).cos();
                dry[i] = s;
                target[i] = 0.9 * s;
            }
        }
        let mask = DrySilentGapMask::detect(&dry, &target, warmup, sr);
        assert_eq!(mask.spans, vec![(2_400, 14_400)]);
        assert!(mask.active_target_rms > 0.15);

        // Sub--100 dBFS IIR/DC tail inside exact-zero gap fails without gap mask, passes with it.
        let mut pred_dc_tail = target.clone();
        for (i, slot) in pred_dc_tail.iter_mut().enumerate().take(14_400).skip(2_400) {
            let decay = (-((i - 2_400) as f64) / 2_000.0).exp();
            *slot = 2.0e-6 * decay;
        }
        let rep_raw =
            certify_tier_audio(Tier::Ultra, &dry, &pred_dc_tail, &target, None, sr, warmup)
                .expect("raw cert");
        assert!(rep_raw.dyn_env_db.is_infinite() && !rep_raw.meets_floor);

        let rep_gap = certify_tier_audio_with_gaps(
            Tier::Ultra,
            &TierCertSignals {
                dry: &dry,
                pred: &pred_dc_tail,
                target: &target,
                noise: None,
            },
            sr,
            warmup,
            Some(&mask),
        )
        .expect("gap cert");
        assert!(rep_gap.dyn_env_db.is_finite() && rep_gap.dyn_env_db < 0.05);
        assert!(rep_gap.meets_floor);

        // Unstable ringing above -60 dB inside dry-silent gap MUST fail Dyn_env with inf.
        let mut pred_ring = target.clone();
        for (i, slot) in pred_ring.iter_mut().enumerate().take(14_000).skip(2_600) {
            *slot = 1.0e-2 * (tau * 880.0 * (i as f64) / sr).sin();
        }
        let rep_ring = certify_tier_audio_with_gaps(
            Tier::Ultra,
            &TierCertSignals {
                dry: &dry,
                pred: &pred_ring,
                target: &target,
                noise: None,
            },
            sr,
            warmup,
            Some(&mask),
        )
        .expect("ring cert");
        assert!(rep_ring.dyn_env_db.is_infinite() && !rep_ring.meets_floor);

        // Sustained reverb tail (> -60 dB in gap) leaves gap mask empty.
        let mut reverb_tgt = target.clone();
        for (i, slot) in reverb_tgt.iter_mut().enumerate().take(14_400).skip(2_400) {
            *slot = 0.02 * (tau * 330.0 * (i as f64) / sr).sin();
        }
        let rev_mask = DrySilentGapMask::detect(&dry, &reverb_tgt, warmup, sr);
        assert!(rev_mask.is_empty());

        // Muted target (`target == 0` under active dry) keeps mask empty and rejects nonzero pred.
        let muted = vec![0.0_f64; n];
        let muted_mask = DrySilentGapMask::detect(&dry, &muted, warmup, sr);
        assert!(muted_mask.is_empty());
        let rep_muted = certify_tier_audio_with_gaps(
            Tier::Ultra,
            &TierCertSignals {
                dry: &dry,
                pred: &pred_dc_tail,
                target: &muted,
                noise: None,
            },
            sr,
            warmup,
            Some(&muted_mask),
        )
        .expect("muted cert");
        assert!(rep_muted.dyn_env_db.is_infinite() && !rep_muted.meets_floor);

        // Explicit noise trace bypasses gap_mask cleanly.
        let noise: Vec<f64> = (0..n)
            .map(|i| 1.0e-4 * (tau * 3_111.0 * (i as f64) / sr).sin())
            .collect();
        let rep_noise = certify_tier_audio_with_gaps(
            Tier::Ultra,
            &TierCertSignals {
                dry: &dry,
                pred: &pred_dc_tail,
                target: &target,
                noise: Some(&noise),
            },
            sr,
            warmup,
            Some(&mask),
        )
        .expect("noise cert");
        assert!(rep_noise.dyn_env_db.is_finite());

        // Trailing Kaiser-64 boundary pre-ringing inside [e_dry - 28 .. e_dry) trims cleanly instead
        // of collapsing the dead-silent interior span to empty.
        let mut prering_tgt = target.clone();
        for (i, slot) in prering_tgt
            .iter_mut()
            .enumerate()
            .take(14_400)
            .skip(14_400 - 28)
        {
            let phase = (i - (14_400 - 28)) as f64;
            *slot = 5.0e-3 * (-0.08 * (28.0 - phase)).exp() * (0.7 * phase).cos();
        }
        let prering_mask = DrySilentGapMask::detect(&dry, &prering_tgt, warmup, sr);
        assert_eq!(prering_mask.spans, vec![(2_400, 14_400 - 28)]);

        // Active > -60 dB tail throughout the entire dry-silent gap leaves spans empty.
        let mut genuine_tail_tgt = target.clone();
        for (i, slot) in genuine_tail_tgt
            .iter_mut()
            .enumerate()
            .take(14_400)
            .skip(2_400)
        {
            *slot = 5.0e-3 * (tau * 110.0 * (i as f64) / sr).sin();
        }
        let genuine_tail_mask = DrySilentGapMask::detect(&dry, &genuine_tail_tgt, warmup, sr);
        assert!(genuine_tail_mask.spans.is_empty());

        let pred_r: Vec<f64> = (0..n)
            .map(|i| 0.45 * (tau * 220.0 * (i as f64) / sr).sin())
            .collect();
        let tgt_r: Vec<f64> = (0..n)
            .map(|i| 0.50 * (tau * 220.0 * (i as f64) / sr).sin())
            .collect();
        let mut cache =
            StereoCertTargetCache::new(&dry, &tgt_r, &target, &tgt_r, None, sr, warmup).unwrap();
        let cached_l = certify_tier_audio_with_cache(
            &mut cache,
            Tier::Pro,
            0,
            &pred_dc_tail,
            &target,
            None,
            Some(&mask),
        )
        .unwrap();
        let cached_r =
            certify_tier_audio_with_cache(&mut cache, Tier::Pro, 1, &pred_r, &tgt_r, None, None)
                .unwrap();
        let uncached_l = certify_tier_audio_with_gaps(
            Tier::Pro,
            &TierCertSignals {
                dry: &dry,
                pred: &pred_dc_tail,
                target: &target,
                noise: None,
            },
            sr,
            warmup,
            Some(&mask),
        )
        .unwrap();
        let uncached_r = certify_tier_audio_with_gaps(
            Tier::Pro,
            &TierCertSignals {
                dry: &tgt_r,
                pred: &pred_r,
                target: &tgt_r,
                noise: None,
            },
            sr,
            warmup,
            None,
        )
        .unwrap();
        assert!((cached_l.phase_lock_db - uncached_l.phase_lock_db).abs() < 1.0e-12);
        assert!((cached_l.dyn_env_db - uncached_l.dyn_env_db).abs() < 1.0e-12);
        assert!((cached_l.ltas_max_db - uncached_l.ltas_max_db).abs() < 1.0e-12);
        assert!((cached_r.phase_lock_db - uncached_r.phase_lock_db).abs() < 1.0e-12);
        assert!((cached_r.dyn_env_db - uncached_r.dyn_env_db).abs() < 1.0e-12);
    }

    #[test]
    fn test_unmasked_silent_window_applies_t60_rms_guard_when_active_rms_present() {
        let sr = 48_000.0_f64;
        let tau = core::f64::consts::TAU;
        let n = 4_096_usize;
        let warmup = 64_usize;
        let mut dry = vec![0.0_f64; n];
        let mut target = vec![0.0_f64; n];
        for i in 0..n {
            if !(1_500..2_700).contains(&i) {
                let s = 0.30 * (tau * 440.0 * (i as f64) / sr).sin()
                    + 0.15 * (tau * 1_650.0 * (i as f64) / sr).cos();
                dry[i] = s;
                target[i] = 0.9 * s;
            } else {
                // Keep dry just above DRY_SILENCE_EPS so [1500..2700) remains unmasked (`spans = []`)
                // while `active_target_rms` is populated (> 1e-12).
                dry[i] = 1.0e-6;
            }
        }
        let mask = DrySilentGapMask::detect(&dry, &target, warmup, sr);
        assert!(mask.spans.is_empty() && mask.active_target_rms > 0.15);

        // -100 dB tail inside the unmasked silent 20 ms window passes when active_target_rms > 0.
        let mut pred_sub_60db = target.clone();
        for (i, slot) in pred_sub_60db.iter_mut().enumerate().take(2_700).skip(1_500) {
            *slot = 1.0e-5 * mask.active_target_rms * (tau * 120.0 * (i as f64) / sr).sin();
        }
        let rep_pass = certify_tier_audio_with_gaps(
            Tier::Ultra,
            &TierCertSignals {
                dry: &dry,
                pred: &pred_sub_60db,
                target: &target,
                noise: None,
            },
            sr,
            warmup,
            Some(&mask),
        )
        .unwrap();
        assert!(rep_pass.dyn_env_db.is_finite() && rep_pass.meets_floor);

        // Without gap_mask (`None`), strict `err_e > 0.0` still rejects nonzero residual.
        let rep_no_mask =
            certify_tier_audio(Tier::Ultra, &dry, &pred_sub_60db, &target, None, sr, warmup)
                .unwrap();
        assert!(rep_no_mask.dyn_env_db.is_infinite() && !rep_no_mask.meets_floor);

        // -40 dB ringing inside the unmasked silent window still fails with +inf.
        let mut pred_minus_40db = target.clone();
        for (i, slot) in pred_minus_40db
            .iter_mut()
            .enumerate()
            .take(2_700)
            .skip(1_500)
        {
            *slot = 1.0e-2 * mask.active_target_rms * (tau * 880.0 * (i as f64) / sr).sin();
        }
        let rep_fail = certify_tier_audio_with_gaps(
            Tier::Ultra,
            &TierCertSignals {
                dry: &dry,
                pred: &pred_minus_40db,
                target: &target,
                noise: None,
            },
            sr,
            warmup,
            Some(&mask),
        )
        .unwrap();
        assert!(rep_fail.dyn_env_db.is_infinite() && !rep_fail.meets_floor);
    }
}
