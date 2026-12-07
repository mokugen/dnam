//! Pass-3 readout Gram condition-number estimation and composite `UATT_Score` warm-start
//! acceptance gating (`SPEC.md` §3.3.1, `ADR-0029` Pillar 3).

use crate::error::TrainError;
use crate::linalg::checked_uplo_u_packed_len;
use crate::linalg::cholesky::factorize_uplo_u_cholesky;
use crate::perceptual::loss::dual_weights::{MAX_ULTRA_UATT_SCORE_REGRESSION_DB, uatt_score_db};
use crate::perceptual::loss::{SharedUattLossEvaluator, UattLossConfig};
use crate::perceptual::uatt::RepeatabilityBaseline;
use crate::runner::TrainRunner;
use crate::wide_gram::{hash_gram_input_v3_f32, uplo_u_index};

use super::super::model::{SonaModelF64, StereoTrainingPairs};
use super::super::pass2_opt::eval::eval_model_pass2_audio_pred_only;
use super::super::pass2_opt::theta::TIER_QUADS;
use super::super::pass2_opt::varpro_sync::materialize_tier_view;
use super::stat_and_patch::extract_stat_256d_gram;
use dnam_vm::Tier;

/// Maximum allowable composite `UattScore` regression (in dB) when `Pass 3` strictly improves
/// the Ultra readout Gram condition number (`+0.10 dB`).
pub const PASS3_WARM_START_SLACK_DB: f64 = 0.10;
/// Maximum allowable per-tier `UattScore` regression (in dB) across `Pass 3` warm-starts (`0.25 dB`).
pub const PASS3_MAX_TIER_REGRESS_DB: f64 = MAX_ULTRA_UATT_SCORE_REGRESSION_DB;
const COND_MIN_PIVOT_EPS: f64 = 1.0e-15;
const MACRO_DURATION_SEC: f64 = 2.0;
const MACRO_FAST_THRESHOLD_CAP_FRAMES: usize = 24_000;
const MATRYOSHKA_TIER_WEIGHTS: [f64; 4] = [0.15, 0.20, 0.25, 0.40];

const _: () = assert!(PASS3_WARM_START_SLACK_DB > 0.0 && PASS3_WARM_START_SLACK_DB <= 0.25);
const _: () = assert!(PASS3_MAX_TIER_REGRESS_DB == 0.25);
const _: () = assert!(COND_MIN_PIVOT_EPS > 0.0 && COND_MIN_PIVOT_EPS < 1.0e-12);
const _: () = assert!(MACRO_DURATION_SEC > 0.0 && MACRO_FAST_THRESHOLD_CAP_FRAMES == 24_000);

#[inline]
const fn tier_for_index(ti: usize) -> Tier {
    match ti {
        0 => Tier::Lite,
        1 => Tier::Full,
        2 => Tier::Pro,
        _ => Tier::Ultra,
    }
}

#[inline]
fn normalized_tier_weights(max_tier: usize) -> [f64; 4] {
    let mt = max_tier.min(3);
    let mut w = [0.0_f64; 4];
    let sum: f64 = MATRYOSHKA_TIER_WEIGHTS[..=mt].iter().sum();
    let inv = if sum > 0.0 { 1.0 / sum } else { 1.0 };
    for t in 0..=mt {
        w[t] = MATRYOSHKA_TIER_WEIGHTS[t] * inv;
    }
    w
}

/// Computes the Cholesky-based spectral condition number estimate
/// `(max_diag / min_diag.max(1e-15))^2` over the upper-triangular Cholesky factor `R` of
/// `gram_uplo + max(ridge, MIN_CHOLESKY_RIDGE) * I`.
#[must_use]
pub fn gram_cholesky_cond_est_uplo_u(gram_uplo: &[f64], dim: usize, ridge: f64) -> f64 {
    if dim == 0 {
        return 1.0;
    }
    let Some(packed) = checked_uplo_u_packed_len(dim) else {
        return f64::INFINITY;
    };
    if gram_uplo.len() < packed || !ridge.is_finite() || ridge < 0.0 {
        return f64::INFINITY;
    }
    let g_slice = &gram_uplo[..packed];
    let r_upper = match factorize_uplo_u_cholesky(dim, g_slice, ridge) {
        Ok(r) => r,
        Err(_) => {
            if !g_slice.iter().all(|v| v.is_finite()) {
                return f64::INFINITY;
            }
            let max_g = (0..dim)
                .map(|j| g_slice[uplo_u_index(j, j)])
                .fold(0.0_f64, f64::max);
            let min_g = (0..dim)
                .map(|j| g_slice[uplo_u_index(j, j)])
                .fold(f64::INFINITY, f64::min);
            if min_g < -1.0e-9 * max_g.max(1.0) {
                return f64::INFINITY;
            }
            let mut found = None;
            for scale in [1.0e-12_f64, 1.0e-10, 1.0e-8, 1.0e-6] {
                let r_eff = ridge.max(scale * max_g.max(1.0));
                if let Ok(r) = factorize_uplo_u_cholesky(dim, g_slice, r_eff) {
                    found = Some(r);
                    break;
                }
            }
            let Some(r) = found else {
                return f64::INFINITY;
            };
            r
        }
    };
    let mut max_diag = 0.0_f64;
    let mut min_diag = f64::INFINITY;
    for j in 0..dim {
        let diag = r_upper[uplo_u_index(j, j)];
        if !diag.is_finite() || diag <= 0.0 {
            return f64::INFINITY;
        }
        max_diag = max_diag.max(diag);
        min_diag = min_diag.min(diag);
    }
    let ratio = max_diag / min_diag.max(COND_MIN_PIVOT_EPS);
    let cond = ratio * ratio;
    if cond.is_finite() {
        cond.max(1.0)
    } else {
        f64::INFINITY
    }
}

/// Returns `true` iff the `Pass 3` warm-start candidate should be committed over the pre-`Pass 3`
/// continuous model:
/// 1. Composite unweighted repeatability-normalized `UattScore` strictly improves (`cand < pre`), OR
/// 2. Composite `UattScore` stays within `+0.10 dB` (`cand - pre <= 0.10`) AND the Ultra readout
///    Gram condition number strictly decreases (`post_cond < pre_cond`).
#[inline]
#[must_use]
pub fn should_commit_pass3_warm_start(
    pre_accept_obj: f64,
    cand_accept_obj: f64,
    pre_cond: f64,
    post_cond: f64,
) -> bool {
    if !cand_accept_obj.is_finite() {
        return false;
    }
    if !pre_accept_obj.is_finite() {
        return true;
    }
    if cand_accept_obj < pre_accept_obj {
        return true;
    }
    let delta_db = cand_accept_obj - pre_accept_obj;
    delta_db <= PASS3_WARM_START_SLACK_DB
        && pre_cond.is_finite()
        && post_cond.is_finite()
        && post_cond < pre_cond
}

/// Returns `true` iff [`should_commit_pass3_warm_start`] passes AND every tier `0..=max_tier.min(3)`
/// stays finite and regresses by at most [`PASS3_MAX_TIER_REGRESS_DB`] (`0.25 dB`).
#[inline]
#[must_use]
pub fn should_commit_pass3_warm_start_per_tier(
    pre_accept_obj: f64,
    cand_accept_obj: f64,
    pre_tiers: &[f64; 4],
    cand_tiers: &[f64; 4],
    max_tier: usize,
    pre_cond: f64,
    post_cond: f64,
) -> bool {
    if !should_commit_pass3_warm_start(pre_accept_obj, cand_accept_obj, pre_cond, post_cond) {
        return false;
    }
    let mt = max_tier.min(3);
    for t in 0..=mt {
        let cand_t = cand_tiers[t];
        let pre_t = pre_tiers[t];
        if !cand_t.is_finite() || (pre_t.is_finite() && cand_t > pre_t + PASS3_MAX_TIER_REGRESS_DB)
        {
            return false;
        }
    }
    true
}

/// Returns the canonical macro-capsule sample count `N_macro` for `Pass 3` warm-start gating
/// (`min(n_active, 24_000)` in fast threshold-stop mode, else `min(n_active, round(2.0 * fs))`).
#[inline]
#[must_use]
pub fn macro_capsule_len(sample_rate_hz: f64, n_active: usize, fast_threshold_stop: bool) -> usize {
    if n_active == 0 {
        return 0;
    }
    if fast_threshold_stop {
        return n_active.min(MACRO_FAST_THRESHOLD_CAP_FRAMES);
    }
    let sr = if sample_rate_hz.is_finite() && sample_rate_hz > 0.0 {
        sample_rate_hz
    } else {
        48_000.0
    };
    let target = (MACRO_DURATION_SEC * sr).round() as usize;
    n_active.min(target.max(1))
}

/// Maps `active_quads` (`4/6/8/10`) to the nested SONA tier index (`0..=3`).
#[inline]
#[must_use]
pub const fn max_tier_for_quads(active_quads: usize) -> usize {
    if active_quads <= 4 {
        0
    } else if active_quads <= 6 {
        1
    } else if active_quads <= 8 {
        2
    } else {
        3
    }
}

/// Computes the canonical `hash_gram_input_v3_f32` digest over a contracted `(packed_gram_256,
/// cross_256)` `STAT` payload (`SPEC.md` §3.3.1, §5.1 item 8).
#[must_use]
pub fn compute_stat_digest_from_gram(
    packed_gram_256: &[f64],
    cross_256: &[[f64; 2]; 256],
) -> [u8; 32] {
    let mut vals_f32 = Vec::with_capacity(packed_gram_256.len() + 512);
    for &g in packed_gram_256 {
        vals_f32.push(g as f32);
    }
    for &[cl, cr] in cross_256 {
        vals_f32.push(cl as f32);
        vals_f32.push(cr as f32);
    }
    let ones = [1.0_f64; 1];
    hash_gram_input_v3_f32(vals_f32.len(), &vals_f32, &ones, 1)
}

/// Contracts `256 x 256` `uplo='U'` `STAT` via [`extract_stat_256d_gram`] and returns its
/// canonical `hash_gram_input_v3_f32` digest.
pub fn compute_model_stat_digest(
    runner: &TrainRunner,
    model: &SonaModelF64,
    pairs: &StereoTrainingPairs<'_>,
    warmup: usize,
) -> Result<[u8; 32], TrainError> {
    let (gram, cross) = extract_stat_256d_gram(runner, model, pairs, warmup, 1)?;
    Ok(compute_stat_digest_from_gram(&gram, &cross))
}

/// Returns `true` iff any Ultra-tier weight or prefix override affecting `extract_stat_256d_gram`
/// or `Arena 3` wire output changed between `before` and `after`.
#[must_use]
pub fn ultra_weights_changed(before: &SonaModelF64, after: &SonaModelF64) -> bool {
    before.ro_pole_48k != after.ro_pole_48k
        || before.pre_conv_u_gain != after.pre_conv_u_gain
        || before.pre_conv_hp_gain != after.pre_conv_hp_gain
        || before.direct_s2_u_gain != after.direct_s2_u_gain
        || before.direct_s2_hp_gain != after.direct_s2_hp_gain
        || before.w_ro != after.w_ro
        || before.fir_l != after.fir_l
        || before.fir_r != after.fir_r
        || before.kautz != after.kautz
        || before.core_quads != after.core_quads
        || before.tiles != after.tiles
        || before.transport_quads != after.transport_quads
        || before.tier_overrides[3] != after.tier_overrides[3]
        || before.prefix_override_needed != after.prefix_override_needed
        || before.tier_gain_trim[3].to_bits() != after.tier_gain_trim[3].to_bits()
        || before.front_svf != after.front_svf
        || before.er_sparse != after.er_sparse
}

/// Configuration for [`eval_nested_uatt_accept_obj_db`].
#[derive(Clone, Copy, Debug)]
pub struct NestedUattEvalConfig<'a> {
    /// Leading warmup samples excluded from error scoring.
    pub warmup: usize,
    /// Optional `Phase-0` repeatability baseline for repeatability-normalized gating.
    pub repeatability: Option<&'a RepeatabilityBaseline>,
    /// True when the capture is mono-in / dual-in collapsed.
    pub single_input: bool,
    /// True when scoring stereo correlation (`is_stereo`).
    pub is_stereo: bool,
    /// Highest tier index (`0..=3`) included in the nested composite objective.
    pub max_tier: usize,
}

/// Evaluates both the unweighted repeatability-normalized nested `UattScore` composite objective
/// `sum_{t=0..=mt} w_t * UattScore_t` and per-tier `[Lite, Full, Pro, Ultra]` scores over `pairs`
/// (`0..=max_tier.min(3)`), matching `UattCapsuleMetrics.accept_obj` (`SPEC.md` §3.3.1).
pub fn eval_nested_uatt_scores_db(
    runner: &TrainRunner,
    model: &SonaModelF64,
    pairs: &StereoTrainingPairs<'_>,
    cfg: NestedUattEvalConfig<'_>,
) -> Result<(f64, [f64; 4]), TrainError> {
    let NestedUattEvalConfig {
        warmup,
        repeatability,
        single_input,
        is_stereo,
        max_tier,
    } = cfg;
    let n = pairs.aligned_len();
    let w = warmup.min(n / 4);
    if n <= w + 16 {
        return Err(TrainError::InvalidDimensions {
            context: "eval_nested_uatt_scores_db",
            expected: w + 17,
            actual: n,
        });
    }
    let clipped = StereoTrainingPairs {
        in_l: &pairs.in_l[..n],
        in_r: &pairs.in_r[..n],
        target_l: &pairs.target_l[..n],
        target_r: &pairs.target_r[..n],
    };
    let sr = if model.sample_rate_hz.is_finite() && model.sample_rate_hz > 0.0 {
        model.sample_rate_hz
    } else {
        48_000.0
    };
    let loss_eval = SharedUattLossEvaluator::from_stereo_pairs_and_repeatability(
        clipped,
        None,
        repeatability,
        UattLossConfig {
            sample_rate_hz: sr,
            warmup: w,
            single_input,
            is_stereo,
            ..UattLossConfig::default()
        },
    )?;
    let active_mask = loss_eval.active_domain_mask();
    let mt = max_tier.min(3);
    let nwt = normalized_tier_weights(mt);
    let need_bands = active_mask[1..].iter().any(|&a| a);

    let mut accept_obj = 0.0_f64;
    let mut tier_scores = [0.0_f64; 4];
    for (ti, &wt) in nwt.iter().enumerate().take(mt + 1) {
        if wt <= 0.0 {
            continue;
        }
        let view = materialize_tier_view(model, ti);
        let q_t = TIER_QUADS[ti];
        let (pred_l, pred_r) =
            eval_model_pass2_audio_pred_only(runner, &view, clipped.in_l, clipped.in_r, q_t)?;
        let snap = loss_eval.eval_forward_snapshot(&pred_l, &pred_r, need_bands)?;
        let sc = uatt_score_db(tier_for_index(ti), &snap.raw, active_mask);
        tier_scores[ti] = sc;
        if !sc.is_finite() {
            return Ok((f64::INFINITY, tier_scores));
        }
        accept_obj += wt * sc;
    }
    Ok((accept_obj, tier_scores))
}

/// Evaluates the unweighted repeatability-normalized nested `UattScore` composite objective
/// `sum_{t=0..=mt} w_t * UattScore_t` over `pairs` (`0..=max_tier.min(3)`), matching
/// `UattCapsuleMetrics.accept_obj` (`SPEC.md` §3.3.1).
pub fn eval_nested_uatt_accept_obj_db(
    runner: &TrainRunner,
    model: &SonaModelF64,
    pairs: &StereoTrainingPairs<'_>,
    cfg: NestedUattEvalConfig<'_>,
) -> Result<f64, TrainError> {
    eval_nested_uatt_scores_db(runner, model, pairs, cfg).map(|(obj, _)| obj)
}

#[cfg(test)]
mod tests {
    use core::f64::consts::TAU;

    use super::*;
    use crate::linalg::cholesky::MIN_CHOLESKY_RIDGE;

    #[test]
    fn test_gram_cholesky_cond_est_uplo_u_and_gate_boundaries() {
        assert_eq!(gram_cholesky_cond_est_uplo_u(&[], 0, 0.0), 1.0);
        assert!(gram_cholesky_cond_est_uplo_u(&[1.0], 2, 0.0).is_infinite());
        assert!(gram_cholesky_cond_est_uplo_u(&[1.0], 1, -1.0).is_infinite());
        assert!(gram_cholesky_cond_est_uplo_u(&[1.0, 0.0, -5.0], 2, 1.0e-12).is_infinite());

        // Identity 3x3 -> condition number == 1.0.
        let eye3 = [1.0, 0.0, 1.0, 0.0, 0.0, 1.0];
        let cond_eye = gram_cholesky_cond_est_uplo_u(&eye3, 3, MIN_CHOLESKY_RIDGE);
        assert!((cond_eye - 1.0).abs() < 1.0e-9, "cond_eye={cond_eye}");

        // Diagonal matrix [100.0, 1e-4] -> pre cond ~1e6, ridge 1.0 -> cond ~101/1.0001.
        let ill = [100.0, 0.0, 1.0e-4];
        let cond_pre = gram_cholesky_cond_est_uplo_u(&ill, 2, MIN_CHOLESKY_RIDGE);
        let cond_post = gram_cholesky_cond_est_uplo_u(&ill, 2, 1.0);
        assert!((cond_pre - 1.0e6).abs() < 1.0, "cond_pre={cond_pre}");
        assert!(cond_post < 200.0 && cond_post < cond_pre);

        // Warm-start commit decision boundaries.
        assert!(!should_commit_pass3_warm_start(-5.0, f64::NAN, 1.0e4, 10.0));
        assert!(should_commit_pass3_warm_start(f64::NAN, -5.0, 1.0e4, 1.0e6));
        // Strictly improved UattScore commits even when cond increased.
        assert!(should_commit_pass3_warm_start(-5.0, -5.01, 10.0, 1.0e6));
        // Equal or <= +0.10 dB commits iff post_cond < pre_cond.
        assert!(should_commit_pass3_warm_start(-5.0, -4.91, 1.0e4, 5.0e3));
        assert!(!should_commit_pass3_warm_start(-5.0, -4.91, 1.0e4, 1.0e4));
        assert!(!should_commit_pass3_warm_start(-5.0, -4.89, 1.0e4, 10.0));

        // Per-tier guard rejects Lite/Full/Pro regression > +0.25 dB even when composite and Ultra improve.
        let pre_tiers = [-10.0, -12.0, -15.0, -16.0];
        let mut lite_regress = [-9.70, -12.2, -15.5, -18.0];
        assert!(!should_commit_pass3_warm_start_per_tier(
            -14.0,
            -14.8,
            &pre_tiers,
            &lite_regress,
            3,
            10.0,
            10.0,
        ));
        lite_regress[0] = -9.76;
        assert!(should_commit_pass3_warm_start_per_tier(
            -14.0,
            -14.8,
            &pre_tiers,
            &lite_regress,
            3,
            10.0,
            10.0,
        ));
        let pro_regress = [-10.5, -12.5, -14.70, -19.0];
        assert!(!should_commit_pass3_warm_start_per_tier(
            -14.0,
            -15.2,
            &pre_tiers,
            &pro_regress,
            3,
            10.0,
            10.0,
        ));
        let nan_full = [-10.5, f64::NAN, -15.5, -19.0];
        assert!(!should_commit_pass3_warm_start_per_tier(
            -14.0, -15.2, &pre_tiers, &nan_full, 3, 10.0, 10.0,
        ));
    }

    #[test]
    fn test_eval_nested_uatt_accept_obj_db_and_macro_capsule_len() {
        assert_eq!(macro_capsule_len(48_000.0, 0, false), 0);
        assert_eq!(macro_capsule_len(48_000.0, 200_000, false), 96_000);
        assert_eq!(macro_capsule_len(96_000.0, 200_000, false), 192_000);
        assert_eq!(macro_capsule_len(96_000.0, 200_000, true), 24_000);

        let runner = TrainRunner::cpu();
        let sr = 48_000.0_f64;
        let n = 512_usize;
        let in_l: Vec<f64> = (0..n)
            .map(|t| {
                let s = (t as f64) / sr;
                0.35 * (TAU * 220.0 * s).sin() + 0.18 * (TAU * 1_400.0 * s).cos()
            })
            .collect();
        let in_r = in_l.clone();
        let tgt_l: Vec<f64> = in_l.iter().map(|&x| 0.75 * x).collect();
        let tgt_r = tgt_l.clone();

        let mut good = SonaModelF64::new(sr);
        good.direct_s2_u_gain = [0.75, 0.75];
        let mut poor = SonaModelF64::new(sr);
        poor.direct_s2_u_gain = [0.20, 0.20];

        let pairs = StereoTrainingPairs {
            in_l: &in_l,
            in_r: &in_r,
            target_l: &tgt_l,
            target_r: &tgt_r,
        };
        let baseline = RepeatabilityBaseline::deterministic(0.25, sr, 0.0);
        let eval_cfg = NestedUattEvalConfig {
            warmup: 64,
            repeatability: Some(&baseline),
            single_input: false,
            is_stereo: true,
            max_tier: 3,
        };
        let (good_obj, good_tiers) =
            eval_nested_uatt_scores_db(&runner, &good, &pairs, eval_cfg).unwrap();
        let (poor_obj, poor_tiers) =
            eval_nested_uatt_scores_db(&runner, &poor, &pairs, eval_cfg).unwrap();
        assert!(good_tiers.iter().all(|v| v.is_finite()));
        assert!(poor_tiers.iter().all(|v| v.is_finite()));
        assert!(
            good_obj < poor_obj - 3.0,
            "good={good_obj:.3} poor={poor_obj:.3}"
        );
    }

    #[test]
    fn test_ultra_weights_changed_detects_arena3_overrides_and_trims() {
        use crate::TierReadoutPrefixF64;

        let base = SonaModelF64::new(48_000.0);
        assert!(!ultra_weights_changed(&base, &base));

        let mut with_ov3 = base.clone();
        with_ov3.tier_overrides[3] = Some(Box::new(TierReadoutPrefixF64::default()));
        assert!(ultra_weights_changed(&base, &with_ov3));

        let mut with_pfx = base.clone();
        with_pfx.prefix_override_needed[3] = true;
        assert!(ultra_weights_changed(&base, &with_pfx));

        let mut with_trim = base.clone();
        with_trim.tier_gain_trim[3] = 1.05;
        assert!(ultra_weights_changed(&base, &with_trim));

        let mut with_front = base.clone();
        with_front.front_svf[0].front_svf_g[0] += 0.01;
        assert!(ultra_weights_changed(&base, &with_front));

        let mut with_er = base.clone();
        with_er.er_sparse[0].tap_gain_ll[0] = 0.1;
        assert!(ultra_weights_changed(&base, &with_er));
    }
}
