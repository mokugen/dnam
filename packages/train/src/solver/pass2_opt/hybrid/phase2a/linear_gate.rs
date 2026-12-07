//! Multi-domain pure-linear fast-path UATT gate for Phase 2A
//! (`ADR-0029`, `ref[train.pipeline.backbone-trajectory-opt]`).

use dnam_vm::Tier;

use crate::error::TrainError;
use crate::perceptual::loss::build_dry_guide_signal;
use crate::perceptual::uatt::{
    RepeatabilityBaseline, UattEvaluator, UattThresholds, is_phase_coherent, narrowband_group_count,
};

use super::super::windows::{HybridCtx, UattCapsuleMetrics};
use crate::solver::model::{SonaModelF64, StereoTrainingPairs};
use crate::solver::pass2_opt::eval::eval_model_pass2_audio_pred_only;
use crate::solver::pass2_opt::theta::TIER_QUADS;
use crate::solver::pass2_opt::varpro_sync::materialize_tier_view;

const ULTRA_UATT_THRESHOLDS: UattThresholds = UattThresholds::for_tier(Tier::Ultra);

/// Phase-2A pure-linear gate ceilings across all 7 linear-vs-nonlinear UATT indicators.
pub(super) const PURE_LINEAR_MAX_PHASE_LOCK_DB: f64 = -22.0;
pub(super) const PURE_LINEAR_MAX_HARM_FINE_DB: f64 = ULTRA_UATT_THRESHOLDS.harm_fine_db;
pub(super) const PURE_LINEAR_MAX_DYN_ENV_DB: f64 = 0.25;
pub(super) const PURE_LINEAR_MAX_SKEW_AMP_ERR: f64 = 0.05;
pub(super) const PURE_LINEAR_MAX_AM_MOD_DB: f64 = 0.25;
pub(super) const PURE_LINEAR_MAX_FM_CENTS: f64 = ULTRA_UATT_THRESHOLDS.fm_cents;
pub(super) const PURE_LINEAR_MAX_SPIN_2D_DB: f64 = ULTRA_UATT_THRESHOLDS.spin_2d_db;

const _: () = assert!(PURE_LINEAR_MAX_PHASE_LOCK_DB < 0.0);
const _: () = assert!(PURE_LINEAR_MAX_HARM_FINE_DB > 0.0 && PURE_LINEAR_MAX_HARM_FINE_DB <= 1.2);
const _: () = assert!(PURE_LINEAR_MAX_DYN_ENV_DB > 0.0 && PURE_LINEAR_MAX_DYN_ENV_DB <= 0.5);
const _: () = assert!(PURE_LINEAR_MAX_SKEW_AMP_ERR > 0.0 && PURE_LINEAR_MAX_SKEW_AMP_ERR <= 0.2);
const _: () = assert!(PURE_LINEAR_MAX_AM_MOD_DB > 0.0 && PURE_LINEAR_MAX_AM_MOD_DB <= 0.5);
const _: () = assert!(PURE_LINEAR_MAX_FM_CENTS > 0.0 && PURE_LINEAR_MAX_FM_CENTS <= 10.0);
const _: () = assert!(PURE_LINEAR_MAX_SPIN_2D_DB > 0.0 && PURE_LINEAR_MAX_SPIN_2D_DB <= 0.5);

/// Measured 7-indicator pure-linear diagnostic across
/// `[PhaseLock, HarmFine, DynEnv, Skew5View, AM, FM, Spin]`.
#[derive(Clone, Copy, Debug)]
pub(super) struct PureLinearUattCheck {
    pub is_coherent: bool,
    pub phase_lock_db: f64,
    pub harm_fine_db: f64,
    pub dyn_env_db: f64,
    pub skew_amp_err: f64,
    pub am_mod_db: f64,
    pub fm_cents: f64,
    pub spin_2d_db: f64,
}

impl PureLinearUattCheck {
    /// Returns `true` iff every active linear-vs-nonlinear UATT indicator simultaneously clears
    /// its linear ceiling (`ADR-0029` / `webgpu_and_varpro_solver.md`).
    #[inline]
    #[must_use]
    pub(super) fn is_pure_linear(&self) -> bool {
        let phase_ok = !self.is_coherent
            || (self.phase_lock_db.is_finite()
                && self.phase_lock_db <= PURE_LINEAR_MAX_PHASE_LOCK_DB);
        phase_ok
            && self.harm_fine_db.is_finite()
            && self.harm_fine_db <= PURE_LINEAR_MAX_HARM_FINE_DB
            && self.dyn_env_db.is_finite()
            && self.dyn_env_db <= PURE_LINEAR_MAX_DYN_ENV_DB
            && self.skew_amp_err.is_finite()
            && self.skew_amp_err <= PURE_LINEAR_MAX_SKEW_AMP_ERR
            && self.am_mod_db.is_finite()
            && self.am_mod_db <= PURE_LINEAR_MAX_AM_MOD_DB
            && self.fm_cents.is_finite()
            && self.fm_cents <= PURE_LINEAR_MAX_FM_CENTS
            && self.spin_2d_db.is_finite()
            && self.spin_2d_db <= PURE_LINEAR_MAX_SPIN_2D_DB
    }
}

pub(super) struct PureLinearAudioEvalConfig<'a> {
    pub noise_pair: Option<(&'a [f64], &'a [f64])>,
    pub repeatability: Option<&'a RepeatabilityBaseline>,
    pub sample_rate_hz: f64,
    pub single_input: bool,
    pub is_stereo: bool,
}

pub(super) fn eval_pure_linear_uatt_on_audio(
    pairs: StereoTrainingPairs<'_>,
    pred_l: &[f64],
    pred_r: &[f64],
    eval_cfg: PureLinearAudioEvalConfig<'_>,
) -> Result<PureLinearUattCheck, TrainError> {
    let dry_l = pairs.in_l;
    let dry_r = pairs.in_r;
    let tgt_l = pairs.target_l;
    let tgt_r = pairs.target_r;
    let PureLinearAudioEvalConfig {
        noise_pair,
        repeatability,
        sample_rate_hz,
        single_input,
        is_stereo,
    } = eval_cfg;
    let len = tgt_l
        .len()
        .min(tgt_r.len())
        .min(dry_l.len())
        .min(dry_r.len());
    if len <= 16 {
        return Ok(PureLinearUattCheck {
            is_coherent: false,
            phase_lock_db: 0.0,
            harm_fine_db: f64::INFINITY,
            dyn_env_db: f64::INFINITY,
            skew_amp_err: f64::INFINITY,
            am_mod_db: f64::INFINITY,
            fm_cents: f64::INFINITY,
            spin_2d_db: f64::INFINITY,
        });
    }
    let dry_guide = build_dry_guide_signal(&dry_l[..len], &dry_r[..len], single_input);
    let baseline = if let Some(bl) = repeatability {
        let mut copy = bl.clone();
        let n_grp = narrowband_group_count(sample_rate_hz);
        if copy.nb_group_rep.len() != n_grp {
            copy.nb_group_rep.resize(n_grp, 0.0);
        }
        copy
    } else {
        let energy_sum: f64 = tgt_l[..len].iter().map(|&v| v * v).sum::<f64>()
            + tgt_r[..len].iter().map(|&v| v * v).sum::<f64>();
        let active_rms = (energy_sum / ((2 * len) as f64)).sqrt().max(1.0e-9);
        let ext_noise_sq = noise_pair
            .map(|(nl, nr)| {
                let nl_slice = &nl[..nl.len().min(len)];
                let nr_slice = &nr[..nr.len().min(len)];
                let denom = (nl_slice.len() + nr_slice.len()).max(1) as f64;
                (nl_slice.iter().map(|&v| v * v).sum::<f64>()
                    + nr_slice.iter().map(|&v| v * v).sum::<f64>())
                    / denom
            })
            .unwrap_or(0.0);
        RepeatabilityBaseline::deterministic(active_rms, sample_rate_hz, ext_noise_sq)
    };
    let eval = UattEvaluator::with_baseline(
        &dry_guide,
        &tgt_l[..len],
        &tgt_r[..len],
        sample_rate_hz,
        baseline,
        is_stereo,
    )?;
    let summary = eval.evaluate(Tier::Ultra, &pred_l[..len], &pred_r[..len], false)?;
    Ok(PureLinearUattCheck {
        is_coherent: is_phase_coherent(summary.phase_coherence),
        phase_lock_db: summary.domains.phase_lock_db,
        harm_fine_db: summary.domains.harm_fine_db,
        dyn_env_db: summary.domains.dyn_env_db,
        skew_amp_err: summary.domains.skew_amp_err,
        am_mod_db: summary.domains.am_slow_db.max(summary.domains.am_rough_db),
        fm_cents: summary
            .domains
            .fm_vib_cents
            .max(summary.domains.fm_detune_cents),
        spin_2d_db: summary.domains.spin_2d_db,
    })
}

/// Returns `true` when the pure-linear baseline `base_m` (`lin_check`) should be kept instead of
/// promoting a nonlinear `best_cand` (`cand_m`, `cand_lin`), preventing spurious `DynEnv`/`Spin`
/// regressions or worse `UattScore` from replacing an already-compliant linear model.
#[must_use]
pub(super) fn should_keep_linear_base_over_cand(
    base_m: &UattCapsuleMetrics,
    cand_m: &UattCapsuleMetrics,
    lin_check: PureLinearUattCheck,
    cand_lin: PureLinearUattCheck,
) -> bool {
    let dyn_safe = cand_lin.dyn_env_db.is_finite()
        && cand_lin.dyn_env_db <= PURE_LINEAR_MAX_DYN_ENV_DB
        && cand_lin.dyn_env_db <= lin_check.dyn_env_db + 0.15;
    let spin_safe = cand_lin.spin_2d_db.is_finite()
        && cand_lin.spin_2d_db <= PURE_LINEAR_MAX_SPIN_2D_DB
        && cand_lin.spin_2d_db <= lin_check.spin_2d_db + 0.05;
    let ratio_safe = cand_m.top_tier_max_ratio.is_finite()
        && (!base_m.top_tier_max_ratio.is_finite()
            || base_m.top_tier_max_ratio > 1.0
            || cand_m.top_tier_max_ratio <= 1.0);
    let score_not_worse = cand_m.top_tier_uatt_score_db.is_finite()
        && (!base_m.top_tier_uatt_score_db.is_finite()
            || cand_m.top_tier_uatt_score_db <= base_m.top_tier_uatt_score_db);

    if base_m.active_mask[0]
        && lin_check.is_coherent
        && base_m.top_tier_phase_lock_db <= -40.0
        && lin_check.is_pure_linear()
    {
        let phase_gain_ok = cand_m.top_tier_phase_lock_db.is_finite()
            && cand_m.top_tier_phase_lock_db <= base_m.top_tier_phase_lock_db - 3.0;
        let uatt_gain_ok = cand_m.top_tier_uatt_score_db.is_finite()
            && (!base_m.top_tier_uatt_score_db.is_finite()
                || cand_m.top_tier_uatt_score_db <= base_m.top_tier_uatt_score_db - 1.5);
        let clear_win = dyn_safe
            && spin_safe
            && ratio_safe
            && score_not_worse
            && phase_gain_ok
            && (base_m.top_tier_uatt_score_db > 0.0 || uatt_gain_ok);
        !clear_win
    } else {
        let cand_beats_base_obj = cand_m.accept_obj.is_finite()
            && base_m.accept_obj.is_finite()
            && cand_m.accept_obj < base_m.accept_obj - 0.75;
        let uatt_gain_ok = cand_m.top_tier_uatt_score_db.is_finite()
            && cand_m.top_tier_uatt_score_db <= base_m.top_tier_uatt_score_db - 1.5;
        !dyn_safe || !spin_safe || !ratio_safe || (!uatt_gain_ok && !cand_beats_base_obj)
    }
}

/// Renders `model` at `ctx.max_tier` and evaluates all 7 pure-linear UATT indicators against target.
pub(super) fn eval_model_pure_linear_uatt(
    ctx: &HybridCtx<'_>,
    model: &SonaModelF64,
) -> Result<PureLinearUattCheck, TrainError> {
    let n = ctx.pairs.aligned_len();
    let w = ctx.warmup.min(n.saturating_sub(1));
    if n <= w + 16 {
        return Ok(PureLinearUattCheck {
            is_coherent: true,
            phase_lock_db: 0.0,
            harm_fine_db: 0.0,
            dyn_env_db: 0.0,
            skew_amp_err: 0.0,
            am_mod_db: 0.0,
            fm_cents: 0.0,
            spin_2d_db: 0.0,
        });
    }
    let ti = ctx.max_tier.min(3);
    let view = Box::new(materialize_tier_view(model, ti));
    let (pred_l, pred_r) = eval_model_pass2_audio_pred_only(
        ctx.runner,
        &view,
        &ctx.pairs.in_l[..n],
        &ctx.pairs.in_r[..n],
        TIER_QUADS[ti],
    )?;
    let noise_win = ctx.noise_pair.map(|(nl, nr)| (&nl[w..n], &nr[w..n]));
    eval_pure_linear_uatt_on_audio(
        StereoTrainingPairs {
            in_l: &ctx.pairs.in_l[w..n],
            in_r: &ctx.pairs.in_r[w..n],
            target_l: &ctx.pairs.target_l[w..n],
            target_r: &ctx.pairs.target_r[w..n],
        },
        &pred_l[w..n],
        &pred_r[w..n],
        PureLinearAudioEvalConfig {
            noise_pair: noise_win,
            repeatability: ctx.repeatability,
            sample_rate_hz: ctx.config.sample_rate_hz,
            single_input: ctx.config.single_input,
            is_stereo: ctx.config.is_stereo,
        },
    )
}

#[cfg(test)]
mod tests {
    use core::f64::consts::TAU;

    use super::*;

    fn multi_tone_stimulus(n: usize, sr: f64) -> Vec<f64> {
        (0..n)
            .map(|t| {
                let s = (t as f64) / sr;
                let env = 0.25 + 0.75 * (0.5 - 0.5 * (TAU * 2.5 * s).cos());
                env * (0.35 * (TAU * 110.0 * s).sin()
                    + 0.28 * (TAU * 440.0 * s + 0.4).sin()
                    + 0.20 * (TAU * 1_760.0 * s + 1.1).sin())
            })
            .collect()
    }

    #[test]
    fn test_pure_linear_gate_rejects_asymmetric_clipper_and_compressor() {
        let sr = 48_000.0_f64;
        let n = 4_096_usize;
        let dry = multi_tone_stimulus(n, sr);

        // Linear scaled prediction matching linear gain 0.85 passes all 5 indicators.
        let tgt_lin: Vec<f64> = dry.iter().map(|&x| 0.85 * x).collect();
        let lin_cfg = PureLinearAudioEvalConfig {
            noise_pair: None,
            repeatability: None,
            sample_rate_hz: sr,
            single_input: true,
            is_stereo: false,
        };
        let ok = eval_pure_linear_uatt_on_audio(
            StereoTrainingPairs {
                in_l: &dry,
                in_r: &dry,
                target_l: &tgt_lin,
                target_r: &tgt_lin,
            },
            &tgt_lin,
            &tgt_lin,
            PureLinearAudioEvalConfig { ..lin_cfg },
        )
        .unwrap();
        assert!(
            ok.is_pure_linear(),
            "exact linear target failed gate: {ok:?}"
        );

        // Asymmetric soft clipper (tanh(1.6x + 0.35) - tanh(0.35)): linear model fails Skew/DynEnv.
        let bias = 0.35_f64.tanh();
        let tgt_asym: Vec<f64> = dry
            .iter()
            .map(|&x| (1.6 * x + 0.35).tanh() - bias)
            .collect();
        let pred_lin_fit: Vec<f64> = dry.iter().map(|&x| 1.15 * x).collect();
        let asym = eval_pure_linear_uatt_on_audio(
            StereoTrainingPairs {
                in_l: &dry,
                in_r: &dry,
                target_l: &tgt_asym,
                target_r: &tgt_asym,
            },
            &pred_lin_fit,
            &pred_lin_fit,
            PureLinearAudioEvalConfig { ..lin_cfg },
        )
        .unwrap();
        assert!(
            !asym.is_pure_linear(),
            "asymmetric soft clipper must be rejected by multi-domain gate: {asym:?}"
        );

        // Dynamic compressor (gain shrinks on louder envelope): linear model fails DynEnv / AM.
        let mut env = 0.0_f64;
        let tgt_comp: Vec<f64> = dry
            .iter()
            .map(|&x| {
                env = 0.99 * env + 0.01 * x.abs();
                let g = 1.0 / (1.0 + 4.0 * env);
                g * x
            })
            .collect();
        let comp = eval_pure_linear_uatt_on_audio(
            StereoTrainingPairs {
                in_l: &dry,
                in_r: &dry,
                target_l: &tgt_comp,
                target_r: &tgt_comp,
            },
            &pred_lin_fit,
            &pred_lin_fit,
            lin_cfg,
        )
        .unwrap();
        assert!(
            !comp.is_pure_linear(),
            "dynamic compressor must be rejected by multi-domain gate: {comp:?}"
        );
    }

    #[test]
    fn test_pure_linear_gate_fm_cents_ultra_alignment_and_harm_fine_rejection() {
        let lti_with_hf_if_drift = PureLinearUattCheck {
            is_coherent: true,
            phase_lock_db: -41.45,
            harm_fine_db: 0.05,
            dyn_env_db: 0.04,
            skew_amp_err: 0.001,
            am_mod_db: 0.02,
            fm_cents: 3.5,
            spin_2d_db: 0.01,
        };
        assert!(
            lti_with_hf_if_drift.is_pure_linear(),
            "LTI check with fm_cents=3.5 <= 4.0 and harm_fine_db=0.05 must pass: {lti_with_hf_if_drift:?}"
        );

        let weak_nonlinear_harmonics = PureLinearUattCheck {
            harm_fine_db: PURE_LINEAR_MAX_HARM_FINE_DB + 0.05,
            ..lti_with_hf_if_drift
        };
        assert!(
            !weak_nonlinear_harmonics.is_pure_linear(),
            "weak nonlinear target with harm_fine_db > 0.8 must be rejected: {weak_nonlinear_harmonics:?}"
        );

        // Also confirm real harmonic target synthesis exceeds harm_fine_db > 0.8 while keeping
        // envelope/FM indicators small (weak symmetric odd harmonic cubic nonlinearity).
        let sr = 48_000.0_f64;
        let n = 8_192_usize;
        let dry: Vec<f64> = (0..n)
            .map(|t| {
                let s = (t as f64) / sr;
                0.75 * (TAU * 220.0 * s).sin() + 0.25 * (TAU * 550.0 * s).sin()
            })
            .collect();
        let tgt_cubic: Vec<f64> = dry.iter().map(|&x| (1.1 * x).tanh()).collect();
        let pred_lin: Vec<f64> = dry.iter().map(|&x| 0.88 * x).collect();
        let cubic_check = eval_pure_linear_uatt_on_audio(
            StereoTrainingPairs {
                in_l: &dry,
                in_r: &dry,
                target_l: &tgt_cubic,
                target_r: &tgt_cubic,
            },
            &pred_lin,
            &pred_lin,
            PureLinearAudioEvalConfig {
                noise_pair: None,
                repeatability: None,
                sample_rate_hz: sr,
                single_input: true,
                is_stereo: false,
            },
        )
        .unwrap();
        assert!(
            !cubic_check.is_pure_linear()
                && cubic_check.harm_fine_db > PURE_LINEAR_MAX_HARM_FINE_DB,
            "symmetric odd cubic target must be rejected via harm_fine_db > 0.8: {cubic_check:?}"
        );
    }

    #[test]
    fn test_phase2a_keeps_clean_linear_base_when_nonlinear_candidate_adds_spin_or_hurts_uatt() {
        use crate::perceptual::loss::UattDomainRawLoss;
        use crate::perceptual::loss::dual_weights::N_DUAL_DOMAINS;

        let mk_metrics = |phase_db: f64, score_db: f64, max_ratio: f64| UattCapsuleMetrics {
            accept_obj: score_db,
            top_tier_loss: 1.0,
            top_tier_phase_lock_db: phase_db,
            top_tier_uatt_score_db: score_db,
            top_tier_max_ratio: max_ratio,
            top_tier_raw: UattDomainRawLoss::default(),
            all_tier_raws: [UattDomainRawLoss::default(); 4],
            active_mask: [true; N_DUAL_DOMAINS],
            top_tier: Tier::Ultra,
        };
        let lin_ok = PureLinearUattCheck {
            is_coherent: true,
            phase_lock_db: -41.19,
            harm_fine_db: 0.05,
            dyn_env_db: 0.057,
            skew_amp_err: 0.01,
            am_mod_db: 0.02,
            fm_cents: 0.1,
            spin_2d_db: 0.005,
        };
        let base_lti = mk_metrics(-41.19, -5.0, 0.85);

        let bad_nl_cand = mk_metrics(-44.67, -2.5, 1.05);
        let bad_nl_lin = PureLinearUattCheck {
            dyn_env_db: 0.311,
            spin_2d_db: 0.154,
            ..lin_ok
        };
        assert!(should_keep_linear_base_over_cand(
            &base_lti,
            &bad_nl_cand,
            lin_ok,
            bad_nl_lin
        ));

        let good_nl_cand = mk_metrics(-50.5, -10.5, 0.35);
        let good_nl_lin = PureLinearUattCheck {
            phase_lock_db: -50.5,
            dyn_env_db: 0.04,
            spin_2d_db: 0.01,
            ..lin_ok
        };
        assert!(!should_keep_linear_base_over_cand(
            &base_lti,
            &good_nl_cand,
            lin_ok,
            good_nl_lin
        ));

        // Else branch: `base_m.top_tier_phase_lock_db > -40.0` or `!lin_check.is_pure_linear()`.
        let nonlin_base = mk_metrics(-28.0, 1.5, 1.2);
        let nonlin_check = PureLinearUattCheck {
            phase_lock_db: -28.0,
            harm_fine_db: PURE_LINEAR_MAX_HARM_FINE_DB + 0.4,
            ..lin_ok
        };
        let weak_cand = mk_metrics(-30.0, 1.0, 1.1);
        assert!(should_keep_linear_base_over_cand(
            &nonlin_base,
            &weak_cand,
            nonlin_check,
            lin_ok
        ));
        let strong_cand = mk_metrics(-38.0, -0.5, 0.9);
        assert!(!should_keep_linear_base_over_cand(
            &nonlin_base,
            &strong_cand,
            nonlin_check,
            lin_ok
        ));
    }

    #[test]
    fn test_eval_pure_linear_uatt_edge_lengths_noise_pair_and_repeatability_resize() {
        use crate::perceptual::loss::{SharedUattLossEvaluator, UattLossConfig};
        use crate::runner::TrainRunner;
        use crate::solver::pass2_opt::Pass2OptConfig;

        let sr = 48_000.0_f64;
        let dry_short = [0.1_f64; 12];
        let short_res = eval_pure_linear_uatt_on_audio(
            StereoTrainingPairs {
                in_l: &dry_short,
                in_r: &dry_short,
                target_l: &dry_short,
                target_r: &dry_short,
            },
            &dry_short,
            &dry_short,
            PureLinearAudioEvalConfig {
                noise_pair: None,
                repeatability: None,
                sample_rate_hz: sr,
                single_input: true,
                is_stereo: false,
            },
        )
        .unwrap();
        assert!(!short_res.is_pure_linear());

        let n = 1_024_usize;
        let dry = multi_tone_stimulus(n, sr);
        let tgt: Vec<f64> = dry.iter().map(|&x| 0.75 * x).collect();
        let noise = vec![1.0e-5_f64; n];
        let mut bl = RepeatabilityBaseline::deterministic(0.25, sr, 0.0);
        bl.nb_group_rep.truncate(1);
        let with_opts = eval_pure_linear_uatt_on_audio(
            StereoTrainingPairs {
                in_l: &dry,
                in_r: &dry,
                target_l: &tgt,
                target_r: &tgt,
            },
            &tgt,
            &tgt,
            PureLinearAudioEvalConfig {
                noise_pair: Some((&noise, &noise)),
                repeatability: Some(&bl),
                sample_rate_hz: sr,
                single_input: true,
                is_stereo: false,
            },
        )
        .unwrap();
        assert!(with_opts.is_pure_linear());

        let with_noise_only = eval_pure_linear_uatt_on_audio(
            StereoTrainingPairs {
                in_l: &dry,
                in_r: &dry,
                target_l: &tgt,
                target_r: &tgt,
            },
            &tgt,
            &tgt,
            PureLinearAudioEvalConfig {
                noise_pair: Some((&noise, &noise)),
                repeatability: None,
                sample_rate_hz: sr,
                single_input: true,
                is_stereo: false,
            },
        )
        .unwrap();
        assert!(with_noise_only.is_pure_linear());

        // `eval_model_pure_linear_uatt` short window (`n <= w + 16`) and normal path with `noise_pair`.
        let runner = TrainRunner::cpu();
        let short_pairs = StereoTrainingPairs {
            in_l: &dry[..20],
            in_r: &dry[..20],
            target_l: &tgt[..20],
            target_r: &tgt[..20],
        };
        let short_loss = SharedUattLossEvaluator::from_stereo_pairs_and_repeatability(
            short_pairs,
            None,
            None,
            UattLossConfig {
                sample_rate_hz: sr,
                warmup: 10,
                ..UattLossConfig::default()
            },
        )
        .unwrap();
        let cfg = Pass2OptConfig {
            sample_rate_hz: sr,
            warmup_frames: 10,
            ..Pass2OptConfig::default()
        };
        let hctx_short = HybridCtx {
            runner: &runner,
            pairs: short_pairs,
            noise_pair: Some((&noise[..20], &noise[..20])),
            repeatability: Some(&bl),
            contrastive: None,
            full_loss: &short_loss,
            config: cfg,
            warmup: 10,
            max_tau: 256.0,
            kautz_r_max: 0.999,
            max_tier: 0,
            fast_mode: true,
            progress: None,
        };
        let model = SonaModelF64::new(sr);
        let short_model_chk = eval_model_pure_linear_uatt(&hctx_short, &model).unwrap();
        assert!(!short_model_chk.is_pure_linear());

        let full_pairs = StereoTrainingPairs {
            in_l: &dry,
            in_r: &dry,
            target_l: &tgt,
            target_r: &tgt,
        };
        let full_loss = SharedUattLossEvaluator::from_stereo_pairs_and_repeatability(
            full_pairs,
            Some((&noise, &noise)),
            Some(&bl),
            UattLossConfig {
                sample_rate_hz: sr,
                warmup: 32,
                ..UattLossConfig::default()
            },
        )
        .unwrap();
        let hctx_full = HybridCtx {
            pairs: full_pairs,
            noise_pair: Some((&noise, &noise)),
            full_loss: &full_loss,
            warmup: 32,
            ..hctx_short
        };
        let mut lin_model = SonaModelF64::new(sr);
        lin_model.active_fir_taps = 1;
        lin_model.fir_l[0] = 0.75;
        lin_model.fir_r[0] = 0.75;
        lin_model.pre_conv_u_gain = [1.0, 1.0];
        lin_model.direct_s2_u_gain = [0.0, 0.0];
        let full_chk = eval_model_pure_linear_uatt(&hctx_full, &lin_model).unwrap();
        assert!(full_chk.is_pure_linear(), "full_chk={full_chk:?}");
    }

    #[test]
    fn test_incoherent_sentinel_and_excess_spin_do_not_trigger_pure_linear_fast_path() {
        use crate::perceptual::loss::UattDomainRawLoss;
        use crate::perceptual::loss::dual_weights::N_DUAL_DOMAINS;

        let base_ok = PureLinearUattCheck {
            is_coherent: true,
            phase_lock_db: -48.0,
            harm_fine_db: 0.05,
            dyn_env_db: 0.04,
            skew_amp_err: 0.005,
            am_mod_db: 0.02,
            fm_cents: 0.2,
            spin_2d_db: 0.01,
        };
        assert!(base_ok.is_pure_linear());
        let high_spin = PureLinearUattCheck {
            spin_2d_db: PURE_LINEAR_MAX_SPIN_2D_DB + 0.02,
            ..base_ok
        };
        assert!(!high_spin.is_pure_linear());

        let mk_metrics =
            |phase_db: f64, score_db: f64, max_ratio: f64, active0: bool| -> UattCapsuleMetrics {
                let mut active_mask = [true; N_DUAL_DOMAINS];
                active_mask[0] = active0;
                UattCapsuleMetrics {
                    accept_obj: score_db,
                    top_tier_loss: 1.0,
                    top_tier_phase_lock_db: phase_db,
                    top_tier_uatt_score_db: score_db,
                    top_tier_max_ratio: max_ratio,
                    top_tier_raw: UattDomainRawLoss::default(),
                    all_tier_raws: [UattDomainRawLoss::default(); 4],
                    active_mask,
                    top_tier: Tier::Ultra,
                }
            };

        // Incoherent `-120.0` sentinel (`is_coherent = false` or `active_mask[0] = false`) must
        // route to the improvement branch instead of requiring `-120 - 3 = -123 dB`.
        let incoherent_lin = PureLinearUattCheck {
            is_coherent: false,
            phase_lock_db: -120.0,
            ..base_ok
        };
        let incoherent_base = mk_metrics(-120.0, 2.0, 1.3, false);
        let better_cand = mk_metrics(-120.0, -0.5, 0.85, false);
        assert!(!should_keep_linear_base_over_cand(
            &incoherent_base,
            &better_cand,
            incoherent_lin,
            incoherent_lin
        ));

        let incoherent_active0 = mk_metrics(-120.0, 1.5, 1.2, true);
        assert!(!should_keep_linear_base_over_cand(
            &incoherent_active0,
            &better_cand,
            incoherent_lin,
            incoherent_lin
        ));
    }
}
