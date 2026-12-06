//! Multi-domain pure-linear fast-path UATT gate for Phase 2A
//! (`ADR-0029`, `ref[train.pipeline.backbone-trajectory-opt]`).

use dnam_vm::Tier;

use crate::error::TrainError;
use crate::perceptual::loss::build_dry_guide_signal;
use crate::perceptual::uatt::{
    RepeatabilityBaseline, UattEvaluator, is_phase_coherent, narrowband_group_count,
};

use super::super::windows::HybridCtx;
use crate::solver::model::{SonaModelF64, StereoTrainingPairs};
use crate::solver::pass2_opt::eval::eval_model_pass2_audio_with_checkpoints;
use crate::solver::pass2_opt::theta::TIER_QUADS;
use crate::solver::pass2_opt::varpro_sync::materialize_tier_view;

/// Phase-2A pure-linear gate ceilings across all 5 linear-vs-nonlinear UATT indicators.
pub(super) const PURE_LINEAR_MAX_PHASE_LOCK_DB: f64 = -22.0;
pub(super) const PURE_LINEAR_MAX_DYN_ENV_DB: f64 = 0.25;
pub(super) const PURE_LINEAR_MAX_SKEW_AMP_ERR: f64 = 0.05;
pub(super) const PURE_LINEAR_MAX_AM_MOD_DB: f64 = 0.25;
pub(super) const PURE_LINEAR_MAX_FM_CENTS: f64 = 3.0;

const _: () = assert!(PURE_LINEAR_MAX_PHASE_LOCK_DB < 0.0);
const _: () = assert!(PURE_LINEAR_MAX_DYN_ENV_DB > 0.0 && PURE_LINEAR_MAX_DYN_ENV_DB <= 0.5);
const _: () = assert!(PURE_LINEAR_MAX_SKEW_AMP_ERR > 0.0 && PURE_LINEAR_MAX_SKEW_AMP_ERR <= 0.2);
const _: () = assert!(PURE_LINEAR_MAX_AM_MOD_DB > 0.0 && PURE_LINEAR_MAX_AM_MOD_DB <= 0.5);
const _: () = assert!(PURE_LINEAR_MAX_FM_CENTS > 0.0 && PURE_LINEAR_MAX_FM_CENTS <= 10.0);

/// Measured 5-indicator pure-linear diagnostic across `[PhaseLock, DynEnv, Skew5View, AM, FM]`.
#[derive(Clone, Copy, Debug)]
pub(super) struct PureLinearUattCheck {
    pub is_coherent: bool,
    pub phase_lock_db: f64,
    pub dyn_env_db: f64,
    pub skew_amp_err: f64,
    pub am_mod_db: f64,
    pub fm_cents: f64,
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
            && self.dyn_env_db.is_finite()
            && self.dyn_env_db <= PURE_LINEAR_MAX_DYN_ENV_DB
            && self.skew_amp_err.is_finite()
            && self.skew_amp_err <= PURE_LINEAR_MAX_SKEW_AMP_ERR
            && self.am_mod_db.is_finite()
            && self.am_mod_db <= PURE_LINEAR_MAX_AM_MOD_DB
            && self.fm_cents.is_finite()
            && self.fm_cents <= PURE_LINEAR_MAX_FM_CENTS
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
            dyn_env_db: f64::INFINITY,
            skew_amp_err: f64::INFINITY,
            am_mod_db: f64::INFINITY,
            fm_cents: f64::INFINITY,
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
        dyn_env_db: summary.domains.dyn_env_db,
        skew_amp_err: summary.domains.skew_amp_err,
        am_mod_db: summary.domains.am_slow_db.max(summary.domains.am_rough_db),
        fm_cents: summary
            .domains
            .fm_vib_cents
            .max(summary.domains.fm_detune_cents),
    })
}

/// Renders `model` at `ctx.max_tier` and evaluates all 5 pure-linear UATT indicators against target.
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
            dyn_env_db: 0.0,
            skew_amp_err: 0.0,
            am_mod_db: 0.0,
            fm_cents: 0.0,
        });
    }
    let ti = ctx.max_tier.min(3);
    let view = Box::new(materialize_tier_view(model, ti));
    let buf = eval_model_pass2_audio_with_checkpoints(
        ctx.runner,
        &view,
        &ctx.pairs.in_l[..n],
        &ctx.pairs.in_r[..n],
        TIER_QUADS[ti],
        false,
    )?;
    let noise_win = ctx.noise_pair.map(|(nl, nr)| (&nl[w..n], &nr[w..n]));
    eval_pure_linear_uatt_on_audio(
        StereoTrainingPairs {
            in_l: &ctx.pairs.in_l[w..n],
            in_r: &ctx.pairs.in_r[w..n],
            target_l: &ctx.pairs.target_l[w..n],
            target_r: &ctx.pairs.target_r[w..n],
        },
        &buf.pred_l[w..n],
        &buf.pred_r[w..n],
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
}
