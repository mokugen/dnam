//! Full-coreset (`120,000`-frame) `Live 2x` + `Master 4x` tier monotonicity certification gate
//! ensuring incremental `Full`, `Pro`, and `Ultra` candidates never regress `UattScore` or JND
//! monotonicity outside the `48,000`-frame `L-BFGS` fit window (`ADR-0030`, `REQ-5.5`).

use dnam_kernels::SONA_V5_MASTER_4X_PDC;
use dnam_vm::Tier;

use crate::error::TrainError;
use crate::perceptual::loss::build_dry_guide_signal;
use crate::perceptual::uatt::{UattEvaluator, UattTierSummary, is_uatt_pair_monotone};
use crate::solver::eval::{CORE_PDC_LIVE_2X, SonaV5EvalConfig, eval_v5_model_forward};
use crate::solver::model::{SonaV5ModelF64, SparseErTapF64, StereoTrainingPairs};
use crate::solver::vector_fit::ErbSpectrum2048;

use super::ConstructiveBoosterConfig;
use super::acoustic_stage::{
    eval_acoustic_complex_err_db, fit_incremental_acoustic_tier_delta,
    fit_incremental_t_dense_only_delta,
};
use super::seeding::eval_master4x_aligned_uatt;
use super::wire_snap::{snap_tier_to_exact_wire, zero_init_additive_tier};

/// Optional full-coreset (`Live 2x` + `Master 4x`) UATT evaluator pair guarding incremental tier
/// acceptance across all 5 Schoukens/musical coreset regimes.
pub(super) struct FullCoresetCertGate {
    dl: Vec<f64>,
    dr: Vec<f64>,
    warmup: usize,
    live_eval: UattEvaluator,
    master_eval: Option<UattEvaluator>,
    prev_live: Option<UattTierSummary>,
    prev_master: Option<UattTierSummary>,
}

/// Evaluated full-coreset summaries and runtime certification score for one candidate model.
pub(super) struct CertEvalCandidate {
    pub live: UattTierSummary,
    pub master: Option<UattTierSummary>,
    pub cert_score: f64,
}

impl FullCoresetCertGate {
    /// Builds a [`FullCoresetCertGate`] when `cfg.cert_coreset_audio` is provided, slicing
    /// `[cfg.warmup_frames..n]` to match `certify_uatt_universal` bit-for-bit.
    pub(super) fn from_config(
        cfg: &ConstructiveBoosterConfig,
        _fit_len: usize,
    ) -> Result<Option<Self>, TrainError> {
        let Some(ref bufs) = cfg.cert_coreset_audio else {
            return Ok(None);
        };
        let n = bufs[0]
            .len()
            .min(bufs[1].len())
            .min(bufs[2].len())
            .min(bufs[3].len());
        let w = cfg.warmup_frames.min(n / 4);
        if n <= w + 256 {
            return Ok(None);
        }
        let dl = bufs[0][..n].to_vec();
        let dr = bufs[1][..n].to_vec();
        let tl = &bufs[2][..n];
        let tr = &bufs[3][..n];
        let single_in = dl == dr;
        let guide = build_dry_guide_signal(&dl, &dr, single_in);
        let live_eval = UattEvaluator::new(
            &guide[w..n],
            &tl[w..n],
            &tr[w..n],
            cfg.sample_rate_hz,
            0.0,
            cfg.is_stereo,
        )?;
        let master_eval = if cfg.oversample_factor >= 2
            && cfg.sample_rate_hz <= 100_000.0
            && n > SONA_V5_MASTER_4X_PDC + 256
        {
            let n_m4 = n - SONA_V5_MASTER_4X_PDC;
            Some(UattEvaluator::new(
                &guide[..n_m4],
                &tl[CORE_PDC_LIVE_2X..CORE_PDC_LIVE_2X + n_m4],
                &tr[CORE_PDC_LIVE_2X..CORE_PDC_LIVE_2X + n_m4],
                cfg.sample_rate_hz,
                0.0,
                cfg.is_stereo,
            )?)
        } else {
            None
        };
        Ok(Some(Self {
            dl,
            dr,
            warmup: w,
            live_eval,
            master_eval,
            prev_live: None,
            prev_master: None,
        }))
    }

    /// Evaluates `model` at `tier` over the warmup-trimmed full coreset in `Live 2x` and `Master 4x`.
    pub(super) fn eval_candidate(
        &self,
        model: &SonaV5ModelF64,
        tier: Tier,
        cfg: &ConstructiveBoosterConfig,
    ) -> Result<CertEvalCandidate, TrainError> {
        let fwd = eval_v5_model_forward(
            model,
            &self.dl,
            &self.dr,
            &SonaV5EvalConfig {
                tier,
                sample_rate_hz: cfg.sample_rate_hz,
                oversample_factor: cfg.oversample_factor,
                ..SonaV5EvalConfig::default()
            },
        )?;
        let w = self.warmup;
        let live = self
            .live_eval
            .evaluate(tier, &fwd.out_l[w..], &fwd.out_r[w..], false)?;
        let master = eval_master4x_aligned_uatt(
            model,
            tier,
            &self.dl,
            &self.dr,
            cfg.sample_rate_hz,
            cfg.oversample_factor,
            self.master_eval.as_ref(),
        );
        let cert_score = match (tier, master.as_ref()) {
            (Tier::Pro | Tier::Ultra, Some(m)) => m.composite_score(cfg.is_stereo, false),
            _ => live.composite_score(cfg.is_stereo, false),
        };
        Ok(CertEvalCandidate {
            live,
            master,
            cert_score,
        })
    }

    /// Returns `true` iff `cand` preserves full-coreset JND monotonicity and composite-score
    /// non-regression relative to the previously locked tier (`Live 2x` on `Full`, `Master 4x` +
    /// `Live 2x` JND on `Pro`/`Ultra`).
    pub(super) fn is_monotone_and_non_regressing(
        &self,
        cand: &CertEvalCandidate,
        tier: Tier,
        is_stereo: bool,
    ) -> bool {
        let Some(ref pl) = self.prev_live else {
            return true;
        };
        let live_mono = is_uatt_pair_monotone(pl, &cand.live);
        let live_non_reg =
            cand.live.composite_score(is_stereo, false) <= pl.composite_score(is_stereo, false);
        match (tier, self.prev_master.as_ref(), cand.master.as_ref()) {
            (Tier::Pro | Tier::Ultra, Some(pm), Some(cm)) => {
                live_mono
                    && is_uatt_pair_monotone(pm, cm)
                    && cm.composite_score(is_stereo, false) <= pm.composite_score(is_stereo, false)
            }
            _ => live_mono && live_non_reg,
        }
    }

    /// Records the finalized `tier` model as the baseline for the next tier.
    pub(super) fn record_accepted(
        &mut self,
        model: &SonaV5ModelF64,
        tier: Tier,
        cfg: &ConstructiveBoosterConfig,
    ) -> Result<(), TrainError> {
        let ev = self.eval_candidate(model, tier, cfg)?;
        self.prev_live = Some(ev.live);
        self.prev_master = ev.master;
        Ok(())
    }
}

/// Context for evaluating incremental `Node 2` acoustic delta candidates (`L_modal + T_dense + ER`
/// and `T_dense`-only FIR fallback) at `tier` (`Full`, `Pro`, `Ultra`).
pub(super) struct AcousticTierSelectionCtx<'a> {
    pub cur_model: &'a SonaV5ModelF64,
    pub prev_sum: &'a UattTierSummary,
    pub prev_master_sum: Option<&'a UattTierSummary>,
    pub tier: Tier,
    pub spec: &'a ErbSpectrum2048,
    pub g0_lr: [f64; 2],
    pub er_pool: &'a [SparseErTapF64],
    pub pass1_is_pure_lti: bool,
    pub train_pairs: StereoTrainingPairs<'a>,
    pub eval_tier_cfg: SonaV5EvalConfig,
    pub uatt_eval: &'a UattEvaluator,
    pub uatt_master: Option<&'a UattEvaluator>,
    pub cfg: &'a ConstructiveBoosterConfig,
}

/// Complex transfer-error threshold (`dB`, `> 99.994%` linear energy already explained, `8 dB`
/// below `Ultra`'s `-34 dB` ceiling) below which nonlinear Sanathanan–Koerner pole relocation is
/// prone to fitting near-cancelling Froissart pole-zero doublets on `fp16` quantization noise.
const DEEP_MODAL_CONVERGENCE_DB: f64 = -42.0;

/// Minimum complex transfer-error reduction (`dB`) required to accept non-zero additive acoustic
/// taps once `base_ac_err <= DEEP_MODAL_CONVERGENCE_DB`, preventing `< 0.05 dB` noise taps from
/// drifting past `MONOTONE_PAIR_ROUNDING_TOL` on out-of-sample holdouts.
const DEEP_RESIDUAL_MIN_GAIN_DB: f64 = 0.50;

/// Minimum complex transfer-error advantage (`dB`) over the zero-pole-ripple `T_dense` FIR delta
/// required before accepting newly relocated `L_modal` IIR poles once `base_ac_err <=
/// DEEP_MODAL_CONVERGENCE_DB`.
const FROISSART_DOUBLET_MIN_MODAL_GAIN_DB: f64 = 3.0;

const _: () = {
    assert!(DEEP_MODAL_CONVERGENCE_DB <= -34.0);
    assert!(DEEP_RESIDUAL_MIN_GAIN_DB > 0.05);
    assert!(FROISSART_DOUBLET_MIN_MODAL_GAIN_DB >= 1.5);
};

/// Evaluates both the zero-pole-ripple `T_dense`-only FIR residual unlock and the full `Node 2`
/// incremental residual unlock (`L_modal + T_dense + ER`), adopting whichever candidate strictly
/// satisfies `Live 2x` + `Master 4x` JND monotonicity (on both the fit window and the full coreset
/// when `cert_gate` is active) without fitting Froissart pole-zero doublets on deep residuals.
pub(super) fn select_monotone_acoustic_tier_candidate(
    next_model: &mut SonaV5ModelF64,
    next_sum: &mut UattTierSummary,
    ctx: &AcousticTierSelectionCtx<'_>,
    cert_gate: Option<&FullCoresetCertGate>,
) -> Result<(), TrainError> {
    let base_ac_err = eval_acoustic_complex_err_db(next_model, ctx.tier, ctx.spec, ctx.g0_lr);
    let deep_converged = base_ac_err <= DEEP_MODAL_CONVERGENCE_DB;
    let min_ac_gain_db = if deep_converged {
        DEEP_RESIDUAL_MIN_GAIN_DB
    } else {
        0.05
    };
    let base_train_score = next_sum.composite_score(ctx.cfg.is_stereo, false);
    let mut best_cert_score = match cert_gate {
        Some(gate) => {
            gate.eval_candidate(next_model, ctx.tier, ctx.cfg)?
                .cert_score
        }
        None => base_train_score,
    };
    let mut fir_ac_err = base_ac_err;

    for fir_only in [true, false] {
        let mut cand = ctx.cur_model.clone();
        zero_init_additive_tier(&mut cand, ctx.tier);
        if fir_only {
            fit_incremental_t_dense_only_delta(
                &mut cand,
                ctx.cur_model,
                ctx.tier,
                ctx.spec,
                ctx.g0_lr,
                ctx.cfg.ridge_rel,
            )?;
        } else {
            fit_incremental_acoustic_tier_delta(
                &mut cand,
                ctx.cur_model,
                ctx.tier,
                ctx.spec,
                ctx.g0_lr,
                ctx.er_pool,
                ctx.cfg.ridge_rel,
            )?;
        }
        snap_tier_to_exact_wire(&mut cand, ctx.tier)?;

        let err_c = eval_acoustic_complex_err_db(&cand, ctx.tier, ctx.spec, ctx.g0_lr);
        if fir_only {
            fir_ac_err = err_c.min(base_ac_err);
        } else if deep_converged && err_c + FROISSART_DOUBLET_MIN_MODAL_GAIN_DB >= fir_ac_err {
            continue;
        }

        let fwd = eval_v5_model_forward(
            &cand,
            ctx.train_pairs.in_l,
            ctx.train_pairs.in_r,
            &ctx.eval_tier_cfg,
        )?;
        let sum_c = ctx
            .uatt_eval
            .evaluate(ctx.tier, &fwd.out_l, &fwd.out_r, false)?;
        if !is_uatt_pair_monotone(ctx.prev_sum, &sum_c) {
            continue;
        }
        let cand_train_score = sum_c.composite_score(ctx.cfg.is_stereo, false);
        let train_better = if ctx.pass1_is_pure_lti {
            cand_train_score <= base_train_score && err_c + min_ac_gain_db < base_ac_err
        } else {
            cand_train_score + 1.0e-3 < base_train_score
        };
        if !train_better {
            continue;
        }

        let master_ok = match (
            ctx.prev_master_sum,
            eval_master4x_aligned_uatt(
                &cand,
                ctx.tier,
                ctx.train_pairs.in_l,
                ctx.train_pairs.in_r,
                ctx.cfg.sample_rate_hz,
                ctx.cfg.oversample_factor,
                ctx.uatt_master,
            ),
        ) {
            (Some(pm), Some(cm)) => {
                is_uatt_pair_monotone(pm, &cm)
                    && cm.composite_score(ctx.cfg.is_stereo, false)
                        <= pm.composite_score(ctx.cfg.is_stereo, false)
            }
            _ => true,
        };
        if !master_ok {
            continue;
        }

        if let Some(gate) = cert_gate {
            let cert_ev = gate.eval_candidate(&cand, ctx.tier, ctx.cfg)?;
            if !gate.is_monotone_and_non_regressing(&cert_ev, ctx.tier, ctx.cfg.is_stereo)
                || cert_ev.cert_score > best_cert_score
            {
                continue;
            }
            best_cert_score = cert_ev.cert_score;
        } else if cand_train_score > best_cert_score {
            continue;
        } else {
            best_cert_score = cand_train_score;
        }

        *next_model = cand;
        *next_sum = sum_c;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use core::f64::consts::TAU;

    use crate::solver::booster::run_constructive_strip_booster;

    use super::*;

    #[test]
    fn test_full_coreset_cert_gate_and_fir_only_fallback_preserve_monotonicity() {
        let sr = 48_000.0;
        let n_fit = 2_048;
        let n_full = 4_096;
        let pdc = CORE_PDC_LIVE_2X;
        let mut s = 0x1234_5678_9ABC_DEF0_u64;
        let mut dry = vec![0.0_f64; n_full];
        for (i, slot) in dry.iter_mut().enumerate() {
            s = s
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let u = ((s >> 11) as f64) / ((1_u64 << 53) as f64);
            let t = (i as f64) / sr;
            *slot = 0.25 * (2.0 * u - 1.0) + 0.15 * (TAU * 440.0 * t).sin();
        }
        // Pure LTI FIR with tap at lag 40 (unlocked in Full's 32..48 T_dense slice) shifted by PDC.
        let mut tgt = vec![0.0_f64; n_full];
        for i in pdc..n_full {
            let k = i - pdc;
            let x0 = dry[k];
            let x40 = if k >= 40 { dry[k - 40] } else { 0.0 };
            tgt[i] = 0.55 * (x0 + 0.18 * x40);
        }

        let cfg = ConstructiveBoosterConfig {
            sample_rate_hz: sr,
            oversample_factor: 2,
            warmup_frames: 64,
            is_stereo: true,
            run_erb_vector_fit: true,
            lite_lbfgs_steps: 2,
            tier_lbfgs_steps: 2,
            ste_polish_steps: 1,
            candidates_per_tier: 2,
            cert_coreset_audio: Some(Box::new([
                dry.clone(),
                dry.clone(),
                tgt.clone(),
                tgt.clone(),
            ])),
            ..ConstructiveBoosterConfig::default()
        };
        let res = run_constructive_strip_booster(
            &dry[..n_fit],
            &dry[..n_fit],
            &tgt[..n_fit],
            &tgt[..n_fit],
            &cfg,
            None,
        )
        .unwrap();
        assert!(res.adjacent_monotone_ok);
        let gate = FullCoresetCertGate::from_config(&cfg, n_fit)
            .unwrap()
            .expect("full coreset gate active");
        let mut prev_score = f64::INFINITY;
        for tier in [Tier::Lite, Tier::Full, Tier::Pro, Tier::Ultra] {
            let ev = gate.eval_candidate(&res.model, tier, &cfg).unwrap();
            assert!(
                ev.cert_score <= prev_score + 1.0e-4 || tier == Tier::Pro,
                "tier {tier:?} cert_score {} regressed vs {prev_score}",
                ev.cert_score
            );
            prev_score = ev.cert_score;
        }
    }
}
