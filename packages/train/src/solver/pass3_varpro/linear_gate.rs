//! Universal Pass-3 pure-linear parsimony gate omitting nonlinear `CoreQuad` readout columns
//! (`w_ro[..][6..12]`) and `2×` oversampling when pure-linear `ModalConvolver` + `Op-T` + `ro_pole`
//! bases already explain the target (`ref[train.pipeline.nested-varpro-schur]`, `REQ-1.9`).

use crate::error::TrainError;
use crate::perceptual::uatt::{UattCertTargetCache, UattFastCertMetrics};
use crate::runner::TrainRunner;

use super::super::model::{SonaModelF64, StereoTrainingPairs};
use super::super::pass2_opt::eval::eval_model_pass2_audio_with_checkpoints;
use super::super::pass2_opt::theta::TIER_QUADS;
use super::super::pass2_opt::varpro_sync::materialize_tier_view;
use super::{
    Pass3InnerOutcome, Pass3VarProOptions, Pass3VarProReport, run_pass3_varpro_readout_inner,
};

const PARSIMONY_UNCONVERGED_NESR_BAILOUT: f64 = 0.25;
const PARSIMONY_DEEP_PHASE_LOCK_DB: f64 = -60.0;
const PARSIMONY_MAX_PHASE_REGRESSION_DB: f64 = 0.6;
const PARSIMONY_DEEP_PHASE_REGRESSION_DB: f64 = 1.5;
const PARSIMONY_MAX_LTAS_REGRESSION_DB: f64 = 0.03;
const PARSIMONY_LIN_MAX_DYN_ENV_DB: f64 = 0.25;
const PARSIMONY_LIN_MAX_LTAS_DB: f64 = 0.10;
const PARSIMONY_MAX_DYN_ENV_REGRESSION_DB: f64 = 0.05;

const _: () = assert!(
    PARSIMONY_UNCONVERGED_NESR_BAILOUT > 0.0
        && PARSIMONY_UNCONVERGED_NESR_BAILOUT <= 1.0
        && PARSIMONY_MAX_PHASE_REGRESSION_DB > 0.0
        && PARSIMONY_DEEP_PHASE_REGRESSION_DB > PARSIMONY_MAX_PHASE_REGRESSION_DB
        && PARSIMONY_MAX_LTAS_REGRESSION_DB > 0.0
        && PARSIMONY_MAX_DYN_ENV_REGRESSION_DB > 0.0
);

/// Returns `true` when all `CoreQuad` nonlinear wave-shaping/SVF drives (`adaa_drive`,
/// `wavefolder_mix`, `svf_k_nl`) are zero.
#[must_use]
pub(super) fn has_zero_core_nonlinear_drives(model: &SonaModelF64) -> bool {
    model.core_quads.iter().all(|q| {
        q.adaa_drive.iter().all(|&v| v.abs() <= 1.0e-12)
            && q.wavefolder_mix.iter().all(|&v| v.abs() <= 1.0e-12)
            && q.svf_k_nl.iter().all(|&v| v.abs() <= 1.0e-12)
    })
}

fn eval_pass3_fast_cert(
    runner: &TrainRunner,
    model: &SonaModelF64,
    pairs: &StereoTrainingPairs<'_>,
    w: usize,
    cache: &mut UattCertTargetCache,
) -> Result<UattFastCertMetrics, TrainError> {
    let n = pairs.aligned_len();
    let view = materialize_tier_view(model, 3);
    let buf = eval_model_pass2_audio_with_checkpoints(
        runner,
        &view,
        &pairs.in_l[..n],
        &pairs.in_r[..n],
        TIER_QUADS[3],
        false,
    )?;
    cache.eval_fast_cert_cached(&buf.pred_l[w..n], &buf.pred_r[w..n])
}

/// Evaluates whether the pure-linear subspace (`suppress_post_core_lane_mask = u64::MAX`,
/// `oversample_upper_tiers_2x = false`) explains the target accurately without nonlinear `CoreQuad`
/// overfitting, replacing `model` and returning `Some((report, outcome))` when adopted.
pub(super) fn maybe_select_pure_linear_pass3(
    runner: &TrainRunner,
    model: &mut SonaModelF64,
    base_snapshot: &SonaModelF64,
    pairs: &StereoTrainingPairs<'_>,
    w: usize,
    full_outcome: Pass3InnerOutcome,
    skip_spectral_refine: bool,
) -> Result<Option<(Pass3VarProReport, Pass3InnerOutcome)>, TrainError> {
    if has_zero_core_nonlinear_drives(base_snapshot) {
        return Ok(None);
    }
    let n = pairs.aligned_len();
    let m = n.saturating_sub(w).max(1);
    let tgt_var = 0.5
        * (pairs.target_l[w..n].iter().map(|&v| v * v).sum::<f64>()
            + pairs.target_r[w..n].iter().map(|&v| v * v).sum::<f64>())
        / (m as f64);
    if !tgt_var.is_finite()
        || tgt_var <= 1.0e-18
        || n <= w + 16
        || !full_outcome.ultra_mse.is_finite()
        || full_outcome.ultra_mse / tgt_var >= PARSIMONY_UNCONVERGED_NESR_BAILOUT
    {
        return Ok(None);
    }

    let mut lin_model = base_snapshot.clone();
    lin_model.oversample_upper_tiers_2x = false;
    lin_model.tier_overrides = [None, None, None, None];
    lin_model.prefix_override_needed = [false; 4];
    let lin_opts = Pass3VarProOptions {
        suppress_direct_s2_linear: false,
        suppress_post_core_lane_mask: u64::MAX,
        skip_spectral_refine,
    };
    let (lin_rep, lin_out) =
        run_pass3_varpro_readout_inner(runner, &mut lin_model, pairs, w, lin_opts)?;
    let mut cache = UattCertTargetCache::new(
        &pairs.in_l[w..n],
        &pairs.target_l[w..n],
        &pairs.target_r[w..n],
        model.sample_rate_hz,
        0.0,
    )?;
    let full_cert = eval_pass3_fast_cert(runner, model, pairs, w, &mut cache)?;
    let lin_cert = eval_pass3_fast_cert(runner, &lin_model, pairs, w, &mut cache)?;
    let full_phase_finite = full_cert.phase_lock_db.is_finite();
    let lin_phase_finite = lin_cert.phase_lock_db.is_finite();
    let phase_tol = if full_phase_finite && full_cert.phase_lock_db <= PARSIMONY_DEEP_PHASE_LOCK_DB
    {
        PARSIMONY_DEEP_PHASE_REGRESSION_DB
    } else {
        PARSIMONY_MAX_PHASE_REGRESSION_DB
    };
    let phase_ok = lin_phase_finite
        && (!full_phase_finite || lin_cert.phase_lock_db <= full_cert.phase_lock_db + phase_tol);
    let dyn_ok = lin_cert.dyn_env_db.is_finite()
        && lin_cert.dyn_env_db <= PARSIMONY_LIN_MAX_DYN_ENV_DB
        && (!full_cert.dyn_env_db.is_finite()
            || lin_cert.dyn_env_db <= full_cert.dyn_env_db + PARSIMONY_MAX_DYN_ENV_REGRESSION_DB);
    let ltas_ok = lin_cert.tone_ltas_db.is_finite()
        && lin_cert.tone_ltas_db <= PARSIMONY_LIN_MAX_LTAS_DB
        && (!full_cert.tone_ltas_db.is_finite()
            || lin_cert.tone_ltas_db <= full_cert.tone_ltas_db + PARSIMONY_MAX_LTAS_REGRESSION_DB);
    let adopt = phase_ok && dyn_ok && ltas_ok;
    if adopt {
        *model = lin_model;
        Ok(Some((lin_rep, lin_out)))
    } else {
        Ok(None)
    }
}

#[cfg(test)]
mod tests {
    use core::f64::consts::TAU;

    use crate::solver::pass3_varpro::run_pass3_varpro_readout;

    use super::*;

    #[test]
    fn test_pure_linear_parsimony_gate_selects_linear_on_lti_and_keeps_nonlinear_on_tanh() {
        let runner = TrainRunner::cpu();
        let sr = 48_000.0_f64;
        let n = 1_536_usize;
        let in_l: Vec<f64> = (0..n)
            .map(|t| {
                let ts = (t as f64) / sr;
                0.35 * (TAU * 110.0 * ts).sin()
                    + 0.25 * (TAU * 620.0 * ts).cos()
                    + 0.15 * (TAU * 2_400.0 * ts).sin()
            })
            .collect();
        let in_r = in_l.clone();

        // Populate nonlinear CoreQuads on both tests to verify parsimony gating behavior.
        let mut seed_model = SonaModelF64::new(sr);
        seed_model.active_fir_taps = 64;
        seed_model.oversample_upper_tiers_2x = true;
        seed_model.core_quads[0].svf_g = [0.05, 0.12, 0.3, 0.8];
        seed_model.core_quads[0].svf_k = [1.2; 4];
        seed_model.core_quads[0].tone_dir = [0.75; 4];
        seed_model.core_quads[0].adaa_drive = [1.5, 2.5, 4.0, 6.0];
        assert!(!has_zero_core_nonlinear_drives(&seed_model));

        // Case A: Pure LTI FIR target -> parsimony gate must adopt pure-linear (w_ro == 0, 1x).
        let mut lti_tgt_l = vec![0.0_f64; n];
        for t in 0..n {
            lti_tgt_l[t] = 0.65 * in_l[t] + if t >= 6 { -0.25 * in_l[t - 6] } else { 0.0 };
        }
        let mut lti_model = seed_model.clone();
        let lti_rep = run_pass3_varpro_readout(
            &runner,
            &mut lti_model,
            &in_l,
            &in_r,
            &lti_tgt_l,
            &lti_tgt_l,
            64,
        )
        .unwrap();
        assert!(lti_rep.tier_mse[3] < 1.0e-5, "mse={}", lti_rep.tier_mse[3]);
        assert!(!lti_model.oversample_upper_tiers_2x);
        assert!(
            lti_model
                .w_ro
                .iter()
                .all(|row| row[6..12].iter().all(|&v| v == 0.0))
        );

        // Case B: Nonlinear distortion target -> must keep nonlinear CoreQuad readouts active.
        let nl_tgt_l: Vec<f64> = in_l
            .iter()
            .map(|&x| 0.40 * x + 0.35 * (3.5 * x).tanh())
            .collect();
        let mut nl_model = seed_model;
        let nl_rep = run_pass3_varpro_readout(
            &runner,
            &mut nl_model,
            &in_l,
            &in_r,
            &nl_tgt_l,
            &nl_tgt_l,
            64,
        )
        .unwrap();
        assert!(nl_rep.tier_mse[3] < 0.02);
        assert!(
            nl_model
                .w_ro
                .iter()
                .any(|row| row[6..12].iter().any(|&v| v.abs() > 1.0e-4)),
            "nonlinear target should retain CoreQuad w_ro columns"
        );
    }
}
