//! Dual-rate (`Live 2x` + `Master 4x`) short-lag (`1..=6` host samples) `1x` reflection
//! candidate probing and bilinear Gauss–Newton handoff for Pass-1 ERB Vector Fitting (`ADR-0030`,
//! `REQ-5.5`, `ref[dsp.op-t.ring.declaration]`).

use crate::solver::model::SparseErTapF64;

use super::super::kautz_map::{SparseErErbCtx, solve_joint_modal_and_er_gains_dual_erb};
use super::super::metrics::complex_fit_metrics;
use super::super::sk_solver::RelocatedModalPole;
use super::{PostModalFit, eval_post_modal_only};

/// Minimum dual-rate (`Live 2x` + `Master 4x`) complex ERB residual reduction (`6.0 dB` = `4x`
/// power reduction) required to unlock short `1..=6`-sample `1x` reflections when `cur_er` is
/// already saturated (`cur_er.len() >= max_er`), recovering genuine `1x` short FIR/ITD taps
/// despite crowded multisine notch-comb ripples without inducing `(H_modal, C_short)` pole-zero
/// gauge drift on pure modal+room cabinets (`REQ-5.5`, `ref[dsp.op-t.ring.declaration]`).
const CROWDED_SHORT_LAG_MIN_DUAL_GAIN_DB: f64 = 6.0;
/// Minimum dual-rate complex ERB residual reduction (`3.0 dB` = `2x` power reduction) required to
/// unlock short `1..=6`-sample `1x` reflections when `cur_er` is sparse (`cur_er.len() < max_er`),
/// preventing unexcited-stopband Nyquist comb blowup (`[-4, +4, -4, ...]`) on pure-modal cabinets.
const SPARSE_SHORT_LAG_MIN_DUAL_GAIN_DB: f64 = 3.0;
/// Maximum physically admissible per-tap gain on newly probed short `1..=6`-sample reflections
/// (rejects rail-to-rail `±4.0` Nyquist checkerboard cancellation polynomials).
const SHORT_LAG_MAX_TAP_GAIN: f64 = 2.5;
/// Maximum physically admissible per-channel $\ell_1$ gain sum across newly probed short `1..=6`
/// reflections.
const SHORT_LAG_MAX_L1_GAIN: f64 = 6.0;
/// Minimum dual-rate (`Live 2x` + `Master 4x`) `36`-ERB LTAS error (`0.10 dB` sparse, `0.15 dB`
/// crowded) above which a `>= 2x` LTAS reduction paired with a broadband complex-LS reduction
/// unlocks short `1..=6`-sample `1x` reflections even when finite-window spectral leakage floors
/// saturate broadband `complex_fit_err_db` (`REQ-5.5`, `ref[dsp.op-t.ring.declaration]`).
const SPARSE_SHORT_LAG_MIN_BASE_LTAS_DB: f64 = 0.10;
const CROWDED_SHORT_LAG_MIN_BASE_LTAS_DB: f64 = 0.15;
/// Maximum allowed post-injection LTAS fraction relative to `base_ltas` under the LTAS unlock
/// criterion (`<= 0.50` sparse = `>= 2x` reduction; `<= 0.45` crowded).
const SPARSE_SHORT_LAG_MAX_LTAS_RATIO: f64 = 0.50;
const CROWDED_SHORT_LAG_MAX_LTAS_RATIO: f64 = 0.45;
/// Minimum accompanying dual-rate broadband complex-LS reduction (`0.50 dB` sparse, `0.75 dB`
/// crowded) required alongside the `>= 2x` LTAS reduction.
const SPARSE_SHORT_LAG_LTAS_MIN_COMPLEX_GAIN_DB: f64 = 0.50;
const CROWDED_SHORT_LAG_LTAS_MIN_COMPLEX_GAIN_DB: f64 = 0.75;

const _: () = {
    assert!(
        CROWDED_SHORT_LAG_MIN_DUAL_GAIN_DB >= 3.0 && CROWDED_SHORT_LAG_MIN_DUAL_GAIN_DB <= 12.0
    );
    assert!(
        SPARSE_SHORT_LAG_MIN_DUAL_GAIN_DB >= 1.5
            && SPARSE_SHORT_LAG_MIN_DUAL_GAIN_DB <= CROWDED_SHORT_LAG_MIN_DUAL_GAIN_DB
    );
    assert!(SHORT_LAG_MAX_TAP_GAIN >= 1.5 && SHORT_LAG_MAX_TAP_GAIN < 4.0);
    assert!(SHORT_LAG_MAX_L1_GAIN >= SHORT_LAG_MAX_TAP_GAIN && SHORT_LAG_MAX_L1_GAIN <= 10.0);
    assert!(
        SPARSE_SHORT_LAG_MIN_BASE_LTAS_DB >= 0.05
            && SPARSE_SHORT_LAG_MIN_BASE_LTAS_DB <= CROWDED_SHORT_LAG_MIN_BASE_LTAS_DB
    );
    assert!(
        CROWDED_SHORT_LAG_MAX_LTAS_RATIO > 0.1
            && CROWDED_SHORT_LAG_MAX_LTAS_RATIO <= SPARSE_SHORT_LAG_MAX_LTAS_RATIO
            && SPARSE_SHORT_LAG_MAX_LTAS_RATIO <= 0.6
    );
    assert!(
        SPARSE_SHORT_LAG_LTAS_MIN_COMPLEX_GAIN_DB >= 0.25
            && SPARSE_SHORT_LAG_LTAS_MIN_COMPLEX_GAIN_DB
                <= CROWDED_SHORT_LAG_LTAS_MIN_COMPLEX_GAIN_DB
    );
};

/// Evaluates the worst-case `(complex_fit_err_db, ltas_max_err_db)` across `Live 2x` (`core_sr`)
/// and `Master 4x` (`2 * core_sr`) when `core_sr == 2 * sr` and `sr <= 100 kHz`.
#[allow(clippy::too_many_arguments)]
pub(in super::super) fn dual_rate_fit_metrics(
    cab: &PostModalFit,
    er_taps: &[SparseErTapF64],
    freqs_hz: &[f64],
    h_bla_l: &[[f64; 2]],
    h_bla_r: &[[f64; 2]],
    weights: &[f64],
    sr: f64,
    core_sr: f64,
) -> (f64, f64) {
    let (live_db, live_ltas, _) = complex_fit_metrics(
        cab.g0_lr,
        &cab.biquads,
        er_taps,
        freqs_hz,
        h_bla_l,
        h_bla_r,
        weights,
        sr,
        core_sr,
    );
    if sr <= 100_000.0 && (core_sr - 2.0 * sr).abs() < 1.0 {
        let (m4_db, m4_ltas, _) = complex_fit_metrics(
            cab.g0_lr,
            &cab.biquads,
            er_taps,
            freqs_hz,
            h_bla_l,
            h_bla_r,
            weights,
            sr,
            2.0 * core_sr,
        );
        (live_db.max(m4_db), live_ltas.max(m4_ltas))
    } else {
        (live_db, live_ltas)
    }
}

/// Probes short-lag (`1..=6` host samples) `1x` reflection candidates under the dual-rate
/// (`Live 2x` + `Master 4x`) ERB objective over 3 re-linearized bilinear Gauss–Newton updates.
///
/// When the short-lag taps deliver a genuine dual-rate residual reduction (either `>= 3.0 dB` /
/// `>= 6.0 dB` broadband complex-LS gain, or a `>= 2x` `36`-ERB LTAS reduction paired with
/// `>= 0.50 dB` / `>= 0.75 dB` complex-LS gain under finite-window leakage floors) with physically
/// well-conditioned gains (zero Nyquist checkerboard rail-to-rail blowup), hands the converged
/// `(cur_cab, cur_er)` state directly back to the caller and returns `true`.
#[allow(clippy::too_many_arguments)]
pub(in super::super) fn inject_short_lag_er_candidates(
    cur_cab: &mut PostModalFit,
    cur_er: &mut Vec<SparseErTapF64>,
    poles0: &[RelocatedModalPole],
    hc_0_l: &[[f64; 2]],
    hc_0_r: &[[f64; 2]],
    ctx: &SparseErErbCtx<'_>,
    core_sr: f64,
    max_er: usize,
) -> bool {
    if max_er == 0 {
        return false;
    }
    let sr = ctx.sample_rate_hz.max(8_000.0);
    let scale_48k = 48_000.0 / sr;
    let is_crowded = cur_er.len() >= max_er;
    let cand_short = if is_crowded {
        max_er.min(6)
    } else {
        max_er.saturating_sub(cur_er.len()).min(6)
    };
    if cand_short == 0 {
        return false;
    }
    let min_gain_db = if is_crowded {
        CROWDED_SHORT_LAG_MIN_DUAL_GAIN_DB
    } else {
        SPARSE_SHORT_LAG_MIN_DUAL_GAIN_DB
    };
    let min_base_ltas_db = if is_crowded {
        CROWDED_SHORT_LAG_MIN_BASE_LTAS_DB
    } else {
        SPARSE_SHORT_LAG_MIN_BASE_LTAS_DB
    };
    let max_ltas_ratio = if is_crowded {
        CROWDED_SHORT_LAG_MAX_LTAS_RATIO
    } else {
        SPARSE_SHORT_LAG_MAX_LTAS_RATIO
    };
    let ltas_min_complex_gain_db = if is_crowded {
        CROWDED_SHORT_LAG_LTAS_MIN_COMPLEX_GAIN_DB
    } else {
        SPARSE_SHORT_LAG_LTAS_MIN_COMPLEX_GAIN_DB
    };

    let base_len = cur_er.len();
    let mut base_er = cur_er.clone();
    let mut aug_er = cur_er.clone();
    for short_lag in 1..=cand_short {
        let lag_host = short_lag as f64;
        let collides = cur_er.iter().any(|t| {
            t.delay_samples_48k > 0.0 && ((t.delay_samples_48k / scale_48k) - lag_host).abs() < 0.5
        });
        if !collides {
            aug_er.push(SparseErTapF64 {
                delay_samples_48k: lag_host * scale_48k,
                gain_l: 0.0,
                gain_r: 0.0,
                damp_log2_fc_hz: 0.0,
            });
        }
    }
    if aug_er.len() == base_len {
        return false;
    }

    let Ok(bs) = solve_joint_modal_and_er_gains_dual_erb(
        poles0,
        cur_cab.g0_lr,
        &cur_cab.biquads,
        ctx.freqs_hz,
        hc_0_l,
        hc_0_r,
        ctx.h_bla_l,
        ctx.h_bla_r,
        &mut base_er,
        ctx.weights,
        sr,
        core_sr,
        ctx.ridge_rel,
    ) else {
        return false;
    };

    let mut aug_cab = cur_cab.clone();
    let mut aug_hc_l = hc_0_l.to_vec();
    let mut aug_hc_r = hc_0_r.to_vec();
    let mut best_aug_err = f64::INFINITY;
    let mut best_aug_ltas = f64::INFINITY;
    let mut best_aug_cab = cur_cab.clone();
    let mut best_aug_er = aug_er.clone();
    for _step in 0..3 {
        let Ok(sol) = solve_joint_modal_and_er_gains_dual_erb(
            poles0,
            aug_cab.g0_lr,
            &aug_cab.biquads,
            ctx.freqs_hz,
            &aug_hc_l,
            &aug_hc_r,
            ctx.h_bla_l,
            ctx.h_bla_r,
            &mut aug_er,
            ctx.weights,
            sr,
            core_sr,
            ctx.ridge_rel,
        ) else {
            return false;
        };
        aug_cab = PostModalFit {
            g0_lr: sol.g0_lr,
            biquads: sol.biquads,
        };
        let (step_err, step_ltas) = dual_rate_fit_metrics(
            &aug_cab,
            &aug_er,
            ctx.freqs_hz,
            ctx.h_bla_l,
            ctx.h_bla_r,
            ctx.weights,
            sr,
            core_sr,
        );
        if step_err < best_aug_err {
            best_aug_err = step_err;
            best_aug_ltas = step_ltas;
            best_aug_cab = aug_cab.clone();
            best_aug_er = aug_er.clone();
        }
        let (nl, nr) = eval_post_modal_only(aug_cab.g0_lr, &aug_cab.biquads, ctx.freqs_hz, core_sr);
        aug_hc_l = nl;
        aug_hc_r = nr;
    }

    let mut max_abs_g = 0.0_f64;
    let mut l1_l = 0.0_f64;
    let mut l1_r = 0.0_f64;
    for t in &best_aug_er[base_len..] {
        let gl = t.gain_l.abs();
        let gr = t.gain_r.abs();
        max_abs_g = max_abs_g.max(gl).max(gr);
        l1_l += gl;
        l1_r += gr;
    }
    if max_abs_g > SHORT_LAG_MAX_TAP_GAIN || l1_l.max(l1_r) > SHORT_LAG_MAX_L1_GAIN {
        return false;
    }
    let (err_base, ltas_base) = dual_rate_fit_metrics(
        &PostModalFit {
            g0_lr: bs.g0_lr,
            biquads: bs.biquads,
        },
        &base_er,
        ctx.freqs_hz,
        ctx.h_bla_l,
        ctx.h_bla_r,
        ctx.weights,
        sr,
        core_sr,
    );
    let broadband_ok = best_aug_err + min_gain_db <= err_base;
    let ltas_dual_ok = ltas_base >= min_base_ltas_db
        && best_aug_ltas <= max_ltas_ratio * ltas_base
        && best_aug_err + ltas_min_complex_gain_db <= err_base;
    if !broadband_ok && !ltas_dual_ok {
        return false;
    }

    *cur_cab = best_aug_cab;
    *cur_er = best_aug_er;
    true
}

#[cfg(test)]
mod tests {
    use core::f64::consts::TAU;

    use crate::solver::vector_fit::deconv::{
        eval_post_modal_and_refl_at_bins, fit_post_modal_and_g0,
    };
    use crate::solver::vector_fit::kautz_map::CoupledModalBiquadF64;
    use crate::solver::vector_fit::sk_solver::relocate_poles_vector_fitting_stereo;
    use crate::solver::vector_fit::{
        ErbSpectrum2048, ErbVectorFitConfig, NUM_ERB_VF_BINS, build_erb_frequency_grid,
        estimate_erb_bla_spectrum,
    };

    use super::*;

    #[test]
    fn test_short_lag_er_injection_unlocks_simo_itd_and_blocks_pure_modal_stopband() {
        let sr = 48_000.0;
        let core_sr = 2.0 * sr;
        let cfg = ErbVectorFitConfig {
            core_oversample_factor: 2,
            ..ErbVectorFitConfig::default()
        };

        // 1. Short-lag pure-ITD SIMO FIR (`y_l = 0.72 x[0] + 0.14 x[-2]`, `y_r = 0.68 x[-1] - 0.11 x[-3]`)
        //    under finite-window PDC-trimmed 33-tone burst (`4082` samples) unlocks short lags `1..=6`
        //    and hands back nonzero converged gains.
        let n = 4_082_usize;
        let centers: Vec<f64> = (0..33)
            .map(|k| 20.0 * 2.0_f64.powf((k as f64) / 3.0))
            .filter(|&fc| fc < 0.45 * sr)
            .collect();
        let mut dry = vec![0.0_f64; n];
        for (i, slot) in dry.iter_mut().enumerate() {
            let t = (i as f64) / sr;
            let amp = if i < 1_600 {
                0.35 * (0.25 + 0.75 * (-3.2 * (i as f64) / 1_600.0).exp())
            } else if i < 3_000 {
                0.45 * (0.25 + 0.75 * (-3.2 * ((i - 1_600) as f64) / 6_144.0).exp())
            } else {
                0.04
            };
            let mut sum = 0.0_f64;
            for (k, &fc) in centers.iter().enumerate() {
                sum += (TAU * fc * t + ((k + 1) as f64) * core::f64::consts::GOLDEN_RATIO).sin();
            }
            *slot = amp * sum / 18.0;
        }
        let mut y_l = vec![0.0_f64; n];
        let mut y_r = vec![0.0_f64; n];
        for i in 0..n {
            let x0 = dry[i];
            let x1 = if i >= 1 { dry[i - 1] } else { 0.0 };
            let x2 = if i >= 2 { dry[i - 2] } else { 0.0 };
            let x3 = if i >= 3 { dry[i - 3] } else { 0.0 };
            y_l[i] = 0.72 * x0 + 0.14 * x2;
            y_r[i] = 0.68 * x1 - 0.11 * x3;
        }
        let spec = estimate_erb_bla_spectrum(&dry, &dry, &y_l, &y_r, sr, NUM_ERB_VF_BINS).unwrap();
        let poles0 = relocate_poles_vector_fitting_stereo(
            &spec.freqs_hz,
            &spec.h_l,
            &spec.h_r,
            &spec.weights,
            &spec.weights,
            core_sr,
            cfg.num_modal_biquads,
            cfg.vf_iters,
        );
        let mut cab0 = fit_post_modal_and_g0(
            &poles0,
            &spec.freqs_hz,
            &spec.h_l,
            &spec.h_r,
            &spec.weights,
            core_sr,
            cfg.ridge_rel,
        )
        .unwrap();
        let (hc_l, hc_r) = eval_post_modal_only(cab0.g0_lr, &cab0.biquads, &spec.freqs_hz, core_sr);
        let ctx = SparseErErbCtx {
            freqs_hz: &spec.freqs_hz,
            h_cab_l: &hc_l,
            h_cab_r: &hc_r,
            h_bla_l: &spec.h_l,
            h_bla_r: &spec.h_r,
            weights: &spec.weights,
            sample_rate_hz: sr,
            ridge_rel: cfg.ridge_rel,
        };
        let mut cur_er = Vec::new();
        let unlocked = inject_short_lag_er_candidates(
            &mut cab0,
            &mut cur_er,
            &poles0,
            &hc_l,
            &hc_r,
            &ctx,
            core_sr,
            cfg.max_t_reflections,
        );
        assert!(
            unlocked
                && cur_er
                    .iter()
                    .any(|t| (t.delay_samples_48k - 2.0).abs() < 0.25 && t.gain_l.abs() > 0.05),
            "short-lag pure-ITD SIMO FIR must unlock converged short lags, got {cur_er:?}"
        );

        // 2. Pure-modal band-limited cabinet with an unexcited HF stopband (`> 8 kHz` zero weights)
        //    must NOT inject spurious short-lag taps.
        let freqs = build_erb_frequency_grid(sr, 512);
        let bq = vec![
            CoupledModalBiquadF64 {
                log2_fc_hz: 180.0_f64.log2(),
                k: 0.35,
                b_gamma: 1.0,
                w_lp_l: 0.45,
                w_lp_r: 0.45,
                w_bp_l: 0.20,
                w_bp_r: 0.20,
            },
            CoupledModalBiquadF64 {
                log2_fc_hz: 2_400.0_f64.log2(),
                k: 0.40,
                b_gamma: 1.0,
                w_lp_l: 0.35,
                w_lp_r: 0.35,
                w_bp_l: -0.15,
                w_bp_r: -0.15,
            },
        ];
        let (mh_l, mh_r) =
            eval_post_modal_and_refl_at_bins([0.0, 0.0], &bq, &[], &freqs, sr, core_sr);
        let m_weights: Vec<f64> = freqs
            .iter()
            .map(|&f| if f <= 8_000.0 { 1.0 } else { 0.0 })
            .collect();
        let m_spec = ErbSpectrum2048 {
            sample_rate_hz: sr,
            freqs_hz: freqs,
            h_l: mh_l,
            h_r: mh_r,
            weights: m_weights,
            ir_l: Vec::new(),
            ir_r: Vec::new(),
        };
        let m_poles = relocate_poles_vector_fitting_stereo(
            &m_spec.freqs_hz,
            &m_spec.h_l,
            &m_spec.h_r,
            &m_spec.weights,
            &m_spec.weights,
            core_sr,
            4,
            cfg.vf_iters,
        );
        let mut m_cab = fit_post_modal_and_g0(
            &m_poles,
            &m_spec.freqs_hz,
            &m_spec.h_l,
            &m_spec.h_r,
            &m_spec.weights,
            core_sr,
            cfg.ridge_rel,
        )
        .unwrap();
        let (mhc_l, mhc_r) =
            eval_post_modal_only(m_cab.g0_lr, &m_cab.biquads, &m_spec.freqs_hz, core_sr);
        let m_ctx = SparseErErbCtx {
            freqs_hz: &m_spec.freqs_hz,
            h_cab_l: &mhc_l,
            h_cab_r: &mhc_r,
            h_bla_l: &m_spec.h_l,
            h_bla_r: &m_spec.h_r,
            weights: &m_spec.weights,
            sample_rate_hz: sr,
            ridge_rel: cfg.ridge_rel,
        };
        let mut m_er = Vec::new();
        assert!(
            !inject_short_lag_er_candidates(
                &mut m_cab,
                &mut m_er,
                &m_poles,
                &mhc_l,
                &mhc_r,
                &m_ctx,
                core_sr,
                cfg.max_t_reflections,
            ) && m_er.is_empty(),
            "pure-modal stopband cabinet must not inject short-lag taps, got {m_er:?}"
        );
    }
}
