//! Full-capture `36-ERB` SQP-KKT spectral tilt refinement for Pass-3 `VarPro`
//! (`ref[train.pipeline.nested-varpro-schur]`).

use core::cell::RefCell;

use super::ridge_solve::{
    LinearFirCheck, MAX_CANDIDATE_ABS_BEFORE_SNAP, MAX_READOUT_L1_NORM, MIN_RIDGE_ABS_FLOOR,
    within_6db_and_bounds_with_fir,
};
use crate::linalg::spectral_kkt::{AffineBoxKktProblem, LtasKktConfig, solve_ltas_affine_box_kkt};
use crate::perceptual::erblet::N_ERB_BANDS;
use crate::perceptual::is_phase_coherent;
use crate::perceptual::uatt::{UattCertTargetCache, UattFastCertMetrics};
use crate::wide_gram::{uplo_u_index, uplo_u_packed_len};

const MAX_SQP_ITERS: usize = 3;
const SQP_RHO_SCHEDULE: &[f64] = &[0.25, 1.0, 4.0, 16.0, 64.0, 256.0];
const TRACK_FRAC_OF_AIM: f64 = 0.65;
const DYN_ENV_GUARD_SLACK_DB: f64 = 0.02;
const PHASE_LOCK_GUARD_SLACK_DB: f64 = 0.50;
const _: () = assert!(
    MAX_SQP_ITERS >= 1
        && SQP_RHO_SCHEDULE.len() >= 2
        && TRACK_FRAC_OF_AIM > 0.0
        && TRACK_FRAC_OF_AIM < 1.0
        && DYN_ENV_GUARD_SLACK_DB > 0.0
        && PHASE_LOCK_GUARD_SLACK_DB > 0.0
);

/// Inputs for full-capture `36-ERB` SQP-KKT polishing of one channel/tier linear readout.
pub(super) struct ErbSqpParams<'a> {
    pub base_w: &'a [f64],
    pub gram_sub: &'a [f64],
    pub rhs_sub: &'a [f64],
    pub lambda_diag: &'a [f64],
    pub feats_post: &'a [f32],
    pub tgts_post: &'a [f32],
    pub raw_target_post: &'a [f32],
    pub erb_cache: &'a RefCell<UattCertTargetCache>,
    pub phase_coherence: f64,
    pub reg_coherent: [bool; 3],
    pub sr_hz: f64,
    pub ro_pole_48k: f64,
    pub fir_check: Option<LinearFirCheck>,
    pub budget_db: f64,
    pub polish_target_db: f64,
}

/// Reconstructs the post-warmup model total prediction `raw_target_post - tgts_post + F * w`.
pub(in crate::solver::pass3_varpro) fn reconstruct_total_pred(
    raw_target_post: &[f32],
    tgts_post: &[f32],
    feats_post: &[f32],
    weights: &[f64],
    m: usize,
) -> Vec<f64> {
    let mut pred: Vec<f64> = raw_target_post[..m]
        .iter()
        .zip(&tgts_post[..m])
        .map(|(&raw, &tgt)| f64::from(raw) - f64::from(tgt))
        .collect();
    for (c, &wc) in weights.iter().enumerate() {
        if wc == 0.0 {
            continue;
        }
        let col = &feats_post[c * m..(c + 1) * m];
        for (dst, &fv) in pred.iter_mut().zip(col) {
            *dst += wc * f64::from(fv);
        }
    }
    pred
}

/// Evaluates canonical `36-ERB` LTAS tone tilt (in dB) for
/// `total_pred = (raw_target_post - tgts_post) + F * weights`.
pub(in crate::solver::pass3_varpro) fn eval_total_pred_erb36_tilt_db(
    erb: &mut UattCertTargetCache,
    raw_target_post: &[f32],
    tgts_post: &[f32],
    feats_post: &[f32],
    weights: &[f64],
) -> (f64, [f64; N_ERB_BANDS], [f64; N_ERB_BANDS]) {
    let dim = weights.len();
    let m = tgts_post.len().min(raw_target_post.len());
    if m == 0 || dim == 0 || erb.sig_len() != m || feats_post.len() < dim.saturating_mul(m) {
        return (0.0, [0.0; N_ERB_BANDS], [0.0; N_ERB_BANDS]);
    }
    let pred = reconstruct_total_pred(raw_target_post, tgts_post, feats_post, weights, m);
    erb.eval_erb36_tone_ltas_and_powers(&pred, &pred)
        .unwrap_or((0.0, [0.0; N_ERB_BANDS], [0.0; N_ERB_BANDS]))
}

/// Evaluates coherence-masked [`UattFastCertMetrics`] for
/// `total_pred = (raw_target_post - tgts_post) + F * weights`.
pub(super) fn eval_total_pred_uatt_metrics(
    erb: &mut UattCertTargetCache,
    raw_target_post: &[f32],
    tgts_post: &[f32],
    feats_post: &[f32],
    weights: &[f64],
    phase_coherence: f64,
    reg_coherent: [bool; 3],
) -> Option<UattFastCertMetrics> {
    let dim = weights.len();
    let m = tgts_post.len().min(raw_target_post.len());
    if m == 0 || dim == 0 || erb.sig_len() != m || feats_post.len() < dim.saturating_mul(m) {
        return None;
    }
    let pred = reconstruct_total_pred(raw_target_post, tgts_post, feats_post, weights, m);
    erb.eval_fast_cert_with_coherence(&pred, &pred, phase_coherence, reg_coherent)
        .ok()
}

/// Checks whether candidate UATT metrics preserve dynamics (`+0.02 dB`) and coherent phase lock
/// (`+0.50 dB` when `phase_coherence > 0.15`).
#[inline]
pub(super) fn preserves_dyn_and_coherent_phase_lock(
    cand: &UattFastCertMetrics,
    base: &UattFastCertMetrics,
    phase_coherence: f64,
    reg_coherent: [bool; 3],
) -> bool {
    if !cand.tone_ltas_db.is_finite() || !cand.dyn_env_db.is_finite() {
        return false;
    }
    if cand.dyn_env_db > base.dyn_env_db + DYN_ENV_GUARD_SLACK_DB {
        return false;
    }
    if is_phase_coherent(phase_coherence)
        && reg_coherent.iter().any(|&r| r)
        && cand.phase_lock_db > base.phase_lock_db + PHASE_LOCK_GUARD_SLACK_DB
    {
        return false;
    }
    true
}

struct ErbSqpLinearBox {
    band_rows: Vec<f64>,
    band_const: Vec<f64>,
    band_lo: Vec<f64>,
    band_hi: Vec<f64>,
}

fn build_erb_sqp_box_system(
    p: &ErbSqpParams<'_>,
    cur_w: &[f64],
    aim_db: f64,
    tracked_erb: &mut [bool; N_ERB_BANDS],
    grad_y: &mut [f64],
    grad_y_r: &mut [f64],
) -> Option<ErbSqpLinearBox> {
    let dim = cur_w.len();
    let m = p.tgts_post.len();
    let (pm, erb_idx) = {
        let mut erb = p.erb_cache.borrow_mut();
        if erb.sig_len() != m {
            return None;
        }
        let (_, pm, tone_b) = eval_total_pred_erb36_tilt_db(
            &mut erb,
            p.raw_target_post,
            p.tgts_post,
            p.feats_post,
            cur_w,
        );
        let mut idx = Vec::new();
        for (b, &tb) in tone_b.iter().enumerate() {
            if erb.band_excited(b) && (tracked_erb[b] || tb > TRACK_FRAC_OF_AIM * aim_db) {
                tracked_erb[b] = true;
                idx.push(b);
            }
        }
        if idx.is_empty() {
            return None;
        }
        (pm, idx)
    };

    let n_bands = erb_idx.len();
    let mut band_rows = Vec::with_capacity(n_bands * dim);
    let mut band_const = Vec::with_capacity(n_bands);
    let mut band_lo = Vec::with_capacity(n_bands);
    let mut band_hi = Vec::with_capacity(n_bands);
    let mut erb = p.erb_cache.borrow_mut();
    for b in erb_idx {
        let tgt_r = erb.band_target_rms(b).max(1.0e-18);
        let inv_tgt_r = 1.0 / tgt_r;
        if erb
            .accum_erb36_band_rms_adjoint(b, pm[b], grad_y, grad_y_r)
            .is_err()
        {
            continue;
        }
        let mut dot_cur = 0.0_f64;
        for c in 0..dim {
            let col = &p.feats_post[c * m..(c + 1) * m];
            let g: f64 = col
                .iter()
                .zip(grad_y.iter().zip(grad_y_r.iter()))
                .map(|(&fv, (&gl, &gr))| f64::from(fv) * (gl + gr))
                .sum();
            let g_rel = g * inv_tgt_r;
            band_rows.push(g_rel);
            dot_cur += g_rel * cur_w[c];
        }
        let r_cur_rel = erb.band_model_rms(b, pm[b]) * inv_tgt_r;
        band_const.push(r_cur_rel - dot_cur);
        let eff_db = (aim_db + erb.band_rep_allowance_db(b)).max(1.0e-4);
        band_lo.push(10.0_f64.powf(-eff_db / 20.0));
        band_hi.push(10.0_f64.powf(eff_db / 20.0));
    }
    if band_const.is_empty() {
        return None;
    }
    Some(ErbSqpLinearBox {
        band_rows,
        band_const,
        band_lo,
        band_hi,
    })
}

struct ErbSqpSearchState<'a> {
    aim_db: f64,
    l1_cap: f64,
    base_metrics: &'a UattFastCertMetrics,
    best_tilt: &'a mut f64,
    best_sol: &'a mut Option<(Vec<f64>, f64)>,
}

fn search_erb_sqp_step(
    p: &ErbSqpParams<'_>,
    gram_reg: &[f64],
    lin: &ErbSqpLinearBox,
    cur_w: &[f64],
    st: &mut ErbSqpSearchState<'_>,
) -> Option<(Vec<f64>, f64)> {
    let dim = cur_w.len();
    let n_bands = lin.band_const.len();
    let prob = AffineBoxKktProblem {
        num_bands: n_bands,
        feature_dim: dim,
        gram_uplo: gram_reg,
        rhs: &p.rhs_sub[..dim],
        band_rows: &lin.band_rows,
        band_const: &lin.band_const,
        band_lo: &lin.band_lo,
        band_hi: &lin.band_hi,
    };
    let mut step_best: Option<(Vec<f64>, f64)> = None;
    for &rho in SQP_RHO_SCHEDULE {
        let Ok(kkt) = solve_ltas_affine_box_kkt(
            &prob,
            LtasKktConfig {
                ridge: MIN_RIDGE_ABS_FLOOR,
                max_outer_iters: 4,
                max_tilt_db: st.aim_db,
                penalty_rho: rho,
            },
        ) else {
            continue;
        };
        let mut hit_aim = false;
        for &alpha in &[1.0_f64, 0.5, 0.25] {
            let cand_w: Vec<f64> = if (alpha - 1.0).abs() <= f64::EPSILON {
                kkt.weights.clone()
            } else {
                cur_w
                    .iter()
                    .zip(&kkt.weights)
                    .map(|(&cw, &kw)| (1.0 - alpha) * cw + alpha * kw)
                    .collect()
            };
            if !within_6db_and_bounds_with_fir(
                &cand_w,
                p.ro_pole_48k,
                p.sr_hz,
                MAX_CANDIDATE_ABS_BEFORE_SNAP,
                p.fir_check,
            ) || cand_w.iter().map(|v| v.abs()).sum::<f64>() > st.l1_cap
            {
                continue;
            }
            let Some(cand_m) = eval_total_pred_uatt_metrics(
                &mut p.erb_cache.borrow_mut(),
                p.raw_target_post,
                p.tgts_post,
                p.feats_post,
                &cand_w,
                p.phase_coherence,
                p.reg_coherent,
            ) else {
                continue;
            };
            if !preserves_dyn_and_coherent_phase_lock(
                &cand_m,
                st.base_metrics,
                p.phase_coherence,
                p.reg_coherent,
            ) {
                continue;
            }
            let cand_tilt = cand_m.tone_ltas_db;
            if step_best.as_ref().is_none_or(|(_, t)| cand_tilt < *t) {
                step_best = Some((cand_w.clone(), cand_tilt));
            }
            if cand_tilt < *st.best_tilt {
                *st.best_tilt = cand_tilt;
                *st.best_sol = Some((cand_w, cand_tilt));
                hit_aim = cand_tilt <= st.aim_db;
                break;
            }
        }
        if hit_aim {
            break;
        }
    }
    step_best
}

/// Runs sequential quadratic programming over linearized `36-ERB` band RMS bounds using exact
/// ERBlet subband adjoints (`band_rows[b] = F^T d(sqrt(P_b))/dy`).
///
/// Returns `Some((weights, tone_ltas_db))` when a feasible `within_6db_and_bounds` candidate reduces
/// `tone_ltas_db` without regressing `dyn_env_db` or coherent `phase_lock_db`.
pub(super) fn polish_weights_erb36_sqp_kkt(p: &ErbSqpParams<'_>) -> Option<(Vec<f64>, f64)> {
    let dim = p.base_w.len();
    let m = p.tgts_post.len();
    let packed = uplo_u_packed_len(dim);
    if dim == 0
        || m == 0
        || p.raw_target_post.len() != m
        || p.feats_post.len() < dim.saturating_mul(m)
        || p.gram_sub.len() < packed
        || p.rhs_sub.len() < dim
        || p.lambda_diag.len() < dim
    {
        return None;
    }

    let base_metrics = eval_total_pred_uatt_metrics(
        &mut p.erb_cache.borrow_mut(),
        p.raw_target_post,
        p.tgts_post,
        p.feats_post,
        p.base_w,
        p.phase_coherence,
        p.reg_coherent,
    )?;
    let init_tilt = base_metrics.tone_ltas_db;
    if !init_tilt.is_finite() || init_tilt <= p.polish_target_db {
        return None;
    }

    let mut gram_reg = p.gram_sub[..packed].to_vec();
    for (j, &lam) in p.lambda_diag.iter().enumerate().take(dim) {
        gram_reg[uplo_u_index(j, j)] += lam.max(0.0);
    }

    let box_db = (0.55 * p.budget_db)
        .max(p.polish_target_db)
        .min(0.85 * p.budget_db);
    let aim_db = if init_tilt > 0.80 * p.budget_db {
        box_db
    } else {
        p.polish_target_db
    };
    let base_l1: f64 = p.base_w.iter().map(|v| v.abs()).sum();
    let l1_cap = (base_l1 * 1.5 + 1.5).min(MAX_READOUT_L1_NORM);

    let mut cur_w = p.base_w.to_vec();
    let mut best_sol: Option<(Vec<f64>, f64)> = None;
    let mut best_tilt = init_tilt;
    let mut tracked_erb = [false; N_ERB_BANDS];
    let mut grad_y = vec![0.0_f64; m];
    let mut grad_y_r = vec![0.0_f64; m];

    for _sqp_iter in 0..MAX_SQP_ITERS {
        let Some(lin) = build_erb_sqp_box_system(
            p,
            &cur_w,
            aim_db,
            &mut tracked_erb,
            &mut grad_y,
            &mut grad_y_r,
        ) else {
            break;
        };
        let mut search_st = ErbSqpSearchState {
            aim_db,
            l1_cap,
            base_metrics: &base_metrics,
            best_tilt: &mut best_tilt,
            best_sol: &mut best_sol,
        };
        let Some((w, t)) = search_erb_sqp_step(p, &gram_reg, &lin, &cur_w, &mut search_st) else {
            break;
        };
        cur_w = w;
        if t <= aim_db {
            break;
        }
    }

    best_sol
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::solver::pass3_varpro::spectral_refine::ridge_solve::build_scale_invariant_diag_ridge;

    #[test]
    fn test_erb36_rms_adjoint_satisfies_euler_identity_and_fixes_tilt() {
        let sr = 48_000.0_f64;
        let m = 4_096_usize;
        let mut dry = vec![0.0_f64; m];
        let mut x0 = vec![0.0_f32; m];
        let mut x1 = vec![0.0_f32; m];
        let mut offset = vec![0.0_f64; m];
        let mut raw = vec![0.0_f32; m];
        for t in 0..m {
            let tf = (t as f64) / sr;
            let low = 0.25 * (core::f64::consts::TAU * 250.0 * tf).sin();
            let high = 0.25 * (core::f64::consts::TAU * 5_000.0 * tf).sin();
            let off = 0.10 * (core::f64::consts::TAU * 1_000.0 * tf).sin();
            dry[t] = low + high + off;
            x0[t] = low as f32;
            x1[t] = high as f32;
            offset[t] = off;
            raw[t] = (off + 0.6 * low + 0.6 * high) as f32;
        }
        let raw_f64: Vec<f64> = raw.iter().map(|&v| f64::from(v)).collect();
        let erb =
            RefCell::new(UattCertTargetCache::new(&dry, &raw_f64, &raw_f64, sr, 0.0).unwrap());

        let mut feats = Vec::with_capacity(2 * m);
        feats.extend_from_slice(&x0);
        feats.extend_from_slice(&x1);

        let tgt_biased: Vec<f32> = (0..m)
            .map(|t| (0.6 * f64::from(x0[t]) + 0.42 * f64::from(x1[t])) as f32)
            .collect();
        let mut gram = vec![0.0_f64; uplo_u_packed_len(2)];
        let mut rhs_biased = vec![0.0_f64; 2];
        for j in 0..2 {
            let fj = &feats[j * m..(j + 1) * m];
            rhs_biased[j] = fj
                .iter()
                .zip(&tgt_biased)
                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                .sum();
            for i in 0..=j {
                let fi = &feats[i * m..(i + 1) * m];
                gram[uplo_u_index(i, j)] = fi
                    .iter()
                    .zip(fj)
                    .map(|(&a, &b)| f64::from(a) * f64::from(b))
                    .sum();
            }
        }
        let biased_w = [0.6_f64, 0.42_f64];
        let (lambda_diag, _) = build_scale_invariant_diag_ridge(&gram, 2, 1.0e-5);
        let raw_biased_tgts: Vec<f32> = (0..m)
            .map(|t| (f64::from(raw[t]) - offset[t]) as f32)
            .collect();

        // Check Euler identity on 36-ERB band RMS adjoint.
        let (tilt0, band_p, _) = {
            let mut erb_ref = erb.borrow_mut();
            eval_total_pred_erb36_tilt_db(&mut erb_ref, &raw, &raw_biased_tgts, &feats, &biased_w)
        };
        assert!(tilt0 > 2.0, "expected tilted 5kHz band > 2 dB, got {tilt0}");
        let pred = reconstruct_total_pred(&raw, &raw_biased_tgts, &feats, &biased_w, m);
        let (mut gl, mut gr) = (vec![0.0_f64; m], vec![0.0_f64; m]);
        for (b, &bp) in band_p.iter().enumerate() {
            if erb.borrow().band_excited(b) && bp > 1.0e-12 {
                erb.borrow_mut()
                    .accum_erb36_band_rms_adjoint(b, bp, &mut gl, &mut gr)
                    .unwrap();
                let dot: f64 = gl
                    .iter()
                    .zip(&gr)
                    .zip(&pred)
                    .map(|((&a, &b), &y)| (a + b) * y)
                    .sum();
                let rms = erb.borrow().band_model_rms(b, bp);
                assert!(dot.is_finite() && (dot - rms).abs() <= 1.0e-4 * rms.max(1.0));
            }
        }

        let (polished, p_tilt) = polish_weights_erb36_sqp_kkt(&ErbSqpParams {
            base_w: &biased_w,
            gram_sub: &gram,
            rhs_sub: &rhs_biased,
            lambda_diag: &lambda_diag,
            feats_post: &feats,
            tgts_post: &raw_biased_tgts,
            raw_target_post: &raw,
            erb_cache: &erb,
            phase_coherence: 1.0,
            reg_coherent: [true; 3],
            sr_hz: sr,
            ro_pole_48k: 0.0,
            fir_check: None,
            budget_db: 0.15,
            polish_target_db: 0.03,
        })
        .expect("SQP-KKT should polish biased objective via 36-ERB bounds");
        assert!(p_tilt <= 0.10, "expected p_tilt <= 0.10 dB, got {p_tilt}");
        assert!(
            (polished[0] - 0.6).abs() < 0.02 && (polished[1] - 0.6).abs() < 0.02,
            "polished={polished:?}"
        );

        // NaN phase_coherence fails closed (incoherent): preserves dyn_env while ignoring phase_lock regression.
        let mut bad_phase = UattFastCertMetrics {
            tone_ltas_db: 0.05,
            dyn_env_db: 0.05,
            phase_lock_db: -5.0,
            macro_phase_lock_db: [-5.0; 3],
            model_erb_power: [0.0; 36],
            target_erb_power: [0.0; 36],
        };
        let base_m = UattFastCertMetrics {
            phase_lock_db: -60.0,
            ..bad_phase
        };
        assert!(!preserves_dyn_and_coherent_phase_lock(
            &bad_phase, &base_m, 1.0, [true; 3]
        ));
        assert!(preserves_dyn_and_coherent_phase_lock(
            &bad_phase,
            &base_m,
            f64::NAN,
            [true; 3]
        ));
        bad_phase.dyn_env_db = 0.2;
        assert!(!preserves_dyn_and_coherent_phase_lock(
            &bad_phase,
            &base_m,
            f64::NAN,
            [true; 3]
        ));
    }
}
