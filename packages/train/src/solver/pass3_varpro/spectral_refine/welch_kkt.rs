//! Full-capture `36-ERB` SQP-KKT spectral tilt refinement for Pass-3 `VarPro`
//! (`ref[train.pipeline.nested-varpro-schur]`).

use core::cell::RefCell;

use super::ridge_solve::{
    LinearFirCheck, MAX_CANDIDATE_ABS_BEFORE_SNAP, MAX_READOUT_L1_NORM, MIN_RIDGE_ABS_FLOOR,
    within_6db_and_bounds_with_fir,
};
use crate::linalg::spectral_kkt::{AffineBoxKktProblem, LtasKktConfig, solve_ltas_affine_box_kkt};
use crate::losses::fft::{PairedFftWorkspace, Radix2FftPlan, paired_real_forward_unwindowed};
use crate::perceptual::erblet::N_ERB_BANDS;
use crate::perceptual::is_phase_coherent;
use crate::perceptual::uatt::{UattCertTargetCache, UattFastCertMetrics};
use crate::wide_gram::{uplo_u_index, uplo_u_packed_len};

const MAX_SQP_ITERS: usize = 3;
const SQP_RHO_SCHEDULE: &[f64] = &[0.25, 1.0, 4.0, 16.0, 64.0, 256.0];
const TRACK_FRAC_OF_AIM: f64 = 0.65;
const DYN_ENV_GUARD_SLACK_DB: f64 = 0.02;
const PHASE_LOCK_GUARD_SLACK_DB: f64 = 0.50;
const PHASE_LOCK_LTAS_RELAX_BASE_MAX_DB: f64 = -40.0;
const PHASE_LOCK_LTAS_RELAX_CAND_MAX_DB: f64 = -38.0;
const PHASE_LOCK_LTAS_RELAX_SLACK_DB: f64 = 2.0;
const LTAS_RELAX_TRIGGER_DB: f64 = 0.09;
const LTAS_RELAX_AIM_CAP_DB: f64 = 0.08;
const _: () = assert!(
    MAX_SQP_ITERS >= 1
        && SQP_RHO_SCHEDULE.len() >= 2
        && TRACK_FRAC_OF_AIM > 0.0
        && TRACK_FRAC_OF_AIM < 1.0
        && DYN_ENV_GUARD_SLACK_DB > 0.0
        && PHASE_LOCK_GUARD_SLACK_DB > 0.0
        && PHASE_LOCK_LTAS_RELAX_BASE_MAX_DB < PHASE_LOCK_LTAS_RELAX_CAND_MAX_DB
        && PHASE_LOCK_LTAS_RELAX_CAND_MAX_DB <= -34.0
        && PHASE_LOCK_LTAS_RELAX_SLACK_DB > PHASE_LOCK_GUARD_SLACK_DB
        && LTAS_RELAX_AIM_CAP_DB > 0.0
        && LTAS_RELAX_AIM_CAP_DB < LTAS_RELAX_TRIGGER_DB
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
/// (`+0.50 dB` default when `phase_coherence > 0.15`, relaxing up to `+2.0 dB` capped at `-38.0 dB`
/// when `base.phase_lock_db <= -40.0 dB`, `base.tone_ltas_db > 0.09 dB`, and LTAS improves).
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
    if is_phase_coherent(phase_coherence) && reg_coherent.iter().any(|&r| r) {
        let allow_ltas_relax = base.phase_lock_db.is_finite()
            && base.phase_lock_db <= PHASE_LOCK_LTAS_RELAX_BASE_MAX_DB
            && base.tone_ltas_db.is_finite()
            && base.tone_ltas_db > LTAS_RELAX_TRIGGER_DB
            && cand.tone_ltas_db < base.tone_ltas_db;
        let max_phase_lock_db = if allow_ltas_relax {
            (base.phase_lock_db + PHASE_LOCK_LTAS_RELAX_SLACK_DB)
                .min(PHASE_LOCK_LTAS_RELAX_CAND_MAX_DB)
        } else {
            base.phase_lock_db + PHASE_LOCK_GUARD_SLACK_DB
        };
        if cand.phase_lock_db > max_phase_lock_db {
            return false;
        }
    }
    true
}

struct ColSpectra {
    n_fft: usize,
    half: usize,
    col_to_nz: Vec<usize>,
    re_flat: Vec<f64>,
    im_flat: Vec<f64>,
}

impl ColSpectra {
    fn build(plan: &Radix2FftPlan, feats_post: &[f32], m: usize, dim: usize) -> Self {
        let n_fft = plan.n_fft();
        let half = n_fft / 2 + 1;
        let mut nz_cols = Vec::with_capacity(dim);
        let mut col_to_nz = vec![usize::MAX; dim];
        for (c, slot) in col_to_nz.iter_mut().enumerate() {
            let col = &feats_post[c * m..(c + 1) * m];
            if col.iter().any(|&v| v != 0.0) {
                *slot = nz_cols.len();
                nz_cols.push(c);
            }
        }
        let n_nz = nz_cols.len();
        let mut re_flat = vec![0.0_f64; n_nz * half];
        let mut im_flat = vec![0.0_f64; n_nz * half];
        if n_nz == 0 {
            return Self {
                n_fft,
                half,
                col_to_nz,
                re_flat,
                im_flat,
            };
        }

        let fill_chunk =
            |nz_start: usize, pair_cols: &[usize], re_dst: &mut [f64], im_dst: &mut [f64]| {
                let mut ws = PairedFftWorkspace::new(n_fft);
                let mut s0 = vec![0.0_f64; m];
                let mut s1 = vec![0.0_f64; m];
                let mut k = 0_usize;
                while k < pair_cols.len() {
                    let c0 = pair_cols[k];
                    for (dst, &v) in s0.iter_mut().zip(&feats_post[c0 * m..(c0 + 1) * m]) {
                        *dst = f64::from(v);
                    }
                    let off0 = k * half;
                    let _ = nz_start;
                    if k + 1 < pair_cols.len() {
                        let c1 = pair_cols[k + 1];
                        for (dst, &v) in s1.iter_mut().zip(&feats_post[c1 * m..(c1 + 1) * m]) {
                            *dst = f64::from(v);
                        }
                        let (r0, r1) = re_dst[off0..off0 + 2 * half].split_at_mut(half);
                        let (i0, i1) = im_dst[off0..off0 + 2 * half].split_at_mut(half);
                        paired_real_forward_unwindowed(
                            plan,
                            &s0,
                            Some(&s1),
                            &mut ws,
                            (r0, i0),
                            Some((r1, i1)),
                        );
                        k += 2;
                    } else {
                        paired_real_forward_unwindowed(
                            plan,
                            &s0,
                            None,
                            &mut ws,
                            (
                                &mut re_dst[off0..off0 + half],
                                &mut im_dst[off0..off0 + half],
                            ),
                            None,
                        );
                        k += 1;
                    }
                }
            };

        let n_pairs = n_nz / 2;
        #[cfg(not(target_arch = "wasm32"))]
        if n_pairs >= 4 && n_fft >= 4_096 {
            let workers = std::thread::available_parallelism()
                .map_or(4, |n| n.get())
                .clamp(2, 8)
                .min(n_pairs);
            let cols_per_worker = (n_pairs.div_ceil(workers)) * 2;
            let flat_stride = cols_per_worker * half;
            std::thread::scope(|s| {
                let mut offset_nz = 0_usize;
                for ((col_chk, re_chk), im_chk) in nz_cols
                    .chunks(cols_per_worker)
                    .zip(re_flat.chunks_mut(flat_stride))
                    .zip(im_flat.chunks_mut(flat_stride))
                {
                    let start_here = offset_nz;
                    offset_nz += col_chk.len();
                    s.spawn(move || fill_chunk(start_here, col_chk, re_chk, im_chk));
                }
            });
        } else {
            fill_chunk(0, &nz_cols, &mut re_flat, &mut im_flat);
        }
        #[cfg(target_arch = "wasm32")]
        {
            let _ = n_pairs;
            fill_chunk(0, &nz_cols, &mut re_flat, &mut im_flat);
        }

        Self {
            n_fft,
            half,
            col_to_nz,
            re_flat,
            im_flat,
        }
    }

    #[inline]
    fn dot_band_window(&self, col: usize, k_start: usize, u_re: &[f64], u_im: &[f64]) -> f64 {
        let nz = self.col_to_nz[col];
        if nz == usize::MAX {
            return 0.0;
        }
        let base = nz * self.half;
        let cre = &self.re_flat[base..base + self.half];
        let cim = &self.im_flat[base..base + self.half];
        let n_half = self.n_fft / 2;
        let max_len = u_re
            .len()
            .min(u_im.len())
            .min(self.half.saturating_sub(k_start));
        let mut acc = 0.0_f64;
        for i in 0..max_len {
            let k = k_start + i;
            acc += cre[k] * u_re[i];
            if k != 0 && k != n_half {
                acc += cim[k] * u_im[i];
            }
        }
        acc
    }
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
    col_specs: &ColSpectra,
    u_re: &mut [f64],
    u_im: &mut [f64],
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
        let Ok((k_start, k_len)) = erb.erb36_band_rms_adjoint_spec_window(b, pm[b], u_re, u_im)
        else {
            continue;
        };
        let mut dot_cur = 0.0_f64;
        for (c, &w_cur) in cur_w.iter().enumerate().take(dim) {
            let g = col_specs.dot_band_window(c, k_start, &u_re[..k_len], &u_im[..k_len]);
            let g_rel = g * inv_tgt_r;
            band_rows.push(g_rel);
            dot_cur += g_rel * w_cur;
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
    let mut aim_db = if init_tilt > 0.80 * p.budget_db {
        box_db
    } else {
        p.polish_target_db
    };
    if base_metrics.phase_lock_db.is_finite()
        && base_metrics.phase_lock_db <= PHASE_LOCK_LTAS_RELAX_BASE_MAX_DB
        && init_tilt > LTAS_RELAX_TRIGGER_DB
    {
        aim_db = aim_db.min(LTAS_RELAX_AIM_CAP_DB);
    }
    let base_l1: f64 = p.base_w.iter().map(|v| v.abs()).sum();
    let l1_cap = (base_l1 * 1.5 + 1.5).min(MAX_READOUT_L1_NORM);

    let mut cur_w = p.base_w.to_vec();
    let mut best_sol: Option<(Vec<f64>, f64)> = None;
    let mut best_tilt = init_tilt;
    let mut tracked_erb = [false; N_ERB_BANDS];
    let (plan_global, max_k_len) = {
        let erb = p.erb_cache.borrow();
        let bank = erb.bank();
        let mk = bank.bands.iter().map(|b| b.k_len).max().unwrap_or(0);
        (bank.plan_global.clone(), mk)
    };
    let col_specs = ColSpectra::build(&plan_global, p.feats_post, m, dim);
    let mut u_re = vec![0.0_f64; max_k_len];
    let mut u_im = vec![0.0_f64; max_k_len];

    for _sqp_iter in 0..MAX_SQP_ITERS {
        let Some(lin) = build_erb_sqp_box_system(
            p,
            &cur_w,
            aim_db,
            &mut tracked_erb,
            &col_specs,
            &mut u_re,
            &mut u_im,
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

        // Check Euler identity and exact Parseval spec-window parity on 36-ERB band RMS adjoint.
        let (tilt0, band_p, _) = {
            let mut erb_ref = erb.borrow_mut();
            eval_total_pred_erb36_tilt_db(&mut erb_ref, &raw, &raw_biased_tgts, &feats, &biased_w)
        };
        assert!(tilt0 > 2.0, "expected tilted 5kHz band > 2 dB, got {tilt0}");
        let pred = reconstruct_total_pred(&raw, &raw_biased_tgts, &feats, &biased_w, m);
        let (mut gl, mut gr) = (vec![0.0_f64; m], vec![0.0_f64; m]);
        let (plan_g, max_k) = {
            let e = erb.borrow();
            (
                e.bank().plan_global.clone(),
                e.bank().bands.iter().map(|b| b.k_len).max().unwrap_or(0),
            )
        };
        let specs = ColSpectra::build(&plan_g, &feats, m, 2);
        let mut ure = vec![0.0_f64; max_k];
        let mut uim = vec![0.0_f64; max_k];
        for (b, &bp) in band_p.iter().enumerate() {
            if erb.borrow().band_excited(b) && bp > 1.0e-12 {
                erb.borrow_mut()
                    .accum_erb36_band_rms_adjoint(b, bp, &mut gl, &mut gr)
                    .unwrap();
                let (ks, kl) = erb
                    .borrow_mut()
                    .erb36_band_rms_adjoint_spec_window(b, bp, &mut ure, &mut uim)
                    .unwrap();
                for c in 0..2 {
                    let td: f64 = feats[c * m..(c + 1) * m]
                        .iter()
                        .zip(gl.iter().zip(&gr))
                        .map(|(&fv, (&a, &d))| f64::from(fv) * (a + d))
                        .sum();
                    let ps = specs.dot_band_window(c, ks, &ure[..kl], &uim[..kl]);
                    assert!(
                        (td - ps).abs() <= 1.0e-10 * td.abs().max(1.0),
                        "b={b} c={c} td={td} ps={ps}"
                    );
                }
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

        // PhaseLock <= -40 dB with LTAS > 0.09 dB relaxes PhaseLock guard up to +2.0 dB (clamped <= -38.0 dB)
        // when candidate LTAS strictly improves.
        let lti_base = UattFastCertMetrics {
            tone_ltas_db: 0.118,
            dyn_env_db: 0.05,
            phase_lock_db: -41.61,
            macro_phase_lock_db: [-41.61; 3],
            model_erb_power: [0.0; 36],
            target_erb_power: [0.0; 36],
        };
        let lti_ok = UattFastCertMetrics {
            tone_ltas_db: 0.075,
            phase_lock_db: -39.80,
            ..lti_base
        };
        assert!(preserves_dyn_and_coherent_phase_lock(
            &lti_ok, &lti_base, 1.0, [true; 3]
        ));
        let lti_over_cap = UattFastCertMetrics {
            phase_lock_db: -37.90,
            ..lti_ok
        };
        assert!(!preserves_dyn_and_coherent_phase_lock(
            &lti_over_cap,
            &lti_base,
            1.0,
            [true; 3]
        ));
        let lti_no_ltas_impr = UattFastCertMetrics {
            tone_ltas_db: 0.120,
            ..lti_ok
        };
        assert!(!preserves_dyn_and_coherent_phase_lock(
            &lti_no_ltas_impr,
            &lti_base,
            1.0,
            [true; 3]
        ));
        let narrow_headroom_base = UattFastCertMetrics {
            phase_lock_db: -39.50,
            ..lti_base
        };
        let narrow_cand = UattFastCertMetrics {
            tone_ltas_db: 0.075,
            phase_lock_db: -38.50,
            ..lti_base
        };
        assert!(!preserves_dyn_and_coherent_phase_lock(
            &narrow_cand,
            &narrow_headroom_base,
            1.0,
            [true; 3]
        ));
    }
}
