//! Linear residual Cholesky solvers for [`super::fit_incremental_acoustic_tier_delta`].

use core::f64::consts::TAU;

use dnam_vm::Tier;

use crate::error::TrainError;
use crate::linalg::cholesky::solve_uplo_u_cholesky;
use crate::solver::booster::wire_snap::{enforce_lower_tier_lock, tier_new_t_dense_range};
use crate::solver::model::{SonaV5ModelF64, SparseErTapF64};
use crate::solver::vector_fit::kautz_map::{
    T_DENSE_OOB_H1_WEIGHT_REL, oob_ultrasonic_toeplitz_lag,
};
use crate::solver::vector_fit::{
    ErbSpectrum2048, eval_l_modal_at_freqs, eval_sparse_er_at_freqs, eval_t_dense_at_freqs,
};
use crate::wide_gram::{uplo_u_index, uplo_u_packed_len};

#[inline]
pub(super) fn cmul(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]]
}

#[inline]
pub(super) fn cdiv(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    let d = (b[0] * b[0] + b[1] * b[1]).max(1.0e-18);
    [
        (a[0] * b[0] + a[1] * b[1]) / d,
        (a[1] * b[0] - a[0] * b[1]) / d,
    ]
}

/// Solves a single-channel linear WLS system for `[delta_L_modal, delta_T_dense]` with a Sobolev
/// `H^1` ultrasonic smoothness penalty on `delta_T_dense` columns (`modal_cols..dim`).
#[allow(clippy::too_many_arguments)]
pub(super) fn solve_residual_cholesky_1ch(
    basis_base: &[Vec<[f64; 2]>],
    modal_cols: usize,
    td_lag_start: usize,
    e_tot: &[[f64; 2]],
    h_cab_prev: &[[f64; 2]],
    h_target: &[[f64; 2]],
    weights: &[f64],
    sample_rate_hz: f64,
    ridge_rel: f64,
) -> Result<Vec<f64>, TrainError> {
    let dim = basis_base.len();
    let n_bins = weights.len();
    let mut cols: Vec<Vec<[f64; 2]>> = Vec::with_capacity(dim);
    for b in basis_base {
        let mut col = vec![[0.0_f64; 2]; n_bins];
        for i in 0..n_bins {
            col[i] = cmul(b[i], e_tot[i]);
        }
        cols.push(col);
    }
    let mut res = vec![[0.0_f64; 2]; n_bins];
    for i in 0..n_bins {
        let cur = cmul(h_cab_prev[i], e_tot[i]);
        res[i] = [h_target[i][0] - cur[0], h_target[i][1] - cur[1]];
    }

    let mut gram = vec![0.0_f64; uplo_u_packed_len(dim)];
    let mut rhs = vec![0.0_f64; dim];
    for c in 0..dim {
        let mut r_acc = 0.0_f64;
        for i in 0..n_bins {
            let w = weights[i];
            r_acc += w * (cols[c][i][0] * res[i][0] + cols[c][i][1] * res[i][1]);
        }
        rhs[c] = r_acc;
        let col_off = uplo_u_index(0, c);
        for r in 0..=c {
            let mut acc = 0.0_f64;
            for i in 0..n_bins {
                let w = weights[i];
                acc += w * (cols[r][i][0] * cols[c][i][0] + cols[r][i][1] * cols[c][i][1]);
            }
            gram[col_off + r] = acc;
        }
    }
    let mut dmax = 0.0_f64;
    for c in 0..dim {
        dmax = dmax.max(gram[uplo_u_index(c, c)]);
    }
    let ridge = (dmax * ridge_rel.max(1.0e-8)).max(1.0e-12);
    if modal_cols < dim {
        let td_diag = gram[uplo_u_index(modal_cols, modal_cols)];
        let oob_scale = td_diag * T_DENSE_OOB_H1_WEIGHT_REL;
        for c in modal_cols..dim {
            let lag_c = (td_lag_start + (c - modal_cols)) as f64;
            let col_off = uplo_u_index(0, c);
            for r in modal_cols..=c {
                let lag_r = (td_lag_start + (r - modal_cols)) as f64;
                gram[col_off + r] +=
                    oob_scale * lag_c * lag_r * oob_ultrasonic_toeplitz_lag(c - r, sample_rate_hz);
            }
        }
    }
    solve_uplo_u_cholesky(&gram, &rhs, ridge)
}

/// Solves stereo linear WLS gains for newly unlocked or additive-residual `T_sparse_ER` taps
/// against `H_BLA - H_cab * E_prev` (`ADR-0030`).
pub(super) fn solve_new_er_gains_wls(
    taps: &mut [SparseErTapF64],
    h_cab_l: &[[f64; 2]],
    h_cab_r: &[[f64; 2]],
    e_prev_l: &[[f64; 2]],
    e_prev_r: &[[f64; 2]],
    spec: &ErbSpectrum2048,
    ridge_rel: f64,
) -> Result<(), TrainError> {
    let m = taps.len();
    if m == 0 {
        return Ok(());
    }
    let sr = spec.sample_rate_hz;
    let freqs = &spec.freqs_hz;
    let n_bins = freqs.len();
    let mut unit_cols = Vec::with_capacity(m);
    for tap in taps.iter() {
        let mut unit = *tap;
        unit.gain_l = 1.0;
        unit.gain_r = 1.0;
        let (u_l, _) = eval_sparse_er_at_freqs(&[unit], freqs, sr);
        unit_cols.push(u_l);
    }

    let solve_1ch = |h_cab: &[[f64; 2]],
                     e_prev: &[[f64; 2]],
                     h_tgt: &[[f64; 2]]|
     -> Result<Vec<f64>, TrainError> {
        let mut gram = vec![0.0_f64; uplo_u_packed_len(m)];
        let mut rhs = vec![0.0_f64; m];
        let mut cols = vec![vec![[0.0_f64; 2]; n_bins]; m];
        for j in 0..m {
            for i in 0..n_bins {
                cols[j][i] = cmul(h_cab[i], unit_cols[j][i]);
            }
        }
        for c in 0..m {
            let mut r_acc = 0.0_f64;
            for i in 0..n_bins {
                let cur = cmul(h_cab[i], e_prev[i]);
                let res = [h_tgt[i][0] - cur[0], h_tgt[i][1] - cur[1]];
                r_acc += spec.weights[i] * (cols[c][i][0] * res[0] + cols[c][i][1] * res[1]);
            }
            rhs[c] = r_acc;
            let off = uplo_u_index(0, c);
            for r in 0..=c {
                let mut acc = 0.0_f64;
                for i in 0..n_bins {
                    acc += spec.weights[i]
                        * (cols[r][i][0] * cols[c][i][0] + cols[r][i][1] * cols[c][i][1]);
                }
                gram[off + r] = acc;
            }
        }
        let mut dmax = 0.0_f64;
        for c in 0..m {
            dmax = dmax.max(gram[uplo_u_index(c, c)]);
        }
        let ridge = (dmax * ridge_rel.max(1.0e-7)).max(1.0e-12);
        solve_uplo_u_cholesky(&gram, &rhs, ridge)
    };

    let gl = solve_1ch(h_cab_l, e_prev_l, &spec.h_l)?;
    let gr = solve_1ch(h_cab_r, e_prev_r, &spec.h_r)?;
    for (j, tap) in taps.iter_mut().enumerate() {
        tap.gain_l = gl[j].clamp(-4.0, 4.0);
        tap.gain_r = gr[j].clamp(-4.0, 4.0);
    }
    Ok(())
}

/// Fits ONLY the newly unlocked `T_dense` FIR tap slice (`32..48`, `48..96`, or `96..128`) on the
/// undeconvolved acoustic residual while leaving `L_modal` and `T_sparse_ER` zero-initialized.
///
/// Used as a zero-pole-ripple fallback candidate when all physical cabinet resonances were already
/// captured in lower tiers and relocating extra high-Q `L_modal` poles on quantization noise would
/// induce instantaneous-frequency (`FM_Vib`) phase ripple during frequency sweeps.
pub(in crate::solver::booster) fn fit_incremental_t_dense_only_delta(
    model: &mut SonaV5ModelF64,
    locked_base: &SonaV5ModelF64,
    tier: Tier,
    spec: &ErbSpectrum2048,
    g0_lr: [f64; 2],
    ridge_rel: f64,
) -> Result<(), TrainError> {
    if tier == Tier::Lite {
        return Ok(());
    }
    enforce_lower_tier_lock(model, locked_base, tier);
    let inv_g0_l = if g0_lr[0].is_finite() && g0_lr[0].abs() > 1.0e-9 {
        1.0 / g0_lr[0]
    } else {
        0.0
    };
    let inv_g0_r = if g0_lr[1].is_finite() && g0_lr[1].abs() > 1.0e-9 {
        1.0 / g0_lr[1]
    } else {
        0.0
    };
    let h_tgt_l: Vec<[f64; 2]> = spec
        .h_l
        .iter()
        .map(|&[r, im]| [r * inv_g0_l, im * inv_g0_l])
        .collect();
    let h_tgt_r: Vec<[f64; 2]> = spec
        .h_r
        .iter()
        .map(|&[r, im]| [r * inv_g0_r, im * inv_g0_r])
        .collect();

    let prev_tier = match tier {
        Tier::Lite => return Ok(()),
        Tier::Full => Tier::Lite,
        Tier::Pro => Tier::Full,
        Tier::Ultra => Tier::Pro,
    };
    let sr = spec.sample_rate_hz;
    let freqs = &spec.freqs_hz;
    let n_bins = freqs.len();
    let td_range = tier_new_t_dense_range(tier);
    if td_range.is_empty() {
        return Ok(());
    }
    let prev_td = SonaV5ModelF64::tier_t_dense_taps(prev_tier);
    let prev_lm = SonaV5ModelF64::tier_l_modal_count(prev_tier);
    let prev_er = SonaV5ModelF64::tier_t_sparse_er_count(prev_tier);

    let (td_prev_l, td_prev_r) = eval_t_dense_at_freqs(
        &locked_base.t_dense_l[..prev_td],
        &locked_base.t_dense_r[..prev_td],
        freqs,
        sr,
    );
    let (lm_prev_l, lm_prev_r) = eval_l_modal_at_freqs(&locked_base.l_modal[..prev_lm], freqs, sr);
    let (er_prev_l, er_prev_r) =
        eval_sparse_er_at_freqs(&locked_base.t_sparse_er[..prev_er], freqs, sr);

    let mut h_cab_prev_l = vec![[0.0_f64; 2]; n_bins];
    let mut h_cab_prev_r = vec![[0.0_f64; 2]; n_bins];
    let mut e_prev_l = vec![[0.0_f64; 2]; n_bins];
    let mut e_prev_r = vec![[0.0_f64; 2]; n_bins];
    for i in 0..n_bins {
        h_cab_prev_l[i] = [
            1.0 + td_prev_l[i][0] + lm_prev_l[i][0],
            td_prev_l[i][1] + lm_prev_l[i][1],
        ];
        h_cab_prev_r[i] = [
            1.0 + td_prev_r[i][0] + lm_prev_r[i][0],
            td_prev_r[i][1] + lm_prev_r[i][1],
        ];
        e_prev_l[i] = [1.0 + er_prev_l[i][0], er_prev_l[i][1]];
        e_prev_r[i] = [1.0 + er_prev_r[i][0], er_prev_r[i][1]];
    }

    let mut basis_td = vec![vec![[0.0_f64; 2]; n_bins]; td_range.len()];
    for (idx, tap_k) in td_range.clone().enumerate() {
        let lag = (tap_k + 1) as f64;
        for i in 0..n_bins {
            let ang = -TAU * freqs[i] * lag / sr;
            let (si, co) = ang.sin_cos();
            basis_td[idx][i] = [co, si];
        }
    }
    let td_lag_start = td_range.start + 1;
    let wl = solve_residual_cholesky_1ch(
        &basis_td,
        0,
        td_lag_start,
        &e_prev_l,
        &h_cab_prev_l,
        &h_tgt_l,
        &spec.weights,
        sr,
        ridge_rel,
    )?;
    let wr = solve_residual_cholesky_1ch(
        &basis_td,
        0,
        td_lag_start,
        &e_prev_r,
        &h_cab_prev_r,
        &h_tgt_r,
        &spec.weights,
        sr,
        ridge_rel,
    )?;
    for (idx, tap_k) in td_range.enumerate() {
        model.t_dense_l[tap_k] = wl[idx];
        model.t_dense_r[tap_k] = wr[idx];
    }
    enforce_lower_tier_lock(model, locked_base, tier);
    Ok(())
}
