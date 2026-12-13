//! Linear residual Cholesky solvers for [`super::fit_incremental_acoustic_tier_delta`].

use crate::error::TrainError;
use crate::linalg::cholesky::solve_uplo_u_cholesky;
use crate::solver::model::SparseErTapF64;
use crate::solver::vector_fit::kautz_map::{
    T_DENSE_OOB_H1_WEIGHT_REL, oob_ultrasonic_toeplitz_lag,
};
use crate::solver::vector_fit::{ErbSpectrum2048, eval_sparse_er_at_freqs};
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
