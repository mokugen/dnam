//! Fast block Householder QR solver for Gustavsen (2006) Relaxed Vector Fitting (`R-VF`)
//! (`ADR-0030`, `ref[train.pipeline.physics-probe]`, `ref[dsp.op-m.kautz.pole-extraction]`).
//!
//! Eliminates per-channel numerator columns `(c, d_0)` directly in `f64` QR arithmetic without
//! squaring the condition number (`kappa(A)` instead of `kappa(A)^2`), producing compact
//! `(2m + 1) x (2m + 1)` upper-triangular `R_22` denominator factors for both mono and SIMO stereo
//! spectra, plus exact algebraic monic fallback (`d_tilde_0 = 1.0`) whenever
//! `|d_tilde_0| < RVF_MIN_D_TILDE_ABS`.

use crate::linalg::cholesky::solve_uplo_u_cholesky;
use crate::wide_gram::{uplo_u_index, uplo_u_packed_len};

use super::{POST_MODAL_MAX_K, POST_MODAL_MIN_K, RVF_MIN_D_TILDE_ABS, RelocatedModalPole};

/// Maximum damping ratio `k = 1 / Q` below which a spurious zero-cancelled Froissart pole-zero
/// doublet is eligible for post-relocation non-resonant damping (`Q > 4.0`).
const FROISSART_HIGH_Q_K_THRESH: f64 = 0.25;

/// Minimum relative weighted modal energy `E_j / E_tot` required to retain a sharp high-`Q` pole
/// (`k < 0.25`); poles below this threshold are zero-cancelled Froissart doublets damped to `k = 1.0`.
const FROISSART_MIN_ENERGY_RATIO: f64 = 2.5e-3;

const _: () = {
    assert!(FROISSART_HIGH_Q_K_THRESH > 0.10 && FROISSART_HIGH_Q_K_THRESH < 0.50);
    assert!(FROISSART_MIN_ENERGY_RATIO > 0.0 && FROISSART_MIN_ENERGY_RATIO < 1.0e-2);
};

/// Reduces one channel's real-valued VF matrix `[A_num | A_sigma]` (`rows x (num_cols + sig_cols)`,
/// stored column-major) via in-place Householder QR and returns `(r22, sig_col_norm_sq)`:
/// - `r22`: compact `sig_cols x sig_cols` upper-triangular bottom-right factor (row-major),
/// - `sig_col_norm_sq`: pre-projection column energies `||A_sigma[:, q]||_2^2` (`len = sig_cols`)
///   so downstream Tikhonov equilibration scales by pre-projection column norms (never post-projection
///   residual norms, preventing converged/redundant poles from being amplified into comb ripples).
pub(super) fn reduce_channel_to_r22(
    cols: &mut [Vec<f64>],
    num_cols: usize,
    sig_cols: usize,
) -> (Vec<f64>, Vec<f64>) {
    let total_cols = num_cols + sig_cols;
    debug_assert_eq!(cols.len(), total_cols);
    let rows = cols.first().map_or(0, Vec::len);

    // Pre-scale numerator columns to unit 2-norm for optimal Householder stability (invariant span).
    for col in cols.iter_mut().take(num_cols) {
        let e: f64 = col.iter().map(|&x| x * x).sum();
        if e.is_finite() && e > 1.0e-60 {
            let inv = 1.0 / e.sqrt();
            for v in col.iter_mut() {
                *v *= inv;
            }
        }
    }
    let mut sig_col_norm_sq = vec![0.0_f64; sig_cols];
    for q in 0..sig_cols {
        let e: f64 = cols[num_cols + q].iter().map(|&x| x * x).sum();
        if e.is_finite() && e > 0.0 {
            sig_col_norm_sq[q] = e;
        }
    }

    let mut v = vec![0.0_f64; rows];
    let steps = total_cols.min(rows);

    for k in 0..steps {
        let mut norm_sq = 0.0_f64;
        for &x in &cols[k][k..rows] {
            norm_sq += x * x;
        }
        if !norm_sq.is_finite() || norm_sq <= 1.0e-60 {
            continue;
        }
        let norm_x = norm_sq.sqrt();
        let x0 = cols[k][k];
        let sign = if x0 >= 0.0 { 1.0 } else { -1.0 };
        let u0 = x0 + sign * norm_x;
        if u0.abs() <= 1.0e-30 {
            continue;
        }
        let inv_u0 = 1.0 / u0;
        let v_len = rows - k;
        v[0] = 1.0;
        let mut v_sq = 1.0_f64;
        for i in 1..v_len {
            let vi = cols[k][k + i] * inv_u0;
            v[i] = vi;
            v_sq += vi * vi;
        }
        let beta = 2.0 / v_sq;

        cols[k][k] = -sign * norm_x;
        for dst in &mut cols[k][(k + 1)..rows] {
            *dst = 0.0;
        }

        let v_slice = &v[..v_len];
        for col in cols[(k + 1)..total_cols].iter_mut() {
            let slice = &mut col[k..rows];
            let mut dot = 0.0_f64;
            for (&vi, &xi) in v_slice.iter().zip(slice.iter()) {
                dot += vi * xi;
            }
            let s = beta * dot;
            for (&vi, xi) in v_slice.iter().zip(slice.iter_mut()) {
                *xi -= s * vi;
            }
        }
    }

    let mut r22 = vec![0.0_f64; sig_cols * sig_cols];
    for c in 0..sig_cols {
        let col = &cols[num_cols + c];
        let r_max = (c + 1).min(rows.saturating_sub(num_cols));
        for r in 0..r_max {
            r22[r * sig_cols + c] = col[num_cols + r];
        }
    }
    (r22, sig_col_norm_sq)
}

/// Solves Gustavsen Relaxed-VF (`+1` free `\tilde{d}_0` column + real-sum nontriviality row scaled
/// by `||y_W||_2 / sqrt(N_sub)`) from one or more channel `R_22` blocks (`sig_cols x sig_cols`,
/// `sig_cols = n_poles + 1`), using **pre-projection** column norms `sig_col_norm_sq` for Tikhonov
/// equilibration and falling back algebraically to monic VF (`\tilde{d}_0 = 1.0`) whenever
/// `|\tilde{d}_0| < RVF_MIN_D_TILDE_ABS`.
pub(super) fn solve_r22_rvf_with_monic_fallback(
    r22_blocks: &[Vec<f64>],
    sig_col_norm_sq: &[f64],
    mean_phi_re: &[f64],
    y_w_norm_sq: f64,
    n_sub: usize,
    use_relaxed: bool,
) -> Option<Vec<f64>> {
    let n_poles = mean_phi_re.len();
    let sig_cols = n_poles + 1;
    if r22_blocks.is_empty()
        || sig_col_norm_sq.len() != sig_cols
        || !y_w_norm_sq.is_finite()
        || y_w_norm_sq <= 1.0e-30
    {
        return None;
    }

    if use_relaxed {
        let nt_scale = (y_w_norm_sq / (n_sub.max(1) as f64)).sqrt();
        let data_rows = r22_blocks.len() * sig_cols + 1;
        let mut cols = vec![vec![0.0_f64; data_rows]; sig_cols];
        let mut rhs = vec![0.0_f64; data_rows];

        for (b_idx, r22) in r22_blocks.iter().enumerate() {
            let row_off = b_idx * sig_cols;
            for r in 0..sig_cols {
                for c in r..sig_cols {
                    cols[c][row_off + r] = r22[r * sig_cols + c];
                }
            }
        }
        let nt_row = data_rows - 1;
        for q in 0..n_poles {
            cols[q][nt_row] = nt_scale * mean_phi_re[q];
        }
        cols[n_poles][nt_row] = nt_scale;
        rhs[nt_row] = nt_scale;

        let inv_sig: Vec<f64> = sig_col_norm_sq
            .iter()
            .enumerate()
            .map(|(q, &e)| {
                let nt_e = cols[q][nt_row] * cols[q][nt_row];
                let tot = e + nt_e;
                if tot.is_finite() && tot > 1.0e-60 {
                    1.0 / tot.sqrt()
                } else {
                    1.0
                }
            })
            .collect();

        // Regularize `(c_tilde -> 0, d_tilde_0 -> 1)` at `rel_damp = 1e-4` (`1e-8` Gram ridge)
        // so the exact nullspace fixed point on flat or overparameterized spectra is `(0, 1)`
        // without pulling `d_tilde_0 -> 0` or introducing overparameterized pole-zero spikes.
        if let Some(sol) =
            solve_prescaled_damped_qr(&mut cols, &mut rhs, &inv_sig, 1.0e-4, Some(1.0))
        {
            let d_tilde = sol[n_poles];
            if d_tilde.is_finite() && d_tilde.abs() >= RVF_MIN_D_TILDE_ABS {
                let inv_d = 1.0 / d_tilde;
                let c_eff: Vec<f64> = sol[..n_poles].iter().map(|&v| v * inv_d).collect();
                if c_eff.iter().all(|v| v.is_finite()) {
                    return Some(c_eff);
                }
            }
        }
    }

    // Algebraic monic fallback (`d_tilde_0 = 1.0`): solve `R_22[:, :n_poles] c = -R_22[:, n_poles]`
    // using the exact same pre-projection column norms (`rel_damp = 1e-5` -> `1e-10` Gram ridge).
    let mon_rows = r22_blocks.len() * sig_cols;
    let mut mon_cols = vec![vec![0.0_f64; mon_rows]; n_poles];
    let mut mon_rhs = vec![0.0_f64; mon_rows];
    for (b_idx, r22) in r22_blocks.iter().enumerate() {
        let row_off = b_idx * sig_cols;
        for r in 0..sig_cols {
            mon_rhs[row_off + r] = -r22[r * sig_cols + n_poles];
            for c in r..n_poles {
                mon_cols[c][row_off + r] = r22[r * sig_cols + c];
            }
        }
    }
    let inv_mon: Vec<f64> = sig_col_norm_sq[..n_poles]
        .iter()
        .map(|&e| {
            if e.is_finite() && e > 1.0e-60 {
                1.0 / e.sqrt()
            } else {
                1.0
            }
        })
        .collect();
    solve_prescaled_damped_qr(&mut mon_cols, &mut mon_rhs, &inv_mon, 1.0e-5, None)
}

fn solve_prescaled_damped_qr(
    cols: &mut [Vec<f64>],
    rhs: &mut Vec<f64>,
    inv_norm: &[f64],
    rel_damp: f64,
    last_col_prior: Option<f64>,
) -> Option<Vec<f64>> {
    let n = cols.len();
    let m0 = rhs.len();
    if n == 0 || m0 < n || inv_norm.len() != n {
        return None;
    }

    for (c, col) in cols.iter_mut().enumerate() {
        let s = inv_norm[c];
        for v in col.iter_mut() {
            *v *= s;
        }
        col.resize(m0 + n, 0.0);
        col[m0 + c] = rel_damp;
    }
    rhs.resize(m0 + n, 0.0);
    if let Some(target_last) = last_col_prior
        && inv_norm[n - 1] > 1.0e-30
    {
        rhs[m0 + n - 1] = rel_damp * (target_last / inv_norm[n - 1]);
    }
    let m = m0 + n;

    let mut v = vec![0.0_f64; m];
    for k in 0..n {
        let mut norm_sq = 0.0_f64;
        for &x in &cols[k][k..m] {
            norm_sq += x * x;
        }
        if !norm_sq.is_finite() || norm_sq <= 1.0e-60 {
            continue;
        }
        let norm_x = norm_sq.sqrt();
        let x0 = cols[k][k];
        let sign = if x0 >= 0.0 { 1.0 } else { -1.0 };
        let u0 = x0 + sign * norm_x;
        if u0.abs() <= 1.0e-30 {
            continue;
        }
        let inv_u0 = 1.0 / u0;
        let v_len = m - k;
        v[0] = 1.0;
        let mut v_sq = 1.0_f64;
        for i in 1..v_len {
            let vi = cols[k][k + i] * inv_u0;
            v[i] = vi;
            v_sq += vi * vi;
        }
        let beta = 2.0 / v_sq;
        cols[k][k] = -sign * norm_x;
        for dst in &mut cols[k][(k + 1)..m] {
            *dst = 0.0;
        }

        let v_slice = &v[..v_len];
        for col in cols[(k + 1)..n].iter_mut() {
            let slice = &mut col[k..m];
            let mut dot = 0.0_f64;
            for (&vi, &xi) in v_slice.iter().zip(slice.iter()) {
                dot += vi * xi;
            }
            let s = beta * dot;
            for (&vi, xi) in v_slice.iter().zip(slice.iter_mut()) {
                *xi -= s * vi;
            }
        }
        let rhs_slice = &mut rhs[k..m];
        let mut dot_y = 0.0_f64;
        for (&vi, &yi) in v_slice.iter().zip(rhs_slice.iter()) {
            dot_y += vi * yi;
        }
        let sy = beta * dot_y;
        for (&vi, yi) in v_slice.iter().zip(rhs_slice.iter_mut()) {
            *yi -= sy * vi;
        }
    }

    let mut x = vec![0.0_f64; n];
    for i in (0..n).rev() {
        let mut s = rhs[i];
        for j in (i + 1)..n {
            s -= cols[j][i] * x[j];
        }
        let d = cols[i][i];
        x[i] = if d.abs() > 1.0e-30 { s / d } else { 0.0 };
    }
    for (xi, &s) in x.iter_mut().zip(inv_norm) {
        *xi *= s;
    }
    x.iter().all(|v| v.is_finite()).then_some(x)
}

/// Evaluates the exact weighted complex least-squares relative residual
/// `sum ||H_hat(poles) - H||_W^2 / sum ||H||_W^2` over the `[LP_j, BP_j, 1]` TPT-SVF modal basis
/// via compact `(2m + 1) x (2m + 1)` `uplo='U'` Cholesky (`< 0.05 ms` for `m <= 8`), guaranteeing
/// monotone pole selection across SK / Relaxed-VF iterations (`ADR-0030`).
pub(super) fn eval_modal_poles_ls_err_ratio(
    poles: &[RelocatedModalPole],
    omegas: &[f64],
    channels: &[(&[[f64; 2]], &[f64])],
) -> f64 {
    let m = poles.len();
    let n_sub = omegas.len();
    if m == 0 || n_sub < 2 || channels.is_empty() {
        return f64::INFINITY;
    }

    let dim = 2 * m + 1;
    let mut lp_re = vec![0.0_f64; m * n_sub];
    let mut lp_im = vec![0.0_f64; m * n_sub];
    let mut bp_re = vec![0.0_f64; m * n_sub];
    let mut bp_im = vec![0.0_f64; m * n_sub];
    for (j, p) in poles.iter().enumerate() {
        let g = p.g.clamp(1.0e-4, 48.0);
        let k =
            p.k.clamp(f64::from(POST_MODAL_MIN_K), f64::from(POST_MODAL_MAX_K));
        let g2 = g * g;
        let off = j * n_sub;
        for (i, &om) in omegas.iter().enumerate() {
            let dr = g2 - om * om;
            let di = k * g * om;
            let inv_d = 1.0 / (dr * dr + di * di).max(1.0e-30);
            lp_re[off + i] = g2 * dr * inv_d;
            lp_im[off + i] = -g2 * di * inv_d;
            let gom = g * om;
            bp_re[off + i] = gom * di * inv_d;
            bp_im[off + i] = gom * dr * inv_d;
        }
    }

    let mut gram = vec![0.0_f64; uplo_u_packed_len(dim)];
    let mut rhs = vec![0.0_f64; dim];
    let mut row_re = vec![0.0_f64; dim];
    let mut row_im = vec![0.0_f64; dim];
    let mut sse_tot = 0.0_f64;
    let mut e_tot = 0.0_f64;

    for &(h_ch, w_ch) in channels {
        if h_ch.len() < n_sub || w_ch.len() < n_sub {
            continue;
        }
        gram.fill(0.0);
        rhs.fill(0.0);
        let mut ch_e = 0.0_f64;
        for i in 0..n_sub {
            let wk = w_ch[i];
            if wk <= 1.0e-12 {
                continue;
            }
            let yr = h_ch[i][0] * wk;
            let yi = h_ch[i][1] * wk;
            ch_e += yr * yr + yi * yi;
            for j in 0..m {
                let off = j * n_sub + i;
                row_re[2 * j] = lp_re[off] * wk;
                row_im[2 * j] = lp_im[off] * wk;
                row_re[2 * j + 1] = bp_re[off] * wk;
                row_im[2 * j + 1] = bp_im[off] * wk;
            }
            row_re[2 * m] = wk;
            row_im[2 * m] = 0.0;

            for col in 0..dim {
                let rr = row_re[col];
                let ri = row_im[col];
                rhs[col] += rr * yr + ri * yi;
                let col_off = uplo_u_index(0, col);
                let g_col = &mut gram[col_off..col_off + col + 1];
                for ((dst, &ar), &ai) in g_col.iter_mut().zip(&row_re[..=col]).zip(&row_im[..=col])
                {
                    *dst += ar * rr + ai * ri;
                }
            }
        }
        if ch_e <= 1.0e-24 {
            continue;
        }
        e_tot += ch_e;
        let mut diag_max = 0.0_f64;
        for c in 0..dim {
            diag_max = diag_max.max(gram[uplo_u_index(c, c)]);
        }
        let ridge = (diag_max * 1.0e-10).max(1.0e-14);
        let Ok(sol) = solve_uplo_u_cholesky(&gram, &rhs, ridge) else {
            return f64::INFINITY;
        };
        let g0 = sol[2 * m];
        for i in 0..n_sub {
            let wk = w_ch[i];
            if wk <= 1.0e-12 {
                continue;
            }
            let mut hr = g0;
            let mut hi = 0.0_f64;
            for j in 0..m {
                let off = j * n_sub + i;
                let w_lp = sol[2 * j];
                let w_bp = sol[2 * j + 1];
                hr += w_lp * lp_re[off] + w_bp * bp_re[off];
                hi += w_lp * lp_im[off] + w_bp * bp_im[off];
            }
            let dr = (hr - h_ch[i][0]) * wk;
            let di = (hi - h_ch[i][1]) * wk;
            sse_tot += dr * dr + di * di;
        }
    }

    if e_tot.is_finite() && e_tot > 1.0e-24 && sse_tot.is_finite() {
        sse_tot / e_tot
    } else {
        f64::INFINITY
    }
}

/// Nakatsukasa–Sète–Trefethen Froissart-doublet cleanup for overparameterized `R-VF` sweeps:
/// solves final uncoupled `[LP_j, BP_j, 1]` linear residues against the weighted spectrum and
/// damps any narrow high-`Q` pole (`k_j < 0.25`) whose weighted modal contribution energy is
/// negligible (`E_j < 2.5e-3 * E_tot`) to non-resonant `k_j = 1.0` (`Q = 0.5`), preserving exact
/// `poles.len()` and leaving genuine resonant peaks (`E_j >> 1e-2 * E_tot`) `0-ULP` untouched.
pub(super) fn damp_froissart_doublet_poles(
    poles: &mut [RelocatedModalPole],
    omegas: &[f64],
    channels: &[(&[[f64; 2]], &[f64])],
) {
    let m = poles.len();
    let n_sub = omegas.len();
    if m == 0 || n_sub < 4 || channels.is_empty() {
        return;
    }
    if !poles.iter().any(|p| p.k < FROISSART_HIGH_Q_K_THRESH) {
        return;
    }

    let dim = 2 * m + 1;
    let rows = (2 * n_sub).max(dim);
    let mut lp_re = vec![0.0_f64; m * n_sub];
    let mut lp_im = vec![0.0_f64; m * n_sub];
    let mut bp_re = vec![0.0_f64; m * n_sub];
    let mut bp_im = vec![0.0_f64; m * n_sub];
    for (j, p) in poles.iter().enumerate() {
        let g = p.g.clamp(1.0e-4, 48.0);
        let k =
            p.k.clamp(f64::from(POST_MODAL_MIN_K), f64::from(POST_MODAL_MAX_K));
        let g2 = g * g;
        let off = j * n_sub;
        for (i, &om) in omegas.iter().enumerate() {
            let dr = g2 - om * om;
            let di = k * g * om;
            let inv_d = 1.0 / (dr * dr + di * di).max(1.0e-30);
            lp_re[off + i] = g2 * dr * inv_d;
            lp_im[off + i] = -g2 * di * inv_d;
            let gom = g * om;
            bp_re[off + i] = gom * di * inv_d;
            bp_im[off + i] = gom * dr * inv_d;
        }
    }

    let mut e_modal = vec![0.0_f64; m];
    let mut e_tot = 0.0_f64;
    let mut cols = vec![vec![0.0_f64; rows]; dim];
    let mut rhs = vec![0.0_f64; rows];
    let mut inv_norm = vec![1.0_f64; dim];

    for &(h_ch, w_ch) in channels {
        if h_ch.len() < n_sub || w_ch.len() < n_sub {
            continue;
        }
        for col in &mut cols {
            col.resize(rows, 0.0);
            col.fill(0.0);
        }
        rhs.resize(rows, 0.0);
        rhs.fill(0.0);

        let mut ch_energy = 0.0_f64;
        for i in 0..n_sub {
            let wk = w_ch[i];
            if wk <= 1.0e-12 {
                continue;
            }
            let r_re = 2 * i;
            let r_im = r_re + 1;
            let yr = h_ch[i][0] * wk;
            let yi = h_ch[i][1] * wk;
            rhs[r_re] = yr;
            rhs[r_im] = yi;
            ch_energy += yr * yr + yi * yi;
            for j in 0..m {
                let off = j * n_sub + i;
                cols[2 * j][r_re] = lp_re[off] * wk;
                cols[2 * j][r_im] = lp_im[off] * wk;
                cols[2 * j + 1][r_re] = bp_re[off] * wk;
                cols[2 * j + 1][r_im] = bp_im[off] * wk;
            }
            cols[2 * m][r_re] = wk;
        }
        if ch_energy <= 1.0e-24 {
            continue;
        }
        e_tot += ch_energy;

        for (c, col) in cols.iter().enumerate() {
            let nsq: f64 = col.iter().map(|&v| v * v).sum();
            inv_norm[c] = if nsq.is_finite() && nsq > 1.0e-60 {
                1.0 / nsq.sqrt()
            } else {
                1.0
            };
        }
        let Some(sol) = solve_prescaled_damped_qr(&mut cols, &mut rhs, &inv_norm, 1.0e-4, None)
        else {
            continue;
        };
        for j in 0..m {
            let w_lp = sol[2 * j];
            let w_bp = sol[2 * j + 1];
            let off = j * n_sub;
            let mut ej = 0.0_f64;
            for (i, &wk) in w_ch.iter().enumerate().take(n_sub) {
                if wk <= 1.0e-12 {
                    continue;
                }
                let mr = (w_lp * lp_re[off + i] + w_bp * bp_re[off + i]) * wk;
                let mi = (w_lp * lp_im[off + i] + w_bp * bp_im[off + i]) * wk;
                ej += mr * mr + mi * mi;
            }
            e_modal[j] += ej;
        }
    }

    if !e_tot.is_finite() || e_tot <= 1.0e-24 {
        return;
    }
    let min_e = FROISSART_MIN_ENERGY_RATIO * e_tot;
    for (j, p) in poles.iter_mut().enumerate() {
        if p.k < FROISSART_HIGH_Q_K_THRESH && e_modal[j] < min_e {
            p.k = 1.0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_block_qr_rvf_solves_full_rank_and_triggers_monic_fallback_on_singular_d0() {
        // 1) Full-rank system where true `c_eff = [0.25, -0.5]`, `d_tilde_0 = 1.0`.
        // Build `A_num` (1 col) and `A_sigma` (3 cols) with exact nullspace `[c_0=0.25, c_1=-0.5, d0=1]`.
        let rows = 8_usize;
        let num_cols = 1_usize;
        let sig_cols = 3_usize;
        let mut cols = vec![vec![0.0_f64; rows]; num_cols + sig_cols];
        for i in 0..rows {
            let t = (i as f64 + 1.0) * 0.35;
            cols[0][i] = t; // A_num
            cols[1][i] = t.sin(); // sigma_0
            cols[2][i] = t.cos(); // sigma_1
            // Enforce exact homogeneous relation `0.7*A_num + 0.25*s0 - 0.5*s1 + 1.0*d0 = 0`.
            cols[3][i] = -(0.7 * cols[0][i] + 0.25 * cols[1][i] - 0.5 * cols[2][i]);
        }
        let (r22, sig_nsq) = reduce_channel_to_r22(&mut cols, num_cols, sig_cols);
        let c_eff = solve_r22_rvf_with_monic_fallback(&[r22], &sig_nsq, &[0.1, -0.2], 4.0, 4, true)
            .unwrap();
        assert!((c_eff[0] - 0.25).abs() < 1.0e-6, "got {c_eff:?}");
        assert!((c_eff[1] + 0.5).abs() < 1.0e-6, "got {c_eff:?}");

        // 2) Rank-deficient overparameterized `R_22` forcing `d_tilde_0 = 0` -> monic fallback.
        let r22_sing = vec![1.0, 0.0, -0.4, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let c_mon = solve_r22_rvf_with_monic_fallback(
            &[r22_sing],
            &[1.0, 1.0, 1.0],
            &[0.0, 1.0],
            2.0,
            4,
            true,
        )
        .unwrap();
        assert!((c_mon[0] - 0.4).abs() < 1.0e-5, "got {c_mon:?}");

        // 3) Guard against empty blocks or zero signal energy.
        assert!(
            solve_r22_rvf_with_monic_fallback(&[], &[1.0, 1.0], &[0.0], 1.0, 4, true).is_none()
        );
        assert!(
            solve_r22_rvf_with_monic_fallback(&[vec![1.0; 4]], &[1.0, 1.0], &[0.0], 0.0, 4, true)
                .is_none()
        );
        // 4) Edge guards on `eval_modal_poles_ls_err_ratio` and `damp_froissart_doublet_poles`.
        let p0 = RelocatedModalPole {
            g: 0.1,
            log2_fc_hz: 10.0,
            k: 0.05,
        };
        assert!(!eval_modal_poles_ls_err_ratio(&[], &[0.1, 0.2], &[]).is_finite());
        let h_zero = [[0.0_f64, 0.0]; 4];
        let w_zero = [0.0_f64; 4];
        assert!(
            !eval_modal_poles_ls_err_ratio(&[p0], &[0.05, 0.1, 0.2, 0.3], &[(&h_zero, &w_zero)])
                .is_finite()
        );
        let mut poles_edge = vec![p0];
        damp_froissart_doublet_poles(&mut poles_edge, &[0.1], &[(&h_zero, &w_zero)]);
        damp_froissart_doublet_poles(
            &mut poles_edge,
            &[0.05, 0.1, 0.2, 0.3],
            &[(&h_zero, &w_zero)],
        );
        assert_eq!(poles_edge[0].k, 0.05);
        assert!(solve_prescaled_damped_qr(&mut [], &mut vec![], &[], 1e-4, None).is_none());
    }
}
