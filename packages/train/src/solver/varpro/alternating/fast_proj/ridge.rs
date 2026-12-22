//! Basis column Zone+ERB weighting, exact `uplo='U'` diagonal-ridge Cholesky solver, and
//! macro-block-frozen scale-equivariant column-energy ridge construction (`ADR-0030`,
//! `ref[train.pipeline.nested-varpro-schur]`).

use crate::error::TrainError;
use crate::linalg::cholesky::{
    factorize_uplo_u_cholesky_exact_no_ridge, solve_factorized_uplo_u, solve_uplo_u_cholesky,
};
use crate::wide_gram::{uplo_u_index, uplo_u_packed_len};

use super::super::super::basis::SonaV5BasisMatrix;
use super::super::super::weights::Erb36WhiteningFilter;

/// Computes macro-block-frozen scale-equivariant per-column ridge weights
/// `s_c = ridge_rel * (||psi_{W,c}(theta_block)||_2^2 + eps_0)` for unlocked columns
/// `unlock_from_col..dim`.
#[must_use]
pub(super) fn compute_equivariant_col_ridges(
    psi_w: &SonaV5BasisMatrix,
    num_frames: usize,
    warmup_frames: usize,
    unlock_from_col: usize,
    fixed_ridge: f64,
    ridge_rel: f64,
) -> Option<(Vec<f64>, Vec<f64>)> {
    let n = num_frames.min(psi_w.num_frames);
    let dim = psi_w.dim;
    let start_col = unlock_from_col.min(dim);
    let free_dim = dim - start_col;
    if free_dim == 0 {
        return None;
    }
    let w_start = warmup_frames.min(n);
    let mut el = vec![0.0_f64; free_dim];
    let mut er = vec![0.0_f64; free_dim];
    let mut sum_e = 0.0_f64;
    for c in 0..free_dim {
        let cl = &psi_w.col_l(start_col + c)[w_start..n];
        let cr = &psi_w.col_r(start_col + c)[w_start..n];
        let e_l: f64 = cl.iter().map(|&v| v * v).sum();
        let e_r: f64 = cr.iter().map(|&v| v * v).sum();
        el[c] = e_l;
        er[c] = e_r;
        sum_e += 0.5 * (e_l + e_r);
    }
    let mean_e = sum_e / (free_dim as f64);
    let _ = fixed_ridge;
    let eps_0 = (mean_e * 1.0e-4).max(1.0e-10);
    let mut sl = Vec::with_capacity(free_dim);
    let mut sr = Vec::with_capacity(free_dim);
    for c in 0..free_dim {
        sl.push((ridge_rel * (el[c] + eps_0)).max(1.0e-12));
        sr.push((ridge_rel * (er[c] + eps_0)).max(1.0e-12));
    }
    Some((sl, sr))
}

/// Applies cached `DryGuide` `sqrt_zone` weights and zero-phase `36`-ERB whitening to every
/// column of `psi`, zeroing the `0..warmup` prefix.
#[cfg_attr(not(test), allow(dead_code))]
pub(in crate::solver::varpro::alternating) fn weight_basis_columns(
    psi: &SonaV5BasisMatrix,
    sqrt_zone: &[f64],
    erb_filter: &Erb36WhiteningFilter,
    warmup: usize,
) -> SonaV5BasisMatrix {
    weight_basis_columns_from_col(psi, 0, sqrt_zone, erb_filter, warmup)
}

/// Applies cached `DryGuide` `sqrt_zone` weights and zero-phase `36`-ERB whitening strictly to
/// unlocked columns `start_col..psi.dim` (leaving locked columns `0..start_col` zeroed so upper
/// tiers avoid redundant FFT whitening of frozen lower-tier basis columns).
pub(in crate::solver::varpro::alternating) fn weight_basis_columns_from_col(
    psi: &SonaV5BasisMatrix,
    start_col: usize,
    sqrt_zone: &[f64],
    erb_filter: &Erb36WhiteningFilter,
    warmup: usize,
) -> SonaV5BasisMatrix {
    let n = psi.num_frames.min(sqrt_zone.len());
    let d = psi.dim;
    let c0 = start_col.min(d);
    let w_start = warmup.min(n);
    let mut cols_l = vec![0.0_f64; d * n];
    let mut cols_r = vec![0.0_f64; d * n];
    if erb_filter.is_active {
        if psi.mono_4lane {
            let mut c = c0;
            while c + 2 <= d {
                let (left, right) = cols_l.split_at_mut((c + 1) * n);
                erb_filter.apply_pair(
                    &psi.col_l(c)[..n],
                    &psi.col_l(c + 1)[..n],
                    &mut left[c * n..(c + 1) * n],
                    &mut right[..n],
                );
                c += 2;
            }
            if c < d {
                let mut scratch = vec![0.0_f64; n];
                erb_filter.apply_pair(
                    &psi.col_l(c)[..n],
                    &psi.col_l(c)[..n],
                    &mut cols_l[c * n..(c + 1) * n],
                    &mut scratch,
                );
            }
            cols_r[c0 * n..d * n].copy_from_slice(&cols_l[c0 * n..d * n]);
        } else {
            for c in c0..d {
                erb_filter.apply_pair(
                    &psi.col_l(c)[..n],
                    &psi.col_r(c)[..n],
                    &mut cols_l[c * n..(c + 1) * n],
                    &mut cols_r[c * n..(c + 1) * n],
                );
            }
        }
    } else {
        for c in c0..d {
            cols_l[c * n..(c + 1) * n].copy_from_slice(&psi.col_l(c)[..n]);
            cols_r[c * n..(c + 1) * n].copy_from_slice(&psi.col_r(c)[..n]);
        }
    }
    for c in c0..d {
        let cl = &mut cols_l[c * n..(c + 1) * n];
        let cr = &mut cols_r[c * n..(c + 1) * n];
        cl[..w_start].fill(0.0);
        cr[..w_start].fill(0.0);
        for i in w_start..n {
            let sw = sqrt_zone[i];
            cl[i] *= sw;
            cr[i] *= sw;
        }
    }
    SonaV5BasisMatrix {
        dim: d,
        num_frames: n,
        tier: psi.tier,
        mono_4lane: psi.mono_4lane,
        pss_period_frames: None,
        cols_l,
        cols_r,
    }
}

/// Forms the exact `uplo='U'` normal-equation Gram matrix `G = Psi_free^T Psi_free` and RHS
/// `Psi_free^T target` over frames `warmup..n`.
pub(in crate::solver::varpro::alternating) fn form_gram_and_rhs_1ch(
    cols: &[f64],
    n: usize,
    start_col: usize,
    free_dim: usize,
    target: &[f64],
    warmup: usize,
) -> (Vec<f64>, Vec<f64>) {
    let w_start = warmup.min(n);
    let mut gram = vec![0.0_f64; uplo_u_packed_len(free_dim)];
    let mut rhs = vec![0.0_f64; free_dim];
    let t_slice = &target[w_start..n];

    for c in 0..free_dim {
        let col_c = &cols[(start_col + c) * n + w_start..(start_col + c) * n + n];
        let mut r_sum = 0.0_f64;
        for (&a, &b) in col_c.iter().zip(t_slice) {
            r_sum += a * b;
        }
        rhs[c] = r_sum;

        let col_off = uplo_u_index(0, c);
        let g_col = &mut gram[col_off..col_off + c + 1];
        for (r, dst) in g_col.iter_mut().enumerate() {
            let col_r = &cols[(start_col + r) * n + w_start..(start_col + r) * n + n];
            let mut sum = 0.0_f64;
            for (&a, &b) in col_r.iter().zip(col_c) {
                sum += a * b;
            }
            *dst = sum;
        }
    }
    (gram, rhs)
}

/// Solves `(G + fixed_ridge * I) w = rhs` via exact `uplo='U'` Cholesky.
pub(in crate::solver::varpro::alternating) fn solve_exact_fixed_ridge_1ch(
    cols: &[f64],
    n: usize,
    start_col: usize,
    free_dim: usize,
    target: &[f64],
    warmup: usize,
    fixed_ridge: f64,
) -> Result<Vec<f64>, TrainError> {
    solve_exact_diag_ridge_1ch(
        cols,
        n,
        start_col,
        free_dim,
        target,
        warmup,
        fixed_ridge,
        None,
    )
}

/// Solves `(G + diag(diag_ridge)) w = rhs` (or scalar `fixed_ridge * I` when `diag_ridge` is
/// `None`) via exact `uplo='U'` Cholesky.
#[allow(clippy::too_many_arguments)]
pub(in crate::solver::varpro::alternating) fn solve_exact_diag_ridge_1ch(
    cols: &[f64],
    n: usize,
    start_col: usize,
    free_dim: usize,
    target: &[f64],
    warmup: usize,
    fixed_ridge: f64,
    diag_ridge: Option<&[f64]>,
) -> Result<Vec<f64>, TrainError> {
    let (mut gram, rhs) = form_gram_and_rhs_1ch(cols, n, start_col, free_dim, target, warmup);
    if let Some(dr) = diag_ridge
        && dr.len() == free_dim
    {
        for (c, &rc) in dr.iter().enumerate() {
            gram[uplo_u_index(c, c)] += rc.max(1.0e-12);
        }
        if let Ok(r_upper) = factorize_uplo_u_cholesky_exact_no_ridge(free_dim, &gram) {
            return solve_factorized_uplo_u(free_dim, &r_upper, &rhs);
        }
        let mut dmax = 0.0_f64;
        for c in 0..free_dim {
            dmax = dmax.max(gram[uplo_u_index(c, c)]);
        }
        return solve_uplo_u_cholesky(&gram, &rhs, (dmax * 1.0e-10).max(1.0e-12));
    }
    let ridge = fixed_ridge.max(1.0e-12);
    if let Ok(w) = solve_uplo_u_cholesky(&gram, &rhs, ridge) {
        return Ok(w);
    }
    let mut dmax = 0.0_f64;
    for c in 0..free_dim {
        dmax = dmax.max(gram[uplo_u_index(c, c)]);
    }
    solve_uplo_u_cholesky(&gram, &rhs, ridge.max(dmax * 1.0e-10))
}

#[cfg(test)]
mod tests {
    use dnam_vm::Tier;

    use super::*;

    #[test]
    fn test_equivariant_col_ridge_scales_quadratically_with_column_gain() {
        let n = 128_usize;
        let dim = 4_usize;
        let mut cols_a = vec![0.0_f64; dim * n];
        let mut cols_b = vec![0.0_f64; dim * n];
        let scale = 3.0_f64;
        for c in 0..dim {
            let amp = (c + 1) as f64;
            for i in 16..n {
                let v = amp * ((i as f64) * 0.07 * ((c + 1) as f64)).sin();
                cols_a[c * n + i] = v;
                cols_b[c * n + i] = scale * v;
            }
        }
        let psi_a = SonaV5BasisMatrix {
            dim,
            num_frames: n,
            tier: Tier::Lite,
            mono_4lane: true,
            pss_period_frames: None,
            cols_l: cols_a.clone(),
            cols_r: cols_a,
        };
        let psi_b = SonaV5BasisMatrix {
            dim,
            num_frames: n,
            tier: Tier::Lite,
            mono_4lane: true,
            pss_period_frames: None,
            cols_l: cols_b.clone(),
            cols_r: cols_b,
        };
        let (sa, _) = compute_equivariant_col_ridges(&psi_a, n, 16, 0, 1.0e-12, 1.0e-5).unwrap();
        let (sb, _) = compute_equivariant_col_ridges(&psi_b, n, 16, 0, 1.0e-12, 1.0e-5).unwrap();
        for c in 0..dim {
            let ratio = sb[c] / sa[c];
            assert!(
                (ratio - scale * scale).abs() < 1.0e-2,
                "col {c} ridge must scale by scale^2 = 9.0, got {ratio:.6}"
            );
        }
        assert!(compute_equivariant_col_ridges(&psi_a, n, 16, dim, 1.0e-12, 1.0e-5).is_none());
    }
}
