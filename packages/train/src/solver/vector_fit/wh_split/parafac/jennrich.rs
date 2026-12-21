//! Closed-form algebraic Jennrich `24 x 24 x 24` 3rd-order GFRF `CP/PARAFAC` solver (`R <= 4`)
//! using complex Hermitian Jacobi mode-1 subspace extraction and exact `R x R` complex Schur
//! generalized eigendecomposition with zero iterative local minima (`ADR-0030`,
//! `ref[train.pipeline.physics-probe]`).

mod linalg;

pub(super) use linalg::{
    cadd, cconj, cdiv, cmul, cnorm2, complex_eigen_small, csub, hermitian_jacobi_eigen_n,
    mul_right_inv_small, solve_complex_linear_small,
};

use linalg::{hermitian_jacobi_eigen_24, normalize_complex_vec};

use super::PARAFAC_ERB_BANDS;

/// Maximum multi-branch CP/PARAFAC rank (`<= 4` corresponding to `Strip 0` `L_0` lanes `0..4`).
pub const PARAFAC_MAX_RANK: usize = 4;

/// Relative mode-1 singular-value threshold (`sigma_r / sigma_0`) below which higher ranks are
/// rejected as noise or numerical tail.
const RANK_SV_RATIO_FLOOR: f64 = 0.05;

/// Minimum fractional residual-energy drop required when promoting rank `r - 1 -> r` (`>= 25%`).
const RANK_PROMOTION_MIN_REL_DROP: f64 = 0.25;

/// Maximum pairwise inner-product magnitude between two distinct PARAFAC branches (`0.96`).
const MAX_BRANCH_PAIRWISE_CORR: f64 = 0.96;

/// Minimum relative cubic weight `|c_r| / max_m |c_m|` for retaining a recovered branch.
const MIN_BRANCH_REL_WEIGHT: f64 = 0.025;

const _: () = {
    assert!(PARAFAC_MAX_RANK == 4);
    assert!(PARAFAC_ERB_BANDS == 24);
    assert!(RANK_SV_RATIO_FLOOR > 0.0 && RANK_SV_RATIO_FLOOR < 0.25);
    assert!(RANK_PROMOTION_MIN_REL_DROP > 0.0 && RANK_PROMOTION_MIN_REL_DROP < 0.8);
    assert!(MAX_BRANCH_PAIRWISE_CORR > 0.8 && MAX_BRANCH_PAIRWISE_CORR < 1.0);
};

/// Raw algebraic CP/PARAFAC factorization of the `24 x 24 x 24` 3rd-order tensor
/// `T_{ijk} ≈ sum_{r=0..rank} c_r * F_r[i] * F_r[j] * conj(F_r[k])`.
#[derive(Clone, Debug)]
pub struct ParafacCoreSolution {
    /// Detected number of distinct nonlinear pre-filter branches (`0..=4`).
    pub rank: usize,
    /// Unit-norm complex `24`-band pre-filter branch spectra `F_r` (`len == rank`), sorted
    /// ascending by spectral centroid frequency.
    pub branches: Vec<[[f64; 2]; PARAFAC_ERB_BANDS]>,
    /// Complex cubic branch weights `c_r` aligned with `branches` (`len == rank`).
    pub weights: Vec<[f64; 2]>,
    /// Leading `4` mode-1 singular values `sigma_0..sigma_3` of the tensor unfolding.
    pub mode1_singular_values: [f64; PARAFAC_MAX_RANK],
    /// Relative Frobenius reconstruction error `||T - T_hat||_F / ||T||_F` over observed entries.
    pub rel_fit_err: f64,
}

#[inline]
fn tensor_idx(i: usize, j: usize, k: usize) -> usize {
    (i * PARAFAC_ERB_BANDS + j) * PARAFAC_ERB_BANDS + k
}

fn canonicalize_branch_phase(f: &mut [[f64; 2]; PARAFAC_ERB_BANDS]) {
    normalize_complex_vec(f);
    let mut best_i = 0_usize;
    let mut best_p = 0.0_f64;
    for (i, &z) in f.iter().enumerate() {
        let p = cnorm2(z);
        if p > best_p {
            best_p = p;
            best_i = i;
        }
    }
    let mag = best_p.sqrt();
    if mag > 1.0e-30 {
        let inv_ph = [f[best_i][0] / mag, -f[best_i][1] / mag];
        for z in f.iter_mut() {
            *z = cmul(*z, inv_ph);
        }
    }
}

/// Solves closed-form `r x r` Khatri-Rao least-squares for cubic weights `c_r` on a complete
/// `24 x 24 x 24` tensor `t` via O(r^2 * N) exact inner-product Gram, factored contraction for
/// `b_r`, and O(r) Pythagoras residual energy (`||T - T_hat||_F^2 = ||T||_F^2 - Re(c^H b)`).
fn solve_branch_weights_fast(
    t: &[[f64; 2]],
    t_norm_sq: f64,
    branches: &[[[f64; 2]; PARAFAC_ERB_BANDS]],
) -> Option<(Vec<[f64; 2]>, f64)> {
    const N: usize = PARAFAC_ERB_BANDS;
    let r = branches.len();
    if r == 0 {
        return None;
    }
    let mut gram = vec![[0.0_f64; 2]; r * r];
    for a in 0..r {
        for b in 0..r {
            let mut ip = [0.0_f64; 2];
            for i in 0..N {
                ip = cadd(ip, cmul(cconj(branches[a][i]), branches[b][i]));
            }
            gram[a * r + b] = cmul(cmul(ip, ip), cconj(ip));
        }
    }
    let mut rhs = vec![[0.0_f64; 2]; r];
    for a in 0..r {
        let fa = &branches[a];
        let mut total = [0.0_f64; 2];
        for i in 0..N {
            let fi_c = cconj(fa[i]);
            let mut row_acc = [0.0_f64; 2];
            for j in 0..N {
                let base = tensor_idx(i, j, 0);
                let mut k_acc = [0.0_f64; 2];
                for k in 0..N {
                    k_acc = cadd(k_acc, cmul(t[base + k], fa[k]));
                }
                row_acc = cadd(row_acc, cmul(cconj(fa[j]), k_acc));
            }
            total = cadd(total, cmul(fi_c, row_acc));
        }
        rhs[a] = total;
    }

    let mut gram_reg = gram.clone();
    let max_d = (0..r).map(|a| gram[a * r + a][0]).fold(0.0_f64, f64::max);
    let ridge = (max_d * 1.0e-10).max(1.0e-24);
    for a in 0..r {
        gram_reg[a * r + a][0] += ridge;
    }
    let weights = solve_complex_linear_small(&gram_reg, &rhs, r)?;

    // Exact residual energy via ||T - A c||_F^2 = ||T||_F^2 - 2 Re(c^H b) + c^H G c.
    let mut cross_re = 0.0_f64;
    let mut quad_re = 0.0_f64;
    for a in 0..r {
        cross_re += cmul(cconj(weights[a]), rhs[a])[0];
        let mut g_c = [0.0_f64; 2];
        for b in 0..r {
            g_c = cadd(g_c, cmul(gram[a * r + b], weights[b]));
        }
        quad_re += cmul(cconj(weights[a]), g_c)[0];
    }
    let err_sq = (t_norm_sq - 2.0 * cross_re + quad_re).max(0.0);
    Some((weights, err_sq))
}

/// Evaluates observed-only Frobenius error `||P_obs(T - T_hat)||_F^2` strictly over `obs_mask`.
fn eval_masked_fit_err_sq(
    t: &[[f64; 2]],
    obs_mask: &[bool],
    branches: &[[[f64; 2]; PARAFAC_ERB_BANDS]],
    weights: &[[f64; 2]],
) -> (f64, f64) {
    const N: usize = PARAFAC_ERB_BANDS;
    let r = branches.len();
    let mut err_sq = 0.0_f64;
    let mut tot_sq = 0.0_f64;
    for i in 0..N {
        for j in 0..N {
            let base = tensor_idx(i, j, 0);
            let mut coeff_ij = [[0.0_f64; 2]; PARAFAC_MAX_RANK];
            for a in 0..r {
                coeff_ij[a] = cmul(weights[a], cmul(branches[a][i], branches[a][j]));
            }
            for k in 0..N {
                let idx = base + k;
                if !obs_mask[idx] {
                    continue;
                }
                let mut pred = [0.0_f64; 2];
                for a in 0..r {
                    pred = cadd(pred, cmul(coeff_ij[a], cconj(branches[a][k])));
                }
                let tv = t[idx];
                tot_sq += cnorm2(tv);
                err_sq += cnorm2(csub(tv, pred));
            }
        }
    }
    (err_sq, tot_sq)
}

/// Runs algebraic Jennrich generalized eigendecomposition at fixed rank `r` (`1 <= r <= 4`) inside
/// the top-`r` mode-1 Hermitian subspace `u_cols[0..r]`.
fn run_jennrich_fixed_rank(
    t: &[[f64; 2]],
    u_cols: &[[[f64; 2]; PARAFAC_ERB_BANDS]],
    r: usize,
) -> Option<Vec<[[f64; 2]; PARAFAC_ERB_BANDS]>> {
    const N: usize = PARAFAC_ERB_BANDS;
    if r == 0 || r > PARAFAC_MAX_RANK || u_cols.len() < r {
        return None;
    }
    if r == 1 {
        let mut f0 = u_cols[0];
        canonicalize_branch_phase(&mut f0);
        return Some(vec![f0]);
    }

    // Build mode-2 projected slices P_m = U_r^H * (sum_j conj(u_m[j]) * S_j) * U_r (r x r each).
    // Pre-projecting mode 3 first (`T_k * u_b`) reduces complexity from O(r * N^3) to O(r * N^2).
    let mut p_slices = vec![vec![[0.0_f64; 2]; r * r]; r];
    let mut tu = vec![[0.0_f64; 2]; N * N * r];
    for i in 0..N {
        for j in 0..N {
            let base = tensor_idx(i, j, 0);
            let dst = (i * N + j) * r;
            for b in 0..r {
                let ub = &u_cols[b];
                let mut acc = [0.0_f64; 2];
                for k in 0..N {
                    acc = cadd(acc, cmul(t[base + k], ub[k]));
                }
                tu[dst + b] = acc;
            }
        }
    }
    for m in 0..r {
        let um = &u_cols[m];
        let mut tmp = [[0.0_f64; 2]; N * PARAFAC_MAX_RANK];
        for i in 0..N {
            for j in 0..N {
                let w = cconj(um[j]);
                let src = (i * N + j) * r;
                for b in 0..r {
                    tmp[i * r + b] = cadd(tmp[i * r + b], cmul(w, tu[src + b]));
                }
            }
        }
        for a in 0..r {
            for b in 0..r {
                let mut acc = [0.0_f64; 2];
                for i in 0..N {
                    acc = cadd(acc, cmul(cconj(u_cols[a][i]), tmp[i * r + b]));
                }
                p_slices[m][a * r + b] = acc;
            }
        }
    }

    const COMBO_PAIRS: [([f64; 4], [f64; 4]); 4] = [
        ([1.0, 0.73, -0.59, 0.41], [0.47, -0.89, 0.67, 0.53]),
        ([0.83, -0.31, 0.91, -0.49], [0.61, 0.79, 0.29, -0.71]),
        ([0.37, 0.97, -0.43, -0.83], [0.93, 0.19, -0.77, 0.31]),
        ([1.0, 0.25, 0.65, 0.85], [0.23, 0.95, -0.51, -0.37]),
    ];

    let mut best_branches: Option<Vec<[[f64; 2]; N]>> = None;
    let mut best_sep = -1.0_f64;

    for &(alpha, beta) in &COMBO_PAIRS {
        let mut ma = vec![[0.0_f64; 2]; r * r];
        let mut mb = vec![[0.0_f64; 2]; r * r];
        for m in 0..r {
            for idx in 0..(r * r) {
                ma[idx][0] += alpha[m] * p_slices[m][idx][0];
                ma[idx][1] += alpha[m] * p_slices[m][idx][1];
                mb[idx][0] += beta[m] * p_slices[m][idx][0];
                mb[idx][1] += beta[m] * p_slices[m][idx][1];
            }
        }
        let Some(prod) = mul_right_inv_small(&ma, &mb, r) else {
            continue;
        };
        let Some((lams, eigvecs)) = complex_eigen_small(&prod, r) else {
            continue;
        };
        let mut min_sep = f64::INFINITY;
        for a in 0..r {
            for b in (a + 1)..r {
                let d = cnorm2(csub(lams[a], lams[b])).sqrt();
                let sc = cnorm2(lams[a])
                    .sqrt()
                    .max(cnorm2(lams[b]).sqrt())
                    .max(1.0e-12);
                min_sep = min_sep.min(d / sc);
            }
        }
        if !min_sep.is_finite() || min_sep <= best_sep {
            continue;
        }
        let mut lifted = Vec::with_capacity(r);
        for v in &eigvecs {
            let mut f = [[0.0_f64; 2]; N];
            for i in 0..N {
                let mut acc = [0.0_f64; 2];
                for m in 0..r {
                    acc = cadd(acc, cmul(u_cols[m][i], v[m]));
                }
                f[i] = acc;
            }
            canonicalize_branch_phase(&mut f);
            lifted.push(f);
        }
        best_sep = min_sep;
        best_branches = Some(lifted);
    }
    best_branches
}

fn branches_are_distinct(branches: &[[[f64; 2]; PARAFAC_ERB_BANDS]]) -> bool {
    for a in 0..branches.len() {
        for b in (a + 1)..branches.len() {
            let mut ip = [0.0_f64; 2];
            for i in 0..PARAFAC_ERB_BANDS {
                ip = cadd(ip, cmul(cconj(branches[a][i]), branches[b][i]));
            }
            if cnorm2(ip).sqrt() > MAX_BRANCH_PAIRWISE_CORR {
                return false;
            }
        }
    }
    true
}

fn build_mode1_gram(t: &[[f64; 2]]) -> [[f64; 2]; PARAFAC_ERB_BANDS * PARAFAC_ERB_BANDS] {
    const N: usize = PARAFAC_ERB_BANDS;
    const SLICE: usize = N * N;
    let mut g = [[0.0_f64; 2]; N * N];
    for p in 0..N {
        let sp = &t[p * SLICE..(p + 1) * SLICE];
        for q in p..N {
            let sq = &t[q * SLICE..(q + 1) * SLICE];
            let mut ar = 0.0_f64;
            let mut ai = 0.0_f64;
            for m in 0..SLICE {
                ar += sp[m][0] * sq[m][0] + sp[m][1] * sq[m][1];
                ai += sp[m][1] * sq[m][0] - sp[m][0] * sq[m][1];
            }
            g[p * N + q] = [ar, ai];
            g[q * N + p] = [ar, -ai];
        }
    }
    g
}

fn fill_missing_tensor_entries(
    t: &[[f64; 2]],
    obs_mask: &[bool],
    branches: Option<&[[[f64; 2]; PARAFAC_ERB_BANDS]]>,
    weights: Option<&[[f64; 2]]>,
) -> Vec<[f64; 2]> {
    const N: usize = PARAFAC_ERB_BANDS;
    let mut filled = t.to_vec();
    if let (Some(br), Some(wt)) = (branches, weights) {
        let r = br.len();
        for i in 0..N {
            for j in 0..N {
                let base = tensor_idx(i, j, 0);
                let mut coeff = [[0.0_f64; 2]; PARAFAC_MAX_RANK];
                for a in 0..r {
                    coeff[a] = cmul(wt[a], cmul(br[a][i], br[a][j]));
                }
                for k in 0..N {
                    let idx = base + k;
                    if !obs_mask[idx] {
                        let mut pred = [0.0_f64; 2];
                        for a in 0..r {
                            pred = cadd(pred, cmul(coeff[a], cconj(br[a][k])));
                        }
                        filled[idx] = pred;
                    }
                }
            }
        }
        return filled;
    }
    for i in 0..N {
        for j in 0..N {
            for k in 0..N {
                let idx = tensor_idx(i, j, k);
                if obs_mask[idx] {
                    continue;
                }
                let mut acc = [0.0_f64; 2];
                let mut cnt = 0.0_f64;
                if k > 0 && obs_mask[tensor_idx(i, j, k - 1)] {
                    acc = cadd(acc, t[tensor_idx(i, j, k - 1)]);
                    cnt += 1.0;
                }
                if k + 1 < N && obs_mask[tensor_idx(i, j, k + 1)] {
                    acc = cadd(acc, t[tensor_idx(i, j, k + 1)]);
                    cnt += 1.0;
                }
                if cnt > 0.0 {
                    filled[idx] = [acc[0] / cnt, acc[1] / cnt];
                }
            }
        }
    }
    filled
}

/// Solves the closed-form Jennrich `24 x 24 x 24` 3rd-order GFRF `CP/PARAFAC` decomposition
/// (`rank <= max_rank <= 4`, `< 1.5 ms`, zero iterative local minima), automatically collapsing
/// to rank 1 on single-branch Wiener–Hammerstein tensors and handling optional sparse observation
/// masks (`obs_mask`).
#[must_use]
pub fn solve_jennrich_parafac_24x24x24(
    tensor: &[[f64; 2]],
    freqs_hz: &[f64; PARAFAC_ERB_BANDS],
    obs_mask: Option<&[bool]>,
    max_rank: usize,
) -> ParafacCoreSolution {
    const N: usize = PARAFAC_ERB_BANDS;
    const TOTAL: usize = N * N * N;
    if tensor.len() < TOTAL || max_rank == 0 {
        return ParafacCoreSolution {
            rank: 0,
            branches: Vec::new(),
            weights: Vec::new(),
            mode1_singular_values: [0.0; PARAFAC_MAX_RANK],
            rel_fit_err: 1.0,
        };
    }
    let valid_mask = obs_mask.filter(|m| m.len() >= TOTAL);
    let has_missing = valid_mask.is_some_and(|m| m[..TOTAL].iter().any(|&v| !v));
    let work_t = if has_missing {
        fill_missing_tensor_entries(&tensor[..TOTAL], valid_mask.unwrap(), None, None)
    } else {
        tensor[..TOTAL].to_vec()
    };

    let g = build_mode1_gram(&work_t);
    let t_norm_sq: f64 = (0..N).map(|i| g[i * N + i][0]).sum::<f64>().max(0.0);
    let (eigvals, u_cols) = hermitian_jacobi_eigen_24(&g);
    let mut sv = [0.0_f64; PARAFAC_MAX_RANK];
    for i in 0..PARAFAC_MAX_RANK {
        sv[i] = eigvals[i].max(0.0).sqrt();
    }
    if sv[0] <= 1.0e-18 || t_norm_sq <= 1.0e-30 {
        return ParafacCoreSolution {
            rank: 0,
            branches: Vec::new(),
            weights: Vec::new(),
            mode1_singular_values: sv,
            rel_fit_err: 1.0,
        };
    }

    let r_cap = max_rank.min(PARAFAC_MAX_RANK);
    let mut best_rank = 0_usize;
    let mut best_branches = Vec::new();
    let mut best_weights = Vec::new();
    let mut best_err_sq = f64::INFINITY;

    for r in 1..=r_cap {
        if r >= 2 && sv[r - 1] < RANK_SV_RATIO_FLOOR * sv[0] {
            break;
        }
        let Some(cand_b) = run_jennrich_fixed_rank(&work_t, &u_cols, r) else {
            break;
        };
        if !branches_are_distinct(&cand_b) {
            continue;
        }
        let Some((cand_w, err_sq)) = solve_branch_weights_fast(&work_t, t_norm_sq, &cand_b) else {
            continue;
        };
        let max_w = cand_w
            .iter()
            .map(|&w| cnorm2(w).sqrt())
            .fold(0.0_f64, f64::max);
        let min_w = cand_w
            .iter()
            .map(|&w| cnorm2(w).sqrt())
            .fold(f64::INFINITY, f64::min);
        if max_w <= 1.0e-18 || (r >= 2 && min_w < MIN_BRANCH_REL_WEIGHT * max_w) {
            continue;
        }
        let accept = if best_rank == 0 {
            true
        } else {
            err_sq < best_err_sq * (1.0 - RANK_PROMOTION_MIN_REL_DROP)
        };
        if accept {
            best_rank = r;
            best_branches = cand_b;
            best_weights = cand_w;
            best_err_sq = err_sq;
        }
        if (err_sq / t_norm_sq).sqrt() < 1.0e-3 {
            break;
        }
    }

    // Single fast algebraic masked-imputation polish strictly on the winning rank (`< 0.35 ms`).
    let rel_fit_err = if has_missing && best_rank > 0 {
        let mask = valid_mask.unwrap();
        let imp = fill_missing_tensor_entries(
            &tensor[..TOTAL],
            mask,
            Some(&best_branches),
            Some(&best_weights),
        );
        let g_imp = build_mode1_gram(&imp);
        let imp_norm_sq: f64 = (0..N)
            .map(|i| g_imp[i * N + i][0])
            .sum::<f64>()
            .max(1.0e-30);
        let (_, u_imp) = hermitian_jacobi_eigen_24(&g_imp);
        if let Some(nb) = run_jennrich_fixed_rank(&imp, &u_imp, best_rank)
            && branches_are_distinct(&nb)
            && let Some((nw, _)) = solve_branch_weights_fast(&imp, imp_norm_sq, &nb)
        {
            let (old_e, tot_o) =
                eval_masked_fit_err_sq(&tensor[..TOTAL], mask, &best_branches, &best_weights);
            let (new_e, _) = eval_masked_fit_err_sq(&tensor[..TOTAL], mask, &nb, &nw);
            if new_e <= old_e {
                best_branches = nb;
                best_weights = nw;
                (new_e / tot_o.max(1.0e-30)).sqrt().min(1.0)
            } else {
                (old_e / tot_o.max(1.0e-30)).sqrt().min(1.0)
            }
        } else {
            let (old_e, tot_o) =
                eval_masked_fit_err_sq(&tensor[..TOTAL], mask, &best_branches, &best_weights);
            (old_e / tot_o.max(1.0e-30)).sqrt().min(1.0)
        }
    } else {
        (best_err_sq / t_norm_sq).sqrt().min(1.0)
    };

    let mut order: Vec<usize> = (0..best_rank).collect();
    order.sort_by(|&a, &b| {
        let ca = branch_centroid_hz(&best_branches[a], freqs_hz);
        let cb = branch_centroid_hz(&best_branches[b], freqs_hz);
        ca.total_cmp(&cb)
    });
    let sorted_branches: Vec<[[f64; 2]; N]> = order.iter().map(|&idx| best_branches[idx]).collect();
    let sorted_weights: Vec<[f64; 2]> = order.iter().map(|&idx| best_weights[idx]).collect();

    ParafacCoreSolution {
        rank: best_rank,
        branches: sorted_branches,
        weights: sorted_weights,
        mode1_singular_values: sv,
        rel_fit_err,
    }
}

pub(super) fn branch_centroid_hz(
    branch: &[[f64; 2]; PARAFAC_ERB_BANDS],
    freqs_hz: &[f64; PARAFAC_ERB_BANDS],
) -> f64 {
    let mut num = 0.0_f64;
    let mut den = 0.0_f64;
    for i in 0..PARAFAC_ERB_BANDS {
        let p = cnorm2(branch[i]);
        num += p * freqs_hz[i].max(1.0).log2();
        den += p;
    }
    if den > 1.0e-30 {
        2.0_f64.powf(num / den)
    } else {
        1_000.0
    }
}

#[cfg(test)]
mod tests {
    use core::f64::consts::PI;

    use super::*;
    use crate::solver::vector_fit::wh_split::parafac::build_parafac_erb_grid;

    fn synth_tensor(
        branches: &[[[f64; 2]; PARAFAC_ERB_BANDS]],
        weights: &[[f64; 2]],
    ) -> Vec<[f64; 2]> {
        const N: usize = PARAFAC_ERB_BANDS;
        let mut t = vec![[0.0_f64; 2]; N * N * N];
        for i in 0..N {
            for j in 0..N {
                for k in 0..N {
                    let mut acc = [0.0_f64; 2];
                    for r in 0..branches.len() {
                        let atom =
                            cmul(cmul(branches[r][i], branches[r][j]), cconj(branches[r][k]));
                        acc = cadd(acc, cmul(weights[r], atom));
                    }
                    t[tensor_idx(i, j, k)] = acc;
                }
            }
        }
        t
    }

    fn eval_biquad_24(
        freqs: &[f64; PARAFAC_ERB_BANDS],
        sr: f64,
        fc: f64,
        k: f64,
        cu: f64,
        cbp: f64,
        clp: f64,
    ) -> [[f64; 2]; PARAFAC_ERB_BANDS] {
        let g = (PI * fc / sr).tan();
        let g2 = g * g;
        let mut out = [[0.0_f64; 2]; PARAFAC_ERB_BANDS];
        for (idx, &f) in freqs.iter().enumerate() {
            let s_im = (PI * f / sr).tan();
            let den = [g2 - s_im * s_im, k * g * s_im];
            let bp = cdiv([0.0, g * s_im], den);
            let lp = cdiv([g2, 0.0], den);
            out[idx] = [cu + cbp * bp[0] + clp * lp[0], cbp * bp[1] + clp * lp[1]];
        }
        canonicalize_branch_phase(&mut out);
        out
    }

    #[test]
    fn test_jennrich_recovers_exact_rank1_rank2_rank3_and_rank4_complex_branches() {
        let sr = 48_000.0;
        let freqs = build_parafac_erb_grid(sr);
        let lp = eval_biquad_24(&freqs, sr, 420.0, 1.414, 0.0, 0.0, 1.0);
        let bp1 = eval_biquad_24(&freqs, sr, 950.0, 0.9, 0.0, 1.0, 0.0);
        let bp2 = eval_biquad_24(&freqs, sr, 2_600.0, 0.9, 0.0, 1.0, 0.0);
        let hp = eval_biquad_24(&freqs, sr, 4_200.0, 1.414, 1.0, -1.414, -1.0);

        let all = [lp, bp1, bp2, hp];
        let w_all = [[-1.3, 0.0], [-0.95, 0.0], [-0.72, 0.0], [-0.55, 0.0]];

        for r in 1..=4 {
            let t = synth_tensor(&all[..r], &w_all[..r]);
            let sol = solve_jennrich_parafac_24x24x24(&t, &freqs, None, 4);
            assert_eq!(
                sol.rank, r,
                "expected exact rank {r}, got {:?}",
                sol.mode1_singular_values
            );
            assert!(
                sol.rel_fit_err < 1.0e-6,
                "rank {r} Jennrich rel_fit_err={:.3e}",
                sol.rel_fit_err
            );
            for true_b in &all[..r] {
                let best_corr = sol
                    .branches
                    .iter()
                    .map(|rec| {
                        let mut ip = [0.0_f64; 2];
                        for i in 0..PARAFAC_ERB_BANDS {
                            ip = cadd(ip, cmul(cconj(true_b[i]), rec[i]));
                        }
                        cnorm2(ip).sqrt()
                    })
                    .fold(0.0_f64, f64::max);
                assert!(
                    best_corr > 0.999_99,
                    "rank {r} branch recovery correlation too low: {best_corr:.6}"
                );
            }
        }

        // Verify sparse masked imputation recovers exact rank-2 branches when `k == i || k == j`
        // diagonals are unobserved (matching 1-tone-per-band sparse multisine).
        let t2 = synth_tensor(&[lp, hp], &[[-1.2, 0.0], [-0.85, 0.0]]);
        let mut mask = vec![true; PARAFAC_ERB_BANDS * PARAFAC_ERB_BANDS * PARAFAC_ERB_BANDS];
        let mut t2_masked = t2.clone();
        for i in 0..PARAFAC_ERB_BANDS {
            for j in 0..PARAFAC_ERB_BANDS {
                for k in 0..PARAFAC_ERB_BANDS {
                    if k == i || k == j {
                        let idx = tensor_idx(i, j, k);
                        mask[idx] = false;
                        t2_masked[idx] = [0.0, 0.0];
                    }
                }
            }
        }
        let sol_m = solve_jennrich_parafac_24x24x24(&t2_masked, &freqs, Some(&mask), 4);
        assert_eq!(sol_m.rank, 2);
        assert!(
            sol_m.rel_fit_err < 1.0e-2,
            "masked rel_fit_err={:.3e}",
            sol_m.rel_fit_err
        );
        for true_b in &[lp, hp] {
            let best_corr = sol_m
                .branches
                .iter()
                .map(|rec| {
                    let mut ip = [0.0_f64; 2];
                    for i in 0..PARAFAC_ERB_BANDS {
                        ip = cadd(ip, cmul(cconj(true_b[i]), rec[i]));
                    }
                    cnorm2(ip).sqrt()
                })
                .fold(0.0_f64, f64::max);
            assert!(best_corr > 0.999, "masked branch corr={best_corr:.6}");
        }
    }
}
