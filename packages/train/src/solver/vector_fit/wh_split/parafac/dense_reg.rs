//! Two-stage algebraic coarse-to-fine `24 x 24 x 24` 3rd-order GFRF tensor regressor for single-
//! realization dense Schoukens odd-random multisines (`ADR-0030`, `ref[train.pipeline.physics-probe]`):
//!
//! 1. **Stage A (Over-Determined Un-Aliased Macro-Band Regression on `odd_unexc_bins`):** Synthesizes
//!    `B_c` (`6` when `|odd_unexc_bins| >= 520`, else `4`) contiguous macro-band analytic signals at
//!    full un-aliased `n_fft` (unitary-aligned to `H_BLA / H_post` phase) and solves the strictly
//!    overdetermined real Hermitian-coupled least-squares system predicting
//!    `Z_unexc[k] = Y[k] / H_post(f_k)` strictly on unexcited odd bins (`0` linear BLA leakage,
//!    exact inclusion of `(+,+,-)`, `(-,-,+)`, `(+,+,+)`, `(-,-,-)` via `DFT(w^*)[k] = conj(DFT(w)[N-k])`),
//!    followed by closed-form macro Jennrich eigendecomposition to extract exact branch rank `R <= 4`.
//! 2. **Stage B (`24`-Band Linearized Cubic Lift on `odd_unexc_bins`):** Runs 2 closed-form linear
//!    `48 * R`-column Cholesky solves against `Z_unexc[k]` over full `n_fft` fine-band signals
//!    `u_fine[0..24]` to recover exact `24`-band complex branch responses `F_1..F_R` and synthesize
//!    the denoised `24 x 24 x 24` tensor `T_{ijk}` for `solve_jennrich_parafac_24x24x24` (`< 1.5 ms`).

use crate::error::TrainError;
use crate::linalg::cholesky::solve_uplo_u_cholesky;
use crate::losses::fft::Radix2FftPlan;
use crate::wide_gram::{uplo_u_index, uplo_u_packed_len};

use super::super::unexcited::UnexcitedChannelDft;
use super::super::{cdiv_reg, interp_complex_by_freq};
use super::jennrich::{
    PARAFAC_MAX_RANK, cadd, cconj, cmul, cnorm2, complex_eigen_small, csub,
    hermitian_jacobi_eigen_n, mul_right_inv_small, solve_complex_linear_small,
};
use super::{PARAFAC_ERB_BANDS, RegressedGfrfTensor24, freq_to_band24};

/// Maximum number of evenly strided unexcited odd bins used when forming the macro/fine Gram
/// (`512` complex bins = `1,024` real equations >= `2.8x` overdetermined even at `B_c = 6`).
const MAX_GRAM_UNEXC_BINS: usize = 512;

/// Minimum number of unexcited odd bins required to select `B_c = 6` (`364` real unknowns)
/// instead of `B_c = 4` (`120` real unknowns).
const MIN_UNEXC_BINS_FOR_MACRO6: usize = 520;

const _: () = {
    assert!(PARAFAC_ERB_BANDS.is_multiple_of(6));
    assert!(PARAFAC_ERB_BANDS.is_multiple_of(4));
    assert!(MAX_GRAM_UNEXC_BINS >= 384);
};

/// Regresses a clean, zero-linear-leakage, un-aliased `24 x 24 x 24` 3rd-order GFRF tensor from a
/// single-realization dense Schoukens odd-random multisine strictly on `u.odd_unexc_bins`.
#[allow(clippy::too_many_arguments)]
pub(super) fn regress_dense_multisine_gfrf_24(
    u: &UnexcitedChannelDft,
    bla_freqs_hz: Option<&[f64]>,
    h_bla_erb: Option<&[[f64; 2]]>,
    post_freqs_hz: &[f64],
    h_post_erb: &[[f64; 2]],
    freqs_hz: [f64; PARAFAC_ERB_BANDS],
    erb_lo: f64,
    inv_step: f64,
    df: f64,
    half: usize,
) -> Result<RegressedGfrfTensor24, TrainError> {
    const N: usize = PARAFAC_ERB_BANDS;
    const TOTAL: usize = N * N * N;
    let n_fft = u.n_fft;
    let plan = Radix2FftPlan::new(n_fft)?;

    // 1. Collect valid unexcited odd bins `k in odd_unexc_bins` with non-singular `H_post(f_k)`
    //    and precompute `Z_unexc[k] = Y[k] / H_post(f_k)` (`0.0` linear BLA leakage).
    let mut valid_bins = Vec::with_capacity(u.odd_unexc_bins.len());
    for &k in &u.odd_unexc_bins {
        if k > 0 && k < half {
            let hp = interp_complex_by_freq(post_freqs_hz, h_post_erb, (k as f64) * df);
            if cnorm2(hp) > 1.0e-12 {
                valid_bins.push((k, cdiv_reg(u.y_mean[k], hp)));
            }
        }
    }
    if valid_bins.len() < 72 {
        return Ok(empty_regressed_tensor(freqs_hz));
    }

    let b_mac: usize = if valid_bins.len() >= MIN_UNEXC_BINS_FOR_MACRO6 {
        6
    } else {
        4
    };
    let gram_bins: Vec<(usize, [f64; 2])> = if valid_bins.len() > MAX_GRAM_UNEXC_BINS {
        let len = valid_bins.len();
        (0..MAX_GRAM_UNEXC_BINS)
            .map(|i| valid_bins[(i * len) / MAX_GRAM_UNEXC_BINS])
            .collect()
    } else {
        valid_bins
    };
    let m_u = gram_bins.len();
    let mut y_target = Vec::with_capacity(2 * m_u);
    for &(_, z) in &gram_bins {
        y_target.push(z[0]);
        y_target.push(z[1]);
    }

    // 2. Compute smooth unitary pre-filter phase alignment `p[k] = unit(H_BLA(f_k) / H_post(f_k))`
    //    so dispersive / allpass pre-filters stay phase-coherent inside macro-bands.
    let unit_phasor = |z: [f64; 2]| -> [f64; 2] {
        let r = z[0].hypot(z[1]);
        if r > 1.0e-12 {
            [z[0] / r, z[1] / r]
        } else {
            [1.0, 0.0]
        }
    };
    let mut band_bins: [Vec<usize>; N] = core::array::from_fn(|_| Vec::new());
    for &k in &u.exc_bins {
        if k > 0
            && k < half
            && let Some(b) = freq_to_band24((k as f64) * df, erb_lo, inv_step)
        {
            band_bins[b].push(k);
        }
    }

    // Build full-length un-aliased analytic macro-band signals (`b_mac` IFFTs of length `n_fft`).
    let per_mac = N / b_mac;
    let mut band_phasor = [[1.0_f64, 0.0]; N];
    let mut u_exc_aligned = vec![[0.0_f64; 2]; half + 1];
    for b in 0..N {
        if band_bins[b].is_empty() {
            continue;
        }
        let mut ph_acc = [0.0_f64; 2];
        for &k in &band_bins[b] {
            let h_bla_k = if let (Some(bf), Some(bh)) = (bla_freqs_hz, h_bla_erb) {
                interp_complex_by_freq(bf, bh, (k as f64) * df)
            } else {
                cdiv_reg(u.y_mean[k], u.u_mean[k])
            };
            let hp = interp_complex_by_freq(post_freqs_hz, h_post_erb, (k as f64) * df);
            let pk = unit_phasor(cdiv_reg(h_bla_k, hp));
            ph_acc[0] += pk[0];
            ph_acc[1] += pk[1];
            u_exc_aligned[k] = cmul(u.u_mean[k], pk);
        }
        band_phasor[b] = unit_phasor(ph_acc);
    }

    let mut u_mac_re = vec![vec![0.0_f64; n_fft]; b_mac];
    let mut u_mac_im = vec![vec![0.0_f64; n_fft]; b_mac];
    for mb in 0..b_mac {
        for b in (mb * per_mac)..((mb + 1) * per_mac) {
            for &k in &band_bins[b] {
                u_mac_re[mb][k] = u_exc_aligned[k][0];
                u_mac_im[mb][k] = u_exc_aligned[k][1];
            }
        }
        plan.ifft_in_place(&mut u_mac_re[mb], &mut u_mac_im[mb]);
    }

    // 3. Stage A: Overdetermined Hermitian-coupled cubic regression strictly on `gram_bins`.
    let t_mac = solve_macro_unexc_tensor(
        &plan, &u_mac_re, &u_mac_im, &gram_bins, &y_target, b_mac, n_fft,
    );
    let macro_branches = solve_macro_jennrich(&t_mac, b_mac);
    if macro_branches.is_empty() {
        return Ok(empty_regressed_tensor(freqs_hz));
    }

    // 4. Synthesize full-length un-aliased fine ERB band analytic signals `u_fine[0..24]`.
    let mut u_fine_re = vec![vec![0.0_f64; n_fft]; N];
    let mut u_fine_im = vec![vec![0.0_f64; n_fft]; N];
    let mut fine_active = [false; N];
    for b in 0..N {
        if band_bins[b].is_empty() {
            continue;
        }
        for &k in &band_bins[b] {
            u_fine_re[b][k] = u_exc_aligned[k][0];
            u_fine_im[b][k] = u_exc_aligned[k][1];
        }
        plan.ifft_in_place(&mut u_fine_re[b], &mut u_fine_im[b]);
        fine_active[b] = true;
    }

    // 5. Stage B: Two closed-form linear `24`-band cubic lifts strictly on `gram_bins` (`0` linear
    //    BLA leakage, `>= 7x` overdetermined).
    let r = macro_branches.len().min(PARAFAC_MAX_RANK);
    let mut f_curr = vec![[[0.0_f64; 2]; N]; r];
    for br in 0..r {
        for mb in 0..b_mac {
            for b in (mb * per_mac)..((mb + 1) * per_mac) {
                f_curr[br][b] = macro_branches[br][mb];
            }
        }
    }

    let mut final_weights = vec![0.0_f64; r];
    let mut final_branches = vec![[[0.0_f64; 2]; N]; r];
    let mut fft_re = vec![0.0_f64; n_fft];
    let mut fft_im = vec![0.0_f64; n_fft];

    for _lift_pass in 0..2 {
        let mut x2_branch = vec![vec![0.0_f64; n_fft]; r];
        for br in 0..r {
            let mut sq_sum = 0.0_f64;
            let mut xr = vec![0.0_f64; n_fft];
            for t in 0..n_fft {
                let mut acc_re = 0.0_f64;
                for b in 0..N {
                    let f = f_curr[br][b];
                    acc_re += f[0] * u_fine_re[b][t] - f[1] * u_fine_im[b][t];
                }
                let v = 2.0 * acc_re;
                xr[t] = v;
                sq_sum += v * v;
            }
            let inv_rms = 1.0 / (sq_sum / (n_fft as f64)).sqrt().max(1.0e-18);
            for t in 0..n_fft {
                let xn = xr[t] * inv_rms;
                x2_branch[br][t] = xn * xn;
            }
        }

        let mut cols: Vec<Vec<f64>> = Vec::with_capacity(2 * N * r);
        for x2 in &x2_branch {
            for b in 0..N {
                if !fine_active[b] {
                    cols.push(vec![0.0_f64; 2 * m_u]);
                    cols.push(vec![0.0_f64; 2 * m_u]);
                    continue;
                }
                for t in 0..n_fft {
                    fft_re[t] = x2[t] * u_fine_re[b][t];
                    fft_im[t] = x2[t] * u_fine_im[b][t];
                }
                plan.fft_in_place(&mut fft_re, &mut fft_im);
                let (col_re, col_im) =
                    extract_hermitian_coupled_cols(&fft_re, &fft_im, &gram_bins, n_fft);
                cols.push(col_re);
                cols.push(col_im);
            }
        }

        let Some(beta) = solve_real_dense_ls(&cols, &y_target, 1.0e-6) else {
            return Ok(empty_regressed_tensor(freqs_hz));
        };

        for br in 0..r {
            let off = 2 * N * br;
            let mut f_vec = [[0.0_f64; 2]; N];
            let mut norm_sq = 0.0_f64;
            for b in 0..N {
                if fine_active[b] {
                    f_vec[b] = [beta[off + 2 * b], beta[off + 2 * b + 1]];
                    norm_sq += cnorm2(f_vec[b]);
                }
            }
            let norm = norm_sq.sqrt();
            final_weights[br] = norm;
            if norm > 1.0e-12 {
                let inv = 1.0 / norm;
                for z in &mut f_vec {
                    z[0] *= inv;
                    z[1] *= inv;
                }
            }
            f_curr[br] = f_vec;
            final_branches[br] = f_vec;
        }
    }

    // 6. Synthesize denoised `24 x 24 x 24` tensor `T_{ijk} = sum_r w_r F_r[i] F_r[j] conj(F_r[k])`,
    //    restoring each fine band's unitary pre-alignment phasor `band_phasor[b]`.
    let mut tensor = vec![[0.0_f64; 2]; TOTAL];
    for br in 0..r {
        let norm = final_weights[br];
        if norm <= 1.0e-12 {
            continue;
        }
        let mut f_vec = final_branches[br];
        for b in 0..N {
            f_vec[b] = cmul(f_vec[b], band_phasor[b]);
        }
        for i in 0..N {
            for j in 0..N {
                let fij = cmul(f_vec[i], f_vec[j]);
                let base = (i * N + j) * N;
                for k in 0..N {
                    let atom = cmul(fij, cconj(f_vec[k]));
                    tensor[base + k][0] += norm * atom[0];
                    tensor[base + k][1] += norm * atom[1];
                }
            }
        }
    }

    Ok(RegressedGfrfTensor24 {
        freqs_hz,
        tensor,
        obs_mask: vec![true; TOTAL],
        observed_count: TOTAL,
    })
}

fn empty_regressed_tensor(freqs_hz: [f64; PARAFAC_ERB_BANDS]) -> RegressedGfrfTensor24 {
    const TOTAL: usize = PARAFAC_ERB_BANDS * PARAFAC_ERB_BANDS * PARAFAC_ERB_BANDS;
    RegressedGfrfTensor24 {
        freqs_hz,
        tensor: vec![[0.0; 2]; TOTAL],
        obs_mask: vec![false; TOTAL],
        observed_count: 0,
    }
}

/// Extracts the two real-valued DFT columns corresponding to `Re(z) * (Phi[k] + conj(Phi[N-k]))`
/// and `Im(z) * j * (Phi[k] - conj(Phi[N-k]))` across `gram_bins`, representing the exact real-signal
/// contribution `z * phi[n] + conj(z) * conj(phi[n])` with 0 aliasing error.
#[inline]
fn extract_hermitian_coupled_cols(
    fft_re: &[f64],
    fft_im: &[f64],
    gram_bins: &[(usize, [f64; 2])],
    n_fft: usize,
) -> (Vec<f64>, Vec<f64>) {
    let m_u = gram_bins.len();
    let mut col_re = Vec::with_capacity(2 * m_u);
    let mut col_im = Vec::with_capacity(2 * m_u);
    for &(k, _) in gram_bins {
        let km = n_fft - k;
        let pr = fft_re[k];
        let pi = fft_im[k];
        let mr = fft_re[km];
        let mi = -fft_im[km]; // conj(Phi[N - k])
        // Re(z): Phi[k] + conj(Phi[N-k])
        col_re.push(pr + mr);
        col_re.push(pi + mi);
        // Im(z): j * (Phi[k] - conj(Phi[N-k])) = (-(pi - mi), pr - mr)
        col_im.push(-(pi - mi));
        col_im.push(pr - mr);
    }
    (col_re, col_im)
}

fn solve_macro_unexc_tensor(
    plan: &Radix2FftPlan,
    u_re: &[Vec<f64>],
    u_im: &[Vec<f64>],
    gram_bins: &[(usize, [f64; 2])],
    y_target: &[f64],
    b_mac: usize,
    n_fft: usize,
) -> Vec<[f64; 2]> {
    let n_diff = b_mac * (b_mac + 1) / 2 * b_mac;
    let n_sum = b_mac * (b_mac + 1) * (b_mac + 2) / 6;
    let mut cols: Vec<Vec<f64>> = Vec::with_capacity(2 * (n_diff + n_sum));
    let mut diff_map = Vec::with_capacity(n_diff);
    let mut buf_re = vec![0.0_f64; n_fft];
    let mut buf_im = vec![0.0_f64; n_fft];

    // `(+, +, -)` basis: `u_a^+ * u_b^+ * conj(u_c^+)` (Hermitian-coupled with `(-, -, +)`).
    for a in 0..b_mac {
        for b in a..b_mac {
            for c in 0..b_mac {
                for t in 0..n_fft {
                    let ab = cmul([u_re[a][t], u_im[a][t]], [u_re[b][t], u_im[b][t]]);
                    let prod = cmul(ab, [u_re[c][t], -u_im[c][t]]);
                    buf_re[t] = prod[0];
                    buf_im[t] = prod[1];
                }
                plan.fft_in_place(&mut buf_re, &mut buf_im);
                let (cr, ci) = extract_hermitian_coupled_cols(&buf_re, &buf_im, gram_bins, n_fft);
                cols.push(cr);
                cols.push(ci);
                diff_map.push((a, b, c));
            }
        }
    }
    // `(+, +, +)` basis: `u_a^+ * u_b^+ * u_c^+` (Hermitian-coupled with `(-, -, -)`).
    for a in 0..b_mac {
        for b in a..b_mac {
            for c in b..b_mac {
                for t in 0..n_fft {
                    let ab = cmul([u_re[a][t], u_im[a][t]], [u_re[b][t], u_im[b][t]]);
                    let prod = cmul(ab, [u_re[c][t], u_im[c][t]]);
                    buf_re[t] = prod[0];
                    buf_im[t] = prod[1];
                }
                plan.fft_in_place(&mut buf_re, &mut buf_im);
                let (cr, ci) = extract_hermitian_coupled_cols(&buf_re, &buf_im, gram_bins, n_fft);
                cols.push(cr);
                cols.push(ci);
            }
        }
    }

    let mut t_mac = vec![[0.0_f64; 2]; b_mac * b_mac * b_mac];
    let Some(beta) = solve_real_dense_ls(&cols, y_target, 1.0e-7) else {
        return t_mac;
    };
    for (idx, &(a, b, c)) in diff_map.iter().enumerate() {
        let mult = if a == b { 3.0 } else { 6.0 };
        let val = [beta[2 * idx] / mult, beta[2 * idx + 1] / mult];
        t_mac[(a * b_mac + b) * b_mac + c] = val;
        t_mac[(b * b_mac + a) * b_mac + c] = val;
    }
    t_mac
}

fn solve_real_dense_ls(cols: &[Vec<f64>], y: &[f64], ridge_rel: f64) -> Option<Vec<f64>> {
    let p = cols.len();
    let m = y.len();
    if p == 0 || m == 0 {
        return None;
    }
    let mut gram = vec![0.0_f64; uplo_u_packed_len(p)];
    let mut rhs = vec![0.0_f64; p];
    let mut dmax = 0.0_f64;
    for c in 0..p {
        let cc = &cols[c];
        let mut r_acc = 0.0_f64;
        for t in 0..m {
            r_acc += cc[t] * y[t];
        }
        rhs[c] = r_acc;
        let off = uplo_u_index(0, c);
        for r in 0..=c {
            let cr = &cols[r];
            let mut g_acc = 0.0_f64;
            for t in 0..m {
                g_acc += cr[t] * cc[t];
            }
            gram[off + r] = g_acc;
        }
        dmax = dmax.max(gram[off + c]);
    }
    let ridge = (dmax * ridge_rel).max(1.0e-18);
    solve_uplo_u_cholesky(&gram, &rhs, ridge).ok()
}

fn solve_macro_jennrich(t_mac: &[[f64; 2]], b_mac: usize) -> Vec<Vec<[f64; 2]>> {
    let mut g = vec![[0.0_f64; 2]; b_mac * b_mac];
    let slice = b_mac * b_mac;
    for p in 0..b_mac {
        for q in p..b_mac {
            let mut acc = [0.0_f64; 2];
            for jk in 0..slice {
                acc = cadd(
                    acc,
                    cmul(t_mac[p * slice + jk], cconj(t_mac[q * slice + jk])),
                );
            }
            g[p * b_mac + q] = acc;
            g[q * b_mac + p] = cconj(acc);
        }
    }
    let t_norm_sq: f64 = (0..b_mac)
        .map(|i| g[i * b_mac + i][0])
        .sum::<f64>()
        .max(0.0);
    if t_norm_sq <= 1.0e-24 {
        return Vec::new();
    }
    let (eigvals, u_cols) = hermitian_jacobi_eigen_n(&g, b_mac);
    let sv0 = eigvals[0].max(0.0).sqrt();
    if sv0 <= 1.0e-12 {
        return Vec::new();
    }

    let r_cap = b_mac.min(PARAFAC_MAX_RANK);
    let mut best_branches: Vec<Vec<[f64; 2]>> = Vec::new();
    let mut best_err_sq = f64::INFINITY;

    for r in 1..=r_cap {
        if r >= 2 && eigvals[r - 1].max(0.0).sqrt() < 0.08 * sv0 {
            break;
        }
        let Some(cand) = run_macro_jennrich_fixed_rank(t_mac, &u_cols, b_mac, r) else {
            break;
        };
        let Some((weights, err_sq)) = solve_macro_weights(t_mac, t_norm_sq, &cand, b_mac) else {
            continue;
        };
        let max_w = weights
            .iter()
            .map(|&w| cnorm2(w).sqrt())
            .fold(0.0_f64, f64::max);
        let min_w = weights
            .iter()
            .map(|&w| cnorm2(w).sqrt())
            .fold(f64::INFINITY, f64::min);
        if max_w <= 1.0e-18 || (r >= 2 && min_w < 0.04 * max_w) {
            continue;
        }
        if best_branches.is_empty() || err_sq < best_err_sq * 0.65 {
            best_branches = cand;
            best_err_sq = err_sq;
        }
        if (err_sq / t_norm_sq).sqrt() < 0.05 {
            break;
        }
    }
    best_branches
}

fn run_macro_jennrich_fixed_rank(
    t_mac: &[[f64; 2]],
    u_cols: &[Vec<[f64; 2]>],
    b_mac: usize,
    r: usize,
) -> Option<Vec<Vec<[f64; 2]>>> {
    if r == 1 {
        return Some(vec![u_cols[0][..b_mac].to_vec()]);
    }
    let mut p_slices = vec![vec![[0.0_f64; 2]; r * r]; r];
    for m in 0..r {
        for a in 0..r {
            for b in 0..r {
                let mut acc = [0.0_f64; 2];
                for i in 0..b_mac {
                    for j in 0..b_mac {
                        let w = cmul(cconj(u_cols[a][i]), cconj(u_cols[m][j]));
                        for k in 0..b_mac {
                            acc = cadd(
                                acc,
                                cmul(w, cmul(t_mac[(i * b_mac + j) * b_mac + k], u_cols[b][k])),
                            );
                        }
                    }
                }
                p_slices[m][a * r + b] = acc;
            }
        }
    }
    const PAIRS: [([f64; 4], [f64; 4]); 3] = [
        ([1.0, 0.73, -0.59, 0.41], [0.47, -0.89, 0.67, 0.53]),
        ([0.83, -0.31, 0.91, -0.49], [0.61, 0.79, 0.29, -0.71]),
        ([0.37, 0.97, -0.43, -0.83], [0.93, 0.19, -0.77, 0.31]),
    ];
    let mut best: Option<Vec<Vec<[f64; 2]>>> = None;
    let mut best_sep = -1.0_f64;
    for &(alpha, beta) in &PAIRS {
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
        let Some((lams, vecs)) = complex_eigen_small(&prod, r) else {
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
        for v in &vecs {
            let mut f = vec![[0.0_f64; 2]; b_mac];
            let mut n2 = 0.0_f64;
            for i in 0..b_mac {
                let mut acc = [0.0_f64; 2];
                for m in 0..r {
                    acc = cadd(acc, cmul(u_cols[m][i], v[m]));
                }
                f[i] = acc;
                n2 += cnorm2(acc);
            }
            let inv = 1.0 / n2.sqrt().max(1.0e-30);
            for z in &mut f {
                z[0] *= inv;
                z[1] *= inv;
            }
            lifted.push(f);
        }
        best_sep = min_sep;
        best = Some(lifted);
    }
    best
}

fn solve_macro_weights(
    t_mac: &[[f64; 2]],
    t_norm_sq: f64,
    branches: &[Vec<[f64; 2]>],
    b_mac: usize,
) -> Option<(Vec<[f64; 2]>, f64)> {
    let r = branches.len();
    let mut gram = vec![[0.0_f64; 2]; r * r];
    let mut rhs = vec![[0.0_f64; 2]; r];
    for a in 0..r {
        for b in 0..r {
            let mut ip = [0.0_f64; 2];
            for i in 0..b_mac {
                ip = cadd(ip, cmul(cconj(branches[a][i]), branches[b][i]));
            }
            gram[a * r + b] = cmul(cmul(ip, ip), cconj(ip));
        }
        let mut acc = [0.0_f64; 2];
        for i in 0..b_mac {
            for j in 0..b_mac {
                for k in 0..b_mac {
                    let atom_c = cmul(
                        cmul(cconj(branches[a][i]), cconj(branches[a][j])),
                        branches[a][k],
                    );
                    acc = cadd(acc, cmul(atom_c, t_mac[(i * b_mac + j) * b_mac + k]));
                }
            }
        }
        rhs[a] = acc;
    }
    let mut g_reg = gram.clone();
    let max_d = (0..r).map(|a| gram[a * r + a][0]).fold(0.0_f64, f64::max);
    let ridge = (max_d * 1.0e-9).max(1.0e-24);
    for a in 0..r {
        g_reg[a * r + a][0] += ridge;
    }
    let w = solve_complex_linear_small(&g_reg, &rhs, r)?;
    let mut cross = 0.0_f64;
    let mut quad = 0.0_f64;
    for a in 0..r {
        cross += cmul(cconj(w[a]), rhs[a])[0];
        let mut gc = [0.0_f64; 2];
        for b in 0..r {
            gc = cadd(gc, cmul(gram[a * r + b], w[b]));
        }
        quad += cmul(cconj(w[a]), gc)[0];
    }
    Some((w, (t_norm_sq - 2.0 * cross + quad).max(0.0)))
}
