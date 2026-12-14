//! Fast `< 5 ms` zero-dependency real-valued Gustavsen–Semlyen / Sanathanan–Koerner Vector
//! Fitting pole relocator in the bilinear warped frequency plane $s_d = j\tan(\pi f / f_s)$,
//! powered by in-crate `uplo='U'` Cholesky and Francis double-shift real QR eigenvalue extraction
//! (`ADR-0030`, `ref[dsp.op-m.kautz.pole-extraction]`).

use core::f64::consts::PI;

use crate::linalg::cholesky::solve_uplo_u_cholesky;
use crate::wide_gram::{uplo_u_index, uplo_u_packed_len};

/// Minimum admissible post-clip `L_4` / `L_5` TPT-SVF modal damping `k = 1 / Q` (`Q <= 100.0`).
pub const POST_MODAL_MIN_K: f32 = 0.01;
/// Maximum admissible post-clip `L_4` / `L_5` TPT-SVF modal damping `k = 1 / Q` (`Q >= 0.25`).
pub const POST_MODAL_MAX_K: f32 = 4.0;

const _: () = assert!(POST_MODAL_MIN_K > 0.0 && POST_MODAL_MIN_K < POST_MODAL_MAX_K);

/// Relocated passive bilinear-domain biquad pole `(log2_fc_hz, k)` ready for the post-clip
/// `[L_4 -> M_4 -> L_5]` strip biquads.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RelocatedModalPole {
    /// Warped natural frequency $g = \tan(\pi f_c / f_s) = \sqrt{\alpha^2 + \beta^2}$.
    pub g: f64,
    /// Continuous-time center frequency $\log_2(f_c\ [\text{Hz}])$.
    pub log2_fc_hz: f64,
    /// Passive damping ratio $k = 2\alpha / g \in [\text{L\_MODAL\_MIN\_K}, \text{L\_MODAL\_MAX\_K}]$.
    pub k: f64,
}

/// Complex conjugate pole pair `(-alpha +- j*beta)` in the bilinear warped $s_d$-plane.
#[derive(Clone, Copy, Debug)]
struct SPlanePair {
    alpha: f64,
    beta: f64,
}

impl SPlanePair {
    fn from_fc_k(fc_hz: f64, k: f64, sample_rate_hz: f64) -> Self {
        let g = (PI * fc_hz.clamp(20.0, 0.47 * sample_rate_hz) / sample_rate_hz)
            .tan()
            .clamp(1.0e-4, 32.0);
        let k_c = k.clamp(f64::from(POST_MODAL_MIN_K), 1.98);
        let alpha = (0.5 * k_c * g).max(1.0e-5);
        let beta = (g * (1.0 - 0.25 * k_c * k_c).max(1.0e-4).sqrt()).max(1.0e-5);
        Self { alpha, beta }
    }

    fn to_modal_pole(self, sample_rate_hz: f64) -> RelocatedModalPole {
        let a = self.alpha.abs().max(1.0e-5);
        let b = self.beta.abs().max(1.0e-5);
        let g = a.hypot(b).clamp(1.0e-4, 48.0);
        let fc = (g.atan() * sample_rate_hz / PI).clamp(20.0, 0.47 * sample_rate_hz);
        let k = (2.0 * a / g).clamp(f64::from(POST_MODAL_MIN_K), f64::from(POST_MODAL_MAX_K));
        RelocatedModalPole {
            g,
            log2_fc_hz: fc.log2(),
            k,
        }
    }
}

/// Initializes `num_biquads` starting poles spaced logarithmically across `[f_lo, f_hi]`
/// (weakly damped `k = 0.04` per Gustavsen–Semlyen best practice so poles lock smoothly onto
/// sharp cabinet and room resonances).
fn init_starting_poles(
    freqs_hz: &[f64],
    num_biquads: usize,
    sample_rate_hz: f64,
) -> Vec<SPlanePair> {
    let f_lo = freqs_hz.first().copied().unwrap_or(40.0).clamp(25.0, 500.0);
    let f_hi = freqs_hz
        .last()
        .copied()
        .unwrap_or(18_000.0)
        .clamp(f_lo * 2.0, 0.45 * sample_rate_hz);
    let log_lo = f_lo.ln();
    let log_hi = f_hi.ln();
    (0..num_biquads)
        .map(|m| {
            let frac = ((m as f64) + 0.5) / (num_biquads.max(1) as f64);
            let fc = (log_lo + frac * (log_hi - log_lo)).exp();
            SPlanePair::from_fc_k(fc, 0.05, sample_rate_hz)
        })
        .collect()
}

/// Evaluates the real-valued Gustavsen–Semlyen partial-fraction basis pair `(phi_re, phi_im)` at
/// warped frequency `omega = tan(pi * f / fs)` for complex conjugate pair `(-a +- j*b)`:
/// `phi_1(j*w) = 1/(j*w + a - j*b) + 1/(j*w + a + j*b)`
/// `phi_2(j*w) = j/(j*w + a - j*b) - j/(j*w + a + j*b)`
#[inline(always)]
fn eval_vf_pair_basis(omega: f64, pair: SPlanePair) -> ([f64; 2], [f64; 2]) {
    let a = pair.alpha;
    let d1_im = omega - pair.beta;
    let inv1 = 1.0 / (a * a + d1_im * d1_im).max(1.0e-24);
    let r1_re = a * inv1;
    let r1_im = -d1_im * inv1;

    let d2_im = omega + pair.beta;
    let inv2 = 1.0 / (a * a + d2_im * d2_im).max(1.0e-24);
    let r2_re = a * inv2;
    let r2_im = -d2_im * inv2;

    // phi_1 = r1 + r2
    let p1 = [r1_re + r2_re, r1_im + r2_im];
    // phi_2 = j*(r1 - r2) = (-(r1_im - r2_im), (r1_re - r2_re))
    let p2 = [r2_im - r1_im, r1_re - r2_re];
    (p1, p2)
}

/// Runs SIMO 2-channel Gustavsen–Semlyen Vector Fitting over stereo ERB spectra `(h_l, h_r)` with
/// per-channel weights `(w_l, w_r)`, sharing a common denominator $\sigma(s)$ across both channels
/// while fitting independent numerators `(N_L(s), N_R(s))` so channel-asymmetric resonances and
/// inter-aural allpass delays relocate poles without `(H_L + H_R) / 2` phase cancellation.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn relocate_poles_vector_fitting_stereo(
    freqs_hz: &[f64],
    h_l: &[[f64; 2]],
    h_r: &[[f64; 2]],
    w_l: &[f64],
    w_r: &[f64],
    sample_rate_hz: f64,
    num_biquads: usize,
    num_iters: usize,
) -> Vec<RelocatedModalPole> {
    let n_all = freqs_hz
        .len()
        .min(h_l.len())
        .min(h_r.len())
        .min(w_l.len())
        .min(w_r.len());
    let max_mag_sq = (0..n_all)
        .map(|i| {
            (h_l[i][0] * h_l[i][0] + h_l[i][1] * h_l[i][1])
                .max(h_r[i][0] * h_r[i][0] + h_r[i][1] * h_r[i][1])
        })
        .fold(0.0_f64, f64::max);
    let max_w = (0..n_all)
        .map(|i| w_l[i].abs().max(w_r[i].abs()))
        .fold(0.0_f64, f64::max);
    let h_tol_sq = (1.0e-12 * max_mag_sq).max(1.0e-20);
    let w_tol = (1.0e-6 * max_w).max(1.0e-12);
    let mono_same = (0..n_all).all(|i| {
        let dr = h_l[i][0] - h_r[i][0];
        let di = h_l[i][1] - h_r[i][1];
        dr * dr + di * di <= h_tol_sq && (w_l[i] - w_r[i]).abs() <= w_tol
    });
    if mono_same {
        return relocate_poles_vector_fitting(
            freqs_hz,
            h_l,
            w_l,
            sample_rate_hz,
            num_biquads,
            num_iters,
        );
    }

    let m = num_biquads.clamp(1, 16);
    if n_all < 4 {
        return init_starting_poles(freqs_hz, m, sample_rate_hz)
            .into_iter()
            .map(|p| p.to_modal_pole(sample_rate_hz))
            .collect();
    }
    let active_indices: Vec<usize> = (0..n_all)
        .filter(|&i| w_l[i] > 1.0e-9 || w_r[i] > 1.0e-9)
        .collect();
    if active_indices.len() < 4 {
        return init_starting_poles(freqs_hz, m, sample_rate_hz)
            .into_iter()
            .map(|p| p.to_modal_pole(sample_rate_hz))
            .collect();
    }
    let f_lo = freqs_hz[active_indices[0]];
    let f_hi = (freqs_hz[*active_indices.last().expect("len >= 4")] * 1.65)
        .min(0.45 * sample_rate_hz)
        .max(f_lo * 2.0);
    let active_f_bounds = [f_lo, f_hi];
    let n_act = active_indices.len();
    let stride = (n_act / 256).max(1);
    let cap = n_act.div_ceil(stride);
    let mut omegas = Vec::with_capacity(cap);
    let mut hl_sub = Vec::with_capacity(cap);
    let mut hr_sub = Vec::with_capacity(cap);
    let mut wl_sub = Vec::with_capacity(cap);
    let mut wr_sub = Vec::with_capacity(cap);
    let mut a_pos = 0_usize;
    while a_pos < n_act {
        let idx = active_indices[a_pos];
        let f = freqs_hz[idx].clamp(10.0, 0.48 * sample_rate_hz);
        omegas.push((PI * f / sample_rate_hz).tan());
        hl_sub.push(h_l[idx]);
        hr_sub.push(h_r[idx]);
        wl_sub.push(w_l[idx].max(0.0).sqrt());
        wr_sub.push(w_r[idx].max(0.0).sqrt());
        a_pos += stride;
    }

    let n_sub = omegas.len();
    let n_poles = 2 * m;
    let num_block = n_poles + 1;
    let sigma_off = 2 * num_block;
    let dim = sigma_off + n_poles;
    let mut gram = vec![0.0_f64; uplo_u_packed_len(dim)];
    let mut rhs = vec![0.0_f64; dim];
    let mut row_re = vec![0.0_f64; dim];
    let mut row_im = vec![0.0_f64; dim];
    let mut pairs = init_starting_poles(&active_f_bounds, m, sample_rate_hz);
    let iters = num_iters.clamp(1, 6);

    for _ in 0..iters {
        gram.fill(0.0);
        rhs.fill(0.0);
        for k in 0..n_sub {
            let om = omegas[k];
            for ch in 0..2 {
                let wk = if ch == 0 { wl_sub[k] } else { wr_sub[k] };
                if wk <= 1.0e-12 {
                    continue;
                }
                let [hr, hi] = if ch == 0 { hl_sub[k] } else { hr_sub[k] };
                let num_off = ch * num_block;
                row_re.fill(0.0);
                row_im.fill(0.0);
                for j in 0..m {
                    let (p1, p2) = eval_vf_pair_basis(om, pairs[j]);
                    let c0 = num_off + 2 * j;
                    row_re[c0] = p1[0] * wk;
                    row_im[c0] = p1[1] * wk;
                    row_re[c0 + 1] = p2[0] * wk;
                    row_im[c0 + 1] = p2[1] * wk;

                    let s0 = sigma_off + 2 * j;
                    row_re[s0] = -(hr * p1[0] - hi * p1[1]) * wk;
                    row_im[s0] = -(hr * p1[1] + hi * p1[0]) * wk;
                    row_re[s0 + 1] = -(hr * p2[0] - hi * p2[1]) * wk;
                    row_im[s0 + 1] = -(hr * p2[1] + hi * p2[0]) * wk;
                }
                row_re[num_off + n_poles] = wk;

                let hr_w = hr * wk;
                let hi_w = hi * wk;
                for col in 0..dim {
                    let rr = row_re[col];
                    let ri = row_im[col];
                    if rr == 0.0 && ri == 0.0 {
                        continue;
                    }
                    rhs[col] += rr * hr_w + ri * hi_w;
                    let col_off = uplo_u_index(0, col);
                    let g_col = &mut gram[col_off..col_off + col + 1];
                    for ((dst, &r_re), &r_im) in
                        g_col.iter_mut().zip(&row_re[..=col]).zip(&row_im[..=col])
                    {
                        *dst += r_re * rr + r_im * ri;
                    }
                }
            }
        }
        let mut diag_max = 0.0_f64;
        for c in 0..dim {
            diag_max = diag_max.max(gram[uplo_u_index(c, c)]);
        }
        let ridge = (diag_max * 1.0e-10).max(1.0e-14);
        let Ok(sol) = solve_uplo_u_cholesky(&gram, &rhs, ridge) else {
            break;
        };
        let c_tilde = &sol[sigma_off..];
        let mut h_mat = vec![0.0_f64; n_poles * n_poles];
        for j in 0..m {
            let r0 = 2 * j;
            let r1 = r0 + 1;
            h_mat[r0 * n_poles + r0] = -pairs[j].alpha;
            h_mat[r0 * n_poles + r1] = pairs[j].beta;
            h_mat[r1 * n_poles + r0] = -pairs[j].beta;
            h_mat[r1 * n_poles + r1] = -pairs[j].alpha;
            for col in 0..n_poles {
                h_mat[r0 * n_poles + col] -= 2.0 * c_tilde[col];
            }
        }
        let eigs = real_matrix_eigenvalues(&h_mat, n_poles);
        if let Some(next_pairs) = extract_stable_pairs_from_eigs(&eigs, m, sample_rate_hz) {
            pairs = next_pairs;
        }
    }

    let mut out: Vec<RelocatedModalPole> = pairs
        .into_iter()
        .map(|p| p.to_modal_pole(sample_rate_hz))
        .collect();
    out.sort_by(|a, b| a.log2_fc_hz.total_cmp(&b.log2_fc_hz));
    out
}

/// Runs `num_iters` real-valued Gustavsen–Semlyen / Sanathanan–Koerner Vector Fitting pole
/// relocation iterations over ERB-spaced complex spectrum `(freqs_hz, h_target, weights)`,
/// returning `num_biquads` strictly passive relocated poles in ascending frequency order.
#[must_use]
pub fn relocate_poles_vector_fitting(
    freqs_hz: &[f64],
    h_target: &[[f64; 2]],
    weights: &[f64],
    sample_rate_hz: f64,
    num_biquads: usize,
    num_iters: usize,
) -> Vec<RelocatedModalPole> {
    relocate_poles_vector_fitting_warm(
        freqs_hz,
        h_target,
        weights,
        sample_rate_hz,
        num_biquads,
        num_iters,
        None,
    )
}

/// Same as [`relocate_poles_vector_fitting`] with optional warm-start poles from a previous sweep.
#[must_use]
pub(super) fn relocate_poles_vector_fitting_warm(
    freqs_hz: &[f64],
    h_target: &[[f64; 2]],
    weights: &[f64],
    sample_rate_hz: f64,
    num_biquads: usize,
    num_iters: usize,
    warm_poles: Option<&[RelocatedModalPole]>,
) -> Vec<RelocatedModalPole> {
    let m = num_biquads.clamp(1, 32);
    let n_all = freqs_hz.len().min(h_target.len()).min(weights.len());
    if n_all < 4 {
        return init_starting_poles(freqs_hz, m, sample_rate_hz)
            .into_iter()
            .map(|p| p.to_modal_pole(sample_rate_hz))
            .collect();
    }

    // Filter strictly to excited bins (`weights > 1e-9`) so zeroed unexcited stopband bins
    // (e.g. `> 18 kHz` on bandlimited stimuli) never inject a fake step discontinuity at the
    // passband edge, then subsample uniformly along the active ERB support to <= 256 bins.
    let active_indices: Vec<usize> = (0..n_all).filter(|&i| weights[i] > 1.0e-9).collect();
    if active_indices.len() < 4 {
        return init_starting_poles(freqs_hz, m, sample_rate_hz)
            .into_iter()
            .map(|p| p.to_modal_pole(sample_rate_hz))
            .collect();
    }
    let active_f_bounds = [
        freqs_hz[active_indices[0]],
        freqs_hz[*active_indices.last().expect("len >= 4")],
    ];
    let n_act = active_indices.len();
    let stride = (n_act / 256).max(1);
    let mut omegas = Vec::with_capacity(n_act.div_ceil(stride));
    let mut h_sub = Vec::with_capacity(n_act.div_ceil(stride));
    let mut w_sub = Vec::with_capacity(n_act.div_ceil(stride));
    let mut a_pos = 0_usize;
    while a_pos < n_act {
        let idx = active_indices[a_pos];
        let f = freqs_hz[idx].clamp(10.0, 0.48 * sample_rate_hz);
        omegas.push((PI * f / sample_rate_hz).tan());
        h_sub.push(h_target[idx]);
        w_sub.push(weights[idx].sqrt());
        a_pos += stride;
    }
    let n_sub = omegas.len();
    let n_poles = 2 * m;
    // Unknowns: [c_0..c_{2m-1} (numerator), d_0 (constant), c_tilde_0..c_tilde_{2m-1} (sigma)]
    let dim = 2 * n_poles + 1;
    let packed_len = uplo_u_packed_len(dim);
    let mut gram = vec![0.0_f64; packed_len];
    let mut rhs = vec![0.0_f64; dim];
    let mut row_re = vec![0.0_f64; dim];
    let mut row_im = vec![0.0_f64; dim];

    let mut pairs = match warm_poles {
        Some(wp) if wp.len() == m => wp
            .iter()
            .map(|p| SPlanePair::from_fc_k(2.0_f64.powf(p.log2_fc_hz), p.k, sample_rate_hz))
            .collect(),
        _ => init_starting_poles(&active_f_bounds, m, sample_rate_hz),
    };
    let iters = num_iters.clamp(1, 6);

    for _ in 0..iters {
        gram.fill(0.0);
        rhs.fill(0.0);

        for k in 0..n_sub {
            let om = omegas[k];
            let [hr, hi] = h_sub[k];
            let wk = w_sub[k];
            let hr_w = hr * wk;
            let hi_w = hi * wk;

            for j in 0..m {
                let (p1, p2) = eval_vf_pair_basis(om, pairs[j]);
                let c0 = 2 * j;
                let c1 = c0 + 1;
                row_re[c0] = p1[0] * wk;
                row_im[c0] = p1[1] * wk;
                row_re[c1] = p2[0] * wk;
                row_im[c1] = p2[1] * wk;

                // -H(j*w) * phi_q(j*w)
                let s0 = n_poles + 1 + c0;
                let s1 = s0 + 1;
                row_re[s0] = -(hr * p1[0] - hi * p1[1]) * wk;
                row_im[s0] = -(hr * p1[1] + hi * p1[0]) * wk;
                row_re[s1] = -(hr * p2[0] - hi * p2[1]) * wk;
                row_im[s1] = -(hr * p2[1] + hi * p2[0]) * wk;
            }
            row_re[n_poles] = wk;
            row_im[n_poles] = 0.0;

            for col in 0..dim {
                let rr = row_re[col];
                let ri = row_im[col];
                rhs[col] += rr * hr_w + ri * hi_w;
                let col_off = uplo_u_index(0, col);
                let g_col = &mut gram[col_off..col_off + col + 1];
                for ((dst, &r_re), &r_im) in
                    g_col.iter_mut().zip(&row_re[..=col]).zip(&row_im[..=col])
                {
                    *dst += r_re * rr + r_im * ri;
                }
            }
        }

        // Mild relative ridge for well-conditioned Cholesky solve.
        let mut diag_max = 0.0_f64;
        for c in 0..dim {
            diag_max = diag_max.max(gram[uplo_u_index(c, c)]);
        }
        let ridge = (diag_max * 1.0e-10).max(1.0e-14);
        let Ok(sol) = solve_uplo_u_cholesky(&gram, &rhs, ridge) else {
            break;
        };
        let c_tilde = &sol[n_poles + 1..];

        // Form real pole-relocation matrix H = A - b * c_tilde^T (size n_poles x n_poles).
        let mut h_mat = vec![0.0_f64; n_poles * n_poles];
        for j in 0..m {
            let r0 = 2 * j;
            let r1 = r0 + 1;
            h_mat[r0 * n_poles + r0] = -pairs[j].alpha;
            h_mat[r0 * n_poles + r1] = pairs[j].beta;
            h_mat[r1 * n_poles + r0] = -pairs[j].beta;
            h_mat[r1 * n_poles + r1] = -pairs[j].alpha;
            // b = [2, 0, 2, 0, ...] in real Gustavsen–Semlyen representation.
            for col in 0..n_poles {
                h_mat[r0 * n_poles + col] -= 2.0 * c_tilde[col];
            }
        }

        let eigs = real_matrix_eigenvalues(&h_mat, n_poles);
        if let Some(next_pairs) = extract_stable_pairs_from_eigs(&eigs, m, sample_rate_hz) {
            pairs = next_pairs;
        }
    }

    let mut out: Vec<RelocatedModalPole> = pairs
        .into_iter()
        .map(|p| p.to_modal_pole(sample_rate_hz))
        .collect();
    out.sort_by(|a, b| a.log2_fc_hz.total_cmp(&b.log2_fc_hz));
    out
}

/// Converts raw eigenvalues `[re, im]` into `m` strictly passive `SPlanePair`s, reflecting any
/// right-half-plane pole (`re > 0`) into the left half-plane (`re -> -|re|`).
fn extract_stable_pairs_from_eigs(
    eigs: &[[f64; 2]],
    m: usize,
    sample_rate_hz: f64,
) -> Option<Vec<SPlanePair>> {
    if eigs.len() < m {
        return None;
    }
    let g_min = (PI * 20.0 / sample_rate_hz).tan();
    let g_max = (PI * (0.47 * sample_rate_hz) / sample_rate_hz).tan();
    let mut pairs = Vec::with_capacity(m);
    let mut reals = Vec::new();
    let mut i = 0_usize;
    while i < eigs.len() {
        let [re, im] = eigs[i];
        if !re.is_finite() || !im.is_finite() {
            i += 1;
            continue;
        }
        if im.abs() > 1.0e-7 {
            if im > 0.0 {
                let a = re.abs().max(1.0e-5);
                let b = im.abs().max(1.0e-5);
                let g = a.hypot(b);
                let scale = g.clamp(g_min, g_max) / g.max(1.0e-12);
                pairs.push(SPlanePair {
                    alpha: (a * scale).max(1.0e-5),
                    beta: (b * scale).max(1.0e-5),
                });
            }
        } else {
            reals.push(re.abs().clamp(g_min, g_max));
        }
        i += 1;
    }
    // Pair up any real eigenvalues into critically damped pairs so we always keep exact count `m`.
    reals.sort_by(f64::total_cmp);
    for chunk in reals.chunks(2) {
        if pairs.len() >= m {
            break;
        }
        let g = if chunk.len() == 2 {
            (chunk[0] * chunk[1]).sqrt()
        } else {
            chunk[0]
        };
        pairs.push(SPlanePair {
            alpha: (0.9 * g).max(1.0e-5),
            beta: (0.435 * g).max(1.0e-5),
        });
    }
    while pairs.len() < m {
        let frac = ((pairs.len() as f64) + 0.5) / (m as f64);
        let fc = (20.0_f64.ln() + frac * (16_000.0_f64.ln() - 20.0_f64.ln())).exp();
        pairs.push(SPlanePair::from_fc_k(fc, 0.25, sample_rate_hz));
    }
    pairs.truncate(m);
    Some(pairs)
}

/// Computes all eigenvalues `[re, im]` of a small real `n x n` matrix (`n <= 64`) via Householder
/// upper-Hessenberg reduction followed by implicit Francis double-shift QR iterations.
#[must_use]
pub fn real_matrix_eigenvalues(mat: &[f64], n: usize) -> Vec<[f64; 2]> {
    if n == 0 || mat.len() < n * n {
        return Vec::new();
    }
    if n == 1 {
        return vec![[mat[0], 0.0]];
    }
    let mut h = mat[..n * n].to_vec();
    reduce_to_upper_hessenberg(&mut h, n);
    francis_qr_eigenvalues(&mut h, n)
}

fn reduce_to_upper_hessenberg(h: &mut [f64], n: usize) {
    if n <= 2 {
        return;
    }
    let mut v = vec![0.0_f64; n];
    for k in 0..(n - 2) {
        let mut scale = 0.0_f64;
        for i in (k + 1)..n {
            scale = scale.max(h[i * n + k].abs());
        }
        if scale <= 1.0e-30 {
            continue;
        }
        let mut sigma = 0.0_f64;
        for i in (k + 1)..n {
            let x = h[i * n + k] / scale;
            v[i] = x;
            sigma += x * x;
        }
        let norm = sigma.sqrt();
        let x0 = v[k + 1];
        let alpha = if x0 >= 0.0 { -norm } else { norm };
        v[k + 1] = x0 - alpha;
        let beta = 2.0 / (v[k + 1] * v[k + 1] + (sigma - x0 * x0)).max(1.0e-30);

        // Left multiply: H[k+1..n, k..n] -= beta * v * (v^T H)
        for j in k..n {
            let mut dot = 0.0_f64;
            for i in (k + 1)..n {
                dot += v[i] * h[i * n + j];
            }
            let t = beta * dot;
            for i in (k + 1)..n {
                h[i * n + j] -= t * v[i];
            }
        }
        // Right multiply: H[0..n, k+1..n] -= beta * (H v) * v^T
        for i in 0..n {
            let mut dot = 0.0_f64;
            for j in (k + 1)..n {
                dot += h[i * n + j] * v[j];
            }
            let t = beta * dot;
            for j in (k + 1)..n {
                h[i * n + j] -= t * v[j];
            }
        }
        for i in (k + 2)..n {
            h[i * n + k] = 0.0;
        }
    }
}

fn francis_qr_eigenvalues(h: &mut [f64], n: usize) -> Vec<[f64; 2]> {
    let mut eigs = Vec::with_capacity(n);
    let eps = 1.0e-13_f64;
    let mut hi = n;
    let mut iter = 0_usize;
    let max_iters = 60 * n.max(1);

    while hi > 0 {
        if hi == 1 {
            eigs.push([h[0], 0.0]);
            break;
        }
        // Check for deflation from the bottom.
        let mut lo = hi - 1;
        while lo > 0 {
            let s = h[(lo - 1) * n + (lo - 1)].abs() + h[lo * n + lo].abs();
            let thresh = eps * s.max(1.0e-15);
            if h[lo * n + (lo - 1)].abs() <= thresh {
                h[lo * n + (lo - 1)] = 0.0;
                break;
            }
            lo -= 1;
        }

        if lo == hi - 1 {
            eigs.push([h[(hi - 1) * n + (hi - 1)], 0.0]);
            hi -= 1;
            iter = 0;
            continue;
        }
        if lo == hi - 2 {
            let a = h[lo * n + lo];
            let b = h[lo * n + (lo + 1)];
            let c = h[(lo + 1) * n + lo];
            let d = h[(lo + 1) * n + (lo + 1)];
            let tr = 0.5 * (a + d);
            let half_diff = 0.5 * (a - d);
            let disc = half_diff * half_diff + b * c;
            if disc >= 0.0 {
                let s = disc.sqrt();
                eigs.push([tr + s, 0.0]);
                eigs.push([tr - s, 0.0]);
            } else {
                let s = (-disc).sqrt();
                eigs.push([tr, s]);
                eigs.push([tr, -s]);
            }
            hi -= 2;
            iter = 0;
            continue;
        }

        iter += 1;
        if iter > max_iters {
            // Fallback: emit remaining diagonal blocks.
            for k in 0..hi {
                eigs.push([h[k * n + k], 0.0]);
            }
            break;
        }

        // Wilkinson / exceptional double shift on bottom 2x2 block.
        let m1 = hi - 1;
        let m2 = hi - 2;
        let (s_tr, t_det) = if iter.is_multiple_of(15) {
            let w = h[m1 * n + m2].abs() + h[m2 * n + (m2 - 1)].abs();
            (1.5 * w, w * w)
        } else {
            let a = h[m2 * n + m2];
            let b = h[m2 * n + m1];
            let c = h[m1 * n + m2];
            let d = h[m1 * n + m1];
            (a + d, a * d - b * c)
        };

        // First column of M = H^2 - s*H + t*I at top of active block `lo..hi`.
        let h00 = h[lo * n + lo];
        let h01 = h[lo * n + (lo + 1)];
        let h10 = h[(lo + 1) * n + lo];
        let h11 = h[(lo + 1) * n + (lo + 1)];
        let h21 = h[(lo + 2) * n + (lo + 1)];
        let mut x = h00 * h00 + h01 * h10 - s_tr * h00 + t_det;
        let mut y = h10 * (h00 + h11 - s_tr);
        let mut z = h10 * h21;

        for k in lo..(hi - 1) {
            let is_2x2 = k == hi - 2;
            let nr = if is_2x2 { 2 } else { 3 };
            let scale = x.abs() + y.abs() + if is_2x2 { 0.0 } else { z.abs() };
            if scale <= 1.0e-30 {
                break;
            }
            let vx = x / scale;
            let vy = y / scale;
            let vz = if is_2x2 { 0.0 } else { z / scale };
            let norm = (vx * vx + vy * vy + vz * vz).sqrt();
            let alpha = if vx >= 0.0 { -norm } else { norm };
            let u0 = vx - alpha;
            let u1 = vy;
            let u2 = vz;
            let denom = u0 * u0 + u1 * u1 + u2 * u2;
            if denom <= 1.0e-30 {
                continue;
            }
            let beta = 2.0 / denom;

            // Left multiply H[k..k+nr, col_start..hi]
            let col_start = k.saturating_sub(1).max(lo);
            for j in col_start..hi {
                let mut dot = u0 * h[k * n + j] + u1 * h[(k + 1) * n + j];
                if nr == 3 {
                    dot += u2 * h[(k + 2) * n + j];
                }
                let f = beta * dot;
                h[k * n + j] -= f * u0;
                h[(k + 1) * n + j] -= f * u1;
                if nr == 3 {
                    h[(k + 2) * n + j] -= f * u2;
                }
            }
            // Right multiply H[lo..row_end, k..k+nr]
            let row_end = (k + nr + 1).min(hi);
            for i in lo..row_end {
                let mut dot = h[i * n + k] * u0 + h[i * n + (k + 1)] * u1;
                if nr == 3 {
                    dot += h[i * n + (k + 2)] * u2;
                }
                let f = beta * dot;
                h[i * n + k] -= f * u0;
                h[i * n + (k + 1)] -= f * u1;
                if nr == 3 {
                    h[i * n + (k + 2)] -= f * u2;
                }
            }

            if k + 2 < hi {
                x = h[(k + 1) * n + k];
                y = h[(k + 2) * n + k];
                z = if k + 3 < hi { h[(k + 3) * n + k] } else { 0.0 };
            }
        }
    }

    eigs
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::solver::vector_fit::erb_grid::build_erb_frequency_grid;

    #[test]
    fn test_francis_qr_eigenvalues_and_vf_pole_relocation() {
        // 4x4 block matrix with known complex eigenvalues -0.2 +- 1.5i and -0.5 +- 3.0i.
        let mat = [
            -0.2, 1.5, 0.3, -0.1, //
            -1.5, -0.2, 0.2, 0.4, //
            0.0, 0.0, -0.5, 3.0, //
            0.0, 0.0, -3.0, -0.5,
        ];
        let mut eigs = real_matrix_eigenvalues(&mat, 4);
        eigs.sort_by(|a, b| a[1].total_cmp(&b[1]));
        assert!((eigs[0][0] + 0.5).abs() < 1.0e-10 && (eigs[0][1] + 3.0).abs() < 1.0e-10);
        assert!((eigs[1][0] + 0.2).abs() < 1.0e-10 && (eigs[1][1] + 1.5).abs() < 1.0e-10);
        assert!((eigs[2][0] + 0.2).abs() < 1.0e-10 && (eigs[2][1] - 1.5).abs() < 1.0e-10);
        assert!((eigs[3][0] + 0.5).abs() < 1.0e-10 && (eigs[3][1] - 3.0).abs() < 1.0e-10);

        // Relocate poles onto a synthetic 2-resonance ZDF SVF response.
        let sr = 48_000.0;
        let freqs = build_erb_frequency_grid(sr, 512);
        let true_modes = [(320.0_f64, 0.12_f64, 0.9_f64), (2_400.0, 0.18, -0.75)];
        let mut h = vec![[1.0_f64, 0.0]; freqs.len()];
        for (i, &f) in freqs.iter().enumerate() {
            let om = (PI * f / sr).tan();
            for &(fc, k, amp) in &true_modes {
                let g = (PI * fc / sr).tan();
                let dr = g * g - om * om;
                let di = k * g * om;
                let inv = 1.0 / (dr * dr + di * di);
                // BP = j*g*om / (dr + j*di)
                h[i][0] += amp * (g * om * di) * inv;
                h[i][1] += amp * (g * om * dr) * inv;
            }
        }
        let weights = vec![1.0_f64; freqs.len()];
        let poles = relocate_poles_vector_fitting(&freqs, &h, &weights, sr, 4, 4);
        assert_eq!(poles.len(), 4);
        let fcs: Vec<f64> = poles.iter().map(|p| 2.0_f64.powf(p.log2_fc_hz)).collect();
        assert!(
            fcs.iter().any(|&fc| (fc - 320.0).abs() < 15.0),
            "missed 320 Hz mode: {fcs:?}"
        );
        assert!(
            fcs.iter().any(|&fc| (fc - 2_400.0).abs() < 80.0),
            "missed 2400 Hz mode: {fcs:?}"
        );

        // SIMO stereo pole relocation: mono delegation + short/zero-weight edge guards + asymmetric modes.
        let mono_poles =
            relocate_poles_vector_fitting_stereo(&freqs, &h, &h, &weights, &weights, sr, 4, 4);
        assert_eq!(mono_poles, poles);

        let short_poles = relocate_poles_vector_fitting_stereo(
            &[100.0, 1_000.0],
            &[[1.0, 0.0], [0.5, 0.1]],
            &[[0.8, -0.2], [0.3, -0.4]],
            &[1.0, 1.0],
            &[1.0, 1.0],
            sr,
            2,
            2,
        );
        assert_eq!(short_poles.len(), 2);

        let zero_w = vec![0.0_f64; freqs.len()];
        let inactive_poles = relocate_poles_vector_fitting_stereo(
            &freqs,
            &h,
            &vec![[0.5_f64, -0.2]; freqs.len()],
            &zero_w,
            &zero_w,
            sr,
            3,
            2,
        );
        assert_eq!(inactive_poles.len(), 3);
    }
}
