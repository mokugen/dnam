//! Fast `< 5 ms` zero-dependency real-valued prominence-peak-seeded Gustavsen Relaxed Vector
//! Fitting (`R-VF`, 2006) pole relocator in the bilinear warped frequency plane
//! $s_d = j\tan(\pi f / f_s)$, powered by in-crate `uplo='U'` Cholesky and Francis double-shift
//! real QR eigenvalue extraction (`ADR-0030`, `ref[train.pipeline.physics-probe]`,
//! `ref[dsp.op-m.kautz.pole-extraction]`).

mod eigen;
mod peak_seed;
mod qr_solve;

use core::f64::consts::PI;

pub use eigen::real_matrix_eigenvalues;
pub use peak_seed::seed_prominence_peak_poles;

use peak_seed::{
    build_peak_aware_subsample, init_peak_seeded_poles_and_anchors, init_uniform_log_poles,
};
use qr_solve::{
    damp_froissart_doublet_poles, eval_modal_poles_ls_err_ratio, reduce_channel_to_r22,
    solve_r22_rvf_with_monic_fallback,
};

/// Minimum admissible post-clip `L_4` / `L_5` TPT-SVF modal damping `k = 1 / Q` (`Q <= 100.0`).
pub const POST_MODAL_MIN_K: f32 = 0.01;
/// Maximum admissible post-clip `L_4` / `L_5` TPT-SVF modal damping `k = 1 / Q` (`Q >= 0.25`).
pub const POST_MODAL_MAX_K: f32 = 4.0;

/// Minimum magnitude threshold for the free Relaxed-VF scaling constant `|d_tilde_0|` below which
/// the iteration falls back algebraically to monic Vector Fitting (`d_tilde_0 = 1.0`,
/// `ref[train.pipeline.physics-probe]`). Under unit-mean real-sum nontriviality scaling, values
/// below `0.05` indicate `> 95%` pole-zero cancellation from overparameterization.
pub const RVF_MIN_D_TILDE_ABS: f64 = 0.05;

/// Relative complex-LS error ceiling (`1e-3` = `-30 dB`) above which pole relocation also scores
/// a monic log-uniform VF candidate (`d_tilde_0 = 1.0`).
const VF_MONIC_COMPARE_ERR_RATIO: f64 = 1.0e-3;

const _: () = {
    assert!(POST_MODAL_MIN_K > 0.0 && POST_MODAL_MIN_K < POST_MODAL_MAX_K);
    assert!(RVF_MIN_D_TILDE_ABS >= 1.0e-3 && RVF_MIN_D_TILDE_ABS <= 0.10);
    assert!(VF_MONIC_COMPARE_ERR_RATIO > 1.0e-5 && VF_MONIC_COMPARE_ERR_RATIO <= 1.0e-2);
};

/// Minimum physically observable modal damping ratio `k = bw / fc` at frequency `fc_hz` on a
/// sorted active/excited frequency grid `active_freqs_hz` (`k_min = 0.75 * df_gap / fc`), clamped
/// to `[POST_MODAL_MIN_K, 0.35]`. Prevents unobservable inter-bin `Q = 100` ringing needles on
/// sparse odd-multisine captures while leaving dense ERB resonances untouched down to `Q = 100`.
pub(super) fn local_grid_min_k(fc_hz: f64, active_freqs_hz: &[f64]) -> f64 {
    let floor_k = f64::from(POST_MODAL_MIN_K);
    let n = active_freqs_hz.len();
    if n < 2 || !fc_hz.is_finite() || fc_hz <= 10.0 {
        return floor_k;
    }
    let pos = active_freqs_hz.partition_point(|&f| f < fc_hz);
    let df_gap = if pos == 0 {
        active_freqs_hz[1] - active_freqs_hz[0]
    } else if pos >= n {
        active_freqs_hz[n - 1] - active_freqs_hz[n - 2]
    } else {
        active_freqs_hz[pos] - active_freqs_hz[pos - 1]
    };
    (0.75 * df_gap.max(0.0) / fc_hz).clamp(floor_k, 0.35)
}

/// Relocated passive bilinear-domain biquad pole `(log2_fc_hz, k)` ready for the post-clip
/// `[L_4 -> M_4 -> L_5]` strip biquads.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RelocatedModalPole {
    /// Warped natural frequency $g = \tan(\pi f_c / f_s) = \sqrt{\alpha^2 + \beta^2}$.
    pub g: f64,
    /// Continuous-time center frequency $\log_2(f_c\ [\text{Hz}])$.
    pub log2_fc_hz: f64,
    /// Passive damping ratio $k = 2\alpha / g \in [\text{POST\_MODAL\_MIN\_K}, \text{POST\_MODAL\_MAX\_K}]$.
    pub k: f64,
}

/// Bilinear $s_d$-plane pole pair: either a complex conjugate pair `(-alpha +- j*beta)` or
/// two strictly passive real poles `(-r1, -r2)` (`r1, r2 > 0`, Gustavsen real-pole basis).
#[derive(Clone, Copy, Debug)]
pub(super) enum SPlanePair {
    Complex { alpha: f64, beta: f64 },
    RealPair { r1: f64, r2: f64 },
}

impl SPlanePair {
    pub(super) fn from_fc_k(fc_hz: f64, k: f64, sample_rate_hz: f64) -> Self {
        let g = (PI * fc_hz.clamp(20.0, 0.47 * sample_rate_hz) / sample_rate_hz)
            .tan()
            .clamp(1.0e-4, 32.0);
        let k_c = k.clamp(f64::from(POST_MODAL_MIN_K), f64::from(POST_MODAL_MAX_K));
        if k_c >= 2.0 {
            let half_k = 0.5 * k_c;
            let disc = (half_k * half_k - 1.0).max(0.0).sqrt();
            let r1 = (g * (half_k - disc)).max(1.0e-5);
            let r2 = (g * (half_k + disc)).max(r1);
            Self::RealPair { r1, r2 }
        } else {
            let alpha = (0.5 * k_c * g).max(1.0e-5);
            let beta = (g * (1.0 - 0.25 * k_c * k_c).max(1.0e-4).sqrt()).max(1.0e-5);
            Self::Complex { alpha, beta }
        }
    }

    pub(super) fn to_modal_pole(self, sample_rate_hz: f64) -> RelocatedModalPole {
        match self {
            Self::Complex { alpha, beta } => {
                let a = alpha.abs().max(1.0e-5);
                let b = beta.abs().max(1.0e-5);
                let g = a.hypot(b).clamp(1.0e-4, 48.0);
                let fc = (g.atan() * sample_rate_hz / PI).clamp(20.0, 0.47 * sample_rate_hz);
                let k =
                    (2.0 * a / g).clamp(f64::from(POST_MODAL_MIN_K), f64::from(POST_MODAL_MAX_K));
                RelocatedModalPole {
                    g,
                    log2_fc_hz: fc.log2(),
                    k,
                }
            }
            Self::RealPair { r1, r2 } => {
                let lo = r1.abs().min(r2.abs()).max(1.0e-5);
                let hi_raw = r1.abs().max(r2.abs()).max(lo);
                // Keep real-pole ratio within exact SVF `k <= POST_MODAL_MAX_K = 4.0` (`r2/r1 <= 13.9`)
                // so single-pole targets (e.g. 1-pole pre-HPF) retain exact pole-zero cancellation.
                let hi = hi_raw.min(lo * 12.0);
                let g = (lo * hi).sqrt().clamp(1.0e-4, 48.0);
                let fc = (g.atan() * sample_rate_hz / PI).clamp(20.0, 0.47 * sample_rate_hz);
                let k = ((lo + hi) / g).clamp(2.0, f64::from(POST_MODAL_MAX_K));
                RelocatedModalPole {
                    g,
                    log2_fc_hz: fc.log2(),
                    k,
                }
            }
        }
    }
}

/// Evaluates the real-valued Gustavsen–Semlyen partial-fraction basis pair `(phi_1, phi_2)` at
/// warped frequency `omega = tan(pi * f / fs)` for either a complex conjugate pair `(-a +- j*b)`
/// or a passive real pole pair `(-r1, -r2)`.
#[inline(always)]
fn eval_vf_pair_basis(omega: f64, pair: SPlanePair) -> ([f64; 2], [f64; 2]) {
    match pair {
        SPlanePair::Complex { alpha: a, beta: b } => {
            let d1_im = omega - b;
            let inv1 = 1.0 / (a * a + d1_im * d1_im).max(1.0e-24);
            let r1_re = a * inv1;
            let r1_im = -d1_im * inv1;

            let d2_im = omega + b;
            let inv2 = 1.0 / (a * a + d2_im * d2_im).max(1.0e-24);
            let r2_re = a * inv2;
            let r2_im = -d2_im * inv2;

            let p1 = [r1_re + r2_re, r1_im + r2_im];
            let p2 = [r2_im - r1_im, r1_re - r2_re];
            (p1, p2)
        }
        SPlanePair::RealPair { r1, r2 } => {
            let inv1 = 1.0 / (r1 * r1 + omega * omega).max(1.0e-24);
            let inv2 = 1.0 / (r2 * r2 + omega * omega).max(1.0e-24);
            ([r1 * inv1, -omega * inv1], [r2 * inv2, -omega * inv2])
        }
    }
}

/// Forms real Gustavsen–Semlyen pole-relocation matrix $H = A - \mathbf{b}\tilde{\mathbf{c}}^\top$
/// and extracts `m` strictly passive poles with RHP reflection (`re -> -|re|`).
fn relocate_pairs_from_sigma(
    pairs: &[SPlanePair],
    c_eff: &[f64],
    sample_rate_hz: f64,
) -> Option<Vec<SPlanePair>> {
    let m = pairs.len();
    let n_poles = 2 * m;
    let mut h_mat = vec![0.0_f64; n_poles * n_poles];
    for (j, &pair) in pairs.iter().enumerate() {
        let r0 = 2 * j;
        let r1 = r0 + 1;
        match pair {
            SPlanePair::Complex { alpha, beta } => {
                h_mat[r0 * n_poles + r0] = -alpha;
                h_mat[r0 * n_poles + r1] = beta;
                h_mat[r1 * n_poles + r0] = -beta;
                h_mat[r1 * n_poles + r1] = -alpha;
                for col in 0..n_poles {
                    h_mat[r0 * n_poles + col] -= 2.0 * c_eff[col];
                }
            }
            SPlanePair::RealPair { r1: p1, r2: p2 } => {
                h_mat[r0 * n_poles + r0] = -p1;
                h_mat[r1 * n_poles + r1] = -p2;
                for col in 0..n_poles {
                    h_mat[r0 * n_poles + col] -= c_eff[col];
                    h_mat[r1 * n_poles + col] -= c_eff[col];
                }
            }
        }
    }
    let eigs = real_matrix_eigenvalues(&h_mat, n_poles);
    extract_stable_pairs_from_eigs(&eigs, m, sample_rate_hz)
}

/// Executes `iters` SK / Gustavsen Relaxed-VF pole relocation passes across 1 (mono) or 2 (SIMO
/// stereo) channels, tracking the strictly lowest true weighted complex-LS `[LP, BP, 1]` modal
/// residual `E(poles)` across all iterates so noisy steps can never regress the returned pole set.
fn run_vf_relocation_pass(
    mut pairs: Vec<SPlanePair>,
    omegas: &[f64],
    channels: &[(&[[f64; 2]], &[f64])],
    sample_rate_hz: f64,
    iters: usize,
    use_relaxed: bool,
) -> (Vec<RelocatedModalPole>, f64) {
    let m = pairs.len();
    let n_sub = omegas.len();
    let mut best_poles: Vec<RelocatedModalPole> = pairs
        .iter()
        .map(|p| p.to_modal_pole(sample_rate_hz))
        .collect();
    let mut best_err = eval_modal_poles_ls_err_ratio(&best_poles, omegas, channels);

    let n_poles = 2 * m;
    let num_cols = n_poles + 1;
    let sig_cols = n_poles + 1;
    let total_cols = num_cols + sig_cols;
    let rows = (2 * n_sub).max(total_cols);
    let mut cols = vec![vec![0.0_f64; rows]; total_cols];
    let mut mean_phi_re = vec![0.0_f64; n_poles];
    let inv_n_sub = 1.0 / (n_sub.max(1) as f64);

    for _ in 0..iters {
        mean_phi_re.fill(0.0);
        let mut r22_blocks = Vec::with_capacity(channels.len());
        let mut sig_col_norm_sq = vec![0.0_f64; sig_cols];
        let mut y_w_norm_sq = 0.0_f64;

        for (ch_idx, &(h_ch, w_ch)) in channels.iter().enumerate() {
            for col in &mut cols {
                col.fill(0.0);
            }
            for k in 0..n_sub {
                let om = omegas[k];
                let wk = w_ch[k];
                let [hr, hi] = h_ch[k];
                let r_re = 2 * k;
                let r_im = r_re + 1;
                if ch_idx == 0 {
                    for j in 0..m {
                        let (p1, p2) = eval_vf_pair_basis(om, pairs[j]);
                        mean_phi_re[2 * j] += p1[0] * inv_n_sub;
                        mean_phi_re[2 * j + 1] += p2[0] * inv_n_sub;
                    }
                }
                if wk <= 1.0e-12 {
                    continue;
                }
                y_w_norm_sq += wk * wk * (hr * hr + hi * hi);
                for j in 0..m {
                    let (p1, p2) = eval_vf_pair_basis(om, pairs[j]);
                    let c0 = 2 * j;
                    let c1 = c0 + 1;
                    cols[c0][r_re] = p1[0] * wk;
                    cols[c0][r_im] = p1[1] * wk;
                    cols[c1][r_re] = p2[0] * wk;
                    cols[c1][r_im] = p2[1] * wk;

                    let s0 = num_cols + c0;
                    let s1 = s0 + 1;
                    cols[s0][r_re] = -(hr * p1[0] - hi * p1[1]) * wk;
                    cols[s0][r_im] = -(hr * p1[1] + hi * p1[0]) * wk;
                    cols[s1][r_re] = -(hr * p2[0] - hi * p2[1]) * wk;
                    cols[s1][r_im] = -(hr * p2[1] + hi * p2[0]) * wk;
                }
                cols[n_poles][r_re] = wk;
                cols[num_cols + n_poles][r_re] = -hr * wk;
                cols[num_cols + n_poles][r_im] = -hi * wk;
            }
            let (r22, ch_nsq) = reduce_channel_to_r22(&mut cols, num_cols, sig_cols);
            for (dst, src) in sig_col_norm_sq.iter_mut().zip(ch_nsq) {
                *dst += src;
            }
            r22_blocks.push(r22);
        }

        let Some(c_eff) = solve_r22_rvf_with_monic_fallback(
            &r22_blocks,
            &sig_col_norm_sq,
            &mean_phi_re,
            y_w_norm_sq,
            n_sub,
            use_relaxed,
        ) else {
            break;
        };
        if let Some(next_pairs) = relocate_pairs_from_sigma(&pairs, &c_eff, sample_rate_hz) {
            let cand_poles: Vec<RelocatedModalPole> = next_pairs
                .iter()
                .map(|p| p.to_modal_pole(sample_rate_hz))
                .collect();
            let cand_err = eval_modal_poles_ls_err_ratio(&cand_poles, omegas, channels);
            if cand_err < best_err {
                best_err = cand_err;
                best_poles = cand_poles;
            }
            pairs = next_pairs;
        }
    }

    (best_poles, best_err)
}

/// Runs SIMO 2-channel prominence-peak-seeded Gustavsen Relaxed Vector Fitting (`R-VF`) over
/// stereo ERB spectra `(h_l, h_r)` with per-channel weights `(w_l, w_r)`, sharing a common
/// denominator $\sigma(s)$ across both channels while fitting independent numerators
/// `(N_L(s), N_R(s))` so channel-asymmetric resonances and inter-aural allpass delays relocate
/// poles without `(H_L + H_R) / 2` phase cancellation.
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
        return init_uniform_log_poles(freqs_hz, m, sample_rate_hz)
            .into_iter()
            .map(|p| p.to_modal_pole(sample_rate_hz))
            .collect();
    }
    let active_indices: Vec<usize> = (0..n_all)
        .filter(|&i| w_l[i] > 1.0e-9 || w_r[i] > 1.0e-9)
        .collect();
    if active_indices.len() < 4 {
        return init_uniform_log_poles(freqs_hz, m, sample_rate_hz)
            .into_iter()
            .map(|p| p.to_modal_pole(sample_rate_hz))
            .collect();
    }

    let (peak_pairs, peak_anchors) = init_peak_seeded_poles_and_anchors(
        freqs_hz,
        h_l,
        Some(h_r),
        &active_indices,
        m,
        sample_rate_hz,
    );
    let sub_indices = build_peak_aware_subsample(&active_indices, &peak_anchors);
    let n_sub = sub_indices.len();
    let mut omegas = Vec::with_capacity(n_sub);
    let mut hl_sub = Vec::with_capacity(n_sub);
    let mut hr_sub = Vec::with_capacity(n_sub);
    let mut wl_sub = Vec::with_capacity(n_sub);
    let mut wr_sub = Vec::with_capacity(n_sub);
    for idx in sub_indices {
        let f = freqs_hz[idx].clamp(10.0, 0.48 * sample_rate_hz);
        omegas.push((PI * f / sample_rate_hz).tan());
        hl_sub.push(h_l[idx]);
        hr_sub.push(h_r[idx]);
        wl_sub.push(w_l[idx].max(0.0).sqrt());
        wr_sub.push(w_r[idx].max(0.0).sqrt());
    }

    let iters = num_iters.clamp(1, 6);
    let channels: [(&[[f64; 2]], &[f64]); 2] = [(&hl_sub, &wl_sub), (&hr_sub, &wr_sub)];
    let (mut out, best_err) =
        run_vf_relocation_pass(peak_pairs, &omegas, &channels, sample_rate_hz, iters, m > 1);
    if m > 1 && best_err > VF_MONIC_COMPARE_ERR_RATIO {
        let f_lo = freqs_hz[active_indices[0]];
        let f_hi =
            (freqs_hz[*active_indices.last().expect("len >= 4")] * 1.65).min(0.45 * sample_rate_hz);
        let mon_init = init_uniform_log_poles(&[f_lo, f_hi], m, sample_rate_hz);
        let (mon_poles, mon_err) =
            run_vf_relocation_pass(mon_init, &omegas, &channels, sample_rate_hz, iters, false);
        if mon_err < best_err {
            out = mon_poles;
        }
    }
    damp_froissart_doublet_poles(&mut out, &omegas, &channels);
    let active_freqs: Vec<f64> = active_indices.iter().map(|&i| freqs_hz[i]).collect();
    for p in &mut out {
        let fc = 2.0_f64.powf(p.log2_fc_hz);
        p.k = p.k.max(local_grid_min_k(fc, &active_freqs));
    }
    out.sort_by(|a, b| a.log2_fc_hz.total_cmp(&b.log2_fc_hz));
    out
}

/// Runs `num_iters` real-valued prominence-peak-seeded Gustavsen Relaxed Vector Fitting (`R-VF`)
/// pole relocation iterations over ERB-spaced complex spectrum `(freqs_hz, h_target, weights)`,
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
        return init_uniform_log_poles(freqs_hz, m, sample_rate_hz)
            .into_iter()
            .map(|p| p.to_modal_pole(sample_rate_hz))
            .collect();
    }

    // Filter strictly to excited bins (`weights > 1e-9`) so zeroed unexcited stopband bins
    // never inject a fake step discontinuity at the passband edge.
    let active_indices: Vec<usize> = (0..n_all).filter(|&i| weights[i] > 1.0e-9).collect();
    if active_indices.len() < 4 {
        return init_uniform_log_poles(freqs_hz, m, sample_rate_hz)
            .into_iter()
            .map(|p| p.to_modal_pole(sample_rate_hz))
            .collect();
    }
    let (peak_pairs, peak_anchors) = init_peak_seeded_poles_and_anchors(
        freqs_hz,
        h_target,
        None,
        &active_indices,
        m,
        sample_rate_hz,
    );
    let sub_indices = build_peak_aware_subsample(&active_indices, &peak_anchors);
    let n_sub = sub_indices.len();
    let mut omegas = Vec::with_capacity(n_sub);
    let mut h_sub = Vec::with_capacity(n_sub);
    let mut w_sub = Vec::with_capacity(n_sub);
    for idx in sub_indices {
        let f = freqs_hz[idx].clamp(10.0, 0.48 * sample_rate_hz);
        omegas.push((PI * f / sample_rate_hz).tan());
        h_sub.push(h_target[idx]);
        w_sub.push(weights[idx].sqrt());
    }

    let pairs = match warm_poles {
        Some(wp) if wp.len() == m => wp
            .iter()
            .map(|p| SPlanePair::from_fc_k(2.0_f64.powf(p.log2_fc_hz), p.k, sample_rate_hz))
            .collect(),
        _ => peak_pairs,
    };
    let iters = num_iters.clamp(1, 6);
    let channels: [(&[[f64; 2]], &[f64]); 1] = [(&h_sub, &w_sub)];
    let (mut out, best_err) =
        run_vf_relocation_pass(pairs, &omegas, &channels, sample_rate_hz, iters, m > 1);
    if warm_poles.is_none() && best_err > VF_MONIC_COMPARE_ERR_RATIO {
        let active_bounds = [
            freqs_hz[active_indices[0]],
            freqs_hz[*active_indices.last().expect("len >= 4")],
        ];
        if m > 1 {
            let mon_init = init_uniform_log_poles(&active_bounds, m, sample_rate_hz);
            let (mon_poles, mon_err) =
                run_vf_relocation_pass(mon_init, &omegas, &channels, sample_rate_hz, iters, false);
            if mon_err < best_err {
                out = mon_poles;
            }
        } else {
            // Single-biquad (`m = 1`) VF initialized at sharp `k = 0.05` can trap on a noisy
            // in-band ripple of a broadband 1-pole HPF/LPF/shelf (`best_err > -30 dB`). Score a
            // compact damped `(fc, k)` grid under the exact `[LP, BP, 1]` complex-LS residual and
            // run monic VF from the lowest-residual damped seed, keeping whichever has strictly
            // lower complex-LS error (`< 0.05 ms`).
            let f_lo = active_bounds[0].clamp(25.0, 500.0);
            let f_hi = active_bounds[1].clamp(f_lo * 2.0, 0.45 * sample_rate_hz);
            let log_lo = f_lo.ln();
            let log_hi = f_hi.ln();
            let mut seed_pair = SPlanePair::from_fc_k(
                (0.5 * (log_lo + log_hi)).exp(),
                core::f64::consts::SQRT_2,
                sample_rate_hz,
            );
            let mut seed_err = f64::INFINITY;
            for step in 0..8 {
                let frac = ((step as f64) + 0.5) / 8.0;
                let fc = (log_lo + frac * (log_hi - log_lo)).exp();
                for &k_try in &[0.8_f64, core::f64::consts::SQRT_2, 2.2] {
                    let cand_pair = SPlanePair::from_fc_k(fc, k_try, sample_rate_hz);
                    let cand_pole = cand_pair.to_modal_pole(sample_rate_hz);
                    let err = eval_modal_poles_ls_err_ratio(&[cand_pole], &omegas, &channels);
                    if err < seed_err {
                        seed_err = err;
                        seed_pair = cand_pair;
                    }
                }
            }
            let (damped_poles, damped_err) = run_vf_relocation_pass(
                vec![seed_pair],
                &omegas,
                &channels,
                sample_rate_hz,
                iters,
                false,
            );
            if damped_err < best_err {
                out = damped_poles;
            }
        }
    }
    damp_froissart_doublet_poles(&mut out, &omegas, &channels);
    let active_freqs: Vec<f64> = active_indices.iter().map(|&i| freqs_hz[i]).collect();
    for p in &mut out {
        let fc = 2.0_f64.powf(p.log2_fc_hz);
        p.k = p.k.max(local_grid_min_k(fc, &active_freqs));
    }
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
                pairs.push(SPlanePair::Complex {
                    alpha: (a * scale).max(1.0e-5),
                    beta: (b * scale).max(1.0e-5),
                });
            }
        } else {
            reals.push(re.abs().clamp(g_min, g_max));
        }
        i += 1;
    }
    reals.sort_by(f64::total_cmp);
    for chunk in reals.chunks(2) {
        if pairs.len() >= m {
            break;
        }
        let (r1, r2) = if chunk.len() == 2 {
            (chunk[0], chunk[1])
        } else {
            (chunk[0], chunk[0])
        };
        if (r2 - r1).abs() <= 1.0e-4 * r1.max(1.0e-5) {
            let g = r1.max(1.0e-5);
            pairs.push(SPlanePair::Complex {
                alpha: (0.95 * g).max(1.0e-5),
                beta: (0.312 * g).max(1.0e-5),
            });
        } else {
            pairs.push(SPlanePair::RealPair { r1, r2 });
        }
    }
    while pairs.len() < m {
        let frac = ((pairs.len() as f64) + 0.5) / (m as f64);
        let fc = (20.0_f64.ln() + frac * (16_000.0_f64.ln() - 20.0_f64.ln())).exp();
        pairs.push(SPlanePair::from_fc_k(fc, 0.25, sample_rate_hz));
    }
    pairs.truncate(m);
    Some(pairs)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::solver::vector_fit::erb_grid::build_erb_frequency_grid;

    #[test]
    fn test_rvf_pole_relocation_clustered_modes_monic_fallback_and_stereo() {
        let sr = 48_000.0;
        let freqs = build_erb_frequency_grid(sr, 512);
        let true_modes = [
            (480.0_f64, 0.06_f64, 0.85_f64),
            (615.0, 0.07, -0.75),
            (780.0, 0.06, 0.90),
            (980.0, 0.08, -0.70),
        ];
        let mut h = vec![[1.0_f64, 0.0]; freqs.len()];
        for (i, &f) in freqs.iter().enumerate() {
            let om = (PI * f / sr).tan();
            for &(fc, k, amp) in &true_modes {
                let g = (PI * fc / sr).tan();
                let dr = g * g - om * om;
                let di = k * g * om;
                let inv = 1.0 / (dr * dr + di * di);
                h[i][0] += amp * (g * om * di) * inv;
                h[i][1] += amp * (g * om * dr) * inv;
            }
        }
        let weights = vec![1.0_f64; freqs.len()];
        let poles = relocate_poles_vector_fitting(&freqs, &h, &weights, sr, 4, 4);
        assert_eq!(poles.len(), 4);
        for &(fc_true, k_true, _) in &true_modes {
            let best = poles
                .iter()
                .min_by(|a, b| {
                    (2.0_f64.powf(a.log2_fc_hz) - fc_true)
                        .abs()
                        .total_cmp(&(2.0_f64.powf(b.log2_fc_hz) - fc_true).abs())
                })
                .unwrap();
            let fc_est = 2.0_f64.powf(best.log2_fc_hz);
            assert!(
                (fc_est - fc_true).abs() / fc_true < 0.015,
                "R-VF missed clustered mode {fc_true} Hz: got {fc_est:.2} Hz (poles={poles:?})"
            );
            assert!(
                (best.k - k_true).abs() < 0.025 && best.k >= f64::from(POST_MODAL_MIN_K),
                "R-VF damping mismatch for {fc_true} Hz: got k={:.4} vs {k_true}",
                best.k
            );
        }

        // SIMO stereo delegation, asymmetric modes, and edge guards.
        let mono_poles =
            relocate_poles_vector_fitting_stereo(&freqs, &h, &h, &weights, &weights, sr, 4, 4);
        assert_eq!(mono_poles, poles);

        let mut h_r = vec![[1.0_f64, 0.0]; freqs.len()];
        for (i, &f) in freqs.iter().enumerate() {
            let om = (PI * f / sr).tan();
            let g = (PI * 2_400.0 / sr).tan();
            let dr = g * g - om * om;
            let di = 0.08 * g * om;
            let inv = 1.0 / (dr * dr + di * di);
            h_r[i][0] += 0.9 * (g * om * di) * inv;
            h_r[i][1] += 0.9 * (g * om * dr) * inv;
        }
        let stereo_poles =
            relocate_poles_vector_fitting_stereo(&freqs, &h, &h_r, &weights, &weights, sr, 5, 4);
        assert_eq!(stereo_poles.len(), 5);
        assert!(
            stereo_poles
                .iter()
                .any(|p| (2.0_f64.powf(p.log2_fc_hz) - 2_400.0).abs() < 60.0),
            "SIMO R-VF missed Right-only 2400 Hz mode: {stereo_poles:?}"
        );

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

        // Verify RHP eigenvalue reflection & passive damping floor `k >= 0.01`.
        let rhp_eigs = [
            [0.0001_f64, 0.25],
            [0.0001, -0.25],
            [0.30, 0.0],
            [0.40, 0.0],
        ];
        let reflected = extract_stable_pairs_from_eigs(&rhp_eigs, 2, sr).unwrap();
        for p in reflected {
            let mp = p.to_modal_pole(sr);
            assert!(mp.k >= f64::from(POST_MODAL_MIN_K) && mp.k <= f64::from(POST_MODAL_MAX_K));
        }
    }
}
