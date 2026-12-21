//! Matrix-free `J_E in R^{144 x D_free}` (`<= 260 KiB`) spectral-band Jacobian assembly,
//! `2D-RBA` Gauss–Newton curvature weights, `G_ERB` Gram contraction, and deterministic
//! incoherent zero-readout symmetry breaking for perceptual `GNvpro` (`ADR-0030`,
//! `ref[train.pipeline.nested-varpro-schur]`).

use crate::losses::fft::{PairedFftWorkspace, paired_real_forward_unwindowed};
use crate::losses::noise_floor::snr_weight;
use crate::perceptual::erblet::{ErbletStereoOutputs, MinPhaseErbletBank, N_ERB_BANDS};
use crate::perceptual::loss::UattLossWeights;
use crate::perceptual::loss::cache::UattLossCache;
use crate::perceptual::rba::{N_ZONES, RBA_CELLS};
use crate::wide_gram::{uplo_u_index, uplo_u_packed_len};

use super::super::super::basis::SonaV5BasisMatrix;

/// Precomputed one-sided global FFT spectra for all `D_free` unlocked basis columns, enabling
/// zero-strip-pass, matrix-free `J_E` construction over each band's `k_start..k_end` support bins.
pub(super) struct FreeBasisSpectra {
    pub(super) free_dim: usize,
    half: usize,
    spec_l_re: Vec<f64>,
    spec_l_im: Vec<f64>,
    spec_r_re: Vec<f64>,
    spec_r_im: Vec<f64>,
    is_mono_shared: bool,
}

impl FreeBasisSpectra {
    pub(super) fn build(
        psi: &SonaV5BasisMatrix,
        bank: &MinPhaseErbletBank,
        warmup: usize,
        start_col: usize,
        stereo_out: bool,
        is_mono_shared: bool,
    ) -> Self {
        let free_dim = psi.dim.saturating_sub(start_col);
        let sig_len = bank.sig_len;
        let half = bank.n_fft / 2 + 1;
        let single_spec = !stereo_out || is_mono_shared;
        let mut spec_l_re = vec![0.0_f64; free_dim * half];
        let mut spec_l_im = vec![0.0_f64; free_dim * half];
        let mut spec_r_re = if single_spec {
            Vec::new()
        } else {
            vec![0.0_f64; free_dim * half]
        };
        let mut spec_r_im = if single_spec {
            Vec::new()
        } else {
            vec![0.0_f64; free_dim * half]
        };
        let mut ws = PairedFftWorkspace::new(bank.n_fft);

        if !stereo_out && !is_mono_shared {
            // `2 -> 1` stereo-input / mono-output: mono update couples `0.5 * (col_l + col_r)`.
            let mut m0 = vec![0.0_f64; sig_len];
            let mut m1 = vec![0.0_f64; sig_len];
            let mut j = 0_usize;
            while j + 2 <= free_dim {
                let cl0 = &psi.col_l(start_col + j)[warmup..warmup + sig_len];
                let cr0 = &psi.col_r(start_col + j)[warmup..warmup + sig_len];
                let cl1 = &psi.col_l(start_col + j + 1)[warmup..warmup + sig_len];
                let cr1 = &psi.col_r(start_col + j + 1)[warmup..warmup + sig_len];
                for i in 0..sig_len {
                    m0[i] = 0.5 * (cl0[i] + cr0[i]);
                    m1[i] = 0.5 * (cl1[i] + cr1[i]);
                }
                let (l0_re, l1_re) = spec_l_re.split_at_mut((j + 1) * half);
                let (l0_im, l1_im) = spec_l_im.split_at_mut((j + 1) * half);
                paired_real_forward_unwindowed(
                    &bank.plan_global,
                    &m0,
                    Some(&m1),
                    &mut ws,
                    (
                        &mut l0_re[j * half..(j + 1) * half],
                        &mut l0_im[j * half..(j + 1) * half],
                    ),
                    Some((&mut l1_re[..half], &mut l1_im[..half])),
                );
                j += 2;
            }
            if j < free_dim {
                let cl0 = &psi.col_l(start_col + j)[warmup..warmup + sig_len];
                let cr0 = &psi.col_r(start_col + j)[warmup..warmup + sig_len];
                for i in 0..sig_len {
                    m0[i] = 0.5 * (cl0[i] + cr0[i]);
                }
                paired_real_forward_unwindowed(
                    &bank.plan_global,
                    &m0,
                    None,
                    &mut ws,
                    (
                        &mut spec_l_re[j * half..(j + 1) * half],
                        &mut spec_l_im[j * half..(j + 1) * half],
                    ),
                    None,
                );
            }
        } else if single_spec {
            let mut j = 0_usize;
            while j + 2 <= free_dim {
                let c0 = &psi.col_l(start_col + j)[warmup..warmup + sig_len];
                let c1 = &psi.col_l(start_col + j + 1)[warmup..warmup + sig_len];
                let (l0_re, l1_re) = spec_l_re.split_at_mut((j + 1) * half);
                let (l0_im, l1_im) = spec_l_im.split_at_mut((j + 1) * half);
                paired_real_forward_unwindowed(
                    &bank.plan_global,
                    c0,
                    Some(c1),
                    &mut ws,
                    (
                        &mut l0_re[j * half..(j + 1) * half],
                        &mut l0_im[j * half..(j + 1) * half],
                    ),
                    Some((&mut l1_re[..half], &mut l1_im[..half])),
                );
                j += 2;
            }
            if j < free_dim {
                let c0 = &psi.col_l(start_col + j)[warmup..warmup + sig_len];
                paired_real_forward_unwindowed(
                    &bank.plan_global,
                    c0,
                    None,
                    &mut ws,
                    (
                        &mut spec_l_re[j * half..(j + 1) * half],
                        &mut spec_l_im[j * half..(j + 1) * half],
                    ),
                    None,
                );
            }
        } else {
            for j in 0..free_dim {
                let cl = &psi.col_l(start_col + j)[warmup..warmup + sig_len];
                let cr = &psi.col_r(start_col + j)[warmup..warmup + sig_len];
                paired_real_forward_unwindowed(
                    &bank.plan_global,
                    cl,
                    Some(cr),
                    &mut ws,
                    (
                        &mut spec_l_re[j * half..(j + 1) * half],
                        &mut spec_l_im[j * half..(j + 1) * half],
                    ),
                    Some((
                        &mut spec_r_re[j * half..(j + 1) * half],
                        &mut spec_r_im[j * half..(j + 1) * half],
                    )),
                );
            }
        }

        Self {
            free_dim,
            half,
            spec_l_re,
            spec_l_im,
            spec_r_re,
            spec_r_im,
            is_mono_shared: single_spec,
        }
    }

    #[inline]
    pub(super) fn col_spec(&self, ch: usize, j: usize) -> (&[f64], &[f64]) {
        let off = j * self.half;
        if self.is_mono_shared || ch == 0 {
            (
                &self.spec_l_re[off..off + self.half],
                &self.spec_l_im[off..off + self.half],
            )
        } else {
            (
                &self.spec_r_re[off..off + self.half],
                &self.spec_r_im[off..off + self.half],
            )
        }
    }
}

/// Matrix-free assembly of the `144 x D_free` log-energy Jacobian
/// `J_E[b*4 + z, j] = d ln(E_{b,z} + n_{b,z}) / d alpha_{ch, j}` using `144` short `m_time`-point
/// FFTs of zone-masked `z_b^(k)` multiplied by `G_b^*` and dotted strictly over band `b`'s `k_len`
/// support bins (`<= 260 KiB`, zero dense `C_{b,z}` matrices).
#[allow(clippy::too_many_arguments)]
pub(super) fn assemble_matrix_free_je(
    bank: &MinPhaseErbletBank,
    cache: &UattLossCache,
    erblet_out: &ErbletStereoOutputs,
    spectra: &FreeBasisSpectra,
    ch: usize,
    stereo_out: bool,
    masked_local_col: Option<usize>,
    je_out: &mut [f64],
) {
    let free_dim = spectra.free_dim;
    je_out.fill(0.0);
    let nb = bank.bands.len().min(N_ERB_BANDS);
    let inv_n = 1.0 / (bank.n_fft as f64);
    let ch_factor = if stereo_out { 1.0 } else { 2.0 };

    let max_m = bank.bands.iter().map(|b| b.m_time).max().unwrap_or(64);
    let mut u_re = vec![0.0_f64; max_m];
    let mut u_im = vec![0.0_f64; max_m];
    let mut q_re = Vec::new();
    let mut q_im = Vec::new();

    for b_idx in 0..nb {
        let b = &bank.bands[b_idx];
        let mp = b.m_phys;
        let m_time = b.m_time;
        let plan = bank.band_plan(b_idx);
        let f_zones = &cache.band_frame_zone[b_idx];
        let (mlr, mli) = (&erblet_out.bands_l_re[b_idx], &erblet_out.bands_l_im[b_idx]);
        let (mrr, mri) = (&erblet_out.bands_r_re[b_idx], &erblet_out.bands_r_im[b_idx]);
        let (z_re, z_im) = if ch == 0 || !stereo_out {
            (mlr, mli)
        } else {
            (mrr, mri)
        };

        let mut e_m_sum = [0.0_f64; N_ZONES];
        for m in 0..mp {
            let z = f_zones[m];
            let pm = 0.5 * (mlr[m] * mlr[m] + mli[m] * mli[m] + mrr[m] * mrr[m] + mri[m] * mri[m]);
            e_m_sum[z] += pm;
        }

        let s_b = (2.0 * (m_time as f64) * inv_n).sqrt();
        let inv_m_scale = s_b / (m_time as f64);
        q_re.resize(b.k_len, 0.0);
        q_im.resize(b.k_len, 0.0);

        for z in 0..N_ZONES {
            let cell = b_idx * N_ZONES + z;
            let cnt = cache.cell_counts[cell];
            if cnt <= 0.0 {
                continue;
            }
            let em = e_m_sum[z] / cnt;
            let nf = cache.cell_noise_e[cell];
            let denom = (em + nf).max(1.0e-24);

            u_re[..m_time].fill(0.0);
            u_im[..m_time].fill(0.0);
            let mut any_nz = false;
            for m in 0..mp {
                if f_zones[m] == z {
                    u_re[m] = z_re[m];
                    u_im[m] = z_im[m];
                    any_nz |= z_re[m] != 0.0 || z_im[m] != 0.0;
                }
            }
            if !any_nz {
                continue;
            }
            plan.fft_in_place(&mut u_re[..m_time], &mut u_im[..m_time]);

            let cell_scale = ch_factor * inv_m_scale / (cnt * denom);
            for i in 0..b.k_len {
                let ur = u_re[i];
                let ui = u_im[i];
                let gr = b.g_re[i];
                let gi = b.g_im[i];
                q_re[i] = (ur * gr + ui * gi) * cell_scale;
                q_im[i] = (ui * gr - ur * gi) * cell_scale;
            }

            let row_off = cell * free_dim;
            for j in 0..free_dim {
                if masked_local_col == Some(j) {
                    continue;
                }
                let (pr, pi) = spectra.col_spec(ch, j);
                let pr_s = &pr[b.k_start..b.k_start + b.k_len];
                let pi_s = &pi[b.k_start..b.k_start + b.k_len];
                let mut dot = 0.0_f64;
                for i in 0..b.k_len {
                    dot += q_re[i] * pr_s[i] + q_im[i] * pi_s[i];
                }
                je_out[row_off + j] = dot;
            }
        }
    }
}

/// Computes per-cell non-negative Gauss–Newton curvature weights `W_RBA[c] >= 0` matching the
/// active `w_ltas_erb` and `w_rba` terms of `UattLossWeights`.
pub(super) fn compute_rba_gn_cell_weights(
    cache: &UattLossCache,
    rba_weights: &[f64; RBA_CELLS],
    weights: &UattLossWeights,
) -> [f64; RBA_CELLS] {
    let nb = cache.bands.len().min(N_ERB_BANDS);
    let mut cell_w = [0.0_f64; RBA_CELLS];
    for b_idx in 0..nb {
        let w_snr = cache.bands[b_idx].w_snr;
        for z in 0..N_ZONES {
            let c = b_idx * N_ZONES + z;
            if cache.cell_counts[c] > 0.0 {
                cell_w[c] = w_snr * snr_weight(cache.cell_target_e[c], cache.cell_noise_e[c]);
            }
        }
    }
    let w_sum: f64 = cell_w.iter().sum();
    let inv_w = if w_sum > 1.0e-12 { 1.0 / w_sum } else { 0.0 };
    let mut out = [0.0_f64; RBA_CELLS];
    for c in 0..RBA_CELLS {
        if cache.cell_counts[c] <= 0.0 {
            continue;
        }
        let w_ltas_c = weights.w_ltas_erb.max(0.0) * inv_w * cell_w[c];
        let w_rba_c = weights.w_rba.max(0.0) * rba_weights[c].max(0.0);
        out[c] = 2.0 * (w_ltas_c + w_rba_c);
    }
    out
}

/// Builds the unscaled ERB-whitened `uplo='U'` Gram `G_ERB` on unlocked free columns for channel `ch`.
pub(super) fn build_free_erb_gram_uplo_u(
    psi_w: &SonaV5BasisMatrix,
    start_col: usize,
    free_dim: usize,
    warmup: usize,
    ch: usize,
    stereo_out: bool,
    masked_local_col: Option<usize>,
) -> Vec<f64> {
    let n = psi_w.num_frames;
    let w_start = warmup.min(n);
    let avg_mono = !stereo_out && !psi_w.mono_4lane && psi_w.cols_l != psi_w.cols_r;
    let mut gram = vec![0.0_f64; uplo_u_packed_len(free_dim)];
    if avg_mono {
        let len = n - w_start;
        let mut mono_cols = vec![0.0_f64; free_dim * len];
        for c in 0..free_dim {
            if masked_local_col == Some(c) {
                continue;
            }
            let cl = &psi_w.cols_l[(start_col + c) * n + w_start..(start_col + c) * n + n];
            let cr = &psi_w.cols_r[(start_col + c) * n + w_start..(start_col + c) * n + n];
            let dst = &mut mono_cols[c * len..(c + 1) * len];
            for i in 0..len {
                dst[i] = 0.5 * (cl[i] + cr[i]);
            }
        }
        for c in 0..free_dim {
            if masked_local_col == Some(c) {
                continue;
            }
            let col_c = &mono_cols[c * len..(c + 1) * len];
            let col_off = uplo_u_index(0, c);
            for r in 0..=c {
                if masked_local_col == Some(r) {
                    continue;
                }
                let col_r = &mono_cols[r * len..(r + 1) * len];
                let mut sum = 0.0_f64;
                for (&a, &b) in col_r.iter().zip(col_c) {
                    sum += a * b;
                }
                gram[col_off + r] = sum;
            }
        }
        return gram;
    }

    let cols = if ch == 0 || !stereo_out || psi_w.mono_4lane {
        &psi_w.cols_l
    } else {
        &psi_w.cols_r
    };
    for c in 0..free_dim {
        if masked_local_col == Some(c) {
            continue;
        }
        let col_c = &cols[(start_col + c) * n + w_start..(start_col + c) * n + n];
        let col_off = uplo_u_index(0, c);
        for r in 0..=c {
            if masked_local_col == Some(r) {
                continue;
            }
            let col_r = &cols[(start_col + r) * n + w_start..(start_col + r) * n + n];
            let mut sum = 0.0_f64;
            for (&a, &b) in col_r.iter().zip(col_c) {
                sum += a * b;
            }
            gram[col_off + r] = sum;
        }
    }
    gram
}

/// Deterministic max-band-correlation column symmetry breaker for incoherent `Lite` targets when
/// `alpha^(0) == 0`: selects `j* = argmax_j <p_j, p_tgt> / sqrt(||p_j||_2^2 + eps)` and scales
/// `alpha_{j*} = sqrt(E_tgt / E(psi_{j*}))`.
#[allow(clippy::too_many_arguments)]
pub(super) fn break_incoherent_zero_symmetry(
    psi: &SonaV5BasisMatrix,
    bank: &MinPhaseErbletBank,
    cache: &UattLossCache,
    spectra: &FreeBasisSpectra,
    start_col: usize,
    warmup: usize,
    ch: usize,
    stereo_out: bool,
    masked_local_col: Option<usize>,
) -> Option<(usize, f64)> {
    let free_dim = spectra.free_dim;
    let nb = bank.bands.len().min(N_ERB_BANDS);
    let sig_len = bank.sig_len;
    let e_tgt: f64 = cache.erb_pow_tgt[..nb].iter().sum::<f64>();
    if e_tgt <= 1.0e-18 || free_dim == 0 {
        return None;
    }

    let mut best_j = None;
    let mut best_corr = -1.0_f64;
    let mut best_col_e = 0.0_f64;

    for j in 0..free_dim {
        if masked_local_col == Some(j) {
            continue;
        }
        let col_e_time: f64 = if !stereo_out && !psi.mono_4lane {
            let cl = &psi.col_l(start_col + j)[warmup..warmup + sig_len];
            let cr = &psi.col_r(start_col + j)[warmup..warmup + sig_len];
            cl.iter()
                .zip(cr)
                .map(|(&a, &b)| {
                    let m = 0.5 * (a + b);
                    m * m
                })
                .sum()
        } else {
            let col = if ch == 0 || psi.mono_4lane {
                &psi.col_l(start_col + j)[warmup..warmup + sig_len]
            } else {
                &psi.col_r(start_col + j)[warmup..warmup + sig_len]
            };
            col.iter().map(|&v| v * v).sum()
        };
        if !col_e_time.is_finite() || col_e_time <= 1.0e-18 {
            continue;
        }
        let (pr, pi) = spectra.col_spec(ch, j);
        let mut num = 0.0_f64;
        let mut den_sq = 0.0_f64;
        for b_idx in 0..nb {
            let b = &bank.bands[b_idx];
            let mut pb = 0.0_f64;
            for i in 0..b.k_len {
                let k = b.k_start + i;
                let g2 = b.g_re[i] * b.g_re[i] + b.g_im[i] * b.g_im[i];
                let p2 = pr[k] * pr[k] + pi[k] * pi[k];
                pb += g2 * p2;
            }
            num += pb * cache.erb_pow_tgt[b_idx];
            den_sq += pb * pb;
        }
        let corr = num / (den_sq.sqrt() + 1.0e-24);
        if corr.is_finite() && corr > best_corr {
            best_corr = corr;
            best_j = Some(j);
            best_col_e = col_e_time;
        }
    }

    let j_star = best_j?;
    let tgt_e_time = (cache.active_rms_sq * (sig_len as f64)).max(1.0e-12);
    let alpha = (tgt_e_time / best_col_e.max(1.0e-18))
        .sqrt()
        .clamp(1.0e-3, 8.0);
    Some((j_star, alpha))
}

#[cfg(test)]
mod tests {
    use core::f64::consts::TAU;

    use dnam_vm::Tier;
    use dnam_vm::bin::DNBN_FLAG_SINGLE_INPUT;

    use crate::perceptual::loss::{UattLossConfig, UattLossEvaluator, build_dry_guide_signal};
    use crate::solver::booster::set_strip_unity_passthrough;
    use crate::solver::eval::SonaV5EvalConfig;
    use crate::solver::model::SonaV5ModelF64;
    use crate::solver::varpro::{extract_v5_basis_matrix_1x, filter_basis_by_t_reflections};

    use super::*;

    #[test]
    fn test_matrix_free_je_matches_direct_central_fd_below_1e6() {
        let sr = 48_000.0;
        let n = 1_024_usize;
        let warmup = 64_usize;
        let dry: Vec<f64> = (0..n)
            .map(|i| {
                let t = (i as f64) / sr;
                let env = if i < n / 2 { 0.35 } else { 0.90 };
                env * (0.45 * (TAU * 220.0 * t).sin()
                    + 0.30 * (TAU * 910.0 * t).cos()
                    + 0.22 * (TAU * 2_850.0 * t).sin())
            })
            .collect();
        let target: Vec<f64> = dry.iter().map(|&x| (2.2 * x).tanh() * 0.72).collect();
        let dry_guide = build_dry_guide_signal(&dry, &dry, true);

        let mut model = SonaV5ModelF64::new(sr);
        model.oversample_factor = 1;
        model.header_flags = DNBN_FLAG_SINGLE_INPUT;
        set_strip_unity_passthrough(&mut model.strips[0]);
        model.strips[0].stages_s[0].drive = [2.0, 2.2, 1.8, 2.4];
        model.strips[0].stages_s[0].lin_mix = [0.15; 4];

        let eval_cfg = SonaV5EvalConfig {
            tier: Tier::Lite,
            sample_rate_hz: sr,
            oversample_factor: 1,
            allow_mono_4lane: true,
            ..SonaV5EvalConfig::default()
        };
        let phi = extract_v5_basis_matrix_1x(&model, &dry, &dry, &eval_cfg).unwrap();
        let psi = filter_basis_by_t_reflections(&phi, &model, &eval_cfg);
        let mut loss_eval = UattLossEvaluator::new(
            &dry_guide,
            &target,
            &target,
            UattLossConfig {
                sample_rate_hz: sr,
                warmup,
                is_stereo: false,
                ..UattLossConfig::default()
            },
        )
        .unwrap();
        let weights = UattLossWeights {
            w_ltas_erb: 1.0,
            w_rba: 0.5,
            ..UattLossWeights::zero()
        };

        let mut w_probe = vec![0.0_f64; psi.dim];
        w_probe[16] = 0.42;
        w_probe[20] = -0.25;
        let (y0, _) = psi.contract_weights(&w_probe, &w_probe);
        let _ = loss_eval
            .eval_and_adjoint(&y0, &y0, &weights, None, None)
            .unwrap();
        let spectra = FreeBasisSpectra::build(&psi, loss_eval.bank(), warmup, 0, false, true);
        let mut je = vec![0.0_f64; RBA_CELLS * psi.dim];
        assemble_matrix_free_je(
            loss_eval.bank(),
            loss_eval.cache(),
            loss_eval.last_erblet_out(),
            &spectra,
            0,
            false,
            None,
            &mut je,
        );

        let cell_log_e = |loss_ev: &UattLossEvaluator, b_idx: usize, z: usize| -> f64 {
            let b = &loss_ev.bank().bands[b_idx];
            let fz = &loss_ev.cache().band_frame_zone[b_idx];
            let out = loss_ev.last_erblet_out();
            let mut sum = 0.0_f64;
            for m in 0..b.m_phys {
                if fz[m] == z {
                    let re = out.bands_l_re[b_idx][m];
                    let im = out.bands_l_im[b_idx][m];
                    sum += re * re + im * im;
                }
            }
            let c = b_idx * N_ZONES + z;
            (sum / loss_ev.cache().cell_counts[c] + loss_ev.cache().cell_noise_e[c]).ln()
        };
        let eps = 1.0e-6_f64;
        let test_col = 16_usize;
        let mut wp = w_probe.clone();
        let mut wm = w_probe;
        wp[test_col] += eps;
        wm[test_col] -= eps;
        let (yp, _) = psi.contract_weights(&wp, &wp);
        let (ym, _) = psi.contract_weights(&wm, &wm);
        let mut lp_map = [0.0_f64; RBA_CELLS];
        let mut lm_map = [0.0_f64; RBA_CELLS];
        let _ = loss_eval
            .eval_and_adjoint(&yp, &yp, &weights, None, None)
            .unwrap();
        for b_idx in 0..loss_eval.bank().bands.len() {
            for z in 0..N_ZONES {
                let c = b_idx * N_ZONES + z;
                if loss_eval.cache().cell_counts[c] > 0.0 {
                    lp_map[c] = cell_log_e(&loss_eval, b_idx, z);
                }
            }
        }
        let _ = loss_eval
            .eval_and_adjoint(&ym, &ym, &weights, None, None)
            .unwrap();
        for b_idx in 0..loss_eval.bank().bands.len() {
            for z in 0..N_ZONES {
                let c = b_idx * N_ZONES + z;
                if loss_eval.cache().cell_counts[c] > 0.0 {
                    lm_map[c] = cell_log_e(&loss_eval, b_idx, z);
                }
            }
        }
        let mut max_je_err = 0.0_f64;
        for c in 0..RBA_CELLS {
            if loss_eval.cache().cell_counts[c] > 0.0 {
                let fd = (lp_map[c] - lm_map[c]) / (2.0 * eps);
                let ana = je[c * psi.dim + test_col];
                let rel = (ana - fd).abs() / ana.abs().max(fd.abs()).max(1.0e-3);
                max_je_err = max_je_err.max(rel);
            }
        }
        assert!(
            max_je_err < 1.0e-6,
            "matrix-free J_E must match central FD to < 1e-6, got {max_je_err:.3e}"
        );
    }
}
