//! Differentiable UATT perceptual terms (6..=9):
//! 6. `mod_am` (Domain 4 `0.75..150 Hz` ERBlet modulation FFT) + Domain 4c Diagonal Bispectrum
//! 7. `fm_spin` (Domain 5 ERBlet IF phasor + `Spin ±` antisymmetric cross-band lag flux)
//! 8. `stereo` (Domain 6 complex cross-coherence `IC/IPD` + active-frame `ILD`)
//! 9. `env_ot` (`#3 EnvOT` 36-band temporal W1 + ERB 1D `SpecOT` + optional `64x32 TF-Sinkhorn`)

use crate::error::TrainError;
use crate::losses::fft::{PairedFftWorkspace, paired_real_backward_unwindowed};
use crate::losses::noise_floor::smooth_excess_sq;
use crate::perceptual::env_ot::{
    TF_SINKHORN_CELLS, TfSinkhornPlan, downsample_erblet_to_tf64x32, env_ot_band_loss_and_vjp,
    pullback_tf64x32_to_erblet,
};
use crate::perceptual::erblet::{
    ErbletStereoGrads, ErbletStereoOutputs, MinPhaseErbletBank, N_ERB_BANDS,
};
use crate::perceptual::loss::bispectrum::eval_band_bispectrum_loss_and_vjp;
use crate::perceptual::loss::cache::{MACRO_SLOW_MOD_MIN_DURATION_SEC, UattLossCache};
use crate::perceptual::loss::dual_weights::UattDualDomain;
use crate::perceptual::loss::repeatability_excess::phi_ex_and_deriv;

/// Pair of `(raw, weighted)` perceptual term values.
pub type TermPair = (f64, f64);
/// Paired `(raw, weighted)` result for coupled two-term temporal evaluators.
pub type DualTermPair = (TermPair, TermPair);
type BandGradBufs = (usize, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>);

/// Evaluates Domain 4a/b `0.75..150 Hz` ERBlet modulation FFT loss and Domain 4c Diagonal
/// Bispectrum loss with exact VJP into `grads.bands_{l,r}`.
/// Returns `((raw_mod, w_mod), (raw_bisp, w_bisp))`.
pub fn eval_mod_am_and_bisp_vjp(
    bank: &MinPhaseErbletBank,
    cache: &UattLossCache,
    out: &ErbletStereoOutputs,
    w_mod_am: f64,
    w_bispectrum: f64,
    mut grads_opt: Option<&mut ErbletStereoGrads>,
) -> Result<DualTermPair, TrainError> {
    if w_mod_am == 0.0 && w_bispectrum == 0.0 {
        return Ok(((0.0, 0.0), (0.0, 0.0)));
    }
    let nb = bank.bands.len();
    let w_sum: f64 = cache.bands.iter().map(|b| b.w_snr).sum();
    let inv_w = if w_sum > 1.0e-12 { 1.0 / w_sum } else { 0.0 };
    if inv_w <= 0.0 {
        return Ok(((0.0, 0.0), (0.0, 0.0)));
    }

    let need_grad = grads_opt.is_some();
    let f_mod_sq = cache.floors.f_sq[UattDualDomain::ModAm as usize];
    let eps_mod_sq = cache.floors.eps_s_sq[UattDualDomain::ModAm as usize];
    let defer_mod_grad = need_grad && w_mod_am != 0.0 && f_mod_sq > 0.0;

    let f_bisp_sq = cache.floors.f_sq[UattDualDomain::Bispectrum as usize];
    let eps_bisp_sq = cache.floors.eps_s_sq[UattDualDomain::Bispectrum as usize];
    let defer_bisp_grad = need_grad && w_bispectrum != 0.0 && f_bisp_sq > 0.0;

    let mut raw_mod = 0.0_f64;
    let mut raw_bisp = 0.0_f64;
    let mut deferred_mod: Vec<BandGradBufs> = if defer_mod_grad {
        Vec::with_capacity(nb)
    } else {
        Vec::new()
    };
    let mut deferred_bisp: Vec<BandGradBufs> = if defer_bisp_grad {
        Vec::with_capacity(nb)
    } else {
        Vec::new()
    };

    for b_idx in 0..nb {
        let bc = &cache.bands[b_idx];
        if bc.w_snr <= 0.0 {
            continue;
        }
        let mp = bank.bands[b_idx].m_phys;
        if mp < 4 {
            continue;
        }
        let (mlr, mli) = (&out.bands_l_re[b_idx], &out.bands_l_im[b_idx]);
        let (mrr, mri) = (&out.bands_r_re[b_idx], &out.bands_r_im[b_idx]);
        let mask = &cache.band_frame_mask[b_idx];

        let active_mod_k = cache.active_mod_bin_count(bc);
        if w_mod_am != 0.0 && active_mod_k > 0 {
            let bp = &bc.mod_plan;
            let mod_env_floor = bc.band_floor.max(1.0e-4 * bc.mean_pow_tgt);
            let mut pow_s = vec![0.0_f64; mp];
            let mut env_db = vec![0.0_f64; mp];
            for m in 0..mp {
                let pm =
                    0.5 * (mlr[m] * mlr[m] + mli[m] * mli[m] + mrr[m] * mrr[m] + mri[m] * mri[m]);
                pow_s[m] = pm + mod_env_floor;
                env_db[m] = 10.0 * pow_s[m].log10();
            }

            let mut mod_ws = PairedFftWorkspace::new(bp.n_fft);
            let half = bp.n_fft / 2 + 1;
            let mut spec_re = vec![0.0_f64; half];
            let mut spec_im = vec![0.0_f64; half];
            let wsum = bp.forward_spectrum(&env_db, mask, &mut mod_ws, &mut spec_re, &mut spec_im);
            let mod_norm = (2.0 / wsum.max(1.0e-12)).sqrt();

            let inv_k = 1.0 / (active_mod_k as f64);
            let coeff_raw = inv_w * bc.w_snr * inv_k;
            let coeff_g = if defer_mod_grad {
                coeff_raw
            } else {
                w_mod_am * coeff_raw
            };
            let mut g_re = vec![0.0_f64; half];
            let mut g_im = vec![0.0_f64; half];

            for (pos, &tgt_mag) in bc.mod_mag_tgt.iter().enumerate() {
                let k = pos + 1;
                if !cache.mod_bin_active(bc, k) {
                    continue;
                }
                let (re, im) = (spec_re[k], spec_im[k]);
                let raw_mag = (re * re + im * im + 1.0e-6).sqrt();
                let mag = mod_norm * raw_mag;
                let diff = mag - tgt_mag;
                let tol = cache.cell_excess_tol(bc.band_floor / (bc.mean_pow_tgt + 1.0e-18));
                let (ex, dex) = smooth_excess_sq(diff * diff, tol);
                raw_mod += coeff_raw * ex;
                if need_grad {
                    let g_mag = coeff_g * mod_norm * 2.0 * diff * dex / raw_mag;
                    g_re[k] += g_mag * re;
                    g_im[k] += g_mag * im;
                }
            }

            if need_grad {
                let mut g_xw = vec![0.0_f64; mp];
                paired_real_backward_unwindowed(
                    &bp.plan,
                    (&g_re, &g_im),
                    None,
                    &mut mod_ws,
                    &mut g_xw,
                    None,
                );
                let mut dmean = 0.0_f64;
                let mut wm = vec![0.0_f64; mp];
                for i in 0..mp {
                    let wmi = bp.window[i] * mask[i];
                    wm[i] = wmi;
                    dmean -= g_xw[i] * wmi;
                }
                let scale_log = 10.0 / core::f64::consts::LN_10;
                if defer_mod_grad {
                    let mut glr = vec![0.0_f64; mp];
                    let mut gli = vec![0.0_f64; mp];
                    let mut grr = vec![0.0_f64; mp];
                    let mut gri = vec![0.0_f64; mp];
                    for i in 0..mp {
                        let g_env = wm[i] * (g_xw[i] + dmean / wsum);
                        let g_pm = g_env * scale_log / pow_s[i];
                        glr[i] = g_pm * mlr[i];
                        gli[i] = g_pm * mli[i];
                        grr[i] = g_pm * mrr[i];
                        gri[i] = g_pm * mri[i];
                    }
                    deferred_mod.push((b_idx, glr, gli, grr, gri));
                } else if let Some(grads) = grads_opt.as_deref_mut() {
                    for i in 0..mp {
                        let g_env = wm[i] * (g_xw[i] + dmean / wsum);
                        let g_pm = g_env * scale_log / pow_s[i];
                        grads.bands_l_re[b_idx][i] += g_pm * mlr[i];
                        grads.bands_l_im[b_idx][i] += g_pm * mli[i];
                        grads.bands_r_re[b_idx][i] += g_pm * mrr[i];
                        grads.bands_r_im[b_idx][i] += g_pm * mri[i];
                    }
                }
            }
        }

        if w_bispectrum != 0.0
            && bc.mod_plan.k_lim > 0
            && cache.mask_slow_modulation_below_hz <= 0.0
            && cache.duration_sec() >= MACRO_SLOW_MOD_MIN_DURATION_SEC
        {
            let b_raw_w = inv_w * bc.w_snr;
            if defer_bisp_grad {
                let mut glr = vec![0.0_f64; mp];
                let mut gli = vec![0.0_f64; mp];
                let mut grr = vec![0.0_f64; mp];
                let mut gri = vec![0.0_f64; mp];
                raw_bisp += eval_band_bispectrum_loss_and_vjp(
                    &bc.mod_plan,
                    (mlr, mli, mrr, mri),
                    mask,
                    &bc.bisp_tgt,
                    bc.band_floor,
                    b_raw_w,
                    Some((&mut glr, &mut gli, &mut grr, &mut gri)),
                )?;
                deferred_bisp.push((b_idx, glr, gli, grr, gri));
            } else {
                let b_w = w_bispectrum * b_raw_w;
                let grad_b = grads_opt.as_deref_mut().map(|g| {
                    (
                        g.bands_l_re[b_idx].as_mut_slice(),
                        g.bands_l_im[b_idx].as_mut_slice(),
                        g.bands_r_re[b_idx].as_mut_slice(),
                        g.bands_r_im[b_idx].as_mut_slice(),
                    )
                });
                let weighted_b = eval_band_bispectrum_loss_and_vjp(
                    &bc.mod_plan,
                    (mlr, mli, mrr, mri),
                    mask,
                    &bc.bisp_tgt,
                    bc.band_floor,
                    b_w,
                    grad_b,
                )?;
                raw_bisp += weighted_b / w_bispectrum;
            }
        }
    }

    let (ex_mod, dphi_mod) = phi_ex_and_deriv(raw_mod, f_mod_sq, eps_mod_sq);
    let (ex_bisp, dphi_bisp) = phi_ex_and_deriv(raw_bisp, f_bisp_sq, eps_bisp_sq);

    if let Some(grads) = grads_opt {
        if defer_mod_grad {
            let s = w_mod_am * dphi_mod;
            for (b_idx, glr, gli, grr, gri) in deferred_mod {
                for i in 0..glr.len() {
                    grads.bands_l_re[b_idx][i] += s * glr[i];
                    grads.bands_l_im[b_idx][i] += s * gli[i];
                    grads.bands_r_re[b_idx][i] += s * grr[i];
                    grads.bands_r_im[b_idx][i] += s * gri[i];
                }
            }
        }
        if defer_bisp_grad {
            let s = w_bispectrum * dphi_bisp;
            for (b_idx, glr, gli, grr, gri) in deferred_bisp {
                for i in 0..glr.len() {
                    grads.bands_l_re[b_idx][i] += s * glr[i];
                    grads.bands_l_im[b_idx][i] += s * gli[i];
                    grads.bands_r_re[b_idx][i] += s * grr[i];
                    grads.bands_r_im[b_idx][i] += s * gri[i];
                }
            }
        }
    }

    Ok((
        (raw_mod, w_mod_am * ex_mod),
        (raw_bisp, w_bispectrum * ex_bisp),
    ))
}

fn eval_fm_spin_inner(
    bank: &MinPhaseErbletBank,
    cache: &UattLossCache,
    out: &ErbletStereoOutputs,
    grad_scale: f64,
    mut grads_opt: Option<&mut ErbletStereoGrads>,
) -> f64 {
    let nb = bank.bands.len();
    let w_sum: f64 = cache.bands.iter().map(|b| b.w_snr).sum();
    let inv_w = if w_sum > 1.0e-12 { 1.0 / w_sum } else { 0.0 };
    if inv_w <= 0.0 {
        return 0.0;
    }

    let mut tot = 0.0_f64;
    let w_if = 0.6;
    let w_spin = 0.4;

    for b_idx in 0..nb {
        let bc = &cache.bands[b_idx];
        if bc.w_snr <= 0.0 {
            continue;
        }
        let mp = bank.bands[b_idx].m_phys;
        if mp < 2 {
            continue;
        }
        let coeff = w_if * inv_w * bc.w_snr / ((mp - 1) as f64);
        let (mlr, mli) = (&out.bands_l_re[b_idx], &out.bands_l_im[b_idx]);
        let (mrr, mri) = (&out.bands_r_re[b_idx], &out.bands_r_im[b_idx]);
        let eps2 = bc.band_floor * bc.band_floor;

        for m in 1..mp {
            let (tr, ti, gate) = bc.if_phasor_tgt[m];
            if gate <= 0.0 {
                continue;
            }
            let cr = mlr[m] * mlr[m - 1]
                + mli[m] * mli[m - 1]
                + mrr[m] * mrr[m - 1]
                + mri[m] * mri[m - 1];
            let ci = mli[m] * mlr[m - 1] - mlr[m] * mli[m - 1] + mri[m] * mrr[m - 1]
                - mrr[m] * mri[m - 1];
            let norm_sq = cr * cr + ci * ci + eps2;
            let norm = norm_sq.sqrt();
            let ur = cr / norm;
            let ui = ci / norm;
            let dur = ur - tr;
            let dui = ui - ti;
            let d_sq = dur * dur + dui * dui;
            let (ex, dex) = smooth_excess_sq(d_sq, 0.0);
            let c_m = coeff * gate;
            tot += c_m * ex;

            if let Some(g) = grads_opt.as_deref_mut() {
                let g_ur = grad_scale * c_m * dex * 2.0 * dur;
                let g_ui = grad_scale * c_m * dex * 2.0 * dui;
                let inv_norm3 = 1.0 / (norm_sq * norm);
                let g_cr = (g_ur * (ci * ci + eps2) - g_ui * cr * ci) * inv_norm3;
                let g_ci = (g_ui * (cr * cr + eps2) - g_ur * cr * ci) * inv_norm3;

                g.bands_l_re[b_idx][m] += g_cr * mlr[m - 1] - g_ci * mli[m - 1];
                g.bands_l_im[b_idx][m] += g_cr * mli[m - 1] + g_ci * mlr[m - 1];
                g.bands_l_re[b_idx][m - 1] += g_cr * mlr[m] + g_ci * mli[m];
                g.bands_l_im[b_idx][m - 1] += g_cr * mli[m] - g_ci * mlr[m];

                g.bands_r_re[b_idx][m] += g_cr * mrr[m - 1] - g_ci * mri[m - 1];
                g.bands_r_im[b_idx][m] += g_cr * mri[m - 1] + g_ci * mrr[m - 1];
                g.bands_r_re[b_idx][m - 1] += g_cr * mrr[m] + g_ci * mri[m];
                g.bands_r_im[b_idx][m - 1] += g_cr * mri[m] - g_ci * mrr[m];
            }
        }
    }

    if nb >= 2
        && cache.max_m_phys >= 2
        && cache.mask_slow_modulation_below_hz <= 0.0
        && cache.duration_sec() >= MACRO_SLOW_MOD_MIN_DURATION_SEC
    {
        let pairs = (nb - 1) as f64;
        let spin_floor =
            1.0e-3 * (cache.bands.iter().map(|b| b.mean_pow_tgt).sum::<f64>() / (nb.max(1) as f64));
        let need_grad = grads_opt.is_some();
        let mut mean_m = vec![0.0_f64; nb];
        let mut norm_f: Vec<Vec<f64>> = vec![Vec::new(); nb];
        let mut g_norm: Vec<Vec<f64>> = if need_grad {
            vec![Vec::new(); nb]
        } else {
            Vec::new()
        };
        for b_idx in 0..nb {
            let mp = bank.bands[b_idx].m_phys;
            let mut sum_p = 0.0_f64;
            let mut ps = Vec::with_capacity(mp);
            for m in 0..mp {
                let p = band_frame_pow(out, b_idx, m);
                sum_p += p;
                ps.push(p);
            }
            let den = (sum_p / (mp.max(1) as f64)) + cache.bands[b_idx].band_floor + spin_floor;
            let inv = 1.0 / den.max(1.0e-18);
            mean_m[b_idx] = inv;
            for p in &mut ps {
                *p *= inv;
            }
            norm_f[b_idx] = ps;
            if need_grad {
                g_norm[b_idx] = vec![0.0_f64; mp];
            }
        }
        for b_idx in 0..(nb - 1) {
            let wa = cache.bands[b_idx].w_snr;
            let wb = cache.bands[b_idx + 1].w_snr;
            let w_ab = (wa * wb).sqrt();
            if w_ab <= 0.05 {
                continue;
            }
            let mp = bank.bands[b_idx].m_phys.min(bank.bands[b_idx + 1].m_phys);
            for lag in 1..=3 {
                if mp <= lag {
                    continue;
                }
                let coeff = (w_spin * w_ab) / (pairs * 3.0 * ((mp - lag) as f64));
                for m in lag..mp {
                    let fa = norm_f[b_idx][m];
                    let fa_prev = norm_f[b_idx][m - lag];
                    let fb = norm_f[b_idx + 1][m];
                    let fb_prev = norm_f[b_idx + 1][m - lag];
                    let flux = fa * fb_prev - fa_prev * fb;
                    let idx = (b_idx * 3 + (lag - 1)) * cache.max_m_phys + m;
                    let diff = flux - cache.spin_flux_tgt[idx];
                    let (ex, dex) = smooth_excess_sq(diff * diff, 0.0);
                    tot += coeff * ex;
                    if need_grad {
                        let g_f = grad_scale * coeff * 2.0 * diff * dex;
                        g_norm[b_idx][m] += g_f * fb_prev;
                        g_norm[b_idx][m - lag] -= g_f * fb;
                        g_norm[b_idx + 1][m - lag] += g_f * fa;
                        g_norm[b_idx + 1][m] -= g_f * fa_prev;
                    }
                }
            }
        }
        if let Some(g) = grads_opt {
            for b_idx in 0..nb {
                let mp = bank.bands[b_idx].m_phys;
                if mp == 0 {
                    continue;
                }
                let inv = mean_m[b_idx];
                let mut dot = 0.0_f64;
                for m in 0..mp {
                    dot += g_norm[b_idx][m] * norm_f[b_idx][m];
                }
                let mean_dot = dot / (mp as f64);
                for m in 0..mp {
                    let g_p = inv * (g_norm[b_idx][m] - mean_dot);
                    if g_p != 0.0 {
                        accum_pow_grad(out, g, b_idx, m, g_p);
                    }
                }
            }
        }
    }

    tot
}

/// Evaluates Domain 5 ERBlet normalized IF phasor + `Spin ±` antisymmetric cross-band lag flux
/// with exact VJP into `grads.bands_{l,r}`. Returns `(raw_fm_spin, weighted_fm_spin)`.
#[must_use]
pub fn eval_fm_spin_vjp(
    bank: &MinPhaseErbletBank,
    cache: &UattLossCache,
    out: &ErbletStereoOutputs,
    weight: f64,
    grads_opt: Option<&mut ErbletStereoGrads>,
) -> (f64, f64) {
    if weight == 0.0 {
        return (0.0, 0.0);
    }
    let f_sq = cache.floors.f_sq[UattDualDomain::FmSpin as usize];
    let eps_sq = cache.floors.eps_s_sq[UattDualDomain::FmSpin as usize];
    if f_sq <= 0.0 || grads_opt.is_none() {
        let raw = eval_fm_spin_inner(bank, cache, out, weight, grads_opt);
        let (ex, _) = phi_ex_and_deriv(raw, f_sq, eps_sq);
        return (raw, weight * ex);
    }
    let raw = eval_fm_spin_inner(bank, cache, out, 0.0, None);
    let (ex, dphi) = phi_ex_and_deriv(raw, f_sq, eps_sq);
    let _ = eval_fm_spin_inner(bank, cache, out, weight * dphi, grads_opt);
    (raw, weight * ex)
}

fn eval_stereo_inner(
    bank: &MinPhaseErbletBank,
    cache: &UattLossCache,
    out: &ErbletStereoOutputs,
    grad_scale: f64,
    mut grads_opt: Option<&mut ErbletStereoGrads>,
) -> f64 {
    let nb = bank.bands.len();
    let w_sum: f64 = cache.bands.iter().map(|b| b.w_snr).sum();
    let inv_w = if w_sum > 1.0e-12 { 1.0 / w_sum } else { 0.0 };
    if inv_w <= 0.0 {
        return 0.0;
    }

    let mut tot = 0.0_f64;
    let w_coh = 0.6;
    let w_ild = 0.4;

    for b_idx in 0..nb {
        let bc = &cache.bands[b_idx];
        if bc.w_snr <= 0.0 {
            continue;
        }
        let mp = bank.bands[b_idx].m_phys;
        let (mlr, mli) = (&out.bands_l_re[b_idx], &out.bands_l_im[b_idx]);
        let (mrr, mri) = (&out.bands_r_re[b_idx], &out.bands_r_im[b_idx]);

        let (mut cr_s, mut ci_s, mut pl_s, mut pr_s) =
            (0.0_f64, 0.0_f64, bc.band_floor, bc.band_floor);
        let inv_mp = 1.0 / (mp.max(1) as f64);
        let coeff_ild = w_ild * inv_w * bc.w_snr * inv_mp;

        for m in 0..mp {
            let pml = mlr[m] * mlr[m] + mli[m] * mli[m];
            let pmr = mrr[m] * mrr[m] + mri[m] * mri[m];
            cr_s += mlr[m] * mrr[m] + mli[m] * mri[m];
            ci_s += mli[m] * mrr[m] - mlr[m] * mri[m];
            pl_s += pml;
            pr_s += pmr;

            let frame_w = bc.pow_tgt[m] / (bc.pow_tgt[m] + 100.0 * bc.band_floor);
            if frame_w > 1.0e-3 {
                let ild_m = ((pml + bc.band_floor) / (pmr + bc.band_floor)).ln();
                let diff = ild_m - bc.ild_tgt[m];
                let (ex, dex) = smooth_excess_sq(diff * diff, 0.0);
                let c_m = coeff_ild * frame_w;
                tot += c_m * ex;
                if let Some(g) = grads_opt.as_deref_mut() {
                    let g_ild = grad_scale * c_m * 2.0 * diff * dex;
                    let g_pl = g_ild / (pml + bc.band_floor);
                    let g_pr = -g_ild / (pmr + bc.band_floor);
                    g.bands_l_re[b_idx][m] += 2.0 * g_pl * mlr[m];
                    g.bands_l_im[b_idx][m] += 2.0 * g_pl * mli[m];
                    g.bands_r_re[b_idx][m] += 2.0 * g_pr * mrr[m];
                    g.bands_r_im[b_idx][m] += 2.0 * g_pr * mri[m];
                }
            }
        }

        let denom = (pl_s * pr_s).sqrt();
        let ur = cr_s / denom;
        let ui = ci_s / denom;
        let dur = ur - bc.stereo_coh_tgt.0;
        let dui = ui - bc.stereo_coh_tgt.1;
        let (ex_c, dex_c) = smooth_excess_sq(dur * dur + dui * dui, 0.0);
        let coeff_coh = w_coh * inv_w * bc.w_snr;
        tot += coeff_coh * ex_c;

        if let Some(g) = grads_opt.as_deref_mut() {
            let g_ur = grad_scale * coeff_coh * dex_c * 2.0 * dur;
            let g_ui = grad_scale * coeff_coh * dex_c * 2.0 * dui;
            let g_cr = g_ur / denom;
            let g_ci = g_ui / denom;
            let dot_u = g_ur * ur + g_ui * ui;
            let g_pl = -0.5 * dot_u / pl_s;
            let g_pr = -0.5 * dot_u / pr_s;
            for m in 0..mp {
                g.bands_l_re[b_idx][m] += 2.0 * g_pl * mlr[m] + g_cr * mrr[m] - g_ci * mri[m];
                g.bands_l_im[b_idx][m] += 2.0 * g_pl * mli[m] + g_cr * mri[m] + g_ci * mrr[m];
                g.bands_r_re[b_idx][m] += 2.0 * g_pr * mrr[m] + g_cr * mlr[m] + g_ci * mli[m];
                g.bands_r_im[b_idx][m] += 2.0 * g_pr * mri[m] + g_cr * mli[m] - g_ci * mlr[m];
            }
        }
    }

    tot
}

/// Evaluates Domain 6 signed complex stereo cross-coherence `IC/IPD` + active `ILD` with exact VJP.
/// Returns `(raw_stereo, weighted_stereo)`.
#[must_use]
pub fn eval_stereo_vjp(
    bank: &MinPhaseErbletBank,
    cache: &UattLossCache,
    out: &ErbletStereoOutputs,
    weight: f64,
    grads_opt: Option<&mut ErbletStereoGrads>,
) -> (f64, f64) {
    if !cache.is_stereo || weight == 0.0 {
        return (0.0, 0.0);
    }
    let f_sq = cache.floors.f_sq[UattDualDomain::Stereo as usize];
    let eps_sq = cache.floors.eps_s_sq[UattDualDomain::Stereo as usize];
    if f_sq <= 0.0 || grads_opt.is_none() {
        let raw = eval_stereo_inner(bank, cache, out, weight, grads_opt);
        let (ex, _) = phi_ex_and_deriv(raw, f_sq, eps_sq);
        return (raw, weight * ex);
    }
    let raw = eval_stereo_inner(bank, cache, out, 0.0, None);
    let (ex, dphi) = phi_ex_and_deriv(raw, f_sq, eps_sq);
    let _ = eval_stereo_inner(bank, cache, out, weight * dphi, grads_opt);
    (raw, weight * ex)
}

/// Evaluates `#3 EnvOT` (36-band temporal W1) + ERB 1D `SpecOT` + optional separable `64x32 TF-Sinkhorn`
/// with exact VJP into `grads.bands_{l,r}`. Returns `((raw_env, w_env), (raw_tf, w_tf))`.
pub fn eval_env_ot_and_sinkhorn_vjp(
    bank: &MinPhaseErbletBank,
    cache: &mut UattLossCache,
    out: &ErbletStereoOutputs,
    tf_plan: Option<&TfSinkhornPlan>,
    weights: (f64, f64),
    mut grads_opt: Option<&mut ErbletStereoGrads>,
) -> Result<DualTermPair, TrainError> {
    let (w_env_ot, w_tf_sinkhorn) = weights;
    if w_env_ot == 0.0 && w_tf_sinkhorn == 0.0 {
        return Ok(((0.0, 0.0), (0.0, 0.0)));
    }
    let nb = bank.bands.len();
    let w_sum: f64 = cache.bands.iter().map(|b| b.w_snr).sum();
    let inv_w = if w_sum > 1.0e-12 { 1.0 / w_sum } else { 0.0 };
    let need_grad = grads_opt.is_some();

    let mut band_pows: Vec<Vec<f64>> = Vec::with_capacity(nb);
    let mut erb_m = [0.0_f64; N_ERB_BANDS];
    for b_idx in 0..nb {
        let mp = bank.bands[b_idx].m_phys;
        let mut pvec = Vec::with_capacity(mp);
        let mut sum_e = 0.0_f64;
        for m in 0..mp {
            let pm = band_frame_pow(out, b_idx, m);
            pvec.push(pm);
            sum_e += pm;
        }
        if b_idx < N_ERB_BANDS {
            erb_m[b_idx] = sum_e;
        }
        band_pows.push(pvec);
    }

    let mut raw_env = 0.0_f64;
    let mut ex_env = 0.0_f64;
    if w_env_ot != 0.0 && inv_w > 0.0 {
        let mut band_g_pm: Vec<(usize, Vec<f64>)> = if need_grad {
            Vec::with_capacity(nb)
        } else {
            Vec::new()
        };
        for b_idx in 0..nb {
            let bc = &cache.bands[b_idx];
            if bc.w_snr <= 0.0 {
                continue;
            }
            let mp = bank.bands[b_idx].m_phys;
            let coeff = 0.7 * inv_w * bc.w_snr;
            let mut g_pm = if need_grad {
                vec![0.0_f64; mp]
            } else {
                Vec::new()
            };
            let w1 = env_ot_band_loss_and_vjp(
                &band_pows[b_idx],
                &bc.pow_tgt,
                0.05,
                if need_grad { Some(&mut g_pm) } else { None },
            )?;
            raw_env += coeff * w1;
            if need_grad {
                for gp in &mut g_pm {
                    *gp *= coeff;
                }
                band_g_pm.push((b_idx, g_pm));
            }
        }

        let mut g_erb = if need_grad && nb == N_ERB_BANDS {
            vec![0.0_f64; N_ERB_BANDS]
        } else {
            Vec::new()
        };
        if nb == N_ERB_BANDS {
            let spec_w1 = env_ot_band_loss_and_vjp(
                &erb_m,
                &cache.erb_pow_tgt,
                0.05,
                if need_grad { Some(&mut g_erb) } else { None },
            )?;
            raw_env += 0.3 * spec_w1;
        }

        let (ex, dphi) = phi_ex_and_deriv(
            raw_env,
            cache.floors.f_sq[UattDualDomain::EnvOt as usize],
            cache.floors.eps_s_sq[UattDualDomain::EnvOt as usize],
        );
        ex_env = ex;
        if let Some(g) = grads_opt.as_deref_mut() {
            let scale = w_env_ot * dphi;
            for (b_idx, g_pm) in band_g_pm {
                for (m, &gp) in g_pm.iter().enumerate() {
                    accum_pow_grad(out, g, b_idx, m, scale * gp);
                }
            }
            if nb == N_ERB_BANDS {
                for (b_idx, &ge) in g_erb.iter().enumerate() {
                    let mp = bank.bands[b_idx].m_phys;
                    let c = scale * 0.3 * ge;
                    for m in 0..mp {
                        accum_pow_grad(out, g, b_idx, m, c);
                    }
                }
            }
        }
    }

    let mut raw_tf = 0.0_f64;
    if w_tf_sinkhorn != 0.0
        && nb == N_ERB_BANDS
        && let Some(plan) = tf_plan
        && cache.tf_tgt_grid.len() == TF_SINKHORN_CELLS
    {
        let refs: Vec<&[f64]> = band_pows.iter().map(Vec::as_slice).collect();
        let mp_vec: Vec<usize> = bank.bands.iter().map(|b| b.m_phys).collect();
        let mut grid_m = vec![0.0_f64; TF_SINKHORN_CELLS];
        downsample_erblet_to_tf64x32(&refs, &mp_vec, &mut grid_m)?;
        let mut g_grid = if need_grad {
            vec![0.0_f64; TF_SINKHORN_CELLS]
        } else {
            Vec::new()
        };
        let (div, ot_qq) = plan.sinkhorn_divergence_and_vjp(
            &grid_m,
            &cache.tf_tgt_grid,
            cache.tf_ot_qq,
            if need_grad { Some(&mut g_grid) } else { None },
        )?;
        cache.tf_ot_qq = Some(ot_qq);
        raw_tf = div;

        if let Some(g) = grads_opt {
            let mut g_bands: Vec<Vec<f64>> = mp_vec.iter().map(|&mp| vec![0.0_f64; mp]).collect();
            {
                let mut g_refs: Vec<&mut [f64]> =
                    g_bands.iter_mut().map(Vec::as_mut_slice).collect();
                pullback_tf64x32_to_erblet(&g_grid, &mp_vec, &mut g_refs)?;
            }
            for (b_idx, gb) in g_bands.iter().enumerate() {
                for (m, &gp) in gb.iter().enumerate() {
                    accum_pow_grad(out, g, b_idx, m, w_tf_sinkhorn * gp);
                }
            }
        }
    }

    Ok((
        (raw_env, w_env_ot * ex_env),
        (raw_tf, w_tf_sinkhorn * raw_tf),
    ))
}

#[inline]
fn band_frame_pow(out: &ErbletStereoOutputs, b_idx: usize, m: usize) -> f64 {
    let mlr = out.bands_l_re[b_idx][m];
    let mli = out.bands_l_im[b_idx][m];
    let mrr = out.bands_r_re[b_idx][m];
    let mri = out.bands_r_im[b_idx][m];
    0.5 * (mlr * mlr + mli * mli + mrr * mrr + mri * mri)
}

#[inline]
fn accum_pow_grad(
    out: &ErbletStereoOutputs,
    g: &mut ErbletStereoGrads,
    b_idx: usize,
    m: usize,
    g_pm: f64,
) {
    g.bands_l_re[b_idx][m] += g_pm * out.bands_l_re[b_idx][m];
    g.bands_l_im[b_idx][m] += g_pm * out.bands_l_im[b_idx][m];
    g.bands_r_re[b_idx][m] += g_pm * out.bands_r_re[b_idx][m];
    g.bands_r_im[b_idx][m] += g_pm * out.bands_r_im[b_idx][m];
}

#[cfg(test)]
mod tests {
    use core::f64::consts::PI;

    use crate::perceptual::loss::dual_weights::UattDualDomain;
    use crate::perceptual::loss::evaluator::make_asym_stereo_clip;
    use crate::perceptual::loss::{UattLossConfig, UattLossEvaluator, UattLossWeights};

    #[test]
    fn test_slow_modulation_masking_and_duration_gating_fd_parity() {
        for &sr in &[48_000.0_f64, 96_000.0, 192_000.0] {
            let n = 16_384_usize + 64;
            let (dry, mut tl, mut tr) = make_asym_stereo_clip(n, sr, 0.75, 0.15);
            for i in 0..n {
                let t = (i as f64) / sr;
                let slow_env = 1.0 + 0.35 * (2.0 * PI * 6.0 * t).sin();
                let fast_env = 1.0 + 0.25 * (2.0 * PI * 42.0 * t).cos();
                tl[i] *= slow_env * fast_env;
                tr[i] *= slow_env * fast_env;
            }
            let ml: Vec<f64> = tl
                .iter()
                .enumerate()
                .map(|(i, &v)| v * (0.90 + 0.12 * (2.0 * PI * 8.0 * (i as f64) / sr).cos()))
                .collect();
            let mr: Vec<f64> = tr
                .iter()
                .enumerate()
                .map(|(i, &v)| v * (1.06 - 0.10 * (2.0 * PI * 52.0 * (i as f64) / sr).sin()))
                .collect();

            let cfg_masked = UattLossConfig {
                sample_rate_hz: sr,
                warmup: 64,
                mask_slow_modulation_below_hz: Some(24.0),
                ..UattLossConfig::default()
            };
            let mut ev_masked = UattLossEvaluator::new(&dry, &tl, &tr, cfg_masked).expect("masked");
            let domain_mask = ev_masked.active_domain_mask();
            assert!(
                !domain_mask[UattDualDomain::Bispectrum as usize],
                "Bispectrum must be masked when mask_slow_modulation_below_hz = Some(24.0) at {sr} Hz"
            );
            assert!(domain_mask[UattDualDomain::ModAm as usize]);
            assert!(domain_mask[UattDualDomain::FmSpin as usize]);

            let w_bisp = UattLossWeights {
                w_bispectrum: 1.0,
                ..UattLossWeights::zero()
            };
            let mut gl = vec![0.0_f64; n];
            let mut gr = vec![0.0_f64; n];
            let bd_bisp = ev_masked
                .eval_and_adjoint(&ml, &mr, &w_bisp, Some(&mut gl), Some(&mut gr))
                .expect("bisp masked");
            assert_eq!(bd_bisp.bispectrum, 0.0);
            assert!(gl.iter().all(|&v| v == 0.0) && gr.iter().all(|&v| v == 0.0));

            let w_mod_fm = UattLossWeights {
                w_mod_am: 1.0,
                w_fm_spin: 1.0,
                ..UattLossWeights::zero()
            };
            let bd_masked = ev_masked
                .eval_and_adjoint(&ml, &mr, &w_mod_fm, Some(&mut gl), Some(&mut gr))
                .expect("mod+fm masked");
            assert!(bd_masked.raw.mod_am >= 0.0 && bd_masked.raw.fm_spin > 0.0);

            let eps = 1.0e-6_f64;
            let mut max_rel = 0.0_f64;
            for &idx in &[200_usize, 3_100, 9_500] {
                let (mut mlp, mut mlm) = (ml.clone(), ml.clone());
                mlp[idx] += eps;
                mlm[idx] -= eps;
                let lp = ev_masked
                    .eval_and_adjoint(&mlp, &mr, &w_mod_fm, None, None)
                    .expect("p")
                    .total;
                let lm = ev_masked
                    .eval_and_adjoint(&mlm, &mr, &w_mod_fm, None, None)
                    .expect("m")
                    .total;
                let fd = (lp - lm) / (2.0 * eps);
                let rel = (gl[idx] - fd).abs() / gl[idx].abs().max(fd.abs()).max(1.0e-7);
                max_rel = max_rel.max(rel);
            }
            assert!(
                max_rel < 1.0e-6,
                "sr={sr} masked mod_am+IF_1D FD rel_err={max_rel:.3e} >= 1e-6"
            );

            // Even with mask=None, 16_384 samples at 96k/192k (< 0.3413s) must disable Bispectrum in active_domain_mask.
            let cfg_short_unmasked = UattLossConfig {
                sample_rate_hz: sr,
                warmup: 64,
                mask_slow_modulation_below_hz: None,
                ..UattLossConfig::default()
            };
            let mut ev_unmasked =
                UattLossEvaluator::new(&dry, &tl, &tr, cfg_short_unmasked).expect("unmasked");
            let expect_bisp = sr <= 48_000.0;
            assert_eq!(
                ev_unmasked.active_domain_mask()[UattDualDomain::Bispectrum as usize],
                expect_bisp,
                "duration-based Bispectrum active_domain_mask failed at sr={sr}"
            );
            let bd_bisp_unmasked = ev_unmasked
                .eval_and_adjoint(&ml, &mr, &w_bisp, Some(&mut gl), Some(&mut gr))
                .expect("bisp unmasked");
            if !expect_bisp {
                assert_eq!(bd_bisp_unmasked.raw.bispectrum, 0.0);
                assert_eq!(bd_bisp_unmasked.bispectrum, 0.0);
                assert!(
                    gl.iter().all(|&v| v == 0.0) && gr.iter().all(|&v| v == 0.0),
                    "expected zero bispectrum gradient for short duration at sr={sr}"
                );
                let bd_fm_short = ev_unmasked
                    .eval_and_adjoint(&ml, &mr, &w_mod_fm, Some(&mut gl), Some(&mut gr))
                    .expect("short mod+fm unmasked");
                assert!(bd_fm_short.raw.fm_spin > 0.0);
            } else {
                assert!(bd_bisp_unmasked.raw.bispectrum > 0.0);
            }
        }
    }
}
