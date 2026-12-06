//! Differentiable UATT perceptual terms (1..=5):
//! 1. `phase_lock` (Domain 7 coherence-gated waveform + Domain 8 `< 20 Hz` / `> 20 kHz` OOB excess)
//! 2. `ltas_erb` (Domain 1 `36 x 4` ERB × Zone + `#1 2D-RBA`)
//! 3. `harm_fine` (Domain 2a ~12 Hz narrowband log-power residual)
//! 4. `skew_5view` (Domain 2b `(1 - gamma^2)`-gated `5-View` `Skew_amp + Skew_slope`)
//! 5. `dyn_env` (Domain 3 ERBlet envelope + Zone-3 `logsumexp` soft crest)

use crate::error::TrainError;
use crate::losses::fft::PairedFftWorkspace;
use crate::losses::noise_floor::{smooth_excess_sq, snr_weight};
use crate::perceptual::erblet::{
    ErbletStereoGrads, ErbletStereoOutputs, MinPhaseErbletBank, N_ERB_BANDS,
};
use crate::perceptual::loss::cache::{UattLossCache, soft_crest_from_pows};
use crate::perceptual::loss::dual_weights::{ULTRA_PHI_EX_EPS_SQ, UattDualDomain};
use crate::perceptual::loss::repeatability_excess::phi_ex_and_deriv;
use crate::perceptual::rba::{N_ZONES, RBA_CELLS, RbaConfig, RbaWorkspace, rba_loss_and_vjp};
use crate::perceptual::registers::{RegisterBank, RegisterWorkspace, eval_5view_skew_loss_and_vjp};

/// Evaluates Domain 7 coherence-gated waveform `PhaseLock` (always unweighted in `raw_phase`) +
/// Domain 8 `< 20 Hz` / `> 20 kHz` OOB excess on global spectra `out.spec_{l,r}` with exact VJP.
/// Returns `(raw_phase, weighted_phase, raw_oob, weighted_oob)`.
#[must_use]
pub fn eval_phase_lock_and_oob_vjp(
    cache: &UattLossCache,
    out: &ErbletStereoOutputs,
    w_phase: f64,
    w_oob: f64,
    mut grads_opt: Option<&mut ErbletStereoGrads>,
) -> (f64, f64, f64, f64) {
    let mut raw_phase = 0.0_f64;
    let mut raw_oob = 0.0_f64;
    let bin_noise = cache.glob_bin_noise;

    if !cache.glob_inband_bins.is_empty() {
        let mut reg_err = [0.0_f64; 3];
        for (idx, &k) in cache.glob_inband_bins.iter().enumerate() {
            let r = cache.glob_inband_region[idx];
            let dl_re = out.spec_l_re[k] - cache.glob_spec_l_re[k];
            let dl_im = out.spec_l_im[k] - cache.glob_spec_l_im[k];
            let pe = if cache.is_stereo {
                let dr_re = out.spec_r_re[k] - cache.glob_spec_r_re[k];
                let dr_im = out.spec_r_im[k] - cache.glob_spec_r_im[k];
                0.5 * (dl_re * dl_re + dl_im * dl_im + dr_re * dr_re + dr_im * dr_im)
            } else {
                dl_re * dl_re + dl_im * dl_im
            };
            reg_err[r] += pe;
        }
        let mut reg_ws = [0.0_f64; 3];
        let mut w_sum = 0.0_f64;
        let mut max_ramp = 0.0_f64;
        for r in 0..3 {
            if cache.glob_region_bins[r] > 0
                && cache.glob_region_sig[r] > 0.0
                && cache.reg_coh_weight[r] > 0.0
            {
                let n_r = (cache.glob_region_bins[r] as f64) * bin_noise;
                let ws = snr_weight(cache.glob_region_sig[r], n_r) * cache.reg_coh_weight[r];
                if ws > 0.0 {
                    reg_ws[r] = ws;
                    w_sum += ws;
                    max_ramp = max_ramp.max(cache.reg_coh_ramp[r]);
                }
            }
        }
        let inv_w = if w_sum > 1.0e-12 && max_ramp > 0.0 {
            max_ramp / w_sum
        } else {
            0.0
        };
        if inv_w > 0.0 {
            let mut reg_g = [0.0_f64; 3];
            let eps_phase = ULTRA_PHI_EX_EPS_SQ[UattDualDomain::PhaseLock as usize];
            for r in 0..3 {
                if reg_ws[r] <= 0.0 {
                    continue;
                }
                let n_r = (cache.glob_region_bins[r] as f64) * bin_noise;
                let rep_e_r = cache.reg_rep_noise_e[r];
                let denom = (cache.glob_region_sig[r] + n_r + rep_e_r).max(1.0e-18);
                let res_sq = reg_err[r] / denom;
                let ext_ratio = if cache.has_external_noise {
                    (n_r / denom).min(0.25)
                } else {
                    0.0
                };
                let (ex, dex) = if rep_e_r > 0.0 {
                    let rep_ratio = (rep_e_r / denom).min(0.99);
                    phi_ex_and_deriv(res_sq, ext_ratio.max(rep_ratio), eps_phase)
                } else {
                    smooth_excess_sq(res_sq, ext_ratio)
                };
                let c = inv_w * reg_ws[r];
                raw_phase += c * ex;
                reg_g[r] = w_phase * c * dex / denom;
            }
            if w_phase != 0.0
                && let Some(g) = grads_opt.as_deref_mut()
            {
                for (idx, &k) in cache.glob_inband_bins.iter().enumerate() {
                    let g_res = reg_g[cache.glob_inband_region[idx]];
                    if g_res == 0.0 {
                        continue;
                    }
                    let dl_re = out.spec_l_re[k] - cache.glob_spec_l_re[k];
                    let dl_im = out.spec_l_im[k] - cache.glob_spec_l_im[k];
                    if cache.is_stereo {
                        let dr_re = out.spec_r_re[k] - cache.glob_spec_r_re[k];
                        let dr_im = out.spec_r_im[k] - cache.glob_spec_r_im[k];
                        g.spec_l_re[k] += g_res * dl_re;
                        g.spec_l_im[k] += g_res * dl_im;
                        g.spec_r_re[k] += g_res * dr_re;
                        g.spec_r_im[k] += g_res * dr_im;
                    } else {
                        g.spec_l_re[k] += 2.0 * g_res * dl_re;
                        g.spec_l_im[k] += 2.0 * g_res * dl_im;
                    }
                }
            }
        }
    }

    if w_oob != 0.0 {
        let need_grad = grads_opt.is_some();
        let mut oob_bin_grads: Vec<(usize, f64)> = if need_grad {
            Vec::with_capacity(cache.glob_oob_bins.len() + cache.glob_stopband_bins.len())
        } else {
            Vec::new()
        };
        if !cache.glob_oob_bins.is_empty() {
            let inv_oob = 1.0 / (cache.glob_oob_bins.len() as f64);
            for &k in &cache.glob_oob_bins {
                let pl = out.spec_l_re[k] * out.spec_l_re[k] + out.spec_l_im[k] * out.spec_l_im[k];
                let pr = out.spec_r_re[k] * out.spec_r_re[k] + out.spec_r_im[k] * out.spec_r_im[k];
                let pm = 0.5 * (pl + pr);
                let thr = (cache.glob_pow_tgt[k]
                    + if cache.has_external_noise {
                        bin_noise
                    } else {
                        0.0
                    })
                .max(bin_noise)
                .max(1.0e-18);
                if pm > thr {
                    let norm = (cache.glob_pow_tgt[k] + cache.glob_oob_scale)
                        .max(bin_noise)
                        .max(1.0e-18);
                    let d = (pm - thr) / norm;
                    let denom_d = 1.0 + d;
                    let ex = (d * d) / denom_d;
                    raw_oob += inv_oob * ex;
                    if need_grad {
                        let dex_dd = d * (d + 2.0) / (denom_d * denom_d);
                        oob_bin_grads.push((k, w_oob * inv_oob * dex_dd / norm));
                    }
                }
            }
        }
        if !cache.glob_stopband_bins.is_empty() {
            let inv_stop = 1.0 / (cache.glob_stopband_bins.len() as f64);
            for &(k, thr, norm) in &cache.glob_stopband_bins {
                let pl = out.spec_l_re[k] * out.spec_l_re[k] + out.spec_l_im[k] * out.spec_l_im[k];
                let pr = out.spec_r_re[k] * out.spec_r_re[k] + out.spec_r_im[k] * out.spec_r_im[k];
                let pm = 0.5 * (pl + pr);
                if pm > thr {
                    let d = (pm - thr) / norm;
                    let denom_d = 1.0 + d;
                    let ex = (d * d) / denom_d;
                    raw_oob += inv_stop * ex;
                    if need_grad {
                        let dex_dd = d * (d + 2.0) / (denom_d * denom_d);
                        oob_bin_grads.push((k, w_oob * inv_stop * dex_dd / norm));
                    }
                }
            }
        }
        let (ex_oob, dphi_oob) = phi_ex_and_deriv(
            raw_oob,
            cache.floors.f_sq[UattDualDomain::Oob as usize],
            cache.floors.eps_s_sq[UattDualDomain::Oob as usize],
        );
        if let Some(g) = grads_opt {
            for (k, g_pm_raw) in oob_bin_grads {
                let g_pm = dphi_oob * g_pm_raw;
                g.spec_l_re[k] += g_pm * out.spec_l_re[k];
                g.spec_l_im[k] += g_pm * out.spec_l_im[k];
                g.spec_r_re[k] += g_pm * out.spec_r_re[k];
                g.spec_r_im[k] += g_pm * out.spec_r_im[k];
            }
        }
        return (raw_phase, w_phase * raw_phase, raw_oob, w_oob * ex_oob);
    }

    (raw_phase, w_phase * raw_phase, raw_oob, 0.0)
}

/// Pair of `(raw, weighted)` perceptual term values.
pub type TermPair = (f64, f64);
/// Output of [`eval_ltas_and_rba_vjp`]: `(ltas_pair, rba_pair, rba_weights)`.
pub type LtasRbaEvalResult = (TermPair, TermPair, [f64; RBA_CELLS]);

/// Evaluates Domain 1 `36 x 4` ERB × Zone log-energy loss + `#1 2D-RBA` attention loss with
/// exact VJP into `grads.bands_{l,r}`. Returns `((raw_ltas, w_ltas), (raw_rba, w_rba), rba_weights)`.
pub fn eval_ltas_and_rba_vjp(
    bank: &MinPhaseErbletBank,
    cache: &UattLossCache,
    out: &ErbletStereoOutputs,
    rba_cfg: RbaConfig,
    weights: (f64, f64),
    rba_ws: &mut RbaWorkspace,
    grads_opt: Option<&mut ErbletStereoGrads>,
) -> Result<LtasRbaEvalResult, TrainError> {
    let (w_ltas, w_rba) = weights;
    if w_ltas == 0.0 && w_rba == 0.0 {
        return Ok(((0.0, 0.0), (0.0, 0.0), [0.0; RBA_CELLS]));
    }
    let nb = bank.bands.len().min(N_ERB_BANDS);
    let mut err_cells = [0.0_f64; RBA_CELLS];
    let mut deriv_cells = [0.0_f64; RBA_CELLS];
    let mut cell_w = [0.0_f64; RBA_CELLS];

    for b_idx in 0..nb {
        let b = &bank.bands[b_idx];
        let mp = b.m_phys;
        let bc = &cache.bands[b_idx];
        let f_zones = &cache.band_frame_zone[b_idx];
        let (mlr, mli) = (&out.bands_l_re[b_idx], &out.bands_l_im[b_idx]);
        let (mrr, mri) = (&out.bands_r_re[b_idx], &out.bands_r_im[b_idx]);

        let mut e_m_sum = [0.0_f64; N_ZONES];
        for m in 0..mp {
            let z = f_zones[m];
            let pm = 0.5 * (mlr[m] * mlr[m] + mli[m] * mli[m] + mrr[m] * mrr[m] + mri[m] * mri[m]);
            e_m_sum[z] += pm;
        }
        for z in 0..N_ZONES {
            let c = b_idx * N_ZONES + z;
            let cnt = cache.cell_counts[c];
            if cnt <= 0.0 {
                continue;
            }
            let em = e_m_sum[z] / cnt;
            let et = cache.cell_target_e[c];
            let nf = cache.cell_noise_e[c];
            let dl = (em + nf).ln() - (et + nf).ln();
            let tol = cache.cell_excess_tol(nf / (et + nf));
            let (ex, dex) = smooth_excess_sq(dl * dl, tol);
            err_cells[c] = ex;
            deriv_cells[c] = 2.0 * dl * dex / (em + nf);
            cell_w[c] = bc.w_snr * snr_weight(et, nf);
        }
    }

    let w_sum: f64 = cell_w.iter().sum();
    let inv_w = if w_sum > 1.0e-12 { 1.0 / w_sum } else { 0.0 };
    let mut raw_ltas = 0.0_f64;
    if w_ltas != 0.0 {
        for c in 0..RBA_CELLS {
            raw_ltas += inv_w * cell_w[c] * err_cells[c];
        }
    }
    let (ex_ltas, dphi_ltas) = phi_ex_and_deriv(
        raw_ltas,
        cache.floors.f_sq[UattDualDomain::LtasErb as usize],
        cache.floors.eps_s_sq[UattDualDomain::LtasErb as usize],
    );
    let mut g_cell = [0.0_f64; RBA_CELLS];
    if w_ltas != 0.0 && grads_opt.is_some() {
        let scale = w_ltas * dphi_ltas * inv_w;
        for c in 0..RBA_CELLS {
            g_cell[c] += scale * cell_w[c];
        }
    }

    let mut raw_rba = 0.0_f64;
    let mut ex_rba = 0.0_f64;
    let mut rba_alphas = [0.0_f64; RBA_CELLS];
    if w_rba != 0.0 {
        let mean_y = (cache.cell_target_e.iter().map(|&v| v.max(0.0)).sum::<f64>()
            / (RBA_CELLS as f64))
            .max(1.0e-18);
        let inv_mean_y = 1.0 / mean_y;
        let mut err_rba = [0.0_f64; RBA_CELLS];
        for c in 0..RBA_CELLS {
            err_rba[c] = cache.cell_target_e[c] * err_cells[c];
        }
        let mut g_err_rba = [0.0_f64; RBA_CELLS];
        let (r_val, alphas) = rba_loss_and_vjp(
            &err_rba,
            &cache.cell_target_e,
            &cache.cell_noise_e,
            rba_cfg,
            rba_ws,
            if grads_opt.is_some() {
                Some(&mut g_err_rba)
            } else {
                None
            },
        )?;
        raw_rba = r_val * inv_mean_y;
        let (ex, dphi_rba) = phi_ex_and_deriv(
            raw_rba,
            cache.floors.f_sq[UattDualDomain::Rba as usize],
            cache.floors.eps_s_sq[UattDualDomain::Rba as usize],
        );
        ex_rba = ex;
        rba_alphas = alphas;
        if grads_opt.is_some() {
            let scale = w_rba * dphi_rba * inv_mean_y;
            for c in 0..RBA_CELLS {
                g_cell[c] += scale * g_err_rba[c] * cache.cell_target_e[c];
            }
        }
    }

    if let Some(grads) = grads_opt {
        for b_idx in 0..nb {
            let b = &bank.bands[b_idx];
            let mp = b.m_phys;
            let f_zones = &cache.band_frame_zone[b_idx];
            let (mlr, mli) = (&out.bands_l_re[b_idx], &out.bands_l_im[b_idx]);
            let (mrr, mri) = (&out.bands_r_re[b_idx], &out.bands_r_im[b_idx]);
            let (gmlr, gmli) = (&mut grads.bands_l_re[b_idx], &mut grads.bands_l_im[b_idx]);
            let (gmrr, gmri) = (&mut grads.bands_r_re[b_idx], &mut grads.bands_r_im[b_idx]);
            for m in 0..mp {
                let c = b_idx * N_ZONES + f_zones[m];
                let cnt = cache.cell_counts[c];
                if cnt > 0.0 && g_cell[c] != 0.0 {
                    let g_pm = g_cell[c] * deriv_cells[c] / cnt;
                    gmlr[m] += g_pm * mlr[m];
                    gmli[m] += g_pm * mli[m];
                    gmrr[m] += g_pm * mrr[m];
                    gmri[m] += g_pm * mri[m];
                }
            }
        }
    }

    Ok((
        (raw_ltas, w_ltas * ex_ltas),
        (raw_rba, w_rba * ex_rba),
        rba_alphas,
    ))
}

/// Evaluates Domain 2a excited `~12 Hz` narrowband log-power residual + exact VJP into `grads.spec`.
/// Returns `(raw_harm, weighted_harm)`.
#[must_use]
pub fn eval_harm_fine_vjp(
    cache: &UattLossCache,
    out: &ErbletStereoOutputs,
    weight: f64,
    grads_opt: Option<&mut ErbletStereoGrads>,
) -> (f64, f64) {
    if weight == 0.0 || cache.harm_groups.is_empty() {
        return (0.0, 0.0);
    }
    let w_tot: f64 = cache.harm_groups.iter().map(|g| g.3).sum();
    if w_tot <= 1.0e-12 {
        return (0.0, 0.0);
    }
    let inv_w = 1.0 / w_tot;
    let bin_noise = cache.glob_bin_noise;
    let mut raw_tot = 0.0_f64;
    let need_grad = grads_opt.is_some();
    let mut group_g = if need_grad {
        Vec::with_capacity(cache.harm_groups.len())
    } else {
        Vec::new()
    };

    for &(k0, k1, pt_g, ws) in &cache.harm_groups {
        let mut pm_g = 0.0_f64;
        for k in k0..k1 {
            let pl = out.spec_l_re[k] * out.spec_l_re[k] + out.spec_l_im[k] * out.spec_l_im[k];
            let pr = out.spec_r_re[k] * out.spec_r_re[k] + out.spec_r_im[k] * out.spec_r_im[k];
            pm_g += 0.5 * (pl + pr);
        }
        let ng = bin_noise * ((k1 - k0) as f64);
        let dl = (pm_g + ng).ln() - (pt_g + ng).ln();
        let tol = cache.cell_excess_tol(ng / (pt_g + ng));
        let (ex, dex) = smooth_excess_sq(dl * dl, tol);
        let c = inv_w * ws;
        raw_tot += c * ex;
        if need_grad {
            group_g.push((k0, k1, c * 2.0 * dl * dex / (pm_g + ng)));
        }
    }

    let (ex_h, dphi_h) = phi_ex_and_deriv(
        raw_tot,
        cache.floors.f_sq[UattDualDomain::HarmFine as usize],
        cache.floors.eps_s_sq[UattDualDomain::HarmFine as usize],
    );
    if let Some(g) = grads_opt {
        let scale = weight * dphi_h;
        for (k0, k1, g_pm_raw) in group_g {
            let g_pm = scale * g_pm_raw;
            for k in k0..k1 {
                g.spec_l_re[k] += g_pm * out.spec_l_re[k];
                g.spec_l_im[k] += g_pm * out.spec_l_im[k];
                g.spec_r_re[k] += g_pm * out.spec_r_re[k];
                g.spec_r_im[k] += g_pm * out.spec_r_im[k];
            }
        }
    }
    (raw_tot, weight * ex_h)
}

/// Evaluates Domain 2b `(1 - gamma^2)`-gated `5-View` `Skew_amp + Skew_slope` on active Mid
/// waveform with exact VJP split into `(grad_time_l, grad_time_r)` and `grads.spec_{l,r}`.
/// Returns `(raw_skew, weighted_skew)`.
pub fn eval_skew_5view_vjp(
    banks: (&MinPhaseErbletBank, &RegisterBank),
    cache: &UattLossCache,
    model_lr: (&[f64], &[f64]),
    out: &ErbletStereoOutputs,
    weight: f64,
    work: (&mut RegisterWorkspace, &mut PairedFftWorkspace),
    mut grads_spec_opt: Option<(&mut ErbletStereoGrads, &mut [f64], &mut [f64])>,
) -> Result<(f64, f64), TrainError> {
    let (bank, reg_bank) = banks;
    let (ws, fft_ws) = work;
    if weight == 0.0 || cache.sig_len < 4 {
        return Ok((0.0, 0.0));
    }
    let sig_len = cache.sig_len;
    let half = bank.n_fft / 2 + 1;
    let (ml, mr) = model_lr;
    let mut mid_t = vec![0.0_f64; sig_len];
    let mut mid_re = vec![0.0_f64; half];
    let mut mid_im = vec![0.0_f64; half];
    for i in 0..sig_len {
        mid_t[i] = 0.5 * (ml[i] + mr[i]);
    }
    for k in 0..half {
        mid_re[k] = 0.5 * (out.spec_l_re[k] + out.spec_r_re[k]);
        mid_im[k] = 0.5 * (out.spec_l_im[k] + out.spec_r_im[k]);
    }

    let need_grad = grads_spec_opt.is_some();
    let mut g_mid_t = if need_grad {
        vec![0.0_f64; sig_len]
    } else {
        Vec::new()
    };
    let mut g_mid_re = if need_grad {
        vec![0.0_f64; half]
    } else {
        Vec::new()
    };
    let mut g_mid_im = if need_grad {
        vec![0.0_f64; half]
    } else {
        Vec::new()
    };

    let raw_val = eval_5view_skew_loss_and_vjp(
        reg_bank,
        (&bank.plan_global, fft_ws),
        (&mid_t, &mid_re, &mid_im),
        &cache.active_mask,
        (&cache.tgt_skew_amp, &cache.tgt_skew_slope),
        (cache.skew_gate, ws),
        if need_grad {
            Some((&mut g_mid_t, &mut g_mid_re, &mut g_mid_im))
        } else {
            None
        },
    )?;

    let (ex_s, dphi_s) = phi_ex_and_deriv(
        raw_val,
        cache.floors.f_sq[UattDualDomain::Skew5View as usize],
        cache.floors.eps_s_sq[UattDualDomain::Skew5View as usize],
    );

    if let Some((grads, g_tl, g_tr)) = grads_spec_opt.as_mut() {
        let scale = weight * dphi_s;
        for i in 0..sig_len {
            let gt = 0.5 * scale * g_mid_t[i];
            g_tl[i] += gt;
            g_tr[i] += gt;
        }
        for k in 0..half {
            let gr = 0.5 * scale * g_mid_re[k];
            let gi = 0.5 * scale * g_mid_im[k];
            grads.spec_l_re[k] += gr;
            grads.spec_l_im[k] += gi;
            grads.spec_r_re[k] += gr;
            grads.spec_r_im[k] += gi;
        }
    }
    Ok((raw_val, weight * ex_s))
}

fn eval_dyn_env_and_crest_inner(
    bank: &MinPhaseErbletBank,
    cache: &UattLossCache,
    model_lr: (&[f64], &[f64]),
    out: &ErbletStereoOutputs,
    grad_scale: f64,
    mut grads_opt: Option<(&mut ErbletStereoGrads, &mut [f64], &mut [f64])>,
) -> f64 {
    let nb = bank.bands.len();
    let w_sum: f64 = cache.bands.iter().map(|b| b.w_snr).sum();
    let inv_w = if w_sum > 1.0e-12 { 1.0 / w_sum } else { 0.0 };
    let mut tot = 0.0_f64;

    if inv_w > 0.0 {
        for b_idx in 0..nb {
            let bc = &cache.bands[b_idx];
            if bc.w_snr <= 0.0 {
                continue;
            }
            let mp = bank.bands[b_idx].m_phys;
            let inv_mp = 1.0 / (mp.max(1) as f64);
            let coeff = 0.85 * inv_w * bc.w_snr * inv_mp;
            let (mlr, mli) = (&out.bands_l_re[b_idx], &out.bands_l_im[b_idx]);
            let (mrr, mri) = (&out.bands_r_re[b_idx], &out.bands_r_im[b_idx]);
            for m in 0..mp {
                let pm =
                    0.5 * (mlr[m] * mlr[m] + mli[m] * mli[m] + mrr[m] * mrr[m] + mri[m] * mri[m]);
                let p_eff = bc.pow_tgt[m] + pm;
                let denom = p_eff + 4.0 * bc.band_floor;
                if denom <= 0.0 || p_eff <= 1.0e-4 * bc.band_floor {
                    continue;
                }
                let frame_w = p_eff / denom;
                let dl = (pm + bc.band_floor).ln() - bc.log_pow_tgt[m];
                let tol = cache.cell_excess_tol(bc.band_floor / (bc.pow_tgt[m] + bc.band_floor));
                let (ex, dex) = smooth_excess_sq(dl * dl, tol);
                tot += coeff * frame_w * ex;
                if let Some((grads, _, _)) = grads_opt.as_mut() {
                    let dframe_dpm = (4.0 * bc.band_floor) / (denom * denom);
                    let dex_dpm = 2.0 * dl * dex / (pm + bc.band_floor);
                    let g_pm = grad_scale * coeff * (dframe_dpm * ex + frame_w * dex_dpm);
                    grads.bands_l_re[b_idx][m] += g_pm * mlr[m];
                    grads.bands_l_im[b_idx][m] += g_pm * mli[m];
                    grads.bands_r_re[b_idx][m] += g_pm * mrr[m];
                    grads.bands_r_im[b_idx][m] += g_pm * mri[m];
                }
            }
        }
    }

    if cache.has_zone3 {
        let (ml, mr) = model_lr;
        let z3_idx: Vec<usize> = (0..cache.sig_len)
            .filter(|&i| cache.sample_zone[i] == 3)
            .collect();
        let z3_pows: Vec<f64> = z3_idx
            .iter()
            .map(|&i| 0.5 * (ml[i] * ml[i] + mr[i] * mr[i]))
            .collect();
        let crest_m = soft_crest_from_pows(&z3_pows);
        let diff = crest_m - cache.zone3_crest_tgt;
        let w_c = 0.15;
        tot += 0.5 * w_c * diff * diff;
        if let Some((_, g_tl, g_tr)) = grads_opt.as_mut() {
            let eps = 1.0e-12_f64;
            let alpha = 4.0_f64;
            let mut mx = f64::NEG_INFINITY;
            let mut mean_p = 0.0_f64;
            for &p in &z3_pows {
                let lp = (p + eps).ln();
                if lp > mx {
                    mx = lp;
                }
                mean_p += p;
            }
            let k_len = z3_pows.len() as f64;
            mean_p = (mean_p / k_len) + eps;
            let mut sum_exp = 0.0_f64;
            for &p in &z3_pows {
                sum_exp += (alpha * ((p + eps).ln() - mx)).exp();
            }
            let g_crest = grad_scale * w_c * diff;
            for (pos, &i) in z3_idx.iter().enumerate() {
                let p = z3_pows[pos];
                let w = (alpha * ((p + eps).ln() - mx)).exp() / sum_exp;
                let g_p = g_crest * (w / (p + eps) - 1.0 / (k_len * mean_p));
                g_tl[i] += g_p * ml[i];
                g_tr[i] += g_p * mr[i];
            }
        }
    }

    tot
}

/// Evaluates Domain 3 ERBlet log-envelope dynamics + Zone-3 `logsumexp` soft crest with exact VJP.
/// Returns `(raw_dyn_env, weighted_dyn_env)`.
#[must_use]
pub fn eval_dyn_env_and_crest_vjp(
    bank: &MinPhaseErbletBank,
    cache: &UattLossCache,
    model_lr: (&[f64], &[f64]),
    out: &ErbletStereoOutputs,
    weight: f64,
    grads_opt: Option<(&mut ErbletStereoGrads, &mut [f64], &mut [f64])>,
) -> (f64, f64) {
    if weight == 0.0 {
        return (0.0, 0.0);
    }
    let f_sq = cache.floors.f_sq[UattDualDomain::DynEnv as usize];
    let eps_sq = cache.floors.eps_s_sq[UattDualDomain::DynEnv as usize];
    if f_sq <= 0.0 || grads_opt.is_none() {
        let raw = eval_dyn_env_and_crest_inner(bank, cache, model_lr, out, weight, grads_opt);
        let (ex, _) = phi_ex_and_deriv(raw, f_sq, eps_sq);
        return (raw, weight * ex);
    }
    let raw = eval_dyn_env_and_crest_inner(bank, cache, model_lr, out, 0.0, None);
    let (ex, dphi) = phi_ex_and_deriv(raw, f_sq, eps_sq);
    let _ = eval_dyn_env_and_crest_inner(bank, cache, model_lr, out, weight * dphi, grads_opt);
    (raw, weight * ex)
}

#[cfg(test)]
mod tests {
    use super::super::{SharedUattLossEvaluator, UattLossConfig, UattLossWeights};
    use crate::solver::model::StereoTrainingPairs;

    #[test]
    fn test_dyn_env_vjp_quiet_band_excitation_and_central_fd_parity() {
        let n = 4_096_usize;
        let sr = 48_000.0_f64;
        // Input & target contain only 200 Hz (leaving high-frequency ERB bands quiet: pow_tgt ~ 0).
        let tgt_l: Vec<f64> = (0..n)
            .map(|t| 0.25 * (core::f64::consts::TAU * 200.0 * (t as f64) / sr).sin())
            .collect();
        let tgt_r: Vec<f64> = (0..n)
            .map(|t| 0.20 * (core::f64::consts::TAU * 200.0 * (t as f64) / sr + 0.4).sin())
            .collect();
        // Model output injects spurious 3.6 kHz energy into the quiet band (pm > 2 * band_floor).
        let mdl_l: Vec<f64> = (0..n)
            .map(|t| {
                let sec = (t as f64) / sr;
                tgt_l[t] + 0.04 * (core::f64::consts::TAU * 3_600.0 * sec).sin()
            })
            .collect();
        let mdl_r: Vec<f64> = (0..n)
            .map(|t| {
                let sec = (t as f64) / sr;
                tgt_r[t] + 0.03 * (core::f64::consts::TAU * 3_600.0 * sec + 0.2).sin()
            })
            .collect();

        let eval = SharedUattLossEvaluator::from_stereo_pairs_and_repeatability(
            StereoTrainingPairs {
                in_l: &tgt_l,
                in_r: &tgt_r,
                target_l: &tgt_l,
                target_r: &tgt_r,
            },
            None,
            None,
            UattLossConfig {
                sample_rate_hz: sr,
                warmup: 64,
                ..UattLossConfig::default()
            },
        )
        .unwrap();
        let w = UattLossWeights {
            w_dyn_env: 1.0,
            ..UattLossWeights::zero()
        };
        let mut gl = vec![0.0_f64; n];
        let mut gr = vec![0.0_f64; n];
        let bd = eval
            .eval_and_adjoint(&mdl_l, &mdl_r, &w, Some(&mut gl), Some(&mut gr))
            .unwrap();
        assert!(
            bd.dyn_env > 1.0e-4,
            "expected nonzero dyn_env loss in quiet band with pm > 2 * band_floor, got {}",
            bd.dyn_env
        );

        let eps = 1.0e-6_f64;
        for &idx in &[512_usize, 1_536, 2_560, 3_200] {
            let mut lp = mdl_l.clone();
            let mut lm = mdl_l.clone();
            lp[idx] += eps;
            lm[idx] -= eps;
            let fp = eval
                .eval_and_adjoint(&lp, &mdl_r, &w, None, None)
                .unwrap()
                .total;
            let fm = eval
                .eval_and_adjoint(&lm, &mdl_r, &w, None, None)
                .unwrap()
                .total;
            let fd = (fp - fm) / (2.0 * eps);
            let rel_err = (gl[idx] - fd).abs() / fd.abs().max(1.0);
            assert!(
                rel_err < 1.0e-6,
                "quiet-band dyn_env VJP central FD mismatch at {idx}: analytic={} fd={} rel={rel_err}",
                gl[idx],
                fd
            );
        }
    }
}
