//! Domain 5 ERBlet Instantaneous-Frequency Phasor + `Spin ±` Cross-Band Lag Flux VJP
//! (`terms_temporal::fm_spin`).

use crate::losses::noise_floor::smooth_excess_sq;
use crate::perceptual::erblet::{ErbletStereoGrads, ErbletStereoOutputs, MinPhaseErbletBank};
use crate::perceptual::loss::cache::{MACRO_SLOW_MOD_MIN_DURATION_SEC, UattLossCache};
use crate::perceptual::loss::dual_weights::UattDualDomain;
use crate::perceptual::loss::repeatability_excess::phi_ex_and_deriv;

use super::{accum_pow_grad, band_frame_pow};

#[inline]
fn smooth_signed_sqrt_and_deriv(x: f64) -> (f64, f64) {
    let u = x * x + 1.0;
    let u_q = u.powf(0.25);
    (x / u_q, (0.5 * x * x + 1.0) / (u * u_q))
}

pub(super) fn eval_fm_spin_parts(
    bank: &MinPhaseErbletBank,
    cache: &UattLossCache,
    out: &ErbletStereoOutputs,
    grad_scale: f64,
    mut grads_opt: Option<&mut ErbletStereoGrads>,
) -> (f64, f64) {
    let nb = bank.bands.len();
    let mut tot_if = 0.0_f64;
    let mut tot_spin = 0.0_f64;
    let w_if = 0.6;
    let w_spin = 0.4;

    let mut gate_sums = vec![0.0_f64; nb];
    let mut w_if_sum = 0.0_f64;
    for b_idx in 0..nb {
        let fc = bank.bands[b_idx].fc_hz;
        let bc = &cache.bands[b_idx];
        let mp = bank.bands[b_idx].m_phys;
        if !(120.0..=6_000.0).contains(&fc) || bc.w_snr <= 0.0 || mp < 2 {
            continue;
        }
        let gsum: f64 = bc.if_phasor_tgt.iter().map(|&(_, _, g)| g).sum();
        if gsum > 1.0e-12 {
            gate_sums[b_idx] = gsum;
            w_if_sum += bc.w_snr;
        }
    }

    if w_if_sum > 1.0e-12 {
        let inv_w_if = 1.0 / w_if_sum;
        let rad_to_cents = 1_200.0 / (core::f64::consts::TAU * core::f64::consts::LN_2);
        for b_idx in 0..nb {
            let gsum = gate_sums[b_idx];
            if gsum <= 1.0e-12 {
                continue;
            }
            let b = &bank.bands[b_idx];
            let bc = &cache.bands[b_idx];
            let mp = b.m_phys;
            let zones = &cache.band_frame_zone[b_idx];
            let blk_len =
                ((0.032 * b.fs_band_hz).round() as usize).clamp(1, mp.saturating_sub(1).max(1));
            let cents_per_rad = rad_to_cents * (b.fs_band_hz / b.fc_hz.max(1.0));
            let scale = cents_per_rad * (0.15 / 4.0);
            let coeff = w_if * inv_w_if * bc.w_snr * (scale * scale) / gsum;
            let (mlr, mli) = (&out.bands_l_re[b_idx], &out.bands_l_im[b_idx]);
            let (mrr, mri) = (&out.bands_r_re[b_idx], &out.bands_r_im[b_idx]);

            let mut m_start = 1_usize;
            for &(tr, ti, gate) in &bc.if_phasor_tgt {
                let m_end = (m_start + blk_len).min(mp);
                if gate > 0.0 {
                    let (mut br, mut bi, mut cnt) = (0.0_f64, 0.0_f64, 0.0_f64);
                    for m in m_start..m_end {
                        let p_pair = 0.5 * (bc.pow_tgt[m] + bc.pow_tgt[m - 1]);
                        if zones[m] >= 1 && zones[m - 1] >= 1 && p_pair > 16.0 * bc.band_floor {
                            br += mlr[m] * mlr[m - 1]
                                + mli[m] * mli[m - 1]
                                + mrr[m] * mrr[m - 1]
                                + mri[m] * mri[m - 1];
                            bi += mli[m] * mlr[m - 1] - mlr[m] * mli[m - 1] + mri[m] * mrr[m - 1]
                                - mrr[m] * mri[m - 1];
                            cnt += 1.0;
                        }
                    }
                    if cnt > 0.0 {
                        let eps = cnt * bc.band_floor;
                        let eps2 = eps * eps;
                        let norm_sq = br * br + bi * bi + eps2;
                        let norm = norm_sq.sqrt();
                        let dur = br / norm - tr;
                        let dui = bi / norm - ti;
                        let d_sq = dur * dur + dui * dui;
                        let (ex, dex) = smooth_excess_sq(d_sq, 0.0);
                        let c_m = coeff * gate;
                        tot_if += c_m * ex;

                        if let Some(g) = grads_opt.as_deref_mut() {
                            let g_ur = grad_scale * c_m * dex * 2.0 * dur;
                            let g_ui = grad_scale * c_m * dex * 2.0 * dui;
                            let inv_norm3 = 1.0 / (norm_sq * norm);
                            let g_cr = (g_ur * (bi * bi + eps2) - g_ui * br * bi) * inv_norm3;
                            let g_ci = (g_ui * (br * br + eps2) - g_ur * br * bi) * inv_norm3;
                            for m in m_start..m_end {
                                let p_pair = 0.5 * (bc.pow_tgt[m] + bc.pow_tgt[m - 1]);
                                if zones[m] >= 1
                                    && zones[m - 1] >= 1
                                    && p_pair > 16.0 * bc.band_floor
                                {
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
                    }
                }
                m_start = m_end;
            }
        }
    }

    if nb >= 2
        && cache.max_m_phys >= 2
        && cache.mask_slow_modulation_below_hz <= 0.0
        && cache.duration_sec() >= MACRO_SLOW_MOD_MIN_DURATION_SEC
    {
        let spin_floor = (1.0e-3
            * (cache.bands.iter().map(|b| b.mean_pow_tgt).sum::<f64>() / (nb.max(1) as f64)))
            .max(1.0e-18);
        let db_scale = 10.0 / core::f64::consts::LN_10;
        let need_grad = grads_opt.is_some();
        let mut pows: Vec<Vec<f64>> = Vec::with_capacity(nb);
        let mut s_mod: Vec<Vec<f64>> = Vec::with_capacity(nb);
        let mut band_act_cnt = vec![0_usize; nb];
        let mut g_s: Vec<Vec<f64>> = Vec::with_capacity(nb);
        for b_idx in 0..nb {
            let mp = bank.bands[b_idx].m_phys;
            let zones = &cache.band_frame_zone[b_idx];
            let mut p_b = Vec::with_capacity(mp);
            let mut s_b = vec![0.0_f64; mp];
            let (mut sum_db, mut cnt_db) = (0.0_f64, 0_usize);
            for m in 0..mp {
                let p = band_frame_pow(out, b_idx, m);
                p_b.push(p);
                if zones[m] >= 1 {
                    let db = db_scale * (p + spin_floor).max(1.0e-18).ln();
                    s_b[m] = db;
                    sum_db += db;
                    cnt_db += 1;
                }
            }
            if cnt_db > 0 {
                let mean_db = sum_db / (cnt_db as f64);
                for m in 0..mp {
                    if zones[m] >= 1 {
                        s_b[m] -= mean_db;
                    }
                }
            }
            band_act_cnt[b_idx] = cnt_db;
            pows.push(p_b);
            s_mod.push(s_b);
            g_s.push(if need_grad {
                vec![0.0_f64; mp]
            } else {
                Vec::new()
            });
        }

        let mut active_pairs: Vec<(usize, usize, f64, f64, f64)> = Vec::new();
        let mut sum_w_ab = 0.0_f64;
        for b_idx in 0..(nb - 1) {
            let w_ab = (cache.bands[b_idx].w_snr * cache.bands[b_idx + 1].w_snr).sqrt();
            if w_ab <= 0.05 {
                continue;
            }
            let mp = bank.bands[b_idx].m_phys.min(bank.bands[b_idx + 1].m_phys);
            let za = &cache.band_frame_zone[b_idx];
            let zb = &cache.band_frame_zone[b_idx + 1];
            for lag in 1..=3 {
                if mp <= lag {
                    continue;
                }
                let (mut flux_sum, mut act_cnt) = (0.0_f64, 0.0_f64);
                for m in lag..mp {
                    if za[m] >= 1 && za[m - lag] >= 1 && zb[m] >= 1 && zb[m - lag] >= 1 {
                        flux_sum += s_mod[b_idx][m] * s_mod[b_idx + 1][m - lag]
                            - s_mod[b_idx][m - lag] * s_mod[b_idx + 1][m];
                        act_cnt += 1.0;
                    }
                }
                if act_cnt >= 4.0 {
                    active_pairs.push((b_idx, lag, w_ab, act_cnt, flux_sum));
                    sum_w_ab += w_ab;
                }
            }
        }

        if sum_w_ab > 1.0e-12 {
            for (b_idx, lag, w_ab, act_cnt, flux_sum) in active_pairs {
                let coeff = w_spin * w_ab / sum_w_ab;
                let (sm, dsm) = smooth_signed_sqrt_and_deriv(flux_sum / act_cnt);
                let diff = sm - cache.spin_flux_tgt[b_idx * 3 + (lag - 1)];
                let (ex, dex) = smooth_excess_sq(diff * diff, 0.0);
                tot_spin += coeff * ex;
                if need_grad {
                    let mp = bank.bands[b_idx].m_phys.min(bank.bands[b_idx + 1].m_phys);
                    let za = &cache.band_frame_zone[b_idx];
                    let zb = &cache.band_frame_zone[b_idx + 1];
                    let g_flux = grad_scale * coeff * 2.0 * diff * dex * dsm / act_cnt;
                    for m in lag..mp {
                        if za[m] >= 1 && za[m - lag] >= 1 && zb[m] >= 1 && zb[m - lag] >= 1 {
                            g_s[b_idx][m] += g_flux * s_mod[b_idx + 1][m - lag];
                            g_s[b_idx][m - lag] -= g_flux * s_mod[b_idx + 1][m];
                            g_s[b_idx + 1][m - lag] += g_flux * s_mod[b_idx][m];
                            g_s[b_idx + 1][m] -= g_flux * s_mod[b_idx][m - lag];
                        }
                    }
                }
            }
            if let Some(g) = grads_opt {
                for b_idx in 0..nb {
                    let cnt = band_act_cnt[b_idx];
                    if cnt == 0 {
                        continue;
                    }
                    let mean_g = g_s[b_idx].iter().sum::<f64>() / (cnt as f64);
                    let zones = &cache.band_frame_zone[b_idx];
                    for (m, &z) in zones.iter().enumerate().take(bank.bands[b_idx].m_phys) {
                        if z >= 1 {
                            let g_p = (g_s[b_idx][m] - mean_g) * db_scale
                                / (pows[b_idx][m] + spin_floor).max(1.0e-18);
                            if g_p != 0.0 {
                                accum_pow_grad(out, g, b_idx, m, g_p);
                            }
                        }
                    }
                }
            }
        }
    }

    (tot_if, tot_spin)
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
        let (rif, rspin) = eval_fm_spin_parts(bank, cache, out, weight, grads_opt);
        let raw = rif + rspin;
        let (ex, _) = phi_ex_and_deriv(raw, f_sq, eps_sq);
        return (raw, weight * ex);
    }
    let (rif, rspin) = eval_fm_spin_parts(bank, cache, out, 0.0, None);
    let raw = rif + rspin;
    let (ex, dphi) = phi_ex_and_deriv(raw, f_sq, eps_sq);
    let _ = eval_fm_spin_parts(bank, cache, out, weight * dphi, grads_opt);
    (raw, weight * ex)
}
