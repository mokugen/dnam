//! Domain 3 ERBlet log-envelope dynamics + Zone-3 `logsumexp` soft crest evaluator and VJP
//! for [`super`].

use crate::losses::noise_floor::smooth_excess_sq;
use crate::perceptual::erblet::{ErbletStereoGrads, ErbletStereoOutputs, MinPhaseErbletBank};
use crate::perceptual::loss::cache::{UattLossCache, soft_crest_from_pows};
use crate::perceptual::loss::dual_weights::UattDualDomain;
use crate::perceptual::loss::repeatability_excess::phi_ex_and_deriv;

fn eval_dyn_env_and_crest_inner(
    bank: &MinPhaseErbletBank,
    cache: &UattLossCache,
    model_lr: (&[f64], &[f64]),
    out: &ErbletStereoOutputs,
    grad_scale: f64,
    mut grads_opt: Option<(&mut ErbletStereoGrads, &mut [f64], &mut [f64])>,
) -> f64 {
    let nb = bank.bands.len();
    let n_excited = cache
        .bands
        .iter()
        .take(nb)
        .filter(|b| b.excited_uatt)
        .count();
    let inv_exc = if n_excited > 0 {
        1.0 / (n_excited as f64)
    } else {
        0.0
    };
    let inv_nb = if nb > 0 { 1.0 / (nb as f64) } else { 0.0 };
    let mut tot = 0.0_f64;

    for b_idx in 0..nb {
        let bc = &cache.bands[b_idx];
        let mp = bank.bands[b_idx].m_phys;
        let is_excited = bc.excited_uatt;
        let (mlr, mli) = (&out.bands_l_re[b_idx], &out.bands_l_im[b_idx]);
        let (mrr, mri) = (&out.bands_r_re[b_idx], &out.bands_r_im[b_idx]);
        if is_excited {
            if inv_exc <= 0.0 {
                continue;
            }
            let coeff = 0.85 * inv_exc / bc.tgt_active_frames.max(1.0);
            for m in 0..mp {
                let pm =
                    0.5 * (mlr[m] * mlr[m] + mli[m] * mli[m] + mrr[m] * mrr[m] + mri[m] * mri[m]);
                let p_eff = bc.pow_tgt[m] + pm;
                let denom = p_eff + 4.0 * bc.band_floor;
                if denom <= 0.0 {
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
        } else if inv_nb > 0.0 {
            let coeff = 0.85 * inv_nb / (mp.max(1) as f64);
            for m in 0..mp {
                let pm =
                    0.5 * (mlr[m] * mlr[m] + mli[m] * mli[m] + mrr[m] * mrr[m] + mri[m] * mri[m]);
                let denom = pm + 4.0 * bc.band_floor;
                if denom <= 0.0 {
                    continue;
                }
                let frame_w = pm / denom;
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
    use super::super::super::{SharedUattLossEvaluator, UattLossConfig, UattLossWeights};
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
