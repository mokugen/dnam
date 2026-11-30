//! Domain 4c Phase-Invariant Diagonal Bispectrum (`Re(A[k]^2 * conj(A[2k])) / M^3`) over
//! ERBlet log-envelope FFTs with exact reverse-mode VJP (`ref[qual.uatt.eight-domains]`).

use crate::error::TrainError;
use crate::losses::fft::{
    PairedFftWorkspace, Radix2FftPlan, paired_real_backward_unwindowed,
    paired_real_forward_unwindowed,
};

/// Precomputed modulation bispectrum FFT plan & Hann window for an ERBlet band.
#[derive(Clone, Debug)]
pub struct BispectrumBandPlan {
    /// Physical ERBlet frames (`m_phys`).
    pub m_phys: usize,
    /// Power-of-two modulation FFT size (`>= 16`).
    pub n_fft: usize,
    /// Maximum modulation harmonic index `k` such that `2 * k < n_fft / 2`.
    pub k_lim: usize,
    /// Hann window weights over `[0..m_phys]`.
    pub window: Vec<f64>,
    /// Pre-allocated FFT plan for `n_fft`.
    pub plan: Radix2FftPlan,
    /// `1.0 / n_fft^3` normalization factor matching `UattDomainMetrics`.
    pub inv_m3: f64,
}

impl BispectrumBandPlan {
    /// Constructs a [`BispectrumBandPlan`] for `m_phys` frames at `fs_band_hz`.
    pub fn new(m_phys: usize, fs_band_hz: f64, f_max_hz: f64) -> Result<Self, TrainError> {
        let mp = m_phys.max(4);
        let n_fft = mp.next_power_of_two().max(16);
        let plan = Radix2FftPlan::new(n_fft)?;
        let df = fs_band_hz.max(1.0) / (n_fft as f64);
        let k_top = ((f_max_hz / df).floor() as usize).min(n_fft / 4);
        let k_lim = k_top.min((n_fft / 2).saturating_sub(1) / 2);
        let mut window = vec![0.0_f64; mp];
        if mp == 1 {
            window[0] = 1.0;
        } else {
            let denom = (mp - 1) as f64;
            for (i, slot) in window.iter_mut().enumerate() {
                *slot = 0.5 * (1.0 - (2.0 * core::f64::consts::PI * (i as f64) / denom).cos());
            }
        }
        Ok(Self {
            m_phys: mp,
            n_fft,
            k_lim,
            window,
            plan,
            inv_m3: 1.0 / (n_fft as f64).powi(3),
        })
    }

    /// Extracts `(Re, Im)` modulation FFT spectrum `[0..2*k_lim + 1]` and centered windowed
    /// envelope `xw[0..m_phys]` for a signal `env[0..m_phys]`.
    pub fn forward_spectrum(
        &self,
        env: &[f64],
        mask: &[f64],
        ws: &mut PairedFftWorkspace,
        spec_re: &mut [f64],
        spec_im: &mut [f64],
    ) -> f64 {
        let mp = self.m_phys.min(env.len()).min(mask.len());
        let wsum: f64 = self.window[..mp]
            .iter()
            .zip(&mask[..mp])
            .map(|(&w, &m)| w * m)
            .sum::<f64>()
            .max(1.0e-12);
        let mean: f64 = (0..mp)
            .map(|i| env[i] * self.window[i] * mask[i])
            .sum::<f64>()
            / wsum;
        let mut xw = vec![0.0_f64; mp];
        for i in 0..mp {
            xw[i] = (env[i] - mean) * self.window[i] * mask[i];
        }
        paired_real_forward_unwindowed(&self.plan, &xw, None, ws, (spec_re, spec_im), None);
        wsum
    }

    /// Computes diagonal bispectrum `B[k] = Re(A[k]^2 * conj(A[2k])) / M^3` for `k in 1..=k_lim`.
    pub fn diagonal_bispectrum(&self, spec_re: &[f64], spec_im: &[f64], out_b: &mut [f64]) {
        for k in 1..=self.k_lim {
            let (r1, i1) = (spec_re[k], spec_im[k]);
            let (r2, i2) = (spec_re[2 * k], spec_im[2 * k]);
            out_b[k - 1] = ((r1 * r1 - i1 * i1) * r2 + (2.0 * r1 * i1) * i2) * self.inv_m3;
        }
    }
}

/// Mutable stereo real/imag ERBlet band slice tuple for bispectrum VJP accumulation.
pub type StereoBandSlicesMut<'a> = (&'a mut [f64], &'a mut [f64], &'a mut [f64], &'a mut [f64]);

/// Evaluates `0.5 * sum_k (B_model[k] - B_target[k])^2` and accumulates exact VJP gradients
/// wrt `(ml_re, ml_im, mr_re, mr_im)` for one ERBlet band.
pub fn eval_band_bispectrum_loss_and_vjp(
    bp: &BispectrumBandPlan,
    band_m: (&[f64], &[f64], &[f64], &[f64]),
    mask: &[f64],
    target_bisp: &[f64],
    env_floor: f64,
    weight: f64,
    grad_m_opt: Option<StereoBandSlicesMut<'_>>,
) -> Result<f64, TrainError> {
    if bp.k_lim == 0 || weight == 0.0 {
        return Ok(0.0);
    }
    let (ml_re, ml_im, mr_re, mr_im) = band_m;
    let mp = bp.m_phys.min(ml_re.len()).min(mask.len());
    if target_bisp.len() < bp.k_lim {
        return Err(TrainError::InvalidDimensions {
            context: "eval_band_bispectrum_loss_and_vjp(target)",
            expected: bp.k_lim,
            actual: target_bisp.len(),
        });
    }

    let floor = env_floor.max(1.0e-18);
    let mut env = vec![0.0_f64; mp];
    let mut pow_s = vec![0.0_f64; mp];
    for m in 0..mp {
        let pm = 0.5
            * (ml_re[m] * ml_re[m]
                + ml_im[m] * ml_im[m]
                + mr_re[m] * mr_re[m]
                + mr_im[m] * mr_im[m]);
        pow_s[m] = pm + floor;
        env[m] = 10.0 * pow_s[m].log10();
    }

    let mut ws = PairedFftWorkspace::new(bp.n_fft);
    let half = bp.n_fft / 2 + 1;
    let mut spec_re = vec![0.0_f64; half];
    let mut spec_im = vec![0.0_f64; half];
    let wsum = bp.forward_spectrum(&env, mask, &mut ws, &mut spec_re, &mut spec_im);

    let inv_count = 1.0 / (bp.k_lim as f64);
    let mut loss = 0.0_f64;
    let mut g_re = vec![0.0_f64; half];
    let mut g_im = vec![0.0_f64; half];
    let need_grad = grad_m_opt.is_some();

    for k in 1..=bp.k_lim {
        let (r1, i1) = (spec_re[k], spec_im[k]);
        let (r2, i2) = (spec_re[2 * k], spec_im[2 * k]);
        let bm = ((r1 * r1 - i1 * i1) * r2 + (2.0 * r1 * i1) * i2) * bp.inv_m3;
        let diff = bm - target_bisp[k - 1];
        loss += 0.5 * weight * inv_count * diff * diff;
        if need_grad {
            let gb = weight * inv_count * diff * bp.inv_m3;
            // dRe(A[k]^2 conj(A[2k])) / d(r1, i1, r2, i2)
            g_re[k] += gb * 2.0 * (r1 * r2 + i1 * i2);
            g_im[k] += gb * 2.0 * (r1 * i2 - i1 * r2);
            g_re[2 * k] += gb * (r1 * r1 - i1 * i1);
            g_im[2 * k] += gb * (2.0 * r1 * i1);
        }
    }

    if let Some((gml_re, gml_im, gmr_re, gmr_im)) = grad_m_opt {
        let mut g_xw = vec![0.0_f64; mp];
        paired_real_backward_unwindowed(&bp.plan, (&g_re, &g_im), None, &mut ws, &mut g_xw, None);
        // xw[i] = (env[i] - mean) * wm[i], where wm[i] = window[i] * mask[i], mean = sum(env * wm) / wsum.
        let mut dmean = 0.0_f64;
        let mut wm = vec![0.0_f64; mp];
        for i in 0..mp {
            let wmi = bp.window[i] * mask[i];
            wm[i] = wmi;
            dmean -= g_xw[i] * wmi;
        }
        let scale_log = 10.0 / core::f64::consts::LN_10;
        for i in 0..mp {
            let g_env = wm[i] * (g_xw[i] + dmean / wsum);
            let g_pm = g_env * scale_log / pow_s[i];
            gml_re[i] += g_pm * ml_re[i];
            gml_im[i] += g_pm * ml_im[i];
            gmr_re[i] += g_pm * mr_re[i];
            gmr_im[i] += g_pm * mr_im[i];
        }
    }

    Ok(loss)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bispectrum_vjp_matches_central_fd() {
        let mp = 36_usize;
        let bp = BispectrumBandPlan::new(mp, 250.0, 25.0).expect("plan");
        assert!(bp.k_lim >= 2);
        let ml_re: Vec<f64> = (0..mp)
            .map(|i| 0.3 + 0.12 * ((i as f64) * 0.31).sin() + 0.07 * ((i as f64) * 0.62).cos())
            .collect();
        let ml_im: Vec<f64> = (0..mp)
            .map(|i| -0.2 + 0.09 * ((i as f64) * 0.27).cos())
            .collect();
        let mr_re: Vec<f64> = (0..mp)
            .map(|i| 0.25 - 0.11 * ((i as f64) * 0.33).sin())
            .collect();
        let mr_im: Vec<f64> = (0..mp)
            .map(|i| 0.18 + 0.08 * ((i as f64) * 0.41).sin())
            .collect();
        let mask: Vec<f64> = (0..mp).map(|i| if i >= 4 { 1.0 } else { 0.0 }).collect();
        let target: Vec<f64> = (0..bp.k_lim).map(|k| 1.0e-5 * ((k + 1) as f64)).collect();

        let (mut gml_r, mut gml_i, mut gmr_r, mut gmr_i) =
            (vec![0.0; mp], vec![0.0; mp], vec![0.0; mp], vec![0.0; mp]);
        let _loss = eval_band_bispectrum_loss_and_vjp(
            &bp,
            (&ml_re, &ml_im, &mr_re, &mr_im),
            &mask,
            &target,
            1.0e-7,
            2.5,
            Some((&mut gml_r, &mut gml_i, &mut gmr_r, &mut gmr_i)),
        )
        .expect("eval");

        let eps = 1.0e-6_f64;
        let mut max_rel = 0.0_f64;
        for idx in [5_usize, 14, 29] {
            for (ch, analyt) in [
                (0_usize, gml_r[idx]),
                (1, gml_i[idx]),
                (2, gmr_r[idx]),
                (3, gmr_i[idx]),
            ] {
                let mut a_p = (ml_re.clone(), ml_im.clone(), mr_re.clone(), mr_im.clone());
                let mut a_m = (ml_re.clone(), ml_im.clone(), mr_re.clone(), mr_im.clone());
                match ch {
                    0 => {
                        a_p.0[idx] += eps;
                        a_m.0[idx] -= eps;
                    }
                    1 => {
                        a_p.1[idx] += eps;
                        a_m.1[idx] -= eps;
                    }
                    2 => {
                        a_p.2[idx] += eps;
                        a_m.2[idx] -= eps;
                    }
                    _ => {
                        a_p.3[idx] += eps;
                        a_m.3[idx] -= eps;
                    }
                }
                let lp = eval_band_bispectrum_loss_and_vjp(
                    &bp,
                    (&a_p.0, &a_p.1, &a_p.2, &a_p.3),
                    &mask,
                    &target,
                    1.0e-7,
                    2.5,
                    None,
                )
                .expect("plus");
                let lm = eval_band_bispectrum_loss_and_vjp(
                    &bp,
                    (&a_m.0, &a_m.1, &a_m.2, &a_m.3),
                    &mask,
                    &target,
                    1.0e-7,
                    2.5,
                    None,
                )
                .expect("minus");
                let fd = (lp - lm) / (2.0 * eps);
                let rel = (analyt - fd).abs() / analyt.abs().max(fd.abs()).max(1.0e-12);
                max_rel = max_rel.max(rel);
            }
        }
        assert!(max_rel < 1.0e-6, "bispectrum VJP FD rel_err={max_rel:.3e}");
    }
}
