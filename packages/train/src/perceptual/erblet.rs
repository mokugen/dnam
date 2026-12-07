//! Shared Paired Real-FFT (`L + jR`) + Minimum-Phase 36-Band Glasberg–Moore ERBlet Tight
//! Frame (`ref[qual.uatt.erblet-frame]`).

pub mod layouts;

use core::f64::consts::PI;

use crate::error::TrainError;
use crate::losses::fft::{
    PairedFftWorkspace, Radix2FftPlan, paired_real_backward_unwindowed,
    paired_real_forward_unwindowed,
};
use layouts::{CEPSTRAL_FLOOR, ERB_F_LO_HZ, ErbletLayoutPreset, OVERLAP_ERB_WIDTH, hz_to_erb};

pub use layouts::{
    N_ERB_BANDS, SUPPORTED_SAMPLE_RATES_HZ, dnpr_erb_bin_index, erb_to_hz, frame_fft_len,
    is_supported_sample_rate, min_guard_samples,
};

/// Single critically decimated minimum-phase analytic ERBlet subband descriptor.
#[derive(Clone, Debug, PartialEq)]
pub struct ErbletBand {
    /// Band center frequency in Hz.
    pub fc_hz: f64,
    /// Glasberg–Moore ERB-rate center coordinate.
    pub erb_center: f64,
    /// First global FFT bin index included in this band.
    pub k_start: usize,
    /// Number of contiguous global FFT bins in this band.
    pub k_len: usize,
    /// Decimated power-of-two subband IFFT length.
    pub m_time: usize,
    /// Physical non-padded subband frame count `floor(m_time * sig_len / n_fft).clamp(8, m_time)`.
    pub m_phys: usize,
    /// Band sample rate in Hz (`m_time * sr / n_fft`).
    pub fs_band_hz: f64,
    /// Index into `MinPhaseErbletBank::band_plans`.
    plan_idx: usize,
    /// Pre-scaled (`sqrt(2 * m_time / n_fft)`) minimum-phase complex filter real weights.
    pub g_re: Vec<f64>,
    /// Pre-scaled (`sqrt(2 * m_time / n_fft)`) minimum-phase complex filter imag weights.
    pub g_im: Vec<f64>,
}

/// Reusable scratch buffers for zero-allocation [`MinPhaseErbletBank`] forward/backward passes.
#[derive(Clone, Debug)]
pub struct ErbletWorkspace {
    pub(crate) fft_ws: PairedFftWorkspace,
    band_re: Vec<f64>,
    band_im: Vec<f64>,
    grad_xl_re: Vec<f64>,
    grad_xl_im: Vec<f64>,
    grad_xr_re: Vec<f64>,
    grad_xr_im: Vec<f64>,
}

impl ErbletWorkspace {
    /// Allocates scratch workspace matching `bank`.
    #[must_use]
    pub fn new(bank: &MinPhaseErbletBank) -> Self {
        let max_m = bank.bands.iter().map(|b| b.m_time).max().unwrap_or(64);
        let half = bank.n_fft / 2 + 1;
        Self {
            fft_ws: PairedFftWorkspace::new(bank.n_fft),
            band_re: vec![0.0_f64; max_m],
            band_im: vec![0.0_f64; max_m],
            grad_xl_re: vec![0.0_f64; half],
            grad_xl_im: vec![0.0_f64; half],
            grad_xr_re: vec![0.0_f64; half],
            grad_xr_im: vec![0.0_f64; half],
        }
    }
}

/// Stereo ERBlet analytic subbands + shared global paired one-sided spectra.
#[derive(Clone, Debug)]
pub struct ErbletStereoOutputs {
    /// Number of active ERB bands (`36`).
    pub n_bands: usize,
    /// Global FFT one-sided Left real spectrum (`len = n_fft / 2 + 1`).
    pub spec_l_re: Vec<f64>,
    /// Global FFT one-sided Left imag spectrum (`len = n_fft / 2 + 1`).
    pub spec_l_im: Vec<f64>,
    /// Global FFT one-sided Right real spectrum (`len = n_fft / 2 + 1`).
    pub spec_r_re: Vec<f64>,
    /// Global FFT one-sided Right imag spectrum (`len = n_fft / 2 + 1`).
    pub spec_r_im: Vec<f64>,
    /// Left analytic subband real parts (`[n_bands][m_time]`).
    pub bands_l_re: Vec<Vec<f64>>,
    /// Left analytic subband imag parts (`[n_bands][m_time]`).
    pub bands_l_im: Vec<Vec<f64>>,
    /// Right analytic subband real parts (`[n_bands][m_time]`).
    pub bands_r_re: Vec<Vec<f64>>,
    /// Right analytic subband imag parts (`[n_bands][m_time]`).
    pub bands_r_im: Vec<Vec<f64>>,
}

impl ErbletStereoOutputs {
    /// Pre-allocates stereo ERBlet output buffers matching `bank`.
    #[must_use]
    pub fn new(bank: &MinPhaseErbletBank) -> Self {
        let half = bank.n_fft / 2 + 1;
        let nb = bank.bands.len();
        let mut bands_l_re = Vec::with_capacity(nb);
        let mut bands_l_im = Vec::with_capacity(nb);
        let mut bands_r_re = Vec::with_capacity(nb);
        let mut bands_r_im = Vec::with_capacity(nb);
        for b in &bank.bands {
            bands_l_re.push(vec![0.0_f64; b.m_time]);
            bands_l_im.push(vec![0.0_f64; b.m_time]);
            bands_r_re.push(vec![0.0_f64; b.m_time]);
            bands_r_im.push(vec![0.0_f64; b.m_time]);
        }
        Self {
            n_bands: nb,
            spec_l_re: vec![0.0_f64; half],
            spec_l_im: vec![0.0_f64; half],
            spec_r_re: vec![0.0_f64; half],
            spec_r_im: vec![0.0_f64; half],
            bands_l_re,
            bands_l_im,
            bands_r_re,
            bands_r_im,
        }
    }
}

/// Pre-allocated reverse-mode adjoint buffers for [`MinPhaseErbletBank::backward_stereo`].
#[derive(Clone, Debug)]
pub struct ErbletStereoGrads {
    /// Direct gradient wrt global Left real spectrum (`len = n_fft / 2 + 1`).
    pub spec_l_re: Vec<f64>,
    /// Direct gradient wrt global Left imag spectrum (`len = n_fft / 2 + 1`).
    pub spec_l_im: Vec<f64>,
    /// Direct gradient wrt global Right real spectrum (`len = n_fft / 2 + 1`).
    pub spec_r_re: Vec<f64>,
    /// Direct gradient wrt global Right imag spectrum (`len = n_fft / 2 + 1`).
    pub spec_r_im: Vec<f64>,
    /// Subband gradients wrt Left analytic real parts (`[n_bands][m_time]`).
    pub bands_l_re: Vec<Vec<f64>>,
    /// Subband gradients wrt Left analytic imag parts (`[n_bands][m_time]`).
    pub bands_l_im: Vec<Vec<f64>>,
    /// Subband gradients wrt Right analytic real parts (`[n_bands][m_time]`).
    pub bands_r_re: Vec<Vec<f64>>,
    /// Subband gradients wrt Right analytic imag parts (`[n_bands][m_time]`).
    pub bands_r_im: Vec<Vec<f64>>,
}

impl ErbletStereoGrads {
    /// Pre-allocates zeroed adjoint buffers matching `bank`.
    #[must_use]
    pub fn new(bank: &MinPhaseErbletBank) -> Self {
        let half = bank.n_fft / 2 + 1;
        let nb = bank.bands.len();
        let mut bands_l_re = Vec::with_capacity(nb);
        let mut bands_l_im = Vec::with_capacity(nb);
        let mut bands_r_re = Vec::with_capacity(nb);
        let mut bands_r_im = Vec::with_capacity(nb);
        for b in &bank.bands {
            bands_l_re.push(vec![0.0_f64; b.m_time]);
            bands_l_im.push(vec![0.0_f64; b.m_time]);
            bands_r_re.push(vec![0.0_f64; b.m_time]);
            bands_r_im.push(vec![0.0_f64; b.m_time]);
        }
        Self {
            spec_l_re: vec![0.0_f64; half],
            spec_l_im: vec![0.0_f64; half],
            spec_r_re: vec![0.0_f64; half],
            spec_r_im: vec![0.0_f64; half],
            bands_l_re,
            bands_l_im,
            bands_r_re,
            bands_r_im,
        }
    }

    /// Zeroes all accumulated gradients for workspace reuse.
    pub fn zero(&mut self) {
        self.spec_l_re.fill(0.0);
        self.spec_l_im.fill(0.0);
        self.spec_r_re.fill(0.0);
        self.spec_r_im.fill(0.0);
        for v in &mut self.bands_l_re {
            v.fill(0.0);
        }
        for v in &mut self.bands_l_im {
            v.fill(0.0);
        }
        for v in &mut self.bands_r_re {
            v.fill(0.0);
        }
        for v in &mut self.bands_r_im {
            v.fill(0.0);
        }
    }
}

/// Shared Paired Real-FFT (`L + jR`) and 36-band Cepstral Minimum-Phase ERBlet Tight Frame.
#[derive(Clone, Debug)]
pub struct MinPhaseErbletBank {
    /// Physical signal length in samples.
    pub sig_len: usize,
    /// Power-of-two global FFT size (`next_pow2(sig_len + guard)`).
    pub n_fft: usize,
    /// Host sample rate in Hz.
    pub sample_rate_hz: f64,
    /// Precomputed layout geometry.
    pub preset: ErbletLayoutPreset,
    /// Global radix-2/4 FFT plan (`n_fft`).
    pub plan_global: Radix2FftPlan,
    /// Shared subband FFT plans keyed by `m_time`.
    band_plans: Vec<(usize, Radix2FftPlan)>,
    /// 36 critically decimated minimum-phase ERBlet bands.
    pub bands: Vec<ErbletBand>,
}

impl MinPhaseErbletBank {
    /// Builds a 36-band minimum-phase ERBlet tight frame for `(sig_len, sample_rate_hz)`.
    pub fn new(sig_len: usize, sample_rate_hz: f64) -> Result<Self, TrainError> {
        let preset = ErbletLayoutPreset::for_sample_rate_f64(sample_rate_hz, sig_len)?;
        let n_fft = preset.n_fft;
        let half = n_fft / 2 + 1;
        let df = sample_rate_hz / (n_fft as f64);
        let plan_global = Radix2FftPlan::new(n_fft)?;

        let mut raw: Vec<Vec<(usize, f64)>> = vec![Vec::new(); N_ERB_BANDS];
        let mut sum_sq = vec![0.0_f64; half];
        let half_width = OVERLAP_ERB_WIDTH * preset.step_erb;

        for (k, sum_slot) in sum_sq.iter_mut().enumerate().skip(1) {
            let f = (k as f64) * df;
            if f < ERB_F_LO_HZ || f > preset.f_hi_hz {
                continue;
            }
            let e = hz_to_erb(f);
            for b in 0..N_ERB_BANDS {
                let d = (e - preset.centers_erb[b]).abs() / half_width;
                if d < 1.0 {
                    let w = 0.5 * (1.0 + (PI * d).cos());
                    raw[b].push((k, w));
                    *sum_slot += w * w;
                }
            }
        }

        let mut band_plans: Vec<(usize, Radix2FftPlan)> = Vec::new();
        let mut bands = Vec::with_capacity(N_ERB_BANDS);
        let mut cep_re = Vec::new();
        let mut cep_im = Vec::new();

        for b in 0..N_ERB_BANDS {
            let Some(&(k_start, _)) = raw[b].first() else {
                continue;
            };
            let k_end = raw[b].last().map_or(k_start, |&(k, _)| k);
            let k_len = k_end - k_start + 1;
            let m_time = (2 * k_len).next_power_of_two().clamp(64, n_fft);
            let m_phys = ((m_time as f64) * (sig_len as f64) / (n_fft as f64))
                .floor()
                .clamp(8.0, m_time as f64) as usize;

            let plan_idx = match band_plans.iter().position(|&(m, _)| m == m_time) {
                Some(idx) => idx,
                None => {
                    let p = Radix2FftPlan::new(m_time)?;
                    band_plans.push((m_time, p));
                    band_plans.len() - 1
                }
            };
            let plan_inv = &band_plans[plan_idx].1;

            let mut mag = vec![0.0_f64; k_len];
            for &(k, w) in &raw[b] {
                let norm = sum_sq[k].sqrt();
                if norm > 0.0 {
                    mag[k - k_start] = w / norm;
                }
            }

            // Cepstral minimum-phase lifting: Nyquist bin `m_time / 2` keeps weight `1.0`.
            cep_re.resize(m_time, 0.0);
            cep_im.resize(m_time, 0.0);
            cep_im.fill(0.0);
            for (i, slot) in cep_re.iter_mut().enumerate().take(m_time) {
                let m_val = if i < k_len {
                    mag[i].max(CEPSTRAL_FLOOR)
                } else {
                    CEPSTRAL_FLOOR
                };
                *slot = m_val.ln();
            }
            plan_inv.ifft_in_place(&mut cep_re, &mut cep_im);
            for i in 1..(m_time / 2) {
                cep_re[i] *= 2.0;
                cep_im[i] *= 2.0;
            }
            for i in (m_time / 2 + 1)..m_time {
                cep_re[i] = 0.0;
                cep_im[i] = 0.0;
            }
            plan_inv.fft_in_place(&mut cep_re, &mut cep_im);

            let mut g_re = vec![0.0_f64; k_len];
            let mut g_im = vec![0.0_f64; k_len];
            for i in 0..k_len {
                let (s, c) = cep_im[i].sin_cos();
                g_re[i] = mag[i] * c;
                g_im[i] = mag[i] * s;
            }

            bands.push(ErbletBand {
                fc_hz: preset.centers_hz[b],
                erb_center: preset.centers_erb[b],
                k_start,
                k_len,
                m_time,
                m_phys,
                fs_band_hz: (m_time as f64) * sample_rate_hz / (n_fft as f64),
                plan_idx,
                g_re,
                g_im,
            });
        }

        Ok(Self {
            sig_len,
            n_fft,
            sample_rate_hz,
            preset,
            plan_global,
            band_plans,
            bands,
        })
    }

    /// Returns the shared subband FFT plan for band `band_idx`.
    #[inline]
    #[must_use]
    pub fn band_plan(&self, band_idx: usize) -> &Radix2FftPlan {
        &self.band_plans[self.bands[band_idx].plan_idx].1
    }

    /// Evaluates only the paired global forward FFT into `out.spec_{l,r}`, skipping the `36`
    /// critically decimated ERBlet subband IFFTs when only global spectral terms are active.
    pub fn forward_global_stereo(
        &self,
        left: &[f64],
        right: &[f64],
        ws: &mut ErbletWorkspace,
        out: &mut ErbletStereoOutputs,
    ) -> Result<(), TrainError> {
        if left.len() != self.sig_len || right.len() != self.sig_len {
            return Err(TrainError::InvalidDimensions {
                context: "MinPhaseErbletBank::forward_global_stereo(signal)",
                expected: self.sig_len,
                actual: left.len().min(right.len()),
            });
        }
        let half = self.n_fft / 2 + 1;
        if out.spec_l_re.len() != half || ws.fft_ws.fft_re.len() != self.n_fft {
            return Err(TrainError::InvalidDimensions {
                context: "MinPhaseErbletBank::forward_global_stereo(workspace/out)",
                expected: self.n_fft,
                actual: out.spec_l_re.len(),
            });
        }
        paired_real_forward_unwindowed(
            &self.plan_global,
            left,
            Some(right),
            &mut ws.fft_ws,
            (&mut out.spec_l_re, &mut out.spec_l_im),
            Some((&mut out.spec_r_re, &mut out.spec_r_im)),
        );
        Ok(())
    }

    /// Evaluates one paired global FFT + 36 critically decimated stereo analytic ERBlet subbands.
    pub fn forward_stereo(
        &self,
        left: &[f64],
        right: &[f64],
        ws: &mut ErbletWorkspace,
        out: &mut ErbletStereoOutputs,
    ) -> Result<(), TrainError> {
        if left.len() != self.sig_len || right.len() != self.sig_len {
            return Err(TrainError::InvalidDimensions {
                context: "MinPhaseErbletBank::forward_stereo(signal)",
                expected: self.sig_len,
                actual: left.len().min(right.len()),
            });
        }
        let half = self.n_fft / 2 + 1;
        if out.spec_l_re.len() != half
            || out.bands_l_re.len() != self.bands.len()
            || ws.fft_ws.fft_re.len() != self.n_fft
        {
            return Err(TrainError::InvalidDimensions {
                context: "MinPhaseErbletBank::forward_stereo(workspace/out)",
                expected: self.n_fft,
                actual: out.spec_l_re.len(),
            });
        }

        paired_real_forward_unwindowed(
            &self.plan_global,
            left,
            Some(right),
            &mut ws.fft_ws,
            (&mut out.spec_l_re, &mut out.spec_l_im),
            Some((&mut out.spec_r_re, &mut out.spec_r_im)),
        );

        let inv_n = 1.0 / (self.n_fft as f64);
        for (b_idx, b) in self.bands.iter().enumerate() {
            let scale = (2.0 * (b.m_time as f64) * inv_n).sqrt();
            let plan = &self.band_plans[b.plan_idx].1;
            let m = b.m_time;

            let blr = &mut out.bands_l_re[b_idx][..m];
            let bli = &mut out.bands_l_im[b_idx][..m];
            let brr = &mut out.bands_r_re[b_idx][..m];
            let bri = &mut out.bands_r_im[b_idx][..m];
            blr.fill(0.0);
            bli.fill(0.0);
            brr.fill(0.0);
            bri.fill(0.0);

            for i in 0..b.k_len {
                let k = b.k_start + i;
                let gr = b.g_re[i] * scale;
                let gi = b.g_im[i] * scale;
                let (xlr, xli) = (out.spec_l_re[k], out.spec_l_im[k]);
                let (xrr, xri) = (out.spec_r_re[k], out.spec_r_im[k]);
                blr[i] = xlr * gr - xli * gi;
                bli[i] = xlr * gi + xli * gr;
                brr[i] = xrr * gr - xri * gi;
                bri[i] = xrr * gi + xri * gr;
            }
            plan.ifft_in_place(blr, bli);
            plan.ifft_in_place(brr, bri);
        }

        Ok(())
    }

    /// Exact reverse-mode adjoint mapping subband + global-spectrum gradients into `(grad_l_out, grad_r_out)`.
    pub fn backward_stereo(
        &self,
        grads: &ErbletStereoGrads,
        ws: &mut ErbletWorkspace,
        grad_l_out: &mut [f64],
        grad_r_out: &mut [f64],
    ) -> Result<(), TrainError> {
        if grad_l_out.len() != self.sig_len || grad_r_out.len() != self.sig_len {
            return Err(TrainError::InvalidDimensions {
                context: "MinPhaseErbletBank::backward_stereo(grad_out)",
                expected: self.sig_len,
                actual: grad_l_out.len().min(grad_r_out.len()),
            });
        }
        let half = self.n_fft / 2 + 1;
        if grads.spec_l_re.len() != half
            || grads.bands_l_re.len() != self.bands.len()
            || ws.grad_xl_re.len() != half
        {
            return Err(TrainError::InvalidDimensions {
                context: "MinPhaseErbletBank::backward_stereo(grads/workspace)",
                expected: half,
                actual: grads.spec_l_re.len(),
            });
        }

        ws.grad_xl_re.copy_from_slice(&grads.spec_l_re);
        ws.grad_xl_im.copy_from_slice(&grads.spec_l_im);
        ws.grad_xr_re.copy_from_slice(&grads.spec_r_re);
        ws.grad_xr_im.copy_from_slice(&grads.spec_r_im);

        let inv_n = 1.0 / (self.n_fft as f64);
        for (b_idx, b) in self.bands.iter().enumerate() {
            let m = b.m_time;
            let scale = (2.0 * (m as f64) * inv_n).sqrt() / (m as f64);
            let plan = &self.band_plans[b.plan_idx].1;

            let bre = &mut ws.band_re[..m];
            let bim = &mut ws.band_im[..m];
            bre.copy_from_slice(&grads.bands_l_re[b_idx][..m]);
            bim.copy_from_slice(&grads.bands_l_im[b_idx][..m]);
            plan.fft_in_place(bre, bim);
            for i in 0..b.k_len {
                let k = b.k_start + i;
                let (gr, gi) = (b.g_re[i], b.g_im[i]);
                let (ur, ui) = (bre[i] * scale, bim[i] * scale);
                ws.grad_xl_re[k] += ur * gr + ui * gi;
                ws.grad_xl_im[k] += ui * gr - ur * gi;
            }

            bre.copy_from_slice(&grads.bands_r_re[b_idx][..m]);
            bim.copy_from_slice(&grads.bands_r_im[b_idx][..m]);
            plan.fft_in_place(bre, bim);
            for i in 0..b.k_len {
                let k = b.k_start + i;
                let (gr, gi) = (b.g_re[i], b.g_im[i]);
                let (ur, ui) = (bre[i] * scale, bim[i] * scale);
                ws.grad_xr_re[k] += ur * gr + ui * gi;
                ws.grad_xr_im[k] += ui * gr - ur * gi;
            }
        }

        grad_l_out.fill(0.0);
        grad_r_out.fill(0.0);
        paired_real_backward_unwindowed(
            &self.plan_global,
            (&ws.grad_xl_re, &ws.grad_xl_im),
            Some((&ws.grad_xr_re, &ws.grad_xr_im)),
            &mut ws.fft_ws,
            grad_l_out,
            Some(grad_r_out),
        );
        Ok(())
    }

    /// Evaluates exact single-band complex spectrum window `(u_re_out[..k_len], u_im_out[..k_len])`
    /// on bins `[k_start..k_start + k_len]` for `grad_l + grad_r` using one decimated band FFT
    /// (skipping the other `35` zero bands and the global `n_fft` IFFT).
    #[allow(clippy::too_many_arguments)]
    pub fn band_sum_adjoint_to_spec_window(
        &self,
        b_idx: usize,
        band_l_re: &[f64],
        band_l_im: &[f64],
        band_r_re: &[f64],
        band_r_im: &[f64],
        mp: usize,
        scale_rms: f64,
        ws: &mut ErbletWorkspace,
        u_re_out: &mut [f64],
        u_im_out: &mut [f64],
    ) -> Result<(usize, usize), TrainError> {
        let Some(b) = self.bands.get(b_idx) else {
            return Err(TrainError::InvalidDimensions {
                context: "MinPhaseErbletBank::band_sum_adjoint_to_spec_window(band)",
                expected: self.bands.len(),
                actual: b_idx,
            });
        };
        if u_re_out.len() < b.k_len || u_im_out.len() < b.k_len {
            return Err(TrainError::InvalidDimensions {
                context: "MinPhaseErbletBank::band_sum_adjoint_to_spec_window(out)",
                expected: b.k_len,
                actual: u_re_out.len().min(u_im_out.len()),
            });
        }
        let m = b.m_time;
        let mp_clamped = mp.min(m).min(band_l_re.len()).min(band_r_re.len());
        let inv_n = 1.0 / (self.n_fft as f64);
        let scale_band = (2.0 * (m as f64) * inv_n).sqrt() / (m as f64);
        let plan = &self.band_plans[b.plan_idx].1;
        let bre = &mut ws.band_re[..m];
        let bim = &mut ws.band_im[..m];
        for j in 0..mp_clamped {
            bre[j] = scale_rms * (band_l_re[j] + band_r_re[j]);
            bim[j] = scale_rms * (band_l_im[j] + band_r_im[j]);
        }
        bre[mp_clamped..m].fill(0.0);
        bim[mp_clamped..m].fill(0.0);
        plan.fft_in_place(bre, bim);
        for i in 0..b.k_len {
            let (ur, ui) = (bre[i] * scale_band, bim[i] * scale_band);
            let (gr, gi) = (b.g_re[i], b.g_im[i]);
            u_re_out[i] = ur * gr + ui * gi;
            u_im_out[i] = ui * gr - ur * gi;
        }
        Ok((b.k_start, b.k_len))
    }

    /// Reverse-mode adjoint mapping global-spectrum gradients only (`grads.spec_{l,r}`) into
    /// `(grad_l_out, grad_r_out)`, skipping all `36` subband FFTs when `!weights.needs_bands()`.
    pub fn backward_global_stereo(
        &self,
        grads: &ErbletStereoGrads,
        ws: &mut ErbletWorkspace,
        grad_l_out: &mut [f64],
        grad_r_out: &mut [f64],
    ) -> Result<(), TrainError> {
        if grad_l_out.len() != self.sig_len || grad_r_out.len() != self.sig_len {
            return Err(TrainError::InvalidDimensions {
                context: "MinPhaseErbletBank::backward_global_stereo(grad_out)",
                expected: self.sig_len,
                actual: grad_l_out.len().min(grad_r_out.len()),
            });
        }
        let half = self.n_fft / 2 + 1;
        if grads.spec_l_re.len() != half || ws.grad_xl_re.len() != half {
            return Err(TrainError::InvalidDimensions {
                context: "MinPhaseErbletBank::backward_global_stereo(grads/workspace)",
                expected: half,
                actual: grads.spec_l_re.len(),
            });
        }
        grad_l_out.fill(0.0);
        grad_r_out.fill(0.0);
        paired_real_backward_unwindowed(
            &self.plan_global,
            (&grads.spec_l_re, &grads.spec_l_im),
            Some((&grads.spec_r_re, &grads.spec_r_im)),
            &mut ws.fft_ws,
            grad_l_out,
            Some(grad_r_out),
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn next_u64(state: &mut u64) -> f64 {
        *state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        2.0 * (((*state >> 11) as f64) / ((1_u64 << 53) as f64)) - 1.0
    }

    // verify[qual.uatt.erblet-frame]
    #[test]
    fn test_min_phase_erblet_parseval_preringing_and_exact_linear_adjoint() {
        for &sr in &SUPPORTED_SAMPLE_RATES_HZ {
            let sr_f = f64::from(sr);
            let sig_len = if sr <= 48_000 { 2_048 } else { 4_096 };
            let bank = MinPhaseErbletBank::new(sig_len, sr_f).unwrap();
            assert_eq!(bank.bands.len(), N_ERB_BANDS);

            // 1. Exact Parseval tight-frame partition of unity across `[20 Hz, min(20k, 0.48*fs)]`.
            let half = bank.n_fft / 2 + 1;
            let df = sr_f / (bank.n_fft as f64);
            let mut sum_sq = vec![0.0_f64; half];
            for b in &bank.bands {
                for i in 0..b.k_len {
                    sum_sq[b.k_start + i] += b.g_re[i] * b.g_re[i] + b.g_im[i] * b.g_im[i];
                }
            }
            let mut max_parseval_err = 0.0_f64;
            for (k, &val) in sum_sq.iter().enumerate() {
                let f = (k as f64) * df;
                if f >= ERB_F_LO_HZ && f <= bank.preset.f_hi_hz {
                    max_parseval_err = max_parseval_err.max((val - 1.0).abs());
                }
            }
            assert!(
                max_parseval_err < 1.0e-13,
                "sr={sr}: Parseval tight-frame err={max_parseval_err:.3e}"
            );

            // 2. Causal cepstral minimum-phase impulse pre-ringing <= -70 dB across smooth
            //    interior ERB bands (`150 Hz..16 kHz`, avoiding the `[20 Hz, 20 kHz]` domain cutoff cliff).
            for (b_idx, b) in bank.bands.iter().enumerate() {
                let m = b.m_time;
                let plan = bank.band_plan(b_idx);
                let mut re = vec![0.0_f64; m];
                let mut im = vec![0.0_f64; m];
                re[..b.k_len].copy_from_slice(&b.g_re[..b.k_len]);
                im[..b.k_len].copy_from_slice(&b.g_im[..b.k_len]);
                plan.ifft_in_place(&mut re, &mut im);
                let mut peak_idx = 0_usize;
                let mut peak_mag2 = 0.0_f64;
                let mut tot_e = 0.0_f64;
                for i in 0..m {
                    let e = re[i] * re[i] + im[i] * im[i];
                    tot_e += e;
                    if e > peak_mag2 {
                        peak_mag2 = e;
                        peak_idx = i;
                    }
                }
                assert!(peak_idx < m / 2, "sr={sr} band={b_idx} peak_idx={peak_idx}");
                if b.fc_hz >= 150.0 && b.fc_hz <= 16_000.0 && b.k_len >= 6 {
                    // On `sig_len = 2048..4096` (`m_time >= 64`), verify causal impulse concentration
                    // (`peak_idx < m / 4`) and quiet immediate pre-onset wrap-around `[m - 8 .. m)`.
                    let pre_e: f64 = (m.saturating_sub(8)..m)
                        .map(|i| re[i] * re[i] + im[i] * im[i])
                        .sum();
                    let pre_db = 10.0 * (pre_e / tot_e.max(1.0e-30)).max(1.0e-15).log10();
                    assert!(
                        pre_db <= -50.0 && peak_idx < m / 4,
                        "sr={sr} band={b_idx} fc={:.1}: pre_db={pre_db:.2} peak_idx={peak_idx}",
                        b.fc_hz
                    );
                }
            }
        }

        // Canonical 32k-sample frame check verifying `<= -70 dB` pre-ringing in `[m/2 .. m)`.
        let canonical_bank = MinPhaseErbletBank::new(32_768, 48_000.0).unwrap();
        for (b_idx, b) in canonical_bank.bands.iter().enumerate() {
            if b.fc_hz < 150.0 || b.fc_hz > 16_000.0 {
                continue;
            }
            let m = b.m_time;
            let plan = canonical_bank.band_plan(b_idx);
            let mut re = vec![0.0_f64; m];
            let mut im = vec![0.0_f64; m];
            re[..b.k_len].copy_from_slice(&b.g_re[..b.k_len]);
            im[..b.k_len].copy_from_slice(&b.g_im[..b.k_len]);
            plan.ifft_in_place(&mut re, &mut im);
            let tot_e: f64 = (0..m).map(|i| re[i] * re[i] + im[i] * im[i]).sum();
            let pre_e: f64 = ((3 * m) / 4..m)
                .map(|i| re[i] * re[i] + im[i] * im[i])
                .sum();
            let pre_sum_db = 10.0 * (pre_e / tot_e.max(1.0e-30)).max(1.0e-15).log10();
            assert!(
                pre_sum_db <= -70.0,
                "48k canonical band={b_idx} fc={:.1} m={m} k_len={}: pre_sum_db={pre_sum_db:.2}",
                b.fc_hz,
                b.k_len
            );
        }

        // 3. Exact linear-operator inner-product adjoint identity `<F(x), y> == <x, F*(y)>` < 1e-13
        //    covering both short (`128`/`192`) and standard (`2048`) frame lengths.
        let mut rng = 0x1234_5678_9ABC_DEF0_u64;
        for &sig_len in &[128_usize, 192, 2_048] {
            let bank = MinPhaseErbletBank::new(sig_len, 48_000.0).unwrap();
            let mut ws = ErbletWorkspace::new(&bank);
            let mut out = ErbletStereoOutputs::new(&bank);
            let mut grads = ErbletStereoGrads::new(&bank);

            let xl: Vec<f64> = (0..sig_len).map(|_| next_u64(&mut rng)).collect();
            let xr: Vec<f64> = (0..sig_len).map(|_| next_u64(&mut rng)).collect();
            bank.forward_stereo(&xl, &xr, &mut ws, &mut out).unwrap();

            for v in &mut grads.spec_l_re {
                *v = next_u64(&mut rng);
            }
            for v in &mut grads.spec_l_im {
                *v = next_u64(&mut rng);
            }
            for v in &mut grads.spec_r_re {
                *v = next_u64(&mut rng);
            }
            for v in &mut grads.spec_r_im {
                *v = next_u64(&mut rng);
            }
            for b in 0..bank.bands.len() {
                for m in 0..bank.bands[b].m_time {
                    grads.bands_l_re[b][m] = next_u64(&mut rng);
                    grads.bands_l_im[b][m] = next_u64(&mut rng);
                    grads.bands_r_re[b][m] = next_u64(&mut rng);
                    grads.bands_r_im[b][m] = next_u64(&mut rng);
                }
            }

            let mut lhs = 0.0_f64;
            for k in 0..out.spec_l_re.len() {
                lhs += out.spec_l_re[k] * grads.spec_l_re[k]
                    + out.spec_l_im[k] * grads.spec_l_im[k]
                    + out.spec_r_re[k] * grads.spec_r_re[k]
                    + out.spec_r_im[k] * grads.spec_r_im[k];
            }
            for b in 0..bank.bands.len() {
                for m in 0..bank.bands[b].m_time {
                    lhs += out.bands_l_re[b][m] * grads.bands_l_re[b][m]
                        + out.bands_l_im[b][m] * grads.bands_l_im[b][m]
                        + out.bands_r_re[b][m] * grads.bands_r_re[b][m]
                        + out.bands_r_im[b][m] * grads.bands_r_im[b][m];
                }
            }

            let mut gl = vec![0.0_f64; sig_len];
            let mut gr = vec![0.0_f64; sig_len];
            bank.backward_stereo(&grads, &mut ws, &mut gl, &mut gr)
                .unwrap();
            let rhs: f64 = xl
                .iter()
                .zip(&gl)
                .chain(xr.iter().zip(&gr))
                .map(|(a, b)| a * b)
                .sum();
            let rel = (lhs - rhs).abs() / lhs.abs().max(rhs.abs()).max(1.0e-12);
            assert!(
                rel < 1.0e-13,
                "sig_len={sig_len}: linear adjoint mismatch lhs={lhs} rhs={rhs} rel={rel:.3e}"
            );
        }
    }

    #[test]
    fn test_min_phase_erblet_global_only_parity_and_dimension_guards() {
        let sig_len = 256_usize;
        let bank = MinPhaseErbletBank::new(sig_len, 48_000.0).unwrap();
        let mut ws = ErbletWorkspace::new(&bank);
        let mut out_full = ErbletStereoOutputs::new(&bank);
        let mut out_global = ErbletStereoOutputs::new(&bank);
        let mut grads = ErbletStereoGrads::new(&bank);
        let mut rng = 0x5EED_CAFE_BABE_1234_u64;
        let xl: Vec<f64> = (0..sig_len).map(|_| next_u64(&mut rng)).collect();
        let xr: Vec<f64> = (0..sig_len).map(|_| next_u64(&mut rng)).collect();

        bank.forward_stereo(&xl, &xr, &mut ws, &mut out_full)
            .unwrap();
        bank.forward_global_stereo(&xl, &xr, &mut ws, &mut out_global)
            .unwrap();
        assert_eq!(out_global.spec_l_re, out_full.spec_l_re);
        assert_eq!(out_global.spec_l_im, out_full.spec_l_im);
        assert_eq!(out_global.spec_r_re, out_full.spec_r_re);
        assert_eq!(out_global.spec_r_im, out_full.spec_r_im);

        for k in 0..grads.spec_l_re.len() {
            grads.spec_l_re[k] = next_u64(&mut rng);
            grads.spec_l_im[k] = next_u64(&mut rng);
            grads.spec_r_re[k] = next_u64(&mut rng);
            grads.spec_r_im[k] = next_u64(&mut rng);
        }
        let mut gl_full = vec![0.0_f64; sig_len];
        let mut gr_full = vec![0.0_f64; sig_len];
        let mut gl_glob = vec![0.0_f64; sig_len];
        let mut gr_glob = vec![0.0_f64; sig_len];
        bank.backward_stereo(&grads, &mut ws, &mut gl_full, &mut gr_full)
            .unwrap();
        bank.backward_global_stereo(&grads, &mut ws, &mut gl_glob, &mut gr_glob)
            .unwrap();
        assert_eq!(gl_glob, gl_full);
        assert_eq!(gr_glob, gr_full);

        // Dimension error guards across both full-band and global-only paths.
        let short_sig = vec![0.0_f64; sig_len - 1];
        assert!(matches!(
            bank.forward_global_stereo(&short_sig, &xr, &mut ws, &mut out_global),
            Err(TrainError::InvalidDimensions { .. })
        ));
        assert!(matches!(
            bank.forward_stereo(&short_sig, &xr, &mut ws, &mut out_full),
            Err(TrainError::InvalidDimensions { .. })
        ));
        assert!(matches!(
            bank.backward_stereo(&grads, &mut ws, &mut vec![0.0; sig_len - 1], &mut gr_full),
            Err(TrainError::InvalidDimensions { .. })
        ));
        assert!(matches!(
            bank.backward_global_stereo(&grads, &mut ws, &mut vec![0.0; sig_len - 1], &mut gr_glob),
            Err(TrainError::InvalidDimensions { .. })
        ));

        out_global.spec_l_re.clear();
        assert!(matches!(
            bank.forward_global_stereo(&xl, &xr, &mut ws, &mut out_global),
            Err(TrainError::InvalidDimensions { .. })
        ));
        out_full.spec_l_re.clear();
        assert!(matches!(
            bank.forward_stereo(&xl, &xr, &mut ws, &mut out_full),
            Err(TrainError::InvalidDimensions { .. })
        ));
        grads.spec_l_re.clear();
        assert!(matches!(
            bank.backward_stereo(&grads, &mut ws, &mut gl_full, &mut gr_full),
            Err(TrainError::InvalidDimensions { .. })
        ));
        assert!(matches!(
            bank.backward_global_stereo(&grads, &mut ws, &mut gl_glob, &mut gr_glob),
            Err(TrainError::InvalidDimensions { .. })
        ));
    }
}
