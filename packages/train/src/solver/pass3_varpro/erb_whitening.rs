//! 36-band perceptual ERB-whitening linear operator $S_W$ for Pass-3 `G_ERB` WLS readout
//! projection (`ref[train.pipeline.nested-varpro-schur]`).
//!
//! Pre-whitens Pass-3 basis columns $F_W = S_W F$ and targets $y_W = S_W y$ via paired real
//! zero-padded FFTs (`2` columns per FFT), transforming normal equations directly into
//! $G_{\mathrm{ERB}} = F_W^T F_W$ and $\mathrm{rhs}_{\mathrm{ERB}} = F_W^T y_W$ without touching
//! `uplo='U'` Cholesky or Ozaki hardware kernels.

use crate::error::TrainError;
use crate::losses::fft::{
    PairedFftWorkspace, Radix2FftPlan, paired_real_backward_unwindowed,
    paired_real_forward_unwindowed,
};
use crate::perceptual::erblet::N_ERB_BANDS;
use crate::perceptual::uatt::UattCertTargetCache;

#[inline]
fn macro_region_for_freq(fc_hz: f64) -> usize {
    if fc_hz < 250.0 {
        0
    } else if fc_hz < 2_500.0 {
        1
    } else {
        2
    }
}

/// Schoukens-Pintelon inverse-spectrum peak notch floor (`-26 dB` amplitude / `0.05^2` power).
const ERB_WHITEN_NOTCH_FLOOR: f64 = 0.05;
const _: () = assert!(ERB_WHITEN_NOTCH_FLOOR > 0.0 && ERB_WHITEN_NOTCH_FLOOR < 1.0);

/// Precomputed one-sided spectral whitening curve $W(f)$ matching [`MinPhaseErbletBank`] DFT size.
#[derive(Clone, Debug)]
pub(in crate::solver::pass3_varpro) struct ErbWhiteningFilter {
    sig_len: usize,
    n_fft: usize,
    plan: Radix2FftPlan,
    /// One-sided amplitude weight $W[k]$ (`len = n_fft / 2 + 1`).
    gain_bins: Vec<f64>,
    /// Pre-scaled inverse-FFT weight (`W[k]/n_fft` at DC/Nyquist, `2*W[k]/n_fft` inside).
    scaled_bins: Vec<f64>,
}

impl ErbWhiteningFilter {
    /// Derives the energy-normalized 36-ERB whitening operator $W(f)$ from an active
    /// [`UattCertTargetCache`], external noise variance `external_noise_sq`, and per-macro-region
    /// coherence flags `reg_coherent` (`[LF, MF, HF]`).
    pub(in crate::solver::pass3_varpro) fn from_uatt_cache(
        cache: &UattCertTargetCache,
        target_post: &[f32],
        external_noise_sq: f64,
        reg_coherent: [bool; 3],
    ) -> Result<Self, TrainError> {
        let bank = cache.bank();
        let sig_len = bank.sig_len;
        if target_post.len() != sig_len {
            return Err(TrainError::InvalidDimensions {
                context: "ErbWhiteningFilter::from_uatt_cache",
                expected: sig_len,
                actual: target_post.len(),
            });
        }
        let n_fft = bank.n_fft;
        let half = n_fft / 2;
        let num_bins = half + 1;
        let sigma_noise_sq = external_noise_sq.max(0.0);
        let y64: Vec<f64> = target_post.iter().map(|&v| f64::from(v)).collect();
        // Estimate the ERB band power spectrum with a Hann-tapered copy of `target_post`
        // so rectangular end-discontinuity leakage on truncated tones never flags silent bands
        // as excited (`<= -40 dB`) or over-boosts edge transients by `400x`.
        let mut y_win = vec![0.0_f64; sig_len];
        if sig_len >= 8 {
            let denom = (sig_len - 1) as f64;
            for (i, dst) in y_win.iter_mut().enumerate() {
                let w_hann = 0.5 * (1.0 - (core::f64::consts::TAU * (i as f64) / denom).cos());
                *dst = y64[i] * w_hann;
            }
        }
        let win_e: f64 = y_win.iter().map(|&v| v * v).sum();
        let spec_src: &[f64] = if win_e > 1.0e-18 { &y_win } else { &y64 };
        let mut ws = PairedFftWorkspace::new(n_fft);
        let (mut yr, mut yi) = (vec![0.0_f64; num_bins], vec![0.0_f64; num_bins]);
        paired_real_forward_unwindowed(
            &bank.plan_global,
            spec_src,
            None,
            &mut ws,
            (&mut yr, &mut yi),
            None,
        );

        let inv_n = 1.0 / (n_fft as f64);
        let mut p_erb = [0.0_f64; N_ERB_BANDS];
        let nb = bank.bands.len().min(N_ERB_BANDS);
        for b_idx in 0..nb {
            let b = &bank.bands[b_idx];
            let mut p_acc = 0.0_f64;
            for i in 0..b.k_len {
                let k = b.k_start + i;
                if k < num_bins {
                    let g2 = b.g_re[i] * b.g_re[i] + b.g_im[i] * b.g_im[i];
                    let mult = if k == 0 || k == half { 1.0 } else { 2.0 };
                    p_acc += mult * g2 * (yr[k] * yr[k] + yi[k] * yi[k]);
                }
            }
            p_erb[b_idx] = p_acc * inv_n;
        }
        // Compensate the Hann window energy loss (~3/8) so `p_erb` remains on the same physical
        // scale as `sigma_noise_sq * sig_len * ...` for noise-floor clamping.
        if win_e > 1.0e-18 {
            let raw_e: f64 = y64.iter().map(|&v| v * v).sum();
            let scale_e = raw_e / win_e;
            for p in &mut p_erb[..nb] {
                *p *= scale_e;
            }
        }
        let p_max = p_erb.iter().copied().fold(0.0_f64, f64::max);
        let eps_band = (ERB_WHITEN_NOTCH_FLOOR * ERB_WHITEN_NOTCH_FLOOR) * p_max + 1.0e-18;

        let mut alpha = [0.0_f64; N_ERB_BANDS];
        let mut spec_w_sq = vec![0.0_f64; num_bins];
        let mut erb_gain_sq_sum = vec![0.0_f64; num_bins];

        for b_idx in 0..nb {
            let b = &bank.bands[b_idx];
            let reg = macro_region_for_freq(b.fc_hz);
            let g_k = if reg_coherent[reg] { 1.0 } else { 0.0 };
            let g2_sum: f64 = b
                .g_re
                .iter()
                .zip(&b.g_im)
                .map(|(&re, &im)| re * re + im * im)
                .sum();
            let p_noise_k = sigma_noise_sq * (sig_len as f64) * (2.0 * g2_sum * inv_n);
            let denom = (p_erb[b_idx] + p_noise_k).max(eps_band);
            alpha[b_idx] = g_k / denom;
            for i in 0..b.k_len {
                let k = b.k_start + i;
                if k < num_bins {
                    let g2 = b.g_re[i] * b.g_re[i] + b.g_im[i] * b.g_im[i];
                    erb_gain_sq_sum[k] += g2;
                    spec_w_sq[k] += alpha[b_idx] * g2;
                }
            }
        }

        let alpha_oob_lf = (0.25 / p_max.max(1.0e-18)).min(0.25 * alpha[0]);
        let alpha_oob_hf = (0.25 / p_max.max(1.0e-18)).min(0.25 * alpha[nb.saturating_sub(1)]);
        let bin_hz = bank.sample_rate_hz / (n_fft as f64);
        for k in 0..num_bins {
            let f_hz = (k as f64) * bin_hz;
            if f_hz < 20.0 {
                let oob_gain_sq = (1.0 - erb_gain_sq_sum[k]).clamp(0.0, 1.0);
                spec_w_sq[k] += alpha_oob_lf * oob_gain_sq;
            } else if f_hz > bank.preset.f_hi_hz {
                let oob_gain_sq = (1.0 - erb_gain_sq_sum[k]).clamp(0.0, 1.0);
                spec_w_sq[k] += alpha_oob_hf * oob_gain_sq;
            }
        }

        let mut gain_bins: Vec<f64> = spec_w_sq.iter().map(|&v| v.max(0.0).sqrt()).collect();
        if !gain_bins.iter().any(|&v| v > 0.0) {
            gain_bins.fill(1.0);
        }

        let mut filter = Self {
            sig_len,
            n_fft,
            plan: bank.plan_global.clone(),
            scaled_bins: Self::build_scaled_bins(&gain_bins, n_fft, half),
            gain_bins,
        };

        let y_norm: f64 = y64.iter().map(|&v| v * v).sum::<f64>().sqrt();
        let mut y_w = vec![0.0_f64; sig_len];
        filter.filter_pair_into(&mut ws, &y64, None, &mut y_w, None)?;
        let y_w_norm: f64 = y_w.iter().map(|&v| v * v).sum::<f64>().sqrt();
        if y_norm > 1.0e-18 && y_w_norm > 1.0e-18 {
            let c_norm = y_norm / y_w_norm;
            for g in &mut filter.gain_bins {
                *g *= c_norm;
            }
            for sb in &mut filter.scaled_bins {
                *sb *= c_norm;
            }
        }

        Ok(filter)
    }

    #[inline]
    fn build_scaled_bins(gain_bins: &[f64], n_fft: usize, half: usize) -> Vec<f64> {
        let inv_n = 1.0 / (n_fft as f64);
        let two_inv_n = 2.0 * inv_n;
        gain_bins
            .iter()
            .enumerate()
            .map(|(k, &w)| {
                if k == 0 || k == half {
                    w * inv_n
                } else {
                    w * two_inv_n
                }
            })
            .collect()
    }

    /// Returns a reusable paired-FFT workspace sized for `self.n_fft`.
    #[inline]
    #[must_use]
    pub(in crate::solver::pass3_varpro) fn make_workspace(&self) -> PairedFftWorkspace {
        PairedFftWorkspace::new(self.n_fft)
    }

    /// Expected time-domain signal length `sig_len`.
    #[cfg(test)]
    #[inline]
    #[must_use]
    pub(in crate::solver::pass3_varpro) const fn sig_len(&self) -> usize {
        self.sig_len
    }

    /// Borrowed one-sided amplitude weights $W[k]$ (`len = n_fft / 2 + 1`).
    #[cfg(test)]
    #[inline]
    #[must_use]
    pub(in crate::solver::pass3_varpro) fn gain_bins(&self) -> &[f64] {
        &self.gain_bins
    }

    /// Applies the linear whitening operator $S_W$ to up to two real signals `s0` (+ optional
    /// `s1_opt`) in a single paired FFT round-trip.
    pub(in crate::solver::pass3_varpro) fn filter_pair_into(
        &self,
        ws: &mut PairedFftWorkspace,
        s0: &[f64],
        s1_opt: Option<&[f64]>,
        out0: &mut [f64],
        out1_opt: Option<&mut [f64]>,
    ) -> Result<(), TrainError> {
        let num_bins = self.n_fft / 2 + 1;
        let (mut r0, mut i0) = (vec![0.0_f64; num_bins], vec![0.0_f64; num_bins]);
        let (mut r1, mut i1) = if s1_opt.is_some() {
            (vec![0.0_f64; num_bins], vec![0.0_f64; num_bins])
        } else {
            (Vec::new(), Vec::new())
        };
        self.filter_pair_with_scratch(
            ws,
            (&mut r0, &mut i0, &mut r1, &mut i1),
            s0,
            s1_opt,
            out0,
            out1_opt,
        )
    }

    fn filter_pair_with_scratch(
        &self,
        ws: &mut PairedFftWorkspace,
        spec_bufs: (&mut [f64], &mut [f64], &mut [f64], &mut [f64]),
        s0: &[f64],
        s1_opt: Option<&[f64]>,
        out0: &mut [f64],
        mut out1_opt: Option<&mut [f64]>,
    ) -> Result<(), TrainError> {
        if s0.len() != self.sig_len || out0.len() != self.sig_len {
            return Err(TrainError::InvalidDimensions {
                context: "ErbWhiteningFilter::filter_pair_into(s0)",
                expected: self.sig_len,
                actual: s0.len().min(out0.len()),
            });
        }
        if let Some(s1) = s1_opt
            && s1.len() != self.sig_len
        {
            return Err(TrainError::InvalidDimensions {
                context: "ErbWhiteningFilter::filter_pair_into(s1)",
                expected: self.sig_len,
                actual: s1.len(),
            });
        }
        if let Some(ref out1) = out1_opt
            && out1.len() != self.sig_len
        {
            return Err(TrainError::InvalidDimensions {
                context: "ErbWhiteningFilter::filter_pair_into(out1)",
                expected: self.sig_len,
                actual: out1.len(),
            });
        }

        let num_bins = self.n_fft / 2 + 1;
        let (r0, i0, r1, i1) = spec_bufs;

        paired_real_forward_unwindowed(
            &self.plan,
            s0,
            s1_opt,
            ws,
            (&mut r0[..num_bins], &mut i0[..num_bins]),
            if s1_opt.is_some() {
                Some((&mut r1[..num_bins], &mut i1[..num_bins]))
            } else {
                None
            },
        );

        for (k, &sc) in self.scaled_bins.iter().enumerate() {
            r0[k] *= sc;
            i0[k] *= sc;
        }
        out0.fill(0.0);
        if s1_opt.is_some() {
            for (k, &sc) in self.scaled_bins.iter().enumerate() {
                r1[k] *= sc;
                i1[k] *= sc;
            }
            if let Some(ref mut out1) = out1_opt {
                out1.fill(0.0);
            }
        }

        paired_real_backward_unwindowed(
            &self.plan,
            (&r0[..num_bins], &i0[..num_bins]),
            if s1_opt.is_some() {
                Some((&r1[..num_bins], &i1[..num_bins]))
            } else {
                None
            },
            ws,
            out0,
            out1_opt,
        );
        Ok(())
    }

    /// Pre-whitens a column-major `f32` matrix `feats` (`dim` columns of length `sig_len`) and
    /// target vector `tgt` (`sig_len`) in-place via paired FFTs (`2` columns per round-trip).
    pub(in crate::solver::pass3_varpro) fn filter_col_major_matrix_and_target(
        &self,
        feats: &mut [f32],
        tgt: &mut [f32],
        dim: usize,
    ) -> Result<(), TrainError> {
        let m = self.sig_len;
        if tgt.len() != m || feats.len() < dim.saturating_mul(m) {
            return Err(TrainError::InvalidDimensions {
                context: "ErbWhiteningFilter::filter_col_major_matrix_and_target",
                expected: dim.saturating_mul(m),
                actual: feats.len().min(tgt.len().saturating_mul(dim.max(1))),
            });
        }
        let num_bins = self.n_fft / 2 + 1;
        let even_cols = (dim / 2) * 2;
        if even_cols > 0 {
            struct ErbPairScratch<'a> {
                s0: &'a mut [f64],
                s1: &'a mut [f64],
                o0: &'a mut [f64],
                o1: &'a mut [f64],
                r0: &'a mut [f64],
                i0: &'a mut [f64],
                r1: &'a mut [f64],
                i1: &'a mut [f64],
            }
            let mut pairs: Vec<&mut [f32]> =
                feats[..even_cols * m].chunks_exact_mut(2 * m).collect();
            let filter_pair_slice = |pair: &mut [f32],
                                     ws: &mut PairedFftWorkspace,
                                     bufs: ErbPairScratch<'_>|
             -> Result<(), TrainError> {
                if pair.iter().all(|&v| v == 0.0) {
                    return Ok(());
                }
                let ErbPairScratch {
                    s0,
                    s1,
                    o0,
                    o1,
                    r0,
                    i0,
                    r1,
                    i1,
                } = bufs;
                let (col0_slice, col1_slice) = pair.split_at_mut(m);
                for (dst, &v) in s0.iter_mut().zip(col0_slice.iter()) {
                    *dst = f64::from(v);
                }
                for (dst, &v) in s1.iter_mut().zip(col1_slice.iter()) {
                    *dst = f64::from(v);
                }
                self.filter_pair_with_scratch(ws, (r0, i0, r1, i1), s0, Some(s1), o0, Some(o1))?;
                for (dst, &v) in col0_slice.iter_mut().zip(o0.iter()) {
                    *dst = v as f32;
                }
                for (dst, &v) in col1_slice.iter_mut().zip(o1.iter()) {
                    *dst = v as f32;
                }
                Ok(())
            };
            let run_pairs_sequential = |pairs: &mut [&mut [f32]]| -> Result<(), TrainError> {
                let mut ws = self.make_workspace();
                let mut s0 = vec![0.0_f64; m];
                let mut s1 = vec![0.0_f64; m];
                let mut o0 = vec![0.0_f64; m];
                let mut o1 = vec![0.0_f64; m];
                let mut r0 = vec![0.0_f64; num_bins];
                let mut i0 = vec![0.0_f64; num_bins];
                let mut r1 = vec![0.0_f64; num_bins];
                let mut i1 = vec![0.0_f64; num_bins];
                for pair in pairs.iter_mut() {
                    filter_pair_slice(
                        pair,
                        &mut ws,
                        ErbPairScratch {
                            s0: &mut s0,
                            s1: &mut s1,
                            o0: &mut o0,
                            o1: &mut o1,
                            r0: &mut r0,
                            i0: &mut i0,
                            r1: &mut r1,
                            i1: &mut i1,
                        },
                    )?;
                }
                Ok(())
            };
            #[cfg(not(target_arch = "wasm32"))]
            if pairs.len() >= 4 && self.n_fft >= 4_096 {
                let workers = std::thread::available_parallelism()
                    .map_or(4, |n| n.get())
                    .clamp(2, 8);
                let chunk_pairs = pairs.len().div_ceil(workers);
                let results: Vec<Result<(), TrainError>> = std::thread::scope(|s| {
                    let mut handles = Vec::new();
                    for chunk in pairs.chunks_mut(chunk_pairs) {
                        handles.push(s.spawn(move || {
                            let mut ws = self.make_workspace();
                            let mut s0 = vec![0.0_f64; m];
                            let mut s1 = vec![0.0_f64; m];
                            let mut o0 = vec![0.0_f64; m];
                            let mut o1 = vec![0.0_f64; m];
                            let mut r0 = vec![0.0_f64; num_bins];
                            let mut i0 = vec![0.0_f64; num_bins];
                            let mut r1 = vec![0.0_f64; num_bins];
                            let mut i1 = vec![0.0_f64; num_bins];
                            for pair in chunk {
                                filter_pair_slice(
                                    pair,
                                    &mut ws,
                                    ErbPairScratch {
                                        s0: &mut s0,
                                        s1: &mut s1,
                                        o0: &mut o0,
                                        o1: &mut o1,
                                        r0: &mut r0,
                                        i0: &mut i0,
                                        r1: &mut r1,
                                        i1: &mut i1,
                                    },
                                )?;
                            }
                            Ok(())
                        }));
                    }
                    handles
                        .into_iter()
                        .map(|h| h.join().expect("erb whitening thread"))
                        .collect()
                });
                for res in results {
                    res?;
                }
            } else {
                run_pairs_sequential(&mut pairs)?;
            }
            #[cfg(target_arch = "wasm32")]
            run_pairs_sequential(&mut pairs)?;
        }

        let mut ws = self.make_workspace();
        let mut s0 = vec![0.0_f64; m];
        let mut s1 = vec![0.0_f64; m];
        let mut o0 = vec![0.0_f64; m];
        let mut o1 = vec![0.0_f64; m];
        let mut r0 = vec![0.0_f64; num_bins];
        let mut i0 = vec![0.0_f64; num_bins];
        let mut r1 = vec![0.0_f64; num_bins];
        let mut i1 = vec![0.0_f64; num_bins];
        if even_cols < dim {
            let c = even_cols;
            for (dst, &v) in s0.iter_mut().zip(&feats[c * m..(c + 1) * m]) {
                *dst = f64::from(v);
            }
            for (dst, &v) in s1.iter_mut().zip(tgt.iter()) {
                *dst = f64::from(v);
            }
            self.filter_pair_with_scratch(
                &mut ws,
                (&mut r0, &mut i0, &mut r1, &mut i1),
                &s0,
                Some(&s1),
                &mut o0,
                Some(&mut o1),
            )?;
            for (dst, &v) in feats[c * m..(c + 1) * m].iter_mut().zip(&o0) {
                *dst = v as f32;
            }
            for (dst, &v) in tgt.iter_mut().zip(&o1) {
                *dst = v as f32;
            }
        } else {
            for (dst, &v) in s0.iter_mut().zip(tgt.iter()) {
                *dst = f64::from(v);
            }
            self.filter_pair_with_scratch(
                &mut ws,
                (&mut r0, &mut i0, &mut r1, &mut i1),
                &s0,
                None,
                &mut o0,
                None,
            )?;
            for (dst, &v) in tgt.iter_mut().zip(&o0) {
                *dst = v as f32;
            }
        }
        Ok(())
    }

    /// Pre-whitens a single `f32` column vector `col` (`len = sig_len`) returning a fresh `Vec<f32>`.
    pub(in crate::solver::pass3_varpro) fn filter_col_f32(
        &self,
        col: &[f32],
    ) -> Result<Vec<f32>, TrainError> {
        let m = self.sig_len;
        if col.len() != m {
            return Err(TrainError::InvalidDimensions {
                context: "ErbWhiteningFilter::filter_col_f32",
                expected: m,
                actual: col.len(),
            });
        }
        let s0: Vec<f64> = col.iter().map(|&v| f64::from(v)).collect();
        let mut o0 = vec![0.0_f64; m];
        let mut ws = self.make_workspace();
        self.filter_pair_into(&mut ws, &s0, None, &mut o0, None)?;
        Ok(o0.into_iter().map(|v| v as f32).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::losses::fft::paired_real_backward_unwindowed;

    #[test]
    fn test_erb_whitening_energy_matching_parseval_and_2band_hf_recovery() {
        let sr = 48_000.0_f64;
        let m = 1_024_usize;
        let tau = core::f64::consts::TAU;

        // Strong sub/bass tone + 25 dB quieter HF tone where unweighted MSE biases LF over HF.
        let mut dry = vec![0.0_f64; m];
        let mut tgt = vec![0.0_f64; m];
        let mut col_lf = vec![0.0_f32; m];
        let mut col_hf = vec![0.0_f32; m];
        for i in 0..m {
            let t = (i as f64) / sr;
            let env = 0.5 * (1.0 - (tau * (i as f64) / ((m - 1) as f64)).cos());
            let lf = env * (tau * 120.0 * t).sin();
            let hf = env * 0.056 * (tau * 6_400.0 * t).sin();
            col_lf[i] = lf as f32;
            col_hf[i] = hf as f32;
            dry[i] = lf + hf;
            tgt[i] = 0.75 * lf + 1.25 * hf;
        }
        let tgt32: Vec<f32> = tgt.iter().map(|&v| v as f32).collect();

        let cache = UattCertTargetCache::new(&dry, &tgt, &tgt, sr, 0.0).unwrap();
        let wf = ErbWhiteningFilter::from_uatt_cache(&cache, &tgt32, 0.0, [true; 3]).unwrap();
        assert_eq!(wf.sig_len(), m);

        // Energy matching invariant: ||y_W||_2 == ||y||_2.
        let y_norm: f64 = tgt.iter().map(|&v| v * v).sum::<f64>().sqrt();
        let tgt_w = wf.filter_col_f32(&tgt32).unwrap();
        let y_w_norm: f64 = tgt_w
            .iter()
            .map(|&v| f64::from(v) * f64::from(v))
            .sum::<f64>()
            .sqrt();
        assert!(
            (y_norm - y_w_norm).abs() / y_norm < 1.0e-5,
            "y_norm={y_norm} y_w_norm={y_w_norm}"
        );

        // Matrix + target batch filtering matches single-column filter exactly and boosts HF weight.
        let mut feats = Vec::with_capacity(2 * m);
        feats.extend_from_slice(&col_lf);
        feats.extend_from_slice(&col_hf);
        let mut tgt_batch = tgt32.clone();
        wf.filter_col_major_matrix_and_target(&mut feats, &mut tgt_batch, 2)
            .unwrap();
        for (a, b) in tgt_batch.iter().zip(&tgt_w) {
            assert!((a - b).abs() < 1.0e-5);
        }
        let e_lf_raw: f64 = col_lf.iter().map(|&v| f64::from(v).powi(2)).sum();
        let e_hf_raw: f64 = col_hf.iter().map(|&v| f64::from(v).powi(2)).sum();
        let e_lf_w: f64 = feats[..m].iter().map(|&v| f64::from(v).powi(2)).sum();
        let e_hf_w: f64 = feats[m..].iter().map(|&v| f64::from(v).powi(2)).sum();
        let ratio_raw = e_hf_raw / e_lf_raw;
        let ratio_w = e_hf_w / e_lf_w;
        assert!(
            ratio_w > 20.0 * ratio_raw,
            "whitening should flatten LF-vs-HF imbalance: ratio_raw={ratio_raw} ratio_w={ratio_w}"
        );

        // Flat-unit identity check on backward/forward normalization.
        let plan = cache.bank().plan_global.clone();
        let n_fft = cache.bank().n_fft;
        let num_bins = n_fft / 2 + 1;
        let flat = ErbWhiteningFilter {
            sig_len: m,
            n_fft,
            plan: plan.clone(),
            gain_bins: vec![1.0; num_bins],
            scaled_bins: ErbWhiteningFilter::build_scaled_bins(
                &vec![1.0; num_bins],
                n_fft,
                n_fft / 2,
            ),
        };
        let mut ws = flat.make_workspace();
        let mut out = vec![0.0_f64; m];
        flat.filter_pair_into(&mut ws, &tgt, None, &mut out, None)
            .unwrap();
        for (a, b) in tgt.iter().zip(&out) {
            assert!((a - b).abs() < 1.0e-11);
        }

        // Region coherence masking zeroes LF bins while preserving HF bins, and noise floor caps gain.
        let wf_hf_only =
            ErbWhiteningFilter::from_uatt_cache(&cache, &tgt32, 1.0e-3, [false, true, true])
                .unwrap();
        let bin_hz = sr / (n_fft as f64);
        let k_low = (80.0 / bin_hz).round() as usize;
        let k_hi = (6_400.0 / bin_hz).round() as usize;
        let k_nyq_oob = (22_000.0 / bin_hz).round() as usize;
        assert!(wf_hf_only.gain_bins()[k_low] < wf_hf_only.gain_bins()[k_hi] * 0.1);
        assert!(wf_hf_only.gain_bins()[k_nyq_oob] > 0.0);
        assert!(wf_hf_only.gain_bins().iter().all(|v| v.is_finite()));

        // Regression sanity on all-incoherent fallback, zero target fallback, odd column counts,
        // and dimension-mismatch errors.
        let wf_all_off =
            ErbWhiteningFilter::from_uatt_cache(&cache, &tgt32, 0.0, [false, false, false])
                .unwrap();
        assert!((wf_all_off.gain_bins()[k_low] - wf_all_off.gain_bins()[k_hi]).abs() < 1.0e-9);
        assert!(ErbWhiteningFilter::from_uatt_cache(&cache, &tgt32[..16], 0.0, [true; 3]).is_err());

        let zero_tgt = vec![0.0_f32; m];
        let zero_tgt64 = vec![0.0_f64; m];
        let cache_zero =
            UattCertTargetCache::new(&zero_tgt64, &zero_tgt64, &zero_tgt64, sr, 0.0).unwrap();
        let wf_zero =
            ErbWhiteningFilter::from_uatt_cache(&cache_zero, &zero_tgt, 0.0, [true; 3]).unwrap();
        assert!(
            wf_zero
                .gain_bins()
                .iter()
                .all(|v| v.is_finite() && *v >= 0.0)
                && wf_zero.gain_bins().iter().any(|&v| v > 0.0)
        );

        // Odd column count (dim = 3) exercises the paired-FFT trailing column + target branch.
        let mut feats_odd = vec![0.0_f32; 3 * m];
        feats_odd[..m].copy_from_slice(&col_lf);
        feats_odd[m..2 * m].copy_from_slice(&col_hf);
        feats_odd[2 * m..].copy_from_slice(&col_lf);
        let mut tgt_odd = tgt32.clone();
        wf.filter_col_major_matrix_and_target(&mut feats_odd, &mut tgt_odd, 3)
            .unwrap();
        for (a, b) in tgt_odd.iter().zip(&tgt_w) {
            assert!((a - b).abs() < 1.0e-5);
        }

        // Dimension mismatch checks fail closed with InvalidDimensions.
        assert!(wf.filter_col_f32(&tgt32[..8]).is_err());
        let mut bad_tgt = vec![0.0_f32; 8];
        assert!(
            wf.filter_col_major_matrix_and_target(&mut feats_odd, &mut bad_tgt, 3)
                .is_err()
        );
        assert!(
            flat.filter_pair_into(&mut ws, &tgt[..8], None, &mut out, None)
                .is_err()
        );
        assert!(
            flat.filter_pair_into(&mut ws, &tgt, Some(&tgt[..8]), &mut out, None)
                .is_err()
        );
        let mut bad_out1 = vec![0.0_f64; 8];
        assert!(
            flat.filter_pair_into(&mut ws, &tgt, Some(&tgt), &mut out, Some(&mut bad_out1))
                .is_err()
        );

        // Exercise direct backward helper scaling reference (keeps paired_real_backward_unwindowed import cleanly exercised).
        let mut dummy = vec![0.0_f64; m];
        paired_real_backward_unwindowed(
            &plan,
            (&vec![0.0; num_bins], &vec![0.0; num_bins]),
            None,
            &mut ws,
            &mut dummy,
            None,
        );
        assert!(dummy.iter().all(|&v| v == 0.0));
    }
}
