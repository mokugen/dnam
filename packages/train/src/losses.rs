//! Shared FFT, thermal-hiss noise-floor utilities, 33-band Welch `LTAS`, compatibility
//! shims (`CompositeLossEvaluator` delegating internally to `dnam_train::perceptual::UattLossEvaluator`),
//! and 4-tier quality certification (`ref[qual.companion.suite]`, `ref[qual.tiers.benchmark-matrix]`).

pub mod certification;
pub mod fft;
pub mod ltas;
pub mod noise_floor;

use core::f64::consts::PI;

use crate::error::TrainError;
use crate::perceptual::loss::{SharedUattLossEvaluator, UattLossConfig, UattLossWeights};

pub use certification::{
    ChannelCertTargetCache, DRY_SILENCE_EPS, DrySilentGapMask, MIN_DRY_SILENT_GAP_SECS,
    POST_T60_GAP_AMP_RATIO, SEG_ESR_UNEXCITED_BAND_AMP_RATIO, SEG_ESR_UNEXCITED_BAND_GUARD_RATIO,
    StereoCertTargetCache, TierCertificationReport, TierQualityFloors, certify_tier_audio,
    certify_tier_audio_with_cache, certify_tier_audio_with_gaps, check_adjacent_tier_monotone,
    is_tier_pair_monotone,
};
pub use fft::{Radix2FftPlan, build_hann_window, compute_welch_seg_starts};
pub use ltas::{
    LtasChannelReport, LtasInterval, LtasLossMode, Welch33TargetCache,
    canonical_ltas_33_centers_hz, canonical_ltas_33_intervals_hz, compute_ltas_channel,
    eval_ltas_and_nyquist_fused, eval_ltas_loss_and_adjoint, eval_nyquist_hinge_and_adjoint,
};
pub use noise_floor::{
    EXCESS_TAU_FRAC, EXCESS_TAU_MIN, ONE_DB_POWER_FACTOR, SNR_EPS, smooth_excess_sq, snr_weight,
};

/// Dynamic 8-term loss weights evaluated at any cosine homotopy progress `p in [0, 1]`
/// (`ref[train.pipeline.backbone-trajectory-opt]`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CompositeLossWeights {
    /// Degree-7 Bézout `bESR` weight (`0.05 -> 1.00`, mapped onto `w_phase_lock`).
    pub w_besr: f64,
    /// 5-scale 32-probe `MR-IIR` weight (`0.60 -> 0.25`, mapped onto `w_dyn_env` / `w_mod_am`).
    pub w_mr_iir: f64,
    /// 1-D spectral optimal transport (`SpecOT`) weight (`0.25 -> 0.10`, mapped onto `w_env_ot`).
    pub w_spec_ot: f64,
    /// 33-band constant-$Q$ `Gabor` envelope weight (`0.25 -> 0.15`, mapped onto `w_harm_fine` / `w_rba`).
    pub w_gabor: f64,
    /// Instantaneous frequency + group delay (`IF+GD`) weight (`0.0 -> 0.15`, mapped onto `w_fm_spin`).
    pub w_if_gd: f64,
    /// 33-band Welch `LTAS` weight (`0.10` constant, mapped onto `w_ltas_erb`).
    pub w_ltas: f64,
    /// `20 ms` segmental `SegESR` weight (`0.20 -> 0.10`, mapped onto `w_dyn_env`).
    pub w_seg_esr: f64,
    /// Ultrasonic above-20 kHz `UltrasonicHinge` weight (`0.25` constant, mapped onto `w_oob`).
    pub w_nyquist: f64,
    /// Energy-normalized time-domain waveform MSE weight (`0.0` on homotopy schedule).
    pub w_mse: f64,
}

impl CompositeLossWeights {
    /// Extracts fixed scalar weights from a [`CompositeLossConfig`].
    #[must_use]
    pub const fn from_config(cfg: &CompositeLossConfig) -> Self {
        Self {
            w_besr: cfg.w_besr,
            w_mr_iir: cfg.w_mr_iir,
            w_spec_ot: cfg.w_spec_ot,
            w_gabor: cfg.w_gabor,
            w_if_gd: cfg.w_if_gd,
            w_ltas: cfg.w_ltas,
            w_seg_esr: cfg.w_seg_esr,
            w_nyquist: cfg.w_nyquist,
            w_mse: cfg.w_mse,
        }
    }

    /// Evaluates the canonical Phase-2B cosine homotopy weight vector at `progress in [0, 1]`
    /// (`webgpu_and_varpro_solver.md` §2.2).
    #[must_use]
    pub fn homotopy_at(progress: f64) -> Self {
        let p = if progress.is_finite() {
            progress.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let h = 0.5 * (1.0 - (PI * p).cos());
        let p2 = (2.0 * p - 1.0).clamp(0.0, 1.0);
        let h_ifgd = 0.5 * (1.0 - (PI * p2).cos());
        Self {
            w_besr: 0.05 + 0.95 * h,
            w_mr_iir: 0.60 - 0.35 * h,
            w_spec_ot: 0.25 - 0.15 * h,
            w_gabor: 0.25 - 0.10 * h,
            w_if_gd: 0.15 * h_ifgd,
            w_ltas: 0.10,
            w_seg_esr: 0.20 - 0.10 * h,
            w_nyquist: 0.25,
            w_mse: 0.0,
        }
    }

    /// Projects legacy [`CompositeLossWeights`] onto orthogonal [`UattLossWeights`].
    #[must_use]
    pub fn to_uatt_weights(&self) -> UattLossWeights {
        UattLossWeights {
            w_phase_lock: self.w_besr.max(0.0),
            w_ltas_erb: self.w_ltas.max(0.0),
            w_harm_fine: self.w_gabor.max(0.0),
            w_skew_5view: 0.0,
            w_dyn_env: (self.w_mr_iir.max(0.0) + self.w_seg_esr.max(0.0)),
            w_mod_am: 0.0,
            w_bispectrum: 0.0,
            w_fm_spin: self.w_if_gd.max(0.0),
            w_stereo: 0.0,
            w_env_ot: self.w_spec_ot.max(0.0),
            w_oob: self.w_nyquist.max(0.0),
            w_rba: 0.0,
            w_tf_sinkhorn: 0.0,
            w_mse: self.w_mse.max(0.0),
        }
    }
}

impl Default for CompositeLossWeights {
    fn default() -> Self {
        Self::from_config(&CompositeLossConfig::default())
    }
}

/// Legacy compatibility configuration forwarded internally to [`SharedUattLossEvaluator`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CompositeLossConfig {
    /// Sample rate in Hz (`48_000.0` canonical).
    pub sample_rate_hz: f64,
    /// Pre-roll warmup frames excluded from score accumulation.
    pub warmup_frames: usize,
    /// Degree-7 Bézout `bESR` weight.
    pub w_besr: f64,
    /// 5-scale 32-probe `MR-IIR` weight.
    pub w_mr_iir: f64,
    /// 1-D spectral optimal transport (`SpecOT`) weight.
    pub w_spec_ot: f64,
    /// 33-band constant-$Q$ `Gabor` envelope/tilt weight.
    pub w_gabor: f64,
    /// Instantaneous frequency + group delay (`IF+GD`) weight.
    pub w_if_gd: f64,
    /// 33-band Welch `LTAS` loss weight.
    pub w_ltas: f64,
    /// Welch `LTAS` mode.
    pub ltas_mode: LtasLossMode,
    /// `20 ms` segmental `SegESR` envelope hinge weight.
    pub w_seg_esr: f64,
    /// Ultrasonic `[20 kHz, fs/2]` excess-energy stopband weight.
    pub w_nyquist: f64,
    /// Energy-normalized time-domain waveform MSE weight (`0.0` default).
    pub w_mse: f64,
    /// STFT FFT length (retained for struct-literal compatibility).
    pub stft_fft_size: usize,
}

impl Default for CompositeLossConfig {
    fn default() -> Self {
        Self {
            sample_rate_hz: 48_000.0,
            warmup_frames: 64,
            w_besr: 1.0,
            w_mr_iir: 0.35,
            w_spec_ot: 0.25,
            w_gabor: 0.35,
            w_if_gd: 0.25,
            w_ltas: 0.40,
            ltas_mode: LtasLossMode::LogSumExpMinimax {
                beta: 4.0,
                goal_db: 0.20,
            },
            w_seg_esr: 0.20,
            w_nyquist: 0.15,
            w_mse: 0.0,
            stft_fft_size: 256,
        }
    }
}

/// Per-component compatibility breakdown returned alongside total composite scalar loss.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CompositeLossBreakdown {
    /// Weighted sum over all enabled objective terms.
    pub total: f64,
    /// Unweighted PhaseLock (`bESR` shim) component.
    pub besr: f64,
    /// Unweighted dynamics (`MR-IIR` shim) component.
    pub mr_iir: f64,
    /// Unweighted transport (`SpecOT` shim) component.
    pub spec_ot: f64,
    /// Unweighted harmonic fine (`Gabor` shim) component.
    pub gabor: f64,
    /// Unweighted FM/Spin (`IF+GD` shim) component.
    pub if_gd: f64,
    /// Unweighted ERB LTAS component.
    pub ltas: f64,
    /// Unweighted dynamics (`SegESR` shim) component.
    pub seg_esr: f64,
    /// Unweighted OOB (`nyquist` shim) component.
    pub nyquist: f64,
    /// Unweighted energy-normalized time-domain MSE component.
    pub mse: f64,
}

/// Compatibility wrapper delegating internally to [`SharedUattLossEvaluator`] so external
/// `packages/capture` callers compile identically while running UATT + MSE gradients.
#[derive(Debug)]
pub struct CompositeLossEvaluator {
    config: CompositeLossConfig,
    len: usize,
    uatt: SharedUattLossEvaluator,
    ltas_pair: Option<(Welch33TargetCache, Welch33TargetCache)>,
}

impl CompositeLossEvaluator {
    /// Builds target caches for a stereo reference capsule pair `(target_l, target_r)`.
    pub fn new(
        target_l: &[f64],
        target_r: &[f64],
        config: CompositeLossConfig,
    ) -> Result<Self, TrainError> {
        Self::new_with_noise(target_l, target_r, None, None, config)
    }

    /// Builds target caches paired with repeatability noise-floor recordings `(noise_l, noise_r)`.
    pub fn new_with_noise(
        target_l: &[f64],
        target_r: &[f64],
        noise_l: Option<&[f64]>,
        noise_r: Option<&[f64]>,
        config: CompositeLossConfig,
    ) -> Result<Self, TrainError> {
        let len = target_l.len();
        if len == 0 || target_r.len() != len {
            return Err(TrainError::InvalidDimensions {
                context: "CompositeLossEvaluator::new",
                expected: len.max(1),
                actual: target_r.len(),
            });
        }
        let w = config.warmup_frames.min(len);
        if let Some(nl) = noise_l
            && (nl.len() < len || !nl[..len].iter().all(|v| v.is_finite()))
        {
            return Err(TrainError::InvalidDimensions {
                context: "CompositeLossEvaluator::new_with_noise(noise_l)",
                expected: len,
                actual: nl.len(),
            });
        }
        if let Some(nr) = noise_r
            && (nr.len() < len || !nr[..len].iter().all(|v| v.is_finite()))
        {
            return Err(TrainError::InvalidDimensions {
                context: "CompositeLossEvaluator::new_with_noise(noise_r)",
                expected: len,
                actual: nr.len(),
            });
        }
        let mut dry_guide = vec![0.0_f64; len];
        for i in 0..len {
            dry_guide[i] = 0.5 * (target_l[i] + target_r[i]);
        }
        let noise_sq_l = noise_l.map_or(0.0, |ns| {
            let cnt = len.saturating_sub(w).max(1) as f64;
            ns[w..len].iter().map(|&v| v * v).sum::<f64>() / cnt
        });
        let noise_sq_r = noise_r.map_or(0.0, |ns| {
            let cnt = len.saturating_sub(w).max(1) as f64;
            ns[w..len].iter().map(|&v| v * v).sum::<f64>() / cnt
        });
        let ext_noise_sq = 0.5 * (noise_sq_l + noise_sq_r);
        let mut init_w = CompositeLossWeights::from_config(&config).to_uatt_weights();
        let ltas_pair = if config.w_ltas > 0.0 {
            init_w.w_ltas_erb = 0.0;
            Some((
                Welch33TargetCache::new(target_l, w, config.sample_rate_hz)?,
                Welch33TargetCache::new(target_r, w, config.sample_rate_hz)?,
            ))
        } else {
            None
        };
        let uatt = SharedUattLossEvaluator::new(
            &dry_guide,
            target_l,
            target_r,
            UattLossConfig {
                sample_rate_hz: config.sample_rate_hz,
                warmup: w,
                external_noise_sq: ext_noise_sq,
                is_stereo: false,
                weights: init_w,
                ..UattLossConfig::default()
            },
        )?;
        Ok(Self {
            config,
            len,
            uatt,
            ltas_pair,
        })
    }

    /// Eagerly builds evaluator caches for homotopy optimization (`C4.1` delegates to `new_with_noise`).
    pub fn new_for_homotopy(
        target_l: &[f64],
        target_r: &[f64],
        noise_l: Option<&[f64]>,
        noise_r: Option<&[f64]>,
        config: CompositeLossConfig,
    ) -> Result<Self, TrainError> {
        Self::new_with_noise(target_l, target_r, noise_l, noise_r, config)
    }

    /// Evaluates stereo composite loss with explicit dynamic weights and optionally fills
    /// reverse-mode gradients `[d_l, d_r]`.
    pub fn eval_and_adjoint_with_weights(
        &self,
        pred_l: &[f64],
        pred_r: &[f64],
        weights: CompositeLossWeights,
        mut grad_l_opt: Option<&mut [f64]>,
        mut grad_r_opt: Option<&mut [f64]>,
    ) -> Result<CompositeLossBreakdown, TrainError> {
        if pred_l.len() != self.len || pred_r.len() != self.len {
            return Err(TrainError::InvalidDimensions {
                context: "CompositeLossEvaluator::eval_and_adjoint",
                expected: self.len,
                actual: pred_l.len().min(pred_r.len()),
            });
        }
        let mut u_w = weights.to_uatt_weights();
        let use_welch_ltas = weights.w_ltas > 0.0 && self.ltas_pair.is_some();
        if use_welch_ltas {
            u_w.w_ltas_erb = 0.0;
        }
        let bd = self.uatt.eval_and_adjoint(
            pred_l,
            pred_r,
            &u_w,
            grad_l_opt.as_deref_mut(),
            grad_r_opt.as_deref_mut(),
        )?;
        let (total, ltas_raw) =
            if let (true, Some((ltas_l, ltas_r))) = (use_welch_ltas, self.ltas_pair.as_ref()) {
                let mut g_ltas_l = grad_l_opt.as_ref().map(|_| vec![0.0_f64; self.len]);
                let mut g_ltas_r = grad_r_opt.as_ref().map(|_| vec![0.0_f64; self.len]);
                let val_l = eval_ltas_loss_and_adjoint(
                    ltas_l,
                    pred_l,
                    self.config.ltas_mode,
                    0.0,
                    g_ltas_l.as_deref_mut(),
                );
                let val_r = eval_ltas_loss_and_adjoint(
                    ltas_r,
                    pred_r,
                    self.config.ltas_mode,
                    0.0,
                    g_ltas_r.as_deref_mut(),
                );
                let scale = 0.5 * weights.w_ltas;
                if let (Some(dst), Some(src)) = (grad_l_opt, g_ltas_l.as_deref()) {
                    for (d, &s) in dst.iter_mut().zip(src) {
                        *d += scale * s;
                    }
                }
                if let (Some(dst), Some(src)) = (grad_r_opt, g_ltas_r.as_deref()) {
                    for (d, &s) in dst.iter_mut().zip(src) {
                        *d += scale * s;
                    }
                }
                (bd.total + scale * (val_l + val_r), 0.5 * (val_l + val_r))
            } else {
                let unweight_ltas = if u_w.w_ltas_erb > 0.0 {
                    bd.ltas_erb / u_w.w_ltas_erb
                } else {
                    0.0
                };
                (bd.total, unweight_ltas)
            };
        let unweight = |val: f64, w: f64| -> f64 { if w > 0.0 { val / w } else { 0.0 } };
        let dyn_raw = unweight(bd.dyn_env, u_w.w_dyn_env);
        Ok(CompositeLossBreakdown {
            total,
            besr: unweight(bd.phase_lock, u_w.w_phase_lock),
            mr_iir: if weights.w_mr_iir > 0.0 { dyn_raw } else { 0.0 },
            spec_ot: unweight(bd.env_ot, u_w.w_env_ot),
            gabor: unweight(bd.harm_fine, u_w.w_harm_fine),
            if_gd: unweight(bd.fm_spin, u_w.w_fm_spin),
            ltas: ltas_raw,
            seg_esr: if weights.w_seg_esr > 0.0 {
                dyn_raw
            } else {
                0.0
            },
            nyquist: unweight(bd.oob, u_w.w_oob),
            mse: unweight(bd.mse, u_w.w_mse),
        })
    }

    /// Evaluates stereo composite loss and optionally fills exact reverse-mode gradients `[d_l, d_r]`.
    pub fn eval_and_adjoint(
        &self,
        pred_l: &[f64],
        pred_r: &[f64],
        grad_l_opt: Option<&mut [f64]>,
        grad_r_opt: Option<&mut [f64]>,
    ) -> Result<CompositeLossBreakdown, TrainError> {
        self.eval_and_adjoint_with_weights(
            pred_l,
            pred_r,
            CompositeLossWeights::from_config(&self.config),
            grad_l_opt,
            grad_r_opt,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_composite_loss_compat_shim_fd_and_homotopy() {
        let n = 1_200_usize;
        let sr = 48_000.0_f64;
        let tau = core::f64::consts::TAU;
        let centers = canonical_ltas_33_centers_hz();
        let synth = |phase: f64| -> Vec<f64> {
            (0..n)
                .map(|i| {
                    let t = (i as f64) / sr;
                    let mut s = 0.02 * (tau * 22_200.0 * t + phase).sin();
                    for (b, &fc) in centers.iter().enumerate() {
                        s += 0.07 * (tau * fc * t + phase + 0.37 * (b as f64)).sin();
                    }
                    s
                })
                .collect()
        };
        let tgt_l = synth(0.0);
        let tgt_r = synth(0.7);
        let pred_l: Vec<f64> = tgt_l
            .iter()
            .enumerate()
            .map(|(i, &v)| 0.88 * v + 0.20 * (tau * 22_200.0 * ((i as f64) / sr)).sin())
            .collect();
        let pred_r: Vec<f64> = tgt_r
            .iter()
            .enumerate()
            .map(|(i, &v)| 0.90 * v - 0.18 * (tau * 22_200.0 * ((i as f64) / sr)).cos())
            .collect();

        let eval =
            CompositeLossEvaluator::new(&tgt_l, &tgt_r, CompositeLossConfig::default()).unwrap();
        let (mut gl, mut gr) = (vec![0.0_f64; n], vec![0.0_f64; n]);
        let bd = eval
            .eval_and_adjoint(&pred_l, &pred_r, Some(&mut gl), Some(&mut gr))
            .unwrap();
        assert!(
            bd.total.is_finite()
                && bd.besr > 0.0
                && bd.mr_iir > 0.0
                && bd.spec_ot > 0.0
                && bd.ltas > 0.0
                && bd.nyquist > 0.0
        );

        let eps = 1.0e-6_f64;
        for idx in [150, 500, 900] {
            let (mut ppl, mut pml) = (pred_l.clone(), pred_l.clone());
            ppl[idx] += eps;
            pml[idx] -= eps;
            let fd_l = (eval
                .eval_and_adjoint(&ppl, &pred_r, None, None)
                .unwrap()
                .total
                - eval
                    .eval_and_adjoint(&pml, &pred_r, None, None)
                    .unwrap()
                    .total)
                / (2.0 * eps);
            assert!(
                (gl[idx] - fd_l).abs() <= 1.0e-5 * gl[idx].abs().max(1.0e-3),
                "Composite L idx={idx} ana={} fd={fd_l}",
                gl[idx]
            );
        }

        // Verify normalized time-domain MSE (`w_mse = 1.0`, others `0.0`) warmup zeroing and FD.
        let mse_eval = CompositeLossEvaluator::new(
            &tgt_l,
            &tgt_r,
            CompositeLossConfig {
                sample_rate_hz: sr,
                warmup_frames: 64,
                w_besr: 0.0,
                w_mr_iir: 0.0,
                w_spec_ot: 0.0,
                w_gabor: 0.0,
                w_if_gd: 0.0,
                w_ltas: 0.0,
                w_seg_esr: 0.0,
                w_nyquist: 0.0,
                w_mse: 1.0,
                ..CompositeLossConfig::default()
            },
        )
        .unwrap();
        let (mut mgl, mut mgr) = (vec![0.0_f64; n], vec![0.0_f64; n]);
        let mbd = mse_eval
            .eval_and_adjoint(&pred_l, &pred_r, Some(&mut mgl), Some(&mut mgr))
            .unwrap();
        assert!(mbd.mse > 0.0 && (mbd.total - mbd.mse).abs() < 1.0e-12);
        assert!(mgl[..64].iter().chain(&mgr[..64]).all(|&v| v == 0.0));
    }
}
