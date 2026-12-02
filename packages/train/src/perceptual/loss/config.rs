//! Configuration, homotopy weights, breakdowns, and thread-safe shared wrapper for
//! [`super::UattLossEvaluator`] (`ref[qual.uatt.eight-domains]`,
//! `ref[train.pipeline.offline-attention]`).

use core::f64::consts::PI;

use crate::error::TrainError;
use crate::perceptual::env_ot::TfSinkhornConfig;
use crate::perceptual::rba::{RBA_CELLS, RbaConfig};

use super::UattLossEvaluator;

/// Dynamic weights for the orthogonal `8-Domain UATT` + `#1 2D-RBA` + `#3 EnvOT` loss evaluator.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UattLossWeights {
    /// Domain 7 coherence-gated waveform `PhaseLock` weight.
    pub w_phase_lock: f64,
    /// Domain 1 `36 x 4` ERB × Zone `LTAS` weight.
    pub w_ltas_erb: f64,
    /// Domain 2a ~12 Hz narrowband harmonic fine-structure weight.
    pub w_harm_fine: f64,
    /// Domain 2b `(1 - gamma^2)`-gated `5-View` asymmetry skewness weight.
    pub w_skew_5view: f64,
    /// Domain 3 ERBlet envelope + Zone-3 `logsumexp` soft-crest dynamics weight.
    pub w_dyn_env: f64,
    /// Domain 4a/b `0.75..150 Hz` modulation spectrum weight.
    pub w_mod_am: f64,
    /// Domain 4c Phase-Invariant Diagonal Bispectrum weight.
    pub w_bispectrum: f64,
    /// Domain 5 ERBlet IF phasor + `Spin ±` antisymmetric lag-flux weight.
    pub w_fm_spin: f64,
    /// Domain 6 complex stereo cross-coherence + `ILD` weight.
    pub w_stereo: f64,
    /// `#3 EnvOT` 36-band temporal W1 + ERB 1D `SpecOT` weight.
    pub w_env_ot: f64,
    /// Domain 8 `< 20 Hz` / `> 20 kHz` out-of-band excess hinge weight.
    pub w_oob: f64,
    /// `#1 2D-RBA` noise-floored `1.5-Entmax` residual-band attention weight.
    pub w_rba: f64,
    /// `#3 TF-Sinkhorn` debiased `64 x 32` log-domain OT weight (`0.0` unless explicitly enabled).
    pub w_tf_sinkhorn: f64,
    /// Energy-normalized time-domain waveform MSE weight.
    pub w_mse: f64,
}

impl UattLossWeights {
    /// Returns an all-zero weight vector.
    #[must_use]
    pub const fn zero() -> Self {
        Self {
            w_phase_lock: 0.0,
            w_ltas_erb: 0.0,
            w_harm_fine: 0.0,
            w_skew_5view: 0.0,
            w_dyn_env: 0.0,
            w_mod_am: 0.0,
            w_bispectrum: 0.0,
            w_fm_spin: 0.0,
            w_stereo: 0.0,
            w_env_ot: 0.0,
            w_oob: 0.0,
            w_rba: 0.0,
            w_tf_sinkhorn: 0.0,
            w_mse: 0.0,
        }
    }

    /// Returns `true` when every perceptual/spectral/OT term weight is `0.0` (only `w_mse` may be non-zero).
    #[inline]
    #[must_use]
    pub fn is_mse_only(&self) -> bool {
        self.w_phase_lock == 0.0
            && self.w_ltas_erb == 0.0
            && self.w_harm_fine == 0.0
            && self.w_skew_5view == 0.0
            && self.w_dyn_env == 0.0
            && self.w_mod_am == 0.0
            && self.w_bispectrum == 0.0
            && self.w_fm_spin == 0.0
            && self.w_stereo == 0.0
            && self.w_env_ot == 0.0
            && self.w_oob == 0.0
            && self.w_rba == 0.0
            && self.w_tf_sinkhorn == 0.0
    }

    /// Returns `true` when any weight requires the 36-band ERBlet subband forward/backward FFTs
    /// (`false` when only `w_phase_lock`, `w_oob`, `w_harm_fine`, `w_skew_5view`, and/or `w_mse`
    /// are non-zero).
    #[inline]
    #[must_use]
    pub fn needs_bands(&self) -> bool {
        self.w_ltas_erb != 0.0
            || self.w_dyn_env != 0.0
            || self.w_mod_am != 0.0
            || self.w_bispectrum != 0.0
            || self.w_fm_spin != 0.0
            || self.w_stereo != 0.0
            || self.w_env_ot != 0.0
            || self.w_rba != 0.0
            || self.w_tf_sinkhorn != 0.0
    }

    /// Evaluates a smooth cosine homotopy schedule across UATT domains at `progress in [0, 1]`.
    #[must_use]
    pub fn homotopy_at(progress: f64) -> Self {
        let p = if progress.is_finite() {
            progress.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let h = 0.5 * (1.0 - (PI * p).cos());
        let p_late = (2.0 * p - 1.0).clamp(0.0, 1.0);
        let h_late = 0.5 * (1.0 - (PI * p_late).cos());
        Self {
            w_phase_lock: 0.20 + 0.80 * h,
            w_ltas_erb: 0.15 - 0.05 * h,
            w_harm_fine: 0.15 - 0.05 * h,
            w_skew_5view: 0.05 * h,
            w_dyn_env: 0.15 - 0.05 * h,
            w_mod_am: 0.05 * h_late,
            w_bispectrum: 0.03 * h_late,
            w_fm_spin: 0.05 * h_late,
            w_stereo: 0.08,
            w_env_ot: 0.25 - 0.15 * h,
            w_oob: 0.25,
            w_rba: 0.15 - 0.05 * h,
            w_tf_sinkhorn: 0.0,
            w_mse: 0.0,
        }
    }
}

impl Default for UattLossWeights {
    fn default() -> Self {
        Self::homotopy_at(1.0)
    }
}

/// Configuration for [`UattLossEvaluator`].
#[derive(Clone, Debug, PartialEq)]
pub struct UattLossConfig {
    /// Sample rate in Hz (`44.1 / 48 / 88.2 / 96 / 176.4 / 192 kHz`).
    pub sample_rate_hz: f64,
    /// Leading warmup samples zero-weighted in both value and gradient.
    pub warmup: usize,
    /// External measured RMS-squared noise floor (`0.0` if clean synthetic target).
    pub external_noise_sq: f64,
    /// Enable Domain 6 stereo coherence + ILD losses (`true` for stereo, `false` for mono).
    pub is_stereo: bool,
    /// Default objective weights.
    pub weights: UattLossWeights,
    /// `#1 2D-RBA` temperature & `-30 dB` global floor configuration.
    pub rba: RbaConfig,
    /// `#3 64 x 32` `TF-Sinkhorn` schedule configuration.
    pub tf_sinkhorn: TfSinkhornConfig,
}

impl Default for UattLossConfig {
    fn default() -> Self {
        Self {
            sample_rate_hz: 48_000.0,
            warmup: 0,
            external_noise_sq: 0.0,
            is_stereo: true,
            weights: UattLossWeights::default(),
            rba: RbaConfig::default(),
            tf_sinkhorn: TfSinkhornConfig::fast_single_stage(),
        }
    }
}

/// Per-component breakdown returned by [`UattLossEvaluator`].
#[derive(Clone, Debug, PartialEq)]
pub struct UattLossBreakdown {
    /// Weighted Domain 7 `PhaseLock` term.
    pub phase_lock: f64,
    /// Weighted Domain 1 `36 x 4` ERB × Zone `LTAS` term.
    pub ltas_erb: f64,
    /// Weighted Domain 2a ~12 Hz harmonic fine-structure term.
    pub harm_fine: f64,
    /// Weighted Domain 2b `5-View` asymmetry skewness term.
    pub skew_5view: f64,
    /// Weighted Domain 3 dynamics envelope + Zone-3 crest term.
    pub dyn_env: f64,
    /// Weighted Domain 4a/b modulation spectrum term.
    pub mod_am: f64,
    /// Weighted Domain 4c diagonal bispectrum term.
    pub bispectrum: f64,
    /// Weighted Domain 5 IF + `Spin ±` lag-flux term.
    pub fm_spin: f64,
    /// Weighted Domain 6 stereo cross-coherence + `ILD` term.
    pub stereo: f64,
    /// Weighted `#3 EnvOT` + 1D ERB `SpecOT` term.
    pub env_ot: f64,
    /// Weighted Domain 8 `< 20 Hz` / `> 20 kHz` OOB excess term.
    pub oob: f64,
    /// Weighted `#1 2D-RBA` sparse attention term.
    pub rba: f64,
    /// Weighted `#3 64 x 32` `TF-Sinkhorn` term.
    pub tf_sinkhorn: f64,
    /// Weighted normalized waveform MSE term.
    pub mse: f64,
    /// Sum of all weighted terms.
    pub total: f64,
    /// Frozen `144`-cell `2D-RBA` weights evaluated during this pass (`sum == 1` when `w_rba > 0`).
    pub rba_weights: [f64; RBA_CELLS],
}

/// Thread-safe shared-reference wrapper around [`UattLossEvaluator`] for immutable `&self`
/// contexts (`StageTargetEvalContext`, `HybridCtx`, `VarProSyncCtx`, `MatryoshkaEvalCtx`).
#[derive(Debug)]
pub struct SharedUattLossEvaluator {
    inner: std::sync::Mutex<UattLossEvaluator>,
    total_len: usize,
}

impl SharedUattLossEvaluator {
    /// Constructs a shared [`SharedUattLossEvaluator`] from `(dry_guide, target_l, target_r)`.
    pub fn new(
        dry_guide: &[f64],
        target_l: &[f64],
        target_r: &[f64],
        cfg: UattLossConfig,
    ) -> Result<Self, TrainError> {
        let eval = UattLossEvaluator::new(dry_guide, target_l, target_r, cfg)?;
        let total_len = eval.total_len();
        Ok(Self {
            inner: std::sync::Mutex::new(eval),
            total_len,
        })
    }

    /// Constructs a shared [`SharedUattLossEvaluator`] computing `external_noise_sq` from an
    /// optional `(noise_l, noise_r)` trace pair.
    pub fn new_with_noise_pair(
        target_l: &[f64],
        target_r: &[f64],
        noise_pair: Option<(&[f64], &[f64])>,
        mut cfg: UattLossConfig,
    ) -> Result<Self, TrainError> {
        let len = target_l.len();
        if len == 0 || target_r.len() != len {
            return Err(TrainError::InvalidDimensions {
                context: "SharedUattLossEvaluator::new_with_noise_pair",
                expected: len.max(1),
                actual: target_r.len(),
            });
        }
        let mut dry_guide = vec![0.0_f64; len];
        for i in 0..len {
            dry_guide[i] = 0.5 * (target_l[i] + target_r[i]);
        }
        if let Some((nl, nr)) = noise_pair {
            if nl.len() < len
                || nr.len() < len
                || !nl[..len].iter().chain(&nr[..len]).all(|v| v.is_finite())
            {
                return Err(TrainError::InvalidDimensions {
                    context: "SharedUattLossEvaluator::new_with_noise_pair(noise)",
                    expected: len,
                    actual: nl.len().min(nr.len()),
                });
            }
            let w = cfg.warmup.min(len);
            let cnt = len.saturating_sub(w).max(1) as f64;
            let sq_l = nl[w..len].iter().map(|&v| v * v).sum::<f64>() / cnt;
            let sq_r = nr[w..len].iter().map(|&v| v * v).sum::<f64>() / cnt;
            cfg.external_noise_sq = 0.5 * (sq_l + sq_r);
        }
        Self::new(&dry_guide, target_l, target_r, cfg)
    }

    /// Returns the total signal length expected by `eval_and_adjoint`.
    #[inline]
    #[must_use]
    pub const fn total_len(&self) -> usize {
        self.total_len
    }

    /// Evaluates active UATT losses and reverse-mode time gradients through `&self`.
    pub fn eval_and_adjoint(
        &self,
        model_l: &[f64],
        model_r: &[f64],
        weights: &UattLossWeights,
        grad_l_out: Option<&mut [f64]>,
        grad_r_out: Option<&mut [f64]>,
    ) -> Result<UattLossBreakdown, TrainError> {
        let mut guard = self.inner.lock().map_err(|_| TrainError::NonFiniteInput {
            context: "SharedUattLossEvaluator::eval_and_adjoint(mutex poisoned)",
        })?;
        guard.eval_and_adjoint(model_l, model_r, weights, grad_l_out, grad_r_out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_shared_uatt_evaluator_noise_pair_and_mse_only_paths() {
        let n = 256_usize;
        let tl: Vec<f64> = (0..n).map(|i| 0.4 * ((i as f64) * 0.05).sin()).collect();
        let tr: Vec<f64> = (0..n).map(|i| 0.35 * ((i as f64) * 0.06).cos()).collect();
        let ml: Vec<f64> = tl.iter().map(|&v| 0.9 * v + 0.02).collect();
        let mr: Vec<f64> = tr.iter().map(|&v| 1.05 * v - 0.01).collect();

        assert!(matches!(
            SharedUattLossEvaluator::new_with_noise_pair(
                &tl,
                &tr[..n - 1],
                None,
                UattLossConfig::default()
            ),
            Err(TrainError::InvalidDimensions { .. })
        ));
        let bad_noise = vec![f64::NAN; n];
        assert!(matches!(
            SharedUattLossEvaluator::new_with_noise_pair(
                &tl,
                &tr,
                Some((&bad_noise, &tl)),
                UattLossConfig::default(),
            ),
            Err(TrainError::InvalidDimensions { .. })
        ));
        let noise_l = vec![1.0e-3_f64; n];
        let noise_r = vec![1.0e-3_f64; n];
        let shared = SharedUattLossEvaluator::new_with_noise_pair(
            &tl,
            &tr,
            Some((&noise_l, &noise_r)),
            UattLossConfig {
                warmup: 16,
                ..UattLossConfig::default()
            },
        )
        .expect("shared with noise pair");
        assert_eq!(shared.total_len(), n);

        let mut gl = vec![0.0_f64; n];
        let mut gr = vec![0.0_f64; n];
        let bd_zero = shared
            .eval_and_adjoint(
                &ml,
                &mr,
                &UattLossWeights::zero(),
                Some(&mut gl),
                Some(&mut gr),
            )
            .expect("zero weights");
        assert_eq!(bd_zero.total, 0.0);
        assert!(gl.iter().all(|&v| v == 0.0));

        let w_mse = UattLossWeights {
            w_mse: 1.0,
            ..UattLossWeights::zero()
        };
        assert!(w_mse.is_mse_only() && !w_mse.needs_bands());
        let bd_mse = shared
            .eval_and_adjoint(&ml, &mr, &w_mse, Some(&mut gl), Some(&mut gr))
            .expect("mse only");
        assert!(bd_mse.mse > 0.0 && (bd_mse.total - bd_mse.mse).abs() < 1e-12);
        assert!(gl[16..].iter().any(|&v| v != 0.0));
    }
}
