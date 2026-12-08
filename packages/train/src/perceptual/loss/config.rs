//! Configuration, homotopy weights, breakdowns, and thread-safe shared wrapper for
//! [`super::UattLossEvaluator`] (`ref[qual.uatt.eight-domains]`,
//! `ref[train.pipeline.offline-attention]`).

use core::f64::consts::PI;

use crate::error::TrainError;
use crate::perceptual::env_ot::TfSinkhornConfig;
use crate::perceptual::rba::{RBA_CELLS, RbaConfig};
use crate::perceptual::uatt::repeatability::RepeatabilityBaseline;
use crate::solver::model::StereoTrainingPairs;

use super::UattLossEvaluator;
use super::dual_weights::N_DUAL_DOMAINS;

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
    /// When `true`, `DryGuide` uses `in_l` only; when `false`, uses `0.5 * (in_l + in_r)`.
    pub single_input: bool,
    /// Default objective weights.
    pub weights: UattLossWeights,
    /// `#1 2D-RBA` temperature & `-30 dB` global floor configuration.
    pub rba: RbaConfig,
    /// `#3 64 x 32` `TF-Sinkhorn` schedule configuration.
    pub tf_sinkhorn: TfSinkhornConfig,
    /// Optional high-pass modulation frequency cutoff (`Hz`, `Some(24.0)` on fast windows)
    /// masking `mod_am` bins with `k * df < f_cut`, bispectrum, and `2D` spin loss/VJP.
    pub mask_slow_modulation_below_hz: Option<f64>,
}

impl Default for UattLossConfig {
    fn default() -> Self {
        Self {
            sample_rate_hz: 48_000.0,
            warmup: 0,
            external_noise_sq: 0.0,
            is_stereo: true,
            single_input: false,
            weights: UattLossWeights::default(),
            rba: RbaConfig::default(),
            tf_sinkhorn: TfSinkhornConfig::fast_single_stage(),
            mask_slow_modulation_below_hz: None,
        }
    }
}

/// Exact unweighted differentiable scalar residuals across all `14` [`UattLossEvaluator`] terms,
/// invariant to [`UattLossWeights`] scaling (`ADR-0029` §2.2).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct UattDomainRawLoss {
    /// Unweighted Domain 7 `PhaseLock` residual (`0.0` when incoherent).
    pub phase_lock: f64,
    /// Unweighted Domain 1 `36 x 4` ERB × Zone `LTAS` residual.
    pub ltas_erb: f64,
    /// Unweighted Domain 2a `~12 Hz` harmonic fine-structure residual.
    pub harm_fine: f64,
    /// Unweighted Domain 2b `5-View` asymmetry skewness residual.
    pub skew_5view: f64,
    /// Unweighted Domain 3 dynamics envelope + Zone-3 crest residual.
    pub dyn_env: f64,
    /// Unweighted Domain 4a/b `0.75..150 Hz` modulation spectrum residual (`dB^2`).
    pub mod_am: f64,
    /// Unweighted Domain 4c diagonal bispectrum residual.
    pub bispectrum: f64,
    /// Unweighted Domain 5 IF + `Spin ±` lag-flux residual.
    pub fm_spin: f64,
    /// Unweighted Domain 6 stereo cross-coherence + `ILD` residual.
    pub stereo: f64,
    /// Unweighted `#3 EnvOT` + 1D ERB `SpecOT` residual.
    pub env_ot: f64,
    /// Unweighted Domain 8 `< 20 Hz` / `> 20 kHz` OOB excess residual.
    pub oob: f64,
    /// Unweighted `#1 2D-RBA` sparse attention residual.
    pub rba: f64,
    /// Unweighted `#3 64 x 32` `TF-Sinkhorn` residual.
    pub tf_sinkhorn: f64,
    /// Unweighted normalized waveform MSE residual.
    pub mse: f64,
}

impl UattDomainRawLoss {
    /// Returns the `12` dual-simplex domain residuals in canonical [`super::dual_weights::UattDualDomain`] order.
    #[must_use]
    pub const fn as_dual_array(&self) -> [f64; N_DUAL_DOMAINS] {
        [
            self.phase_lock,
            self.ltas_erb,
            self.harm_fine,
            self.skew_5view,
            self.dyn_env,
            self.mod_am,
            self.bispectrum,
            self.fm_spin,
            self.stereo,
            self.env_ot,
            self.oob,
            self.rba,
        ]
    }

    /// Constructs a [`UattDomainRawLoss`] from `12` dual-simplex domain residuals (setting
    /// `tf_sinkhorn` and `mse` to `0.0`).
    #[must_use]
    pub const fn from_dual_array(vals: &[f64; N_DUAL_DOMAINS]) -> Self {
        Self {
            phase_lock: vals[0],
            ltas_erb: vals[1],
            harm_fine: vals[2],
            skew_5view: vals[3],
            dyn_env: vals[4],
            mod_am: vals[5],
            bispectrum: vals[6],
            fm_spin: vals[7],
            stereo: vals[8],
            env_ot: vals[9],
            oob: vals[10],
            rba: vals[11],
            tf_sinkhorn: 0.0,
            mse: 0.0,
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
    /// Exact unweighted domain residuals invariant to [`UattLossWeights`].
    pub raw: UattDomainRawLoss,
    /// Frozen `144`-cell `2D-RBA` weights evaluated during this pass (`sum == 1` when `w_rba > 0`).
    pub rba_weights: [f64; RBA_CELLS],
}

impl UattLossBreakdown {
    /// Returns the true unweighted `PhaseLock_dB` (`-120.0` when inactive or zero residual),
    /// eliminating `10 log10(w_phase_lock)` weighting bias (`ADR-0029` §2.2).
    #[inline]
    #[must_use]
    pub fn phase_lock_db(&self) -> f64 {
        if !self.raw.phase_lock.is_finite() {
            f64::NAN
        } else if self.raw.phase_lock <= 0.0 {
            -120.0
        } else {
            10.0 * self.raw.phase_lock.max(1.0e-12).log10()
        }
    }
}

/// Constructs the canonical dry-input envelope guide signal used identically across Pass 2,
/// `#7` Contrastive FiLM, Stage C, and Pass 5 (`0.5 * (in_l + in_r)` for dual-input stereo
/// captures, `in_l` when `single_input == true`).
#[must_use]
pub fn build_dry_guide_signal(in_l: &[f64], in_r: &[f64], single_input: bool) -> Vec<f64> {
    if single_input {
        return in_l.to_vec();
    }
    let n = in_l.len().min(in_r.len());
    (0..n).map(|i| 0.5 * (in_l[i] + in_r[i])).collect()
}

/// Thread-safe shared-reference wrapper around [`UattLossEvaluator`] for immutable `&self`
/// contexts (`StageTargetEvalContext`, `HybridCtx`, `VarProSyncCtx`, `MatryoshkaEvalCtx`).
#[derive(Debug)]
pub struct SharedUattLossEvaluator {
    pool: std::sync::Mutex<Vec<UattLossEvaluator>>,
    template: UattLossEvaluator,
    total_len: usize,
    active_mask: [bool; N_DUAL_DOMAINS],
}

impl SharedUattLossEvaluator {
    /// Constructs a shared [`SharedUattLossEvaluator`] from `(dry_guide, target_l, target_r)`.
    pub fn new(
        dry_guide: &[f64],
        target_l: &[f64],
        target_r: &[f64],
        cfg: UattLossConfig,
    ) -> Result<Self, TrainError> {
        Self::new_with_repeatability(dry_guide, target_l, target_r, None, cfg)
    }

    /// Constructs a shared [`SharedUattLossEvaluator`] with explicit `dry_guide` and optional
    /// empirical `R = 3` [`RepeatabilityBaseline`].
    pub fn new_with_repeatability(
        dry_guide: &[f64],
        target_l: &[f64],
        target_r: &[f64],
        repeatability: Option<&RepeatabilityBaseline>,
        cfg: UattLossConfig,
    ) -> Result<Self, TrainError> {
        let eval = UattLossEvaluator::new_with_repeatability(
            dry_guide,
            target_l,
            target_r,
            repeatability,
            cfg,
        )?;
        let total_len = eval.total_len();
        let active_mask = eval.active_domain_mask();
        let template = eval.clone();
        Ok(Self {
            pool: std::sync::Mutex::new(vec![eval]),
            template,
            total_len,
            active_mask,
        })
    }

    /// Canonical constructor building `DryGuide` strictly from the dry stimulus `(pairs.in_l, pairs.in_r)`
    /// via [`build_dry_guide_signal`], propagating optional noise floor and `RepeatabilityBaseline`.
    pub fn from_stereo_pairs_and_repeatability(
        pairs: StereoTrainingPairs<'_>,
        noise_pair: Option<(&[f64], &[f64])>,
        repeatability: Option<&RepeatabilityBaseline>,
        mut cfg: UattLossConfig,
    ) -> Result<Self, TrainError> {
        let len = pairs.target_l.len();
        if len == 0
            || pairs.target_r.len() != len
            || pairs.in_l.len() != len
            || (!cfg.single_input && pairs.in_r.len() != len)
        {
            return Err(TrainError::InvalidDimensions {
                context: "SharedUattLossEvaluator::from_stereo_pairs_and_repeatability",
                expected: len.max(1),
                actual: pairs
                    .in_l
                    .len()
                    .min(pairs.in_r.len())
                    .min(pairs.target_r.len()),
            });
        }
        let dry_guide = build_dry_guide_signal(pairs.in_l, pairs.in_r, cfg.single_input);
        if let Some((nl, nr)) = noise_pair {
            if nl.len() < len
                || nr.len() < len
                || !nl[..len].iter().chain(&nr[..len]).all(|v| v.is_finite())
            {
                return Err(TrainError::InvalidDimensions {
                    context: "SharedUattLossEvaluator::from_stereo_pairs_and_repeatability(noise)",
                    expected: len,
                    actual: nl.len().min(nr.len()),
                });
            }
            let w = cfg.warmup.min(len);
            let cnt = len.saturating_sub(w).max(1) as f64;
            let sq_l = nl[w..len].iter().map(|&v| v * v).sum::<f64>() / cnt;
            let sq_r = nr[w..len].iter().map(|&v| v * v).sum::<f64>() / cnt;
            cfg.external_noise_sq = cfg.external_noise_sq.max(0.5 * (sq_l + sq_r));
        }
        Self::new_with_repeatability(
            &dry_guide,
            pairs.target_l,
            pairs.target_r,
            repeatability,
            cfg,
        )
    }

    /// Returns the total signal length expected by `eval_and_adjoint`.
    #[inline]
    #[must_use]
    pub const fn total_len(&self) -> usize {
        self.total_len
    }

    /// Returns the active dual-domain mask `[bool; N_DUAL_DOMAINS]` for this target cache.
    #[inline]
    #[must_use]
    pub const fn active_domain_mask(&self) -> [bool; N_DUAL_DOMAINS] {
        self.active_mask
    }

    fn checkout(&self) -> Result<SharedEvaluatorLease<'_>, TrainError> {
        let mut pool = self.pool.lock().map_err(|_| TrainError::NonFiniteInput {
            context: "SharedUattLossEvaluator::checkout(mutex poisoned)",
        })?;
        let eval = pool.pop();
        drop(pool);
        Ok(SharedEvaluatorLease {
            pool: &self.pool,
            eval: Some(eval.unwrap_or_else(|| self.template.clone())),
        })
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
        let mut lease = self.checkout()?;
        lease
            .get_mut()
            .eval_and_adjoint(model_l, model_r, weights, grad_l_out, grad_r_out)
    }

    /// Evaluates the shared forward ERBlet snapshot and `raw` domain losses through `&self`.
    pub fn eval_forward_snapshot(
        &self,
        model_l: &[f64],
        model_r: &[f64],
        need_bands: bool,
    ) -> Result<super::evaluator::UattForwardSnapshot, TrainError> {
        let mut lease = self.checkout()?;
        lease
            .get_mut()
            .eval_forward_snapshot(model_l, model_r, need_bands)
    }

    /// Evaluates weighted breakdown and optional time-domain gradients from a [`super::evaluator::UattForwardSnapshot`].
    pub fn eval_adjoint_from_snapshot(
        &self,
        snapshot: &super::evaluator::UattForwardSnapshot,
        weights: &UattLossWeights,
        grad_l_out: Option<&mut [f64]>,
        grad_r_out: Option<&mut [f64]>,
    ) -> Result<UattLossBreakdown, TrainError> {
        let mut lease = self.checkout()?;
        lease
            .get_mut()
            .eval_adjoint_from_snapshot(snapshot, weights, grad_l_out, grad_r_out)
    }
}

struct SharedEvaluatorLease<'a> {
    pool: &'a std::sync::Mutex<Vec<UattLossEvaluator>>,
    eval: Option<UattLossEvaluator>,
}

impl SharedEvaluatorLease<'_> {
    fn get_mut(&mut self) -> &mut UattLossEvaluator {
        self.eval.as_mut().expect("leased evaluator")
    }
}

impl Drop for SharedEvaluatorLease<'_> {
    fn drop(&mut self) {
        if let Some(eval) = self.eval.take()
            && let Ok(mut pool) = self.pool.lock()
        {
            pool.push(eval);
        }
    }
}

#[cfg(test)]
mod tests {
    use core::f64::consts::TAU;

    use super::*;
    use crate::perceptual::uatt::repeatability::DryGuide;

    #[test]
    fn test_shared_uatt_evaluator_stereo_pairs_noise_and_mse_only_paths() {
        let n = 256_usize;
        let in_l: Vec<f64> = (0..n).map(|i| 0.45 * ((i as f64) * 0.05).sin()).collect();
        let in_r: Vec<f64> = (0..n).map(|i| 0.40 * ((i as f64) * 0.06).cos()).collect();
        let tl: Vec<f64> = in_l.iter().map(|&v| 0.85 * v).collect();
        let tr: Vec<f64> = in_r.iter().map(|&v| 0.80 * v).collect();
        let ml: Vec<f64> = tl.iter().map(|&v| 0.9 * v + 0.02).collect();
        let mr: Vec<f64> = tr.iter().map(|&v| 1.05 * v - 0.01).collect();

        assert!(matches!(
            SharedUattLossEvaluator::from_stereo_pairs_and_repeatability(
                StereoTrainingPairs {
                    in_l: &in_l,
                    in_r: &in_r,
                    target_l: &tl,
                    target_r: &tr[..n - 1],
                },
                None,
                None,
                UattLossConfig::default()
            ),
            Err(TrainError::InvalidDimensions { .. })
        ));
        let bad_noise = vec![f64::NAN; n];
        assert!(matches!(
            SharedUattLossEvaluator::from_stereo_pairs_and_repeatability(
                StereoTrainingPairs {
                    in_l: &in_l,
                    in_r: &in_r,
                    target_l: &tl,
                    target_r: &tr,
                },
                Some((&bad_noise, &tl)),
                None,
                UattLossConfig::default(),
            ),
            Err(TrainError::InvalidDimensions { .. })
        ));
        let noise_l = vec![1.0e-3_f64; n];
        let noise_r = vec![1.0e-3_f64; n];
        let shared = SharedUattLossEvaluator::from_stereo_pairs_and_repeatability(
            StereoTrainingPairs {
                in_l: &in_l,
                in_r: &in_r,
                target_l: &tl,
                target_r: &tr,
            },
            Some((&noise_l, &noise_r)),
            None,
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
        assert!(bd_mse.raw.mse > 0.0);
        assert!(gl[16..].iter().any(|&v| v != 0.0));

        let shared_ref = &shared;
        let w_full = UattLossWeights::homotopy_at(1.0);
        let mut ref_gl = vec![0.0_f64; n];
        let mut ref_gr = vec![0.0_f64; n];
        let ref_bd = shared_ref
            .eval_and_adjoint(&ml, &mr, &w_full, Some(&mut ref_gl), Some(&mut ref_gr))
            .expect("ref full eval");
        let ml_s = &ml;
        let mr_s = &mr;
        let w_ref = &w_full;
        #[cfg(not(target_arch = "wasm32"))]
        std::thread::scope(|s| {
            let handles: Vec<_> = (0..4)
                .map(|_| {
                    s.spawn(move || {
                        let mut tl_g = vec![0.0_f64; n];
                        let mut tr_g = vec![0.0_f64; n];
                        let bd = shared_ref
                            .eval_and_adjoint(ml_s, mr_s, w_ref, Some(&mut tl_g), Some(&mut tr_g))
                            .expect("concurrent eval");
                        (bd, tl_g, tr_g)
                    })
                })
                .collect();
            for h in handles {
                let (bd, tl_g, tr_g) = h.join().expect("join");
                assert_eq!(bd.total.to_bits(), ref_bd.total.to_bits());
                assert!(
                    tl_g.iter()
                        .zip(&ref_gl)
                        .all(|(a, b)| a.to_bits() == b.to_bits())
                );
                assert!(
                    tr_g.iter()
                        .zip(&ref_gr)
                        .all(|(a, b)| a.to_bits() == b.to_bits())
                );
            }
        });
        #[cfg(target_arch = "wasm32")]
        for _ in 0..4 {
            let mut tl_g = vec![0.0_f64; n];
            let mut tr_g = vec![0.0_f64; n];
            let bd = shared_ref
                .eval_and_adjoint(ml_s, mr_s, w_ref, Some(&mut tl_g), Some(&mut tr_g))
                .expect("sequential eval");
            assert_eq!(bd.total.to_bits(), ref_bd.total.to_bits());
            assert!(
                tl_g.iter()
                    .zip(&ref_gl)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
            assert!(
                tr_g.iter()
                    .zip(&ref_gr)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
        }
    }

    #[test]
    fn test_dry_guide_signal_immune_to_wet_reverb_tail_and_respects_single_input() {
        // Dry transient burst in first 25%, silent tail thereafter; wet target carries a loud
        // -12 dB reverb tail so wet-based Zone classification would falsely mark tail as Zone 2.
        let sr = 48_000.0_f64;
        let n = 4_096_usize;
        let mut in_l = vec![0.0_f64; n];
        let mut in_r = vec![0.0_f64; n];
        let mut wet_l = vec![0.0_f64; n];
        for i in 0..n {
            let t = (i as f64) / sr;
            if i < n / 4 {
                in_l[i] = 0.8 * (TAU * 440.0 * t).sin();
                in_r[i] = 0.6 * (TAU * 440.0 * t + 0.3).sin();
                wet_l[i] = 0.5 * in_l[i];
            } else {
                wet_l[i] = 0.22 * (TAU * 440.0 * t).sin();
            }
        }
        let g_stereo = build_dry_guide_signal(&in_l, &in_r, false);
        let g_single = build_dry_guide_signal(&in_l, &in_r, true);
        assert_eq!(g_single, in_l);
        assert!((g_stereo[10] - 0.5 * (in_l[10] + in_r[10])).abs() < 1.0e-15);

        let guide_dry = DryGuide::new(&g_stereo, sr);
        let guide_wet = DryGuide::new(&wet_l, sr);
        assert_eq!(
            guide_dry.at_sample(n - 64).1,
            0,
            "dry tail must stay Zone 0"
        );
        assert!(
            guide_wet.at_sample(n - 64).1 >= 2,
            "wet tail falsely classifies into Zone >= 2"
        );
    }
}
