//! Core [`UattLossEvaluator`] implementation and exact reverse-mode VJP across all `14` UATT
//! and auxiliary terms (`ADR-0029`, `ref[qual.uatt.eight-domains]`).

pub mod two_step;

pub use two_step::UattForwardSnapshot;

use crate::error::TrainError;
use crate::losses::noise_floor::smooth_excess_sq;
use crate::perceptual::env_ot::TfSinkhornPlan;
use crate::perceptual::erblet::{
    ErbletStereoGrads, ErbletStereoOutputs, ErbletWorkspace, MinPhaseErbletBank,
};
use crate::perceptual::rba::RbaWorkspace;
use crate::perceptual::registers::{RegisterBank, RegisterWorkspace};
use crate::perceptual::uatt::repeatability::{DryGuide, RepeatabilityBaseline};

use super::cache::UattLossCache;
use super::config::{UattLossBreakdown, UattLossConfig, UattLossWeights};
use super::dual_weights::N_DUAL_DOMAINS;

/// Differentiable `8-Domain UATT` perceptual evaluator bound to a target clip with exact reverse-mode
/// VJP back to time-domain `(model_l, model_r)`.
#[derive(Clone, Debug)]
pub struct UattLossEvaluator {
    total_len: usize,
    warmup: usize,
    sig_len: usize,
    cfg: UattLossConfig,
    bank: MinPhaseErbletBank,
    reg_bank: RegisterBank,
    cache: UattLossCache,
    erblet_ws: ErbletWorkspace,
    reg_ws: RegisterWorkspace,
    rba_ws: RbaWorkspace,
    out: ErbletStereoOutputs,
    grads: ErbletStereoGrads,
    tf_plan: TfSinkhornPlan,
    target_l: Vec<f64>,
    target_r: Vec<f64>,
    tmp_grad_l: Vec<f64>,
    tmp_grad_r: Vec<f64>,
}

impl UattLossEvaluator {
    /// Builds a [`UattLossEvaluator`] for stereo target `(target_l, target_r)` and `dry_guide`
    /// using a deterministic `R = 1` baseline.
    pub fn new(
        dry_guide: &[f64],
        target_l: &[f64],
        target_r: &[f64],
        cfg: UattLossConfig,
    ) -> Result<Self, TrainError> {
        Self::new_with_repeatability(dry_guide, target_l, target_r, None, cfg)
    }

    /// Builds a [`UattLossEvaluator`] with explicit `dry_guide` and optional empirical `R = 3`
    /// [`RepeatabilityBaseline`].
    pub fn new_with_repeatability(
        dry_guide: &[f64],
        target_l: &[f64],
        target_r: &[f64],
        repeatability: Option<&RepeatabilityBaseline>,
        cfg: UattLossConfig,
    ) -> Result<Self, TrainError> {
        let total_len = target_l.len();
        if total_len == 0 || target_r.len() != total_len || dry_guide.len() != total_len {
            return Err(TrainError::InvalidDimensions {
                context: "UattLossEvaluator::new_with_repeatability(len)",
                expected: total_len.max(1),
                actual: target_r.len().min(dry_guide.len()),
            });
        }
        if cfg.warmup >= total_len || total_len - cfg.warmup < 4 {
            return Err(TrainError::InvalidDimensions {
                context: "UattLossEvaluator::new_with_repeatability(warmup)",
                expected: 4,
                actual: total_len.saturating_sub(cfg.warmup),
            });
        }
        let dry = &dry_guide[cfg.warmup..total_len];
        let tl = &target_l[cfg.warmup..total_len];
        let tr = &target_r[cfg.warmup..total_len];
        let sig_len = tl.len();

        let bank = MinPhaseErbletBank::new(sig_len, cfg.sample_rate_hz)?;
        let reg_bank = RegisterBank::new(sig_len, bank.n_fft, cfg.sample_rate_hz)?;
        let guide = DryGuide::new(dry, cfg.sample_rate_hz);
        let cache = UattLossCache::build_with_slow_mod_cutoff(
            &bank,
            &reg_bank,
            &guide,
            (tl, tr),
            cfg.external_noise_sq,
            cfg.is_stereo,
            repeatability,
            cfg.mask_slow_modulation_below_hz,
        )?;
        let erblet_ws = ErbletWorkspace::new(&bank);
        let reg_ws = RegisterWorkspace::new(&reg_bank);
        let rba_ws = RbaWorkspace::new();
        let out = ErbletStereoOutputs::new(&bank);
        let grads = ErbletStereoGrads::new(&bank);
        let tf_plan = TfSinkhornPlan::new(&cfg.tf_sinkhorn)?;

        Ok(Self {
            total_len,
            warmup: cfg.warmup,
            sig_len,
            cfg,
            bank,
            reg_bank,
            cache,
            erblet_ws,
            reg_ws,
            rba_ws,
            out,
            grads,
            tf_plan,
            target_l: tl.to_vec(),
            target_r: tr.to_vec(),
            tmp_grad_l: vec![0.0_f64; sig_len],
            tmp_grad_r: vec![0.0_f64; sig_len],
        })
    }

    /// Convenience constructor for single-channel (`is_stereo = false`) target signals.
    pub fn new_mono(
        dry_guide: &[f64],
        target: &[f64],
        mut cfg: UattLossConfig,
    ) -> Result<Self, TrainError> {
        cfg.is_stereo = false;
        Self::new(dry_guide, target, target, cfg)
    }

    /// Returns the total signal length expected by `eval_and_adjoint`.
    #[inline]
    #[must_use]
    pub const fn total_len(&self) -> usize {
        self.total_len
    }

    /// Returns the active dual-domain mask `[bool; N_DUAL_DOMAINS]` derived from [`UattLossCache`].
    #[inline]
    #[must_use]
    pub fn active_domain_mask(&self) -> [bool; N_DUAL_DOMAINS] {
        self.cache.active_domain_mask()
    }

    /// Returns a read-only reference to the shared `36`-band minimum-phase ERBlet bank.
    #[inline]
    #[must_use]
    pub(crate) fn bank(&self) -> &MinPhaseErbletBank {
        &self.bank
    }

    /// Returns a read-only reference to the precomputed target perceptual cache.
    #[inline]
    #[must_use]
    pub(crate) fn cache(&self) -> &UattLossCache {
        &self.cache
    }

    /// Returns the warmup prefix length excluded from perceptual evaluation.
    #[inline]
    #[must_use]
    pub(crate) const fn warmup(&self) -> usize {
        self.warmup
    }

    /// Returns the post-warmup active signal length (`total_len - warmup`).
    #[inline]
    #[must_use]
    pub(crate) const fn sig_len(&self) -> usize {
        self.sig_len
    }

    /// Returns the stereo output configuration flag.
    #[inline]
    #[must_use]
    pub(crate) const fn is_stereo(&self) -> bool {
        self.cfg.is_stereo
    }

    /// Returns the cached ERBlet subband outputs from the most recent `eval_and_adjoint` call.
    #[inline]
    #[must_use]
    pub(crate) fn last_erblet_out(&self) -> &ErbletStereoOutputs {
        &self.out
    }

    pub(super) fn eval_mse_only_term(
        &self,
        ml: &[f64],
        mr: &[f64],
        w_mse: f64,
        grad_l_out: Option<&mut [f64]>,
        grad_r_out: Option<&mut [f64]>,
    ) -> (f64, f64) {
        if w_mse == 0.0 {
            return (0.0, 0.0);
        }
        let need_grad = grad_l_out.is_some() || grad_r_out.is_some();
        let (raw_mse, mse, g_c) = self.eval_mse_core(ml, mr, w_mse);
        if need_grad {
            if let Some(gl) = grad_l_out {
                for i in 0..self.sig_len {
                    gl[self.warmup + i] = g_c * (ml[i] - self.target_l[i]);
                }
            }
            if let Some(gr) = grad_r_out {
                for i in 0..self.sig_len {
                    gr[self.warmup + i] = g_c * (mr[i] - self.target_r[i]);
                }
            }
        }
        (raw_mse, mse)
    }

    pub(super) fn eval_mse_core(&self, ml: &[f64], mr: &[f64], w_mse: f64) -> (f64, f64, f64) {
        let denom = self.cache.active_rms_sq * (self.sig_len as f64);
        let mut sum_sq = 0.0_f64;
        for i in 0..self.sig_len {
            let dl = ml[i] - self.target_l[i];
            let dr = mr[i] - self.target_r[i];
            sum_sq += 0.5 * (dl * dl + dr * dr);
        }
        let raw_mse = sum_sq / denom;
        let (ex, dex) = smooth_excess_sq(
            raw_mse,
            self.cache.eff_external_noise_sq / self.cache.active_rms_sq,
        );
        let g_c = w_mse * dex / denom;
        (raw_mse, w_mse * ex, g_c)
    }

    pub(super) fn eval_mse_weighted_scalar(
        &mut self,
        ml: &[f64],
        mr: &[f64],
        w_mse: f64,
        need_grad: bool,
    ) -> (f64, f64) {
        let (raw_mse, mse, g_c) = self.eval_mse_core(ml, mr, w_mse);
        if need_grad {
            for i in 0..self.sig_len {
                self.tmp_grad_l[i] += g_c * (ml[i] - self.target_l[i]);
                self.tmp_grad_r[i] += g_c * (mr[i] - self.target_r[i]);
            }
        }
        (raw_mse, mse)
    }

    /// Evaluates active UATT losses and optionally computes exact reverse-mode time gradients
    /// into `(grad_l_out, grad_r_out)`.
    pub fn eval_and_adjoint(
        &mut self,
        model_l: &[f64],
        model_r: &[f64],
        weights: &UattLossWeights,
        mut grad_l_out: Option<&mut [f64]>,
        mut grad_r_out: Option<&mut [f64]>,
    ) -> Result<UattLossBreakdown, TrainError> {
        if model_l.len() != self.total_len || model_r.len() != self.total_len {
            return Err(TrainError::InvalidDimensions {
                context: "UattLossEvaluator::eval_and_adjoint(signal)",
                expected: self.total_len,
                actual: model_l.len().min(model_r.len()),
            });
        }
        if let Some(gl) = grad_l_out.as_deref_mut() {
            if gl.len() != self.total_len {
                return Err(TrainError::InvalidDimensions {
                    context: "UattLossEvaluator::eval_and_adjoint(grad_l)",
                    expected: self.total_len,
                    actual: gl.len(),
                });
            }
            gl.fill(0.0);
        }
        if let Some(gr) = grad_r_out.as_deref_mut() {
            if gr.len() != self.total_len {
                return Err(TrainError::InvalidDimensions {
                    context: "UattLossEvaluator::eval_and_adjoint(grad_r)",
                    expected: self.total_len,
                    actual: gr.len(),
                });
            }
            gr.fill(0.0);
        }

        let need_bands = !weights.is_mse_only() && weights.needs_bands();
        let ml = &model_l[self.warmup..self.total_len];
        let mr = &model_r[self.warmup..self.total_len];
        if !weights.is_mse_only() {
            if need_bands {
                self.bank
                    .forward_stereo(ml, mr, &mut self.erblet_ws, &mut self.out)?;
            } else {
                self.bank
                    .forward_global_stereo(ml, mr, &mut self.erblet_ws, &mut self.out)?;
            }
        }
        let mut out_snapshot = ErbletStereoOutputs::new(&self.bank);
        core::mem::swap(&mut self.out, &mut out_snapshot);
        let res = self.eval_terms_against_erblet_out(
            &out_snapshot,
            ml,
            mr,
            weights,
            grad_l_out,
            grad_r_out,
        );
        core::mem::swap(&mut self.out, &mut out_snapshot);
        res
    }

    /// Evaluates single-channel (`model_l == model_r == model`) loss and accumulates exact total
    /// derivative (`grad_l + grad_r`) into `grad_out`.
    pub fn eval_mono_and_adjoint(
        &mut self,
        model: &[f64],
        weights: &UattLossWeights,
        grad_out: Option<&mut [f64]>,
    ) -> Result<UattLossBreakdown, TrainError> {
        let len = model.len();
        if let Some(g) = grad_out {
            let mut gl = vec![0.0_f64; len];
            let mut gr = vec![0.0_f64; len];
            let res = self.eval_and_adjoint(model, model, weights, Some(&mut gl), Some(&mut gr))?;
            for i in 0..len {
                g[i] = gl[i] + gr[i];
            }
            Ok(res)
        } else {
            self.eval_and_adjoint(model, model, weights, None, None)
        }
    }
}

#[cfg(test)]
pub(super) fn make_asym_stereo_clip(
    n: usize,
    sr: f64,
    scale: f64,
    phase_shift: f64,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    use core::f64::consts::PI;

    let mut dry = vec![0.0_f64; n];
    let mut tl = vec![0.0_f64; n];
    let mut tr = vec![0.0_f64; n];
    for i in 0..n {
        let t = (i as f64) / sr;
        let env = 0.25 + 0.75 * (2.0 * PI * 3.5 * t).sin().powi(2);
        let x = env
            * (0.55 * (2.0 * PI * 190.0 * t).sin()
                + 0.30 * (2.0 * PI * 680.0 * t + 0.4).sin()
                + 0.20 * (2.0 * PI * 2_450.0 * t + 0.9).sin());
        dry[i] = scale * x;
        let nl_l = x + 0.22 * x * x + 0.05 * (2.0 * PI * 5_400.0 * t).sin();
        let nl_r = 0.82 * (x + phase_shift * (2.0 * PI * 420.0 * t + 0.7).sin() + 0.14 * x * x);
        tl[i] = scale * nl_l;
        tr[i] = scale * nl_r;
    }
    (dry, tl, tr)
}

#[cfg(test)]
pub(super) fn verify_weights_fd(
    eval: &mut UattLossEvaluator,
    ml: &[f64],
    mr: &[f64],
    weights: &UattLossWeights,
    indices: &[usize],
    label: &str,
) {
    let mut gl = vec![0.0_f64; ml.len()];
    let mut gr = vec![0.0_f64; mr.len()];
    let base = eval
        .eval_and_adjoint(ml, mr, weights, Some(&mut gl), Some(&mut gr))
        .expect("eval_and_adjoint");
    assert!(base.total.is_finite(), "{label}: non-finite loss");
    assert!(base.total > 0.0, "{label}: expected non-zero loss");

    let sig_rms = (ml.iter().map(|&v| v * v).sum::<f64>() / (ml.len().max(1) as f64))
        .sqrt()
        .clamp(1.0e-4, 1.0);
    let eps = 6.0e-6_f64 * sig_rms;
    let mut pairs = Vec::with_capacity(indices.len() * 2);
    let mut max_grad = 0.0_f64;
    for &idx in indices {
        for ch in 0..2 {
            let mut ml_p1 = ml.to_vec();
            let mut ml_m1 = ml.to_vec();
            let mut ml_p2 = ml.to_vec();
            let mut ml_m2 = ml.to_vec();
            let mut mr_p1 = mr.to_vec();
            let mut mr_m1 = mr.to_vec();
            let mut mr_p2 = mr.to_vec();
            let mut mr_m2 = mr.to_vec();
            let analyt = if ch == 0 {
                ml_p1[idx] += eps;
                ml_m1[idx] -= eps;
                ml_p2[idx] += 2.0 * eps;
                ml_m2[idx] -= 2.0 * eps;
                gl[idx]
            } else {
                mr_p1[idx] += eps;
                mr_m1[idx] -= eps;
                mr_p2[idx] += 2.0 * eps;
                mr_m2[idx] -= 2.0 * eps;
                gr[idx]
            };
            let lp1 = eval
                .eval_and_adjoint(&ml_p1, &mr_p1, weights, None, None)
                .expect("p1")
                .total;
            let lm1 = eval
                .eval_and_adjoint(&ml_m1, &mr_m1, weights, None, None)
                .expect("m1")
                .total;
            let lp2 = eval
                .eval_and_adjoint(&ml_p2, &mr_p2, weights, None, None)
                .expect("p2")
                .total;
            let lm2 = eval
                .eval_and_adjoint(&ml_m2, &mr_m2, weights, None, None)
                .expect("m2")
                .total;
            let fd = (8.0 * (lp1 - lm1) - (lp2 - lm2)) / (12.0 * eps);
            max_grad = max_grad.max(analyt.abs()).max(fd.abs());
            pairs.push((idx, ch, analyt, fd));
        }
    }
    assert!(max_grad > 1.0e-9, "{label}: zero gradient ({max_grad:.3e})");
    let mut max_rel = 0.0_f64;
    let mut worst = (0_usize, 0_usize, 0.0_f64, 0.0_f64, 0.0_f64);
    for (idx, ch, analyt, fd) in pairs {
        let abs_err = (analyt - fd).abs();
        let denom = analyt
            .abs()
            .max(fd.abs())
            .max(2.0e-2 * max_grad)
            .max(1.0e-9);
        let rel = abs_err / denom;
        if abs_err >= 5.0e-9 && rel > max_rel {
            max_rel = rel;
            worst = (idx, ch, analyt, fd, abs_err);
        }
    }
    assert!(
        max_rel < 1.0e-6,
        "{label}: FD rel_err={max_rel:.3e} >= 1e-6 (idx={} ch={} ana={:.6e} fd={:.6e} abs={:.3e})",
        worst.0,
        worst.1,
        worst.2,
        worst.3,
        worst.4
    );
}

#[cfg(test)]
mod tests {
    use crate::perceptual::env_ot::TfSinkhornConfig;

    use super::*;

    #[test]
    fn test_uatt_domain_raw_invariance_and_r3_repeatability_floor_central_fd() {
        let n = 2_048_usize;
        let sr = 48_000.0_f64;
        let (dry, tl, tr) = make_asym_stereo_clip(n, sr, 0.8, 0.18);
        let ml: Vec<f64> = tl.iter().map(|&v| 0.72 * v + 0.09 * v * v).collect();
        let mr: Vec<f64> = tr.iter().map(|&v| 1.18 * v - 0.06 * v * v).collect();
        let cfg = UattLossConfig {
            sample_rate_hz: sr,
            warmup: 64,
            is_stereo: true,
            tf_sinkhorn: TfSinkhornConfig::default(),
            ..UattLossConfig::default()
        };
        let mut eval = UattLossEvaluator::new(&dry, &tl, &tr, cfg.clone()).expect("det eval");
        let w_base = UattLossWeights {
            w_tf_sinkhorn: 0.25,
            w_mse: 0.2,
            ..UattLossWeights::homotopy_at(1.0)
        };
        let scale_w = |w: &UattLossWeights, s: f64| UattLossWeights {
            w_phase_lock: w.w_phase_lock * s,
            w_ltas_erb: w.w_ltas_erb * s,
            w_harm_fine: w.w_harm_fine * s,
            w_skew_5view: w.w_skew_5view * s,
            w_dyn_env: w.w_dyn_env * s,
            w_mod_am: w.w_mod_am * s,
            w_bispectrum: w.w_bispectrum * s,
            w_fm_spin: w.w_fm_spin * s,
            w_stereo: w.w_stereo * s,
            w_env_ot: w.w_env_ot * s,
            w_oob: w.w_oob * s,
            w_rba: w.w_rba * s,
            w_tf_sinkhorn: w.w_tf_sinkhorn * s,
            w_mse: w.w_mse * s,
        };
        let bd_lo = eval
            .eval_and_adjoint(&ml, &mr, &scale_w(&w_base, 0.2), None, None)
            .unwrap();
        let bd_hi = eval
            .eval_and_adjoint(&ml, &mr, &scale_w(&w_base, 5.0), None, None)
            .unwrap();
        let mut w_no_phase = w_base;
        w_no_phase.w_phase_lock = 0.0;
        let bd_zero_p = eval
            .eval_and_adjoint(&ml, &mr, &w_no_phase, None, None)
            .unwrap();
        assert!((bd_lo.raw.phase_lock - bd_hi.raw.phase_lock).abs() < 1.0e-12);
        assert!((bd_lo.raw.phase_lock - bd_zero_p.raw.phase_lock).abs() < 1.0e-12);
        assert!((bd_lo.phase_lock_db() - bd_hi.phase_lock_db()).abs() < 1.0e-12);
        assert!((bd_lo.phase_lock_db() - bd_zero_p.phase_lock_db()).abs() < 1.0e-12);
        assert!((bd_lo.raw.ltas_erb - bd_hi.raw.ltas_erb).abs() < 1.0e-12);
        assert!((bd_lo.raw.mod_am - bd_hi.raw.mod_am).abs() < 1.0e-12);
        assert!((bd_lo.raw.stereo - bd_hi.raw.stereo).abs() < 1.0e-12);

        // Exact-zero identity (`ml == tl`) and quadratic C1 suppression inside large R=3 floor.
        let mut wide_rep = RepeatabilityBaseline::deterministic(0.4, sr, 0.0);
        wide_rep.reg_rep_sig_e = [1.0, 1.0, 1.0];
        wide_rep.reg_rep_diff_e = [0.20, 0.20, 0.20];
        let mut eval_wide =
            UattLossEvaluator::new_with_repeatability(&dry, &tl, &tr, Some(&wide_rep), cfg.clone())
                .expect("wide r3 eval");
        let mut w_phase_only = UattLossWeights::zero();
        w_phase_only.w_phase_lock = 1.0;
        let mut gl_zero = vec![0.0_f64; n];
        let mut gr_zero = vec![0.0_f64; n];
        let bd_exact = eval_wide
            .eval_and_adjoint(
                &tl,
                &tr,
                &w_phase_only,
                Some(&mut gl_zero),
                Some(&mut gr_zero),
            )
            .unwrap();
        assert_eq!(bd_exact.raw.phase_lock, 0.0);
        assert!(gl_zero.iter().all(|&g| g == 0.0));
        let ml_small: Vec<f64> = tl.iter().map(|&v| 0.90 * v).collect();
        let mr_small: Vec<f64> = tr.iter().map(|&v| 0.90 * v).collect();
        let bd_wide = eval_wide
            .eval_and_adjoint(
                &ml_small,
                &mr_small,
                &w_phase_only,
                Some(&mut gl_zero),
                Some(&mut gr_zero),
            )
            .unwrap();
        assert!(
            bd_wide.raw.phase_lock < 1.0e-9,
            "expected quadratic phi_ex suppression inside R=3 floor, got {}",
            bd_wide.raw.phase_lock
        );
        assert!(gl_zero.iter().all(|&g| g.abs() < 1.0e-8));

        // Active R = 3 baseline exercising non-zero `phi_ex` gradients across all 12 domains.
        let mut noisy_rep = RepeatabilityBaseline::deterministic(0.4, sr, 0.0);
        noisy_rep.reg_rep_sig_e = [1.0, 1.0, 1.0];
        noisy_rep.reg_rep_diff_e = [0.02, 0.02, 0.02];
        noisy_rep.mean_gamma_phase = 0.90;
        noisy_rep.tone_zone_rep = [[0.08; 4]; 36];
        noisy_rep.dyn_band_rep = [0.10; 36];
        noisy_rep.crest_rep = 0.05;
        noisy_rep.harm_fine_rep = 0.15;
        noisy_rep.skew_amp_rep = [0.04; 5];
        noisy_rep.skew_slope_rep = [0.06; 5];
        noisy_rep.am_slow_rep = 0.08;
        noisy_rep.am_rough_rep = 0.08;
        noisy_rep.am_bisp_rep = 0.02;
        noisy_rep.fm_vib_rep = 1.5;
        noisy_rep.spin_2d_rep = 0.05;
        noisy_rep.ipd_rep = 0.03;
        noisy_rep.ild_stat_rep = 0.10;
        noisy_rep.env_repeat_db = 0.10;

        let mut eval_rep = UattLossEvaluator::new_with_repeatability(
            &dry,
            &tl,
            &tr,
            Some(&noisy_rep),
            cfg.clone(),
        )
        .expect("r3 eval");
        let idx = [120, 480, 1_100, 1_750];
        type WeightSetter = fn(&mut UattLossWeights);
        let cases: [(&str, WeightSetter); 11] = [
            ("r3_phase_lock", |w| w.w_phase_lock = 1.0),
            ("r3_ltas_erb", |w| w.w_ltas_erb = 1.0),
            ("r3_harm_fine", |w| w.w_harm_fine = 1.0),
            ("r3_skew_5view", |w| w.w_skew_5view = 1.0),
            ("r3_dyn_env", |w| w.w_dyn_env = 1.0),
            ("r3_mod_am", |w| w.w_mod_am = 1.0),
            ("r3_fm_spin", |w| w.w_fm_spin = 1.0),
            ("r3_stereo", |w| w.w_stereo = 1.0),
            ("r3_env_ot", |w| w.w_env_ot = 1.0),
            ("r3_rba", |w| w.w_rba = 1.0),
            ("r3_combined", |w| *w = UattLossWeights::homotopy_at(1.0)),
        ];
        for (name, set_w) in cases {
            let mut w = UattLossWeights::zero();
            set_w(&mut w);
            verify_weights_fd(&mut eval_rep, &ml, &mr, &w, &idx, name);
        }

        // At n = 2_048 (0.0413 s < 0.3413 s), Bispectrum is duration-gated off.
        let w_bisp = UattLossWeights {
            w_bispectrum: 1.0,
            ..UattLossWeights::zero()
        };
        let bd_bisp_short = eval_rep
            .eval_and_adjoint(&ml, &mr, &w_bisp, Some(&mut gl_zero), Some(&mut gr_zero))
            .expect("short r3 bisp");
        assert_eq!(bd_bisp_short.raw.bispectrum, 0.0);
        assert!(gl_zero.iter().all(|&g| g == 0.0) && gr_zero.iter().all(|&g| g == 0.0));

        // At sig_len = 16_384 @ 48_000 Hz (0.34133 s >= MACRO_SLOW_MOD_MIN_DURATION_SEC), r3_bispectrum is active.
        let n_long = 16_448_usize;
        let (dry_long, tl_long, tr_long) = make_asym_stereo_clip(n_long, sr, 0.8, 0.18);
        let ml_long: Vec<f64> = tl_long.iter().map(|&v| 0.72 * v + 0.09 * v * v).collect();
        let mr_long: Vec<f64> = tr_long.iter().map(|&v| 1.18 * v - 0.06 * v * v).collect();
        let mut eval_rep_long = UattLossEvaluator::new_with_repeatability(
            &dry_long,
            &tl_long,
            &tr_long,
            Some(&noisy_rep),
            cfg,
        )
        .expect("long r3 eval");
        verify_weights_fd(
            &mut eval_rep_long,
            &ml_long,
            &mr_long,
            &w_bisp,
            &[120, 4_200, 9_800, 15_100],
            "r3_bispectrum",
        );
    }
}
