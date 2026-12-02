//! Differentiable `8-Domain UATT` perceptual objective + `#1 2D-RBA` + `#3 EnvOT / TF-Sinkhorn`
//! reverse-mode adjoint evaluator (`ref[qual.uatt.eight-domains]`, `ref[train.pipeline.offline-attention]`).

pub mod bispectrum;
pub mod cache;
pub mod config;
pub mod terms_spectral;
pub mod terms_temporal;

use crate::error::TrainError;
use crate::losses::noise_floor::smooth_excess_sq;
use crate::perceptual::env_ot::TfSinkhornPlan;
use crate::perceptual::erblet::{
    ErbletStereoGrads, ErbletStereoOutputs, ErbletWorkspace, MinPhaseErbletBank,
};
use crate::perceptual::rba::{RBA_CELLS, RbaWorkspace};
use crate::perceptual::registers::{RegisterBank, RegisterWorkspace};
use crate::perceptual::uatt::repeatability::DryGuide;
use cache::UattLossCache;
pub use config::{SharedUattLossEvaluator, UattLossBreakdown, UattLossConfig, UattLossWeights};
use terms_spectral::{
    eval_dyn_env_and_crest_vjp, eval_harm_fine_vjp, eval_ltas_and_rba_vjp,
    eval_phase_lock_and_oob_vjp, eval_skew_5view_vjp,
};
use terms_temporal::{
    eval_env_ot_and_sinkhorn_vjp, eval_fm_spin_vjp, eval_mod_am_and_bisp_vjp, eval_stereo_vjp,
};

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
    /// Builds a [`UattLossEvaluator`] for stereo target `(target_l, target_r)` and `dry_guide`.
    pub fn new(
        dry_guide: &[f64],
        target_l: &[f64],
        target_r: &[f64],
        cfg: UattLossConfig,
    ) -> Result<Self, TrainError> {
        let total_len = target_l.len();
        if total_len == 0 || target_r.len() != total_len || dry_guide.len() != total_len {
            return Err(TrainError::InvalidDimensions {
                context: "UattLossEvaluator::new(len)",
                expected: total_len.max(1),
                actual: target_r.len().min(dry_guide.len()),
            });
        }
        if cfg.warmup >= total_len || total_len - cfg.warmup < 4 {
            return Err(TrainError::InvalidDimensions {
                context: "UattLossEvaluator::new(warmup)",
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
        let cache = UattLossCache::build(
            &bank,
            &reg_bank,
            &guide,
            tl,
            tr,
            cfg.external_noise_sq,
            cfg.is_stereo,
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
        let need_grad = grad_l_out.is_some() || grad_r_out.is_some();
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

        let ml = &model_l[self.warmup..self.total_len];
        let mr = &model_r[self.warmup..self.total_len];

        if weights.is_mse_only() {
            let mut mse = 0.0_f64;
            if weights.w_mse != 0.0 {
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
                    self.cfg.external_noise_sq / self.cache.active_rms_sq,
                );
                mse = weights.w_mse * ex;
                if need_grad {
                    let g_c = weights.w_mse * dex / denom;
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
            }
            return Ok(UattLossBreakdown {
                phase_lock: 0.0,
                ltas_erb: 0.0,
                harm_fine: 0.0,
                skew_5view: 0.0,
                dyn_env: 0.0,
                mod_am: 0.0,
                bispectrum: 0.0,
                fm_spin: 0.0,
                stereo: 0.0,
                env_ot: 0.0,
                oob: 0.0,
                rba: 0.0,
                tf_sinkhorn: 0.0,
                mse,
                total: mse,
                rba_weights: [0.0; RBA_CELLS],
            });
        }

        let need_bands = weights.needs_bands();
        if need_bands {
            self.bank
                .forward_stereo(ml, mr, &mut self.erblet_ws, &mut self.out)?;
        } else {
            self.bank
                .forward_global_stereo(ml, mr, &mut self.erblet_ws, &mut self.out)?;
        }

        if need_grad {
            self.grads.spec_l_re.fill(0.0);
            self.grads.spec_l_im.fill(0.0);
            self.grads.spec_r_re.fill(0.0);
            self.grads.spec_r_im.fill(0.0);
            if need_bands {
                for b in 0..self.grads.bands_l_re.len() {
                    self.grads.bands_l_re[b].fill(0.0);
                    self.grads.bands_l_im[b].fill(0.0);
                    self.grads.bands_r_re[b].fill(0.0);
                    self.grads.bands_r_im[b].fill(0.0);
                }
            }
            self.tmp_grad_l.fill(0.0);
            self.tmp_grad_r.fill(0.0);
        }

        let (phase_lock_only, oob_only) = if weights.w_phase_lock != 0.0 || weights.w_oob != 0.0 {
            let phase_lock = eval_phase_lock_and_oob_vjp(
                &self.cache,
                &self.out,
                weights.w_phase_lock,
                weights.w_oob,
                if need_grad {
                    Some(&mut self.grads)
                } else {
                    None
                },
            );
            // Extract OOB separately when both are requested so breakdown stays exact:
            if weights.w_phase_lock != 0.0 && weights.w_oob != 0.0 {
                let p_only = eval_phase_lock_and_oob_vjp(
                    &self.cache,
                    &self.out,
                    weights.w_phase_lock,
                    0.0,
                    None,
                );
                (p_only, phase_lock - p_only)
            } else if weights.w_phase_lock != 0.0 {
                (phase_lock, 0.0)
            } else {
                (0.0, phase_lock)
            }
        } else {
            (0.0, 0.0)
        };

        let (ltas_erb, rba, rba_weights) = if weights.w_ltas_erb != 0.0 || weights.w_rba != 0.0 {
            eval_ltas_and_rba_vjp(
                &self.bank,
                &self.cache,
                &self.out,
                self.cfg.rba,
                (weights.w_ltas_erb, weights.w_rba),
                &mut self.rba_ws,
                if need_grad {
                    Some(&mut self.grads)
                } else {
                    None
                },
            )?
        } else {
            (0.0, 0.0, [0.0; RBA_CELLS])
        };

        let harm_fine = if weights.w_harm_fine != 0.0 {
            eval_harm_fine_vjp(
                &self.cache,
                &self.out,
                weights.w_harm_fine,
                if need_grad {
                    Some(&mut self.grads)
                } else {
                    None
                },
            )
        } else {
            0.0
        };

        let skew_5view = if weights.w_skew_5view != 0.0 {
            eval_skew_5view_vjp(
                (&self.bank, &self.reg_bank),
                &self.cache,
                (ml, mr),
                &self.out,
                weights.w_skew_5view,
                (&mut self.reg_ws, &mut self.erblet_ws.fft_ws),
                if need_grad {
                    Some((&mut self.grads, &mut self.tmp_grad_l, &mut self.tmp_grad_r))
                } else {
                    None
                },
            )?
        } else {
            0.0
        };

        let dyn_env = if weights.w_dyn_env != 0.0 {
            eval_dyn_env_and_crest_vjp(
                &self.bank,
                &self.cache,
                (ml, mr),
                &self.out,
                weights.w_dyn_env,
                if need_grad {
                    Some((&mut self.grads, &mut self.tmp_grad_l, &mut self.tmp_grad_r))
                } else {
                    None
                },
            )
        } else {
            0.0
        };

        let (mod_am, bispectrum) = if weights.w_mod_am != 0.0 || weights.w_bispectrum != 0.0 {
            eval_mod_am_and_bisp_vjp(
                &self.bank,
                &self.cache,
                &self.out,
                weights.w_mod_am,
                weights.w_bispectrum,
                if need_grad {
                    Some(&mut self.grads)
                } else {
                    None
                },
            )?
        } else {
            (0.0, 0.0)
        };

        let fm_spin = if weights.w_fm_spin != 0.0 {
            eval_fm_spin_vjp(
                &self.bank,
                &self.cache,
                &self.out,
                weights.w_fm_spin,
                if need_grad {
                    Some(&mut self.grads)
                } else {
                    None
                },
            )
        } else {
            0.0
        };

        let stereo = if weights.w_stereo != 0.0 {
            eval_stereo_vjp(
                &self.bank,
                &self.cache,
                &self.out,
                weights.w_stereo,
                if need_grad {
                    Some(&mut self.grads)
                } else {
                    None
                },
            )
        } else {
            0.0
        };

        let (env_ot, tf_sinkhorn) = if weights.w_env_ot != 0.0 || weights.w_tf_sinkhorn != 0.0 {
            eval_env_ot_and_sinkhorn_vjp(
                &self.bank,
                &mut self.cache,
                &self.out,
                Some(&self.tf_plan),
                (weights.w_env_ot, weights.w_tf_sinkhorn),
                if need_grad {
                    Some(&mut self.grads)
                } else {
                    None
                },
            )?
        } else {
            (0.0, 0.0)
        };

        let mut mse = 0.0_f64;
        if weights.w_mse != 0.0 {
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
                self.cfg.external_noise_sq / self.cache.active_rms_sq,
            );
            mse = weights.w_mse * ex;
            if need_grad {
                let g_c = weights.w_mse * dex / denom;
                for i in 0..self.sig_len {
                    self.tmp_grad_l[i] += g_c * (ml[i] - self.target_l[i]);
                    self.tmp_grad_r[i] += g_c * (mr[i] - self.target_r[i]);
                }
            }
        }

        if need_grad {
            let mut back_l = vec![0.0_f64; self.sig_len];
            let mut back_r = vec![0.0_f64; self.sig_len];
            if need_bands {
                self.bank.backward_stereo(
                    &self.grads,
                    &mut self.erblet_ws,
                    &mut back_l,
                    &mut back_r,
                )?;
            } else {
                self.bank.backward_global_stereo(
                    &self.grads,
                    &mut self.erblet_ws,
                    &mut back_l,
                    &mut back_r,
                )?;
            }
            if let Some(gl) = grad_l_out {
                for i in 0..self.sig_len {
                    gl[self.warmup + i] = back_l[i] + self.tmp_grad_l[i];
                }
            }
            if let Some(gr) = grad_r_out {
                for i in 0..self.sig_len {
                    gr[self.warmup + i] = back_r[i] + self.tmp_grad_r[i];
                }
            }
        }

        let total = phase_lock_only
            + ltas_erb
            + harm_fine
            + skew_5view
            + dyn_env
            + mod_am
            + bispectrum
            + fm_spin
            + stereo
            + env_ot
            + oob_only
            + rba
            + tf_sinkhorn
            + mse;

        Ok(UattLossBreakdown {
            phase_lock: phase_lock_only,
            ltas_erb,
            harm_fine,
            skew_5view,
            dyn_env,
            mod_am,
            bispectrum,
            fm_spin,
            stereo,
            env_ot,
            oob: oob_only,
            rba,
            tf_sinkhorn,
            mse,
            total,
            rba_weights,
        })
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
mod tests {
    use core::f64::consts::PI;

    use crate::perceptual::env_ot::TfSinkhornConfig;

    use super::*;

    fn make_asym_stereo_clip(
        n: usize,
        sr: f64,
        scale: f64,
        phase_shift: f64,
    ) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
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

    fn verify_weights_fd(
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

    #[test]
    fn test_uatt_all_individual_terms_and_combined_fd_asym_quiet_and_short() {
        // 1. Non-trivial asymmetric multi-harmonic stereo clip (n = 2048, warmup = 64).
        let n = 2_048_usize;
        let sr = 48_000.0_f64;
        let (dry, tl, tr) = make_asym_stereo_clip(n, sr, 0.8, 0.18);
        let mut ml = tl.clone();
        let mut mr = tr.clone();
        for i in 0..n {
            let t = (i as f64) / sr;
            let env_shift = 0.65 + 0.70 * ((i as f64) / (n as f64));
            ml[i] = env_shift * ml[i]
                + 0.08 * (2.0 * PI * 2_450.0 * t + 0.3).sin()
                + 0.015 * ml[i] * ml[i];
            mr[i] = 0.85 * env_shift * mr[i] + 0.06 * (2.0 * PI * 680.0 * t + 0.8).cos();
        }
        let cfg = UattLossConfig {
            sample_rate_hz: sr,
            warmup: 64,
            is_stereo: true,
            weights: UattLossWeights::default(),
            tf_sinkhorn: TfSinkhornConfig::default(),
            ..UattLossConfig::default()
        };
        let mut eval = UattLossEvaluator::new(&dry, &tl, &tr, cfg).expect("eval");
        let idx = [80, 220, 777, 1_511, 1_940];

        type WeightSetter = fn(&mut UattLossWeights);
        let individual_cases: [(&str, WeightSetter); 14] = [
            ("phase_lock", |w| w.w_phase_lock = 1.0),
            ("ltas_erb", |w| w.w_ltas_erb = 1.0),
            ("harm_fine", |w| w.w_harm_fine = 1.0),
            ("skew_5view", |w| w.w_skew_5view = 1.0),
            ("dyn_env", |w| w.w_dyn_env = 1.0),
            ("mod_am", |w| w.w_mod_am = 1.0),
            ("bispectrum", |w| w.w_bispectrum = 1.0),
            ("fm_spin", |w| w.w_fm_spin = 1.0),
            ("stereo", |w| w.w_stereo = 1.0),
            ("env_ot", |w| w.w_env_ot = 1.0),
            ("oob", |w| w.w_oob = 1.0),
            ("rba", |w| w.w_rba = 1.0),
            ("tf_sinkhorn", |w| w.w_tf_sinkhorn = 1.0),
            ("mse", |w| w.w_mse = 1.0),
        ];
        for (name, set_w) in individual_cases {
            let mut w = UattLossWeights::zero();
            set_w(&mut w);
            verify_weights_fd(&mut eval, &ml, &mr, &w, &idx, name);
        }

        // Verify warmup zeroing + combined weighted sum.
        let mut w_all = UattLossWeights::homotopy_at(1.0);
        w_all.w_tf_sinkhorn = 0.25;
        w_all.w_mse = 0.2;
        verify_weights_fd(&mut eval, &ml, &mr, &w_all, &idx, "combined_all");
        let mut gl = vec![1.0; n];
        let mut gr = vec![1.0; n];
        let _ = eval
            .eval_and_adjoint(&ml, &mr, &w_all, Some(&mut gl), Some(&mut gr))
            .expect("warmup");
        assert!(gl[..64].iter().all(|&g| g == 0.0));
        assert!(gr[..64].iter().all(|&g| g == 0.0));

        // 2. Quiet (-30 dBFS = ~0.0316 scale) stereo clip FD check.
        let (dry_q, tl_q, tr_q) = make_asym_stereo_clip(n, sr, 0.0316, 0.22);
        let ml_q: Vec<f64> = tl_q
            .iter()
            .enumerate()
            .map(|(i, &v)| v * 0.92 + 0.002 * ((i as f64) * 0.17).sin())
            .collect();
        let mr_q: Vec<f64> = tr_q
            .iter()
            .enumerate()
            .map(|(i, &v)| v * 1.06 + 0.0015 * ((i as f64) * 0.29).cos())
            .collect();
        let mut eval_q = UattLossEvaluator::new(
            &dry_q,
            &tl_q,
            &tr_q,
            UattLossConfig {
                warmup: 32,
                ..UattLossConfig::default()
            },
        )
        .expect("quiet eval");
        verify_weights_fd(
            &mut eval_q,
            &ml_q,
            &mr_q,
            &w_all,
            &[40, 412, 1_300],
            "quiet_30dbfs",
        );

        // 3. Short 128-sample / 192-sample clips (pass2_subspace_fd_parity & control/adjoint).
        for (len, wu) in [(128_usize, 16_usize), (192, 24)] {
            let (dry_s, tl_s, _tr_s) = make_asym_stereo_clip(len, sr, 0.6, 0.0);
            let ml_s: Vec<f64> = tl_s
                .iter()
                .enumerate()
                .map(|(i, &v)| v * 0.88 + 0.03 * ((i as f64) * 0.45).sin())
                .collect();
            let mut eval_s = UattLossEvaluator::new_mono(
                &dry_s,
                &tl_s,
                UattLossConfig {
                    sample_rate_hz: sr,
                    warmup: wu,
                    ..UattLossConfig::default()
                },
            )
            .expect("short mono");
            let mut g_m = vec![0.0_f64; len];
            let bd = eval_s
                .eval_mono_and_adjoint(&ml_s, &w_all, Some(&mut g_m))
                .expect("short eval");
            assert!(bd.total.is_finite() && bd.total > 0.0);
            assert!(g_m[..wu].iter().all(|&g| g == 0.0));
            let mut g_l_only = vec![0.0_f64; len];
            let mut g_r_only = vec![0.0_f64; len];
            let bd_lr = eval_s
                .eval_and_adjoint(
                    &ml_s,
                    &ml_s,
                    &w_all,
                    Some(&mut g_l_only),
                    Some(&mut g_r_only),
                )
                .expect("lr eval");
            assert!((bd.total - bd_lr.total).abs() <= 1.0e-12);
            for i in 0..len {
                assert!((g_m[i] - (g_l_only[i] + g_r_only[i])).abs() <= 1.0e-12);
            }
            verify_weights_fd(
                &mut eval_s,
                &ml_s,
                &ml_s,
                &w_all,
                &[wu + 2, len / 2, len - 3],
                if len == 128 { "short_128" } else { "short_192" },
            );
        }
    }

    #[test]
    fn test_uatt_global_only_and_dimension_guards() {
        let n = 512_usize;
        let sr = 48_000.0_f64;
        let (dry, tl, tr) = make_asym_stereo_clip(n, sr, 0.7, 0.15);
        let ml: Vec<f64> = tl.iter().map(|&v| 0.9 * v + 0.02).collect();
        let mr: Vec<f64> = tr.iter().map(|&v| 1.05 * v - 0.01).collect();

        let mut gl = vec![0.0_f64; n];
        let mut gr = vec![0.0_f64; n];
        let mut eval = UattLossEvaluator::new(
            &dry,
            &tl,
            &tr,
            UattLossConfig {
                warmup: 16,
                ..UattLossConfig::default()
            },
        )
        .expect("eval");
        let w_glob = UattLossWeights {
            w_phase_lock: 1.0,
            w_oob: 0.25,
            ..UattLossWeights::zero()
        };
        assert!(!w_glob.is_mse_only() && !w_glob.needs_bands());
        let bd_val_only = eval
            .eval_and_adjoint(&ml, &mr, &w_glob, None, None)
            .expect("global val only");
        let bd_grad = eval
            .eval_and_adjoint(&ml, &mr, &w_glob, Some(&mut gl), Some(&mut gr))
            .expect("global grad");
        assert!((bd_val_only.phase_lock - bd_grad.phase_lock).abs() < 1e-12);
        assert!((bd_val_only.oob - bd_grad.oob).abs() < 1e-12);
        verify_weights_fd(&mut eval, &ml, &mr, &w_glob, &[24, 200, 480], "global_only");

        assert!(matches!(
            eval.eval_and_adjoint(&ml[..n - 1], &mr, &w_glob, None, None),
            Err(TrainError::InvalidDimensions { .. })
        ));
        assert!(matches!(
            eval.eval_and_adjoint(&ml, &mr, &w_glob, Some(&mut gl[..n - 1]), None),
            Err(TrainError::InvalidDimensions { .. })
        ));
        assert!(matches!(
            eval.eval_and_adjoint(&ml, &mr, &w_glob, None, Some(&mut gr[..n - 1])),
            Err(TrainError::InvalidDimensions { .. })
        ));
    }
}
