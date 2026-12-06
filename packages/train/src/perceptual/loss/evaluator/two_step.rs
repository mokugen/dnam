//! Two-step forward-snapshot and weighted-adjoint evaluation for [`super::UattLossEvaluator`]
//! (`SPEC.md` §3.4.1), decoupling the shared [`MinPhaseErbletBank`] forward transform from
//! per-tier or hinge-folded reverse-mode VJP passes.

use crate::error::TrainError;
use crate::perceptual::erblet::ErbletStereoOutputs;
use crate::perceptual::rba::RBA_CELLS;

use super::super::config::{UattDomainRawLoss, UattLossBreakdown, UattLossWeights};
use super::super::terms_spectral::{
    eval_dyn_env_and_crest_vjp, eval_harm_fine_vjp, eval_ltas_and_rba_vjp,
    eval_phase_lock_and_oob_vjp, eval_skew_5view_vjp,
};
use super::super::terms_temporal::{
    eval_env_ot_and_sinkhorn_vjp, eval_fm_spin_vjp, eval_mod_am_and_bisp_vjp, eval_stereo_vjp,
};
use super::UattLossEvaluator;

/// Cached forward ERBlet outputs and unweighted `14`-term domain residuals for a single
/// `(model_l, model_r)` waveform, enabling subsequent [`UattLossEvaluator::eval_adjoint_from_snapshot`]
/// passes without re-running `MinPhaseErbletBank::forward_stereo`.
#[derive(Clone, Debug)]
pub struct UattForwardSnapshot {
    /// Exact unweighted scalar residuals across all `14` [`super::super::UattDomainRawLoss`] terms.
    pub raw: UattDomainRawLoss,
    /// Forward ERBlet + global FFT stereo outputs produced for `(model_l, model_r)`.
    pub erblet_out: ErbletStereoOutputs,
    /// Whether full `36`-band ERBlet subbands were populated in `erblet_out`.
    pub need_bands: bool,
    pub(super) ml: Vec<f64>,
    pub(super) mr: Vec<f64>,
}

fn validate_grad_slices(
    total_len: usize,
    grad_l_out: &mut Option<&mut [f64]>,
    grad_r_out: &mut Option<&mut [f64]>,
) -> Result<(), TrainError> {
    if let Some(gl) = grad_l_out.as_deref_mut() {
        if gl.len() != total_len {
            return Err(TrainError::InvalidDimensions {
                context: "UattLossEvaluator(grad_l)",
                expected: total_len,
                actual: gl.len(),
            });
        }
        gl.fill(0.0);
    }
    if let Some(gr) = grad_r_out.as_deref_mut() {
        if gr.len() != total_len {
            return Err(TrainError::InvalidDimensions {
                context: "UattLossEvaluator(grad_r)",
                expected: total_len,
                actual: gr.len(),
            });
        }
        gr.fill(0.0);
    }
    Ok(())
}

impl UattLossEvaluator {
    /// Evaluates active UATT terms and optional VJP against `erblet_out` (without overwriting `self.out`).
    pub(super) fn eval_terms_against_erblet_out(
        &mut self,
        erblet_out: &ErbletStereoOutputs,
        ml: &[f64],
        mr: &[f64],
        weights: &UattLossWeights,
        grad_l_out: Option<&mut [f64]>,
        grad_r_out: Option<&mut [f64]>,
    ) -> Result<UattLossBreakdown, TrainError> {
        if weights.is_mse_only() {
            let (raw_mse, mse) =
                self.eval_mse_only_term(ml, mr, weights.w_mse, grad_l_out, grad_r_out);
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
                raw: UattDomainRawLoss {
                    mse: raw_mse,
                    ..UattDomainRawLoss::default()
                },
                rba_weights: [0.0; RBA_CELLS],
            });
        }

        let need_grad = grad_l_out.is_some() || grad_r_out.is_some();
        let need_bands = weights.needs_bands();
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

        let (raw_phase, phase_lock, raw_oob, oob) = eval_phase_lock_and_oob_vjp(
            &self.cache,
            erblet_out,
            weights.w_phase_lock,
            weights.w_oob,
            if need_grad {
                Some(&mut self.grads)
            } else {
                None
            },
        );

        let ((raw_ltas, ltas_erb), (raw_rba, rba), rba_weights) = eval_ltas_and_rba_vjp(
            &self.bank,
            &self.cache,
            erblet_out,
            self.cfg.rba,
            (weights.w_ltas_erb, weights.w_rba),
            &mut self.rba_ws,
            if need_grad {
                Some(&mut self.grads)
            } else {
                None
            },
        )?;

        let (raw_harm, harm_fine) = eval_harm_fine_vjp(
            &self.cache,
            erblet_out,
            weights.w_harm_fine,
            if need_grad {
                Some(&mut self.grads)
            } else {
                None
            },
        );

        let (raw_skew, skew_5view) = eval_skew_5view_vjp(
            (&self.bank, &self.reg_bank),
            &self.cache,
            (ml, mr),
            erblet_out,
            weights.w_skew_5view,
            (&mut self.reg_ws, &mut self.erblet_ws.fft_ws),
            if need_grad {
                Some((&mut self.grads, &mut self.tmp_grad_l, &mut self.tmp_grad_r))
            } else {
                None
            },
        )?;

        let (raw_dyn, dyn_env) = eval_dyn_env_and_crest_vjp(
            &self.bank,
            &self.cache,
            (ml, mr),
            erblet_out,
            weights.w_dyn_env,
            if need_grad {
                Some((&mut self.grads, &mut self.tmp_grad_l, &mut self.tmp_grad_r))
            } else {
                None
            },
        );

        let ((raw_mod, mod_am), (raw_bisp, bispectrum)) = eval_mod_am_and_bisp_vjp(
            &self.bank,
            &self.cache,
            erblet_out,
            weights.w_mod_am,
            weights.w_bispectrum,
            if need_grad {
                Some(&mut self.grads)
            } else {
                None
            },
        )?;

        let (raw_fm, fm_spin) = eval_fm_spin_vjp(
            &self.bank,
            &self.cache,
            erblet_out,
            weights.w_fm_spin,
            if need_grad {
                Some(&mut self.grads)
            } else {
                None
            },
        );

        let (raw_stereo, stereo) = eval_stereo_vjp(
            &self.bank,
            &self.cache,
            erblet_out,
            weights.w_stereo,
            if need_grad {
                Some(&mut self.grads)
            } else {
                None
            },
        );

        let ((raw_env_ot, env_ot), (raw_tf, tf_sinkhorn)) = eval_env_ot_and_sinkhorn_vjp(
            &self.bank,
            &mut self.cache,
            erblet_out,
            Some(&self.tf_plan),
            (weights.w_env_ot, weights.w_tf_sinkhorn),
            if need_grad {
                Some(&mut self.grads)
            } else {
                None
            },
        )?;

        let (raw_mse, mse) = if weights.w_mse != 0.0 {
            let (raw_m, weighted_m) =
                self.eval_mse_weighted_scalar(ml, mr, weights.w_mse, need_grad);
            (raw_m, weighted_m)
        } else {
            (0.0, 0.0)
        };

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

        let total = phase_lock
            + ltas_erb
            + harm_fine
            + skew_5view
            + dyn_env
            + mod_am
            + bispectrum
            + fm_spin
            + stereo
            + env_ot
            + oob
            + rba
            + tf_sinkhorn
            + mse;

        Ok(UattLossBreakdown {
            phase_lock,
            ltas_erb,
            harm_fine,
            skew_5view,
            dyn_env,
            mod_am,
            bispectrum,
            fm_spin,
            stereo,
            env_ot,
            oob,
            rba,
            tf_sinkhorn,
            mse,
            total,
            raw: UattDomainRawLoss {
                phase_lock: raw_phase,
                ltas_erb: raw_ltas,
                harm_fine: raw_harm,
                skew_5view: raw_skew,
                dyn_env: raw_dyn,
                mod_am: raw_mod,
                bispectrum: raw_bisp,
                fm_spin: raw_fm,
                stereo: raw_stereo,
                env_ot: raw_env_ot,
                oob: raw_oob,
                rba: raw_rba,
                tf_sinkhorn: raw_tf,
                mse: raw_mse,
            },
            rba_weights,
        })
    }

    /// Runs the shared forward `MinPhaseErbletBank` transform once for `(model_l, model_r)` and
    /// computes the unweighted `raw` domain residuals into a reusable [`UattForwardSnapshot`].
    pub fn eval_forward_snapshot(
        &mut self,
        model_l: &[f64],
        model_r: &[f64],
        need_bands: bool,
    ) -> Result<UattForwardSnapshot, TrainError> {
        if model_l.len() != self.total_len || model_r.len() != self.total_len {
            return Err(TrainError::InvalidDimensions {
                context: "UattLossEvaluator::eval_forward_snapshot(signal)",
                expected: self.total_len,
                actual: model_l.len().min(model_r.len()),
            });
        }
        let ml_slice = &model_l[self.warmup..self.total_len];
        let mr_slice = &model_r[self.warmup..self.total_len];
        let mut erblet_out = ErbletStereoOutputs::new(&self.bank);
        if need_bands {
            self.bank
                .forward_stereo(ml_slice, mr_slice, &mut self.erblet_ws, &mut erblet_out)?;
        } else {
            self.bank.forward_global_stereo(
                ml_slice,
                mr_slice,
                &mut self.erblet_ws,
                &mut erblet_out,
            )?;
        }
        let probe_weights = UattLossWeights {
            w_phase_lock: 1.0,
            w_oob: 1.0,
            w_harm_fine: 1.0,
            w_skew_5view: 1.0,
            w_mse: 1.0,
            w_ltas_erb: if need_bands { 1.0 } else { 0.0 },
            w_dyn_env: if need_bands { 1.0 } else { 0.0 },
            w_mod_am: if need_bands { 1.0 } else { 0.0 },
            w_bispectrum: if need_bands { 1.0 } else { 0.0 },
            w_fm_spin: if need_bands { 1.0 } else { 0.0 },
            w_stereo: if need_bands { 1.0 } else { 0.0 },
            w_env_ot: if need_bands { 1.0 } else { 0.0 },
            w_rba: if need_bands { 1.0 } else { 0.0 },
            w_tf_sinkhorn: if need_bands { 1.0 } else { 0.0 },
        };
        let bd = self.eval_terms_against_erblet_out(
            &erblet_out,
            ml_slice,
            mr_slice,
            &probe_weights,
            None,
            None,
        )?;
        Ok(UattForwardSnapshot {
            raw: bd.raw,
            erblet_out,
            need_bands,
            ml: ml_slice.to_vec(),
            mr: mr_slice.to_vec(),
        })
    }

    /// Evaluates weighted objective breakdown and optional reverse-mode time gradients directly
    /// from a precomputed [`UattForwardSnapshot`], avoiding a second `MinPhaseErbletBank` forward.
    pub fn eval_adjoint_from_snapshot(
        &mut self,
        snapshot: &UattForwardSnapshot,
        weights: &UattLossWeights,
        mut grad_l_out: Option<&mut [f64]>,
        mut grad_r_out: Option<&mut [f64]>,
    ) -> Result<UattLossBreakdown, TrainError> {
        if snapshot.ml.len() != self.sig_len || snapshot.mr.len() != self.sig_len {
            return Err(TrainError::InvalidDimensions {
                context: "UattLossEvaluator::eval_adjoint_from_snapshot(snapshot)",
                expected: self.sig_len,
                actual: snapshot.ml.len().min(snapshot.mr.len()),
            });
        }
        if weights.needs_bands() && !snapshot.need_bands {
            return Err(TrainError::InvalidDimensions {
                context: "UattLossEvaluator::eval_adjoint_from_snapshot(need_bands)",
                expected: 1,
                actual: 0,
            });
        }
        validate_grad_slices(self.total_len, &mut grad_l_out, &mut grad_r_out)?;
        let ml = snapshot.ml.clone();
        let mr = snapshot.mr.clone();
        self.eval_terms_against_erblet_out(
            &snapshot.erblet_out,
            &ml,
            &mr,
            weights,
            grad_l_out,
            grad_r_out,
        )
    }
}

#[cfg(test)]
mod tests {
    use core::f64::consts::PI;

    use crate::perceptual::loss::evaluator::make_asym_stereo_clip;
    use crate::perceptual::loss::{UattLossConfig, UattLossEvaluator, UattLossWeights};

    #[test]
    fn test_two_step_snapshot_matches_eval_and_adjoint_to_machine_precision() {
        let n = 2_048_usize;
        let sr = 48_000.0_f64;
        let (dry, tl, tr) = make_asym_stereo_clip(n, sr, 0.78, 0.21);
        let ml: Vec<f64> = tl
            .iter()
            .enumerate()
            .map(|(i, &v)| 0.91 * v + 0.04 * (2.0 * PI * 1_120.0 * (i as f64) / sr).sin())
            .collect();
        let mr: Vec<f64> = tr
            .iter()
            .enumerate()
            .map(|(i, &v)| 1.07 * v - 0.03 * (2.0 * PI * 890.0 * (i as f64) / sr).cos())
            .collect();

        let cfg = UattLossConfig {
            sample_rate_hz: sr,
            warmup: 64,
            ..UattLossConfig::default()
        };
        let mut eval = UattLossEvaluator::new(&dry, &tl, &tr, cfg).expect("eval");
        let w = UattLossWeights::homotopy_at(0.85);

        let mut ref_gl = vec![0.0_f64; n];
        let mut ref_gr = vec![0.0_f64; n];
        let bd_ref = eval
            .eval_and_adjoint(&ml, &mr, &w, Some(&mut ref_gl), Some(&mut ref_gr))
            .expect("ref");

        let snap = eval.eval_forward_snapshot(&ml, &mr, true).expect("snap");
        let mut snap_gl = vec![0.0_f64; n];
        let mut snap_gr = vec![0.0_f64; n];
        let bd_snap = eval
            .eval_adjoint_from_snapshot(&snap, &w, Some(&mut snap_gl), Some(&mut snap_gr))
            .expect("snap adjoint");

        assert!((bd_ref.total - bd_snap.total).abs() <= 1.0e-12);
        assert!((bd_ref.raw.ltas_erb - snap.raw.ltas_erb).abs() <= 1.0e-12);
        assert!((bd_ref.raw.mod_am - snap.raw.mod_am).abs() <= 1.0e-12);
        let max_g_diff = ref_gl
            .iter()
            .zip(&snap_gl)
            .chain(ref_gr.iter().zip(&snap_gr))
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_g_diff <= 1.0e-12,
            "two-step snapshot gradient diverged: max_g_diff={max_g_diff:.3e}"
        );
    }
}
