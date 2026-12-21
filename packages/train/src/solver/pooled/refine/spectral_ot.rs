//! Cycle-skipping-free 1-D `Spectral-OT` pre-lock for modulated/aliased pooled `{T_mod, P, Q}`
//! coordinates (`ADR-0030`, `ref[train.pipeline.offline-attention]`,
//! `ref[train.pipeline.backbone-trajectory-opt]`).
//!
//! Strictly gated on `mod_detected || zoh_detected` (`Op-T` LFO/ramp, `Op-P` quadrature phasors,
//! or `Op-N[Pre]` ZOH sample-rate clock) so non-modulated LTI/static rigs incur zero overhead.

use crate::error::TrainError;
use crate::perceptual::env_ot::{SPECTRAL_OT_NUM_BINS, SpectralOtPlan};
use crate::solver::booster::EmpiricalFisherLbfgs;
use crate::solver::eval::{SonaV5EvalConfig, eval_v5_model_chunked_bptt, eval_v5_model_forward};
use crate::solver::model::{SonaV5ModelF64, StereoTrainingPairs};

use super::coords::{
    PooledTpqMask, TpqCoordKind, pack_pooled_tpq_params, unpack_pooled_tpq_params,
};
use super::pullback::pack_pooled_tpq_grads;

/// Returns `true` when `mask` has an active modulation carrier/LFO/ramp (`mod_detected`) or
/// active `Op-N[Pre]` ZOH clock (`zoh_detected`), gating 1-D `Spectral-OT` pre-lock strictly on
/// frequency-migrating/aliasing rigs (`ADR-0030`, `ref[train.pipeline.offline-attention]`).
#[must_use]
pub const fn is_spectral_ot_gated_on(mask: PooledTpqMask) -> bool {
    let mod_detected =
        mask.quad_lfo_mask != 0 || mask.quad_ramp_mask != 0 || mask.active_phasors_mask != 0;
    let zoh_detected = mask.q_has_zoh_rate;
    mod_detected || zoh_detected
}

/// Summary returned by [`refine_pooled_tpq_spectral_ot_prelock`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpectralOtPrelockResult {
    /// `true` when `mod_detected || zoh_detected` activated the `Spectral-OT` pre-lock.
    pub gated_on: bool,
    /// Initial 1-D `Spectral-OT` Wasserstein-1 distance before pre-lock.
    pub initial_spectral_ot: f64,
    /// Final 1-D `Spectral-OT` Wasserstein-1 distance after pre-lock (`<= initial_spectral_ot`).
    pub final_spectral_ot: f64,
    /// Number of accepted `L-BFGS` descent steps.
    pub accepted_steps: usize,
}

/// Runs up to `max_steps` exact-BPTT Empirical-Fisher `L-BFGS` steps minimizing 1-D `Spectral-OT`
/// Wasserstein-1 distance over post-warmup audio to pull perturbed `Op-T` LFO/ramp, `Op-P`
/// quadrature phasor, and `Op-N[Pre]` ZOH clock frequencies smoothly across Dirichlet side-lobes
/// without cycle skipping. Strictly gated on `mod_detected || zoh_detected`.
pub fn refine_pooled_tpq_spectral_ot_prelock(
    model: &mut SonaV5ModelF64,
    mask: PooledTpqMask,
    audio: StereoTrainingPairs<'_>,
    eval_cfg: &SonaV5EvalConfig,
    warmup_frames: usize,
    max_steps: usize,
) -> Result<SpectralOtPrelockResult, TrainError> {
    if !is_spectral_ot_gated_on(mask) || max_steps == 0 {
        return Ok(SpectralOtPrelockResult {
            gated_on: false,
            initial_spectral_ot: 0.0,
            final_spectral_ot: 0.0,
            accepted_steps: 0,
        });
    }

    let n = audio.aligned_len();
    let w_start = warmup_frames.min(n.saturating_sub(64));
    let active_len = n.saturating_sub(w_start);
    if active_len < 64 {
        return Ok(SpectralOtPrelockResult {
            gated_on: false,
            initial_spectral_ot: 0.0,
            final_spectral_ot: 0.0,
            accepted_steps: 0,
        });
    }

    let (mut x, lo, hi, kinds) = pack_pooled_tpq_params(model, mask);
    let dim = x.len();
    if dim == 0 {
        return Ok(SpectralOtPrelockResult {
            gated_on: true,
            initial_spectral_ot: 0.0,
            final_spectral_ot: 0.0,
            accepted_steps: 0,
        });
    }

    let n_fft = active_len.next_power_of_two().clamp(256, 2_048);
    let sot_plan =
        SpectralOtPlan::new(n_fft, eval_cfg.sample_rate_hz, SPECTRAL_OT_NUM_BINS, 1.0e-4)?;

    let eval_sot = |m_cand: &SonaV5ModelF64,
                    need_grad: bool|
     -> Result<(f64, Vec<f64>), TrainError> {
        let fwd = eval_v5_model_forward(m_cand, audio.in_l, audio.in_r, eval_cfg)?;
        let mut adj_l = vec![0.0_f64; n];
        let mut adj_r = vec![0.0_f64; n];
        let loss_l = sot_plan.loss_and_vjp(
            &fwd.out_l[w_start..n],
            &audio.target_l[w_start..n],
            need_grad.then_some(&mut adj_l[w_start..n]),
        )?;
        let loss_r = if mask.is_stereo {
            sot_plan.loss_and_vjp(
                &fwd.out_r[w_start..n],
                &audio.target_r[w_start..n],
                need_grad.then_some(&mut adj_r[w_start..n]),
            )?
        } else {
            0.0
        };
        let total = if mask.is_stereo {
            0.5 * (loss_l + loss_r)
        } else {
            loss_l
        };
        if !need_grad {
            return Ok((total, Vec::new()));
        }
        if mask.is_stereo {
            for i in w_start..n {
                adj_l[i] *= 0.5;
                adj_r[i] *= 0.5;
            }
        }
        let bptt =
            eval_v5_model_chunked_bptt(m_cand, audio.in_l, audio.in_r, &adj_l, &adj_r, eval_cfg)?;
        let mut g = pack_pooled_tpq_grads(m_cand, &bptt.grads, mask);
        for k in 0..dim {
            if kinds[k] == TpqCoordKind::QuantizerBitDepth {
                g[k] = 0.0;
            }
        }
        Ok((total, g))
    };

    let mut cur_model = model.clone();
    unpack_pooled_tpq_params(&mut cur_model, mask, &x);
    let (initial_sot, mut cur_grad) = eval_sot(&cur_model, true)?;
    let mut cur_loss = initial_sot;
    let mut best_loss = initial_sot;
    let mut best_x = x.clone();
    let mut opt = EmpiricalFisherLbfgs::new(dim);
    let mut accepted_steps = 0_usize;

    for _step in 0..max_steps {
        let g_norm = cur_grad.iter().map(|v| v * v).sum::<f64>().sqrt();
        if !g_norm.is_finite() || g_norm <= 1.0e-12 {
            break;
        }
        let mut dir = opt.compute_direction(&cur_grad);
        // Cap per-step coordinate displacement to avoid jumping out of band in one step.
        let max_d = dir.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        if max_d > 1.5 {
            let s = 1.5 / max_d;
            for d in &mut dir {
                *d *= s;
            }
        }
        let mut alpha = 1.0_f64;
        let mut accepted = false;
        let mut x_next = vec![0.0_f64; dim];
        for _ls in 0..8 {
            for k in 0..dim {
                x_next[k] = (x[k] + alpha * dir[k]).clamp(lo[k], hi[k]);
            }
            let mut m_try = cur_model.clone();
            unpack_pooled_tpq_params(&mut m_try, mask, &x_next);
            let (loss_try, _) = eval_sot(&m_try, false)?;
            if loss_try.is_finite() && loss_try < cur_loss {
                let (loss_full, new_grad) = eval_sot(&m_try, true)?;
                let s_vec: Vec<f64> = (0..dim).map(|k| x_next[k] - x[k]).collect();
                let y_vec: Vec<f64> = (0..dim).map(|k| new_grad[k] - cur_grad[k]).collect();
                opt.record_curvature(s_vec, y_vec);
                x = x_next;
                cur_model = m_try;
                cur_loss = loss_full;
                cur_grad = new_grad;
                if cur_loss < best_loss {
                    best_loss = cur_loss;
                    best_x = x.clone();
                }
                accepted_steps += 1;
                accepted = true;
                break;
            }
            alpha *= 0.45;
        }
        if !accepted {
            break;
        }
    }

    unpack_pooled_tpq_params(model, mask, &best_x);
    Ok(SpectralOtPrelockResult {
        gated_on: true,
        initial_spectral_ot: initial_sot,
        final_spectral_ot: best_loss,
        accepted_steps,
    })
}

#[cfg(test)]
mod tests {
    use core::f64::consts::TAU;

    use dnam_vm::Tier;
    use dnam_vm::bin::DNBN_FLAG_SINGLE_INPUT;

    use super::*;

    #[test]
    fn test_spectral_ot_prelock_gates_off_on_static_and_locks_perturbed_phasor_without_cycle_skip()
    {
        let sr = 48_000.0;
        let n = 1_024_usize;
        let dry: Vec<f64> = (0..n)
            .map(|i| {
                let t = (i as f64) / sr;
                0.5 * (TAU * 440.0 * t).sin() + 0.25 * (TAU * 710.0 * t).sin()
            })
            .collect();
        let eval_cfg = SonaV5EvalConfig {
            tier: Tier::Lite,
            sample_rate_hz: sr,
            oversample_factor: 1,
            ..SonaV5EvalConfig::default()
        };

        // 1) Static non-modulated model must stay strictly gated off (`gated_on == false`).
        let mut static_model = SonaV5ModelF64::new(sr);
        static_model.oversample_factor = 1;
        static_model.header_flags = DNBN_FLAG_SINGLE_INPUT;
        let static_mask = PooledTpqMask::from_model(&static_model, Tier::Lite, false, n);
        assert!(!is_spectral_ot_gated_on(static_mask));
        let static_res = refine_pooled_tpq_spectral_ot_prelock(
            &mut static_model,
            static_mask,
            StereoTrainingPairs {
                in_l: &dry,
                in_r: &dry,
                target_l: &dry,
                target_r: &dry,
            },
            &eval_cfg,
            32,
            8,
        )
        .unwrap();
        assert!(!static_res.gated_on && static_res.accepted_steps == 0);

        // 2) Active Op-T modulated chorus with perturbed delay/LFO rate triggers `mod_detected`
        //    and descends cleanly under 1-D Spectral-OT pre-lock.
        let mut true_model = SonaV5ModelF64::new(sr);
        true_model.oversample_factor = 1;
        true_model.header_flags = DNBN_FLAG_SINGLE_INPUT;
        true_model.g_di_lr = [0.65, 0.65];
        true_model.temporal_route.quad_uin_send = 1.0;
        true_model.transport_quads[0].delay_samples = [92.0, 118.0, 142.0, 170.0];
        true_model.transport_quads[0].lfo_rate_hz = 3.2;
        true_model.transport_quads[0].lfo_depths = [6.0, 0.0, 0.0, 0.0];
        true_model.transport_quads[0].g_loop = 0.25;
        true_model.transport_quads[0].input_gains = [0.75, 0.0, 0.0, 0.0];
        true_model.transport_quads[0].wet_tap_l = [0.55, 0.0, 0.0, 0.0];
        true_model.transport_quads[0].wet_tap_r = [0.55, 0.0, 0.0, 0.0];

        let target = eval_v5_model_forward(&true_model, &dry, &dry, &eval_cfg).unwrap();
        let mut seed_model = true_model.clone();
        seed_model.transport_quads[0].delay_samples[0] = 68.0;
        seed_model.transport_quads[0].lfo_rate_hz = 1.6;
        let mask = PooledTpqMask::from_model(&seed_model, Tier::Lite, false, n);
        assert!(is_spectral_ot_gated_on(mask));
        let res = refine_pooled_tpq_spectral_ot_prelock(
            &mut seed_model,
            mask,
            StereoTrainingPairs {
                in_l: &dry,
                in_r: &dry,
                target_l: &target.out_l,
                target_r: &target.out_r,
            },
            &eval_cfg,
            32,
            12,
        )
        .unwrap();
        assert!(res.gated_on && res.accepted_steps > 0);
        assert!(
            res.final_spectral_ot < res.initial_spectral_ot * 0.75,
            "Spectral-OT pre-lock failed to reduce transport loss: {res:?}"
        );

        // 3) Edge guards: `max_iters == 0`, too-short active window, and stereo `is_stereo: true`.
        let zero_it = refine_pooled_tpq_spectral_ot_prelock(
            &mut seed_model,
            mask,
            StereoTrainingPairs {
                in_l: &dry,
                in_r: &dry,
                target_l: &target.out_l,
                target_r: &target.out_r,
            },
            &eval_cfg,
            32,
            0,
        )
        .unwrap();
        assert!(!zero_it.gated_on && zero_it.accepted_steps == 0);

        let short_res = refine_pooled_tpq_spectral_ot_prelock(
            &mut seed_model,
            mask,
            StereoTrainingPairs {
                in_l: &dry[..40],
                in_r: &dry[..40],
                target_l: &target.out_l[..40],
                target_r: &target.out_r[..40],
            },
            &eval_cfg,
            32,
            4,
        )
        .unwrap();
        assert!(!short_res.gated_on && short_res.accepted_steps == 0);

        let mut stereo_seed = true_model.clone();
        stereo_seed.transport_quads[0].delay_samples[0] = 74.0;
        let stereo_mask = PooledTpqMask::from_model(&stereo_seed, Tier::Lite, true, n);
        let stereo_res = refine_pooled_tpq_spectral_ot_prelock(
            &mut stereo_seed,
            stereo_mask,
            StereoTrainingPairs {
                in_l: &dry,
                in_r: &dry,
                target_l: &target.out_l,
                target_r: &target.out_r,
            },
            &eval_cfg,
            32,
            4,
        )
        .unwrap();
        assert!(
            stereo_res.gated_on && stereo_res.final_spectral_ot <= stereo_res.initial_spectral_ot
        );
    }
}
