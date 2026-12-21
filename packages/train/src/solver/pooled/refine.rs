//! Multi-horizon Dirichlet continuation + multi-scale coordinate search + Empirical-Fisher
//! `L-BFGS` analytical BPTT refinement over active pooled `{T_mod, P, Q}` continuous parameters,
//! interleaved with `< 0.5 ms` closed-form `VarPro` `[W_ro, G_di]` Cholesky projection
//! (`ADR-0030`, `ref[train.pipeline.backbone-trajectory-opt]`,
//! `ref[train.pipeline.nested-varpro-schur]`).

mod coords;
mod pullback;
mod spectral_ot;
mod zoh_lock;

use dnam_vm::Tier;

use crate::error::TrainError;
use crate::solver::booster::EmpiricalFisherLbfgs;
use crate::solver::eval::{SonaV5EvalConfig, eval_v5_model_chunked_bptt, eval_v5_model_forward};
use crate::solver::model::{SonaV5ModelF64, StereoTrainingPairs};
use crate::solver::varpro::{PreweightedVarProContext, pack_model_readout_weights, tier_basis_dim};
use zoh_lock::{
    propose_beta_q_candidates_direct_op_n_pre, propose_zoh_clock_candidates_direct_op_n_pre,
    zoh_rate_coord_index,
};

pub use coords::{PooledTpqMask, TpqCoordKind, pack_pooled_tpq_params, unpack_pooled_tpq_params};
pub use pullback::pack_pooled_tpq_grads;
pub use spectral_ot::{
    SpectralOtPrelockResult, is_spectral_ot_gated_on, refine_pooled_tpq_spectral_ot_prelock,
};
pub use zoh_lock::detect_bulk_io_lag;

/// Configuration for pooled `{T_mod, P, Q}` continuous coordinate refinement.
#[derive(Clone, Copy, Debug)]
pub struct PooledRefineConfig {
    /// Active quality tier (`Tier::Lite` canonical).
    pub tier: Tier,
    /// Stereo channel independence flag.
    pub is_stereo: bool,
    /// Warmup frames excluded from Zone+ERB `VarPro` objective (`64` default).
    pub warmup_frames: usize,
    /// Relative `VarPro` Cholesky ridge (`1e-6` default).
    pub ridge_rel: f64,
    /// Empirical phase coherence (`> 0.15` enables `36`-ERB whitening).
    pub mean_gamma_phase_sq: f64,
    /// Number of multi-scale finite-step coordinate search passes over oscillatory/staircase coords.
    pub finite_step_rounds: usize,
    /// Number of analytical BPTT Empirical-Fisher `L-BFGS` refinement iterations.
    pub lbfgs_steps: usize,
    /// Re-project `[W_ro, G_di]` in closed form via `VarPro` on every affine-linear evaluation.
    pub project_readout_varpro: bool,
}

impl Default for PooledRefineConfig {
    fn default() -> Self {
        Self {
            tier: Tier::Lite,
            is_stereo: false,
            warmup_frames: 64,
            ridge_rel: 1.0e-6,
            mean_gamma_phase_sq: 0.95,
            finite_step_rounds: 2,
            lbfgs_steps: 32,
            project_readout_varpro: true,
        }
    }
}

/// Summary returned by [`refine_pooled_tpq_coordinates`].
#[derive(Clone, Copy, Debug)]
pub struct PooledRefineResult {
    /// Number of active `{T_mod, P, Q}` coordinates optimized.
    pub active_dim: usize,
    /// Initial Zone+ERB `VarPro` objective before refinement.
    pub initial_vp_loss: f64,
    /// Final Zone+ERB `VarPro` objective after refinement (`<= initial_vp_loss`).
    pub final_vp_loss: f64,
    /// Number of accepted outer coordinate + `L-BFGS` updates.
    pub accepted_updates: usize,
}

/// Refines active pooled `{T_mod, P, Q}` continuous parameters on `model` via:
/// 1. Multi-horizon Dirichlet continuation (`96 -> 384 -> full N` active frames) on oscillatory
///    clock/carrier/delay coordinates so multi-cycle phase accumulators enter the global main lobe,
/// 2. Multi-scale 1-D finite-step coordinate search across oscillatory & staircase coordinates, and
/// 3. Analytical BPTT Empirical-Fisher `L-BFGS` interleaved with closed-form `VarPro` readout
///    Cholesky projection (plus smooth-subspace polish when high-frequency clock curvature stalls).
pub fn refine_pooled_tpq_coordinates(
    model: &mut SonaV5ModelF64,
    audio: StereoTrainingPairs<'_>,
    eval_cfg: &SonaV5EvalConfig,
    cfg: &PooledRefineConfig,
) -> Result<PooledRefineResult, TrainError> {
    let n = audio.aligned_len();
    let mask = PooledTpqMask::from_model(model, cfg.tier, cfg.is_stereo, n);
    let (mut x, lo, hi, kinds) = pack_pooled_tpq_params(model, mask);
    let dim = x.len();

    let unlock_col = match cfg.tier {
        Tier::Lite => 0,
        Tier::Full => tier_basis_dim(Tier::Lite),
        Tier::Pro => tier_basis_dim(Tier::Full),
        Tier::Ultra => tier_basis_dim(Tier::Pro),
    };
    let vp_ctx = PreweightedVarProContext::build(
        audio,
        eval_cfg.sample_rate_hz,
        cfg.warmup_frames,
        cfg.ridge_rel,
        cfg.mean_gamma_phase_sq,
        unlock_col,
    )?;

    let affine_readout =
        cfg.project_readout_varpro && !mask.q_has_post_mix && mask.active_quads_mask == 0;
    if cfg.project_readout_varpro {
        let (wl0, wr0) = pack_model_readout_weights(model, eval_cfg.tier);
        let all_zero = wl0.iter().all(|&v| v == 0.0) && wr0.iter().all(|&v| v == 0.0);
        if affine_readout || all_zero {
            let _ =
                vp_ctx.project_readout_exact_cholesky(model, audio.in_l, audio.in_r, eval_cfg)?;
            x = pack_pooled_tpq_params(model, mask).0;
        }
    }
    let init_eval = eval_tpq_candidate(model, mask, &x, audio, eval_cfg, &vp_ctx, affine_readout)?;
    if dim == 0 {
        return Ok(PooledRefineResult {
            active_dim: 0,
            initial_vp_loss: init_eval.0,
            final_vp_loss: init_eval.0,
            accepted_updates: 0,
        });
    }

    let initial_vp_loss = init_eval.0;
    let mut best_loss = initial_vp_loss;
    let mut best_x = x;
    *model = init_eval.1;
    let mut accepted_updates = 0_usize;

    // 0. Cycle-skipping-free 1-D Spectral-OT pre-lock strictly gated on `mod_detected || zoh_detected`.
    if cfg.lbfgs_steps > 0 && is_spectral_ot_gated_on(mask) {
        let mut m_sot = model.clone();
        if let Ok(sot_res) = refine_pooled_tpq_spectral_ot_prelock(
            &mut m_sot,
            mask,
            audio,
            eval_cfg,
            cfg.warmup_frames,
            10,
        ) && sot_res.accepted_steps > 0
        {
            let x_sot = pack_pooled_tpq_params(&m_sot, mask).0;
            if let Ok((loss_sot, m_eval, _, _)) = eval_tpq_candidate(
                model,
                mask,
                &x_sot,
                audio,
                eval_cfg,
                &vp_ctx,
                affine_readout,
            ) && loss_sot.is_finite()
                && loss_sot < best_loss
            {
                best_loss = loss_sot;
                best_x = x_sot;
                *model = m_eval;
                accepted_updates += 1;
            }
        }
    }

    // 1. Direct scalar `OpNPreResolved` multi-horizon ZOH clock + staircase bit-depth lock when
    //    `PooledBusQ` is active: evaluates the exact 1-channel ZOH + quantizer operator against
    //    the dry-orthogonalized target residual in `< 2 ms`, jumping across Dirichlet side-lobes
    //    and incommensurate non-integer bit-depth barriers without 25-column VarPro overfitting.
    if cfg.finite_step_rounds > 0
        && mask.q_has_zoh_rate
        && let Some(zoh_k) = zoh_rate_coord_index(mask, &kinds)
    {
        for cand_uk in propose_zoh_clock_candidates_direct_op_n_pre(
            model,
            audio,
            eval_cfg.sample_rate_hz,
            cfg.warmup_frames,
            (lo[zoh_k], hi[zoh_k]),
        ) {
            let mut x_tr = best_x.clone();
            x_tr[zoh_k] = cand_uk;
            let (loss_tr, m_tr, _, _) =
                eval_tpq_candidate(model, mask, &x_tr, audio, eval_cfg, &vp_ctx, affine_readout)?;
            if loss_tr.is_finite() && loss_tr < best_loss {
                best_loss = loss_tr;
                best_x = x_tr;
                *model = m_tr;
                accepted_updates += 1;
            }
        }
    }
    if cfg.finite_step_rounds > 0
        && mask.q_has_beta_q
        && let Some(beta_k) = kinds
            .iter()
            .position(|&k| k == TpqCoordKind::QuantizerBitDepth)
    {
        for cand_uk in propose_beta_q_candidates_direct_op_n_pre(
            model,
            audio,
            eval_cfg.sample_rate_hz,
            cfg.warmup_frames,
            (lo[beta_k], hi[beta_k]),
        ) {
            let mut x_tr = best_x.clone();
            x_tr[beta_k] = cand_uk;
            let (loss_tr, m_tr, _, _) =
                eval_tpq_candidate(model, mask, &x_tr, audio, eval_cfg, &vp_ctx, affine_readout)?;
            if loss_tr.is_finite() && loss_tr < best_loss {
                best_loss = loss_tr;
                best_x = x_tr;
                *model = m_tr;
                accepted_updates += 1;
            }
        }
    }

    // 2. Multi-scale 1-D finite-step coordinate search over oscillatory rates/lags & bit-depth.
    let probe_scales: &[f64] = &[1.20, 0.50, 0.20, 0.08, 0.03, 0.01, 0.003, 0.001];
    for round in 0..cfg.finite_step_rounds {
        let round_shrink = 0.6_f64.powi(round as i32);
        for k in 0..dim {
            if kinds[k] == TpqCoordKind::SmoothContinuous {
                continue;
            }
            for &base_step in probe_scales {
                let step = base_step * round_shrink;
                for sign in [-1.0_f64, 1.0] {
                    let mut walks = 0_usize;
                    while walks < 3 {
                        let cand_uk = (best_x[k] + sign * step).clamp(lo[k], hi[k]);
                        if (cand_uk - best_x[k]).abs() <= 1.0e-12 {
                            break;
                        }
                        let mut x_tr = best_x.clone();
                        x_tr[k] = cand_uk;
                        let (loss_tr, m_tr, _, _) = eval_tpq_candidate(
                            model,
                            mask,
                            &x_tr,
                            audio,
                            eval_cfg,
                            &vp_ctx,
                            affine_readout,
                        )?;
                        if loss_tr.is_finite() && loss_tr < best_loss {
                            best_loss = loss_tr;
                            best_x = x_tr;
                            *model = m_tr;
                            accepted_updates += 1;
                            walks += 1;
                        } else {
                            break;
                        }
                    }
                }
            }
        }
    }

    // 3. Analytical BPTT Empirical-Fisher L-BFGS polish followed by fine 1-D staircase/rate polish.
    if cfg.lbfgs_steps > 0 {
        run_tpq_lbfgs_polish(
            model,
            mask,
            (&mut best_x, &lo, &hi, &kinds),
            (&mut best_loss, &mut accepted_updates),
            audio,
            eval_cfg,
            (&vp_ctx, affine_readout, cfg.lbfgs_steps),
        )?;
        for k in 0..dim {
            if kinds[k] == TpqCoordKind::SmoothContinuous {
                continue;
            }
            for &step in &[0.08, 0.025, 0.008, 0.0025] {
                for sign in [-1.0_f64, 1.0] {
                    let cand_uk = (best_x[k] + sign * step).clamp(lo[k], hi[k]);
                    if (cand_uk - best_x[k]).abs() <= 1.0e-12 {
                        continue;
                    }
                    let mut x_tr = best_x.clone();
                    x_tr[k] = cand_uk;
                    let (loss_tr, m_tr, _, _) = eval_tpq_candidate(
                        model,
                        mask,
                        &x_tr,
                        audio,
                        eval_cfg,
                        &vp_ctx,
                        affine_readout,
                    )?;
                    if loss_tr.is_finite() && loss_tr < best_loss {
                        best_loss = loss_tr;
                        best_x = x_tr;
                        *model = m_tr;
                        accepted_updates += 1;
                    }
                }
            }
        }
    }

    unpack_pooled_tpq_params(model, mask, &best_x);
    if affine_readout {
        let proj =
            vp_ctx.project_readout_exact_cholesky(model, audio.in_l, audio.in_r, eval_cfg)?;
        best_loss = best_loss.min(proj.vp_loss);
    }

    Ok(PooledRefineResult {
        active_dim: dim,
        initial_vp_loss,
        final_vp_loss: best_loss,
        accepted_updates,
    })
}

fn run_tpq_lbfgs_polish(
    model: &mut SonaV5ModelF64,
    mask: PooledTpqMask,
    coords: (&mut Vec<f64>, &[f64], &[f64], &[TpqCoordKind]),
    state: (&mut f64, &mut usize),
    audio: StereoTrainingPairs<'_>,
    eval_cfg: &SonaV5EvalConfig,
    opt_cfg: (&PreweightedVarProContext, bool, usize),
) -> Result<(), TrainError> {
    let (best_x, lo, hi, kinds) = coords;
    let (best_loss, accepted_updates) = state;
    let (vp_ctx, affine_readout, lbfgs_steps) = opt_cfg;
    let dim = best_x.len();
    let n = audio.aligned_len();
    let mut x = best_x.clone();
    let mut opt = EmpiricalFisherLbfgs::new(dim);
    let mut adj_l = vec![0.0_f64; n];
    let mut adj_r = vec![0.0_f64; n];
    let (mut cur_loss, m0, out_l, out_r) =
        eval_tpq_candidate(model, mask, &x, audio, eval_cfg, vp_ctx, affine_readout)?;
    *model = m0;
    let cur_grad = compute_tpq_grad(
        model,
        mask,
        (&out_l, &out_r),
        audio,
        eval_cfg,
        vp_ctx,
        (&mut adj_l, &mut adj_r),
    )?;

    let zoh_k_opt = zoh_rate_coord_index(mask, kinds);
    let clock_metric = (12.0 / (n.max(64) as f64)).clamp(0.004, 0.15);
    let metric_w: Vec<f64> = (0..dim)
        .map(|k| match kinds[k] {
            TpqCoordKind::QuantizerBitDepth => 0.0,
            TpqCoordKind::OscillatoryRateOrLag if Some(k) == zoh_k_opt => clock_metric,
            TpqCoordKind::OscillatoryRateOrLag | TpqCoordKind::SmoothContinuous => 1.0,
        })
        .collect();
    let mut scaled_grad: Vec<f64> = (0..dim).map(|k| cur_grad[k] * metric_w[k]).collect();

    for _step in 0..lbfgs_steps {
        let dir_scaled = opt.compute_direction(&scaled_grad);
        let dir: Vec<f64> = (0..dim).map(|k| dir_scaled[k] * metric_w[k]).collect();
        let mut alpha = 1.0_f64;
        let mut accepted = false;
        let mut x_next = vec![0.0_f64; dim];
        for _ls in 0..10 {
            for k in 0..dim {
                x_next[k] = (x[k] + alpha * dir[k]).clamp(lo[k], hi[k]);
            }
            let (loss_tr, m_tr, ol_tr, or_tr) = eval_tpq_candidate(
                model,
                mask,
                &x_next,
                audio,
                eval_cfg,
                vp_ctx,
                affine_readout,
            )?;
            if loss_tr.is_finite() && loss_tr < cur_loss {
                let new_grad = compute_tpq_grad(
                    &m_tr,
                    mask,
                    (&ol_tr, &or_tr),
                    audio,
                    eval_cfg,
                    vp_ctx,
                    (&mut adj_l, &mut adj_r),
                )?;
                let new_scaled: Vec<f64> = (0..dim).map(|k| new_grad[k] * metric_w[k]).collect();
                let s_vec: Vec<f64> = (0..dim)
                    .map(|k| {
                        if metric_w[k] > 0.0 {
                            (x_next[k] - x[k]) / metric_w[k]
                        } else {
                            0.0
                        }
                    })
                    .collect();
                let y_vec: Vec<f64> = (0..dim).map(|k| new_scaled[k] - scaled_grad[k]).collect();
                opt.record_curvature(s_vec, y_vec);
                x = x_next;
                cur_loss = loss_tr;
                scaled_grad = new_scaled;
                if cur_loss < *best_loss {
                    *best_loss = cur_loss;
                    *best_x = x.clone();
                    *model = m_tr;
                    *accepted_updates += 1;
                }
                accepted = true;
                break;
            }
            alpha *= 0.40;
        }
        if !accepted {
            break;
        }
    }
    Ok(())
}

fn eval_tpq_candidate(
    template: &SonaV5ModelF64,
    mask: PooledTpqMask,
    x: &[f64],
    audio: StereoTrainingPairs<'_>,
    eval_cfg: &SonaV5EvalConfig,
    vp_ctx: &PreweightedVarProContext,
    affine_readout: bool,
) -> Result<(f64, SonaV5ModelF64, Vec<f64>, Vec<f64>), TrainError> {
    let mut m_tmp = template.clone();
    unpack_pooled_tpq_params(&mut m_tmp, mask, x);
    if affine_readout {
        let proj =
            vp_ctx.project_readout_exact_cholesky(&mut m_tmp, audio.in_l, audio.in_r, eval_cfg)?;
        Ok((proj.vp_loss, m_tmp, proj.out_l, proj.out_r))
    } else {
        let fwd = eval_v5_model_forward(&m_tmp, audio.in_l, audio.in_r, eval_cfg)?;
        let (wl, wr) = pack_model_readout_weights(&m_tmp, eval_cfg.tier);
        let start = vp_ctx.unlock_from_col.min(wl.len());
        let loss =
            vp_ctx.eval_vp_loss_from_outputs(&fwd.out_l, &fwd.out_r, &wl[start..], &wr[start..]);
        Ok((loss, m_tmp, fwd.out_l, fwd.out_r))
    }
}

fn compute_tpq_grad(
    model: &SonaV5ModelF64,
    mask: PooledTpqMask,
    out_lr: (&[f64], &[f64]),
    audio: StereoTrainingPairs<'_>,
    eval_cfg: &SonaV5EvalConfig,
    vp_ctx: &PreweightedVarProContext,
    adj_lr: (&mut [f64], &mut [f64]),
) -> Result<Vec<f64>, TrainError> {
    let (out_l, out_r) = out_lr;
    let (adj_l, adj_r) = adj_lr;
    vp_ctx.compute_vp_output_adjoints(out_l, out_r, adj_l, adj_r);
    let bptt = eval_v5_model_chunked_bptt(model, audio.in_l, audio.in_r, adj_l, adj_r, eval_cfg)?;
    Ok(pack_pooled_tpq_grads(model, &bptt.grads, mask))
}

#[cfg(test)]
mod tests {
    use core::f64::consts::TAU;

    use dnam_vm::bin::DNBN_FLAG_SINGLE_INPUT;

    use super::*;

    #[test]
    fn test_refine_pooled_tpq_converges_on_perturbed_chorus_and_zoh_bitcrusher() {
        let sr = 48_000.0;
        let n = 2_048;
        let dry: Vec<f64> = (0..n)
            .map(|i| {
                let t = (i as f64) / sr;
                let env = 0.35 + 0.55 * (0.5 * (1.0 + (TAU * 9.0 * t).sin()));
                env * (0.40 * (TAU * 145.0 * t).sin()
                    + 0.30 * (TAU * 430.0 * t).cos()
                    + 0.22 * (TAU * 1_180.0 * t).sin()
                    + 0.15 * (TAU * 2_750.0 * t).cos())
            })
            .collect();
        let eval_cfg = SonaV5EvalConfig {
            tier: Tier::Lite,
            sample_rate_hz: sr,
            oversample_factor: 1,
            ..SonaV5EvalConfig::default()
        };

        // 1. Perturbed Op-T modulated chorus (delay + LFO rate + LFO depth + feedback).
        let mut target_t = SonaV5ModelF64::new(sr);
        target_t.oversample_factor = 1;
        target_t.header_flags = DNBN_FLAG_SINGLE_INPUT;
        target_t.g_di_lr = [0.70, 0.70];
        target_t.temporal_route.quad_uin_send = 1.0;
        target_t.transport_quads[0].delay_samples = [92.0, 118.0, 142.0, 170.0];
        target_t.transport_quads[0].lfo_rate_hz = 2.8;
        target_t.transport_quads[0].lfo_depths = [5.5, 0.0, 0.0, 0.0];
        target_t.transport_quads[0].g_loop = 0.25;
        target_t.transport_quads[0].input_gains = [0.75, 0.0, 0.0, 0.0];
        target_t.transport_quads[0].wet_tap_l = [0.55, 0.0, 0.0, 0.0];
        target_t.transport_quads[0].wet_tap_r = [0.55, 0.0, 0.0, 0.0];
        let y_t = eval_v5_model_forward(&target_t, &dry, &dry, &eval_cfg).unwrap();

        let mut init_t = target_t.clone();
        init_t.g_di_lr = [0.0, 0.0];
        init_t.transport_quads[0].delay_samples = [81.0, 118.0, 142.0, 170.0];
        init_t.transport_quads[0].lfo_rate_hz = 2.2;
        init_t.transport_quads[0].lfo_depths = [3.2, 0.0, 0.0, 0.0];
        init_t.transport_quads[0].g_loop = 0.08;
        let res_t = refine_pooled_tpq_coordinates(
            &mut init_t,
            StereoTrainingPairs {
                in_l: &dry,
                in_r: &dry,
                target_l: &y_t.out_l,
                target_r: &y_t.out_r,
            },
            &eval_cfg,
            &PooledRefineConfig {
                warmup_frames: 64,
                finite_step_rounds: 2,
                lbfgs_steps: 36,
                ..PooledRefineConfig::default()
            },
        )
        .unwrap();
        assert!(
            res_t.final_vp_loss < res_t.initial_vp_loss * 0.02,
            "Op-T refinement expected >50x loss reduction, got {:.4e} -> {:.4e}",
            res_t.initial_vp_loss,
            res_t.final_vp_loss
        );

        // 2. Perturbed PooledQuantizer Q (full-band ZOH rate + staircase beta_q + gamma_bc pre-core).
        let mut target_q = SonaV5ModelF64::new(sr);
        target_q.oversample_factor = 1;
        target_q.header_flags = DNBN_FLAG_SINGLE_INPUT;
        target_q.strips[0].w_in_mid = [1.0; 4];
        for ch in 0..2 {
            target_q.strips[0].w_ro_lr[ch][16] = 0.85;
            target_q.strips[0].w_ro_lr[ch][20] = 0.85 * core::f64::consts::SQRT_2;
            target_q.strips[0].w_ro_lr[ch][24] = 0.85;
        }
        target_q.pooled_q.pre_mix = 0.85;
        target_q.pooled_q.zoh_rate_hz = 8_000.0;
        target_q.pooled_q.beta_q = 3.0;
        target_q.pooled_q.gamma_bc = 0.90;
        target_q.pooled_q.kappa_h = 0.50;
        let y_q = eval_v5_model_forward(&target_q, &dry, &dry, &eval_cfg).unwrap();

        let mut init_q = target_q.clone();
        init_q.strips[0].w_ro_lr = [[0.0; 28]; 2];
        init_q.pooled_q.pre_mix = 0.55;
        init_q.pooled_q.zoh_rate_hz = 10_200.0;
        init_q.pooled_q.beta_q = 4.6;
        init_q.pooled_q.gamma_bc = 0.60;
        let res_q = refine_pooled_tpq_coordinates(
            &mut init_q,
            StereoTrainingPairs {
                in_l: &dry,
                in_r: &dry,
                target_l: &y_q.out_l,
                target_r: &y_q.out_r,
            },
            &eval_cfg,
            &PooledRefineConfig {
                warmup_frames: 32,
                finite_step_rounds: 3,
                lbfgs_steps: 24,
                ..PooledRefineConfig::default()
            },
        )
        .unwrap();
        assert!(
            res_q.final_vp_loss < res_q.initial_vp_loss * 0.10,
            "PooledBusQ refinement expected >10x loss reduction, got {:.4e} -> {:.4e}",
            res_q.initial_vp_loss,
            res_q.final_vp_loss
        );
    }
}
