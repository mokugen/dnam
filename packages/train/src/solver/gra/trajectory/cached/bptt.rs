//! Streamed chunked reverse-mode BPTT for `3 kHz` `MODE_A_SWEEP` trajectories using cached
//! lower-tier (`< t`) Strip-Highway replay (`ADR-0030`, `ref[train.pipeline.isomorphism-parity]`,
//! `ref[train.pipeline.control-projection-fit]`).

use dnam_vm::control::bus::dispatch::MICRO_RAMP_FRAMES;
use dnam_vm::control::gra::{GRA_MAX_XI, GRA_OUT_DELTA_DIM};

use crate::error::TrainError;
use crate::perceptual::loss::{UattLossEvaluator, UattLossWeights};
use crate::solver::eval::lower_cache::replay_bptt::{
    CachedChunkCheckpoint, CachedFrameTape, step_cached_frame_forward, step_cached_reverse_core,
    step_cached_reverse_post_sum,
};
use crate::solver::eval::t_refl_bptt::{
    TReflChunkTapeF64, TReflReverseCarryF64, pullback_t_refl_chunk_f64,
};
use crate::solver::eval::{SonaV5EvalConfig, SonaV5EvalGrads, SonaV5EvalState};
use crate::solver::model::{SONA_V5_STRIPS_ULTRA, SonaV5ModelF64};
use crate::solver::pooled::op_t_quad::adjoint::OpTQuadReverseState;
use crate::solver::pooled::op_t_quad::forward::OpTQuadStepState;

use super::super::super::ctrl_latch::{
    apply_gra_81_ctrl_latch_into, build_3khz_microchunk_schedule_81,
    pullback_3khz_microchunk_schedule_81, pullback_gra_81_ctrl_latch,
};
use super::super::super::forward_bwd::{eval_gra_static_forward_f64, eval_gra_static_reverse_f64};
use super::super::super::{GraGradsF64, GraParamsF64, StripCtrlGradsF64};
use super::super::plan_cache::{TrajectoryPlanCache, reset_eval_grads_for_tier};
use super::super::{
    Gra3kTrajectoryOutput, PostSumMicroGrads, eval_v5_gra_3khz_trajectory_uatt_and_grads,
};
use super::LowerTierTrajectoryCache;

/// Evaluates a `3 kHz` `MODE_A_SWEEP` trajectory forward + streamed chunked reverse-mode BPTT
/// using an optional [`LowerTierTrajectoryCache`] (`0-ULP` bit-identical outputs and active-tier
/// gradients vs. uncached [`eval_v5_gra_3khz_trajectory_uatt_and_grads`]).
#[allow(clippy::too_many_arguments)]
pub fn eval_v5_gra_3khz_trajectory_uatt_and_grads_cached(
    base_model: &SonaV5ModelF64,
    gra: &GraParamsF64,
    xi_ticks: &[[f64; GRA_MAX_XI]],
    in_l: &[f64],
    in_r: &[f64],
    base_cfg: &SonaV5EvalConfig,
    snap_initial_tick: bool,
    uatt_loss: &mut UattLossEvaluator,
    loss_weights: &UattLossWeights,
    lower_cache: Option<&LowerTierTrajectoryCache>,
) -> Result<Gra3kTrajectoryOutput, TrainError> {
    let n = in_l.len();
    if in_r.len() != n {
        return Err(TrainError::InvalidDimensions {
            context: "eval_v5_gra_3khz_trajectory_uatt_and_grads_cached",
            expected: n,
            actual: in_r.len(),
        });
    }
    let inputs_equal = in_l == in_r;
    let Some(cache) = lower_cache.filter(|c| {
        c.is_compatible(
            base_model,
            base_cfg,
            xi_ticks.len(),
            n,
            inputs_equal,
            snap_initial_tick,
        )
    }) else {
        return eval_v5_gra_3khz_trajectory_uatt_and_grads(
            base_model,
            gra,
            xi_ticks,
            in_l,
            in_r,
            base_cfg,
            snap_initial_tick,
            uatt_loss,
            loss_weights,
        );
    };

    let mut plan_cache = TrajectoryPlanCache::new(inputs_equal);
    let mut tick_tapes = Vec::with_capacity(xi_ticks.len());
    let mut tick_targets = Vec::with_capacity(xi_ticks.len());
    for xi in xi_ticks {
        let (tape, out81) = eval_gra_static_forward_f64(gra, xi);
        tick_tapes.push(tape);
        tick_targets.push(out81);
    }
    let micro_sched = build_3khz_microchunk_schedule_81(
        &tick_targets,
        n,
        base_cfg.sample_rate_hz,
        snap_initial_tick,
    );
    let micro = MICRO_RAMP_FRAMES as usize;
    let sr = cache.inner.sample_rate_hz;
    let n_refl = SonaV5ModelF64::tier_t_refl_count(base_cfg.tier);

    #[cfg(target_arch = "wasm32")]
    let raw_chunk_frames = base_cfg
        .chunk_frames
        .clamp(micro, crate::solver::eval::SONA_V5_CHUNK_BPTT_FRAMES_WASM);
    #[cfg(not(target_arch = "wasm32"))]
    let raw_chunk_frames = base_cfg.chunk_frames.max(micro);
    let chunk_micros = (raw_chunk_frames / micro).max(1);
    let num_chunks = micro_sched.len().div_ceil(chunk_micros);

    let mut eff_model = base_model.clone();
    let mut eff_cfg = *base_cfg;
    let init_gra = micro_sched
        .first()
        .copied()
        .unwrap_or([0.0; GRA_OUT_DELTA_DIM]);
    if !micro_sched.is_empty() {
        apply_gra_81_ctrl_latch_into(
            base_model,
            base_cfg,
            &init_gra,
            &mut eff_model,
            &mut eff_cfg,
        );
    }
    let first_idx = plan_cache.resolve_index(base_model, &eff_model, &eff_cfg, &init_gra);
    let mut ckpt_state = CachedChunkCheckpoint::default();
    let mut op_t_fwd = plan_cache
        .get(first_idx)
        .init_op_t_bank(&eff_model, n, sr, false);
    let mut out_l = vec![0.0_f64; n];
    let mut out_r = vec![0.0_f64; n];
    let mut checkpoints = Vec::with_capacity(num_chunks);
    let mut micro_plan_idx = Vec::with_capacity(micro_sched.len());

    for c in 0..num_chunks {
        let m_start = c * chunk_micros;
        let m_end = (m_start + chunk_micros).min(micro_sched.len());
        let mut snap = ckpt_state.clone();
        snap.op_t_ckpts = core::array::from_fn(|q| {
            op_t_fwd[q]
                .as_ref()
                .map(OpTQuadStepState::capture_checkpoint)
        });
        checkpoints.push(snap);
        for (m, gra_m) in micro_sched.iter().enumerate().take(m_end).skip(m_start) {
            let start = m * micro;
            let end = (start + micro).min(n);
            apply_gra_81_ctrl_latch_into(base_model, base_cfg, gra_m, &mut eff_model, &mut eff_cfg);
            let p_idx = plan_cache.resolve_index(base_model, &eff_model, &eff_cfg, gra_m);
            micro_plan_idx.push(p_idx);
            let plan = plan_cache.get(p_idx);
            for t in start..end {
                let (y, _, _) = step_cached_frame_forward(
                    t,
                    &eff_model,
                    &eff_cfg,
                    plan,
                    &cache.inner,
                    &mut ckpt_state,
                    &mut op_t_fwd,
                    false,
                );
                out_l[t] = y[0];
                out_r[t] = y[1];
            }
        }
    }

    let mut adj_l = vec![0.0_f64; n];
    let mut adj_r = vec![0.0_f64; n];
    let loss = uatt_loss.eval_and_adjoint(
        &out_l,
        &out_r,
        loss_weights,
        Some(&mut adj_l),
        Some(&mut adj_r),
    )?;

    let mut adj_state = SonaV5EvalState::default();
    let mut t_refl_carry = TReflReverseCarryF64::default();
    let mut op_t_rev: [Option<OpTQuadReverseState>; 4] =
        core::array::from_fn(|q| op_t_fwd[q].as_ref().map(|_| OpTQuadReverseState::new(n)));
    let mut base_model_grads = SonaV5EvalGrads::zero();
    let mut strip_ctrl_grads = Box::new([StripCtrlGradsF64::zero(); SONA_V5_STRIPS_ULTRA]);
    let mut adj_micro = vec![[0.0_f64; GRA_OUT_DELTA_DIM]; micro_sched.len()];
    let mut micro_grads = SonaV5EvalGrads::zero();
    let max_chunk_frames = (chunk_micros * micro).min(n);
    let mut chunk_tapes: Vec<CachedFrameTape> = Vec::with_capacity(max_chunk_frames);
    let mut post_micro_grads: Vec<PostSumMicroGrads> = Vec::with_capacity(chunk_micros);

    for c in (0..num_chunks).rev() {
        let m_start = c * chunk_micros;
        let m_end = (m_start + chunk_micros).min(micro_sched.len());
        let frame_start = m_start * micro;
        let frame_end = (m_end * micro).min(n);
        let chunk_len = frame_end - frame_start;
        let mut replay = checkpoints[c].clone();
        for q in 0..4 {
            if let (Some(fw), Some(oc)) = (op_t_fwd[q].as_mut(), replay.op_t_ckpts[q].as_ref()) {
                fw.restore_for_chunk_replay(oc, chunk_len);
            }
        }
        let mut t_refl_tape = TReflChunkTapeF64::begin_chunk(
            &base_model.t_reflections[..],
            n_refl,
            sr,
            &replay.t_refl,
            chunk_len,
        );
        chunk_tapes.clear();
        for (m, gra_m) in micro_sched.iter().enumerate().take(m_end).skip(m_start) {
            let start = m * micro;
            let end = (start + micro).min(n);
            apply_gra_81_ctrl_latch_into(base_model, base_cfg, gra_m, &mut eff_model, &mut eff_cfg);
            let plan = plan_cache.get(micro_plan_idx[m]);
            for t in start..end {
                let (_, y_strips, tape_opt) = step_cached_frame_forward(
                    t,
                    &eff_model,
                    &eff_cfg,
                    plan,
                    &cache.inner,
                    &mut replay,
                    &mut op_t_fwd,
                    true,
                );
                t_refl_tape.push_frame(y_strips);
                chunk_tapes.push(tape_opt.expect("cached trajectory frame tape"));
            }
        }

        let mut adj_sum_pre_q = vec![[0.0_f64; 2]; chunk_len];
        let mut adj_refl = vec![[0.0_f64; 2]; chunk_len];
        post_micro_grads.clear();
        post_micro_grads.resize(m_end - m_start, PostSumMicroGrads::default());
        for m in (m_start..m_end).rev() {
            let start = m * micro;
            let end = (start + micro).min(n);
            apply_gra_81_ctrl_latch_into(
                base_model,
                base_cfg,
                &micro_sched[m],
                &mut eff_model,
                &mut eff_cfg,
            );
            let plan = plan_cache.get(micro_plan_idx[m]);
            reset_eval_grads_for_tier(&mut micro_grads, base_cfg.tier);
            for t in (start..end).rev() {
                let local_i = t - frame_start;
                let (asum, arefl) = step_cached_reverse_post_sum(
                    [adj_l[t], adj_r[t]],
                    &eff_model,
                    &eff_cfg,
                    plan,
                    &chunk_tapes[local_i],
                    &mut adj_state,
                    &mut t_refl_carry,
                    &mut micro_grads,
                );
                adj_sum_pre_q[local_i] = asum;
                adj_refl[local_i] = arefl;
            }
            post_micro_grads[m - m_start] = PostSumMicroGrads::capture_from(&micro_grads);
        }

        let mut adj_y_strips = adj_sum_pre_q.clone();
        pullback_t_refl_chunk_f64(
            &base_model.t_reflections[..],
            &t_refl_tape,
            &adj_refl,
            &mut adj_y_strips,
            &mut t_refl_carry,
            &mut base_model_grads.t_reflections,
        );

        for m in (m_start..m_end).rev() {
            let start = m * micro;
            let end = (start + micro).min(n);
            apply_gra_81_ctrl_latch_into(
                base_model,
                base_cfg,
                &micro_sched[m],
                &mut eff_model,
                &mut eff_cfg,
            );
            let plan = plan_cache.get(micro_plan_idx[m]);
            reset_eval_grads_for_tier(&mut micro_grads, base_cfg.tier);
            post_micro_grads[m - m_start].seed_into(&mut micro_grads);
            for t in (start..end).rev() {
                let local_i = t - frame_start;
                step_cached_reverse_core(
                    t,
                    cache.inner.u_front_1x[t],
                    adj_sum_pre_q[local_i],
                    adj_y_strips[local_i],
                    &eff_model,
                    &eff_cfg,
                    plan,
                    &chunk_tapes[local_i],
                    &op_t_fwd,
                    &mut op_t_rev,
                    &mut adj_state,
                    &mut micro_grads,
                );
            }
            pullback_gra_81_ctrl_latch(
                base_model,
                base_cfg,
                &micro_sched[m],
                &micro_grads,
                &mut base_model_grads,
                &mut strip_ctrl_grads,
                &mut adj_micro[m],
            );
        }
    }

    let mut any_quad_finalized = false;
    let mut op_t_eff_grads = SonaV5EvalGrads::zero();
    for q in 0..4 {
        if let (Some(fw), Some(rv)) = (op_t_fwd[q].as_ref(), op_t_rev[q].take()) {
            op_t_eff_grads.transport_quads[q] = rv.finalize(fw);
            any_quad_finalized = true;
        }
    }
    if any_quad_finalized {
        if let Some(first_gra) = micro_sched.first() {
            pullback_gra_81_ctrl_latch(
                base_model,
                base_cfg,
                first_gra,
                &op_t_eff_grads,
                &mut base_model_grads,
                &mut strip_ctrl_grads,
                &mut adj_micro[0],
            );
        } else {
            base_model_grads.add_assign(&op_t_eff_grads);
        }
    }

    let adj_ticks = pullback_3khz_microchunk_schedule_81(
        &adj_micro,
        tick_tapes.len(),
        base_cfg.sample_rate_hz,
        snap_initial_tick,
    );
    let mut gra_grads = GraGradsF64::zero();
    for (tape, adj_t) in tick_tapes.iter().zip(adj_ticks.iter()) {
        eval_gra_static_reverse_f64(gra, tape, adj_t, &[0.0; 16], &mut gra_grads);
    }

    Ok(Gra3kTrajectoryOutput {
        out_l,
        out_r,
        loss,
        tick_targets,
        adj_ticks,
        gra_grads,
        base_model_grads,
        strip_ctrl_grads,
    })
}

#[cfg(test)]
mod tests {
    use core::f64::consts::TAU;

    use dnam_vm::Tier;

    use crate::perceptual::loss::{UattLossConfig, build_dry_guide_signal};
    use crate::solver::booster::tier_new_strip_range;
    use crate::solver::gra::row_mask::GraRowPartitionMask;
    use crate::solver::gra::trajectory::{
        eval_v5_gra_3khz_trajectory_forward, eval_v5_gra_3khz_trajectory_forward_cached,
    };
    use crate::solver::model::SparseErTapF64;

    use super::*;

    #[test]
    fn test_3khz_trajectory_cached_lower_tier_replay_0ulp_parity_across_full_pro_ultra() {
        let sr = 48_000.0;
        let n = 384;
        let in_l: Vec<f64> = (0..n)
            .map(|i| {
                let t = (i as f64) / sr;
                0.42 * (TAU * 190.0 * t).sin() + 0.25 * (TAU * 830.0 * t).cos()
            })
            .collect();
        let in_r: Vec<f64> = (0..n)
            .map(|i| {
                let t = (i as f64) / sr;
                0.37 * (TAU * 240.0 * t).cos() - 0.23 * (TAU * 1_090.0 * t).sin()
            })
            .collect();
        let tgt_l: Vec<f64> = in_l.iter().map(|&x| (2.1 * x).tanh() * 0.65).collect();
        let tgt_r: Vec<f64> = in_r.iter().map(|&x| (1.8 * x).tanh() * 0.62).collect();
        let dry_guide = build_dry_guide_signal(&in_l, &in_r, false);

        let mut model = SonaV5ModelF64::new(sr);
        model.pooled_p.crossbar_op_gains = [0.2, 0.5];
        model.pooled_q.pre_mix = 0.15;
        model.pooled_q.gamma_bc = 0.35;
        model.pooled_q.zoh_rate_hz = 16_000.0;
        model.pooled_q.beta_q = 2.0;
        for q in 0..4 {
            model.transport_quads[q].delay_samples = [18.0 + (q as f64) * 5.0, 29.0, 41.5, 53.0];
            model.transport_quads[q].input_gains = [0.35, 0.25, 0.20, 0.15];
            model.transport_quads[q].wet_tap_l = [0.25, 0.20, 0.15, 0.10];
            model.transport_quads[q].wet_tap_r = [0.20, 0.25, 0.15, 0.10];
            model.transport_quads[q].g_loop = 0.38;
        }
        model.temporal_route.opt_to_lr[4] = [0.45, -0.30];
        for s in 0..8 {
            model.strips[s].w_in_mid = [0.45, -0.28, 0.22, 0.14];
            if s >= 1 {
                model.strips[s].w_hwy_mid = [0.26, -0.18, 0.14, -0.10];
            }
            if s >= 2 {
                model.strips[s].w_vt_mid = [0.24, -0.15, 0.11, 0.08];
            }
            model.strips[s].stages_s[0].drive = [1.5 + 0.1 * (s as f64); 4];
            model.strips[s].z_stage_s_drive[0] = [0.3, -0.2, 0.25, -0.15];
            model.strips[s].w_ro_lr[0][16] = 0.22;
            model.strips[s].w_ro_lr[1][17] = 0.20;
            model.strips[s].w_ro_head[0][0][16] = 0.12;
        }
        for r in 0..64 {
            model.t_reflections[r] = SparseErTapF64 {
                delay_samples_48k: 14.0 + 2.0 * (r as f64),
                gain_l: 0.03,
                gain_r: -0.02,
                damp_log2_fc_hz: 11.5,
            };
        }

        let mut gra = GraParamsF64::identity_conditioned(6);
        for o in 0..GRA_OUT_DELTA_DIM {
            for k in 1..16 {
                gra.mat.v_proto[k][o] = 0.04 * ((((k * 7 + o * 5) & 7) as f64) - 3.5);
            }
        }
        gra.enforce_anchor_invariant();

        let num_ticks = n / 16;
        let xi_ticks: Vec<[f64; GRA_MAX_XI]> = (0..num_ticks)
            .map(|t_idx| {
                let mut xi = [0.0_f64; GRA_MAX_XI];
                let u = (t_idx as f64) / (num_ticks.max(1) as f64);
                xi[0] = -0.6 + 1.2 * u;
                xi[1] = 0.5 - 1.0 * u;
                xi
            })
            .collect();

        let lw = UattLossWeights::default();
        for os in [1_u16, 2_u16] {
            for tier in [Tier::Full, Tier::Pro, Tier::Ultra] {
                let cfg = SonaV5EvalConfig {
                    tier,
                    sample_rate_hz: sr,
                    oversample_factor: os,
                    chunk_frames: 96,
                    ..SonaV5EvalConfig::default()
                };
                let cache = LowerTierTrajectoryCache::build(
                    &model, &gra, &xi_ticks, &in_l, &in_r, &cfg, true,
                )
                .unwrap()
                .expect("upper-tier 3kHz trajectory cache");

                let mask = GraRowPartitionMask::for_tier(tier);
                let mut gra_step = gra.clone();
                for (o, &active) in mask.active_rows.iter().enumerate() {
                    if active {
                        gra_step.mat.v_proto[3][o] += 0.08;
                        gra_step.mat.w_rat_direct[o][2] -= 0.04;
                    }
                }
                let mut model_step = model.clone();
                for s in tier_new_strip_range(tier) {
                    model_step.strips[s].stages_s[0].drive[0] += 0.30;
                    model_step.strips[s].w_ro_lr[0][16] += 0.08;
                }

                let (fl_unc, fr_unc) = eval_v5_gra_3khz_trajectory_forward(
                    &model_step,
                    &gra_step,
                    &xi_ticks,
                    &in_l,
                    &in_r,
                    &cfg,
                    true,
                )
                .unwrap();
                let (fl_cac, fr_cac) = eval_v5_gra_3khz_trajectory_forward_cached(
                    &model_step,
                    &gra_step,
                    &xi_ticks,
                    &in_l,
                    &in_r,
                    &cfg,
                    true,
                    Some(&cache),
                )
                .unwrap();
                for i in 0..n {
                    assert_eq!(fl_cac[i].to_bits(), fl_unc[i].to_bits());
                    assert_eq!(fr_cac[i].to_bits(), fr_unc[i].to_bits());
                }

                let mut uatt_unc = UattLossEvaluator::new(
                    &dry_guide,
                    &tgt_l,
                    &tgt_r,
                    UattLossConfig {
                        sample_rate_hz: sr,
                        is_stereo: true,
                        ..UattLossConfig::default()
                    },
                )
                .unwrap();
                let mut uatt_cac = uatt_unc.clone();

                let unc = eval_v5_gra_3khz_trajectory_uatt_and_grads(
                    &model_step,
                    &gra_step,
                    &xi_ticks,
                    &in_l,
                    &in_r,
                    &cfg,
                    true,
                    &mut uatt_unc,
                    &lw,
                )
                .unwrap();
                let cac = eval_v5_gra_3khz_trajectory_uatt_and_grads_cached(
                    &model_step,
                    &gra_step,
                    &xi_ticks,
                    &in_l,
                    &in_r,
                    &cfg,
                    true,
                    &mut uatt_cac,
                    &lw,
                    Some(&cache),
                )
                .unwrap();

                assert_eq!(cac.loss.total.to_bits(), unc.loss.total.to_bits());
                for i in 0..n {
                    assert_eq!(cac.out_l[i].to_bits(), unc.out_l[i].to_bits());
                    assert_eq!(cac.out_r[i].to_bits(), unc.out_r[i].to_bits());
                }
                let mut gg_unc = unc.gra_grads;
                let mut gg_cac = cac.gra_grads;
                mask.mask_gra_grads(&mut gg_unc);
                mask.mask_gra_grads(&mut gg_cac);
                assert_eq!(gg_cac, gg_unc);
                for s in tier_new_strip_range(tier) {
                    assert_eq!(cac.strip_ctrl_grads[s], unc.strip_ctrl_grads[s]);
                    assert_eq!(
                        cac.base_model_grads.strips[s],
                        unc.base_model_grads.strips[s]
                    );
                }
                assert_eq!(
                    cac.base_model_grads.t_reflections,
                    unc.base_model_grads.t_reflections
                );
                assert_eq!(
                    cac.base_model_grads.transport_quads[tier.index()],
                    unc.base_model_grads.transport_quads[tier.index()]
                );
            }
        }
    }
}
