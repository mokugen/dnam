//! End-to-end stationary and `3 kHz` `MODE_A_SWEEP` trajectory evaluators & reverse-mode
//! adjoints from [`UattLossEvaluator`] through `3 kHz` `ctrl_latch` into [`GraParamsF64`],
//! [`SonaV5ModelF64`], and per-strip modulation weights (`ADR-0030`,
//! `ref[train.pipeline.control-projection-fit]`).

mod cached;
mod plan_cache;
mod stationary;

pub use cached::{
    LowerTierTrajectoryCache, eval_v5_gra_3khz_trajectory_forward_cached,
    eval_v5_gra_3khz_trajectory_uatt_and_grads_cached,
};
pub use stationary::{
    GraStationaryOutput, build_stationary_lower_tier_strip_cache,
    eval_v5_gra_stationary_uatt_and_grads, eval_v5_gra_stationary_uatt_and_grads_cached,
};

use dnam_vm::control::bus::dispatch::MICRO_RAMP_FRAMES;
use dnam_vm::control::gra::{GRA_MAX_XI, GRA_OUT_DELTA_DIM};

use crate::error::TrainError;
use crate::perceptual::loss::{UattLossBreakdown, UattLossEvaluator, UattLossWeights};
use crate::solver::eval::chunked::{
    ChunkFrameTape, step_host_frame_forward, step_host_frame_reverse_core_and_front,
    step_host_frame_reverse_post_sum,
};
use crate::solver::eval::t_refl_bptt::{
    TReflChunkTapeF64, TReflReverseCarryF64, pullback_t_refl_chunk_f64,
};
use crate::solver::eval::{SonaV5EvalConfig, SonaV5EvalGrads, SonaV5EvalState};
use crate::solver::model::{SONA_V5_STRIPS_ULTRA, SonaV5ModelF64};
use crate::solver::pooled::op_n_pre::OpNPreGrads;
use crate::solver::pooled::op_t_quad::adjoint::OpTQuadReverseState;
use crate::solver::pooled::op_t_quad::forward::OpTQuadStepState;

use self::plan_cache::{TrajectoryChunkCheckpoint, TrajectoryPlanCache, reset_eval_grads_for_tier};

use super::ctrl_latch::{
    apply_gra_81_ctrl_latch_into, build_3khz_microchunk_schedule_81,
    pullback_3khz_microchunk_schedule_81, pullback_gra_81_ctrl_latch,
};
use super::forward_bwd::{eval_gra_static_forward_f64, eval_gra_static_reverse_f64};
use super::{GraGradsF64, GraParamsF64, StripCtrlGradsF64};

#[derive(Clone, Copy, Default)]
pub(super) struct PostSumMicroGrads {
    g_di_lr: [f64; 2],
    tier_gain_trim: f64,
    d_pooled_q: OpNPreGrads,
    d_q_zoh_rate_hz: f64,
    d_q_post_mix: f64,
    d_t_refl_gain: f64,
    d_wet_scale: f64,
    d_slot31_lr: [f64; 2],
}

impl PostSumMicroGrads {
    #[inline]
    pub(super) fn capture_from(g: &SonaV5EvalGrads) -> Self {
        Self {
            g_di_lr: g.g_di_lr,
            tier_gain_trim: g.tier_gain_trim,
            d_pooled_q: g.d_pooled_q,
            d_q_zoh_rate_hz: g.d_q_zoh_rate_hz,
            d_q_post_mix: g.d_q_post_mix,
            d_t_refl_gain: g.d_t_refl_gain,
            d_wet_scale: g.d_wet_scale,
            d_slot31_lr: g.d_slot31_lr,
        }
    }

    #[inline]
    pub(super) fn seed_into(&self, g: &mut SonaV5EvalGrads) {
        g.g_di_lr = self.g_di_lr;
        g.tier_gain_trim = self.tier_gain_trim;
        g.d_pooled_q = self.d_pooled_q;
        g.d_q_zoh_rate_hz = self.d_q_zoh_rate_hz;
        g.d_q_post_mix = self.d_q_post_mix;
        g.d_t_refl_gain = self.d_t_refl_gain;
        g.d_wet_scale = self.d_wet_scale;
        g.d_slot31_lr = self.d_slot31_lr;
    }
}

/// Output of [`eval_v5_gra_3khz_trajectory_uatt_and_grads`].
#[derive(Clone, Debug)]
pub struct Gra3kTrajectoryOutput {
    /// Rendered Left channel output (`1x` host rate).
    pub out_l: Vec<f64>,
    /// Rendered Right channel output (`1x` host rate).
    pub out_r: Vec<f64>,
    /// Evaluated `8-Domain UATT` loss breakdown (`w_mse == 0.0`).
    pub loss: UattLossBreakdown,
    /// Per-tick `81`-target `GRA(xi_t)` vectors evaluated along the `3 kHz` control trajectory.
    pub tick_targets: Vec<[f64; GRA_OUT_DELTA_DIM]>,
    /// Per-tick exact reverse-mode `81`-D gradients `dL / d(y_t)` pulled back across `ctrl_latch`.
    pub adj_ticks: Vec<[f64; GRA_OUT_DELTA_DIM]>,
    /// Exact reverse-mode gradients wrt every `ControlBusV5Wire` parameter across all `3 kHz` ticks.
    pub gra_grads: GraGradsF64,
    /// Exact reverse-mode gradients wrt base [`SonaV5ModelF64`] parameters.
    pub base_model_grads: SonaV5EvalGrads,
    /// Exact reverse-mode gradients wrt per-strip `z_stage_*` and `W_ro_head` modulation weights.
    pub strip_ctrl_grads: Box<[StripCtrlGradsF64; SONA_V5_STRIPS_ULTRA]>,
}

/// Forward-only evaluation of a time-varying `3 kHz` `MODE_A_SWEEP` trajectory (`xi_ticks`
/// evaluated at `K_ctrl` cadence and linearly micro-ramped every `4` host frames).
pub fn eval_v5_gra_3khz_trajectory_forward(
    base_model: &SonaV5ModelF64,
    gra: &GraParamsF64,
    xi_ticks: &[[f64; GRA_MAX_XI]],
    in_l: &[f64],
    in_r: &[f64],
    base_cfg: &SonaV5EvalConfig,
    snap_initial_tick: bool,
) -> Result<(Vec<f64>, Vec<f64>), TrainError> {
    let n = in_l.len();
    if in_r.len() != n {
        return Err(TrainError::InvalidDimensions {
            context: "eval_v5_gra_3khz_trajectory_forward",
            expected: n,
            actual: in_r.len(),
        });
    }
    if n == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    let mut plan_cache = TrajectoryPlanCache::new(in_l == in_r);
    let tick_targets: Vec<[f64; GRA_OUT_DELTA_DIM]> = xi_ticks
        .iter()
        .map(|xi| eval_gra_static_forward_f64(gra, xi).1)
        .collect();
    let micro_sched = build_3khz_microchunk_schedule_81(
        &tick_targets,
        n,
        base_cfg.sample_rate_hz,
        snap_initial_tick,
    );

    let micro = MICRO_RAMP_FRAMES as usize;
    let mut eff_model = base_model.clone();
    let mut eff_cfg = *base_cfg;
    apply_gra_81_ctrl_latch_into(
        base_model,
        base_cfg,
        &micro_sched[0],
        &mut eff_model,
        &mut eff_cfg,
    );
    let mut plan_idx = plan_cache.resolve_index(base_model, &eff_model, &eff_cfg, &micro_sched[0]);
    let mut state = SonaV5EvalState {
        pooled_p: plan_cache.get(plan_idx).p_params.initial_state(),
        ..SonaV5EvalState::default()
    };
    let mut op_t_fwd = plan_cache.get(plan_idx).init_op_t_bank(
        &eff_model,
        n,
        base_cfg.sample_rate_hz.max(44_100.0),
        false,
    );
    let mut out_l = vec![0.0_f64; n];
    let mut out_r = vec![0.0_f64; n];

    for (m, gra_m) in micro_sched.iter().enumerate() {
        let start = m * micro;
        let end = (start + micro).min(n);
        if m > 0 {
            apply_gra_81_ctrl_latch_into(base_model, base_cfg, gra_m, &mut eff_model, &mut eff_cfg);
            plan_idx = plan_cache.resolve_index(base_model, &eff_model, &eff_cfg, gra_m);
        }
        let plan = plan_cache.get(plan_idx);
        for t in start..end {
            let (y, _, _) = step_host_frame_forward(
                t,
                in_l[t],
                in_r[t],
                &eff_model,
                &eff_cfg,
                plan,
                &mut state,
                &mut op_t_fwd,
                false,
            );
            out_l[t] = y[0];
            out_r[t] = y[1];
        }
    }
    Ok((out_l, out_r))
}

/// Evaluates a time-varying `3 kHz` `MODE_A_SWEEP` trajectory through `GRA(u[tick])` ->
/// `4`-frame linear micro-ramp `ctrl_latch` -> `SonaV5ModelF64` -> [`UattLossEvaluator`] with
/// streamed chunked reverse-mode BPTT pullback into every `ControlBusV5Wire`, base model, and
/// `Strip` modulation parameter (`ref[train.pipeline.control-projection-fit]`).
#[allow(clippy::too_many_arguments)]
pub fn eval_v5_gra_3khz_trajectory_uatt_and_grads(
    base_model: &SonaV5ModelF64,
    gra: &GraParamsF64,
    xi_ticks: &[[f64; GRA_MAX_XI]],
    in_l: &[f64],
    in_r: &[f64],
    base_cfg: &SonaV5EvalConfig,
    snap_initial_tick: bool,
    uatt_loss: &mut UattLossEvaluator,
    loss_weights: &UattLossWeights,
) -> Result<Gra3kTrajectoryOutput, TrainError> {
    let n = in_l.len();
    if in_r.len() != n {
        return Err(TrainError::InvalidDimensions {
            context: "eval_v5_gra_3khz_trajectory_uatt_and_grads",
            expected: n,
            actual: in_r.len(),
        });
    }
    let mut plan_cache = TrajectoryPlanCache::new(in_l == in_r);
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
    let sr = base_cfg.sample_rate_hz.max(44_100.0);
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
    let mut state = SonaV5EvalState {
        pooled_p: plan_cache.get(first_idx).p_params.initial_state(),
        ..SonaV5EvalState::default()
    };
    let mut op_t_fwd = plan_cache
        .get(first_idx)
        .init_op_t_bank(&eff_model, n, sr, false);
    let mut out_l = vec![0.0_f64; n];
    let mut out_r = vec![0.0_f64; n];
    let mut checkpoints = Vec::with_capacity(num_chunks);
    let mut micro_plan_idx = Vec::with_capacity(micro_sched.len());

    // Pass 1: Streamed forward trajectory recording chunk-boundary checkpoints and plan indices.
    for c in 0..num_chunks {
        let m_start = c * chunk_micros;
        let m_end = (m_start + chunk_micros).min(micro_sched.len());
        checkpoints.push(TrajectoryChunkCheckpoint {
            eval_state: state.clone(),
            op_t_ckpts: core::array::from_fn(|q| {
                op_t_fwd[q]
                    .as_ref()
                    .map(OpTQuadStepState::capture_checkpoint)
            }),
        });
        for (m, gra_m) in micro_sched.iter().enumerate().take(m_end).skip(m_start) {
            let start = m * micro;
            let end = (start + micro).min(n);
            apply_gra_81_ctrl_latch_into(base_model, base_cfg, gra_m, &mut eff_model, &mut eff_cfg);
            let p_idx = plan_cache.resolve_index(base_model, &eff_model, &eff_cfg, gra_m);
            micro_plan_idx.push(p_idx);
            let plan = plan_cache.get(p_idx);
            for t in start..end {
                let (y, _, _) = step_host_frame_forward(
                    t,
                    in_l[t],
                    in_r[t],
                    &eff_model,
                    &eff_cfg,
                    plan,
                    &mut state,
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

    // Pass 2: Reverse chunked BPTT replay reusing cached micro_plan_idx plans and micro_grads scratch.
    let mut adj_state = SonaV5EvalState::default();
    let mut t_refl_carry = TReflReverseCarryF64::default();
    let mut op_t_rev: [Option<OpTQuadReverseState>; 4] =
        core::array::from_fn(|q| op_t_fwd[q].as_ref().map(|_| OpTQuadReverseState::new(n)));
    let mut base_model_grads = SonaV5EvalGrads::zero();
    let mut strip_ctrl_grads = Box::new([StripCtrlGradsF64::zero(); SONA_V5_STRIPS_ULTRA]);
    let mut adj_micro = vec![[0.0_f64; GRA_OUT_DELTA_DIM]; micro_sched.len()];
    let mut micro_grads = SonaV5EvalGrads::zero();
    let max_chunk_frames = (chunk_micros * micro).min(n);
    let mut chunk_tapes: Vec<ChunkFrameTape> = Vec::with_capacity(max_chunk_frames);
    let mut post_micro_grads: Vec<PostSumMicroGrads> = Vec::with_capacity(chunk_micros);

    for c in (0..num_chunks).rev() {
        let m_start = c * chunk_micros;
        let m_end = (m_start + chunk_micros).min(micro_sched.len());
        let frame_start = m_start * micro;
        let frame_end = (m_end * micro).min(n);
        let chunk_len = frame_end - frame_start;
        let ckpt = &checkpoints[c];
        let mut replay_state = ckpt.eval_state.clone();
        for q in 0..4 {
            if let (Some(fw), Some(oc)) = (op_t_fwd[q].as_mut(), ckpt.op_t_ckpts[q].as_ref()) {
                fw.restore_for_chunk_replay(oc, chunk_len);
            }
        }
        let mut t_refl_tape = TReflChunkTapeF64::begin_chunk(
            &base_model.t_reflections[..],
            n_refl,
            sr,
            &replay_state.t_refl,
            chunk_len,
        );
        chunk_tapes.clear();
        for (m, gra_m) in micro_sched.iter().enumerate().take(m_end).skip(m_start) {
            let start = m * micro;
            let end = (start + micro).min(n);
            apply_gra_81_ctrl_latch_into(base_model, base_cfg, gra_m, &mut eff_model, &mut eff_cfg);
            let plan = plan_cache.get(micro_plan_idx[m]);
            for t in start..end {
                let (_, y_strips, tape_opt) = step_host_frame_forward(
                    t,
                    in_l[t],
                    in_r[t],
                    &eff_model,
                    &eff_cfg,
                    plan,
                    &mut replay_state,
                    &mut op_t_fwd,
                    true,
                );
                t_refl_tape.push_frame(y_strips);
                chunk_tapes.push(tape_opt.expect("recorded frame tape"));
            }
        }

        // Sub-pass 2A: Reverse post-sum -> q_post -> T_refl output adjoints across microchunks.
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
                let (asum, arefl) = step_host_frame_reverse_post_sum(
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

        // Sub-pass 2B: Reverse Op-T -> Core Strip-Highway -> Front D0/Q_pre and pull back ctrl_latch once per microchunk.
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
                step_host_frame_reverse_core_and_front(
                    t,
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

    use dnam_kernels::{
        SONA_V5_CELLS_PER_STRIP, SONA_V5_FEATURES_PER_STRIP, SONA_V5_STAGES_L, SONA_V5_STAGES_M,
    };
    use dnam_vm::Tier;
    use dnam_vm::bin::ControlClampDescriptorWire;
    use dnam_vm::control::descriptor::compute_scale_offset_norm;
    use dnam_vm::control::gra::GRA_Z_HEAD_DIM;
    use zerocopy::FromZeros;
    use zerocopy::byteorder::little_endian::F32;

    use crate::perceptual::loss::{UattLossConfig, build_dry_guide_signal};
    use crate::solver::eval::eval_v5_model_forward;
    use crate::solver::gra::forward_bwd::fill_xi_from_controls_f64;
    use crate::solver::model::SparseErTapF64;

    use super::*;

    fn make_range_desc(min: f32, max: f32, def: f32) -> ControlClampDescriptorWire {
        let (scale, offset) = compute_scale_offset_norm(min, max);
        let mut w = ControlClampDescriptorWire::new_zeroed();
        w.ctrl_kind = 0;
        w.lobatto_degree = 3;
        w.default_val = F32::new(def);
        w.safe_min_base = F32::new(min);
        w.safe_max_base = F32::new(max);
        w.scale_norm = F32::new(scale);
        w.offset_norm = F32::new(offset);
        w.anchor_nodes_norm = [F32::new(0.0), F32::new(-1.0), F32::new(1.0)];
        w
    }

    fn build_rich_v5_model_and_gra(p_knobs: usize) -> (SonaV5ModelF64, GraParamsF64) {
        let mut m = SonaV5ModelF64::new(48_000.0);
        m.oversample_factor = 1;
        m.controls = (0..p_knobs)
            .map(|_| make_range_desc(0.0, 1.0, 0.5))
            .collect();

        let s0 = &mut m.strips[0];
        s0.w_in_mid = [0.55, -0.35, 0.40, 0.25];
        s0.w_in_side = [0.15, 0.20, -0.15, 0.10];
        for st in 0..SONA_V5_STAGES_L {
            s0.stages_l[st].log2_fc_hz = [8.5, 9.8, 10.7, 11.9];
            s0.stages_l[st].k = [0.65, 0.90, 0.75, 1.05];
            s0.stages_l[st].c_lp = [0.55, 0.40, 0.35, 0.50];
            s0.stages_l[st].c_bp = [0.25, -0.20, 0.30, -0.15];
            s0.stages_l[st].c_u = [0.20, 0.30, 0.25, 0.15];
            s0.z_stage_l_g[st] = [0.28, -0.22, 0.19, -0.25];
            s0.z_stage_l_k[st] = [0.15, -0.12, 0.18, -0.10];
        }
        for ms in 0..SONA_V5_STAGES_M {
            s0.stages_m[ms].ms_couple = 0.15;
        }
        for c in 0..SONA_V5_CELLS_PER_STRIP {
            s0.stages_d[c].tau_rel_inv_hz = [3_500.0, 4_500.0, 5_500.0, 6_500.0];
            s0.stages_d[c].beta_rect = [0.45, 0.50, 0.35, 0.40];
            s0.stages_d[c].b_dyn = [0.08, -0.06, 0.05, -0.04];
            s0.stages_d[c].vca_slope = [-0.25; 4];
            s0.stages_d[c].vca_b_makeup = [0.05; 4];
            s0.stages_s[c].drive = [1.4, 1.8, 1.1, 1.5];
            s0.stages_s[c].lin_mix = [0.25; 4];
            s0.z_stage_s_drive[c] = [0.30, -0.20, 0.25, -0.18];
            s0.z_stage_d_bias[c] = [0.12, -0.10, 0.08, -0.09];
        }
        for f in 0..SONA_V5_FEATURES_PER_STRIP {
            s0.w_ro_lr[0][f] = 0.22 * ((f as f64) * 0.41 + 0.5).sin();
            s0.w_ro_lr[1][f] = 0.20 * ((f as f64) * 0.53 - 0.3).cos();
            for k in 0..GRA_Z_HEAD_DIM {
                s0.w_ro_head[k][0][f] = 0.08 * (((k * 5 + f * 3) as f64) * 0.37).sin();
                s0.w_ro_head[k][1][f] = 0.07 * (((k * 7 + f * 2) as f64) * 0.29).cos();
            }
        }
        m.t_reflections[0] = SparseErTapF64 {
            delay_samples_48k: 19.5,
            gain_l: 0.22,
            gain_r: -0.18,
            damp_log2_fc_hz: 11.5,
        };
        m.temporal_route.sense_in_l = [0.45, 0.25, 0.0, 0.0];
        m.temporal_route.sense_in_r = [0.40, 0.20, 0.0, 0.0];
        m.temporal_route.sense_vca_params = [0.04, 0.125, -3.0, 0.35, 0.05, 30.0];
        m.pooled_q.pre_mix = 0.2;
        m.pooled_q.gamma_bc = 0.35;
        m.pooled_q.zoh_rate_hz = 16_000.0;
        m.pooled_q.beta_q = 2.0;

        let xi_dim = p_knobs * 3;
        let mut gra = GraParamsF64::zeros(xi_dim);
        gra.active = true;
        gra.has_rat_direct = true;
        gra.trust_radius = 1.3;
        gra.anchor_margin = 1.1;
        for r in 0..16 {
            for c in 0..xi_dim {
                gra.mat.w_in[r][c] = 0.30 * ((((r * 5 + c * 3 + 1) & 15) as f64) - 7.5) * 0.125;
            }
            for c in 0..16 {
                gra.mat.w_g[r][c] = 0.35 * ((((r * 7 + c * 3) & 7) as f64) - 3.5) * 0.2;
                gra.mat.w_v[r][c] = 0.28 * ((((r * 3 + c * 5) & 7) as f64) - 3.5) * 0.2;
                gra.mat.w_o[r][c] = 0.22 * ((((r * 5 + c * 7) & 7) as f64) - 3.5) * 0.2;
                gra.mat.w_num[r][c] = 0.95 * ((((r * 11 + c * 3) & 7) as f64) - 3.5) * 0.25;
            }
        }
        for r in 0..8 {
            for c in 0..16 {
                gra.mat.w_den[r][c] = 0.18 * ((((r * 3 + c * 5) & 7) as f64) - 3.5) * 0.15;
            }
        }
        for o in 0..GRA_OUT_DELTA_DIM {
            for k in 1..16 {
                gra.mat.v_proto[k][o] = 0.05 * ((((k * 7 + o * 5) & 7) as f64) - 3.5);
            }
            for k in 0..16 {
                gra.mat.w_rat_direct[o][k] = 0.025 * ((((o * 3 + k * 7) & 7) as f64) - 3.5);
            }
        }
        gra.enforce_anchor_invariant();
        (m, gra)
    }

    /// verify[train.pipeline.control-projection-fit]
    #[test]
    fn test_uatt_through_3khz_ctrl_latch_into_control_bus_v5_central_fd_lt_1e6() {
        let sr = 48_000.0;
        let n: usize = 1_024;
        let in_l: Vec<f64> = (0..n)
            .map(|i| {
                let t = (i as f64) / sr;
                0.35 * (TAU * 210.0 * t).sin() + 0.25 * (TAU * 870.0 * t).cos()
            })
            .collect();
        let in_r: Vec<f64> = (0..n)
            .map(|i| {
                let t = (i as f64) / sr;
                0.30 * (TAU * 260.0 * t).cos() + 0.20 * (TAU * 1_120.0 * t).sin()
            })
            .collect();
        let tgt_l: Vec<f64> = in_l.iter().map(|&x| (1.5 * x).tanh() * 0.6).collect();
        let tgt_r: Vec<f64> = in_r.iter().map(|&x| (1.3 * x).tanh() * 0.55).collect();
        let dry_guide = build_dry_guide_signal(&in_l, &in_r, false);
        let uatt_cfg = UattLossConfig {
            sample_rate_hz: sr,
            is_stereo: true,
            ..UattLossConfig::default()
        };
        let mut uatt_loss = UattLossEvaluator::new(&dry_guide, &tgt_l, &tgt_r, uatt_cfg).unwrap();
        let weights = UattLossWeights::default();

        let (model, gra) = build_rich_v5_model_and_gra(16);
        let cfg = SonaV5EvalConfig {
            tier: Tier::Lite,
            sample_rate_hz: sr,
            oversample_factor: 1,
            allow_mono_4lane: false,
            ..SonaV5EvalConfig::default()
        };

        let phys: [f64; 16] = core::array::from_fn(|k| 0.15 + 0.045 * (k as f64));
        let (xi, _) = fill_xi_from_controls_f64(&model.controls, &phys);
        let out_stat = eval_v5_gra_stationary_uatt_and_grads(
            &model,
            &gra,
            &xi,
            &in_l,
            &in_r,
            &cfg,
            &mut uatt_loss,
            &weights,
        )
        .unwrap();

        let mut eval_stat_loss = |cand_gra: &GraParamsF64| -> f64 {
            let (_, g81) = eval_gra_static_forward_f64(cand_gra, &xi);
            let mut em = model.clone();
            let mut ec = cfg;
            apply_gra_81_ctrl_latch_into(&model, &cfg, &g81, &mut em, &mut ec);
            let fwd = eval_v5_model_forward(&em, &in_l, &in_r, &ec).unwrap();
            uatt_loss
                .eval_and_adjoint(&fwd.out_l, &fwd.out_r, &weights, None, None)
                .unwrap()
                .total
        };

        let eps = 2.5e-5;
        fn central_fd4<F: FnMut(&GraParamsF64) -> f64>(
            eval_fn: &mut F,
            base: &GraParamsF64,
            mutate: fn(&mut GraParamsF64, f64),
            eps: f64,
        ) -> f64 {
            let mut g_p1 = base.clone();
            let mut g_m1 = base.clone();
            let mut g_p2 = base.clone();
            let mut g_m2 = base.clone();
            mutate(&mut g_p1, eps);
            mutate(&mut g_m1, -eps);
            mutate(&mut g_p2, 2.0 * eps);
            mutate(&mut g_m2, -2.0 * eps);
            (8.0 * (eval_fn(&g_p1) - eval_fn(&g_m1)) - (eval_fn(&g_p2) - eval_fn(&g_m2)))
                / (12.0 * eps)
        }
        type GraMut = fn(&mut GraParamsF64, f64);
        let stat_probes: [(&str, f64, GraMut); 11] = [
            ("w_in[0][0]", out_stat.gra_grads.mat.w_in[0][0], |g, d| {
                g.mat.w_in[0][0] += d
            }),
            (
                "w_in[15][47]",
                out_stat.gra_grads.mat.w_in[15][47],
                |g, d| g.mat.w_in[15][47] += d,
            ),
            ("w_g[2][4]", out_stat.gra_grads.mat.w_g[2][4], |g, d| {
                g.mat.w_g[2][4] += d
            }),
            ("w_v[3][5]", out_stat.gra_grads.mat.w_v[3][5], |g, d| {
                g.mat.w_v[3][5] += d
            }),
            ("w_o[1][6]", out_stat.gra_grads.mat.w_o[1][6], |g, d| {
                g.mat.w_o[1][6] += d
            }),
            ("w_den[1][3]", out_stat.gra_grads.mat.w_den[1][3], |g, d| {
                g.mat.w_den[1][3] += d
            }),
            ("w_num[4][7]", out_stat.gra_grads.mat.w_num[4][7], |g, d| {
                g.mat.w_num[4][7] += d
            }),
            (
                "v_proto[2][35]",
                out_stat.gra_grads.mat.v_proto[2][35],
                |g, d| g.mat.v_proto[2][35] += d,
            ),
            (
                "w_rat_direct[57][1]",
                out_stat.gra_grads.mat.w_rat_direct[57][1],
                |g, d| g.mat.w_rat_direct[57][1] += d,
            ),
            (
                "w_rat_direct[31][2]",
                out_stat.gra_grads.mat.w_rat_direct[31][2],
                |g, d| g.mat.w_rat_direct[31][2] += d,
            ),
            (
                "w_rat_direct[49][3]",
                out_stat.gra_grads.mat.w_rat_direct[49][3],
                |g, d| g.mat.w_rat_direct[49][3] += d,
            ),
        ];
        for (name, ana, mutate) in stat_probes {
            let fd = central_fd4(&mut eval_stat_loss, &gra, mutate, eps);
            let rel = (ana - fd).abs() / fd.abs().max(1.0e-7);
            assert!(
                rel < 1.0e-6,
                "stationary UATT->GRA FD mismatch on {name}: ana={ana:.10e}, fd={fd:.10e}, rel={rel:.3e}"
            );
        }

        let mut eval_model_loss = |cand_m: &SonaV5ModelF64| -> f64 {
            let (_, g81) = eval_gra_static_forward_f64(&gra, &xi);
            let mut em = cand_m.clone();
            let mut ec = cfg;
            apply_gra_81_ctrl_latch_into(cand_m, &cfg, &g81, &mut em, &mut ec);
            let fwd = eval_v5_model_forward(&em, &in_l, &in_r, &ec).unwrap();
            uatt_loss
                .eval_and_adjoint(&fwd.out_l, &fwd.out_r, &weights, None, None)
                .unwrap()
                .total
        };
        {
            let mut mp = model.clone();
            let mut mm = model.clone();
            mp.strips[0].z_stage_l_g[1][2] += eps;
            mm.strips[0].z_stage_l_g[1][2] -= eps;
            let fd = (eval_model_loss(&mp) - eval_model_loss(&mm)) / (2.0 * eps);
            let ana = out_stat.strip_ctrl_grads[0].z_stage_l_g[1][2];
            let rel = (ana - fd).abs() / fd.abs().max(1.0e-7);
            assert!(rel < 1.0e-6, "z_stage_l_g FD rel={rel:.3e}");
        }
        {
            let mut mp = model.clone();
            let mut mm = model.clone();
            mp.strips[0].w_ro_head[2][0][14] += eps;
            mm.strips[0].w_ro_head[2][0][14] -= eps;
            let fd = (eval_model_loss(&mp) - eval_model_loss(&mm)) / (2.0 * eps);
            let ana = out_stat.strip_ctrl_grads[0].w_ro_head[2][0][14];
            let rel = (ana - fd).abs() / fd.abs().max(1.0e-7);
            assert!(rel < 1.0e-6, "w_ro_head FD rel={rel:.3e}");
        }

        // Time-varying 3 kHz MODE_A_SWEEP trajectory central-FD check (rel_err < 1e-6).
        let n_ticks = n.div_ceil(16);
        let xi_ticks: Vec<[f64; GRA_MAX_XI]> = (0..n_ticks)
            .map(|tk| {
                let frac = (tk as f64) / ((n_ticks - 1).max(1) as f64);
                let u_t: [f64; 16] = core::array::from_fn(|k| {
                    (0.1 + 0.8 * frac + 0.03 * (k as f64)).clamp(0.0, 1.0)
                });
                fill_xi_from_controls_f64(&model.controls, &u_t).0
            })
            .collect();

        let out_traj = eval_v5_gra_3khz_trajectory_uatt_and_grads(
            &model,
            &gra,
            &xi_ticks,
            &in_l,
            &in_r,
            &cfg,
            false,
            &mut uatt_loss,
            &weights,
        )
        .unwrap();

        let mut eval_traj_loss = |cand_gra: &GraParamsF64| -> f64 {
            let (ol, or) = eval_v5_gra_3khz_trajectory_forward(
                &model, cand_gra, &xi_ticks, &in_l, &in_r, &cfg, false,
            )
            .unwrap();
            uatt_loss
                .eval_and_adjoint(&ol, &or, &weights, None, None)
                .unwrap()
                .total
        };

        for (name, ana, mutate) in [
            (
                "traj w_in[1][45]",
                out_traj.gra_grads.mat.w_in[1][45],
                (|g: &mut GraParamsF64, d: f64| g.mat.w_in[1][45] += d) as GraMut,
            ),
            (
                "traj w_rat_direct[0][3]",
                out_traj.gra_grads.mat.w_rat_direct[0][3],
                |g, d| g.mat.w_rat_direct[0][3] += d,
            ),
            (
                "traj v_proto[4][57]",
                out_traj.gra_grads.mat.v_proto[4][57],
                |g, d| g.mat.v_proto[4][57] += d,
            ),
            (
                "traj w_rat_direct[32][5]",
                out_traj.gra_grads.mat.w_rat_direct[32][5],
                |g, d| g.mat.w_rat_direct[32][5] += d,
            ),
        ] {
            let fd = central_fd4(&mut eval_traj_loss, &gra, mutate, eps);
            let rel = (ana - fd).abs() / fd.abs().max(1.0e-7);
            assert!(
                rel < 1.0e-6,
                "3 kHz trajectory UATT->GRA FD mismatch on {name}: ana={ana:.10e}, fd={fd:.10e}, rel={rel:.3e}"
            );
        }

        // Multi-chunk streamed BPTT (chunk_frames = 64 -> 16 chunks) must match single-chunk 0-ULP.
        let mut small_chunk_cfg = cfg;
        small_chunk_cfg.chunk_frames = 64;
        let out_chunked = eval_v5_gra_3khz_trajectory_uatt_and_grads(
            &model,
            &gra,
            &xi_ticks,
            &in_l,
            &in_r,
            &small_chunk_cfg,
            false,
            &mut uatt_loss,
            &weights,
        )
        .unwrap();
        assert_eq!(
            out_chunked.loss.total.to_bits(),
            out_traj.loss.total.to_bits()
        );
        assert_eq!(out_chunked.adj_ticks, out_traj.adj_ticks);
        assert_eq!(out_chunked.gra_grads, out_traj.gra_grads);
        assert_eq!(out_chunked.strip_ctrl_grads, out_traj.strip_ctrl_grads);
        assert_eq!(out_chunked.base_model_grads, out_traj.base_model_grads);
    }
}
