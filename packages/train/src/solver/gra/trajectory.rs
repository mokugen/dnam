//! End-to-end stationary and `3 kHz` `MODE_A_SWEEP` trajectory evaluators & reverse-mode
//! adjoints from [`UattLossEvaluator`] through `3 kHz` `ctrl_latch` into [`GraParamsF64`],
//! [`SonaV5ModelF64`], and per-strip modulation weights (`ADR-0030`,
//! `ref[train.pipeline.control-projection-fit]`).

use dnam_vm::control::bus::dispatch::MICRO_RAMP_FRAMES;
use dnam_vm::control::gra::{GRA_MAX_XI, GRA_OUT_DELTA_DIM};

use crate::error::TrainError;
use crate::perceptual::loss::{UattLossBreakdown, UattLossEvaluator, UattLossWeights};
use crate::solver::eval::chunked::{
    ChunkFrameTape, ResolvedEvalPlan, step_host_frame_forward, step_host_frame_reverse,
};
use crate::solver::eval::{
    LModalBiquadGradsF64, PooledPGradsF64, SonaV5EvalConfig, SonaV5EvalGrads, SonaV5EvalState,
    SonaV5StripGradsF64, SparseErTapGradsF64, eval_v5_model_chunked_bptt, eval_v5_model_forward,
};
use crate::solver::model::{SONA_V5_STRIPS_ULTRA, SonaV5ModelF64};
use crate::solver::pooled::op_n_pre::OpNPreGrads;
use crate::solver::pooled::op_t_quad::OpTQuadAdjointGrads;
use crate::solver::pooled::op_t_quad::adjoint::OpTQuadReverseState;
use crate::solver::pooled::op_t_quad::forward::{OpTQuadChunkCheckpoint, OpTQuadStepState};

use super::ctrl_latch::{
    apply_gra_81_ctrl_latch_into, build_3khz_microchunk_schedule_81,
    pullback_3khz_microchunk_schedule_81, pullback_gra_81_ctrl_latch,
};
use super::forward_bwd::{eval_gra_static_forward_f64, eval_gra_static_reverse_f64};
use super::{GraGradsF64, GraParamsF64, StripCtrlGradsF64};

/// Output of [`eval_v5_gra_stationary_uatt_and_grads`].
#[derive(Clone, Debug)]
pub struct GraStationaryOutput {
    /// Rendered Left channel output (`1x` host rate).
    pub out_l: Vec<f64>,
    /// Rendered Right channel output (`1x` host rate).
    pub out_r: Vec<f64>,
    /// Evaluated `8-Domain UATT` loss breakdown (`w_mse == 0.0`).
    pub loss: UattLossBreakdown,
    /// `81`-target `GRA(u)` output vector for this stationary stem.
    pub gra_81: [f64; GRA_OUT_DELTA_DIM],
    /// Exact reverse-mode gradient `dL / d(gra_81)` (`81`-D) used by `"GRAS"` summaries.
    pub adj_gra_81: [f64; GRA_OUT_DELTA_DIM],
    /// Exact reverse-mode gradients wrt every `ControlBusV5Wire` parameter.
    pub gra_grads: GraGradsF64,
    /// Exact reverse-mode gradients wrt base [`SonaV5ModelF64`] parameters.
    pub base_model_grads: SonaV5EvalGrads,
    /// Exact reverse-mode gradients wrt per-strip `z_stage_*` and `W_ro_head` modulation weights.
    pub strip_ctrl_grads: Box<[StripCtrlGradsF64; SONA_V5_STRIPS_ULTRA]>,
}

/// Evaluates a stationary control stem `(in_l, in_r)` at basis coordinates `xi` through
/// `GRA(u)` -> `ctrl_latch` -> [`eval_v5_model_chunked_bptt`] -> [`UattLossEvaluator`], returning
/// exact reverse-mode gradients into `GraParamsF64`, `SonaV5ModelF64`, and `Strip` modulation
/// weights (`ref[train.pipeline.control-projection-fit]`).
#[allow(clippy::too_many_arguments)]
pub fn eval_v5_gra_stationary_uatt_and_grads(
    base_model: &SonaV5ModelF64,
    gra: &GraParamsF64,
    xi: &[f64; GRA_MAX_XI],
    in_l: &[f64],
    in_r: &[f64],
    base_cfg: &SonaV5EvalConfig,
    uatt_loss: &mut UattLossEvaluator,
    loss_weights: &UattLossWeights,
) -> Result<GraStationaryOutput, TrainError> {
    let (gra_tape, gra_81) = eval_gra_static_forward_f64(gra, xi);
    let mut eff_model = base_model.clone();
    let mut eff_cfg = *base_cfg;
    apply_gra_81_ctrl_latch_into(base_model, base_cfg, &gra_81, &mut eff_model, &mut eff_cfg);

    let fwd = eval_v5_model_forward(&eff_model, in_l, in_r, &eff_cfg)?;
    let n = fwd.out_l.len();
    let mut adj_l = vec![0.0_f64; n];
    let mut adj_r = vec![0.0_f64; n];
    let loss = uatt_loss.eval_and_adjoint(
        &fwd.out_l,
        &fwd.out_r,
        loss_weights,
        Some(&mut adj_l),
        Some(&mut adj_r),
    )?;
    let bptt = eval_v5_model_chunked_bptt(&eff_model, in_l, in_r, &adj_l, &adj_r, &eff_cfg)?;

    let mut base_model_grads = SonaV5EvalGrads::zero();
    let mut strip_ctrl_grads = Box::new([StripCtrlGradsF64::zero(); SONA_V5_STRIPS_ULTRA]);
    let mut adj_gra_81 = [0.0_f64; GRA_OUT_DELTA_DIM];
    pullback_gra_81_ctrl_latch(
        base_model,
        base_cfg,
        &gra_81,
        &bptt.grads,
        &mut base_model_grads,
        &mut strip_ctrl_grads,
        &mut adj_gra_81,
    );

    let mut gra_grads = GraGradsF64::zero();
    eval_gra_static_reverse_f64(gra, &gra_tape, &adj_gra_81, &[0.0; 16], &mut gra_grads);

    Ok(GraStationaryOutput {
        out_l: bptt.out_l,
        out_r: bptt.out_r,
        loss,
        gra_81,
        adj_gra_81,
        gra_grads,
        base_model_grads,
        strip_ctrl_grads,
    })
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

#[derive(Clone)]
struct TrajectoryChunkCheckpoint {
    eval_state: SonaV5EvalState,
    op_t_ckpts: [Option<OpTQuadChunkCheckpoint>; 4],
}

#[inline]
fn sentinel_pair_for_equality(inputs_equal: bool) -> (&'static [f64], &'static [f64]) {
    const ZERO_SENTINEL: [f64; 1] = [0.0];
    const ONE_SENTINEL: [f64; 1] = [1.0];
    if inputs_equal {
        (&ZERO_SENTINEL, &ZERO_SENTINEL)
    } else {
        (&ZERO_SENTINEL, &ONE_SENTINEL)
    }
}

fn reset_eval_grads_zero(g: &mut SonaV5EvalGrads) {
    g.strips.fill(SonaV5StripGradsF64::zero());
    g.t_dense_l.fill(0.0);
    g.t_dense_r.fill(0.0);
    g.l_modal.fill(LModalBiquadGradsF64::default());
    g.t_sparse_er.fill(SparseErTapGradsF64::default());
    g.transport_quads.fill(OpTQuadAdjointGrads::default());
    g.g_di_lr = [0.0; 2];
    g.tier_gain_trim = 0.0;
    g.pooled_p = PooledPGradsF64::default();
    g.d_op_t_gain = 0.0;
    g.d_node0_ret_lr = [0.0; 2];
    g.d_opt_to_lr = [[0.0; 2]; 16];
    g.d_node1_send_lr = [0.0; 2];
    g.d_node1_ret_lr = [0.0; 2];
    g.d_node1_fb_gain = 0.0;
    g.d_node1_tau_fb_48k = 0.0;
    g.d_pooled_q = OpNPreGrads::default();
    g.d_q_zoh_rate_hz = 0.0;
    g.d_q_node0_mix = 0.0;
    g.d_q_node2_mix = 0.0;
    g.d_tank_dry_mix = 0.0;
    g.d_wet_scale = 0.0;
    g.d_slot31_lr = [0.0; 2];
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
    let (sentinel_l, sentinel_r) = sentinel_pair_for_equality(in_l == in_r);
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
    let mut plan = ResolvedEvalPlan::build(&eff_model, &eff_cfg, sentinel_l, sentinel_r);
    let mut state = SonaV5EvalState {
        pooled_p: plan.p_params.initial_state(),
        ..SonaV5EvalState::default()
    };
    let mut op_t_fwd =
        plan.init_op_t_bank(&eff_model, n, base_cfg.sample_rate_hz.max(44_100.0), false);
    let mut out_l = vec![0.0_f64; n];
    let mut out_r = vec![0.0_f64; n];

    for (m, gra_m) in micro_sched.iter().enumerate() {
        let start = m * micro;
        let end = (start + micro).min(n);
        if m > 0 {
            apply_gra_81_ctrl_latch_into(base_model, base_cfg, gra_m, &mut eff_model, &mut eff_cfg);
            plan = ResolvedEvalPlan::build(&eff_model, &eff_cfg, sentinel_l, sentinel_r);
        }
        for t in start..end {
            let (y, _) = step_host_frame_forward(
                t,
                in_l[t],
                in_r[t],
                &eff_model,
                &eff_cfg,
                &plan,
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
    let (sentinel_l, sentinel_r) = sentinel_pair_for_equality(in_l == in_r);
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
    if !micro_sched.is_empty() {
        apply_gra_81_ctrl_latch_into(
            base_model,
            base_cfg,
            &micro_sched[0],
            &mut eff_model,
            &mut eff_cfg,
        );
    }
    let first_plan = ResolvedEvalPlan::build(&eff_model, &eff_cfg, sentinel_l, sentinel_r);
    let mut state = SonaV5EvalState {
        pooled_p: first_plan.p_params.initial_state(),
        ..SonaV5EvalState::default()
    };
    let mut op_t_fwd = first_plan.init_op_t_bank(&eff_model, n, sr, false);
    let mut out_l = vec![0.0_f64; n];
    let mut out_r = vec![0.0_f64; n];
    let mut checkpoints = Vec::with_capacity(num_chunks);

    // Pass 1: Streamed forward trajectory recording only chunk-boundary recursive checkpoints.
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
            let plan = ResolvedEvalPlan::build(&eff_model, &eff_cfg, sentinel_l, sentinel_r);
            for t in start..end {
                let (y, _) = step_host_frame_forward(
                    t,
                    in_l[t],
                    in_r[t],
                    &eff_model,
                    &eff_cfg,
                    &plan,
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

    // Pass 2: Reverse chunked BPTT replay with bounded chunk tape and reused micro_grads scratch.
    let mut adj_state = SonaV5EvalState::default();
    let mut op_t_rev: [Option<OpTQuadReverseState>; 4] =
        core::array::from_fn(|q| op_t_fwd[q].as_ref().map(|_| OpTQuadReverseState::new(n)));
    let mut base_model_grads = SonaV5EvalGrads::zero();
    let mut strip_ctrl_grads = Box::new([StripCtrlGradsF64::zero(); SONA_V5_STRIPS_ULTRA]);
    let mut adj_micro = vec![[0.0_f64; GRA_OUT_DELTA_DIM]; micro_sched.len()];
    let mut micro_grads = SonaV5EvalGrads::zero();
    let max_chunk_frames = (chunk_micros * micro).min(n);
    let mut chunk_tapes: Vec<ChunkFrameTape> = Vec::with_capacity(max_chunk_frames);
    let mut chunk_plans: Vec<ResolvedEvalPlan> =
        Vec::with_capacity(chunk_micros.min(micro_sched.len()));

    for c in (0..num_chunks).rev() {
        let m_start = c * chunk_micros;
        let m_end = (m_start + chunk_micros).min(micro_sched.len());
        let frame_start = m_start * micro;
        let frame_end = (m_end * micro).min(n);
        let ckpt = &checkpoints[c];
        let mut replay_state = ckpt.eval_state.clone();
        for q in 0..4 {
            if let (Some(fw), Some(oc)) = (op_t_fwd[q].as_mut(), ckpt.op_t_ckpts[q].as_ref()) {
                fw.restore_for_chunk_replay(oc, frame_end - frame_start);
            }
        }
        chunk_tapes.clear();
        chunk_plans.clear();
        for (m, gra_m) in micro_sched.iter().enumerate().take(m_end).skip(m_start) {
            let start = m * micro;
            let end = (start + micro).min(n);
            apply_gra_81_ctrl_latch_into(base_model, base_cfg, gra_m, &mut eff_model, &mut eff_cfg);
            let plan = ResolvedEvalPlan::build(&eff_model, &eff_cfg, sentinel_l, sentinel_r);
            for t in start..end {
                let (_, tape_opt) = step_host_frame_forward(
                    t,
                    in_l[t],
                    in_r[t],
                    &eff_model,
                    &eff_cfg,
                    &plan,
                    &mut replay_state,
                    &mut op_t_fwd,
                    true,
                );
                chunk_tapes.push(tape_opt.expect("recorded frame tape"));
            }
            chunk_plans.push(plan);
        }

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
            let plan = &chunk_plans[m - m_start];
            reset_eval_grads_zero(&mut micro_grads);
            for t in (start..end).rev() {
                step_host_frame_reverse(
                    t,
                    [adj_l[t], adj_r[t]],
                    &eff_model,
                    &eff_cfg,
                    plan,
                    &chunk_tapes[t - frame_start],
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

    for q in 0..4 {
        if let Some(rv) = op_t_rev[q].as_ref() {
            base_model_grads.transport_quads[q].accumulate(&rv.grads);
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

    use dnam_kernels::{SONA_V5_CELLS_PER_STRIP, SONA_V5_FEATURES_PER_STRIP, SONA_V5_STAGES_L};
    use dnam_vm::Tier;
    use dnam_vm::bin::ControlClampDescriptorWire;
    use dnam_vm::control::descriptor::compute_scale_offset_norm;
    use dnam_vm::control::gra::GRA_Z_HEAD_DIM;
    use zerocopy::FromZeros;
    use zerocopy::byteorder::little_endian::F32;

    use crate::perceptual::loss::{UattLossConfig, build_dry_guide_signal};
    use crate::solver::gra::forward_bwd::fill_xi_from_controls_f64;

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
        m.l_modal[0].log2_fc_hz = 9.5;
        m.l_modal[0].k = 0.7;
        m.l_modal[0].b_gamma = 0.8;
        m.l_modal[0].w_lp_l = 0.35;
        m.l_modal[0].w_lp_r = 0.30;
        m.pooled_q.node0_mix = 0.2;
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

        // 4th-order central finite difference eliminates O(eps^2) nonlinear curvature while
        // avoiding UattLossEvaluator (~O(1e3)) f64 cancellation (matches evaluator.rs).
        let eps = 5.0e-6;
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
