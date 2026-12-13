//! Streamed `16,384`-frame chunked-BPTT driver for [`SonaV5ModelF64`], direct `HB31_LIVE` `2x`
//! `UattLossEvaluator` trajectory evaluation (`-80 dB` `band_floor`), and deterministic `0-ULP`
//! multi-core stem sharding (`ADR-0030`, `ref[train.pipeline.webgpu-scans-and-ozaki]`,
//! `ref[train.pipeline.backbone-trajectory-opt]`).

mod frame_step;

use dnam_kernels::{
    OS_RATE_THRESH_192K_352K8_HZ, decim47_live_table_index, os_rate_bracket_from_sr_hz,
    sharp3_table_index,
};
use dnam_vm::bin::{DNBN_FLAG_SINGLE_INPUT, DNBN_FLAG_STEREO_OUT, DNBN_FLAG_WET_POLARITY_INV};

use crate::error::TrainError;
use crate::perceptual::loss::{UattLossBreakdown, UattLossEvaluator, UattLossWeights};
use crate::runner::parallel::{ParallelRunnerConfig, deterministic_map_ordered};
use crate::solver::model::{SonaV5ModelF64, StereoTrainingPairs};
use crate::solver::pooled::op_n_pre::OpNPreResolved;
use crate::solver::pooled::op_t_quad::adjoint::OpTQuadReverseState;
use crate::solver::pooled::op_t_quad::forward::{
    OpTQuadChunkCheckpoint, OpTQuadStepState, OpTResolvedParams,
};
use crate::solver::pooled::op_t_quad::grads::OpTCbLfoContext;
use crate::solver::pooled::op_t_quad::is_op_t_quad_active;
use crate::wide_gram::Wide192Accum;

use super::hb31::{CORE_PDC_BYPASS_1X, CORE_PDC_LIVE_2X, Node1BridgeParamsF64};
use super::node2_bptt::{ResolvedLModalF64, ResolvedSparseErTapF64};
use super::pooled_p_bptt::PooledPParamsF64;
use super::{SonaV5EvalConfig, SonaV5EvalGrads, SonaV5EvalState};
pub(crate) use frame_step::{ChunkFrameTape, step_host_frame_forward, step_host_frame_reverse};

/// Output of [`eval_v5_model_forward`].
#[derive(Clone, Debug)]
pub struct SonaV5ForwardOutput {
    /// Rendered Left channel output (`1x` host rate).
    pub out_l: Vec<f64>,
    /// Rendered Right channel output (`1x` host rate).
    pub out_r: Vec<f64>,
    /// Terminal recursive state at the end of the sequence.
    pub final_state: SonaV5EvalState,
    /// `true` if the `0-ULP` `1 -> 1` 4-lane mono fast path was taken.
    pub used_mono_4lane: bool,
}

/// Output of [`eval_v5_model_chunked_bptt`] and [`eval_v5_model_forward_and_bptt`].
#[derive(Clone, Debug)]
pub struct SonaV5BpttOutput {
    /// Rendered Left channel output (`1x` host rate).
    pub out_l: Vec<f64>,
    /// Rendered Right channel output (`1x` host rate).
    pub out_r: Vec<f64>,
    /// Exact parameter gradients across all `SONA v5.0` operators.
    pub grads: SonaV5EvalGrads,
    /// Terminal recursive state at the end of the sequence.
    pub final_state: SonaV5EvalState,
    /// Number of streamed BPTT chunks processed.
    pub num_chunks: usize,
    /// `true` if the `0-ULP` `1 -> 1` 4-lane mono fast path was taken.
    pub used_mono_4lane: bool,
}

/// Deterministic `0-ULP` multi-stem evaluation result returned by [`eval_v5_stems_parallel_0ulp`].
#[derive(Clone, Debug)]
pub struct SonaV5ParallelStemResult {
    /// Canonically summed parameter gradients across all stems (`0-ULP` `1`-thread == `N`-thread).
    pub grads: SonaV5EvalGrads,
    /// Canonically merged `Wide192` `STAT` energy checksum across all stems (`0-ULP`).
    pub output_energy_wide: Wide192Accum,
    /// Per-stem rendered stereo outputs `(out_l, out_r)` in canonical stem index order.
    pub stem_outputs: Vec<(Vec<f64>, Vec<f64>)>,
}

pub(crate) struct ResolvedEvalPlan {
    active_strips: usize,
    n_dense: usize,
    n_modal: usize,
    active_quads: usize,
    m_core: usize,
    f_s_core: f64,
    pdc_samples: usize,
    decim47_table: usize,
    use_sharp3: bool,
    sharp3_table: usize,
    single_input: bool,
    mono_out: bool,
    mono_4lane: bool,
    polarity_sign: f64,
    eff_trim: f64,
    op_t_gain: f64,
    op_t_gain_open: bool,
    q_node0_mix: f64,
    q_node0_open: bool,
    q_node2_mix: f64,
    q_node2_open: bool,
    q_zoh_rate_open: bool,
    q_resolved: OpNPreResolved,
    pub(crate) p_params: PooledPParamsF64,
    node1_params: Node1BridgeParamsF64,
    l_modal: Vec<ResolvedLModalF64>,
    er_taps: Vec<ResolvedSparseErTapF64>,
    cb_masks: [u8; 4],
    d_os_taps: [[f64; 4]; 4],
}

impl ResolvedEvalPlan {
    pub(crate) fn build(
        model: &SonaV5ModelF64,
        cfg: &SonaV5EvalConfig,
        in_l: &[f64],
        in_r: &[f64],
    ) -> Self {
        let tier = cfg.tier;
        let sr = cfg.sample_rate_hz.max(44_100.0);
        let rate_bracket = os_rate_bracket_from_sr_hz(sr as f32);
        let decim47_table = decim47_live_table_index(rate_bracket);
        let sharp3_table = sharp3_table_index(rate_bracket);
        let m_core = if cfg.oversample_factor >= 2 && (sr as f32) <= OS_RATE_THRESH_192K_352K8_HZ {
            2
        } else {
            1
        };
        let use_sharp3 = m_core == 1 && (sr as f32) > OS_RATE_THRESH_192K_352K8_HZ;
        let f_s_core = sr * (m_core as f64);
        let pdc_samples = if m_core == 2 {
            CORE_PDC_LIVE_2X
        } else if use_sharp3 {
            CORE_PDC_BYPASS_1X
        } else {
            2
        };
        let active_strips = SonaV5ModelF64::tier_strip_count(tier);
        let n_dense = SonaV5ModelF64::tier_t_dense_taps(tier);
        let n_modal = SonaV5ModelF64::tier_l_modal_count(tier);
        let n_er = SonaV5ModelF64::tier_t_sparse_er_count(tier);
        let active_quads = SonaV5ModelF64::tier_transport_quad_count(tier);

        let single_input = (model.header_flags & DNBN_FLAG_SINGLE_INPUT) != 0;
        let mono_out = (model.header_flags & DNBN_FLAG_STEREO_OUT) == 0;
        let polarity_sign = if (model.header_flags & DNBN_FLAG_WET_POLARITY_INV) != 0 {
            -1.0
        } else {
            1.0
        };
        let eff_trim = polarity_sign * model.tier_gain_trim[tier.index()].clamp(0.0625, 16.0);

        let p_params = PooledPParamsF64::from_model(&model.pooled_p, sr, m_core);
        let node1_params = Node1BridgeParamsF64::from_route(&model.temporal_route, sr, m_core);

        let op_t_raw = model.pooled_p.crossbar_op_gains[1];
        let op_t_gain = if op_t_raw.is_finite() {
            op_t_raw.clamp(0.0, 4.0)
        } else {
            0.0
        };
        let op_t_gain_open = op_t_raw.is_finite() && op_t_raw > 0.0 && op_t_raw < 4.0;

        let q = &model.pooled_q;
        let q_node0_mix = q.node0_mix.clamp(0.0, 1.0);
        let q_node0_open = q.node0_mix > 0.0 && q.node0_mix < 1.0;
        let q_node2_mix = q.node2_mix.clamp(0.0, 1.0);
        let q_node2_open = q.node2_mix > 0.0 && q.node2_mix < 1.0;
        let zoh_hold = q.zoh_hold_depth_48k();
        let q_zoh_rate_open = q.zoh_rate_hz > 10.0 && q.zoh_rate_hz < 48_000.0;
        let q_resolved =
            OpNPreResolved::new_with_kappa(q.gamma_bc, zoh_hold, q.kappa_h, q.beta_q, sr);

        let l_modal = model.l_modal[..n_modal]
            .iter()
            .map(|b| ResolvedLModalF64::from_biquad(b, sr))
            .collect();
        let er_taps = model.t_sparse_er[..n_er]
            .iter()
            .map(|t| ResolvedSparseErTapF64::from_tap(t, sr))
            .collect();

        let mut cb_masks = [0_u8; 4];
        let mut d_os_taps = [[0.0_f64; 4]; 4];
        for q_idx in 0..active_quads {
            let mut mask = 0_u8;
            for k in 0..4 {
                let w = model.temporal_route.opt_to_lr[q_idx * 4 + k];
                if w[0] != 0.0 || w[1] != 0.0 {
                    mask |= 1 << k;
                    d_os_taps[q_idx][k] = pdc_samples as f64;
                }
            }
            cb_masks[q_idx] = mask;
        }

        let inputs_equal = single_input || (in_l.len() == in_r.len() && in_l == in_r);
        let sym_node2 = (model.g_di_lr[0] - model.g_di_lr[1]).abs() == 0.0
            && model.t_dense_l[..n_dense] == model.t_dense_r[..n_dense]
            && model.l_modal[..n_modal]
                .iter()
                .all(|m| m.w_lp_l == m.w_lp_r && m.w_bp_l == m.w_bp_r)
            && model.t_sparse_er[..n_er]
                .iter()
                .all(|e| e.gain_l == e.gain_r);
        let mono_4lane = cfg.allow_mono_4lane
            && inputs_equal
            && (cfg.slot31_lr[0] - cfg.slot31_lr[1]).abs() == 0.0
            && model.is_mono_4lane_eligible(tier)
            && sym_node2
            && !node1_params.active
            && !p_params.active
            && q_node0_mix == 0.0
            && q_node2_mix == 0.0
            && op_t_gain == 0.0
            && model.temporal_route.node0_ret_lr == [0.0; 2];

        Self {
            active_strips,
            n_dense,
            n_modal,
            active_quads,
            m_core,
            f_s_core,
            pdc_samples,
            decim47_table,
            use_sharp3,
            sharp3_table,
            single_input,
            mono_out,
            mono_4lane,
            polarity_sign,
            eff_trim,
            op_t_gain,
            op_t_gain_open,
            q_node0_mix,
            q_node0_open,
            q_node2_mix,
            q_node2_open,
            q_zoh_rate_open,
            q_resolved,
            p_params,
            node1_params,
            l_modal,
            er_taps,
            cb_masks,
            d_os_taps,
        }
    }

    pub(crate) fn init_op_t_bank(
        &self,
        model: &SonaV5ModelF64,
        n_total: usize,
        sr: f64,
        record_trace: bool,
    ) -> [Option<OpTQuadStepState>; 4] {
        let cb_lfo = OpTCbLfoContext::default();
        core::array::from_fn(|q| {
            if q < self.active_quads && is_op_t_quad_active(&model.transport_quads[q]) {
                let resolved = OpTResolvedParams::from_quad_with_os_and_cb(
                    &model.transport_quads[q],
                    sr,
                    n_total,
                    model.dc_blocker_pole_5hz,
                    (self.cb_masks[q], self.d_os_taps[q], &cb_lfo),
                );
                Some(OpTQuadStepState::new(resolved, n_total, record_trace))
            } else {
                None
            }
        })
    }
}

#[derive(Clone)]
struct ChunkCheckpoint {
    eval_state: SonaV5EvalState,
    op_t_ckpts: [Option<OpTQuadChunkCheckpoint>; 4],
}

/// Evaluates [`SonaV5ModelF64`] forward over `(in_l, in_r)` in `f64` using direct `HB31_LIVE`
/// `2x` (or `1x` bypass) and automatic `1 -> 1` 4-lane mono fast path when eligible.
pub fn eval_v5_model_forward(
    model: &SonaV5ModelF64,
    in_l: &[f64],
    in_r: &[f64],
    cfg: &SonaV5EvalConfig,
) -> Result<SonaV5ForwardOutput, TrainError> {
    if in_l.len() != in_r.len() {
        return Err(TrainError::InvalidDimensions {
            context: "eval_v5_model_forward",
            expected: in_l.len(),
            actual: in_r.len(),
        });
    }
    let n = in_l.len();
    let plan = ResolvedEvalPlan::build(model, cfg, in_l, in_r);
    let mut state = SonaV5EvalState {
        pooled_p: plan.p_params.initial_state(),
        ..SonaV5EvalState::default()
    };
    let mut op_t_fwd = plan.init_op_t_bank(model, n, cfg.sample_rate_hz.max(44_100.0), false);
    let mut out_l = vec![0.0_f64; n];
    let mut out_r = vec![0.0_f64; n];
    for t in 0..n {
        let (y, _) = step_host_frame_forward(
            t,
            in_l[t],
            in_r[t],
            model,
            cfg,
            &plan,
            &mut state,
            &mut op_t_fwd,
            false,
        );
        out_l[t] = y[0];
        out_r[t] = y[1];
    }
    Ok(SonaV5ForwardOutput {
        out_l,
        out_r,
        final_state: state,
        used_mono_4lane: plan.mono_4lane,
    })
}

/// Evaluates [`SonaV5ModelF64`] forward and computes exact parameter gradients using streamed
/// chunked-BPTT (`cfg.chunk_frames` default `16,384` frames, saving only recursive state
/// checkpoints across chunk boundaries and replaying chunk-local tapes in reverse order).
pub fn eval_v5_model_chunked_bptt(
    model: &SonaV5ModelF64,
    in_l: &[f64],
    in_r: &[f64],
    adj_out_l: &[f64],
    adj_out_r: &[f64],
    cfg: &SonaV5EvalConfig,
) -> Result<SonaV5BpttOutput, TrainError> {
    let n = in_l.len();
    if in_r.len() != n || adj_out_l.len() != n || adj_out_r.len() != n {
        return Err(TrainError::InvalidDimensions {
            context: "eval_v5_model_chunked_bptt",
            expected: n,
            actual: in_r.len().min(adj_out_l.len()).min(adj_out_r.len()),
        });
    }
    let plan = ResolvedEvalPlan::build(model, cfg, in_l, in_r);
    if n == 0 {
        return Ok(SonaV5BpttOutput {
            out_l: Vec::new(),
            out_r: Vec::new(),
            grads: SonaV5EvalGrads::zero(),
            final_state: SonaV5EvalState::default(),
            num_chunks: 0,
            used_mono_4lane: plan.mono_4lane,
        });
    }

    #[cfg(target_arch = "wasm32")]
    let chunk_sz = cfg
        .chunk_frames
        .clamp(1, super::SONA_V5_CHUNK_BPTT_FRAMES_WASM);
    #[cfg(not(target_arch = "wasm32"))]
    let chunk_sz = cfg.chunk_frames.max(1);
    let num_chunks = n.div_ceil(chunk_sz);
    let mut state = SonaV5EvalState {
        pooled_p: plan.p_params.initial_state(),
        ..SonaV5EvalState::default()
    };
    let mut op_t_fwd = plan.init_op_t_bank(model, n, cfg.sample_rate_hz.max(44_100.0), false);
    let mut out_l = vec![0.0_f64; n];
    let mut out_r = vec![0.0_f64; n];
    let mut checkpoints = Vec::with_capacity(num_chunks);

    // Pass 1: Forward streaming pass capturing only chunk-start state checkpoints.
    for c in 0..num_chunks {
        let start = c * chunk_sz;
        let end = (start + chunk_sz).min(n);
        checkpoints.push(ChunkCheckpoint {
            eval_state: state.clone(),
            op_t_ckpts: core::array::from_fn(|q| {
                op_t_fwd[q]
                    .as_ref()
                    .map(OpTQuadStepState::capture_checkpoint)
            }),
        });
        for t in start..end {
            let (y, _) = step_host_frame_forward(
                t,
                in_l[t],
                in_r[t],
                model,
                cfg,
                &plan,
                &mut state,
                &mut op_t_fwd,
                false,
            );
            out_l[t] = y[0];
            out_r[t] = y[1];
        }
    }
    let final_state = state;

    // Pass 2: Reverse chunk sweep replaying only one chunk tape at a time.
    let mut op_t_rev: [Option<OpTQuadReverseState>; 4] =
        core::array::from_fn(|q| op_t_fwd[q].as_ref().map(|_| OpTQuadReverseState::new(n)));
    let mut adj_state = SonaV5EvalState::default();
    let mut grads = SonaV5EvalGrads::zero();

    for c in (0..num_chunks).rev() {
        let start = c * chunk_sz;
        let end = (start + chunk_sz).min(n);
        let ckpt = &checkpoints[c];
        let mut replay_state = ckpt.eval_state.clone();
        for q in 0..plan.active_quads {
            if let (Some(fw), Some(oc)) = (op_t_fwd[q].as_mut(), ckpt.op_t_ckpts[q].as_ref()) {
                fw.restore_for_chunk_replay(oc, end - start);
            }
        }
        let mut chunk_tapes = Vec::with_capacity(end - start);
        for t in start..end {
            let (_, tape) = step_host_frame_forward(
                t,
                in_l[t],
                in_r[t],
                model,
                cfg,
                &plan,
                &mut replay_state,
                &mut op_t_fwd,
                true,
            );
            chunk_tapes.push(tape.expect("chunk tape recorded"));
        }
        for local_i in (0..(end - start)).rev() {
            let t = start + local_i;
            step_host_frame_reverse(
                t,
                [adj_out_l[t], adj_out_r[t]],
                model,
                cfg,
                &plan,
                &chunk_tapes[local_i],
                &op_t_fwd,
                &mut op_t_rev,
                &mut adj_state,
                &mut grads,
            );
        }
    }

    for q in 0..plan.active_quads {
        if let (Some(fw), Some(rv)) = (op_t_fwd[q].as_ref(), op_t_rev[q].take()) {
            grads.transport_quads[q] = rv.finalize(fw);
        }
    }

    Ok(SonaV5BpttOutput {
        out_l,
        out_r,
        grads,
        final_state,
        num_chunks,
        used_mono_4lane: plan.mono_4lane,
    })
}

/// Monolithic single-chunk BPTT wrapper (`chunk_frames = in_l.len().max(1)`).
pub fn eval_v5_model_forward_and_bptt(
    model: &SonaV5ModelF64,
    in_l: &[f64],
    in_r: &[f64],
    adj_out_l: &[f64],
    adj_out_r: &[f64],
    cfg: &SonaV5EvalConfig,
) -> Result<SonaV5BpttOutput, TrainError> {
    let mut mono_cfg = *cfg;
    mono_cfg.chunk_frames = in_l.len().max(1);
    eval_v5_model_chunked_bptt(model, in_l, in_r, adj_out_l, adj_out_r, &mono_cfg)
}

/// Evaluates [`SonaV5ModelF64`] directly through `HB31_LIVE` `2x` against [`UattLossEvaluator`]
/// (inheriting the `-80 dB` `ACTIVE_FLOOR_REL_SQ` `band_floor`) and backpropagates exact
/// perceptual gradients via `16,384`-frame streamed chunked-BPTT.
pub fn eval_v5_model_uatt_trajectory(
    model: &SonaV5ModelF64,
    pairs: StereoTrainingPairs<'_>,
    uatt_eval: &mut UattLossEvaluator,
    weights: &UattLossWeights,
    cfg: &SonaV5EvalConfig,
) -> Result<(UattLossBreakdown, SonaV5BpttOutput), TrainError> {
    let n = pairs.aligned_len();
    let fwd = eval_v5_model_forward(model, &pairs.in_l[..n], &pairs.in_r[..n], cfg)?;
    let mut adj_l = vec![0.0_f64; n];
    let mut adj_r = vec![0.0_f64; n];
    let breakdown = uatt_eval.eval_and_adjoint(
        &fwd.out_l,
        &fwd.out_r,
        weights,
        Some(&mut adj_l),
        Some(&mut adj_r),
    )?;
    let bptt = eval_v5_model_chunked_bptt(
        model,
        &pairs.in_l[..n],
        &pairs.in_r[..n],
        &adj_l,
        &adj_r,
        cfg,
    )?;
    Ok((breakdown, bptt))
}

/// Borrowed stereo stem input and output-adjoint slices for [`eval_v5_stems_parallel_0ulp`].
#[derive(Clone, Copy, Debug)]
pub struct StereoAdjointStem<'a> {
    /// Dry Left channel input waveform.
    pub in_l: &'a [f64],
    /// Dry Right channel input waveform.
    pub in_r: &'a [f64],
    /// Left output adjoint sensitivity `dL/dy_L`.
    pub adj_l: &'a [f64],
    /// Right output adjoint sensitivity `dL/dy_R`.
    pub adj_r: &'a [f64],
}

/// Evaluates multiple independent stereo training stems across the deterministic multi-core pool
/// (`std::thread::scope` on native, sequential/Worker slice on `wasm32`) and reduces parameter
/// gradients and `Wide192` output energy in canonical stem order (`0-ULP` `1`-thread == `N`-thread).
pub fn eval_v5_stems_parallel_0ulp(
    model: &SonaV5ModelF64,
    stems: &[StereoAdjointStem<'_>],
    cfg: &SonaV5EvalConfig,
    pool_cfg: ParallelRunnerConfig,
) -> Result<SonaV5ParallelStemResult, TrainError> {
    let per_stem = deterministic_map_ordered(stems.len(), pool_cfg, |idx| {
        let stem = stems[idx];
        let bptt =
            eval_v5_model_chunked_bptt(model, stem.in_l, stem.in_r, stem.adj_l, stem.adj_r, cfg)?;
        let mut acc = Wide192Accum::zero();
        for (&yl, &yr) in bptt.out_l.iter().zip(&bptt.out_r) {
            acc.add_product(yl, yl);
            acc.add_product(yr, yr);
        }
        Ok((bptt, acc))
    })?;
    let mut grads = SonaV5EvalGrads::zero();
    let mut output_energy_wide = Wide192Accum::zero();
    let mut stem_outputs = Vec::with_capacity(per_stem.len());
    for (bptt, acc) in per_stem {
        grads.add_assign(&bptt.grads);
        output_energy_wide.merge(&acc);
        stem_outputs.push((bptt.out_l, bptt.out_r));
    }
    Ok(SonaV5ParallelStemResult {
        grads,
        output_energy_wide,
        stem_outputs,
    })
}
