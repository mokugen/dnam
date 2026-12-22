//! Streamed `16,384`-frame (`1,024`-frame on `wasm32`) chunked-BPTT driver for [`SonaV5ModelF64`],
//! direct `HB31_LIVE` `2x` / `SHARP3` `1x` `UattLossEvaluator` trajectory evaluation (`-80 dB`
//! `band_floor`), transitive `quad_vt_causal_mask` hydration, and deterministic `0-ULP` multi-core
//! stem sharding (`ADR-0030`, `ref[train.pipeline.webgpu-scans-and-ozaki]`,
//! `ref[train.pipeline.backbone-trajectory-opt]`, `ref[train.pipeline.isomorphism-parity]`).

mod frame_step;
mod s3_tap;

pub(crate) use s3_tap::{eval_v5_lite_bptt_with_s3_adjoint, eval_v5_lite_s3_aligned_lanes};

use dnam_kernels::{
    OS_RATE_THRESH_192K_352K8_HZ, decim47_live_table_index, os_rate_bracket_from_sr_hz,
    sharp3_table_index,
};
use dnam_vm::Tier;
use dnam_vm::bin::{DNBN_FLAG_SINGLE_INPUT, DNBN_FLAG_STEREO_OUT, DNBN_FLAG_WET_POLARITY_INV};

use crate::error::TrainError;
use crate::perceptual::loss::{UattLossBreakdown, UattLossEvaluator, UattLossWeights};
use crate::runner::parallel::{ParallelRunnerConfig, deterministic_map_ordered};
use crate::solver::model::{SonaV5ModelF64, StereoTrainingPairs};
use crate::solver::pooled::op_n_pre::OpNPreResolved;
use crate::solver::pooled::op_t_quad::adjoint::OpTQuadReverseState;
use crate::solver::pooled::op_t_quad::forward::{
    OpTQuadChunkCheckpoint, OpTQuadStepState, OpTQuadWindowCarry, OpTResolvedParams,
};
use crate::solver::pooled::op_t_quad::grads::{OpTCbLfoContext, m_series_slot};
use crate::solver::pooled::op_t_quad::is_op_t_quad_active;
use crate::wide_gram::Wide192Accum;

use super::d0_front_bptt::D0FrontParamsF64;
use super::hb31::{CORE_PDC_BYPASS_1X, CORE_PDC_LIVE_2X};
use super::pooled_p_bptt::PooledPParamsF64;
use super::strip_bptt::PreparedStripF64;
use super::t_refl_bptt::{
    HydratedReflBankF64, TReflChunkTapeF64, TReflReverseCarryF64, pullback_t_refl_chunk_f64,
};
use super::{SonaV5EvalConfig, SonaV5EvalGrads, SonaV5EvalState};
use frame_step::{
    step_host_frame_forward, step_host_frame_reverse_core_and_front,
    step_host_frame_reverse_post_sum,
};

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
    /// Exact parameter gradients across all `SONA v5.0` Strip-Highway operators.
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

#[inline]
pub(crate) const fn tier_strip_range_by_idx(tier_idx: usize) -> core::ops::Range<usize> {
    match tier_idx {
        0 => 0..1,
        1 => 1..2,
        2 => 2..4,
        _ => 4..8,
    }
}

pub(crate) struct ResolvedEvalPlan {
    pub(crate) max_tier_idx: usize,
    pub(crate) active_strips: usize,
    pub(crate) n_refl: usize,
    pub(crate) active_quads: usize,
    pub(crate) m_core: usize,
    pub(crate) f_s_core: f64,
    pub(crate) pdc_samples: usize,
    pub(crate) decim47_table: usize,
    pub(crate) sharp3_table: usize,
    pub(crate) single_input: bool,
    pub(crate) mono_out: bool,
    pub(crate) mono_4lane: bool,
    pub(crate) polarity_sign: f64,
    pub(crate) eff_trim: f64,
    pub(crate) op_t_gain: f64,
    pub(crate) op_t_gain_open: bool,
    pub(crate) quad_uin_send: f64,
    pub(crate) quad_uin_send_open: bool,
    pub(crate) q_pre_mix: f64,
    pub(crate) q_pre_open: bool,
    pub(crate) q_post_mix: f64,
    pub(crate) q_post_open: bool,
    pub(crate) q_zoh_rate_open: bool,
    pub(crate) q_resolved: OpNPreResolved,
    pub(crate) d0_params: D0FrontParamsF64,
    pub(crate) p_params: PooledPParamsF64,
    pub(crate) cb_masks: [u8; 4],
    pub(crate) d_os_taps: [[f64; 4]; 4],
    pub(crate) vt_tier_active_mask: u8,
    pub(crate) max_vt_q: usize,
    pub(crate) quad_vt_causal_mask: u8,
    pub(crate) prefix_decim_mask: u8,
    pub(crate) hydrated_t_refl: HydratedReflBankF64,
    pub(crate) prepared_strips: Vec<PreparedStripF64>,
}

impl ResolvedEvalPlan {
    pub(crate) fn build(
        model: &SonaV5ModelF64,
        cfg: &SonaV5EvalConfig,
        in_l: &[f64],
        in_r: &[f64],
    ) -> Self {
        let tier = cfg.tier;
        let max_tier_idx = tier.index();
        let sr = cfg.sample_rate_hz.max(44_100.0);
        let rate_bracket = os_rate_bracket_from_sr_hz(sr as f32);
        let decim47_table = decim47_live_table_index(rate_bracket);
        let sharp3_table = sharp3_table_index(rate_bracket);
        let m_core = if cfg.oversample_factor >= 2 && (sr as f32) <= OS_RATE_THRESH_192K_352K8_HZ {
            2
        } else {
            1
        };
        let f_s_core = sr * (m_core as f64);
        // Match dnam-vm CoreOsModeV5::Bypass1x: m_core == 1 ALWAYS steps Sharpener3Stereo (PDC = 3).
        let pdc_samples = if m_core == 2 {
            CORE_PDC_LIVE_2X
        } else {
            CORE_PDC_BYPASS_1X
        };
        let active_strips = SonaV5ModelF64::tier_strip_count(tier);
        let n_refl = SonaV5ModelF64::tier_t_refl_count(tier);
        let active_quads = SonaV5ModelF64::tier_transport_quad_count(tier);

        let single_input = (model.header_flags & DNBN_FLAG_SINGLE_INPUT) != 0;
        let mono_out = (model.header_flags & DNBN_FLAG_STEREO_OUT) == 0;
        let polarity_sign = if (model.header_flags & DNBN_FLAG_WET_POLARITY_INV) != 0 {
            -1.0
        } else {
            1.0
        };
        let eff_trim = polarity_sign * model.tier_gain_trim[tier.index()].clamp(0.0625, 16.0);

        let d0_params = D0FrontParamsF64::from_route(&model.temporal_route, sr);
        let p_params = PooledPParamsF64::from_model(&model.pooled_p, sr, m_core);

        let op_t_raw = model.pooled_p.crossbar_op_gains[1];
        let op_t_gain = if op_t_raw.is_finite() {
            op_t_raw.clamp(0.0, 4.0)
        } else {
            0.0
        };
        let op_t_gain_open = op_t_raw.is_finite() && op_t_raw > 0.0 && op_t_raw < 4.0;

        let uin_raw = model.temporal_route.quad_uin_send;
        let quad_uin_send = if uin_raw.is_finite() {
            uin_raw.clamp(-4.0, 4.0)
        } else {
            0.0
        };
        let quad_uin_send_open = uin_raw.is_finite() && uin_raw > -4.0 && uin_raw < 4.0;

        let q = &model.pooled_q;
        let q_pre_mix = q.pre_mix.clamp(0.0, 1.0);
        let q_pre_open = q.pre_mix > 0.0 && q.pre_mix < 1.0;
        let q_post_mix = q.post_mix.clamp(0.0, 1.0);
        let q_post_open = q.post_mix > 0.0 && q.post_mix < 1.0;
        let zoh_hold = q.zoh_hold_depth_48k();
        let q_zoh_rate_open = q.zoh_rate_hz > 10.0 && q.zoh_rate_hz < 48_000.0;
        let q_resolved =
            OpNPreResolved::new_with_kappa(q.gamma_bc, zoh_hold, q.kappa_h, q.beta_q, sr);

        // Transitive Strip-Highway v_T causality masks matching dnam_vm::graph::slab::hydrate::lifecycle.
        let mut tier_reads_vt = [false; 4];
        for (ti, slot) in tier_reads_vt.iter_mut().enumerate().take(active_quads) {
            *slot = tier_strip_range_by_idx(ti).any(|s| model.strips[s].has_vt_return());
        }
        let mut cb_masks = [0_u8; 4];
        let mut d_os_taps = [[0.0_f64; 4]; 4];
        let mut direct_vt_export_mask = 0_u8;
        for q_idx in 0..active_quads {
            if !is_op_t_quad_active(&model.transport_quads[q_idx]) {
                continue;
            }
            let mut raw_mask = 0_u8;
            for k in 0..4 {
                let w = model.temporal_route.opt_to_lr[q_idx * 4 + k];
                if w[0] != 0.0 || w[1] != 0.0 {
                    raw_mask |= 1 << k;
                }
            }
            let any_downstream_reader = tier_reads_vt[q_idx..active_quads].iter().any(|&r| r);
            if op_t_gain != 0.0 && raw_mask != 0 && any_downstream_reader {
                cb_masks[q_idx] = raw_mask;
                direct_vt_export_mask |= 1_u8 << q_idx;
                for k in 0..4 {
                    if (raw_mask & (1 << k)) != 0 {
                        d_os_taps[q_idx][k] = pdc_samples as f64;
                    }
                }
            }
        }
        let mut vt_tier_active_mask = 0_u8;
        for (ti, &reads) in tier_reads_vt.iter().enumerate().take(active_quads) {
            let prefix_exports = direct_vt_export_mask & ((1_u8 << (ti + 1)) - 1);
            if reads && prefix_exports != 0 {
                vt_tier_active_mask |= 1_u8 << ti;
            }
        }
        let max_vt_q = if vt_tier_active_mask == 0 {
            0
        } else {
            (8 - (vt_tier_active_mask.leading_zeros() as usize)).min(active_quads)
        };
        let mut quad_vt_causal_mask = direct_vt_export_mask;
        for q_idx in (1..active_quads).rev() {
            if (quad_vt_causal_mask & (1_u8 << q_idx)) == 0
                || !is_op_t_quad_active(&model.transport_quads[q_idx])
            {
                continue;
            }
            let alpha_coupled = model.transport_quads[q_idx].alpha_sum_fb.abs() > 0.0;
            for src in 0..q_idx {
                let ser_coupled = m_series_slot(q_idx, src)
                    .is_some_and(|sl| model.transport_quads[q_idx].m_series[sl].abs() > 0.0);
                if (alpha_coupled || ser_coupled)
                    && is_op_t_quad_active(&model.transport_quads[src])
                {
                    quad_vt_causal_mask |= 1_u8 << src;
                }
            }
        }
        let prefix_decim_mask = if active_quads <= 1 {
            0
        } else {
            quad_vt_causal_mask & ((1_u8 << (active_quads - 1)) - 1)
        };

        let inputs_equal = single_input || (in_l.len() == in_r.len() && in_l == in_r);
        let any_quad_active =
            (0..active_quads).any(|q_idx| is_op_t_quad_active(&model.transport_quads[q_idx]));
        let mono_4lane = cfg.allow_mono_4lane
            && inputs_equal
            && (cfg.slot31_lr[0] - cfg.slot31_lr[1]).abs() == 0.0
            && model.is_mono_4lane_eligible(tier)
            && !d0_params.active
            && !p_params.active
            && q_pre_mix == 0.0
            && q_post_mix == 0.0
            && vt_tier_active_mask == 0
            && !any_quad_active;

        let hydrated_t_refl = HydratedReflBankF64::hydrate(&model.t_reflections[..], n_refl, sr);
        let prepared_strips: Vec<PreparedStripF64> = (0..active_strips)
            .map(|s| PreparedStripF64::new(&model.strips[s], f_s_core))
            .collect();

        let _ = Tier::Lite;
        Self {
            max_tier_idx,
            active_strips,
            n_refl,
            active_quads,
            m_core,
            f_s_core,
            pdc_samples,
            decim47_table,
            sharp3_table,
            single_input,
            mono_out,
            mono_4lane,
            polarity_sign,
            eff_trim,
            op_t_gain,
            op_t_gain_open,
            quad_uin_send,
            quad_uin_send_open,
            q_pre_mix,
            q_pre_open,
            q_post_mix,
            q_post_open,
            q_zoh_rate_open,
            q_resolved,
            d0_params,
            p_params,
            cb_masks,
            d_os_taps,
            vt_tier_active_mask,
            max_vt_q,
            quad_vt_causal_mask,
            prefix_decim_mask,
            hydrated_t_refl,
            prepared_strips,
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

/// Complete causal carry state across adjacent warm-state `MODE_A_SWEEP` rollout windows
/// (preserving all strip filters, envelopes, oversamplers, `T_refl`, and `Op-T` delay rings
/// with zero `reset()` calls between windows).
#[derive(Clone)]
pub struct SonaV5CarryState {
    /// Core strip/front/oversampler/reflection recursive state.
    pub eval_state: SonaV5EvalState,
    /// Optional per-quad `Op-T` cross-window ring/allpass/LFO carry snapshots.
    pub(crate) op_t_ckpts: [Option<OpTQuadWindowCarry>; 4],
}

impl Default for SonaV5CarryState {
    fn default() -> Self {
        Self {
            eval_state: SonaV5EvalState::default(),
            op_t_ckpts: [const { None }; 4],
        }
    }
}

impl core::fmt::Debug for SonaV5CarryState {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("SonaV5CarryState")
            .field(
                "active_op_t_ckpts",
                &self.op_t_ckpts.iter().filter(|c| c.is_some()).count(),
            )
            .finish()
    }
}

/// Evaluates [`SonaV5ModelF64`] forward over `(in_l, in_r)` in `f64` using direct `HB31_LIVE`
/// `2x` (or `1x` + `SHARP3`) and automatic `1 -> 1` 4-lane mono fast path when eligible.
pub fn eval_v5_model_forward(
    model: &SonaV5ModelF64,
    in_l: &[f64],
    in_r: &[f64],
    cfg: &SonaV5EvalConfig,
) -> Result<SonaV5ForwardOutput, TrainError> {
    let (out, _) = eval_v5_model_forward_carrying_state(model, in_l, in_r, cfg, None)?;
    Ok(out)
}

/// Evaluates [`SonaV5ModelF64`] forward starting from an optional warm [`SonaV5CarryState`] and
/// returns `(SonaV5ForwardOutput, next_carry_state)` for zero-reset causal window rollouts.
pub fn eval_v5_model_forward_carrying_state(
    model: &SonaV5ModelF64,
    in_l: &[f64],
    in_r: &[f64],
    cfg: &SonaV5EvalConfig,
    init_carry: Option<&SonaV5CarryState>,
) -> Result<(SonaV5ForwardOutput, SonaV5CarryState), TrainError> {
    if in_l.len() != in_r.len() {
        return Err(TrainError::InvalidDimensions {
            context: "eval_v5_model_forward",
            expected: in_l.len(),
            actual: in_r.len(),
        });
    }
    if init_carry.is_none()
        && let Some(np) = cfg.pss_period_frames
        && super::pss::check_pss_periodicity_guard(model, in_l, in_r, cfg, np).is_eligible()
    {
        let fwd = super::pss::eval_v5_model_pss_forward(model, in_l, in_r, cfg, np)?;
        let carry = SonaV5CarryState {
            eval_state: fwd.final_state.clone(),
            op_t_ckpts: [const { None }; 4],
        };
        return Ok((fwd, carry));
    }
    let n = in_l.len();
    let plan = ResolvedEvalPlan::build(model, cfg, in_l, in_r);
    let mut state = if let Some(carry) = init_carry {
        carry.eval_state.clone()
    } else {
        SonaV5EvalState {
            pooled_p: plan.p_params.initial_state(),
            ..SonaV5EvalState::default()
        }
    };
    let mut op_t_fwd = plan.init_op_t_bank(model, n, cfg.sample_rate_hz.max(44_100.0), false);
    if let Some(carry) = init_carry {
        for q in 0..plan.active_quads {
            if let (Some(fw), Some(oc)) = (op_t_fwd[q].as_mut(), carry.op_t_ckpts[q].as_ref()) {
                fw.restore_window_carry(oc);
            }
        }
    }
    let mut out_l = vec![0.0_f64; n];
    let mut out_r = vec![0.0_f64; n];
    for t in 0..n {
        let (y, _, _) = step_host_frame_forward(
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
    let next_carry = SonaV5CarryState {
        eval_state: state.clone(),
        op_t_ckpts: core::array::from_fn(|q| {
            op_t_fwd[q]
                .as_ref()
                .map(OpTQuadStepState::capture_window_carry)
        }),
    };
    Ok((
        SonaV5ForwardOutput {
            out_l,
            out_r,
            final_state: state,
            used_mono_4lane: plan.mono_4lane,
        },
        next_carry,
    ))
}

/// Evaluates [`SonaV5ModelF64`] forward and computes exact parameter gradients using streamed
/// chunked-BPTT (`cfg.chunk_frames` default `16,384` frames, `1,024` on `wasm32`).
pub fn eval_v5_model_chunked_bptt(
    model: &SonaV5ModelF64,
    in_l: &[f64],
    in_r: &[f64],
    adj_out_l: &[f64],
    adj_out_r: &[f64],
    cfg: &SonaV5EvalConfig,
) -> Result<SonaV5BpttOutput, TrainError> {
    let (out, _) = eval_v5_model_chunked_bptt_carrying_state(
        model, in_l, in_r, adj_out_l, adj_out_r, cfg, None,
    )?;
    Ok(out)
}

/// Evaluates streamed chunked-BPTT starting from an optional warm [`SonaV5CarryState`] and
/// returning `(SonaV5BpttOutput, next_carry_state)` for zero-reset `MODE_A_SWEEP` window training.
pub fn eval_v5_model_chunked_bptt_carrying_state(
    model: &SonaV5ModelF64,
    in_l: &[f64],
    in_r: &[f64],
    adj_out_l: &[f64],
    adj_out_r: &[f64],
    cfg: &SonaV5EvalConfig,
    init_carry: Option<&SonaV5CarryState>,
) -> Result<(SonaV5BpttOutput, SonaV5CarryState), TrainError> {
    let n = in_l.len();
    if in_r.len() != n || adj_out_l.len() != n || adj_out_r.len() != n {
        return Err(TrainError::InvalidDimensions {
            context: "eval_v5_model_chunked_bptt",
            expected: n,
            actual: in_r.len().min(adj_out_l.len()).min(adj_out_r.len()),
        });
    }
    if init_carry.is_none()
        && let Some(np) = cfg.pss_period_frames
        && super::pss::check_pss_periodicity_guard(model, in_l, in_r, cfg, np).is_eligible()
    {
        let bptt =
            super::pss::eval_v5_model_pss_bptt(model, in_l, in_r, adj_out_l, adj_out_r, cfg, np)?;
        let carry = SonaV5CarryState {
            eval_state: bptt.final_state.clone(),
            op_t_ckpts: [const { None }; 4],
        };
        return Ok((bptt, carry));
    }
    let plan = ResolvedEvalPlan::build(model, cfg, in_l, in_r);
    if n == 0 {
        let carry = init_carry.cloned().unwrap_or_default();
        return Ok((
            SonaV5BpttOutput {
                out_l: Vec::new(),
                out_r: Vec::new(),
                grads: SonaV5EvalGrads::zero(),
                final_state: carry.eval_state.clone(),
                num_chunks: 0,
                used_mono_4lane: plan.mono_4lane,
            },
            carry,
        ));
    }

    let sr = cfg.sample_rate_hz.max(44_100.0);
    #[cfg(target_arch = "wasm32")]
    let chunk_sz = cfg
        .chunk_frames
        .clamp(1, super::SONA_V5_CHUNK_BPTT_FRAMES_WASM);
    #[cfg(not(target_arch = "wasm32"))]
    let chunk_sz = cfg.chunk_frames.max(1);
    let num_chunks = n.div_ceil(chunk_sz);
    let mut state = if let Some(carry) = init_carry {
        carry.eval_state.clone()
    } else {
        SonaV5EvalState {
            pooled_p: plan.p_params.initial_state(),
            ..SonaV5EvalState::default()
        }
    };
    let mut op_t_fwd = plan.init_op_t_bank(model, n, sr, false);
    if let Some(carry) = init_carry {
        for q in 0..plan.active_quads {
            if let (Some(fw), Some(oc)) = (op_t_fwd[q].as_mut(), carry.op_t_ckpts[q].as_ref()) {
                fw.restore_window_carry(oc);
            }
        }
    }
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
            let (y, _, _) = step_host_frame_forward(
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
    let next_carry = SonaV5CarryState {
        eval_state: state.clone(),
        op_t_ckpts: core::array::from_fn(|q| {
            op_t_fwd[q]
                .as_ref()
                .map(OpTQuadStepState::capture_window_carry)
        }),
    };
    let final_state = state;

    // Pass 2: Reverse chunk sweep replaying only one chunk tape at a time.
    let mut op_t_rev: [Option<OpTQuadReverseState>; 4] =
        core::array::from_fn(|q| op_t_fwd[q].as_ref().map(|_| OpTQuadReverseState::new(n)));
    let mut adj_state = SonaV5EvalState::default();
    let mut t_refl_carry = TReflReverseCarryF64::default();
    let mut grads = SonaV5EvalGrads::zero();

    for c in (0..num_chunks).rev() {
        let start = c * chunk_sz;
        let end = (start + chunk_sz).min(n);
        let chunk_len = end - start;
        let ckpt = &checkpoints[c];
        let mut replay_state = ckpt.eval_state.clone();
        for q in 0..plan.active_quads {
            if let (Some(fw), Some(oc)) = (op_t_fwd[q].as_mut(), ckpt.op_t_ckpts[q].as_ref()) {
                fw.restore_for_chunk_replay(oc, chunk_len);
            }
        }
        let mut t_refl_tape = TReflChunkTapeF64::begin_chunk(
            &model.t_reflections[..],
            plan.n_refl,
            sr,
            &replay_state.t_refl,
            chunk_len,
        );
        let mut chunk_tapes = Vec::with_capacity(chunk_len);
        for t in start..end {
            let (_, y_strips, tape) = step_host_frame_forward(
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
            t_refl_tape.push_frame(y_strips);
            chunk_tapes.push(tape.expect("chunk tape recorded"));
        }

        // Sub-pass 2A: Reverse post-sum -> q_post -> G_di * u_pdc & T_refl output adjoints.
        let mut adj_sum_pre_q = vec![[0.0_f64; 2]; chunk_len];
        let mut adj_refl = vec![[0.0_f64; 2]; chunk_len];
        for local_i in (0..chunk_len).rev() {
            let t = start + local_i;
            let (asum, arefl) = step_host_frame_reverse_post_sum(
                [adj_out_l[t], adj_out_r[t]],
                model,
                cfg,
                &plan,
                &chunk_tapes[local_i],
                &mut adj_state,
                &mut t_refl_carry,
                &mut grads,
            );
            adj_sum_pre_q[local_i] = asum;
            adj_refl[local_i] = arefl;
        }
        let mut adj_y_strips = adj_sum_pre_q.clone();
        pullback_t_refl_chunk_f64(
            &model.t_reflections[..],
            &t_refl_tape,
            &adj_refl,
            &mut adj_y_strips,
            &mut t_refl_carry,
            &mut grads.t_reflections,
        );

        // Sub-pass 2B: Reverse Op-T bank -> DECIM47/SHARP3 -> Strip-Highway -> Pooled P -> Front D0/Q_pre -> v_T.
        for local_i in (0..chunk_len).rev() {
            let t = start + local_i;
            step_host_frame_reverse_core_and_front(
                t,
                adj_sum_pre_q[local_i],
                adj_y_strips[local_i],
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

    Ok((
        SonaV5BpttOutput {
            out_l,
            out_r,
            grads,
            final_state,
            num_chunks,
            used_mono_4lane: plan.mono_4lane,
        },
        next_carry,
    ))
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
