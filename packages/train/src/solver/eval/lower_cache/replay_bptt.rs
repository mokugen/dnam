//! Cached lower-tier `(y_strips_<t, s_core_<t)` forward and `16,384`-frame (`1,024`-frame on
//! `wasm32`) chunked-BPTT replay (`ADR-0030`, `ref[train.pipeline.isomorphism-parity]`).

use crate::error::TrainError;
use crate::solver::model::SonaV5ModelF64;
use crate::solver::pooled::op_n_pre::{OpNPreFrameSample, OpNPreGrads};
use crate::solver::pooled::op_t_quad::adjoint::OpTQuadReverseState;
use crate::solver::pooled::op_t_quad::bank::{
    OpTBankHighwayRevIn, step_op_t_bank_highway_frame_fwd, step_op_t_bank_highway_frame_rev,
};
use crate::solver::pooled::op_t_quad::forward::{
    OpTQuadChunkCheckpoint, OpTQuadStepState, OpTTopRead,
};

use super::super::chunked::{
    ResolvedEvalPlan, SonaV5BpttOutput, SonaV5ForwardOutput, eval_v5_model_chunked_bptt,
    eval_v5_model_forward, tier_strip_range_by_idx,
};
use super::super::hb31::{Hb31DownStateF64, Hb31UpStateF64, Sharp3StateF64};
use super::super::strip_bptt::{
    StripFwdTapSink, StripHighwayInF64, StripStateF64, StripStepTapeF64,
    step_strip_forward_prepared_f64, step_strip_reverse_prepared_with_s3_adj_f64,
};
use super::super::t_refl_bptt::{
    TReflChunkTapeF64, TReflReverseCarryF64, pullback_t_refl_chunk_f64, pullback_u_pdc_frame_rev,
    step_t_refl_hydrated_forward_f64,
};
use super::super::{SonaV5EvalConfig, SonaV5EvalGrads, SonaV5EvalState};
use super::LowerTierStripCache;

#[derive(Clone)]
pub(crate) struct CachedFrameTape {
    tops: [Option<OpTTopRead>; 4],
    vt_t_raw_cum: [f64; 2],
    pub(super) strip_tapes: Vec<[StripStepTapeF64; 2]>,
    y_strips: [f64; 2],
    causal_prefixes: [[f64; 2]; 3],
    u_pdc: [f64; 2],
    refl_acc: [f64; 2],
    quad_sum: [f64; 2],
    y_wet: [[f64; 2]; 4],
    mean_per_q: [[f64; 2]; 4],
    sum_pre_q: [f64; 2],
    q_post_h_prev: [f64; 2],
    q_post_out: [f64; 2],
    q_post_g_clk: [f64; 2],
    q_post_dg_dzh: [f64; 2],
    post_pre_s31: [f64; 2],
    folded_raw: [f64; 2],
}

#[derive(Clone)]
pub(crate) struct CachedChunkCheckpoint {
    pub(crate) vt_up_t: Hb31UpStateF64,
    pub(crate) hb31_dn: Hb31DownStateF64,
    pub(crate) sharp3: Sharp3StateF64,
    pub(crate) strips: [StripStateF64; 4],
    pub(crate) t_refl: super::super::t_refl_bptt::TReflStateF64,
    pub(crate) q_post_held: [f64; 2],
    pub(crate) op_t_ckpts: [Option<OpTQuadChunkCheckpoint>; 4],
}

impl Default for CachedChunkCheckpoint {
    fn default() -> Self {
        Self {
            vt_up_t: Hb31UpStateF64::default(),
            hb31_dn: Hb31DownStateF64::default(),
            sharp3: Sharp3StateF64::default(),
            strips: [StripStateF64::default(); 4],
            t_refl: super::super::t_refl_bptt::TReflStateF64::default(),
            q_post_held: [0.0; 2],
            op_t_ckpts: [const { None }; 4],
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn step_cached_frame_forward(
    t: usize,
    model: &SonaV5ModelF64,
    cfg: &SonaV5EvalConfig,
    plan: &ResolvedEvalPlan,
    cache: &LowerTierStripCache,
    ckpt_state: &mut CachedChunkCheckpoint,
    op_t_fwd: &mut [Option<OpTQuadStepState>; 4],
    record: bool,
) -> ([f64; 2], [f64; 2], Option<CachedFrameTape>) {
    let ti = plan.max_tier_idx;
    let rng = tier_strip_range_by_idx(ti);
    let u_in_1x = cache.u_in_1x[t];
    let u_front = cache.u_front_1x[t];

    let tops: [Option<OpTTopRead>; 4] = core::array::from_fn(|q| {
        op_t_fwd[q]
            .as_ref()
            .map(OpTQuadStepState::step_top_of_frame_read)
    });
    let mut vt_t_raw_cum = [0.0_f64; 2];
    let mut vt_t_1x = [0.0_f64; 2];
    if (plan.vt_tier_active_mask & (1_u8 << ti)) != 0 && plan.op_t_gain != 0.0 {
        let mut cum = [0.0_f64; 2];
        for q in 0..=ti.min(plan.max_vt_q.saturating_sub(1)) {
            if plan.cb_masks[q] != 0
                && let Some(top) = tops[q].as_ref()
            {
                for k in 0..4 {
                    let v = top.cb_v_read[k];
                    let w = model.temporal_route.opt_to_lr[q * 4 + k];
                    cum[0] += v * w[0];
                    cum[1] += v * w[1];
                }
            }
        }
        vt_t_raw_cum = cum;
        vt_t_1x = [plan.op_t_gain * cum[0], plan.op_t_gain * cum[1]];
    }
    let vt_t_subs = if (plan.vt_tier_active_mask & (1_u8 << ti)) != 0 {
        if plan.m_core == 2 {
            ckpt_state.vt_up_t.step_stereo(vt_t_1x)
        } else {
            [vt_t_1x, [0.0; 2]]
        }
    } else {
        [[0.0; 2]; 2]
    };

    let mut strip_tapes = if record {
        vec![[StripStepTapeF64::default(); 2]; rng.len()]
    } else {
        Vec::new()
    };
    let mut y_subs = [[0.0_f64; 2]; 2];
    for sub in 0..plan.m_core {
        let s_core_lt = cache.s_core_lt_subs[t][sub];
        let hwy_in = StripHighwayInF64 {
            u_in: cache.u_strip_subs[t][sub],
            s_core_lt,
            v_t: vt_t_subs[sub],
        };
        let p_car = cache.p_car_subs[t][sub];
        let mut st_outs = [[0.0_f64; 2]; 4];
        for (local_k, s) in rng.clone().enumerate() {
            let sink = if record {
                StripFwdTapSink::FullTape(&mut strip_tapes[local_k][sub])
            } else {
                StripFwdTapSink::None
            };
            st_outs[local_k] = step_strip_forward_prepared_f64(
                &model.strips[s],
                &plan.prepared_strips[s],
                cfg.g_strip[s],
                hwy_in,
                p_car,
                plan.mono_4lane,
                &mut ckpt_state.strips[local_k],
                None,
                sink,
            )
            .out_lr;
        }
        let delta = match rng.len() {
            1 => st_outs[0],
            2 => [st_outs[0][0] + st_outs[1][0], st_outs[0][1] + st_outs[1][1]],
            _ => [
                (st_outs[0][0] + st_outs[1][0]) + (st_outs[2][0] + st_outs[3][0]),
                (st_outs[0][1] + st_outs[1][1]) + (st_outs[2][1] + st_outs[3][1]),
            ],
        };
        y_subs[sub] = [s_core_lt[0] + delta[0], s_core_lt[1] + delta[1]];
    }

    let y_strips = if plan.m_core == 2 {
        ckpt_state
            .hb31_dn
            .step_stereo_with_table(y_subs[0], y_subs[1], plan.decim47_table)
    } else {
        ckpt_state.sharp3.step_stereo(y_subs[0], plan.sharp3_table)
    };
    let mut causal_prefixes = [[0.0_f64; 2]; 3];
    for q in 0..3 {
        if (plan.prefix_decim_mask & (1_u8 << q)) != 0 {
            causal_prefixes[q] = cache.causal_prefixes_lt_1x[t][q];
        }
    }

    let (u_pdc, refl_acc) = step_t_refl_hydrated_forward_f64(
        &plan.hydrated_t_refl,
        u_in_1x,
        plan.pdc_samples,
        y_strips,
        &mut ckpt_state.t_refl,
    );
    let bank_out = step_op_t_bank_highway_frame_fwd(
        op_t_fwd,
        &tops,
        plan.active_quads,
        plan.quad_vt_causal_mask,
        y_strips,
        &causal_prefixes,
        u_front,
        plan.quad_uin_send,
    );

    let y_t = [
        cfg.t_refl_gain * refl_acc[0] + cfg.wet_scale * bank_out.wet_sum[0],
        cfg.t_refl_gain * refl_acc[1] + cfg.wet_scale * bank_out.wet_sum[1],
    ];
    let sum_pre_q = [
        y_strips[0] + y_t[0] + model.g_di_lr[0] * u_pdc[0],
        y_strips[1] + y_t[1] + model.g_di_lr[1] * u_pdc[1],
    ];
    let q_post_h_prev = ckpt_state.q_post_held;
    let mut q_post_out = sum_pre_q;
    let mut q_post_g_clk = [1.0_f64; 2];
    let mut q_post_dg_dzh = [0.0_f64; 2];
    let post_pre_s31 = if plan.q_post_mix > 0.0 {
        for ch in 0..2 {
            let (yt, _, g_clk, dg) = plan.q_resolved.step_forward_frame(
                t,
                sum_pre_q[ch],
                &mut ckpt_state.q_post_held[ch],
            );
            q_post_out[ch] = yt;
            q_post_g_clk[ch] = g_clk;
            q_post_dg_dzh[ch] = dg;
        }
        [
            sum_pre_q[0] + plan.q_post_mix * (q_post_out[0] - sum_pre_q[0]),
            sum_pre_q[1] + plan.q_post_mix * (q_post_out[1] - sum_pre_q[1]),
        ]
    } else {
        sum_pre_q
    };
    let scaled_l = cfg.slot31_lr[0] * post_pre_s31[0];
    let scaled_r = cfg.slot31_lr[1] * post_pre_s31[1];
    let folded_raw = if plan.mono_out {
        let m = 0.5 * (scaled_l + scaled_r);
        [m, m]
    } else {
        [scaled_l, scaled_r]
    };
    let out_lr = [folded_raw[0] * plan.eff_trim, folded_raw[1] * plan.eff_trim];

    let tape = if record {
        Some(CachedFrameTape {
            tops,
            vt_t_raw_cum,
            strip_tapes,
            y_strips,
            causal_prefixes,
            u_pdc,
            refl_acc,
            quad_sum: bank_out.wet_sum,
            y_wet: bank_out.y_wet,
            mean_per_q: bank_out.mean_per_q,
            sum_pre_q,
            q_post_h_prev,
            q_post_out,
            q_post_g_clk,
            q_post_dg_dzh,
            post_pre_s31,
            folded_raw,
        })
    } else {
        None
    };
    (out_lr, y_strips, tape)
}

/// Evaluates [`SonaV5ModelF64`] forward at incremental tier `t >= 1` using cached lower-tier
/// `(y_strips_<t, s_core_<t)` replay (`0-ULP` bit-identical to [`eval_v5_model_forward`]).
pub fn eval_v5_model_forward_cached(
    model: &SonaV5ModelF64,
    in_l: &[f64],
    in_r: &[f64],
    cfg: &SonaV5EvalConfig,
    cache_opt: Option<&LowerTierStripCache>,
) -> Result<SonaV5ForwardOutput, TrainError> {
    if in_l.len() != in_r.len() {
        return Err(TrainError::InvalidDimensions {
            context: "eval_v5_model_forward_cached",
            expected: in_l.len(),
            actual: in_r.len(),
        });
    }
    let n = in_l.len();
    let Some(cache) = cache_opt else {
        return eval_v5_model_forward(model, in_l, in_r, cfg);
    };
    let plan = ResolvedEvalPlan::build(model, cfg, in_l, in_r);
    if !cache.is_compatible(model, &plan, cfg, n) {
        return eval_v5_model_forward(model, in_l, in_r, cfg);
    }

    let mut ckpt_state = CachedChunkCheckpoint {
        vt_up_t: Hb31UpStateF64::default(),
        hb31_dn: Hb31DownStateF64::default(),
        sharp3: Sharp3StateF64::default(),
        strips: [StripStateF64::default(); 4],
        t_refl: super::super::t_refl_bptt::TReflStateF64::default(),
        q_post_held: [0.0; 2],
        op_t_ckpts: [const { None }; 4],
    };
    let mut op_t_fwd = plan.init_op_t_bank(model, n, cache.sample_rate_hz, false);
    let mut out_l = vec![0.0_f64; n];
    let mut out_r = vec![0.0_f64; n];
    for t in 0..n {
        let (y, _, _) = step_cached_frame_forward(
            t,
            model,
            cfg,
            &plan,
            cache,
            &mut ckpt_state,
            &mut op_t_fwd,
            false,
        );
        out_l[t] = y[0];
        out_r[t] = y[1];
    }

    let mut final_state = SonaV5EvalState::default();
    final_state.vt_up[plan.max_tier_idx] = ckpt_state.vt_up_t;
    final_state.hb31_dn = ckpt_state.hb31_dn;
    final_state.sharp3 = ckpt_state.sharp3;
    for (local_k, s) in tier_strip_range_by_idx(plan.max_tier_idx).enumerate() {
        final_state.strips[s] = ckpt_state.strips[local_k];
    }
    final_state.t_refl = ckpt_state.t_refl;
    final_state.q_post_held = ckpt_state.q_post_held;

    Ok(SonaV5ForwardOutput {
        out_l,
        out_r,
        final_state,
        used_mono_4lane: plan.mono_4lane,
    })
}

/// Evaluates `VM_t(u, c; sg(Theta_<t^wire), STE(Theta_t))` forward + streamed `16,384`-frame
/// (`1,024`-frame on `wasm32`) chunked-BPTT using cached lower-tier `(y_strips_<t, s_core_<t)`
/// replay (`0-ULP` bit-identical outputs and active-tier strip/reflection gradients vs. full
/// uncached [`eval_v5_model_chunked_bptt`], with stop-gradient `0.0` on frozen lower strips `< t`).
pub fn eval_v5_model_chunked_bptt_cached(
    model: &SonaV5ModelF64,
    in_l: &[f64],
    in_r: &[f64],
    adj_out_l: &[f64],
    adj_out_r: &[f64],
    cfg: &SonaV5EvalConfig,
    cache_opt: Option<&LowerTierStripCache>,
) -> Result<SonaV5BpttOutput, TrainError> {
    let n = in_l.len();
    if in_r.len() != n || adj_out_l.len() != n || adj_out_r.len() != n {
        return Err(TrainError::InvalidDimensions {
            context: "eval_v5_model_chunked_bptt_cached",
            expected: n,
            actual: in_r.len().min(adj_out_l.len()).min(adj_out_r.len()),
        });
    }
    let Some(cache) = cache_opt else {
        return eval_v5_model_chunked_bptt(model, in_l, in_r, adj_out_l, adj_out_r, cfg);
    };
    let plan = ResolvedEvalPlan::build(model, cfg, in_l, in_r);
    if n == 0 || !cache.is_compatible(model, &plan, cfg, n) {
        return eval_v5_model_chunked_bptt(model, in_l, in_r, adj_out_l, adj_out_r, cfg);
    }

    let sr = cache.sample_rate_hz;
    let ti = plan.max_tier_idx;
    let rng = tier_strip_range_by_idx(ti);
    #[cfg(target_arch = "wasm32")]
    let chunk_sz = cfg
        .chunk_frames
        .clamp(1, super::super::SONA_V5_CHUNK_BPTT_FRAMES_WASM);
    #[cfg(not(target_arch = "wasm32"))]
    let chunk_sz = cfg.chunk_frames.max(1);
    let num_chunks = n.div_ceil(chunk_sz);

    let mut ckpt_state = CachedChunkCheckpoint {
        vt_up_t: Hb31UpStateF64::default(),
        hb31_dn: Hb31DownStateF64::default(),
        sharp3: Sharp3StateF64::default(),
        strips: [StripStateF64::default(); 4],
        t_refl: super::super::t_refl_bptt::TReflStateF64::default(),
        q_post_held: [0.0; 2],
        op_t_ckpts: [const { None }; 4],
    };
    let mut op_t_fwd = plan.init_op_t_bank(model, n, sr, false);
    let mut out_l = vec![0.0_f64; n];
    let mut out_r = vec![0.0_f64; n];
    let mut checkpoints = Vec::with_capacity(num_chunks);

    for c in 0..num_chunks {
        let start = c * chunk_sz;
        let end = (start + chunk_sz).min(n);
        let mut snap = ckpt_state.clone();
        snap.op_t_ckpts = core::array::from_fn(|q| {
            op_t_fwd[q]
                .as_ref()
                .map(OpTQuadStepState::capture_checkpoint)
        });
        checkpoints.push(snap);
        for t in start..end {
            let (y, _, _) = step_cached_frame_forward(
                t,
                model,
                cfg,
                &plan,
                cache,
                &mut ckpt_state,
                &mut op_t_fwd,
                false,
            );
            out_l[t] = y[0];
            out_r[t] = y[1];
        }
    }

    let mut final_state = SonaV5EvalState::default();
    final_state.vt_up[ti] = ckpt_state.vt_up_t;
    final_state.hb31_dn = ckpt_state.hb31_dn;
    final_state.sharp3 = ckpt_state.sharp3;
    for (local_k, s) in rng.clone().enumerate() {
        final_state.strips[s] = ckpt_state.strips[local_k];
    }
    final_state.t_refl = ckpt_state.t_refl;
    final_state.q_post_held = ckpt_state.q_post_held;

    let mut op_t_rev: [Option<OpTQuadReverseState>; 4] =
        core::array::from_fn(|q| op_t_fwd[q].as_ref().map(|_| OpTQuadReverseState::new(n)));
    let mut adj_state = SonaV5EvalState::default();
    let mut t_refl_carry = TReflReverseCarryF64::default();
    let mut grads = SonaV5EvalGrads::zero();

    for c in (0..num_chunks).rev() {
        let start = c * chunk_sz;
        let end = (start + chunk_sz).min(n);
        let chunk_len = end - start;
        let mut replay = checkpoints[c].clone();
        for q in 0..plan.active_quads {
            if let (Some(fw), Some(oc)) = (op_t_fwd[q].as_mut(), replay.op_t_ckpts[q].as_ref()) {
                fw.restore_for_chunk_replay(oc, chunk_len);
            }
        }
        let mut t_refl_tape = TReflChunkTapeF64::begin_chunk(
            &model.t_reflections[..],
            plan.n_refl,
            sr,
            &replay.t_refl,
            chunk_len,
        );
        let mut chunk_tapes = Vec::with_capacity(chunk_len);
        for t in start..end {
            let (_, y_strips, tape) = step_cached_frame_forward(
                t,
                model,
                cfg,
                &plan,
                cache,
                &mut replay,
                &mut op_t_fwd,
                true,
            );
            t_refl_tape.push_frame(y_strips);
            chunk_tapes.push(tape.expect("cached chunk tape recorded"));
        }

        let mut adj_sum_pre_q = vec![[0.0_f64; 2]; chunk_len];
        let mut adj_refl = vec![[0.0_f64; 2]; chunk_len];
        for local_i in (0..chunk_len).rev() {
            let t = start + local_i;
            let (asum, arefl) = step_cached_reverse_post_sum(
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

        for local_i in (0..chunk_len).rev() {
            let t = start + local_i;
            step_cached_reverse_core(
                t,
                cache.u_front_1x[t],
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

    Ok(SonaV5BpttOutput {
        out_l,
        out_r,
        grads,
        final_state,
        num_chunks,
        used_mono_4lane: plan.mono_4lane,
    })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn step_cached_reverse_post_sum(
    adj_out_lr: [f64; 2],
    model: &SonaV5ModelF64,
    cfg: &SonaV5EvalConfig,
    plan: &ResolvedEvalPlan,
    tape: &CachedFrameTape,
    adj_state: &mut SonaV5EvalState,
    t_refl_carry: &mut TReflReverseCarryF64,
    grads: &mut SonaV5EvalGrads,
) -> ([f64; 2], [f64; 2]) {
    grads.tier_gain_trim += plan.polarity_sign
        * (adj_out_lr[0] * tape.folded_raw[0] + adj_out_lr[1] * tape.folded_raw[1]);
    let adj_folded = [adj_out_lr[0] * plan.eff_trim, adj_out_lr[1] * plan.eff_trim];
    let adj_scaled = if plan.mono_out {
        let m = 0.5 * (adj_folded[0] + adj_folded[1]);
        [m, m]
    } else {
        adj_folded
    };
    grads.d_slot31_lr[0] += adj_scaled[0] * tape.post_pre_s31[0];
    grads.d_slot31_lr[1] += adj_scaled[1] * tape.post_pre_s31[1];
    let adj_post = [
        adj_scaled[0] * cfg.slot31_lr[0],
        adj_scaled[1] * cfg.slot31_lr[1],
    ];

    let mut adj_sum_pre_q = adj_post;
    if plan.q_post_mix > 0.0 {
        for ch in 0..2 {
            let ap = adj_post[ch];
            if plan.q_post_open {
                grads.d_q_post_mix += ap * (tape.q_post_out[ch] - tape.sum_pre_q[ch]);
            }
            let dy_q = ap * plan.q_post_mix;
            let mut qg = OpNPreGrads::default();
            let g_in = plan.q_resolved.step_reverse_frame(
                OpNPreFrameSample {
                    dy: dy_q,
                    xt: tape.sum_pre_q[ch],
                    ht: tape.q_post_out[ch],
                    h_prev: tape.q_post_h_prev[ch],
                    g_clk: tape.q_post_g_clk[ch],
                    dg_dzh: tape.q_post_dg_dzh[ch],
                },
                &mut adj_state.q_post_held[ch],
                &mut qg,
            );
            adj_sum_pre_q[ch] = ap * (1.0 - plan.q_post_mix) + g_in;
            grads.d_pooled_q.accumulate(qg);
            if plan.q_zoh_rate_open {
                grads.d_q_zoh_rate_hz += qg.d_zoh_hold_depth * (-1.0 / 48_000.0);
            }
        }
    }

    grads.d_t_refl_gain +=
        adj_sum_pre_q[0] * tape.refl_acc[0] + adj_sum_pre_q[1] * tape.refl_acc[1];
    grads.d_wet_scale += adj_sum_pre_q[0] * tape.quad_sum[0] + adj_sum_pre_q[1] * tape.quad_sum[1];
    if plan.mono_4lane {
        let g_di_tot = adj_sum_pre_q[0] * tape.u_pdc[0] + adj_sum_pre_q[1] * tape.u_pdc[1];
        grads.g_di_lr[0] += 0.5 * g_di_tot;
        grads.g_di_lr[1] += 0.5 * g_di_tot;
    } else {
        grads.g_di_lr[0] += adj_sum_pre_q[0] * tape.u_pdc[0];
        grads.g_di_lr[1] += adj_sum_pre_q[1] * tape.u_pdc[1];
    }
    let _ = pullback_u_pdc_frame_rev(
        [
            adj_sum_pre_q[0] * model.g_di_lr[0],
            adj_sum_pre_q[1] * model.g_di_lr[1],
        ],
        plan.pdc_samples,
        t_refl_carry,
    );
    let adj_refl = [
        adj_sum_pre_q[0] * cfg.t_refl_gain,
        adj_sum_pre_q[1] * cfg.t_refl_gain,
    ];
    (adj_sum_pre_q, adj_refl)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn step_cached_reverse_core(
    t: usize,
    u_front: [f64; 2],
    adj_sum_pre_q: [f64; 2],
    mut adj_y_strips: [f64; 2],
    model: &SonaV5ModelF64,
    cfg: &SonaV5EvalConfig,
    plan: &ResolvedEvalPlan,
    tape: &CachedFrameTape,
    op_t_fwd: &[Option<OpTQuadStepState>; 4],
    op_t_rev: &mut [Option<OpTQuadReverseState>; 4],
    adj_state: &mut SonaV5EvalState,
    grads: &mut SonaV5EvalGrads,
) {
    let ti = plan.max_tier_idx;
    let rng = tier_strip_range_by_idx(ti);

    let bank_rev = step_op_t_bank_highway_frame_rev(
        op_t_rev,
        &OpTBankHighwayRevIn {
            fwd: op_t_fwd,
            active_q: plan.active_quads,
            quad_vt_causal_mask: plan.quad_vt_causal_mask,
            t,
            y_strips: tape.y_strips,
            causal_prefixes: tape.causal_prefixes,
            u_front,
            quad_uin_send: plan.quad_uin_send,
            quad_uin_send_open: plan.quad_uin_send_open,
            y_wet_t: tape.y_wet,
            mean_per_q_t: tape.mean_per_q,
            d_out_l: adj_sum_pre_q[0] * cfg.wet_scale,
            d_out_r: adj_sum_pre_q[1] * cfg.wet_scale,
        },
    );
    adj_y_strips[0] += bank_rev.d_y_strips[0];
    adj_y_strips[1] += bank_rev.d_y_strips[1];
    grads.d_quad_uin_send += bank_rev.d_quad_uin_send;

    let adj_y_subs = if plan.m_core == 2 {
        let (a0, a1) = Hb31DownStateF64::step_stereo_adj_with_table(
            &mut adj_state.hb31_dn,
            adj_y_strips,
            plan.decim47_table,
        );
        [a0, a1]
    } else {
        let a0 =
            Sharp3StateF64::step_stereo_adj(&mut adj_state.sharp3, adj_y_strips, plan.sharp3_table);
        [a0, [0.0; 2]]
    };

    let mut adj_vt_t_subs = [[0.0_f64; 2]; 2];
    let rng_len = rng.len();
    for sub in (0..plan.m_core).rev() {
        let adj_out_ti = adj_y_subs[sub];
        for (rev_offset, s) in rng.clone().rev().enumerate() {
            let local_k = rng_len - 1 - rev_offset;
            let rev = step_strip_reverse_prepared_with_s3_adj_f64(
                &model.strips[s],
                &plan.prepared_strips[s],
                cfg.g_strip[s],
                &tape.strip_tapes[local_k][sub],
                adj_out_ti,
                None,
                plan.mono_4lane,
                &mut adj_state.strips[s],
                &mut grads.strips[s],
            );
            adj_vt_t_subs[sub][0] += rev.adj_v_t[0];
            adj_vt_t_subs[sub][1] += rev.adj_v_t[1];
        }
    }

    let mut adj_vt_t_1x = [0.0_f64; 2];
    if (plan.vt_tier_active_mask & (1_u8 << ti)) != 0 {
        adj_vt_t_1x = if plan.m_core == 2 {
            Hb31UpStateF64::step_stereo_adj(
                &mut adj_state.vt_up[ti].hist,
                adj_vt_t_subs[0],
                adj_vt_t_subs[1],
            )
        } else {
            adj_vt_t_subs[0]
        };
    }

    let mut d_cb_vr = [[0.0_f64; 4]; 4];
    if (plan.vt_tier_active_mask & (1_u8 << ti)) != 0 && plan.op_t_gain != 0.0 {
        if plan.op_t_gain_open {
            grads.d_op_t_gain +=
                adj_vt_t_1x[0] * tape.vt_t_raw_cum[0] + adj_vt_t_1x[1] * tape.vt_t_raw_cum[1];
        }
        let suffix_adj = [
            adj_vt_t_1x[0] * plan.op_t_gain,
            adj_vt_t_1x[1] * plan.op_t_gain,
        ];
        for q in (0..=ti.min(plan.max_vt_q.saturating_sub(1))).rev() {
            if plan.cb_masks[q] != 0
                && let Some(top) = tape.tops[q].as_ref()
            {
                for k in 0..4 {
                    let idx = q * 4 + k;
                    let w = model.temporal_route.opt_to_lr[idx];
                    grads.d_opt_to_lr[idx][0] += suffix_adj[0] * top.cb_v_read[k];
                    grads.d_opt_to_lr[idx][1] += suffix_adj[1] * top.cb_v_read[k];
                    d_cb_vr[q][k] += suffix_adj[0] * w[0] + suffix_adj[1] * w[1];
                }
            }
        }
    }

    for q in 0..plan.active_quads {
        if let (Some(fw), Some(rv)) = (op_t_fwd[q].as_ref(), op_t_rev[q].as_mut()) {
            rv.reverse_top_of_frame_read(
                fw,
                t,
                [bank_rev.d_vr_end[q], d_cb_vr[q]],
                bank_rev.d_rwin_freeze[q],
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use dnam_vm::Tier;
    use dnam_vm::bin::DNBN_FLAG_SINGLE_INPUT;

    use super::*;

    #[test]
    fn test_cached_replay_post_q_mono_4lane_fallbacks_and_error_guards() {
        let sr = 48_000.0;
        let n = 96;
        let in_l: Vec<f64> = (0..n).map(|i| 0.35 * ((i as f64) * 0.21).sin()).collect();
        let adj: Vec<f64> = (0..n).map(|i| 0.40 * ((i as f64) * 0.17).cos()).collect();

        let mut model = SonaV5ModelF64::new(sr);
        model.header_flags = DNBN_FLAG_SINGLE_INPUT;
        model.strips[0].w_in_mid = [0.45, -0.25, 0.2, 0.15];
        model.strips[0].w_ro_lr[0][0] = 0.3;
        model.strips[0].w_ro_lr[1][0] = 0.3;
        model.strips[1].w_in_mid = [0.35, -0.2, 0.15, 0.1];
        model.strips[1].w_hwy_mid = [0.25, -0.15, 0.1, -0.05];
        model.strips[1].w_ro_lr[0][0] = 0.22;
        model.strips[1].w_ro_lr[1][0] = 0.22;
        model.g_di_lr = [0.15, 0.15];

        let cfg_mono4 = SonaV5EvalConfig {
            tier: Tier::Full,
            sample_rate_hz: sr,
            oversample_factor: 1,
            chunk_frames: 48,
            allow_mono_4lane: true,
            ..SonaV5EvalConfig::default()
        };

        // Dimension mismatch errors and empty/None/incompatible fallbacks.
        assert!(
            eval_v5_model_forward_cached(&model, &in_l, &in_l[..10], &cfg_mono4, None).is_err()
        );
        assert!(
            eval_v5_model_chunked_bptt_cached(
                &model,
                &in_l,
                &in_l[..10],
                &adj,
                &adj,
                &cfg_mono4,
                None,
            )
            .is_err()
        );
        let cache_m4 = LowerTierStripCache::build(&model, &in_l, &in_l, &cfg_mono4)
            .unwrap()
            .unwrap();
        let empty = eval_v5_model_chunked_bptt_cached(
            &model,
            &[],
            &[],
            &[],
            &[],
            &cfg_mono4,
            Some(&cache_m4),
        )
        .unwrap();
        assert_eq!(empty.num_chunks, 0);

        let fwd_none =
            eval_v5_model_forward_cached(&model, &in_l, &in_l, &cfg_mono4, None).unwrap();
        let bptt_m4 = eval_v5_model_chunked_bptt_cached(
            &model,
            &in_l,
            &in_l,
            &adj,
            &adj,
            &cfg_mono4,
            Some(&cache_m4),
        )
        .unwrap();
        assert!(bptt_m4.used_mono_4lane);
        assert_eq!(bptt_m4.out_l, fwd_none.out_l);

        let mut cfg_incompat = cfg_mono4;
        cfg_incompat.g_strip[0] = 0.75;
        let fwd_inc =
            eval_v5_model_forward_cached(&model, &in_l, &in_l, &cfg_incompat, Some(&cache_m4))
                .unwrap();
        let bptt_inc = eval_v5_model_chunked_bptt_cached(
            &model,
            &in_l,
            &in_l,
            &adj,
            &adj,
            &cfg_incompat,
            Some(&cache_m4),
        )
        .unwrap();
        assert_eq!(fwd_inc.out_l, bptt_inc.out_l);

        // Post-sum PooledBusQ (`q_post_mix > 0`, `q_zoh_rate_open`) + mono_out parity vs uncached.
        model.pooled_q.post_mix = 0.40;
        model.pooled_q.gamma_bc = 0.65;
        model.pooled_q.zoh_rate_hz = 8_000.0;
        model.pooled_q.beta_q = 5.0;
        let cache_pq = LowerTierStripCache::build(&model, &in_l, &in_l, &cfg_mono4)
            .unwrap()
            .unwrap();
        let bptt_pq_cached = eval_v5_model_chunked_bptt_cached(
            &model,
            &in_l,
            &in_l,
            &adj,
            &adj,
            &cfg_mono4,
            Some(&cache_pq),
        )
        .unwrap();
        let bptt_pq_full =
            eval_v5_model_chunked_bptt(&model, &in_l, &in_l, &adj, &adj, &cfg_mono4).unwrap();
        assert_eq!(bptt_pq_cached.out_l, bptt_pq_full.out_l);
        assert_eq!(
            bptt_pq_cached.grads.d_q_post_mix.to_bits(),
            bptt_pq_full.grads.d_q_post_mix.to_bits()
        );
        assert_eq!(
            bptt_pq_cached.grads.d_q_zoh_rate_hz.to_bits(),
            bptt_pq_full.grads.d_q_zoh_rate_hz.to_bits()
        );
    }
}
