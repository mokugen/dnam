//! Single host-frame forward & exact two-stage reverse-mode BPTT steps for
//! [`super::ResolvedEvalPlan`] (`SONA v5.0` Strip-Highway isomorphism; `ADR-0030`,
//! `ref[train.pipeline.isomorphism-parity]`).

use crate::solver::model::SonaV5ModelF64;
use crate::solver::pooled::op_n_pre::{OpNPreFrameSample, OpNPreGrads};
use crate::solver::pooled::op_t_quad::adjoint::OpTQuadReverseState;
use crate::solver::pooled::op_t_quad::bank::{
    OpTBankHighwayRevIn, step_op_t_bank_highway_frame_fwd, step_op_t_bank_highway_frame_rev,
};
use crate::solver::pooled::op_t_quad::forward::{OpTQuadStepState, OpTTopRead};

use super::super::d0_front_bptt::{
    D0FrontFrameTapeF64, step_d0_front_forward_f64, step_d0_front_reverse_f64,
};
use super::super::hb31::{Hb31DownStateF64, Hb31UpStateF64, Sharp3StateF64};
use super::super::pooled_p_bptt::{PooledPStateF64, PooledPSubRec};
use super::super::strip_bptt::{
    StripFwdTapSink, StripHighwayInF64, StripStepTapeF64, step_strip_forward_prepared_f64,
    step_strip_reverse_prepared_with_s3_adj_f64,
};
use super::super::t_refl_bptt::{
    TReflReverseCarryF64, pullback_u_pdc_frame_rev, step_t_refl_hydrated_forward_f64,
};
use super::super::{SonaV5EvalConfig, SonaV5EvalGrads, SonaV5EvalState};
use super::{ResolvedEvalPlan, tier_strip_range_by_idx};

pub(crate) struct ChunkFrameTape {
    tops: [Option<OpTTopRead>; 4],
    vt_raw_cum: [[f64; 2]; 4],
    d0_tape: D0FrontFrameTapeF64,
    u_d0: [f64; 2],
    q_pre_h_prev: [f64; 2],
    q_pre_out: [f64; 2],
    q_pre_g_clk: [f64; 2],
    q_pre_dg_dzh: [f64; 2],
    u_front: [f64; 2],
    p_recs: [PooledPSubRec; 2],
    strip_tapes: Vec<[StripStepTapeF64; 2]>,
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

impl ChunkFrameTape {
    #[inline]
    pub(super) fn strip0_s3_sub_out(&self, sub: usize) -> [[f64; 4]; 2] {
        self.strip_tapes[0][sub].s3_output_lr()
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn step_host_frame_forward(
    t: usize,
    in_l_t: f64,
    in_r_t: f64,
    model: &SonaV5ModelF64,
    cfg: &SonaV5EvalConfig,
    plan: &ResolvedEvalPlan,
    state: &mut SonaV5EvalState,
    op_t_fwd: &mut [Option<OpTQuadStepState>; 4],
    record: bool,
) -> ([f64; 2], [f64; 2], Option<ChunkFrameTape>) {
    let in_r_eff = if plan.single_input { in_l_t } else { in_r_t };
    let u_in_1x = [in_l_t, in_r_eff];

    // 1. Top-of-Frame Op-T read + tier-causal v_T^(<= q) @ 1x.
    let tops: [Option<OpTTopRead>; 4] = core::array::from_fn(|q| {
        op_t_fwd[q]
            .as_ref()
            .map(OpTQuadStepState::step_top_of_frame_read)
    });
    let mut vt_raw_cum = [[0.0_f64; 2]; 4];
    let mut vt_1x = [[0.0_f64; 2]; 4];
    if plan.max_vt_q > 0 && plan.op_t_gain != 0.0 {
        let mut cum = [0.0_f64; 2];
        for q in 0..plan.max_vt_q {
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
            vt_raw_cum[q] = cum;
            vt_1x[q] = [plan.op_t_gain * cum[0], plan.op_t_gain * cum[1]];
        }
    }

    // 2. Front-end D_0 -> Pre-core Pooled Q (`apply_front_d0_and_pre_q` isomorphism).
    let mut d0_tape = D0FrontFrameTapeF64::default();
    let u_d0 = step_d0_front_forward_f64(
        &plan.d0_params,
        u_in_1x,
        &mut state.d0_front,
        record.then_some(&mut d0_tape),
    );

    let q_pre_h_prev = state.q_pre_held;
    let mut q_pre_out = u_d0;
    let mut q_pre_g_clk = [1.0_f64; 2];
    let mut q_pre_dg_dzh = [0.0_f64; 2];
    let u_front = if plan.q_pre_mix > 0.0 {
        for ch in 0..2 {
            let (yt, _, g_clk, dg) =
                plan.q_resolved
                    .step_forward_frame(t, u_d0[ch], &mut state.q_pre_held[ch]);
            q_pre_out[ch] = yt;
            q_pre_g_clk[ch] = g_clk;
            q_pre_dg_dzh[ch] = dg;
        }
        [
            u_d0[0] + plan.q_pre_mix * (q_pre_out[0] - u_d0[0]),
            u_d0[1] + plan.q_pre_mix * (q_pre_out[1] - u_d0[1]),
        ]
    } else {
        u_d0
    };

    // 3. HB31_LIVE upsample (`u_front` + active `vt_1x[0..4]`) + Pooled P + Strip-Highway + DECIM47/SHARP3.
    let u_subs = if plan.m_core == 2 {
        state.hb31_up.step_stereo(u_front)
    } else {
        [u_front, [0.0; 2]]
    };
    let mut vt_subs = [[[0.0_f64; 2]; 2]; 4];
    for ti in 0..4 {
        if (plan.vt_tier_active_mask & (1_u8 << ti)) != 0 {
            vt_subs[ti] = if plan.m_core == 2 {
                state.vt_up[ti].step_stereo(vt_1x[ti])
            } else {
                [vt_1x[ti], [0.0; 2]]
            };
        }
    }

    let mut p_recs = [PooledPSubRec::default(); 2];
    let mut strip_tapes = if record {
        vec![[StripStepTapeF64::default(); 2]; plan.active_strips]
    } else {
        Vec::new()
    };

    let mut y_subs = [[0.0_f64; 2]; 2];
    let mut prefix_subs = [[[0.0_f64; 2]; 2]; 3];

    for sub in 0..plan.m_core {
        let (p_car, sub_inj, prec) = state.pooled_p.step_forward_sub(&plan.p_params, u_subs[sub]);
        p_recs[sub] = prec;
        let u_strip = [u_subs[sub][0] + sub_inj[0], u_subs[sub][1] + sub_inj[1]];

        let mut cum = [0.0_f64; 2];
        for ti in 0..=plan.max_tier_idx {
            let s_core_lt = if ti == 0 { [0.0; 2] } else { cum };
            let v_t = vt_subs[ti][sub];
            let hwy_in = StripHighwayInF64 {
                u_in: u_strip,
                s_core_lt,
                v_t,
            };
            let rng = tier_strip_range_by_idx(ti);
            let mut st_outs = [[0.0_f64; 2]; 4];
            for (local_k, s) in rng.clone().enumerate() {
                let sink = if record {
                    StripFwdTapSink::FullTape(&mut strip_tapes[s][sub])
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
                    &mut state.strips[s],
                    None,
                    sink,
                )
                .out_lr;
            }
            // Balanced intra-tier summation matching dnam-vm strips.rs to 0-ULP!
            let delta = match rng.len() {
                1 => st_outs[0],
                2 => [st_outs[0][0] + st_outs[1][0], st_outs[0][1] + st_outs[1][1]],
                _ => [
                    (st_outs[0][0] + st_outs[1][0]) + (st_outs[2][0] + st_outs[3][0]),
                    (st_outs[0][1] + st_outs[1][1]) + (st_outs[2][1] + st_outs[3][1]),
                ],
            };
            cum = if ti == 0 {
                delta
            } else {
                [cum[0] + delta[0], cum[1] + delta[1]]
            };
            if ti < 3 && (plan.prefix_decim_mask & (1_u8 << ti)) != 0 {
                prefix_subs[ti][sub] = cum;
            }
        }
        y_subs[sub] = cum;
    }

    let y_strips = if plan.m_core == 2 {
        state
            .hb31_dn
            .step_stereo_with_table(y_subs[0], y_subs[1], plan.decim47_table)
    } else {
        state.sharp3.step_stereo(y_subs[0], plan.sharp3_table)
    };
    let mut causal_prefixes = [[0.0_f64; 2]; 3];
    for q in 0..3 {
        if (plan.prefix_decim_mask & (1_u8 << q)) != 0 {
            causal_prefixes[q] = if plan.m_core == 2 {
                state.prefix_dn[q].step_stereo_with_table(
                    prefix_subs[q][0],
                    prefix_subs[q][1],
                    plan.decim47_table,
                )
            } else {
                state.prefix_sharp3[q].step_stereo(prefix_subs[q][0], plan.sharp3_table)
            };
        }
    }

    // 4. Unified `1x` `T`: `u_pdc` dry alignment + `[16..64]` continuous-lag reflections + `TransportQuad`s.
    let (u_pdc, refl_acc) = step_t_refl_hydrated_forward_f64(
        &plan.hydrated_t_refl,
        u_in_1x,
        plan.pdc_samples,
        y_strips,
        &mut state.t_refl,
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

    // 5. Output summation -> Post-sum Pooled Q -> slot 31 L/R -> mono fold -> tier_gain_trim.
    let y_t = [
        cfg.t_refl_gain * refl_acc[0] + cfg.wet_scale * bank_out.wet_sum[0],
        cfg.t_refl_gain * refl_acc[1] + cfg.wet_scale * bank_out.wet_sum[1],
    ];
    let sum_pre_q = [
        y_strips[0] + y_t[0] + model.g_di_lr[0] * u_pdc[0],
        y_strips[1] + y_t[1] + model.g_di_lr[1] * u_pdc[1],
    ];

    let q_post_h_prev = state.q_post_held;
    let mut q_post_out = sum_pre_q;
    let mut q_post_g_clk = [1.0_f64; 2];
    let mut q_post_dg_dzh = [0.0_f64; 2];
    let post_pre_s31 = if plan.q_post_mix > 0.0 {
        for ch in 0..2 {
            let (yt, _, g_clk, dg) =
                plan.q_resolved
                    .step_forward_frame(t, sum_pre_q[ch], &mut state.q_post_held[ch]);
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
        Some(ChunkFrameTape {
            tops,
            vt_raw_cum,
            d0_tape,
            u_d0,
            q_pre_h_prev,
            q_pre_out,
            q_pre_g_clk,
            q_pre_dg_dzh,
            u_front,
            p_recs,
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

#[allow(clippy::too_many_arguments)]
pub(crate) fn step_host_frame_reverse_post_sum(
    adj_out_lr: [f64; 2],
    model: &SonaV5ModelF64,
    cfg: &SonaV5EvalConfig,
    plan: &ResolvedEvalPlan,
    tape: &ChunkFrameTape,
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
pub(crate) fn step_host_frame_reverse_core_and_front(
    t: usize,
    adj_sum_pre_q: [f64; 2],
    adj_y_strips: [f64; 2],
    model: &SonaV5ModelF64,
    cfg: &SonaV5EvalConfig,
    plan: &ResolvedEvalPlan,
    tape: &ChunkFrameTape,
    op_t_fwd: &[Option<OpTQuadStepState>; 4],
    op_t_rev: &mut [Option<OpTQuadReverseState>; 4],
    adj_state: &mut SonaV5EvalState,
    grads: &mut SonaV5EvalGrads,
) {
    step_host_frame_reverse_core_and_front_with_s3(
        t,
        adj_sum_pre_q,
        adj_y_strips,
        None,
        model,
        cfg,
        plan,
        tape,
        op_t_fwd,
        op_t_rev,
        adj_state,
        grads,
    );
}

#[allow(clippy::too_many_arguments)]
pub(super) fn step_host_frame_reverse_core_and_front_with_s3(
    t: usize,
    adj_sum_pre_q: [f64; 2],
    mut adj_y_strips: [f64; 2],
    adj_s3_strip0: Option<&[[[f64; 4]; 2]; 2]>,
    model: &SonaV5ModelF64,
    cfg: &SonaV5EvalConfig,
    plan: &ResolvedEvalPlan,
    tape: &ChunkFrameTape,
    op_t_fwd: &[Option<OpTQuadStepState>; 4],
    op_t_rev: &mut [Option<OpTQuadReverseState>; 4],
    adj_state: &mut SonaV5EvalState,
    grads: &mut SonaV5EvalGrads,
) {
    // 1. Reverse Op-T TransportQuad bank (`y_strips`, `causal_prefixes`, `u_front`, `quad_uin_send`).
    let bank_rev = step_op_t_bank_highway_frame_rev(
        op_t_rev,
        &OpTBankHighwayRevIn {
            fwd: op_t_fwd,
            active_q: plan.active_quads,
            quad_vt_causal_mask: plan.quad_vt_causal_mask,
            t,
            y_strips: tape.y_strips,
            causal_prefixes: tape.causal_prefixes,
            u_front: tape.u_front,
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

    // 2. Reverse DECIM47_LIVE / SHARP3 on `y_strips` and `causal_prefixes[0..3]`.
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

    let mut adj_prefix_subs = [[[0.0_f64; 2]; 2]; 3];
    for q in 0..3 {
        if (plan.prefix_decim_mask & (1_u8 << q)) != 0 {
            adj_prefix_subs[q] = if plan.m_core == 2 {
                let (a0, a1) = Hb31DownStateF64::step_stereo_adj_with_table(
                    &mut adj_state.prefix_dn[q],
                    bank_rev.d_causal_prefixes[q],
                    plan.decim47_table,
                );
                [a0, a1]
            } else {
                let a0 = Sharp3StateF64::step_stereo_adj(
                    &mut adj_state.prefix_sharp3[q],
                    bank_rev.d_causal_prefixes[q],
                    plan.sharp3_table,
                );
                [a0, [0.0; 2]]
            };
        }
    }

    // 3. Reverse Strip-Highway across tiers `max_tier_idx..=0` + Pooled P.
    let mut adj_u_subs = [[0.0_f64; 2]; 2];
    let mut adj_vt_subs = [[[0.0_f64; 2]; 2]; 4];

    for sub in (0..plan.m_core).rev() {
        let mut adj_p_car = [[0.0_f64; 4]; 2];
        let mut adj_u_strip = [0.0_f64; 2];
        let mut adj_cum = [0.0_f64; 2];

        for ti in (0..=plan.max_tier_idx).rev() {
            let mut adj_out_ti = adj_cum;
            if ti == plan.max_tier_idx {
                adj_out_ti[0] += adj_y_subs[sub][0];
                adj_out_ti[1] += adj_y_subs[sub][1];
            }
            if ti < 3 && (plan.prefix_decim_mask & (1_u8 << ti)) != 0 {
                adj_out_ti[0] += adj_prefix_subs[ti][sub][0];
                adj_out_ti[1] += adj_prefix_subs[ti][sub][1];
            }

            let mut adj_hwy_from_ti = [0.0_f64; 2];
            for s in tier_strip_range_by_idx(ti).rev() {
                let s3_inj = if s == 0 {
                    adj_s3_strip0.map(|arr| arr[sub])
                } else {
                    None
                };
                let rev = step_strip_reverse_prepared_with_s3_adj_f64(
                    &model.strips[s],
                    &plan.prepared_strips[s],
                    cfg.g_strip[s],
                    &tape.strip_tapes[s][sub],
                    adj_out_ti,
                    s3_inj,
                    plan.mono_4lane,
                    &mut adj_state.strips[s],
                    &mut grads.strips[s],
                );
                adj_u_strip[0] += rev.adj_u_in[0];
                adj_u_strip[1] += rev.adj_u_in[1];
                adj_hwy_from_ti[0] += rev.adj_s_core_lt[0];
                adj_hwy_from_ti[1] += rev.adj_s_core_lt[1];
                adj_vt_subs[ti][sub][0] += rev.adj_v_t[0];
                adj_vt_subs[ti][sub][1] += rev.adj_v_t[1];
                for ch in 0..2 {
                    for l in 0..4 {
                        adj_p_car[ch][l] += rev.adj_p_car[ch][l];
                    }
                }
            }
            if ti > 0 {
                adj_cum = [
                    adj_out_ti[0] + adj_hwy_from_ti[0],
                    adj_out_ti[1] + adj_hwy_from_ti[1],
                ];
            }
        }

        let au_p = PooledPStateF64::step_reverse_sub(
            &mut adj_state.pooled_p,
            &plan.p_params,
            &tape.p_recs[sub],
            adj_p_car,
            adj_u_strip,
            &mut grads.pooled_p,
        );
        adj_u_subs[sub][0] += adj_u_strip[0] + au_p[0];
        adj_u_subs[sub][1] += adj_u_strip[1] + au_p[1];
    }

    // 4. Reverse HB31_LIVE upsamplers (`u_front` + `vt_1x[0..4]`).
    let mut adj_u_front = if plan.m_core == 2 {
        Hb31UpStateF64::step_stereo_adj(&mut adj_state.hb31_up.hist, adj_u_subs[0], adj_u_subs[1])
    } else {
        adj_u_subs[0]
    };
    adj_u_front[0] += bank_rev.d_u_front[0];
    adj_u_front[1] += bank_rev.d_u_front[1];

    let mut adj_vt_1x = [[0.0_f64; 2]; 4];
    for ti in 0..4 {
        if (plan.vt_tier_active_mask & (1_u8 << ti)) != 0 {
            adj_vt_1x[ti] = if plan.m_core == 2 {
                Hb31UpStateF64::step_stereo_adj(
                    &mut adj_state.vt_up[ti].hist,
                    adj_vt_subs[ti][0],
                    adj_vt_subs[ti][1],
                )
            } else {
                adj_vt_subs[ti][0]
            };
        }
    }

    // 5. Reverse pre-core Pooled Q -> Front-end D_0.
    let mut adj_u_d0 = adj_u_front;
    if plan.q_pre_mix > 0.0 {
        for ch in 0..2 {
            let au = adj_u_front[ch];
            if plan.q_pre_open {
                grads.d_q_pre_mix += au * (tape.q_pre_out[ch] - tape.u_d0[ch]);
            }
            let dy_q = au * plan.q_pre_mix;
            let mut qg = OpNPreGrads::default();
            let g_in = plan.q_resolved.step_reverse_frame(
                OpNPreFrameSample {
                    dy: dy_q,
                    xt: tape.u_d0[ch],
                    ht: tape.q_pre_out[ch],
                    h_prev: tape.q_pre_h_prev[ch],
                    g_clk: tape.q_pre_g_clk[ch],
                    dg_dzh: tape.q_pre_dg_dzh[ch],
                },
                &mut adj_state.q_pre_held[ch],
                &mut qg,
            );
            adj_u_d0[ch] = au * (1.0 - plan.q_pre_mix) + g_in;
            grads.d_pooled_q.accumulate(qg);
            if plan.q_zoh_rate_open {
                grads.d_q_zoh_rate_hz += qg.d_zoh_hold_depth * (-1.0 / 48_000.0);
            }
        }
    }
    let _ = step_d0_front_reverse_f64(
        &plan.d0_params,
        &tape.d0_tape,
        adj_u_d0,
        &mut adj_state.d0_front.env_state,
        &mut grads.d0_front,
    );

    // 6. Reverse tier-causal v_T^(<= q) + Op-T top-of-frame reads.
    let mut d_cb_vr = [[0.0_f64; 4]; 4];
    if plan.max_vt_q > 0 && plan.op_t_gain != 0.0 {
        let mut suffix_adj_cum = [0.0_f64; 2];
        for q in (0..plan.max_vt_q).rev() {
            if (plan.vt_tier_active_mask & (1_u8 << q)) != 0 {
                if plan.op_t_gain_open {
                    grads.d_op_t_gain += adj_vt_1x[q][0] * tape.vt_raw_cum[q][0]
                        + adj_vt_1x[q][1] * tape.vt_raw_cum[q][1];
                }
                suffix_adj_cum[0] += adj_vt_1x[q][0] * plan.op_t_gain;
                suffix_adj_cum[1] += adj_vt_1x[q][1] * plan.op_t_gain;
            }
            if plan.cb_masks[q] != 0
                && let Some(top) = tape.tops[q].as_ref()
            {
                for k in 0..4 {
                    let idx = q * 4 + k;
                    let w = model.temporal_route.opt_to_lr[idx];
                    grads.d_opt_to_lr[idx][0] += suffix_adj_cum[0] * top.cb_v_read[k];
                    grads.d_opt_to_lr[idx][1] += suffix_adj_cum[1] * top.cb_v_read[k];
                    d_cb_vr[q][k] += suffix_adj_cum[0] * w[0] + suffix_adj_cum[1] * w[1];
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
