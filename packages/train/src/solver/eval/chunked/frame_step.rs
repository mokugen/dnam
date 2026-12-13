//! Single host-frame forward & exact reverse-mode BPTT steps for [`super::ResolvedEvalPlan`].

use crate::solver::model::SonaV5ModelF64;
use crate::solver::pooled::op_n_pre::{OpNPreFrameSample, OpNPreGrads};
use crate::solver::pooled::op_t_quad::adjoint::OpTQuadReverseState;
use crate::solver::pooled::op_t_quad::bank::{
    OpTBankFrameRevIn, step_op_t_bank_frame_fwd, step_op_t_bank_frame_rev,
};
use crate::solver::pooled::op_t_quad::forward::{OpTQuadStepState, OpTTopRead};

use super::super::hb31::{
    Hb31DownStateF64, Hb31UpStateF64, Node1BridgeGradsMut, Node1BridgeStateF64, Node1FrameRec,
    Sharp3StateF64,
};
use super::super::node2_bptt::{
    Node2FrameRec, Node2Step1Params, Node2StepGradsMut, step_node2_cab_and_er_forward,
    step_node2_cab_and_er_reverse,
};
use super::super::pooled_p_bptt::{PooledPStateF64, PooledPSubRec};
use super::super::strip_bptt::{StripStepTapeF64, step_strip_forward_f64, step_strip_reverse_f64};
use super::super::{SonaV5EvalConfig, SonaV5EvalGrads, SonaV5EvalState};
use super::ResolvedEvalPlan;

pub(crate) struct ChunkFrameTape {
    tops: [Option<OpTTopRead>; 4],
    cb_acc_lr: [f64; 2],
    u_pre_q: [f64; 2],
    q_pre_h_prev: [f64; 2],
    q_pre_out: [f64; 2],
    q_pre_g_clk: [f64; 2],
    q_pre_dg_dzh: [f64; 2],
    node1_rec: Node1FrameRec,
    p_recs: [PooledPSubRec; 2],
    strip_tapes: Vec<[StripStepTapeF64; 2]>,
    n2_rec: Node2FrameRec,
    s_cab: [f64; 2],
    mod_sum: [f64; 2],
    y_wet: [[f64; 2]; 4],
    mean_lr: [f64; 2],
    q_post_h_prev: [f64; 2],
    q_post_out: [f64; 2],
    q_post_g_clk: [f64; 2],
    q_post_dg_dzh: [f64; 2],
    tank_pre_s31: [f64; 2],
    tank_raw: [f64; 2],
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
) -> ([f64; 2], Option<ChunkFrameTape>) {
    let in_r_eff = if plan.single_input { in_l_t } else { in_r_t };
    let u_in_1x = [in_l_t, in_r_eff];

    // 1. Top-of-Frame Op-T read + Node 0 temporal return.
    let tops: [Option<OpTTopRead>; 4] = core::array::from_fn(|q| {
        op_t_fwd[q]
            .as_ref()
            .map(OpTQuadStepState::step_top_of_frame_read)
    });
    let mut cb_acc_lr = [0.0_f64; 2];
    let ret0 = model.temporal_route.node0_ret_lr;
    let has_n0_t = plan.op_t_gain != 0.0 || ret0[0] != 0.0 || ret0[1] != 0.0;
    if has_n0_t {
        for q in 0..plan.active_quads {
            if let Some(top) = tops[q].as_ref() {
                for k in 0..4 {
                    let v = top.cb_v_read[k];
                    let w = model.temporal_route.opt_to_lr[q * 4 + k];
                    cb_acc_lr[0] += v * w[0];
                    cb_acc_lr[1] += v * w[1];
                }
            }
        }
    }
    let cb_t = [
        (plan.op_t_gain + ret0[0]) * cb_acc_lr[0],
        (plan.op_t_gain + ret0[1]) * cb_acc_lr[1],
    ];
    let u_pre_q = [u_in_1x[0] + cb_t[0], u_in_1x[1] + cb_t[1]];

    // 2. Node 0 Pooled Q.
    let q_pre_h_prev = state.q_pre_held;
    let mut q_pre_out = u_pre_q;
    let mut q_pre_g_clk = [1.0_f64; 2];
    let mut q_pre_dg_dzh = [0.0_f64; 2];
    let u_node0 = if plan.q_node0_mix > 0.0 {
        for ch in 0..2 {
            let (yt, _, g_clk, dg) =
                plan.q_resolved
                    .step_forward_frame(t, u_pre_q[ch], &mut state.q_pre_held[ch]);
            q_pre_out[ch] = yt;
            q_pre_g_clk[ch] = g_clk;
            q_pre_dg_dzh[ch] = dg;
        }
        [
            u_pre_q[0] + plan.q_node0_mix * (q_pre_out[0] - u_pre_q[0]),
            u_pre_q[1] + plan.q_node0_mix * (q_pre_out[1] - u_pre_q[1]),
        ]
    } else {
        u_pre_q
    };

    // 3. Node 1 bridge exchange + HB31_LIVE upsample + Pooled P + Strips + HB31_LIVE downsample.
    let (node1_ret_core, node1_rec) = state.node1.exchange_host_frame(&plan.node1_params);
    let u_subs = if plan.m_core == 2 {
        state.hb31_up.step_stereo(u_node0)
    } else {
        [u_node0, [0.0; 2]]
    };

    let mut p_recs = [PooledPSubRec::default(); 2];
    let mut strip_tapes = if record {
        vec![[StripStepTapeF64::default(); 2]; plan.active_strips]
    } else {
        Vec::new()
    };

    let mut y_subs = [[0.0_f64; 2]; 2];
    let mut s1_cap = [[0.0_f64; 2]; 2];
    for sub in 0..plan.m_core {
        let (p_car, sub_inj, prec) = state.pooled_p.step_forward_sub(&plan.p_params, u_subs[sub]);
        p_recs[sub] = prec;
        let u_strip = [u_subs[sub][0] + sub_inj[0], u_subs[sub][1] + sub_inj[1]];
        for s in 0..plan.active_strips {
            let t_opt = if record {
                Some(&mut strip_tapes[s][sub])
            } else {
                None
            };
            let out = step_strip_forward_f64(
                &model.strips[s],
                cfg.g_strip[s],
                u_strip,
                p_car,
                node1_ret_core[sub],
                plan.f_s_core,
                plan.mono_4lane,
                &mut state.strips[s],
                t_opt,
            );
            y_subs[sub][0] += out.out_lr[0];
            y_subs[sub][1] += out.out_lr[1];
            if s == 0 && plan.node1_params.active {
                s1_cap[sub] = out.s1_mean_lr;
            }
        }
    }
    if plan.node1_params.active {
        state.node1.prev_s1_send = s1_cap;
    }

    let s_core = if plan.m_core == 2 {
        state
            .hb31_dn
            .step_stereo_with_table(y_subs[0], y_subs[1], plan.decim47_table)
    } else if plan.use_sharp3 {
        state.sharp3.step_stereo(y_subs[0], plan.sharp3_table)
    } else {
        y_subs[0]
    };

    // 4. Node 2 Step 1 (T_dense + L_modal + G_di) + Step 2 T_sparse_ER.
    let s1_params = Node2Step1Params {
        n_dense: plan.n_dense,
        t_dense_l: &model.t_dense_l,
        t_dense_r: &model.t_dense_r,
        n_modal: plan.n_modal,
        l_modal: &plan.l_modal,
        g_di_lr: model.g_di_lr,
        pdc_samples: plan.pdc_samples,
        mono_fast: plan.mono_4lane,
    };
    let (s_cab, er_acc, n2_rec) = step_node2_cab_and_er_forward(
        &mut state.node2,
        s_core,
        u_in_1x,
        &s1_params,
        &plan.er_taps,
        record,
    );

    // 5. Node 2 Step 2 T_sparse_Mod + Q_post_delta + tier_gain_trim + mono fold.
    let (mod_sum, y_wet, mean_lr) =
        step_op_t_bank_frame_fwd(op_t_fwd, &tops, plan.active_quads, s_cab[0], s_cab[1]);

    let q_post_h_prev = state.q_post_held;
    let mut q_post_out = s_cab;
    let mut q_post_g_clk = [1.0_f64; 2];
    let mut q_post_dg_dzh = [0.0_f64; 2];
    let q_delta = if plan.q_node2_mix > 0.0 {
        for ch in 0..2 {
            let (yt, _, g_clk, dg) =
                plan.q_resolved
                    .step_forward_frame(t, s_cab[ch], &mut state.q_post_held[ch]);
            q_post_out[ch] = yt;
            q_post_g_clk[ch] = g_clk;
            q_post_dg_dzh[ch] = dg;
        }
        [
            plan.q_node2_mix * (q_post_out[0] - s_cab[0]),
            plan.q_node2_mix * (q_post_out[1] - s_cab[1]),
        ]
    } else {
        [0.0; 2]
    };

    let tank_pre_l =
        cfg.tank_dry_mix * s_cab[0] + er_acc[0] + cfg.wet_scale * mod_sum[0] + q_delta[0];
    let tank_pre_r =
        cfg.tank_dry_mix * s_cab[1] + er_acc[1] + cfg.wet_scale * mod_sum[1] + q_delta[1];
    let tank_l = cfg.slot31_lr[0] * tank_pre_l;
    let tank_r = cfg.slot31_lr[1] * tank_pre_r;
    let folded = if plan.mono_out {
        let m = 0.5 * (tank_l + tank_r);
        [m, m]
    } else {
        [tank_l, tank_r]
    };
    let out_lr = [folded[0] * plan.eff_trim, folded[1] * plan.eff_trim];

    let tape = if record {
        Some(ChunkFrameTape {
            tops,
            cb_acc_lr,
            u_pre_q,
            q_pre_h_prev,
            q_pre_out,
            q_pre_g_clk,
            q_pre_dg_dzh,
            node1_rec,
            p_recs,
            strip_tapes,
            n2_rec: n2_rec.expect("recorded node2 frame"),
            s_cab,
            mod_sum,
            y_wet,
            mean_lr,
            q_post_h_prev,
            q_post_out,
            q_post_g_clk,
            q_post_dg_dzh,
            tank_pre_s31: [tank_pre_l, tank_pre_r],
            tank_raw: folded,
        })
    } else {
        None
    };
    (out_lr, tape)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn step_host_frame_reverse(
    t: usize,
    adj_out_lr: [f64; 2],
    model: &SonaV5ModelF64,
    cfg: &SonaV5EvalConfig,
    plan: &ResolvedEvalPlan,
    tape: &ChunkFrameTape,
    op_t_fwd: &[Option<OpTQuadStepState>; 4],
    op_t_rev: &mut [Option<OpTQuadReverseState>; 4],
    adj_state: &mut SonaV5EvalState,
    grads: &mut SonaV5EvalGrads,
) {
    // 1. Reverse tier_gain_trim + mono fold.
    grads.tier_gain_trim +=
        plan.polarity_sign * (adj_out_lr[0] * tape.tank_raw[0] + adj_out_lr[1] * tape.tank_raw[1]);
    let adj_folded = [adj_out_lr[0] * plan.eff_trim, adj_out_lr[1] * plan.eff_trim];
    let adj_tank_post = if plan.mono_out {
        let m = 0.5 * (adj_folded[0] + adj_folded[1]);
        [m, m]
    } else {
        adj_folded
    };
    grads.d_slot31_lr[0] += adj_tank_post[0] * tape.tank_pre_s31[0];
    grads.d_slot31_lr[1] += adj_tank_post[1] * tape.tank_pre_s31[1];
    let adj_tank = [
        adj_tank_post[0] * cfg.slot31_lr[0],
        adj_tank_post[1] * cfg.slot31_lr[1],
    ];

    grads.d_tank_dry_mix += adj_tank[0] * tape.s_cab[0] + adj_tank[1] * tape.s_cab[1];
    grads.d_wet_scale += adj_tank[0] * tape.mod_sum[0] + adj_tank[1] * tape.mod_sum[1];

    let mut adj_s_cab = [
        adj_tank[0] * cfg.tank_dry_mix,
        adj_tank[1] * cfg.tank_dry_mix,
    ];
    let adj_er_acc = adj_tank;

    // 2. Reverse Node 2 Q_post_delta.
    if plan.q_node2_mix > 0.0 {
        for ch in 0..2 {
            let at = adj_tank[ch];
            if plan.q_node2_open {
                grads.d_q_node2_mix += at * (tape.q_post_out[ch] - tape.s_cab[ch]);
            }
            adj_s_cab[ch] += -at * plan.q_node2_mix;
            let dy_q = at * plan.q_node2_mix;
            let mut qg = OpNPreGrads::default();
            let g_in = plan.q_resolved.step_reverse_frame(
                OpNPreFrameSample {
                    dy: dy_q,
                    xt: tape.s_cab[ch],
                    ht: tape.q_post_out[ch],
                    h_prev: tape.q_post_h_prev[ch],
                    g_clk: tape.q_post_g_clk[ch],
                    dg_dzh: tape.q_post_dg_dzh[ch],
                },
                &mut adj_state.q_post_held[ch],
                &mut qg,
            );
            adj_s_cab[ch] += g_in;
            grads.d_pooled_q.accumulate(qg);
            if plan.q_zoh_rate_open {
                grads.d_q_zoh_rate_hz += qg.d_zoh_hold_depth * (-1.0 / 48_000.0);
            }
        }
    }

    // 3. Reverse Node 2 Step 2 T_sparse_Mod (Op-T bank).
    let (d_scab_opt, d_vr_end, d_rwf) = step_op_t_bank_frame_rev(
        op_t_rev,
        &OpTBankFrameRevIn {
            fwd: op_t_fwd,
            active_q: plan.active_quads,
            t,
            x_l: tape.s_cab[0],
            x_r: tape.s_cab[1],
            y_wet_t: tape.y_wet,
            mean_t: tape.mean_lr,
            d_out_l: adj_tank[0] * cfg.wet_scale,
            d_out_r: adj_tank[1] * cfg.wet_scale,
        },
    );
    adj_s_cab[0] += d_scab_opt[0];
    adj_s_cab[1] += d_scab_opt[1];

    // 4. Reverse Node 2 Step 1 (T_dense + L_modal + G_di) + Step 2 T_sparse_ER.
    let s1_params = Node2Step1Params {
        n_dense: plan.n_dense,
        t_dense_l: &model.t_dense_l,
        t_dense_r: &model.t_dense_r,
        n_modal: plan.n_modal,
        l_modal: &plan.l_modal,
        g_di_lr: model.g_di_lr,
        pdc_samples: plan.pdc_samples,
        mono_fast: plan.mono_4lane,
    };
    let (adj_s_core, _adj_u_1x) = {
        let mut gm = Node2StepGradsMut {
            g_di_lr: &mut grads.g_di_lr,
            t_dense_l: &mut grads.t_dense_l,
            t_dense_r: &mut grads.t_dense_r,
            l_modal: &mut grads.l_modal,
            t_sparse_er: &mut grads.t_sparse_er,
        };
        step_node2_cab_and_er_reverse(
            &mut adj_state.node2,
            &tape.n2_rec,
            adj_s_cab,
            adj_er_acc,
            &s1_params,
            &plan.er_taps,
            &mut gm,
        )
    };

    // 5. Reverse DECIM47_LIVE/SHARP3 downsample -> Strips -> Pooled P -> HB31_LIVE upsample + Node 1 bridge.
    let adj_y_subs = if plan.m_core == 2 {
        let (a0, a1) = Hb31DownStateF64::step_stereo_adj_with_table(
            &mut adj_state.hb31_dn,
            adj_s_core,
            plan.decim47_table,
        );
        [a0, a1]
    } else if plan.use_sharp3 {
        let a0 =
            Sharp3StateF64::step_stereo_adj(&mut adj_state.sharp3, adj_s_core, plan.sharp3_table);
        [a0, [0.0; 2]]
    } else {
        [adj_s_core, [0.0; 2]]
    };

    let adj_s1_cap = if plan.node1_params.active {
        core::mem::take(&mut adj_state.node1.prev_s1_send)
    } else {
        [[0.0; 2]; 2]
    };
    let mut adj_u_subs = [[0.0_f64; 2]; 2];
    let mut adj_node1_ret_core = [[0.0_f64; 2]; 2];

    for sub in (0..plan.m_core).rev() {
        let mut adj_p_car = [[0.0_f64; 4]; 2];
        let mut adj_u_strip = [0.0_f64; 2];
        for s in (0..plan.active_strips).rev() {
            let a_s1 = if s == 0 && plan.node1_params.active {
                adj_s1_cap[sub]
            } else {
                [0.0; 2]
            };
            let (au, ap, an1) = step_strip_reverse_f64(
                &model.strips[s],
                cfg.g_strip[s],
                &tape.strip_tapes[s][sub],
                adj_y_subs[sub],
                a_s1,
                plan.f_s_core,
                plan.mono_4lane,
                &mut adj_state.strips[s],
                &mut grads.strips[s],
            );
            adj_u_strip[0] += au[0];
            adj_u_strip[1] += au[1];
            for ch in 0..2 {
                adj_node1_ret_core[sub][ch] += an1[ch];
                for l in 0..4 {
                    adj_p_car[ch][l] += ap[ch][l];
                }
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

    if plan.node1_params.active {
        let mut n1_grads = Node1BridgeGradsMut {
            d_send_lr: &mut grads.d_node1_send_lr,
            d_ret_lr: &mut grads.d_node1_ret_lr,
            d_fb_gain: &mut grads.d_node1_fb_gain,
            d_tau_fb_48k: &mut grads.d_node1_tau_fb_48k,
        };
        adj_state.node1.prev_s1_send = Node1BridgeStateF64::exchange_host_frame_adj(
            &mut adj_state.node1,
            &plan.node1_params,
            &tape.node1_rec,
            adj_node1_ret_core,
            &mut n1_grads,
        );
    }

    let adj_u_node0 = if plan.m_core == 2 {
        Hb31UpStateF64::step_stereo_adj(&mut adj_state.hb31_up.hist, adj_u_subs[0], adj_u_subs[1])
    } else {
        adj_u_subs[0]
    };

    // 6. Reverse Node 0 Pooled Q.
    let mut adj_u_pre_q = adj_u_node0;
    if plan.q_node0_mix > 0.0 {
        for ch in 0..2 {
            let au = adj_u_node0[ch];
            if plan.q_node0_open {
                grads.d_q_node0_mix += au * (tape.q_pre_out[ch] - tape.u_pre_q[ch]);
            }
            let dy_q = au * plan.q_node0_mix;
            let mut qg = OpNPreGrads::default();
            let g_in = plan.q_resolved.step_reverse_frame(
                OpNPreFrameSample {
                    dy: dy_q,
                    xt: tape.u_pre_q[ch],
                    ht: tape.q_pre_out[ch],
                    h_prev: tape.q_pre_h_prev[ch],
                    g_clk: tape.q_pre_g_clk[ch],
                    dg_dzh: tape.q_pre_dg_dzh[ch],
                },
                &mut adj_state.q_pre_held[ch],
                &mut qg,
            );
            adj_u_pre_q[ch] = au * (1.0 - plan.q_node0_mix) + g_in;
            grads.d_pooled_q.accumulate(qg);
            if plan.q_zoh_rate_open {
                grads.d_q_zoh_rate_hz += qg.d_zoh_hold_depth * (-1.0 / 48_000.0);
            }
        }
    }

    // 7. Reverse Node 0 temporal return + Op-T top-of-frame reads.
    let mut d_cb_vr = [[0.0_f64; 4]; 4];
    let ret0 = model.temporal_route.node0_ret_lr;
    let has_n0_t = plan.op_t_gain != 0.0 || ret0[0] != 0.0 || ret0[1] != 0.0;
    if has_n0_t {
        if plan.op_t_gain_open {
            grads.d_op_t_gain +=
                adj_u_pre_q[0] * tape.cb_acc_lr[0] + adj_u_pre_q[1] * tape.cb_acc_lr[1];
        }
        grads.d_node0_ret_lr[0] += adj_u_pre_q[0] * tape.cb_acc_lr[0];
        grads.d_node0_ret_lr[1] += adj_u_pre_q[1] * tape.cb_acc_lr[1];
        let a_acc = [
            adj_u_pre_q[0] * (plan.op_t_gain + ret0[0]),
            adj_u_pre_q[1] * (plan.op_t_gain + ret0[1]),
        ];
        for q in 0..plan.active_quads {
            if let Some(top) = tape.tops[q].as_ref() {
                for k in 0..4 {
                    let idx = q * 4 + k;
                    let w = model.temporal_route.opt_to_lr[idx];
                    grads.d_opt_to_lr[idx][0] += a_acc[0] * top.cb_v_read[k];
                    grads.d_opt_to_lr[idx][1] += a_acc[1] * top.cb_v_read[k];
                    d_cb_vr[q][k] += a_acc[0] * w[0] + a_acc[1] * w[1];
                }
            }
        }
    }

    for q in 0..plan.active_quads {
        if let (Some(fw), Some(rv)) = (op_t_fwd[q].as_ref(), op_t_rev[q].as_mut()) {
            rv.reverse_top_of_frame_read(fw, t, [d_vr_end[q], d_cb_vr[q]], d_rwf[q]);
        }
    }
}
