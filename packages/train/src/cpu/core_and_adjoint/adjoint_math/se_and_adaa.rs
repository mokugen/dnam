//! `SONA v4.0` Stage-3 (`g_pre -> AlgADAA1(4096) + odd WF -> SE-Bus -> lin_mix -> GLU -> out_gain`)
//! forward terms, `SE-Bus` `b_all` staging fallback (`lin_mix != 0 || |out_gain| < 1e-5`), and
//! straight-through `[-4096.0, 4096.0]` endpoint clamp mask matching `tools/sona-shaders`'s
//! `adjoint_core/se_and_adaa.rs` (`ref[dsp.op-n.polyadaa.clamp]`, `ref[dsp.op-n.polyadaa.rail-crossing]`).

use dnam_kernels::{
    CoreQuadV4ParamsStereo4, G_PRE_E_MAX, GpuVec4, KernelVec4, MAX_GLU_MIX, MAX_OUT_GAIN,
    SE_BUS_ABS_MAX, canonicalize_zero_f32_bits, eval_alg_adaa1_backward_f32, eval_alg_adaa1_f32,
    scalar_rcp_ge1_nr2_f32, scalar_rcp_pos_nr2_f32,
};

use super::adaa_derivs::eval_c2_wf_odd_with_derivs;
use super::{
    LaneForwardFrame, QuadLaneParams, ReverseStepContext, clamp_nonneg_safe, clamp_range_safe,
    flush_zero, is_finite_f32,
};
use crate::gpu::abi::{CORE_INPUT_VEC4_STRIDE, FEATURE_VEC4_STRIDE};

const G_PRE_V_ABS_MAX: f32 = 1.0e3;
const MAX_NONNEG_MOD_SCALE: f32 = 1.0e12;
const FAST_OUT_GAIN_MIN_ABS: f32 = 1.0e-5;
const SE_RCP_FLOOR: f32 = 1.0e-30;

const _: () = assert!(G_PRE_V_ABS_MAX * G_PRE_V_ABS_MAX == G_PRE_E_MAX);

#[derive(Copy, Clone, Default)]
pub(crate) struct GPreTerms {
    pub g_pre: f32,
    pub e: f32,
    pub de: f32,
    pub inv_den: f32,
    pub v_abs: f32,
    pub v_clean: f32,
}

#[inline(always)]
pub(super) fn eval_g_pre_terms_f32(v_eff: f32, lp: &QuadLaneParams) -> GPreTerms {
    let v_clean = flush_zero(v_eff);
    let v_abs = v_clean.abs().min(G_PRE_V_ABS_MAX);
    let e = (v_abs * v_abs).min(G_PRE_E_MAX);
    let de = (lp.d_pre * e).min(MAX_NONNEG_MOD_SCALE);
    let inv_den = if de <= 0.0 {
        1.0
    } else {
        scalar_rcp_ge1_nr2_f32(1.0 + de)
    };
    let g_pre = if de <= 0.0 {
        lp.g0
    } else {
        let lo = lp.g0.min(lp.g_inf);
        let hi = lp.g0.max(lp.g_inf);
        clamp_range_safe((lp.g0 + lp.g_inf * de) * inv_den, lo, hi)
    };
    GPreTerms {
        g_pre,
        e,
        de,
        inv_den,
        v_abs,
        v_clean,
    }
}

#[inline(always)]
pub(super) fn eval_alg_adaa1_scalar_pair(r_prev_safe: f32, r_curr_safe: f32) -> (f32, f32) {
    let (odd, even, _) = eval_alg_adaa1_f32(r_prev_safe, r_curr_safe);
    (odd, even)
}

#[inline(always)]
fn rcp_pos_f32(x: f32) -> f32 {
    scalar_rcp_pos_nr2_f32(x.max(SE_RCP_FLOOR))
}

#[inline(always)]
pub(super) fn eval_se_bus_gains_4(
    v_eff: [f32; 4],
    se_w_sq: [f32; 4],
    se_d_bus: [f32; 4],
) -> ([f32; 4], f32, u32, u32, u32) {
    let mut w_c = [0.0_f32; 4];
    let mut d_c = [0.0_f32; 4];
    let mut w_open_mask = 0_u32;
    let mut d_open_mask = 0_u32;
    let mut p_bus = 0.0_f32;
    for j in 0..4 {
        w_c[j] = clamp_nonneg_safe(se_w_sq[j], MAX_NONNEG_MOD_SCALE);
        d_c[j] = clamp_nonneg_safe(se_d_bus[j], MAX_NONNEG_MOD_SCALE);
        if is_finite_f32(se_w_sq[j]) && se_w_sq[j] >= 0.0 && se_w_sq[j] < MAX_NONNEG_MOD_SCALE {
            w_open_mask |= 1_u32 << j;
        }
        if is_finite_f32(se_d_bus[j]) && se_d_bus[j] >= 0.0 && se_d_bus[j] < MAX_NONNEG_MOD_SCALE {
            d_open_mask |= 1_u32 << j;
        }
        let va = clamp_nonneg_safe(flush_zero(v_eff[j]).abs(), SE_BUS_ABS_MAX);
        p_bus += w_c[j] * va;
    }

    let mut bt = [0.0_f32; 4];
    let mut bt_open_mask = 0_u32;
    for j in 0..4 {
        let raw = d_c[j] * p_bus;
        if raw < MAX_NONNEG_MOD_SCALE {
            bt_open_mask |= 1_u32 << j;
        }
        bt[j] = if raw <= 0.0 {
            0.0
        } else if raw < MAX_NONNEG_MOD_SCALE {
            raw
        } else {
            MAX_NONNEG_MOD_SCALE
        };
    }

    let mut g_se = [1.0_f32; 4];
    for j in 0..4 {
        g_se[j] = if bt[j] <= 0.0 {
            1.0
        } else {
            clamp_range_safe(scalar_rcp_ge1_nr2_f32(1.0 + bt[j]), 0.0, 1.0)
        };
    }
    (g_se, p_bus, bt_open_mask, w_open_mask, d_open_mask)
}

#[inline]
pub(crate) fn needs_b_staging(params: &CoreQuadV4ParamsStereo4<GpuVec4>) -> bool {
    let lm = params.lin_mix.to_array();
    let og = params.out_gain.to_array();
    for j in 0..4 {
        if clamp_range_safe(lm[j], 0.0, 1.0) != 0.0 {
            return true;
        }
        if clamp_range_safe(og[j], -MAX_OUT_GAIN, MAX_OUT_GAIN).abs() < FAST_OUT_GAIN_MIN_ABS {
            return true;
        }
    }
    false
}

#[inline(always)]
pub(super) fn is_glu_zero(params: &CoreQuadV4ParamsStereo4<GpuVec4>) -> bool {
    let gm = params.glu_mix.to_array();
    gm.iter()
        .all(|&v| clamp_range_safe(v, -MAX_GLU_MIX, MAX_GLU_MIX) == 0.0)
}

#[derive(Copy, Clone, Default)]
pub(super) struct ChannelStage3Out {
    pub adj_odd_wf: f32,
    pub adj_even: f32,
    pub adj_g_pre_tone_lin: f32,
    pub adj_veff_se: f32,
    pub grad_se_w_sq: f32,
    pub grad_se_d_bus: f32,
    pub grad_lin_mix: f32,
    pub grad_glu_mix: f32,
    pub grad_out_gain: f32,
}

#[derive(Copy, Clone)]
pub(super) struct QuadSeGluWeights {
    pub w_arr: [f32; 4],
    pub d_arr: [f32; 4],
    pub lin_arr: [f32; 4],
    pub glu_arr: [f32; 4],
    pub og_arr: [f32; 4],
    pub glu_zero: bool,
}

impl QuadSeGluWeights {
    #[inline]
    pub(super) fn from_params(params: &CoreQuadV4ParamsStereo4<GpuVec4>) -> Self {
        Self {
            w_arr: params.se_w_sq.to_array(),
            d_arr: params.se_d_bus.to_array(),
            lin_arr: params.lin_mix.to_array(),
            glu_arr: params.glu_mix.to_array(),
            og_arr: params.out_gain.to_array(),
            glu_zero: is_glu_zero(params),
        }
    }
}

#[derive(Copy, Clone)]
pub(super) struct QuadSeGluFrame {
    pub ve_4: [f32; 4],
    pub o_arr: [f32; 4],
    pub e_arr: [f32; 4],
    pub dlo_arr: [f32; 4],
    pub dle_arr: [f32; 4],
    pub a_odd_wf_4: Option<[f32; 4]>,
}

#[derive(Copy, Clone)]
pub(super) struct LaneSeGluInputs<'a> {
    pub c: usize,
    pub ve_c: f32,
    pub dlo_c: f32,
    pub dle_c: f32,
    pub lp: &'a QuadLaneParams,
    pub a_odd_wf_c: f32,
    pub a_even_c: f32,
    pub g_pre_c: f32,
    pub tone_c: f32,
    pub glu_zero: bool,
}

#[derive(Copy, Clone, Default)]
pub(super) struct QuadChannelSeGluPre {
    pub g_se: [f32; 4],
    pub p_bus: f32,
    pub bt_open_mask: u32,
    pub w_open_mask: u32,
    pub d_open_mask: u32,
    pub w_arr: [f32; 4],
    pub b: [f32; 4],
    pub adj_inner: [f32; 4],
    pub adj_glu_term: [f32; 4],
    pub dl_gse: [f32; 4],
    pub sum_dg_dpbus: f32,
}

impl QuadChannelSeGluPre {
    #[inline]
    pub(super) fn compute(frame: &QuadSeGluFrame, weights: &QuadSeGluWeights) -> Self {
        let (g_se, p_bus, bt_open_mask, w_open_mask, d_open_mask) =
            eval_se_bus_gains_4(frame.ve_4, weights.w_arr, weights.d_arr);
        let mut b = [0.0_f32; 4];
        if let Some(a_4) = frame.a_odd_wf_4 {
            for j in 0..4 {
                b[j] = g_se[j] * a_4[j];
            }
        } else {
            for j in 0..4 {
                let og = clamp_range_safe(weights.og_arr[j], -MAX_OUT_GAIN, MAX_OUT_GAIN);
                let inv_og = rcp_pos_f32(og.abs());
                let signed_inv = if og < 0.0 { -inv_og } else { inv_og };
                b[j] = frame.o_arr[j] * signed_inv;
            }
        }

        let mut adj_inner = [0.0_f32; 4];
        let mut adj_glu_term = [0.0_f32; 4];
        for j in 0..4 {
            let og_j = clamp_range_safe(weights.og_arr[j], -MAX_OUT_GAIN, MAX_OUT_GAIN);
            let one_m_lin_j = 1.0 - clamp_range_safe(weights.lin_arr[j], 0.0, 1.0);
            let gm_j = clamp_range_safe(weights.glu_arr[j], -MAX_GLU_MIX, MAX_GLU_MIX);
            adj_inner[j] = frame.dle_arr[j] * og_j * one_m_lin_j;
            adj_glu_term[j] = adj_inner[j] * gm_j;
        }

        let mut dl_gse = [0.0_f32; 4];
        let mut sum_dg_dpbus = 0.0_f32;
        for j in 0..4 {
            let j_prev = (j + 3) & 3;
            let glu_cross = if weights.glu_zero {
                0.0
            } else {
                adj_glu_term[j_prev] * b[j_prev] * b[j]
            };
            let dl_gse_j =
                (frame.dlo_arr[j] * frame.o_arr[j] + frame.dle_arr[j] * frame.e_arr[j] + glu_cross)
                    * rcp_pos_f32(g_se[j]);
            dl_gse[j] = dl_gse_j;
            if (bt_open_mask & (1_u32 << j)) != 0 {
                let d_j = clamp_nonneg_safe(weights.d_arr[j], MAX_NONNEG_MOD_SCALE);
                sum_dg_dpbus += dl_gse_j * (-g_se[j] * g_se[j] * d_j);
            }
        }

        Self {
            g_se,
            p_bus,
            bt_open_mask,
            w_open_mask,
            d_open_mask,
            w_arr: weights.w_arr,
            b,
            adj_inner,
            adj_glu_term,
            dl_gse,
            sum_dg_dpbus,
        }
    }

    #[inline]
    pub(super) fn lane_out(&self, inp: &LaneSeGluInputs<'_>) -> ChannelStage3Out {
        let c = inp.c;
        let lp = inp.lp;
        let ve_clean = flush_zero(inp.ve_c);
        let va_c = clamp_nonneg_safe(ve_clean.abs(), SE_BUS_ABS_MAX);
        let grad_se_w_sq = if (self.w_open_mask & (1_u32 << c)) != 0 {
            self.sum_dg_dpbus * va_c
        } else {
            0.0
        };
        let grad_se_d_bus =
            if (self.d_open_mask & (1_u32 << c)) != 0 && (self.bt_open_mask & (1_u32 << c)) != 0 {
                self.dl_gse[c] * (-self.g_se[c] * self.g_se[c] * self.p_bus)
            } else {
                0.0
            };
        let v_abs_open = is_finite_f32(ve_clean) && ve_clean.abs() < SE_BUS_ABS_MAX;
        let sign_v = if ve_clean > 0.0 {
            1.0
        } else if ve_clean < 0.0 {
            -1.0
        } else {
            0.0
        };
        let w_sq_c = clamp_nonneg_safe(self.w_arr[c], MAX_NONNEG_MOD_SCALE);
        let adj_veff_se = if v_abs_open {
            self.sum_dg_dpbus * w_sq_c * sign_v
        } else {
            0.0
        };

        let c_next = (c + 1) & 3;
        let c_prev = (c + 3) & 3;
        let b_c = self.g_se[c] * inp.a_odd_wf_c;
        let adj_b_c = if inp.glu_zero {
            0.0
        } else {
            self.adj_glu_term[c] * self.b[c_next] + self.adj_glu_term[c_prev] * self.b[c_prev]
        };
        let adj_o_pre_c = inp.dlo_c * lp.out_gain * self.g_se[c];
        let adj_odd_wf = adj_o_pre_c * (1.0 - lp.lin_mix) + adj_b_c * self.g_se[c];
        let adj_even = self.adj_inner[c] * self.g_se[c];
        let adj_g_pre_tone_lin = adj_o_pre_c * lp.lin_mix;

        let gp_tone = inp.g_pre_c * inp.tone_c;
        let o_pre_c = (1.0 - lp.lin_mix) * inp.a_odd_wf_c + lp.lin_mix * gp_tone;
        let inner_c = self.g_se[c] * inp.a_even_c
            + if inp.glu_zero {
                0.0
            } else {
                lp.glu_mix * (b_c * self.b[c_next])
            };

        let grad_out_gain = if lp.out_open {
            inp.dlo_c * self.g_se[c] * o_pre_c + inp.dle_c * (1.0 - lp.lin_mix) * inner_c
        } else {
            0.0
        };
        let grad_lin_mix = if lp.lin_open {
            adj_o_pre_c * (gp_tone - inp.a_odd_wf_c) - inp.dle_c * lp.out_gain * inner_c
        } else {
            0.0
        };
        let grad_glu_mix = if lp.glu_open {
            self.adj_inner[c] * (b_c * self.b[c_next])
        } else {
            0.0
        };

        ChannelStage3Out {
            adj_odd_wf,
            adj_even,
            adj_g_pre_tone_lin,
            adj_veff_se,
            grad_se_w_sq,
            grad_se_d_bus,
            grad_lin_mix,
            grad_glu_mix,
            grad_out_gain,
        }
    }
}

#[inline]
fn eval_channel_se_glu_out_pullback(
    frame: &QuadSeGluFrame,
    weights: &QuadSeGluWeights,
    b_staged_arr: Option<[f32; 4]>,
    lane_inp: &LaneSeGluInputs<'_>,
) -> ChannelStage3Out {
    let mut pre = QuadChannelSeGluPre::compute(frame, weights);
    if let Some(b_arr) = b_staged_arr {
        pre.b = b_arr;
    }
    pre.lane_out(lane_inp)
}

#[inline(always)]
pub(super) fn eval_g_pre_grads_and_dv(
    gp: &GPreTerms,
    lp: &QuadLaneParams,
    adj_g_pre: f32,
) -> (f32, f32, f32, f32) {
    let de_open = (lp.d_pre * gp.e) < MAX_NONNEG_MOD_SCALE;
    let dg_dg0 = if lp.g0_open {
        if gp.de <= 0.0 { 1.0 } else { gp.inv_den }
    } else {
        0.0
    };
    let dg_dg_inf = if lp.g_inf_open && gp.de > 0.0 {
        gp.de * gp.inv_den
    } else {
        0.0
    };
    let dg_dde = (lp.g_inf - lp.g0) * gp.inv_den * gp.inv_den;
    let dg_dd_pre = if lp.d_pre_open && de_open {
        dg_dde * gp.e
    } else {
        0.0
    };
    let dg_dv_eff = if gp.de > 0.0 && de_open && gp.v_abs < G_PRE_V_ABS_MAX && gp.e < G_PRE_E_MAX {
        dg_dde * lp.d_pre * (2.0 * gp.v_clean)
    } else {
        0.0
    };
    (
        adj_g_pre * dg_dg0,
        adj_g_pre * dg_dg_inf,
        adj_g_pre * dg_dd_pre,
        adj_g_pre * dg_dv_eff,
    )
}

#[derive(Copy, Clone)]
pub(super) struct SeAndNonlinPullback {
    pub adj_r_prev_l: f32,
    pub adj_r_prev_r: f32,
    pub adj_veff_total_l: f32,
    pub adj_veff_total_r: f32,
    pub adj_tone_from_stage3_l: f32,
    pub adj_tone_from_stage3_r: f32,
    pub grad_g0: f32,
    pub grad_g_inf: f32,
    pub grad_d_pre: f32,
    pub grad_se_w_sq: f32,
    pub grad_se_d_bus: f32,
    pub grad_adaa_drive: f32,
    pub grad_lru_bias_drive: f32,
    pub grad_lin_mix: f32,
    pub grad_wf_mix: f32,
    pub grad_glu_mix: f32,
    pub grad_out_gain: f32,
}

/// Evaluates Stage-3 pullback across one frame, returning `adj_r_prev` (pre-carry) and parameter
/// gradients. Caller sums `adj_r_curr + carry_adj_r_next` and applies `r_curr_open` mask!
pub(super) fn eval_se_and_adaa_frame_pullback(
    ctx: &ReverseStepContext<'_>,
    fwd: &LaneForwardFrame,
    b_staged: Option<([f32; 4], [f32; 4])>,
    frame: usize,
    adj_r_next: (f32, f32),
) -> SeAndNonlinPullback {
    let c = ctx.c;
    let params = ctx.params;
    let lp = ctx.lp;
    let weights = QuadSeGluWeights::from_params(params);
    let b_staged_l = b_staged.map(|b| b.0);
    let b_staged_r = b_staged.map(|b| b.1);
    let one_minus_wf = 1.0 - lp.wf_mix;

    let (odd_l, even_l) = eval_alg_adaa1_scalar_pair(fwd.r_prev_l, fwd.r_curr_l);
    let (odd_r, even_r) = eval_alg_adaa1_scalar_pair(fwd.r_prev_r, fwd.r_curr_r);
    let wf_l = eval_c2_wf_odd_with_derivs(fwd.r_prev_l, fwd.r_curr_l, ctx.tiny_eps);
    let wf_r = eval_c2_wf_odd_with_derivs(fwd.r_prev_r, fwd.r_curr_r, ctx.tiny_eps);
    let a_odd_wf_l = one_minus_wf * odd_l + lp.wf_mix * wf_l.wf_odd;
    let a_odd_wf_r = one_minus_wf * odd_r + lp.wf_mix * wf_r.wf_odd;

    let feat_base = (ctx.q_global * ctx.num_frames + frame) * FEATURE_VEC4_STRIDE;
    let dl_ve_l = ctx.d_loss_d_features[feat_base];
    let dl_ve_r = ctx.d_loss_d_features[feat_base + 1];
    let dl_o_l = ctx.d_loss_d_features[feat_base + 2];
    let dl_o_r = ctx.d_loss_d_features[feat_base + 3];
    let dl_e_l = ctx.d_loss_d_features[feat_base + 4];
    let dl_e_r = ctx.d_loss_d_features[feat_base + 5];

    let ve_l = ctx.feature_outputs[feat_base];
    let ve_r = ctx.feature_outputs[feat_base + 1];
    let o_l = ctx.feature_outputs[feat_base + 2];
    let o_r = ctx.feature_outputs[feat_base + 3];
    let e_l = ctx.feature_outputs[feat_base + 4];
    let e_r = ctx.feature_outputs[feat_base + 5];

    let frame_l = QuadSeGluFrame {
        ve_4: ve_l,
        o_arr: o_l,
        e_arr: e_l,
        dlo_arr: dl_o_l,
        dle_arr: dl_e_l,
        a_odd_wf_4: None,
    };
    let frame_r = QuadSeGluFrame {
        ve_4: ve_r,
        o_arr: o_r,
        e_arr: e_r,
        dlo_arr: dl_o_r,
        dle_arr: dl_e_r,
        a_odd_wf_4: None,
    };
    let st3_l = eval_channel_se_glu_out_pullback(
        &frame_l,
        &weights,
        b_staged_l,
        &LaneSeGluInputs {
            c,
            ve_c: ve_l[c],
            dlo_c: dl_o_l[c],
            dle_c: dl_e_l[c],
            lp,
            a_odd_wf_c: a_odd_wf_l,
            a_even_c: even_l,
            g_pre_c: fwd.g_pre_l.g_pre,
            tone_c: fwd.tone_l,
            glu_zero: weights.glu_zero,
        },
    );
    let st3_r = eval_channel_se_glu_out_pullback(
        &frame_r,
        &weights,
        b_staged_r,
        &LaneSeGluInputs {
            c,
            ve_c: ve_r[c],
            dlo_c: dl_o_r[c],
            dle_c: dl_e_r[c],
            lp,
            a_odd_wf_c: a_odd_wf_r,
            a_even_c: even_r,
            g_pre_c: fwd.g_pre_r.g_pre,
            tone_c: fwd.tone_r,
            glu_zero: weights.glu_zero,
        },
    );

    let dl = eval_alg_adaa1_backward_f32(fwd.r_prev_l, fwd.r_curr_l);
    let dr = eval_alg_adaa1_backward_f32(fwd.r_prev_r, fwd.r_curr_r);

    let adj_r_curr_l = (one_minus_wf * dl.d_odd_dr_curr + lp.wf_mix * wf_l.d_wf_db)
        * st3_l.adj_odd_wf
        + dl.d_even_dr_curr * st3_l.adj_even;
    let adj_r_prev_l = (one_minus_wf * dl.d_odd_dr_prev + lp.wf_mix * wf_l.d_wf_da)
        * st3_l.adj_odd_wf
        + dl.d_even_dr_prev * st3_l.adj_even;

    let adj_r_curr_r = (one_minus_wf * dr.d_odd_dr_curr + lp.wf_mix * wf_r.d_wf_db)
        * st3_r.adj_odd_wf
        + dr.d_even_dr_curr * st3_r.adj_even;
    let adj_r_prev_r = (one_minus_wf * dr.d_odd_dr_prev + lp.wf_mix * wf_r.d_wf_da)
        * st3_r.adj_odd_wf
        + dr.d_even_dr_prev * st3_r.adj_even;

    let grad_wf_mix = if lp.wf_open {
        st3_l.adj_odd_wf * (wf_l.wf_odd - odd_l) + st3_r.adj_odd_wf * (wf_r.wf_odd - odd_r)
    } else {
        0.0
    };

    let adj_r_l = if fwd.r_curr_open_l {
        adj_r_curr_l + adj_r_next.0
    } else {
        0.0
    };
    let adj_r_r = if fwd.r_curr_open_r {
        adj_r_curr_r + adj_r_next.1
    } else {
        0.0
    };

    let adj_g_pre_l = adj_r_l * lp.adaa_drive * fwd.tone_l + st3_l.adj_g_pre_tone_lin * fwd.tone_l;
    let adj_g_pre_r = adj_r_r * lp.adaa_drive * fwd.tone_r + st3_r.adj_g_pre_tone_lin * fwd.tone_r;
    let (gg0_l, gginf_l, gdpre_l, gdve_l) = eval_g_pre_grads_and_dv(&fwd.g_pre_l, lp, adj_g_pre_l);
    let (gg0_r, gginf_r, gdpre_r, gdve_r) = eval_g_pre_grads_and_dv(&fwd.g_pre_r, lp, adj_g_pre_r);

    let adj_tone_from_stage3_l =
        adj_r_l * lp.adaa_drive * fwd.g_pre_l.g_pre + st3_l.adj_g_pre_tone_lin * fwd.g_pre_l.g_pre;
    let adj_tone_from_stage3_r =
        adj_r_r * lp.adaa_drive * fwd.g_pre_r.g_pre + st3_r.adj_g_pre_tone_lin * fwd.g_pre_r.g_pre;

    let adj_veff_total_l = dl_ve_l[c] + st3_l.adj_veff_se + adj_r_l * lp.lru_bias_drive + gdve_l;
    let adj_veff_total_r = dl_ve_r[c] + st3_r.adj_veff_se + adj_r_r * lp.lru_bias_drive + gdve_r;

    let grad_adaa_drive = if lp.adaa_drive_open {
        adj_r_l * fwd.g_pre_l.g_pre * fwd.tone_l + adj_r_r * fwd.g_pre_r.g_pre * fwd.tone_r
    } else {
        0.0
    };
    let grad_lru_bias_drive = if lp.lru_bias_drive_open {
        adj_r_l * fwd.v_eff_l + adj_r_r * fwd.v_eff_r
    } else {
        0.0
    };

    let _ = (canonicalize_zero_f32_bits, CORE_INPUT_VEC4_STRIDE);
    SeAndNonlinPullback {
        adj_r_prev_l,
        adj_r_prev_r,
        adj_veff_total_l,
        adj_veff_total_r,
        adj_tone_from_stage3_l,
        adj_tone_from_stage3_r,
        grad_g0: gg0_l + gg0_r,
        grad_g_inf: gginf_l + gginf_r,
        grad_d_pre: gdpre_l + gdpre_r,
        grad_se_w_sq: st3_l.grad_se_w_sq + st3_r.grad_se_w_sq,
        grad_se_d_bus: st3_l.grad_se_d_bus + st3_r.grad_se_d_bus,
        grad_adaa_drive,
        grad_lru_bias_drive,
        grad_lin_mix: st3_l.grad_lin_mix + st3_r.grad_lin_mix,
        grad_wf_mix,
        grad_glu_mix: st3_l.grad_glu_mix + st3_r.grad_glu_mix,
        grad_out_gain: st3_l.grad_out_gain + st3_r.grad_out_gain,
    }
}

#[cfg(test)]
mod tests {
    use dnam_kernels::{
        MAX_ALG_R, SOFT_RECT_EPS, SonaParaLruDuhemCoeffs4, SonaToneFolded3, SonaToneFoldedBlock0,
        SonaToneWeights4, TINY_CROSSING_EPS, TptSvfCoeffs4, prewarp_tan_pi_f_over_fs_f32,
    };

    use super::*;
    use crate::cpu::core_and_adjoint::{run_adjoint_scan_cpu, run_fused_core_scan_cpu};
    use crate::gpu::abi::{AdjointScanUniforms, FusedScanUniforms, quad_param_slots};
    use crate::runner::types::{AdjointScanInput, FusedCoreScanInput, pack_core_quad_params};

    #[test]
    fn test_se_bus_b_staging_tiny_out_gain_and_clamp_mask_fd() {
        let g = GpuVec4::splat(prewarp_tan_pi_f_over_fs_f32(0.10));
        let k = GpuVec4::splat(0.75);
        let params = CoreQuadV4ParamsStereo4 {
            svf: TptSvfCoeffs4::from_gk(g, k),
            tone: SonaToneFoldedBlock0::from_folded3(&SonaToneFolded3::from_weights(
                &SonaToneWeights4 {
                    lp: GpuVec4::splat(0.35),
                    bp: GpuVec4::splat(0.25),
                    hp: GpuVec4::splat(0.05),
                    ap: GpuVec4::splat(-0.05),
                    dir: GpuVec4::splat(0.30),
                },
                k,
            )),
            lru: SonaParaLruDuhemCoeffs4::from_clamped(
                GpuVec4::splat(0.90),
                GpuVec4::splat(0.35),
                GpuVec4::splat(0.25),
                GpuVec4::splat(0.20),
                GpuVec4::splat(0.45),
                GpuVec4::splat(0.18),
            ),
            two_svf_g: g.add(g),
            svf_k_nl: GpuVec4::zero(),
            rect_sign: GpuVec4::from_array([1.0, -1.0, 1.0, -1.0]),
            g0: GpuVec4::splat(0.85),
            g_inf: GpuVec4::splat(1.30),
            d_pre: GpuVec4::splat(0.60),
            se_w_sq: GpuVec4::from_array([0.5, 0.25, 0.4, 0.3]),
            se_d_bus: GpuVec4::from_array([0.4, 0.6, 0.2, 0.5]),
            adaa_drive: GpuVec4::splat(2.5),
            lru_bias_drive: GpuVec4::splat(0.3),
            lin_mix: GpuVec4::from_array([0.2, 0.35, 0.1, 0.4]),
            wavefolder_mix: GpuVec4::splat(0.35),
            glu_mix: GpuVec4::from_array([0.6, -0.5, 0.4, -0.3]),
            out_gain: GpuVec4::from_array([0.0, 1.0e-7, 0.8, -0.9]),
        };
        let packed = pack_core_quad_params(&params);
        let n = 32_usize;
        let mut core_in = vec![[0.0_f32; 4]; n * 2];
        for t in 0..n {
            let tf = t as f32;
            core_in[t * 2] = [0.5 * (0.2 * tf).sin(), 0.4 * (0.3 * tf).cos(), 0.35, -0.25];
            core_in[t * 2 + 1] = [
                -0.4 * (0.17 * tf).cos(),
                0.45 * (0.23 * tf).sin(),
                -0.3,
                0.2,
            ];
        }
        let fwd = run_fused_core_scan_cpu(&FusedCoreScanInput {
            uniforms: FusedScanUniforms {
                num_frames: n as u32,
                num_tiles: 1,
                num_quads: 1,
                num_stems: 1,
                tile_start: 0,
                soft_rect_eps: SOFT_RECT_EPS,
                tiny_crossing_eps: TINY_CROSSING_EPS,
                block_idx: 1,
            },
            core_inputs: &core_in,
            quad_params: &packed,
            initial_checkpoints: None,
        })
        .unwrap();
        let dl_feat = vec![[0.15_f32, -0.1, 0.2, -0.12]; n * FEATURE_VEC4_STRIDE];
        let adj = run_adjoint_scan_cpu(&AdjointScanInput {
            uniforms: AdjointScanUniforms {
                num_frames: n as u32,
                num_tiles: 1,
                num_quads: 1,
                num_stems: 1,
                pass_mode: 2,
                soft_rect_eps: SOFT_RECT_EPS,
                tiny_crossing_eps: TINY_CROSSING_EPS,
                block_idx: 1,
            },
            core_inputs: &core_in,
            quad_params: &packed,
            tile_checkpoints: &fwd.tile_checkpoints,
            d_loss_d_features: &dl_feat,
            feature_outputs: &fwd.feature_outputs,
            exit_adj_boundary: None,
        })
        .unwrap();

        let eps = 2.0e-3_f32;
        for &slot in &[
            quad_param_slots::SE_W_SQ,
            quad_param_slots::SE_D_BUS,
            quad_param_slots::LIN_MIX,
            quad_param_slots::GLU_MIX,
            quad_param_slots::OUT_GAIN,
            quad_param_slots::G0,
            quad_param_slots::G_INF,
            quad_param_slots::D_PRE,
        ] {
            let mut p_p = packed;
            let mut p_m = packed;
            p_p[slot][2] += eps;
            p_m[slot][2] -= eps;
            let run = |p: &[[f32; 4]]| -> f64 {
                let f = run_fused_core_scan_cpu(&FusedCoreScanInput {
                    uniforms: FusedScanUniforms {
                        num_frames: n as u32,
                        num_tiles: 1,
                        num_quads: 1,
                        num_stems: 1,
                        tile_start: 0,
                        soft_rect_eps: SOFT_RECT_EPS,
                        tiny_crossing_eps: TINY_CROSSING_EPS,
                        block_idx: 1,
                    },
                    core_inputs: &core_in,
                    quad_params: p,
                    initial_checkpoints: None,
                })
                .unwrap();
                f.feature_outputs
                    .iter()
                    .zip(dl_feat.iter())
                    .map(|(a, b)| {
                        (0..4)
                            .map(|j| f64::from(a[j]) * f64::from(b[j]))
                            .sum::<f64>()
                    })
                    .sum()
            };
            let fd = (run(&p_p) - run(&p_m)) / f64::from(2.0 * eps);
            let got = f64::from(adj.param_grads[slot][2]);
            assert!(
                (got - fd).abs() <= 5.0e-3 * fd.abs().max(1.0),
                "Stage 3 slot {slot}: got={got} fd={fd}"
            );
        }

        // Verify |r_unclamped| > MAX_ALG_R (= 4096) zeros both adj_r_curr and adj_r_prev_next!
        let mut p_sat = packed;
        p_sat[quad_param_slots::TONE_C_U] = [1.0; 4];
        p_sat[quad_param_slots::TONE_C_LP] = [0.0; 4];
        p_sat[quad_param_slots::TONE_C_BP] = [0.0; 4];
        p_sat[quad_param_slots::G0] = [2.5; 4];
        p_sat[quad_param_slots::G_INF] = [2.5; 4];
        p_sat[quad_param_slots::ADAA_DRIVE] = [32.0; 4];
        p_sat[quad_param_slots::LIN_MIX] = [0.0; 4];
        let sat_in = vec![[100.0_f32; 4]; 4];
        let fwd_sat = run_fused_core_scan_cpu(&FusedCoreScanInput {
            uniforms: FusedScanUniforms {
                num_frames: 2,
                num_tiles: 1,
                num_quads: 1,
                num_stems: 1,
                tile_start: 0,
                soft_rect_eps: SOFT_RECT_EPS,
                tiny_crossing_eps: TINY_CROSSING_EPS,
                block_idx: 1,
            },
            core_inputs: &sat_in,
            quad_params: &p_sat,
            initial_checkpoints: None,
        })
        .unwrap();
        let dl_sat = vec![[0.0, 0.0, 1.0, 1.0]; 2 * FEATURE_VEC4_STRIDE];
        let adj_sat = run_adjoint_scan_cpu(&AdjointScanInput {
            uniforms: AdjointScanUniforms {
                num_frames: 2,
                num_tiles: 1,
                num_quads: 1,
                num_stems: 1,
                pass_mode: 2,
                soft_rect_eps: SOFT_RECT_EPS,
                tiny_crossing_eps: TINY_CROSSING_EPS,
                block_idx: 1,
            },
            core_inputs: &sat_in,
            quad_params: &p_sat,
            tile_checkpoints: &fwd_sat.tile_checkpoints,
            d_loss_d_features: &dl_sat,
            feature_outputs: &fwd_sat.feature_outputs,
            exit_adj_boundary: None,
        })
        .unwrap();
        assert_eq!(adj_sat.param_grads[quad_param_slots::ADAA_DRIVE], [0.0; 4]);
        let _ = MAX_ALG_R;
    }
}
