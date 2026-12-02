//! Quad-invariant Stage-3 pullback precomputation and `stage_b` `b_all` tile staging
//! (`0-ULP` parity with `se_and_adaa::eval_se_and_adaa_frame_pullback`, hoisting `eval_se_bus_gains_4`,
//! `b[0..4]`, `adj_inner[0..4]`, `adj_glu_term[0..4]`, and `sum_dg_dpbus` out of the `for c in 0..4`
//! loop with zero per-frame heap allocations).

use dnam_kernels::{CoreQuadV4ParamsStereo4, GpuVec4, KernelVec4, eval_alg_adaa1_backward_f32};

use super::adaa_derivs::{WfOddDerivResult, eval_c2_wf_odd_with_derivs};
use super::se_and_adaa::{
    LaneSeGluInputs, QuadChannelSeGluPre, QuadSeGluFrame, QuadSeGluWeights, SeAndNonlinPullback,
    eval_alg_adaa1_scalar_pair, eval_g_pre_grads_and_dv, eval_se_bus_gains_4,
};
use super::{LaneForwardFrame, QuadLaneParams, clamp_range_safe};
use crate::gpu::abi::FEATURE_VEC4_STRIDE;

pub(crate) struct QuadStage3TileInput<'a> {
    pub params: &'a CoreQuadV4ParamsStereo4<GpuVec4>,
    pub lps: &'a [QuadLaneParams; 4],
    pub lane_frames: &'a [Vec<LaneForwardFrame>; 4],
    pub feature_outputs: &'a [[f32; 4]],
    pub d_loss_d_features: &'a [[f32; 4]],
    pub q_global: usize,
    pub num_frames: usize,
    pub tile_base: usize,
    pub tiny_eps: f32,
    pub stage_b: bool,
}

#[derive(Copy, Clone, Default)]
pub(crate) struct Stage3LanePre {
    pub adj_r_prev_l: f32,
    pub adj_r_prev_r: f32,
    pub adj_r_curr_l: f32,
    pub adj_r_curr_r: f32,
    pub adj_g_pre_tone_lin_l: f32,
    pub adj_g_pre_tone_lin_r: f32,
    pub adj_veff_se_l: f32,
    pub adj_veff_se_r: f32,
    pub grad_se_w_sq: f32,
    pub grad_se_d_bus: f32,
    pub grad_lin_mix: f32,
    pub grad_wf_mix: f32,
    pub grad_glu_mix: f32,
    pub grad_out_gain: f32,
}

/// Precomputes quad-invariant Stage-3 `SE-Bus`/`GLU`/ADAA1/`WF` terms once per frame across all 4
/// lanes of a tile into reusable `out` (`0` inner allocations).
pub(crate) fn eval_quad_stage3_for_tile_into(
    inp: &QuadStage3TileInput<'_>,
    out: &mut Vec<[Stage3LanePre; 4]>,
) {
    let valid_len = inp.lane_frames[0].len();
    out.clear();
    out.reserve(valid_len);

    let weights = QuadSeGluWeights::from_params(inp.params);

    for local_t in 0..valid_len {
        let mut odd_l = [0.0_f32; 4];
        let mut even_l = [0.0_f32; 4];
        let mut odd_r = [0.0_f32; 4];
        let mut even_r = [0.0_f32; 4];
        let mut wf_l = [WfOddDerivResult {
            wf_odd: 0.0,
            d_wf_da: 0.0,
            d_wf_db: 0.0,
        }; 4];
        let mut wf_r = wf_l;
        let mut a_odd_wf_l = [0.0_f32; 4];
        let mut a_odd_wf_r = [0.0_f32; 4];

        for c in 0..4 {
            let fwd = &inp.lane_frames[c][local_t];
            let one_minus_wf = 1.0 - inp.lps[c].wf_mix;
            let (ol, el) = eval_alg_adaa1_scalar_pair(fwd.r_prev_l, fwd.r_curr_l);
            let (or, er) = eval_alg_adaa1_scalar_pair(fwd.r_prev_r, fwd.r_curr_r);
            let wfl = eval_c2_wf_odd_with_derivs(fwd.r_prev_l, fwd.r_curr_l, inp.tiny_eps);
            let wfr = eval_c2_wf_odd_with_derivs(fwd.r_prev_r, fwd.r_curr_r, inp.tiny_eps);
            odd_l[c] = ol;
            even_l[c] = el;
            odd_r[c] = or;
            even_r[c] = er;
            wf_l[c] = wfl;
            wf_r[c] = wfr;
            a_odd_wf_l[c] = one_minus_wf * ol + inp.lps[c].wf_mix * wfl.wf_odd;
            a_odd_wf_r[c] = one_minus_wf * or + inp.lps[c].wf_mix * wfr.wf_odd;
        }

        let feat_base =
            (inp.q_global * inp.num_frames + inp.tile_base + local_t) * FEATURE_VEC4_STRIDE;
        let dlo_l = inp.d_loss_d_features[feat_base + 2];
        let dlo_r = inp.d_loss_d_features[feat_base + 3];
        let dle_l = inp.d_loss_d_features[feat_base + 4];
        let dle_r = inp.d_loss_d_features[feat_base + 5];

        let ve_l = inp.feature_outputs[feat_base];
        let ve_r = inp.feature_outputs[feat_base + 1];
        let o_l = inp.feature_outputs[feat_base + 2];
        let o_r = inp.feature_outputs[feat_base + 3];
        let e_l = inp.feature_outputs[feat_base + 4];
        let e_r = inp.feature_outputs[feat_base + 5];

        let pre_l = QuadChannelSeGluPre::compute(
            &QuadSeGluFrame {
                ve_4: ve_l,
                o_arr: o_l,
                e_arr: e_l,
                dlo_arr: dlo_l,
                dle_arr: dle_l,
                a_odd_wf_4: inp.stage_b.then_some(a_odd_wf_l),
            },
            &weights,
        );
        let pre_r = QuadChannelSeGluPre::compute(
            &QuadSeGluFrame {
                ve_4: ve_r,
                o_arr: o_r,
                e_arr: e_r,
                dlo_arr: dlo_r,
                dle_arr: dle_r,
                a_odd_wf_4: inp.stage_b.then_some(a_odd_wf_r),
            },
            &weights,
        );

        let mut lane_pre = [Stage3LanePre::default(); 4];
        for c in 0..4 {
            let lp = &inp.lps[c];
            let fwd = &inp.lane_frames[c][local_t];
            let one_minus_wf = 1.0 - lp.wf_mix;
            let st3_l = pre_l.lane_out(&LaneSeGluInputs {
                c,
                ve_c: ve_l[c],
                dlo_c: dlo_l[c],
                dle_c: dle_l[c],
                lp,
                a_odd_wf_c: a_odd_wf_l[c],
                a_even_c: even_l[c],
                g_pre_c: fwd.g_pre_l.g_pre,
                tone_c: fwd.tone_l,
                glu_zero: weights.glu_zero,
            });
            let st3_r = pre_r.lane_out(&LaneSeGluInputs {
                c,
                ve_c: ve_r[c],
                dlo_c: dlo_r[c],
                dle_c: dle_r[c],
                lp,
                a_odd_wf_c: a_odd_wf_r[c],
                a_even_c: even_r[c],
                g_pre_c: fwd.g_pre_r.g_pre,
                tone_c: fwd.tone_r,
                glu_zero: weights.glu_zero,
            });

            let dl = eval_alg_adaa1_backward_f32(fwd.r_prev_l, fwd.r_curr_l);
            let dr = eval_alg_adaa1_backward_f32(fwd.r_prev_r, fwd.r_curr_r);

            let adj_r_curr_l = (one_minus_wf * dl.d_odd_dr_curr + lp.wf_mix * wf_l[c].d_wf_db)
                * st3_l.adj_odd_wf
                + dl.d_even_dr_curr * st3_l.adj_even;
            let adj_r_prev_l = (one_minus_wf * dl.d_odd_dr_prev + lp.wf_mix * wf_l[c].d_wf_da)
                * st3_l.adj_odd_wf
                + dl.d_even_dr_prev * st3_l.adj_even;
            let adj_r_curr_r = (one_minus_wf * dr.d_odd_dr_curr + lp.wf_mix * wf_r[c].d_wf_db)
                * st3_r.adj_odd_wf
                + dr.d_even_dr_curr * st3_r.adj_even;
            let adj_r_prev_r = (one_minus_wf * dr.d_odd_dr_prev + lp.wf_mix * wf_r[c].d_wf_da)
                * st3_r.adj_odd_wf
                + dr.d_even_dr_prev * st3_r.adj_even;

            let grad_wf_mix = if lp.wf_open {
                st3_l.adj_odd_wf * (wf_l[c].wf_odd - odd_l[c])
                    + st3_r.adj_odd_wf * (wf_r[c].wf_odd - odd_r[c])
            } else {
                0.0
            };

            lane_pre[c] = Stage3LanePre {
                adj_r_prev_l,
                adj_r_prev_r,
                adj_r_curr_l,
                adj_r_curr_r,
                adj_g_pre_tone_lin_l: st3_l.adj_g_pre_tone_lin,
                adj_g_pre_tone_lin_r: st3_r.adj_g_pre_tone_lin,
                adj_veff_se_l: st3_l.adj_veff_se,
                adj_veff_se_r: st3_r.adj_veff_se,
                grad_se_w_sq: st3_l.grad_se_w_sq + st3_r.grad_se_w_sq,
                grad_se_d_bus: st3_l.grad_se_d_bus + st3_r.grad_se_d_bus,
                grad_lin_mix: st3_l.grad_lin_mix + st3_r.grad_lin_mix,
                grad_wf_mix,
                grad_glu_mix: st3_l.grad_glu_mix + st3_r.grad_glu_mix,
                grad_out_gain: st3_l.grad_out_gain + st3_r.grad_out_gain,
            };
        }
        out.push(lane_pre);
    }
}

#[inline(always)]
pub(super) fn finish_se_and_adaa_pullback_from_pre(
    pre: &Stage3LanePre,
    lp: &QuadLaneParams,
    fwd: &LaneForwardFrame,
    dl_ve_l_c: f32,
    dl_ve_r_c: f32,
    adj_r_next: (f32, f32),
) -> SeAndNonlinPullback {
    let adj_r_l = if fwd.r_curr_open_l {
        pre.adj_r_curr_l + adj_r_next.0
    } else {
        0.0
    };
    let adj_r_r = if fwd.r_curr_open_r {
        pre.adj_r_curr_r + adj_r_next.1
    } else {
        0.0
    };

    let adj_g_pre_l = adj_r_l * lp.adaa_drive * fwd.tone_l + pre.adj_g_pre_tone_lin_l * fwd.tone_l;
    let adj_g_pre_r = adj_r_r * lp.adaa_drive * fwd.tone_r + pre.adj_g_pre_tone_lin_r * fwd.tone_r;
    let (gg0_l, gginf_l, gdpre_l, gdve_l) = eval_g_pre_grads_and_dv(&fwd.g_pre_l, lp, adj_g_pre_l);
    let (gg0_r, gginf_r, gdpre_r, gdve_r) = eval_g_pre_grads_and_dv(&fwd.g_pre_r, lp, adj_g_pre_r);

    let adj_tone_from_stage3_l =
        adj_r_l * lp.adaa_drive * fwd.g_pre_l.g_pre + pre.adj_g_pre_tone_lin_l * fwd.g_pre_l.g_pre;
    let adj_tone_from_stage3_r =
        adj_r_r * lp.adaa_drive * fwd.g_pre_r.g_pre + pre.adj_g_pre_tone_lin_r * fwd.g_pre_r.g_pre;

    let adj_veff_total_l = dl_ve_l_c + pre.adj_veff_se_l + adj_r_l * lp.lru_bias_drive + gdve_l;
    let adj_veff_total_r = dl_ve_r_c + pre.adj_veff_se_r + adj_r_r * lp.lru_bias_drive + gdve_r;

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

    SeAndNonlinPullback {
        adj_r_prev_l: pre.adj_r_prev_l,
        adj_r_prev_r: pre.adj_r_prev_r,
        adj_veff_total_l,
        adj_veff_total_r,
        adj_tone_from_stage3_l,
        adj_tone_from_stage3_r,
        grad_g0: gg0_l + gg0_r,
        grad_g_inf: gginf_l + gginf_r,
        grad_d_pre: gdpre_l + gdpre_r,
        grad_se_w_sq: pre.grad_se_w_sq,
        grad_se_d_bus: pre.grad_se_d_bus,
        grad_adaa_drive,
        grad_lru_bias_drive,
        grad_lin_mix: pre.grad_lin_mix,
        grad_wf_mix: pre.grad_wf_mix,
        grad_glu_mix: pre.grad_glu_mix,
        grad_out_gain: pre.grad_out_gain,
    }
}

/// Computes `b_all_{l,r}[frame] = g_se * a_odd_wf` for one tile directly from flat
/// `feature_outputs[tile_feat_base..]` without per-frame heap allocations.
pub(crate) fn stage_b_all_for_tile(
    params: &CoreQuadV4ParamsStereo4<GpuVec4>,
    lane_frames: &[Vec<LaneForwardFrame>; 4],
    tile_feature_outputs: &[[f32; 4]],
    tiny_eps: f32,
) -> Vec<([f32; 4], [f32; 4])> {
    let len = lane_frames[0].len();
    let mut out = vec![([0.0_f32; 4], [0.0_f32; 4]); len];
    let w_arr = params.se_w_sq.to_array();
    let d_arr = params.se_d_bus.to_array();
    let wf_arr = params.wavefolder_mix.to_array();
    for local_t in 0..len {
        let fb = local_t * FEATURE_VEC4_STRIDE;
        let ve_l = tile_feature_outputs[fb];
        let ve_r = tile_feature_outputs[fb + 1];
        let (g_se_l, _, _, _, _) = eval_se_bus_gains_4(ve_l, w_arr, d_arr);
        let (g_se_r, _, _, _, _) = eval_se_bus_gains_4(ve_r, w_arr, d_arr);
        for c in 0..4 {
            let fwd = &lane_frames[c][local_t];
            let wf_c = clamp_range_safe(wf_arr[c], 0.0, 1.0);
            let (odd_l, _) = eval_alg_adaa1_scalar_pair(fwd.r_prev_l, fwd.r_curr_l);
            let (odd_r, _) = eval_alg_adaa1_scalar_pair(fwd.r_prev_r, fwd.r_curr_r);
            let wf_l = eval_c2_wf_odd_with_derivs(fwd.r_prev_l, fwd.r_curr_l, tiny_eps).wf_odd;
            let wf_r = eval_c2_wf_odd_with_derivs(fwd.r_prev_r, fwd.r_curr_r, tiny_eps).wf_odd;
            let a_l = (1.0 - wf_c) * odd_l + wf_c * wf_l;
            let a_r = (1.0 - wf_c) * odd_r + wf_c * wf_r;
            out[local_t].0[c] = g_se_l[c] * a_l;
            out[local_t].1[c] = g_se_r[c] * a_r;
        }
    }
    out
}
