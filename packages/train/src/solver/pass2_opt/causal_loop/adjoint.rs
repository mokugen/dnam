//! Reverse-time frame-interleaved BPTT over [`CausalLoopBuffers`] into [`Pass2FullGrads`].

use dnam_kernels::{
    CoreQuadV4ParamsStereo4, GpuVec4, KernelVec4, SONA_V4_CORE_QUAD_BLOCK_AND_LOCAL,
    SONA_V4_FRONT_SVF_SLOTS, SONA_V4_ULTRA_QUAD_TRAVERSAL_ORDER, StereoVec8, TINY_CROSSING_EPS,
};

use crate::cpu::core_and_adjoint::adjoint_math::{
    LaneForwardFrame, QuadLaneParams, ReverseCarry, ReverseStepContext, TileGradAccum, flush_zero,
    needs_b_staging, stage_b_all_for_tile, step_lane_forward_v4, step_lane_reverse_v4,
};
use crate::cpu::core_and_adjoint::{read_checkpoint, write_lane_param_grads};
use crate::gpu::abi::{FEATURE_VEC4_STRIDE, QUAD_PARAMS_VEC4_STRIDE, TILE_FRAMES};

use super::super::super::model::SonaModelF64;
use super::super::super::model::cascade::sanitize_unit_f64;
use super::super::adjoints::KautzChannelReverseState;
use super::super::crossbar::CrossbarReverseStream;
use super::super::eval::core_adj::{
    CoreInputBackpropCtx, CoreInputBackpropOut, Pass2FullGrads, active_tiles_for_quads,
    add_v4_front_svf_param_grads, add_v4_tile_param_grads_to_quad, backprop_core_input_frame,
    finalize_core_quad_zoh, finalize_front_svf_zoh,
};
use super::super::op_n_pre::OpNPreFrameSample;
use super::super::op_t_quad::adjoint::OpTQuadReverseState;
use super::super::op_t_quad::bank::{OpTBankFrameRevIn, step_op_t_bank_frame_rev};
use super::super::sensory::eval_sensory_quad_and_adjoint;
use super::CausalLoopBuffers;
use super::os2x::Os2xReverseState;

type StagedTileB = Option<Vec<([f32; 4], [f32; 4])>>;

struct CoreSubframePullback<'a> {
    model: &'a SonaModelF64,
    buf: &'a CausalLoopBuffers,
    cux_l: &'a [f64],
    cux_r: &'a [f64],
    n_core: usize,
    tile_base: usize,
    active_tiles: usize,
    kp_list: &'a [(bool, CoreQuadV4ParamsStereo4<GpuVec4>, [QuadLaneParams; 4])],
    front_kp_list: &'a [(CoreQuadV4ParamsStereo4<GpuVec4>, [QuadLaneParams; 4])],
    tile_fwd: &'a [[Vec<LaneForwardFrame>; 4]],
    front_tile_fwd: &'a [[Vec<LaneForwardFrame>; 4]],
    staged_tiles: &'a [StagedTileB],
    carries: &'a mut [[ReverseCarry; 4]; 10],
    front_carries: &'a mut [[ReverseCarry; 4]; 3],
    tile_acc: &'a mut [[TileGradAccum; 4]; 10],
    front_tile_acc: &'a mut [[TileGradAccum; 4]; 3],
    d_feats: &'a mut [[f32; 4]],
    front_d_feats: &'a mut [[f32; 4]],
    d_cb_l: &'a mut [[f64; 4]],
    d_cb_r: &'a mut [[f64; 4]],
    ro_adj_next: &'a mut [f64; 2],
    ro_d_p: &'a mut f64,
    grads: &'a mut Pass2FullGrads,
}

fn pullback_core_subframe(
    ctx: &mut CoreSubframePullback<'_>,
    sub_t: usize,
    g_out: [f64; 4],
) -> [f64; 2] {
    let [g_pre_l, g_pre_r, g_tank_l, g_tank_r] = g_out;
    let model = ctx.model;
    let buf = ctx.buf;
    let q_count = buf.q_count;
    let n_core = ctx.n_core;
    let local_sub = sub_t - ctx.tile_base;
    let cuxl_t = ctx.cux_l[sub_t];
    let cuxr_t = ctx.cux_r[sub_t];
    let (lpl_t, lpr_t) = (buf.ro_lp_l[sub_t], buf.ro_lp_r[sub_t]);
    let (hpl_t, hpr_t) = (cuxl_t - lpl_t, cuxr_t - lpr_t);

    ctx.grads.d_direct_s2_u[0] += g_tank_l * cuxl_t;
    ctx.grads.d_direct_s2_u[1] += g_tank_r * cuxr_t;
    ctx.grads.d_direct_s2_hp[0] += g_tank_l * hpl_t;
    ctx.grads.d_direct_s2_hp[1] += g_tank_r * hpr_t;
    ctx.grads.d_pre_conv_u[0] += g_pre_l * cuxl_t;
    ctx.grads.d_pre_conv_u[1] += g_pre_r * cuxr_t;
    ctx.grads.d_pre_conv_hp[0] += g_pre_l * hpl_t;
    ctx.grads.d_pre_conv_hp[1] += g_pre_r * hpr_t;

    let d_hp_l = model.direct_s2_hp_gain[0] * g_tank_l + model.pre_conv_hp_gain[0] * g_pre_l;
    let d_hp_r = model.direct_s2_hp_gain[1] * g_tank_r + model.pre_conv_hp_gain[1] * g_pre_r;
    let mut g_cux_l = model.direct_s2_u_gain[0] * g_tank_l + model.pre_conv_u_gain[0] * g_pre_l;
    let mut g_cux_r = model.direct_s2_u_gain[1] * g_tank_r + model.pre_conv_u_gain[1] * g_pre_r;

    for q in 0..q_count {
        let fbase = (q * n_core + sub_t) * FEATURE_VEC4_STRIDE;
        let vl = buf.feature_outputs[fbase];
        let vr = buf.feature_outputs[fbase + 1];
        let ol = buf.feature_outputs[fbase + 2];
        let or_ = buf.feature_outputs[fbase + 3];
        let el = buf.feature_outputs[fbase + 4];
        let er = buf.feature_outputs[fbase + 5];
        for k in 0..4 {
            let row_i = q * 4 + k;
            let r = &model.w_ro[row_i];
            let dw = &mut ctx.grads.d_w_ro[row_i];
            dw[0] += g_pre_l * f64::from(ol[k]);
            dw[1] += g_pre_r * f64::from(or_[k]);
            dw[2] += g_pre_l * f64::from(el[k]);
            dw[3] += g_pre_r * f64::from(er[k]);
            dw[4] += g_pre_l * f64::from(vl[k]);
            dw[5] += g_pre_r * f64::from(vr[k]);
            dw[6] += g_tank_l * f64::from(ol[k]);
            dw[7] += g_tank_r * f64::from(or_[k]);
            dw[8] += g_tank_l * f64::from(el[k]);
            dw[9] += g_tank_r * f64::from(er[k]);
            dw[10] += g_tank_l * f64::from(vl[k]);
            dw[11] += g_tank_r * f64::from(vr[k]);
            ctx.d_feats[fbase][k] += (g_pre_l * r[4] + g_tank_l * r[10]) as f32;
            ctx.d_feats[fbase + 1][k] += (g_pre_r * r[5] + g_tank_r * r[11]) as f32;
            ctx.d_feats[fbase + 2][k] += (g_pre_l * r[0] + g_tank_l * r[6]) as f32;
            ctx.d_feats[fbase + 3][k] += (g_pre_r * r[1] + g_tank_r * r[7]) as f32;
            ctx.d_feats[fbase + 4][k] += (g_pre_l * r[2] + g_tank_l * r[8]) as f32;
            ctx.d_feats[fbase + 5][k] += (g_pre_r * r[3] + g_tank_r * r[9]) as f32;
        }
    }

    for &q in SONA_V4_ULTRA_QUAD_TRAVERSAL_ORDER.iter().rev() {
        if q >= q_count {
            continue;
        }
        let is_phs = ctx.kp_list[q].0;
        let params = &ctx.kp_list[q].1;
        let b_staged = ctx.staged_tiles[q].as_ref().map(|s| s[local_sub]);
        let mut gin_l = [0.0_f32; 4];
        let mut gin_r = [0.0_f32; 4];
        for c in 0..4 {
            let step_ctx = ReverseStepContext {
                d_loss_d_features: ctx.d_feats,
                feature_outputs: &buf.feature_outputs,
                params,
                lp: &ctx.kp_list[q].2[c],
                q_global: q,
                num_frames: n_core,
                c,
                tiny_eps: TINY_CROSSING_EPS,
                is_phs,
            };
            let (dul, dur) = step_lane_reverse_v4(
                &step_ctx,
                &ctx.tile_fwd[q][c][local_sub],
                sub_t,
                b_staged,
                &mut ctx.carries[q][c],
                &mut ctx.tile_acc[q][c],
            );
            gin_l[c] = dul;
            gin_r[c] = dur;
        }
        if let Some(fi) = SONA_V4_FRONT_SVF_SLOTS[..buf.num_front.min(3)]
            .iter()
            .position(|&sq| sq == q)
        {
            let ffbase = (fi * n_core + sub_t) * FEATURE_VEC4_STRIDE;
            ctx.front_d_feats[ffbase + 2] = gin_l;
            ctx.front_d_feats[ffbase + 3] = gin_r;
            let mut f_gin_l = [0.0_f32; 4];
            let mut f_gin_r = [0.0_f32; 4];
            for c in 0..4 {
                let f_step_ctx = ReverseStepContext {
                    d_loss_d_features: ctx.front_d_feats,
                    feature_outputs: &buf.front_outputs,
                    params: &ctx.front_kp_list[fi].0,
                    lp: &ctx.front_kp_list[fi].1[c],
                    q_global: fi,
                    num_frames: n_core,
                    c,
                    tiny_eps: TINY_CROSSING_EPS,
                    is_phs: false,
                };
                let (dul, dur) = step_lane_reverse_v4(
                    &f_step_ctx,
                    &ctx.front_tile_fwd[fi][c][local_sub],
                    sub_t,
                    None,
                    &mut ctx.front_carries[fi][c],
                    &mut ctx.front_tile_acc[fi][c],
                );
                f_gin_l[c] = dul;
                f_gin_r[c] = dur;
            }
            gin_l = f_gin_l;
            gin_r = f_gin_r;
        }
        let (add_l, add_r) = backprop_core_input_frame(
            &CoreInputBackpropCtx {
                model,
                q,
                t: sub_t,
                n: n_core,
                q_count,
                active_tiles: ctx.active_tiles,
                ux_l_t: cuxl_t,
                ux_r_t: cuxr_t,
                feature_outputs: &buf.feature_outputs,
            },
            gin_l,
            gin_r,
            CoreInputBackpropOut {
                d_feats: ctx.d_feats,
                d_quad: &mut ctx.grads.core_quads[q],
                d_tiles: &mut ctx.grads.tiles,
                d_cb_opt: Some((ctx.d_cb_l, ctx.d_cb_r)),
            },
        );
        g_cux_l += add_l;
        g_cux_r += add_r;
    }

    let lp_p_l = if sub_t > 0 {
        buf.ro_lp_l[sub_t - 1]
    } else {
        0.0
    };
    let lp_p_r = if sub_t > 0 {
        buf.ro_lp_r[sub_t - 1]
    } else {
        0.0
    };
    g_cux_l += buf.ro_resolved.step_reverse_frame(
        d_hp_l,
        cuxl_t,
        lp_p_l,
        &mut ctx.ro_adj_next[0],
        ctx.ro_d_p,
    );
    g_cux_r += buf.ro_resolved.step_reverse_frame(
        d_hp_r,
        cuxr_t,
        lp_p_r,
        &mut ctx.ro_adj_next[1],
        ctx.ro_d_p,
    );
    [g_cux_l, g_cux_r]
}

/// Runs exact frame-interleaved reverse-time BPTT over [`CausalLoopBuffers`] into [`Pass2FullGrads`].
pub(crate) fn assemble_causal_loop_adjoint(
    model: &SonaModelF64,
    in_l: &[f64],
    in_r: &[f64],
    buf: &CausalLoopBuffers,
    gl: &[f64],
    gr: &[f64],
) -> Pass2FullGrads {
    let n = buf.pred_l.len().min(gl.len()).min(gr.len());
    let n_eff = buf.ux_l.len();
    let q_count = buf.q_count;
    let active_tiles = active_tiles_for_quads(q_count);
    let mut grads = Pass2FullGrads::with_dims(q_count, buf.active_k);
    if n == 0 || n_eff == 0 {
        return grads;
    }
    let mut gl_pad = vec![0.0_f64; buf.os_lat];
    gl_pad.extend_from_slice(&gl[..n]);
    gl_pad.resize(n_eff, 0.0);
    let mut gr_pad = vec![0.0_f64; buf.os_lat];
    gr_pad.extend_from_slice(&gr[..n]);
    gr_pad.resize(n_eff, 0.0);
    let os2x = buf.os2x;
    let n_core = if os2x { 2 * n_eff } else { n_eff };
    let cux_l: &[f64] = if os2x { &buf.core_ux_l } else { &buf.ux_l };
    let cux_r: &[f64] = if os2x { &buf.core_ux_r } else { &buf.ux_r };

    let kp_list: Vec<_> = (0..q_count)
        .map(|q| {
            let block_idx = SONA_V4_CORE_QUAD_BLOCK_AND_LOCAL[q].0 as u32;
            let kp = model.core_quads[q]
                .rescaled_for_rho(buf.rho_core)
                .to_v4_kernel_params_for_block(block_idx);
            let lps: [QuadLaneParams; 4] =
                core::array::from_fn(|c| QuadLaneParams::extract(&kp, c));
            (block_idx == 0, kp, lps)
        })
        .collect();
    let num_front = buf.num_front.min(3);
    let front_kp_list: Vec<_> = (0..num_front)
        .map(|fi| {
            let kp = model.front_svf[fi].to_direct_linear_kernel_params(buf.rho_core);
            let lps: [QuadLaneParams; 4] =
                core::array::from_fn(|c| QuadLaneParams::extract(&kp, c));
            (kp, lps)
        })
        .collect();

    let mut gx_tank_l = vec![0.0_f64; n_eff];
    let mut gx_tank_r = vec![0.0_f64; n_eff];
    let mut d_onset_l = vec![0.0_f64; n_eff];
    let mut d_onset_r = vec![0.0_f64; n_eff];
    let mut d_feats = vec![[0.0_f32; 4]; q_count * n_core * FEATURE_VEC4_STRIDE];
    let mut front_d_feats = vec![[0.0_f32; 4]; num_front * n_core * FEATURE_VEC4_STRIDE];
    let mut d_cb_l = vec![[0.0_f64; 4]; q_count * n_core];
    let mut d_cb_r = vec![[0.0_f64; 4]; q_count * n_core];
    let mut d_s0_l = vec![0.0_f64; n_eff];
    let mut d_s0_r = vec![0.0_f64; n_eff];

    let mut opt_rev: [Option<OpTQuadReverseState>; 4] = core::array::from_fn(|q| {
        (q < buf.active_opt_quads && buf.opt_active[q]).then(|| OpTQuadReverseState::new(n_eff))
    });
    let mut kautz_rev_l = KautzChannelReverseState::new(buf.active_k);
    let mut kautz_rev_r = KautzChannelReverseState::new(buf.active_k);
    let mut carries = [[ReverseCarry::default(); 4]; 10];
    let mut front_carries = [[ReverseCarry::default(); 4]; 3];
    let mut op_n_adj_next = [0.0_f64; 2];
    let mut ro_adj_next = [0.0_f64; 2];
    let mut ro_d_p = 0.0_f64;
    let mut os2x_rev = Os2xReverseState::new();
    let mut cb_rev = CrossbarReverseStream::new(model, &buf.cb_trace);
    let num_tiles = n_core.div_ceil(TILE_FRAMES);

    for tile in (0..num_tiles).rev() {
        let tile_base = tile * TILE_FRAMES;
        let valid_len = n_core.saturating_sub(tile_base).min(TILE_FRAMES);
        if valid_len == 0 {
            continue;
        }
        let mut tile_fwd: Vec<[Vec<LaneForwardFrame>; 4]> = Vec::with_capacity(q_count);
        let mut staged_tiles: Vec<StagedTileB> = Vec::with_capacity(q_count);
        for q in 0..q_count {
            let ckpt = read_checkpoint(&buf.tile_checkpoints, q, num_tiles, tile);
            let (s1_l, s1_r) = ckpt.block.svf_s1.into_lr();
            let (s2_l, s2_r) = ckpt.block.svf_s2.into_lr();
            let (v_l, v_r) = ckpt.block.lru_v.into_lr();
            let (ap_l, ap_r) = ckpt.block.adaa_prev.into_lr();
            let (sl1_l, sl1_r) = ckpt.svf_lin_s1.into_lr();
            let (sl2_l, sl2_r) = ckpt.svf_lin_s2.into_lr();
            let (s1la, s1ra) = (s1_l.to_array(), s1_r.to_array());
            let (s2la, s2ra) = (s2_l.to_array(), s2_r.to_array());
            let (vla, vra) = (v_l.to_array(), v_r.to_array());
            let (apla, apra) = (ap_l.to_array(), ap_r.to_array());
            let (sl1la, sl1ra) = (sl1_l.to_array(), sl1_r.to_array());
            let (sl2la, sl2ra) = (sl2_l.to_array(), sl2_r.to_array());
            let is_phs = kp_list[q].0;
            let q_params = &kp_list[q].1;
            let lane_frames: [Vec<LaneForwardFrame>; 4] = core::array::from_fn(|c| {
                let lp = &kp_list[q].2[c];
                let (svf_c, lru_c) = (lp.svf_coeffs(), lp.lru_coeffs());
                let mut lane_state = [
                    s1la[c], s2la[c], s1ra[c], s2ra[c], vla[c], vra[c], apla[c], apra[c], sl1la[c],
                    sl2la[c], sl1ra[c], sl2ra[c],
                ];
                (0..valid_len)
                    .map(|local_t| {
                        let sub_t = tile_base + local_t;
                        let in_base = (q * n_core + sub_t) * 2;
                        let u_l = flush_zero(buf.core_inputs[in_base][c]);
                        let u_r = flush_zero(buf.core_inputs[in_base + 1][c]);
                        step_lane_forward_v4(lp, &svf_c, &lru_c, u_l, u_r, &mut lane_state, is_phs)
                    })
                    .collect()
            });
            let staged = if needs_b_staging(q_params) {
                let tile_fb = (q * n_core + tile_base) * FEATURE_VEC4_STRIDE;
                Some(stage_b_all_for_tile(
                    q_params,
                    &lane_frames,
                    &buf.feature_outputs[tile_fb..],
                    TINY_CROSSING_EPS,
                ))
            } else {
                None
            };
            tile_fwd.push(lane_frames);
            staged_tiles.push(staged);
        }

        let mut front_tile_fwd: Vec<[Vec<LaneForwardFrame>; 4]> = Vec::with_capacity(num_front);
        for fi in 0..num_front {
            let ckpt = read_checkpoint(&buf.front_checkpoints, fi, num_tiles, tile);
            let (s1_l, s1_r) = ckpt.block.svf_s1.into_lr();
            let (s2_l, s2_r) = ckpt.block.svf_s2.into_lr();
            let (s1la, s1ra) = (s1_l.to_array(), s1_r.to_array());
            let (s2la, s2ra) = (s2_l.to_array(), s2_r.to_array());
            let lane_frames: [Vec<LaneForwardFrame>; 4] = core::array::from_fn(|c| {
                let lp = &front_kp_list[fi].1[c];
                let (svf_c, lru_c) = (lp.svf_coeffs(), lp.lru_coeffs());
                let mut lane_state = [
                    s1la[c], s2la[c], s1ra[c], s2ra[c], 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                ];
                (0..valid_len)
                    .map(|local_t| {
                        let sub_t = tile_base + local_t;
                        let in_base = (fi * n_core + sub_t) * 2;
                        let u_l = flush_zero(buf.front_inputs[in_base][c]);
                        let u_r = flush_zero(buf.front_inputs[in_base + 1][c]);
                        step_lane_forward_v4(lp, &svf_c, &lru_c, u_l, u_r, &mut lane_state, false)
                    })
                    .collect()
            });
            front_tile_fwd.push(lane_frames);
        }

        let mut tile_acc = [[TileGradAccum::default(); 4]; 10];
        let mut front_tile_acc = [[TileGradAccum::default(); 4]; 3];
        let (t_lo, t_hi) = if os2x {
            (tile_base / 2, (tile_base + valid_len) / 2)
        } else {
            (tile_base, tile_base + valid_len)
        };
        let mut core_ctx = CoreSubframePullback {
            model,
            buf,
            cux_l,
            cux_r,
            n_core,
            tile_base,
            active_tiles,
            kp_list: &kp_list,
            front_kp_list: &front_kp_list,
            tile_fwd: &tile_fwd,
            front_tile_fwd: &front_tile_fwd,
            staged_tiles: &staged_tiles,
            carries: &mut carries,
            front_carries: &mut front_carries,
            tile_acc: &mut tile_acc,
            front_tile_acc: &mut front_tile_acc,
            d_feats: &mut d_feats,
            front_d_feats: &mut front_d_feats,
            d_cb_l: &mut d_cb_l,
            d_cb_r: &mut d_cb_r,
            ro_adj_next: &mut ro_adj_next,
            ro_d_p: &mut ro_d_p,
            grads: &mut grads,
        };

        for t in (t_lo..t_hi).rev() {
            if buf.dry_mix_open {
                core_ctx.grads.d_tank_dry_mix +=
                    gl_pad[t] * buf.x_tank_l[t] + gr_pad[t] * buf.x_tank_r[t];
            }
            if buf.wet_scale_open {
                core_ctx.grads.d_op_t_wet_scale +=
                    gl_pad[t] * buf.op_t_wet_l[t] + gr_pad[t] * buf.op_t_wet_r[t];
            }
            let mut g_tank_l = buf.dry_mix * gl_pad[t];
            let mut g_tank_r = buf.dry_mix * gr_pad[t];
            let gl_wet_t = buf.wet_scale * gl_pad[t];
            let gr_wet_t = buf.wet_scale * gr_pad[t];

            let ([d_xt_l, d_xt_r], d_vr_end, d_rwin_freeze) = step_op_t_bank_frame_rev(
                &mut opt_rev,
                &OpTBankFrameRevIn {
                    fwd: &buf.opt_fwd,
                    active_q: buf.active_opt_quads,
                    t,
                    x_l: buf.x_tank_l[t],
                    x_r: buf.x_tank_r[t],
                    y_wet_t: buf.opt_y_wet_hist[t],
                    mean_t: buf.opt_mean_hist[t],
                    d_out_l: gl_wet_t,
                    d_out_r: gr_wet_t,
                },
            );
            g_tank_l += d_xt_l;
            g_tank_r += d_xt_r;
            gx_tank_l[t] = g_tank_l;
            gx_tank_r[t] = g_tank_r;

            d_onset_l[t] =
                kautz_rev_l.step_reverse_frame(&buf.kautz_l, t, buf.onset_pre_l[t], g_tank_l);
            d_onset_r[t] =
                kautz_rev_r.step_reverse_frame(&buf.kautz_r, t, buf.onset_pre_r[t], g_tank_r);

            let mut g_pre_l = d_onset_l[t];
            let mut g_pre_r = d_onset_r[t];
            let eff_fir_len = buf.eff_fir_l.len().min(buf.eff_fir_r.len());
            for k in 0..eff_fir_len.min(n_eff - t) {
                g_pre_l += buf.eff_fir_l[k] * gx_tank_l[t + k];
                g_pre_r += buf.eff_fir_r[k] * gx_tank_r[t + k];
            }

            let g_1x = [g_pre_l, g_pre_r, g_tank_l, g_tank_r];
            let [g_ux_l, g_ux_r] = if os2x {
                let (g_sub1, g_sub0) = os2x_rev.split_decimator(g_1x);
                let mut gc1 = pullback_core_subframe(&mut core_ctx, 2 * t + 1, g_sub1);
                let (cl1, cr1) = cb_rev.step_reverse_subframe(
                    model,
                    &buf.cb_trace,
                    2 * t + 1,
                    core_ctx.d_cb_l,
                    core_ctx.d_cb_r,
                );
                gc1[0] += cl1;
                gc1[1] += cr1;
                let mut gc0 = pullback_core_subframe(&mut core_ctx, 2 * t, g_sub0);
                let (cl0, cr0) = cb_rev.step_reverse_subframe(
                    model,
                    &buf.cb_trace,
                    2 * t,
                    core_ctx.d_cb_l,
                    core_ctx.d_cb_r,
                );
                gc0[0] += cl0;
                gc0[1] += cr0;
                os2x_rev.pullback_upsampler(gc0, gc1)
            } else {
                let mut gc = pullback_core_subframe(&mut core_ctx, t, g_1x);
                let (cl, cr) = cb_rev.step_reverse_subframe(
                    model,
                    &buf.cb_trace,
                    t,
                    core_ctx.d_cb_l,
                    core_ctx.d_cb_r,
                );
                gc[0] += cl;
                gc[1] += cr;
                gc
            };

            let hp_p_l = if t > 0 { buf.op_n_held_l[t - 1] } else { 0.0 };
            let hp_p_r = if t > 0 { buf.op_n_held_r[t - 1] } else { 0.0 };
            let g_s0l = buf.op_n_resolved.step_reverse_frame(
                OpNPreFrameSample {
                    dy: g_ux_l,
                    xt: buf.s0_l[t],
                    ht: buf.op_n_held_l[t],
                    h_prev: hp_p_l,
                    g_clk: buf.op_n_gclk_l[t],
                    dg_dzh: buf.op_n_dg_l[t],
                },
                &mut op_n_adj_next[0],
                &mut core_ctx.grads.op_n_pre,
            );
            let g_s0r = buf.op_n_resolved.step_reverse_frame(
                OpNPreFrameSample {
                    dy: g_ux_r,
                    xt: buf.s0_r[t],
                    ht: buf.op_n_held_r[t],
                    h_prev: hp_p_r,
                    g_clk: buf.op_n_gclk_r[t],
                    dg_dzh: buf.op_n_dg_r[t],
                },
                &mut op_n_adj_next[1],
                &mut core_ctx.grads.op_n_pre,
            );
            d_s0_l[t] = g_s0l;
            d_s0_r[t] = g_s0r;

            let v_reads = &buf.v_reads_hist[t];
            for q_opt in 0..buf.active_opt_quads {
                if !buf.opt_active[q_opt] {
                    continue;
                }
                let mut d_vr_cb = [0.0_f64; 4];
                for l in 0..4 {
                    let idx = q_opt * 4 + l;
                    let vr = v_reads[q_opt][l];
                    let [wl_raw, wr_raw] = model.opt_to_lr[idx];
                    let wl = sanitize_unit_f64(wl_raw, -4.0, 4.0, 0.0);
                    let wr = sanitize_unit_f64(wr_raw, -4.0, 4.0, 0.0);
                    if buf.op_t_gain_open {
                        core_ctx.grads.crossbar.d_crossbar_op_gains[1] +=
                            g_s0l * wl * vr + g_s0r * wr * vr;
                    }
                    if wl_raw.is_finite() && wl_raw.abs() < 4.0 {
                        core_ctx.grads.crossbar.d_opt_to_lr[idx][0] += g_s0l * buf.op_t_gain * vr;
                    }
                    if wr_raw.is_finite() && wr_raw.abs() < 4.0 {
                        core_ctx.grads.crossbar.d_opt_to_lr[idx][1] += g_s0r * buf.op_t_gain * vr;
                    }
                    d_vr_cb[l] = buf.op_t_gain * (g_s0l * wl + g_s0r * wr);
                }
                if let (Some(rev), Some(fwd)) =
                    (opt_rev[q_opt].as_mut(), buf.opt_fwd[q_opt].as_ref())
                {
                    rev.reverse_top_of_frame_read(
                        fwd,
                        t,
                        [d_vr_end[q_opt], d_vr_cb],
                        d_rwin_freeze[q_opt],
                    );
                }
            }
        }

        let mut pg_buf = [[0.0_f32; 4]; QUAD_PARAMS_VEC4_STRIDE];
        for q in 0..q_count {
            let block_idx = SONA_V4_CORE_QUAD_BLOCK_AND_LOCAL[q].0 as u32;
            let is_phs = block_idx == 0;
            for c in 0..4 {
                write_lane_param_grads(
                    &mut pg_buf,
                    0,
                    c,
                    &kp_list[q].2[c],
                    &tile_acc[q][c],
                    is_phs,
                );
            }
            add_v4_tile_param_grads_to_quad(
                &model.core_quads[q],
                block_idx,
                &pg_buf,
                0,
                &mut grads.core_quads[q],
            );
        }
        for fi in 0..num_front {
            for c in 0..4 {
                write_lane_param_grads(
                    &mut pg_buf,
                    0,
                    c,
                    &front_kp_list[fi].1[c],
                    &front_tile_acc[fi][c],
                    false,
                );
            }
            add_v4_front_svf_param_grads(
                &model.front_svf[fi],
                &pg_buf,
                0,
                &mut grads.front_svf[fi],
            );
        }
    }

    for q in 0..q_count {
        finalize_core_quad_zoh(&model.core_quads[q], buf.rho_core, &mut grads.core_quads[q]);
    }
    for fi in 0..num_front {
        finalize_front_svf_zoh(&model.front_svf[fi], buf.rho_core, &mut grads.front_svf[fi]);
    }
    grads.d_ro_pole_48k = ro_d_p * buf.ro_resolved.dp_dro;

    let kgl = kautz_rev_l.finalize(&buf.kautz_l);
    let kgr = kautz_rev_r.finalize(&buf.kautz_r);
    for k in 0..buf.active_k {
        grads.d_kautz[k] = [
            kgl[k][0] + kgr[k][0],
            kgl[k][1] + kgr[k][1],
            kgl[k][2] + kgr[k][2],
            kgl[k][3],
            kgl[k][4],
            kgr[k][3],
            kgr[k][4],
        ];
    }

    for q_opt in 0..buf.active_opt_quads {
        if let (Some(rev), Some(fwd)) = (opt_rev[q_opt].take(), buf.opt_fwd[q_opt].as_ref()) {
            grads.op_t[q_opt] = rev.finalize(fwd);
        }
    }

    let mut cb_grads = cb_rev.into_grads();
    cb_grads.d_crossbar_op_gains[1] += grads.crossbar.d_crossbar_op_gains[1];
    cb_grads.d_opt_to_lr = grads.crossbar.d_opt_to_lr;
    grads.crossbar = cb_grads;

    let mut in_pad_l = Vec::with_capacity(n_eff);
    in_pad_l.extend_from_slice(&in_l[..n]);
    in_pad_l.resize(n_eff, 0.0);
    let mut in_pad_r = Vec::with_capacity(n_eff);
    in_pad_r.extend_from_slice(&in_r[..n]);
    in_pad_r.resize(n_eff, 0.0);
    let (_, _, sense_grads) =
        eval_sensory_quad_and_adjoint(model, &in_pad_l, &in_pad_r, Some((&d_s0_l, &d_s0_r)), None);
    grads.sensory = sense_grads;
    grads
}
