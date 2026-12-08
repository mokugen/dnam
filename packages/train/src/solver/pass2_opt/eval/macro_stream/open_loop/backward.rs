//! Open-loop (`!CausalLoop`) `16,384`-frame (`1x`) streaming reverse BPTT (`SPEC.md` §3.2).

use crate::error::TrainError;
use crate::gpu::abi::{
    EXIT_ADJ_BOUNDARY_VEC4_STRIDE, FEATURE_VEC4_STRIDE, TILE_FRAMES, TILE_WEIGHT_GRAD_FLOATS,
    block_quad_count,
};
use crate::runner::TrainRunner;
use crate::solver::model::SonaModelF64;
use crate::solver::model::cascade::{
    Hb15DownsampleAdjointHalo, Hb15UpsampleAdjointHalo, front_svf_count_for_quads,
    sanitize_unit_f64,
};
use crate::solver::pass2_opt::adjoints::RoPoleResolved;
use crate::solver::pass2_opt::crossbar::{CrossbarReverseStream, is_crossbar_feed_active};
use crate::solver::pass2_opt::eval::core_adj::{
    Pass2FullGrads as Pass2ParamGrads, active_opt_quads_for_core_quads, active_tiles_for_quads,
    finalize_core_quad_zoh, finalize_front_svf_zoh,
};
use crate::solver::pass2_opt::op_n_pre::{OpNPreFrameSample, OpNPreResolved};
use crate::solver::pass2_opt::op_t_quad::{
    OpTBankEvalSpec, OpTQuadAdjointSlices, eval_op_t_bank_stereo_with_cb_lfo_and_adjoint,
};
use crate::solver::pass2_opt::sensory::eval_sensory_quad_and_adjoint;

use super::super::core_chunk::{
    reduce_deferred_tile_weight_grads, run_core_and_front_chunk_adjoint,
};
use super::super::kautz_chunk::eval_kautz_bank_chunked_and_adjoint;
use super::{MacroChunkReverseCarry, OpenLoopMacroForward, run_open_loop_chunk};

#[allow(clippy::too_many_arguments)]
pub(in crate::solver::pass2_opt) fn eval_open_loop_backward_streaming(
    runner: &TrainRunner,
    model: &SonaModelF64,
    in_l: &[f64],
    in_r: &[f64],
    ol: &OpenLoopMacroForward,
    gl: &[f64],
    gr: &[f64],
    q_opt: usize,
    k_opt: usize,
) -> Result<Pass2ParamGrads, TrainError> {
    let n = ol.pred_l.len().min(gl.len()).min(gr.len());
    let n_eff = ol.n_eff;
    let q_count = ol.q_count;
    let active_k = model.active_kautz_pairs.min(model.kautz.len());
    let mut grads = Pass2ParamGrads::with_dims(q_opt.max(q_count), k_opt.max(active_k));
    if n == 0 || n_eff == 0 {
        return Ok(grads);
    }

    let mut gl_pad = vec![0.0_f64; ol.os_lat];
    gl_pad.extend_from_slice(&gl[..n]);
    gl_pad.resize(n_eff, 0.0);
    let mut gr_pad = vec![0.0_f64; ol.os_lat];
    gr_pad.extend_from_slice(&gr[..n]);
    gr_pad.resize(n_eff, 0.0);

    let dry_mix = sanitize_unit_f64(model.tank_dry_mix, -2.0, 2.0, 1.0);
    let wet_scale = sanitize_unit_f64(model.op_t_wet_scale, 0.0, 2.0, 1.0);
    if model.tank_dry_mix.is_finite() && model.tank_dry_mix.abs() < 2.0 {
        for t in 0..n_eff {
            grads.d_tank_dry_mix += gl_pad[t] * ol.x_tank_l[t] + gr_pad[t] * ol.x_tank_r[t];
        }
    }
    if model.op_t_wet_scale.is_finite() && model.op_t_wet_scale >= 0.0 && model.op_t_wet_scale < 2.0
    {
        for t in 0..n_eff {
            grads.d_op_t_wet_scale += gl_pad[t] * ol.op_t_wet_l[t] + gr_pad[t] * ol.op_t_wet_r[t];
        }
    }

    let mut gx_l: Vec<f64> = gl_pad.iter().map(|&v| dry_mix * v).collect();
    let mut gx_r: Vec<f64> = gr_pad.iter().map(|&v| dry_mix * v).collect();
    let gl_wet: Vec<f64> = gl_pad.iter().map(|&v| wet_scale * v).collect();
    let gr_wet: Vec<f64> = gr_pad.iter().map(|&v| wet_scale * v).collect();
    let active_opt = active_opt_quads_for_core_quads(q_count);
    let cb_lfo_ctx = model.extract_cb_lfo_context();
    let (_, _, d_op_t) = eval_op_t_bank_stereo_with_cb_lfo_and_adjoint(
        (&ol.x_tank_l, &ol.x_tank_r),
        &model.transport_quads,
        OpTBankEvalSpec {
            active_quads: active_opt,
            sample_rate_hz: model.sample_rate_hz,
            wet_dc_pole_48k: model.dc_blocker_pole_5hz,
            cb_lfo: &cb_lfo_ctx,
        },
        Some(OpTQuadAdjointSlices {
            d_out_l: &gl_wet,
            d_out_r: &gr_wet,
            grad_x_l: Some(&mut gx_l),
            grad_x_r: Some(&mut gx_r),
        }),
    );
    grads.op_t = d_op_t;

    let mut gx_pre_l = vec![0.0_f64; n_eff];
    let mut gx_pre_r = vec![0.0_f64; n_eff];
    let eff_fir_len = ol.eff_fir_l.len().min(ol.eff_fir_r.len());
    if eff_fir_len > 0 {
        for t in 0..n_eff {
            let (gl_t, gr_t) = (gx_l[t], gx_r[t]);
            for k in 0..eff_fir_len.min(t + 1) {
                gx_pre_l[t - k] += ol.eff_fir_l[k] * gl_t;
                gx_pre_r[t - k] += ol.eff_fir_r[k] * gr_t;
            }
        }
    }
    if active_k > 0 {
        let (_, _, k_grads) = eval_kautz_bank_chunked_and_adjoint(
            &ol.onset_pre_l,
            &ol.onset_pre_r,
            &model.kautz[..active_k],
            model.sample_rate_hz,
            ol.chunk_frames,
            Some((&gx_l, &gx_r)),
            Some((&mut gx_pre_l, &mut gx_pre_r)),
        );
        let k_copy = active_k.min(grads.d_kautz.len());
        grads.d_kautz[..k_copy].copy_from_slice(&k_grads[..k_copy]);
    }

    let active_tiles_topo = active_tiles_for_quads(q_count);
    let num_front = front_svf_count_for_quads(q_count).min(3);
    let ro_resolved = RoPoleResolved::new(model.ro_pole_48k, ol.rho_core);
    let op_n_resolved = OpNPreResolved::new_with_kappa(
        model.op_n_pre_gamma_bc,
        model.op_n_pre_zoh_hold_depth,
        model.op_n_pre_kappa_h,
        model.op_n_pre_beta_q,
        model.sample_rate_hz,
    );
    let sr_core = if ol.os2x {
        2.0 * ol.sr_base
    } else {
        ol.sr_base
    };
    let cb_active = is_crossbar_feed_active(model, q_count);
    let mut rev_carry = MacroChunkReverseCarry {
        op_n_adj_next: [0.0; 2],
        os_up_halo_l: Hb15UpsampleAdjointHalo::default(),
        os_up_halo_r: Hb15UpsampleAdjointHalo::default(),
        cb_rev: CrossbarReverseStream::new_streaming(
            model,
            q_count,
            q_count > 4,
            sr_core,
            cb_active,
        ),
        ro_adj_next: [0.0; 2],
        ro_d_p: 0.0,
        front_exit_adj: vec![[0.0; 4]; num_front * EXIT_ADJ_BOUNDARY_VEC4_STRIDE],
        wave_exit_adj: core::array::from_fn(|b| {
            vec![[0.0; 4]; block_quad_count(b, q_count) * EXIT_ADJ_BOUNDARY_VEC4_STRIDE]
        }),
        os_dec_halo_pre_l: Hb15DownsampleAdjointHalo::default(),
        os_dec_halo_pre_r: Hb15DownsampleAdjointHalo::default(),
        os_dec_halo_dir_l: Hb15DownsampleAdjointHalo::default(),
        os_dec_halo_dir_r: Hb15DownsampleAdjointHalo::default(),
    };

    let mut d_s0_l = vec![0.0_f64; n_eff];
    let mut d_s0_r = vec![0.0_f64; n_eff];
    let n_core_total = if ol.os2x { 2 * n_eff } else { n_eff };
    let total_tiles = n_core_total.div_ceil(TILE_FRAMES);
    let chunk_core_stride = if ol.os2x {
        2 * ol.chunk_frames
    } else {
        ol.chunk_frames
    };
    let defer_tiles = active_tiles_topo > 0 && chunk_core_stride.is_multiple_of(TILE_FRAMES);
    let mut all_part_tw = if defer_tiles {
        vec![0.0_f32; active_tiles_topo * (1 + total_tiles) * TILE_WEIGHT_GRAD_FLOATS]
    } else {
        Vec::new()
    };
    let num_chunks = ol.boundaries.len();
    let max_core_chunk = if ol.os2x {
        2 * ol.chunk_frames
    } else {
        ol.chunk_frames
    };
    let mut d_hp_l = vec![0.0_f64; max_core_chunk];
    let mut d_hp_r = vec![0.0_f64; max_core_chunk];
    let mut g_core_ux_l = vec![0.0_f64; max_core_chunk];
    let mut g_core_ux_r = vec![0.0_f64; max_core_chunk];
    let mut d_feats = vec![[0.0_f32; 4]; q_count * max_core_chunk * FEATURE_VEC4_STRIDE];
    for c in (0..num_chunks).rev() {
        let s = c * ol.chunk_frames;
        let e = (s + ol.chunk_frames).min(n_eff);
        let cl = e - s;
        let mut b_replay = ol.boundaries[c].clone();
        let (_, _, _, _, replay_opt) = run_open_loop_chunk(
            runner,
            model,
            q_count,
            active_tiles_topo,
            ol.os2x,
            ol.sr_base,
            ol.rho_core,
            &ol.u_sense_l[s..e],
            &ol.u_sense_r[s..e],
            &mut b_replay,
            c > 0,
            c + 1 < num_chunks,
            true,
        )?;
        let replay = replay_opt.expect("open chunk replay");
        let len_core = replay.c_ux_l.len();

        let (g_core_dir_l, g_core_dir_r, g_core_pre_l, g_core_pre_r) = if ol.os2x {
            (
                rev_carry.os_dec_halo_dir_l.step_reverse_chunk(&gx_l[s..e]),
                rev_carry.os_dec_halo_dir_r.step_reverse_chunk(&gx_r[s..e]),
                rev_carry
                    .os_dec_halo_pre_l
                    .step_reverse_chunk(&gx_pre_l[s..e]),
                rev_carry
                    .os_dec_halo_pre_r
                    .step_reverse_chunk(&gx_pre_r[s..e]),
            )
        } else {
            (
                gx_l[s..e].to_vec(),
                gx_r[s..e].to_vec(),
                gx_pre_l[s..e].to_vec(),
                gx_pre_r[s..e].to_vec(),
            )
        };

        if d_hp_l.len() != len_core {
            d_hp_l.resize(len_core, 0.0);
            d_hp_r.resize(len_core, 0.0);
            g_core_ux_l.resize(len_core, 0.0);
            g_core_ux_r.resize(len_core, 0.0);
        }
        let d_feats_len = q_count * len_core * FEATURE_VEC4_STRIDE;
        d_feats.resize(d_feats_len, [0.0_f32; 4]);
        for t in 0..len_core {
            let (gl_t, gr_t) = (g_core_dir_l[t], g_core_dir_r[t]);
            let (pl_t, pr_t) = (g_core_pre_l[t], g_core_pre_r[t]);
            grads.d_direct_s2_u[0] += gl_t * replay.c_ux_l[t];
            grads.d_direct_s2_u[1] += gr_t * replay.c_ux_r[t];
            grads.d_direct_s2_hp[0] += gl_t * replay.core_ro_hp_l[t];
            grads.d_direct_s2_hp[1] += gr_t * replay.core_ro_hp_r[t];
            grads.d_pre_conv_u[0] += pl_t * replay.c_ux_l[t];
            grads.d_pre_conv_u[1] += pr_t * replay.c_ux_r[t];
            grads.d_pre_conv_hp[0] += pl_t * replay.core_ro_hp_l[t];
            grads.d_pre_conv_hp[1] += pr_t * replay.core_ro_hp_r[t];
            g_core_ux_l[t] = model.direct_s2_u_gain[0] * gl_t + model.pre_conv_u_gain[0] * pl_t;
            g_core_ux_r[t] = model.direct_s2_u_gain[1] * gr_t + model.pre_conv_u_gain[1] * pr_t;
            d_hp_l[t] = model.direct_s2_hp_gain[0] * gl_t + model.pre_conv_hp_gain[0] * pl_t;
            d_hp_r[t] = model.direct_s2_hp_gain[1] * gr_t + model.pre_conv_hp_gain[1] * pr_t;
        }
        for q in 0..q_count {
            for t in 0..len_core {
                let fbase = (q * len_core + t) * FEATURE_VEC4_STRIDE;
                let (gl_t, gr_t) = (g_core_dir_l[t], g_core_dir_r[t]);
                let (pl_t, pr_t) = (g_core_pre_l[t], g_core_pre_r[t]);
                let vl = replay.cascade.feature_outputs[fbase];
                let vr = replay.cascade.feature_outputs[fbase + 1];
                let ol_f = replay.cascade.feature_outputs[fbase + 2];
                let or_f = replay.cascade.feature_outputs[fbase + 3];
                let el = replay.cascade.feature_outputs[fbase + 4];
                let er = replay.cascade.feature_outputs[fbase + 5];
                for k in 0..4 {
                    let row_idx = q * 4 + k;
                    let r = &model.w_ro[row_idx];
                    let dw = &mut grads.d_w_ro[row_idx];
                    dw[0] += pl_t * f64::from(ol_f[k]);
                    dw[1] += pr_t * f64::from(or_f[k]);
                    dw[2] += pl_t * f64::from(el[k]);
                    dw[3] += pr_t * f64::from(er[k]);
                    dw[4] += pl_t * f64::from(vl[k]);
                    dw[5] += pr_t * f64::from(vr[k]);
                    dw[6] += gl_t * f64::from(ol_f[k]);
                    dw[7] += gr_t * f64::from(or_f[k]);
                    dw[8] += gl_t * f64::from(el[k]);
                    dw[9] += gr_t * f64::from(er[k]);
                    dw[10] += gl_t * f64::from(vl[k]);
                    dw[11] += gr_t * f64::from(vr[k]);
                    d_feats[fbase][k] = (pl_t * r[4] + gl_t * r[10]) as f32;
                    d_feats[fbase + 1][k] = (pr_t * r[5] + gr_t * r[11]) as f32;
                    d_feats[fbase + 2][k] = (pl_t * r[0] + gl_t * r[6]) as f32;
                    d_feats[fbase + 3][k] = (pr_t * r[1] + gr_t * r[7]) as f32;
                    d_feats[fbase + 4][k] = (pl_t * r[2] + gl_t * r[8]) as f32;
                    d_feats[fbase + 5][k] = (pr_t * r[3] + gr_t * r[9]) as f32;
                }
            }
        }

        let tile_off_global = (if ol.os2x { 2 * s } else { s }) / TILE_FRAMES;
        let deferred_arg = if defer_tiles {
            Some((all_part_tw.as_mut_slice(), tile_off_global, total_tiles))
        } else {
            None
        };
        let (add_ux_l, add_ux_r, d_cb_l, d_cb_r) = run_core_and_front_chunk_adjoint(
            runner,
            model,
            q_count,
            active_tiles_topo,
            ol.rho_core,
            &replay.cascade,
            &d_feats,
            &replay.c_ux_l,
            &replay.c_ux_r,
            &mut rev_carry.front_exit_adj,
            &mut rev_carry.wave_exit_adj,
            c > 0,
            c + 1 < num_chunks,
            replay.cb_trace.active,
            deferred_arg,
            &mut grads,
        )?;
        for t in 0..len_core {
            g_core_ux_l[t] += add_ux_l[t];
            g_core_ux_r[t] += add_ux_r[t];
        }

        for t in (0..len_core).rev() {
            let lpl_p = if t > 0 {
                replay.ro_lp_l[t - 1]
            } else {
                ol.boundaries[c].ro_lp_prev[0]
            };
            let lpr_p = if t > 0 {
                replay.ro_lp_r[t - 1]
            } else {
                ol.boundaries[c].ro_lp_prev[1]
            };
            g_core_ux_l[t] += ro_resolved.step_reverse_frame(
                d_hp_l[t],
                replay.c_ux_l[t],
                lpl_p,
                &mut rev_carry.ro_adj_next[0],
                &mut rev_carry.ro_d_p,
            );
            g_core_ux_r[t] += ro_resolved.step_reverse_frame(
                d_hp_r[t],
                replay.c_ux_r[t],
                lpr_p,
                &mut rev_carry.ro_adj_next[1],
                &mut rev_carry.ro_d_p,
            );
        }

        if replay.cb_trace.active {
            let s_c_core = if ol.os2x { 2 * s } else { s };
            let (dcux_l, dcux_r) = rev_carry.cb_rev.step_reverse_chunk_at_global(
                model,
                &replay.cb_trace,
                s_c_core,
                &d_cb_l,
                &d_cb_r,
            );
            for t in 0..len_core {
                g_core_ux_l[t] += dcux_l[t];
                g_core_ux_r[t] += dcux_r[t];
            }
        }

        let (gx_up_owned_l, gx_up_owned_r): (Vec<f64>, Vec<f64>);
        let (gx_ux_l, gx_ux_r): (&[f64], &[f64]) = if ol.os2x {
            gx_up_owned_l = rev_carry.os_up_halo_l.step_reverse_chunk(&g_core_ux_l);
            gx_up_owned_r = rev_carry.os_up_halo_r.step_reverse_chunk(&g_core_ux_r);
            (&gx_up_owned_l, &gx_up_owned_r)
        } else {
            (&g_core_ux_l, &g_core_ux_r)
        };

        for lt in (0..cl).rev() {
            let hpl_p = if lt > 0 {
                replay.op_n_held_l[lt - 1]
            } else {
                ol.boundaries[c].op_n_held_prev[0]
            };
            let hpr_p = if lt > 0 {
                replay.op_n_held_r[lt - 1]
            } else {
                ol.boundaries[c].op_n_held_prev[1]
            };
            d_s0_l[s + lt] = op_n_resolved.step_reverse_frame(
                OpNPreFrameSample {
                    dy: gx_ux_l[lt],
                    xt: replay.s0_l[lt],
                    ht: replay.op_n_held_l[lt],
                    h_prev: hpl_p,
                    g_clk: replay.op_n_gclk_l[lt],
                    dg_dzh: replay.op_n_dg_l[lt],
                },
                &mut rev_carry.op_n_adj_next[0],
                &mut grads.op_n_pre,
            );
            d_s0_r[s + lt] = op_n_resolved.step_reverse_frame(
                OpNPreFrameSample {
                    dy: gx_ux_r[lt],
                    xt: replay.s0_r[lt],
                    ht: replay.op_n_held_r[lt],
                    h_prev: hpr_p,
                    g_clk: replay.op_n_gclk_r[lt],
                    dg_dzh: replay.op_n_dg_r[lt],
                },
                &mut rev_carry.op_n_adj_next[1],
                &mut grads.op_n_pre,
            );
        }
    }

    if defer_tiles {
        reduce_deferred_tile_weight_grads(
            runner,
            model,
            q_count,
            active_tiles_topo,
            ol.rho_core,
            n_core_total,
            total_tiles,
            &all_part_tw,
            &mut grads,
        )?;
    }

    for fi in 0..num_front {
        finalize_front_svf_zoh(&model.front_svf[fi], ol.rho_core, &mut grads.front_svf[fi]);
    }
    for q in 0..q_count {
        finalize_core_quad_zoh(&model.core_quads[q], ol.rho_core, &mut grads.core_quads[q]);
    }
    grads.d_ro_pole_48k = rev_carry.ro_d_p * ro_resolved.dp_dro;
    grads.crossbar = rev_carry.cb_rev.into_grads();

    let mut in_pad_l = Vec::with_capacity(n_eff);
    in_pad_l.extend_from_slice(&in_l[..n]);
    in_pad_l.resize(n_eff, 0.0);
    let mut in_pad_r = Vec::with_capacity(n_eff);
    in_pad_r.extend_from_slice(&in_r[..n]);
    in_pad_r.resize(n_eff, 0.0);
    let (_, _, sense_grads) =
        eval_sensory_quad_and_adjoint(model, &in_pad_l, &in_pad_r, Some((&d_s0_l, &d_s0_r)), None);
    grads.sensory = sense_grads;
    Ok(grads)
}
