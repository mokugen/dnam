//! Chunked forward & reverse `FrontSvfPreBank` + `CoreQuad` + `InterBlockTile` orchestration
//! executing directly via [`TrainRunner::fused_core_scan_256`], [`TrainRunner::tile_mix_fwd_adj`],
//! and [`TrainRunner::adjoint_scan_256`] (`SPEC.md` §3.2).

use dnam_kernels::{SOFT_RECT_EPS, SONA_V4_FRONT_SVF_SLOTS, TINY_CROSSING_EPS};

use crate::error::TrainError;
use crate::gpu::abi::{
    AdjointScanUniforms, BLOCK_IDX_DIRECT_LINEAR, BLOCK_WAVE_ALL, CORE_INPUT_VEC4_STRIDE,
    EXIT_ADJ_BOUNDARY_VEC4_STRIDE, FEATURE_VEC4_STRIDE, FusedScanUniforms, QUAD_PARAMS_VEC4_STRIDE,
    TILE_CKPT_VEC4_STRIDE, TILE_FRAMES, TILE_MIX_DIR_FORWARD, TILE_MIX_DIR_PARTIAL_WEIGHTS,
    TILE_MIX_DIR_PULLBACK, TILE_MIX_DIR_REDUCE_WEIGHTS, TILE_WEIGHT_GRAD_FLOATS, TileMixUniforms,
    block_quad_count, resolve_quad_idx,
};
use crate::runner::TrainRunner;
use crate::runner::types::{AdjointScanInput, FusedCoreScanInput, TileMixInput};

use super::super::super::super::model::SonaModelF64;
use super::super::super::super::model::cascade::{
    CausalCascadeOutput, front_svf_count_for_quads, pack_front_svf_params,
    pack_wave_quads_and_tiles, sanitize_unit_f64,
};
use super::super::core_adj::{
    Pass2FullGrads as Pass2ParamGrads, add_v4_front_svf_param_grads,
    add_v4_tile_param_grads_to_quad, add_wave_tile_weight_grads, backprop_local_core_input_frame,
};

pub(in crate::solver::pass2_opt) type CrossbarAddSlices<'a> = (&'a [[f64; 4]], &'a [[f64; 4]]);
pub(in crate::solver::pass2_opt) type CoreChunkAdjointOut =
    (Vec<f64>, Vec<f64>, Vec<[f64; 4]>, Vec<[f64; 4]>);

pub(in crate::solver::pass2_opt) struct CoreChunkForwardOut {
    pub cascade: CausalCascadeOutput,
    pub next_front_ckpt: Vec<[f32; 4]>,
    pub next_wave_ckpt: Vec<[f32; 4]>,
}

fn build_wave_seed_ckpts(
    seed_opt: Option<&[[f32; 4]]>,
    num_quads: usize,
    local_tiles: usize,
) -> Option<Vec<[f32; 4]>> {
    let seed = seed_opt?;
    let mut out = vec![[0.0_f32; 4]; num_quads * local_tiles * TILE_CKPT_VEC4_STRIDE];
    for q in 0..num_quads {
        let src_s = q * TILE_CKPT_VEC4_STRIDE;
        let dst_s = (q * local_tiles + 1) * TILE_CKPT_VEC4_STRIDE;
        if src_s + TILE_CKPT_VEC4_STRIDE <= seed.len() {
            out[dst_s..dst_s + TILE_CKPT_VEC4_STRIDE]
                .copy_from_slice(&seed[src_s..src_s + TILE_CKPT_VEC4_STRIDE]);
        }
    }
    Some(out)
}

fn extract_exit_ckpt(
    all_ckpts: &[[f32; 4]],
    num_quads: usize,
    local_tiles: usize,
    exit_tile: usize,
) -> Vec<[f32; 4]> {
    let mut out = vec![[0.0_f32; 4]; num_quads * TILE_CKPT_VEC4_STRIDE];
    for q in 0..num_quads {
        let src_s = (q * local_tiles + exit_tile) * TILE_CKPT_VEC4_STRIDE;
        let dst_s = q * TILE_CKPT_VEC4_STRIDE;
        if src_s + TILE_CKPT_VEC4_STRIDE <= all_ckpts.len() {
            out[dst_s..dst_s + TILE_CKPT_VEC4_STRIDE]
                .copy_from_slice(&all_ckpts[src_s..src_s + TILE_CKPT_VEC4_STRIDE]);
        }
    }
    out
}

fn strip_pad_frames<T: Copy>(
    src: &[T],
    num_quads: usize,
    local_frames: usize,
    lead_pad: usize,
    chunk_frames: usize,
    stride: usize,
    zero: T,
) -> Vec<T> {
    let mut out = vec![zero; num_quads * chunk_frames * stride];
    for q in 0..num_quads {
        let src_off = (q * local_frames + lead_pad) * stride;
        let dst_off = q * chunk_frames * stride;
        let cnt = chunk_frames * stride;
        out[dst_off..dst_off + cnt].copy_from_slice(&src[src_off..src_off + cnt]);
    }
    out
}

fn strip_pad_ckpts(
    src: &[[f32; 4]],
    num_quads: usize,
    local_tiles: usize,
    tile_off: usize,
    chunk_tiles: usize,
) -> Vec<[f32; 4]> {
    let mut out = vec![[0.0_f32; 4]; num_quads * chunk_tiles * TILE_CKPT_VEC4_STRIDE];
    for q in 0..num_quads {
        let src_off = (q * local_tiles + tile_off) * TILE_CKPT_VEC4_STRIDE;
        let dst_off = q * chunk_tiles * TILE_CKPT_VEC4_STRIDE;
        let cnt = chunk_tiles * TILE_CKPT_VEC4_STRIDE;
        out[dst_off..dst_off + cnt].copy_from_slice(&src[src_off..src_off + cnt]);
    }
    out
}

#[allow(clippy::too_many_arguments)]
pub(in crate::solver::pass2_opt) fn run_core_and_front_chunk_forward(
    runner: &TrainRunner,
    model: &SonaModelF64,
    q_count: usize,
    active_tiles: usize,
    rho_core: f64,
    c_ux_l: &[f64],
    c_ux_r: &[f64],
    crossbar_add: Option<CrossbarAddSlices<'_>>,
    front_seed_ckpt: Option<&[[f32; 4]]>,
    wave_seed_ckpt: Option<&[[f32; 4]]>,
    has_prev: bool,
    has_next: bool,
    need_checkpoints: bool,
) -> Result<CoreChunkForwardOut, TrainError> {
    let chunk_frames = c_ux_l.len().min(c_ux_r.len());
    let chunk_tiles = chunk_frames.div_ceil(TILE_FRAMES);
    let tile_off = usize::from(has_prev);
    let lead_pad = if has_prev { TILE_FRAMES } else { 0 };
    let tail_pad = usize::from(has_next);
    let local_frames = lead_pad + chunk_frames + tail_pad;
    let local_tiles = tile_off + chunk_tiles + tail_pad;

    let mut local_base_in = vec![[0.0_f32; 4]; q_count * local_frames * CORE_INPUT_VEC4_STRIDE];
    for q in 0..q_count {
        let quad = &model.core_quads[q];
        let in_mid: [f64; 4] =
            core::array::from_fn(|d| sanitize_unit_f64(quad.in_mid_weight[d], -16.0, 16.0, 0.0));
        let in_side: [f64; 4] =
            core::array::from_fn(|d| sanitize_unit_f64(quad.in_side_weight[d], -16.0, 16.0, 0.0));
        for t in 0..chunk_frames {
            let ul = sanitize_unit_f64(c_ux_l[t], -1.0e6, 1.0e6, 0.0);
            let ur = sanitize_unit_f64(c_ux_r[t], -1.0e6, 1.0e6, 0.0);
            let mid = 0.5 * (ul + ur);
            let side = 0.5 * (ul - ur);
            let cb_idx = q * chunk_frames + t;
            let (cb_l, cb_r) = match crossbar_add {
                Some((cl, cr)) if cb_idx < cl.len() && cb_idx < cr.len() => {
                    (cl[cb_idx], cr[cb_idx])
                }
                _ => ([0.0; 4], [0.0; 4]),
            };
            let mut acc_l = [0.0_f32; 4];
            let mut acc_r = [0.0_f32; 4];
            for d in 0..4 {
                acc_l[d] = (in_mid[d] * mid + in_side[d] * side + cb_l[d]) as f32;
                acc_r[d] = (in_mid[d] * mid - in_side[d] * side + cb_r[d]) as f32;
            }
            let base = (q * local_frames + lead_pad + t) * CORE_INPUT_VEC4_STRIDE;
            local_base_in[base] = acc_l;
            local_base_in[base + 1] = acc_r;
        }
    }

    let num_front = front_svf_count_for_quads(q_count).min(3);
    let mut local_front_in = vec![[0.0_f32; 4]; num_front * local_frames * CORE_INPUT_VEC4_STRIDE];
    for (fi, &cq) in SONA_V4_FRONT_SVF_SLOTS[..num_front].iter().enumerate() {
        let src_off = (cq * local_frames + lead_pad) * CORE_INPUT_VEC4_STRIDE;
        let dst_off = (fi * local_frames + lead_pad) * CORE_INPUT_VEC4_STRIDE;
        let cnt = chunk_frames * CORE_INPUT_VEC4_STRIDE;
        local_front_in[dst_off..dst_off + cnt]
            .copy_from_slice(&local_base_in[src_off..src_off + cnt]);
    }
    let front_params = pack_front_svf_params(model, num_front, rho_core);
    let front_seed_padded = if has_prev {
        build_wave_seed_ckpts(front_seed_ckpt, num_front, local_tiles)
    } else {
        None
    };
    let front_scan = runner.fused_core_scan_256(&FusedCoreScanInput {
        uniforms: FusedScanUniforms {
            num_frames: local_frames as u32,
            num_tiles: local_tiles as u32,
            num_quads: num_front as u32,
            num_stems: 1,
            tile_start: tile_off as u32,
            soft_rect_eps: SOFT_RECT_EPS,
            tiny_crossing_eps: TINY_CROSSING_EPS,
            block_idx: BLOCK_IDX_DIRECT_LINEAR,
        },
        core_inputs: &local_front_in,
        quad_params: &front_params,
        initial_checkpoints: front_seed_padded.as_deref(),
    })?;
    for (fi, &cq) in SONA_V4_FRONT_SVF_SLOTS[..num_front].iter().enumerate() {
        for t in 0..chunk_frames {
            let f_base = (fi * local_frames + lead_pad + t) * FEATURE_VEC4_STRIDE;
            let in_base = (cq * local_frames + lead_pad + t) * CORE_INPUT_VEC4_STRIDE;
            local_base_in[in_base] = front_scan.feature_outputs[f_base + 2];
            local_base_in[in_base + 1] = front_scan.feature_outputs[f_base + 3];
        }
    }
    let next_front_ckpt = if has_next {
        extract_exit_ckpt(
            &front_scan.tile_checkpoints,
            num_front,
            local_tiles,
            tile_off + chunk_tiles,
        )
    } else {
        Vec::new()
    };

    let (quad_params, tile_descriptors) =
        pack_wave_quads_and_tiles(model, q_count, active_tiles, rho_core);
    let mut local_core_in = local_base_in;
    let mut local_feat_out = vec![[0.0_f32; 4]; q_count * local_frames * FEATURE_VEC4_STRIDE];
    let mut local_wave_ckpts = vec![[0.0_f32; 4]; q_count * local_tiles * TILE_CKPT_VEC4_STRIDE];
    let wave_seed_padded = if has_prev {
        build_wave_seed_ckpts(wave_seed_ckpt, q_count, local_tiles)
    } else {
        None
    };

    for block_idx in 0..4_u32 {
        let wg_x = block_quad_count(block_idx as usize, q_count);
        if wg_x == 0 {
            continue;
        }
        if block_idx > 0 && active_tiles > 0 {
            let mixed = runner.tile_mix_fwd_adj(&TileMixInput {
                uniforms: TileMixUniforms {
                    num_frames: local_frames as u32,
                    num_tiles: local_tiles as u32,
                    num_active_tiles: active_tiles as u32,
                    dir_mode: TILE_MIX_DIR_FORWARD,
                    num_stems: 1,
                    block_wave: block_idx,
                    num_quads: q_count as u32,
                    _pad1: 0,
                },
                block_inputs_or_d_loss_d_inputs: &local_core_in,
                tile_descriptors: &tile_descriptors,
                feature_outputs: &local_feat_out,
                tile_weight_grads: &[],
                d_loss_d_features: &[],
            })?;
            local_core_in = mixed.block_inputs_or_d_loss_d_inputs;
        }
        let scan_out = runner.fused_core_scan_256(&FusedCoreScanInput {
            uniforms: FusedScanUniforms {
                num_frames: local_frames as u32,
                num_tiles: local_tiles as u32,
                num_quads: q_count as u32,
                num_stems: 1,
                tile_start: tile_off as u32,
                soft_rect_eps: SOFT_RECT_EPS,
                tiny_crossing_eps: TINY_CROSSING_EPS,
                block_idx,
            },
            core_inputs: &local_core_in,
            quad_params: &quad_params,
            initial_checkpoints: wave_seed_padded.as_deref(),
        })?;
        for q_local in 0..wg_x {
            let q = resolve_quad_idx(block_idx, q_local, q_count);
            if q >= q_count {
                continue;
            }
            let fs = q * local_frames * FEATURE_VEC4_STRIDE;
            let fc = local_frames * FEATURE_VEC4_STRIDE;
            local_feat_out[fs..fs + fc].copy_from_slice(&scan_out.feature_outputs[fs..fs + fc]);
            if need_checkpoints || has_next {
                let cs = q * local_tiles * TILE_CKPT_VEC4_STRIDE;
                let cc = local_tiles * TILE_CKPT_VEC4_STRIDE;
                local_wave_ckpts[cs..cs + cc]
                    .copy_from_slice(&scan_out.tile_checkpoints[cs..cs + cc]);
            }
        }
    }

    let next_wave_ckpt = if has_next {
        extract_exit_ckpt(
            &local_wave_ckpts,
            q_count,
            local_tiles,
            tile_off + chunk_tiles,
        )
    } else {
        Vec::new()
    };

    let cascade = CausalCascadeOutput {
        core_inputs: if need_checkpoints {
            strip_pad_frames(
                &local_core_in,
                q_count,
                local_frames,
                lead_pad,
                chunk_frames,
                CORE_INPUT_VEC4_STRIDE,
                [0.0; 4],
            )
        } else {
            Vec::new()
        },
        tile_checkpoints: if need_checkpoints {
            strip_pad_ckpts(
                &local_wave_ckpts,
                q_count,
                local_tiles,
                tile_off,
                chunk_tiles,
            )
        } else {
            Vec::new()
        },
        feature_outputs: strip_pad_frames(
            &local_feat_out,
            q_count,
            local_frames,
            lead_pad,
            chunk_frames,
            FEATURE_VEC4_STRIDE,
            [0.0; 4],
        ),
        front_svf_inputs: if need_checkpoints {
            strip_pad_frames(
                &local_front_in,
                num_front,
                local_frames,
                lead_pad,
                chunk_frames,
                CORE_INPUT_VEC4_STRIDE,
                [0.0; 4],
            )
        } else {
            Vec::new()
        },
        front_svf_checkpoints: if need_checkpoints {
            strip_pad_ckpts(
                &front_scan.tile_checkpoints,
                num_front,
                local_tiles,
                tile_off,
                chunk_tiles,
            )
        } else {
            Vec::new()
        },
        front_svf_outputs: if need_checkpoints {
            strip_pad_frames(
                &front_scan.feature_outputs,
                num_front,
                local_frames,
                lead_pad,
                chunk_frames,
                FEATURE_VEC4_STRIDE,
                [0.0; 4],
            )
        } else {
            Vec::new()
        },
    };
    Ok(CoreChunkForwardOut {
        cascade,
        next_front_ckpt,
        next_wave_ckpt,
    })
}

fn update_entry_boundary_carry(carry: &mut [[f32; 4]], returned_entry: &[[f32; 4]], wg_x: usize) {
    const HALF: usize = EXIT_ADJ_BOUNDARY_VEC4_STRIDE / 2;
    for qw in 0..wg_x {
        let base = qw * EXIT_ADJ_BOUNDARY_VEC4_STRIDE;
        carry[base..base + HALF].copy_from_slice(&returned_entry[base + HALF..base + 2 * HALF]);
    }
}

#[allow(clippy::too_many_arguments)]
pub(in crate::solver::pass2_opt) fn run_core_and_front_chunk_adjoint(
    runner: &TrainRunner,
    model: &SonaModelF64,
    q_count: usize,
    active_tiles: usize,
    rho_core: f64,
    cascade: &CausalCascadeOutput,
    d_feats_in: &[[f32; 4]],
    c_ux_l: &[f64],
    c_ux_r: &[f64],
    front_exit_adj: &mut [[f32; 4]],
    wave_exit_adj: &mut [Vec<[f32; 4]>; 4],
    has_prev: bool,
    has_next: bool,
    collect_cb: bool,
    deferred_tile_partials: Option<(&mut [f32], usize, usize)>,
    grads: &mut Pass2ParamGrads,
) -> Result<CoreChunkAdjointOut, TrainError> {
    let chunk_frames = c_ux_l.len().min(c_ux_r.len());
    let chunk_tiles = chunk_frames.div_ceil(TILE_FRAMES);
    let (quad_params, tile_descriptors) =
        pack_wave_quads_and_tiles(model, q_count, active_tiles, rho_core);

    let mut cur_dlf = d_feats_in.to_vec();
    let mut out_du = vec![[0.0_f32; 4]; q_count * chunk_frames * CORE_INPUT_VEC4_STRIDE];

    for block_idx in (0..4_u32).rev() {
        let wg_x = block_quad_count(block_idx as usize, q_count);
        if wg_x == 0 {
            continue;
        }
        if block_idx < 3 && active_tiles > 0 {
            let pb = runner.tile_mix_fwd_adj(&TileMixInput {
                uniforms: TileMixUniforms {
                    num_frames: chunk_frames as u32,
                    num_tiles: chunk_tiles as u32,
                    num_active_tiles: active_tiles as u32,
                    dir_mode: TILE_MIX_DIR_PULLBACK,
                    num_stems: 1,
                    block_wave: block_idx,
                    num_quads: q_count as u32,
                    _pad1: 0,
                },
                block_inputs_or_d_loss_d_inputs: &out_du,
                tile_descriptors: &tile_descriptors,
                feature_outputs: &cascade.feature_outputs,
                tile_weight_grads: &[],
                d_loss_d_features: &cur_dlf,
            })?;
            cur_dlf = pb.d_loss_d_features;
        }
        let adj_out = runner.adjoint_scan_256(&AdjointScanInput {
            uniforms: AdjointScanUniforms {
                num_frames: chunk_frames as u32,
                num_tiles: chunk_tiles as u32,
                num_quads: q_count as u32,
                num_stems: 1,
                pass_mode: 2,
                soft_rect_eps: SOFT_RECT_EPS,
                tiny_crossing_eps: TINY_CROSSING_EPS,
                block_idx,
            },
            core_inputs: &cascade.core_inputs,
            quad_params: &quad_params,
            tile_checkpoints: &cascade.tile_checkpoints,
            d_loss_d_features: &cur_dlf,
            feature_outputs: &cascade.feature_outputs,
            exit_adj_boundary: if has_next {
                Some(&wave_exit_adj[block_idx as usize])
            } else {
                None
            },
        })?;
        if has_prev {
            update_entry_boundary_carry(
                &mut wave_exit_adj[block_idx as usize],
                &adj_out.entry_adj_boundary,
                wg_x,
            );
        }
        for q_local in 0..wg_x {
            let q = resolve_quad_idx(block_idx, q_local, q_count);
            if q >= q_count {
                continue;
            }
            let ds = q * chunk_frames * CORE_INPUT_VEC4_STRIDE;
            let dc = chunk_frames * CORE_INPUT_VEC4_STRIDE;
            out_du[ds..ds + dc].copy_from_slice(&adj_out.d_loss_d_inputs[ds..ds + dc]);
            for tile in 0..chunk_tiles {
                add_v4_tile_param_grads_to_quad(
                    &model.core_quads[q],
                    block_idx,
                    &adj_out.param_grads,
                    (q * chunk_tiles + tile) * QUAD_PARAMS_VEC4_STRIDE,
                    &mut grads.core_quads[q],
                );
            }
        }
    }

    if active_tiles > 0 {
        let u_part = TileMixUniforms {
            num_frames: chunk_frames as u32,
            num_tiles: chunk_tiles as u32,
            num_active_tiles: active_tiles as u32,
            dir_mode: TILE_MIX_DIR_PARTIAL_WEIGHTS,
            num_stems: 1,
            block_wave: BLOCK_WAVE_ALL,
            num_quads: q_count as u32,
            _pad1: 0,
        };
        let part = runner.tile_mix_fwd_adj(&TileMixInput {
            uniforms: u_part,
            block_inputs_or_d_loss_d_inputs: &out_du,
            tile_descriptors: &tile_descriptors,
            feature_outputs: &cascade.feature_outputs,
            tile_weight_grads: &[],
            d_loss_d_features: &cur_dlf,
        })?;
        if let Some((dst_part, tile_off_global, total_tiles)) = deferred_tile_partials {
            for tile in 0..active_tiles {
                for ft in 0..chunk_tiles {
                    let src_b = (active_tiles + tile * chunk_tiles + ft) * TILE_WEIGHT_GRAD_FLOATS;
                    let dst_b = (active_tiles + tile * total_tiles + (tile_off_global + ft))
                        * TILE_WEIGHT_GRAD_FLOATS;
                    dst_part[dst_b..dst_b + TILE_WEIGHT_GRAD_FLOATS].copy_from_slice(
                        &part.tile_weight_grads[src_b..src_b + TILE_WEIGHT_GRAD_FLOATS],
                    );
                }
            }
        } else {
            let red = runner.tile_mix_fwd_adj(&TileMixInput {
                uniforms: TileMixUniforms {
                    dir_mode: TILE_MIX_DIR_REDUCE_WEIGHTS,
                    ..u_part
                },
                block_inputs_or_d_loss_d_inputs: &out_du,
                tile_descriptors: &tile_descriptors,
                feature_outputs: &cascade.feature_outputs,
                tile_weight_grads: &part.tile_weight_grads,
                d_loss_d_features: &cur_dlf,
            })?;
            add_wave_tile_weight_grads(
                model,
                q_count,
                active_tiles,
                &red.tile_weight_grads[..active_tiles * TILE_WEIGHT_GRAD_FLOATS],
                &mut grads.tiles,
            );
        }
    }

    let num_front = front_svf_count_for_quads(q_count).min(3);
    let mut d_front_feats = vec![[0.0_f32; 4]; num_front * chunk_frames * FEATURE_VEC4_STRIDE];
    for (fi, &cq) in SONA_V4_FRONT_SVF_SLOTS[..num_front].iter().enumerate() {
        for t in 0..chunk_frames {
            let in_idx = (cq * chunk_frames + t) * CORE_INPUT_VEC4_STRIDE;
            let f_idx = (fi * chunk_frames + t) * FEATURE_VEC4_STRIDE;
            d_front_feats[f_idx + 2] = out_du[in_idx];
            d_front_feats[f_idx + 3] = out_du[in_idx + 1];
        }
    }
    let front_params = pack_front_svf_params(model, num_front, rho_core);
    let front_adj = runner.adjoint_scan_256(&AdjointScanInput {
        uniforms: AdjointScanUniforms {
            num_frames: chunk_frames as u32,
            num_tiles: chunk_tiles as u32,
            num_quads: num_front as u32,
            num_stems: 1,
            pass_mode: 2,
            soft_rect_eps: SOFT_RECT_EPS,
            tiny_crossing_eps: TINY_CROSSING_EPS,
            block_idx: BLOCK_IDX_DIRECT_LINEAR,
        },
        core_inputs: &cascade.front_svf_inputs,
        quad_params: &front_params,
        tile_checkpoints: &cascade.front_svf_checkpoints,
        d_loss_d_features: &d_front_feats,
        feature_outputs: &cascade.front_svf_outputs,
        exit_adj_boundary: if has_next { Some(front_exit_adj) } else { None },
    })?;
    if has_prev {
        update_entry_boundary_carry(front_exit_adj, &front_adj.entry_adj_boundary, num_front);
    }
    for fi in 0..num_front {
        for tile in 0..chunk_tiles {
            add_v4_front_svf_param_grads(
                &model.front_svf[fi],
                &front_adj.param_grads,
                (fi * chunk_tiles + tile) * QUAD_PARAMS_VEC4_STRIDE,
                &mut grads.front_svf[fi],
            );
        }
    }

    let mut g_core_ux_l = vec![0.0_f64; chunk_frames];
    let mut g_core_ux_r = vec![0.0_f64; chunk_frames];
    let mut d_cb_l = if collect_cb {
        vec![[0.0_f64; 4]; q_count * chunk_frames]
    } else {
        Vec::new()
    };
    let mut d_cb_r = if collect_cb {
        vec![[0.0_f64; 4]; q_count * chunk_frames]
    } else {
        Vec::new()
    };
    for q in 0..q_count {
        let front_slot = SONA_V4_FRONT_SVF_SLOTS[..num_front]
            .iter()
            .position(|&sq| sq == q);
        for t in 0..chunk_frames {
            let (gin_l, gin_r) = if let Some(fi) = front_slot {
                let f_in_idx = (fi * chunk_frames + t) * CORE_INPUT_VEC4_STRIDE;
                (
                    front_adj.d_loss_d_inputs[f_in_idx],
                    front_adj.d_loss_d_inputs[f_in_idx + 1],
                )
            } else {
                let in_idx = (q * chunk_frames + t) * CORE_INPUT_VEC4_STRIDE;
                (out_du[in_idx], out_du[in_idx + 1])
            };
            let cb_opt = if collect_cb {
                Some((d_cb_l.as_mut_slice(), d_cb_r.as_mut_slice()))
            } else {
                None
            };
            let (add_l, add_r) = backprop_local_core_input_frame(
                model,
                q,
                t,
                chunk_frames,
                c_ux_l[t],
                c_ux_r[t],
                gin_l,
                gin_r,
                &mut grads.core_quads[q],
                cb_opt,
            );
            g_core_ux_l[t] += add_l;
            g_core_ux_r[t] += add_r;
        }
    }

    Ok((g_core_ux_l, g_core_ux_r, d_cb_l, d_cb_r))
}

#[allow(clippy::too_many_arguments)]
pub(in crate::solver::pass2_opt) fn reduce_deferred_tile_weight_grads(
    runner: &TrainRunner,
    model: &SonaModelF64,
    q_count: usize,
    active_tiles: usize,
    rho_core: f64,
    n_core: usize,
    total_tiles: usize,
    all_part_tw: &[f32],
    grads: &mut Pass2ParamGrads,
) -> Result<(), TrainError> {
    if active_tiles == 0 || total_tiles == 0 {
        return Ok(());
    }
    let (_, tile_descriptors) = pack_wave_quads_and_tiles(model, q_count, active_tiles, rho_core);
    let red = runner.tile_mix_fwd_adj(&TileMixInput {
        uniforms: TileMixUniforms {
            num_frames: n_core as u32,
            num_tiles: total_tiles as u32,
            num_active_tiles: active_tiles as u32,
            dir_mode: TILE_MIX_DIR_REDUCE_WEIGHTS,
            num_stems: 1,
            block_wave: BLOCK_WAVE_ALL,
            num_quads: q_count as u32,
            _pad1: 0,
        },
        block_inputs_or_d_loss_d_inputs: &[],
        tile_descriptors: &tile_descriptors,
        feature_outputs: &[],
        tile_weight_grads: all_part_tw,
        d_loss_d_features: &[],
    })?;
    add_wave_tile_weight_grads(
        model,
        q_count,
        active_tiles,
        &red.tile_weight_grads[..active_tiles * TILE_WEIGHT_GRAD_FLOATS],
        &mut grads.tiles,
    );
    Ok(())
}
