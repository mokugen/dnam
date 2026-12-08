//! Deterministic CPU SIMD reference for `tile_mix_fwd_adj` (`dir_mode in 0..=3`)
//! (`ref[train.pipeline.webgpu-scans-and-ozaki]`).

use crate::error::TrainError;
use crate::gpu::abi::{
    CORE_INPUT_VEC4_STRIDE, FEATURE_VEC4_STRIDE, TILE_DESC_VEC4_STRIDE, TILE_FRAMES,
    TILE_MIX_DIR_FORWARD, TILE_MIX_DIR_PARTIAL_WEIGHTS, TILE_MIX_DIR_PULLBACK,
    TILE_MIX_DIR_REDUCE_WEIGHTS, TILE_WEIGHT_GRAD_FLOATS, TileMixUniforms,
};
use crate::runner::types::{TileMixInput, TileMixOutput};

use super::{
    accum_col_major, accum_transpose_dot, flush_zero_f32, flush_zero_vec4, load_mat4, tree_sum_f32,
    wave_quads,
};

/// In-place deterministic CPU `tile_mix_fwd_adj(dir_mode=0)` mutating `core_inputs` for active
/// `block_wave` destination quads (`0 ULP` identical to [`run_tile_mix_fwd_adj_cpu`]).
pub(crate) fn run_tile_mix_forward_in_place(
    u: &TileMixUniforms,
    core_inputs: &mut [[f32; 4]],
    tile_descriptors: &[[f32; 4]],
    feature_outputs: &[[f32; 4]],
) -> Result<(), TrainError> {
    let num_frames = u.num_frames as usize;
    let num_active = u.num_active_tiles as usize;
    let num_stems = u.num_stems as usize;
    let num_quads = u.num_quads as usize;
    if num_frames == 0 || num_stems == 0 || num_quads == 0 {
        return Err(TrainError::InvalidDimensions {
            context: "run_tile_mix_forward_in_place",
            expected: 1,
            actual: 0,
        });
    }
    let need_desc = num_active * TILE_DESC_VEC4_STRIDE;
    if tile_descriptors.len() < need_desc {
        return Err(TrainError::InvalidDimensions {
            context: "run_tile_mix_forward_in_place(tile_descriptors)",
            expected: need_desc,
            actual: tile_descriptors.len(),
        });
    }
    let dst_quads = wave_quads(u.block_wave, num_quads);

    for stem in 0..num_stems {
        for &dst_q in &dst_quads {
            for tile in 0..num_active {
                let d_base = tile * TILE_DESC_VEC4_STRIDE;
                let hdr = tile_descriptors[d_base];
                let src_q = hdr[0].to_bits() as usize;
                let desc_dst = hdr[1].to_bits() as usize;
                if desc_dst != dst_q || src_q >= num_quads {
                    continue;
                }
                let w_odd = load_mat4(tile_descriptors, d_base + 1);
                let w_even = load_mat4(tile_descriptors, d_base + 5);
                let w_lru = load_mat4(tile_descriptors, d_base + 9);
                let f_stem_base = (stem * num_quads + src_q) * num_frames * FEATURE_VEC4_STRIDE;
                let i_stem_base = (stem * num_quads + dst_q) * num_frames * CORE_INPUT_VEC4_STRIDE;
                for t in 0..num_frames {
                    let f_base = f_stem_base + t * FEATURE_VEC4_STRIDE;
                    let i_base = i_stem_base + t * CORE_INPUT_VEC4_STRIDE;
                    let mut acc_l = core_inputs[i_base];
                    let mut acc_r = core_inputs[i_base + 1];
                    accum_col_major(&mut acc_l, &w_odd, feature_outputs[f_base + 2]);
                    accum_col_major(&mut acc_l, &w_even, feature_outputs[f_base + 4]);
                    accum_col_major(&mut acc_l, &w_lru, feature_outputs[f_base]);
                    accum_col_major(&mut acc_r, &w_odd, feature_outputs[f_base + 3]);
                    accum_col_major(&mut acc_r, &w_even, feature_outputs[f_base + 5]);
                    accum_col_major(&mut acc_r, &w_lru, feature_outputs[f_base + 1]);
                    core_inputs[i_base] = flush_zero_vec4(acc_l);
                    core_inputs[i_base + 1] = flush_zero_vec4(acc_r);
                }
            }
        }
    }
    Ok(())
}

/// In-place deterministic CPU `tile_mix_fwd_adj(dir_mode=1)` mutating `d_loss_d_features` for
/// active `block_wave` source quads (`0 ULP` identical to [`run_tile_mix_fwd_adj_cpu`]).
pub(crate) fn run_tile_mix_pullback_in_place(
    u: &TileMixUniforms,
    d_loss_d_inputs: &[[f32; 4]],
    tile_descriptors: &[[f32; 4]],
    d_loss_d_features: &mut [[f32; 4]],
) -> Result<(), TrainError> {
    let num_frames = u.num_frames as usize;
    let num_active = u.num_active_tiles as usize;
    let num_stems = u.num_stems as usize;
    let num_quads = u.num_quads as usize;
    if num_frames == 0 || num_stems == 0 || num_quads == 0 {
        return Err(TrainError::InvalidDimensions {
            context: "run_tile_mix_pullback_in_place",
            expected: 1,
            actual: 0,
        });
    }
    let need_desc = num_active * TILE_DESC_VEC4_STRIDE;
    if tile_descriptors.len() < need_desc {
        return Err(TrainError::InvalidDimensions {
            context: "run_tile_mix_pullback_in_place(tile_descriptors)",
            expected: need_desc,
            actual: tile_descriptors.len(),
        });
    }
    let src_quads = wave_quads(u.block_wave, num_quads);

    for stem in 0..num_stems {
        for &src_q in &src_quads {
            for tile in 0..num_active {
                let d_base = tile * TILE_DESC_VEC4_STRIDE;
                let hdr = tile_descriptors[d_base];
                let desc_src = hdr[0].to_bits() as usize;
                let dst_q = hdr[1].to_bits() as usize;
                if desc_src != src_q || dst_q >= num_quads {
                    continue;
                }
                let w_odd = load_mat4(tile_descriptors, d_base + 1);
                let w_even = load_mat4(tile_descriptors, d_base + 5);
                let w_lru = load_mat4(tile_descriptors, d_base + 9);
                let f_stem_base = (stem * num_quads + src_q) * num_frames * FEATURE_VEC4_STRIDE;
                let dl_stem_base = (stem * num_quads + dst_q) * num_frames * CORE_INPUT_VEC4_STRIDE;
                for t in 0..num_frames {
                    let f_base = f_stem_base + t * FEATURE_VEC4_STRIDE;
                    let dl_base = dl_stem_base + t * CORE_INPUT_VEC4_STRIDE;
                    let dl_l = d_loss_d_inputs[dl_base];
                    let dl_r = d_loss_d_inputs[dl_base + 1];
                    accum_transpose_dot(&mut d_loss_d_features[f_base + 2], &w_odd, dl_l);
                    accum_transpose_dot(&mut d_loss_d_features[f_base + 3], &w_odd, dl_r);
                    accum_transpose_dot(&mut d_loss_d_features[f_base + 4], &w_even, dl_l);
                    accum_transpose_dot(&mut d_loss_d_features[f_base + 5], &w_even, dl_r);
                    accum_transpose_dot(&mut d_loss_d_features[f_base], &w_lru, dl_l);
                    accum_transpose_dot(&mut d_loss_d_features[f_base + 1], &w_lru, dl_r);
                    for k in 0..FEATURE_VEC4_STRIDE {
                        d_loss_d_features[f_base + k] =
                            flush_zero_vec4(d_loss_d_features[f_base + k]);
                    }
                }
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn compute_tile_partial_weight_grads_into(
    num_frames: usize,
    num_tiles: usize,
    num_active: usize,
    num_stems: usize,
    num_quads: usize,
    d_loss_d_inputs: &[[f32; 4]],
    tile_descriptors: &[[f32; 4]],
    feature_outputs: &[[f32; 4]],
    dst_part: &mut [f32],
    part_tile_base: usize,
    part_total_tiles: usize,
    dst_header_tiles: usize,
) {
    let mut vals_all = [[[0.0_f32; TILE_FRAMES]; 16]; 3];
    for stem in 0..num_stems {
        for tile in 0..num_active {
            let hdr = tile_descriptors[tile * TILE_DESC_VEC4_STRIDE];
            let src_q = hdr[0].to_bits() as usize;
            let dst_q = hdr[1].to_bits() as usize;
            if src_q >= num_quads || dst_q >= num_quads {
                continue;
            }
            let f_stem_base = (stem * num_quads + src_q) * num_frames * FEATURE_VEC4_STRIDE;
            let dl_stem_base = (stem * num_quads + dst_q) * num_frames * CORE_INPUT_VEC4_STRIDE;
            for ft in 0..num_tiles {
                let start = ft * TILE_FRAMES;
                let end = (start + TILE_FRAMES).min(num_frames);
                let len = end - start;
                for (i, t) in (start..end).enumerate() {
                    let fb = f_stem_base + t * FEATURE_VEC4_STRIDE;
                    let dlb = dl_stem_base + t * CORE_INPUT_VEC4_STRIDE;
                    let dl = d_loss_d_inputs[dlb];
                    let dr = d_loss_d_inputs[dlb + 1];
                    for (mat_idx, (feat_off_l, feat_off_r)) in
                        [(2_usize, 3_usize), (4, 5), (0, 1)].into_iter().enumerate()
                    {
                        let fl = feature_outputs[fb + feat_off_l];
                        let fr = feature_outputs[fb + feat_off_r];
                        for s in 0..4 {
                            let (fls, frs) = (fl[s], fr[s]);
                            for d in 0..4 {
                                vals_all[mat_idx][s * 4 + d][i] = fls * dl[d] + frs * dr[d];
                            }
                        }
                    }
                }
                let out_base = (dst_header_tiles
                    + (stem * num_active + tile) * part_total_tiles
                    + part_tile_base
                    + ft)
                    * TILE_WEIGHT_GRAD_FLOATS;
                for (mat_idx, tw_off) in [0_usize, 16, 32].into_iter().enumerate() {
                    for sd in 0..16 {
                        dst_part[out_base + tw_off + sd] =
                            tree_sum_f32(&vals_all[mat_idx][sd][..len]);
                    }
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn compute_tile_weight_grads_direct(
    num_frames: usize,
    num_tiles: usize,
    num_active: usize,
    num_stems: usize,
    num_quads: usize,
    d_loss_d_inputs: &[[f32; 4]],
    tile_descriptors: &[[f32; 4]],
    feature_outputs: &[[f32; 4]],
) -> Vec<f32> {
    let total_chunks = num_stems * num_tiles;
    let mut part_tw = vec![0.0_f32; num_active * total_chunks * TILE_WEIGHT_GRAD_FLOATS];
    compute_tile_partial_weight_grads_into(
        num_frames,
        num_tiles,
        num_active,
        num_stems,
        num_quads,
        d_loss_d_inputs,
        tile_descriptors,
        feature_outputs,
        &mut part_tw,
        0,
        num_tiles,
        0,
    );
    let mut out_tw = vec![0.0_f32; num_active * TILE_WEIGHT_GRAD_FLOATS];
    let mut vals = Vec::with_capacity(total_chunks);
    for tile in 0..num_active {
        let out_base = tile * TILE_WEIGHT_GRAD_FLOATS;
        for w in 0..TILE_WEIGHT_GRAD_FLOATS {
            vals.clear();
            for stem in 0..num_stems {
                for ft in 0..num_tiles {
                    let src_base =
                        ((stem * num_active + tile) * num_tiles + ft) * TILE_WEIGHT_GRAD_FLOATS;
                    vals.push(part_tw[src_base + w]);
                }
            }
            out_tw[out_base + w] = flush_zero_f32(tree_sum_f32(&vals));
        }
    }
    out_tw
}

fn run_forward_cpu(input: &TileMixInput<'_>) -> TileMixOutput {
    let mut out_in = input.block_inputs_or_d_loss_d_inputs.to_vec();
    let _ = run_tile_mix_forward_in_place(
        &input.uniforms,
        &mut out_in,
        input.tile_descriptors,
        input.feature_outputs,
    );
    TileMixOutput {
        block_inputs_or_d_loss_d_inputs: out_in,
        tile_weight_grads: input.tile_weight_grads.to_vec(),
        d_loss_d_features: input.d_loss_d_features.to_vec(),
    }
}

fn run_pullback_cpu(input: &TileMixInput<'_>) -> TileMixOutput {
    let mut out_dlf = input.d_loss_d_features.to_vec();
    let _ = run_tile_mix_pullback_in_place(
        &input.uniforms,
        input.block_inputs_or_d_loss_d_inputs,
        input.tile_descriptors,
        &mut out_dlf,
    );
    TileMixOutput {
        block_inputs_or_d_loss_d_inputs: input.block_inputs_or_d_loss_d_inputs.to_vec(),
        tile_weight_grads: input.tile_weight_grads.to_vec(),
        d_loss_d_features: out_dlf,
    }
}

fn run_partial_weights_cpu(input: &TileMixInput<'_>) -> TileMixOutput {
    let u = &input.uniforms;
    let num_frames = u.num_frames as usize;
    let num_tiles = (u.num_tiles as usize).max(num_frames.div_ceil(TILE_FRAMES));
    let num_active = u.num_active_tiles as usize;
    let num_stems = u.num_stems as usize;
    let num_quads = u.num_quads as usize;
    let need_len = num_active * (1 + num_stems * num_tiles) * TILE_WEIGHT_GRAD_FLOATS;
    let mut out_tw = input.tile_weight_grads.to_vec();
    if out_tw.len() < need_len {
        out_tw.resize(need_len, 0.0);
    }
    let mut vals = vec![0.0_f32; TILE_FRAMES];

    for stem in 0..num_stems {
        for tile in 0..num_active {
            let hdr = input.tile_descriptors[tile * TILE_DESC_VEC4_STRIDE];
            let src_q = hdr[0].to_bits() as usize;
            let dst_q = hdr[1].to_bits() as usize;
            for ft in 0..num_tiles {
                let out_base = (num_active + ((stem * num_active + tile) * num_tiles + ft))
                    * TILE_WEIGHT_GRAD_FLOATS;
                if src_q >= num_quads || dst_q >= num_quads {
                    out_tw[out_base..out_base + TILE_WEIGHT_GRAD_FLOATS].fill(0.0);
                    continue;
                }
                let start = ft * TILE_FRAMES;
                let end = (start + TILE_FRAMES).min(num_frames);
                let len = end - start;
                for (feat_off_l, feat_off_r, tw_off) in
                    [(2_usize, 3_usize, 0_usize), (4, 5, 16), (0, 1, 32)]
                {
                    for s in 0..4 {
                        for d in 0..4 {
                            for (i, t) in (start..end).enumerate() {
                                let fb = ((stem * num_quads + src_q) * num_frames + t)
                                    * FEATURE_VEC4_STRIDE;
                                let dlb = ((stem * num_quads + dst_q) * num_frames + t)
                                    * CORE_INPUT_VEC4_STRIDE;
                                let fl = input.feature_outputs[fb + feat_off_l][s];
                                let fr = input.feature_outputs[fb + feat_off_r][s];
                                let dl = input.block_inputs_or_d_loss_d_inputs[dlb][d];
                                let dr = input.block_inputs_or_d_loss_d_inputs[dlb + 1][d];
                                vals[i] = fl * dl + fr * dr;
                            }
                            out_tw[out_base + tw_off + s * 4 + d] = tree_sum_f32(&vals[..len]);
                        }
                    }
                }
            }
        }
    }

    TileMixOutput {
        block_inputs_or_d_loss_d_inputs: input.block_inputs_or_d_loss_d_inputs.to_vec(),
        tile_weight_grads: out_tw,
        d_loss_d_features: input.d_loss_d_features.to_vec(),
    }
}

fn run_reduce_weights_cpu(input: &TileMixInput<'_>) -> TileMixOutput {
    let u = &input.uniforms;
    let num_frames = u.num_frames as usize;
    let num_tiles = (u.num_tiles as usize).max(num_frames.div_ceil(TILE_FRAMES));
    let num_active = u.num_active_tiles as usize;
    let num_stems = u.num_stems as usize;
    let mut out_tw = input.tile_weight_grads.to_vec();
    let total_chunks = num_stems * num_tiles;
    let mut vals = Vec::with_capacity(total_chunks);
    for tile in 0..num_active {
        let out_base = tile * TILE_WEIGHT_GRAD_FLOATS;
        for w in 0..TILE_WEIGHT_GRAD_FLOATS {
            vals.clear();
            for stem in 0..num_stems {
                for ft in 0..num_tiles {
                    let src_base = (num_active + ((stem * num_active + tile) * num_tiles + ft))
                        * TILE_WEIGHT_GRAD_FLOATS;
                    vals.push(out_tw[src_base + w]);
                }
            }
            out_tw[out_base + w] = flush_zero_f32(tree_sum_f32(&vals));
        }
    }
    TileMixOutput {
        block_inputs_or_d_loss_d_inputs: input.block_inputs_or_d_loss_d_inputs.to_vec(),
        tile_weight_grads: out_tw,
        d_loss_d_features: input.d_loss_d_features.to_vec(),
    }
}

/// Deterministic CPU reference matching WGSL `tile_mix_fwd_adj` (`dir_mode in 0..=3`).
pub fn run_tile_mix_fwd_adj_cpu(input: &TileMixInput<'_>) -> Result<TileMixOutput, TrainError> {
    let u = &input.uniforms;
    let num_frames = u.num_frames as usize;
    let num_active = u.num_active_tiles as usize;
    let num_stems = u.num_stems as usize;
    let num_quads = u.num_quads as usize;
    if num_frames == 0 || num_stems == 0 || num_quads == 0 {
        return Err(TrainError::InvalidDimensions {
            context: "run_tile_mix_fwd_adj_cpu",
            expected: 1,
            actual: 0,
        });
    }
    let need_desc = num_active * TILE_DESC_VEC4_STRIDE;
    if input.tile_descriptors.len() < need_desc {
        return Err(TrainError::InvalidDimensions {
            context: "run_tile_mix_fwd_adj_cpu(tile_descriptors)",
            expected: need_desc,
            actual: input.tile_descriptors.len(),
        });
    }
    match u.dir_mode {
        TILE_MIX_DIR_FORWARD => Ok(run_forward_cpu(input)),
        TILE_MIX_DIR_PULLBACK => Ok(run_pullback_cpu(input)),
        TILE_MIX_DIR_PARTIAL_WEIGHTS => Ok(run_partial_weights_cpu(input)),
        TILE_MIX_DIR_REDUCE_WEIGHTS => Ok(run_reduce_weights_cpu(input)),
        _ => Err(TrainError::KernelMismatch {
            context: "run_tile_mix_fwd_adj_cpu",
            detail: "dir_mode must be in 0..=3",
        }),
    }
}
