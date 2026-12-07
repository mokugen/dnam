//! CPU deterministic reference for `tile_mix_fwd_adj` (`dir_mode in 0..=3`) and wave-batched
//! forward cascade / reverse BPTT (`Waves 0..=3` / `Waves 3..=0`) matching `GpuTrainArena`
//! (`ref[train.pipeline.webgpu-scans-and-ozaki]`).

use crate::error::TrainError;
use crate::gpu::abi::{
    AdjointScanUniforms, BLOCK_WAVE_ALL, CORE_INPUT_VEC4_STRIDE, FEATURE_VEC4_STRIDE,
    FUSED_FLAG_FIXED_POINT_SCAN, FusedScanUniforms, QUAD_PARAMS_VEC4_STRIDE, TILE_CKPT_VEC4_STRIDE,
    TILE_DESC_VEC4_STRIDE, TILE_FRAMES, TILE_MIX_DIR_FORWARD, TILE_MIX_DIR_PARTIAL_WEIGHTS,
    TILE_MIX_DIR_PULLBACK, TILE_MIX_DIR_REDUCE_WEIGHTS, TILE_WEIGHT_GRAD_FLOATS, TileMixUniforms,
    block_quad_count, resolve_quad_idx,
};
use crate::runner::types::{
    AdjointScanInput, FusedCoreScanInput, TileMixInput, TileMixOutput, WaveCoreAdjointInput,
    WaveCoreAdjointOutput, WaveCoreCascadeInput, WaveCoreCascadeOutput,
};

use super::core_and_adjoint::{run_adjoint_scan_wave_into, run_fused_core_scan_wave_into};
use crate::gpu::abi::EXIT_ADJ_BOUNDARY_VEC4_STRIDE;

#[inline]
fn flush_zero_vec4(v: [f32; 4]) -> [f32; 4] {
    v.map(|x| if x == 0.0 || !x.is_finite() { 0.0 } else { x })
}

#[inline]
fn flush_zero_f32(x: f32) -> f32 {
    if x == 0.0 || !x.is_finite() { 0.0 } else { x }
}

fn wave_quads(block_wave: u32, num_quads: usize) -> Vec<usize> {
    if block_wave == BLOCK_WAVE_ALL {
        (0..num_quads).collect()
    } else {
        let count = block_quad_count((block_wave & 3) as usize, num_quads);
        (0..count)
            .filter_map(|ql| {
                let q = resolve_quad_idx(block_wave, ql, num_quads);
                (q < num_quads).then_some(q)
            })
            .collect()
    }
}

fn load_mat4(descriptors: &[[f32; 4]], base: usize) -> [[f32; 4]; 4] {
    [
        descriptors[base],
        descriptors[base + 1],
        descriptors[base + 2],
        descriptors[base + 3],
    ]
}

fn accum_col_major(acc: &mut [f32; 4], mat: &[[f32; 4]; 4], src: [f32; 4]) {
    for d in 0..4 {
        acc[d] += mat[0][d] * src[0] + mat[1][d] * src[1] + mat[2][d] * src[2] + mat[3][d] * src[3];
    }
}

fn accum_transpose_dot(acc: &mut [f32; 4], mat: &[[f32; 4]; 4], downstream: [f32; 4]) {
    for s in 0..4 {
        acc[s] += mat[s][0] * downstream[0]
            + mat[s][1] * downstream[1]
            + mat[s][2] * downstream[2]
            + mat[s][3] * downstream[3];
    }
}

const _: () = assert!(TILE_FRAMES == 256);

fn tree_sum_f32(vals: &[f32]) -> f32 {
    if vals.is_empty() {
        return 0.0;
    }
    if vals.len() <= TILE_FRAMES {
        let mut buf = [0.0_f32; TILE_FRAMES];
        let mut len = vals.len();
        buf[..len].copy_from_slice(vals);
        while len > 1 {
            let next_len = len.div_ceil(2);
            for i in 0..(len / 2) {
                buf[i] = buf[2 * i] + buf[2 * i + 1];
            }
            if len % 2 == 1 {
                buf[next_len - 1] = buf[len - 1];
            }
            len = next_len;
        }
        return buf[0];
    }
    let mut cur = vals.to_vec();
    let mut next = Vec::with_capacity(cur.len().div_ceil(2));
    while cur.len() > 1 {
        next.clear();
        for pair in cur.chunks(2) {
            next.push(pair.iter().copied().sum());
        }
        core::mem::swap(&mut cur, &mut next);
    }
    cur[0]
}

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
                for (mat_idx, (feat_off_l, feat_off_r, tw_off)) in
                    [(2_usize, 3_usize, 0_usize), (4, 5, 16), (0, 1, 32)]
                        .into_iter()
                        .enumerate()
                {
                    let _ = mat_idx;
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

/// Deterministic CPU reference matching [`WaveCoreCascadeInput`] (`Waves 0..=3` + `tile_mix(0)`).
pub fn run_wave_core_cascade_cpu(
    input: &WaveCoreCascadeInput<'_>,
) -> Result<WaveCoreCascadeOutput, TrainError> {
    let num_frames = input.num_frames;
    let num_quads = input.num_quads;
    let num_stems = input.num_stems;
    let active_tiles = input.active_tiles;
    if num_frames == 0 || num_stems == 0 || !(1..=10).contains(&num_quads) {
        return Err(TrainError::InvalidDimensions {
            context: "run_wave_core_cascade_cpu",
            expected: 1,
            actual: 0,
        });
    }
    let total_q = num_stems * num_quads;
    let num_tiles = num_frames.div_ceil(TILE_FRAMES);
    let mut core_inputs =
        input.base_core_inputs[..total_q * num_frames * CORE_INPUT_VEC4_STRIDE].to_vec();
    let mut feature_outputs = vec![[0.0_f32; 4]; total_q * num_frames * FEATURE_VEC4_STRIDE];
    let mut tile_checkpoints = if input.write_checkpoints {
        vec![[0.0_f32; 4]; total_q * num_tiles * TILE_CKPT_VEC4_STRIDE]
    } else {
        Vec::new()
    };
    let fp_flag = if input.fixed_point_scan {
        FUSED_FLAG_FIXED_POINT_SCAN
    } else {
        0
    };

    for block_idx in 0..4_u32 {
        let wg_x = block_quad_count(block_idx as usize, num_quads);
        if wg_x == 0 {
            continue;
        }
        if block_idx > 0 && active_tiles > 0 {
            run_tile_mix_forward_in_place(
                &TileMixUniforms {
                    num_frames: num_frames as u32,
                    num_tiles: num_tiles as u32,
                    num_active_tiles: active_tiles as u32,
                    dir_mode: TILE_MIX_DIR_FORWARD,
                    num_stems: num_stems as u32,
                    block_wave: block_idx,
                    num_quads: num_quads as u32,
                    _pad1: 0,
                },
                &mut core_inputs,
                input.tile_descriptors,
                &feature_outputs,
            )?;
        }
        let ckpt_opt = if input.write_checkpoints {
            Some(tile_checkpoints.as_mut_slice())
        } else {
            None
        };
        run_fused_core_scan_wave_into(
            &FusedCoreScanInput {
                uniforms: FusedScanUniforms {
                    num_frames: num_frames as u32,
                    num_tiles: num_tiles as u32,
                    num_quads: num_quads as u32,
                    num_stems: num_stems as u32,
                    tile_start: 0,
                    soft_rect_eps: input.soft_rect_eps,
                    tiny_crossing_eps: input.tiny_crossing_eps,
                    block_idx: block_idx | fp_flag,
                },
                core_inputs: &core_inputs,
                quad_params: input.quad_params,
                initial_checkpoints: None,
            },
            ckpt_opt,
            &mut feature_outputs,
        )?;
    }

    Ok(WaveCoreCascadeOutput {
        core_inputs,
        tile_checkpoints,
        feature_outputs,
    })
}

/// Deterministic CPU reference matching [`WaveCoreAdjointInput`] (`Waves 3..=0` + `tile_mix(1,2,3)`).
pub fn run_wave_core_adjoint_cpu(
    input: &WaveCoreAdjointInput<'_>,
) -> Result<WaveCoreAdjointOutput, TrainError> {
    let num_frames = input.num_frames;
    let num_quads = input.num_quads;
    let num_stems = input.num_stems;
    let active_tiles = input.active_tiles;
    if num_frames == 0 || num_stems == 0 || !(1..=10).contains(&num_quads) {
        return Err(TrainError::InvalidDimensions {
            context: "run_wave_core_adjoint_cpu",
            expected: 1,
            actual: 0,
        });
    }
    let total_q = num_stems * num_quads;
    let num_tiles = num_frames.div_ceil(TILE_FRAMES);
    let mut cur_dlf =
        input.d_loss_d_features[..total_q * num_frames * FEATURE_VEC4_STRIDE].to_vec();
    let mut out_du = vec![[0.0_f32; 4]; total_q * num_frames * CORE_INPUT_VEC4_STRIDE];
    let mut out_pgrad = vec![[0.0_f32; 4]; total_q * num_tiles * QUAD_PARAMS_VEC4_STRIDE];

    let mut entry_adj_buf = vec![[0.0_f32; 4]; num_stems * 3 * EXIT_ADJ_BOUNDARY_VEC4_STRIDE];
    for block_idx in (0..4_u32).rev() {
        let wg_x = block_quad_count(block_idx as usize, num_quads);
        if wg_x == 0 {
            continue;
        }
        if block_idx < 3 && active_tiles > 0 {
            run_tile_mix_pullback_in_place(
                &TileMixUniforms {
                    num_frames: num_frames as u32,
                    num_tiles: num_tiles as u32,
                    num_active_tiles: active_tiles as u32,
                    dir_mode: TILE_MIX_DIR_PULLBACK,
                    num_stems: num_stems as u32,
                    block_wave: block_idx,
                    num_quads: num_quads as u32,
                    _pad1: 0,
                },
                &out_du,
                input.tile_descriptors,
                &mut cur_dlf,
            )?;
        }
        let exit_len = num_stems * wg_x * EXIT_ADJ_BOUNDARY_VEC4_STRIDE;
        run_adjoint_scan_wave_into(
            &AdjointScanInput {
                uniforms: AdjointScanUniforms {
                    num_frames: num_frames as u32,
                    num_tiles: num_tiles as u32,
                    num_quads: num_quads as u32,
                    num_stems: num_stems as u32,
                    pass_mode: 2,
                    soft_rect_eps: input.soft_rect_eps,
                    tiny_crossing_eps: input.tiny_crossing_eps,
                    block_idx,
                },
                core_inputs: input.core_inputs,
                quad_params: input.quad_params,
                tile_checkpoints: input.tile_checkpoints,
                d_loss_d_features: &cur_dlf,
                feature_outputs: input.feature_outputs,
                exit_adj_boundary: None,
            },
            &mut out_du,
            &mut out_pgrad,
            &mut entry_adj_buf[..exit_len],
        )?;
    }

    let tile_weight_grads = if active_tiles > 0 {
        compute_tile_weight_grads_direct(
            num_frames,
            num_tiles,
            active_tiles,
            num_stems,
            num_quads,
            &out_du,
            input.tile_descriptors,
            input.feature_outputs,
        )
    } else {
        Vec::new()
    };

    Ok(WaveCoreAdjointOutput {
        d_loss_d_inputs: out_du,
        param_grads: out_pgrad,
        tile_weight_grads,
    })
}

#[cfg(test)]
mod tests {
    use dnam_kernels::{
        CoreQuadV4ParamsStereo4, GpuVec4, KernelVec4, SOFT_RECT_EPS, SonaParaLruDuhemCoeffs4,
        SonaToneFolded3, SonaToneFoldedBlock0, SonaToneWeights4, TINY_CROSSING_EPS, TptSvfCoeffs4,
        prewarp_tan_pi_f_over_fs_f32,
    };

    use super::*;
    use crate::runner::types::{pack_core_quad_params, pack_tile_descriptor};

    fn test_quad_params(idx: usize) -> [[f32; 4]; QUAD_PARAMS_VEC4_STRIDE] {
        let g = GpuVec4::splat(prewarp_tan_pi_f_over_fs_f32(0.05 + 0.015 * (idx as f32)));
        let k = GpuVec4::splat(0.75);
        let weights = SonaToneWeights4 {
            lp: GpuVec4::splat(0.45),
            bp: GpuVec4::splat(0.20),
            hp: GpuVec4::splat(-0.08),
            ap: GpuVec4::splat(0.04),
            dir: GpuVec4::splat(0.25),
        };
        let is_block0 = matches!(idx, 0 | 4 | 8);
        let tone = if is_block0 {
            SonaToneFoldedBlock0::from_weights(&weights)
        } else {
            SonaToneFoldedBlock0::from_folded3(&SonaToneFolded3::from_weights(&weights, k))
        };
        pack_core_quad_params(&CoreQuadV4ParamsStereo4 {
            svf: TptSvfCoeffs4::from_gk(g, k),
            tone,
            lru: SonaParaLruDuhemCoeffs4::from_clamped(
                GpuVec4::splat(0.82),
                GpuVec4::splat(0.32),
                GpuVec4::splat(0.24),
                GpuVec4::splat(0.18),
                GpuVec4::splat(0.42),
                GpuVec4::splat(0.15),
            ),
            two_svf_g: g.add(g),
            svf_k_nl: GpuVec4::splat(if is_block0 { 0.2 } else { 0.0 }),
            rect_sign: GpuVec4::from_array([1.0, -1.0, 1.0, -1.0]),
            g0: GpuVec4::splat(0.95),
            g_inf: GpuVec4::splat(1.15),
            d_pre: GpuVec4::splat(0.18),
            se_w_sq: GpuVec4::splat(0.35),
            se_d_bus: GpuVec4::splat(0.22),
            adaa_drive: GpuVec4::splat(1.35),
            lru_bias_drive: GpuVec4::splat(0.08),
            lin_mix: GpuVec4::splat(0.06),
            wavefolder_mix: GpuVec4::splat(0.22),
            glu_mix: GpuVec4::splat(0.30),
            out_gain: GpuVec4::splat(1.05),
        })
    }

    #[test]
    fn test_cpu_wave_cascade_and_adjoint_fd_parity() {
        let num_frames = 300_usize;
        let num_quads = 10_usize;
        let num_stems = 1_usize;
        let mut base_in = vec![[0.0_f32; 4]; num_quads * num_frames * CORE_INPUT_VEC4_STRIDE];
        for q in 0..num_quads {
            for t in 0..num_frames {
                let p = (t as f32) * 0.055 + (q as f32) * 0.27;
                let b = (q * num_frames + t) * CORE_INPUT_VEC4_STRIDE;
                base_in[b] = [0.25 * p.sin(), 0.2 * p.cos(), 0.15 * (0.7 * p).sin(), 0.1];
                base_in[b + 1] = [0.2 * p.cos(), -0.18 * p.sin(), 0.12 * p.sin(), -0.09];
            }
        }
        let params: Vec<[f32; 4]> = (0..num_quads).flat_map(test_quad_params).collect();
        let w = [[0.08_f32, -0.02, 0.01, 0.03]; 4];
        let desc = [
            pack_tile_descriptor(0, 1, 0, 1, &w, &w, &w),
            pack_tile_descriptor(4, 5, 0, 1, &w, &w, &w),
            pack_tile_descriptor(1, 2, 1, 2, &w, &w, &w),
            pack_tile_descriptor(2, 3, 2, 3, &w, &w, &w),
        ]
        .concat();

        let fwd = run_wave_core_cascade_cpu(&WaveCoreCascadeInput {
            num_frames,
            num_quads,
            num_stems,
            active_tiles: 4,
            write_checkpoints: true,
            fixed_point_scan: false,
            soft_rect_eps: SOFT_RECT_EPS,
            tiny_crossing_eps: TINY_CROSSING_EPS,
            base_core_inputs: &base_in,
            quad_params: &params,
            tile_descriptors: &desc,
        })
        .unwrap();

        let dl_feat = vec![[0.15_f32, -0.1, 0.08, -0.05]; fwd.feature_outputs.len()];
        let adj = run_wave_core_adjoint_cpu(&WaveCoreAdjointInput {
            num_frames,
            num_quads,
            num_stems,
            active_tiles: 4,
            soft_rect_eps: SOFT_RECT_EPS,
            tiny_crossing_eps: TINY_CROSSING_EPS,
            core_inputs: &fwd.core_inputs,
            quad_params: &params,
            tile_checkpoints: &fwd.tile_checkpoints,
            d_loss_d_features: &dl_feat,
            feature_outputs: &fwd.feature_outputs,
            tile_descriptors: &desc,
        })
        .unwrap();
        assert_eq!(adj.tile_weight_grads.len(), 4 * TILE_WEIGHT_GRAD_FLOATS);

        // Central FD check on tile 0 weight w_odd[0][0] through full 4-wave causal cascade.
        let eps = 2.0e-3_f32;
        let eval_w = |delta: f32| -> f64 {
            let mut wm = w;
            wm[0][0] += delta;
            let d = [
                pack_tile_descriptor(0, 1, 0, 1, &wm, &w, &w),
                pack_tile_descriptor(4, 5, 0, 1, &w, &w, &w),
                pack_tile_descriptor(1, 2, 1, 2, &w, &w, &w),
                pack_tile_descriptor(2, 3, 2, 3, &w, &w, &w),
            ]
            .concat();
            let o = run_wave_core_cascade_cpu(&WaveCoreCascadeInput {
                num_frames,
                num_quads,
                num_stems,
                active_tiles: 4,
                write_checkpoints: false,
                fixed_point_scan: false,
                soft_rect_eps: SOFT_RECT_EPS,
                tiny_crossing_eps: TINY_CROSSING_EPS,
                base_core_inputs: &base_in,
                quad_params: &params,
                tile_descriptors: &d,
            })
            .unwrap();
            o.feature_outputs
                .iter()
                .zip(dl_feat.iter())
                .map(|(a, b)| {
                    (0..4)
                        .map(|k| f64::from(a[k]) * f64::from(b[k]))
                        .sum::<f64>()
                })
                .sum()
        };
        let fd = (eval_w(eps) - eval_w(-eps)) / f64::from(2.0 * eps);
        let got = f64::from(adj.tile_weight_grads[0]);
        assert!(
            (got - fd).abs() <= 5.0e-3 * fd.abs().max(1.0),
            "wave cascade/adjoint tile weight FD mismatch: got={got} fd={fd}"
        );

        // Bit-exact `0 ULP` parity for parallel-threshold (`num_frames >= 2_048`) wave-into paths
        // and `run_tile_mix_{forward,pullback}_in_place` + `tree_sum_f32` stack reduction.
        let n_big = 2_048_usize;
        let big_in: Vec<[f32; 4]> = (0..num_quads * n_big * CORE_INPUT_VEC4_STRIDE)
            .map(|i| {
                let ph = (i as f32) * 0.031;
                [0.2 * ph.sin(), -0.15 * ph.cos(), 0.1 * ph.sin(), 0.05]
            })
            .collect();
        let big_fwd = run_wave_core_cascade_cpu(&WaveCoreCascadeInput {
            num_frames: n_big,
            num_quads,
            num_stems: 1,
            active_tiles: 4,
            write_checkpoints: true,
            fixed_point_scan: false,
            soft_rect_eps: SOFT_RECT_EPS,
            tiny_crossing_eps: TINY_CROSSING_EPS,
            base_core_inputs: &big_in,
            quad_params: &params,
            tile_descriptors: &desc,
        })
        .unwrap();
        let big_fwd_no_ckpt = run_wave_core_cascade_cpu(&WaveCoreCascadeInput {
            num_frames: n_big,
            num_quads,
            num_stems: 1,
            active_tiles: 4,
            write_checkpoints: false,
            fixed_point_scan: false,
            soft_rect_eps: SOFT_RECT_EPS,
            tiny_crossing_eps: TINY_CROSSING_EPS,
            base_core_inputs: &big_in,
            quad_params: &params,
            tile_descriptors: &desc,
        })
        .unwrap();
        assert!(
            big_fwd
                .feature_outputs
                .iter()
                .zip(&big_fwd_no_ckpt.feature_outputs)
                .all(|(a, b)| (0..4).all(|k| a[k].to_bits() == b[k].to_bits()))
        );
        let big_dl = vec![[0.05_f32, -0.04, 0.03, -0.02]; big_fwd.feature_outputs.len()];
        let big_adj = run_wave_core_adjoint_cpu(&WaveCoreAdjointInput {
            num_frames: n_big,
            num_quads,
            num_stems: 1,
            active_tiles: 4,
            soft_rect_eps: SOFT_RECT_EPS,
            tiny_crossing_eps: TINY_CROSSING_EPS,
            core_inputs: &big_fwd.core_inputs,
            quad_params: &params,
            tile_checkpoints: &big_fwd.tile_checkpoints,
            d_loss_d_features: &big_dl,
            feature_outputs: &big_fwd.feature_outputs,
            tile_descriptors: &desc,
        })
        .unwrap();
        assert_eq!(big_adj.tile_weight_grads.len(), 4 * TILE_WEIGHT_GRAD_FLOATS);
    }
}
