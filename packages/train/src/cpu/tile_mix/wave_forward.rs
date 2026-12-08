//! Deterministic CPU reference for wave-batched forward cascade (`FrontSvfPreBank` +
//! `Waves 0..=3` + `tile_mix(0)`) with chunk-boundary continuity
//! (`ref[train.pipeline.webgpu-scans-and-ozaki]`).

use dnam_kernels::SONA_V4_FRONT_SVF_SLOTS;

use crate::cpu::core_and_adjoint::run_fused_core_scan_wave_into;
use crate::error::TrainError;
use crate::gpu::abi::{
    BLOCK_IDX_DIRECT_LINEAR, CORE_INPUT_VEC4_STRIDE, FEATURE_VEC4_STRIDE,
    FUSED_FLAG_FIXED_POINT_SCAN, FusedScanUniforms, QUAD_PARAMS_VEC4_STRIDE, TILE_CKPT_VEC4_STRIDE,
    TILE_DESC_VEC4_STRIDE, TILE_FRAMES, TILE_MIX_DIR_FORWARD, TileMixUniforms, block_quad_count,
};
use crate::runner::types::{
    FusedCoreScanInput, WaveCoreCascadeInput, WaveCoreCascadeOutput, front_svf_count_for_quads,
};

use super::direct_ops::run_tile_mix_forward_in_place;

fn build_padded_seed_ckpts(
    seed_opt: Option<&[[f32; 4]]>,
    total_q: usize,
    local_tiles: usize,
    context: &'static str,
) -> Result<Option<Vec<[f32; 4]>>, TrainError> {
    let Some(seed) = seed_opt else {
        return Ok(None);
    };
    let need = total_q * TILE_CKPT_VEC4_STRIDE;
    if seed.len() < need {
        return Err(TrainError::InvalidDimensions {
            context,
            expected: need,
            actual: seed.len(),
        });
    }
    let mut out = vec![[0.0_f32; 4]; total_q * local_tiles * TILE_CKPT_VEC4_STRIDE];
    for q in 0..total_q {
        let src_s = q * TILE_CKPT_VEC4_STRIDE;
        let dst_s = (q * local_tiles + 1) * TILE_CKPT_VEC4_STRIDE;
        out[dst_s..dst_s + TILE_CKPT_VEC4_STRIDE]
            .copy_from_slice(&seed[src_s..src_s + TILE_CKPT_VEC4_STRIDE]);
    }
    Ok(Some(out))
}

fn extract_exit_ckpt(
    all_ckpts: &[[f32; 4]],
    total_q: usize,
    local_tiles: usize,
    exit_tile: usize,
) -> Vec<[f32; 4]> {
    let mut out = vec![[0.0_f32; 4]; total_q * TILE_CKPT_VEC4_STRIDE];
    for q in 0..total_q {
        let src_s = (q * local_tiles + exit_tile) * TILE_CKPT_VEC4_STRIDE;
        let dst_s = q * TILE_CKPT_VEC4_STRIDE;
        if src_s + TILE_CKPT_VEC4_STRIDE <= all_ckpts.len() {
            out[dst_s..dst_s + TILE_CKPT_VEC4_STRIDE]
                .copy_from_slice(&all_ckpts[src_s..src_s + TILE_CKPT_VEC4_STRIDE]);
        }
    }
    out
}

fn pad_stem_frames(
    src: &[[f32; 4]],
    total_q: usize,
    num_frames: usize,
    local_frames: usize,
    lead_pad: usize,
    stride: usize,
) -> Vec<[f32; 4]> {
    let mut dst = vec![[0.0_f32; 4]; total_q * local_frames * stride];
    for q in 0..total_q {
        let src_off = q * num_frames * stride;
        let dst_off = (q * local_frames + lead_pad) * stride;
        let cnt = num_frames * stride;
        dst[dst_off..dst_off + cnt].copy_from_slice(&src[src_off..src_off + cnt]);
    }
    dst
}

fn strip_pad_frames(
    src: &[[f32; 4]],
    total_q: usize,
    local_frames: usize,
    lead_pad: usize,
    chunk_frames: usize,
    stride: usize,
) -> Vec<[f32; 4]> {
    let mut out = vec![[0.0_f32; 4]; total_q * chunk_frames * stride];
    for q in 0..total_q {
        let src_off = (q * local_frames + lead_pad) * stride;
        let dst_off = q * chunk_frames * stride;
        let cnt = chunk_frames * stride;
        out[dst_off..dst_off + cnt].copy_from_slice(&src[src_off..src_off + cnt]);
    }
    out
}

fn strip_pad_ckpts(
    src: &[[f32; 4]],
    total_q: usize,
    local_tiles: usize,
    tile_off: usize,
    chunk_tiles: usize,
) -> Vec<[f32; 4]> {
    let mut out = vec![[0.0_f32; 4]; total_q * chunk_tiles * TILE_CKPT_VEC4_STRIDE];
    for q in 0..total_q {
        let src_off = (q * local_tiles + tile_off) * TILE_CKPT_VEC4_STRIDE;
        let dst_off = q * chunk_tiles * TILE_CKPT_VEC4_STRIDE;
        let cnt = chunk_tiles * TILE_CKPT_VEC4_STRIDE;
        out[dst_off..dst_off + cnt].copy_from_slice(&src[src_off..src_off + cnt]);
    }
    out
}

/// Deterministic CPU reference matching [`WaveCoreCascadeInput`] (`FrontSvfPreBank` + `Waves 0..=3` + `tile_mix(0)`).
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
    let need_in = total_q * num_frames * CORE_INPUT_VEC4_STRIDE;
    let need_params = total_q * QUAD_PARAMS_VEC4_STRIDE;
    let need_desc = active_tiles * TILE_DESC_VEC4_STRIDE;
    if input.base_core_inputs.len() < need_in || input.quad_params.len() < need_params {
        return Err(TrainError::InvalidDimensions {
            context: "run_wave_core_cascade_cpu(buffers)",
            expected: need_in,
            actual: input.base_core_inputs.len(),
        });
    }
    if input.tile_descriptors.len() < need_desc {
        return Err(TrainError::InvalidDimensions {
            context: "run_wave_core_cascade_cpu(tile_descriptors)",
            expected: need_desc,
            actual: input.tile_descriptors.len(),
        });
    }

    let num_front = front_svf_count_for_quads(num_quads).min(3);
    let total_front = num_stems * num_front;
    if let Some(fp) = input.front_svf_params {
        let need_fp = total_front * QUAD_PARAMS_VEC4_STRIDE;
        if fp.len() < need_fp {
            return Err(TrainError::InvalidDimensions {
                context: "run_wave_core_cascade_cpu(front_svf_params)",
                expected: need_fp,
                actual: fp.len(),
            });
        }
    }

    let chunk_tiles = num_frames.div_ceil(TILE_FRAMES);
    let tile_off = usize::from(input.has_prev);
    let lead_pad = if input.has_prev { TILE_FRAMES } else { 0 };
    let tail_pad = usize::from(input.has_next);
    let local_frames = lead_pad + num_frames + tail_pad;
    let local_tiles = tile_off + chunk_tiles + tail_pad;
    let fp_flag = if input.fixed_point_scan {
        FUSED_FLAG_FIXED_POINT_SCAN
    } else {
        0
    };

    let mut local_in = pad_stem_frames(
        input.base_core_inputs,
        total_q,
        num_frames,
        local_frames,
        lead_pad,
        CORE_INPUT_VEC4_STRIDE,
    );

    let (front_svf_inputs, front_svf_checkpoints, front_svf_outputs, front_exit_ckpt) =
        if let Some(f_params) = input.front_svf_params {
            let mut local_front_in =
                vec![[0.0_f32; 4]; total_front * local_frames * CORE_INPUT_VEC4_STRIDE];
            for stem in 0..num_stems {
                for (fi, &cq) in SONA_V4_FRONT_SVF_SLOTS[..num_front].iter().enumerate() {
                    let src_off = ((stem * num_quads + cq) * local_frames + lead_pad)
                        * CORE_INPUT_VEC4_STRIDE;
                    let dst_off = ((stem * num_front + fi) * local_frames + lead_pad)
                        * CORE_INPUT_VEC4_STRIDE;
                    let cnt = num_frames * CORE_INPUT_VEC4_STRIDE;
                    local_front_in[dst_off..dst_off + cnt]
                        .copy_from_slice(&local_in[src_off..src_off + cnt]);
                }
            }
            let front_seed_padded = if input.has_prev {
                build_padded_seed_ckpts(
                    input.front_seed_ckpt,
                    total_front,
                    local_tiles,
                    "run_wave_core_cascade_cpu(front_seed_ckpt)",
                )?
            } else {
                None
            };
            let need_front_ckpt = input.write_checkpoints || input.has_next;
            let mut local_front_ckpts = if need_front_ckpt {
                vec![[0.0_f32; 4]; total_front * local_tiles * TILE_CKPT_VEC4_STRIDE]
            } else {
                Vec::new()
            };
            let mut local_front_feats =
                vec![[0.0_f32; 4]; total_front * local_frames * FEATURE_VEC4_STRIDE];
            run_fused_core_scan_wave_into(
                &FusedCoreScanInput {
                    uniforms: FusedScanUniforms {
                        num_frames: local_frames as u32,
                        num_tiles: local_tiles as u32,
                        num_quads: num_front as u32,
                        num_stems: num_stems as u32,
                        tile_start: tile_off as u32,
                        soft_rect_eps: input.soft_rect_eps,
                        tiny_crossing_eps: input.tiny_crossing_eps,
                        block_idx: BLOCK_IDX_DIRECT_LINEAR | fp_flag,
                    },
                    core_inputs: &local_front_in,
                    quad_params: &f_params[..total_front * QUAD_PARAMS_VEC4_STRIDE],
                    initial_checkpoints: front_seed_padded.as_deref(),
                },
                need_front_ckpt.then_some(local_front_ckpts.as_mut_slice()),
                &mut local_front_feats,
            )?;

            for stem in 0..num_stems {
                for (fi, &cq) in SONA_V4_FRONT_SVF_SLOTS[..num_front].iter().enumerate() {
                    for t in 0..num_frames {
                        let f_base = ((stem * num_front + fi) * local_frames + lead_pad + t)
                            * FEATURE_VEC4_STRIDE;
                        let in_base = ((stem * num_quads + cq) * local_frames + lead_pad + t)
                            * CORE_INPUT_VEC4_STRIDE;
                        local_in[in_base] = local_front_feats[f_base + 2];
                        local_in[in_base + 1] = local_front_feats[f_base + 3];
                    }
                }
            }
            let f_exit = if input.has_next {
                extract_exit_ckpt(
                    &local_front_ckpts,
                    total_front,
                    local_tiles,
                    tile_off + chunk_tiles,
                )
            } else {
                Vec::new()
            };
            let (f_in, f_ckpt, f_feat) = if input.write_checkpoints {
                (
                    strip_pad_frames(
                        &local_front_in,
                        total_front,
                        local_frames,
                        lead_pad,
                        num_frames,
                        CORE_INPUT_VEC4_STRIDE,
                    ),
                    strip_pad_ckpts(
                        &local_front_ckpts,
                        total_front,
                        local_tiles,
                        tile_off,
                        chunk_tiles,
                    ),
                    strip_pad_frames(
                        &local_front_feats,
                        total_front,
                        local_frames,
                        lead_pad,
                        num_frames,
                        FEATURE_VEC4_STRIDE,
                    ),
                )
            } else {
                (Vec::new(), Vec::new(), Vec::new())
            };
            (f_in, f_ckpt, f_feat, f_exit)
        } else {
            (Vec::new(), Vec::new(), Vec::new(), Vec::new())
        };

    let wave_seed_padded = if input.has_prev {
        build_padded_seed_ckpts(
            input.wave_seed_ckpt,
            total_q,
            local_tiles,
            "run_wave_core_cascade_cpu(wave_seed_ckpt)",
        )?
    } else {
        None
    };

    let mut local_feats = vec![[0.0_f32; 4]; total_q * local_frames * FEATURE_VEC4_STRIDE];
    let need_wave_ckpt = input.write_checkpoints || input.has_next;
    let mut local_ckpts = if need_wave_ckpt {
        vec![[0.0_f32; 4]; total_q * local_tiles * TILE_CKPT_VEC4_STRIDE]
    } else {
        Vec::new()
    };

    for block_idx in 0..4_u32 {
        let wg_x = block_quad_count(block_idx as usize, num_quads);
        if wg_x == 0 {
            continue;
        }
        if block_idx > 0 && active_tiles > 0 {
            run_tile_mix_forward_in_place(
                &TileMixUniforms {
                    num_frames: local_frames as u32,
                    num_tiles: local_tiles as u32,
                    num_active_tiles: active_tiles as u32,
                    dir_mode: TILE_MIX_DIR_FORWARD,
                    num_stems: num_stems as u32,
                    block_wave: block_idx,
                    num_quads: num_quads as u32,
                    _pad1: 0,
                },
                &mut local_in,
                input.tile_descriptors,
                &local_feats,
            )?;
        }
        let ckpt_opt = need_wave_ckpt.then_some(local_ckpts.as_mut_slice());
        run_fused_core_scan_wave_into(
            &FusedCoreScanInput {
                uniforms: FusedScanUniforms {
                    num_frames: local_frames as u32,
                    num_tiles: local_tiles as u32,
                    num_quads: num_quads as u32,
                    num_stems: num_stems as u32,
                    tile_start: tile_off as u32,
                    soft_rect_eps: input.soft_rect_eps,
                    tiny_crossing_eps: input.tiny_crossing_eps,
                    block_idx: block_idx | fp_flag,
                },
                core_inputs: &local_in,
                quad_params: input.quad_params,
                initial_checkpoints: wave_seed_padded.as_deref(),
            },
            ckpt_opt,
            &mut local_feats,
        )?;
    }

    let wave_exit_ckpt = if input.has_next {
        extract_exit_ckpt(&local_ckpts, total_q, local_tiles, tile_off + chunk_tiles)
    } else {
        Vec::new()
    };
    let core_inputs = if input.write_checkpoints {
        strip_pad_frames(
            &local_in,
            total_q,
            local_frames,
            lead_pad,
            num_frames,
            CORE_INPUT_VEC4_STRIDE,
        )
    } else {
        Vec::new()
    };
    let tile_checkpoints = if input.write_checkpoints {
        strip_pad_ckpts(&local_ckpts, total_q, local_tiles, tile_off, chunk_tiles)
    } else {
        Vec::new()
    };
    let feature_outputs = strip_pad_frames(
        &local_feats,
        total_q,
        local_frames,
        lead_pad,
        num_frames,
        FEATURE_VEC4_STRIDE,
    );

    Ok(WaveCoreCascadeOutput {
        core_inputs,
        tile_checkpoints,
        feature_outputs,
        front_svf_inputs,
        front_svf_checkpoints,
        front_svf_outputs,
        front_exit_ckpt,
        wave_exit_ckpt,
    })
}
