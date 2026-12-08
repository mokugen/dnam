//! Wave-batched forward cascade (`FrontSvfPreBank` + `Waves 0..=3` + `tile_mix_fwd_adj(0)`)
//! executing inside [`super::super::GpuTrainArena`] with automatic `<= 2,048`-frame chunked
//! streaming and cross-chunk continuity (`ref[train.pipeline.webgpu-scans-and-ozaki]`).

mod budget;
mod front_svf;

use core::mem::size_of_val;

use zerocopy::IntoBytes;

use super::super::super::abi::{
    CORE_INPUT_VEC4_STRIDE, FEATURE_VEC4_STRIDE, FUSED_FLAG_FIXED_POINT_SCAN, FusedScanUniforms,
    QUAD_PARAMS_VEC4_STRIDE, TILE_CKPT_VEC4_STRIDE, TILE_DESC_VEC4_STRIDE, TILE_FRAMES,
    TILE_MIX_DIR_FORWARD, TileMixUniforms, block_quad_count,
};
use super::super::super::dispatch::read_vec4_vec;
use super::super::super::shaders::KernelId;
use super::super::{
    ArenaLimits, GpuTrainArena, aligned_upload, create_and_record_pass, encode_readback_copy,
    finish_readbacks,
};
use super::chunking::{
    StemFrameSpan, WAVE_METAL_CHUNK_MAX_FRAMES, build_front_copy_descriptors, choose_stream_frames,
    slice_stem_frame_chunk, store_stem_frame_chunk, validate_descriptors,
};
use crate::error::TrainError;
use crate::runner::types::{
    WaveCoreCascadeInput, WaveCoreCascadeOutput, front_svf_count_for_quads,
};
use budget::{CascadeChunkSpec, cascade_chunk_fits};
use front_svf::{
    FrontCascadePass, FrontCascadePrepare, build_local_seed_ckpts, init_carry_from_seed,
    prepare_front_cascade_gpu, record_front_cascade_passes,
};

/// Executes `FrontSvfPreBank` + all 4 waves (`Waves 0..=3` + `tile_mix_fwd_adj(0)`) inside [`GpuTrainArena`].
pub(in super::super) fn run_wave_core_cascade(
    arena: &GpuTrainArena,
    input: &WaveCoreCascadeInput<'_>,
) -> Result<WaveCoreCascadeOutput, TrainError> {
    let num_frames = input.num_frames;
    let num_quads = input.num_quads;
    let num_stems = input.num_stems;
    let active_tiles = input.active_tiles;
    if num_frames == 0 || num_stems == 0 || !(1..=10).contains(&num_quads) {
        return Err(TrainError::InvalidDimensions {
            context: "run_wave_core_cascade",
            expected: 1,
            actual: 0,
        });
    }
    let total_q = num_stems * num_quads;
    let num_tiles = num_frames.div_ceil(TILE_FRAMES);
    if input.base_core_inputs.len() < total_q * num_frames * CORE_INPUT_VEC4_STRIDE
        || input.quad_params.len() < total_q * QUAD_PARAMS_VEC4_STRIDE
    {
        return Err(TrainError::InvalidDimensions {
            context: "run_wave_core_cascade(buffers)",
            expected: total_q * num_frames * CORE_INPUT_VEC4_STRIDE,
            actual: input.base_core_inputs.len(),
        });
    }
    validate_descriptors(
        input.tile_descriptors,
        active_tiles,
        "run_wave_core_cascade(tile_descriptors)",
    )?;
    let num_front = front_svf_count_for_quads(num_quads).min(3);
    let total_front = num_stems * num_front;
    let has_front = input.front_svf_params.is_some();
    if let Some(fp) = input.front_svf_params {
        let need_fp = total_front * QUAD_PARAMS_VEC4_STRIDE;
        if fp.len() < need_fp {
            return Err(TrainError::InvalidDimensions {
                context: "run_wave_core_cascade(front_svf_params)",
                expected: need_fp,
                actual: fp.len(),
            });
        }
    }

    let ctx = arena.context();
    let cap = ctx.max_storage_binding_bytes();
    let budget = arena.total_budget_bytes();
    let limits = ArenaLimits {
        cap_bytes: cap,
        budget_bytes: budget,
    };
    let pipe_scan = ctx.pipeline(KernelId::FusedCoreScan256);
    let pipe_mix = ctx.pipeline(KernelId::TileMixFwdAdj);
    let dev = ctx.device();
    let queue = ctx.queue();
    let mut st_guard = arena.lock_state();
    let stream_cap = WAVE_METAL_CHUNK_MAX_FRAMES;
    let resident = num_frames <= stream_cap
        && cascade_chunk_fits(
            &st_guard,
            CascadeChunkSpec {
                num_stems,
                num_quads,
                chunk_frames: num_frames,
                active_tiles,
                write_checkpoints: input.write_checkpoints,
                has_prev: input.has_prev,
                has_next: input.has_next,
                has_front,
            },
            limits,
        );
    let (stem_group, block_frames) = if resident {
        (num_stems, num_frames)
    } else {
        let bf = choose_stream_frames(stream_cap, num_frames, |f| {
            let cf = f.min(num_frames);
            let multi = num_frames > cf;
            cascade_chunk_fits(
                &st_guard,
                CascadeChunkSpec {
                    num_stems: 1,
                    num_quads,
                    chunk_frames: cf,
                    active_tiles,
                    write_checkpoints: input.write_checkpoints,
                    has_prev: input.has_prev || multi,
                    has_next: input.has_next || multi,
                    has_front,
                },
                limits,
            )
        });
        (1, bf)
    };

    let need_in_rb = input.write_checkpoints;
    let mut out_in = if need_in_rb {
        vec![[0.0_f32; 4]; total_q * num_frames * CORE_INPUT_VEC4_STRIDE]
    } else {
        Vec::new()
    };
    let mut out_feat = vec![[0.0_f32; 4]; total_q * num_frames * FEATURE_VEC4_STRIDE];
    let mut out_ckpt = if input.write_checkpoints {
        vec![[0.0_f32; 4]; total_q * num_tiles * TILE_CKPT_VEC4_STRIDE]
    } else {
        Vec::new()
    };
    let mut out_front_in = if has_front && input.write_checkpoints {
        vec![[0.0_f32; 4]; total_front * num_frames * CORE_INPUT_VEC4_STRIDE]
    } else {
        Vec::new()
    };
    let mut out_front_ckpt = if has_front && input.write_checkpoints {
        vec![[0.0_f32; 4]; total_front * num_tiles * TILE_CKPT_VEC4_STRIDE]
    } else {
        Vec::new()
    };
    let mut out_front_feat = if has_front && input.write_checkpoints {
        vec![[0.0_f32; 4]; total_front * num_frames * FEATURE_VEC4_STRIDE]
    } else {
        Vec::new()
    };
    let mut out_front_exit_ckpt = if has_front && input.has_next {
        vec![[0.0_f32; 4]; total_front * TILE_CKPT_VEC4_STRIDE]
    } else {
        Vec::new()
    };
    let mut out_wave_exit_ckpt = if input.has_next {
        vec![[0.0_f32; 4]; total_q * TILE_CKPT_VEC4_STRIDE]
    } else {
        Vec::new()
    };

    let fp_flag = if input.fixed_point_scan {
        FUSED_FLAG_FIXED_POINT_SCAN
    } else {
        0
    };
    let front_copy_desc = if has_front {
        build_front_copy_descriptors(num_front)
    } else {
        Vec::new()
    };

    for stem_start in (0..num_stems).step_by(stem_group) {
        let cur_stems = (num_stems - stem_start).min(stem_group);
        let cur_q = cur_stems * num_quads;
        let cur_front = cur_stems * num_front;
        let p_off = stem_start * num_quads * QUAD_PARAMS_VEC4_STRIDE;
        let sub_params = &input.quad_params[p_off..p_off + cur_q * QUAD_PARAMS_VEC4_STRIDE];
        let mut carry_ckpt = if input.has_prev {
            init_carry_from_seed(
                input.wave_seed_ckpt,
                stem_start * num_quads,
                cur_q,
                "run_wave_core_cascade(wave_seed_ckpt)",
            )?
        } else {
            vec![[0.0_f32; 4]; cur_q * TILE_CKPT_VEC4_STRIDE]
        };
        let mut carry_front_ckpt = if has_front {
            if input.has_prev {
                init_carry_from_seed(
                    input.front_seed_ckpt,
                    stem_start * num_front,
                    cur_front,
                    "run_wave_core_cascade(front_seed_ckpt)",
                )?
            } else {
                vec![[0.0_f32; 4]; cur_front * TILE_CKPT_VEC4_STRIDE]
            }
        } else {
            Vec::new()
        };
        let mut frame_start = 0_usize;

        while frame_start < num_frames {
            let chunk_frames = (num_frames - frame_start).min(block_frames);
            let chunk_tiles = chunk_frames.div_ceil(TILE_FRAMES);
            let sub_has_prev = input.has_prev || frame_start > 0;
            let sub_has_next = input.has_next || (frame_start + chunk_frames < num_frames);
            let lead_pad = if sub_has_prev { TILE_FRAMES } else { 0 };
            let tail_pad = usize::from(sub_has_next);
            let local_frames = lead_pad + chunk_frames + tail_pad;
            let local_tiles = usize::from(sub_has_prev) + chunk_tiles + tail_pad;

            let span_in = StemFrameSpan {
                stem_start,
                cur_stems,
                num_quads,
                total_frames: num_frames,
                frame_start,
                chunk_frames,
                stride: CORE_INPUT_VEC4_STRIDE,
                lead_pad,
            };
            let local_in =
                slice_stem_frame_chunk(input.base_core_inputs, span_in, tail_pad, [0.0_f32; 4]);
            let seed_ckpts = if sub_has_prev {
                if input.has_prev && frame_start == 0 && input.wave_seed_ckpt.is_none() {
                    None
                } else {
                    Some(build_local_seed_ckpts(&carry_ckpt, cur_q, local_tiles))
                }
            } else {
                None
            };

            let in_bytes = size_of_val(local_in.as_slice());
            let feat_bytes = cur_q * local_frames * FEATURE_VEC4_STRIDE * 16;
            let ckpt_bytes = cur_q * local_tiles * TILE_CKPT_VEC4_STRIDE * 16;
            let need_ckpt_rb = input.write_checkpoints || sub_has_next;

            let st = &mut *st_guard;
            let b_in = st.core_inputs.ensure_storage(
                dev,
                in_bytes as u64,
                cap,
                budget,
                &mut st.allocated_bytes,
            )?;
            let b_params = st.quad_params.ensure_storage(
                dev,
                size_of_val(sub_params) as u64,
                cap,
                budget,
                &mut st.allocated_bytes,
            )?;
            let b_ckpt = st.tile_checkpoints.ensure_storage(
                dev,
                ckpt_bytes as u64,
                cap,
                budget,
                &mut st.allocated_bytes,
            )?;
            let b_feat = st.feature_outputs.ensure_storage(
                dev,
                feat_bytes as u64,
                cap,
                budget,
                &mut st.allocated_bytes,
            )?;
            let b_dummy =
                st.dummy_tiny
                    .ensure_storage(dev, 16, cap, budget, &mut st.allocated_bytes)?;
            let b_desc = if active_tiles == 0 {
                b_dummy.clone()
            } else {
                let s = &input.tile_descriptors[..active_tiles * TILE_DESC_VEC4_STRIDE];
                let b = st.tile_descriptors.ensure_storage(
                    dev,
                    size_of_val(s) as u64,
                    cap,
                    budget,
                    &mut st.allocated_bytes,
                )?;
                aligned_upload(queue, &b, s);
                b
            };

            aligned_upload(queue, &b_in, &local_in);
            aligned_upload(queue, &b_params, sub_params);
            if let Some(ref seed) = seed_ckpts {
                aligned_upload(queue, &b_ckpt, seed);
            }

            let front_gpu = if let Some(f_params) = input.front_svf_params {
                Some(prepare_front_cascade_gpu(
                    ctx,
                    st,
                    limits,
                    FrontCascadePrepare {
                        f_params,
                        num_front,
                        local_frames,
                        local_tiles,
                        sub_has_prev,
                        has_external_prev: input.has_prev,
                        frame_start,
                        has_external_seed: input.front_seed_ckpt.is_some(),
                        write_checkpoints: input.write_checkpoints,
                        local_in: &local_in,
                        carry_front_ckpt: &carry_front_ckpt,
                        front_copy_desc: &front_copy_desc,
                        span_in,
                    },
                    &mut out_front_in,
                )?)
            } else {
                None
            };

            let mut encoder = dev.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("arena_wave_cascade"),
            });
            if let Some(ref front) = front_gpu {
                record_front_cascade_passes(
                    dev,
                    &mut encoder,
                    &pipe_scan,
                    &pipe_mix,
                    front,
                    &FrontCascadePass {
                        num_front,
                        cur_stems,
                        num_quads,
                        local_frames,
                        local_tiles,
                        sub_has_prev,
                        fp_flag,
                        soft_rect_eps: input.soft_rect_eps,
                        tiny_crossing_eps: input.tiny_crossing_eps,
                        feat_bytes,
                        b_in: &b_in,
                        b_feat: &b_feat,
                        b_dummy: &b_dummy,
                    },
                );
            }

            if seed_ckpts.is_none() {
                encoder.clear_buffer(&b_ckpt, 0, Some(ckpt_bytes as u64));
            }
            encoder.clear_buffer(&b_feat, 0, Some(feat_bytes as u64));

            let last_active_block = (0..4_u32)
                .rfind(|&b| block_quad_count(b as usize, num_quads) > 0)
                .unwrap_or(0);
            for block_idx in 0..4_u32 {
                let wg_x = block_quad_count(block_idx as usize, num_quads);
                if wg_x == 0 {
                    continue;
                }
                if block_idx > 0 && active_tiles > 0 {
                    let mix_u = TileMixUniforms {
                        num_frames: local_frames as u32,
                        num_tiles: local_tiles as u32,
                        num_active_tiles: active_tiles as u32,
                        dir_mode: TILE_MIX_DIR_FORWARD,
                        num_stems: cur_stems as u32,
                        block_wave: block_idx,
                        num_quads: num_quads as u32,
                        _pad1: 0,
                    };
                    create_and_record_pass(
                        dev,
                        &mut encoder,
                        &pipe_mix,
                        "wave_mix_fwd",
                        (wg_x as u32, local_tiles as u32, cur_stems as u32),
                        mix_u.as_bytes(),
                        &[&b_in, &b_desc, &b_feat, &b_dummy, &b_dummy],
                    );
                }
                let scan_u = FusedScanUniforms {
                    num_frames: local_frames as u32,
                    num_tiles: local_tiles as u32,
                    num_quads: num_quads as u32,
                    num_stems: cur_stems as u32,
                    tile_start: u32::from(sub_has_prev),
                    soft_rect_eps: input.soft_rect_eps,
                    tiny_crossing_eps: input.tiny_crossing_eps,
                    block_idx: block_idx | fp_flag,
                };
                create_and_record_pass(
                    dev,
                    &mut encoder,
                    &pipe_scan,
                    "wave_fused_scan",
                    (wg_x as u32, 1, cur_stems as u32),
                    scan_u.as_bytes(),
                    &[&b_in, &b_params, &b_ckpt, &b_feat],
                );
                if block_idx < last_active_block && local_tiles > 4 {
                    let _ = finish_readbacks(ctx, encoder, Vec::new(), st)?;
                    encoder = dev.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("arena_wave_cascade"),
                    });
                }
            }

            let mut rbs = Vec::with_capacity(5);
            if need_in_rb {
                rbs.push(encode_readback_copy(
                    dev,
                    &mut encoder,
                    &b_in,
                    &mut st.readbacks[0],
                    in_bytes,
                    limits,
                    &mut st.allocated_bytes,
                )?);
            }
            rbs.push(encode_readback_copy(
                dev,
                &mut encoder,
                &b_feat,
                &mut st.readbacks[1],
                feat_bytes,
                limits,
                &mut st.allocated_bytes,
            )?);
            if need_ckpt_rb {
                rbs.push(encode_readback_copy(
                    dev,
                    &mut encoder,
                    &b_ckpt,
                    &mut st.readbacks[2],
                    ckpt_bytes,
                    limits,
                    &mut st.allocated_bytes,
                )?);
            }
            if let Some(ref front) = front_gpu {
                if need_ckpt_rb {
                    rbs.push(encode_readback_copy(
                        dev,
                        &mut encoder,
                        &front.bf_ckpt,
                        &mut st.readbacks[3],
                        front.f_ckpt_bytes,
                        limits,
                        &mut st.allocated_bytes,
                    )?);
                }
                if input.write_checkpoints {
                    rbs.push(encode_readback_copy(
                        dev,
                        &mut encoder,
                        &front.bf_feat,
                        &mut st.readbacks[4],
                        front.f_feat_bytes,
                        limits,
                        &mut st.allocated_bytes,
                    )?);
                }
            }

            let read = finish_readbacks(ctx, encoder, rbs, st)?;
            let mut rb_idx = 0_usize;
            if need_in_rb {
                let chunk_in = read_vec4_vec(&read[rb_idx])?;
                rb_idx += 1;
                store_stem_frame_chunk(&mut out_in, &chunk_in, span_in, local_frames);
            }
            let chunk_feat = read_vec4_vec(&read[rb_idx])?;
            rb_idx += 1;
            store_stem_frame_chunk(
                &mut out_feat,
                &chunk_feat,
                StemFrameSpan {
                    stride: FEATURE_VEC4_STRIDE,
                    ..span_in
                },
                local_frames,
            );

            let local_tile_off = usize::from(sub_has_prev);
            let tile_base = frame_start / TILE_FRAMES;
            if need_ckpt_rb {
                let chunk_ckpts = read_vec4_vec(&read[rb_idx])?;
                rb_idx += 1;
                let q_off = stem_start * num_quads;
                for ql in 0..cur_q {
                    if input.write_checkpoints {
                        let qg = q_off + ql;
                        let dst = (qg * num_tiles + tile_base) * TILE_CKPT_VEC4_STRIDE;
                        let src = (ql * local_tiles + local_tile_off) * TILE_CKPT_VEC4_STRIDE;
                        let cnt = chunk_tiles * TILE_CKPT_VEC4_STRIDE;
                        out_ckpt[dst..dst + cnt].copy_from_slice(&chunk_ckpts[src..src + cnt]);
                    }
                    if sub_has_next {
                        let exit_src = (ql * local_tiles + local_tile_off + chunk_tiles)
                            * TILE_CKPT_VEC4_STRIDE;
                        let carry_dst = ql * TILE_CKPT_VEC4_STRIDE;
                        carry_ckpt[carry_dst..carry_dst + TILE_CKPT_VEC4_STRIDE].copy_from_slice(
                            &chunk_ckpts[exit_src..exit_src + TILE_CKPT_VEC4_STRIDE],
                        );
                    }
                }
            }
            if has_front {
                if need_ckpt_rb {
                    let f_ckpts = read_vec4_vec(&read[rb_idx])?;
                    rb_idx += 1;
                    let f_off = stem_start * num_front;
                    for ql in 0..cur_front {
                        if input.write_checkpoints {
                            let qg = f_off + ql;
                            let dst = (qg * num_tiles + tile_base) * TILE_CKPT_VEC4_STRIDE;
                            let src = (ql * local_tiles + local_tile_off) * TILE_CKPT_VEC4_STRIDE;
                            let cnt = chunk_tiles * TILE_CKPT_VEC4_STRIDE;
                            out_front_ckpt[dst..dst + cnt]
                                .copy_from_slice(&f_ckpts[src..src + cnt]);
                        }
                        if sub_has_next {
                            let exit_src = (ql * local_tiles + local_tile_off + chunk_tiles)
                                * TILE_CKPT_VEC4_STRIDE;
                            let carry_dst = ql * TILE_CKPT_VEC4_STRIDE;
                            carry_front_ckpt[carry_dst..carry_dst + TILE_CKPT_VEC4_STRIDE]
                                .copy_from_slice(
                                    &f_ckpts[exit_src..exit_src + TILE_CKPT_VEC4_STRIDE],
                                );
                        }
                    }
                }
                if input.write_checkpoints {
                    let f_feat = read_vec4_vec(&read[rb_idx])?;
                    store_stem_frame_chunk(
                        &mut out_front_feat,
                        &f_feat,
                        StemFrameSpan {
                            num_quads: num_front,
                            stride: FEATURE_VEC4_STRIDE,
                            ..span_in
                        },
                        local_frames,
                    );
                }
            }
            frame_start += chunk_frames;
        }

        if input.has_next {
            let dst_w = stem_start * num_quads * TILE_CKPT_VEC4_STRIDE;
            out_wave_exit_ckpt[dst_w..dst_w + cur_q * TILE_CKPT_VEC4_STRIDE]
                .copy_from_slice(&carry_ckpt);
            if has_front {
                let dst_f = stem_start * num_front * TILE_CKPT_VEC4_STRIDE;
                out_front_exit_ckpt[dst_f..dst_f + cur_front * TILE_CKPT_VEC4_STRIDE]
                    .copy_from_slice(&carry_front_ckpt);
            }
        }
    }
    drop(st_guard);

    Ok(WaveCoreCascadeOutput {
        core_inputs: out_in,
        tile_checkpoints: out_ckpt,
        feature_outputs: out_feat,
        front_svf_inputs: out_front_in,
        front_svf_checkpoints: out_front_ckpt,
        front_svf_outputs: out_front_feat,
        front_exit_ckpt: out_front_exit_ckpt,
        wave_exit_ckpt: out_wave_exit_ckpt,
    })
}
