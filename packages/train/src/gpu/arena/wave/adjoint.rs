//! Wave-batched reverse BPTT adjoint (`Waves 3..=0` + `tile_mix_fwd_adj(1,2,3)` + optional
//! `FrontSvfPreBank` adjoint) inside [`super::super::GpuTrainArena`] with automatic `<= 2,048`-frame
//! chunked boundary streaming (`ref[train.pipeline.webgpu-scans-and-ozaki]`).

mod budget;
mod front_svf;

pub(in super::super) use budget::{AdjointChunkSpec, adjoint_chunk_fits};

use core::mem::{size_of, size_of_val};

use zerocopy::IntoBytes;

use super::super::super::abi::{
    AdjointScanUniforms, BLOCK_WAVE_ALL, CORE_INPUT_VEC4_STRIDE, EXIT_ADJ_BOUNDARY_VEC4_STRIDE,
    FEATURE_VEC4_STRIDE, QUAD_PARAMS_VEC4_STRIDE, TILE_ADJ_BOUNDARY_VEC4_STRIDE,
    TILE_CKPT_VEC4_STRIDE, TILE_DESC_VEC4_STRIDE, TILE_FRAMES, TILE_MIX_DIR_PARTIAL_WEIGHTS,
    TILE_MIX_DIR_PULLBACK, TILE_MIX_DIR_REDUCE_WEIGHTS, TILE_WEIGHT_GRAD_FLOATS, TileMixUniforms,
    block_quad_count,
};
use super::super::super::dispatch::{read_f32_vec, read_vec4_vec};
use super::super::super::shaders::KernelId;
use super::super::{
    ArenaLimits, GpuTrainArena, aligned_upload, create_and_record_pass, encode_readback_copy,
    finish_readbacks,
};
use super::chunking::{
    StemFrameSpan, WAVE_METAL_CHUNK_MAX_FRAMES, build_front_copy_descriptors, choose_stream_frames,
    slice_stem_frame_chunk, store_stem_frame_chunk,
};
use crate::error::TrainError;
use crate::runner::types::{WaveCoreAdjointInput, WaveCoreAdjointOutput};
use budget::validate_adjoint_inputs;
use front_svf::{
    FrontAdjointPass, assemble_crossbar_add, copy_entry_adj_to_exit_slot,
    prepare_front_adjoint_gpu, record_front_adjoint_passes,
};

/// Executes reverse waves (`Waves 3..=0` + `tile_mix_fwd_adj(1,2,3)` + optional `FrontSvfPreBank`)
/// inside [`GpuTrainArena`].
pub(in super::super) fn run_wave_core_adjoint(
    arena: &GpuTrainArena,
    input: &WaveCoreAdjointInput<'_>,
) -> Result<WaveCoreAdjointOutput, TrainError> {
    let (num_frames, num_quads, num_stems, num_front, has_front) = validate_adjoint_inputs(input)?;
    let active_tiles = input.active_tiles;
    let total_q = num_stems * num_quads;
    let total_front = num_stems * num_front;
    let num_tiles = num_frames.div_ceil(TILE_FRAMES);

    let ctx = arena.context();
    let cap = ctx.max_storage_binding_bytes();
    let budget = arena.total_budget_bytes();
    let limits = ArenaLimits {
        cap_bytes: cap,
        budget_bytes: budget,
    };
    let pipe_adj = ctx.pipeline(KernelId::AdjointScan256);
    let pipe_mix = ctx.pipeline(KernelId::TileMixFwdAdj);
    let dev = ctx.device();
    let queue = ctx.queue();
    // Hold arena lock from budget projection through all stem groups and reverse chunks so
    // non-wave allocations cannot invalidate chunk sizing and `st.exit_adj_wave[0..4]` stays intact.
    let mut st_guard = arena.lock_state();
    let resident = num_frames <= WAVE_METAL_CHUNK_MAX_FRAMES
        && adjoint_chunk_fits(
            &st_guard,
            AdjointChunkSpec {
                num_stems,
                num_quads,
                chunk_frames: num_frames,
                active_tiles,
                has_prev: input.has_prev,
                has_front,
            },
            cap,
            budget,
        );
    let (stem_group, block_frames) = if resident {
        (num_stems, num_frames)
    } else {
        let bf = choose_stream_frames(WAVE_METAL_CHUNK_MAX_FRAMES, num_frames, |f| {
            adjoint_chunk_fits(
                &st_guard,
                AdjointChunkSpec {
                    num_stems: 1,
                    num_quads,
                    chunk_frames: f.min(num_frames),
                    active_tiles,
                    has_prev: input.has_prev,
                    has_front,
                },
                cap,
                budget,
            )
        });
        (1, bf)
    };
    let num_chunks = num_frames.div_ceil(block_frames);

    let mut out_du = vec![[0.0_f32; 4]; total_q * num_frames * CORE_INPUT_VEC4_STRIDE];
    let mut out_pgrad = vec![[0.0_f32; 4]; total_q * num_tiles * QUAD_PARAMS_VEC4_STRIDE];
    let mut tw_acc = if active_tiles > 0 && !input.deferred_tile_partials {
        vec![0.0_f64; active_tiles * TILE_WEIGHT_GRAD_FLOATS]
    } else {
        Vec::new()
    };
    let mut out_tw_partials = if active_tiles > 0 && input.deferred_tile_partials {
        vec![0.0_f32; num_stems * active_tiles * num_tiles * TILE_WEIGHT_GRAD_FLOATS]
    } else {
        Vec::new()
    };
    let mut out_front_du = if has_front {
        vec![[0.0_f32; 4]; total_front * num_frames * CORE_INPUT_VEC4_STRIDE]
    } else {
        Vec::new()
    };
    let mut out_front_pgrad = if has_front {
        vec![[0.0_f32; 4]; total_front * num_tiles * QUAD_PARAMS_VEC4_STRIDE]
    } else {
        Vec::new()
    };
    let mut out_front_entry_adj = if has_front && input.has_prev {
        vec![[0.0_f32; 4]; total_front * EXIT_ADJ_BOUNDARY_VEC4_STRIDE]
    } else {
        Vec::new()
    };
    let mut out_wave_entry_adj: [Vec<[f32; 4]>; 4] = if input.has_prev {
        core::array::from_fn(|b| {
            vec![
                [0.0_f32; 4];
                num_stems * block_quad_count(b, num_quads) * EXIT_ADJ_BOUNDARY_VEC4_STRIDE
            ]
        })
    } else {
        Default::default()
    };
    let front_copy_desc = if has_front {
        build_front_copy_descriptors(num_front)
    } else {
        Vec::new()
    };

    for stem_start in (0..num_stems).step_by(stem_group) {
        let cur_stems = (num_stems - stem_start).min(stem_group);
        let cur_q = cur_stems * num_quads;
        let p_off = stem_start * num_quads * QUAD_PARAMS_VEC4_STRIDE;
        let sub_params = &input.quad_params[p_off..p_off + cur_q * QUAD_PARAMS_VEC4_STRIDE];

        for chunk_idx in (0..num_chunks).rev() {
            let frame_start = chunk_idx * block_frames;
            let chunk_frames = (num_frames - frame_start).min(block_frames);
            let chunk_tiles = chunk_frames.div_ceil(TILE_FRAMES);
            let tile_base = frame_start / TILE_FRAMES;
            let is_top_chunk = chunk_idx + 1 == num_chunks;
            let sub_has_prev = input.has_prev || (chunk_idx > 0);
            let read_entry_carries = chunk_idx == 0 && input.has_prev;

            let span_du = StemFrameSpan {
                stem_start,
                cur_stems,
                num_quads,
                total_frames: num_frames,
                frame_start,
                chunk_frames,
                stride: CORE_INPUT_VEC4_STRIDE,
                lead_pad: 0,
            };
            let span_feat = StemFrameSpan {
                stride: FEATURE_VEC4_STRIDE,
                ..span_du
            };
            let span_ckpt = StemFrameSpan {
                total_frames: num_tiles,
                frame_start: tile_base,
                chunk_frames: chunk_tiles,
                stride: TILE_CKPT_VEC4_STRIDE,
                ..span_du
            };
            let sub_in = slice_stem_frame_chunk(input.core_inputs, span_du, 0, [0.0_f32; 4]);
            let sub_dlf =
                slice_stem_frame_chunk(input.d_loss_d_features, span_feat, 0, [0.0_f32; 4]);
            let sub_feat =
                slice_stem_frame_chunk(input.feature_outputs, span_feat, 0, [0.0_f32; 4]);
            let sub_ckpt =
                slice_stem_frame_chunk(input.tile_checkpoints, span_ckpt, 0, [0.0_f32; 4]);

            let du_bytes = size_of_val(sub_in.as_slice());
            let dlf_bytes = size_of_val(sub_dlf.as_slice());
            let pgrad_bytes = cur_q * chunk_tiles * QUAD_PARAMS_VEC4_STRIDE * 16;
            let tw_floats = active_tiles * (1 + cur_stems * chunk_tiles) * TILE_WEIGHT_GRAD_FLOATS;
            let tw_bytes = tw_floats * size_of::<f32>();

            let st = &mut *st_guard;
            let b_in = st.core_inputs.ensure_storage(
                dev,
                du_bytes as u64,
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
                size_of_val(sub_ckpt.as_slice()) as u64,
                cap,
                budget,
                &mut st.allocated_bytes,
            )?;
            let b_dlf = st.d_loss_d_features.ensure_storage(
                dev,
                dlf_bytes as u64,
                cap,
                budget,
                &mut st.allocated_bytes,
            )?;
            let b_feat = st.feature_outputs.ensure_storage(
                dev,
                size_of_val(sub_feat.as_slice()) as u64,
                cap,
                budget,
                &mut st.allocated_bytes,
            )?;
            let b_du = st.d_loss_d_inputs.ensure_storage(
                dev,
                du_bytes as u64,
                cap,
                budget,
                &mut st.allocated_bytes,
            )?;
            let b_pgrad = st.param_grads.ensure_storage(
                dev,
                pgrad_bytes as u64,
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
            let b_tw = if active_tiles == 0 {
                b_dummy.clone()
            } else {
                st.tile_weight_grads.ensure_storage(
                    dev,
                    tw_bytes as u64,
                    cap,
                    budget,
                    &mut st.allocated_bytes,
                )?
            };

            let max_wg_x = (0..4_usize)
                .map(|b| block_quad_count(b, num_quads))
                .max()
                .unwrap_or(0);
            let max_slot7_bytes = (cur_stems
                * max_wg_x
                * (EXIT_ADJ_BOUNDARY_VEC4_STRIDE + chunk_tiles * TILE_ADJ_BOUNDARY_VEC4_STRIDE)
                * 16) as u64;
            let b_adj_b = st.tile_adj_boundaries.ensure_storage(
                dev,
                max_slot7_bytes,
                cap,
                budget,
                &mut st.allocated_bytes,
            )?;

            aligned_upload(queue, &b_in, &sub_in);
            aligned_upload(queue, &b_params, sub_params);
            aligned_upload(queue, &b_ckpt, &sub_ckpt);
            aligned_upload(queue, &b_dlf, &sub_dlf);
            aligned_upload(queue, &b_feat, &sub_feat);

            let mut wave_exit_bufs: [Option<wgpu::Buffer>; 4] = [None, None, None, None];
            let mut wave_seed_from_buf = [false; 4];
            for b in 0..4_usize {
                let wg_x = block_quad_count(b, num_quads);
                if wg_x == 0 {
                    continue;
                }
                let wave_count = cur_stems * wg_x;
                let exit_bytes = (wave_count * EXIT_ADJ_BOUNDARY_VEC4_STRIDE * 16) as u64;
                let b_exit = st.exit_adj_wave[b].ensure_storage(
                    dev,
                    exit_bytes,
                    cap,
                    budget,
                    &mut st.allocated_bytes,
                )?;
                if is_top_chunk {
                    if input.has_next
                        && let Some(we) = input.wave_exit_adj
                    {
                        let s = stem_start * wg_x * EXIT_ADJ_BOUNDARY_VEC4_STRIDE;
                        let cnt = wave_count * EXIT_ADJ_BOUNDARY_VEC4_STRIDE;
                        aligned_upload(queue, &b_exit, &we[b][s..s + cnt]);
                        wave_seed_from_buf[b] = true;
                    }
                } else {
                    wave_seed_from_buf[b] = true;
                }
                wave_exit_bufs[b] = Some(b_exit);
            }

            let front_gpu = if let Some(f_params) = input.front_svf_params {
                Some(prepare_front_adjoint_gpu(
                    ctx,
                    st,
                    limits,
                    input,
                    f_params,
                    &front_copy_desc,
                    span_du,
                    num_front,
                    num_tiles,
                    tile_base,
                    is_top_chunk,
                )?)
            } else {
                None
            };

            let mut encoder = dev.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("arena_wave_adjoint"),
            });
            encoder.clear_buffer(&b_du, 0, Some(du_bytes as u64));
            encoder.clear_buffer(&b_pgrad, 0, Some(pgrad_bytes as u64));

            for b in (0..4_usize).rev() {
                let wg_x = block_quad_count(b, num_quads);
                if wg_x == 0 {
                    continue;
                }
                if b < 3 && active_tiles > 0 {
                    let mix_u = TileMixUniforms {
                        num_frames: chunk_frames as u32,
                        num_tiles: chunk_tiles as u32,
                        num_active_tiles: active_tiles as u32,
                        dir_mode: TILE_MIX_DIR_PULLBACK,
                        num_stems: cur_stems as u32,
                        block_wave: b as u32,
                        num_quads: num_quads as u32,
                        _pad1: 0,
                    };
                    create_and_record_pass(
                        dev,
                        &mut encoder,
                        &pipe_mix,
                        "wave_mix_pullback",
                        (wg_x as u32, chunk_tiles as u32, cur_stems as u32),
                        mix_u.as_bytes(),
                        &[&b_du, &b_desc, &b_feat, &b_tw, &b_dlf],
                    );
                }

                let wave_count = cur_stems * wg_x;
                let exit_bytes = (wave_count * EXIT_ADJ_BOUNDARY_VEC4_STRIDE * 16) as u64;
                let tile_bound_bytes =
                    (wave_count * chunk_tiles * TILE_ADJ_BOUNDARY_VEC4_STRIDE * 16) as u64;
                let b_exit_b = wave_exit_bufs[b].as_ref().expect("allocated");
                if wave_seed_from_buf[b] {
                    encoder.copy_buffer_to_buffer(b_exit_b, 0, &b_adj_b, 0, exit_bytes);
                    if tile_bound_bytes > 0 {
                        encoder.clear_buffer(&b_adj_b, exit_bytes, Some(tile_bound_bytes));
                    }
                } else {
                    encoder.clear_buffer(b_exit_b, 0, Some(exit_bytes));
                    encoder.clear_buffer(&b_adj_b, 0, Some(exit_bytes + tile_bound_bytes));
                }

                let adj_bindings = [
                    &b_in, &b_params, &b_ckpt, &b_dlf, &b_du, &b_pgrad, &b_adj_b, &b_feat,
                ];
                for (pass_mode, wg_y) in
                    [(0_u32, chunk_tiles as u32), (1, 1), (2, chunk_tiles as u32)]
                {
                    let adj_u = AdjointScanUniforms {
                        num_frames: chunk_frames as u32,
                        num_tiles: chunk_tiles as u32,
                        num_quads: num_quads as u32,
                        num_stems: cur_stems as u32,
                        pass_mode,
                        soft_rect_eps: input.soft_rect_eps,
                        tiny_crossing_eps: input.tiny_crossing_eps,
                        block_idx: b as u32,
                    };
                    create_and_record_pass(
                        dev,
                        &mut encoder,
                        &pipe_adj,
                        "wave_adjoint_scan",
                        (wg_x as u32, wg_y, cur_stems as u32),
                        adj_u.as_bytes(),
                        &adj_bindings,
                    );
                }
                if sub_has_prev {
                    copy_entry_adj_to_exit_slot(&mut encoder, &b_adj_b, b_exit_b, wave_count);
                }
                if b > 0 && chunk_tiles > 8 {
                    let _ = finish_readbacks(ctx, encoder, Vec::new(), st)?;
                    encoder = dev.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("arena_wave_adjoint"),
                    });
                }
            }

            if let Some(ref front) = front_gpu {
                record_front_adjoint_passes(
                    dev,
                    &mut encoder,
                    &pipe_adj,
                    &pipe_mix,
                    front,
                    &FrontAdjointPass {
                        num_front,
                        cur_stems,
                        num_quads,
                        chunk_frames,
                        chunk_tiles,
                        sub_has_prev,
                        soft_rect_eps: input.soft_rect_eps,
                        tiny_crossing_eps: input.tiny_crossing_eps,
                        dlf_bytes,
                        b_du: &b_du,
                        b_dlf: &b_dlf,
                        b_adj_b: &b_adj_b,
                        b_dummy: &b_dummy,
                    },
                );
            }

            if active_tiles > 0 {
                encoder.clear_buffer(&b_tw, 0, Some(tw_bytes as u64));
                let u_part = TileMixUniforms {
                    num_frames: chunk_frames as u32,
                    num_tiles: chunk_tiles as u32,
                    num_active_tiles: active_tiles as u32,
                    dir_mode: TILE_MIX_DIR_PARTIAL_WEIGHTS,
                    num_stems: cur_stems as u32,
                    block_wave: BLOCK_WAVE_ALL,
                    num_quads: num_quads as u32,
                    _pad1: 0,
                };
                create_and_record_pass(
                    dev,
                    &mut encoder,
                    &pipe_mix,
                    "wave_mix_partials",
                    (active_tiles as u32, chunk_tiles as u32, cur_stems as u32),
                    u_part.as_bytes(),
                    &[&b_du, &b_desc, &b_feat, &b_tw, &b_dlf],
                );
                if !input.deferred_tile_partials {
                    let u_red = TileMixUniforms {
                        dir_mode: TILE_MIX_DIR_REDUCE_WEIGHTS,
                        ..u_part
                    };
                    create_and_record_pass(
                        dev,
                        &mut encoder,
                        &pipe_mix,
                        "wave_mix_reduce",
                        (active_tiles as u32, 1, 1),
                        u_red.as_bytes(),
                        &[&b_du, &b_desc, &b_feat, &b_tw, &b_dlf],
                    );
                }
            }

            let rb_du = encode_readback_copy(
                dev,
                &mut encoder,
                &b_du,
                &mut st.readbacks[0],
                du_bytes,
                limits,
                &mut st.allocated_bytes,
            )?;
            let rb_pg = encode_readback_copy(
                dev,
                &mut encoder,
                &b_pgrad,
                &mut st.readbacks[1],
                pgrad_bytes,
                limits,
                &mut st.allocated_bytes,
            )?;
            let mut rbs = vec![rb_du, rb_pg];
            if active_tiles > 0 {
                let tw_rb_bytes = if input.deferred_tile_partials {
                    tw_bytes
                } else {
                    active_tiles * TILE_WEIGHT_GRAD_FLOATS * size_of::<f32>()
                };
                rbs.push(encode_readback_copy(
                    dev,
                    &mut encoder,
                    &b_tw,
                    &mut st.readbacks[2],
                    tw_rb_bytes,
                    limits,
                    &mut st.allocated_bytes,
                )?);
            }
            if let Some(ref front) = front_gpu {
                rbs.push(encode_readback_copy(
                    dev,
                    &mut encoder,
                    &front.bf_du,
                    &mut st.readbacks[3],
                    front.f_du_bytes,
                    limits,
                    &mut st.allocated_bytes,
                )?);
                rbs.push(encode_readback_copy(
                    dev,
                    &mut encoder,
                    &front.bf_pgrad,
                    &mut st.readbacks[4],
                    front.f_pgrad_bytes,
                    limits,
                    &mut st.allocated_bytes,
                )?);
                if read_entry_carries {
                    rbs.push(encode_readback_copy(
                        dev,
                        &mut encoder,
                        &front.bf_exit,
                        &mut st.exit_adj_readbacks[4],
                        front.f_exit_bytes as usize,
                        limits,
                        &mut st.allocated_bytes,
                    )?);
                }
            }
            if read_entry_carries {
                for (b, exit_opt) in wave_exit_bufs.iter().enumerate() {
                    if let Some(b_exit_b) = exit_opt {
                        let wg_x = block_quad_count(b, num_quads);
                        let exit_bytes = cur_stems * wg_x * EXIT_ADJ_BOUNDARY_VEC4_STRIDE * 16;
                        rbs.push(encode_readback_copy(
                            dev,
                            &mut encoder,
                            b_exit_b,
                            &mut st.exit_adj_readbacks[b],
                            exit_bytes,
                            limits,
                            &mut st.allocated_bytes,
                        )?);
                    }
                }
            }

            let read = finish_readbacks(ctx, encoder, rbs, st)?;
            let chunk_du = read_vec4_vec(&read[0])?;
            let chunk_pg = read_vec4_vec(&read[1])?;
            store_stem_frame_chunk(&mut out_du, &chunk_du, span_du, chunk_frames);
            store_stem_frame_chunk(
                &mut out_pgrad,
                &chunk_pg,
                StemFrameSpan {
                    stride: QUAD_PARAMS_VEC4_STRIDE,
                    ..span_ckpt
                },
                chunk_tiles,
            );
            let mut rb_idx = 2_usize;
            if active_tiles > 0 {
                let tw_chunk = read_f32_vec(&read[rb_idx])?;
                rb_idx += 1;
                if input.deferred_tile_partials {
                    for s in 0..cur_stems {
                        for tile in 0..active_tiles {
                            for ft in 0..chunk_tiles {
                                let src_off =
                                    (active_tiles + (s * active_tiles + tile) * chunk_tiles + ft)
                                        * TILE_WEIGHT_GRAD_FLOATS;
                                let dst_off = (((stem_start + s) * active_tiles + tile)
                                    * num_tiles
                                    + (tile_base + ft))
                                    * TILE_WEIGHT_GRAD_FLOATS;
                                out_tw_partials[dst_off..dst_off + TILE_WEIGHT_GRAD_FLOATS]
                                    .copy_from_slice(
                                        &tw_chunk[src_off..src_off + TILE_WEIGHT_GRAD_FLOATS],
                                    );
                            }
                        }
                    }
                } else {
                    for (acc, &v) in tw_acc.iter_mut().zip(tw_chunk.iter()) {
                        *acc += f64::from(v);
                    }
                }
            }
            if has_front {
                let f_du = read_vec4_vec(&read[rb_idx])?;
                rb_idx += 1;
                let f_pg = read_vec4_vec(&read[rb_idx])?;
                rb_idx += 1;
                let span_f_du = StemFrameSpan {
                    num_quads: num_front,
                    ..span_du
                };
                let span_f_pg = StemFrameSpan {
                    num_quads: num_front,
                    stride: QUAD_PARAMS_VEC4_STRIDE,
                    ..span_ckpt
                };
                store_stem_frame_chunk(&mut out_front_du, &f_du, span_f_du, chunk_frames);
                store_stem_frame_chunk(&mut out_front_pgrad, &f_pg, span_f_pg, chunk_tiles);
                if read_entry_carries {
                    let f_ex = read_vec4_vec(&read[rb_idx])?;
                    rb_idx += 1;
                    let dst_off = stem_start * num_front * EXIT_ADJ_BOUNDARY_VEC4_STRIDE;
                    out_front_entry_adj[dst_off..dst_off + f_ex.len()].copy_from_slice(&f_ex);
                }
            }
            if read_entry_carries {
                for b in 0..4_usize {
                    let wg_x = block_quad_count(b, num_quads);
                    if wg_x == 0 {
                        continue;
                    }
                    let w_ex = read_vec4_vec(&read[rb_idx])?;
                    rb_idx += 1;
                    let dst_off = stem_start * wg_x * EXIT_ADJ_BOUNDARY_VEC4_STRIDE;
                    out_wave_entry_adj[b][dst_off..dst_off + w_ex.len()].copy_from_slice(&w_ex);
                }
            }
        }
    }
    drop(st_guard);

    let d_crossbar_add = if input.collect_cb {
        assemble_crossbar_add(
            &out_du,
            &out_front_du,
            num_stems,
            num_quads,
            num_front,
            num_frames,
            has_front,
        )
    } else {
        Vec::new()
    };

    let tile_weight_grads = if active_tiles > 0 && !input.deferred_tile_partials {
        tw_acc.into_iter().map(|v| v as f32).collect()
    } else {
        Vec::new()
    };

    Ok(WaveCoreAdjointOutput {
        d_loss_d_inputs: out_du,
        param_grads: out_pgrad,
        tile_weight_grads,
        tile_weight_partials: out_tw_partials,
        front_d_loss_d_inputs: out_front_du,
        front_param_grads: out_front_pgrad,
        front_entry_adj: out_front_entry_adj,
        wave_entry_adj: out_wave_entry_adj,
        d_crossbar_add,
    })
}
