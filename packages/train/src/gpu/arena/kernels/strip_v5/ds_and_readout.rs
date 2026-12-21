//! Persistent [`GpuTrainArena`] dispatches for `strip_ds_fwd_256`, 3-pass `strip_ds_adj_256`,
//! and `readout_downsample_256` (`ADR-0030`, `ref[train.pipeline.webgpu-scans-and-ozaki]`).

use core::mem::size_of;

use zerocopy::IntoBytes;

use super::VEC4_BYTES;
use crate::error::TrainError;
use crate::gpu::abi::{
    DS_CKPT_VEC4_STRIDE, DS_EXIT_ADJ_VEC4_STRIDE, DS_PARAMS_VEC4_STRIDE, DS_TILE_ADJ_VEC4_STRIDE,
    GPU_FEATURES_PER_STRIP, MAX_HIER_TILES, READOUT_DIR_ASSEMBLE_PHI,
    READOUT_DIR_CONTRACT_DOWNSAMPLE_FWD, READOUT_DIR_DOWNSAMPLE_CONTRACT_ADJ,
    READOUT_FLAG_EMIT_S_CORE, READOUT_FLAG_INCLUDE_DRY_G_DI, READOUT_FLAG_MONO_4LANE,
    READOUT_PARAMS_VEC4_STRIDE, STRIP_DS_FLAG_HAS_P_CARRIER, STRIP_DS_FLAG_HIER_REFINE,
    STRIP_DS_FLAG_HIER_SCAN, STRIP_DS_FLAG_MONO_4LANE, StripDsUniforms, TILE_FRAMES,
    ds_param_slots,
};
use crate::gpu::arena::kernels::upload_or_dummy;
use crate::gpu::arena::{
    ArenaLimits, GpuTrainArena, aligned_upload, create_and_record_pass, encode_readback_copy,
    finish_readbacks,
};
use crate::gpu::dispatch::{read_f32_vec, read_vec4_vec};
use crate::gpu::shaders::KernelId;
use crate::runner::types::{
    ReadoutDownsampleInput, ReadoutDownsampleOutput, StripDsAdjInput, StripDsAdjOutput,
    StripDsFwdInput, StripDsFwdOutput,
};

/// Dispatches `strip_ds_fwd_256` inside [`GpuTrainArena`].
pub(in super::super::super) fn strip_ds_fwd_256(
    arena: &GpuTrainArena,
    input: &StripDsFwdInput<'_>,
) -> Result<StripDsFwdOutput, TrainError> {
    let u = &input.uniforms;
    let num_frames = u.num_frames as usize;
    let num_strips = u.num_strips as usize;
    let num_stems = u.num_stems as usize;
    let num_tiles = (u.num_tiles as usize).max(num_frames.div_ceil(TILE_FRAMES));
    if num_frames == 0 || num_strips == 0 || num_stems == 0 {
        return Err(TrainError::InvalidDimensions {
            context: "strip_ds_fwd_256",
            expected: 1,
            actual: 0,
        });
    }
    let total_ss = num_stems * num_strips;
    let is_mono = (u.mode_flags & STRIP_DS_FLAG_MONO_4LANE) != 0;
    let has_p = (u.mode_flags & STRIP_DS_FLAG_HAS_P_CARRIER) != 0;
    let ch_stride = if is_mono { 1 } else { 2 };
    let need_in = total_ss * num_frames * ch_stride;
    if input.inputs.len() < need_in || input.cell_params.len() < total_ss * DS_PARAMS_VEC4_STRIDE {
        return Err(TrainError::InvalidDimensions {
            context: "strip_ds_fwd_256(inputs/params)",
            expected: need_in,
            actual: input.inputs.len(),
        });
    }
    if has_p && input.p_carrier.len() < need_in {
        return Err(TrainError::InvalidDimensions {
            context: "strip_ds_fwd_256(p_carrier)",
            expected: need_in,
            actual: input.p_carrier.len(),
        });
    }

    let ckpt_len = total_ss * (num_tiles + 1) * DS_CKPT_VEC4_STRIDE;
    let ckpt_bytes = ckpt_len * VEC4_BYTES;
    let out_bytes = need_in * VEC4_BYTES;
    let ctx = arena.context();
    let cap = ctx.max_storage_binding_bytes();
    let pipe = ctx.pipeline(KernelId::StripDsFwd256);
    let dev = ctx.device();
    let queue = ctx.queue();
    let u_eff = StripDsUniforms {
        num_tiles: num_tiles as u32,
        tile_start: 0,
        pass_mode: 0,
        ..*u
    };

    let mut st_guard = arena.lock_state();
    let (encoder, staging) = {
        let st = &mut *st_guard;
        let budget = st.total_budget_bytes;
        let limits = ArenaLimits {
            cap_bytes: cap,
            budget_bytes: budget,
        };
        let alloc = &mut st.allocated_bytes;
        let b_in = upload_or_dummy(
            dev,
            queue,
            &mut st.strip_in,
            &mut st.dummy_tiny,
            &input.inputs[..need_in],
            limits,
            alloc,
        )?;
        let p_slice = if has_p {
            &input.p_carrier[..need_in]
        } else {
            &[][..]
        };
        let b_p = upload_or_dummy(
            dev,
            queue,
            &mut st.strip_mod,
            &mut st.dummy_tiny,
            p_slice,
            limits,
            alloc,
        )?;
        let b_params = upload_or_dummy(
            dev,
            queue,
            &mut st.strip_params,
            &mut st.dummy_tiny,
            &input.cell_params[..total_ss * DS_PARAMS_VEC4_STRIDE],
            limits,
            alloc,
        )?;
        let b_ckpt = st
            .strip_ckpts
            .ensure_storage(dev, ckpt_bytes as u64, cap, budget, alloc)?;
        let b_ys = st
            .strip_out
            .ensure_storage(dev, out_bytes as u64, cap, budget, alloc)?;
        let b_e = st
            .strip_aux
            .ensure_storage(dev, out_bytes as u64, cap, budget, alloc)?;

        let mut encoder = dev.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("arena_strip_ds_fwd"),
        });
        if let Some(init) = input.init_checkpoints {
            let mut buf = vec![[0.0_f32; 4]; ckpt_len];
            let n = init.len().min(ckpt_len);
            buf[..n].copy_from_slice(&init[..n]);
            aligned_upload(queue, &b_ckpt, &buf);
        } else {
            encoder.clear_buffer(&b_ckpt, 0, Some(ckpt_bytes as u64));
        }
        let use_hier = (2..=MAX_HIER_TILES).contains(&num_tiles) && num_frames >= 8 * num_tiles;
        let bindings = [&b_in, &b_p, &b_params, &b_ckpt, &b_ys, &b_e];
        if use_hier {
            let any_asym = (0..total_ss).any(|ss| {
                input.cell_params[ss * DS_PARAMS_VEC4_STRIDE + ds_param_slots::DELTA_ALPHA]
                    .iter()
                    .any(|&v| v.is_finite() && v > 0.0)
            });
            let base_flags =
                (u_eff.mode_flags & !STRIP_DS_FLAG_HIER_REFINE) | STRIP_DS_FLAG_HIER_SCAN;
            let mut record_hier = |pass_mode: u32, extra_flags: u32, wg_x: u32| {
                let u_p = StripDsUniforms {
                    pass_mode,
                    mode_flags: base_flags | extra_flags,
                    ..u_eff
                };
                create_and_record_pass(
                    dev,
                    &mut encoder,
                    &pipe,
                    "strip_ds_fwd_256",
                    (wg_x, num_strips as u32, num_stems as u32),
                    u_p.as_bytes(),
                    &bindings,
                );
            };
            record_hier(0, 0, num_tiles as u32);
            record_hier(1, 0, 1);
            if any_asym {
                for _ in 0..4 {
                    record_hier(0, STRIP_DS_FLAG_HIER_REFINE, num_tiles as u32);
                    record_hier(1, STRIP_DS_FLAG_HIER_REFINE, 1);
                }
            }
            record_hier(2, 0, num_tiles as u32);
            record_hier(3, 0, 1);
            record_hier(4, 0, num_tiles as u32);
        } else {
            let u_stream = StripDsUniforms {
                mode_flags: u_eff.mode_flags
                    & !(STRIP_DS_FLAG_HIER_SCAN | STRIP_DS_FLAG_HIER_REFINE),
                ..u_eff
            };
            create_and_record_pass(
                dev,
                &mut encoder,
                &pipe,
                "strip_ds_fwd_256",
                (1, num_strips as u32, num_stems as u32),
                u_stream.as_bytes(),
                &bindings,
            );
        }

        let rb_ckpt = encode_readback_copy(
            dev,
            &mut encoder,
            &b_ckpt,
            &mut st.readbacks[0],
            ckpt_bytes,
            limits,
            &mut st.allocated_bytes,
        )?;
        let rb_ys = encode_readback_copy(
            dev,
            &mut encoder,
            &b_ys,
            &mut st.readbacks[1],
            out_bytes,
            limits,
            &mut st.allocated_bytes,
        )?;
        let rb_e = encode_readback_copy(
            dev,
            &mut encoder,
            &b_e,
            &mut st.readbacks[2],
            out_bytes,
            limits,
            &mut st.allocated_bytes,
        )?;
        (encoder, vec![rb_ckpt, rb_ys, rb_e])
    };

    let out = finish_readbacks(ctx, encoder, staging, &mut st_guard)?;
    drop(st_guard);
    Ok(StripDsFwdOutput {
        tile_checkpoints: read_vec4_vec(&out[0])?,
        y_s_outputs: read_vec4_vec(&out[1])?,
        e_outputs: read_vec4_vec(&out[2])?,
    })
}

/// Dispatches 3-pass `strip_ds_adj_256` inside [`GpuTrainArena`] in a single command submission.
pub(in super::super::super) fn strip_ds_adj_256(
    arena: &GpuTrainArena,
    input: &StripDsAdjInput<'_>,
) -> Result<StripDsAdjOutput, TrainError> {
    let u = &input.uniforms;
    let num_frames = u.num_frames as usize;
    let num_strips = u.num_strips as usize;
    let num_stems = u.num_stems as usize;
    let num_tiles = (u.num_tiles as usize).max(num_frames.div_ceil(TILE_FRAMES));
    if num_frames == 0 || num_strips == 0 || num_stems == 0 || num_tiles > MAX_HIER_TILES {
        return Err(TrainError::InvalidDimensions {
            context: "strip_ds_adj_256",
            expected: MAX_HIER_TILES,
            actual: num_tiles,
        });
    }
    let total_ss = num_stems * num_strips;
    let is_mono = (u.mode_flags & STRIP_DS_FLAG_MONO_4LANE) != 0;
    let has_p = (u.mode_flags & STRIP_DS_FLAG_HAS_P_CARRIER) != 0;
    let ch_stride = if is_mono { 1 } else { 2 };
    let total_frames = total_ss * num_frames;
    let down_len = total_frames * ch_stride * if has_p { 2 } else { 1 };
    let grad_len = total_ss * num_tiles * DS_PARAMS_VEC4_STRIDE;
    let bounds_hdr_len = total_ss * DS_EXIT_ADJ_VEC4_STRIDE;
    let bounds_len = bounds_hdr_len + total_ss * num_tiles * DS_TILE_ADJ_VEC4_STRIDE;

    let ctx = arena.context();
    let cap = ctx.max_storage_binding_bytes();
    let pipe = ctx.pipeline(KernelId::StripDsAdj256);
    let dev = ctx.device();
    let queue = ctx.queue();

    let mut st_guard = arena.lock_state();
    let (encoder, staging) = {
        let st = &mut *st_guard;
        let budget = st.total_budget_bytes;
        let limits = ArenaLimits {
            cap_bytes: cap,
            budget_bytes: budget,
        };
        let alloc = &mut st.allocated_bytes;
        let b_in = upload_or_dummy(
            dev,
            queue,
            &mut st.strip_in,
            &mut st.dummy_tiny,
            input.inputs,
            limits,
            alloc,
        )?;
        let p_slice = if has_p { input.p_carrier } else { &[][..] };
        let b_p = upload_or_dummy(
            dev,
            queue,
            &mut st.strip_mod,
            &mut st.dummy_tiny,
            p_slice,
            limits,
            alloc,
        )?;
        let b_params = upload_or_dummy(
            dev,
            queue,
            &mut st.strip_params,
            &mut st.dummy_tiny,
            input.cell_params,
            limits,
            alloc,
        )?;
        let b_ckpt = upload_or_dummy(
            dev,
            queue,
            &mut st.strip_ckpts,
            &mut st.dummy_tiny,
            input.tile_checkpoints,
            limits,
            alloc,
        )?;
        let b_up = upload_or_dummy(
            dev,
            queue,
            &mut st.strip_up_adj,
            &mut st.dummy_tiny,
            input.upstream_adjs,
            limits,
            alloc,
        )?;

        let down_bytes = down_len * VEC4_BYTES;
        let grad_bytes = grad_len * VEC4_BYTES;
        let bounds_bytes = bounds_len * VEC4_BYTES;
        let b_down =
            st.strip_down_adj
                .ensure_storage(dev, down_bytes as u64, cap, budget, alloc)?;
        let b_grad = st
            .strip_grads
            .ensure_storage(dev, grad_bytes as u64, cap, budget, alloc)?;
        let b_bounds =
            st.strip_bounds
                .ensure_storage(dev, bounds_bytes as u64, cap, budget, alloc)?;

        let mut encoder = dev.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("arena_strip_ds_adj"),
        });
        encoder.clear_buffer(&b_down, 0, Some(down_bytes as u64));
        encoder.clear_buffer(&b_grad, 0, Some(grad_bytes as u64));
        if let Some(exit) = input.exit_boundary_adjs {
            let mut hdr = vec![[0.0_f32; 4]; bounds_hdr_len];
            for ss in 0..total_ss {
                for k in 0..6 {
                    if let Some(&v) = exit.get(ss * 6 + k) {
                        hdr[ss * DS_EXIT_ADJ_VEC4_STRIDE + k] = v;
                    }
                }
            }
            aligned_upload(queue, &b_bounds, &hdr);
            let tail_off = (bounds_hdr_len * VEC4_BYTES) as u64;
            encoder.clear_buffer(&b_bounds, tail_off, Some(bounds_bytes as u64 - tail_off));
        } else {
            encoder.clear_buffer(&b_bounds, 0, Some(bounds_bytes as u64));
        }

        let bindings = [
            &b_in, &b_p, &b_params, &b_ckpt, &b_up, &b_down, &b_grad, &b_bounds,
        ];
        for (pass_mode, wg_x) in [(0_u32, num_tiles as u32), (1, 1), (2, num_tiles as u32)] {
            let u_p = StripDsUniforms {
                num_tiles: num_tiles as u32,
                tile_start: 0,
                pass_mode,
                ..*u
            };
            create_and_record_pass(
                dev,
                &mut encoder,
                &pipe,
                "strip_ds_adj_256",
                (wg_x, num_strips as u32, num_stems as u32),
                u_p.as_bytes(),
                &bindings,
            );
        }

        let rb_down = encode_readback_copy(
            dev,
            &mut encoder,
            &b_down,
            &mut st.readbacks[0],
            down_bytes,
            limits,
            &mut st.allocated_bytes,
        )?;
        let rb_grad = encode_readback_copy(
            dev,
            &mut encoder,
            &b_grad,
            &mut st.readbacks[1],
            grad_bytes,
            limits,
            &mut st.allocated_bytes,
        )?;
        let rb_hdr = encode_readback_copy(
            dev,
            &mut encoder,
            &b_bounds,
            &mut st.readbacks[2],
            bounds_hdr_len * VEC4_BYTES,
            limits,
            &mut st.allocated_bytes,
        )?;
        (encoder, vec![rb_down, rb_grad, rb_hdr])
    };

    let out = finish_readbacks(ctx, encoder, staging, &mut st_guard)?;
    drop(st_guard);
    let hdr_vec = read_vec4_vec(&out[2])?;
    let mut entry_boundary_adjs = vec![[0.0_f32; 4]; total_ss * 6];
    for ss in 0..total_ss {
        for k in 0..6 {
            entry_boundary_adjs[ss * 6 + k] = hdr_vec[ss * DS_EXIT_ADJ_VEC4_STRIDE + 6 + k];
        }
    }
    Ok(StripDsAdjOutput {
        downstream_adjs: read_vec4_vec(&out[0])?,
        param_grads: read_vec4_vec(&out[1])?,
        entry_boundary_adjs,
    })
}

/// Dispatches `readout_downsample_256` inside [`GpuTrainArena`].
pub(in super::super::super) fn readout_downsample_256(
    arena: &GpuTrainArena,
    input: &ReadoutDownsampleInput<'_>,
) -> Result<ReadoutDownsampleOutput, TrainError> {
    let u = &input.uniforms;
    let num_core = u.num_core_frames as usize;
    let num_out = u.num_out_frames as usize;
    let num_strips = u.num_strips as usize;
    let num_stems = u.num_stems as usize;
    if num_core == 0 || num_out == 0 || num_strips == 0 || num_stems == 0 {
        return Err(TrainError::InvalidDimensions {
            context: "readout_downsample_256",
            expected: 1,
            actual: 0,
        });
    }
    let total_ss = num_stems * num_strips;
    let is_mono = (u.mode_flags & READOUT_FLAG_MONO_4LANE) != 0;
    let include_dry = (u.mode_flags & READOUT_FLAG_INCLUDE_DRY_G_DI) != 0;
    let emit_s_core = (u.mode_flags & READOUT_FLAG_EMIT_S_CORE) != 0;
    let ortho_taps_stride = if is_mono { 2 } else { 4 };
    let l5_taps_stride = if is_mono { 3 } else { 6 };
    let need_ortho = total_ss * num_core * ortho_taps_stride;
    let need_l5 = total_ss * num_core * l5_taps_stride;
    if input.l2_taps.len() < need_ortho
        || input.l4_taps.len() < need_ortho
        || input.l5_taps.len() < need_l5
    {
        return Err(TrainError::InvalidDimensions {
            context: "readout_downsample_256(taps)",
            expected: need_l5,
            actual: input
                .l2_taps
                .len()
                .min(input.l4_taps.len())
                .min(input.l5_taps.len()),
        });
    }

    let num_core_tiles = num_core.div_ceil(TILE_FRAMES);
    let (primary_f32_len, s_core_or_l5_adj_len, wgrad_len, wg) = match u.dir_mode {
        READOUT_DIR_CONTRACT_DOWNSAMPLE_FWD => {
            if input.readout_params.len() < total_ss * READOUT_PARAMS_VEC4_STRIDE {
                return Err(TrainError::InvalidDimensions {
                    context: "readout_downsample_256(readout_params)",
                    expected: total_ss * READOUT_PARAMS_VEC4_STRIDE,
                    actual: input.readout_params.len(),
                });
            }
            let out_ch = if is_mono { 1 } else { 2 };
            let s_core_len = if emit_s_core { num_stems * num_core } else { 0 };
            (
                num_stems * num_out * out_ch,
                s_core_len,
                0,
                (num_core_tiles as u32, 1, num_stems as u32),
            )
        }
        READOUT_DIR_DOWNSAMPLE_CONTRACT_ADJ => {
            if input.readout_params.len() < total_ss * READOUT_PARAMS_VEC4_STRIDE {
                return Err(TrainError::InvalidDimensions {
                    context: "readout_downsample_256(adj readout_params)",
                    expected: total_ss * READOUT_PARAMS_VEC4_STRIDE,
                    actual: input.readout_params.len(),
                });
            }
            (
                2 * need_ortho * 4,
                need_l5,
                total_ss * num_core_tiles * READOUT_PARAMS_VEC4_STRIDE,
                (num_core_tiles as u32, num_strips as u32, num_stems as u32),
            )
        }
        READOUT_DIR_ASSEMBLE_PHI => {
            let feat_dim = u.feature_dim as usize;
            let min_dim = num_strips * GPU_FEATURES_PER_STRIP
                + if include_dry {
                    if is_mono { 1 } else { 2 }
                } else {
                    0
                };
            if feat_dim < min_dim {
                return Err(TrainError::InvalidDimensions {
                    context: "readout_downsample_256(feature_dim)",
                    expected: min_dim,
                    actual: feat_dim,
                });
            }
            let ch_planes = if is_mono { 1 } else { 2 };
            (
                num_stems * ch_planes * feat_dim * num_out,
                0,
                0,
                (
                    num_core_tiles as u32,
                    (num_strips + usize::from(include_dry)) as u32,
                    num_stems as u32,
                ),
            )
        }
        other => {
            return Err(TrainError::InvalidDimensions {
                context: "readout_downsample_256(dir_mode)",
                expected: READOUT_DIR_DOWNSAMPLE_CONTRACT_ADJ as usize,
                actual: other as usize,
            });
        }
    };

    let ctx = arena.context();
    let cap = ctx.max_storage_binding_bytes();
    let pipe = ctx.pipeline(KernelId::ReadoutDownsample256);
    let dev = ctx.device();
    let queue = ctx.queue();

    let mut st_guard = arena.lock_state();
    let (encoder, staging) = {
        let st = &mut *st_guard;
        let budget = st.total_budget_bytes;
        let limits = ArenaLimits {
            cap_bytes: cap,
            budget_bytes: budget,
        };
        let alloc = &mut st.allocated_bytes;
        let b_l2 = upload_or_dummy(
            dev,
            queue,
            &mut st.strip_in,
            &mut st.dummy_tiny,
            &input.l2_taps[..need_ortho],
            limits,
            alloc,
        )?;
        let b_l4 = upload_or_dummy(
            dev,
            queue,
            &mut st.strip_mod,
            &mut st.dummy_tiny,
            &input.l4_taps[..need_ortho],
            limits,
            alloc,
        )?;
        let b_l5 = upload_or_dummy(
            dev,
            queue,
            &mut st.strip_aux,
            &mut st.dummy_tiny,
            &input.l5_taps[..need_l5],
            limits,
            alloc,
        )?;
        let b_params = upload_or_dummy(
            dev,
            queue,
            &mut st.strip_params,
            &mut st.dummy_tiny,
            input.readout_params,
            limits,
            alloc,
        )?;
        let b_dry = upload_or_dummy(
            dev,
            queue,
            &mut st.strip_up_adj,
            &mut st.dummy_tiny,
            input.dry_or_upstream_adj,
            limits,
            alloc,
        )?;

        let primary_bytes = primary_f32_len * size_of::<f32>();
        let s_core_or_l5_adj_bytes = s_core_or_l5_adj_len.max(1) * VEC4_BYTES;
        let wgrad_bytes = wgrad_len.max(1) * VEC4_BYTES;
        let b_primary =
            st.strip_out
                .ensure_storage(dev, primary_bytes as u64, cap, budget, alloc)?;
        let b_s_core_or_l5_adj = st.strip_down_adj.ensure_storage(
            dev,
            s_core_or_l5_adj_bytes as u64,
            cap,
            budget,
            alloc,
        )?;
        let b_wgrad = st
            .strip_grads
            .ensure_storage(dev, wgrad_bytes as u64, cap, budget, alloc)?;

        let mut encoder = dev.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("arena_readout_downsample"),
        });
        encoder.clear_buffer(&b_primary, 0, Some(primary_bytes as u64));
        if s_core_or_l5_adj_len > 0 {
            encoder.clear_buffer(&b_s_core_or_l5_adj, 0, Some(s_core_or_l5_adj_bytes as u64));
        }
        if wgrad_len > 0 {
            encoder.clear_buffer(&b_wgrad, 0, Some(wgrad_bytes as u64));
        }

        create_and_record_pass(
            dev,
            &mut encoder,
            &pipe,
            "readout_downsample_256",
            wg,
            u.as_bytes(),
            &[
                &b_l2,
                &b_l4,
                &b_l5,
                &b_params,
                &b_dry,
                &b_primary,
                &b_s_core_or_l5_adj,
                &b_wgrad,
            ],
        );

        let rb_primary = encode_readback_copy(
            dev,
            &mut encoder,
            &b_primary,
            &mut st.readbacks[0],
            primary_bytes,
            limits,
            &mut st.allocated_bytes,
        )?;
        let mut rbs = vec![rb_primary];
        if s_core_or_l5_adj_len > 0 {
            rbs.push(encode_readback_copy(
                dev,
                &mut encoder,
                &b_s_core_or_l5_adj,
                &mut st.readbacks[1],
                s_core_or_l5_adj_len * VEC4_BYTES,
                limits,
                &mut st.allocated_bytes,
            )?);
        }
        if wgrad_len > 0 {
            rbs.push(encode_readback_copy(
                dev,
                &mut encoder,
                &b_wgrad,
                &mut st.readbacks[2],
                wgrad_len * VEC4_BYTES,
                limits,
                &mut st.allocated_bytes,
            )?);
        }
        (encoder, rbs)
    };

    let out = finish_readbacks(ctx, encoder, staging, &mut st_guard)?;
    drop(st_guard);
    let mut rb_idx = 1_usize;
    let s_core_or_l5_adj_out = if s_core_or_l5_adj_len > 0 {
        let v = read_vec4_vec(&out[rb_idx])?;
        rb_idx += 1;
        v
    } else {
        Vec::new()
    };
    let weight_grads = if wgrad_len > 0 {
        read_vec4_vec(&out[rb_idx])?
    } else {
        Vec::new()
    };
    Ok(ReadoutDownsampleOutput {
        primary_out: read_f32_vec(&out[0])?,
        s_core_or_l5_adj_out,
        weight_grads,
    })
}
