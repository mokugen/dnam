//! Persistent [`GpuTrainArena`] dispatches for all five SONA v5.0 strip and readout WGSL
//! compute kernels (`strip_lm_fwd_256`, `strip_lm_adj_256`, `strip_ds_fwd_256`, `strip_ds_adj_256`,
//! and `readout_downsample_256`; `ADR-0030`, `ref[train.pipeline.webgpu-scans-and-ozaki]`).

mod ds_and_readout;

pub(in super::super) use ds_and_readout::{
    readout_downsample_256, strip_ds_adj_256, strip_ds_fwd_256,
};

use core::mem::size_of;

use zerocopy::IntoBytes;

use super::super::super::abi::{
    LM_CKPT_VEC4_STRIDE, LM_EXIT_ADJ_VEC4_STRIDE, LM_PARAMS_VEC4_STRIDE, LM_TILE_ADJ_VEC4_STRIDE,
    MAX_HIER_TILES, STRIP_LM_FLAG_EMIT_ORTHO_TAPS, STRIP_LM_FLAG_HAS_MOD_INPUTS,
    STRIP_LM_FLAG_HIER_SCAN, STRIP_LM_FLAG_MONO_4LANE, STRIP_LM_STAGE_L0_MS_ENTRY,
    STRIP_LM_STAGE_L5_TERMINAL, StripLmUniforms, TILE_FRAMES,
};
use super::super::super::dispatch::read_vec4_vec;
use super::super::super::shaders::KernelId;
use super::super::{
    ArenaLimits, GpuTrainArena, aligned_upload, create_and_record_pass, encode_readback_copy,
    finish_readbacks,
};
use super::upload_or_dummy;
use crate::error::TrainError;
use crate::runner::types::{StripLmAdjInput, StripLmAdjOutput, StripLmFwdInput, StripLmFwdOutput};

const VEC4_BYTES: usize = size_of::<[f32; 4]>();

/// Dispatches `strip_lm_fwd_256` inside [`GpuTrainArena`].
pub(in super::super) fn strip_lm_fwd_256(
    arena: &GpuTrainArena,
    input: &StripLmFwdInput<'_>,
) -> Result<StripLmFwdOutput, TrainError> {
    let u = &input.uniforms;
    let num_frames = u.num_frames as usize;
    let num_strips = u.num_strips as usize;
    let num_stems = u.num_stems as usize;
    let num_tiles = (u.num_tiles as usize).max(num_frames.div_ceil(TILE_FRAMES));
    if num_frames == 0 || num_strips == 0 || num_stems == 0 {
        return Err(TrainError::InvalidDimensions {
            context: "strip_lm_fwd_256",
            expected: 1,
            actual: 0,
        });
    }
    let stage = u.stage_mode;
    if stage > STRIP_LM_STAGE_L5_TERMINAL {
        return Err(TrainError::InvalidDimensions {
            context: "strip_lm_fwd_256(stage_mode)",
            expected: STRIP_LM_STAGE_L5_TERMINAL as usize,
            actual: stage as usize,
        });
    }
    let total_ss = num_stems * num_strips;
    let is_mono = (u.mode_flags & STRIP_LM_FLAG_MONO_4LANE) != 0;
    let emit_ortho = (u.mode_flags & STRIP_LM_FLAG_EMIT_ORTHO_TAPS) != 0;
    let has_mod = (u.mode_flags & STRIP_LM_FLAG_HAS_MOD_INPUTS) != 0;
    let ch_stride = if is_mono { 1 } else { 2 };
    let ortho_taps_stride = if is_mono { 2 } else { 4 };
    let l5_taps_stride = if is_mono { 3 } else { 6 };
    let mod_stride = if is_mono { 2 } else { 4 };

    let need_in = match stage {
        STRIP_LM_STAGE_L0_MS_ENTRY => num_stems * num_frames * ch_stride,
        _ => total_ss * num_frames * ch_stride,
    };
    if input.inputs.len() < need_in || input.stage_params.len() < total_ss * LM_PARAMS_VEC4_STRIDE {
        return Err(TrainError::InvalidDimensions {
            context: "strip_lm_fwd_256(inputs/params)",
            expected: need_in,
            actual: input.inputs.len(),
        });
    }
    if has_mod {
        let need_mod = total_ss * num_frames * mod_stride;
        if input.mod_inputs.len() < need_mod {
            return Err(TrainError::InvalidDimensions {
                context: "strip_lm_fwd_256(mod_inputs)",
                expected: need_mod,
                actual: input.mod_inputs.len(),
            });
        }
    }

    let ckpt_len = total_ss * (num_tiles + 1) * LM_CKPT_VEC4_STRIDE;
    let out_len = match stage {
        STRIP_LM_STAGE_L5_TERMINAL => total_ss * num_frames * l5_taps_stride,
        _ => total_ss * num_frames * ch_stride,
    };
    let aux_len = if emit_ortho && stage != STRIP_LM_STAGE_L5_TERMINAL {
        total_ss * num_frames * ortho_taps_stride
    } else {
        0
    };

    let ctx = arena.context();
    let cap = ctx.max_storage_binding_bytes();
    let pipe = ctx.pipeline(KernelId::StripLmFwd256);
    let dev = ctx.device();
    let queue = ctx.queue();
    let u_eff = StripLmUniforms {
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
        let mod_slice = if has_mod {
            &input.mod_inputs[..total_ss * num_frames * mod_stride]
        } else {
            &[][..]
        };
        let b_mod = upload_or_dummy(
            dev,
            queue,
            &mut st.strip_mod,
            &mut st.dummy_tiny,
            mod_slice,
            limits,
            alloc,
        )?;
        let b_params = upload_or_dummy(
            dev,
            queue,
            &mut st.strip_params,
            &mut st.dummy_tiny,
            &input.stage_params[..total_ss * LM_PARAMS_VEC4_STRIDE],
            limits,
            alloc,
        )?;
        let ckpt_bytes = ckpt_len * VEC4_BYTES;
        let out_bytes = out_len * VEC4_BYTES;
        let aux_bytes = aux_len.max(1) * VEC4_BYTES;
        let b_ckpt = st
            .strip_ckpts
            .ensure_storage(dev, ckpt_bytes as u64, cap, budget, alloc)?;
        let b_out = st
            .strip_out
            .ensure_storage(dev, out_bytes as u64, cap, budget, alloc)?;
        let b_aux = st
            .strip_aux
            .ensure_storage(dev, aux_bytes as u64, cap, budget, alloc)?;

        let mut encoder = dev.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("arena_strip_lm_fwd"),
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
        let bindings = [&b_in, &b_mod, &b_params, &b_ckpt, &b_out, &b_aux];
        if use_hier {
            let hier_flags = u_eff.mode_flags | STRIP_LM_FLAG_HIER_SCAN;
            for (pass_mode, wg_x) in [(0_u32, num_tiles as u32), (1, 1), (2, num_tiles as u32)] {
                let u_p = StripLmUniforms {
                    pass_mode,
                    mode_flags: hier_flags,
                    ..u_eff
                };
                create_and_record_pass(
                    dev,
                    &mut encoder,
                    &pipe,
                    "strip_lm_fwd_256",
                    (wg_x, num_strips as u32, num_stems as u32),
                    u_p.as_bytes(),
                    &bindings,
                );
            }
        } else {
            let u_stream = StripLmUniforms {
                mode_flags: u_eff.mode_flags & !STRIP_LM_FLAG_HIER_SCAN,
                ..u_eff
            };
            create_and_record_pass(
                dev,
                &mut encoder,
                &pipe,
                "strip_lm_fwd_256",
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
        let rb_out = encode_readback_copy(
            dev,
            &mut encoder,
            &b_out,
            &mut st.readbacks[1],
            out_bytes,
            limits,
            &mut st.allocated_bytes,
        )?;
        let mut rbs = vec![rb_ckpt, rb_out];
        if aux_len > 0 {
            rbs.push(encode_readback_copy(
                dev,
                &mut encoder,
                &b_aux,
                &mut st.readbacks[2],
                aux_len * VEC4_BYTES,
                limits,
                &mut st.allocated_bytes,
            )?);
        }
        (encoder, rbs)
    };

    let out = finish_readbacks(ctx, encoder, staging, &mut st_guard)?;
    drop(st_guard);
    Ok(StripLmFwdOutput {
        tile_checkpoints: read_vec4_vec(&out[0])?,
        outputs: read_vec4_vec(&out[1])?,
        aux_outputs: if aux_len > 0 {
            read_vec4_vec(&out[2])?
        } else {
            Vec::new()
        },
    })
}

/// Dispatches 3-pass `strip_lm_adj_256` inside [`GpuTrainArena`] in a single command submission.
pub(in super::super) fn strip_lm_adj_256(
    arena: &GpuTrainArena,
    input: &StripLmAdjInput<'_>,
) -> Result<StripLmAdjOutput, TrainError> {
    let u = &input.uniforms;
    let num_frames = u.num_frames as usize;
    let num_strips = u.num_strips as usize;
    let num_stems = u.num_stems as usize;
    let num_tiles = (u.num_tiles as usize).max(num_frames.div_ceil(TILE_FRAMES));
    if num_frames == 0 || num_strips == 0 || num_stems == 0 || num_tiles > MAX_HIER_TILES {
        return Err(TrainError::InvalidDimensions {
            context: "strip_lm_adj_256",
            expected: MAX_HIER_TILES,
            actual: num_tiles,
        });
    }
    let stage = u.stage_mode;
    if stage > STRIP_LM_STAGE_L5_TERMINAL {
        return Err(TrainError::InvalidDimensions {
            context: "strip_lm_adj_256(stage_mode)",
            expected: STRIP_LM_STAGE_L5_TERMINAL as usize,
            actual: stage as usize,
        });
    }
    let is_mono = (u.mode_flags & STRIP_LM_FLAG_MONO_4LANE) != 0;
    let has_mod = (u.mode_flags & STRIP_LM_FLAG_HAS_MOD_INPUTS) != 0;

    let total_ss = num_stems * num_strips;
    let ch_stride = if is_mono { 1 } else { 2 };
    let mod_stride = if is_mono { 2 } else { 4 };
    let total_frames = total_ss * num_frames;
    let down_len = total_frames * ch_stride
        + if has_mod {
            total_frames * mod_stride
        } else {
            0
        };
    let grad_len = total_ss * num_tiles * LM_PARAMS_VEC4_STRIDE;
    let bounds_hdr_len = total_ss * LM_EXIT_ADJ_VEC4_STRIDE;
    let bounds_len = bounds_hdr_len + total_ss * num_tiles * LM_TILE_ADJ_VEC4_STRIDE;

    let ctx = arena.context();
    let cap = ctx.max_storage_binding_bytes();
    let pipe = ctx.pipeline(KernelId::StripLmAdj256);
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
        let mod_slice = if has_mod { input.mod_inputs } else { &[][..] };
        let b_mod = upload_or_dummy(
            dev,
            queue,
            &mut st.strip_mod,
            &mut st.dummy_tiny,
            mod_slice,
            limits,
            alloc,
        )?;
        let b_params = upload_or_dummy(
            dev,
            queue,
            &mut st.strip_params,
            &mut st.dummy_tiny,
            input.stage_params,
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
            label: Some("arena_strip_lm_adj"),
        });
        encoder.clear_buffer(&b_down, 0, Some(down_bytes as u64));
        encoder.clear_buffer(&b_grad, 0, Some(grad_bytes as u64));
        if let Some(exit) = input.exit_state_adjs {
            let mut hdr = vec![[0.0_f32; 4]; bounds_hdr_len];
            for ss in 0..total_ss {
                for k in 0..4 {
                    if let Some(&v) = exit.get(ss * 4 + k) {
                        hdr[ss * LM_EXIT_ADJ_VEC4_STRIDE + k] = v;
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
            &b_in, &b_mod, &b_params, &b_ckpt, &b_up, &b_down, &b_grad, &b_bounds,
        ];
        for (pass_mode, wg_x) in [(0_u32, num_tiles as u32), (1, 1), (2, num_tiles as u32)] {
            let u_p = StripLmUniforms {
                num_tiles: num_tiles as u32,
                tile_start: 0,
                pass_mode,
                ..*u
            };
            create_and_record_pass(
                dev,
                &mut encoder,
                &pipe,
                "strip_lm_adj_256",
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
    let mut entry_state_adjs = vec![[0.0_f32; 4]; total_ss * 4];
    for ss in 0..total_ss {
        for k in 0..4 {
            entry_state_adjs[ss * 4 + k] = hdr_vec[ss * LM_EXIT_ADJ_VEC4_STRIDE + 4 + k];
        }
    }
    Ok(StripLmAdjOutput {
        downstream_adjs: read_vec4_vec(&out[0])?,
        param_grads: read_vec4_vec(&out[1])?,
        entry_state_adjs,
    })
}

#[cfg(test)]
mod tests {
    use crate::gpu::WgpuRunner;
    use crate::gpu::abi::{
        DS_CKPT_VEC4_STRIDE, DS_PARAMS_VEC4_STRIDE, LM_CKPT_VEC4_STRIDE, LM_PARAMS_VEC4_STRIDE,
        READOUT_DIR_ASSEMBLE_PHI, READOUT_DIR_CONTRACT_DOWNSAMPLE_FWD,
        READOUT_DIR_DOWNSAMPLE_CONTRACT_ADJ, READOUT_FILTER_BYPASS_1X, READOUT_FLAG_EMIT_S_CORE,
        READOUT_FLAG_INCLUDE_DRY_G_DI, READOUT_PARAMS_VEC4_STRIDE, ReadoutDownsampleUniforms,
        STRIP_DS_FLAG_HAS_P_CARRIER, STRIP_LM_FLAG_HAS_MOD_INPUTS, STRIP_LM_STAGE_L0_MS_ENTRY,
        STRIP_LM_STAGE_L5_TERMINAL, StripDsUniforms, StripLmUniforms,
    };
    use crate::runner::types::{
        ReadoutDownsampleInput, StripDsAdjInput, StripDsFwdInput, StripLmAdjInput, StripLmFwdInput,
    };

    #[test]
    fn test_gpu_strip_v5_validation_and_checkpoint_override_paths() {
        let Ok(gpu) = WgpuRunner::try_shared() else {
            return;
        };
        let u_lm = StripLmUniforms {
            num_frames: 8,
            num_tiles: 1,
            num_strips: 1,
            num_stems: 1,
            tile_start: 0,
            pass_mode: 0,
            stage_mode: STRIP_LM_STAGE_L0_MS_ENTRY,
            mode_flags: 0,
        };
        let lm_p = [[0.0_f32; 4]; LM_PARAMS_VEC4_STRIDE];
        let inp = [[0.1_f32, -0.1, 0.05, -0.05]; 16];
        // Validation error paths on strip_lm_fwd_256
        assert!(
            gpu.strip_lm_fwd_256(&StripLmFwdInput {
                uniforms: StripLmUniforms {
                    num_frames: 0,
                    ..u_lm
                },
                inputs: &[],
                mod_inputs: &[],
                stage_params: &lm_p,
                init_checkpoints: None,
            })
            .is_err()
        );
        assert!(
            gpu.strip_lm_fwd_256(&StripLmFwdInput {
                uniforms: StripLmUniforms {
                    stage_mode: STRIP_LM_STAGE_L5_TERMINAL + 1,
                    ..u_lm
                },
                inputs: &inp,
                mod_inputs: &[],
                stage_params: &lm_p,
                init_checkpoints: None,
            })
            .is_err()
        );
        assert!(
            gpu.strip_lm_fwd_256(&StripLmFwdInput {
                uniforms: u_lm,
                inputs: &inp[..2],
                mod_inputs: &[],
                stage_params: &lm_p,
                init_checkpoints: None,
            })
            .is_err()
        );
        assert!(
            gpu.strip_lm_fwd_256(&StripLmFwdInput {
                uniforms: StripLmUniforms {
                    mode_flags: STRIP_LM_FLAG_HAS_MOD_INPUTS,
                    ..u_lm
                },
                inputs: &inp,
                mod_inputs: &[],
                stage_params: &lm_p,
                init_checkpoints: None,
            })
            .is_err()
        );
        // Non-None init_checkpoints and exit_state_adjs
        let init_lm = [[0.01_f32; 4]; LM_CKPT_VEC4_STRIDE];
        let fwd_lm = gpu
            .strip_lm_fwd_256(&StripLmFwdInput {
                uniforms: u_lm,
                inputs: &inp,
                mod_inputs: &[],
                stage_params: &lm_p,
                init_checkpoints: Some(&init_lm),
            })
            .unwrap();
        let exit_lm = [[0.02_f32; 4]; 4];
        let adj_lm = gpu
            .strip_lm_adj_256(&StripLmAdjInput {
                uniforms: u_lm,
                inputs: &inp,
                mod_inputs: &[],
                stage_params: &lm_p,
                tile_checkpoints: &fwd_lm.tile_checkpoints,
                upstream_adjs: &[[0.1_f32; 4]; 16],
                exit_state_adjs: Some(&exit_lm),
            })
            .unwrap();
        assert_eq!(adj_lm.entry_state_adjs.len(), 4);
        // Validation error paths on strip_lm_adj_256
        assert!(
            gpu.strip_lm_adj_256(&StripLmAdjInput {
                uniforms: StripLmUniforms {
                    num_frames: 0,
                    ..u_lm
                },
                inputs: &[],
                mod_inputs: &[],
                stage_params: &lm_p,
                tile_checkpoints: &[],
                upstream_adjs: &[],
                exit_state_adjs: None,
            })
            .is_err()
        );
        assert!(
            gpu.strip_lm_adj_256(&StripLmAdjInput {
                uniforms: StripLmUniforms {
                    stage_mode: STRIP_LM_STAGE_L5_TERMINAL + 1,
                    ..u_lm
                },
                inputs: &inp,
                mod_inputs: &[],
                stage_params: &lm_p,
                tile_checkpoints: &fwd_lm.tile_checkpoints,
                upstream_adjs: &[[0.0_f32; 4]; 16],
                exit_state_adjs: None,
            })
            .is_err()
        );

        // strip_ds_fwd_256 and strip_ds_adj_256 validation + checkpoint/exit overrides
        let u_ds = StripDsUniforms {
            num_frames: 8,
            num_tiles: 1,
            num_strips: 1,
            num_stems: 1,
            tile_start: 0,
            pass_mode: 0,
            mode_flags: 0,
            _pad0: 0,
        };
        let ds_p = [[0.0_f32; 4]; DS_PARAMS_VEC4_STRIDE];
        let ds_in = [[0.1_f32; 4]; 16];
        assert!(
            gpu.strip_ds_fwd_256(&StripDsFwdInput {
                uniforms: StripDsUniforms {
                    num_frames: 0,
                    ..u_ds
                },
                inputs: &[],
                p_carrier: &[],
                cell_params: &ds_p,
                init_checkpoints: None,
            })
            .is_err()
        );
        assert!(
            gpu.strip_ds_fwd_256(&StripDsFwdInput {
                uniforms: u_ds,
                inputs: &ds_in[..2],
                p_carrier: &[],
                cell_params: &ds_p,
                init_checkpoints: None,
            })
            .is_err()
        );
        assert!(
            gpu.strip_ds_fwd_256(&StripDsFwdInput {
                uniforms: StripDsUniforms {
                    mode_flags: STRIP_DS_FLAG_HAS_P_CARRIER,
                    ..u_ds
                },
                inputs: &ds_in,
                p_carrier: &[],
                cell_params: &ds_p,
                init_checkpoints: None,
            })
            .is_err()
        );
        let init_ds = [[0.01_f32; 4]; DS_CKPT_VEC4_STRIDE];
        let fwd_ds = gpu
            .strip_ds_fwd_256(&StripDsFwdInput {
                uniforms: u_ds,
                inputs: &ds_in,
                p_carrier: &[],
                cell_params: &ds_p,
                init_checkpoints: Some(&init_ds),
            })
            .unwrap();
        let exit_ds = [[0.02_f32; 4]; 6];
        let adj_ds = gpu
            .strip_ds_adj_256(&StripDsAdjInput {
                uniforms: u_ds,
                inputs: &ds_in,
                p_carrier: &[],
                cell_params: &ds_p,
                tile_checkpoints: &fwd_ds.tile_checkpoints,
                upstream_adjs: &[[0.1_f32; 4]; 32],
                exit_boundary_adjs: Some(&exit_ds),
            })
            .unwrap();
        assert_eq!(adj_ds.entry_boundary_adjs.len(), 6);
        assert!(
            gpu.strip_ds_adj_256(&StripDsAdjInput {
                uniforms: StripDsUniforms {
                    num_frames: 0,
                    ..u_ds
                },
                inputs: &[],
                p_carrier: &[],
                cell_params: &ds_p,
                tile_checkpoints: &[],
                upstream_adjs: &[],
                exit_boundary_adjs: None,
            })
            .is_err()
        );

        // readout_downsample_256 validation guards + EMIT_S_CORE readback
        let u_ro = ReadoutDownsampleUniforms {
            num_core_frames: 8,
            num_out_frames: 8,
            num_strips: 1,
            num_stems: 1,
            dir_mode: READOUT_DIR_CONTRACT_DOWNSAMPLE_FWD,
            filter_mode: READOUT_FILTER_BYPASS_1X,
            mode_flags: 0,
            feature_dim: 28,
        };
        let ortho_taps = [[0.0_f32; 4]; 32];
        let l5_taps = [[0.0_f32; 4]; 48];
        let ro_p = [[0.0_f32; 4]; READOUT_PARAMS_VEC4_STRIDE];
        let s_core_fwd = gpu
            .readout_downsample_256(&ReadoutDownsampleInput {
                uniforms: ReadoutDownsampleUniforms {
                    mode_flags: READOUT_FLAG_EMIT_S_CORE,
                    ..u_ro
                },
                l2_taps: &ortho_taps,
                l4_taps: &ortho_taps,
                l5_taps: &l5_taps,
                readout_params: &ro_p,
                dry_or_upstream_adj: &[],
            })
            .unwrap();
        assert_eq!(s_core_fwd.s_core_or_l5_adj_out.len(), 8);
        assert!(
            gpu.readout_downsample_256(&ReadoutDownsampleInput {
                uniforms: ReadoutDownsampleUniforms {
                    num_core_frames: 0,
                    ..u_ro
                },
                l2_taps: &[],
                l4_taps: &[],
                l5_taps: &[],
                readout_params: &ro_p,
                dry_or_upstream_adj: &[],
            })
            .is_err()
        );
        assert!(
            gpu.readout_downsample_256(&ReadoutDownsampleInput {
                uniforms: u_ro,
                l2_taps: &ortho_taps[..4],
                l4_taps: &ortho_taps,
                l5_taps: &l5_taps,
                readout_params: &ro_p,
                dry_or_upstream_adj: &[],
            })
            .is_err()
        );
        assert!(
            gpu.readout_downsample_256(&ReadoutDownsampleInput {
                uniforms: u_ro,
                l2_taps: &ortho_taps,
                l4_taps: &ortho_taps,
                l5_taps: &l5_taps,
                readout_params: &ro_p[..2],
                dry_or_upstream_adj: &[],
            })
            .is_err()
        );
        assert!(
            gpu.readout_downsample_256(&ReadoutDownsampleInput {
                uniforms: ReadoutDownsampleUniforms {
                    dir_mode: READOUT_DIR_DOWNSAMPLE_CONTRACT_ADJ,
                    ..u_ro
                },
                l2_taps: &ortho_taps,
                l4_taps: &ortho_taps,
                l5_taps: &l5_taps,
                readout_params: &ro_p[..2],
                dry_or_upstream_adj: &[],
            })
            .is_err()
        );
        assert!(
            gpu.readout_downsample_256(&ReadoutDownsampleInput {
                uniforms: ReadoutDownsampleUniforms {
                    dir_mode: READOUT_DIR_ASSEMBLE_PHI,
                    mode_flags: READOUT_FLAG_INCLUDE_DRY_G_DI,
                    feature_dim: 28,
                    ..u_ro
                },
                l2_taps: &ortho_taps,
                l4_taps: &ortho_taps,
                l5_taps: &l5_taps,
                readout_params: &[],
                dry_or_upstream_adj: &[],
            })
            .is_err()
        );
        assert!(
            gpu.readout_downsample_256(&ReadoutDownsampleInput {
                uniforms: ReadoutDownsampleUniforms {
                    dir_mode: 99,
                    ..u_ro
                },
                l2_taps: &ortho_taps,
                l4_taps: &ortho_taps,
                l5_taps: &l5_taps,
                readout_params: &ro_p,
                dry_or_upstream_adj: &[],
            })
            .is_err()
        );
    }
}
