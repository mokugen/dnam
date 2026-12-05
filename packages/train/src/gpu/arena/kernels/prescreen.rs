//! Persistent [`GpuTrainArena`] dispatch for `prescreen_population`.

use core::mem::{size_of, size_of_val};

use zerocopy::IntoBytes;

use super::super::super::abi::TILE_FRAMES;
use super::super::super::dispatch::read_f32_vec;
use super::super::super::shaders::KernelId;
use super::super::{
    ArenaLimits, GpuTrainArena, aligned_upload, create_and_record_pass, encode_readback_copy,
    finish_readbacks,
};
use crate::error::TrainError;
use crate::runner::types::PrescreenInput;

/// Dispatches `prescreen_population` inside [`GpuTrainArena`].
pub(in super::super) fn prescreen_population(
    arena: &GpuTrainArena,
    input: &PrescreenInput<'_>,
) -> Result<Vec<f32>, TrainError> {
    let (num_seeds, num_frames, _num_quads, num_stems) = input.validate()?;
    let num_tiles = num_frames.div_ceil(TILE_FRAMES).max(1);
    let loss_bytes = (num_stems * num_seeds * num_tiles * size_of::<f32>()) as u64;
    let ctx = arena.context();
    let cap = ctx.max_storage_binding_bytes();
    let pipe = ctx.pipeline(KernelId::PrescreenPopulation);
    let dev = ctx.device();
    let queue = ctx.queue();

    let mut st_guard = arena.lock_state();
    let (encoder, staging) = {
        let st = &mut *st_guard;
        let budget = st.total_budget_bytes;
        let alloc = &mut st.allocated_bytes;
        let b_in = st.prescreen_in.ensure_storage(
            dev,
            size_of_val(input.input_audio) as u64,
            cap,
            budget,
            alloc,
        )?;
        let b_tgt = st.prescreen_tgt.ensure_storage(
            dev,
            size_of_val(input.target_audio) as u64,
            cap,
            budget,
            alloc,
        )?;
        let b_seeds = st.prescreen_seeds.ensure_storage(
            dev,
            size_of_val(input.seed_params) as u64,
            cap,
            budget,
            alloc,
        )?;
        let b_loss = st
            .prescreen_losses
            .ensure_storage(dev, loss_bytes, cap, budget, alloc)?;

        aligned_upload(queue, &b_in, input.input_audio);
        aligned_upload(queue, &b_tgt, input.target_audio);
        aligned_upload(queue, &b_seeds, input.seed_params);

        let mut encoder = dev.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("arena_prescreen"),
        });
        encoder.clear_buffer(&b_loss, 0, Some(loss_bytes));
        create_and_record_pass(
            dev,
            &mut encoder,
            &pipe,
            "prescreen_population",
            (num_seeds as u32, num_tiles as u32, num_stems as u32),
            input.uniforms.as_bytes(),
            &[&b_in, &b_tgt, &b_seeds, &b_loss],
        );
        let rb = encode_readback_copy(
            dev,
            &mut encoder,
            &b_loss,
            &mut st.readbacks[0],
            loss_bytes as usize,
            ArenaLimits {
                cap_bytes: cap,
                budget_bytes: budget,
            },
            &mut st.allocated_bytes,
        )?;
        (encoder, vec![rb])
    };

    let out = finish_readbacks(ctx, encoder, staging, &mut st_guard)?;
    drop(st_guard);
    read_f32_vec(&out[0])
}
