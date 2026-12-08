//! Compute pass encoding, aligned buffer upload, and sentinel-guarded readback helpers for
//! [`super::GpuTrainArena`].

use zerocopy::{Immutable, IntoBytes};

use super::super::context::WgpuContext;
use super::super::dispatch::{create_uniform_buffer, submit_and_readback_with_sentinel};
use super::{ArenaLimits, ArenaSlot, ArenaState};
use crate::error::TrainError;

pub(super) fn create_and_record_pass(
    device: &wgpu::Device,
    encoder: &mut wgpu::CommandEncoder,
    pipeline: &wgpu::ComputePipeline,
    label: &str,
    workgroups: (u32, u32, u32),
    uniform_bytes: &[u8],
    bindings: &[&wgpu::Buffer],
) {
    let u_buf = create_uniform_buffer(device, label, uniform_bytes);
    let mut entries = Vec::with_capacity(1 + bindings.len());
    entries.push(wgpu::BindGroupEntry {
        binding: 0,
        resource: u_buf.as_entire_binding(),
    });
    for (idx, buf) in bindings.iter().enumerate() {
        entries.push(wgpu::BindGroupEntry {
            binding: (idx + 1) as u32,
            resource: buf.as_entire_binding(),
        });
    }
    let bgl = pipeline.get_bind_group_layout(0);
    let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(label),
        layout: &bgl,
        entries: &entries,
    });
    let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
        label: Some(label),
        timestamp_writes: None,
    });
    cpass.set_pipeline(pipeline);
    cpass.set_bind_group(0, &bg, &[]);
    cpass.dispatch_workgroups(workgroups.0, workgroups.1, workgroups.2);
}

pub(super) fn aligned_upload<T: IntoBytes + Immutable>(
    queue: &wgpu::Queue,
    buf: &wgpu::Buffer,
    slice: &[T],
) {
    let bytes = slice.as_bytes();
    if !bytes.is_empty() {
        queue.write_buffer(buf, 0, bytes);
    }
}

pub(super) fn encode_readback_copy(
    device: &wgpu::Device,
    encoder: &mut wgpu::CommandEncoder,
    src: &wgpu::Buffer,
    rb_slot: &mut ArenaSlot,
    keep_bytes: usize,
    limits: ArenaLimits,
    allocated_bytes: &mut u64,
) -> Result<(wgpu::Buffer, usize), TrainError> {
    let copy_len = ((keep_bytes.max(4) + 3) & !3) as u64;
    let rb = rb_slot.ensure_readback(
        device,
        copy_len,
        limits.cap_bytes,
        limits.budget_bytes,
        allocated_bytes,
    )?;
    encoder.copy_buffer_to_buffer(src, 0, &rb, 0, copy_len);
    Ok((rb, keep_bytes))
}

pub(super) fn finish_readbacks(
    ctx: &WgpuContext,
    mut encoder: wgpu::CommandEncoder,
    staging: Vec<(wgpu::Buffer, usize)>,
    st: &mut ArenaState,
) -> Result<Vec<Vec<u8>>, TrainError> {
    let (seq, src, rb) = st.prepare_sentinel(ctx.device(), ctx.queue());
    encoder.copy_buffer_to_buffer(&src, 0, &rb, 0, 16);
    submit_and_readback_with_sentinel(
        ctx.device(),
        ctx.queue(),
        encoder,
        staging,
        Some((&rb, seq)),
    )
}
