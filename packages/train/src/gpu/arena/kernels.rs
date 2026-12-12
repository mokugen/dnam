//! Persistent [`GpuTrainArena`] kernel dispatches (`ADR-0030`,
//! `ref[train.pipeline.webgpu-scans-and-ozaki]`).

mod ozaki_and_opt;
mod strip_v5;

pub(super) use ozaki_and_opt::{inner_opt_step, ozaki_gram_rhs_i32, ozaki_gram_rhs_split64};
pub(super) use strip_v5::{
    readout_downsample_256, strip_ds_adj_256, strip_ds_fwd_256, strip_lm_adj_256, strip_lm_fwd_256,
};

use core::mem::size_of_val;

use zerocopy::{Immutable, IntoBytes};

use super::{ArenaLimits, ArenaSlot, aligned_upload};
use crate::error::TrainError;

pub(super) fn upload_or_dummy<T: IntoBytes + Immutable>(
    dev: &wgpu::Device,
    queue: &wgpu::Queue,
    slot: &mut ArenaSlot,
    dummy: &mut ArenaSlot,
    slice: &[T],
    limits: ArenaLimits,
    alloc: &mut u64,
) -> Result<wgpu::Buffer, TrainError> {
    if slice.is_empty() {
        return dummy.ensure_storage(dev, 16, limits.cap_bytes, limits.budget_bytes, alloc);
    }
    let buf = slot.ensure_storage(
        dev,
        size_of_val(slice) as u64,
        limits.cap_bytes,
        limits.budget_bytes,
        alloc,
    )?;
    aligned_upload(queue, &buf, slice);
    Ok(buf)
}
