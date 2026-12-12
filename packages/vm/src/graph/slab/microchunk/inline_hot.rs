//! Always-inlined microchunk/block/frame entrypoints for `x86_64` `#[target_feature]` dispatch
//! (`#![no_std]`, `!alloc`, `#![forbid(unsafe_code)]`, `0-ULP` parity).

#![forbid(unsafe_code)]

#[cfg(target_arch = "x86_64")]
use crate::graph::GraphBackend;
#[cfg(target_arch = "x86_64")]
use crate::graph::slab::layout::SonaHotSlab;
#[cfg(target_arch = "x86_64")]
use crate::types::VmError;

#[cfg(target_arch = "x86_64")]
use super::telemetry::BlockTelemetry;
#[cfg(target_arch = "x86_64")]
use super::{process_block_impl, step_frame_with_telem};

/// Always-inlined `step_frame_sona` for `#[target_feature]` dispatch (`0-ULP` parity).
#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub(crate) fn step_frame_sona_inline<B: GraphBackend>(
    slab: &mut SonaHotSlab<'_, B>,
    in_l: f32,
    in_r: f32,
) -> Result<(f32, f32), VmError> {
    let mut tel = BlockTelemetry::begin_block(slab);
    let out = step_frame_with_telem::<B, true>(slab, in_l, in_r, &mut tel)?;
    tel.flush_into(slab);
    Ok(out)
}

/// Always-inlined `process_tick16_const` for `#[target_feature]` dispatch (`0-ULP` parity).
#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub(crate) fn process_tick16_const_inline<B: GraphBackend>(
    slab: &mut SonaHotSlab<'_, B>,
    in_l: &[f32; 16],
    in_r: &[f32; 16],
    out_l: &mut [f32; 16],
    out_r: &mut [f32; 16],
) -> Result<(), VmError> {
    process_block_impl::<B, true>(slab, in_l, in_r, out_l, out_r)
}

/// Always-inlined `process_block_sona` for `#[target_feature]` dispatch (`0-ULP` parity).
#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub(crate) fn process_block_sona_inline<B: GraphBackend>(
    slab: &mut SonaHotSlab<'_, B>,
    in_l: &[f32],
    in_r: &[f32],
    out_l: &mut [f32],
    out_r: &mut [f32],
) -> Result<(), VmError> {
    process_block_impl::<B, true>(slab, in_l, in_r, out_l, out_r)
}
