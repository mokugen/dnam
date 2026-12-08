//! Shared chunk-slicing, frame-cap selection, and descriptor validation helpers for
//! wave-batched GPU forward and reverse cascades.

use dnam_kernels::SONA_V4_FRONT_SVF_SLOTS;

use super::super::super::abi::{FEATURE_VEC4_STRIDE, TILE_DESC_VEC4_STRIDE, TILE_FRAMES};
use crate::error::TrainError;
use crate::planner::{MAX_WEBGPU_BINDING_BYTES, WAVE_STREAMING_MAX_FRAMES};
use crate::runner::types::pack_tile_descriptor;

/// Maximum frames per chunk in wave-batched cascades (`8` tiles = `2,048` frames), bounding
/// per-command-buffer Metal execution under multi-process GPU contention.
pub(in super::super) const WAVE_METAL_CHUNK_MAX_FRAMES: usize = 8 * TILE_FRAMES;
const _: () = assert!(
    WAVE_METAL_CHUNK_MAX_FRAMES == 2_048
        && WAVE_METAL_CHUNK_MAX_FRAMES <= WAVE_STREAMING_MAX_FRAMES
        && (10 * WAVE_METAL_CHUNK_MAX_FRAMES * FEATURE_VEC4_STRIDE * 16) as u64
            <= MAX_WEBGPU_BINDING_BYTES
);

#[derive(Clone, Copy)]
pub(super) struct StemFrameSpan {
    pub stem_start: usize,
    pub cur_stems: usize,
    pub num_quads: usize,
    pub total_frames: usize,
    pub frame_start: usize,
    pub chunk_frames: usize,
    pub stride: usize,
    pub lead_pad: usize,
}

pub(super) fn slice_stem_frame_chunk<T: Copy>(
    src: &[T],
    span: StemFrameSpan,
    tail_pad: usize,
    zero: T,
) -> Vec<T> {
    let cur_q = span.cur_stems * span.num_quads;
    let local_frames = span.lead_pad + span.chunk_frames + tail_pad;
    let mut dst = vec![zero; cur_q * local_frames * span.stride];
    let q_offset = span.stem_start * span.num_quads;
    for ql in 0..cur_q {
        let qg = q_offset + ql;
        let src_off = (qg * span.total_frames + span.frame_start) * span.stride;
        let dst_off = (ql * local_frames + span.lead_pad) * span.stride;
        let count = span.chunk_frames * span.stride;
        dst[dst_off..dst_off + count].copy_from_slice(&src[src_off..src_off + count]);
    }
    dst
}

pub(super) fn store_stem_frame_chunk<T: Copy>(
    dst: &mut [T],
    src: &[T],
    span: StemFrameSpan,
    local_frames: usize,
) {
    let cur_q = span.cur_stems * span.num_quads;
    let q_offset = span.stem_start * span.num_quads;
    for ql in 0..cur_q {
        let qg = q_offset + ql;
        let src_off = (ql * local_frames + span.lead_pad) * span.stride;
        let dst_off = (qg * span.total_frames + span.frame_start) * span.stride;
        let count = span.chunk_frames * span.stride;
        dst[dst_off..dst_off + count].copy_from_slice(&src[src_off..src_off + count]);
    }
}

pub(super) fn choose_stream_frames<F: Fn(usize) -> bool>(
    max_cap: usize,
    max_req: usize,
    fits: F,
) -> usize {
    let mut frames = max_cap.min(max_req);
    frames = frames.div_ceil(TILE_FRAMES) * TILE_FRAMES;
    while frames > TILE_FRAMES && !fits(frames) {
        frames = (frames / 2 / TILE_FRAMES).max(1) * TILE_FRAMES;
    }
    frames.max(TILE_FRAMES)
}

pub(super) fn validate_descriptors(
    descriptors: &[[f32; 4]],
    active_tiles: usize,
    context: &'static str,
) -> Result<(), TrainError> {
    let need = active_tiles * TILE_DESC_VEC4_STRIDE;
    if descriptors.len() < need {
        return Err(TrainError::InvalidDimensions {
            context,
            expected: need,
            actual: descriptors.len(),
        });
    }
    Ok(())
}

pub(super) fn build_front_copy_descriptors(num_front: usize) -> Vec<[f32; 4]> {
    const IDENTITY_4X4: [[f32; 4]; 4] = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ];
    const ZERO_4X4: [[f32; 4]; 4] = [[0.0; 4]; 4];
    let mut out = Vec::with_capacity(num_front * TILE_DESC_VEC4_STRIDE);
    for (fi, &cq) in SONA_V4_FRONT_SVF_SLOTS[..num_front].iter().enumerate() {
        out.extend_from_slice(&pack_tile_descriptor(
            fi as u32,
            cq as u32,
            0,
            0,
            &IDENTITY_4X4,
            &ZERO_4X4,
            &ZERO_4X4,
        ));
    }
    out
}
