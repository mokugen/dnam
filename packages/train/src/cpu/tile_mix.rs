//! CPU deterministic reference for `tile_mix_fwd_adj` (`dir_mode in 0..=3`) and wave-batched
//! forward cascade / reverse BPTT (`Waves 0..=3` / `Waves 3..=0`) matching `GpuTrainArena`
//! (`ref[train.pipeline.webgpu-scans-and-ozaki]`).

mod direct_ops;
mod wave_adjoint;
mod wave_forward;

pub use direct_ops::run_tile_mix_fwd_adj_cpu;
pub(crate) use direct_ops::{
    compute_tile_partial_weight_grads_into, compute_tile_weight_grads_direct,
    run_tile_mix_forward_in_place, run_tile_mix_pullback_in_place,
};
pub use wave_adjoint::run_wave_core_adjoint_cpu;
pub use wave_forward::run_wave_core_cascade_cpu;

use crate::gpu::abi::{BLOCK_WAVE_ALL, TILE_FRAMES, block_quad_count, resolve_quad_idx};

const _: () = assert!(TILE_FRAMES == 256);

#[inline]
pub(super) fn flush_zero_vec4(v: [f32; 4]) -> [f32; 4] {
    v.map(|x| if x == 0.0 || !x.is_finite() { 0.0 } else { x })
}

#[inline]
pub(super) fn flush_zero_f32(x: f32) -> f32 {
    if x == 0.0 || !x.is_finite() { 0.0 } else { x }
}

pub(super) fn wave_quads(block_wave: u32, num_quads: usize) -> Vec<usize> {
    if block_wave == BLOCK_WAVE_ALL {
        (0..num_quads).collect()
    } else {
        let count = block_quad_count((block_wave & 3) as usize, num_quads);
        (0..count)
            .filter_map(|ql| {
                let q = resolve_quad_idx(block_wave, ql, num_quads);
                (q < num_quads).then_some(q)
            })
            .collect()
    }
}

pub(super) fn load_mat4(descriptors: &[[f32; 4]], base: usize) -> [[f32; 4]; 4] {
    [
        descriptors[base],
        descriptors[base + 1],
        descriptors[base + 2],
        descriptors[base + 3],
    ]
}

pub(super) fn accum_col_major(acc: &mut [f32; 4], mat: &[[f32; 4]; 4], src: [f32; 4]) {
    for d in 0..4 {
        acc[d] += mat[0][d] * src[0] + mat[1][d] * src[1] + mat[2][d] * src[2] + mat[3][d] * src[3];
    }
}

pub(super) fn accum_transpose_dot(acc: &mut [f32; 4], mat: &[[f32; 4]; 4], downstream: [f32; 4]) {
    for s in 0..4 {
        acc[s] += mat[s][0] * downstream[0]
            + mat[s][1] * downstream[1]
            + mat[s][2] * downstream[2]
            + mat[s][3] * downstream[3];
    }
}

pub(super) fn tree_sum_f32(vals: &[f32]) -> f32 {
    if vals.is_empty() {
        return 0.0;
    }
    if vals.len() <= TILE_FRAMES {
        let mut buf = [0.0_f32; TILE_FRAMES];
        let mut len = vals.len();
        buf[..len].copy_from_slice(vals);
        while len > 1 {
            let next_len = len.div_ceil(2);
            for i in 0..(len / 2) {
                buf[i] = buf[2 * i] + buf[2 * i + 1];
            }
            if len % 2 == 1 {
                buf[next_len - 1] = buf[len - 1];
            }
            len = next_len;
        }
        return buf[0];
    }
    let mut cur = vals.to_vec();
    let mut next = Vec::with_capacity(cur.len().div_ceil(2));
    while cur.len() > 1 {
        next.clear();
        for pair in cur.chunks(2) {
            next.push(pair.iter().copied().sum());
        }
        core::mem::swap(&mut cur, &mut next);
    }
    cur[0]
}
