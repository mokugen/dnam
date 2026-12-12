#![forbid(unsafe_code)]

//! Fused `SONA v5.0` Atom `L` (unified LTV `TPT-SVF` + AP-chained `L_modal`) and Atom `M`
//! reverse-mode adjoint BPTT kernel (`strip_lm_adj_256`, exact `4,096 B` workgroup SRAM;
//! `ADR-0030`, `REQ-4.2`, `ref[train.pipeline.webgpu-scans-and-ozaki]`,
//! `ref[arch.operators.differentiability]`).

mod cell;
mod modal;

use crate::abi::{
    LM_EXIT_ADJ_VEC4_STRIDE, LM_PARAMS_VEC4_STRIDE, LM_TILE_ADJ_VEC4_STRIDE,
    STRIP_LM_FLAG_MODAL_SINGLE_BIQUAD, STRIP_LM_FLAG_MONO_4LANE, STRIP_LM_MODAL_BIQUAD_SHIFT,
    STRIP_LM_SCAN_FLOATS, STRIP_LM_STAGE_L_MODAL_AP, StripLmUniforms,
};
use crate::strip_math::{LmParamsUnpacked, flush_zero, get_lane, load_vec4, set_lane, store_vec4};
use crate::strip_scans::{reduce_sum_f32_4_in_lm_scratch, tpt_adjoint_reverse_suffix_256};
use dnam_kernels::{TptAdjointElem, apply_tpt_adjoint};
use spirv_std::glam::{UVec3, Vec4};

const _: () = assert!(STRIP_LM_SCAN_FLOATS == 1_024);
const _: () = assert!(LM_EXIT_ADJ_VEC4_STRIDE == 8 && LM_TILE_ADJ_VEC4_STRIDE == 16);

#[inline(always)]
pub(crate) fn tile_boundary_slot(
    total_ss: usize,
    ss_idx: usize,
    num_tiles: usize,
    tile_idx: usize,
    ch: usize,
    lane: usize,
) -> usize {
    let table_base = total_ss * LM_EXIT_ADJ_VEC4_STRIDE;
    let tile_base = table_base + (ss_idx * num_tiles + tile_idx) * LM_TILE_ADJ_VEC4_STRIDE;
    tile_base + (ch * 4 + lane) * 2
}

#[inline]
pub(crate) fn reduce_and_store_vec4(
    scratch: &mut [f32; STRIP_LM_SCAN_FLOATS],
    lid: usize,
    sg_lid: u32,
    val: Vec4,
    param_grads: &mut [Vec4],
    dst_idx: usize,
) {
    let s = reduce_sum_f32_4_in_lm_scratch(scratch, lid, [val.x, val.y, val.z, val.w], sg_lid);
    if lid == 0 {
        store_vec4(param_grads, dst_idx, Vec4::new(s[0], s[1], s[2], s[3]));
    }
}

/// Pass 1: reverse suffix scan over per-tile `TptAdjointElem` summaries (`num_tiles <= 256`).
#[allow(clippy::too_many_arguments)]
#[inline]
fn run_lm_adj_pass1(
    lid: usize,
    ss_idx: usize,
    total_ss: usize,
    num_tiles: usize,
    is_mono: bool,
    lane_start: usize,
    lane_end: usize,
    tile_adj_boundaries: &mut [Vec4],
    scan_scratch: &mut [f32; STRIP_LM_SCAN_FLOATS],
) {
    let hdr = ss_idx * LM_EXIT_ADJ_VEC4_STRIDE;
    let in_exit_s1_l = load_vec4(tile_adj_boundaries, hdr);
    let in_exit_s2_l = load_vec4(tile_adj_boundaries, hdr + 1);
    let in_exit_s1_r = load_vec4(tile_adj_boundaries, hdr + 2);
    let in_exit_s2_r = load_vec4(tile_adj_boundaries, hdr + 3);

    let mut out_s1_l = load_vec4(tile_adj_boundaries, hdr + 4);
    let mut out_s2_l = load_vec4(tile_adj_boundaries, hdr + 5);
    let mut out_s1_r = load_vec4(tile_adj_boundaries, hdr + 6);
    let mut out_s2_r = load_vec4(tile_adj_boundaries, hdr + 7);

    let num_ch = if is_mono { 1_usize } else { 2_usize };
    let mut ch = 0_usize;
    while ch < num_ch {
        let mut lane = lane_start;
        while lane < lane_end {
            let elem = if lid < num_tiles {
                let slot = tile_boundary_slot(total_ss, ss_idx, num_tiles, lid, ch, lane);
                let m = load_vec4(tile_adj_boundaries, slot);
                let g = load_vec4(tile_adj_boundaries, slot + 1);
                TptAdjointElem {
                    t00: m.x,
                    t01: m.y,
                    t10: m.z,
                    t11: m.w,
                    g0: g.x,
                    g1: g.y,
                }
            } else {
                TptAdjointElem::identity()
            };
            let exit_adj = if ch == 0 {
                [get_lane(in_exit_s1_l, lane), get_lane(in_exit_s2_l, lane)]
            } else {
                [get_lane(in_exit_s1_r, lane), get_lane(in_exit_s2_r, lane)]
            };
            let (wave_sum, resolved_out) =
                tpt_adjoint_reverse_suffix_256(scan_scratch, lid, elem, exit_adj);
            if lid < num_tiles {
                let slot = tile_boundary_slot(total_ss, ss_idx, num_tiles, lid, ch, lane);
                let prev_g = load_vec4(tile_adj_boundaries, slot + 1);
                store_vec4(
                    tile_adj_boundaries,
                    slot + 1,
                    Vec4::new(
                        prev_g.x,
                        prev_g.y,
                        flush_zero(resolved_out[0]),
                        flush_zero(resolved_out[1]),
                    ),
                );
            }
            if lid == 0 {
                let entry_adj = apply_tpt_adjoint(wave_sum, exit_adj);
                if ch == 0 {
                    set_lane(&mut out_s1_l, lane, flush_zero(entry_adj[0]));
                    set_lane(&mut out_s2_l, lane, flush_zero(entry_adj[1]));
                } else {
                    set_lane(&mut out_s1_r, lane, flush_zero(entry_adj[0]));
                    set_lane(&mut out_s2_r, lane, flush_zero(entry_adj[1]));
                }
            }
            lane += 1;
        }
        ch += 1;
    }

    if lid == 0 {
        store_vec4(tile_adj_boundaries, hdr + 4, out_s1_l);
        store_vec4(tile_adj_boundaries, hdr + 5, out_s2_l);
        if !is_mono {
            store_vec4(tile_adj_boundaries, hdr + 6, out_s1_r);
            store_vec4(tile_adj_boundaries, hdr + 7, out_s2_r);
        }
    }
}

/// Shared implementation of `strip_lm_adj_256` (`4,096 B` workgroup SRAM).
///
/// Dispatch:
/// - `pass_mode = 0`: `(num_tiles, num_strips, num_stems)`
/// - `pass_mode = 1`: `(1, num_strips, num_stems)` (`num_tiles <= 256`)
/// - `pass_mode = 2`: `(num_tiles, num_strips, num_stems)`
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn strip_lm_adj_256_impl(
    wg_id: UVec3,
    local_id: UVec3,
    sg_lid: u32,
    uniforms: &StripLmUniforms,
    inputs: &[Vec4],
    mod_inputs: &[Vec4],
    stage_params: &[Vec4],
    tile_checkpoints: &[Vec4],
    upstream_adjs: &[Vec4],
    downstream_adjs: &mut [Vec4],
    param_grads: &mut [Vec4],
    tile_adj_boundaries: &mut [Vec4],
    scan_scratch: &mut [f32; STRIP_LM_SCAN_FLOATS],
) {
    let lid = (local_id.x as usize) & 255;
    let strip_idx = wg_id.y as usize;
    let stem_idx = wg_id.z as usize;
    let num_strips = uniforms.num_strips as usize;
    let num_stems = uniforms.num_stems as usize;
    let num_frames = uniforms.num_frames as usize;
    let num_tiles = uniforms.num_tiles as usize;
    if strip_idx >= num_strips || stem_idx >= num_stems || num_tiles == 0 || num_frames == 0 {
        return;
    }

    let ss_idx = stem_idx * num_strips + strip_idx;
    let total_ss = num_stems * num_strips;
    let is_mono = (uniforms.mode_flags & STRIP_LM_FLAG_MONO_4LANE) != 0;
    let stage = uniforms.stage_mode;

    if uniforms.pass_mode == 1 {
        let (l_start, l_end) = if stage == STRIP_LM_STAGE_L_MODAL_AP
            && (uniforms.mode_flags & STRIP_LM_FLAG_MODAL_SINGLE_BIQUAD) != 0
        {
            let bq = ((uniforms.mode_flags >> STRIP_LM_MODAL_BIQUAD_SHIFT) & 3) as usize;
            (bq, bq + 1)
        } else {
            (0_usize, 4_usize)
        };
        run_lm_adj_pass1(
            lid,
            ss_idx,
            total_ss,
            num_tiles,
            is_mono,
            l_start,
            l_end,
            tile_adj_boundaries,
            scan_scratch,
        );
        return;
    }

    let tile_idx = (uniforms.tile_start as usize) + (wg_id.x as usize);
    if tile_idx >= num_tiles {
        return;
    }
    let params = LmParamsUnpacked::load(stage_params, ss_idx * LM_PARAMS_VEC4_STRIDE);

    if stage == STRIP_LM_STAGE_L_MODAL_AP {
        modal::run_l_modal_adj_tile(
            lid,
            sg_lid,
            tile_idx,
            ss_idx,
            total_ss,
            uniforms,
            &params,
            inputs,
            tile_checkpoints,
            upstream_adjs,
            downstream_adjs,
            param_grads,
            tile_adj_boundaries,
            scan_scratch,
        );
    } else {
        cell::run_ltv_lm_adj_tile(
            lid,
            sg_lid,
            tile_idx,
            stem_idx,
            ss_idx,
            total_ss,
            uniforms,
            &params,
            inputs,
            mod_inputs,
            tile_checkpoints,
            upstream_adjs,
            downstream_adjs,
            param_grads,
            tile_adj_boundaries,
            scan_scratch,
        );
    }
}
