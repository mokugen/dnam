#![forbid(unsafe_code)]

//! Pass 1 of `strip_ds_adj_256`: 4-way per-thread contracted `1,024`-tile (`262,144`-subsample)
//! exact coupled upper-triangular `(lam_e, lam_p)` reverse suffix spine scan inside `3,136 B`
//! workgroup SRAM (`ADR-0030`, `ref[train.pipeline.webgpu-scans-and-ozaki]`).

use crate::abi::{DS_EXIT_ADJ_VEC4_STRIDE, DS_TILE_ADJ_VEC4_STRIDE, STRIP_DS_SCAN_FLOATS};
use crate::reduce::wg_barrier;
use crate::strip_math::{flush_zero, get_lane, load_vec4, set_lane, store_vec4};
use crate::strip_scans::{TriAdjElem, apply_tri_adj, compose_tri_adj, tri_adj_reverse_suffix_256};
use spirv_std::glam::Vec4;

#[inline(always)]
pub(crate) fn ds_tile_base(
    total_ss: usize,
    ss_idx: usize,
    num_tiles: usize,
    tile_idx: usize,
) -> usize {
    total_ss * DS_EXIT_ADJ_VEC4_STRIDE + (ss_idx * num_tiles + tile_idx) * DS_TILE_ADJ_VEC4_STRIDE
}

/// Pass 1 (`(1, S, B)`): exact reverse suffix scan over up to `1,024` per-tile coupled
/// `(lam_e, lam_p)` `TriAdjElem` summaries inside `DS_TILE_ADJ_VEC4_STRIDE == 10` slots.
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn run_ds_adj_pass1(
    lid: usize,
    ss_idx: usize,
    total_ss: usize,
    num_tiles: usize,
    is_mono: bool,
    tile_adj_boundaries: &mut [Vec4],
    scan_scratch: &mut [f32; STRIP_DS_SCAN_FLOATS],
) {
    let hdr = ss_idx * DS_EXIT_ADJ_VEC4_STRIDE;
    let in_exit_e_l = load_vec4(tile_adj_boundaries, hdr);
    let in_exit_e_r = load_vec4(tile_adj_boundaries, hdr + 1);
    let mut out_entry_e_l = Vec4::ZERO;
    let mut out_entry_e_r = Vec4::ZERO;

    let mut res_e_l = [Vec4::ZERO; 4];
    let mut res_e_r = [Vec4::ZERO; 4];
    let mut res_p_l = [Vec4::ZERO; 4];
    let mut res_p_r = [Vec4::ZERO; 4];

    let num_ch = if is_mono { 1_usize } else { 2_usize };
    let mut ch = 0_usize;
    while ch < num_ch {
        let mut lane = 0_usize;
        while lane < 4 {
            let mut elems = [TriAdjElem::identity(); 4];
            let mut k = 0_usize;
            while k < 4 {
                let t = lid * 4 + k;
                if t < num_tiles {
                    let tb = ds_tile_base(total_ss, ss_idx, num_tiles, t);
                    elems[k] = TriAdjElem {
                        a_ee: get_lane(load_vec4(tile_adj_boundaries, tb + ch), lane),
                        b_e: get_lane(load_vec4(tile_adj_boundaries, tb + 2 + ch), lane),
                        a_ep: get_lane(load_vec4(tile_adj_boundaries, tb + 4 + ch), lane),
                        a_pp: get_lane(load_vec4(tile_adj_boundaries, tb + 6 + ch), lane),
                        b_p: get_lane(load_vec4(tile_adj_boundaries, tb + 8 + ch), lane),
                    };
                }
                k += 1;
            }

            let s23 = compose_tri_adj(elems[2], elems[3]);
            let s123 = compose_tri_adj(elems[1], s23);
            let s0123 = compose_tri_adj(elems[0], s123);

            let exit_e = if ch == 0 {
                get_lane(in_exit_e_l, lane)
            } else {
                get_lane(in_exit_e_r, lane)
            };
            let (wave_sum, adj_after_3) =
                tri_adj_reverse_suffix_256(scan_scratch, lid, s0123, [exit_e, 0.0]);
            let adj_after_2 = apply_tri_adj(elems[3], adj_after_3);
            let adj_after_1 = apply_tri_adj(elems[2], adj_after_2);
            let adj_after_0 = apply_tri_adj(elems[1], adj_after_1);
            let adjs = [adj_after_0, adj_after_1, adj_after_2, adj_after_3];

            let mut j = 0_usize;
            while j < 4 {
                if ch == 0 {
                    set_lane(&mut res_e_l[j], lane, flush_zero(adjs[j][0]));
                    set_lane(&mut res_p_l[j], lane, flush_zero(adjs[j][1]));
                } else {
                    set_lane(&mut res_e_r[j], lane, flush_zero(adjs[j][0]));
                    set_lane(&mut res_p_r[j], lane, flush_zero(adjs[j][1]));
                }
                j += 1;
            }
            if lid == 0 {
                let entry = apply_tri_adj(wave_sum, [exit_e, 0.0]);
                if ch == 0 {
                    set_lane(&mut out_entry_e_l, lane, flush_zero(entry[0]));
                } else {
                    set_lane(&mut out_entry_e_r, lane, flush_zero(entry[0]));
                }
            }
            lane += 1;
        }
        ch += 1;
    }

    // All threads have finished reading tile_adj_boundaries before overwriting slots 4..7.
    wg_barrier();
    let mut k = 0_usize;
    while k < 4 {
        let t = lid * 4 + k;
        if t < num_tiles {
            let tb = ds_tile_base(total_ss, ss_idx, num_tiles, t);
            store_vec4(tile_adj_boundaries, tb + 4, res_e_l[k]);
            store_vec4(tile_adj_boundaries, tb + 6, res_p_l[k]);
            if !is_mono {
                store_vec4(tile_adj_boundaries, tb + 5, res_e_r[k]);
                store_vec4(tile_adj_boundaries, tb + 7, res_p_r[k]);
            }
        }
        k += 1;
    }
    if lid == 0 {
        store_vec4(tile_adj_boundaries, hdr + 6, out_entry_e_l);
        if !is_mono {
            store_vec4(tile_adj_boundaries, hdr + 7, out_entry_e_r);
        }
    }
}
