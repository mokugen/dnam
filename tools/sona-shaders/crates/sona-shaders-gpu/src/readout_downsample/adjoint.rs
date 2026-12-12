#![forbid(unsafe_code)]

//! `dir_mode == 2` (`READOUT_DIR_DOWNSAMPLE_CONTRACT_ADJ`) exact half-band FIR transpose and
//! `W_ro * Phi` pullback for `readout_downsample_256` inside `2,560 B` SRAM (`ADR-0030`,
//! `ref[train.pipeline.webgpu-scans-and-ozaki]`, `ref[arch.operators.differentiability]`).

use crate::abi::{
    READOUT_DOWNSAMPLE_BUF_FLOATS, READOUT_DOWNSAMPLE_HALO_FRAMES, READOUT_FILTER_BYPASS_1X,
    READOUT_FILTER_HB23_4X_TO_2X, READOUT_FLAG_MONO_4LANE, READOUT_PARAMS_VEC4_STRIDE,
    ReadoutDownsampleUniforms, TILE_FRAMES,
};
use crate::reduce::wg_barrier;
use crate::strip_math::{flush_vec4, flush_zero, load_vec4, store_f32, store_vec4};
#[cfg(all(target_arch = "spirv", feature = "subgroups"))]
use spirv_std::arch::subgroup_f_add;
use spirv_std::glam::{UVec3, Vec4};

use super::{dot12_fixed_tree, eval_hb_transpose, eval_l2_binomial_dot12_ch};

#[inline]
fn reduce_pair_in_bufs(
    buf_l: &mut [f32; READOUT_DOWNSAMPLE_BUF_FLOATS],
    buf_r: &mut [f32; READOUT_DOWNSAMPLE_BUF_FLOATS],
    lid: usize,
    va: f32,
    vb: f32,
    sg_lid: u32,
) -> (f32, f32) {
    let i = lid & 255;
    let (ca, cb) = {
        let a = flush_zero(va);
        let b = flush_zero(vb);
        #[cfg(all(target_arch = "spirv", feature = "subgroups"))]
        {
            let sa = subgroup_f_add(a);
            let sb = subgroup_f_add(b);
            if sg_lid == 0 { (sa, sb) } else { (0.0, 0.0) }
        }
        #[cfg(not(all(target_arch = "spirv", feature = "subgroups")))]
        {
            let _ = sg_lid;
            (a, b)
        }
    };
    buf_l[i] = ca;
    buf_r[i] = cb;
    wg_barrier();

    let mut stride = TILE_FRAMES >> 1;
    while stride > 0 {
        if i < stride {
            let p = i + stride;
            buf_l[i] += buf_l[p];
            buf_r[i] += buf_r[p];
        }
        wg_barrier();
        stride >>= 1;
    }
    let out = (flush_zero(buf_l[0]), flush_zero(buf_r[0]));
    wg_barrier();
    out
}

#[inline]
fn reduce_and_store_ro_vec4(
    buf_l: &mut [f32; READOUT_DOWNSAMPLE_BUF_FLOATS],
    buf_r: &mut [f32; READOUT_DOWNSAMPLE_BUF_FLOATS],
    lid: usize,
    sg_lid: u32,
    v: Vec4,
    weight_grads: &mut [Vec4],
    dst_idx: usize,
) {
    let (sx, sy) = reduce_pair_in_bufs(buf_l, buf_r, lid, v.x, v.y, sg_lid);
    let (sz, sw) = reduce_pair_in_bufs(buf_l, buf_r, lid, v.z, v.w, sg_lid);
    if lid == 0 {
        store_vec4(weight_grads, dst_idx, Vec4::new(sx, sy, sz, sw));
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn eval_hb_transpose_shifted(
    buf: &[f32; READOUT_DOWNSAMPLE_BUF_FLOATS],
    out_tile0: usize,
    m_core: usize,
    shift: usize,
    num_core: usize,
    is_active: bool,
    filter: u32,
    mode_flags: u32,
) -> f32 {
    if is_active && m_core + shift < num_core {
        eval_hb_transpose(buf, out_tile0, m_core + shift, filter, mode_flags)
    } else {
        0.0
    }
}

/// Runs exact FIR-transpose pullback into `dL/dL_2` (`primary_out`), `dL/dL_4` (`l4_adj_out`),
/// and per-tile reduced `weight_grads`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn run_downsample_contract_adj(
    wg_id: UVec3,
    lid: usize,
    sg_lid: u32,
    uniforms: &ReadoutDownsampleUniforms,
    l2_taps: &[Vec4],
    l4_taps: &[Vec4],
    readout_params: &[Vec4],
    upstream_adj: &[Vec4],
    primary_out: &mut [f32],
    l4_adj_out: &mut [Vec4],
    weight_grads: &mut [Vec4],
    buf_l: &mut [f32; READOUT_DOWNSAMPLE_BUF_FLOATS],
    buf_r: &mut [f32; READOUT_DOWNSAMPLE_BUF_FLOATS],
) {
    let num_core = uniforms.num_core_frames as usize;
    let num_out = uniforms.num_out_frames as usize;
    let num_strips = uniforms.num_strips as usize;
    let num_stems = uniforms.num_stems as usize;
    let is_mono = (uniforms.mode_flags & READOUT_FLAG_MONO_4LANE) != 0;
    let filter = uniforms.filter_mode;
    let mode_flags = uniforms.mode_flags;
    let is_master4x = filter == READOUT_FILTER_HB23_4X_TO_2X;
    let is_decim = filter != READOUT_FILTER_BYPASS_1X;

    let tile_idx = wg_id.x as usize;
    let strip_idx = wg_id.y as usize;
    let stem_idx = wg_id.z as usize;
    let tile_frame0 = tile_idx * TILE_FRAMES;
    if strip_idx >= num_strips || stem_idx >= num_stems || tile_frame0 >= num_core {
        return;
    }

    let ss_idx = stem_idx * num_strips + strip_idx;
    let taps_stride = if is_mono { 3_usize } else { 6_usize };

    let out_tile0 = if is_decim {
        tile_frame0 >> 1
    } else {
        tile_frame0
    };
    let out_f = out_tile0 + lid;
    let adj_y_v = if out_f < num_out {
        load_vec4(upstream_adj, stem_idx * num_out + out_f)
    } else {
        Vec4::ZERO
    };
    buf_l[lid] = flush_zero(adj_y_v.x);
    buf_r[lid] = if is_mono { 0.0 } else { flush_zero(adj_y_v.y) };
    if lid < READOUT_DOWNSAMPLE_HALO_FRAMES {
        let out_h = out_tile0 + TILE_FRAMES + lid;
        let adj_h = if out_h < num_out {
            load_vec4(upstream_adj, stem_idx * num_out + out_h)
        } else {
            Vec4::ZERO
        };
        buf_l[TILE_FRAMES + lid] = flush_zero(adj_h.x);
        buf_r[TILE_FRAMES + lid] = if is_mono { 0.0 } else { flush_zero(adj_h.y) };
    }
    wg_barrier();

    let m_core = tile_frame0 + lid;
    let is_active = m_core < num_core;
    let adj_s_l = if is_active {
        eval_hb_transpose(buf_l, out_tile0, m_core, filter, mode_flags)
    } else {
        0.0
    };
    let adj_s_r = if is_active && !is_mono {
        eval_hb_transpose(buf_r, out_tile0, m_core, filter, mode_flags)
    } else {
        0.0
    };
    let adj_s_l2_l = if is_master4x {
        let a1 = eval_hb_transpose_shifted(
            buf_l, out_tile0, m_core, 1, num_core, is_active, filter, mode_flags,
        );
        let a2 = eval_hb_transpose_shifted(
            buf_l, out_tile0, m_core, 2, num_core, is_active, filter, mode_flags,
        );
        let a3 = eval_hb_transpose_shifted(
            buf_l, out_tile0, m_core, 3, num_core, is_active, filter, mode_flags,
        );
        let a4 = eval_hb_transpose_shifted(
            buf_l, out_tile0, m_core, 4, num_core, is_active, filter, mode_flags,
        );
        0.0625 * ((adj_s_l + a4) + 4.0 * (a1 + a3) + 6.0 * a2)
    } else {
        let a1 = eval_hb_transpose_shifted(
            buf_l, out_tile0, m_core, 1, num_core, is_active, filter, mode_flags,
        );
        let a2 = eval_hb_transpose_shifted(
            buf_l, out_tile0, m_core, 2, num_core, is_active, filter, mode_flags,
        );
        0.25 * ((adj_s_l + a2) + 2.0 * a1)
    };
    let adj_s_l2_r = if !is_mono {
        if is_master4x {
            let a1 = eval_hb_transpose_shifted(
                buf_r, out_tile0, m_core, 1, num_core, is_active, filter, mode_flags,
            );
            let a2 = eval_hb_transpose_shifted(
                buf_r, out_tile0, m_core, 2, num_core, is_active, filter, mode_flags,
            );
            let a3 = eval_hb_transpose_shifted(
                buf_r, out_tile0, m_core, 3, num_core, is_active, filter, mode_flags,
            );
            let a4 = eval_hb_transpose_shifted(
                buf_r, out_tile0, m_core, 4, num_core, is_active, filter, mode_flags,
            );
            0.0625 * ((adj_s_r + a4) + 4.0 * (a1 + a3) + 6.0 * a2)
        } else {
            let a1 = eval_hb_transpose_shifted(
                buf_r, out_tile0, m_core, 1, num_core, is_active, filter, mode_flags,
            );
            let a2 = eval_hb_transpose_shifted(
                buf_r, out_tile0, m_core, 2, num_core, is_active, filter, mode_flags,
            );
            0.25 * ((adj_s_r + a2) + 2.0 * a1)
        }
    } else {
        0.0
    };
    wg_barrier();

    let pb = ss_idx * READOUT_PARAMS_VEC4_STRIDE;
    let w_l2_l = [
        load_vec4(readout_params, pb),
        load_vec4(readout_params, pb + 1),
        load_vec4(readout_params, pb + 2),
    ];
    let w_l4_l = [
        load_vec4(readout_params, pb + 3),
        load_vec4(readout_params, pb + 4),
        load_vec4(readout_params, pb + 5),
    ];
    let w_l2_r = [
        load_vec4(readout_params, pb + 6),
        load_vec4(readout_params, pb + 7),
        load_vec4(readout_params, pb + 8),
    ];
    let w_l4_r = [
        load_vec4(readout_params, pb + 9),
        load_vec4(readout_params, pb + 10),
        load_vec4(readout_params, pb + 11),
    ];
    let g_strip = flush_zero(load_vec4(readout_params, pb + 12).x);

    let mut d_w_l2_l = [Vec4::ZERO; 3];
    let mut d_w_l4_l = [Vec4::ZERO; 3];
    let mut d_w_l2_r = [Vec4::ZERO; 3];
    let mut d_w_l4_r = [Vec4::ZERO; 3];
    let mut d_g_strip = 0.0_f32;

    if is_active {
        let ss_frame = ss_idx * num_core + m_core;
        let f_base = ss_frame * taps_stride;
        let l2_lp_l = load_vec4(l2_taps, f_base);
        let l2_bp_l = load_vec4(l2_taps, f_base + 1);
        let l2_hp_l = load_vec4(l2_taps, f_base + 2);
        let l4_lp_l = load_vec4(l4_taps, f_base);
        let l4_bp_l = load_vec4(l4_taps, f_base + 1);
        let l4_hp_l = load_vec4(l4_taps, f_base + 2);

        let adj_ro_l4_l = adj_s_l * g_strip;
        let adj_ro_l2_l = adj_s_l2_l * g_strip;
        d_w_l2_l[0] = l2_lp_l * adj_ro_l2_l;
        d_w_l2_l[1] = l2_bp_l * adj_ro_l2_l;
        d_w_l2_l[2] = l2_hp_l * adj_ro_l2_l;
        d_w_l4_l[0] = l4_lp_l * adj_ro_l4_l;
        d_w_l4_l[1] = l4_bp_l * adj_ro_l4_l;
        d_w_l4_l[2] = l4_hp_l * adj_ro_l4_l;

        let l4_val_l = dot12_fixed_tree(l4_lp_l, l4_bp_l, l4_hp_l, w_l4_l[0], w_l4_l[1], w_l4_l[2]);
        let l2_del_val_l = eval_l2_binomial_dot12_ch(
            ss_idx,
            m_core,
            num_core,
            taps_stride,
            0,
            is_master4x,
            l2_taps,
            w_l2_l[0],
            w_l2_l[1],
            w_l2_l[2],
        );
        d_g_strip += adj_s_l * (l2_del_val_l + l4_val_l);

        store_vec4(l4_adj_out, f_base, flush_vec4(w_l4_l[0] * adj_ro_l4_l));
        store_vec4(l4_adj_out, f_base + 1, flush_vec4(w_l4_l[1] * adj_ro_l4_l));
        store_vec4(l4_adj_out, f_base + 2, flush_vec4(w_l4_l[2] * adj_ro_l4_l));

        let mut g_idx = 0_usize;
        while g_idx < 3 {
            let v = flush_vec4(w_l2_l[g_idx] * adj_ro_l2_l);
            let p4 = (f_base + g_idx) * 4;
            store_f32(primary_out, p4, v.x);
            store_f32(primary_out, p4 + 1, v.y);
            store_f32(primary_out, p4 + 2, v.z);
            store_f32(primary_out, p4 + 3, v.w);
            g_idx += 1;
        }

        if !is_mono {
            let l2_lp_r = load_vec4(l2_taps, f_base + 3);
            let l2_bp_r = load_vec4(l2_taps, f_base + 4);
            let l2_hp_r = load_vec4(l2_taps, f_base + 5);
            let l4_lp_r = load_vec4(l4_taps, f_base + 3);
            let l4_bp_r = load_vec4(l4_taps, f_base + 4);
            let l4_hp_r = load_vec4(l4_taps, f_base + 5);

            let adj_ro_l4_r = adj_s_r * g_strip;
            let adj_ro_l2_r = adj_s_l2_r * g_strip;
            d_w_l2_r[0] = l2_lp_r * adj_ro_l2_r;
            d_w_l2_r[1] = l2_bp_r * adj_ro_l2_r;
            d_w_l2_r[2] = l2_hp_r * adj_ro_l2_r;
            d_w_l4_r[0] = l4_lp_r * adj_ro_l4_r;
            d_w_l4_r[1] = l4_bp_r * adj_ro_l4_r;
            d_w_l4_r[2] = l4_hp_r * adj_ro_l4_r;

            let l4_val_r =
                dot12_fixed_tree(l4_lp_r, l4_bp_r, l4_hp_r, w_l4_r[0], w_l4_r[1], w_l4_r[2]);
            let l2_del_val_r = eval_l2_binomial_dot12_ch(
                ss_idx,
                m_core,
                num_core,
                taps_stride,
                3,
                is_master4x,
                l2_taps,
                w_l2_r[0],
                w_l2_r[1],
                w_l2_r[2],
            );
            d_g_strip += adj_s_r * (l2_del_val_r + l4_val_r);

            store_vec4(l4_adj_out, f_base + 3, flush_vec4(w_l4_r[0] * adj_ro_l4_r));
            store_vec4(l4_adj_out, f_base + 4, flush_vec4(w_l4_r[1] * adj_ro_l4_r));
            store_vec4(l4_adj_out, f_base + 5, flush_vec4(w_l4_r[2] * adj_ro_l4_r));

            let mut gr_idx = 0_usize;
            while gr_idx < 3 {
                let v = flush_vec4(w_l2_r[gr_idx] * adj_ro_l2_r);
                let p4 = (f_base + 3 + gr_idx) * 4;
                store_f32(primary_out, p4, v.x);
                store_f32(primary_out, p4 + 1, v.y);
                store_f32(primary_out, p4 + 2, v.z);
                store_f32(primary_out, p4 + 3, v.w);
                gr_idx += 1;
            }
        }
    }

    let num_core_tiles = (num_core + TILE_FRAMES - 1) >> 8;
    let gb = (ss_idx * num_core_tiles + tile_idx) * READOUT_PARAMS_VEC4_STRIDE;
    reduce_and_store_ro_vec4(buf_l, buf_r, lid, sg_lid, d_w_l2_l[0], weight_grads, gb);
    reduce_and_store_ro_vec4(buf_l, buf_r, lid, sg_lid, d_w_l2_l[1], weight_grads, gb + 1);
    reduce_and_store_ro_vec4(buf_l, buf_r, lid, sg_lid, d_w_l2_l[2], weight_grads, gb + 2);
    reduce_and_store_ro_vec4(buf_l, buf_r, lid, sg_lid, d_w_l4_l[0], weight_grads, gb + 3);
    reduce_and_store_ro_vec4(buf_l, buf_r, lid, sg_lid, d_w_l4_l[1], weight_grads, gb + 4);
    reduce_and_store_ro_vec4(buf_l, buf_r, lid, sg_lid, d_w_l4_l[2], weight_grads, gb + 5);
    if !is_mono {
        reduce_and_store_ro_vec4(buf_l, buf_r, lid, sg_lid, d_w_l2_r[0], weight_grads, gb + 6);
        reduce_and_store_ro_vec4(buf_l, buf_r, lid, sg_lid, d_w_l2_r[1], weight_grads, gb + 7);
        reduce_and_store_ro_vec4(buf_l, buf_r, lid, sg_lid, d_w_l2_r[2], weight_grads, gb + 8);
        reduce_and_store_ro_vec4(buf_l, buf_r, lid, sg_lid, d_w_l4_r[0], weight_grads, gb + 9);
        reduce_and_store_ro_vec4(
            buf_l,
            buf_r,
            lid,
            sg_lid,
            d_w_l4_r[1],
            weight_grads,
            gb + 10,
        );
        reduce_and_store_ro_vec4(
            buf_l,
            buf_r,
            lid,
            sg_lid,
            d_w_l4_r[2],
            weight_grads,
            gb + 11,
        );
    }
    let (sg, _) = reduce_pair_in_bufs(buf_l, buf_r, lid, d_g_strip, 0.0, sg_lid);
    if lid == 0 {
        store_vec4(weight_grads, gb + 12, Vec4::new(sg, 0.0, 0.0, 0.0));
    }
}
