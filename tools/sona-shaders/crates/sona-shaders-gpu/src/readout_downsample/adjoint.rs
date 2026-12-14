#![forbid(unsafe_code)]

//! `dir_mode == 2` (`READOUT_DIR_DOWNSAMPLE_CONTRACT_ADJ`) exact half-band FIR transpose,
//! optional core-rate `adj_s_core` injection, and `28`-feature `W_ro * Phi` pullback into
//! `dL/d(l2_taps)` + `dL/d(l4_taps)` (`primary_out`), `dL/d(l5_taps)` (`l5_adj_out`), and
//! `weight_grads` for `readout_downsample_256` inside `2,560 B` SRAM (`ADR-0030`,
//! `ref[train.pipeline.webgpu-scans-and-ozaki]`, `ref[arch.operators.differentiability]`).

use crate::abi::{
    READOUT_DOWNSAMPLE_BUF_FLOATS, READOUT_DOWNSAMPLE_HALO_FRAMES, READOUT_FILTER_BYPASS_1X,
    READOUT_FILTER_HB23_4X_TO_2X, READOUT_FLAG_HAS_S_CORE_ADJ, READOUT_FLAG_MONO_4LANE,
    READOUT_PARAMS_VEC4_STRIDE, ReadoutDownsampleUniforms, TILE_FRAMES, readout_param_slots,
};
use crate::reduce::wg_barrier;
use crate::strip_math::{flush_vec4, flush_zero, load_vec4, store_f32, store_vec4};
#[cfg(all(target_arch = "spirv", feature = "subgroups"))]
use spirv_std::arch::subgroup_f_add;
use spirv_std::glam::{UVec3, Vec4};

use super::{dot8_fixed_tree, dot12_fixed_tree, eval_hb_transpose, eval_l2_binomial_dot8_ch};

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
fn eval_total_core_adj_shifted(
    buf: &[f32; READOUT_DOWNSAMPLE_BUF_FLOATS],
    upstream_adj: &[Vec4],
    s_core_adj_stem_base: usize,
    has_s_core_adj: bool,
    is_right_ch: bool,
    out_tile0: usize,
    m_core: usize,
    shift: usize,
    num_core: usize,
    is_active: bool,
    filter: u32,
    mode_flags: u32,
) -> f32 {
    let m_sh = m_core + shift;
    if is_active && m_sh < num_core {
        let mut adj = eval_hb_transpose(buf, out_tile0, m_sh, filter, mode_flags);
        if has_s_core_adj {
            let sc = load_vec4(upstream_adj, s_core_adj_stem_base + m_sh);
            adj += flush_zero(if is_right_ch { sc.y } else { sc.x });
        }
        flush_zero(adj)
    } else {
        0.0
    }
}

#[inline(always)]
fn store_ortho_adj_pair(primary_out: &mut [f32], f32_base: usize, v0: Vec4, v1: Vec4) {
    store_f32(primary_out, f32_base, v0.x);
    store_f32(primary_out, f32_base + 1, v0.y);
    store_f32(primary_out, f32_base + 2, v0.z);
    store_f32(primary_out, f32_base + 3, v0.w);
    store_f32(primary_out, f32_base + 4, v1.x);
    store_f32(primary_out, f32_base + 5, v1.y);
    store_f32(primary_out, f32_base + 6, v1.z);
    store_f32(primary_out, f32_base + 7, v1.w);
}

/// Runs exact FIR-transpose + `adj_s_core` pullback into `dL/dL_2` + `dL/dL_4` (`primary_out`),
/// `dL/dL_5` (`l5_adj_out`), and per-tile reduced `weight_grads`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn run_downsample_contract_adj(
    wg_id: UVec3,
    lid: usize,
    sg_lid: u32,
    uniforms: &ReadoutDownsampleUniforms,
    l2_taps: &[Vec4],
    l4_taps: &[Vec4],
    l5_taps: &[Vec4],
    readout_params: &[Vec4],
    upstream_adj: &[Vec4],
    primary_out: &mut [f32],
    l5_adj_out: &mut [Vec4],
    weight_grads: &mut [Vec4],
    buf_l: &mut [f32; READOUT_DOWNSAMPLE_BUF_FLOATS],
    buf_r: &mut [f32; READOUT_DOWNSAMPLE_BUF_FLOATS],
) {
    let num_core = uniforms.num_core_frames as usize;
    let num_out = uniforms.num_out_frames as usize;
    let num_strips = uniforms.num_strips as usize;
    let num_stems = uniforms.num_stems as usize;
    let is_mono = (uniforms.mode_flags & READOUT_FLAG_MONO_4LANE) != 0;
    let has_s_core_adj = (uniforms.mode_flags & READOUT_FLAG_HAS_S_CORE_ADJ) != 0;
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
    let ortho_taps_stride = if is_mono { 2_usize } else { 4_usize };
    let l5_taps_stride = if is_mono { 3_usize } else { 6_usize };
    let l4_section_f32_off = num_stems * num_strips * num_core * ortho_taps_stride * 4;
    let s_core_adj_stem_base = num_stems * num_out + stem_idx * num_core;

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
    let adj_s_l = eval_total_core_adj_shifted(
        buf_l,
        upstream_adj,
        s_core_adj_stem_base,
        has_s_core_adj,
        false,
        out_tile0,
        m_core,
        0,
        num_core,
        is_active,
        filter,
        mode_flags,
    );
    let adj_s_r = if !is_mono {
        eval_total_core_adj_shifted(
            buf_r,
            upstream_adj,
            s_core_adj_stem_base,
            has_s_core_adj,
            true,
            out_tile0,
            m_core,
            0,
            num_core,
            is_active,
            filter,
            mode_flags,
        )
    } else {
        0.0
    };
    let a1_l = eval_total_core_adj_shifted(
        buf_l,
        upstream_adj,
        s_core_adj_stem_base,
        has_s_core_adj,
        false,
        out_tile0,
        m_core,
        1,
        num_core,
        is_active,
        filter,
        mode_flags,
    );
    let a2_l = eval_total_core_adj_shifted(
        buf_l,
        upstream_adj,
        s_core_adj_stem_base,
        has_s_core_adj,
        false,
        out_tile0,
        m_core,
        2,
        num_core,
        is_active,
        filter,
        mode_flags,
    );
    let adj_s_l2_l = if is_master4x {
        let a3_l = eval_total_core_adj_shifted(
            buf_l,
            upstream_adj,
            s_core_adj_stem_base,
            has_s_core_adj,
            false,
            out_tile0,
            m_core,
            3,
            num_core,
            is_active,
            filter,
            mode_flags,
        );
        let a4_l = eval_total_core_adj_shifted(
            buf_l,
            upstream_adj,
            s_core_adj_stem_base,
            has_s_core_adj,
            false,
            out_tile0,
            m_core,
            4,
            num_core,
            is_active,
            filter,
            mode_flags,
        );
        0.0625 * ((adj_s_l + a4_l) + 4.0 * (a1_l + a3_l) + 6.0 * a2_l)
    } else {
        0.25 * ((adj_s_l + a2_l) + 2.0 * a1_l)
    };
    let adj_s_l2_r = if !is_mono {
        let a1_r = eval_total_core_adj_shifted(
            buf_r,
            upstream_adj,
            s_core_adj_stem_base,
            has_s_core_adj,
            true,
            out_tile0,
            m_core,
            1,
            num_core,
            is_active,
            filter,
            mode_flags,
        );
        let a2_r = eval_total_core_adj_shifted(
            buf_r,
            upstream_adj,
            s_core_adj_stem_base,
            has_s_core_adj,
            true,
            out_tile0,
            m_core,
            2,
            num_core,
            is_active,
            filter,
            mode_flags,
        );
        if is_master4x {
            let a3_r = eval_total_core_adj_shifted(
                buf_r,
                upstream_adj,
                s_core_adj_stem_base,
                has_s_core_adj,
                true,
                out_tile0,
                m_core,
                3,
                num_core,
                is_active,
                filter,
                mode_flags,
            );
            let a4_r = eval_total_core_adj_shifted(
                buf_r,
                upstream_adj,
                s_core_adj_stem_base,
                has_s_core_adj,
                true,
                out_tile0,
                m_core,
                4,
                num_core,
                is_active,
                filter,
                mode_flags,
            );
            0.0625 * ((adj_s_r + a4_r) + 4.0 * (a1_r + a3_r) + 6.0 * a2_r)
        } else {
            0.25 * ((adj_s_r + a2_r) + 2.0 * a1_r)
        }
    } else {
        0.0
    };
    wg_barrier();

    let pb = ss_idx * READOUT_PARAMS_VEC4_STRIDE;
    let w_l2_l = [
        load_vec4(readout_params, pb + readout_param_slots::W_L2_L),
        load_vec4(readout_params, pb + readout_param_slots::W_L2_L + 1),
    ];
    let w_l4_l = [
        load_vec4(readout_params, pb + readout_param_slots::W_L4_L),
        load_vec4(readout_params, pb + readout_param_slots::W_L4_L + 1),
    ];
    let w_l5_l = [
        load_vec4(readout_params, pb + readout_param_slots::W_L5_L),
        load_vec4(readout_params, pb + readout_param_slots::W_L5_L + 1),
        load_vec4(readout_params, pb + readout_param_slots::W_L5_L + 2),
    ];
    let w_l2_r = [
        load_vec4(readout_params, pb + readout_param_slots::W_L2_R),
        load_vec4(readout_params, pb + readout_param_slots::W_L2_R + 1),
    ];
    let w_l4_r = [
        load_vec4(readout_params, pb + readout_param_slots::W_L4_R),
        load_vec4(readout_params, pb + readout_param_slots::W_L4_R + 1),
    ];
    let w_l5_r = [
        load_vec4(readout_params, pb + readout_param_slots::W_L5_R),
        load_vec4(readout_params, pb + readout_param_slots::W_L5_R + 1),
        load_vec4(readout_params, pb + readout_param_slots::W_L5_R + 2),
    ];
    let g_strip = flush_zero(load_vec4(readout_params, pb + readout_param_slots::G_STRIP).x);

    let mut d_w_l2_l = [Vec4::ZERO; 2];
    let mut d_w_l4_l = [Vec4::ZERO; 2];
    let mut d_w_l5_l = [Vec4::ZERO; 3];
    let mut d_w_l2_r = [Vec4::ZERO; 2];
    let mut d_w_l4_r = [Vec4::ZERO; 2];
    let mut d_w_l5_r = [Vec4::ZERO; 3];
    let mut d_g_strip = 0.0_f32;

    if is_active {
        let ss_frame = ss_idx * num_core + m_core;
        let f_ortho = ss_frame * ortho_taps_stride;
        let f_l5 = ss_frame * l5_taps_stride;
        let l2_lp_l = load_vec4(l2_taps, f_ortho);
        let l2_bp_l = load_vec4(l2_taps, f_ortho + 1);
        let l4_lp_l = load_vec4(l4_taps, f_ortho);
        let l4_bp_l = load_vec4(l4_taps, f_ortho + 1);
        let l5_lp_l = load_vec4(l5_taps, f_l5);
        let l5_bp_l = load_vec4(l5_taps, f_l5 + 1);
        let l5_hp_l = load_vec4(l5_taps, f_l5 + 2);

        let adj_ro_0_l = adj_s_l * g_strip;
        let adj_ro_l2_l = adj_s_l2_l * g_strip;
        d_w_l2_l[0] = l2_lp_l * adj_ro_l2_l;
        d_w_l2_l[1] = l2_bp_l * adj_ro_l2_l;
        d_w_l4_l[0] = l4_lp_l * adj_ro_0_l;
        d_w_l4_l[1] = l4_bp_l * adj_ro_0_l;
        d_w_l5_l[0] = l5_lp_l * adj_ro_0_l;
        d_w_l5_l[1] = l5_bp_l * adj_ro_0_l;
        d_w_l5_l[2] = l5_hp_l * adj_ro_0_l;

        let l4_val_l = dot8_fixed_tree(l4_lp_l, l4_bp_l, w_l4_l[0], w_l4_l[1]);
        let l5_val_l = dot12_fixed_tree(l5_lp_l, l5_bp_l, l5_hp_l, w_l5_l[0], w_l5_l[1], w_l5_l[2]);
        let l2_del_val_l = eval_l2_binomial_dot8_ch(
            ss_idx,
            m_core,
            num_core,
            ortho_taps_stride,
            0,
            is_master4x,
            l2_taps,
            w_l2_l[0],
            w_l2_l[1],
        );
        d_g_strip += adj_s_l * ((l2_del_val_l + l4_val_l) + l5_val_l);

        store_vec4(l5_adj_out, f_l5, flush_vec4(w_l5_l[0] * adj_ro_0_l));
        store_vec4(l5_adj_out, f_l5 + 1, flush_vec4(w_l5_l[1] * adj_ro_0_l));
        store_vec4(l5_adj_out, f_l5 + 2, flush_vec4(w_l5_l[2] * adj_ro_0_l));

        store_ortho_adj_pair(
            primary_out,
            f_ortho * 4,
            flush_vec4(w_l2_l[0] * adj_ro_l2_l),
            flush_vec4(w_l2_l[1] * adj_ro_l2_l),
        );
        store_ortho_adj_pair(
            primary_out,
            l4_section_f32_off + f_ortho * 4,
            flush_vec4(w_l4_l[0] * adj_ro_0_l),
            flush_vec4(w_l4_l[1] * adj_ro_0_l),
        );

        if !is_mono {
            let l2_lp_r = load_vec4(l2_taps, f_ortho + 2);
            let l2_bp_r = load_vec4(l2_taps, f_ortho + 3);
            let l4_lp_r = load_vec4(l4_taps, f_ortho + 2);
            let l4_bp_r = load_vec4(l4_taps, f_ortho + 3);
            let l5_lp_r = load_vec4(l5_taps, f_l5 + 3);
            let l5_bp_r = load_vec4(l5_taps, f_l5 + 4);
            let l5_hp_r = load_vec4(l5_taps, f_l5 + 5);

            let adj_ro_0_r = adj_s_r * g_strip;
            let adj_ro_l2_r = adj_s_l2_r * g_strip;
            d_w_l2_r[0] = l2_lp_r * adj_ro_l2_r;
            d_w_l2_r[1] = l2_bp_r * adj_ro_l2_r;
            d_w_l4_r[0] = l4_lp_r * adj_ro_0_r;
            d_w_l4_r[1] = l4_bp_r * adj_ro_0_r;
            d_w_l5_r[0] = l5_lp_r * adj_ro_0_r;
            d_w_l5_r[1] = l5_bp_r * adj_ro_0_r;
            d_w_l5_r[2] = l5_hp_r * adj_ro_0_r;

            let l4_val_r = dot8_fixed_tree(l4_lp_r, l4_bp_r, w_l4_r[0], w_l4_r[1]);
            let l5_val_r =
                dot12_fixed_tree(l5_lp_r, l5_bp_r, l5_hp_r, w_l5_r[0], w_l5_r[1], w_l5_r[2]);
            let l2_del_val_r = eval_l2_binomial_dot8_ch(
                ss_idx,
                m_core,
                num_core,
                ortho_taps_stride,
                2,
                is_master4x,
                l2_taps,
                w_l2_r[0],
                w_l2_r[1],
            );
            d_g_strip += adj_s_r * ((l2_del_val_r + l4_val_r) + l5_val_r);

            store_vec4(l5_adj_out, f_l5 + 3, flush_vec4(w_l5_r[0] * adj_ro_0_r));
            store_vec4(l5_adj_out, f_l5 + 4, flush_vec4(w_l5_r[1] * adj_ro_0_r));
            store_vec4(l5_adj_out, f_l5 + 5, flush_vec4(w_l5_r[2] * adj_ro_0_r));

            store_ortho_adj_pair(
                primary_out,
                (f_ortho + 2) * 4,
                flush_vec4(w_l2_r[0] * adj_ro_l2_r),
                flush_vec4(w_l2_r[1] * adj_ro_l2_r),
            );
            store_ortho_adj_pair(
                primary_out,
                l4_section_f32_off + (f_ortho + 2) * 4,
                flush_vec4(w_l4_r[0] * adj_ro_0_r),
                flush_vec4(w_l4_r[1] * adj_ro_0_r),
            );
        }
    }

    let num_core_tiles = (num_core + TILE_FRAMES - 1) >> 8;
    let gb = (ss_idx * num_core_tiles + tile_idx) * READOUT_PARAMS_VEC4_STRIDE;
    reduce_and_store_ro_vec4(
        buf_l,
        buf_r,
        lid,
        sg_lid,
        d_w_l2_l[0],
        weight_grads,
        gb + readout_param_slots::W_L2_L,
    );
    reduce_and_store_ro_vec4(
        buf_l,
        buf_r,
        lid,
        sg_lid,
        d_w_l2_l[1],
        weight_grads,
        gb + readout_param_slots::W_L2_L + 1,
    );
    reduce_and_store_ro_vec4(
        buf_l,
        buf_r,
        lid,
        sg_lid,
        d_w_l4_l[0],
        weight_grads,
        gb + readout_param_slots::W_L4_L,
    );
    reduce_and_store_ro_vec4(
        buf_l,
        buf_r,
        lid,
        sg_lid,
        d_w_l4_l[1],
        weight_grads,
        gb + readout_param_slots::W_L4_L + 1,
    );
    reduce_and_store_ro_vec4(
        buf_l,
        buf_r,
        lid,
        sg_lid,
        d_w_l5_l[0],
        weight_grads,
        gb + readout_param_slots::W_L5_L,
    );
    reduce_and_store_ro_vec4(
        buf_l,
        buf_r,
        lid,
        sg_lid,
        d_w_l5_l[1],
        weight_grads,
        gb + readout_param_slots::W_L5_L + 1,
    );
    reduce_and_store_ro_vec4(
        buf_l,
        buf_r,
        lid,
        sg_lid,
        d_w_l5_l[2],
        weight_grads,
        gb + readout_param_slots::W_L5_L + 2,
    );
    if !is_mono {
        reduce_and_store_ro_vec4(
            buf_l,
            buf_r,
            lid,
            sg_lid,
            d_w_l2_r[0],
            weight_grads,
            gb + readout_param_slots::W_L2_R,
        );
        reduce_and_store_ro_vec4(
            buf_l,
            buf_r,
            lid,
            sg_lid,
            d_w_l2_r[1],
            weight_grads,
            gb + readout_param_slots::W_L2_R + 1,
        );
        reduce_and_store_ro_vec4(
            buf_l,
            buf_r,
            lid,
            sg_lid,
            d_w_l4_r[0],
            weight_grads,
            gb + readout_param_slots::W_L4_R,
        );
        reduce_and_store_ro_vec4(
            buf_l,
            buf_r,
            lid,
            sg_lid,
            d_w_l4_r[1],
            weight_grads,
            gb + readout_param_slots::W_L4_R + 1,
        );
        reduce_and_store_ro_vec4(
            buf_l,
            buf_r,
            lid,
            sg_lid,
            d_w_l5_r[0],
            weight_grads,
            gb + readout_param_slots::W_L5_R,
        );
        reduce_and_store_ro_vec4(
            buf_l,
            buf_r,
            lid,
            sg_lid,
            d_w_l5_r[1],
            weight_grads,
            gb + readout_param_slots::W_L5_R + 1,
        );
        reduce_and_store_ro_vec4(
            buf_l,
            buf_r,
            lid,
            sg_lid,
            d_w_l5_r[2],
            weight_grads,
            gb + readout_param_slots::W_L5_R + 2,
        );
    }
    let (sg, _) = reduce_pair_in_bufs(buf_l, buf_r, lid, d_g_strip, 0.0, sg_lid);
    if lid == 0 {
        store_vec4(
            weight_grads,
            gb + readout_param_slots::G_STRIP,
            Vec4::new(sg, 0.0, 0.0, 0.0),
        );
    }
}
