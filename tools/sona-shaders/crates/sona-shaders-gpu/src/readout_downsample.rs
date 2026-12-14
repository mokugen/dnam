#![forbid(unsafe_code)]

//! Fused `SONA v5.0` `28`-feature (`8` binomial `L_2` + `8` `L_4` + `12` `L_5`) strip readout
//! assembly, pre-downsample `W_ro * Phi` contraction (emitting optional core-rate `s_core` plus
//! decimated `HB31_LIVE` / `HB63` / `HB23` `2Ch` stereo & `1Ch` mono `y_strips`), and exact
//! FIR-transpose + `adj_s_core` reverse-mode adjoint kernel (`readout_downsample_256`, exact
//! `2,560 B` workgroup SRAM = `2 x 320 x f32`; `ADR-0030`, `REQ-4.2`,
//! `ref[train.pipeline.webgpu-scans-and-ozaki]`, `ref[arch.bounce.oversampling]`).

mod adjoint;
mod assemble;

use crate::abi::{
    READOUT_DIR_ASSEMBLE_PHI, READOUT_DIR_CONTRACT_DOWNSAMPLE_FWD,
    READOUT_DIR_DOWNSAMPLE_CONTRACT_ADJ, READOUT_DOWNSAMPLE_BUF_FLOATS,
    READOUT_DOWNSAMPLE_HALO_FRAMES, READOUT_FILTER_BYPASS_1X, READOUT_FILTER_HB23_4X_TO_2X,
    READOUT_FILTER_HB31_LIVE_2X, READOUT_FILTER_HB63_2X, READOUT_FLAG_EMIT_S_CORE,
    READOUT_FLAG_MONO_4LANE, READOUT_FLAG_RATE_MASK, READOUT_FLAG_RATE_SHIFT,
    READOUT_PARAMS_VEC4_STRIDE, ReadoutDownsampleUniforms, TILE_FRAMES, readout_param_slots,
};
use crate::reduce::wg_barrier;
use crate::strip_math::{flush_zero, load_vec4, store_f32, store_vec4};
use dnam_kernels::{
    DECIM47_CENTER_TAPS, DECIM47_EVEN_PAIR_COUNT, DECIM47_EVEN_PAIRS_OUTER, DECIM47_HALF_ORDER,
    DECIM47_ODD_PAIR_COUNT, DECIM47_ODD_PAIRS_OUTER, DECIM63_CENTER_TAPS, DECIM63_EVEN_PAIR_COUNT,
    DECIM63_EVEN_PAIRS_OUTER, DECIM63_HALF_ORDER, DECIM63_ODD_PAIR_COUNT, DECIM63_ODD_PAIRS_OUTER,
    HB23_DN_ODD_TAPS_OUTER, HB23_HALF_ORDER, HB23_ODD_TAP_COUNT,
};
use spirv_std::glam::{UVec3, Vec4};

const _: () = assert!(READOUT_DOWNSAMPLE_HALO_FRAMES == 64);
const _: () = assert!(READOUT_DOWNSAMPLE_BUF_FLOATS == 320);
const _: () = assert!(READOUT_PARAMS_VEC4_STRIDE == 16);
const _: () = assert!(2 * DECIM47_HALF_ORDER <= READOUT_DOWNSAMPLE_HALO_FRAMES);
const _: () = assert!(2 * DECIM63_HALF_ORDER <= READOUT_DOWNSAMPLE_HALO_FRAMES);

#[inline(always)]
fn decim47_table_from_flags(mode_flags: u32) -> usize {
    let sel = (mode_flags & READOUT_FLAG_RATE_MASK) >> READOUT_FLAG_RATE_SHIFT;
    if sel == 0 {
        1
    } else if sel == 1 {
        0
    } else {
        2
    }
}

#[inline(always)]
fn decim63_table_from_flags(mode_flags: u32) -> usize {
    let sel = (mode_flags & READOUT_FLAG_RATE_MASK) >> READOUT_FLAG_RATE_SHIFT;
    if sel == 0 {
        1
    } else if sel == 1 {
        0
    } else if sel == 2 {
        2
    } else {
        3
    }
}

#[inline(always)]
pub(crate) fn dot8_fixed_tree(lp: Vec4, bp: Vec4, w_lp: Vec4, w_bp: Vec4) -> f32 {
    let acc = lp * w_lp + bp * w_bp;
    (acc.x + acc.y) + (acc.z + acc.w)
}

#[inline(always)]
pub(crate) fn dot12_fixed_tree(
    lp: Vec4,
    bp: Vec4,
    hp: Vec4,
    w_lp: Vec4,
    w_bp: Vec4,
    w_hp: Vec4,
) -> f32 {
    let acc = (lp * w_lp + bp * w_bp) + hp * w_hp;
    (acc.x + acc.y) + (acc.z + acc.w)
}

#[inline(always)]
fn decim47_center(tbl: usize) -> f32 {
    if tbl == 0 {
        DECIM47_CENTER_TAPS[0]
    } else if tbl == 1 {
        DECIM47_CENTER_TAPS[1]
    } else {
        DECIM47_CENTER_TAPS[2]
    }
}

#[inline(always)]
fn decim47_odd(tbl: usize, k: usize) -> f32 {
    if tbl == 0 {
        DECIM47_ODD_PAIRS_OUTER[0][k]
    } else if tbl == 1 {
        DECIM47_ODD_PAIRS_OUTER[1][k]
    } else {
        DECIM47_ODD_PAIRS_OUTER[2][k]
    }
}

#[inline(always)]
fn decim47_even(tbl: usize, j: usize) -> f32 {
    if tbl == 0 {
        DECIM47_EVEN_PAIRS_OUTER[0][j]
    } else if tbl == 1 {
        DECIM47_EVEN_PAIRS_OUTER[1][j]
    } else {
        DECIM47_EVEN_PAIRS_OUTER[2][j]
    }
}

#[inline(always)]
fn decim63_center(tbl: usize) -> f32 {
    if tbl == 0 {
        DECIM63_CENTER_TAPS[0]
    } else if tbl == 1 {
        DECIM63_CENTER_TAPS[1]
    } else if tbl == 2 {
        DECIM63_CENTER_TAPS[2]
    } else {
        DECIM63_CENTER_TAPS[3]
    }
}

#[inline(always)]
fn decim63_odd(tbl: usize, k: usize) -> f32 {
    if tbl == 0 {
        DECIM63_ODD_PAIRS_OUTER[0][k]
    } else if tbl == 1 {
        DECIM63_ODD_PAIRS_OUTER[1][k]
    } else if tbl == 2 {
        DECIM63_ODD_PAIRS_OUTER[2][k]
    } else {
        DECIM63_ODD_PAIRS_OUTER[3][k]
    }
}

#[inline(always)]
fn decim63_even(tbl: usize, j: usize) -> f32 {
    if tbl == 0 {
        DECIM63_EVEN_PAIRS_OUTER[0][j]
    } else if tbl == 1 {
        DECIM63_EVEN_PAIRS_OUTER[1][j]
    } else if tbl == 2 {
        DECIM63_EVEN_PAIRS_OUTER[2][j]
    } else {
        DECIM63_EVEN_PAIRS_OUTER[3][j]
    }
}

#[inline(always)]
pub(crate) fn eval_hb_decimate(
    buf: &[f32; READOUT_DOWNSAMPLE_BUF_FLOATS],
    m0_buf: usize,
    filter_mode: u32,
    mode_flags: u32,
) -> f32 {
    if filter_mode == READOUT_FILTER_HB31_LIVE_2X {
        let tbl = decim47_table_from_flags(mode_flags);
        let h0 = decim47_center(tbl);
        let mut out = h0 * buf[m0_buf - DECIM47_HALF_ORDER]
            + decim47_odd(tbl, 0) * (buf[m0_buf] + buf[m0_buf - 2 * DECIM47_HALF_ORDER]);
        let mut k = 1_usize;
        while k < DECIM47_ODD_PAIR_COUNT {
            out += decim47_odd(tbl, k)
                * (buf[m0_buf - 2 * k] + buf[m0_buf - (2 * DECIM47_HALF_ORDER - 2 * k)]);
            k += 1;
        }
        let mut j = 0_usize;
        while j < DECIM47_EVEN_PAIR_COUNT {
            out += decim47_even(tbl, j)
                * (buf[m0_buf - 1 - 2 * j] + buf[m0_buf - (2 * DECIM47_HALF_ORDER - 1 - 2 * j)]);
            j += 1;
        }
        flush_zero(out)
    } else if filter_mode == READOUT_FILTER_HB63_2X {
        let tbl = decim63_table_from_flags(mode_flags);
        let h0 = decim63_center(tbl);
        let mut out = h0 * buf[m0_buf - DECIM63_HALF_ORDER]
            + decim63_odd(tbl, 0) * (buf[m0_buf] + buf[m0_buf - 2 * DECIM63_HALF_ORDER]);
        let mut k = 1_usize;
        while k < DECIM63_ODD_PAIR_COUNT {
            out += decim63_odd(tbl, k)
                * (buf[m0_buf - 2 * k] + buf[m0_buf - (2 * DECIM63_HALF_ORDER - 2 * k)]);
            k += 1;
        }
        let mut j = 0_usize;
        while j < DECIM63_EVEN_PAIR_COUNT {
            out += decim63_even(tbl, j)
                * (buf[m0_buf - 1 - 2 * j] + buf[m0_buf - (2 * DECIM63_HALF_ORDER - 1 - 2 * j)]);
            j += 1;
        }
        flush_zero(out)
    } else if filter_mode == READOUT_FILTER_HB23_4X_TO_2X {
        let d = HB23_DN_ODD_TAPS_OUTER;
        let mut out = 0.5 * buf[m0_buf - HB23_HALF_ORDER]
            + d[0] * (buf[m0_buf] + buf[m0_buf - 2 * HB23_HALF_ORDER]);
        let mut k = 1_usize;
        while k < HB23_ODD_TAP_COUNT {
            out += d[k] * (buf[m0_buf - 2 * k] + buf[m0_buf - (2 * HB23_HALF_ORDER - 2 * k)]);
            k += 1;
        }
        flush_zero(out)
    } else {
        flush_zero(buf[m0_buf])
    }
}

/// Evaluates exact linear-phase FIR transpose `adj_s[m_core]` from `buf` staging
/// `adj_y[out_tile0 .. out_tile0 + 320]`.
#[inline(always)]
pub(crate) fn eval_hb_transpose(
    buf: &[f32; READOUT_DOWNSAMPLE_BUF_FLOATS],
    out_tile0: usize,
    m_core: usize,
    filter_mode: u32,
    mode_flags: u32,
) -> f32 {
    if filter_mode == READOUT_FILTER_BYPASS_1X {
        let rel = m_core - out_tile0;
        return if rel < READOUT_DOWNSAMPLE_BUF_FLOATS {
            flush_zero(buf[rel])
        } else {
            0.0
        };
    }

    let is_odd = (m_core & 1) != 0;
    if filter_mode == READOUT_FILTER_HB31_LIVE_2X {
        let tbl = decim47_table_from_flags(mode_flags);
        let half_m = (m_core >> 1) - out_tile0;
        if is_odd {
            let h0 = decim47_center(tbl);
            let n_center = ((m_core + DECIM47_HALF_ORDER) >> 1) - out_tile0;
            let mut acc = h0 * buf[n_center];
            let mut j = 0_usize;
            while j < DECIM47_EVEN_PAIR_COUNT {
                acc += decim47_even(tbl, j)
                    * (buf[half_m + 1 + j] + buf[half_m + DECIM47_HALF_ORDER - j]);
                j += 1;
            }
            flush_zero(acc)
        } else {
            let mut acc = 0.0_f32;
            let mut k = 0_usize;
            while k < DECIM47_ODD_PAIR_COUNT {
                acc +=
                    decim47_odd(tbl, k) * (buf[half_m + k] + buf[half_m + DECIM47_HALF_ORDER - k]);
                k += 1;
            }
            flush_zero(acc)
        }
    } else if filter_mode == READOUT_FILTER_HB63_2X {
        let tbl = decim63_table_from_flags(mode_flags);
        let half_m = (m_core >> 1) - out_tile0;
        if is_odd {
            let h0 = decim63_center(tbl);
            let n_center = ((m_core + DECIM63_HALF_ORDER) >> 1) - out_tile0;
            let mut acc = h0 * buf[n_center];
            let mut j = 0_usize;
            while j < DECIM63_EVEN_PAIR_COUNT {
                acc += decim63_even(tbl, j)
                    * (buf[half_m + 1 + j] + buf[half_m + DECIM63_HALF_ORDER - j]);
                j += 1;
            }
            flush_zero(acc)
        } else {
            let mut acc = 0.0_f32;
            let mut k = 0_usize;
            while k < DECIM63_ODD_PAIR_COUNT {
                acc +=
                    decim63_odd(tbl, k) * (buf[half_m + k] + buf[half_m + DECIM63_HALF_ORDER - k]);
                k += 1;
            }
            flush_zero(acc)
        }
    } else if filter_mode == READOUT_FILTER_HB23_4X_TO_2X {
        if is_odd {
            let n = (m_core + HB23_HALF_ORDER) >> 1;
            flush_zero(0.5 * buf[n - out_tile0])
        } else {
            let d = HB23_DN_ODD_TAPS_OUTER;
            let half_m = (m_core >> 1) - out_tile0;
            let mut acc = 0.0_f32;
            let mut k = 0_usize;
            while k < HB23_ODD_TAP_COUNT {
                acc += d[k] * (buf[half_m + k] + buf[half_m + HB23_HALF_ORDER - k]);
                k += 1;
            }
            flush_zero(acc)
        }
    } else {
        0.0
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn eval_l2_dot8_at(
    ss_idx: usize,
    m_core: usize,
    lag: usize,
    num_core_frames: usize,
    ortho_taps_stride: usize,
    ch_off: usize,
    l2_taps: &[Vec4],
    w_lp: Vec4,
    w_bp: Vec4,
) -> f32 {
    if m_core >= lag {
        let f2 = (ss_idx * num_core_frames + (m_core - lag)) * ortho_taps_stride + ch_off;
        dot8_fixed_tree(
            load_vec4(l2_taps, f2),
            load_vec4(l2_taps, f2 + 1),
            w_lp,
            w_bp,
        )
    } else {
        0.0
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(crate) fn eval_l2_binomial_dot8_ch(
    ss_idx: usize,
    m_core: usize,
    num_core_frames: usize,
    ortho_taps_stride: usize,
    ch_off: usize,
    is_master4x: bool,
    l2_taps: &[Vec4],
    w_lp: Vec4,
    w_bp: Vec4,
) -> f32 {
    if is_master4x {
        let v0 = eval_l2_dot8_at(
            ss_idx,
            m_core,
            0,
            num_core_frames,
            ortho_taps_stride,
            ch_off,
            l2_taps,
            w_lp,
            w_bp,
        );
        let v1 = eval_l2_dot8_at(
            ss_idx,
            m_core,
            1,
            num_core_frames,
            ortho_taps_stride,
            ch_off,
            l2_taps,
            w_lp,
            w_bp,
        );
        let v2 = eval_l2_dot8_at(
            ss_idx,
            m_core,
            2,
            num_core_frames,
            ortho_taps_stride,
            ch_off,
            l2_taps,
            w_lp,
            w_bp,
        );
        let v3 = eval_l2_dot8_at(
            ss_idx,
            m_core,
            3,
            num_core_frames,
            ortho_taps_stride,
            ch_off,
            l2_taps,
            w_lp,
            w_bp,
        );
        let v4 = eval_l2_dot8_at(
            ss_idx,
            m_core,
            4,
            num_core_frames,
            ortho_taps_stride,
            ch_off,
            l2_taps,
            w_lp,
            w_bp,
        );
        0.0625 * ((v0 + v4) + 4.0 * (v1 + v3) + 6.0 * v2)
    } else {
        let v0 = eval_l2_dot8_at(
            ss_idx,
            m_core,
            0,
            num_core_frames,
            ortho_taps_stride,
            ch_off,
            l2_taps,
            w_lp,
            w_bp,
        );
        let v1 = eval_l2_dot8_at(
            ss_idx,
            m_core,
            1,
            num_core_frames,
            ortho_taps_stride,
            ch_off,
            l2_taps,
            w_lp,
            w_bp,
        );
        let v2 = eval_l2_dot8_at(
            ss_idx,
            m_core,
            2,
            num_core_frames,
            ortho_taps_stride,
            ch_off,
            l2_taps,
            w_lp,
            w_bp,
        );
        0.25 * ((v0 + v2) + 2.0 * v1)
    }
}

/// Evaluates pre-contracted stereo `(s_core_L, s_core_R)` across all `num_strips` strips at core frame `m`.
#[allow(clippy::too_many_arguments)]
#[inline]
fn eval_contracted_strips_at_frame(
    m_core: usize,
    num_core_frames: usize,
    num_strips: usize,
    stem_idx: usize,
    is_mono: bool,
    is_master4x: bool,
    l2_taps: &[Vec4],
    l4_taps: &[Vec4],
    l5_taps: &[Vec4],
    readout_params: &[Vec4],
) -> (f32, f32) {
    if m_core >= num_core_frames {
        return (0.0, 0.0);
    }
    let ortho_taps_stride = if is_mono { 2_usize } else { 4_usize };
    let l5_taps_stride = if is_mono { 3_usize } else { 6_usize };
    let mut sum_l = 0.0_f32;
    let mut sum_r = 0.0_f32;

    let mut s = 0_usize;
    while s < num_strips {
        let ss_idx = stem_idx * num_strips + s;
        let pb = ss_idx * READOUT_PARAMS_VEC4_STRIDE;
        let g_strip = flush_zero(load_vec4(readout_params, pb + readout_param_slots::G_STRIP).x);

        let f4_base = (ss_idx * num_core_frames + m_core) * ortho_taps_stride;
        let f5_base = (ss_idx * num_core_frames + m_core) * l5_taps_stride;
        let l4_ro_l = dot8_fixed_tree(
            load_vec4(l4_taps, f4_base),
            load_vec4(l4_taps, f4_base + 1),
            load_vec4(readout_params, pb + readout_param_slots::W_L4_L),
            load_vec4(readout_params, pb + readout_param_slots::W_L4_L + 1),
        );
        let l5_ro_l = dot12_fixed_tree(
            load_vec4(l5_taps, f5_base),
            load_vec4(l5_taps, f5_base + 1),
            load_vec4(l5_taps, f5_base + 2),
            load_vec4(readout_params, pb + readout_param_slots::W_L5_L),
            load_vec4(readout_params, pb + readout_param_slots::W_L5_L + 1),
            load_vec4(readout_params, pb + readout_param_slots::W_L5_L + 2),
        );
        let l2_ro_l = eval_l2_binomial_dot8_ch(
            ss_idx,
            m_core,
            num_core_frames,
            ortho_taps_stride,
            0,
            is_master4x,
            l2_taps,
            load_vec4(readout_params, pb + readout_param_slots::W_L2_L),
            load_vec4(readout_params, pb + readout_param_slots::W_L2_L + 1),
        );
        sum_l += flush_zero(g_strip * ((l2_ro_l + l4_ro_l) + l5_ro_l));

        if !is_mono {
            let l4_ro_r = dot8_fixed_tree(
                load_vec4(l4_taps, f4_base + 2),
                load_vec4(l4_taps, f4_base + 3),
                load_vec4(readout_params, pb + readout_param_slots::W_L4_R),
                load_vec4(readout_params, pb + readout_param_slots::W_L4_R + 1),
            );
            let l5_ro_r = dot12_fixed_tree(
                load_vec4(l5_taps, f5_base + 3),
                load_vec4(l5_taps, f5_base + 4),
                load_vec4(l5_taps, f5_base + 5),
                load_vec4(readout_params, pb + readout_param_slots::W_L5_R),
                load_vec4(readout_params, pb + readout_param_slots::W_L5_R + 1),
                load_vec4(readout_params, pb + readout_param_slots::W_L5_R + 2),
            );
            let l2_ro_r = eval_l2_binomial_dot8_ch(
                ss_idx,
                m_core,
                num_core_frames,
                ortho_taps_stride,
                2,
                is_master4x,
                l2_taps,
                load_vec4(readout_params, pb + readout_param_slots::W_L2_R),
                load_vec4(readout_params, pb + readout_param_slots::W_L2_R + 1),
            );
            sum_r += flush_zero(g_strip * ((l2_ro_r + l4_ro_r) + l5_ro_r));
        }
        s += 1;
    }

    (flush_zero(sum_l), flush_zero(sum_r))
}

/// Shared implementation of `readout_downsample_256` (`2,560 B` exact workgroup SRAM).
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn readout_downsample_256_impl(
    wg_id: UVec3,
    local_id: UVec3,
    sg_lid: u32,
    uniforms: &ReadoutDownsampleUniforms,
    l2_taps: &[Vec4],
    l4_taps: &[Vec4],
    l5_taps: &[Vec4],
    readout_params: &[Vec4],
    dry_or_upstream_adj: &[Vec4],
    primary_out: &mut [f32],
    s_core_or_l5_adj_out: &mut [Vec4],
    weight_grads: &mut [Vec4],
    buf_l: &mut [f32; READOUT_DOWNSAMPLE_BUF_FLOATS],
    buf_r: &mut [f32; READOUT_DOWNSAMPLE_BUF_FLOATS],
) {
    let lid = (local_id.x as usize) & 255;
    let num_core = uniforms.num_core_frames as usize;
    let num_out = uniforms.num_out_frames as usize;
    let num_strips = uniforms.num_strips as usize;
    let num_stems = uniforms.num_stems as usize;
    if num_core == 0 || num_out == 0 || num_strips == 0 || num_stems == 0 {
        return;
    }

    if uniforms.dir_mode == READOUT_DIR_ASSEMBLE_PHI {
        assemble::run_assemble_phi(
            wg_id,
            lid,
            uniforms,
            l2_taps,
            l4_taps,
            l5_taps,
            dry_or_upstream_adj,
            primary_out,
            buf_l,
            buf_r,
        );
        return;
    }

    if uniforms.dir_mode == READOUT_DIR_DOWNSAMPLE_CONTRACT_ADJ {
        adjoint::run_downsample_contract_adj(
            wg_id,
            lid,
            sg_lid,
            uniforms,
            l2_taps,
            l4_taps,
            l5_taps,
            readout_params,
            dry_or_upstream_adj,
            primary_out,
            s_core_or_l5_adj_out,
            weight_grads,
            buf_l,
            buf_r,
        );
        return;
    }

    if uniforms.dir_mode != READOUT_DIR_CONTRACT_DOWNSAMPLE_FWD {
        return;
    }

    let is_mono = (uniforms.mode_flags & READOUT_FLAG_MONO_4LANE) != 0;
    let emit_s_core = (uniforms.mode_flags & READOUT_FLAG_EMIT_S_CORE) != 0;
    let filter = uniforms.filter_mode;
    let mode_flags = uniforms.mode_flags;
    let is_master4x = filter == READOUT_FILTER_HB23_4X_TO_2X;
    let is_decim = filter != READOUT_FILTER_BYPASS_1X;
    let tile_idx = wg_id.x as usize;
    let stem_idx = wg_id.z as usize;
    let tile_frame0 = tile_idx * TILE_FRAMES;
    if stem_idx >= num_stems || tile_frame0 >= num_core {
        return;
    }

    let m_core = tile_frame0 + lid;
    let (sl, sr) = eval_contracted_strips_at_frame(
        m_core,
        num_core,
        num_strips,
        stem_idx,
        is_mono,
        is_master4x,
        l2_taps,
        l4_taps,
        l5_taps,
        readout_params,
    );
    if emit_s_core && m_core < num_core {
        store_vec4(
            s_core_or_l5_adj_out,
            stem_idx * num_core + m_core,
            Vec4::new(sl, if is_mono { 0.0 } else { sr }, 0.0, 0.0),
        );
    }
    buf_l[READOUT_DOWNSAMPLE_HALO_FRAMES + lid] = sl;
    if !is_mono {
        buf_r[READOUT_DOWNSAMPLE_HALO_FRAMES + lid] = sr;
    }
    if is_decim && lid < READOUT_DOWNSAMPLE_HALO_FRAMES {
        let (hl, hr) = if tile_frame0 + lid >= READOUT_DOWNSAMPLE_HALO_FRAMES {
            eval_contracted_strips_at_frame(
                tile_frame0 + lid - READOUT_DOWNSAMPLE_HALO_FRAMES,
                num_core,
                num_strips,
                stem_idx,
                is_mono,
                is_master4x,
                l2_taps,
                l4_taps,
                l5_taps,
                readout_params,
            )
        } else {
            (0.0, 0.0)
        };
        buf_l[lid] = hl;
        if !is_mono {
            buf_r[lid] = hr;
        }
    }
    wg_barrier();

    if is_decim {
        if lid < (TILE_FRAMES >> 1) {
            let out_f = (tile_frame0 >> 1) + lid;
            if out_f < num_out {
                let m0_buf = READOUT_DOWNSAMPLE_HALO_FRAMES + (lid << 1);
                let yl = eval_hb_decimate(buf_l, m0_buf, filter, mode_flags);
                if is_mono {
                    store_f32(primary_out, stem_idx * num_out + out_f, yl);
                } else {
                    let yr = eval_hb_decimate(buf_r, m0_buf, filter, mode_flags);
                    let ob = (stem_idx * num_out + out_f) * 2;
                    store_f32(primary_out, ob, yl);
                    store_f32(primary_out, ob + 1, yr);
                }
            }
        }
    } else {
        let out_f = tile_frame0 + lid;
        if out_f < num_out {
            let yl = buf_l[READOUT_DOWNSAMPLE_HALO_FRAMES + lid];
            if is_mono {
                store_f32(primary_out, stem_idx * num_out + out_f, yl);
            } else {
                let yr = buf_r[READOUT_DOWNSAMPLE_HALO_FRAMES + lid];
                let ob = (stem_idx * num_out + out_f) * 2;
                store_f32(primary_out, ob, yl);
                store_f32(primary_out, ob + 1, yr);
            }
        }
    }
}
