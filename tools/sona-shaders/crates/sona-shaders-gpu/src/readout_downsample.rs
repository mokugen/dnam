#![forbid(unsafe_code)]

//! Fused `SONA v5.0` `24`-feature orthogonal `[LP, BP, HP]` strip readout assembly, pre-downsample
//! `W_ro * Phi` contraction (`HB31_LIVE` / `HB63` / `HB23` `2Ch` stereo & `1Ch` mono), and exact
//! FIR-transpose reverse-mode adjoint kernel (`readout_downsample_256`, exact `2,560 B` workgroup
//! SRAM = `2 x 320 x f32`; `ADR-0030`, `REQ-4.2`, `ref[train.pipeline.webgpu-scans-and-ozaki]`,
//! `ref[arch.bounce.oversampling]`).

mod adjoint;
mod assemble;

use crate::abi::{
    READOUT_DIR_ASSEMBLE_PHI, READOUT_DIR_CONTRACT_DOWNSAMPLE_FWD,
    READOUT_DIR_DOWNSAMPLE_CONTRACT_ADJ, READOUT_DOWNSAMPLE_BUF_FLOATS,
    READOUT_DOWNSAMPLE_HALO_FRAMES, READOUT_FILTER_BYPASS_1X, READOUT_FILTER_HB23_4X_TO_2X,
    READOUT_FILTER_HB31_LIVE_2X, READOUT_FILTER_HB63_2X, READOUT_FLAG_MONO_4LANE,
    READOUT_PARAMS_VEC4_STRIDE, ReadoutDownsampleUniforms, TILE_FRAMES,
};
use crate::reduce::wg_barrier;
use crate::strip_math::{flush_zero, load_vec4, store_f32};
use dnam_kernels::{
    HB23_DN_ODD_TAPS_OUTER, HB23_HALF_ORDER, HB23_ODD_TAP_COUNT, HB31_DN_ODD_TAPS_OUTER,
    HB31_HALF_ORDER, HB31_ODD_TAP_COUNT, HB63_DN_ODD_TAPS_OUTER, HB63_HALF_ORDER,
    HB63_ODD_TAP_COUNT,
};
use spirv_std::glam::{UVec3, Vec4};

const _: () = assert!(READOUT_DOWNSAMPLE_HALO_FRAMES == 64);
const _: () = assert!(READOUT_DOWNSAMPLE_BUF_FLOATS == 320);
const _: () = assert!(READOUT_PARAMS_VEC4_STRIDE == 16);
const _: () = assert!(2 * HB63_HALF_ORDER <= READOUT_DOWNSAMPLE_HALO_FRAMES);

#[inline(always)]
pub(crate) fn dot12_fixed_tree(
    lp: Vec4,
    bp: Vec4,
    hp: Vec4,
    w_lp: Vec4,
    w_bp: Vec4,
    w_hp: Vec4,
) -> f32 {
    let acc = lp * w_lp + bp * w_bp + hp * w_hp;
    (acc.x + acc.y) + (acc.z + acc.w)
}

#[inline(always)]
pub(crate) fn eval_hb_decimate(
    buf: &[f32; READOUT_DOWNSAMPLE_BUF_FLOATS],
    m0_buf: usize,
    filter_mode: u32,
) -> f32 {
    if filter_mode == READOUT_FILTER_HB31_LIVE_2X {
        let d = HB31_DN_ODD_TAPS_OUTER;
        let mut out = 0.5 * buf[m0_buf - HB31_HALF_ORDER]
            + d[0] * (buf[m0_buf] + buf[m0_buf - 2 * HB31_HALF_ORDER]);
        let mut k = 1_usize;
        while k < HB31_ODD_TAP_COUNT {
            out += d[k] * (buf[m0_buf - 2 * k] + buf[m0_buf - (2 * HB31_HALF_ORDER - 2 * k)]);
            k += 1;
        }
        flush_zero(out)
    } else if filter_mode == READOUT_FILTER_HB63_2X {
        let d = HB63_DN_ODD_TAPS_OUTER;
        let mut out = 0.5 * buf[m0_buf - HB63_HALF_ORDER]
            + d[0] * (buf[m0_buf] + buf[m0_buf - 2 * HB63_HALF_ORDER]);
        let mut k = 1_usize;
        while k < HB63_ODD_TAP_COUNT {
            out += d[k] * (buf[m0_buf - 2 * k] + buf[m0_buf - (2 * HB63_HALF_ORDER - 2 * k)]);
            k += 1;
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

/// Evaluates exact linear-phase half-band FIR transpose `adj_s[m_core]` from `buf` staging
/// `adj_y[out_tile0 .. out_tile0 + 256]`.
#[inline(always)]
pub(crate) fn eval_hb_transpose(
    buf: &[f32; READOUT_DOWNSAMPLE_BUF_FLOATS],
    out_tile0: usize,
    m_core: usize,
    filter_mode: u32,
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
        if is_odd {
            let n = (m_core + HB31_HALF_ORDER) >> 1;
            flush_zero(0.5 * buf[n - out_tile0])
        } else {
            let d = HB31_DN_ODD_TAPS_OUTER;
            let half_m = (m_core >> 1) - out_tile0;
            let mut acc = 0.0_f32;
            let mut k = 0_usize;
            while k < HB31_ODD_TAP_COUNT {
                acc += d[k] * (buf[half_m + k] + buf[half_m + HB31_HALF_ORDER - k]);
                k += 1;
            }
            flush_zero(acc)
        }
    } else if filter_mode == READOUT_FILTER_HB63_2X {
        if is_odd {
            let n = (m_core + HB63_HALF_ORDER) >> 1;
            flush_zero(0.5 * buf[n - out_tile0])
        } else {
            let d = HB63_DN_ODD_TAPS_OUTER;
            let half_m = (m_core >> 1) - out_tile0;
            let mut acc = 0.0_f32;
            let mut k = 0_usize;
            while k < HB63_ODD_TAP_COUNT {
                acc += d[k] * (buf[half_m + k] + buf[half_m + HB63_HALF_ORDER - k]);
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

/// Evaluates pre-contracted stereo `(y_L, y_R)` across all `num_strips` strips at core frame `m`.
#[allow(clippy::too_many_arguments)]
#[inline]
fn eval_contracted_strips_at_frame(
    m_core: usize,
    num_core_frames: usize,
    num_strips: usize,
    stem_idx: usize,
    is_mono: bool,
    l2_delay: usize,
    l2_taps: &[Vec4],
    l4_taps: &[Vec4],
    readout_params: &[Vec4],
) -> (f32, f32) {
    if m_core >= num_core_frames {
        return (0.0, 0.0);
    }
    let taps_stride = if is_mono { 3_usize } else { 6_usize };
    let mut sum_l = 0.0_f32;
    let mut sum_r = 0.0_f32;

    let mut s = 0_usize;
    while s < num_strips {
        let ss_idx = stem_idx * num_strips + s;
        let pb = ss_idx * READOUT_PARAMS_VEC4_STRIDE;
        let g_strip = flush_zero(load_vec4(readout_params, pb + 12).x);

        let f4_base = (ss_idx * num_core_frames + m_core) * taps_stride;
        let l4_ro_l = dot12_fixed_tree(
            load_vec4(l4_taps, f4_base),
            load_vec4(l4_taps, f4_base + 1),
            load_vec4(l4_taps, f4_base + 2),
            load_vec4(readout_params, pb + 3),
            load_vec4(readout_params, pb + 4),
            load_vec4(readout_params, pb + 5),
        );
        let l2_ro_l = if m_core >= l2_delay {
            let f2_base = (ss_idx * num_core_frames + (m_core - l2_delay)) * taps_stride;
            dot12_fixed_tree(
                load_vec4(l2_taps, f2_base),
                load_vec4(l2_taps, f2_base + 1),
                load_vec4(l2_taps, f2_base + 2),
                load_vec4(readout_params, pb),
                load_vec4(readout_params, pb + 1),
                load_vec4(readout_params, pb + 2),
            )
        } else {
            0.0
        };
        sum_l += flush_zero(g_strip * (l2_ro_l + l4_ro_l));

        if !is_mono {
            let l4_ro_r = dot12_fixed_tree(
                load_vec4(l4_taps, f4_base + 3),
                load_vec4(l4_taps, f4_base + 4),
                load_vec4(l4_taps, f4_base + 5),
                load_vec4(readout_params, pb + 9),
                load_vec4(readout_params, pb + 10),
                load_vec4(readout_params, pb + 11),
            );
            let l2_ro_r = if m_core >= l2_delay {
                let f2_base = (ss_idx * num_core_frames + (m_core - l2_delay)) * taps_stride;
                dot12_fixed_tree(
                    load_vec4(l2_taps, f2_base + 3),
                    load_vec4(l2_taps, f2_base + 4),
                    load_vec4(l2_taps, f2_base + 5),
                    load_vec4(readout_params, pb + 6),
                    load_vec4(readout_params, pb + 7),
                    load_vec4(readout_params, pb + 8),
                )
            } else {
                0.0
            };
            sum_r += flush_zero(g_strip * (l2_ro_r + l4_ro_r));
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
    readout_params: &[Vec4],
    dry_or_upstream_adj: &[Vec4],
    primary_out: &mut [f32],
    l4_adj_out: &mut [Vec4],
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
            readout_params,
            dry_or_upstream_adj,
            primary_out,
            l4_adj_out,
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
    let filter = uniforms.filter_mode;
    let l2_delay = if filter == READOUT_FILTER_HB23_4X_TO_2X {
        2_usize
    } else {
        1_usize
    };
    let is_decim = filter != READOUT_FILTER_BYPASS_1X;
    let tile_idx = wg_id.x as usize;
    let stem_idx = wg_id.z as usize;
    let tile_frame0 = tile_idx * TILE_FRAMES;
    if stem_idx >= num_stems || tile_frame0 >= num_core {
        return;
    }

    let (sl, sr) = eval_contracted_strips_at_frame(
        tile_frame0 + lid,
        num_core,
        num_strips,
        stem_idx,
        is_mono,
        l2_delay,
        l2_taps,
        l4_taps,
        readout_params,
    );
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
                l2_delay,
                l2_taps,
                l4_taps,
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
                let yl = eval_hb_decimate(buf_l, m0_buf, filter);
                if is_mono {
                    store_f32(primary_out, stem_idx * num_out + out_f, yl);
                } else {
                    let yr = eval_hb_decimate(buf_r, m0_buf, filter);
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
