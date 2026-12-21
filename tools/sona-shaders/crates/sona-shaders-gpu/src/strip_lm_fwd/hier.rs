#![forbid(unsafe_code)]

//! Two-level `256 x 1,024 = 262,144`-subsample hierarchical forward scan passes for
//! `strip_lm_fwd_256` (`pass_mode 0..=2`, `<= 4,096 B` workgroup SRAM, zero CPU sync inside
//! one `wgpu::CommandEncoder`; `ADR-0030`, `ref[train.pipeline.webgpu-scans-and-ozaki]`).

use crate::abi::{
    LM_CKPT_VEC4_STRIDE, STRIP_LM_SCAN_FLOATS, STRIP_LM_STAGE_L0_MS_ENTRY,
    STRIP_LM_STAGE_L5_TERMINAL, TILE_FRAMES,
};
use crate::strip_math::{
    LmParamsUnpacked, eval_ltv_step_coeffs, flush_vec4, flush_zero, get_lane, load_vec4,
    project_highway_ms_entry, set_lane, store_vec4,
};
use crate::strip_scans::{
    pow_mat2_u32, tpt_const_m_forward_scan_256_lr, tpt_const_m_forward_scan_256_mono,
    tpt_ltv_forward_scan_256, tpt_ltv_forward_scan_256_with_summary,
};
use dnam_kernels::{TptScanElem, apply_tpt_init, compose_tpt_scan, scalar_rcp_ge1_nr2_f32};
use spirv_std::glam::Vec4;

#[inline(always)]
fn lm_hier_summary_slot(
    ss_idx: usize,
    num_frames: usize,
    out_stride: usize,
    tile_idx: usize,
    ch: usize,
    lane: usize,
    is_mono: bool,
) -> usize {
    let tile_stride = if is_mono { 8_usize } else { 16_usize };
    ss_idx * num_frames * out_stride + tile_idx * tile_stride + (ch * 4 + lane) * 2
}

#[inline(always)]
fn out_stride_for_stage(stage: u32, is_mono: bool) -> usize {
    if stage == STRIP_LM_STAGE_L5_TERMINAL {
        if is_mono { 3 } else { 6 }
    } else if is_mono {
        1
    } else {
        2
    }
}

/// Pass 0 (`(num_tiles, S, B)`): computes exact per-tile `TptScanElem` summaries and stores
/// `8` (mono) or `16` (stereo) `Vec4`s per tile in `outputs` scratch.
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn run_lm_hier_pass0(
    lid: usize,
    tile_idx: usize,
    stem_idx: usize,
    ss_idx: usize,
    num_frames: usize,
    stage: u32,
    is_mono: bool,
    has_mod: bool,
    params: &LmParamsUnpacked,
    inputs: &[Vec4],
    mod_inputs: &[Vec4],
    outputs: &mut [Vec4],
    scan_scratch: &mut [f32; STRIP_LM_SCAN_FLOATS],
) {
    let ch_stride = if is_mono { 1_usize } else { 2_usize };
    let mod_stride = if is_mono { 2_usize } else { 4_usize };
    let out_stride = out_stride_for_stage(stage, is_mono);

    let tile_frame0 = tile_idx * TILE_FRAMES;
    let frame_idx = tile_frame0 + lid;
    let is_active = frame_idx < num_frames;
    let valid_len = if tile_frame0 >= num_frames {
        0
    } else {
        let rem = num_frames - tile_frame0;
        if rem > TILE_FRAMES { TILE_FRAMES } else { rem }
    };
    let ss_frame = ss_idx * num_frames + frame_idx;

    let (x_l, x_r) = if !is_active {
        (Vec4::ZERO, Vec4::ZERO)
    } else if stage == STRIP_LM_STAGE_L0_MS_ENTRY {
        let hwy_base = (stem_idx * num_frames + frame_idx) * ch_stride;
        let in_v0 = load_vec4(inputs, hwy_base);
        let in_v1 = if is_mono {
            Vec4::ZERO
        } else {
            load_vec4(inputs, hwy_base + 1)
        };
        project_highway_ms_entry(in_v0, in_v1, params, is_mono)
    } else {
        let in_base = ss_frame * ch_stride;
        let xl = flush_vec4(load_vec4(inputs, in_base));
        let xr = if is_mono {
            Vec4::ZERO
        } else {
            flush_vec4(load_vec4(inputs, in_base + 1))
        };
        (xl, xr)
    };

    let (e_l, e_r, p_l, p_r) = if is_active && has_mod {
        let mb = ss_frame * mod_stride;
        if is_mono {
            (
                load_vec4(mod_inputs, mb),
                Vec4::ZERO,
                load_vec4(mod_inputs, mb + 1),
                Vec4::ZERO,
            )
        } else {
            (
                load_vec4(mod_inputs, mb),
                load_vec4(mod_inputs, mb + 1),
                load_vec4(mod_inputs, mb + 2),
                load_vec4(mod_inputs, mb + 3),
            )
        }
    } else {
        (Vec4::ZERO, Vec4::ZERO, Vec4::ZERO, Vec4::ZERO)
    };

    let mut lane = 0_usize;
    while lane < 4 {
        let lp = params.ltv_lane(lane);
        let u_l = if is_active {
            flush_zero(get_lane(x_l, lane))
        } else {
            0.0
        };
        let u_r = if is_active && !is_mono {
            flush_zero(get_lane(x_r, lane))
        } else {
            0.0
        };

        let (sum_l, sum_r) = if !has_mod || lp.is_lti() {
            let a1 = scalar_rcp_ge1_nr2_f32(1.0 + lp.g_base * (lp.g_base + lp.k_base));
            let a2 = lp.g_base * a1;
            let a3 = lp.g_base * a2;
            let two_a2 = a2 + a2;
            let two_a3 = a3 + a3;
            let (m00, m01, m10, m11) =
                pow_mat2_u32((a1 + a1) - 1.0, -two_a2, two_a2, 1.0 - two_a3, valid_len);
            if is_mono {
                let (_, end_l) = tpt_const_m_forward_scan_256_mono(
                    scan_scratch,
                    lid,
                    valid_len,
                    a1,
                    a2,
                    a3,
                    u_l,
                    is_active,
                    [0.0, 0.0],
                );
                (
                    TptScanElem {
                        m00,
                        m01,
                        m10,
                        m11,
                        b0: end_l[0],
                        b1: end_l[1],
                    },
                    TptScanElem::identity(),
                )
            } else {
                let (_, _, end_l, end_r) = tpt_const_m_forward_scan_256_lr(
                    scan_scratch,
                    lid,
                    valid_len,
                    a1,
                    a2,
                    a3,
                    u_l,
                    u_r,
                    is_active,
                    [0.0, 0.0],
                    [0.0, 0.0],
                );
                (
                    TptScanElem {
                        m00,
                        m01,
                        m10,
                        m11,
                        b0: end_l[0],
                        b1: end_l[1],
                    },
                    TptScanElem {
                        m00,
                        m01,
                        m10,
                        m11,
                        b0: end_r[0],
                        b1: end_r[1],
                    },
                )
            }
        } else {
            let c_l = eval_ltv_step_coeffs(&lp, get_lane(e_l, lane), get_lane(p_l, lane));
            let elem_l = if is_active {
                TptScanElem::from_step(c_l.a1, c_l.a2, c_l.a3, u_l)
            } else {
                TptScanElem::identity()
            };
            let (_, _, sl) = tpt_ltv_forward_scan_256_with_summary(
                scan_scratch,
                lid,
                valid_len,
                elem_l,
                [0.0, 0.0],
            );
            let sr = if is_mono {
                TptScanElem::identity()
            } else {
                let c_r = eval_ltv_step_coeffs(&lp, get_lane(e_r, lane), get_lane(p_r, lane));
                let elem_r = if is_active {
                    TptScanElem::from_step(c_r.a1, c_r.a2, c_r.a3, u_r)
                } else {
                    TptScanElem::identity()
                };
                let (_, _, s) = tpt_ltv_forward_scan_256_with_summary(
                    scan_scratch,
                    lid,
                    valid_len,
                    elem_r,
                    [0.0, 0.0],
                );
                s
            };
            (sl, sr)
        };

        if lid == 0 {
            let slot_l =
                lm_hier_summary_slot(ss_idx, num_frames, out_stride, tile_idx, 0, lane, is_mono);
            store_vec4(
                outputs,
                slot_l,
                Vec4::new(sum_l.m00, sum_l.m01, sum_l.m10, sum_l.m11),
            );
            store_vec4(outputs, slot_l + 1, Vec4::new(sum_l.b0, sum_l.b1, 0.0, 0.0));
            if !is_mono {
                let slot_r = lm_hier_summary_slot(
                    ss_idx, num_frames, out_stride, tile_idx, 1, lane, is_mono,
                );
                store_vec4(
                    outputs,
                    slot_r,
                    Vec4::new(sum_r.m00, sum_r.m01, sum_r.m10, sum_r.m11),
                );
                store_vec4(outputs, slot_r + 1, Vec4::new(sum_r.b0, sum_r.b1, 0.0, 0.0));
            }
        }
        lane += 1;
    }
}

/// Pass 1 (`(1, S, B)`): 4-way contracted `1,024`-tile `TptScanElem` forward spine scan resolving
/// `tile_checkpoints[1..=num_tiles]` inside `4,096 B` SRAM.
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn run_lm_hier_pass1(
    lid: usize,
    ss_idx: usize,
    num_frames: usize,
    num_tiles: usize,
    stage: u32,
    is_mono: bool,
    ckpt_ss_base: usize,
    tile_checkpoints: &mut [Vec4],
    outputs: &[Vec4],
    scan_scratch: &mut [f32; STRIP_LM_SCAN_FLOATS],
) {
    let out_stride = out_stride_for_stage(stage, is_mono);
    let num_ch = if is_mono { 1_usize } else { 2_usize };
    let num_blocks = (num_tiles + 3) >> 2;

    let init_s1_l = load_vec4(tile_checkpoints, ckpt_ss_base);
    let init_s2_l = load_vec4(tile_checkpoints, ckpt_ss_base + 1);
    let init_s1_r = if is_mono {
        Vec4::ZERO
    } else {
        load_vec4(tile_checkpoints, ckpt_ss_base + 2)
    };
    let init_s2_r = if is_mono {
        Vec4::ZERO
    } else {
        load_vec4(tile_checkpoints, ckpt_ss_base + 3)
    };

    let mut out_s1_l = [Vec4::ZERO; 4];
    let mut out_s2_l = [Vec4::ZERO; 4];
    let mut out_s1_r = [Vec4::ZERO; 4];
    let mut out_s2_r = [Vec4::ZERO; 4];

    let mut ch = 0_usize;
    while ch < num_ch {
        let mut lane = 0_usize;
        while lane < 4 {
            let mut elems = [TptScanElem::identity(); 4];
            let mut k = 0_usize;
            while k < 4 {
                let t = lid * 4 + k;
                if t < num_tiles {
                    let slot =
                        lm_hier_summary_slot(ss_idx, num_frames, out_stride, t, ch, lane, is_mono);
                    let m = load_vec4(outputs, slot);
                    let b = load_vec4(outputs, slot + 1);
                    elems[k] = TptScanElem {
                        m00: m.x,
                        m01: m.y,
                        m10: m.z,
                        m11: m.w,
                        b0: b.x,
                        b1: b.y,
                    };
                }
                k += 1;
            }
            let b01 = compose_tpt_scan(elems[0], elems[1]);
            let b23 = compose_tpt_scan(elems[2], elems[3]);
            let b_all = compose_tpt_scan(b01, b23);

            let init = if ch == 0 {
                [get_lane(init_s1_l, lane), get_lane(init_s2_l, lane)]
            } else {
                [get_lane(init_s1_r, lane), get_lane(init_s2_r, lane)]
            };
            let (mut cur_s, _) =
                tpt_ltv_forward_scan_256(scan_scratch, lid, num_blocks, b_all, init);

            let mut j = 0_usize;
            while j < 4 {
                cur_s = apply_tpt_init(elems[j], cur_s);
                if ch == 0 {
                    set_lane(&mut out_s1_l[j], lane, flush_zero(cur_s[0]));
                    set_lane(&mut out_s2_l[j], lane, flush_zero(cur_s[1]));
                } else {
                    set_lane(&mut out_s1_r[j], lane, flush_zero(cur_s[0]));
                    set_lane(&mut out_s2_r[j], lane, flush_zero(cur_s[1]));
                }
                j += 1;
            }
            lane += 1;
        }
        ch += 1;
    }

    let mut k = 0_usize;
    while k < 4 {
        let t = lid * 4 + k;
        if t < num_tiles {
            let cb = ckpt_ss_base + (t + 1) * LM_CKPT_VEC4_STRIDE;
            store_vec4(tile_checkpoints, cb, out_s1_l[k]);
            store_vec4(tile_checkpoints, cb + 1, out_s2_l[k]);
            if is_mono {
                store_vec4(tile_checkpoints, cb + 2, Vec4::ZERO);
                store_vec4(tile_checkpoints, cb + 3, Vec4::ZERO);
            } else {
                store_vec4(tile_checkpoints, cb + 2, out_s1_r[k]);
                store_vec4(tile_checkpoints, cb + 3, out_s2_r[k]);
            }
        }
        k += 1;
    }
}
