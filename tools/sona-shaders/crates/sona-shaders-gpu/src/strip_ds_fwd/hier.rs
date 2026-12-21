#![forbid(unsafe_code)]

//! Two-level `256 x 1,024 = 262,144`-subsample hierarchical forward scan passes `0..=1`
//! (`LeakyMax(e_atk)` seed + `Quasi-ELK` global spine refinement) for `strip_ds_fwd_256`
//! (`<= 3,136 B` SRAM, zero CPU sync inside a single `wgpu::CommandEncoder`; `ADR-0030`,
//! `ref[train.pipeline.webgpu-scans-and-ozaki]`).

mod play_and_emit;

pub(crate) use play_and_emit::{run_ds_hier_pass2, run_ds_hier_pass3, run_ds_hier_pass4};

use crate::abi::{
    DS_CKPT_VEC4_STRIDE, STRIP_DS_FLAG_HIER_REFINE, STRIP_DS_HALO_FLOATS, STRIP_DS_SCAN_FLOATS,
    TILE_FRAMES,
};
use crate::reduce::wg_barrier;
use crate::strip_ds_math::{DsLaneParams, DsParamsUnpacked, smooth_full_wave_val_and_deriv};
use crate::strip_math::{
    clamp_f32_fallback, flush_zero, get_lane, load_vec4, set_lane, store_vec4,
};
use crate::strip_scans::{
    LeakyMaxElem, apply_leaky_max, compose_leaky_max, leaky_max_forward_scan_256,
    linear_forward_scan_256_with_summary, pow_f32_u32, quasi_elk_paralru_forward_scan_256,
};
use dnam_kernels::{DYN_D_SAFETY_RAIL, LinearScanElem, apply_linear_scan, compose_linear_scan};
use spirv_std::glam::Vec4;

#[inline(always)]
pub(super) fn tile_valid_len(tile_idx: usize, num_frames: usize) -> usize {
    let f0 = tile_idx * TILE_FRAMES;
    if f0 >= num_frames {
        0
    } else {
        let rem = num_frames - f0;
        if rem > TILE_FRAMES { TILE_FRAMES } else { rem }
    }
}

#[inline(always)]
pub(super) fn compute_drive_lr(
    is_active: bool,
    is_mono: bool,
    u_l_v: Vec4,
    u_r_v: Vec4,
    lane: usize,
    lp: &DsLaneParams,
) -> (f32, f32, f32, f32) {
    let ul_c = if is_active {
        clamp_f32_fallback(
            get_lane(u_l_v, lane),
            -DYN_D_SAFETY_RAIL,
            DYN_D_SAFETY_RAIL,
            0.0,
        )
    } else {
        0.0
    };
    let ur_c = if is_active && !is_mono {
        clamp_f32_fallback(
            get_lane(u_r_v, lane),
            -DYN_D_SAFETY_RAIL,
            DYN_D_SAFETY_RAIL,
            0.0,
        )
    } else {
        0.0
    };
    let (rl, _) = smooth_full_wave_val_and_deriv(ul_c);
    let (r_link_l, r_link_r) = if is_mono {
        (rl, 0.0)
    } else {
        let (rr, _) = smooth_full_wave_val_and_deriv(ur_c);
        let r_mid = 0.5 * (rl + rr);
        if lp.stereo_link >= 1.0 {
            (r_mid, r_mid)
        } else {
            (
                rl + lp.stereo_link * (r_mid - rl),
                rr + lp.stereo_link * (r_mid - rr),
            )
        }
    };
    let drive_l = lp.beta_signed * ul_c + lp.beta_rect * r_link_l;
    let drive_r = lp.beta_signed * ur_c + lp.beta_rect * r_link_r;
    (ul_c, ur_c, drive_l, drive_r)
}

/// Pass 0 (`(num_tiles, S, B)`): per-tile `ParaLRU` affine `(a, b)` summary into `e_outputs`
/// scratch (fast-attack pole `alpha_atk = alpha - delta_alpha` on initial seed, `Quasi-ELK`
/// tile summary on `HIER_REFINE`).
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn run_ds_hier_pass0(
    lid: usize,
    tile_idx: usize,
    ss_idx: usize,
    num_frames: usize,
    is_mono: bool,
    mode_flags: u32,
    ckpt_ss_base: usize,
    params: &DsParamsUnpacked,
    inputs: &[Vec4],
    tile_checkpoints: &[Vec4],
    e_outputs: &mut [Vec4],
    scan_scratch: &mut [f32; STRIP_DS_SCAN_FLOATS],
    halo: &mut [f32; STRIP_DS_HALO_FLOATS],
) {
    let ch_stride = if is_mono { 1_usize } else { 2_usize };
    let is_refine = (mode_flags & STRIP_DS_FLAG_HIER_REFINE) != 0;
    let valid_len = tile_valid_len(tile_idx, num_frames);
    let frame_idx = tile_idx * TILE_FRAMES + lid;
    let is_active = frame_idx < num_frames;
    let ib = (ss_idx * num_frames + frame_idx) * ch_stride;
    let u_l_v = if is_active {
        load_vec4(inputs, ib)
    } else {
        Vec4::ZERO
    };
    let u_r_v = if is_active && !is_mono {
        load_vec4(inputs, ib + 1)
    } else {
        Vec4::ZERO
    };
    let cb = ckpt_ss_base + tile_idx * DS_CKPT_VEC4_STRIDE;
    let e_seed_l = if is_refine {
        load_vec4(tile_checkpoints, cb)
    } else {
        Vec4::ZERO
    };
    let e_seed_r = if is_refine && !is_mono {
        load_vec4(tile_checkpoints, cb + 1)
    } else {
        Vec4::ZERO
    };

    let mut a_l = Vec4::ZERO;
    let mut b_l = Vec4::ZERO;
    let mut a_r = Vec4::ZERO;
    let mut b_r = Vec4::ZERO;

    let mut lane = 0_usize;
    while lane < 4 {
        let lp = params.lane(lane);
        let alpha_seed = lp.alpha - lp.delta_alpha;
        let (_, _, drive_l, drive_r) =
            compute_drive_lr(is_active, is_mono, u_l_v, u_r_v, lane, &lp);
        let sum_l = if is_refine && lp.delta_alpha > 0.0 {
            let (_, _, _, s) = quasi_elk_paralru_forward_scan_256(
                scan_scratch,
                halo,
                lid,
                valid_len,
                is_active,
                lp.alpha,
                lp.delta_alpha,
                drive_l,
                get_lane(e_seed_l, lane),
            );
            s
        } else {
            let elem = if is_active {
                LinearScanElem {
                    a: alpha_seed,
                    b: (1.0 - alpha_seed) * drive_l,
                }
            } else {
                LinearScanElem::identity()
            };
            let (_, _, s) =
                linear_forward_scan_256_with_summary(scan_scratch, lid, valid_len, elem, 0.0);
            s
        };
        set_lane(&mut a_l, lane, sum_l.a);
        set_lane(&mut b_l, lane, sum_l.b);

        if !is_mono {
            let sum_r = if is_refine && lp.delta_alpha > 0.0 {
                let (_, _, _, s) = quasi_elk_paralru_forward_scan_256(
                    scan_scratch,
                    halo,
                    lid,
                    valid_len,
                    is_active,
                    lp.alpha,
                    lp.delta_alpha,
                    drive_r,
                    get_lane(e_seed_r, lane),
                );
                s
            } else {
                let elem = if is_active {
                    LinearScanElem {
                        a: alpha_seed,
                        b: (1.0 - alpha_seed) * drive_r,
                    }
                } else {
                    LinearScanElem::identity()
                };
                let (_, _, s) =
                    linear_forward_scan_256_with_summary(scan_scratch, lid, valid_len, elem, 0.0);
                s
            };
            set_lane(&mut a_r, lane, sum_r.a);
            set_lane(&mut b_r, lane, sum_r.b);
        }
        lane += 1;
    }

    if lid == 0 {
        let base = ss_idx * num_frames * ch_stride + tile_idx * 2 * ch_stride;
        store_vec4(e_outputs, base, a_l);
        store_vec4(e_outputs, base + ch_stride, b_l);
        if !is_mono {
            store_vec4(e_outputs, base + 1, a_r);
            store_vec4(e_outputs, base + ch_stride + 1, b_r);
        }
    }
}

/// Pass 1 (`(1, S, B)`): 4-way contracted `1,024`-tile forward `ParaLRU` spine scan, followed on
/// the initial non-refine pass by an exact associative `LeakyMax(e_atk)` spine scan when
/// `delta_alpha > 0.0`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn run_ds_hier_pass1(
    lid: usize,
    ss_idx: usize,
    num_frames: usize,
    num_tiles: usize,
    is_mono: bool,
    mode_flags: u32,
    ckpt_ss_base: usize,
    params: &DsParamsUnpacked,
    tile_checkpoints: &mut [Vec4],
    e_outputs: &[Vec4],
    scan_scratch: &mut [f32; STRIP_DS_SCAN_FLOATS],
    halo: &mut [f32; STRIP_DS_HALO_FLOATS],
) {
    let ch_stride = if is_mono { 1_usize } else { 2_usize };
    let num_ch = ch_stride;
    let is_refine = (mode_flags & STRIP_DS_FLAG_HIER_REFINE) != 0;
    let num_blocks = (num_tiles + 3) >> 2;
    let e_init_l = load_vec4(tile_checkpoints, ckpt_ss_base);
    let e_init_r = if is_mono {
        Vec4::ZERO
    } else {
        load_vec4(tile_checkpoints, ckpt_ss_base + 1)
    };
    let scratch_base = ss_idx * num_frames * ch_stride;

    let mut out_l = [Vec4::ZERO; 4];
    let mut out_r = [Vec4::ZERO; 4];

    let mut ch = 0_usize;
    while ch < num_ch {
        let mut lane = 0_usize;
        while lane < 4 {
            let lp = params.lane(lane);
            let mut elems = [LinearScanElem::identity(); 4];
            let mut k = 0_usize;
            while k < 4 {
                let t = lid * 4 + k;
                if t < num_tiles {
                    let sb = scratch_base + t * 2 * ch_stride + ch;
                    elems[k] = LinearScanElem {
                        a: get_lane(load_vec4(e_outputs, sb), lane),
                        b: get_lane(load_vec4(e_outputs, sb + ch_stride), lane),
                    };
                }
                k += 1;
            }
            let b01 = compose_linear_scan(elems[0], elems[1]);
            let b23 = compose_linear_scan(elems[2], elems[3]);
            let b_all = compose_linear_scan(b01, b23);
            let e_init = if ch == 0 {
                get_lane(e_init_l, lane)
            } else {
                get_lane(e_init_r, lane)
            };
            let (end_3_raw, _, _) =
                linear_forward_scan_256_with_summary(scan_scratch, lid, num_blocks, b_all, e_init);
            let end_3 = clamp_f32_fallback(end_3_raw, -DYN_D_SAFETY_RAIL, DYN_D_SAFETY_RAIL, 0.0);

            scan_scratch[lid] = end_3;
            if lid == 0 {
                halo[0] = flush_zero(e_init);
            }
            wg_barrier();
            let mut cur_e = if lid == 0 {
                halo[0]
            } else {
                scan_scratch[(lid - 1) & 255]
            };
            wg_barrier();

            let mut tile_e = [0.0_f32; 4];
            let mut j = 0_usize;
            while j < 4 {
                cur_e = clamp_f32_fallback(
                    apply_linear_scan(elems[j], cur_e),
                    -DYN_D_SAFETY_RAIL,
                    DYN_D_SAFETY_RAIL,
                    0.0,
                );
                tile_e[j] = flush_zero(cur_e);
                j += 1;
            }

            if !is_refine && lp.delta_alpha > 0.0 {
                let mut lm = [LeakyMaxElem::identity(); 4];
                let mut m_idx = 0_usize;
                while m_idx < 4 {
                    let t = lid * 4 + m_idx;
                    if t < num_tiles {
                        let vlen = tile_valid_len(t, num_frames) as u32;
                        lm[m_idx] = LeakyMaxElem {
                            a: pow_f32_u32(lp.alpha, vlen),
                            m: tile_e[m_idx],
                        };
                    }
                    m_idx += 1;
                }
                let lm01 = compose_leaky_max(lm[0], lm[1]);
                let lm23 = compose_leaky_max(lm[2], lm[3]);
                let lm_all = compose_leaky_max(lm01, lm23);
                let lm_end_3_raw = leaky_max_forward_scan_256(scan_scratch, lid, lm_all, e_init);
                let lm_end_3 =
                    clamp_f32_fallback(lm_end_3_raw, -DYN_D_SAFETY_RAIL, DYN_D_SAFETY_RAIL, 0.0);

                scan_scratch[lid] = lm_end_3;
                if lid == 0 {
                    halo[0] = flush_zero(e_init);
                }
                wg_barrier();
                let mut cur_lm = if lid == 0 {
                    halo[0]
                } else {
                    scan_scratch[(lid - 1) & 255]
                };
                wg_barrier();

                let mut u_idx = 0_usize;
                while u_idx < 4 {
                    cur_lm = clamp_f32_fallback(
                        apply_leaky_max(lm[u_idx], cur_lm),
                        -DYN_D_SAFETY_RAIL,
                        DYN_D_SAFETY_RAIL,
                        0.0,
                    );
                    tile_e[u_idx] = flush_zero(cur_lm);
                    u_idx += 1;
                }
            }

            let mut w_idx = 0_usize;
            while w_idx < 4 {
                if ch == 0 {
                    set_lane(&mut out_l[w_idx], lane, tile_e[w_idx]);
                } else {
                    set_lane(&mut out_r[w_idx], lane, tile_e[w_idx]);
                }
                w_idx += 1;
            }
            lane += 1;
        }
        ch += 1;
    }

    let mut k = 0_usize;
    while k < 4 {
        let t = lid * 4 + k;
        if t < num_tiles {
            let cb = ckpt_ss_base + (t + 1) * DS_CKPT_VEC4_STRIDE;
            store_vec4(tile_checkpoints, cb, out_l[k]);
            if !is_mono {
                store_vec4(tile_checkpoints, cb + 1, out_r[k]);
            }
        }
        k += 1;
    }
}
