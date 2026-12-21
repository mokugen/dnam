#![forbid(unsafe_code)]

//! Hierarchical `strip_ds_fwd_256` passes `2..=4`: converged `ParaLRU` emission + `Play-ADAA1`
//! tile summaries, `1,024`-tile 4-way contracted `Play-ADAA1` spine scan, and parallel Atom `S`
//! output emission (`ADR-0030`, `ref[train.pipeline.webgpu-scans-and-ozaki]`).

use super::{compute_drive_lr, tile_valid_len};
use crate::abi::{DS_CKPT_VEC4_STRIDE, STRIP_DS_HALO_FLOATS, STRIP_DS_SCAN_FLOATS, TILE_FRAMES};
use crate::reduce::wg_barrier;
use crate::strip_ds_math::{
    DsParamsUnpacked, eval_dyn_d_output_fwd, eval_play_r_eff_gpu, eval_shape_s_nonlin_fwd,
};
use crate::strip_math::{
    clamp_f32_fallback, flush_vec4, flush_zero, get_lane, load_vec4, set_lane, store_vec4,
};
use crate::strip_scans::{
    PlayScanElem, apply_play_scan, compose_play_scan, play_forward_scan_256,
    quasi_elk_paralru_forward_scan_256,
};
use dnam_kernels::{DYN_D_SAFETY_RAIL, SHAPE_S_SAFETY_RAIL, scrub_clamped_alg_endpoint_f32};
use spirv_std::glam::Vec4;

/// Pass 2 (`(num_tiles, S, B)`): emit converged `e_outputs`, write `d_prev`/`d_prev2`, and emit
/// per-tile `PlayScanElem` summaries into `y_s_outputs` scratch.
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn run_ds_hier_pass2(
    lid: usize,
    tile_idx: usize,
    ss_idx: usize,
    num_frames: usize,
    is_mono: bool,
    has_p: bool,
    ckpt_ss_base: usize,
    params: &DsParamsUnpacked,
    inputs: &[Vec4],
    p_carrier: &[Vec4],
    tile_checkpoints: &mut [Vec4],
    y_s_outputs: &mut [Vec4],
    e_outputs: &mut [Vec4],
    scan_scratch: &mut [f32; STRIP_DS_SCAN_FLOATS],
    halo: &mut [f32; STRIP_DS_HALO_FLOATS],
) {
    let ch_stride = if is_mono { 1_usize } else { 2_usize };
    let valid_len = tile_valid_len(tile_idx, num_frames);
    let last_idx = if valid_len == 0 { 0 } else { valid_len - 1 };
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
    let p_l_v = if is_active && has_p {
        load_vec4(p_carrier, ib)
    } else {
        Vec4::ZERO
    };
    let p_r_v = if is_active && has_p && !is_mono {
        load_vec4(p_carrier, ib + 1)
    } else {
        Vec4::ZERO
    };
    let cb = ckpt_ss_base + tile_idx * DS_CKPT_VEC4_STRIDE;
    let e_init_l = load_vec4(tile_checkpoints, cb);
    let e_init_r = if is_mono {
        Vec4::ZERO
    } else {
        load_vec4(tile_checkpoints, cb + 1)
    };

    let mut e_l_out = Vec4::ZERO;
    let mut e_r_out = Vec4::ZERO;
    let mut d_end_l = Vec4::ZERO;
    let mut d_end_r = Vec4::ZERO;
    let mut d_m1_l = Vec4::ZERO;
    let mut d_m1_r = Vec4::ZERO;
    let mut play_meta_l = [Vec4::ZERO; 8];
    let mut play_meta_r = [Vec4::ZERO; 8];

    let mut lane = 0_usize;
    while lane < 4 {
        let lp = params.lane(lane);
        let hyst_active = lp.hyst_rho > 0.0 && lp.hyst_eta > 0.0;
        let (ul_c, ur_c, drive_l, drive_r) =
            compute_drive_lr(is_active, is_mono, u_l_v, u_r_v, lane, &lp);

        let mut ch = 0_usize;
        let num_ch = ch_stride;
        while ch < num_ch {
            let u_c = if ch == 0 { ul_c } else { ur_c };
            let drive_e = if ch == 0 { drive_l } else { drive_r };
            let p_raw = if ch == 0 {
                get_lane(p_l_v, lane)
            } else {
                get_lane(p_r_v, lane)
            };
            let e_init = if ch == 0 {
                get_lane(e_init_l, lane)
            } else {
                get_lane(e_init_r, lane)
            };
            let (e_val, _, _, _) = quasi_elk_paralru_forward_scan_256(
                scan_scratch,
                halo,
                lid,
                valid_len,
                is_active,
                lp.alpha,
                lp.delta_alpha,
                drive_e,
                e_init,
            );
            let d_val = if is_active {
                eval_dyn_d_output_fwd(u_c, p_raw, e_val, &lp)
            } else {
                0.0
            };
            let d_c = clamp_f32_fallback(d_val, -SHAPE_S_SAFETY_RAIL, SHAPE_S_SAFETY_RAIL, 0.0);
            let r_curr = scrub_clamped_alg_endpoint_f32(d_c * lp.drive);

            scan_scratch[lid] = d_c;
            scan_scratch[TILE_FRAMES + lid] = r_curr;
            wg_barrier();
            let d_end = if valid_len > 0 {
                scan_scratch[last_idx]
            } else {
                0.0
            };
            let d_m1 = if valid_len >= 2 {
                scan_scratch[last_idx - 1]
            } else {
                0.0
            };
            let r_last = if valid_len > 0 {
                scan_scratch[TILE_FRAMES + last_idx]
            } else {
                0.0
            };
            let r_m1 = if valid_len >= 2 {
                scan_scratch[TILE_FRAMES + last_idx - 1]
            } else {
                0.0
            };
            wg_barrier();

            let (full_sum, m1_sum) = if hyst_active {
                let pe = if is_active {
                    PlayScanElem::from_step(lp.alpha_demag, r_curr, lp.hyst_rho)
                } else {
                    PlayScanElem::identity()
                };
                let (_, _, fs, ms) = play_forward_scan_256(scan_scratch, lid, valid_len, pe, 0.0);
                (fs, ms)
            } else {
                (PlayScanElem::identity(), PlayScanElem::identity())
            };

            if ch == 0 {
                set_lane(&mut e_l_out, lane, e_val);
                set_lane(&mut d_end_l, lane, d_end);
                set_lane(&mut d_m1_l, lane, d_m1);
                set_lane(&mut play_meta_l[0], lane, full_sum.a);
                set_lane(&mut play_meta_l[1], lane, full_sum.lo);
                set_lane(&mut play_meta_l[2], lane, full_sum.hi);
                set_lane(&mut play_meta_l[3], lane, m1_sum.a);
                set_lane(&mut play_meta_l[4], lane, m1_sum.lo);
                set_lane(&mut play_meta_l[5], lane, m1_sum.hi);
                set_lane(&mut play_meta_l[6], lane, r_last);
                set_lane(&mut play_meta_l[7], lane, r_m1);
            } else {
                set_lane(&mut e_r_out, lane, e_val);
                set_lane(&mut d_end_r, lane, d_end);
                set_lane(&mut d_m1_r, lane, d_m1);
                set_lane(&mut play_meta_r[0], lane, full_sum.a);
                set_lane(&mut play_meta_r[1], lane, full_sum.lo);
                set_lane(&mut play_meta_r[2], lane, full_sum.hi);
                set_lane(&mut play_meta_r[3], lane, m1_sum.a);
                set_lane(&mut play_meta_r[4], lane, m1_sum.lo);
                set_lane(&mut play_meta_r[5], lane, m1_sum.hi);
                set_lane(&mut play_meta_r[6], lane, r_last);
                set_lane(&mut play_meta_r[7], lane, r_m1);
            }
            ch += 1;
        }
        lane += 1;
    }

    if is_active {
        store_vec4(e_outputs, ib, e_l_out);
        if !is_mono {
            store_vec4(e_outputs, ib + 1, e_r_out);
        }
    }
    if lid == 0 {
        let cb_next = ckpt_ss_base + (tile_idx + 1) * DS_CKPT_VEC4_STRIDE;
        store_vec4(tile_checkpoints, cb_next + 4, flush_vec4(d_end_l));
        store_vec4(tile_checkpoints, cb_next + 8, flush_vec4(d_m1_l));
        if !is_mono {
            store_vec4(tile_checkpoints, cb_next + 5, flush_vec4(d_end_r));
            store_vec4(tile_checkpoints, cb_next + 9, flush_vec4(d_m1_r));
        }
        let sb = ss_idx * num_frames * ch_stride + tile_idx * 8 * ch_stride;
        let mut slot = 0_usize;
        while slot < 8 {
            store_vec4(y_s_outputs, sb + slot * ch_stride, play_meta_l[slot]);
            if !is_mono {
                store_vec4(y_s_outputs, sb + slot * ch_stride + 1, play_meta_r[slot]);
            }
            slot += 1;
        }
    }
}

/// Pass 3 (`(1, S, B)`): 4-way contracted `1,024`-tile `Play-ADAA1` spine scan resolving
/// `play_prev`, `r_eff_prev`, and (for `Master 4x`) `nonlin_prev` checkpoints.
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn run_ds_hier_pass3(
    lid: usize,
    ss_idx: usize,
    num_frames: usize,
    num_tiles: usize,
    is_mono: bool,
    is_master4x: bool,
    ckpt_ss_base: usize,
    params: &DsParamsUnpacked,
    tile_checkpoints: &mut [Vec4],
    y_s_outputs: &[Vec4],
    scan_scratch: &mut [f32; STRIP_DS_SCAN_FLOATS],
    halo: &mut [f32; STRIP_DS_HALO_FLOATS],
) {
    let ch_stride = if is_mono { 1_usize } else { 2_usize };
    let num_ch = ch_stride;
    let num_blocks = (num_tiles + 3) >> 2;
    let scratch_base = ss_idx * num_frames * ch_stride;

    let r_init_l = load_vec4(tile_checkpoints, ckpt_ss_base + 2);
    let r_init_r = if is_mono {
        Vec4::ZERO
    } else {
        load_vec4(tile_checkpoints, ckpt_ss_base + 3)
    };
    let p_init_l = load_vec4(tile_checkpoints, ckpt_ss_base + 10);
    let p_init_r = if is_mono {
        Vec4::ZERO
    } else {
        load_vec4(tile_checkpoints, ckpt_ss_base + 11)
    };

    let mut out_r_l = [Vec4::ZERO; 4];
    let mut out_r_r = [Vec4::ZERO; 4];
    let mut out_nl_l = [Vec4::ZERO; 4];
    let mut out_nl_r = [Vec4::ZERO; 4];
    let mut out_p_l = [Vec4::ZERO; 4];
    let mut out_p_r = [Vec4::ZERO; 4];

    let mut ch = 0_usize;
    while ch < num_ch {
        let mut lane = 0_usize;
        while lane < 4 {
            let lp = params.lane(lane);
            let hyst_active = lp.hyst_rho > 0.0 && lp.hyst_eta > 0.0;
            let mut fulls = [PlayScanElem::identity(); 4];
            let mut m1s = [PlayScanElem::identity(); 4];
            let mut r_lasts = [0.0_f32; 4];
            let mut r_m1s = [0.0_f32; 4];
            let mut k = 0_usize;
            while k < 4 {
                let t = lid * 4 + k;
                if t < num_tiles {
                    let sb = scratch_base + t * 8 * ch_stride + ch;
                    fulls[k] = PlayScanElem {
                        a: get_lane(load_vec4(y_s_outputs, sb), lane),
                        lo: get_lane(load_vec4(y_s_outputs, sb + ch_stride), lane),
                        hi: get_lane(load_vec4(y_s_outputs, sb + 2 * ch_stride), lane),
                    };
                    m1s[k] = PlayScanElem {
                        a: get_lane(load_vec4(y_s_outputs, sb + 3 * ch_stride), lane),
                        lo: get_lane(load_vec4(y_s_outputs, sb + 4 * ch_stride), lane),
                        hi: get_lane(load_vec4(y_s_outputs, sb + 5 * ch_stride), lane),
                    };
                    r_lasts[k] = get_lane(load_vec4(y_s_outputs, sb + 6 * ch_stride), lane);
                    r_m1s[k] = get_lane(load_vec4(y_s_outputs, sb + 7 * ch_stride), lane);
                }
                k += 1;
            }

            let mut p_ends = [0.0_f32; 4];
            let mut r_eff_ends = [0.0_f32; 4];
            let mut r_eff_m1s = [0.0_f32; 4];
            if hyst_active {
                let b01 = compose_play_scan(fulls[0], fulls[1]);
                let b23 = compose_play_scan(fulls[2], fulls[3]);
                let b_all = compose_play_scan(b01, b23);
                let p_init = if ch == 0 {
                    get_lane(p_init_l, lane)
                } else {
                    get_lane(p_init_r, lane)
                };
                let (p_end_3, _, _, _) =
                    play_forward_scan_256(scan_scratch, lid, num_blocks, b_all, p_init);
                scan_scratch[lid] = p_end_3;
                if lid == 0 {
                    halo[0] = flush_zero(p_init);
                }
                wg_barrier();
                let mut cur_p = if lid == 0 {
                    halo[0]
                } else {
                    scan_scratch[(lid - 1) & 255]
                };
                wg_barrier();

                let mut j = 0_usize;
                while j < 4 {
                    let p_m1 = apply_play_scan(m1s[j], cur_p);
                    let p_end = apply_play_scan(fulls[j], cur_p);
                    p_ends[j] = p_end;
                    r_eff_ends[j] =
                        eval_play_r_eff_gpu(r_lasts[j], p_end, lp.hyst_rho, lp.hyst_eta);
                    r_eff_m1s[j] = eval_play_r_eff_gpu(r_m1s[j], p_m1, lp.hyst_rho, lp.hyst_eta);
                    cur_p = p_end;
                    j += 1;
                }
            } else {
                let mut j = 0_usize;
                while j < 4 {
                    r_eff_ends[j] = r_lasts[j];
                    r_eff_m1s[j] = r_m1s[j];
                    j += 1;
                }
            }

            let mut nl_ends = [0.0_f32; 4];
            if is_master4x {
                let r_init = if ch == 0 {
                    get_lane(r_init_l, lane)
                } else {
                    get_lane(r_init_r, lane)
                };
                scan_scratch[lid] = r_eff_ends[3];
                if lid == 0 {
                    halo[0] = scrub_clamped_alg_endpoint_f32(r_init);
                }
                wg_barrier();
                let mut prev_tile_r = if lid == 0 {
                    halo[0]
                } else {
                    scan_scratch[(lid - 1) & 255]
                };
                wg_barrier();

                let mut j = 0_usize;
                while j < 4 {
                    let t = lid * 4 + j;
                    let vlen = tile_valid_len(t, num_frames);
                    let r_prev_last = if vlen >= 2 { r_eff_m1s[j] } else { prev_tile_r };
                    if t < num_tiles {
                        nl_ends[j] = eval_shape_s_nonlin_fwd(r_prev_last, r_eff_ends[j], &lp);
                    }
                    prev_tile_r = r_eff_ends[j];
                    j += 1;
                }
            }

            let mut j = 0_usize;
            while j < 4 {
                if ch == 0 {
                    set_lane(&mut out_r_l[j], lane, r_eff_ends[j]);
                    set_lane(&mut out_nl_l[j], lane, nl_ends[j]);
                    set_lane(&mut out_p_l[j], lane, p_ends[j]);
                } else {
                    set_lane(&mut out_r_r[j], lane, r_eff_ends[j]);
                    set_lane(&mut out_nl_r[j], lane, nl_ends[j]);
                    set_lane(&mut out_p_r[j], lane, p_ends[j]);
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
            let cb = ckpt_ss_base + (t + 1) * DS_CKPT_VEC4_STRIDE;
            store_vec4(tile_checkpoints, cb + 2, flush_vec4(out_r_l[k]));
            store_vec4(tile_checkpoints, cb + 6, flush_vec4(out_nl_l[k]));
            store_vec4(tile_checkpoints, cb + 10, flush_vec4(out_p_l[k]));
            if !is_mono {
                store_vec4(tile_checkpoints, cb + 3, flush_vec4(out_r_r[k]));
                store_vec4(tile_checkpoints, cb + 7, flush_vec4(out_nl_r[k]));
                store_vec4(tile_checkpoints, cb + 11, flush_vec4(out_p_r[k]));
            }
        }
        k += 1;
    }

    // Patch final-tile d_prev2 when the trailing tile contains a single frame (`valid_len == 1`).
    if lid == 0 && tile_valid_len(num_tiles - 1, num_frames) == 1 {
        let cb_prev = ckpt_ss_base + (num_tiles - 1) * DS_CKPT_VEC4_STRIDE;
        let cb_end = ckpt_ss_base + num_tiles * DS_CKPT_VEC4_STRIDE;
        let d_prev_l = load_vec4(tile_checkpoints, cb_prev + 4);
        store_vec4(tile_checkpoints, cb_end + 8, d_prev_l);
        if !is_mono {
            let d_prev_r = load_vec4(tile_checkpoints, cb_prev + 5);
            store_vec4(tile_checkpoints, cb_end + 9, d_prev_r);
        }
    }
}

/// Pass 4 (`(num_tiles, S, B)`): parallel final Atom `S` emit reading converged `e_outputs` and
/// exact `tile_checkpoints[tile_idx]`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn run_ds_hier_pass4(
    lid: usize,
    tile_idx: usize,
    ss_idx: usize,
    num_frames: usize,
    is_mono: bool,
    is_master4x: bool,
    has_p: bool,
    ckpt_ss_base: usize,
    params: &DsParamsUnpacked,
    inputs: &[Vec4],
    p_carrier: &[Vec4],
    tile_checkpoints: &[Vec4],
    y_s_outputs: &mut [Vec4],
    e_outputs: &[Vec4],
    scan_scratch: &mut [f32; STRIP_DS_SCAN_FLOATS],
    halo: &mut [f32; STRIP_DS_HALO_FLOATS],
) {
    let ch_stride = if is_mono { 1_usize } else { 2_usize };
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
    let p_l_v = if is_active && has_p {
        load_vec4(p_carrier, ib)
    } else {
        Vec4::ZERO
    };
    let p_r_v = if is_active && has_p && !is_mono {
        load_vec4(p_carrier, ib + 1)
    } else {
        Vec4::ZERO
    };
    let e_l_v = if is_active {
        load_vec4(e_outputs, ib)
    } else {
        Vec4::ZERO
    };
    let e_r_v = if is_active && !is_mono {
        load_vec4(e_outputs, ib + 1)
    } else {
        Vec4::ZERO
    };

    let cb = ckpt_ss_base + tile_idx * DS_CKPT_VEC4_STRIDE;
    let r_l_st = load_vec4(tile_checkpoints, cb + 2);
    let r_r_st = load_vec4(tile_checkpoints, cb + 3);
    let d_l_st = load_vec4(tile_checkpoints, cb + 4);
    let d_r_st = load_vec4(tile_checkpoints, cb + 5);
    let nl_l_st = load_vec4(tile_checkpoints, cb + 6);
    let nl_r_st = load_vec4(tile_checkpoints, cb + 7);
    let d2_l_st = load_vec4(tile_checkpoints, cb + 8);
    let d2_r_st = load_vec4(tile_checkpoints, cb + 9);
    let pl_l_st = load_vec4(tile_checkpoints, cb + 10);
    let pl_r_st = load_vec4(tile_checkpoints, cb + 11);

    let mut ys_l_out = Vec4::ZERO;
    let mut ys_r_out = Vec4::ZERO;
    let num_ch = ch_stride;
    let mut lane = 0_usize;
    while lane < 4 {
        let lp = params.lane(lane);
        let hyst_active = lp.hyst_rho > 0.0 && lp.hyst_eta > 0.0;
        let mut ch = 0_usize;
        while ch < num_ch {
            let u_c = if is_active {
                clamp_f32_fallback(
                    get_lane(if ch == 0 { u_l_v } else { u_r_v }, lane),
                    -DYN_D_SAFETY_RAIL,
                    DYN_D_SAFETY_RAIL,
                    0.0,
                )
            } else {
                0.0
            };
            let p_raw = get_lane(if ch == 0 { p_l_v } else { p_r_v }, lane);
            let e_val = get_lane(if ch == 0 { e_l_v } else { e_r_v }, lane);
            let d_val = if is_active {
                eval_dyn_d_output_fwd(u_c, p_raw, e_val, &lp)
            } else {
                0.0
            };
            let d_c = clamp_f32_fallback(d_val, -SHAPE_S_SAFETY_RAIL, SHAPE_S_SAFETY_RAIL, 0.0);
            let r_curr = scrub_clamped_alg_endpoint_f32(d_c * lp.drive);
            let play_init = get_lane(if ch == 0 { pl_l_st } else { pl_r_st }, lane);
            let r_eff_curr = if hyst_active {
                let pe = if is_active {
                    PlayScanElem::from_step(lp.alpha_demag, r_curr, lp.hyst_rho)
                } else {
                    PlayScanElem::identity()
                };
                let (p_val, _, _, _) =
                    play_forward_scan_256(scan_scratch, lid, valid_len, pe, play_init);
                eval_play_r_eff_gpu(r_curr, p_val, lp.hyst_rho, lp.hyst_eta)
            } else {
                r_curr
            };

            let d_init = get_lane(if ch == 0 { d_l_st } else { d_r_st }, lane);
            let r_init = get_lane(if ch == 0 { r_l_st } else { r_r_st }, lane);
            let nl_init = get_lane(if ch == 0 { nl_l_st } else { nl_r_st }, lane);
            let d2_init = get_lane(if ch == 0 { d2_l_st } else { d2_r_st }, lane);

            scan_scratch[lid] = d_c;
            scan_scratch[TILE_FRAMES + lid] = r_eff_curr;
            if lid == 0 {
                halo[0] =
                    clamp_f32_fallback(d_init, -SHAPE_S_SAFETY_RAIL, SHAPE_S_SAFETY_RAIL, 0.0);
                halo[1] = scrub_clamped_alg_endpoint_f32(r_init);
                halo[3] =
                    clamp_f32_fallback(d2_init, -SHAPE_S_SAFETY_RAIL, SHAPE_S_SAFETY_RAIL, 0.0);
            }
            wg_barrier();
            let d_prev = if lid == 0 {
                halo[0]
            } else {
                scan_scratch[(lid - 1) & 255]
            };
            let d_prev2 = if lid == 0 {
                halo[3]
            } else if lid == 1 {
                halo[0]
            } else {
                scan_scratch[(lid - 2) & 255]
            };
            let r_prev = if lid == 0 {
                halo[1]
            } else {
                scan_scratch[TILE_FRAMES + ((lid - 1) & 255)]
            };
            wg_barrier();

            let nonlin_curr = if is_active {
                eval_shape_s_nonlin_fwd(r_prev, r_eff_curr, &lp)
            } else {
                0.0
            };
            let y_s = if is_master4x {
                scan_scratch[lid] = nonlin_curr;
                if lid == 0 {
                    halo[2] = flush_zero(nl_init);
                }
                wg_barrier();
                let nl_prev = if lid == 0 {
                    halo[2]
                } else {
                    scan_scratch[(lid - 1) & 255]
                };
                wg_barrier();
                let nl_box2 = 0.5 * (nonlin_curr + nl_prev);
                let d_al = 0.25 * ((d_c + d_prev2) + (d_prev + d_prev));
                if is_active {
                    flush_zero((1.0 - lp.lin_mix) * nl_box2 + lp.lin_mix * d_al)
                } else {
                    0.0
                }
            } else {
                let d_al = 0.5 * (d_c + d_prev);
                if is_active {
                    flush_zero((1.0 - lp.lin_mix) * nonlin_curr + lp.lin_mix * d_al)
                } else {
                    0.0
                }
            };
            if ch == 0 {
                set_lane(&mut ys_l_out, lane, y_s);
            } else {
                set_lane(&mut ys_r_out, lane, y_s);
            }
            ch += 1;
        }
        lane += 1;
    }

    if is_active {
        store_vec4(y_s_outputs, ib, ys_l_out);
        if !is_mono {
            store_vec4(y_s_outputs, ib + 1, ys_r_out);
        }
    }
}
