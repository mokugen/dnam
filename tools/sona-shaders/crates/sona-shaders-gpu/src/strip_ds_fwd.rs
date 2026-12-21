#![forbid(unsafe_code)]

//! Fused `SONA v5.0` Atom `D` (asymmetric `C^2` `ParaLRU` via `2-step` `Quasi-ELK` + vertical
//! `stereo_link` + bidirectional `0-FDIV` `UnifiedLogKneeVca` + `P -> D` AM + `b_dyn * e`) and
//! Atom `S` (exact demagnetized `Play-ADAA1` monoid scan + `AlgADAA1(4096, NR3)` + $C^2$
//! wavefolder + zero-DC `g_even` + delay-matched `lin_mix` for `1x/2x` and `Master 4x`) forward
//! scan kernel (`strip_ds_fwd_256`, exact `3,136 B <= 4,096 B` workgroup SRAM, with 2-level
//! `256 x 1,024 = 262,144`-subsample hierarchical spine scan; `ADR-0030`, `REQ-4.2`,
//! `ref[train.pipeline.webgpu-scans-and-ozaki]`).

mod hier;

use crate::abi::{
    DS_CKPT_VEC4_STRIDE, DS_PARAMS_VEC4_STRIDE, STRIP_DS_FLAG_HAS_P_CARRIER,
    STRIP_DS_FLAG_HIER_SCAN, STRIP_DS_FLAG_MASTER_4X, STRIP_DS_FLAG_MONO_4LANE,
    STRIP_DS_HALO_FLOATS, STRIP_DS_SCAN_FLOATS, StripDsUniforms, TILE_FRAMES,
};
use crate::reduce::wg_barrier;
use crate::strip_ds_math::{
    DsLaneParams, DsParamsUnpacked, eval_dyn_d_output_fwd, eval_play_r_eff_gpu,
    eval_shape_s_nonlin_fwd, smooth_full_wave_val_and_deriv,
};
use crate::strip_math::{
    clamp_f32_fallback, flush_vec4, flush_zero, get_lane, load_vec4, set_lane, store_vec4,
};
use crate::strip_scans::{PlayScanElem, play_forward_scan_256, quasi_elk_paralru_forward_scan_256};
use dnam_kernels::{DYN_D_SAFETY_RAIL, SHAPE_S_SAFETY_RAIL, scrub_clamped_alg_endpoint_f32};
use spirv_std::glam::{UVec3, Vec4};

const _: () = assert!(STRIP_DS_SCAN_FLOATS == 768 && STRIP_DS_HALO_FLOATS == 16);
const _: () = assert!(DS_PARAMS_VEC4_STRIDE == 20 && DS_CKPT_VEC4_STRIDE == 12);

/// Runs fused `D + S` for one scalar channel `(lane, ch)` across a 256-frame tile inside
/// `3,136 B` SRAM (`scan_scratch[0..768]` + `halo[0..16]`).
#[allow(clippy::too_many_arguments)]
#[inline]
fn run_ds_channel_tile(
    lid: usize,
    valid_len: usize,
    is_active: bool,
    is_master4x: bool,
    u_c: f32,
    r_link: f32,
    p_raw: f32,
    lp: &DsLaneParams,
    e_init: f32,
    r_init: f32,
    d_init: f32,
    nonlin_init: f32,
    d_prev2_init: f32,
    play_init: f32,
    scan_scratch: &mut [f32; STRIP_DS_SCAN_FLOATS],
    halo: &mut [f32; STRIP_DS_HALO_FLOATS],
) -> (f32, f32, f32, f32, f32, f32, f32, f32) {
    let drive_e = lp.beta_signed * u_c + lp.beta_rect * r_link;
    let (e_val, _, e_end, _) = quasi_elk_paralru_forward_scan_256(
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
        eval_dyn_d_output_fwd(u_c, p_raw, e_val, lp)
    } else {
        0.0
    };
    let d_c = clamp_f32_fallback(d_val, -SHAPE_S_SAFETY_RAIL, SHAPE_S_SAFETY_RAIL, 0.0);
    let r_curr = scrub_clamped_alg_endpoint_f32(d_c * lp.drive);

    let (r_eff_curr, play_end) = if lp.hyst_rho > 0.0 && lp.hyst_eta > 0.0 {
        let pe = if is_active {
            PlayScanElem::from_step(lp.alpha_demag, r_curr, lp.hyst_rho)
        } else {
            PlayScanElem::identity()
        };
        let (p_val, p_end, _, _) =
            play_forward_scan_256(scan_scratch, lid, valid_len, pe, play_init);
        (
            eval_play_r_eff_gpu(r_curr, p_val, lp.hyst_rho, lp.hyst_eta),
            p_end,
        )
    } else {
        (r_curr, 0.0)
    };

    let last_idx = if valid_len == 0 {
        0
    } else if valid_len <= TILE_FRAMES {
        valid_len - 1
    } else {
        TILE_FRAMES - 1
    };
    scan_scratch[lid] = d_c;
    scan_scratch[TILE_FRAMES + lid] = r_eff_curr;
    if lid == 0 {
        halo[0] = clamp_f32_fallback(d_init, -SHAPE_S_SAFETY_RAIL, SHAPE_S_SAFETY_RAIL, 0.0);
        halo[1] = scrub_clamped_alg_endpoint_f32(r_init);
        halo[3] = clamp_f32_fallback(d_prev2_init, -SHAPE_S_SAFETY_RAIL, SHAPE_S_SAFETY_RAIL, 0.0);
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
    let d_end = if valid_len > 0 {
        scan_scratch[last_idx]
    } else {
        halo[0]
    };
    let d_prev2_end = if valid_len >= 2 {
        scan_scratch[last_idx - 1]
    } else if valid_len == 1 {
        halo[0]
    } else {
        halo[3]
    };
    let r_end = if valid_len > 0 {
        scan_scratch[TILE_FRAMES + last_idx]
    } else {
        halo[1]
    };
    wg_barrier();

    let nonlin_curr = if is_active {
        eval_shape_s_nonlin_fwd(r_prev, r_eff_curr, lp)
    } else {
        0.0
    };

    if is_master4x {
        scan_scratch[lid] = nonlin_curr;
        if lid == 0 {
            halo[2] = flush_zero(nonlin_init);
        }
        wg_barrier();
        let nonlin_prev = if lid == 0 {
            halo[2]
        } else {
            scan_scratch[(lid - 1) & 255]
        };
        let nonlin_end = if valid_len > 0 {
            scan_scratch[last_idx]
        } else {
            halo[2]
        };
        wg_barrier();

        let nonlin_box2 = 0.5 * (nonlin_curr + nonlin_prev);
        let d_aligned = 0.25 * ((d_c + d_prev2) + (d_prev + d_prev));
        let y_s = if is_active {
            flush_zero((1.0 - lp.lin_mix) * nonlin_box2 + lp.lin_mix * d_aligned)
        } else {
            0.0
        };
        (
            y_s,
            e_val,
            e_end,
            r_end,
            d_end,
            nonlin_end,
            d_prev2_end,
            play_end,
        )
    } else {
        let d_aligned = 0.5 * (d_c + d_prev);
        let y_s = if is_active {
            flush_zero((1.0 - lp.lin_mix) * nonlin_curr + lp.lin_mix * d_aligned)
        } else {
            0.0
        };
        (y_s, e_val, e_end, r_end, d_end, 0.0, d_prev2_end, play_end)
    }
}

/// Shared implementation of `strip_ds_fwd_256` (`3,136 B <= 4,096 B` workgroup SRAM).
///
/// Dispatch `(num_windows, num_strips, num_stems)` with `@workgroup_size(256, 1, 1)`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn strip_ds_fwd_256_impl(
    wg_id: UVec3,
    local_id: UVec3,
    uniforms: &StripDsUniforms,
    inputs: &[Vec4],
    p_carrier: &[Vec4],
    cell_params: &[Vec4],
    tile_checkpoints: &mut [Vec4],
    y_s_outputs: &mut [Vec4],
    e_outputs: &mut [Vec4],
    scan_scratch: &mut [f32; STRIP_DS_SCAN_FLOATS],
    halo: &mut [f32; STRIP_DS_HALO_FLOATS],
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
    let is_mono = (uniforms.mode_flags & STRIP_DS_FLAG_MONO_4LANE) != 0;
    let is_master4x = (uniforms.mode_flags & STRIP_DS_FLAG_MASTER_4X) != 0;
    let has_p = (uniforms.mode_flags & STRIP_DS_FLAG_HAS_P_CARRIER) != 0;
    let is_hier = (uniforms.mode_flags & STRIP_DS_FLAG_HIER_SCAN) != 0;
    let ch_stride = if is_mono { 1_usize } else { 2_usize };

    let params = DsParamsUnpacked::load(cell_params, ss_idx * DS_PARAMS_VEC4_STRIDE);
    let ckpt_ss_base = ss_idx * (num_tiles + 1) * DS_CKPT_VEC4_STRIDE;

    if is_hier {
        let pass = uniforms.pass_mode;
        if pass == 0 {
            let tile_idx = (uniforms.tile_start as usize) + (wg_id.x as usize);
            if tile_idx < num_tiles {
                hier::run_ds_hier_pass0(
                    lid,
                    tile_idx,
                    ss_idx,
                    num_frames,
                    is_mono,
                    uniforms.mode_flags,
                    ckpt_ss_base,
                    &params,
                    inputs,
                    tile_checkpoints,
                    e_outputs,
                    scan_scratch,
                    halo,
                );
            }
        } else if pass == 1 {
            hier::run_ds_hier_pass1(
                lid,
                ss_idx,
                num_frames,
                num_tiles,
                is_mono,
                uniforms.mode_flags,
                ckpt_ss_base,
                &params,
                tile_checkpoints,
                e_outputs,
                scan_scratch,
                halo,
            );
        } else if pass == 2 {
            let tile_idx = (uniforms.tile_start as usize) + (wg_id.x as usize);
            if tile_idx < num_tiles {
                hier::run_ds_hier_pass2(
                    lid,
                    tile_idx,
                    ss_idx,
                    num_frames,
                    is_mono,
                    has_p,
                    ckpt_ss_base,
                    &params,
                    inputs,
                    p_carrier,
                    tile_checkpoints,
                    y_s_outputs,
                    e_outputs,
                    scan_scratch,
                    halo,
                );
            }
        } else if pass == 3 {
            hier::run_ds_hier_pass3(
                lid,
                ss_idx,
                num_frames,
                num_tiles,
                is_mono,
                is_master4x,
                ckpt_ss_base,
                &params,
                tile_checkpoints,
                y_s_outputs,
                scan_scratch,
                halo,
            );
        } else if pass == 4 {
            let tile_idx = (uniforms.tile_start as usize) + (wg_id.x as usize);
            if tile_idx < num_tiles {
                hier::run_ds_hier_pass4(
                    lid,
                    tile_idx,
                    ss_idx,
                    num_frames,
                    is_mono,
                    is_master4x,
                    has_p,
                    ckpt_ss_base,
                    &params,
                    inputs,
                    p_carrier,
                    tile_checkpoints,
                    y_s_outputs,
                    e_outputs,
                    scan_scratch,
                    halo,
                );
            }
        }
        return;
    }

    let tiles_per_window = if uniforms.pass_mode == 0 {
        num_tiles
    } else {
        uniforms.pass_mode as usize
    };
    let t_begin = (uniforms.tile_start as usize) + (wg_id.x as usize) * tiles_per_window;
    if t_begin >= num_tiles {
        return;
    }
    let t_end_raw = t_begin + tiles_per_window;
    let t_end = if t_end_raw < num_tiles {
        t_end_raw
    } else {
        num_tiles
    };

    let c0 = ckpt_ss_base + t_begin * DS_CKPT_VEC4_STRIDE;
    let mut e_l_st = load_vec4(tile_checkpoints, c0);
    let mut e_r_st = load_vec4(tile_checkpoints, c0 + 1);
    let mut r_l_st = load_vec4(tile_checkpoints, c0 + 2);
    let mut r_r_st = load_vec4(tile_checkpoints, c0 + 3);
    let mut d_l_st = load_vec4(tile_checkpoints, c0 + 4);
    let mut d_r_st = load_vec4(tile_checkpoints, c0 + 5);
    let mut nl_l_st = load_vec4(tile_checkpoints, c0 + 6);
    let mut nl_r_st = load_vec4(tile_checkpoints, c0 + 7);
    let mut d2_l_st = load_vec4(tile_checkpoints, c0 + 8);
    let mut d2_r_st = load_vec4(tile_checkpoints, c0 + 9);
    let mut pl_l_st = load_vec4(tile_checkpoints, c0 + 10);
    let mut pl_r_st = load_vec4(tile_checkpoints, c0 + 11);

    let mut tile_idx = t_begin;
    while tile_idx < t_end {
        let tile_frame0 = tile_idx * TILE_FRAMES;
        let frame_idx = tile_frame0 + lid;
        let is_active = frame_idx < num_frames;
        let valid_len = if tile_frame0 >= num_frames {
            0
        } else {
            let rem = num_frames - tile_frame0;
            if rem > TILE_FRAMES { TILE_FRAMES } else { rem }
        };

        if tile_idx > t_begin && lid == 0 {
            let cb = ckpt_ss_base + tile_idx * DS_CKPT_VEC4_STRIDE;
            store_vec4(tile_checkpoints, cb, flush_vec4(e_l_st));
            store_vec4(tile_checkpoints, cb + 1, flush_vec4(e_r_st));
            store_vec4(tile_checkpoints, cb + 2, flush_vec4(r_l_st));
            store_vec4(tile_checkpoints, cb + 3, flush_vec4(r_r_st));
            store_vec4(tile_checkpoints, cb + 4, flush_vec4(d_l_st));
            store_vec4(tile_checkpoints, cb + 5, flush_vec4(d_r_st));
            store_vec4(tile_checkpoints, cb + 6, flush_vec4(nl_l_st));
            store_vec4(tile_checkpoints, cb + 7, flush_vec4(nl_r_st));
            store_vec4(tile_checkpoints, cb + 8, flush_vec4(d2_l_st));
            store_vec4(tile_checkpoints, cb + 9, flush_vec4(d2_r_st));
            store_vec4(tile_checkpoints, cb + 10, flush_vec4(pl_l_st));
            store_vec4(tile_checkpoints, cb + 11, flush_vec4(pl_r_st));
        }
        wg_barrier();

        let ss_frame = ss_idx * num_frames + frame_idx;
        let ib = ss_frame * ch_stride;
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

        let mut ys_l_out = Vec4::ZERO;
        let mut ys_r_out = Vec4::ZERO;
        let mut e_l_out = Vec4::ZERO;
        let mut e_r_out = Vec4::ZERO;

        let mut lane = 0_usize;
        while lane < 4 {
            let lp = params.lane(lane);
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

            let (ysl, el, e_end_l, r_end_l, d_end_l, nl_end_l, d2_end_l, pl_end_l) =
                run_ds_channel_tile(
                    lid,
                    valid_len,
                    is_active,
                    is_master4x,
                    ul_c,
                    r_link_l,
                    get_lane(p_l_v, lane),
                    &lp,
                    get_lane(e_l_st, lane),
                    get_lane(r_l_st, lane),
                    get_lane(d_l_st, lane),
                    get_lane(nl_l_st, lane),
                    get_lane(d2_l_st, lane),
                    get_lane(pl_l_st, lane),
                    scan_scratch,
                    halo,
                );
            set_lane(&mut ys_l_out, lane, ysl);
            set_lane(&mut e_l_out, lane, el);
            set_lane(&mut e_l_st, lane, e_end_l);
            set_lane(&mut r_l_st, lane, r_end_l);
            set_lane(&mut d_l_st, lane, d_end_l);
            set_lane(&mut nl_l_st, lane, nl_end_l);
            set_lane(&mut d2_l_st, lane, d2_end_l);
            set_lane(&mut pl_l_st, lane, pl_end_l);

            if !is_mono {
                let (ysr, er, e_end_r, r_end_r, d_end_r, nl_end_r, d2_end_r, pl_end_r) =
                    run_ds_channel_tile(
                        lid,
                        valid_len,
                        is_active,
                        is_master4x,
                        ur_c,
                        r_link_r,
                        get_lane(p_r_v, lane),
                        &lp,
                        get_lane(e_r_st, lane),
                        get_lane(r_r_st, lane),
                        get_lane(d_r_st, lane),
                        get_lane(nl_r_st, lane),
                        get_lane(d2_r_st, lane),
                        get_lane(pl_r_st, lane),
                        scan_scratch,
                        halo,
                    );
                set_lane(&mut ys_r_out, lane, ysr);
                set_lane(&mut e_r_out, lane, er);
                set_lane(&mut e_r_st, lane, e_end_r);
                set_lane(&mut r_r_st, lane, r_end_r);
                set_lane(&mut d_r_st, lane, d_end_r);
                set_lane(&mut nl_r_st, lane, nl_end_r);
                set_lane(&mut d2_r_st, lane, d2_end_r);
                set_lane(&mut pl_r_st, lane, pl_end_r);
            }
            lane += 1;
        }

        if is_active {
            store_vec4(y_s_outputs, ib, ys_l_out);
            store_vec4(e_outputs, ib, e_l_out);
            if !is_mono {
                store_vec4(y_s_outputs, ib + 1, ys_r_out);
                store_vec4(e_outputs, ib + 1, e_r_out);
            }
        }
        tile_idx += 1;
    }

    if lid == 0 {
        let ce = ckpt_ss_base + t_end * DS_CKPT_VEC4_STRIDE;
        store_vec4(tile_checkpoints, ce, flush_vec4(e_l_st));
        store_vec4(tile_checkpoints, ce + 1, flush_vec4(e_r_st));
        store_vec4(tile_checkpoints, ce + 2, flush_vec4(r_l_st));
        store_vec4(tile_checkpoints, ce + 3, flush_vec4(r_r_st));
        store_vec4(tile_checkpoints, ce + 4, flush_vec4(d_l_st));
        store_vec4(tile_checkpoints, ce + 5, flush_vec4(d_r_st));
        store_vec4(tile_checkpoints, ce + 6, flush_vec4(nl_l_st));
        store_vec4(tile_checkpoints, ce + 7, flush_vec4(nl_r_st));
        store_vec4(tile_checkpoints, ce + 8, flush_vec4(d2_l_st));
        store_vec4(tile_checkpoints, ce + 9, flush_vec4(d2_r_st));
        store_vec4(tile_checkpoints, ce + 10, flush_vec4(pl_l_st));
        store_vec4(tile_checkpoints, ce + 11, flush_vec4(pl_r_st));
    }
}
