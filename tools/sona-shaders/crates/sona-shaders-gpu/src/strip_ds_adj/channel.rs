#![forbid(unsafe_code)]

//! Single-channel recomputation, cross-tile Atom `S` seam evaluation, and `O(log2 N)` reverse
//! suffix scan for `strip_ds_adj_256` inside `2,064 B` workgroup SRAM (`ADR-0030`,
//! `ref[train.pipeline.webgpu-scans-and-ozaki]`, `ref[arch.operators.differentiability]`).

use crate::abi::{DS_CKPT_VEC4_STRIDE, STRIP_DS_HALO_FLOATS, STRIP_DS_SCAN_FLOATS, TILE_FRAMES};
use crate::reduce::wg_barrier;
use crate::strip_ds_math::{
    DsLaneParams, eval_dyn_d_output_fwd, eval_shape_s_local_pullback, eval_shape_s_nonlin_fwd,
    eval_vca_val_and_derivs_gpu, finalize_shape_s_d_and_drive, smooth_full_wave_val_and_deriv,
};
use crate::strip_math::{clamp_f32_fallback, flush_zero, get_lane, load_vec4};
use crate::strip_scans::{linear_forward_scan_256, linear_reverse_suffix_scan_256};
use dnam_kernels::{
    DYN_D_SAFETY_RAIL, LinearScanElem, MAX_DYN_D_CARRIER, SHAPE_S_SAFETY_RAIL,
    scrub_clamped_alg_endpoint_f32,
};
use spirv_std::glam::Vec4;

/// Per-channel backward outputs returned from one `(lane, ch)` tile pass.
#[derive(Copy, Clone)]
pub(crate) struct DsChannelAdjOut {
    pub summary: LinearScanElem,
    pub lam: f32,
    pub e_prev: f32,
    pub adj_u_dir: f32,
    pub adj_p: f32,
    pub adj_w_p: f32,
    pub adj_b_dyn: f32,
    pub adj_theta_lin: f32,
    pub adj_c_knee: f32,
    pub adj_l_scale: f32,
    pub adj_slope: f32,
    pub adj_b_makeup: f32,
    pub adj_drive: f32,
    pub adj_g_even: f32,
    pub adj_wf_mix: f32,
    pub adj_lin_mix: f32,
    pub entry_r_adj: f32,
    pub entry_d_adj: f32,
}

/// Evaluates the 1-step cross-tile Atom `S` seam `(adj_r_prev, adj_d_prev)` entering the last
/// active frame of `tile_idx` from frame `0` of `tile_idx + 1` (using `tile_checkpoints[tile+1]`).
#[allow(clippy::too_many_arguments)]
#[inline]
fn eval_next_tile_seam(
    f_next: usize,
    num_frames: usize,
    ss_idx: usize,
    num_tiles: usize,
    tile_idx: usize,
    ch: usize,
    lane: usize,
    is_mono: bool,
    is_master4x: bool,
    has_p: bool,
    lp: &DsLaneParams,
    inputs: &[Vec4],
    p_carrier: &[Vec4],
    tile_checkpoints: &[Vec4],
    upstream_adjs: &[Vec4],
) -> (f32, f32) {
    let ch_stride = if is_mono { 1_usize } else { 2_usize };
    let ss_f = ss_idx * num_frames + f_next;
    let ib = ss_f * ch_stride;
    let ul = clamp_f32_fallback(
        get_lane(load_vec4(inputs, ib), lane),
        -DYN_D_SAFETY_RAIL,
        DYN_D_SAFETY_RAIL,
        0.0,
    );
    let ur = if is_mono {
        0.0
    } else {
        clamp_f32_fallback(
            get_lane(load_vec4(inputs, ib + 1), lane),
            -DYN_D_SAFETY_RAIL,
            DYN_D_SAFETY_RAIL,
            0.0,
        )
    };
    let (rl, _) = smooth_full_wave_val_and_deriv(ul);
    let (r_link_l, r_link_r) = if is_mono {
        (rl, 0.0)
    } else {
        let (rr, _) = smooth_full_wave_val_and_deriv(ur);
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
    let u_c = if ch == 0 { ul } else { ur };
    let r_link = if ch == 0 { r_link_l } else { r_link_r };
    let p_raw = if has_p {
        get_lane(load_vec4(p_carrier, ib + ch), lane)
    } else {
        0.0
    };

    let ckpt_next = (ss_idx * (num_tiles + 1) + tile_idx + 1) * DS_CKPT_VEC4_STRIDE;
    let e_prev = get_lane(load_vec4(tile_checkpoints, ckpt_next + ch), lane);
    let r_prev = get_lane(load_vec4(tile_checkpoints, ckpt_next + 2 + ch), lane);
    let d_prev = get_lane(load_vec4(tile_checkpoints, ckpt_next + 4 + ch), lane);
    let nl_prev = get_lane(load_vec4(tile_checkpoints, ckpt_next + 6 + ch), lane);
    let d_prev2 = get_lane(load_vec4(tile_checkpoints, ckpt_next + 8 + ch), lane);

    let drive_e = lp.beta_signed * u_c + lp.beta_rect * r_link;
    let e_new = clamp_f32_fallback(
        lp.alpha * flush_zero(e_prev) + (1.0 - lp.alpha) * drive_e,
        -DYN_D_SAFETY_RAIL,
        DYN_D_SAFETY_RAIL,
        0.0,
    );
    let d_new = eval_dyn_d_output_fwd(u_c, p_raw, e_new, lp);

    let adj_y = get_lane(load_vec4(upstream_adjs, ib + ch), lane);
    let adj_y_next = if is_master4x && f_next + 1 < num_frames {
        let ib2 = (ss_f + 1) * ch_stride;
        get_lane(load_vec4(upstream_adjs, ib2 + ch), lane)
    } else {
        0.0
    };
    let adj_y_next2 = if is_master4x && f_next + 2 < num_frames {
        let ib3 = (ss_f + 2) * ch_stride;
        get_lane(load_vec4(upstream_adjs, ib3 + ch), lane)
    } else {
        0.0
    };
    let pb = eval_shape_s_local_pullback(
        r_prev,
        d_prev,
        d_prev2,
        d_new,
        nl_prev,
        lp,
        adj_y,
        adj_y_next,
        adj_y_next2,
        is_master4x,
    );
    (pb.adj_r_prev_loc, pb.adj_d_prev_loc)
}

/// Runs forward recompute, Atom `S` pullback (with exact cross-tile seams), local `D` pullback,
/// and `O(log2 N)` reverse suffix scan for one `(lane, ch)` inside `2,064 B` SRAM.
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn run_ds_channel_adj_tile(
    lid: usize,
    valid_len: usize,
    frame_idx: usize,
    tile_frame0: usize,
    num_frames: usize,
    ss_idx: usize,
    num_tiles: usize,
    tile_idx: usize,
    ch: usize,
    lane: usize,
    is_active: bool,
    is_mono: bool,
    is_master4x: bool,
    has_p: bool,
    u_c: f32,
    r_link: f32,
    p_raw: f32,
    adj_y: f32,
    adj_y_next_box2: f32,
    adj_y_next2_box2: f32,
    adj_e_local: f32,
    e_init: f32,
    r_init: f32,
    d_init: f32,
    nl_init: f32,
    d_prev2_init: f32,
    adj_e_out: f32,
    in_exit_r: f32,
    in_exit_d: f32,
    lp: &DsLaneParams,
    inputs: &[Vec4],
    p_carrier: &[Vec4],
    tile_checkpoints: &[Vec4],
    upstream_adjs: &[Vec4],
    scan_scratch: &mut [f32; STRIP_DS_SCAN_FLOATS],
    halo: &mut [f32; STRIP_DS_HALO_FLOATS],
) -> DsChannelAdjOut {
    let one_m_alpha = 1.0 - lp.alpha;
    let drive_e = lp.beta_signed * u_c + lp.beta_rect * r_link;
    let fwd_elem = if is_active {
        LinearScanElem {
            a: lp.alpha,
            b: one_m_alpha * drive_e,
        }
    } else {
        LinearScanElem::identity()
    };

    // 1. Recompute e[lid] and e_prev[lid].
    let (e_raw, _) = linear_forward_scan_256(scan_scratch, lid, valid_len, fwd_elem, e_init);
    let e_val = clamp_f32_fallback(e_raw, -DYN_D_SAFETY_RAIL, DYN_D_SAFETY_RAIL, 0.0);

    scan_scratch[lid] = e_val;
    if lid == 0 {
        halo[0] = flush_zero(e_init);
    }
    wg_barrier();
    let e_prev = if lid == 0 {
        halo[0]
    } else {
        scan_scratch[(lid - 1) & 255]
    };
    wg_barrier();

    // 2. Recompute d_val, stage (d_c, r_curr) to get (d_prev, r_prev).
    let d_val = if is_active {
        eval_dyn_d_output_fwd(u_c, p_raw, e_val, lp)
    } else {
        0.0
    };
    let d_c = clamp_f32_fallback(d_val, -SHAPE_S_SAFETY_RAIL, SHAPE_S_SAFETY_RAIL, 0.0);
    let r_curr = scrub_clamped_alg_endpoint_f32(d_c * lp.drive);

    scan_scratch[lid] = d_c;
    scan_scratch[TILE_FRAMES + lid] = r_curr;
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
    wg_barrier();

    let nl_prev = if is_master4x {
        let nl_curr = if is_active {
            eval_shape_s_nonlin_fwd(r_prev, r_curr, lp)
        } else {
            0.0
        };
        scan_scratch[lid] = nl_curr;
        if lid == 0 {
            halo[2] = flush_zero(nl_init);
        }
        wg_barrier();
        let prev = if lid == 0 {
            halo[2]
        } else {
            scan_scratch[(lid - 1) & 255]
        };
        wg_barrier();
        prev
    } else {
        0.0
    };

    // 3. Local Atom S pullback and left-shift of (adj_r_prev, adj_d_prev) with exact tile seam.
    let pb = if is_active {
        eval_shape_s_local_pullback(
            r_prev,
            d_prev,
            d_prev2,
            d_val,
            nl_prev,
            lp,
            adj_y,
            adj_y_next_box2,
            adj_y_next2_box2,
            is_master4x,
        )
    } else {
        eval_shape_s_local_pullback(0.0, 0.0, 0.0, 0.0, 0.0, lp, 0.0, 0.0, 0.0, is_master4x)
    };

    scan_scratch[lid] = if is_active { pb.adj_r_prev_loc } else { 0.0 };
    scan_scratch[TILE_FRAMES + lid] = if is_active { pb.adj_d_prev_loc } else { 0.0 };
    if lid == 0 {
        let f_next = tile_frame0 + valid_len;
        if valid_len > 0 && f_next < num_frames {
            let (sr, sd) = eval_next_tile_seam(
                f_next,
                num_frames,
                ss_idx,
                num_tiles,
                tile_idx,
                ch,
                lane,
                is_mono,
                is_master4x,
                has_p,
                lp,
                inputs,
                p_carrier,
                tile_checkpoints,
                upstream_adjs,
            );
            halo[0] = sr;
            halo[1] = sd;
        } else {
            halo[0] = in_exit_r;
            halo[1] = in_exit_d;
        }
    }
    wg_barrier();

    let (adj_r_from_next, adj_d_from_next) = if is_active {
        if lid + 1 < valid_len {
            (scan_scratch[lid + 1], scan_scratch[TILE_FRAMES + lid + 1])
        } else if lid + 1 == valid_len {
            (halo[0], halo[1])
        } else {
            (0.0, 0.0)
        }
    } else {
        (0.0, 0.0)
    };
    let entry_r_adj = scan_scratch[0];
    let entry_d_adj = scan_scratch[TILE_FRAMES];
    wg_barrier();

    let (adj_d, adj_drive) = if is_active {
        finalize_shape_s_d_and_drive(
            d_val,
            lp.drive,
            pb.adj_r_curr_loc + adj_r_from_next,
            pb.adj_d_curr_lin,
            adj_d_from_next,
        )
    } else {
        (0.0, 0.0)
    };

    // 4. Local Atom D output pullback (VCA + P->D AM + b_dyn * e) -> adj_e_tot.
    let vca = eval_vca_val_and_derivs_gpu(e_val, lp);
    let p_c = clamp_f32_fallback(p_raw, -MAX_DYN_D_CARRIER, MAX_DYN_D_CARRIER, 0.0);
    let am = 1.0 + lp.w_p * p_c;
    let adj_g = if is_active { adj_d * am * u_c } else { 0.0 };
    let adj_u_dir = if is_active { adj_d * vca.g * am } else { 0.0 };
    let adj_p = if is_active && has_p {
        adj_d * vca.g * u_c * lp.w_p
    } else {
        0.0
    };
    let adj_w_p = if is_active && has_p {
        adj_d * vca.g * u_c * p_c
    } else {
        0.0
    };
    let adj_b_dyn = if is_active { adj_d * e_val } else { 0.0 };
    let adj_e_tot = if is_active {
        adj_e_local + adj_d * lp.b_dyn + adj_g * vca.dg_de
    } else {
        0.0
    };

    // 5. O(log2 N) reverse-time suffix scan for lam[t] = dL / de[t].
    let rev_elem = if is_active {
        let a_step = if lid + 1 < valid_len { lp.alpha } else { 1.0 };
        LinearScanElem {
            a: a_step,
            b: adj_e_tot,
        }
    } else {
        LinearScanElem::identity()
    };
    let (raw_sum, lam) = linear_reverse_suffix_scan_256(scan_scratch, lid, rev_elem, adj_e_out);
    let tile_summary = if valid_len > 0 {
        LinearScanElem {
            a: lp.alpha * raw_sum.a,
            b: lp.alpha * raw_sum.b,
        }
    } else {
        LinearScanElem::identity()
    };
    let _ = frame_idx;

    DsChannelAdjOut {
        summary: tile_summary,
        lam,
        e_prev,
        adj_u_dir,
        adj_p,
        adj_w_p,
        adj_b_dyn,
        adj_theta_lin: adj_g * vca.dg_dtheta,
        adj_c_knee: adj_g * vca.dg_dcknee,
        adj_l_scale: adj_g * vca.dg_dlscale,
        adj_slope: adj_g * vca.dg_dslope,
        adj_b_makeup: adj_g * vca.dg_dbmakeup,
        adj_drive,
        adj_g_even: if is_active { pb.adj_g_even } else { 0.0 },
        adj_wf_mix: if is_active { pb.adj_wf_mix } else { 0.0 },
        adj_lin_mix: if is_active { pb.adj_lin_mix } else { 0.0 },
        entry_r_adj,
        entry_d_adj,
    }
}
