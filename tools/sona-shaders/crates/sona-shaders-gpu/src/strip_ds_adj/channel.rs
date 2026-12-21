#![forbid(unsafe_code)]

//! Single-channel recomputation (`2-step` `Quasi-ELK` + exact `Play-ADAA1` monoid scan),
//! cross-tile Atom `S` seam evaluation, and coupled `O(log2 N)` reverse suffix scans for
//! `strip_ds_adj_256` inside `3,136 B` workgroup SRAM (`ADR-0030`,
//! `ref[train.pipeline.webgpu-scans-and-ozaki]`, `ref[arch.operators.differentiability]`).

use crate::abi::{DS_CKPT_VEC4_STRIDE, STRIP_DS_HALO_FLOATS, STRIP_DS_SCAN_FLOATS, TILE_FRAMES};
use crate::reduce::wg_barrier;
use crate::strip_ds_math::{
    DsLaneParams, eval_asymmetric_paralru_step_gpu, eval_dyn_d_output_fwd, eval_play_r_eff_gpu,
    eval_shape_s_local_pullback, eval_shape_s_nonlin_fwd, eval_vca_val_and_derivs_gpu,
    finalize_shape_s_d_and_drive, smooth_full_wave_val_and_deriv, step_play_hyst_gpu,
};
use crate::strip_math::{clamp_f32_fallback, flush_zero, get_lane, load_vec4};
use crate::strip_scans::{
    PlayScanElem, TriAdjElem, linear_reverse_suffix_scan_256_dual,
    linear_reverse_suffix_scan_256_full, play_forward_scan_256, quasi_elk_paralru_forward_scan_256,
};
use dnam_kernels::{
    DYN_D_SAFETY_RAIL, LinearScanElem, MAX_ALG_R, MAX_DYN_D_CARRIER, SHAPE_S_SAFETY_RAIL,
    const_abs_f32, scrub_clamped_alg_endpoint_f32, soft_rect_quartic_f32,
};
use spirv_std::glam::Vec4;

/// Per-channel backward outputs returned from one `(lane, ch)` tile pass.
#[derive(Copy, Clone)]
pub(crate) struct DsChannelAdjOut {
    pub summary: TriAdjElem,
    pub lam: f32,
    pub e_prev: f32,
    pub phi_e: f32,
    pub dphi_e: f32,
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
    pub adj_hyst_rho: f32,
    pub adj_hyst_eta: f32,
    pub entry_r_adj: f32,
    pub entry_d_adj: f32,
}

/// Evaluates the 1-step cross-tile Atom `S` seam `(adj_r_eff_prev, adj_d_prev)` entering the last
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
    let play_prev = get_lane(load_vec4(tile_checkpoints, ckpt_next + 10 + ch), lane);

    let drive_e = lp.beta_signed * u_c + lp.beta_rect * r_link;
    let e_new = eval_asymmetric_paralru_step_gpu(e_prev, drive_e, lp.alpha, lp.delta_alpha);
    let d_new = eval_dyn_d_output_fwd(u_c, p_raw, e_new, lp);
    let d_c = clamp_f32_fallback(d_new, -SHAPE_S_SAFETY_RAIL, SHAPE_S_SAFETY_RAIL, 0.0);
    let r_new = scrub_clamped_alg_endpoint_f32(d_c * lp.drive);
    let r_eff_new = if lp.hyst_rho > 0.0 && lp.hyst_eta > 0.0 {
        let p_new = step_play_hyst_gpu(r_new, play_prev, lp.hyst_rho, lp.alpha_demag);
        eval_play_r_eff_gpu(r_new, p_new, lp.hyst_rho, lp.hyst_eta)
    } else {
        r_new
    };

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
        r_eff_new,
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

/// Runs forward recompute, Atom `S` + `Play-ADAA1` pullback (with exact cross-tile seams),
/// local `D` pullback, and exact coupled `O(log2 N)` reverse suffix scans for one `(lane, ch)`
/// inside `3,136 B` SRAM.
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
    play_init: f32,
    adj_e_out: f32,
    adj_p_out: f32,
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
    let drive_e = lp.beta_signed * u_c + lp.beta_rect * r_link;
    let hyst_active = lp.hyst_rho > 0.0 && lp.hyst_eta > 0.0;

    // 1. Recompute e[lid] and e_prev[lid] via 2-step Quasi-ELK (0-ULP linear when delta_alpha == 0).
    let (e_val, e_prev, _, _) = quasi_elk_paralru_forward_scan_256(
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

    // 2. Recompute d_val, r_curr, Play-ADAA1 state p_curr / p_prev, and r_eff_curr.
    let d_val = if is_active {
        eval_dyn_d_output_fwd(u_c, p_raw, e_val, lp)
    } else {
        0.0
    };
    let d_c = clamp_f32_fallback(d_val, -SHAPE_S_SAFETY_RAIL, SHAPE_S_SAFETY_RAIL, 0.0);
    let r_curr = scrub_clamped_alg_endpoint_f32(d_c * lp.drive);

    let (p_curr, p_prev, r_eff_raw, r_eff_curr) = if hyst_active {
        let pe = if is_active {
            PlayScanElem::from_step(lp.alpha_demag, r_curr, lp.hyst_rho)
        } else {
            PlayScanElem::identity()
        };
        let (pv, _, _, _) = play_forward_scan_256(scan_scratch, lid, valid_len, pe, play_init);
        scan_scratch[lid] = pv;
        if lid == 0 {
            halo[0] = flush_zero(play_init);
        }
        wg_barrier();
        let pp = if lid == 0 {
            halo[0]
        } else {
            scan_scratch[(lid - 1) & 255]
        };
        wg_barrier();
        let re_raw = lp.hyst_eta * (pv - r_curr) + r_curr;
        (pv, pp, re_raw, scrub_clamped_alg_endpoint_f32(re_raw))
    } else {
        (0.0, 0.0, r_curr, r_curr)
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
    let r_eff_prev = if lid == 0 {
        halo[1]
    } else {
        scan_scratch[TILE_FRAMES + ((lid - 1) & 255)]
    };
    wg_barrier();

    let nl_prev = if is_master4x {
        let nl_curr = if is_active {
            eval_shape_s_nonlin_fwd(r_eff_prev, r_eff_curr, lp)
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

    // 3. Local Atom S pullback and left-shift of (adj_r_eff_prev, adj_d_prev) with exact tile seam.
    let pb = if is_active {
        eval_shape_s_local_pullback(
            r_eff_prev,
            r_eff_curr,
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
        eval_shape_s_local_pullback(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, lp, 0.0, 0.0, 0.0, is_master4x)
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

    let (adj_r_eff_from_next, adj_d_from_next) = if is_active {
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

    let adj_r_eff_tot = if is_active {
        pb.adj_r_curr_loc + adj_r_eff_from_next
    } else {
        0.0
    };

    // 4. Reverse suffix scan through Play-ADAA1 hysteresis state `p[t]` when active.
    let (adj_r_tot, dr_dlam_p_out, adj_hyst_rho, adj_hyst_eta, a_pp, b_p) = if hyst_active {
        let r_eff_open = const_abs_f32(r_eff_raw) < MAX_ALG_R;
        let adj_re_in = if is_active && r_eff_open {
            adj_r_eff_tot
        } else {
            0.0
        };
        let adj_eta = adj_re_in * (p_curr - r_curr);
        let adj_p_loc = adj_re_in * lp.hyst_eta;
        let adj_r_dir = adj_re_in * (1.0 - lp.hyst_eta);

        let diff = r_curr - flush_zero(lp.alpha_demag * p_prev);
        let stuck = const_abs_f32(diff) < lp.hyst_rho;
        let j_p_cur = if is_active && stuck {
            lp.alpha_demag
        } else {
            0.0
        };
        let dp_dr = if is_active && !stuck { 1.0 } else { 0.0 };
        let dp_drho = if !is_active || stuck {
            0.0
        } else if diff > 0.0 {
            -1.0
        } else {
            1.0
        };

        scan_scratch[lid] = j_p_cur;
        wg_barrier();
        let j_p_next = if lid + 1 < valid_len {
            scan_scratch[lid + 1]
        } else {
            1.0
        };
        let j_p_0 = scan_scratch[0];
        wg_barrier();

        let rev_p = if is_active {
            LinearScanElem {
                a: j_p_next,
                b: adj_p_loc,
            }
        } else {
            LinearScanElem::identity()
        };
        let (raw_p_sum, cur_p, lam_p) =
            linear_reverse_suffix_scan_256_full(scan_scratch, lid, rev_p, adj_p_out);
        let tile_a_pp = if valid_len > 0 {
            j_p_0 * raw_p_sum.a
        } else {
            1.0
        };
        let tile_b_p = if valid_len > 0 {
            j_p_0 * raw_p_sum.b
        } else {
            0.0
        };
        (
            adj_r_dir + dp_dr * lam_p,
            dp_dr * cur_p.a,
            lam_p * dp_drho,
            adj_eta,
            tile_a_pp,
            tile_b_p,
        )
    } else {
        (adj_r_eff_tot, 0.0, 0.0, 0.0, 0.0, 0.0)
    };

    let (adj_d, adj_drive) = if is_active {
        finalize_shape_s_d_and_drive(
            d_val,
            lp.drive,
            adj_r_tot,
            pb.adj_d_curr_lin,
            adj_d_from_next,
        )
    } else {
        (0.0, 0.0)
    };
    let r_open = is_active
        && const_abs_f32(d_c * lp.drive) < MAX_ALG_R
        && const_abs_f32(d_val) < SHAPE_S_SAFETY_RAIL;
    let dd_dlam_p_out = if r_open {
        dr_dlam_p_out * lp.drive
    } else {
        0.0
    };

    // 5. Local Atom D output pullback (VCA + P->D AM + b_dyn * e) -> adj_e_tot and c_ep coupling.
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
    let c_ep = if hyst_active && is_active {
        dd_dlam_p_out * (lp.b_dyn + am * u_c * vca.dg_de)
    } else {
        0.0
    };

    // 6. Coupled O(log2 N) time-varying reverse-time suffix scan for lam_e[t] = dL / de[t].
    let (phi_e, dphi_e) = if is_active {
        soft_rect_quartic_f32(drive_e - e_prev)
    } else {
        (0.0, 0.0)
    };
    let j_e_cur = if is_active {
        lp.alpha - lp.delta_alpha * dphi_e
    } else {
        1.0
    };
    scan_scratch[lid] = j_e_cur;
    wg_barrier();
    let j_e_next = if lid + 1 < valid_len {
        scan_scratch[lid + 1]
    } else {
        1.0
    };
    let j_e_0 = scan_scratch[0];
    wg_barrier();

    let (a_in, b0_in, b1_in) = if is_active {
        (j_e_next, adj_e_tot, c_ep)
    } else {
        (1.0, 0.0, 0.0)
    };
    let (raw_a, raw_b0, raw_b1, lam) =
        linear_reverse_suffix_scan_256_dual(scan_scratch, lid, a_in, b0_in, b1_in, adj_e_out);

    let summary = if valid_len > 0 {
        TriAdjElem {
            a_ee: j_e_0 * raw_a,
            a_pp,
            a_ep: j_e_0 * raw_b1,
            b_e: j_e_0 * raw_b0,
            b_p,
        }
    } else {
        TriAdjElem::identity()
    };
    let _ = frame_idx;

    DsChannelAdjOut {
        summary,
        lam,
        e_prev,
        phi_e,
        dphi_e,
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
        adj_hyst_rho,
        adj_hyst_eta,
        entry_r_adj,
        entry_d_adj,
    }
}
