#![forbid(unsafe_code)]

//! Fused `SONA v5.0` Atom `D + S` `O(log2 N)` reverse-mode adjoint BPTT kernel (`strip_ds_adj_256`,
//! exact `3,136 B <= 4,096 B` workgroup SRAM, `<= 1,024`-tile `262,144`-subsample coupled
//! asymmetric `ParaLRU` + demagnetized `Play-ADAA1` adjoint; `ADR-0030`, `REQ-4.2`,
//! `ref[train.pipeline.webgpu-scans-and-ozaki]`, `ref[arch.operators.differentiability]`).

mod channel;
mod pass1;

use crate::abi::{
    DS_CKPT_VEC4_STRIDE, DS_EXIT_ADJ_VEC4_STRIDE, DS_PARAMS_VEC4_STRIDE, DS_TILE_ADJ_VEC4_STRIDE,
    STRIP_DS_FLAG_HAS_P_CARRIER, STRIP_DS_FLAG_MASTER_4X, STRIP_DS_FLAG_MONO_4LANE,
    STRIP_DS_HALO_FLOATS, STRIP_DS_SCAN_FLOATS, StripDsUniforms, TILE_FRAMES, ds_param_slots,
};
use crate::strip_ds_math::{DsParamsUnpacked, smooth_full_wave_val_and_deriv};
use crate::strip_math::{
    clamp_f32_fallback, flush_vec4, flush_zero, get_lane, load_vec4, set_lane, store_vec4,
};
use crate::strip_scans::reduce_sum_f32_2_in_ds_scratch;
use dnam_kernels::DYN_D_SAFETY_RAIL;
use spirv_std::glam::{UVec3, Vec4};

use channel::run_ds_channel_adj_tile;
use pass1::{ds_tile_base, run_ds_adj_pass1};

const _: () = assert!(STRIP_DS_SCAN_FLOATS == 768 && STRIP_DS_HALO_FLOATS == 16);
const _: () = assert!(DS_EXIT_ADJ_VEC4_STRIDE == 12 && DS_TILE_ADJ_VEC4_STRIDE == 10);

#[inline]
fn reduce_and_store_ds_vec4(
    scratch: &mut [f32; STRIP_DS_SCAN_FLOATS],
    lid: usize,
    sg_lid: u32,
    val: Vec4,
    param_grads: &mut [Vec4],
    dst_idx: usize,
) {
    let (sx, sy) = reduce_sum_f32_2_in_ds_scratch(scratch, lid, val.x, val.y, sg_lid);
    let (sz, sw) = reduce_sum_f32_2_in_ds_scratch(scratch, lid, val.z, val.w, sg_lid);
    if lid == 0 {
        store_vec4(param_grads, dst_idx, Vec4::new(sx, sy, sz, sw));
    }
}

/// Shared implementation of `strip_ds_adj_256` (`3,136 B <= 4,096 B` workgroup SRAM).
///
/// Dispatch:
/// - `pass_mode = 0`: `(num_tiles, num_strips, num_stems)`
/// - `pass_mode = 1`: `(1, num_strips, num_stems)` (`num_tiles <= 1,024`)
/// - `pass_mode = 2`: `(num_tiles, num_strips, num_stems)`
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn strip_ds_adj_256_impl(
    wg_id: UVec3,
    local_id: UVec3,
    sg_lid: u32,
    uniforms: &StripDsUniforms,
    inputs: &[Vec4],
    p_carrier: &[Vec4],
    cell_params: &[Vec4],
    tile_checkpoints: &[Vec4],
    upstream_adjs: &[Vec4],
    downstream_adjs: &mut [Vec4],
    param_grads: &mut [Vec4],
    tile_adj_boundaries: &mut [Vec4],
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
    let total_ss = num_stems * num_strips;
    let is_mono = (uniforms.mode_flags & STRIP_DS_FLAG_MONO_4LANE) != 0;
    let is_master4x = (uniforms.mode_flags & STRIP_DS_FLAG_MASTER_4X) != 0;
    let has_p = (uniforms.mode_flags & STRIP_DS_FLAG_HAS_P_CARRIER) != 0;
    let pass = uniforms.pass_mode;

    if pass == 1 {
        run_ds_adj_pass1(
            lid,
            ss_idx,
            total_ss,
            num_tiles,
            is_mono,
            tile_adj_boundaries,
            scan_scratch,
        );
        return;
    }

    let tile_idx = (uniforms.tile_start as usize) + (wg_id.x as usize);
    if tile_idx >= num_tiles {
        return;
    }

    let ch_stride = if is_mono { 1_usize } else { 2_usize };
    let total_frames = total_ss * num_frames;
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
    let ib = ss_frame * ch_stride;

    let params = DsParamsUnpacked::load(cell_params, ss_idx * DS_PARAMS_VEC4_STRIDE);

    let ckpt_base = (ss_idx * (num_tiles + 1) + tile_idx) * DS_CKPT_VEC4_STRIDE;
    let e_l0 = load_vec4(tile_checkpoints, ckpt_base);
    let e_r0 = load_vec4(tile_checkpoints, ckpt_base + 1);
    let r_l0 = load_vec4(tile_checkpoints, ckpt_base + 2);
    let r_r0 = load_vec4(tile_checkpoints, ckpt_base + 3);
    let d_l0 = load_vec4(tile_checkpoints, ckpt_base + 4);
    let d_r0 = load_vec4(tile_checkpoints, ckpt_base + 5);
    let nl_l0 = load_vec4(tile_checkpoints, ckpt_base + 6);
    let nl_r0 = load_vec4(tile_checkpoints, ckpt_base + 7);
    let d2_l0 = load_vec4(tile_checkpoints, ckpt_base + 8);
    let d2_r0 = load_vec4(tile_checkpoints, ckpt_base + 9);
    let pl_l0 = load_vec4(tile_checkpoints, ckpt_base + 10);
    let pl_r0 = load_vec4(tile_checkpoints, ckpt_base + 11);

    let hdr = ss_idx * DS_EXIT_ADJ_VEC4_STRIDE;
    let in_exit_r_l = load_vec4(tile_adj_boundaries, hdr + 2);
    let in_exit_r_r = load_vec4(tile_adj_boundaries, hdr + 3);
    let in_exit_d_l = load_vec4(tile_adj_boundaries, hdr + 4);
    let in_exit_d_r = load_vec4(tile_adj_boundaries, hdr + 5);

    let tb = ds_tile_base(total_ss, ss_idx, num_tiles, tile_idx);
    let resolved_e_l = if pass == 2 {
        load_vec4(tile_adj_boundaries, tb + 4)
    } else {
        Vec4::ZERO
    };
    let resolved_e_r = if pass == 2 && !is_mono {
        load_vec4(tile_adj_boundaries, tb + 5)
    } else {
        Vec4::ZERO
    };
    let resolved_p_l = if pass == 2 {
        load_vec4(tile_adj_boundaries, tb + 6)
    } else {
        Vec4::ZERO
    };
    let resolved_p_r = if pass == 2 && !is_mono {
        load_vec4(tile_adj_boundaries, tb + 7)
    } else {
        Vec4::ZERO
    };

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
    let adj_y_l_v = if is_active {
        load_vec4(upstream_adjs, ib)
    } else {
        Vec4::ZERO
    };
    let adj_y_r_v = if is_active && !is_mono {
        load_vec4(upstream_adjs, ib + 1)
    } else {
        Vec4::ZERO
    };
    let (adj_yn_l_v, adj_yn_r_v) = if is_active && is_master4x && frame_idx + 1 < num_frames {
        let ib2 = (ss_frame + 1) * ch_stride;
        (
            load_vec4(upstream_adjs, ib2),
            if is_mono {
                Vec4::ZERO
            } else {
                load_vec4(upstream_adjs, ib2 + 1)
            },
        )
    } else {
        (Vec4::ZERO, Vec4::ZERO)
    };
    let (adj_yn2_l_v, adj_yn2_r_v) = if is_active && is_master4x && frame_idx + 2 < num_frames {
        let ib3 = (ss_frame + 2) * ch_stride;
        (
            load_vec4(upstream_adjs, ib3),
            if is_mono {
                Vec4::ZERO
            } else {
                load_vec4(upstream_adjs, ib3 + 1)
            },
        )
    } else {
        (Vec4::ZERO, Vec4::ZERO)
    };
    let e_adj_off = total_frames * ch_stride;
    let adj_eloc_l_v = if is_active {
        load_vec4(upstream_adjs, e_adj_off + ib)
    } else {
        Vec4::ZERO
    };
    let adj_eloc_r_v = if is_active && !is_mono {
        load_vec4(upstream_adjs, e_adj_off + ib + 1)
    } else {
        Vec4::ZERO
    };

    let mut a_ee_l = Vec4::ZERO;
    let mut a_ee_r = Vec4::ZERO;
    let mut b_e_l = Vec4::ZERO;
    let mut b_e_r = Vec4::ZERO;
    let mut a_ep_l = Vec4::ZERO;
    let mut a_ep_r = Vec4::ZERO;
    let mut a_pp_l = Vec4::ZERO;
    let mut a_pp_r = Vec4::ZERO;
    let mut b_p_l = Vec4::ZERO;
    let mut b_p_r = Vec4::ZERO;
    let mut ent_r_l = Vec4::ZERO;
    let mut ent_r_r = Vec4::ZERO;
    let mut ent_d_l = Vec4::ZERO;
    let mut ent_d_r = Vec4::ZERO;

    let mut adj_u_l_v = Vec4::ZERO;
    let mut adj_u_r_v = Vec4::ZERO;
    let mut adj_p_l_v = Vec4::ZERO;
    let mut adj_p_r_v = Vec4::ZERO;

    let mut d_alpha = Vec4::ZERO;
    let mut d_delta_alpha = Vec4::ZERO;
    let mut d_beta_s = Vec4::ZERO;
    let mut d_beta_r = Vec4::ZERO;
    let mut d_link = Vec4::ZERO;
    let mut d_theta = Vec4::ZERO;
    let mut d_cknee = Vec4::ZERO;
    let mut d_lscale = Vec4::ZERO;
    let mut d_slope = Vec4::ZERO;
    let mut d_bmakeup = Vec4::ZERO;
    let mut d_wp = Vec4::ZERO;
    let mut d_bdyn = Vec4::ZERO;
    let mut d_drive = Vec4::ZERO;
    let mut d_geven = Vec4::ZERO;
    let mut d_wf = Vec4::ZERO;
    let mut d_lin = Vec4::ZERO;
    let mut d_hyst_rho = Vec4::ZERO;
    let mut d_hyst_eta = Vec4::ZERO;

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
        let (rl, drl_du) = smooth_full_wave_val_and_deriv(ul_c);
        let (rr, drr_du) = if is_mono {
            (0.0, 0.0)
        } else {
            smooth_full_wave_val_and_deriv(ur_c)
        };
        let r_mid = 0.5 * (rl + rr);
        let (r_link_l, r_link_r) = if is_mono {
            (rl, 0.0)
        } else if lp.stereo_link >= 1.0 {
            (r_mid, r_mid)
        } else {
            (
                rl + lp.stereo_link * (r_mid - rl),
                rr + lp.stereo_link * (r_mid - rr),
            )
        };

        let out_l = run_ds_channel_adj_tile(
            lid,
            valid_len,
            frame_idx,
            tile_frame0,
            num_frames,
            ss_idx,
            num_tiles,
            tile_idx,
            0,
            lane,
            is_active,
            is_mono,
            is_master4x,
            has_p,
            ul_c,
            r_link_l,
            get_lane(p_l_v, lane),
            get_lane(adj_y_l_v, lane),
            get_lane(adj_yn_l_v, lane),
            get_lane(adj_yn2_l_v, lane),
            get_lane(adj_eloc_l_v, lane),
            get_lane(e_l0, lane),
            get_lane(r_l0, lane),
            get_lane(d_l0, lane),
            get_lane(nl_l0, lane),
            get_lane(d2_l0, lane),
            get_lane(pl_l0, lane),
            get_lane(resolved_e_l, lane),
            get_lane(resolved_p_l, lane),
            get_lane(in_exit_r_l, lane),
            get_lane(in_exit_d_l, lane),
            &lp,
            inputs,
            p_carrier,
            tile_checkpoints,
            upstream_adjs,
            scan_scratch,
            halo,
        );
        set_lane(&mut a_ee_l, lane, out_l.summary.a_ee);
        set_lane(&mut b_e_l, lane, out_l.summary.b_e);
        set_lane(&mut a_ep_l, lane, out_l.summary.a_ep);
        set_lane(&mut a_pp_l, lane, out_l.summary.a_pp);
        set_lane(&mut b_p_l, lane, out_l.summary.b_p);
        set_lane(&mut ent_r_l, lane, out_l.entry_r_adj);
        set_lane(&mut ent_d_l, lane, out_l.entry_d_adj);

        let one_m_alpha = 1.0 - lp.alpha;
        if is_mono {
            if pass == 2 && is_active {
                let drive_l = lp.beta_signed * ul_c + lp.beta_rect * r_link_l;
                let adj_drive_l = out_l.lam * (one_m_alpha + lp.delta_alpha * out_l.dphi_e);
                let adj_rl = adj_drive_l * lp.beta_rect;
                set_lane(
                    &mut adj_u_l_v,
                    lane,
                    flush_zero(out_l.adj_u_dir + adj_drive_l * lp.beta_signed + adj_rl * drl_du),
                );
                set_lane(&mut adj_p_l_v, lane, flush_zero(out_l.adj_p));
                set_lane(&mut d_alpha, lane, out_l.lam * (out_l.e_prev - drive_l));
                set_lane(&mut d_delta_alpha, lane, out_l.lam * out_l.phi_e);
                set_lane(&mut d_beta_s, lane, adj_drive_l * ul_c);
                set_lane(&mut d_beta_r, lane, adj_drive_l * r_link_l);
                set_lane(&mut d_theta, lane, out_l.adj_theta_lin);
                set_lane(&mut d_cknee, lane, out_l.adj_c_knee);
                set_lane(&mut d_lscale, lane, out_l.adj_l_scale);
                set_lane(&mut d_slope, lane, out_l.adj_slope);
                set_lane(&mut d_bmakeup, lane, out_l.adj_b_makeup);
                set_lane(&mut d_wp, lane, out_l.adj_w_p);
                set_lane(&mut d_bdyn, lane, out_l.adj_b_dyn);
                set_lane(&mut d_drive, lane, out_l.adj_drive);
                set_lane(&mut d_geven, lane, out_l.adj_g_even);
                set_lane(&mut d_wf, lane, out_l.adj_wf_mix);
                set_lane(&mut d_lin, lane, out_l.adj_lin_mix);
                set_lane(&mut d_hyst_rho, lane, out_l.adj_hyst_rho);
                set_lane(&mut d_hyst_eta, lane, out_l.adj_hyst_eta);
            }
        } else {
            let out_r = run_ds_channel_adj_tile(
                lid,
                valid_len,
                frame_idx,
                tile_frame0,
                num_frames,
                ss_idx,
                num_tiles,
                tile_idx,
                1,
                lane,
                is_active,
                is_mono,
                is_master4x,
                has_p,
                ur_c,
                r_link_r,
                get_lane(p_r_v, lane),
                get_lane(adj_y_r_v, lane),
                get_lane(adj_yn_r_v, lane),
                get_lane(adj_yn2_r_v, lane),
                get_lane(adj_eloc_r_v, lane),
                get_lane(e_r0, lane),
                get_lane(r_r0, lane),
                get_lane(d_r0, lane),
                get_lane(nl_r0, lane),
                get_lane(d2_r0, lane),
                get_lane(pl_r0, lane),
                get_lane(resolved_e_r, lane),
                get_lane(resolved_p_r, lane),
                get_lane(in_exit_r_r, lane),
                get_lane(in_exit_d_r, lane),
                &lp,
                inputs,
                p_carrier,
                tile_checkpoints,
                upstream_adjs,
                scan_scratch,
                halo,
            );
            set_lane(&mut a_ee_r, lane, out_r.summary.a_ee);
            set_lane(&mut b_e_r, lane, out_r.summary.b_e);
            set_lane(&mut a_ep_r, lane, out_r.summary.a_ep);
            set_lane(&mut a_pp_r, lane, out_r.summary.a_pp);
            set_lane(&mut b_p_r, lane, out_r.summary.b_p);
            set_lane(&mut ent_r_r, lane, out_r.entry_r_adj);
            set_lane(&mut ent_d_r, lane, out_r.entry_d_adj);

            if pass == 2 && is_active {
                let drive_l = lp.beta_signed * ul_c + lp.beta_rect * r_link_l;
                let drive_r = lp.beta_signed * ur_c + lp.beta_rect * r_link_r;
                let adj_drive_l = out_l.lam * (one_m_alpha + lp.delta_alpha * out_l.dphi_e);
                let adj_drive_r = out_r.lam * (one_m_alpha + lp.delta_alpha * out_r.dphi_e);
                let adj_rlink_l = adj_drive_l * lp.beta_rect;
                let adj_rlink_r = adj_drive_r * lp.beta_rect;
                let half_link = 0.5 * lp.stereo_link;
                let diag_link = 1.0 - half_link;
                let adj_rl = diag_link * adj_rlink_l + half_link * adj_rlink_r;
                let adj_rr = half_link * adj_rlink_l + diag_link * adj_rlink_r;

                set_lane(
                    &mut adj_u_l_v,
                    lane,
                    flush_zero(out_l.adj_u_dir + adj_drive_l * lp.beta_signed + adj_rl * drl_du),
                );
                set_lane(
                    &mut adj_u_r_v,
                    lane,
                    flush_zero(out_r.adj_u_dir + adj_drive_r * lp.beta_signed + adj_rr * drr_du),
                );
                set_lane(&mut adj_p_l_v, lane, flush_zero(out_l.adj_p));
                set_lane(&mut adj_p_r_v, lane, flush_zero(out_r.adj_p));

                set_lane(
                    &mut d_alpha,
                    lane,
                    out_l.lam * (out_l.e_prev - drive_l) + out_r.lam * (out_r.e_prev - drive_r),
                );
                set_lane(
                    &mut d_delta_alpha,
                    lane,
                    out_l.lam * out_l.phi_e + out_r.lam * out_r.phi_e,
                );
                set_lane(&mut d_beta_s, lane, adj_drive_l * ul_c + adj_drive_r * ur_c);
                set_lane(
                    &mut d_beta_r,
                    lane,
                    adj_drive_l * r_link_l + adj_drive_r * r_link_r,
                );
                set_lane(
                    &mut d_link,
                    lane,
                    adj_rlink_l * (r_mid - rl) + adj_rlink_r * (r_mid - rr),
                );
                set_lane(
                    &mut d_theta,
                    lane,
                    out_l.adj_theta_lin + out_r.adj_theta_lin,
                );
                set_lane(&mut d_cknee, lane, out_l.adj_c_knee + out_r.adj_c_knee);
                set_lane(&mut d_lscale, lane, out_l.adj_l_scale + out_r.adj_l_scale);
                set_lane(&mut d_slope, lane, out_l.adj_slope + out_r.adj_slope);
                set_lane(
                    &mut d_bmakeup,
                    lane,
                    out_l.adj_b_makeup + out_r.adj_b_makeup,
                );
                set_lane(&mut d_wp, lane, out_l.adj_w_p + out_r.adj_w_p);
                set_lane(&mut d_bdyn, lane, out_l.adj_b_dyn + out_r.adj_b_dyn);
                set_lane(&mut d_drive, lane, out_l.adj_drive + out_r.adj_drive);
                set_lane(&mut d_geven, lane, out_l.adj_g_even + out_r.adj_g_even);
                set_lane(&mut d_wf, lane, out_l.adj_wf_mix + out_r.adj_wf_mix);
                set_lane(&mut d_lin, lane, out_l.adj_lin_mix + out_r.adj_lin_mix);
                set_lane(
                    &mut d_hyst_rho,
                    lane,
                    out_l.adj_hyst_rho + out_r.adj_hyst_rho,
                );
                set_lane(
                    &mut d_hyst_eta,
                    lane,
                    out_l.adj_hyst_eta + out_r.adj_hyst_eta,
                );
            }
        }
        lane += 1;
    }

    if pass == 0 {
        if lid == 0 {
            store_vec4(tile_adj_boundaries, tb, a_ee_l);
            store_vec4(tile_adj_boundaries, tb + 2, b_e_l);
            store_vec4(tile_adj_boundaries, tb + 4, a_ep_l);
            store_vec4(tile_adj_boundaries, tb + 6, a_pp_l);
            store_vec4(tile_adj_boundaries, tb + 8, b_p_l);
            if !is_mono {
                store_vec4(tile_adj_boundaries, tb + 1, a_ee_r);
                store_vec4(tile_adj_boundaries, tb + 3, b_e_r);
                store_vec4(tile_adj_boundaries, tb + 5, a_ep_r);
                store_vec4(tile_adj_boundaries, tb + 7, a_pp_r);
                store_vec4(tile_adj_boundaries, tb + 9, b_p_r);
            }
            if tile_idx == 0 {
                store_vec4(tile_adj_boundaries, hdr + 8, flush_vec4(ent_r_l));
                store_vec4(tile_adj_boundaries, hdr + 10, flush_vec4(ent_d_l));
                if !is_mono {
                    store_vec4(tile_adj_boundaries, hdr + 9, flush_vec4(ent_r_r));
                    store_vec4(tile_adj_boundaries, hdr + 11, flush_vec4(ent_d_r));
                }
            }
        }
        return;
    }

    if is_active {
        store_vec4(downstream_adjs, ib, adj_u_l_v);
        if !is_mono {
            store_vec4(downstream_adjs, ib + 1, adj_u_r_v);
        }
        if has_p {
            let p_off = total_frames * ch_stride;
            store_vec4(downstream_adjs, p_off + ib, adj_p_l_v);
            if !is_mono {
                store_vec4(downstream_adjs, p_off + ib + 1, adj_p_r_v);
            }
        }
    }

    let gb = (ss_idx * num_tiles + tile_idx) * DS_PARAMS_VEC4_STRIDE;
    reduce_and_store_ds_vec4(
        scan_scratch,
        lid,
        sg_lid,
        d_alpha,
        param_grads,
        gb + ds_param_slots::ALPHA,
    );
    reduce_and_store_ds_vec4(
        scan_scratch,
        lid,
        sg_lid,
        d_beta_s,
        param_grads,
        gb + ds_param_slots::BETA_SIGNED,
    );
    reduce_and_store_ds_vec4(
        scan_scratch,
        lid,
        sg_lid,
        d_beta_r,
        param_grads,
        gb + ds_param_slots::BETA_RECT,
    );
    reduce_and_store_ds_vec4(
        scan_scratch,
        lid,
        sg_lid,
        d_link,
        param_grads,
        gb + ds_param_slots::STEREO_LINK,
    );
    reduce_and_store_ds_vec4(
        scan_scratch,
        lid,
        sg_lid,
        d_theta,
        param_grads,
        gb + ds_param_slots::VCA_THETA_LIN,
    );
    reduce_and_store_ds_vec4(
        scan_scratch,
        lid,
        sg_lid,
        d_cknee,
        param_grads,
        gb + ds_param_slots::VCA_C_KNEE,
    );
    reduce_and_store_ds_vec4(
        scan_scratch,
        lid,
        sg_lid,
        d_lscale,
        param_grads,
        gb + ds_param_slots::VCA_L_SCALE,
    );
    reduce_and_store_ds_vec4(
        scan_scratch,
        lid,
        sg_lid,
        d_slope,
        param_grads,
        gb + ds_param_slots::VCA_SLOPE,
    );
    reduce_and_store_ds_vec4(
        scan_scratch,
        lid,
        sg_lid,
        d_bmakeup,
        param_grads,
        gb + ds_param_slots::VCA_B_MAKEUP,
    );
    if has_p {
        reduce_and_store_ds_vec4(
            scan_scratch,
            lid,
            sg_lid,
            d_wp,
            param_grads,
            gb + ds_param_slots::W_P,
        );
    }
    reduce_and_store_ds_vec4(
        scan_scratch,
        lid,
        sg_lid,
        d_bdyn,
        param_grads,
        gb + ds_param_slots::B_DYN,
    );
    reduce_and_store_ds_vec4(
        scan_scratch,
        lid,
        sg_lid,
        d_drive,
        param_grads,
        gb + ds_param_slots::S_DRIVE,
    );
    reduce_and_store_ds_vec4(
        scan_scratch,
        lid,
        sg_lid,
        d_geven,
        param_grads,
        gb + ds_param_slots::S_G_EVEN,
    );
    reduce_and_store_ds_vec4(
        scan_scratch,
        lid,
        sg_lid,
        d_wf,
        param_grads,
        gb + ds_param_slots::S_WF_MIX,
    );
    reduce_and_store_ds_vec4(
        scan_scratch,
        lid,
        sg_lid,
        d_lin,
        param_grads,
        gb + ds_param_slots::S_LIN_MIX,
    );
    reduce_and_store_ds_vec4(
        scan_scratch,
        lid,
        sg_lid,
        d_delta_alpha,
        param_grads,
        gb + ds_param_slots::DELTA_ALPHA,
    );
    reduce_and_store_ds_vec4(
        scan_scratch,
        lid,
        sg_lid,
        d_hyst_rho,
        param_grads,
        gb + ds_param_slots::S_HYST_RHO,
    );
    reduce_and_store_ds_vec4(
        scan_scratch,
        lid,
        sg_lid,
        d_hyst_eta,
        param_grads,
        gb + ds_param_slots::S_HYST_ETA,
    );
}
