#![forbid(unsafe_code)]

//! AP-chained `L_modal` (`STRIP_LM_STAGE_L_MODAL_AP`) reverse-mode adjoint BPTT tile kernel
//! inside `4,096 B` workgroup SRAM (`ADR-0030`, `ref[dsp.op-m.kautz.tier-allocation]`,
//! `ref[arch.operators.differentiability]`).

use crate::abi::{
    LM_CKPT_VEC4_STRIDE, LM_EXIT_ADJ_VEC4_STRIDE, LM_PARAMS_VEC4_STRIDE,
    STRIP_LM_FLAG_MODAL_SINGLE_BIQUAD, STRIP_LM_FLAG_MONO_4LANE, STRIP_LM_MODAL_BIQUAD_SHIFT,
    STRIP_LM_SCAN_FLOATS, StripLmUniforms, TILE_FRAMES, lm_param_slots,
};
use crate::strip_math::{
    LmParamsUnpacked, build_tpt_adj_elem, clamp_f32_fallback, flush_zero, get_lane, load_vec4,
    set_lane, store_vec4,
};
use crate::strip_scans::{
    reduce_sum_f32_4_in_lm_scratch, tpt_adjoint_reverse_suffix_256,
    tpt_const_m_forward_scan_256_lr, tpt_const_m_forward_scan_256_mono,
};
use dnam_kernels::{
    L_MODAL_MAX_K, L_MODAL_MIN_K, MAX_LTV_TPT_G, MIN_TPT_G, TptAdjointElem, apply_tpt_adjoint,
    scalar_rcp_ge1_nr2_f32,
};
use spirv_std::glam::Vec4;

use super::{reduce_and_store_vec4, tile_boundary_slot};

/// Evaluates one AP-chained `L_modal` biquad backward step (`g, k, u_in`) from `psi = [adj_s1, adj_s2]`.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn eval_modal_biquad_grads(
    u: f32,
    s1_prev: f32,
    s2_prev: f32,
    g_raw: f32,
    k_raw: f32,
    a1: f32,
    a2: f32,
    a3: f32,
    adj_lp: f32,
    adj_bp_tot: f32,
    adj_u_ap: f32,
    psi: [f32; 2],
) -> (f32, f32, f32) {
    let g = clamp_f32_fallback(g_raw, MIN_TPT_G, MAX_LTV_TPT_G, MIN_TPT_G);
    let k = clamp_f32_fallback(k_raw, L_MODAL_MIN_K, L_MODAL_MAX_K, L_MODAL_MIN_K);
    let g_open = g_raw >= MIN_TPT_G && g_raw <= MAX_LTV_TPT_G;
    let k_open = k_raw >= L_MODAL_MIN_K && k_raw <= L_MODAL_MAX_K;

    let v3 = u - s2_prev;
    let v1 = a1 * s1_prev + a2 * v3;

    let adj_v1 = adj_bp_tot + 2.0 * psi[0];
    let adj_v2 = adj_lp + 2.0 * psi[1];
    let adj_v3 = a2 * adj_v1 + a3 * adj_v2;
    let adj_u_prev = adj_u_ap + adj_v3;

    let adj_a1 = s1_prev * adj_v1;
    let adj_a2 = v3 * adj_v1 + s1_prev * adj_v2;
    let adj_a3 = v3 * adj_v2;
    let adj_a2_tot = adj_a2 + g * adj_a3;
    let adj_a1_tot = adj_a1 + g * adj_a2_tot;
    let a1_sq = a1 * a1;
    let adj_g_eff = a2 * adj_a3 + a1 * adj_a2_tot - a1_sq * (2.0 * g + k) * adj_a1_tot;
    let adj_k_eff = -2.0 * v1 * adj_u_ap - a1_sq * g * adj_a1_tot;

    (
        adj_u_prev,
        if g_open { adj_g_eff } else { 0.0 },
        if k_open { adj_k_eff } else { 0.0 },
    )
}

/// Pass 0 / Pass 2 for `STRIP_LM_STAGE_L_MODAL_AP` (`4` chained biquads single-tile, or
/// single-biquad multi-tile BPTT when `STRIP_LM_FLAG_MODAL_SINGLE_BIQUAD` is set).
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn run_l_modal_adj_tile(
    lid: usize,
    sg_lid: u32,
    tile_idx: usize,
    ss_idx: usize,
    total_ss: usize,
    uniforms: &StripLmUniforms,
    params: &LmParamsUnpacked,
    inputs: &[Vec4],
    tile_checkpoints: &[Vec4],
    upstream_adjs: &[Vec4],
    downstream_adjs: &mut [Vec4],
    param_grads: &mut [Vec4],
    tile_adj_boundaries: &mut [Vec4],
    scan_scratch: &mut [f32; STRIP_LM_SCAN_FLOATS],
) {
    let num_frames = uniforms.num_frames as usize;
    let num_tiles = uniforms.num_tiles as usize;
    let is_mono = (uniforms.mode_flags & STRIP_LM_FLAG_MONO_4LANE) != 0;
    let single_bq = (uniforms.mode_flags & STRIP_LM_FLAG_MODAL_SINGLE_BIQUAD) != 0;
    let target_bq = ((uniforms.mode_flags >> STRIP_LM_MODAL_BIQUAD_SHIFT) & 3) as usize;
    let pass = uniforms.pass_mode;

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

    let ckpt_base = (ss_idx * (num_tiles + 1) + tile_idx) * LM_CKPT_VEC4_STRIDE;
    let s1_l0 = load_vec4(tile_checkpoints, ckpt_base);
    let s2_l0 = load_vec4(tile_checkpoints, ckpt_base + 1);
    let s1_r0 = load_vec4(tile_checkpoints, ckpt_base + 2);
    let s2_r0 = load_vec4(tile_checkpoints, ckpt_base + 3);

    let u_in = if is_active {
        load_vec4(inputs, ss_frame)
    } else {
        Vec4::ZERO
    };
    let mut u_l = if is_active { flush_zero(u_in.x) } else { 0.0 };
    let mut u_r = if is_active && !is_mono {
        flush_zero(u_in.y)
    } else {
        0.0
    };

    let mut u_chain_l = Vec4::ZERO;
    let mut u_chain_r = Vec4::ZERO;
    let mut sp1_l = Vec4::ZERO;
    let mut sp2_l = Vec4::ZERO;
    let mut sp1_r = Vec4::ZERO;
    let mut sp2_r = Vec4::ZERO;

    let fwd_end = if single_bq { target_bq + 1 } else { 4 };
    let mut j = 0_usize;
    while j < fwd_end {
        set_lane(&mut u_chain_l, j, u_l);
        set_lane(&mut u_chain_r, j, u_r);
        let g = clamp_f32_fallback(
            get_lane(params.g_base, j),
            MIN_TPT_G,
            MAX_LTV_TPT_G,
            MIN_TPT_G,
        );
        let k = clamp_f32_fallback(
            get_lane(params.k_base, j),
            L_MODAL_MIN_K,
            L_MODAL_MAX_K,
            L_MODAL_MIN_K,
        );
        let a1 = scalar_rcp_ge1_nr2_f32(1.0 + g * (g + k));
        let a2 = g * a1;
        let a3 = g * a2;
        let two_k = k + k;

        if is_mono {
            let init_l = [get_lane(s1_l0, j), get_lane(s2_l0, j)];
            let (sp, _) = tpt_const_m_forward_scan_256_mono(
                scan_scratch,
                lid,
                valid_len,
                a1,
                a2,
                a3,
                u_l,
                is_active,
                init_l,
            );
            set_lane(&mut sp1_l, j, sp[0]);
            set_lane(&mut sp2_l, j, sp[1]);
            if is_active {
                let v1 = a1 * sp[0] + a2 * (u_l - sp[1]);
                u_l = flush_zero(u_l - two_k * v1);
            }
        } else {
            let init_l = [get_lane(s1_l0, j), get_lane(s2_l0, j)];
            let init_r = [get_lane(s1_r0, j), get_lane(s2_r0, j)];
            let (spl, spr, _, _) = tpt_const_m_forward_scan_256_lr(
                scan_scratch,
                lid,
                valid_len,
                a1,
                a2,
                a3,
                u_l,
                u_r,
                is_active,
                init_l,
                init_r,
            );
            set_lane(&mut sp1_l, j, spl[0]);
            set_lane(&mut sp2_l, j, spl[1]);
            set_lane(&mut sp1_r, j, spr[0]);
            set_lane(&mut sp2_r, j, spr[1]);
            if is_active {
                let v1_l = a1 * spl[0] + a2 * (u_l - spl[1]);
                let v1_r = a1 * spr[0] + a2 * (u_r - spr[1]);
                u_l = flush_zero(u_l - two_k * v1_l);
                u_r = flush_zero(u_r - two_k * v1_r);
            }
        }
        j += 1;
    }

    let out_stride = if is_mono { 2_usize } else { 4_usize };
    let ap_adj_base = total_ss * num_frames * out_stride;

    let (adj_lp_l_v, adj_bp_l_v, adj_lp_r_v, adj_bp_r_v, adj_ap_v) = if is_active {
        let ob = ss_frame * out_stride;
        let lp_l = load_vec4(upstream_adjs, ob);
        let bp_l = load_vec4(upstream_adjs, ob + 1);
        let (lp_r, bp_r) = if is_mono {
            (Vec4::ZERO, Vec4::ZERO)
        } else {
            (
                load_vec4(upstream_adjs, ob + 2),
                load_vec4(upstream_adjs, ob + 3),
            )
        };
        let ap = load_vec4(upstream_adjs, ap_adj_base + ss_frame);
        (lp_l, bp_l, lp_r, bp_r, ap)
    } else {
        (Vec4::ZERO, Vec4::ZERO, Vec4::ZERO, Vec4::ZERO, Vec4::ZERO)
    };

    let mut adj_u_l = adj_ap_v.x;
    let mut adj_u_r = if is_mono { 0.0 } else { adj_ap_v.y };
    let mut d_g = Vec4::ZERO;
    let mut d_k = Vec4::ZERO;

    let hdr = ss_idx * LM_EXIT_ADJ_VEC4_STRIDE;
    let hdr_s1_l = load_vec4(tile_adj_boundaries, hdr);
    let hdr_s2_l = load_vec4(tile_adj_boundaries, hdr + 1);
    let hdr_s1_r = load_vec4(tile_adj_boundaries, hdr + 2);
    let hdr_s2_r = load_vec4(tile_adj_boundaries, hdr + 3);
    let mut out_entry_s1_l = Vec4::ZERO;
    let mut out_entry_s2_l = Vec4::ZERO;
    let mut out_entry_s1_r = Vec4::ZERO;
    let mut out_entry_s2_r = Vec4::ZERO;

    let bq_count = if single_bq { 1_usize } else { 4_usize };
    let mut rev = 0_usize;
    while rev < bq_count {
        let bq = if single_bq { target_bq } else { 3 - rev };
        let g_raw = get_lane(params.g_base, bq);
        let k_raw = get_lane(params.k_base, bq);
        let g = clamp_f32_fallback(g_raw, MIN_TPT_G, MAX_LTV_TPT_G, MIN_TPT_G);
        let k = clamp_f32_fallback(k_raw, L_MODAL_MIN_K, L_MODAL_MAX_K, L_MODAL_MIN_K);
        let a1 = scalar_rcp_ge1_nr2_f32(1.0 + g * (g + k));
        let a2 = g * a1;
        let a3 = g * a2;
        let two_k = k + k;

        let adj_lp_l = get_lane(adj_lp_l_v, bq);
        let adj_bp_l = get_lane(adj_bp_l_v, bq) - two_k * adj_u_l;
        let elem_l = if is_active {
            build_tpt_adj_elem(a1, a2, a3, k, adj_lp_l, adj_bp_l, 0.0)
        } else {
            TptAdjointElem::identity()
        };

        let adj_out_l = if pass == 0 {
            [0.0, 0.0]
        } else if single_bq {
            let slot = tile_boundary_slot(total_ss, ss_idx, num_tiles, tile_idx, 0, bq);
            let g4 = load_vec4(tile_adj_boundaries, slot + 1);
            [g4.z, g4.w]
        } else {
            [get_lane(hdr_s1_l, bq), get_lane(hdr_s2_l, bq)]
        };

        let (sum_l, psi_l) = tpt_adjoint_reverse_suffix_256(scan_scratch, lid, elem_l, adj_out_l);
        if pass == 0 {
            if lid == 0 {
                let slot = tile_boundary_slot(total_ss, ss_idx, num_tiles, tile_idx, 0, bq);
                store_vec4(
                    tile_adj_boundaries,
                    slot,
                    Vec4::new(sum_l.t00, sum_l.t01, sum_l.t10, sum_l.t11),
                );
                store_vec4(
                    tile_adj_boundaries,
                    slot + 1,
                    Vec4::new(sum_l.g0, sum_l.g1, 0.0, 0.0),
                );
            }
        } else {
            if !single_bq && lid == 0 {
                let ent = apply_tpt_adjoint(sum_l, adj_out_l);
                set_lane(&mut out_entry_s1_l, bq, flush_zero(ent[0]));
                set_lane(&mut out_entry_s2_l, bq, flush_zero(ent[1]));
            }
            if is_active {
                let (next_u, gl, kl) = eval_modal_biquad_grads(
                    get_lane(u_chain_l, bq),
                    get_lane(sp1_l, bq),
                    get_lane(sp2_l, bq),
                    g_raw,
                    k_raw,
                    a1,
                    a2,
                    a3,
                    adj_lp_l,
                    adj_bp_l,
                    adj_u_l,
                    psi_l,
                );
                adj_u_l = next_u;
                set_lane(&mut d_g, bq, get_lane(d_g, bq) + gl);
                set_lane(&mut d_k, bq, get_lane(d_k, bq) + kl);
            }
        }

        if !is_mono {
            let adj_lp_r = get_lane(adj_lp_r_v, bq);
            let adj_bp_r = get_lane(adj_bp_r_v, bq) - two_k * adj_u_r;
            let elem_r = if is_active {
                build_tpt_adj_elem(a1, a2, a3, k, adj_lp_r, adj_bp_r, 0.0)
            } else {
                TptAdjointElem::identity()
            };
            let adj_out_r = if pass == 0 {
                [0.0, 0.0]
            } else if single_bq {
                let slot = tile_boundary_slot(total_ss, ss_idx, num_tiles, tile_idx, 1, bq);
                let g4 = load_vec4(tile_adj_boundaries, slot + 1);
                [g4.z, g4.w]
            } else {
                [get_lane(hdr_s1_r, bq), get_lane(hdr_s2_r, bq)]
            };
            let (sum_r, psi_r) =
                tpt_adjoint_reverse_suffix_256(scan_scratch, lid, elem_r, adj_out_r);
            if pass == 0 {
                if lid == 0 {
                    let slot = tile_boundary_slot(total_ss, ss_idx, num_tiles, tile_idx, 1, bq);
                    store_vec4(
                        tile_adj_boundaries,
                        slot,
                        Vec4::new(sum_r.t00, sum_r.t01, sum_r.t10, sum_r.t11),
                    );
                    store_vec4(
                        tile_adj_boundaries,
                        slot + 1,
                        Vec4::new(sum_r.g0, sum_r.g1, 0.0, 0.0),
                    );
                }
            } else {
                if !single_bq && lid == 0 {
                    let ent = apply_tpt_adjoint(sum_r, adj_out_r);
                    set_lane(&mut out_entry_s1_r, bq, flush_zero(ent[0]));
                    set_lane(&mut out_entry_s2_r, bq, flush_zero(ent[1]));
                }
                if is_active {
                    let (next_u, gr, kr) = eval_modal_biquad_grads(
                        get_lane(u_chain_r, bq),
                        get_lane(sp1_r, bq),
                        get_lane(sp2_r, bq),
                        g_raw,
                        k_raw,
                        a1,
                        a2,
                        a3,
                        adj_lp_r,
                        adj_bp_r,
                        adj_u_r,
                        psi_r,
                    );
                    adj_u_r = next_u;
                    set_lane(&mut d_g, bq, get_lane(d_g, bq) + gr);
                    set_lane(&mut d_k, bq, get_lane(d_k, bq) + kr);
                }
            }
        }
        rev += 1;
    }

    if pass == 2 {
        if is_active {
            store_vec4(
                downstream_adjs,
                ss_frame,
                Vec4::new(flush_zero(adj_u_l), flush_zero(adj_u_r), 0.0, 0.0),
            );
        }
        if !single_bq && lid == 0 {
            store_vec4(tile_adj_boundaries, hdr + 4, out_entry_s1_l);
            store_vec4(tile_adj_boundaries, hdr + 5, out_entry_s2_l);
            if !is_mono {
                store_vec4(tile_adj_boundaries, hdr + 6, out_entry_s1_r);
                store_vec4(tile_adj_boundaries, hdr + 7, out_entry_s2_r);
            }
        }
        let grad_base = (ss_idx * num_tiles + tile_idx) * LM_PARAMS_VEC4_STRIDE;
        if single_bq {
            let s = reduce_sum_f32_4_in_lm_scratch(
                scan_scratch,
                lid,
                [get_lane(d_g, target_bq), get_lane(d_k, target_bq), 0.0, 0.0],
                sg_lid,
            );
            if lid == 0 {
                let mut cur_g = load_vec4(param_grads, grad_base + lm_param_slots::G_BASE);
                let mut cur_k = load_vec4(param_grads, grad_base + lm_param_slots::K_BASE);
                set_lane(&mut cur_g, target_bq, s[0]);
                set_lane(&mut cur_k, target_bq, s[1]);
                store_vec4(param_grads, grad_base + lm_param_slots::G_BASE, cur_g);
                store_vec4(param_grads, grad_base + lm_param_slots::K_BASE, cur_k);
            }
        } else {
            reduce_and_store_vec4(
                scan_scratch,
                lid,
                sg_lid,
                d_g,
                param_grads,
                grad_base + lm_param_slots::G_BASE,
            );
            reduce_and_store_vec4(
                scan_scratch,
                lid,
                sg_lid,
                d_k,
                param_grads,
                grad_base + lm_param_slots::K_BASE,
            );
        }
    }
}
