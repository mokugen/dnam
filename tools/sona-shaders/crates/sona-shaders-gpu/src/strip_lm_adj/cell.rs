#![forbid(unsafe_code)]

//! LTV/LTI `TPT-SVF` (`L_0 + M_0`, `L_c + M_c`, `L_5`) forward recomputation and reverse suffix scan
//! helpers for `strip_lm_adj_256` inside `4,096 B` workgroup SRAM (`ADR-0030`,
//! `ref[train.pipeline.webgpu-scans-and-ozaki]`, `ref[arch.operators.differentiability]`).

use crate::abi::{
    LM_CKPT_VEC4_STRIDE, LM_PARAMS_VEC4_STRIDE, STRIP_LM_FLAG_EMIT_ORTHO_TAPS,
    STRIP_LM_FLAG_HAS_MOD_INPUTS, STRIP_LM_FLAG_MONO_4LANE, STRIP_LM_SCAN_FLOATS,
    STRIP_LM_STAGE_L0_MS_ENTRY, STRIP_LM_STAGE_L5_TERMINAL, StripLmUniforms, TILE_FRAMES,
    lm_param_slots,
};
use crate::strip_math::{
    LmParamsUnpacked, add_lane, backprop_highway_ms_entry, backprop_mix_m_stereo,
    build_tpt_adj_elem, eval_ltv_step_adjoint_from_coeffs, eval_ltv_step_coeffs, flush_vec4,
    flush_zero, get_lane, load_vec4, project_highway_ms_entry, set_lane, store_vec4,
};
use crate::strip_scans::{
    tpt_adjoint_reverse_suffix_256, tpt_const_m_forward_scan_256_lr,
    tpt_const_m_forward_scan_256_mono, tpt_ltv_forward_scan_256,
};
use dnam_kernels::{TptAdjointElem, TptScanElem, scalar_rcp_ge1_nr2_f32};
use spirv_std::glam::Vec4;

use super::{reduce_and_store_vec4, tile_boundary_slot};

/// Recomputes `(s1_prev_L, s2_prev_L, s1_prev_R, s2_prev_R, lp_L, bp_L, lp_R, bp_R)` for one tile.
#[allow(clippy::too_many_arguments)]
#[inline]
fn recompute_tile_states(
    lid: usize,
    valid_len: usize,
    is_active: bool,
    is_mono: bool,
    has_mod: bool,
    x_l: Vec4,
    x_r: Vec4,
    e_l: Vec4,
    e_r: Vec4,
    p_l: Vec4,
    p_r: Vec4,
    params: &LmParamsUnpacked,
    s1_l0: Vec4,
    s2_l0: Vec4,
    s1_r0: Vec4,
    s2_r0: Vec4,
    scan_scratch: &mut [f32; STRIP_LM_SCAN_FLOATS],
) -> (Vec4, Vec4, Vec4, Vec4, Vec4, Vec4, Vec4, Vec4) {
    let mut sp1_l = Vec4::ZERO;
    let mut sp2_l = Vec4::ZERO;
    let mut sp1_r = Vec4::ZERO;
    let mut sp2_r = Vec4::ZERO;
    let mut lp_l = Vec4::ZERO;
    let mut bp_l = Vec4::ZERO;
    let mut lp_r = Vec4::ZERO;
    let mut bp_r = Vec4::ZERO;

    let mut lane = 0_usize;
    while lane < 4 {
        let lp = params.ltv_lane(lane);
        let ul = if is_active { get_lane(x_l, lane) } else { 0.0 };
        let ur = if is_active && !is_mono {
            get_lane(x_r, lane)
        } else {
            0.0
        };
        if !has_mod || lp.is_lti() {
            let a1 = scalar_rcp_ge1_nr2_f32(1.0 + lp.g_base * (lp.g_base + lp.k_base));
            let a2 = lp.g_base * a1;
            let a3 = lp.g_base * a2;
            if is_mono {
                let (sp, _) = tpt_const_m_forward_scan_256_mono(
                    scan_scratch,
                    lid,
                    valid_len,
                    a1,
                    a2,
                    a3,
                    ul,
                    is_active,
                    [get_lane(s1_l0, lane), get_lane(s2_l0, lane)],
                );
                set_lane(&mut sp1_l, lane, sp[0]);
                set_lane(&mut sp2_l, lane, sp[1]);
                if is_active {
                    let v3 = ul - sp[1];
                    set_lane(&mut bp_l, lane, flush_zero(a1 * sp[0] + a2 * v3));
                    set_lane(&mut lp_l, lane, flush_zero(sp[1] + a2 * sp[0] + a3 * v3));
                }
            } else {
                let (spl, spr, _, _) = tpt_const_m_forward_scan_256_lr(
                    scan_scratch,
                    lid,
                    valid_len,
                    a1,
                    a2,
                    a3,
                    ul,
                    ur,
                    is_active,
                    [get_lane(s1_l0, lane), get_lane(s2_l0, lane)],
                    [get_lane(s1_r0, lane), get_lane(s2_r0, lane)],
                );
                set_lane(&mut sp1_l, lane, spl[0]);
                set_lane(&mut sp2_l, lane, spl[1]);
                set_lane(&mut sp1_r, lane, spr[0]);
                set_lane(&mut sp2_r, lane, spr[1]);
                if is_active {
                    let v3_l = ul - spl[1];
                    set_lane(&mut bp_l, lane, flush_zero(a1 * spl[0] + a2 * v3_l));
                    set_lane(
                        &mut lp_l,
                        lane,
                        flush_zero(spl[1] + a2 * spl[0] + a3 * v3_l),
                    );
                    let v3_r = ur - spr[1];
                    set_lane(&mut bp_r, lane, flush_zero(a1 * spr[0] + a2 * v3_r));
                    set_lane(
                        &mut lp_r,
                        lane,
                        flush_zero(spr[1] + a2 * spr[0] + a3 * v3_r),
                    );
                }
            }
        } else {
            let cl = eval_ltv_step_coeffs(&lp, get_lane(e_l, lane), get_lane(p_l, lane));
            let el = if is_active {
                TptScanElem::from_step(cl.a1, cl.a2, cl.a3, ul)
            } else {
                TptScanElem::identity()
            };
            let (spl, _) = tpt_ltv_forward_scan_256(
                scan_scratch,
                lid,
                valid_len,
                el,
                [get_lane(s1_l0, lane), get_lane(s2_l0, lane)],
            );
            set_lane(&mut sp1_l, lane, spl[0]);
            set_lane(&mut sp2_l, lane, spl[1]);
            if is_active {
                let v3_l = ul - spl[1];
                set_lane(&mut bp_l, lane, flush_zero(cl.a1 * spl[0] + cl.a2 * v3_l));
                set_lane(
                    &mut lp_l,
                    lane,
                    flush_zero(spl[1] + cl.a2 * spl[0] + cl.a3 * v3_l),
                );
            }
            if !is_mono {
                let cr = eval_ltv_step_coeffs(&lp, get_lane(e_r, lane), get_lane(p_r, lane));
                let er = if is_active {
                    TptScanElem::from_step(cr.a1, cr.a2, cr.a3, ur)
                } else {
                    TptScanElem::identity()
                };
                let (spr, _) = tpt_ltv_forward_scan_256(
                    scan_scratch,
                    lid,
                    valid_len,
                    er,
                    [get_lane(s1_r0, lane), get_lane(s2_r0, lane)],
                );
                set_lane(&mut sp1_r, lane, spr[0]);
                set_lane(&mut sp2_r, lane, spr[1]);
                if is_active {
                    let v3_r = ur - spr[1];
                    set_lane(&mut bp_r, lane, flush_zero(cr.a1 * spr[0] + cr.a2 * v3_r));
                    set_lane(
                        &mut lp_r,
                        lane,
                        flush_zero(spr[1] + cr.a2 * spr[0] + cr.a3 * v3_r),
                    );
                }
            }
        }
        lane += 1;
    }

    (sp1_l, sp2_l, sp1_r, sp2_r, lp_l, bp_l, lp_r, bp_r)
}

/// Pass 0 / Pass 2 for `L0_MS_ENTRY`, `CELL_LM`, and `L5_TERMINAL`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn run_ltv_lm_adj_tile(
    lid: usize,
    sg_lid: u32,
    tile_idx: usize,
    stem_idx: usize,
    ss_idx: usize,
    total_ss: usize,
    uniforms: &StripLmUniforms,
    params: &LmParamsUnpacked,
    inputs: &[Vec4],
    mod_inputs: &[Vec4],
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
    let emit_ortho = (uniforms.mode_flags & STRIP_LM_FLAG_EMIT_ORTHO_TAPS) != 0;
    let has_mod = (uniforms.mode_flags & STRIP_LM_FLAG_HAS_MOD_INPUTS) != 0;
    let stage = uniforms.stage_mode;
    let pass = uniforms.pass_mode;

    let ch_stride = if is_mono { 1_usize } else { 2_usize };
    let ortho_taps_stride = if is_mono { 2_usize } else { 4_usize };
    let l5_taps_stride = if is_mono { 3_usize } else { 6_usize };
    let mod_stride = if is_mono { 2_usize } else { 4_usize };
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
    let total_frames = total_ss * num_frames;

    let (hwy_v0, hwy_v1, x_l, x_r) = if !is_active {
        (Vec4::ZERO, Vec4::ZERO, Vec4::ZERO, Vec4::ZERO)
    } else if stage == STRIP_LM_STAGE_L0_MS_ENTRY {
        let hb = (stem_idx * num_frames + frame_idx) * ch_stride;
        let v0 = load_vec4(inputs, hb);
        let v1 = if is_mono {
            Vec4::ZERO
        } else {
            load_vec4(inputs, hb + 1)
        };
        let (xl, xr) = project_highway_ms_entry(v0, v1, params, is_mono);
        (v0, v1, xl, xr)
    } else {
        let ib = ss_frame * ch_stride;
        let xl = flush_vec4(load_vec4(inputs, ib));
        let xr = if is_mono {
            Vec4::ZERO
        } else {
            flush_vec4(load_vec4(inputs, ib + 1))
        };
        (Vec4::ZERO, Vec4::ZERO, xl, xr)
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

    let ckpt_base = (ss_idx * (num_tiles + 1) + tile_idx) * LM_CKPT_VEC4_STRIDE;
    let (sp1_l, sp2_l, sp1_r, sp2_r, lp_l, bp_l, lp_r, bp_r) = recompute_tile_states(
        lid,
        valid_len,
        is_active,
        is_mono,
        has_mod,
        x_l,
        x_r,
        e_l,
        e_r,
        p_l,
        p_r,
        params,
        load_vec4(tile_checkpoints, ckpt_base),
        load_vec4(tile_checkpoints, ckpt_base + 1),
        load_vec4(tile_checkpoints, ckpt_base + 2),
        load_vec4(tile_checkpoints, ckpt_base + 3),
        scan_scratch,
    );

    let mut adj_lp_l = Vec4::ZERO;
    let mut adj_bp_l = Vec4::ZERO;
    let mut adj_hp_l = Vec4::ZERO;
    let mut adj_lp_r = Vec4::ZERO;
    let mut adj_bp_r = Vec4::ZERO;
    let mut adj_hp_r = Vec4::ZERO;
    let mut adj_u_dir_l = Vec4::ZERO;
    let mut adj_u_dir_r = Vec4::ZERO;
    let mut d_c_lp = Vec4::ZERO;
    let mut d_c_bp = Vec4::ZERO;
    let mut d_c_u = Vec4::ZERO;
    let mut d_m_cols = [Vec4::ZERO; 4];
    let mut d_ms_couple = 0.0_f32;

    if is_active {
        if stage == STRIP_LM_STAGE_L5_TERMINAL {
            let ub = ss_frame * l5_taps_stride;
            adj_lp_l = load_vec4(upstream_adjs, ub);
            adj_bp_l = load_vec4(upstream_adjs, ub + 1);
            adj_hp_l = load_vec4(upstream_adjs, ub + 2);
            if !is_mono {
                adj_lp_r = load_vec4(upstream_adjs, ub + 3);
                adj_bp_r = load_vec4(upstream_adjs, ub + 4);
                adj_hp_r = load_vec4(upstream_adjs, ub + 5);
            }
        } else {
            let ub = ss_frame * ch_stride;
            let adj_ym_l = load_vec4(upstream_adjs, ub);
            let adj_ym_r = if is_mono {
                Vec4::ZERO
            } else {
                load_vec4(upstream_adjs, ub + 1)
            };
            let yl_l = flush_vec4(params.c_u * x_l + params.c_lp * lp_l + params.c_bp * bp_l);
            let yl_r = if is_mono {
                Vec4::ZERO
            } else {
                flush_vec4(params.c_u * x_r + params.c_lp * lp_r + params.c_bp * bp_r)
            };
            let (adj_yl_l, adj_yl_r, m_grads, ms_g) = backprop_mix_m_stereo(
                yl_l,
                yl_r,
                &params.m_cols,
                params.ms_couple,
                adj_ym_l,
                adj_ym_r,
                is_mono,
            );
            d_m_cols = m_grads;
            d_ms_couple = ms_g;

            d_c_lp = adj_yl_l * lp_l + adj_yl_r * lp_r;
            d_c_bp = adj_yl_l * bp_l + adj_yl_r * bp_r;
            d_c_u = adj_yl_l * x_l + adj_yl_r * x_r;
            adj_lp_l = adj_yl_l * params.c_lp;
            adj_bp_l = adj_yl_l * params.c_bp;
            adj_u_dir_l = adj_yl_l * params.c_u;
            if !is_mono {
                adj_lp_r = adj_yl_r * params.c_lp;
                adj_bp_r = adj_yl_r * params.c_bp;
                adj_u_dir_r = adj_yl_r * params.c_u;
            }
            if emit_ortho {
                let ob = total_frames * ch_stride + ss_frame * ortho_taps_stride;
                adj_lp_l += load_vec4(upstream_adjs, ob);
                adj_bp_l += load_vec4(upstream_adjs, ob + 1);
                if !is_mono {
                    adj_lp_r += load_vec4(upstream_adjs, ob + 2);
                    adj_bp_r += load_vec4(upstream_adjs, ob + 3);
                }
            }
        }
    }

    let mut d_g_base = Vec4::ZERO;
    let mut d_k_base = Vec4::ZERO;
    let mut d_w_g = Vec4::ZERO;
    let mut d_w_p = Vec4::ZERO;
    let mut d_w_k = Vec4::ZERO;
    let mut adj_x_l = adj_u_dir_l;
    let mut adj_x_r = adj_u_dir_r;
    let mut adj_e_l = Vec4::ZERO;
    let mut adj_e_r = Vec4::ZERO;
    let mut adj_p_l = Vec4::ZERO;
    let mut adj_p_r = Vec4::ZERO;

    let mut lane = 0_usize;
    while lane < 4 {
        let lp = params.ltv_lane(lane);
        let cl = eval_ltv_step_coeffs(
            &lp,
            if has_mod { get_lane(e_l, lane) } else { 0.0 },
            if has_mod { get_lane(p_l, lane) } else { 0.0 },
        );
        let elem_l = if is_active {
            build_tpt_adj_elem(
                cl.a1,
                cl.a2,
                cl.a3,
                cl.k,
                get_lane(adj_lp_l, lane),
                get_lane(adj_bp_l, lane),
                get_lane(adj_hp_l, lane),
            )
        } else {
            TptAdjointElem::identity()
        };
        let slot_l = tile_boundary_slot(total_ss, ss_idx, num_tiles, tile_idx, 0, lane);
        let adj_out_l = if pass == 0 {
            [0.0, 0.0]
        } else {
            let g4 = load_vec4(tile_adj_boundaries, slot_l + 1);
            [g4.z, g4.w]
        };
        let (sum_l, psi_l) = tpt_adjoint_reverse_suffix_256(scan_scratch, lid, elem_l, adj_out_l);
        if pass == 0 {
            if lid == 0 {
                store_vec4(
                    tile_adj_boundaries,
                    slot_l,
                    Vec4::new(sum_l.t00, sum_l.t01, sum_l.t10, sum_l.t11),
                );
                store_vec4(
                    tile_adj_boundaries,
                    slot_l + 1,
                    Vec4::new(sum_l.g0, sum_l.g1, 0.0, 0.0),
                );
            }
        } else if is_active {
            let gl = eval_ltv_step_adjoint_from_coeffs(
                get_lane(x_l, lane),
                get_lane(sp1_l, lane),
                get_lane(sp2_l, lane),
                &cl,
                &lp,
                get_lane(adj_lp_l, lane),
                get_lane(adj_bp_l, lane),
                get_lane(adj_hp_l, lane),
                psi_l,
                has_mod,
            );
            add_lane(&mut adj_x_l, lane, gl.adj_u);
            set_lane(&mut adj_e_l, lane, gl.adj_e_prev);
            set_lane(&mut adj_p_l, lane, gl.adj_p_carrier);
            add_lane(&mut d_g_base, lane, gl.adj_g_base);
            add_lane(&mut d_k_base, lane, gl.adj_k_base);
            add_lane(&mut d_w_g, lane, gl.adj_w_g);
            add_lane(&mut d_w_p, lane, gl.adj_w_p);
            add_lane(&mut d_w_k, lane, gl.adj_w_k);
        }

        if !is_mono {
            let cr = eval_ltv_step_coeffs(
                &lp,
                if has_mod { get_lane(e_r, lane) } else { 0.0 },
                if has_mod { get_lane(p_r, lane) } else { 0.0 },
            );
            let elem_r = if is_active {
                build_tpt_adj_elem(
                    cr.a1,
                    cr.a2,
                    cr.a3,
                    cr.k,
                    get_lane(adj_lp_r, lane),
                    get_lane(adj_bp_r, lane),
                    get_lane(adj_hp_r, lane),
                )
            } else {
                TptAdjointElem::identity()
            };
            let slot_r = tile_boundary_slot(total_ss, ss_idx, num_tiles, tile_idx, 1, lane);
            let adj_out_r = if pass == 0 {
                [0.0, 0.0]
            } else {
                let g4 = load_vec4(tile_adj_boundaries, slot_r + 1);
                [g4.z, g4.w]
            };
            let (sum_r, psi_r) =
                tpt_adjoint_reverse_suffix_256(scan_scratch, lid, elem_r, adj_out_r);
            if pass == 0 {
                if lid == 0 {
                    store_vec4(
                        tile_adj_boundaries,
                        slot_r,
                        Vec4::new(sum_r.t00, sum_r.t01, sum_r.t10, sum_r.t11),
                    );
                    store_vec4(
                        tile_adj_boundaries,
                        slot_r + 1,
                        Vec4::new(sum_r.g0, sum_r.g1, 0.0, 0.0),
                    );
                }
            } else if is_active {
                let gr = eval_ltv_step_adjoint_from_coeffs(
                    get_lane(x_r, lane),
                    get_lane(sp1_r, lane),
                    get_lane(sp2_r, lane),
                    &cr,
                    &lp,
                    get_lane(adj_lp_r, lane),
                    get_lane(adj_bp_r, lane),
                    get_lane(adj_hp_r, lane),
                    psi_r,
                    has_mod,
                );
                add_lane(&mut adj_x_r, lane, gr.adj_u);
                set_lane(&mut adj_e_r, lane, gr.adj_e_prev);
                set_lane(&mut adj_p_r, lane, gr.adj_p_carrier);
                add_lane(&mut d_g_base, lane, gr.adj_g_base);
                add_lane(&mut d_k_base, lane, gr.adj_k_base);
                add_lane(&mut d_w_g, lane, gr.adj_w_g);
                add_lane(&mut d_w_p, lane, gr.adj_w_p);
                add_lane(&mut d_w_k, lane, gr.adj_w_k);
            }
        }
        lane += 1;
    }

    if pass != 2 {
        return;
    }

    let mut d_w_in_mid = Vec4::ZERO;
    let mut d_w_in_side = Vec4::ZERO;
    let mut d_w_hwy_mid = Vec4::ZERO;
    let mut d_w_hwy_side = Vec4::ZERO;
    let mut d_w_vt_mid = Vec4::ZERO;
    let mut d_w_vt_side = Vec4::ZERO;
    if is_active {
        let db = ss_frame * ch_stride;
        if stage == STRIP_LM_STAGE_L0_MS_ENTRY {
            let ig = backprop_highway_ms_entry(hwy_v0, hwy_v1, params, adj_x_l, adj_x_r, is_mono);
            d_w_in_mid = ig.d_w_in_mid;
            d_w_in_side = ig.d_w_in_side;
            d_w_hwy_mid = ig.d_w_hwy_mid;
            d_w_hwy_side = ig.d_w_hwy_side;
            d_w_vt_mid = ig.d_w_vt_mid;
            d_w_vt_side = ig.d_w_vt_side;
            store_vec4(downstream_adjs, db, ig.adj_in_v0);
            if !is_mono {
                store_vec4(downstream_adjs, db + 1, ig.adj_in_v1);
            }
        } else {
            store_vec4(downstream_adjs, db, flush_vec4(adj_x_l));
            if !is_mono {
                store_vec4(downstream_adjs, db + 1, flush_vec4(adj_x_r));
            }
        }
        if has_mod {
            let mod_adj_base = total_frames * ch_stride + ss_frame * mod_stride;
            if is_mono {
                store_vec4(downstream_adjs, mod_adj_base, flush_vec4(adj_e_l));
                store_vec4(downstream_adjs, mod_adj_base + 1, flush_vec4(adj_p_l));
            } else {
                store_vec4(downstream_adjs, mod_adj_base, flush_vec4(adj_e_l));
                store_vec4(downstream_adjs, mod_adj_base + 1, flush_vec4(adj_e_r));
                store_vec4(downstream_adjs, mod_adj_base + 2, flush_vec4(adj_p_l));
                store_vec4(downstream_adjs, mod_adj_base + 3, flush_vec4(adj_p_r));
            }
        }
    }

    let gb = (ss_idx * num_tiles + tile_idx) * LM_PARAMS_VEC4_STRIDE;
    reduce_and_store_vec4(
        scan_scratch,
        lid,
        sg_lid,
        d_g_base,
        param_grads,
        gb + lm_param_slots::G_BASE,
    );
    reduce_and_store_vec4(
        scan_scratch,
        lid,
        sg_lid,
        d_k_base,
        param_grads,
        gb + lm_param_slots::K_BASE,
    );
    if has_mod {
        reduce_and_store_vec4(
            scan_scratch,
            lid,
            sg_lid,
            d_w_g,
            param_grads,
            gb + lm_param_slots::W_G,
        );
        reduce_and_store_vec4(
            scan_scratch,
            lid,
            sg_lid,
            d_w_p,
            param_grads,
            gb + lm_param_slots::W_P,
        );
        reduce_and_store_vec4(
            scan_scratch,
            lid,
            sg_lid,
            d_w_k,
            param_grads,
            gb + lm_param_slots::W_K,
        );
    }
    if stage != STRIP_LM_STAGE_L5_TERMINAL {
        reduce_and_store_vec4(
            scan_scratch,
            lid,
            sg_lid,
            d_c_lp,
            param_grads,
            gb + lm_param_slots::C_LP,
        );
        reduce_and_store_vec4(
            scan_scratch,
            lid,
            sg_lid,
            d_c_bp,
            param_grads,
            gb + lm_param_slots::C_BP,
        );
        reduce_and_store_vec4(
            scan_scratch,
            lid,
            sg_lid,
            d_c_u,
            param_grads,
            gb + lm_param_slots::C_U,
        );
        reduce_and_store_vec4(
            scan_scratch,
            lid,
            sg_lid,
            d_m_cols[0],
            param_grads,
            gb + lm_param_slots::M_COL0,
        );
        reduce_and_store_vec4(
            scan_scratch,
            lid,
            sg_lid,
            d_m_cols[1],
            param_grads,
            gb + lm_param_slots::M_COL1,
        );
        reduce_and_store_vec4(
            scan_scratch,
            lid,
            sg_lid,
            d_m_cols[2],
            param_grads,
            gb + lm_param_slots::M_COL2,
        );
        reduce_and_store_vec4(
            scan_scratch,
            lid,
            sg_lid,
            d_m_cols[3],
            param_grads,
            gb + lm_param_slots::M_COL3,
        );
        reduce_and_store_vec4(
            scan_scratch,
            lid,
            sg_lid,
            Vec4::new(d_ms_couple, 0.0, 0.0, 0.0),
            param_grads,
            gb + lm_param_slots::MS_COUPLE,
        );
    }
    if stage == STRIP_LM_STAGE_L0_MS_ENTRY {
        reduce_and_store_vec4(
            scan_scratch,
            lid,
            sg_lid,
            d_w_in_mid,
            param_grads,
            gb + lm_param_slots::W_IN_MID,
        );
        reduce_and_store_vec4(
            scan_scratch,
            lid,
            sg_lid,
            d_w_in_side,
            param_grads,
            gb + lm_param_slots::W_IN_SIDE,
        );
        reduce_and_store_vec4(
            scan_scratch,
            lid,
            sg_lid,
            d_w_hwy_mid,
            param_grads,
            gb + lm_param_slots::W_HWY_MID,
        );
        reduce_and_store_vec4(
            scan_scratch,
            lid,
            sg_lid,
            d_w_hwy_side,
            param_grads,
            gb + lm_param_slots::W_HWY_SIDE,
        );
        reduce_and_store_vec4(
            scan_scratch,
            lid,
            sg_lid,
            d_w_vt_mid,
            param_grads,
            gb + lm_param_slots::W_VT_MID,
        );
        reduce_and_store_vec4(
            scan_scratch,
            lid,
            sg_lid,
            d_w_vt_side,
            param_grads,
            gb + lm_param_slots::W_VT_SIDE,
        );
    }
}
