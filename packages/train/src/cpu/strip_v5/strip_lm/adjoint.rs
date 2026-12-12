//! Reverse-mode 3-pass adjoint CPU reference for `strip_lm_adj_256` (`ADR-0030`,
//! `ref[train.pipeline.webgpu-scans-and-ozaki]`).

use dnam_kernels::{
    L_MODAL_MAX_K, L_MODAL_MIN_K, MAX_LTV_TPT_G, MIN_TPT_G, scalar_rcp_ge1_nr2_f32,
};

use super::{
    LmParams, backprop_mix_m_stereo, eval_ltv_coeffs, eval_ltv_step_adjoint, project_ms_entry,
};
use crate::cpu::strip_v5::{
    clamp_f32_fallback, flush_vec4, flush_zero, load_v4, v4_add, v4_add_assign, v4_dot, v4_mul,
    v4_scale, v4_sub,
};
use crate::error::TrainError;
use crate::gpu::abi::{
    LM_CKPT_VEC4_STRIDE, LM_PARAMS_VEC4_STRIDE, STRIP_LM_FLAG_EMIT_ORTHO_TAPS,
    STRIP_LM_FLAG_HAS_MOD_INPUTS, STRIP_LM_FLAG_MODAL_SINGLE_BIQUAD, STRIP_LM_FLAG_MONO_4LANE,
    STRIP_LM_MODAL_BIQUAD_SHIFT, STRIP_LM_STAGE_L_MODAL_AP, STRIP_LM_STAGE_L0_MS_ENTRY,
    STRIP_LM_STAGE_L4_TERMINAL, TILE_FRAMES, lm_param_slots,
};
use crate::runner::types::{StripLmAdjInput, StripLmAdjOutput};

#[allow(clippy::too_many_arguments)]
fn eval_modal_biquad_adj(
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
) -> ([f32; 2], f32, f32, f32) {
    let g = clamp_f32_fallback(g_raw, MIN_TPT_G, MAX_LTV_TPT_G, MIN_TPT_G);
    let k = clamp_f32_fallback(k_raw, L_MODAL_MIN_K, L_MODAL_MAX_K, L_MODAL_MIN_K);
    let g_open = (MIN_TPT_G..=MAX_LTV_TPT_G).contains(&g_raw);
    let k_open = (L_MODAL_MIN_K..=L_MODAL_MAX_K).contains(&k_raw);

    let v3 = u - s2_prev;
    let v1 = a1 * s1_prev + a2 * v3;
    let adj_v1 = adj_bp_tot + 2.0 * psi[0];
    let adj_v2 = adj_lp + 2.0 * psi[1];
    let adj_v3 = a2 * adj_v1 + a3 * adj_v2;
    let adj_u_prev = adj_u_ap + adj_v3;
    let adj_s1_prev = a1 * adj_v1 + a2 * adj_v2 - psi[0];
    let adj_s2_prev = adj_v2 - adj_v3 - psi[1];

    let adj_a1 = s1_prev * adj_v1;
    let adj_a2 = v3 * adj_v1 + s1_prev * adj_v2;
    let adj_a3 = v3 * adj_v2;
    let adj_a2_tot = adj_a2 + g * adj_a3;
    let adj_a1_tot = adj_a1 + g * adj_a2_tot;
    let a1_sq = a1 * a1;
    let adj_g_eff = a2 * adj_a3 + a1 * adj_a2_tot - a1_sq * (2.0 * g + k) * adj_a1_tot;
    let adj_k_eff = -2.0 * v1 * adj_u_ap - a1_sq * g * adj_a1_tot;
    (
        [adj_s1_prev, adj_s2_prev],
        adj_u_prev,
        if g_open { adj_g_eff } else { 0.0 },
        if k_open { adj_k_eff } else { 0.0 },
    )
}

#[allow(clippy::too_many_arguments)]
fn run_l_modal_adj_ss(
    input: &StripLmAdjInput<'_>,
    params: &LmParams,
    ss_idx: usize,
    total_frames: usize,
    num_frames: usize,
    num_tiles: usize,
    is_mono: bool,
    single_bq: bool,
    target_bq: usize,
    psi: &mut [[f32; 4]; 4],
    downstream_adjs: &mut [[f32; 4]],
    param_grads: &mut [[f32; 4]],
) {
    let out_stride = if is_mono { 2 } else { 4 };
    let ap_adj_base = total_frames * out_stride;
    let fwd_end = if single_bq { target_bq + 1 } else { 4 };
    let bq_range: Vec<usize> = if single_bq {
        vec![target_bq]
    } else {
        vec![3, 2, 1, 0]
    };

    for tile_idx in (0..num_tiles).rev() {
        let f0 = tile_idx * TILE_FRAMES;
        let f1 = (f0 + TILE_FRAMES).min(num_frames);
        let len = f1 - f0;
        let ckpt_base = (ss_idx * (num_tiles + 1) + tile_idx) * LM_CKPT_VEC4_STRIDE;
        let mut s1_l = load_v4(input.tile_checkpoints, ckpt_base);
        let mut s2_l = load_v4(input.tile_checkpoints, ckpt_base + 1);
        let mut s1_r = load_v4(input.tile_checkpoints, ckpt_base + 2);
        let mut s2_r = load_v4(input.tile_checkpoints, ckpt_base + 3);

        let mut u_chain_l = vec![[0.0_f32; 4]; len];
        let mut u_chain_r = vec![[0.0_f32; 4]; len];
        let mut sp1_l = vec![[0.0_f32; 4]; len];
        let mut sp2_l = vec![[0.0_f32; 4]; len];
        let mut sp1_r = vec![[0.0_f32; 4]; len];
        let mut sp2_r = vec![[0.0_f32; 4]; len];

        for (loc, frame_idx) in (f0..f1).enumerate() {
            let ss_frame = ss_idx * num_frames + frame_idx;
            let up = load_v4(input.inputs, ss_frame);
            let mut ul = flush_zero(up[0]);
            let mut ur = if is_mono { 0.0 } else { flush_zero(up[1]) };
            for j in 0..fwd_end {
                u_chain_l[loc][j] = ul;
                u_chain_r[loc][j] = ur;
                sp1_l[loc][j] = s1_l[j];
                sp2_l[loc][j] = s2_l[j];
                sp1_r[loc][j] = s1_r[j];
                sp2_r[loc][j] = s2_r[j];
                let g = clamp_f32_fallback(params.g_base[j], MIN_TPT_G, MAX_LTV_TPT_G, MIN_TPT_G);
                let k = clamp_f32_fallback(
                    params.k_base[j],
                    L_MODAL_MIN_K,
                    L_MODAL_MAX_K,
                    L_MODAL_MIN_K,
                );
                let a1 = scalar_rcp_ge1_nr2_f32(1.0 + g * (g + k));
                let a2 = g * a1;
                let a3 = g * a2;
                let v1_l = a1 * s1_l[j] + a2 * (ul - s2_l[j]);
                let v2_l = s2_l[j] + a2 * s1_l[j] + a3 * (ul - s2_l[j]);
                s1_l[j] = flush_zero(2.0 * v1_l - s1_l[j]);
                s2_l[j] = flush_zero(2.0 * v2_l - s2_l[j]);
                ul = flush_zero(ul - (k + k) * v1_l);
                if !is_mono {
                    let v1_r = a1 * s1_r[j] + a2 * (ur - s2_r[j]);
                    let v2_r = s2_r[j] + a2 * s1_r[j] + a3 * (ur - s2_r[j]);
                    s1_r[j] = flush_zero(2.0 * v1_r - s1_r[j]);
                    s2_r[j] = flush_zero(2.0 * v2_r - s2_r[j]);
                    ur = flush_zero(ur - (k + k) * v1_r);
                }
            }
        }

        let mut adj_u_l = vec![0.0_f32; len];
        let mut adj_u_r = vec![0.0_f32; len];
        for (loc, frame_idx) in (f0..f1).enumerate() {
            let ss_frame = ss_idx * num_frames + frame_idx;
            let ap = load_v4(input.upstream_adjs, ap_adj_base + ss_frame);
            adj_u_l[loc] = ap[0];
            adj_u_r[loc] = if is_mono { 0.0 } else { ap[1] };
        }

        let mut tile_dg = [0.0_f32; 4];
        let mut tile_dk = [0.0_f32; 4];
        for &bq in &bq_range {
            let g_raw = params.g_base[bq];
            let k_raw = params.k_base[bq];
            let g = clamp_f32_fallback(g_raw, MIN_TPT_G, MAX_LTV_TPT_G, MIN_TPT_G);
            let k = clamp_f32_fallback(k_raw, L_MODAL_MIN_K, L_MODAL_MAX_K, L_MODAL_MIN_K);
            let a1 = scalar_rcp_ge1_nr2_f32(1.0 + g * (g + k));
            let a2 = g * a1;
            let a3 = g * a2;
            let two_k = k + k;
            let mut pl = [psi[0][bq], psi[1][bq]];
            let mut pr = [psi[2][bq], psi[3][bq]];
            for loc in (0..len).rev() {
                let ss_frame = ss_idx * num_frames + f0 + loc;
                let ob = ss_frame * out_stride;
                let lp_l_adj = load_v4(input.upstream_adjs, ob)[bq];
                let bp_l_adj = load_v4(input.upstream_adjs, ob + 1)[bq] - two_k * adj_u_l[loc];
                let (npl, next_ul, dgl, dkl) = eval_modal_biquad_adj(
                    u_chain_l[loc][bq],
                    sp1_l[loc][bq],
                    sp2_l[loc][bq],
                    g_raw,
                    k_raw,
                    a1,
                    a2,
                    a3,
                    lp_l_adj,
                    bp_l_adj,
                    adj_u_l[loc],
                    pl,
                );
                pl = npl;
                adj_u_l[loc] = next_ul;
                tile_dg[bq] += dgl;
                tile_dk[bq] += dkl;
                if !is_mono {
                    let lp_r_adj = load_v4(input.upstream_adjs, ob + 2)[bq];
                    let bp_r_adj = load_v4(input.upstream_adjs, ob + 3)[bq] - two_k * adj_u_r[loc];
                    let (npr, next_ur, dgr, dkr) = eval_modal_biquad_adj(
                        u_chain_r[loc][bq],
                        sp1_r[loc][bq],
                        sp2_r[loc][bq],
                        g_raw,
                        k_raw,
                        a1,
                        a2,
                        a3,
                        lp_r_adj,
                        bp_r_adj,
                        adj_u_r[loc],
                        pr,
                    );
                    pr = npr;
                    adj_u_r[loc] = next_ur;
                    tile_dg[bq] += dgr;
                    tile_dk[bq] += dkr;
                }
            }
            psi[0][bq] = flush_zero(pl[0]);
            psi[1][bq] = flush_zero(pl[1]);
            psi[2][bq] = flush_zero(pr[0]);
            psi[3][bq] = flush_zero(pr[1]);
        }

        for (loc, frame_idx) in (f0..f1).enumerate() {
            let ss_frame = ss_idx * num_frames + frame_idx;
            downstream_adjs[ss_frame] =
                [flush_zero(adj_u_l[loc]), flush_zero(adj_u_r[loc]), 0.0, 0.0];
        }
        let gb = (ss_idx * num_tiles + tile_idx) * LM_PARAMS_VEC4_STRIDE;
        param_grads[gb + lm_param_slots::G_BASE] = flush_vec4(tile_dg);
        param_grads[gb + lm_param_slots::K_BASE] = flush_vec4(tile_dk);
    }
}

/// Evaluates 3-pass `strip_lm_adj_256` deterministically on CPU matching the WGSL kernel.
pub fn run_strip_lm_adj_cpu(input: &StripLmAdjInput<'_>) -> Result<StripLmAdjOutput, TrainError> {
    let u = &input.uniforms;
    let num_frames = u.num_frames as usize;
    let num_strips = u.num_strips as usize;
    let num_stems = u.num_stems as usize;
    let num_tiles = (u.num_tiles as usize).max(num_frames.div_ceil(TILE_FRAMES));
    if num_frames == 0 || num_strips == 0 || num_stems == 0 || num_tiles > TILE_FRAMES {
        return Err(TrainError::InvalidDimensions {
            context: "strip_lm_adj_256",
            expected: TILE_FRAMES,
            actual: num_tiles,
        });
    }
    let stage = u.stage_mode;
    let is_mono = (u.mode_flags & STRIP_LM_FLAG_MONO_4LANE) != 0;
    let emit_ortho = (u.mode_flags & STRIP_LM_FLAG_EMIT_ORTHO_TAPS) != 0;
    let has_mod = (u.mode_flags & STRIP_LM_FLAG_HAS_MOD_INPUTS) != 0;
    let single_bq = (u.mode_flags & STRIP_LM_FLAG_MODAL_SINGLE_BIQUAD) != 0;
    let target_bq = ((u.mode_flags >> STRIP_LM_MODAL_BIQUAD_SHIFT) & 3) as usize;
    if stage == STRIP_LM_STAGE_L_MODAL_AP && !single_bq && num_tiles > 1 {
        return Err(TrainError::InvalidDimensions {
            context: "strip_lm_adj_256(l_modal_multi_tile_requires_single_biquad)",
            expected: 1,
            actual: num_tiles,
        });
    }

    let total_ss = num_stems * num_strips;
    let ch_stride = if is_mono { 1_usize } else { 2_usize };
    let taps_stride = if is_mono { 3_usize } else { 6_usize };
    let mod_stride = if is_mono { 2_usize } else { 4_usize };
    let total_frames = total_ss * num_frames;
    let in_section_stride = match stage {
        STRIP_LM_STAGE_L0_MS_ENTRY | STRIP_LM_STAGE_L_MODAL_AP => 1,
        _ => ch_stride,
    };
    let down_len = total_frames * in_section_stride
        + if has_mod && stage != STRIP_LM_STAGE_L_MODAL_AP {
            total_frames * mod_stride
        } else {
            0
        };
    let mut downstream_adjs = vec![[0.0_f32; 4]; down_len];
    let mut param_grads = vec![[0.0_f32; 4]; total_ss * num_tiles * LM_PARAMS_VEC4_STRIDE];
    let mut entry_state_adjs = vec![[0.0_f32; 4]; total_ss * 4];

    for stem_idx in 0..num_stems {
        for strip_idx in 0..num_strips {
            let ss_idx = stem_idx * num_strips + strip_idx;
            let params = LmParams::load(input.stage_params, ss_idx * LM_PARAMS_VEC4_STRIDE);
            let mut psi = [[0.0_f32; 4]; 4];
            if let Some(exit) = input.exit_state_adjs {
                let eb = ss_idx * 4;
                psi[0] = load_v4(exit, eb);
                psi[1] = load_v4(exit, eb + 1);
                if !is_mono {
                    psi[2] = load_v4(exit, eb + 2);
                    psi[3] = load_v4(exit, eb + 3);
                }
            }

            if stage == STRIP_LM_STAGE_L_MODAL_AP {
                run_l_modal_adj_ss(
                    input,
                    &params,
                    ss_idx,
                    total_frames,
                    num_frames,
                    num_tiles,
                    is_mono,
                    single_bq,
                    target_bq,
                    &mut psi,
                    &mut downstream_adjs,
                    &mut param_grads,
                );
                entry_state_adjs[ss_idx * 4..ss_idx * 4 + 4].copy_from_slice(&psi);
                continue;
            }

            for tile_idx in (0..num_tiles).rev() {
                let f0 = tile_idx * TILE_FRAMES;
                let f1 = (f0 + TILE_FRAMES).min(num_frames);
                let len = f1 - f0;
                let ckpt_base = (ss_idx * (num_tiles + 1) + tile_idx) * LM_CKPT_VEC4_STRIDE;
                let mut s1_l = load_v4(input.tile_checkpoints, ckpt_base);
                let mut s2_l = load_v4(input.tile_checkpoints, ckpt_base + 1);
                let mut s1_r = load_v4(input.tile_checkpoints, ckpt_base + 2);
                let mut s2_r = load_v4(input.tile_checkpoints, ckpt_base + 3);

                let mut x_l_arr = vec![[0.0_f32; 4]; len];
                let mut x_r_arr = vec![[0.0_f32; 4]; len];
                let mut u_raw_arr = vec![[0.0_f32; 2]; len];
                let mut sp1_l_arr = vec![[0.0_f32; 4]; len];
                let mut sp2_l_arr = vec![[0.0_f32; 4]; len];
                let mut sp1_r_arr = vec![[0.0_f32; 4]; len];
                let mut sp2_r_arr = vec![[0.0_f32; 4]; len];
                let mut lp_l_arr = vec![[0.0_f32; 4]; len];
                let mut bp_l_arr = vec![[0.0_f32; 4]; len];
                let mut lp_r_arr = vec![[0.0_f32; 4]; len];
                let mut bp_r_arr = vec![[0.0_f32; 4]; len];

                for (loc, frame_idx) in (f0..f1).enumerate() {
                    let ss_frame = ss_idx * num_frames + frame_idx;
                    let (ul, ur, xl, xr) = if stage == STRIP_LM_STAGE_L0_MS_ENTRY {
                        let up = load_v4(input.inputs, stem_idx * num_frames + frame_idx);
                        let ul0 = flush_zero(up[0]);
                        let ur0 = if is_mono { 0.0 } else { flush_zero(up[1]) };
                        let (xl0, xr0) =
                            project_ms_entry(ul0, ur0, params.w_in_mid, params.w_in_side, is_mono);
                        (ul0, ur0, xl0, xr0)
                    } else {
                        let ib = ss_frame * ch_stride;
                        (
                            0.0,
                            0.0,
                            flush_vec4(load_v4(input.inputs, ib)),
                            if is_mono {
                                [0.0; 4]
                            } else {
                                flush_vec4(load_v4(input.inputs, ib + 1))
                            },
                        )
                    };
                    u_raw_arr[loc] = [ul, ur];
                    x_l_arr[loc] = xl;
                    x_r_arr[loc] = xr;
                    sp1_l_arr[loc] = s1_l;
                    sp2_l_arr[loc] = s2_l;
                    sp1_r_arr[loc] = s1_r;
                    sp2_r_arr[loc] = s2_r;
                    let (el, er, pl, pr) =
                        load_mod_quad(input.mod_inputs, ss_frame, mod_stride, has_mod, is_mono);
                    for lane in 0..4 {
                        let lp = params.ltv_lane(lane);
                        let cl = eval_ltv_coeffs(&lp, el[lane], pl[lane]);
                        let v3_l = xl[lane] - s2_l[lane];
                        let v1_l = cl.a1 * s1_l[lane] + cl.a2 * v3_l;
                        let v2_l = s2_l[lane] + cl.a2 * s1_l[lane] + cl.a3 * v3_l;
                        s1_l[lane] = flush_zero(2.0 * v1_l - s1_l[lane]);
                        s2_l[lane] = flush_zero(2.0 * v2_l - s2_l[lane]);
                        lp_l_arr[loc][lane] = flush_zero(v2_l);
                        bp_l_arr[loc][lane] = flush_zero(v1_l);
                        if !is_mono {
                            let cr = eval_ltv_coeffs(&lp, er[lane], pr[lane]);
                            let v3_r = xr[lane] - s2_r[lane];
                            let v1_r = cr.a1 * s1_r[lane] + cr.a2 * v3_r;
                            let v2_r = s2_r[lane] + cr.a2 * s1_r[lane] + cr.a3 * v3_r;
                            s1_r[lane] = flush_zero(2.0 * v1_r - s1_r[lane]);
                            s2_r[lane] = flush_zero(2.0 * v2_r - s2_r[lane]);
                            lp_r_arr[loc][lane] = flush_zero(v2_r);
                            bp_r_arr[loc][lane] = flush_zero(v1_r);
                        }
                    }
                }

                let mut tile_grads = [[0.0_f32; 4]; LM_PARAMS_VEC4_STRIDE];
                for loc in (0..len).rev() {
                    let frame_idx = f0 + loc;
                    let ss_frame = ss_idx * num_frames + frame_idx;
                    let xl = x_l_arr[loc];
                    let xr = x_r_arr[loc];
                    let (
                        mut adj_lp_l,
                        mut adj_bp_l,
                        mut adj_hp_l,
                        mut adj_lp_r,
                        mut adj_bp_r,
                        mut adj_hp_r,
                        mut adj_x_l,
                        mut adj_x_r,
                    ) = if stage == STRIP_LM_STAGE_L4_TERMINAL {
                        let ub = ss_frame * taps_stride;
                        (
                            load_v4(input.upstream_adjs, ub),
                            load_v4(input.upstream_adjs, ub + 1),
                            load_v4(input.upstream_adjs, ub + 2),
                            if is_mono {
                                [0.0; 4]
                            } else {
                                load_v4(input.upstream_adjs, ub + 3)
                            },
                            if is_mono {
                                [0.0; 4]
                            } else {
                                load_v4(input.upstream_adjs, ub + 4)
                            },
                            if is_mono {
                                [0.0; 4]
                            } else {
                                load_v4(input.upstream_adjs, ub + 5)
                            },
                            [0.0; 4],
                            [0.0; 4],
                        )
                    } else {
                        let ub = ss_frame * ch_stride;
                        let adj_ym_l = load_v4(input.upstream_adjs, ub);
                        let adj_ym_r = if is_mono {
                            [0.0; 4]
                        } else {
                            load_v4(input.upstream_adjs, ub + 1)
                        };
                        let yl_l = flush_vec4(v4_add(
                            v4_mul(params.c_u, xl),
                            v4_add(
                                v4_mul(params.c_lp, lp_l_arr[loc]),
                                v4_mul(params.c_bp, bp_l_arr[loc]),
                            ),
                        ));
                        let yl_r = if is_mono {
                            [0.0; 4]
                        } else {
                            flush_vec4(v4_add(
                                v4_mul(params.c_u, xr),
                                v4_add(
                                    v4_mul(params.c_lp, lp_r_arr[loc]),
                                    v4_mul(params.c_bp, bp_r_arr[loc]),
                                ),
                            ))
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
                        for c_idx in 0..4 {
                            v4_add_assign(
                                &mut tile_grads[lm_param_slots::M_COL0 + c_idx],
                                m_grads[c_idx],
                            );
                        }
                        tile_grads[lm_param_slots::MS_COUPLE][0] += ms_g;
                        v4_add_assign(
                            &mut tile_grads[lm_param_slots::C_LP],
                            v4_add(
                                v4_mul(adj_yl_l, lp_l_arr[loc]),
                                v4_mul(adj_yl_r, lp_r_arr[loc]),
                            ),
                        );
                        v4_add_assign(
                            &mut tile_grads[lm_param_slots::C_BP],
                            v4_add(
                                v4_mul(adj_yl_l, bp_l_arr[loc]),
                                v4_mul(adj_yl_r, bp_r_arr[loc]),
                            ),
                        );
                        v4_add_assign(
                            &mut tile_grads[lm_param_slots::C_U],
                            v4_add(v4_mul(adj_yl_l, xl), v4_mul(adj_yl_r, xr)),
                        );
                        (
                            v4_mul(adj_yl_l, params.c_lp),
                            v4_mul(adj_yl_l, params.c_bp),
                            [0.0; 4],
                            if is_mono {
                                [0.0; 4]
                            } else {
                                v4_mul(adj_yl_r, params.c_lp)
                            },
                            if is_mono {
                                [0.0; 4]
                            } else {
                                v4_mul(adj_yl_r, params.c_bp)
                            },
                            [0.0; 4],
                            v4_mul(adj_yl_l, params.c_u),
                            if is_mono {
                                [0.0; 4]
                            } else {
                                v4_mul(adj_yl_r, params.c_u)
                            },
                        )
                    };

                    if stage != STRIP_LM_STAGE_L4_TERMINAL && emit_ortho {
                        let ob = total_frames * ch_stride + ss_frame * taps_stride;
                        v4_add_assign(&mut adj_lp_l, load_v4(input.upstream_adjs, ob));
                        v4_add_assign(&mut adj_bp_l, load_v4(input.upstream_adjs, ob + 1));
                        v4_add_assign(&mut adj_hp_l, load_v4(input.upstream_adjs, ob + 2));
                        if !is_mono {
                            v4_add_assign(&mut adj_lp_r, load_v4(input.upstream_adjs, ob + 3));
                            v4_add_assign(&mut adj_bp_r, load_v4(input.upstream_adjs, ob + 4));
                            v4_add_assign(&mut adj_hp_r, load_v4(input.upstream_adjs, ob + 5));
                        }
                    }

                    let (el, er, pl, pr) =
                        load_mod_quad(input.mod_inputs, ss_frame, mod_stride, has_mod, is_mono);
                    let mut adj_e_l = [0.0_f32; 4];
                    let mut adj_e_r = [0.0_f32; 4];
                    let mut adj_p_l = [0.0_f32; 4];
                    let mut adj_p_r = [0.0_f32; 4];

                    for lane in 0..4 {
                        let lp = params.ltv_lane(lane);
                        let cl = eval_ltv_coeffs(&lp, el[lane], pl[lane]);
                        let (npl, aul, ael, apl, gl) = eval_ltv_step_adjoint(
                            xl[lane],
                            sp1_l_arr[loc][lane],
                            sp2_l_arr[loc][lane],
                            &cl,
                            &lp,
                            adj_lp_l[lane],
                            adj_bp_l[lane],
                            adj_hp_l[lane],
                            [psi[0][lane], psi[1][lane]],
                            has_mod,
                        );
                        psi[0][lane] = flush_zero(npl[0]);
                        psi[1][lane] = flush_zero(npl[1]);
                        adj_x_l[lane] += aul;
                        adj_e_l[lane] = ael;
                        adj_p_l[lane] = apl;
                        tile_grads[lm_param_slots::G_BASE][lane] += gl[0];
                        tile_grads[lm_param_slots::K_BASE][lane] += gl[1];
                        tile_grads[lm_param_slots::W_G][lane] += gl[2];
                        tile_grads[lm_param_slots::W_P][lane] += gl[3];
                        tile_grads[lm_param_slots::W_K][lane] += gl[4];

                        if !is_mono {
                            let cr = eval_ltv_coeffs(&lp, er[lane], pr[lane]);
                            let (npr, aur, aer, apr, gr) = eval_ltv_step_adjoint(
                                xr[lane],
                                sp1_r_arr[loc][lane],
                                sp2_r_arr[loc][lane],
                                &cr,
                                &lp,
                                adj_lp_r[lane],
                                adj_bp_r[lane],
                                adj_hp_r[lane],
                                [psi[2][lane], psi[3][lane]],
                                has_mod,
                            );
                            psi[2][lane] = flush_zero(npr[0]);
                            psi[3][lane] = flush_zero(npr[1]);
                            adj_x_r[lane] += aur;
                            adj_e_r[lane] = aer;
                            adj_p_r[lane] = apr;
                            tile_grads[lm_param_slots::G_BASE][lane] += gr[0];
                            tile_grads[lm_param_slots::K_BASE][lane] += gr[1];
                            tile_grads[lm_param_slots::W_G][lane] += gr[2];
                            tile_grads[lm_param_slots::W_P][lane] += gr[3];
                            tile_grads[lm_param_slots::W_K][lane] += gr[4];
                        }
                    }

                    if stage == STRIP_LM_STAGE_L0_MS_ENTRY {
                        let [u_raw_l, u_raw_r] = u_raw_arr[loc];
                        if is_mono {
                            v4_add_assign(
                                &mut tile_grads[lm_param_slots::W_IN_MID],
                                v4_scale(adj_x_l, u_raw_l),
                            );
                            downstream_adjs[ss_frame] =
                                [flush_zero(v4_dot(adj_x_l, params.w_in_mid)), 0.0, 0.0, 0.0];
                        } else {
                            let u_mid = 0.5 * (u_raw_l + u_raw_r);
                            let u_side = 0.5 * (u_raw_l - u_raw_r);
                            let sum_x = v4_add(adj_x_l, adj_x_r);
                            let dif_x = v4_sub(adj_x_l, adj_x_r);
                            v4_add_assign(
                                &mut tile_grads[lm_param_slots::W_IN_MID],
                                v4_scale(sum_x, u_mid),
                            );
                            v4_add_assign(
                                &mut tile_grads[lm_param_slots::W_IN_SIDE],
                                v4_scale(dif_x, u_side),
                            );
                            let adj_um = v4_dot(sum_x, params.w_in_mid);
                            let adj_us = v4_dot(dif_x, params.w_in_side);
                            downstream_adjs[ss_frame] = [
                                flush_zero(0.5 * (adj_um + adj_us)),
                                flush_zero(0.5 * (adj_um - adj_us)),
                                0.0,
                                0.0,
                            ];
                        }
                    } else {
                        let db = ss_frame * ch_stride;
                        downstream_adjs[db] = flush_vec4(adj_x_l);
                        if !is_mono {
                            downstream_adjs[db + 1] = flush_vec4(adj_x_r);
                        }
                    }
                    if has_mod {
                        let mb = total_frames * in_section_stride + ss_frame * mod_stride;
                        if is_mono {
                            downstream_adjs[mb] = flush_vec4(adj_e_l);
                            downstream_adjs[mb + 1] = flush_vec4(adj_p_l);
                        } else {
                            downstream_adjs[mb] = flush_vec4(adj_e_l);
                            downstream_adjs[mb + 1] = flush_vec4(adj_e_r);
                            downstream_adjs[mb + 2] = flush_vec4(adj_p_l);
                            downstream_adjs[mb + 3] = flush_vec4(adj_p_r);
                        }
                    }
                }

                let gb = (ss_idx * num_tiles + tile_idx) * LM_PARAMS_VEC4_STRIDE;
                for slot in 0..LM_PARAMS_VEC4_STRIDE {
                    param_grads[gb + slot] = flush_vec4(tile_grads[slot]);
                }
            }
            entry_state_adjs[ss_idx * 4..ss_idx * 4 + 4].copy_from_slice(&psi);
        }
    }

    Ok(StripLmAdjOutput {
        downstream_adjs,
        param_grads,
        entry_state_adjs,
    })
}

#[inline]
fn load_mod_quad(
    mod_inputs: &[[f32; 4]],
    ss_frame: usize,
    mod_stride: usize,
    has_mod: bool,
    is_mono: bool,
) -> ([f32; 4], [f32; 4], [f32; 4], [f32; 4]) {
    if !has_mod {
        return ([0.0; 4], [0.0; 4], [0.0; 4], [0.0; 4]);
    }
    let mb = ss_frame * mod_stride;
    if is_mono {
        (
            load_v4(mod_inputs, mb),
            [0.0; 4],
            load_v4(mod_inputs, mb + 1),
            [0.0; 4],
        )
    } else {
        (
            load_v4(mod_inputs, mb),
            load_v4(mod_inputs, mb + 1),
            load_v4(mod_inputs, mb + 2),
            load_v4(mod_inputs, mb + 3),
        )
    }
}
