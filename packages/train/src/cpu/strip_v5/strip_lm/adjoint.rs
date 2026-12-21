//! Reverse-mode 3-pass adjoint CPU reference for `strip_lm_adj_256` (`ADR-0030`,
//! `ref[train.pipeline.webgpu-scans-and-ozaki]`).

use super::helpers::{
    LmParams, backprop_highway_ms_entry, backprop_mix_m_stereo, eval_ltv_coeffs,
    eval_ltv_step_adjoint, project_highway_ms_entry,
};
use crate::cpu::strip_v5::{flush_vec4, flush_zero, load_v4, v4_add, v4_add_assign, v4_mul};
use crate::error::TrainError;
use crate::gpu::abi::{
    LM_CKPT_VEC4_STRIDE, LM_PARAMS_VEC4_STRIDE, MAX_HIER_TILES, STRIP_LM_FLAG_EMIT_ORTHO_TAPS,
    STRIP_LM_FLAG_HAS_MOD_INPUTS, STRIP_LM_FLAG_MONO_4LANE, STRIP_LM_STAGE_L0_MS_ENTRY,
    STRIP_LM_STAGE_L5_TERMINAL, TILE_FRAMES, lm_param_slots,
};
use crate::runner::types::{StripLmAdjInput, StripLmAdjOutput};

/// Evaluates 3-pass `strip_lm_adj_256` deterministically on CPU matching the WGSL kernel.
pub fn run_strip_lm_adj_cpu(input: &StripLmAdjInput<'_>) -> Result<StripLmAdjOutput, TrainError> {
    let u = &input.uniforms;
    let num_frames = u.num_frames as usize;
    let num_strips = u.num_strips as usize;
    let num_stems = u.num_stems as usize;
    let num_tiles = (u.num_tiles as usize).max(num_frames.div_ceil(TILE_FRAMES));
    if num_frames == 0 || num_strips == 0 || num_stems == 0 || num_tiles > MAX_HIER_TILES {
        return Err(TrainError::InvalidDimensions {
            context: "strip_lm_adj_256",
            expected: MAX_HIER_TILES,
            actual: num_tiles,
        });
    }
    let stage = u.stage_mode;
    if stage > STRIP_LM_STAGE_L5_TERMINAL {
        return Err(TrainError::InvalidDimensions {
            context: "strip_lm_adj_256(stage_mode)",
            expected: STRIP_LM_STAGE_L5_TERMINAL as usize,
            actual: stage as usize,
        });
    }
    let is_mono = (u.mode_flags & STRIP_LM_FLAG_MONO_4LANE) != 0;
    let emit_ortho = (u.mode_flags & STRIP_LM_FLAG_EMIT_ORTHO_TAPS) != 0;
    let has_mod = (u.mode_flags & STRIP_LM_FLAG_HAS_MOD_INPUTS) != 0;

    let total_ss = num_stems * num_strips;
    let ch_stride = if is_mono { 1_usize } else { 2_usize };
    let ortho_taps_stride = if is_mono { 2_usize } else { 4_usize };
    let l5_taps_stride = if is_mono { 3_usize } else { 6_usize };
    let mod_stride = if is_mono { 2_usize } else { 4_usize };
    let total_frames = total_ss * num_frames;
    let down_len = total_frames * ch_stride
        + if has_mod {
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
                let mut hwy_v0_arr = vec![[0.0_f32; 4]; len];
                let mut hwy_v1_arr = vec![[0.0_f32; 4]; len];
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
                    let (v0, v1, xl, xr) = if stage == STRIP_LM_STAGE_L0_MS_ENTRY {
                        let hb = (stem_idx * num_frames + frame_idx) * ch_stride;
                        let v0_in = load_v4(input.inputs, hb);
                        let v1_in = if is_mono {
                            [0.0; 4]
                        } else {
                            load_v4(input.inputs, hb + 1)
                        };
                        let (xl0, xr0) = project_highway_ms_entry(v0_in, v1_in, &params, is_mono);
                        (v0_in, v1_in, xl0, xr0)
                    } else {
                        let ib = ss_frame * ch_stride;
                        (
                            [0.0; 4],
                            [0.0; 4],
                            flush_vec4(load_v4(input.inputs, ib)),
                            if is_mono {
                                [0.0; 4]
                            } else {
                                flush_vec4(load_v4(input.inputs, ib + 1))
                            },
                        )
                    };
                    hwy_v0_arr[loc] = v0;
                    hwy_v1_arr[loc] = v1;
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
                        adj_hp_l,
                        mut adj_lp_r,
                        mut adj_bp_r,
                        adj_hp_r,
                        mut adj_x_l,
                        mut adj_x_r,
                    ) = if stage == STRIP_LM_STAGE_L5_TERMINAL {
                        let ub = ss_frame * l5_taps_stride;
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
                            v4_add(v4_mul(params.c_u, xl), v4_mul(params.c_lp, lp_l_arr[loc])),
                            v4_mul(params.c_bp, bp_l_arr[loc]),
                        ));
                        let yl_r = if is_mono {
                            [0.0; 4]
                        } else {
                            flush_vec4(v4_add(
                                v4_add(v4_mul(params.c_u, xr), v4_mul(params.c_lp, lp_r_arr[loc])),
                                v4_mul(params.c_bp, bp_r_arr[loc]),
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

                    if stage != STRIP_LM_STAGE_L5_TERMINAL && emit_ortho {
                        let ob = total_frames * ch_stride + ss_frame * ortho_taps_stride;
                        v4_add_assign(&mut adj_lp_l, load_v4(input.upstream_adjs, ob));
                        v4_add_assign(&mut adj_bp_l, load_v4(input.upstream_adjs, ob + 1));
                        if !is_mono {
                            v4_add_assign(&mut adj_lp_r, load_v4(input.upstream_adjs, ob + 2));
                            v4_add_assign(&mut adj_bp_r, load_v4(input.upstream_adjs, ob + 3));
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

                    let db = ss_frame * ch_stride;
                    if stage == STRIP_LM_STAGE_L0_MS_ENTRY {
                        let ig = backprop_highway_ms_entry(
                            hwy_v0_arr[loc],
                            hwy_v1_arr[loc],
                            &params,
                            adj_x_l,
                            adj_x_r,
                            is_mono,
                        );
                        v4_add_assign(&mut tile_grads[lm_param_slots::W_IN_MID], ig.d_w_in_mid);
                        v4_add_assign(&mut tile_grads[lm_param_slots::W_IN_SIDE], ig.d_w_in_side);
                        v4_add_assign(&mut tile_grads[lm_param_slots::W_HWY_MID], ig.d_w_hwy_mid);
                        v4_add_assign(&mut tile_grads[lm_param_slots::W_HWY_SIDE], ig.d_w_hwy_side);
                        v4_add_assign(&mut tile_grads[lm_param_slots::W_VT_MID], ig.d_w_vt_mid);
                        v4_add_assign(&mut tile_grads[lm_param_slots::W_VT_SIDE], ig.d_w_vt_side);
                        downstream_adjs[db] = ig.adj_in_v0;
                        if !is_mono {
                            downstream_adjs[db + 1] = ig.adj_in_v1;
                        }
                    } else {
                        downstream_adjs[db] = flush_vec4(adj_x_l);
                        if !is_mono {
                            downstream_adjs[db + 1] = flush_vec4(adj_x_r);
                        }
                    }
                    if has_mod {
                        let mb = total_frames * ch_stride + ss_frame * mod_stride;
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
