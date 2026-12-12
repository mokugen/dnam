#![forbid(unsafe_code)]

//! Fused `SONA v5.0` Atom `L` (unified LTV `TPT-SVF` + AP-chained `L_modal`) and Atom `M`
//! (`4x4` stateless channel mixer + voltage-normalized `ms_couple`) forward scan kernel
//! (`strip_lm_fwd_256`, exact `4,096 B` workgroup SRAM, `0 B` extra scan SRAM for audio-rate LTV
//! modulation; `ADR-0030`, `REQ-4.2`, `ref[train.pipeline.webgpu-scans-and-ozaki]`).

use crate::abi::{
    LM_CKPT_VEC4_STRIDE, LM_PARAMS_VEC4_STRIDE, STRIP_LM_FLAG_EMIT_ORTHO_TAPS,
    STRIP_LM_FLAG_HAS_MOD_INPUTS, STRIP_LM_FLAG_MONO_4LANE, STRIP_LM_SCAN_FLOATS,
    STRIP_LM_STAGE_CELL_LM, STRIP_LM_STAGE_L_MODAL_AP, STRIP_LM_STAGE_L0_MS_ENTRY,
    STRIP_LM_STAGE_L4_TERMINAL, StripLmUniforms, TILE_FRAMES,
};
use crate::reduce::wg_barrier;
use crate::strip_math::{
    LmParamsUnpacked, apply_mix_m_stereo, apply_mix_m_vec4, clamp_f32_fallback,
    eval_ltv_step_coeffs, flush_vec4, flush_zero, get_lane, load_vec4, project_ms_entry, set_lane,
    store_vec4,
};
use crate::strip_scans::{
    tpt_const_m_forward_scan_256_lr, tpt_const_m_forward_scan_256_mono, tpt_ltv_forward_scan_256,
};
use dnam_kernels::{
    L_MODAL_MAX_K, L_MODAL_MIN_K, MAX_LTV_TPT_G, MIN_TPT_G, TptScanElem, scalar_rcp_ge1_nr2_f32,
};
use spirv_std::glam::{UVec3, Vec4};

const _: () = assert!(STRIP_LM_SCAN_FLOATS == 1_024);
const _: () = assert!(LM_PARAMS_VEC4_STRIDE == 16 && LM_CKPT_VEC4_STRIDE == 4);

/// Loads `(s1_L, s2_L, s1_R, s2_R)` checkpoint for `(ss_idx, tile_idx)` into lane registers.
#[inline]
fn load_lm_ckpt(
    tile_checkpoints: &[Vec4],
    ckpt_ss_base: usize,
    tile_idx: usize,
) -> (Vec4, Vec4, Vec4, Vec4) {
    let base = ckpt_ss_base + tile_idx * LM_CKPT_VEC4_STRIDE;
    (
        load_vec4(tile_checkpoints, base),
        load_vec4(tile_checkpoints, base + 1),
        load_vec4(tile_checkpoints, base + 2),
        load_vec4(tile_checkpoints, base + 3),
    )
}

/// Stores `(s1_L, s2_L, s1_R, s2_R)` checkpoint for `(ss_idx, tile_idx)` from lane 0.
#[inline]
fn store_lm_ckpt(
    tile_checkpoints: &mut [Vec4],
    ckpt_ss_base: usize,
    tile_idx: usize,
    s1_l: Vec4,
    s2_l: Vec4,
    s1_r: Vec4,
    s2_r: Vec4,
    is_mono: bool,
) {
    let base = ckpt_ss_base + tile_idx * LM_CKPT_VEC4_STRIDE;
    store_vec4(tile_checkpoints, base, flush_vec4(s1_l));
    store_vec4(tile_checkpoints, base + 1, flush_vec4(s2_l));
    if is_mono {
        store_vec4(tile_checkpoints, base + 2, Vec4::ZERO);
        store_vec4(tile_checkpoints, base + 3, Vec4::ZERO);
    } else {
        store_vec4(tile_checkpoints, base + 2, flush_vec4(s1_r));
        store_vec4(tile_checkpoints, base + 3, flush_vec4(s2_r));
    }
}

/// Evaluates one AP-chained `L_modal` tile (`4` chained ZDF `TPT-SVF` biquads, unitary
/// `u_{j+1} = u_j - 2*k_j*v_{BP,j}`) inside `4,096 B` workgroup SRAM.
#[allow(clippy::too_many_arguments)]
#[inline]
fn run_l_modal_tile(
    lid: usize,
    valid_len: usize,
    is_active: bool,
    is_mono: bool,
    u_l_in: f32,
    u_r_in: f32,
    params: &LmParamsUnpacked,
    s1_l: &mut Vec4,
    s2_l: &mut Vec4,
    s1_r: &mut Vec4,
    s2_r: &mut Vec4,
    scan_scratch: &mut [f32; STRIP_LM_SCAN_FLOATS],
) -> (Vec4, Vec4, Vec4, Vec4, f32, f32) {
    let mut u_l = if is_active { flush_zero(u_l_in) } else { 0.0 };
    let mut u_r = if is_active && !is_mono {
        flush_zero(u_r_in)
    } else {
        0.0
    };
    let mut lp_l = Vec4::ZERO;
    let mut bp_l = Vec4::ZERO;
    let mut lp_r = Vec4::ZERO;
    let mut bp_r = Vec4::ZERO;

    let mut j = 0_usize;
    while j < 4 {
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
            let init_l = [get_lane(*s1_l, j), get_lane(*s2_l, j)];
            let (sp_l, end_l) = tpt_const_m_forward_scan_256_mono(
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
            set_lane(s1_l, j, end_l[0]);
            set_lane(s2_l, j, end_l[1]);
            if is_active {
                let v3 = u_l - sp_l[1];
                let v1 = a1 * sp_l[0] + a2 * v3;
                let v2 = sp_l[1] + a2 * sp_l[0] + a3 * v3;
                set_lane(&mut lp_l, j, flush_zero(v2));
                set_lane(&mut bp_l, j, flush_zero(v1));
                u_l = flush_zero(u_l - two_k * v1);
            }
        } else {
            let init_l = [get_lane(*s1_l, j), get_lane(*s2_l, j)];
            let init_r = [get_lane(*s1_r, j), get_lane(*s2_r, j)];
            let (sp_l, sp_r, end_l, end_r) = tpt_const_m_forward_scan_256_lr(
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
            set_lane(s1_l, j, end_l[0]);
            set_lane(s2_l, j, end_l[1]);
            set_lane(s1_r, j, end_r[0]);
            set_lane(s2_r, j, end_r[1]);
            if is_active {
                let v3_l = u_l - sp_l[1];
                let v1_l = a1 * sp_l[0] + a2 * v3_l;
                let v2_l = sp_l[1] + a2 * sp_l[0] + a3 * v3_l;
                set_lane(&mut lp_l, j, flush_zero(v2_l));
                set_lane(&mut bp_l, j, flush_zero(v1_l));
                u_l = flush_zero(u_l - two_k * v1_l);

                let v3_r = u_r - sp_r[1];
                let v1_r = a1 * sp_r[0] + a2 * v3_r;
                let v2_r = sp_r[1] + a2 * sp_r[0] + a3 * v3_r;
                set_lane(&mut lp_r, j, flush_zero(v2_r));
                set_lane(&mut bp_r, j, flush_zero(v1_r));
                u_r = flush_zero(u_r - two_k * v1_r);
            }
        }
        j += 1;
    }

    (lp_l, bp_l, lp_r, bp_r, u_l, u_r)
}

/// Evaluates one LTV/LTI `L` (`TPT-SVF`) tile across all 4 lanes (mono or stereo) inside `4,096 B`
/// workgroup SRAM, returning `(lp_L, bp_L, hp_L, lp_R, bp_R, hp_R)`.
#[allow(clippy::too_many_arguments)]
#[inline]
fn run_ltv_tpt_tile(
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
    s1_l: &mut Vec4,
    s2_l: &mut Vec4,
    s1_r: &mut Vec4,
    s2_r: &mut Vec4,
    scan_scratch: &mut [f32; STRIP_LM_SCAN_FLOATS],
) -> (Vec4, Vec4, Vec4, Vec4, Vec4, Vec4) {
    let mut lp_l = Vec4::ZERO;
    let mut bp_l = Vec4::ZERO;
    let mut hp_l = Vec4::ZERO;
    let mut lp_r = Vec4::ZERO;
    let mut bp_r = Vec4::ZERO;
    let mut hp_r = Vec4::ZERO;

    let mut lane = 0_usize;
    while lane < 4 {
        let lp = params.ltv_lane(lane);
        let u_l = if is_active {
            flush_zero(get_lane(x_l, lane))
        } else {
            0.0
        };
        let u_r = if is_active && !is_mono {
            flush_zero(get_lane(x_r, lane))
        } else {
            0.0
        };

        if !has_mod || lp.is_lti() {
            let a1 = scalar_rcp_ge1_nr2_f32(1.0 + lp.g_base * (lp.g_base + lp.k_base));
            let a2 = lp.g_base * a1;
            let a3 = lp.g_base * a2;
            if is_mono {
                let init_l = [get_lane(*s1_l, lane), get_lane(*s2_l, lane)];
                let (sp_l, end_l) = tpt_const_m_forward_scan_256_mono(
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
                set_lane(s1_l, lane, end_l[0]);
                set_lane(s2_l, lane, end_l[1]);
                if is_active {
                    let v3 = u_l - sp_l[1];
                    let v1 = a1 * sp_l[0] + a2 * v3;
                    let v2 = sp_l[1] + a2 * sp_l[0] + a3 * v3;
                    let hp = u_l - lp.k_base * v1 - v2;
                    set_lane(&mut lp_l, lane, flush_zero(v2));
                    set_lane(&mut bp_l, lane, flush_zero(v1));
                    set_lane(&mut hp_l, lane, flush_zero(hp));
                }
            } else {
                let init_l = [get_lane(*s1_l, lane), get_lane(*s2_l, lane)];
                let init_r = [get_lane(*s1_r, lane), get_lane(*s2_r, lane)];
                let (sp_l, sp_r, end_l, end_r) = tpt_const_m_forward_scan_256_lr(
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
                set_lane(s1_l, lane, end_l[0]);
                set_lane(s2_l, lane, end_l[1]);
                set_lane(s1_r, lane, end_r[0]);
                set_lane(s2_r, lane, end_r[1]);
                if is_active {
                    let v3_l = u_l - sp_l[1];
                    let v1_l = a1 * sp_l[0] + a2 * v3_l;
                    let v2_l = sp_l[1] + a2 * sp_l[0] + a3 * v3_l;
                    let hp_lv = u_l - lp.k_base * v1_l - v2_l;
                    set_lane(&mut lp_l, lane, flush_zero(v2_l));
                    set_lane(&mut bp_l, lane, flush_zero(v1_l));
                    set_lane(&mut hp_l, lane, flush_zero(hp_lv));

                    let v3_r = u_r - sp_r[1];
                    let v1_r = a1 * sp_r[0] + a2 * v3_r;
                    let v2_r = sp_r[1] + a2 * sp_r[0] + a3 * v3_r;
                    let hp_rv = u_r - lp.k_base * v1_r - v2_r;
                    set_lane(&mut lp_r, lane, flush_zero(v2_r));
                    set_lane(&mut bp_r, lane, flush_zero(v1_r));
                    set_lane(&mut hp_r, lane, flush_zero(hp_rv));
                }
            }
        } else {
            // Left channel general LTV 2x2 scan (3,072 B pair-contracted).
            let c_l = eval_ltv_step_coeffs(&lp, get_lane(e_l, lane), get_lane(p_l, lane));
            let elem_l = if is_active {
                TptScanElem::from_step(c_l.a1, c_l.a2, c_l.a3, u_l)
            } else {
                TptScanElem::identity()
            };
            let init_l = [get_lane(*s1_l, lane), get_lane(*s2_l, lane)];
            let (sp_l, end_l) =
                tpt_ltv_forward_scan_256(scan_scratch, lid, valid_len, elem_l, init_l);
            set_lane(s1_l, lane, end_l[0]);
            set_lane(s2_l, lane, end_l[1]);
            if is_active {
                let v3_l = u_l - sp_l[1];
                let v1_l = c_l.a1 * sp_l[0] + c_l.a2 * v3_l;
                let v2_l = sp_l[1] + c_l.a2 * sp_l[0] + c_l.a3 * v3_l;
                let hp_lv = u_l - c_l.k * v1_l - v2_l;
                set_lane(&mut lp_l, lane, flush_zero(v2_l));
                set_lane(&mut bp_l, lane, flush_zero(v1_l));
                set_lane(&mut hp_l, lane, flush_zero(hp_lv));
            }

            if !is_mono {
                let c_r = eval_ltv_step_coeffs(&lp, get_lane(e_r, lane), get_lane(p_r, lane));
                let elem_r = if is_active {
                    TptScanElem::from_step(c_r.a1, c_r.a2, c_r.a3, u_r)
                } else {
                    TptScanElem::identity()
                };
                let init_r = [get_lane(*s1_r, lane), get_lane(*s2_r, lane)];
                let (sp_r, end_r) =
                    tpt_ltv_forward_scan_256(scan_scratch, lid, valid_len, elem_r, init_r);
                set_lane(s1_r, lane, end_r[0]);
                set_lane(s2_r, lane, end_r[1]);
                if is_active {
                    let v3_r = u_r - sp_r[1];
                    let v1_r = c_r.a1 * sp_r[0] + c_r.a2 * v3_r;
                    let v2_r = sp_r[1] + c_r.a2 * sp_r[0] + c_r.a3 * v3_r;
                    let hp_rv = u_r - c_r.k * v1_r - v2_r;
                    set_lane(&mut lp_r, lane, flush_zero(v2_r));
                    set_lane(&mut bp_r, lane, flush_zero(v1_r));
                    set_lane(&mut hp_r, lane, flush_zero(hp_rv));
                }
            }
        }
        lane += 1;
    }

    (lp_l, bp_l, hp_l, lp_r, bp_r, hp_r)
}

/// Shared implementation of `strip_lm_fwd_256` (`4,096 B` workgroup SRAM).
///
/// Dispatch `(num_windows, num_strips, num_stems)` with `@workgroup_size(256, 1, 1)`.
/// When `uniforms.pass_mode == 0`, `wg_id.x == 0` streams all `uniforms.num_tiles` tiles
/// sequentially from `tile_checkpoints[tile_start]` through `tile_checkpoints[tile_start + num_tiles]`.
/// When `uniforms.pass_mode > 0`, `tiles_per_window = uniforms.pass_mode` and each `wg_id.x`
/// processes `[tile_start + wg_id.x * tiles_per_window .. +tiles_per_window]`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn strip_lm_fwd_256_impl(
    wg_id: UVec3,
    local_id: UVec3,
    uniforms: &StripLmUniforms,
    inputs: &[Vec4],
    mod_inputs: &[Vec4],
    stage_params: &[Vec4],
    tile_checkpoints: &mut [Vec4],
    outputs: &mut [Vec4],
    aux_outputs: &mut [Vec4],
    scan_scratch: &mut [f32; STRIP_LM_SCAN_FLOATS],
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
    let is_mono = (uniforms.mode_flags & STRIP_LM_FLAG_MONO_4LANE) != 0;
    let emit_ortho = (uniforms.mode_flags & STRIP_LM_FLAG_EMIT_ORTHO_TAPS) != 0;
    let has_mod = (uniforms.mode_flags & STRIP_LM_FLAG_HAS_MOD_INPUTS) != 0;
    let stage = uniforms.stage_mode;
    let ch_stride = if is_mono { 1_usize } else { 2_usize };
    let taps_stride = if is_mono { 3_usize } else { 6_usize };
    let mod_stride = if is_mono { 2_usize } else { 4_usize };

    let params = LmParamsUnpacked::load(stage_params, ss_idx * LM_PARAMS_VEC4_STRIDE);
    let ckpt_ss_base = ss_idx * (num_tiles + 1) * LM_CKPT_VEC4_STRIDE;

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

    let (mut s1_l, mut s2_l, mut s1_r, mut s2_r) =
        load_lm_ckpt(tile_checkpoints, ckpt_ss_base, t_begin);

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
            store_lm_ckpt(
                tile_checkpoints,
                ckpt_ss_base,
                tile_idx,
                s1_l,
                s2_l,
                s1_r,
                s2_r,
                is_mono,
            );
        }
        wg_barrier();

        let ss_frame = ss_idx * num_frames + frame_idx;

        if stage == STRIP_LM_STAGE_L_MODAL_AP {
            let u_pair = if is_active {
                load_vec4(inputs, ss_frame)
            } else {
                Vec4::ZERO
            };
            let (lp_l, bp_l, lp_r, bp_r, u_out_l, u_out_r) = run_l_modal_tile(
                lid,
                valid_len,
                is_active,
                is_mono,
                u_pair.x,
                u_pair.y,
                &params,
                &mut s1_l,
                &mut s2_l,
                &mut s1_r,
                &mut s2_r,
                scan_scratch,
            );
            if is_active {
                let out_stride = if is_mono { 2_usize } else { 4_usize };
                let out_base = ss_frame * out_stride;
                store_vec4(outputs, out_base, lp_l);
                store_vec4(outputs, out_base + 1, bp_l);
                if !is_mono {
                    store_vec4(outputs, out_base + 2, lp_r);
                    store_vec4(outputs, out_base + 3, bp_r);
                }
                store_vec4(aux_outputs, ss_frame, Vec4::new(u_out_l, u_out_r, 0.0, 0.0));
            }
        } else {
            let (x_l, x_r) = if !is_active {
                (Vec4::ZERO, Vec4::ZERO)
            } else if stage == STRIP_LM_STAGE_L0_MS_ENTRY {
                let u_pair = load_vec4(inputs, stem_idx * num_frames + frame_idx);
                project_ms_entry(
                    u_pair.x,
                    u_pair.y,
                    params.w_in_mid,
                    params.w_in_side,
                    is_mono,
                )
            } else {
                let in_base = ss_frame * ch_stride;
                let xl = flush_vec4(load_vec4(inputs, in_base));
                let xr = if is_mono {
                    Vec4::ZERO
                } else {
                    flush_vec4(load_vec4(inputs, in_base + 1))
                };
                (xl, xr)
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

            let (lp_l, bp_l, hp_l, lp_r, bp_r, hp_r) = run_ltv_tpt_tile(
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
                &params,
                &mut s1_l,
                &mut s2_l,
                &mut s1_r,
                &mut s2_r,
                scan_scratch,
            );

            if is_active {
                if stage == STRIP_LM_STAGE_L4_TERMINAL {
                    let ob = ss_frame * taps_stride;
                    store_vec4(outputs, ob, lp_l);
                    store_vec4(outputs, ob + 1, bp_l);
                    store_vec4(outputs, ob + 2, hp_l);
                    if !is_mono {
                        store_vec4(outputs, ob + 3, lp_r);
                        store_vec4(outputs, ob + 4, bp_r);
                        store_vec4(outputs, ob + 5, hp_r);
                    }
                } else {
                    // Folded tone mix y_l = c_u * x + c_lp * lp + c_bp * bp, then stateless M_c.
                    let yl_l =
                        flush_vec4(params.c_u * x_l + params.c_lp * lp_l + params.c_bp * bp_l);
                    let ob = ss_frame * ch_stride;
                    if is_mono {
                        let ym_l = apply_mix_m_vec4(yl_l, &params.m_cols);
                        store_vec4(outputs, ob, ym_l);
                    } else {
                        let yl_r =
                            flush_vec4(params.c_u * x_r + params.c_lp * lp_r + params.c_bp * bp_r);
                        let (ym_l, ym_r) =
                            apply_mix_m_stereo(yl_l, yl_r, &params.m_cols, params.ms_couple);
                        store_vec4(outputs, ob, ym_l);
                        store_vec4(outputs, ob + 1, ym_r);
                    }

                    if emit_ortho {
                        let ab = ss_frame * taps_stride;
                        store_vec4(aux_outputs, ab, lp_l);
                        store_vec4(aux_outputs, ab + 1, bp_l);
                        store_vec4(aux_outputs, ab + 2, hp_l);
                        if !is_mono {
                            store_vec4(aux_outputs, ab + 3, lp_r);
                            store_vec4(aux_outputs, ab + 4, bp_r);
                            store_vec4(aux_outputs, ab + 5, hp_r);
                        }
                    }
                }
            }
        }

        tile_idx += 1;
    }

    if lid == 0 {
        store_lm_ckpt(
            tile_checkpoints,
            ckpt_ss_base,
            t_end,
            s1_l,
            s2_l,
            s1_r,
            s2_r,
            is_mono,
        );
    }
}
