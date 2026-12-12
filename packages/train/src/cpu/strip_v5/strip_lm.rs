//! Deterministic CPU reference implementation of `strip_lm_fwd_256` and 3-pass `strip_lm_adj_256`
//! (`L_0` M/S entry, `CELL_LM` LTV `TPT-SVF` + `MixM`, `L_4` terminal taps, and AP-chained
//! `L_modal`; `ADR-0030`, `ref[train.pipeline.webgpu-scans-and-ozaki]`).

mod adjoint;

pub use adjoint::run_strip_lm_adj_cpu;

use dnam_kernels::{
    L_MODAL_MAX_K, L_MODAL_MIN_K, MAX_LTV_MOD_INPUT, MAX_LTV_OCT_WEIGHT, MAX_LTV_TPT_G,
    MAX_LTV_TPT_K_BASE, MAX_LTV_TPT_K_EFF, MAX_LTV_TPT_W_K, MAX_MIX_M_MS_COUPLE, MIN_TPT_G,
    exp2_clamped5_f32, scalar_rcp_ge1_nr2_f32,
};

use super::{
    clamp_f32_fallback, flush_vec4, flush_zero, load_v4, v4_add, v4_dot, v4_mul, v4_scale, v4_sub,
};
use crate::error::TrainError;
use crate::gpu::abi::{
    LM_CKPT_VEC4_STRIDE, LM_PARAMS_VEC4_STRIDE, STRIP_LM_FLAG_EMIT_ORTHO_TAPS,
    STRIP_LM_FLAG_HAS_MOD_INPUTS, STRIP_LM_FLAG_MONO_4LANE, STRIP_LM_STAGE_L_MODAL_AP,
    STRIP_LM_STAGE_L0_MS_ENTRY, STRIP_LM_STAGE_L4_TERMINAL, TILE_FRAMES, lm_param_slots,
};
use crate::runner::types::{StripLmFwdInput, StripLmFwdOutput};

#[derive(Clone, Copy)]
pub(super) struct LmParams {
    pub g_base: [f32; 4],
    pub k_base: [f32; 4],
    pub w_g: [f32; 4],
    pub w_p: [f32; 4],
    pub w_k: [f32; 4],
    pub c_lp: [f32; 4],
    pub c_bp: [f32; 4],
    pub c_u: [f32; 4],
    pub m_cols: [[f32; 4]; 4],
    pub ms_couple: f32,
    pub w_in_mid: [f32; 4],
    pub w_in_side: [f32; 4],
}

impl LmParams {
    pub(super) fn load(params: &[[f32; 4]], base: usize) -> Self {
        Self {
            g_base: load_v4(params, base + lm_param_slots::G_BASE),
            k_base: load_v4(params, base + lm_param_slots::K_BASE),
            w_g: load_v4(params, base + lm_param_slots::W_G),
            w_p: load_v4(params, base + lm_param_slots::W_P),
            w_k: load_v4(params, base + lm_param_slots::W_K),
            c_lp: load_v4(params, base + lm_param_slots::C_LP),
            c_bp: load_v4(params, base + lm_param_slots::C_BP),
            c_u: load_v4(params, base + lm_param_slots::C_U),
            m_cols: [
                load_v4(params, base + lm_param_slots::M_COL0),
                load_v4(params, base + lm_param_slots::M_COL1),
                load_v4(params, base + lm_param_slots::M_COL2),
                load_v4(params, base + lm_param_slots::M_COL3),
            ],
            ms_couple: load_v4(params, base + lm_param_slots::MS_COUPLE)[0],
            w_in_mid: load_v4(params, base + lm_param_slots::W_IN_MID),
            w_in_side: load_v4(params, base + lm_param_slots::W_IN_SIDE),
        }
    }

    pub(super) fn ltv_lane(&self, lane: usize) -> LtvLane {
        LtvLane {
            g_base: clamp_f32_fallback(self.g_base[lane], MIN_TPT_G, MAX_LTV_TPT_G, MIN_TPT_G),
            k_base: clamp_f32_fallback(self.k_base[lane], 0.0, MAX_LTV_TPT_K_BASE, 0.0),
            w_g: clamp_f32_fallback(self.w_g[lane], -MAX_LTV_OCT_WEIGHT, MAX_LTV_OCT_WEIGHT, 0.0),
            w_p: clamp_f32_fallback(self.w_p[lane], -MAX_LTV_OCT_WEIGHT, MAX_LTV_OCT_WEIGHT, 0.0),
            w_k: clamp_f32_fallback(self.w_k[lane], 0.0, MAX_LTV_TPT_W_K, 0.0),
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct LtvLane {
    pub g_base: f32,
    pub k_base: f32,
    pub w_g: f32,
    pub w_p: f32,
    pub w_k: f32,
}

#[derive(Clone, Copy)]
pub(super) struct LtvCoeffs {
    pub a1: f32,
    pub a2: f32,
    pub a3: f32,
    pub g: f32,
    pub k: f32,
    pub g_scale: f32,
    pub g_eff_raw: f32,
    pub e_c: f32,
    pub p_c: f32,
    pub e_pos: f32,
    pub oct_open: bool,
    pub g_open: bool,
    pub k_open: bool,
    pub e_pos_open: bool,
}

pub(super) fn eval_ltv_coeffs(lp: &LtvLane, e_prev: f32, p_carrier: f32) -> LtvCoeffs {
    let e_c = clamp_f32_fallback(e_prev, -MAX_LTV_MOD_INPUT, MAX_LTV_MOD_INPUT, 0.0);
    let p_c = clamp_f32_fallback(p_carrier, -MAX_LTV_MOD_INPUT, MAX_LTV_MOD_INPUT, 0.0);
    let oct_raw = lp.w_g * e_c + lp.w_p * p_c;
    let oct_open = (-5.0..=5.0).contains(&oct_raw);
    let g_scale = exp2_clamped5_f32(oct_raw);
    let g_eff_raw = lp.g_base * g_scale;
    let g_open = (MIN_TPT_G..=MAX_LTV_TPT_G).contains(&g_eff_raw);
    let g = clamp_f32_fallback(g_eff_raw, MIN_TPT_G, MAX_LTV_TPT_G, MIN_TPT_G);

    let e_pos_open = e_c > 0.0;
    let e_pos = if e_pos_open { e_c } else { 0.0 };
    let k_eff_raw = lp.k_base + lp.w_k * e_pos;
    let k_open = (0.0..=MAX_LTV_TPT_K_EFF).contains(&k_eff_raw);
    let k = clamp_f32_fallback(k_eff_raw, 0.0, MAX_LTV_TPT_K_EFF, 0.0);

    let a1 = scalar_rcp_ge1_nr2_f32(1.0 + g * (g + k));
    let a2 = g * a1;
    let a3 = g * a2;
    LtvCoeffs {
        a1,
        a2,
        a3,
        g,
        k,
        g_scale,
        g_eff_raw,
        e_c,
        p_c,
        e_pos,
        oct_open,
        g_open,
        k_open,
        e_pos_open,
    }
}

pub(super) fn project_ms_entry(
    u_l: f32,
    u_r: f32,
    w_in_mid: [f32; 4],
    w_in_side: [f32; 4],
    is_mono: bool,
) -> ([f32; 4], [f32; 4]) {
    let ul = flush_zero(u_l);
    if is_mono {
        let x = flush_vec4(v4_scale(w_in_mid, ul));
        return (x, x);
    }
    let ur = flush_zero(u_r);
    let u_mid = 0.5 * (ul + ur);
    let u_side = 0.5 * (ul - ur);
    let base = v4_scale(w_in_mid, u_mid);
    let side = v4_scale(w_in_side, u_side);
    (
        flush_vec4(v4_add(base, side)),
        flush_vec4(v4_sub(base, side)),
    )
}

fn apply_mix_m_v4(x: [f32; 4], cols: &[[f32; 4]; 4]) -> [f32; 4] {
    let xc = flush_vec4(x);
    let p01 = v4_add(v4_scale(cols[0], xc[0]), v4_scale(cols[1], xc[1]));
    let p23 = v4_add(v4_scale(cols[2], xc[2]), v4_scale(cols[3], xc[3]));
    flush_vec4(v4_add(p01, p23))
}

fn apply_mix_m_stereo(
    x_l: [f32; 4],
    x_r: [f32; 4],
    cols: &[[f32; 4]; 4],
    ms_couple: f32,
) -> ([f32; 4], [f32; 4]) {
    let y_l = apply_mix_m_v4(x_l, cols);
    let y_r = apply_mix_m_v4(x_r, cols);
    let c = clamp_f32_fallback(ms_couple, 0.0, MAX_MIX_M_MS_COUPLE, 0.0);
    if c <= 0.0 {
        return (y_l, y_r);
    }
    let mid = v4_scale(v4_add(y_l, y_r), 0.5);
    let out_l = flush_vec4(v4_add(y_l, v4_scale(v4_sub(mid, y_l), c)));
    let out_r = flush_vec4(v4_add(y_r, v4_scale(v4_sub(mid, y_r), c)));
    (out_l, out_r)
}

pub(super) fn backprop_mix_m_stereo(
    x_l: [f32; 4],
    x_r: [f32; 4],
    cols: &[[f32; 4]; 4],
    ms_couple: f32,
    adj_out_l: [f32; 4],
    adj_out_r: [f32; 4],
    is_mono: bool,
) -> ([f32; 4], [f32; 4], [[f32; 4]; 4], f32) {
    let xc_l = flush_vec4(x_l);
    if is_mono {
        let d_cols = [
            v4_scale(adj_out_l, xc_l[0]),
            v4_scale(adj_out_l, xc_l[1]),
            v4_scale(adj_out_l, xc_l[2]),
            v4_scale(adj_out_l, xc_l[3]),
        ];
        let adj_x_l = [
            v4_dot(adj_out_l, cols[0]),
            v4_dot(adj_out_l, cols[1]),
            v4_dot(adj_out_l, cols[2]),
            v4_dot(adj_out_l, cols[3]),
        ];
        return (adj_x_l, [0.0; 4], d_cols, 0.0);
    }
    let xc_r = flush_vec4(x_r);
    let y_l = apply_mix_m_v4(xc_l, cols);
    let y_r = apply_mix_m_v4(xc_r, cols);
    let c_open = (0.0..=MAX_MIX_M_MS_COUPLE).contains(&ms_couple);
    let c = clamp_f32_fallback(ms_couple, 0.0, MAX_MIX_M_MS_COUPLE, 0.0);
    let mid = v4_scale(v4_add(y_l, y_r), 0.5);
    let d_ms = if c_open {
        v4_dot(adj_out_l, v4_sub(mid, y_l)) + v4_dot(adj_out_r, v4_sub(mid, y_r))
    } else {
        0.0
    };
    let half_c = 0.5 * c;
    let one_m_hc = 1.0 - half_c;
    let adj_y_l = v4_add(v4_scale(adj_out_l, one_m_hc), v4_scale(adj_out_r, half_c));
    let adj_y_r = v4_add(v4_scale(adj_out_r, one_m_hc), v4_scale(adj_out_l, half_c));
    let d_cols = [
        v4_add(v4_scale(adj_y_l, xc_l[0]), v4_scale(adj_y_r, xc_r[0])),
        v4_add(v4_scale(adj_y_l, xc_l[1]), v4_scale(adj_y_r, xc_r[1])),
        v4_add(v4_scale(adj_y_l, xc_l[2]), v4_scale(adj_y_r, xc_r[2])),
        v4_add(v4_scale(adj_y_l, xc_l[3]), v4_scale(adj_y_r, xc_r[3])),
    ];
    let adj_x_l = [
        v4_dot(adj_y_l, cols[0]),
        v4_dot(adj_y_l, cols[1]),
        v4_dot(adj_y_l, cols[2]),
        v4_dot(adj_y_l, cols[3]),
    ];
    let adj_x_r = [
        v4_dot(adj_y_r, cols[0]),
        v4_dot(adj_y_r, cols[1]),
        v4_dot(adj_y_r, cols[2]),
        v4_dot(adj_y_r, cols[3]),
    ];
    (adj_x_l, adj_x_r, d_cols, d_ms)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn eval_ltv_step_adjoint(
    u: f32,
    s1_prev: f32,
    s2_prev: f32,
    c: &LtvCoeffs,
    lp: &LtvLane,
    adj_lp: f32,
    adj_bp: f32,
    adj_hp: f32,
    psi: [f32; 2],
    has_mod: bool,
) -> ([f32; 2], f32, f32, f32, [f32; 5]) {
    let v3 = u - s2_prev;
    let v1 = c.a1 * s1_prev + c.a2 * v3;
    let adj_v1 = adj_bp - c.k * adj_hp + 2.0 * psi[0];
    let adj_v2 = adj_lp - adj_hp + 2.0 * psi[1];
    let adj_v3 = c.a2 * adj_v1 + c.a3 * adj_v2;
    let adj_u = adj_hp + adj_v3;
    let adj_s1_prev = c.a1 * adj_v1 + c.a2 * adj_v2 - psi[0];
    let adj_s2_prev = adj_v2 - adj_v3 - psi[1];

    let adj_a1 = s1_prev * adj_v1;
    let adj_a2 = v3 * adj_v1 + s1_prev * adj_v2;
    let adj_a3 = v3 * adj_v2;
    let adj_a2_tot = adj_a2 + c.g * adj_a3;
    let adj_a1_tot = adj_a1 + c.g * adj_a2_tot;
    let a1_sq = c.a1 * c.a1;
    let adj_g_eff = c.a2 * adj_a3 + c.a1 * adj_a2_tot - a1_sq * (2.0 * c.g + c.k) * adj_a1_tot;
    let adj_k_eff = -v1 * adj_hp - a1_sq * c.g * adj_a1_tot;

    let g_gate = if c.g_open { adj_g_eff } else { 0.0 };
    let adj_g_base = g_gate * c.g_scale;
    let k_gate = if c.k_open { adj_k_eff } else { 0.0 };
    if !has_mod {
        return (
            [adj_s1_prev, adj_s2_prev],
            adj_u,
            0.0,
            0.0,
            [adj_g_base, k_gate, 0.0, 0.0, 0.0],
        );
    }
    let adj_oct = if c.oct_open {
        g_gate * c.g_eff_raw * core::f32::consts::LN_2
    } else {
        0.0
    };
    let adj_e_from_k = if c.e_pos_open { k_gate * lp.w_k } else { 0.0 };
    (
        [adj_s1_prev, adj_s2_prev],
        adj_u,
        adj_oct * lp.w_g + adj_e_from_k,
        adj_oct * lp.w_p,
        [
            adj_g_base,
            k_gate,
            adj_oct * c.e_c,
            adj_oct * c.p_c,
            k_gate * c.e_pos,
        ],
    )
}

/// Evaluates `strip_lm_fwd_256` deterministically on CPU matching the WGSL kernel.
pub fn run_strip_lm_fwd_cpu(input: &StripLmFwdInput<'_>) -> Result<StripLmFwdOutput, TrainError> {
    let u = &input.uniforms;
    let num_frames = u.num_frames as usize;
    let num_strips = u.num_strips as usize;
    let num_stems = u.num_stems as usize;
    let num_tiles = (u.num_tiles as usize).max(num_frames.div_ceil(TILE_FRAMES));
    if num_frames == 0 || num_strips == 0 || num_stems == 0 {
        return Err(TrainError::InvalidDimensions {
            context: "strip_lm_fwd_256",
            expected: 1,
            actual: 0,
        });
    }
    let stage = u.stage_mode;
    if stage > STRIP_LM_STAGE_L_MODAL_AP {
        return Err(TrainError::InvalidDimensions {
            context: "strip_lm_fwd_256(stage_mode)",
            expected: STRIP_LM_STAGE_L_MODAL_AP as usize,
            actual: stage as usize,
        });
    }

    let total_ss = num_stems * num_strips;
    let is_mono = (u.mode_flags & STRIP_LM_FLAG_MONO_4LANE) != 0;
    let emit_ortho = (u.mode_flags & STRIP_LM_FLAG_EMIT_ORTHO_TAPS) != 0;
    let has_mod = (u.mode_flags & STRIP_LM_FLAG_HAS_MOD_INPUTS) != 0;
    let ch_stride = if is_mono { 1 } else { 2 };
    let taps_stride = if is_mono { 3 } else { 6 };
    let mod_stride = if is_mono { 2 } else { 4 };

    let need_in = match stage {
        STRIP_LM_STAGE_L0_MS_ENTRY => num_stems * num_frames,
        STRIP_LM_STAGE_L_MODAL_AP => total_ss * num_frames,
        _ => total_ss * num_frames * ch_stride,
    };
    if input.inputs.len() < need_in || input.stage_params.len() < total_ss * LM_PARAMS_VEC4_STRIDE {
        return Err(TrainError::InvalidDimensions {
            context: "strip_lm_fwd_256(inputs/params)",
            expected: need_in,
            actual: input.inputs.len(),
        });
    }
    if has_mod && stage != STRIP_LM_STAGE_L_MODAL_AP {
        let need_mod = total_ss * num_frames * mod_stride;
        if input.mod_inputs.len() < need_mod {
            return Err(TrainError::InvalidDimensions {
                context: "strip_lm_fwd_256(mod_inputs)",
                expected: need_mod,
                actual: input.mod_inputs.len(),
            });
        }
    }

    let ckpt_len = total_ss * (num_tiles + 1) * LM_CKPT_VEC4_STRIDE;
    let mut tile_checkpoints = vec![[0.0_f32; 4]; ckpt_len];
    if let Some(init) = input.init_checkpoints {
        let copy_n = init.len().min(ckpt_len);
        tile_checkpoints[..copy_n].copy_from_slice(&init[..copy_n]);
    }
    let out_len = match stage {
        STRIP_LM_STAGE_L4_TERMINAL => total_ss * num_frames * taps_stride,
        STRIP_LM_STAGE_L_MODAL_AP => total_ss * num_frames * if is_mono { 2 } else { 4 },
        _ => total_ss * num_frames * ch_stride,
    };
    let aux_len = if stage == STRIP_LM_STAGE_L_MODAL_AP {
        total_ss * num_frames
    } else if emit_ortho && stage != STRIP_LM_STAGE_L4_TERMINAL {
        total_ss * num_frames * taps_stride
    } else {
        0
    };
    let mut outputs = vec![[0.0_f32; 4]; out_len];
    let mut aux_outputs = vec![[0.0_f32; 4]; aux_len];

    for stem_idx in 0..num_stems {
        for strip_idx in 0..num_strips {
            let ss_idx = stem_idx * num_strips + strip_idx;
            let params = LmParams::load(input.stage_params, ss_idx * LM_PARAMS_VEC4_STRIDE);
            let ckpt_ss_base = ss_idx * (num_tiles + 1) * LM_CKPT_VEC4_STRIDE;
            let mut s1_l = tile_checkpoints[ckpt_ss_base];
            let mut s2_l = tile_checkpoints[ckpt_ss_base + 1];
            let mut s1_r = tile_checkpoints[ckpt_ss_base + 2];
            let mut s2_r = tile_checkpoints[ckpt_ss_base + 3];

            for tile_idx in 0..num_tiles {
                if tile_idx > 0 {
                    let cb = ckpt_ss_base + tile_idx * LM_CKPT_VEC4_STRIDE;
                    tile_checkpoints[cb] = flush_vec4(s1_l);
                    tile_checkpoints[cb + 1] = flush_vec4(s2_l);
                    if !is_mono {
                        tile_checkpoints[cb + 2] = flush_vec4(s1_r);
                        tile_checkpoints[cb + 3] = flush_vec4(s2_r);
                    }
                }
                let f0 = tile_idx * TILE_FRAMES;
                let f1 = (f0 + TILE_FRAMES).min(num_frames);
                for frame_idx in f0..f1 {
                    let ss_frame = ss_idx * num_frames + frame_idx;
                    if stage == STRIP_LM_STAGE_L_MODAL_AP {
                        let up = input.inputs[ss_frame];
                        let mut ul = flush_zero(up[0]);
                        let mut ur = if is_mono { 0.0 } else { flush_zero(up[1]) };
                        let (mut lp_l, mut bp_l, mut lp_r, mut bp_r) =
                            ([0.0; 4], [0.0; 4], [0.0; 4], [0.0; 4]);
                        for j in 0..4 {
                            let g = clamp_f32_fallback(
                                params.g_base[j],
                                MIN_TPT_G,
                                MAX_LTV_TPT_G,
                                MIN_TPT_G,
                            );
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
                            lp_l[j] = flush_zero(v2_l);
                            bp_l[j] = flush_zero(v1_l);
                            ul = flush_zero(ul - (k + k) * v1_l);
                            if !is_mono {
                                let v1_r = a1 * s1_r[j] + a2 * (ur - s2_r[j]);
                                let v2_r = s2_r[j] + a2 * s1_r[j] + a3 * (ur - s2_r[j]);
                                s1_r[j] = flush_zero(2.0 * v1_r - s1_r[j]);
                                s2_r[j] = flush_zero(2.0 * v2_r - s2_r[j]);
                                lp_r[j] = flush_zero(v2_r);
                                bp_r[j] = flush_zero(v1_r);
                                ur = flush_zero(ur - (k + k) * v1_r);
                            }
                        }
                        let ob = ss_frame * if is_mono { 2 } else { 4 };
                        outputs[ob] = lp_l;
                        outputs[ob + 1] = bp_l;
                        if !is_mono {
                            outputs[ob + 2] = lp_r;
                            outputs[ob + 3] = bp_r;
                        }
                        aux_outputs[ss_frame] = [ul, ur, 0.0, 0.0];
                        continue;
                    }

                    let (x_l, x_r) = if stage == STRIP_LM_STAGE_L0_MS_ENTRY {
                        let up = input.inputs[stem_idx * num_frames + frame_idx];
                        project_ms_entry(up[0], up[1], params.w_in_mid, params.w_in_side, is_mono)
                    } else {
                        let ib = ss_frame * ch_stride;
                        (
                            flush_vec4(input.inputs[ib]),
                            if is_mono {
                                [0.0; 4]
                            } else {
                                flush_vec4(input.inputs[ib + 1])
                            },
                        )
                    };
                    let (e_l, e_r, p_l, p_r) = if has_mod {
                        let mb = ss_frame * mod_stride;
                        if is_mono {
                            (
                                input.mod_inputs[mb],
                                [0.0; 4],
                                input.mod_inputs[mb + 1],
                                [0.0; 4],
                            )
                        } else {
                            (
                                input.mod_inputs[mb],
                                input.mod_inputs[mb + 1],
                                input.mod_inputs[mb + 2],
                                input.mod_inputs[mb + 3],
                            )
                        }
                    } else {
                        ([0.0; 4], [0.0; 4], [0.0; 4], [0.0; 4])
                    };

                    let (mut lp_l, mut bp_l, mut hp_l) = ([0.0; 4], [0.0; 4], [0.0; 4]);
                    let (mut lp_r, mut bp_r, mut hp_r) = ([0.0; 4], [0.0; 4], [0.0; 4]);
                    for lane in 0..4 {
                        let lp = params.ltv_lane(lane);
                        let cl = eval_ltv_coeffs(&lp, e_l[lane], p_l[lane]);
                        let v3_l = x_l[lane] - s2_l[lane];
                        let v1_l = cl.a1 * s1_l[lane] + cl.a2 * v3_l;
                        let v2_l = s2_l[lane] + cl.a2 * s1_l[lane] + cl.a3 * v3_l;
                        s1_l[lane] = flush_zero(2.0 * v1_l - s1_l[lane]);
                        s2_l[lane] = flush_zero(2.0 * v2_l - s2_l[lane]);
                        lp_l[lane] = flush_zero(v2_l);
                        bp_l[lane] = flush_zero(v1_l);
                        hp_l[lane] = flush_zero(x_l[lane] - cl.k * v1_l - v2_l);

                        if !is_mono {
                            let cr = eval_ltv_coeffs(&lp, e_r[lane], p_r[lane]);
                            let v3_r = x_r[lane] - s2_r[lane];
                            let v1_r = cr.a1 * s1_r[lane] + cr.a2 * v3_r;
                            let v2_r = s2_r[lane] + cr.a2 * s1_r[lane] + cr.a3 * v3_r;
                            s1_r[lane] = flush_zero(2.0 * v1_r - s1_r[lane]);
                            s2_r[lane] = flush_zero(2.0 * v2_r - s2_r[lane]);
                            lp_r[lane] = flush_zero(v2_r);
                            bp_r[lane] = flush_zero(v1_r);
                            hp_r[lane] = flush_zero(x_r[lane] - cr.k * v1_r - v2_r);
                        }
                    }

                    if stage == STRIP_LM_STAGE_L4_TERMINAL {
                        let ob = ss_frame * taps_stride;
                        outputs[ob] = lp_l;
                        outputs[ob + 1] = bp_l;
                        outputs[ob + 2] = hp_l;
                        if !is_mono {
                            outputs[ob + 3] = lp_r;
                            outputs[ob + 4] = bp_r;
                            outputs[ob + 5] = hp_r;
                        }
                    } else {
                        let yl_l = flush_vec4(v4_add(
                            v4_mul(params.c_u, x_l),
                            v4_add(v4_mul(params.c_lp, lp_l), v4_mul(params.c_bp, bp_l)),
                        ));
                        let ob = ss_frame * ch_stride;
                        if is_mono {
                            outputs[ob] = apply_mix_m_v4(yl_l, &params.m_cols);
                        } else {
                            let yl_r = flush_vec4(v4_add(
                                v4_mul(params.c_u, x_r),
                                v4_add(v4_mul(params.c_lp, lp_r), v4_mul(params.c_bp, bp_r)),
                            ));
                            let (ym_l, ym_r) =
                                apply_mix_m_stereo(yl_l, yl_r, &params.m_cols, params.ms_couple);
                            outputs[ob] = ym_l;
                            outputs[ob + 1] = ym_r;
                        }
                        if emit_ortho {
                            let ab = ss_frame * taps_stride;
                            aux_outputs[ab] = lp_l;
                            aux_outputs[ab + 1] = bp_l;
                            aux_outputs[ab + 2] = hp_l;
                            if !is_mono {
                                aux_outputs[ab + 3] = lp_r;
                                aux_outputs[ab + 4] = bp_r;
                                aux_outputs[ab + 5] = hp_r;
                            }
                        }
                    }
                }
            }

            let ce = ckpt_ss_base + num_tiles * LM_CKPT_VEC4_STRIDE;
            tile_checkpoints[ce] = flush_vec4(s1_l);
            tile_checkpoints[ce + 1] = flush_vec4(s2_l);
            if !is_mono {
                tile_checkpoints[ce + 2] = flush_vec4(s1_r);
                tile_checkpoints[ce + 3] = flush_vec4(s2_r);
            }
        }
    }

    Ok(StripLmFwdOutput {
        tile_checkpoints,
        outputs,
        aux_outputs,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::abi::StripLmUniforms;
    use crate::runner::types::{StripLmAdjInput, reduce_tile_param_grads};

    #[test]
    fn test_strip_lm_cpu_validation_and_mono_parity() {
        let mut p = [[0.0_f32; 4]; LM_PARAMS_VEC4_STRIDE];
        p[lm_param_slots::G_BASE] = [0.12, 0.28, 0.55, 0.95];
        p[lm_param_slots::K_BASE] = [0.85, 1.15, 0.65, 1.4];
        p[lm_param_slots::C_LP] = [0.55, -0.3, 0.45, 0.35];
        p[lm_param_slots::C_BP] = [0.35, 0.45, -0.25, 0.3];
        p[lm_param_slots::C_U] = [0.25, 0.35, 0.2, 0.4];
        p[lm_param_slots::M_COL0] = [1.0, 0.0, 0.0, 0.0];
        p[lm_param_slots::M_COL1] = [0.0, 1.0, 0.0, 0.0];
        p[lm_param_slots::M_COL2] = [0.0, 0.0, 1.0, 0.0];
        p[lm_param_slots::M_COL3] = [0.0, 0.0, 0.0, 1.0];
        p[lm_param_slots::W_IN_MID] = [0.8, -0.35, 0.5, 0.4];
        p[lm_param_slots::W_IN_SIDE] = [0.6, 0.25, -0.45, 0.35];

        let mut inp = vec![[0.0_f32; 4]; 300];
        for (t, v) in inp.iter_mut().enumerate() {
            let s = 0.5 * ((t as f32) * 0.09).sin();
            *v = [s, s, 0.0, 0.0];
        }
        let u_st = StripLmUniforms {
            num_frames: 300,
            num_tiles: 2,
            num_strips: 1,
            num_stems: 1,
            tile_start: 0,
            pass_mode: 0,
            stage_mode: STRIP_LM_STAGE_L0_MS_ENTRY,
            mode_flags: 0,
        };
        let st = run_strip_lm_fwd_cpu(&StripLmFwdInput {
            uniforms: u_st,
            inputs: &inp,
            mod_inputs: &[],
            stage_params: &p,
            init_checkpoints: None,
        })
        .unwrap();
        let mo = run_strip_lm_fwd_cpu(&StripLmFwdInput {
            uniforms: StripLmUniforms {
                mode_flags: STRIP_LM_FLAG_MONO_4LANE,
                ..u_st
            },
            inputs: &inp,
            mod_inputs: &[],
            stage_params: &p,
            init_checkpoints: None,
        })
        .unwrap();
        for t in 0..300 {
            for lane in 0..4 {
                assert_eq!(
                    mo.outputs[t][lane].to_bits(),
                    st.outputs[t * 2][lane].to_bits()
                );
            }
        }
        let up_mo = vec![[0.25, -0.15, 0.3, -0.2]; 300];
        let adj_mo = run_strip_lm_adj_cpu(&StripLmAdjInput {
            uniforms: StripLmUniforms {
                mode_flags: STRIP_LM_FLAG_MONO_4LANE,
                ..u_st
            },
            inputs: &inp,
            mod_inputs: &[],
            stage_params: &p,
            tile_checkpoints: &mo.tile_checkpoints,
            upstream_adjs: &up_mo,
            exit_state_adjs: None,
        })
        .unwrap();
        let reduced = reduce_tile_param_grads(&adj_mo.param_grads, 1, 2, LM_PARAMS_VEC4_STRIDE);
        assert_eq!(reduced.len(), LM_PARAMS_VEC4_STRIDE);
        assert!(reduced[lm_param_slots::G_BASE][0].is_finite());

        assert!(
            run_strip_lm_fwd_cpu(&StripLmFwdInput {
                uniforms: StripLmUniforms {
                    num_frames: 0,
                    ..u_st
                },
                inputs: &[],
                mod_inputs: &[],
                stage_params: &p,
                init_checkpoints: None,
            })
            .is_err()
        );
        // Additional validation guards, L_modal stereo/mono/single-biquad, CELL_LM mod+ortho, and L4 terminal.
        assert!(
            run_strip_lm_fwd_cpu(&StripLmFwdInput {
                uniforms: StripLmUniforms {
                    stage_mode: STRIP_LM_STAGE_L_MODAL_AP + 1,
                    ..u_st
                },
                inputs: &inp,
                mod_inputs: &[],
                stage_params: &p,
                init_checkpoints: None,
            })
            .is_err()
        );
        assert!(
            run_strip_lm_fwd_cpu(&StripLmFwdInput {
                uniforms: u_st,
                inputs: &inp[..4],
                mod_inputs: &[],
                stage_params: &p,
                init_checkpoints: None,
            })
            .is_err()
        );
        assert!(
            run_strip_lm_fwd_cpu(&StripLmFwdInput {
                uniforms: StripLmUniforms {
                    mode_flags: STRIP_LM_FLAG_HAS_MOD_INPUTS,
                    ..u_st
                },
                inputs: &inp,
                mod_inputs: &[],
                stage_params: &p,
                init_checkpoints: None,
            })
            .is_err()
        );
        assert!(
            run_strip_lm_adj_cpu(&StripLmAdjInput {
                uniforms: StripLmUniforms {
                    num_frames: 0,
                    ..u_st
                },
                inputs: &[],
                mod_inputs: &[],
                stage_params: &p,
                tile_checkpoints: &[],
                upstream_adjs: &[],
                exit_state_adjs: None,
            })
            .is_err()
        );
        assert!(
            run_strip_lm_adj_cpu(&StripLmAdjInput {
                uniforms: StripLmUniforms {
                    stage_mode: STRIP_LM_STAGE_L_MODAL_AP,
                    ..u_st
                },
                inputs: &inp,
                mod_inputs: &[],
                stage_params: &p,
                tile_checkpoints: &st.tile_checkpoints,
                upstream_adjs: &[[0.0; 4]; 1500],
                exit_state_adjs: None,
            })
            .is_err()
        );

        let n_sm = 16_usize;
        let in_st = vec![[0.25_f32, -0.15, 0.3, -0.2]; n_sm * 2];
        let in_mo = vec![[0.25_f32, -0.15, 0.3, -0.2]; n_sm];
        let mod_st = vec![[0.1_f32, -0.05, 0.2, 0.0]; n_sm * 4];
        let mod_mo = vec![[0.1_f32, -0.05, 0.2, 0.0]; n_sm * 2];
        let init_c = [[0.02_f32; 4]; LM_CKPT_VEC4_STRIDE];
        let exit_a = [[0.03_f32; 4]; 4];
        p[lm_param_slots::W_G] = [0.2; 4];
        p[lm_param_slots::W_P] = [0.15; 4];
        p[lm_param_slots::W_K] = [0.1; 4];
        p[lm_param_slots::MS_COUPLE] = [0.2, 0.0, 0.0, 0.0];

        // CELL_LM stereo & mono with modulation + ortho taps + init/exit state overrides
        for (is_mo, in_s, mod_s, up_len) in [
            (false, &in_st[..], &mod_st[..], n_sm * 8),
            (true, &in_mo[..], &mod_mo[..], n_sm * 4),
        ] {
            let flags = STRIP_LM_FLAG_HAS_MOD_INPUTS
                | STRIP_LM_FLAG_EMIT_ORTHO_TAPS
                | if is_mo { STRIP_LM_FLAG_MONO_4LANE } else { 0 };
            let u_cell = StripLmUniforms {
                num_frames: n_sm as u32,
                num_tiles: 1,
                num_strips: 1,
                num_stems: 1,
                tile_start: 0,
                pass_mode: 0,
                stage_mode: crate::gpu::abi::STRIP_LM_STAGE_CELL_LM,
                mode_flags: flags,
            };
            let f = run_strip_lm_fwd_cpu(&StripLmFwdInput {
                uniforms: u_cell,
                inputs: in_s,
                mod_inputs: mod_s,
                stage_params: &p,
                init_checkpoints: Some(&init_c),
            })
            .unwrap();
            let a = run_strip_lm_adj_cpu(&StripLmAdjInput {
                uniforms: u_cell,
                inputs: in_s,
                mod_inputs: mod_s,
                stage_params: &p,
                tile_checkpoints: &f.tile_checkpoints,
                upstream_adjs: &vec![[0.1_f32; 4]; up_len],
                exit_state_adjs: Some(&exit_a),
            })
            .unwrap();
            assert!(!a.downstream_adjs.is_empty());
        }

        // L4 terminal stereo & mono
        for (is_mo, in_s, up_len) in [(false, &in_st[..], n_sm * 6), (true, &in_mo[..], n_sm * 3)] {
            let u_l4 = StripLmUniforms {
                num_frames: n_sm as u32,
                num_tiles: 1,
                num_strips: 1,
                num_stems: 1,
                tile_start: 0,
                pass_mode: 0,
                stage_mode: STRIP_LM_STAGE_L4_TERMINAL,
                mode_flags: if is_mo { STRIP_LM_FLAG_MONO_4LANE } else { 0 },
            };
            let f = run_strip_lm_fwd_cpu(&StripLmFwdInput {
                uniforms: u_l4,
                inputs: in_s,
                mod_inputs: &[],
                stage_params: &p,
                init_checkpoints: None,
            })
            .unwrap();
            let a = run_strip_lm_adj_cpu(&StripLmAdjInput {
                uniforms: u_l4,
                inputs: in_s,
                mod_inputs: &[],
                stage_params: &p,
                tile_checkpoints: &f.tile_checkpoints,
                upstream_adjs: &vec![[0.1_f32; 4]; up_len],
                exit_state_adjs: None,
            })
            .unwrap();
            assert!(!a.downstream_adjs.is_empty());
        }

        // L_modal AP-chain stereo & mono (full 4-biquad and single-biquad mode)
        for flags in [
            0_u32,
            STRIP_LM_FLAG_MONO_4LANE,
            crate::gpu::abi::STRIP_LM_FLAG_MODAL_SINGLE_BIQUAD,
        ] {
            let u_mod = StripLmUniforms {
                num_frames: n_sm as u32,
                num_tiles: 1,
                num_strips: 1,
                num_stems: 1,
                tile_start: 0,
                pass_mode: 0,
                stage_mode: STRIP_LM_STAGE_L_MODAL_AP,
                mode_flags: flags,
            };
            let f = run_strip_lm_fwd_cpu(&StripLmFwdInput {
                uniforms: u_mod,
                inputs: &in_mo,
                mod_inputs: &[],
                stage_params: &p,
                init_checkpoints: None,
            })
            .unwrap();
            let up_len = n_sm
                * (if (flags & STRIP_LM_FLAG_MONO_4LANE) != 0 {
                    2
                } else {
                    4
                } + 1);
            let a = run_strip_lm_adj_cpu(&StripLmAdjInput {
                uniforms: u_mod,
                inputs: &in_mo,
                mod_inputs: &[],
                stage_params: &p,
                tile_checkpoints: &f.tile_checkpoints,
                upstream_adjs: &vec![[0.1_f32; 4]; up_len],
                exit_state_adjs: Some(&exit_a),
            })
            .unwrap();
            assert_eq!(a.downstream_adjs.len(), n_sm);
        }
    }
}
