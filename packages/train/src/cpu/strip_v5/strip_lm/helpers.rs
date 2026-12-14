//! Parameter loading, causal 3-source Strip-Highway M/S entry projection & VJP, LTV `TPT-SVF`
//! coefficient evaluation & step adjoint, and contractive `MixM` helpers for `strip_lm`.

use dnam_kernels::{
    MAX_LTV_MOD_INPUT, MAX_LTV_OCT_WEIGHT, MAX_LTV_TPT_G, MAX_LTV_TPT_K_BASE, MAX_LTV_TPT_K_EFF,
    MAX_LTV_TPT_W_K, MAX_MIX_M_MS_COUPLE, MIN_TPT_G, exp2_clamped5_f32, scalar_rcp_ge1_nr2_f32,
};

use super::super::{
    clamp_f32_fallback, flush_vec4, flush_zero, load_v4, v4_add, v4_dot, v4_scale, v4_sub,
};
use crate::gpu::abi::lm_param_slots;

#[derive(Clone, Copy)]
pub(in crate::cpu::strip_v5::strip_lm) struct LmParams {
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
    pub w_hwy_mid: [f32; 4],
    pub w_hwy_side: [f32; 4],
    pub w_vt_mid: [f32; 4],
    pub w_vt_side: [f32; 4],
}

impl LmParams {
    pub(in crate::cpu::strip_v5::strip_lm) fn load(params: &[[f32; 4]], base: usize) -> Self {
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
            w_hwy_mid: load_v4(params, base + lm_param_slots::W_HWY_MID),
            w_hwy_side: load_v4(params, base + lm_param_slots::W_HWY_SIDE),
            w_vt_mid: load_v4(params, base + lm_param_slots::W_VT_MID),
            w_vt_side: load_v4(params, base + lm_param_slots::W_VT_SIDE),
        }
    }

    pub(in crate::cpu::strip_v5::strip_lm) fn ltv_lane(&self, lane: usize) -> LtvLane {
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
pub(in crate::cpu::strip_v5::strip_lm) struct LtvLane {
    pub g_base: f32,
    pub k_base: f32,
    pub w_g: f32,
    pub w_p: f32,
    pub w_k: f32,
}

#[derive(Clone, Copy)]
pub(in crate::cpu::strip_v5::strip_lm) struct LtvCoeffs {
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

pub(in crate::cpu::strip_v5::strip_lm) fn eval_ltv_coeffs(
    lp: &LtvLane,
    e_prev: f32,
    p_carrier: f32,
) -> LtvCoeffs {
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

pub(in crate::cpu::strip_v5::strip_lm) struct HighwayEntryGrads {
    pub adj_in_v0: [f32; 4],
    pub adj_in_v1: [f32; 4],
    pub d_w_in_mid: [f32; 4],
    pub d_w_in_side: [f32; 4],
    pub d_w_hwy_mid: [f32; 4],
    pub d_w_hwy_side: [f32; 4],
    pub d_w_vt_mid: [f32; 4],
    pub d_w_vt_side: [f32; 4],
}

pub(in crate::cpu::strip_v5::strip_lm) fn project_highway_ms_entry(
    in_v0: [f32; 4],
    in_v1: [f32; 4],
    params: &LmParams,
    is_mono: bool,
) -> ([f32; 4], [f32; 4]) {
    if is_mono {
        let u = flush_zero(in_v0[0]);
        let s = flush_zero(in_v0[1]);
        let v = flush_zero(in_v0[2]);
        let x = flush_vec4(v4_add(
            v4_add(v4_scale(params.w_in_mid, u), v4_scale(params.w_hwy_mid, s)),
            v4_scale(params.w_vt_mid, v),
        ));
        return (x, x);
    }
    let ul = flush_zero(in_v0[0]);
    let ur = flush_zero(in_v0[1]);
    let sl = flush_zero(in_v0[2]);
    let sr = flush_zero(in_v0[3]);
    let vl = flush_zero(in_v1[0]);
    let vr = flush_zero(in_v1[1]);

    let u_mid = 0.5 * (ul + ur);
    let u_side = 0.5 * (ul - ur);
    let s_mid = 0.5 * (sl + sr);
    let s_side = 0.5 * (sl - sr);
    let v_mid = 0.5 * (vl + vr);
    let v_side = 0.5 * (vl - vr);

    let mid_sum = v4_add(
        v4_add(
            v4_scale(params.w_in_mid, u_mid),
            v4_scale(params.w_hwy_mid, s_mid),
        ),
        v4_scale(params.w_vt_mid, v_mid),
    );
    let side_sum = v4_add(
        v4_add(
            v4_scale(params.w_in_side, u_side),
            v4_scale(params.w_hwy_side, s_side),
        ),
        v4_scale(params.w_vt_side, v_side),
    );
    (
        flush_vec4(v4_add(mid_sum, side_sum)),
        flush_vec4(v4_sub(mid_sum, side_sum)),
    )
}

pub(in crate::cpu::strip_v5::strip_lm) fn backprop_highway_ms_entry(
    in_v0: [f32; 4],
    in_v1: [f32; 4],
    params: &LmParams,
    adj_x_l: [f32; 4],
    adj_x_r: [f32; 4],
    is_mono: bool,
) -> HighwayEntryGrads {
    if is_mono {
        let u = flush_zero(in_v0[0]);
        let s = flush_zero(in_v0[1]);
        let v = flush_zero(in_v0[2]);
        return HighwayEntryGrads {
            adj_in_v0: [
                flush_zero(v4_dot(adj_x_l, params.w_in_mid)),
                flush_zero(v4_dot(adj_x_l, params.w_hwy_mid)),
                flush_zero(v4_dot(adj_x_l, params.w_vt_mid)),
                0.0,
            ],
            adj_in_v1: [0.0; 4],
            d_w_in_mid: v4_scale(adj_x_l, u),
            d_w_in_side: [0.0; 4],
            d_w_hwy_mid: v4_scale(adj_x_l, s),
            d_w_hwy_side: [0.0; 4],
            d_w_vt_mid: v4_scale(adj_x_l, v),
            d_w_vt_side: [0.0; 4],
        };
    }
    let ul = flush_zero(in_v0[0]);
    let ur = flush_zero(in_v0[1]);
    let sl = flush_zero(in_v0[2]);
    let sr = flush_zero(in_v0[3]);
    let vl = flush_zero(in_v1[0]);
    let vr = flush_zero(in_v1[1]);

    let u_mid = 0.5 * (ul + ur);
    let u_side = 0.5 * (ul - ur);
    let s_mid = 0.5 * (sl + sr);
    let s_side = 0.5 * (sl - sr);
    let v_mid = 0.5 * (vl + vr);
    let v_side = 0.5 * (vl - vr);

    let sum_x = v4_add(adj_x_l, adj_x_r);
    let dif_x = v4_sub(adj_x_l, adj_x_r);
    let adj_um = v4_dot(sum_x, params.w_in_mid);
    let adj_us = v4_dot(dif_x, params.w_in_side);
    let adj_sm = v4_dot(sum_x, params.w_hwy_mid);
    let adj_ss = v4_dot(dif_x, params.w_hwy_side);
    let adj_vm = v4_dot(sum_x, params.w_vt_mid);
    let adj_vs = v4_dot(dif_x, params.w_vt_side);

    HighwayEntryGrads {
        adj_in_v0: [
            flush_zero(0.5 * (adj_um + adj_us)),
            flush_zero(0.5 * (adj_um - adj_us)),
            flush_zero(0.5 * (adj_sm + adj_ss)),
            flush_zero(0.5 * (adj_sm - adj_ss)),
        ],
        adj_in_v1: [
            flush_zero(0.5 * (adj_vm + adj_vs)),
            flush_zero(0.5 * (adj_vm - adj_vs)),
            0.0,
            0.0,
        ],
        d_w_in_mid: v4_scale(sum_x, u_mid),
        d_w_in_side: v4_scale(dif_x, u_side),
        d_w_hwy_mid: v4_scale(sum_x, s_mid),
        d_w_hwy_side: v4_scale(dif_x, s_side),
        d_w_vt_mid: v4_scale(sum_x, v_mid),
        d_w_vt_side: v4_scale(dif_x, v_side),
    }
}

pub(in crate::cpu::strip_v5::strip_lm) fn apply_mix_m_v4(
    x: [f32; 4],
    cols: &[[f32; 4]; 4],
) -> [f32; 4] {
    let xc = flush_vec4(x);
    let p01 = v4_add(v4_scale(cols[0], xc[0]), v4_scale(cols[1], xc[1]));
    let p23 = v4_add(v4_scale(cols[2], xc[2]), v4_scale(cols[3], xc[3]));
    flush_vec4(v4_add(p01, p23))
}

pub(in crate::cpu::strip_v5::strip_lm) fn apply_mix_m_stereo(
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

pub(in crate::cpu::strip_v5::strip_lm) fn backprop_mix_m_stereo(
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
pub(in crate::cpu::strip_v5::strip_lm) fn eval_ltv_step_adjoint(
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
