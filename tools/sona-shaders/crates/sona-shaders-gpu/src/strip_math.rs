#![forbid(unsafe_code)]

//! Shared `#![no_std]` SPIR-V / Naga helpers for `SONA v5.0` homogeneous `[L -> M -> D -> S]`
//! strip shaders: panic-free vector accessors, unified LTV `TPT-SVF` coefficient & adjoint math,
//! and stateless `4x4` Atom `M` (`MixM`) helpers (`ADR-0030`,
//! `ref[train.pipeline.webgpu-scans-and-ozaki]`, `ref[dsp.op-m.recurrence.symplectic]`).

use crate::abi::{LM_PARAMS_VEC4_STRIDE, lm_param_slots};
use dnam_kernels::{
    BIASED_INT_MAGIC_F32, IEEE754_F32_ABS_MASK, IEEE754_F32_EXP_BIAS, IEEE754_F32_EXP_MASK,
    IEEE754_F32_MANTISSA_BITS, IEEE754_F32_SIGN_MASK, MAX_LTV_MOD_INPUT, MAX_LTV_OCT_WEIGHT,
    MAX_LTV_TPT_G, MAX_LTV_TPT_K_BASE, MAX_LTV_TPT_K_EFF, MAX_LTV_TPT_W_K, MAX_MIX_M_MS_COUPLE,
    MIN_TPT_G, TptAdjointElem, canonicalize_zero_f32_bits, const_abs_f32, scalar_rcp_ge1_nr2_f32,
};
use spirv_std::glam::Vec4;

// Degree-5 constrained minimax coefficients for `2^f` on `[-0.5, 0.5]` matching
// `dnam_kernels::simd` (`ref[dsp.op-n.polyadaa.midpoint]`).
const EXP2_C2: f32 = 0.240_221_09;
const EXP2_C3: f32 = 0.055_504_11;
const EXP2_C4: f32 = 0.009_675_892;
const EXP2_C5: f32 = 0.001_333_355_8;
const BIASED_INT_MAGIC_I32: i32 = BIASED_INT_MAGIC_F32.to_bits() as i32;

const _: () = assert!(LM_PARAMS_VEC4_STRIDE == 20);
const _: () = assert!(MIN_TPT_G > 0.0 && MAX_LTV_TPT_G == 64.0);
const _: () = assert!(MAX_LTV_TPT_K_BASE == 8.0 && MAX_LTV_TPT_K_EFF == 64.0);
const _: () = assert!(MAX_MIX_M_MS_COUPLE == 2.0);
const _: () = assert!(BIASED_INT_MAGIC_F32.to_bits() == 0x4B40_0000);
const _: () = {
    let f = 0.5_f32;
    let p = 1.0
        + (core::f32::consts::LN_2 + (EXP2_C2 + (EXP2_C3 + (EXP2_C4 + EXP2_C5 * f) * f) * f) * f)
            * f;
    assert!(const_abs_f32(p - core::f32::consts::SQRT_2) < 2.5e-7);
};

/// Pure-IEEE-754 `2^clamp(x, -5.0, 5.0)` for `spirv-unknown-naga-wgsl` (`0-ULP` parity with
/// `dnam_kernels::exp2_clamped5_f32`).
///
/// Extracts the nearest-even integer `k` via `bitcast<i32>` subtraction against
/// `BIASED_INT_MAGIC_F32.to_bits()` rather than `(xc + MAGIC) - MAGIC`, preventing `spirv-opt`
/// algebraic reassociation from cancelling the rounding bias into `f = xc - xc == 0`.
#[inline(always)]
#[must_use]
pub fn exp2_clamped5_gpu(x: f32) -> f32 {
    let x_ge_lo = if x >= -5.0 { x } else { -5.0 };
    let xc = if x_ge_lo <= 5.0 { x_ge_lo } else { 5.0 };
    let k_biased_bits = (xc + BIASED_INT_MAGIC_F32).to_bits();
    let k_i32 = (k_biased_bits as i32).wrapping_sub(BIASED_INT_MAGIC_I32);
    let f = xc - (k_i32 as f32);
    let pow2_k = f32::from_bits(
        k_biased_bits.wrapping_add(IEEE754_F32_EXP_BIAS) << IEEE754_F32_MANTISSA_BITS,
    );
    let poly = EXP2_C4 + EXP2_C5 * f;
    let poly = EXP2_C3 + poly * f;
    let poly = EXP2_C2 + poly * f;
    let poly = core::f32::consts::LN_2 + poly * f;
    let poly = 1.0 + poly * f;
    pow2_k * poly
}

/// Reads lane `lane & 3` of a `Vec4` without array-indexing panic checks.
#[inline(always)]
#[must_use]
pub fn get_lane(v: Vec4, lane: usize) -> f32 {
    match lane & 3 {
        0 => v.x,
        1 => v.y,
        2 => v.z,
        _ => v.w,
    }
}

/// Writes `val` to lane `lane & 3` of a `Vec4` without array-indexing panic checks.
#[inline(always)]
pub fn set_lane(v: &mut Vec4, lane: usize, val: f32) {
    match lane & 3 {
        0 => v.x = val,
        1 => v.y = val,
        2 => v.z = val,
        _ => v.w = val,
    }
}

/// Adds `delta` to lane `lane & 3` of a `Vec4` without array-indexing panic checks.
#[inline(always)]
pub fn add_lane(v: &mut Vec4, lane: usize, delta: f32) {
    match lane & 3 {
        0 => v.x += delta,
        1 => v.y += delta,
        2 => v.z += delta,
        _ => v.w += delta,
    }
}

/// Loads `buf[idx]` cleanly, returning `Vec4::ZERO` when out of bounds.
#[inline(always)]
#[must_use]
pub fn load_vec4(buf: &[Vec4], idx: usize) -> Vec4 {
    if idx < buf.len() {
        buf[idx]
    } else {
        Vec4::ZERO
    }
}

/// Stores `val` at `buf[idx]` cleanly when `idx < buf.len()`.
#[inline(always)]
pub fn store_vec4(buf: &mut [Vec4], idx: usize, val: Vec4) {
    if idx < buf.len() {
        buf[idx] = val;
    }
}

/// Stores `val` at `buf[idx]` cleanly when `idx < buf.len()`.
#[inline(always)]
pub fn store_f32(buf: &mut [f32], idx: usize, val: f32) {
    if idx < buf.len() {
        buf[idx] = val;
    }
}

/// Pure-bitmask finiteness test avoiding `f32::is_finite()` (`OpConstant Inf` fails Naga).
#[inline(always)]
#[must_use]
pub const fn is_finite_bits(x: f32) -> bool {
    (x.to_bits() & IEEE754_F32_EXP_MASK) != IEEE754_F32_EXP_MASK
}

/// Pure-bitmask NaN test avoiding `f32::is_nan()` float comparisons.
#[inline(always)]
#[must_use]
pub const fn is_nan_bits(x: f32) -> bool {
    (x.to_bits() & IEEE754_F32_ABS_MASK) > IEEE754_F32_EXP_MASK
}

/// Value-only inclusive float range check avoiding `RangeInclusive::contains(&f32)` (which
/// materializes a non-logical pointer in SPIR-V logical addressing mode).
#[inline(always)]
#[must_use]
pub const fn in_range_f32(x: f32, lo: f32, hi: f32) -> bool {
    x >= lo && x <= hi
}

/// Value-only inclusive `i32` range check avoiding `RangeInclusive::contains(&i32)` in SPIR-V.
#[inline(always)]
#[must_use]
pub const fn in_range_i32(x: i32, lo: i32, hi: i32) -> bool {
    x >= lo && x <= hi
}

/// Scrubs `NaN`/`±Inf` to `+0.0`, flushes subnormals, and maps `-0.0` to `+0.0`.
#[inline(always)]
#[must_use]
pub const fn flush_zero(x: f32) -> f32 {
    canonicalize_zero_f32_bits(x)
}

/// Scrubs all 4 lanes of a `Vec4`.
#[inline(always)]
#[must_use]
pub fn flush_vec4(v: Vec4) -> Vec4 {
    Vec4::new(
        flush_zero(v.x),
        flush_zero(v.y),
        flush_zero(v.z),
        flush_zero(v.w),
    )
}

/// Panic-free, `OpConstant Inf`-free float clamp (`fallback` on `NaN`).
#[inline(always)]
#[must_use]
pub const fn clamp_f32_fallback(x: f32, lo: f32, hi: f32, fallback: f32) -> f32 {
    let bits = x.to_bits();
    if (bits & IEEE754_F32_EXP_MASK) == IEEE754_F32_EXP_MASK {
        let is_nan = (bits & IEEE754_F32_ABS_MASK) > IEEE754_F32_EXP_MASK;
        if is_nan {
            flush_zero(fallback)
        } else if (bits & IEEE754_F32_SIGN_MASK) != 0 {
            flush_zero(lo)
        } else {
            flush_zero(hi)
        }
    } else if x < lo {
        flush_zero(lo)
    } else if x > hi {
        flush_zero(hi)
    } else {
        flush_zero(x)
    }
}

/// Unpacked `20 x Vec4` parameters for one `(stem, strip)` `L + M` stage.
#[derive(Copy, Clone)]
pub struct LmParamsUnpacked {
    pub g_base: Vec4,
    pub k_base: Vec4,
    pub w_g: Vec4,
    pub w_p: Vec4,
    pub w_k: Vec4,
    pub c_lp: Vec4,
    pub c_bp: Vec4,
    pub c_u: Vec4,
    pub m_cols: [Vec4; 4],
    pub ms_couple: f32,
    pub w_in_mid: Vec4,
    pub w_in_side: Vec4,
    pub w_hwy_mid: Vec4,
    pub w_hwy_side: Vec4,
    pub w_vt_mid: Vec4,
    pub w_vt_side: Vec4,
}

impl LmParamsUnpacked {
    /// Loads all `20` `Vec4` slots starting at `stage_params[base + 0..20]`.
    #[inline]
    #[must_use]
    pub fn load(stage_params: &[Vec4], base: usize) -> Self {
        Self {
            g_base: load_vec4(stage_params, base + lm_param_slots::G_BASE),
            k_base: load_vec4(stage_params, base + lm_param_slots::K_BASE),
            w_g: load_vec4(stage_params, base + lm_param_slots::W_G),
            w_p: load_vec4(stage_params, base + lm_param_slots::W_P),
            w_k: load_vec4(stage_params, base + lm_param_slots::W_K),
            c_lp: load_vec4(stage_params, base + lm_param_slots::C_LP),
            c_bp: load_vec4(stage_params, base + lm_param_slots::C_BP),
            c_u: load_vec4(stage_params, base + lm_param_slots::C_U),
            m_cols: [
                load_vec4(stage_params, base + lm_param_slots::M_COL0),
                load_vec4(stage_params, base + lm_param_slots::M_COL1),
                load_vec4(stage_params, base + lm_param_slots::M_COL2),
                load_vec4(stage_params, base + lm_param_slots::M_COL3),
            ],
            ms_couple: load_vec4(stage_params, base + lm_param_slots::MS_COUPLE).x,
            w_in_mid: load_vec4(stage_params, base + lm_param_slots::W_IN_MID),
            w_in_side: load_vec4(stage_params, base + lm_param_slots::W_IN_SIDE),
            w_hwy_mid: load_vec4(stage_params, base + lm_param_slots::W_HWY_MID),
            w_hwy_side: load_vec4(stage_params, base + lm_param_slots::W_HWY_SIDE),
            w_vt_mid: load_vec4(stage_params, base + lm_param_slots::W_VT_MID),
            w_vt_side: load_vec4(stage_params, base + lm_param_slots::W_VT_SIDE),
        }
    }

    /// Extracts clamped scalar LTV `TPT-SVF` lane parameters for `lane in 0..4`.
    #[inline(always)]
    #[must_use]
    pub fn ltv_lane(&self, lane: usize) -> LtvLaneParams {
        LtvLaneParams {
            g_base: clamp_f32_fallback(
                get_lane(self.g_base, lane),
                MIN_TPT_G,
                MAX_LTV_TPT_G,
                MIN_TPT_G,
            ),
            k_base: clamp_f32_fallback(get_lane(self.k_base, lane), 0.0, MAX_LTV_TPT_K_BASE, 0.0),
            w_g: clamp_f32_fallback(
                get_lane(self.w_g, lane),
                -MAX_LTV_OCT_WEIGHT,
                MAX_LTV_OCT_WEIGHT,
                0.0,
            ),
            w_p: clamp_f32_fallback(
                get_lane(self.w_p, lane),
                -MAX_LTV_OCT_WEIGHT,
                MAX_LTV_OCT_WEIGHT,
                0.0,
            ),
            w_k: clamp_f32_fallback(get_lane(self.w_k, lane), 0.0, MAX_LTV_TPT_W_K, 0.0),
        }
    }
}

/// Clamped scalar parameters for one LTV `TPT-SVF` lane.
#[derive(Copy, Clone)]
pub struct LtvLaneParams {
    pub g_base: f32,
    pub k_base: f32,
    pub w_g: f32,
    pub w_p: f32,
    pub w_k: f32,
}

impl LtvLaneParams {
    /// Returns `true` when audio-rate LTV modulation weights are all identically zero.
    #[inline(always)]
    #[must_use]
    pub fn is_lti(&self) -> bool {
        self.w_g == 0.0 && self.w_p == 0.0 && self.w_k == 0.0
    }
}

/// Evaluated audio-rate LTV `TPT-SVF` coefficients and clamp-domain openness flags for one sample.
#[derive(Copy, Clone)]
pub struct LtvStepCoeffs {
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

/// Evaluates audio-rate LTV `TPT-SVF` coefficients matching `dnam_kernels::eval_tpt_svf_ltv_coeffs_vec4`
/// (`0 FDIV`, `0 FSQRT`, `0 libm`, unconditionally passive `||A_tpt||_2 <= 1`).
#[inline(always)]
#[must_use]
pub fn eval_ltv_step_coeffs(lp: &LtvLaneParams, e_prev: f32, p_carrier: f32) -> LtvStepCoeffs {
    let e_c = clamp_f32_fallback(e_prev, -MAX_LTV_MOD_INPUT, MAX_LTV_MOD_INPUT, 0.0);
    let p_c = clamp_f32_fallback(p_carrier, -MAX_LTV_MOD_INPUT, MAX_LTV_MOD_INPUT, 0.0);

    let oct_raw = lp.w_g * e_c + lp.w_p * p_c;
    let oct_open = in_range_f32(oct_raw, -5.0, 5.0);
    let g_scale = exp2_clamped5_gpu(oct_raw);
    let g_eff_raw = lp.g_base * g_scale;
    let g_open = in_range_f32(g_eff_raw, MIN_TPT_G, MAX_LTV_TPT_G);
    let g = clamp_f32_fallback(g_eff_raw, MIN_TPT_G, MAX_LTV_TPT_G, MIN_TPT_G);

    let e_pos_open = e_c > 0.0;
    let e_pos = if e_pos_open { e_c } else { 0.0 };
    let k_eff_raw = lp.k_base + lp.w_k * e_pos;
    let k_open = in_range_f32(k_eff_raw, 0.0, MAX_LTV_TPT_K_EFF);
    let k = clamp_f32_fallback(k_eff_raw, 0.0, MAX_LTV_TPT_K_EFF, 0.0);

    let a1 = scalar_rcp_ge1_nr2_f32(1.0 + g * (g + k));
    let a2 = g * a1;
    let a3 = g * a2;
    LtvStepCoeffs {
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

/// Evaluates stateless `4x4` Atom `M` intra-channel mix `y = M * x` matching `dnam_kernels::step_mix_m_vec4`.
#[inline(always)]
#[must_use]
pub fn apply_mix_m_vec4(x: Vec4, cols: &[Vec4; 4]) -> Vec4 {
    let x_c = flush_vec4(x);
    let p01 = cols[0] * x_c.x + cols[1] * x_c.y;
    let p23 = cols[2] * x_c.z + cols[3] * x_c.w;
    flush_vec4(p01 + p23)
}

/// Applies stateless `4x4` Atom `M` + voltage-normalized `ms_couple` stereo coupling matching
/// `dnam_kernels::step_mix_m_stereo8` (`0-ULP` mono parity when `ms_couple <= 0.0`).
#[inline(always)]
#[must_use]
pub fn apply_mix_m_stereo(x_l: Vec4, x_r: Vec4, cols: &[Vec4; 4], ms_couple: f32) -> (Vec4, Vec4) {
    let y_l = apply_mix_m_vec4(x_l, cols);
    let y_r = apply_mix_m_vec4(x_r, cols);
    let c = clamp_f32_fallback(ms_couple, 0.0, MAX_MIX_M_MS_COUPLE, 0.0);
    if c <= 0.0 {
        return (y_l, y_r);
    }
    let mid = (y_l + y_r) * 0.5;
    let out_l = flush_vec4(y_l + (mid - y_l) * c);
    let out_r = flush_vec4(y_r + (mid - y_r) * c);
    (out_l, out_r)
}

/// Causal 3-source voltage-normalized Mid/Side Strip-Highway `L_0` entry projection
/// `(u_in, s_core_<t, v_T) -> (x_L, x_R)` matching `dnam_kernels::project_ms_strip_highway_stereo8`
/// and `project_mono_strip_highway_vec4` (`0-ULP` centered mono parity, `REQ-7.4`).
#[inline(always)]
#[must_use]
pub fn project_highway_ms_entry(
    in_v0: Vec4,
    in_v1: Vec4,
    params: &LmParamsUnpacked,
    is_mono: bool,
) -> (Vec4, Vec4) {
    if is_mono {
        let u = flush_zero(in_v0.x);
        let s = flush_zero(in_v0.y);
        let v = flush_zero(in_v0.z);
        let x = flush_vec4((params.w_in_mid * u + params.w_hwy_mid * s) + params.w_vt_mid * v);
        return (x, x);
    }
    let ul = flush_zero(in_v0.x);
    let ur = flush_zero(in_v0.y);
    let sl = flush_zero(in_v0.z);
    let sr = flush_zero(in_v0.w);
    let vl = flush_zero(in_v1.x);
    let vr = flush_zero(in_v1.y);

    let u_mid = 0.5 * (ul + ur);
    let u_side = 0.5 * (ul - ur);
    let s_mid = 0.5 * (sl + sr);
    let s_side = 0.5 * (sl - sr);
    let v_mid = 0.5 * (vl + vr);
    let v_side = 0.5 * (vl - vr);

    let mid_sum = (params.w_in_mid * u_mid + params.w_hwy_mid * s_mid) + params.w_vt_mid * v_mid;
    let side_sum =
        (params.w_in_side * u_side + params.w_hwy_side * s_side) + params.w_vt_side * v_side;
    let x_l = flush_vec4(mid_sum + side_sum);
    let x_r = flush_vec4(mid_sum - side_sum);
    (x_l, x_r)
}

/// Exact reverse-mode sensitivities of [`project_highway_ms_entry`].
#[derive(Copy, Clone)]
pub struct HighwayIngressGrads {
    pub adj_in_v0: Vec4,
    pub adj_in_v1: Vec4,
    pub d_w_in_mid: Vec4,
    pub d_w_in_side: Vec4,
    pub d_w_hwy_mid: Vec4,
    pub d_w_hwy_side: Vec4,
    pub d_w_vt_mid: Vec4,
    pub d_w_vt_side: Vec4,
}

/// Pulls `(adj_x_l, adj_x_r)` back through [`project_highway_ms_entry`].
#[inline(always)]
#[must_use]
pub fn backprop_highway_ms_entry(
    in_v0: Vec4,
    in_v1: Vec4,
    params: &LmParamsUnpacked,
    adj_x_l: Vec4,
    adj_x_r: Vec4,
    is_mono: bool,
) -> HighwayIngressGrads {
    if is_mono {
        let u = flush_zero(in_v0.x);
        let s = flush_zero(in_v0.y);
        let v = flush_zero(in_v0.z);
        return HighwayIngressGrads {
            adj_in_v0: Vec4::new(
                flush_zero(adj_x_l.dot(params.w_in_mid)),
                flush_zero(adj_x_l.dot(params.w_hwy_mid)),
                flush_zero(adj_x_l.dot(params.w_vt_mid)),
                0.0,
            ),
            adj_in_v1: Vec4::ZERO,
            d_w_in_mid: adj_x_l * u,
            d_w_in_side: Vec4::ZERO,
            d_w_hwy_mid: adj_x_l * s,
            d_w_hwy_side: Vec4::ZERO,
            d_w_vt_mid: adj_x_l * v,
            d_w_vt_side: Vec4::ZERO,
        };
    }

    let ul = flush_zero(in_v0.x);
    let ur = flush_zero(in_v0.y);
    let sl = flush_zero(in_v0.z);
    let sr = flush_zero(in_v0.w);
    let vl = flush_zero(in_v1.x);
    let vr = flush_zero(in_v1.y);

    let u_mid = 0.5 * (ul + ur);
    let u_side = 0.5 * (ul - ur);
    let s_mid = 0.5 * (sl + sr);
    let s_side = 0.5 * (sl - sr);
    let v_mid = 0.5 * (vl + vr);
    let v_side = 0.5 * (vl - vr);

    let sum_x = adj_x_l + adj_x_r;
    let dif_x = adj_x_l - adj_x_r;
    let adj_um = sum_x.dot(params.w_in_mid);
    let adj_us = dif_x.dot(params.w_in_side);
    let adj_sm = sum_x.dot(params.w_hwy_mid);
    let adj_ss = dif_x.dot(params.w_hwy_side);
    let adj_vm = sum_x.dot(params.w_vt_mid);
    let adj_vs = dif_x.dot(params.w_vt_side);

    HighwayIngressGrads {
        adj_in_v0: Vec4::new(
            flush_zero(0.5 * (adj_um + adj_us)),
            flush_zero(0.5 * (adj_um - adj_us)),
            flush_zero(0.5 * (adj_sm + adj_ss)),
            flush_zero(0.5 * (adj_sm - adj_ss)),
        ),
        adj_in_v1: Vec4::new(
            flush_zero(0.5 * (adj_vm + adj_vs)),
            flush_zero(0.5 * (adj_vm - adj_vs)),
            0.0,
            0.0,
        ),
        d_w_in_mid: sum_x * u_mid,
        d_w_in_side: dif_x * u_side,
        d_w_hwy_mid: sum_x * s_mid,
        d_w_hwy_side: dif_x * s_side,
        d_w_vt_mid: sum_x * v_mid,
        d_w_vt_side: dif_x * v_side,
    }
}

/// Builds one reverse-time `2x2` `TPT-SVF` adjoint scan element `(A_t^T, g_direct)` matching
/// `dnam_kernels::eval_tpt_svf_ltv_step_adjoint`.
#[inline(always)]
#[must_use]
pub fn build_tpt_adj_elem(
    a1: f32,
    a2: f32,
    a3: f32,
    k: f32,
    adj_lp: f32,
    adj_bp: f32,
    adj_hp: f32,
) -> TptAdjointElem {
    let two_a2 = a2 + a2;
    let two_a3 = a3 + a3;
    let adj_v1 = adj_bp - k * adj_hp;
    let adj_v2 = adj_lp - adj_hp;
    let adj_v3 = a2 * adj_v1 + a3 * adj_v2;
    TptAdjointElem {
        t00: (a1 + a1) - 1.0,
        t01: two_a2,
        t10: -two_a2,
        t11: 1.0 - two_a3,
        g0: a1 * adj_v1 + a2 * adj_v2,
        g1: adj_v2 - adj_v3,
    }
}

/// Exact scalar reverse-mode sensitivities of one LTV `TPT-SVF` sample.
#[derive(Copy, Clone)]
pub struct LtvStepGrads {
    pub adj_u: f32,
    pub adj_e_prev: f32,
    pub adj_p_carrier: f32,
    pub adj_g_base: f32,
    pub adj_k_base: f32,
    pub adj_w_g: f32,
    pub adj_w_p: f32,
    pub adj_w_k: f32,
}

/// Evaluates exact zero-`FDIV` reverse-mode gradients of one LTV `TPT-SVF` sample given resolved
/// future state adjoint `psi = [adj_s1_next, adj_s2_next]`, matching
/// `dnam_kernels::eval_tpt_svf_ltv_step_adjoint`.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
#[must_use]
pub fn eval_ltv_step_adjoint_from_coeffs(
    u: f32,
    s1_prev: f32,
    s2_prev: f32,
    c: &LtvStepCoeffs,
    lp: &LtvLaneParams,
    adj_lp: f32,
    adj_bp: f32,
    adj_hp: f32,
    psi: [f32; 2],
    has_mod: bool,
) -> LtvStepGrads {
    let v3 = u - s2_prev;
    let v1 = c.a1 * s1_prev + c.a2 * v3;

    let adj_v1 = adj_bp - c.k * adj_hp + 2.0 * psi[0];
    let adj_v2 = adj_lp - adj_hp + 2.0 * psi[1];
    let adj_v3 = c.a2 * adj_v1 + c.a3 * adj_v2;
    let adj_u = adj_hp + adj_v3;

    let adj_a1 = s1_prev * adj_v1;
    let adj_a2 = v3 * adj_v1 + s1_prev * adj_v2;
    let adj_a3 = v3 * adj_v2;

    let adj_a2_tot = adj_a2 + c.g * adj_a3;
    let adj_a1_tot = adj_a1 + c.g * adj_a2_tot;
    let a1_sq = c.a1 * c.a1;
    let da1_dg = -a1_sq * (2.0 * c.g + c.k);
    let da1_dk = -a1_sq * c.g;

    let adj_g_eff = c.a2 * adj_a3 + c.a1 * adj_a2_tot + da1_dg * adj_a1_tot;
    let adj_k_eff = -v1 * adj_hp + da1_dk * adj_a1_tot;

    let g_gate = if c.g_open { adj_g_eff } else { 0.0 };
    let adj_g_base = g_gate * c.g_scale;
    let k_gate = if c.k_open { adj_k_eff } else { 0.0 };
    let adj_k_base = k_gate;

    if !has_mod {
        return LtvStepGrads {
            adj_u,
            adj_e_prev: 0.0,
            adj_p_carrier: 0.0,
            adj_g_base,
            adj_k_base,
            adj_w_g: 0.0,
            adj_w_p: 0.0,
            adj_w_k: 0.0,
        };
    }

    let adj_oct = if c.oct_open {
        g_gate * c.g_eff_raw * core::f32::consts::LN_2
    } else {
        0.0
    };
    let adj_e_from_k = if c.e_pos_open { k_gate * lp.w_k } else { 0.0 };

    LtvStepGrads {
        adj_u,
        adj_e_prev: adj_oct * lp.w_g + adj_e_from_k,
        adj_p_carrier: adj_oct * lp.w_p,
        adj_g_base,
        adj_k_base,
        adj_w_g: adj_oct * c.e_c,
        adj_w_p: adj_oct * c.p_c,
        adj_w_k: k_gate * c.e_pos,
    }
}

/// Pulls `(adj_out_l, adj_out_r)` back through stateless `4x4` `MixM` + voltage-normalized
/// `ms_couple`, returning `(adj_x_l, adj_x_r, d_m_cols, d_ms_couple)`.
#[inline]
#[must_use]
pub fn backprop_mix_m_stereo(
    x_l: Vec4,
    x_r: Vec4,
    cols: &[Vec4; 4],
    ms_couple: f32,
    adj_out_l: Vec4,
    adj_out_r: Vec4,
    is_mono: bool,
) -> (Vec4, Vec4, [Vec4; 4], f32) {
    let xc_l = flush_vec4(x_l);
    if is_mono {
        let d_cols = [
            adj_out_l * xc_l.x,
            adj_out_l * xc_l.y,
            adj_out_l * xc_l.z,
            adj_out_l * xc_l.w,
        ];
        let adj_x_l = Vec4::new(
            adj_out_l.dot(cols[0]),
            adj_out_l.dot(cols[1]),
            adj_out_l.dot(cols[2]),
            adj_out_l.dot(cols[3]),
        );
        return (adj_x_l, Vec4::ZERO, d_cols, 0.0);
    }

    let xc_r = flush_vec4(x_r);
    let y_l = apply_mix_m_vec4(xc_l, cols);
    let y_r = apply_mix_m_vec4(xc_r, cols);
    let c_open = in_range_f32(ms_couple, 0.0, MAX_MIX_M_MS_COUPLE);
    let c = clamp_f32_fallback(ms_couple, 0.0, MAX_MIX_M_MS_COUPLE, 0.0);
    let mid = (y_l + y_r) * 0.5;
    let d_ms = if c_open {
        adj_out_l.dot(mid - y_l) + adj_out_r.dot(mid - y_r)
    } else {
        0.0
    };
    let half_c = 0.5 * c;
    let one_m_hc = 1.0 - half_c;
    let adj_y_l = adj_out_l * one_m_hc + adj_out_r * half_c;
    let adj_y_r = adj_out_r * one_m_hc + adj_out_l * half_c;

    let d_cols = [
        adj_y_l * xc_l.x + adj_y_r * xc_r.x,
        adj_y_l * xc_l.y + adj_y_r * xc_r.y,
        adj_y_l * xc_l.z + adj_y_r * xc_r.z,
        adj_y_l * xc_l.w + adj_y_r * xc_r.w,
    ];
    let adj_x_l = Vec4::new(
        adj_y_l.dot(cols[0]),
        adj_y_l.dot(cols[1]),
        adj_y_l.dot(cols[2]),
        adj_y_l.dot(cols[3]),
    );
    let adj_x_r = Vec4::new(
        adj_y_r.dot(cols[0]),
        adj_y_r.dot(cols[1]),
        adj_y_r.dot(cols[2]),
        adj_y_r.dot(cols[3]),
    );
    (adj_x_l, adj_x_r, d_cols, d_ms)
}
