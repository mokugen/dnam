#![forbid(unsafe_code)]

//! Shared `#![no_std]` SPIR-V / Naga helpers for `SONA v5.0` fused Atom `D` (1-pole signed leaky
//! flux + rectified ballistics + vertical `stereo_link` + bidirectional `0-FDIV`
//! `UnifiedLogKneeVca` + `P -> D` AM + `b_dyn * e`) and Atom `S` (`AlgADAA1(4096, NR3)` +
//! optional $C^2$ wavefolder + zero-DC `g_even` + delay-matched `lin_mix`; `ADR-0030`,
//! `ref[train.pipeline.webgpu-scans-and-ozaki]`, `ref[arch.operators.differentiability]`).

use crate::abi::{DS_PARAMS_VEC4_STRIDE, ds_param_slots};
use crate::strip_math::{
    clamp_f32_fallback, exp2_clamped5_gpu, flush_zero, get_lane, in_range_i32, is_finite_bits,
    is_nan_bits, load_vec4,
};
use dnam_kernels::{
    DYN_D_SAFETY_RAIL, FAST_LOG2_CEIL, FAST_LOG2_FLOOR, IEEE754_F32_EXP_ALL_ONES,
    IEEE754_F32_EXP_BIAS, IEEE754_F32_EXP_MASK, IEEE754_F32_MANTISSA_BITS,
    IEEE754_F32_MANTISSA_MASK, IEEE754_F32_ONE_BITS, LOG_VCA_MAX_C_KNEE, LOG_VCA_MAX_ENV,
    LOG_VCA_MAX_OCT, LOG_VCA_MIN_C_KNEE, LOG_VCA_MIN_OCT, MAX_ALG_R, MAX_DYN_D_B_DYN,
    MAX_DYN_D_BETA, MAX_DYN_D_CARRIER, MAX_DYN_D_W_P, MAX_PARALRU_R_F32, MAX_SHAPE_S_DRIVE,
    MAX_SHAPE_S_G_EVEN, MAX_SHAPE_S_HYST_ETA, MAX_SHAPE_S_HYST_RHO, SHAPE_S_SAFETY_RAIL,
    const_abs_f32, const_f32_pow2, eval_alg_adaa1_backward_f32, eval_alg_adaa1_f32,
    eval_c2_wf_odd_val_and_deriv_f32, scrub_clamped_alg_endpoint_f32, soft_rect_quartic_f32,
};
use spirv_std::glam::Vec4;

// Degree-4 Chebyshev minimax log2(1 + f) polynomial coefficients matching `dnam_kernels::simd::log_vca`.
const LOG2_A0: f32 = 0.440_780_8;
const LOG2_A1: f32 = -0.242_669_46;
const LOG2_A2: f32 = 0.081_615_74;

const _: () = assert!(DS_PARAMS_VEC4_STRIDE == 20);
const _: () = assert!(DYN_D_SAFETY_RAIL == 1.0e9 && SHAPE_S_SAFETY_RAIL >= 100.0);

/// Unpacked `20 x Vec4` parameters for one `(stem, strip)` `D + S` cell.
#[derive(Copy, Clone)]
pub struct DsParamsUnpacked {
    pub alpha: Vec4,
    pub beta_signed: Vec4,
    pub beta_rect: Vec4,
    pub stereo_link: Vec4,
    pub vca_theta_lin: Vec4,
    pub vca_c_knee: Vec4,
    pub vca_l_scale: Vec4,
    pub vca_slope: Vec4,
    pub vca_b_makeup: Vec4,
    pub w_p: Vec4,
    pub b_dyn: Vec4,
    pub s_drive: Vec4,
    pub s_g_even: Vec4,
    pub s_wf_mix: Vec4,
    pub s_lin_mix: Vec4,
    pub delta_alpha: Vec4,
    pub s_hyst_rho: Vec4,
    pub s_hyst_eta: Vec4,
    pub s_alpha_demag: Vec4,
}

/// Clamped scalar parameters for one `D + S` lane.
#[derive(Copy, Clone)]
pub struct DsLaneParams {
    pub alpha: f32,
    pub delta_alpha: f32,
    pub beta_signed: f32,
    pub beta_rect: f32,
    pub stereo_link: f32,
    pub theta_lin: f32,
    pub c_knee: f32,
    pub l_scale: f32,
    pub slope: f32,
    pub b_makeup: f32,
    pub w_p: f32,
    pub b_dyn: f32,
    pub drive: f32,
    pub g_even: f32,
    pub wf_mix: f32,
    pub lin_mix: f32,
    pub hyst_rho: f32,
    pub hyst_eta: f32,
    pub alpha_demag: f32,
}

impl DsParamsUnpacked {
    /// Loads all `20` `Vec4` parameter slots starting at `cell_params[base + 0..20]`.
    #[inline]
    #[must_use]
    pub fn load(cell_params: &[Vec4], base: usize) -> Self {
        Self {
            alpha: load_vec4(cell_params, base + ds_param_slots::ALPHA),
            beta_signed: load_vec4(cell_params, base + ds_param_slots::BETA_SIGNED),
            beta_rect: load_vec4(cell_params, base + ds_param_slots::BETA_RECT),
            stereo_link: load_vec4(cell_params, base + ds_param_slots::STEREO_LINK),
            vca_theta_lin: load_vec4(cell_params, base + ds_param_slots::VCA_THETA_LIN),
            vca_c_knee: load_vec4(cell_params, base + ds_param_slots::VCA_C_KNEE),
            vca_l_scale: load_vec4(cell_params, base + ds_param_slots::VCA_L_SCALE),
            vca_slope: load_vec4(cell_params, base + ds_param_slots::VCA_SLOPE),
            vca_b_makeup: load_vec4(cell_params, base + ds_param_slots::VCA_B_MAKEUP),
            w_p: load_vec4(cell_params, base + ds_param_slots::W_P),
            b_dyn: load_vec4(cell_params, base + ds_param_slots::B_DYN),
            s_drive: load_vec4(cell_params, base + ds_param_slots::S_DRIVE),
            s_g_even: load_vec4(cell_params, base + ds_param_slots::S_G_EVEN),
            s_wf_mix: load_vec4(cell_params, base + ds_param_slots::S_WF_MIX),
            s_lin_mix: load_vec4(cell_params, base + ds_param_slots::S_LIN_MIX),
            delta_alpha: load_vec4(cell_params, base + ds_param_slots::DELTA_ALPHA),
            s_hyst_rho: load_vec4(cell_params, base + ds_param_slots::S_HYST_RHO),
            s_hyst_eta: load_vec4(cell_params, base + ds_param_slots::S_HYST_ETA),
            s_alpha_demag: load_vec4(cell_params, base + ds_param_slots::S_ALPHA_DEMAG),
        }
    }

    /// Extracts clamped scalar parameters for `lane in 0..4`.
    #[inline(always)]
    #[must_use]
    pub fn lane(&self, lane: usize) -> DsLaneParams {
        let alpha = clamp_f32_fallback(get_lane(self.alpha, lane), 0.0, MAX_PARALRU_R_F32, 0.0);
        let delta_alpha = clamp_f32_fallback(get_lane(self.delta_alpha, lane), 0.0, alpha, 0.0);
        DsLaneParams {
            alpha,
            delta_alpha,
            beta_signed: clamp_f32_fallback(
                get_lane(self.beta_signed, lane),
                -MAX_DYN_D_BETA,
                MAX_DYN_D_BETA,
                0.0,
            ),
            beta_rect: clamp_f32_fallback(get_lane(self.beta_rect, lane), 0.0, MAX_DYN_D_BETA, 0.0),
            stereo_link: clamp_f32_fallback(get_lane(self.stereo_link, lane), 0.0, 1.0, 0.0),
            theta_lin: clamp_f32_fallback(
                get_lane(self.vca_theta_lin, lane),
                0.0,
                LOG_VCA_MAX_ENV,
                0.0,
            ),
            c_knee: clamp_f32_fallback(
                get_lane(self.vca_c_knee, lane),
                LOG_VCA_MIN_C_KNEE,
                LOG_VCA_MAX_C_KNEE,
                1.0,
            ),
            l_scale: clamp_f32_fallback(get_lane(self.vca_l_scale, lane), -40.0, 40.0, 0.0),
            slope: clamp_f32_fallback(get_lane(self.vca_slope, lane), -32.0, 32.0, 0.0),
            b_makeup: clamp_f32_fallback(
                get_lane(self.vca_b_makeup, lane),
                LOG_VCA_MIN_OCT,
                LOG_VCA_MAX_OCT,
                0.0,
            ),
            w_p: clamp_f32_fallback(get_lane(self.w_p, lane), -MAX_DYN_D_W_P, MAX_DYN_D_W_P, 0.0),
            b_dyn: clamp_f32_fallback(
                get_lane(self.b_dyn, lane),
                -MAX_DYN_D_B_DYN,
                MAX_DYN_D_B_DYN,
                0.0,
            ),
            drive: clamp_f32_fallback(get_lane(self.s_drive, lane), 0.0, MAX_SHAPE_S_DRIVE, 0.0),
            g_even: clamp_f32_fallback(
                get_lane(self.s_g_even, lane),
                -MAX_SHAPE_S_G_EVEN,
                MAX_SHAPE_S_G_EVEN,
                0.0,
            ),
            wf_mix: clamp_f32_fallback(get_lane(self.s_wf_mix, lane), 0.0, 1.0, 0.0),
            lin_mix: clamp_f32_fallback(get_lane(self.s_lin_mix, lane), 0.0, 1.0, 0.0),
            hyst_rho: clamp_f32_fallback(
                get_lane(self.s_hyst_rho, lane),
                0.0,
                MAX_SHAPE_S_HYST_RHO,
                0.0,
            ),
            hyst_eta: clamp_f32_fallback(
                get_lane(self.s_hyst_eta, lane),
                0.0,
                MAX_SHAPE_S_HYST_ETA,
                0.0,
            ),
            alpha_demag: clamp_f32_fallback(
                get_lane(self.s_alpha_demag, lane),
                0.0,
                MAX_PARALRU_R_F32,
                0.0,
            ),
        }
    }
}

/// Evaluates scalar asymmetric `ParaLRU` recurrence step (`0-ULP` legacy identity when `delta_alpha == 0`).
#[inline(always)]
#[must_use]
pub fn eval_asymmetric_paralru_step_gpu(
    e_prev: f32,
    drive_e: f32,
    alpha: f32,
    delta_alpha: f32,
) -> f32 {
    let e_lin = alpha * flush_zero(e_prev) + (1.0 - alpha) * drive_e;
    let e_raw = if delta_alpha > 0.0 {
        let (phi, _) = soft_rect_quartic_f32(drive_e - flush_zero(e_prev));
        delta_alpha * phi + e_lin
    } else {
        e_lin
    };
    clamp_f32_fallback(e_raw, -DYN_D_SAFETY_RAIL, DYN_D_SAFETY_RAIL, 0.0)
}

/// Evaluates scalar demagnetized `Play-ADAA1` step `p = r - clamp(r - alpha_demag * p_prev, -rho, +rho)`.
#[inline(always)]
#[must_use]
pub fn step_play_hyst_gpu(r: f32, p_prev: f32, rho: f32, alpha_demag: f32) -> f32 {
    let p_dec = flush_zero(alpha_demag * p_prev);
    let diff = r - p_dec;
    let clamped = clamp_f32_fallback(diff, -rho, rho, 0.0);
    flush_zero(r - clamped)
}

/// Blends `Play-ADAA1` effective drive `r_eff = eta * (p - r) + r` (`0-ULP` bypass when inactive).
#[inline(always)]
#[must_use]
pub fn eval_play_r_eff_gpu(r: f32, p: f32, rho: f32, eta: f32) -> f32 {
    if rho > 0.0 && eta > 0.0 {
        scrub_clamped_alg_endpoint_f32(eta * (p - r) + r)
    } else {
        r
    }
}

/// Evaluates even-symmetric $C^2$ full-wave soft rectification and its derivative (`0 FDIV`).
#[inline(always)]
#[must_use]
pub fn smooth_full_wave_val_and_deriv(u: f32) -> (f32, f32) {
    let (p, dp) = soft_rect_quartic_f32(u);
    let (n, dn) = soft_rect_quartic_f32(-u);
    (flush_zero(p + n), dp - dn)
}

/// Pure-bitmask `0-ULP` GPU mirror of `dnam_kernels::fast_log2_f32` avoiding `OpConstant Inf`.
#[inline(always)]
#[must_use]
pub fn fast_log2_gpu(x: f32) -> f32 {
    if is_nan_bits(x) || x <= 0.0 {
        return FAST_LOG2_FLOOR;
    }
    if !is_finite_bits(x) {
        return FAST_LOG2_CEIL;
    }
    let bits = x.to_bits();
    let (norm_bits, exp_adj) = if (bits & IEEE754_F32_EXP_MASK) == 0 {
        let scaled = x * const_f32_pow2(24);
        (scaled.to_bits(), -24_i32)
    } else {
        (bits, 0_i32)
    };
    let exp_unbiased = (((norm_bits >> IEEE754_F32_MANTISSA_BITS) & IEEE754_F32_EXP_ALL_ONES)
        as i32)
        - (IEEE754_F32_EXP_BIAS as i32)
        + exp_adj;
    let mant_bits = (norm_bits & IEEE754_F32_MANTISSA_MASK) | IEEE754_F32_ONE_BITS;
    let f = f32::from_bits(mant_bits) - 1.0;
    let poly = LOG2_A0 + f * (LOG2_A1 + f * LOG2_A2);
    (exp_unbiased as f32) + f + f * (1.0 - f) * poly
}

/// Evaluates `fast_log2_gpu(x)` and exact piecewise-smooth `d(fast_log2)/dx` (`0 FDIV`,
/// zero `OpConstant Inf`).
#[inline(always)]
#[must_use]
pub fn fast_log2_val_and_deriv_gpu(x: f32) -> (f32, f32) {
    if !is_finite_bits(x) || x <= 0.0 {
        return (fast_log2_gpu(x), 0.0);
    }
    let bits = x.to_bits();
    let (norm_bits, exp_adj) = if (bits & IEEE754_F32_EXP_MASK) == 0 {
        let scaled = x * const_f32_pow2(24);
        (scaled.to_bits(), -24_i32)
    } else {
        (bits, 0_i32)
    };
    let exp_unbiased = (((norm_bits >> IEEE754_F32_MANTISSA_BITS) & IEEE754_F32_EXP_ALL_ONES)
        as i32)
        - (IEEE754_F32_EXP_BIAS as i32)
        + exp_adj;
    let mant_bits = (norm_bits & IEEE754_F32_MANTISSA_MASK) | IEEE754_F32_ONE_BITS;
    let f = f32::from_bits(mant_bits) - 1.0;
    let poly = LOG2_A0 + f * (LOG2_A1 + f * LOG2_A2);
    let dpoly = LOG2_A1 + 2.0 * LOG2_A2 * f;
    let val = (exp_unbiased as f32) + f + f * (1.0 - f) * poly;
    let dval_df = 1.0 + (1.0 - 2.0 * f) * poly + f * (1.0 - f) * dpoly;
    let inv_pow2_e = if in_range_i32(exp_unbiased, -126, 126) {
        f32::from_bits(((IEEE754_F32_EXP_BIAS as i32 - exp_unbiased) as u32) << 23)
    } else {
        0.0
    };
    (val, dval_df * inv_pow2_e)
}

/// Evaluates scalar bidirectional `0-FDIV` `UnifiedLogKneeVca` gain matching `dnam_kernels`.
#[inline(always)]
#[must_use]
pub fn eval_vca_fwd(e: f32, p: &DsLaneParams) -> f32 {
    let e_c = clamp_f32_fallback(e, 0.0, LOG_VCA_MAX_ENV, 0.0);
    let excess_lin = e_c - p.theta_lin;
    let e_excess = (if excess_lin > 0.0 { excess_lin } else { 0.0 }) + p.c_knee;
    let oct_raw = fast_log2_gpu(e_excess) - p.l_scale;
    let excess_oct = if oct_raw > 0.0 { oct_raw } else { 0.0 };
    let exp_arg = clamp_f32_fallback(
        p.b_makeup - p.slope * excess_oct,
        LOG_VCA_MIN_OCT,
        LOG_VCA_MAX_OCT,
        0.0,
    );
    exp2_clamped5_gpu(exp_arg)
}

/// Forward gain and exact derivatives of `UnifiedLogKneeVca`.
#[derive(Copy, Clone)]
pub struct VcaValAndDerivs {
    pub g: f32,
    pub dg_de: f32,
    pub dg_dtheta: f32,
    pub dg_dcknee: f32,
    pub dg_dlscale: f32,
    pub dg_dslope: f32,
    pub dg_dbmakeup: f32,
}

/// Evaluates `UnifiedLogKneeVca` forward value and exact derivatives (`0 FDIV`, zero `OpConstant Inf`).
#[inline]
#[must_use]
pub fn eval_vca_val_and_derivs_gpu(e: f32, p: &DsLaneParams) -> VcaValAndDerivs {
    let e_open = e > 0.0 && e < LOG_VCA_MAX_ENV;
    let e_c = clamp_f32_fallback(e, 0.0, LOG_VCA_MAX_ENV, 0.0);
    let excess_lin = e_c - p.theta_lin;
    let ex_open = excess_lin > 0.0;
    let e_excess = (if ex_open { excess_lin } else { 0.0 }) + p.c_knee;
    let (log_v, dlog_dx) = fast_log2_val_and_deriv_gpu(e_excess);
    let oct_raw = log_v - p.l_scale;
    let oct_open = oct_raw > 0.0;
    let excess_oct = if oct_open { oct_raw } else { 0.0 };
    let exp_arg_raw = p.b_makeup - p.slope * excess_oct;
    let arg_open = exp_arg_raw > LOG_VCA_MIN_OCT && exp_arg_raw < LOG_VCA_MAX_OCT;
    let exp_arg = clamp_f32_fallback(exp_arg_raw, LOG_VCA_MIN_OCT, LOG_VCA_MAX_OCT, 0.0);
    let g = exp2_clamped5_gpu(exp_arg);
    if !arg_open {
        return VcaValAndDerivs {
            g,
            dg_de: 0.0,
            dg_dtheta: 0.0,
            dg_dcknee: 0.0,
            dg_dlscale: 0.0,
            dg_dslope: 0.0,
            dg_dbmakeup: 0.0,
        };
    }
    let dg_darg = g * core::f32::consts::LN_2;
    let dg_dbmakeup = dg_darg;
    let dg_dslope = -dg_darg * excess_oct;
    if !oct_open {
        return VcaValAndDerivs {
            g,
            dg_de: 0.0,
            dg_dtheta: 0.0,
            dg_dcknee: 0.0,
            dg_dlscale: 0.0,
            dg_dslope,
            dg_dbmakeup,
        };
    }
    let dg_doct = -dg_darg * p.slope;
    let dg_dlscale = -dg_doct;
    let dg_dexcess = dg_doct * dlog_dx;
    let dg_dcknee = dg_dexcess;
    let dg_de = if ex_open && e_open { dg_dexcess } else { 0.0 };
    let dg_dtheta = if ex_open { -dg_dexcess } else { 0.0 };
    VcaValAndDerivs {
        g,
        dg_de,
        dg_dtheta,
        dg_dcknee,
        dg_dlscale,
        dg_dslope,
        dg_dbmakeup,
    }
}

/// Evaluates scalar Atom `S` nonlinear output `nonlin = (1 - wf_mix) * alg_odd + wf_mix * wf_odd + g_even * alg_even`
/// (`0` wavefolder cost when `wf_mix == 0.0`).
#[inline(always)]
#[must_use]
pub fn eval_shape_s_nonlin_fwd(r_prev: f32, r_curr: f32, p: &DsLaneParams) -> f32 {
    let (alg_odd, alg_even, _) = eval_alg_adaa1_f32(r_prev, r_curr);
    let odd_wf = if p.wf_mix > 0.0 {
        let (wf_odd, _, _) = eval_c2_wf_odd_val_and_deriv_f32(r_prev, r_curr);
        (1.0 - p.wf_mix) * alg_odd + p.wf_mix * wf_odd
    } else {
        alg_odd
    };
    flush_zero(odd_wf + p.g_even * alg_even)
}

/// Local Atom `S` pullback outputs before cross-sample `adj_r_prev`/`adj_d_prev` shift.
#[derive(Copy, Clone)]
pub struct ShapeSLocalPullback {
    pub adj_r_prev_loc: f32,
    pub adj_r_curr_loc: f32,
    pub adj_d_prev_loc: f32,
    pub adj_d_curr_lin: f32,
    pub adj_g_even: f32,
    pub adj_wf_mix: f32,
    pub adj_lin_mix: f32,
}

/// Pulls `adj_nonlin` and `adj_y` back through Atom `S` (`1x/2x` midpoint or `Master 4x` `Box2`
/// + binomial `[1, 2, 1] / 4` `d_aligned`), separating `adj_r_prev_loc` / `adj_d_prev_loc`
/// (shifted to `t - 1`) from `t`-local terms over effective `Play-ADAA1` drive `(r_eff_prev, r_eff_curr)`.
#[allow(clippy::too_many_arguments)]
#[inline]
#[must_use]
pub fn eval_shape_s_local_pullback(
    r_eff_prev: f32,
    r_eff_curr: f32,
    d_prev: f32,
    d_prev2: f32,
    d_curr: f32,
    nonlin_prev: f32,
    p: &DsLaneParams,
    adj_y: f32,
    adj_y_next_box2: f32,
    adj_y_next2_box2: f32,
    is_master4x: bool,
) -> ShapeSLocalPullback {
    let d_c = clamp_f32_fallback(d_curr, -SHAPE_S_SAFETY_RAIL, SHAPE_S_SAFETY_RAIL, 0.0);
    let d_p = clamp_f32_fallback(d_prev, -SHAPE_S_SAFETY_RAIL, SHAPE_S_SAFETY_RAIL, 0.0);
    let d_p2 = clamp_f32_fallback(d_prev2, -SHAPE_S_SAFETY_RAIL, SHAPE_S_SAFETY_RAIL, 0.0);
    let r_p = scrub_clamped_alg_endpoint_f32(r_eff_prev);
    let r_curr = scrub_clamped_alg_endpoint_f32(r_eff_curr);

    let (alg_odd, alg_even, _) = eval_alg_adaa1_f32(r_p, r_curr);
    let alg_bwd = eval_alg_adaa1_backward_f32(r_p, r_curr);
    let (wf_odd, dwf_drp, dwf_drn) = eval_c2_wf_odd_val_and_deriv_f32(r_p, r_curr);

    let odd_wf = (1.0 - p.wf_mix) * alg_odd + p.wf_mix * wf_odd;
    let nonlin = flush_zero(odd_wf + p.g_even * alg_even);
    let one_m_lin = 1.0 - p.lin_mix;

    let (adj_nonlin, adj_d_prev_loc, adj_d_curr_lin, adj_lin_mix) = if is_master4x {
        let nonlin_box2 = 0.5 * (nonlin + nonlin_prev);
        let d_aligned = 0.25 * ((d_c + d_p2) + (d_p + d_p));
        let adj_nl = 0.5 * one_m_lin * (adj_y + adj_y_next_box2);
        let adj_d_lin = 0.25 * p.lin_mix * ((adj_y + adj_y_next2_box2) + 2.0 * adj_y_next_box2);
        (adj_nl, 0.0, adj_d_lin, adj_y * (d_aligned - nonlin_box2))
    } else {
        let d_aligned = 0.5 * (d_c + d_p);
        let half_lin = 0.5 * adj_y * p.lin_mix;
        (
            adj_y * one_m_lin,
            half_lin,
            half_lin,
            adj_y * (d_aligned - nonlin),
        )
    };

    let adj_g_even = adj_nonlin * alg_even;
    let adj_wf_mix = adj_nonlin * (wf_odd - alg_odd);
    let adj_alg_odd = adj_nonlin * (1.0 - p.wf_mix);
    let adj_wf_odd = adj_nonlin * p.wf_mix;
    let adj_alg_even = adj_nonlin * p.g_even;

    let adj_r_prev_loc = adj_alg_odd * alg_bwd.d_odd_dr_prev
        + adj_alg_even * alg_bwd.d_even_dr_prev
        + adj_wf_odd * dwf_drp;
    let adj_r_curr_loc = adj_alg_odd * alg_bwd.d_odd_dr_curr
        + adj_alg_even * alg_bwd.d_even_dr_curr
        + adj_wf_odd * dwf_drn;

    ShapeSLocalPullback {
        adj_r_prev_loc,
        adj_r_curr_loc,
        adj_d_prev_loc,
        adj_d_curr_lin,
        adj_g_even,
        adj_wf_mix,
        adj_lin_mix,
    }
}

/// Completes `d_curr` and `drive` gradients from `adj_r_curr_tot = adj_r_curr_loc + adj_r_from_next`.
#[inline(always)]
#[must_use]
pub fn finalize_shape_s_d_and_drive(
    d_curr: f32,
    drive: f32,
    adj_r_curr_tot: f32,
    adj_d_curr_lin: f32,
    adj_d_from_next: f32,
) -> (f32, f32) {
    let d_c = clamp_f32_fallback(d_curr, -SHAPE_S_SAFETY_RAIL, SHAPE_S_SAFETY_RAIL, 0.0);
    let r_raw = d_c * drive;
    let r_open = const_abs_f32(r_raw) < MAX_ALG_R;
    let adj_r_raw = if r_open { adj_r_curr_tot } else { 0.0 };
    let adj_d = adj_d_curr_lin + adj_d_from_next + adj_r_raw * drive;
    let adj_drive = adj_r_raw * d_c;
    (adj_d, adj_drive)
}

/// Evaluates clamped Atom `D` output `d_out = g_vca * (1 + w_p * p) * u + b_dyn * e`.
#[inline(always)]
#[must_use]
pub fn eval_dyn_d_output_fwd(u_c: f32, p_raw: f32, e_new: f32, lp: &DsLaneParams) -> f32 {
    let p_c = clamp_f32_fallback(p_raw, -MAX_DYN_D_CARRIER, MAX_DYN_D_CARRIER, 0.0);
    let g_vca = eval_vca_fwd(e_new, lp);
    let am = 1.0 + lp.w_p * p_c;
    clamp_f32_fallback(
        g_vca * am * u_c + lp.b_dyn * e_new,
        -DYN_D_SAFETY_RAIL,
        DYN_D_SAFETY_RAIL,
        0.0,
    )
}
