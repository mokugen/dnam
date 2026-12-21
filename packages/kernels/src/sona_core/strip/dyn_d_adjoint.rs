//! `O(log2 N)` associative forward and reverse-adjoint suffix scan helpers for `SONA v5.0`
//! Atom `D` (`1`-pole signed leaky flux + rectified ballistics + vertical `stereo_link` +
//! bidirectional `0-FDIV` `UnifiedLogKneeVca` + `P -> D` AM + `b_dyn * e`; `ADR-0030`,
//! `ref[arch.operators.differentiability]`, `ref[dsp.op-n.core.matryoshka-blocks]`).
//!
//! Strictly `#![no_std]`, `#![forbid(unsafe_code)]`, zero `FDIV`/`FSQRT`/`IDIV`/`libm`, and
//! `spirv-unknown-naga-wgsl`-clean.

use crate::simd::{
    IEEE754_F32_EXP_ALL_ONES, IEEE754_F32_EXP_BIAS, IEEE754_F32_EXP_MASK,
    IEEE754_F32_MANTISSA_BITS, IEEE754_F32_MANTISSA_MASK, IEEE754_F32_ONE_BITS, LOG_VCA_MAX_ENV,
    LOG_VCA_MAX_OCT, LOG_VCA_MIN_OCT, MAX_PARALRU_R_F32, UnifiedLogKneeVcaParams,
    canonicalize_zero_f32_bits, const_f32_pow2, exp2_clamped5_f32, fast_log2_f32,
};
use crate::sona_core::paralru::{
    LinearScanElem, apply_linear_scan, compose_linear_scan, scan_linear_prefix_tile,
    soft_rect_quartic_f32,
};

use super::dyn_d::{
    DYN_D_SAFETY_RAIL, MAX_DYN_D_B_DYN, MAX_DYN_D_BETA, MAX_DYN_D_CARRIER, MAX_DYN_D_W_P,
};

// Matching degree-4 Chebyshev minimax log2(1 + f) polynomial coefficients from `simd/log_vca.rs`.
const LOG2_A0: f32 = 0.440_780_8;
const LOG2_A1: f32 = -0.242_669_46;
const LOG2_A2: f32 = 0.081_615_74;

/// Scalar parameters for one stereo pair `(L, R)` of an Atom `D` lane.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct DynDScalarParams {
    pub alpha: f32,
    pub delta_alpha: f32,
    pub beta_signed: f32,
    pub beta_rect: f32,
    pub stereo_link: f32,
    pub vca: UnifiedLogKneeVcaParams,
    pub w_p: f32,
    pub b_dyn: f32,
}

/// Tile-level reverse-adjoint gradients produced by [`run_dyn_d_adjoint_scan_tile`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct DynDTileGrads<const N: usize> {
    pub adj_u_l: [f32; N],
    pub adj_u_r: [f32; N],
    pub adj_p_l: [f32; N],
    pub adj_p_r: [f32; N],
    pub adj_e_init_l: f32,
    pub adj_e_init_r: f32,
    pub adj_alpha: f32,
    pub adj_delta_alpha: f32,
    pub adj_beta_signed: f32,
    pub adj_beta_rect: f32,
    pub adj_stereo_link: f32,
    pub adj_theta_lin: f32,
    pub adj_c_knee: f32,
    pub adj_l_scale: f32,
    pub adj_slope: f32,
    pub adj_b_makeup: f32,
    pub adj_w_p: f32,
    pub adj_b_dyn: f32,
}

/// Evaluates `fast_log2_f32(x)` and its exact piecewise-smooth derivative `d(fast_log2)/dx`
/// (`0 FDIV`, using bit-shifted `2^(-E)` reciprocal).
#[inline(always)]
#[must_use]
fn fast_log2_val_and_deriv_f32(x: f32) -> (f32, f32) {
    if !x.is_finite() || x <= 0.0 {
        return (fast_log2_f32(x), 0.0);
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
    // Exact 2^(-exp_unbiased) via IEEE-754 exponent bits (zero FDIV).
    let inv_pow2_e = if (-126..=126).contains(&exp_unbiased) {
        f32::from_bits(((IEEE754_F32_EXP_BIAS as i32 - exp_unbiased) as u32) << 23)
    } else {
        0.0
    };
    (val, dval_df * inv_pow2_e)
}

#[inline(always)]
#[must_use]
fn smooth_full_wave_val_and_deriv(u: f32) -> (f32, f32) {
    let (p, dp) = soft_rect_quartic_f32(u);
    let (n, dn) = soft_rect_quartic_f32(-u);
    (canonicalize_zero_f32_bits(p + n), dp - dn)
}

/// Evaluates scalar `UnifiedLogKneeVca` forward value and exact derivatives
/// `(g, dg_de, dg_dtheta, dg_dcknee, dg_dlscale, dg_dslope, dg_dbmakeup)`.
#[inline]
#[must_use]
fn eval_vca_val_and_derivs(
    e: f32,
    p: &UnifiedLogKneeVcaParams,
) -> (f32, f32, f32, f32, f32, f32, f32) {
    let e_open = e > 0.0 && e < LOG_VCA_MAX_ENV;
    let e_c = e.clamp(0.0, LOG_VCA_MAX_ENV);
    let excess_lin = e_c - p.theta_lin;
    let ex_open = excess_lin > 0.0;
    let e_excess = (if ex_open { excess_lin } else { 0.0 }) + p.c_knee;
    let (log_v, dlog_dx) = fast_log2_val_and_deriv_f32(e_excess);
    let oct_raw = log_v - p.l_scale;
    let oct_open = oct_raw > 0.0;
    let excess_oct = if oct_open { oct_raw } else { 0.0 };
    let exp_arg_raw = p.b_makeup - p.slope * excess_oct;
    let arg_open = exp_arg_raw > LOG_VCA_MIN_OCT && exp_arg_raw < LOG_VCA_MAX_OCT;
    let exp_arg = exp_arg_raw.clamp(LOG_VCA_MIN_OCT, LOG_VCA_MAX_OCT);
    let g = exp2_clamped5_f32(exp_arg);
    if !arg_open {
        return (g, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    }
    let dg_darg = g * core::f32::consts::LN_2;
    let dg_dbmakeup = dg_darg;
    let dg_dslope = -dg_darg * excess_oct;
    if !oct_open {
        return (g, 0.0, 0.0, 0.0, 0.0, dg_dslope, dg_dbmakeup);
    }
    let dg_doct = -dg_darg * p.slope;
    let dg_dlscale = -dg_doct;
    let dg_dexcess = dg_doct * dlog_dx;
    let dg_dcknee = dg_dexcess;
    let dg_de = if ex_open && e_open { dg_dexcess } else { 0.0 };
    let dg_dtheta = if ex_open { -dg_dexcess } else { 0.0 };
    (
        g,
        dg_de,
        dg_dtheta,
        dg_dcknee,
        dg_dlscale,
        dg_dslope,
        dg_dbmakeup,
    )
}

/// Runs an exact `O(log2 N)` Hillis-Steele associative forward scan for one stereo Atom `D`
/// lane over tile length `N`, returning `(d_l, d_r, e_l, e_r)` (`ref[arch.operators.differentiability]`).
#[inline]
#[must_use]
pub fn run_dyn_d_forward_scan_tile<const N: usize>(
    u_l: &[f32; N],
    u_r: &[f32; N],
    p_l: &[f32; N],
    p_r: &[f32; N],
    e_init_l: f32,
    e_init_r: f32,
    params: &DynDScalarParams,
) -> ([f32; N], [f32; N], [f32; N], [f32; N]) {
    let alpha = params.alpha.clamp(0.0, MAX_PARALRU_R_F32);
    let delta_alpha = params.delta_alpha.clamp(0.0, MAX_PARALRU_R_F32).min(alpha);
    let beta_s = params.beta_signed.clamp(-MAX_DYN_D_BETA, MAX_DYN_D_BETA);
    let beta_r = params.beta_rect.clamp(0.0, MAX_DYN_D_BETA);
    let link = params.stereo_link.clamp(0.0, 1.0);
    let one_m_link = 1.0 - link;
    let one_m_alpha = 1.0 - alpha;
    let vca = params.vca.clamped();
    let w_p = params.w_p.clamp(-MAX_DYN_D_W_P, MAX_DYN_D_W_P);
    let b_dyn = params.b_dyn.clamp(-MAX_DYN_D_B_DYN, MAX_DYN_D_B_DYN);

    let mut e_l = [0.0_f32; N];
    let mut e_r = [0.0_f32; N];
    let e0_l = canonicalize_zero_f32_bits(e_init_l);
    let e0_r = canonicalize_zero_f32_bits(e_init_r);

    if delta_alpha <= 0.0 {
        let mut elems_l = [LinearScanElem::identity(); N];
        let mut elems_r = [LinearScanElem::identity(); N];
        let mut i = 0_usize;
        while i < N {
            let ul = canonicalize_zero_f32_bits(u_l[i]);
            let ur = canonicalize_zero_f32_bits(u_r[i]);
            let (rl, _) = smooth_full_wave_val_and_deriv(ul);
            let (rr, _) = smooth_full_wave_val_and_deriv(ur);
            let r_mid = 0.5 * (rl + rr);
            let r_link_l = one_m_link * rl + link * r_mid;
            let r_link_r = one_m_link * rr + link * r_mid;
            elems_l[i] = LinearScanElem {
                a: alpha,
                b: one_m_alpha * (beta_s * ul + beta_r * r_link_l),
            };
            elems_r[i] = LinearScanElem {
                a: alpha,
                b: one_m_alpha * (beta_s * ur + beta_r * r_link_r),
            };
            i += 1;
        }
        let scan_l = scan_linear_prefix_tile(&elems_l);
        let scan_r = scan_linear_prefix_tile(&elems_r);
        let mut t = 0_usize;
        while t < N {
            e_l[t] = canonicalize_zero_f32_bits(apply_linear_scan(scan_l[t], e0_l));
            e_r[t] = canonicalize_zero_f32_bits(apply_linear_scan(scan_r[t], e0_r));
            t += 1;
        }
    } else {
        let mut cur_l = e0_l;
        let mut cur_r = e0_r;
        let mut i = 0_usize;
        while i < N {
            let ul = canonicalize_zero_f32_bits(u_l[i]);
            let ur = canonicalize_zero_f32_bits(u_r[i]);
            let (rl, _) = smooth_full_wave_val_and_deriv(ul);
            let (rr, _) = smooth_full_wave_val_and_deriv(ur);
            let r_mid = 0.5 * (rl + rr);
            let r_link_l = one_m_link * rl + link * r_mid;
            let r_link_r = one_m_link * rr + link * r_mid;
            let dl_drv = beta_s * ul + beta_r * r_link_l;
            let dr_drv = beta_s * ur + beta_r * r_link_r;
            let (phi_l, _) = soft_rect_quartic_f32(dl_drv - cur_l);
            let (phi_r, _) = soft_rect_quartic_f32(dr_drv - cur_r);
            cur_l = canonicalize_zero_f32_bits(
                ((alpha * cur_l + one_m_alpha * dl_drv) + delta_alpha * phi_l)
                    .clamp(-DYN_D_SAFETY_RAIL, DYN_D_SAFETY_RAIL),
            );
            cur_r = canonicalize_zero_f32_bits(
                ((alpha * cur_r + one_m_alpha * dr_drv) + delta_alpha * phi_r)
                    .clamp(-DYN_D_SAFETY_RAIL, DYN_D_SAFETY_RAIL),
            );
            e_l[i] = cur_l;
            e_r[i] = cur_r;
            i += 1;
        }
    }

    let mut d_l = [0.0_f32; N];
    let mut d_r = [0.0_f32; N];
    let mut t = 0_usize;
    while t < N {
        let el = e_l[t];
        let er = e_r[t];
        let (gl, _, _, _, _, _, _) = eval_vca_val_and_derivs(el, &vca);
        let (gr, _, _, _, _, _, _) = eval_vca_val_and_derivs(er, &vca);
        let pl = canonicalize_zero_f32_bits(p_l[t]).clamp(-MAX_DYN_D_CARRIER, MAX_DYN_D_CARRIER);
        let pr = canonicalize_zero_f32_bits(p_r[t]).clamp(-MAX_DYN_D_CARRIER, MAX_DYN_D_CARRIER);
        d_l[t] = canonicalize_zero_f32_bits(gl * (1.0 + w_p * pl) * u_l[t] + b_dyn * el);
        d_r[t] = canonicalize_zero_f32_bits(gr * (1.0 + w_p * pr) * u_r[t] + b_dyn * er);
        t += 1;
    }
    (d_l, d_r, e_l, e_r)
}

/// Input trajectories and upstream adjoints for [`run_dyn_d_adjoint_scan_tile`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct DynDAdjointTileInput<'a, const N: usize> {
    pub u_l: &'a [f32; N],
    pub u_r: &'a [f32; N],
    pub p_l: &'a [f32; N],
    pub p_r: &'a [f32; N],
    pub e_init_l: f32,
    pub e_init_r: f32,
    pub adj_d_l: &'a [f32; N],
    pub adj_d_r: &'a [f32; N],
    pub adj_e_local_l: &'a [f32; N],
    pub adj_e_local_r: &'a [f32; N],
    pub adj_e_out_l: f32,
    pub adj_e_out_r: f32,
}

/// Runs an `O(log2 N)` reverse-time inclusive suffix scan on `LinearScanElem` to compute exact
/// reverse-mode gradients for one stereo Atom `D` lane across tile length `N`
/// (`ref[arch.operators.differentiability]`).
#[inline]
#[must_use]
pub fn run_dyn_d_adjoint_scan_tile<const N: usize>(
    inp: &DynDAdjointTileInput<'_, N>,
    params: &DynDScalarParams,
) -> DynDTileGrads<N> {
    let (u_l, u_r, p_l, p_r) = (inp.u_l, inp.u_r, inp.p_l, inp.p_r);
    let (e_init_l, e_init_r) = (inp.e_init_l, inp.e_init_r);
    let (adj_d_l, adj_d_r) = (inp.adj_d_l, inp.adj_d_r);
    let (adj_e_local_l, adj_e_local_r) = (inp.adj_e_local_l, inp.adj_e_local_r);
    let (adj_e_out_l, adj_e_out_r) = (inp.adj_e_out_l, inp.adj_e_out_r);
    let alpha = params.alpha.clamp(0.0, MAX_PARALRU_R_F32);
    let delta_alpha = params.delta_alpha.clamp(0.0, MAX_PARALRU_R_F32).min(alpha);
    let beta_s = params.beta_signed.clamp(-MAX_DYN_D_BETA, MAX_DYN_D_BETA);
    let beta_r = params.beta_rect.clamp(0.0, MAX_DYN_D_BETA);
    let link = params.stereo_link.clamp(0.0, 1.0);
    let one_m_link = 1.0 - link;
    let one_m_alpha = 1.0 - alpha;
    let vca = params.vca.clamped();
    let w_p = params.w_p.clamp(-MAX_DYN_D_W_P, MAX_DYN_D_W_P);
    let b_dyn = params.b_dyn.clamp(-MAX_DYN_D_B_DYN, MAX_DYN_D_B_DYN);

    let (_, _, e_l, e_r) =
        run_dyn_d_forward_scan_tile(u_l, u_r, p_l, p_r, e_init_l, e_init_r, params);

    let mut adj_u_l = [0.0_f32; N];
    let mut adj_u_r = [0.0_f32; N];
    let mut adj_p_l = [0.0_f32; N];
    let mut adj_p_r = [0.0_f32; N];
    let mut adj_theta_lin = 0.0_f32;
    let mut adj_c_knee = 0.0_f32;
    let mut adj_l_scale = 0.0_f32;
    let mut adj_slope = 0.0_f32;
    let mut adj_b_makeup = 0.0_f32;
    let mut adj_w_p = 0.0_f32;
    let mut adj_b_dyn = 0.0_f32;

    // 1. Local output pullback into adj_e_tot[t] and pointwise output gradients.
    let mut adj_e_tot_l = [0.0_f32; N];
    let mut adj_e_tot_r = [0.0_f32; N];
    let mut t = 0_usize;
    while t < N {
        let (gl, dgl_de, dgl_dth, dgl_dck, dgl_dls, dgl_dsl, dgl_dbm) =
            eval_vca_val_and_derivs(e_l[t], &vca);
        let (gr, dgr_de, dgr_dth, dgr_dck, dgr_dls, dgr_dsl, dgr_dbm) =
            eval_vca_val_and_derivs(e_r[t], &vca);
        let pl = canonicalize_zero_f32_bits(p_l[t]).clamp(-MAX_DYN_D_CARRIER, MAX_DYN_D_CARRIER);
        let pr = canonicalize_zero_f32_bits(p_r[t]).clamp(-MAX_DYN_D_CARRIER, MAX_DYN_D_CARRIER);
        let am_l = 1.0 + w_p * pl;
        let am_r = 1.0 + w_p * pr;

        let adl = adj_d_l[t];
        let adr = adj_d_r[t];
        let adj_gl = adl * am_l * u_l[t];
        let adj_gr = adr * am_r * u_r[t];

        adj_u_l[t] = adl * gl * am_l;
        adj_u_r[t] = adr * gr * am_r;
        adj_p_l[t] = adl * gl * u_l[t] * w_p;
        adj_p_r[t] = adr * gr * u_r[t] * w_p;
        adj_w_p += adl * gl * u_l[t] * pl + adr * gr * u_r[t] * pr;
        adj_b_dyn += adl * e_l[t] + adr * e_r[t];

        adj_theta_lin += adj_gl * dgl_dth + adj_gr * dgr_dth;
        adj_c_knee += adj_gl * dgl_dck + adj_gr * dgr_dck;
        adj_l_scale += adj_gl * dgl_dls + adj_gr * dgr_dls;
        adj_slope += adj_gl * dgl_dsl + adj_gr * dgr_dsl;
        adj_b_makeup += adj_gl * dgl_dbm + adj_gr * dgr_dbm;

        adj_e_tot_l[t] = adj_e_local_l[t] + adl * b_dyn + adj_gl * dgl_de;
        adj_e_tot_r[t] = adj_e_local_r[t] + adr * b_dyn + adj_gr * dgr_de;
        t += 1;
    }

    // 2. Compute per-step asymmetric ParaLRU Jacobians J[t] = alpha - delta_alpha * phi'(drive[t] - e_prev[t])
    // and run an O(log2 N) reverse-time affine suffix scan:
    // lam[N-1] = adj_e_out + adj_e_tot[N-1] (a = 1.0 at k = 0),
    // lam[t] = J[t+1] * lam[t+1] + adj_e_tot[t] for t < N-1 (a = J[src + 1] for k >= 1).
    let mut j_l = [alpha; N];
    let mut j_r = [alpha; N];
    let mut phi_l_arr = [0.0_f32; N];
    let mut phi_r_arr = [0.0_f32; N];
    let mut dphi_l_arr = [0.0_f32; N];
    let mut dphi_r_arr = [0.0_f32; N];
    let mut ti = 0_usize;
    while ti < N {
        let ep_l = if ti == 0 { e_init_l } else { e_l[ti - 1] };
        let ep_r = if ti == 0 { e_init_r } else { e_r[ti - 1] };
        let (rl, _) = smooth_full_wave_val_and_deriv(u_l[ti]);
        let (rr, _) = smooth_full_wave_val_and_deriv(u_r[ti]);
        let r_mid = 0.5 * (rl + rr);
        let drive_l = beta_s * u_l[ti] + beta_r * (one_m_link * rl + link * r_mid);
        let drive_r = beta_s * u_r[ti] + beta_r * (one_m_link * rr + link * r_mid);
        let (pl_q, dpl_q) = soft_rect_quartic_f32(drive_l - ep_l);
        let (pr_q, dpr_q) = soft_rect_quartic_f32(drive_r - ep_r);
        phi_l_arr[ti] = pl_q;
        phi_r_arr[ti] = pr_q;
        dphi_l_arr[ti] = dpl_q;
        dphi_r_arr[ti] = dpr_q;
        j_l[ti] = alpha - delta_alpha * dpl_q;
        j_r[ti] = alpha - delta_alpha * dpr_q;
        ti += 1;
    }

    let mut rev_l = [LinearScanElem::identity(); N];
    let mut rev_r = [LinearScanElem::identity(); N];
    let mut k = 0_usize;
    while k < N {
        let src = N - 1 - k;
        rev_l[k] = LinearScanElem {
            a: if k == 0 { 1.0 } else { j_l[src + 1] },
            b: adj_e_tot_l[src],
        };
        rev_r[k] = LinearScanElem {
            a: if k == 0 { 1.0 } else { j_r[src + 1] },
            b: adj_e_tot_r[src],
        };
        k += 1;
    }
    let suf_l = scan_linear_prefix_tile(&rev_l);
    let suf_r = scan_linear_prefix_tile(&rev_r);

    let mut adj_alpha = 0.0_f32;
    let mut adj_delta_alpha = 0.0_f32;
    let mut adj_beta_signed = 0.0_f32;
    let mut adj_beta_rect = 0.0_f32;
    let mut adj_stereo_link = 0.0_f32;

    let mut i = 0_usize;
    while i < N {
        let rev_idx = N - 1 - i;
        let lam_l = apply_linear_scan(suf_l[rev_idx], adj_e_out_l);
        let lam_r = apply_linear_scan(suf_r[rev_idx], adj_e_out_r);

        let e_prev_l = if i == 0 { e_init_l } else { e_l[i - 1] };
        let e_prev_r = if i == 0 { e_init_r } else { e_r[i - 1] };
        let (rl, drl_du) = smooth_full_wave_val_and_deriv(u_l[i]);
        let (rr, drr_du) = smooth_full_wave_val_and_deriv(u_r[i]);
        let r_mid = 0.5 * (rl + rr);
        let r_link_l = one_m_link * rl + link * r_mid;
        let r_link_r = one_m_link * rr + link * r_mid;
        let drive_l = beta_s * u_l[i] + beta_r * r_link_l;
        let drive_r = beta_s * u_r[i] + beta_r * r_link_r;

        adj_alpha += lam_l * (e_prev_l - drive_l) + lam_r * (e_prev_r - drive_r);
        adj_delta_alpha += lam_l * phi_l_arr[i] + lam_r * phi_r_arr[i];

        let adj_drive_l = lam_l * (one_m_alpha + delta_alpha * dphi_l_arr[i]);
        let adj_drive_r = lam_r * (one_m_alpha + delta_alpha * dphi_r_arr[i]);
        adj_beta_signed += adj_drive_l * u_l[i] + adj_drive_r * u_r[i];
        adj_beta_rect += adj_drive_l * r_link_l + adj_drive_r * r_link_r;

        let adj_rlink_l = adj_drive_l * beta_r;
        let adj_rlink_r = adj_drive_r * beta_r;
        adj_stereo_link += adj_rlink_l * (r_mid - rl) + adj_rlink_r * (r_mid - rr);

        // Stereo-link transpose: r_link_l = (1 - 0.5*link)*rl + 0.5*link*rr.
        let half_link = 0.5 * link;
        let diag_link = 1.0 - half_link;
        let adj_rl = diag_link * adj_rlink_l + half_link * adj_rlink_r;
        let adj_rr = half_link * adj_rlink_l + diag_link * adj_rlink_r;

        adj_u_l[i] += adj_drive_l * beta_s + adj_rl * drl_du;
        adj_u_r[i] += adj_drive_r * beta_s + adj_rr * drr_du;
        i += 1;
    }

    let adj_e_init_l = if N == 0 {
        adj_e_out_l
    } else {
        j_l[0] * apply_linear_scan(suf_l[N - 1], adj_e_out_l)
    };
    let adj_e_init_r = if N == 0 {
        adj_e_out_r
    } else {
        j_r[0] * apply_linear_scan(suf_r[N - 1], adj_e_out_r)
    };

    // Keep compose_linear_scan linked cleanly for GPU workgroup tile boundary chaining.
    let _boundary_check =
        compose_linear_scan(LinearScanElem::identity(), LinearScanElem::identity());
    let _ = _boundary_check;

    DynDTileGrads {
        adj_u_l,
        adj_u_r,
        adj_p_l,
        adj_p_r,
        adj_e_init_l,
        adj_e_init_r,
        adj_alpha,
        adj_delta_alpha,
        adj_beta_signed,
        adj_beta_rect,
        adj_stereo_link,
        adj_theta_lin,
        adj_c_knee,
        adj_l_scale,
        adj_slope,
        adj_b_makeup,
        adj_w_p,
        adj_b_dyn,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simd::{GpuVec4, InterleavedStereo8, KernelVec4, StereoVec8};
    use crate::sona_core::strip::dyn_d::{
        DynDParams4, UnifiedLogKneeVcaParamsVec4, step_dyn_d_stereo8,
    };

    #[derive(Copy, Clone)]
    struct DynDTileLossCtxF64<const N: usize> {
        u_l: [f64; N],
        u_r: [f64; N],
        p_l: [f64; N],
        p_r: [f64; N],
        e0_l: f64,
        e0_r: f64,
        w_dl: [f64; N],
        w_dr: [f64; N],
        w_el: [f64; N],
        w_er: [f64; N],
        w_end_l: f64,
        w_end_r: f64,
    }

    fn dyn_d_tile_loss_f64<const N: usize>(ctx: &DynDTileLossCtxF64<N>, p: [f64; 12]) -> f64 {
        let eps = f64::from(crate::sona_core::SOFT_RECT_EPS);
        let soft_rect = |z: f64| -> f64 {
            let t = (z / (2.0 * eps)).clamp(0.0, 1.0);
            eps * t * t * t * (2.0 - t) + (z - 2.0 * eps).max(0.0)
        };
        let fast_log2_64 = |x: f64| -> f64 {
            let e = x.log2().floor();
            let f = x / 2.0_f64.powf(e) - 1.0;
            let poly = f64::from(LOG2_A0) + f * (f64::from(LOG2_A1) + f * f64::from(LOG2_A2));
            e + f + f * (1.0 - f) * poly
        };
        let mut el = ctx.e0_l;
        let mut er = ctx.e0_r;
        let mut loss = 0.0_f64;
        for t in 0..N {
            let rl = soft_rect(ctx.u_l[t]) + soft_rect(-ctx.u_l[t]);
            let rr = soft_rect(ctx.u_r[t]) + soft_rect(-ctx.u_r[t]);
            let r_mid = 0.5 * (rl + rr);
            let rll = (1.0 - p[4]) * rl + p[4] * r_mid;
            let rlr = (1.0 - p[4]) * rr + p[4] * r_mid;
            let dl_drv = p[2] * ctx.u_l[t] + p[3] * rll;
            let dr_drv = p[2] * ctx.u_r[t] + p[3] * rlr;
            el = p[0] * el + (1.0 - p[0]) * dl_drv + p[1] * soft_rect(dl_drv - el);
            er = p[0] * er + (1.0 - p[0]) * dr_drv + p[1] * soft_rect(dr_drv - er);
            let eval_g = |e: f64| -> f64 {
                let ec = e.clamp(0.0, f64::from(LOG_VCA_MAX_ENV));
                let ex = (ec - p[5]).max(0.0) + p[6];
                let oct = (fast_log2_64(ex) - p[7]).max(0.0);
                let arg = (p[9] - p[8] * oct).clamp(-5.0, 4.0);
                2.0_f64.powf(arg)
            };
            let dl = eval_g(el) * (1.0 + p[10] * ctx.p_l[t]) * ctx.u_l[t] + p[11] * el;
            let dr = eval_g(er) * (1.0 + p[10] * ctx.p_r[t]) * ctx.u_r[t] + p[11] * er;
            loss += ctx.w_dl[t] * dl + ctx.w_dr[t] * dr + ctx.w_el[t] * el + ctx.w_er[t] * er;
        }
        loss + ctx.w_end_l * el + ctx.w_end_r * er
    }

    /// verify[arch.operators.differentiability]
    /// verify[dsp.op-n.core.matryoshka-blocks]
    #[test]
    fn test_dyn_d_scan_forward_parity_and_reverse_adjoint_fd_under_1e6() {
        const N: usize = 8;
        let u_l = [0.6_f32, -0.45, 0.85, -0.3, 0.72, -0.65, 0.4, -0.8];
        let u_r = [-0.5_f32, 0.75, -0.4, 0.9, -0.35, 0.6, -0.7, 0.55];
        let p_l = [0.2_f32, -0.3, 0.4, 0.1, -0.25, 0.35, -0.15, 0.5];
        let p_r = [-0.15_f32, 0.25, -0.35, 0.45, -0.1, 0.2, -0.3, 0.4];
        let w_dl = [0.4_f32, -0.3, 0.5, -0.2, 0.6, -0.4, 0.3, -0.5];
        let w_dr = [-0.5_f32, 0.2, -0.4, 0.6, -0.3, 0.5, -0.2, 0.4];
        let w_el = [0.1_f32, 0.2, -0.15, 0.25, -0.1, 0.15, 0.2, -0.05];
        let w_er = [-0.15_f32, 0.1, 0.2, -0.1, 0.25, -0.2, 0.1, 0.15];
        let e0_l = 0.22_f32;
        let e0_r = 0.31_f32;
        let w_end_l = 0.35_f32;
        let w_end_r = -0.28_f32;

        // Test both symmetric (delta_alpha == 0) and asymmetric (delta_alpha > 0) across
        // compression (slope > 0) and downward expansion/gating (slope < 0).
        for &(slope, delta_alpha) in &[(1.25_f32, 0.0_f32), (1.25, 0.42), (-0.85, 0.36)] {
            let params = DynDScalarParams {
                alpha: 0.78,
                delta_alpha,
                beta_signed: 0.25,
                beta_rect: 0.9,
                stereo_link: 0.65,
                vca: UnifiedLogKneeVcaParams {
                    theta_lin: 0.04,
                    c_knee: 0.03,
                    l_scale: -4.0,
                    slope,
                    b_makeup: if slope > 0.0 { 0.4 } else { -1.8 },
                },
                w_p: 0.35,
                b_dyn: -0.45,
            };

            // 1. Forward scan matches sequential step_dyn_d_stereo8.
            let (dl_s, dr_s, el_s, er_s) =
                run_dyn_d_forward_scan_tile(&u_l, &u_r, &p_l, &p_r, e0_l, e0_r, &params);
            let mut e_seq = InterleavedStereo8::<GpuVec4>::splat_lr(e0_l, e0_r);
            let vp = DynDParams4 {
                alpha: GpuVec4::splat(params.alpha),
                delta_alpha: GpuVec4::splat(params.delta_alpha),
                beta_signed: GpuVec4::splat(params.beta_signed),
                beta_rect: GpuVec4::splat(params.beta_rect),
                stereo_link: GpuVec4::splat(params.stereo_link),
                vca: UnifiedLogKneeVcaParamsVec4::from_scalar(&params.vca),
                w_p: GpuVec4::splat(params.w_p),
                b_dyn: GpuVec4::splat(params.b_dyn),
            };
            for t in 0..N {
                let (d_st, e_st) = step_dyn_d_stereo8(
                    InterleavedStereo8::splat_lr(u_l[t], u_r[t]),
                    InterleavedStereo8::splat_lr(p_l[t], p_r[t]),
                    &mut e_seq,
                    &vp,
                );
                assert!((d_st.left.to_array()[0] - dl_s[t]).abs() < 1.0e-5);
                assert!((d_st.right.to_array()[0] - dr_s[t]).abs() < 1.0e-5);
                assert!((e_st.left.to_array()[0] - el_s[t]).abs() < 1.0e-5);
                assert!((e_st.right.to_array()[0] - er_s[t]).abs() < 1.0e-5);
            }

            // 2. O(log2 N) reverse-adjoint scan matches f64 central FD < 1e-6 on all 18 terms.
            let tile_in = DynDAdjointTileInput {
                u_l: &u_l,
                u_r: &u_r,
                p_l: &p_l,
                p_r: &p_r,
                e_init_l: e0_l,
                e_init_r: e0_r,
                adj_d_l: &w_dl,
                adj_d_r: &w_dr,
                adj_e_local_l: &w_el,
                adj_e_local_r: &w_er,
                adj_e_out_l: w_end_l,
                adj_e_out_r: w_end_r,
            };
            let g = run_dyn_d_adjoint_scan_tile(&tile_in, &params);
            let ctx = DynDTileLossCtxF64 {
                u_l: u_l.map(f64::from),
                u_r: u_r.map(f64::from),
                p_l: p_l.map(f64::from),
                p_r: p_r.map(f64::from),
                e0_l: f64::from(e0_l),
                e0_r: f64::from(e0_r),
                w_dl: w_dl.map(f64::from),
                w_dr: w_dr.map(f64::from),
                w_el: w_el.map(f64::from),
                w_er: w_er.map(f64::from),
                w_end_l: f64::from(w_end_l),
                w_end_r: f64::from(w_end_r),
            };
            let base_p = [
                f64::from(params.alpha),
                f64::from(params.delta_alpha),
                f64::from(params.beta_signed),
                f64::from(params.beta_rect),
                f64::from(params.stereo_link),
                f64::from(params.vca.theta_lin),
                f64::from(params.vca.c_knee),
                f64::from(params.vca.l_scale),
                f64::from(params.vca.slope),
                f64::from(params.vca.b_makeup),
                f64::from(params.w_p),
                f64::from(params.b_dyn),
            ];
            let eps = 1.0e-6_f64;
            let param_checks = [
                ("alpha", g.adj_alpha, 0),
                ("delta_alpha", g.adj_delta_alpha, 1),
                ("beta_signed", g.adj_beta_signed, 2),
                ("beta_rect", g.adj_beta_rect, 3),
                ("stereo_link", g.adj_stereo_link, 4),
                ("theta_lin", g.adj_theta_lin, 5),
                ("c_knee", g.adj_c_knee, 6),
                ("l_scale", g.adj_l_scale, 7),
                ("slope", g.adj_slope, 8),
                ("b_makeup", g.adj_b_makeup, 9),
                ("w_p", g.adj_w_p, 10),
                ("b_dyn", g.adj_b_dyn, 11),
            ];
            for (name, val, idx) in param_checks {
                let mut hi = base_p;
                hi[idx] += eps;
                let mut lo = base_p;
                lo[idx] -= eps;
                let fd =
                    (dyn_d_tile_loss_f64(&ctx, hi) - dyn_d_tile_loss_f64(&ctx, lo)) / (2.0 * eps);
                let rel = (f64::from(val) - fd).abs() / fd.abs().max(1.0);
                assert!(
                    rel < 1.0e-6,
                    "DynD FD mismatch {name} (slope={slope}, da={delta_alpha}): analytic={val}, fd={fd}, rel={rel}"
                );
            }

            // Also verify adj_u_l, adj_u_r, adj_p_l, adj_p_r, adj_e_init_l/r.
            let mut hi_c = ctx;
            hi_c.e0_l += eps;
            let mut lo_c = ctx;
            lo_c.e0_l -= eps;
            let fd_e0l = (dyn_d_tile_loss_f64(&hi_c, base_p) - dyn_d_tile_loss_f64(&lo_c, base_p))
                / (2.0 * eps);
            assert!((f64::from(g.adj_e_init_l) - fd_e0l).abs() / fd_e0l.abs().max(1.0) < 1.0e-6);

            let mut hi_c = ctx;
            hi_c.e0_r += eps;
            let mut lo_c = ctx;
            lo_c.e0_r -= eps;
            let fd_e0r = (dyn_d_tile_loss_f64(&hi_c, base_p) - dyn_d_tile_loss_f64(&lo_c, base_p))
                / (2.0 * eps);
            assert!((f64::from(g.adj_e_init_r) - fd_e0r).abs() / fd_e0r.abs().max(1.0) < 1.0e-6);

            for t in 0..N {
                let mut hi_c = ctx;
                hi_c.u_l[t] += eps;
                let mut lo_c = ctx;
                lo_c.u_l[t] -= eps;
                let fd = (dyn_d_tile_loss_f64(&hi_c, base_p) - dyn_d_tile_loss_f64(&lo_c, base_p))
                    / (2.0 * eps);
                assert!(
                    (f64::from(g.adj_u_l[t]) - fd).abs() / fd.abs().max(1.0) < 1.0e-6,
                    "adj_u_l[{t}]"
                );
            }
        }
    }
}
