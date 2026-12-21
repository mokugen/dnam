//! Smooth bijective scalar parameter transforms (`tanh` box, shifted-log, positive-log) and
//! helper probes for reduced-manifold single-tier packing (`ADR-0030`).

use dnam_kernels::{MAX_DYN_D_B_DYN, MAX_DYN_D_BETA, MAX_DYN_D_W_P, MAX_LTV_TPT_K_BASE};
use dnam_vm::Tier;

use crate::solver::eval::PooledPParamsF64;
use crate::solver::model::{SonaV5ModelF64, StripDStageF64};
use crate::solver::pooled::op_t_quad::is_op_t_quad_active;

use super::super::TierParamMask;

pub(super) const TANH_U_LIMIT: f64 = 6.5;
/// Canonical upper bound on reduced-manifold `TPT-SVF` damping `k = 1 / Q` (`LogBox` `eta = ln k`).
pub const SVF_K_MAX: f64 = 4.0;
/// Lower clamp on SVF damping `k` for Poincaré upper-half-plane `H_0` preconditioning (`Q = 20`).
pub const POINCARE_H2_MIN_K: f64 = 0.05;
/// Upper reference clamp on SVF damping `k` for Poincaré upper-half-plane `H_0` preconditioning
/// (`k_ref = 1 / sqrt(2)`, matching `AtomicStripParamsHot::identity_silent()` Butterworth default
/// damping: resonant high-`Q` poles `k < k_ref` receive up to `200:1` hyperbolic stiffness
/// neutralization while default Butterworth and broad/overdamped SVFs `k >= k_ref` keep `1.0`).
pub const POINCARE_H2_MAX_K: f64 = core::f64::consts::FRAC_1_SQRT_2;

const _: () = assert!(
    SVF_K_MAX == 4.0
        && SVF_K_MAX <= MAX_LTV_TPT_K_BASE as f64
        && POINCARE_H2_MIN_K == 0.05
        && POINCARE_H2_MAX_K > 0.707
        && POINCARE_H2_MAX_K < 0.708
        && POINCARE_H2_MIN_K < POINCARE_H2_MAX_K
        && POINCARE_H2_MAX_K <= SVF_K_MAX
);

/// Resolves `(min_k, max_k)` bounds for reduced-manifold `LogBox` (`eta = ln k`) SVF damping.
#[inline]
pub(super) fn resolve_svf_k_bounds(mask: TierParamMask) -> (f64, f64) {
    let max_k = f64::from(MAX_LTV_TPT_K_BASE).min(SVF_K_MAX);
    let min_k = if mask.min_svf_k.is_finite() {
        mask.min_svf_k.clamp(POINCARE_H2_MIN_K, max_k * 0.5)
    } else {
        POINCARE_H2_MIN_K
    };
    (min_k, max_k)
}

/// Computes the Amari Poincaré upper-half-plane (`H^2`) diagonal `H_0` preconditioner scale
/// `(clamp(k, 0.05, 1 / sqrt(2)) / (1 / sqrt(2)))^2 in [0.005, 1.0]` normalized at Butterworth
/// default damping `k_ref = FRAC_1_SQRT_2` for a `TPT-SVF` `log2_fc_hz` coordinate (`ADR-0030`,
/// `ref[train.pipeline.backbone-trajectory-opt]`).
#[inline]
#[must_use]
pub fn poincare_h0_scale_for_k(k: f64) -> f64 {
    let kc = if k.is_finite() {
        k.clamp(POINCARE_H2_MIN_K, POINCARE_H2_MAX_K)
    } else {
        POINCARE_H2_MAX_K
    };
    let ratio = kc / POINCARE_H2_MAX_K;
    (ratio * ratio).clamp(0.0, 1.0)
}
pub(super) const M_CAYLEY_CHOL_DIAG_MIN: f64 = 5.0e-2;
pub(super) const M_CAYLEY_CHOL_DIAG_MAX: f64 = 8.0;
pub(super) const M_CAYLEY_CHOL_OFFDIAG_MAX: f64 = 2.5;
pub(super) const M_CAYLEY_SKEW_MAX: f64 = 6.0;
pub(super) const TAU_INV_SHIFT_HZ: f64 = 0.25;
pub(super) const TAU_ASYM_MIN_HZ: f64 = 0.05;
pub(super) const TAU_INV_MAX_HZ: f64 = 20_000.0;
pub(super) const THETA_LIN_SHIFT: f64 = 1.0e-3;
pub(super) const THETA_LIN_MAX: f64 = 8.0;
pub(super) const C_KNEE_MIN: f64 = 1.0e-3;
pub(super) const C_KNEE_MAX: f64 = 16.0;
pub(super) const T_REFL_OPT_MIN_DELAY_48K: f64 = 1.5;
pub(super) const T_REFL_OPT_MAX_DELAY_48K: f64 = 4_094.0;
pub(super) const T_REFL_OPT_MIN_DAMP_LOG2: f64 = 4.0;
pub(super) const T_REFL_OPT_MAX_DAMP_LOG2: f64 = 17.5;

#[inline]
pub(super) fn model_has_active_pooled_p(model: &SonaV5ModelF64) -> bool {
    PooledPParamsF64::from_model(
        &model.pooled_p,
        model.sample_rate_hz,
        usize::from(model.oversample_factor.max(1)),
    )
    .active
}

#[inline]
pub(super) fn model_has_active_vt_for_tier(model: &SonaV5ModelF64, tier: Tier) -> bool {
    if model.pooled_p.crossbar_op_gains[1].abs() <= 1.0e-12 {
        return false;
    }
    let max_q = SonaV5ModelF64::tier_transport_quad_count(tier);
    (0..max_q).any(|q| {
        is_op_t_quad_active(&model.transport_quads[q])
            && (0..4).any(|k| {
                let w = model.temporal_route.opt_to_lr[q * 4 + k];
                w[0].abs() > 1.0e-12 || w[1].abs() > 1.0e-12
            })
    })
}

#[inline]
pub(crate) fn lane_is_asymmetric_pair(d: &StripDStageF64, lane: usize) -> bool {
    d.tau_atk_inv_hz[lane] > 0.0 && d.tau_rel_inv_hz[lane] > 0.0
}

#[inline]
pub(crate) fn lane_uses_tau_rel(d: &StripDStageF64, lane: usize) -> bool {
    if d.tau_rel_inv_hz[lane] > 0.0 {
        true
    } else if d.tau_atk_inv_hz[lane] > 0.0 {
        false
    } else {
        lane >= 2
    }
}

#[inline]
pub(super) fn encode_tanh_box(v: f64, lo: f64, hi: f64) -> f64 {
    let mid = 0.5 * (lo + hi);
    let half = (0.5 * (hi - lo)).max(1.0e-12);
    let vf = if v.is_finite() { v } else { mid };
    let t_lim = TANH_U_LIMIT.tanh();
    let t = ((vf - mid) / half).clamp(-t_lim, t_lim);
    t.atanh().clamp(-TANH_U_LIMIT, TANH_U_LIMIT)
}

#[inline]
pub(super) fn decode_tanh_box_and_deriv(u: f64, lo: f64, hi: f64) -> (f64, f64) {
    let mid = 0.5 * (lo + hi);
    let half = 0.5 * (hi - lo);
    let uc = if u.is_finite() {
        u.clamp(-TANH_U_LIMIT, TANH_U_LIMIT)
    } else {
        0.0
    };
    let th = uc.tanh();
    let sech2 = 1.0 - th * th;
    (mid + half * th, half * sech2)
}

#[inline]
pub(super) fn encode_shifted_log(v: f64, shift: f64, max_v: f64) -> (f64, f64, f64) {
    let lo_u = shift.ln();
    let hi_u = (max_v + shift).ln();
    let vc = if v.is_finite() {
        v.clamp(0.0, max_v)
    } else {
        0.0
    };
    ((vc + shift).ln().clamp(lo_u, hi_u), lo_u, hi_u)
}

#[inline]
pub(super) fn decode_shifted_log_and_deriv(u: f64, shift: f64, max_v: f64) -> (f64, f64) {
    let lo_u = shift.ln();
    let hi_u = (max_v + shift).ln();
    let uc = if u.is_finite() {
        u.clamp(lo_u, hi_u)
    } else {
        lo_u
    };
    let eu = uc.exp();
    ((eu - shift).clamp(0.0, max_v), eu)
}

#[inline]
pub(super) fn encode_pos_log(v: f64, min_v: f64, max_v: f64) -> (f64, f64, f64) {
    let lo_u = min_v.ln();
    let hi_u = max_v.ln();
    let vc = if v.is_finite() {
        v.clamp(min_v, max_v)
    } else {
        (min_v * max_v).sqrt()
    };
    (vc.ln().clamp(lo_u, hi_u), lo_u, hi_u)
}

#[inline]
pub(super) fn decode_pos_log_and_deriv(u: f64, min_v: f64, max_v: f64) -> (f64, f64) {
    let lo_u = min_v.ln();
    let hi_u = max_v.ln();
    let uc = if u.is_finite() {
        u.clamp(lo_u, hi_u)
    } else {
        0.5 * (lo_u + hi_u)
    };
    let v = uc.exp().clamp(min_v, max_v);
    (v, v)
}

pub(super) struct ParamPacker {
    pub(super) x: Vec<f64>,
    pub(super) lo: Vec<f64>,
    pub(super) hi: Vec<f64>,
}

impl ParamPacker {
    pub(super) fn with_capacity(cap: usize) -> Self {
        Self {
            x: Vec::with_capacity(cap),
            lo: Vec::with_capacity(cap),
            hi: Vec::with_capacity(cap),
        }
    }

    #[inline]
    pub(super) fn push_lin(&mut self, v: f64, l: f64, h: f64) {
        self.x.push(v.clamp(l, h));
        self.lo.push(l);
        self.hi.push(h);
    }

    #[inline]
    pub(super) fn push_tanh(&mut self, v: f64, l: f64, h: f64) {
        self.x.push(encode_tanh_box(v, l, h));
        self.lo.push(-TANH_U_LIMIT);
        self.hi.push(TANH_U_LIMIT);
    }
}

pub(super) fn pack_strip_d_stage(
    p: &mut ParamPacker,
    ds: &StripDStageF64,
    is_stereo: bool,
    has_p: bool,
) {
    let max_beta = f64::from(MAX_DYN_D_BETA);
    let max_bdyn = f64::from(MAX_DYN_D_B_DYN);
    let max_wp = f64::from(MAX_DYN_D_W_P);
    for l in 0..4 {
        if lane_is_asymmetric_pair(ds, l) {
            let (ua, la, ha) =
                encode_pos_log(ds.tau_atk_inv_hz[l], TAU_ASYM_MIN_HZ, TAU_INV_MAX_HZ);
            let (ur, lr, hr) =
                encode_pos_log(ds.tau_rel_inv_hz[l], TAU_ASYM_MIN_HZ, TAU_INV_MAX_HZ);
            p.push_lin(ua, la, ha);
            p.push_lin(ur, lr, hr);
        } else {
            let rate = if lane_uses_tau_rel(ds, l) {
                ds.tau_rel_inv_hz[l]
            } else {
                ds.tau_atk_inv_hz[l]
            };
            let (u_tau, lo_tau, hi_tau) =
                encode_shifted_log(rate, TAU_INV_SHIFT_HZ, TAU_INV_MAX_HZ);
            p.push_lin(u_tau, lo_tau, hi_tau);
        }
        p.push_lin(ds.beta_rect[l], 0.0, max_beta);
        p.push_tanh(ds.beta_signed[l], -max_beta, max_beta);
        if is_stereo {
            p.push_lin(ds.stereo_link[l], 0.0, 1.0);
        }
        let (u_th, lo_th, hi_th) =
            encode_shifted_log(ds.vca_theta_lin[l], THETA_LIN_SHIFT, THETA_LIN_MAX);
        p.push_lin(u_th, lo_th, hi_th);
        let (u_kn, lo_kn, hi_kn) = encode_pos_log(ds.vca_c_knee[l], C_KNEE_MIN, C_KNEE_MAX);
        p.push_lin(u_kn, lo_kn, hi_kn);
        p.push_tanh(ds.vca_l_scale[l], -12.0, 8.0);
        p.push_tanh(ds.vca_slope[l], -4.0, 4.0);
        p.push_tanh(ds.vca_b_makeup[l], -5.0, 4.0);
        p.push_tanh(ds.b_dyn[l], -max_bdyn, max_bdyn);
        if has_p {
            p.push_tanh(ds.w_p[l], -max_wp, max_wp);
        }
    }
}

pub(super) fn unpack_strip_d_stage(
    ds: &mut StripDStageF64,
    is_stereo: bool,
    has_p: bool,
    next: &mut impl FnMut() -> f64,
) {
    let max_beta = f64::from(MAX_DYN_D_BETA);
    let max_bdyn = f64::from(MAX_DYN_D_B_DYN);
    let max_wp = f64::from(MAX_DYN_D_W_P);
    for l in 0..4 {
        if lane_is_asymmetric_pair(ds, l) {
            ds.tau_atk_inv_hz[l] =
                decode_pos_log_and_deriv(next(), TAU_ASYM_MIN_HZ, TAU_INV_MAX_HZ).0;
            ds.tau_rel_inv_hz[l] =
                decode_pos_log_and_deriv(next(), TAU_ASYM_MIN_HZ, TAU_INV_MAX_HZ).0;
        } else {
            let use_rel = lane_uses_tau_rel(ds, l);
            let rate = decode_shifted_log_and_deriv(next(), TAU_INV_SHIFT_HZ, TAU_INV_MAX_HZ).0;
            if use_rel {
                ds.tau_rel_inv_hz[l] = rate;
                ds.tau_atk_inv_hz[l] = 0.0;
            } else {
                ds.tau_atk_inv_hz[l] = rate;
                ds.tau_rel_inv_hz[l] = 0.0;
            }
        }
        ds.beta_rect[l] = next().clamp(0.0, max_beta);
        ds.beta_signed[l] = decode_tanh_box_and_deriv(next(), -max_beta, max_beta).0;
        ds.stereo_link[l] = if is_stereo {
            next().clamp(0.0, 1.0)
        } else {
            0.0
        };
        ds.vca_theta_lin[l] =
            decode_shifted_log_and_deriv(next(), THETA_LIN_SHIFT, THETA_LIN_MAX).0;
        ds.vca_c_knee[l] = decode_pos_log_and_deriv(next(), C_KNEE_MIN, C_KNEE_MAX).0;
        ds.vca_l_scale[l] = decode_tanh_box_and_deriv(next(), -12.0, 8.0).0;
        ds.vca_slope[l] = decode_tanh_box_and_deriv(next(), -4.0, 4.0).0;
        ds.vca_b_makeup[l] = decode_tanh_box_and_deriv(next(), -5.0, 4.0).0;
        ds.b_dyn[l] = decode_tanh_box_and_deriv(next(), -max_bdyn, max_bdyn).0;
        ds.w_p[l] = if has_p {
            decode_tanh_box_and_deriv(next(), -max_wp, max_wp).0
        } else {
            0.0
        };
    }
}

pub(super) fn pullback_strip_d_stage(
    g: &mut Vec<f64>,
    ds: &StripDStageF64,
    dg: &StripDStageF64,
    is_stereo: bool,
    has_p: bool,
) {
    let max_beta = f64::from(MAX_DYN_D_BETA);
    let max_bdyn = f64::from(MAX_DYN_D_B_DYN);
    let max_wp = f64::from(MAX_DYN_D_W_P);
    let pull_tanh = |v: f64, gv: f64, l: f64, h: f64| -> f64 {
        let u = encode_tanh_box(v, l, h);
        gv * decode_tanh_box_and_deriv(u, l, h).1
    };
    for l in 0..4 {
        if lane_is_asymmetric_pair(ds, l) {
            let (ua, _, _) = encode_pos_log(ds.tau_atk_inv_hz[l], TAU_ASYM_MIN_HZ, TAU_INV_MAX_HZ);
            let (ur, _, _) = encode_pos_log(ds.tau_rel_inv_hz[l], TAU_ASYM_MIN_HZ, TAU_INV_MAX_HZ);
            g.push(
                dg.tau_atk_inv_hz[l]
                    * decode_pos_log_and_deriv(ua, TAU_ASYM_MIN_HZ, TAU_INV_MAX_HZ).1,
            );
            g.push(
                dg.tau_rel_inv_hz[l]
                    * decode_pos_log_and_deriv(ur, TAU_ASYM_MIN_HZ, TAU_INV_MAX_HZ).1,
            );
        } else {
            let use_rel = lane_uses_tau_rel(ds, l);
            let (rate, grate) = if use_rel {
                (ds.tau_rel_inv_hz[l], dg.tau_rel_inv_hz[l])
            } else {
                (ds.tau_atk_inv_hz[l], dg.tau_atk_inv_hz[l])
            };
            let (u_tau, _, _) = encode_shifted_log(rate, TAU_INV_SHIFT_HZ, TAU_INV_MAX_HZ);
            g.push(grate * decode_shifted_log_and_deriv(u_tau, TAU_INV_SHIFT_HZ, TAU_INV_MAX_HZ).1);
        }
        g.push(dg.beta_rect[l]);
        g.push(pull_tanh(
            ds.beta_signed[l],
            dg.beta_signed[l],
            -max_beta,
            max_beta,
        ));
        if is_stereo {
            g.push(dg.stereo_link[l]);
        }
        let (u_th, _, _) = encode_shifted_log(ds.vca_theta_lin[l], THETA_LIN_SHIFT, THETA_LIN_MAX);
        g.push(
            dg.vca_theta_lin[l]
                * decode_shifted_log_and_deriv(u_th, THETA_LIN_SHIFT, THETA_LIN_MAX).1,
        );
        let (u_kn, _, _) = encode_pos_log(ds.vca_c_knee[l], C_KNEE_MIN, C_KNEE_MAX);
        g.push(dg.vca_c_knee[l] * decode_pos_log_and_deriv(u_kn, C_KNEE_MIN, C_KNEE_MAX).1);
        g.push(pull_tanh(ds.vca_l_scale[l], dg.vca_l_scale[l], -12.0, 8.0));
        g.push(pull_tanh(ds.vca_slope[l], dg.vca_slope[l], -4.0, 4.0));
        g.push(pull_tanh(ds.vca_b_makeup[l], dg.vca_b_makeup[l], -5.0, 4.0));
        g.push(pull_tanh(ds.b_dyn[l], dg.b_dyn[l], -max_bdyn, max_bdyn));
        if has_p {
            g.push(pull_tanh(ds.w_p[l], dg.w_p[l], -max_wp, max_wp));
        }
    }
}
