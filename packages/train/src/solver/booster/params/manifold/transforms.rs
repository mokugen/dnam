//! Smooth bijective scalar parameter transforms (`tanh` box, shifted-log, positive-log) and
//! helper probes for reduced-manifold single-tier packing (`ADR-0030`).

use dnam_vm::Tier;

use crate::solver::eval::PooledPParamsF64;
use crate::solver::model::{SonaV5ModelF64, StripDStageF64};
use crate::solver::pooled::op_t_quad::is_op_t_quad_active;

pub(super) const TANH_U_LIMIT: f64 = 6.5;
pub(super) const M_CAYLEY_CHOL_DIAG_MIN: f64 = 5.0e-2;
pub(super) const M_CAYLEY_CHOL_DIAG_MAX: f64 = 8.0;
pub(super) const M_CAYLEY_CHOL_OFFDIAG_MAX: f64 = 2.5;
pub(super) const M_CAYLEY_SKEW_MAX: f64 = 6.0;
pub(super) const TAU_INV_SHIFT_HZ: f64 = 0.25;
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
