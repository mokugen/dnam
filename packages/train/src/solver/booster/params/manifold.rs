//! 7-Atom reduced-manifold single-tier parameter packing, unpacking, and exact analytical
//! chain-rule gradient pullback (`ADR-0030`, `ref[train.pipeline.backbone-trajectory-opt]`,
//! `ref[train.pipeline.joint-qat-monotone-and-stat]`).
//!
//! Eliminates all `48` collinear linear `W_ro` floats per strip, `G_di`, and linear `T_sparse_ER`
//! tap gains from first-order `L-BFGS` coordinates (projected in `< 0.5 ms` closed form by
//! `PreweightedVarProContext`), while unlocking:
//! - Krein–Cayley contractive `M_0..M_3` (`||M_c||_2 <= 1`, `M_c(0) = I_4`) + `ms_couple_c`,
//! - Full bidirectional dynamic `D_0..D_3` (`log tau_att`, `log tau_rel`, `beta_rect`,
//!   `beta_signed`, `stereo_link`, `log vca_threshold`, `log vca_knee`, `vca_l_scale`,
//!   `vca_slope`, `vca_b_makeup`, `b_dyn`, and `w_p`),
//! - Causal `L_1..L_3` LTV couplings `(env_w_g, env_w_k, p_w_g)` (preserving `L_0.env_w_* == 0.0`).

use dnam_kernels::{
    L_MODAL_MAX_K, L_MODAL_MIN_K, MAX_DYN_D_B_DYN, MAX_DYN_D_BETA, MAX_DYN_D_W_P,
    MAX_LTV_OCT_WEIGHT, MAX_LTV_TPT_K_BASE, MAX_LTV_TPT_W_K, MAX_MIX_M_MS_COUPLE,
    MAX_SHAPE_S_DRIVE, MAX_SHAPE_S_G_EVEN, SONA_V5_CELLS_PER_STRIP, SONA_V5_STAGES_L,
};

use crate::solver::eval::{PooledPParamsF64, SonaV5EvalGrads};
use crate::solver::model::{MAX_LOG2_FC_HZ, MIN_LOG2_FC_HZ, SonaV5ModelF64, StripDStageF64};

use super::super::wire_snap::{
    tier_new_l_modal_range, tier_new_strip_range, tier_new_t_dense_range,
};
use super::TierParamMask;
use super::cayley_m::{
    KREIN_CAYLEY_M4_DIM, decode_contractive_m4, encode_contractive_m4,
    is_krein_cayley_chol_diag_slot, pullback_contractive_m4,
};

const TANH_U_LIMIT: f64 = 6.5;
const M_CAYLEY_CHOL_DIAG_MIN: f64 = 5.0e-2;
const M_CAYLEY_CHOL_DIAG_MAX: f64 = 8.0;
const M_CAYLEY_CHOL_OFFDIAG_MAX: f64 = 2.5;
const M_CAYLEY_SKEW_MAX: f64 = 6.0;
const TAU_INV_SHIFT_HZ: f64 = 0.25;
const TAU_INV_MAX_HZ: f64 = 20_000.0;
const THETA_LIN_SHIFT: f64 = 1.0e-3;
const THETA_LIN_MAX: f64 = 8.0;
const C_KNEE_MIN: f64 = 1.0e-3;
const C_KNEE_MAX: f64 = 16.0;

#[inline]
fn model_has_active_pooled_p(model: &SonaV5ModelF64) -> bool {
    PooledPParamsF64::from_model(
        &model.pooled_p,
        model.sample_rate_hz,
        usize::from(model.oversample_factor.max(1)),
    )
    .active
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
fn encode_tanh_box(v: f64, lo: f64, hi: f64) -> f64 {
    let mid = 0.5 * (lo + hi);
    let half = (0.5 * (hi - lo)).max(1.0e-12);
    let vf = if v.is_finite() { v } else { mid };
    let t_lim = TANH_U_LIMIT.tanh();
    let t = ((vf - mid) / half).clamp(-t_lim, t_lim);
    t.atanh().clamp(-TANH_U_LIMIT, TANH_U_LIMIT)
}

#[inline]
fn decode_tanh_box_and_deriv(u: f64, lo: f64, hi: f64) -> (f64, f64) {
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
fn encode_shifted_log(v: f64, shift: f64, max_v: f64) -> (f64, f64, f64) {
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
fn decode_shifted_log_and_deriv(u: f64, shift: f64, max_v: f64) -> (f64, f64) {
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
fn encode_pos_log(v: f64, min_v: f64, max_v: f64) -> (f64, f64, f64) {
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
fn decode_pos_log_and_deriv(u: f64, min_v: f64, max_v: f64) -> (f64, f64) {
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

struct ParamPacker {
    x: Vec<f64>,
    lo: Vec<f64>,
    hi: Vec<f64>,
}

impl ParamPacker {
    fn with_capacity(cap: usize) -> Self {
        Self {
            x: Vec::with_capacity(cap),
            lo: Vec::with_capacity(cap),
            hi: Vec::with_capacity(cap),
        }
    }

    #[inline]
    fn push_lin(&mut self, v: f64, l: f64, h: f64) {
        self.x.push(v.clamp(l, h));
        self.lo.push(l);
        self.hi.push(h);
    }

    #[inline]
    fn push_tanh(&mut self, v: f64, l: f64, h: f64) {
        self.x.push(encode_tanh_box(v, l, h));
        self.lo.push(-TANH_U_LIMIT);
        self.hi.push(TANH_U_LIMIT);
    }
}

/// Packs active single-tier reduced-manifold parameters (`theta_red`) and outer box bounds
/// `(lo, hi)` from `model`, excluding `[W_ro, G_di]` and linear `T_sparse_ER` tap gains.
#[must_use]
pub fn pack_tier_params(
    model: &SonaV5ModelF64,
    mask: TierParamMask,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let has_p = model_has_active_pooled_p(model);
    let mut p = ParamPacker::with_capacity(512);

    let max_k = f64::from(MAX_LTV_TPT_K_BASE);
    let max_oct = f64::from(MAX_LTV_OCT_WEIGHT);
    let max_wk = f64::from(MAX_LTV_TPT_W_K);
    let max_ms = f64::from(MAX_MIX_M_MS_COUPLE);
    let max_beta = f64::from(MAX_DYN_D_BETA);
    let max_bdyn = f64::from(MAX_DYN_D_B_DYN);
    let max_wp = f64::from(MAX_DYN_D_W_P);
    let max_drv = f64::from(MAX_SHAPE_S_DRIVE).min(12.0);
    let max_even = f64::from(MAX_SHAPE_S_G_EVEN);

    for s in tier_new_strip_range(mask.tier) {
        let st = &model.strips[s];
        for l in 0..4 {
            p.push_tanh(st.w_in_mid[l], -4.0, 4.0);
        }
        if mask.is_stereo {
            for l in 0..4 {
                p.push_tanh(st.w_in_side[l], -4.0, 4.0);
            }
        }
        for i in 0..SONA_V5_STAGES_L {
            for l in 0..4 {
                p.push_tanh(st.stages_l[i].log2_fc_hz[l], MIN_LOG2_FC_HZ, MAX_LOG2_FC_HZ);
                p.push_tanh(st.stages_l[i].k[l], 0.05, max_k);
            }
            if i < SONA_V5_CELLS_PER_STRIP {
                for l in 0..4 {
                    p.push_tanh(st.stages_l[i].c_u[l], -4.0, 4.0);
                    p.push_tanh(st.stages_l[i].c_lp[l], -4.0, 4.0);
                    p.push_tanh(st.stages_l[i].c_bp[l], -4.0, 4.0);
                }
                if i > 0 {
                    for l in 0..4 {
                        p.push_tanh(st.stages_l[i].env_w_g[l], -max_oct, max_oct);
                        p.push_lin(st.stages_l[i].env_w_k[l], 0.0, max_wk);
                        if has_p {
                            p.push_tanh(st.stages_l[i].p_w_g[l], -max_oct, max_oct);
                        }
                    }
                }
            }
        }
        for c in 0..SONA_V5_CELLS_PER_STRIP {
            let u_m = encode_contractive_m4(&st.stages_m[c].cols);
            for (k, &uk) in u_m.iter().enumerate() {
                if is_krein_cayley_chol_diag_slot(k) {
                    let (u_d, lo_d, hi_d) =
                        encode_pos_log(uk, M_CAYLEY_CHOL_DIAG_MIN, M_CAYLEY_CHOL_DIAG_MAX);
                    p.push_lin(u_d, lo_d, hi_d);
                } else if k < 6 {
                    p.push_lin(uk, -M_CAYLEY_SKEW_MAX, M_CAYLEY_SKEW_MAX);
                } else {
                    p.push_lin(uk, -M_CAYLEY_CHOL_OFFDIAG_MAX, M_CAYLEY_CHOL_OFFDIAG_MAX);
                }
            }
            if mask.is_stereo {
                p.push_lin(st.stages_m[c].ms_couple, 0.0, max_ms);
            }

            let ds = &st.stages_d[c];
            for l in 0..4 {
                let rate = if lane_uses_tau_rel(ds, l) {
                    ds.tau_rel_inv_hz[l]
                } else {
                    ds.tau_atk_inv_hz[l]
                };
                let (u_tau, lo_tau, hi_tau) =
                    encode_shifted_log(rate, TAU_INV_SHIFT_HZ, TAU_INV_MAX_HZ);
                p.push_lin(u_tau, lo_tau, hi_tau);
                p.push_lin(ds.beta_rect[l], 0.0, max_beta);
                p.push_tanh(ds.beta_signed[l], -max_beta, max_beta);
                if mask.is_stereo {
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

            let ss = &st.stages_s[c];
            for l in 0..4 {
                p.push_lin(ss.drive[l], 0.0, max_drv);
                p.push_tanh(ss.g_even[l], -max_even, max_even);
                p.push_lin(ss.wf_mix[l], 0.0, 1.0);
                p.push_lin(ss.lin_mix[l], 0.0, 1.0);
            }
        }
    }

    if mask.opt_acoustic {
        for k in tier_new_t_dense_range(mask.tier) {
            p.push_lin(model.t_dense_l[k], -2.0, 2.0);
            if mask.is_stereo {
                p.push_lin(model.t_dense_r[k], -2.0, 2.0);
            }
        }
        for m in tier_new_l_modal_range(mask.tier) {
            let b = &model.l_modal[m];
            p.push_tanh(b.log2_fc_hz, MIN_LOG2_FC_HZ, MAX_LOG2_FC_HZ);
            p.push_tanh(b.k, f64::from(L_MODAL_MIN_K), f64::from(L_MODAL_MAX_K));
            p.push_lin(b.w_lp_l, -8.0, 8.0);
            p.push_lin(b.w_bp_l, -8.0, 8.0);
            if mask.is_stereo {
                p.push_lin(b.w_lp_r, -8.0, 8.0);
                p.push_lin(b.w_bp_r, -8.0, 8.0);
            }
        }
    }

    (p.x, p.lo, p.hi)
}

/// Unpacks reduced-manifold vector `x` back into `model` (touching strictly `mask.tier`'s owned
/// reduced-manifold parameters while leaving `[W_ro, G_di]` and `T_sparse_ER` gains to `VarPro`).
pub fn unpack_tier_params(model: &mut SonaV5ModelF64, mask: TierParamMask, x: &[f64]) {
    let has_p = model_has_active_pooled_p(model);
    let mut idx = 0_usize;
    let mut next = || {
        let v = x[idx];
        idx += 1;
        v
    };

    let max_k = f64::from(MAX_LTV_TPT_K_BASE);
    let max_oct = f64::from(MAX_LTV_OCT_WEIGHT);
    let max_wk = f64::from(MAX_LTV_TPT_W_K);
    let max_ms = f64::from(MAX_MIX_M_MS_COUPLE);
    let max_beta = f64::from(MAX_DYN_D_BETA);
    let max_bdyn = f64::from(MAX_DYN_D_B_DYN);
    let max_wp = f64::from(MAX_DYN_D_W_P);
    let max_drv = f64::from(MAX_SHAPE_S_DRIVE).min(12.0);
    let max_even = f64::from(MAX_SHAPE_S_G_EVEN);

    for s in tier_new_strip_range(mask.tier) {
        let st = &mut model.strips[s];
        for l in 0..4 {
            st.w_in_mid[l] = decode_tanh_box_and_deriv(next(), -4.0, 4.0).0;
        }
        if mask.is_stereo {
            for l in 0..4 {
                st.w_in_side[l] = decode_tanh_box_and_deriv(next(), -4.0, 4.0).0;
            }
        } else {
            st.w_in_side = [0.0; 4];
        }
        for i in 0..SONA_V5_STAGES_L {
            for l in 0..4 {
                st.stages_l[i].log2_fc_hz[l] =
                    decode_tanh_box_and_deriv(next(), MIN_LOG2_FC_HZ, MAX_LOG2_FC_HZ).0;
                st.stages_l[i].k[l] = decode_tanh_box_and_deriv(next(), 0.05, max_k).0;
            }
            if i < SONA_V5_CELLS_PER_STRIP {
                for l in 0..4 {
                    st.stages_l[i].c_u[l] = decode_tanh_box_and_deriv(next(), -4.0, 4.0).0;
                    st.stages_l[i].c_lp[l] = decode_tanh_box_and_deriv(next(), -4.0, 4.0).0;
                    st.stages_l[i].c_bp[l] = decode_tanh_box_and_deriv(next(), -4.0, 4.0).0;
                }
                if i == 0 {
                    st.stages_l[0].env_w_g = [0.0; 4];
                    st.stages_l[0].env_w_k = [0.0; 4];
                } else {
                    for l in 0..4 {
                        st.stages_l[i].env_w_g[l] =
                            decode_tanh_box_and_deriv(next(), -max_oct, max_oct).0;
                        st.stages_l[i].env_w_k[l] = next().clamp(0.0, max_wk);
                        if has_p {
                            st.stages_l[i].p_w_g[l] =
                                decode_tanh_box_and_deriv(next(), -max_oct, max_oct).0;
                        } else {
                            st.stages_l[i].p_w_g[l] = 0.0;
                        }
                    }
                }
            }
        }
        for c in 0..SONA_V5_CELLS_PER_STRIP {
            let mut u_m = [0.0_f64; KREIN_CAYLEY_M4_DIM];
            for (k, slot) in u_m.iter_mut().enumerate() {
                *slot = if is_krein_cayley_chol_diag_slot(k) {
                    decode_pos_log_and_deriv(next(), M_CAYLEY_CHOL_DIAG_MIN, M_CAYLEY_CHOL_DIAG_MAX)
                        .0
                } else if k < 6 {
                    next().clamp(-M_CAYLEY_SKEW_MAX, M_CAYLEY_SKEW_MAX)
                } else {
                    next().clamp(-M_CAYLEY_CHOL_OFFDIAG_MAX, M_CAYLEY_CHOL_OFFDIAG_MAX)
                };
            }
            st.stages_m[c].cols = decode_contractive_m4(&u_m);
            st.stages_m[c].ms_couple = if mask.is_stereo {
                next().clamp(0.0, max_ms)
            } else {
                0.0
            };

            let ds = &mut st.stages_d[c];
            for l in 0..4 {
                let use_rel = lane_uses_tau_rel(ds, l);
                let rate = decode_shifted_log_and_deriv(next(), TAU_INV_SHIFT_HZ, TAU_INV_MAX_HZ).0;
                if use_rel {
                    ds.tau_rel_inv_hz[l] = rate;
                    ds.tau_atk_inv_hz[l] = 0.0;
                } else {
                    ds.tau_atk_inv_hz[l] = rate;
                    ds.tau_rel_inv_hz[l] = 0.0;
                }
                ds.beta_rect[l] = next().clamp(0.0, max_beta);
                ds.beta_signed[l] = decode_tanh_box_and_deriv(next(), -max_beta, max_beta).0;
                ds.stereo_link[l] = if mask.is_stereo {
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

            let ss = &mut st.stages_s[c];
            for l in 0..4 {
                ss.drive[l] = next().clamp(0.0, max_drv);
                ss.g_even[l] = decode_tanh_box_and_deriv(next(), -max_even, max_even).0;
                ss.wf_mix[l] = next().clamp(0.0, 1.0);
                ss.lin_mix[l] = next().clamp(0.0, 1.0);
            }
        }
    }

    if mask.opt_acoustic {
        for k in tier_new_t_dense_range(mask.tier) {
            model.t_dense_l[k] = next().clamp(-2.0, 2.0);
            model.t_dense_r[k] = if mask.is_stereo {
                next().clamp(-2.0, 2.0)
            } else {
                model.t_dense_l[k]
            };
        }
        for m in tier_new_l_modal_range(mask.tier) {
            let b = &mut model.l_modal[m];
            b.log2_fc_hz = decode_tanh_box_and_deriv(next(), MIN_LOG2_FC_HZ, MAX_LOG2_FC_HZ).0;
            b.k = decode_tanh_box_and_deriv(
                next(),
                f64::from(L_MODAL_MIN_K),
                f64::from(L_MODAL_MAX_K),
            )
            .0;
            b.w_lp_l = next().clamp(-8.0, 8.0);
            b.w_bp_l = next().clamp(-8.0, 8.0);
            if mask.is_stereo {
                b.w_lp_r = next().clamp(-8.0, 8.0);
                b.w_bp_r = next().clamp(-8.0, 8.0);
            } else {
                b.w_lp_r = b.w_lp_l;
                b.w_bp_r = b.w_bp_l;
            }
        }
    }
}

/// Pulls physical BPTT sensitivities `grads` back into exact reduced-manifold gradients in 1-to-1
/// correspondence with [`pack_tier_params`].
#[must_use]
pub fn pack_tier_grads(
    model: &SonaV5ModelF64,
    grads: &SonaV5EvalGrads,
    mask: TierParamMask,
) -> Vec<f64> {
    let has_p = model_has_active_pooled_p(model);
    let mut g = Vec::with_capacity(512);
    let pull_tanh = |v: f64, gv: f64, l: f64, h: f64| -> f64 {
        let u = encode_tanh_box(v, l, h);
        gv * decode_tanh_box_and_deriv(u, l, h).1
    };

    let max_k = f64::from(MAX_LTV_TPT_K_BASE);
    let max_oct = f64::from(MAX_LTV_OCT_WEIGHT);
    let max_beta = f64::from(MAX_DYN_D_BETA);
    let max_bdyn = f64::from(MAX_DYN_D_B_DYN);
    let max_wp = f64::from(MAX_DYN_D_W_P);
    let max_even = f64::from(MAX_SHAPE_S_G_EVEN);

    for s in tier_new_strip_range(mask.tier) {
        let st = &model.strips[s];
        let sg = &grads.strips[s];
        for l in 0..4 {
            g.push(pull_tanh(st.w_in_mid[l], sg.w_in_mid[l], -4.0, 4.0));
        }
        if mask.is_stereo {
            for l in 0..4 {
                g.push(pull_tanh(st.w_in_side[l], sg.w_in_side[l], -4.0, 4.0));
            }
        }
        for i in 0..SONA_V5_STAGES_L {
            for l in 0..4 {
                g.push(pull_tanh(
                    st.stages_l[i].log2_fc_hz[l],
                    sg.stages_l[i].log2_fc_hz[l],
                    MIN_LOG2_FC_HZ,
                    MAX_LOG2_FC_HZ,
                ));
                g.push(pull_tanh(
                    st.stages_l[i].k[l],
                    sg.stages_l[i].k[l],
                    0.05,
                    max_k,
                ));
            }
            if i < SONA_V5_CELLS_PER_STRIP {
                for l in 0..4 {
                    g.push(pull_tanh(
                        st.stages_l[i].c_u[l],
                        sg.stages_l[i].c_u[l],
                        -4.0,
                        4.0,
                    ));
                    g.push(pull_tanh(
                        st.stages_l[i].c_lp[l],
                        sg.stages_l[i].c_lp[l],
                        -4.0,
                        4.0,
                    ));
                    g.push(pull_tanh(
                        st.stages_l[i].c_bp[l],
                        sg.stages_l[i].c_bp[l],
                        -4.0,
                        4.0,
                    ));
                }
                if i > 0 {
                    for l in 0..4 {
                        g.push(pull_tanh(
                            st.stages_l[i].env_w_g[l],
                            sg.stages_l[i].env_w_g[l],
                            -max_oct,
                            max_oct,
                        ));
                        g.push(sg.stages_l[i].env_w_k[l]);
                        if has_p {
                            g.push(pull_tanh(
                                st.stages_l[i].p_w_g[l],
                                sg.stages_l[i].p_w_g[l],
                                -max_oct,
                                max_oct,
                            ));
                        }
                    }
                }
            }
        }
        for c in 0..SONA_V5_CELLS_PER_STRIP {
            let u_m = encode_contractive_m4(&st.stages_m[c].cols);
            let gm_u = pullback_contractive_m4(&u_m, &sg.stages_m[c].cols);
            for (k, &gk) in gm_u.iter().enumerate() {
                if is_krein_cayley_chol_diag_slot(k) {
                    let (u_d, _, _) =
                        encode_pos_log(u_m[k], M_CAYLEY_CHOL_DIAG_MIN, M_CAYLEY_CHOL_DIAG_MAX);
                    let dl_du = decode_pos_log_and_deriv(
                        u_d,
                        M_CAYLEY_CHOL_DIAG_MIN,
                        M_CAYLEY_CHOL_DIAG_MAX,
                    )
                    .1;
                    g.push(gk * dl_du);
                } else {
                    g.push(gk);
                }
            }
            if mask.is_stereo {
                g.push(sg.stages_m[c].ms_couple);
            }

            let ds = &st.stages_d[c];
            let dg = &sg.stages_d[c];
            for l in 0..4 {
                let use_rel = lane_uses_tau_rel(ds, l);
                let (rate, grate) = if use_rel {
                    (ds.tau_rel_inv_hz[l], dg.tau_rel_inv_hz[l])
                } else {
                    (ds.tau_atk_inv_hz[l], dg.tau_atk_inv_hz[l])
                };
                let (u_tau, _, _) = encode_shifted_log(rate, TAU_INV_SHIFT_HZ, TAU_INV_MAX_HZ);
                g.push(
                    grate * decode_shifted_log_and_deriv(u_tau, TAU_INV_SHIFT_HZ, TAU_INV_MAX_HZ).1,
                );
                g.push(dg.beta_rect[l]);
                g.push(pull_tanh(
                    ds.beta_signed[l],
                    dg.beta_signed[l],
                    -max_beta,
                    max_beta,
                ));
                if mask.is_stereo {
                    g.push(dg.stereo_link[l]);
                }
                let (u_th, _, _) =
                    encode_shifted_log(ds.vca_theta_lin[l], THETA_LIN_SHIFT, THETA_LIN_MAX);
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

            let ss = &st.stages_s[c];
            let sgs = &sg.stages_s[c];
            for l in 0..4 {
                g.push(sgs.drive[l]);
                g.push(pull_tanh(ss.g_even[l], sgs.g_even[l], -max_even, max_even));
                g.push(sgs.wf_mix[l]);
                g.push(sgs.lin_mix[l]);
            }
        }
    }

    if mask.opt_acoustic {
        for k in tier_new_t_dense_range(mask.tier) {
            g.push(if mask.is_stereo {
                grads.t_dense_l[k]
            } else {
                grads.t_dense_l[k] + grads.t_dense_r[k]
            });
            if mask.is_stereo {
                g.push(grads.t_dense_r[k]);
            }
        }
        for m in tier_new_l_modal_range(mask.tier) {
            let b = &model.l_modal[m];
            let bg = &grads.l_modal[m];
            g.push(pull_tanh(
                b.log2_fc_hz,
                bg.log2_fc_hz,
                MIN_LOG2_FC_HZ,
                MAX_LOG2_FC_HZ,
            ));
            g.push(pull_tanh(
                b.k,
                bg.k,
                f64::from(L_MODAL_MIN_K),
                f64::from(L_MODAL_MAX_K),
            ));
            g.push(if mask.is_stereo {
                bg.w_lp_l
            } else {
                bg.w_lp_l + bg.w_lp_r
            });
            g.push(if mask.is_stereo {
                bg.w_bp_l
            } else {
                bg.w_bp_l + bg.w_bp_r
            });
            if mask.is_stereo {
                g.push(bg.w_lp_r);
                g.push(bg.w_bp_r);
            }
        }
    }

    g
}

#[cfg(test)]
mod tests {
    use core::f64::consts::TAU;

    use dnam_vm::Tier;
    use dnam_vm::bin::DNBN_FLAG_STEREO_OUT;

    use crate::solver::booster::seeding::seed_strip_at_erb_peak;
    use crate::solver::eval::{
        SonaV5EvalConfig, eval_v5_model_chunked_bptt, eval_v5_model_forward,
    };

    use super::*;

    #[test]
    fn test_krein_cayley_cholesky_diagonals_stay_positive_bijective_under_large_negative_steps() {
        let sr = 48_000.0;
        let n = 128;
        let in_l: Vec<f64> = (0..n)
            .map(|i| 0.45 * (TAU * 310.0 * (i as f64) / sr).sin())
            .collect();
        let in_r: Vec<f64> = (0..n)
            .map(|i| 0.40 * (TAU * 470.0 * (i as f64) / sr).cos())
            .collect();
        let adj_l: Vec<f64> = (0..n).map(|i| 0.5 * ((i as f64) * 0.19).sin()).collect();
        let adj_r: Vec<f64> = (0..n).map(|i| -0.4 * ((i as f64) * 0.23).cos()).collect();

        let mut model = SonaV5ModelF64::new(sr);
        model.oversample_factor = 1;
        model.header_flags = DNBN_FLAG_STEREO_OUT;
        seed_strip_at_erb_peak(&mut model.strips[0], 680.0, 0, sr, false);
        // Seed non-trivial off-diagonal Cholesky & skew entries on M_0, then apply a large
        // negative step (-4.2) across all M_0 coordinates (which previously crossed L_jj < 0
        // and sign-flipped Cholesky columns by -1x).
        let u_seed = [
            0.25, -0.18, 0.14, -0.22, 0.16, -0.11, 0.07, -0.42, 0.07, 0.31, -0.27, 0.07, 0.19,
            -0.24, 0.28, 0.07,
        ];
        model.strips[0].stages_m[0].cols = decode_contractive_m4(&u_seed);
        model.strips[0].w_ro_lr[0][12..16].copy_from_slice(&[0.55, -0.35, 0.42, -0.38]);
        model.strips[0].w_ro_lr[1][12..16].copy_from_slice(&[-0.48, 0.31, -0.29, 0.44]);

        let mask = TierParamMask {
            tier: Tier::Lite,
            is_stereo: true,
            opt_acoustic: false,
        };
        let (mut x, lo, hi) = pack_tier_params(&model, mask);
        // Locate M_0's 16 coordinates (right after w_in_mid[4] + w_in_side[4] + L_0..L_4).
        // L_0: 8 + 12 = 20; L_1..L_3: 3 * (8 + 12 + 8) = 84; L_4: 8 -> offset = 8 + 20 + 84 + 8 = 120.
        let m0_off = 120_usize;
        for &diag_slot in &[6_usize, 8, 11, 15] {
            let idx = m0_off + diag_slot;
            // Drive diagonal coordinate near the lower edge `ln(5.1e-2)` via a large negative step.
            x[idx] = (5.1e-2_f64.ln()).clamp(lo[idx], hi[idx]);
        }
        unpack_tier_params(&mut model, mask, &x);

        // Verify exact 1-to-1 roundtrip bijection (`pack(unpack(x)) == x`) and strict positivity.
        let u_enc = encode_contractive_m4(&model.strips[0].stages_m[0].cols);
        for &diag_slot in &[6_usize, 8, 11, 15] {
            assert!(
                u_enc[diag_slot] >= M_CAYLEY_CHOL_DIAG_MIN * (1.0 - 1.0e-9),
                "Cholesky diagonal slot {diag_slot} must stay strictly positive: {}",
                u_enc[diag_slot]
            );
        }
        let (x_rt, _, _) = pack_tier_params(&model, mask);
        for k in m0_off..m0_off + KREIN_CAYLEY_M4_DIM {
            assert!(
                (x[k] - x_rt[k]).abs() < 1.0e-9,
                "Krein-Cayley roundtrip drifted at k={k}: {} vs {}",
                x[k],
                x_rt[k]
            );
        }

        // Verify central FD (< 1e-6) across all 16 M_0 coordinates near the lower diagonal edge.
        let cfg = SonaV5EvalConfig {
            tier: Tier::Lite,
            sample_rate_hz: sr,
            oversample_factor: 1,
            ..SonaV5EvalConfig::default()
        };
        let bptt = eval_v5_model_chunked_bptt(&model, &in_l, &in_r, &adj_l, &adj_r, &cfg).unwrap();
        let ana = pack_tier_grads(&model, &bptt.grads, mask);
        let eval_obj = |m: &SonaV5ModelF64| -> f64 {
            let fwd = eval_v5_model_forward(m, &in_l, &in_r, &cfg).unwrap();
            (0..n)
                .map(|i| fwd.out_l[i] * adj_l[i] + fwd.out_r[i] * adj_r[i])
                .sum()
        };
        let eps = 5.0e-6;
        for k in m0_off..m0_off + KREIN_CAYLEY_M4_DIM {
            let mut xp = x.clone();
            let mut xm = x.clone();
            xp[k] += eps;
            xm[k] -= eps;
            let mut mp = model.clone();
            let mut mm = model.clone();
            unpack_tier_params(&mut mp, mask, &xp);
            unpack_tier_params(&mut mm, mask, &xm);
            let fd = (eval_obj(&mp) - eval_obj(&mm)) / (2.0 * eps);
            let rel = (ana[k] - fd).abs() / ana[k].abs().max(fd.abs()).max(1.0e-3);
            assert!(
                rel < 1.0e-6,
                "M_0 near-edge FD mismatch at slot {}: ana={:.10e} fd={:.10e} rel={rel:.3e}",
                k - m0_off,
                ana[k],
                fd
            );
        }

        // Also verify the worst adversarial hypercube corner (all 4 diagonals at lo, chained
        // sub-diagonals at +/-M_CAYLEY_CHOL_OFFDIAG_MAX) never collapses or sign-flips Cholesky.
        let mut x_corner = x.clone();
        for &diag_slot in &[6_usize, 8, 11, 15] {
            x_corner[m0_off + diag_slot] = lo[m0_off + diag_slot];
        }
        x_corner[m0_off + 7] = hi[m0_off + 7];
        x_corner[m0_off + 10] = lo[m0_off + 10];
        x_corner[m0_off + 14] = hi[m0_off + 14];
        let mut corner_model = model.clone();
        unpack_tier_params(&mut corner_model, mask, &x_corner);
        let u_corner = encode_contractive_m4(&corner_model.strips[0].stages_m[0].cols);
        for &diag_slot in &[6_usize, 8, 11, 15] {
            assert!(
                u_corner[diag_slot] > 0.049,
                "hypercube corner collapsed Cholesky diagonal slot {diag_slot}: {}",
                u_corner[diag_slot]
            );
        }
        assert!((u_corner[7] - M_CAYLEY_CHOL_OFFDIAG_MAX).abs() < 1.0e-5);
        assert!((u_corner[10] + M_CAYLEY_CHOL_OFFDIAG_MAX).abs() < 1.0e-5);
        assert!((u_corner[14] - M_CAYLEY_CHOL_OFFDIAG_MAX).abs() < 1.0e-5);
    }
}
