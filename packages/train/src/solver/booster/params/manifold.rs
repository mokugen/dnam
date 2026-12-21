//! 7-Atom Strip-Highway reduced-manifold single-tier parameter packing, unpacking, and exact
//! analytical chain-rule gradient pullback (`ADR-0030`, `ref[train.pipeline.backbone-trajectory-opt]`,
//! `ref[train.pipeline.joint-qat-monotone-and-stat]`).
//!
//! Eliminates all `56` collinear linear `W_ro` floats per strip, `G_di`, and linear `1x` `T`
//! reflection tap gains from first-order `L-BFGS` coordinates (projected in `< 0.5 ms` closed form
//! by `PreweightedVarProContext`), while unlocking:
//! - Causal 3-source Strip-Highway M/S ingress (`w_in_*`, `w_hwy_*` on `s >= 1`, tier-causal `w_vt_*`),
//! - Coupled `[L_0..L_5]` (`L_0..L_4` 3-tap folded tone + causal `L_1..L_5` LTV couplings),
//! - Krein–Cayley contractive `M_0..M_4` (`||M_c||_2 <= 1`) + `ms_couple_c`,
//! - Bidirectional dynamic `D_0..D_3` and algebraic waveshaper `S_0..S_3`,
//! - Continuous-lag `[16..64]` `1x` `T` reflection delays (`delay_samples_48k`) & HF damping poles.

mod poincare;
mod transforms;

use dnam_kernels::{
    MAX_DYN_D_B_DYN, MAX_DYN_D_BETA, MAX_DYN_D_W_P, MAX_LTV_OCT_WEIGHT, MAX_LTV_TPT_W_K,
    MAX_MIX_M_MS_COUPLE, MAX_SHAPE_S_DRIVE, MAX_SHAPE_S_G_EVEN, SONA_V5_CELLS_PER_STRIP,
    SONA_V5_STAGES_L, SONA_V5_STAGES_M,
};

use crate::solver::eval::SonaV5EvalGrads;
use crate::solver::model::{MAX_LOG2_FC_HZ, MIN_LOG2_FC_HZ, SonaV5ModelF64, StripDStageF64};

use super::super::wire_snap::{tier_new_strip_range, tier_new_t_refl_range};
use super::TierParamMask;
use super::cayley_m::{
    KREIN_CAYLEY_M4_DIM, decode_contractive_m4, encode_contractive_m4,
    is_krein_cayley_chol_diag_slot, pullback_contractive_m4,
};
pub use poincare::pack_tier_poincare_h0_scales;
pub(crate) use transforms::lane_uses_tau_rel;
use transforms::{
    C_KNEE_MAX, C_KNEE_MIN, M_CAYLEY_CHOL_DIAG_MAX, M_CAYLEY_CHOL_DIAG_MIN,
    M_CAYLEY_CHOL_OFFDIAG_MAX, M_CAYLEY_SKEW_MAX, ParamPacker, T_REFL_OPT_MAX_DAMP_LOG2,
    T_REFL_OPT_MAX_DELAY_48K, T_REFL_OPT_MIN_DAMP_LOG2, T_REFL_OPT_MIN_DELAY_48K, TAU_INV_MAX_HZ,
    TAU_INV_SHIFT_HZ, THETA_LIN_MAX, THETA_LIN_SHIFT, decode_pos_log_and_deriv,
    decode_shifted_log_and_deriv, decode_tanh_box_and_deriv, encode_pos_log, encode_shifted_log,
    encode_tanh_box, model_has_active_pooled_p, model_has_active_vt_for_tier, resolve_svf_k_bounds,
};
pub use transforms::{POINCARE_H2_MAX_K, POINCARE_H2_MIN_K, SVF_K_MAX, poincare_h0_scale_for_k};

/// Packs active single-tier reduced-manifold parameters (`theta_red`) and outer box bounds
/// `(lo, hi)` from `model`, excluding `[W_ro, G_di]` and linear `1x` `T` reflection tap gains.
#[must_use]
pub fn pack_tier_params(
    model: &SonaV5ModelF64,
    mask: TierParamMask,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let has_p = model_has_active_pooled_p(model);
    let has_vt = model_has_active_vt_for_tier(model, mask.tier);
    let mut p = ParamPacker::with_capacity(640);

    let (min_k, max_k) = resolve_svf_k_bounds(mask);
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
        if s > 0 {
            for l in 0..4 {
                p.push_tanh(st.w_hwy_mid[l], -4.0, 4.0);
            }
            if mask.is_stereo {
                for l in 0..4 {
                    p.push_tanh(st.w_hwy_side[l], -4.0, 4.0);
                }
            }
        }
        if has_vt {
            for l in 0..4 {
                p.push_tanh(st.w_vt_mid[l], -4.0, 4.0);
            }
            if mask.is_stereo {
                for l in 0..4 {
                    p.push_tanh(st.w_vt_side[l], -4.0, 4.0);
                }
            }
        }
        let l_end = if mask.lock_post_clip_tail {
            4
        } else {
            SONA_V5_STAGES_L
        };
        let m_end = if mask.lock_post_clip_tail {
            4
        } else {
            SONA_V5_STAGES_M
        };
        for i in 0..l_end {
            for l in 0..4 {
                p.push_tanh(st.stages_l[i].log2_fc_hz[l], MIN_LOG2_FC_HZ, MAX_LOG2_FC_HZ);
                let (u_k, lo_k, hi_k) = encode_pos_log(st.stages_l[i].k[l], min_k, max_k);
                p.push_lin(u_k, lo_k, hi_k);
            }
            if i < SONA_V5_STAGES_M {
                for l in 0..4 {
                    p.push_tanh(st.stages_l[i].c_u[l], -4.0, 4.0);
                    p.push_tanh(st.stages_l[i].c_lp[l], -4.0, 4.0);
                    p.push_tanh(st.stages_l[i].c_bp[l], -4.0, 4.0);
                }
            }
            if i > 0 {
                for l in 0..4 {
                    if mask.opt_dynamics {
                        p.push_tanh(st.stages_l[i].env_w_g[l], -max_oct, max_oct);
                        p.push_lin(st.stages_l[i].env_w_k[l], 0.0, max_wk);
                    }
                    if has_p {
                        p.push_tanh(st.stages_l[i].p_w_g[l], -max_oct, max_oct);
                    }
                }
            } else if has_p {
                for l in 0..4 {
                    p.push_tanh(st.stages_l[0].p_w_g[l], -max_oct, max_oct);
                }
            }
        }
        for m in 0..m_end {
            let u_m = encode_contractive_m4(&st.stages_m[m].cols);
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
                p.push_lin(st.stages_m[m].ms_couple, 0.0, max_ms);
            }
        }
        for c in 0..SONA_V5_CELLS_PER_STRIP {
            if mask.opt_dynamics {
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
                    let (u_kn, lo_kn, hi_kn) =
                        encode_pos_log(ds.vca_c_knee[l], C_KNEE_MIN, C_KNEE_MAX);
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
        for r in tier_new_t_refl_range(mask.tier) {
            let tap = &model.t_reflections[r];
            if tap.delay_samples_48k > 0.0 {
                p.push_lin(
                    tap.delay_samples_48k,
                    T_REFL_OPT_MIN_DELAY_48K,
                    T_REFL_OPT_MAX_DELAY_48K,
                );
                if tap.damp_log2_fc_hz > 0.0 {
                    p.push_tanh(
                        tap.damp_log2_fc_hz,
                        T_REFL_OPT_MIN_DAMP_LOG2,
                        T_REFL_OPT_MAX_DAMP_LOG2,
                    );
                }
            }
        }
    }

    (p.x, p.lo, p.hi)
}

/// Unpacks reduced-manifold vector `x` back into `model` (touching strictly `mask.tier`'s owned
/// reduced-manifold parameters while leaving `[W_ro, G_di]` and `T_refl` gains to `VarPro`).
pub fn unpack_tier_params(model: &mut SonaV5ModelF64, mask: TierParamMask, x: &[f64]) {
    let has_p = model_has_active_pooled_p(model);
    let has_vt = model_has_active_vt_for_tier(model, mask.tier);
    let mut idx = 0_usize;
    let mut next = || {
        let v = x[idx];
        idx += 1;
        v
    };

    let (min_k, max_k) = resolve_svf_k_bounds(mask);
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
        if s > 0 {
            for l in 0..4 {
                st.w_hwy_mid[l] = decode_tanh_box_and_deriv(next(), -4.0, 4.0).0;
            }
            if mask.is_stereo {
                for l in 0..4 {
                    st.w_hwy_side[l] = decode_tanh_box_and_deriv(next(), -4.0, 4.0).0;
                }
            } else {
                st.w_hwy_side = [0.0; 4];
            }
        } else {
            st.w_hwy_mid = [0.0; 4];
            st.w_hwy_side = [0.0; 4];
        }
        if has_vt {
            for l in 0..4 {
                st.w_vt_mid[l] = decode_tanh_box_and_deriv(next(), -4.0, 4.0).0;
            }
            if mask.is_stereo {
                for l in 0..4 {
                    st.w_vt_side[l] = decode_tanh_box_and_deriv(next(), -4.0, 4.0).0;
                }
            } else {
                st.w_vt_side = [0.0; 4];
            }
        } else {
            st.w_vt_mid = [0.0; 4];
            st.w_vt_side = [0.0; 4];
        }

        let l_end = if mask.lock_post_clip_tail {
            4
        } else {
            SONA_V5_STAGES_L
        };
        let m_end = if mask.lock_post_clip_tail {
            4
        } else {
            SONA_V5_STAGES_M
        };
        for i in 0..l_end {
            for l in 0..4 {
                st.stages_l[i].log2_fc_hz[l] =
                    decode_tanh_box_and_deriv(next(), MIN_LOG2_FC_HZ, MAX_LOG2_FC_HZ).0;
                st.stages_l[i].k[l] = decode_pos_log_and_deriv(next(), min_k, max_k).0;
            }
            if i < SONA_V5_STAGES_M {
                for l in 0..4 {
                    st.stages_l[i].c_u[l] = decode_tanh_box_and_deriv(next(), -4.0, 4.0).0;
                    st.stages_l[i].c_lp[l] = decode_tanh_box_and_deriv(next(), -4.0, 4.0).0;
                    st.stages_l[i].c_bp[l] = decode_tanh_box_and_deriv(next(), -4.0, 4.0).0;
                }
            }
            if i == 0 {
                st.stages_l[0].env_w_g = [0.0; 4];
                st.stages_l[0].env_w_k = [0.0; 4];
                if has_p {
                    for l in 0..4 {
                        st.stages_l[0].p_w_g[l] =
                            decode_tanh_box_and_deriv(next(), -max_oct, max_oct).0;
                    }
                } else {
                    st.stages_l[0].p_w_g = [0.0; 4];
                }
            } else {
                for l in 0..4 {
                    if mask.opt_dynamics {
                        st.stages_l[i].env_w_g[l] =
                            decode_tanh_box_and_deriv(next(), -max_oct, max_oct).0;
                        st.stages_l[i].env_w_k[l] = next().clamp(0.0, max_wk);
                    } else {
                        st.stages_l[i].env_w_g[l] = 0.0;
                        st.stages_l[i].env_w_k[l] = 0.0;
                    }
                    if has_p {
                        st.stages_l[i].p_w_g[l] =
                            decode_tanh_box_and_deriv(next(), -max_oct, max_oct).0;
                    } else {
                        st.stages_l[i].p_w_g[l] = 0.0;
                    }
                }
            }
        }
        for m in 0..m_end {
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
            st.stages_m[m].cols = decode_contractive_m4(&u_m);
            st.stages_m[m].ms_couple = if mask.is_stereo {
                next().clamp(0.0, max_ms)
            } else {
                0.0
            };
        }
        for c in 0..SONA_V5_CELLS_PER_STRIP {
            if mask.opt_dynamics {
                let ds = &mut st.stages_d[c];
                for l in 0..4 {
                    let use_rel = lane_uses_tau_rel(ds, l);
                    let rate =
                        decode_shifted_log_and_deriv(next(), TAU_INV_SHIFT_HZ, TAU_INV_MAX_HZ).0;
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
            } else {
                st.stages_d[c] = StripDStageF64::identity();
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
        for r in tier_new_t_refl_range(mask.tier) {
            let tap = &mut model.t_reflections[r];
            if tap.delay_samples_48k > 0.0 {
                tap.delay_samples_48k =
                    next().clamp(T_REFL_OPT_MIN_DELAY_48K, T_REFL_OPT_MAX_DELAY_48K);
                if tap.damp_log2_fc_hz > 0.0 {
                    tap.damp_log2_fc_hz = decode_tanh_box_and_deriv(
                        next(),
                        T_REFL_OPT_MIN_DAMP_LOG2,
                        T_REFL_OPT_MAX_DAMP_LOG2,
                    )
                    .0;
                }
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
    let has_vt = model_has_active_vt_for_tier(model, mask.tier);
    let mut g = Vec::with_capacity(640);
    let pull_tanh = |v: f64, gv: f64, l: f64, h: f64| -> f64 {
        let u = encode_tanh_box(v, l, h);
        gv * decode_tanh_box_and_deriv(u, l, h).1
    };

    let (min_k, max_k) = resolve_svf_k_bounds(mask);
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
        if s > 0 {
            for l in 0..4 {
                g.push(pull_tanh(st.w_hwy_mid[l], sg.w_hwy_mid[l], -4.0, 4.0));
            }
            if mask.is_stereo {
                for l in 0..4 {
                    g.push(pull_tanh(st.w_hwy_side[l], sg.w_hwy_side[l], -4.0, 4.0));
                }
            }
        }
        if has_vt {
            for l in 0..4 {
                g.push(pull_tanh(st.w_vt_mid[l], sg.w_vt_mid[l], -4.0, 4.0));
            }
            if mask.is_stereo {
                for l in 0..4 {
                    g.push(pull_tanh(st.w_vt_side[l], sg.w_vt_side[l], -4.0, 4.0));
                }
            }
        }
        let l_end = if mask.lock_post_clip_tail {
            4
        } else {
            SONA_V5_STAGES_L
        };
        let m_end = if mask.lock_post_clip_tail {
            4
        } else {
            SONA_V5_STAGES_M
        };
        for i in 0..l_end {
            for l in 0..4 {
                // Keep `log2_fc_hz` gradient strictly Euclidean (`< 1e-6` central FD & symmetric
                // L-BFGS secants); Poincaré `H^2` scaling `clamp(k, 0.05, 2.0)^2` lives exclusively
                // inside `EmpiricalFisherLbfgs`'s diagonal `H_0` preconditioner.
                g.push(pull_tanh(
                    st.stages_l[i].log2_fc_hz[l],
                    sg.stages_l[i].log2_fc_hz[l],
                    MIN_LOG2_FC_HZ,
                    MAX_LOG2_FC_HZ,
                ));
                let (u_k, _, _) = encode_pos_log(st.stages_l[i].k[l], min_k, max_k);
                g.push(sg.stages_l[i].k[l] * decode_pos_log_and_deriv(u_k, min_k, max_k).1);
            }
            if i < SONA_V5_STAGES_M {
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
            }
            if i > 0 {
                for l in 0..4 {
                    if mask.opt_dynamics {
                        g.push(pull_tanh(
                            st.stages_l[i].env_w_g[l],
                            sg.stages_l[i].env_w_g[l],
                            -max_oct,
                            max_oct,
                        ));
                        g.push(sg.stages_l[i].env_w_k[l]);
                    }
                    if has_p {
                        g.push(pull_tanh(
                            st.stages_l[i].p_w_g[l],
                            sg.stages_l[i].p_w_g[l],
                            -max_oct,
                            max_oct,
                        ));
                    }
                }
            } else if has_p {
                for l in 0..4 {
                    g.push(pull_tanh(
                        st.stages_l[0].p_w_g[l],
                        sg.stages_l[0].p_w_g[l],
                        -max_oct,
                        max_oct,
                    ));
                }
            }
        }
        for m in 0..m_end {
            let u_m = encode_contractive_m4(&st.stages_m[m].cols);
            let gm_u = pullback_contractive_m4(&u_m, &sg.stages_m[m].cols);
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
                g.push(sg.stages_m[m].ms_couple);
            }
        }
        for c in 0..SONA_V5_CELLS_PER_STRIP {
            if mask.opt_dynamics {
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
                        grate
                            * decode_shifted_log_and_deriv(u_tau, TAU_INV_SHIFT_HZ, TAU_INV_MAX_HZ)
                                .1,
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
                    g.push(
                        dg.vca_c_knee[l] * decode_pos_log_and_deriv(u_kn, C_KNEE_MIN, C_KNEE_MAX).1,
                    );
                    g.push(pull_tanh(ds.vca_l_scale[l], dg.vca_l_scale[l], -12.0, 8.0));
                    g.push(pull_tanh(ds.vca_slope[l], dg.vca_slope[l], -4.0, 4.0));
                    g.push(pull_tanh(ds.vca_b_makeup[l], dg.vca_b_makeup[l], -5.0, 4.0));
                    g.push(pull_tanh(ds.b_dyn[l], dg.b_dyn[l], -max_bdyn, max_bdyn));
                    if has_p {
                        g.push(pull_tanh(ds.w_p[l], dg.w_p[l], -max_wp, max_wp));
                    }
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
        for r in tier_new_t_refl_range(mask.tier) {
            let tap = &model.t_reflections[r];
            let tg = &grads.t_reflections[r];
            if tap.delay_samples_48k > 0.0 {
                g.push(tg.delay_samples_48k);
                if tap.damp_log2_fc_hz > 0.0 {
                    g.push(pull_tanh(
                        tap.damp_log2_fc_hz,
                        tg.damp_log2_fc_hz,
                        T_REFL_OPT_MIN_DAMP_LOG2,
                        T_REFL_OPT_MAX_DAMP_LOG2,
                    ));
                }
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
        let u_seed = [
            0.25, -0.18, 0.14, -0.22, 0.16, -0.11, 0.07, -0.42, 0.07, 0.31, -0.27, 0.07, 0.19,
            -0.24, 0.28, 0.07,
        ];
        model.strips[0].stages_m[0].cols = decode_contractive_m4(&u_seed);
        model.strips[0].w_ro_lr[0][16..20].copy_from_slice(&[0.55, -0.35, 0.42, -0.38]);
        model.strips[0].w_ro_lr[1][16..20].copy_from_slice(&[-0.48, 0.31, -0.29, 0.44]);

        let mask = TierParamMask {
            tier: Tier::Lite,
            is_stereo: true,
            opt_acoustic: false,
            opt_dynamics: true,
            min_svf_k: 0.05,
            lock_post_clip_tail: false,
        };
        let (mut x, lo, hi) = pack_tier_params(&model, mask);
        // Locate M_0's 16 coordinates (right after w_in_mid[4] + w_in_side[4] + L_0..L_5):
        // w_in: 8; L_0: 8 + 12 = 20; L_1..L_4: 4 * (8 + 12 + 8) = 112; L_5: 8 + 8 = 16 -> offset = 156.
        let m0_off = 156_usize;
        for &diag_slot in &[6_usize, 8, 11, 15] {
            let idx = m0_off + diag_slot;
            x[idx] = (5.1e-2_f64.ln()).clamp(lo[idx], hi[idx]);
        }
        unpack_tier_params(&mut model, mask, &x);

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

    #[test]
    fn test_l0_p_w_g_unlocked_manifold_roundtrip_and_fd_parity() {
        let sr = 48_000.0;
        let n = 128;
        let in_l: Vec<f64> = (0..n)
            .map(|i| 0.45 * (TAU * 220.0 * (i as f64) / sr).sin())
            .collect();
        let in_r: Vec<f64> = (0..n)
            .map(|i| 0.35 * (TAU * 330.0 * (i as f64) / sr).cos())
            .collect();
        let adj_l: Vec<f64> = (0..n).map(|i| 0.4 * ((i as f64) * 0.17).sin()).collect();
        let adj_r: Vec<f64> = (0..n).map(|i| -0.3 * ((i as f64) * 0.21).cos()).collect();

        let mut model = SonaV5ModelF64::new(sr);
        model.oversample_factor = 1;
        model.header_flags = DNBN_FLAG_STEREO_OUT;
        model.pooled_p.phasor_freq_hz[0] = 3.5;
        model.pooled_p.carrier_basis_w[0] = [0.85, -0.45, 0.35, -0.25];
        seed_strip_at_erb_peak(&mut model.strips[0], 680.0, 0, sr, false);
        model.strips[0].stages_l[0].p_w_g = [0.45, -0.35, 0.25, -0.55];
        model.strips[0].w_ro_lr[0][16..20].copy_from_slice(&[0.55, -0.35, 0.42, -0.38]);
        model.strips[0].w_ro_lr[1][16..20].copy_from_slice(&[-0.48, 0.31, -0.29, 0.44]);

        let mask = TierParamMask {
            tier: Tier::Lite,
            is_stereo: true,
            opt_acoustic: false,
            opt_dynamics: true,
            min_svf_k: 0.05,
            lock_post_clip_tail: false,
        };
        let (x, _, _) = pack_tier_params(&model, mask);
        let mut unpacked = model.clone();
        unpacked.strips[0].stages_l[0].p_w_g = [0.0; 4];
        unpack_tier_params(&mut unpacked, mask, &x);
        for l in 0..4 {
            assert!(
                (unpacked.strips[0].stages_l[0].p_w_g[l] - model.strips[0].stages_l[0].p_w_g[l])
                    .abs()
                    < 1.0e-12
            );
        }

        // L_0.p_w_g[0..4] starts after w_in(8) + L_0.(log2_fc,k)(8) + L_0.(c_u,c_lp,c_bp)(12) = 28.
        let l0_pwg_off = 28_usize;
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
        for l in 0..4 {
            let k = l0_pwg_off + l;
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
                "L_0.p_w_g[{l}] FD mismatch: ana={:.10e} fd={:.10e} rel={rel:.3e}",
                ana[k],
                fd
            );
        }
    }
}
