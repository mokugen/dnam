//! Stage-by-stage Periodic Steady-State (`PSS`) forward evaluation and exact Implicit-Function-
//! Theorem (`IFT`) wrap-around BPTT adjoint for a single homogeneous `SONA v5.0` Strip-Highway
//! strip (`[L -> M -> D -> S] x 4 + [L_4 -> M_4 -> L_5]`, `ADR-0030`,
//! `ref[train.pipeline.backbone-trajectory-opt]`).

mod adjoint;
mod l_stage_adj;

pub use adjoint::eval_strip_pss_bptt_f64;

use dnam_kernels::{
    DYN_D_SAFETY_RAIL, MAX_ALG_R, MAX_DYN_D_B_DYN, MAX_DYN_D_BETA, MAX_DYN_D_CARRIER,
    MAX_DYN_D_W_P, MAX_LTV_OCT_WEIGHT, MAX_LTV_TPT_K_BASE, MAX_LTV_TPT_W_K, MAX_SHAPE_S_DRIVE,
    MAX_SHAPE_S_G_EVEN, MAX_SHAPE_S_HYST_ETA, MAX_SHAPE_S_HYST_RHO, MIN_SHAPE_S_ACTIVE_HYST_RHO,
    SHAPE_S_SAFETY_RAIL, SONA_V5_CELLS_PER_STRIP, SONA_V5_L4_READOUT_OFFSET,
    SONA_V5_L5_READOUT_OFFSET, SONA_V5_STAGES_L,
};

use crate::solver::model::SonaV5StripF64;

use super::super::strip_bptt::cell_math::{
    eval_alg_adaa1_f64_val_and_derivs, eval_c2_wf_odd_f64_val_and_derivs, eval_ltv_coeffs_f64,
    eval_vca_f64, soft_rect_quartic_f64,
};
use super::super::strip_bptt::{
    SimdF64x4, StripHighwayInF64, StripStateF64, StripStepTapeF64, demag_alpha_f64,
    effective_w_ro_and_scale, hydrate_d_asym_poles_and_derivs, prewarp_g_and_dlog2, step_mix_m_f64,
};
use super::{
    mat2_mul, mat2_pow, solve_asym_paralru_pss_orbit, solve_linear_2x2_pss,
    solve_play_adaa1_pss_orbit,
};

/// Recorded 1-period `PSS` strip activation tape and stage monodromy matrices for exact IFT BPTT.
#[derive(Clone, Debug)]
pub struct StripPssTape {
    pub(super) tapes: Vec<StripStepTapeF64>,
    pub(super) l_monodromy: [[[[[f64; 2]; 2]; 4]; 2]; SONA_V5_STAGES_L],
}

/// Output of [`eval_strip_pss_forward_f64`] over one exact periodic orbit `0..M_p`.
#[derive(Clone, Debug)]
pub struct StripPssForwardOutput {
    /// Pre-downsample contracted stereo output `[L, R]` per core subsample `0..M_p`.
    pub out_lr: Vec<[f64; 2]>,
    /// Periodic steady-state strip state (`state[0] == state[M_p]` to `< 1e-12`).
    pub pss_state: StripStateF64,
    /// Optional 1-period forward tape consumed by [`eval_strip_pss_bptt_f64`].
    pub tape: Option<StripPssTape>,
}

#[inline]
fn dot8_eff(lp: [f64; 4], bp: [f64; 4], strip: &SonaV5StripF64, ch: usize, base: usize) -> f64 {
    let wl = SimdF64x4::from_array(core::array::from_fn(|l| {
        effective_w_ro_and_scale(strip, ch, base + l).0
    }));
    let wb = SimdF64x4::from_array(core::array::from_fn(|l| {
        effective_w_ro_and_scale(strip, ch, base + 4 + l).0
    }));
    (SimdF64x4::from_array(lp) * wl + SimdF64x4::from_array(bp) * wb).hsum()
}

#[inline]
fn dot12_eff(
    lp: [f64; 4],
    bp: [f64; 4],
    hp: [f64; 4],
    strip: &SonaV5StripF64,
    ch: usize,
    base: usize,
) -> f64 {
    let wl = SimdF64x4::from_array(core::array::from_fn(|l| {
        effective_w_ro_and_scale(strip, ch, base + l).0
    }));
    let wb = SimdF64x4::from_array(core::array::from_fn(|l| {
        effective_w_ro_and_scale(strip, ch, base + 4 + l).0
    }));
    let wh = SimdF64x4::from_array(core::array::from_fn(|l| {
        effective_w_ro_and_scale(strip, ch, base + 8 + l).0
    }));
    (SimdF64x4::from_array(lp) * wl
        + SimdF64x4::from_array(bp) * wb
        + SimdF64x4::from_array(hp) * wh)
        .hsum()
}

#[allow(clippy::too_many_arguments)]
fn forward_l_stage_pss(
    strip: &SonaV5StripF64,
    stage: usize,
    x_in: &[[[f64; 4]; 2]],
    e_prev: &[[[f64; 4]; 2]],
    p_car: &[[[f64; 4]; 2]],
    f_s_core_hz: f64,
    num_ch: usize,
    tapes: &mut [StripStepTapeF64],
    pss_state: &mut StripStateF64,
    l_monodromy: &mut [[[[[f64; 2]; 2]; 4]; 2]; SONA_V5_STAGES_L],
    y_l_out: &mut [[[f64; 4]; 2]],
) {
    let mp = x_in.len();
    let ls = &strip.stages_l[stage];
    let is_l5 = stage == 5;
    for m in 0..mp {
        tapes[m].l_in[stage] = x_in[m];
        tapes[m].l_e_prev[stage] = e_prev[m];
    }
    for l in 0..4 {
        let (g_base, _) = prewarp_g_and_dlog2(ls.log2_fc_hz[l], f_s_core_hz);
        let k_base = ls.k[l].clamp(0.01, f64::from(MAX_LTV_TPT_K_BASE));
        let w_g = if stage == 0 {
            0.0
        } else {
            ls.env_w_g[l].clamp(
                -f64::from(MAX_LTV_OCT_WEIGHT),
                f64::from(MAX_LTV_OCT_WEIGHT),
            )
        };
        let w_p = ls.p_w_g[l].clamp(
            -f64::from(MAX_LTV_OCT_WEIGHT),
            f64::from(MAX_LTV_OCT_WEIGHT),
        );
        let w_k = if stage == 0 {
            0.0
        } else {
            ls.env_w_k[l].clamp(0.0, f64::from(MAX_LTV_TPT_W_K))
        };
        let is_lti = w_g == 0.0 && w_p == 0.0 && w_k == 0.0;
        let cc_lti = eval_ltv_coeffs_f64(g_base, k_base, 0.0, 0.0, 0.0, 0.0, 0.0);
        let mono_lti = if is_lti {
            let a_mat = [
                [2.0 * cc_lti.a1 - 1.0, -2.0 * cc_lti.a2],
                [2.0 * cc_lti.a2, 1.0 - 2.0 * cc_lti.a3],
            ];
            mat2_pow(a_mat, mp)
        } else {
            [[1.0, 0.0], [0.0, 1.0]]
        };

        for ch in 0..num_ch {
            // Pass 1: zero initial state to obtain x_0[M_p] and monodromy M.
            let (mut s1, mut s2) = (0.0_f64, 0.0_f64);
            let mut mono = [[1.0, 0.0], [0.0, 1.0]];
            for m in 0..mp {
                let cc = if is_lti {
                    cc_lti
                } else {
                    eval_ltv_coeffs_f64(
                        g_base,
                        k_base,
                        w_g,
                        w_p,
                        w_k,
                        e_prev[m][ch][l],
                        p_car[m][ch][l],
                    )
                };
                let u = x_in[m][ch][l];
                let v3 = u - s2;
                let v1 = cc.a1 * s1 + cc.a2 * v3;
                let v2 = s2 + cc.a2 * s1 + cc.a3 * v3;
                s1 = 2.0 * v1 - s1;
                s2 = 2.0 * v2 - s2;
                if !is_lti {
                    let a_m = [
                        [2.0 * cc.a1 - 1.0, -2.0 * cc.a2],
                        [2.0 * cc.a2, 1.0 - 2.0 * cc.a3],
                    ];
                    mono = mat2_mul(a_m, mono);
                }
            }
            if is_lti {
                mono = mono_lti;
            }
            let s_pss = solve_linear_2x2_pss(mono, [s1, s2]);
            l_monodromy[stage][ch][l] = mono;
            pss_state.l_s1[stage][ch][l] = s_pss[0];
            pss_state.l_s2[stage][ch][l] = s_pss[1];

            // Pass 2: exact PSS trajectory from s_pss.
            let (mut s1p, mut s2p) = (s_pss[0], s_pss[1]);
            for m in 0..mp {
                let cc = if is_lti {
                    cc_lti
                } else {
                    eval_ltv_coeffs_f64(
                        g_base,
                        k_base,
                        w_g,
                        w_p,
                        w_k,
                        e_prev[m][ch][l],
                        p_car[m][ch][l],
                    )
                };
                let u = x_in[m][ch][l];
                tapes[m].l_s1_prev[stage][ch][l] = s1p;
                tapes[m].l_s2_prev[stage][ch][l] = s2p;
                let v3 = u - s2p;
                let v1 = cc.a1 * s1p + cc.a2 * v3;
                let v2 = s2p + cc.a2 * s1p + cc.a3 * v3;
                s1p = 2.0 * v1 - s1p;
                s2p = 2.0 * v2 - s2p;
                tapes[m].l_lp[stage][ch][l] = v2;
                tapes[m].l_bp[stage][ch][l] = v1;
                if is_l5 {
                    tapes[m].l5_hp[ch][l] = u - cc.k * v1 - v2;
                } else {
                    y_l_out[m][ch][l] = ls.c_u[l] * u + ls.c_lp[l] * v2 + ls.c_bp[l] * v1;
                }
            }
        }
    }
    if !is_l5 {
        for m in 0..mp {
            tapes[m].y_l[stage] = y_l_out[m];
        }
    }
}

/// Evaluates one `SONA v5.0` strip over a single periodic orbit `0..M_p` at exact analytical
/// Periodic Steady-State (`PSS`).
#[allow(clippy::too_many_arguments)]
pub fn eval_strip_pss_forward_f64(
    strip: &SonaV5StripF64,
    g_strip: f64,
    hwy_in: &[StripHighwayInF64],
    p_car: &[[[f64; 4]; 2]],
    f_s_core_hz: f64,
    mono_4lane: bool,
    record_tape: bool,
) -> StripPssForwardOutput {
    let mp = hwy_in.len().min(p_car.len());
    if mp == 0 {
        return StripPssForwardOutput {
            out_lr: Vec::new(),
            pss_state: StripStateF64::default(),
            tape: None,
        };
    }
    let num_ch = if mono_4lane { 1 } else { 2 };
    let mut pss_state = StripStateF64::default();
    let mut tapes = vec![StripStepTapeF64::default(); mp];
    let mut l_monodromy = [[[[[0.0_f64; 2]; 2]; 4]; 2]; SONA_V5_STAGES_L];

    let mut x_buf = vec![[[0.0_f64; 4]; 2]; mp];
    for m in 0..mp {
        let h = hwy_in[m];
        tapes[m].hwy_in = h;
        tapes[m].p_car = p_car[m];
        x_buf[m] = if mono_4lane {
            let x0 = SimdF64x4::from_array(strip.w_in_mid).scale(h.u_in[0])
                + SimdF64x4::from_array(strip.w_hwy_mid).scale(h.s_core_lt[0])
                + SimdF64x4::from_array(strip.w_vt_mid).scale(h.v_t[0]);
            [x0.to_array(), [0.0; 4]]
        } else {
            let u_mid = 0.5 * (h.u_in[0] + h.u_in[1]);
            let u_side = 0.5 * (h.u_in[0] - h.u_in[1]);
            let h_mid = 0.5 * (h.s_core_lt[0] + h.s_core_lt[1]);
            let h_side = 0.5 * (h.s_core_lt[0] - h.s_core_lt[1]);
            let v_mid = 0.5 * (h.v_t[0] + h.v_t[1]);
            let v_side = 0.5 * (h.v_t[0] - h.v_t[1]);
            let base = SimdF64x4::from_array(strip.w_in_mid).scale(u_mid)
                + SimdF64x4::from_array(strip.w_hwy_mid).scale(h_mid)
                + SimdF64x4::from_array(strip.w_vt_mid).scale(v_mid);
            let side = SimdF64x4::from_array(strip.w_in_side).scale(u_side)
                + SimdF64x4::from_array(strip.w_hwy_side).scale(h_side)
                + SimdF64x4::from_array(strip.w_vt_side).scale(v_side);
            [(base + side).to_array(), (base - side).to_array()]
        };
    }

    let mut e_prev_buf = vec![[[0.0_f64; 4]; 2]; mp];
    let mut y_l_buf = vec![[[0.0_f64; 4]; 2]; mp];
    let mut l2_ro_curr = vec![[0.0_f64; 2]; mp];
    let d_rail = f64::from(DYN_D_SAFETY_RAIL);
    let s_rail = f64::from(SHAPE_S_SAFETY_RAIL);
    let r_lim = f64::from(MAX_ALG_R);
    let min_rho = f64::from(MIN_SHAPE_S_ACTIVE_HYST_RHO);
    let max_rho = f64::from(MAX_SHAPE_S_HYST_RHO);
    let max_eta = f64::from(MAX_SHAPE_S_HYST_ETA);
    let alpha_demag = demag_alpha_f64(f_s_core_hz);
    let d_rail_v = SimdF64x4::splat(d_rail);

    let mut drive_lane = vec![0.0_f64; mp];
    let mut r_raw_lane = vec![0.0_f64; mp];
    let mut r_eff_lane = vec![0.0_f64; mp];
    let mut dc_lane = vec![0.0_f64; mp];

    for c in 0..SONA_V5_CELLS_PER_STRIP {
        forward_l_stage_pss(
            strip,
            c,
            &x_buf,
            &e_prev_buf,
            p_car,
            f_s_core_hz,
            num_ch,
            &mut tapes,
            &mut pss_state,
            &mut l_monodromy,
            &mut y_l_buf,
        );
        if c == 2 {
            for m in 0..mp {
                for ch in 0..num_ch {
                    l2_ro_curr[m][ch] =
                        dot8_eff(tapes[m].l_lp[2][ch], tapes[m].l_bp[2][ch], strip, ch, 0);
                }
                if mono_4lane {
                    l2_ro_curr[m][1] = l2_ro_curr[m][0];
                }
            }
        }
        // Stateless M_c.
        for m in 0..mp {
            tapes[m].y_m[c] = step_mix_m_f64(&strip.stages_m[c], &y_l_buf[m], num_ch, mono_4lane);
        }

        // Precompute D_c clamped inputs and stereo-linked smooth full-wave rectified keys.
        let ds = &strip.stages_d[c];
        let ss = &strip.stages_s[c];
        let link_v =
            SimdF64x4::from_array(ds.stereo_link).clamp(SimdF64x4::ZERO, SimdF64x4::splat(1.0));
        let mut u_clamped = vec![[[0.0_f64; 4]; 2]; mp];
        let mut r_linked = vec![[[0.0_f64; 4]; 2]; mp];
        for m in 0..mp {
            let ul_v = SimdF64x4::from_array(tapes[m].y_m[c][0]).clamp(-d_rail_v, d_rail_v);
            let ur_v = if mono_4lane {
                SimdF64x4::ZERO
            } else {
                SimdF64x4::from_array(tapes[m].y_m[c][1]).clamp(-d_rail_v, d_rail_v)
            };
            let (rl_v, _) = ul_v.smooth_full_wave();
            let (r_link_l_v, r_link_r_v) = if mono_4lane {
                (rl_v, SimdF64x4::ZERO)
            } else {
                let (rr_v, _) = ur_v.smooth_full_wave();
                let rm_v = (rl_v + rr_v).scale(0.5);
                (
                    (rm_v - rl_v).mul_add(link_v, rl_v),
                    (rm_v - rr_v).mul_add(link_v, rr_v),
                )
            };
            u_clamped[m] = [ul_v.to_array(), ur_v.to_array()];
            r_linked[m] = [r_link_l_v.to_array(), r_link_r_v.to_array()];
        }

        // Asymmetric ParaLRU D_c + demagnetized Play-ADAA1 S_c per (lane, channel).
        let mut ys_buf = vec![[[0.0_f64; 4]; 2]; mp];
        let mut e_cur_buf = vec![[[0.0_f64; 4]; 2]; mp];
        for l in 0..4 {
            let poles = hydrate_d_asym_poles_and_derivs(
                ds.tau_atk_inv_hz[l],
                ds.tau_rel_inv_hz[l],
                f_s_core_hz,
            );
            let beta_s =
                ds.beta_signed[l].clamp(-f64::from(MAX_DYN_D_BETA), f64::from(MAX_DYN_D_BETA));
            let beta_r = ds.beta_rect[l].clamp(0.0, f64::from(MAX_DYN_D_BETA));
            let wp = ds.w_p[l].clamp(-f64::from(MAX_DYN_D_W_P), f64::from(MAX_DYN_D_W_P));
            let b_dyn = ds.b_dyn[l].clamp(-f64::from(MAX_DYN_D_B_DYN), f64::from(MAX_DYN_D_B_DYN));
            let drv = ss.drive[l].clamp(0.0, f64::from(MAX_SHAPE_S_DRIVE));
            let g_ev = ss.g_even[l].clamp(
                -f64::from(MAX_SHAPE_S_G_EVEN),
                f64::from(MAX_SHAPE_S_G_EVEN),
            );
            let wf_m = ss.wf_mix[l].clamp(0.0, 1.0);
            let lin_m = ss.lin_mix[l].clamp(0.0, 1.0);
            let hyst_eta = ss.hyst_eta[l].clamp(0.0, max_eta);
            let hyst_active = ss.hyst_rho[l] >= min_rho && hyst_eta > 0.0;
            let hyst_rho = if hyst_active {
                ss.hyst_rho[l].min(max_rho)
            } else {
                0.0
            };

            for ch in 0..num_ch {
                for m in 0..mp {
                    drive_lane[m] = beta_s * u_clamped[m][ch][l] + beta_r * r_linked[m][ch][l];
                }
                let fp_e = solve_asym_paralru_pss_orbit(
                    &drive_lane,
                    poles.alpha,
                    poles.delta_alpha,
                    d_rail,
                );
                pss_state.d_env[c][ch][l] = fp_e.state_0;

                let mut e = fp_e.state_0;
                let one_m_a = 1.0 - poles.alpha;
                for m in 0..mp {
                    tapes[m].d_e_prev[c][ch][l] = e;
                    let d_e = drive_lane[m];
                    let e_lin = poles.alpha * e + one_m_a * d_e;
                    let e_raw = if poles.delta_alpha > 0.0 {
                        let (phi, _) = soft_rect_quartic_f64(d_e - e);
                        poles.delta_alpha * phi + e_lin
                    } else {
                        e_lin
                    };
                    let e_new = e_raw.clamp(-d_rail, d_rail);
                    e = e_new;
                    e_cur_buf[m][ch][l] = e_new;
                    tapes[m].d_e_cur[c][ch][l] = e_new;

                    let p_c = p_car[m][ch][l]
                        .clamp(-f64::from(MAX_DYN_D_CARRIER), f64::from(MAX_DYN_D_CARRIER));
                    let g_vca = eval_vca_f64(
                        e_new,
                        ds.vca_theta_lin[l],
                        ds.vca_c_knee[l],
                        ds.vca_l_scale[l],
                        ds.vca_slope[l],
                        ds.vca_b_makeup[l],
                    )
                    .g;
                    let dv = (g_vca * (1.0 + wp * p_c) * u_clamped[m][ch][l] + b_dyn * e_new)
                        .clamp(-d_rail, d_rail);
                    tapes[m].d_out[c][ch][l] = dv;
                    let dc = dv.clamp(-s_rail, s_rail);
                    dc_lane[m] = dc;
                    r_raw_lane[m] = (dc * drv).clamp(-r_lim, r_lim);
                }

                // Demagnetized Play-ADAA1 periodic orbit.
                if hyst_active {
                    let fp_p = solve_play_adaa1_pss_orbit(&r_raw_lane, alpha_demag, hyst_rho);
                    pss_state.s_play_prev[c][ch][l] = fp_p.state_0;
                    let mut p_st = fp_p.state_0;
                    for m in 0..mp {
                        tapes[m].s_play_prev[c][ch][l] = p_st;
                        let r_raw = r_raw_lane[m];
                        let diff = r_raw - alpha_demag * p_st;
                        let p_new = r_raw - diff.clamp(-hyst_rho, hyst_rho);
                        p_st = p_new;
                        tapes[m].s_play_cur[c][ch][l] = p_new;
                        r_eff_lane[m] = (r_raw + hyst_eta * (p_new - r_raw)).clamp(-r_lim, r_lim);
                    }
                } else {
                    pss_state.s_play_prev[c][ch][l] = 0.0;
                    for m in 0..mp {
                        tapes[m].s_play_prev[c][ch][l] = 0.0;
                        tapes[m].s_play_cur[c][ch][l] = 0.0;
                        r_eff_lane[m] = r_raw_lane[m];
                    }
                }

                // Periodic ADAA1 endpoints wrap modulo M_p.
                let mut rp = r_eff_lane[mp - 1];
                let mut dp = dc_lane[mp - 1];
                pss_state.s_r_prev[c][ch][l] = rp;
                pss_state.s_d_prev[c][ch][l] = dp;
                for m in 0..mp {
                    let rc = r_eff_lane[m];
                    let dc = dc_lane[m];
                    tapes[m].s_r_prev[c][ch][l] = rp;
                    tapes[m].s_d_prev[c][ch][l] = dp;
                    let (ao, ae, _, _, _, _) = eval_alg_adaa1_f64_val_and_derivs(rp, rc);
                    let odd_wf = if wf_m > 0.0 {
                        let (wo, _, _) = eval_c2_wf_odd_f64_val_and_derivs(rp, rc);
                        (1.0 - wf_m) * ao + wf_m * wo
                    } else {
                        ao
                    };
                    let nonlin = odd_wf + g_ev * ae;
                    let d_al = 0.5 * (dc + dp);
                    ys_buf[m][ch][l] = (1.0 - lin_m) * nonlin + lin_m * d_al;
                    rp = rc;
                    dp = dc;
                }
            }
        }
        x_buf = ys_buf;
        e_prev_buf = e_cur_buf;
    }

    // Coupled post-S_3 modal tail: L_4 -> M_4 -> L_5.
    forward_l_stage_pss(
        strip,
        4,
        &x_buf,
        &e_prev_buf,
        p_car,
        f_s_core_hz,
        num_ch,
        &mut tapes,
        &mut pss_state,
        &mut l_monodromy,
        &mut y_l_buf,
    );
    let mut u_l5_buf = vec![[[0.0_f64; 4]; 2]; mp];
    for m in 0..mp {
        for ch in 0..num_ch {
            tapes[m].l4_ro[ch] = dot8_eff(
                tapes[m].l_lp[4][ch],
                tapes[m].l_bp[4][ch],
                strip,
                ch,
                SONA_V5_L4_READOUT_OFFSET,
            );
        }
        if mono_4lane {
            tapes[m].l4_ro[1] = tapes[m].l4_ro[0];
        }
        u_l5_buf[m] = step_mix_m_f64(&strip.stages_m[4], &y_l_buf[m], num_ch, mono_4lane);
    }
    forward_l_stage_pss(
        strip,
        5,
        &u_l5_buf,
        &e_prev_buf,
        p_car,
        f_s_core_hz,
        num_ch,
        &mut tapes,
        &mut pss_state,
        &mut l_monodromy,
        &mut y_l_buf,
    );

    pss_state.l2_ro_delay = [l2_ro_curr[mp - 1], l2_ro_curr[(mp + mp - 2) % mp]];
    let g = g_strip.clamp(0.0, 4.0);
    let mut out_lr = vec![[0.0_f64; 2]; mp];
    for m in 0..mp {
        for ch in 0..num_ch {
            tapes[m].l5_ro[ch] = dot12_eff(
                tapes[m].l_lp[5][ch],
                tapes[m].l_bp[5][ch],
                tapes[m].l5_hp[ch],
                strip,
                ch,
                SONA_V5_L5_READOUT_OFFSET,
            );
        }
        if mono_4lane {
            tapes[m].l5_ro[1] = tapes[m].l5_ro[0];
        }
        let d0 = l2_ro_curr[(m + mp - 1) % mp];
        let d1 = l2_ro_curr[(m + mp - 2) % mp];
        let l2_del = [
            0.25 * ((l2_ro_curr[m][0] + d1[0]) + 2.0 * d0[0]),
            0.25 * ((l2_ro_curr[m][1] + d1[1]) + 2.0 * d0[1]),
        ];
        tapes[m].l2_ro_delayed = l2_del;
        out_lr[m] = if mono_4lane {
            let y = g * ((l2_del[0] + tapes[m].l4_ro[0]) + tapes[m].l5_ro[0]);
            [y, y]
        } else {
            [
                g * ((l2_del[0] + tapes[m].l4_ro[0]) + tapes[m].l5_ro[0]),
                g * ((l2_del[1] + tapes[m].l4_ro[1]) + tapes[m].l5_ro[1]),
            ]
        };
    }

    StripPssForwardOutput {
        out_lr,
        pss_state,
        tape: record_tape.then_some(StripPssTape { tapes, l_monodromy }),
    }
}
