//! Stage-by-stage exact Implicit-Function-Theorem (`IFT`) wrap-around BPTT adjoint for one
//! homogeneous `SONA v5.0` Strip-Highway strip (`ADR-0030`,
//! `ref[train.pipeline.backbone-trajectory-opt]`).

use dnam_kernels::{
    DYN_D_SAFETY_RAIL, MAX_ALG_R, MAX_DYN_D_B_DYN, MAX_DYN_D_BETA, MAX_DYN_D_CARRIER,
    MAX_DYN_D_W_P, MAX_SHAPE_S_DRIVE, MAX_SHAPE_S_G_EVEN, MAX_SHAPE_S_HYST_ETA,
    MAX_SHAPE_S_HYST_RHO, MIN_SHAPE_S_ACTIVE_HYST_RHO, SHAPE_S_SAFETY_RAIL,
    SONA_V5_CELLS_PER_STRIP,
};

use crate::solver::model::SonaV5StripF64;

use super::super::super::strip_bptt::cell_math::{
    eval_alg_adaa1_f64_val_and_derivs, eval_c2_wf_odd_f64_val_and_derivs, eval_vca_f64,
    soft_rect_quartic_f64,
};
use super::super::super::strip_bptt::{
    SimdF64x4, SonaV5StripGradsF64, StripRevStepOutF64, backprop_mix_m_f64, demag_alpha_f64,
    hydrate_d_asym_poles_and_derivs,
};
use super::StripPssTape;
use super::l_stage_adj::reverse_l_stage_pss;

/// Exact Implicit-Function-Theorem (`IFT`) wrap-around BPTT matching
/// [`super::eval_strip_pss_forward_f64`], returning per-subsample input adjoints over `0..M_p`
/// and accumulating exact parameter gradients into `grads` (`4th-order Richardson central FD < 1e-6`).
#[allow(clippy::too_many_arguments)]
pub fn eval_strip_pss_bptt_f64(
    strip: &SonaV5StripF64,
    g_strip: f64,
    pss_tape: &StripPssTape,
    adj_out_lr: &[[f64; 2]],
    f_s_core_hz: f64,
    mono_4lane: bool,
    grads: &mut SonaV5StripGradsF64,
) -> Vec<StripRevStepOutF64> {
    let mp = pss_tape.tapes.len().min(adj_out_lr.len());
    if mp == 0 {
        return Vec::new();
    }
    let num_ch = if mono_4lane { 1 } else { 2 };
    let g = g_strip.clamp(0.0, 4.0);
    let g_open = g_strip > 0.0 && g_strip < 4.0;

    let mut adj_l2_del = vec![[0.0_f64; 2]; mp];
    let mut adj_l4_ro = vec![[0.0_f64; 2]; mp];
    let mut adj_l5_ro = vec![[0.0_f64; 2]; mp];
    for m in 0..mp {
        let a = if mono_4lane {
            [adj_out_lr[m][0] + adj_out_lr[m][1], 0.0]
        } else {
            adj_out_lr[m]
        };
        let t = &pss_tape.tapes[m];
        for ch in 0..num_ch {
            if g_open {
                grads.g_strip += a[ch] * ((t.l2_ro_delayed[ch] + t.l4_ro[ch]) + t.l5_ro[ch]);
            }
            let ag = a[ch] * g;
            adj_l2_del[m][ch] = ag;
            adj_l4_ro[m][ch] = ag;
            adj_l5_ro[m][ch] = ag;
        }
    }
    let mut adj_l2_ro_curr = vec![[0.0_f64; 2]; mp];
    for m in 0..mp {
        let m1 = (m + 1) % mp;
        let m2 = (m + 2) % mp;
        for ch in 0..num_ch {
            adj_l2_ro_curr[m][ch] =
                0.25 * adj_l2_del[m][ch] + 0.5 * adj_l2_del[m1][ch] + 0.25 * adj_l2_del[m2][ch];
        }
    }

    let mut adj_p_car = vec![[[0.0_f64; 4]; 2]; mp];
    let mut adj_e_prev = vec![[[0.0_f64; 4]; 2]; mp];
    let mut adj_u_l5 = vec![[[0.0_f64; 4]; 2]; mp];

    // 1. Reverse L_5 with exact 2x2 IFT wrap-around.
    reverse_l_stage_pss(
        strip,
        5,
        pss_tape,
        None,
        Some(&adj_l5_ro),
        f_s_core_hz,
        num_ch,
        grads,
        &mut adj_u_l5,
        &mut adj_e_prev,
        &mut adj_p_car,
    );

    // 2. Reverse stateless M_4.
    let mut adj_y_l4 = vec![[[0.0_f64; 4]; 2]; mp];
    for m in 0..mp {
        adj_y_l4[m] = backprop_mix_m_f64(
            &strip.stages_m[4],
            &pss_tape.tapes[m].y_l[4],
            &adj_u_l5[m],
            mono_4lane,
            &mut grads.stages_m[4],
        );
    }

    // 3. Reverse L_4 with exact 2x2 IFT wrap-around (accumulating into adj_e_prev = adj_e3).
    let mut adj_x = vec![[[0.0_f64; 4]; 2]; mp];
    reverse_l_stage_pss(
        strip,
        4,
        pss_tape,
        Some(&adj_y_l4),
        Some(&adj_l4_ro),
        f_s_core_hz,
        num_ch,
        grads,
        &mut adj_x,
        &mut adj_e_prev,
        &mut adj_p_car,
    );

    // 4. Reverse cells 3..=0 ([S_c -> D_c -> M_c -> L_c]) with exact periodic IFT wrap-around.
    let d_rail = f64::from(DYN_D_SAFETY_RAIL);
    let s_rail = f64::from(SHAPE_S_SAFETY_RAIL);
    let r_lim = f64::from(MAX_ALG_R);
    let min_rho = f64::from(MIN_SHAPE_S_ACTIVE_HYST_RHO);
    let max_rho = f64::from(MAX_SHAPE_S_HYST_RHO);
    let max_eta = f64::from(MAX_SHAPE_S_HYST_ETA);
    let alpha_demag = demag_alpha_f64(f_s_core_hz);
    let d_rail_v = SimdF64x4::splat(d_rail);

    let mut adj_rc_loc = vec![0.0_f64; mp];
    let mut adj_rp_loc = vec![0.0_f64; mp];
    let mut half_lin = vec![0.0_f64; mp];
    let mut adj_re_buf = vec![0.0_f64; mp];
    let mut r_raw_buf = vec![0.0_f64; mp];
    let mut dc_buf = vec![0.0_f64; mp];
    let mut adj_dv_buf = vec![[[0.0_f64; 4]; 2]; mp];
    let mut adj_e_src = vec![0.0_f64; mp];
    let mut lam_tot = [vec![0.0_f64; mp], vec![0.0_f64; mp]];
    let mut phi_e = [vec![0.0_f64; mp], vec![0.0_f64; mp]];
    let mut dphi_e = [vec![0.0_f64; mp], vec![0.0_f64; mp]];
    let mut adj_u_dir = [vec![0.0_f64; mp], vec![0.0_f64; mp]];

    for c in (0..SONA_V5_CELLS_PER_STRIP).rev() {
        let ds = &strip.stages_d[c];
        let ss = &strip.stages_s[c];
        let mut adj_ym = vec![[[0.0_f64; 4]; 2]; mp];

        let link_v =
            SimdF64x4::from_array(ds.stereo_link).clamp(SimdF64x4::ZERO, SimdF64x4::splat(1.0));
        let mut u_cl = vec![[[0.0_f64; 4]; 2]; mp];
        let mut r_raw_fw = vec![[[0.0_f64; 4]; 2]; mp];
        let mut dr_fw = vec![[[0.0_f64; 4]; 2]; mp];
        let mut r_mid_fw = vec![[0.0_f64; 4]; mp];
        let mut r_link_fw = vec![[[0.0_f64; 4]; 2]; mp];
        for m in 0..mp {
            let ul_v =
                SimdF64x4::from_array(pss_tape.tapes[m].y_m[c][0]).clamp(-d_rail_v, d_rail_v);
            let ur_v = if mono_4lane {
                SimdF64x4::ZERO
            } else {
                SimdF64x4::from_array(pss_tape.tapes[m].y_m[c][1]).clamp(-d_rail_v, d_rail_v)
            };
            let (rl_v, drl_v) = ul_v.smooth_full_wave();
            let (rr_v, drr_v) = if mono_4lane {
                (SimdF64x4::ZERO, SimdF64x4::ZERO)
            } else {
                ur_v.smooth_full_wave()
            };
            let rm_v = (rl_v + rr_v).scale(0.5);
            let (rll_v, rlr_v) = if mono_4lane {
                (rl_v, SimdF64x4::ZERO)
            } else {
                (
                    (rm_v - rl_v).mul_add(link_v, rl_v),
                    (rm_v - rr_v).mul_add(link_v, rr_v),
                )
            };
            u_cl[m] = [ul_v.to_array(), ur_v.to_array()];
            r_raw_fw[m] = [rl_v.to_array(), rr_v.to_array()];
            dr_fw[m] = [drl_v.to_array(), drr_v.to_array()];
            r_mid_fw[m] = rm_v.to_array();
            r_link_fw[m] = [rll_v.to_array(), rlr_v.to_array()];
        }

        for l in 0..4 {
            let poles = hydrate_d_asym_poles_and_derivs(
                ds.tau_atk_inv_hz[l],
                ds.tau_rel_inv_hz[l],
                f_s_core_hz,
            );
            let beta_s =
                ds.beta_signed[l].clamp(-f64::from(MAX_DYN_D_BETA), f64::from(MAX_DYN_D_BETA));
            let beta_r = ds.beta_rect[l].clamp(0.0, f64::from(MAX_DYN_D_BETA));
            let link = link_v.0[l];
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
                    let t = &pss_tape.tapes[m];
                    let adj_ys = adj_x[m][ch][l];
                    let dv = t.d_out[c][ch][l];
                    let dc = dv.clamp(-s_rail, s_rail);
                    let r_raw = (dc * drv).clamp(-r_lim, r_lim);
                    dc_buf[m] = dc;
                    r_raw_buf[m] = r_raw;
                    let rc = if hyst_active {
                        (r_raw + hyst_eta * (t.s_play_cur[c][ch][l] - r_raw)).clamp(-r_lim, r_lim)
                    } else {
                        r_raw
                    };
                    let rp = t.s_r_prev[c][ch][l];
                    let dp = t.s_d_prev[c][ch][l];
                    let (ao, ae, dao_p, dao_n, dae_p, dae_n) =
                        eval_alg_adaa1_f64_val_and_derivs(rp, rc);
                    let (wo, dwo_p, dwo_n) = eval_c2_wf_odd_f64_val_and_derivs(rp, rc);
                    let odd_wf = (1.0 - wf_m) * ao + wf_m * wo;
                    let nonlin = odd_wf + g_ev * ae;
                    let d_al = 0.5 * (dc + dp);

                    grads.stages_s[c].lin_mix[l] += adj_ys * (d_al - nonlin);
                    let adj_nl = adj_ys * (1.0 - lin_m);
                    half_lin[m] = 0.5 * adj_ys * lin_m;
                    grads.stages_s[c].g_even[l] += adj_nl * ae;
                    grads.stages_s[c].wf_mix[l] += adj_nl * (wo - ao);
                    let a_ao = adj_nl * (1.0 - wf_m);
                    let a_wo = adj_nl * wf_m;
                    let a_ae = adj_nl * g_ev;
                    adj_rp_loc[m] = a_ao * dao_p + a_ae * dae_p + a_wo * dwo_p;
                    adj_rc_loc[m] = a_ao * dao_n + a_ae * dae_n + a_wo * dwo_n;
                }

                if hyst_active {
                    for m in 0..mp {
                        let m_next = (m + 1) % mp;
                        let adj_rc_tot = adj_rc_loc[m] + adj_rp_loc[m_next];
                        let t = &pss_tape.tapes[m];
                        let r_raw = r_raw_buf[m];
                        let re_raw = r_raw + hyst_eta * (t.s_play_cur[c][ch][l] - r_raw);
                        let adj_re = if re_raw.abs() < r_lim {
                            adj_rc_tot
                        } else {
                            0.0
                        };
                        adj_re_buf[m] = adj_re;
                        if ss.hyst_eta[l] < max_eta {
                            grads.stages_s[c].hyst_eta[l] +=
                                adj_re * (t.s_play_cur[c][ch][l] - r_raw);
                        }
                    }
                    let mut adj_p = 0.0_f64;
                    let mut phi_p = 1.0_f64;
                    for m in (0..mp).rev() {
                        let diff =
                            r_raw_buf[m] - alpha_demag * pss_tape.tapes[m].s_play_prev[c][ch][l];
                        let ap_tot = adj_re_buf[m] * hyst_eta + adj_p;
                        if diff.abs() < hyst_rho {
                            adj_p = alpha_demag * ap_tot;
                            phi_p *= alpha_demag;
                        } else {
                            adj_p = 0.0;
                            phi_p = 0.0;
                        }
                    }
                    let mut adj_p_cur = adj_p / (1.0 - phi_p).max(1.0e-15);
                    for m in (0..mp).rev() {
                        let m_next = (m + 1) % mp;
                        let t = &pss_tape.tapes[m];
                        let dc = dc_buf[m];
                        let r_raw = r_raw_buf[m];
                        let adj_dc_tot = half_lin[m] + half_lin[m_next];
                        let adj_re = adj_re_buf[m];
                        let adj_p_tot = adj_re * hyst_eta + adj_p_cur;
                        let adj_r_dir = adj_re * (1.0 - hyst_eta);
                        let diff = r_raw - alpha_demag * t.s_play_prev[c][ch][l];
                        let adj_r_tot = if diff.abs() < hyst_rho {
                            adj_p_cur = alpha_demag * adj_p_tot;
                            adj_r_dir
                        } else {
                            adj_p_cur = 0.0;
                            if ss.hyst_rho[l] < max_rho {
                                grads.stages_s[c].hyst_rho[l] +=
                                    if diff > 0.0 { -adj_p_tot } else { adj_p_tot };
                            }
                            adj_r_dir + adj_p_tot
                        };
                        let adj_r_raw = if (dc * drv).abs() < r_lim {
                            adj_r_tot
                        } else {
                            0.0
                        };
                        let adj_dc = adj_dc_tot + adj_r_raw * drv;
                        grads.stages_s[c].drive[l] += adj_r_raw * dc;
                        adj_dv_buf[m][ch][l] = if t.d_out[c][ch][l].abs() < s_rail {
                            adj_dc
                        } else {
                            0.0
                        };
                    }
                } else {
                    for m in 0..mp {
                        let m_next = (m + 1) % mp;
                        let dc = dc_buf[m];
                        let adj_rc_tot = adj_rc_loc[m] + adj_rp_loc[m_next];
                        let adj_dc_tot = half_lin[m] + half_lin[m_next];
                        let adj_r_raw = if (dc * drv).abs() < r_lim {
                            adj_rc_tot
                        } else {
                            0.0
                        };
                        let adj_dc = adj_dc_tot + adj_r_raw * drv;
                        grads.stages_s[c].drive[l] += adj_r_raw * dc;
                        adj_dv_buf[m][ch][l] = if pss_tape.tapes[m].d_out[c][ch][l].abs() < s_rail {
                            adj_dc
                        } else {
                            0.0
                        };
                    }
                }

                for m in 0..mp {
                    let t = &pss_tape.tapes[m];
                    let adj_dv = adj_dv_buf[m][ch][l];
                    let e_val = t.d_e_cur[c][ch][l];
                    let vca = eval_vca_f64(
                        e_val,
                        ds.vca_theta_lin[l],
                        ds.vca_c_knee[l],
                        ds.vca_l_scale[l],
                        ds.vca_slope[l],
                        ds.vca_b_makeup[l],
                    );
                    let p_c = t.p_car[ch][l]
                        .clamp(-f64::from(MAX_DYN_D_CARRIER), f64::from(MAX_DYN_D_CARRIER));
                    let am = 1.0 + wp * p_c;
                    let u_c = u_cl[m][ch][l];
                    let adj_g = adj_dv * am * u_c;
                    adj_u_dir[ch][m] = adj_dv * vca.g * am;
                    if t.p_car[ch][l].abs() < f64::from(MAX_DYN_D_CARRIER) {
                        adj_p_car[m][ch][l] += adj_dv * vca.g * u_c * wp;
                    }
                    grads.stages_d[c].w_p[l] += adj_dv * vca.g * u_c * p_c;
                    grads.stages_d[c].b_dyn[l] += adj_dv * e_val;
                    grads.stages_d[c].vca_theta_lin[l] += adj_g * vca.dg_dtheta;
                    grads.stages_d[c].vca_c_knee[l] += adj_g * vca.dg_dcknee;
                    grads.stages_d[c].vca_l_scale[l] += adj_g * vca.dg_dlscale;
                    grads.stages_d[c].vca_slope[l] += adj_g * vca.dg_dslope;
                    grads.stages_d[c].vca_b_makeup[l] += adj_g * vca.dg_dbmakeup;

                    let drive_c = beta_s * u_c + beta_r * r_link_fw[m][ch][l];
                    let (ph, dph) = if poles.delta_alpha > 0.0 {
                        soft_rect_quartic_f64(drive_c - t.d_e_prev[c][ch][l])
                    } else {
                        (0.0, 0.0)
                    };
                    phi_e[ch][m] = ph;
                    dphi_e[ch][m] = dph;
                    adj_e_src[m] = adj_e_prev[m][ch][l] + adj_dv * b_dyn + adj_g * vca.dg_de;
                }

                let mut adj_e = 0.0_f64;
                let mut phi_e_prime = 1.0_f64;
                for m in (0..mp).rev() {
                    let lam = adj_e_src[m] + adj_e;
                    let j_m = if pss_tape.tapes[m].d_e_cur[c][ch][l].abs() < d_rail {
                        poles.alpha - poles.delta_alpha * dphi_e[ch][m]
                    } else {
                        0.0
                    };
                    adj_e = j_m * lam;
                    phi_e_prime *= j_m;
                }
                let mut adj_e_cur = adj_e / (1.0 - phi_e_prime).max(1.0e-15);
                for m in (0..mp).rev() {
                    let lam = adj_e_src[m] + adj_e_cur;
                    lam_tot[ch][m] = lam;
                    let j_m = if pss_tape.tapes[m].d_e_cur[c][ch][l].abs() < d_rail {
                        poles.alpha - poles.delta_alpha * dphi_e[ch][m]
                    } else {
                        0.0
                    };
                    adj_e_cur = j_m * lam;
                }
            }

            let one_m_a = 1.0 - poles.alpha;
            for m in 0..mp {
                let t = &pss_tape.tapes[m];
                let ul_c = u_cl[m][0][l];
                let drive_l = beta_s * ul_c + beta_r * r_link_fw[m][0][l];
                let adj_dl = lam_tot[0][m] * (one_m_a + poles.delta_alpha * dphi_e[0][m]);
                let (d_alpha_tot, d_delta_tot) = if mono_4lane {
                    adj_ym[m][0][l] =
                        adj_u_dir[0][m] + adj_dl * beta_s + (adj_dl * beta_r) * dr_fw[m][0][l];
                    grads.stages_d[c].beta_signed[l] += adj_dl * ul_c;
                    grads.stages_d[c].beta_rect[l] += adj_dl * r_link_fw[m][0][l];
                    (
                        lam_tot[0][m] * (t.d_e_prev[c][0][l] - drive_l),
                        lam_tot[0][m] * phi_e[0][m],
                    )
                } else {
                    let ur_c = u_cl[m][1][l];
                    let drive_r = beta_s * ur_c + beta_r * r_link_fw[m][1][l];
                    let adj_dr = lam_tot[1][m] * (one_m_a + poles.delta_alpha * dphi_e[1][m]);
                    let arl = adj_dl * beta_r;
                    let arr = adj_dr * beta_r;
                    let hl = 0.5 * link;
                    let dlk = 1.0 - hl;
                    adj_ym[m][0][l] =
                        adj_u_dir[0][m] + adj_dl * beta_s + (dlk * arl + hl * arr) * dr_fw[m][0][l];
                    adj_ym[m][1][l] =
                        adj_u_dir[1][m] + adj_dr * beta_s + (hl * arl + dlk * arr) * dr_fw[m][1][l];
                    grads.stages_d[c].beta_signed[l] += adj_dl * ul_c + adj_dr * ur_c;
                    grads.stages_d[c].beta_rect[l] +=
                        adj_dl * r_link_fw[m][0][l] + adj_dr * r_link_fw[m][1][l];
                    grads.stages_d[c].stereo_link[l] += arl * (r_mid_fw[m][l] - r_raw_fw[m][0][l])
                        + arr * (r_mid_fw[m][l] - r_raw_fw[m][1][l]);
                    (
                        lam_tot[0][m] * (t.d_e_prev[c][0][l] - drive_l)
                            + lam_tot[1][m] * (t.d_e_prev[c][1][l] - drive_r),
                        lam_tot[0][m] * phi_e[0][m] + lam_tot[1][m] * phi_e[1][m],
                    )
                };
                grads.stages_d[c].tau_rel_inv_hz[l] +=
                    d_alpha_tot * poles.d_alpha_dtrel + d_delta_tot * poles.d_delta_dtrel;
                grads.stages_d[c].tau_atk_inv_hz[l] +=
                    d_alpha_tot * poles.d_alpha_dtatk + d_delta_tot * poles.d_delta_dtatk;
            }
        }

        let mut adj_yl = vec![[[0.0_f64; 4]; 2]; mp];
        for m in 0..mp {
            adj_yl[m] = backprop_mix_m_f64(
                &strip.stages_m[c],
                &pss_tape.tapes[m].y_l[c],
                &adj_ym[m],
                mono_4lane,
                &mut grads.stages_m[c],
            );
        }

        let mut next_adj_x = vec![[[0.0_f64; 4]; 2]; mp];
        let mut next_adj_e = vec![[[0.0_f64; 4]; 2]; mp];
        let ro_opt = if c == 2 {
            Some(adj_l2_ro_curr.as_slice())
        } else {
            None
        };
        reverse_l_stage_pss(
            strip,
            c,
            pss_tape,
            Some(&adj_yl),
            ro_opt,
            f_s_core_hz,
            num_ch,
            grads,
            &mut next_adj_x,
            &mut next_adj_e,
            &mut adj_p_car,
        );
        adj_x = next_adj_x;
        adj_e_prev = next_adj_e;
    }

    let mut rev_out = Vec::with_capacity(mp);
    for m in 0..mp {
        let h = pss_tape.tapes[m].hwy_in;
        let (adj_u_in, adj_s_core_lt, adj_v_t) = if mono_4lane {
            let ax = SimdF64x4::from_array(adj_x[m][0]);
            grads.w_in_mid =
                (SimdF64x4::from_array(grads.w_in_mid) + ax.scale(h.u_in[0])).to_array();
            grads.w_hwy_mid =
                (SimdF64x4::from_array(grads.w_hwy_mid) + ax.scale(h.s_core_lt[0])).to_array();
            grads.w_vt_mid =
                (SimdF64x4::from_array(grads.w_vt_mid) + ax.scale(h.v_t[0])).to_array();
            (
                [ax.dot(SimdF64x4::from_array(strip.w_in_mid)), 0.0],
                [ax.dot(SimdF64x4::from_array(strip.w_hwy_mid)), 0.0],
                [ax.dot(SimdF64x4::from_array(strip.w_vt_mid)), 0.0],
            )
        } else {
            let u_mid = 0.5 * (h.u_in[0] + h.u_in[1]);
            let u_side = 0.5 * (h.u_in[0] - h.u_in[1]);
            let h_mid = 0.5 * (h.s_core_lt[0] + h.s_core_lt[1]);
            let h_side = 0.5 * (h.s_core_lt[0] - h.s_core_lt[1]);
            let v_mid = 0.5 * (h.v_t[0] + h.v_t[1]);
            let v_side = 0.5 * (h.v_t[0] - h.v_t[1]);
            let ax_l = SimdF64x4::from_array(adj_x[m][0]);
            let ax_r = SimdF64x4::from_array(adj_x[m][1]);
            let sum_x = ax_l + ax_r;
            let dif_x = ax_l - ax_r;
            grads.w_in_mid =
                (SimdF64x4::from_array(grads.w_in_mid) + sum_x.scale(u_mid)).to_array();
            grads.w_in_side =
                (SimdF64x4::from_array(grads.w_in_side) + dif_x.scale(u_side)).to_array();
            grads.w_hwy_mid =
                (SimdF64x4::from_array(grads.w_hwy_mid) + sum_x.scale(h_mid)).to_array();
            grads.w_hwy_side =
                (SimdF64x4::from_array(grads.w_hwy_side) + dif_x.scale(h_side)).to_array();
            grads.w_vt_mid =
                (SimdF64x4::from_array(grads.w_vt_mid) + sum_x.scale(v_mid)).to_array();
            grads.w_vt_side =
                (SimdF64x4::from_array(grads.w_vt_side) + dif_x.scale(v_side)).to_array();
            let adj_um = sum_x.dot(SimdF64x4::from_array(strip.w_in_mid));
            let adj_us = dif_x.dot(SimdF64x4::from_array(strip.w_in_side));
            let adj_hm = sum_x.dot(SimdF64x4::from_array(strip.w_hwy_mid));
            let adj_hs = dif_x.dot(SimdF64x4::from_array(strip.w_hwy_side));
            let adj_vm = sum_x.dot(SimdF64x4::from_array(strip.w_vt_mid));
            let adj_vs = dif_x.dot(SimdF64x4::from_array(strip.w_vt_side));
            (
                [0.5 * (adj_um + adj_us), 0.5 * (adj_um - adj_us)],
                [0.5 * (adj_hm + adj_hs), 0.5 * (adj_hm - adj_hs)],
                [0.5 * (adj_vm + adj_vs), 0.5 * (adj_vm - adj_vs)],
            )
        };
        rev_out.push(StripRevStepOutF64 {
            adj_u_in,
            adj_s_core_lt,
            adj_v_t,
            adj_p_car: adj_p_car[m],
        });
    }
    rev_out
}

#[cfg(test)]
mod tests {
    use core::f64::consts::TAU;

    use dnam_kernels::{SONA_V5_FEATURES_PER_STRIP, SONA_V5_STAGES_L};

    use crate::solver::eval::pss::strip_pss::eval_strip_pss_forward_f64;
    use crate::solver::eval::strip_bptt::{StripHighwayInF64, step_strip_forward_f64};

    use super::*;

    #[test]
    fn test_strip_pss_fixed_point_and_richardson_fd_below_1e6() {
        let mut s = SonaV5StripF64::identity();
        s.w_in_mid = [0.48, -0.32, 0.25, 0.36];
        s.w_in_side = [0.16, 0.22, -0.18, 0.14];
        s.w_hwy_mid = [0.24, -0.15, 0.28, -0.12];
        s.w_hwy_side = [-0.10, 0.17, -0.08, 0.13];
        s.post_s3_b_modal = [1.1, 0.9, 1.2, 0.85, 0.95, 1.15, 0.8, 1.05];
        for i in 0..SONA_V5_STAGES_L {
            s.stages_l[i].log2_fc_hz = [7.5, 8.8, 10.2, 11.6];
            s.stages_l[i].k = [0.45, 0.72, 1.05, 0.60];
            s.stages_l[i].env_w_g = [0.30, -0.22, 0.18, -0.12];
            s.stages_l[i].p_w_g = [0.20, -0.15, 0.12, 0.18];
            s.stages_l[i].env_w_k = [0.35, 0.20, 0.25, 0.12];
            s.stages_l[i].c_lp = [0.50, 0.42, 0.36, 0.48];
            s.stages_l[i].c_bp = [0.22, -0.18, 0.26, -0.14];
            s.stages_l[i].c_u = [0.25, 0.32, 0.20, 0.28];
        }
        for m in 0..5 {
            s.stages_m[m].cols = [
                [0.74, 0.08, -0.05, 0.04],
                [-0.06, 0.71, 0.09, -0.04],
                [0.05, -0.07, 0.73, 0.06],
                [-0.04, 0.05, -0.08, 0.77],
            ];
            s.stages_m[m].ms_couple = 0.22;
        }
        for c in 0..4 {
            s.stages_d[c].tau_atk_inv_hz = [120.0, 200.0, 80.0, 350.0];
            s.stages_d[c].tau_rel_inv_hz = [0.667, 2.5, 0.5, 1.25];
            s.stages_d[c].beta_signed = [0.22, -0.18, 0.14, -0.11];
            s.stages_d[c].beta_rect = [0.75, 0.60, 0.80, 0.55];
            s.stages_d[c].stereo_link = [0.35, 0.50, 0.25, 0.60];
            s.stages_d[c].vca_theta_lin = [0.0; 4];
            s.stages_d[c].vca_c_knee = [0.15, 0.20, 0.12, 0.22];
            s.stages_d[c].vca_l_scale = [-3.5; 4];
            s.stages_d[c].vca_slope = [0.55, 0.40, -0.25, 0.65];
            s.stages_d[c].vca_b_makeup = [0.12, -0.06, 0.10, 0.08];
            s.stages_d[c].w_p = [0.25, -0.20, 0.18, -0.12];
            s.stages_d[c].b_dyn = [0.08, -0.05, 0.06, -0.04];
            s.stages_s[c].drive = [1.8, 2.2, 1.3, 1.6];
            s.stages_s[c].g_even = [0.16, -0.12, 0.20, -0.10];
            s.stages_s[c].wf_mix = [0.30, 0.22, 0.38, 0.14];
            s.stages_s[c].lin_mix = [0.22, 0.28, 0.18, 0.24];
            s.stages_s[c].hyst_rho = [0.18, 0.24, 0.16, 0.0];
            s.stages_s[c].hyst_eta = [0.40, 0.32, 0.45, 0.0];
        }
        for f in 0..SONA_V5_FEATURES_PER_STRIP {
            s.w_ro_lr[0][f] = 0.22 * ((f as f64) * 0.37 + 1.0).sin();
            s.w_ro_lr[1][f] = 0.22 * ((f as f64) * 0.53 - 1.0).cos();
        }

        let mp = 128_usize;
        let fs = 96_000.0;
        let g_st = 0.9;
        let hwy: Vec<StripHighwayInF64> = (0..mp)
            .map(|m| {
                let ph = TAU * (m as f64) / (mp as f64);
                StripHighwayInF64 {
                    u_in: [
                        0.55 * (ph).sin() + 0.25 * (3.0 * ph + 0.4).cos(),
                        0.48 * (2.0 * ph).cos() - 0.22 * (5.0 * ph - 0.3).sin(),
                    ],
                    s_core_lt: [
                        0.28 * (2.0 * ph + 0.2).cos(),
                        -0.24 * (3.0 * ph - 0.1).sin(),
                    ],
                    v_t: [0.0; 2],
                }
            })
            .collect();
        let p_car: Vec<[[f64; 4]; 2]> = (0..mp)
            .map(|m| {
                let ph = TAU * (m as f64) / (mp as f64);
                core::array::from_fn(|ch| {
                    core::array::from_fn(|l| {
                        0.25 * (((l + 1) as f64) * ph + (ch as f64) * 0.5).sin()
                    })
                })
            })
            .collect();
        let w: Vec<[f64; 2]> = (0..mp)
            .map(|m| [((m as f64) * 0.19).cos(), -0.85 * ((m as f64) * 0.13).sin()])
            .collect();

        // 1. Exact PSS periodicity: stepping step_strip_forward_f64 from pss_state returns pss_state.
        let fwd = eval_strip_pss_forward_f64(&s, g_st, &hwy, &p_car, fs, false, true);
        let mut st_chk = fwd.pss_state;
        let mut max_out_err = 0.0_f64;
        for m in 0..mp {
            let o =
                step_strip_forward_f64(&s, g_st, hwy[m], p_car[m], fs, false, &mut st_chk, None);
            max_out_err = max_out_err
                .max((o.out_lr[0] - fwd.out_lr[m][0]).abs())
                .max((o.out_lr[1] - fwd.out_lr[m][1]).abs());
        }
        assert!(max_out_err < 1.0e-12, "PSS forward err={max_out_err:.3e}");
        for c in 0..4 {
            for ch in 0..2 {
                for l in 0..4 {
                    assert!(
                        (st_chk.d_env[c][ch][l] - fwd.pss_state.d_env[c][ch][l]).abs() < 1.0e-12
                    );
                    assert!(
                        (st_chk.s_play_prev[c][ch][l] - fwd.pss_state.s_play_prev[c][ch][l]).abs()
                            < 1.0e-12
                    );
                }
            }
        }
        for st_idx in 0..SONA_V5_STAGES_L {
            for ch in 0..2 {
                for l in 0..4 {
                    assert!(
                        (st_chk.l_s1[st_idx][ch][l] - fwd.pss_state.l_s1[st_idx][ch][l]).abs()
                            < 1.0e-12
                    );
                    assert!(
                        (st_chk.l_s2[st_idx][ch][l] - fwd.pss_state.l_s2[st_idx][ch][l]).abs()
                            < 1.0e-12
                    );
                }
            }
        }

        // 2. 4th-order Richardson central FD < 1e-6 on IFT wrap-around BPTT.
        let mut grads = SonaV5StripGradsF64::zero();
        let rev = eval_strip_pss_bptt_f64(
            &s,
            g_st,
            fwd.tape.as_ref().unwrap(),
            &w,
            fs,
            false,
            &mut grads,
        );
        let eval_loss = |cand: &SonaV5StripF64, h_seq: &[StripHighwayInF64]| -> f64 {
            let f = eval_strip_pss_forward_f64(cand, g_st, h_seq, &p_car, fs, false, false);
            (0..mp)
                .map(|m| f.out_lr[m][0] * w[m][0] + f.out_lr[m][1] * w[m][1])
                .sum()
        };
        let eps = 5.0e-4;
        let eps_narrow = 2.0e-5;
        type MutFn = fn(&mut SonaV5StripF64, f64);
        let probes: [(&str, f64, f64, MutFn); 16] = [
            (
                "L0.log2_fc[0]",
                grads.stages_l[0].log2_fc_hz[0],
                eps,
                |x, d| x.stages_l[0].log2_fc_hz[0] += d,
            ),
            (
                "L1.env_w_g[0]",
                grads.stages_l[1].env_w_g[0],
                eps,
                |x, d| x.stages_l[1].env_w_g[0] += d,
            ),
            (
                "L4.log2_fc[1]",
                grads.stages_l[4].log2_fc_hz[1],
                eps,
                |x, d| x.stages_l[4].log2_fc_hz[1] += d,
            ),
            ("L5.k[2]", grads.stages_l[5].k[2], eps, |x, d| {
                x.stages_l[5].k[2] += d
            }),
            (
                "M0.cols[1][0]",
                grads.stages_m[0].cols[1][0],
                eps,
                |x, d| x.stages_m[0].cols[1][0] += d,
            ),
            (
                "D0.tau_atk[0]",
                grads.stages_d[0].tau_atk_inv_hz[0],
                1.0e-3,
                |x, d| x.stages_d[0].tau_atk_inv_hz[0] += d,
            ),
            (
                "D0.tau_rel[0]",
                grads.stages_d[0].tau_rel_inv_hz[0],
                1.0e-4,
                |x, d| x.stages_d[0].tau_rel_inv_hz[0] += d,
            ),
            (
                "D0.vca_slope[0]",
                grads.stages_d[0].vca_slope[0],
                eps,
                |x, d| x.stages_d[0].vca_slope[0] += d,
            ),
            (
                "D1.stereo_link[1]",
                grads.stages_d[1].stereo_link[1],
                eps,
                |x, d| x.stages_d[1].stereo_link[1] += d,
            ),
            (
                "D2.beta_rect[2]",
                grads.stages_d[2].beta_rect[2],
                eps,
                |x, d| x.stages_d[2].beta_rect[2] += d,
            ),
            ("S0.drive[0]", grads.stages_s[0].drive[0], eps, |x, d| {
                x.stages_s[0].drive[0] += d
            }),
            (
                "S0.hyst_rho[0]",
                grads.stages_s[0].hyst_rho[0],
                eps_narrow,
                |x, d| x.stages_s[0].hyst_rho[0] += d,
            ),
            (
                "S0.hyst_eta[0]",
                grads.stages_s[0].hyst_eta[0],
                eps,
                |x, d| x.stages_s[0].hyst_eta[0] += d,
            ),
            ("w_ro[0][2]", grads.w_ro_lr[0][2], eps, |x, d| {
                x.w_ro_lr[0][2] += d
            }),
            ("w_ro[1][21]", grads.w_ro_lr[1][21], eps, |x, d| {
                x.w_ro_lr[1][21] += d
            }),
            ("w_hwy_mid[1]", grads.w_hwy_mid[1], eps, |x, d| {
                x.w_hwy_mid[1] += d
            }),
        ];
        for (name, ana, h, mutate) in probes {
            let (mut sp1, mut sm1, mut sp2, mut sm2) = (s, s, s, s);
            mutate(&mut sp1, h);
            mutate(&mut sm1, -h);
            mutate(&mut sp2, 2.0 * h);
            mutate(&mut sm2, -2.0 * h);
            let fd = (8.0 * (eval_loss(&sp1, &hwy) - eval_loss(&sm1, &hwy))
                - (eval_loss(&sp2, &hwy) - eval_loss(&sm2, &hwy)))
                / (12.0 * h);
            let rel = (ana - fd).abs() / ana.abs().max(fd.abs()).max(1.0e-6);
            assert!(
                rel < 1.0e-6,
                "PSS IFT {name}: ana={ana:.12e} fd={fd:.12e} rel={rel:.3e}"
            );
        }
        let (mut hp, mut hm) = (hwy.clone(), hwy.clone());
        hp[19].u_in[0] += eps_narrow;
        hm[19].u_in[0] -= eps_narrow;
        let fd_u = (eval_loss(&s, &hp) - eval_loss(&s, &hm)) / (2.0 * eps_narrow);
        let rel_u = (rev[19].adj_u_in[0] - fd_u).abs() / fd_u.abs().max(1.0e-6);
        assert!(rel_u < 1.0e-6, "PSS IFT adj_u_in rel={rel_u:.3e}");
    }
}
