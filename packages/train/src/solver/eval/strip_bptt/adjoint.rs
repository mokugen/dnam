//! Exact reverse-mode BPTT step for one homogeneous `[L -> M -> D -> S] x 4 + [L_4 -> M_4 -> L_5]`
//! Strip-Highway strip (`28`-feature readout, 3-source `(u_in, s_core_<t, v_T)` M/S ingress,
//! `StereoVec8` 8-lane stereo + `1 -> 1` 4-lane mono fast path, and binomial `L_2` readout delay;
//! `ADR-0030`, `ref[arch.operators.differentiability]`).

use dnam_kernels::{
    DYN_D_SAFETY_RAIL, MAX_ALG_R, MAX_DYN_D_B_DYN, MAX_DYN_D_BETA, MAX_DYN_D_CARRIER,
    MAX_DYN_D_W_P, MAX_LTV_OCT_WEIGHT, MAX_LTV_TPT_K_BASE, MAX_LTV_TPT_W_K, MAX_MIX_M_MS_COUPLE,
    MAX_SHAPE_S_DRIVE, MAX_SHAPE_S_G_EVEN, SHAPE_S_SAFETY_RAIL, SONA_V5_CELLS_PER_STRIP,
    SONA_V5_L4_READOUT_OFFSET, SONA_V5_L5_READOUT_OFFSET,
};

use crate::solver::model::{SonaV5StripF64, StripMStageF64};

use super::cell_math::{
    LtvCoeffsF64, eval_alg_adaa1_f64_val_and_derivs, eval_c2_wf_odd_f64_val_and_derivs,
    eval_ltv_coeffs_f64, eval_vca_f64, smooth_full_wave_f64,
};
use super::{
    SonaV5StripGradsF64, StripRevStepOutF64, StripStateF64, StripStepTapeF64,
    effective_w_ro_and_scale, hydrate_d_alpha_and_dtau, prewarp_g_and_dlog2,
};

/// Exact reverse-mode step matching [`super::step_strip_forward_f64`], propagating `adj_state`
/// backwards across subsamples and chunk boundaries, accumulating `grads`, and returning
/// [`StripRevStepOutF64`] (`adj_u_in`, `adj_s_core_lt`, `adj_v_t`, `adj_p_car`).
#[allow(clippy::too_many_arguments)]
pub fn step_strip_reverse_f64(
    strip: &SonaV5StripF64,
    g_strip: f64,
    tape: &StripStepTapeF64,
    adj_out_lr: [f64; 2],
    f_s_core_hz: f64,
    mono_4lane: bool,
    adj_state: &mut StripStateF64,
    grads: &mut SonaV5StripGradsF64,
) -> StripRevStepOutF64 {
    step_strip_reverse_with_s3_adj_f64(
        strip,
        g_strip,
        tape,
        adj_out_lr,
        None,
        f_s_core_hz,
        mono_4lane,
        adj_state,
        grads,
    )
}

/// Exact reverse-mode step matching [`super::step_strip_forward_f64`], optionally injecting an
/// auxiliary core-rate adjoint `adj_s3_inject` (`[ch][lane]`) directly at the output of `S_3`
/// (`tape.l_in[4]`) for `S_3` virtual-internal-wave homotopy (`ADR-0030`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn step_strip_reverse_with_s3_adj_f64(
    strip: &SonaV5StripF64,
    g_strip: f64,
    tape: &StripStepTapeF64,
    adj_out_lr: [f64; 2],
    adj_s3_inject: Option<[[f64; 4]; 2]>,
    f_s_core_hz: f64,
    mono_4lane: bool,
    adj_state: &mut StripStateF64,
    grads: &mut SonaV5StripGradsF64,
) -> StripRevStepOutF64 {
    let num_ch = if mono_4lane { 1 } else { 2 };
    let adj_out = if mono_4lane {
        [adj_out_lr[0] + adj_out_lr[1], 0.0]
    } else {
        adj_out_lr
    };
    let g = g_strip.clamp(0.0, 4.0);
    let g_open = g_strip > 0.0 && g_strip < 4.0;
    let mut adj_l5_ro = [0.0_f64; 2];
    let mut adj_l4_ro = [0.0_f64; 2];
    let mut adj_l2_delayed = [0.0_f64; 2];
    for ch in 0..num_ch {
        if g_open {
            grads.g_strip +=
                adj_out[ch] * ((tape.l2_ro_delayed[ch] + tape.l4_ro[ch]) + tape.l5_ro[ch]);
        }
        let ag = adj_out[ch] * g;
        adj_l2_delayed[ch] = ag;
        adj_l4_ro[ch] = ag;
        adj_l5_ro[ch] = ag;
    }

    // Binomial [1, 2, 1]/4 L_2 readout pullback.
    let adj_l2_ro_curr = [
        0.25 * adj_l2_delayed[0] + adj_state.l2_ro_delay[0][0],
        0.25 * adj_l2_delayed[1] + adj_state.l2_ro_delay[0][1],
    ];
    let next_adj_d0 = [
        0.5 * adj_l2_delayed[0] + adj_state.l2_ro_delay[1][0],
        0.5 * adj_l2_delayed[1] + adj_state.l2_ro_delay[1][1],
    ];
    let next_adj_d1 = [0.25 * adj_l2_delayed[0], 0.25 * adj_l2_delayed[1]];
    adj_state.l2_ro_delay = [next_adj_d0, next_adj_d1];

    // 1. Reverse terminal L_5 (features 16..28: LP_5, BP_5, HP_5; modulated by e_3).
    let mut adj_p_car = [[0.0_f64; 4]; 2];
    let mut adj_u_l5 = [[0.0_f64; 4]; 2];
    let mut adj_e_prev = [[0.0_f64; 4]; 2];
    let l5 = &strip.stages_l[5];
    for l in 0..4 {
        let (g_base, dg_dlog2) = prewarp_g_and_dlog2(l5.log2_fc_hz[l], f_s_core_hz);
        let k_base = l5.k[l].clamp(0.01, f64::from(MAX_LTV_TPT_K_BASE));
        let w_g = l5.env_w_g[l].clamp(
            -f64::from(MAX_LTV_OCT_WEIGHT),
            f64::from(MAX_LTV_OCT_WEIGHT),
        );
        let w_p = l5.p_w_g[l].clamp(
            -f64::from(MAX_LTV_OCT_WEIGHT),
            f64::from(MAX_LTV_OCT_WEIGHT),
        );
        let w_k = l5.env_w_k[l].clamp(0.0, f64::from(MAX_LTV_TPT_W_K));
        for ch in 0..num_ch {
            let a_ro = adj_l5_ro[ch];
            let (wl, dwl) = effective_w_ro_and_scale(strip, ch, SONA_V5_L5_READOUT_OFFSET + l);
            let (wb, dwb) = effective_w_ro_and_scale(strip, ch, SONA_V5_L5_READOUT_OFFSET + 4 + l);
            let (wh, dwh) = effective_w_ro_and_scale(strip, ch, SONA_V5_L5_READOUT_OFFSET + 8 + l);
            grads.w_ro_lr[ch][SONA_V5_L5_READOUT_OFFSET + l] += a_ro * tape.l_lp[5][ch][l] * dwl;
            grads.w_ro_lr[ch][SONA_V5_L5_READOUT_OFFSET + 4 + l] +=
                a_ro * tape.l_bp[5][ch][l] * dwb;
            grads.w_ro_lr[ch][SONA_V5_L5_READOUT_OFFSET + 8 + l] += a_ro * tape.l5_hp[ch][l] * dwh;
            let alp = a_ro * wl;
            let abp = a_ro * wb;
            let ahp = a_ro * wh;

            let cc = eval_ltv_coeffs_f64(
                g_base,
                k_base,
                w_g,
                w_p,
                w_k,
                tape.l_e_prev[5][ch][l],
                tape.p_car[ch][l],
            );
            let (ns, au, ae, ap, agb, akb, awg, awp, awk) = backprop_ltv_lane(
                tape.l_in[5][ch][l],
                tape.l_s1_prev[5][ch][l],
                tape.l_s2_prev[5][ch][l],
                &cc,
                w_g,
                w_p,
                w_k,
                alp,
                abp,
                ahp,
                [adj_state.l_s1[5][ch][l], adj_state.l_s2[5][ch][l]],
                true,
            );
            adj_state.l_s1[5][ch][l] = ns[0];
            adj_state.l_s2[5][ch][l] = ns[1];
            adj_u_l5[ch][l] = au;
            adj_e_prev[ch][l] += ae;
            adj_p_car[ch][l] += ap;
            grads.stages_l[5].log2_fc_hz[l] += agb * dg_dlog2;
            grads.stages_l[5].k[l] += akb;
            grads.stages_l[5].env_w_g[l] += awg;
            grads.stages_l[5].p_w_g[l] += awp;
            grads.stages_l[5].env_w_k[l] += awk;
        }
    }

    // 2. Reverse M_4 (mapping y_l4 -> u_l5).
    let adj_y_l4 = backprop_mix_m_f64(
        &strip.stages_m[4],
        &tape.y_l[4],
        &adj_u_l5,
        mono_4lane,
        &mut grads.stages_m[4],
    );

    // 3. Reverse L_4 (features 8..16: LP_4, BP_4 + 3-tap tone output y_l4; ALSO modulated by e_3!).
    let mut adj_x = [[0.0_f64; 4]; 2];
    let l4 = &strip.stages_l[4];
    for l in 0..4 {
        let (g_base, dg_dlog2) = prewarp_g_and_dlog2(l4.log2_fc_hz[l], f_s_core_hz);
        let k_base = l4.k[l].clamp(0.01, f64::from(MAX_LTV_TPT_K_BASE));
        let w_g = l4.env_w_g[l].clamp(
            -f64::from(MAX_LTV_OCT_WEIGHT),
            f64::from(MAX_LTV_OCT_WEIGHT),
        );
        let w_p = l4.p_w_g[l].clamp(
            -f64::from(MAX_LTV_OCT_WEIGHT),
            f64::from(MAX_LTV_OCT_WEIGHT),
        );
        let w_k = l4.env_w_k[l].clamp(0.0, f64::from(MAX_LTV_TPT_W_K));
        for ch in 0..num_ch {
            let ay = adj_y_l4[ch][l];
            grads.stages_l[4].c_u[l] += ay * tape.l_in[4][ch][l];
            grads.stages_l[4].c_lp[l] += ay * tape.l_lp[4][ch][l];
            grads.stages_l[4].c_bp[l] += ay * tape.l_bp[4][ch][l];

            let a_ro = adj_l4_ro[ch];
            let (wl, dwl) = effective_w_ro_and_scale(strip, ch, SONA_V5_L4_READOUT_OFFSET + l);
            let (wb, dwb) = effective_w_ro_and_scale(strip, ch, SONA_V5_L4_READOUT_OFFSET + 4 + l);
            grads.w_ro_lr[ch][SONA_V5_L4_READOUT_OFFSET + l] += a_ro * tape.l_lp[4][ch][l] * dwl;
            grads.w_ro_lr[ch][SONA_V5_L4_READOUT_OFFSET + 4 + l] +=
                a_ro * tape.l_bp[4][ch][l] * dwb;
            let alp = ay * l4.c_lp[l] + a_ro * wl;
            let abp = ay * l4.c_bp[l] + a_ro * wb;

            let cc = eval_ltv_coeffs_f64(
                g_base,
                k_base,
                w_g,
                w_p,
                w_k,
                tape.l_e_prev[4][ch][l],
                tape.p_car[ch][l],
            );
            let (ns, au, ae, ap, agb, akb, awg, awp, awk) = backprop_ltv_lane(
                tape.l_in[4][ch][l],
                tape.l_s1_prev[4][ch][l],
                tape.l_s2_prev[4][ch][l],
                &cc,
                w_g,
                w_p,
                w_k,
                alp,
                abp,
                0.0,
                [adj_state.l_s1[4][ch][l], adj_state.l_s2[4][ch][l]],
                true,
            );
            adj_state.l_s1[4][ch][l] = ns[0];
            adj_state.l_s2[4][ch][l] = ns[1];
            adj_x[ch][l] = ay * l4.c_u[l] + au;
            adj_e_prev[ch][l] += ae;
            adj_p_car[ch][l] += ap;
            grads.stages_l[4].log2_fc_hz[l] += agb * dg_dlog2;
            grads.stages_l[4].k[l] += akb;
            grads.stages_l[4].env_w_g[l] += awg;
            grads.stages_l[4].p_w_g[l] += awp;
            grads.stages_l[4].env_w_k[l] += awk;
        }
    }

    if let Some(inj) = adj_s3_inject {
        if mono_4lane {
            for l in 0..4 {
                adj_x[0][l] += inj[0][l] + inj[1][l];
            }
        } else {
            for ch in 0..2 {
                for l in 0..4 {
                    adj_x[ch][l] += inj[ch][l];
                }
            }
        }
    }

    // 4. Reverse cells 3..=0 ([L_c -> M_c -> D_c -> S_c]).
    let d_rail = f64::from(DYN_D_SAFETY_RAIL);
    let s_rail = f64::from(SHAPE_S_SAFETY_RAIL);
    let r_lim = f64::from(MAX_ALG_R);

    for c in (0..SONA_V5_CELLS_PER_STRIP).rev() {
        let ds = &strip.stages_d[c];
        let ss = &strip.stages_s[c];
        let mut adj_ym = [[0.0_f64; 4]; 2];
        for l in 0..4 {
            let (alpha, d_alpha_dtau, use_rel) =
                hydrate_d_alpha_and_dtau(ds.tau_atk_inv_hz[l], ds.tau_rel_inv_hz[l], f_s_core_hz);
            let beta_s =
                ds.beta_signed[l].clamp(-f64::from(MAX_DYN_D_BETA), f64::from(MAX_DYN_D_BETA));
            let beta_r = ds.beta_rect[l].clamp(0.0, f64::from(MAX_DYN_D_BETA));
            let link = ds.stereo_link[l].clamp(0.0, 1.0);
            let wp = ds.w_p[l].clamp(-f64::from(MAX_DYN_D_W_P), f64::from(MAX_DYN_D_W_P));
            let b_dyn = ds.b_dyn[l].clamp(-f64::from(MAX_DYN_D_B_DYN), f64::from(MAX_DYN_D_B_DYN));
            let drv = ss.drive[l].clamp(0.0, f64::from(MAX_SHAPE_S_DRIVE));
            let g_ev = ss.g_even[l].clamp(
                -f64::from(MAX_SHAPE_S_G_EVEN),
                f64::from(MAX_SHAPE_S_G_EVEN),
            );
            let wf_m = ss.wf_mix[l].clamp(0.0, 1.0);
            let lin_m = ss.lin_mix[l].clamp(0.0, 1.0);

            let ul_c = tape.y_m[c][0][l].clamp(-d_rail, d_rail);
            let ur_c = if mono_4lane {
                0.0
            } else {
                tape.y_m[c][1][l].clamp(-d_rail, d_rail)
            };
            let (rl, drl_du) = smooth_full_wave_f64(ul_c);
            let (rr, drr_du) = if mono_4lane {
                (0.0, 0.0)
            } else {
                smooth_full_wave_f64(ur_c)
            };
            let r_mid = 0.5 * (rl + rr);
            let r_link = if mono_4lane {
                [rl, 0.0]
            } else {
                [rl + link * (r_mid - rl), rr + link * (r_mid - rr)]
            };
            let u_ch = [ul_c, ur_c];
            let mut lam = [0.0_f64; 2];
            let mut adj_u_dir = [0.0_f64; 2];

            for ch in 0..num_ch {
                let adj_ys = adj_x[ch][l];
                let dv = tape.d_out[c][ch][l];
                let dc = dv.clamp(-s_rail, s_rail);
                let rc = (dc * drv).clamp(-r_lim, r_lim);
                let rp = tape.s_r_prev[c][ch][l];
                let dp = tape.s_d_prev[c][ch][l];
                let (ao, ae, dao_p, dao_n, dae_p, dae_n) =
                    eval_alg_adaa1_f64_val_and_derivs(rp, rc);
                let (wo, dwo_p, dwo_n) = eval_c2_wf_odd_f64_val_and_derivs(rp, rc);
                let odd_wf = (1.0 - wf_m) * ao + wf_m * wo;
                let nonlin = odd_wf + g_ev * ae;
                let d_al = 0.5 * (dc + dp);

                grads.stages_s[c].lin_mix[l] += adj_ys * (d_al - nonlin);
                let adj_nl = adj_ys * (1.0 - lin_m);
                let half_lin = 0.5 * adj_ys * lin_m;
                grads.stages_s[c].g_even[l] += adj_nl * ae;
                grads.stages_s[c].wf_mix[l] += adj_nl * (wo - ao);
                let a_ao = adj_nl * (1.0 - wf_m);
                let a_wo = adj_nl * wf_m;
                let a_ae = adj_nl * g_ev;

                let adj_rp_loc = a_ao * dao_p + a_ae * dae_p + a_wo * dwo_p;
                let adj_rc_loc = a_ao * dao_n + a_ae * dae_n + a_wo * dwo_n;
                let adj_rc_tot = adj_rc_loc + adj_state.s_r_prev[c][ch][l];
                let adj_dc_tot = half_lin + adj_state.s_d_prev[c][ch][l];
                adj_state.s_r_prev[c][ch][l] = adj_rp_loc;
                adj_state.s_d_prev[c][ch][l] = half_lin;

                let adj_r_raw = if (dc * drv).abs() < r_lim {
                    adj_rc_tot
                } else {
                    0.0
                };
                let adj_dc = adj_dc_tot + adj_r_raw * drv;
                grads.stages_s[c].drive[l] += adj_r_raw * dc;
                let adj_dv = if dv.abs() < s_rail { adj_dc } else { 0.0 };

                let e_val = tape.d_e_cur[c][ch][l];
                let vca = eval_vca_f64(
                    e_val,
                    ds.vca_theta_lin[l],
                    ds.vca_c_knee[l],
                    ds.vca_l_scale[l],
                    ds.vca_slope[l],
                    ds.vca_b_makeup[l],
                );
                let p_c = tape.p_car[ch][l]
                    .clamp(-f64::from(MAX_DYN_D_CARRIER), f64::from(MAX_DYN_D_CARRIER));
                let am = 1.0 + wp * p_c;
                let adj_g = adj_dv * am * u_ch[ch];
                adj_u_dir[ch] = adj_dv * vca.g * am;
                if tape.p_car[ch][l].abs() < f64::from(MAX_DYN_D_CARRIER) {
                    adj_p_car[ch][l] += adj_dv * vca.g * u_ch[ch] * wp;
                }
                grads.stages_d[c].w_p[l] += adj_dv * vca.g * u_ch[ch] * p_c;
                grads.stages_d[c].b_dyn[l] += adj_dv * e_val;
                grads.stages_d[c].vca_theta_lin[l] += adj_g * vca.dg_dtheta;
                grads.stages_d[c].vca_c_knee[l] += adj_g * vca.dg_dcknee;
                grads.stages_d[c].vca_l_scale[l] += adj_g * vca.dg_dlscale;
                grads.stages_d[c].vca_slope[l] += adj_g * vca.dg_dslope;
                grads.stages_d[c].vca_b_makeup[l] += adj_g * vca.dg_dbmakeup;

                let adj_e_tot = adj_e_prev[ch][l]
                    + adj_dv * b_dyn
                    + adj_g * vca.dg_de
                    + adj_state.d_env[c][ch][l];
                lam[ch] = adj_e_tot;
                adj_state.d_env[c][ch][l] = alpha * adj_e_tot;
            }

            let one_m_a = 1.0 - alpha;
            let drive_l = beta_s * ul_c + beta_r * r_link[0];
            let adj_dl = lam[0] * one_m_a;
            let d_alpha_tot = if mono_4lane {
                adj_ym[0][l] = adj_u_dir[0] + adj_dl * beta_s + (adj_dl * beta_r) * drl_du;
                grads.stages_d[c].beta_signed[l] += adj_dl * ul_c;
                grads.stages_d[c].beta_rect[l] += adj_dl * r_link[0];
                lam[0] * (tape.d_e_prev[c][0][l] - drive_l)
            } else {
                let drive_r = beta_s * ur_c + beta_r * r_link[1];
                let adj_dr = lam[1] * one_m_a;
                let arl = adj_dl * beta_r;
                let arr = adj_dr * beta_r;
                let hl = 0.5 * link;
                let dlk = 1.0 - hl;
                adj_ym[0][l] = adj_u_dir[0] + adj_dl * beta_s + (dlk * arl + hl * arr) * drl_du;
                adj_ym[1][l] = adj_u_dir[1] + adj_dr * beta_s + (hl * arl + dlk * arr) * drr_du;
                grads.stages_d[c].beta_signed[l] += adj_dl * ul_c + adj_dr * ur_c;
                grads.stages_d[c].beta_rect[l] += adj_dl * r_link[0] + adj_dr * r_link[1];
                grads.stages_d[c].stereo_link[l] += arl * (r_mid - rl) + arr * (r_mid - rr);
                lam[0] * (tape.d_e_prev[c][0][l] - drive_l)
                    + lam[1] * (tape.d_e_prev[c][1][l] - drive_r)
            };
            if use_rel {
                grads.stages_d[c].tau_rel_inv_hz[l] += d_alpha_tot * d_alpha_dtau;
            } else {
                grads.stages_d[c].tau_atk_inv_hz[l] += d_alpha_tot * d_alpha_dtau;
            }
        }

        // Reverse Atom M_c.
        let adj_yl = backprop_mix_m_f64(
            &strip.stages_m[c],
            &tape.y_l[c],
            &adj_ym,
            mono_4lane,
            &mut grads.stages_m[c],
        );

        // Reverse Atom L_c.
        let ls = &strip.stages_l[c];
        let mut next_adj_x = [[0.0_f64; 4]; 2];
        let mut next_adj_e = [[0.0_f64; 4]; 2];
        for l in 0..4 {
            let (g_base, dg_dlog2) = prewarp_g_and_dlog2(ls.log2_fc_hz[l], f_s_core_hz);
            let k_base = ls.k[l].clamp(0.01, f64::from(MAX_LTV_TPT_K_BASE));
            let w_g = if c == 0 {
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
            let w_k = if c == 0 {
                0.0
            } else {
                ls.env_w_k[l].clamp(0.0, f64::from(MAX_LTV_TPT_W_K))
            };
            for ch in 0..num_ch {
                let ay = adj_yl[ch][l];
                grads.stages_l[c].c_u[l] += ay * tape.l_in[c][ch][l];
                grads.stages_l[c].c_lp[l] += ay * tape.l_lp[c][ch][l];
                grads.stages_l[c].c_bp[l] += ay * tape.l_bp[c][ch][l];
                let mut alp = ay * ls.c_lp[l];
                let mut abp = ay * ls.c_bp[l];
                if c == 2 {
                    let ar = adj_l2_ro_curr[ch];
                    let (wl, dwl) = effective_w_ro_and_scale(strip, ch, l);
                    let (wb, dwb) = effective_w_ro_and_scale(strip, ch, 4 + l);
                    grads.w_ro_lr[ch][l] += ar * tape.l_lp[2][ch][l] * dwl;
                    grads.w_ro_lr[ch][4 + l] += ar * tape.l_bp[2][ch][l] * dwb;
                    alp += ar * wl;
                    abp += ar * wb;
                }
                let cc = eval_ltv_coeffs_f64(
                    g_base,
                    k_base,
                    w_g,
                    w_p,
                    w_k,
                    tape.l_e_prev[c][ch][l],
                    tape.p_car[ch][l],
                );
                let (ns, au, ae, ap, agb, akb, awg, awp, awk) = backprop_ltv_lane(
                    tape.l_in[c][ch][l],
                    tape.l_s1_prev[c][ch][l],
                    tape.l_s2_prev[c][ch][l],
                    &cc,
                    w_g,
                    w_p,
                    w_k,
                    alp,
                    abp,
                    0.0,
                    [adj_state.l_s1[c][ch][l], adj_state.l_s2[c][ch][l]],
                    c > 0,
                );
                adj_state.l_s1[c][ch][l] = ns[0];
                adj_state.l_s2[c][ch][l] = ns[1];
                next_adj_x[ch][l] = ay * ls.c_u[l] + au;
                next_adj_e[ch][l] = ae;
                adj_p_car[ch][l] += ap;
                grads.stages_l[c].log2_fc_hz[l] += agb * dg_dlog2;
                grads.stages_l[c].k[l] += akb;
                if c > 0 {
                    grads.stages_l[c].env_w_g[l] += awg;
                    grads.stages_l[c].env_w_k[l] += awk;
                }
                grads.stages_l[c].p_w_g[l] += awp;
            }
        }
        adj_x = next_adj_x;
        adj_e_prev = next_adj_e;
    }

    // 5. Reverse 3-source Strip-Highway M/S entry projection.
    let mut adj_u_in = [0.0_f64; 2];
    let mut adj_s_core_lt = [0.0_f64; 2];
    let mut adj_v_t = [0.0_f64; 2];
    if mono_4lane {
        let mut du = 0.0;
        let mut dh = 0.0;
        let mut dv = 0.0;
        for l in 0..4 {
            let ax = adj_x[0][l];
            grads.w_in_mid[l] += ax * tape.hwy_in.u_in[0];
            grads.w_hwy_mid[l] += ax * tape.hwy_in.s_core_lt[0];
            grads.w_vt_mid[l] += ax * tape.hwy_in.v_t[0];
            du += ax * strip.w_in_mid[l];
            dh += ax * strip.w_hwy_mid[l];
            dv += ax * strip.w_vt_mid[l];
        }
        adj_u_in[0] = du;
        adj_s_core_lt[0] = dh;
        adj_v_t[0] = dv;
    } else {
        let u_mid = 0.5 * (tape.hwy_in.u_in[0] + tape.hwy_in.u_in[1]);
        let u_side = 0.5 * (tape.hwy_in.u_in[0] - tape.hwy_in.u_in[1]);
        let h_mid = 0.5 * (tape.hwy_in.s_core_lt[0] + tape.hwy_in.s_core_lt[1]);
        let h_side = 0.5 * (tape.hwy_in.s_core_lt[0] - tape.hwy_in.s_core_lt[1]);
        let v_mid = 0.5 * (tape.hwy_in.v_t[0] + tape.hwy_in.v_t[1]);
        let v_side = 0.5 * (tape.hwy_in.v_t[0] - tape.hwy_in.v_t[1]);
        let (mut adj_um, mut adj_us) = (0.0, 0.0);
        let (mut adj_hm, mut adj_hs) = (0.0, 0.0);
        let (mut adj_vm, mut adj_vs) = (0.0, 0.0);
        for l in 0..4 {
            let sum_x = adj_x[0][l] + adj_x[1][l];
            let dif_x = adj_x[0][l] - adj_x[1][l];
            grads.w_in_mid[l] += sum_x * u_mid;
            grads.w_in_side[l] += dif_x * u_side;
            grads.w_hwy_mid[l] += sum_x * h_mid;
            grads.w_hwy_side[l] += dif_x * h_side;
            grads.w_vt_mid[l] += sum_x * v_mid;
            grads.w_vt_side[l] += dif_x * v_side;
            adj_um += sum_x * strip.w_in_mid[l];
            adj_us += dif_x * strip.w_in_side[l];
            adj_hm += sum_x * strip.w_hwy_mid[l];
            adj_hs += dif_x * strip.w_hwy_side[l];
            adj_vm += sum_x * strip.w_vt_mid[l];
            adj_vs += dif_x * strip.w_vt_side[l];
        }
        adj_u_in = [0.5 * (adj_um + adj_us), 0.5 * (adj_um - adj_us)];
        adj_s_core_lt = [0.5 * (adj_hm + adj_hs), 0.5 * (adj_hm - adj_hs)];
        adj_v_t = [0.5 * (adj_vm + adj_vs), 0.5 * (adj_vm - adj_vs)];
    }

    StripRevStepOutF64 {
        adj_u_in,
        adj_s_core_lt,
        adj_v_t,
        adj_p_car,
    }
}

#[inline]
fn backprop_mix_m_f64(
    ms: &StripMStageF64,
    yl: &[[f64; 4]; 2],
    adj_ym: &[[f64; 4]; 2],
    mono_4lane: bool,
    grad_m: &mut StripMStageF64,
) -> [[f64; 4]; 2] {
    let mut adj_yl = [[0.0_f64; 4]; 2];
    if mono_4lane {
        for col in 0..4 {
            let mut dot = 0.0;
            for row in 0..4 {
                grad_m.cols[col][row] += adj_ym[0][row] * yl[0][col];
                dot += adj_ym[0][row] * ms.cols[col][row];
            }
            adj_yl[0][col] = dot;
        }
    } else {
        let mut m_raw = [[0.0_f64; 4]; 2];
        for ch in 0..2 {
            for row in 0..4 {
                m_raw[ch][row] = ms.cols[0][row] * yl[ch][0]
                    + ms.cols[1][row] * yl[ch][1]
                    + ms.cols[2][row] * yl[ch][2]
                    + ms.cols[3][row] * yl[ch][3];
            }
        }
        let coup = ms.ms_couple.clamp(0.0, f64::from(MAX_MIX_M_MS_COUPLE));
        let c_open = ms.ms_couple >= 0.0 && ms.ms_couple <= f64::from(MAX_MIX_M_MS_COUPLE);
        let mut adj_mraw = [[0.0_f64; 4]; 2];
        let hc = 0.5 * coup;
        let omhc = 1.0 - hc;
        for l in 0..4 {
            if c_open {
                let mid = 0.5 * (m_raw[0][l] + m_raw[1][l]);
                grad_m.ms_couple +=
                    adj_ym[0][l] * (mid - m_raw[0][l]) + adj_ym[1][l] * (mid - m_raw[1][l]);
            }
            adj_mraw[0][l] = adj_ym[0][l] * omhc + adj_ym[1][l] * hc;
            adj_mraw[1][l] = adj_ym[1][l] * omhc + adj_ym[0][l] * hc;
        }
        for col in 0..4 {
            for row in 0..4 {
                grad_m.cols[col][row] +=
                    adj_mraw[0][row] * yl[0][col] + adj_mraw[1][row] * yl[1][col];
            }
            for ch in 0..2 {
                adj_yl[ch][col] = adj_mraw[ch][0] * ms.cols[col][0]
                    + adj_mraw[ch][1] * ms.cols[col][1]
                    + adj_mraw[ch][2] * ms.cols[col][2]
                    + adj_mraw[ch][3] * ms.cols[col][3];
            }
        }
    }
    adj_yl
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn backprop_ltv_lane(
    u: f64,
    s1_prev: f64,
    s2_prev: f64,
    c: &LtvCoeffsF64,
    w_g: f64,
    w_p: f64,
    w_k: f64,
    adj_lp: f64,
    adj_bp: f64,
    adj_hp: f64,
    psi: [f64; 2],
    has_env: bool,
) -> ([f64; 2], f64, f64, f64, f64, f64, f64, f64, f64) {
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
    let adj_oct = if c.oct_open {
        g_gate * c.g_eff_raw * core::f64::consts::LN_2
    } else {
        0.0
    };
    let adj_e = if has_env {
        adj_oct * w_g + if c.e_pos_open { k_gate * w_k } else { 0.0 }
    } else {
        0.0
    };
    (
        [adj_s1_prev, adj_s2_prev],
        adj_u,
        adj_e,
        adj_oct * w_p,
        adj_g_base,
        k_gate,
        if has_env { adj_oct * c.e_c } else { 0.0 },
        adj_oct * c.p_c,
        if has_env { k_gate * c.e_pos } else { 0.0 },
    )
}
