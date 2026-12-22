//! Exact reverse-mode BPTT step for one homogeneous `[L -> M -> D -> S] x 4 + [L_4 -> M_4 -> L_5]`
//! Strip-Highway strip (`28`-feature readout, 3-source `(u_in, s_core_<t, v_T)` M/S ingress,
//! `StereoVec8` 8-lane stereo + `1 -> 1` 4-lane mono fast path, and binomial `L_2` readout delay;
//! `ADR-0030`, `ref[arch.operators.differentiability]`).

use dnam_kernels::{
    DYN_D_SAFETY_RAIL, MAX_ALG_R, MAX_DYN_D_CARRIER, MAX_MIX_M_MS_COUPLE, MAX_SHAPE_S_HYST_ETA,
    MAX_SHAPE_S_HYST_RHO, SHAPE_S_SAFETY_RAIL, SONA_V5_CELLS_PER_STRIP, SONA_V5_FEATURES_PER_STRIP,
    SONA_V5_L4_READOUT_OFFSET, SONA_V5_L5_READOUT_OFFSET,
};

use crate::solver::model::{SonaV5StripF64, StripMStageF64};

use super::cell_math::{
    LtvCoeffsF64, VcaDerivsF64, eval_alg_adaa1_f64_val_and_derivs,
    eval_c2_wf_odd_f64_val_and_derivs, eval_c2_wf_odd_f64_val_only, eval_vca_f64,
    soft_rect_quartic_f64,
};
use super::prepared::{PreparedStripF64, eval_ltv_coeffs_prepared_f64};
use super::simd_f64x4::SimdF64x4;
use super::{SonaV5StripGradsF64, StripRevStepOutF64, StripStateF64, StripStepTapeF64};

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
    let prep = PreparedStripF64::new(strip, f_s_core_hz);
    step_strip_reverse_prepared_with_s3_adj_f64(
        strip,
        &prep,
        g_strip,
        tape,
        adj_out_lr,
        adj_s3_inject,
        mono_4lane,
        adj_state,
        grads,
    )
}

/// Hoisted exact reverse-mode strip step consuming precomputed [`PreparedStripF64`] tables
/// (`0-ULP` bit-identical to [`step_strip_reverse_with_s3_adj_f64`]).
#[allow(clippy::too_many_arguments)]
pub(crate) fn step_strip_reverse_prepared_with_s3_adj_f64(
    strip: &SonaV5StripF64,
    prep: &PreparedStripF64,
    g_strip: f64,
    tape: &StripStepTapeF64,
    adj_out_lr: [f64; 2],
    adj_s3_inject: Option<[[f64; 4]; 2]>,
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

    let mut adj_taps = [[0.0_f64; SONA_V5_FEATURES_PER_STRIP]; 2];
    for ch in 0..num_ch {
        let ar2 = adj_l2_ro_curr[ch];
        let ar4 = adj_l4_ro[ch];
        let ar5 = adj_l5_ro[ch];
        for l in 0..4 {
            grads.w_ro_lr[ch][l] += ar2 * tape.l_lp[2][ch][l] * prep.w_ro_scale[ch][l];
            grads.w_ro_lr[ch][4 + l] += ar2 * tape.l_bp[2][ch][l] * prep.w_ro_scale[ch][4 + l];
            adj_taps[ch][l] = ar2 * prep.w_ro_eff[ch][l];
            adj_taps[ch][4 + l] = ar2 * prep.w_ro_eff[ch][4 + l];

            let o4 = SONA_V5_L4_READOUT_OFFSET;
            grads.w_ro_lr[ch][o4 + l] += ar4 * tape.l_lp[4][ch][l] * prep.w_ro_scale[ch][o4 + l];
            grads.w_ro_lr[ch][o4 + 4 + l] +=
                ar4 * tape.l_bp[4][ch][l] * prep.w_ro_scale[ch][o4 + 4 + l];
            adj_taps[ch][o4 + l] = ar4 * prep.w_ro_eff[ch][o4 + l];
            adj_taps[ch][o4 + 4 + l] = ar4 * prep.w_ro_eff[ch][o4 + 4 + l];

            let o5 = SONA_V5_L5_READOUT_OFFSET;
            grads.w_ro_lr[ch][o5 + l] += ar5 * tape.l_lp[5][ch][l] * prep.w_ro_scale[ch][o5 + l];
            grads.w_ro_lr[ch][o5 + 4 + l] +=
                ar5 * tape.l_bp[5][ch][l] * prep.w_ro_scale[ch][o5 + 4 + l];
            grads.w_ro_lr[ch][o5 + 8 + l] +=
                ar5 * tape.l5_hp[ch][l] * prep.w_ro_scale[ch][o5 + 8 + l];
            adj_taps[ch][o5 + l] = ar5 * prep.w_ro_eff[ch][o5 + l];
            adj_taps[ch][o5 + 4 + l] = ar5 * prep.w_ro_eff[ch][o5 + 4 + l];
            adj_taps[ch][o5 + 8 + l] = ar5 * prep.w_ro_eff[ch][o5 + 8 + l];
        }
    }

    step_strip_reverse_from_tap_adjs_f64(
        &StripRevTapCtx {
            strip,
            prep,
            tape,
            mono_4lane,
        },
        &adj_taps,
        adj_s3_inject,
        adj_state,
        grads,
    )
}

/// Borrowed static strip and forward-tape context for [`step_strip_reverse_from_tap_adjs_f64`].
pub(crate) struct StripRevTapCtx<'a> {
    pub(crate) strip: &'a SonaV5StripF64,
    pub(crate) prep: &'a PreparedStripF64,
    pub(crate) tape: &'a StripStepTapeF64,
    pub(crate) mono_4lane: bool,
}

/// Exact reverse-mode strip step driven directly by pre-accumulated 28-tap readout adjoints
/// `adj_taps[ch][0..28]` (`0..8` `L_2`, `8..16` `L_4`, `16..28` `L_5`), enabling single-pass
/// `K`-stem Multi-RHS BPTT (`4x` faster, mathematically identical to summing `K` reverse passes).
pub(crate) fn step_strip_reverse_from_tap_adjs_f64(
    ctx: &StripRevTapCtx<'_>,
    adj_taps: &[[f64; SONA_V5_FEATURES_PER_STRIP]; 2],
    adj_s3_inject: Option<[[f64; 4]; 2]>,
    adj_state: &mut StripStateF64,
    grads: &mut SonaV5StripGradsF64,
) -> StripRevStepOutF64 {
    let strip = ctx.strip;
    let prep = ctx.prep;
    let tape = ctx.tape;
    let mono_4lane = ctx.mono_4lane;
    let num_ch = if mono_4lane { 1 } else { 2 };

    // 1. Reverse terminal L_5 (features 16..28: LP_5, BP_5, HP_5; modulated by e_3).
    let mut adj_p_car = [[0.0_f64; 4]; 2];
    let mut adj_u_l5 = [[0.0_f64; 4]; 2];
    let mut adj_e_prev = [[0.0_f64; 4]; 2];
    let pl5 = &prep.l[5];
    for l in 0..4 {
        let dg_dlog2 = pl5.dg_dlog2[l];
        let w_g = pl5.w_g[l];
        let w_p = pl5.w_p[l];
        let w_k = pl5.w_k[l];
        for ch in 0..num_ch {
            let alp = adj_taps[ch][SONA_V5_L5_READOUT_OFFSET + l];
            let abp = adj_taps[ch][SONA_V5_L5_READOUT_OFFSET + 4 + l];
            let ahp = adj_taps[ch][SONA_V5_L5_READOUT_OFFSET + 8 + l];

            let cc =
                eval_ltv_coeffs_prepared_f64(pl5, l, tape.l_e_prev[5][ch][l], tape.p_car[ch][l]);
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
    let pl4 = &prep.l[4];
    for l in 0..4 {
        let dg_dlog2 = pl4.dg_dlog2[l];
        let w_g = pl4.w_g[l];
        let w_p = pl4.w_p[l];
        let w_k = pl4.w_k[l];
        for ch in 0..num_ch {
            let ay = adj_y_l4[ch][l];
            grads.stages_l[4].c_u[l] += ay * tape.l_in[4][ch][l];
            grads.stages_l[4].c_lp[l] += ay * tape.l_lp[4][ch][l];
            grads.stages_l[4].c_bp[l] += ay * tape.l_bp[4][ch][l];

            let alp = ay * l4.c_lp[l] + adj_taps[ch][SONA_V5_L4_READOUT_OFFSET + l];
            let abp = ay * l4.c_bp[l] + adj_taps[ch][SONA_V5_L4_READOUT_OFFSET + 4 + l];

            let cc =
                eval_ltv_coeffs_prepared_f64(pl4, l, tape.l_e_prev[4][ch][l], tape.p_car[ch][l]);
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
    let max_rho = f64::from(MAX_SHAPE_S_HYST_RHO);
    let max_eta = f64::from(MAX_SHAPE_S_HYST_ETA);
    let alpha_demag = prep.alpha_demag;
    let d_rail_v = SimdF64x4::splat(d_rail);

    for c in (0..SONA_V5_CELLS_PER_STRIP).rev() {
        let ds = &strip.stages_d[c];
        let ss = &strip.stages_s[c];
        let pds = &prep.ds[c];
        let mut adj_ym = [[0.0_f64; 4]; 2];
        let ul_v = SimdF64x4::from_array(tape.y_m[c][0]).clamp(-d_rail_v, d_rail_v);
        let ur_v = if mono_4lane {
            SimdF64x4::ZERO
        } else {
            SimdF64x4::from_array(tape.y_m[c][1]).clamp(-d_rail_v, d_rail_v)
        };
        let (rl_v, drl_v) = ul_v.smooth_full_wave();
        let (rr_v, drr_v) = if mono_4lane {
            (SimdF64x4::ZERO, SimdF64x4::ZERO)
        } else {
            ur_v.smooth_full_wave()
        };
        let r_mid_v = (rl_v + rr_v).scale(0.5);
        let link_v = SimdF64x4::from_array(pds.link);
        let (r_link_l_v, r_link_r_v) = if mono_4lane {
            (rl_v, SimdF64x4::ZERO)
        } else {
            (
                (r_mid_v - rl_v).mul_add(link_v, rl_v),
                (r_mid_v - rr_v).mul_add(link_v, rr_v),
            )
        };

        for l in 0..4 {
            let poles = pds.poles[l];
            let beta_s = pds.beta_s[l];
            let beta_r = pds.beta_r[l];
            let link = pds.link[l];
            let wp = pds.wp[l];
            let b_dyn = pds.b_dyn[l];
            let drv = pds.drv[l];
            let g_ev = pds.g_ev[l];
            let wf_m = pds.wf_m[l];
            let lin_m = pds.lin_m[l];
            let hyst_active = pds.hyst_active[l];
            let hyst_rho = pds.hyst_rho[l];
            let hyst_eta = pds.hyst_eta[l];

            let ul_c = ul_v.0[l];
            let ur_c = ur_v.0[l];
            let rl = rl_v.0[l];
            let rr = rr_v.0[l];
            let drl_du = drl_v.0[l];
            let drr_du = drr_v.0[l];
            let r_mid = r_mid_v.0[l];
            let r_link = [r_link_l_v.0[l], r_link_r_v.0[l]];
            let u_ch = [ul_c, ur_c];
            let mut lam = [0.0_f64; 2];
            let mut phi_e = [0.0_f64; 2];
            let mut dphi_e = [0.0_f64; 2];
            let mut adj_u_dir = [0.0_f64; 2];

            for ch in 0..num_ch {
                let adj_ys = adj_x[ch][l];
                let dv = tape.d_out[c][ch][l];
                let dc = dv.clamp(-s_rail, s_rail);
                let r_raw = (dc * drv).clamp(-r_lim, r_lim);
                let (p_prev, p_new, r_eff_raw, rc) = if hyst_active {
                    let pp = tape.s_play_prev[c][ch][l];
                    let pn = tape.s_play_cur[c][ch][l];
                    let re = r_raw + hyst_eta * (pn - r_raw);
                    (pp, pn, re, re.clamp(-r_lim, r_lim))
                } else {
                    (0.0, 0.0, r_raw, r_raw)
                };
                let rp = tape.s_r_prev[c][ch][l];
                let dp = tape.s_d_prev[c][ch][l];
                let adj_nl = adj_ys * (1.0 - lin_m);
                let (ao, ae, dao_p, dao_n, dae_p, dae_n) =
                    eval_alg_adaa1_f64_val_and_derivs(rp, rc);
                let (wo, dwo_p, dwo_n) = if wf_m > 0.0 {
                    eval_c2_wf_odd_f64_val_and_derivs(rp, rc)
                } else if adj_nl != 0.0 {
                    (eval_c2_wf_odd_f64_val_only(rp, rc), 0.0, 0.0)
                } else {
                    (0.0, 0.0, 0.0)
                };
                let odd_wf = (1.0 - wf_m) * ao + wf_m * wo;
                let nonlin = odd_wf + g_ev * ae;
                let d_al = 0.5 * (dc + dp);

                grads.stages_s[c].lin_mix[l] += adj_ys * (d_al - nonlin);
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

                let adj_r_tot = if hyst_active {
                    let adj_re = if r_eff_raw.abs() < r_lim {
                        adj_rc_tot
                    } else {
                        0.0
                    };
                    if ss.hyst_eta[l] < max_eta {
                        grads.stages_s[c].hyst_eta[l] += adj_re * (p_new - r_raw);
                    }
                    let adj_p_tot = adj_re * hyst_eta + adj_state.s_play_prev[c][ch][l];
                    let adj_r_dir = adj_re * (1.0 - hyst_eta);
                    let diff = r_raw - alpha_demag * p_prev;
                    if diff.abs() < hyst_rho {
                        adj_state.s_play_prev[c][ch][l] = alpha_demag * adj_p_tot;
                        adj_r_dir
                    } else {
                        adj_state.s_play_prev[c][ch][l] = 0.0;
                        if ss.hyst_rho[l] < max_rho {
                            grads.stages_s[c].hyst_rho[l] +=
                                if diff > 0.0 { -adj_p_tot } else { adj_p_tot };
                        }
                        adj_r_dir + adj_p_tot
                    }
                } else {
                    adj_state.s_play_prev[c][ch][l] = 0.0;
                    adj_rc_tot
                };

                let adj_r_raw = if (dc * drv).abs() < r_lim {
                    adj_r_tot
                } else {
                    0.0
                };
                let adj_dc = adj_dc_tot + adj_r_raw * drv;
                grads.stages_s[c].drive[l] += adj_r_raw * dc;
                let adj_dv = if dv.abs() < s_rail { adj_dc } else { 0.0 };

                let e_val = tape.d_e_cur[c][ch][l];
                let p_c = tape.p_car[ch][l]
                    .clamp(-f64::from(MAX_DYN_D_CARRIER), f64::from(MAX_DYN_D_CARRIER));
                let am = 1.0 + wp * p_c;
                let adj_g = adj_dv * am * u_ch[ch];
                let vca = if pds.vca_is_const[l] && adj_g == 0.0 {
                    VcaDerivsF64 {
                        g: pds.vca_const_g[l],
                        dg_de: 0.0,
                        dg_dtheta: 0.0,
                        dg_dcknee: 0.0,
                        dg_dlscale: 0.0,
                        dg_dslope: 0.0,
                        dg_dbmakeup: 0.0,
                    }
                } else {
                    eval_vca_f64(
                        e_val,
                        ds.vca_theta_lin[l],
                        ds.vca_c_knee[l],
                        ds.vca_l_scale[l],
                        ds.vca_slope[l],
                        ds.vca_b_makeup[l],
                    )
                };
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

                let drive_c = beta_s * u_ch[ch] + beta_r * r_link[ch];
                let (ph, dph) = if poles.delta_alpha > 0.0 {
                    soft_rect_quartic_f64(drive_c - tape.d_e_prev[c][ch][l])
                } else {
                    (0.0, 0.0)
                };
                phi_e[ch] = ph;
                dphi_e[ch] = dph;

                let adj_e_tot = adj_e_prev[ch][l]
                    + adj_dv * b_dyn
                    + adj_g * vca.dg_de
                    + adj_state.d_env[c][ch][l];
                lam[ch] = adj_e_tot;
                adj_state.d_env[c][ch][l] = (poles.alpha - poles.delta_alpha * dph) * adj_e_tot;
            }

            let one_m_a = 1.0 - poles.alpha;
            let drive_l = beta_s * ul_c + beta_r * r_link[0];
            let adj_dl = lam[0] * (one_m_a + poles.delta_alpha * dphi_e[0]);
            let (d_alpha_tot, d_delta_tot) = if mono_4lane {
                adj_ym[0][l] = adj_u_dir[0] + adj_dl * beta_s + (adj_dl * beta_r) * drl_du;
                grads.stages_d[c].beta_signed[l] += adj_dl * ul_c;
                grads.stages_d[c].beta_rect[l] += adj_dl * r_link[0];
                (
                    lam[0] * (tape.d_e_prev[c][0][l] - drive_l),
                    lam[0] * phi_e[0],
                )
            } else {
                let drive_r = beta_s * ur_c + beta_r * r_link[1];
                let adj_dr = lam[1] * (one_m_a + poles.delta_alpha * dphi_e[1]);
                let arl = adj_dl * beta_r;
                let arr = adj_dr * beta_r;
                let hl = 0.5 * link;
                let dlk = 1.0 - hl;
                adj_ym[0][l] = adj_u_dir[0] + adj_dl * beta_s + (dlk * arl + hl * arr) * drl_du;
                adj_ym[1][l] = adj_u_dir[1] + adj_dr * beta_s + (hl * arl + dlk * arr) * drr_du;
                grads.stages_d[c].beta_signed[l] += adj_dl * ul_c + adj_dr * ur_c;
                grads.stages_d[c].beta_rect[l] += adj_dl * r_link[0] + adj_dr * r_link[1];
                grads.stages_d[c].stereo_link[l] += arl * (r_mid - rl) + arr * (r_mid - rr);
                (
                    lam[0] * (tape.d_e_prev[c][0][l] - drive_l)
                        + lam[1] * (tape.d_e_prev[c][1][l] - drive_r),
                    lam[0] * phi_e[0] + lam[1] * phi_e[1],
                )
            };
            grads.stages_d[c].tau_rel_inv_hz[l] +=
                d_alpha_tot * poles.d_alpha_dtrel + d_delta_tot * poles.d_delta_dtrel;
            grads.stages_d[c].tau_atk_inv_hz[l] +=
                d_alpha_tot * poles.d_alpha_dtatk + d_delta_tot * poles.d_delta_dtatk;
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
        let plc = &prep.l[c];
        let mut next_adj_x = [[0.0_f64; 4]; 2];
        let mut next_adj_e = [[0.0_f64; 4]; 2];
        for l in 0..4 {
            let dg_dlog2 = plc.dg_dlog2[l];
            let w_g = plc.w_g[l];
            let w_p = plc.w_p[l];
            let w_k = plc.w_k[l];
            for ch in 0..num_ch {
                let ay = adj_yl[ch][l];
                grads.stages_l[c].c_u[l] += ay * tape.l_in[c][ch][l];
                grads.stages_l[c].c_lp[l] += ay * tape.l_lp[c][ch][l];
                grads.stages_l[c].c_bp[l] += ay * tape.l_bp[c][ch][l];
                let mut alp = ay * ls.c_lp[l];
                let mut abp = ay * ls.c_bp[l];
                if c == 2 {
                    alp += adj_taps[ch][l];
                    abp += adj_taps[ch][4 + l];
                }
                let cc = eval_ltv_coeffs_prepared_f64(
                    plc,
                    l,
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

    // 5. Reverse 3-source Strip-Highway M/S entry projection via SimdF64x4.
    let (adj_u_in, adj_s_core_lt, adj_v_t) = if mono_4lane {
        let ax = SimdF64x4::from_array(adj_x[0]);
        grads.w_in_mid =
            (SimdF64x4::from_array(grads.w_in_mid) + ax.scale(tape.hwy_in.u_in[0])).to_array();
        grads.w_hwy_mid = (SimdF64x4::from_array(grads.w_hwy_mid)
            + ax.scale(tape.hwy_in.s_core_lt[0]))
        .to_array();
        grads.w_vt_mid =
            (SimdF64x4::from_array(grads.w_vt_mid) + ax.scale(tape.hwy_in.v_t[0])).to_array();
        (
            [ax.dot(SimdF64x4::from_array(strip.w_in_mid)), 0.0],
            [ax.dot(SimdF64x4::from_array(strip.w_hwy_mid)), 0.0],
            [ax.dot(SimdF64x4::from_array(strip.w_vt_mid)), 0.0],
        )
    } else {
        let u_mid = 0.5 * (tape.hwy_in.u_in[0] + tape.hwy_in.u_in[1]);
        let u_side = 0.5 * (tape.hwy_in.u_in[0] - tape.hwy_in.u_in[1]);
        let h_mid = 0.5 * (tape.hwy_in.s_core_lt[0] + tape.hwy_in.s_core_lt[1]);
        let h_side = 0.5 * (tape.hwy_in.s_core_lt[0] - tape.hwy_in.s_core_lt[1]);
        let v_mid = 0.5 * (tape.hwy_in.v_t[0] + tape.hwy_in.v_t[1]);
        let v_side = 0.5 * (tape.hwy_in.v_t[0] - tape.hwy_in.v_t[1]);
        let ax_l = SimdF64x4::from_array(adj_x[0]);
        let ax_r = SimdF64x4::from_array(adj_x[1]);
        let sum_x = ax_l + ax_r;
        let dif_x = ax_l - ax_r;
        grads.w_in_mid = (SimdF64x4::from_array(grads.w_in_mid) + sum_x.scale(u_mid)).to_array();
        grads.w_in_side = (SimdF64x4::from_array(grads.w_in_side) + dif_x.scale(u_side)).to_array();
        grads.w_hwy_mid = (SimdF64x4::from_array(grads.w_hwy_mid) + sum_x.scale(h_mid)).to_array();
        grads.w_hwy_side =
            (SimdF64x4::from_array(grads.w_hwy_side) + dif_x.scale(h_side)).to_array();
        grads.w_vt_mid = (SimdF64x4::from_array(grads.w_vt_mid) + sum_x.scale(v_mid)).to_array();
        grads.w_vt_side = (SimdF64x4::from_array(grads.w_vt_side) + dif_x.scale(v_side)).to_array();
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

    StripRevStepOutF64 {
        adj_u_in,
        adj_s_core_lt,
        adj_v_t,
        adj_p_car,
    }
}

#[inline]
pub(in crate::solver::eval) fn backprop_mix_m_f64(
    ms: &StripMStageF64,
    yl: &[[f64; 4]; 2],
    adj_ym: &[[f64; 4]; 2],
    mono_4lane: bool,
    grad_m: &mut StripMStageF64,
) -> [[f64; 4]; 2] {
    if mono_4lane {
        let a0 = SimdF64x4::from_array(adj_ym[0]);
        for col in 0..4 {
            grad_m.cols[col] =
                (SimdF64x4::from_array(grad_m.cols[col]) + a0.scale(yl[0][col])).to_array();
        }
        return [
            SimdF64x4::matvec4_transpose(&ms.cols, a0).to_array(),
            [0.0; 4],
        ];
    }
    let m_raw_l = SimdF64x4::matvec4(&ms.cols, SimdF64x4::from_array(yl[0]));
    let m_raw_r = SimdF64x4::matvec4(&ms.cols, SimdF64x4::from_array(yl[1]));
    let a_l = SimdF64x4::from_array(adj_ym[0]);
    let a_r = SimdF64x4::from_array(adj_ym[1]);
    let coup = ms.ms_couple.clamp(0.0, f64::from(MAX_MIX_M_MS_COUPLE));
    if ms.ms_couple >= 0.0 && ms.ms_couple <= f64::from(MAX_MIX_M_MS_COUPLE) {
        let mid = (m_raw_l + m_raw_r).scale(0.5);
        grad_m.ms_couple += a_l.dot(mid - m_raw_l) + a_r.dot(mid - m_raw_r);
    }
    let hc = 0.5 * coup;
    let omhc = 1.0 - hc;
    let am_l = a_l.scale(omhc) + a_r.scale(hc);
    let am_r = a_r.scale(omhc) + a_l.scale(hc);
    for col in 0..4 {
        grad_m.cols[col] = (SimdF64x4::from_array(grad_m.cols[col])
            + am_l.scale(yl[0][col])
            + am_r.scale(yl[1][col]))
        .to_array();
    }
    [
        SimdF64x4::matvec4_transpose(&ms.cols, am_l).to_array(),
        SimdF64x4::matvec4_transpose(&ms.cols, am_r).to_array(),
    ]
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(in crate::solver::eval) fn backprop_ltv_lane(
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
