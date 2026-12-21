//! Exact `2 x 2` monodromy Implicit-Function-Theorem (`IFT`) wrap-around BPTT helper for one
//! strip `L_0..L_5` LTV `TPT-SVF` stage (`ADR-0030`, `ref[train.pipeline.backbone-trajectory-opt]`).

use dnam_kernels::{
    MAX_LTV_OCT_WEIGHT, MAX_LTV_TPT_K_BASE, MAX_LTV_TPT_W_K, SONA_V5_L4_READOUT_OFFSET,
    SONA_V5_L5_READOUT_OFFSET,
};

use crate::solver::model::SonaV5StripF64;

use super::super::super::strip_bptt::cell_math::eval_ltv_coeffs_f64;
use super::super::super::strip_bptt::{
    SonaV5StripGradsF64, backprop_ltv_lane, effective_w_ro_and_scale, prewarp_g_and_dlog2,
};
use super::super::solve_linear_2x2_ift_wrap;
use super::StripPssTape;

#[allow(clippy::too_many_arguments)]
pub(super) fn reverse_l_stage_pss(
    strip: &SonaV5StripF64,
    stage: usize,
    pss_tape: &StripPssTape,
    adj_yl: Option<&[[[f64; 4]; 2]]>,
    adj_ro: Option<&[[f64; 2]]>,
    f_s_core_hz: f64,
    num_ch: usize,
    grads: &mut SonaV5StripGradsF64,
    adj_u_out: &mut [[[f64; 4]; 2]],
    adj_e_prev: &mut [[[f64; 4]; 2]],
    adj_p_car: &mut [[[f64; 4]; 2]],
) {
    let mp = pss_tape.tapes.len();
    let ls = &strip.stages_l[stage];
    let has_env = stage > 0;
    let is_l5 = stage == 5;
    let ro_offset = match stage {
        2 => Some(0_usize),
        4 => Some(SONA_V5_L4_READOUT_OFFSET),
        5 => Some(SONA_V5_L5_READOUT_OFFSET),
        _ => None,
    };

    let mut alp_buf = vec![0.0_f64; mp];
    let mut abp_buf = vec![0.0_f64; mp];
    let mut ahp_buf = vec![0.0_f64; mp];

    for l in 0..4 {
        let (g_base, dg_dlog2) = prewarp_g_and_dlog2(ls.log2_fc_hz[l], f_s_core_hz);
        let k_base = ls.k[l].clamp(0.01, f64::from(MAX_LTV_TPT_K_BASE));
        let w_g = if has_env {
            ls.env_w_g[l].clamp(
                -f64::from(MAX_LTV_OCT_WEIGHT),
                f64::from(MAX_LTV_OCT_WEIGHT),
            )
        } else {
            0.0
        };
        let w_p = ls.p_w_g[l].clamp(
            -f64::from(MAX_LTV_OCT_WEIGHT),
            f64::from(MAX_LTV_OCT_WEIGHT),
        );
        let w_k = if has_env {
            ls.env_w_k[l].clamp(0.0, f64::from(MAX_LTV_TPT_W_K))
        } else {
            0.0
        };
        let is_lti = w_g == 0.0 && w_p == 0.0 && w_k == 0.0;
        let cc_lti = eval_ltv_coeffs_f64(g_base, k_base, 0.0, 0.0, 0.0, 0.0, 0.0);

        for ch in 0..num_ch {
            let (wl, dwl, wb, dwb, wh, dwh) = if let Some(off) = ro_offset {
                let (w0, d0) = effective_w_ro_and_scale(strip, ch, off + l);
                let (w1, d1) = effective_w_ro_and_scale(strip, ch, off + 4 + l);
                let (w2, d2) = if is_l5 {
                    effective_w_ro_and_scale(strip, ch, off + 8 + l)
                } else {
                    (0.0, 0.0)
                };
                (w0, d0, w1, d1, w2, d2)
            } else {
                (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
            };

            for m in 0..mp {
                let t = &pss_tape.tapes[m];
                let mut alp = 0.0_f64;
                let mut abp = 0.0_f64;
                let mut ahp = 0.0_f64;
                if let Some(ay_slice) = adj_yl {
                    let ay = ay_slice[m][ch][l];
                    grads.stages_l[stage].c_u[l] += ay * t.l_in[stage][ch][l];
                    grads.stages_l[stage].c_lp[l] += ay * t.l_lp[stage][ch][l];
                    grads.stages_l[stage].c_bp[l] += ay * t.l_bp[stage][ch][l];
                    alp += ay * ls.c_lp[l];
                    abp += ay * ls.c_bp[l];
                }
                if let (Some(off), Some(ar_slice)) = (ro_offset, adj_ro) {
                    let ar = ar_slice[m][ch];
                    grads.w_ro_lr[ch][off + l] += ar * t.l_lp[stage][ch][l] * dwl;
                    grads.w_ro_lr[ch][off + 4 + l] += ar * t.l_bp[stage][ch][l] * dwb;
                    alp += ar * wl;
                    abp += ar * wb;
                    if is_l5 {
                        grads.w_ro_lr[ch][off + 8 + l] += ar * t.l5_hp[ch][l] * dwh;
                        ahp += ar * wh;
                    }
                }
                alp_buf[m] = alp;
                abp_buf[m] = abp;
                ahp_buf[m] = ahp;
            }

            // Pass 1: find initial state adjoint psi[0] from zero terminal state adjoint.
            let mut psi_0 = [0.0_f64; 2];
            for m in (0..mp).rev() {
                let t = &pss_tape.tapes[m];
                let cc = if is_lti {
                    cc_lti
                } else {
                    eval_ltv_coeffs_f64(
                        g_base,
                        k_base,
                        w_g,
                        w_p,
                        w_k,
                        t.l_e_prev[stage][ch][l],
                        t.p_car[ch][l],
                    )
                };
                let adj_v1 = abp_buf[m] - cc.k * ahp_buf[m] + 2.0 * psi_0[0];
                let adj_v2 = alp_buf[m] - ahp_buf[m] + 2.0 * psi_0[1];
                let adj_v3 = cc.a2 * adj_v1 + cc.a3 * adj_v2;
                psi_0 = [
                    cc.a1 * adj_v1 + cc.a2 * adj_v2 - psi_0[0],
                    adj_v2 - adj_v3 - psi_0[1],
                ];
            }
            let mut psi = solve_linear_2x2_ift_wrap(pss_tape.l_monodromy[stage][ch][l], psi_0);

            // Pass 2: exact IFT wrap-around pullback initialized at psi = (I - M^T)^{-1} psi[0].
            for m in (0..mp).rev() {
                let t = &pss_tape.tapes[m];
                let cc = if is_lti {
                    cc_lti
                } else {
                    eval_ltv_coeffs_f64(
                        g_base,
                        k_base,
                        w_g,
                        w_p,
                        w_k,
                        t.l_e_prev[stage][ch][l],
                        t.p_car[ch][l],
                    )
                };
                let (ns, au, ae, ap, agb, akb, awg, awp, awk) = backprop_ltv_lane(
                    t.l_in[stage][ch][l],
                    t.l_s1_prev[stage][ch][l],
                    t.l_s2_prev[stage][ch][l],
                    &cc,
                    w_g,
                    w_p,
                    w_k,
                    alp_buf[m],
                    abp_buf[m],
                    ahp_buf[m],
                    psi,
                    has_env,
                );
                psi = ns;
                let ay_cu = adj_yl.map_or(0.0, |ay| ay[m][ch][l] * ls.c_u[l]);
                adj_u_out[m][ch][l] = ay_cu + au;
                adj_e_prev[m][ch][l] += ae;
                adj_p_car[m][ch][l] += ap;
                grads.stages_l[stage].log2_fc_hz[l] += agb * dg_dlog2;
                grads.stages_l[stage].k[l] += akb;
                if has_env {
                    grads.stages_l[stage].env_w_g[l] += awg;
                    grads.stages_l[stage].env_w_k[l] += awk;
                }
                grads.stages_l[stage].p_w_g[l] += awp;
            }
        }
    }
}
