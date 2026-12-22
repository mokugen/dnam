//! Periodic Steady-State (`PSS`) `1x`-host-rate Strip-Highway basis extraction helper for
//! [`super::extract_v5_basis_matrix_1x`] (`ADR-0030`, `ref[train.pipeline.nested-varpro-schur]`).

use dnam_kernels::SONA_V5_FEATURES_PER_STRIP;

use crate::solver::eval::chunked::{ResolvedEvalPlan, tier_strip_range_by_idx};
use crate::solver::eval::d0_front_bptt::step_d0_front_forward_f64;
use crate::solver::eval::hb31::{Hb31DownStateF64, Sharp3StateF64};
use crate::solver::eval::strip_bptt::{
    StripFwdTapSink, StripHighwayInF64, StripReadoutTapsF64, step_strip_forward_prepared_f64,
};
use crate::solver::eval::t_refl_bptt::U1X_RING_CAP;
use crate::solver::eval::{SonaV5EvalConfig, SonaV5EvalState};
use crate::solver::model::SonaV5ModelF64;

use super::{SONA_V5_G_DI_COL, SonaV5BasisMatrix, strip_basis_col_offset, tier_basis_dim};

/// Extracts the exact `1x`-host-rate Strip-Highway readout basis over `N = k * N_p` frames using
/// the analytical `PSS` initial state `pss_st` and circular wrap modulo `np`.
pub(super) fn extract_v5_basis_matrix_1x_pss(
    model: &SonaV5ModelF64,
    in_l: &[f64],
    in_r: &[f64],
    cfg: &SonaV5EvalConfig,
    np: usize,
    pss_st: &SonaV5EvalState,
) -> SonaV5BasisMatrix {
    let n = in_l.len();
    let num_periods = n / np;
    let plan = ResolvedEvalPlan::build(model, cfg, &in_l[..np], &in_r[..np]);
    let active_strips = plan.active_strips;
    let dim = tier_basis_dim(cfg.tier);

    let mut d0_front = pss_st.d0_front;
    let mut hb31_up = pss_st.hb31_up;
    let mut pooled_p = pss_st.pooled_p;
    let mut strip_states = pss_st.strips[..active_strips].to_vec();

    let mut cols_l = vec![0.0_f64; dim * n];
    let mut cols_r = vec![0.0_f64; dim * n];
    let pdc_c = plan.pdc_samples.min(U1X_RING_CAP - 1);
    for t in 0..np {
        let src_t = (t + np - (pdc_c % np)) % np;
        let ul = in_l[src_t];
        let ur = if plan.single_input || plan.mono_4lane {
            ul
        } else {
            in_r[src_t]
        };
        for r in 0..num_periods {
            cols_l[SONA_V5_G_DI_COL * n + r * np + t] = ul;
            cols_r[SONA_V5_G_DI_COL * n + r * np + t] = ur;
        }
    }

    // Record raw 1-period core-rate L_2 and post-S_3 taps so binomial L_2 alignment and
    // DECIM47/SHARP3 wrap circularly modulo `np` at exact PSS (`0-ULP` parity with
    // `eval_v5_model_pss_forward`).
    let mp = np * plan.m_core;
    let mut raw_l2 = vec![vec![[[0.0_f64; 8]; 2]; mp]; active_strips];
    let mut raw_post = vec![vec![[[0.0_f64; 20]; 2]; mp]; active_strips];
    let mut taps = StripReadoutTapsF64::default();
    for t in 0..np {
        let u_in = [in_l[t], if plan.single_input { in_l[t] } else { in_r[t] }];
        let u_front = step_d0_front_forward_f64(&plan.d0_params, u_in, &mut d0_front, None);
        let u_subs = if plan.m_core == 2 {
            hb31_up.step_stereo(u_front)
        } else {
            [u_front, [0.0; 2]]
        };
        for sub in 0..plan.m_core {
            let m = t * plan.m_core + sub;
            let (p_car, sub_inj, _) = pooled_p.step_forward_sub(&plan.p_params, u_subs[sub]);
            let u_strip = [u_subs[sub][0] + sub_inj[0], u_subs[sub][1] + sub_inj[1]];
            let mut cum = [0.0_f64; 2];
            for ti in 0..=plan.max_tier_idx {
                let hwy_in = StripHighwayInF64 {
                    u_in: u_strip,
                    s_core_lt: if ti == 0 { [0.0; 2] } else { cum },
                    v_t: [0.0; 2],
                };
                let rng = tier_strip_range_by_idx(ti);
                let mut st_outs = [[0.0_f64; 2]; 4];
                for (local_k, s) in rng.clone().enumerate() {
                    let g_s = cfg.g_strip[s].clamp(0.0, 4.0);
                    st_outs[local_k] = step_strip_forward_prepared_f64(
                        &model.strips[s],
                        &plan.prepared_strips[s],
                        g_s,
                        hwy_in,
                        p_car,
                        plan.mono_4lane,
                        &mut strip_states[s],
                        None,
                        StripFwdTapSink::ReadoutTaps(&mut taps),
                    )
                    .out_lr;
                    let (l2_c, post_c) =
                        taps.readout_28_taps_with_modal_gauge(&model.strips[s].post_s3_b_modal);
                    raw_l2[s][m] = l2_c;
                    raw_post[s][m] = post_c;
                }
                let delta = match rng.len() {
                    1 => st_outs[0],
                    2 => [st_outs[0][0] + st_outs[1][0], st_outs[0][1] + st_outs[1][1]],
                    _ => [
                        (st_outs[0][0] + st_outs[1][0]) + (st_outs[2][0] + st_outs[3][0]),
                        (st_outs[0][1] + st_outs[1][1]) + (st_outs[2][1] + st_outs[3][1]),
                    ],
                };
                cum = if ti == 0 {
                    delta
                } else {
                    [cum[0] + delta[0], cum[1] + delta[1]]
                };
            }
        }
    }

    for s in 0..active_strips {
        let g_s = cfg.g_strip[s].clamp(0.0, 4.0);
        let col_base = strip_basis_col_offset(s);
        for f in 0..SONA_V5_FEATURES_PER_STRIP {
            let mut feat_subs = vec![[0.0_f64; 2]; mp];
            if f < 8 {
                for m in 0..mp {
                    let m1 = (m + mp - 1) % mp;
                    let m2 = (m + mp - 2) % mp;
                    let l2_l = 0.25
                        * ((raw_l2[s][m][0][f] + raw_l2[s][m2][0][f]) + 2.0 * raw_l2[s][m1][0][f]);
                    let l2_r = if plan.mono_4lane {
                        l2_l
                    } else {
                        0.25 * ((raw_l2[s][m][1][f] + raw_l2[s][m2][1][f])
                            + 2.0 * raw_l2[s][m1][1][f])
                    };
                    feat_subs[m] = [g_s * l2_l, g_s * l2_r];
                }
            } else {
                let pf = f - 8;
                for m in 0..mp {
                    let pl = raw_post[s][m][0][pf];
                    let pr = if plan.mono_4lane {
                        pl
                    } else {
                        raw_post[s][m][1][pf]
                    };
                    feat_subs[m] = [g_s * pl, g_s * pr];
                }
            }
            let col = col_base + f;
            if plan.m_core == 2 {
                let mut dn = Hb31DownStateF64::default();
                for k in 0..dnam_kernels::DECIM47_HIST_LEN {
                    let src_t = (np - 1 - (k % np)) % np;
                    dn.even_hist[k] = feat_subs[2 * src_t];
                    dn.odd_delay[k] = feat_subs[2 * src_t + 1];
                }
                for t in 0..np {
                    let val = dn.step_stereo_with_table(
                        feat_subs[2 * t],
                        feat_subs[2 * t + 1],
                        plan.decim47_table,
                    );
                    for r in 0..num_periods {
                        cols_l[col * n + r * np + t] = val[0];
                        cols_r[col * n + r * np + t] = val[1];
                    }
                }
            } else {
                let mut sh = Sharp3StateF64::default();
                sh.hist[0] = feat_subs[np - 1];
                sh.hist[1] = feat_subs[(np + np - 2) % np];
                for t in 0..np {
                    let val = sh.step_stereo(feat_subs[t], plan.sharp3_table);
                    for r in 0..num_periods {
                        cols_l[col * n + r * np + t] = val[0];
                        cols_r[col * n + r * np + t] = val[1];
                    }
                }
            }
        }
    }

    SonaV5BasisMatrix {
        dim,
        num_frames: n,
        tier: cfg.tier,
        mono_4lane: plan.mono_4lane,
        pss_period_frames: Some(np),
        cols_l,
        cols_r,
    }
}
