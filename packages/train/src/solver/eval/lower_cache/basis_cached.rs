//! Cached `1x` Strip-Highway `28`-feature basis extraction for incremental tiers (`ADR-0030`,
//! `ref[train.pipeline.isomorphism-parity]`, `ref[train.pipeline.nested-varpro-schur]`).

use dnam_kernels::SONA_V5_FEATURES_PER_STRIP;

use crate::error::TrainError;
use crate::solver::model::SonaV5ModelF64;
use crate::solver::pooled::op_t_quad::bank::step_op_t_bank_highway_frame_fwd;
use crate::solver::pooled::op_t_quad::forward::{OpTQuadStepState, OpTTopRead};
use crate::solver::varpro::{
    SonaV5BasisMatrix, extract_v5_basis_matrix_1x, strip_basis_col_offset, tier_basis_dim,
};

use super::super::SonaV5EvalConfig;
use super::super::chunked::{ResolvedEvalPlan, tier_strip_range_by_idx};
use super::super::hb31::{Hb31DownStateF64, Hb31UpStateF64, Sharp3StateF64};
use super::super::strip_bptt::{
    StripFwdTapSink, StripHighwayInF64, StripReadoutTapsF64, StripStateF64,
    step_strip_forward_prepared_f64,
};
use super::LowerTierStripCache;

/// Extracts exact `1x`-host-rate `[58, 114, 226]` readout basis columns `Phi` for incremental tier
/// `t >= 1` by copying frozen lower-tier columns `0..lower_basis_dim` directly from `cache` and
/// evaluating ONLY the newly unlocked strips `tier_new_strip_range(t)` (`0-ULP` bit-identical to
/// [`extract_v5_basis_matrix_1x`]).
pub fn extract_v5_basis_matrix_1x_cached(
    model: &SonaV5ModelF64,
    in_l: &[f64],
    in_r: &[f64],
    cfg: &SonaV5EvalConfig,
    cache_opt: Option<&LowerTierStripCache>,
) -> Result<SonaV5BasisMatrix, TrainError> {
    let n = in_l.len().min(in_r.len());
    if n == 0 {
        return Err(TrainError::InvalidDimensions {
            context: "extract_v5_basis_matrix_1x_cached",
            expected: 1,
            actual: 0,
        });
    }
    let Some(cache) = cache_opt else {
        return extract_v5_basis_matrix_1x(model, in_l, in_r, cfg);
    };
    let plan = ResolvedEvalPlan::build(model, cfg, &in_l[..n], &in_r[..n]);
    if !cache.is_compatible(model, &plan, cfg, n) {
        return extract_v5_basis_matrix_1x(model, in_l, in_r, cfg);
    }

    let dim = tier_basis_dim(cfg.tier);
    let ti = plan.max_tier_idx;
    let rng = tier_strip_range_by_idx(ti);
    let new_count = rng.len();

    let mut cols_l = vec![0.0_f64; dim * n];
    let mut cols_r = vec![0.0_f64; dim * n];
    for c in 0..cache.lower_basis_dim {
        cols_l[c * n..(c + 1) * n]
            .copy_from_slice(&cache.phi_lt_cols_l[c * cache.num_frames..c * cache.num_frames + n]);
        if plan.mono_4lane {
            cols_r[c * n..(c + 1) * n].copy_from_slice(&cols_l[c * n..(c + 1) * n]);
        } else {
            cols_r[c * n..(c + 1) * n].copy_from_slice(
                &cache.phi_lt_cols_r[c * cache.num_frames..c * cache.num_frames + n],
            );
        }
    }

    let mut vt_up_t = Hb31UpStateF64::default();
    let mut strip_states = [StripStateF64::default(); 4];
    let mut l2_delay = [[[[0.0_f64; 8]; 2]; 2]; 4];
    let n_feat_new = new_count * SONA_V5_FEATURES_PER_STRIP;
    let mut feat_dn = if plan.m_core == 2 {
        vec![Hb31DownStateF64::default(); n_feat_new]
    } else {
        Vec::new()
    };
    let mut feat_sharp3 = if plan.m_core == 1 {
        vec![Sharp3StateF64::default(); n_feat_new]
    } else {
        Vec::new()
    };
    let mut hb31_dn = Hb31DownStateF64::default();
    let mut sharp3 = Sharp3StateF64::default();
    let mut op_t_fwd = plan.init_op_t_bank(model, n, cache.sample_rate_hz, false);
    let mut taps = StripReadoutTapsF64::default();
    let mut sub_feats = [[[[0.0_f64; 2]; SONA_V5_FEATURES_PER_STRIP]; 2]; 4];

    for t in 0..n {
        let tops: [Option<OpTTopRead>; 4] = core::array::from_fn(|q| {
            op_t_fwd[q]
                .as_ref()
                .map(OpTQuadStepState::step_top_of_frame_read)
        });
        let mut vt_t_1x = [0.0_f64; 2];
        if (plan.vt_tier_active_mask & (1_u8 << ti)) != 0 && plan.op_t_gain != 0.0 {
            let mut cum_vt = [0.0_f64; 2];
            for q in 0..=ti.min(plan.max_vt_q.saturating_sub(1)) {
                if plan.cb_masks[q] != 0
                    && let Some(top) = tops[q].as_ref()
                {
                    for k in 0..4 {
                        let v = top.cb_v_read[k];
                        let w = model.temporal_route.opt_to_lr[q * 4 + k];
                        cum_vt[0] += v * w[0];
                        cum_vt[1] += v * w[1];
                    }
                }
            }
            vt_t_1x = [plan.op_t_gain * cum_vt[0], plan.op_t_gain * cum_vt[1]];
        }
        let vt_t_subs = if (plan.vt_tier_active_mask & (1_u8 << ti)) != 0 {
            if plan.m_core == 2 {
                vt_up_t.step_stereo(vt_t_1x)
            } else {
                [vt_t_1x, [0.0; 2]]
            }
        } else {
            [[0.0; 2]; 2]
        };

        let mut y_subs = [[0.0_f64; 2]; 2];
        for sub in 0..plan.m_core {
            let s_core_lt = cache.s_core_lt_subs[t][sub];
            let hwy_in = StripHighwayInF64 {
                u_in: cache.u_strip_subs[t][sub],
                s_core_lt,
                v_t: vt_t_subs[sub],
            };
            let p_car = cache.p_car_subs[t][sub];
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
                    &mut strip_states[local_k],
                    None,
                    StripFwdTapSink::ReadoutTaps(&mut taps),
                )
                .out_lr;

                let (l2_cur, post_cur) =
                    taps.readout_28_taps_with_modal_gauge(&model.strips[s].post_s3_b_modal);
                let d0 = l2_delay[local_k][0];
                let d1 = l2_delay[local_k][1];
                l2_delay[local_k][1] = d0;
                l2_delay[local_k][0] = l2_cur;
                for f in 0..8 {
                    let l2_al_l = 0.25 * ((l2_cur[0][f] + d1[0][f]) + 2.0 * d0[0][f]);
                    let l2_al_r = if plan.mono_4lane {
                        l2_al_l
                    } else {
                        0.25 * ((l2_cur[1][f] + d1[1][f]) + 2.0 * d0[1][f])
                    };
                    sub_feats[local_k][sub][f] = [g_s * l2_al_l, g_s * l2_al_r];
                }
                for f in 0..20 {
                    let pl = post_cur[0][f];
                    let pr = if plan.mono_4lane { pl } else { post_cur[1][f] };
                    sub_feats[local_k][sub][8 + f] = [g_s * pl, g_s * pr];
                }
            }
            let delta = match new_count {
                1 => st_outs[0],
                2 => [st_outs[0][0] + st_outs[1][0], st_outs[0][1] + st_outs[1][1]],
                _ => [
                    (st_outs[0][0] + st_outs[1][0]) + (st_outs[2][0] + st_outs[3][0]),
                    (st_outs[0][1] + st_outs[1][1]) + (st_outs[2][1] + st_outs[3][1]),
                ],
            };
            y_subs[sub] = [s_core_lt[0] + delta[0], s_core_lt[1] + delta[1]];
        }

        let y_strips = if plan.m_core == 2 {
            hb31_dn.step_stereo_with_table(y_subs[0], y_subs[1], plan.decim47_table)
        } else {
            sharp3.step_stereo(y_subs[0], plan.sharp3_table)
        };
        let mut causal_prefixes = [[0.0_f64; 2]; 3];
        for q in 0..3 {
            if (plan.prefix_decim_mask & (1_u8 << q)) != 0 {
                causal_prefixes[q] = cache.causal_prefixes_lt_1x[t][q];
            }
        }
        let _ = step_op_t_bank_highway_frame_fwd(
            &mut op_t_fwd,
            &tops,
            plan.active_quads,
            plan.quad_vt_causal_mask,
            y_strips,
            &causal_prefixes,
            cache.u_front_1x[t],
            plan.quad_uin_send,
        );

        for (local_k, s) in rng.clone().enumerate() {
            let col_base = strip_basis_col_offset(s);
            let dn_base = local_k * SONA_V5_FEATURES_PER_STRIP;
            for f in 0..SONA_V5_FEATURES_PER_STRIP {
                let val = if plan.m_core == 2 {
                    feat_dn[dn_base + f].step_stereo_with_table(
                        sub_feats[local_k][0][f],
                        sub_feats[local_k][1][f],
                        plan.decim47_table,
                    )
                } else {
                    feat_sharp3[dn_base + f]
                        .step_stereo(sub_feats[local_k][0][f], plan.sharp3_table)
                };
                let col = col_base + f;
                cols_l[col * n + t] = val[0];
                cols_r[col * n + t] = val[1];
            }
        }
    }

    Ok(SonaV5BasisMatrix {
        dim,
        num_frames: n,
        tier: cfg.tier,
        mono_4lane: plan.mono_4lane,
        pss_period_frames: None,
        cols_l,
        cols_r,
    })
}
