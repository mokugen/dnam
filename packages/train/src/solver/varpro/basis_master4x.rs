//! Exact `Master 4x` (`HB63 + z^-1@2x + HB23 + Box2`, `PDC = 38` @ `44.1..96 kHz`) `1x`-host-rate
//! Strip-Highway `28`-feature linear-readout basis extraction matching `dnam_vm::SonaVm`
//! (`offline_bounce = true`) for mode-matched `VarPro` readout projection (`ADR-0030`, `REQ-5.5`,
//! `ref[train.pipeline.nested-varpro-schur]`).

use dnam_kernels::{
    SONA_V5_FEATURES_PER_STRIP, SONA_V5_MASTER_4X_PDC, decim63_master_table_index,
    os_rate_bracket_from_sr_hz,
};
use dnam_vm::graph::oversample::{MasterFir1ChBank, MasterFir2ChBank};

use crate::error::TrainError;
use crate::solver::eval::SonaV5EvalConfig;
use crate::solver::eval::chunked::{ResolvedEvalPlan, tier_strip_range_by_idx};
use crate::solver::eval::d0_front_bptt::{D0FrontStateF64, step_d0_front_forward_f64};
use crate::solver::eval::pooled_p_bptt::PooledPParamsF64;
use crate::solver::eval::strip_bptt::{
    PreparedStripF64, StripFwdTapSink, StripHighwayInF64, StripMasterBox2F64, StripReadoutTapsF64,
    StripStateF64, step_strip_forward_prepared_f64,
};
use crate::solver::eval::t_refl_bptt::U1X_RING_CAP;
use crate::solver::model::SonaV5ModelF64;
use crate::solver::pooled::op_t_quad::bank::step_op_t_bank_highway_frame_fwd;
use crate::solver::pooled::op_t_quad::forward::{OpTQuadStepState, OpTTopRead};

use super::basis::{SONA_V5_G_DI_COL, SonaV5BasisMatrix, strip_basis_col_offset, tier_basis_dim};

/// Extracts exact `Master 4x` (`HB63 + z^-1@2x + HB23 + Box2`, `PDC = 38`) `1x`-host-rate
/// Strip-Highway `28`-feature readout basis columns (`Phi`) plus `38`-sample PDC-aligned
/// `u_1x[n - 38]` for `G_di`.
///
/// Contracting `model`'s `[w_ro_lr, g_di_lr]` against this basis (after
/// [`super::basis::filter_basis_by_t_reflections`]) matches `dnam_vm::SonaVm`
/// (`offline_bounce = true`) to `f32` precision, eliminating `Live 2x <-> Master 4x`
/// half-band/ADAA1 droop skew.
pub fn extract_v5_basis_matrix_master4x(
    model: &SonaV5ModelF64,
    in_l: &[f64],
    in_r: &[f64],
    cfg: &SonaV5EvalConfig,
) -> Result<SonaV5BasisMatrix, TrainError> {
    let n = in_l.len().min(in_r.len());
    if n == 0 {
        return Err(TrainError::InvalidDimensions {
            context: "extract_v5_basis_matrix_master4x",
            expected: 1,
            actual: 0,
        });
    }
    let sr = cfg.sample_rate_hz.max(44_100.0);
    let plan = ResolvedEvalPlan::build(model, cfg, &in_l[..n], &in_r[..n]);
    let active_strips = plan.active_strips;
    let dim = tier_basis_dim(cfg.tier);
    let m_core = 4_usize;
    let decim63_table = decim63_master_table_index(os_rate_bracket_from_sr_hz(sr as f32));
    let f_s_core = sr * (m_core as f64);
    let pdc_samples = SONA_V5_MASTER_4X_PDC;
    let p_params = PooledPParamsF64::from_model(&model.pooled_p, sr, m_core);
    let prepared_strips_4x: Vec<PreparedStripF64> = (0..active_strips)
        .map(|s| PreparedStripF64::new(&model.strips[s], f_s_core))
        .collect();

    let mut d0_front = D0FrontStateF64::default();
    let mut q_pre_held = [0.0_f64; 2];
    let mut master_up = MasterFir2ChBank::new();
    let mut vt_up = [
        MasterFir2ChBank::new(),
        MasterFir2ChBank::new(),
        MasterFir2ChBank::new(),
        MasterFir2ChBank::new(),
    ];
    let mut pooled_p = p_params.initial_state();
    let mut strip_states = vec![StripStateF64::default(); active_strips];
    let mut strip_box2 = vec![StripMasterBox2F64::default(); active_strips];
    let mut master_dn = MasterFir2ChBank::new();
    let mut prefix_dn = [
        MasterFir2ChBank::new(),
        MasterFir2ChBank::new(),
        MasterFir2ChBank::new(),
    ];
    let mut op_t_fwd = plan.init_op_t_bank(model, n, sr, false);

    // Master 4x L_2 readout uses binomial [1, 4, 6, 4, 1] / 16 over 4 ticks of history (8 taps).
    let mut l2_delay = vec![[[[0.0_f64; 8]; 2]; 4]; active_strips];
    let n_feat_total = active_strips * SONA_V5_FEATURES_PER_STRIP;
    let mut feat_dn_mono = if plan.mono_4lane {
        vec![MasterFir1ChBank::new(); n_feat_total]
    } else {
        Vec::new()
    };
    let mut feat_dn_stereo = if !plan.mono_4lane {
        vec![MasterFir2ChBank::new(); n_feat_total]
    } else {
        Vec::new()
    };

    let mut u_ring = [[0.0_f64; 2]; U1X_RING_CAP];
    let mut u_pos = 0_usize;
    let mut cols_l = vec![0.0_f64; dim * n];
    let mut cols_r = vec![0.0_f64; dim * n];
    let mut taps = StripReadoutTapsF64::default();
    let mut sub_feats = vec![[[0.0_f32; 2]; 4]; n_feat_total];

    for t in 0..n {
        let u_in = [in_l[t], if plan.single_input { in_l[t] } else { in_r[t] }];
        u_ring[u_pos] = u_in;
        let pdc_c = pdc_samples.min(U1X_RING_CAP - 1);
        let u_pdc = u_ring[(u_pos + U1X_RING_CAP - pdc_c) & (U1X_RING_CAP - 1)];
        u_pos = (u_pos + 1) & (U1X_RING_CAP - 1);
        cols_l[SONA_V5_G_DI_COL * n + t] = u_pdc[0];
        cols_r[SONA_V5_G_DI_COL * n + t] = if plan.mono_4lane { u_pdc[0] } else { u_pdc[1] };

        let tops: [Option<OpTTopRead>; 4] = core::array::from_fn(|q| {
            op_t_fwd[q]
                .as_ref()
                .map(OpTQuadStepState::step_top_of_frame_read)
        });
        let mut vt_1x = [[0.0_f64; 2]; 4];
        if plan.max_vt_q > 0 && plan.op_t_gain != 0.0 {
            let mut cum_vt = [0.0_f64; 2];
            for q in 0..plan.max_vt_q {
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
                vt_1x[q] = [plan.op_t_gain * cum_vt[0], plan.op_t_gain * cum_vt[1]];
            }
        }

        let u_d0 = step_d0_front_forward_f64(&plan.d0_params, u_in, &mut d0_front, None);
        let u_front = if plan.q_pre_mix > 0.0 {
            let mut q_out = u_d0;
            for ch in 0..2 {
                q_out[ch] = plan
                    .q_resolved
                    .step_forward_frame(t, u_d0[ch], &mut q_pre_held[ch])
                    .0;
            }
            [
                u_d0[0] + plan.q_pre_mix * (q_out[0] - u_d0[0]),
                u_d0[1] + plan.q_pre_mix * (q_out[1] - u_d0[1]),
            ]
        } else {
            u_d0
        };

        let sub4_f32 = master_up.upsample_1x_to_4x(u_front[0] as f32, u_front[1] as f32);
        let mut vt_subs = [[[0.0_f32; 2]; 4]; 4];
        for ti in 0..4 {
            if (plan.vt_tier_active_mask & (1_u8 << ti)) != 0 {
                vt_subs[ti] = vt_up[ti].upsample_1x_to_4x(vt_1x[ti][0] as f32, vt_1x[ti][1] as f32);
            }
        }

        let mut y_subs_f32 = [[0.0_f32; 2]; 4];
        let mut prefix_subs_f32 = [[[0.0_f32; 2]; 4]; 3];

        for sub in 0..m_core {
            let u_sub = [f64::from(sub4_f32[sub][0]), f64::from(sub4_f32[sub][1])];
            let (p_car, sub_inj, _) = pooled_p.step_forward_sub(&p_params, u_sub);
            let u_strip = [u_sub[0] + sub_inj[0], u_sub[1] + sub_inj[1]];
            let mut cum = [0.0_f64; 2];

            for ti in 0..=plan.max_tier_idx {
                let s_core_lt = if ti == 0 { [0.0; 2] } else { cum };
                let vt_sub = [
                    f64::from(vt_subs[ti][sub][0]),
                    f64::from(vt_subs[ti][sub][1]),
                ];
                let hwy_in = StripHighwayInF64 {
                    u_in: u_strip,
                    s_core_lt,
                    v_t: vt_sub,
                };
                let rng = tier_strip_range_by_idx(ti);
                let mut st_outs = [[0.0_f64; 2]; 4];

                for (local_k, s) in rng.clone().enumerate() {
                    let g_strip = cfg.g_strip[s].clamp(0.0, 4.0);
                    st_outs[local_k] = step_strip_forward_prepared_f64(
                        &model.strips[s],
                        &prepared_strips_4x[s],
                        g_strip,
                        hwy_in,
                        p_car,
                        plan.mono_4lane,
                        &mut strip_states[s],
                        Some(&mut strip_box2[s]),
                        StripFwdTapSink::ReadoutTaps(&mut taps),
                    )
                    .out_lr;

                    let (l2_curr, post_curr) =
                        taps.readout_28_taps_with_modal_gauge(&model.strips[s].post_s3_b_modal);
                    let d0 = l2_delay[s][0];
                    let d1 = l2_delay[s][1];
                    let d2 = l2_delay[s][2];
                    let d3 = l2_delay[s][3];
                    l2_delay[s][3] = d2;
                    l2_delay[s][2] = d1;
                    l2_delay[s][1] = d0;
                    l2_delay[s][0] = l2_curr;

                    let base = s * SONA_V5_FEATURES_PER_STRIP;
                    for f in 0..8 {
                        let l2_al_l = 0.0625
                            * ((l2_curr[0][f] + d3[0][f])
                                + 4.0 * (d0[0][f] + d2[0][f])
                                + 6.0 * d1[0][f]);
                        let l2_al_r = if plan.mono_4lane {
                            l2_al_l
                        } else {
                            0.0625
                                * ((l2_curr[1][f] + d3[1][f])
                                    + 4.0 * (d0[1][f] + d2[1][f])
                                    + 6.0 * d1[1][f])
                        };
                        sub_feats[base + f][sub] =
                            [(g_strip * l2_al_l) as f32, (g_strip * l2_al_r) as f32];
                    }
                    for f in 0..20 {
                        let pl = post_curr[0][f];
                        let pr = if plan.mono_4lane { pl } else { post_curr[1][f] };
                        sub_feats[base + 8 + f][sub] =
                            [(g_strip * pl) as f32, (g_strip * pr) as f32];
                    }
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
                if ti < 3 && (plan.prefix_decim_mask & (1_u8 << ti)) != 0 {
                    prefix_subs_f32[ti][sub] = [cum[0] as f32, cum[1] as f32];
                }
            }
            y_subs_f32[sub] = [cum[0] as f32, cum[1] as f32];
        }

        let y_dn = master_dn.downsample_4x_to_1x_with_table(y_subs_f32, decim63_table);
        let y_strips = [f64::from(y_dn[0]), f64::from(y_dn[1])];
        let mut causal_prefixes = [[0.0_f64; 2]; 3];
        for q in 0..3 {
            if (plan.prefix_decim_mask & (1_u8 << q)) != 0 {
                let p_dn =
                    prefix_dn[q].downsample_4x_to_1x_with_table(prefix_subs_f32[q], decim63_table);
                causal_prefixes[q] = [f64::from(p_dn[0]), f64::from(p_dn[1])];
            }
        }
        let _ = step_op_t_bank_highway_frame_fwd(
            &mut op_t_fwd,
            &tops,
            plan.active_quads,
            plan.quad_vt_causal_mask,
            y_strips,
            &causal_prefixes,
            u_front,
            plan.quad_uin_send,
        );

        for s in 0..active_strips {
            let feat_base = s * SONA_V5_FEATURES_PER_STRIP;
            let col_base = strip_basis_col_offset(s);
            for f in 0..SONA_V5_FEATURES_PER_STRIP {
                let fi = feat_base + f;
                let col = col_base + f;
                if plan.mono_4lane {
                    let s4 = [
                        sub_feats[fi][0][0],
                        sub_feats[fi][1][0],
                        sub_feats[fi][2][0],
                        sub_feats[fi][3][0],
                    ];
                    let y = f64::from(
                        feat_dn_mono[fi].downsample_4x_to_1x_with_table(s4, decim63_table),
                    );
                    cols_l[col * n + t] = y;
                    cols_r[col * n + t] = y;
                } else {
                    let y = feat_dn_stereo[fi]
                        .downsample_4x_to_1x_with_table(sub_feats[fi], decim63_table);
                    cols_l[col * n + t] = f64::from(y[0]);
                    cols_r[col * n + t] = f64::from(y[1]);
                }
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

#[cfg(test)]
mod tests {
    use core::f64::consts::TAU;

    use dnam_vm::bin::{DNBN_FLAG_SINGLE_INPUT, DNBN_FLAG_STEREO_OUT, DnamBinView};
    use dnam_vm::{SonaVm, Tier};

    use crate::math::DefaultMathBackend;
    use crate::solver::model::{SonaV5StripF64, encode_v5_model_to_dnam_bin};
    use crate::solver::varpro::filter_basis_by_t_reflections;

    use super::*;

    #[test]
    fn test_master4x_basis_contraction_matches_sona_vm_offline_bounce() {
        let sr = 48_000.0;
        let n = 512;
        let in_l: Vec<f64> = (0..n)
            .map(|i| {
                let t = (i as f64) / sr;
                0.55 * (TAU * 220.0 * t).sin() + 0.30 * (TAU * 1_180.0 * t).cos()
            })
            .collect();

        let mut model = SonaV5ModelF64::new(sr);
        model.oversample_factor = 2;
        model.header_flags = DNBN_FLAG_SINGLE_INPUT;
        let mut st = SonaV5StripF64::identity();
        st.w_in_mid = [1.0; 4];
        st.w_in_side = [1.0; 4];
        for l in 0..4 {
            st.stages_l[0].log2_fc_hz[l] = 140.0_f64.log2();
            st.stages_l[0].k[l] = 2.0;
            st.stages_l[0].c_u[l] = 1.0;
            st.stages_l[0].c_lp[l] = -1.0;
            st.stages_l[0].c_bp[l] = -1.0;
            st.stages_l[2].log2_fc_hz[l] = 2_400.0_f64.log2();
            st.stages_l[2].k[l] = 2.0;
            st.stages_l[4].log2_fc_hz[l] = 3_600.0_f64.log2();
            st.stages_l[4].k[l] = 1.6;
            st.stages_l[5].log2_fc_hz[l] = 5_200.0_f64.log2();
            st.stages_l[5].k[l] = 2.0;
            st.stages_s[0].drive[l] = 0.8 + 1.1 * (l as f64);
            st.stages_s[0].lin_mix[l] = 0.0;
            st.stages_s[1].drive[l] = 1.15;
            st.stages_s[1].lin_mix[l] = 0.0;
            st.stages_s[2].lin_mix[l] = 1.0;
            st.stages_s[3].lin_mix[l] = 1.0;
            st.w_ro_lr[0][l] = 0.25 - 0.04 * (l as f64);
            st.w_ro_lr[0][4 + l] = 0.18;
            st.w_ro_lr[0][8 + l] = 0.06;
            st.w_ro_lr[0][16 + l] = -0.10 + 0.03 * (l as f64);
            st.w_ro_lr[1] = st.w_ro_lr[0];
        }
        model.strips[0] = st;
        model.g_di_lr = [0.08, 0.08];
        crate::solver::booster::snap_tier_to_exact_wire(&mut model, Tier::Lite).unwrap();

        let cfg = SonaV5EvalConfig {
            tier: Tier::Lite,
            sample_rate_hz: sr,
            oversample_factor: 2,
            ..SonaV5EvalConfig::default()
        };
        let phi = extract_v5_basis_matrix_master4x(&model, &in_l, &in_l, &cfg).unwrap();
        let psi = filter_basis_by_t_reflections(&phi, &model, &cfg);
        let (bl, _) = psi.contract_model_readout(&model);

        let bin = encode_v5_model_to_dnam_bin(&model, Tier::Lite).unwrap();
        let view = DnamBinView::parse(&bin).unwrap();
        let mut vm =
            SonaVm::<DefaultMathBackend>::from_view_owned(&view, Tier::Lite, sr as f32, true)
                .unwrap();
        let in_f32: Vec<f32> = in_l.iter().map(|&v| v as f32).collect();
        let mut out_l = vec![0.0_f32; n];
        let mut out_r = vec![0.0_f32; n];
        vm.process_block(&in_f32, &in_f32, &mut out_l, &mut out_r)
            .unwrap();

        let (max_err, sum_sq) =
            bl.iter()
                .zip(&out_l)
                .fold((0.0_f64, 0.0_f64), |(m, s), (&a, &b)| {
                    let d = (a - f64::from(b)).abs();
                    (m.max(d), s + d * d)
                });
        let rms_err = (sum_sq / (n as f64)).sqrt();
        assert!(
            max_err < 2.0e-3 && rms_err < 5.0e-4,
            "Master 4x basis contraction diverged from SonaVm offline_bounce: max_err={max_err:.3e} rms_err={rms_err:.3e}"
        );
    }

    #[test]
    fn test_master4x_basis_stereo_q_pre_and_empty_error() {
        let sr = 48_000.0;
        let mut model = SonaV5ModelF64::new(sr);
        model.header_flags = DNBN_FLAG_STEREO_OUT;
        model.pooled_q.pre_mix = 0.35;
        model.pooled_q.gamma_bc = 0.25;
        model.strips[0].w_in_mid = [1.0; 4];
        model.strips[0].w_in_side = [0.8; 4];
        let cfg = SonaV5EvalConfig {
            tier: Tier::Lite,
            sample_rate_hz: sr,
            oversample_factor: 2,
            ..SonaV5EvalConfig::default()
        };
        assert!(extract_v5_basis_matrix_master4x(&model, &[], &[], &cfg).is_err());
        let in_l: Vec<f64> = (0..128)
            .map(|i| 0.4 * (TAU * 220.0 * (i as f64) / sr).sin())
            .collect();
        let in_r: Vec<f64> = (0..128)
            .map(|i| 0.35 * (TAU * 330.0 * (i as f64) / sr).cos())
            .collect();
        let phi = extract_v5_basis_matrix_master4x(&model, &in_l, &in_r, &cfg).unwrap();
        assert!(!phi.mono_4lane);
        assert!(
            phi.cols_l.iter().all(|v| v.is_finite()) && phi.cols_r.iter().all(|v| v.is_finite())
        );
    }
}
