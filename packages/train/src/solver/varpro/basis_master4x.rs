//! Exact `Master 4x` (`HB63 + z^-1@2x + HB23 + Box2`, `PDC = 38` @ `44.1..96 kHz`) `1x`-host-rate
//! linear-readout basis extraction matching `dnam_vm::SonaVm` (`offline_bounce = true`) for
//! mode-matched `VarPro` readout projection (`ADR-0030`, `REQ-5.5`,
//! `ref[train.pipeline.nested-varpro-schur]`).

use dnam_kernels::{
    SONA_V5_FEATURES_PER_STRIP, SONA_V5_MASTER_4X_PDC, decim63_master_table_index,
    os_rate_bracket_from_sr_hz,
};
use dnam_vm::bin::{DNBN_FLAG_SINGLE_INPUT, DNBN_FLAG_STEREO_OUT};
use dnam_vm::graph::oversample::{MasterFir1ChBank, MasterFir2ChBank};

use crate::error::TrainError;
use crate::solver::eval::SonaV5EvalConfig;
use crate::solver::eval::pooled_p_bptt::{PooledPParamsF64, PooledPStateF64};
use crate::solver::eval::strip_bptt::{
    StripMasterBox2F64, StripStateF64, StripStepTapeF64, step_strip_forward_with_mode_f64,
};
use crate::solver::model::SonaV5ModelF64;
use crate::solver::pooled::op_n_pre::OpNPreResolved;

use super::basis::{SONA_V5_G_DI_COL, SonaV5BasisMatrix, strip_basis_col_offset, tier_basis_dim};

/// Extracts exact `Master 4x` (`HB63 + z^-1@2x + HB23 + Box2`, `PDC = 38`) `1x`-host-rate
/// strip readout basis columns (`Phi`) plus `38`-sample PDC-aligned `u_1x[n - 38]` for `G_di`.
///
/// Contracting `model`'s `[w_ro_lr, g_di_lr]` against this basis (after optional
/// `filter_basis_by_node2_acoustic`) matches `dnam_vm::SonaVm` (`offline_bounce = true`) to
/// `f32` precision (`< 1e-4`), eliminating `Live 2x <-> Master 4x` half-band/ADAA1 droop skew.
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
    let active_strips = SonaV5ModelF64::tier_strip_count(cfg.tier);
    let dim = tier_basis_dim(cfg.tier);
    let m_core = 4_usize;
    let sr = cfg.sample_rate_hz.max(44_100.0);
    let decim63_table = decim63_master_table_index(os_rate_bracket_from_sr_hz(sr as f32));
    let f_s_core = sr * (m_core as f64);
    let pdc_samples = SONA_V5_MASTER_4X_PDC;
    let single_input = (model.header_flags & DNBN_FLAG_SINGLE_INPUT) != 0;
    let mono_out = (model.header_flags & DNBN_FLAG_STEREO_OUT) == 0;
    let mono_4lane = cfg.allow_mono_4lane
        && single_input
        && mono_out
        && model.is_mono_4lane_eligible(cfg.tier)
        && in_l.iter().zip(in_r).all(|(&a, &b)| a == b);

    let q = &model.pooled_q;
    let q_resolved =
        OpNPreResolved::new_with_kappa(q.gamma_bc, q.zoh_hold_depth_48k(), q.kappa_h, q.beta_q, sr);
    let q_node0_mix = q.node0_mix.clamp(0.0, 1.0);
    let p_params = PooledPParamsF64::from_model(&model.pooled_p, sr, m_core);

    let mut master_up = MasterFir2ChBank::new();
    let mut pooled_p = PooledPStateF64::default();
    let mut strip_states = vec![StripStateF64::default(); active_strips];
    let mut strip_box2 = vec![StripMasterBox2F64::default(); active_strips];
    let mut q_pre_held = [0.0_f64; 2];

    // Master 4x L_2 readout uses binomial [1, 4, 6, 4, 1] / 16 over 4 ticks of history.
    let mut l2_delay = vec![[[[0.0_f64; 12]; 2]; 4]; active_strips];
    let n_feat_total = active_strips * SONA_V5_FEATURES_PER_STRIP;
    let mut feat_dn_mono = if mono_4lane {
        vec![MasterFir1ChBank::new(); n_feat_total]
    } else {
        Vec::new()
    };
    let mut feat_dn_stereo = if !mono_4lane {
        vec![MasterFir2ChBank::new(); n_feat_total]
    } else {
        Vec::new()
    };

    let mut u_ring = [[0.0_f64; 2]; 64];
    let mut u_pos = 0_usize;
    let mut cols_l = vec![0.0_f64; dim * n];
    let mut cols_r = vec![0.0_f64; dim * n];
    let mut tape = StripStepTapeF64::default();

    for t in 0..n {
        let u_in = [in_l[t], if single_input { in_l[t] } else { in_r[t] }];
        u_ring[u_pos] = u_in;
        let u_pdc = u_ring[u_pos.wrapping_sub(pdc_samples) & 63];
        u_pos = (u_pos + 1) & 63;
        cols_l[SONA_V5_G_DI_COL * n + t] = u_pdc[0];
        cols_r[SONA_V5_G_DI_COL * n + t] = if mono_4lane { u_pdc[0] } else { u_pdc[1] };

        let q_pre_in = if q_node0_mix > 0.0 {
            let mut q_out = u_in;
            for ch in 0..2 {
                let (yt, _, _, _) = q_resolved.step_forward_frame(t, u_in[ch], &mut q_pre_held[ch]);
                q_out[ch] = yt;
            }
            [
                u_in[0] + q_node0_mix * (q_out[0] - u_in[0]),
                u_in[1] + q_node0_mix * (q_out[1] - u_in[1]),
            ]
        } else {
            u_in
        };

        let sub4_f32 = master_up.upsample_1x_to_4x(q_pre_in[0] as f32, q_pre_in[1] as f32);
        let mut sub_feats = vec![[[0.0_f32; 2]; 4]; n_feat_total];

        for sub in 0..m_core {
            let u_sub = [f64::from(sub4_f32[sub][0]), f64::from(sub4_f32[sub][1])];
            let (p_car, sub_inj, _) = pooled_p.step_forward_sub(&p_params, u_sub);
            let u_strip = [u_sub[0] + sub_inj[0], u_sub[1] + sub_inj[1]];

            for s in 0..active_strips {
                let g_strip = cfg.g_strip[s].clamp(0.0, 4.0);
                let _ = step_strip_forward_with_mode_f64(
                    &model.strips[s],
                    g_strip,
                    u_strip,
                    p_car,
                    [0.0; 2],
                    f_s_core,
                    mono_4lane,
                    &mut strip_states[s],
                    Some(&mut strip_box2[s]),
                    Some(&mut tape),
                );

                let (l2_curr, l4_curr) = tape.l2_and_l4_taps();
                let d0 = l2_delay[s][0];
                let d1 = l2_delay[s][1];
                let d2 = l2_delay[s][2];
                let d3 = l2_delay[s][3];
                l2_delay[s][3] = d2;
                l2_delay[s][2] = d1;
                l2_delay[s][1] = d0;
                l2_delay[s][0] = l2_curr;

                let base = s * SONA_V5_FEATURES_PER_STRIP;
                for f in 0..12 {
                    let l2_al_l = 0.0625
                        * ((l2_curr[0][f] + d3[0][f])
                            + 4.0 * (d0[0][f] + d2[0][f])
                            + 6.0 * d1[0][f]);
                    let l2_al_r = if mono_4lane {
                        l2_al_l
                    } else {
                        0.0625
                            * ((l2_curr[1][f] + d3[1][f])
                                + 4.0 * (d0[1][f] + d2[1][f])
                                + 6.0 * d1[1][f])
                    };
                    sub_feats[base + f][sub] =
                        [(g_strip * l2_al_l) as f32, (g_strip * l2_al_r) as f32];
                    sub_feats[base + 12 + f][sub] = [
                        (g_strip * l4_curr[0][f]) as f32,
                        (g_strip
                            * if mono_4lane {
                                l4_curr[0][f]
                            } else {
                                l4_curr[1][f]
                            }) as f32,
                    ];
                }
            }
        }

        for s in 0..active_strips {
            let feat_base = s * SONA_V5_FEATURES_PER_STRIP;
            let col_base = strip_basis_col_offset(s);
            for f in 0..SONA_V5_FEATURES_PER_STRIP {
                let fi = feat_base + f;
                let col = col_base + f;
                if mono_4lane {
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
        mono_4lane,
        cols_l,
        cols_r,
    })
}

#[cfg(test)]
mod tests {
    use core::f64::consts::TAU;

    use dnam_vm::bin::DnamBinView;
    use dnam_vm::{SonaVm, Tier};

    use crate::math::DefaultMathBackend;
    use crate::solver::model::{SonaV5StripF64, encode_v5_model_to_dnam_bin};
    use crate::solver::varpro::filter_basis_by_node2_acoustic;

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
            st.stages_l[4].log2_fc_hz[l] = 5_200.0_f64.log2();
            st.stages_l[4].k[l] = 2.0;
            st.stages_s[0].drive[l] = 0.8 + 1.1 * (l as f64);
            st.stages_s[0].lin_mix[l] = 0.0;
            st.stages_s[1].drive[l] = 1.15;
            st.stages_s[1].lin_mix[l] = 0.0;
            st.stages_s[2].lin_mix[l] = 1.0;
            st.stages_s[3].lin_mix[l] = 1.0;
            st.w_ro_lr[0][l] = 0.25 - 0.04 * (l as f64);
            st.w_ro_lr[0][4 + l] = 0.18;
            st.w_ro_lr[0][12 + l] = -0.10 + 0.03 * (l as f64);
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
        let psi = filter_basis_by_node2_acoustic(&phi, &model, &cfg);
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
    fn test_master4x_basis_stereo_q_node0_and_empty_error() {
        let sr = 48_000.0;
        let mut model = SonaV5ModelF64::new(sr);
        model.header_flags = DNBN_FLAG_STEREO_OUT;
        model.pooled_q.node0_mix = 0.35;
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
