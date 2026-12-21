#![forbid(unsafe_code)]
//! Exhaustive central finite-difference (`rel_err < 1e-6`) verification across every newly unlocked
//! 7-atom reduced-manifold coordinate (`M_0..M_3` Krein–Cayley + `ms_couple`, staggered
//! bidirectional `D_0..D_3`, causal `L_1..L_3` LTV, Envelope-Theorem re-projected `VarPro`
//! `[W_ro, G_di]` Cholesky elimination, and pooled `{T_mod, P, Q}` continuous coordinates), plus
//! `< 30 s` convergence micro-oracles across all 8 representative 7-atom circuits (`ADR-0030`,
//! `verify[train.pipeline.backbone-trajectory-opt]`, `verify[train.pipeline.nested-varpro-schur]`).

mod v5_varpro_7atom_oracles {
    pub(crate) mod archetypes;
}

use core::f64::consts::TAU;
use std::time::Instant;

use dnam_train::{
    PooledTpqMask, PreweightedVarProContext, SonaV5EvalConfig, SonaV5ModelF64, SparseErTapF64,
    StereoTrainingPairs, TierParamMask, TpqCoordKind, decode_contractive_m4,
    eval_v5_model_chunked_bptt, eval_v5_model_forward, pack_pooled_tpq_grads,
    pack_pooled_tpq_params, pack_tier_grads, pack_tier_params, seed_staggered_dynamic_stage,
    spectral_norm_4x4, unpack_pooled_tpq_params, unpack_tier_params,
};
use dnam_vm::Tier;
use dnam_vm::bin::{DNBN_FLAG_SINGLE_INPUT, DNBN_FLAG_STEREO_OUT};

fn build_interior_7atom_manifold_model(sr: f64, is_stereo: bool) -> SonaV5ModelF64 {
    let mut m = SonaV5ModelF64::new(sr);
    m.oversample_factor = 1;
    m.header_flags = if is_stereo {
        DNBN_FLAG_STEREO_OUT
    } else {
        DNBN_FLAG_SINGLE_INPUT
    };
    m.pooled_p.crossbar_op_gains = [0.60, 0.0];
    m.pooled_p.op_p_fc_trk_log2_hz = 200.0_f64.log2();
    m.pooled_p.op_p_alpha_oct = 0.32;
    m.pooled_p.op_p_beta_oc2 = 0.27;
    m.pooled_p.phasor_freq_hz[0] = 6.5;
    m.pooled_p.phasor_stereo_phase[0] = if is_stereo { 0.55 } else { 0.0 };
    m.pooled_p.carrier_basis_w[0][0] = 0.55;
    m.pooled_p.carrier_basis_w[1][0] = -0.35;
    m.pooled_p.carrier_basis_w[2][0] = 0.25;

    let st = &mut m.strips[0];
    st.w_in_mid = [0.85, 0.65, -0.50, 0.45];
    st.w_in_side = if is_stereo {
        [0.30, -0.25, 0.20, -0.15]
    } else {
        [0.0; 4]
    };
    for s in 0..6 {
        let sf = s as f64;
        st.stages_l[s].log2_fc_hz = [7.4 + 0.25 * sf, 8.9 + 0.2 * sf, 10.4 + 0.15 * sf, 11.7];
        st.stages_l[s].k = [0.55, 0.72, 0.95, 0.62];
        st.stages_l[s].c_lp = [0.45, -0.30, 0.35, -0.25];
        st.stages_l[s].c_bp = [0.30, 0.40, -0.25, 0.35];
        st.stages_l[s].c_u = [0.55, 0.65, 0.75, 0.60];
        if (1..=5).contains(&s) {
            st.stages_l[s].env_w_g = [0.55 - 0.08 * sf, -0.40, 0.35, -0.25];
            st.stages_l[s].env_w_k = [0.45, 0.30, 0.38, 0.22];
            st.stages_l[s].p_w_g = [0.32, -0.28, 0.22, -0.18];
        }
    }

    for m_idx in 0..5 {
        let cf = (m_idx as f64) + 1.0;
        let u_cayley = [
            0.22 * cf * 0.3,
            -0.18 * cf * 0.25,
            0.14,
            -0.20,
            0.12,
            -0.16,
            0.15,
            -0.06,
            0.13,
            0.05,
            -0.07,
            0.14,
            0.04,
            -0.05,
            0.06,
            0.12,
        ];
        st.stages_m[m_idx].cols = decode_contractive_m4(&u_cayley);
        st.stages_m[m_idx].ms_couple = if is_stereo { 0.20 + 0.05 * cf } else { 0.0 };
    }

    for c in 0..4 {
        seed_staggered_dynamic_stage(&mut st.stages_d[c]);
        st.stages_d[c].tau_rel_inv_hz = [0.0, 0.0, 140.0, 80.0];
        st.stages_d[c].beta_rect = [0.85, 0.70, 0.90, 0.65];
        st.stages_d[c].beta_signed = [0.22, -0.18, 0.15, -0.12];
        st.stages_d[c].stereo_link = if is_stereo {
            [0.35, 0.50, 0.25, 0.60]
        } else {
            [0.0; 4]
        };
        st.stages_d[c].vca_theta_lin = [1.0e-5, 1.2e-5, 1.0e-5, 1.0e-5];
        st.stages_d[c].vca_c_knee = [0.08, 0.10, 0.09, 0.12];
        st.stages_d[c].vca_l_scale = [-4.2, -4.0, -4.1, -3.8];
        // Lanes 0,2 test compression (`slope > 0`); lanes 1,3 test downward noise gate (`slope < 0`).
        st.stages_d[c].vca_slope = [0.55, -0.65, 0.40, -0.45];
        st.stages_d[c].vca_b_makeup = [0.15, -0.85, 0.12, -0.60];
        st.stages_d[c].b_dyn = [0.08, -0.06, 0.05, -0.04];
        st.stages_d[c].w_p = [0.30, -0.25, 0.20, -0.16];

        st.stages_s[c].drive = [1.85, 1.55, 1.35, 1.65];
        st.stages_s[c].g_even = [0.18, -0.15, 0.14, -0.12];
        st.stages_s[c].wf_mix = [0.30, 0.22, 0.35, 0.18];
        st.stages_s[c].lin_mix = [0.22, 0.28, 0.20, 0.25];
    }

    for f in 0..28 {
        let w0 = 0.22 * (((f as f64) * 0.41 + 0.7).sin());
        let w1 = if is_stereo {
            0.20 * (((f as f64) * 0.57 - 0.4).cos())
        } else {
            w0
        };
        st.w_ro_lr[0][f] = w0;
        st.w_ro_lr[1][f] = w1;
    }
    m.g_di_lr = if is_stereo {
        [0.24, -0.18]
    } else {
        [0.24, 0.24]
    };

    for e in 0..4 {
        let ef = e as f64;
        let gl = 0.06 * (ef + 0.5).cos();
        let gr = if is_stereo {
            -0.05 * (ef + 0.8).sin()
        } else {
            gl
        };
        m.t_reflections[e] = SparseErTapF64 {
            delay_samples_48k: 12.25 + 6.5 * ef,
            gain_l: gl,
            gain_r: gr,
            damp_log2_fc_hz: 11.2 + 0.3 * ef,
        };
    }
    m
}

#[test]
fn test_unlocked_7atom_reduced_manifold_and_envelope_varpro_central_fd_below_1e6() {
    // verify[train.pipeline.backbone-trajectory-opt]
    // verify[train.pipeline.nested-varpro-schur]
    let sr = 48_000.0;
    let n = 256_usize;
    let in_l: Vec<f64> = (0..n)
        .map(|i| {
            let t = (i as f64) / sr;
            0.46 * (TAU * 245.0 * t).sin() + 0.27 * (TAU * 830.0 * t + 0.4).cos()
        })
        .collect();
    let in_r: Vec<f64> = (0..n)
        .map(|i| {
            let t = (i as f64) / sr;
            0.42 * (TAU * 310.0 * t + 0.7).cos() - 0.24 * (TAU * 1_120.0 * t).sin()
        })
        .collect();
    let adj_l: Vec<f64> = (0..n)
        .map(|i| {
            if i < 24 {
                0.0
            } else {
                0.55 * ((i as f64) * 0.13).sin() - 0.25 * ((i as f64) * 0.29).cos()
            }
        })
        .collect();
    let adj_r: Vec<f64> = (0..n)
        .map(|i| {
            if i < 24 {
                0.0
            } else {
                -0.48 * ((i as f64) * 0.17).cos() + 0.28 * ((i as f64) * 0.23).sin()
            }
        })
        .collect();
    let cfg = SonaV5EvalConfig {
        tier: Tier::Lite,
        sample_rate_hz: sr,
        oversample_factor: 1,
        ..SonaV5EvalConfig::default()
    };

    // Part A: Exhaustive central-FD (< 1e-6) across EVERY packed coordinate of `pack_tier_params`
    // (both stereo and mono, including L_1..L_3 LTV, Krein-Cayley M_0..M_3 + ms_couple, staggered
    // bidirectional D_0..D_3 10 fields, S_0..S_3, and the post-clip L_4 -> M_4 -> L_5 modal tail).
    for is_stereo in [true, false] {
        let model = build_interior_7atom_manifold_model(sr, is_stereo);
        let mask = TierParamMask {
            tier: Tier::Lite,
            is_stereo,
            opt_acoustic: true,
            opt_dynamics: true,
            min_svf_k: 0.05,
            ..TierParamMask::default()
        };
        let (x, lo, hi) = pack_tier_params(&model, mask);
        assert!(x.len() > 300);
        let mut rt = model.clone();
        unpack_tier_params(&mut rt, mask, &x);
        assert_eq!(rt.strips[0].stages_l[0].env_w_g, [0.0; 4]);
        assert_eq!(rt.strips[0].stages_l[0].env_w_k, [0.0; 4]);
        for c in 0..5 {
            assert!(spectral_norm_4x4(&rt.strips[0].stages_m[c].cols) <= 1.0 + 1.0e-12);
        }

        let r_in = if is_stereo { &in_r } else { &in_l };
        let bptt = eval_v5_model_chunked_bptt(&rt, &in_l, r_in, &adj_l, &adj_r, &cfg).unwrap();
        let ana = pack_tier_grads(&rt, &bptt.grads, mask);
        assert_eq!(ana.len(), x.len());

        let eps = 4.0e-6_f64;
        let eval_diff = |k_idx: usize, delta: f64| -> f64 {
            let mut xp = x.clone();
            let mut xm = x.clone();
            xp[k_idx] += delta;
            xm[k_idx] -= delta;
            let mut mp = rt.clone();
            let mut mm = rt.clone();
            unpack_tier_params(&mut mp, mask, &xp);
            unpack_tier_params(&mut mm, mask, &xm);
            let fp = eval_v5_model_forward(&mp, &in_l, r_in, &cfg).unwrap();
            let fm = eval_v5_model_forward(&mm, &in_l, r_in, &cfg).unwrap();
            (24..n)
                .map(|i| {
                    (fp.out_l[i] - fm.out_l[i]) * adj_l[i] + (fp.out_r[i] - fm.out_r[i]) * adj_r[i]
                })
                .sum()
        };
        for k in 0..x.len() {
            assert!(x[k] >= lo[k] && x[k] <= hi[k]);
            let d1 = eval_diff(k, eps);
            let d2 = eval_diff(k, 2.0 * eps);
            let fd = (8.0 * d1 - d2) / (12.0 * eps);
            let rel = (ana[k] - fd).abs() / ana[k].abs().max(fd.abs()).max(1.0e-3);
            assert!(
                rel < 1.0e-6,
                "is_stereo={is_stereo} reduced-manifold FD mismatch at k={k}: ana={:.10e} fd={:.10e} rel={rel:.3e}",
                ana[k],
                fd
            );
        }
    }

    // Part B: True Variable Projection Envelope-Theorem re-projected central-FD (< 1e-6) across
    // EVERY nonlinear strip coordinate when `[W_ro, G_di]` re-solve Cholesky at `theta +- eps`!
    let n_vp = 192_usize;
    let mut vp_model = build_interior_7atom_manifold_model(sr, true);
    let tgt_l: Vec<f64> = (0..n_vp)
        .map(|i| 0.72 * (3.4 * in_l[i]).sin() + 0.38 * in_r[i] + 0.22 * in_l[i] * in_l[i])
        .collect();
    let tgt_r: Vec<f64> = (0..n_vp)
        .map(|i| 0.68 * (3.1 * in_r[i]).sin() - 0.34 * in_l[i] - 0.19 * in_r[i] * in_r[i])
        .collect();
    let vp_ctx = PreweightedVarProContext::build(
        StereoTrainingPairs {
            in_l: &in_l[..n_vp],
            in_r: &in_r[..n_vp],
            target_l: &tgt_l,
            target_r: &tgt_r,
        },
        sr,
        24,
        1.0e-3,
        0.0,
        0,
    )
    .unwrap();
    let vp_mask = TierParamMask {
        tier: Tier::Lite,
        is_stereo: true,
        opt_acoustic: false,
        opt_dynamics: true,
        min_svf_k: 0.05,
        ..TierParamMask::default()
    };
    let (x_vp, _, _) = pack_tier_params(&vp_model, vp_mask);
    unpack_tier_params(&mut vp_model, vp_mask, &x_vp);
    let proj0 = vp_ctx
        .project_readout_exact_cholesky(&mut vp_model, &in_l[..n_vp], &in_r[..n_vp], &cfg)
        .unwrap();
    let mut vp_al = vec![0.0_f64; n_vp];
    let mut vp_ar = vec![0.0_f64; n_vp];
    vp_ctx.compute_vp_output_adjoints(&proj0.out_l, &proj0.out_r, &mut vp_al, &mut vp_ar);
    let bptt_vp = eval_v5_model_chunked_bptt(
        &vp_model,
        &in_l[..n_vp],
        &in_r[..n_vp],
        &vp_al,
        &vp_ar,
        &cfg,
    )
    .unwrap();
    let ana_vp = pack_tier_grads(&vp_model, &bptt_vp.grads, vp_mask);

    let vp_eps = 3.6e-6_f64;
    for k in 0..x_vp.len() {
        let mut xp = x_vp.clone();
        let mut xm = x_vp.clone();
        xp[k] += vp_eps;
        xm[k] -= vp_eps;
        let mut mp = vp_model.clone();
        let mut mm = vp_model.clone();
        unpack_tier_params(&mut mp, vp_mask, &xp);
        unpack_tier_params(&mut mm, vp_mask, &xm);
        let lp = vp_ctx
            .project_readout_exact_cholesky(&mut mp, &in_l[..n_vp], &in_r[..n_vp], &cfg)
            .unwrap()
            .vp_loss;
        let lm = vp_ctx
            .project_readout_exact_cholesky(&mut mm, &in_l[..n_vp], &in_r[..n_vp], &cfg)
            .unwrap()
            .vp_loss;
        let fd = (lp - lm) / (2.0 * vp_eps);
        let rel = (ana_vp[k] - fd).abs() / ana_vp[k].abs().max(fd.abs()).max(1.0e-3);
        assert!(
            rel < 1.0e-6,
            "Envelope-Theorem VarPro re-projected FD mismatch at k={k}: ana={:.10e} fd={:.10e} rel={rel:.3e}",
            ana_vp[k],
            fd
        );
    }

    // Part C: Pooled `{T_mod, P, Q}` packed central-FD (< 1e-6).
    let mut tp_model = build_interior_7atom_manifold_model(sr, true);
    tp_model.transport_quads[0].delay_samples = [76.2, 98.4, 124.6, 152.3];
    tp_model.transport_quads[0].lfo_rate_hz = 2.3;
    tp_model.transport_quads[0].lfo_depths = [4.2, 5.1, 3.8, 4.7];
    tp_model.transport_quads[0].g_loop = 0.30;
    tp_model.transport_quads[0].damp_pole = 0.38;
    tp_model.transport_quads[0].input_gains = [0.45, -0.35, 0.30, 0.25];
    tp_model.transport_quads[0].wet_tap_l = [0.40, -0.25, 0.20, 0.18];
    tp_model.transport_quads[0].wet_tap_r = [0.28, 0.35, -0.22, 0.20];
    let tp_mask = PooledTpqMask::from_model(&tp_model, Tier::Lite, true, n);
    let (xtp, _, _, kinds) = pack_pooled_tpq_params(&tp_model, tp_mask);
    unpack_pooled_tpq_params(&mut tp_model, tp_mask, &xtp);
    let bptt_tp =
        eval_v5_model_chunked_bptt(&tp_model, &in_l, &in_r, &adj_l, &adj_r, &cfg).unwrap();
    let ana_tp = pack_pooled_tpq_grads(&tp_model, &bptt_tp.grads, tp_mask);
    assert!(
        bptt_tp.grads.pooled_p.d_op_p_beta_oc2.abs() > 1.0e-6 && ana_tp[3].abs() > 1.0e-6,
        "op_p_beta_oc2 sensitivity must be strictly non-zero in interior domain: raw={} pulled={}",
        bptt_tp.grads.pooled_p.d_op_p_beta_oc2,
        ana_tp[3]
    );
    for k in 0..xtp.len() {
        let eps = if kinds[k] == TpqCoordKind::QuantizerBitDepth {
            1.0e-7
        } else {
            1.0e-5
        };
        let mut xp = xtp.clone();
        let mut xm = xtp.clone();
        xp[k] += eps;
        xm[k] -= eps;
        let mut mp = tp_model.clone();
        let mut mm = tp_model.clone();
        unpack_pooled_tpq_params(&mut mp, tp_mask, &xp);
        unpack_pooled_tpq_params(&mut mm, tp_mask, &xm);
        let fp = eval_v5_model_forward(&mp, &in_l, &in_r, &cfg).unwrap();
        let fm = eval_v5_model_forward(&mm, &in_l, &in_r, &cfg).unwrap();
        let diff_tp: f64 = (24..n)
            .map(|i| {
                (fp.out_l[i] - fm.out_l[i]) * adj_l[i] + (fp.out_r[i] - fm.out_r[i]) * adj_r[i]
            })
            .sum();
        let fd = diff_tp / (2.0 * eps);
        let rel = (ana_tp[k] - fd).abs() / ana_tp[k].abs().max(fd.abs()).max(1.0e-3);
        assert!(
            rel < 1.0e-6,
            "TPQ central-FD mismatch at k={k}: ana={:.10e} fd={:.10e} rel={rel:.3e}",
            ana_tp[k],
            fd
        );
    }

    // Part D: `Tier::Full` Strip-Highway `w_hwy_*` (`s_core_<t`), tier-causal `w_vt_*` (`v_T`),
    // and upper-tier `1x` `T` reflections (`t_reflections[16..20]`) central-FD (< 1e-6).
    let mut full_model = build_interior_7atom_manifold_model(sr, true);
    full_model.pooled_p.crossbar_op_gains[1] = 0.42;
    full_model.transport_quads[0].delay_samples = [48.5, 64.25, 82.75, 104.5];
    full_model.transport_quads[0].input_gains = [0.40, -0.30, 0.25, 0.20];
    full_model.transport_quads[0].g_loop = 0.24;
    full_model.transport_quads[1].delay_samples = [56.25, 72.5, 91.25, 118.75];
    full_model.transport_quads[1].input_gains = [0.35, 0.28, -0.22, 0.18];
    full_model.transport_quads[1].g_loop = 0.20;
    full_model.temporal_route.opt_to_lr[0] = [0.45, 0.20];
    full_model.temporal_route.opt_to_lr[4] = [-0.30, 0.40];
    full_model.strips[1] = full_model.strips[0];
    full_model.strips[1].w_in_mid = [0.45, 0.35, -0.30, 0.25];
    full_model.strips[1].w_hwy_mid = [0.35, -0.28, 0.25, -0.20];
    full_model.strips[1].w_hwy_side = [-0.20, 0.22, -0.16, 0.18];
    full_model.strips[1].w_vt_mid = [0.32, -0.26, 0.22, -0.18];
    full_model.strips[1].w_vt_side = [-0.18, 0.20, -0.15, 0.16];
    for e in 16..20 {
        let ef = (e - 16) as f64;
        full_model.t_reflections[e] = SparseErTapF64 {
            delay_samples_48k: 18.5 + 7.25 * ef,
            gain_l: 0.05 * (ef + 0.3).cos(),
            gain_r: -0.045 * (ef + 0.6).sin(),
            damp_log2_fc_hz: 11.4 + 0.25 * ef,
        };
    }
    let full_cfg = SonaV5EvalConfig {
        tier: Tier::Full,
        ..cfg
    };
    let full_mask = TierParamMask {
        tier: Tier::Full,
        is_stereo: true,
        opt_acoustic: true,
        opt_dynamics: true,
        min_svf_k: 0.05,
        ..TierParamMask::default()
    };
    let n_f = 192_usize;
    let (xf, lof, hif) = pack_tier_params(&full_model, full_mask);
    unpack_tier_params(&mut full_model, full_mask, &xf);
    let bptt_f = eval_v5_model_chunked_bptt(
        &full_model,
        &in_l[..n_f],
        &in_r[..n_f],
        &adj_l[..n_f],
        &adj_r[..n_f],
        &full_cfg,
    )
    .unwrap();
    let ana_f = pack_tier_grads(&full_model, &bptt_f.grads, full_mask);
    let eps_f = 4.2e-6_f64;
    for k in 0..xf.len() {
        assert!(xf[k] >= lof[k] && xf[k] <= hif[k]);
        let mut xp = xf.clone();
        let mut xm = xf.clone();
        xp[k] += eps_f;
        xm[k] -= eps_f;
        let mut mp = full_model.clone();
        let mut mm = full_model.clone();
        unpack_tier_params(&mut mp, full_mask, &xp);
        unpack_tier_params(&mut mm, full_mask, &xm);
        let fp = eval_v5_model_forward(&mp, &in_l[..n_f], &in_r[..n_f], &full_cfg).unwrap();
        let fm = eval_v5_model_forward(&mm, &in_l[..n_f], &in_r[..n_f], &full_cfg).unwrap();
        let diff_f: f64 = (24..n_f)
            .map(|i| {
                (fp.out_l[i] - fm.out_l[i]) * adj_l[i] + (fp.out_r[i] - fm.out_r[i]) * adj_r[i]
            })
            .sum();
        let fd = diff_f / (2.0 * eps_f);
        let rel = (ana_f[k] - fd).abs() / ana_f[k].abs().max(fd.abs()).max(1.0e-3);
        assert!(
            rel < 1.0e-6,
            "Tier::Full Strip-Highway FD mismatch at k={k}: ana={:.10e} fd={:.10e} rel={rel:.3e}",
            ana_f[k],
            fd
        );
    }
}

#[test]
fn test_eight_7atom_circuit_archetypes_converge_under_30s() {
    // verify[train.pipeline.backbone-trajectory-opt]
    let t0 = Instant::now();
    v5_varpro_7atom_oracles::archetypes::run_all_eight_7atom_archetypes();
    let elapsed = t0.elapsed();
    let budget_s = if std::env::var_os("LLVM_PROFILE_FILE").is_some() {
        60.0
    } else {
        30.0
    };
    assert!(
        elapsed.as_secs_f64() < budget_s,
        "8-archetype 7-atom micro-oracle suite exceeded {budget_s:.0}s budget: {:.2}s",
        elapsed.as_secs_f64()
    );
}
