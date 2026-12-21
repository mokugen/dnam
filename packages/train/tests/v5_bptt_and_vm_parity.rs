#![forbid(unsafe_code)]
//! End-to-end verification of Strip-Highway `SonaV5ModelF64` forward parity against `SonaVm`,
//! central-FD adjoint accuracy (`< 1e-6`) across all 3-source Strip-Highway ingress
//! `(u_in, s_core_<t, v_T)`, `[L_4 -> M_4 -> L_5]`, `D_0` front sensory VCA, `[16..64]` `1x` `T`
//! reflections, `[1..4]` `TransportQuad`s, and `{P, Q}` pooled operators, `16,384`-frame streamed
//! chunked-BPTT vs monolithic parity (`< 1e-12`), `1`-thread vs `N`-thread `0-ULP` multi-core
//! stem sharding, and direct `HB31_LIVE` `2x` `UattLossEvaluator` (`-80 dB` `band_floor`)
//! trajectory backpropagation (`ADR-0030`, `ref[train.pipeline.isomorphism-parity]`).

use dnam_train::{
    ACTIVE_FLOOR_REL_SQ, ParallelRunnerConfig, PooledQuantizerF64, SONA_V5_CHUNK_BPTT_FRAMES,
    SonaV5EvalConfig, SonaV5EvalGrads, SonaV5ModelF64, SparseErTapF64, StereoAdjointStem,
    StereoTrainingPairs, UattLossConfig, UattLossEvaluator, UattLossWeights,
    build_dry_guide_signal, encode_v5_model_to_dnam_bin, eval_v5_model_chunked_bptt,
    eval_v5_model_forward, eval_v5_model_forward_and_bptt, eval_v5_model_uatt_trajectory,
    eval_v5_stems_parallel_0ulp,
};
use dnam_vm::bin::{DNBN_FLAG_SINGLE_INPUT, DNBN_FLAG_STEREO_OUT};
use dnam_vm::math::DefaultMathBackend;
use dnam_vm::{SonaVm, Tier};

fn build_rich_v5_model(enable_d0_front: bool, enable_q: bool, enable_opt: bool) -> SonaV5ModelF64 {
    let mut m = SonaV5ModelF64::new(48_000.0);
    m.oversample_factor = 2;
    m.header_flags = DNBN_FLAG_STEREO_OUT;
    m.tier_gain_trim = [0.95, 1.02, 0.98, 1.05];
    m.g_di_lr = [0.18, -0.14];

    for s in 0..8 {
        let sf = (s as f64) + 1.0;
        let st = &mut m.strips[s];
        st.w_in_mid = [0.45, -0.30, 0.22, 0.35];
        st.w_in_side = [0.15, 0.25, -0.20, 0.12];
        if s >= 1 {
            st.w_hwy_mid = [0.35, -0.22, 0.18, 0.25];
            st.w_hwy_side = [0.14, 0.18, -0.15, 0.10];
        }
        if enable_opt {
            st.w_vt_mid = [0.22, -0.16, 0.14, 0.18];
            st.w_vt_side = [0.10, 0.12, -0.09, 0.08];
        }
        st.post_s3_b_modal = [0.90, 1.05, 0.95, 1.10, 0.92, 1.04, 0.96, 1.08];
        for l_idx in 0..6 {
            st.stages_l[l_idx].log2_fc_hz = [
                7.2 + 0.18 * (l_idx as f64),
                9.1 + 0.14 * (l_idx as f64),
                10.8 + 0.09 * (l_idx as f64),
                12.1 - 0.08 * (l_idx as f64),
            ];
            st.stages_l[l_idx].k = [0.55, 0.80, 1.15, 0.65];
            st.stages_l[l_idx].env_w_g = [0.35, -0.25, 0.20, -0.15];
            st.stages_l[l_idx].p_w_g = [0.22, -0.18, 0.14, 0.25];
            st.stages_l[l_idx].env_w_k = [0.40, 0.25, 0.30, 0.15];
            st.stages_l[l_idx].c_lp = [0.55, 0.45, 0.35, 0.50];
            st.stages_l[l_idx].c_bp = [0.25, -0.20, 0.30, -0.15];
            st.stages_l[l_idx].c_u = [0.20, 0.30, 0.15, 0.25];
        }
        for m_idx in 0..5 {
            st.stages_m[m_idx].cols = [
                [0.85, 0.12, -0.08, 0.05],
                [-0.10, 0.80, 0.14, -0.06],
                [0.07, -0.11, 0.82, 0.09],
                [-0.05, 0.08, -0.12, 0.88],
            ];
            st.stages_m[m_idx].ms_couple = 0.20 + 0.04 * (m_idx as f64);
        }
        for c in 0..4 {
            st.stages_d[c].tau_atk_inv_hz = [120.0, 200.0, 320.0, 480.0];
            st.stages_d[c].tau_rel_inv_hz = if c == 3 {
                [0.0, 80.0, 110.0, 140.0]
            } else {
                [65.0, 95.0, 140.0, 210.0]
            };
            st.stages_d[c].beta_signed = [0.25, -0.20, 0.15, -0.10];
            st.stages_d[c].beta_rect = [0.65, 0.50, 0.75, 0.40];
            st.stages_d[c].stereo_link = [0.35, 0.50, 0.25, 0.60];
            st.stages_d[c].vca_theta_lin = [0.12, 0.18, 0.08, 0.22];
            st.stages_d[c].vca_c_knee = [0.15, 0.20, 0.12, 0.25];
            st.stages_d[c].vca_l_scale = [0.45, 0.55, 0.35, 0.60];
            st.stages_d[c].vca_slope = [-0.55, -0.40, 0.30, -0.65];
            st.stages_d[c].vca_b_makeup = [0.10, -0.08, 0.15, 0.05];
            st.stages_d[c].w_p = [0.30, -0.25, 0.20, -0.15];
            st.stages_d[c].b_dyn = [0.06, -0.04, 0.05, -0.03];

            st.stages_s[c].drive = [1.8, 2.4, 1.2, 1.6];
            st.stages_s[c].g_even = [0.18, -0.14, 0.22, -0.12];
            st.stages_s[c].wf_mix = [0.35, 0.25, 0.45, 0.15];
            st.stages_s[c].lin_mix = [0.20, 0.30, 0.15, 0.25];
        }
        let inv = 0.25 / sf;
        for f in 0..28 {
            st.w_ro_lr[0][f] = inv * (((f as f64) * 0.37 + sf).sin());
            st.w_ro_lr[1][f] = inv * (((f as f64) * 0.53 - sf).cos());
        }
    }

    for e in 0..64 {
        m.t_reflections[e] = SparseErTapF64 {
            delay_samples_48k: 6.375 + 3.25 * (e as f64),
            gain_l: 0.014 * ((e as f64) * 0.5).cos(),
            gain_r: -0.012 * ((e as f64) * 0.7).sin(),
            damp_log2_fc_hz: 11.4,
        };
    }

    m.pooled_p.crossbar_op_gains = [0.65, 0.0];
    m.pooled_p.phasor_freq_hz = [2.5, 4.25, 1.75, 6.0];
    m.pooled_p.phasor_stereo_phase = [0.45, -0.55, 0.30, 0.80];
    m.pooled_p.carrier_basis_w = [
        [0.35, -0.20, 0.25, 0.15],
        [-0.15, 0.30, 0.20, -0.25],
        [0.28, 0.18, -0.22, 0.24],
    ];

    if enable_d0_front {
        m.temporal_route.sense_in_l = [0.55, 0.30, -0.20, 0.15];
        m.temporal_route.sense_in_r = [0.45, 0.25, -0.15, 0.10];
        m.temporal_route.sense_vca_params = [0.06, 0.14, -2.8, 0.42, 0.08, 45.0];
    }

    if enable_q {
        m.pooled_q = PooledQuantizerF64 {
            gamma_bc: 0.45,
            zoh_rate_hz: 18_000.0,
            beta_q: 3.25,
            kappa_h: 0.40,
            pre_mix: 0.30,
            post_mix: 0.25,
        };
    }

    if enable_opt {
        m.temporal_route.quad_uin_send = 0.35;
        for q in 0..4 {
            m.transport_quads[q].delay_samples = [46.25, 54.5, 62.75, 71.0];
            m.transport_quads[q].g_loop = 0.36;
            m.transport_quads[q].damp_pole = 0.35;
            m.transport_quads[q].input_gains = [0.22, -0.18, 0.15, 0.12];
            m.transport_quads[q].wet_tap_l = [0.25, -0.12, 0.18, 0.08];
            m.transport_quads[q].wet_tap_r = [-0.10, 0.24, -0.14, 0.16];
            m.transport_quads[q].fb_psi = 0.25;
            m.transport_quads[q].scat_psi = 0.18;
            m.transport_quads[q].lfo_rate_hz = 1.5;
            m.transport_quads[q].lfo_depths = [1.5, 1.0, 2.0, 0.75];
            m.temporal_route.opt_to_lr[q * 4] = [0.12, -0.08];
            m.temporal_route.opt_to_lr[q * 4 + 1] = [-0.07, 0.14];
        }
    }
    m
}

fn gen_stereo_excitation(n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut l = Vec::with_capacity(n);
    let mut r = Vec::with_capacity(n);
    for t in 0..n {
        let tf = t as f64;
        l.push(0.45 * (tf * 0.11).sin() + 0.25 * (tf * 0.29 + 0.4).cos());
        r.push(0.40 * (tf * 0.17 + 0.7).cos() - 0.22 * (tf * 0.31).sin());
    }
    (l, r)
}

#[test]
fn test_sona_v5_model_forward_vs_sona_vm_parity_all_tiers_and_mono_4lane() {
    let n = 256_usize;
    let (in_l, in_r) = gen_stereo_excitation(n);
    let in_l_f32: Vec<f32> = in_l.iter().map(|&v| v as f32).collect();
    let in_r_f32: Vec<f32> = in_r.iter().map(|&v| v as f32).collect();

    // 1. Progressive Strip-Highway SonaV5ModelF64 <-> SonaVm parity:
    //    (a) strips [L_4 -> M_4 -> L_5] + Strip-Highway s_core_<t + PooledBusP + HB31_LIVE 2x + T_refl + G_di,
    //    (b) + Front 1x D_0 sensory VCA,
    //    (c) + Op-T TransportQuads (ext_f32 + tier-causal v_T -> Strip) across all 4 tiers.
    for (label, en_d0, en_opt) in [
        ("core_highway_and_t_refl", false, false),
        ("with_front_d0", true, false),
        ("full_with_opt_and_vt", true, true),
    ] {
        let mut model = build_rich_v5_model(en_d0, false, en_opt);
        for q in 0..4 {
            model.transport_quads[q].ext_f32 = en_opt;
        }
        model.snap_to_v5_wire_precision();

        let tiers: &[Tier] = if en_opt {
            &[Tier::Lite, Tier::Full, Tier::Pro, Tier::Ultra]
        } else {
            &[Tier::Lite, Tier::Full]
        };
        for &tier in tiers {
            let bin = encode_v5_model_to_dnam_bin(&model, tier).expect("encode dnam-bin");
            let mut vm = SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(&bin, tier, 48_000.0)
                .expect("vm");
            let mut vm_l = vec![0.0_f32; n];
            let mut vm_r = vec![0.0_f32; n];
            vm.process_block(&in_l_f32, &in_r_f32, &mut vm_l, &mut vm_r)
                .expect("vm block");

            let cfg = SonaV5EvalConfig {
                tier,
                sample_rate_hz: 48_000.0,
                oversample_factor: 2,
                ..SonaV5EvalConfig::default()
            };
            let fwd = eval_v5_model_forward(&model, &in_l, &in_r, &cfg).expect("fwd");
            assert!(!fwd.used_mono_4lane);

            let mut max_diff = 0.0_f64;
            let mut energy = 0.0_f64;
            for t in 0..n {
                max_diff = max_diff
                    .max((fwd.out_l[t] - f64::from(vm_l[t])).abs())
                    .max((fwd.out_r[t] - f64::from(vm_r[t])).abs());
                energy += fwd.out_l[t] * fwd.out_l[t] + fwd.out_r[t] * fwd.out_r[t];
            }
            assert!(energy > 1.0e-2, "{label}/{tier:?} produced silent output");
            assert!(
                max_diff < 5.0e-3,
                "SonaV5ModelF64 <-> SonaVm parity mismatch at {label}/{tier:?}: max_diff={max_diff}"
            );
        }
    }

    // 2. 1->1 mono fast path: 0-ULP vs stereo path AND tight parity against SonaVm mono path.
    let mut mono_m = SonaV5ModelF64::new(48_000.0);
    mono_m.header_flags = DNBN_FLAG_SINGLE_INPUT;
    mono_m.g_di_lr = [0.2, 0.2];
    mono_m.strips[0].w_in_mid = [0.5, -0.25, 0.3, 0.2];
    mono_m.strips[0].stages_s[0].drive = [1.5, 2.0, 1.0, 1.25];
    mono_m.strips[0].w_ro_lr[0][0] = 0.4;
    mono_m.strips[0].w_ro_lr[1][0] = 0.4;
    mono_m.strips[0].w_ro_lr[0][16] = 0.3;
    mono_m.strips[0].w_ro_lr[1][16] = 0.3;
    mono_m.strips[1].w_hwy_mid = [0.4, 0.25, -0.15, 0.2];
    mono_m.strips[1].w_ro_lr[0][16] = 0.25;
    mono_m.strips[1].w_ro_lr[1][16] = 0.25;
    mono_m.t_reflections[0] = SparseErTapF64 {
        delay_samples_48k: 16.0,
        gain_l: 0.08,
        gain_r: 0.08,
        damp_log2_fc_hz: 11.0,
    };
    mono_m.snap_to_v5_wire_precision();

    let cfg_mono = SonaV5EvalConfig {
        tier: Tier::Full,
        allow_mono_4lane: true,
        ..SonaV5EvalConfig::default()
    };
    let cfg_st = SonaV5EvalConfig {
        allow_mono_4lane: false,
        ..cfg_mono
    };
    let f_mono = eval_v5_model_forward(&mono_m, &in_l, &in_l, &cfg_mono).expect("mono fwd");
    let f_st = eval_v5_model_forward(&mono_m, &in_l, &in_l, &cfg_st).expect("stereo fwd");
    assert!(f_mono.used_mono_4lane);
    assert!(!f_st.used_mono_4lane);
    for t in 0..n {
        assert_eq!(f_mono.out_l[t].to_bits(), f_st.out_l[t].to_bits());
        assert_eq!(f_mono.out_r[t].to_bits(), f_st.out_r[t].to_bits());
    }
    let bin = encode_v5_model_to_dnam_bin(&mono_m, Tier::Full).expect("mono bin");
    let mut vm =
        SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(&bin, Tier::Full, 48_000.0).expect("vm");
    let mut vm_l = vec![0.0_f32; n];
    let mut vm_r = vec![0.0_f32; n];
    vm.process_block(&in_l_f32, &in_l_f32, &mut vm_l, &mut vm_r)
        .expect("vm mono");
    let max_mono_vm = (0..n)
        .map(|t| (f_mono.out_l[t] - f64::from(vm_l[t])).abs())
        .fold(0.0_f64, f64::max);
    assert!(max_mono_vm < 5.0e-4, "mono VM diff={max_mono_vm}");
}

#[test]
fn test_sona_v5_central_fd_all_operator_families_rel_err_below_1e6() {
    let n = 160_usize;
    let (in_l, in_r) = gen_stereo_excitation(n);
    let adj_l: Vec<f64> = (0..n).map(|t| ((t as f64) * 0.13).cos()).collect();
    let adj_r: Vec<f64> = (0..n).map(|t| -0.8 * ((t as f64) * 0.19).sin()).collect();

    // Part A: All smooth Strip-Highway operators (Tier::Full so Strip 1 exercises `w_hwy_*`
    // `s_core_<t`, tier-causal `w_vt_*` `v_T`, `[L_4 -> M_4 -> L_5]`, `post_s3_b_modal`,
    // `t_reflections`, Front `D_0`, `quad_uin_send`, `Pooled P`, `TransportQuads`) checked `< 1e-6`.
    let model = build_rich_v5_model(true, false, true);
    let cfg = SonaV5EvalConfig {
        tier: Tier::Full,
        sample_rate_hz: 48_000.0,
        oversample_factor: 2,
        chunk_frames: 64, // multi-chunk across 3 chunks!
        t_refl_gain: 0.92,
        wet_scale: 0.85,
        g_strip: [0.92, 0.88, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        slot31_lr: [1.0, 1.0],
        allow_mono_4lane: false,
        pss_period_frames: None,
    };

    let bptt =
        eval_v5_model_chunked_bptt(&model, &in_l, &in_r, &adj_l, &adj_r, &cfg).expect("bptt");
    assert_eq!(bptt.num_chunks, 3);

    let eval_obj = |m: &SonaV5ModelF64, c: &SonaV5EvalConfig| -> f64 {
        let out = eval_v5_model_forward(m, &in_l, &in_r, c).expect("fd fwd");
        (0..n)
            .map(|t| out.out_l[t] * adj_l[t] + out.out_r[t] * adj_r[t])
            .sum()
    };

    let eps = 1.0e-5_f64;
    let mut worst_rel = 0.0_f64;
    let mut check_fd =
        |name: &str, ana: f64, mutate: &dyn Fn(&mut SonaV5ModelF64, &mut SonaV5EvalConfig, f64)| {
            let mut mp = model.clone();
            let mut cp = cfg;
            mutate(&mut mp, &mut cp, eps);
            let mut mm = model.clone();
            let mut cm = cfg;
            mutate(&mut mm, &mut cm, -eps);
            let fd = (eval_obj(&mp, &cp) - eval_obj(&mm, &cm)) / (2.0 * eps);
            let scale = ana.abs().max(fd.abs()).max(1.0e-3);
            let rel = (ana - fd).abs() / scale;
            worst_rel = worst_rel.max(rel);
            assert!(
                rel < 1.0e-6,
                "central-FD failed for {name}: ana={ana:.12e} fd={fd:.12e} rel={rel:.3e}"
            );
        };

    let g = &bptt.grads;
    // Strip 0 & Strip 1 causal 3-source Strip-Highway ingress, readout, g_strip
    check_fd("w_in_mid[0]", g.strips[0].w_in_mid[0], &|m, _, d| {
        m.strips[0].w_in_mid[0] += d
    });
    check_fd("w_in_side[1]", g.strips[0].w_in_side[1], &|m, _, d| {
        m.strips[0].w_in_side[1] += d
    });
    check_fd("s1.w_hwy_mid[0]", g.strips[1].w_hwy_mid[0], &|m, _, d| {
        m.strips[1].w_hwy_mid[0] += d
    });
    check_fd("s1.w_hwy_side[1]", g.strips[1].w_hwy_side[1], &|m, _, d| {
        m.strips[1].w_hwy_side[1] += d
    });
    check_fd("s0.w_vt_mid[0]", g.strips[0].w_vt_mid[0], &|m, _, d| {
        m.strips[0].w_vt_mid[0] += d
    });
    check_fd("s1.w_vt_side[1]", g.strips[1].w_vt_side[1], &|m, _, d| {
        m.strips[1].w_vt_side[1] += d
    });
    check_fd("g_strip[0]", g.strips[0].g_strip, &|_, c, d| {
        c.g_strip[0] += d
    });
    check_fd("g_strip[1]", g.strips[1].g_strip, &|_, c, d| {
        c.g_strip[1] += d
    });
    check_fd(
        "w_ro_lr[0][1] (L2)",
        g.strips[0].w_ro_lr[0][1],
        &|m, _, d| m.strips[0].w_ro_lr[0][1] += d,
    );
    check_fd(
        "w_ro_lr[0][11] (L4)",
        g.strips[0].w_ro_lr[0][11],
        &|m, _, d| m.strips[0].w_ro_lr[0][11] += d,
    );
    check_fd(
        "w_ro_lr[1][21] (L5)",
        g.strips[0].w_ro_lr[1][21],
        &|m, _, d| m.strips[0].w_ro_lr[1][21] += d,
    );
    check_fd(
        "w_ro_lr[0][26] (L5 HP)",
        g.strips[0].w_ro_lr[0][26],
        &|m, _, d| m.strips[0].w_ro_lr[0][26] += d,
    );

    // Atom L (stages 1, 4, & 5)
    check_fd(
        "L1.log2_fc[0]",
        g.strips[0].stages_l[1].log2_fc_hz[0],
        &|m, _, d| m.strips[0].stages_l[1].log2_fc_hz[0] += d,
    );
    check_fd("L1.k[1]", g.strips[0].stages_l[1].k[1], &|m, _, d| {
        m.strips[0].stages_l[1].k[1] += d
    });
    check_fd(
        "L1.env_w_g[0]",
        g.strips[0].stages_l[1].env_w_g[0],
        &|m, _, d| m.strips[0].stages_l[1].env_w_g[0] += d,
    );
    check_fd(
        "L1.p_w_g[2]",
        g.strips[0].stages_l[1].p_w_g[2],
        &|m, _, d| m.strips[0].stages_l[1].p_w_g[2] += d,
    );
    check_fd(
        "L1.env_w_k[0]",
        g.strips[0].stages_l[1].env_w_k[0],
        &|m, _, d| m.strips[0].stages_l[1].env_w_k[0] += d,
    );
    check_fd("L1.c_lp[0]", g.strips[0].stages_l[1].c_lp[0], &|m, _, d| {
        m.strips[0].stages_l[1].c_lp[0] += d
    });
    check_fd("L1.c_bp[1]", g.strips[0].stages_l[1].c_bp[1], &|m, _, d| {
        m.strips[0].stages_l[1].c_bp[1] += d
    });
    check_fd("L1.c_u[2]", g.strips[0].stages_l[1].c_u[2], &|m, _, d| {
        m.strips[0].stages_l[1].c_u[2] += d
    });
    check_fd(
        "L4.log2_fc[3]",
        g.strips[0].stages_l[4].log2_fc_hz[3],
        &|m, _, d| m.strips[0].stages_l[4].log2_fc_hz[3] += d,
    );
    check_fd("L4.c_bp[0]", g.strips[0].stages_l[4].c_bp[0], &|m, _, d| {
        m.strips[0].stages_l[4].c_bp[0] += d
    });
    check_fd(
        "L5.log2_fc[2]",
        g.strips[0].stages_l[5].log2_fc_hz[2],
        &|m, _, d| m.strips[0].stages_l[5].log2_fc_hz[2] += d,
    );
    check_fd("L5.k[0]", g.strips[0].stages_l[5].k[0], &|m, _, d| {
        m.strips[0].stages_l[5].k[0] += d
    });

    // Atom M (including post-clip M_4!)
    check_fd(
        "M0.cols[1][2]",
        g.strips[0].stages_m[0].cols[1][2],
        &|m, _, d| m.strips[0].stages_m[0].cols[1][2] += d,
    );
    check_fd(
        "M1.ms_couple",
        g.strips[0].stages_m[1].ms_couple,
        &|m, _, d| m.strips[0].stages_m[1].ms_couple += d,
    );
    check_fd(
        "M4.cols[0][2]",
        g.strips[0].stages_m[4].cols[0][2],
        &|m, _, d| m.strips[0].stages_m[4].cols[0][2] += d,
    );
    check_fd(
        "M4.ms_couple",
        g.strips[0].stages_m[4].ms_couple,
        &|m, _, d| m.strips[0].stages_m[4].ms_couple += d,
    );

    // Atom D & Atom S
    check_fd(
        "D0.tau_rel[0]",
        g.strips[0].stages_d[0].tau_rel_inv_hz[0],
        &|m, _, d| m.strips[0].stages_d[0].tau_rel_inv_hz[0] += d,
    );
    check_fd(
        "D3.tau_atk[0]",
        g.strips[0].stages_d[3].tau_atk_inv_hz[0],
        &|m, _, d| m.strips[0].stages_d[3].tau_atk_inv_hz[0] += d,
    );
    check_fd(
        "D0.vca_slope[0]",
        g.strips[0].stages_d[0].vca_slope[0],
        &|m, _, d| m.strips[0].stages_d[0].vca_slope[0] += d,
    );
    check_fd(
        "S0.drive[0]",
        g.strips[0].stages_s[0].drive[0],
        &|m, _, d| m.strips[0].stages_s[0].drive[0] += d,
    );
    check_fd(
        "S0.g_even[1]",
        g.strips[0].stages_s[0].g_even[1],
        &|m, _, d| m.strips[0].stages_s[0].g_even[1] += d,
    );
    check_fd(
        "S0.wf_mix[0]",
        g.strips[0].stages_s[0].wf_mix[0],
        &|m, _, d| m.strips[0].stages_s[0].wf_mix[0] += d,
    );
    check_fd(
        "S0.lin_mix[2]",
        g.strips[0].stages_s[0].lin_mix[2],
        &|m, _, d| m.strips[0].stages_s[0].lin_mix[2] += d,
    );

    // Unified 1x T reflections, G_di, tier_gain_trim, Front D0, PooledBusP, TransportQuads
    check_fd("G_di[0]", g.g_di_lr[0], &|m, _, d| m.g_di_lr[0] += d);
    check_fd("tier_gain_trim", g.tier_gain_trim, &|m, _, d| {
        m.tier_gain_trim[1] += d
    });
    check_fd("t_refl_gain", g.d_t_refl_gain, &|_, c, d| {
        c.t_refl_gain += d
    });
    check_fd(
        "TRefl[0].delay",
        g.t_reflections[0].delay_samples_48k,
        &|m, _, d| m.t_reflections[0].delay_samples_48k += d,
    );
    check_fd("TRefl[0].gain_l", g.t_reflections[0].gain_l, &|m, _, d| {
        m.t_reflections[0].gain_l += d
    });
    check_fd(
        "TRefl[16].damp",
        g.t_reflections[16].damp_log2_fc_hz,
        &|m, _, d| m.t_reflections[16].damp_log2_fc_hz += d,
    );
    check_fd(
        "D0Front.sense_in_l[0]",
        g.d0_front.d_sense_in_l[0],
        &|m, _, d| m.temporal_route.sense_in_l[0] += d,
    );
    check_fd(
        "D0Front.slope",
        g.d0_front.d_sense_vca_params[3],
        &|m, _, d| m.temporal_route.sense_vca_params[3] += d,
    );
    check_fd("quad_uin_send", g.d_quad_uin_send, &|m, _, d| {
        m.temporal_route.quad_uin_send += d
    });
    check_fd("opt_to_lr[0][0]", g.d_opt_to_lr[0][0], &|m, _, d| {
        m.temporal_route.opt_to_lr[0][0] += d
    });
    check_fd("PooledP.op_p_gain", g.pooled_p.d_op_p_gain, &|m, _, d| {
        m.pooled_p.crossbar_op_gains[0] += d
    });
    check_fd(
        "PooledP.basis_w[0][1]",
        g.pooled_p.d_carrier_basis_w[0][1],
        &|m, _, d| m.pooled_p.carrier_basis_w[0][1] += d,
    );
    check_fd("wet_scale", g.d_wet_scale, &|_, c, d| c.wet_scale += d);
    check_fd("OpT0.g_loop", g.transport_quads[0].d_g_loop, &|m, _, d| {
        m.transport_quads[0].g_loop += d
    });
    check_fd(
        "OpT0.delay[0]",
        g.transport_quads[0].d_delay_samples[0],
        &|m, _, d| m.transport_quads[0].delay_samples[0] += d,
    );
    check_fd(
        "OpT1.wet_tap_l[0]",
        g.transport_quads[1].d_wet_tap_l[0],
        &|m, _, d| m.transport_quads[1].wet_tap_l[0] += d,
    );

    // Part B: PooledQ (pre & post quantizer + ZOH) checked at eps = 1e-7.
    let q_model = build_rich_v5_model(false, true, false);
    let q_bptt =
        eval_v5_model_chunked_bptt(&q_model, &in_l, &in_r, &adj_l, &adj_r, &cfg).expect("q bptt");
    let qg = &q_bptt.grads;
    let q_eps = 1.0e-6_f64;
    let mut check_q =
        |name: &str, ana: f64, step: f64, mutate: &dyn Fn(&mut SonaV5ModelF64, f64)| {
            let mut mp = q_model.clone();
            mutate(&mut mp, step);
            let mut mm = q_model.clone();
            mutate(&mut mm, -step);
            let op = eval_v5_model_forward(&mp, &in_l, &in_r, &cfg).expect("fd+ fwd");
            let om = eval_v5_model_forward(&mm, &in_l, &in_r, &cfg).expect("fd- fwd");
            let diff_sum: f64 = (0..n)
                .map(|t| {
                    (op.out_l[t] - om.out_l[t]) * adj_l[t] + (op.out_r[t] - om.out_r[t]) * adj_r[t]
                })
                .sum();
            let fd = diff_sum / (2.0 * step);
            let scale = ana.abs().max(fd.abs()).max(1.0e-3);
            let rel = (ana - fd).abs() / scale;
            worst_rel = worst_rel.max(rel);
            assert!(
                rel < 1.0e-6,
                "central-FD failed for {name}: ana={ana:.12e} fd={fd:.12e} rel={rel:.3e}"
            );
        };
    check_q("PooledQ.pre_mix", qg.d_q_pre_mix, q_eps, &|m, d| {
        m.pooled_q.pre_mix += d
    });
    check_q("PooledQ.post_mix", qg.d_q_post_mix, q_eps, &|m, d| {
        m.pooled_q.post_mix += d
    });
    check_q(
        "PooledQ.gamma_bc",
        qg.d_pooled_q.d_gamma_bc,
        q_eps,
        &|m, d| m.pooled_q.gamma_bc += d,
    );
    check_q(
        "PooledQ.kappa_h",
        qg.d_pooled_q.d_kappa_h,
        q_eps,
        &|m, d| m.pooled_q.kappa_h += d,
    );
    check_q(
        "PooledQ.zoh_rate_hz",
        qg.d_q_zoh_rate_hz,
        1.0e-2,
        &|m, d| m.pooled_q.zoh_rate_hz += d,
    );
    check_q("PooledQ.beta_q", qg.d_pooled_q.d_beta_q, 1.0e-7, &|m, d| {
        m.pooled_q.beta_q += d
    });

    assert!(worst_rel < 1.0e-6, "worst central-FD rel_err={worst_rel}");
}

fn max_grad_diff(a: &SonaV5EvalGrads, b: &SonaV5EvalGrads) -> f64 {
    let mut m = (a.tier_gain_trim - b.tier_gain_trim)
        .abs()
        .max((a.g_di_lr[0] - b.g_di_lr[0]).abs())
        .max((a.g_di_lr[1] - b.g_di_lr[1]).abs())
        .max((a.d_t_refl_gain - b.d_t_refl_gain).abs())
        .max((a.d_quad_uin_send - b.d_quad_uin_send).abs())
        .max((a.d0_front.d_sense_in_l[0] - b.d0_front.d_sense_in_l[0]).abs())
        .max((a.pooled_p.d_op_p_gain - b.pooled_p.d_op_p_gain).abs())
        .max((a.d_q_pre_mix - b.d_q_pre_mix).abs())
        .max((a.d_q_post_mix - b.d_q_post_mix).abs())
        .max((a.d_q_zoh_rate_hz - b.d_q_zoh_rate_hz).abs());
    for s in 0..8 {
        for l in 0..4 {
            m = m
                .max((a.strips[s].w_in_mid[l] - b.strips[s].w_in_mid[l]).abs())
                .max((a.strips[s].w_in_side[l] - b.strips[s].w_in_side[l]).abs())
                .max((a.strips[s].w_hwy_mid[l] - b.strips[s].w_hwy_mid[l]).abs())
                .max((a.strips[s].w_vt_mid[l] - b.strips[s].w_vt_mid[l]).abs());
        }
        for st in 0..6 {
            for l in 0..4 {
                m = m.max(
                    (a.strips[s].stages_l[st].log2_fc_hz[l]
                        - b.strips[s].stages_l[st].log2_fc_hz[l])
                        .abs(),
                );
                m = m.max((a.strips[s].stages_l[st].k[l] - b.strips[s].stages_l[st].k[l]).abs());
            }
        }
        for c in 0..4 {
            for l in 0..4 {
                m = m.max(
                    (a.strips[s].stages_d[c].vca_slope[l] - b.strips[s].stages_d[c].vca_slope[l])
                        .abs(),
                );
                m = m.max(
                    (a.strips[s].stages_s[c].drive[l] - b.strips[s].stages_s[c].drive[l]).abs(),
                );
            }
        }
        for ch in 0..2 {
            for f in 0..28 {
                m = m.max((a.strips[s].w_ro_lr[ch][f] - b.strips[s].w_ro_lr[ch][f]).abs());
            }
        }
    }
    for j in 0..64 {
        m = m.max(
            (a.t_reflections[j].delay_samples_48k - b.t_reflections[j].delay_samples_48k).abs(),
        );
        m = m.max((a.t_reflections[j].gain_l - b.t_reflections[j].gain_l).abs());
    }
    for q in 0..4 {
        m = m.max((a.transport_quads[q].d_g_loop - b.transport_quads[q].d_g_loop).abs());
        for k in 0..4 {
            m = m.max(
                (a.transport_quads[q].d_delay_samples[k] - b.transport_quads[q].d_delay_samples[k])
                    .abs(),
            );
        }
    }
    m
}

#[test]
fn test_streamed_chunked_bptt_vs_monolithic_below_1e12_including_16384_frame_chunks() {
    let n_small = 320_usize;
    let (in_l, in_r) = gen_stereo_excitation(n_small);
    let adj_l: Vec<f64> = (0..n_small).map(|t| ((t as f64) * 0.07).sin()).collect();
    let adj_r: Vec<f64> = (0..n_small).map(|t| ((t as f64) * 0.11).cos()).collect();
    let model = build_rich_v5_model(true, true, true);
    let cfg_chunk = SonaV5EvalConfig {
        tier: Tier::Full,
        chunk_frames: 80,
        ..SonaV5EvalConfig::default()
    };
    let chunked =
        eval_v5_model_chunked_bptt(&model, &in_l, &in_r, &adj_l, &adj_r, &cfg_chunk).expect("ch");
    let mono = eval_v5_model_forward_and_bptt(&model, &in_l, &in_r, &adj_l, &adj_r, &cfg_chunk)
        .expect("mono");
    assert_eq!(chunked.num_chunks, 4);
    assert_eq!(mono.num_chunks, 1);
    let diff_small = max_grad_diff(&chunked.grads, &mono.grads);
    assert!(
        diff_small < 1.0e-12,
        "4-chunk vs monolithic diff={diff_small:.3e}"
    );
    assert_eq!(chunked.out_l, mono.out_l);
    assert_eq!(chunked.out_r, mono.out_r);

    // Full 16,384-frame streamed chunked-BPTT across 2 chunks (16,384 + 512 = 16,896 frames).
    let n_stream = SONA_V5_CHUNK_BPTT_FRAMES + 512;
    let (sl, sr) = gen_stereo_excitation(n_stream);
    let sal: Vec<f64> = (0..n_stream).map(|t| ((t as f64) * 0.05).cos()).collect();
    let sar: Vec<f64> = (0..n_stream).map(|t| -((t as f64) * 0.09).sin()).collect();
    let lite_model = build_rich_v5_model(true, false, true);
    let cfg_16k = SonaV5EvalConfig {
        tier: Tier::Lite,
        chunk_frames: SONA_V5_CHUNK_BPTT_FRAMES,
        ..SonaV5EvalConfig::default()
    };
    let ch16 = eval_v5_model_chunked_bptt(&lite_model, &sl, &sr, &sal, &sar, &cfg_16k)
        .expect("16k chunked");
    let mn16 = eval_v5_model_forward_and_bptt(&lite_model, &sl, &sr, &sal, &sar, &cfg_16k)
        .expect("16k monolithic");
    assert_eq!(ch16.num_chunks, 2);
    let diff_16k = max_grad_diff(&ch16.grads, &mn16.grads);
    assert!(
        diff_16k < 1.0e-12,
        "16,384-frame chunked vs monolithic diff={diff_16k:.3e}"
    );
}

#[test]
fn test_parallel_multicore_stems_0ulp_1thread_vs_4thread_parity() {
    let model = build_rich_v5_model(true, false, true);
    let cfg = SonaV5EvalConfig {
        tier: Tier::Full,
        chunk_frames: 64,
        ..SonaV5EvalConfig::default()
    };
    let n = 128_usize;
    let owned: Vec<[Vec<f64>; 4]> = (0..6)
        .map(|k| {
            let kf = (k + 1) as f64;
            let il = (0..n)
                .map(|t| 0.3 * ((t as f64) * 0.07 * kf).sin())
                .collect();
            let ir = (0..n)
                .map(|t| 0.25 * ((t as f64) * 0.11 * kf).cos())
                .collect();
            let al = (0..n).map(|t| ((t as f64) * 0.05 + kf).cos()).collect();
            let ar = (0..n).map(|t| -((t as f64) * 0.08 + kf).sin()).collect();
            [il, ir, al, ar]
        })
        .collect();
    let refs: Vec<StereoAdjointStem<'_>> = owned
        .iter()
        .map(|[in_l, in_r, adj_l, adj_r]| StereoAdjointStem {
            in_l,
            in_r,
            adj_l,
            adj_r,
        })
        .collect();

    let r1 =
        eval_v5_stems_parallel_0ulp(&model, &refs, &cfg, ParallelRunnerConfig::single_thread())
            .expect("1-thread");
    let r4 =
        eval_v5_stems_parallel_0ulp(&model, &refs, &cfg, ParallelRunnerConfig::with_threads(4))
            .expect("4-thread");

    assert_eq!(
        r1.grads, r4.grads,
        "1-thread vs 4-thread grads must be 0-ULP"
    );
    assert_eq!(
        r1.output_energy_wide.to_f64().to_bits(),
        r4.output_energy_wide.to_f64().to_bits(),
        "Wide192 energy must be 0-ULP"
    );
    assert_eq!(r1.stem_outputs, r4.stem_outputs);
}

#[test]
fn test_direct_hb31_live_uatt_trajectory_eval_and_band_floor_80db() {
    assert!((ACTIVE_FLOOR_REL_SQ - 1.0e-8).abs() < 1.0e-18);

    let n = 1_024_usize;
    let sr = 48_000.0;
    let (in_l, in_r) = gen_stereo_excitation(n);
    let target_model = build_rich_v5_model(false, false, false);
    let cfg = SonaV5EvalConfig {
        tier: Tier::Lite,
        sample_rate_hz: sr,
        oversample_factor: 2,
        chunk_frames: SONA_V5_CHUNK_BPTT_FRAMES,
        ..SonaV5EvalConfig::default()
    };
    let target_fwd = eval_v5_model_forward(&target_model, &in_l, &in_r, &cfg).expect("target");
    let dry = build_dry_guide_signal(&in_l, &in_r, false);

    let mut uatt_eval = UattLossEvaluator::new(
        &dry,
        &target_fwd.out_l,
        &target_fwd.out_r,
        UattLossConfig {
            sample_rate_hz: sr,
            warmup: 32,
            is_stereo: true,
            ..UattLossConfig::default()
        },
    )
    .expect("uatt eval");
    let mut weights = UattLossWeights::zero();
    weights.w_ltas_erb = 1.0;
    weights.w_phase_lock = 1.0;
    weights.w_mse = 0.5;

    let mut perturbed = target_model.clone();
    perturbed.g_di_lr[0] += 0.12;
    perturbed.strips[0].w_ro_lr[0][0] *= 0.8;

    let pairs = StereoTrainingPairs {
        in_l: &in_l,
        in_r: &in_r,
        target_l: &target_fwd.out_l,
        target_r: &target_fwd.out_r,
    };
    let (bd0, bptt0) =
        eval_v5_model_uatt_trajectory(&perturbed, pairs, &mut uatt_eval, &weights, &cfg)
            .expect("uatt traj 0");
    assert!(bd0.total.is_finite() && bd0.total > 0.0);
    assert!(bptt0.grads.g_di_lr[0].abs() > 1.0e-5);

    let lr = 1.0e-3;
    perturbed.g_di_lr[0] -= lr * bptt0.grads.g_di_lr[0];
    perturbed.strips[0].w_ro_lr[0][0] -= lr * bptt0.grads.strips[0].w_ro_lr[0][0];
    let (bd1, _) = eval_v5_model_uatt_trajectory(&perturbed, pairs, &mut uatt_eval, &weights, &cfg)
        .expect("uatt traj 1");
    assert!(
        bd1.total < bd0.total,
        "UATT gradient step did not reduce loss: before={} after={}",
        bd0.total,
        bd1.total
    );
}
