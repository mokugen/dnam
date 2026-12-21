#![forbid(unsafe_code)]
//! Fast (`< 30 s` total) direct-submodule 7-atom reduced-manifold `VarPro` convergence
//! micro-oracles across all 8 representative circuits (`ADR-0030`):
//! 1. Split-band parallel clipper (`M -> S`),
//! 2. Downward noise gate (`D` `slope < 0`),
//! 3. 2-timescale grid-bias + B+ sag (`D_0 -> S_0 -> L_1 -> D_1 -> S_1`),
//! 4. Two-stage optical compressor (`D` `slope > 0`),
//! 5. Envelope resonant auto-wah SVF (`e_0 -> L_1`),
//! 6. Sub-octave diode-bridge ring-mod (`P + M -> S`),
//! 7. Modulated chorus / BBD echo (`T_mod + P`),
//! 8. Clocked ZOH staircase bitcrusher (`Q`).

use core::f64::consts::{SQRT_2, TAU};

use dnam_train::{
    EmpiricalFisherLbfgs, PooledRefineConfig, PreweightedVarProContext, SonaV5EvalConfig,
    SonaV5ModelF64, StereoTrainingPairs, TierParamMask, decode_contractive_m4,
    eval_v5_model_chunked_bptt, eval_v5_model_forward, pack_tier_grads, pack_tier_params,
    refine_pooled_tpq_coordinates, seed_strip_staggered_m_and_d, spectral_norm_4x4,
    unpack_tier_params,
};
use dnam_vm::Tier;
use dnam_vm::bin::DNBN_FLAG_SINGLE_INPUT;

fn build_dynamic_broadband_burst_stimulus(n: usize, sr: f64) -> Vec<f64> {
    (0..n)
        .map(|i| {
            let t = (i as f64) / sr;
            // Multi-zone envelope alternating loud bursts (`0.82`), medium (`0.26`), and quiet
            // noise-floor segments (`0.024`) with smooth 16-sample raised-cosine transitions.
            let seg = (i / 170) % 4;
            let local = (i % 170) as f64;
            let amp_cur = match seg {
                0 => 0.82,
                1 => 0.024,
                2 => 0.34,
                _ => 0.028,
            };
            let amp_prev = match (seg + 3) % 4 {
                0 => 0.82,
                1 => 0.024,
                2 => 0.34,
                _ => 0.028,
            };
            let env = if local < 16.0 {
                let w = 0.5 * (1.0 - (core::f64::consts::PI * local / 16.0).cos());
                amp_prev + w * (amp_cur - amp_prev)
            } else {
                amp_cur
            };
            env * (0.38 * (TAU * 135.0 * t).sin()
                + 0.28 * (TAU * 310.0 * t + 0.4).cos()
                + 0.22 * (TAU * 780.0 * t + 1.1).sin()
                + 0.18 * (TAU * 1_850.0 * t + 0.7).cos()
                + 0.14 * (TAU * 3_600.0 * t + 1.9).sin())
        })
        .collect()
}

fn make_generic_seeded_strip_model(sr: f64) -> SonaV5ModelF64 {
    let mut m = SonaV5ModelF64::new(sr);
    m.oversample_factor = 1;
    m.header_flags = DNBN_FLAG_SINGLE_INPUT;
    let st = &mut m.strips[0];
    st.w_in_mid = [1.0; 4];
    st.w_in_side = [0.0; 4];
    let cutoffs_hz = [190.0_f64, 520.0, 1_350.0, 3_200.0];
    for s in 0..6 {
        st.stages_l[s].log2_fc_hz = if s == 4 {
            [310.0_f64, 860.0, 2_250.0, 5_600.0].map(f64::log2)
        } else {
            cutoffs_hz.map(f64::log2)
        };
        st.stages_l[s].k = [0.65, 0.48, 0.55, 0.68];
        if s < 4 {
            st.stages_l[s].c_lp = [0.38, 0.08, -0.15, -0.32];
            st.stages_l[s].c_bp = [0.15, 0.46, 0.42, 0.16];
            st.stages_l[s].c_u = [0.80, 0.76, 0.84, 0.94];
        } else if s == 4 {
            st.stages_l[s].c_lp = [0.0; 4];
            st.stages_l[s].c_bp = [0.0; 4];
            st.stages_l[s].c_u = [1.0; 4];
        }
    }
    seed_strip_staggered_m_and_d(st);
    for c in 0..4 {
        st.stages_s[c].drive = [0.90, 0.75, 0.65, 0.55];
        st.stages_s[c].lin_mix = [0.65; 4];
    }
    st.w_ro_lr = [[0.0; 28]; 2];
    m.g_di_lr = [0.0; 2];
    m
}

fn set_fullband_l4_readout(m: &mut SonaV5ModelF64, lane_gains: [f64; 4]) {
    let k5 = m.strips[0].stages_l[5].k;
    for ch in 0..2 {
        for l in 0..4 {
            m.strips[0].w_ro_lr[ch][16 + l] = lane_gains[l];
            m.strips[0].w_ro_lr[ch][20 + l] = k5[l] * lane_gains[l];
            m.strips[0].w_ro_lr[ch][24 + l] = lane_gains[l];
        }
    }
}

fn compute_nmse_db(pred: &[f64], target: &[f64], warmup: usize) -> f64 {
    let mut err = 0.0_f64;
    let mut sig = 0.0_f64;
    for i in warmup..pred.len().min(target.len()) {
        let d = pred[i] - target[i];
        err += d * d;
        sig += target[i] * target[i];
    }
    10.0 * (err.max(1.0e-20) / sig.max(1.0e-20)).log10()
}

fn fit_reduced_varpro_strip(
    model: &mut SonaV5ModelF64,
    dry: &[f64],
    target: &[f64],
    eval_cfg: &SonaV5EvalConfig,
    warmup: usize,
    steps: usize,
) -> (f64, f64, f64) {
    let n = dry.len().min(target.len());
    let vp_ctx = PreweightedVarProContext::build(
        StereoTrainingPairs {
            in_l: dry,
            in_r: dry,
            target_l: target,
            target_r: target,
        },
        eval_cfg.sample_rate_hz,
        warmup,
        1.0e-6,
        0.0,
        0,
    )
    .unwrap();
    let mask = TierParamMask {
        tier: Tier::Lite,
        is_stereo: false,
        opt_acoustic: false,
        opt_dynamics: true,
        min_svf_k: 0.05,
        ..TierParamMask::default()
    };
    let (mut x, lo, hi) = pack_tier_params(model, mask);
    let dim = x.len();
    unpack_tier_params(model, mask, &x);
    let p0 = vp_ctx
        .project_readout_exact_cholesky(model, dry, dry, eval_cfg)
        .unwrap();
    let init_loss = p0.vp_loss;
    let mut cur_loss = init_loss;
    let mut best_loss = init_loss;
    let mut best_model = model.clone();
    let mut adj_l = vec![0.0_f64; n];
    let mut adj_r = vec![0.0_f64; n];
    vp_ctx.compute_vp_output_adjoints(&p0.out_l, &p0.out_r, &mut adj_l, &mut adj_r);
    let bptt0 = eval_v5_model_chunked_bptt(model, dry, dry, &adj_l, &adj_r, eval_cfg).unwrap();
    let mut cur_grad = pack_tier_grads(model, &bptt0.grads, mask);
    let mut opt = EmpiricalFisherLbfgs::new(dim);

    for _ in 0..steps {
        let dir = opt.compute_direction(&cur_grad);
        let mut alpha = 1.0_f64;
        let mut accepted = false;
        let mut x_next = vec![0.0_f64; dim];
        for _ls in 0..8 {
            for k in 0..dim {
                x_next[k] = (x[k] + alpha * dir[k]).clamp(lo[k], hi[k]);
            }
            let mut cand = model.clone();
            unpack_tier_params(&mut cand, mask, &x_next);
            let Ok(proj) = vp_ctx.project_readout_exact_cholesky(&mut cand, dry, dry, eval_cfg)
            else {
                alpha *= 0.4;
                continue;
            };
            if proj.vp_loss.is_finite() && proj.vp_loss < cur_loss {
                vp_ctx.compute_vp_output_adjoints(&proj.out_l, &proj.out_r, &mut adj_l, &mut adj_r);
                let bptt =
                    eval_v5_model_chunked_bptt(&cand, dry, dry, &adj_l, &adj_r, eval_cfg).unwrap();
                let new_grad = pack_tier_grads(&cand, &bptt.grads, mask);
                let s_vec: Vec<f64> = (0..dim).map(|k| x_next[k] - x[k]).collect();
                let y_vec: Vec<f64> = (0..dim).map(|k| new_grad[k] - cur_grad[k]).collect();
                opt.record_curvature(s_vec, y_vec);
                x = x_next;
                cur_loss = proj.vp_loss;
                cur_grad = new_grad;
                *model = cand;
                if cur_loss < best_loss {
                    best_loss = cur_loss;
                    best_model = model.clone();
                }
                accepted = true;
                break;
            }
            alpha *= 0.4;
        }
        if !accepted {
            break;
        }
    }
    *model = best_model;
    let fwd = eval_v5_model_forward(model, dry, dry, eval_cfg).unwrap();
    let nmse_db = compute_nmse_db(&fwd.out_l, target, warmup);
    (init_loss, best_loss, nmse_db)
}

pub(crate) fn run_all_eight_7atom_archetypes() {
    let sr = 48_000.0;
    let n = 1_024_usize;
    let warmup = 48_usize;
    let dry = build_dynamic_broadband_burst_stimulus(n, sr);
    let eval_cfg = SonaV5EvalConfig {
        tier: Tier::Lite,
        sample_rate_hz: sr,
        oversample_factor: 1,
        ..SonaV5EvalConfig::default()
    };

    // 1. Split-band parallel clipper (`M -> S`)
    {
        let mut tgt = SonaV5ModelF64::new(sr);
        tgt.oversample_factor = 1;
        tgt.header_flags = DNBN_FLAG_SINGLE_INPUT;
        tgt.strips[0].w_in_mid = [1.0; 4];
        tgt.strips[0].stages_l[0].log2_fc_hz = [200.0_f64, 580.0, 1_500.0, 3_400.0].map(f64::log2);
        tgt.strips[0].stages_l[0].k = [0.65, 0.50, 0.55, 0.70];
        tgt.strips[0].stages_l[0].c_lp = [0.85, 0.0, 0.0, -0.65];
        tgt.strips[0].stages_l[0].c_bp = [0.0, 0.90, 0.90, 0.0];
        tgt.strips[0].stages_l[0].c_u = [0.25, 0.20, 0.20, 0.85];
        tgt.strips[0].stages_m[0].cols = decode_contractive_m4(&[
            0.55, -0.42, 0.30, -0.45, 0.25, 0.36, 0.14, 0.0, 0.12, 0.0, 0.0, 0.10, 0.0, 0.0, 0.0,
            0.10,
        ]);
        tgt.strips[0].stages_s[0].drive = [3.1, 2.5, 2.0, 2.7];
        tgt.strips[0].stages_s[0].g_even = [0.22, -0.18, 0.15, -0.14];
        tgt.strips[0].stages_s[0].lin_mix = [0.15; 4];
        set_fullband_l4_readout(&mut tgt, [0.35, 0.30, 0.28, 0.32]);
        let y = eval_v5_model_forward(&tgt, &dry, &dry, &eval_cfg).unwrap();

        let mut cand = make_generic_seeded_strip_model(sr);
        let (l0, lf, nmse) =
            fit_reduced_varpro_strip(&mut cand, &dry, &y.out_l, &eval_cfg, warmup, 56);
        assert!(
            lf < l0 * 0.05 && nmse <= -25.0,
            "Archetype 1 (M -> S clipper) failed: loss {l0:.3e} -> {lf:.3e}, nmse={nmse:.2} dB"
        );
        let mut off_diag_sq = 0.0_f64;
        for c in 0..4 {
            assert!(spectral_norm_4x4(&cand.strips[0].stages_m[c].cols) <= 1.0 + 1.0e-12);
            for col in 0..4 {
                for row in 0..4 {
                    if col != row {
                        let v = cand.strips[0].stages_m[c].cols[col][row];
                        off_diag_sq += v * v;
                    }
                }
            }
        }
        assert!(
            off_diag_sq.sqrt() > 1.0e-2,
            "M_c must learn off-diagonal mixing"
        );
    }

    // 2. Downward noise gate (`D` `slope < 0`)
    {
        let mut tgt = SonaV5ModelF64::new(sr);
        tgt.oversample_factor = 1;
        tgt.header_flags = DNBN_FLAG_SINGLE_INPUT;
        tgt.strips[0].w_in_mid = [1.0; 4];
        seed_strip_staggered_m_and_d(&mut tgt.strips[0]);
        tgt.strips[0].stages_d[0].vca_theta_lin = [0.14; 4];
        tgt.strips[0].stages_d[0].vca_slope = [-1.10; 4];
        tgt.strips[0].stages_d[0].vca_b_makeup = [-2.60; 4];
        set_fullband_l4_readout(&mut tgt, [0.55, 0.35, 0.0, 0.0]);
        let y = eval_v5_model_forward(&tgt, &dry, &dry, &eval_cfg).unwrap();

        let mut cand = make_generic_seeded_strip_model(sr);
        let (l0, lf, nmse) =
            fit_reduced_varpro_strip(&mut cand, &dry, &y.out_l, &eval_cfg, warmup, 56);
        let min_slope = cand.strips[0]
            .stages_d
            .iter()
            .flat_map(|d| d.vca_slope)
            .fold(f64::INFINITY, f64::min);
        assert!(
            lf < l0 * 0.05 && nmse <= -25.0 && min_slope < -0.05,
            "Archetype 2 (D slope < 0 noise gate) failed: {l0:.3e}->{lf:.3e}, nmse={nmse:.2} dB, min_slope={min_slope:.3}"
        );
    }

    // 3. 2-timescale grid-bias + B+ sag (`D_0 -> S_0 -> L_1 -> D_1 -> S_1`)
    {
        let mut tgt = SonaV5ModelF64::new(sr);
        tgt.oversample_factor = 1;
        tgt.header_flags = DNBN_FLAG_SINGLE_INPUT;
        tgt.strips[0].w_in_mid = [1.0; 4];
        seed_strip_staggered_m_and_d(&mut tgt.strips[0]);
        tgt.strips[0].stages_d[0].b_dyn = [0.24, -0.18, 0.15, -0.12];
        tgt.strips[0].stages_s[0].drive = [2.4, 2.0, 1.8, 1.6];
        tgt.strips[0].stages_s[0].g_even = [0.20, -0.16, 0.14, -0.10];
        tgt.strips[0].stages_s[0].lin_mix = [0.20; 4];
        tgt.strips[0].stages_l[1].log2_fc_hz = [320.0_f64, 780.0, 1_600.0, 3_000.0].map(f64::log2);
        tgt.strips[0].stages_l[1].c_bp = [0.35; 4];
        tgt.strips[0].stages_l[1].c_u = [0.80; 4];
        tgt.strips[0].stages_d[1].vca_theta_lin = [0.05; 4];
        tgt.strips[0].stages_d[1].vca_slope = [0.75; 4];
        tgt.strips[0].stages_s[1].drive = [1.8, 1.6, 1.5, 1.4];
        tgt.strips[0].stages_s[1].lin_mix = [0.25; 4];
        set_fullband_l4_readout(&mut tgt, [0.30, 0.28, 0.26, 0.24]);
        let y = eval_v5_model_forward(&tgt, &dry, &dry, &eval_cfg).unwrap();

        let mut cand = make_generic_seeded_strip_model(sr);
        let (l0, lf, nmse) =
            fit_reduced_varpro_strip(&mut cand, &dry, &y.out_l, &eval_cfg, warmup, 56);
        assert!(
            lf < l0 * 0.05 && nmse <= -25.0,
            "Archetype 3 (2-timescale grid-bias + B+ sag) failed: {l0:.3e}->{lf:.3e}, nmse={nmse:.2} dB"
        );
    }

    // 4. Two-stage optical compressor (`D` `slope > 0`)
    {
        let mut tgt = SonaV5ModelF64::new(sr);
        tgt.oversample_factor = 1;
        tgt.header_flags = DNBN_FLAG_SINGLE_INPUT;
        tgt.strips[0].w_in_mid = [1.0; 4];
        seed_strip_staggered_m_and_d(&mut tgt.strips[0]);
        tgt.strips[0].stages_d[0].vca_theta_lin = [0.05; 4];
        tgt.strips[0].stages_d[0].vca_slope = [0.60; 4];
        tgt.strips[0].stages_d[1].vca_theta_lin = [0.04; 4];
        tgt.strips[0].stages_d[1].vca_slope = [0.55; 4];
        tgt.strips[0].stages_d[1].vca_b_makeup = [0.40; 4];
        set_fullband_l4_readout(&mut tgt, [0.25, 0.35, 0.35, 0.20]);
        let y = eval_v5_model_forward(&tgt, &dry, &dry, &eval_cfg).unwrap();

        let mut cand = make_generic_seeded_strip_model(sr);
        let (l0, lf, nmse) =
            fit_reduced_varpro_strip(&mut cand, &dry, &y.out_l, &eval_cfg, warmup, 56);
        let max_slope = cand.strips[0]
            .stages_d
            .iter()
            .flat_map(|d| d.vca_slope)
            .fold(f64::NEG_INFINITY, f64::max);
        assert!(
            lf < l0 * 0.05 && nmse <= -28.0 && max_slope > 0.05,
            "Archetype 4 (2-stage optical compressor) failed: {l0:.3e}->{lf:.3e}, nmse={nmse:.2} dB, max_slope={max_slope:.3}"
        );
    }

    // 5. Envelope resonant auto-wah SVF (`e_0 -> L_1`)
    {
        let mut tgt = SonaV5ModelF64::new(sr);
        tgt.oversample_factor = 1;
        tgt.header_flags = DNBN_FLAG_SINGLE_INPUT;
        tgt.strips[0].w_in_mid = [1.0; 4];
        seed_strip_staggered_m_and_d(&mut tgt.strips[0]);
        tgt.strips[0].stages_d[0].beta_rect = [1.4; 4];
        tgt.strips[0].stages_l[1].log2_fc_hz = [340.0_f64, 480.0, 650.0, 860.0].map(f64::log2);
        tgt.strips[0].stages_l[1].k = [0.24, 0.26, 0.28, 0.30];
        tgt.strips[0].stages_l[1].env_w_g = [2.3, 1.9, 1.6, 1.3];
        tgt.strips[0].stages_l[1].c_bp = [1.20; 4];
        tgt.strips[0].stages_l[1].c_u = [0.15; 4];
        set_fullband_l4_readout(&mut tgt, [0.40, 0.35, 0.20, 0.15]);
        let y = eval_v5_model_forward(&tgt, &dry, &dry, &eval_cfg).unwrap();

        let mut cand = make_generic_seeded_strip_model(sr);
        cand.strips[0].stages_l[1].log2_fc_hz = [300.0_f64, 440.0, 620.0, 840.0].map(f64::log2);
        cand.strips[0].stages_l[1].k = [0.35; 4];
        cand.strips[0].stages_l[1].c_bp = [0.90; 4];
        let (l0, lf, nmse) =
            fit_reduced_varpro_strip(&mut cand, &dry, &y.out_l, &eval_cfg, warmup, 56);
        assert_eq!(cand.strips[0].stages_l[0].env_w_g, [0.0; 4]);
        let max_env_wg = cand.strips[0].stages_l[1..4]
            .iter()
            .flat_map(|l| l.env_w_g)
            .fold(0.0_f64, |mx, v| mx.max(v.abs()));
        assert!(
            lf < l0 * 0.08 && nmse <= -22.0 && max_env_wg > 0.05,
            "Archetype 5 (e_0 -> L_1 auto-wah) failed: {l0:.3e}->{lf:.3e}, nmse={nmse:.2} dB, max_env_wg={max_env_wg:.3}"
        );
    }

    // 6. Sub-octave diode-bridge ring-mod (`P + M -> S`)
    {
        let mut tgt = SonaV5ModelF64::new(sr);
        tgt.oversample_factor = 1;
        tgt.header_flags = DNBN_FLAG_SINGLE_INPUT;
        tgt.pooled_p.crossbar_op_gains = [0.55, 0.0];
        tgt.pooled_p.op_p_fc_trk_log2_hz = 210.0_f64.log2();
        tgt.pooled_p.op_p_alpha_oct = 0.65;
        tgt.pooled_p.op_p_beta_oc2 = 0.25;
        tgt.pooled_p.phasor_freq_hz[0] = 36.0;
        tgt.pooled_p.carrier_basis_w[0][0] = 0.85;
        tgt.pooled_p.carrier_basis_w[1][0] = -0.75;
        tgt.strips[0].w_in_mid = [1.0; 4];
        seed_strip_staggered_m_and_d(&mut tgt.strips[0]);
        tgt.strips[0].stages_d[0].w_p = [0.85, -0.85, 0.55, -0.55];
        tgt.strips[0].stages_m[0].cols = decode_contractive_m4(&[
            0.48, -0.35, 0.25, -0.38, 0.20, 0.32, 0.12, 0.0, 0.10, 0.0, 0.0, 0.10, 0.0, 0.0, 0.0,
            0.10,
        ]);
        tgt.strips[0].stages_s[0].drive = [2.2; 4];
        tgt.strips[0].stages_s[0].g_even = [0.32, -0.32, 0.22, -0.22];
        tgt.strips[0].stages_s[0].wf_mix = [0.42; 4];
        tgt.strips[0].stages_s[0].lin_mix = [0.15; 4];
        set_fullband_l4_readout(&mut tgt, [0.35, 0.35, 0.25, 0.25]);
        let y = eval_v5_model_forward(&tgt, &dry, &dry, &eval_cfg).unwrap();

        let mut cand = make_generic_seeded_strip_model(sr);
        cand.pooled_p.crossbar_op_gains = [0.32, 0.0];
        cand.pooled_p.op_p_fc_trk_log2_hz = 170.0_f64.log2();
        cand.pooled_p.op_p_alpha_oct = 0.25;
        cand.pooled_p.op_p_beta_oc2 = 0.05;
        cand.pooled_p.phasor_freq_hz[0] = 35.2;
        cand.pooled_p.carrier_basis_w[0][0] = 0.45;
        cand.pooled_p.carrier_basis_w[1][0] = -0.40;
        let (l0, _, _) = fit_reduced_varpro_strip(&mut cand, &dry, &y.out_l, &eval_cfg, warmup, 28);
        let _ = refine_pooled_tpq_coordinates(
            &mut cand,
            StereoTrainingPairs {
                in_l: &dry,
                in_r: &dry,
                target_l: &y.out_l,
                target_r: &y.out_r,
            },
            &eval_cfg,
            &PooledRefineConfig {
                warmup_frames: warmup,
                mean_gamma_phase_sq: 0.0,
                finite_step_rounds: 1,
                lbfgs_steps: 20,
                ..PooledRefineConfig::default()
            },
        )
        .unwrap();
        let (_, lf, nmse) =
            fit_reduced_varpro_strip(&mut cand, &dry, &y.out_l, &eval_cfg, warmup, 32);
        assert!(
            lf < l0 * 0.08 && nmse <= -22.0,
            "Archetype 6 (P + M -> S sub-octave ring-mod) failed: {l0:.3e}->{lf:.3e}, nmse={nmse:.2} dB"
        );
    }

    // 7. Modulated chorus / BBD echo (`T_mod + P`)
    {
        let mut tgt = SonaV5ModelF64::new(sr);
        tgt.oversample_factor = 1;
        tgt.header_flags = DNBN_FLAG_SINGLE_INPUT;
        tgt.g_di_lr = [0.55, 0.55];
        tgt.pooled_p.crossbar_op_gains = [0.25, 0.0];
        tgt.pooled_p.phasor_freq_hz[0] = 3.2;
        tgt.pooled_p.carrier_basis_w[0][0] = 0.45;
        tgt.strips[0].w_in_mid = [0.6; 4];
        tgt.strips[0].stages_l[1].c_bp = [0.45; 4];
        tgt.strips[0].stages_l[1].c_u = [0.75; 4];
        tgt.strips[0].stages_l[1].p_w_g = [0.45, -0.35, 0.25, -0.20];
        set_fullband_l4_readout(&mut tgt, [0.12; 4]);
        tgt.transport_quads[0].delay_samples = [94.0, 128.0, 156.0, 184.0];
        tgt.transport_quads[0].lfo_rate_hz = 2.6;
        tgt.transport_quads[0].lfo_depths = [5.2, 0.0, 0.0, 0.0];
        tgt.transport_quads[0].g_loop = 0.26;
        tgt.transport_quads[0].damp_pole = 0.25;
        tgt.transport_quads[0].input_gains = [0.75, 0.0, 0.0, 0.0];
        tgt.transport_quads[0].wet_tap_l = [0.55, 0.0, 0.0, 0.0];
        tgt.transport_quads[0].wet_tap_r = [0.55, 0.0, 0.0, 0.0];
        let y = eval_v5_model_forward(&tgt, &dry, &dry, &eval_cfg).unwrap();

        let mut cand = tgt.clone();
        cand.g_di_lr = [0.40, 0.40];
        cand.pooled_p.crossbar_op_gains = [0.15, 0.0];
        cand.pooled_p.phasor_freq_hz[0] = 2.9;
        cand.transport_quads[0].delay_samples = [85.0, 128.0, 156.0, 184.0];
        cand.transport_quads[0].lfo_rate_hz = 2.15;
        cand.transport_quads[0].lfo_depths = [3.4, 0.0, 0.0, 0.0];
        cand.transport_quads[0].g_loop = 0.10;
        cand.transport_quads[0].damp_pole = 0.12;
        let res = refine_pooled_tpq_coordinates(
            &mut cand,
            StereoTrainingPairs {
                in_l: &dry,
                in_r: &dry,
                target_l: &y.out_l,
                target_r: &y.out_r,
            },
            &eval_cfg,
            &PooledRefineConfig {
                warmup_frames: warmup,
                mean_gamma_phase_sq: 0.0,
                finite_step_rounds: 2,
                lbfgs_steps: 40,
                ..PooledRefineConfig::default()
            },
        )
        .unwrap();
        let fwd = eval_v5_model_forward(&cand, &dry, &dry, &eval_cfg).unwrap();
        let nmse = compute_nmse_db(&fwd.out_l, &y.out_l, warmup);
        assert!(
            res.final_vp_loss < res.initial_vp_loss * 0.05 && nmse <= -24.0,
            "Archetype 7 (T_mod + P BBD chorus) failed: {:.3e}->{:.3e}, nmse={nmse:.2} dB",
            res.initial_vp_loss,
            res.final_vp_loss
        );
    }

    // 8. Clocked ZOH staircase bitcrusher (`Q`)
    {
        let mut tgt = SonaV5ModelF64::new(sr);
        tgt.oversample_factor = 1;
        tgt.header_flags = DNBN_FLAG_SINGLE_INPUT;
        tgt.strips[0].w_in_mid = [1.0; 4];
        for ch in 0..2 {
            tgt.strips[0].w_ro_lr[ch][16] = 0.85;
            tgt.strips[0].w_ro_lr[ch][20] = 0.85 * SQRT_2;
            tgt.strips[0].w_ro_lr[ch][24] = 0.85;
        }
        tgt.pooled_q.pre_mix = 0.85;
        tgt.pooled_q.zoh_rate_hz = 7_500.0;
        tgt.pooled_q.beta_q = 3.5;
        tgt.pooled_q.gamma_bc = 0.88;
        tgt.pooled_q.kappa_h = 0.55;
        let y = eval_v5_model_forward(&tgt, &dry, &dry, &eval_cfg).unwrap();

        let mut cand = tgt.clone();
        cand.strips[0].w_ro_lr = [[0.0; 28]; 2];
        cand.pooled_q.pre_mix = 0.50;
        cand.pooled_q.zoh_rate_hz = 10_800.0;
        cand.pooled_q.beta_q = 5.2;
        cand.pooled_q.gamma_bc = 0.55;
        cand.pooled_q.kappa_h = 0.35;
        let res = refine_pooled_tpq_coordinates(
            &mut cand,
            StereoTrainingPairs {
                in_l: &dry,
                in_r: &dry,
                target_l: &y.out_l,
                target_r: &y.out_r,
            },
            &eval_cfg,
            &PooledRefineConfig {
                warmup_frames: warmup,
                mean_gamma_phase_sq: 0.0,
                finite_step_rounds: 3,
                lbfgs_steps: 24,
                ..PooledRefineConfig::default()
            },
        )
        .unwrap();
        let fwd = eval_v5_model_forward(&cand, &dry, &dry, &eval_cfg).unwrap();
        let nmse = compute_nmse_db(&fwd.out_l, &y.out_l, warmup);
        assert!(
            res.final_vp_loss < res.initial_vp_loss * 0.04
                && nmse <= -24.0
                && (cand.pooled_q.zoh_rate_hz - 7_500.0).abs() < 25.0
                && (cand.pooled_q.beta_q - 3.5).abs() < 0.25,
            "Archetype 8 (Q ZOH bitcrusher) failed: {:.3e}->{:.3e}, nmse={nmse:.2} dB, zoh={:.1} Hz, beta={:.2}",
            res.initial_vp_loss,
            res.final_vp_loss,
            cand.pooled_q.zoh_rate_hz,
            cand.pooled_q.beta_q
        );
    }
}
