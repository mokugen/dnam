#![forbid(unsafe_code)]
//! Fast (`< 30 s`) direct-submodule integration micro-oracle suite verifying:
//! 1. Analytical Periodic Steady-State (`PSS`) 1-period boundary jump vs. multi-period settled
//!    ground truth (`< -90 dB` at `tau_rel = 1.5 s` and `< 1e-12` fixed-point residual at `10 s`),
//!    exact Implicit-Function-Theorem (`IFT`) wrap-around BPTT (`4th-order Richardson central FD
//!    < 1e-6`), and periodicity-guard fallback on incommensurate `SSM-LFO` and aperiodic bursts;
//! 2. Closed-form Jennrich `24 x 24 x 24` 3rd-order GFRF `CP/PARAFAC` (`< 1.5 ms`), multi-branch
//!    `LR4` crossover + parallel clean bypass isolation, and `1/f` Faraday transformer-iron flux
//!    integration (`25 Hz` LP -> `Play-ADAA1` -> `+6 dB/oct` differentiator);
//! 3. Series `6x6` asymmetric `Dynamic-VarPro` (`[1.5/40, 5/150, 12/400, 30/1500] ms`, downward
//!    gate clamp, stationary multisine guard), `5x5` `Hysteretic-VarPro` (`Play-ADAA1` loop
//!    recovery + zero memoryless false positives), and `< 0.3 ms` `L_1..L_3` LTV centroid ridge
//!    (`L_0` `env_w_g == env_w_k == 0`);
//! 4. Sub-`20 us` exact 1-D Wasserstein CDF optimal transport, unimodal McCann geodesic
//!    interpolation, and V-fold sweep routing into `StripLParam::Log2Fc` (`ADR-0030`, `REQ-1.6`,
//!    `verify[train.pipeline.physics-probe]`, `verify[train.pipeline.backbone-trajectory-opt]`).

#[path = "v5_pss_parafac_wasserstein_oracles/helpers.rs"]
mod helpers;

use core::f64::consts::{PI, TAU};
use std::time::Instant;

use dnam_kernels::{MAX_SHAPE_S_HYST_ETA, SOFT_RECT_EPS};
use dnam_train::solver::afars::{
    AfarsControlMeta, AfarsControlStem, CircuitUnionBoardConfig, SweepWindowSlice,
    analyze_vfold_sweep_pole_transport, build_simo_circuit_union_board,
    compute_wasserstein_transport_1d, eval_monge_quantile_transport_1d,
    interpolate_wasserstein_geodesic_1d, route_controls_from_audio_observables,
};
use dnam_train::solver::booster::seeding::{
    DYNAMIC_VARPRO_GATE_MAX_PEAK_OCT, DynamicVarProConfig, HarmonicVarProConfig,
    LtvCentroidRidgeConfig, STAGGERED_D_TAU_ATK_SECONDS, STAGGERED_D_TAU_REL_SECONDS,
    seed_strip_dynamic_varpro, seed_strip_harmonic_varpro, seed_strip_ltv_centroid_ridge,
};
use dnam_train::solver::booster::{set_strip_unity_passthrough, spectral_norm_4x4};
use dnam_train::solver::eval::{
    PssEligibility, PssFallbackReason, SonaV5EvalConfig, check_pss_periodicity_guard,
    eval_v5_model_forward, eval_v5_model_pss_bptt, eval_v5_model_pss_forward,
    solve_asym_paralru_pss_orbit, solve_play_adaa1_pss_orbit,
};
use dnam_train::solver::model::{SonaV5ModelF64, SonaV5StripF64, StereoTrainingPairs};
use dnam_train::solver::vector_fit::wh_split::parafac::{
    FARADAY_LP_CORNER_HZ, PARAFAC_ERB_BANDS, RegressedGfrfTensor24, build_parafac_erb_grid,
    factorize_gfrf_parafac_from_multisine, factorize_gfrf_tensor_24,
    regress_gfrf_tensor_24_from_multisine, seed_strip_parafac_multibranch,
    solve_jennrich_parafac_24x24x24,
};
use dnam_train::solver::vector_fit::{
    ErbSpectrum2048, NUM_ERB_VF_BINS, build_erb_frequency_grid,
    estimate_erb_bla_spectrum_with_framing,
};
use dnam_vm::Tier;
use dnam_vm::bin::{AfarsTargetKind, StripLParam};

use helpers::{
    build_pss_test_model, play_adaa1_process, svf_biquad_process, synth_periodic_odd_multisine,
};

#[test]
fn oracle_pss_1p5s_release_below_neg90db_richardson_fd_and_lfo_guard() {
    let sr: f64 = 48_000.0;
    let np = 128_usize;
    let u_1p: Vec<f64> = (0..np)
        .map(|i| {
            let ph = TAU * (i as f64) / (np as f64);
            0.38 * (ph + 0.2).sin()
                + 0.26 * (3.0 * ph - 0.7).cos()
                + 0.18 * (7.0 * ph + 1.1).sin()
                + 0.12 * (13.0 * ph - 0.4).cos()
        })
        .collect();

    // 1. Scalar Newton-Steffensen fixed-point residual < 1e-12 even at tau_rel = 10 s.
    let drive_1p: Vec<f64> = u_1p.iter().map(|&v| v.abs()).collect();
    let t_fp = Instant::now();
    let fp_10s = solve_asym_paralru_pss_orbit(
        &drive_1p,
        (-1.0 / (0.0015 * sr)).exp(),
        (-1.0 / (10.0 * sr)).exp(),
        f64::from(SOFT_RECT_EPS),
    );
    let fp_play = solve_play_adaa1_pss_orbit(&u_1p, (-1.0 / (0.02 * sr)).exp(), 0.25);
    let fp_ms = t_fp.elapsed().as_secs_f64() * 1_000.0;
    assert!(
        fp_10s.residual < 1.0e-12 && fp_play.residual < 1.0e-12 && fp_ms < 5.0,
        "scalar PSS fixed point failed: 10s={fp_10s:?}, play={fp_play:?}, ms={fp_ms:.3}"
    );

    // 2. Full-model 1-period PSS at tau_rel = 1.5 s vs. 18 s (12 * tau_rel) cold settled rollout: < -90 dB.
    let model = build_pss_test_model(sr, 1.5);
    let cfg = SonaV5EvalConfig {
        tier: Tier::Lite,
        sample_rate_hz: sr,
        oversample_factor: 1,
        pss_period_frames: Some(np),
        ..SonaV5EvalConfig::default()
    };
    assert_eq!(
        check_pss_periodicity_guard(&model, &u_1p, &u_1p, &cfg, np),
        PssEligibility::Eligible {
            period_frames: np,
            num_periods: 1,
        }
    );
    let pss_fwd = eval_v5_model_pss_forward(&model, &u_1p, &u_1p, &cfg, np).unwrap();

    // Roll out 6_800 periods (18.13 s = 12.1 * tau_rel) from cold zero state.
    let n_settle_periods = 6_800_usize;
    let u_long: Vec<f64> = (0..n_settle_periods * np).map(|i| u_1p[i % np]).collect();
    let mut std_cfg = cfg;
    std_cfg.pss_period_frames = None;
    let settled_fwd = eval_v5_model_forward(&model, &u_long, &u_long, &std_cfg).unwrap();
    let tail_start = (n_settle_periods - 1) * np;
    let mut err_sq = 0.0_f64;
    let mut ref_sq = 0.0_f64;
    for t in 0..np {
        let dl = pss_fwd.out_l[t] - settled_fwd.out_l[tail_start + t];
        let dr = pss_fwd.out_r[t] - settled_fwd.out_r[tail_start + t];
        err_sq += dl * dl + dr * dr;
        ref_sq +=
            settled_fwd.out_l[tail_start + t].powi(2) + settled_fwd.out_r[tail_start + t].powi(2);
    }
    let rel_err_db = 10.0 * (err_sq / ref_sq.max(1.0e-30)).max(1.0e-30).log10();
    assert!(
        rel_err_db < -90.0,
        "1-period PSS at tau_rel=1.5s vs 18s settled ground truth expected < -90 dB, got {rel_err_db:.2} dB"
    );

    // 3. 4th-order Richardson central FD < 1e-6 on IFT wrap-around BPTT across linear, ParaLRU, Play-ADAA1 & T_refl.
    let model_fd = build_pss_test_model(sr, 0.12);
    let adj_l: Vec<f64> = (0..np).map(|i| ((i as f64) * 0.17 + 0.3).sin()).collect();
    let adj_r: Vec<f64> = (0..np).map(|i| ((i as f64) * 0.23 - 0.5).cos()).collect();
    let bptt = eval_v5_model_pss_bptt(&model_fd, &u_1p, &u_1p, &adj_l, &adj_r, &cfg, np).unwrap();
    let loss_fn = |m: &SonaV5ModelF64| -> f64 {
        let f = eval_v5_model_pss_forward(m, &u_1p, &u_1p, &cfg, np).unwrap();
        (0..np)
            .map(|t| f.out_l[t] * adj_l[t] + f.out_r[t] * adj_r[t])
            .sum()
    };
    let check_fd = |name: &str, analytic: f64, h: f64, set_p: fn(&mut SonaV5ModelF64, f64)| {
        let eval_delta = |d: f64| -> f64 {
            let mut m = model_fd.clone();
            set_p(&mut m, d);
            loss_fn(&m)
        };
        let fp1 = eval_delta(h);
        let fm1 = eval_delta(-h);
        let fp2 = eval_delta(2.0 * h);
        let fm2 = eval_delta(-2.0 * h);
        let fd = (8.0 * (fp1 - fm1) - (fp2 - fm2)) / (12.0 * h);
        let rel = (analytic - fd).abs() / analytic.abs().max(fd.abs()).max(1.0e-8);
        assert!(
            rel < 1.0e-6,
            "PSS IFT BPTT Richardson FD mismatch on {name}: analytic={analytic:.12e}, fd={fd:.12e}, rel={rel:.3e}"
        );
    };
    check_fd(
        "L0.log2_fc[0]",
        bptt.grads.strips[0].stages_l[0].log2_fc_hz[0],
        1.0e-5,
        |m, d| m.strips[0].stages_l[0].log2_fc_hz[0] += d,
    );
    check_fd(
        "D0.tau_rel_inv_hz[0]",
        bptt.grads.strips[0].stages_d[0].tau_rel_inv_hz[0],
        1.0e-4,
        |m, d| m.strips[0].stages_d[0].tau_rel_inv_hz[0] += d,
    );
    check_fd(
        "D0.vca_slope[0]",
        bptt.grads.strips[0].stages_d[0].vca_slope[0],
        1.0e-5,
        |m, d| m.strips[0].stages_d[0].vca_slope[0] += d,
    );
    check_fd(
        "S0.hyst_eta[0]",
        bptt.grads.strips[0].stages_s[0].hyst_eta[0],
        1.0e-5,
        |m, d| m.strips[0].stages_s[0].hyst_eta[0] += d,
    );
    check_fd(
        "T_refl[0].gain_l",
        bptt.grads.t_reflections[0].gain_l,
        1.0e-5,
        |m, d| m.t_reflections[0].gain_l += d,
    );

    // 4. Periodicity guard fallback on active incommensurate SSM-LFO and aperiodic burst regimes.
    let mut lfo_model = model.clone();
    lfo_model.pooled_p.phasor_freq_hz[0] = 3.17;
    lfo_model.strips[0].stages_l[1].p_w_g[0] = 0.35;
    assert_eq!(
        check_pss_periodicity_guard(&lfo_model, &u_1p, &u_1p, &cfg, np),
        PssEligibility::Ineligible(PssFallbackReason::IncommensuratePooledPPhasor)
    );
    let fallback_pss = eval_v5_model_pss_forward(&lfo_model, &u_1p, &u_1p, &cfg, np).unwrap();
    let fallback_std = eval_v5_model_forward(&lfo_model, &u_1p, &u_1p, &std_cfg).unwrap();
    assert_eq!(fallback_pss.out_l, fallback_std.out_l);

    let mut aperiodic = u_1p.clone();
    aperiodic.extend(u_1p.iter().map(|&v| v * 0.5));
    assert_eq!(
        check_pss_periodicity_guard(&model, &aperiodic, &aperiodic, &cfg, np),
        PssEligibility::Ineligible(PssFallbackReason::AperiodicInputWaveform)
    );
}

#[test]
fn oracle_parafac_24x24x24_crossover_parallel_bypass_and_faraday_iron() {
    let sr = 48_000.0;
    let n_per = 16_384_usize;
    let (dry_1p, mut framing) = synth_periodic_odd_multisine(sr, n_per);
    let dry_2p: Vec<f64> = (0..2 * n_per).map(|i| dry_1p[i % n_per]).collect();
    framing.sample_range = Some((0, n_per));

    let unity_post = ErbSpectrum2048 {
        sample_rate_hz: sr,
        freqs_hz: build_erb_frequency_grid(sr, NUM_ERB_VF_BINS),
        h_l: vec![[1.0, 0.0]; NUM_ERB_VF_BINS],
        h_r: vec![[1.0, 0.0]; NUM_ERB_VF_BINS],
        weights: vec![1.0; NUM_ERB_VF_BINS],
        ir_l: Vec::new(),
        ir_r: Vec::new(),
    };

    // 1. Two-branch LR4 crossover (`800 Hz` LP + `800 Hz` HP -> cubic clip) + 0.35x parallel bypass.
    let lp1 = svf_biquad_process(&dry_2p, sr, 800.0, core::f64::consts::SQRT_2, 0.0, 0.0, 1.0);
    let lp2 = svf_biquad_process(&lp1, sr, 800.0, core::f64::consts::SQRT_2, 0.0, 0.0, 1.0);
    let hp1 = svf_biquad_process(
        &dry_2p,
        sr,
        800.0,
        core::f64::consts::SQRT_2,
        1.0,
        -core::f64::consts::SQRT_2,
        -1.0,
    );
    let hp2 = svf_biquad_process(
        &hp1,
        sr,
        800.0,
        core::f64::consts::SQRT_2,
        1.0,
        -core::f64::consts::SQRT_2,
        -1.0,
    );
    let wet_xover: Vec<f64> = (n_per..2 * n_per)
        .map(|i| {
            let nl_lo = (1.6 * lp2[i]).tanh();
            let nl_hi = (1.8 * hp2[i]).tanh();
            0.35 * dry_2p[i] + 0.70 * nl_lo + 0.65 * nl_hi
        })
        .collect();
    let pairs_xo = StereoTrainingPairs {
        in_l: &dry_1p,
        in_r: &dry_1p,
        target_l: &wet_xover,
        target_r: &wet_xover,
    };
    let bla_xo = estimate_erb_bla_spectrum_with_framing(
        &dry_1p,
        &dry_1p,
        &wet_xover,
        &wet_xover,
        sr,
        NUM_ERB_VF_BINS,
        Some(&framing),
    )
    .unwrap();
    let reg = regress_gfrf_tensor_24_from_multisine(pairs_xo, &framing, &unity_post)
        .unwrap()
        .expect("observed 24^3 GFRF tensor");
    assert!(reg.observed_count >= PARAFAC_ERB_BANDS * PARAFAC_ERB_BANDS);

    // Measure closed-form Jennrich core latency (< 1.5 ms target; relaxed 10 ms budget under debug).
    let t_jen = Instant::now();
    let core = solve_jennrich_parafac_24x24x24(&reg.tensor, &reg.freqs_hz, Some(&reg.obs_mask), 4);
    let jen_ms = t_jen.elapsed().as_secs_f64() * 1_000.0;
    let budget_ms = if cfg!(debug_assertions) { 15.0 } else { 1.5 };
    assert!(
        jen_ms < budget_ms,
        "Jennrich 24x24x24 core exceeded {budget_ms} ms budget: {jen_ms:.3} ms"
    );
    assert!(
        core.rank >= 2,
        "expected >= 2 crossover branches, got {}",
        core.rank
    );

    let res_xo = factorize_gfrf_parafac_from_multisine(pairs_xo, &framing, &bla_xo, &unity_post, 4)
        .unwrap()
        .expect("PARAFAC crossover factorization");
    assert!(res_xo.rank >= 2 && res_xo.bypass_active && res_xo.bypass_gain_est > 0.15);
    let mut strip_xo = SonaV5StripF64::identity();
    seed_strip_parafac_multibranch(&mut strip_xo, &res_xo, sr, 2);
    assert!(spectral_norm_4x4(&strip_xo.stages_m[0].cols) <= 0.995);

    // 2. 1/f Faraday transformer-iron flux integration (`25 Hz` LP -> Play-ADAA1 -> `+6 dB/oct` diff).
    let freqs_24 = build_parafac_erb_grid(sr);
    let mut f_flux = [[0.0_f64; 2]; PARAFAC_ERB_BANDS];
    for (i, &f) in freqs_24.iter().enumerate() {
        let x = f / FARADAY_LP_CORNER_HZ;
        let inv = 1.0 / (1.0 + x * x);
        f_flux[i] = [inv, -x * inv];
    }
    let mut t_iron = vec![[0.0_f64; 2]; PARAFAC_ERB_BANDS * PARAFAC_ERB_BANDS * PARAFAC_ERB_BANDS];
    for i in 0..PARAFAC_ERB_BANDS {
        for j in 0..PARAFAC_ERB_BANDS {
            let fi = f_flux[i];
            let fj = f_flux[j];
            let fij = [fi[0] * fj[0] - fi[1] * fj[1], fi[0] * fj[1] + fi[1] * fj[0]];
            for k in 0..PARAFAC_ERB_BANDS {
                let fk_conj = [f_flux[k][0], -f_flux[k][1]];
                t_iron[(i * PARAFAC_ERB_BANDS + j) * PARAFAC_ERB_BANDS + k] = [
                    -(fij[0] * fk_conj[0] - fij[1] * fk_conj[1]),
                    -(fij[0] * fk_conj[1] + fij[1] * fk_conj[0]),
                ];
            }
        }
    }
    let reg_iron = RegressedGfrfTensor24 {
        freqs_hz: freqs_24,
        tensor: t_iron,
        obs_mask: vec![true; PARAFAC_ERB_BANDS * PARAFAC_ERB_BANDS * PARAFAC_ERB_BANDS],
        observed_count: PARAFAC_ERB_BANDS * PARAFAC_ERB_BANDS * PARAFAC_ERB_BANDS,
    };
    let diff_post_h: Vec<[f64; 2]> = unity_post
        .freqs_hz
        .iter()
        .map(|&f| [1.0, f / FARADAY_LP_CORNER_HZ])
        .collect();
    let diff_post_spec = ErbSpectrum2048 {
        sample_rate_hz: sr,
        freqs_hz: unity_post.freqs_hz.clone(),
        h_l: diff_post_h.clone(),
        h_r: diff_post_h,
        weights: vec![1.0; NUM_ERB_VF_BINS],
        ir_l: Vec::new(),
        ir_r: Vec::new(),
    };
    let res_iron = factorize_gfrf_tensor_24(&reg_iron, &unity_post, &diff_post_spec, 4);
    assert!(
        res_iron.rank == 1
            && res_iron.faraday.detected
            && (res_iron.faraday.pre_log_slope + 1.0).abs() < 0.15
            && (res_iron.faraday.post_diff_log_slope - 1.0).abs() < 0.15,
        "expected Faraday 1/f iron detection, got {:?}",
        res_iron.faraday
    );
    let mut strip_iron = SonaV5StripF64::identity();
    seed_strip_parafac_multibranch(&mut strip_iron, &res_iron, sr, 2);
    assert!(
        strip_iron.stages_s[0].hyst_eta[0] > 0.05
            && strip_iron.stages_l[0].c_lp[0] == 1.0
            && strip_iron.stages_l[0].c_bp[0] == 1.0
            && strip_iron.stages_l[4].c_bp[0] == -1.0,
        "Faraday seed must arm 25 Hz LP, Play-ADAA1, and +6 dB/oct differentiator"
    );
}

#[test]
fn oracle_asymmetric_dynamic_varpro_hysteretic_varpro_and_ltv_centroid_ridge() {
    let sr = 48_000.0;
    assert_eq!(STAGGERED_D_TAU_ATK_SECONDS, [0.0015, 0.005, 0.012, 0.030]);
    assert_eq!(STAGGERED_D_TAU_REL_SECONDS, [0.040, 0.150, 0.400, 1.500]);

    // 1. 6x6 Asymmetric Dynamic-VarPro (compressor + downward gate clamp + stationary multisine guard).
    let n = 16_384_usize;
    let dry_burst: Vec<f64> = (0..n)
        .map(|i| {
            let t = (i as f64) / sr;
            let amp = if (i / 4_096) % 2 == 0 { 0.85 } else { 0.05 };
            amp * (0.65 * (TAU * 220.0 * t).sin() + 0.35 * (TAU * 610.0 * t + 0.4).cos())
        })
        .collect();
    let a_atk = (-1.0 / (0.004 * sr)).exp();
    let a_rel = (-1.0 / (0.180 * sr)).exp();
    let mut env = 0.0_f64;
    let wet_comp: Vec<f64> = dry_burst
        .iter()
        .map(|&u| {
            let au = u.abs();
            let a = if au > env { a_atk } else { a_rel };
            env = a * env + (1.0 - a) * au;
            let psi = ((env - 0.08).max(0.0) + 0.0625).log2() - 0.0625_f64.log2();
            u * 2.0_f64.powf((-0.65 * psi.max(0.0)).clamp(-5.0, 2.0))
        })
        .collect();
    let mut strip_d = SonaV5StripF64::identity();
    set_strip_unity_passthrough(&mut strip_d);
    let dyn_cfg = DynamicVarProConfig {
        sample_rate_hz: sr,
        oversample_factor: 1,
        warmup_frames: 64,
        is_stereo: false,
        has_active_dynamics: true,
        lock_dynamics_dormant: false,
    };
    let dyn_res = seed_strip_dynamic_varpro(
        &mut strip_d,
        &dry_burst,
        &dry_burst,
        &wet_comp,
        &wet_comp,
        &dyn_cfg,
    );
    assert!(dyn_res.gate.enabled && dyn_res.accepted_full_seed);
    assert!(
        dyn_res.cell_slopes.iter().sum::<f64>() > 0.1,
        "compressor slope should be positive under log2_g = b - slope * psi: {:?}",
        dyn_res.cell_slopes
    );
    for c in 0..4 {
        assert!(
            strip_d.stages_d[c].tau_atk_inv_hz[0] > strip_d.stages_d[c].tau_rel_inv_hz[0]
                && strip_d.stages_d[c].tau_rel_inv_hz[0] > 0.0
        );
    }

    // Downward gate makeup ceiling <= +1.5 dB (0.25 oct) and stationary multisine guard.
    let wet_gate: Vec<f64> = dry_burst
        .iter()
        .map(|&u| if u.abs() < 0.15 { 0.12 * u } else { u })
        .collect();
    let mut strip_gate = SonaV5StripF64::identity();
    set_strip_unity_passthrough(&mut strip_gate);
    let gate_res = seed_strip_dynamic_varpro(
        &mut strip_gate,
        &dry_burst,
        &dry_burst,
        &wet_gate,
        &wet_gate,
        &dyn_cfg,
    );
    assert!(gate_res.gate.enabled);
    for &b in &gate_res.cell_makeups {
        assert!(b <= DYNAMIC_VARPRO_GATE_MAX_PEAK_OCT + 1.0e-3);
    }
    let (stat_u, _) = synth_periodic_odd_multisine(sr, 4_096);
    let mut strip_stat = SonaV5StripF64::identity();
    set_strip_unity_passthrough(&mut strip_stat);
    let stat_res = seed_strip_dynamic_varpro(
        &mut strip_stat,
        &stat_u,
        &stat_u,
        &stat_u,
        &stat_u,
        &dyn_cfg,
    );
    assert!(!stat_res.gate.enabled && !stat_res.accepted_full_seed);

    // 2. 5x5 Hysteretic-VarPro: recovers Play-ADAA1 hysteresis loop, 0 false positives on memoryless tanh.
    let n_h = 4_096_usize;
    let dry_h: Vec<f64> = (0..n_h)
        .map(|i| {
            let t = (i as f64) / sr;
            0.55 * (TAU * 130.0 * t).sin() + 0.35 * (TAU * 310.0 * t + 0.6).cos()
        })
        .collect();
    let wet_hyst = play_adaa1_process(&dry_h, 3.0, 0.25, 0.55, sr);
    let wet_memless: Vec<f64> = dry_h
        .iter()
        .map(|&u| {
            let r = 3.0 * u;
            r / (1.0 + r * r).sqrt()
        })
        .collect();
    let h_cfg = HarmonicVarProConfig {
        sample_rate_core_hz: sr,
        warmup_frames: 64,
        master_4x_box2: false,
        ridge_rel: 1.0e-8,
    };
    let mut strip_hyst = SonaV5StripF64::identity();
    set_strip_unity_passthrough(&mut strip_hyst);
    strip_hyst.stages_s[0].drive = [3.0; 4];
    let seeds_hyst = seed_strip_harmonic_varpro(
        &mut strip_hyst,
        0,
        StereoTrainingPairs {
            in_l: &dry_h,
            in_r: &dry_h,
            target_l: &wet_hyst,
            target_r: &wet_hyst,
        },
        &h_cfg,
    );
    assert!(
        seeds_hyst[0].hyst_eta > 0.10
            && seeds_hyst[0].hyst_eta <= f64::from(MAX_SHAPE_S_HYST_ETA)
            && seeds_hyst[0].hyst_rho > 0.05,
        "expected Play-ADAA1 hysteresis recovery, got {:?}",
        seeds_hyst[0]
    );

    let mut strip_mem = SonaV5StripF64::identity();
    set_strip_unity_passthrough(&mut strip_mem);
    strip_mem.stages_s[0].drive = [3.0; 4];
    let seeds_mem = seed_strip_harmonic_varpro(
        &mut strip_mem,
        0,
        StereoTrainingPairs {
            in_l: &dry_h,
            in_r: &dry_h,
            target_l: &wet_memless,
            target_r: &wet_memless,
        },
        &h_cfg,
    );
    assert_eq!(
        seeds_mem[0].hyst_eta, 0.0,
        "memoryless nonlinearity must not falsely arm Play-ADAA1 hysteresis"
    );

    // 3. < 0.3 ms L_1..L_3 LTV centroid ridge regression keeping L_0 env_w_* == 0.
    let n_ltv = 12_288_usize;
    let mut rng = 0x9E37_79B9_7F4A_7C15_u64;
    let dry_ltv: Vec<f64> = (0..n_ltv)
        .map(|i| {
            rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            let wn = (((rng >> 32) as f64) / ((1_u64 << 31) as f64) - 1.0) * 0.75;
            let env_shape = 0.15 + 0.85 * (0.5 - 0.5 * (TAU * 3.0 * (i as f64) / sr).cos());
            wn * env_shape
        })
        .collect();
    let env_e0: Vec<f64> = (0..n_ltv)
        .map(|i| 0.5 - 0.5 * (TAU * 3.0 * (i as f64) / sr).cos())
        .collect();
    let p_car: Vec<f64> = (0..n_ltv)
        .map(|i| (TAU * 7.5 * (i as f64) / sr).sin())
        .collect();
    let (mut s1, mut s2) = (0.0_f64, 0.0_f64);
    let mut wet_ltv = Vec::with_capacity(n_ltv);
    for i in 0..n_ltv {
        let fc = (500.0 * 2.0_f64.powf(2.0 * env_e0[i] + 0.9 * p_car[i])).clamp(120.0, 12_000.0);
        let g = (PI * fc / sr).tan();
        let k = 0.35;
        let a1 = 1.0 / (1.0 + g * (g + k));
        let a2 = g * a1;
        let a3 = g * a2;
        let v3 = dry_ltv[i] - s2;
        let v1 = a1 * s1 + a2 * v3;
        let v2 = s2 + a2 * s1 + a3 * v3;
        s1 = 2.0 * v1 - s1;
        s2 = 2.0 * v2 - s2;
        wet_ltv.push(v1);
    }
    let mut strip_ltv = SonaV5StripF64::identity();
    strip_ltv.stages_l[0].env_w_g = [0.5; 4];
    strip_ltv.stages_l[0].env_w_k = [0.5; 4];
    let t_ltv = Instant::now();
    let ltv_res = seed_strip_ltv_centroid_ridge(
        &mut strip_ltv,
        &dry_ltv,
        &wet_ltv,
        Some(&env_e0),
        Some(&p_car),
        &LtvCentroidRidgeConfig {
            sample_rate_hz: sr,
            ..LtvCentroidRidgeConfig::default()
        },
    );
    let ltv_ms = t_ltv.elapsed().as_secs_f64() * 1_000.0;
    let ltv_budget_ms = if cfg!(debug_assertions) { 5.0 } else { 0.35 };
    assert!(
        ltv_ms < ltv_budget_ms,
        "LTV centroid ridge exceeded {ltv_budget_ms} ms budget: {ltv_ms:.3} ms"
    );
    assert!(
        ltv_res.active_env_g && ltv_res.env_w_g > 0.4 && ltv_res.active_p_g && ltv_res.p_w_g > 0.2,
        "expected active env_w_g & p_w_g recovery, got {ltv_res:?}"
    );
    assert_eq!(strip_ltv.stages_l[0].env_w_g, [0.0; 4]);
    assert_eq!(strip_ltv.stages_l[0].env_w_k, [0.0; 4]);
    assert!(strip_ltv.stages_l[1].env_w_g[1] > 0.3);
}

#[test]
fn oracle_wasserstein_pole_geodesics_sub_20us_unimodal_and_vfold_routing() {
    // 1. Sub-20 us exact 1-D Monge transport & unimodal McCann geodesic midpoint.
    let b = 32_usize;
    let nu_lo = 80.0_f64.log2();
    let nu_hi = 14_000.0_f64.log2();
    let d_nu = (nu_hi - nu_lo) / (b as f64);
    let nu_edges: Vec<f64> = (0..=b).map(|i| nu_lo + (i as f64) * d_nu).collect();
    let gaussian_bin = |fc_hz: f64, sigma_oct: f64| -> Vec<f64> {
        let mu = fc_hz.log2();
        (0..b)
            .map(|i| {
                let c = 0.5 * (nu_edges[i] + nu_edges[i + 1]);
                (-0.5 * ((c - mu) / sigma_oct).powi(2)).exp()
            })
            .collect()
    };
    let spec_a = gaussian_bin(350.0, 0.22);
    let spec_b = gaussian_bin(2_800.0, 0.22);

    let iters = 200_usize;
    let t0 = Instant::now();
    let mut tr = compute_wasserstein_transport_1d(&nu_edges, &spec_a, &spec_b);
    for _ in 1..iters {
        tr = compute_wasserstein_transport_1d(&nu_edges, &spec_a, &spec_b);
    }
    let avg_us = (t0.elapsed().as_secs_f64() * 1.0e6) / (iters as f64);
    let us_budget = if cfg!(debug_assertions) { 100.0 } else { 20.0 };
    assert!(
        avg_us < us_budget,
        "1-D Wasserstein transport exceeded {us_budget} us budget: {avg_us:.2} us"
    );
    assert!(
        (tr.delta_log2_fc_oct - 3.0).abs() < 0.10
            && tr.coherence >= 0.90
            && tr.is_coherent_pole_translation,
        "expected +3.0 oct coherent translation, got {tr:?}"
    );
    let mapped = eval_monge_quantile_transport_1d(&nu_edges, &spec_a, &spec_b, 350.0_f64.log2());
    assert!((mapped - 2_800.0_f64.log2()).abs() < 0.12);

    // McCann midpoint geodesic must be strictly unimodal around geometric mean sqrt(350*2800)=990 Hz.
    let mid = interpolate_wasserstein_geodesic_1d(&nu_edges, &spec_a, &spec_b, 0.5);
    let peak_idx = mid
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .expect("non-empty midpoint")
        .0;
    let peak_hz = 2.0_f64.powf(0.5 * (nu_edges[peak_idx] + nu_edges[peak_idx + 1]));
    let geo_mean = (350.0_f64 * 2_800.0).sqrt();
    assert!(
        (peak_hz / geo_mean).log2().abs() < 0.30,
        "midpoint peak {peak_hz:.1} Hz drifted from geometric mean {geo_mean:.1} Hz"
    );
    // Count local maxima above 15% of peak -> strictly 1 (zero bimodal crossfade ghosts).
    let thresh = 0.15 * mid[peak_idx];
    let local_peaks = (0..b)
        .filter(|&i| {
            let l = if i > 0 { mid[i - 1] } else { 0.0 };
            let r = if i + 1 < b { mid[i + 1] } else { 0.0 };
            mid[i] >= thresh && mid[i] >= l && mid[i] >= r
        })
        .count();
    assert_eq!(
        local_peaks, 1,
        "geodesic midpoint must be strictly unimodal: {mid:?}"
    );

    // Stationary Q-widening must NOT trigger coherent pole translation.
    let spec_narrow = gaussian_bin(1_000.0, 0.18);
    let spec_wide = gaussian_bin(1_000.0, 0.75);
    let q_tr = compute_wasserstein_transport_1d(&nu_edges, &spec_narrow, &spec_wide);
    assert!(!q_tr.is_coherent_pole_translation && q_tr.delta_log2_fc_oct.abs() < 0.08);

    // 3-knot V-fold sweep cumulative transport + audio-only AFARS routing into StripLParam::Log2Fc.
    let spec_mid = gaussian_bin(990.0, 0.22);
    let sweep_tr = analyze_vfold_sweep_pole_transport(&nu_edges, &[&spec_a, &spec_mid, &spec_b]);
    assert!(
        sweep_tr.is_coherent_pole_translation && (sweep_tr.delta_log2_fc_oct - 3.0).abs() < 0.12
    );

    let sr = 48_000.0;
    let n_sw = 12_288_usize;
    let mut rng = 0xCAFE_1234_5678_ABCD_u64;
    let dry_sw: Vec<f64> = (0..n_sw)
        .map(|_| {
            rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            (((rng >> 32) as f64) / ((1_u64 << 31) as f64) - 1.0) * 0.45
        })
        .collect();
    let wet_piv = svf_biquad_process(&dry_sw, sr, 900.0, 0.28, 0.0, 1.0, 0.0);
    let mut wet_wah = vec![0.0_f64; n_sw];
    wet_wah[..4_096].copy_from_slice(&svf_biquad_process(
        &dry_sw[..4_096],
        sr,
        350.0,
        0.28,
        0.0,
        1.0,
        0.0,
    ));
    wet_wah[4_096..8_192].copy_from_slice(&svf_biquad_process(
        &dry_sw[4_096..8_192],
        sr,
        900.0,
        0.28,
        0.0,
        1.0,
        0.0,
    ));
    wet_wah[8_192..].copy_from_slice(&svf_biquad_process(
        &dry_sw[8_192..],
        sr,
        2_200.0,
        0.28,
        0.0,
        1.0,
        0.0,
    ));
    let u_ctrl0 = |val: f32| -> [f32; 16] {
        let mut arr = [0.0_f32; 16];
        arr[0] = val;
        arr
    };
    let wah_wins = [
        SweepWindowSlice {
            start_frame: 256,
            end_frame: 3_840,
            switch_opts: [0; 16],
            u_norm: u_ctrl0(-0.9),
            weight: 1.0,
        },
        SweepWindowSlice {
            start_frame: 4_352,
            end_frame: 7_936,
            switch_opts: [0; 16],
            u_norm: u_ctrl0(0.0),
            weight: 1.0,
        },
        SweepWindowSlice {
            start_frame: 8_448,
            end_frame: 12_032,
            switch_opts: [0; 16],
            u_norm: u_ctrl0(0.9),
            weight: 1.0,
        },
    ];
    let stems = [
        AfarsControlStem {
            stem_index: 0,
            is_reference_pivot: true,
            is_sweep: false,
            enabled: true,
            stem_weight: 1.0,
            switch_opts: [0; 16],
            u_norm: [0.0; 16],
            dry_l: &dry_sw,
            dry_r: &dry_sw,
            target_l: &wet_piv,
            target_r: &wet_piv,
            sweep_windows: &[],
            freeze_hold_window: None,
        },
        AfarsControlStem {
            stem_index: 1,
            is_reference_pivot: false,
            is_sweep: true,
            enabled: true,
            stem_weight: 1.0,
            switch_opts: [0; 16],
            u_norm: [0.0; 16],
            dry_l: &dry_sw,
            dry_r: &dry_sw,
            target_l: &wet_wah,
            target_r: &wet_wah,
            sweep_windows: &wah_wins,
            freeze_hold_window: None,
        },
    ];
    let meta = AfarsControlMeta {
        num_controls: 1,
        ..AfarsControlMeta::default()
    };
    let board = build_simo_circuit_union_board(
        None,
        &stems,
        &meta,
        CircuitUnionBoardConfig {
            is_stereo: false,
            ..CircuitUnionBoardConfig::default()
        },
    )
    .unwrap();
    let plan = route_controls_from_audio_observables(&board, &stems, &meta, Tier::Lite, false);
    assert!(plan.per_ctrl_effects[0].pole_translation);
    assert!(plan.per_ctrl_slots[0].iter().any(|&slot| {
        matches!(
            plan.target_kinds[slot],
            AfarsTargetKind::StripL {
                param: StripLParam::Log2Fc,
                ..
            }
        )
    }));
}
