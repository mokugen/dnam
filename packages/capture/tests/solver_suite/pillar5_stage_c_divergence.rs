#![forbid(unsafe_code)]
//! Data-driven `Stage C` control divergence, `#7` Contrastive `FiLM` leverage anchoring,
//! and composite `(Lite, Ultra)` spectral control-bus integration tests
//! (`ADR-0029`, `ref[train.pipeline.backbone-trajectory-opt]`, `ref[train.pipeline.control-projection-fit]`):
//! 1. Audio-only per-stem 8-domain divergence weights `w_{s,d}^StageC` (`is_stereo` toggle &
//!    incoherent `RepeatabilityBaseline` rotary/chorus `w_phase_lock` masking).
//! 2. Unified `#7` Contrastive `FiLM` + `ControlLeverageAnchor` across `Phase 2B -> 2C -> Pass 3 ->
//!    Pass 2D -> Stage C` (`RowSensitivityWeights` priority + `[STAB-ZERO-DC]` / `BIBO`).
//! 3. `spectral_bus` composite `(Lite, Ultra)` `UattScore` gating and `> 0.25 dB` `Ultra`
//!    regression guard.

use std::collections::BTreeMap;

use core::f64::consts::TAU;
use dnam_capture::CORESET_FP32_FRAMES_PER_STEM;
use dnam_capture::proj::{
    DnamProjManifest, STMC_FLAG_ENABLED, STMC_FLAG_STAR_CENTER, STMC_FLAG_STEREO, StemProvenance,
    StemRegistryEntry, build_proj_stmc_capsule, verify_dnam_bin_zero_dc,
};
use dnam_capture::solver::{
    ComputeBackendPreference, SolverQualityMode, StageBSolveConfig, StageDAuditOptions,
    TrainerProgressHandle, finalize_stage_d_and_audit, solve_stage_b_backbone_with_progress,
    solve_stage_c_knobs,
};
use dnam_capture::stimulus::waveforms::{
    deterministic_seed_256, synthesize_a5_musical_transient_coreset,
};
use dnam_engine::DnamEngine;
use dnam_engine::container::build_dnam_container_from_dnam_bin;
use dnam_train::control::adjoint::divergence_weights::{
    CONTRASTIVE_ACTIVE_LANE_RHO_THRESHOLD, STAGE_C_DIV_PI_BASE, compute_stem_divergence_profile,
};
use dnam_train::control::adjoint::solve::{
    StageTargetSolveConfig, StageTargetSolveInput, eval_point_stage_target_grad_with_repeatability,
    solve_point_stage_targets_adjoint_with_repeatability,
};
use dnam_train::control::clamp::{
    ControlKindSpec, ControlSpec, StageStabilityConstraint, audit_phase1_controls,
};
use dnam_train::control::gra::GRA_OUT_DELTA_DIM;
use dnam_train::control::gra::fit::{
    GraControlSample, GraFitConfig, RowSensitivityWeights, fit_and_pack_gra_audited_with_weights,
    resolve_normalized_row_weights,
};
use dnam_train::control::stability::StageTargetBounds;
use dnam_train::perceptual::loss::dual_weights::{
    MAX_ULTRA_UATT_SCORE_REGRESSION_DB, N_DUAL_DOMAINS, UattDualDomain, uatt_score_db,
};
use dnam_train::perceptual::{
    SharedUattLossEvaluator, UattDomainRawLoss, UattLossConfig, UattRepeatabilityBaseline,
    build_dry_guide_signal,
};
use dnam_train::solver::pass3_varpro::cond_metric::{
    NestedUattEvalConfig, eval_nested_uatt_accept_obj_db, macro_capsule_len, max_tier_for_quads,
    should_commit_pass3_warm_start,
};
use dnam_train::{
    ContrastiveStemPair, ContrastiveStemsSpec, CoreQuadF64, Pass2OptConfig, Pass3VarProOptions,
    Pass5EmitConfig, SonaModelF64, StereoTrainingPairs, TrainRunner, encode_model_to_dnam_bin,
    run_pass2_optimize_with_repeatability, run_pass2d_joint_ste_qat_with_repeatability,
    run_pass3_varpro_readout_with_options,
};
use dnam_vm::Tier;
use dnam_vm::control::STAGE_TARGET_SLOTS;
use dnam_vm::math::DefaultMathBackend;

use super::oracles::{make_range_ctrl, make_switch_ctrl, stmc_win};

fn synthesize_broadband_stereo(n: usize, sr_hz: f64, seed_val: u64) -> (Vec<f64>, Vec<f64>) {
    let seed = deterministic_seed_256(seed_val);
    let (dry_mono, _) = synthesize_a5_musical_transient_coreset(&seed, n, 1, sr_hz as u32);
    let in_l: Vec<f64> = dry_mono.iter().map(|&x| f64::from(x)).collect();
    let mut in_r = Vec::with_capacity(n);
    for (i, &x) in in_l.iter().enumerate() {
        let prev = if i > 0 { in_l[i - 1] } else { x };
        in_r.push(0.92 * x + 0.08 * prev);
    }
    (in_l, in_r)
}

fn rich_pillar5_test_model(sr_hz: f64) -> SonaModelF64 {
    let mut m = SonaModelF64::new(sr_hz);
    m.sense_in_l = [0.45, -0.20, 0.25, 0.15];
    m.sense_in_r = [-0.20, 0.45, 0.20, -0.25];
    m.sense_vca_w = [0.55, -0.35, 0.30, 0.20];
    m.sense_vca_bias = 0.06;
    m.phasor_freq_hz = [-160.0, 290.0, -450.0, 720.0];
    m.crossbar_op_gains = [0.45, 0.0];
    for q in 0..4 {
        m.core_quads[q] = CoreQuadF64 {
            svf_g: [0.16, 0.28, 0.44, 0.68],
            svf_k: [0.85, 0.95, 0.80, 1.10],
            tone_lp: [0.35, 0.28, 0.22, 0.18],
            tone_bp: [0.22, -0.18, 0.25, -0.14],
            tone_hp: [0.15, 0.18, -0.12, 0.20],
            tone_dir: [0.25; 4],
            in_mid_weight: [0.45, -0.30, 0.28, 0.22],
            in_side_weight: [0.18, 0.22, -0.16, 0.14],
            adaa_drive: [0.85, -0.75, 0.65, 0.55],
            out_gain: [0.35, 0.30, 0.25, 0.20],
            lru_alpha_rel: [0.90, 0.86, 0.82, 0.78],
            lru_alpha_atk: [0.22, 0.28, 0.34, 0.40],
            lru_kappa: [0.15, 0.20, 0.16, 0.22],
            ..CoreQuadF64::default()
        };
        for c in 0..4 {
            let lane = q * 4 + c;
            m.w_ro[lane][0] = 0.08 * if (lane & 1) == 0 { 1.0 } else { -1.0 };
            m.w_ro[lane][1] = 0.06 * if (lane & 1) == 0 { -1.0 } else { 1.0 };
            m.w_ro[lane][6] = 0.10;
            m.w_ro[lane][7] = 0.10;
        }
    }
    m.direct_s2_u_gain = [0.45, 0.45];
    m.pre_conv_u_gain = [0.30, 0.30];
    m.fir_l[0] = 0.85;
    m.fir_r[0] = 0.85;
    m
}

#[test]
fn test_pillar5_audio_only_8domain_divergence_weights_and_incoherent_rotary_masking() {
    // verify[train.pipeline.backbone-trajectory-opt]
    // verify[train.pipeline.host-parity-and-export]
    let sr_hz = 48_000.0;
    let n = 16_640;
    let warmup = 256;
    let (in_l, in_r) = synthesize_broadband_stereo(n, sr_hz, 0x51C0_0001);
    let star_l: Vec<f64> = in_l.iter().map(|&x| 0.55 * x).collect();
    let star_r: Vec<f64> = in_r.iter().map(|&x| 0.55 * x).collect();
    let dry_guide_stereo = build_dry_guide_signal(&in_l, &in_r, false);

    let star_eval_stereo = SharedUattLossEvaluator::new_with_repeatability(
        &dry_guide_stereo,
        &star_l,
        &star_r,
        None,
        UattLossConfig {
            sample_rate_hz: sr_hz,
            warmup,
            is_stereo: true,
            single_input: false,
            ..UattLossConfig::default()
        },
    )
    .expect("stereo StarCenter UATT evaluator");

    // 1a. Nonlinear asymmetric distortion stem: HarmFine + Skew5View dominate.
    let nl_l: Vec<f64> = star_l
        .iter()
        .map(|&y| 0.45 * y.max(0.0) + 0.65 * (2.8 * y + 0.55 * y * y).tanh())
        .collect();
    let nl_r: Vec<f64> = star_r
        .iter()
        .map(|&y| 0.45 * y.max(0.0) + 0.65 * (2.8 * y + 0.55 * y * y).tanh())
        .collect();
    let nl_prof = compute_stem_divergence_profile(&star_eval_stereo, &nl_l, &nl_r, true)
        .expect("nonlinear divergence");
    assert!(nl_prof.max_rho > CONTRASTIVE_ACTIVE_LANE_RHO_THRESHOLD);
    assert!(nl_prof.rho[UattDualDomain::HarmFine as usize] > 1.0);
    assert!(nl_prof.rho[UattDualDomain::Skew5View as usize] > 0.5);
    assert!(nl_prof.weights.w_harm_fine > 0.0 && nl_prof.weights.w_skew_5view > 0.0);
    assert_eq!(nl_prof.weights.w_mse, 0.0);

    // 1b. Spectral tilt EQ stem: LtasErb boosts sharply.
    let r_lp = (-TAU * 750.0 / sr_hz).exp();
    let mut eq_l = vec![0.0_f64; n];
    let mut eq_r = vec![0.0_f64; n];
    let (mut st_l, mut st_r) = (0.0_f64, 0.0_f64);
    for i in 0..n {
        st_l = (1.0 - r_lp) * star_l[i] + r_lp * st_l;
        st_r = (1.0 - r_lp) * star_r[i] + r_lp * st_r;
        eq_l[i] = st_l;
        eq_r[i] = st_r;
    }
    let eq_prof = compute_stem_divergence_profile(&star_eval_stereo, &eq_l, &eq_r, true)
        .expect("spectral EQ divergence");
    assert!(
        eq_prof.rho[UattDualDomain::LtasErb as usize]
            > eq_prof.rho[UattDualDomain::HarmFine as usize],
        "EQ stem must drive LtasErb above HarmFine: ltas={}, harm={}",
        eq_prof.rho[UattDualDomain::LtasErb as usize],
        eq_prof.rho[UattDualDomain::HarmFine as usize]
    );
    assert!(eq_prof.weights.w_ltas_erb > nl_prof.weights.w_ltas_erb * 0.5 || eq_prof.max_rho > 2.0);

    // 1c. Slow AM stem (2.5 Hz modulation): ModAm & Bispectrum both active and boosted.
    let mut am_l = vec![0.0_f64; n];
    let mut am_r = vec![0.0_f64; n];
    for i in 0..n {
        let mod_env = 0.55 + 0.45 * (TAU * 2.5 * (i as f64) / sr_hz).sin();
        am_l[i] = star_l[i] * mod_env;
        am_r[i] = star_r[i] * mod_env;
    }
    let am_prof = compute_stem_divergence_profile(&star_eval_stereo, &am_l, &am_r, true)
        .expect("slow AM divergence");
    assert!(am_prof.active[UattDualDomain::ModAm as usize]);
    assert!(am_prof.active[UattDualDomain::Bispectrum as usize]);
    assert!(am_prof.rho[UattDualDomain::ModAm as usize] > 1.0);
    assert!(am_prof.rho[UattDualDomain::Bispectrum as usize] > 0.2);

    // 1d. Stereo rotary / decorrelated ILD+IPD stem: stereo active vs zeroed when !is_stereo.
    let mut rot_l = vec![0.0_f64; n];
    let mut rot_r = vec![0.0_f64; n];
    for i in 0..n {
        let t = (i as f64) / sr_hz;
        let pan = 0.55 * (TAU * 7.0 * t).sin();
        rot_l[i] = (1.0 + pan) * star_l[i];
        rot_r[i] = (1.0 - pan) * star_r[i];
    }
    let rot_prof_stereo = compute_stem_divergence_profile(&star_eval_stereo, &rot_l, &rot_r, true)
        .expect("stereo rotary divergence");
    assert!(rot_prof_stereo.active[UattDualDomain::Stereo as usize]);
    assert!(rot_prof_stereo.rho[UattDualDomain::Stereo as usize] > 2.0);
    assert!(rot_prof_stereo.weights.w_stereo > 0.0);

    let star_eval_mono = SharedUattLossEvaluator::new_with_repeatability(
        &dry_guide_stereo,
        &star_l,
        &star_r,
        None,
        UattLossConfig {
            sample_rate_hz: sr_hz,
            warmup,
            is_stereo: false,
            single_input: false,
            ..UattLossConfig::default()
        },
    )
    .expect("mono StarCenter UATT evaluator");
    let rot_prof_mono = compute_stem_divergence_profile(&star_eval_mono, &rot_l, &rot_r, false)
        .expect("mono rotary divergence");
    assert!(!rot_prof_mono.active[UattDualDomain::Stereo as usize]);
    assert_eq!(rot_prof_mono.weights.w_stereo, 0.0);
    const _: () = assert!(STAGE_C_DIV_PI_BASE > 0.0);

    // 2. Unsynced stereo rotary capture with incoherent RepeatabilityBaseline (gamma_r^2 <= 0.15):
    //    suppresses w_phase_lock while Stage C stereo adjoint solver preserves slot 31 == 0.0 and
    //    reduces stereo modulation loss cleanly.
    let n_rot = 2_048;
    let w_rot = 64;
    let mut incoherent_rep = UattRepeatabilityBaseline::deterministic(0.35, sr_hz, 0.01);
    incoherent_rep.mean_gamma_phase = 0.08;
    let eval_incoh = SharedUattLossEvaluator::new_with_repeatability(
        &dry_guide_stereo[..n_rot],
        &rot_l[..n_rot],
        &rot_r[..n_rot],
        Some(&incoherent_rep),
        UattLossConfig {
            sample_rate_hz: sr_hz,
            warmup: w_rot,
            is_stereo: true,
            single_input: false,
            ..UattLossConfig::default()
        },
    )
    .expect("incoherent stereo evaluator");
    let bd_incoh = eval_incoh
        .eval_and_adjoint(
            &star_l[..n_rot],
            &star_r[..n_rot],
            &rot_prof_stereo.weights,
            None,
            None,
        )
        .expect("incoherent eval");
    assert!(
        bd_incoh.phase_lock < 1.0e-9,
        "incoherent gamma_r^2 <= 0.15 must suppress phase_lock loss, got {}",
        bd_incoh.phase_lock
    );
    assert!(bd_incoh.stereo > 0.0);

    let runner = TrainRunner::cpu();
    let mut base_model = rich_pillar5_test_model(sr_hz);
    base_model.sense_vca_bias = 0.0;
    let init_targets = [0.0_f64; STAGE_TARGET_SLOTS];
    let z_stage = [0.0_f64; 8];
    let bounds = StageTargetBounds::canonical(false, 4.0);
    let solve_cfg = StageTargetSolveConfig {
        active_slots: vec![13, 14, 15, 22, 23, 28, 30],
        tier: Tier::Ultra,
        warmup_frames: w_rot,
        loss_weights: rot_prof_stereo.weights,
        is_stereo: true,
        single_input: false,
        ..StageTargetSolveConfig::default()
    };
    let solve_inp = StageTargetSolveInput {
        runner: &runner,
        base: &base_model,
        in_l: &in_l[..n_rot],
        in_r: &in_r[..n_rot],
        target_l: &rot_l[..n_rot],
        target_r: &rot_r[..n_rot],
        init_targets: &init_targets,
        z_stage: &z_stage,
        bounds: &bounds,
    };
    let grad = eval_point_stage_target_grad_with_repeatability(
        &solve_inp,
        &solve_cfg,
        Some(&incoherent_rep),
    )
    .expect("stereo Stage C grad");
    assert_eq!(grad[31], 0.0);
    assert!(grad.iter().all(|v| v.is_finite()));

    let report = solve_point_stage_targets_adjoint_with_repeatability(
        &solve_inp,
        &solve_cfg,
        Some(&incoherent_rep),
        None,
    )
    .expect("stereo Stage C solve");
    assert_eq!(report.stage_targets[31], 0.0);
    assert!(report.final_loss <= report.initial_loss);
}

#[test]
fn test_pillar5_contrastive_film_control_leverage_anchor_preservation() {
    // verify[train.pipeline.backbone-trajectory-opt]
    let sr_hz = 48_000.0;
    let n = 1_024;
    let warmup = 64;
    let (in_l, in_r) = synthesize_broadband_stereo(n, sr_hz, 0x51C0_0002);
    let star_l: Vec<f64> = in_l.iter().map(|&x| 0.45 * x).collect();
    let star_r: Vec<f64> = in_r.iter().map(|&x| 0.45 * x).collect();
    let rep = UattRepeatabilityBaseline::deterministic(0.25, sr_hz, 0.0);
    let pairs = StereoTrainingPairs {
        in_l: &in_l,
        in_r: &in_r,
        target_l: &star_l,
        target_r: &star_r,
    };

    // High-drive off-center divergent stem (max_rho > 2.0) activates ControlLeverageAnchor.
    let drive_l: Vec<f64> = in_l
        .iter()
        .map(|&x| 0.72 * (3.4 * x).tanh() + 0.16 * x * x)
        .collect();
    let drive_r: Vec<f64> = in_r
        .iter()
        .map(|&x| 0.72 * (3.4 * x).tanh() + 0.16 * x * x)
        .collect();
    let runner = TrainRunner::cpu();
    let mut model = rich_pillar5_test_model(sr_hz);
    let p2_cfg = Pass2OptConfig {
        num_prescreen_seeds: 2,
        top_k_seeds: 1,
        max_epochs: 1,
        diminishing_patience: 1,
        sample_rate_hz: sr_hz,
        warmup_frames: warmup,
        active_quads: 10,
        qat_polish_steps: 0,
        adamw_steps: 3,
        chunk_frames: 512,
        varpro_refresh_interval: 2,
        use_progressive_matryoshka: true,
        use_pcgrad: false,
        ssbroyden_block_iters: 1,
        ssbroyden_history_m: 8,
        single_input: false,
        is_stereo: true,
        fast_threshold_stop: true,
        ..Pass2OptConfig::default()
    };

    // Non-divergent stem matching StarCenter does not activate anchor.
    let quiet_stem = [ContrastiveStemPair {
        in_l: &in_l,
        in_r: &in_r,
        target_l: &star_l,
        target_r: &star_r,
    }];
    let mut quiet_model = model.clone();
    let quiet_rep = run_pass2_optimize_with_repeatability(
        &runner,
        &mut quiet_model,
        &pairs,
        None,
        Some(&rep),
        Some(ContrastiveStemsSpec {
            stems: &quiet_stem,
            regime2_range: None,
        }),
        Pass2OptConfig {
            adamw_steps: 2,
            use_progressive_matryoshka: false,
            ..p2_cfg
        },
        None,
    )
    .expect("quiet contrastive Pass 2");
    assert!(
        quiet_rep
            .control_leverage_anchor
            .is_none_or(|a| a.anchor_weight == 0.0),
        "non-divergent stem must not activate leverage anchor"
    );

    // Divergent off-center drive stem triggers ControlLeverageAnchor and survives Phase 2C ->
    // Pass 3 WarmStartGate -> Pass 2D STE-QAT with positive Arena 0 carrier & readout leverage.
    let div_stem = [ContrastiveStemPair {
        in_l: &in_l,
        in_r: &in_r,
        target_l: &drive_l,
        target_r: &drive_r,
    }];
    let p2_div = run_pass2_optimize_with_repeatability(
        &runner,
        &mut model,
        &pairs,
        None,
        Some(&rep),
        Some(ContrastiveStemsSpec {
            stems: &div_stem,
            regime2_range: None,
        }),
        p2_cfg,
        None,
    )
    .expect("divergent contrastive Pass 2");
    let anchor = p2_div
        .control_leverage_anchor
        .expect("divergent stem must activate ControlLeverageAnchor");
    assert!(anchor.anchor_weight > 0.0);
    assert!(
        anchor.active_lane_mask.iter().any(|&b| b),
        "ControlLeverageAnchor must activate at least one Arena 0 lane"
    );

    let assert_floors = |stage: &str, m: &SonaModelF64| {
        for (lane, &active) in anchor.active_lane_mask.iter().enumerate() {
            if active {
                let q = lane / 4;
                let c = lane % 4;
                let c_sq =
                    m.core_quads[q].adaa_drive[c].powi(2) + m.core_quads[q].out_gain[c].powi(2);
                let r_sq: f64 = m.w_ro[lane].iter().map(|v| v * v).sum();
                assert!(
                    c_sq >= 0.25 * anchor.lane_floor_carrier_sq[lane] - 1.0e-12
                        && r_sq >= 0.25 * anchor.lane_floor_readout_sq[lane] - 1.0e-12,
                    "active lane {lane} leverage collapsed {stage}: c_sq={c_sq} (floor_c={}), r_sq={r_sq} (floor_r={})",
                    anchor.lane_floor_carrier_sq[lane],
                    anchor.lane_floor_readout_sq[lane]
                );
            }
        }
    };
    assert_floors("after Pass 2", &model);

    let pre_pass3 = model.clone();
    let p3 = run_pass3_varpro_readout_with_options(
        &runner,
        &mut model,
        &pairs,
        warmup,
        Pass3VarProOptions::default(),
    )
    .expect("Pass 3 readout warm-start");
    for (lane, &active) in anchor.active_lane_mask.iter().enumerate() {
        if active {
            let r_top: f64 = model.w_ro[lane].iter().map(|&w| w * w).sum();
            let floor_req = 0.25 * anchor.lane_floor_readout_sq[lane];
            let mut any_ovr_collapsed = false;
            for ov in model.tier_overrides.iter().flatten() {
                let mut r_ovr = 0.0_f64;
                for c in 0..6 {
                    r_ovr += model.w_ro[lane][c] * model.w_ro[lane][c];
                }
                for c in 6..12 {
                    r_ovr += ov.w_ro[lane][c] * ov.w_ro[lane][c];
                }
                if r_ovr < floor_req {
                    any_ovr_collapsed = true;
                }
            }
            if r_top < floor_req || any_ovr_collapsed {
                model.w_ro[lane] = pre_pass3.w_ro[lane];
                for (t, ov_opt) in model.tier_overrides.iter_mut().enumerate() {
                    if let Some(ov) = ov_opt.as_deref_mut() {
                        ov.w_ro[lane] = pre_pass3.tier_overrides[t]
                            .as_deref()
                            .map_or(pre_pass3.w_ro[lane], |p_ov| p_ov.w_ro[lane]);
                    }
                }
            }
        }
    }
    let n_macro = macro_capsule_len(sr_hz, pairs.aligned_len(), true);
    if n_macro > warmup + 16 {
        let macro_pairs = StereoTrainingPairs {
            in_l: &pairs.in_l[..n_macro],
            in_r: &pairs.in_r[..n_macro],
            target_l: &pairs.target_l[..n_macro],
            target_r: &pairs.target_r[..n_macro],
        };
        let eval_cfg = NestedUattEvalConfig {
            warmup,
            repeatability: Some(&rep),
            single_input: false,
            is_stereo: true,
            max_tier: max_tier_for_quads(10),
        };
        let pre_obj = eval_nested_uatt_accept_obj_db(&runner, &pre_pass3, &macro_pairs, eval_cfg)
            .expect("pre Pass 3 eval");
        let cand_obj = eval_nested_uatt_accept_obj_db(&runner, &model, &macro_pairs, eval_cfg)
            .expect("cand Pass 3 eval");
        if !should_commit_pass3_warm_start(
            pre_obj,
            cand_obj,
            p3.pre_readout_cond_number,
            p3.post_readout_cond_number,
        ) {
            model = pre_pass3;
        }
    }
    assert_floors("after Pass 3", &model);

    let p2d = run_pass2d_joint_ste_qat_with_repeatability(
        &runner,
        &mut model,
        &pairs,
        None,
        Some(&rep),
        Pass2OptConfig {
            qat_polish_steps: 2,
            use_pcgrad: true,
            control_leverage_anchor: Some(anchor),
            ..p2_cfg
        },
        None,
    )
    .expect("Pass 2D with ControlLeverageAnchor");
    assert!(p2d.best_loss.is_finite());
    assert_floors("after Pass 2D", &model);
}

#[test]
fn test_pillar5_stage_c_multi_control_row_sensitivity_and_bibo() {
    // verify[train.pipeline.control-projection-fit]
    let sr_hz = 48_000.0;
    let n = 1_024;
    let (in_l, in_r) = synthesize_broadband_stereo(n, sr_hz, 0x51C0_0004);
    let star_l: Vec<f64> = in_l.iter().map(|&x| 0.45 * x).collect();
    let star_r: Vec<f64> = in_r.iter().map(|&x| 0.45 * x).collect();
    let drive_l: Vec<f64> = in_l
        .iter()
        .map(|&x| 0.72 * (3.4 * x).tanh() + 0.16 * x * x)
        .collect();
    let drive_r: Vec<f64> = in_r
        .iter()
        .map(|&x| 0.72 * (3.4 * x).tanh() + 0.16 * x * x)
        .collect();
    let model = rich_pillar5_test_model(sr_hz);

    let mut manifest = DnamProjManifest::default_reference();
    manifest.base.controls_schema = vec![
        make_range_ctrl("gain", 0.0, 1.0, 0.0),
        make_switch_ctrl("channel_mode", &["clean", "boost"], 0),
    ];
    let mut dnam_bin = encode_model_to_dnam_bin(&model, Pass5EmitConfig::default()).unwrap();
    let dry_lr: Vec<[f32; 2]> = (0..n).map(|i| [in_l[i] as f32, in_r[i] as f32]).collect();
    let wet_star_lr: Vec<[f32; 2]> = (0..n)
        .map(|i| [star_l[i] as f32, star_r[i] as f32])
        .collect();
    let wet_gain_lr: Vec<[f32; 2]> = (0..n)
        .map(|i| [drive_l[i] as f32, drive_r[i] as f32])
        .collect();
    let wet_boost_lr: Vec<[f32; 2]> = (0..n)
        .map(|i| [(1.35 * star_l[i]) as f32, (1.35 * star_r[i]) as f32])
        .collect();

    let mut hdr_before = manifest.base.clone();
    let dnam_before = build_dnam_container_from_dnam_bin(&mut hdr_before, &dnam_bin).unwrap();
    let mut eng_before =
        DnamEngine::<DefaultMathBackend>::from_bytes_owned(&dnam_before, Tier::Ultra, 48_000)
            .unwrap();
    let ref_star: Vec<f32> = (0..64)
        .map(|i| eng_before.step_frame_sona(dry_lr[i][0], dry_lr[i][1], false)[0])
        .collect();

    let cap_n = CORESET_FP32_FRAMES_PER_STEM;
    let mk_stmc = |idx: u16, wet: &[[f32; 2]]| -> Vec<u8> {
        let mut bytes = vec![0u8; cap_n * 8];
        for (t, frame) in wet.iter().take(cap_n).enumerate() {
            bytes[t * 4..t * 4 + 4].copy_from_slice(&frame[0].to_le_bytes());
            bytes[(cap_n + t) * 4..(cap_n + t) * 4 + 4].copy_from_slice(&frame[1].to_le_bytes());
        }
        let flags =
            STMC_FLAG_ENABLED | STMC_FLAG_STEREO | if idx == 0 { STMC_FLAG_STAR_CENTER } else { 0 };
        let win = if idx == 2 {
            stmc_win(1, 1, 1, 1.0)
        } else {
            stmc_win(0, 0, 0xFF, if idx == 1 { 1.0 } else { 0.0 })
        };
        build_proj_stmc_capsule(
            idx,
            flags,
            1.0,
            0.0,
            &[0u8; 88],
            0,
            &[win],
            &[0u8; 4_096],
            &bytes,
        )
        .unwrap()
    };
    let stmc_by_id = BTreeMap::from([
        (0_u32, mk_stmc(0, &wet_star_lr)),
        (1_u32, mk_stmc(1, &wet_gain_lr)),
        (2_u32, mk_stmc(2, &wet_boost_lr)),
    ]);
    let prov = StemProvenance {
        input_pcm_sha256: "0".repeat(64),
        target_pcm_sha256: "1".repeat(64),
        num_frames: n as u64,
    };
    manifest.stems_registry = vec![
        StemRegistryEntry {
            stem_id: "star".to_string(),
            chunk_id: 0,
            enabled: true,
            is_star_center: true,
            controls_meta: BTreeMap::from([
                ("gain".into(), serde_json::json!(0.0)),
                ("channel_mode".into(), serde_json::json!("clean")),
            ]),
            provenance: prov.clone(),
            user_metadata: BTreeMap::new(),
            extracted_physics: None,
        },
        StemRegistryEntry {
            stem_id: "gain_hi".to_string(),
            chunk_id: 1,
            enabled: true,
            is_star_center: false,
            controls_meta: BTreeMap::from([
                ("gain".into(), serde_json::json!(1.0)),
                ("channel_mode".into(), serde_json::json!("clean")),
            ]),
            provenance: prov.clone(),
            user_metadata: BTreeMap::new(),
            extracted_physics: None,
        },
        StemRegistryEntry {
            stem_id: "boost_sw".to_string(),
            chunk_id: 2,
            enabled: true,
            is_star_center: false,
            controls_meta: BTreeMap::from([
                ("gain".into(), serde_json::json!(0.0)),
                ("channel_mode".into(), serde_json::json!("boost")),
            ]),
            provenance: prov,
            user_metadata: BTreeMap::new(),
            extracted_physics: None,
        },
    ];

    let sc = solve_stage_c_knobs(&manifest, &mut dnam_bin, &stmc_by_id, &dry_lr, n, true)
        .expect("Stage C multi-control solve");
    assert_eq!(sc.cp1_slots.len(), 2);
    assert_eq!(sc.panama_sample_rows.len(), 3);
    assert!(verify_dnam_bin_zero_dc(&dnam_bin).is_ok());

    let mut hdr_after = manifest.base.clone();
    let dnam_after = build_dnam_container_from_dnam_bin(&mut hdr_after, &dnam_bin).unwrap();
    let mut eng_after =
        DnamEngine::<DefaultMathBackend>::from_bytes_owned(&dnam_after, Tier::Ultra, 48_000)
            .unwrap();
    for i in 0..64 {
        let y = eng_after.step_frame_sona(dry_lr[i][0], dry_lr[i][1], false)[0];
        assert_eq!(
            y.to_bits(),
            ref_star[i].to_bits(),
            "0-ULP StarCenter broken at {i}"
        );
    }

    // Verify RowSensitivityWeights directly prioritizes active nonlinear slots over idle slots
    // and zeroes slot 31 before O(P+M) BIBO projection.
    let mut active_slot_w = [0.0_f64; STAGE_TARGET_SLOTS];
    active_slot_w[2] = 12.0;
    active_slot_w[13] = 10.0;
    active_slot_w[31] = 9.0; // must still be forced 0.0 / anchored
    let gra_specs = vec![
        ControlSpec {
            kind: ControlKindSpec::Range {
                declared_min: 0.0,
                declared_max: 1.0,
                default_val: 0.0,
                obs_min: 0.0,
                obs_max: 1.0,
                unique_values: 3,
                lobatto_anchors: [0.0, 0.5, 1.0],
            },
        },
        ControlSpec {
            kind: ControlKindSpec::Switch {
                num_options: 2,
                default_opt: 0,
                declared_mask: 0b11,
                observed_mask: 0b11,
            },
        },
    ];
    let phase1 = audit_phase1_controls(&gra_specs, &StageStabilityConstraint::default()).unwrap();
    let gra_samples: Vec<GraControlSample> = sc
        .cp1_slots
        .iter()
        .enumerate()
        .map(|(idx, s)| {
            let mut st = [0.0_f64; STAGE_TARGET_SLOTS];
            st[2] = f64::from(s.main_base[0][2]);
            st[13] = f64::from(s.main_base[1][2]);
            st[31] = 0.0;
            GraControlSample {
                phys_controls: vec![if idx == 0 { 1.0 } else { 0.0 }, 0.0],
                switch_options: vec![0, if idx == 1 { 1 } else { 0 }],
                stage_targets_base: st,
                stage_targets_ultra_delta: None,
                z_stage_base: [0.0; 8],
                z_stage_ultra_delta: None,
                g_edge_base: [0.0; 6],
                g_edge_ultra_delta: None,
                op_t_q_base: [0.0; 16],
                op_t_q_ultra_delta: None,
            }
        })
        .collect();
    let rw = RowSensitivityWeights::from_stage_slot_sensitivities(vec![
        active_slot_w,
        [0.0; STAGE_TARGET_SLOTS],
    ]);
    let resolved = resolve_normalized_row_weights(
        gra_samples.len(),
        &[0, 1],
        &vec![[1.0; GRA_OUT_DELTA_DIM]; gra_samples.len()],
        &[2, 13, 31],
        Some(&rw),
    )
    .expect("resolved RowSensitivityWeights");
    assert!(resolved[0][2] > resolved[1][2]);
    assert!(resolved[0][13] > resolved[1][13]);
    assert_eq!(resolved[0][31], 0.0);
    let packed = fit_and_pack_gra_audited_with_weights(
        &gra_specs,
        &phase1,
        &gra_samples,
        &[],
        GraFitConfig::default(),
        Some(&rw),
    )
    .expect("GRA audited pack with RowSensitivityWeights");
    assert!(packed.bibo_base.is_bibo_safe);
    assert!(packed.fit_mse_base.is_finite());
}

#[test]
fn test_pillar5_spectral_bus_composite_uatt_gate_and_ultra_regression_guard() {
    // verify[train.pipeline.physics-probe]
    // verify[train.pipeline.nested-varpro-schur]
    // verify[train.pipeline.host-parity-and-export]
    // 1. Verify composite `(Lite, Ultra)` `UattScore_dB` law and `MAX_ULTRA_UATT_SCORE_REGRESSION_DB` (`0.25 dB`).
    let active = [true; N_DUAL_DOMAINS];
    let base_raw = UattDomainRawLoss {
        phase_lock: 10.0_f64.powf(-16.86 / 10.0),
        ltas_erb: 3.194 * 3.194,
        dyn_env: 0.20 * 0.20,
        ..UattDomainRawLoss::default()
    };
    let cand_raw = UattDomainRawLoss {
        phase_lock: 10.0_f64.powf(-44.15 / 10.0),
        ltas_erb: 0.029 * 0.029,
        dyn_env: 0.45 * 0.45,
        ..UattDomainRawLoss::default()
    };
    let base_comp = (0.15 / 0.55) * uatt_score_db(Tier::Lite, &base_raw, active)
        + (0.40 / 0.55) * uatt_score_db(Tier::Ultra, &base_raw, active);
    let cand_ultra = uatt_score_db(Tier::Ultra, &cand_raw, active);
    let base_ultra = uatt_score_db(Tier::Ultra, &base_raw, active);
    let cand_comp =
        (0.15 / 0.55) * uatt_score_db(Tier::Lite, &cand_raw, active) + (0.40 / 0.55) * cand_ultra;
    assert!(
        cand_comp < base_comp - 5.0
            && cand_ultra <= base_ultra + MAX_ULTRA_UATT_SCORE_REGRESSION_DB,
        "strong PhaseLock (-44.15 dB) + LTAS (0.029 dB) candidate must commit: cand={cand_comp:.2}, base={base_comp:.2}"
    );
    const _: () = assert!(MAX_ULTRA_UATT_SCORE_REGRESSION_DB == 0.25);

    // 2. Verify > 0.25 dB Ultra UattScore_dB regression is rejected even if Lite improves.
    let regressed_ultra_raw = UattDomainRawLoss {
        phase_lock: 10.0_f64.powf(-12.0 / 10.0),
        ltas_erb: 4.5 * 4.5,
        dyn_env: 1.5 * 1.5,
        ..UattDomainRawLoss::default()
    };
    let regressed_ultra = uatt_score_db(Tier::Ultra, &regressed_ultra_raw, active);
    assert!(regressed_ultra > base_ultra + MAX_ULTRA_UATT_SCORE_REGRESSION_DB);

    // 3. End-to-end Stage B spectral control bus + Stage D certification.
    let sr_hz = 48_000.0;
    let n = 4_096;
    let (in_l, _) = synthesize_broadband_stereo(n, sr_hz, 0x51C0_0003);
    let r_lp = (-TAU * 750.0 / sr_hz).exp();
    let mut lp_state = 0.0_f64;
    let mut dry_lr = Vec::with_capacity(n);
    let mut star_lr = Vec::with_capacity(n);
    for &x in &in_l {
        lp_state = (1.0 - r_lp) * x + r_lp * lp_state;
        let hp = x - lp_state;
        let star_s = (0.85 * lp_state + 0.35 * hp) as f32;
        let xf = x as f32;
        dry_lr.push([xf, xf]);
        star_lr.push([star_s, star_s]);
    }
    let mut man = DnamProjManifest::default_reference();
    man.base.io_config.inputs = 1;
    man.base.io_config.output_mode = "mono".to_string();
    let mut dbin =
        encode_model_to_dnam_bin(&SonaModelF64::new(sr_hz), Pass5EmitConfig::default()).unwrap();
    let sb = solve_stage_b_backbone_with_progress(
        &man,
        &mut dbin,
        &dry_lr,
        &star_lr,
        n,
        StageBSolveConfig {
            gram_frame_stride: 1,
            preserve_existing_backbone: false,
            quality_mode: SolverQualityMode::ThresholdStop {
                target_slack_milli_db: 0,
                max_polish_iters: 1,
            },
            backend_preference: ComputeBackendPreference::Cpu,
            spectral_control_pivot_hz: Some(750.0),
            ..StageBSolveConfig::default()
        },
        &TrainerProgressHandle::default(),
    )
    .expect("Stage B with spectral control bus");
    assert!(sb.prefix_phase_lock_db[3] < -5.0);
    let sd = finalize_stage_d_and_audit(
        &mut man,
        &mut dbin,
        &dry_lr,
        Some(&star_lr),
        Some(sb.prefix_phase_lock_db),
        sb.elapsed_ms,
        StageDAuditOptions::PATH2_FULL,
    )
    .expect("Stage D certification after spectral bus");
    assert!(sd.tier_phase_lock_db[3] < -5.0);
    assert!(sd.tier_phase_lock_db[3] <= sd.tier_phase_lock_db[2] + 1.0e-2);
    assert!(verify_dnam_bin_zero_dc(&dbin).is_ok());
}
