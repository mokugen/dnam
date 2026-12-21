#![forbid(unsafe_code)]
//! Data-driven Stage C audio-only divergence weighting, SIMO Circuit-Union board construction,
//! multi-control `AFARS` `< 1.5 µs` cubic-Bernstein BIBO projection, and Constructive Strip
//! Booster JND-monotonicity integration tests (`ADR-0030`, `REQ-1.6`, `REQ-1.9`, `REQ-5.6`).

use core::f64::consts::TAU;
use std::collections::BTreeMap;

use dnam_capture::CORESET_FP32_FRAMES_PER_STEM;
use dnam_capture::proj::{
    DnamProjManifest, STMC_FLAG_ENABLED, STMC_FLAG_REFERENCE_PIVOT, STMC_FLAG_STEREO,
    build_proj_stmc_capsule, verify_dnam_bin_zero_dc,
};
use dnam_capture::solver::{
    ComputeBackendPreference, SolverQualityMode, StageBSolveConfig, StageDAuditOptions,
    TrainerProgressHandle, finalize_stage_d_and_audit, solve_stage_b_backbone_with_progress,
    solve_stage_c_knobs,
};
use dnam_capture::stimulus::waveforms::{
    deterministic_seed_256, synthesize_a5_musical_transient_coreset,
};
use dnam_engine::container::build_dnam_container_from_dnam_bin;
use dnam_engine::{DnamEngine, Tier};
use dnam_train::perceptual::uatt::check_uatt_adjacent_monotone;
use dnam_train::{
    AfarsAssemblyConfig, AfarsControlMeta, AfarsControlStem, AfarsHomotopyConfig,
    CircuitUnionBoardConfig, ConstructiveBoosterConfig, SonaV5ModelF64, TrainRunner,
    assemble_afars_from_solved_settings, build_simo_circuit_union_board,
    compute_audio_only_stem_uatt_weights, encode_v5_model_to_dnam_bin,
    route_controls_from_audio_observables, run_constructive_strip_booster,
    solve_stems_two_wave_homotopy,
};
use dnam_vm::bin::DNBN_FLAG_STEREO_OUT;
use dnam_vm::control::afars::eval_afars_wire_point_f32;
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

#[test]
fn test_pillar5_audio_only_8domain_divergence_weights_and_incoherent_rotary_masking() {
    // verify[train.pipeline.backbone-trajectory-opt]
    // verify[train.pipeline.host-parity-and-export]
    let sr_hz = 48_000.0;
    let n = 4_096;
    let (in_l, in_r) = synthesize_broadband_stereo(n, sr_hz, 0x51C0_0001);
    let star_l: Vec<f64> = in_l.iter().map(|&x| 0.55 * x).collect();
    let star_r: Vec<f64> = in_r.iter().map(|&x| 0.55 * x).collect();
    let nl_l: Vec<f64> = star_l
        .iter()
        .map(|&y| 0.45 * y.max(0.0) + 0.65 * (2.8 * y + 0.55 * y * y).tanh())
        .collect();
    let nl_r: Vec<f64> = star_r
        .iter()
        .map(|&y| 0.45 * y.max(0.0) + 0.65 * (2.8 * y + 0.55 * y * y).tanh())
        .collect();

    let r_lp = (-TAU * 750.0 / sr_hz).exp();
    let (mut eq_l, mut eq_r) = (vec![0.0_f64; n], vec![0.0_f64; n]);
    let (mut st_l, mut st_r) = (0.0_f64, 0.0_f64);
    for i in 0..n {
        st_l = (1.0 - r_lp) * star_l[i] + r_lp * st_l;
        st_r = (1.0 - r_lp) * star_r[i] + r_lp * st_r;
        eq_l[i] = st_l;
        eq_r[i] = st_r;
    }

    let rms_diff = |a: &[f64], b: &[f64]| -> f64 {
        let mse: f64 =
            a.iter().zip(b).map(|(&x, &y)| (x - y).powi(2)).sum::<f64>() / (a.len().max(1) as f64);
        mse.sqrt()
    };
    let d_star = 0.0_f64;
    let d_eq = rms_diff(&star_l, &eq_l) + rms_diff(&star_r, &eq_r);
    let d_nl = rms_diff(&star_l, &nl_l) + rms_diff(&star_r, &nl_r);
    let weights = compute_audio_only_stem_uatt_weights(&[d_star, d_eq, d_nl]);
    assert_eq!(weights.len(), 3);
    assert!(weights.iter().all(|w| w.is_finite() && *w >= 1.0));
    assert!(weights[1] > weights[0] && weights[2] > weights[0]);

    // Verify label-free SIMO Circuit-Union + router detects nonlinearity without name heuristics.
    let mut manifest = DnamProjManifest::default_reference();
    manifest.base.io_config.output_mode = "stereo".to_string();
    manifest.base.controls_schema = vec![
        make_range_ctrl("ctrl_a", -1.0, 1.0, 0.0),
        make_range_ctrl("ctrl_b", -1.0, 1.0, 0.0),
    ];
    let wire_descs: Vec<_> = manifest
        .base
        .compile_clamp_descriptors()
        .unwrap()
        .iter()
        .map(|d| d.to_wire())
        .collect();
    let meta = AfarsControlMeta::from_descriptors(&wire_descs);
    let mut u_nl = [0.0_f32; 16];
    u_nl[0] = 1.0;
    let mut u_eq = [0.0_f32; 16];
    u_eq[1] = 1.0;
    let stems = [
        AfarsControlStem {
            stem_index: 0,
            is_reference_pivot: true,
            is_sweep: false,
            enabled: true,
            stem_weight: 1.0,
            switch_opts: [0; 16],
            u_norm: [0.0; 16],
            dry_l: &in_l,
            dry_r: &in_r,
            target_l: &star_l,
            target_r: &star_r,
            sweep_windows: &[],
            freeze_hold_window: None,
        },
        AfarsControlStem {
            stem_index: 1,
            is_reference_pivot: false,
            is_sweep: false,
            enabled: true,
            stem_weight: 1.0,
            switch_opts: [0; 16],
            u_norm: u_nl,
            dry_l: &in_l,
            dry_r: &in_r,
            target_l: &nl_l,
            target_r: &nl_r,
            sweep_windows: &[],
            freeze_hold_window: None,
        },
        AfarsControlStem {
            stem_index: 2,
            is_reference_pivot: false,
            is_sweep: false,
            enabled: true,
            stem_weight: 1.0,
            switch_opts: [0; 16],
            u_norm: u_eq,
            dry_l: &in_l,
            dry_r: &in_r,
            target_l: &eq_l,
            target_r: &eq_r,
            sweep_windows: &[],
            freeze_hold_window: None,
        },
    ];
    let board = build_simo_circuit_union_board(
        None,
        &stems,
        &meta,
        CircuitUnionBoardConfig {
            tier: Tier::Lite,
            sample_rate_hz: sr_hz,
            oversample_factor: 1,
            warmup_frames: 128,
            is_stereo: true,
            ..CircuitUnionBoardConfig::default()
        },
    )
    .expect("build SIMO Circuit-Union board");
    assert!(board.has_active_nonlinear);
    let routing = route_controls_from_audio_observables(&board, &stems, &meta, Tier::Lite, true);
    assert!(!routing.target_ids.is_empty());
}

#[test]
fn test_pillar5_contrastive_film_control_leverage_anchor_preservation() {
    // verify[train.pipeline.backbone-trajectory-opt]
    let sr_hz = 48_000.0;
    let n = 1_024;
    let (in_l, in_r) = synthesize_broadband_stereo(n, sr_hz, 0x51C0_0002);

    let mut manifest = DnamProjManifest::default_reference();
    manifest.base.io_config.output_mode = "stereo".to_string();
    manifest.base.controls_schema = vec![
        make_range_ctrl("drive", 0.0, 10.0, 5.0),
        make_switch_ctrl("voicing", &["Flat", "Bright"], 0),
    ];

    let mut base = SonaV5ModelF64::new(sr_hz);
    base.header_flags = DNBN_FLAG_STEREO_OUT;
    base.controls = manifest
        .base
        .compile_clamp_descriptors()
        .unwrap()
        .iter()
        .map(|d| d.to_wire())
        .collect();
    base.strips[0].w_in_mid = [0.6, 0.4, 0.3, 0.2];
    base.strips[0].stages_s[0].drive = [1.2; 4];
    base.strips[0].w_ro_lr[0][0] = 0.5;
    base.strips[0].w_ro_lr[1][0] = 0.5;
    let meta = AfarsControlMeta::from_descriptors(&base.controls);

    let star_l: Vec<f64> = in_l.iter().map(|&x| (1.2 * x).tanh() * 0.55).collect();
    let star_r: Vec<f64> = in_r.iter().map(|&x| (1.2 * x).tanh() * 0.55).collect();
    let hi_l: Vec<f64> = in_l.iter().map(|&x| (2.8 * x).tanh() * 0.72).collect();
    let hi_r: Vec<f64> = in_r.iter().map(|&x| (2.8 * x).tanh() * 0.72).collect();

    let mut sw_hi = [0_u8; 16];
    sw_hi[1] = 1;
    let mut u_hi = [0.0_f32; 16];
    u_hi[0] = 0.9;
    let stems = [
        AfarsControlStem {
            stem_index: 0,
            is_reference_pivot: true,
            is_sweep: false,
            enabled: true,
            stem_weight: 1.0,
            switch_opts: [0; 16],
            u_norm: [0.0; 16],
            dry_l: &in_l,
            dry_r: &in_r,
            target_l: &star_l,
            target_r: &star_r,
            sweep_windows: &[],
            freeze_hold_window: None,
        },
        AfarsControlStem {
            stem_index: 1,
            is_reference_pivot: false,
            is_sweep: false,
            enabled: true,
            stem_weight: 1.0,
            switch_opts: sw_hi,
            u_norm: u_hi,
            dry_l: &in_l,
            dry_r: &in_r,
            target_l: &hi_l,
            target_r: &hi_r,
            sweep_windows: &[],
            freeze_hold_window: None,
        },
    ];
    let board = build_simo_circuit_union_board(
        Some(&base),
        &stems,
        &meta,
        CircuitUnionBoardConfig {
            tier: Tier::Lite,
            sample_rate_hz: sr_hz,
            oversample_factor: 1,
            warmup_frames: 64,
            is_stereo: true,
            ..CircuitUnionBoardConfig::default()
        },
    )
    .expect("board succeeds");
    let routing = route_controls_from_audio_observables(&board, &stems, &meta, Tier::Lite, true);
    let solved = solve_stems_two_wave_homotopy(
        &board.board_model,
        &stems,
        &meta,
        &routing,
        &AfarsHomotopyConfig {
            tier: Tier::Lite,
            sample_rate_hz: sr_hz,
            oversample_factor: 1,
            warmup_frames: 64,
            is_stereo: true,
            max_iters_per_setting: 6,
            ..AfarsHomotopyConfig::default()
        },
    )
    .expect("homotopy succeeds");
    let asm = assemble_afars_from_solved_settings(
        &board.board_model,
        &solved.settings,
        &meta,
        &solved.sweep_summaries,
        &AfarsAssemblyConfig {
            tier: Tier::Lite,
            ..AfarsAssemblyConfig::default()
        },
    )
    .expect("AFARS assembly succeeds");
    assert!(asm.bibo_report.vm_report.is_bibo_safe);
    let dbin = encode_v5_model_to_dnam_bin(&asm.model, Tier::Ultra).unwrap();
    assert!(verify_dnam_bin_zero_dc(&dbin).is_ok());
}

#[test]
fn test_pillar5_stage_c_multi_control_row_sensitivity_and_bibo() {
    // verify[train.pipeline.control-projection-fit]
    let sr_hz = 48_000.0;
    let n = 1_024;
    let (in_l, in_r) = synthesize_broadband_stereo(n, sr_hz, 0x51C0_0003);

    let mut manifest = DnamProjManifest::default_reference();
    manifest.base.io_config.output_mode = "stereo".to_string();
    manifest.base.controls_schema = vec![
        make_range_ctrl("gain", 0.0, 10.0, 5.0),
        make_range_ctrl("tone", -1.0, 1.0, 0.0),
    ];
    let mut model = SonaV5ModelF64::new(sr_hz);
    model.header_flags = DNBN_FLAG_STEREO_OUT;
    model.controls = manifest
        .base
        .compile_clamp_descriptors()
        .unwrap()
        .iter()
        .map(|d| d.to_wire())
        .collect();
    model.strips[0].w_in_mid = [0.6; 4];
    model.strips[0].stages_s[0].drive = [1.1; 4];
    model.strips[0].w_ro_lr[0][0] = 0.55;
    model.strips[0].w_ro_lr[1][0] = 0.55;
    let meta = AfarsControlMeta::from_descriptors(&model.controls);

    let synth = |g: f64, s: f64| -> (Vec<f64>, Vec<f64>) {
        (
            in_l.iter().map(|&x| (g * x).tanh() * s).collect(),
            in_r.iter().map(|&x| (g * x).tanh() * s).collect(),
        )
    };
    let (sl, sr) = synth(1.2, 0.55);
    let (hl, hr) = synth(2.6, 0.75);
    let (ll, lr) = synth(0.7, 0.35);

    let mut u_hi = [0.0_f32; 16];
    u_hi[0] = 0.9;
    u_hi[1] = 0.8;
    let mut u_lo = [0.0_f32; 16];
    u_lo[0] = -0.8;
    u_lo[1] = -0.8;
    let stems = [
        AfarsControlStem {
            stem_index: 0,
            is_reference_pivot: true,
            is_sweep: false,
            enabled: true,
            stem_weight: 1.0,
            switch_opts: [0; 16],
            u_norm: [0.0; 16],
            dry_l: &in_l,
            dry_r: &in_r,
            target_l: &sl,
            target_r: &sr,
            sweep_windows: &[],
            freeze_hold_window: None,
        },
        AfarsControlStem {
            stem_index: 1,
            is_reference_pivot: false,
            is_sweep: false,
            enabled: true,
            stem_weight: 1.0,
            switch_opts: [0; 16],
            u_norm: u_hi,
            dry_l: &in_l,
            dry_r: &in_r,
            target_l: &hl,
            target_r: &hr,
            sweep_windows: &[],
            freeze_hold_window: None,
        },
        AfarsControlStem {
            stem_index: 2,
            is_reference_pivot: false,
            is_sweep: false,
            enabled: true,
            stem_weight: 1.0,
            switch_opts: [0; 16],
            u_norm: u_lo,
            dry_l: &in_l,
            dry_r: &in_r,
            target_l: &ll,
            target_r: &lr,
            sweep_windows: &[],
            freeze_hold_window: None,
        },
    ];
    let board = build_simo_circuit_union_board(
        Some(&model),
        &stems,
        &meta,
        CircuitUnionBoardConfig {
            tier: Tier::Lite,
            sample_rate_hz: sr_hz,
            oversample_factor: 1,
            warmup_frames: 64,
            is_stereo: true,
            ..CircuitUnionBoardConfig::default()
        },
    )
    .expect("board succeeds");
    let routing = route_controls_from_audio_observables(&board, &stems, &meta, Tier::Lite, true);
    let solved = solve_stems_two_wave_homotopy(
        &board.board_model,
        &stems,
        &meta,
        &routing,
        &AfarsHomotopyConfig {
            tier: Tier::Lite,
            sample_rate_hz: sr_hz,
            oversample_factor: 1,
            warmup_frames: 64,
            is_stereo: true,
            max_iters_per_setting: 8,
            ..AfarsHomotopyConfig::default()
        },
    )
    .expect("homotopy succeeds");
    let asm = assemble_afars_from_solved_settings(
        &board.board_model,
        &solved.settings,
        &meta,
        &solved.sweep_summaries,
        &AfarsAssemblyConfig {
            tier: Tier::Lite,
            ..AfarsAssemblyConfig::default()
        },
    )
    .expect("AFARS assembly succeeds");
    assert!(asm.bibo_report.vm_report.is_bibo_safe);

    // Declared default pose `(s_0, u_0)` evaluates strictly to `0-ULP` zero delta.
    let (star_t, star_z) = eval_afars_wire_point_f32(
        &asm.wire,
        Tier::Lite.index(),
        &[0; 16],
        &[0.0; 16],
        &[0.0; 8],
        &[0.0; 4],
    );
    assert!(star_t.iter().all(|&v| v.to_bits() == 0));
    assert!(star_z.iter().all(|&v| v.to_bits() == 0));

    let dbin = encode_v5_model_to_dnam_bin(&asm.model, Tier::Ultra).unwrap();
    assert!(verify_dnam_bin_zero_dc(&dbin).is_ok());
    let dnam = build_dnam_container_from_dnam_bin(&mut manifest.base.clone(), &dbin).unwrap();
    let mut eng =
        DnamEngine::<DefaultMathBackend>::from_bytes_owned(&dnam, Tier::Ultra, 48_000).unwrap();
    eng.set_control_immediate(0, 9.5);
    eng.set_control_immediate(1, 0.8);
    let y = eng.step_frame_sona(0.3, 0.3, false);
    assert!(y[0].is_finite() && y[1].is_finite());
}

#[test]
fn test_pillar5_spectral_bus_composite_uatt_gate_and_ultra_regression_guard() {
    // verify[train.pipeline.physics-probe]
    // verify[train.pipeline.nested-varpro-schur]
    // verify[train.pipeline.host-parity-and-export]
    let sr_hz = 48_000.0;
    let n = 4_096;
    let (in_l, in_r) = synthesize_broadband_stereo(n, sr_hz, 0x51C0_0004);
    let wet_l_phys: Vec<f64> = in_l.iter().map(|&x| (1.6 * x).tanh() * 0.65).collect();
    let wet_r_phys: Vec<f64> = in_r.iter().map(|&x| (1.5 * x).tanh() * 0.62).collect();
    let pdc = dnam_train::CORE_PDC_LIVE_2X;
    let mut wet_l_pdc = vec![0.0_f64; n];
    let mut wet_r_pdc = vec![0.0_f64; n];
    wet_l_pdc[pdc..].copy_from_slice(&wet_l_phys[..n - pdc]);
    wet_r_pdc[pdc..].copy_from_slice(&wet_r_phys[..n - pdc]);

    let boosted = run_constructive_strip_booster(
        &in_l,
        &in_r,
        &wet_l_pdc,
        &wet_r_pdc,
        &ConstructiveBoosterConfig {
            sample_rate_hz: sr_hz,
            oversample_factor: 2,
            warmup_frames: 128,
            is_stereo: true,
            lite_lbfgs_steps: 6,
            tier_lbfgs_steps: 3,
            ste_polish_steps: 1,
            candidates_per_tier: 1,
            ..ConstructiveBoosterConfig::default()
        },
        Some(&TrainRunner::cpu()),
    )
    .expect("constructive strip booster succeeds");
    assert!(check_uatt_adjacent_monotone(&boosted.tier_summaries));

    // Also exercise Stage B -> Stage C -> Stage D end-to-end on a 2-stem stereo project.
    let mut manifest = DnamProjManifest::default_reference();
    manifest.base.io_config.output_mode = "stereo".to_string();
    manifest.base.controls_schema = vec![make_range_ctrl("drive", 0.0, 10.0, 5.0)];
    let dry_lr: Vec<[f32; 2]> = in_l
        .iter()
        .zip(&in_r)
        .map(|(&l, &r)| [l as f32, r as f32])
        .collect();
    let wet_lr: Vec<[f32; 2]> = wet_l_phys
        .iter()
        .zip(&wet_r_phys)
        .map(|(&l, &r)| [l as f32, r as f32])
        .collect();

    let mut dbin = boosted.dnam_bin;
    let sb = solve_stage_b_backbone_with_progress(
        &manifest,
        &mut dbin,
        &dry_lr,
        &wet_lr,
        0,
        StageBSolveConfig {
            preserve_existing_backbone: true,
            quality_mode: SolverQualityMode::ThresholdStop {
                target_slack_milli_db: 0,
                max_polish_iters: 1,
            },
            backend_preference: ComputeBackendPreference::Cpu,
            ..StageBSolveConfig::default()
        },
        &TrainerProgressHandle::default(),
    )
    .unwrap();
    let mut wet_bytes = Vec::with_capacity(CORESET_FP32_FRAMES_PER_STEM * 8);
    for i in 0..CORESET_FP32_FRAMES_PER_STEM {
        let [l, r] = wet_lr[i % wet_lr.len()];
        wet_bytes.extend_from_slice(&l.to_le_bytes());
        wet_bytes.extend_from_slice(&r.to_le_bytes());
    }
    let stmc = build_proj_stmc_capsule(
        0,
        STMC_FLAG_ENABLED | STMC_FLAG_REFERENCE_PIVOT | STMC_FLAG_STEREO,
        1.0,
        0.0,
        &[0u8; 88],
        32,
        &[stmc_win(0, 0, 0xFF, 5.0)],
        &[0u8; 4_096],
        &wet_bytes,
    )
    .unwrap();
    let mut stmc_map = BTreeMap::new();
    stmc_map.insert(0, stmc);
    let _sc = solve_stage_c_knobs(&manifest, &mut dbin, &stmc_map, &dry_lr, n, false).unwrap();
    let sd = finalize_stage_d_and_audit(
        &mut manifest,
        &mut dbin,
        &dry_lr,
        Some(&wet_lr),
        Some(sb.prefix_phase_lock_db),
        sb.elapsed_ms,
        StageDAuditOptions::PATH2_POST_STAGE_B_FAST_STOP,
    )
    .unwrap();
    assert!(sd.tier_phase_lock_db.iter().all(|v| v.is_finite()));
    assert!(verify_dnam_bin_zero_dc(&dbin).is_ok());
}
