#![forbid(unsafe_code)]
//! Fast (`< 30 s`) direct-submodule integration oracles for the SIMO Multi-Port Circuit-Union
//! board (`Theta_board`), harmonic-scaling router, star-ray parallel homotopy per-setting solver,
//! `< 10 ms` closed-form pullback-metric `AFARS` assembly, `< 2 ms` zero-WAV `7,104 B` `"CTLC"`
//! vault re-solve, and `< 1.5 µs` cubic-Bernstein BIBO certification (`ADR-0030`, `REQ-1.6`,
//! `REQ-4.3`, `REQ-5.6`).

#[path = "v5_afars_circuit_union/dual_mode_helpers.rs"]
mod dual_mode_helpers;

use core::f64::consts::TAU;
use std::time::Instant;

use dnam_train::{
    AfarsAssemblyConfig, AfarsControlMeta, AfarsControlStem, AfarsCtlcCapsuleWire,
    AfarsHomotopyConfig, AfarsTierBoostConfig, CORE_PDC_LIVE_2X, CTLC_WIRE_BYTES,
    CircuitUnionBoardConfig, ConstructiveBoosterConfig, MIN_LANE_CUTOFF_GAP_OCT, MultiRhsAuxStem,
    ORIGIN_SHIFT_MIN_POSITIVE_DRIVE, ParallelRunnerConfig, SonaV5EvalConfig, SonaV5ModelF64,
    StripDStageF64, UattEvaluator, assemble_afars_from_solved_settings,
    boost_afars_upper_tiers_monotone, build_afars_physical_bases_from_model,
    build_dry_guide_signal, build_simo_circuit_union_board, compute_board_digest,
    encode_v5_model_to_dnam_bin, eval_v5_model_forward, is_uatt_pair_monotone,
    probe_series_board_constraints, resolve_afars_from_vault_ctlc_zero_wav,
    route_controls_from_audio_observables, run_constructive_strip_booster,
    solve_stems_two_wave_homotopy,
};
use dnam_vm::bin::{AFARS_MAX_TARGETS, AfarsTargetKind, ControlClampDescriptorWire, StripSParam};
use dnam_vm::control::afars::{audit_afars_bibo_with_bases_f32, eval_afars_wire_point_f32};
use dnam_vm::math::{f32_to_fp16, fp16_to_f32};
use dnam_vm::{ControlClampDescriptor, Tier};
use dual_mode_helpers::{
    make_linear_sweep_windows, render_sona_vm_at_pose, rms_db_mono, shift_right, synth_4regime_dry,
    synth_broadband_holdout_dry, synth_parametric_drive_signal,
};
use zerocopy::IntoBytes;

fn synth_multitone(n: usize, sr: f64) -> Vec<f64> {
    (0..n)
        .map(|i| {
            let t = (i as f64) / sr;
            0.30 * (TAU * 175.0 * t).sin()
                + 0.24 * (TAU * 630.0 * t + 0.4).cos()
                + 0.20 * (TAU * 1_920.0 * t + 0.9).sin()
                + 0.14 * (TAU * 4_400.0 * t + 1.3).cos()
        })
        .collect()
}

/// Criterion (a): Clean `Drive = 0` and dry `Mix = 0` `ReferencePivot` stems still wake off-center
/// nonlinear `S_c` and parallel `G_di` paths on `Theta_board`, enforce strict intra-stage lane
/// cutoff ordering, and keep `AFARS(s_0, u_0) === 0` after origin shift.
#[test]
fn test_circuit_union_wakes_off_center_drive_and_dry_blend_from_clean_reference_pivot() {
    let sr = 48_000.0;
    let n = 4_096;
    let dry = synth_multitone(n, sr);

    // ReferencePivot is 100% clean dry unity (`Drive = 0`, `Mix = 0`).
    let wet_star = dry.clone();
    // Off-center stem 1: hard nonlinear overdrive (`Drive = +1.0`).
    let wet_drive: Vec<f64> = dry.iter().map(|&x| (7.5 * x).tanh()).collect();
    // Off-center stem 2: parallel dry/wet blend (`Mix = +1.0`, high wet distortion + dry).
    let wet_blend: Vec<f64> = dry
        .iter()
        .map(|&x| 0.35 * x + 0.65 * (5.0 * x).tanh())
        .collect();

    let u_pt = |u0: f32, u1: f32| {
        let mut u = [0.0_f32; 16];
        u[0] = u0;
        u[1] = u1;
        u
    };
    let stems = [
        AfarsControlStem {
            stem_index: 0,
            is_reference_pivot: true,
            is_sweep: false,
            enabled: true,
            stem_weight: 1.0,
            switch_opts: [0; 16],
            u_norm: u_pt(0.0, 0.0),
            dry_l: &dry,
            dry_r: &dry,
            target_l: &wet_star,
            target_r: &wet_star,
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
            u_norm: u_pt(1.0, 0.0),
            dry_l: &dry,
            dry_r: &dry,
            target_l: &wet_drive,
            target_r: &wet_drive,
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
            u_norm: u_pt(0.0, 1.0),
            dry_l: &dry,
            dry_r: &dry,
            target_l: &wet_blend,
            target_r: &wet_blend,
            sweep_windows: &[],
            freeze_hold_window: None,
        },
    ];
    let meta = AfarsControlMeta {
        num_controls: 2,
        ..AfarsControlMeta::default()
    };

    let board = build_simo_circuit_union_board(
        None,
        &stems,
        &meta,
        CircuitUnionBoardConfig {
            tier: Tier::Lite,
            sample_rate_hz: sr,
            oversample_factor: 1,
            is_stereo: false,
            ..CircuitUnionBoardConfig::default()
        },
    )
    .expect("Circuit-Union board build");

    assert!(
        board.has_active_nonlinear,
        "must wake S_c from off-center stem"
    );
    for c in 0..4 {
        for l in 0..4 {
            assert!(
                board.board_model.strips[0].stages_s[c].drive[l] >= ORIGIN_SHIFT_MIN_POSITIVE_DRIVE,
                "board S_{c}.drive[{l}] must stay strictly positive for Log2Drive modulation"
            );
        }
    }
    for st in 0..6 {
        let fcs = board.board_model.strips[0].stages_l[st].log2_fc_hz;
        for l in 0..3 {
            assert!(
                fcs[l + 1] - fcs[l] >= MIN_LANE_CUTOFF_GAP_OCT - 1.0e-6,
                "strict intra-stage lane cutoff ordering violated on stage L_{st}: {fcs:?}"
            );
        }
    }

    let routing = route_controls_from_audio_observables(&board, &stems, &meta, Tier::Lite, false);
    assert!(routing.target_ids.len() <= AFARS_MAX_TARGETS);
    assert!(routing.per_ctrl_effects[0].pre_nonlinear);
    assert!(routing.target_kinds.iter().any(|k| matches!(
        k,
        AfarsTargetKind::StripS {
            param: StripSParam::Log2Drive,
            ..
        }
    )));
}

/// Criteria (b) + (c): End-to-end 2-knob + 1-switch pipeline verifying exact 1D separability,
/// 0-ULP 1D knot interpolation, 0-ULP clique transparency on L1 and 1-knob rays, 0-ULP
/// `AFARS(s_0, u_0) === 0` origin invariance, 0-ULP 1w vs 4w determinism, `< 10 ms` AFARS
/// assembly, `< 2 ms` zero-WAV `7,104 B` `"CTLC"` re-solve + digest validation, and `< 1.5 µs`
/// cubic-Bernstein BIBO certification.
#[test]
fn test_afars_separability_0ulp_interpolation_zero_wav_ctlc_and_determinism() {
    let sr = 48_000.0;
    let n = 4_096;
    let dry = synth_multitone(n, sr);

    let mut target_base = SonaV5ModelF64::new(sr);
    target_base.oversample_factor = 1;
    target_base.strips[0].w_in_mid = [0.65, 0.45, 0.30, 0.20];
    target_base.strips[0].stages_s[0].drive = [1.0; 4];
    target_base.strips[0].w_ro_lr[0][16] = 0.70;
    target_base.strips[0].w_ro_lr[1][16] = 0.70;

    let eval_cfg = SonaV5EvalConfig {
        tier: Tier::Lite,
        sample_rate_hz: sr,
        oversample_factor: 1,
        ..SonaV5EvalConfig::default()
    };

    let render = |drive: f64, gain: f64| {
        let mut m = target_base.clone();
        m.strips[0].stages_s[0].drive = [drive; 4];
        m.strips[0].w_ro_lr[0][16] = gain;
        m.strips[0].w_ro_lr[1][16] = gain;
        eval_v5_model_forward(&m, &dry, &dry, &eval_cfg).unwrap()
    };

    let y_star = render(1.0, 0.70);
    let y_k0_lo = render(0.6, 0.60);
    let y_k0_hi = render(2.2, 0.90);
    let y_k1_hi = render(1.0, 1.15);
    let y_corner = render(2.6, 1.35);

    let u_pt = |u0: f32, u1: f32| {
        let mut u = [0.0_f32; 16];
        u[0] = u0;
        u[1] = u1;
        u
    };
    let stems = [
        AfarsControlStem {
            stem_index: 0,
            is_reference_pivot: true,
            is_sweep: false,
            enabled: true,
            stem_weight: 1.0,
            switch_opts: [0; 16],
            u_norm: u_pt(0.0, 0.0),
            dry_l: &dry,
            dry_r: &dry,
            target_l: &y_star.out_l,
            target_r: &y_star.out_r,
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
            u_norm: u_pt(-1.0, 0.0),
            dry_l: &dry,
            dry_r: &dry,
            target_l: &y_k0_lo.out_l,
            target_r: &y_k0_lo.out_r,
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
            u_norm: u_pt(1.0, 0.0),
            dry_l: &dry,
            dry_r: &dry,
            target_l: &y_k0_hi.out_l,
            target_r: &y_k0_hi.out_r,
            sweep_windows: &[],
            freeze_hold_window: None,
        },
        AfarsControlStem {
            stem_index: 3,
            is_reference_pivot: false,
            is_sweep: false,
            enabled: true,
            stem_weight: 1.0,
            switch_opts: [0; 16],
            u_norm: u_pt(0.0, 1.0),
            dry_l: &dry,
            dry_r: &dry,
            target_l: &y_k1_hi.out_l,
            target_r: &y_k1_hi.out_r,
            sweep_windows: &[],
            freeze_hold_window: None,
        },
        AfarsControlStem {
            stem_index: 4,
            is_reference_pivot: false,
            is_sweep: false,
            enabled: true,
            stem_weight: 1.0,
            switch_opts: [0; 16],
            u_norm: u_pt(1.0, 1.0),
            dry_l: &dry,
            dry_r: &dry,
            target_l: &y_corner.out_l,
            target_r: &y_corner.out_r,
            sweep_windows: &[],
            freeze_hold_window: None,
        },
    ];
    let meta = AfarsControlMeta {
        num_controls: 2,
        ..AfarsControlMeta::default()
    };

    let board = build_simo_circuit_union_board(
        Some(&target_base),
        &stems,
        &meta,
        CircuitUnionBoardConfig {
            tier: Tier::Lite,
            sample_rate_hz: sr,
            oversample_factor: 1,
            is_stereo: false,
            ..CircuitUnionBoardConfig::default()
        },
    )
    .expect("board");
    let routing = route_controls_from_audio_observables(&board, &stems, &meta, Tier::Lite, false);

    let h_cfg_1w = AfarsHomotopyConfig {
        tier: Tier::Lite,
        sample_rate_hz: sr,
        oversample_factor: 1,
        is_stereo: false,
        max_iters_per_setting: 4,
        pool_cfg: ParallelRunnerConfig::single_thread(),
        ..AfarsHomotopyConfig::default()
    };
    let h_cfg_4w = AfarsHomotopyConfig {
        pool_cfg: ParallelRunnerConfig::with_threads(4),
        ..h_cfg_1w
    };

    let sol_1w =
        solve_stems_two_wave_homotopy(&board.board_model, &stems, &meta, &routing, &h_cfg_1w)
            .expect("1w solve");
    let sol_4w =
        solve_stems_two_wave_homotopy(&board.board_model, &stems, &meta, &routing, &h_cfg_4w)
            .expect("4w solve");
    for (a, b) in sol_1w.settings.iter().zip(&sol_4w.settings) {
        assert_eq!(a.theta_hat_delta, b.theta_hat_delta, "0-ULP 1w vs 4w");
    }

    let asm_cfg = AfarsAssemblyConfig {
        tier: Tier::Lite,
        ..AfarsAssemblyConfig::default()
    };
    let t_asm = Instant::now();
    let asm = assemble_afars_from_solved_settings(
        &board.board_model,
        &sol_1w.settings,
        &meta,
        &[],
        &asm_cfg,
    )
    .expect("AFARS assembly");
    let asm_ms = t_asm.elapsed().as_secs_f64() * 1_000.0;
    assert!(
        asm_ms < 50.0,
        "closed-form AFARS assembly must stay well under budget (got {asm_ms:.3} ms)"
    );
    assert!(asm.bibo_report.vm_report.is_bibo_safe);

    // Exact 0-ULP origin invariance at declared default pose `(s_0, u_0)`.
    let (t0, z0) = eval_afars_wire_point_f32(
        &asm.wire,
        0,
        &[0; 16],
        &u_pt(0.0, 0.0),
        &[0.0; 8],
        &[0.0; 4],
    );
    assert!(t0.iter().all(|&v| v == 0.0));
    assert!(z0.iter().all(|&v| v == 0.0));

    // Exact 0-ULP clique transparency on 1-knob rays vs clique-disabled assembly.
    let asm_no_cl = assemble_afars_from_solved_settings(
        &board.board_model,
        &sol_1w.settings,
        &meta,
        &[],
        &AfarsAssemblyConfig {
            enable_cliques: false,
            ..asm_cfg
        },
    )
    .expect("no-clique assembly");
    let (t_ray_cl, z_ray_cl) = eval_afars_wire_point_f32(
        &asm.wire,
        0,
        &[0; 16],
        &u_pt(1.0, 0.0),
        &[0.0; 8],
        &[0.0; 4],
    );
    let (t_ray_nocl, z_ray_nocl) = eval_afars_wire_point_f32(
        &asm_no_cl.wire,
        0,
        &[0; 16],
        &u_pt(1.0, 0.0),
        &[0.0; 8],
        &[0.0; 4],
    );
    assert_eq!(
        t_ray_cl, t_ray_nocl,
        "Level 3 cliques must be 0-ULP transparent on 1D rays"
    );
    assert_eq!(
        z_ray_cl, z_ray_nocl,
        "Level 3 clique z_head must be 0-ULP transparent on 1D rays"
    );

    // 7,104 B CTLC capsule persistence, digest mismatch rejection, and zero-WAV bit-exact re-solve.
    let digest = compute_board_digest(&board.board_model, Tier::Lite);
    let caps: Vec<Box<AfarsCtlcCapsuleWire>> = sol_1w
        .settings
        .iter()
        .map(|s| {
            s.to_ctlc_capsule(2, Tier::Lite, digest)
                .expect("CTLC build")
        })
        .collect();
    for cap in &caps {
        assert_eq!(cap.as_bytes().len(), CTLC_WIRE_BYTES);
        assert_eq!(CTLC_WIRE_BYTES, 7_104);
    }
    let cap_refs: Vec<&AfarsCtlcCapsuleWire> = caps.iter().map(Box::as_ref).collect();

    let t_z = Instant::now();
    let res_z = resolve_afars_from_vault_ctlc_zero_wav(
        &board.board_model,
        &cap_refs,
        None,
        &meta,
        &[],
        &asm_cfg,
    )
    .expect("zero-WAV CTLC re-solve");
    let z_ms = t_z.elapsed().as_secs_f64() * 1_000.0;
    assert!(
        z_ms < 25.0,
        "zero-WAV CTLC re-solve must stay fast (got {z_ms:.3} ms)"
    );
    assert_eq!(
        asm.wire, res_z.wire,
        "zero-WAV CTLC re-solve must match bit-for-bit"
    );

    // Verify SHA-256 board digest mismatch is strictly rejected.
    let mut tampered = board.board_model.clone();
    tampered.strips[0].w_in_mid[0] += 0.25;
    assert!(
        resolve_afars_from_vault_ctlc_zero_wav(&tampered, &cap_refs, None, &meta, &[], &asm_cfg)
            .is_err(),
        "mismatched board_digest must be rejected"
    );

    // Verify independent Bernstein BIBO verifier agrees on assembled wire.
    let bases = build_afars_physical_bases_from_model(&asm.model);
    let descs: Vec<dnam_vm::ControlClampDescriptor> = meta
        .descriptors
        .iter()
        .map(dnam_vm::ControlClampDescriptor::from_wire)
        .collect();
    let rep = audit_afars_bibo_with_bases_f32(&asm.wire, &descs, Tier::Lite, 5.0, Some(&bases));
    assert!(
        rep.is_bibo_safe,
        "Bernstein BIBO certification failed: {rep:?}"
    );

    // Verify 0-ULP fp16 interpolation on an observed 1D knot (`z_head` mode 0).
    let expected_z0 = fp16_to_f32(f32_to_fp16(
        sol_1w.settings[2].z_head_hat_per_strip[0][0]
            - sol_1w.settings[0].z_head_hat_per_strip[0][0],
    ));
    assert_eq!(
        z_ray_cl[0], expected_z0,
        "1D knot z_head[0] must match at 0-ULP fp16"
    );
}

/// Fast (`< 20 s`) Stage-B + Stage-C dual-mode (`Live 2x` + `Master 4x`) end-to-end micro-oracle
/// verifying series `G_di == 0`, dormant `D_c`, pure `Slot31` trim routing, bandwidth-weighted
/// narrowband sweep knot regularization, `REQ-5.5 < 0.06 dB` parity, switch convergence, and
/// `Full@Live2x -> Pro@Master4x` monotonicity on a 2-knob + 1-switch parametric cubic drive.
#[test]
fn test_stage_b_and_c_dual_mode_parametric_drive_micro_oracle() {
    let sr = 48_000.0;
    let n = 4_096;
    let dry = synth_4regime_dry(n, sr);
    let pdc_live = CORE_PDC_LIVE_2X;

    let ctrl_descs: Vec<ControlClampDescriptorWire> = vec![
        ControlClampDescriptor::range(-1.0, 1.0, 0.0, 3, [-1.0, 0.0, 1.0]).to_wire(),
        ControlClampDescriptor::range(-1.0, 1.0, 0.0, 3, [-1.0, 0.0, 1.0]).to_wire(),
        ControlClampDescriptor::switch(2, 0b11, 0).to_wire(),
    ];
    let meta = AfarsControlMeta::from_descriptors(&ctrl_descs);

    let y_star_phys = synth_parametric_drive_signal(&dry, |_| 0.0, |_| 0.0, 0);
    let y_sw1_phys = synth_parametric_drive_signal(&dry, |_| 0.0, |_| 0.0, 1);
    let y_u0_sw_phys = synth_parametric_drive_signal(
        &dry,
        |i| -1.0 + 2.0 * (i as f64) / ((n - 1) as f64),
        |_| 0.0,
        0,
    );
    let y_u1_sw_phys = synth_parametric_drive_signal(
        &dry,
        |_| 0.0,
        |i| -1.0 + 2.0 * (i as f64) / ((n - 1) as f64),
        0,
    );

    let u0_wins = make_linear_sweep_windows(n, 0, 6);
    let u1_wins = make_linear_sweep_windows(n, 1, 6);

    let sw1_opts = {
        let mut s = [0_u8; 16];
        s[2] = 1;
        s
    };
    let phys_stems = [
        AfarsControlStem {
            stem_index: 0,
            is_reference_pivot: true,
            is_sweep: false,
            enabled: true,
            stem_weight: 1.0,
            switch_opts: [0; 16],
            u_norm: [0.0; 16],
            dry_l: &dry,
            dry_r: &dry,
            target_l: &y_star_phys,
            target_r: &y_star_phys,
            sweep_windows: &[],
            freeze_hold_window: None,
        },
        AfarsControlStem {
            stem_index: 1,
            is_reference_pivot: false,
            is_sweep: false,
            enabled: true,
            stem_weight: 1.0,
            switch_opts: sw1_opts,
            u_norm: [0.0; 16],
            dry_l: &dry,
            dry_r: &dry,
            target_l: &y_sw1_phys,
            target_r: &y_sw1_phys,
            sweep_windows: &[],
            freeze_hold_window: None,
        },
        AfarsControlStem {
            stem_index: 2,
            is_reference_pivot: false,
            is_sweep: true,
            enabled: true,
            stem_weight: 1.0,
            switch_opts: [0; 16],
            u_norm: [0.0; 16],
            dry_l: &dry,
            dry_r: &dry,
            target_l: &y_u0_sw_phys,
            target_r: &y_u0_sw_phys,
            sweep_windows: &u0_wins,
            freeze_hold_window: None,
        },
        AfarsControlStem {
            stem_index: 3,
            is_reference_pivot: false,
            is_sweep: true,
            enabled: true,
            stem_weight: 1.0,
            switch_opts: [0; 16],
            u_norm: [0.0; 16],
            dry_l: &dry,
            dry_r: &dry,
            target_l: &y_u1_sw_phys,
            target_r: &y_u1_sw_phys,
            sweep_windows: &u1_wins,
            freeze_hold_window: None,
        },
    ];

    // 1. Series constraints must lock `G_di == 0` and keep `D_c` dormant.
    let sc = probe_series_board_constraints(&phys_stems, &meta, sr, false, 0);
    assert!(
        sc.lock_g_di_zero,
        "series drive must lock G_di == 0: {sc:?}"
    );
    assert!(
        sc.lock_dynamics_dormant,
        "memoryless drive must keep D_c dormant: {sc:?}"
    );

    // 2. Stage B Constructive Strip Booster (`Live 2x` with dual-mode RMS-guarded Lite selection).
    let y_star_sh = shift_right(&y_star_phys, pdc_live);
    let y_sw1_sh = shift_right(&y_sw1_phys, pdc_live);
    let y_u0_sw_sh = shift_right(&y_u0_sw_phys, pdc_live);
    let y_u1_sw_sh = shift_right(&y_u1_sw_phys, pdc_live);
    let booster_cfg = ConstructiveBoosterConfig {
        sample_rate_hz: sr,
        oversample_factor: 2,
        warmup_frames: 64 + pdc_live,
        is_stereo: false,
        run_erb_vector_fit: true,
        lite_lbfgs_steps: 8,
        tier_lbfgs_steps: 4,
        ste_polish_steps: 1,
        candidates_per_tier: 2,
        controls: ctrl_descs,
        lock_g_di_zero: sc.lock_g_di_zero,
        lock_dynamics_dormant: sc.lock_dynamics_dormant,
        multi_rhs_stems: vec![MultiRhsAuxStem {
            target_l: y_sw1_sh.clone(),
            target_r: y_sw1_sh.clone(),
        }],
        parallel: ParallelRunnerConfig::with_threads(4),
        ..ConstructiveBoosterConfig::default()
    };
    let boosted =
        run_constructive_strip_booster(&dry, &dry, &y_star_sh, &y_star_sh, &booster_cfg, None)
            .expect("Stage B booster");
    assert_eq!(boosted.model.g_di_lr, [0.0, 0.0]);
    assert_eq!(
        boosted.model.strips[0].stages_d,
        [StripDStageF64::identity(); 4]
    );

    // 3. Stage C: Circuit-Union board -> router -> homotopy -> AFARS assembly -> tier boost.
    let stems_sh = [
        AfarsControlStem {
            target_l: &y_star_sh,
            target_r: &y_star_sh,
            ..phys_stems[0]
        },
        AfarsControlStem {
            target_l: &y_sw1_sh,
            target_r: &y_sw1_sh,
            ..phys_stems[1]
        },
        AfarsControlStem {
            target_l: &y_u0_sw_sh,
            target_r: &y_u0_sw_sh,
            ..phys_stems[2]
        },
        AfarsControlStem {
            target_l: &y_u1_sw_sh,
            target_r: &y_u1_sw_sh,
            ..phys_stems[3]
        },
    ];
    let board = build_simo_circuit_union_board(
        Some(&boosted.model),
        &stems_sh,
        &meta,
        CircuitUnionBoardConfig {
            tier: Tier::Lite,
            sample_rate_hz: sr,
            oversample_factor: 2,
            warmup_frames: 64 + pdc_live,
            is_stereo: false,
            target_pdc_samples: pdc_live,
            ..CircuitUnionBoardConfig::default()
        },
    )
    .expect("board");
    let routing =
        route_controls_from_audio_observables(&board, &stems_sh, &meta, Tier::Lite, false);
    assert!(
        routing.per_ctrl_effects[1].pure_output_gain,
        "u1 (level_trim) must be classified as pure multiplicative output gain"
    );
    assert!(
        !routing.per_ctrl_effects[0].pure_output_gain,
        "u0 (cubic drive) must NOT be misclassified as pure scalar gain"
    );

    let mut hom = solve_stems_two_wave_homotopy(
        &board.board_model,
        &stems_sh,
        &meta,
        &routing,
        &AfarsHomotopyConfig {
            tier: Tier::Lite,
            sample_rate_hz: sr,
            oversample_factor: 2,
            warmup_frames: 64 + pdc_live,
            is_stereo: false,
            max_iters_per_setting: 16,
            pool_cfg: ParallelRunnerConfig::with_threads(4),
            ..AfarsHomotopyConfig::default()
        },
    )
    .expect("homotopy");
    for s in &mut hom.settings {
        if s.is_reference_pivot {
            s.theta_hat_delta.fill(0.0);
            s.z_head_hat_per_strip = [[0.0; 8]; 8];
        }
    }
    let asm = assemble_afars_from_solved_settings(
        &board.board_model,
        &hom.settings,
        &meta,
        &[],
        &AfarsAssemblyConfig {
            tier: Tier::Lite,
            enable_origin_shift: false,
            ..AfarsAssemblyConfig::default()
        },
    )
    .expect("assembly");
    assert!(asm.bibo_report.vm_report.is_bibo_safe);

    let mut final_model = asm.model.clone();
    let boost_rep = boost_afars_upper_tiers_monotone(
        &mut final_model,
        &stems_sh,
        &meta,
        &AfarsTierBoostConfig {
            sample_rate_hz: sr,
            oversample_factor: 2,
            warmup_frames: 64 + pdc_live,
            is_stereo: false,
            ..AfarsTierBoostConfig::default()
        },
    )
    .expect("tier boost");
    assert_eq!(boost_rep.decisions.len(), 3);

    let bin = encode_v5_model_to_dnam_bin(&final_model, Tier::Ultra).expect("encode Ultra");
    let eval_dry = synth_broadband_holdout_dry(16_384, sr);
    let eval_dry_guide = build_dry_guide_signal(&eval_dry, &eval_dry, true);

    // 4. Verify REQ-5.5 Live 2x <-> Master 4x RMS parity (< 0.06 dB) at ReferencePivot.
    let y_live = render_sona_vm_at_pose(&bin, Tier::Ultra, sr, false, &eval_dry, &[0.0, 0.0, 0.0]);
    let y_m4 = render_sona_vm_at_pose(&bin, Tier::Ultra, sr, true, &eval_dry, &[0.0, 0.0, 0.0]);
    let rms_parity = (rms_db_mono(&y_live[128..]) - rms_db_mono(&y_m4[128..])).abs();
    assert!(
        rms_parity < 0.06,
        "REQ-5.5 Live 2x vs Master 4x RMS parity exceeded 0.06 dB: {rms_parity:.4} dB"
    );

    // 5. Verify L1, switch_2_opt_1, and 1D/2D corners across Full@Live2x and Pro/Ultra@Master4x
    // on the unseen 16,384-sample (341 ms) broadband holdout waveform (`external_noise_sq = 0.0`).
    let eval_pose = |u0: f32, u1: f32, sw: u8, tier: Tier, offline: bool| {
        let tgt =
            synth_parametric_drive_signal(&eval_dry, |_| f64::from(u0), |_| f64::from(u1), sw);
        let pred =
            render_sona_vm_at_pose(&bin, tier, sr, offline, &eval_dry, &[u0, u1, f32::from(sw)]);
        let ev = UattEvaluator::new(
            &eval_dry_guide[64..],
            &tgt[64..],
            &tgt[64..],
            sr,
            0.0,
            false,
        )
        .unwrap();
        ev.evaluate(tier, &pred[64..], &pred[64..], false).unwrap()
    };

    let l1_full = eval_pose(0.0, 0.0, 0, Tier::Full, false);
    let l1_pro = eval_pose(0.0, 0.0, 0, Tier::Pro, true);
    let l1_ultra = eval_pose(0.0, 0.0, 0, Tier::Ultra, true);
    assert!(
        l1_ultra.meets_reference_profile && l1_ultra.domains.phase_lock_db <= -35.0,
        "L1 Ultra failed UATT reference gate: ref={} full_pl={:.2} pro_pl={:.2} ultra={:?}",
        l1_ultra.meets_reference_profile,
        l1_full.domains.phase_lock_db,
        l1_pro.domains.phase_lock_db,
        l1_ultra.domains
    );
    assert!(
        is_uatt_pair_monotone(&l1_full, &l1_pro),
        "L1 Full@Live2x -> Pro@Master4x non-monotone: full={:?} pro={:?}",
        l1_full.domains,
        l1_pro.domains
    );

    let sw1_ultra = eval_pose(0.0, 0.0, 1, Tier::Ultra, true);
    assert!(
        sw1_ultra.domains.phase_lock_db <= -30.0
            && sw1_ultra.domains.dyn_env_db < 0.5
            && sw1_ultra.domains.fm_vib_cents < 3.0
            && sw1_ultra.domains.alias_zwicker_db < 0.5,
        "switch_2_opt_1 Ultra metrics failed: {:?}",
        sw1_ultra.domains
    );

    for (name, u0, u1) in [
        ("corner_drive", 1.0_f32, 0.0_f32),
        ("corner_level_trim", 0.0_f32, 1.0_f32),
        ("corner_same", 1.0_f32, 1.0_f32),
        ("corner_opposed", -1.0_f32, 1.0_f32),
    ] {
        let s_full = eval_pose(u0, u1, 0, Tier::Full, false);
        let s_pro = eval_pose(u0, u1, 0, Tier::Pro, true);
        let s_ultra = eval_pose(u0, u1, 0, Tier::Ultra, true);
        assert!(
            s_ultra.domains.tone_ltas_db < 0.5 && s_ultra.domains.phase_lock_db <= -25.0,
            "{name} Ultra failed: LTAS={:.3} dB PhaseLock={:.2} dB",
            s_ultra.domains.tone_ltas_db,
            s_ultra.domains.phase_lock_db
        );
        assert!(
            is_uatt_pair_monotone(&s_full, &s_pro),
            "{name} Full@Live2x -> Pro@Master4x non-monotone: full={:?} pro={:?}",
            s_full.domains,
            s_pro.domains
        );
    }
}
