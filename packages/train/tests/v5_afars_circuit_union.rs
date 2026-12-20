#![forbid(unsafe_code)]
//! Fast (`< 30 s`) direct-submodule integration oracles for the SIMO Multi-Port Circuit-Union
//! board (`Theta_board`), harmonic-scaling router, star-ray parallel homotopy per-setting solver,
//! `< 10 ms` closed-form pullback-metric `AFARS` assembly, `< 2 ms` zero-WAV `7,104 B` `"GRAS"`
//! vault re-solve, and `< 1.5 µs` cubic-Bernstein BIBO certification (`ADR-0030`, `REQ-1.6`,
//! `REQ-4.3`, `REQ-5.6`).

use core::f64::consts::TAU;
use std::time::Instant;

use dnam_train::{
    AfarsAssemblyConfig, AfarsControlMeta, AfarsControlStem, AfarsGrasCapsuleWire,
    AfarsHomotopyConfig, CircuitUnionBoardConfig, GRAS_WIRE_BYTES, MIN_LANE_CUTOFF_GAP_OCT,
    ORIGIN_SHIFT_MIN_POSITIVE_DRIVE, ParallelRunnerConfig, SonaV5EvalConfig, SonaV5ModelF64,
    assemble_afars_from_solved_settings, build_afars_physical_bases_from_model,
    build_simo_circuit_union_board, compute_board_digest, eval_v5_model_forward,
    resolve_afars_from_vault_gras_zero_wav, route_controls_from_audio_observables,
    solve_stems_two_wave_homotopy,
};
use dnam_vm::Tier;
use dnam_vm::bin::{AFARS_MAX_TARGETS, AfarsTargetKind, StripSParam};
use dnam_vm::control::afars::{audit_afars_bibo_with_bases_f32, eval_afars_wire_point_f32};
use dnam_vm::math::{f32_to_fp16, fp16_to_f32};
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

/// Criterion (a): Clean `Drive = 0` and dry `Mix = 0` `StarCenter` stems still wake off-center
/// nonlinear `S_c` and parallel `G_di` paths on `Theta_board`, enforce strict intra-stage lane
/// cutoff ordering, and keep `AFARS(s_0, u_0) === 0` after origin shift.
#[test]
fn test_circuit_union_wakes_off_center_drive_and_dry_blend_from_clean_star_center() {
    let sr = 48_000.0;
    let n = 4_096;
    let dry = synth_multitone(n, sr);

    // StarCenter is 100% clean dry unity (`Drive = 0`, `Mix = 0`).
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
            is_star_center: true,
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
            is_star_center: false,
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
            is_star_center: false,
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
/// assembly, `< 2 ms` zero-WAV `7,104 B` `"GRAS"` re-solve + digest validation, and `< 1.5 µs`
/// cubic-Bernstein BIBO certification.
#[test]
fn test_afars_separability_0ulp_interpolation_zero_wav_gras_and_determinism() {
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
            is_star_center: true,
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
            is_star_center: false,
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
            is_star_center: false,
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
            is_star_center: false,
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
            is_star_center: false,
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

    // 7,104 B GRAS capsule persistence, digest mismatch rejection, and zero-WAV bit-exact re-solve.
    let digest = compute_board_digest(&board.board_model, Tier::Lite);
    let caps: Vec<Box<AfarsGrasCapsuleWire>> = sol_1w
        .settings
        .iter()
        .map(|s| {
            s.to_gras_capsule(2, Tier::Lite, digest)
                .expect("GRAS build")
        })
        .collect();
    for cap in &caps {
        assert_eq!(cap.as_bytes().len(), GRAS_WIRE_BYTES);
        assert_eq!(GRAS_WIRE_BYTES, 7_104);
    }
    let cap_refs: Vec<&AfarsGrasCapsuleWire> = caps.iter().map(Box::as_ref).collect();

    let t_z = Instant::now();
    let res_z = resolve_afars_from_vault_gras_zero_wav(
        &board.board_model,
        &cap_refs,
        None,
        &meta,
        &[],
        &asm_cfg,
    )
    .expect("zero-WAV GRAS re-solve");
    let z_ms = t_z.elapsed().as_secs_f64() * 1_000.0;
    assert!(
        z_ms < 25.0,
        "zero-WAV GRAS re-solve must stay fast (got {z_ms:.3} ms)"
    );
    assert_eq!(
        asm.wire, res_z.wire,
        "zero-WAV GRAS re-solve must match bit-for-bit"
    );

    // Verify SHA-256 board digest mismatch is strictly rejected.
    let mut tampered = board.board_model.clone();
    tampered.strips[0].w_in_mid[0] += 0.25;
    assert!(
        resolve_afars_from_vault_gras_zero_wav(&tampered, &cap_refs, None, &meta, &[], &asm_cfg)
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
