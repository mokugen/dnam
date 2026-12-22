#![forbid(unsafe_code)]
//! Tier-3 integration contracts for the unified progressive multi-stem Matryoshka circuit-board
//! solver (`t = 0 (Lite) -> 1 (Full) -> 2 (Pro) -> 3 (Ultra)`), covering dual-mode (`Live 2x` +
//! `Master 4x`) parametric drive + voicing switch generalization (`L1`, `L2`, `L4`, and `L6`
//! simultaneous `drive + level_trim + voicing` corners), cross-stem JND monotonicity, and
//! `REQ-5.5` / `REQ-5.6` parity (`ADR-0030`).

#[path = "v5_afars_circuit_union/dual_mode_helpers.rs"]
mod dual_mode_helpers;

use dnam_train::perceptual::{UattEvaluator, is_uatt_pair_monotone};
use dnam_train::{
    AfarsControlMeta, AfarsControlStem, AfarsHomotopyConfig, CORE_PDC_LIVE_2X,
    ConstructiveBoosterConfig, KroneckerZHeadPolishConfig, MatryoshkaSolverConfig, MultiRhsAuxStem,
    ParallelRunnerConfig, SpinQuantGaugeConfig, StereoTrainingPairs, build_dry_guide_signal,
    probe_series_board_constraints, run_unified_matryoshka_circuit_board_solver,
};
use dnam_vm::Tier;
use dnam_vm::bin::{AFARS_MAX_TARGETS, AfarsTargetId, ControlClampDescriptorWire};
use dnam_vm::control::ControlClampDescriptor;
use dnam_vm::control::afars::eval_afars_wire_point_f32;

use dual_mode_helpers::{
    make_linear_sweep_windows, render_sona_vm_at_pose, rms_db_mono, shift_right, synth_4regime_dry,
    synth_broadband_holdout_dry, synth_parametric_drive_signal,
};

#[test]
fn test_unified_matryoshka_dual_mode_parametric_drive_and_switch_l6_composition() {
    let sr = 48_000.0;
    let n = 8_192;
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
    let y_pafa_phys = synth_parametric_drive_signal(&dry, |_| -0.75, |_| -0.75, 0);

    let u0_wins = make_linear_sweep_windows(n, 0, 6);
    let u1_wins = make_linear_sweep_windows(n, 1, 6);
    let sw1_opts = {
        let mut s = [0_u8; 16];
        s[2] = 1;
        s
    };
    let pafa_u = {
        let mut u = [0.0_f32; 16];
        u[0] = -0.75;
        u[1] = -0.75;
        u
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
        AfarsControlStem {
            stem_index: 4,
            is_reference_pivot: false,
            is_sweep: false,
            enabled: true,
            stem_weight: 1.0,
            switch_opts: [0; 16],
            u_norm: pafa_u,
            dry_l: &dry,
            dry_r: &dry,
            target_l: &y_pafa_phys,
            target_r: &y_pafa_phys,
            sweep_windows: &[],
            freeze_hold_window: None,
        },
    ];
    let sc = probe_series_board_constraints(&phys_stems, &meta, sr, false, 0);

    let y_star_sh = shift_right(&y_star_phys, pdc_live);
    let y_sw1_sh = shift_right(&y_sw1_phys, pdc_live);
    let y_u0_sw_sh = shift_right(&y_u0_sw_phys, pdc_live);
    let y_u1_sw_sh = shift_right(&y_u1_sw_phys, pdc_live);
    let y_pafa_sh = shift_right(&y_pafa_phys, pdc_live);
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
        AfarsControlStem {
            target_l: &y_pafa_sh,
            target_r: &y_pafa_sh,
            ..phys_stems[4]
        },
    ];

    let cfg = MatryoshkaSolverConfig {
        booster: ConstructiveBoosterConfig {
            sample_rate_hz: sr,
            oversample_factor: 2,
            warmup_frames: 64 + pdc_live,
            is_stereo: false,
            run_erb_vector_fit: true,
            lite_lbfgs_steps: 10,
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
        },
        homotopy: AfarsHomotopyConfig {
            tier: Tier::Lite,
            sample_rate_hz: sr,
            oversample_factor: 2,
            warmup_frames: 64 + pdc_live,
            is_stereo: false,
            max_iters_per_setting: 16,
            num_controls_hint: meta.num_controls,
            pool_cfg: ParallelRunnerConfig::with_threads(4),
            ..AfarsHomotopyConfig::default()
        },
        kronecker: KroneckerZHeadPolishConfig::default(),
        spinquant: SpinQuantGaugeConfig::default(),
        fast_mode: false,
        preserve_backbone_0ulp: false,
        cross_stem_max_eval_frames: n,
        target_pdc_samples: pdc_live,
    };

    let solved = run_unified_matryoshka_circuit_board_solver(
        StereoTrainingPairs {
            in_l: &dry,
            in_r: &dry,
            target_l: &y_star_sh,
            target_r: &y_star_sh,
        },
        &stems_sh,
        &meta,
        &cfg,
        None,
    )
    .expect("unified matryoshka solve");

    let wire = &solved.model.control_bus;
    let n_t = usize::from(wire.hdr.num_targets).min(AFARS_MAX_TARGETS);
    let target_summary: Vec<_> = (0..n_t)
        .filter_map(|i| AfarsTargetId(wire.target_ids[i].get()).decode())
        .collect();
    let zero_lfo = [0.0_f32; 8];
    let zero_env = [0.0_f32; 4];
    let u_drive = [
        0.62_f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    ];
    let u_l6 = [
        0.62_f32, 0.62, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    ];
    let (th_sw, z_sw) =
        eval_afars_wire_point_f32(wire, 3, &sw1_opts, &[0.0; 16], &zero_lfo, &zero_env);
    let (th_drv, z_drv) =
        eval_afars_wire_point_f32(wire, 3, &[0; 16], &u_drive, &zero_lfo, &zero_env);
    let (th_l6, z_l6) = eval_afars_wire_point_f32(wire, 3, &sw1_opts, &u_l6, &zero_lfo, &zero_env);

    let eval_dry = synth_broadband_holdout_dry(16_384, sr);
    let eval_guide = build_dry_guide_signal(&eval_dry, &eval_dry, true);
    let eval_pose = |u0: f32, u1: f32, sw: u8, tier: Tier, offline: bool| {
        let tgt =
            synth_parametric_drive_signal(&eval_dry, |_| f64::from(u0), |_| f64::from(u1), sw);
        let pred = render_sona_vm_at_pose(
            &solved.dnam_bin,
            tier,
            sr,
            offline,
            &eval_dry,
            &[u0, u1, f32::from(sw)],
        );
        let ev =
            UattEvaluator::new(&eval_guide[64..], &tgt[64..], &tgt[64..], sr, 0.0, false).unwrap();
        ev.evaluate(tier, &pred[64..], &pred[64..], false).unwrap()
    };

    let l1_guide = build_dry_guide_signal(&dry, &dry, true);
    let l1_ev = UattEvaluator::new(
        &l1_guide[64..],
        &y_star_phys[64..],
        &y_star_phys[64..],
        sr,
        0.0,
        false,
    )
    .unwrap();
    let l1_pred_l = render_sona_vm_at_pose(
        &solved.dnam_bin,
        Tier::Lite,
        sr,
        false,
        &dry,
        &[0.0, 0.0, 0.0],
    );
    let l1_pred_p = render_sona_vm_at_pose(
        &solved.dnam_bin,
        Tier::Pro,
        sr,
        true,
        &dry,
        &[0.0, 0.0, 0.0],
    );
    let l1_lite = l1_ev
        .evaluate(Tier::Lite, &l1_pred_l[64..], &l1_pred_l[64..], false)
        .unwrap();
    let l1_pro = l1_ev
        .evaluate(Tier::Pro, &l1_pred_p[64..], &l1_pred_p[64..], false)
        .unwrap();

    let l2_full = eval_pose(0.0, 0.0, 0, Tier::Full, false);
    let l2_pro = eval_pose(0.0, 0.0, 0, Tier::Pro, true);
    let l2_ultra = eval_pose(0.0, 0.0, 0, Tier::Ultra, true);
    let sw1_ultra = eval_pose(0.0, 0.0, 1, Tier::Ultra, true);
    let drv_ultra = eval_pose(0.62, 0.0, 0, Tier::Ultra, true);
    let l6_sw_lite = eval_pose(0.62, 0.62, 1, Tier::Lite, false);
    let l6_sw_ultra = eval_pose(0.62, 0.62, 1, Tier::Ultra, true);

    let y_live = render_sona_vm_at_pose(
        &solved.dnam_bin,
        Tier::Ultra,
        sr,
        false,
        &eval_dry,
        &[0.0, 0.0, 0.0],
    );
    let y_m4 = render_sona_vm_at_pose(
        &solved.dnam_bin,
        Tier::Ultra,
        sr,
        true,
        &eval_dry,
        &[0.0, 0.0, 0.0],
    );
    let rms_parity = (rms_db_mono(&y_live[128..]) - rms_db_mono(&y_m4[128..])).abs();

    let diag = format!(
        "sc={sc:?} g_di={:?} decisions={:?} kronecker={:?} spinquant={:?} rms_parity={rms_parity:.4} \
         L1_lite=(pl={:.2},ltas={:.3},amS={:.3},fmV={:.2},spin={:.3}) \
         L1_pro=(pl={:.2},ltas={:.3},amS={:.3},fmV={:.2},spin={:.3}) \
         L2=(full_pl={:.2},pro_pl={:.2},ultra_pl={:.2},mono={}) \
         sw1_ultra=(pl={:.2},ltas={:.3}) drv062_ultra=(pl={:.2},ltas={:.3}) \
         L6_sw_lite=(pl={:.2},ltas={:.3},alias={:.2}) L6_sw_ultra=(pl={:.2},ltas={:.3},alias={:.2}) \
         n_t={n_t} targets={target_summary:?} \
         th_sw={:?} z_sw={z_sw:?} th_drv={:?} z_drv={z_drv:?} th_l6={:?} z_l6={z_l6:?} \
         s0_drive={:?} s0_lin={:?}",
        solved.model.g_di_lr,
        solved.tier_decisions,
        solved.kronecker_report.as_ref().map(|r| (
            r.accepted,
            r.uatt_before,
            r.uatt_after,
            r.head0_gated_blocks
        )),
        solved
            .spinquant_report
            .as_ref()
            .map(|r| (r.accepted, r.snr_before_db, r.snr_after_db)),
        l1_lite.domains.phase_lock_db,
        l1_lite.domains.tone_ltas_db,
        l1_lite.domains.am_slow_db,
        l1_lite.domains.fm_vib_cents,
        l1_lite.domains.spin_2d_db,
        l1_pro.domains.phase_lock_db,
        l1_pro.domains.tone_ltas_db,
        l1_pro.domains.am_slow_db,
        l1_pro.domains.fm_vib_cents,
        l1_pro.domains.spin_2d_db,
        l2_full.domains.phase_lock_db,
        l2_pro.domains.phase_lock_db,
        l2_ultra.domains.phase_lock_db,
        is_uatt_pair_monotone(&l2_full, &l2_pro),
        sw1_ultra.domains.phase_lock_db,
        sw1_ultra.domains.tone_ltas_db,
        drv_ultra.domains.phase_lock_db,
        drv_ultra.domains.tone_ltas_db,
        l6_sw_lite.domains.phase_lock_db,
        l6_sw_lite.domains.tone_ltas_db,
        l6_sw_lite.domains.alias_zwicker_db,
        l6_sw_ultra.domains.phase_lock_db,
        l6_sw_ultra.domains.tone_ltas_db,
        l6_sw_ultra.domains.alias_zwicker_db,
        &th_sw[..n_t.min(12)],
        &th_drv[..n_t.min(12)],
        &th_l6[..n_t.min(12)],
        solved.model.strips[0].stages_s.map(|s| s.drive),
        solved.model.strips[0].stages_s.map(|s| s.lin_mix),
    );

    assert!(rms_parity < 0.06, "REQ-5.5 parity failed: {diag}");
    assert!(
        is_uatt_pair_monotone(&l2_full, &l2_pro),
        "L2 Full->Pro non-monotone: {diag}"
    );
    assert!(
        l6_sw_ultra.domains.phase_lock_db <= -30.0 && l6_sw_ultra.domains.tone_ltas_db < 0.50,
        "L6 audited switch+drive+trim failed: {diag}"
    );
    assert!(
        l1_pro.meets_reference_profile && l2_ultra.meets_reference_profile,
        "L1/L2 reference ceilings failed: {diag}"
    );
}
