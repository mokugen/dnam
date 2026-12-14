#![forbid(unsafe_code)]
//! End-to-end integration tests for the SONA v5.0 differentiable `GRA(u)` hypernetwork
//! co-trainer, `O(P + M)` `81`-row convex-hull BIBO projection, `REQ-5.6` `Lite`-stripped
//! `16`-knob Arena 0 parity, `3 kHz` `MODE_A_SWEEP` trajectory optimization with `0-ULP`
//! multi-core determinism, and `64 B`-aligned `zerocopy` `"GRAS"` zero-WAV Vault re-solves.

mod v5_gra_hypernetwork {
    pub(crate) mod helpers;
}

use std::time::Instant;

use dnam_train::{
    AnchorCoTrainConfig, GRAS_WIRE_BYTES, GraBiboProjectionBounds, GraControlStem, GraParamsF64,
    GraTrainConfig, GrasResolveConfig, GrasVaultSummaryWire, PanamaControlDesc, PanamaControlKind,
    PanamaInput, ParallelRunnerConfig, SonaV5EvalConfig, UattEvaluator,
    apply_3phase_unobserved_xi_clamp, build_dry_guide_signal, build_panama_rows_from_gra_81,
    capture_gras_vault_summary_for_stem, compute_audio_only_stem_uatt_weights,
    decode_sweep_knots_to_3khz_ticks, encode_v5_model_to_dnam_bin, eval_gra_static_forward_f64,
    eval_v5_gra_3khz_trajectory_forward, eval_v5_model_forward, fill_xi_from_controls_f64,
    project_control_bus_v5_wire_bibo, project_gra_weights_bibo_hull_81, recommend_panama_corners,
    resolve_gra_from_vault_gras_zero_wav, run_anchor_co_training,
    train_gra_hypernetwork_end_to_end,
};
use dnam_vm::bin::{ControlClampDescriptorWire, DnamBinView, strip_dnam_bin_to_tier};
use dnam_vm::control::gra::{GRA_MAX_XI, GRA_OUT_DELTA_DIM, GraTierProfile, GraWeights};
use dnam_vm::math::DefaultMathBackend;
use dnam_vm::{SonaVm, Tier};
use zerocopy::IntoBytes;

use v5_gra_hypernetwork::helpers::{
    SAMPLE_RATE_HZ, assert_zero_bibo_violations_10k_corners, build_strip0_tone_and_drive_base,
    eval_static_with_gra, make_excitation, make_range_wire, next_unit_f64,
};

#[test]
fn test_three_knob_fmv_tone_stack_and_drive_l3_holdout_bibo_and_vm_parity() {
    // verify[train.pipeline.control-projection-fit]
    // verify[dsp.ctrl.gra.rational-and-entmax]
    // verify[dsp.ctrl.gra.bibo-convex-hull]
    // verify[train.audit.phase1.clamp-range]
    // verify[train.audit.phase1.clamp-switch]
    // verify[train.audit.phase1.clamp-stability]
    let controls = vec![
        make_range_wire(0.0, 10.0, 5.0, 3),
        make_range_wire(0.0, 10.0, 5.0, 3),
        make_range_wire(0.0, 10.0, 5.0, 3),
        // Locked 4th knob (min == max) verifies 3-phase unobserved clamp zeroing
        make_range_wire(5.0, 5.0, 5.0, 3),
    ];

    let base_model = build_strip0_tone_and_drive_base(controls.clone());
    let bounds = GraBiboProjectionBounds::from_v5_model(&base_model);

    // Build synthetic 3-knob FMV tone-stack + drive oracle GRA(u) (xi_dim = 12, last 3 clamped).
    // Strong musical excursion across SVF cutoff, drive, strip gain, and readout tilt so unseen
    // L3 holdout corners differ substantially from StarCenter.
    let mut oracle = GraParamsF64::identity_conditioned(12);
    oracle.mat.w_rat_direct[0][0] = 0.90; // global SVF fc (bass/tone)
    oracle.mat.w_rat_direct[2][6] = 0.85; // S_0 drive (drive knob)
    oracle.mat.w_rat_direct[3][6] = 0.70; // S_1 drive
    oracle.mat.w_rat_direct[33][0] = 1.25; // low-band SVF fc shift
    oracle.mat.w_rat_direct[34][1] = 0.45; // low-band curvature
    oracle.mat.w_rat_direct[35][3] = -1.15; // mid-scoop SVF fc shift
    oracle.mat.w_rat_direct[36][4] = 0.40; // mid curvature
    oracle.mat.w_rat_direct[37][6] = 1.20; // high-band / drive coupling
    oracle.mat.w_rat_direct[38][7] = -0.35;
    oracle.mat.w_rat_direct[31][6] = 0.45; // stereo level L
    oracle.mat.w_rat_direct[32][6] = 0.40; // stereo level R
    oracle.mat.w_rat_direct[49][0] = 0.95; // readout head 0 (bass)
    oracle.mat.w_rat_direct[50][3] = -0.85; // readout head 1 (mid)
    oracle.mat.w_rat_direct[51][6] = 0.90; // readout head 2 (treble/drive)
    oracle.mat.w_rat_direct[57][6] = 0.45; // strip 0 gain
    oracle.mat.v_proto[1][33] = 0.35;
    oracle.mat.v_proto[2][35] = -0.32;
    oracle.mat.v_proto[3][37] = 0.38;
    let mut oracle_wire = oracle.to_wire().expect("oracle wire");
    project_control_bus_v5_wire_bibo(&mut oracle_wire, &bounds, Some(&controls))
        .expect("oracle 3-knob BIBO projection");
    let oracle_params = GraParamsF64::from_wire(&oracle_wire).expect("oracle decode");

    let eval_cfg = SonaV5EvalConfig {
        tier: Tier::Lite,
        oversample_factor: 1,
        sample_rate_hz: SAMPLE_RATE_HZ,
        ..SonaV5EvalConfig::default()
    };

    let frames = 256_usize;
    let (x_l, x_r) = make_excitation(frames);
    let star_out = eval_v5_model_forward(&base_model, &x_l, &x_r, &eval_cfg).expect("star fwd");

    let train_coords: [[f64; 4]; 10] = [
        [5.0, 5.0, 5.0, 5.0],
        [0.0, 5.0, 5.0, 5.0],
        [10.0, 5.0, 5.0, 5.0],
        [5.0, 0.0, 5.0, 5.0],
        [5.0, 10.0, 5.0, 5.0],
        [5.0, 5.0, 0.0, 5.0],
        [5.0, 5.0, 10.0, 5.0],
        [1.0, 9.0, 8.5, 5.0],
        [9.0, 1.5, 2.0, 5.0],
        [8.5, 8.0, 9.5, 5.0],
    ];
    let mut target_bufs: Vec<(Vec<f64>, Vec<f64>)> = Vec::with_capacity(train_coords.len());
    for coords in &train_coords {
        let (xi, _) = fill_xi_from_controls_f64(&controls, coords);
        target_bufs.push(eval_static_with_gra(
            &base_model,
            &oracle_params,
            &xi,
            &x_l,
            &x_r,
            &eval_cfg,
        ));
    }
    let stem_ids: Vec<String> = (0..train_coords.len())
        .map(|i| format!("stem_{i:02}"))
        .collect();
    let train_stems: Vec<GraControlStem<'_>> = train_coords
        .iter()
        .enumerate()
        .map(|(i, coords)| GraControlStem {
            stem_id: &stem_ids[i],
            is_star_center: i == 0,
            is_sweep: false,
            dry_l: &x_l,
            dry_r: &x_r,
            target_l: &target_bufs[i].0,
            target_r: &target_bufs[i].1,
            phys_controls: coords,
            sweep_phys_ticks: None,
            stem_weight: 1.0,
        })
        .collect();

    // 1. Anchor Co-Training Stage (Strip 0 + Arena 0 GRA on {StarCenter} U K_anchor)
    let anchor_cfg = AnchorCoTrainConfig {
        sample_rate_hz: SAMPLE_RATE_HZ,
        oversample_factor: 1,
        is_stereo: true,
        k_anchor: 6,
        steps: 14,
        lr: 1.5e-2,
        weight_decay: 1.0e-5,
        star_center_weight: 2.0,
        parallel: ParallelRunnerConfig::with_threads(2),
    };
    let anchor_res =
        run_anchor_co_training(&base_model, &train_stems, &anchor_cfg).expect("anchor co-train");
    assert!(anchor_res.selected_stem_indices.len() >= 4);

    // 2. Full Multi-Stem End-to-End 8-Domain UATT Hypernetwork Training
    let mut trained_model = anchor_res.model.clone();
    let train_cfg = GraTrainConfig {
        tier: Tier::Lite,
        sample_rate_hz: SAMPLE_RATE_HZ,
        oversample_factor: 1,
        is_stereo: true,
        steps: 48,
        lr: 4.5e-2,
        weight_decay: 1.0e-5,
        optimize_strip_ctrl_weights: true,
        use_audio_only_divergence_weights: true,
        row_mask: None,
        parallel: ParallelRunnerConfig::with_threads(2),
    };
    let res = train_gra_hypernetwork_end_to_end(&mut trained_model, &train_stems, &train_cfg)
        .expect("end-to-end 3-knob GRA training");
    assert!(res.bibo_report.vm_audit_safe);
    assert!(
        res.final_loss < res.initial_loss * 0.55,
        "training UATT loss must drop substantially: init={:.4} final={:.4}",
        res.initial_loss,
        res.final_loss
    );

    // 3. 0-ULP StarCenter invariance (GRA(0) === 0 and StarCenter audio bit-identical)
    let (_, zero_out) = eval_gra_static_forward_f64(&res.gra, &[0.0; GRA_MAX_XI]);
    for (r, &v) in zero_out.iter().enumerate() {
        assert_eq!(
            v.to_bits(),
            0.0_f64.to_bits(),
            "0-ULP StarCenter invariance violated at row {r}: {v}"
        );
    }
    let (star_after_l, star_after_r) = eval_static_with_gra(
        &trained_model,
        &res.gra,
        &[0.0; GRA_MAX_XI],
        &x_l,
        &x_r,
        &eval_cfg,
    );
    let trained_star =
        eval_v5_model_forward(&trained_model, &x_l, &x_r, &eval_cfg).expect("trained star");
    for n in 0..frames {
        assert_eq!(star_after_l[n].to_bits(), trained_star.out_l[n].to_bits());
        assert_eq!(star_after_r[n].to_bits(), trained_star.out_r[n].to_bits());
    }

    // 4. Exhaustive 10,000-corner BIBO hull verification (0 violations)
    let trained_bounds = GraBiboProjectionBounds::from_v5_model(&trained_model);
    assert_zero_bibo_violations_10k_corners(
        &res.control_bus_wire,
        &controls,
        &trained_bounds,
        0x3B0B_CAFE_1234_5678,
    );

    // 5. Evaluate 3 unseen L3 holdout corners (never shown to trainer)
    let holdout_coords: [[f64; 4]; 3] = [
        [1.8, 8.2, 7.6, 5.0],
        [8.4, 2.3, 3.1, 5.0],
        [3.2, 6.7, 9.0, 5.0],
    ];
    let dry_guide = build_dry_guide_signal(&x_l, &x_r, false);
    let mut base_phase_sum = 0.0_f64;
    let mut pred_phase_sum = 0.0_f64;
    let mut base_ltas_sum = 0.0_f64;
    let mut pred_ltas_sum = 0.0_f64;
    for coords in &holdout_coords {
        let (xi, _) = fill_xi_from_controls_f64(&controls, coords);
        let (tgt_l, tgt_r) =
            eval_static_with_gra(&base_model, &oracle_params, &xi, &x_l, &x_r, &eval_cfg);
        let (pred_l, pred_r) =
            eval_static_with_gra(&trained_model, &res.gra, &xi, &x_l, &x_r, &eval_cfg);

        // Verify audio-only stem weighting keeps w_mse == 0.0
        let stem_w = compute_audio_only_stem_uatt_weights(
            &star_out.out_l,
            &star_out.out_r,
            &tgt_l,
            &tgt_r,
            SAMPLE_RATE_HZ,
            true,
        );
        assert_eq!(stem_w.w_mse, 0.0);

        let uatt_eval = UattEvaluator::new(&dry_guide, &tgt_l, &tgt_r, SAMPLE_RATE_HZ, 0.0, true)
            .expect("UattEvaluator::new");
        let base_sum = uatt_eval
            .evaluate(Tier::Lite, &star_out.out_l, &star_out.out_r, true)
            .expect("base holdout UATT");
        let pred_sum = uatt_eval
            .evaluate(Tier::Lite, &pred_l, &pred_r, true)
            .expect("pred holdout UATT");
        assert!(
            pred_sum.domains.phase_lock_db < base_sum.domains.phase_lock_db - 2.0,
            "unseen L3 holdout corner {coords:?} must improve PhaseLock by >2 dB: pred={:.2} dB vs base={:.2} dB",
            pred_sum.domains.phase_lock_db,
            base_sum.domains.phase_lock_db
        );
        assert!(
            pred_sum.domains.tone_ltas_db < base_sum.domains.tone_ltas_db,
            "unseen L3 holdout corner {coords:?} must reduce LTAS error: pred={:.2} dB vs base={:.2} dB",
            pred_sum.domains.tone_ltas_db,
            base_sum.domains.tone_ltas_db
        );
        base_phase_sum += base_sum.domains.phase_lock_db;
        pred_phase_sum += pred_sum.domains.phase_lock_db;
        base_ltas_sum += base_sum.domains.tone_ltas_db;
        pred_ltas_sum += pred_sum.domains.tone_ltas_db;
    }
    assert!(
        pred_phase_sum < base_phase_sum - 9.0 && pred_ltas_sum < base_ltas_sum * 0.6,
        "aggregate unseen L3 holdout metrics must drop strongly: phase pred={pred_phase_sum:.2} vs base={base_phase_sum:.2}, ltas pred={pred_ltas_sum:.2} vs base={base_ltas_sum:.2}"
    );

    // 6. Verify .dnam-bin v5.0 SonaVm runtime parity at an active holdout corner
    *trained_model.control_bus = res.control_bus_wire;
    let bin = encode_v5_model_to_dnam_bin(&trained_model, Tier::Lite).expect("encode Lite bin");
    let mut vm = SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(&bin, Tier::Lite, 48_000.0)
        .expect("open Lite .dnam-bin in SonaVm");
    vm.set_controls_batch(&[(0, 1.8), (1, 8.2), (2, 7.6)])
        .expect("set holdout controls");
    let in_l_f32: Vec<f32> = x_l.iter().map(|&v| v as f32).collect();
    let in_r_f32: Vec<f32> = x_r.iter().map(|&v| v as f32).collect();
    let mut vm_l = vec![0.0_f32; frames];
    let mut vm_r = vec![0.0_f32; frames];
    vm.process_block(&in_l_f32, &in_r_f32, &mut vm_l, &mut vm_r)
        .expect("SonaVm process_block");
    let vm_energy: f64 = vm_l
        .iter()
        .zip(vm_r.iter())
        .map(|(&l, &r)| {
            assert!(l.is_finite() && r.is_finite());
            f64::from(l * l + r * r)
        })
        .sum();
    assert!(
        vm_energy > 1.0e-4,
        "SonaVm rendered energy must be non-zero"
    );

    // 7. Verify 54-D NW-PANAMA active corner prescription bridge against compiled .dnam-bin view
    let bin_view = DnamBinView::parse(&bin).expect("parse Lite .dnam-bin view");
    let panama_rows = build_panama_rows_from_gra_81(&train_stems, &res.per_stem_gra_81);
    let panama_descs: Vec<PanamaControlDesc> = (0..3)
        .map(|k| PanamaControlDesc {
            control_id: format!("ctrl_{k}"),
            wire_ctrl_idx: k,
            kind: PanamaControlKind::Range {
                safe_min: 0.0,
                safe_max: 10.0,
                star_center: 5.0,
            },
        })
        .collect();
    let trimmed_rows: Vec<_> = panama_rows
        .into_iter()
        .map(|mut row| {
            row.control_values.truncate(3);
            row
        })
        .collect();
    let stem_shas: Vec<String> = (0..trimmed_rows.len())
        .map(|i| format!("{i:064x}"))
        .collect();
    let panama_out = recommend_panama_corners(&PanamaInput {
        view: &bin_view,
        controls: &panama_descs,
        sample_rows: &trimmed_rows,
        enabled_stem_target_sha256s: &stem_shas,
    })
    .expect("54-D NW-PANAMA bridge must succeed");
    assert!(
        !panama_out.candidates.is_empty(),
        "NW-PANAMA must recommend at least one active corner"
    );

    // 8. Verify 3-phase unobserved clamp already zeroed locked 4th knob's xi columns (9..12)
    let mut decoded_w = GraWeights::<16, 16, 16, 8>::zeros(GraTierProfile::Ultra);
    res.control_bus_wire
        .decode_into(&mut decoded_w)
        .expect("decode wire");
    for r in 0..16 {
        for c in 9..12 {
            assert_eq!(
                decoded_w.w_in[r][c], 0.0,
                "trained wire must keep locked 4th knob col {c} at 0.0"
            );
        }
    }
    for c in 9..12 {
        decoded_w.w_in[0][c] = 0.5;
    }
    let zeroed = apply_3phase_unobserved_xi_clamp(&mut decoded_w, &controls);
    assert_eq!(
        zeroed, 3,
        "3-phase clamp must zero all 3 injected locked cols"
    );
}

#[test]
fn test_sixteen_knob_active_rank_and_lite_stripped_arena0_req_5_6() {
    // verify[dsp.ctrl.range.f32-rank-bounds]
    // verify[dsp.ctrl.gra.rational-and-entmax]
    // verify[dsp.ctrl.gra.bibo-convex-hull]
    let controls: Vec<ControlClampDescriptorWire> = (0..16)
        .map(|_| make_range_wire(0.0, 10.0, 5.0, 3))
        .collect();

    let base_model = build_strip0_tone_and_drive_base(controls.clone());
    let bounds = GraBiboProjectionBounds::from_v5_model(&base_model);

    // 16-knob oracle (xi_dim = 48) where knobs 13..16 (indices 12..15) drive distinct active rows.
    let mut oracle = GraParamsF64::zeros(48);
    for k in 0..16 {
        let xi_lin = k * 3;
        oracle.mat.w_in[k][xi_lin] = 0.85;
        oracle.mat.w_num[k][k] = 1.0;
        let target_row = match k {
            0..=11 => 33 + k, // z_stage[0..12]
            12 => 31,         // stereo_am_oct L (knob 13)
            13 => 32,         // stereo_am_oct R (knob 14)
            14 => 57,         // g_strip[0] (knob 15)
            _ => 49,          // z_head[0] (knob 16)
        };
        oracle.mat.w_rat_direct[target_row][k] = 1.10;
    }
    let mut oracle_wire = oracle.to_wire().expect("16-knob oracle wire");
    project_control_bus_v5_wire_bibo(&mut oracle_wire, &bounds, Some(&controls))
        .expect("16-knob oracle BIBO");
    let oracle_params = GraParamsF64::from_wire(&oracle_wire).expect("16-knob oracle decode");

    let eval_cfg = SonaV5EvalConfig {
        tier: Tier::Lite,
        oversample_factor: 1,
        sample_rate_hz: SAMPLE_RATE_HZ,
        ..SonaV5EvalConfig::default()
    };
    let frames = 192_usize;
    let (x_l, x_r) = make_excitation(frames);

    // StarCenter + 16 single-knob off-center stems exercising every control 1..16
    let mut coords_vec: Vec<[f64; 16]> = Vec::with_capacity(17);
    coords_vec.push([5.0; 16]);
    for k in 0..16 {
        let mut c = [5.0; 16];
        c[k] = if (k & 1) == 0 { 9.5 } else { 0.5 };
        coords_vec.push(c);
    }

    let mut targets: Vec<(Vec<f64>, Vec<f64>)> = Vec::with_capacity(17);
    for coords in &coords_vec {
        let (xi, xi_dim) = fill_xi_from_controls_f64(&controls, coords);
        assert_eq!(
            xi_dim, 48,
            "16 degree-3 range controls must yield xi_dim = 48"
        );
        targets.push(eval_static_with_gra(
            &base_model,
            &oracle_params,
            &xi,
            &x_l,
            &x_r,
            &eval_cfg,
        ));
    }
    let stem_ids: Vec<String> = (0..17).map(|i| format!("k16_stem_{i:02}")).collect();
    let stems: Vec<GraControlStem<'_>> = coords_vec
        .iter()
        .enumerate()
        .map(|(i, c)| GraControlStem {
            stem_id: &stem_ids[i],
            is_star_center: i == 0,
            is_sweep: false,
            dry_l: &x_l,
            dry_r: &x_r,
            target_l: &targets[i].0,
            target_r: &targets[i].1,
            phys_controls: c,
            sweep_phys_ticks: None,
            stem_weight: 1.0,
        })
        .collect();

    let mut trained_model = base_model.clone();
    let train_cfg = GraTrainConfig {
        tier: Tier::Lite,
        sample_rate_hz: SAMPLE_RATE_HZ,
        oversample_factor: 1,
        is_stereo: true,
        steps: 30,
        lr: 5.5e-2,
        weight_decay: 1.0e-5,
        optimize_strip_ctrl_weights: true,
        use_audio_only_divergence_weights: true,
        row_mask: None,
        parallel: ParallelRunnerConfig::with_threads(2),
    };
    let res = train_gra_hypernetwork_end_to_end(&mut trained_model, &stems, &train_cfg)
        .expect("16-knob GRA training");
    assert!(res.bibo_report.vm_audit_safe);
    assert!(res.final_loss < res.initial_loss * 0.65);

    // Verify 0 BIBO violations across 10,000 random 16-knob hypercube corners
    let trained_bounds = GraBiboProjectionBounds::from_v5_model(&trained_model);
    assert_zero_bibo_violations_10k_corners(
        &res.control_bus_wire,
        &controls,
        &trained_bounds,
        0x1616_DEAD_BEEF_4242,
    );

    // Encode Tier::Ultra .dnam-bin, then strip to Tier::Lite (REQ-5.6 unified Arena 0!)
    *trained_model.control_bus = res.control_bus_wire;
    let bin_ultra =
        encode_v5_model_to_dnam_bin(&trained_model, Tier::Ultra).expect("encode Ultra bin");
    let bin_lite = strip_dnam_bin_to_tier(&bin_ultra, Tier::Lite).expect("strip Ultra -> Lite bin");
    assert!(
        bin_lite.len() < bin_ultra.len(),
        "Lite-stripped .dnam-bin must drop Arena 1..3"
    );

    let in_l_f32: Vec<f32> = x_l.iter().map(|&v| v as f32).collect();
    let in_r_f32: Vec<f32> = x_r.iter().map(|&v| v as f32).collect();

    let mut vm_center =
        SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(bin_lite, Tier::Lite, 48_000.0)
            .expect("open Lite-stripped VM at StarCenter");
    let mut warmup_l = vec![0.0_f32; frames];
    let mut warmup_r = vec![0.0_f32; frames];
    vm_center
        .process_block(&in_l_f32, &in_r_f32, &mut warmup_l, &mut warmup_r)
        .expect("center warmup");
    let mut center_l = vec![0.0_f32; frames];
    let mut center_r = vec![0.0_f32; frames];
    vm_center
        .process_block(&in_l_f32, &in_r_f32, &mut center_l, &mut center_r)
        .expect("center stereo");

    // Verify controls 13..16 (indices 12, 13, 14, 15) retain active control response in Lite-stripped Arena 0!
    for ctrl_idx in 12..16 {
        let mut vm_k =
            SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(bin_lite, Tier::Lite, 48_000.0)
                .expect("open Lite-stripped VM");
        vm_k.set_control_physical(ctrl_idx, if (ctrl_idx & 1) == 0 { 9.5 } else { 0.5 })
            .expect("set control 13..16");
        vm_k.process_block(&in_l_f32, &in_r_f32, &mut warmup_l, &mut warmup_r)
            .expect("warmup control 13..16 anti-zipper");
        let mut out_l = vec![0.0_f32; frames];
        let mut out_r = vec![0.0_f32; frames];
        vm_k.process_block(&in_l_f32, &in_r_f32, &mut out_l, &mut out_r)
            .expect("process control 13..16");
        let diff_rms = (out_l
            .iter()
            .zip(center_l.iter())
            .chain(out_r.iter().zip(center_r.iter()))
            .map(|(&a, &b)| {
                let d = f64::from(a - b);
                d * d
            })
            .sum::<f64>()
            / ((2 * frames) as f64))
            .sqrt();
        assert!(
            diff_rms > 1.0e-3,
            "REQ-5.6: control #{} (idx {ctrl_idx}) collapsed in Lite-stripped Arena 0 (diff_rms={diff_rms:.6})",
            ctrl_idx + 1
        );
    }
}

#[test]
fn test_mode_a_sweep_3khz_dynamic_trajectory_and_0ulp_multicore_parity() {
    // verify[dsp.ctrl.dispatch.micro-ramp]
    // verify[train.pipeline.control-projection-fit]
    let controls = vec![
        make_range_wire(0.0, 10.0, 5.0, 3),
        make_range_wire(0.0, 10.0, 5.0, 3),
    ];
    let base_model = build_strip0_tone_and_drive_base(controls.clone());
    let bounds = GraBiboProjectionBounds::from_v5_model(&base_model);

    let mut oracle = GraParamsF64::identity_conditioned(6);
    oracle.mat.w_rat_direct[33][0] = 0.48;
    oracle.mat.w_rat_direct[57][3] = 0.30;
    oracle.mat.w_rat_direct[31][0] = 0.20;
    oracle.mat.w_rat_direct[32][3] = -0.18;
    let mut oracle_wire = oracle.to_wire().expect("sweep oracle wire");
    project_control_bus_v5_wire_bibo(&mut oracle_wire, &bounds, Some(&controls))
        .expect("sweep oracle BIBO");
    let oracle_params = GraParamsF64::from_wire(&oracle_wire).expect("sweep oracle decode");

    let eval_cfg = SonaV5EvalConfig {
        tier: Tier::Lite,
        oversample_factor: 1,
        sample_rate_hz: SAMPLE_RATE_HZ,
        ..SonaV5EvalConfig::default()
    };
    let frames = 256_usize;
    let (x_l, x_r) = make_excitation(frames);

    // Continuous MODE_A_SWEEP trajectory decoded to 3 kHz physical ticks
    let knots = vec![
        vec![5.0, 5.0],
        vec![9.5, 2.0],
        vec![1.0, 9.0],
        vec![7.5, 7.5],
    ];
    let sweep_phys_ticks =
        decode_sweep_knots_to_3khz_ticks(&knots, &[0, 0], frames, SAMPLE_RATE_HZ);
    assert_eq!(sweep_phys_ticks.len(), frames.div_ceil(16));
    let sweep_xi_ticks: Vec<[f64; GRA_MAX_XI]> = sweep_phys_ticks
        .iter()
        .map(|phys| fill_xi_from_controls_f64(&controls, phys).0)
        .collect();
    let (sweep_tgt_l, sweep_tgt_r) = eval_v5_gra_3khz_trajectory_forward(
        &base_model,
        &oracle_params,
        &sweep_xi_ticks,
        &x_l,
        &x_r,
        &eval_cfg,
        true,
    )
    .expect("oracle MODE_A_SWEEP trajectory forward");

    let static_pts: [[f64; 2]; 3] = [[5.0, 5.0], [9.5, 5.0], [5.0, 0.5]];
    let static_targets: Vec<(Vec<f64>, Vec<f64>)> = static_pts
        .iter()
        .map(|pt| {
            let (xi, _) = fill_xi_from_controls_f64(&controls, pt);
            eval_static_with_gra(&base_model, &oracle_params, &xi, &x_l, &x_r, &eval_cfg)
        })
        .collect();

    let stems = vec![
        GraControlStem {
            stem_id: "star",
            is_star_center: true,
            is_sweep: false,
            dry_l: &x_l,
            dry_r: &x_r,
            target_l: &static_targets[0].0,
            target_r: &static_targets[0].1,
            phys_controls: &static_pts[0],
            sweep_phys_ticks: None,
            stem_weight: 1.0,
        },
        GraControlStem {
            stem_id: "k0_max",
            is_star_center: false,
            is_sweep: false,
            dry_l: &x_l,
            dry_r: &x_r,
            target_l: &static_targets[1].0,
            target_r: &static_targets[1].1,
            phys_controls: &static_pts[1],
            sweep_phys_ticks: None,
            stem_weight: 1.0,
        },
        GraControlStem {
            stem_id: "k1_min",
            is_star_center: false,
            is_sweep: false,
            dry_l: &x_l,
            dry_r: &x_r,
            target_l: &static_targets[2].0,
            target_r: &static_targets[2].1,
            phys_controls: &static_pts[2],
            sweep_phys_ticks: None,
            stem_weight: 1.0,
        },
        GraControlStem {
            stem_id: "mode_a_sweep",
            is_star_center: false,
            is_sweep: true,
            dry_l: &x_l,
            dry_r: &x_r,
            target_l: &sweep_tgt_l,
            target_r: &sweep_tgt_r,
            phys_controls: &static_pts[0],
            sweep_phys_ticks: Some(&sweep_phys_ticks),
            stem_weight: 1.5,
        },
    ];

    let mut m1 = base_model.clone();
    let cfg_1w = GraTrainConfig {
        tier: Tier::Lite,
        sample_rate_hz: SAMPLE_RATE_HZ,
        oversample_factor: 1,
        is_stereo: true,
        steps: 14,
        lr: 5.0e-2,
        weight_decay: 1.0e-5,
        optimize_strip_ctrl_weights: true,
        use_audio_only_divergence_weights: true,
        row_mask: None,
        parallel: ParallelRunnerConfig::with_threads(1),
    };
    let res_1w = train_gra_hypernetwork_end_to_end(&mut m1, &stems, &cfg_1w)
        .expect("1-worker sweep training");

    let mut m4 = base_model.clone();
    let cfg_4w = GraTrainConfig {
        parallel: ParallelRunnerConfig::with_threads(4),
        ..cfg_1w
    };
    let res_4w = train_gra_hypernetwork_end_to_end(&mut m4, &stems, &cfg_4w)
        .expect("4-worker sweep training");

    assert!(
        res_1w.final_loss < res_1w.initial_loss * 0.75,
        "MODE_A_SWEEP trajectory loss must drop meaningfully: init={:.4} final={:.4}",
        res_1w.initial_loss,
        res_1w.final_loss
    );
    assert_eq!(
        res_1w.control_bus_wire.as_bytes(),
        res_4w.control_bus_wire.as_bytes(),
        "0-ULP 1-worker vs 4-worker ControlBusV5Wire parity violated"
    );
    assert_eq!(
        res_1w.final_loss.to_bits(),
        res_4w.final_loss.to_bits(),
        "0-ULP 1-worker vs 4-worker final_loss parity violated"
    );
}

#[test]
fn test_gras_zero_wav_stem_toggle_resolve_and_o_p_plus_m_bibo_timing() {
    // verify[train.resume.constant-factor-records]
    // verify[train.resume.two-tier-execution]
    // verify[train.resume.dependency-digests]
    // verify[train.resume.old-stem-nonregression]
    let controls: Vec<ControlClampDescriptorWire> =
        (0..4).map(|_| make_range_wire(0.0, 10.0, 5.0, 3)).collect();
    let base_model = build_strip0_tone_and_drive_base(controls.clone());
    let bounds = GraBiboProjectionBounds::from_v5_model(&base_model);
    let eval_cfg = SonaV5EvalConfig {
        tier: Tier::Lite,
        oversample_factor: 1,
        sample_rate_hz: SAMPLE_RATE_HZ,
        ..SonaV5EvalConfig::default()
    };
    let frames = 128_usize;
    let (x_l, x_r) = make_excitation(frames);
    let dep_digest = [0x5A_u8; 32];

    let mut oracle = GraParamsF64::identity_conditioned(12);
    for k in 0..4 {
        oracle.mat.w_rat_direct[33 + k][k * 3] = 0.42;
    }
    let mut oracle_wire = oracle.to_wire().expect("oracle wire");
    project_control_bus_v5_wire_bibo(&mut oracle_wire, &bounds, Some(&controls))
        .expect("oracle BIBO");
    let oracle_params = GraParamsF64::from_wire(&oracle_wire).expect("oracle decode");

    let init_gra = GraParamsF64::identity_conditioned(12);
    let init_wire = init_gra.to_wire().expect("init wire");

    // Capture 16 per-stem 64B-aligned zerocopy GRAS vault records (15,808 B each)
    let mut rng = 0x9988_7766_5544_3322_u64;
    let mut owned_summaries: Vec<Box<GrasVaultSummaryWire>> = Vec::with_capacity(16);
    for s in 0..16_u16 {
        let mut phys = [5.0_f64; 4];
        for c in &mut phys {
            *c = 5.0 + 4.5 * next_unit_f64(&mut rng);
        }
        let (xi, _) = fill_xi_from_controls_f64(&controls, &phys);
        let (tgt_l, tgt_r) =
            eval_static_with_gra(&base_model, &oracle_params, &xi, &x_l, &x_r, &eval_cfg);
        let summary = capture_gras_vault_summary_for_stem(
            s,
            false,
            1.0,
            dep_digest,
            &base_model,
            &init_gra,
            &phys,
            &x_l,
            &x_r,
            &tgt_l,
            &tgt_r,
            &eval_cfg,
            true,
        )
        .expect("capture GRAS summary");

        // Verify 64 B zerocopy round-trip & digest equality
        let raw = summary.as_bytes();
        assert_eq!(raw.len(), GRAS_WIRE_BYTES);
        let decoded = GrasVaultSummaryWire::parse_and_validate(raw)
            .expect("zerocopy parse_and_validate must succeed");
        assert_eq!(decoded.stem_index.get(), s);
        assert_eq!(decoded.dependency_digest, dep_digest);
        owned_summaries.push(summary);
    }

    // Corrupting magic must fail validation immediately
    let mut bad_bytes = owned_summaries[0].as_bytes().to_vec();
    bad_bytes[0] = b'X';
    assert!(GrasVaultSummaryWire::parse_and_validate(&bad_bytes).is_err());

    let summary_refs: Vec<&GrasVaultSummaryWire> =
        owned_summaries.iter().map(|s| s.as_ref()).collect();

    // Zero-WAV stem-toggle / re-weighting re-solve across 16 cached GRAS records
    let mut stem_weights = [1.0_f64; 16];
    stem_weights[3] = 0.0; // toggled OFF
    stem_weights[11] = 0.0; // toggled OFF
    stem_weights[0] = 2.0; // boosted weight
    let resolve_cfg = GrasResolveConfig::default();

    let t0 = Instant::now();
    let resolved = resolve_gra_from_vault_gras_zero_wav(
        &init_wire,
        &summary_refs,
        Some(&stem_weights),
        &bounds,
        Some(&controls),
        &resolve_cfg,
    )
    .expect("zero-WAV GRAS re-solve must succeed");
    let resolve_elapsed_ms = t0.elapsed().as_secs_f64() * 1_000.0;
    assert_eq!(resolved.active_stem_count, 14);
    assert!(resolved.bibo_report.vm_audit_safe);
    assert!(
        resolved.final_surrogate < resolved.initial_surrogate,
        "zero-WAV GRAS re-solve must reduce surrogate: init={:.4} final={:.4}",
        resolved.initial_surrogate,
        resolved.final_surrogate
    );
    assert_zero_bibo_violations_10k_corners(
        &resolved.control_bus_wire,
        &controls,
        &bounds,
        0xCAFE_1111_2222_3333,
    );

    // Measure O(P + M) 81-row BIBO projection speed over 200 calls
    let mut wild = GraWeights::<16, 16, 16, 8>::zeros(GraTierProfile::Ultra);
    wild.active = true;
    wild.xi_dim = 12;
    wild.has_rat_direct = true;
    for r in 0..GRA_OUT_DELTA_DIM {
        for m in 0..16 {
            wild.v_proto[m][r] = 2.0 * (((r + m) as f32) * 0.31).sin();
            wild.w_rat_direct[r][m] = 1.5 * (((r * 3 + m) as f32) * 0.27).cos();
        }
    }
    // Measure O(P + M) 81-row BIBO projection speed over 200 warm L1D iterations
    // (re-perturbing one row per step without allocating 5 MiB of cold clones).
    let mut work = wild;
    // Warm up caches once before timing.
    let _ = project_gra_weights_bibo_hull_81(&mut work, &bounds, Some(&controls));
    let bibo_iters = 500_usize;
    let tb0 = Instant::now();
    for iter in 0..bibo_iters {
        work.v_proto[1][iter % GRA_OUT_DELTA_DIM] = 3.5;
        let rep = project_gra_weights_bibo_hull_81(&mut work, &bounds, Some(&controls));
        std::hint::black_box(rep.min_row_scale);
    }
    let bibo_avg_us = (tb0.elapsed().as_secs_f64() * 1_000_000.0) / (bibo_iters as f64);

    #[cfg(not(debug_assertions))]
    {
        assert!(
            bibo_avg_us < 5.0,
            "O(P + M) 81-row BIBO projection exceeded < 5 us release budget: {bibo_avg_us:.3} us"
        );
        assert!(
            resolve_elapsed_ms < 10.0,
            "16-stem zero-WAV GRAS re-solve exceeded < 10 ms release budget: {resolve_elapsed_ms:.3} ms"
        );
    }
    let _ = (bibo_avg_us, resolve_elapsed_ms);
}
