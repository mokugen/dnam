#![forbid(unsafe_code)]
//! Correctness & Isomorphism Audit Regressions (`Wide192Accum` narrow-span/mantissa cancellation,
//! subnormal/extreme-exponent `two_prod_dekker`, Boldo-Melquiond `round-to-odd`, non-centered
//! `StarCenter` control synchronization, Block-Triangular `STAT` strided consistency, silent
//! target safety, and steep filter `48 kHz` monotone progression).

use std::collections::BTreeMap;

use dnam_capture::CORESET_FP32_FRAMES_PER_STEM;
use dnam_capture::proj::{
    DnamProjManifest, PROJ_STAT_BYTES_ULTRA, StemProvenance, StmcTrajectoryWindow,
    VaultCaptureSpec, add_capture_with_options, build_dnam_proj_container_with_dnam_bin,
    build_proj_inpc_capsule, export_runtime_dnam, replace_capture_with_options,
    verify_dnam_bin_zero_dc,
};
use dnam_capture::solver::{
    SolverOptions, SolverQualityMode, StageAConfig, StageBSolveConfig, StageDAuditOptions,
    TrainerProgressHandle, Wide192Accum, accumulate_uplo_u_wide192, compute_integrated_lufs,
    contract_256d_gram_tiled_wide192, finalize_stage_d_and_audit, run_stage_a_physics_probe,
    solve_stage_b_backbone_with_progress, solve_stage_c_knobs, uplo_u_index, uplo_u_packed_len,
};
use dnam_capture::stimulus::{compute_stmc_psd_88_and_spectral_4096, encode_coreset_fp32};
use dnam_engine::container::build_dnam_container_from_dnam_bin;
use dnam_engine::schema::ControlSchemaDef;
use dnam_engine::{DnamEngine, Tier};
use dnam_train::{
    GraParamsF64, SonaV5ModelF64, decode_dnam_bin_to_v5_model, encode_v5_model_to_dnam_bin,
};
use dnam_vm::bin::DnamBinView;
use dnam_vm::math::DefaultMathBackend;
use zerocopy::FromBytes;
use zerocopy::byteorder::little_endian::{F32, F64};

use super::oracles::{clear_output_readout_weights, inject_controls_and_gra_into_dbin};

#[path = "step2_3_correctness_audit/brickwall_sr_monotone.rs"]
mod brickwall_sr_monotone;

fn populate_sona_teacher_model() -> SonaV5ModelF64 {
    let mut model = SonaV5ModelF64::new(48_000.0);
    model.g_di_lr = [0.22, 0.22];
    let scales = [0.30_f64, 0.18, 0.10, 0.05];
    for (s_idx, strip) in model.strips.iter_mut().enumerate() {
        let t_idx = if s_idx == 0 {
            0
        } else if s_idx == 1 {
            1
        } else if s_idx < 4 {
            2
        } else {
            3
        };
        let sc = scales[t_idx];
        for lane in 0..4 {
            let phase = (((s_idx * 7 + lane * 3 + 1) % 11) as f64 - 5.0) / 5.0;
            strip.w_in_mid[lane] = 0.35 + 0.05 * phase;
            strip.stages_s[0].drive[lane] = 0.85 + 0.15 * phase;
            strip.stages_s[0].lin_mix[lane] = 0.4;
        }
        for f in 0..24 {
            let p = (((s_idx * 5 + f * 3 + t_idx) % 7) as f64 - 3.0) / 3.0;
            strip.w_ro_lr[0][f] = sc * 0.12 * p;
            strip.w_ro_lr[1][f] = sc * 0.12 * p;
        }
    }
    for (m, lm) in model.l_modal.iter_mut().enumerate() {
        let sc = scales[m / 8];
        let sign = if m % 2 == 0 { 1.0 } else { -0.8 };
        lm.log2_fc_hz = 7.0 + 0.2 * (m as f64);
        lm.k = 0.65;
        lm.b_gamma = 1.0;
        lm.w_lp_l = sc * 0.14 * sign;
        lm.w_lp_r = sc * 0.14 * sign;
    }
    model.t_dense_l[0] = 0.35;
    model.t_dense_r[0] = 0.35;
    model
}

fn make_range_ctrl(id: &str, lo: f32, hi: f32, def: f32) -> ControlSchemaDef {
    serde_json::from_value(serde_json::json!({
        "id": id,
        "name": id,
        "type": "range",
        "lobatto_degree": 2,
        "declared_range": [lo, hi],
        "safe_clamped_range": [lo, hi],
        "default": def
    }))
    .unwrap()
}

fn make_spec(
    id: &str,
    is_star: bool,
    meta: BTreeMap<String, serde_json::Value>,
    wet_mono: &[f32],
    windows: Vec<StmcTrajectoryWindow>,
) -> VaultCaptureSpec {
    VaultCaptureSpec {
        stem_id: id.to_string(),
        is_star_center: is_star,
        enabled: true,
        is_stereo: false,
        pad_gain_f32: 1.0,
        fractional_lag_samples_f32: 0.0,
        controls_meta: meta,
        provenance: StemProvenance {
            input_pcm_sha256: "0".repeat(64),
            target_pcm_sha256: "1".repeat(64),
            num_frames: CORESET_FP32_FRAMES_PER_STEM as u64,
        },
        user_metadata: BTreeMap::new(),
        extracted_physics: None,
        windows,
        band_psd_summary_88: [0u8; 88],
        n_comb_bins: 32,
        spectral_summary_4096: [0u8; 4_096],
        wet_coreset_fp32: encode_coreset_fp32(wet_mono, None),
        optional_spcm: None,
    }
}

#[test]
fn test_wide192_c_and_g_narrow_span_and_f32_mantissa_intra_batch_cancellation() {
    // verify[train.gram.wide192]
    // verify[train.gram.accuracy-contract]
    let n = 64usize;
    let mut feats = vec![[0.0_f32; 256]; n];
    let mut targets = vec![[0.0_f64; 2]; n];
    let weights = vec![1.0_f64; n];

    let s16 = 2.0_f32.powi(-16);
    feats[0][2] = 1.0;
    targets[0][0] = 1.0;
    feats[1][2] = s16;
    targets[1][0] = 2.0_f64.powi(-16) + 2.0_f64.powi(-40);
    feats[2][2] = -1.0;
    targets[2][0] = 1.0;
    feats[3][2] = -s16;
    targets[3][0] = 2.0_f64.powi(-16);

    let u23 = 1.0_f32 + 2.0_f32.powi(-23);
    let t40 = 1.0_f64 + 2.0_f64.powi(-40);
    feats[8][5] = 1.0;
    targets[8][1] = 1.0;
    feats[9][5] = u23;
    targets[9][1] = t40;
    feats[10][5] = -1.0;
    targets[10][1] = t40;
    feats[11][5] = -u23;
    targets[11][1] = 1.0;

    let a_small = 2.0_f32.powi(-5) * (1.0_f32 + 2.0_f32.powi(-23));
    let b_small = 2.0_f32.powi(-5) * (1.0_f32 + 2.0_f32.powi(-22));
    feats[16][0] = 1.0;
    feats[16][9] = 1.0;
    feats[17][0] = a_small;
    feats[17][9] = a_small;
    feats[18][0] = -1.0;
    feats[18][9] = 1.0;
    feats[19][0] = -2.0_f32.powi(-5);
    feats[19][9] = b_small;

    feats[24][12] = 1.0;
    feats[24][13] = 1.0;
    feats[25][12] = a_small;
    feats[25][13] = a_small;
    feats[26][12] = -1.0;
    feats[26][13] = 1.0;
    feats[27][12] = -2.0_f32.powi(-5);
    feats[27][13] = b_small;

    let (g, c) = contract_256d_gram_tiled_wide192(&feats, &targets, &weights, 1);
    assert_eq!(c[2][0].to_bits(), (2.0_f64.powi(-56)).to_bits());
    assert_eq!(c[5][1].to_bits(), (2.0_f64.powi(-63)).to_bits());
    assert_eq!(
        g[uplo_u_index(0, 9)].to_bits(),
        (2.0_f64.powi(-56)).to_bits()
    );
    assert_eq!(
        g[uplo_u_index(12, 13)].to_bits(),
        (2.0_f64.powi(-56)).to_bits()
    );
}

#[test]
fn test_wide192_subnormal_extreme_exponent_and_half_ulp_tie_round_to_odd() {
    // verify[train.gram.wide192]
    let mut acc_hi = Wide192Accum::zero();
    let a_big = 2.0_f64.powi(996) * (1.0 + 2.0_f64.powi(-30));
    let b_tiny = 2.0_f64.powi(-996) * (1.0 - 2.0_f64.powi(-30));
    acc_hi.add_product(a_big, b_tiny);
    acc_hi.add_f64(-1.0);
    assert_eq!(acc_hi.to_f64().to_bits(), (-2.0_f64.powi(-60)).to_bits());

    let mut acc_sub = Wide192Accum::zero();
    acc_sub.add_f64(1.0);
    acc_sub.add_product(2.0_f64.powi(-1040), 2.0_f64.powi(-20));
    acc_sub.add_f64(-1.0);
    assert_eq!(acc_sub.to_f64().to_bits(), (2.0_f64.powi(-1060)).to_bits());

    let mut tie_up = Wide192Accum::zero();
    tie_up.add_f64(1.0);
    tie_up.add_f64(2.0_f64.powi(-53));
    tie_up.add_f64(2.0_f64.powi(-108));
    assert_eq!(
        tie_up.to_f64().to_bits(),
        (1.0_f64 + 2.0_f64.powi(-52)).to_bits()
    );

    let mut g = vec![Wide192Accum::zero(); uplo_u_packed_len(4)];
    let mut c = vec![[Wide192Accum::zero(); 2]; 4];
    accumulate_uplo_u_wide192(&mut g, &mut c, &[1.0, 2.0, 0.0, 0.0], [1.0, -1.0], 1.0);
    assert_eq!(g[uplo_u_index(0, 1)].to_f64(), 2.0);
}

#[test]
fn test_non_centered_star_control_and_dynamic_w_ctrl_isomorphism_and_repool() {
    // verify[train.pipeline.isomorphism-parity]
    let mut manifest = DnamProjManifest::default_reference();
    manifest.base.io_config.inputs = 1;
    manifest.base.io_config.output_mode = "mono".to_string();
    manifest.base.controls_schema = vec![make_range_ctrl("drive", 0.0, 10.0, 8.0)];

    let n = CORESET_FP32_FRAMES_PER_STEM;
    let dry_mono: Vec<f32> = (0..n)
        .map(|i| 0.30 * ((i as f32) * 0.071).sin() + 0.18 * ((i as f32) * 0.233).cos())
        .collect();

    let gt_model = populate_sona_teacher_model();
    let base_gt_dbin = encode_v5_model_to_dnam_bin(&gt_model, Tier::Ultra).unwrap();

    let mut gt_manifest = manifest.clone();
    gt_manifest.base.controls_schema[0].safe_clamped_range = Some([6.0, 8.0]);
    let mut gt_gra = GraParamsF64::identity_conditioned(2);
    gt_gra.mat.w_rat_direct[31][0] = 0.25;
    gt_gra.enforce_anchor_invariant();
    let gt_dbin = inject_controls_and_gra_into_dbin(&base_gt_dbin, &gt_manifest, &gt_gra);
    let mut gt_hdr = gt_manifest.base.clone();
    let gt_dnam = build_dnam_container_from_dnam_bin(&mut gt_hdr, &gt_dbin).expect("valid gt dnam");
    let mut gt_eng =
        DnamEngine::<DefaultMathBackend>::from_bytes_owned(&gt_dnam, Tier::Ultra, 48_000).unwrap();

    let render_at = |eng: &mut DnamEngine<'_, DefaultMathBackend>, ctrl_val: f32| -> Vec<f32> {
        eng.reset_to_dc_equilibrium();
        eng.set_control_immediate(0, ctrl_val);
        let lat = eng.latency_samples();
        let mut out = Vec::with_capacity(dry_mono.len());
        for i in 0..(dry_mono.len() + lat) {
            let x = if i < dry_mono.len() { dry_mono[i] } else { 0.0 };
            let frame = eng.step_frame_sona(x, x, true);
            if i >= lat {
                out.push(frame[0]);
            }
        }
        out
    };
    let wet_star = render_at(&mut gt_eng, 8.0);
    let wet_lo = render_at(&mut gt_eng, 6.0);

    let mut seed_model = decode_dnam_bin_to_v5_model(&base_gt_dbin).unwrap();
    clear_output_readout_weights(&mut seed_model);
    let seed_dbin = encode_v5_model_to_dnam_bin(&seed_model, Tier::Ultra).unwrap();
    let seed_proj =
        build_dnam_proj_container_with_dnam_bin(&mut manifest.clone(), &[], &seed_dbin).unwrap();
    let mut schedule_320 = [0u8; 320];
    schedule_320[8..12].copy_from_slice(&1_024_u32.to_le_bytes());
    let inpc = build_proj_inpc_capsule(
        1,
        &[0x21; 256],
        &schedule_320,
        &encode_coreset_fp32(&dry_mono, None),
    )
    .unwrap();

    let make_win = |u_phys: f32| {
        vec![StmcTrajectoryWindow {
            control_id: 0,
            ctrl_kind: 0,
            active_opt: 0xFF,
            u_phys,
            window_weight: 1.0,
            emr_velocity: 0.0,
        }]
    };
    let star_meta = BTreeMap::from([("drive".to_string(), serde_json::json!(8.0))]);
    let lo_meta = BTreeMap::from([("drive".to_string(), serde_json::json!(6.0))]);

    let opts_preserve = SolverOptions {
        stage_a: StageAConfig {
            preserve_existing_backbone: true,
            vp_gn_steps: 1,
        },
        gram_frame_stride: 1,
        clear_dynamic_w_ctrl: false,
        ..SolverOptions::fast_threshold_stop()
    };
    let proj1 = add_capture_with_options(
        &seed_proj,
        make_spec("star", true, star_meta.clone(), &wet_star, make_win(8.0)),
        Some(&inpc),
        opts_preserve,
    )
    .unwrap();
    let proj2 = add_capture_with_options(
        &proj1,
        make_spec("lo", false, lo_meta, &wet_lo, make_win(6.0)),
        None,
        opts_preserve,
    )
    .unwrap();

    let exported = export_runtime_dnam(&proj2, Some(Tier::Ultra)).unwrap();
    let mut dist_eng =
        DnamEngine::<DefaultMathBackend>::from_bytes_owned(&exported, Tier::Ultra, 48_000).unwrap();
    let pred_star = render_at(&mut dist_eng, 8.0);
    let err_e: f64 = pred_star[256..1_024]
        .iter()
        .zip(&wet_star[256..1_024])
        .map(|(&a, &b)| {
            let d = f64::from(a) - f64::from(b);
            d * d
        })
        .sum();
    let sig_e: f64 = wet_star[256..1_024]
        .iter()
        .map(|&b| f64::from(b) * f64::from(b))
        .sum();
    let esr_db = 10.0 * (err_e / sig_e.max(1e-18)).max(1e-18).log10();
    assert!(
        esr_db < -25.0,
        "non-centered StarCenter isomorphism ESR must be < -25 dB, got {esr_db} dB"
    );

    // Replace StarCenter with clear_dynamic_w_ctrl = true and verify mode-matched LUFS parity
    let wet_scaled: Vec<f32> = dry_mono.iter().map(|&x| 0.42 * x).collect();
    let proj3 = replace_capture_with_options(
        &proj2,
        "star",
        make_spec("star", true, star_meta, &wet_scaled, make_win(8.0)),
        SolverOptions::fast_threshold_stop(),
    )
    .unwrap();
    let mut lufs = [0.0_f64; 4];
    for (t_idx, tier) in [Tier::Lite, Tier::Full, Tier::Pro, Tier::Ultra]
        .into_iter()
        .enumerate()
    {
        let b = export_runtime_dnam(&proj3, Some(tier)).unwrap();
        let mut e = DnamEngine::<DefaultMathBackend>::from_bytes_owned(&b, tier, 48_000).unwrap();
        e.set_offline_bounce(matches!(tier, Tier::Pro | Tier::Ultra));
        e.reset_to_dc_equilibrium();
        e.set_control_immediate(0, 8.0);
        let lat = e.latency_samples();
        let mut frames = Vec::with_capacity(1_024);
        for i in 0..(1_024 + lat) {
            let x = if i < 1_024 { dry_mono[i] } else { 0.0 };
            let frame = e.step_frame_sona(x, x, true);
            if i >= lat + 256 {
                frames.push(frame);
            }
        }
        lufs[t_idx] = compute_integrated_lufs(&frames, 48_000);
    }
    assert!(lufs[3] > -55.0);
    for &lu in &lufs {
        assert!((lu - lufs[3]).abs() <= 0.15, "loudness mismatch: {lufs:?}");
    }
}

#[test]
fn test_mode0_shortcut_wdw_binary_flag_and_b_head_guards() {
    // verify[train.pipeline.isomorphism-parity]
    let mut manifest = DnamProjManifest::default_reference();
    manifest.base.controls_schema = vec![make_range_ctrl("tone", 0.0, 10.0, 7.5)];
    let mut model = SonaV5ModelF64::new(48_000.0);
    model.g_di_lr = [0.35, 0.25];
    let mut dbin = encode_v5_model_to_dnam_bin(&model, Tier::Ultra).unwrap();

    let dry_lr: Vec<[f32; 2]> = (0..512)
        .map(|i| {
            let v = 0.2 * ((i as f32) * 0.11).sin();
            [v, -0.5 * v]
        })
        .collect();
    let _sb = solve_stage_b_backbone_with_progress(
        &manifest,
        &mut dbin,
        &dry_lr,
        &dry_lr,
        0,
        StageBSolveConfig {
            gram_frame_stride: 1,
            preserve_existing_backbone: false,
            quality_mode: SolverQualityMode::ThresholdStop {
                target_slack_milli_db: 0,
                max_polish_iters: 1,
            },
            backend_preference: dnam_capture::solver::ComputeBackendPreference::Cpu,
            ..StageBSolveConfig::default()
        },
        &TrainerProgressHandle::default(),
    )
    .unwrap();
    let stmc_map = BTreeMap::new();
    let sc = solve_stage_c_knobs(&manifest, &mut dbin, &stmc_map, &dry_lr, 0, false).unwrap();
    let _sd = finalize_stage_d_and_audit(
        &mut manifest,
        &mut dbin,
        &dry_lr,
        Some(&dry_lr),
        None,
        0.0,
        StageDAuditOptions::PATH1_HEAD_ONLY,
    )
    .unwrap();
    assert!(sc.gras_chunks_by_id.is_empty());
    assert!(verify_dnam_bin_zero_dc(&dbin).is_ok());
    assert!(
        !manifest
            .base
            .compile_clamp_descriptors()
            .unwrap()
            .is_empty()
    );
}

#[test]
fn test_strided_bezout_gram_inner_product_consistency() {
    // verify[train.pipeline.nested-varpro-schur]
    for phase_hit in [true, false] {
        let n = 4_096usize;
        let mut pulse_dry = vec![[0.0_f32; 2]; n];
        let mut pulse_wet = vec![[0.0_f32; 2]; n];
        for i in 256..n {
            let on_stride = (i - 256) % 4 == 0;
            let amp = if on_stride == phase_hit {
                0.75_f32
            } else {
                0.06_f32
            };
            let x = amp * ((i as f32) * 0.13).sin();
            pulse_dry[i] = [x, x];
            pulse_wet[i] = [0.68 * x, 0.68 * x];
        }
        let mut man = DnamProjManifest::default_reference();
        man.base.io_config.inputs = 1;
        man.base.io_config.output_mode = "mono".to_string();
        let mut dbin =
            encode_v5_model_to_dnam_bin(&SonaV5ModelF64::new(48_000.0), Tier::Ultra).unwrap();
        let _ = run_stage_a_physics_probe(
            &man,
            &mut dbin,
            &pulse_dry,
            &pulse_wet,
            None,
            StageAConfig {
                preserve_existing_backbone: false,
                vp_gn_steps: 1,
            },
        );
        let sb = solve_stage_b_backbone_with_progress(
            &man,
            &mut dbin,
            &pulse_dry,
            &pulse_wet,
            0,
            StageBSolveConfig {
                gram_frame_stride: 4,
                preserve_existing_backbone: false,
                quality_mode: SolverQualityMode::ThresholdStop {
                    target_slack_milli_db: 0,
                    max_polish_iters: 1,
                },
                backend_preference: dnam_capture::solver::ComputeBackendPreference::Cpu,
                ..StageBSolveConfig::default()
            },
            &TrainerProgressHandle::default(),
        )
        .unwrap();
        assert_eq!(sb.stat_bytes.len(), PROJ_STAT_BYTES_ULTRA);
        assert_eq!(sb.packed_gram_256.len(), uplo_u_packed_len(256));
        let stat_words = <[F64]>::ref_from_bytes(&sb.stat_bytes).unwrap();
        for d in 0..256 {
            let idx = uplo_u_index(d, d);
            let gram_diag = sb.packed_gram_256[idx];
            let stat_diag = stat_words[idx].get();
            assert!(gram_diag.is_finite() && gram_diag >= 0.0 && stat_diag.is_finite());
        }
        let sd = finalize_stage_d_and_audit(
            &mut man,
            &mut dbin,
            &pulse_dry,
            Some(&pulse_wet),
            Some(sb.prefix_phase_lock_db),
            sb.elapsed_ms,
            StageDAuditOptions::PATH2_FULL,
        )
        .unwrap();
        assert!(sd.tier_phase_lock_db.iter().all(|v| v.is_finite()));
    }
}

#[test]
fn test_48k_window_lifting_selects_broadband_segment() {
    // verify[train.pipeline.physics-probe]
    use dnam_capture::realign_fractional_kaiser64;
    use dnam_capture::solver::{
        build_v3_causal_probe_excitation, estimate_v3_causal_deadtime_and_polarity,
    };
    use dnam_capture::stimulus::waveforms::{
        deterministic_seed_256, synthesize_a5_musical_transient_coreset,
    };
    use dnam_fixtures::{BlackBoxModel, Chain05PureLtiCabAndRoom};

    let seed = deterministic_seed_256(0x48_000_C05);
    let (dry_48k, _) = synthesize_a5_musical_transient_coreset(&seed, 48_000, 1, 48_000);
    let mut cab = Chain05PureLtiCabAndRoom::new();
    cab.reset();
    let meta = cab.metadata();
    let ctrls: Vec<f32> = meta.controls.iter().map(|c| c.default_norm).collect();
    let sws: Vec<u8> = meta.switches.iter().map(|s| s.default_index).collect();
    let mut out_l = vec![0.0_f32; 48_000];
    let mut out_r = vec![0.0_f32; 48_000];
    for (i, &x) in dry_48k.iter().enumerate() {
        let mut y = [0.0_f32; 2];
        cab.process_frame(&[x], &mut y, &ctrls, &sws);
        out_l[i] = y[0];
        out_r[i] = y[1];
    }
    let probe: Vec<f32> = build_v3_causal_probe_excitation()
        .iter()
        .map(|v| v[0])
        .collect();
    cab.reset();
    let probe_wet: Vec<f32> = probe
        .iter()
        .map(|&x| {
            let mut y = [0.0_f32; 2];
            cab.process_frame(&[x], &mut y, &ctrls, &sws);
            y[0]
        })
        .collect();
    let (lag, inv) = estimate_v3_causal_deadtime_and_polarity(&probe, &probe_wet);
    let out_l = realign_fractional_kaiser64(&out_l, lag, 0.0, inv);
    let out_r = realign_fractional_kaiser64(&out_r, lag, 0.0, inv);
    let dry_lr: Vec<[f32; 2]> = dry_48k.iter().map(|&x| [x, x]).collect();
    let wet_lr: Vec<[f32; 2]> = out_l.iter().zip(&out_r).map(|(&l, &r)| [l, r]).collect();
    let mut man48 = DnamProjManifest::default_reference();
    man48.base.io_config.inputs = 1;
    man48.base.io_config.output_mode = "stereo".to_string();
    let mut dbin48 =
        encode_v5_model_to_dnam_bin(&SonaV5ModelF64::new(48_000.0), Tier::Ultra).unwrap();
    let _ = run_stage_a_physics_probe(
        &man48,
        &mut dbin48,
        &dry_lr,
        &wet_lr,
        None,
        StageAConfig {
            preserve_existing_backbone: false,
            vp_gn_steps: 2,
        },
    );
    let sb48 = solve_stage_b_backbone_with_progress(
        &man48,
        &mut dbin48,
        &dry_lr,
        &wet_lr,
        0,
        StageBSolveConfig {
            quality_mode: SolverQualityMode::ThresholdStop {
                target_slack_milli_db: 0,
                max_polish_iters: 1,
            },
            backend_preference: dnam_capture::solver::ComputeBackendPreference::Cpu,
            ..StageBSolveConfig::default()
        },
        &TrainerProgressHandle::default(),
    )
    .unwrap();
    let sd48 = finalize_stage_d_and_audit(
        &mut man48,
        &mut dbin48,
        &dry_lr,
        Some(&wet_lr),
        Some(sb48.prefix_phase_lock_db),
        sb48.elapsed_ms,
        StageDAuditOptions::PATH2_FULL,
    )
    .unwrap();
    assert!(
        sd48.tier_phase_lock_db[3] < -12.0,
        "Chain-05 must achieve < -12 dB Ultra PhaseLock_dB, got {:?}",
        sd48.tier_phase_lock_db
    );
}

fn synthesize_coreset_dry() -> (Vec<f32>, Vec<[f32; 2]>) {
    use dnam_capture::stimulus::waveforms::{
        deterministic_seed_256, synthesize_a5_musical_transient_coreset,
    };

    let seed = deterministic_seed_256(0x9988_7766);
    let (dry_l, _) = synthesize_a5_musical_transient_coreset(&seed, 8_192, 1, 48_000);
    let dry_lr: Vec<[f32; 2]> = dry_l.iter().map(|&x| [x, x]).collect();
    (dry_l, dry_lr)
}

fn assert_steep_lti_filter_phase_lock(label: &str, dry: &[[f32; 2]], wet: &[[f32; 2]]) {
    let mut man = DnamProjManifest::default_reference();
    man.base.io_config.inputs = 1;
    man.base.io_config.output_mode = "mono".to_string();
    let mut dbin =
        encode_v5_model_to_dnam_bin(&SonaV5ModelF64::new(48_000.0), Tier::Ultra).unwrap();
    let wet_mono: Vec<f32> = wet.iter().map(|w| w[0]).collect();
    let (_, spec_4096) = compute_stmc_psd_88_and_spectral_4096(&wet_mono, None);
    let sa = run_stage_a_physics_probe(
        &man,
        &mut dbin,
        dry,
        wet,
        Some(&spec_4096),
        StageAConfig {
            preserve_existing_backbone: false,
            vp_gn_steps: 2,
        },
    );
    assert!(
        sa.crossover_hz <= 105.0,
        "{label} high-passed target must lower crossover <= 105 Hz, got {}",
        sa.crossover_hz
    );
    let sb = solve_stage_b_backbone_with_progress(
        &man,
        &mut dbin,
        dry,
        wet,
        0,
        StageBSolveConfig {
            quality_mode: SolverQualityMode::ThresholdStop {
                target_slack_milli_db: 0,
                max_polish_iters: 1,
            },
            backend_preference: dnam_capture::solver::ComputeBackendPreference::Cpu,
            ..StageBSolveConfig::default()
        },
        &TrainerProgressHandle::default(),
    )
    .unwrap();
    let sd = finalize_stage_d_and_audit(
        &mut man,
        &mut dbin,
        dry,
        Some(wet),
        Some(sb.prefix_phase_lock_db),
        sb.elapsed_ms,
        StageDAuditOptions::PATH2_FULL,
    )
    .unwrap();
    assert!(
        sd.tier_phase_lock_db[3] < -5.0,
        "{label} must achieve < -5 dB Ultra PhaseLock_dB, got {:?}",
        sd.tier_phase_lock_db
    );
}

#[test]
fn test_silent_muted_target_phase_lock_safety() {
    // verify[train.pipeline.physics-probe]
    // verify[train.pipeline.nested-varpro-schur]
    // verify[train.pipeline.host-parity-and-export]
    let (_, dry) = synthesize_coreset_dry();
    let zero_wet = vec![[0.0_f32; 2]; dry.len()];
    let mut man0 = DnamProjManifest::default_reference();
    man0.base.io_config.inputs = 1;
    man0.base.io_config.output_mode = "mono".to_string();
    let mut dbin0 =
        encode_v5_model_to_dnam_bin(&SonaV5ModelF64::new(48_000.0), Tier::Ultra).unwrap();
    let _ = run_stage_a_physics_probe(
        &man0,
        &mut dbin0,
        &dry,
        &zero_wet,
        None,
        StageAConfig {
            preserve_existing_backbone: false,
            vp_gn_steps: 1,
        },
    );
    let sb0 = solve_stage_b_backbone_with_progress(
        &man0,
        &mut dbin0,
        &dry,
        &zero_wet,
        0,
        StageBSolveConfig {
            quality_mode: SolverQualityMode::ThresholdStop {
                target_slack_milli_db: 0,
                max_polish_iters: 1,
            },
            backend_preference: dnam_capture::solver::ComputeBackendPreference::Cpu,
            ..StageBSolveConfig::default()
        },
        &TrainerProgressHandle::default(),
    )
    .unwrap();
    let sd0 = finalize_stage_d_and_audit(
        &mut man0,
        &mut dbin0,
        &dry,
        Some(&zero_wet),
        Some(sb0.prefix_phase_lock_db),
        sb0.elapsed_ms,
        StageDAuditOptions::PATH2_FULL,
    )
    .unwrap();
    assert_eq!(sd0.tier_lufs, [-120.0; 4]);
    let view0 = DnamBinView::parse(&dbin0).unwrap();
    let trims = view0.arena0.meta_and_pooled_pq.tier_gain_trim.map(F32::get);
    assert_eq!(trims, [1.0_f32; 4]);
}

#[test]
#[ignore = "requires sequential [8,16,24,32] L_modal residual fitting, algebraic g_0 factorization, and excited-bin BLA"]
fn test_steep_brickwall_bp_phase_lock_safety() {
    let (dry_l, dry_lr) = synthesize_coreset_dry();
    let mut bp_wet = vec![[0.0_f32; 2]; dry_l.len()];
    let r_hp450 = (-2.0 * std::f64::consts::PI * 450.0 / 48_000.0).exp();
    let r_lp800 = (-2.0 * std::f64::consts::PI * 800.0 / 48_000.0).exp();
    let (mut s_hp8, mut s_lp8) = ([0.0_f64; 8], [0.0_f64; 8]);
    for (i, &x) in dry_l.iter().enumerate() {
        let mut v = f64::from(x);
        for st in &mut s_hp8 {
            let lp = (1.0 - r_hp450) * v + r_hp450 * *st;
            *st = lp;
            v -= lp;
        }
        for st in &mut s_lp8 {
            *st = (1.0 - r_lp800) * v + r_lp800 * *st;
            v = *st;
        }
        let bq = (3.5 * v) as f32;
        bp_wet[i] = [bq, bq];
    }
    assert_steep_lti_filter_phase_lock("brickwall_bp_450_800", &dry_lr, &bp_wet);
}

#[test]
fn test_steep_lti_hp_3500hz_phase_lock_safety() {
    let (dry_l, dry_lr) = synthesize_coreset_dry();
    let mut hp_wet = vec![[0.0_f32; 2]; dry_l.len()];
    let r_hp3500 = (-2.0 * std::f64::consts::PI * 3_500.0 / 48_000.0).exp();
    let mut s_hp2 = [0.0_f64; 2];
    for (i, &x) in dry_l.iter().enumerate() {
        let mut vh = f64::from(x);
        for st in &mut s_hp2 {
            let lp = (1.0 - r_hp3500) * vh + r_hp3500 * *st;
            *st = lp;
            vh -= lp;
        }
        let hq = (1.8 * vh) as f32;
        hp_wet[i] = [hq, hq];
    }
    assert_steep_lti_filter_phase_lock("lti_hp_3500hz", &dry_lr, &hp_wet);
}
