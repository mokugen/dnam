#![forbid(unsafe_code)]
//! Adversarial & Edge-Case Regression Suite (`dnam_capture::solver`, `dnam_capture::proj`,
//! `dnam_capture::stimulus::null_test`, `dnam_capture::whitebox`, and `dnam_engine`).

#[path = "step2_3_regressions/audit_and_null_test.rs"]
mod audit_and_null_test;

use std::collections::BTreeMap;

use dnam_capture::CORESET_FP32_FRAMES_PER_STEM;
use dnam_capture::proj::{
    DnamProjManifest, DnamProjView, PROJ_FLAG_HAS_GRAS, ProjChunkKind, StemProvenance,
    StmcTrajectoryWindow, VaultCaptureSpec, add_capture_with_options,
    build_dnam_proj_container_with_dnam_bin, build_proj_inpc_capsule, remove_capture_with_options,
    replace_capture_with_options, set_capture_enabled_with_options,
};
use dnam_capture::solver::{
    SolverOptions, StageAConfig, contract_256d_gram_tiled_wide192, run_stage_a_physics_probe,
    uplo_u_index,
};
use dnam_capture::stimulus::encode_coreset_fp32;
use dnam_engine::container::{
    build_dnam_container_from_dnam_bin, extract_dnam_bin, strip_container_to_tier,
};
use dnam_engine::provenance::DefaultCryptoProvider;
use dnam_engine::schema::{ControlSchemaDef, DnamJsonHeader};
use dnam_engine::{DnamEngine, Tier};
use dnam_train::{
    GraParamsF64, SonaV5ModelF64, decode_dnam_bin_to_v5_model, encode_v5_model_to_dnam_bin,
};
use dnam_vm::bin::{DNBN_FLAG_STEREO_OUT, DnamBinView};
use dnam_vm::math::DefaultMathBackend;
use zerocopy::IntoBytes;

use super::oracles::inject_controls_and_gra_into_dbin;

pub(super) fn make_range_ctrl(id: &str, lo: f32, hi: f32, def: f32) -> ControlSchemaDef {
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

pub(super) fn make_spec(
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
fn test_wide192_tiled_intra_and_cross_batch_cancellation_and_prime_stride() {
    // verify[train.gram.wide192]
    // verify[train.gram.accuracy-contract]
    let tiny_f32 = 2.0_f32.powi(-30);
    let tiny_f64 = f64::from(tiny_f32);
    let big_f32 = 1.0e8_f32;

    let n = 131usize;
    let mut feats = vec![[0.0_f32; 256]; n];
    let mut targets = vec![[0.0_f64; 2]; n];
    let weights = vec![1.0_f64; n];

    feats[0][0] = big_f32;
    feats[0][7] = big_f32;
    feats[1][0] = tiny_f32;
    feats[1][7] = 1.0;
    feats[2][0] = -big_f32;
    feats[2][7] = big_f32;

    feats[10][3] = big_f32;
    feats[10][19] = big_f32;
    feats[11][3] = tiny_f32;
    feats[11][19] = 1.0;
    feats[74][3] = -big_f32;
    feats[74][19] = big_f32;

    feats[20][5] = 1.0;
    feats[20][22] = 1.0;
    targets[20] = [1.0e8, 1.0];
    feats[21][5] = tiny_f32;
    feats[21][22] = 1.0;
    targets[21] = [1.0, tiny_f64];
    feats[22][5] = 1.0;
    feats[22][22] = -1.0;
    targets[22] = [-1.0e8, 1.0];

    let (g, c) = contract_256d_gram_tiled_wide192(&feats, &targets, &weights, 1);
    assert!((g[uplo_u_index(0, 7)] - tiny_f64).abs() <= 1.0e-20);
    assert!((g[uplo_u_index(3, 19)] - tiny_f64).abs() <= 1.0e-20);
    assert!((g[uplo_u_index(5, 22)] - tiny_f64).abs() <= 1.0e-20);
    assert!((c[5][0] - tiny_f64).abs() <= 1.0e-20);
    assert!((c[22][1] - tiny_f64).abs() <= 1.0e-20);

    let const_feats = vec![[1.0_f32; 256]; 100];
    let zero_tgt = vec![[0.0_f64; 2]; 100];
    let unit_w = vec![1.0_f64; 100];
    let (g_s7, _) = contract_256d_gram_tiled_wide192(&const_feats, &zero_tgt, &unit_w, 7);
    assert!((g_s7[uplo_u_index(0, 0)] - 100.0).abs() <= 1.0e-11);

    let two_neg60 = 2.0_f64.powi(-60);
    let mut norm_feats = vec![[0.0_f32; 256]; 8];
    let mut norm_targets = vec![[0.0_f64; 2]; 8];
    let norm_weights = vec![1.0_f64; 8];
    norm_feats[0][0] = 1.0;
    norm_feats[0][7] = 1.0;
    norm_feats[0][1] = 1.0;
    norm_feats[0][2] = 1.0;
    norm_feats[0][3] = 2.0;
    norm_feats[0][6] = 3.0;
    norm_feats[0][12] = 1.0;
    norm_targets[0] = [1.0, -1.0];

    norm_feats[1][0] = tiny_f32;
    norm_feats[1][7] = tiny_f32;
    norm_feats[1][1] = tiny_f32;
    norm_feats[1][2] = tiny_f32;
    norm_feats[1][12] = 1.0;
    norm_targets[1] = [two_neg60, two_neg60];

    norm_feats[2][0] = -1.0;
    norm_feats[2][7] = 1.0;
    norm_feats[2][1] = -1.0;
    norm_feats[2][2] = 1.0;
    norm_feats[2][12] = 1.0;
    norm_targets[2] = [-1.0, 1.0];

    let (g_norm, c_norm) =
        contract_256d_gram_tiled_wide192(&norm_feats, &norm_targets, &norm_weights, 1);
    assert_eq!(g_norm[uplo_u_index(0, 7)].to_bits(), two_neg60.to_bits());
    assert_eq!(g_norm[uplo_u_index(1, 2)].to_bits(), two_neg60.to_bits());
    assert_eq!(g_norm[uplo_u_index(3, 3)], 4.0);
    assert_eq!(g_norm[uplo_u_index(3, 6)], 6.0);
    assert_eq!(c_norm[12][0].to_bits(), two_neg60.to_bits());
    assert_eq!(c_norm[12][1].to_bits(), two_neg60.to_bits());
}

#[test]
fn test_engine_immediate_control_sync_reload_reset_and_tier_gain_trim() {
    // verify[train.pipeline.host-parity-and-export]
    // verify[train.pipeline.isomorphism-parity]
    let mut hdr = DnamJsonHeader::default_reference();
    hdr.io_config.inputs = 4;
    hdr.io_config.output_mode = "stereo".to_string();
    hdr.controls_schema = vec![make_range_ctrl("drive", 0.0, 10.0, 0.0)];

    let mut model = SonaV5ModelF64::new(48_000.0);
    model.header_flags = DNBN_FLAG_STEREO_OUT;
    model.strips[0].w_in_mid = [0.6; 4];
    model.strips[0].stages_s[0].drive = [1.2; 4];
    model.strips[0].w_ro_lr[0][0] = 0.45;
    model.strips[0].w_ro_lr[1][0] = 0.45;
    model.g_di_lr = [0.40, 0.35];
    let trims = [2.0_f32, 0.5, 1.25, 1.0];
    model.tier_gain_trim = trims.map(f64::from);

    let base_dbin = encode_v5_model_to_dnam_bin(&model, Tier::Ultra).unwrap();
    let mut man_a = DnamProjManifest::default_reference();
    man_a.base = hdr.clone();

    let mut gra_a = GraParamsF64::identity_conditioned(2);
    gra_a.mat.w_rat_direct[31][0] = 1.5;
    gra_a.mat.w_rat_direct[32][0] = 1.5;
    gra_a.enforce_anchor_invariant();
    let dbin_a = inject_controls_and_gra_into_dbin(&base_dbin, &man_a, &gra_a);
    let dnam_a = build_dnam_container_from_dnam_bin(&mut hdr.clone(), &dbin_a).unwrap();

    // 1. Pre-tick immediate sync (before sample 16's first 3 kHz control tick)
    let mut eng_def =
        DnamEngine::<DefaultMathBackend>::from_bytes_owned(&dnam_a, Tier::Ultra, 48_000).unwrap();
    eng_def.set_control_immediate(0, 0.0);
    let mut y_pre_def = [0.0_f32; 2];
    for _ in 0..24 {
        y_pre_def = eng_def.step_frame_sona(0.35, 0.35, false);
    }

    let mut eng_hi =
        DnamEngine::<DefaultMathBackend>::from_bytes_owned(&dnam_a, Tier::Ultra, 48_000).unwrap();
    eng_hi.set_control_immediate(0, 10.0);
    let mut y_pre_hi = [0.0_f32; 2];
    for _ in 0..24 {
        y_pre_hi = eng_hi.step_frame_sona(0.35, 0.35, false);
    }
    assert!(
        (y_pre_hi[0] - y_pre_def[0]).abs() > 1.0e-3,
        "set_control_immediate must update GRA outputs: hi={y_pre_hi:?} vs def={y_pre_def:?}"
    );

    // Verify reset_controls_to_defaults snaps back bit-identically
    let mut eng_reset =
        DnamEngine::<DefaultMathBackend>::from_bytes_owned(&dnam_a, Tier::Ultra, 48_000).unwrap();
    eng_reset.set_control_immediate(0, 10.0);
    eng_reset.reset_controls_to_defaults();
    let mut eng_fresh_def =
        DnamEngine::<DefaultMathBackend>::from_bytes_owned(&dnam_a, Tier::Ultra, 48_000).unwrap();
    for _ in 0..24 {
        assert_eq!(
            eng_reset.step_frame_sona(0.35, 0.35, false)[0].to_bits(),
            eng_fresh_def.step_frame_sona(0.35, 0.35, false)[0].to_bits(),
        );
    }

    // 2. reload_model_in_place must clear stale control state
    let dbin_b = inject_controls_and_gra_into_dbin(&base_dbin, &man_a, &GraParamsF64::zeros(0));
    let dnam_b = build_dnam_container_from_dnam_bin(&mut hdr.clone(), &dbin_b).unwrap();
    eng_hi
        .reload_model_in_place(&dnam_b, Tier::Ultra, 48_000)
        .unwrap();
    let mut eng_b_fresh =
        DnamEngine::<DefaultMathBackend>::from_bytes_owned(&dnam_b, Tier::Ultra, 48_000).unwrap();
    for _ in 0..24 {
        assert_eq!(
            eng_hi.step_frame_sona(0.35, 0.35, false)[0].to_bits(),
            eng_b_fresh.step_frame_sona(0.35, 0.35, false)[0].to_bits(),
        );
    }

    // 3. Verify `tier_gain_trim` scales Live 2x & Master 4x outputs + 0-ULP prefix stripping
    let mut untrimmed_model = decode_dnam_bin_to_v5_model(&dbin_a).unwrap();
    untrimmed_model.tier_gain_trim = [1.0; 4];
    let untrimmed_dbin = encode_v5_model_to_dnam_bin(&untrimmed_model, Tier::Ultra).unwrap();
    let dnam_untrimmed =
        build_dnam_container_from_dnam_bin(&mut hdr.clone(), &untrimmed_dbin).unwrap();

    for (t, (&tier, &tr)) in [Tier::Lite, Tier::Full, Tier::Pro, Tier::Ultra]
        .iter()
        .zip(&trims)
        .enumerate()
    {
        let mut e_trim =
            DnamEngine::<DefaultMathBackend>::from_bytes_owned(&dnam_a, tier, 48_000).unwrap();
        let mut e_raw =
            DnamEngine::<DefaultMathBackend>::from_bytes_owned(&dnam_untrimmed, tier, 48_000)
                .unwrap();
        let mut yt = [0.0_f32; 2];
        let mut yr = [0.0_f32; 2];
        for _ in 0..32 {
            yt = e_trim.step_frame_sona(0.25, 0.25, false);
            yr = e_raw.step_frame_sona(0.25, 0.25, false);
        }
        assert!(
            (yt[0] - yr[0] * tr).abs() <= 1.0e-5,
            "tier {t} trim mismatch: got {} vs expected {}",
            yt[0],
            yr[0] * tr
        );
    }

    let s_pro = strip_container_to_tier(&dnam_a, Tier::Pro).unwrap();
    let s_full = strip_container_to_tier(&s_pro, Tier::Full).unwrap();
    let s_lite = strip_container_to_tier(&s_full, Tier::Lite).unwrap();
    let mut e_direct_lite =
        DnamEngine::<DefaultMathBackend>::from_bytes_owned(&dnam_a, Tier::Lite, 48_000).unwrap();
    let mut e_strip_lite =
        DnamEngine::<DefaultMathBackend>::from_bytes_owned(&s_lite, Tier::Lite, 48_000).unwrap();
    for i in 0..64 {
        let x = 0.2 * ((i as f32) * 0.13).sin();
        let a = e_direct_lite.step_frame_sona(x, x, false);
        let b = e_strip_lite.step_frame_sona(x, x, false);
        assert_eq!(a[0].to_bits(), b[0].to_bits());
        assert_eq!(a[1].to_bits(), b[1].to_bits());
    }
}

#[test]
fn test_vault_path1_stride_autodetect_w_ctrl_preservation_and_with_options_apis() {
    // verify[train.cache.proj-vault]
    // verify[train.resume.kronecker-reassembly]
    let crypto = DefaultCryptoProvider::default();
    let mut manifest = DnamProjManifest::default_reference();
    manifest.base.controls_schema = vec![make_range_ctrl("gain", 0.0, 10.0, 5.0)];

    let mut seed_model = SonaV5ModelF64::new(48_000.0);
    seed_model.strips[0].w_in_mid = [0.25; 4];
    seed_model.strips[0].stages_s[0].drive = [0.6; 4];
    let mut seed_dbin = encode_v5_model_to_dnam_bin(&seed_model, Tier::Ultra).unwrap();
    let dry: Vec<f32> = (0..CORESET_FP32_FRAMES_PER_STEM)
        .map(|i| 0.35 * ((i as f32) * 0.071).sin() + 0.2 * ((i as f32) * 0.19).cos())
        .collect();
    let dry_lr: Vec<[f32; 2]> = dry.iter().map(|&x| [x, x]).collect();
    let wet_star: Vec<f32> = dry.iter().map(|&x| (1.5 * x).tanh()).collect();
    let wet_lr: Vec<[f32; 2]> = wet_star.iter().map(|&y| [y, y]).collect();
    let _ = run_stage_a_physics_probe(
        &manifest,
        &mut seed_dbin,
        &dry_lr,
        &wet_lr,
        None,
        StageAConfig::default(),
    );

    let seed_proj =
        build_dnam_proj_container_with_dnam_bin(&mut manifest.clone(), &[], &seed_dbin).unwrap();
    let mut schedule_320 = [0u8; 320];
    schedule_320[8..12].copy_from_slice(&1_024_u32.to_le_bytes());
    let inpc = build_proj_inpc_capsule(
        1,
        &[0x21; 256],
        &schedule_320,
        &encode_coreset_fp32(&dry, None),
    )
    .unwrap();

    let star_spec = make_spec(
        "star_5",
        true,
        BTreeMap::from([("gain".to_string(), serde_json::json!(5.0))]),
        &wet_star,
        vec![StmcTrajectoryWindow {
            control_id: 0,
            ctrl_kind: 0,
            active_opt: 0xFF,
            u_phys: 5.0,
            window_weight: 1.0,
            emr_velocity: 0.0,
        }],
    );
    let fast_preserve = SolverOptions {
        quality_mode: dnam_capture::solver::SolverQualityMode::ThresholdStop {
            target_slack_milli_db: 0,
            max_polish_iters: 1,
        },
        backend_preference: dnam_capture::solver::ComputeBackendPreference::Cpu,
        ..SolverOptions::preserve_backbone()
    };
    let proj_p2 =
        add_capture_with_options(&seed_proj, star_spec, Some(&inpc), fast_preserve).unwrap();

    let wet_hi: Vec<f32> = dry.iter().map(|&x| (3.1 * x).tanh()).collect();
    let off_spec = make_spec(
        "off_10",
        false,
        BTreeMap::from([("gain".to_string(), serde_json::json!(10.0))]),
        &wet_hi,
        vec![StmcTrajectoryWindow {
            control_id: 0,
            ctrl_kind: 0,
            active_opt: 0xFF,
            u_phys: 10.0,
            window_weight: 1.0,
            emr_velocity: 0.0,
        }],
    );
    let proj_p1 =
        add_capture_with_options(&proj_p2, off_spec.clone(), None, fast_preserve).unwrap();

    let v_p2 = DnamProjView::from_bytes(&proj_p2, &crypto).unwrap();
    let v_p1 = DnamProjView::from_bytes(&proj_p1, &crypto).unwrap();
    assert_ne!(v_p1.preamble.lifecycle_flags & PROJ_FLAG_HAS_GRAS, 0);
    let dbin_p2 = extract_dnam_bin(v_p2.chunk_slice(ProjChunkKind::Wght, 0).unwrap()).unwrap();
    let dbin_p1 = extract_dnam_bin(v_p1.chunk_slice(ProjChunkKind::Wght, 0).unwrap()).unwrap();
    let vp2 = DnamBinView::parse(dbin_p2).unwrap();
    let vp1 = DnamBinView::parse(dbin_p1).unwrap();

    // Path 1 must preserve lower-tier StarCenter strip states and T reflections bit-identically.
    assert_eq!(
        vp1.arena0.strip_0.w_ro_lr_f32.as_bytes(),
        vp2.arena0.strip_0.w_ro_lr_f32.as_bytes()
    );
    assert_eq!(
        vp1.arena0.reflections_lite.as_bytes(),
        vp2.arena0.reflections_lite.as_bytes()
    );

    let proj_dis =
        set_capture_enabled_with_options(&proj_p1, "off_10", false, fast_preserve).unwrap();
    let proj_rep =
        replace_capture_with_options(&proj_dis, "off_10", off_spec, fast_preserve).unwrap();
    let proj_rem = remove_capture_with_options(&proj_rep, "off_10", fast_preserve).unwrap();
    let v_rem = DnamProjView::from_bytes(&proj_rem, &crypto).unwrap();
    assert_eq!(v_rem.manifest.stems_registry.len(), 1);
}
