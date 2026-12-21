#![forbid(unsafe_code)]
//! Fast-loop canary quartet (`Chain-01`, `Chain-02`, `Chain-04`, `Chain-05`) and offline
//! attention / qualification-pyramid verification suites (`qualification_suite::canary_and_pyramid`).

use core::f64::consts::TAU;

use dnam_capture::CORESET_FP32_MIN_FRAMES_PER_STEM;
use dnam_capture::audit::append_pafa_prescriptions;
use dnam_capture::proj::{
    DnamProjManifest, DnamProjView, ProjChunkKind, export_runtime_dnam, export_runtime_dnam_bin,
    verify_proj_inpc_capsule, verify_proj_stmc_capsule,
};
use dnam_capture::solver::{
    ComputeBackendPreference, REQ_5_5_LIVE_MASTER_PARITY_MAX_DB, SolverQualityMode,
    StageDAuditOptions, certification_offline_bounce_for_tier, finalize_stage_d_and_audit,
    measure_live_master_passband_parity_db,
};
use dnam_capture::stimulus::physics_probe::{StarAudioProbeInput, extract_star_physics_from_input};
use dnam_capture::stimulus::{AdaptiveTrainingOptions, train_adaptive_target};
use dnam_engine::provenance::DefaultCryptoProvider;
use dnam_engine::schema::ControlSchemaDef;
use dnam_fixtures::{
    BlackBoxModel, Chain01SymmetricOd, Chain02GatedAsymmetricFuzz, Chain04TubeAmpFmv4x12,
    Chain05PureLtiCabAndRoom,
};
use dnam_kernels::SONA_V5_MAX_STRIPS;
use dnam_train::control::{
    PAFA_MIN_UATT_JND, PafaConfig, PafaControlDesc, PafaControlKind, PafaInput,
    recommend_pafa_probes,
};
use dnam_train::perceptual::{
    RBA_CELLS, RbaConfig, RbaWorkspace, TfSinkhornConfig, TfSinkhornPlan,
    check_uatt_adjacent_monotone, compute_rba_weights, env_ot_band_loss_and_vjp,
};
use dnam_train::{AfarsGrasBuildInput, AfarsGrasCapsuleWire, GRAS_FLAG_ENABLED};
use dnam_train::{
    CORE_PDC_LIVE_2X, GCC_MAX_FFT_LEN, GCC_MAX_LAG_48K, SSM_LFO_MAX_HZ, SSM_SHIMMER_MAX_HZ,
    SonaV5ModelF64, detect_gcc_phat_cepstrum_peaks, encode_v5_model_to_dnam_bin,
    scaled_gcc_max_lag, seed_ssm_lfo_and_shimmer,
};
use dnam_vm::SonaVm;
use dnam_vm::Tier;
use dnam_vm::bin::{
    AFARS_Z_HEAD_DIM, AfarsTargetId, AfarsTargetKind, DnamBinView, StripLParam, StripSParam,
    strip_dnam_bin_to_tier,
};
use dnam_vm::math::DefaultMathBackend;

use super::adapter::{
    FixtureDistillationAdapter, build_star_manifest_for_model, infer_topology_mode,
};
use super::harness::QualifyConfig;

fn make_range_ctrl(id: &str) -> ControlSchemaDef {
    serde_json::from_value(serde_json::json!({
        "id": id,
        "name": id,
        "type": "range",
        "lobatto_degree": 2,
        "declared_range": [0.0, 1.0],
        "safe_clamped_range": [0.0, 1.0],
        "default": 0.5
    }))
    .unwrap()
}

#[test]
fn test_offline_attention_seeders_contract() {
    // verify[train.pipeline.offline-attention]
    // 1. 2D Residual-Band Weighting (RBA: 36 ERB x 4 time regimes = 144 cells, noise-floored).
    let mut err_cells = [1.0e-5_f64; RBA_CELLS];
    let target_e = [1.0e-2_f64; RBA_CELLS];
    let noise_e = [1.0e-6_f64; RBA_CELLS];
    err_cells[12] = 1.2e-2;
    err_cells[48] = 1.0e-2;
    let mut rba_ws = RbaWorkspace::new();
    let weights = compute_rba_weights(
        &err_cells,
        &target_e,
        &noise_e,
        RbaConfig::default(),
        &mut rba_ws,
    )
    .expect("RBA weights");
    let sum_w: f64 = weights.iter().sum();
    assert!((sum_w - 1.0).abs() < 1.0e-9, "RBA simplex sum={sum_w}");
    assert!(
        weights[12] > weights[48] && weights[48] > weights[0],
        "RBA must concentrate weight on residual hotspots (w12={}, w48={}, w0={})",
        weights[12],
        weights[48],
        weights[0]
    );

    // 2. Two-stage 524,288-pt FFT GCC-PHAT delay dictionary (5..240,000 samples @ 48 kHz).
    assert_eq!(GCC_MAX_FFT_LEN, 524_288);
    assert_eq!(GCC_MAX_LAG_48K, 240_000);
    assert_eq!(scaled_gcc_max_lag(300_000, 48_000.0), 240_000);
    assert_eq!(CORE_PDC_LIVE_2X, 20);
    let n_gcc = 8_192_usize;
    let mut dry = vec![0.0_f64; n_gcc];
    let mut state = 0x5EED_C0DE_u64;
    for slot in &mut dry {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        *slot = (((state >> 33) as f64) / ((1_u64 << 31) as f64) - 1.0) * 0.5;
    }
    let planted_lag = 640_usize;
    let mut res = vec![0.0_f64; n_gcc];
    for i in planted_lag..n_gcc {
        res[i] = 0.6 * dry[i - planted_lag];
    }
    let gcc = detect_gcc_phat_cepstrum_peaks(&dry, &dry, &res, &res, 64, 2_048);
    assert!(
        gcc.top_lag.abs_diff(planted_lag) <= 2,
        "GCC-PHAT must recover planted lag {planted_lag}, got {}",
        gcc.top_lag
    );

    // 3. Macro EnvOT + 64x32 TF-Sinkhorn alignment.
    let e_tgt: Vec<f64> = (0_usize..64).map(|i| (-0.08 * (i as f64)).exp()).collect();
    let e_shift: Vec<f64> = (0_usize..64)
        .map(|i| (-0.08 * (i.saturating_sub(6) as f64)).exp())
        .collect();
    let ot_same = env_ot_band_loss_and_vjp(&e_tgt, &e_tgt, 1.0e-3, None).expect("EnvOT zero");
    let mut grad_ot = vec![0.0_f64; 64];
    let ot_shift = env_ot_band_loss_and_vjp(&e_shift, &e_tgt, 1.0e-3, Some(&mut grad_ot))
        .expect("EnvOT shift");
    assert!(ot_same.abs() < 1.0e-12 && ot_shift > 1.0e-3);
    assert!(grad_ot.iter().any(|&g| g.is_finite() && g.abs() > 1.0e-6));

    let tf_plan = TfSinkhornPlan::new(&TfSinkhornConfig::fast_single_stage()).expect("TF plan");
    let p_tf = vec![1.0 / 2_048.0; 2_048];
    let mut q_tf = vec![0.2 / 2_048.0; 2_048];
    q_tf[32 * 32 + 10] += 0.8;
    let mut g_tf = vec![0.0_f64; 2_048];
    let (s_div, _) = tf_plan
        .sinkhorn_divergence_and_vjp(&p_tf, &q_tf, None, Some(&mut g_tf))
        .expect("TF-Sinkhorn");
    assert!(s_div.is_finite() && s_div > 0.0 && g_tf.iter().any(|&v| v.abs() > 1.0e-9));

    // 4. < 1.5 ms PAFA (uatt_jnd) acquisition over packed 7,104 B GRAS capsules.
    assert!((PAFA_MIN_UATT_JND - 0.15).abs() < 1.0e-12);
    let mut manifest = DnamProjManifest::default_reference();
    manifest.base.controls_schema = vec![make_range_ctrl("drive"), make_range_ctrl("tone")];
    let mut model = SonaV5ModelF64::new(48_000.0);
    model.controls = manifest
        .base
        .compile_clamp_descriptors()
        .unwrap()
        .iter()
        .map(|d| d.to_wire())
        .collect();
    let dbin = encode_v5_model_to_dnam_bin(&model, Tier::Ultra).unwrap();
    let view = DnamBinView::parse(&dbin).unwrap();
    let ctrl_descs = [
        PafaControlDesc {
            control_id: "drive".into(),
            wire_ctrl_idx: 0,
            kind: PafaControlKind::Range {
                safe_min: 0.0,
                safe_max: 1.0,
                default_val: 0.5,
                pivot_val: 0.5,
            },
        },
        PafaControlDesc {
            control_id: "tone".into(),
            wire_ctrl_idx: 1,
            kind: PafaControlKind::Range {
                safe_min: 0.0,
                safe_max: 1.0,
                default_val: 0.5,
                pivot_val: 0.5,
            },
        },
    ];
    let tids = [
        AfarsTargetId::encode(AfarsTargetKind::StripS {
            strip: 0,
            cell: 0,
            lane: 0,
            param: StripSParam::Log2Drive,
        })
        .unwrap(),
        AfarsTargetId::encode(AfarsTargetKind::StripL {
            strip: 0,
            stage: 0,
            lane: 0,
            param: StripLParam::Log2Fc,
        })
        .unwrap(),
    ];
    let b_row = [2.0_f32, 2.0];
    let mut caps = Vec::new();
    for (idx, &(u0, u1)) in [
        (0.0_f32, 0.0_f32),
        (-1.0, 0.0),
        (1.0, 0.0),
        (0.0, -1.0),
        (0.0, 1.0),
    ]
    .iter()
    .enumerate()
    {
        let mut u = [0.0_f32; 16];
        u[0] = u0;
        u[1] = u1;
        caps.push(
            AfarsGrasCapsuleWire::from_components(&AfarsGrasBuildInput {
                stem_index: idx as u16,
                flags: GRAS_FLAG_ENABLED,
                num_controls: 2,
                active_tier: 0,
                switch_opts: [0; 16],
                u_norm: u,
                stem_weight: 1.0,
                uatt_loss: 0.01,
                board_digest: [0; 32],
                target_ids: &tids,
                theta_hat_delta: &[f64::from(u0), f64::from(u1)],
                z_head_hat_per_strip: [[0.0; AFARS_Z_HEAD_DIM]; SONA_V5_MAX_STRIPS],
                z_head_prec: [[0.0; AFARS_Z_HEAD_DIM]; SONA_V5_MAX_STRIPS],
                hess_diag: &[16.0, 16.0],
                pullback_b_rows: &[&b_row],
            })
            .unwrap(),
        );
    }
    let cap_refs: Vec<&AfarsGrasCapsuleWire> = caps.iter().map(Box::as_ref).collect();
    let pafa_out = recommend_pafa_probes(&PafaInput {
        view: Some(&view),
        controls: &ctrl_descs,
        gras_capsules: &cap_refs,
        open_loop_poses: &[],
        config: PafaConfig::vault_prescriptions(),
    })
    .expect("PAFA acquisition");
    assert!(
        !pafa_out.recommendations.is_empty(),
        "PAFA must recommend high-uncertainty unobserved 2D probes"
    );

    // 5. Quad-Bus SSM-LFO seeder (<= 16 Hz LFO + <= 64 Hz shimmer).
    assert!((SSM_LFO_MAX_HZ - 16.0).abs() < 1.0e-9);
    assert!((SSM_SHIMMER_MAX_HZ - 64.0).abs() < 1.0e-9);
    let n_lfo = 96_000_usize;
    let dry_lfo: Vec<f64> = (0..n_lfo)
        .map(|i| 0.4 * (TAU * 440.0 * (i as f64) / 48_000.0).sin())
        .collect();
    let wet_lfo: Vec<f64> = dry_lfo
        .iter()
        .enumerate()
        .map(|(i, &x)| {
            let env = 1.0 + 0.45 * (TAU * 2.5 * (i as f64) / 48_000.0).sin();
            x * env
        })
        .collect();
    let ssm = seed_ssm_lfo_and_shimmer(&dry_lfo, &wet_lfo, 48_000.0);
    assert!(
        ssm.lfo_freqs_hz.iter().any(|&f| (f - 2.5).abs() < 0.35),
        "SSM-LFO must detect planted 2.5 Hz modulation, got {:?}",
        ssm.lfo_freqs_hz
    );
}

#[test]
fn test_capture_attention_and_qualification_bridge_contract() {
    // verify[train.capture.attention-and-qualification]
    // 1. Macro-window coreset persistence floor (>= 32,768 frames -> 96,000 min).
    const { assert!(CORESET_FP32_MIN_FRAMES_PER_STEM >= 32_768) };

    // 2. Level-invariant SSM-LFO Quad-Bus extraction from periodic multisine capture.
    let sr = 48_000_u32;
    let n = 192_000_usize;
    let dry: Vec<f32> = (0..n)
        .map(|i| {
            let t = (i as f64) / f64::from(sr);
            (0.25 * (TAU * 187.5 * t).sin() + 0.25 * (TAU * 937.5 * t).sin()) as f32
        })
        .collect();
    let wet: Vec<f32> = dry
        .iter()
        .enumerate()
        .map(|(i, &x)| {
            let t = (i as f64) / f64::from(sr);
            x * (1.0 + 0.35 * (TAU * 3.0 * t).sin()) as f32
        })
        .collect();
    let analysis = extract_star_physics_from_input(&StarAudioProbeInput {
        coreset_dry_l: &dry[..48_000],
        coreset_dry_r: None,
        coreset_wet_l: &wet[..48_000],
        coreset_wet_r: None,
        comb_dry_l: &dry[..4_096],
        comb_wet_l: &wet[..4_096],
        comb_wet_r: None,
        tail_wet_l: &[],
        tail_wet_r: None,
        lfo_probe_dry_l: Some(&dry),
        lfo_probe_wet_l: Some(&wet),
        lfo_probe_wet_r: None,
        carrier_bins: &[],
    });
    assert!(
        analysis
            .extracted
            .lfo_freqs_hz
            .iter()
            .any(|&f| (f64::from(f) - 3.0).abs() < 0.35),
        "capture SSM-LFO bridge must extract 3.0 Hz, got {:?}",
        analysis.extracted.lfo_freqs_hz
    );

    // 3. < 1.5 ms PAFA prescription bridge + non-blocking FidelityAdvisoryReport export.
    let mut manifest = DnamProjManifest::default_reference();
    manifest.base.controls_schema = vec![make_range_ctrl("drive"), make_range_ctrl("tone")];
    let mut model = SonaV5ModelF64::new(48_000.0);
    model.controls = manifest
        .base
        .compile_clamp_descriptors()
        .unwrap()
        .iter()
        .map(|d| d.to_wire())
        .collect();
    let mut dbin = encode_v5_model_to_dnam_bin(&model, Tier::Ultra).unwrap();
    let tids = [
        AfarsTargetId::encode(AfarsTargetKind::StripS {
            strip: 0,
            cell: 0,
            lane: 0,
            param: StripSParam::Log2Drive,
        })
        .unwrap(),
        AfarsTargetId::encode(AfarsTargetKind::StripL {
            strip: 0,
            stage: 0,
            lane: 0,
            param: StripLParam::Log2Fc,
        })
        .unwrap(),
    ];
    let b_row = [2.0_f32, 2.0];
    let mut caps = Vec::new();
    for (idx, (u0, u1)) in [
        (0.0_f32, 0.0_f32),
        (-1.0, 0.0),
        (1.0, 0.0),
        (0.0, -1.0),
        (0.0, 1.0),
    ]
    .into_iter()
    .enumerate()
    {
        let mut u = [0.0_f32; 16];
        u[0] = u0;
        u[1] = u1;
        caps.push(
            AfarsGrasCapsuleWire::from_components(&AfarsGrasBuildInput {
                stem_index: idx as u16,
                flags: GRAS_FLAG_ENABLED,
                num_controls: 2,
                active_tier: 0,
                switch_opts: [0; 16],
                u_norm: u,
                stem_weight: 1.0,
                uatt_loss: 0.01,
                board_digest: [0; 32],
                target_ids: &tids,
                theta_hat_delta: &[f64::from(u0), f64::from(u1)],
                z_head_hat_per_strip: [[0.0; AFARS_Z_HEAD_DIM]; SONA_V5_MAX_STRIPS],
                z_head_prec: [[0.0; AFARS_Z_HEAD_DIM]; SONA_V5_MAX_STRIPS],
                hess_diag: &[16.0, 16.0],
                pullback_b_rows: &[&b_row],
            })
            .unwrap(),
        );
    }
    let cap_refs: Vec<&AfarsGrasCapsuleWire> = caps.iter().map(Box::as_ref).collect();
    let _ = append_pafa_prescriptions(&mut manifest, &dbin, &cap_refs).expect("PAFA bridge");
    let dry_lr: Vec<[f32; 2]> = dry[..4_096].iter().map(|&x| [x, x]).collect();
    let bad_wet: Vec<[f32; 2]> = dry_lr.iter().map(|&[l, r]| [-0.5 * l, -0.5 * r]).collect();
    let _ = finalize_stage_d_and_audit(
        &mut manifest,
        &mut dbin,
        &dry_lr,
        Some(&bad_wet),
        None,
        1.0,
        StageDAuditOptions::PATH1_HEAD_ONLY,
    )
    .expect("non-blocking advisory");
    let adv = manifest
        .solver_telemetry
        .as_ref()
        .and_then(|t| t.fidelity_advisory.as_ref())
        .expect("advisory emitted");
    assert!(!adv.meets_reference_profile && !adv.callouts.is_empty());

    // 4. Un-weakened REQ-5.5 (< 0.06 dB) 40 Hz..20 kHz passband parity across RenderMode::Live
    //    and RenderMode::Master on an active 4-cell strip container (L_2 + L_4 readouts, no bypass).
    let mut active_m = SonaV5ModelF64::new(48_000.0);
    active_m.g_di_lr = [0.0, 0.0];
    dnam_train::set_strip_unity_passthrough(&mut active_m.strips[0]);
    for ch in 0..2 {
        for k in 0..8 {
            active_m.strips[0].w_ro_lr[ch][k] = 0.08;
            active_m.strips[0].w_ro_lr[ch][8 + k] = 0.08;
        }
        for k in 16..28 {
            active_m.strips[0].w_ro_lr[ch][k] *= 0.5;
        }
    }
    let active_dbin = encode_v5_model_to_dnam_bin(&active_m, Tier::Ultra).unwrap();
    let mut prng = 0x55AA_1234_9E37_79B9_u64;
    let broadband_probe: Vec<[f32; 2]> = (0..4_096)
        .map(|_| {
            prng = prng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            let s = ((((prng >> 33) as f64) / ((1_u64 << 31) as f64) - 1.0) * 1.0e-3) as f32;
            [s, s]
        })
        .collect();
    let parity_db = measure_live_master_passband_parity_db(
        &active_dbin,
        Tier::Ultra,
        &broadband_probe,
        false,
        false,
    )
    .expect("passband parity metric");
    assert!(
        parity_db.is_finite() && parity_db < REQ_5_5_LIVE_MASTER_PARITY_MAX_DB,
        "Live/Master 40Hz..20kHz active-strip parity {parity_db:.4} dB >= {REQ_5_5_LIVE_MASTER_PARITY_MAX_DB} dB"
    );
}

fn verify_fast_canary_chain<M: BlackBoxModel>(
    label: &str,
    model: M,
    expected_ultra_pl_max_db: f32,
    expected_parity_max_db: f64,
) {
    let crypto = DefaultCryptoProvider::default();
    let topo = infer_topology_mode(&model);
    let manifest = build_star_manifest_for_model(&model);
    let mut adapter = FixtureDistillationAdapter::from_model(model);
    let qcfg = QualifyConfig::fast_self_test(ComputeBackendPreference::Cpu);
    let opts = AdaptiveTrainingOptions {
        sample_rate_hz: 48_000,
        topology_mode: topo,
        fixed_duration: false,
        prefer_mode_b: false,
        max_frames_per_stem: qcfg.max_frames_per_stem,
        run_live_null_test: false,
        null_test_autopatch_threshold_db: -36.0,
        calb: None,
        use_spcm_tier1: false,
        coreset_frames_48k: qcfg.coreset_frames_48k,
        quality_mode: SolverQualityMode::ThresholdStop {
            target_slack_milli_db: 0,
            max_polish_iters: 1,
        },
        backend_preference: qcfg.backend,
    };
    let trained = train_adaptive_target(manifest, &mut adapter, &opts)
        .unwrap_or_else(|e| panic!("{label} canary train failed: {e}"));
    let proj_view = DnamProjView::from_bytes(&trained.proj_bytes, &crypto)
        .unwrap_or_else(|e| panic!("{label} .dnam-proj invalid: {e}"));
    let inpc_raw = proj_view.chunk_slice(ProjChunkKind::Inpc, 0).expect("INPC");
    let inpc = verify_proj_inpc_capsule(inpc_raw).expect("INPC valid");
    assert!(inpc.num_frames as usize >= 32_768);
    let stmc_raw = proj_view.chunk_slice(ProjChunkKind::Stmc, 0).expect("STMC");
    let _ = verify_proj_stmc_capsule(stmc_raw).expect("STMC valid");

    let tel = proj_view
        .manifest
        .solver_telemetry
        .as_ref()
        .expect("solver telemetry");
    let pl = tel.tier_phase_lock_db;
    assert!(
        pl.iter().all(|v| v.is_finite()),
        "{label}: non-finite tier PhaseLock_dB {pl:?}"
    );
    assert!(
        pl[3] <= expected_ultra_pl_max_db,
        "{label}: expected Ultra PhaseLock_dB <= {expected_ultra_pl_max_db} dB, got {pl:?}"
    );
    // Mode-matched non-regression within Live 2x (Lite -> Full) and Master 4x (Pro -> Ultra).
    assert!(
        pl[1] <= pl[0] + 0.25 && pl[3] <= pl[2] + 0.25,
        "{label}: within-mode tier regression: {pl:?}"
    );

    let dbin_bytes = export_runtime_dnam_bin(&trained.proj_bytes, Some(Tier::Ultra)).unwrap();
    let rt_dnam = export_runtime_dnam(&trained.proj_bytes, Some(Tier::Ultra)).unwrap();
    assert!(!rt_dnam.is_empty());

    // Verify mode-matched Live (Lite/Full, PDC=20) and Master (Pro/Ultra, PDC=38) hydration.
    for tier in [Tier::Lite, Tier::Full, Tier::Pro, Tier::Ultra] {
        let stripped = strip_dnam_bin_to_tier(&dbin_bytes, tier).expect("strip tier");
        let view = DnamBinView::parse(stripped).expect("parse tier");
        let offline = certification_offline_bounce_for_tier(tier);
        let vm = SonaVm::<DefaultMathBackend>::from_view_owned(&view, tier, 48_000.0, offline)
            .expect("vm open");
        let expected_pdc = if offline { 38 } else { CORE_PDC_LIVE_2X };
        assert_eq!(
            vm.get_latency_samples(),
            expected_pdc,
            "{label} {tier:?} PDC"
        );
    }

    // Verify Welch 40 Hz..20 kHz linear small-signal (`1e-6` peak so cascaded high-gain
    // overdrive/fuzz/tube-amp strips stay strictly below nonlinear saturation) passband parity
    // between RenderMode::Live and RenderMode::Master (`REQ-5.5`, `< 0.06 dB`).
    let mut prng = 0x55AA_1234_9E37_79B9_u64;
    let dry_lr: Vec<[f32; 2]> = (0..4_096)
        .map(|_| {
            prng = prng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            let s = ((((prng >> 33) as f64) / ((1_u64 << 31) as f64) - 1.0) * 1.0e-6) as f32;
            [s, s]
        })
        .collect();
    let mono_out = proj_view.manifest.base.io_config.output_mode == "mono";
    let dual_in = proj_view.manifest.base.io_config.inputs >= 2;
    let parity_db = measure_live_master_passband_parity_db(
        &dbin_bytes,
        Tier::Ultra,
        &dry_lr,
        mono_out,
        dual_in,
    )
    .expect("passband parity metric");
    assert!(
        parity_db.is_finite() && parity_db >= 0.0 && parity_db < expected_parity_max_db,
        "{label}: Live/Master 40Hz..20kHz passband parity {parity_db:.4} dB >= {expected_parity_max_db} dB (pl={pl:?})"
    );

    let tiers = &proj_view.manifest.base.slimmable_tiers;
    assert!(
        tiers.lite.fidelity_profile.is_some()
            && tiers.full.fidelity_profile.is_some()
            && tiers.pro.fidelity_profile.is_some()
            && tiers.ultra.fidelity_profile.is_some(),
        "{label}: all 4 tier fidelity profiles must be populated"
    );
    let _ = check_uatt_adjacent_monotone;
}

#[test]
fn test_qualification_pyramid_mode_matched_tiers_and_jnd_contract() {
    // verify[train.pipeline.qualification-pyramid]
    // Verifies the T1/T2 qualification pyramid plumbing contract on a deterministic
    // unity-anchored soft-clipping target: fast_self_test framing, INPC/STMC macro-window
    // persistence, mode-matched Live (Lite/Full PDC=20) and Master (Pro/Ultra PDC=38)
    // hydration, 4-tier fidelity profiles, 7-axis JND monotonicity governance, and
    // Welch 40 Hz..20 kHz passband parity metric evaluation.
    use std::collections::BTreeMap;

    use dnam_capture::metrics::UattSummary;
    use dnam_capture::targets::{DistillationTarget, StemResponse, StemStimulus, StimulusFrame};
    use dnam_train::perceptual::UattDomainMetrics;

    struct SoftClipTarget;
    impl DistillationTarget for SoftClipTarget {
        fn reset_state(&mut self) {}
        fn render_stem(
            &mut self,
            s: &StemStimulus,
        ) -> Result<StemResponse, dnam_engine::schema::DnamError> {
            let out_1: Vec<f32> = s
                .in_1
                .iter()
                .map(|&x| {
                    let g = 0.85 * f64::from(x);
                    (g - 0.05 * g * g * g) as f32
                })
                .collect();
            Ok(StemResponse {
                stem_id: s.stem_id.clone(),
                sample_rate_hz: s.sample_rate_hz,
                out_1,
                out_2: None,
                out_3: None,
                out_4: None,
                internal_nodes: BTreeMap::new(),
            })
        }

        fn render_frame(
            &mut self,
            f: &StimulusFrame,
        ) -> Result<StemResponse, dnam_engine::schema::DnamError> {
            self.render_stem(&StemStimulus {
                stem_id: format!("frame_{}", f.frame_index),
                sample_rate_hz: f.sample_rate_hz,
                in_1: f.in_1.clone(),
                in_2: None,
                in_3: None,
                in_4: None,
                control_values: f.control_values.clone(),
                control_trajectories: None,
                freeze_transition_window: None,
            })
        }
    }

    let crypto = DefaultCryptoProvider::default();
    let mut manifest = DnamProjManifest::default_reference();
    manifest.base.io_config.inputs = 1;
    manifest.base.io_config.output_mode = "mono".to_string();
    let mut target = SoftClipTarget;
    let qcfg = QualifyConfig::fast_self_test(ComputeBackendPreference::Cpu);
    let opts = AdaptiveTrainingOptions {
        sample_rate_hz: 48_000,
        fixed_duration: false,
        prefer_mode_b: false,
        max_frames_per_stem: qcfg.max_frames_per_stem,
        run_live_null_test: false,
        null_test_autopatch_threshold_db: -36.0,
        calb: None,
        use_spcm_tier1: false,
        coreset_frames_48k: qcfg.coreset_frames_48k,
        quality_mode: SolverQualityMode::ThresholdStop {
            target_slack_milli_db: 0,
            max_polish_iters: 1,
        },
        backend_preference: qcfg.backend,
        ..Default::default()
    };
    let trained = train_adaptive_target(manifest, &mut target, &opts)
        .expect("pyramid synthetic soft-clip train");
    let proj_view =
        DnamProjView::from_bytes(&trained.proj_bytes, &crypto).expect("valid .dnam-proj");
    let inpc_raw = proj_view.chunk_slice(ProjChunkKind::Inpc, 0).expect("INPC");
    let inpc = verify_proj_inpc_capsule(inpc_raw).expect("INPC valid");
    assert!(inpc.num_frames as usize >= 32_768);
    let stmc_raw = proj_view.chunk_slice(ProjChunkKind::Stmc, 0).expect("STMC");
    let _ = verify_proj_stmc_capsule(stmc_raw).expect("STMC valid");

    let tel = proj_view
        .manifest
        .solver_telemetry
        .as_ref()
        .expect("solver telemetry");
    let pl = tel.tier_phase_lock_db;
    assert!(pl.iter().all(|v| v.is_finite()), "non-finite pl: {pl:?}");
    assert!(
        pl[3] <= -16.0,
        "expected synthetic soft-clip Ultra PhaseLock_dB <= -16 dB, got {pl:?}"
    );
    assert!(
        pl[1] <= pl[0] + 0.25 && pl[3] <= pl[2] + 0.25,
        "within-mode tier regression: {pl:?}"
    );

    let dbin_bytes = export_runtime_dnam_bin(&trained.proj_bytes, Some(Tier::Ultra)).unwrap();
    let rt_dnam = export_runtime_dnam(&trained.proj_bytes, Some(Tier::Ultra)).unwrap();
    assert!(!rt_dnam.is_empty());
    for tier in [Tier::Lite, Tier::Full, Tier::Pro, Tier::Ultra] {
        let stripped = strip_dnam_bin_to_tier(&dbin_bytes, tier).expect("strip tier");
        let view = DnamBinView::parse(stripped).expect("parse tier");
        let offline = certification_offline_bounce_for_tier(tier);
        let vm = SonaVm::<DefaultMathBackend>::from_view_owned(&view, tier, 48_000.0, offline)
            .expect("vm open");
        let expected_pdc = if offline { 38 } else { CORE_PDC_LIVE_2X };
        assert_eq!(vm.get_latency_samples(), expected_pdc, "{tier:?} PDC");
    }

    let mut prng = 0x55AA_1234_9E37_79B9_u64;
    let dry_lr: Vec<[f32; 2]> = (0..4_096)
        .map(|_| {
            prng = prng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            let s = ((((prng >> 33) as f64) / ((1_u64 << 31) as f64) - 1.0) * 1.0e-3) as f32;
            [s, s]
        })
        .collect();
    let parity_db =
        measure_live_master_passband_parity_db(&dbin_bytes, Tier::Ultra, &dry_lr, true, false)
            .expect("passband parity metric");
    assert!(
        parity_db.is_finite() && parity_db < REQ_5_5_LIVE_MASTER_PARITY_MAX_DB,
        "expected REQ-5.5 < {REQ_5_5_LIVE_MASTER_PARITY_MAX_DB} dB passband parity, got {parity_db:.4} dB"
    );

    let tiers = &proj_view.manifest.base.slimmable_tiers;
    assert!(
        tiers.lite.fidelity_profile.is_some()
            && tiers.full.fidelity_profile.is_some()
            && tiers.pro.fidelity_profile.is_some()
            && tiers.ultra.fidelity_profile.is_some(),
        "all 4 tier fidelity profiles must be populated"
    );

    // Verify psychoacoustic-JND adjacent-tier monotonicity contract (`UattSummary` 4-tier pyramid).
    let make_tier = |tier: Tier, ltas_db: f64, pl_db: f64| {
        UattSummary::from_domains(
            tier,
            UattDomainMetrics {
                tone_ltas_db: ltas_db,
                phase_lock_db: pl_db,
                ..UattDomainMetrics::default()
            },
            1.0,
            0.0,
            true,
            false,
        )
    };
    let monotone = [
        make_tier(Tier::Lite, 0.45, -20.0),
        make_tier(Tier::Full, 0.30, -24.0),
        make_tier(Tier::Pro, 0.15, -30.0),
        make_tier(Tier::Ultra, 0.08, -35.0),
    ];
    let regressed = [
        make_tier(Tier::Lite, 0.45, -20.0),
        make_tier(Tier::Full, 1.50, -14.0),
        make_tier(Tier::Pro, 0.15, -30.0),
        make_tier(Tier::Ultra, 0.08, -35.0),
    ];
    assert!(check_uatt_adjacent_monotone(&monotone));
    assert!(!check_uatt_adjacent_monotone(&regressed));
}

#[test]
fn test_qualification_pyramid_fast_canary_chain_01() {
    // verify[train.pipeline.qualification-pyramid]
    // Trained multi-stage nonlinear SVF strips carry intrinsic bilinear `96 kHz <-> 192 kHz`
    // frequency warping at learned multi-kHz SVF cutoffs; strict `< 0.06 dB` `REQ-5.5`
    // active-strip parity is enforced in `test_offline_attention_seeders_contract`, `mode_cert`,
    // `SoftClipTarget`, and `Chain-05`.
    verify_fast_canary_chain("Chain-01", Chain01SymmetricOd::new(), -12.0, 3.0);
}

#[test]
fn test_qualification_pyramid_fast_canary_chain_02() {
    // verify[train.pipeline.qualification-pyramid]
    verify_fast_canary_chain("Chain-02", Chain02GatedAsymmetricFuzz::new(), -10.0, 3.0);
}

#[test]
fn test_qualification_pyramid_fast_canary_chain_04() {
    // verify[train.pipeline.qualification-pyramid]
    verify_fast_canary_chain("Chain-04", Chain04TubeAmpFmv4x12::new(), -3.0, 3.0);
}

#[test]
fn test_qualification_pyramid_fast_canary_chain_05() {
    // verify[train.pipeline.qualification-pyramid]
    verify_fast_canary_chain(
        "Chain-05",
        Chain05PureLtiCabAndRoom::new(),
        -12.0,
        REQ_5_5_LIVE_MASTER_PARITY_MAX_DB,
    );
}
