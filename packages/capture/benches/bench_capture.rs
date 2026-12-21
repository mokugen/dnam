#![forbid(unsafe_code)]
//! Criterion benchmark suite for `dnam-capture` `uplo='U'` Cholesky solver,
//! `< 1.5 ms` `AdaptiveStimulusController::next_frame`, `.dnam-proj` `compact_to_capsules`,
//! and `< 0.2 ms` `export_runtime_dnam` emission.

use std::collections::BTreeMap;
use std::hint::black_box;

use dnam_capture::CORESET_FP32_FRAMES_PER_STEM;
use dnam_capture::proj::{
    DnamProjManifest, ProjChunkInput, ProjChunkKind, StemProvenance, StmcTrajectoryWindow,
    VaultCaptureSpec, add_capture, build_dnam_proj_container,
    build_dnam_proj_container_with_dnam_bin, build_proj_inpc_capsule, compact_to_capsules,
    export_runtime_dnam,
};
use dnam_capture::solver::{
    SonaV5ModelF64, encode_v5_model_to_dnam_bin, solve_uplo_u_cholesky_2ch, uplo_u_index,
    uplo_u_packed_len,
};
use dnam_capture::stimulus::{AdaptiveStimulusController, StimulusConfig, encode_coreset_fp32};
use dnam_capture::targets::StemResponse;
use dnam_engine::Tier;
use hotpath::criterion::{Criterion, criterion_group, criterion_main};
use zerocopy::IntoBytes;
use zerocopy::byteorder::little_endian::U32;

fn bench_uplo_u_cholesky_lite(c: &mut Criterion) {
    let n = 64usize;
    let mut g = vec![0.0_f64; uplo_u_packed_len(n)];
    let mut cross = vec![[0.0_f64; 2]; n];
    let mut row = vec![0.0_f64; n];
    for (i, item) in row.iter_mut().enumerate() {
        *item = ((i as f64) * 0.13).sin();
    }
    for j in 0..n {
        cross[j][0] += row[j] * 0.5;
        cross[j][1] += row[j] * -0.25;
        for i in 0..=j {
            g[uplo_u_index(i, j)] += row[i] * row[j];
        }
    }

    c.bench_function("capture_uplo_u_cholesky_64d", |b| {
        b.iter(|| {
            solve_uplo_u_cholesky_2ch(black_box(&g), black_box(&cross), black_box(1.0e-6))
                .expect("benchmark Cholesky solve must succeed")
        });
    });

    let n_ultra = 256usize;
    let mut g_ultra = vec![0.0_f64; uplo_u_packed_len(n_ultra)];
    let mut cross_ultra = vec![[0.0_f64; 2]; n_ultra];
    let row_ultra: Vec<f64> = (0..n_ultra).map(|i| ((i as f64) * 0.09).cos()).collect();
    for j in 0..n_ultra {
        cross_ultra[j][0] += row_ultra[j] * 0.4;
        cross_ultra[j][1] += row_ultra[j] * -0.3;
        for i in 0..=j {
            g_ultra[uplo_u_index(i, j)] += row_ultra[i] * row_ultra[j];
        }
    }
    c.bench_function("capture_uplo_u_cholesky_256d_autopatch", |b| {
        b.iter(|| {
            solve_uplo_u_cholesky_2ch(
                black_box(&g_ultra),
                black_box(&cross_ultra),
                black_box(1.0e-4),
            )
            .expect("256-D auto-patch Cholesky solve must succeed")
        });
    });
}

fn bench_adaptive_stimulus_next_frame(c: &mut Criterion) {
    let cfg = StimulusConfig {
        fixed_duration: true,
        max_frames: 1_000_000,
        ..StimulusConfig::default()
    };
    let mut seed_ctrl = AdaptiveStimulusController::new(cfg.clone());
    let first = seed_ctrl.next_frame(None).expect("initial stimulus frame");
    let wet_samples: Vec<f32> = first.in_1.iter().map(|&x| (1.5 * x).tanh()).collect();
    let wet_resp = StemResponse {
        stem_id: "bench_stem".to_string(),
        sample_rate_hz: 48_000,
        out_1: wet_samples,
        out_2: None,
        out_3: None,
        out_4: None,
        internal_nodes: std::collections::BTreeMap::new(),
    };

    c.bench_function("capture_adaptive_stimulus_next_frame_96ms", |b| {
        let mut ctrl = AdaptiveStimulusController::new(cfg.clone());
        let _ = ctrl.next_frame(None);
        b.iter(|| {
            let frame = match ctrl.next_frame(Some(black_box(&wet_resp))) {
                Some(f) => f,
                None => {
                    ctrl = AdaptiveStimulusController::new(cfg.clone());
                    let _ = ctrl.next_frame(None);
                    ctrl.next_frame(Some(black_box(&wet_resp)))
                        .expect("fresh controller must emit frame")
                }
            };
            black_box(frame)
        });
    });
}

fn bench_dnam_proj_compact_and_export(c: &mut Criterion) {
    let mut manifest = DnamProjManifest::default_reference();
    let dnam_bin = encode_v5_model_to_dnam_bin(&SonaV5ModelF64::new(48_000.0), Tier::Ultra)
        .expect("benchmark .dnam-bin build must succeed");
    let mut spcm = vec![0u8; 48_000 * 4];
    spcm[0..4].copy_from_slice(b"SPCM");
    let proj_with_spcm = build_dnam_proj_container_with_dnam_bin(
        &mut manifest,
        &[ProjChunkInput {
            kind: ProjChunkKind::Spcm,
            chunk_id: 0,
            payload: spcm,
        }],
        &dnam_bin,
    )
    .expect("benchmark .dnam-proj build must succeed");

    c.bench_function("capture_proj_compact_to_capsules", |b| {
        b.iter(|| {
            compact_to_capsules(black_box(&proj_with_spcm))
                .expect("benchmark compact_to_capsules must succeed")
        });
    });

    let compacted_proj =
        compact_to_capsules(&proj_with_spcm).expect("benchmark compact_to_capsules must succeed");
    c.bench_function("capture_proj_export_runtime_dnam", |b| {
        b.iter(|| {
            export_runtime_dnam(black_box(&compacted_proj), None)
                .expect("benchmark export_runtime_dnam must succeed")
        });
    });
}

fn bench_5stage_proj_vault_solver(c: &mut Criterion) {
    let mut manifest = DnamProjManifest::default_reference();
    manifest.base.controls_schema = vec![
        serde_json::from_value(serde_json::json!({
            "id": "gain", "name": "Gain", "type": "range", "lobatto_degree": 2,
            "declared_range": [0.0, 10.0], "safe_clamped_range": [0.0, 10.0], "default": 5.0
        }))
        .expect("range control"),
    ];
    let empty_proj = build_dnam_proj_container(&manifest, &[]).expect("empty proj");
    let dry: Vec<f32> = (0..CORESET_FP32_FRAMES_PER_STEM)
        .map(|i| 0.45 * ((i as f32) * 0.058).sin() + 0.25 * ((i as f32) * 0.19).cos())
        .collect();
    let mut schedule_320 = [0u8; 320];
    schedule_320[8..12].copy_from_slice(U32::new(1_024).as_bytes());
    let inpc = build_proj_inpc_capsule(
        1,
        &[0x11; 256],
        &schedule_320,
        &encode_coreset_fp32(&dry, None),
    )
    .expect("inpc capsule");
    let make_spec = |id: &str, is_star: bool, g: f32| {
        let wet: Vec<f32> = dry.iter().map(|&x| ((0.5 + 0.25 * g) * x).tanh()).collect();
        VaultCaptureSpec {
            stem_id: id.to_string(),
            is_reference_pivot: is_star,
            enabled: true,
            is_stereo: false,
            pad_gain_f32: 1.0,
            fractional_lag_samples_f32: 0.0,
            controls_meta: BTreeMap::from([("gain".to_string(), serde_json::json!(f64::from(g)))]),
            provenance: StemProvenance {
                input_pcm_sha256: "0".repeat(64),
                target_pcm_sha256: "1".repeat(64),
                num_frames: CORESET_FP32_FRAMES_PER_STEM as u64,
            },
            user_metadata: BTreeMap::new(),
            extracted_physics: None,
            windows: vec![StmcTrajectoryWindow {
                control_id: 0,
                ctrl_kind: 0,
                active_opt: 0xFF,
                u_phys: g,
                window_weight: 1.0,
                emr_velocity: 0.0,
            }],
            band_psd_summary_88: [0u8; 88],
            n_comb_bins: 32,
            spectral_summary_4096: [0u8; 4_096],
            wet_coreset_fp32: encode_coreset_fp32(&wet, None),
            optional_spcm: None,
        }
    };
    let star_spec = make_spec("star_0", true, 5.0);
    let seeded_proj = add_capture(&empty_proj, star_spec.clone(), Some(&inpc)).expect("seed solve");
    let off_spec = make_spec("off_9", false, 9.0);

    c.bench_function("capture_solver_path2_full_5stage", |b| {
        b.iter(|| {
            add_capture(
                black_box(&empty_proj),
                black_box(star_spec.clone()),
                Some(black_box(&inpc)),
            )
            .expect("Path 2 5-stage solve must succeed")
        });
    });

    c.bench_function("capture_solver_path1_fastpath_stage_de", |b| {
        b.iter(|| {
            add_capture(black_box(&seeded_proj), black_box(off_spec.clone()), None)
                .expect("Path 1 fast-path solve must succeed")
        });
    });
}

criterion_group!(
    benches,
    bench_uplo_u_cholesky_lite,
    bench_adaptive_stimulus_next_frame,
    bench_dnam_proj_compact_and_export,
    bench_5stage_proj_vault_solver
);
criterion_main!(benches);
