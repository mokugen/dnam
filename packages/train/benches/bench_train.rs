#![forbid(unsafe_code)]
//! Criterion benchmark suite for `dnam-train` `Wide192Accum` 256-D tiled Gram contraction,
//! `uplo='U'` 2-channel Cholesky solve, and SONA v5.0 `SonaV5ModelF64` chunked-BPTT evaluation.

use std::hint::black_box;

use dnam_kernels::f32_to_fp16;
use dnam_train::{
    AfarsGrasBuildInput, AfarsGrasCapsuleWire, CoupledModalBiquadF64, ErbSpectrum2048,
    ErbVectorFitConfig, GRAS_FLAG_ENABLED, GRAS_MAX_CONTROLS, NUM_ERB_VF_BINS,
    STAT_SONA_V5_BLOCK_DIMS, SonaV5BasisMatrix, SonaV5EvalConfig, SonaV5ModelF64, SparseErTapF64,
    VarProConfig, build_afars_physical_bases_from_model, build_erb_frequency_grid,
    contract_256d_gram_tiled_wide192, eval_post_modal_and_refl_at_bins, eval_v5_model_chunked_bptt,
    eval_v5_model_forward, fit_acoustic_erb_vector_fit, project_afars_wire_bibo_in_place,
    solve_block_triangular_stat_1ch, solve_preweighted_varpro_uplo_u, solve_uplo_u_cholesky_2ch,
    uplo_u_index, uplo_u_packed_len,
};
use dnam_vm::Tier;
use dnam_vm::bin::{
    AFARS_Z_HEAD_DIM, AfarsSpline1DTermWire, AfarsTargetId, AfarsTargetKind, ControlBusAfarsV5Wire,
    OpTQuadParam, StripSParam,
};
use hotpath::criterion::{Criterion, Throughput, criterion_group, criterion_main};
use zerocopy::byteorder::little_endian::U16;

fn bench_wide192_and_cholesky(c: &mut Criterion) {
    let num_frames = 512_usize;
    let feats: Vec<[f32; 256]> = (0..num_frames)
        .map(|t| {
            core::array::from_fn(|d| {
                let phase = ((t * 17 + d * 13) as f32) * 0.031;
                0.5 * phase.sin() + 0.25 * (0.5 * phase).cos()
            })
        })
        .collect();
    let targets: Vec<[f64; 2]> = (0..num_frames)
        .map(|t| {
            let phase = (t as f64) * 0.047;
            [0.6 * phase.sin(), -0.4 * phase.cos()]
        })
        .collect();
    let weights = vec![1.0_f64; num_frames];

    let mut gram_group = c.benchmark_group("train_wide192");
    gram_group.throughput(Throughput::Elements(num_frames as u64));
    gram_group.bench_function("gram_256d_512f", |b| {
        b.iter(|| {
            contract_256d_gram_tiled_wide192(
                black_box(&feats),
                black_box(&targets),
                black_box(&weights),
                1,
            )
        });
    });
    gram_group.finish();

    let (gram, rhs) = contract_256d_gram_tiled_wide192(&feats, &targets, &weights, 1);
    c.bench_function("train_uplo_u_cholesky_256d", |b| {
        b.iter(|| {
            solve_uplo_u_cholesky_2ch(black_box(&gram), black_box(&rhs), black_box(1.0e-6))
                .expect("256-D Cholesky solve must succeed")
        });
    });
}

fn bench_sona_v5_forward_and_bptt(c: &mut Criterion) {
    let model = SonaV5ModelF64::new(48_000.0);
    let cfg = SonaV5EvalConfig::default();
    let frames = 256_usize;
    let input_l: Vec<f64> = (0..frames)
        .map(|n| 0.3 * ((n as f64) * 0.09).sin())
        .collect();
    let input_r: Vec<f64> = (0..frames)
        .map(|n| 0.25 * ((n as f64) * 0.07).cos())
        .collect();
    let grad_l = vec![0.1_f64; frames];
    let grad_r = vec![-0.1_f64; frames];

    let mut group = c.benchmark_group("train_sona_v5");
    group.throughput(Throughput::Elements(frames as u64));
    group.bench_function("forward_256f_ultra", |b| {
        b.iter(|| {
            eval_v5_model_forward(
                black_box(&model),
                black_box(&input_l),
                black_box(&input_r),
                black_box(&cfg),
            )
            .expect("v5 forward bench must succeed")
        });
    });
    group.bench_function("chunked_bptt_256f_ultra", |b| {
        b.iter(|| {
            eval_v5_model_chunked_bptt(
                black_box(&model),
                black_box(&input_l),
                black_box(&input_r),
                black_box(&grad_l),
                black_box(&grad_r),
                black_box(&cfg),
            )
            .expect("v5 chunked-BPTT bench must succeed")
        });
    });
    group.finish();
}

fn bench_erb_vector_fit_2048(c: &mut Criterion) {
    let sr = 48_000.0;
    let freqs = build_erb_frequency_grid(sr, NUM_ERB_VF_BINS);
    let biquads = [
        CoupledModalBiquadF64 {
            log2_fc_hz: 110.0_f64.log2(),
            k: 0.22,
            b_gamma: 1.0,
            w_lp_l: 0.28,
            w_lp_r: 0.25,
            w_bp_l: -0.18,
            w_bp_r: -0.19,
        },
        CoupledModalBiquadF64 {
            log2_fc_hz: 640.0_f64.log2(),
            k: 0.14,
            b_gamma: 1.0,
            w_lp_l: 0.19,
            w_lp_r: 0.17,
            w_bp_l: 0.21,
            w_bp_r: 0.22,
        },
        CoupledModalBiquadF64 {
            log2_fc_hz: 2_950.0_f64.log2(),
            k: 0.20,
            b_gamma: 1.0,
            w_lp_l: 0.17,
            w_lp_r: 0.15,
            w_bp_l: -0.22,
            w_bp_r: -0.23,
        },
    ];
    let refls = [SparseErTapF64 {
        delay_samples_48k: 18.5,
        gain_l: 0.18,
        gain_r: 0.15,
        damp_log2_fc_hz: 12.0,
    }];
    let (h_l, h_r) = eval_post_modal_and_refl_at_bins([1.0, 1.0], &biquads, &refls, &freqs, sr, sr);
    let spec = ErbSpectrum2048 {
        sample_rate_hz: sr,
        freqs_hz: freqs,
        h_l,
        h_r,
        weights: vec![1.0; NUM_ERB_VF_BINS],
        ir_l: Vec::new(),
        ir_r: Vec::new(),
    };
    let cfg = ErbVectorFitConfig {
        num_modal_biquads: 8,
        max_t_reflections: 0,
        ..ErbVectorFitConfig::default()
    };
    c.bench_function("erb_vector_fit_2048_cab", |b| {
        b.iter(|| {
            fit_acoustic_erb_vector_fit(black_box(&spec), black_box(&cfg))
                .expect("ERB VF bench must succeed")
        });
    });
}

fn bench_varpro_uplo_u_lite(c: &mut Criterion) {
    let n = 4_096_usize;
    let dim = 30_usize;
    let mut cols_l = vec![0.0_f64; dim * n];
    for col in 0..dim {
        for i in 0..n {
            cols_l[col * n + i] = (((i * (col + 3)) as f64) * 0.017).sin();
        }
    }
    let psi_w = SonaV5BasisMatrix {
        dim,
        num_frames: n,
        tier: dnam_vm::Tier::Lite,
        mono_4lane: false,
        pss_period_frames: None,
        cols_r: cols_l.clone(),
        cols_l,
    };
    let y_l: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.041).sin()).collect();
    let y_r: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.053).cos()).collect();
    let vp_cfg = VarProConfig::default();
    c.bench_function("varpro_uplo_u_30d_4096f", |b| {
        b.iter(|| {
            solve_preweighted_varpro_uplo_u(
                black_box(&psi_w),
                black_box(&y_l),
                black_box(&y_r),
                black_box(&vp_cfg),
                None,
                None,
            )
            .expect("VarPro uplo='U' bench must succeed")
        });
    });
}

fn bench_stat_block_triangular_226d(c: &mut Criterion) {
    let dim = 226_usize;
    let mut gram = vec![0.0_f64; uplo_u_packed_len(dim)];
    for col in 0..dim {
        for row in 0..=col {
            gram[uplo_u_index(row, col)] = if row == col {
                10.0 + (col as f64) * 0.05
            } else {
                0.02 * (((row * 7 + col * 13) as f64) * 0.1).cos()
            };
        }
    }
    let rhs: Vec<f64> = (0..dim).map(|i| ((i as f64) * 0.37).sin()).collect();
    c.bench_function("stat_block_triangular_226d", |b| {
        b.iter(|| {
            solve_block_triangular_stat_1ch(
                black_box(&gram),
                black_box(&rhs),
                black_box(&STAT_SONA_V5_BLOCK_DIMS),
                black_box(1.0e-6),
            )
            .expect("STAT block-triangular bench must succeed")
        });
    });
}

fn bench_afars_bibo_and_gras_capsule(c: &mut Criterion) {
    let model = SonaV5ModelF64::new(48_000.0);
    let bases = build_afars_physical_bases_from_model(&model);
    let mut wire = ControlBusAfarsV5Wire::active_empty();
    let tids = [
        AfarsTargetId::encode(AfarsTargetKind::OpTQuad {
            quad: 0,
            param: OpTQuadParam::GLoop,
        })
        .expect("encode GLoop"),
        AfarsTargetId::encode(AfarsTargetKind::StripS {
            strip: 0,
            cell: 0,
            lane: 0,
            param: StripSParam::Log2Drive,
        })
        .expect("encode Log2Drive"),
    ];
    wire.hdr.num_targets = tids.len() as u8;
    for (i, &tid) in tids.iter().enumerate() {
        wire.target_ids[i] = U16::new(tid.0);
    }
    wire.hdr.num_curves_1d = 1;
    wire.curves_1d[0] = ControlBusAfarsV5Wire::build_curve_1d_header(
        0,
        &[-1.0, 0.0, 1.0],
        1,
        &[1.0, 1.0],
        None,
        0,
        tids.len() as u8,
    )
    .expect("curve hdr");
    wire.hdr.num_terms_1d = tids.len() as u8;
    for i in 0..tids.len() {
        wire.terms_1d[i] = AfarsSpline1DTermWire {
            target_slot: i as u8,
            curve_idx: 0,
            flags: 0,
            reserved: 0,
            y_knots_fp16: [
                U16::new(f32_to_fp16(-0.5)),
                U16::new(0),
                U16::new(f32_to_fp16(0.5)),
                U16::new(0),
                U16::new(0),
            ],
            s_knots_fp16: [U16::new(0); 5],
        };
    }
    wire.recompute_tier_target_ends().expect("tier ends");

    let mut work = wire;
    c.bench_function("afars_bibo_bernstein_project", |b| {
        b.iter(|| {
            work.terms_1d[0].y_knots_fp16[2] = U16::new(f32_to_fp16(1.5));
            let rep = project_afars_wire_bibo_in_place(
                black_box(&mut work),
                black_box(&[]),
                Tier::Ultra,
                5.0,
                Some(black_box(&bases)),
            )
            .expect("AFARS BIBO bench must succeed");
            black_box(rep.min_scale)
        });
    });

    let b_row = [0.5_f32, -0.25_f32];
    let rec = AfarsGrasCapsuleWire::from_components(&AfarsGrasBuildInput {
        stem_index: 0,
        flags: GRAS_FLAG_ENABLED,
        num_controls: 1,
        active_tier: 3,
        switch_opts: [0; GRAS_MAX_CONTROLS],
        u_norm: [0.0; GRAS_MAX_CONTROLS],
        stem_weight: 1.0,
        uatt_loss: 0.01,
        board_digest: [0x5A; 32],
        target_ids: &tids,
        theta_hat_delta: &[0.25, -0.5],
        z_head_hat_per_strip: [[0.0; AFARS_Z_HEAD_DIM]; 8],
        z_head_prec: [[1.0; AFARS_Z_HEAD_DIM]; 8],
        hess_diag: &[2.0, 3.0],
        pullback_b_rows: &[&b_row],
    })
    .expect("AFARS GRAS capsule");
    let raw = rec.to_bytes();
    c.bench_function("afars_gras_7104b_parse_and_validate", |b| {
        b.iter(|| {
            let parsed = AfarsGrasCapsuleWire::parse_and_validate(black_box(&raw))
                .expect("GRAS parse must succeed");
            black_box(parsed.pullback_quadratic_energy(black_box(&[0.1, -0.2])))
        });
    });
}

criterion_group!(
    benches,
    bench_wide192_and_cholesky,
    bench_sona_v5_forward_and_bptt,
    bench_erb_vector_fit_2048,
    bench_varpro_uplo_u_lite,
    bench_stat_block_triangular_226d,
    bench_afars_bibo_and_gras_capsule
);
criterion_main!(benches);
