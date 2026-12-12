#![forbid(unsafe_code)]
//! Criterion benchmark suite for `dnam-train` `Wide192Accum` 256-D tiled Gram contraction,
//! `uplo='U'` 2-channel Cholesky solve, and SONA v5.0 `SonaV5ModelF64` chunked-BPTT evaluation.

use std::hint::black_box;

use dnam_train::{
    ErbSpectrum2048, ErbVectorFitConfig, GRAS_FLAG_ENABLED, GRAS_UPLO_U_81_LEN,
    GraBiboProjectionBounds, GraParamsF64, GrasResolveConfig, GrasVaultSummaryWire,
    LModalBiquadF64, NUM_ERB_VF_BINS, STAT_SONA_V5_BLOCK_DIMS, SonaV5BasisMatrix, SonaV5EvalConfig,
    SonaV5ModelF64, VarProConfig, build_erb_frequency_grid, contract_256d_gram_tiled_wide192,
    eval_acoustic_transfer_at_bins, eval_v5_model_chunked_bptt, eval_v5_model_forward,
    fit_acoustic_erb_vector_fit, project_gra_weights_bibo_hull_81,
    resolve_gra_from_vault_gras_zero_wav, solve_block_triangular_stat_1ch,
    solve_preweighted_varpro_uplo_u, solve_uplo_u_cholesky_2ch, uplo_u_index, uplo_u_packed_len,
};
use dnam_vm::control::gra::{GRA_MAX_XI, GRA_OUT_DELTA_DIM, GraTierProfile, GraWeights};
use hotpath::criterion::{Criterion, Throughput, criterion_group, criterion_main};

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
        LModalBiquadF64 {
            log2_fc_hz: 110.0_f64.log2(),
            k: 0.22,
            b_gamma: 1.0,
            w_lp_l: 0.28,
            w_lp_r: 0.25,
            w_bp_l: -0.18,
            w_bp_r: -0.19,
            ..LModalBiquadF64::default()
        },
        LModalBiquadF64 {
            log2_fc_hz: 640.0_f64.log2(),
            k: 0.14,
            b_gamma: 1.0,
            w_lp_l: 0.19,
            w_lp_r: 0.17,
            w_bp_l: 0.21,
            w_bp_r: 0.22,
            ..LModalBiquadF64::default()
        },
        LModalBiquadF64 {
            log2_fc_hz: 2_950.0_f64.log2(),
            k: 0.20,
            b_gamma: 1.0,
            w_lp_l: 0.17,
            w_lp_r: 0.15,
            w_bp_l: -0.22,
            w_bp_r: -0.23,
            ..LModalBiquadF64::default()
        },
    ];
    let t_dense: Vec<f64> = (0..16)
        .map(|k| 0.12 * (-0.28 * (k as f64)).exp() * ((k as f64) * 0.9 + 0.4).cos())
        .collect();
    let (h_l, h_r) = eval_acoustic_transfer_at_bins(&t_dense, &t_dense, &biquads, &[], &freqs, sr);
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
        num_l_modal: 16,
        num_t_dense: 64,
        max_sparse_er: 0,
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
    let dim = 26_usize;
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
        cols_r: cols_l.clone(),
        cols_l,
    };
    let y_l: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.041).sin()).collect();
    let y_r: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.053).cos()).collect();
    let vp_cfg = VarProConfig::default();
    c.bench_function("varpro_uplo_u_26d_4096f", |b| {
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

fn bench_stat_block_triangular_194d(c: &mut Criterion) {
    let dim = 194_usize;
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
    c.bench_function("stat_block_triangular_194d", |b| {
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

fn bench_gra_bibo_and_gras_zero_wav(c: &mut Criterion) {
    let model = SonaV5ModelF64::new(48_000.0);
    let bounds = GraBiboProjectionBounds::from_v5_model(&model);
    let mut wild = GraWeights::<16, 16, 16, 8>::zeros(GraTierProfile::Ultra);
    wild.active = true;
    wild.xi_dim = 48;
    wild.has_rat_direct = true;
    for r in 0..GRA_OUT_DELTA_DIM {
        for m in 0..16 {
            wild.v_proto[m][r] = 2.0 * (((r + m) as f32) * 0.31).sin();
            wild.w_rat_direct[r][m] = 1.5 * (((r * 3 + m) as f32) * 0.27).cos();
        }
    }
    let mut work = wild;
    let mut row_cursor = 0_usize;
    c.bench_function("gra_bibo_hull_81_row", |b| {
        b.iter(|| {
            work.v_proto[1][row_cursor % GRA_OUT_DELTA_DIM] = 3.5;
            row_cursor = row_cursor.wrapping_add(1);
            let rep =
                project_gra_weights_bibo_hull_81(black_box(&mut work), black_box(&bounds), None);
            black_box(rep.min_row_scale)
        });
    });

    let init_wire = GraParamsF64::identity_conditioned(12)
        .to_wire()
        .expect("init wire");
    let mut owned = Vec::with_capacity(16);
    for s in 0..16_u16 {
        let mut xi = [0.0_f64; GRA_MAX_XI];
        for (k, v) in xi.iter_mut().take(12).enumerate() {
            *v = (((s as usize * 7 + k * 3) as f64) * 0.29).sin();
        }
        let mut y_ref = [0.0_f64; GRA_OUT_DELTA_DIM];
        let mut grad = [0.0_f64; GRA_OUT_DELTA_DIM];
        let mut hess = [0.0_f64; GRAS_UPLO_U_81_LEN];
        for r in 0..GRA_OUT_DELTA_DIM {
            y_ref[r] = 0.05 * (((r + s as usize) as f64) * 0.17).cos();
            grad[r] = 0.25 * (((r * 3 + s as usize) as f64) * 0.23).sin();
            hess[uplo_u_index(r, r)] = 1.0 + 0.02 * (r as f64);
        }
        let rec = GrasVaultSummaryWire::from_components(
            s,
            GRAS_FLAG_ENABLED,
            12,
            1.0,
            1.25,
            [0x5A; 32],
            &xi,
            &y_ref,
            &grad,
            &hess,
            3,
        )
        .expect("GRAS summary");
        owned.push(rec);
    }
    let refs: Vec<&GrasVaultSummaryWire> = owned.iter().map(|s| s.as_ref()).collect();
    let weights = [1.0_f64; 16];
    let resolve_cfg = GrasResolveConfig::default();
    c.bench_function("gras_zero_wav_16stem_resolve", |b| {
        b.iter(|| {
            resolve_gra_from_vault_gras_zero_wav(
                black_box(&init_wire),
                black_box(&refs),
                black_box(Some(&weights)),
                black_box(&bounds),
                None,
                black_box(&resolve_cfg),
            )
            .expect("zero-WAV GRAS resolve bench must succeed")
        });
    });
}

criterion_group!(
    benches,
    bench_wide192_and_cholesky,
    bench_sona_v5_forward_and_bptt,
    bench_erb_vector_fit_2048,
    bench_varpro_uplo_u_lite,
    bench_stat_block_triangular_194d,
    bench_gra_bibo_and_gras_zero_wav
);
criterion_main!(benches);
