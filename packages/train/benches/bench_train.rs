#![forbid(unsafe_code)]
//! Criterion benchmark suite for `dnam-train` `Wide192Accum` 256-D tiled Gram contraction,
//! `uplo='U'` 2-channel Cholesky solve, and SONA v5.0 `SonaV5ModelF64` chunked-BPTT evaluation.

use std::hint::black_box;

use dnam_train::{
    SonaV5EvalConfig, SonaV5ModelF64, contract_256d_gram_tiled_wide192, eval_v5_model_chunked_bptt,
    eval_v5_model_forward, solve_uplo_u_cholesky_2ch,
};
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

criterion_group!(
    benches,
    bench_wide192_and_cholesky,
    bench_sona_v5_forward_and_bptt
);
criterion_main!(benches);
