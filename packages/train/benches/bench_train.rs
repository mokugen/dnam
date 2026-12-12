#![forbid(unsafe_code)]
//! Criterion benchmark suite for `dnam-train` `Wide192Accum` 256-D tiled Gram contraction and
//! `uplo='U'` 2-channel Cholesky solve.

use std::hint::black_box;

use dnam_train::{contract_256d_gram_tiled_wide192, solve_uplo_u_cholesky_2ch};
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

criterion_group!(benches, bench_wide192_and_cholesky);
criterion_main!(benches);
