#![forbid(unsafe_code)]
//! Criterion benchmark suite for `dnam-train` `Wide192Accum` 256-D tiled Gram contraction,
//! `uplo='U'` 2-channel Cholesky solve, and `CpuRunner` SONA v4.0 wave-batched core cascade
//! and reverse BPTT adjoint execution.

use std::hint::black_box;

use dnam_kernels::{
    CoreQuadV4ParamsStereo4, GpuVec4, KernelVec4, SOFT_RECT_EPS, SONA_V4_CORE_QUAD_BLOCK_AND_LOCAL,
    SONA_V4_INTERBLOCK_TILES, SONA_V4_TILE_COUNTS, SonaParaLruDuhemCoeffs4, SonaToneFolded3,
    SonaToneFoldedBlock0, SonaToneWeights4, TINY_CROSSING_EPS, TptSvfCoeffs4,
    prewarp_tan_pi_f_over_fs_f32,
};
use dnam_train::{
    CpuRunner, WaveCoreAdjointInput, WaveCoreCascadeInput,
    abi::{
        CORE_INPUT_VEC4_STRIDE, FEATURE_VEC4_STRIDE, QUAD_PARAMS_VEC4_STRIDE, TILE_DESC_VEC4_STRIDE,
    },
    contract_256d_gram_tiled_wide192, pack_core_quad_params, pack_tile_descriptor,
    solve_uplo_u_cholesky_2ch,
};
use hotpath::criterion::{Criterion, Throughput, criterion_group, criterion_main};

fn build_bench_quad_params(block_idx: usize) -> [[f32; 4]; QUAD_PARAMS_VEC4_STRIDE] {
    let g = GpuVec4::from_array([
        prewarp_tan_pi_f_over_fs_f32(0.05),
        prewarp_tan_pi_f_over_fs_f32(0.11),
        prewarp_tan_pi_f_over_fs_f32(0.18),
        prewarp_tan_pi_f_over_fs_f32(0.26),
    ]);
    let k = GpuVec4::from_array([0.45, 0.75, 1.05, 1.35]);
    let w = SonaToneWeights4 {
        lp: GpuVec4::from_array([0.45, 0.25, -0.15, 0.12]),
        bp: GpuVec4::from_array([0.22, 0.36, 0.24, -0.18]),
        hp: GpuVec4::from_array([-0.14, 0.18, 0.32, 0.28]),
        ap: GpuVec4::from_array([0.09, -0.07, 0.14, -0.06]),
        dir: GpuVec4::from_array([0.21, 0.12, -0.05, 0.19]),
    };
    let tone = if block_idx == 0 {
        SonaToneFoldedBlock0::from_weights(&w)
    } else {
        SonaToneFoldedBlock0::from_folded3(&SonaToneFolded3::from_weights(&w, k))
    };
    let k_nl = if block_idx == 0 {
        [0.35, 0.15, 0.85, 0.50]
    } else {
        [0.0; 4]
    };
    pack_core_quad_params(&CoreQuadV4ParamsStereo4 {
        svf: TptSvfCoeffs4::from_gk(g, k),
        tone,
        lru: SonaParaLruDuhemCoeffs4::from_clamped(
            GpuVec4::from_array([0.94, 0.88, 0.80, 0.72]),
            GpuVec4::from_array([0.28, 0.42, 0.58, 0.74]),
            GpuVec4::from_array([0.18, 0.35, 0.55, 0.78]),
            GpuVec4::from_array([0.14, 0.26, 0.42, 0.60]),
            GpuVec4::from_array([0.20, 0.38, 0.52, 0.68]),
            GpuVec4::from_array([0.08, 0.22, 0.38, 0.56]),
        ),
        two_svf_g: g.add(g),
        svf_k_nl: GpuVec4::from_array(k_nl),
        rect_sign: GpuVec4::from_array([1.0, -1.0, 1.0, -1.0]),
        g0: GpuVec4::from_array([0.85, 1.10, 0.90, 1.25]),
        g_inf: GpuVec4::from_array([1.35, 0.82, 1.20, 0.92]),
        d_pre: GpuVec4::from_array([0.45, 0.75, 0.30, 0.55]),
        se_w_sq: GpuVec4::from_array([0.55, 0.30, 0.45, 0.25]),
        se_d_bus: GpuVec4::from_array([0.40, 0.25, 0.50, 0.35]),
        adaa_drive: GpuVec4::from_array([1.6, 2.2, 1.9, 1.4]),
        lru_bias_drive: GpuVec4::from_array([0.18, -0.24, 0.28, -0.15]),
        lin_mix: GpuVec4::from_array([0.08, 0.15, 0.0, 0.12]),
        wavefolder_mix: GpuVec4::from_array([0.15, 0.40, 0.65, 0.85]),
        glu_mix: GpuVec4::from_array([0.55, -0.45, 0.65, -0.35]),
        out_gain: GpuVec4::from_array([0.95, 1.05, -0.90, 0.85]),
    })
}

fn build_bench_wave_descriptors(active_tiles: usize, gain: f32) -> Vec<[f32; 4]> {
    let mut out = Vec::with_capacity(active_tiles * TILE_DESC_VEC4_STRIDE);
    for (tile_idx, &(src_q, dst_q)) in SONA_V4_INTERBLOCK_TILES[..active_tiles].iter().enumerate() {
        let s_blk = SONA_V4_CORE_QUAD_BLOCK_AND_LOCAL[src_q].0 as u32;
        let d_blk = SONA_V4_CORE_QUAD_BLOCK_AND_LOCAL[dst_q].0 as u32;
        let mut wo = [[0.0_f32; 4]; 4];
        let mut we = [[0.0_f32; 4]; 4];
        let mut wl = [[0.0_f32; 4]; 4];
        for s in 0..4 {
            for d in 0..4 {
                let p = ((tile_idx * 16 + s * 4 + d) as f32) * 0.37;
                wo[s][d] = gain * p.sin();
                we[s][d] = 0.8 * gain * p.cos();
                wl[s][d] = 0.6 * gain * (0.7 * p).sin();
            }
        }
        out.extend_from_slice(&pack_tile_descriptor(
            src_q as u32,
            dst_q as u32,
            s_blk,
            d_blk,
            &wo,
            &we,
            &wl,
        ));
    }
    out
}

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

fn bench_cpu_wave_core(c: &mut Criterion) {
    let cpu = CpuRunner::detect();
    let num_quads = 4_usize;
    let active_tiles = SONA_V4_TILE_COUNTS[0];
    let num_frames = 256_usize;

    let mut quad_params = Vec::with_capacity(num_quads * QUAD_PARAMS_VEC4_STRIDE);
    for q in 0..num_quads {
        let blk = SONA_V4_CORE_QUAD_BLOCK_AND_LOCAL[q].0;
        quad_params.extend_from_slice(&build_bench_quad_params(blk));
    }
    let tile_desc = build_bench_wave_descriptors(active_tiles, 0.04);
    let base_core_inputs: Vec<[f32; 4]> = (0..num_quads * num_frames * CORE_INPUT_VEC4_STRIDE)
        .map(|i| {
            let ph = (i as f32) * 0.053;
            [
                0.35 * ph.sin(),
                0.28 * (1.3 * ph).cos(),
                0.21 * (0.7 * ph).sin(),
                -0.16 * (1.1 * ph).cos(),
            ]
        })
        .collect();

    let cascade_in = WaveCoreCascadeInput {
        num_frames,
        num_quads,
        num_stems: 1,
        active_tiles,
        write_checkpoints: true,
        fixed_point_scan: false,
        soft_rect_eps: SOFT_RECT_EPS,
        tiny_crossing_eps: TINY_CROSSING_EPS,
        base_core_inputs: &base_core_inputs,
        quad_params: &quad_params,
        tile_descriptors: &tile_desc,
        has_prev: false,
        has_next: false,
        front_svf_params: None,
        front_seed_ckpt: None,
        wave_seed_ckpt: None,
    };

    let mut wave_group = c.benchmark_group("train_cpu_wave_lite_256f");
    wave_group.throughput(Throughput::Elements(num_frames as u64));
    wave_group.bench_function("cascade", |b| {
        b.iter(|| {
            cpu.run_wave_core_cascade(black_box(&cascade_in))
                .expect("CPU wave cascade must succeed")
        });
    });

    let fwd = cpu
        .run_wave_core_cascade(&cascade_in)
        .expect("seed wave cascade must succeed");
    let d_loss = vec![[0.12_f32, -0.08, 0.15, -0.10]; num_quads * num_frames * FEATURE_VEC4_STRIDE];
    let adjoint_in = WaveCoreAdjointInput {
        num_frames,
        num_quads,
        num_stems: 1,
        active_tiles,
        soft_rect_eps: SOFT_RECT_EPS,
        tiny_crossing_eps: TINY_CROSSING_EPS,
        core_inputs: &fwd.core_inputs,
        quad_params: &quad_params,
        tile_checkpoints: &fwd.tile_checkpoints,
        d_loss_d_features: &d_loss,
        feature_outputs: &fwd.feature_outputs,
        tile_descriptors: &tile_desc,
        has_prev: false,
        has_next: false,
        deferred_tile_partials: false,
        collect_cb: false,
        front_svf_params: None,
        front_svf_inputs: None,
        front_svf_checkpoints: None,
        front_svf_outputs: None,
        front_exit_adj: None,
        wave_exit_adj: None,
    };

    wave_group.bench_function("adjoint", |b| {
        b.iter(|| {
            cpu.run_wave_core_adjoint(black_box(&adjoint_in))
                .expect("CPU wave adjoint must succeed")
        });
    });
    wave_group.finish();
}

criterion_group!(benches, bench_wide192_and_cholesky, bench_cpu_wave_core);
criterion_main!(benches);
