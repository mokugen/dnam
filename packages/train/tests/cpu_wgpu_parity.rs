#![forbid(unsafe_code)]
//! Integration suite verifying bit-exact and fixed-precision CPU <-> `wgpu` hardware parity
//! across both `ShaderVariant::Portable` and `ShaderVariant::Subgroups`, startup probes,
//! `0-ULP` Ozaki Gram/RHS + `target_channels == 0` guard, `inner_opt_step`, and
//! `TrainRunner::auto_detect()` (`verify[train.pipeline.webgpu-scans-and-ozaki]`,
//! `verify[train.pipeline.isomorphism-parity]`).

mod cpu_wgpu_parity {
    #[cfg(feature = "gpu-wgpu")]
    pub(crate) mod inner_opt;
    #[cfg(feature = "gpu-wgpu")]
    pub(crate) mod manifold_7atom;
    #[cfg(feature = "gpu-wgpu")]
    pub(crate) mod strip_v5;
    #[cfg(feature = "gpu-wgpu")]
    pub(crate) mod support;
}

#[cfg(feature = "gpu-wgpu")]
mod gpu_parity {
    use dnam_kernels::{accum_ozaki_chunk_i32, pow2_ceil_fp32, reconstruct_ozaki_dot_f64};
    use dnam_train::{
        CpuRunner, InnerOptInput, OzakiGramInput, WgpuRunner,
        abi::{
            INNER_OPT_MODE_LSSBROYDEN, InnerOptUniforms, OZAKI_PAIR_TILE_ROWS_DEFAULT,
            OZAKI_SPLIT64_WORDS_PER_PAIR, OZAKI_WORDS_PER_PAIR, OzakiGramUniforms,
        },
        uplo_u_index, uplo_u_packed_len,
    };
    use proptest::prelude::*;

    use super::cpu_wgpu_parity::manifold_7atom::verify_unlocked_7atom_manifold_cpu_gpu_parity;
    use super::cpu_wgpu_parity::strip_v5::{
        verify_readout_and_ultra_ozaki_parity, verify_strip_ds_cpu_gpu_parity,
        verify_strip_lm_cpu_gpu_parity,
    };
    use super::cpu_wgpu_parity::support::{
        acquire_variants, verify_auto_detect_and_wgpu_validation_guards,
    };

    #[test]
    fn test_wgpu_startup_probe_ozaki_and_opt_parity() {
        // verify[train.pipeline.webgpu-scans-and-ozaki]
        // verify[train.pipeline.isomorphism-parity]
        let runners = acquire_variants();
        if runners.is_empty() {
            return;
        }
        let cpu = CpuRunner::detect();

        for (variant, gpu) in &runners {
            let label = variant.label();
            assert!(
                gpu.context().max_workgroup_storage_bytes() >= 16_384,
                "{label} SRAM limit too small"
            );
            assert!(
                gpu.context().startup_probe_elapsed().as_millis() < 2_500,
                "{label} startup probe unusually slow: {:?}",
                gpu.context().startup_probe_elapsed()
            );

            // 1. 0-ULP Ozaki Gram + RHS + target_channels == 0 guard
            let num_frames = 1_500_usize;
            let dim = 4_usize;
            let tc = 2_usize;
            let mut features = vec![0.0_f32; dim * num_frames];
            let mut targets = vec![0.0_f32; tc * num_frames];
            let mut scales = vec![[0.0_f32; 2]; dim + tc];
            for c in 0..dim {
                let mut m = 0.0_f32;
                for t in 0..num_frames {
                    let v = ((t as f32) * 0.037 * ((c + 1) as f32)).sin() * (1.2 + c as f32);
                    features[c * num_frames + t] = v;
                    m = m.max(v.abs());
                }
                let (s, is) = pow2_ceil_fp32(m);
                scales[c] = [s, is];
            }
            for ch in 0..tc {
                let mut m = 0.0_f32;
                for t in 0..num_frames {
                    let v = ((t as f32) * 0.071 + (ch as f32)).cos() * 2.1;
                    targets[ch * num_frames + t] = v;
                    m = m.max(v.abs());
                }
                scales[dim + ch] = [m, 0.0];
            }
            let oz_in = OzakiGramInput {
                uniforms: OzakiGramUniforms {
                    num_frames: num_frames as u32,
                    feature_dim: dim as u32,
                    target_channels: tc as u32,
                    chunk_len: 1024,
                    num_chunks: 2,
                    pair_tile_rows: OZAKI_PAIR_TILE_ROWS_DEFAULT,
                    reduce_pass: 0,
                    _pad: 0,
                },
                features: &features,
                targets: &targets,
                col_scales: &scales,
                seed_buckets: None,
            };
            let oz_cpu = cpu.ozaki_gram_rhs_i32(&oz_in).unwrap();
            let oz_gpu = gpu.ozaki_gram_rhs_i32(&oz_in).unwrap();
            assert_eq!(
                oz_gpu.ozaki_buckets, oz_cpu.ozaki_buckets,
                "Ozaki 0-ULP ({label})"
            );
            let (g_c, r_c) = cpu
                .reconstruct_ozaki_gram_rhs_f64(&oz_cpu, dim, tc, &scales)
                .unwrap();
            let (g_g, r_g) = gpu
                .reconstruct_ozaki_gram_rhs_f64(&oz_gpu, dim, tc, &scales)
                .unwrap();
            assert_eq!(g_c, g_g);
            assert_eq!(r_c, r_g);

            // target_channels == 0 sentinel guard
            let sentinel = 0x5A5A_5A5A_i32;
            let gp = uplo_u_packed_len(3);
            let tail_base = gp * OZAKI_SPLIT64_WORDS_PER_PAIR;
            let seed = vec![sentinel; tail_base + (gp + 2) * OZAKI_WORDS_PER_PAIR];
            let z_in = OzakiGramInput {
                uniforms: OzakiGramUniforms {
                    num_frames: 128,
                    feature_dim: 3,
                    target_channels: 0,
                    chunk_len: 1024,
                    num_chunks: 1,
                    pair_tile_rows: OZAKI_PAIR_TILE_ROWS_DEFAULT,
                    reduce_pass: 0,
                    _pad: 0,
                },
                features: &features[..3 * 128],
                targets: &[],
                col_scales: &scales[..3],
                seed_buckets: Some(&seed),
            };
            let z_cpu = cpu.ozaki_gram_rhs_i32(&z_in).unwrap();
            let z_gpu = gpu.ozaki_gram_rhs_i32(&z_in).unwrap();
            assert_eq!(z_gpu.ozaki_buckets, z_cpu.ozaki_buckets);
            assert_eq!(
                &z_gpu.ozaki_buckets[tail_base + gp * OZAKI_WORDS_PER_PAIR..],
                &vec![sentinel; 2 * OZAKI_WORDS_PER_PAIR]
            );

            // 2. inner_opt_step parity
            let mut th_c = vec![1.5_f32; 32];
            let mut th_g = th_c.clone();
            let grad = vec![0.4_f32; 32];
            let bnd = vec![[-1.0_f32, 1.0, 1.0, 0.0]; 32];
            let sy = vec![[0.0_f32; 4]; 5 * 32];
            let dir = vec![0.0_f32; 32];
            let o_c = cpu
                .inner_opt_step(&InnerOptInput {
                    uniforms: InnerOptUniforms {
                        num_params: 32,
                        history_m: 4,
                        step_idx: 0,
                        mode_flags: INNER_OPT_MODE_LSSBROYDEN,
                        step_size: 0.5,
                        damping_lambda: 1.0e-4,
                        min_bound_eps: 1.0e-4,
                        grad_clip_norm: 0.0,
                    },
                    num_candidates: 1,
                    theta: &th_c,
                    grad: &grad,
                    param_bounds: &bnd,
                    lbfgs_s_y: &sy,
                    search_dir: &dir,
                    diag_precond: None,
                })
                .unwrap();
            let o_g = gpu
                .inner_opt_step(&InnerOptInput {
                    uniforms: InnerOptUniforms {
                        num_params: 32,
                        history_m: 4,
                        step_idx: 0,
                        mode_flags: INNER_OPT_MODE_LSSBROYDEN,
                        step_size: 0.5,
                        damping_lambda: 1.0e-4,
                        min_bound_eps: 1.0e-4,
                        grad_clip_norm: 0.0,
                    },
                    num_candidates: 1,
                    theta: &th_g,
                    grad: &grad,
                    param_bounds: &bnd,
                    lbfgs_s_y: &sy,
                    search_dir: &dir,
                    diag_precond: None,
                })
                .unwrap();
            th_c = o_c.theta;
            th_g = o_g.theta;
            for (c, g) in th_c.iter().zip(&th_g) {
                assert!((c - g).abs() <= 1.0e-5);
            }

            // 3. SONA v5.0 strip L+M, D+S, readout_downsample, Ultra D=194 Ozaki, and 7-atom manifold parity
            verify_strip_lm_cpu_gpu_parity(&cpu, gpu, label);
            verify_strip_ds_cpu_gpu_parity(&cpu, gpu, label);
            verify_readout_and_ultra_ozaki_parity(&cpu, gpu, label);
            verify_unlocked_7atom_manifold_cpu_gpu_parity(&cpu, gpu, label);
        }

        verify_auto_detect_and_wgpu_validation_guards();
        let _ = (
            uplo_u_index(0, 0),
            accum_ozaki_chunk_i32,
            reconstruct_ozaki_dot_f64,
        );
    }

    proptest! {
        #[test]
        fn prop_cpu_gpu_single_chunk_ozaki_zero_ulp(
            xs in prop::collection::vec(-3.0_f32..3.0_f32, 8..64),
            ys in prop::collection::vec(-3.0_f32..3.0_f32, 8..64),
        ) {
            #[cfg(not(target_arch = "wasm32"))]
            let gpu_opt = {
                static OZAKI_PROP_GPU: std::sync::OnceLock<Option<WgpuRunner>> =
                    std::sync::OnceLock::new();
                OZAKI_PROP_GPU
                    .get_or_init(|| WgpuRunner::try_new().ok())
                    .as_ref()
            };
            #[cfg(not(target_arch = "wasm32"))]
            let Some(gpu) = gpu_opt else {
                return Ok(());
            };
            #[cfg(target_arch = "wasm32")]
            let Ok(gpu) = WgpuRunner::try_new() else {
                return Ok(());
            };
            let cpu = CpuRunner::detect();
            let n = xs.len().min(ys.len());
            let mut feats = Vec::with_capacity(2 * n);
            feats.extend_from_slice(&xs[..n]);
            feats.extend_from_slice(&ys[..n]);
            let mx = xs[..n].iter().fold(0.0_f32, |m, v| m.max(v.abs()));
            let my = ys[..n].iter().fold(0.0_f32, |m, v| m.max(v.abs()));
            let scales = [[mx, 0.0], [my, 0.0]];
            let inp = OzakiGramInput {
                uniforms: OzakiGramUniforms {
                    num_frames: n as u32,
                    feature_dim: 2,
                    target_channels: 0,
                    chunk_len: 1024,
                    num_chunks: 1,
                    pair_tile_rows: OZAKI_PAIR_TILE_ROWS_DEFAULT,
                    reduce_pass: 0,
                    _pad: 0,
                },
                features: &feats,
                targets: &[],
                col_scales: &scales,
                seed_buckets: None,
            };
            let c_out = cpu.ozaki_gram_rhs_i32(&inp).unwrap();
            let g_out = gpu.ozaki_gram_rhs_i32(&inp).unwrap();
            prop_assert_eq!(g_out.ozaki_buckets, c_out.ozaki_buckets);
        }
    }
}
