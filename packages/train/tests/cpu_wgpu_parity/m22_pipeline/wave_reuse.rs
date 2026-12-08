#![forbid(unsafe_code)]
//! Ultra `10`-quad `37`-tile `run_wave_core_cascade` + `run_wave_core_adjoint` (resident +
//! `> WAVE_STREAMING_MAX_FRAMES` streamed), GPU central-FD tile weight check, and `GpuTrainArena`
//! zero-growth reuse + `DESKTOP_CAPSULE_BUDGET_BYTES` invariant.

use dnam_kernels::{SOFT_RECT_EPS, TINY_CROSSING_EPS};
use dnam_train::{
    CpuRunner, DESKTOP_CAPSULE_BUDGET_BYTES, WAVE_STREAMING_MAX_FRAMES, WaveCoreAdjointInput,
    WaveCoreCascadeInput,
    abi::{QUAD_PARAMS_VEC4_STRIDE, quad_param_slots},
};

use super::super::support::{
    acquire_variants, assert_vec4_close, build_quad, build_wave_descriptors, fill_core_inputs,
};

#[test]
fn test_wgpu_ultra_wave_cascade_adjoint_resident_streamed_and_arena_reuse() {
    let runners = acquire_variants();
    if runners.is_empty() {
        return;
    }
    let cpu = CpuRunner::detect();
    let num_quads = 10_usize;
    let active_tiles = 37_usize;
    let mut quad_params = Vec::with_capacity(num_quads * QUAD_PARAMS_VEC4_STRIDE);
    for q in 0..num_quads {
        let mut qp = build_quad(0, q, false);
        if matches!(q, 0 | 4 | 8) {
            qp[quad_param_slots::SVF_K_NL] = [0.15 + 0.05 * (q as f32); 4];
        }
        quad_params.extend_from_slice(&qp);
    }
    let tile_desc = build_wave_descriptors(active_tiles, 0.05);

    // 1. Resident Ultra (300 frames, 10 quads, 37 tiles) CPU parity + GPU central-FD tile weight verification
    let res_frames = 300_usize;
    let res_in = fill_core_inputs(num_quads, res_frames, 0.30);
    let fwd_cpu = cpu
        .run_wave_core_cascade(&WaveCoreCascadeInput {
            num_frames: res_frames,
            num_quads,
            num_stems: 1,
            active_tiles,
            write_checkpoints: true,
            fixed_point_scan: false,
            soft_rect_eps: SOFT_RECT_EPS,
            tiny_crossing_eps: TINY_CROSSING_EPS,
            base_core_inputs: &res_in,
            quad_params: &quad_params,
            tile_descriptors: &tile_desc,
            has_prev: false,
            has_next: false,
            front_svf_params: None,
            front_seed_ckpt: None,
            wave_seed_ckpt: None,
        })
        .unwrap();
    let dlf_res = vec![[0.14_f32, -0.09, 0.07, -0.05]; fwd_cpu.feature_outputs.len()];
    let adj_cpu = cpu
        .run_wave_core_adjoint(&WaveCoreAdjointInput {
            num_frames: res_frames,
            num_quads,
            num_stems: 1,
            active_tiles,
            soft_rect_eps: SOFT_RECT_EPS,
            tiny_crossing_eps: TINY_CROSSING_EPS,
            core_inputs: &fwd_cpu.core_inputs,
            quad_params: &quad_params,
            tile_checkpoints: &fwd_cpu.tile_checkpoints,
            d_loss_d_features: &dlf_res,
            feature_outputs: &fwd_cpu.feature_outputs,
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
        })
        .unwrap();

    // 2. Streamed Ultra (> WAVE_STREAMING_MAX_FRAMES = 16_384, non-multiple of 256)
    let str_frames = WAVE_STREAMING_MAX_FRAMES + 116;
    let str_in = fill_core_inputs(num_quads, str_frames, 0.22);
    let fwd_str_c = cpu
        .run_wave_core_cascade(&WaveCoreCascadeInput {
            num_frames: str_frames,
            num_quads,
            num_stems: 1,
            active_tiles,
            write_checkpoints: true,
            fixed_point_scan: false,
            soft_rect_eps: SOFT_RECT_EPS,
            tiny_crossing_eps: TINY_CROSSING_EPS,
            base_core_inputs: &str_in,
            quad_params: &quad_params,
            tile_descriptors: &tile_desc,
            has_prev: false,
            has_next: false,
            front_svf_params: None,
            front_seed_ckpt: None,
            wave_seed_ckpt: None,
        })
        .unwrap();
    let dlf_str = vec![[0.11_f32, -0.08, 0.05, -0.04]; fwd_str_c.feature_outputs.len()];
    let adj_str_c = cpu
        .run_wave_core_adjoint(&WaveCoreAdjointInput {
            num_frames: str_frames,
            num_quads,
            num_stems: 1,
            active_tiles,
            soft_rect_eps: SOFT_RECT_EPS,
            tiny_crossing_eps: TINY_CROSSING_EPS,
            core_inputs: &fwd_str_c.core_inputs,
            quad_params: &quad_params,
            tile_checkpoints: &fwd_str_c.tile_checkpoints,
            d_loss_d_features: &dlf_str,
            feature_outputs: &fwd_str_c.feature_outputs,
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
        })
        .unwrap();

    for (variant, gpu) in &runners {
        let label = variant.label();
        let fwd_g = gpu
            .run_wave_core_cascade(&WaveCoreCascadeInput {
                num_frames: res_frames,
                num_quads,
                num_stems: 1,
                active_tiles,
                write_checkpoints: true,
                fixed_point_scan: false,
                soft_rect_eps: SOFT_RECT_EPS,
                tiny_crossing_eps: TINY_CROSSING_EPS,
                base_core_inputs: &res_in,
                quad_params: &quad_params,
                tile_descriptors: &tile_desc,
                has_prev: false,
                has_next: false,
                front_svf_params: None,
                front_seed_ckpt: None,
                wave_seed_ckpt: None,
            })
            .unwrap();
        assert_vec4_close(
            &fwd_cpu.feature_outputs,
            &fwd_g.feature_outputs,
            2.0e-4,
            &format!("Ultra wave cascade resident ({label})"),
        );

        let adj_g = gpu
            .run_wave_core_adjoint(&WaveCoreAdjointInput {
                num_frames: res_frames,
                num_quads,
                num_stems: 1,
                active_tiles,
                soft_rect_eps: SOFT_RECT_EPS,
                tiny_crossing_eps: TINY_CROSSING_EPS,
                core_inputs: &fwd_g.core_inputs,
                quad_params: &quad_params,
                tile_checkpoints: &fwd_g.tile_checkpoints,
                d_loss_d_features: &dlf_res,
                feature_outputs: &fwd_g.feature_outputs,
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
            })
            .unwrap();
        assert_vec4_close(
            &adj_cpu.d_loss_d_inputs,
            &adj_g.d_loss_d_inputs,
            5.0e-4,
            &format!("Ultra wave adjoint du resident ({label})"),
        );

        // GPU central FD check on tile 0 w_odd[0][0]
        let eps = 2.0e-3_f32;
        let eval_gpu_loss = |delta: f32| -> f64 {
            let mut d = tile_desc.clone();
            d[1][0] += delta;
            let o = gpu
                .run_wave_core_cascade(&WaveCoreCascadeInput {
                    num_frames: res_frames,
                    num_quads,
                    num_stems: 1,
                    active_tiles,
                    write_checkpoints: false,
                    fixed_point_scan: false,
                    soft_rect_eps: SOFT_RECT_EPS,
                    tiny_crossing_eps: TINY_CROSSING_EPS,
                    base_core_inputs: &res_in,
                    quad_params: &quad_params,
                    tile_descriptors: &d,
                    has_prev: false,
                    has_next: false,
                    front_svf_params: None,
                    front_seed_ckpt: None,
                    wave_seed_ckpt: None,
                })
                .unwrap();
            o.feature_outputs
                .iter()
                .zip(&dlf_res)
                .map(|(a, b)| {
                    (0..4)
                        .map(|k| f64::from(a[k]) * f64::from(b[k]))
                        .sum::<f64>()
                })
                .sum()
        };
        let fd = (eval_gpu_loss(eps) - eval_gpu_loss(-eps)) / f64::from(2.0 * eps);
        let got = f64::from(adj_g.tile_weight_grads[0]);
        assert!(
            (got - fd).abs() <= 5.0e-3 * fd.abs().max(1.0),
            "GPU Ultra tile[0].w_odd[0][0] FD ({label}): got={got} fd={fd}"
        );

        // Streamed > 16,384-frame Ultra wave cascade + adjoint
        let fwd_str_g = gpu
            .run_wave_core_cascade(&WaveCoreCascadeInput {
                num_frames: str_frames,
                num_quads,
                num_stems: 1,
                active_tiles,
                write_checkpoints: true,
                fixed_point_scan: false,
                soft_rect_eps: SOFT_RECT_EPS,
                tiny_crossing_eps: TINY_CROSSING_EPS,
                base_core_inputs: &str_in,
                quad_params: &quad_params,
                tile_descriptors: &tile_desc,
                has_prev: false,
                has_next: false,
                front_svf_params: None,
                front_seed_ckpt: None,
                wave_seed_ckpt: None,
            })
            .unwrap();
        assert_vec4_close(
            &fwd_str_c.feature_outputs,
            &fwd_str_g.feature_outputs,
            5.0e-4,
            &format!("Ultra wave cascade streamed ({label})"),
        );

        let adj_str_g = gpu
            .run_wave_core_adjoint(&WaveCoreAdjointInput {
                num_frames: str_frames,
                num_quads,
                num_stems: 1,
                active_tiles,
                soft_rect_eps: SOFT_RECT_EPS,
                tiny_crossing_eps: TINY_CROSSING_EPS,
                core_inputs: &fwd_str_g.core_inputs,
                quad_params: &quad_params,
                tile_checkpoints: &fwd_str_g.tile_checkpoints,
                d_loss_d_features: &dlf_str,
                feature_outputs: &fwd_str_g.feature_outputs,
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
            })
            .unwrap();
        assert_vec4_close(
            &adj_str_c.d_loss_d_inputs,
            &adj_str_g.d_loss_d_inputs,
            1.0e-3,
            &format!("Ultra wave adjoint du streamed ({label})"),
        );
        assert_vec4_close(
            &adj_str_c.param_grads,
            &adj_str_g.param_grads,
            1.0e-3,
            &format!("Ultra wave adjoint param_grads streamed ({label})"),
        );
        assert_eq!(
            adj_str_c.tile_weight_grads.len(),
            adj_str_g.tile_weight_grads.len()
        );
        for (i, (&exp, &got)) in adj_str_c
            .tile_weight_grads
            .iter()
            .zip(adj_str_g.tile_weight_grads.iter())
            .enumerate()
        {
            let tol = 1.0e-3 * exp.abs().max(1.0);
            assert!(
                (exp - got).abs() <= tol,
                "Ultra wave adjoint tile_weight_grads[{i}] streamed ({label}): exp={exp} got={got}"
            );
        }

        // Arena budget cap & zero-growth reuse invariant after warmup
        let warmed = gpu.arena_allocated_bytes();
        assert!(warmed > 0 && warmed <= DESKTOP_CAPSULE_BUDGET_BYTES);
        let _ = gpu
            .run_wave_core_cascade(&WaveCoreCascadeInput {
                num_frames: res_frames,
                num_quads,
                num_stems: 1,
                active_tiles,
                write_checkpoints: true,
                fixed_point_scan: false,
                soft_rect_eps: SOFT_RECT_EPS,
                tiny_crossing_eps: TINY_CROSSING_EPS,
                base_core_inputs: &res_in,
                quad_params: &quad_params,
                tile_descriptors: &tile_desc,
                has_prev: false,
                has_next: false,
                front_svf_params: None,
                front_seed_ckpt: None,
                wave_seed_ckpt: None,
            })
            .unwrap();
        assert_eq!(
            gpu.arena_allocated_bytes(),
            warmed,
            "GpuTrainArena must allocate 0 extra bytes on smaller/equal re-dispatch ({label})"
        );
    }
}
