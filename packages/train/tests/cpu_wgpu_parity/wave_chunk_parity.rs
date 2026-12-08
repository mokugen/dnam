#![forbid(unsafe_code)]
//! Multi-chunk `FrontSvfPreBank`, continuity, `deferred_tile_partials`, and `collect_cb` parity
//! tests comparing `CpuRunner` against `WgpuRunner` (`Portable` and `Subgroups`).

use super::support::{acquire_variants, build_quad, build_wave_descriptors, fill_core_inputs};
use dnam_kernels::{
    SOFT_RECT_EPS, SONA_V4_FRONT_SVF_QUADS, SONA_V4_INTERBLOCK_TILES, TINY_CROSSING_EPS,
};
use dnam_train::{
    CpuRunner, ShaderVariant, WaveCoreAdjointInput, WaveCoreCascadeInput, WaveCoreCascadeOutput,
    WgpuRunner,
    abi::{
        CORE_INPUT_VEC4_STRIDE, QUAD_PARAMS_VEC4_STRIDE, TILE_CKPT_VEC4_STRIDE, TILE_FRAMES,
        TILE_WEIGHT_GRAD_FLOATS,
    },
};

fn build_front_svf_params(num_front: usize) -> Vec<[f32; 4]> {
    let mut out = Vec::with_capacity(num_front * QUAD_PARAMS_VEC4_STRIDE);
    for idx in 0..num_front {
        out.extend_from_slice(&build_quad(1, idx + 1, false));
    }
    out
}

fn assert_max_abs_diff_vec4(a: &[[f32; 4]], b: &[[f32; 4]], tol: f32, label: &str) {
    assert_eq!(a.len(), b.len(), "{label} len mismatch");
    let mut max_diff = 0.0_f32;
    for (idx, (va, vb)) in a.iter().zip(b.iter()).enumerate() {
        for lane in 0..4 {
            assert!(
                va[lane].is_finite() && vb[lane].is_finite(),
                "{label} non-finite at [{idx}][{lane}]: a={} b={}",
                va[lane],
                vb[lane]
            );
            let diff = (va[lane] - vb[lane]).abs();
            max_diff = max_diff.max(diff);
            assert!(
                diff <= tol,
                "{label} [{idx}][{lane}]: a={} b={} diff={diff} > tol={tol}",
                va[lane],
                vb[lane]
            );
        }
    }
}

fn assert_max_abs_diff_f32(a: &[f32], b: &[f32], tol: f32, label: &str) {
    assert_eq!(a.len(), b.len(), "{label} len mismatch");
    for (idx, (&va, &vb)) in a.iter().zip(b.iter()).enumerate() {
        assert!(
            va.is_finite() && vb.is_finite(),
            "{label} non-finite at [{idx}]: a={va} b={vb}"
        );
        let diff = (va - vb).abs();
        assert!(
            diff <= tol,
            "{label} [{idx}]: a={va} b={vb} diff={diff} > tol={tol}"
        );
    }
}

fn run_two_chunk_cascade(
    cpu: &CpuRunner,
    gpu: &WgpuRunner,
    variant: ShaderVariant,
    num_quads: usize,
    active_tiles: usize,
    num_front: usize,
) {
    let chunk_frames = TILE_FRAMES * 2;
    let num_stems = 1_usize;
    let mut quad_params = Vec::with_capacity(num_quads * QUAD_PARAMS_VEC4_STRIDE);
    for q in 0..num_quads {
        quad_params.extend_from_slice(&build_quad(0, q, false));
    }
    let front_params = build_front_svf_params(num_front);
    let tile_desc = build_wave_descriptors(active_tiles, 0.035);
    let base_c0 = fill_core_inputs(num_quads, chunk_frames, 0.30);
    let base_c1 = fill_core_inputs(num_quads, chunk_frames, 0.24);

    let run_pair_cpu =
        |seed: Option<&WaveCoreCascadeOutput>, base: &[[f32; 4]], prev: bool, next: bool| {
            cpu.run_wave_core_cascade(&WaveCoreCascadeInput {
                num_frames: chunk_frames,
                num_quads,
                num_stems,
                active_tiles,
                write_checkpoints: true,
                fixed_point_scan: false,
                soft_rect_eps: SOFT_RECT_EPS,
                tiny_crossing_eps: TINY_CROSSING_EPS,
                base_core_inputs: base,
                quad_params: &quad_params,
                tile_descriptors: &tile_desc,
                has_prev: prev,
                has_next: next,
                front_svf_params: Some(&front_params),
                front_seed_ckpt: seed.map(|s| s.front_exit_ckpt.as_slice()),
                wave_seed_ckpt: seed.map(|s| s.wave_exit_ckpt.as_slice()),
            })
            .unwrap()
        };

    let fwd_c0_cpu = run_pair_cpu(None, &base_c0, false, true);
    let fwd_c1_cpu = run_pair_cpu(Some(&fwd_c0_cpu), &base_c1, true, false);

    let fwd_c0_gpu = gpu
        .run_wave_core_cascade(&WaveCoreCascadeInput {
            num_frames: chunk_frames,
            num_quads,
            num_stems,
            active_tiles,
            write_checkpoints: true,
            fixed_point_scan: false,
            soft_rect_eps: SOFT_RECT_EPS,
            tiny_crossing_eps: TINY_CROSSING_EPS,
            base_core_inputs: &base_c0,
            quad_params: &quad_params,
            tile_descriptors: &tile_desc,
            has_prev: false,
            has_next: true,
            front_svf_params: Some(&front_params),
            front_seed_ckpt: None,
            wave_seed_ckpt: None,
        })
        .unwrap();
    let fwd_c1_gpu = gpu
        .run_wave_core_cascade(&WaveCoreCascadeInput {
            num_frames: chunk_frames,
            num_quads,
            num_stems,
            active_tiles,
            write_checkpoints: true,
            fixed_point_scan: false,
            soft_rect_eps: SOFT_RECT_EPS,
            tiny_crossing_eps: TINY_CROSSING_EPS,
            base_core_inputs: &base_c1,
            quad_params: &quad_params,
            tile_descriptors: &tile_desc,
            has_prev: true,
            has_next: false,
            front_svf_params: Some(&front_params),
            front_seed_ckpt: Some(&fwd_c0_gpu.front_exit_ckpt),
            wave_seed_ckpt: Some(&fwd_c0_gpu.wave_exit_ckpt),
        })
        .unwrap();

    let tol = 1.0e-4_f32;
    for (tag, c, g) in [
        ("c0", &fwd_c0_cpu, &fwd_c0_gpu),
        ("c1", &fwd_c1_cpu, &fwd_c1_gpu),
    ] {
        assert_max_abs_diff_vec4(
            &c.core_inputs,
            &g.core_inputs,
            tol,
            &format!("{variant:?} {tag} q={num_quads} core_inputs"),
        );
        assert_max_abs_diff_vec4(
            &c.tile_checkpoints,
            &g.tile_checkpoints,
            tol,
            &format!("{variant:?} {tag} q={num_quads} tile_checkpoints"),
        );
        assert_max_abs_diff_vec4(
            &c.feature_outputs,
            &g.feature_outputs,
            tol,
            &format!("{variant:?} {tag} q={num_quads} feature_outputs"),
        );
        assert_max_abs_diff_vec4(
            &c.front_svf_inputs,
            &g.front_svf_inputs,
            tol,
            &format!("{variant:?} {tag} q={num_quads} front_svf_inputs"),
        );
        assert_max_abs_diff_vec4(
            &c.front_svf_checkpoints,
            &g.front_svf_checkpoints,
            tol,
            &format!("{variant:?} {tag} q={num_quads} front_svf_checkpoints"),
        );
        assert_max_abs_diff_vec4(
            &c.front_svf_outputs,
            &g.front_svf_outputs,
            tol,
            &format!("{variant:?} {tag} q={num_quads} front_svf_outputs"),
        );
        assert_max_abs_diff_vec4(
            &c.front_exit_ckpt,
            &g.front_exit_ckpt,
            tol,
            &format!("{variant:?} {tag} q={num_quads} front_exit_ckpt"),
        );
        assert_max_abs_diff_vec4(
            &c.wave_exit_ckpt,
            &g.wave_exit_ckpt,
            tol,
            &format!("{variant:?} {tag} q={num_quads} wave_exit_ckpt"),
        );
    }

    let dl_c1: Vec<[f32; 4]> = (0..fwd_c1_cpu.feature_outputs.len())
        .map(|i| {
            let p = i as f32 * 0.017;
            [
                0.09 * p.sin(),
                -0.07 * p.cos(),
                0.08 * (1.3 * p).sin(),
                -0.06 * (0.9 * p).cos(),
            ]
        })
        .collect();
    let dl_c0: Vec<[f32; 4]> = (0..fwd_c0_cpu.feature_outputs.len())
        .map(|i| {
            let p = i as f32 * 0.023 + 0.5;
            [
                -0.08 * p.cos(),
                0.09 * p.sin(),
                -0.07 * (1.1 * p).cos(),
                0.06 * (0.8 * p).sin(),
            ]
        })
        .collect();

    let adj_c1_cpu = cpu
        .run_wave_core_adjoint(&WaveCoreAdjointInput {
            num_frames: chunk_frames,
            num_quads,
            num_stems,
            active_tiles,
            soft_rect_eps: SOFT_RECT_EPS,
            tiny_crossing_eps: TINY_CROSSING_EPS,
            core_inputs: &fwd_c1_cpu.core_inputs,
            quad_params: &quad_params,
            tile_checkpoints: &fwd_c1_cpu.tile_checkpoints,
            d_loss_d_features: &dl_c1,
            feature_outputs: &fwd_c1_cpu.feature_outputs,
            tile_descriptors: &tile_desc,
            has_prev: true,
            has_next: false,
            deferred_tile_partials: true,
            collect_cb: true,
            front_svf_params: Some(&front_params),
            front_svf_inputs: Some(&fwd_c1_cpu.front_svf_inputs),
            front_svf_checkpoints: Some(&fwd_c1_cpu.front_svf_checkpoints),
            front_svf_outputs: Some(&fwd_c1_cpu.front_svf_outputs),
            front_exit_adj: None,
            wave_exit_adj: None,
        })
        .unwrap();
    let adj_c1_gpu = gpu
        .run_wave_core_adjoint(&WaveCoreAdjointInput {
            num_frames: chunk_frames,
            num_quads,
            num_stems,
            active_tiles,
            soft_rect_eps: SOFT_RECT_EPS,
            tiny_crossing_eps: TINY_CROSSING_EPS,
            core_inputs: &fwd_c1_gpu.core_inputs,
            quad_params: &quad_params,
            tile_checkpoints: &fwd_c1_gpu.tile_checkpoints,
            d_loss_d_features: &dl_c1,
            feature_outputs: &fwd_c1_gpu.feature_outputs,
            tile_descriptors: &tile_desc,
            has_prev: true,
            has_next: false,
            deferred_tile_partials: true,
            collect_cb: true,
            front_svf_params: Some(&front_params),
            front_svf_inputs: Some(&fwd_c1_gpu.front_svf_inputs),
            front_svf_checkpoints: Some(&fwd_c1_gpu.front_svf_checkpoints),
            front_svf_outputs: Some(&fwd_c1_gpu.front_svf_outputs),
            front_exit_adj: None,
            wave_exit_adj: None,
        })
        .unwrap();

    // Reverse chunk 0 receives chunk 1's entry adjoints as exit adjoints.
    let adj_c0_cpu = cpu
        .run_wave_core_adjoint(&WaveCoreAdjointInput {
            num_frames: chunk_frames,
            num_quads,
            num_stems,
            active_tiles,
            soft_rect_eps: SOFT_RECT_EPS,
            tiny_crossing_eps: TINY_CROSSING_EPS,
            core_inputs: &fwd_c0_cpu.core_inputs,
            quad_params: &quad_params,
            tile_checkpoints: &fwd_c0_cpu.tile_checkpoints,
            d_loss_d_features: &dl_c0,
            feature_outputs: &fwd_c0_cpu.feature_outputs,
            tile_descriptors: &tile_desc,
            has_prev: false,
            has_next: true,
            deferred_tile_partials: true,
            collect_cb: true,
            front_svf_params: Some(&front_params),
            front_svf_inputs: Some(&fwd_c0_cpu.front_svf_inputs),
            front_svf_checkpoints: Some(&fwd_c0_cpu.front_svf_checkpoints),
            front_svf_outputs: Some(&fwd_c0_cpu.front_svf_outputs),
            front_exit_adj: Some(&adj_c1_cpu.front_entry_adj),
            wave_exit_adj: Some([
                &adj_c1_cpu.wave_entry_adj[0],
                &adj_c1_cpu.wave_entry_adj[1],
                &adj_c1_cpu.wave_entry_adj[2],
                &adj_c1_cpu.wave_entry_adj[3],
            ]),
        })
        .unwrap();
    let adj_c0_gpu = gpu
        .run_wave_core_adjoint(&WaveCoreAdjointInput {
            num_frames: chunk_frames,
            num_quads,
            num_stems,
            active_tiles,
            soft_rect_eps: SOFT_RECT_EPS,
            tiny_crossing_eps: TINY_CROSSING_EPS,
            core_inputs: &fwd_c0_gpu.core_inputs,
            quad_params: &quad_params,
            tile_checkpoints: &fwd_c0_gpu.tile_checkpoints,
            d_loss_d_features: &dl_c0,
            feature_outputs: &fwd_c0_gpu.feature_outputs,
            tile_descriptors: &tile_desc,
            has_prev: false,
            has_next: true,
            deferred_tile_partials: true,
            collect_cb: true,
            front_svf_params: Some(&front_params),
            front_svf_inputs: Some(&fwd_c0_gpu.front_svf_inputs),
            front_svf_checkpoints: Some(&fwd_c0_gpu.front_svf_checkpoints),
            front_svf_outputs: Some(&fwd_c0_gpu.front_svf_outputs),
            front_exit_adj: Some(&adj_c1_gpu.front_entry_adj),
            wave_exit_adj: Some([
                &adj_c1_gpu.wave_entry_adj[0],
                &adj_c1_gpu.wave_entry_adj[1],
                &adj_c1_gpu.wave_entry_adj[2],
                &adj_c1_gpu.wave_entry_adj[3],
            ]),
        })
        .unwrap();

    for (tag, c, g) in [
        ("c1", &adj_c1_cpu, &adj_c1_gpu),
        ("c0", &adj_c0_cpu, &adj_c0_gpu),
    ] {
        assert_max_abs_diff_vec4(
            &c.d_loss_d_inputs,
            &g.d_loss_d_inputs,
            tol,
            &format!("{variant:?} {tag} q={num_quads} d_loss_d_inputs"),
        );
        assert_max_abs_diff_vec4(
            &c.param_grads,
            &g.param_grads,
            tol,
            &format!("{variant:?} {tag} q={num_quads} param_grads"),
        );
        assert!(c.tile_weight_grads.is_empty() && g.tile_weight_grads.is_empty());
        assert_max_abs_diff_f32(
            &c.tile_weight_partials,
            &g.tile_weight_partials,
            tol,
            &format!("{variant:?} {tag} q={num_quads} tile_weight_partials"),
        );
        assert_max_abs_diff_vec4(
            &c.front_d_loss_d_inputs,
            &g.front_d_loss_d_inputs,
            tol,
            &format!("{variant:?} {tag} q={num_quads} front_d_loss_d_inputs"),
        );
        assert_max_abs_diff_vec4(
            &c.front_param_grads,
            &g.front_param_grads,
            tol,
            &format!("{variant:?} {tag} q={num_quads} front_param_grads"),
        );
        assert_max_abs_diff_vec4(
            &c.front_entry_adj,
            &g.front_entry_adj,
            tol,
            &format!("{variant:?} {tag} q={num_quads} front_entry_adj"),
        );
        for blk in 0..4 {
            assert_max_abs_diff_vec4(
                &c.wave_entry_adj[blk],
                &g.wave_entry_adj[blk],
                tol,
                &format!("{variant:?} {tag} q={num_quads} wave_entry_adj[{blk}]"),
            );
        }
        assert_max_abs_diff_vec4(
            &c.d_crossbar_add,
            &g.d_crossbar_add,
            tol,
            &format!("{variant:?} {tag} q={num_quads} d_crossbar_add"),
        );
    }

    // Verify `deferred_tile_partials` reduction matches `deferred_tile_partials: false`.
    let adj_c1_reduced = gpu
        .run_wave_core_adjoint(&WaveCoreAdjointInput {
            num_frames: chunk_frames,
            num_quads,
            num_stems,
            active_tiles,
            soft_rect_eps: SOFT_RECT_EPS,
            tiny_crossing_eps: TINY_CROSSING_EPS,
            core_inputs: &fwd_c1_gpu.core_inputs,
            quad_params: &quad_params,
            tile_checkpoints: &fwd_c1_gpu.tile_checkpoints,
            d_loss_d_features: &dl_c1,
            feature_outputs: &fwd_c1_gpu.feature_outputs,
            tile_descriptors: &tile_desc,
            has_prev: true,
            has_next: false,
            deferred_tile_partials: false,
            collect_cb: false,
            front_svf_params: Some(&front_params),
            front_svf_inputs: Some(&fwd_c1_gpu.front_svf_inputs),
            front_svf_checkpoints: Some(&fwd_c1_gpu.front_svf_checkpoints),
            front_svf_outputs: Some(&fwd_c1_gpu.front_svf_outputs),
            front_exit_adj: None,
            wave_exit_adj: None,
        })
        .unwrap();
    let num_tiles = chunk_frames / TILE_FRAMES;
    for tile in 0..active_tiles {
        for f in 0..TILE_WEIGHT_GRAD_FLOATS {
            let mut sum = 0.0_f32;
            for ft in 0..num_tiles {
                sum += adj_c1_gpu.tile_weight_partials
                    [(tile * num_tiles + ft) * TILE_WEIGHT_GRAD_FLOATS + f];
            }
            let diff =
                (sum - adj_c1_reduced.tile_weight_grads[tile * TILE_WEIGHT_GRAD_FLOATS + f]).abs();
            assert!(
                diff <= 1.0e-4,
                "{variant:?} deferred reduction q={num_quads} tile={tile} f={f}: sum={sum} red={} diff={diff}",
                adj_c1_reduced.tile_weight_grads[tile * TILE_WEIGHT_GRAD_FLOATS + f]
            );
        }
    }

    assert_eq!(
        fwd_c0_gpu.front_exit_ckpt.len(),
        num_front * TILE_CKPT_VEC4_STRIDE
    );
    assert_eq!(
        fwd_c0_gpu.core_inputs.len(),
        num_quads * chunk_frames * CORE_INPUT_VEC4_STRIDE
    );
}

#[test]
fn multi_chunk_wave_front_svf_deferred_and_collect_cb_parity() {
    let variants = acquire_variants();
    if variants.is_empty() {
        return;
    }
    let cpu = CpuRunner::detect();
    for (variant, gpu) in &variants {
        run_two_chunk_cascade(&cpu, gpu, *variant, 6, 13, SONA_V4_FRONT_SVF_QUADS[1]);
        run_two_chunk_cascade(
            &cpu,
            gpu,
            *variant,
            10,
            SONA_V4_INTERBLOCK_TILES.len(),
            SONA_V4_FRONT_SVF_QUADS[3],
        );
    }
}
