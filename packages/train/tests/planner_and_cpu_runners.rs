#![forbid(unsafe_code)]
//! Integration suite for the SONA v5.0 2-D memory planner (`MemoryBudgetProfile`), embedded
//! WGSL manifest SHA-256 verification across all 7 kernels, browser `enable subgroups;`
//! transform, and deterministic [`CpuRunner`] execution (`verify[train.pipeline.webgpu-scans-and-ozaki]`,
//! `verify[train.pipeline.isomorphism-parity]`).

use dnam_train::{
    ActiveComputeBackend, BROWSER_WEBGPU_BUDGET_BYTES, CPU_WASM_BUDGET_BYTES, CpuRunner,
    DESKTOP_CAPSULE_BUDGET_BYTES, ExecutionMode, InnerOptInput, KernelId, MAX_WEBGPU_BINDING_BYTES,
    MemoryBudgetProfile, OzakiGramInput, STREAMED_CKPT_EXTRA_TILES,
    STREAMING_HOST_DEFAULT_BUDGET_BYTES, STREAMING_HOST_MAX_TENSOR_BYTES, ShaderVariant,
    StripScanWorkload, TrainError, TrainRunner,
    abi::{
        INNER_OPT_MODE_LSSBROYDEN, InnerOptUniforms, MAX_WORKGROUP_SRAM_BYTES,
        OZAKI_PAIR_TILE_ROWS_DEFAULT, OZAKI_SPLIT64_WORDS_PER_PAIR, OZAKI_WORDS_PER_PAIR,
        OzakiGramUniforms,
    },
    embedded_wgsl, plan_strip_scan_execution, prepare_for_browser_webgpu, uplo_u_packed_len,
    verify_embedded_shader_digests,
};
use proptest::prelude::*;

#[test]
fn test_planner_profiles_wgsl_manifest_and_browser_helper() {
    // verify[train.pipeline.webgpu-scans-and-ozaki]
    verify_embedded_shader_digests().unwrap();
    for id in KernelId::ALL {
        assert!(id.expected_sram_bytes() <= MAX_WORKGROUP_SRAM_BYTES);
        let p_wgsl = embedded_wgsl(id, ShaderVariant::Portable);
        let s_wgsl = embedded_wgsl(id, ShaderVariant::Subgroups);
        assert!(p_wgsl.contains(id.entry_point()));
        assert!(s_wgsl.contains(id.entry_point()));
        let browser = prepare_for_browser_webgpu(s_wgsl, ShaderVariant::Subgroups);
        if s_wgsl.contains("subgroupAdd") {
            assert!(browser.starts_with("enable subgroups;\n"));
        }
    }

    let large = StripScanWorkload {
        num_frames: 192_000,
        num_strips: 8,
        num_stems: 16,
        include_adjoint: true,
        mono_4lane: false,
    };
    assert_eq!(BROWSER_WEBGPU_BUDGET_BYTES, 1_536 * 1024 * 1024);
    assert_eq!(CPU_WASM_BUDGET_BYTES, 512 * 1024 * 1024);
    assert_eq!(DESKTOP_CAPSULE_BUDGET_BYTES, 512 * 1024 * 1024);

    let b_plan =
        plan_strip_scan_execution(large, MemoryBudgetProfile::BrowserWebGpu, None).unwrap();
    assert_eq!(b_plan.mode, ExecutionMode::Streamed);
    assert!(b_plan.footprints.max_single_binding_bytes <= MAX_WEBGPU_BINDING_BYTES);
    assert!(b_plan.footprints.peak_total_bytes <= BROWSER_WEBGPU_BUDGET_BYTES);
    assert_eq!(
        b_plan.ckpt_slot_tiles,
        b_plan.time_block_tiles + STREAMED_CKPT_EXTRA_TILES
    );

    let w_plan =
        plan_strip_scan_execution(large, MemoryBudgetProfile::CpuWasmFallback, None).unwrap();
    assert!(w_plan.footprints.peak_total_bytes <= CPU_WASM_BUDGET_BYTES);

    let d_plan =
        plan_strip_scan_execution(large, MemoryBudgetProfile::DesktopCapsule, None).unwrap();
    assert!(d_plan.footprints.peak_total_bytes <= DESKTOP_CAPSULE_BUDGET_BYTES);

    let h_plan = plan_strip_scan_execution(
        large,
        MemoryBudgetProfile::StreamingHost {
            total_budget_bytes: STREAMING_HOST_DEFAULT_BUDGET_BYTES,
            max_tensor_bytes: STREAMING_HOST_MAX_TENSOR_BYTES,
        },
        None,
    )
    .unwrap();
    assert!(h_plan.footprints.peak_total_bytes <= STREAMING_HOST_DEFAULT_BUDGET_BYTES);

    assert!(matches!(
        plan_strip_scan_execution(large, MemoryBudgetProfile::BrowserWebGpu, Some(32)),
        Err(TrainError::BindingExceedsCap { .. })
    ));
}

#[test]
fn test_cpu_runner_ozaki_and_inner_opt_end_to_end() {
    // verify[train.pipeline.isomorphism-parity]
    // verify[train.pipeline.webgpu-scans-and-ozaki]
    let runner = TrainRunner::cpu();
    assert!(matches!(
        runner.active_backend(),
        ActiveComputeBackend::CpuSimd { .. }
    ));

    let cpu = CpuRunner::scalar();
    let feats: Vec<f32> = (0..3 * 128).map(|i| ((i as f32) * 0.11).sin()).collect();
    let scales = [[1.0_f32, 1.0_f32]; 3];
    let oz = cpu
        .ozaki_gram_rhs_i32(&OzakiGramInput {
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
            features: &feats,
            targets: &[],
            col_scales: &scales,
            seed_buckets: None,
        })
        .unwrap();
    let pairs = uplo_u_packed_len(3);
    assert_eq!(
        oz.ozaki_buckets.len(),
        pairs * (OZAKI_SPLIT64_WORDS_PER_PAIR + OZAKI_WORDS_PER_PAIR)
    );

    let opt = runner
        .inner_opt_step(&InnerOptInput {
            uniforms: InnerOptUniforms {
                num_params: 4,
                history_m: 4,
                step_idx: 0,
                mode_flags: INNER_OPT_MODE_LSSBROYDEN,
                step_size: 0.5,
                damping_lambda: 1.0e-4,
                min_bound_eps: 1.0e-4,
                grad_clip_norm: 0.0,
            },
            num_candidates: 1,
            theta: &[1.0, 2.0, -1.5, 0.5],
            grad: &[0.5, 1.0, -0.5, 0.25],
            param_bounds: &[[-3.0, 3.0, 1.0, 0.0]; 4],
            lbfgs_s_y: &[[0.0; 4]; 20],
            search_dir: &[0.0; 4],
            diag_precond: None,
        })
        .unwrap();
    assert!(opt.theta[0] < 1.0);
}

proptest! {
    #[test]
    fn prop_planner_desktop_and_browser_invariants(
        num_frames in 1usize..96_000,
        num_strips in 1usize..8,
        num_stems in 1usize..12,
        include_adjoint in any::<bool>(),
        mono_4lane in any::<bool>(),
    ) {
        let wl = StripScanWorkload { num_frames, num_strips, num_stems, include_adjoint, mono_4lane };
        let plan = plan_strip_scan_execution(wl, MemoryBudgetProfile::BrowserWebGpu, None).unwrap();
        prop_assert!(plan.footprints.max_single_binding_bytes <= MAX_WEBGPU_BINDING_BYTES);
        prop_assert!(plan.footprints.peak_total_bytes <= BROWSER_WEBGPU_BUDGET_BYTES);
        if matches!(plan.mode, ExecutionMode::Streamed) {
            prop_assert_eq!(plan.ckpt_slot_tiles, plan.time_block_tiles + STREAMED_CKPT_EXTRA_TILES);
        }
    }
}
