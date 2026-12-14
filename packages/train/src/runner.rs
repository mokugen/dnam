//! Unified runtime-dispatched [`TrainRunner`] (`Wgpu` with automatic `< 1 ms` startup probe +
//! fallback to deterministic SIMD [`CpuRunner`]) and kernel I/O bundle types (`types`).

pub mod parallel;
pub mod types;

use core::fmt;

pub use parallel::{
    ParallelRunnerConfig, ShardRange, deterministic_map_ordered, deterministic_map_reduce,
    execute_indexed_slice, partition_canonical_shards, reduce_f64_grads_canonical,
    reduce_indexed_slices_canonical, reduce_wide192_slices_canonical,
};
pub use types::{
    InnerOptInput, InnerOptOutput, OzakiGramInput, OzakiGramOutput, OzakiSplit64Output,
    ReadoutDownsampleInput, ReadoutDownsampleOutput, StripDsAdjInput, StripDsAdjOutput,
    StripDsFwdInput, StripDsFwdOutput, StripLmAdjInput, StripLmAdjOutput, StripLmFwdInput,
    StripLmFwdOutput, reduce_tile_param_grads,
};

use crate::cpu::CpuRunner;
use crate::error::TrainError;
#[cfg(feature = "gpu-wgpu")]
use crate::gpu::{ShaderVariant, WgpuRunner};
use crate::math::BackendKind;

/// Active compute backend descriptor returned by [`TrainRunner::active_backend`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ActiveComputeBackend {
    /// Deterministic host CPU SIMD compute fallback.
    CpuSimd {
        /// Selected host CPU SIMD instruction level.
        backend_kind: BackendKind,
    },
    /// Native `wgpu 30.0.2` GPU compute backend (`ShaderVariant::Subgroups` or `Portable`).
    #[cfg(feature = "gpu-wgpu")]
    Wgpu {
        /// Active WGSL variant after startup probes.
        variant: ShaderVariant,
        /// Effective per-binding storage cap reported by the adapter (`<= 128 MiB`).
        max_storage_binding_bytes: u64,
        /// Adapter-reported `max_compute_workgroup_storage_size` (`>= 16,384 B`).
        max_workgroup_storage_bytes: u32,
    },
}

/// Unified compute runner dispatching SONA v5.0 compute kernels transparently across `wgpu`
/// hardware adapters and deterministic CPU SIMD (`ref[train.pipeline.webgpu-scans-and-ozaki]`).
pub enum TrainRunner {
    /// Deterministic host CPU runner.
    Cpu(CpuRunner),
    /// Native `wgpu 30.0.2` compute runner.
    #[cfg(feature = "gpu-wgpu")]
    Wgpu(WgpuRunner),
}

impl fmt::Debug for TrainRunner {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Cpu(cpu) => f.debug_tuple("TrainRunner::Cpu").field(cpu).finish(),
            #[cfg(feature = "gpu-wgpu")]
            Self::Wgpu(gpu) => f.debug_tuple("TrainRunner::Wgpu").field(gpu).finish(),
        }
    }
}

impl TrainRunner {
    /// Probes native `wgpu` (`Subgroups` -> `Portable`, `< 1 ms` startup probes) using the
    /// process-wide cached [`WgpuRunner`] / `GpuTrainArena`, and falls back transparently to
    /// [`CpuRunner::detect`] when no qualifying GPU adapter is available.
    #[must_use]
    pub fn auto_detect() -> Self {
        #[cfg(feature = "gpu-wgpu")]
        if let Ok(gpu) = WgpuRunner::try_shared() {
            return Self::Wgpu(gpu);
        }
        Self::Cpu(CpuRunner::detect())
    }

    /// Forces deterministic host CPU execution using runtime SIMD auto-detection.
    #[inline]
    #[must_use]
    pub fn cpu() -> Self {
        Self::Cpu(CpuRunner::detect())
    }

    /// Returns metadata describing the currently selected compute backend.
    #[must_use]
    pub fn active_backend(&self) -> ActiveComputeBackend {
        match self {
            Self::Cpu(cpu) => ActiveComputeBackend::CpuSimd {
                backend_kind: cpu.backend_kind(),
            },
            #[cfg(feature = "gpu-wgpu")]
            Self::Wgpu(gpu) => ActiveComputeBackend::Wgpu {
                variant: gpu.context().variant(),
                max_storage_binding_bytes: gpu.context().max_storage_binding_bytes(),
                max_workgroup_storage_bytes: gpu.context().max_workgroup_storage_bytes(),
            },
        }
    }

    /// Evaluates `strip_lm_fwd_256` on the active compute backend.
    pub fn strip_lm_fwd_256(
        &self,
        input: &StripLmFwdInput<'_>,
    ) -> Result<StripLmFwdOutput, TrainError> {
        match self {
            Self::Cpu(cpu) => cpu.strip_lm_fwd_256(input),
            #[cfg(feature = "gpu-wgpu")]
            Self::Wgpu(gpu) => gpu.strip_lm_fwd_256(input),
        }
    }

    /// Evaluates 3-pass `strip_lm_adj_256` on the active compute backend.
    pub fn strip_lm_adj_256(
        &self,
        input: &StripLmAdjInput<'_>,
    ) -> Result<StripLmAdjOutput, TrainError> {
        match self {
            Self::Cpu(cpu) => cpu.strip_lm_adj_256(input),
            #[cfg(feature = "gpu-wgpu")]
            Self::Wgpu(gpu) => gpu.strip_lm_adj_256(input),
        }
    }

    /// Evaluates `strip_ds_fwd_256` on the active compute backend.
    pub fn strip_ds_fwd_256(
        &self,
        input: &StripDsFwdInput<'_>,
    ) -> Result<StripDsFwdOutput, TrainError> {
        match self {
            Self::Cpu(cpu) => cpu.strip_ds_fwd_256(input),
            #[cfg(feature = "gpu-wgpu")]
            Self::Wgpu(gpu) => gpu.strip_ds_fwd_256(input),
        }
    }

    /// Evaluates 3-pass `strip_ds_adj_256` on the active compute backend.
    pub fn strip_ds_adj_256(
        &self,
        input: &StripDsAdjInput<'_>,
    ) -> Result<StripDsAdjOutput, TrainError> {
        match self {
            Self::Cpu(cpu) => cpu.strip_ds_adj_256(input),
            #[cfg(feature = "gpu-wgpu")]
            Self::Wgpu(gpu) => gpu.strip_ds_adj_256(input),
        }
    }

    /// Evaluates `readout_downsample_256` on the active compute backend.
    pub fn readout_downsample_256(
        &self,
        input: &ReadoutDownsampleInput<'_>,
    ) -> Result<ReadoutDownsampleOutput, TrainError> {
        match self {
            Self::Cpu(cpu) => cpu.readout_downsample_256(input),
            #[cfg(feature = "gpu-wgpu")]
            Self::Wgpu(gpu) => gpu.readout_downsample_256(input),
        }
    }

    /// Evaluates integer-exact `ozaki_gram_rhs_i32` on the active compute backend.
    pub fn ozaki_gram_rhs_i32(
        &self,
        input: &OzakiGramInput<'_>,
    ) -> Result<OzakiGramOutput, TrainError> {
        match self {
            Self::Cpu(cpu) => cpu.ozaki_gram_rhs_i32(input),
            #[cfg(feature = "gpu-wgpu")]
            Self::Wgpu(gpu) => gpu.ozaki_gram_rhs_i32(input),
        }
    }

    /// Executes 2-pass batched split-64 `ozaki_gram_rhs_i32` (`<= 1.2 MiB` Ultra readback).
    pub fn ozaki_gram_rhs_split64(
        &self,
        features_col_major: &[f32],
        targets_col_major: &[f32],
        num_frames: usize,
        feature_dim: usize,
        target_channels: usize,
        col_scales: &[[f32; 2]],
    ) -> Result<OzakiSplit64Output, TrainError> {
        match self {
            Self::Cpu(cpu) => cpu.ozaki_gram_rhs_split64(
                features_col_major,
                targets_col_major,
                num_frames,
                feature_dim,
                target_channels,
                col_scales,
            ),
            #[cfg(feature = "gpu-wgpu")]
            Self::Wgpu(gpu) => gpu.ozaki_gram_rhs_split64(
                features_col_major,
                targets_col_major,
                num_frames,
                feature_dim,
                target_channels,
                col_scales,
            ),
        }
    }

    /// Reconstructs column-major packed `uplo='U'` `f64` Gram matrix and RHS vectors on host.
    pub fn reconstruct_ozaki_gram_rhs_f64(
        &self,
        output: &OzakiGramOutput,
        feature_dim: usize,
        target_channels: usize,
        col_scales: &[[f32; 2]],
    ) -> Result<(Vec<f64>, Vec<Vec<f64>>), TrainError> {
        CpuRunner::detect().reconstruct_ozaki_gram_rhs_f64(
            output,
            feature_dim,
            target_channels,
            col_scales,
        )
    }

    /// Reconstructs `0-ULP` `f64` Gram matrix (`uplo='U'`) and RHS vectors from split-64 limbs.
    pub fn reconstruct_ozaki_split64_f64(
        &self,
        output: &OzakiSplit64Output,
        feature_dim: usize,
        target_channels: usize,
        col_scales: &[[f32; 2]],
    ) -> Result<(Vec<f64>, Vec<Vec<f64>>), TrainError> {
        CpuRunner::detect().reconstruct_ozaki_split64_f64(
            output,
            feature_dim,
            target_channels,
            col_scales,
        )
    }

    /// Evaluates multi-candidate `(1, num_candidates, 1)` `inner_opt_step` on the active backend.
    pub fn inner_opt_step(&self, input: &InnerOptInput<'_>) -> Result<InnerOptOutput, TrainError> {
        match self {
            Self::Cpu(cpu) => cpu.inner_opt_step(input),
            #[cfg(feature = "gpu-wgpu")]
            Self::Wgpu(gpu) => gpu.inner_opt_step(input),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::abi::{
        COORD_TRANSFORM_FREE, INNER_OPT_MODE_LSSBROYDEN, OZAKI_PAIR_TILE_ROWS_DEFAULT,
        OzakiGramUniforms,
    };

    #[test]
    fn test_train_runner_cpu_and_auto_detect_dispatch() {
        let cpu = TrainRunner::cpu();
        assert!(matches!(
            cpu.active_backend(),
            ActiveComputeBackend::CpuSimd { .. }
        ));
        let auto = TrainRunner::auto_detect();
        assert!(!format!("{auto:?}").is_empty());
        let feats = [1.0_f32; 8];
        let scales = [[1.0_f32, 1.0_f32]; 2];
        let out = auto
            .ozaki_gram_rhs_i32(&OzakiGramInput {
                uniforms: OzakiGramUniforms {
                    num_frames: 4,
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
            })
            .unwrap();
        let (g, _) = auto
            .reconstruct_ozaki_gram_rhs_f64(&out, 2, 0, &scales)
            .unwrap();
        assert!((g[0] - 4.0).abs() <= 1.0e-5);
        let s64 = auto
            .ozaki_gram_rhs_split64(&feats, &[], 4, 2, 0, &scales)
            .unwrap();
        let (g_s64, _) = auto
            .reconstruct_ozaki_split64_f64(&s64, 2, 0, &scales)
            .unwrap();
        assert_eq!(g_s64, g);

        let opt = cpu
            .inner_opt_step(&InnerOptInput {
                uniforms: crate::abi::InnerOptUniforms {
                    num_params: 4,
                    history_m: 2,
                    step_idx: 0,
                    mode_flags: INNER_OPT_MODE_LSSBROYDEN,
                    step_size: 0.2,
                    damping_lambda: 1.0e-4,
                    min_bound_eps: 1.0e-4,
                    grad_clip_norm: 0.0,
                },
                num_candidates: 1,
                theta: &[0.5; 4],
                grad: &[0.1; 4],
                param_bounds: &[[-1.0, 1.0, 1.0, f32::from_bits(COORD_TRANSFORM_FREE)]; 4],
                lbfgs_s_y: &[[0.0; 4]; 12],
                search_dir: &[0.0; 4],
                diag_precond: None,
            })
            .unwrap();
        assert_eq!(opt.theta.len(), 4);
        assert!(
            !format!(
                "{:?}",
                TrainRunner::Cpu(CpuRunner::from_kind(BackendKind::Scalar))
            )
            .is_empty()
        );
    }

    #[test]
    fn test_train_runner_all_v5_kernel_dispatches_and_wgpu_accessors() {
        use crate::gpu::abi::{
            DS_PARAMS_VEC4_STRIDE, LM_PARAMS_VEC4_STRIDE, READOUT_DIR_CONTRACT_DOWNSAMPLE_FWD,
            READOUT_FILTER_BYPASS_1X, READOUT_PARAMS_VEC4_STRIDE, ReadoutDownsampleUniforms,
            STRIP_LM_STAGE_L0_MS_ENTRY, StripDsUniforms, StripLmUniforms, ds_param_slots,
            lm_param_slots, readout_param_slots,
        };

        let mut lm_p = [[0.0_f32; 4]; LM_PARAMS_VEC4_STRIDE];
        lm_p[lm_param_slots::G_BASE] = [0.2, 0.3, 0.4, 0.5];
        lm_p[lm_param_slots::K_BASE] = [0.8; 4];
        lm_p[lm_param_slots::C_LP] = [0.5; 4];
        lm_p[lm_param_slots::M_COL0] = [1.0, 0.0, 0.0, 0.0];
        lm_p[lm_param_slots::M_COL1] = [0.0, 1.0, 0.0, 0.0];
        lm_p[lm_param_slots::M_COL2] = [0.0, 0.0, 1.0, 0.0];
        lm_p[lm_param_slots::M_COL3] = [0.0, 0.0, 0.0, 1.0];
        lm_p[lm_param_slots::W_IN_MID] = [0.5; 4];
        lm_p[lm_param_slots::W_IN_SIDE] = [0.25; 4];
        lm_p[lm_param_slots::W_HWY_MID] = [0.2; 4];
        lm_p[lm_param_slots::W_VT_MID] = [0.1; 4];

        let mut ds_p = [[0.0_f32; 4]; DS_PARAMS_VEC4_STRIDE];
        ds_p[ds_param_slots::ALPHA] = [0.95; 4];
        ds_p[ds_param_slots::BETA_RECT] = [0.5; 4];
        ds_p[ds_param_slots::S_DRIVE] = [1.5; 4];
        ds_p[ds_param_slots::S_LIN_MIX] = [0.25; 4];

        let mut ro_p = [[0.0_f32; 4]; READOUT_PARAMS_VEC4_STRIDE];
        ro_p[readout_param_slots::W_L2_L] = [0.25; 4];
        ro_p[readout_param_slots::W_L4_L] = [0.25; 4];
        ro_p[readout_param_slots::W_L5_L] = [0.25; 4];
        ro_p[readout_param_slots::G_STRIP] = [1.0, 0.0, 0.0, 0.0];

        let n = 16_usize;
        let inp_lm = vec![[0.3_f32, -0.2, 0.1, -0.05]; n * 2];
        let up_st = vec![[0.1_f32; 4]; n * 2];
        let ortho_taps = vec![[0.1_f32; 4]; n * 4];
        let l5_taps = vec![[0.1_f32; 4]; n * 6];
        let u_lm = StripLmUniforms {
            num_frames: n as u32,
            num_tiles: 1,
            num_strips: 1,
            num_stems: 1,
            tile_start: 0,
            pass_mode: 0,
            stage_mode: STRIP_LM_STAGE_L0_MS_ENTRY,
            mode_flags: 0,
        };
        let u_ds = StripDsUniforms {
            num_frames: n as u32,
            num_tiles: 1,
            num_strips: 1,
            num_stems: 1,
            tile_start: 0,
            pass_mode: 0,
            mode_flags: 0,
            _pad0: 0,
        };
        let u_ro = ReadoutDownsampleUniforms {
            num_core_frames: n as u32,
            num_out_frames: n as u32,
            num_strips: 1,
            num_stems: 1,
            dir_mode: READOUT_DIR_CONTRACT_DOWNSAMPLE_FWD,
            filter_mode: READOUT_FILTER_BYPASS_1X,
            mode_flags: 0,
            feature_dim: 28,
        };

        for runner in [TrainRunner::cpu(), TrainRunner::auto_detect()] {
            let _ = runner.active_backend();
            let lm_f = runner
                .strip_lm_fwd_256(&StripLmFwdInput {
                    uniforms: u_lm,
                    inputs: &inp_lm,
                    mod_inputs: &[],
                    stage_params: &lm_p,
                    init_checkpoints: None,
                })
                .unwrap();
            let lm_a = runner
                .strip_lm_adj_256(&StripLmAdjInput {
                    uniforms: u_lm,
                    inputs: &inp_lm,
                    mod_inputs: &[],
                    stage_params: &lm_p,
                    tile_checkpoints: &lm_f.tile_checkpoints,
                    upstream_adjs: &up_st,
                    exit_state_adjs: None,
                })
                .unwrap();
            assert_eq!(lm_a.downstream_adjs.len(), n * 2);

            let ds_f = runner
                .strip_ds_fwd_256(&StripDsFwdInput {
                    uniforms: u_ds,
                    inputs: &lm_f.outputs,
                    p_carrier: &[],
                    cell_params: &ds_p,
                    init_checkpoints: None,
                })
                .unwrap();
            let up_ds = vec![[0.1_f32; 4]; n * 4];
            let ds_a = runner
                .strip_ds_adj_256(&StripDsAdjInput {
                    uniforms: u_ds,
                    inputs: &lm_f.outputs,
                    p_carrier: &[],
                    cell_params: &ds_p,
                    tile_checkpoints: &ds_f.tile_checkpoints,
                    upstream_adjs: &up_ds,
                    exit_boundary_adjs: None,
                })
                .unwrap();
            assert_eq!(ds_a.downstream_adjs.len(), n * 2);

            let ro_f = runner
                .readout_downsample_256(&ReadoutDownsampleInput {
                    uniforms: u_ro,
                    l2_taps: &ortho_taps,
                    l4_taps: &ortho_taps,
                    l5_taps: &l5_taps,
                    readout_params: &ro_p,
                    dry_or_upstream_adj: &[],
                })
                .unwrap();
            assert_eq!(ro_f.primary_out.len(), n * 2);
        }

        #[cfg(feature = "gpu-wgpu")]
        if let Ok(gpu) = WgpuRunner::try_new() {
            let wrapped = WgpuRunner::with_arena(crate::gpu::SharedGpuRef::clone(gpu.arena()));
            assert_eq!(wrapped.arena_allocated_bytes(), gpu.arena_allocated_bytes());
            let feats = [1.0_f32; 8];
            let scales = [[1.0_f32, 1.0_f32]; 2];
            let raw = wrapped
                .ozaki_gram_rhs_i32(&OzakiGramInput {
                    uniforms: OzakiGramUniforms {
                        num_frames: 4,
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
                })
                .unwrap();
            let (g_raw, _) = wrapped
                .reconstruct_ozaki_gram_rhs_f64(&raw, 2, 0, &scales)
                .unwrap();
            let s64 = wrapped
                .ozaki_gram_rhs_split64(&feats, &[], 4, 2, 0, &scales)
                .unwrap();
            let (g_s64, _) = wrapped
                .reconstruct_ozaki_split64_f64(&s64, 2, 0, &scales)
                .unwrap();
            assert_eq!(g_raw, g_s64);
            assert!(wrapped.arena_allocated_bytes() > 0);
            let _ =
                WgpuRunner::with_budget_profile(crate::planner::MemoryBudgetProfile::BrowserWebGpu);
        }
    }
}
