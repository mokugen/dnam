//! Native `wgpu 30.0.2` implementations of SONA v5.0 compute kernels, persistent
//! [`GpuTrainArena`] buffer pooling, and 2-pass split-64 Ozaki reductions
//! (`ADR-0030`, `ref[train.pipeline.webgpu-scans-and-ozaki]`).

#[cfg(target_arch = "wasm32")]
use std::cell::OnceCell;
#[cfg(not(target_arch = "wasm32"))]
use std::sync::OnceLock;

use super::SharedGpuRef;
use super::arena::GpuTrainArena;
use super::context::WgpuContext;
use super::shaders::ShaderVariant;
use crate::cpu::ozaki_and_opt;
use crate::error::TrainError;
use crate::planner::MemoryBudgetProfile;
use crate::runner::types::{
    InnerOptInput, InnerOptOutput, OzakiGramInput, OzakiGramOutput, OzakiSplit64Output,
    ReadoutDownsampleInput, ReadoutDownsampleOutput, StripDsAdjInput, StripDsAdjOutput,
    StripDsFwdInput, StripDsFwdOutput, StripLmAdjInput, StripLmAdjOutput, StripLmFwdInput,
    StripLmFwdOutput,
};

#[cfg(not(target_arch = "wasm32"))]
static SHARED_WGPU_ARENA: OnceLock<Result<SharedGpuRef<GpuTrainArena>, &'static str>> =
    OnceLock::new();

#[cfg(target_arch = "wasm32")]
thread_local! {
    static SHARED_WGPU_ARENA: OnceCell<Result<SharedGpuRef<GpuTrainArena>, &'static str>> =
        const { OnceCell::new() };
}

/// Native `wgpu` compute kernel runner delegating to a persistent [`GpuTrainArena`].
#[derive(Clone, Debug)]
pub struct WgpuRunner {
    arena: SharedGpuRef<GpuTrainArena>,
}

impl WgpuRunner {
    /// Returns a [`WgpuRunner`] backed by the process-wide cached [`WgpuContext`] and [`GpuTrainArena`].
    pub fn try_shared() -> Result<Self, TrainError> {
        let init = || match WgpuContext::shared_or_init() {
            Ok(ctx) => Ok(SharedGpuRef::new(GpuTrainArena::new(ctx))),
            Err(TrainError::GpuUnavailable(msg)) => Err(msg),
            Err(_) => Err("wgpu shared arena initialization failed"),
        };
        let to_result = |cached: &Result<SharedGpuRef<GpuTrainArena>, &'static str>| match cached {
            Ok(arena) => Ok(Self {
                arena: SharedGpuRef::clone(arena),
            }),
            Err(msg) => Err(TrainError::GpuUnavailable(msg)),
        };
        #[cfg(not(target_arch = "wasm32"))]
        {
            to_result(SHARED_WGPU_ARENA.get_or_init(init))
        }
        #[cfg(target_arch = "wasm32")]
        {
            SHARED_WGPU_ARENA.with(|cell| to_result(cell.get_or_init(init)))
        }
    }

    /// Initializes a dedicated [`WgpuRunner`] with automatic `Subgroups -> Portable` probe selection.
    pub fn try_new() -> Result<Self, TrainError> {
        Ok(Self {
            arena: SharedGpuRef::new(GpuTrainArena::new(SharedGpuRef::new(
                WgpuContext::try_new()?
            ))),
        })
    }

    /// Initializes a dedicated [`WgpuRunner`] pinned to an explicit [`ShaderVariant`].
    pub fn try_new_with_variant(variant: ShaderVariant) -> Result<Self, TrainError> {
        Ok(Self {
            arena: SharedGpuRef::new(GpuTrainArena::new(SharedGpuRef::new(
                WgpuContext::try_new_with_variant(variant)?,
            ))),
        })
    }

    /// Initializes a dedicated [`WgpuRunner`] bounded by a specific [`MemoryBudgetProfile`].
    pub fn with_budget_profile(profile: MemoryBudgetProfile) -> Result<Self, TrainError> {
        Ok(Self {
            arena: SharedGpuRef::new(GpuTrainArena::with_budget_profile(
                SharedGpuRef::new(WgpuContext::try_new()?),
                profile,
            )),
        })
    }

    /// Wraps an existing shared [`GpuTrainArena`].
    #[inline]
    #[must_use]
    pub const fn with_arena(arena: SharedGpuRef<GpuTrainArena>) -> Self {
        Self { arena }
    }

    /// Borrows the underlying [`WgpuContext`].
    #[inline]
    #[must_use]
    pub fn context(&self) -> &WgpuContext {
        self.arena.context()
    }

    /// Borrows the underlying persistent [`GpuTrainArena`].
    #[inline]
    #[must_use]
    pub const fn arena(&self) -> &SharedGpuRef<GpuTrainArena> {
        &self.arena
    }

    /// Returns total GPU bytes currently allocated inside the persistent arena.
    #[inline]
    #[must_use]
    pub fn arena_allocated_bytes(&self) -> u64 {
        self.arena.allocated_bytes()
    }

    /// Dispatches `strip_lm_fwd_256` on GPU via the persistent arena.
    pub fn strip_lm_fwd_256(
        &self,
        input: &StripLmFwdInput<'_>,
    ) -> Result<StripLmFwdOutput, TrainError> {
        self.arena.strip_lm_fwd_256(input)
    }

    /// Dispatches 3-pass `strip_lm_adj_256` on GPU via the persistent arena.
    pub fn strip_lm_adj_256(
        &self,
        input: &StripLmAdjInput<'_>,
    ) -> Result<StripLmAdjOutput, TrainError> {
        self.arena.strip_lm_adj_256(input)
    }

    /// Dispatches `strip_ds_fwd_256` on GPU via the persistent arena.
    pub fn strip_ds_fwd_256(
        &self,
        input: &StripDsFwdInput<'_>,
    ) -> Result<StripDsFwdOutput, TrainError> {
        self.arena.strip_ds_fwd_256(input)
    }

    /// Dispatches 3-pass `strip_ds_adj_256` on GPU via the persistent arena.
    pub fn strip_ds_adj_256(
        &self,
        input: &StripDsAdjInput<'_>,
    ) -> Result<StripDsAdjOutput, TrainError> {
        self.arena.strip_ds_adj_256(input)
    }

    /// Dispatches `readout_downsample_256` on GPU via the persistent arena.
    pub fn readout_downsample_256(
        &self,
        input: &ReadoutDownsampleInput<'_>,
    ) -> Result<ReadoutDownsampleOutput, TrainError> {
        self.arena.readout_downsample_256(input)
    }

    /// Dispatches raw pass-0 / pass-1 `ozaki_gram_rhs_i32` on GPU via the persistent arena.
    pub fn ozaki_gram_rhs_i32(
        &self,
        input: &OzakiGramInput<'_>,
    ) -> Result<OzakiGramOutput, TrainError> {
        self.arena.ozaki_gram_rhs_i32(input)
    }

    /// Reconstructs column-major packed `uplo='U'` `f64` Gram matrix and RHS vectors on host.
    pub fn reconstruct_ozaki_gram_rhs_f64(
        &self,
        output: &OzakiGramOutput,
        feature_dim: usize,
        target_channels: usize,
        col_scales: &[[f32; 2]],
    ) -> Result<(Vec<f64>, Vec<Vec<f64>>), TrainError> {
        ozaki_and_opt::reconstruct_ozaki_gram_rhs_f64(
            output,
            feature_dim,
            target_channels,
            col_scales,
        )
    }

    /// Reconstructs `0-ULP` `f64` Gram matrix and RHS vectors from split-64 limbs on host.
    pub fn reconstruct_ozaki_split64_f64(
        &self,
        output: &OzakiSplit64Output,
        feature_dim: usize,
        target_channels: usize,
        col_scales: &[[f32; 2]],
    ) -> Result<(Vec<f64>, Vec<Vec<f64>>), TrainError> {
        ozaki_and_opt::reconstruct_ozaki_split64_f64(
            output,
            feature_dim,
            target_channels,
            col_scales,
        )
    }

    /// Executes full 2-pass batched split-64 `ozaki_gram_rhs_i32` reading back `<= 1.2 MiB`.
    pub fn ozaki_gram_rhs_split64(
        &self,
        features_col_major: &[f32],
        targets_col_major: &[f32],
        num_frames: usize,
        feature_dim: usize,
        target_channels: usize,
        col_scales: &[[f32; 2]],
    ) -> Result<OzakiSplit64Output, TrainError> {
        self.arena.ozaki_gram_rhs_split64(
            features_col_major,
            targets_col_major,
            num_frames,
            feature_dim,
            target_channels,
            col_scales,
        )
    }

    /// Dispatches multi-candidate `(1, num_candidates, 1)` `inner_opt_step` on GPU via the persistent arena.
    pub fn inner_opt_step(&self, input: &InnerOptInput<'_>) -> Result<InnerOptOutput, TrainError> {
        self.arena.inner_opt_step(input)
    }
}
