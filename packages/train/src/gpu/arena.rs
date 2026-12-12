//! Grow-only persistent `wgpu::Buffer` arena (`GpuTrainArena`) enforcing `<= 128 MiB` storage
//! binding caps and profile total-memory ceilings across SONA v5.0 compute kernels
//! (`ADR-0030`, `ref[train.pipeline.webgpu-scans-and-ozaki]`).

mod kernels;
mod pass;
mod state;

use core::fmt;
use std::sync::Mutex;

use super::SharedGpuRef;
use super::abi::{OZAKI_SPLIT64_WORDS_PER_PAIR, OZAKI_WORDS_PER_PAIR};
use super::context::WgpuContext;
use crate::error::TrainError;
use crate::planner::MemoryBudgetProfile;
use crate::runner::types::{
    InnerOptInput, InnerOptOutput, OzakiGramInput, OzakiGramOutput, OzakiSplit64Output,
    ReadoutDownsampleInput, ReadoutDownsampleOutput, StripDsAdjInput, StripDsAdjOutput,
    StripDsFwdInput, StripDsFwdOutput, StripLmAdjInput, StripLmAdjOutput, StripLmFwdInput,
    StripLmFwdOutput,
};
use pass::{aligned_upload, create_and_record_pass, encode_readback_copy, finish_readbacks};
use state::{ArenaLimits, ArenaSlot, ArenaState};

/// Persistent GPU compute buffer arena bound to one shared or dedicated [`WgpuContext`].
pub struct GpuTrainArena {
    ctx: SharedGpuRef<WgpuContext>,
    state: Mutex<ArenaState>,
}

impl fmt::Debug for GpuTrainArena {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GpuTrainArena")
            .field("allocated_bytes", &self.allocated_bytes())
            .field("total_budget_bytes", &self.total_budget_bytes())
            .finish_non_exhaustive()
    }
}

impl GpuTrainArena {
    /// Creates a [`GpuTrainArena`] with [`MemoryBudgetProfile::DesktopCapsule`] total budget (`512 MiB`).
    #[must_use]
    pub fn new(ctx: SharedGpuRef<WgpuContext>) -> Self {
        Self::with_budget_profile(ctx, MemoryBudgetProfile::DesktopCapsule)
    }

    /// Creates a [`GpuTrainArena`] enforcing the given [`MemoryBudgetProfile`] ceiling.
    #[must_use]
    pub fn with_budget_profile(
        ctx: SharedGpuRef<WgpuContext>,
        profile: MemoryBudgetProfile,
    ) -> Self {
        let (total_budget, _) = profile.limits();
        Self {
            ctx,
            state: Mutex::new(ArenaState::new(total_budget)),
        }
    }

    /// Borrows the underlying [`WgpuContext`].
    #[inline]
    #[must_use]
    pub const fn context(&self) -> &SharedGpuRef<WgpuContext> {
        &self.ctx
    }

    fn lock_state(&self) -> std::sync::MutexGuard<'_, ArenaState> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Returns total bytes currently retained in GPU storage + readback staging buffers.
    #[must_use]
    pub fn allocated_bytes(&self) -> u64 {
        self.lock_state().allocated_bytes
    }

    /// Returns the configured total arena budget ceiling in bytes.
    #[must_use]
    pub fn total_budget_bytes(&self) -> u64 {
        self.lock_state().total_budget_bytes
    }

    /// Executes `strip_lm_fwd_256` using persistent arena buffers.
    pub fn strip_lm_fwd_256(
        &self,
        input: &StripLmFwdInput<'_>,
    ) -> Result<StripLmFwdOutput, TrainError> {
        kernels::strip_lm_fwd_256(self, input)
    }

    /// Executes 3-pass `strip_lm_adj_256` using persistent arena buffers.
    pub fn strip_lm_adj_256(
        &self,
        input: &StripLmAdjInput<'_>,
    ) -> Result<StripLmAdjOutput, TrainError> {
        kernels::strip_lm_adj_256(self, input)
    }

    /// Executes `strip_ds_fwd_256` using persistent arena buffers.
    pub fn strip_ds_fwd_256(
        &self,
        input: &StripDsFwdInput<'_>,
    ) -> Result<StripDsFwdOutput, TrainError> {
        kernels::strip_ds_fwd_256(self, input)
    }

    /// Executes 3-pass `strip_ds_adj_256` using persistent arena buffers.
    pub fn strip_ds_adj_256(
        &self,
        input: &StripDsAdjInput<'_>,
    ) -> Result<StripDsAdjOutput, TrainError> {
        kernels::strip_ds_adj_256(self, input)
    }

    /// Executes `readout_downsample_256` using persistent arena buffers.
    pub fn readout_downsample_256(
        &self,
        input: &ReadoutDownsampleInput<'_>,
    ) -> Result<ReadoutDownsampleOutput, TrainError> {
        kernels::readout_downsample_256(self, input)
    }

    /// Executes raw pass-0 / pass-1 `ozaki_gram_rhs_i32` using persistent arena buffers.
    pub fn ozaki_gram_rhs_i32(
        &self,
        input: &OzakiGramInput<'_>,
    ) -> Result<OzakiGramOutput, TrainError> {
        kernels::ozaki_gram_rhs_i32(self, input)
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
        kernels::ozaki_gram_rhs_split64(
            self,
            features_col_major,
            targets_col_major,
            num_frames,
            feature_dim,
            target_channels,
            col_scales,
        )
    }

    /// Executes multi-candidate `(1, num_candidates, 1)` `inner_opt_step` using persistent arena buffers.
    pub fn inner_opt_step(&self, input: &InnerOptInput<'_>) -> Result<InnerOptOutput, TrainError> {
        kernels::inner_opt_step(self, input)
    }
}

const _: () = assert!(OZAKI_WORDS_PER_PAIR == 6 && OZAKI_SPLIT64_WORDS_PER_PAIR == 4);
