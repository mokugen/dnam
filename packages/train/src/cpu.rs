//! Deterministic CPU compute runner (`CpuRunner`) executing SONA v5.0 32-bit compute kernels
//! (`ADR-0030`, `ref[train.pipeline.webgpu-scans-and-ozaki]`,
//! `ref[train.pipeline.isomorphism-parity]`).

pub mod ozaki_and_opt;

#[cfg(not(target_arch = "wasm32"))]
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::error::TrainError;
use crate::math::{BackendKind, detect_best_backend};
use crate::runner::types::{
    InnerOptInput, InnerOptOutput, OzakiGramInput, OzakiGramOutput, OzakiSplit64Output,
};

#[cfg(not(target_arch = "wasm32"))]
static PARALLEL_OUTER_DEPTH: AtomicUsize = AtomicUsize::new(0);

/// Returns `true` when inner parallel worker pools are permitted (not nested inside an outer pool).
#[cfg(not(target_arch = "wasm32"))]
#[inline]
pub(crate) fn inner_quad_threads_allowed() -> bool {
    PARALLEL_OUTER_DEPTH.load(Ordering::Relaxed) == 0
}

/// RAII guard suppressing nested inner worker thread spawns while an outer parallel scope runs.
#[cfg(all(not(target_arch = "wasm32"), test))]
pub(crate) struct ParallelTierGuard;

#[cfg(all(not(target_arch = "wasm32"), test))]
impl Drop for ParallelTierGuard {
    fn drop(&mut self) {
        PARALLEL_OUTER_DEPTH.fetch_sub(1, Ordering::Relaxed);
    }
}

/// Enters an outer parallel scope, preventing inner Ozaki/strip kernels from oversubscribing threads.
#[cfg(all(not(target_arch = "wasm32"), test))]
#[must_use]
pub(crate) fn enter_parallel_tier() -> ParallelTierGuard {
    PARALLEL_OUTER_DEPTH.fetch_add(1, Ordering::Relaxed);
    ParallelTierGuard
}

/// Deterministic host CPU implementation of SONA v5.0 training compute kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CpuRunner {
    backend_kind: BackendKind,
}

impl CpuRunner {
    /// Constructs a [`CpuRunner`] pinned to the fastest host CPU SIMD [`BackendKind`].
    #[inline]
    #[must_use]
    pub fn detect() -> Self {
        Self {
            backend_kind: detect_best_backend(),
        }
    }

    /// Constructs a [`CpuRunner`] targeting the portable scalar backend.
    #[inline]
    #[must_use]
    pub const fn scalar() -> Self {
        Self {
            backend_kind: BackendKind::Scalar,
        }
    }

    /// Constructs a [`CpuRunner`] targeting an explicit [`BackendKind`].
    #[inline]
    #[must_use]
    pub const fn from_kind(backend_kind: BackendKind) -> Self {
        Self { backend_kind }
    }

    /// Returns the underlying host [`BackendKind`].
    #[inline]
    #[must_use]
    pub const fn backend_kind(self) -> BackendKind {
        self.backend_kind
    }

    /// Evaluates integer-exact `ozaki_gram_rhs_i32` deterministically on CPU.
    pub fn ozaki_gram_rhs_i32(
        &self,
        input: &OzakiGramInput<'_>,
    ) -> Result<OzakiGramOutput, TrainError> {
        ozaki_and_opt::run_ozaki_gram_rhs_i32_cpu(input)
    }

    /// Evaluates full 2-pass split-64 `ozaki_gram_rhs_i32` deterministically on CPU.
    pub fn ozaki_gram_rhs_split64(
        &self,
        features_col_major: &[f32],
        targets_col_major: &[f32],
        num_frames: usize,
        feature_dim: usize,
        target_channels: usize,
        col_scales: &[[f32; 2]],
    ) -> Result<OzakiSplit64Output, TrainError> {
        ozaki_and_opt::run_ozaki_gram_rhs_split64_cpu(
            features_col_major,
            targets_col_major,
            num_frames,
            feature_dim,
            target_channels,
            col_scales,
        )
    }

    /// Reconstructs `uplo='U'` `f64` Gram + RHS totals from `ozaki_buckets`.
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

    /// Reconstructs `0-ULP` `f64` Gram + RHS totals directly from split-64 limb output.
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

    /// Evaluates multi-candidate `(1, num_candidates, 1)` `inner_opt_step` on CPU.
    pub fn inner_opt_step(&self, input: &InnerOptInput<'_>) -> Result<InnerOptOutput, TrainError> {
        ozaki_and_opt::run_inner_opt_step_cpu(input)
    }
}
