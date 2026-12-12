//! Shared kernel I/O bundle types consumed identically by [`crate::cpu::CpuRunner`] and
//! `WgpuRunner` (`ADR-0030`, `ref[train.pipeline.webgpu-scans-and-ozaki]`).

use crate::gpu::abi::{InnerOptUniforms, OzakiGramUniforms};

/// Shared input bundle for `ozaki_gram_rhs_i32`.
#[derive(Clone, Debug)]
pub struct OzakiGramInput<'a> {
    /// Matrix dimensions and chunking metadata.
    pub uniforms: OzakiGramUniforms,
    /// Column-major feature matrix `features[col * num_frames + t]` (`feature_dim * num_frames`).
    pub features: &'a [f32],
    /// Column-major target matrix `targets[ch * num_frames + t]` (`target_channels * num_frames`; pass `&[]` if `target_channels == 0`).
    pub targets: &'a [f32],
    /// Per-column scale pairs `[max_abs_or_scale, inv_scale]` (`feature_dim + target_channels`).
    pub col_scales: &'a [[f32; 2]],
    /// Optional pre-filled `ozaki_buckets` buffer (used to verify sentinel preservation when `target_channels == 0`).
    pub seed_buckets: Option<&'a [i32]>,
}

/// Output `i32` Ozaki accumulators produced by `ozaki_gram_rhs_i32`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OzakiGramOutput {
    /// Flat `i32` buffer containing leading split-64 region (`num_pairs * 4`) followed by chunk buckets.
    pub ozaki_buckets: Vec<i32>,
    /// Number of chunk tiles along `num_frames`.
    pub num_chunks: usize,
    /// Effective dispatched pair count.
    pub num_pairs: usize,
}

/// Compact split-64 Ozaki result containing only `4 × u32` limbs `[hi_lo, hi_hi, lo_lo, lo_hi]` per pair.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OzakiSplit64Output {
    /// Packed split-64 words `[hi_lo, hi_hi, lo_lo, lo_hi]` per pair (`num_pairs * 4`).
    pub split64_words: Vec<u32>,
    /// Active pair count (`gram_pairs + feature_dim * target_channels`).
    pub num_pairs: usize,
}

/// Shared input bundle for multi-candidate `inner_opt_step`.
#[derive(Clone, Debug)]
pub struct InnerOptInput<'a> {
    /// Step index, L-SSBroyden history `m <= 32`, mode flags, step size, damping, margin, clip norm.
    pub uniforms: InnerOptUniforms,
    /// Number of parallel candidates dispatched across `(1, num_candidates, 1)`.
    pub num_candidates: usize,
    /// Current unconstrained parameter vectors (`num_candidates * num_params`).
    pub theta: &'a [f32],
    /// Current objective gradients (`num_candidates * num_params`).
    pub grad: &'a [f32],
    /// Packed `[lo, hi, scale_s, f32::from_bits(packed_meta)]` per parameter (`num_params`).
    pub param_bounds: &'a [[f32; 4]],
    /// Optimizer state: L-SSBroyden `(s, y)` pairs (`num_candidates * (history_m + 1) * num_params`) or AdamW `[m, v, u_shadow, g]`.
    pub lbfgs_s_y: &'a [[f32; 4]],
    /// Search direction / last step delta (`num_candidates * num_params`).
    pub search_dir: &'a [f32],
    /// Optional per-parameter diagonal `H_0` preconditioner (`num_params`) enabled by `INNER_OPT_MODE_DIAG_PRECOND`.
    pub diag_precond: Option<&'a [f32]>,
}

/// Updated optimization state emitted by `inner_opt_step`.
#[derive(Clone, Debug, PartialEq)]
pub struct InnerOptOutput {
    /// Updated clamped parameter vector (`num_params`).
    pub theta: Vec<f32>,
    /// Updated L-BFGS history buffer `(history_m + 1) * num_params`.
    pub lbfgs_s_y: Vec<[f32; 4]>,
    /// Updated or preserved search direction (`num_params`).
    pub search_dir: Vec<f32>,
}
