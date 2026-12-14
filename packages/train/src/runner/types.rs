//! Shared kernel I/O bundle types consumed identically by [`crate::cpu::CpuRunner`] and
//! `WgpuRunner` (`ADR-0030`, `ref[train.pipeline.webgpu-scans-and-ozaki]`).

use crate::gpu::abi::{
    InnerOptUniforms, OzakiGramUniforms, ReadoutDownsampleUniforms, StripDsUniforms,
    StripLmUniforms,
};

/// Shared input bundle for `strip_lm_fwd_256`.
#[derive(Clone, Debug)]
pub struct StripLmFwdInput<'a> {
    /// Frame, tile, strip, stem, stage, and feature flags.
    pub uniforms: StripLmUniforms,
    /// Stage input buffer (`num_stems * num_frames * ch_stride` for `L0_MS_ENTRY`, or
    /// `total_ss * num_frames * ch_stride` for `CELL_LM` / `L5_TERMINAL`).
    pub inputs: &'a [[f32; 4]],
    /// Audio-rate LTV modulation buffer `(e_l, [e_r], p_l, [p_r])` when `HAS_MOD_INPUTS` is set.
    pub mod_inputs: &'a [[f32; 4]],
    /// Per-`(stem, strip)` packed `20 x Vec4` parameters (`total_ss * 20`).
    pub stage_params: &'a [[f32; 4]],
    /// Optional initial tile checkpoints (`total_ss * (num_tiles + 1) * 4`, zero-initialized if `None`).
    pub init_checkpoints: Option<&'a [[f32; 4]]>,
}

/// Output buffers produced by `strip_lm_fwd_256`.
#[derive(Clone, Debug, PartialEq)]
pub struct StripLmFwdOutput {
    /// Tile-boundary state checkpoints `[s1_l, s2_l, s1_r, s2_r]` (`total_ss * (num_tiles + 1) * 4`).
    pub tile_checkpoints: Vec<[f32; 4]>,
    /// Primary stage output (`ch_stride` for `L0_MS_ENTRY`/`CELL_LM`, or `l5_taps_stride` `[LP, BP, HP]` for `L5_TERMINAL`).
    pub outputs: Vec<[f32; 4]>,
    /// Auxiliary output (`EMIT_ORTHO_TAPS` `[LP, BP]` taps at `L_2` and `L_4`).
    pub aux_outputs: Vec<[f32; 4]>,
}

/// Shared input bundle for 3-pass `strip_lm_adj_256`.
#[derive(Clone, Debug)]
pub struct StripLmAdjInput<'a> {
    /// Frame, tile, strip, stem, stage, and feature flags (`num_tiles <= 256`).
    pub uniforms: StripLmUniforms,
    /// Forward stage inputs matching [`StripLmFwdInput::inputs`].
    pub inputs: &'a [[f32; 4]],
    /// Forward audio-rate LTV modulation inputs matching [`StripLmFwdInput::mod_inputs`].
    pub mod_inputs: &'a [[f32; 4]],
    /// Per-`(stem, strip)` packed `20 x Vec4` stage parameters (`total_ss * 20`).
    pub stage_params: &'a [[f32; 4]],
    /// Forward tile-boundary state checkpoints produced by `strip_lm_fwd_256`.
    pub tile_checkpoints: &'a [[f32; 4]],
    /// Upstream adjoints matching the stage output layout (concatenated with `[LP, BP]` aux adjoints
    /// when `EMIT_ORTHO_TAPS` is active).
    pub upstream_adjs: &'a [[f32; 4]],
    /// Optional exit-boundary state adjoints `[adj_s1_l, adj_s2_l, adj_s1_r, adj_s2_r]` per
    /// `(stem, strip)` (`total_ss * 4`, zero if `None`).
    pub exit_state_adjs: Option<&'a [[f32; 4]]>,
}

/// Output buffers produced by 3-pass `strip_lm_adj_256`.
#[derive(Clone, Debug, PartialEq)]
pub struct StripLmAdjOutput {
    /// Downstream input adjoints (followed by modulation adjoints when `HAS_MOD_INPUTS` is set).
    pub downstream_adjs: Vec<[f32; 4]>,
    /// Per-tile reduced parameter gradients (`total_ss * num_tiles * 20`).
    pub param_grads: Vec<[f32; 4]>,
    /// Entry-boundary state adjoints `[adj_s1_l, adj_s2_l, adj_s1_r, adj_s2_r]` (`total_ss * 4`).
    pub entry_state_adjs: Vec<[f32; 4]>,
}

/// Shared input bundle for `strip_ds_fwd_256`.
#[derive(Clone, Debug)]
pub struct StripDsFwdInput<'a> {
    /// Frame, tile, strip, stem, and mode flags (`MONO_4LANE`, `MASTER_4X`, `HAS_P_CARRIER`).
    pub uniforms: StripDsUniforms,
    /// Per-`(stem, strip)` input signal `u` (`total_ss * num_frames * ch_stride`).
    pub inputs: &'a [[f32; 4]],
    /// Optional pooled `P` carrier AM input (`total_ss * num_frames * ch_stride` when `HAS_P_CARRIER`).
    pub p_carrier: &'a [[f32; 4]],
    /// Per-`(stem, strip)` packed `16 x Vec4` `D + S` cell parameters (`total_ss * 16`).
    pub cell_params: &'a [[f32; 4]],
    /// Optional initial tile checkpoints (`total_ss * (num_tiles + 1) * 8`, zero-initialized if `None`).
    pub init_checkpoints: Option<&'a [[f32; 4]]>,
}

/// Output buffers produced by `strip_ds_fwd_256`.
#[derive(Clone, Debug, PartialEq)]
pub struct StripDsFwdOutput {
    /// Tile-boundary checkpoints `[e_l, e_r, r_l, r_r, d_l, d_r, nl_l, nl_r]` (`total_ss * (num_tiles + 1) * 8`).
    pub tile_checkpoints: Vec<[f32; 4]>,
    /// Atom `S` shaped output `y_s` (`total_ss * num_frames * ch_stride`).
    pub y_s_outputs: Vec<[f32; 4]>,
    /// Atom `D` envelope trajectory `e` (`total_ss * num_frames * ch_stride`).
    pub e_outputs: Vec<[f32; 4]>,
}

/// Shared input bundle for 3-pass `strip_ds_adj_256`.
#[derive(Clone, Debug)]
pub struct StripDsAdjInput<'a> {
    /// Frame, tile, strip, stem, and mode flags (`num_tiles <= 256`).
    pub uniforms: StripDsUniforms,
    /// Forward input signal `u` (`total_ss * num_frames * ch_stride`).
    pub inputs: &'a [[f32; 4]],
    /// Forward pooled `P` carrier input (`total_ss * num_frames * ch_stride` when `HAS_P_CARRIER`).
    pub p_carrier: &'a [[f32; 4]],
    /// Per-`(stem, strip)` packed `16 x Vec4` `D + S` parameters (`total_ss * 16`).
    pub cell_params: &'a [[f32; 4]],
    /// Forward tile checkpoints produced by `strip_ds_fwd_256`.
    pub tile_checkpoints: &'a [[f32; 4]],
    /// Concatenated upstream adjoints `[adj_y_s, adj_e_local]` (`2 * total_ss * num_frames * ch_stride`).
    pub upstream_adjs: &'a [[f32; 4]],
    /// Optional wave-exit boundary adjoints `[adj_e_l, adj_e_r, adj_r_l, adj_r_r, adj_d_l, adj_d_r]`
    /// per `(stem, strip)` (`total_ss * 6`, zero if `None`).
    pub exit_boundary_adjs: Option<&'a [[f32; 4]]>,
}

/// Output buffers produced by 3-pass `strip_ds_adj_256`.
#[derive(Clone, Debug, PartialEq)]
pub struct StripDsAdjOutput {
    /// Downstream adjoints `[adj_u]` (plus `[adj_p]` when `HAS_P_CARRIER` is set).
    pub downstream_adjs: Vec<[f32; 4]>,
    /// Per-tile reduced `D + S` parameter gradients (`total_ss * num_tiles * 16`).
    pub param_grads: Vec<[f32; 4]>,
    /// Wave-entry boundary adjoints `[adj_e_l, adj_e_r, adj_r_l, adj_r_r, adj_d_l, adj_d_r]` (`total_ss * 6`).
    pub entry_boundary_adjs: Vec<[f32; 4]>,
}

/// Shared input bundle for `readout_downsample_256`.
#[derive(Clone, Debug)]
pub struct ReadoutDownsampleInput<'a> {
    /// Core/output frame counts, strip/stem counts, direction mode, filter mode, and flags.
    pub uniforms: ReadoutDownsampleUniforms,
    /// Orthogonal `[LP, BP]` taps emitted at `L_2` (`total_ss * num_core_frames * ortho_taps_stride`).
    pub l2_taps: &'a [[f32; 4]],
    /// Orthogonal `[LP, BP]` taps emitted at `L_4` (`total_ss * num_core_frames * ortho_taps_stride`).
    pub l4_taps: &'a [[f32; 4]],
    /// Orthogonal `[LP, BP, HP]` taps emitted at `L_5` (`total_ss * num_core_frames * l5_taps_stride`).
    pub l5_taps: &'a [[f32; 4]],
    /// Per-`(stem, strip)` packed `16 x Vec4` readout weights (`0..7` `W_ro_L`, `7..14` `W_ro_R`,
    /// `14.x = g_strip`; may be empty for `READOUT_DIR_ASSEMBLE_PHI`).
    pub readout_params: &'a [[f32; 4]],
    /// Dry stereo audio (`num_stems * num_core_frames`, `ASSEMBLE_PHI` with `INCLUDE_DRY_G_DI`)
    /// or upstream host-rate adjoints (`num_stems * num_out_frames [+ num_stems * num_core_frames]`,
    /// `DOWNSAMPLE_CONTRACT_ADJ`).
    pub dry_or_upstream_adj: &'a [[f32; 4]],
}

/// Output buffers produced by `readout_downsample_256`.
#[derive(Clone, Debug, PartialEq)]
pub struct ReadoutDownsampleOutput {
    /// Primary `f32` output:
    /// - `ASSEMBLE_PHI`: column-major `Phi` (`num_stems * ch_planes * feature_dim * num_out_frames`).
    /// - `CONTRACT_DOWNSAMPLE_FWD`: decimated audio (`num_stems * num_out_frames * (1 or 2)`).
    /// - `DOWNSAMPLE_CONTRACT_ADJ`: concatenated flattened `[dL/dL_2, dL/dL_4]` taps
    ///   (`2 * total_ss * num_core_frames * ortho_taps_stride * 4`).
    pub primary_out: Vec<f32>,
    /// Pre-downsampled core-rate `s_core` (`num_stems * num_core_frames` when `EMIT_S_CORE` is set in
    /// `FWD` mode) or `dL/dL_5` orthogonal tap adjoints (`total_ss * num_core_frames * l5_taps_stride`
    /// in `ADJ` mode; otherwise empty).
    pub s_core_or_l5_adj_out: Vec<[f32; 4]>,
    /// Per-tile reduced readout weight + `g_strip` gradients (`total_ss * num_core_tiles * 16` in `ADJ` mode, else empty).
    pub weight_grads: Vec<[f32; 4]>,
}

/// Reduces per-tile `Vec4` parameter gradients (`total_ss * num_tiles * stride`) in canonical tile
/// order `0..num_tiles` into `total_ss * stride` total gradients.
#[must_use]
pub fn reduce_tile_param_grads(
    tile_grads: &[[f32; 4]],
    total_ss: usize,
    num_tiles: usize,
    stride: usize,
) -> Vec<[f32; 4]> {
    let mut out = vec![[0.0_f32; 4]; total_ss * stride];
    for ss in 0..total_ss {
        let out_base = ss * stride;
        for tile in 0..num_tiles {
            let src_base = (ss * num_tiles + tile) * stride;
            for slot in 0..stride {
                if let Some(v) = tile_grads.get(src_base + slot) {
                    for lane in 0..4 {
                        out[out_base + slot][lane] += v[lane];
                    }
                }
            }
        }
    }
    out
}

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
