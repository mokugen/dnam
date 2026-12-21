//! Declarative `32 B` `zerocopy` uniform structs, `4,096 B` strict SONA v5.0 workgroup SRAM
//! ceilings (`3.75x` below the `15,360 B` `REQ-4.2` budget), and packed buffer layout strides
//! mirroring `tools/sona-shaders/src/abi.rs` for all seven SONA v5.0 WebGPU compute kernels
//! (`ADR-0030`, `REQ-4.1`–`REQ-4.3`, `REQ-7.4`, `ref[train.pipeline.webgpu-scans-and-ozaki]`,
//! `ref[sdk.rust.zerocopy-wire-structs]`, `ref[repo.code.constant-eval-and-derivations]`).

use core::mem::{align_of, offset_of, size_of};
use dnam_kernels::{
    OZAKI_MAX_CHUNK_LEN, SOFT_RECT_EPS, SONA_V5_DRY_COLUMNS, SONA_V5_FEATURES_PER_STRIP,
    SONA_V5_MAX_STRIPS, SONA_V5_STAT_MAX_COLUMNS, SONA_V5_STRIPS_PER_TIER, SONA_V5_VARPRO_COLUMNS,
};
use zerocopy::{FromBytes, Immutable, IntoBytes, KnownLayout};

/// Pure `2x` geometric strip counts per SONA v5.0 tier `[Lite, Full, Pro, Ultra]` (`[1, 2, 4, 8]`).
pub const GPU_STRIPS_PER_TIER: [usize; 4] = SONA_V5_STRIPS_PER_TIER;
/// Maximum homogeneous `[L -> M -> D -> S] x 4 + [L_4 -> M_4 -> L_5]` strips at Ultra (`8`).
pub const GPU_MAX_STRIPS: usize = SONA_V5_MAX_STRIPS;
/// Orthogonal readout features per strip (`8` `L_2` + `8` `L_4` + `12` `L_5` = `28`).
pub const GPU_FEATURES_PER_STRIP: usize = SONA_V5_FEATURES_PER_STRIP;
/// Stereo `G_di` direct-dry columns appended to strip readout features (`2`).
pub const GPU_DRY_COLUMNS: usize = SONA_V5_DRY_COLUMNS;
/// Cumulative convex `VarPro` / `STAT` columns per tier (`[30, 58, 114, 226] <= 256`).
pub const GPU_VARPRO_COLUMNS: [usize; 4] = SONA_V5_VARPRO_COLUMNS;
/// Maximum `uplo = 'U'` `STAT` / `VarPro` column ceiling (`256`).
pub const GPU_STAT_MAX_COLUMNS: usize = SONA_V5_STAT_MAX_COLUMNS;
/// Maximum Ozaki chunk length imported directly from `dnam-kernels` (`1024`).
pub const GPU_OZAKI_MAX_CHUNK_LEN: usize = OZAKI_MAX_CHUNK_LEN;
/// Canonical smooth quartic soft-rectifier radius imported from `dnam-kernels`.
pub const GPU_SOFT_RECT_EPS: f32 = SOFT_RECT_EPS;

/// Size in bytes of every uniform buffer block at `@group(0) @binding(0)` (`8 x 32-bit` words).
pub const UNIFORM_STRUCT_BYTES: usize = size_of::<[u32; 8]>();
/// Number of compute invocations per workgroup (`(256, 1, 1)`).
pub const WORKGROUP_SIZE: u32 = 256;
/// Number of core audio frames processed per persistent workgroup tile (`256`).
pub const TILE_FRAMES: usize = WORKGROUP_SIZE as usize;
/// Baseline hardware WebGPU `maxComputeWorkgroupStorageSize` (`16 KiB`).
pub const MAX_HARDWARE_WORKGROUP_SRAM_BYTES: usize = 16 * 1024;
/// Normative `REQ-4.2` ceiling inside `16 KiB` WebGPU adapters (`15,360 B = 15.0 KiB`).
pub const REQ_4_2_WORKGROUP_SRAM_CEILING_BYTES: usize = 15 * 1024;
/// Strict SONA v5.0 per-entrypoint workgroup SRAM ceiling (`4,096 B = 4.0 KiB`).
pub const MAX_WORKGROUP_SRAM_BYTES: usize = 4 * 1024;
/// W3C WebGPU baseline limit for storage buffers per compute shader stage (`8`).
pub const MAX_WEBGPU_STORAGE_BUFFERS_PER_STAGE: usize = 8;
/// Maximum number of `256`-frame tiles supported by 2-level hierarchical GPU scans (`4 * 256 = 1,024`).
pub const MAX_HIER_TILES: usize = 4 * TILE_FRAMES;
/// Maximum core audio frames supported in a single hierarchical GPU wave (`1,024 * 256 = 262,144`).
pub const MAX_HIER_FRAMES: usize = MAX_HIER_TILES * TILE_FRAMES;

/// Fused `L + M` workgroup scan scratch (`1,024 x f32 = 4,096 B`).
pub const STRIP_LM_SCAN_FLOATS: usize = 4 * TILE_FRAMES;
/// Total workgroup SRAM footprint of `strip_lm_fwd_256` and `strip_lm_adj_256` (`4,096 B`).
pub const STRIP_LM_SRAM_BYTES: usize = STRIP_LM_SCAN_FLOATS * size_of::<f32>();
/// Fused `D + S` `3-lane` scan scratch (`768 x f32 = 3,072 B`).
pub const STRIP_DS_SCAN_FLOATS: usize = 3 * TILE_FRAMES;
/// Fused `D + S` shared-memory boundary halo (`16 x f32 = 64 B`).
pub const STRIP_DS_HALO_FLOATS: usize = 16;
/// Total workgroup SRAM footprint of `strip_ds_fwd_256` and `strip_ds_adj_256` (`3,136 B <= 4,096 B`).
pub const STRIP_DS_SRAM_BYTES: usize =
    (STRIP_DS_SCAN_FLOATS + STRIP_DS_HALO_FLOATS) * size_of::<f32>();
/// Half-band history halo frames staged in `readout_downsample_256` (`64`).
pub const READOUT_DOWNSAMPLE_HALO_FRAMES: usize = 64;
/// Per-channel staged buffer length in `readout_downsample_256` (`320` floats).
pub const READOUT_DOWNSAMPLE_BUF_FLOATS: usize = READOUT_DOWNSAMPLE_HALO_FRAMES + TILE_FRAMES;
/// Total workgroup SRAM footprint of `readout_downsample_256` (`2,560 B`).
pub const READOUT_DOWNSAMPLE_SRAM_BYTES: usize =
    2 * READOUT_DOWNSAMPLE_BUF_FLOATS * size_of::<f32>();
/// Ozaki `i32` workgroup reduction buffer (`4 x 256 = 1,024` `i32`s = `4,096 B`).
pub const OZAKI_REDUCE_I32_WORDS: usize = 4 * TILE_FRAMES;
/// Total workgroup SRAM footprint of `ozaki_gram_rhs_i32` (`4,096 B`).
pub const OZAKI_GRAM_SRAM_BYTES: u32 = (OZAKI_REDUCE_I32_WORDS * size_of::<i32>()) as u32;
/// Inner optimizer workgroup SRAM footprint (`2,560 B`).
pub const INNER_OPT_SRAM_BYTES: u32 = ((TILE_FRAMES + TILE_FRAMES + 128) * size_of::<f32>()) as u32;

/// Stage selector for `L_0` with causal 3-source Mid/Side Strip-Highway entry projection.
pub const STRIP_LM_STAGE_L0_MS_ENTRY: u32 = 0;
/// Canonical alias for `L_0` causal 3-source Mid/Side Strip-Highway entry projection.
pub const STRIP_LM_STAGE_L0_HIGHWAY_ENTRY: u32 = STRIP_LM_STAGE_L0_MS_ENTRY;
/// Stage selector for interior strip cell `L_c + M_c` (`c in 1..=4`).
pub const STRIP_LM_STAGE_CELL_LM: u32 = 1;
/// Stage selector for terminal `L_5` orthogonal `[LP, BP, HP]` tap output.
pub const STRIP_LM_STAGE_L5_TERMINAL: u32 = 2;

/// Flag enabling `1 -> 1` mono 4-lane `KernelVec4` fast path (`2x` speedup, `REQ-7.4`).
pub const STRIP_LM_FLAG_MONO_4LANE: u32 = 1 << 0;
/// Flag emitting orthogonal `[LP, BP]` taps into `aux_outputs` (used at `L_2` and `L_4`).
pub const STRIP_LM_FLAG_EMIT_ORTHO_TAPS: u32 = 1 << 1;
/// Flag enabling audio-rate LTV modulation inputs `(e, p_carrier)` in `mod_inputs`.
pub const STRIP_LM_FLAG_HAS_MOD_INPUTS: u32 = 1 << 2;
/// Flag enabling 2-level `256 x 1,024 = 262,144`-subsample hierarchical forward scan (`pass_mode 0..=2`).
pub const STRIP_LM_FLAG_HIER_SCAN: u32 = 1 << 3;

/// Canonical `20 x Vec4` (`320 B`) parameter/gradient slot layout for `strip_lm_{fwd,adj}_256`.
pub mod lm_param_slots {
    /// Base prewarped cutoff `g_base` (`Vec4`).
    pub const G_BASE: usize = 0;
    /// Base passive damping `k_base` (`Vec4`).
    pub const K_BASE: usize = 1;
    /// Envelope-to-cutoff octave modulation `w_g` (`Vec4`).
    pub const W_G: usize = 2;
    /// Carrier-to-cutoff octave modulation `w_p` (`Vec4`).
    pub const W_P: usize = 3;
    /// Envelope-to-damping modulation `w_k` (`Vec4`).
    pub const W_K: usize = 4;
    /// Folded 3-tap lowpass weight `c_lp` (`Vec4`).
    pub const C_LP: usize = 5;
    /// Folded 3-tap bandpass weight `c_bp` (`Vec4`).
    pub const C_BP: usize = 6;
    /// Folded 3-tap direct weight `c_u` (`Vec4`).
    pub const C_U: usize = 7;
    /// Column 0 of contractive `4x4` mixer `M_c`.
    pub const M_COL0: usize = 8;
    /// Column 1 of contractive `4x4` mixer `M_c`.
    pub const M_COL1: usize = 9;
    /// Column 2 of contractive `4x4` mixer `M_c`.
    pub const M_COL2: usize = 10;
    /// Column 3 of contractive `4x4` mixer `M_c`.
    pub const M_COL3: usize = 11;
    /// Stereo M/S cross-feed coupling `[ms_couple, 0, 0, 0]`.
    pub const MS_COUPLE: usize = 12;
    /// Mid entry projection weights `w_in_mid` (`Vec4`).
    pub const W_IN_MID: usize = 13;
    /// Side entry projection weights `w_in_side` (`Vec4`).
    pub const W_IN_SIDE: usize = 14;
    /// Mid Strip-Highway `s_core_<t` projection weights `w_hwy_mid` (`Vec4`).
    pub const W_HWY_MID: usize = 15;
    /// Side Strip-Highway `s_core_<t` projection weights `w_hwy_side` (`Vec4`).
    pub const W_HWY_SIDE: usize = 16;
    /// Mid causal `v_T` projection weights `w_vt_mid` (`Vec4`).
    pub const W_VT_MID: usize = 17;
    /// Side causal `v_T` projection weights `w_vt_side` (`Vec4`).
    pub const W_VT_SIDE: usize = 18;
    /// Reserved alignment slot (`Vec4::ZERO`).
    pub const RESERVED: usize = 19;
    /// Total `Vec4` slots per `(stem, strip)` (`20`).
    pub const TOTAL_SLOTS: usize = RESERVED + 1;
}

/// Number of `Vec4` vectors per `(stem, strip)` in `strip_lm` `stage_params` and `param_grads`.
pub const LM_PARAMS_VEC4_STRIDE: usize = lm_param_slots::TOTAL_SLOTS;
/// Number of `Vec4` vectors per `(stem, strip, tile)` in `strip_lm` `tile_checkpoints`.
pub const LM_CKPT_VEC4_STRIDE: usize = 4;
/// Number of `Vec4` vectors per `(stem, strip)` in `strip_lm_adj_256` wave boundary header.
pub const LM_EXIT_ADJ_VEC4_STRIDE: usize = 8;
/// Number of `Vec4` vectors per `(stem, strip, tile)` in `strip_lm_adj_256` per-tile summaries.
pub const LM_TILE_ADJ_VEC4_STRIDE: usize = 16;

/// Flag enabling `1 -> 1` mono 4-lane `KernelVec4` fast path on `strip_ds_{fwd,adj}_256`.
pub const STRIP_DS_FLAG_MONO_4LANE: u32 = 1 << 0;
/// Flag enabling `Master 4x` `Box2` quadrature path on `strip_ds_{fwd,adj}_256`.
pub const STRIP_DS_FLAG_MASTER_4X: u32 = 1 << 1;
/// Flag enabling pooled `P` carrier AM modulation input on `strip_ds_{fwd,adj}_256`.
pub const STRIP_DS_FLAG_HAS_P_CARRIER: u32 = 1 << 2;
/// Flag enabling 2-level `256 x 1,024 = 262,144`-subsample hierarchical forward scan (`pass_mode 0..=4`).
pub const STRIP_DS_FLAG_HIER_SCAN: u32 = 1 << 3;
/// Flag refining hierarchical `ParaLRU` tile summaries around `tile_checkpoints[t].e` via `Quasi-ELK`.
pub const STRIP_DS_FLAG_HIER_REFINE: u32 = 1 << 4;

/// Canonical `20 x Vec4` (`320 B`) parameter/gradient slot layout for `strip_ds_{fwd,adj}_256`.
pub mod ds_param_slots {
    /// Ballistic envelope release pole `alpha` (`Vec4`).
    pub const ALPHA: usize = 0;
    /// Signed-flux detector weight `beta_signed` (`Vec4`).
    pub const BETA_SIGNED: usize = 1;
    /// Rectified detector weight `beta_rect` (`Vec4`).
    pub const BETA_RECT: usize = 2;
    /// Stereo detector link blend `stereo_link` (`Vec4`).
    pub const STEREO_LINK: usize = 3;
    /// `UnifiedLogKneeVca` linear threshold `theta_lin` (`Vec4`).
    pub const VCA_THETA_LIN: usize = 4;
    /// `UnifiedLogKneeVca` knee width `c_knee` (`Vec4`).
    pub const VCA_C_KNEE: usize = 5;
    /// `UnifiedLogKneeVca` log scale `l_scale` (`Vec4`).
    pub const VCA_L_SCALE: usize = 6;
    /// `UnifiedLogKneeVca` bidirectional slope `slope` (`Vec4`).
    pub const VCA_SLOPE: usize = 7;
    /// `UnifiedLogKneeVca` makeup gain `b_makeup` (`Vec4`).
    pub const VCA_B_MAKEUP: usize = 8;
    /// Pooled `P` carrier AM weight `w_p` (`Vec4`).
    pub const W_P: usize = 9;
    /// Zero-at-silence dynamic bias weight `b_dyn` (`Vec4`).
    pub const B_DYN: usize = 10;
    /// Static `S` pre-drive `drive` (`Vec4`).
    pub const S_DRIVE: usize = 11;
    /// Static `S` zero-DC even harmonic mix `g_even` (`Vec4`).
    pub const S_G_EVEN: usize = 12;
    /// Static `S` $C^2$ wavefolder blend `wf_mix` (`Vec4`).
    pub const S_WF_MIX: usize = 13;
    /// Static `S` delay-matched linear bypass mix `lin_mix` (`Vec4`).
    pub const S_LIN_MIX: usize = 14;
    /// Asymmetric attack-release pole gap `delta_alpha = max(alpha_rel - alpha_atk, 0)` (`Vec4`).
    pub const DELTA_ALPHA: usize = 15;
    /// Demagnetized `Play-ADAA1` half-backlash radius `hyst_rho` (`Vec4`).
    pub const S_HYST_RHO: usize = 16;
    /// Demagnetized `Play-ADAA1` hysteretic blend ratio `hyst_eta` (`Vec4`).
    pub const S_HYST_ETA: usize = 17;
    /// Demagnetized `Play-ADAA1` leaky retention pole `alpha_demag` (`Vec4`).
    pub const S_ALPHA_DEMAG: usize = 18;
    /// Reserved alignment slot (`Vec4::ZERO`).
    pub const RESERVED: usize = 19;
    /// Total `Vec4` slots per `(stem, strip)` (`20`).
    pub const TOTAL_SLOTS: usize = RESERVED + 1;
}

/// Number of `Vec4` vectors per `(stem, strip)` in `strip_ds` `cell_params` and `param_grads`.
pub const DS_PARAMS_VEC4_STRIDE: usize = ds_param_slots::TOTAL_SLOTS;
/// Number of `Vec4` vectors per `(stem, strip, tile)` in `strip_ds` `tile_checkpoints`
/// (`e_L, e_R, adaa_prev_L, adaa_prev_R, d_prev_L, d_prev_R, nonlin_prev_L, nonlin_prev_R, d_prev2_L, d_prev2_R, play_prev_L, play_prev_R`).
pub const DS_CKPT_VEC4_STRIDE: usize = 12;
/// Number of `Vec4` vectors per `(stem, strip)` in `strip_ds_adj_256` wave boundary header.
pub const DS_EXIT_ADJ_VEC4_STRIDE: usize = 12;
/// Number of `Vec4` vectors per `(stem, strip, tile)` in `strip_ds_adj_256` per-tile summaries.
pub const DS_TILE_ADJ_VEC4_STRIDE: usize = 10;

/// Direction mode assembling `28`-feature/strip `Phi` columns for `VarPro` / `STAT`.
pub const READOUT_DIR_ASSEMBLE_PHI: u32 = 0;
/// Direction mode contracting `W_ro * Phi` pre-downsample through half-band FIR.
pub const READOUT_DIR_CONTRACT_DOWNSAMPLE_FWD: u32 = 1;
/// Direction mode evaluating FIR-transpose pullback and `dW_ro` / `dg_strip` gradients.
pub const READOUT_DIR_DOWNSAMPLE_CONTRACT_ADJ: u32 = 2;

/// Half-band filter mode: `1x` direct bypass (zero decimation).
pub const READOUT_FILTER_BYPASS_1X: u32 = 0;
/// Half-band filter mode: `Live 2x` 47-tap sinc-equalized `DECIM47_LIVE` decimation (`1`).
pub const READOUT_FILTER_HB31_LIVE_2X: u32 = 1;
/// Canonical alias for `Live 2x` 47-tap `DECIM47_LIVE` decimation (`1`).
pub const READOUT_FILTER_DECIM47_LIVE_2X: u32 = READOUT_FILTER_HB31_LIVE_2X;
/// Half-band filter mode: `Master 2x` 63-tap sinc-equalized `DECIM63_MASTER` decimation (`2`).
pub const READOUT_FILTER_HB63_2X: u32 = 2;
/// Canonical alias for `Master 2x` 63-tap `DECIM63_MASTER` decimation (`2`).
pub const READOUT_FILTER_DECIM63_MASTER_2X: u32 = READOUT_FILTER_HB63_2X;
/// Half-band filter mode: `Master 4x -> 2x` 23-tap `HB23` decimation.
pub const READOUT_FILTER_HB23_4X_TO_2X: u32 = 3;

/// Flag enabling `1 -> 1` mono 4-lane readout contraction and 1Ch half-band decimation.
pub const READOUT_FLAG_MONO_4LANE: u32 = 1 << 0;
/// Flag appending `2` stereo `G_di` dry columns in `READOUT_DIR_ASSEMBLE_PHI`.
pub const READOUT_FLAG_INCLUDE_DRY_G_DI: u32 = 1 << 1;
/// Rate-table selector bit shift in `mode_flags` (`0 = 48 kHz`, `1 = 44.1 kHz`, `2 = 88.2..96 kHz`, `3 = 176.4..192 kHz`).
pub const READOUT_FLAG_RATE_SHIFT: u32 = 2;
/// Rate-table selector mask in `mode_flags` (`bits 2..=3`).
pub const READOUT_FLAG_RATE_MASK: u32 = 0x3 << READOUT_FLAG_RATE_SHIFT;
/// Emits pre-downsampled core-rate `s_core` (`Vec4(s_L, s_R, 0, 0)`) to `@binding(7)` during `CONTRACT_DOWNSAMPLE_FWD`.
pub const READOUT_FLAG_EMIT_S_CORE: u32 = 1 << 4;
/// Adds core-rate upstream `adj_s_core` (appended after `adj_y_strips` in `@binding(5)`) during `DOWNSAMPLE_CONTRACT_ADJ`.
pub const READOUT_FLAG_HAS_S_CORE_ADJ: u32 = 1 << 5;

/// Canonical `16 x Vec4` (`256 B`) parameter/gradient slot layout for `readout_downsample_256`.
pub mod readout_param_slots {
    /// Left `L_2` `[LP(4), BP(4)]` readout weights (`2 x Vec4`).
    pub const W_L2_L: usize = 0;
    /// Left `L_4` `[LP(4), BP(4)]` readout weights (`2 x Vec4`).
    pub const W_L4_L: usize = 2;
    /// Left `L_5` `[LP(4), BP(4), HP(4)]` readout weights (`3 x Vec4`).
    pub const W_L5_L: usize = 4;
    /// Right `L_2` `[LP(4), BP(4)]` readout weights (`2 x Vec4`).
    pub const W_L2_R: usize = 7;
    /// Right `L_4` `[LP(4), BP(4)]` readout weights (`2 x Vec4`).
    pub const W_L4_R: usize = 9;
    /// Right `L_5` `[LP(4), BP(4), HP(4)]` readout weights (`3 x Vec4`).
    pub const W_L5_R: usize = 11;
    /// Strip scalar gain `[g_strip, 0, 0, 0]`.
    pub const G_STRIP: usize = 14;
    /// Reserved alignment slot (`Vec4::ZERO`).
    pub const RESERVED: usize = 15;
    /// Total `Vec4` slots per `(stem, strip)` (`16`).
    pub const TOTAL_SLOTS: usize = RESERVED + 1;
}

/// Number of `Vec4` vectors per `(stem, strip)` in `readout_downsample_256` params and grads (`16`).
pub const READOUT_PARAMS_VEC4_STRIDE: usize = readout_param_slots::TOTAL_SLOTS;

/// Number of `i32` words per `(pair, chunk)` in Ozaki pass 0 (`[d0, d1, d2, d3, d4, pad]`).
pub const OZAKI_WORDS_PER_PAIR: usize = 6;
/// Number of `u32` words per pair in Ozaki split-64 pass 1 (`[hi64_lo, hi64_hi, lo64_lo, lo64_hi]`).
pub const OZAKI_SPLIT64_WORDS_PER_PAIR: usize = 4;
/// Default 2D pair tile row width for `ozaki_gram_rhs_i32`.
pub const OZAKI_PAIR_TILE_ROWS_DEFAULT: u32 = 256;
/// Optional Ozaki pass 1 `_pad` bit enabling in-place split-64 accumulation across chunk batches.
pub const OZAKI_FLAG_ACCUMULATE_SPLIT64: u32 = 1;

/// Maximum GPU-resident L-SSBroyden / L-BFGS history window `m`.
pub const LSSBROYDEN_MAX_HISTORY_M: usize = 32;
/// Alias for [`LSSBROYDEN_MAX_HISTORY_M`].
pub const LBFGS_MAX_HISTORY_M: usize = LSSBROYDEN_MAX_HISTORY_M;

/// `inner_opt_step` mode bit selecting diagonal `L-SSBroyden` (`0` = `AdamW`).
pub const INNER_OPT_MODE_LSSBROYDEN: u32 = 1 << 0;
/// `inner_opt_step` mode bit enabling `STE-fp16` projection.
pub const INNER_OPT_MODE_STE_FP16: u32 = 1 << 1;
/// `inner_opt_step` mode bit running a Strong Wolfe line-search trial step.
pub const INNER_OPT_MODE_LINE_SEARCH_TRIAL: u32 = 1 << 2;
/// `inner_opt_step` mode bit resetting optimizer state.
pub const INNER_OPT_MODE_RESET_STATE: u32 = 1 << 3;
/// `inner_opt_step` mode bit enabling diagonal preconditioner (`Slot 6`).
pub const INNER_OPT_MODE_DIAG_PRECOND: u32 = 1 << 4;

/// Unconstrained identity coordinate transform ID.
pub const COORD_TRANSFORM_FREE: u32 = 0;
/// Bounded logit `Box` coordinate transform ID.
pub const COORD_TRANSFORM_BOX: u32 = 1;
/// Positive exponential `LogBox` coordinate transform ID.
pub const COORD_TRANSFORM_LOG_BOX: u32 = 2;
/// Pole-clustering `ComplementLog` coordinate transform ID.
pub const COORD_TRANSFORM_COMPLEMENT_LOG: u32 = 3;
/// Symmetric signed `AsinhBox` coordinate transform ID.
pub const COORD_TRANSFORM_ASINH_BOX_SYM: u32 = 4;
/// Non-negative `AsinhBox` coordinate transform ID.
pub const COORD_TRANSFORM_ASINH_BOX_NONNEG: u32 = 5;
/// Metadata bit enabling `STE-fp16` quantization for a parameter.
pub const STE_FP16_META_BIT: u32 = 1 << 8;

/// Packed `32 B` uniform block for `strip_lm_fwd_256` and `strip_lm_adj_256`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, FromBytes, IntoBytes, KnownLayout, Immutable)]
pub struct StripLmUniforms {
    /// Total core-rate frames per stem.
    pub num_frames: u32,
    /// Total 256-frame tiles (`ceil(num_frames / 256)`).
    pub num_tiles: u32,
    /// Active homogeneous strips (`1, 2, 4, or 8`).
    pub num_strips: u32,
    /// Batched training stems.
    pub num_stems: u32,
    /// Starting tile index offset.
    pub tile_start: u32,
    /// Forward window tile stride (`0` = stream all) or adjoint pass (`0, 1, 2`).
    pub pass_mode: u32,
    /// Stage selector (`STRIP_LM_STAGE_*`).
    pub stage_mode: u32,
    /// Feature bitmask (`STRIP_LM_FLAG_*`).
    pub mode_flags: u32,
}

/// Packed `32 B` uniform block for `strip_ds_fwd_256` and `strip_ds_adj_256`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, FromBytes, IntoBytes, KnownLayout, Immutable)]
pub struct StripDsUniforms {
    /// Total core-rate frames per stem.
    pub num_frames: u32,
    /// Total 256-frame tiles (`ceil(num_frames / 256)`).
    pub num_tiles: u32,
    /// Active homogeneous strips (`1, 2, 4, or 8`).
    pub num_strips: u32,
    /// Batched training stems.
    pub num_stems: u32,
    /// Starting tile index offset.
    pub tile_start: u32,
    /// Forward window tile stride (`0` = stream all) or adjoint pass (`0, 1, 2`).
    pub pass_mode: u32,
    /// Feature bitmask (`STRIP_DS_FLAG_*`).
    pub mode_flags: u32,
    /// Explicit 32-byte alignment padding (`0`).
    pub _pad0: u32,
}

/// Packed `32 B` uniform block for `readout_downsample_256`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, FromBytes, IntoBytes, KnownLayout, Immutable)]
pub struct ReadoutDownsampleUniforms {
    /// Core-rate frame count (`2 * num_out_frames` in 2x decimation).
    pub num_core_frames: u32,
    /// Output host-rate frame count.
    pub num_out_frames: u32,
    /// Active homogeneous strips (`1, 2, 4, or 8`).
    pub num_strips: u32,
    /// Batched training stems.
    pub num_stems: u32,
    /// Direction mode (`READOUT_DIR_*`).
    pub dir_mode: u32,
    /// Half-band decimation filter mode (`READOUT_FILTER_*`).
    pub filter_mode: u32,
    /// Feature bitmask (`READOUT_FLAG_*`).
    pub mode_flags: u32,
    /// Assembled `Phi` feature column width (`num_strips * 28 [+ 2]`).
    pub feature_dim: u32,
}

/// Packed `32 B` uniform block for `ozaki_gram_rhs_i32`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, FromBytes, IntoBytes, KnownLayout, Immutable)]
pub struct OzakiGramUniforms {
    /// Number of audio frames contracted.
    pub num_frames: u32,
    /// Number of feature columns (`D <= 256`).
    pub feature_dim: u32,
    /// Number of target channels (`0, 1, or 2`).
    pub target_channels: u32,
    /// Frames per Ozaki chunk (`<= 1024`).
    pub chunk_len: u32,
    /// Total Ozaki chunks (`ceil(num_frames / chunk_len)`).
    pub num_chunks: u32,
    /// 2D pair tile width (`OZAKI_PAIR_TILE_ROWS_DEFAULT = 256`).
    pub pair_tile_rows: u32,
    /// Reduction pass (`0` = chunk buckets, `1` = split-64 carry reduction).
    pub reduce_pass: u32,
    /// Optional accumulation flag (`OZAKI_FLAG_ACCUMULATE_SPLIT64`).
    pub _pad: u32,
}

/// Packed `32 B` uniform block for `inner_opt_step`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, FromBytes, IntoBytes, KnownLayout, Immutable)]
pub struct InnerOptUniforms {
    /// Number of parameters per candidate.
    pub num_params: u32,
    /// Circular L-SSBroyden history length `m <= 32`.
    pub history_m: u32,
    /// Optimization step index (`>= 0`).
    pub step_idx: u32,
    /// Mode flags (`INNER_OPT_MODE_*`).
    pub mode_flags: u32,
    /// Step size or learning rate.
    pub step_size: f32,
    /// Damping ridge `damping_lambda`.
    pub damping_lambda: f32,
    /// Minimum interior bound epsilon.
    pub min_bound_eps: f32,
    /// Global L2 gradient clip norm (`0.0` = disabled).
    pub grad_clip_norm: f32,
}

const _: () = assert!(UNIFORM_STRUCT_BYTES == 32);
const _: () = assert!(WORKGROUP_SIZE == 256 && TILE_FRAMES == 256);
const _: () = assert!(MAX_WORKGROUP_SRAM_BYTES == 4_096);
const _: () = assert!(MAX_WORKGROUP_SRAM_BYTES <= REQ_4_2_WORKGROUP_SRAM_CEILING_BYTES);
const _: () = assert!(REQ_4_2_WORKGROUP_SRAM_CEILING_BYTES < MAX_HARDWARE_WORKGROUP_SRAM_BYTES);
const _: () = assert!(MAX_WEBGPU_STORAGE_BUFFERS_PER_STAGE == 8);
const _: () =
    assert!(STRIP_LM_SRAM_BYTES == 4_096 && STRIP_LM_SRAM_BYTES <= MAX_WORKGROUP_SRAM_BYTES);
const _: () =
    assert!(STRIP_DS_SRAM_BYTES == 3_136 && STRIP_DS_SRAM_BYTES <= MAX_WORKGROUP_SRAM_BYTES);
const _: () = assert!(MAX_HIER_TILES == 1_024 && MAX_HIER_FRAMES == 262_144);
const _: () = assert!(
    READOUT_DOWNSAMPLE_SRAM_BYTES == 2_560
        && READOUT_DOWNSAMPLE_SRAM_BYTES <= MAX_WORKGROUP_SRAM_BYTES
);
const _: () = assert!(
    OZAKI_GRAM_SRAM_BYTES == 4_096 && OZAKI_GRAM_SRAM_BYTES <= MAX_WORKGROUP_SRAM_BYTES as u32
);
const _: () = assert!(
    INNER_OPT_SRAM_BYTES == 2_560 && INNER_OPT_SRAM_BYTES <= MAX_WORKGROUP_SRAM_BYTES as u32
);
const _: () = assert!(GPU_MAX_STRIPS == 8 && GPU_FEATURES_PER_STRIP == 28 && GPU_DRY_COLUMNS == 2);
const _: () = assert!(GPU_VARPRO_COLUMNS[0] == 30 && GPU_VARPRO_COLUMNS[3] == 226);
const _: () = assert!(GPU_VARPRO_COLUMNS[3] <= GPU_STAT_MAX_COLUMNS && GPU_STAT_MAX_COLUMNS == 256);
const _: () = assert!(LM_PARAMS_VEC4_STRIDE == 20 && LM_CKPT_VEC4_STRIDE == 4);
const _: () = assert!(LM_EXIT_ADJ_VEC4_STRIDE == 8 && LM_TILE_ADJ_VEC4_STRIDE == 16);
const _: () = assert!(DS_PARAMS_VEC4_STRIDE == 20 && DS_CKPT_VEC4_STRIDE == 12);
const _: () = assert!(DS_EXIT_ADJ_VEC4_STRIDE == 12 && DS_TILE_ADJ_VEC4_STRIDE == 10);
const _: () = assert!(READOUT_PARAMS_VEC4_STRIDE == 16);
const _: () = assert!(OZAKI_WORDS_PER_PAIR == 6 && OZAKI_SPLIT64_WORDS_PER_PAIR == 4);
const _: () = assert!(size_of::<StripLmUniforms>() == UNIFORM_STRUCT_BYTES);
const _: () = assert!(align_of::<StripLmUniforms>() == 4);
const _: () = assert!(offset_of!(StripLmUniforms, mode_flags) == 28);
const _: () = assert!(size_of::<StripDsUniforms>() == UNIFORM_STRUCT_BYTES);
const _: () = assert!(align_of::<StripDsUniforms>() == 4);
const _: () = assert!(offset_of!(StripDsUniforms, _pad0) == 28);
const _: () = assert!(size_of::<ReadoutDownsampleUniforms>() == UNIFORM_STRUCT_BYTES);
const _: () = assert!(align_of::<ReadoutDownsampleUniforms>() == 4);
const _: () = assert!(offset_of!(ReadoutDownsampleUniforms, feature_dim) == 28);
const _: () = assert!(size_of::<OzakiGramUniforms>() == UNIFORM_STRUCT_BYTES);
const _: () = assert!(align_of::<OzakiGramUniforms>() == 4);
const _: () = assert!(offset_of!(OzakiGramUniforms, _pad) == 28);
const _: () = assert!(size_of::<InnerOptUniforms>() == UNIFORM_STRUCT_BYTES);
const _: () = assert!(align_of::<InnerOptUniforms>() == 4);
const _: () = assert!(offset_of!(InnerOptUniforms, grad_clip_norm) == 28);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_v5_uniform_structs_zerocopy_roundtrip() {
        let u_lm = StripLmUniforms {
            num_frames: 512,
            num_tiles: 2,
            num_strips: 4,
            num_stems: 1,
            tile_start: 0,
            pass_mode: 0,
            stage_mode: STRIP_LM_STAGE_CELL_LM,
            mode_flags: STRIP_LM_FLAG_MONO_4LANE,
        };
        assert_eq!(
            StripLmUniforms::read_from_bytes(u_lm.as_bytes()).unwrap(),
            u_lm
        );

        let u_ds = StripDsUniforms {
            num_frames: 512,
            num_tiles: 2,
            num_strips: 4,
            num_stems: 1,
            tile_start: 0,
            pass_mode: 0,
            mode_flags: STRIP_DS_FLAG_HAS_P_CARRIER,
            _pad0: 0,
        };
        assert_eq!(
            StripDsUniforms::read_from_bytes(u_ds.as_bytes()).unwrap(),
            u_ds
        );

        let u_ro = ReadoutDownsampleUniforms {
            num_core_frames: 512,
            num_out_frames: 256,
            num_strips: 2,
            num_stems: 1,
            dir_mode: READOUT_DIR_CONTRACT_DOWNSAMPLE_FWD,
            filter_mode: READOUT_FILTER_HB31_LIVE_2X,
            mode_flags: 0,
            feature_dim: 58,
        };
        assert_eq!(
            ReadoutDownsampleUniforms::read_from_bytes(u_ro.as_bytes()).unwrap(),
            u_ro
        );

        let u_oz = OzakiGramUniforms {
            num_frames: 1024,
            feature_dim: 226,
            target_channels: 2,
            chunk_len: 1024,
            num_chunks: 1,
            pair_tile_rows: OZAKI_PAIR_TILE_ROWS_DEFAULT,
            reduce_pass: 0,
            _pad: 0,
        };
        assert_eq!(
            OzakiGramUniforms::read_from_bytes(u_oz.as_bytes()).unwrap(),
            u_oz
        );

        let u_opt = InnerOptUniforms {
            num_params: 64,
            history_m: 16,
            step_idx: 3,
            mode_flags: INNER_OPT_MODE_LSSBROYDEN,
            step_size: 0.1,
            damping_lambda: 1.0e-4,
            min_bound_eps: 1.0e-5,
            grad_clip_norm: 10.0,
        };
        assert_eq!(
            InnerOptUniforms::read_from_bytes(u_opt.as_bytes()).unwrap(),
            u_opt
        );
    }
}
