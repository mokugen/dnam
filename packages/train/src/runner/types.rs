//! Shared parameter-packing helpers and kernel I/O bundle types consumed identically by both
//! [`crate::cpu::CpuRunner`] and `WgpuRunner` (`ref[train.pipeline.webgpu-scans-and-ozaki]`).

use dnam_kernels::{
    CoreQuadV4ParamsStereo4, GpuVec4, KernelVec4, SONA_V4_FRONT_SVF_QUADS, SonaParaLruDuhemCoeffs4,
    SonaToneFoldedBlock0, TptSvfCoeffs4,
};

use crate::error::TrainError;
use crate::gpu::abi::{
    AdjointScanUniforms, InnerOptUniforms, OzakiGramUniforms, PRESCREEN_SEED_PARAM_STRIDE,
    PrescreenUniforms, QUAD_PARAMS_VEC4_STRIDE, TILE_DESC_VEC4_STRIDE, TileMixUniforms,
    quad_param_slots,
};

/// Packs a [`CoreQuadV4ParamsStereo4`] into the canonical `28 × [f32; 4]` GPU/CPU uniform-stride
/// block (`SVF_G = two_svf_g * 0.5`; `two_k` and `two_svf_g` are derived on unpack).
#[must_use]
pub fn pack_core_quad_params(
    params: &CoreQuadV4ParamsStereo4<GpuVec4>,
) -> [[f32; 4]; QUAD_PARAMS_VEC4_STRIDE] {
    let g = params.two_svf_g.mul(GpuVec4::splat(0.5));
    let mut out = [[0.0_f32; 4]; QUAD_PARAMS_VEC4_STRIDE];
    out[quad_param_slots::SVF_A1] = params.svf.a1.to_array();
    out[quad_param_slots::SVF_A2] = params.svf.a2.to_array();
    out[quad_param_slots::SVF_A3] = params.svf.a3.to_array();
    out[quad_param_slots::SVF_K] = params.svf.k.to_array();
    out[quad_param_slots::TONE_C_LP] = params.tone.c_lp.to_array();
    out[quad_param_slots::TONE_C_BP] = params.tone.c_bp.to_array();
    out[quad_param_slots::TONE_C_KBP] = params.tone.c_kbp.to_array();
    out[quad_param_slots::TONE_C_U] = params.tone.c_u.to_array();
    out[quad_param_slots::LRU_ALPHA_REL] = params.lru.alpha_rel.to_array();
    out[quad_param_slots::LRU_ALPHA_ATK] = params.lru.alpha_atk.to_array();
    out[quad_param_slots::LRU_KAPPA] = params.lru.kappa.to_array();
    out[quad_param_slots::LRU_GAMMA_DUHEM] = params.lru.gamma_duhem.to_array();
    out[quad_param_slots::LRU_SIGNED_MIX] = params.lru.signed_mix.to_array();
    out[quad_param_slots::LRU_STEREO_LINK] = params.lru.stereo_link.to_array();
    out[quad_param_slots::SVF_G] = g.to_array();
    out[quad_param_slots::SVF_K_NL] = params.svf_k_nl.to_array();
    out[quad_param_slots::RECT_SIGN] = params.rect_sign.to_array();
    out[quad_param_slots::G0] = params.g0.to_array();
    out[quad_param_slots::G_INF] = params.g_inf.to_array();
    out[quad_param_slots::D_PRE] = params.d_pre.to_array();
    out[quad_param_slots::SE_W_SQ] = params.se_w_sq.to_array();
    out[quad_param_slots::SE_D_BUS] = params.se_d_bus.to_array();
    out[quad_param_slots::ADAA_DRIVE] = params.adaa_drive.to_array();
    out[quad_param_slots::LRU_BIAS_DRIVE] = params.lru_bias_drive.to_array();
    out[quad_param_slots::LIN_MIX] = params.lin_mix.to_array();
    out[quad_param_slots::WAVEFOLDER_MIX] = params.wavefolder_mix.to_array();
    out[quad_param_slots::GLU_MIX] = params.glu_mix.to_array();
    out[quad_param_slots::OUT_GAIN] = params.out_gain.to_array();
    out
}

/// Unpacks one `28 × [f32; 4]` quad parameter slice back into [`CoreQuadV4ParamsStereo4<GpuVec4>`].
pub fn unpack_core_quad_params(
    packed: &[[f32; 4]],
) -> Result<CoreQuadV4ParamsStereo4<GpuVec4>, TrainError> {
    if packed.len() < QUAD_PARAMS_VEC4_STRIDE {
        return Err(TrainError::InvalidDimensions {
            context: "unpack_core_quad_params",
            expected: QUAD_PARAMS_VEC4_STRIDE,
            actual: packed.len(),
        });
    }
    let k = GpuVec4::from_array(packed[quad_param_slots::SVF_K]);
    let svf = TptSvfCoeffs4 {
        a1: GpuVec4::from_array(packed[quad_param_slots::SVF_A1]),
        a2: GpuVec4::from_array(packed[quad_param_slots::SVF_A2]),
        a3: GpuVec4::from_array(packed[quad_param_slots::SVF_A3]),
        k,
        two_k: k.add(k),
    };
    let tone = SonaToneFoldedBlock0 {
        c_lp: GpuVec4::from_array(packed[quad_param_slots::TONE_C_LP]),
        c_bp: GpuVec4::from_array(packed[quad_param_slots::TONE_C_BP]),
        c_kbp: GpuVec4::from_array(packed[quad_param_slots::TONE_C_KBP]),
        c_u: GpuVec4::from_array(packed[quad_param_slots::TONE_C_U]),
    };
    let lru = SonaParaLruDuhemCoeffs4::from_clamped(
        GpuVec4::from_array(packed[quad_param_slots::LRU_ALPHA_REL]),
        GpuVec4::from_array(packed[quad_param_slots::LRU_ALPHA_ATK]),
        GpuVec4::from_array(packed[quad_param_slots::LRU_KAPPA]),
        GpuVec4::from_array(packed[quad_param_slots::LRU_GAMMA_DUHEM]),
        GpuVec4::from_array(packed[quad_param_slots::LRU_SIGNED_MIX]),
        GpuVec4::from_array(packed[quad_param_slots::LRU_STEREO_LINK]),
    );
    let svf_g = GpuVec4::from_array(packed[quad_param_slots::SVF_G]);
    Ok(CoreQuadV4ParamsStereo4 {
        svf,
        tone,
        lru,
        two_svf_g: svf_g.add(svf_g),
        svf_k_nl: GpuVec4::from_array(packed[quad_param_slots::SVF_K_NL]),
        rect_sign: GpuVec4::from_array(packed[quad_param_slots::RECT_SIGN]),
        g0: GpuVec4::from_array(packed[quad_param_slots::G0]),
        g_inf: GpuVec4::from_array(packed[quad_param_slots::G_INF]),
        d_pre: GpuVec4::from_array(packed[quad_param_slots::D_PRE]),
        se_w_sq: GpuVec4::from_array(packed[quad_param_slots::SE_W_SQ]),
        se_d_bus: GpuVec4::from_array(packed[quad_param_slots::SE_D_BUS]),
        adaa_drive: GpuVec4::from_array(packed[quad_param_slots::ADAA_DRIVE]),
        lru_bias_drive: GpuVec4::from_array(packed[quad_param_slots::LRU_BIAS_DRIVE]),
        lin_mix: GpuVec4::from_array(packed[quad_param_slots::LIN_MIX]),
        wavefolder_mix: GpuVec4::from_array(packed[quad_param_slots::WAVEFOLDER_MIX]),
        glu_mix: GpuVec4::from_array(packed[quad_param_slots::GLU_MIX]),
        out_gain: GpuVec4::from_array(packed[quad_param_slots::OUT_GAIN]),
    })
}

/// Shared input bundle for `prescreen_population`.
#[derive(Clone, Debug)]
pub struct PrescreenInput<'a> {
    /// Dispatch dimensions and scaling floor.
    pub uniforms: PrescreenUniforms,
    /// Stereo dry input stems (`num_stems * num_frames`).
    pub input_audio: &'a [[f32; 2]],
    /// Stereo reference target stems (`num_stems * num_frames`).
    pub target_audio: &'a [[f32; 2]],
    /// Flattened seed parameter table (`num_seeds * num_quads * 16` or per-seed `16`).
    pub seed_params: &'a [f32],
}

impl PrescreenInput<'_> {
    pub(crate) fn validate(&self) -> Result<(usize, usize, usize, usize), TrainError> {
        let num_seeds = self.uniforms.num_seeds as usize;
        let num_frames = self.uniforms.num_frames as usize;
        let num_quads = self.uniforms.num_quads as usize;
        let num_stems = self.uniforms.num_stems as usize;
        if num_seeds == 0 || num_frames == 0 || num_quads == 0 || num_stems == 0 {
            return Err(TrainError::InvalidDimensions {
                context: "prescreen_population",
                expected: 1,
                actual: 0,
            });
        }
        let expected_audio = num_stems * num_frames;
        if self.input_audio.len() < expected_audio {
            return Err(TrainError::InvalidDimensions {
                context: "prescreen_population(input_audio)",
                expected: expected_audio,
                actual: self.input_audio.len(),
            });
        }
        if self.target_audio.len() < expected_audio {
            return Err(TrainError::InvalidDimensions {
                context: "prescreen_population(target_audio)",
                expected: expected_audio,
                actual: self.target_audio.len(),
            });
        }
        let min_seeds = num_seeds * PRESCREEN_SEED_PARAM_STRIDE;
        if self.seed_params.len() < min_seeds {
            return Err(TrainError::InvalidDimensions {
                context: "prescreen_population(seed_params)",
                expected: min_seeds,
                actual: self.seed_params.len(),
            });
        }
        Ok((num_seeds, num_frames, num_quads, num_stems))
    }
}

/// Shared input bundle for `fused_core_scan_256`.
#[derive(Clone, Debug)]
pub struct FusedCoreScanInput<'a> {
    /// Scan uniform block (`num_frames, num_tiles, num_quads, num_stems, tile_start, ...`).
    pub uniforms: crate::gpu::abi::FusedScanUniforms,
    /// Interleaved `(L, R)` `Vec4` input frames (`total_q * num_frames * 2`).
    pub core_inputs: &'a [[f32; 4]],
    /// Packed `25 × Vec4` parameters per `(stem, quad)` (`total_q * 25`).
    pub quad_params: &'a [[f32; 4]],
    /// Optional pre-seeded checkpoint table (`total_q * num_tiles * 8`) for `tile_start > 0` resume.
    pub initial_checkpoints: Option<&'a [[f32; 4]]>,
}

/// Output buffers produced by `fused_core_scan_256`.
#[derive(Clone, Debug, PartialEq)]
pub struct FusedCoreScanOutput {
    /// Per-tile boundary checkpoints (`total_q * num_tiles * 8`).
    pub tile_checkpoints: Vec<[f32; 4]>,
    /// Per-frame extracted features `(v_eff_L, v_eff_R, adaa_odd_L, adaa_odd_R, adaa_even_L, adaa_even_R)` (`total_q * num_frames * 6`).
    pub feature_outputs: Vec<[f32; 4]>,
}

/// Shared input bundle for `adjoint_scan_256`.
#[derive(Clone, Debug)]
pub struct AdjointScanInput<'a> {
    /// Adjoint uniform block (`num_frames, num_tiles, num_quads, num_stems, ...`).
    pub uniforms: AdjointScanUniforms,
    /// Forward `core_inputs` (`total_q * num_frames * 2`).
    pub core_inputs: &'a [[f32; 4]],
    /// Packed `25 × Vec4` parameters per `(stem, quad)` (`total_q * 25`).
    pub quad_params: &'a [[f32; 4]],
    /// Forward `tile_checkpoints` (`total_q * num_tiles * 8`).
    pub tile_checkpoints: &'a [[f32; 4]],
    /// Upstream loss gradient w.r.t. `feature_outputs` (`total_q * num_frames * 6`).
    pub d_loss_d_features: &'a [[f32; 4]],
    /// Forward `feature_outputs` (`total_q * num_frames * 6`) for cross-lane GLU pullback.
    pub feature_outputs: &'a [[f32; 4]],
    /// Optional `Slot 7` reverse-block exit boundary seed (`num_stems * wg_x * 16`).
    pub exit_adj_boundary: Option<&'a [[f32; 4]]>,
}

/// Output buffers produced by `adjoint_scan_256`.
#[derive(Clone, Debug, PartialEq)]
pub struct AdjointScanOutput {
    /// Input gradients (`total_q * num_frames * 2`).
    pub d_loss_d_inputs: Vec<[f32; 4]>,
    /// Per-tile parameter gradients (`total_q * num_tiles * 25`).
    pub param_grads: Vec<[f32; 4]>,
    /// `Slot 7` header boundary buffer (`num_stems * wg_x * 16`, `[8..16]` holding entry adjoints).
    pub entry_adj_boundary: Vec<[f32; 4]>,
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

/// Packs one inter-block coupling tile into the `13 × [f32; 4]` `Slot 2` descriptor expected
/// by `tile_mix_fwd_adj` (`weights` indexed `[src_lane][dst_lane]`).
#[inline]
#[must_use]
pub fn pack_tile_descriptor(
    src_quad: u32,
    dst_quad: u32,
    src_block: u32,
    dst_block: u32,
    w_odd: &[[f32; 4]; 4],
    w_even: &[[f32; 4]; 4],
    w_lru: &[[f32; 4]; 4],
) -> [[f32; 4]; TILE_DESC_VEC4_STRIDE] {
    let mut out = [[0.0_f32; 4]; TILE_DESC_VEC4_STRIDE];
    out[0] = [
        f32::from_bits(src_quad),
        f32::from_bits(dst_quad),
        f32::from_bits(src_block),
        f32::from_bits(dst_block),
    ];
    out[1..5].copy_from_slice(w_odd);
    out[5..9].copy_from_slice(w_even);
    out[9..13].copy_from_slice(w_lru);
    out
}

/// Shared input bundle for direct `tile_mix_fwd_adj` dispatch.
#[derive(Clone, Debug)]
pub struct TileMixInput<'a> {
    /// Mode (`dir_mode in 0..=3`), dimensions, and active `block_wave`.
    pub uniforms: TileMixUniforms,
    /// Forward `core_inputs` or adjoint `d_loss_d_inputs` (`num_stems * num_quads * num_frames * 2`).
    pub block_inputs_or_d_loss_d_inputs: &'a [[f32; 4]],
    /// Packed `13 × Vec4` tile descriptors (`num_active_tiles * 13`).
    pub tile_descriptors: &'a [[f32; 4]],
    /// Forward `feature_outputs` (`num_stems * num_quads * num_frames * 6`).
    pub feature_outputs: &'a [[f32; 4]],
    /// Partial/reduced tile weight gradients (`active_tiles * (1 + num_stems * num_tiles) * 48`).
    pub tile_weight_grads: &'a [f32],
    /// Forward-accumulated feature gradients (`num_stems * num_quads * num_frames * 6`).
    pub d_loss_d_features: &'a [[f32; 4]],
}

/// Output buffers returned by direct `tile_mix_fwd_adj` execution.
#[derive(Clone, Debug, PartialEq)]
pub struct TileMixOutput {
    /// Updated `core_inputs` (in `dir_mode = 0`) or echoed `d_loss_d_inputs`.
    pub block_inputs_or_d_loss_d_inputs: Vec<[f32; 4]>,
    /// Updated `tile_weight_grads` buffer.
    pub tile_weight_grads: Vec<f32>,
    /// Updated `d_loss_d_features` buffer (in `dir_mode = 1`).
    pub d_loss_d_features: Vec<[f32; 4]>,
}

/// Returns active `FrontSvfPreBank` count (`1 / 2 / 2 / 3`) for `num_quads` `CoreQuad`s.
#[inline]
#[must_use]
pub const fn front_svf_count_for_quads(num_quads: usize) -> usize {
    match num_quads {
        0..=4 => SONA_V4_FRONT_SVF_QUADS[0],
        5..=6 => SONA_V4_FRONT_SVF_QUADS[1],
        7..=8 => SONA_V4_FRONT_SVF_QUADS[2],
        _ => SONA_V4_FRONT_SVF_QUADS[3],
    }
}

/// Wave-batched forward cascade input executing `FrontSvfPreBank` + Waves `0..=3` +
/// `tile_mix_fwd_adj(0)` in 1 submit per chunk.
#[derive(Clone, Debug)]
pub struct WaveCoreCascadeInput<'a> {
    /// Frames per stem.
    pub num_frames: usize,
    /// Active `CoreQuad` count (`1..=10`).
    pub num_quads: usize,
    /// Stem count.
    pub num_stems: usize,
    /// Active `SONA_INTERBLOCK_TILES` count (`5`, `13`, `24`, or `37`).
    pub active_tiles: usize,
    /// Whether to return `tile_checkpoints` and `core_inputs` (`true` for training backward pass).
    pub write_checkpoints: bool,
    /// Whether to set `FUSED_FLAG_FIXED_POINT_SCAN` during `fused_core_scan_256`.
    pub fixed_point_scan: bool,
    /// Soft rectifier smoothing epsilon (`SOFT_RECT_EPS`).
    pub soft_rect_eps: f32,
    /// `AlgADAA1` tiny crossing distance threshold (`TINY_CROSSING_EPS`).
    pub tiny_crossing_eps: f32,
    /// Base per-quad stereo inputs (`num_stems * num_quads * num_frames * 2`) before `FrontSvfPreBank`
    /// and inter-block mixing.
    pub base_core_inputs: &'a [[f32; 4]],
    /// Packed `28 × Vec4` parameters (`num_stems * num_quads * 28`).
    pub quad_params: &'a [[f32; 4]],
    /// Packed `13 × Vec4` inter-block tile descriptors (`active_tiles * 13`).
    pub tile_descriptors: &'a [[f32; 4]],
    /// Whether a preceding BPTT chunk exists (`lead_pad = 256` frames, `tile_start = 1`).
    pub has_prev: bool,
    /// Whether a following BPTT chunk exists (`tail_pad = 1` frame, emit exit checkpoints).
    pub has_next: bool,
    /// Optional `FrontSvfPreBank` parameters (`num_stems * num_front * 28`) active on Block 0 `{0, 4, 8}`.
    pub front_svf_params: Option<&'a [[f32; 4]]>,
    /// Optional preceding chunk `FrontSvfPreBank` exit checkpoint (`num_stems * num_front * 12`).
    pub front_seed_ckpt: Option<&'a [[f32; 4]]>,
    /// Optional preceding chunk `CoreQuad` wave exit checkpoint (`num_stems * num_quads * 12`).
    pub wave_seed_ckpt: Option<&'a [[f32; 4]]>,
}

/// Wave-batched forward cascade output matching `CausalCascadeOutput` plus chunk exit checkpoints.
#[derive(Clone, Debug, PartialEq)]
pub struct WaveCoreCascadeOutput {
    /// Post-`FrontSvfPreBank` and post-`tile_mix` core inputs (`num_stems * num_quads * num_frames * 2`).
    pub core_inputs: Vec<[f32; 4]>,
    /// Tile boundary checkpoints (`num_stems * num_quads * num_tiles * 12` when `write_checkpoints`).
    pub tile_checkpoints: Vec<[f32; 4]>,
    /// Core feature outputs (`num_stems * num_quads * num_frames * 6`).
    pub feature_outputs: Vec<[f32; 4]>,
    /// Pre-`FrontSvfPreBank` inputs (`num_stems * num_front * num_frames * 2` when `front_svf_params` & `write_checkpoints`).
    pub front_svf_inputs: Vec<[f32; 4]>,
    /// `FrontSvfPreBank` tile checkpoints (`num_stems * num_front * num_tiles * 12` when `front_svf_params` & `write_checkpoints`).
    pub front_svf_checkpoints: Vec<[f32; 4]>,
    /// `FrontSvfPreBank` feature outputs (`num_stems * num_front * num_frames * 6` when `front_svf_params` & `write_checkpoints`).
    pub front_svf_outputs: Vec<[f32; 4]>,
    /// Chunk exit `FrontSvfPreBank` checkpoint (`num_stems * num_front * 12` when `front_svf_params` & `has_next`).
    pub front_exit_ckpt: Vec<[f32; 4]>,
    /// Chunk exit `CoreQuad` checkpoint (`num_stems * num_quads * 12` when `has_next`).
    pub wave_exit_ckpt: Vec<[f32; 4]>,
}

/// Wave-batched reverse BPTT input executing reverse Waves `3..=0` + `tile_mix_fwd_adj(1,2,3)` +
/// optional `FrontSvfPreBank` reverse adjoint in 1 submit per chunk.
#[derive(Clone, Debug)]
pub struct WaveCoreAdjointInput<'a> {
    /// Frames per stem.
    pub num_frames: usize,
    /// Active `CoreQuad` count (`1..=10`).
    pub num_quads: usize,
    /// Stem count.
    pub num_stems: usize,
    /// Active `SONA_INTERBLOCK_TILES` count (`5`, `13`, `24`, or `37`).
    pub active_tiles: usize,
    /// Soft rectifier smoothing epsilon (`SOFT_RECT_EPS`).
    pub soft_rect_eps: f32,
    /// `AlgADAA1` tiny crossing distance threshold (`TINY_CROSSING_EPS`).
    pub tiny_crossing_eps: f32,
    /// Post-`FrontSvfPreBank` and post-`tile_mix` forward `core_inputs` (`num_stems * num_quads * num_frames * 2`).
    pub core_inputs: &'a [[f32; 4]],
    /// Packed `28 × Vec4` parameters (`num_stems * num_quads * 28`).
    pub quad_params: &'a [[f32; 4]],
    /// Forward `tile_checkpoints` (`num_stems * num_quads * num_tiles * 12`).
    pub tile_checkpoints: &'a [[f32; 4]],
    /// Loss gradient w.r.t. readout-side `feature_outputs` (`num_stems * num_quads * num_frames * 6`).
    pub d_loss_d_features: &'a [[f32; 4]],
    /// Forward `feature_outputs` (`num_stems * num_quads * num_frames * 6`).
    pub feature_outputs: &'a [[f32; 4]],
    /// Packed `13 × Vec4` inter-block tile descriptors (`active_tiles * 13`).
    pub tile_descriptors: &'a [[f32; 4]],
    /// Whether a preceding chunk exists (emit `front_entry_adj` & `wave_entry_adj`).
    pub has_prev: bool,
    /// Whether a following chunk exists (seed from `front_exit_adj` & `wave_exit_adj`).
    pub has_next: bool,
    /// Defer `TILE_MIX_DIR_REDUCE_WEIGHTS` and emit per-tile partials in `tile_weight_partials`.
    pub deferred_tile_partials: bool,
    /// Accumulate pre-`FrontSvfPreBank` input adjoints into `d_crossbar_add`.
    pub collect_cb: bool,
    /// Optional `FrontSvfPreBank` packed parameters (`num_stems * num_front * 28`).
    pub front_svf_params: Option<&'a [[f32; 4]]>,
    /// Optional `FrontSvfPreBank` forward inputs (`num_stems * num_front * num_frames * 2`).
    pub front_svf_inputs: Option<&'a [[f32; 4]]>,
    /// Optional `FrontSvfPreBank` forward checkpoints (`num_stems * num_front * num_tiles * 12`).
    pub front_svf_checkpoints: Option<&'a [[f32; 4]]>,
    /// Optional `FrontSvfPreBank` forward feature outputs (`num_stems * num_front * num_frames * 6`).
    pub front_svf_outputs: Option<&'a [[f32; 4]]>,
    /// Optional reverse exit boundary seed for `FrontSvfPreBank` (`num_stems * num_front * 24`).
    pub front_exit_adj: Option<&'a [[f32; 4]]>,
    /// Optional per-wave reverse exit boundary seeds (`num_stems * wg_x * 24` per block).
    pub wave_exit_adj: Option<[&'a [[f32; 4]]; 4]>,
}

/// Wave-batched reverse BPTT output containing quad input/parameter grads, `FrontSvfPreBank`
/// grads, chunk entry adjoints, and exact deterministic tile weight grads or deferred partials.
#[derive(Clone, Debug, PartialEq)]
pub struct WaveCoreAdjointOutput {
    /// Gradient w.r.t. post-`FrontSvfPreBank` / post-`tile_mix` `core_inputs` (`num_stems * num_quads * num_frames * 2`).
    pub d_loss_d_inputs: Vec<[f32; 4]>,
    /// Per-tile parameter gradients (`num_stems * num_quads * num_tiles * 28`).
    pub param_grads: Vec<[f32; 4]>,
    /// Deterministic reduced tile weight gradients (`active_tiles * 48`: `[odd 4×4, even 4×4, lru 4×4]`)
    /// when `!deferred_tile_partials`.
    pub tile_weight_grads: Vec<f32>,
    /// Per-tile partial weight gradients (`num_stems * active_tiles * num_tiles * 48`) when
    /// `deferred_tile_partials` is enabled.
    pub tile_weight_partials: Vec<f32>,
    /// `FrontSvfPreBank` input gradients (`num_stems * num_front * num_frames * 2`) when
    /// `front_svf_params` is `Some`.
    pub front_d_loss_d_inputs: Vec<[f32; 4]>,
    /// `FrontSvfPreBank` per-tile parameter gradients (`num_stems * num_front * num_tiles * 28`)
    /// when `front_svf_params` is `Some`.
    pub front_param_grads: Vec<[f32; 4]>,
    /// Updated `FrontSvfPreBank` entry adjoint carry (`num_stems * num_front * 24`) when
    /// `has_prev && front_svf_params.is_some()`.
    pub front_entry_adj: Vec<[f32; 4]>,
    /// Updated per-wave entry adjoint carries (`[Vec<[f32; 4]>; 4]`, `num_stems * wg_x * 24`)
    /// when `has_prev`.
    pub wave_entry_adj: [Vec<[f32; 4]>; 4],
    /// Pre-`FrontSvfPreBank` input adjoints (`num_stems * num_quads * num_frames * 2`) ready for
    /// `d_crossbar_add` accumulation when `collect_cb` is enabled.
    pub d_crossbar_add: Vec<[f32; 4]>,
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

#[cfg(test)]
mod tests {
    use dnam_kernels::{
        SonaParaLruDuhemCoeffs4, SonaToneFoldedBlock0, SonaToneWeights4, TptSvfCoeffs4,
        prewarp_tan_pi_f_over_fs_f32,
    };

    use super::*;

    #[test]
    fn test_pack_and_unpack_core_quad_params_roundtrip() {
        let g = GpuVec4::splat(prewarp_tan_pi_f_over_fs_f32(0.08));
        let k = GpuVec4::splat(0.75);
        let orig = CoreQuadV4ParamsStereo4 {
            svf: TptSvfCoeffs4::from_gk(g, k),
            tone: SonaToneFoldedBlock0::from_weights(&SonaToneWeights4 {
                lp: GpuVec4::splat(0.4),
                bp: GpuVec4::splat(0.2),
                hp: GpuVec4::splat(-0.1),
                ap: GpuVec4::splat(0.05),
                dir: GpuVec4::splat(0.3),
            }),
            lru: SonaParaLruDuhemCoeffs4::from_clamped(
                GpuVec4::splat(0.85),
                GpuVec4::splat(0.35),
                GpuVec4::splat(0.25),
                GpuVec4::splat(0.15),
                GpuVec4::splat(0.45),
                GpuVec4::splat(0.20),
            ),
            two_svf_g: g.add(g),
            svf_k_nl: GpuVec4::zero(),
            rect_sign: GpuVec4::from_array([1.0, -1.0, 1.0, -1.0]),
            g0: GpuVec4::splat(0.95),
            g_inf: GpuVec4::splat(1.15),
            d_pre: GpuVec4::splat(0.25),
            se_w_sq: GpuVec4::splat(0.40),
            se_d_bus: GpuVec4::splat(0.30),
            adaa_drive: GpuVec4::splat(1.5),
            lru_bias_drive: GpuVec4::splat(0.1),
            lin_mix: GpuVec4::splat(0.08),
            wavefolder_mix: GpuVec4::splat(0.4),
            glu_mix: GpuVec4::splat(0.5),
            out_gain: GpuVec4::splat(1.1),
        };
        let packed = pack_core_quad_params(&orig);
        assert_eq!(packed[quad_param_slots::SVF_G], g.to_array());
        let unpacked = unpack_core_quad_params(&packed).unwrap();
        assert_eq!(unpacked.svf.a1.to_array(), orig.svf.a1.to_array());
        assert_eq!(unpacked.svf.two_k.to_array(), orig.svf.two_k.to_array());
        assert_eq!(unpacked.tone.c_kbp.to_array(), orig.tone.c_kbp.to_array());
        assert_eq!(unpacked.se_w_sq.to_array(), orig.se_w_sq.to_array());
        assert_eq!(unpacked.glu_mix.to_array(), orig.glu_mix.to_array());
        assert_eq!(unpacked.out_gain.to_array(), orig.out_gain.to_array());
        assert!(matches!(
            unpack_core_quad_params(&packed[..4]),
            Err(TrainError::InvalidDimensions { .. })
        ));

        let valid_prescreen = PrescreenInput {
            uniforms: PrescreenUniforms {
                num_seeds: 2,
                num_frames: 4,
                num_quads: 1,
                num_stems: 1,
                sample_rate_hz: 48_000.0,
                eps_floor: 1.0e-5,
                _pad0: 0,
                _pad1: 0,
            },
            input_audio: &[[0.1, 0.2]; 4],
            target_audio: &[[0.0, 0.0]; 4],
            seed_params: &[0.0; 32],
        };
        assert_eq!(valid_prescreen.validate().unwrap(), (2, 4, 1, 1));
        let bad_zero = PrescreenInput {
            uniforms: PrescreenUniforms {
                num_seeds: 0,
                ..valid_prescreen.uniforms
            },
            ..valid_prescreen
        };
        assert!(matches!(
            bad_zero.validate(),
            Err(TrainError::InvalidDimensions { .. })
        ));
        let bad_in = PrescreenInput {
            input_audio: &[],
            ..valid_prescreen
        };
        assert!(matches!(
            bad_in.validate(),
            Err(TrainError::InvalidDimensions { .. })
        ));
        let bad_tgt = PrescreenInput {
            target_audio: &[],
            ..valid_prescreen
        };
        assert!(matches!(
            bad_tgt.validate(),
            Err(TrainError::InvalidDimensions { .. })
        ));
        let bad_seed = PrescreenInput {
            seed_params: &[],
            ..valid_prescreen
        };
        assert!(matches!(
            bad_seed.validate(),
            Err(TrainError::InvalidDimensions { .. })
        ));
    }
}
