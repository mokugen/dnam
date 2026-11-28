//! Prefix-ordered L1D `SonaHotSlab` (`4,544 / 7,040 / 10,752 / 14,336 B`) layouts and
//! canonical Matryoshka topology constants (`#![no_std]`, `#![forbid(unsafe_code)]`, `ref[arch.tiers.state-ram]`).

#![forbid(unsafe_code)]

pub mod cache;
pub mod cold;

use core::mem::{align_of, offset_of, size_of};

use dnam_kernels::{
    CoreQuadV4ParamsStereo4, ErSparseBankHot, HilbertH1StereoKernel, MAX_CORE_QUADS_V4,
    MAX_OUT_GAIN, MAX_SONA_TILES_V4, MAX_SVF_K_NL, MAX_TOTAL_SONA_LANES_V4, NUM_SONA_BLOCKS_V4,
    OpNPreV4HotState, PhasorQ32Bank4, SONA_V4_BLOCK_QUAD_SLOTS, SONA_V4_CORE_QUAD_BLOCK_AND_LOCAL,
    SONA_V4_INTERBLOCK_TILES, SONA_V4_ULTRA_QUAD_TRAVERSAL_ORDER, SonaBlockStateStereo8,
    SonaParaLruDuhemCoeffs4, SonaToneFoldedBlock0, StereoVec8, T1DcBlockerStereo, T1PlusKernel,
    TptSvfCoeffs4, rect_sign_from_mask,
};

use crate::graph::GraphBackend;
use crate::graph::convolver::kautz::KautzStereoBank4;
use crate::graph::oversample::CoreOversamplerLiveHot;
use crate::graph::sensory::SensoryQuadHot;
use crate::graph::transport::TransportQuadHotCompact;
use crate::graph::transport::ring::TRANSPORT_INLINE_QUAD0_CAP;
use crate::math::{DefaultMathBackend, MathBackend, ScalarBackend, SimdVec4, f32_to_fp16};
use crate::types::Tier;

pub use cache::{
    CoreDecodedCache, refresh_core_static_cache, refresh_sensory_regs_cache, sync_tile_cols_cache,
};
pub use cold::{SonaColdTail, SonaHotSlab, SonaSlabBacking, TierCrossbarSnapshot};

/// Hot slab flag: core `2x` zero-lag oversampling (`OS2X`) is active (`Full..Ultra`).
pub const FLAG_OS2X: u8 = 1 << 0;
/// Hot slab flag: fold final stereo output into identical mono channels `(0.5 * (L + R))`.
pub const FLAG_MONO_OUT: u8 = 1 << 1;
/// Hot slab flag: Top-of-Frame crossbar (`Op-P`, `Q0.32` phasors, `Op-T` taps) is active.
pub const FLAG_CROSSBAR_ACTIVE: u8 = 1 << 2;
/// Hot slab flag: deterministic `48`-sample tier-switch output crossfade is active.
pub const FLAG_XFADE_ACTIVE: u8 = 1 << 3;
/// Hot slab flag: `ModalConvolver` Early FIR executes via off-`48 kHz` cold extension (`6,144` floats).
pub const FLAG_COLD_FIR_EXT: u8 = 1 << 4;
/// Hot slab flag: model expects single-channel (`mono_in`) routing on input ports.
pub const FLAG_SINGLE_INPUT: u8 = 1 << 5;
/// Hot slab flag: invert wet output polarity (`-1.0`) when configured by container metadata.
pub const FLAG_WET_POLARITY_INV: u8 = 1 << 6;
/// Fixed linear crossfade duration across runtime tier switches (`48` host frames).
pub const TIER_SWITCH_XFADE_SAMPLES: u16 = 48;

/// Exact byte footprint of [`SonaLiteHotPrefix`] (`4,608 B <= 4,608 B` = `72 CL`).
pub const SONA_LITE_HOT_BYTES: usize = 4_608;
/// Exact byte delta of [`SonaFullHotDelta`] (`2,368 B` = `37 CL`).
pub const SONA_FULL_HOT_DELTA_BYTES: usize = 2_368;
/// Exact byte delta of [`SonaProHotDelta`] (`3,264 B` = `51 CL`).
pub const SONA_PRO_HOT_DELTA_BYTES: usize = 3_264;
/// Exact byte delta of [`SonaUltraHotDelta`] (`3,136 B` = `49 CL`).
pub const SONA_ULTRA_HOT_DELTA_BYTES: usize = 3_136;

const _: () = assert!(SONA_LITE_HOT_BYTES <= 4_608);

/// Maximum sequential Matryoshka blocks across every SONA tier (`4`).
pub const NUM_SONA_BLOCKS: usize = NUM_SONA_BLOCKS_V4;
/// Maximum `4`-lane stereo `CoreQuad` blocks across `Ultra` (`3 + 3 + 2 + 2 = 10`).
pub const MAX_CORE_QUADS: usize = MAX_CORE_QUADS_V4;
/// Maximum total SONA core lanes (`10 * 4 = 40`).
pub const MAX_TOTAL_SONA_LANES: usize = MAX_TOTAL_SONA_LANES_V4;
/// Maximum lower-triangular `4x4` inter-block tile pairs (`5 + 8 + 11 + 13 = 37`).
pub const MAX_SONA_TILES: usize = MAX_SONA_TILES_V4;

/// Canonical global `(block_idx, local_quad_idx)` assignment for `CoreQuad` slots `0..10` (`v4.0`).
pub const SONA_CORE_QUAD_BLOCK_AND_LOCAL: [(usize, usize); MAX_CORE_QUADS] =
    SONA_V4_CORE_QUAD_BLOCK_AND_LOCAL;

/// `CoreQuad` slots per Matryoshka block `[Block 0..Block 3]` in `v4.0` `[3, 3, 2, 2]` order.
pub const SONA_BLOCK_QUAD_SLOTS: [[Option<usize>; 4]; NUM_SONA_BLOCKS] = SONA_V4_BLOCK_QUAD_SLOTS;

/// Causal Matryoshka block-major `CoreQuad` evaluation sequence across all `10` Ultra quads (`v4.0`).
pub const SONA_ULTRA_QUAD_TRAVERSAL_ORDER: [usize; MAX_CORE_QUADS] =
    SONA_V4_ULTRA_QUAD_TRAVERSAL_ORDER;

/// All `37` lower-triangular inter-block edges `(src_quad, dst_quad)` ordered by tier arrival
/// (`0..5` `Lite`, `5..13` `Full`, `13..24` `Pro`, `24..37` `Ultra`).
pub const SONA_INTERBLOCK_TILES: [(usize, usize); MAX_SONA_TILES] = SONA_V4_INTERBLOCK_TILES;

const fn verify_interblock_tiles_and_slots() -> bool {
    let mut i = 0;
    while i < MAX_SONA_TILES {
        let (sq, dq) = SONA_INTERBLOCK_TILES[i];
        if sq >= MAX_CORE_QUADS || dq >= MAX_CORE_QUADS {
            return false;
        }
        if SONA_CORE_QUAD_BLOCK_AND_LOCAL[sq].0 >= SONA_CORE_QUAD_BLOCK_AND_LOCAL[dq].0 {
            return false;
        }
        let mut j = i + 1;
        while j < MAX_SONA_TILES {
            if SONA_INTERBLOCK_TILES[j].0 == sq && SONA_INTERBLOCK_TILES[j].1 == dq {
                return false;
            }
            j += 1;
        }
        i += 1;
    }
    true
}

const _: () = assert!(verify_interblock_tiles_and_slots());

/// Compact `176 B` (`16 B`-aligned) hot representation of one `4`-lane stereo `CoreQuad` (`CoreQuadWire[0..176]`).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CoreQuadHot {
    /// Effective `TPT-SVF` tangent gain `g` at `f_{s,core}` across 4 lanes.
    pub svf_g: [f32; 4],
    /// ZOH-rescaled `ParaLRU` release poles `alpha_rel`.
    pub lru_alpha_rel: [f32; 4],
    /// ZOH-rescaled `ParaLRU` attack poles `alpha_atk`.
    pub lru_alpha_atk: [f32; 4],
    /// Base `TPT-SVF` damping `k` (`fp16`).
    pub svf_k_fp16: [u16; 4],
    /// Clamped `ParaLRU` detector gain `kappa` (`fp16`).
    pub lru_kappa_fp16: [u16; 4],
    /// Pre-activation `AlgADAA1` linear drive (`fp16`).
    pub adaa_drive_fp16: [u16; 4],
    /// `ParaLRU` asymmetric bias drive (`fp16`).
    pub lru_bias_drive_fp16: [u16; 4],
    /// Folded 3-tap tone lowpass weight `c_lp` (`fp16`).
    pub c_lp_fp16: [u16; 4],
    /// Folded 3-tap tone bandpass weight `c_bp` (`fp16`).
    pub c_bp_fp16: [u16; 4],
    /// Block 0 damped-bandpass weight `c_kbp` (`fp16`; `0x0000` on Blocks 1..3).
    pub c_kbp_fp16: [u16; 4],
    /// Folded 3-tap tone direct weight `c_u` (`fp16`).
    pub c_u_fp16: [u16; 4],
    /// `g_pre(v^2)` zero-amplitude gain `g0` (`fp16`).
    pub g0_fp16: [u16; 4],
    /// `g_pre(v^2)` high-amplitude asymptote `g_inf` (`fp16`).
    pub g_inf_fp16: [u16; 4],
    /// Strictly unsigned `C^2` wavefolder blend ratio (`[0.0, 1.0]`, `fp16`).
    pub wavefolder_mix_fp16: [u16; 4],
    /// Block 0 PHS nonlinear SVF damping (`[0.0, 16.0]`, `fp16`; `0x0000` on Blocks 1..3).
    pub svf_k_nl_fp16: [u16; 4],
    /// Pre-emphasis saturation scale `d_pre` (`fp16`).
    pub d_pre_fp16: [u16; 4],
    /// Polarized linear bypass mix `lin_mix` (`[0.0, 1.0]`, `fp16`, controls Master `Box2` bypass).
    pub lin_mix_fp16: [u16; 4],
    /// Post-ADAA rank-1 stage energy square weight `se_w_sq` (`fp16`).
    pub se_w_sq_fp16: [u16; 4],
    /// Post-ADAA rank-1 stage energy bus gain `se_d_bus` (`fp16`).
    pub se_d_bus_fp16: [u16; 4],
}

impl Default for CoreQuadHot {
    fn default() -> Self {
        Self {
            svf_g: [0.05; 4],
            lru_alpha_rel: [0.0; 4],
            lru_alpha_atk: [0.0; 4],
            svf_k_fp16: [f32_to_fp16(core::f32::consts::FRAC_1_SQRT_2); 4],
            lru_kappa_fp16: [0; 4],
            adaa_drive_fp16: [0; 4],
            lru_bias_drive_fp16: [0; 4],
            c_lp_fp16: [0; 4],
            c_bp_fp16: [0; 4],
            c_kbp_fp16: [0; 4],
            c_u_fp16: [f32_to_fp16(1.0); 4],
            g0_fp16: [f32_to_fp16(1.0); 4],
            g_inf_fp16: [f32_to_fp16(1.0); 4],
            wavefolder_mix_fp16: [0; 4],
            svf_k_nl_fp16: [0; 4],
            d_pre_fp16: [0; 4],
            lin_mix_fp16: [0; 4],
            se_w_sq_fp16: [0; 4],
            se_d_bus_fp16: [0; 4],
        }
    }
}

/// Compact `64 B` (`8 B`-aligned) cold extension per `CoreQuad` matching `CoreQuadWire[176..240]`.
#[repr(C, align(8))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CoreQuadExtCold {
    /// Post-core output gain `out_gain` (`[-4.0, 4.0]`, `fp16`).
    pub out_gain_fp16: [u16; 4],
    /// Direct Mid input coupling weights (`0.5 * (L + R)`) per lane (`[-16.0, 16.0]`, `fp16`).
    pub in_mid_weight_fp16: [u16; 4],
    /// Direct Side input coupling weights (`0.5 * (L - R)`) per lane (`[-16.0, 16.0]`, `fp16`).
    pub in_side_weight_fp16: [u16; 4],
    /// `ParaLRU` inter-channel stereo link (`[0.0, 1.0]`, `fp16`).
    pub lru_stereo_link_fp16: [u16; 4],
    /// Selective-Duhem magnetic hysteresis derivative gate gain (`[0.0, 64.0]`, `fp16`).
    pub lru_duhem_gamma_fp16: [u16; 4],
    /// Selective-Duhem signed vs rectified flux blend (`[0.0, 1.0]`, `fp16`).
    pub lru_signed_mix_fp16: [u16; 4],
    /// Bounded cross-lane `GLU` bilinear coupling (`[-4.0, 4.0]`, `fp16`).
    pub glu_mix_fp16: [u16; 4],
    /// Explicit alignment padding keeping `CoreQuadExtCold` exactly `64 B`.
    pub _reserved_pad: [u16; 4],
}

impl Default for CoreQuadExtCold {
    fn default() -> Self {
        Self {
            out_gain_fp16: [f32_to_fp16(1.0); 4],
            in_mid_weight_fp16: [0; 4],
            in_side_weight_fp16: [0; 4],
            lru_stereo_link_fp16: [0; 4],
            lru_duhem_gamma_fp16: [0; 4],
            lru_signed_mix_fp16: [0; 4],
            glu_mix_fp16: [0; 4],
            _reserved_pad: [0; 4],
        }
    }
}

impl CoreQuadExtCold {
    /// Materializes `in_mid_weight` `[f32; 4]` directly into a SIMD register.
    #[inline(always)]
    #[must_use]
    pub fn in_mid_weight_vec4<B: MathBackend>(&self) -> B::Vec4 {
        B::fp16x4_to_vec4(&self.in_mid_weight_fp16)
    }

    /// Materializes `in_side_weight` `[f32; 4]` directly into a SIMD register.
    #[inline(always)]
    #[must_use]
    pub fn in_side_weight_vec4<B: MathBackend>(&self) -> B::Vec4 {
        B::fp16x4_to_vec4(&self.in_side_weight_fp16)
    }
}

/// Per-quad `3 kHz` `ControlBus` modulation vectors and rectifier sign mask consumed by
/// [`CoreQuadHot::to_kernel_params_modulated`].
#[derive(Clone, Copy, Debug)]
pub struct CoreQuadModulation<V> {
    /// Per-lane `SVF` cutoff multiplier.
    pub g_scale: V,
    /// Per-lane `SVF` damping offset.
    pub k_delta: V,
    /// Quad-level `AlgADAA1` drive multiplier.
    pub adaa_scale: f32,
    /// Quad-level signed `ParaLRU` saturation bias offset.
    pub bias_delta: f32,
    /// Per-lane wavefolder mix offset.
    pub wf_delta: V,
    /// Low 4 bits encoding per-lane rectifier sign (`bit l = 1` selects `-1.0`, else `+1.0`).
    pub rect_mask4: u8,
}

impl CoreQuadHot {
    /// Materializes `lin_mix` `[f32; 4]` directly into a SIMD register (`Box2` bypass check).
    #[inline(always)]
    #[must_use]
    pub fn lin_mix_vec4<B: MathBackend>(&self) -> B::Vec4 {
        B::fp16x4_to_vec4(&self.lin_mix_fp16).clamp(B::Vec4::zero(), B::Vec4::splat(1.0))
    }

    /// Materializes [`CoreQuadV4ParamsStereo4`] in SIMD registers with per-lane `3 kHz` targets
    /// combined with cold Selective-Duhem, stereo-link, `out_gain`, and `GLU` extension parameters.
    #[inline(always)]
    #[must_use]
    pub fn to_kernel_params_modulated<B: MathBackend>(
        &self,
        ext: &CoreQuadExtCold,
        modulation: CoreQuadModulation<B::Vec4>,
    ) -> CoreQuadV4ParamsStereo4<B::Vec4> {
        self.to_kernel_params_modulated_for::<B, false>(ext, modulation)
    }

    /// Materializes [`CoreQuadV4ParamsStereo4`], skipping linear `TptSvfCoeffs4::from_gk` when
    /// `BLOCK0_PHS == true` (`CoreQuadV4ChunkHoistedStereo8::from_params_phs` computes it directly).
    #[inline(always)]
    #[must_use]
    pub fn to_kernel_params_modulated_for<B: MathBackend, const BLOCK0_PHS: bool>(
        &self,
        ext: &CoreQuadExtCold,
        modulation: CoreQuadModulation<B::Vec4>,
    ) -> CoreQuadV4ParamsStereo4<B::Vec4> {
        let g = B::Vec4::load(&self.svf_g)
            .mul(modulation.g_scale)
            .clamp(B::Vec4::splat(1.0e-5), B::Vec4::splat(64.0));
        let k = B::fp16x4_to_vec4(&self.svf_k_fp16)
            .add(modulation.k_delta)
            .clamp(B::Vec4::zero(), B::Vec4::splat(8.0));
        let svf = if BLOCK0_PHS {
            let z = B::Vec4::zero();
            TptSvfCoeffs4 {
                a1: z,
                a2: z,
                a3: z,
                k,
                two_k: z,
            }
        } else {
            TptSvfCoeffs4::from_gk(g, k)
        };
        let rect_sign = rect_sign_from_mask::<B::Vec4>(u16::from(modulation.rect_mask4));
        CoreQuadV4ParamsStereo4 {
            svf,
            tone: SonaToneFoldedBlock0 {
                c_lp: B::fp16x4_to_vec4(&self.c_lp_fp16),
                c_bp: B::fp16x4_to_vec4(&self.c_bp_fp16),
                c_kbp: B::fp16x4_to_vec4(&self.c_kbp_fp16),
                c_u: B::fp16x4_to_vec4(&self.c_u_fp16),
            },
            lru: SonaParaLruDuhemCoeffs4::from_clamped(
                B::Vec4::load(&self.lru_alpha_rel),
                B::Vec4::load(&self.lru_alpha_atk),
                B::fp16x4_to_vec4(&self.lru_kappa_fp16),
                B::fp16x4_to_vec4(&ext.lru_duhem_gamma_fp16),
                B::fp16x4_to_vec4(&ext.lru_signed_mix_fp16),
                B::fp16x4_to_vec4(&ext.lru_stereo_link_fp16),
            ),
            two_svf_g: g.add(g),
            svf_k_nl: B::fp16x4_to_vec4(&self.svf_k_nl_fp16)
                .clamp(B::Vec4::zero(), B::Vec4::splat(MAX_SVF_K_NL)),
            rect_sign,
            g0: B::fp16x4_to_vec4(&self.g0_fp16).clamp(B::Vec4::zero(), B::Vec4::splat(2.5)),
            g_inf: B::fp16x4_to_vec4(&self.g_inf_fp16).clamp(B::Vec4::zero(), B::Vec4::splat(2.5)),
            d_pre: B::fp16x4_to_vec4(&self.d_pre_fp16).clamp(
                B::Vec4::zero(),
                B::Vec4::splat(dnam_kernels::FP16_FINITE_MAX_F32),
            ),
            se_w_sq: B::fp16x4_to_vec4(&self.se_w_sq_fp16).clamp(
                B::Vec4::zero(),
                B::Vec4::splat(dnam_kernels::FP16_FINITE_MAX_F32),
            ),
            se_d_bus: B::fp16x4_to_vec4(&self.se_d_bus_fp16).clamp(
                B::Vec4::zero(),
                B::Vec4::splat(dnam_kernels::FP16_FINITE_MAX_F32),
            ),
            adaa_drive: B::fp16x4_to_vec4(&self.adaa_drive_fp16)
                .mul(B::Vec4::splat(modulation.adaa_scale)),
            lru_bias_drive: B::fp16x4_to_vec4(&self.lru_bias_drive_fp16)
                .add(rect_sign.mul(B::Vec4::splat(modulation.bias_delta)))
                .clamp(B::Vec4::splat(-16.0), B::Vec4::splat(16.0)),
            lin_mix: B::fp16x4_to_vec4(&self.lin_mix_fp16)
                .clamp(B::Vec4::zero(), B::Vec4::splat(1.0)),
            wavefolder_mix: B::fp16x4_to_vec4(&self.wavefolder_mix_fp16)
                .add(modulation.wf_delta)
                .clamp(B::Vec4::zero(), B::Vec4::splat(1.0)),
            glu_mix: B::fp16x4_to_vec4(&ext.glu_mix_fp16)
                .clamp(B::Vec4::splat(-4.0), B::Vec4::splat(4.0)),
            out_gain: B::fp16x4_to_vec4(&ext.out_gain_fp16)
                .clamp(B::Vec4::splat(-MAX_OUT_GAIN), B::Vec4::splat(MAX_OUT_GAIN)),
        }
    }
}

/// Compact `96 B` (`16 B`-aligned) `4x4` column-major inter-block mixing tile (`all-fp16`).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SonaInterBlockTileHot {
    /// Odd-channel coupling `w_odd_4x4[src_lane][dst_lane]` in `fp16`.
    pub w_odd_4x4_fp16: [[u16; 4]; 4],
    /// Even-channel coupling `w_even_4x4[src_lane][dst_lane]` in `fp16`.
    pub w_even_4x4_fp16: [[u16; 4]; 4],
    /// `ParaLRU` fast-path coupling `w_lru_4x4[src_lane][dst_lane]` in `fp16`.
    pub w_lru_4x4_fp16: [[u16; 4]; 4],
}

/// Quad-major `96 B` (`8 B`-aligned) `LinearReadout` slice (`6` stereo pairs × `4` lanes).
#[repr(C, align(8))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CoreQuadReadoutHot {
    pub pre_conv_odd_l_fp16: [u16; 4],
    pub pre_conv_odd_r_fp16: [u16; 4],
    pub pre_conv_even_l_fp16: [u16; 4],
    pub pre_conv_even_r_fp16: [u16; 4],
    pub pre_conv_lru_l_fp16: [u16; 4],
    pub pre_conv_lru_r_fp16: [u16; 4],
    pub direct_odd_l_fp16: [u16; 4],
    pub direct_odd_r_fp16: [u16; 4],
    pub direct_even_l_fp16: [u16; 4],
    pub direct_even_r_fp16: [u16; 4],
    pub direct_lru_l_fp16: [u16; 4],
    pub direct_lru_r_fp16: [u16; 4],
}

/// Register-resident unpacked stereo readout & crossbar weights for one `CoreQuad`.
#[derive(Clone, Copy, Debug)]
pub struct CoreQuadReadoutRegs<V: SimdVec4, S: StereoVec8<Half = V>> {
    pub in_mid_weight: V,
    pub in_side_weight: V,
    pub op_p_w: V,
    pub ph_w: V,
    pub pre_conv_odd: S,
    pub pre_conv_even: S,
    pub pre_conv_lru: S,
    pub direct_odd: S,
    pub direct_even: S,
    pub direct_lru: S,
}

impl<V: SimdVec4, S: StereoVec8<Half = V>> CoreQuadReadoutRegs<V, S> {
    /// Zero-initialized placeholder regs for pre-allocated cold cache slots.
    #[must_use]
    pub fn zero() -> Self {
        let zv = V::zero();
        let zs = S::zero();
        Self {
            in_mid_weight: zv,
            in_side_weight: zv,
            op_p_w: zv,
            ph_w: zv,
            pre_conv_odd: zs,
            pre_conv_even: zs,
            pre_conv_lru: zs,
            direct_odd: zs,
            direct_even: zs,
            direct_lru: zs,
        }
    }
}

impl CoreQuadReadoutHot {
    /// Decodes one `CoreQuad`'s `96 B` `fp16` weights and crossbar vectors into SIMD registers.
    #[inline(always)]
    #[must_use]
    pub fn decode_regs<B: GraphBackend>(
        &self,
        in_mid_weight: B::Vec4,
        in_side_weight: B::Vec4,
        op_p_w: B::Vec4,
        ph_w: B::Vec4,
    ) -> CoreQuadReadoutRegs<B::Vec4, B::Stereo8> {
        let pair = |l: &[u16; 4], r: &[u16; 4]| {
            B::Stereo8::from_lr(B::fp16x4_to_vec4(l), B::fp16x4_to_vec4(r))
        };
        CoreQuadReadoutRegs {
            in_mid_weight,
            in_side_weight,
            op_p_w,
            ph_w,
            pre_conv_odd: pair(&self.pre_conv_odd_l_fp16, &self.pre_conv_odd_r_fp16),
            pre_conv_even: pair(&self.pre_conv_even_l_fp16, &self.pre_conv_even_r_fp16),
            pre_conv_lru: pair(&self.pre_conv_lru_l_fp16, &self.pre_conv_lru_r_fp16),
            direct_odd: pair(&self.direct_odd_l_fp16, &self.direct_odd_r_fp16),
            direct_even: pair(&self.direct_even_l_fp16, &self.direct_even_r_fp16),
            direct_lru: pair(&self.direct_lru_l_fp16, &self.direct_lru_r_fp16),
        }
    }
}

/// Top-of-Frame crossbar outputs computed once per core sub-sample ahead of quad evaluation.
#[derive(Clone, Copy, Debug)]
pub struct CrossbarFrame<V: SimdVec4> {
    pub active: bool,
    pub op_p_vec: V,
    pub car_l: V,
    pub car_r: V,
}

/// Contiguous `4,608 B` (`72 CL`) L1D hot prefix holding every `Tier::Lite` audio state and weight.
#[repr(C, align(64))]
#[derive(Clone, Debug)]
pub struct SonaLiteHotPrefix<B: GraphBackend> {
    pub core_states: [SonaBlockStateStereo8<B::Stereo8>; 4],
    pub core_block0_phs_lite: [B::Stereo8; 2],
    pub core_quads: [CoreQuadHot; 4],
    pub tiles: [SonaInterBlockTileHot; 5],
    pub readouts: [CoreQuadReadoutHot; 4],
    pub kautz: [KautzStereoBank4; 2],
    pub sensory_quad: SensoryQuadHot,
    pub transport_quad0: TransportQuadHotCompact,
    pub transport0_ring: [[u16; 4]; TRANSPORT_INLINE_QUAD0_CAP],
    pub live_os: CoreOversamplerLiveHot,
    pub fir_weights_l: [[[u16; 4]; 4]; 2],
    pub fir_weights_r: [[[u16; 4]; 4]; 2],
    pub fir_hist_l: [f32; 32],
    pub fir_hist_r: [f32; 32],
    pub hilbert: HilbertH1StereoKernel,
    pub t1: T1PlusKernel,
    pub phasors: PhasorQ32Bank4,
    pub t1_dc: T1DcBlockerStereo,
    pub op_n_pre: OpNPreV4HotState,
    pub hp_lp_pole: f32,
    pub hp_lp_state: [f32; 2],
    pub sample_tick: u32,
    pub sensory_vca_theta_lin: f32,
    pub sensory_vca_c_knee: f32,
    pub er_sparse_lite: ErSparseBankHot<8>,
    pub ro_gains_fp16: [u16; 8],
    pub carrier_basis_w_fp16: [[u16; 4]; 3],
    pub op_p_to_core_lite_fp16: [[u16; 4]; 4],
    pub phasor_to_core_lite_fp16: [[u16; 4]; 4],
    pub opt_to_lr_lite_fp16: [[u16; 2]; 4],
    pub phasor_st_cos_fp16: [u16; 4],
    pub phasor_st_sin_fp16: [u16; 4],
    pub tank_dry_mix_eff_fp16: u16,
    pub sensory_vca_l_scale_fp16: u16,
    pub sensory_vca_s_slope_fp16: u16,
    pub sensory_vca_b_makeup_eff_fp16: u16,
    pub sensory_peak_rms_mix_fp16: u16,
    pub g_edge_eff_fp16: [u16; 6],
    pub quad_lin_bypass_mask: u16,
    pub _pad_tail_u16: [u16; 20],
    pub rect_sign_mask_lite: u16,
    pub tier: Tier,
    pub flags: u8,
}

impl<B: GraphBackend> SonaLiteHotPrefix<B> {
    /// Zero-initialized `Tier::Lite` hot prefix (`!alloc`).
    #[must_use]
    pub fn empty() -> Self {
        Self {
            core_states: [SonaBlockStateStereo8::zero(); 4],
            core_block0_phs_lite: [B::Stereo8::zero(); 2],
            core_quads: [CoreQuadHot::default(); 4],
            tiles: [SonaInterBlockTileHot::default(); 5],
            readouts: [CoreQuadReadoutHot::default(); 4],
            kautz: [KautzStereoBank4::default(); 2],
            sensory_quad: SensoryQuadHot::zero(),
            transport_quad0: TransportQuadHotCompact::default(),
            transport0_ring: [[0; 4]; TRANSPORT_INLINE_QUAD0_CAP],
            live_os: CoreOversamplerLiveHot::new(),
            fir_weights_l: [[[0; 4]; 4]; 2],
            fir_weights_r: [[[0; 4]; 4]; 2],
            fir_hist_l: [0.0; 32],
            fir_hist_r: [0.0; 32],
            hilbert: HilbertH1StereoKernel::with_coeffs([0.0; 6], [0.0; 6]),
            t1: T1PlusKernel::new(),
            phasors: PhasorQ32Bank4::new([0; 4], [0; 4]),
            t1_dc: T1DcBlockerStereo::default(),
            op_n_pre: OpNPreV4HotState::zero(),
            hp_lp_pole: 0.0,
            hp_lp_state: [0.0; 2],
            sample_tick: 0,
            sensory_vca_theta_lin: 0.0,
            sensory_vca_c_knee: 1.0,
            er_sparse_lite: ErSparseBankHot::zero(),
            ro_gains_fp16: [0; 8],
            carrier_basis_w_fp16: [[0; 4]; 3],
            op_p_to_core_lite_fp16: [[0; 4]; 4],
            phasor_to_core_lite_fp16: [[0; 4]; 4],
            opt_to_lr_lite_fp16: [[0; 2]; 4],
            phasor_st_cos_fp16: [f32_to_fp16(1.0); 4],
            phasor_st_sin_fp16: [0; 4],
            tank_dry_mix_eff_fp16: 0,
            sensory_vca_l_scale_fp16: 0,
            sensory_vca_s_slope_fp16: 0,
            sensory_vca_b_makeup_eff_fp16: 0,
            sensory_peak_rms_mix_fp16: 0,
            g_edge_eff_fp16: [f32_to_fp16(1.0); 6],
            quad_lin_bypass_mask: 0,
            _pad_tail_u16: [0; 20],
            rect_sign_mask_lite: 0,
            tier: Tier::Lite,
            flags: 0,
        }
    }
}

/// `Tier::Full` hot delta (`2,368 B` = `37 CL`).
#[repr(C, align(64))]
#[derive(Clone, Debug)]
pub struct SonaFullHotDelta<B: GraphBackend> {
    pub core_states_full: [SonaBlockStateStereo8<B::Stereo8>; 2],
    pub core_block0_phs_full: [B::Stereo8; 2],
    pub core_quads_full: [CoreQuadHot; 2],
    pub tiles_full: [SonaInterBlockTileHot; 8],
    pub readouts_full: [CoreQuadReadoutHot; 2],
    pub fir_weights_l_full: [[[u16; 4]; 4]; 1],
    pub fir_weights_r_full: [[[u16; 4]; 4]; 1],
    pub fir_hist_l_full: [f32; 16],
    pub fir_hist_r_full: [f32; 16],
    pub kautz_full: [KautzStereoBank4; 1],
    pub transport_quad1: TransportQuadHotCompact,
    pub er_sparse_full: ErSparseBankHot<8>,
    pub op_p_to_core_full_fp16: [[u16; 4]; 2],
    pub phasor_to_core_full_fp16: [[u16; 4]; 2],
    pub opt_to_lr_full_fp16: [[u16; 2]; 4],
    pub rect_sign_mask_full: u8,
}

impl<B: GraphBackend> SonaFullHotDelta<B> {
    #[must_use]
    pub fn empty() -> Self {
        Self {
            core_states_full: [SonaBlockStateStereo8::zero(); 2],
            core_block0_phs_full: [B::Stereo8::zero(); 2],
            core_quads_full: [CoreQuadHot::default(); 2],
            tiles_full: [SonaInterBlockTileHot::default(); 8],
            readouts_full: [CoreQuadReadoutHot::default(); 2],
            fir_weights_l_full: [[[0; 4]; 4]; 1],
            fir_weights_r_full: [[[0; 4]; 4]; 1],
            fir_hist_l_full: [0.0; 16],
            fir_hist_r_full: [0.0; 16],
            kautz_full: [KautzStereoBank4::default(); 1],
            transport_quad1: TransportQuadHotCompact::default(),
            er_sparse_full: ErSparseBankHot::zero(),
            op_p_to_core_full_fp16: [[0; 4]; 2],
            phasor_to_core_full_fp16: [[0; 4]; 2],
            opt_to_lr_full_fp16: [[0; 2]; 4],
            rect_sign_mask_full: 0,
        }
    }
}

/// `Tier::Pro` hot delta (`3,264 B` = `51 CL`).
#[repr(C, align(64))]
#[derive(Clone, Debug)]
pub struct SonaProHotDelta<B: GraphBackend> {
    pub core_states_pro: [SonaBlockStateStereo8<B::Stereo8>; 2],
    pub core_quads_pro: [CoreQuadHot; 2],
    pub tiles_pro: [SonaInterBlockTileHot; 11],
    pub readouts_pro: [CoreQuadReadoutHot; 2],
    pub fir_weights_l_pro: [[[u16; 4]; 4]; 3],
    pub fir_weights_r_pro: [[[u16; 4]; 4]; 3],
    pub fir_hist_l_pro: [f32; 48],
    pub fir_hist_r_pro: [f32; 48],
    pub kautz_pro: [KautzStereoBank4; 3],
    pub transport_quad2: TransportQuadHotCompact,
    pub op_p_to_core_pro_fp16: [[u16; 4]; 2],
    pub phasor_to_core_pro_fp16: [[u16; 4]; 2],
    pub opt_to_lr_pro_fp16: [[u16; 2]; 4],
    pub rect_sign_mask_pro: u8,
}

impl<B: GraphBackend> SonaProHotDelta<B> {
    #[must_use]
    pub fn empty() -> Self {
        Self {
            core_states_pro: [SonaBlockStateStereo8::zero(); 2],
            core_quads_pro: [CoreQuadHot::default(); 2],
            tiles_pro: [SonaInterBlockTileHot::default(); 11],
            readouts_pro: [CoreQuadReadoutHot::default(); 2],
            fir_weights_l_pro: [[[0; 4]; 4]; 3],
            fir_weights_r_pro: [[[0; 4]; 4]; 3],
            fir_hist_l_pro: [0.0; 48],
            fir_hist_r_pro: [0.0; 48],
            kautz_pro: [KautzStereoBank4::default(); 3],
            transport_quad2: TransportQuadHotCompact::default(),
            op_p_to_core_pro_fp16: [[0; 4]; 2],
            phasor_to_core_pro_fp16: [[0; 4]; 2],
            opt_to_lr_pro_fp16: [[0; 2]; 4],
            rect_sign_mask_pro: 0,
        }
    }
}

/// `Tier::Ultra` hot delta (`3,136 B` = `49 CL`).
#[repr(C, align(64))]
#[derive(Clone, Debug)]
pub struct SonaUltraHotDelta<B: GraphBackend> {
    pub core_states_ultra: [SonaBlockStateStereo8<B::Stereo8>; 2],
    pub core_block0_phs_ultra: [B::Stereo8; 2],
    pub core_quads_ultra: [CoreQuadHot; 2],
    pub tiles_ultra: [SonaInterBlockTileHot; 13],
    pub readouts_ultra: [CoreQuadReadoutHot; 2],
    pub fir_weights_l_ultra: [[[u16; 4]; 4]; 2],
    pub fir_weights_r_ultra: [[[u16; 4]; 4]; 2],
    pub fir_hist_l_ultra: [f32; 32],
    pub fir_hist_r_ultra: [f32; 32],
    pub kautz_ultra: [KautzStereoBank4; 2],
    pub transport_quad3: TransportQuadHotCompact,
    pub op_p_to_core_ultra_fp16: [[u16; 4]; 2],
    pub phasor_to_core_ultra_fp16: [[u16; 4]; 2],
    pub opt_to_lr_ultra_fp16: [[u16; 2]; 4],
    pub rect_sign_mask_ultra: u8,
}

impl<B: GraphBackend> SonaUltraHotDelta<B> {
    #[must_use]
    pub fn empty() -> Self {
        Self {
            core_states_ultra: [SonaBlockStateStereo8::zero(); 2],
            core_block0_phs_ultra: [B::Stereo8::zero(); 2],
            core_quads_ultra: [CoreQuadHot::default(); 2],
            tiles_ultra: [SonaInterBlockTileHot::default(); 13],
            readouts_ultra: [CoreQuadReadoutHot::default(); 2],
            fir_weights_l_ultra: [[[0; 4]; 4]; 2],
            fir_weights_r_ultra: [[[0; 4]; 4]; 2],
            fir_hist_l_ultra: [0.0; 32],
            fir_hist_r_ultra: [0.0; 32],
            kautz_ultra: [KautzStereoBank4::default(); 2],
            transport_quad3: TransportQuadHotCompact::default(),
            op_p_to_core_ultra_fp16: [[0; 4]; 2],
            phasor_to_core_ultra_fp16: [[0; 4]; 2],
            opt_to_lr_ultra_fp16: [[0; 2]; 4],
            rect_sign_mask_ultra: 0,
        }
    }
}

const _: () = assert!(size_of::<CoreQuadHot>() == 176 && align_of::<CoreQuadHot>() == 16);
const _: () = assert!(size_of::<CoreQuadExtCold>() == 64 && align_of::<CoreQuadExtCold>() == 8);
const _: () =
    assert!(size_of::<SonaInterBlockTileHot>() == 96 && align_of::<SonaInterBlockTileHot>() == 16);
const _: () =
    assert!(size_of::<CoreQuadReadoutHot>() == 96 && align_of::<CoreQuadReadoutHot>() == 8);
const _: () = assert!(
    size_of::<CoreOversamplerLiveHot>() == 232 && align_of::<CoreOversamplerLiveHot>() == 4
);

const _: () = assert!(offset_of!(SonaLiteHotPrefix<ScalarBackend>, sensory_quad) == 2_496);
const _: () = assert!(offset_of!(SonaLiteHotPrefix<ScalarBackend>, transport_quad0) == 2_560);
const _: () = assert!(offset_of!(SonaLiteHotPrefix<ScalarBackend>, tank_dry_mix_eff_fp16) == 4_540);
const _: () = assert!(offset_of!(SonaLiteHotPrefix<ScalarBackend>, g_edge_eff_fp16) == 4_550);
const _: () = assert!(offset_of!(SonaLiteHotPrefix<ScalarBackend>, rect_sign_mask_lite) == 4_604);
const _: () = assert!(offset_of!(SonaLiteHotPrefix<ScalarBackend>, tier) == 4_606);
const _: () = assert!(offset_of!(SonaLiteHotPrefix<ScalarBackend>, flags) == 4_607);
const _: () =
    assert!(offset_of!(SonaLiteHotPrefix<ScalarBackend>, flags) + 1 == SONA_LITE_HOT_BYTES);

const _: () = assert!(
    size_of::<SonaLiteHotPrefix<ScalarBackend>>() == SONA_LITE_HOT_BYTES
        && align_of::<SonaLiteHotPrefix<ScalarBackend>>() == 64
);
const _: () = assert!(
    size_of::<SonaFullHotDelta<ScalarBackend>>() == SONA_FULL_HOT_DELTA_BYTES
        && align_of::<SonaFullHotDelta<ScalarBackend>>() == 64
);
const _: () = assert!(
    size_of::<SonaProHotDelta<ScalarBackend>>() == SONA_PRO_HOT_DELTA_BYTES
        && align_of::<SonaProHotDelta<ScalarBackend>>() == 64
);
const _: () = assert!(
    size_of::<SonaUltraHotDelta<ScalarBackend>>() == SONA_ULTRA_HOT_DELTA_BYTES
        && align_of::<SonaUltraHotDelta<ScalarBackend>>() == 64
);

const _: () =
    assert!(offset_of!(SonaLiteHotPrefix<DefaultMathBackend>, flags) + 1 == SONA_LITE_HOT_BYTES);
const _: () = assert!(
    size_of::<SonaLiteHotPrefix<DefaultMathBackend>>() == SONA_LITE_HOT_BYTES
        && align_of::<SonaLiteHotPrefix<DefaultMathBackend>>() == 64
);
const _: () = assert!(
    size_of::<SonaFullHotDelta<DefaultMathBackend>>() == SONA_FULL_HOT_DELTA_BYTES
        && align_of::<SonaFullHotDelta<DefaultMathBackend>>() == 64
);
const _: () = assert!(
    size_of::<SonaProHotDelta<DefaultMathBackend>>() == SONA_PRO_HOT_DELTA_BYTES
        && align_of::<SonaProHotDelta<DefaultMathBackend>>() == 64
);
const _: () = assert!(
    size_of::<SonaUltraHotDelta<DefaultMathBackend>>() == SONA_ULTRA_HOT_DELTA_BYTES
        && align_of::<SonaUltraHotDelta<DefaultMathBackend>>() == 64
);

#[cfg(test)]
mod tests {
    use super::*;

    /// verify[dsp.head.direct-register-readout]
    /// verify[dsp.head.lower-triangular]
    /// verify[dsp.op-n.core.interblock-tiles]
    #[test]
    fn test_layout_prefix_topology_tile_count_and_duhem_params() {
        assert_eq!(core::mem::size_of::<CoreQuadReadoutHot>(), 96);
        assert_eq!(
            SONA_ULTRA_QUAD_TRAVERSAL_ORDER,
            [0, 4, 8, 1, 5, 9, 2, 6, 3, 7]
        );
        assert_eq!(SONA_INTERBLOCK_TILES.len(), 37);
        assert_eq!(SONA_BLOCK_QUAD_SLOTS[0], [Some(0), Some(4), Some(8), None]);
        let lit = SonaLiteHotPrefix::<ScalarBackend>::empty();
        assert_eq!(lit.tank_dry_mix_eff_fp16, 0);
        assert_eq!(lit.sensory_quad, SensoryQuadHot::zero());

        let mut q = CoreQuadHot::default();
        for l in 0..4 {
            q.svf_g[l] = 0.25;
            q.lru_bias_drive_fp16[l] = f32_to_fp16(if l < 2 { -15.0 } else { 15.0 });
            q.svf_k_nl_fp16[l] = 0;
            q.lin_mix_fp16[l] = 0;
        }
        let ext = CoreQuadExtCold {
            out_gain_fp16: [f32_to_fp16(1.0); 4],
            in_mid_weight_fp16: [f32_to_fp16(0.25); 4],
            in_side_weight_fp16: [f32_to_fp16(0.5); 4],
            lru_stereo_link_fp16: [f32_to_fp16(0.25); 4],
            lru_duhem_gamma_fp16: [f32_to_fp16(12.0); 4],
            lru_signed_mix_fp16: [f32_to_fp16(0.75); 4],
            glu_mix_fp16: [f32_to_fp16(-1.5); 4],
            _reserved_pad: [0; 4],
        };
        let kp = q.to_kernel_params_modulated::<ScalarBackend>(
            &ext,
            CoreQuadModulation {
                g_scale: crate::math::scalar::ScalarVec4([1.0; 4]),
                k_delta: crate::math::scalar::ScalarVec4([0.0; 4]),
                adaa_scale: 1.0,
                bias_delta: 2.0,
                wf_delta: crate::math::scalar::ScalarVec4([0.0; 4]),
                rect_mask4: 0b1010,
            },
        );
        assert_eq!(kp.lru_bias_drive.to_array(), [-13.0, -16.0, 16.0, 13.0]);
        assert_eq!(kp.two_svf_g.to_array(), [0.5; 4]);
        assert_eq!(kp.glu_mix.to_array(), [-1.5; 4]);
        assert_eq!(kp.lru.gamma_duhem.to_array(), [12.0; 4]);
        assert_eq!(kp.lru.signed_mix.to_array(), [0.75; 4]);
        assert_eq!(kp.lru.stereo_link.to_array(), [0.25; 4]);
        assert_eq!(kp.out_gain.to_array(), [1.0; 4]);
        assert_eq!(
            ext.in_mid_weight_vec4::<ScalarBackend>().to_array(),
            [0.25; 4]
        );
        assert_eq!(
            ext.in_side_weight_vec4::<ScalarBackend>().to_array(),
            [0.5; 4]
        );
    }
}
