//! Prefix-ordered L1D `SonaHotSlab` (`4,608 / 7,040 / 10,304 / 13,568 B`) layouts and
//! canonical Matryoshka topology constants (`#![no_std]`, `#![forbid(unsafe_code)]`, `ref[arch.tiers.state-ram]`).

#![forbid(unsafe_code)]

pub mod cache;
pub mod cold;
pub mod core_types;

use core::mem::{align_of, offset_of, size_of};

use dnam_kernels::{
    HilbertH1StereoKernel, MAX_CORE_QUADS_V4, MAX_SONA_TILES_V4, MAX_TOTAL_SONA_LANES_V4,
    NUM_SONA_BLOCKS_V4, OpNPreV4HotState, PhasorQ32Bank4, SONA_V4_BLOCK_QUAD_SLOTS,
    SONA_V4_CORE_QUAD_BLOCK_AND_LOCAL, SONA_V4_INTERBLOCK_TILES,
    SONA_V4_ULTRA_QUAD_TRAVERSAL_ORDER, SonaBlockStateStereo8, StereoVec8, T1DcBlockerStereo,
    T1PlusKernel,
};

use crate::graph::GraphBackend;
use crate::graph::convolver::kautz::KautzStereoBank4;
use crate::graph::oversample::CoreOversamplerLiveHot;
use crate::graph::sensory::SensoryQuadHot;
use crate::graph::transport::TransportQuadHotCompact;
use crate::graph::transport::ring::TRANSPORT_INLINE_QUAD0_CAP;
use crate::math::{DefaultMathBackend, ScalarBackend, f32_to_fp16};
use crate::types::Tier;

pub use cache::{
    CoreDecodedCache, refresh_core_static_cache, refresh_sensory_regs_cache, sync_tile_cols_cache,
};
pub use cold::{SonaColdTail, SonaHotSlab, SonaSlabBacking, TierCrossbarSnapshot};
pub use core_types::{
    CoreQuadExtCold, CoreQuadHot, CoreQuadModulation, CoreQuadReadoutHot, CoreQuadReadoutRegs,
    CrossbarFrame, FrontSvfHot, SonaInterBlockTileHot,
};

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
/// Hot slab flag: one or more `Block-0 Matched Front SVF Pre-Bank` quads are non-bypassed.
pub const FLAG_FRONT_SVF_ACTIVE: u8 = 1 << 7;
/// Fixed linear crossfade duration across runtime tier switches (`48` host frames).
pub const TIER_SWITCH_XFADE_SAMPLES: u16 = 48;

/// Exact byte footprint of [`SonaLiteHotPrefix`] (`4,608 B <= 4,608 B` = `72 CL`).
pub const SONA_LITE_HOT_BYTES: usize = 4_608;
/// Exact byte delta of [`SonaFullHotDelta`] (`2,432 B` = `38 CL`).
pub const SONA_FULL_HOT_DELTA_BYTES: usize = 2_432;
/// Exact byte delta of [`SonaProHotDelta`] (`3,264 B` = `51 CL`).
pub const SONA_PRO_HOT_DELTA_BYTES: usize = 3_264;
/// Exact byte delta of [`SonaUltraHotDelta`] (`3,264 B` = `51 CL`).
pub const SONA_ULTRA_HOT_DELTA_BYTES: usize = 3_264;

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

/// Contiguous `4,608 B` (`72 CL`) L1D hot prefix holding every `Tier::Lite` audio state and weight.
#[repr(C, align(64))]
#[derive(Clone, Debug)]
pub struct SonaLiteHotPrefix<B: GraphBackend> {
    pub core_states: [SonaBlockStateStereo8<B::Stereo8>; 4],
    pub core_block0_phs_lite: [B::Stereo8; 2],
    pub front_state_lite: [B::Stereo8; 2],
    pub core_quads: [CoreQuadHot; 4],
    pub front_svf_lite: FrontSvfHot,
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
    /// `slot 31 L/R` stereo differential quadrature AM linear gain `[L, R]` (`1.0` at `StarCenter`).
    pub slot31_lr_gain_fp16: [u16; 2],
    pub _pad_tail_u16: [u16; 2],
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
            front_state_lite: [B::Stereo8::zero(); 2],
            core_quads: [CoreQuadHot::default(); 4],
            front_svf_lite: FrontSvfHot::default(),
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
            slot31_lr_gain_fp16: [f32_to_fp16(1.0); 2],
            _pad_tail_u16: [0; 2],
            rect_sign_mask_lite: 0,
            tier: Tier::Lite,
            flags: 0,
        }
    }
}

/// `Tier::Full` hot delta (`2,432 B` = `38 CL`).
#[repr(C, align(64))]
#[derive(Clone, Debug)]
pub struct SonaFullHotDelta<B: GraphBackend> {
    pub core_states_full: [SonaBlockStateStereo8<B::Stereo8>; 2],
    pub core_block0_phs_full: [B::Stereo8; 2],
    pub front_state_full: [B::Stereo8; 2],
    pub core_quads_full: [CoreQuadHot; 2],
    pub front_svf_full: FrontSvfHot,
    pub tiles_full: [SonaInterBlockTileHot; 8],
    pub readouts_full: [CoreQuadReadoutHot; 2],
    pub fir_weights_l_full: [[[u16; 4]; 4]; 1],
    pub fir_weights_r_full: [[[u16; 4]; 4]; 1],
    pub fir_hist_l_full: [f32; 16],
    pub fir_hist_r_full: [f32; 16],
    pub kautz_full: [KautzStereoBank4; 1],
    pub transport_quad1: TransportQuadHotCompact,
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
            front_state_full: [B::Stereo8::zero(); 2],
            core_quads_full: [CoreQuadHot::default(); 2],
            front_svf_full: FrontSvfHot::default(),
            tiles_full: [SonaInterBlockTileHot::default(); 8],
            readouts_full: [CoreQuadReadoutHot::default(); 2],
            fir_weights_l_full: [[[0; 4]; 4]; 1],
            fir_weights_r_full: [[[0; 4]; 4]; 1],
            fir_hist_l_full: [0.0; 16],
            fir_hist_r_full: [0.0; 16],
            kautz_full: [KautzStereoBank4::default(); 1],
            transport_quad1: TransportQuadHotCompact::default(),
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

/// `Tier::Ultra` hot delta (`3,264 B` = `51 CL`).
#[repr(C, align(64))]
#[derive(Clone, Debug)]
pub struct SonaUltraHotDelta<B: GraphBackend> {
    pub core_states_ultra: [SonaBlockStateStereo8<B::Stereo8>; 2],
    pub core_block0_phs_ultra: [B::Stereo8; 2],
    pub front_state_ultra: [B::Stereo8; 2],
    pub core_quads_ultra: [CoreQuadHot; 2],
    pub front_svf_ultra: FrontSvfHot,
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
            front_state_ultra: [B::Stereo8::zero(); 2],
            core_quads_ultra: [CoreQuadHot::default(); 2],
            front_svf_ultra: FrontSvfHot::default(),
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

const _: () = assert!(
    size_of::<CoreOversamplerLiveHot>() == 232 && align_of::<CoreOversamplerLiveHot>() == 4
);

const _: () = assert!(offset_of!(SonaLiteHotPrefix<ScalarBackend>, front_state_lite) == 576);
const _: () = assert!(offset_of!(SonaLiteHotPrefix<ScalarBackend>, front_svf_lite) == 1_344);
const _: () = assert!(offset_of!(SonaLiteHotPrefix<ScalarBackend>, sensory_quad) == 2_608);
const _: () = assert!(offset_of!(SonaLiteHotPrefix<ScalarBackend>, transport_quad0) == 2_672);
const _: () = assert!(offset_of!(SonaLiteHotPrefix<ScalarBackend>, tank_dry_mix_eff_fp16) == 4_572);
const _: () = assert!(offset_of!(SonaLiteHotPrefix<ScalarBackend>, g_edge_eff_fp16) == 4_582);
const _: () = assert!(offset_of!(SonaLiteHotPrefix<ScalarBackend>, slot31_lr_gain_fp16) == 4_596);
const _: () = assert!(offset_of!(SonaLiteHotPrefix<ScalarBackend>, rect_sign_mask_lite) == 4_604);
const _: () = assert!(offset_of!(SonaLiteHotPrefix<ScalarBackend>, tier) == 4_606);
const _: () = assert!(offset_of!(SonaLiteHotPrefix<ScalarBackend>, flags) == 4_607);
const _: () =
    assert!(offset_of!(SonaLiteHotPrefix<ScalarBackend>, flags) + 1 == SONA_LITE_HOT_BYTES);
const _: () = assert!(offset_of!(SonaFullHotDelta<ScalarBackend>, front_state_full) == 320);
const _: () = assert!(offset_of!(SonaFullHotDelta<ScalarBackend>, front_svf_full) == 736);
const _: () = assert!(offset_of!(SonaUltraHotDelta<ScalarBackend>, front_state_ultra) == 320);
const _: () = assert!(offset_of!(SonaUltraHotDelta<ScalarBackend>, front_svf_ultra) == 736);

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

const _: () = assert!(offset_of!(SonaLiteHotPrefix<DefaultMathBackend>, front_state_lite) == 576);
const _: () =
    assert!(offset_of!(SonaLiteHotPrefix<DefaultMathBackend>, flags) + 1 == SONA_LITE_HOT_BYTES);
const _: () = assert!(offset_of!(SonaFullHotDelta<DefaultMathBackend>, front_state_full) == 320);
const _: () = assert!(offset_of!(SonaUltraHotDelta<DefaultMathBackend>, front_state_ultra) == 320);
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
    fn test_layout_prefix_topology_tile_count_and_flags() {
        assert_eq!(core::mem::size_of::<CoreQuadReadoutHot>(), 96);
        assert_eq!(
            SONA_ULTRA_QUAD_TRAVERSAL_ORDER,
            [0, 4, 8, 1, 5, 9, 2, 6, 3, 7]
        );
        assert_eq!(SONA_INTERBLOCK_TILES.len(), 37);
        assert_eq!(SONA_BLOCK_QUAD_SLOTS[0], [Some(0), Some(4), Some(8), None]);
        assert_eq!(FLAG_FRONT_SVF_ACTIVE, 1 << 7);
        let lit = SonaLiteHotPrefix::<ScalarBackend>::empty();
        assert_eq!(lit.tank_dry_mix_eff_fp16, 0);
        assert_eq!(lit.sensory_quad, SensoryQuadHot::zero());
        assert_eq!(lit.front_svf_lite, FrontSvfHot::default());
    }
}
