//! `SONA v5.0` cold tail storage, `!alloc` [`SonaSlabBacking`], and cumulative [`SonaHotSlab`]
//! container (`4,160 / 6,784 / 12,032 / 21,504 B` exact hot L1D prefix/delta offsets;
//! `#![no_std]`, `!alloc`, `#![forbid(unsafe_code)]`, `ADR-0030`, `ref[arch.tiers.state-ram]`).

#![forbid(unsafe_code)]

use core::fmt;
use core::mem::offset_of;

use dnam_kernels::{
    HilbertH1RemapHistory, OpNPreV4Hoisted, SONA_V5_MAX_STRIPS, SONA_V5_TIER_COUNT, Sharpener3Mono,
    Sharpener3Stereo, StripParamsV5, T1PlusParams,
};
use zerocopy::FromZeros;

use crate::bin::{
    AFARS_MAX_TARGETS, AFARS_Z_HEAD_DIM, AfarsTargetKind, PooledQuantizerRouteWire,
    T_REFL_BANK_TAPS, TransportQuadWire, TransportReflectionBank16Wire, UnifiedTemporalRouteWire,
};
use crate::control::{ControlBus, ControlBusBacking};
use crate::graph::GraphBackend;
use crate::graph::oversample::{
    CoreOversamplerLiveHotV5, CoreOversamplerLiveMono1Ch, CoreOversamplerMasterCold,
    MasterFir1ChBank, MasterFir2ChBank, RenderMode,
};
use crate::graph::pooled_bus::PooledBusQHot;
use crate::graph::t_reflections::{
    T_REFL_INLINE_RING_CAP, TransportReflBank16Hot, TransportReflDampState,
    TransportReflDecodedCold,
};
use crate::graph::transport::ring::{PartitionedSchroederBank, TransportExtRing};
use crate::graph::transport::{
    QuadColdMeta, QuadColdRuntime, QuadCtrlRoute, QuadEffectiveTargets, TRANSPORT_MAX_QUADS,
    TransportModSlots, TransportQuadHotCompact,
};
use crate::graph::zoh::ZohRateContext;
use crate::math::{DefaultMathBackend, ScalarBackend};
use crate::types::{ColdBuf, Tier};

use super::{
    AtomicStripParamsHot, AtomicStripStateHot, FLAG_CROSSBAR_ACTIVE, FLAG_MONO_OUT, FLAG_OS2X,
    FLAG_REFL_EXT_RING, FLAG_SINGLE_INPUT, FLAG_WET_POLARITY_INV, FLAG_XFADE_ACTIVE,
    MAX_T_REFL_BANKS, SONA_FULL_HOT_DELTA_BYTES, SONA_LITE_HOT_BYTES, SONA_PRO_HOT_DELTA_BYTES,
    SONA_ULTRA_HOT_DELTA_BYTES, SonaFullHotDelta, SonaLiteHotPrefix, SonaProHotDelta,
    SonaUltraHotDelta, StripColdMeta, compute_strip_modal_poles_q8,
};

/// Power-of-two capacity (`64` host frames > max `PDC = 38`) for the `1x` dry alignment ring
/// serving `G_di * u_1x[n - PDC]`.
pub const U1X_PDC_RING_CAP: usize = 64;
pub const U1X_PDC_RING_MASK: usize = U1X_PDC_RING_CAP - 1;

const CUM_FULL_OFFSET: usize = SONA_LITE_HOT_BYTES;
const CUM_PRO_OFFSET: usize = CUM_FULL_OFFSET + SONA_FULL_HOT_DELTA_BYTES;
const CUM_ULTRA_OFFSET: usize = CUM_PRO_OFFSET + SONA_PRO_HOT_DELTA_BYTES;
const CUM_COLD_OFFSET: usize = CUM_ULTRA_OFFSET + SONA_ULTRA_HOT_DELTA_BYTES;

const _: () = assert!(U1X_PDC_RING_CAP.is_power_of_two() && U1X_PDC_RING_CAP > 38);
const _: () = assert!(CUM_FULL_OFFSET == 4_160);
const _: () = assert!(CUM_PRO_OFFSET == 6_784);
const _: () = assert!(CUM_ULTRA_OFFSET == 12_032);
const _: () = assert!(CUM_COLD_OFFSET == 21_504);

/// Out-of-L1D `SONA v5.0` cold tail holding unified Arena 0 `ControlBus`, per-strip continuous-time
/// bases & `W_ro_head[8][2][28]`, `modal_poles_q8[16]`, `Master` oversampler, `1Ch` mono `Live`
/// oversampler, gated per-tier `v_T` upsamplers & tier-causal `y_strips_<=q` downsamplers,
/// shared `1x` `y_strips` reflection ring, and `Transport` cold extensions.
#[derive(Debug)]
pub struct SonaColdTail<'a, B: GraphBackend> {
    pub ctrl_bus: Option<ControlBus<'a, B>>,
    pub strip_meta: [StripColdMeta; SONA_V5_MAX_STRIPS],
    pub decoded_strip_params: [StripParamsV5<B::Vec4>; SONA_V5_MAX_STRIPS],
    pub refl_damp: [TransportReflDampState; MAX_T_REFL_BANKS],
    pub refl_decoded: [TransportReflDecodedCold; MAX_T_REFL_BANKS],
    pub refl_ext_ring: ColdBuf<'a, f32>,
    pub transport_quad_meta: [QuadColdMeta; TRANSPORT_MAX_QUADS],
    pub transport_quad_eff: [QuadEffectiveTargets; TRANSPORT_MAX_QUADS],
    pub transport_quad_runtime: [QuadColdRuntime; TRANSPORT_MAX_QUADS],
    pub transport_ext: [TransportExtRing<'a>; TRANSPORT_MAX_QUADS],
    pub transport_schroeder: [PartitionedSchroederBank<'a>; TRANSPORT_MAX_QUADS],
    pub master_os: CoreOversamplerMasterCold,
    pub live_os_mono: CoreOversamplerLiveMono1Ch,
    pub sharpener_1x_mono: Sharpener3Mono,
    /// Per-tier gated `Live 2x` `2Ch` FIR banks (`up31` upsamples `v_T[t]`, `dn47` decimates causal `s_core_<=q`).
    pub tier_live_os_2ch: [CoreOversamplerLiveHotV5; SONA_V5_TIER_COUNT],
    /// Per-tier gated `Live 2x` `1Ch` FIR banks (`0-ULP` mono fast path).
    pub tier_live_os_1ch: [CoreOversamplerLiveMono1Ch; SONA_V5_TIER_COUNT],
    /// Per-tier gated `Master` `2Ch` FIR banks (`up*` upsamples `v_T[t]`, `dn*` decimates causal `s_core_<=q`).
    pub tier_master_os_2ch: [MasterFir2ChBank; SONA_V5_TIER_COUNT],
    /// Per-tier gated `Master` `1Ch` FIR banks (`0-ULP` mono fast path).
    pub tier_master_os_1ch: [MasterFir1ChBank; SONA_V5_TIER_COUNT],
    /// Per-tier gated `1x` (`352.8..384 kHz`) stereo sharpeners for causal `s_core_<=q`.
    pub tier_sharpener_2ch: [Sharpener3Stereo; SONA_V5_TIER_COUNT],
    /// Per-tier gated `1x` (`352.8..384 kHz`) mono sharpeners for causal `s_core_<=q`.
    pub tier_sharpener_1ch: [Sharpener3Mono; SONA_V5_TIER_COUNT],
    pub pooled_q_post: PooledBusQHot,
    pub wire_transport_quads: [TransportQuadWire; TRANSPORT_MAX_QUADS],
    pub wire_quantizer: PooledQuantizerRouteWire,
    pub wire_temporal_route: UnifiedTemporalRouteWire,
    pub wire_refl_banks: [TransportReflectionBank16Wire; MAX_T_REFL_BANKS],
    pub base_phasor_freq_hz: [f32; 4],
    pub base_phasor_init_phase_q32: [u32; 4],
    pub base_g_di_lr: [f32; 2],
    pub base_refl_damp_fc_hz: [[f32; T_REFL_BANK_TAPS]; MAX_T_REFL_BANKS],
    pub base_refl_damp_pole_fp16: [[u16; T_REFL_BANK_TAPS]; MAX_T_REFL_BANKS],
    pub base_op_p_gain: f32,
    pub base_op_t_gain: f32,
    pub tier_gain_trim: [f32; 4],
    pub meta_flags: u32,
    pub max_present_tier: Tier,
    pub retained_tier: Tier,
    pub zoh: ZohRateContext,
    pub latched_target_count: usize,
    pub latched_target_kinds: [Option<AfarsTargetKind>; AFARS_MAX_TARGETS],
    pub latched_target_deltas: [f32; AFARS_MAX_TARGETS],
    pub latched_z_head: [f32; AFARS_Z_HEAD_DIM],
    pub latched_quad_psi: [f32; TRANSPORT_MAX_QUADS],
    pub latched_phasor_rate_oct: f32,
    pub latched_quad_slots: [TransportModSlots; TRANSPORT_MAX_QUADS],
    pub latched_quad_routes: [QuadCtrlRoute; TRANSPORT_MAX_QUADS],
    pub hoisted_initialized: bool,
    pub hoisted_target_bits: [u32; AFARS_MAX_TARGETS],
    pub hoisted_z_head_bits: [u32; AFARS_Z_HEAD_DIM],
    pub ctrl_latch_pending: bool,
    pub op_n_pre_hoisted: OpNPreV4Hoisted,
    pub t1_plus_params: T1PlusParams,
    /// Shared `1x` `u_1x[n - PDC]` dry alignment ring (`64` frames > max `PDC = 38`).
    pub u_1x_ring_l: [f32; U1X_PDC_RING_CAP],
    pub u_1x_ring_r: [f32; U1X_PDC_RING_CAP],
    pub u_1x_ring_pos: usize,
    /// Single shared `1x` `y_strips` reflection history ring (`4,096` frames/ch inline = `85.3 ms` @ `48 kHz`).
    pub y_strips_ring_l: [f32; T_REFL_INLINE_RING_CAP],
    pub y_strips_ring_r: [f32; T_REFL_INLINE_RING_CAP],
    pub y_strips_ring_pos: usize,
    /// Stereo-symmetric `D_0` envelope CIC accumulator feeding `ControlBus` `q_env[0..4]`.
    pub d0_env_accum: [f32; 4],
    pub d0_env_sub_count: u32,
    pub last_d0_q_env: [f32; 4],
    pub rem_hist: HilbertH1RemapHistory,
    pub modal_poles_q8: [(u8, u8); 16],
    pub modal_poles_dirty: bool,
    pub xfade_rem: u16,
    pub xfade_prev_out: [f32; 2],
    /// Remaining frames of the `64`-frame upper-delta live `switch_tier` upshift ramp (`REQ-5.4`).
    pub tier_ramp_rem: u16,
    /// Lower-tier strip boundary preserved `0-ULP` un-muffled during an upward tier switch.
    pub tier_ramp_from_strips: u8,
    /// Lower-tier `T` bank/quad boundary preserved `0-ULP` un-muffled during an upward tier switch.
    pub tier_ramp_from_banks: u8,
    /// Cold runtime bitmask (`bit s == 1` => strip `s` executes; dormant silent upper strips skip at `0` cycles, `0-ULP`).
    pub active_strip_exec_mask: u8,
    pub saturation_flags: u32,
    pub render_mode: RenderMode,
    pub declared_max_delay_48k: u32,
    pub ext_ring_pow2_frames: u8,
    pub dc_blocker_pole_5hz: f32,
    pub active_strips: usize,
    pub active_refl_banks: usize,
    pub active_transport_quads: usize,
}

impl<B: GraphBackend> SonaColdTail<'_, B> {
    /// Creates an unhydrated cold tail with zeroed buffers for `!alloc` initialization.
    #[must_use]
    pub fn empty() -> Self {
        Self {
            ctrl_bus: None,
            strip_meta: [StripColdMeta::identity_silent(); SONA_V5_MAX_STRIPS],
            decoded_strip_params: [StripParamsV5::<B::Vec4>::identity_bypass(); SONA_V5_MAX_STRIPS],
            refl_damp: [TransportReflDampState::zero(); MAX_T_REFL_BANKS],
            refl_decoded: [TransportReflDecodedCold::zero(); MAX_T_REFL_BANKS],
            refl_ext_ring: ColdBuf::Borrowed(&mut []),
            transport_quad_meta: [QuadColdMeta::default(); TRANSPORT_MAX_QUADS],
            transport_quad_eff: [QuadEffectiveTargets::default(); TRANSPORT_MAX_QUADS],
            transport_quad_runtime: [QuadColdRuntime::default(); TRANSPORT_MAX_QUADS],
            transport_ext: [
                TransportExtRing::none(),
                TransportExtRing::none(),
                TransportExtRing::none(),
                TransportExtRing::none(),
            ],
            transport_schroeder: [
                PartitionedSchroederBank::disabled(),
                PartitionedSchroederBank::disabled(),
                PartitionedSchroederBank::disabled(),
                PartitionedSchroederBank::disabled(),
            ],
            master_os: CoreOversamplerMasterCold::new(),
            live_os_mono: CoreOversamplerLiveMono1Ch::new(),
            sharpener_1x_mono: Sharpener3Mono::new(),
            tier_live_os_2ch: [CoreOversamplerLiveHotV5::new(); SONA_V5_TIER_COUNT],
            tier_live_os_1ch: [CoreOversamplerLiveMono1Ch::new(); SONA_V5_TIER_COUNT],
            tier_master_os_2ch: [MasterFir2ChBank::new(); SONA_V5_TIER_COUNT],
            tier_master_os_1ch: [MasterFir1ChBank::new(); SONA_V5_TIER_COUNT],
            tier_sharpener_2ch: [Sharpener3Stereo::new(); SONA_V5_TIER_COUNT],
            tier_sharpener_1ch: [Sharpener3Mono::new(); SONA_V5_TIER_COUNT],
            pooled_q_post: PooledBusQHot::zero(),
            wire_transport_quads: [TransportQuadWire::new_zeroed(); TRANSPORT_MAX_QUADS],
            wire_quantizer: PooledQuantizerRouteWire::new_zeroed(),
            wire_temporal_route: UnifiedTemporalRouteWire::new_zeroed(),
            wire_refl_banks: [TransportReflectionBank16Wire::new_zeroed(); MAX_T_REFL_BANKS],
            base_phasor_freq_hz: [0.0; 4],
            base_phasor_init_phase_q32: [0; 4],
            base_g_di_lr: [0.0; 2],
            base_refl_damp_fc_hz: [[0.0; T_REFL_BANK_TAPS]; MAX_T_REFL_BANKS],
            base_refl_damp_pole_fp16: [[0; T_REFL_BANK_TAPS]; MAX_T_REFL_BANKS],
            base_op_p_gain: 0.0,
            base_op_t_gain: 0.0,
            tier_gain_trim: [1.0; 4],
            meta_flags: 0,
            max_present_tier: Tier::Lite,
            retained_tier: Tier::Lite,
            zoh: ZohRateContext::default(),
            latched_target_count: 0,
            latched_target_kinds: [None; AFARS_MAX_TARGETS],
            latched_target_deltas: [0.0; AFARS_MAX_TARGETS],
            latched_z_head: [0.0; AFARS_Z_HEAD_DIM],
            latched_quad_psi: [0.0; TRANSPORT_MAX_QUADS],
            latched_phasor_rate_oct: 0.0,
            latched_quad_slots: [TransportModSlots::default(); TRANSPORT_MAX_QUADS],
            latched_quad_routes: [QuadCtrlRoute::default(); TRANSPORT_MAX_QUADS],
            hoisted_initialized: false,
            hoisted_target_bits: [0; AFARS_MAX_TARGETS],
            hoisted_z_head_bits: [0; AFARS_Z_HEAD_DIM],
            ctrl_latch_pending: false,
            op_n_pre_hoisted: OpNPreV4Hoisted::bypass(),
            t1_plus_params: T1PlusParams::new_96k_default(),
            u_1x_ring_l: [0.0; U1X_PDC_RING_CAP],
            u_1x_ring_r: [0.0; U1X_PDC_RING_CAP],
            u_1x_ring_pos: 0,
            y_strips_ring_l: [0.0; T_REFL_INLINE_RING_CAP],
            y_strips_ring_r: [0.0; T_REFL_INLINE_RING_CAP],
            y_strips_ring_pos: 0,
            d0_env_accum: [0.0; 4],
            d0_env_sub_count: 0,
            last_d0_q_env: [0.0; 4],
            rem_hist: HilbertH1RemapHistory::default(),
            modal_poles_q8: [(0, 0); 16],
            modal_poles_dirty: true,
            xfade_rem: 0,
            xfade_prev_out: [0.0; 2],
            tier_ramp_rem: 0,
            tier_ramp_from_strips: 0,
            tier_ramp_from_banks: 0,
            active_strip_exec_mask: 1,
            saturation_flags: 0,
            render_mode: RenderMode::Live,
            declared_max_delay_48k: 0,
            ext_ring_pow2_frames: 0,
            dc_blocker_pole_5hz: crate::math::TANK_DC_BLOCKER_48K_F32,
            active_strips: 1,
            active_refl_banks: 1,
            active_transport_quads: 1,
        }
    }
}

/// Caller-supplied `!alloc` cold backing buffers required to hydrate a [`SonaHotSlab`].
pub struct SonaSlabBacking<'a, B: GraphBackend = DefaultMathBackend> {
    pub control_bus: ControlBusBacking<'a>,
    /// Optional `65,536`-float (`2 x 32,768`) stereo `1x` `y_strips` ring for high-sample-rate
    /// reflection lags exceeding `4,093` host samples (`&mut []` when lags fit inline `4,096` frames).
    pub refl_ext_ring: &'a mut [f32],
    pub transport_ext_fp16: [&'a mut [u16]; TRANSPORT_MAX_QUADS],
    pub transport_ext_f32: [&'a mut [f32]; TRANSPORT_MAX_QUADS],
    pub transport_schroeder: [&'a mut [f32]; TRANSPORT_MAX_QUADS],
    pub cold_tail: &'a mut [SonaColdTail<'a, B>; 1],
}

impl<B: GraphBackend> fmt::Debug for SonaSlabBacking<'_, B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SonaSlabBacking")
            .field("refl_ext_ring_len", &self.refl_ext_ring.len())
            .finish()
    }
}

/// Complete `SONA v5.0` cache-locked execution slab (`4,160 / 6,784 / 12,032 / 21,504 B` exact
/// hot L1D tiers strictly preceding the out-of-L1D [`SonaColdTail`] pointer).
#[repr(C, align(64))]
#[derive(Debug)]
pub struct SonaHotSlab<'a, B: GraphBackend = DefaultMathBackend> {
    pub lite: SonaLiteHotPrefix,
    pub full_delta: SonaFullHotDelta,
    pub pro_delta: SonaProHotDelta,
    pub ultra_delta: SonaUltraHotDelta,
    pub(crate) cold: ColdBuf<'a, SonaColdTail<'a, B>>,
}

const _: () = assert!(offset_of!(SonaHotSlab<'static, ScalarBackend>, lite) == 0);
const _: () =
    assert!(offset_of!(SonaHotSlab<'static, ScalarBackend>, full_delta) == CUM_FULL_OFFSET);
const _: () = assert!(offset_of!(SonaHotSlab<'static, ScalarBackend>, pro_delta) == CUM_PRO_OFFSET);
const _: () =
    assert!(offset_of!(SonaHotSlab<'static, ScalarBackend>, ultra_delta) == CUM_ULTRA_OFFSET);
const _: () = assert!(offset_of!(SonaHotSlab<'static, ScalarBackend>, cold) == CUM_COLD_OFFSET);
const _: () =
    assert!(offset_of!(SonaHotSlab<'static, DefaultMathBackend>, full_delta) == CUM_FULL_OFFSET);
const _: () =
    assert!(offset_of!(SonaHotSlab<'static, DefaultMathBackend>, pro_delta) == CUM_PRO_OFFSET);
const _: () =
    assert!(offset_of!(SonaHotSlab<'static, DefaultMathBackend>, ultra_delta) == CUM_ULTRA_OFFSET);
const _: () =
    assert!(offset_of!(SonaHotSlab<'static, DefaultMathBackend>, cold) == CUM_COLD_OFFSET);

impl<'a, B: GraphBackend> SonaHotSlab<'a, B> {
    /// Returns the exact cumulative `Live 2x` hot L1D footprint for `tier` (`4,160 / 6,784 / 12,032 / 21,504 B`).
    #[inline(always)]
    #[must_use]
    pub const fn active_hot_bytes(tier: Tier) -> usize {
        match tier {
            Tier::Lite => CUM_FULL_OFFSET,
            Tier::Full => CUM_PRO_OFFSET,
            Tier::Pro => CUM_ULTRA_OFFSET,
            Tier::Ultra => CUM_COLD_OFFSET,
        }
    }

    #[inline(always)]
    #[must_use]
    pub fn cold(&self) -> &SonaColdTail<'a, B> {
        &self.cold.as_slice()[0]
    }

    #[inline(always)]
    pub fn cold_mut(&mut self) -> &mut SonaColdTail<'a, B> {
        &mut self.cold.as_mut_slice()[0]
    }

    #[inline(always)]
    #[must_use]
    pub const fn has_flag(&self, mask: u8) -> bool {
        (self.lite.flags & mask) != 0
    }

    #[inline(always)]
    pub fn set_flag(&mut self, mask: u8, enabled: bool) {
        if enabled {
            self.lite.flags |= mask;
        } else {
            self.lite.flags &= !mask;
        }
    }

    #[inline(always)]
    #[must_use]
    pub const fn os2x(&self) -> bool {
        self.has_flag(FLAG_OS2X)
    }

    #[inline(always)]
    #[must_use]
    pub const fn mono_out(&self) -> bool {
        self.has_flag(FLAG_MONO_OUT)
    }

    #[inline(always)]
    #[must_use]
    pub const fn single_input(&self) -> bool {
        self.has_flag(FLAG_SINGLE_INPUT)
    }

    #[inline(always)]
    #[must_use]
    pub const fn crossbar_active(&self) -> bool {
        self.has_flag(FLAG_CROSSBAR_ACTIVE)
    }

    #[inline(always)]
    #[must_use]
    pub const fn xfade_active(&self) -> bool {
        self.has_flag(FLAG_XFADE_ACTIVE)
    }

    #[inline(always)]
    #[must_use]
    pub const fn refl_ext_ring_active(&self) -> bool {
        self.has_flag(FLAG_REFL_EXT_RING)
    }

    #[inline(always)]
    #[must_use]
    pub const fn wet_polarity_inv(&self) -> bool {
        self.has_flag(FLAG_WET_POLARITY_INV)
    }

    /// Returns `DNPR` `modal_poles_q8[16]` across active strips `0..active_strips`, computing
    /// lazily without copying `strip_meta` whenever `modal_poles_dirty` is set.
    #[must_use]
    pub fn modal_poles_q8(&self) -> [(u8, u8); 16] {
        let cold = self.cold();
        if !cold.modal_poles_dirty {
            return cold.modal_poles_q8;
        }
        let hots = [
            &self.lite.strip0_params,
            &self.full_delta.strip1_params,
            &self.pro_delta.strips_pro_params[0],
            &self.pro_delta.strips_pro_params[1],
            &self.ultra_delta.strips_ultra_params[0],
            &self.ultra_delta.strips_ultra_params[1],
            &self.ultra_delta.strips_ultra_params[2],
            &self.ultra_delta.strips_ultra_params[3],
        ];
        compute_strip_modal_poles_q8(&cold.strip_meta, &hots, cold.active_strips)
    }

    /// Recomputes and caches `DNPR` `modal_poles_q8[16]` and synchronizes pre-decoded cold strip
    /// and reflection caches across active strips `0..active_strips`.
    pub fn refresh_modal_poles_q8(&mut self) {
        self.sync_decoded_strip_and_refl_caches();
        self.cold_mut().modal_poles_dirty = true;
        let poles = self.modal_poles_q8();
        let cold = self.cold_mut();
        cold.modal_poles_q8 = poles;
        cold.modal_poles_dirty = false;
    }

    /// Synchronizes cold pre-decoded `StripParamsV5<B::Vec4>` and `TransportReflDecodedCold`
    /// caches from hot strip and reflection descriptors (`0` allocations).
    pub fn sync_decoded_strip_and_refl_caches(&mut self) {
        let hots_strip = [
            &self.lite.strip0_params,
            &self.full_delta.strip1_params,
            &self.pro_delta.strips_pro_params[0],
            &self.pro_delta.strips_pro_params[1],
            &self.ultra_delta.strips_ultra_params[0],
            &self.ultra_delta.strips_ultra_params[1],
            &self.ultra_delta.strips_ultra_params[2],
            &self.ultra_delta.strips_ultra_params[3],
        ];
        let hots_refl = [
            &self.lite.t_refl_lite,
            &self.full_delta.t_refl_full,
            &self.pro_delta.t_refl_pro,
            &self.ultra_delta.t_refl_ultra,
        ];
        let cold = &mut self.cold.as_mut_slice()[0];
        for s in 0..SONA_V5_MAX_STRIPS {
            cold.decoded_strip_params[s] =
                hots_strip[s].decode_to_kernel_params::<B>(&cold.strip_meta[s]);
        }
        for b in 0..MAX_T_REFL_BANKS {
            cold.refl_decoded[b] = TransportReflDecodedCold::from_hot::<B>(hots_refl[b]);
        }
        self.recompute_active_strip_exec_mask();
    }

    /// Recomputes cold `active_strip_exec_mask: u8` (`bit 0` always `1` for `Strip 0` `D_0` CIC
    /// accumulation; upper strip `s >= 1` is `1` iff it has active ingress AND non-zero static or
    /// head-modulated readout, enabling `0-ULP` skipping of silent dormant upper strips).
    pub fn recompute_active_strip_exec_mask(&mut self) {
        let hots_strip = [
            &self.lite.strip0_params,
            &self.full_delta.strip1_params,
            &self.pro_delta.strips_pro_params[0],
            &self.pro_delta.strips_pro_params[1],
            &self.ultra_delta.strips_ultra_params[0],
            &self.ultra_delta.strips_ultra_params[1],
            &self.ultra_delta.strips_ultra_params[2],
            &self.ultra_delta.strips_ultra_params[3],
        ];
        let cold = &mut self.cold.as_mut_slice()[0];
        let active_strips = cold.active_strips.min(SONA_V5_MAX_STRIPS);
        let mut mask = 1_u8;
        for s in 1..active_strips {
            let hot = hots_strip[s];
            let has_ingress = hot.w_in_mid_fp16.iter().any(|&w| (w & 0x7FFF) != 0)
                || hot.w_in_side_fp16.iter().any(|&w| (w & 0x7FFF) != 0)
                || hot.hwy_active != 0
                || hot.vt_active != 0;
            if !has_ingress {
                continue;
            }
            let has_eff_ro = hot.g_strip != 0.0
                && (hot.w_ro_eff[0]
                    .iter()
                    .any(|&w| (w.to_bits() & 0x7FFF_FFFF) != 0)
                    || hot.w_ro_eff[1]
                        .iter()
                        .any(|&w| (w.to_bits() & 0x7FFF_FFFF) != 0));
            let has_head_ro = !has_eff_ro
                && cold.strip_meta[s].w_ro_head_fp16.iter().any(|m| {
                    m[0].iter().any(|&w| (w & 0x7FFF) != 0)
                        || m[1].iter().any(|&w| (w & 0x7FFF) != 0)
                });
            if has_eff_ro || has_head_ro {
                mask |= 1_u8 << s;
            }
        }
        cold.active_strip_exec_mask = mask;
    }

    /// Returns an immutable reference to hot strip state `s in 0..8`.
    #[inline(always)]
    #[must_use]
    pub fn strip_state(&self, s: usize) -> &AtomicStripStateHot {
        match s {
            0 => &self.lite.strip0_state,
            1 => &self.full_delta.strip1_state,
            2 => &self.pro_delta.strips_pro_state[0],
            3 => &self.pro_delta.strips_pro_state[1],
            4..=7 => &self.ultra_delta.strips_ultra_state[s - 4],
            _ => &self.lite.strip0_state,
        }
    }

    /// Returns a mutable reference to hot strip state `s in 0..8`.
    #[inline(always)]
    pub fn strip_state_mut(&mut self, s: usize) -> &mut AtomicStripStateHot {
        match s {
            0 => &mut self.lite.strip0_state,
            1 => &mut self.full_delta.strip1_state,
            2 => &mut self.pro_delta.strips_pro_state[0],
            3 => &mut self.pro_delta.strips_pro_state[1],
            4..=7 => &mut self.ultra_delta.strips_ultra_state[s - 4],
            _ => &mut self.lite.strip0_state,
        }
    }

    /// Returns an immutable reference to hot strip params `s in 0..8`.
    #[inline(always)]
    #[must_use]
    pub fn strip_params(&self, s: usize) -> &AtomicStripParamsHot {
        match s {
            0 => &self.lite.strip0_params,
            1 => &self.full_delta.strip1_params,
            2 => &self.pro_delta.strips_pro_params[0],
            3 => &self.pro_delta.strips_pro_params[1],
            4..=7 => &self.ultra_delta.strips_ultra_params[s - 4],
            _ => &self.lite.strip0_params,
        }
    }

    /// Returns a mutable reference to hot strip params `s in 0..8`.
    #[inline(always)]
    pub fn strip_params_mut(&mut self, s: usize) -> &mut AtomicStripParamsHot {
        match s {
            0 => &mut self.lite.strip0_params,
            1 => &mut self.full_delta.strip1_params,
            2 => &mut self.pro_delta.strips_pro_params[0],
            3 => &mut self.pro_delta.strips_pro_params[1],
            4..=7 => &mut self.ultra_delta.strips_ultra_params[s - 4],
            _ => &mut self.lite.strip0_params,
        }
    }

    /// Returns an immutable reference to `TransportReflBank16Hot` `b in 0..4`.
    #[inline(always)]
    #[must_use]
    pub fn t_refl_bank(&self, b: usize) -> &TransportReflBank16Hot {
        match b {
            0 => &self.lite.t_refl_lite,
            1 => &self.full_delta.t_refl_full,
            2 => &self.pro_delta.t_refl_pro,
            _ => &self.ultra_delta.t_refl_ultra,
        }
    }

    /// Returns a mutable reference to `TransportReflBank16Hot` `b in 0..4`.
    #[inline(always)]
    pub fn t_refl_bank_mut(&mut self, b: usize) -> &mut TransportReflBank16Hot {
        match b {
            0 => &mut self.lite.t_refl_lite,
            1 => &mut self.full_delta.t_refl_full,
            2 => &mut self.pro_delta.t_refl_pro,
            _ => &mut self.ultra_delta.t_refl_ultra,
        }
    }

    /// Returns an immutable reference to `TransportQuadHotCompact` `q in 0..4`.
    #[inline(always)]
    #[must_use]
    pub fn transport_quad_hot(&self, q: usize) -> &TransportQuadHotCompact {
        match q {
            0 => &self.lite.transport_quad0,
            1 => &self.full_delta.transport_quad1,
            2 => &self.pro_delta.transport_quad2,
            _ => &self.ultra_delta.transport_quad3,
        }
    }

    /// Returns a mutable reference to `TransportQuadHotCompact` `q in 0..4`.
    #[inline(always)]
    pub fn transport_quad_hot_mut(&mut self, q: usize) -> &mut TransportQuadHotCompact {
        match q {
            0 => &mut self.lite.transport_quad0,
            1 => &mut self.full_delta.transport_quad1,
            2 => &mut self.pro_delta.transport_quad2,
            _ => &mut self.ultra_delta.transport_quad3,
        }
    }

    /// Returns `[L, R]` `opt_to_lr` `v_T` crossbar tap weights for global transport line `idx in 0..16`.
    #[inline(always)]
    #[must_use]
    pub fn opt_to_lr_fp16(&self, idx: usize) -> [u16; 2] {
        match idx {
            0..=3 => self.lite.opt_to_lr_lite_fp16[idx],
            4..=7 => self.full_delta.opt_to_lr_full_fp16[idx - 4],
            8..=11 => self.pro_delta.opt_to_lr_pro_fp16[idx - 8],
            12..=15 => self.ultra_delta.opt_to_lr_ultra_fp16[idx - 12],
            _ => [0, 0],
        }
    }

    /// Sets `[L, R]` `opt_to_lr` `v_T` crossbar tap weights for global transport line `idx in 0..16`.
    #[inline(always)]
    pub fn set_opt_to_lr_fp16(&mut self, idx: usize, val: [u16; 2]) {
        match idx {
            0..=3 => self.lite.opt_to_lr_lite_fp16[idx] = val,
            4..=7 => self.full_delta.opt_to_lr_full_fp16[idx - 4] = val,
            8..=11 => self.pro_delta.opt_to_lr_pro_fp16[idx - 8] = val,
            12..=15 => self.ultra_delta.opt_to_lr_ultra_fp16[idx - 12] = val,
            _ => {}
        }
    }

    /// Returns `true` iff every active strip, `D_0` front sensory stage, `P`, `G_di`, and `v_T`
    /// tap routing qualify for the `1 -> 1` `KernelVec4` + `1Ch` mono fast path (`0-ULP` parity
    /// with centered stereo, `REQ-7.4`).
    #[inline(always)]
    #[must_use]
    pub fn can_use_mono_fast_path(&self) -> bool {
        if !self.single_input() || !self.mono_out() {
            return false;
        }
        if !self.lite.d0_front.is_mono_symmetric() {
            return false;
        }
        if self.lite.g_di_lr[0].to_bits() != self.lite.g_di_lr[1].to_bits()
            || self.lite.slot31_lr_gain_fp16[0] != self.lite.slot31_lr_gain_fp16[1]
            || self.lite.q_pre_mix_fp16 != 0
            || self.lite.q_post_mix_fp16 != 0
        {
            return false;
        }
        let cold = self.cold();
        let mut s = 0_usize;
        while s < cold.active_strips {
            if self.strip_params(s).mono_eligible == 0 {
                return false;
            }
            s += 1;
        }
        if self.lite.vt_tier_active_mask != 0 {
            // Stereo `v_T` taps require stereo core execution unless `opt_to_lr` is unused.
            return false;
        }
        let one_fp16 = crate::math::f32_to_fp16(1.0);
        if self.crossbar_active() {
            let mut j = 0_usize;
            while j < 4 {
                if self.lite.phasor_st_cos_fp16[j] != one_fp16
                    || self.lite.phasor_st_sin_fp16[j] != 0
                {
                    return false;
                }
                j += 1;
            }
        }
        true
    }
}
