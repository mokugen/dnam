//! Declarative `#[repr(C)]` `zerocopy 0.8` `SONA v5.0` wire constants, tier-arena layouts, and
//! continuous-time block types (`ADR-0030`, `ref[container.dnam.vm-binary]`,
//! `ref[container.dnam.tier-prefix]`).

#![forbid(unsafe_code)]

pub mod afars;
pub mod arenas;
pub mod blocks;
pub mod control_bus;
pub mod strip;
pub mod v5_blocks;

pub use afars::{
    AFARS_ALL_FLAGS, AFARS_COND_SW_UNCONDITIONAL, AFARS_CURVE1D_Z_HEAD_COUNT, AFARS_DYN_CHANNELS,
    AFARS_FLAG_ACTIVE, AFARS_FLAG_LOG_INERTIA, AFARS_FLAG_QUAD_LFO, AFARS_MAX_CLIQUE_TERMS,
    AFARS_MAX_CLIQUES, AFARS_MAX_CURVES_1D, AFARS_MAX_DYN_TERMS, AFARS_MAX_KNOTS, AFARS_MAX_SEGS,
    AFARS_MAX_SW_ROWS, AFARS_MAX_TARGETS, AFARS_MAX_TERMS_1D, AFARS_OFF_CLIQUE_TERMS,
    AFARS_OFF_CLIQUE_Z_HEAD, AFARS_OFF_CLIQUES, AFARS_OFF_CURVE1D_Z_HEAD, AFARS_OFF_CURVES_1D,
    AFARS_OFF_DYN_TERMS, AFARS_OFF_DYN_Z_HEAD, AFARS_OFF_SW_ROWS, AFARS_OFF_SW_Z_HEAD,
    AFARS_OFF_TARGET_IDS, AFARS_OFF_TERMS_1D, AFARS_SWITCH_RAMP_DEFAULT_FRAMES,
    AFARS_SWITCH_RAMP_MAX_FRAMES, AFARS_SWITCH_RAMP_MIN_FRAMES, AFARS_TARGET_NONE_RAW,
    AFARS_Z_HEAD_DIM, AfarsCliqueHeaderWire, AfarsCliqueTermWire, AfarsDynTermWire,
    AfarsHeader128BWire, AfarsSpline1DHeaderWire, AfarsSpline1DTermWire, AfarsSwitchRowWire,
    AfarsTargetId, AfarsTargetKind, CONTROL_BUS_AFARS_MAGIC, CONTROL_BUS_AFARS_WIRE_BYTES,
    ControlBusAfarsV5Wire, OpTQuadParam, PooledQParam, ReflTapParam, StripDParam, StripLParam,
    StripSParam, fp16_bits_is_finite, fp16_bits_is_zero, strip_owner_tier,
};
pub use arenas::{
    ARENA0_LITE_BYTES, ARENA1_FULL_CUMULATIVE_BYTES, ARENA1_FULL_DELTA_BYTES,
    ARENA2_PRO_CUMULATIVE_BYTES, ARENA2_PRO_DELTA_BYTES, ARENA3_ULTRA_CUMULATIVE_BYTES,
    ARENA3_ULTRA_DELTA_BYTES, Arena0LiteWire, Arena1FullDeltaWire, Arena2ProDeltaWire,
    Arena3UltraDeltaWire, CONTROL_BUS_V5_BASE, POST_S3_MODAL_QUADS_PER_TIER_DELTA, STRIP_BASES,
    STRIPS_PER_TIER_DELTA, T_REFL_BASES, TRANSPORT_DELAY_BASES,
};
pub use blocks::{SonaCellDescWire, TransportQuadWire};
pub use control_bus::{
    CONTROL_BUS_V5_MAGIC, CONTROL_BUS_V5_WIRE_BYTES, CTRL_BUS_V5_ALL_FLAGS,
    CTRL_BUS_V5_FLAG_ACTIVE, CTRL_BUS_V5_FLAG_LOG_INERTIA, CTRL_BUS_V5_FLAG_QUAD_LFO,
    CTRL_BUS_V5_FLAG_RAT_DIRECT, ControlBusV5Wire, DecodedControlBusV5Meta, GRA_V5_DYN_CHANNELS,
    GRA_V5_NON_ANCHOR_PROTOS, quantize_log_inertia_v5_q8,
};
pub use strip::{
    SONA_V5_STRIP_WIRE_BYTES, STRIP_D_STAGE_BYTES, STRIP_HIGHWAY_INGRESS_BYTES,
    STRIP_L_STAGE_BYTES, STRIP_M_STAGE_BYTES, STRIP_POST_S3_B_MODAL_BYTES,
    STRIP_POST_S3_MODAL_BIQUADS, STRIP_RECT_SIGN_MASK_VALID, STRIP_S_STAGE_BYTES,
    SonaV5AtomicStripWire, StripDStageWire, StripLStageWire, StripMStageWire, StripSStageWire,
};
pub use v5_blocks::{
    PIPE_CANONICAL_V5_SONA, POOLED_QUANTIZER_ROUTE_BYTES, PooledQuantizerRouteWire,
    SONA_V5_CELL_VERSION_MAJOR, SONA_V5_CELL_VERSION_MINOR, SONA_V5_META_AND_POOLED_PQ_BYTES,
    SonaV5MetaAndPooledPQWire, T_REFL_BANK_TAPS, TRANSPORT_REFLECTION_BANK16_WIRE_BYTES,
    TRANSPORT_REFLECTION_TAP_WIRE_BYTES, TransportReflectionBank16Wire, TransportReflectionTapWire,
    UNIFIED_TEMPORAL_ROUTE_BYTES, UnifiedTemporalRouteWire,
};

/// `sona_meta_flags` bit 4: base `2x` `HB31_LIVE` oversampling active.
pub const SONA_META_OS2X: u32 = 1 << 4;
/// `sona_meta_flags` bit 16: pooled `T` transport tap gains active.
pub const SONA_META_TRANSPORT_TAP_GAINS: u32 = 1 << 16;
/// `sona_meta_flags` bit 18: unified Arena 0 `ControlBus` `GRA` active.
pub const SONA_META_GRA_CONTROL_BUS: u32 = 1 << 18;
/// `sona_meta_flags` bit 20: pooled `T` LFO & modulation active.
pub const SONA_META_TRANSPORT_LFO: u32 = 1 << 20;
/// Supported `sona_meta_flags` mask in `SONA v5.0`.
pub const SONA_META_SUPPORTED_MASK: u32 = SONA_META_OS2X
    | SONA_META_TRANSPORT_TAP_GAINS
    | SONA_META_GRA_CONTROL_BUS
    | SONA_META_TRANSPORT_LFO;
/// Reserved `sona_meta_flags` bits (must strictly equal `0`).
pub const SONA_META_RESERVED_MASK: u32 = !SONA_META_SUPPORTED_MASK;

/// `TransportQuadWire::flags` bit 1: external `f32` delay lines enabled (`Pro` / `Ultra`).
pub const TRANSPORT_FLAG_EXT_F32: u8 = 1 << 1;

const _: () = assert!((SONA_META_RESERVED_MASK & SONA_META_GRA_CONTROL_BUS) == 0);

#[cfg(test)]
mod tests {
    use super::*;
    use core::mem::size_of;

    #[test]
    fn arena_wire_v5_sizes_and_64b_alignment_hold() {
        assert_eq!(size_of::<SonaCellDescWire>(), 16);
        assert_eq!(size_of::<SonaV5MetaAndPooledPQWire>(), 512);
        assert_eq!(size_of::<SonaV5AtomicStripWire>(), 2_624);
        assert_eq!(size_of::<TransportReflectionTapWire>(), 16);
        assert_eq!(size_of::<TransportReflectionBank16Wire>(), 256);
        assert_eq!(size_of::<TransportQuadWire>(), 192);
        assert_eq!(size_of::<ControlBusV5Wire>(), 11_968);
        assert_eq!(ARENA0_LITE_BYTES, 15_552);
        assert_eq!(ARENA1_FULL_CUMULATIVE_BYTES, 18_624);
        assert_eq!(ARENA2_PRO_CUMULATIVE_BYTES, 24_320);
        assert_eq!(ARENA3_ULTRA_CUMULATIVE_BYTES, 35_264);
        assert_eq!(ARENA0_LITE_BYTES % 64, 0);
        assert_eq!(ARENA1_FULL_CUMULATIVE_BYTES % 64, 0);
        assert_eq!(ARENA2_PRO_CUMULATIVE_BYTES % 64, 0);
        assert_eq!(ARENA3_ULTRA_CUMULATIVE_BYTES % 64, 0);
    }
}
