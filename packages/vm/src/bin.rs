//! Pure `zerocopy 0.8` `.dnam-bin` (`"DNBN"` v5.0) container wire structs, `< 50 ns` validator
//! ([`DnamBinView`]), zero-mutation tier stripper ([`strip_dnam_bin_to_tier`]), and deterministic
//! builder (`#[forbid(unsafe_code)]`, `ADR-0030`, `ref[container.dnam.vm-binary]`,
//! `ref[container.dnam.tier-prefix]`).

pub mod arena_wire;
pub mod builder;
pub mod header;
pub mod view;

pub use arena_wire::{
    AFARS_ALL_FLAGS, AFARS_COND_SW_UNCONDITIONAL, AFARS_CURVE1D_Z_HEAD_COUNT, AFARS_DYN_CHANNELS,
    AFARS_FLAG_ACTIVE, AFARS_FLAG_LOG_INERTIA, AFARS_FLAG_QUAD_LFO, AFARS_MAX_CLIQUE_TERMS,
    AFARS_MAX_CLIQUES, AFARS_MAX_CURVES_1D, AFARS_MAX_DYN_TERMS, AFARS_MAX_KNOTS, AFARS_MAX_SEGS,
    AFARS_MAX_SW_ROWS, AFARS_MAX_TARGETS, AFARS_MAX_TERMS_1D, AFARS_OFF_CLIQUE_TERMS,
    AFARS_OFF_CLIQUE_Z_HEAD, AFARS_OFF_CLIQUES, AFARS_OFF_CURVE1D_Z_HEAD, AFARS_OFF_CURVES_1D,
    AFARS_OFF_DYN_TERMS, AFARS_OFF_DYN_Z_HEAD, AFARS_OFF_SW_ROWS, AFARS_OFF_SW_Z_HEAD,
    AFARS_OFF_TARGET_IDS, AFARS_OFF_TERMS_1D, AFARS_SWITCH_RAMP_DEFAULT_FRAMES,
    AFARS_SWITCH_RAMP_MAX_FRAMES, AFARS_SWITCH_RAMP_MIN_FRAMES, AFARS_TARGET_NONE_RAW,
    AFARS_Z_HEAD_DIM, ARENA0_LITE_BYTES, ARENA1_FULL_CUMULATIVE_BYTES, ARENA1_FULL_DELTA_BYTES,
    ARENA2_PRO_CUMULATIVE_BYTES, ARENA2_PRO_DELTA_BYTES, ARENA3_ULTRA_CUMULATIVE_BYTES,
    ARENA3_ULTRA_DELTA_BYTES, AfarsCliqueHeaderWire, AfarsCliqueTermWire, AfarsDynTermWire,
    AfarsHeader128BWire, AfarsSpline1DHeaderWire, AfarsSpline1DTermWire, AfarsSwitchRowWire,
    AfarsTargetId, AfarsTargetKind, Arena0LiteWire, Arena1FullDeltaWire, Arena2ProDeltaWire,
    Arena3UltraDeltaWire, CONTROL_BUS_AFARS_MAGIC, CONTROL_BUS_AFARS_WIRE_BYTES,
    CONTROL_BUS_V5_BASE, CONTROL_BUS_V5_MAGIC, CONTROL_BUS_V5_WIRE_BYTES, CTRL_BUS_V5_ALL_FLAGS,
    CTRL_BUS_V5_FLAG_ACTIVE, CTRL_BUS_V5_FLAG_LOG_INERTIA, CTRL_BUS_V5_FLAG_QUAD_LFO,
    CTRL_BUS_V5_FLAG_RAT_DIRECT, ControlBusAfarsV5Wire, ControlBusV5Wire, DecodedControlBusV5Meta,
    GRA_V5_DYN_CHANNELS, GRA_V5_NON_ANCHOR_PROTOS, OpTQuadParam, PIPE_CANONICAL_V5_SONA,
    POOLED_QUANTIZER_ROUTE_BYTES, POST_S3_MODAL_QUADS_PER_TIER_DELTA, PooledQParam,
    PooledQuantizerRouteWire, ReflTapParam, SONA_META_GRA_CONTROL_BUS, SONA_META_OS2X,
    SONA_META_RESERVED_MASK, SONA_META_SUPPORTED_MASK, SONA_META_TRANSPORT_LFO,
    SONA_META_TRANSPORT_TAP_GAINS, SONA_V5_CELL_VERSION_MAJOR, SONA_V5_CELL_VERSION_MINOR,
    SONA_V5_META_AND_POOLED_PQ_BYTES, SONA_V5_STRIP_WIRE_BYTES, STRIP_BASES, STRIP_D_STAGE_BYTES,
    STRIP_HIGHWAY_INGRESS_BYTES, STRIP_L_STAGE_BYTES, STRIP_M_STAGE_BYTES,
    STRIP_POST_S3_B_MODAL_BYTES, STRIP_POST_S3_MODAL_BIQUADS, STRIP_RECT_SIGN_MASK_VALID,
    STRIP_S_STAGE_BYTES, STRIPS_PER_TIER_DELTA, SonaCellDescWire, SonaV5AtomicStripWire,
    SonaV5MetaAndPooledPQWire, StripDParam, StripDStageWire, StripLParam, StripLStageWire,
    StripMStageWire, StripSParam, StripSStageWire, T_REFL_BANK_TAPS, T_REFL_BASES,
    TRANSPORT_DELAY_BASES, TRANSPORT_FLAG_EXT_F32, TRANSPORT_REFLECTION_BANK16_WIRE_BYTES,
    TRANSPORT_REFLECTION_TAP_WIRE_BYTES, TransportQuadWire, TransportReflectionBank16Wire,
    TransportReflectionTapWire, UNIFIED_TEMPORAL_ROUTE_BYTES, UnifiedTemporalRouteWire,
    fp16_bits_is_finite, fp16_bits_is_zero, quantize_log_inertia_v5_q8, strip_owner_tier,
};
pub use builder::{DnamBinBuildInput, computed_dnam_bin_byte_len, encode_dnam_bin_into};
#[cfg(feature = "alloc")]
pub use builder::{DnamBinBuildOwnedError, encode_dnam_bin};
pub use header::{
    ARENA_TIER_BYTES, ConditionalClampRuleWire, ControlClampDescriptorWire, DBRM_MAGIC,
    DNBN_FLAG_AUTO_UNITY, DNBN_FLAG_FREEZE_EVICTED_MASK, DNBN_FLAG_RESERVED_HI_MASK,
    DNBN_FLAG_SINGLE_INPUT, DNBN_FLAG_STEREO_OUT, DNBN_FLAG_WET_POLARITY_INV, DNBN_MAGIC,
    DNBN_MAX_REF_RATE_HZ, DNBN_MIN_REF_RATE_HZ, DNBN_VERSION_MAJOR, DNBN_VERSION_MINOR,
    DnamBinHeaderWire, DnamBinRuntimeMetaWire, MAX_NUM_CONTROLS, SONA_CELL_MAGIC, TSYN_ENTRY_BYTES,
    TSYN_FLAG_CLAMP_ONLY, TempoSyncEntryWire, align64,
};
pub use view::{DnamBinView, bind_dnam_bin_prevalidated, strip_dnam_bin_to_tier};

#[cfg(test)]
mod tests {
    use super::*;

    /// verify[container.dnam.tensor-directory]
    #[test]
    fn test_bin_module_constants_align_to_cache_lines() {
        for &size in &ARENA_TIER_BYTES {
            assert_eq!(size % 64, 0);
        }
        assert_eq!(align64(128), 128);
        assert_eq!(align64(129), 192);
        assert_eq!(
            ARENA_TIER_BYTES,
            [
                ARENA0_LITE_BYTES,
                ARENA1_FULL_CUMULATIVE_BYTES,
                ARENA2_PRO_CUMULATIVE_BYTES,
                ARENA3_ULTRA_CUMULATIVE_BYTES,
            ]
        );
    }
}
