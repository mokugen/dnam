//! Pure `zerocopy 0.8` `.dnam-bin` (`"DNBN"` v5.0) container wire structs, `< 50 ns` validator
//! ([`DnamBinView`]), zero-mutation tier stripper ([`strip_dnam_bin_to_tier`]), and deterministic
//! builder (`#[forbid(unsafe_code)]`, `ADR-0030`, `ref[container.dnam.vm-binary]`,
//! `ref[container.dnam.tier-prefix]`).

pub mod arena_wire;
pub mod builder;
pub mod header;
pub mod view;

pub use arena_wire::{
    ARENA0_LITE_BYTES, ARENA1_FULL_CUMULATIVE_BYTES, ARENA1_FULL_DELTA_BYTES,
    ARENA2_PRO_CUMULATIVE_BYTES, ARENA2_PRO_DELTA_BYTES, ARENA3_ULTRA_CUMULATIVE_BYTES,
    ARENA3_ULTRA_DELTA_BYTES, Arena0LiteWire, Arena1FullDeltaWire, Arena2ProDeltaWire,
    Arena3UltraDeltaWire, CONTROL_BUS_V5_BASE, CONTROL_BUS_V5_MAGIC, CONTROL_BUS_V5_WIRE_BYTES,
    CONVOLVER_EARLY_FIR_BASES, CONVOLVER_KAUTZ_BLOCKS_PER_TIER, CTRL_BUS_V5_ALL_FLAGS,
    CTRL_BUS_V5_FLAG_ACTIVE, CTRL_BUS_V5_FLAG_LOG_INERTIA, CTRL_BUS_V5_FLAG_QUAD_LFO,
    CTRL_BUS_V5_FLAG_RAT_DIRECT, ControlBusV5Wire, ConvolverFir16Wire, ConvolverFir32Wire,
    ConvolverFir48Wire, DecodedControlBusV5Meta, GRA_V5_DYN_CHANNELS, GRA_V5_NON_ANCHOR_PROTOS,
    L_MODAL_BASES, L_MODAL_QUADS_PER_TIER, L_MODAL_SVF_QUAD_WIRE_BYTES, LModalSvfQuadWire,
    NODE1_MIN_TAU_FB_48K, PIPE_CANONICAL_V5_SONA, POOLED_QUANTIZER_ROUTE_BYTES,
    PooledQuantizerRouteWire, SONA_META_GRA_CONTROL_BUS, SONA_META_OS2X, SONA_META_RESERVED_MASK,
    SONA_META_SUPPORTED_MASK, SONA_META_TRANSPORT_LFO, SONA_META_TRANSPORT_TAP_GAINS,
    SONA_V5_CELL_VERSION_MAJOR, SONA_V5_CELL_VERSION_MINOR, SONA_V5_META_AND_POOLED_PQ_BYTES,
    SONA_V5_STRIP_WIRE_BYTES, SPARSE_ER_BANK8_WIRE_BYTES, STAGE_TEMPORAL_NODE_ROUTE_BYTES,
    STRIP_BASES, STRIP_D_STAGE_BYTES, STRIP_L_STAGE_BYTES, STRIP_M_STAGE_BYTES,
    STRIP_RECT_SIGN_MASK_VALID, STRIP_S_STAGE_BYTES, STRIPS_PER_TIER_DELTA, SonaCellDescWire,
    SonaV5AtomicStripWire, SonaV5MetaAndPooledPQWire, SparseErBank8Wire,
    StageTemporalNodeRouteWire, StripDStageWire, StripLStageWire, StripMStageWire, StripSStageWire,
    T_DENSE_BASES, T_SPARSE_ER_BASES, TRANSPORT_DELAY_BASES, TRANSPORT_FLAG_EXT_F32,
    TransportQuadWire, quantize_log_inertia_v5_q8,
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
