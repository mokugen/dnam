//! Prefix-ordered L1D `SONA v5.0` `SonaHotSlab` (`4,160 / 6,784 / 12,032 / 21,504 B`) layout
//! facade and runtime flags (`#![no_std]`, `!alloc`, `#![forbid(unsafe_code)]`, `ADR-0030`,
//! `ref[arch.tiers.state-ram]`).

#![forbid(unsafe_code)]

pub mod cold;

pub use super::hot_tiers::{
    MAX_STRIP_MODAL_BIQUADS, MAX_T_REFL_BANKS,
    SONA_V5_FULL_HOT_DELTA_BYTES as SONA_FULL_HOT_DELTA_BYTES,
    SONA_V5_LITE_HOT_BYTES as SONA_LITE_HOT_BYTES,
    SONA_V5_PRO_HOT_DELTA_BYTES as SONA_PRO_HOT_DELTA_BYTES,
    SONA_V5_ULTRA_HOT_DELTA_BYTES as SONA_ULTRA_HOT_DELTA_BYTES,
    SonaFullHotDeltaV5 as SonaFullHotDelta, SonaLiteHotPrefixV5 as SonaLiteHotPrefix,
    SonaProHotDeltaV5 as SonaProHotDelta, SonaUltraHotDeltaV5 as SonaUltraHotDelta,
    compute_strip_modal_poles_q8,
};
pub use super::strip_hot::{
    AtomicStripParamsHot, AtomicStripStateHot, SONA_V5_STRIP_HOT_PARAMS_BYTES,
    SONA_V5_STRIP_TOTAL_HOT_BYTES, StripColdMeta, apply_strip_ctrl_latch, hydrate_strip_from_wire,
    retime_strip_core_rate,
};
pub use cold::{SonaColdTail, SonaHotSlab, SonaSlabBacking, U1X_PDC_RING_CAP, U1X_PDC_RING_MASK};

/// Hot slab flag: core `2x` / `4x` oversampling (`m_core >= 2`) is active.
pub const FLAG_OS2X: u8 = 1 << 0;
/// Hot slab flag: fold final stereo output into identical mono channels `(0.5 * (L + R))`.
pub const FLAG_MONO_OUT: u8 = 1 << 1;
/// Hot slab flag: Top-of-Frame crossbar (`P`, `Q0.32` phasors, `T` taps) is active.
pub const FLAG_CROSSBAR_ACTIVE: u8 = 1 << 2;
/// Hot slab flag: deterministic `48`-sample tier-switch output crossfade is active.
pub const FLAG_XFADE_ACTIVE: u8 = 1 << 3;
/// Hot slab flag: `1x` `T` reflection taps use the `32,768`-frame high-sample-rate cold ring.
pub const FLAG_REFL_EXT_RING: u8 = 1 << 4;
/// Hot slab flag: model expects single-channel (`mono_in`) routing on input ports.
pub const FLAG_SINGLE_INPUT: u8 = 1 << 5;
/// Hot slab flag: invert wet output polarity (`-1.0`) when configured by container metadata.
pub const FLAG_WET_POLARITY_INV: u8 = 1 << 6;
/// Fixed linear crossfade duration across downward runtime tier switches (`48` host frames, `REQ-5.4`).
pub const TIER_SWITCH_XFADE_SAMPLES: u16 = 48;
/// Fixed upper-delta linear ramp duration across upward runtime tier switches (`64` host frames,
/// `INV_64 = 0.015625`, `0 FDIV`, `REQ-5.4`).
pub const TIER_UPSHIFT_RAMP_FRAMES: u16 = 64;

const _: () = assert!(SONA_LITE_HOT_BYTES == 4_160 && SONA_LITE_HOT_BYTES <= 4_608);
const _: () = assert!(SONA_LITE_HOT_BYTES + SONA_FULL_HOT_DELTA_BYTES == 6_784);
const _: () =
    assert!(SONA_LITE_HOT_BYTES + SONA_FULL_HOT_DELTA_BYTES + SONA_PRO_HOT_DELTA_BYTES == 12_032);
const _: () = assert!(
    SONA_LITE_HOT_BYTES
        + SONA_FULL_HOT_DELTA_BYTES
        + SONA_PRO_HOT_DELTA_BYTES
        + SONA_ULTRA_HOT_DELTA_BYTES
        == 21_504
);
