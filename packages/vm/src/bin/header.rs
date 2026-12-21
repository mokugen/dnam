//! Declarative `#[repr(C)]` `zerocopy 0.8` `.dnam-bin` v5.0 prefix records
//! (`DnamBinHeaderWire`, `DnamBinRuntimeMetaWire`, `ControlClampDescriptorWire`,
//! `ConditionalClampRuleWire`, and `TempoSyncEntryWire`, `#![no_std]`, `!alloc`,
//! `#![forbid(unsafe_code)]`, `ADR-0030`, `ref[container.dnam.vm-binary]`).

#![forbid(unsafe_code)]

use core::mem::{align_of, offset_of, size_of};

use zerocopy::byteorder::little_endian::{F32, U16, U32};
use zerocopy::{FromBytes, Immutable, IntoBytes, KnownLayout, Unaligned};

use super::arena_wire::{
    ARENA0_LITE_BYTES, ARENA1_FULL_CUMULATIVE_BYTES, ARENA2_PRO_CUMULATIVE_BYTES,
    ARENA3_ULTRA_CUMULATIVE_BYTES,
};

/// `.dnam-bin` File Header magic (`"DNBN"`).
pub const DNBN_MAGIC: [u8; 4] = *b"DNBN";
/// `.dnam-bin` Runtime Metadata Record magic (`"DBRM"`).
pub const DBRM_MAGIC: [u8; 4] = *b"DBRM";
/// Embedded SONA Cell Descriptor magic (`"SONA"`).
pub const SONA_CELL_MAGIC: [u8; 4] = *b"SONA";

/// Supported container major version (`5`).
pub const DNBN_VERSION_MAJOR: u16 = 5;
/// Supported container minor version (`0`).
pub const DNBN_VERSION_MINOR: u16 = 0;

/// Minimum admissible reference sample rate in Hz (`44.1 kHz`).
pub const DNBN_MIN_REF_RATE_HZ: u32 = 44_100;
/// Maximum admissible reference sample rate in Hz (`384.0 kHz`).
pub const DNBN_MAX_REF_RATE_HZ: u32 = 384_000;

/// Fixed cumulative `64 B`-aligned arena byte footprints `[Lite, Full, Pro, Ultra]`
/// (`[15_552, 18_624, 24_320, 35_264]`, `ref[container.dnam.tier-prefix]`).
pub const ARENA_TIER_BYTES: [usize; 4] = [
    ARENA0_LITE_BYTES,
    ARENA1_FULL_CUMULATIVE_BYTES,
    ARENA2_PRO_CUMULATIVE_BYTES,
    ARENA3_ULTRA_CUMULATIVE_BYTES,
];
/// Byte size of one `"TSYN"` physical tempo-sync entry (`40 B`).
pub const TSYN_ENTRY_BYTES: usize = 40;
/// Maximum physical controls `P` supported in `.dnam-bin` v5.0 (`16`, fail-closed if `xi_dim > 64`).
pub const MAX_NUM_CONTROLS: usize = 16;

/// `DnamBinHeaderWire::flags` bit 4: single-input / mono-in capability.
pub const DNBN_FLAG_SINGLE_INPUT: u16 = 1 << 4;
/// `DnamBinHeaderWire::flags` bits 5..=6 (reserved; must always equal `0`).
pub const DNBN_FLAG_FREEZE_EVICTED_MASK: u16 = 0b0110_0000;
/// `DnamBinHeaderWire::flags` bit 7: wet polarity inversion (`-eff_trim`).
pub const DNBN_FLAG_WET_POLARITY_INV: u16 = 1 << 7;
/// `DnamBinHeaderWire::flags` bit 8: auto-unity leveling enabled.
pub const DNBN_FLAG_AUTO_UNITY: u16 = 1 << 8;
/// `DnamBinHeaderWire::flags` bit 9: stereo-out topology.
pub const DNBN_FLAG_STEREO_OUT: u16 = 1 << 9;
/// `DnamBinHeaderWire::flags` reserved high bits `10..=15` (must equal `0`).
pub const DNBN_FLAG_RESERVED_HI_MASK: u16 = 0xFC00;

/// `"TSYN"` `flags` bit 0: clamp directly to physical bounds without octave folding.
pub const TSYN_FLAG_CLAMP_ONLY: u32 = 1 << 0;

/// Rounds `len` upward to the next `64 B` cache-line boundary (`(len + 63) & !63`).
#[inline]
#[must_use]
pub const fn align64(len: usize) -> usize {
    (len + 63) & !63
}

/// Fixed `64 B` `.dnam-bin` v5.0 header (`"DNBN"`, bytes `0..64`, `ref[container.dnam.vm-binary]`).
#[repr(C)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, FromBytes, IntoBytes, KnownLayout, Immutable, Unaligned,
)]
pub struct DnamBinHeaderWire {
    /// Magic tag: `"DNBN"`.
    pub magic: [u8; 4],
    /// Major format version (`5`).
    pub version_major: U16,
    /// Minor format version (`0`).
    pub version_minor: U16,
    /// Original emitted ceiling tier index (`0..=3`, immutable across `REQ-5.6` truncation).
    pub max_present_tier: u8,
    /// Reserved byte (`0`).
    pub reserved0: u8,
    /// Bitmask: bits `0..=3` tier mask, bit 4 `SINGLE_INPUT`, bits `5..=6` strictly 0,
    /// bit 7 `WET_POLARITY_INV`, bit 8 `AUTO_UNITY`, bit 9 `STEREO_OUT`, bits `10..=15` strictly 0.
    pub flags: U16,
    /// Total physical controls `P` (`0..=16`; fails closed if `xi_dim > 64`).
    pub num_controls: U16,
    /// Count of `40 B` `"TSYN"` rows (`tsyn_len == tsyn_count * 40`).
    pub tsyn_count: U16,
    /// Canonical reference sample rate in Hz (`44_100..=384_000`).
    pub reference_sample_rate_hz: U32,
    /// Castagnoli `CRC-32C` over `[0..20) || [24..arena0_offset)`.
    pub prefix_crc32c: U32,
    /// `64 B`-aligned offset of Arena 0 relative to byte 0 of `.dnam-bin` (`>= 128`).
    pub arena0_offset: U32,
    /// Cumulative end offsets (`arena0_offset + ARENA_TIER_BYTES[t]`) for `t <= max_present_tier`, else `0`.
    pub tier_end_offsets: [U32; 4],
    /// Cumulative `CRC-32C` over `[arena0_offset..tier_end_offsets[t])` for `t <= max_present_tier`, else `0`.
    pub tier_arena_crc32c: [U32; 4],
    /// Byte length of the immediately following `"DBRM"` record (`64`).
    pub runtime_meta_bytes: U16,
    /// Reserved high flags word (`0`).
    pub reserved_flags_hi: U16,
}

const _: () = assert!(size_of::<DnamBinHeaderWire>() == 64);
const _: () = assert!(align_of::<DnamBinHeaderWire>() == 1);
const _: () = assert!(offset_of!(DnamBinHeaderWire, prefix_crc32c) == 20);
const _: () = assert!(offset_of!(DnamBinHeaderWire, arena0_offset) == 24);
const _: () = assert!(offset_of!(DnamBinHeaderWire, tier_end_offsets) == 28);
const _: () = assert!(offset_of!(DnamBinHeaderWire, tier_arena_crc32c) == 44);
const _: () = assert!(offset_of!(DnamBinHeaderWire, runtime_meta_bytes) == 60);

/// Fixed `64 B` `.dnam-bin` v5.0 Runtime Metadata Record (`"DBRM"`, bytes `64..128`).
#[repr(C)]
#[derive(
    Debug, Clone, Copy, PartialEq, FromBytes, IntoBytes, KnownLayout, Immutable, Unaligned,
)]
pub struct DnamBinRuntimeMetaWire {
    /// Magic tag: `"DBRM"`.
    pub magic: [u8; 4],
    /// `64 B`-aligned offset of `shared_controls`, or `0` iff `shared_controls_len == 0`.
    pub shared_controls_offset: U32,
    /// Strictly `num_controls * 64` (zero overflow control streams).
    pub shared_controls_len: U32,
    /// `64 B`-aligned offset of `"TSYN"`, or `0` iff `tsyn_len == 0`.
    pub tsyn_offset: U32,
    /// `tsyn_count * 40`.
    pub tsyn_len: U32,
    /// Reserved extension offset (strictly `0` in canonical v5.0).
    pub reserved_ext_offset: U32,
    /// Reserved extension byte length (strictly `0` in canonical v5.0).
    pub reserved_ext_len: U32,
    /// External delay ring log2 frames (`0` or `7..=20`).
    pub ext_ring_pow2_frames: u8,
    /// External delay line count (`0..=16`).
    pub ext_ring_lines: u8,
    /// External delay sample format (`0 = fp16`, `1 = f32`).
    pub ext_ring_format: u8,
    /// Reserved byte (`0`).
    pub reserved0: u8,
    /// Declared `48 kHz` `Op-T` transport tank delay ceiling (`<= 240_000`).
    pub declared_max_delay_48k: U32,
    /// `5 Hz` wet DC blocker pole (`48 kHz`).
    pub dc_blocker_pole_5hz: F32,
    /// Declared decay tail time in milliseconds (`>= 0.0`).
    pub tail_time_ms: F32,
    /// Reserved readout scalar slot (strictly `0.0` in canonical v5.0).
    pub reserved_ro_f32: F32,
    /// Switch crossfade duration in samples.
    pub switch_xfade_samples: U16,
    /// Reserved conditional rule count (`0`; conditional rules live inline in descriptors).
    pub reserved_cond_zero: U16,
    /// First `8 B` of SHA-256 content hash prefix.
    pub content_hash_prefix: [u8; 8],
    /// Reserved tail word (strictly `0` in canonical v5.0).
    pub reserved_tail_u32: U32,
}

const _: () = assert!(size_of::<DnamBinRuntimeMetaWire>() == 64);
const _: () = assert!(align_of::<DnamBinRuntimeMetaWire>() == 1);
const _: () = assert!(offset_of!(DnamBinRuntimeMetaWire, shared_controls_offset) == 4);
const _: () = assert!(offset_of!(DnamBinRuntimeMetaWire, reserved_ext_offset) == 20);
const _: () = assert!(offset_of!(DnamBinRuntimeMetaWire, ext_ring_pow2_frames) == 28);
const _: () = assert!(offset_of!(DnamBinRuntimeMetaWire, declared_max_delay_48k) == 32);
const _: () = assert!(offset_of!(DnamBinRuntimeMetaWire, reserved_ro_f32) == 44);
const _: () = assert!(offset_of!(DnamBinRuntimeMetaWire, reserved_tail_u32) == 60);

/// Switch-coupled conditional clamp rule (`8 B` LE wire struct) embedded inside
/// [`ControlClampDescriptorWire`].
#[repr(C)]
#[derive(
    Debug, Clone, Copy, PartialEq, FromBytes, IntoBytes, KnownLayout, Immutable, Unaligned,
)]
pub struct ConditionalClampRuleWire {
    /// Conditioning `switch` control index (`0..num_controls`).
    pub switch_ctrl_idx: U16,
    /// Matching switch option index (`0..=15`).
    pub switch_opt_idx: u8,
    /// Rule opcode: `0 = none`, `1 = max_ceil`, `2 = min_floor`, `3 = and_prefix`,
    /// `5 = and_max_keep`, `6 = and_min_end`.
    pub rule_op: u8,
    /// Physical bound value for this conditional rule.
    pub bound_val: F32,
}

const _: () = assert!(size_of::<ConditionalClampRuleWire>() == 8);
const _: () = assert!(align_of::<ConditionalClampRuleWire>() == 1);

/// Fixed `64 B` wire layout for a control clamp descriptor (`ref[dsp.ctrl.range.normalize-clamp]`).
#[repr(C)]
#[derive(
    Debug, Clone, Copy, PartialEq, FromBytes, IntoBytes, KnownLayout, Immutable, Unaligned,
)]
pub struct ControlClampDescriptorWire {
    /// Control kind (`0 = range`, `1 = switch`, `0xFF = unused`).
    pub ctrl_kind: u8,
    /// Lobatto degree (`range`, `0..=3`) or `num_options - 1` (`switch`, `0..=15`).
    pub lobatto_degree: u8,
    /// Bitmask of represented/valid switch options (`!= 0` for `switch`).
    pub active_options_mask: U16,
    /// Default physical value (`range`) or option index (`switch`).
    pub default_val: F32,
    /// Base lower physical bound.
    pub safe_min_base: F32,
    /// Base upper physical bound.
    pub safe_max_base: F32,
    /// Precomputed normalization scale (`binary64`-derived `2.0 / (max - min)`).
    pub scale_norm: F32,
    /// Precomputed normalization offset.
    pub offset_norm: F32,
    /// Normalized Lobatto anchors `[a1, a2, a3]` (`a1 = DefaultOrigin`).
    pub anchor_nodes_norm: [F32; 3],
    /// Reserved alignment field (`0`).
    pub _reserved: U32,
    /// Three inline switch-conditional clamp slots (`24 B`).
    pub cond_rules: [ConditionalClampRuleWire; 3],
}

const _: () = assert!(size_of::<ControlClampDescriptorWire>() == 64);
const _: () = assert!(align_of::<ControlClampDescriptorWire>() == 1);
const _: () = assert!(offset_of!(ControlClampDescriptorWire, cond_rules) == 40);

/// Pure-binary `40 B` `"TSYN"` tempo-sync row (`ref[dsp.tempo.subdivisions]`).
#[repr(C)]
#[derive(
    Debug, Clone, Copy, PartialEq, FromBytes, IntoBytes, KnownLayout, Immutable, Unaligned,
)]
pub struct TempoSyncEntryWire {
    /// Target physical control index (`< num_controls`).
    pub ctrl_idx: U16,
    /// Conditioning switch control index when `has_switch_cond == 1`.
    pub switch_ctrl_idx: U16,
    /// Conditioning switch option index (`0..=15`).
    pub switch_opt_idx: u8,
    /// `0 = unconditional row`, `1 = switch-conditional row`.
    pub has_switch_cond: u8,
    /// Physical unit mode: `0 = PeriodMs`, `1 = FrequencyHz`.
    pub mode: u8,
    /// Default subdivision index (`0..=11`).
    pub default_subdiv: u8,
    /// Bit 0: `0 = OCTAVE_FOLD`, `1 = CLAMP_ONLY`; bits `1..=31` strictly `0`.
    pub flags: U32,
    /// Precomputed rational subdivision ratio (`> 0.0`).
    pub div_ratio: F32,
    /// Finite unit scaling factor (`> 0.0`).
    pub bpm_factor: F32,
    /// Three finite Lobatto physical calibration anchors `[v_min, v_mid, v_max]`.
    pub lobatto_anchors: [F32; 3],
    /// Finite lower physical control bound (`<= declared_max`).
    pub declared_min: F32,
    /// Finite upper physical control bound (`>= declared_min`).
    pub declared_max: F32,
}

const _: () = assert!(size_of::<TempoSyncEntryWire>() == TSYN_ENTRY_BYTES);
const _: () = assert!(align_of::<TempoSyncEntryWire>() == 1);

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;
    use zerocopy::FromZeros;

    #[test]
    fn test_prefix_wire_structs_roundtrip() {
        let mut hdr = DnamBinHeaderWire::new_zeroed();
        hdr.magic = DNBN_MAGIC;
        hdr.version_major = U16::new(DNBN_VERSION_MAJOR);
        hdr.version_minor = U16::new(DNBN_VERSION_MINOR);
        hdr.max_present_tier = 3;
        hdr.reference_sample_rate_hz = U32::new(384_000);
        hdr.arena0_offset = U32::new(128);
        hdr.runtime_meta_bytes = U16::new(64);
        let parsed = DnamBinHeaderWire::ref_from_bytes(hdr.as_bytes()).unwrap();
        assert_eq!(parsed, &hdr);
        assert_eq!(parsed.version_major.get(), 5);

        let mut meta = DnamBinRuntimeMetaWire::new_zeroed();
        meta.magic = DBRM_MAGIC;
        meta.declared_max_delay_48k = U32::new(240_000);
        meta.dc_blocker_pole_5hz = F32::new(crate::math::TANK_DC_BLOCKER_48K_F32);
        let parsed_meta = DnamBinRuntimeMetaWire::ref_from_bytes(meta.as_bytes()).unwrap();
        assert_eq!(parsed_meta, &meta);
        assert_eq!(parsed_meta.reserved_ext_offset.get(), 0);
        assert_eq!(parsed_meta.reserved_ext_len.get(), 0);
        assert_eq!(parsed_meta.reserved_ro_f32.get().to_bits(), 0);
        assert_eq!(parsed_meta.reserved_tail_u32.get(), 0);
    }

    proptest! {
        #[test]
        fn prop_wire_header_and_tsyn_zerocopy_roundtrip(
            tier in 0_u8..=3,
            num_ctrl in 0_u16..=16,
            sr in 44_100_u32..=384_000,
            div_ratio in 0.01_f32..16.0,
        ) {
            let mut hdr = DnamBinHeaderWire::new_zeroed();
            hdr.magic = DNBN_MAGIC;
            hdr.version_major = U16::new(DNBN_VERSION_MAJOR);
            hdr.max_present_tier = tier;
            hdr.num_controls = U16::new(num_ctrl);
            hdr.reference_sample_rate_hz = U32::new(sr);
            let round = DnamBinHeaderWire::read_from_bytes(hdr.as_bytes()).unwrap();
            prop_assert_eq!(round, hdr);

            let mut row = TempoSyncEntryWire::new_zeroed();
            row.div_ratio = F32::new(div_ratio);
            row.bpm_factor = F32::new(1.0);
            let row_round = TempoSyncEntryWire::read_from_bytes(row.as_bytes()).unwrap();
            prop_assert_eq!(row_round.div_ratio.get().to_bits(), div_ratio.to_bits());
        }
    }
}
