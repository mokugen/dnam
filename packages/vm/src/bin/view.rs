//! Zero-copy `.dnam-bin` (`"DNBN"` v5.0) parser/validator ([`DnamBinView`]) and zero-mutation
//! `REQ-5.6` tier stripper ([`strip_dnam_bin_to_tier`], `#![no_std]`, `!alloc`,
//! `#![forbid(unsafe_code)]`, `ADR-0030`).

#![forbid(unsafe_code)]

mod validate;

use zerocopy::FromBytes;

use self::validate::{
    ArenaValidationInput, validate_arenas_v5, validate_descriptors, validate_prefix_header,
    validate_region_layout_and_padding, validate_tsyn_entries,
};
use super::arena_wire::{
    Arena0LiteWire, Arena1FullDeltaWire, Arena2ProDeltaWire, Arena3UltraDeltaWire,
};
use super::header::{
    ARENA_TIER_BYTES, ControlClampDescriptorWire, DBRM_MAGIC, DNBN_MAGIC, DNBN_VERSION_MAJOR,
    DNBN_VERSION_MINOR, DnamBinHeaderWire, DnamBinRuntimeMetaWire, MAX_NUM_CONTROLS,
    TSYN_ENTRY_BYTES, TempoSyncEntryWire,
};
use crate::math::{Crc32cBackend, DefaultMathBackend};
use crate::types::{Tier, VmError};

/// Zero-copy validated view over an in-memory `.dnam-bin` v5.0 buffer
/// (`ref[container.dnam.vm-binary]`).
#[derive(Debug, Clone, Copy)]
pub struct DnamBinView<'a> {
    /// Fixed `64 B` `"DNBN"` file header (`0..64`).
    pub header: &'a DnamBinHeaderWire,
    /// Fixed `64 B` `"DBRM"` runtime metadata record (`64..128`).
    pub runtime_meta: &'a DnamBinRuntimeMetaWire,
    /// Borrowed slice of `P` control clamp descriptors (`P <= 16`, `xi_dim <= 64`).
    pub control_descriptors: &'a [ControlClampDescriptorWire],
    /// Borrowed slice of `tsyn_count` pure-binary `"TSYN"` tempo-sync rows.
    pub tsyn_entries: &'a [TempoSyncEntryWire],
    /// Retained SONA tier determined by `bytes.len() == tier_end_offsets[t]`.
    pub retained_tier: Tier,
    /// Self-contained Arena 0 Lite payload (`15,552 B`).
    pub arena0: &'a Arena0LiteWire,
    /// Optional Arena 1 Full delta (`3,072 B`, present when `retained_tier >= Full`).
    pub arena1: Option<&'a Arena1FullDeltaWire>,
    /// Optional Arena 2 Pro delta (`5,696 B`, present when `retained_tier >= Pro`).
    pub arena2: Option<&'a Arena2ProDeltaWire>,
    /// Optional Arena 3 Ultra delta (`10,944 B`, present when `retained_tier == Ultra`).
    pub arena3: Option<&'a Arena3UltraDeltaWire>,
}

impl<'a> DnamBinView<'a> {
    /// Binds a `.dnam-bin` v5.0 view in `< 50 ns` after validating fixed header/meta bounds,
    /// version (`5.0`), and tier end offsets, for hot/re-entrant paths whose buffer CRC-32C was
    /// already authenticated (for cold untrusted input, call [`Self::parse`]).
    #[inline]
    pub fn bind_prevalidated(bytes: &'a [u8]) -> Result<Self, VmError> {
        if bytes.len() < 128 {
            return Err(VmError::TruncatedPrefix);
        }
        let header = bytes
            .get(0..64)
            .and_then(|s| DnamBinHeaderWire::ref_from_bytes(s).ok())
            .ok_or(VmError::TruncatedPrefix)?;
        let meta = bytes
            .get(64..128)
            .and_then(|s| DnamBinRuntimeMetaWire::ref_from_bytes(s).ok())
            .ok_or(VmError::TruncatedPrefix)?;
        if header.magic != DNBN_MAGIC || meta.magic != DBRM_MAGIC {
            return Err(VmError::InvalidMagic);
        }
        if header.version_major.get() != DNBN_VERSION_MAJOR
            || header.version_minor.get() != DNBN_VERSION_MINOR
        {
            return Err(VmError::UnsupportedVersion);
        }
        let max_tier = header.max_present_tier as usize;
        if max_tier > 3 {
            return Err(VmError::InvalidTier);
        }
        let arena0_off = header.arena0_offset.get() as usize;
        if arena0_off < 128 || (arena0_off & 63) != 0 || arena0_off > bytes.len() {
            return Err(VmError::InvalidRegionLayout);
        }
        let mut retained_idx = None;
        for t in 0..=max_tier {
            if bytes.len() == header.tier_end_offsets[t].get() as usize {
                retained_idx = Some(t);
                break;
            }
        }
        let retained_idx = retained_idx.ok_or(VmError::LengthTierMismatch)?;
        let retained_tier = Tier::from_u8(retained_idx as u8);

        let num_controls = header.num_controls.get() as usize;
        if num_controls > MAX_NUM_CONTROLS {
            return Err(VmError::InvalidControlDescriptor);
        }
        let sc_off = meta.shared_controls_offset.get() as usize;
        let sc_bytes_len = num_controls * 64;
        let sc_end = sc_off
            .checked_add(sc_bytes_len)
            .ok_or(VmError::InvalidControlDescriptor)?;
        let control_descriptors = if num_controls > 0 {
            let desc_slice = bytes
                .get(sc_off..sc_end)
                .ok_or(VmError::InvalidControlDescriptor)?;
            <[ControlClampDescriptorWire]>::ref_from_bytes(desc_slice)
                .map_err(|_| VmError::InvalidControlDescriptor)?
        } else {
            &[]
        };

        let tsyn_count = header.tsyn_count.get() as usize;
        let tsyn_off = meta.tsyn_offset.get() as usize;
        let tsyn_entries = if tsyn_count > 0 {
            let tsyn_bytes_len = tsyn_count
                .checked_mul(TSYN_ENTRY_BYTES)
                .ok_or(VmError::InvalidTempoSyncEntry)?;
            let tsyn_end = tsyn_off
                .checked_add(tsyn_bytes_len)
                .ok_or(VmError::InvalidTempoSyncEntry)?;
            let tsyn_slice = bytes
                .get(tsyn_off..tsyn_end)
                .ok_or(VmError::InvalidTempoSyncEntry)?;
            <[TempoSyncEntryWire]>::ref_from_bytes(tsyn_slice)
                .map_err(|_| VmError::InvalidTempoSyncEntry)?
        } else {
            &[]
        };

        let a0_end = arena0_off
            .checked_add(ARENA_TIER_BYTES[0])
            .ok_or(VmError::InvalidArenaHeader)?;
        let arena0 = bytes
            .get(arena0_off..a0_end)
            .and_then(|s| Arena0LiteWire::ref_from_bytes(s).ok())
            .ok_or(VmError::InvalidArenaHeader)?;
        let a1_end = arena0_off
            .checked_add(ARENA_TIER_BYTES[1])
            .ok_or(VmError::InvalidArenaHeader)?;
        let arena1 = if retained_idx >= 1 {
            Some(
                bytes
                    .get(a0_end..a1_end)
                    .and_then(|s| Arena1FullDeltaWire::ref_from_bytes(s).ok())
                    .ok_or(VmError::InvalidArenaHeader)?,
            )
        } else {
            None
        };
        let a2_end = arena0_off
            .checked_add(ARENA_TIER_BYTES[2])
            .ok_or(VmError::InvalidArenaHeader)?;
        let arena2 = if retained_idx >= 2 {
            Some(
                bytes
                    .get(a1_end..a2_end)
                    .and_then(|s| Arena2ProDeltaWire::ref_from_bytes(s).ok())
                    .ok_or(VmError::InvalidArenaHeader)?,
            )
        } else {
            None
        };
        let a3_end = arena0_off
            .checked_add(ARENA_TIER_BYTES[3])
            .ok_or(VmError::InvalidArenaHeader)?;
        let arena3 = if retained_idx >= 3 {
            Some(
                bytes
                    .get(a2_end..a3_end)
                    .and_then(|s| Arena3UltraDeltaWire::ref_from_bytes(s).ok())
                    .ok_or(VmError::InvalidArenaHeader)?,
            )
        } else {
            None
        };
        Ok(Self {
            header,
            runtime_meta: meta,
            control_descriptors,
            tsyn_entries,
            retained_tier,
            arena0,
            arena1,
            arena2,
            arena3,
        })
    }

    /// Parses and validates an immutable `.dnam-bin` v5.0 byte slice using [`DefaultMathBackend`].
    #[inline]
    pub fn parse(bytes: &'a [u8]) -> Result<Self, VmError> {
        Self::parse_with_crc::<DefaultMathBackend>(bytes)
    }

    /// Parses and validates an immutable `.dnam-bin` v5.0 byte slice with a specified CRC backend.
    pub fn parse_with_crc<C: Crc32cBackend>(bytes: &'a [u8]) -> Result<Self, VmError> {
        if bytes.len() < 128 {
            return Err(VmError::TruncatedPrefix);
        }
        let header = bytes
            .get(0..64)
            .and_then(|s| DnamBinHeaderWire::ref_from_bytes(s).ok())
            .ok_or(VmError::TruncatedPrefix)?;
        let meta = bytes
            .get(64..128)
            .and_then(|s| DnamBinRuntimeMetaWire::ref_from_bytes(s).ok())
            .ok_or(VmError::TruncatedPrefix)?;
        let (max_tier, num_controls, tsyn_count) = validate_prefix_header(header, meta)?;
        let (sc_off, tsyn_off, arena0_off) =
            validate_region_layout_and_padding(bytes, header, meta, num_controls, tsyn_count)?;

        let mut retained_tier_idx: Option<usize> = None;
        for t in 0..4 {
            let end_off = header.tier_end_offsets[t].get() as usize;
            let crc_t = header.tier_arena_crc32c[t].get();
            if t <= max_tier {
                let expected_end = arena0_off
                    .checked_add(ARENA_TIER_BYTES[t])
                    .ok_or(VmError::LengthTierMismatch)?;
                if end_off != expected_end {
                    return Err(VmError::LengthTierMismatch);
                }
                if bytes.len() == end_off {
                    retained_tier_idx = Some(t);
                }
            } else if end_off != 0 || crc_t != 0 {
                return Err(VmError::LengthTierMismatch);
            }
        }
        let retained_idx = retained_tier_idx.ok_or(VmError::LengthTierMismatch)?;
        let retained_tier = Tier::from_u8(retained_idx as u8);

        let prefix_hdr_slice = bytes.get(0..20).ok_or(VmError::InvalidRegionLayout)?;
        let prefix_body_slice = bytes
            .get(24..arena0_off)
            .ok_or(VmError::InvalidRegionLayout)?;
        let prefix_crc = C::crc32c_update(0, prefix_hdr_slice);
        let prefix_crc = C::crc32c_update(prefix_crc, prefix_body_slice);
        if prefix_crc != header.prefix_crc32c.get() {
            return Err(VmError::PrefixCrcMismatch);
        }
        let arena_slice = bytes
            .get(arena0_off..)
            .ok_or(VmError::InvalidRegionLayout)?;
        let arena_crc = C::crc32c_update(0, arena_slice);
        if arena_crc != header.tier_arena_crc32c[retained_idx].get() {
            return Err(VmError::TierArenaCrcMismatch);
        }

        let desc_bytes_len = num_controls * 64;
        let sc_desc_end = sc_off
            .checked_add(desc_bytes_len)
            .ok_or(VmError::InvalidControlDescriptor)?;
        let control_descriptors = if num_controls > 0 {
            let desc_bytes = bytes
                .get(sc_off..sc_desc_end)
                .ok_or(VmError::InvalidControlDescriptor)?;
            <[ControlClampDescriptorWire]>::ref_from_bytes(desc_bytes)
                .map_err(|_| VmError::InvalidControlDescriptor)?
        } else {
            &[]
        };
        validate_descriptors(control_descriptors, num_controls)?;

        let tsyn_bytes_len = tsyn_count
            .checked_mul(TSYN_ENTRY_BYTES)
            .ok_or(VmError::InvalidTempoSyncEntry)?;
        let tsyn_end = tsyn_off
            .checked_add(tsyn_bytes_len)
            .ok_or(VmError::InvalidTempoSyncEntry)?;
        let tsyn_entries = if tsyn_count > 0 {
            let tsyn_bytes = bytes
                .get(tsyn_off..tsyn_end)
                .ok_or(VmError::InvalidTempoSyncEntry)?;
            <[TempoSyncEntryWire]>::ref_from_bytes(tsyn_bytes)
                .map_err(|_| VmError::InvalidTempoSyncEntry)?
        } else {
            &[]
        };
        validate_tsyn_entries(tsyn_entries, control_descriptors, num_controls)?;

        let a0_end = arena0_off
            .checked_add(ARENA_TIER_BYTES[0])
            .ok_or(VmError::InvalidArenaHeader)?;
        let arena0 = bytes
            .get(arena0_off..a0_end)
            .and_then(|s| Arena0LiteWire::ref_from_bytes(s).ok())
            .ok_or(VmError::InvalidArenaHeader)?;
        let a1_end = arena0_off
            .checked_add(ARENA_TIER_BYTES[1])
            .ok_or(VmError::InvalidArenaHeader)?;
        let arena1 = if retained_idx >= 1 {
            Some(
                bytes
                    .get(a0_end..a1_end)
                    .and_then(|s| Arena1FullDeltaWire::ref_from_bytes(s).ok())
                    .ok_or(VmError::InvalidArenaHeader)?,
            )
        } else {
            None
        };
        let a2_end = arena0_off
            .checked_add(ARENA_TIER_BYTES[2])
            .ok_or(VmError::InvalidArenaHeader)?;
        let arena2 = if retained_idx >= 2 {
            Some(
                bytes
                    .get(a1_end..a2_end)
                    .and_then(|s| Arena2ProDeltaWire::ref_from_bytes(s).ok())
                    .ok_or(VmError::InvalidArenaHeader)?,
            )
        } else {
            None
        };
        let a3_end = arena0_off
            .checked_add(ARENA_TIER_BYTES[3])
            .ok_or(VmError::InvalidArenaHeader)?;
        let arena3 = if retained_idx >= 3 {
            Some(
                bytes
                    .get(a2_end..a3_end)
                    .and_then(|s| Arena3UltraDeltaWire::ref_from_bytes(s).ok())
                    .ok_or(VmError::InvalidArenaHeader)?,
            )
        } else {
            None
        };

        validate_arenas_v5(ArenaValidationInput {
            arena0,
            arena1,
            arena2,
            arena3,
            max_present_tier: max_tier,
            meta,
        })?;

        Ok(Self {
            header,
            runtime_meta: meta,
            control_descriptors,
            tsyn_entries,
            retained_tier,
            arena0,
            arena1,
            arena2,
            arena3,
        })
    }
}

/// Performs zero-mutation `REQ-5.6` tier truncation by returning the exact slice
/// `&bytes[..tier_end_offsets[target_tier]]` after verifying `bytes` is a valid `.dnam-bin` v5.0
/// container and `target_tier <= retained_tier`.
#[inline]
pub fn strip_dnam_bin_to_tier(bytes: &[u8], target_tier: Tier) -> Result<&[u8], VmError> {
    let view = DnamBinView::parse(bytes)?;
    if target_tier > view.retained_tier {
        return Err(VmError::InvalidTier);
    }
    let end_off = view.header.tier_end_offsets[target_tier.index()].get() as usize;
    Ok(&bytes[..end_off])
}

/// Non-inlined wrapper over [`DnamBinView::bind_prevalidated`] for release disassembly auditing
/// (`ref[sdk.rust.realtime-disassembly-audit]`).
#[inline(never)]
pub fn bind_dnam_bin_prevalidated(bytes: &[u8]) -> Result<DnamBinView<'_>, VmError> {
    DnamBinView::bind_prevalidated(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_rejects_short_buffer_bad_magic_and_legacy_v4() {
        assert_eq!(
            DnamBinView::parse(&[0u8; 64]).unwrap_err(),
            VmError::TruncatedPrefix
        );
        let buf = [0u8; 128];
        assert_eq!(DnamBinView::parse(&buf).unwrap_err(), VmError::InvalidMagic);

        let mut v4_buf = [0u8; 128];
        v4_buf[0..4].copy_from_slice(&DNBN_MAGIC);
        v4_buf[4..6].copy_from_slice(&4_u16.to_le_bytes());
        v4_buf[64..68].copy_from_slice(&DBRM_MAGIC);
        assert_eq!(
            DnamBinView::parse(&v4_buf).unwrap_err(),
            VmError::UnsupportedVersion
        );
        assert_eq!(
            DnamBinView::bind_prevalidated(&v4_buf).unwrap_err(),
            VmError::UnsupportedVersion
        );
    }
}
