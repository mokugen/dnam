//! Fail-closed structural and invariant validators for `.dnam-bin` v5.0 headers, regions,
//! control clamp descriptors (`xi_dim <= 64`), `"TSYN"` rows, and arenas
//! (`#![no_std]`, `!alloc`, `#![forbid(unsafe_code)]`, `ADR-0030`).

#![forbid(unsafe_code)]

mod arena;

pub(super) use self::arena::{ArenaValidationInput, validate_arenas_v5};

use crate::bin::header::{
    ControlClampDescriptorWire, DBRM_MAGIC, DNBN_FLAG_FREEZE_EVICTED_MASK,
    DNBN_FLAG_RESERVED_HI_MASK, DNBN_MAGIC, DNBN_MAX_REF_RATE_HZ, DNBN_MIN_REF_RATE_HZ,
    DNBN_VERSION_MAJOR, DNBN_VERSION_MINOR, DnamBinHeaderWire, DnamBinRuntimeMetaWire,
    MAX_NUM_CONTROLS, TSYN_ENTRY_BYTES, TSYN_FLAG_CLAMP_ONLY, TempoSyncEntryWire, align64,
};
use crate::control::ControlClampDescriptor;
use crate::types::VmError;

pub(super) fn validate_prefix_header(
    header: &DnamBinHeaderWire,
    meta: &DnamBinRuntimeMetaWire,
) -> Result<(usize, usize, usize), VmError> {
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
    let flags = header.flags.get();
    let expected_tier_mask = (1_u16 << (max_tier + 1)) - 1;
    if header.reserved0 != 0
        || header.runtime_meta_bytes.get() != 64
        || header.reserved_flags_hi.get() != 0
        || (flags & 0x000F) != expected_tier_mask
        || (flags & (DNBN_FLAG_FREEZE_EVICTED_MASK | DNBN_FLAG_RESERVED_HI_MASK)) != 0
        || meta.reserved0 != 0
        || meta.reserved_cond_zero.get() != 0
        || meta.reserved_ext_offset.get() != 0
        || meta.reserved_ext_len.get() != 0
        || meta.reserved_ro_f32.get().to_bits() != 0
        || meta.reserved_tail_u32.get() != 0
    {
        return Err(VmError::InvalidHeaderFlagsOrReserved);
    }
    let ref_sr = header.reference_sample_rate_hz.get();
    if !(DNBN_MIN_REF_RATE_HZ..=DNBN_MAX_REF_RATE_HZ).contains(&ref_sr) {
        return Err(VmError::InvalidSampleRate);
    }
    let num_controls = header.num_controls.get() as usize;
    if num_controls > MAX_NUM_CONTROLS {
        return Err(VmError::InvalidControlDescriptor);
    }
    if !((meta.ext_ring_pow2_frames == 0 || (7..=20).contains(&meta.ext_ring_pow2_frames))
        && meta.ext_ring_lines <= 16
        && meta.ext_ring_format <= 1
        && meta.declared_max_delay_48k.get() <= 240_000)
    {
        return Err(VmError::InvalidHeaderFlagsOrReserved);
    }
    let tail_ms = meta.tail_time_ms.get();
    let dc_pole = meta.dc_blocker_pole_5hz.get();
    if !tail_ms.is_finite() || tail_ms < 0.0 || !dc_pole.is_finite() {
        return Err(VmError::InvalidHeaderFlagsOrReserved);
    }
    Ok((max_tier, num_controls, header.tsyn_count.get() as usize))
}

fn check_zero_pad(bytes: &[u8], start: usize, end: usize) -> Result<(), VmError> {
    let slice = bytes.get(start..end).ok_or(VmError::InvalidRegionLayout)?;
    if slice.iter().any(|&b| b != 0) {
        return Err(VmError::NonZeroAlignmentPadding);
    }
    Ok(())
}

pub(super) fn validate_region_layout_and_padding(
    bytes: &[u8],
    header: &DnamBinHeaderWire,
    meta: &DnamBinRuntimeMetaWire,
    num_controls: usize,
    tsyn_count: usize,
) -> Result<(usize, usize, usize), VmError> {
    let arena0_off = header.arena0_offset.get() as usize;
    if arena0_off < 128 || (arena0_off & 63) != 0 || arena0_off > bytes.len() {
        return Err(VmError::InvalidRegionLayout);
    }
    let sc_off = meta.shared_controls_offset.get() as usize;
    let sc_len = meta.shared_controls_len.get() as usize;
    let expected_sc_len = num_controls * 64;
    if sc_len != expected_sc_len {
        return Err(VmError::InvalidRegionLayout);
    }
    let mut cursor = 128usize;
    if sc_len == 0 {
        if sc_off != 0 {
            return Err(VmError::InvalidRegionLayout);
        }
    } else {
        if sc_off < cursor || (sc_off & 63) != 0 || sc_off + sc_len > arena0_off {
            return Err(VmError::InvalidRegionLayout);
        }
        check_zero_pad(bytes, cursor, sc_off)?;
        let sc_aligned_end = align64(sc_off + sc_len);
        if sc_aligned_end > arena0_off {
            return Err(VmError::InvalidRegionLayout);
        }
        check_zero_pad(bytes, sc_off + sc_len, sc_aligned_end)?;
        cursor = sc_aligned_end;
    }

    let tsyn_off = meta.tsyn_offset.get() as usize;
    let tsyn_len = meta.tsyn_len.get() as usize;
    let expected_tsyn_len = tsyn_count
        .checked_mul(TSYN_ENTRY_BYTES)
        .ok_or(VmError::InvalidTempoSyncEntry)?;
    if tsyn_len != expected_tsyn_len {
        return Err(VmError::InvalidTempoSyncEntry);
    }
    if tsyn_len == 0 {
        if tsyn_off != 0 {
            return Err(VmError::InvalidRegionLayout);
        }
    } else {
        if tsyn_off < cursor || (tsyn_off & 63) != 0 || tsyn_off + tsyn_len > arena0_off {
            return Err(VmError::InvalidRegionLayout);
        }
        check_zero_pad(bytes, cursor, tsyn_off)?;
        let tsyn_aligned_end = align64(tsyn_off + tsyn_len);
        if tsyn_aligned_end > arena0_off {
            return Err(VmError::InvalidRegionLayout);
        }
        check_zero_pad(bytes, tsyn_off + tsyn_len, tsyn_aligned_end)?;
        cursor = tsyn_aligned_end;
    }

    check_zero_pad(bytes, cursor, arena0_off)?;
    Ok((sc_off, tsyn_off, arena0_off))
}

pub(super) fn validate_descriptors(
    descs: &[ControlClampDescriptorWire],
    num_controls: usize,
) -> Result<(), VmError> {
    let _ = ControlClampDescriptor::total_wire_xi_dim(descs)?;
    for d in descs {
        if d._reserved.get() != 0 {
            return Err(VmError::InvalidControlDescriptor);
        }
        if d.ctrl_kind == 0 {
            let def = d.default_val.get();
            let lo = d.safe_min_base.get();
            let hi = d.safe_max_base.get();
            let s = d.scale_norm.get();
            let o = d.offset_norm.get();
            if d.lobatto_degree > 3
                || !def.is_finite()
                || !lo.is_finite()
                || !hi.is_finite()
                || lo > hi
                || !s.is_finite()
                || !o.is_finite()
                || !d.anchor_nodes_norm.iter().all(|v| v.get().is_finite())
            {
                return Err(VmError::InvalidControlDescriptor);
            }
        } else if d.ctrl_kind == 1 {
            if d.lobatto_degree > 15 || d.active_options_mask.get() == 0 {
                return Err(VmError::InvalidControlDescriptor);
            }
        } else if d.ctrl_kind != 0xFF {
            return Err(VmError::InvalidControlDescriptor);
        }
        for r in &d.cond_rules {
            if r.rule_op == 0 {
                continue;
            }
            let sw_idx = r.switch_ctrl_idx.get() as usize;
            if sw_idx >= num_controls
                || descs[sw_idx].ctrl_kind != 1
                || r.switch_opt_idx > 15
                || !matches!(r.rule_op, 1 | 2 | 3 | 5 | 6)
                || !r.bound_val.get().is_finite()
            {
                return Err(VmError::InvalidControlDescriptor);
            }
        }
    }
    Ok(())
}

pub(super) fn validate_tsyn_entries(
    entries: &[TempoSyncEntryWire],
    descs: &[ControlClampDescriptorWire],
    num_controls: usize,
) -> Result<(), VmError> {
    for row in entries {
        let cidx = row.ctrl_idx.get() as usize;
        let sw_idx = row.switch_ctrl_idx.get() as usize;
        if cidx >= num_controls
            || descs[cidx].ctrl_kind != 0
            || row.has_switch_cond > 1
            || (row.has_switch_cond == 1
                && (sw_idx >= num_controls || descs[sw_idx].ctrl_kind != 1))
            || row.switch_opt_idx > 15
            || row.mode > 1
            || row.default_subdiv > 11
            || (row.flags.get() & !TSYN_FLAG_CLAMP_ONLY) != 0
        {
            return Err(VmError::InvalidTempoSyncEntry);
        }
        let dr = row.div_ratio.get();
        let bf = row.bpm_factor.get();
        let dmin = row.declared_min.get();
        let dmax = row.declared_max.get();
        if !dr.is_finite()
            || dr <= 0.0
            || !bf.is_finite()
            || bf <= 0.0
            || !dmin.is_finite()
            || !dmax.is_finite()
            || dmin > dmax
            || !row.lobatto_anchors.iter().all(|v| v.get().is_finite())
        {
            return Err(VmError::InvalidTempoSyncEntry);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bin::arena_wire::Arena0LiteWire;
    use crate::bin::header::{DNBN_FLAG_STEREO_OUT, DNBN_VERSION_MAJOR, DnamBinHeaderWire};
    use crate::control::ControlClampDescriptor;
    use zerocopy::FromZeros;
    use zerocopy::byteorder::little_endian::{F32, U16, U32};

    fn valid_hdr_meta() -> (DnamBinHeaderWire, DnamBinRuntimeMetaWire) {
        let mut h = DnamBinHeaderWire::new_zeroed();
        h.magic = DNBN_MAGIC;
        h.version_major = U16::new(DNBN_VERSION_MAJOR);
        h.flags = U16::new(1 | DNBN_FLAG_STEREO_OUT);
        h.reference_sample_rate_hz = U32::new(48_000);
        h.arena0_offset = U32::new(128);
        h.runtime_meta_bytes = U16::new(64);
        let mut m = DnamBinRuntimeMetaWire::new_zeroed();
        m.magic = DBRM_MAGIC;
        m.dc_blocker_pole_5hz = F32::new(crate::math::TANK_DC_BLOCKER_48K_F32);
        (h, m)
    }

    /// verify[container.dnam.vm-binary]
    #[test]
    fn test_prefix_and_region_validation_error_variants() {
        let (h0, m0) = valid_hdr_meta();
        assert!(validate_prefix_header(&h0, &m0).is_ok());

        // Legacy version_major < 5 fails closed!
        let mut h = h0;
        h.version_major = U16::new(4);
        assert_eq!(
            validate_prefix_header(&h, &m0),
            Err(VmError::UnsupportedVersion)
        );
        h = h0;
        h.max_present_tier = 4;
        assert_eq!(validate_prefix_header(&h, &m0), Err(VmError::InvalidTier));
        h = h0;
        h.reference_sample_rate_hz = U32::new(384_001);
        assert_eq!(
            validate_prefix_header(&h, &m0),
            Err(VmError::InvalidSampleRate)
        );
        h = h0;
        h.reference_sample_rate_hz = U32::new(384_000);
        assert!(validate_prefix_header(&h, &m0).is_ok());
        h = h0;
        h.num_controls = U16::new(17);
        assert_eq!(
            validate_prefix_header(&h, &m0),
            Err(VmError::InvalidControlDescriptor)
        );

        // Nonzero reserved DBRM fields fail closed!
        let mut m = m0;
        m.reserved_ext_offset = U32::new(128);
        assert_eq!(
            validate_prefix_header(&h0, &m),
            Err(VmError::InvalidHeaderFlagsOrReserved)
        );
        m = m0;
        m.reserved_ro_f32 = F32::new(0.99);
        assert_eq!(
            validate_prefix_header(&h0, &m),
            Err(VmError::InvalidHeaderFlagsOrReserved)
        );
        m = m0;
        m.reserved_tail_u32 = U32::new(8);
        assert_eq!(
            validate_prefix_header(&h0, &m),
            Err(VmError::InvalidHeaderFlagsOrReserved)
        );
    }

    /// verify[container.dnam.vm-binary]
    #[test]
    fn test_descriptor_xi_dim_tsyn_and_arena_validation_errors() {
        let bad_kind = ControlClampDescriptorWire {
            ctrl_kind: 9,
            ..ControlClampDescriptorWire::new_zeroed()
        };
        assert_eq!(
            validate_descriptors(&[bad_kind], 1),
            Err(VmError::InvalidControlDescriptor)
        );

        // xi_dim > 64 fails closed at parse time!
        let wide_switches = [ControlClampDescriptor::switch(16, 0xFFFF, 0).to_wire(); 5];
        assert_eq!(
            validate_descriptors(&wide_switches, 5),
            Err(VmError::InvalidControlDescriptor)
        );

        let r0 = ControlClampDescriptor::range(0.0, 1.0, 0.5, 3, [0.0; 3]).to_wire();
        let bad_tsyn = TempoSyncEntryWire {
            ctrl_idx: U16::new(0),
            div_ratio: F32::new(0.0),
            bpm_factor: F32::new(1.0),
            ..TempoSyncEntryWire::new_zeroed()
        };
        assert_eq!(
            validate_tsyn_entries(&[bad_tsyn], &[r0], 1),
            Err(VmError::InvalidTempoSyncEntry)
        );

        let a0 = Arena0LiteWire::default_v5();
        let (_, m0) = valid_hdr_meta();
        assert!(
            validate_arenas_v5(ArenaValidationInput {
                arena0: &a0,
                arena1: None,
                arena2: None,
                arena3: None,
                max_present_tier: 0,
                meta: &m0,
            })
            .is_ok()
        );
    }
}
