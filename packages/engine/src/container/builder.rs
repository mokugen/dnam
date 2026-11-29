//! Canonical `v3.0` (`"sona"`) `.dnam` container builder (`build_dnam_container`) and `DMU1`
//! in-place mutable suffix editor (`update_header_in_place`).
//!
//! Canonical Reference: `docs/specs/containers/dnam_binary_format.md`.

use alloc::string::{String, ToString};
use alloc::vec::Vec;

use dnam_vm::bin::DnamBinView;
use dnam_vm::control::Cp1ContributorSlot;
use zerocopy::{FromBytes, IntoBytes};

use crate::provenance::canonicalize_jcs_value;
use crate::schema::{DnamError, DnamJsonHeader, SchemaOptionExt, SchemaVersion, reject_if};

use super::wire::{
    DCRC_RECORD_SIZE, DEFAULT_DMU1_TRAILER_CAPACITY, DMU1_HEADER_SIZE, DcrcAuthRecord,
    DnamDirectoryWire, V4_HEADER_OFFSET, V4_PREAMBLE_SIZE, V4ContainerBuildSpec,
    build_dmu1_mutable_frame, build_v4_dnam_container_with_dbin, encode_cp1_shared_stream,
    parse_strict_json_object_bytes, validate_mutable_json_schema,
    validate_v4_dnam_layout_with_max_profile,
};
use super::{
    ARENA_OFFSET_FULL_END, ARENA_OFFSET_LITE_END, ARENA_OFFSET_PRO_END, ARENA_OFFSET_ULTRA_END,
    FLAG_ENCRYPTED_ARENA, FLAG_HAS_SIGNATURES, FLAG_STEREO_OUT, crc32c_update,
};

fn build_mutable_dmu1_json_bytes(header: &DnamJsonHeader) -> Result<Vec<u8>, DnamError> {
    let mut dmu_obj = serde_json::Map::new();
    if !header.presets.is_empty() {
        dmu_obj.insert(
            "presets".to_string(),
            serde_json::to_value(&header.presets)
                .map_err(|e| DnamError::InvalidJsonHeader(e.to_string()))?,
        );
    }
    if !header.user_metadata.is_empty() {
        dmu_obj.insert(
            "user_metadata".to_string(),
            serde_json::to_value(&header.user_metadata)
                .map_err(|e| DnamError::InvalidJsonHeader(e.to_string()))?,
        );
    }
    let mut ctrl_um = serde_json::Map::new();
    for ctrl in &header.controls_schema {
        if !ctrl.user_metadata.is_empty() {
            ctrl_um.insert(
                ctrl.id.clone(),
                serde_json::to_value(&ctrl.user_metadata)
                    .map_err(|e| DnamError::InvalidJsonHeader(e.to_string()))?,
            );
        }
    }
    if !ctrl_um.is_empty() {
        dmu_obj.insert(
            "control_user_metadata".to_string(),
            serde_json::Value::Object(ctrl_um),
        );
    }
    if !header.stem_user_metadata.is_empty() {
        dmu_obj.insert(
            "stem_user_metadata".to_string(),
            serde_json::to_value(&header.stem_user_metadata)
                .map_err(|e| DnamError::InvalidJsonHeader(e.to_string()))?,
        );
    }
    let doc = serde_json::Value::Object(dmu_obj);
    validate_mutable_json_schema(&doc)?;
    serde_json::to_vec(&doc).map_err(|e| DnamError::InvalidJsonHeader(e.to_string()))
}

fn strip_dmu1_mutable_fields_from_header_value(val: &mut serde_json::Value) {
    if let Some(root) = val.as_object_mut() {
        root.remove("presets");
        root.remove("user_metadata");
        root.remove("stem_user_metadata");
        if let Some(ctrls) = root
            .get_mut("controls_schema")
            .and_then(serde_json::Value::as_array_mut)
        {
            for ctrl in ctrls {
                if let Some(c_obj) = ctrl.as_object_mut() {
                    c_obj.remove("user_metadata");
                }
            }
        }
    }
}

fn strip_mutable_and_crc_fields_for_in_place_comparison(val: &mut serde_json::Value) {
    strip_dmu1_mutable_fields_from_header_value(val);
    if let Some(tiers) = val
        .get_mut("slimmable_tiers")
        .and_then(serde_json::Value::as_object_mut)
    {
        for name in ["lite", "full", "pro", "ultra"] {
            if let Some(t_obj) = tiers
                .get_mut(name)
                .and_then(serde_json::Value::as_object_mut)
            {
                t_obj.remove("prefix_crc32c");
            }
        }
    }
}

/// Builds a canonical `v3.0` (`"sona"`) 64B-aligned runtime `.dnam` container byte vector.
pub fn build_dnam_container(
    header: &mut DnamJsonHeader,
    plaintext_arena_crc_source: &[u8],
    stored_arena_bytes: &[u8],
    encrypted_arena: bool,
) -> Result<Vec<u8>, DnamError> {
    build_dnam_container_inner(
        header,
        plaintext_arena_crc_source,
        stored_arena_bytes,
        encrypted_arena,
        &[],
        &[],
    )
}

/// Builds a canonical `v3.0` (`"sona"`) 64B-aligned runtime `.dnam` container byte vector with optional
/// packed `CP1\0` control contributors in Region 4 `shared_extent`.
pub fn build_dnam_container_with_cp1(
    header: &mut DnamJsonHeader,
    plaintext_arena_crc_source: &[u8],
    stored_arena_bytes: &[u8],
    encrypted_arena: bool,
    cp1_slots: &[Cp1ContributorSlot],
) -> Result<Vec<u8>, DnamError> {
    build_dnam_container_inner(
        header,
        plaintext_arena_crc_source,
        stored_arena_bytes,
        encrypted_arena,
        cp1_slots,
        &[],
    )
}

/// Builds a canonical `v3.0` (`"sona"`) `.dnam` hybrid container embedding a verbatim Layer 0
/// `.dnam-bin` prefix (`dbin_prefix_bytes`) immediately after `auth_extent`, leaving Region 4 empty.
pub fn build_dnam_container_with_dbin(
    header: &mut DnamJsonHeader,
    plaintext_arena_crc_source: &[u8],
    stored_arena_bytes: &[u8],
    dbin_prefix_bytes: &[u8],
    encrypted_arena: bool,
) -> Result<Vec<u8>, DnamError> {
    reject_if(
        dbin_prefix_bytes.is_empty() || !dbin_prefix_bytes.len().is_multiple_of(64),
        "dbin_prefix_bytes must be non-empty and 64-byte aligned",
    )?;
    build_dnam_container_inner(
        header,
        plaintext_arena_crc_source,
        stored_arena_bytes,
        encrypted_arena,
        &[],
        dbin_prefix_bytes,
    )
}

/// Builds a canonical `v3.0` (`"sona"`) Open hybrid `.dnam` container directly from a validated
/// Layer 0 `.dnam-bin` byte buffer so `[dbin_offset..retained_tier_end]` is byte-identical to `dnam_bin_bytes`.
pub fn build_dnam_container_from_dnam_bin(
    header: &mut DnamJsonHeader,
    dnam_bin_bytes: &[u8],
) -> Result<Vec<u8>, DnamError> {
    let view = DnamBinView::parse(dnam_bin_bytes).map_err(super::view::map_vm_error)?;
    let arena0_off = view.header.arena0_offset.get() as usize;
    let dbin_prefix = &dnam_bin_bytes[..arena0_off];
    let arena_slice = &dnam_bin_bytes[arena0_off..];
    build_dnam_container_with_dbin(header, arena_slice, arena_slice, dbin_prefix, false)
}

fn build_dnam_container_inner(
    header: &mut DnamJsonHeader,
    plaintext_arena_crc_source: &[u8],
    stored_arena_bytes: &[u8],
    encrypted_arena: bool,
    cp1_slots: &[Cp1ContributorSlot],
    dbin_prefix_bytes: &[u8],
) -> Result<Vec<u8>, DnamError> {
    let lite_end = ARENA_OFFSET_LITE_END as usize;
    let full_end = ARENA_OFFSET_FULL_END as usize;
    let pro_end = ARENA_OFFSET_PRO_END as usize;
    let ultra_end = ARENA_OFFSET_ULTRA_END as usize;

    if stored_arena_bytes.len() < lite_end || (stored_arena_bytes.len() & 0x3F) != 0 {
        return Err(DnamError::UnalignedOffset {
            field: "stored_arena_bytes.len",
            offset: stored_arena_bytes.len() as u32,
        });
    }
    let tier_slices: Vec<&[u8]> = match stored_arena_bytes.len() {
        len if len == lite_end => alloc::vec![&stored_arena_bytes[..lite_end]],
        len if len == full_end => alloc::vec![
            &stored_arena_bytes[..lite_end],
            &stored_arena_bytes[lite_end..full_end],
        ],
        len if len == pro_end => alloc::vec![
            &stored_arena_bytes[..lite_end],
            &stored_arena_bytes[lite_end..full_end],
            &stored_arena_bytes[full_end..pro_end],
        ],
        len if len == ultra_end => alloc::vec![
            &stored_arena_bytes[..lite_end],
            &stored_arena_bytes[lite_end..full_end],
            &stored_arena_bytes[full_end..pro_end],
            &stored_arena_bytes[pro_end..ultra_end],
        ],
        _ => {
            const _: () = assert!(
                ARENA_OFFSET_LITE_END == 5_440
                    && ARENA_OFFSET_FULL_END == 8_896
                    && ARENA_OFFSET_PRO_END == 17_216
                    && ARENA_OFFSET_ULTRA_END == 30_464
            );
            return Err(DnamError::SchemaValidationError(alloc::format!(
                "runtime .dnam arena must equal canonical Lite ({lite_end} B), Full ({full_end} B), Pro ({pro_end} B), or Ultra ({ultra_end} B)"
            )));
        }
    };

    if plaintext_arena_crc_source.len() < stored_arena_bytes.len() {
        return Err(DnamError::BufferTooSmall {
            expected: stored_arena_bytes.len(),
            actual: plaintext_arena_crc_source.len(),
        });
    }

    let schema_ver = SchemaVersion::parse(&header.version)?;
    schema_ver.ensure_supported()?;
    if header.architecture != "sona" {
        return Err(DnamError::UnsupportedVersion {
            major: schema_ver.major,
            minor: schema_ver.minor,
        });
    }
    reject_if(
        header.sample_rate_train_hz != 48_000,
        "v3.0 .dnam container requires sample_rate_train_hz == 48000",
    )?;

    let weights_len = stored_arena_bytes.len();
    let crc_lite = crc32c_update(0, &plaintext_arena_crc_source[..lite_end]);
    let crc_full = if weights_len >= full_end {
        crc32c_update(crc_lite, &plaintext_arena_crc_source[lite_end..full_end])
    } else {
        crc_lite
    };
    let crc_pro = if weights_len >= pro_end {
        crc32c_update(crc_full, &plaintext_arena_crc_source[full_end..pro_end])
    } else {
        crc_full
    };
    let crc_ultra = if weights_len >= ultra_end {
        crc32c_update(crc_pro, &plaintext_arena_crc_source[pro_end..ultra_end])
    } else {
        crc_pro
    };

    header.slimmable_tiers.lite.prefix_crc32c = crc_lite;
    header.slimmable_tiers.full.prefix_crc32c = crc_full;
    header.slimmable_tiers.pro.prefix_crc32c = crc_pro;
    header.slimmable_tiers.ultra.prefix_crc32c = crc_ultra;

    let dmu_payload = build_mutable_dmu1_json_bytes(header)?;
    if DMU1_HEADER_SIZE + dmu_payload.len() > DEFAULT_DMU1_TRAILER_CAPACITY {
        return Err(DnamError::HeaderCapacityExceeded {
            capacity: DEFAULT_DMU1_TRAILER_CAPACITY,
            required: DMU1_HEADER_SIZE + dmu_payload.len(),
        });
    }
    let dmu1_frame = build_dmu1_mutable_frame(&dmu_payload, DEFAULT_DMU1_TRAILER_CAPACITY)?;

    let hdr_json_bytes = header
        .to_json_vec()
        .map_err(|e| DnamError::InvalidJsonHeader(e.to_string()))?;
    let mut region3_val = parse_strict_json_object_bytes(&hdr_json_bytes)?;
    strip_dmu1_mutable_fields_from_header_value(&mut region3_val);
    let mut region3_str = String::with_capacity(hdr_json_bytes.len());
    canonicalize_jcs_value(&region3_val, &mut region3_str);
    let region3_bytes = region3_str.into_bytes();

    let compiled_descs = header.compile_clamp_descriptors()?;
    let shared_bytes = if dbin_prefix_bytes.is_empty() {
        let cp1_bytes = encode_cp1_shared_stream(cp1_slots)?;
        let mut buf = Vec::with_capacity(compiled_descs.len() * 64 + cp1_bytes.len());
        for desc in &compiled_descs {
            buf.extend_from_slice(desc.to_wire().as_bytes());
        }
        buf.extend_from_slice(&cp1_bytes);
        buf
    } else {
        reject_if(
            !cp1_slots.is_empty(),
            "cp1_slots must be empty when embedding dbin_prefix_bytes",
        )?;
        Vec::new()
    };

    let has_authorized_devices = header
        .metadata
        .signatures
        .as_ref()
        .and_then(|s| s.marketplace_receipt.as_ref())
        .is_some_and(|r| !r.authorized_devices.is_empty());
    let protection_profile = u8::from(encrypted_arena || has_authorized_devices);

    let mut flags_hint = 0u16;
    if header.io_config.output_mode != "mono" {
        flags_hint |= FLAG_STEREO_OUT;
    }
    if encrypted_arena {
        flags_hint |= FLAG_ENCRYPTED_ARENA;
    }
    if header.metadata.signatures.is_some() {
        flags_hint |= FLAG_HAS_SIGNATURES;
    }

    let placeholder_auth = [0u8; DCRC_RECORD_SIZE];
    let mut container = build_v4_dnam_container_with_dbin(&V4ContainerBuildSpec {
        protection_profile,
        header_bytes: &region3_bytes,
        shared_bytes: &shared_bytes,
        auth_bytes: &placeholder_auth,
        dbin_prefix_bytes,
        tier_slices: &tier_slices,
        mutable_frame_bytes: Some(&dmu1_frame),
        auth_kind: 0,
    })?;

    let dir = DnamDirectoryWire::ref_from_bytes(&container[V4_PREAMBLE_SIZE..V4_HEADER_OFFSET])
        .ok()
        .or_schema_err("invalid v3 directory")?;
    let auth_offset = dir.authentication_envelope_offset.get() as usize;
    let crc_prefix = crc32c_update(0, &container[..auth_offset]);
    let crc_dbin_prefix = if dbin_prefix_bytes.is_empty() {
        0
    } else {
        let d_off = dir.dbin_offset.get() as usize;
        let d_len = dir.dbin_prefix_bytes.get() as usize;
        crc32c_update(0, &container[d_off..d_off + d_len])
    };
    let dcrc = DcrcAuthRecord {
        crc_prefix,
        crc_tiers: [crc_lite, crc_full, crc_pro, crc_ultra],
        num_controls: header.controls_schema.len().min(u16::MAX as usize) as u16,
        flags_hint,
        tail_time_ms_bits: header.io_config.tail_time_ms.to_bits(),
        crc_dbin_prefix,
    };
    container[auth_offset..auth_offset + DCRC_RECORD_SIZE].copy_from_slice(&dcrc.to_bytes());

    Ok(container)
}

/// Updates the `DMU1` mutable suffix (`presets`, `user_metadata`, `control_user_metadata`) of an
/// existing canonical `v3.0` `.dnam` container in-place (`< 0.1 ms`) without altering the immutable
/// Region 3 JCS header, Region 4 control descriptors, or tensor arenas.
pub fn update_header_in_place(
    container_bytes: &mut [u8],
    new_header: &DnamJsonHeader,
) -> Result<(), DnamError> {
    let layout = validate_v4_dnam_layout_with_max_profile(container_bytes, 1)?;
    new_header.validate()?;

    let existing_json_slice =
        &container_bytes[layout.header_extent.0..layout.header_extent.0 + layout.header_extent.1];
    let mut existing_val = parse_strict_json_object_bytes(existing_json_slice)?;
    strip_mutable_and_crc_fields_for_in_place_comparison(&mut existing_val);
    let mut existing_jcs = String::with_capacity(existing_json_slice.len());
    canonicalize_jcs_value(&existing_val, &mut existing_jcs);

    let candidate_bytes = new_header
        .to_json_vec()
        .map_err(|e| DnamError::InvalidJsonHeader(e.to_string()))?;
    let mut candidate_val = parse_strict_json_object_bytes(&candidate_bytes)?;
    strip_mutable_and_crc_fields_for_in_place_comparison(&mut candidate_val);
    let mut candidate_jcs = String::with_capacity(candidate_bytes.len());
    canonicalize_jcs_value(&candidate_val, &mut candidate_jcs);

    if existing_jcs != candidate_jcs {
        return Err(DnamError::SchemaValidationError(
            "update_header_in_place only permits editing mutable DMU1 fields (presets, user_metadata, control_user_metadata)".to_string(),
        ));
    }

    let payload_bytes = build_mutable_dmu1_json_bytes(new_header)?;
    let cap = layout.mutable_extent.1;
    if DMU1_HEADER_SIZE + payload_bytes.len() > cap {
        return Err(DnamError::HeaderCapacityExceeded {
            capacity: cap,
            required: DMU1_HEADER_SIZE + payload_bytes.len(),
        });
    }
    let dmu1 = build_dmu1_mutable_frame(&payload_bytes, cap)?;
    container_bytes[layout.mutable_extent.0..layout.mutable_extent.0 + cap].copy_from_slice(&dmu1);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::container::{
        ARENA_OFFSET_FULL_END, ARENA_OFFSET_LITE_END, ARENA_OFFSET_PRO_END, ARENA_OFFSET_ULTRA_END,
        DnamPreamble,
    };
    use crate::schema::{ControlKind, ControlSchemaDef, ControlUiHints, DnamJsonHeader, PresetDef};
    use crate::types::Tier;
    use alloc::collections::BTreeMap;
    use alloc::string::ToString;
    use alloc::vec;

    fn header_with_mutable_fields() -> DnamJsonHeader {
        let mut hdr = DnamJsonHeader::default_reference();
        hdr.user_metadata
            .insert("note".to_string(), serde_json::json!("initial"));
        let mut preset_meta = BTreeMap::new();
        preset_meta.insert("favorite".to_string(), serde_json::json!(true));
        hdr.presets.push(PresetDef {
            id: "clean".to_string(),
            name: "Clean".to_string(),
            description: Some("Clean preset".to_string()),
            controls: BTreeMap::from([("gain".to_string(), serde_json::json!(0.25))]),
            user_metadata: preset_meta,
        });
        hdr.controls_schema.push(ControlSchemaDef {
            id: "gain".to_string(),
            name: "Gain".to_string(),
            kind: ControlKind::Range,
            unit: Some("%".to_string()),
            lobatto_degree: Some(2),
            anchor_nodes_norm: Some(vec![0.0, -1.0, 1.0]),
            declared_range: Some([0.0, 1.0]),
            safe_clamped_range: Some([0.0, 1.0]),
            default: serde_json::json!(0.5),
            conditional_bounds: Vec::new(),
            represented_switch_options: None,
            declared_options: None,
            active_options: None,
            clamp_warning: None,
            ui_hints: ControlUiHints::default(),
            calibration: None,
            user_metadata: BTreeMap::from([("color".to_string(), serde_json::json!("amber"))]),
        });
        hdr
    }

    #[test]
    fn test_build_dnam_container_tier_sizes_and_errors() {
        for (len, expected_tier) in [
            (ARENA_OFFSET_LITE_END as usize, Tier::Lite),
            (ARENA_OFFSET_FULL_END as usize, Tier::Full),
            (ARENA_OFFSET_PRO_END as usize, Tier::Pro),
            (ARENA_OFFSET_ULTRA_END as usize, Tier::Ultra),
        ] {
            let mut hdr = header_with_mutable_fields();
            let arena = vec![0x3Cu8; len];
            let bytes = build_dnam_container(&mut hdr, &arena, &arena, false).unwrap();
            let preamble = DnamPreamble::from_bytes(&bytes).unwrap();
            assert_eq!(preamble.highest_tier(), expected_tier);
        }

        // Sub-Lite / unaligned length returns UnalignedOffset; wrong 64B-aligned size returns SchemaValidationError
        let mut hdr = DnamJsonHeader::default_reference();
        let short_arena = vec![0u8; 128];
        assert!(matches!(
            build_dnam_container(&mut hdr, &short_arena, &short_arena, false),
            Err(DnamError::UnalignedOffset { .. })
        ));
        let bad_arena = vec![0u8; ARENA_OFFSET_LITE_END as usize + 64];
        assert!(matches!(
            build_dnam_container(&mut hdr, &bad_arena, &bad_arena, false),
            Err(DnamError::SchemaValidationError(_))
        ));

        // Encrypted arena requires plaintext CRC source >= stored arena length
        let full_arena = vec![0u8; ARENA_OFFSET_FULL_END as usize];
        let short_plain = vec![0u8; 64];
        assert!(matches!(
            build_dnam_container(&mut hdr, &short_plain, &full_arena, true),
            Err(DnamError::BufferTooSmall { .. })
        ));
        let enc_bytes = build_dnam_container(&mut hdr, &full_arena, &full_arena, true).unwrap();
        assert!(
            DnamPreamble::from_bytes(&enc_bytes)
                .unwrap()
                .is_encrypted_arena()
        );

        // Oversized mutable DMU1 metadata exceeds DEFAULT_DMU1_TRAILER_CAPACITY
        let mut huge_hdr = DnamJsonHeader::default_reference();
        huge_hdr.user_metadata.insert(
            "blob".to_string(),
            serde_json::Value::String("x".repeat(DEFAULT_DMU1_TRAILER_CAPACITY + 512)),
        );
        assert!(matches!(
            build_dnam_container(&mut huge_hdr, &full_arena, &full_arena, false),
            Err(DnamError::HeaderCapacityExceeded { .. })
        ));
    }

    #[test]
    fn test_update_header_in_place_mutable_only_and_capacity_checks() {
        let mut orig = header_with_mutable_fields();
        let lite_arena = vec![0u8; ARENA_OFFSET_LITE_END as usize];
        let mut container =
            build_dnam_container(&mut orig, &lite_arena, &lite_arena, false).unwrap();

        // Editing mutable fields (user_metadata, presets, controls_schema[*].user_metadata) succeeds
        let mut edited = orig.clone();
        edited
            .user_metadata
            .insert("note".to_string(), serde_json::json!("updated"));
        edited.presets[0]
            .user_metadata
            .insert("favorite".to_string(), serde_json::json!(false));
        edited.controls_schema[0]
            .user_metadata
            .insert("color".to_string(), serde_json::json!("cyan"));
        update_header_in_place(&mut container, &edited).unwrap();

        // Editing immutable field (metadata.name) must fail cleanly
        let mut immut_edited = edited.clone();
        immut_edited.metadata.name = "Changed Immutable Name".to_string();
        assert!(matches!(
            update_header_in_place(&mut container, &immut_edited),
            Err(DnamError::SchemaValidationError(_))
        ));

        // Exceeding DMU1 frame capacity must return HeaderCapacityExceeded
        let mut too_big = edited;
        too_big.user_metadata.insert(
            "huge".to_string(),
            serde_json::Value::String("y".repeat(DEFAULT_DMU1_TRAILER_CAPACITY + 256)),
        );
        assert!(matches!(
            update_header_in_place(&mut container, &too_big),
            Err(DnamError::HeaderCapacityExceeded { .. })
        ));
    }

    #[test]
    fn test_build_dnam_container_with_dbin_and_from_dnam_bin() {
        use dnam_vm::bin::{DnamBinBuildInput, encode_dnam_bin};
        let a0 = DnamBinBuildInput::default_arena0_lite();
        let dnam_bin = encode_dnam_bin(&DnamBinBuildInput {
            reference_sample_rate_hz: 48_000,
            header_flags: 0,
            ext_ring_pow2_frames: 0,
            ext_ring_lines: 0,
            ext_ring_format: 0,
            declared_max_delay_48k: 64,
            dc_blocker_pole_5hz: 0.995,
            tail_time_ms: 0.0,
            ro_pole_48k: 0.0,
            switch_xfade_samples: 128,
            content_hash_prefix: [0; 8],
            controls: &[],
            cp1_overflow: &[],
            tsyn: &[],
            cext: None,
            arena0: &a0,
            arena1: None,
            arena2: None,
            arena3: None,
        })
        .unwrap();
        let mut hdr = DnamJsonHeader::default_reference();
        let hybrid = build_dnam_container_from_dnam_bin(&mut hdr, &dnam_bin).unwrap();
        let preamble = DnamPreamble::from_bytes(&hybrid).unwrap();
        assert_eq!(preamble.dbin_prefix_bytes, 128);
        assert_ne!(preamble.crc_dbin_prefix, 0);
        assert_eq!(
            crate::container::extract_dnam_bin(&hybrid).unwrap(),
            dnam_bin.as_slice()
        );
        let lite_end = crate::container::ARENA_OFFSET_LITE_END as usize;
        let lite_zeros = alloc::vec![0u8; lite_end];
        assert!(
            build_dnam_container_with_dbin(&mut hdr, &lite_zeros, &lite_zeros, &[], false).is_err()
        );
        assert!(
            build_dnam_container_with_dbin(&mut hdr, &lite_zeros, &lite_zeros, &[0; 65], false)
                .is_err()
        );
    }
}
