//! Target-agnostic `.dnam` model, `DMU1` mutable frame, JCS, `CRC32C`,
//! and `uplo='U'` Gram matrix core functions (`ref[sdk.ts.model.containers-and-gram]`).

use std::collections::BTreeMap;

#[cfg(feature = "worker-trainer")]
use dnam_capture::proj::{pack_uplo_u_f64, unpack_uplo_u_f64, uplo_u_packed_len};
use dnam_engine::Tier;
use dnam_engine::container::{
    DnamContainerView, DnamPreamble, StructuredConditionalBound, build_dmu1_mutable_frame,
    build_dnam_container, build_dnam_container_from_dnam_bin, build_dnam_container_with_cp1,
    build_dnam_container_with_dbin, crc32c_compute, extract_dnam_bin,
    parse_and_validate_dmu1_frame, project_immutable_header_value, serialize_jcs_value,
    strip_container_to_tier, strip_v4_open_dnam_container, update_header_in_place,
    validate_v4_open_dnam_layout,
};
use dnam_engine::provenance::{RustCryptoProvider, decode_hex_array};
use dnam_engine::schema::{
    ControlCalibration, ControlCalibrationRole, ControlKind, ControlSchemaDef, ControlUiHints,
    DnamJsonHeader, PresetDef, SchemaVersion, TempoSubdivision,
};
use dnam_vm::bin::{
    ARENA0_LITE_BYTES, ARENA1_FULL_CUMULATIVE_BYTES, ARENA2_PRO_CUMULATIVE_BYTES,
    ARENA3_ULTRA_CUMULATIVE_BYTES, Arena0LiteWire, Arena1FullDeltaWire, Arena2ProDeltaWire,
    Arena3UltraDeltaWire, DNBN_FLAG_AUTO_UNITY, DNBN_FLAG_SINGLE_INPUT, DNBN_FLAG_STEREO_OUT,
    DNBN_FLAG_WET_POLARITY_INV, DnamBinBuildInput, DnamBinView, PIPE_MAGIC_HI, PIPE_MAGIC_MASK,
    TempoSyncEntryWire, encode_dnam_bin,
};
use zerocopy::byteorder::little_endian::{F32, U16, U32};
use zerocopy::{FromBytes, FromZeros};

use crate::error::{format_tagged_dnam_error, validation_err};

/// Validated container metadata extracted by [`validate_container_with_key_core`].
#[derive(Debug, Clone)]
pub struct ValidatedContainerInfo {
    pub preamble: DnamPreamble,
    pub magic_str: String,
    pub verification_status: String,
    pub protection_profile: String,
    pub header_json: String,
    pub arena_bytes: Vec<u8>,
}

pub(crate) fn build_crypto_provider(
    device_id_hash: Option<&str>,
    device_secret_32: Option<&[u8]>,
    trusted_marketplace_pubkey_hex: Option<&str>,
) -> Result<RustCryptoProvider, String> {
    let mut crypto = RustCryptoProvider::new();
    if let Some(sec) = device_secret_32
        && !sec.is_empty()
    {
        let sec_arr: &[u8; 32] = sec.try_into().map_err(|_| {
            validation_err(format!("deviceSecret must be 32 bytes, got {}", sec.len()))
        })?;
        if let Some(id) = device_id_hash
            && !id.is_empty()
        {
            crypto = crypto.with_device_key(id, *sec_arr);
        }
    }
    if let Some(mkt_pk_hex) = trusted_marketplace_pubkey_hex
        && !mkt_pk_hex.is_empty()
    {
        let mkt_pk =
            decode_hex_array::<32>(mkt_pk_hex).map_err(|e| format_tagged_dnam_error(&e))?;
        crypto = crypto.with_marketplace_pubkey(mkt_pk);
    }
    Ok(crypto)
}

pub fn validate_container_with_key_core(
    container_bytes: &[u8],
    device_id_hash: Option<&str>,
    device_secret_32: Option<&[u8]>,
    trusted_marketplace_pubkey_hex: Option<&str>,
) -> Result<ValidatedContainerInfo, String> {
    let crypto = build_crypto_provider(
        device_id_hash,
        device_secret_32,
        trusted_marketplace_pubkey_hex,
    )?;
    let view = DnamContainerView::from_bytes(container_bytes, &crypto)
        .map_err(|e| format_tagged_dnam_error(&e))?;
    let header_json = view
        .header
        .to_json_string()
        .map_err(|e| validation_err(e.to_string()))?;

    Ok(ValidatedContainerInfo {
        preamble: view.preamble,
        magic_str: String::from_utf8_lossy(&view.preamble.magic).into_owned(),
        verification_status: format!("{:?}", view.verification_status),
        protection_profile: view.protection_profile.as_str().to_string(),
        header_json,
        arena_bytes: view.arena_storage.as_bytes().to_vec(),
    })
}

pub(crate) fn populate_reference_controls_and_header(header: &mut DnamJsonHeader) {
    header.io_config.capabilities.supports_trails = true;
    header.io_config.capabilities.tempo_sync_capable = true;

    header.controls_schema = vec![
        ControlSchemaDef {
            id: "gain".to_string(),
            name: "Drive".to_string(),
            kind: ControlKind::Range,
            unit: Some("dB".to_string()),
            lobatto_degree: Some(2),
            anchor_nodes_norm: Some(vec![0.0, -1.0, 1.0]),
            declared_range: Some([0.0, 10.0]),
            safe_clamped_range: Some([0.0, 9.5]),
            default: serde_json::json!(5.0),
            conditional_bounds: vec![StructuredConditionalBound {
                when: vec![("boost".to_string(), "on".to_string())],
                min: None,
                max: Some(8.0),
            }],
            represented_switch_options: None,
            declared_options: None,
            active_options: None,
            clamp_warning: Some(
                "[CLAMP-RANGE] Clamped at 9.5 dB (8.0 dB when boost=on)".to_string(),
            ),
            ui_hints: ControlUiHints {
                section: Some("Preamp".to_string()),
                order: 0,
                widget: Some("knob".to_string()),
                size: Some("lg".to_string()),
                polarity: Some("unipolar".to_string()),
                midpoint: Some(4.0),
                detents: vec![5.0],
                step: Some(0.1),
                decimals: Some(1),
                scale_labels: BTreeMap::new(),
                option_labels: BTreeMap::new(),
                color_hex: Some("#F59E0B".to_string()),
            },
            calibration: None,
            user_metadata: BTreeMap::new(),
        },
        ControlSchemaDef {
            id: "boost".to_string(),
            name: "Boost".to_string(),
            kind: ControlKind::Switch,
            unit: None,
            lobatto_degree: None,
            anchor_nodes_norm: None,
            declared_range: None,
            safe_clamped_range: None,
            default: serde_json::json!("off"),
            conditional_bounds: Vec::new(),
            represented_switch_options: None,
            declared_options: Some(vec![
                "off".to_string(),
                "on".to_string(),
                "ultra".to_string(),
            ]),
            active_options: Some(vec!["off".to_string(), "on".to_string()]),
            clamp_warning: Some("[CLAMP-SWITCH] Option 'ultra' unobserved".to_string()),
            ui_hints: ControlUiHints {
                section: Some("Preamp".to_string()),
                order: 1,
                widget: Some("toggle".to_string()),
                ..Default::default()
            },
            calibration: None,
            user_metadata: BTreeMap::new(),
        },
        ControlSchemaDef {
            id: "delay_ms".to_string(),
            name: "Delay Time".to_string(),
            kind: ControlKind::Range,
            unit: Some("ms".to_string()),
            lobatto_degree: Some(2),
            anchor_nodes_norm: Some(vec![0.0, -1.0, 1.0]),
            declared_range: Some([20.0, 1000.0]),
            safe_clamped_range: Some([20.0, 1000.0]),
            default: serde_json::json!(250.0),
            conditional_bounds: Vec::new(),
            represented_switch_options: None,
            declared_options: None,
            active_options: None,
            clamp_warning: None,
            ui_hints: ControlUiHints {
                section: Some("Spatial Tank".to_string()),
                order: 2,
                widget: Some("knob".to_string()),
                ..Default::default()
            },
            calibration: Some(ControlCalibration {
                role: ControlCalibrationRole::DelayTimeMs,
                lobatto_physical_anchors: Some([20.0, 350.0, 1000.0]),
                conditional_physical_anchors: Vec::new(),
                tempo_sync_default_subdivision: Some(TempoSubdivision::Eighth),
            }),
            user_metadata: BTreeMap::new(),
        },
    ];

    let mut preset_controls = BTreeMap::new();
    preset_controls.insert("gain".to_string(), serde_json::json!(6.5));
    preset_controls.insert("boost".to_string(), serde_json::json!("on"));
    header.presets = vec![PresetDef {
        id: "warm_slapback".to_string(),
        name: "Warm Slapback".to_string(),
        description: Some("DNAM Studio reference preset".to_string()),
        controls: preset_controls,
        user_metadata: BTreeMap::new(),
    }];
}

fn compile_tsyn_entries(header: &DnamJsonHeader) -> Vec<TempoSyncEntryWire> {
    let mut entries = Vec::new();
    for (idx, ctrl) in header.controls_schema.iter().enumerate() {
        let Some(cal) = &ctrl.calibration else {
            continue;
        };
        let mode = match cal.role {
            ControlCalibrationRole::DelayTimeMs | ControlCalibrationRole::GrainSizeMs => 0_u8,
            ControlCalibrationRole::LfoRateHz => 1_u8,
            _ => continue,
        };
        let Some(anchors) = cal.lobatto_physical_anchors else {
            continue;
        };
        let [decl_min, decl_max] = ctrl.declared_range.unwrap_or([anchors[0], anchors[2]]);
        let subdiv = cal
            .tempo_sync_default_subdivision
            .unwrap_or(TempoSubdivision::Quarter) as u8;
        entries.push(TempoSyncEntryWire {
            ctrl_idx: U16::new(idx as u16),
            switch_ctrl_idx: U16::new(0),
            switch_opt_idx: 0,
            has_switch_cond: 0,
            mode,
            default_subdiv: subdiv,
            flags: U32::new(0),
            div_ratio: F32::new(1.0),
            bpm_factor: F32::new(1.0),
            lobatto_anchors: anchors.map(F32::new),
            declared_min: F32::new(decl_min),
            declared_max: F32::new(decl_max),
        });
    }
    entries
}

fn dnbn_header_flags_for(header: &DnamJsonHeader) -> u16 {
    let mut flags = 0_u16;
    if header.io_config.inputs == 1 {
        flags |= DNBN_FLAG_SINGLE_INPUT;
    }
    if header.io_config.output_mode != "mono" {
        flags |= DNBN_FLAG_STEREO_OUT;
    }
    if header.io_config.capabilities.wet_polarity_inverted {
        flags |= DNBN_FLAG_WET_POLARITY_INV;
    }
    if header.io_config.leveling.auto_unity_enabled {
        flags |= DNBN_FLAG_AUTO_UNITY;
    }
    flags
}

fn encode_v4_dnam_bin_from_arenas(
    header: &DnamJsonHeader,
    a0: &Arena0LiteWire,
    a1: Option<&Arena1FullDeltaWire>,
    a2: Option<&Arena2ProDeltaWire>,
    a3: Option<&Arena3UltraDeltaWire>,
) -> Result<Vec<u8>, String> {
    let descriptors = header
        .compile_clamp_descriptors()
        .map_err(|e| format_tagged_dnam_error(&e))?;
    let wire_ctrls: Vec<_> = descriptors.iter().map(|d| d.to_wire()).collect();
    let tsyn = compile_tsyn_entries(header);
    encode_dnam_bin(&DnamBinBuildInput {
        reference_sample_rate_hz: header.sample_rate_train_hz,
        header_flags: dnbn_header_flags_for(header),
        ext_ring_pow2_frames: 0,
        ext_ring_lines: 0,
        ext_ring_format: 0,
        declared_max_delay_48k: 128,
        dc_blocker_pole_5hz: header.transport.dc_blocker_pole,
        tail_time_ms: header.io_config.tail_time_ms,
        ro_pole_48k: header.linear_readout.ro_pole_48k,
        switch_xfade_samples: header.transport.switch_xfade_samples,
        content_hash_prefix: [0; 8],
        controls: &wire_ctrls,
        cp1_overflow: &[],
        tsyn: &tsyn,
        cext: None,
        arena0: a0,
        arena1: a1,
        arena2: a2,
        arena3: a3,
    })
    .map_err(|e| validation_err(format!("failed to encode v4 .dnam-bin: {e:?}")))
}

pub fn build_reference_container_core(inputs: u8, output_mode: &str) -> Result<Vec<u8>, String> {
    use zerocopy::IntoBytes;

    if inputs != 1 && inputs != 2 {
        return Err(validation_err(format!(
            "inputs must be 1 or 2, got {inputs}"
        )));
    }
    if output_mode != "mono" && output_mode != "stereo" {
        return Err(validation_err(format!(
            "outputMode must be 'mono' or 'stereo', got '{output_mode}'"
        )));
    }
    let mut header = DnamJsonHeader::default_reference();
    header.io_config.inputs = inputs;
    header.io_config.output_mode = output_mode.to_string();
    populate_reference_controls_and_header(&mut header);

    let mut a0 = DnamBinBuildInput::default_arena0_lite();
    a0.crossbar.cell_desc.tier_flags = U16::new(0x000F);
    a0.linear_readout_lite.direct_s2_u_gain = [F32::new(1.0), F32::new(1.0)];
    a0.conv_kautz_lite[0].r_low[0] = F32::new(0.5);
    a0.conv_kautz_lite[0].theta[0] = F32::new(0.25);
    a0.control_bus_lite.cp1_dir.cp1_dir_count = U16::new(1);
    a0.control_bus_lite.cp1_dir.entries[0] = [0, 2, 0xFF];
    // 2 lanes -> 4 * (9 * 2 + 4) = 88 bytes (22 F32 words) inside Arena0ControlBusWire::gra_lite.
    let mut cp1_words = [F32::new(0.0); 22];
    cp1_words[0] = F32::new(0.25);
    a0.control_bus_lite.gra_lite[..cp1_words.as_bytes().len()]
        .copy_from_slice(cp1_words.as_bytes());

    let mut a1 = Arena1FullDeltaWire::new_zeroed();
    let mut a2 = Arena2ProDeltaWire::new_zeroed();
    let mut a3 = Arena3UltraDeltaWire::new_zeroed();
    const READOUT_WEIGHTS_PER_LANE: usize = 12;
    let unity_fp16 = U16::new(dnam_vm::math::f32_to_fp16(1.0));
    let full_ro_base = Tier::Full.channels() * READOUT_WEIGHTS_PER_LANE;
    a1.linear_readout_full.w_ro_and_mods_fp16[full_ro_base + 4] = unity_fp16;
    a1.linear_readout_full.w_ro_and_mods_fp16[full_ro_base + 5] = unity_fp16;
    let pro_ro_base = Tier::Pro.channels() * READOUT_WEIGHTS_PER_LANE;
    a2.linear_readout_pro.w_ro_and_mods_fp16[pro_ro_base + 4] = unity_fp16;
    a2.linear_readout_pro.w_ro_and_mods_fp16[pro_ro_base + 5] = unity_fp16;
    let ultra_ro_base = Tier::Ultra.channels() * READOUT_WEIGHTS_PER_LANE;
    a3.linear_readout_ultra.w_ro_and_mods_fp16[ultra_ro_base + 4] = unity_fp16;
    a3.linear_readout_ultra.w_ro_and_mods_fp16[ultra_ro_base + 5] = unity_fp16;
    let dbin = encode_v4_dnam_bin_from_arenas(&header, &a0, Some(&a1), Some(&a2), Some(&a3))?;
    build_dnam_container_from_dnam_bin(&mut header, &dbin).map_err(|e| format_tagged_dnam_error(&e))
}

fn try_build_hybrid_v4_container(
    header: &mut DnamJsonHeader,
    arena_bytes: &[u8],
    encrypted_arena_bytes: Option<&[u8]>,
) -> Result<Option<Vec<u8>>, String> {
    let max_tier: u8 = match arena_bytes.len() {
        ARENA0_LITE_BYTES => 0,
        ARENA1_FULL_CUMULATIVE_BYTES => 1,
        ARENA2_PRO_CUMULATIVE_BYTES => 2,
        ARENA3_ULTRA_CUMULATIVE_BYTES => 3,
        _ => return Ok(None),
    };
    let Ok((a0, _)) = Arena0LiteWire::ref_from_prefix(arena_bytes) else {
        return Ok(None);
    };
    let expected_tier_flags = (1_u16 << (max_tier + 1)) - 1;
    if (a0.crossbar.pipeline_flags.get() & PIPE_MAGIC_MASK) != PIPE_MAGIC_HI
        || a0.crossbar.cell_desc.tier_flags.get() != expected_tier_flags
    {
        return Ok(None);
    }
    let a1 = if max_tier >= 1 {
        Some(
            Arena1FullDeltaWire::ref_from_bytes(
                &arena_bytes[ARENA0_LITE_BYTES..ARENA1_FULL_CUMULATIVE_BYTES],
            )
            .map_err(|_| validation_err("invalid Arena1FullDeltaWire slice"))?,
        )
    } else {
        None
    };
    let a2 = if max_tier >= 2 {
        Some(
            Arena2ProDeltaWire::ref_from_bytes(
                &arena_bytes[ARENA1_FULL_CUMULATIVE_BYTES..ARENA2_PRO_CUMULATIVE_BYTES],
            )
            .map_err(|_| validation_err("invalid Arena2ProDeltaWire slice"))?,
        )
    } else {
        None
    };
    let a3 = if max_tier >= 3 {
        Some(
            Arena3UltraDeltaWire::ref_from_bytes(
                &arena_bytes[ARENA2_PRO_CUMULATIVE_BYTES..ARENA3_ULTRA_CUMULATIVE_BYTES],
            )
            .map_err(|_| validation_err("invalid Arena3UltraDeltaWire slice"))?,
        )
    } else {
        None
    };
    let dbin = encode_v4_dnam_bin_from_arenas(header, a0, a1, a2, a3)?;
    let container = if let Some(enc_arena) = encrypted_arena_bytes {
        let dbin_view = DnamBinView::parse(&dbin)
            .map_err(|e| validation_err(format!("failed to parse encoded v4 .dnam-bin: {e:?}")))?;
        let arena0_off = dbin_view.header.arena0_offset.get() as usize;
        let dbin_prefix = &dbin[..arena0_off];
        let plain_arena = &dbin[arena0_off..];
        build_dnam_container_with_dbin(header, plain_arena, enc_arena, dbin_prefix, true)
            .map_err(|e| format_tagged_dnam_error(&e))?
    } else {
        build_dnam_container_from_dnam_bin(header, &dbin)
            .map_err(|e| format_tagged_dnam_error(&e))?
    };
    Ok(Some(container))
}

pub fn build_dnam_container_core(
    header_json: &str,
    arena_bytes: &[u8],
    encrypted_arena_bytes: Option<&[u8]>,
    _has_signatures_flag: bool,
) -> Result<Vec<u8>, String> {
    let mut header: DnamJsonHeader =
        DnamJsonHeader::from_json_str(header_json).map_err(|e| validation_err(e.to_string()))?;
    header
        .validate()
        .map_err(|e| format_tagged_dnam_error(&e))?;

    if let Some(hybrid) =
        try_build_hybrid_v4_container(&mut header, arena_bytes, encrypted_arena_bytes)?
    {
        return Ok(hybrid);
    }

    let is_encrypted = encrypted_arena_bytes.is_some();
    let stored_arena = encrypted_arena_bytes.unwrap_or(arena_bytes);
    let crc_src = if is_encrypted {
        arena_bytes
    } else {
        stored_arena
    };
    build_dnam_container(&mut header, crc_src, stored_arena, is_encrypted)
        .map_err(|e| format_tagged_dnam_error(&e))
}

pub fn update_header_in_place_core(
    container_bytes: &[u8],
    new_header_json: &str,
) -> Result<Vec<u8>, String> {
    let mut new_header: DnamJsonHeader = DnamJsonHeader::from_json_str(new_header_json)
        .map_err(|e| validation_err(e.to_string()))?;
    let mut buf = container_bytes.to_vec();
    match update_header_in_place(&mut buf, &new_header) {
        Ok(()) => Ok(buf),
        Err(in_place_err) => {
            if container_bytes.starts_with(b"DNSL") {
                return Err(format_tagged_dnam_error(&in_place_err));
            }
            let Ok(layout) = validate_v4_open_dnam_layout(container_bytes) else {
                return Err(format_tagged_dnam_error(&in_place_err));
            };
            let auth_slice =
                &container_bytes[layout.auth_extent.0..layout.auth_extent.0 + layout.auth_extent.1];
            if layout.protection_profile != 0
                || layout.auth_kind != 0
                || auth_slice.starts_with(b"DAU1")
            {
                return Err(format_tagged_dnam_error(&in_place_err));
            }
            let crypto = RustCryptoProvider::new();
            let existing_view = DnamContainerView::from_bytes(container_bytes, &crypto)
                .map_err(|e| format_tagged_dnam_error(&e))?;
            if existing_view.header.metadata.signatures.is_some() {
                return Err(format_tagged_dnam_error(&in_place_err));
            }
            if let Ok(dbin_slice) = extract_dnam_bin(container_bytes) {
                return build_dnam_container_from_dnam_bin(&mut new_header, dbin_slice)
                    .map_err(|e| format_tagged_dnam_error(&e));
            }
            let arena = existing_view.arena_storage.as_bytes();
            build_dnam_container_with_cp1(
                &mut new_header,
                arena,
                arena,
                false,
                &existing_view.cp1_contributors,
            )
            .map_err(|e| format_tagged_dnam_error(&e))
        }
    }
}

pub fn strip_container_to_tier_core(
    container_bytes: &[u8],
    max_tier: u8,
) -> Result<Vec<u8>, String> {
    if max_tier > 3 {
        return Err(validation_err(format!("Invalid maxTier: {max_tier}")));
    }
    strip_container_to_tier(container_bytes, Tier::from_u8(max_tier))
        .map_err(|e| format_tagged_dnam_error(&e))
}

pub fn parse_schema_version_core(version_str: &str) -> Result<[u32; 4], String> {
    let v = SchemaVersion::parse(version_str).map_err(|e| format_tagged_dnam_error(&e))?;
    Ok([
        u32::from(v.major),
        u32::from(v.minor),
        u32::from(v.patch),
        u32::from(v.is_supported()),
    ])
}

#[inline]
pub fn crc32c_compute_core(data: &[u8]) -> u32 {
    crc32c_compute(data)
}

pub fn canonicalize_jcs_core(
    json_str: &str,
    strip_mutable: bool,
    reject_floats: bool,
) -> Result<String, String> {
    let val: serde_json::Value =
        serde_json::from_str(json_str).map_err(|e| validation_err(e.to_string()))?;
    let projected = if strip_mutable {
        project_immutable_header_value(&val).map_err(|e| format_tagged_dnam_error(&e))?
    } else {
        val
    };
    serialize_jcs_value(&projected, reject_floats).map_err(|e| format_tagged_dnam_error(&e))
}

/// Validates and normalizes a snake_case `DnamJsonHeader` JSON string using
/// Rust `serde` and `.validate()`, rejecting unknown fields and returning canonical wire JSON.
pub fn validate_and_normalize_header_core(header_json: &str) -> Result<String, String> {
    DnamJsonHeader::validate_and_normalize_json_str(header_json)
        .map_err(|e| format_tagged_dnam_error(&e))
}

pub fn build_dmu1_frame_core(
    mutable_json_bytes: &[u8],
    capacity: usize,
) -> Result<Vec<u8>, String> {
    build_dmu1_mutable_frame(mutable_json_bytes, capacity).map_err(|e| format_tagged_dnam_error(&e))
}

pub fn parse_dmu1_frame_core(frame_bytes: &[u8]) -> Result<String, String> {
    let val =
        parse_and_validate_dmu1_frame(frame_bytes).map_err(|e| format_tagged_dnam_error(&e))?;
    serde_json::to_string(&val).map_err(|e| validation_err(e.to_string()))
}

pub fn validate_v4_open_dnam_layout_core(container_bytes: &[u8]) -> Result<String, String> {
    let layout =
        validate_v4_open_dnam_layout(container_bytes).map_err(|e| format_tagged_dnam_error(&e))?;
    let val = serde_json::json!({
        "protectionProfile": layout.protection_profile,
        "authKind": layout.auth_kind,
        "maximumTier": layout.maximum_tier,
        "retainedTier": layout.retained_tier,
        "sampleRateTrainHz": layout.sample_rate_train_hz,
        "headerExtent": [layout.header_extent.0, layout.header_extent.1],
        "sharedExtent": [layout.shared_extent.0, layout.shared_extent.1],
        "authExtent": [layout.auth_extent.0, layout.auth_extent.1],
        "dbinExtent": [layout.dbin_extent.0, layout.dbin_extent.1],
        "tierStart": layout.tier_start,
        "tierEnds": layout.tier_ends,
        "mutableExtent": [layout.mutable_extent.0, layout.mutable_extent.1],
    });
    serde_json::to_string(&val).map_err(|e| validation_err(e.to_string()))
}

pub fn strip_v4_open_dnam_container_core(
    container_bytes: &[u8],
    target_tier: u8,
) -> Result<Vec<u8>, String> {
    strip_v4_open_dnam_container(container_bytes, target_tier)
        .map_err(|e| format_tagged_dnam_error(&e))
}

// ============================================================================
// uplo='U' Gram Matrix Packing (`ref[container.proj.stat-uplo-u]`)
// ============================================================================

#[cfg(not(feature = "worker-trainer"))]
#[inline]
const fn uplo_u_packed_len(n_dim: usize) -> usize {
    n_dim.saturating_mul(n_dim.saturating_add(1)) / 2
}

#[cfg(not(feature = "worker-trainer"))]
fn pack_uplo_u_f64(dense_flat: &[f64], n_dim: usize, out_packed: &mut [f64]) {
    let mut k = 0_usize;
    for j in 0..n_dim {
        for i in 0..=j {
            out_packed[k] = 0.5 * (dense_flat[i * n_dim + j] + dense_flat[j * n_dim + i]);
            k += 1;
        }
    }
}

#[cfg(not(feature = "worker-trainer"))]
fn unpack_uplo_u_f64(packed_u: &[f64], n_tier: usize, out_dense: &mut [f64]) {
    let mut k = 0_usize;
    for j in 0..n_tier {
        for i in 0..=j {
            let v = packed_u[k];
            out_dense[i * n_tier + j] = v;
            out_dense[j * n_tier + i] = v;
            k += 1;
        }
    }
}

#[inline]
pub fn uplo_u_packed_len_core(n_dim: usize) -> usize {
    uplo_u_packed_len(n_dim)
}

pub fn pack_uplo_u_f64_into_core(
    dense_flat: &[f64],
    n_dim: usize,
    out_packed: &mut [f64],
) -> Result<(), String> {
    let expected = n_dim * n_dim;
    if dense_flat.len() != expected {
        return Err(validation_err(format!(
            "Expected {expected} elements for {n_dim}x{n_dim} matrix, got {}",
            dense_flat.len()
        )));
    }
    let packed_len = uplo_u_packed_len(n_dim);
    if out_packed.len() < packed_len {
        return Err(validation_err(format!(
            "Expected outPacked length >= {packed_len}, got {}",
            out_packed.len()
        )));
    }
    pack_uplo_u_f64(dense_flat, n_dim, &mut out_packed[..packed_len]);
    Ok(())
}

pub fn unpack_uplo_u_f64_into_core(
    packed_u: &[f64],
    n_tier: usize,
    out_dense: &mut [f64],
) -> Result<(), String> {
    let req_len = uplo_u_packed_len(n_tier);
    if packed_u.len() < req_len {
        return Err(validation_err(format!(
            "Packed buffer too short for nTier={n_tier}: need {req_len}, got {}",
            packed_u.len()
        )));
    }
    let expected_dense = n_tier * n_tier;
    if out_dense.len() < expected_dense {
        return Err(validation_err(format!(
            "Expected outDense length >= {expected_dense}, got {}",
            out_dense.len()
        )));
    }
    unpack_uplo_u_f64(packed_u, n_tier, &mut out_dense[..expected_dense]);
    Ok(())
}
