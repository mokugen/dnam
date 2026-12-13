//! Canonical `v5.0` `.dnam-seal` (`b"DNSL"` + `DNPL` + `DAI2` + `DSA2` + `DME1`) suite-agile PQC
//! HPKE & `ChaCha20-Poly1305` AEAD sealing and unsealing (`#![forbid(unsafe_code)]`,
//! `ref[sec.drm.hpke-record-encryption]`, `ref[sec.drm.dnsl-public-framing]`,
//! `ref[sec.drm.protected-inner-framing]`, `ref[sec.drm.dme1-mutable-suffix]`).

#[cfg(feature = "crypto")]
pub mod seal_encode;
pub mod seal_unseal;
pub(crate) mod unsealed_dnam;

#[cfg(feature = "crypto")]
pub use seal_encode::seal_dnam_container;
pub use seal_unseal::{
    parse_and_decrypt_dme1_frame, unseal_dnam_container, unseal_dnsl_up_to_tier,
};

use alloc::vec::Vec;
use core::mem::{align_of, offset_of, size_of};

use zerocopy::byteorder::little_endian::U16;
use zerocopy::{FromBytes, Immutable, IntoBytes, KnownLayout, Unaligned};

use crate::container::{DnamDirectoryWire, DnamPreambleWire, validate_mutable_json_schema};
use crate::provenance::pqc::{COMPOSITE_SIG_BYTES, COMPOSITE_SIG_PUBKEY_BYTES};
use crate::provenance::security::Dai2Envelope;
use crate::schema::{DnamError, DnamJsonHeader};
use crate::types::Tier;

pub(crate) const DSA2_MAGIC: [u8; 4] = *b"DSA2";
pub(crate) const MAX_SEAL_RECIPIENTS: usize = 16;

/// Public suite-agile `DSA2` outer manifest fixed 12-byte header (`ref[sec.drm.dnsl-public-framing]`,
/// `ref[sec.sig.suite-agile-pqc]`, `ref[sdk.rust.zerocopy-wire-structs]`).
#[repr(C)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, FromBytes, IntoBytes, KnownLayout, Immutable, Unaligned,
)]
pub struct Dsa2ManifestHeaderWire {
    /// Envelope magic (`b"DSA2"`).
    pub magic: [u8; 4],
    /// Outer signer signature suite identifier (`SUITE_SIG_MLDSA87_ECDSA_P384_SHA384 = 0x0002`).
    pub sig_suite_id: U16,
    /// Original maximum tier index (`0..=3`).
    pub original_maximum_tier: u8,
    /// Zero reserved byte.
    pub reserved: u8,
    /// Outer signer public key byte length (`2,689` for suite `0x0002`).
    pub pubkey_len: U16,
    /// Outer signer signature byte length (`4,723` for suite `0x0002`).
    pub sig_len: U16,
}

const _: () = assert!(size_of::<Dsa2ManifestHeaderWire>() == 12);
const _: () = assert!(align_of::<Dsa2ManifestHeaderWire>() == 1);
const _: () = assert!(offset_of!(Dsa2ManifestHeaderWire, sig_suite_id) == 4);
const _: () = assert!(offset_of!(Dsa2ManifestHeaderWire, original_maximum_tier) == 6);
const _: () = assert!(offset_of!(Dsa2ManifestHeaderWire, reserved) == 7);
const _: () = assert!(offset_of!(Dsa2ManifestHeaderWire, pubkey_len) == 8);
const _: () = assert!(offset_of!(Dsa2ManifestHeaderWire, sig_len) == 10);

impl Dsa2ManifestHeaderWire {
    /// Exact serialized byte length of a `SUITE_SIG_MLDSA87_ECDSA_P384_SHA384` `DSA2` outer
    /// manifest carrying `m_tiers` cumulative ciphertext prefix digests.
    pub const fn wire_byte_len(m_tiers: usize) -> usize {
        size_of::<Self>() + COMPOSITE_SIG_PUBKEY_BYTES + (1 + 33 * m_tiers) + COMPOSITE_SIG_BYTES
    }
}

/// Decrypted and cryptographically verified payload extracted from a `v5.0` `.dnam-seal` (`b"DNSL"`).
#[derive(Debug)]
pub struct UnsealedDnslInner {
    pub maximum_tier: u8,
    pub retained_tier: Tier,
    pub logical_dnam_preamble: DnamPreambleWire,
    pub logical_dnam_dir: DnamDirectoryWire,
    pub header_json_bytes: Vec<u8>,
    pub shared_bytes: Vec<u8>,
    pub dbin_prefix: Vec<u8>,
    pub auth_bytes: Vec<u8>,
    pub arena_bytes: Vec<u8>,
    pub tier_ends: [usize; 4],
    pub mutable_json: Option<serde_json::Value>,
    pub dai2: Dai2Envelope,
}

#[inline]
pub(crate) const fn align64_usize(len: usize) -> usize {
    (len + 63) & !63
}

pub(crate) fn pad_to_64(buf: &mut Vec<u8>) {
    let target = align64_usize(buf.len());
    buf.resize(target, 0);
}

pub(crate) fn extract_section_slice(buf: &[u8], offset: u64, len: u64) -> Result<&[u8], DnamError> {
    let off = usize::try_from(offset)
        .map_err(|_| DnamError::CryptoVerificationFailed("DNSL offset overflow"))?;
    let l = usize::try_from(len)
        .map_err(|_| DnamError::CryptoVerificationFailed("DNSL length overflow"))?;
    let end = off
        .checked_add(l)
        .ok_or(DnamError::CryptoVerificationFailed("DNSL range overflow"))?;
    buf.get(off..end).ok_or(DnamError::BufferTooSmall {
        expected: end,
        actual: buf.len(),
    })
}

pub(crate) fn extract_mutable_json_bytes(header: &DnamJsonHeader) -> Result<Vec<u8>, DnamError> {
    let mut dmu_obj = serde_json::Map::new();
    if !header.presets.is_empty() {
        dmu_obj.insert(
            "presets".into(),
            serde_json::to_value(&header.presets)
                .map_err(|e| DnamError::InvalidJsonHeader(alloc::format!("{e}")))?,
        );
    }
    if !header.user_metadata.is_empty() {
        dmu_obj.insert(
            "user_metadata".into(),
            serde_json::to_value(&header.user_metadata)
                .map_err(|e| DnamError::InvalidJsonHeader(alloc::format!("{e}")))?,
        );
    }
    let mut ctrl_um = serde_json::Map::new();
    for ctrl in &header.controls_schema {
        if !ctrl.user_metadata.is_empty() {
            ctrl_um.insert(
                ctrl.id.clone(),
                serde_json::to_value(&ctrl.user_metadata)
                    .map_err(|e| DnamError::InvalidJsonHeader(alloc::format!("{e}")))?,
            );
        }
    }
    if !ctrl_um.is_empty() {
        dmu_obj.insert(
            "control_user_metadata".into(),
            serde_json::Value::Object(ctrl_um),
        );
    }
    if !header.stem_user_metadata.is_empty() {
        dmu_obj.insert(
            "stem_user_metadata".into(),
            serde_json::to_value(&header.stem_user_metadata)
                .map_err(|e| DnamError::InvalidJsonHeader(alloc::format!("{e}")))?,
        );
    }
    let doc = serde_json::Value::Object(dmu_obj);
    validate_mutable_json_schema(&doc)?;
    serde_json::to_vec(&doc).map_err(|e| DnamError::InvalidJsonHeader(alloc::format!("{e}")))
}

pub(crate) fn merge_mutable_fields(
    header: &mut DnamJsonHeader,
    dmu_val: &serde_json::Value,
) -> Result<(), DnamError> {
    validate_mutable_json_schema(dmu_val)?;
    if let Some(presets_val) = dmu_val.get("presets") {
        header.presets = serde_json::from_value(presets_val.clone())
            .map_err(|e| DnamError::SchemaValidationError(alloc::format!("{e}")))?;
    }
    if let Some(um_val) = dmu_val.get("user_metadata") {
        header.user_metadata = serde_json::from_value(um_val.clone())
            .map_err(|e| DnamError::SchemaValidationError(alloc::format!("{e}")))?;
    }
    if let Some(ctrl_um_obj) = dmu_val
        .get("control_user_metadata")
        .and_then(|v| v.as_object())
    {
        for ctrl in &mut header.controls_schema {
            if let Some(entry_val) = ctrl_um_obj.get(&ctrl.id) {
                ctrl.user_metadata = serde_json::from_value(entry_val.clone())
                    .map_err(|e| DnamError::SchemaValidationError(alloc::format!("{e}")))?;
            }
        }
    }
    if let Some(stem_um_val) = dmu_val.get("stem_user_metadata") {
        header.stem_user_metadata = serde_json::from_value(stem_um_val.clone())
            .map_err(|e| DnamError::SchemaValidationError(alloc::format!("{e}")))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schema::{ControlKind, ControlSchemaDef, PresetDef};
    use alloc::collections::BTreeMap;
    use alloc::string::String;

    fn dummy_control(id: &str) -> ControlSchemaDef {
        ControlSchemaDef {
            id: String::from(id),
            name: String::from(id),
            kind: ControlKind::Range,
            unit: None,
            lobatto_degree: None,
            anchor_nodes_norm: None,
            declared_range: None,
            safe_clamped_range: None,
            default: serde_json::json!(0.5),
            conditional_bounds: Vec::new(),
            represented_switch_options: None,
            declared_options: None,
            active_options: None,
            clamp_warning: None,
            calibration: None,
            ui_hints: Default::default(),
            user_metadata: BTreeMap::new(),
        }
    }

    #[test]
    fn test_dnsl_helpers_and_mutable_json_roundtrip() {
        let mut buf = alloc::vec![1u8; 5];
        pad_to_64(&mut buf);
        assert_eq!(buf.len(), align64_usize(5));
        assert_eq!(extract_section_slice(&buf, 4, 8).unwrap().len(), 8);
        assert!(extract_section_slice(&buf, u64::MAX, 1).is_err());
        assert!(extract_section_slice(&buf, 60, 16).is_err());

        let mut src = DnamJsonHeader::default_reference();
        let mut p_ctrls = BTreeMap::new();
        p_ctrls.insert(String::from("drive"), serde_json::json!(0.7));
        src.presets.push(PresetDef {
            id: String::from("p1"),
            name: String::from("P1"),
            description: None,
            controls: p_ctrls,
            user_metadata: BTreeMap::new(),
        });
        src.user_metadata
            .insert(String::from("tag"), serde_json::json!("clean"));
        let mut c0 = dummy_control("drive");
        c0.user_metadata
            .insert(String::from("color"), serde_json::json!("red"));
        let c1 = dummy_control("tone");
        src.controls_schema = alloc::vec![c0, c1];
        src.stem_user_metadata
            .insert(String::from("s0"), serde_json::json!({"mute": false}));

        let raw = extract_mutable_json_bytes(&src).unwrap();
        let val: serde_json::Value = serde_json::from_slice(&raw).unwrap();

        let mut dst = DnamJsonHeader::default_reference();
        dst.controls_schema = alloc::vec![dummy_control("drive"), dummy_control("tone")];
        merge_mutable_fields(&mut dst, &val).unwrap();
        assert_eq!(dst.presets.len(), 1);
        assert_eq!(
            dst.user_metadata.get("tag"),
            Some(&serde_json::json!("clean"))
        );
        assert_eq!(
            dst.controls_schema[0].user_metadata.get("color"),
            Some(&serde_json::json!("red"))
        );
        assert!(dst.controls_schema[1].user_metadata.is_empty());
        assert!(dst.stem_user_metadata.contains_key("s0"));
        assert!(merge_mutable_fields(&mut dst, &serde_json::json!({"bad": 1})).is_err());
    }
}
