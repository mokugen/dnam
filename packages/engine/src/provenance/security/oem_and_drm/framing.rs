//! Suite-Agile Hybrid `ML-KEM-1024 + P-384` HPKE + `ChaCha20-Poly1305` Record Framing & Binding
//! Helpers (`ADR-0031`).
//!
//! Canonical Reference: `docs/specs/security/provenance_and_enclave_drm.md`
//! (`ref[sec.drm.hpke-record-encryption]`, `ref[sec.drm.dnsl-public-framing]`,
//! `ref[sec.drm.protected-inner-framing]`, `ref[sec.drm.protection-profiles]`).

use alloc::vec::Vec;

use zerocopy::byteorder::little_endian::{U16, U32, U64};
use zerocopy::{FromBytes, IntoBytes};

use crate::container::{align64_u64, encode_domain_field};
use crate::provenance::pqc::{
    HPKE_WRAPPED_CEK_BYTES, SUITE_HPKE_MLKEM1024_P384_SHAKE256_CHACHA20POLY1305,
    validate_kem_suite_lengths,
};
use crate::provenance::sha256::sha256_digest;
use crate::schema::{DnamError, SchemaOptionExt, reject_if};

use super::MAX_RECORD_CIPHERTEXT_BYTES;
use super::wire::{HPKE_SLOT_WIRE_BYTES, HpkeSlotHeaderWire, RecordDirEntryWire};

/// Suite-agile HPKE recipient slot (`kem_suite_id`, `enc[1665]`, `wrapped_cek_and_tag[48]`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HpkeSlotEntry {
    pub kem_suite_id: u16,
    pub enc: Vec<u8>,
    pub wrapped_cek_and_tag: [u8; HPKE_WRAPPED_CEK_BYTES],
}

/// Encodes `R = u32le(N) || recipient_key_sha256[0..N]` enforcing strictly increasing lexicographical
/// order (`ref[sec.drm.hpke-record-encryption]`).
pub fn encode_recipient_key_ids(key_digests: &[[u8; 32]]) -> Result<Vec<u8>, DnamError> {
    reject_if(key_digests.is_empty(), "invalid recipient vector")?;
    for pair in key_digests.windows(2) {
        reject_if(pair[0] >= pair[1], "invalid recipient vector")?;
    }
    let mut out = Vec::with_capacity(4 + 32 * key_digests.len());
    out.extend_from_slice(U32::new(key_digests.len() as u32).as_bytes());
    out.extend_from_slice(key_digests.as_bytes());
    Ok(out)
}

/// Parses and validates `R = u32le(N) || recipient_key_sha256[0..N]` (`ref[sec.drm.hpke-record-encryption]`).
pub fn parse_recipient_key_ids(
    data: &[u8],
    max_recipients: usize,
) -> Result<Vec<[u8; 32]>, DnamError> {
    let (count_wire, rest) = U32::read_from_prefix(data)
        .map_err(|_| DnamError::SchemaValidationError("invalid recipient vector".into()))?;
    let count = count_wire.get() as usize;
    reject_if(
        count == 0 || count > max_recipients || rest.len() != 32 * count,
        "invalid recipient vector",
    )?;
    let out = <[[u8; 32]]>::ref_from_bytes(rest)
        .map_err(|_| DnamError::SchemaValidationError("invalid recipient vector".into()))?
        .to_vec();
    encode_recipient_key_ids(&out)?;
    Ok(out)
}

/// Encodes `S = u32le(N) || (HpkeSlotHeaderWire || enc[1665] || ct_and_tag[48])[0..N]`
/// (`4 + 1,721 * N` bytes, `ref[sec.drm.hpke-record-encryption]`).
pub fn encode_hpke_slot_vector(slots: &[HpkeSlotEntry]) -> Result<Vec<u8>, DnamError> {
    reject_if(slots.is_empty(), "invalid slot vector")?;
    let mut out = Vec::with_capacity(4 + HPKE_SLOT_WIRE_BYTES * slots.len());
    out.extend_from_slice(U32::new(slots.len() as u32).as_bytes());
    for slot in slots {
        validate_kem_suite_lengths(
            slot.kem_suite_id,
            slot.enc.len(),
            slot.wrapped_cek_and_tag.len(),
        )?;
        let hdr = HpkeSlotHeaderWire {
            kem_suite_id: U16::new(slot.kem_suite_id),
            enc_len: U16::new(slot.enc.len() as u16),
            wrapped_len: U16::new(slot.wrapped_cek_and_tag.len() as u16),
            reserved: U16::new(0),
        };
        out.extend_from_slice(hdr.as_bytes());
        out.extend_from_slice(&slot.enc);
        out.extend_from_slice(&slot.wrapped_cek_and_tag);
    }
    Ok(out)
}

/// Parses and validates `S = u32le(N) || (HpkeSlotHeaderWire || enc[1665] || ct_and_tag[48])[0..N]`
/// (`ref[sec.drm.hpke-record-encryption]`).
pub fn parse_hpke_slot_vector(
    data: &[u8],
    expected_count: usize,
    max_recipients: usize,
) -> Result<Vec<HpkeSlotEntry>, DnamError> {
    let (count_wire, mut cursor) = U32::read_from_prefix(data)
        .map_err(|_| DnamError::SchemaValidationError("invalid slot vector".into()))?;
    let count = count_wire.get() as usize;
    reject_if(
        count == 0 || count > max_recipients || count != expected_count,
        "invalid slot vector",
    )?;
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let (hdr, rest) = HpkeSlotHeaderWire::read_from_prefix(cursor)
            .map_err(|_| DnamError::SchemaValidationError("truncated HPKE slot header".into()))?;
        let kem_suite_id = hdr.kem_suite_id.get();
        let enc_len = hdr.enc_len.get() as usize;
        let wrapped_len = hdr.wrapped_len.get() as usize;
        reject_if(hdr.reserved.get() != 0, "non-zero HPKE slot reserved field")?;
        validate_kem_suite_lengths(kem_suite_id, enc_len, wrapped_len)?;
        let body_len = enc_len + wrapped_len;
        reject_if(rest.len() < body_len, "truncated HPKE slot body")?;
        let enc = rest[..enc_len].to_vec();
        let mut wrapped_cek_and_tag = [0u8; HPKE_WRAPPED_CEK_BYTES];
        wrapped_cek_and_tag.copy_from_slice(&rest[enc_len..body_len]);
        out.push(HpkeSlotEntry {
            kem_suite_id,
            enc,
            wrapped_cek_and_tag,
        });
        cursor = &rest[body_len..];
    }
    reject_if(!cursor.is_empty(), "trailing bytes in HPKE slot vector")?;
    Ok(out)
}

/// Encodes `D = u32le(C) || (u64le(offset) || u64le(ciphertext_length))[0..C]` (`C = max_tier + 2`,
/// `ref[sec.drm.hpke-record-encryption]`).
pub fn encode_record_directory(
    maximum_tier: u8,
    records: &[(u64, u64)],
) -> Result<Vec<u8>, DnamError> {
    reject_if(
        maximum_tier > 3 || records.len() != (maximum_tier as usize + 2),
        "invalid record directory",
    )?;
    let mut prev_end = 0u64;
    for (idx, &(offset, length)) in records.iter().enumerate() {
        reject_if(
            !offset.is_multiple_of(64) || !(16..=MAX_RECORD_CIPHERTEXT_BYTES).contains(&length),
            "invalid record directory",
        )?;
        let padded = align64_u64(length).or_schema_err("invalid record directory")?;
        let end = offset
            .checked_add(padded)
            .or_schema_err("invalid record directory")?;
        reject_if(idx == 1 && offset < prev_end, "invalid record directory")?;
        reject_if(idx > 1 && offset != prev_end, "invalid record directory")?;
        prev_end = end;
    }
    let mut out = Vec::with_capacity(4 + 16 * records.len());
    out.extend_from_slice(U32::new(records.len() as u32).as_bytes());
    for &(off, len) in records {
        let entry = RecordDirEntryWire {
            offset: U64::new(off),
            ciphertext_length: U64::new(len),
        };
        out.extend_from_slice(entry.as_bytes());
    }
    Ok(out)
}

/// Parses and validates `D = u32le(C) || (u64le(offset) || u64le(ciphertext_length))[0..C]`
/// (`ref[sec.drm.hpke-record-encryption]`).
pub fn parse_record_directory(data: &[u8], maximum_tier: u8) -> Result<Vec<(u64, u64)>, DnamError> {
    reject_if(maximum_tier > 3, "invalid record directory")?;
    let (count_wire, rest) = U32::read_from_prefix(data)
        .map_err(|_| DnamError::SchemaValidationError("invalid record directory".into()))?;
    let count = count_wire.get() as usize;
    reject_if(
        count != (maximum_tier as usize + 2) || rest.len() != 16 * count,
        "invalid record directory",
    )?;
    let entries = <[RecordDirEntryWire]>::ref_from_bytes(rest)
        .map_err(|_| DnamError::SchemaValidationError("invalid record directory".into()))?;
    let out: Vec<(u64, u64)> = entries
        .iter()
        .map(|e| (e.offset.get(), e.ciphertext_length.get()))
        .collect();
    encode_record_directory(maximum_tier, &out)?;
    Ok(out)
}

/// Builds the suite-agile `"DNAM-PRE-WRAP-PLAN-V2"` pre-wrap plan `P`
/// (`ref[sec.drm.hpke-record-encryption]`, `ref[sec.sig.suite-agile-pqc]`).
pub fn build_prewrap_plan_v2(
    issuance_id: &[u8; 16],
    layer: u8,
    profile: u8,
    maximum_tier: u8,
    structural_metadata_sha256: &[u8; 32],
    recipients: &[[u8; 32]],
    records: &[(u64, u64)],
) -> Result<Vec<u8>, DnamError> {
    reject_if(
        layer > 1 || !matches!(profile, 1 | 2) || (profile == 1 && layer != 0) || maximum_tier > 3,
        "invalid pre-wrap plan",
    )?;
    let rec_vec = encode_recipient_key_ids(recipients)?;
    let dir_vec = encode_record_directory(maximum_tier, records)?;
    let mut out = Vec::new();
    out.extend_from_slice(&encode_domain_field("domain", b"DNAM-PRE-WRAP-PLAN-V2"));
    out.extend_from_slice(&encode_domain_field("issuance_id", issuance_id));
    out.extend_from_slice(&encode_domain_field("layer", &[layer]));
    out.extend_from_slice(&encode_domain_field("protection_profile", &[profile]));
    out.extend_from_slice(&encode_domain_field("issued_max_tier", &[maximum_tier]));
    out.extend_from_slice(&encode_domain_field(
        "structural_metadata_sha256",
        structural_metadata_sha256,
    ));
    out.extend_from_slice(&encode_domain_field(
        "mutable_offset",
        U64::new(0).as_bytes(),
    ));
    out.extend_from_slice(&encode_domain_field(
        "mutable_capacity",
        U64::new(0).as_bytes(),
    ));
    out.extend_from_slice(&encode_domain_field(
        "hpke_suite_id",
        U16::new(SUITE_HPKE_MLKEM1024_P384_SHAKE256_CHACHA20POLY1305).as_bytes(),
    ));
    out.extend_from_slice(&encode_domain_field("recipient_key_ids", &rec_vec));
    out.extend_from_slice(&encode_domain_field("record_descriptors", &dir_vec));
    Ok(out)
}

/// Computes `wrap_plan_sha256 = SHA256(F("domain", "DNAM-WRAP-PLAN-V2") || F("plan", plan))`
/// (`ref[sec.drm.hpke-record-encryption]`).
pub fn compute_wrap_plan_sha256(plan: &[u8]) -> [u8; 32] {
    let mut msg = Vec::new();
    msg.extend_from_slice(&encode_domain_field("domain", b"DNAM-WRAP-PLAN-V2"));
    msg.extend_from_slice(&encode_domain_field("plan", plan));
    sha256_digest(&msg)
}

/// Computes `record_context_sha256 = SHA256(F("domain", "DNAM-RECORD-CONTEXT-V2") || F("wrap_plan_sha256", ...) || F("slots", S))`
/// (`ref[sec.drm.hpke-record-encryption]`).
pub fn compute_record_context_sha256(wrap_plan_sha256: &[u8; 32], slots_vec: &[u8]) -> [u8; 32] {
    let mut msg = Vec::new();
    msg.extend_from_slice(&encode_domain_field("domain", b"DNAM-RECORD-CONTEXT-V2"));
    msg.extend_from_slice(&encode_domain_field("wrap_plan_sha256", wrap_plan_sha256));
    msg.extend_from_slice(&encode_domain_field("slots", slots_vec));
    sha256_digest(&msg)
}

/// Builds the HPKE Slot `i` Info or AAD binding (`domain` = `b"DNAM-HPKE-INFO-V2"` or `b"DNAM-HPKE-AAD-V2"`,
/// `ref[sec.drm.hpke-record-encryption]`).
pub fn build_hpke_slot_binding_v2(
    domain: &[u8],
    wrap_plan_sha256: &[u8; 32],
    slot_index: u32,
    recipient_key_sha256: &[u8; 32],
) -> Result<Vec<u8>, DnamError> {
    reject_if(
        domain != b"DNAM-HPKE-INFO-V2" && domain != b"DNAM-HPKE-AAD-V2",
        "invalid HPKE binding domain",
    )?;
    let mut out = Vec::new();
    out.extend_from_slice(&encode_domain_field("domain", domain));
    out.extend_from_slice(&encode_domain_field("wrap_plan_sha256", wrap_plan_sha256));
    out.extend_from_slice(&encode_domain_field(
        "slot_index",
        U32::new(slot_index).as_bytes(),
    ));
    out.extend_from_slice(&encode_domain_field(
        "recipient_key_sha256",
        recipient_key_sha256,
    ));
    Ok(out)
}

/// Builds the 12-byte little-endian record nonce `u64le(0) || u32le(record_index)` (`record_index <= 4`,
/// `ref[sec.drm.hpke-record-encryption]`).
pub fn build_record_nonce_v1(record_index: u32) -> Result<[u8; 12], DnamError> {
    reject_if(record_index > 4, "unsupported record index")?;
    let mut nonce = [0u8; 12];
    nonce[8..12].copy_from_slice(U32::new(record_index).as_bytes());
    Ok(nonce)
}

/// Builds the `"DNAM-RECORD-AAD-V1"` ChaCha20-Poly1305 AAD for record `record_index` (`0..=4`,
/// `ref[sec.drm.hpke-record-encryption]`).
pub fn build_record_aad_v1(
    record_context_sha256: &[u8; 32],
    record_index: u32,
    ciphertext_length: u64,
) -> Result<Vec<u8>, DnamError> {
    reject_if(
        record_index > 4 || !(16..=MAX_RECORD_CIPHERTEXT_BYTES).contains(&ciphertext_length),
        "invalid record AAD arguments",
    )?;
    let kind = u8::from(record_index != 0);
    let tier = if record_index == 0 {
        u8::MAX
    } else {
        (record_index - 1) as u8
    };
    let mut out = Vec::new();
    out.extend_from_slice(&encode_domain_field("domain", b"DNAM-RECORD-AAD-V1"));
    out.extend_from_slice(&encode_domain_field(
        "record_context_sha256",
        record_context_sha256,
    ));
    out.extend_from_slice(&encode_domain_field(
        "record_index",
        U32::new(record_index).as_bytes(),
    ));
    out.extend_from_slice(&encode_domain_field("record_kind", &[kind]));
    out.extend_from_slice(&encode_domain_field("tier", &[tier]));
    out.extend_from_slice(&encode_domain_field(
        "ciphertext_length",
        U64::new(ciphertext_length).as_bytes(),
    ));
    Ok(out)
}

#[cfg(test)]
mod spec_tests {
    use crate::container::build_dmu1_mutable_frame;
    use crate::provenance::pqc::{
        COMPOSITE_SIG_PUBKEY_BYTES, HYBRID_KEM_ENC_BYTES, HYBRID_KEM_PUBKEY_BYTES,
        SUITE_HPKE_MLKEM1024_P384_SHAKE256_CHACHA20POLY1305, SUITE_SIG_MLDSA87_ECDSA_P384_SHA384,
    };
    use crate::provenance::{
        HpkeSlotEntry, build_dme1_header, build_hpke_slot_binding_v2, build_mutable_content_aad_v2,
        build_mutable_hpke_binding_v2, build_outer_manifest_v2, build_prewrap_plan_v2,
        build_record_aad_v1, build_record_nonce_v1, compute_ciphertext_prefixes_v1,
        compute_encrypted_structural_metadata_sha256, compute_logical_metadata_sha256,
        compute_mutable_wrap_sha256, compute_outer_public_metadata_sha256,
        compute_record_context_sha256, compute_wrap_plan_sha256, encode_hpke_slot_vector,
        encode_recipient_key_ids, encode_record_directory, parse_dme1_decrypted_plaintext,
        parse_hpke_slot_vector, parse_recipient_key_ids, parse_record_directory, sha256_digest,
    };
    use alloc::{vec, vec::Vec};
    use serde_json::json;
    use zerocopy::IntoBytes;
    use zerocopy::byteorder::little_endian::U32;

    /// verify[sec.drm.hpke-record-encryption]
    /// verify[sec.drm.dnsl-public-framing]
    /// verify[sec.drm.protected-inner-framing]
    /// verify[sec.drm.dme1-mutable-suffix]
    #[test]
    fn test_hpke_record_context_dnsl_dnpl_and_dme1_framing() {
        let s0 = compute_encrypted_structural_metadata_sha256(0, b"p", b"dd").unwrap();
        let s1 = compute_encrypted_structural_metadata_sha256(1, b"p", b"dd").unwrap();
        assert_ne!(s0, s1);

        let mut k0 = vec![0u8; HYBRID_KEM_PUBKEY_BYTES];
        k0[0] = 0x09;
        let mut k1 = vec![0u8; HYBRID_KEM_PUBKEY_BYTES];
        k1[0] = 0x0a;
        let mut keys = [k0, k1];
        keys.sort_by_key(|k| sha256_digest(k));
        let recipients = [sha256_digest(&keys[0]), sha256_digest(&keys[1])];
        let rec_vec = encode_recipient_key_ids(&recipients).unwrap();
        assert_eq!(
            parse_recipient_key_ids(&rec_vec, 16).unwrap(),
            recipients.to_vec()
        );

        let slots = [
            HpkeSlotEntry {
                kem_suite_id: SUITE_HPKE_MLKEM1024_P384_SHAKE256_CHACHA20POLY1305,
                enc: vec![0xaa; HYBRID_KEM_ENC_BYTES],
                wrapped_cek_and_tag: [0xbb; 48],
            },
            HpkeSlotEntry {
                kem_suite_id: SUITE_HPKE_MLKEM1024_P384_SHAKE256_CHACHA20POLY1305,
                enc: vec![0xcc; HYBRID_KEM_ENC_BYTES],
                wrapped_cek_and_tag: [0xdd; 48],
            },
        ];
        let slots_vec = encode_hpke_slot_vector(&slots).unwrap();
        assert_eq!(
            parse_hpke_slot_vector(&slots_vec, 2, 16).unwrap(),
            slots.to_vec()
        );

        let records = [(640u64, 48u64), (704, 17), (768, 100)];
        let rec_dir = encode_record_directory(1, &records).unwrap();
        assert_eq!(
            parse_record_directory(&rec_dir, 1).unwrap(),
            records.to_vec()
        );

        let plan = build_prewrap_plan_v2(&[b'i'; 16], 1, 2, 1, &s1, &recipients, &records).unwrap();
        let plan_sha = compute_wrap_plan_sha256(&plan);
        let ctx_sha = compute_record_context_sha256(&plan_sha, &slots_vec);

        let info0 =
            build_hpke_slot_binding_v2(b"DNAM-HPKE-INFO-V2", &plan_sha, 0, &recipients[0]).unwrap();
        let aad0 =
            build_hpke_slot_binding_v2(b"DNAM-HPKE-AAD-V2", &plan_sha, 0, &recipients[0]).unwrap();
        assert_ne!(info0, aad0);

        assert_eq!(
            build_record_nonce_v1(3).unwrap(),
            [0, 0, 0, 0, 0, 0, 0, 0, 3, 0, 0, 0]
        );
        assert!(build_record_nonce_v1(5).is_err());
        let rec_aad0 = build_record_aad_v1(&ctx_sha, 0, 64).unwrap();
        let rec_aad1 = build_record_aad_v1(&ctx_sha, 1, 64).unwrap();
        assert_ne!(rec_aad0, rec_aad1);

        let ct_prefixes =
            compute_ciphertext_prefixes_v1(&ctx_sha, &[1u8; 64], &[&[2u8; 64], &[3u8; 64]])
                .unwrap();
        let outer_meta_sha = compute_outer_public_metadata_sha256(&[0; 64], &[0; 128], &plan);
        let outer_msg = build_outer_manifest_v2(
            SUITE_SIG_MLDSA87_ECDSA_P384_SHA384,
            &vec![b'k'; COMPOSITE_SIG_PUBKEY_BYTES],
            &outer_meta_sha,
            &ctx_sha,
            &ct_prefixes,
        )
        .unwrap();
        assert!(!outer_msg.is_empty());

        let dnpl_sha = compute_logical_metadata_sha256(b"DNPL_PREFIX");
        assert_ne!(dnpl_sha, [0u8; 32]);

        let dmu1 = build_dmu1_mutable_frame(br#"{"preset":"clean"}"#, 34).unwrap();
        let mut dme1_pt = Vec::new();
        dme1_pt.extend_from_slice(U32::new(2).as_bytes());
        dme1_pt.extend_from_slice(&keys[0]);
        dme1_pt.extend_from_slice(&keys[1]);
        dme1_pt.extend_from_slice(&dmu1);

        let dme1_hdr = build_dme1_header(2, 2, (dme1_pt.len() + 16) as u64).unwrap();
        assert_eq!(&dme1_hdr[0..4], b"DME1");
        let m_wrap_sha = compute_mutable_wrap_sha256(&ctx_sha, &dme1_hdr, &recipients).unwrap();
        let m_info = build_mutable_hpke_binding_v2(
            b"DNAM-MUTABLE-HPKE-INFO-V2",
            &m_wrap_sha,
            0,
            &recipients[0],
        )
        .unwrap();
        let m_aad = build_mutable_hpke_binding_v2(
            b"DNAM-MUTABLE-HPKE-AAD-V2",
            &m_wrap_sha,
            0,
            &recipients[0],
        )
        .unwrap();
        assert_ne!(m_info, m_aad);
        let c_aad = build_mutable_content_aad_v2(&m_wrap_sha, &slots).unwrap();
        assert!(!c_aad.is_empty());

        let parsed_doc = parse_dme1_decrypted_plaintext(&dme1_pt, &recipients).unwrap();
        assert_eq!(parsed_doc, json!({"preset": "clean"}));

        let mut reversed_pt = Vec::new();
        reversed_pt.extend_from_slice(U32::new(2).as_bytes());
        reversed_pt.extend_from_slice(&keys[1]);
        reversed_pt.extend_from_slice(&keys[0]);
        reversed_pt.extend_from_slice(&dmu1);
        assert!(parse_dme1_decrypted_plaintext(&reversed_pt, &recipients).is_err());
    }
}
