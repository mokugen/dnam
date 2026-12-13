//! OEM Device Certificate V3 (`SLH-DSA-SHAKE-192s`) & Suite-Agile Hybrid `ML-KEM-1024 + P-384`
//! HPKE + `ChaCha20-Poly1305` Record Framing (`ADR-0031`).
//!
//! Canonical Reference: `docs/specs/security/provenance_and_enclave_drm.md`
//! (`ref[sec.drm.oem-certificate]`, `ref[sec.drm.trustzone-flow]`,
//! `ref[sec.drm.hpke-record-encryption]`, `ref[sec.drm.dnsl-public-framing]`,
//! `ref[sec.drm.protected-inner-framing]`, `ref[sec.drm.protection-profiles]`).

pub mod framing;
pub mod wire;

pub use framing::{
    HpkeSlotEntry, build_hpke_slot_binding_v2, build_prewrap_plan_v2, build_record_aad_v1,
    build_record_nonce_v1, compute_record_context_sha256, compute_wrap_plan_sha256,
    encode_hpke_slot_vector, encode_recipient_key_ids, encode_record_directory,
    parse_hpke_slot_vector, parse_recipient_key_ids, parse_record_directory,
};
pub use wire::{
    DME1_WIRE_MAGIC, DNPL_WIRE_MAGIC, DNSL_WIRE_MAGIC, DRM_WIRE_VERSION_MAJOR,
    DRM_WIRE_VERSION_MINOR, Dme1HeaderWire, DnplPreambleWire, DnslDirectoryWire, DnslPreambleWire,
    HPKE_SLOT_WIRE_BYTES, HpkeSlotHeaderWire, InnerDirectoryWire, RecordDirEntryWire,
};

use alloc::vec::Vec;
use zerocopy::IntoBytes;
use zerocopy::byteorder::little_endian::U16;

use crate::container::encode_domain_field;
use crate::provenance::pqc::{
    HYBRID_KEM_PUBKEY_BYTES, SLH_DSA_192S_PUBKEY_BYTES,
    SUITE_HPKE_MLKEM1024_P384_SHAKE256_CHACHA20POLY1305, SUITE_SIG_SLH_DSA_SHAKE_192S,
};
use crate::provenance::sha256::sha256_digest;
use crate::schema::{DnamError, reject_if};

/// Maximum plaintext byte length for a single encrypted container record (`(2^32 - 1) * 64`).
pub const MAX_RECORD_PLAINTEXT_BYTES: u64 = ((1u64 << 32) - 1) * 64;
/// Maximum ciphertext byte length (`MAX_RECORD_PLAINTEXT_BYTES + 16`).
pub const MAX_RECORD_CIPHERTEXT_BYTES: u64 = MAX_RECORD_PLAINTEXT_BYTES + 16;

fn is_canonical_oem_id(s: &str, max_len: usize) -> bool {
    let b = s.as_bytes();
    if b.is_empty() || b.len() > max_len {
        return false;
    }
    if !(b[0].is_ascii_lowercase() || b[0].is_ascii_digit()) {
        return false;
    }
    b[1..]
        .iter()
        .all(|&c| c.is_ascii_lowercase() || c.is_ascii_digit() || matches!(c, b'.' | b'_' | b'-'))
}

/// Builds the domain-separated V3 `OemDeviceCertificate` signing message (`"DNAM-OEM-DEVICE-CERT-V3"`,
/// `ref[sec.drm.oem-certificate]`, `ref[sec.sig.suite-agile-pqc]`).
#[allow(clippy::too_many_arguments)]
pub fn build_oem_cert_v3_signing_message(
    sig_suite_id: u16,
    kem_suite_id: u16,
    vendor: &str,
    model: &str,
    device_id_hash: &[u8],
    recipient_pubkey: &[u8],
    issuer_public_key: &[u8],
    assurance: u8,
    attestation_policy_sha256: &[u8],
    attestation_evidence_sha256: &[u8],
) -> Result<Vec<u8>, DnamError> {
    reject_if(!is_canonical_oem_id(vendor, 32), "invalid vendor")?;
    reject_if(!is_canonical_oem_id(model, 64), "invalid model")?;
    reject_if(
        sig_suite_id != SUITE_SIG_SLH_DSA_SHAKE_192S
            || kem_suite_id != SUITE_HPKE_MLKEM1024_P384_SHAKE256_CHACHA20POLY1305
            || device_id_hash.len() != 16
            || recipient_pubkey.len() != HYBRID_KEM_PUBKEY_BYTES
            || issuer_public_key.len() != SLH_DSA_192S_PUBKEY_BYTES
            || attestation_policy_sha256.len() != 32
            || attestation_evidence_sha256.len() != 32
            || !matches!(assurance, 1 | 2),
        "invalid OEM certificate V3 field",
    )?;
    let issuer_sha = sha256_digest(issuer_public_key);
    let mut out = Vec::new();
    out.extend_from_slice(&encode_domain_field("domain", b"DNAM-OEM-DEVICE-CERT-V3"));
    out.extend_from_slice(&encode_domain_field(
        "sig_suite_id",
        U16::new(sig_suite_id).as_bytes(),
    ));
    out.extend_from_slice(&encode_domain_field(
        "kem_suite_id",
        U16::new(kem_suite_id).as_bytes(),
    ));
    out.extend_from_slice(&encode_domain_field("oem_vendor", vendor.as_bytes()));
    out.extend_from_slice(&encode_domain_field("model_code", model.as_bytes()));
    out.extend_from_slice(&encode_domain_field("device_id_hash", device_id_hash));
    out.extend_from_slice(&encode_domain_field("recipient_pubkey", recipient_pubkey));
    out.extend_from_slice(&encode_domain_field("issuer_key_sha256", &issuer_sha));
    out.extend_from_slice(&encode_domain_field("assurance", &[assurance]));
    out.extend_from_slice(&encode_domain_field(
        "attestation_policy_sha256",
        attestation_policy_sha256,
    ));
    out.extend_from_slice(&encode_domain_field(
        "attestation_evidence_sha256",
        attestation_evidence_sha256,
    ));
    Ok(out)
}

/// Computes `structural_metadata_sha256` under `"DNAM-ENCRYPTED-STRUCTURE-V1"` (`layer` in `0..=1`,
/// `ref[sec.drm.hpke-record-encryption]`).
pub fn compute_encrypted_structural_metadata_sha256(
    layer: u8,
    preamble: &[u8],
    directory: &[u8],
) -> Result<[u8; 32], DnamError> {
    reject_if(
        layer > 1 || preamble.is_empty() || directory.is_empty(),
        "invalid encrypted structure",
    )?;
    let mut msg = Vec::new();
    msg.extend_from_slice(&encode_domain_field(
        "domain",
        b"DNAM-ENCRYPTED-STRUCTURE-V1",
    ));
    msg.extend_from_slice(&encode_domain_field("layer", &[layer]));
    msg.extend_from_slice(&encode_domain_field("preamble", preamble));
    msg.extend_from_slice(&encode_domain_field("directory", directory));
    Ok(sha256_digest(&msg))
}

#[cfg(test)]
mod spec_tests {
    use crate::provenance::pqc::{
        HYBRID_KEM_PUBKEY_BYTES, SLH_DSA_192S_PUBKEY_BYTES,
        SUITE_HPKE_MLKEM1024_P384_SHAKE256_CHACHA20POLY1305, SUITE_SIG_SLH_DSA_SHAKE_192S,
    };
    use crate::provenance::{
        build_oem_cert_v3_signing_message, compute_encrypted_structural_metadata_sha256,
    };
    use alloc::{vec, vec::Vec};

    /// verify[sec.drm.oem-certificate]
    /// verify[sec.drm.trustzone-flow]
    #[test]
    fn test_oem_certificate_v3_signing_message_and_identifier_validation() {
        let dev_id: Vec<u8> = (0..16u8).collect();
        let recipient_pk = vec![0xA5u8; HYBRID_KEM_PUBKEY_BYTES];
        let issuer_pk = vec![0x3Cu8; SLH_DSA_192S_PUBKEY_BYTES];
        let policy = [b'P'; 32];
        let evidence = [b'E'; 32];
        let msg = build_oem_cert_v3_signing_message(
            SUITE_SIG_SLH_DSA_SHAKE_192S,
            SUITE_HPKE_MLKEM1024_P384_SHAKE256_CHACHA20POLY1305,
            "acme",
            "pedal-v1",
            &dev_id,
            &recipient_pk,
            &issuer_pk,
            1,
            &policy,
            &evidence,
        )
        .unwrap();
        assert!(msg.windows(23).any(|w| w == b"DNAM-OEM-DEVICE-CERT-V3"));

        for (bad_vendor, bad_model) in [
            ("", "pedal"),
            ("Acme", "pedal"),
            ("acme|pedal", "mk2"),
            ("acme", "Pedal"),
            ("acme", "pedal|mk2"),
        ] {
            assert!(
                build_oem_cert_v3_signing_message(
                    SUITE_SIG_SLH_DSA_SHAKE_192S,
                    SUITE_HPKE_MLKEM1024_P384_SHAKE256_CHACHA20POLY1305,
                    bad_vendor,
                    bad_model,
                    &dev_id,
                    &recipient_pk,
                    &issuer_pk,
                    1,
                    &policy,
                    &evidence,
                )
                .is_err()
            );
        }
        assert!(
            build_oem_cert_v3_signing_message(
                SUITE_SIG_SLH_DSA_SHAKE_192S,
                SUITE_HPKE_MLKEM1024_P384_SHAKE256_CHACHA20POLY1305,
                "acme",
                "pedal",
                &dev_id,
                &recipient_pk,
                &issuer_pk,
                0,
                &policy,
                &evidence,
            )
            .is_err()
        );
        // Wrong sig_suite_id or kem_suite_id must fail closed
        assert!(
            build_oem_cert_v3_signing_message(
                0x0002,
                SUITE_HPKE_MLKEM1024_P384_SHAKE256_CHACHA20POLY1305,
                "acme",
                "pedal",
                &dev_id,
                &recipient_pk,
                &issuer_pk,
                1,
                &policy,
                &evidence,
            )
            .is_err()
        );
        assert!(
            build_oem_cert_v3_signing_message(
                SUITE_SIG_SLH_DSA_SHAKE_192S,
                0x9999,
                "acme",
                "pedal",
                &dev_id,
                &recipient_pk,
                &issuer_pk,
                1,
                &policy,
                &evidence,
            )
            .is_err()
        );
    }

    #[test]
    fn encrypted_structure_framing_has_distinct_layer_binding() {
        let original = compute_encrypted_structural_metadata_sha256(0, b"p", b"dd").unwrap();
        assert_ne!(
            original,
            compute_encrypted_structural_metadata_sha256(1, b"p", b"dd").unwrap()
        );
        assert_ne!(
            original,
            compute_encrypted_structural_metadata_sha256(0, b"q", b"dd").unwrap()
        );
        assert_ne!(
            original,
            compute_encrypted_structural_metadata_sha256(0, b"p", b"de").unwrap()
        );
        assert_ne!(
            original,
            compute_encrypted_structural_metadata_sha256(0, b"pd", b"d").unwrap()
        );
    }

    #[cfg(feature = "crypto")]
    #[test]
    fn encrypted_structure_framing_has_fixed_bytes_and_distinct_layer_binding() {
        use sha2::{Digest, Sha256};

        let expected = [
            b"\x06\0\0\0domain\x1b\0\0\0\0\0\0\0DNAM-ENCRYPTED-STRUCTURE-V1".as_slice(),
            b"\x05\0\0\0layer\x01\0\0\0\0\0\0\0\0",
            b"\x08\0\0\0preamble\x01\0\0\0\0\0\0\0p",
            b"\x09\0\0\0directory\x02\0\0\0\0\0\0\0dd",
        ]
        .concat();
        let original = compute_encrypted_structural_metadata_sha256(0, b"p", b"dd").unwrap();
        let expected_digest: [u8; 32] = Sha256::digest(expected).into();
        assert_eq!(original, expected_digest);
    }
}
