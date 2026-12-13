//! Two-Certificate Suite-Agile Post-Quantum Prefix Delegation Manifests, Buyer Receipts, Outer
//! Manifests & Cryptographic Reference Suite (`ref[sec.sig.prefix-delegation]`,
//! `ref[sec.sig.offline-auth]`, `ref[sec.sig.suite-agile-pqc]`).

use alloc::vec::Vec;
use zerocopy::IntoBytes;
use zerocopy::byteorder::little_endian::U16;

use super::prefix_and_dau1::encode_prefix_list;
use crate::container::encode_domain_field;
use crate::provenance::pqc::{COMPOSITE_SIG_PUBKEY_BYTES, SUITE_SIG_MLDSA87_ECDSA_P384_SHA384};
use crate::provenance::sha256::sha256_digest;
use crate::schema::{DnamError, SchemaOptionExt, reject_if};

/// Builds the suite-agile `"DNAM-CREATOR-MANIFEST-V2"` signing message
/// (`ref[sec.sig.prefix-delegation]`, `ref[sec.sig.suite-agile-pqc]`).
pub fn build_creator_manifest_v2(
    sig_suite_id: u16,
    creator_pubkey: &[u8],
    immutable_header_sha256: &[u8; 32],
    master_prefixes: &[[u8; 32]],
) -> Result<Vec<u8>, DnamError> {
    reject_if(
        sig_suite_id != SUITE_SIG_MLDSA87_ECDSA_P384_SHA384
            || creator_pubkey.len() != COMPOSITE_SIG_PUBKEY_BYTES,
        "invalid creator manifest signature suite or pubkey length",
    )?;
    let prefix_list = encode_prefix_list(master_prefixes)?;
    let max_tier = (master_prefixes.len() - 1) as u8;
    let mut out = Vec::new();
    out.extend_from_slice(&encode_domain_field("domain", b"DNAM-CREATOR-MANIFEST-V2"));
    out.extend_from_slice(&encode_domain_field(
        "sig_suite_id",
        U16::new(sig_suite_id).as_bytes(),
    ));
    out.extend_from_slice(&encode_domain_field("creator_pubkey", creator_pubkey));
    out.extend_from_slice(&encode_domain_field(
        "immutable_header_sha256",
        immutable_header_sha256,
    ));
    out.extend_from_slice(&encode_domain_field("issued_max_tier", &[max_tier]));
    out.extend_from_slice(&encode_domain_field("master_prefix_sha256", &prefix_list));
    Ok(out)
}

/// Computes `creator_signed_manifest_sha256` under `"DNAM-CREATOR-SIGNED-V2"`
/// (`ref[sec.sig.prefix-delegation]`).
pub fn compute_creator_signed_manifest_sha256(
    creator_manifest: &[u8],
    creator_signature: &[u8],
) -> [u8; 32] {
    let mut msg = Vec::new();
    msg.extend_from_slice(&encode_domain_field("domain", b"DNAM-CREATOR-SIGNED-V2"));
    msg.extend_from_slice(&encode_domain_field("creator_manifest", creator_manifest));
    msg.extend_from_slice(&encode_domain_field("creator_signature", creator_signature));
    sha256_digest(&msg)
}

/// Computes `license_policy_sha256` under `"DNAM-LICENSE-POLICY-V1"`
/// (`ref[sec.sig.prefix-delegation]`).
pub fn compute_license_policy_sha256(policy_bytes: &[u8]) -> [u8; 32] {
    let mut msg = Vec::new();
    msg.extend_from_slice(&encode_domain_field("domain", b"DNAM-LICENSE-POLICY-V1"));
    msg.extend_from_slice(&encode_domain_field("policy", policy_bytes));
    sha256_digest(&msg)
}

/// Builds the suite-agile `"DNAM-BUYER-RECEIPT-V2"` signing message
/// (`ref[sec.sig.prefix-delegation]`, `ref[sec.sig.suite-agile-pqc]`).
#[allow(clippy::too_many_arguments)]
pub fn build_buyer_receipt_v2(
    sig_suite_id: u16,
    marketplace_pubkey: &[u8],
    creator_signed_manifest_sha256: &[u8; 32],
    license_policy_sha256: &[u8; 32],
    protection_profile: u8,
    buyer_prefixes: &[[u8; 32]],
    inner_record_context: Option<&[u8; 32]>,
    inner_ciphertext_prefixes: &[[u8; 32]],
) -> Result<Vec<u8>, DnamError> {
    reject_if(
        protection_profile > 2
            || sig_suite_id != SUITE_SIG_MLDSA87_ECDSA_P384_SHA384
            || marketplace_pubkey.len() != COMPOSITE_SIG_PUBKEY_BYTES,
        "invalid buyer receipt parameters",
    )?;
    let buyer_list = encode_prefix_list(buyer_prefixes)?;
    let (ctx_slice, ct_list) = if protection_profile == 0 {
        reject_if(
            inner_record_context.is_some() || !inner_ciphertext_prefixes.is_empty(),
            "open profile must omit inner ciphertext context",
        )?;
        (&[][..], Vec::new())
    } else {
        let ctx = inner_record_context.or_schema_err("protected profile requires inner context")?;
        reject_if(
            inner_ciphertext_prefixes.len() != buyer_prefixes.len(),
            "mismatched inner ciphertext prefix count",
        )?;
        (&ctx[..], encode_prefix_list(inner_ciphertext_prefixes)?)
    };
    let max_tier = (buyer_prefixes.len() - 1) as u8;
    let mut out = Vec::new();
    out.extend_from_slice(&encode_domain_field("domain", b"DNAM-BUYER-RECEIPT-V2"));
    out.extend_from_slice(&encode_domain_field(
        "sig_suite_id",
        U16::new(sig_suite_id).as_bytes(),
    ));
    out.extend_from_slice(&encode_domain_field(
        "marketplace_pubkey",
        marketplace_pubkey,
    ));
    out.extend_from_slice(&encode_domain_field(
        "creator_signed_manifest_sha256",
        creator_signed_manifest_sha256,
    ));
    out.extend_from_slice(&encode_domain_field(
        "license_policy_sha256",
        license_policy_sha256,
    ));
    out.extend_from_slice(&encode_domain_field(
        "protection_profile",
        &[protection_profile],
    ));
    out.extend_from_slice(&encode_domain_field("issued_max_tier", &[max_tier]));
    out.extend_from_slice(&encode_domain_field("buyer_prefix_sha256", &buyer_list));
    out.extend_from_slice(&encode_domain_field(
        "inner_record_context_sha256",
        ctx_slice,
    ));
    out.extend_from_slice(&encode_domain_field(
        "inner_ciphertext_prefix_sha256",
        &ct_list,
    ));
    Ok(out)
}

/// Computes `outer_public_metadata_sha256` under `"DNAM-OUTER-PUBLIC-METADATA-V1"`
/// (`ref[sec.sig.prefix-delegation]`).
pub fn compute_outer_public_metadata_sha256(
    preamble: &[u8],
    directory: &[u8],
    public_auxiliary: &[u8],
) -> [u8; 32] {
    let mut msg = Vec::new();
    msg.extend_from_slice(&encode_domain_field(
        "domain",
        b"DNAM-OUTER-PUBLIC-METADATA-V1",
    ));
    msg.extend_from_slice(&encode_domain_field("preamble", preamble));
    msg.extend_from_slice(&encode_domain_field("directory", directory));
    msg.extend_from_slice(&encode_domain_field("public_auxiliary", public_auxiliary));
    sha256_digest(&msg)
}

/// Builds the suite-agile `"DNAM-OUTER-MANIFEST-V2"` signing message
/// (`ref[sec.sig.prefix-delegation]`, `ref[sec.sig.suite-agile-pqc]`).
pub fn build_outer_manifest_v2(
    sig_suite_id: u16,
    outer_signer_pubkey: &[u8],
    outer_public_metadata_sha256: &[u8; 32],
    outer_record_context_sha256: &[u8; 32],
    outer_ciphertext_prefixes: &[[u8; 32]],
) -> Result<Vec<u8>, DnamError> {
    reject_if(
        sig_suite_id != SUITE_SIG_MLDSA87_ECDSA_P384_SHA384
            || outer_signer_pubkey.len() != COMPOSITE_SIG_PUBKEY_BYTES,
        "invalid outer manifest signature suite or pubkey length",
    )?;
    let ct_list = encode_prefix_list(outer_ciphertext_prefixes)?;
    let max_tier = (outer_ciphertext_prefixes.len() - 1) as u8;
    let mut out = Vec::new();
    out.extend_from_slice(&encode_domain_field("domain", b"DNAM-OUTER-MANIFEST-V2"));
    out.extend_from_slice(&encode_domain_field(
        "sig_suite_id",
        U16::new(sig_suite_id).as_bytes(),
    ));
    out.extend_from_slice(&encode_domain_field(
        "outer_signer_pubkey",
        outer_signer_pubkey,
    ));
    out.extend_from_slice(&encode_domain_field(
        "outer_public_metadata_sha256",
        outer_public_metadata_sha256,
    ));
    out.extend_from_slice(&encode_domain_field(
        "outer_record_context_sha256",
        outer_record_context_sha256,
    ));
    out.extend_from_slice(&encode_domain_field("issued_max_tier", &[max_tier]));
    out.extend_from_slice(&encode_domain_field(
        "outer_ciphertext_prefix_sha256",
        &ct_list,
    ));
    Ok(out)
}

#[cfg(all(test, feature = "crypto"))]
mod prefix_reference_tests {
    use super::*;
    use crate::provenance::pqc::{
        SUITE_SIG_MLDSA87_ECDSA_P384_SHA384, composite_pubkey_from_seed, composite_sign_from_seed,
        composite_verify,
    };
    use crate::provenance::security::prefix_and_dau1::{
        Dau2Envelope, build_plaintext_shared_v1, compute_ciphertext_prefixes_v1,
        compute_plaintext_prefixes_v1,
    };
    use sha2::{Digest, Sha256};
    use zerocopy::byteorder::little_endian::{U32, U64};

    fn open_preamble(authentication_kind: u8, maximum_tier: u8) -> [u8; 64] {
        let mut preamble = [0; 64];
        preamble[..4].copy_from_slice(b"DNAM");
        preamble[4..6].copy_from_slice(U16::new(5).as_bytes());
        preamble[9] = authentication_kind;
        preamble[10] = maximum_tier;
        preamble[12..16].copy_from_slice(U32::new(48_000).as_bytes());
        preamble
    }

    fn open_directory(fields: [u64; 13]) -> [u8; 128] {
        let mut directory = [0; 128];
        for (index, value) in fields.iter().enumerate() {
            directory[index * 8..index * 8 + 8].copy_from_slice(U64::new(*value).as_bytes());
        }
        directory
    }

    #[test]
    fn buyer_receipt_preserves_creator_identity_across_a_relocated_lower_tier_issuance() {
        let creator_seed = [0x42u8; 32];
        let marketplace_seed = [0x57u8; 32];
        let creator_pk = composite_pubkey_from_seed(&creator_seed).unwrap();
        let marketplace_pk = composite_pubkey_from_seed(&marketplace_seed).unwrap();

        let header: [u8; 32] = Sha256::digest(b"{}").into();
        let creator_preamble = open_preamble(0, 3);
        let creator_directory =
            open_directory([192, 2, 256, 4, 320, 238, 0, 0, 576, 640, 704, 768, 832]);
        let master_shared =
            build_plaintext_shared_v1(&creator_preamble, &creator_directory, b"ctrl");
        let master_tiers = [[b'A'; 64], [b'B'; 64], [b'C'; 64], [b'D'; 64]];
        let master_slices: Vec<&[u8]> = master_tiers.iter().map(<[u8; 64]>::as_slice).collect();
        let master_list = compute_plaintext_prefixes_v1(
            b"DNAM-MASTER-PREFIX-V1",
            &header,
            &master_shared,
            &master_slices,
        )
        .unwrap();
        let creator_message = build_creator_manifest_v2(
            SUITE_SIG_MLDSA87_ECDSA_P384_SHA384,
            &creator_pk,
            &header,
            &master_list,
        )
        .unwrap();
        let creator_signature = composite_sign_from_seed(&creator_seed, &creator_message).unwrap();
        let creator_identity =
            compute_creator_signed_manifest_sha256(&creator_message, &creator_signature);

        let buyer_preamble = open_preamble(1, 1);
        let buyer_directory = open_directory([192, 2, 256, 4, 320, 412, 0, 0, 768, 832, 896, 0, 0]);
        let buyer_shared = build_plaintext_shared_v1(&buyer_preamble, &buyer_directory, b"ctrl");
        let buyer_tiers = [[b'X'; 64], [b'Y'; 64]];
        let buyer_slices: Vec<&[u8]> = buyer_tiers.iter().map(<[u8; 64]>::as_slice).collect();
        let buyer_list = compute_plaintext_prefixes_v1(
            b"DNAM-BUYER-PREFIX-V1",
            &header,
            &buyer_shared,
            &buyer_slices,
        )
        .unwrap();
        let policy = b"policy";
        let policy_digest = compute_license_policy_sha256(policy);
        let receipt = build_buyer_receipt_v2(
            SUITE_SIG_MLDSA87_ECDSA_P384_SHA384,
            &marketplace_pk,
            &creator_identity,
            &policy_digest,
            0,
            &buyer_list,
            None,
            &[],
        )
        .unwrap();
        let receipt_signature = composite_sign_from_seed(&marketplace_seed, &receipt).unwrap();

        let envelope = Dau2Envelope {
            creator_sig_suite_id: SUITE_SIG_MLDSA87_ECDSA_P384_SHA384,
            auth_kind: 1,
            creator_pubkey: creator_pk.clone(),
            creator_max_tier: 3,
            master_prefixes: master_list.clone(),
            creator_signature: creator_signature.clone(),
            buyer_sig_suite_id: Some(SUITE_SIG_MLDSA87_ECDSA_P384_SHA384),
            marketplace_pubkey: Some(marketplace_pk.clone()),
            policy_bytes: policy.to_vec(),
            buyer_max_tier: Some(1),
            buyer_prefixes: buyer_list.clone(),
            marketplace_signature: Some(receipt_signature.clone()),
        };
        let wire = envelope.to_bytes().unwrap();
        let parsed = Dau2Envelope::from_bytes(&wire).unwrap();
        assert_eq!(parsed, envelope);

        // Verify both RFC 10073 composite signatures survive stripping to Lite (tier 0)
        let stripped_buyer_list = compute_plaintext_prefixes_v1(
            b"DNAM-BUYER-PREFIX-V1",
            &header,
            &buyer_shared,
            &buyer_slices[..1],
        )
        .unwrap();
        assert_eq!(stripped_buyer_list[0], parsed.buyer_prefixes[0]);
        composite_verify(&creator_pk, &creator_message, &creator_signature).unwrap();
        composite_verify(&marketplace_pk, &receipt, &receipt_signature).unwrap();

        // Outer manifest verifies over ciphertext prefixes
        let outer_meta =
            compute_outer_public_metadata_sha256(&buyer_preamble, &buyer_directory, b"aux");
        let rec_ctx = [0x9Au8; 32];
        let ct_pfxs = compute_ciphertext_prefixes_v1(&rec_ctx, &[0x11; 64], &buyer_slices).unwrap();
        let outer_msg = build_outer_manifest_v2(
            SUITE_SIG_MLDSA87_ECDSA_P384_SHA384,
            &marketplace_pk,
            &outer_meta,
            &rec_ctx,
            &ct_pfxs,
        )
        .unwrap();
        let outer_sig = composite_sign_from_seed(&marketplace_seed, &outer_msg).unwrap();
        composite_verify(&marketplace_pk, &outer_msg, &outer_sig).unwrap();
    }
}
