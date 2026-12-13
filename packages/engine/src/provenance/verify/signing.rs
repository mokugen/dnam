//! JSON Header & Marketplace Receipt RFC 10073 Signing Helpers (`feature = "crypto"`).
//!
//! Canonical Reference: `docs/specs/security/provenance_and_enclave_drm.md`
//! (`ref[sec.sig.prefix-delegation]`, `ref[sec.sig.suite-agile-pqc]`).

use alloc::string::String;
use alloc::vec::Vec;

use crate::container::{
    ARENA_OFFSET_FULL_END, ARENA_OFFSET_LITE_END, ARENA_OFFSET_PRO_END, ARENA_OFFSET_ULTRA_END,
};
use crate::provenance::RustCryptoProvider;
use crate::provenance::pqc::SUITE_SIG_MLDSA87_ECDSA_P384_SHA384;
use crate::provenance::sha256::{decode_hex_array, encode_hex, sha256_digest};
use crate::schema::{
    CreatorSignature, DnamError, DnamJsonHeader, MarketplaceReceipt, ModelSignatures,
};

use super::{
    build_creator_signing_message_for_tiers, build_marketplace_receipt_signing_message,
    compute_immutable_header_sha256,
};

/// Specification for signing and attaching a [`MarketplaceReceipt`] to a creator-signed
/// [`DnamJsonHeader`] (`ref[sec.sig.prefix-delegation]`).
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct MarketplaceReceiptSigningSpec {
    #[serde(alias = "marketplaceId")]
    pub marketplace_id: String,
    #[serde(alias = "licenseId")]
    pub license_id: String,
    #[serde(alias = "buyerHash")]
    pub buyer_hash: String,
    #[serde(alias = "licenseTier")]
    pub license_tier: String,
    #[serde(default, alias = "issuedAt")]
    pub issued_at: Option<String>,
    #[serde(default, alias = "encryptionMode")]
    pub encryption_mode: Option<String>,
    #[serde(default, alias = "kemSuiteId")]
    pub kem_suite_id: Option<u16>,
    #[serde(default, alias = "arenaNonce96")]
    pub arena_nonce_96: Option<String>,
    #[serde(default, alias = "authorizedDevices")]
    pub authorized_devices: Vec<crate::schema::AuthorizedDevice>,
    #[serde(default, alias = "royaltySplits")]
    pub royalty_splits: Vec<crate::schema::RoyaltySplit>,
    #[serde(default, alias = "includeBuyerTierPrefixes")]
    pub include_buyer_tier_prefixes: bool,
}

/// Signs a [`DnamJsonHeader`] JSON string and `master_arena` using the creator's `32 B` seed under
/// RFC 10073 `SUITE_SIG_MLDSA87_ECDSA_P384_SHA384`, returning the updated canonical wire JSON header
/// string (`ref[sec.sig.prefix-delegation]`).
pub fn sign_creator_header_json(
    header_json: &str,
    master_arena: &[u8],
    creator_seed_32: &[u8; 32],
    signer_id: &str,
    include_tier_prefixes: bool,
) -> Result<String, DnamError> {
    let mut header: DnamJsonHeader = DnamJsonHeader::from_json_str(header_json)
        .map_err(|e| DnamError::InvalidJsonHeader(alloc::format!("{e}")))?;
    let hdr_sha_bytes = compute_immutable_header_sha256(&header)?;
    let arena_sha_bytes = sha256_digest(master_arena);
    let pubkey = RustCryptoProvider::composite_pubkey_from_seed(creator_seed_32)?;
    let tier_arena_sha256 =
        if include_tier_prefixes && master_arena.len() >= ARENA_OFFSET_ULTRA_END as usize {
            Some([
                encode_hex(&sha256_digest(
                    &master_arena[..ARENA_OFFSET_LITE_END as usize],
                )),
                encode_hex(&sha256_digest(
                    &master_arena[..ARENA_OFFSET_FULL_END as usize],
                )),
                encode_hex(&sha256_digest(
                    &master_arena[..ARENA_OFFSET_PRO_END as usize],
                )),
                encode_hex(&sha256_digest(
                    &master_arena[..ARENA_OFFSET_ULTRA_END as usize],
                )),
            ])
        } else {
            None
        };
    let msg = build_creator_signing_message_for_tiers(
        &hdr_sha_bytes,
        &arena_sha_bytes,
        tier_arena_sha256.as_ref(),
    )?;
    let sig = RustCryptoProvider::composite_sign(creator_seed_32, &msg)?;

    header.metadata.signatures = Some(ModelSignatures {
        immutable_header_sha256: encode_hex(&hdr_sha_bytes),
        master_arena_sha256: encode_hex(&arena_sha_bytes),
        tier_arena_sha256,
        creator_signature: CreatorSignature {
            signer_id: String::from(signer_id),
            sig_suite_id: SUITE_SIG_MLDSA87_ECDSA_P384_SHA384,
            pubkey: encode_hex(&pubkey),
            sig: encode_hex(&sig),
        },
        marketplace_receipt: None,
    });
    header
        .to_json_string()
        .map_err(|e| DnamError::InvalidJsonHeader(alloc::format!("{e}")))
}

/// Signs a [`MarketplaceReceipt`] and attaches it to a creator-signed [`DnamJsonHeader`] JSON
/// string, returning the updated canonical wire JSON header string (`ref[sec.sig.prefix-delegation]`).
pub fn sign_marketplace_receipt_json(
    header_json: &str,
    buyer_arena: &[u8],
    marketplace_seed_32: &[u8; 32],
    spec: MarketplaceReceiptSigningSpec,
) -> Result<String, DnamError> {
    let mut header: DnamJsonHeader = DnamJsonHeader::from_json_str(header_json)
        .map_err(|e| DnamError::InvalidJsonHeader(alloc::format!("{e}")))?;
    let sigs = header.metadata.signatures.as_mut().ok_or_else(|| {
        DnamError::SchemaValidationError(String::from(
            "sign_marketplace_receipt requires a creator-signed header",
        ))
    })?;

    let hdr_sha = decode_hex_array::<32>(&sigs.immutable_header_sha256)?;
    let master_sha = decode_hex_array::<32>(&sigs.master_arena_sha256)?;
    let buyer_arena_sha256 = encode_hex(&sha256_digest(buyer_arena));

    let buyer_tier_arena_sha256 = if spec.include_buyer_tier_prefixes
        && buyer_arena.len() >= ARENA_OFFSET_ULTRA_END as usize
    {
        Some([
            encode_hex(&sha256_digest(
                &buyer_arena[..ARENA_OFFSET_LITE_END as usize],
            )),
            encode_hex(&sha256_digest(
                &buyer_arena[..ARENA_OFFSET_FULL_END as usize],
            )),
            encode_hex(&sha256_digest(
                &buyer_arena[..ARENA_OFFSET_PRO_END as usize],
            )),
            encode_hex(&sha256_digest(
                &buyer_arena[..ARENA_OFFSET_ULTRA_END as usize],
            )),
        ])
    } else {
        None
    };

    let mut receipt = MarketplaceReceipt {
        marketplace_id: spec.marketplace_id,
        license_id: spec.license_id,
        buyer_hash: spec.buyer_hash,
        license_tier: spec.license_tier,
        issued_at: spec
            .issued_at
            .unwrap_or_else(|| String::from("2026-11-04T00:00:00Z")),
        buyer_arena_sha256,
        buyer_tier_arena_sha256,
        encryption_mode: spec.encryption_mode.unwrap_or_else(|| String::from("none")),
        kem_suite_id: spec.kem_suite_id,
        arena_nonce_96: spec.arena_nonce_96,
        authorized_devices: spec.authorized_devices,
        royalty_splits: spec.royalty_splits,
        sig_suite_id: SUITE_SIG_MLDSA87_ECDSA_P384_SHA384,
        receipt_sig: String::new(),
    };

    let msg = build_marketplace_receipt_signing_message(&hdr_sha, &master_sha, &receipt)?;
    let sig = RustCryptoProvider::composite_sign(marketplace_seed_32, &msg)?;
    receipt.receipt_sig = encode_hex(&sig);
    sigs.marketplace_receipt = Some(receipt);

    header
        .to_json_string()
        .map_err(|e| DnamError::InvalidJsonHeader(alloc::format!("{e}")))
}
