//! Split-payload suite-agile post-quantum signature envelope (`ModelSignatures`), creator signature
//! (`CreatorSignature`), creator distribution policy (`DistributionPolicy`), container protection
//! profile (`DnamProtectionProfile`), `SLH-DSA-SHAKE-192s` OEM hardware factory attestation
//! certificate (`OemDeviceCertificate`), marketplace download receipt (`MarketplaceReceipt`), OEM
//! hardware device allowlist (`AuthorizedDevice`), and multi-creator royalty split records
//! (`RoyaltySplit`).

use alloc::string::{String, ToString};
use alloc::vec::Vec;

use serde::{Deserialize, Serialize};

use super::error::DnamError;
use crate::provenance::pqc::{
    SUITE_HPKE_MLKEM1024_P384_SHAKE256_CHACHA20POLY1305, SUITE_SIG_MLDSA87_ECDSA_P384_SHA384,
    SUITE_SIG_SLH_DSA_SHAKE_192S,
};

/// Canonical container cryptographic protection profile (`"open"`, `"device_allowlisted"`, or `"enclave_sealed"`).
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq, PartialOrd, Ord)]
#[serde(rename_all = "snake_case")]
pub enum DnamProtectionProfile {
    /// Open `.dnam` container (`ENCRYPTED_ARENA = 0`); runs on all DAWs, browsers, and hardware pedals.
    #[default]
    Open,
    /// Device-allowlisted `.dnam` container (`ENCRYPTED_ARENA = 1` or signed `authorized_devices`);
    /// keeps the 4 KB JSON header in plaintext while binding `Arena 0..3` to `authorized_devices`.
    DeviceAllowlisted,
    /// Enclave-sealed `.dnam-seal` (`b"DNSL"`) 64-byte aligned binary wrapper with nested `ENCRYPTED_ARENA = 1`.
    EnclaveSealed,
}

impl DnamProtectionProfile {
    /// Returns the canonical snake_case string identifier (`"open"`, `"device_allowlisted"`, `"enclave_sealed"`).
    #[inline]
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Open => "open",
            Self::DeviceAllowlisted => "device_allowlisted",
            Self::EnclaveSealed => "enclave_sealed",
        }
    }

    /// Parses a snake_case protection profile identifier.
    pub fn from_str_name(s: &str) -> Result<Self, DnamError> {
        match s {
            "open" => Ok(Self::Open),
            "device_allowlisted" => Ok(Self::DeviceAllowlisted),
            "enclave_sealed" => Ok(Self::EnclaveSealed),
            _ => Err(DnamError::SchemaValidationError(alloc::format!(
                "invalid protection profile '{s}': expected 'open', 'device_allowlisted', or 'enclave_sealed'"
            ))),
        }
    }
}

/// Creator-signed distribution and hardware exclusivity policy (`metadata.distribution_policy`,
/// covered by RFC 8785 JCS `immutable_header_sha256` and signed by `creator_signature`).
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct DistributionPolicy {
    /// Permitted container protection profiles (`"open"`, `"device_allowlisted"`, `"enclave_sealed"`).
    /// When empty, all protection profiles are permitted.
    #[serde(default)]
    pub allowed_protection_profiles: Vec<DnamProtectionProfile>,
    /// Permitted OEM hardware vendor or `vendor:model_code` patterns (e.g., `"darkglass"`, `"darkglass:anagram_rk3582"`).
    /// When empty, all OEM vendors and hardware models are permitted.
    #[serde(default)]
    pub allowed_oem_vendors: Vec<String>,
}

impl DistributionPolicy {
    /// Returns `true` if `profile` is permitted by `allowed_protection_profiles` (empty means all profiles allowed).
    #[inline]
    pub fn is_profile_allowed(&self, profile: DnamProtectionProfile) -> bool {
        self.allowed_protection_profiles.is_empty()
            || self.allowed_protection_profiles.contains(&profile)
    }

    /// Returns `true` if `(oem_vendor, model_code)` is permitted by `allowed_oem_vendors`
    /// (empty means all OEM vendors and models are allowed).
    /// Supports both vendor-wide (`"darkglass"`) and model-specific (`"darkglass:anagram_rk3582"`) entries.
    pub fn is_oem_device_allowed(&self, oem_vendor: &str, model_code: &str) -> bool {
        if self.allowed_oem_vendors.is_empty() {
            return true;
        }
        for pattern in &self.allowed_oem_vendors {
            if let Some((pat_vendor, pat_model)) = pattern.split_once(':') {
                if pat_vendor.eq_ignore_ascii_case(oem_vendor)
                    && pat_model.eq_ignore_ascii_case(model_code)
                {
                    return true;
                }
            } else if pattern.eq_ignore_ascii_case(oem_vendor) {
                return true;
            }
        }
        false
    }
}

fn default_oem_sig_suite_id() -> u16 {
    SUITE_SIG_SLH_DSA_SHAKE_192S
}

fn default_kem_suite_id() -> u16 {
    SUITE_HPKE_MLKEM1024_P384_SHAKE256_CHACHA20POLY1305
}

fn default_composite_sig_suite_id() -> u16 {
    SUITE_SIG_MLDSA87_ECDSA_P384_SHA384
}

/// Factory-provisioned V3 OEM hardware attestation certificate binding a device's non-exportable
/// `1,665 B` hybrid `ML-KEM-1024 + P-384` recipient public key (`recipient_pubkey`) to the
/// manufacturer's pinned `48 B` `SLH-DSA-SHAKE-192s` root CA key (`oem_sig`, `16,224 B`).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct OemDeviceCertificate {
    /// OEM Root CA signature suite identifier (`SUITE_SIG_SLH_DSA_SHAKE_192S = 0x0001`).
    #[serde(default = "default_oem_sig_suite_id")]
    pub sig_suite_id: u16,
    /// Recipient HPKE KEM suite identifier (`SUITE_HPKE_MLKEM1024_P384_SHAKE256_CHACHA20POLY1305 = 0x0001`).
    #[serde(default = "default_kem_suite_id")]
    pub kem_suite_id: u16,
    /// OEM vendor identifier (e.g., `"darkglass"`).
    pub oem_vendor: String,
    /// Hardware model code (e.g., `"anagram_rk3582"`).
    pub model_code: String,
    /// 16-byte (`32` lowercase hex chars) hardware `device_id_hash`.
    pub device_id_hash: String,
    /// `1,665 B` (`3,330` hex chars) hybrid `ML-KEM-1024 ek || P-384 uncompressed` recipient public key.
    pub recipient_pubkey: String,
    /// Optional V3 attestation assurance level (`1 = remote_ota`, `2 = factory_hsm`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub assurance: Option<u8>,
    /// Optional V3 hex SHA-256 digest of the OEM attestation policy (`32 B` = 64 hex chars).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub attestation_policy_sha256: Option<String>,
    /// Optional V3 hex SHA-256 digest of the OEM attestation evidence (`32 B` = 64 hex chars).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub attestation_evidence_sha256: Option<String>,
    /// `16,224 B` (`32,448` lowercase hex chars) `SLH-DSA-SHAKE-192s` OEM factory attestation signature.
    pub oem_sig: String,
}

/// Content-addressable dataset and recipe provenance.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct DatasetProvenance {
    /// SHA-256 hex digest over sorted `(stem_id, input_pcm_sha256, target_pcm_sha256, controls_meta)`.
    #[serde(default)]
    pub dataset_manifest_sha256: String,
    /// Optional SHA-256 hex digest of the training recipe.
    #[serde(default)]
    pub config_recipe_sha256: Option<String>,
    /// Total training epochs completed.
    #[serde(default)]
    pub epochs_trained: u32,
}

/// Split-payload suite-agile post-quantum signature envelope (`HAS_SIGNATURES` bit 10).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ModelSignatures {
    /// Hex SHA-256 digest of the RFC 8785 JCS canonical JSON header excluding mutable fields.
    pub immutable_header_sha256: String,
    /// Hex SHA-256 digest of the creator's un-watermarked master `Arena 0..3`.
    pub master_arena_sha256: String,
    /// Optional cumulative hex SHA-256 digests `[lite, full, pro, ultra]` enabling zero-re-signing tier stripping.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tier_arena_sha256: Option<[String; 4]>,
    /// Creator's offline RFC 10073 composite signature over `immutable_header_sha256 || master_arena_sha256` (and `tier_arena_sha256` when present).
    pub creator_signature: CreatorSignature,
    /// Optional marketplace counter-signature binding `master_arena_sha256 -> buyer_arena_sha256`.
    #[serde(default)]
    pub marketplace_receipt: Option<MarketplaceReceipt>,
}

/// Creator's suite-agile RFC 10073 `ML-DSA-87 + ECDSA-P384` composite signature block.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct CreatorSignature {
    /// Creator identifier or `did:web` URI.
    pub signer_id: String,
    /// Signature suite identifier (`SUITE_SIG_MLDSA87_ECDSA_P384_SHA384 = 0x0002`).
    #[serde(default = "default_composite_sig_suite_id")]
    pub sig_suite_id: u16,
    /// `2,689 B` (`5,378` lowercase hex chars) composite `ML-DSA-87 || P-384` public key.
    pub pubkey: String,
    /// `4,723 B` (`9,446` lowercase hex chars) composite `ML-DSA-87 || canonical low-S P-384` signature.
    pub sig: String,
}

/// Marketplace download receipt (`< 0.1 ms` edge personalization & OEM hardware authorization).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct MarketplaceReceipt {
    /// Marketplace domain identifier (e.g., `"dnam.store"`).
    pub marketplace_id: String,
    /// Unique UUIDv7 license identifier.
    pub license_id: String,
    /// Hex SHA-256 digest of the buyer account identity.
    pub buyer_hash: String,
    /// License tier (e.g., `"personal"`, `"commercial"`, `"oem_bundle"`).
    pub license_tier: String,
    /// ISO-8601 UTC timestamp of receipt issuance.
    pub issued_at: String,
    /// Hex SHA-256 digest of the personalized buyer `Arena 0..3` (pre-encryption).
    pub buyer_arena_sha256: String,
    /// Optional cumulative hex SHA-256 digests `[lite, full, pro, ultra]` of the buyer's watermarked arena.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub buyer_tier_arena_sha256: Option<[String; 4]>,
    /// Arena encryption mode: `"none"` (`ENCRYPTED_ARENA = 0`) or `"mlkem1024_p384_chacha20_arena"` (`ENCRYPTED_ARENA = 1`).
    #[serde(default = "default_encryption_mode")]
    pub encryption_mode: String,
    /// Hybrid HPKE KEM suite identifier (`Some(0x0001)`) when `encryption_mode == "mlkem1024_p384_chacha20_arena"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kem_suite_id: Option<u16>,
    /// 96-bit (`12 B`, 24 hex chars) ChaCha20 nonce when `encryption_mode == "mlkem1024_p384_chacha20_arena"`.
    #[serde(default)]
    pub arena_nonce_96: Option<String>,
    /// Authorized OEM hardware devices and optional HPKE-wrapped Content Encryption Keys (`device_hpke_enc`, `wrapped_cek`).
    #[serde(default)]
    pub authorized_devices: Vec<AuthorizedDevice>,
    /// Optional multi-creator royalty split records (`sum(share_bps) == 10000`).
    #[serde(default)]
    pub royalty_splits: Vec<RoyaltySplit>,
    /// Signature suite identifier (`SUITE_SIG_MLDSA87_ECDSA_P384_SHA384 = 0x0002`).
    #[serde(default = "default_composite_sig_suite_id")]
    pub sig_suite_id: u16,
    /// `4,723 B` (`9,446` lowercase hex chars) composite marketplace signature.
    pub receipt_sig: String,
}

fn default_encryption_mode() -> String {
    "none".to_string()
}

/// Authorized hardware device record inside `marketplace_receipt.authorized_devices`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct AuthorizedDevice {
    /// OEM vendor identifier (e.g., `"darkglass"`, `"apple"`, `"microsoft"`).
    pub oem_vendor: String,
    /// Hardware model code (e.g., `"anagram_rk3582"`, `"mac_secure_enclave"`, `"tpm2_pcr07"`).
    pub model_code: String,
    /// Hex digest of the hardware device unique identifier.
    pub device_id_hash: String,
    /// Optional `1,665 B` (`3,330` hex chars) per-device hybrid `ML-KEM-1024 ct || P-384 eph pk` HPKE `enc` share.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub device_hpke_enc: Option<String>,
    /// Optional 48-byte (`96` hex chars) `ChaCha20-Poly1305` wrapped CEK (`32 B` ciphertext + `16 B` tag).
    #[serde(default)]
    pub wrapped_cek: Option<String>,
}

/// Multi-creator royalty split entry (`10000 bps = 100.00%`).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RoyaltySplit {
    /// Recipient identifier or `did:web` URI.
    pub recipient_id: String,
    /// Creator role (e.g., `"amp_capture"`, `"ir_cabinet"`, `"preset_designer"`).
    pub role: String,
    /// Share in basis points (`0..=10000`).
    pub share_bps: u16,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_protection_profiles_and_distribution_policy() {
        for profile in [
            DnamProtectionProfile::Open,
            DnamProtectionProfile::DeviceAllowlisted,
            DnamProtectionProfile::EnclaveSealed,
        ] {
            let s = profile.as_str();
            assert_eq!(DnamProtectionProfile::from_str_name(s).unwrap(), profile);
        }
        assert!(DnamProtectionProfile::from_str_name("invalid").is_err());

        // Empty policy allows everything
        let empty_policy = DistributionPolicy::default();
        assert!(empty_policy.is_profile_allowed(DnamProtectionProfile::Open));
        assert!(empty_policy.is_profile_allowed(DnamProtectionProfile::EnclaveSealed));
        assert!(empty_policy.is_oem_device_allowed("any_vendor", "any_model"));

        // Restricted policy
        let policy = DistributionPolicy {
            allowed_protection_profiles: alloc::vec![DnamProtectionProfile::DeviceAllowlisted],
            allowed_oem_vendors: alloc::vec![
                "darkglass".to_string(),
                "neural:quad_cortex".to_string(),
            ],
        };
        assert!(!policy.is_profile_allowed(DnamProtectionProfile::Open));
        assert!(policy.is_profile_allowed(DnamProtectionProfile::DeviceAllowlisted));

        assert!(policy.is_oem_device_allowed("Darkglass", "rk3582"));
        assert!(policy.is_oem_device_allowed("neural", "quad_cortex"));
        assert!(!policy.is_oem_device_allowed("neural", "other_device"));
        assert!(!policy.is_oem_device_allowed("other_vendor", "model"));

        assert_eq!(default_encryption_mode(), "none");
        assert_eq!(default_oem_sig_suite_id(), SUITE_SIG_SLH_DSA_SHAKE_192S);
        assert_eq!(
            default_kem_suite_id(),
            SUITE_HPKE_MLKEM1024_P384_SHAKE256_CHACHA20POLY1305
        );
        assert_eq!(
            default_composite_sig_suite_id(),
            SUITE_SIG_MLDSA87_ECDSA_P384_SHA384
        );
    }
}
