//! Pluggable suite-agile post-quantum cryptographic and hardware-enclave provider traits and
//! implementations (`ADR-0031`, `ref[sec.sig.suite-agile-pqc]`).

use alloc::string::String;
#[cfg(feature = "crypto")]
use alloc::string::ToString;
use alloc::vec::Vec;
use zeroize::Zeroizing;

#[cfg(feature = "crypto")]
use super::pqc::{
    HYBRID_KEM_ENC_BYTES, SUITE_HPKE_MLKEM1024_P384_SHAKE256_CHACHA20POLY1305,
    SUITE_SIG_MLDSA87_ECDSA_P384_SHA384, SUITE_SIG_SLH_DSA_SHAKE_192S, composite_pubkey_from_seed,
    composite_sign_from_seed, composite_verify, decode_hex_vec, hpke_open_cek_pq, hpke_seal_cek_pq,
    hybrid_kem_pubkey_from_seed, slh_dsa_192s_pubkey_from_seed, slh_dsa_192s_sign_from_seed,
    slh_dsa_192s_verify,
};
#[cfg(feature = "crypto")]
use super::sha256::{decode_hex_array, encode_hex};
#[cfg(feature = "crypto")]
use crate::schema::OemDeviceCertificate;
use crate::schema::{AuthorizedDevice, DnamError, MarketplaceReceipt};

/// Provenance verification status returned when loading a `.dnam` container.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VerificationStatus {
    /// Local / community model without signatures (`HAS_SIGNATURES == 0`).
    Unsigned,
    /// Creator-signed model verified against `creator_signature` (`HAS_SIGNATURES == 1`, no `marketplace_receipt`).
    CreatorVerified {
        /// Creator identifier (`signer_id`).
        signer_id: String,
        /// Verified signature suite identifier (`SUITE_SIG_MLDSA87_ECDSA_P384_SHA384 = 0x0002`).
        sig_suite_id: u16,
        /// Verified suite-agile creator public key bytes (`2,689 B` for `0x0002`).
        pubkey: Vec<u8>,
    },
    /// Commercial marketplace model verified against both `creator_signature` and `marketplace_receipt`.
    MarketplaceVerified {
        /// Creator identifier (`signer_id`).
        signer_id: String,
        /// Marketplace domain (`marketplace_id`).
        marketplace_id: String,
        /// Unique license UUID (`license_id`).
        license_id: String,
        /// License tier (`"free"`, `"personal"`, `"commercial_studio"`, `"oem_bundle"`).
        license_tier: String,
    },
}

/// Pluggable suite-agile PQC cryptographic and hardware-enclave provider trait (`#![no_std]`).
///
/// Unifies:
/// - Built-in `#![no_std]` pure-Rust verification (`RustCryptoProvider`),
/// - Embedded Rockchip RK3582 `OTP` + ARM TrustZone `OP-TEE` (`Darkglass Anagram`),
/// - Desktop/mobile DAW plugins (`Apple Secure Enclave` `SEP` & Windows/Linux `TPM 2.0`).
pub trait CryptoProvider {
    /// Verifies a suite-agile signature (`sig_suite_id`: `0x0001` `SLH-DSA-SHAKE-192s`,
    /// `0x0002` IETF RFC 10073 `ML-DSA-87 + canonical low-S ECDSA-P384`) over `message`.
    fn verify_signature(
        &self,
        sig_suite_id: u16,
        pubkey: &[u8],
        message: &[u8],
        signature: &[u8],
    ) -> Result<(), DnamError>;

    /// Unwraps the 32-byte Content Encryption Key (`CEK`) for an authorized hardware device
    /// inside the platform's secure enclave (`OP-TEE`, `SEP`, `TPM 2.0`, or software hybrid
    /// `ML-KEM-1024 + P-384`), returning a [`Zeroizing`] buffer that wipes stack memory on drop.
    fn unwrap_device_cek(
        &self,
        receipt: &MarketplaceReceipt,
        device: &AuthorizedDevice,
    ) -> Result<Zeroizing<[u8; 32]>, DnamError>;

    /// Unwraps a 48-byte `wrapped_cek` from a suite-agile HPKE slot
    /// (`kem_suite_id = 0x0001`, `enc[1665] || wrapped_cek_and_tag[48]`) bound to `info` and `aad`.
    fn hpke_open_slot_cek(
        &self,
        _kem_suite_id: u16,
        _enc: &[u8],
        _info: &[u8],
        _aad: &[u8],
        _wrapped_cek_and_tag: &[u8; 48],
    ) -> Result<Zeroizing<[u8; 32]>, DnamError> {
        Err(DnamError::EncryptedArenaRequiresDeviceKey)
    }

    /// Decrypts and verifies a `ChaCha20-Poly1305` AEAD record (`ct || tag`).
    fn aead_chacha20poly1305_open(
        &self,
        _key: &[u8; 32],
        _nonce: &[u8; 12],
        _aad: &[u8],
        _ciphertext_and_tag: &[u8],
    ) -> Result<Vec<u8>, DnamError> {
        Err(DnamError::CryptoVerificationFailed(
            "ChaCha20-Poly1305 AEAD requires the 'crypto' feature or a custom CryptoProvider",
        ))
    }

    /// Optional local device hybrid `ML-KEM-1024 + P-384` recipient public key (`1,665 B`) for
    /// matching HPKE recipient slots.
    fn device_pubkey_hpke(&self) -> Option<Vec<u8>> {
        None
    }

    /// Optional local hardware `device_id_hash` for automatic selection in `receipt.authorized_devices`.
    fn local_device_id_hash(&self) -> Option<&str> {
        None
    }

    /// Optional pinned marketplace RFC 10073 composite public key (`2,689 B`).
    fn marketplace_pubkey(&self) -> Option<&[u8]> {
        None
    }
}

impl<T: CryptoProvider + ?Sized> CryptoProvider for &T {
    #[inline]
    fn verify_signature(
        &self,
        sig_suite_id: u16,
        pubkey: &[u8],
        message: &[u8],
        signature: &[u8],
    ) -> Result<(), DnamError> {
        (**self).verify_signature(sig_suite_id, pubkey, message, signature)
    }

    #[inline]
    fn unwrap_device_cek(
        &self,
        receipt: &MarketplaceReceipt,
        device: &AuthorizedDevice,
    ) -> Result<Zeroizing<[u8; 32]>, DnamError> {
        (**self).unwrap_device_cek(receipt, device)
    }

    #[inline]
    fn hpke_open_slot_cek(
        &self,
        kem_suite_id: u16,
        enc: &[u8],
        info: &[u8],
        aad: &[u8],
        wrapped_cek_and_tag: &[u8; 48],
    ) -> Result<Zeroizing<[u8; 32]>, DnamError> {
        (**self).hpke_open_slot_cek(kem_suite_id, enc, info, aad, wrapped_cek_and_tag)
    }

    #[inline]
    fn aead_chacha20poly1305_open(
        &self,
        key: &[u8; 32],
        nonce: &[u8; 12],
        aad: &[u8],
        ciphertext_and_tag: &[u8],
    ) -> Result<Vec<u8>, DnamError> {
        (**self).aead_chacha20poly1305_open(key, nonce, aad, ciphertext_and_tag)
    }

    #[inline]
    fn device_pubkey_hpke(&self) -> Option<Vec<u8>> {
        (**self).device_pubkey_hpke()
    }

    #[inline]
    fn local_device_id_hash(&self) -> Option<&str> {
        (**self).local_device_id_hash()
    }

    #[inline]
    fn marketplace_pubkey(&self) -> Option<&[u8]> {
        (**self).marketplace_pubkey()
    }
}

/// Minimal fallback provider for `--no-default-features` builds that only load open (`ENCRYPTED_ARENA = 0`, `Unsigned`) models.
#[derive(Debug, Default, Clone, Copy)]
pub struct OpenArenaCryptoProvider;

impl CryptoProvider for OpenArenaCryptoProvider {
    fn verify_signature(
        &self,
        _sig_suite_id: u16,
        _pubkey: &[u8],
        _message: &[u8],
        _signature: &[u8],
    ) -> Result<(), DnamError> {
        Err(DnamError::CryptoVerificationFailed(
            "PQC signature verification requires the 'crypto' feature or a custom CryptoProvider",
        ))
    }

    fn unwrap_device_cek(
        &self,
        _receipt: &MarketplaceReceipt,
        _device: &AuthorizedDevice,
    ) -> Result<Zeroizing<[u8; 32]>, DnamError> {
        Err(DnamError::EncryptedArenaRequiresDeviceKey)
    }
}

/// Built-in `#![no_std]` pure-Rust RustCrypto PQC provider (`ml-kem`, `ml-dsa`, `slh-dsa`, `p384`,
/// `sha3`, `shake`, `sha2`, `chacha20poly1305`).
#[cfg(feature = "crypto")]
#[derive(Clone, Default)]
pub struct RustCryptoProvider {
    /// Optional local device identifier hash (`16 B` = 32 hex chars).
    device_id_hash: Option<String>,
    /// Optional local `32 B` hybrid `ML-KEM-1024 + P-384` device seed (zeroized on drop).
    device_seed_hpke: Option<Zeroizing<[u8; 32]>>,
    /// Optional pinned RFC 10073 composite marketplace public key (`2,689 B`).
    trusted_marketplace_pubkey: Option<Vec<u8>>,
}

#[cfg(feature = "crypto")]
impl core::fmt::Debug for RustCryptoProvider {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("RustCryptoProvider")
            .field("device_id_hash", &self.device_id_hash)
            .field("has_device_seed_hpke", &self.device_seed_hpke.is_some())
            .field(
                "trusted_marketplace_pubkey_len",
                &self.trusted_marketplace_pubkey.as_ref().map(Vec::len),
            )
            .finish()
    }
}

#[cfg(feature = "crypto")]
impl RustCryptoProvider {
    /// Creates a default `RustCryptoProvider` for open (`ENCRYPTED_ARENA = 0`) and signed `.dnam` models.
    #[inline]
    pub const fn new() -> Self {
        Self {
            device_id_hash: None,
            device_seed_hpke: None,
            trusted_marketplace_pubkey: None,
        }
    }

    /// Configures a local `32 B` hybrid `ML-KEM-1024 + P-384` device seed and `device_id_hash`
    /// for unwrapping `ENCRYPTED_ARENA = 1` and `.dnam-seal` models.
    #[inline]
    pub fn with_device_key(
        mut self,
        device_id_hash: impl Into<String>,
        device_seed_32: [u8; 32],
    ) -> Self {
        self.device_id_hash = Some(device_id_hash.into());
        self.device_seed_hpke = Some(Zeroizing::new(device_seed_32));
        self
    }

    /// Configures a pinned marketplace RFC 10073 composite public key (`2,689 B`).
    #[inline]
    pub fn with_marketplace_pubkey(mut self, pubkey: impl Into<Vec<u8>>) -> Self {
        self.trusted_marketplace_pubkey = Some(pubkey.into());
        self
    }

    /// Derives the `2,689 B` RFC 10073 `ML-DSA-87 + P-384` composite public key from a `32 B` seed.
    #[inline]
    pub fn composite_pubkey_from_seed(seed_32: &[u8; 32]) -> Result<Vec<u8>, DnamError> {
        composite_pubkey_from_seed(seed_32)
    }

    /// Signs `message` using a `32 B` seed under RFC 10073 `ML-DSA-87 + canonical low-S ECDSA-P384`,
    /// returning the `4,723 B` composite signature.
    #[inline]
    pub fn composite_sign(seed_32: &[u8; 32], message: &[u8]) -> Result<Vec<u8>, DnamError> {
        composite_sign_from_seed(seed_32, message)
    }

    /// Derives the `48 B` `SLH-DSA-SHAKE-192s` OEM Root CA public key from a `32 B` seed.
    #[inline]
    pub fn slh_dsa_192s_pubkey_from_seed(seed_32: &[u8; 32]) -> Vec<u8> {
        slh_dsa_192s_pubkey_from_seed(seed_32).to_vec()
    }

    /// Signs `message` using a `32 B` OEM Root CA seed under `SLH-DSA-SHAKE-192s` (`16,224 B`).
    #[inline]
    pub fn slh_dsa_192s_sign(seed_32: &[u8; 32], message: &[u8]) -> Vec<u8> {
        slh_dsa_192s_sign_from_seed(seed_32, message)
    }

    /// Derives the `1,665 B` hybrid `ML-KEM-1024 + P-384` device public key from a `32 B` device seed.
    #[inline]
    pub fn hybrid_kem_pubkey_from_seed(device_seed_32: &[u8; 32]) -> Result<Vec<u8>, DnamError> {
        hybrid_kem_pubkey_from_seed(device_seed_32)
    }

    /// Signs a factory-provisioned V3 [`OemDeviceCertificate`] (`"DNAM-OEM-DEVICE-CERT-V3"`)
    /// binding a device's `1,665 B` `ML-KEM-1024 + P-384` recipient public key to the OEM's
    /// `SLH-DSA-SHAKE-192s` root key.
    pub fn sign_oem_device_certificate(
        oem_seed_slh_dsa: &[u8; 32],
        oem_vendor: &str,
        model_code: &str,
        device_id_hash: &str,
        recipient_pubkey: &[u8],
    ) -> Result<OemDeviceCertificate, DnamError> {
        Self::sign_oem_device_certificate_v3(
            oem_seed_slh_dsa,
            oem_vendor,
            model_code,
            device_id_hash,
            recipient_pubkey,
            1,
            &[0u8; 32],
            &[0u8; 32],
        )
    }

    /// Signs a factory-provisioned V3 [`OemDeviceCertificate`] (`"DNAM-OEM-DEVICE-CERT-V3"`) with
    /// explicit hardware attestation `assurance`, `attestation_policy_sha256`, and
    /// `attestation_evidence_sha256`.
    #[allow(clippy::too_many_arguments)]
    pub fn sign_oem_device_certificate_v3(
        oem_seed_slh_dsa: &[u8; 32],
        oem_vendor: &str,
        model_code: &str,
        device_id_hash: &str,
        recipient_pubkey: &[u8],
        assurance: u8,
        attestation_policy_sha256: &[u8; 32],
        attestation_evidence_sha256: &[u8; 32],
    ) -> Result<OemDeviceCertificate, DnamError> {
        let raw_id = decode_hex_array::<16>(device_id_hash)?;
        let normalized_id = encode_hex(&raw_id);
        let issuer_pk = Self::slh_dsa_192s_pubkey_from_seed(oem_seed_slh_dsa);
        let msg = super::security::build_oem_cert_v3_signing_message(
            SUITE_SIG_SLH_DSA_SHAKE_192S,
            SUITE_HPKE_MLKEM1024_P384_SHAKE256_CHACHA20POLY1305,
            oem_vendor,
            model_code,
            &raw_id,
            recipient_pubkey,
            &issuer_pk,
            assurance,
            attestation_policy_sha256,
            attestation_evidence_sha256,
        )?;
        let sig = Self::slh_dsa_192s_sign(oem_seed_slh_dsa, &msg);
        Ok(OemDeviceCertificate {
            sig_suite_id: SUITE_SIG_SLH_DSA_SHAKE_192S,
            kem_suite_id: SUITE_HPKE_MLKEM1024_P384_SHAKE256_CHACHA20POLY1305,
            oem_vendor: oem_vendor.to_string(),
            model_code: model_code.to_string(),
            device_id_hash: normalized_id,
            recipient_pubkey: encode_hex(recipient_pubkey),
            assurance: Some(assurance),
            attestation_policy_sha256: Some(encode_hex(attestation_policy_sha256)),
            attestation_evidence_sha256: Some(encode_hex(attestation_evidence_sha256)),
            oem_sig: encode_hex(&sig),
        })
    }

    /// Hybrid `ML-KEM-1024 + P-384` + `SHAKE256` + `ChaCha20-Poly1305` CEK wrapping for Path 1
    /// `DeviceAllowlisted` receipts, returning `(device_hpke_enc[1665], wrapped_cek[48])`.
    pub fn wrap_device_cek(
        ephemeral_seed_32: &[u8; 32],
        device_recipient_pubkey: &[u8],
        device_id_hash: &str,
        cek: &[u8; 32],
    ) -> Result<(Vec<u8>, [u8; 48]), DnamError> {
        hpke_seal_cek_pq(
            ephemeral_seed_32,
            device_recipient_pubkey,
            b"dnam-hpke-cek-v2",
            device_id_hash.as_bytes(),
            cek,
        )
    }
}

#[cfg(feature = "crypto")]
impl CryptoProvider for RustCryptoProvider {
    fn verify_signature(
        &self,
        sig_suite_id: u16,
        pubkey: &[u8],
        message: &[u8],
        signature: &[u8],
    ) -> Result<(), DnamError> {
        match sig_suite_id {
            SUITE_SIG_SLH_DSA_SHAKE_192S => slh_dsa_192s_verify(pubkey, message, signature),
            SUITE_SIG_MLDSA87_ECDSA_P384_SHA384 => composite_verify(pubkey, message, signature),
            _ => Err(DnamError::CryptoVerificationFailed(
                "unsupported signature sig_suite_id",
            )),
        }
    }

    fn unwrap_device_cek(
        &self,
        receipt: &MarketplaceReceipt,
        device: &AuthorizedDevice,
    ) -> Result<Zeroizing<[u8; 32]>, DnamError> {
        let dsk_seed = self
            .device_seed_hpke
            .as_ref()
            .ok_or(DnamError::EncryptedArenaRequiresDeviceKey)?;
        let kem_suite_id = receipt
            .kem_suite_id
            .unwrap_or(SUITE_HPKE_MLKEM1024_P384_SHAKE256_CHACHA20POLY1305);
        if kem_suite_id != SUITE_HPKE_MLKEM1024_P384_SHAKE256_CHACHA20POLY1305 {
            return Err(DnamError::CryptoVerificationFailed(
                "unsupported kem_suite_id in MarketplaceReceipt",
            ));
        }
        let enc_hex =
            device
                .device_hpke_enc
                .as_ref()
                .ok_or(DnamError::CryptoVerificationFailed(
                    "missing device_hpke_enc for authorized device",
                ))?;
        let enc_bytes = decode_hex_vec(enc_hex, HYBRID_KEM_ENC_BYTES)?;
        let wrapped_hex =
            device
                .wrapped_cek
                .as_ref()
                .ok_or(DnamError::CryptoVerificationFailed(
                    "missing wrapped_cek for authorized device",
                ))?;
        let wrapped_bytes = decode_hex_array::<48>(wrapped_hex)?;

        hpke_open_cek_pq(
            dsk_seed,
            &enc_bytes,
            b"dnam-hpke-cek-v2",
            device.device_id_hash.as_bytes(),
            &wrapped_bytes,
        )
    }

    fn hpke_open_slot_cek(
        &self,
        kem_suite_id: u16,
        enc: &[u8],
        info: &[u8],
        aad: &[u8],
        wrapped_cek_and_tag: &[u8; 48],
    ) -> Result<Zeroizing<[u8; 32]>, DnamError> {
        let dsk_seed = self
            .device_seed_hpke
            .as_ref()
            .ok_or(DnamError::EncryptedArenaRequiresDeviceKey)?;
        super::seal::hpke_base::hpke_open_cek_base(
            kem_suite_id,
            dsk_seed,
            enc,
            info,
            aad,
            wrapped_cek_and_tag,
        )
    }

    fn aead_chacha20poly1305_open(
        &self,
        key: &[u8; 32],
        nonce: &[u8; 12],
        aad: &[u8],
        ciphertext_and_tag: &[u8],
    ) -> Result<Vec<u8>, DnamError> {
        super::seal::hpke_base::aead_open_record(key, nonce, aad, ciphertext_and_tag)
    }

    fn device_pubkey_hpke(&self) -> Option<Vec<u8>> {
        self.device_seed_hpke
            .as_ref()
            .and_then(|seed| Self::hybrid_kem_pubkey_from_seed(seed).ok())
    }

    fn local_device_id_hash(&self) -> Option<&str> {
        self.device_id_hash.as_deref()
    }

    fn marketplace_pubkey(&self) -> Option<&[u8]> {
        self.trusted_marketplace_pubkey.as_deref()
    }
}

/// Default cryptographic provider type alias (`RustCryptoProvider` when `crypto` is enabled,
/// or `OpenArenaCryptoProvider` when built with `--no-default-features`).
#[cfg(feature = "crypto")]
pub type DefaultCryptoProvider = RustCryptoProvider;

/// Default cryptographic provider type alias when `crypto` is disabled.
#[cfg(not(feature = "crypto"))]
pub type DefaultCryptoProvider = OpenArenaCryptoProvider;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_open_arena_crypto_provider_and_debug() {
        let open = OpenArenaCryptoProvider;
        assert!(open.local_device_id_hash().is_none());
        assert!(open.marketplace_pubkey().is_none());
        assert!(open.device_pubkey_hpke().is_none());
        assert!(open.verify_signature(0x0002, &[], b"msg", &[]).is_err());
        assert!(
            open.aead_chacha20poly1305_open(&[0u8; 32], &[0u8; 12], b"", &[0u8; 16])
                .is_err()
        );

        let dummy_dev = AuthorizedDevice {
            oem_vendor: String::from("darkglass"),
            model_code: String::from("anagram_v1"),
            device_id_hash: String::from("0011"),
            device_hpke_enc: None,
            wrapped_cek: None,
        };
        let dummy_rcpt = MarketplaceReceipt {
            marketplace_id: String::from("tone.dnam.audio"),
            license_id: String::from("lic-1"),
            buyer_hash: String::from("00"),
            license_tier: String::from("personal"),
            issued_at: String::from("2026-10-23T00:00:00Z"),
            buyer_arena_sha256: String::from("00"),
            buyer_tier_arena_sha256: None,
            encryption_mode: String::from("none"),
            kem_suite_id: None,
            arena_nonce_96: None,
            authorized_devices: alloc::vec![],
            royalty_splits: alloc::vec![],
            sig_suite_id: 2,
            receipt_sig: String::from("00"),
        };
        assert_eq!(
            open.unwrap_device_cek(&dummy_rcpt, &dummy_dev),
            Err(DnamError::EncryptedArenaRequiresDeviceKey)
        );
        assert_eq!(
            open.hpke_open_slot_cek(1, &[0u8; 32], b"info", b"aad", &[0u8; 48]),
            Err(DnamError::EncryptedArenaRequiresDeviceKey)
        );

        #[cfg(feature = "crypto")]
        {
            let mp_pk = RustCryptoProvider::composite_pubkey_from_seed(&[9u8; 32]).unwrap();
            let prov = RustCryptoProvider::new()
                .with_device_key("dev1", [7u8; 32])
                .with_marketplace_pubkey(mp_pk.clone());
            let dbg = alloc::format!("{prov:?}");
            assert!(dbg.contains("RustCryptoProvider"));
            assert_eq!(prov.local_device_id_hash(), Some("dev1"));
            assert_eq!(prov.marketplace_pubkey(), Some(mp_pk.as_slice()));

            // Verify RFC 10073 composite key derivation, signing, and verification roundtrip
            let seed = [0x5Au8; 32];
            let pubkey = RustCryptoProvider::composite_pubkey_from_seed(&seed).unwrap();
            let message = b"dnam-creator-signature-test-payload";
            let sig = RustCryptoProvider::composite_sign(&seed, message).unwrap();
            assert!(
                prov.verify_signature(SUITE_SIG_MLDSA87_ECDSA_P384_SHA384, &pubkey, message, &sig)
                    .is_ok()
            );

            let mut tampered_sig = sig;
            tampered_sig[0] ^= 0xFF;
            assert!(
                prov.verify_signature(
                    SUITE_SIG_MLDSA87_ECDSA_P384_SHA384,
                    &pubkey,
                    message,
                    &tampered_sig,
                )
                .is_err()
            );
            assert!(
                prov.verify_signature(0xFFFF, &pubkey, message, &tampered_sig)
                    .is_err()
            );
        }
    }

    #[cfg(feature = "crypto")]
    #[test]
    fn test_ref_provider_aead_and_unwrap_device_cek_edges() {
        fn call_ref<P: CryptoProvider>(p: P, dev_pk: &[u8]) {
            assert_eq!(p.device_pubkey_hpke().as_deref(), Some(dev_pk));
            assert!(
                p.aead_chacha20poly1305_open(&[0u8; 32], &[0u8; 12], b"", &[0u8; 16])
                    .is_err()
            );
        }
        let dev_seed = [9u8; 32];
        let dev_pk = RustCryptoProvider::hybrid_kem_pubkey_from_seed(&dev_seed).unwrap();
        let dev_id = encode_hex(&[3u8; 16]);
        let mp_pk = RustCryptoProvider::composite_pubkey_from_seed(&[4u8; 32]).unwrap();
        let prov = RustCryptoProvider::new()
            .with_device_key(dev_id.clone(), dev_seed)
            .with_marketplace_pubkey(mp_pk);
        call_ref(&prov, &dev_pk);

        let cek = [0x5Au8; 32];
        let (enc, wrapped) =
            RustCryptoProvider::wrap_device_cek(&[11u8; 32], &dev_pk, &dev_id, &cek).unwrap();
        let dev = AuthorizedDevice {
            oem_vendor: String::from("darkglass"),
            model_code: String::from("anagram_rk3582"),
            device_id_hash: dev_id.clone(),
            device_hpke_enc: Some(encode_hex(&enc)),
            wrapped_cek: Some(encode_hex(&wrapped)),
        };
        let rcpt = MarketplaceReceipt {
            marketplace_id: String::from("dnam.store"),
            license_id: String::from("lic"),
            buyer_hash: String::from("00"),
            license_tier: String::from("personal"),
            issued_at: String::from("2026-10-23T00:00:00Z"),
            buyer_arena_sha256: String::from("00"),
            buyer_tier_arena_sha256: None,
            encryption_mode: String::from("mlkem1024_p384_chacha20_arena"),
            kem_suite_id: Some(SUITE_HPKE_MLKEM1024_P384_SHAKE256_CHACHA20POLY1305),
            arena_nonce_96: Some(encode_hex(&[1u8; 12])),
            authorized_devices: alloc::vec![dev.clone()],
            royalty_splits: alloc::vec![],
            sig_suite_id: SUITE_SIG_MLDSA87_ECDSA_P384_SHA384,
            receipt_sig: String::from("00"),
        };
        let prov_ref: &RustCryptoProvider = &prov;
        assert_eq!(*prov_ref.unwrap_device_cek(&rcpt, &dev).unwrap(), cek);

        // Missing key, unsupported suite, missing enc/wrapped_cek, and tampered tag fail closed
        assert!(
            RustCryptoProvider::new()
                .unwrap_device_cek(&rcpt, &dev)
                .is_err()
        );
        let mut bad_suite = rcpt.clone();
        bad_suite.kem_suite_id = Some(0x9999);
        assert!(prov.unwrap_device_cek(&bad_suite, &dev).is_err());

        let mut no_enc = dev.clone();
        no_enc.device_hpke_enc = None;
        assert!(prov.unwrap_device_cek(&rcpt, &no_enc).is_err());

        let mut no_wrapped = dev.clone();
        no_wrapped.wrapped_cek = None;
        assert!(prov.unwrap_device_cek(&rcpt, &no_wrapped).is_err());

        let mut bad_wrapped = wrapped;
        bad_wrapped[0] ^= 0xFF;
        let mut tampered_dev = dev;
        tampered_dev.wrapped_cek = Some(encode_hex(&bad_wrapped));
        assert!(prov.unwrap_device_cek(&rcpt, &tampered_dev).is_err());
    }
}
