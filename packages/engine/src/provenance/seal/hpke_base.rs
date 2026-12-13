//! Hybrid `ML-KEM-1024 + ECDH-P384` + `SHAKE256` HPKE (`SUITE_HPKE_MLKEM1024_P384_SHAKE256_CHACHA20POLY1305`)
//! and `ChaCha20-Poly1305` record AEAD helpers (`#![forbid(unsafe_code)]`, `ref[sec.drm.hpke-record-encryption]`).

#[cfg(feature = "crypto")]
use alloc::vec::Vec;
#[cfg(feature = "crypto")]
use chacha20poly1305::aead::{Aead, Payload};
#[cfg(feature = "crypto")]
use chacha20poly1305::{ChaCha20Poly1305, KeyInit, Nonce};
#[cfg(feature = "crypto")]
use zeroize::Zeroizing;

#[cfg(feature = "crypto")]
use crate::provenance::pqc::{
    SUITE_HPKE_MLKEM1024_P384_SHAKE256_CHACHA20POLY1305, hpke_open_cek_pq, hpke_seal_cek_pq,
};
#[cfg(feature = "crypto")]
use crate::provenance::security::HpkeSlotEntry;
#[cfg(feature = "crypto")]
use crate::schema::DnamError;

/// Seals a `32 B` CEK via `SUITE_HPKE_MLKEM1024_P384_SHAKE256_CHACHA20POLY1305` (`0x0001`),
/// returning an [`HpkeSlotEntry`] (`enc[1665]`, `wrapped_cek_and_tag[48]`).
#[cfg(feature = "crypto")]
pub fn hpke_seal_cek_base(
    ephemeral_seed_32: &[u8; 32],
    recipient_pk: &[u8],
    info: &[u8],
    aad: &[u8],
    cek_32: &[u8; 32],
) -> Result<HpkeSlotEntry, DnamError> {
    let (enc, wrapped_cek_and_tag) =
        hpke_seal_cek_pq(ephemeral_seed_32, recipient_pk, info, aad, cek_32)?;
    Ok(HpkeSlotEntry {
        kem_suite_id: SUITE_HPKE_MLKEM1024_P384_SHAKE256_CHACHA20POLY1305,
        enc,
        wrapped_cek_and_tag,
    })
}

/// Opens a `48 B` wrapped CEK via `SUITE_HPKE_MLKEM1024_P384_SHAKE256_CHACHA20POLY1305` (`0x0001`),
/// failing closed on unknown `kem_suite_id`, tampered ML-KEM/P-384 shares, or AEAD tag mismatch.
#[cfg(feature = "crypto")]
pub fn hpke_open_cek_base(
    kem_suite_id: u16,
    device_seed_32: &[u8; 32],
    enc: &[u8],
    info: &[u8],
    aad: &[u8],
    wrapped_cek_and_tag: &[u8; 48],
) -> Result<Zeroizing<[u8; 32]>, DnamError> {
    if kem_suite_id != SUITE_HPKE_MLKEM1024_P384_SHAKE256_CHACHA20POLY1305 {
        return Err(DnamError::CryptoVerificationFailed(
            "unsupported HPKE kem_suite_id",
        ));
    }
    hpke_open_cek_pq(device_seed_32, enc, info, aad, wrapped_cek_and_tag)
}

/// Encrypts a plaintext record using `ChaCha20-Poly1305` (`ct || tag`, `+16 B`).
#[cfg(feature = "crypto")]
pub fn aead_seal_record(
    key: &[u8; 32],
    nonce: &[u8; 12],
    aad: &[u8],
    plaintext: &[u8],
) -> Result<Vec<u8>, DnamError> {
    let cipher = ChaCha20Poly1305::new(key.into());
    let nonce_arr = Nonce::from(*nonce);
    cipher
        .encrypt(
            &nonce_arr,
            Payload {
                msg: plaintext,
                aad,
            },
        )
        .map_err(|_| DnamError::CryptoVerificationFailed("ChaCha20-Poly1305 record seal failed"))
}

/// Decrypts and authenticates a `ChaCha20-Poly1305` record (`ct || tag`).
#[cfg(feature = "crypto")]
pub fn aead_open_record(
    key: &[u8; 32],
    nonce: &[u8; 12],
    aad: &[u8],
    ciphertext_and_tag: &[u8],
) -> Result<Vec<u8>, DnamError> {
    if ciphertext_and_tag.len() < 16 {
        return Err(DnamError::CryptoVerificationFailed(
            "truncated ChaCha20-Poly1305 ciphertext record",
        ));
    }
    let cipher = ChaCha20Poly1305::new(key.into());
    let nonce_arr = Nonce::from(*nonce);
    cipher
        .decrypt(
            &nonce_arr,
            Payload {
                msg: ciphertext_and_tag,
                aad,
            },
        )
        .map_err(|_| {
            DnamError::CryptoVerificationFailed(
                "ChaCha20-Poly1305 record authentication tag mismatch",
            )
        })
}

#[cfg(all(test, feature = "crypto"))]
mod tests {
    use super::*;
    use crate::provenance::pqc::{HYBRID_KEM_ENC_BYTES, hybrid_kem_pubkey_from_seed};

    #[test]
    fn test_pq_hpke_base_cek_roundtrip_and_tamper_rejection() {
        let dev_seed = [0x42u8; 32];
        let pk_r = hybrid_kem_pubkey_from_seed(&dev_seed).unwrap();
        let eph_seed = [0x24u8; 32];
        let cek = [0xA5u8; 32];

        let slot = hpke_seal_cek_base(&eph_seed, &pk_r, b"info-v2", b"aad-v2", &cek).unwrap();
        assert_eq!(slot.enc.len(), HYBRID_KEM_ENC_BYTES);
        let opened = hpke_open_cek_base(
            slot.kem_suite_id,
            &dev_seed,
            &slot.enc,
            b"info-v2",
            b"aad-v2",
            &slot.wrapped_cek_and_tag,
        )
        .unwrap();
        assert_eq!(*opened, cek);

        // Wrong suite_id, wrong info, wrong AAD, tampered tag, and malformed keys must fail closed
        assert!(
            hpke_open_cek_base(
                0xFFFF,
                &dev_seed,
                &slot.enc,
                b"info-v2",
                b"aad-v2",
                &slot.wrapped_cek_and_tag,
            )
            .is_err()
        );
        assert!(
            hpke_open_cek_base(
                slot.kem_suite_id,
                &dev_seed,
                &slot.enc,
                b"info-bad",
                b"aad-v2",
                &slot.wrapped_cek_and_tag,
            )
            .is_err()
        );
        assert!(
            hpke_open_cek_base(
                slot.kem_suite_id,
                &dev_seed,
                &slot.enc,
                b"info-v2",
                b"aad-bad",
                &slot.wrapped_cek_and_tag,
            )
            .is_err()
        );
        let mut tampered = slot.wrapped_cek_and_tag;
        tampered[47] ^= 1;
        assert!(
            hpke_open_cek_base(
                slot.kem_suite_id,
                &dev_seed,
                &slot.enc,
                b"info-v2",
                b"aad-v2",
                &tampered,
            )
            .is_err()
        );
        assert!(hpke_seal_cek_base(&eph_seed, &[0u8; 32], b"info", b"aad", &cek).is_err());

        let ct = aead_seal_record(&cek, &[0u8; 12], b"rec-aad", b"hello sona").unwrap();
        assert_eq!(
            aead_open_record(&cek, &[0u8; 12], b"rec-aad", &ct).unwrap(),
            b"hello sona"
        );
        assert!(aead_open_record(&cek, &[0u8; 12], b"bad-aad", &ct).is_err());
        assert!(aead_open_record(&cek, &[0u8; 12], b"rec-aad", &[0u8; 8]).is_err());
    }
}
