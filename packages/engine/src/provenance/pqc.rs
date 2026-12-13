//! Suite-Agile Pure-Rust Post-Quantum Cryptography (`ADR-0031`, `ref[sec.sig.suite-agile-pqc]`).
//!
//! Unifies the `#![forbid(unsafe_code)]`, `#![no_std]` + `alloc` + `wasm32-unknown-unknown`
//! RustCrypto post-quantum and P-384 suite with one canonical mandatory `v5.0` suite per role:
//! - **Pinned OEM Hardware Root CA (`0x0001`):** NIST FIPS 205 `SLH-DSA-SHAKE-192s` (`48 B` pk, `16,224 B` sig).
//! - **Creator, Marketplace & Vault (`0x0002`):** IETF RFC 10073 Composite `MLDSA87-ECDSA-P384-SHA384`
//!   (`2,689 B` pk = `2,592 B ML-DSA-87 || 97 B SEC1 P-384`; `4,723 B` canonical low-`S` composite sig).
//! - **Container & Enclave HPKE (`0x0001`):** `draft-ietf-hpke-pq` hybrid `ML-KEM-1024 + ECDH-P384`
//!   + `SHA3-256` / `SHAKE256` KDF + `ChaCha20-Poly1305` (`1,665 B` pk/enc, `48 B` wrapped CEK, `1,721 B`/slot).

#[cfg(feature = "crypto")]
pub mod composite_sig;
#[cfg(feature = "crypto")]
pub mod hybrid_kem;
#[cfg(feature = "crypto")]
pub mod slh_dsa_root;

#[cfg(feature = "crypto")]
pub use composite_sig::{
    composite_pubkey_from_seed, composite_sign_from_components_with_context,
    composite_sign_from_seed, composite_verify, composite_verify_with_context,
};
#[cfg(feature = "crypto")]
pub use hybrid_kem::{hpke_open_cek_pq, hpke_seal_cek_pq, hybrid_kem_pubkey_from_seed};
#[cfg(feature = "crypto")]
pub use slh_dsa_root::{
    slh_dsa_192s_pubkey_from_seed, slh_dsa_192s_sign_from_seed, slh_dsa_192s_verify,
};

use alloc::vec::Vec;

use crate::schema::DnamError;

/// Canonical `v5.0` OEM hardware root signature suite: NIST FIPS 205 `SLH-DSA-SHAKE-192s`.
pub const SUITE_SIG_SLH_DSA_SHAKE_192S: u16 = 0x0001;

/// Canonical `v5.0` creator, marketplace, and vault signature suite:
/// IETF RFC 10073 Composite `MLDSA87-ECDSA-P384-SHA384` (fail-closed, canonical low-`S`).
pub const SUITE_SIG_MLDSA87_ECDSA_P384_SHA384: u16 = 0x0002;

/// Canonical `v5.0` `.dnam-seal` (`DNSL`/`DNPL`/`DME1`) and `DeviceAllowlisted` HPKE suite:
/// `draft-ietf-hpke-pq` `ML-KEM-1024 + ECDH-P384 + SHAKE256 + ChaCha20-Poly1305`.
pub const SUITE_HPKE_MLKEM1024_P384_SHAKE256_CHACHA20POLY1305: u16 = 0x0001;

/// NIST FIPS 205 `SLH-DSA-SHAKE-192s` security parameter `n` (`24 B`).
pub const SLH_DSA_192S_N_BYTES: usize = 24;
/// NIST FIPS 205 `SLH-DSA-SHAKE-192s` ROM-pinned OEM Root CA public key size (`2 * n = 48 B`).
pub const SLH_DSA_192S_PUBKEY_BYTES: usize = 2 * SLH_DSA_192S_N_BYTES;
/// NIST FIPS 205 `SLH-DSA-SHAKE-192s` deterministic keygen seed size (`3 * n = 72 B`).
pub const SLH_DSA_192S_SEED_BYTES: usize = 3 * SLH_DSA_192S_N_BYTES;
/// NIST FIPS 205 `SLH-DSA-SHAKE-192s` stateless signature size (`16,224 B`).
pub const SLH_DSA_192S_SIG_BYTES: usize = 16_224;

/// NIST FIPS 204 `ML-DSA-87` encoded verifying key size (`2,592 B`).
pub const MLDSA87_PUBKEY_BYTES: usize = 2_592;
/// NIST FIPS 204 `ML-DSA-87` encoded signature size (`4,627 B`).
pub const MLDSA87_SIG_BYTES: usize = 4_627;

/// NIST `P-384` scalar / coordinate size (`48 B`).
pub const P384_FIELD_BYTES: usize = 48;
/// Uncompressed SEC1 `P-384` public point size (`0x04 || X[48] || Y[48] = 97 B`).
pub const P384_PUBKEY_UNCOMPRESSED_BYTES: usize = 1 + 2 * P384_FIELD_BYTES;
/// Fixed-width canonical low-`S` `ECDSA-P384` signature size (`r[48] || s[48] = 96 B`).
pub const P384_SIG_RAW_BYTES: usize = 2 * P384_FIELD_BYTES;

/// RFC 10073 `MLDSA87-ECDSA-P384-SHA384` composite verifying key size (`2,592 + 97 = 2,689 B`).
pub const COMPOSITE_SIG_PUBKEY_BYTES: usize = MLDSA87_PUBKEY_BYTES + P384_PUBKEY_UNCOMPRESSED_BYTES;
/// RFC 10073 `MLDSA87-ECDSA-P384-SHA384` canonical low-`S` composite signature size (`4,627 + 96 = 4,723 B`).
pub const COMPOSITE_SIG_BYTES: usize = MLDSA87_SIG_BYTES + P384_SIG_RAW_BYTES;

/// NIST FIPS 203 `ML-KEM-1024` encapsulation key size (`1,568 B`).
pub const MLKEM1024_EK_BYTES: usize = 1_568;
/// NIST FIPS 203 `ML-KEM-1024` ciphertext size (`1,568 B`).
pub const MLKEM1024_CT_BYTES: usize = 1_568;
/// NIST FIPS 203 `ML-KEM-1024` decapsulation seed size (`d[32] || z[32] = 64 B`).
pub const MLKEM1024_SEED_BYTES: usize = 64;

/// Hybrid `ML-KEM-1024 + P-384` recipient public key size (`1,568 + 97 = 1,665 B`).
pub const HYBRID_KEM_PUBKEY_BYTES: usize = MLKEM1024_EK_BYTES + P384_PUBKEY_UNCOMPRESSED_BYTES;
/// Hybrid `ML-KEM-1024 + P-384` encapsulated share `enc` size (`1,568 + 97 = 1,665 B`).
pub const HYBRID_KEM_ENC_BYTES: usize = MLKEM1024_CT_BYTES + P384_PUBKEY_UNCOMPRESSED_BYTES;
/// Wrapped `32 B` CEK + `16 B` `Poly1305` authentication tag (`48 B`).
pub const HPKE_WRAPPED_CEK_BYTES: usize = 32 + 16;
/// Fixed `HpkeSlotHeaderWire` size (`8 B`).
pub const HPKE_SLOT_HEADER_BYTES: usize = 8;
/// Canonical variable-stride HPKE recipient slot size for suite `0x0001` (`8 + 1,665 + 48 = 1,721 B`).
pub const HPKE_SLOT_TOTAL_BYTES: usize =
    HPKE_SLOT_HEADER_BYTES + HYBRID_KEM_ENC_BYTES + HPKE_WRAPPED_CEK_BYTES;

const _: () = assert!(SLH_DSA_192S_PUBKEY_BYTES == 48);
const _: () = assert!(SLH_DSA_192S_SEED_BYTES == 72);
const _: () = assert!(P384_PUBKEY_UNCOMPRESSED_BYTES == 97);
const _: () = assert!(P384_SIG_RAW_BYTES == 96);
const _: () = assert!(COMPOSITE_SIG_PUBKEY_BYTES == 2_689);
const _: () = assert!(COMPOSITE_SIG_BYTES == 4_723);
const _: () = assert!(HYBRID_KEM_PUBKEY_BYTES == 1_665);
const _: () = assert!(HYBRID_KEM_ENC_BYTES == 1_665);
const _: () = assert!(HPKE_WRAPPED_CEK_BYTES == 48);
const _: () = assert!(HPKE_SLOT_TOTAL_BYTES == 1_721);

/// Validates `(sig_suite_id, pubkey_len, sig_len)` against the canonical `v5.0` signature suite
/// registry, failing closed on any unknown suite or non-canonical length
/// (`ref[sec.sig.suite-agile-pqc]`).
#[inline]
pub fn validate_sig_suite_lengths(
    sig_suite_id: u16,
    pubkey_len: usize,
    sig_len: usize,
) -> Result<(), DnamError> {
    match sig_suite_id {
        SUITE_SIG_SLH_DSA_SHAKE_192S => {
            if pubkey_len != SLH_DSA_192S_PUBKEY_BYTES || sig_len != SLH_DSA_192S_SIG_BYTES {
                return Err(DnamError::CryptoVerificationFailed(
                    "non-canonical SLH-DSA-SHAKE-192s key or signature length",
                ));
            }
            Ok(())
        }
        SUITE_SIG_MLDSA87_ECDSA_P384_SHA384 => {
            if pubkey_len != COMPOSITE_SIG_PUBKEY_BYTES || sig_len != COMPOSITE_SIG_BYTES {
                return Err(DnamError::CryptoVerificationFailed(
                    "non-canonical RFC 10073 MLDSA87-ECDSA-P384-SHA384 key or signature length",
                ));
            }
            Ok(())
        }
        _ => Err(DnamError::CryptoVerificationFailed(
            "unsupported signature suite_id",
        )),
    }
}

/// Validates `(kem_suite_id, enc_len, wrapped_len)` against the canonical `v5.0` HPKE suite
/// registry, failing closed on any unknown suite or non-canonical length
/// (`ref[sec.sig.suite-agile-pqc]`, `ref[sec.drm.hpke-record-encryption]`).
#[inline]
pub fn validate_kem_suite_lengths(
    kem_suite_id: u16,
    enc_len: usize,
    wrapped_len: usize,
) -> Result<(), DnamError> {
    match kem_suite_id {
        SUITE_HPKE_MLKEM1024_P384_SHAKE256_CHACHA20POLY1305 => {
            if enc_len != HYBRID_KEM_ENC_BYTES || wrapped_len != HPKE_WRAPPED_CEK_BYTES {
                return Err(DnamError::CryptoVerificationFailed(
                    "non-canonical ML-KEM-1024+P-384 HPKE enc or wrapped CEK length",
                ));
            }
            Ok(())
        }
        _ => Err(DnamError::CryptoVerificationFailed(
            "unsupported HPKE kem_suite_id",
        )),
    }
}

/// Decodes a hex string into a heap-allocated `Vec<u8>` of exact length `expected_len` without
/// large stack arrays (suitable for `1,665 B`–`16,224 B` PQC keys and signatures).
pub fn decode_hex_vec(hex: &str, expected_len: usize) -> Result<Vec<u8>, DnamError> {
    let bytes = hex.as_bytes();
    if bytes.len() != expected_len.saturating_mul(2) {
        return Err(DnamError::CryptoVerificationFailed(
            "invalid hex byte length for PQC field",
        ));
    }
    let mut out = Vec::with_capacity(expected_len);
    for &[hi_byte, lo_byte] in bytes.as_chunks::<2>().0 {
        let hi = hex_nibble(hi_byte)?;
        let lo = hex_nibble(lo_byte)?;
        out.push((hi << 4) | lo);
    }
    Ok(out)
}

#[inline]
fn hex_nibble(byte: u8) -> Result<u8, DnamError> {
    match byte {
        b'0'..=b'9' => Ok(byte - b'0'),
        b'a'..=b'f' => Ok(byte - b'a' + 10),
        b'A'..=b'F' => Ok(byte - b'A' + 10),
        _ => Err(DnamError::CryptoVerificationFailed(
            "invalid hexadecimal digit in PQC field",
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_suite_length_validation_and_hex_vec_decoding() {
        validate_sig_suite_lengths(
            SUITE_SIG_SLH_DSA_SHAKE_192S,
            SLH_DSA_192S_PUBKEY_BYTES,
            SLH_DSA_192S_SIG_BYTES,
        )
        .unwrap();
        validate_sig_suite_lengths(
            SUITE_SIG_MLDSA87_ECDSA_P384_SHA384,
            COMPOSITE_SIG_PUBKEY_BYTES,
            COMPOSITE_SIG_BYTES,
        )
        .unwrap();
        validate_kem_suite_lengths(
            SUITE_HPKE_MLKEM1024_P384_SHAKE256_CHACHA20POLY1305,
            HYBRID_KEM_ENC_BYTES,
            HPKE_WRAPPED_CEK_BYTES,
        )
        .unwrap();

        assert!(validate_sig_suite_lengths(0x0000, 32, 64).is_err());
        assert!(
            validate_sig_suite_lengths(0x00FF, COMPOSITE_SIG_PUBKEY_BYTES, COMPOSITE_SIG_BYTES)
                .is_err()
        );
        assert!(
            validate_sig_suite_lengths(SUITE_SIG_SLH_DSA_SHAKE_192S, 47, SLH_DSA_192S_SIG_BYTES)
                .is_err()
        );
        assert!(
            validate_sig_suite_lengths(SUITE_SIG_MLDSA87_ECDSA_P384_SHA384, 2_689, 4_722).is_err()
        );
        assert!(
            validate_kem_suite_lengths(0x0000, HYBRID_KEM_ENC_BYTES, HPKE_WRAPPED_CEK_BYTES)
                .is_err()
        );
        assert!(
            validate_kem_suite_lengths(
                SUITE_HPKE_MLKEM1024_P384_SHAKE256_CHACHA20POLY1305,
                1_664,
                48
            )
            .is_err()
        );

        assert_eq!(
            decode_hex_vec("0aBcFF", 3).unwrap(),
            alloc::vec![0x0a, 0xbc, 0xff]
        );
        assert!(decode_hex_vec("0aBc", 3).is_err());
        assert!(decode_hex_vec("0aZZ", 2).is_err());
    }
}
