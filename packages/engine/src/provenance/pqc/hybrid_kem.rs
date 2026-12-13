//! Hybrid `ML-KEM-1024 + ECDH-P384` + `SHA3-256` / `SHAKE256` HPKE (`SUITE_HPKE_MLKEM1024_P384_SHAKE256_CHACHA20POLY1305 = 0x0001`).
//!
//! Pure-Rust `#![forbid(unsafe_code)]`, `#![no_std]` + `alloc` implementation following
//! `draft-ietf-hpke-pq` / `draft-irtf-cfrg-concrete-hybrid-kems` (`KEM = 0x0051 MLKEM1024-P384`,
//! `KDF = 0x0011 SHAKE256`, `AEAD = 0x0003 ChaCha20-Poly1305`, `ref[sec.drm.hpke-record-encryption]`).

use alloc::vec::Vec;
use chacha20poly1305::aead::{Aead, Payload};
use chacha20poly1305::{ChaCha20Poly1305, KeyInit, Nonce};
use ml_kem::ml_kem_1024::{
    Ciphertext as MlKem1024Ciphertext, DecapsulationKey as MlKem1024Dk,
    EncapsulationKey as MlKem1024Ek,
};
use ml_kem::{B32 as MlKemB32, Decapsulate, KeyExport, Seed as MlKemSeed};
use p384::elliptic_curve::sec1::ToSec1Point;
use p384::{PublicKey as P384PublicKey, SecretKey as P384SecretKey};
use sha3::{Digest as Sha3Digest, Sha3_256};
use shake::{ExtendableOutput, Shake256, Update, XofReader};
use zerocopy::IntoBytes;
use zerocopy::byteorder::big_endian::U16 as BeU16;
use zeroize::Zeroizing;

use super::{
    HPKE_WRAPPED_CEK_BYTES, HYBRID_KEM_ENC_BYTES, HYBRID_KEM_PUBKEY_BYTES, MLKEM1024_CT_BYTES,
    MLKEM1024_EK_BYTES, MLKEM1024_SEED_BYTES, P384_FIELD_BYTES, P384_PUBKEY_UNCOMPRESSED_BYTES,
};
use crate::schema::DnamError;

/// `draft-irtf-cfrg-concrete-hybrid-kems` domain label for `MLKEM1024-P384` (`14 B`).
pub const HYBRID_KEM_LABEL: &[u8] = b"MLKEM1024-P384";

/// `draft-ietf-hpke-pq` HPKE suite identifier (`KEM = 0x0051`, `KDF = 0x0011 SHAKE256`,
/// `AEAD = 0x0003 ChaCha20Poly1305`).
const SUITE_ID_HPKE_PQ: [u8; 10] = [b'H', b'P', b'K', b'E', 0x00, 0x51, 0x00, 0x11, 0x00, 0x03];

/// Zeroized `(ML-KEM-1024 seed[64], P-384 secret scalar[48])` pair derived from a `32 B` device seed.
pub type HybridKemKeyComponents = (
    Zeroizing<[u8; MLKEM1024_SEED_BYTES]>,
    Zeroizing<[u8; P384_FIELD_BYTES]>,
);

/// Derives `(ml_kem_seed[64], p384_scalar[48])` deterministically from a `32 B` device secret seed
/// via `SHAKE256` (`draft-ietf-hpke-pq` `DeriveKeyPair`).
pub fn derive_hybrid_kem_key_components(
    device_seed_32: &[u8; 32],
) -> Result<HybridKemKeyComponents, DnamError> {
    let mut xof = Shake256::default();
    xof.update(b"HPKE-v1");
    xof.update(&SUITE_ID_HPKE_PQ);
    xof.update(b"DeriveKeyPair");
    xof.update(device_seed_32);
    let mut reader = xof.finalize_xof();

    let mut mlkem_seed = Zeroizing::new([0u8; MLKEM1024_SEED_BYTES]);
    reader.read(&mut *mlkem_seed);

    let mut p384_scalar = Zeroizing::new([0u8; P384_FIELD_BYTES]);
    for _ in 0..64 {
        reader.read(&mut *p384_scalar);
        if P384SecretKey::from_bytes((&*p384_scalar).into()).is_ok() {
            return Ok((mlkem_seed, p384_scalar));
        }
    }
    Err(DnamError::CryptoVerificationFailed(
        "failed to derive valid P-384 KEM secret scalar",
    ))
}

/// Derives the `1,665 B` hybrid `ML-KEM-1024 + P-384` recipient public key
/// (`1,568 B ML-KEM-1024 ek || 97 B uncompressed SEC1 P-384`) from a `32 B` device seed.
pub fn hybrid_kem_pubkey_from_seed(device_seed_32: &[u8; 32]) -> Result<Vec<u8>, DnamError> {
    let (mlkem_seed, p384_scalar) = derive_hybrid_kem_key_components(device_seed_32)?;
    let dk = MlKem1024Dk::from_seed(MlKemSeed::from(*mlkem_seed));
    let ek_bytes = dk.encapsulation_key().to_bytes();

    let sk_t = P384SecretKey::from_bytes((&*p384_scalar).into())
        .map_err(|_| DnamError::CryptoVerificationFailed("invalid P-384 KEM secret scalar"))?;
    let pk_t_point = sk_t.public_key().to_sec1_point(false);
    let pk_t_bytes = pk_t_point.as_bytes();
    if pk_t_bytes.len() != P384_PUBKEY_UNCOMPRESSED_BYTES || pk_t_bytes[0] != 0x04 {
        return Err(DnamError::CryptoVerificationFailed(
            "unexpected non-uncompressed P-384 KEM public key",
        ));
    }

    let mut out = Vec::with_capacity(HYBRID_KEM_PUBKEY_BYTES);
    out.extend_from_slice(ek_bytes.as_slice());
    out.extend_from_slice(pk_t_bytes);
    Ok(out)
}

/// Combines `(ss_pq[32], ss_t[48], ct_t[97], ek_t[97])` into a `32 B` hybrid shared secret via
/// `SHA3-256(ss_pq || ss_t || ct_t || ek_t || "MLKEM1024-P384")` per
/// `draft-irtf-cfrg-concrete-hybrid-kems`.
fn combine_hybrid_shared_secret(
    ss_pq: &[u8; 32],
    ss_t: &[u8],
    ct_t: &[u8],
    ek_t: &[u8],
) -> Zeroizing<[u8; 32]> {
    let mut hasher = Sha3_256::new();
    Sha3Digest::update(&mut hasher, ss_pq);
    Sha3Digest::update(&mut hasher, ss_t);
    Sha3Digest::update(&mut hasher, ct_t);
    Sha3Digest::update(&mut hasher, ek_t);
    Sha3Digest::update(&mut hasher, HYBRID_KEM_LABEL);
    let digest: [u8; 32] = hasher.finalize().into();
    Zeroizing::new(digest)
}

/// `draft-ietf-hpke-pq` One-Stage `SHAKE256` `LabeledDerive(ikm, label, context, L)`.
fn hpke_shake256_labeled_derive(
    ikm: &[u8],
    label: &[u8],
    context: &[u8],
    out: &mut [u8],
) -> Result<(), DnamError> {
    let label_len = u16::try_from(label.len())
        .map_err(|_| DnamError::CryptoVerificationFailed("HPKE label length overflow"))?;
    let out_len = u16::try_from(out.len())
        .map_err(|_| DnamError::CryptoVerificationFailed("HPKE output length overflow"))?;
    let mut xof = Shake256::default();
    xof.update(ikm);
    xof.update(b"HPKE-v1");
    xof.update(&SUITE_ID_HPKE_PQ);
    xof.update(BeU16::new(label_len).as_bytes());
    xof.update(label);
    xof.update(BeU16::new(out_len).as_bytes());
    xof.update(context);
    let mut reader = xof.finalize_xof();
    reader.read(out);
    Ok(())
}

type HpkeKeyAndNonce = (Zeroizing<[u8; 32]>, Zeroizing<[u8; 12]>);

/// Derives the `ChaCha20-Poly1305` `(key[32], base_nonce[12])` from the `32 B` hybrid shared secret
/// and `info` using the `draft-ietf-hpke-pq` `SHAKE256` One-Stage KDF (`0x0011`).
fn hpke_pq_key_schedule_base(
    shared_secret: &[u8; 32],
    info: &[u8],
) -> Result<HpkeKeyAndNonce, DnamError> {
    let mut psk_id_hash = [0u8; 32];
    hpke_shake256_labeled_derive(&[], b"psk_id_hash", &[], &mut psk_id_hash)?;
    let mut info_hash = [0u8; 32];
    hpke_shake256_labeled_derive(&[], b"info_hash", info, &mut info_hash)?;

    let mut ks_context = [0u8; 65];
    ks_context[0] = 0x00; // mode_base
    ks_context[1..33].copy_from_slice(&psk_id_hash);
    ks_context[33..65].copy_from_slice(&info_hash);

    let mut secret = Zeroizing::new([0u8; 32]);
    hpke_shake256_labeled_derive(shared_secret, b"secret", &ks_context, &mut *secret)?;

    let mut key = Zeroizing::new([0u8; 32]);
    let mut nonce = Zeroizing::new([0u8; 12]);
    hpke_shake256_labeled_derive(&*secret, b"key", &ks_context, &mut *key)?;
    hpke_shake256_labeled_derive(&*secret, b"base_nonce", &ks_context, &mut *nonce)?;
    Ok((key, nonce))
}

fn parse_uncompressed_p384_pubkey(bytes: &[u8]) -> Result<P384PublicKey, DnamError> {
    if bytes.len() != P384_PUBKEY_UNCOMPRESSED_BYTES || bytes[0] != 0x04 {
        return Err(DnamError::CryptoVerificationFailed(
            "invalid uncompressed SEC1 P-384 public key",
        ));
    }
    P384PublicKey::from_sec1_bytes(bytes)
        .map_err(|_| DnamError::CryptoVerificationFailed("off-curve or identity P-384 public key"))
}

/// Seals a `32 B` CEK to a `1,665 B` `ML-KEM-1024 + P-384` recipient public key under
/// `SUITE_HPKE_MLKEM1024_P384_SHAKE256_CHACHA20POLY1305` (`0x0001`), returning
/// `(enc[1665], wrapped_cek_and_tag[48])`.
pub fn hpke_seal_cek_pq(
    ephemeral_seed_32: &[u8; 32],
    recipient_pk: &[u8],
    info: &[u8],
    aad: &[u8],
    cek_32: &[u8; 32],
) -> Result<(Vec<u8>, [u8; HPKE_WRAPPED_CEK_BYTES]), DnamError> {
    if recipient_pk.len() != HYBRID_KEM_PUBKEY_BYTES {
        return Err(DnamError::CryptoVerificationFailed(
            "invalid hybrid ML-KEM-1024+P-384 recipient public key length",
        ));
    }
    let (ek_pq_slice, pk_t_slice) = recipient_pk.split_at(MLKEM1024_EK_BYTES);
    let ek_pq_arr: &ml_kem::Key<MlKem1024Ek> = ek_pq_slice
        .try_into()
        .map_err(|_| DnamError::CryptoVerificationFailed("invalid ML-KEM-1024 ek length"))?;
    let ek_pq = MlKem1024Ek::new(ek_pq_arr).map_err(|_| {
        DnamError::CryptoVerificationFailed("FIPS 203 §7.2 ML-KEM-1024 encapsulation key rejected")
    })?;
    let pk_t = parse_uncompressed_p384_pubkey(pk_t_slice)?;

    let mut xof = Shake256::default();
    xof.update(b"DNAM-HPKE-PQ-ENCAP-V2");
    xof.update(ephemeral_seed_32);
    xof.update(recipient_pk);
    let mut reader = xof.finalize_xof();

    let mut m_pq_bytes = Zeroizing::new([0u8; 32]);
    reader.read(&mut *m_pq_bytes);

    let mut eph_p384_scalar = Zeroizing::new([0u8; P384_FIELD_BYTES]);
    let mut sk_e_opt = None;
    for _ in 0..64 {
        reader.read(&mut *eph_p384_scalar);
        if let Ok(sk) = P384SecretKey::from_bytes((&*eph_p384_scalar).into()) {
            sk_e_opt = Some(sk);
            break;
        }
    }
    let sk_e = sk_e_opt.ok_or(DnamError::CryptoVerificationFailed(
        "failed to derive ephemeral P-384 KEM scalar",
    ))?;

    let (ct_pq, ss_pq_arr) = ek_pq.encapsulate_deterministic(&MlKemB32::from(*m_pq_bytes));
    let mut ss_pq = Zeroizing::new([0u8; 32]);
    ss_pq.copy_from_slice(ss_pq_arr.as_slice());

    let pk_e_point = sk_e.public_key().to_sec1_point(false);
    let pk_e_bytes = pk_e_point.as_bytes();
    let ss_t = p384::ecdh::diffie_hellman(sk_e.to_nonzero_scalar(), pk_t.as_affine());

    let shared_secret = combine_hybrid_shared_secret(
        &ss_pq,
        ss_t.raw_secret_bytes().as_slice(),
        pk_e_bytes,
        pk_t_slice,
    );
    let (key, nonce) = hpke_pq_key_schedule_base(&shared_secret, info)?;

    let cipher = ChaCha20Poly1305::new((&*key).into());
    let nonce_arr = Nonce::from(*nonce);
    let ct_and_tag = cipher
        .encrypt(&nonce_arr, Payload { msg: cek_32, aad })
        .map_err(|_| DnamError::CryptoVerificationFailed("HPKE ChaCha20-Poly1305 seal failed"))?;
    let mut wrapped = [0u8; HPKE_WRAPPED_CEK_BYTES];
    wrapped.copy_from_slice(&ct_and_tag);

    let mut enc = Vec::with_capacity(HYBRID_KEM_ENC_BYTES);
    enc.extend_from_slice(ct_pq.as_slice());
    enc.extend_from_slice(pk_e_bytes);
    Ok((enc, wrapped))
}

/// Opens a `48 B` wrapped CEK from a `1,665 B` hybrid `ML-KEM-1024 + P-384` `enc` share under
/// `SUITE_HPKE_MLKEM1024_P384_SHAKE256_CHACHA20POLY1305` (`0x0001`), failing closed on any
/// invalid curve point, tampered ML-KEM ciphertext, tampered P-384 share, or AEAD tag mismatch.
pub fn hpke_open_cek_pq(
    device_seed_32: &[u8; 32],
    enc: &[u8],
    info: &[u8],
    aad: &[u8],
    wrapped_cek_and_tag: &[u8; HPKE_WRAPPED_CEK_BYTES],
) -> Result<Zeroizing<[u8; 32]>, DnamError> {
    if enc.len() != HYBRID_KEM_ENC_BYTES {
        return Err(DnamError::CryptoVerificationFailed(
            "invalid hybrid ML-KEM-1024+P-384 enc length",
        ));
    }
    let (ct_pq_slice, pk_e_slice) = enc.split_at(MLKEM1024_CT_BYTES);
    let pk_e = parse_uncompressed_p384_pubkey(pk_e_slice)?;

    let (mlkem_seed, p384_scalar) = derive_hybrid_kem_key_components(device_seed_32)?;
    let dk_pq = MlKem1024Dk::from_seed(MlKemSeed::from(*mlkem_seed));
    let ct_pq: &MlKem1024Ciphertext = ct_pq_slice.try_into().map_err(|_| {
        DnamError::CryptoVerificationFailed("invalid ML-KEM-1024 ciphertext length")
    })?;
    let ss_pq_arr = dk_pq.decapsulate(ct_pq);
    let mut ss_pq = Zeroizing::new([0u8; 32]);
    ss_pq.copy_from_slice(ss_pq_arr.as_slice());

    let sk_t = P384SecretKey::from_bytes((&*p384_scalar).into())
        .map_err(|_| DnamError::CryptoVerificationFailed("invalid P-384 KEM secret scalar"))?;
    let pk_t_point = sk_t.public_key().to_sec1_point(false);
    let ss_t = p384::ecdh::diffie_hellman(sk_t.to_nonzero_scalar(), pk_e.as_affine());

    let shared_secret = combine_hybrid_shared_secret(
        &ss_pq,
        ss_t.raw_secret_bytes().as_slice(),
        pk_e_slice,
        pk_t_point.as_bytes(),
    );
    let (key, nonce) = hpke_pq_key_schedule_base(&shared_secret, info)?;

    let cipher = ChaCha20Poly1305::new((&*key).into());
    let nonce_arr = Nonce::from(*nonce);
    let pt = cipher
        .decrypt(
            &nonce_arr,
            Payload {
                msg: wrapped_cek_and_tag,
                aad,
            },
        )
        .map_err(|_| {
            DnamError::CryptoVerificationFailed("HPKE ChaCha20-Poly1305 tag verification failed")
        })?;
    let mut cek = Zeroizing::new([0u8; 32]);
    cek.copy_from_slice(&pt);
    Ok(cek)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_hybrid_mlkem1024_p384_hpke_roundtrip_and_share_tampering() {
        let dev_seed = [0x33u8; 32];
        let dev_pk = hybrid_kem_pubkey_from_seed(&dev_seed).unwrap();
        assert_eq!(dev_pk.len(), HYBRID_KEM_PUBKEY_BYTES);

        let eph_seed = [0x77u8; 32];
        let cek = [0xA5u8; 32];
        let (enc, wrapped) =
            hpke_seal_cek_pq(&eph_seed, &dev_pk, b"info-v2", b"aad-v2", &cek).unwrap();
        assert_eq!(enc.len(), HYBRID_KEM_ENC_BYTES);

        let recovered = hpke_open_cek_pq(&dev_seed, &enc, b"info-v2", b"aad-v2", &wrapped).unwrap();
        assert_eq!(*recovered, cek);

        // Tampered ML-KEM-1024 ciphertext half MUST fail closed (implicit rejection -> AEAD fail).
        let mut bad_pq_enc = enc.clone();
        bad_pq_enc[0] ^= 0x01;
        assert!(hpke_open_cek_pq(&dev_seed, &bad_pq_enc, b"info-v2", b"aad-v2", &wrapped).is_err());

        // Tampered P-384 ephemeral public key half MUST fail closed.
        let mut bad_p384_enc = enc.clone();
        bad_p384_enc[MLKEM1024_CT_BYTES + 1] ^= 0x01;
        assert!(
            hpke_open_cek_pq(&dev_seed, &bad_p384_enc, b"info-v2", b"aad-v2", &wrapped).is_err()
        );

        // Wrong info, wrong AAD, wrong wrapped tag, truncated enc, invalid ML-KEM modulus ek MUST fail.
        assert!(hpke_open_cek_pq(&dev_seed, &enc, b"wrong", b"aad-v2", &wrapped).is_err());
        assert!(hpke_open_cek_pq(&dev_seed, &enc, b"info-v2", b"wrong", &wrapped).is_err());
        let mut bad_wrap = wrapped;
        bad_wrap[47] ^= 0x80;
        assert!(hpke_open_cek_pq(&dev_seed, &enc, b"info-v2", b"aad-v2", &bad_wrap).is_err());
        assert!(
            hpke_open_cek_pq(
                &dev_seed,
                &enc[..enc.len() - 1],
                b"info-v2",
                b"aad-v2",
                &wrapped
            )
            .is_err()
        );

        let mut bad_ek_pk = dev_pk.clone();
        bad_ek_pk[0] = 0xFF;
        bad_ek_pk[1] = 0xFF; // 12-bit coeff 0xFFF = 4095 >= q = 3329 (FIPS 203 §7.2 violation)
        assert!(hpke_seal_cek_pq(&eph_seed, &bad_ek_pk, b"info-v2", b"aad-v2", &cek).is_err());
    }
}
