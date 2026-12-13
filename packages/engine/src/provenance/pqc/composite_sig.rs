//! IETF RFC 10073 Composite `MLDSA87-ECDSA-P384-SHA384` (`SUITE_SIG_MLDSA87_ECDSA_P384_SHA384 = 0x0002`).
//!
//! Pure-Rust `#![forbid(unsafe_code)]`, `#![no_std]` + `alloc` implementation combining
//! NIST FIPS 204 `ML-DSA-87` (`ml-dsa 0.1`) and canonical low-`S` `ECDSA-P384` (`p384 0.14`)
//! over the RFC 10073 domain-separated `SHA-384` pre-hash transcript `M'` (`ref[sec.sig.suite-agile-pqc]`).

use alloc::vec::Vec;
use ml_dsa::{
    EncodedVerifyingKey, MlDsa87, Seed as MlDsaSeed, Signature as MlDsaSignature,
    SigningKey as MlDsaSigningKey, VerifyingKey as MlDsaVerifyingKey,
};
use p384::ecdsa::{
    Signature as P384Signature, SigningKey as P384SigningKey, VerifyingKey as P384VerifyingKey,
    signature::{Signer as P384Signer, Verifier as P384Verifier},
};
use sha2::{Digest, Sha384};
use shake::{ExtendableOutput, Shake256, Update, XofReader};
use zeroize::Zeroizing;

use super::{
    COMPOSITE_SIG_BYTES, COMPOSITE_SIG_PUBKEY_BYTES, MLDSA87_PUBKEY_BYTES, MLDSA87_SIG_BYTES,
    P384_FIELD_BYTES, P384_PUBKEY_UNCOMPRESSED_BYTES,
};
use crate::schema::DnamError;

/// Fixed RFC 10073 domain-separation prefix (`32 B`).
pub const RFC10073_PREFIX: &[u8] = b"CompositeAlgorithmSignatures2025";

/// Canonical RFC 10073 algorithm label for `SUITE_SIG_MLDSA87_ECDSA_P384_SHA384` (`33 B`).
pub const RFC10073_LABEL_MLDSA87_ECDSA_P384_SHA384: &[u8] = b"COMPSIG-MLDSA87-ECDSA-P384-SHA384";

/// Zeroized `(ML-DSA-87 seed[32], P-384 secret scalar[48])` pair derived from a `32 B` master seed.
pub type CompositeKeyComponents = (Zeroizing<[u8; 32]>, Zeroizing<[u8; P384_FIELD_BYTES]>);

/// Derives component `(ml_dsa_seed[32], p384_secret_scalar[48])` deterministically from a `32 B`
/// master seed via `SHAKE256` with rejection sampling for valid non-zero `P-384` scalars (`1 <= d < n`).
pub fn derive_composite_key_components(
    seed_32: &[u8; 32],
) -> Result<CompositeKeyComponents, DnamError> {
    let mut xof = Shake256::default();
    xof.update(b"DNAM-COMPOSITE-MLDSA87-P384-KEYGEN-V1");
    xof.update(seed_32);
    let mut reader = xof.finalize_xof();

    let mut mldsa_seed = Zeroizing::new([0u8; 32]);
    reader.read(&mut *mldsa_seed);

    let mut p384_scalar = Zeroizing::new([0u8; P384_FIELD_BYTES]);
    for _ in 0..64 {
        reader.read(&mut *p384_scalar);
        if P384SigningKey::from_bytes((&*p384_scalar).into()).is_ok() {
            return Ok((mldsa_seed, p384_scalar));
        }
    }
    Err(DnamError::CryptoVerificationFailed(
        "failed to derive valid P-384 signing scalar",
    ))
}

/// Builds the RFC 10073 domain-separated `SHA-384` pre-hash message representative:
/// `M' = Prefix || Label || u8(ctx.len()) || ctx || SHA-384(message)`.
pub fn build_rfc10073_message_representative(
    message: &[u8],
    ctx: &[u8],
) -> Result<Vec<u8>, DnamError> {
    let ctx_len = u8::try_from(ctx.len()).map_err(|_| {
        DnamError::CryptoVerificationFailed("RFC 10073 context string exceeds 255 bytes")
    })?;
    let prehash: [u8; 48] = Sha384::digest(message).into();
    let mut m_prime = Vec::with_capacity(
        RFC10073_PREFIX.len()
            + RFC10073_LABEL_MLDSA87_ECDSA_P384_SHA384.len()
            + 1
            + ctx.len()
            + prehash.len(),
    );
    m_prime.extend_from_slice(RFC10073_PREFIX);
    m_prime.extend_from_slice(RFC10073_LABEL_MLDSA87_ECDSA_P384_SHA384);
    m_prime.push(ctx_len);
    m_prime.extend_from_slice(ctx);
    m_prime.extend_from_slice(&prehash);
    Ok(m_prime)
}

/// Derives the `2,689 B` RFC 10073 composite verifying key (`2,592 B ML-DSA-87 || 97 B SEC1 P-384`)
/// from explicit component seeds `(mldsa_seed_32, p384_scalar_48)`.
pub fn composite_pubkey_from_components(
    mldsa_seed_32: &[u8; 32],
    p384_scalar_48: &[u8; P384_FIELD_BYTES],
) -> Result<Vec<u8>, DnamError> {
    let mldsa_sk = MlDsaSigningKey::<MlDsa87>::from_seed(&MlDsaSeed::from(*mldsa_seed_32));
    let mldsa_pk = mldsa_sk.expanded_key().verifying_key().encode();

    let p384_sk = P384SigningKey::from_bytes(p384_scalar_48.into())
        .map_err(|_| DnamError::CryptoVerificationFailed("invalid P-384 signing scalar"))?;
    let p384_pk_point = p384_sk.verifying_key().to_sec1_point(false);
    let p384_pk_bytes = p384_pk_point.as_bytes();
    if p384_pk_bytes.len() != P384_PUBKEY_UNCOMPRESSED_BYTES || p384_pk_bytes[0] != 0x04 {
        return Err(DnamError::CryptoVerificationFailed(
            "unexpected non-uncompressed P-384 verifying key",
        ));
    }

    let mut out = Vec::with_capacity(COMPOSITE_SIG_PUBKEY_BYTES);
    out.extend_from_slice(mldsa_pk.as_slice());
    out.extend_from_slice(p384_pk_bytes);
    Ok(out)
}

/// Derives the `2,689 B` RFC 10073 composite verifying key from a `32 B` deterministic master seed.
pub fn composite_pubkey_from_seed(seed_32: &[u8; 32]) -> Result<Vec<u8>, DnamError> {
    let (mldsa_seed, p384_scalar) = derive_composite_key_components(seed_32)?;
    composite_pubkey_from_components(&mldsa_seed, &p384_scalar)
}

/// Signs `message` (with optional RFC 10073 `ctx`) using explicit component seeds, emitting the
/// `4,723 B` canonical composite signature (`4,627 B ML-DSA-87 || 96 B canonical low-S ECDSA-P384`).
pub fn composite_sign_from_components_with_context(
    mldsa_seed_32: &[u8; 32],
    p384_scalar_48: &[u8; P384_FIELD_BYTES],
    message: &[u8],
    ctx: &[u8],
) -> Result<Vec<u8>, DnamError> {
    let m_prime = build_rfc10073_message_representative(message, ctx)?;

    let mldsa_sk = MlDsaSigningKey::<MlDsa87>::from_seed(&MlDsaSeed::from(*mldsa_seed_32));
    let mldsa_sig = mldsa_sk
        .expanded_key()
        .sign_deterministic(&m_prime, RFC10073_LABEL_MLDSA87_ECDSA_P384_SHA384)
        .map_err(|_| {
            DnamError::CryptoVerificationFailed("ML-DSA-87 deterministic signing failed")
        })?;
    let mldsa_sig_bytes = mldsa_sig.encode();

    let p384_sk = P384SigningKey::from_bytes(p384_scalar_48.into())
        .map_err(|_| DnamError::CryptoVerificationFailed("invalid P-384 signing scalar"))?;
    let raw_p384_sig: P384Signature = p384_sk.sign(&m_prime);
    let low_s_sig = raw_p384_sig.normalize_s();
    let p384_sig_bytes = low_s_sig.to_bytes();

    let mut out = Vec::with_capacity(COMPOSITE_SIG_BYTES);
    out.extend_from_slice(mldsa_sig_bytes.as_slice());
    out.extend_from_slice(p384_sig_bytes.as_slice());
    Ok(out)
}

/// Deterministically signs `message` (empty context) from a `32 B` master seed under RFC 10073
/// `MLDSA87-ECDSA-P384-SHA384`, returning the `4,723 B` canonical low-`S` composite signature.
pub fn composite_sign_from_seed(seed_32: &[u8; 32], message: &[u8]) -> Result<Vec<u8>, DnamError> {
    let (mldsa_seed, p384_scalar) = derive_composite_key_components(seed_32)?;
    composite_sign_from_components_with_context(&mldsa_seed, &p384_scalar, message, &[])
}

/// Verifies an RFC 10073 `MLDSA87-ECDSA-P384-SHA384` composite signature fail-closed with optional
/// context `ctx`.
///
/// Succeeds ONLY when:
/// 1. `pubkey.len() == 2,689` (`2,592 B ML-DSA-87 || 97 B uncompressed SEC1 P-384`),
/// 2. `signature.len() == 4,723` (`4,627 B ML-DSA-87 || 96 B canonical low-S ECDSA-P384`),
/// 3. `ML-DSA-87` decodes within FIPS 204 §6.3 `||z||_inf < gamma_1 - beta` and hint bounds and
///    verifies over `(M', RFC10073_LABEL_MLDSA87_ECDSA_P384_SHA384)`, AND
/// 4. `ECDSA-P384` has canonical low-`S` (`s <= n/2`) and verifies over `M'` with `SHA-384`.
pub fn composite_verify_with_context(
    pubkey: &[u8],
    message: &[u8],
    ctx: &[u8],
    signature: &[u8],
) -> Result<(), DnamError> {
    if pubkey.len() != COMPOSITE_SIG_PUBKEY_BYTES {
        return Err(DnamError::CryptoVerificationFailed(
            "invalid RFC 10073 composite public key length",
        ));
    }
    if signature.len() != COMPOSITE_SIG_BYTES {
        return Err(DnamError::CryptoVerificationFailed(
            "invalid RFC 10073 composite signature length",
        ));
    }

    let (mldsa_pk_slice, p384_pk_slice) = pubkey.split_at(MLDSA87_PUBKEY_BYTES);
    let (mldsa_sig_slice, p384_sig_slice) = signature.split_at(MLDSA87_SIG_BYTES);

    // Strictly require uncompressed SEC1 P-384 point (`0x04 || X[48] || Y[48]`).
    if p384_pk_slice.len() != P384_PUBKEY_UNCOMPRESSED_BYTES || p384_pk_slice[0] != 0x04 {
        return Err(DnamError::CryptoVerificationFailed(
            "invalid P-384 uncompressed SEC1 public key encoding",
        ));
    }
    let p384_vk = P384VerifyingKey::from_sec1_bytes(p384_pk_slice)
        .map_err(|_| DnamError::CryptoVerificationFailed("invalid P-384 public key point"))?;
    let p384_sig = P384Signature::from_slice(p384_sig_slice)
        .map_err(|_| DnamError::CryptoVerificationFailed("invalid ECDSA-P384 signature scalars"))?;
    if p384_sig.normalize_s() != p384_sig {
        return Err(DnamError::CryptoVerificationFailed(
            "non-canonical high-S ECDSA-P384 signature rejected",
        ));
    }

    let mldsa_pk_arr: EncodedVerifyingKey<MlDsa87> = mldsa_pk_slice.try_into().map_err(|_| {
        DnamError::CryptoVerificationFailed("invalid ML-DSA-87 verifying key length")
    })?;
    let mldsa_vk = MlDsaVerifyingKey::<MlDsa87>::decode(&mldsa_pk_arr);
    let mldsa_sig = MlDsaSignature::<MlDsa87>::try_from(mldsa_sig_slice).map_err(|_| {
        DnamError::CryptoVerificationFailed(
            "invalid ML-DSA-87 signature encoding or norm/hint bound",
        )
    })?;

    let m_prime = build_rfc10073_message_representative(message, ctx)?;

    // Fail-closed: BOTH component verifications must succeed.
    let mldsa_ok = mldsa_vk.verify_with_context(
        &m_prime,
        RFC10073_LABEL_MLDSA87_ECDSA_P384_SHA384,
        &mldsa_sig,
    );
    let p384_ok = p384_vk.verify(&m_prime, &p384_sig).is_ok();
    if !(mldsa_ok && p384_ok) {
        return Err(DnamError::CryptoVerificationFailed(
            "RFC 10073 composite MLDSA87-ECDSA-P384-SHA384 verification failed",
        ));
    }
    Ok(())
}

/// Verifies an RFC 10073 `MLDSA87-ECDSA-P384-SHA384` composite signature with empty context.
#[inline]
pub fn composite_verify(pubkey: &[u8], message: &[u8], signature: &[u8]) -> Result<(), DnamError> {
    composite_verify_with_context(pubkey, message, &[], signature)
}

#[cfg(test)]
mod tests {
    use super::super::P384_SIG_RAW_BYTES;
    use super::*;

    #[test]
    fn test_rfc10073_composite_sign_verify_and_half_tamper_rejection() {
        let seed = [0x42u8; 32];
        let pk = composite_pubkey_from_seed(&seed).unwrap();
        assert_eq!(pk.len(), COMPOSITE_SIG_PUBKEY_BYTES);
        assert_eq!(pk[MLDSA87_PUBKEY_BYTES], 0x04);

        let msg = b"The quick brown fox jumps over the lazy dog.";
        let sig = composite_sign_from_seed(&seed, msg).unwrap();
        assert_eq!(sig.len(), COMPOSITE_SIG_BYTES);
        composite_verify(&pk, msg, &sig).unwrap();

        // Tampered ML-DSA-87 half with intact P-384 half MUST fail.
        let mut bad_mldsa = sig.clone();
        bad_mldsa[0] ^= 0x01;
        assert!(composite_verify(&pk, msg, &bad_mldsa).is_err());

        // Tampered P-384 half with intact ML-DSA-87 half MUST fail.
        let mut bad_p384 = sig.clone();
        bad_p384[MLDSA87_SIG_BYTES + P384_SIG_RAW_BYTES - 1] ^= 0x01;
        assert!(composite_verify(&pk, msg, &bad_p384).is_err());

        // Non-canonical high-S ECDSA-P384 signature MUST fail even with valid ML-DSA-87 half.
        let p384_sig = P384Signature::from_slice(&sig[MLDSA87_SIG_BYTES..]).unwrap();
        let (r, s) = p384_sig.split_scalars();
        let neg_s = -(*s.as_ref());
        let high_s_sig = P384Signature::from_scalars(*r.as_ref(), neg_s).unwrap();
        assert_ne!(high_s_sig.normalize_s(), high_s_sig);
        let mut malleable = sig.clone();
        malleable[MLDSA87_SIG_BYTES..].copy_from_slice(high_s_sig.to_bytes().as_slice());
        assert!(composite_verify(&pk, msg, &malleable).is_err());

        // Truncated/oversized keys and signatures MUST return Err without panicking.
        assert!(composite_verify(&pk[..pk.len() - 1], msg, &sig).is_err());
        assert!(composite_verify(&pk, msg, &sig[..sig.len() - 1]).is_err());
        let mut wrong_ctx_ok = composite_verify_with_context(&pk, msg, b"ctx", &sig);
        assert!(wrong_ctx_ok.is_err());
        wrong_ctx_ok = composite_verify_with_context(&pk, msg, &[0u8; 256], &sig);
        assert!(wrong_ctx_ok.is_err());
    }
}
