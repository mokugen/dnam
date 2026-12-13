//! NIST FIPS 205 `SLH-DSA-SHAKE-192s` OEM Hardware Root CA Signatures
//! (`SUITE_SIG_SLH_DSA_SHAKE_192S = 0x0001`, `ref[sec.drm.oem-certificate]`, `ref[sec.sig.suite-agile-pqc]`).
//!
//! Pure-Rust `#![forbid(unsafe_code)]`, `#![no_std]` + `alloc` stateless hash-based signatures
//! insulating 10-year ROM-pinned OEM hardware roots (`48 B` pk, `16,224 B` sig) from algebraic
//! or lattice cryptanalysis assumptions.

use alloc::boxed::Box;
use alloc::vec::Vec;
use shake::{ExtendableOutput, Shake256, Update, XofReader};
use slh_dsa::signature::{Signer, Verifier};
use slh_dsa::{
    Shake192s, Signature as SlhSignature, SigningKey as SlhSigningKey,
    VerifyingKey as SlhVerifyingKey,
};
use zeroize::Zeroizing;

use super::{
    SLH_DSA_192S_N_BYTES, SLH_DSA_192S_PUBKEY_BYTES, SLH_DSA_192S_SEED_BYTES,
    SLH_DSA_192S_SIG_BYTES,
};
use crate::schema::DnamError;

/// Expands a `32 B` OEM root seed into the `72 B` FIPS 205 `(SK.seed[24] || SK.prf[24] || PK.seed[24])`
/// triple via `SHAKE256`.
pub fn expand_slh_dsa_192s_seed(seed_32: &[u8; 32]) -> Zeroizing<[u8; SLH_DSA_192S_SEED_BYTES]> {
    let mut xof = Shake256::default();
    xof.update(b"DNAM-OEM-ROOT-SLH-DSA-SHAKE-192S-KEYGEN-V1");
    xof.update(seed_32);
    let mut reader = xof.finalize_xof();
    let mut seed_72 = Zeroizing::new([0u8; SLH_DSA_192S_SEED_BYTES]);
    reader.read(&mut *seed_72);
    seed_72
}

fn signing_key_from_seed_72(seed_72: &[u8; SLH_DSA_192S_SEED_BYTES]) -> SlhSigningKey<Shake192s> {
    let n = SLH_DSA_192S_N_BYTES;
    SlhSigningKey::<Shake192s>::slh_keygen_internal(
        &seed_72[..n],
        &seed_72[n..2 * n],
        &seed_72[2 * n..3 * n],
    )
}

/// Derives the `48 B` ROM-pinned `SLH-DSA-SHAKE-192s` OEM Root CA public key from a `72 B`
/// FIPS 205 `(SK.seed || SK.prf || PK.seed)` seed.
pub fn slh_dsa_192s_pubkey_from_seed_72(
    seed_72: &[u8; SLH_DSA_192S_SEED_BYTES],
) -> [u8; SLH_DSA_192S_PUBKEY_BYTES] {
    let sk = signing_key_from_seed_72(seed_72);
    let vk_bytes = sk.as_ref().to_bytes();
    let mut out = [0u8; SLH_DSA_192S_PUBKEY_BYTES];
    out.copy_from_slice(vk_bytes.as_slice());
    out
}

/// Derives the `48 B` ROM-pinned `SLH-DSA-SHAKE-192s` OEM Root CA public key from a `32 B` seed.
pub fn slh_dsa_192s_pubkey_from_seed(seed_32: &[u8; 32]) -> [u8; SLH_DSA_192S_PUBKEY_BYTES] {
    let seed_72 = expand_slh_dsa_192s_seed(seed_32);
    slh_dsa_192s_pubkey_from_seed_72(&seed_72)
}

/// Deterministically signs `message` using `SLH-DSA-SHAKE-192s` from a `72 B` FIPS 205 seed,
/// returning the `16,224 B` signature on the heap (`Vec<u8>`).
pub fn slh_dsa_192s_sign_from_seed_72(
    seed_72: &[u8; SLH_DSA_192S_SEED_BYTES],
    message: &[u8],
) -> Vec<u8> {
    let sk = signing_key_from_seed_72(seed_72);
    let sig: Box<SlhSignature<Shake192s>> = Box::new(sk.sign(message));
    sig.to_bytes().as_slice().to_vec()
}

/// Deterministically signs `message` using `SLH-DSA-SHAKE-192s` from a `32 B` OEM root seed,
/// returning the `16,224 B` signature on the heap (`Vec<u8>`).
pub fn slh_dsa_192s_sign_from_seed(seed_32: &[u8; 32], message: &[u8]) -> Vec<u8> {
    let seed_72 = expand_slh_dsa_192s_seed(seed_32);
    slh_dsa_192s_sign_from_seed_72(&seed_72, message)
}

/// Verifies a `16,224 B` `SLH-DSA-SHAKE-192s` signature against a `48 B` ROM-pinned OEM Root CA
/// public key fail-closed.
pub fn slh_dsa_192s_verify(
    pubkey: &[u8],
    message: &[u8],
    signature: &[u8],
) -> Result<(), DnamError> {
    if pubkey.len() != SLH_DSA_192S_PUBKEY_BYTES {
        return Err(DnamError::CryptoVerificationFailed(
            "invalid SLH-DSA-SHAKE-192s public key length",
        ));
    }
    if signature.len() != SLH_DSA_192S_SIG_BYTES {
        return Err(DnamError::CryptoVerificationFailed(
            "invalid SLH-DSA-SHAKE-192s signature length",
        ));
    }
    let vk = SlhVerifyingKey::<Shake192s>::try_from(pubkey).map_err(|_| {
        DnamError::CryptoVerificationFailed("invalid SLH-DSA-SHAKE-192s verifying key")
    })?;
    let sig: Box<SlhSignature<Shake192s>> =
        Box::new(SlhSignature::<Shake192s>::try_from(signature).map_err(|_| {
            DnamError::CryptoVerificationFailed("invalid SLH-DSA-SHAKE-192s signature encoding")
        })?);
    vk.verify(message, &sig).map_err(|_| {
        DnamError::CryptoVerificationFailed("SLH-DSA-SHAKE-192s signature verification failed")
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_slh_dsa_shake_192s_sign_verify_and_tamper_rejection() {
        let seed = [0x19u8; 32];
        let pk = slh_dsa_192s_pubkey_from_seed(&seed);
        assert_eq!(pk.len(), SLH_DSA_192S_PUBKEY_BYTES);

        let msg = b"DNAM-OEM-DEVICE-CERT-V3-test";
        let sig = slh_dsa_192s_sign_from_seed(&seed, msg);
        assert_eq!(sig.len(), SLH_DSA_192S_SIG_BYTES);
        slh_dsa_192s_verify(&pk, msg, &sig).unwrap();

        // Tampered message, tampered signature, wrong pk, and truncated inputs MUST fail closed.
        assert!(slh_dsa_192s_verify(&pk, b"tampered", &sig).is_err());
        let mut bad_sig = sig.clone();
        bad_sig[0] ^= 0x01;
        assert!(slh_dsa_192s_verify(&pk, msg, &bad_sig).is_err());
        let mut bad_pk = pk;
        bad_pk[0] ^= 0x01;
        assert!(slh_dsa_192s_verify(&bad_pk, msg, &sig).is_err());
        assert!(slh_dsa_192s_verify(&pk[..47], msg, &sig).is_err());
        assert!(slh_dsa_192s_verify(&pk, msg, &sig[..SLH_DSA_192S_SIG_BYTES - 1]).is_err());
    }
}
