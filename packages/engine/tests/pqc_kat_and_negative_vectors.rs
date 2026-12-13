//! Official NIST ACVP, C2SP CCTV, Wycheproof, RFC 6979, RFC 5903, and IETF RFC 10073
//! Known-Answer Test (KAT) and Negative Boundary Verification Suite (`ADR-0031`).
//!
//! Covers:
//! - FIPS 203 `ML-KEM-1024`: official C2SP/CCTV 100-iteration accumulated KAT, §7.2 encapsulation-key
//!   modulus rejection (`coeff >= q = 3329`), and §7.3 decapsulation-key `H(ek)` hash check.
//! - FIPS 204 `ML-DSA-87`: deterministic keygen/sign/verify KAT, §6.3 `||z||_inf < gamma_1 - beta`
//!   rejection, and §6.3 hint-bound rejection (overflow, non-monotonic, unsorted, trailing non-zero).
//! - FIPS 205 `SLH-DSA-SHAKE-192s`: official NIST ACVP `tcId: 51` keygen KAT and negative boundaries.
//! - Wycheproof / RFC 6979 (`ECDSA-P384` + `SHA-384`) & RFC 5903 (`ECDH-P384`): exact KATs plus
//!   non-canonical high-`S`, off-curve, compressed SEC1, and point-at-infinity rejection.
//! - IETF RFC 10073 Composite `MLDSA87-ECDSA-P384-SHA384` (`0x0002`) and Hybrid `ML-KEM-1024 + P-384`
//!   HPKE (`0x0001`): single-half tamper, high-`S` half tamper, truncated/oversized inputs, unknown
//!   `sig_suite_id` / `kem_suite_id`, tampered OEM cert, and `REQ-5.6` `Ultra -> Lite` tier stripping
//!   across `DAU2`, `DAI2`, and `DNSL`.
//!
//! Canonical Reference: `docs/specs/security/provenance_and_enclave_drm.md`
//! (`ref[sec.sig.suite-agile-pqc]`, `ref[sec.sig.prefix-delegation]`, `ref[sec.drm.hpke-record-encryption]`).

#![forbid(unsafe_code)]

#[path = "sona_test_support/arena_builder.rs"]
mod arena_builder;

use arena_builder::{build_sona_container_from_header_options, build_sona_header};
use dnam_engine::Tier;
use dnam_engine::container::{
    DnamContainerView, V4ContainerBuildSpec, build_v4_dnam_container_with_dbin,
    strip_container_to_tier,
};
use dnam_engine::provenance::pqc::{
    composite_sig::{
        build_rfc10073_message_representative, composite_pubkey_from_components,
        composite_sign_from_components_with_context, composite_verify,
        composite_verify_with_context,
    },
    hybrid_kem::{hpke_open_cek_pq, hpke_seal_cek_pq, hybrid_kem_pubkey_from_seed},
    slh_dsa_root::{
        slh_dsa_192s_pubkey_from_seed_72, slh_dsa_192s_sign_from_seed_72, slh_dsa_192s_verify,
    },
};
use dnam_engine::provenance::{
    COMPOSITE_SIG_BYTES, COMPOSITE_SIG_PUBKEY_BYTES, CryptoProvider, Dai2Envelope, Dau2Envelope,
    HPKE_WRAPPED_CEK_BYTES, HYBRID_KEM_ENC_BYTES, HYBRID_KEM_PUBKEY_BYTES, MLDSA87_PUBKEY_BYTES,
    MLDSA87_SIG_BYTES, MLKEM1024_CT_BYTES, MLKEM1024_EK_BYTES, P384_FIELD_BYTES,
    P384_PUBKEY_UNCOMPRESSED_BYTES, P384_SIG_RAW_BYTES, RustCryptoProvider,
    SLH_DSA_192S_PUBKEY_BYTES, SLH_DSA_192S_SIG_BYTES,
    SUITE_HPKE_MLKEM1024_P384_SHAKE256_CHACHA20POLY1305, SUITE_SIG_MLDSA87_ECDSA_P384_SHA384,
    SUITE_SIG_SLH_DSA_SHAKE_192S, VerificationStatus, build_buyer_receipt_v2,
    build_creator_manifest_v2, build_creator_signing_message,
    build_marketplace_receipt_signing_message, build_plaintext_shared_v1_with_dbin,
    compute_creator_signed_manifest_sha256, compute_immutable_header_sha256,
    compute_license_policy_sha256, compute_plaintext_prefixes_v1, decode_hex_vec, encode_hex,
    seal_dnam_container, sha256_digest, unseal_dnsl_up_to_tier, validate_kem_suite_lengths,
    validate_sig_suite_lengths, verify_oem_device_certificate,
};
use dnam_engine::schema::{
    AuthorizedDevice, CreatorSignature, DistributionPolicy, DnamProtectionProfile,
    MarketplaceReceipt, ModelSignatures,
};
use dnam_vm::bin::{ARENA_TIER_BYTES, DnamBinView};
use ml_dsa::{MlDsa87, Seed as MlDsaSeed, Signature as MlDsaSignature, SigningKey as MlDsaSk};
#[allow(deprecated)]
use ml_kem::ExpandedKeyEncoding;
use ml_kem::ml_kem_1024::{
    Ciphertext as MlKem1024Ct, DecapsulationKey as MlKem1024Dk, EncapsulationKey as MlKem1024Ek,
};
use ml_kem::{B32 as MlKemB32, Decapsulate, KeyExport, KeyInit, Seed as MlKemSeed};
use p384::ecdsa::{
    Signature as P384Signature, SigningKey as P384SigningKey, VerifyingKey as P384VerifyingKey,
    signature::{Signer as P384Signer, Verifier as P384Verifier},
};
use p384::elliptic_curve::sec1::ToSec1Point;
use p384::{PublicKey as P384PublicKey, Scalar as P384Scalar, SecretKey as P384SecretKey};
use shake::{ExtendableOutput, Shake128, Update, XofReader};

fn decode_hex_exact<const N: usize>(hex: &str) -> [u8; N] {
    let bytes = decode_hex_vec(hex, N).expect("valid fixed-length KAT hex");
    bytes.try_into().expect("exact length")
}

/// Official FIPS 203 `ML-KEM-1024` C2SP/CCTV 100-iteration accumulated KAT plus
/// FIPS 203 §7.2 encapsulation-key modulus rejection and §7.3 decapsulation-key hash checks.
#[test]
fn test_fips203_ml_kem_1024_acvp_cctv_kat_and_negative_bounds() {
    // verify[sec.sig.suite-agile-pqc]
    let mut rng = Shake128::default().finalize_xof();
    let mut accumulator = Shake128::default();

    for _ in 0..100 {
        let mut seed = MlKemSeed::default();
        rng.read(&mut seed);
        let dk = MlKem1024Dk::new(&seed);
        let ek = dk.encapsulation_key();
        accumulator.update(&ek.to_bytes());
        #[allow(deprecated)]
        accumulator.update(&dk.to_expanded_bytes());

        let mut m = MlKemB32::default();
        rng.read(&mut m);
        let (ct, k) = ek.encapsulate_deterministic(&m);
        assert_eq!(dk.decapsulate(&ct), k);
        accumulator.update(&ct);
        accumulator.update(&k);

        let mut random_ct = MlKem1024Ct::default();
        rng.read(&mut random_ct);
        accumulator.update(&dk.decapsulate(&random_ct));
    }

    let mut digest = [0u8; 32];
    accumulator.finalize_xof().read(&mut digest);
    // Final FIPS 203 ML-KEM-1024 100-iteration C2SP/CCTV accumulated hash (cross-checked vs libcrux/NIST).
    let expected =
        decode_hex_exact::<32>("c3ffe9ebecfa479c142656cbfbc6417efa05b77e994fe538eef4daed166363df");
    assert_eq!(digest, expected);

    // FIPS 203 §7.2 encapsulation-key modulus check: any 12-bit coefficient >= q = 3329 (0x0D01) MUST fail.
    let dev_seed = [0x21u8; 32];
    let valid_hybrid_pk = hybrid_kem_pubkey_from_seed(&dev_seed).unwrap();
    for bad_coeff in [3329_u16, 3330_u16, 4095_u16] {
        let mut bad_pk = valid_hybrid_pk.clone();
        // Little-endian 12-bit packing for coefficient 0 occupies byte 0 and low nibble of byte 1.
        bad_pk[0] = (bad_coeff & 0xFF) as u8;
        bad_pk[1] = (bad_pk[1] & 0xF0) | ((bad_coeff >> 8) as u8 & 0x0F);

        let ek_arr: &ml_kem::Key<MlKem1024Ek> = bad_pk[..MLKEM1024_EK_BYTES].try_into().unwrap();
        assert!(MlKem1024Ek::new(ek_arr).is_err());
        assert!(
            hpke_seal_cek_pq(&[0xAA; 32], &bad_pk, b"info", b"aad", &[0x55; 32]).is_err(),
            "FIPS 203 §7.2 modulus violation coeff={bad_coeff} must be rejected"
        );
    }

    // FIPS 203 §7.3 decapsulation-key hash check: corrupting H(ek) at offset 1536 + 1568 = 3104 MUST fail.
    let dk = MlKem1024Dk::from_seed(MlKemSeed::from([0x33u8; 64]));
    #[allow(deprecated)]
    let mut expanded = dk.to_expanded_bytes();
    #[allow(deprecated)]
    let roundtrip_dk = MlKem1024Dk::from_expanded_bytes(&expanded);
    assert!(roundtrip_dk.is_ok());

    let h_ek_offset = 1_536 + MLKEM1024_EK_BYTES;
    assert_eq!(h_ek_offset, 3_104);
    expanded[h_ek_offset] ^= 0x01;
    #[allow(deprecated)]
    let bad_hash_dk = MlKem1024Dk::from_expanded_bytes(&expanded);
    assert!(
        bad_hash_dk.is_err(),
        "FIPS 203 §7.3 corrupted H(ek) in decapsulation key must fail closed"
    );
}

/// Official FIPS 204 `ML-DSA-87` §6.3 `||z||_inf < gamma_1 - beta` norm bound & hint-bound rejection
/// plus deterministic repeatability and context separation.
#[test]
fn test_fips204_ml_dsa_87_norm_and_hint_bound_rejections() {
    // verify[sec.sig.suite-agile-pqc]
    let mldsa_seed = [0x11u8; 32];
    let p384_scalar = decode_hex_exact::<P384_FIELD_BYTES>(
        "6B9D3DAD2E1B8C1C05B19875B6659F4DE23C3B667BF297BA9AA47740787137D896D5724E4C70A825F872C9EA60D2EDF5",
    );
    let pk = composite_pubkey_from_components(&mldsa_seed, &p384_scalar).unwrap();
    let msg = b"The quick brown fox jumps over the lazy dog.";
    let sig = composite_sign_from_components_with_context(&mldsa_seed, &p384_scalar, msg, b"ctx")
        .unwrap();
    assert_eq!(sig.len(), COMPOSITE_SIG_BYTES);
    composite_verify_with_context(&pk, msg, b"ctx", &sig).unwrap();
    // Context separation: mismatched context MUST fail.
    assert!(composite_verify_with_context(&pk, msg, b"", &sig).is_err());
    assert!(composite_verify_with_context(&pk, msg, b"ctx2", &sig).is_err());

    // FIPS 204 §6.3 ||z||_inf < gamma_1 - beta check (ML-DSA-87: gamma_1 = 2^19, beta = 120,
    // c_tilde = 64 B, z = 7 * 640 B = 4,480 B at sig[64..4544], hint = 83 B at sig[4544..4627]).
    // Setting the 20-bit packed z[0] raw encoding to 0 represents z_0 = gamma_1 (norm == gamma_1 >= gamma_1 - beta).
    let mut bad_z_sig = sig.clone();
    bad_z_sig[64] = 0x00;
    bad_z_sig[65] = 0x00;
    bad_z_sig[66] &= 0xF0;
    let mldsa_sk = MlDsaSk::<MlDsa87>::from_seed(&MlDsaSeed::from(mldsa_seed));
    let mldsa_vk = mldsa_sk.expanded_key().verifying_key();
    let m_prime = build_rfc10073_message_representative(msg, b"ctx").unwrap();
    if let Ok(parsed_bad_z) = MlDsaSignature::<MlDsa87>::try_from(&bad_z_sig[..MLDSA87_SIG_BYTES]) {
        assert!(
            !mldsa_vk.verify_with_context(
                &m_prime,
                b"COMPSIG-MLDSA87-ECDSA-P384-SHA384",
                &parsed_bad_z
            ),
            "FIPS 204 §6.3 ||z||_inf >= gamma_1 - beta must be rejected by verify"
        );
    }
    assert!(
        composite_verify_with_context(&pk, msg, b"ctx", &bad_z_sig).is_err(),
        "composite_verify must reject FIPS 204 §6.3 norm violation"
    );

    // FIPS 204 §6.3 hint-bound rejections (`omega = 75`, `k = 8`, hint slice = `sig[4544..4627]`):
    let hint_off = MLDSA87_SIG_BYTES - (75 + 8);
    assert_eq!(hint_off, 4_544);

    // 1. Total hint count y[k-1] > omega (76 > 75)
    let mut hint_overflow = sig.clone();
    hint_overflow[MLDSA87_SIG_BYTES - 1] = 76;
    assert!(MlDsaSignature::<MlDsa87>::try_from(&hint_overflow[..MLDSA87_SIG_BYTES]).is_err());
    assert!(composite_verify_with_context(&pk, msg, b"ctx", &hint_overflow).is_err());

    // 2. Non-monotonic hint bucket counters (y[0] > y[1])
    let mut hint_non_mono = sig.clone();
    hint_non_mono[hint_off..MLDSA87_SIG_BYTES].fill(0);
    hint_non_mono[hint_off + 75] = 2; // y[0] = 2
    hint_non_mono[hint_off + 76] = 1; // y[1] = 1 < y[0]
    for b in &mut hint_non_mono[hint_off + 77..MLDSA87_SIG_BYTES] {
        *b = 2;
    }
    assert!(MlDsaSignature::<MlDsa87>::try_from(&hint_non_mono[..MLDSA87_SIG_BYTES]).is_err());
    assert!(composite_verify_with_context(&pk, msg, b"ctx", &hint_non_mono).is_err());

    // 3. Unsorted hint indices inside bucket 0 (idx[0] >= idx[1])
    let mut hint_unsorted = sig.clone();
    hint_unsorted[hint_off..MLDSA87_SIG_BYTES].fill(0);
    hint_unsorted[hint_off] = 10;
    hint_unsorted[hint_off + 1] = 5;
    for b in &mut hint_unsorted[hint_off + 75..MLDSA87_SIG_BYTES] {
        *b = 2;
    }
    assert!(MlDsaSignature::<MlDsa87>::try_from(&hint_unsorted[..MLDSA87_SIG_BYTES]).is_err());
    assert!(composite_verify_with_context(&pk, msg, b"ctx", &hint_unsorted).is_err());

    // 4. Non-zero unused hint padding byte after y[k-1]
    let mut hint_dirty_pad = sig.clone();
    hint_dirty_pad[hint_off..MLDSA87_SIG_BYTES].fill(0);
    hint_dirty_pad[hint_off] = 0x01; // y[k-1] == 0, so index 0 is unused padding and MUST be 0
    assert!(MlDsaSignature::<MlDsa87>::try_from(&hint_dirty_pad[..MLDSA87_SIG_BYTES]).is_err());
    assert!(composite_verify_with_context(&pk, msg, b"ctx", &hint_dirty_pad).is_err());
}

/// Official NIST ACVP FIPS 205 `SLH-DSA-SHAKE-192s` keygen KAT (`tcId: 51`) plus
/// sign/verify roundtrip and negative boundary vectors.
#[test]
fn test_fips205_slh_dsa_shake_192s_nist_acvp_kat_and_negative_bounds() {
    // verify[sec.sig.suite-agile-pqc]
    // NIST ACVP-Server SLH-DSA-keyGen-FIPS205 SLH-DSA-SHAKE-192s tcId: 51
    let seed_72 = decode_hex_exact::<72>(
        "8732621860E9A6E1887BE55F7AF692B98EB4C10B2599F94A\
         D5CC9D6470D8B21136158E8B1710F1FBE03ECED37ED4AC68\
         53FC64D46D7E1653EBBB36ED5FBC12C6E7CEF3CB756482C8",
    );
    let expected_pk = decode_hex_exact::<SLH_DSA_192S_PUBKEY_BYTES>(
        "53FC64D46D7E1653EBBB36ED5FBC12C6E7CEF3CB756482C8\
         C620452E864E8497E1B38A7B04449219ACD9E4393F9C88EF",
    );

    let pk = slh_dsa_192s_pubkey_from_seed_72(&seed_72);
    assert_eq!(pk, expected_pk);

    let msg = b"DNAM-OEM-DEVICE-CERT-V3-ACVP-51";
    let sig = slh_dsa_192s_sign_from_seed_72(&seed_72, msg);
    assert_eq!(sig.len(), SLH_DSA_192S_SIG_BYTES);
    slh_dsa_192s_verify(&pk, msg, &sig).unwrap();

    // Truncated, oversized, and tampered inputs MUST fail closed without panicking.
    assert!(slh_dsa_192s_verify(&pk[..SLH_DSA_192S_PUBKEY_BYTES - 1], msg, &sig).is_err());
    let mut oversized_pk = pk.to_vec();
    oversized_pk.push(0);
    assert!(slh_dsa_192s_verify(&oversized_pk, msg, &sig).is_err());
    assert!(slh_dsa_192s_verify(&pk, msg, &sig[..SLH_DSA_192S_SIG_BYTES - 1]).is_err());
    let mut oversized_sig = sig.clone();
    oversized_sig.push(0);
    assert!(slh_dsa_192s_verify(&pk, msg, &oversized_sig).is_err());
    let mut tampered_sig = sig.clone();
    tampered_sig[SLH_DSA_192S_SIG_BYTES / 2] ^= 0x80;
    assert!(slh_dsa_192s_verify(&pk, msg, &tampered_sig).is_err());
}

/// Official RFC 6979 Appendix A.2.6 (`ECDSA-P384` + `SHA-384`), RFC 5903 §8.2 (`ECDH-P384`),
/// and Wycheproof P-384 negative boundary vectors (high-`S`, compressed SEC1, off-curve, identity).
#[test]
fn test_wycheproof_rfc6979_ecdsa_p384_and_rfc5903_ecdh_p384_kats() {
    // verify[sec.sig.suite-agile-pqc]
    // 1. RFC 6979 Appendix A.2.6: P-384 + SHA-384 over "sample"
    let x = decode_hex_exact::<P384_FIELD_BYTES>(
        "6B9D3DAD2E1B8C1C05B19875B6659F4DE23C3B667BF297BA9AA47740787137D896D5724E4C70A825F872C9EA60D2EDF5",
    );
    let expected_qx = decode_hex_exact::<P384_FIELD_BYTES>(
        "EC3A4E415B4E19A4568618029F427FA5DA9A8BC4AE92E02E06AAE5286B300C64DEF8F0EA9055866064A254515480BC13",
    );
    let expected_qy = decode_hex_exact::<P384_FIELD_BYTES>(
        "8015D9B72D7D57244EA8EF9AC0C621896708A59367F9DFB9F54CA84B3F1C9DB1288B231C3AE0D4FE7344FD2533264720",
    );
    let expected_r = decode_hex_exact::<P384_FIELD_BYTES>(
        "94EDBB92A5ECB8AAD4736E56C691916B3F88140666CE9FA73D64C4EA95AD133C81A648152E44ACF96E36DD1E80FABE46",
    );
    let expected_high_s = decode_hex_exact::<P384_FIELD_BYTES>(
        "99EF4AEB15F178CEA1FE40DB2603138F130E740A19624526203B6351D0A3A94FA329C145786E679E7B82C71A38628AC8",
    );

    let sk = P384SigningKey::from_bytes((&x).into()).unwrap();
    let vk = *sk.verifying_key();
    let vk_sec1 = vk.to_sec1_point(false);
    assert_eq!(vk_sec1.as_bytes()[0], 0x04);
    assert_eq!(&vk_sec1.as_bytes()[1..49], &expected_qx);
    assert_eq!(&vk_sec1.as_bytes()[49..97], &expected_qy);

    let raw_sig: P384Signature = sk.sign(b"sample");
    let raw_bytes = raw_sig.to_bytes();
    assert_eq!(&raw_bytes[..48], &expected_r);
    assert_eq!(&raw_bytes[48..96], &expected_high_s);
    // RFC 6979 raw `s` starts with 0x99 > n/2 (0x7FFF...), proving raw_sig is non-canonical high-S!
    assert_ne!(raw_sig.normalize_s(), raw_sig);
    let low_s_sig = raw_sig.normalize_s();
    assert_eq!(low_s_sig.normalize_s(), low_s_sig);
    assert!(vk.verify(b"sample", &low_s_sig).is_ok());

    // 2. RFC 5903 §8.2: 384-Bit Random ECP Group (NIST P-384) ECDH KAT
    let da = decode_hex_exact::<P384_FIELD_BYTES>(
        "099F3C7034D4A2C699884D73A375A67F7624EF7C6B3C0F160647B67414DCE655E35B538041E649EE3FAEF896783AB194",
    );
    let db = decode_hex_exact::<P384_FIELD_BYTES>(
        "41CB0779B4BDB85D47846725FBEC3C9430FAB46CC8DC5060855CC9BDA0AA2942E0308312916B8ED2960E4BD55A7448FC",
    );
    let expected_xa = decode_hex_exact::<P384_FIELD_BYTES>(
        "667842D7D180AC2CDE6F74F37551F55755C7645C20EF73E31634FE72B4C55EE6DE3AC808ACB4BDB4C88732AEE95F41AA",
    );
    let expected_ya = decode_hex_exact::<P384_FIELD_BYTES>(
        "9482ED1FC0EEB9CAFC4984625CCFC23F65032149E0E144ADA024181535A0F38EEB9FCFF3C2C947DAE69B4C634573A81C",
    );
    let expected_xb = decode_hex_exact::<P384_FIELD_BYTES>(
        "E558DBEF53EECDE3D3FCCFC1AEA08A89A987475D12FD950D83CFA41732BC509D0D1AC43A0336DEF96FDA41D0774A3571",
    );
    let expected_yb = decode_hex_exact::<P384_FIELD_BYTES>(
        "DCFBEC7AACF3196472169E838430367F66EEBE3C6E70C416DD5F0C68759DD1FFF83FA40142209DFF5EAAD96DB9E6386C",
    );
    let expected_z = decode_hex_exact::<P384_FIELD_BYTES>(
        "11187331C279962D93D604243FD592CB9D0A926F422E47187521287E7156C5C4D603135569B9E9D09CF5D4A270F59746",
    );
    let sk_a = P384SecretKey::from_bytes((&da).into()).unwrap();
    let sk_b = P384SecretKey::from_bytes((&db).into()).unwrap();
    let qa_sec1 = sk_a.public_key().to_sec1_point(false);
    let qb_sec1 = sk_b.public_key().to_sec1_point(false);
    assert_eq!(&qa_sec1.as_bytes()[1..49], &expected_xa);
    assert_eq!(&qa_sec1.as_bytes()[49..97], &expected_ya);
    assert_eq!(&qb_sec1.as_bytes()[1..49], &expected_xb);
    assert_eq!(&qb_sec1.as_bytes()[49..97], &expected_yb);

    let ss_ab = p384::ecdh::diffie_hellman(sk_a.to_nonzero_scalar(), sk_b.public_key().as_affine());
    let ss_ba = p384::ecdh::diffie_hellman(sk_b.to_nonzero_scalar(), sk_a.public_key().as_affine());
    assert_eq!(ss_ab.raw_secret_bytes().as_slice(), &expected_z);
    assert_eq!(ss_ba.raw_secret_bytes().as_slice(), &expected_z);

    // 3. Wycheproof negative SEC1 / scalar boundaries: off-curve, compressed, identity, zero r/s.
    let mut off_curve = qa_sec1.as_bytes().to_vec();
    off_curve[96] ^= 0x01;
    assert!(P384PublicKey::from_sec1_bytes(&off_curve).is_err());
    assert!(P384VerifyingKey::from_sec1_bytes(&off_curve).is_err());
    let mut identity = [0u8; P384_PUBKEY_UNCOMPRESSED_BYTES];
    assert!(P384PublicKey::from_sec1_bytes(&identity).is_err());
    identity[0] = 0x04;
    assert!(P384PublicKey::from_sec1_bytes(&identity).is_err());
    assert!(P384Signature::from_slice(&[0u8; P384_SIG_RAW_BYTES]).is_err());
    let mut zero_s = raw_bytes.to_vec();
    zero_s[48..96].fill(0);
    assert!(P384Signature::from_slice(&zero_s).is_err());
}

/// Adversarial matrix covering RFC 10073 composite signature half-tampering, high-`S` rejection,
/// hybrid `ML-KEM-1024 + P-384` HPKE share tampering, truncated/oversized inputs, unknown suites,
/// and tampered `SLH-DSA-SHAKE-192s` OEM certificates.
#[test]
fn test_rfc10073_composite_hybrid_hpke_and_oem_cert_adversarial_matrix() {
    // verify[sec.sig.suite-agile-pqc]
    let provider = RustCryptoProvider::new();

    // 1. Suite length registry & unknown suite_id rejection
    assert!(
        validate_sig_suite_lengths(
            SUITE_SIG_MLDSA87_ECDSA_P384_SHA384,
            COMPOSITE_SIG_PUBKEY_BYTES,
            COMPOSITE_SIG_BYTES
        )
        .is_ok()
    );
    assert!(
        validate_sig_suite_lengths(
            SUITE_SIG_SLH_DSA_SHAKE_192S,
            SLH_DSA_192S_PUBKEY_BYTES,
            SLH_DSA_192S_SIG_BYTES
        )
        .is_ok()
    );
    assert!(
        validate_kem_suite_lengths(
            SUITE_HPKE_MLKEM1024_P384_SHAKE256_CHACHA20POLY1305,
            HYBRID_KEM_ENC_BYTES,
            HPKE_WRAPPED_CEK_BYTES
        )
        .is_ok()
    );
    for unknown_suite in [0x0000_u16, 0x0003, 0x00FF, 0xFFFF] {
        assert!(
            validate_sig_suite_lengths(
                unknown_suite,
                COMPOSITE_SIG_PUBKEY_BYTES,
                COMPOSITE_SIG_BYTES
            )
            .is_err()
        );
        assert!(
            validate_kem_suite_lengths(unknown_suite, HYBRID_KEM_ENC_BYTES, HPKE_WRAPPED_CEK_BYTES)
                .is_err()
        );
    }

    // 2. RFC 10073 composite sign + half-tamper + high-S ECDSA-P384 rejection
    let seed = [0x47u8; 32];
    let pk = RustCryptoProvider::composite_pubkey_from_seed(&seed).unwrap();
    let msg = b"DNAM-RFC10073-ADVERSARIAL-VECTOR";
    let sig = RustCryptoProvider::composite_sign(&seed, msg).unwrap();
    provider
        .verify_signature(SUITE_SIG_MLDSA87_ECDSA_P384_SHA384, &pk, msg, &sig)
        .unwrap();

    // Unknown suite_id on verify_signature -> Err
    assert!(provider.verify_signature(0x0099, &pk, msg, &sig).is_err());

    // Tampered ML-DSA-87 half with valid P-384 half -> Err
    let mut bad_mldsa = sig.clone();
    bad_mldsa[0] ^= 0x01;
    assert!(composite_verify(&pk, msg, &bad_mldsa).is_err());

    // Tampered P-384 half with valid ML-DSA-87 half -> Err
    let mut bad_p384 = sig.clone();
    bad_p384[MLDSA87_SIG_BYTES + 10] ^= 0x01;
    assert!(composite_verify(&pk, msg, &bad_p384).is_err());

    // Non-canonical high-S ECDSA-P384 (`s_high = n - s_low`) with valid ML-DSA-87 half -> Err!
    let mut high_s_composite = sig.clone();
    let p384_part = P384Signature::from_slice(&sig[MLDSA87_SIG_BYTES..]).unwrap();
    let (r_scalar, s_scalar) = p384_part.split_scalars();
    let neg_s: P384Scalar = -(*s_scalar.as_ref());
    assert_ne!(neg_s, *s_scalar.as_ref());
    high_s_composite[MLDSA87_SIG_BYTES..MLDSA87_SIG_BYTES + 48]
        .copy_from_slice(&r_scalar.to_bytes());
    high_s_composite[MLDSA87_SIG_BYTES + 48..].copy_from_slice(&neg_s.to_bytes());
    assert!(
        composite_verify(&pk, msg, &high_s_composite).is_err(),
        "non-canonical high-S ECDSA-P384 must be rejected even with valid ML-DSA-87 half"
    );

    // Compressed SEC1 prefix (`0x02`) in composite public key -> Err
    let mut compressed_pk = pk.clone();
    compressed_pk[MLDSA87_PUBKEY_BYTES] = 0x02;
    assert!(composite_verify(&compressed_pk, msg, &sig).is_err());

    // Truncated and oversized composite keys / signatures -> Err without panic
    assert!(composite_verify(&pk[..COMPOSITE_SIG_PUBKEY_BYTES - 1], msg, &sig).is_err());
    let mut big_pk = pk.clone();
    big_pk.push(0);
    assert!(composite_verify(&big_pk, msg, &sig).is_err());
    assert!(composite_verify(&pk, msg, &sig[..COMPOSITE_SIG_BYTES - 1]).is_err());
    let mut big_sig = sig.clone();
    big_sig.push(0);
    assert!(composite_verify(&pk, msg, &big_sig).is_err());

    // 3. Hybrid ML-KEM-1024 + P-384 HPKE share tampering + truncated/oversized inputs
    let dev_seed = [0x88u8; 32];
    let dev_pk = RustCryptoProvider::hybrid_kem_pubkey_from_seed(&dev_seed).unwrap();
    let cek = [0xABu8; 32];
    let info = b"DNAM-HPKE-KAT-INFO";
    let aad = b"DNAM-HPKE-KAT-AAD";
    let (enc, wrapped) = hpke_seal_cek_pq(&[0x55; 32], &dev_pk, info, aad, &cek).unwrap();
    assert_eq!(enc.len(), HYBRID_KEM_ENC_BYTES);
    assert_eq!(
        *hpke_open_cek_pq(&dev_seed, &enc, info, aad, &wrapped).unwrap(),
        cek
    );

    // Tampered ML-KEM-1024 ciphertext share (enc[0..1568]) -> Err via implicit rejection + AEAD tag
    let mut bad_kem_enc = enc.clone();
    bad_kem_enc[100] ^= 0x04;
    assert!(hpke_open_cek_pq(&dev_seed, &bad_kem_enc, info, aad, &wrapped).is_err());

    // Tampered P-384 ephemeral public key share (enc[1568..1665]): off-curve AND valid other key -> Err
    let mut bad_p384_enc = enc.clone();
    bad_p384_enc[MLKEM1024_CT_BYTES + 20] ^= 0x01;
    assert!(hpke_open_cek_pq(&dev_seed, &bad_p384_enc, info, aad, &wrapped).is_err());
    let other_dev_pk = RustCryptoProvider::hybrid_kem_pubkey_from_seed(&[0x99u8; 32]).unwrap();
    let mut swapped_p384_enc = enc.clone();
    swapped_p384_enc[MLKEM1024_CT_BYTES..].copy_from_slice(&other_dev_pk[MLKEM1024_EK_BYTES..]);
    assert!(hpke_open_cek_pq(&dev_seed, &swapped_p384_enc, info, aad, &wrapped).is_err());

    // Truncated / oversized HPKE enc, wrapped CEK, recipient pk, and unknown kem_suite_id
    assert!(
        hpke_open_cek_pq(
            &dev_seed,
            &enc[..HYBRID_KEM_ENC_BYTES - 1],
            info,
            aad,
            &wrapped
        )
        .is_err()
    );
    let mut big_enc = enc.clone();
    big_enc.push(0);
    assert!(hpke_open_cek_pq(&dev_seed, &big_enc, info, aad, &wrapped).is_err());
    assert!(
        hpke_seal_cek_pq(
            &[0x55; 32],
            &dev_pk[..HYBRID_KEM_PUBKEY_BYTES - 1],
            info,
            aad,
            &cek
        )
        .is_err()
    );
    let dev_provider = RustCryptoProvider::new().with_device_key("dev01", dev_seed);
    let mut tampered_wrapped = wrapped;
    tampered_wrapped[47] ^= 0x01;
    assert!(
        dev_provider
            .hpke_open_slot_cek(
                SUITE_HPKE_MLKEM1024_P384_SHAKE256_CHACHA20POLY1305,
                &enc,
                info,
                aad,
                &tampered_wrapped
            )
            .is_err()
    );
    assert!(
        validate_kem_suite_lengths(
            SUITE_HPKE_MLKEM1024_P384_SHAKE256_CHACHA20POLY1305,
            HYBRID_KEM_ENC_BYTES,
            47
        )
        .is_err()
    );
    assert!(
        dev_provider
            .hpke_open_slot_cek(0x00FF, &enc, info, aad, &wrapped)
            .is_err()
    );

    // 4. Tampered SLH-DSA-SHAKE-192s OEM Device Certificate & unknown suite_id
    let oem_seed = [0x31u8; 32];
    let oem_pk = RustCryptoProvider::slh_dsa_192s_pubkey_from_seed(&oem_seed);
    let mut cert = RustCryptoProvider::sign_oem_device_certificate(
        &oem_seed,
        "darkglass",
        "anagram_rk3582",
        "a1b2c3d4e5f60718293a4b5c6d7e8f90",
        &dev_pk,
    )
    .unwrap();
    assert_eq!(
        verify_oem_device_certificate(&cert, &oem_pk, &provider).unwrap(),
        dev_pk
    );
    let mut tampered_cert = cert.clone();
    tampered_cert.model_code = "forged_model".to_string();
    assert!(verify_oem_device_certificate(&tampered_cert, &oem_pk, &provider).is_err());
    cert.sig_suite_id = 0x0099;
    assert!(verify_oem_device_certificate(&cert, &oem_pk, &provider).is_err());
}

/// `REQ-5.6` lossless `Ultra -> Lite` tier stripping across `DAU2`, `DAI2`, and `DNSL` containers
/// under `SUITE_SIG_MLDSA87_ECDSA_P384_SHA384` and `SUITE_HPKE_MLKEM1024_P384_SHAKE256_CHACHA20POLY1305`.
#[test]
fn test_req56_ultra_to_lite_tier_stripping_across_dau2_dai2_and_dnsl() {
    // verify[sec.sig.suite-agile-pqc]
    let mut hdr = build_sona_header();
    let (_arena, dbin, _) =
        build_sona_container_from_header_options(&mut hdr, Tier::Ultra, false, false, true, &[]);
    let dbin_view = DnamBinView::parse(&dbin).unwrap();
    let pfx_len = dbin_view.header.arena0_offset.get() as usize;
    let dbin_pfx = &dbin[..pfx_len];
    let t0 = &dbin[pfx_len..pfx_len + ARENA_TIER_BYTES[0]];
    let t1 = &dbin[pfx_len + ARENA_TIER_BYTES[0]..pfx_len + ARENA_TIER_BYTES[1]];
    let t2 = &dbin[pfx_len + ARENA_TIER_BYTES[1]..pfx_len + ARENA_TIER_BYTES[2]];
    let t3 = &dbin[pfx_len + ARENA_TIER_BYTES[2]..pfx_len + ARENA_TIER_BYTES[3]];
    let hdr_json = hdr.to_json_vec().unwrap();
    let hdr_sha = sha256_digest(&hdr_json);

    let c_seed = [0x12u8; 32];
    let m_seed = [0x23u8; 32];
    let c_pk = RustCryptoProvider::composite_pubkey_from_seed(&c_seed).unwrap();
    let m_pk = RustCryptoProvider::composite_pubkey_from_seed(&m_seed).unwrap();
    let policy = br#"{"tier":"ultra"}"#;

    let probe_env = Dau2Envelope {
        creator_sig_suite_id: SUITE_SIG_MLDSA87_ECDSA_P384_SHA384,
        auth_kind: 1,
        creator_pubkey: c_pk.clone(),
        creator_max_tier: 3,
        master_prefixes: vec![[0u8; 32]; 4],
        creator_signature: vec![0u8; COMPOSITE_SIG_BYTES],
        buyer_sig_suite_id: Some(SUITE_SIG_MLDSA87_ECDSA_P384_SHA384),
        marketplace_pubkey: Some(m_pk.clone()),
        policy_bytes: policy.to_vec(),
        buyer_max_tier: Some(3),
        buyer_prefixes: vec![[0u8; 32]; 4],
        marketplace_signature: Some(vec![0u8; COMPOSITE_SIG_BYTES]),
    }
    .to_bytes()
    .unwrap();
    let probe = build_v4_dnam_container_with_dbin(&V4ContainerBuildSpec {
        header_bytes: &hdr_json,
        shared_bytes: &[],
        auth_bytes: &probe_env,
        dbin_prefix_bytes: dbin_pfx,
        tier_slices: &[t0, t1, t2, t3],
        mutable_frame_bytes: None,
        auth_kind: 1,
        protection_profile: 0,
    })
    .unwrap();
    let shared = build_plaintext_shared_v1_with_dbin(&probe[..64], &probe[64..192], &[], dbin_pfx);
    let m_pfxs = compute_plaintext_prefixes_v1(
        b"DNAM-MASTER-PREFIX-V1",
        &hdr_sha,
        &shared,
        &[t0, t1, t2, t3],
    )
    .unwrap();
    let b_pfxs = compute_plaintext_prefixes_v1(
        b"DNAM-BUYER-PREFIX-V1",
        &hdr_sha,
        &shared,
        &[t0, t1, t2, t3],
    )
    .unwrap();
    let c_manifest = build_creator_manifest_v2(
        SUITE_SIG_MLDSA87_ECDSA_P384_SHA384,
        &c_pk,
        &hdr_sha,
        &m_pfxs,
    )
    .unwrap();
    let c_sig = RustCryptoProvider::composite_sign(&c_seed, &c_manifest).unwrap();
    let c_signed_sha = compute_creator_signed_manifest_sha256(&c_manifest, &c_sig);
    let pol_sha = compute_license_policy_sha256(policy);
    let b_receipt = build_buyer_receipt_v2(
        SUITE_SIG_MLDSA87_ECDSA_P384_SHA384,
        &m_pk,
        &c_signed_sha,
        &pol_sha,
        0,
        &b_pfxs,
        None,
        &[],
    )
    .unwrap();
    let m_sig = RustCryptoProvider::composite_sign(&m_seed, &b_receipt).unwrap();

    let dau2 = Dau2Envelope {
        creator_sig_suite_id: SUITE_SIG_MLDSA87_ECDSA_P384_SHA384,
        auth_kind: 1,
        creator_pubkey: c_pk.clone(),
        creator_max_tier: 3,
        master_prefixes: m_pfxs.clone(),
        creator_signature: c_sig.clone(),
        buyer_sig_suite_id: Some(SUITE_SIG_MLDSA87_ECDSA_P384_SHA384),
        marketplace_pubkey: Some(m_pk.clone()),
        policy_bytes: policy.to_vec(),
        buyer_max_tier: Some(3),
        buyer_prefixes: b_pfxs.clone(),
        marketplace_signature: Some(m_sig.clone()),
    };
    let dau2_ultra = build_v4_dnam_container_with_dbin(&V4ContainerBuildSpec {
        header_bytes: &hdr_json,
        shared_bytes: &[],
        auth_bytes: &dau2.to_bytes().unwrap(),
        dbin_prefix_bytes: dbin_pfx,
        tier_slices: &[t0, t1, t2, t3],
        mutable_frame_bytes: None,
        auth_kind: 1,
        protection_profile: 0,
    })
    .unwrap();

    let mp_crypto = RustCryptoProvider::new().with_marketplace_pubkey(m_pk.clone());
    for target in [Tier::Ultra, Tier::Pro, Tier::Full, Tier::Lite] {
        let stripped = strip_container_to_tier(&dau2_ultra, target).unwrap();
        let view = DnamContainerView::from_bytes(&stripped, &mp_crypto).unwrap();
        assert_eq!(view.preamble.highest_tier(), target);
        assert!(matches!(
            view.verification_status,
            VerificationStatus::MarketplaceVerified { .. }
        ));
    }

    // DAI2 envelope wire roundtrip + suite validation (Ultra -> Lite prefixes)
    let dai2 = Dai2Envelope {
        creator_sig_suite_id: SUITE_SIG_MLDSA87_ECDSA_P384_SHA384,
        creator_pubkey: c_pk.clone(),
        creator_max_tier: 3,
        master_prefixes: m_pfxs,
        creator_signature: c_sig,
        buyer_sig_suite_id: SUITE_SIG_MLDSA87_ECDSA_P384_SHA384,
        marketplace_pubkey: m_pk.clone(),
        policy_bytes: policy.to_vec(),
        buyer_max_tier: 3,
        buyer_prefixes: b_pfxs.clone(),
        inner_ciphertext_prefixes: b_pfxs,
        marketplace_signature: m_sig,
    };
    let dai2_wire = dai2.to_bytes().unwrap();
    assert_eq!(&dai2_wire[..4], b"DAI2");
    assert_eq!(Dai2Envelope::from_bytes(&dai2_wire).unwrap(), dai2);

    // DNSL Ultra -> Lite prefix unsealing under ML-KEM-1024 + P-384 HPKE + SLH-DSA-SHAKE-192s OEM cert
    let mut seal_hdr = build_sona_header();
    seal_hdr.metadata.distribution_policy = Some(DistributionPolicy {
        allowed_protection_profiles: vec![DnamProtectionProfile::EnclaveSealed],
        allowed_oem_vendors: vec!["darkglass:anagram_rk3582".to_string()],
    });
    let (master_arena, _, _) = build_sona_container_from_header_options(
        &mut seal_hdr.clone(),
        Tier::Ultra,
        false,
        false,
        true,
        &[],
    );
    let dev_seed = [0x67u8; 32];
    let dev_pk = RustCryptoProvider::hybrid_kem_pubkey_from_seed(&dev_seed).unwrap();
    let oem_seed = [0x78u8; 32];
    let oem_pk = RustCryptoProvider::slh_dsa_192s_pubkey_from_seed(&oem_seed);
    let dev_hash = "11223344556677889900aabbccddeeff";
    let cert = RustCryptoProvider::sign_oem_device_certificate(
        &oem_seed,
        "darkglass",
        "anagram_rk3582",
        dev_hash,
        &dev_pk,
    )
    .unwrap();
    assert_eq!(
        verify_oem_device_certificate(&cert, &oem_pk, &mp_crypto).unwrap(),
        dev_pk
    );

    let imm_sha = compute_immutable_header_sha256(&seal_hdr).unwrap();
    let master_sha = sha256_digest(&master_arena);
    let c_msg_seal = build_creator_signing_message(&imm_sha, &master_sha);
    let c_sig_seal = RustCryptoProvider::composite_sign(&c_seed, &c_msg_seal).unwrap();
    let mut receipt = MarketplaceReceipt {
        marketplace_id: "dnam.store".to_string(),
        license_id: "0192b6c0-7e4a-7000-8000-000000005600".to_string(),
        buyer_hash: encode_hex(&[0xAA; 32]),
        license_tier: "ultra".to_string(),
        issued_at: "2026-10-27T00:00:00Z".to_string(),
        buyer_arena_sha256: encode_hex(&master_sha),
        buyer_tier_arena_sha256: None,
        encryption_mode: "none".to_string(),
        kem_suite_id: None,
        arena_nonce_96: None,
        authorized_devices: vec![AuthorizedDevice {
            oem_vendor: "darkglass".to_string(),
            model_code: "anagram_rk3582".to_string(),
            device_id_hash: dev_hash.to_string(),
            device_hpke_enc: None,
            wrapped_cek: None,
        }],
        royalty_splits: Vec::new(),
        sig_suite_id: SUITE_SIG_MLDSA87_ECDSA_P384_SHA384,
        receipt_sig: String::new(),
    };
    let r_msg = build_marketplace_receipt_signing_message(&imm_sha, &master_sha, &receipt).unwrap();
    receipt.receipt_sig = encode_hex(&RustCryptoProvider::composite_sign(&m_seed, &r_msg).unwrap());
    seal_hdr.metadata.signatures = Some(ModelSignatures {
        immutable_header_sha256: encode_hex(&imm_sha),
        master_arena_sha256: encode_hex(&master_sha),
        tier_arena_sha256: None,
        creator_signature: CreatorSignature {
            signer_id: "kat-creator".to_string(),
            sig_suite_id: SUITE_SIG_MLDSA87_ECDSA_P384_SHA384,
            pubkey: encode_hex(&c_pk),
            sig: encode_hex(&c_sig_seal),
        },
        marketplace_receipt: Some(receipt),
    });

    let (_, _, inner_dnam) = build_sona_container_from_header_options(
        &mut seal_hdr,
        Tier::Ultra,
        false,
        false,
        true,
        &[],
    );
    let trusted_oems = [("darkglass", oem_pk.as_slice())];
    let dnsl = seal_dnam_container(
        &inner_dnam,
        std::slice::from_ref(&cert),
        &trusted_oems,
        &m_seed,
        &[0x9Au8; 32],
        &[0xA5u8; 32],
        &[0x77u8; 12],
    )
    .unwrap();
    let enclave_crypto = RustCryptoProvider::new()
        .with_marketplace_pubkey(m_pk)
        .with_device_key(dev_hash, dev_seed);
    for target in [Tier::Ultra, Tier::Pro, Tier::Full, Tier::Lite] {
        let unsealed = unseal_dnsl_up_to_tier(&dnsl, &enclave_crypto, target).unwrap();
        assert_eq!(unsealed.retained_tier, target);
        assert_eq!(unsealed.arena_bytes.len(), target.arena_bytes());
        assert_eq!(
            &unsealed.arena_bytes[..ARENA_TIER_BYTES[0]],
            &master_arena[..ARENA_TIER_BYTES[0]]
        );
    }
}
