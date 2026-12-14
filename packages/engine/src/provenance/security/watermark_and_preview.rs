//! `DME1` Encrypted Mutable Suffix, Watermark Seed Derivation (`HMAC-SHA256`), Cabinet Tier-Local
//! Structural Fingerprinting & Preview Containment (`ADR-0031`).
//!
//! Canonical Reference: `docs/specs/security/provenance_and_enclave_drm.md` &
//! `docs/specs/security/watermarking_and_marketplace.md` (`ref[sec.drm.dme1-mutable-suffix]`,
//! `ref[sec.drm.protected-inner-framing]`, `ref[sec.watermark.seed-derivation]`,
//! `ref[sec.anticlone.three-gate-pipeline]`, `ref[sec.anticlone.cabinet-fingerprint]`,
//! `ref[sec.preview.containment]`, `ref[sec.preview.royalty-splits]`,
//! `ref[sec.preview.storefront-metadata]`, `ref[sec.edge.data-model]`).

use alloc::collections::BTreeSet;
use alloc::string::String;
use alloc::vec::Vec;

use zerocopy::FromBytes;
use zerocopy::IntoBytes;
use zerocopy::byteorder::little_endian::{U16, U32};

use super::oem_and_drm::{
    Dme1HeaderWire, HpkeSlotEntry, encode_hpke_slot_vector, encode_recipient_key_ids,
};
use crate::container::{encode_domain_field, parse_and_validate_dmu1_frame};
use crate::provenance::pqc::{
    COMPOSITE_SIG_PUBKEY_BYTES, HYBRID_KEM_PUBKEY_BYTES, SUITE_SIG_MLDSA87_ECDSA_P384_SHA384,
};
use crate::provenance::security::hmac_sha256;
use crate::provenance::sha256::sha256_digest;
use crate::schema::{DnamError, RoyaltySplit, reject_if};

/// Builds the 20-byte `DME1` encrypted mutable frame header via [`Dme1HeaderWire`]
/// (`ref[sec.drm.dme1-mutable-suffix]`, `ref[sdk.rust.zerocopy-wire-structs]`).
pub fn build_dme1_header(
    profile: u8,
    recipient_count: u32,
    ciphertext_length: u64,
) -> Result<[u8; 20], DnamError> {
    Ok(Dme1HeaderWire::new(profile, recipient_count, ciphertext_length)?.to_bytes())
}

/// Computes `mutable_wrap_sha256` under `"DNAM-MUTABLE-WRAP-V2"` (`ref[sec.drm.dme1-mutable-suffix]`).
pub fn compute_mutable_wrap_sha256(
    record_context_sha256: &[u8; 32],
    header_20b: &[u8; 20],
    recipients: &[[u8; 32]],
) -> Result<[u8; 32], DnamError> {
    let rec_vec = encode_recipient_key_ids(recipients)?;
    let mut msg = Vec::new();
    msg.extend_from_slice(&encode_domain_field("domain", b"DNAM-MUTABLE-WRAP-V2"));
    msg.extend_from_slice(&encode_domain_field(
        "record_context_sha256",
        record_context_sha256,
    ));
    msg.extend_from_slice(&encode_domain_field("header", header_20b));
    msg.extend_from_slice(&encode_domain_field("recipient_key_ids", &rec_vec));
    Ok(sha256_digest(&msg))
}

/// Builds the `DME1` Slot `i` Info or AAD binding (`domain` = `b"DNAM-MUTABLE-HPKE-INFO-V2"` or
/// `b"DNAM-MUTABLE-HPKE-AAD-V2"`, `ref[sec.drm.dme1-mutable-suffix]`).
pub fn build_mutable_hpke_binding_v2(
    domain: &[u8],
    mutable_wrap_sha256: &[u8; 32],
    slot_index: u32,
    recipient_key_sha256: &[u8; 32],
) -> Result<Vec<u8>, DnamError> {
    reject_if(
        domain != b"DNAM-MUTABLE-HPKE-INFO-V2" && domain != b"DNAM-MUTABLE-HPKE-AAD-V2",
        "invalid mutable HPKE binding",
    )?;
    let mut out = Vec::new();
    out.extend_from_slice(&encode_domain_field("domain", domain));
    out.extend_from_slice(&encode_domain_field(
        "mutable_wrap_sha256",
        mutable_wrap_sha256,
    ));
    out.extend_from_slice(&encode_domain_field(
        "slot_index",
        U32::new(slot_index).as_bytes(),
    ));
    out.extend_from_slice(&encode_domain_field(
        "recipient_key_sha256",
        recipient_key_sha256,
    ));
    Ok(out)
}

/// Builds the `"DNAM-MUTABLE-CONTENT-V2"` AEAD AAD (`ref[sec.drm.dme1-mutable-suffix]`).
pub fn build_mutable_content_aad_v2(
    mutable_wrap_sha256: &[u8; 32],
    slots: &[HpkeSlotEntry],
) -> Result<Vec<u8>, DnamError> {
    let s_vec = encode_hpke_slot_vector(slots)?;
    let mut out = Vec::new();
    out.extend_from_slice(&encode_domain_field("domain", b"DNAM-MUTABLE-CONTENT-V2"));
    out.extend_from_slice(&encode_domain_field(
        "mutable_wrap_sha256",
        mutable_wrap_sha256,
    ));
    out.extend_from_slice(&encode_domain_field("slots", &s_vec));
    Ok(out)
}

/// Validates and parses the decrypted `DME1` plaintext
/// `u32le(N) || recipient_public_key[0..N][1665] || DMU1` against the signed `recipients`
/// (`SHA-256` key digests, `ref[sec.drm.dme1-mutable-suffix]`).
pub fn parse_dme1_decrypted_plaintext(
    plaintext: &[u8],
    recipients: &[[u8; 32]],
) -> Result<serde_json::Value, DnamError> {
    let (count_wire, after_count) = U32::read_from_prefix(plaintext)
        .map_err(|_| DnamError::SchemaValidationError("invalid mutable plaintext".into()))?;
    let count = count_wire.get() as usize;
    let key_bytes = HYBRID_KEM_PUBKEY_BYTES
        .checked_mul(count)
        .ok_or_else(|| DnamError::SchemaValidationError("mutable plaintext overflow".into()))?;
    reject_if(
        count != recipients.len() || !(1..=16).contains(&count) || key_bytes > after_count.len(),
        "invalid mutable plaintext",
    )?;
    let (key_slice, dmu1_bytes) = after_count.split_at(key_bytes);
    let mut digests = Vec::with_capacity(count);
    for key in key_slice.as_chunks::<HYBRID_KEM_PUBKEY_BYTES>().0 {
        digests.push(sha256_digest(key));
    }
    reject_if(digests.as_slice() != recipients, "recipient key mismatch")?;
    encode_recipient_key_ids(&digests)?;
    parse_and_validate_dmu1_frame(dmu1_bytes)
}

/// Computes `logical_metadata_sha256` over a `DNPL` logical metadata prefix (`"DNAM-LOGICAL-METADATA-V1"`,
/// `ref[sec.drm.protected-inner-framing]`).
pub fn compute_logical_metadata_sha256(dnpl_prefix: &[u8]) -> [u8; 32] {
    let mut msg = Vec::new();
    msg.extend_from_slice(&encode_domain_field("domain", b"DNAM-LOGICAL-METADATA-V1"));
    msg.extend_from_slice(&encode_domain_field("logical_prefix", dnpl_prefix));
    sha256_digest(&msg)
}

/// Suite-agile scope parameters for tier-scoped watermark seed derivation
/// (`ref[sec.watermark.seed-derivation]`, `ref[sec.sig.suite-agile-pqc]`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WatermarkSeedScope {
    pub sig_suite_id: u16,
    pub marketplace_pubkey: Vec<u8>,
    pub watermark_key_id: [u8; 16],
    pub creator_signed_manifest_sha256: [u8; 32],
    pub model_id: [u8; 16],
    pub watermark_profile_sha256: [u8; 32],
    pub owning_tier: u8,
}

/// Computes `watermark_profile_sha256` under `"DNAM-WM-PROFILE-V1"` (`ref[sec.watermark.seed-derivation]`).
pub fn compute_watermark_profile_sha256(profile_bytes: &[u8]) -> [u8; 32] {
    let mut msg = Vec::new();
    msg.extend_from_slice(&encode_domain_field("domain", b"DNAM-WM-PROFILE-V1"));
    msg.extend_from_slice(&encode_domain_field("profile", profile_bytes));
    sha256_digest(&msg)
}

/// Builds the suite-agile domain-separated watermark seed message (`"DNAM-WM-SHARED-SEED-V2"` or
/// `"DNAM-WM-BUYER-SEED-V2"`, `ref[sec.watermark.seed-derivation]`).
pub fn build_watermark_seed_message_v2(
    scope: &WatermarkSeedScope,
    buyer_license_and_id: Option<(&[u8; 16], &[u8; 16])>,
) -> Result<Vec<u8>, DnamError> {
    reject_if(
        scope.owning_tier > 3
            || scope.sig_suite_id != SUITE_SIG_MLDSA87_ECDSA_P384_SHA384
            || scope.marketplace_pubkey.len() != COMPOSITE_SIG_PUBKEY_BYTES,
        "invalid watermark seed scope",
    )?;
    let domain: &[u8] = if buyer_license_and_id.is_none() {
        b"DNAM-WM-SHARED-SEED-V2"
    } else {
        b"DNAM-WM-BUYER-SEED-V2"
    };
    let mut msg = Vec::with_capacity(512 + scope.marketplace_pubkey.len());
    msg.extend_from_slice(&encode_domain_field("domain", domain));
    msg.extend_from_slice(&encode_domain_field(
        "sig_suite_id",
        U16::new(scope.sig_suite_id).as_bytes(),
    ));
    msg.extend_from_slice(&encode_domain_field(
        "marketplace_pubkey",
        &scope.marketplace_pubkey,
    ));
    msg.extend_from_slice(&encode_domain_field(
        "watermark_key_id",
        &scope.watermark_key_id,
    ));
    msg.extend_from_slice(&encode_domain_field(
        "creator_signed_manifest_sha256",
        &scope.creator_signed_manifest_sha256,
    ));
    msg.extend_from_slice(&encode_domain_field("model_id", &scope.model_id));
    msg.extend_from_slice(&encode_domain_field(
        "watermark_profile_sha256",
        &scope.watermark_profile_sha256,
    ));
    msg.extend_from_slice(&encode_domain_field("owning_tier", &[scope.owning_tier]));
    if let Some((license_id, buyer_id)) = buyer_license_and_id {
        msg.extend_from_slice(&encode_domain_field("license_id", license_id));
        msg.extend_from_slice(&encode_domain_field("buyer_id", buyer_id));
    }
    Ok(msg)
}

/// Derives the 32-byte shared codebook or buyer-specific watermark seed via `HMAC-SHA256(key, msg)`
/// (`ref[sec.watermark.seed-derivation]`).
pub fn derive_watermark_seed_hmac_sha256(
    key: &[u8; 32],
    scope: &WatermarkSeedScope,
    buyer_license_and_id: Option<(&[u8; 16], &[u8; 16])>,
) -> Result<[u8; 32], DnamError> {
    let msg = build_watermark_seed_message_v2(scope, buyer_license_and_id)?;
    Ok(hmac_sha256(key, &msg))
}

/// Extracts the gauge-invariant tier-local coupled post-`S_3` modal & `1x` `T` reflection
/// fingerprint component (`120` `f64` invariants per tier: `16 * 4 = 64` reflection invariants from
/// `256 B` [`dnam_vm::bin::TransportReflectionBank16Wire`] + `8 * 7 = 56` top-8 Q-ranked post-`S_3`
/// `[L_4, L_5]` modal invariants from `[1, 1, 2, 4]` [`dnam_vm::bin::SonaV5AtomicStripWire`] strips;
/// `ref[sec.anticlone.cabinet-fingerprint]`):
/// `[(tau_refl_48k, refl_damp_log2_fc, refl_gain_L, refl_gain_R) x 16, (r_pole, k_damp, floor_1e2(log2_fc), |b_modal*c_lp_l|, |b_modal*c_bp_l|, |b_modal*c_lp_r|, |b_modal*c_bp_r|) x 8]`.
pub fn extract_cabinet_tier_fingerprint_component(
    refl_bank_bytes: &[u8],
    strip_slice_bytes: &[u8],
    added_modes: usize,
) -> Result<Vec<f64>, DnamError> {
    use dnam_kernels::{
        SONA_V5_L4_READOUT_OFFSET, SONA_V5_L5_READOUT_OFFSET, fp16_to_f32,
        prewarp_tan_pi_f_over_fs_f32,
    };
    use dnam_vm::bin::{
        SONA_V5_STRIP_WIRE_BYTES, SonaV5AtomicStripWire,
        TRANSPORT_REFLECTION_BANK16_WIRE_BYTES as TRANSPORT_REFL_BANK16_WIRE_BYTES,
        TransportReflectionBank16Wire,
    };
    use dnam_vm::math::powf_f64;
    use zerocopy::FromBytes;

    let added_strips = match added_modes {
        8 => 1_usize,
        16 => 2_usize,
        32 => 4_usize,
        _ => {
            return Err(DnamError::SchemaValidationError(
                "incorrect added_modes".into(),
            ));
        }
    };
    reject_if(
        !matches!(refl_bank_bytes.len(), 0 | TRANSPORT_REFL_BANK16_WIRE_BYTES)
            || strip_slice_bytes.len() != added_strips * SONA_V5_STRIP_WIRE_BYTES,
        "incorrect tier-local slice length",
    )?;
    let mut values = Vec::with_capacity(if refl_bank_bytes.is_empty() { 0 } else { 64 } + 8 * 7);
    if !refl_bank_bytes.is_empty() {
        let refl =
            TransportReflectionBank16Wire::ref_from_bytes(refl_bank_bytes).map_err(|_| {
                DnamError::SchemaValidationError("invalid reflection bank slice".into())
            })?;
        for tap in 0..16 {
            for w in [
                refl.delay_samples_48k[tap],
                refl.damp_log2_fc_hz[tap],
                refl.gain_l_f32[tap],
                refl.gain_r_f32[tap],
            ] {
                let v = f64::from(w.get());
                reject_if(!v.is_finite(), "nonfinite reflection value")?;
                values.push(if v == 0.0 { 0.0 } else { v });
            }
        }
    }

    let strips = <[SonaV5AtomicStripWire]>::ref_from_bytes(strip_slice_bytes)
        .map_err(|_| DnamError::SchemaValidationError("invalid strip slice length".into()))?;
    let mut modal_rows: Vec<(f64, [f64; 7])> = Vec::with_capacity(added_modes);
    for strip in strips {
        for post_stage in 0..2 {
            let stage_l = &strip.stages_l[4 + post_stage];
            let ro_base = if post_stage == 0 {
                SONA_V5_L4_READOUT_OFFSET
            } else {
                SONA_V5_L5_READOUT_OFFSET
            };
            for lane in 0..4 {
                let m_idx = post_stage * 4 + lane;
                let k_val = f64::from(fp16_to_f32(stage_l.k_fp16[lane].get()));
                let log2_fc = f64::from(stage_l.log2_fc_hz[lane].get());
                let b_raw = f64::from(strip.post_s3_b_modal_f32[m_idx].get());
                let w_lp_l = f64::from(strip.w_ro_lr_f32[0][ro_base + lane].get());
                let w_bp_l = f64::from(strip.w_ro_lr_f32[0][ro_base + 4 + lane].get());
                let w_lp_r = f64::from(strip.w_ro_lr_f32[1][ro_base + lane].get());
                let w_bp_r = f64::from(strip.w_ro_lr_f32[1][ro_base + 4 + lane].get());
                for v in [k_val, log2_fc, b_raw, w_lp_l, w_bp_l, w_lp_r, w_bp_r] {
                    reject_if(!v.is_finite(), "nonfinite modal value")?;
                }
                let b_modal = if b_raw == 0.0 { 1.0 } else { b_raw };
                let fc_hz = powf_f64(2.0, log2_fc.clamp(core::f64::consts::LOG2_10, 15.5))
                    .clamp(10.0, 46_080.0);
                let g = f64::from(prewarp_tan_pi_f_over_fs_f32((fc_hz / 96_000.0) as f32));
                let k_nonneg = k_val.abs();
                let r_sq = ((1.0 - k_nonneg * g + g * g) / (1.0 + k_nonneg * g + g * g))
                    .clamp(0.0, 0.999_999);
                let r_pole = crate::schema::cold_sqrt_f64(r_sq);
                let row = [
                    r_pole,
                    k_nonneg,
                    crate::provenance::fingerprint::quantize_pole_angle_1e2(log2_fc),
                    (b_modal * w_lp_l).abs(),
                    (b_modal * w_bp_l).abs(),
                    (b_modal * w_lp_r).abs(),
                    (b_modal * w_bp_r).abs(),
                ];
                for item in row {
                    reject_if(!item.is_finite(), "nonfinite fingerprint product")?;
                }
                modal_rows.push((k_nonneg, row));
            }
        }
    }
    modal_rows.sort_by(|a, b| {
        a.0.total_cmp(&b.0)
            .then_with(|| b.1[2].total_cmp(&a.1[2]))
            .then_with(|| b.1[3].total_cmp(&a.1[3]))
    });
    for (_, row) in modal_rows.into_iter().take(8) {
        for item in row {
            values.push(if item == 0.0 { 0.0 } else { item });
        }
    }
    Ok(values)
}

/// Decision outcome of the Stage B anti-cloning ingestion gate (`ref[sec.anticlone.three-gate-pipeline]`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AnticloneGateAction {
    /// Fingerprint did not match known protected models; proceed to Stage C / admit.
    NoMatchProceed,
    /// Buyer watermark matched, but no independent device-source evidence: flag license for review,
    /// never perform blind hardware device revocation.
    FlagLicenseHoldForReview,
    /// Buyer watermark matched AND independent device-source evidence confirmed: revoke identified
    /// device from future licensing only (existing offline issuances remain valid per `ref[sec.sig.offline-auth]`).
    RevokeIdentifiedDeviceFutureLicensingOnly,
}

/// Evaluates the evidence-based revocation rule in the 3-stage anti-cloning gate
/// (`ref[sec.anticlone.three-gate-pipeline]`, `ref[sec.sig.offline-auth]`).
#[inline]
pub const fn evaluate_anticlone_revocation_policy(
    fingerprint_matched: bool,
    buyer_watermark_identified: bool,
    independent_device_source_evidence: bool,
) -> AnticloneGateAction {
    if !fingerprint_matched || !buyer_watermark_identified {
        AnticloneGateAction::NoMatchProceed
    } else if independent_device_source_evidence {
        AnticloneGateAction::RevokeIdentifiedDeviceFutureLicensingOnly
    } else {
        AnticloneGateAction::FlagLicenseHoldForReview
    }
}

/// Computes the bounded single-control preview window `[start, end] = [anchor - delta, anchor + delta] ∩ [safe_lo, safe_hi]`
/// (`0 < delta <= 0.15`, `0 <= safe_lo <= anchor <= safe_hi <= 1`, `start < end`, `ref[sec.preview.containment]`).
pub fn compute_preview_single_control_window(
    anchor: f64,
    delta: f64,
    safe_bounds: (f64, f64),
) -> Result<(f64, f64), DnamError> {
    let (lo, hi) = safe_bounds;
    reject_if(
        !(0.0 <= lo && lo <= anchor && anchor <= hi && hi <= 1.0 && delta > 0.0 && delta <= 0.15),
        "invalid preview bounds",
    )?;
    let start = lo.max(anchor - delta);
    let end = hi.min(anchor + delta);
    reject_if(start >= end, "no responsive preview interval")?;
    Ok((start, end))
}

/// Validates that a single-switch preview exposes at most two distinct options (`preset` and
/// `alternative`), both of which are observed, active, and safe (`ref[sec.preview.containment]`).
pub fn validate_preview_single_switch_options<'a>(
    preset: &'a str,
    alternative: &'a str,
    observed: &BTreeSet<&str>,
    active: &BTreeSet<&str>,
    safe: &BTreeSet<&str>,
) -> Result<(&'a str, &'a str), DnamError> {
    reject_if(preset == alternative, "preview options are not distinct")?;
    for opt in [preset, alternative] {
        reject_if(
            !observed.contains(opt) || !active.contains(opt) || !safe.contains(opt),
            "preview options are not distinct, observed, active and safe",
        )?;
    }
    Ok((preset, alternative))
}

/// Validates that `license_tier` is one of `"free"`, `"personal"`, `"commercial_studio"`, or
/// `"oem_bundle"`, and that `royalty_splits` sum to exactly `10,000` bps (`100%`, `ref[sec.preview.royalty-splits]`).
pub fn validate_license_tier_and_royalty_splits(
    license_tier: &str,
    splits: &[RoyaltySplit],
) -> Result<(), DnamError> {
    reject_if(
        !matches!(
            license_tier,
            "free" | "personal" | "commercial_studio" | "oem_bundle"
        ),
        "invalid license_tier",
    )?;
    reject_if(splits.is_empty(), "empty royalty_splits")?;
    let mut total_bps = 0u32;
    for s in splits {
        reject_if(
            s.recipient_id.is_empty() || s.role.is_empty() || s.share_bps == 0,
            "invalid royalty_split entry",
        )?;
        total_bps += s.share_bps as u32;
    }
    reject_if(total_bps != 10_000, "royalty_splits must sum to 10000 bps")?;
    Ok(())
}

/// Extracts the `"dnam.store"` storefront metadata object from `user_metadata` (`ref[sec.preview.storefront-metadata]`).
pub fn extract_storefront_metadata(
    user_metadata: &serde_json::Map<String, serde_json::Value>,
) -> Option<&serde_json::Map<String, serde_json::Value>> {
    user_metadata.get("dnam.store")?.as_object()
}

#[cfg(test)]
mod spec_tests {
    use crate::container::ARENA_OFFSET_ULTRA_END;
    use crate::provenance::pqc::{COMPOSITE_SIG_PUBKEY_BYTES, SUITE_SIG_MLDSA87_ECDSA_P384_SHA384};
    use crate::provenance::{
        AnticloneGateAction, KAUTZ_TOTAL_CHANNELS, WatermarkSeedScope,
        apply_isometric_gauge_watermark, apply_sona_sign_gauge_watermark,
        apply_tardos_watermark_7680, build_watermark_seed_message_v2,
        compute_preview_single_control_window, compute_watermark_profile_sha256,
        derive_sona_sign_gauge_40, derive_watermark_seed_hmac_sha256,
        evaluate_anticlone_revocation_policy, extract_cabinet_tier_fingerprint_component,
        extract_storefront_metadata, extract_structural_hash_224d, generate_tardos_code_7680,
        kautz_soa_byte_offset, score_tardos_watermark_7680, sha256_digest,
        structural_cosine_similarity, validate_license_tier_and_royalty_splits,
        validate_preview_single_switch_options,
    };
    use crate::schema::{DnamError, DnamJsonHeader, RoyaltySplit};
    use alloc::{
        collections::BTreeSet,
        format,
        string::{String, ToString},
        vec,
    };
    use serde_json::json;

    /// verify[sec.watermark.reciprocal-gauge]
    /// verify[sec.watermark.orthogonal-gauge]
    /// verify[sec.watermark.tardos-code]
    /// verify[sec.watermark.seed-derivation]
    /// verify[sec.anticlone.three-gate-pipeline]
    /// verify[sec.anticlone.cabinet-fingerprint]
    #[test]
    fn test_watermark_seed_derivation_gauges_tardos_and_stage3_fingerprint() {
        let key: [u8; 32] = core::array::from_fn(|i| i as u8);
        let scope = WatermarkSeedScope {
            sig_suite_id: SUITE_SIG_MLDSA87_ECDSA_P384_SHA384,
            marketplace_pubkey: (0..COMPOSITE_SIG_PUBKEY_BYTES)
                .map(|i| ((32 + i) & 0xFF) as u8)
                .collect(),
            watermark_key_id: core::array::from_fn(|i| (64 + i) as u8),
            creator_signed_manifest_sha256: core::array::from_fn(|i| (80 + i) as u8),
            model_id: core::array::from_fn(|i| (112 + i) as u8),
            watermark_profile_sha256: core::array::from_fn(|i| (128 + i) as u8),
            owning_tier: 2,
        };
        let license_id: [u8; 16] = [
            0x01, 0x96, 0x6c, 0x44, 0x47, 0xe5, 0x7a, 0xbc, 0x81, 0x23, 0x45, 0x67, 0x89, 0xab,
            0xcd, 0xef,
        ];
        let buyer_id: [u8; 16] = [
            0x01, 0x96, 0x6c, 0x44, 0x47, 0xe5, 0x7d, 0xef, 0xb0, 0x12, 0x34, 0x56, 0x78, 0x9a,
            0xbc, 0xde,
        ];

        let shared_msg = build_watermark_seed_message_v2(&scope, None).unwrap();
        let buyer_msg =
            build_watermark_seed_message_v2(&scope, Some((&license_id, &buyer_id))).unwrap();
        assert_ne!(sha256_digest(&shared_msg), sha256_digest(&buyer_msg));
        assert!(buyer_msg.len() > shared_msg.len());

        let shared_seed = derive_watermark_seed_hmac_sha256(&key, &scope, None).unwrap();
        let buyer_seed =
            derive_watermark_seed_hmac_sha256(&key, &scope, Some((&license_id, &buyer_id)))
                .unwrap();
        assert_ne!(shared_seed, buyer_seed);

        let prof_hex: String = compute_watermark_profile_sha256(b"profile\x00v1\xff")
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        assert_eq!(
            prof_hex,
            "ada5b074a45838ba487d6ac9bc2c11d6b781872a07d78aa3e689841338895186"
        );

        let mut refl_256b = [0u8; 256];
        {
            let (rw, _) =
                <dnam_vm::bin::TransportReflectionBank16Wire as zerocopy::FromBytes>::mut_from_prefix(
                    &mut refl_256b,
                )
                .unwrap();
            for i in 0..16 {
                rw.delay_samples_48k[i] =
                    zerocopy::byteorder::little_endian::F32::new(2.0 + (i as f32));
                rw.damp_log2_fc_hz[i] = zerocopy::byteorder::little_endian::F32::new(11.5);
                rw.gain_l_f32[i] =
                    zerocopy::byteorder::little_endian::F32::new(((i + 1) as f32) / 64.0);
                rw.gain_r_f32[i] =
                    zerocopy::byteorder::little_endian::F32::new(-((i + 1) as f32) / 80.0);
            }
        }
        let build_strip_bytes = |eta: f32| -> [u8; dnam_vm::bin::SONA_V5_STRIP_WIRE_BYTES] {
            let mut strip = dnam_vm::bin::SonaV5AtomicStripWire::identity();
            for post_s in 0..2 {
                for l in 0..4 {
                    let m = post_s * 4 + l;
                    strip.stages_l[4 + post_s].log2_fc_hz[l] =
                        zerocopy::byteorder::little_endian::F32::new(6.5 + (m as f32) * 0.5);
                    strip.stages_l[4 + post_s].k_fp16[l] =
                        zerocopy::byteorder::little_endian::U16::new(dnam_kernels::f32_to_fp16(
                            0.20 + 0.03 * (m as f32),
                        ));
                    strip.post_s3_b_modal_f32[m] =
                        zerocopy::byteorder::little_endian::F32::new(0.5 * eta);
                    let ro_base = if post_s == 0 { 8 } else { 16 };
                    strip.w_ro_lr_f32[0][ro_base + l] =
                        zerocopy::byteorder::little_endian::F32::new(0.25 * ((l + 1) as f32) / eta);
                    strip.w_ro_lr_f32[1][ro_base + l] =
                        zerocopy::byteorder::little_endian::F32::new(
                            -0.125 * ((l + 1) as f32) / eta,
                        );
                    strip.w_ro_lr_f32[0][ro_base + 4 + l] =
                        zerocopy::byteorder::little_endian::F32::new(
                            0.125 * ((l + 1) as f32) / eta,
                        );
                    strip.w_ro_lr_f32[1][ro_base + 4 + l] =
                        zerocopy::byteorder::little_endian::F32::new(
                            -0.0625 * ((l + 1) as f32) / eta,
                        );
                }
            }
            let mut bytes = [0u8; dnam_vm::bin::SONA_V5_STRIP_WIRE_BYTES];
            bytes.copy_from_slice(zerocopy::IntoBytes::as_bytes(&strip));
            bytes
        };
        let strip_m = build_strip_bytes(1.0);
        let strip_b = build_strip_bytes(2.0);
        let fp_master =
            extract_cabinet_tier_fingerprint_component(&refl_256b, &strip_m, 8).unwrap();
        let fp_buyer = extract_cabinet_tier_fingerprint_component(&refl_256b, &strip_b, 8).unwrap();
        assert_eq!(fp_master.len(), 120);
        for (a, b) in fp_master.iter().zip(fp_buyer.iter()) {
            assert!((a - b).abs() < 1.0e-6);
        }
        assert_eq!(
            extract_cabinet_tier_fingerprint_component(&[], &strip_m, 8)
                .unwrap()
                .len(),
            56
        );
        let mut two_strips = vec![0u8; 2 * dnam_vm::bin::SONA_V5_STRIP_WIRE_BYTES];
        two_strips[..strip_m.len()].copy_from_slice(&strip_m);
        two_strips[strip_m.len()..].copy_from_slice(&strip_b);
        assert_eq!(
            extract_cabinet_tier_fingerprint_component(&refl_256b, &two_strips, 16)
                .unwrap()
                .len(),
            120
        );

        let mut arena = vec![0u8; ARENA_OFFSET_ULTRA_END as usize];
        for &s_off in &crate::provenance::watermark::STRIP_WIRE_OFFSETS_8 {
            arena[s_off..s_off + strip_m.len()].copy_from_slice(&strip_m);
        }
        for t in 0..4 {
            for blk in 0..crate::provenance::STAGE3_KAUTZ_BLOCKS_PER_TIER[t] {
                let base = kautz_soa_byte_offset(t, blk);
                let (kw, _) = zerocopy::FromBytes::mut_from_prefix(&mut arena[base..]).unwrap();
                let _: &mut dnam_vm::bin::StripLStageWire = kw;
                for l in 0..4 {
                    kw.log2_fc_hz[l] = zerocopy::byteorder::little_endian::F32::new(8.5);
                    kw.k_fp16[l] = zerocopy::byteorder::little_endian::U16::new(
                        dnam_kernels::f32_to_fp16(0.707),
                    );
                }
            }
        }
        let h_before = extract_structural_hash_224d(&arena).unwrap();
        let kappa = [1.0_f32; KAUTZ_TOTAL_CHANNELS];
        let q_id = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        apply_isometric_gauge_watermark(&mut arena, &kappa, &q_id).unwrap();
        let h_after = extract_structural_hash_224d(&arena).unwrap();
        assert!((structural_cosine_similarity(&h_before, &h_after) - 1.0).abs() < 1e-12);

        let sona_signs = derive_sona_sign_gauge_40(&buyer_seed);
        apply_sona_sign_gauge_watermark(&mut arena, &sona_signs).unwrap();
        let h_sona = extract_structural_hash_224d(&arena).unwrap();
        assert!((structural_cosine_similarity(&h_before, &h_sona) - 1.0).abs() < 1e-12);

        let master_arena = arena.clone();
        let code = generate_tardos_code_7680(&buyer_seed, "model_01", "license_01");
        apply_tardos_watermark_7680(&mut arena, &code, 1e-3).unwrap();
        let score = score_tardos_watermark_7680(&master_arena, &arena, &code).unwrap();
        assert!(score > 10.0);

        assert_eq!(
            evaluate_anticlone_revocation_policy(false, false, false),
            AnticloneGateAction::NoMatchProceed
        );
        assert_eq!(
            evaluate_anticlone_revocation_policy(true, true, false),
            AnticloneGateAction::FlagLicenseHoldForReview
        );
        assert_eq!(
            evaluate_anticlone_revocation_policy(true, true, true),
            AnticloneGateAction::RevokeIdentifiedDeviceFutureLicensingOnly
        );
    }

    /// verify[sec.preview.containment]
    /// verify[sec.preview.royalty-splits]
    /// verify[sec.preview.storefront-metadata]
    /// verify[sec.edge.data-model]
    #[test]
    fn test_preview_containment_royalty_splits_and_storefront_metadata() {
        let mut header = DnamJsonHeader::default_reference();
        header.container_kind = "preview".to_string();
        let err = header
            .ensure_not_preview_for_daw_host()
            .expect_err("DAW host must reject preview container");
        assert!(matches!(err, DnamError::PreviewContainerRejected));

        assert_eq!(
            compute_preview_single_control_window(0.0, 0.15, (0.0, 1.0)).unwrap(),
            (0.0, 0.15)
        );
        assert_eq!(
            compute_preview_single_control_window(0.5, 0.15, (0.4, 0.6)).unwrap(),
            (0.4, 0.6)
        );
        assert!(compute_preview_single_control_window(0.5, 0.20, (0.0, 1.0)).is_err());
        assert!(compute_preview_single_control_window(0.5, 0.10, (0.5, 0.5)).is_err());

        let obs = BTreeSet::from(["a", "b", "c"]);
        let act = BTreeSet::from(["a", "b"]);
        let safe = BTreeSet::from(["a", "b"]);
        assert_eq!(
            validate_preview_single_switch_options("a", "b", &obs, &act, &safe).unwrap(),
            ("a", "b")
        );
        assert!(validate_preview_single_switch_options("a", "c", &obs, &act, &safe).is_err());
        assert!(validate_preview_single_switch_options("a", "a", &obs, &act, &safe).is_err());

        let splits = vec![
            RoyaltySplit {
                recipient_id: "creator_1".to_string(),
                role: "creator".to_string(),
                share_bps: 7_000,
            },
            RoyaltySplit {
                recipient_id: "platform".to_string(),
                role: "marketplace".to_string(),
                share_bps: 3_000,
            },
        ];
        validate_license_tier_and_royalty_splits("commercial_studio", &splits).unwrap();
        assert!(validate_license_tier_and_royalty_splits("unknown_tier", &splits).is_err());
        assert!(validate_license_tier_and_royalty_splits("personal", &splits[..1]).is_err());

        let um = json!({
            "dnam.store": {
                "product_slug": "b7k-ultra",
                "category": "bass-drive"
            }
        });
        let store = extract_storefront_metadata(um.as_object().unwrap()).unwrap();
        assert_eq!(
            store.get("product_slug").and_then(|v| v.as_str()),
            Some("b7k-ultra")
        );
    }
}
