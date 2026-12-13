//! Container protection profile resolution, `DAU2` two-certificate verification,
//! and incremental arena prefix `CRC32C` verification.

use alloc::string::ToString;
use alloc::vec::Vec;

use crate::provenance::{
    CryptoProvider, VerificationStatus, enforce_distribution_policy, verify_container_provenance,
};
use crate::schema::{DnamError, DnamJsonHeader, DnamProtectionProfile};
use crate::types::Tier;

use super::super::preamble::DnamPreamble;
use super::super::wire::{ContainerWireError, V4ContainerLayout};
use super::DnamContainerView;
use super::{FLAG_HAS_FULL_DELTA, FLAG_HAS_PRO_DELTA, FLAG_HAS_ULTRA_DELTA, crc32c_update};

pub(super) fn resolve_protection_profile_and_policy(
    header: &DnamJsonHeader,
    layout_protection_profile: u8,
    dcrc_encrypted: bool,
    is_enclave_sealed_wrapper: bool,
) -> Result<DnamProtectionProfile, DnamError> {
    let has_authorized_devices = header
        .metadata
        .signatures
        .as_ref()
        .and_then(|s| s.marketplace_receipt.as_ref())
        .is_some_and(|r| !r.authorized_devices.is_empty());
    let protection_profile = if is_enclave_sealed_wrapper {
        DnamProtectionProfile::EnclaveSealed
    } else {
        match layout_protection_profile {
            0 if dcrc_encrypted || has_authorized_devices => {
                DnamProtectionProfile::DeviceAllowlisted
            }
            0 => DnamProtectionProfile::Open,
            1 => DnamProtectionProfile::DeviceAllowlisted,
            2 => DnamProtectionProfile::EnclaveSealed,
            _ => {
                return Err(DnamError::SchemaValidationError(
                    "invalid v3 protection_profile".to_string(),
                ));
            }
        }
    };
    enforce_distribution_policy(header, protection_profile)?;
    Ok(protection_profile)
}

pub(super) struct Dau1VerifyContext<'a> {
    pub(super) bytes: &'a [u8],
    pub(super) auth_slice: &'a [u8],
    pub(super) json_slice: &'a [u8],
    pub(super) shared_slice: &'a [u8],
    pub(super) layout: &'a V4ContainerLayout,
    pub(super) header: &'a DnamJsonHeader,
    pub(super) preamble_has_signatures: bool,
    pub(super) retained_tier: Tier,
    pub(super) plain_bytes: &'a [u8],
}

pub(super) fn verify_dau1_or_legacy_provenance<C: CryptoProvider>(
    ctx: &Dau1VerifyContext<'_>,
    crypto: &C,
) -> Result<VerificationStatus, DnamError> {
    let bytes = ctx.bytes;
    let auth_slice = ctx.auth_slice;
    let json_slice = ctx.json_slice;
    let shared_slice = ctx.shared_slice;
    let layout = ctx.layout;
    let header = ctx.header;
    let preamble_has_signatures = ctx.preamble_has_signatures;
    let retained_tier = ctx.retained_tier;
    let plain_bytes = ctx.plain_bytes;

    if !(auth_slice.starts_with(b"DAU2") || layout.auth_kind > 0) {
        return verify_container_provenance(header, preamble_has_signatures, plain_bytes, crypto);
    }

    if layout.protection_profile != 0 {
        return Err(DnamError::CryptoVerificationFailed(
            "DAU2 authentication envelope is only permitted for protection_profile == 0",
        ));
    }

    let env = crate::provenance::Dau2Envelope::from_bytes(auth_slice)?;
    if env.auth_kind != layout.auth_kind {
        return Err(DnamError::CryptoVerificationFailed(
            "DAU2 auth_kind mismatch with preamble",
        ));
    }
    let mut shared_framing =
        crate::provenance::build_plaintext_shared_v1(&bytes[0..64], &bytes[64..192], shared_slice);
    if layout.dbin_extent.1 > 0 {
        let dbin_prefix_slice =
            &bytes[layout.dbin_extent.0..layout.dbin_extent.0 + layout.dbin_extent.1];
        shared_framing.extend_from_slice(&crate::container::encode_domain_field(
            "dbin_prefix",
            dbin_prefix_slice,
        ));
    }
    let hdr_sha = crate::provenance::sha256_digest(json_slice);
    let mut tier_slices_vec = Vec::with_capacity((retained_tier as usize) + 1);
    let mut prev_t = layout.tier_start;
    for t_idx in 0..=(retained_tier as usize) {
        let end_t = layout.tier_ends[t_idx];
        let rel_start = prev_t.saturating_sub(layout.tier_start);
        let rel_end = end_t.saturating_sub(layout.tier_start);
        let tier_slice =
            plain_bytes
                .get(rel_start..rel_end)
                .ok_or(DnamError::CryptoVerificationFailed(
                    "DAU2 tier prefix exceeds plaintext arena",
                ))?;
        tier_slices_vec.push(tier_slice);
        prev_t = end_t;
    }
    if env.auth_kind == 0 {
        if env.creator_max_tier != layout.maximum_tier {
            return Err(DnamError::CryptoVerificationFailed(
                "DAU2 creator_max_tier mismatch with preamble",
            ));
        }
        let prefixes = crate::provenance::compute_plaintext_prefixes_v1(
            b"DNAM-MASTER-PREFIX-V1",
            &hdr_sha,
            &shared_framing,
            &tier_slices_vec,
        )?;
        for (t_idx, pfx) in prefixes.iter().enumerate() {
            if env.master_prefixes.get(t_idx) != Some(pfx) {
                return Err(DnamError::CryptoVerificationFailed(
                    "DAU2 master tier prefix digest mismatch",
                ));
            }
        }
    }
    let creator_manifest = crate::provenance::build_creator_manifest_v2(
        env.creator_sig_suite_id,
        &env.creator_pubkey,
        &hdr_sha,
        &env.master_prefixes,
    )?;
    crypto.verify_signature(
        env.creator_sig_suite_id,
        &env.creator_pubkey,
        &creator_manifest,
        &env.creator_signature,
    )?;
    if env.auth_kind == 1 {
        let b_suite = env
            .buyer_sig_suite_id
            .ok_or(DnamError::CryptoVerificationFailed(
                "missing DAU2 buyer_sig_suite_id",
            ))?;
        let m_pub =
            env.marketplace_pubkey
                .as_deref()
                .ok_or(DnamError::CryptoVerificationFailed(
                    "missing DAU2 marketplace_pubkey",
                ))?;
        let pinned_mp = crypto
            .marketplace_pubkey()
            .ok_or(DnamError::CryptoVerificationFailed(
                "trusted marketplace_pubkey required to verify auth_kind=1 DAU2 container",
            ))?;
        if m_pub != pinned_mp {
            return Err(DnamError::CryptoVerificationFailed(
                "DAU2 marketplace_pubkey mismatch against pinned trusted marketplace key",
            ));
        }
        let b_max = env
            .buyer_max_tier
            .ok_or(DnamError::CryptoVerificationFailed(
                "missing DAU2 buyer_max_tier",
            ))?;
        if b_max != layout.maximum_tier || b_max > env.creator_max_tier {
            return Err(DnamError::CryptoVerificationFailed(
                "DAU2 buyer_max_tier mismatch with preamble or creator_max_tier",
            ));
        }
        let m_sig =
            env.marketplace_signature
                .as_deref()
                .ok_or(DnamError::CryptoVerificationFailed(
                    "missing DAU2 marketplace_signature",
                ))?;
        let buyer_prefixes = crate::provenance::compute_plaintext_prefixes_v1(
            b"DNAM-BUYER-PREFIX-V1",
            &hdr_sha,
            &shared_framing,
            &tier_slices_vec,
        )?;
        for (t_idx, bpfx) in buyer_prefixes.iter().enumerate() {
            if env.buyer_prefixes.get(t_idx) != Some(bpfx) {
                return Err(DnamError::CryptoVerificationFailed(
                    "DAU2 buyer tier prefix digest mismatch",
                ));
            }
        }
        let creator_signed_sha = crate::provenance::compute_creator_signed_manifest_sha256(
            &creator_manifest,
            &env.creator_signature,
        );
        let policy_sha = crate::provenance::compute_license_policy_sha256(&env.policy_bytes);
        let buyer_receipt = crate::provenance::build_buyer_receipt_v2(
            b_suite,
            m_pub,
            &creator_signed_sha,
            &policy_sha,
            layout.protection_profile,
            &env.buyer_prefixes,
            None,
            &[],
        )?;
        crypto.verify_signature(b_suite, m_pub, &buyer_receipt, m_sig)?;
        Ok(VerificationStatus::MarketplaceVerified {
            signer_id: header.metadata.author.clone().unwrap_or_default(),
            marketplace_id: alloc::string::String::from("dnam-marketplace"),
            license_id: alloc::string::String::from("dau2"),
            license_tier: Tier::from_u8(b_max).as_str().to_string(),
        })
    } else {
        Ok(VerificationStatus::CreatorVerified {
            signer_id: header.metadata.author.clone().unwrap_or_default(),
            sig_suite_id: env.creator_sig_suite_id,
            pubkey: env.creator_pubkey,
        })
    }
}

/// Merges a validated `DMU1`/`DME1` mutable JSON object (`presets`, `user_metadata`,
/// `control_user_metadata`, `stem_user_metadata`) into [`DnamJsonHeader`].
pub(super) fn merge_mutable_doc_into_header(
    header: &mut DnamJsonHeader,
    dmu_val: &serde_json::Value,
) -> Result<(), DnamError> {
    crate::container::validate_mutable_json_schema(dmu_val)?;
    if let Some(presets_val) = dmu_val.get("presets") {
        header.presets = serde_json::from_value(presets_val.clone())
            .map_err(|e| DnamError::SchemaValidationError(e.to_string()))?;
    }
    if let Some(um_val) = dmu_val.get("user_metadata") {
        header.user_metadata = serde_json::from_value(um_val.clone())
            .map_err(|e| DnamError::SchemaValidationError(e.to_string()))?;
    }
    if let Some(ctrl_um_obj) = dmu_val
        .get("control_user_metadata")
        .and_then(|v| v.as_object())
    {
        for ctrl in &mut header.controls_schema {
            if let Some(entry_val) = ctrl_um_obj.get(&ctrl.id) {
                ctrl.user_metadata = serde_json::from_value(entry_val.clone())
                    .map_err(|e| DnamError::SchemaValidationError(e.to_string()))?;
            }
        }
    }
    if let Some(stem_um_val) = dmu_val.get("stem_user_metadata") {
        header.stem_user_metadata = serde_json::from_value(stem_um_val.clone())
            .map_err(|e| DnamError::SchemaValidationError(e.to_string()))?;
    }
    Ok(())
}

impl<'a> DnamContainerView<'a> {
    /// Zero-drop-glue (`Copy` error) incremental arena prefix `CRC32C` check for RT reloaders.
    pub(crate) fn verify_arena_prefix_crcs_rt(
        preamble: &DnamPreamble,
        plain_arena: &[u8],
    ) -> Result<(), ContainerWireError> {
        let lite_end = preamble.arena_offset_lite_end() as usize;
        let mut crc = 0_u32;
        if plain_arena.len() >= lite_end && lite_end > 0 {
            crc = crc32c_update(0, &plain_arena[..lite_end]);
            if crc != preamble.arena_crc32c_lite {
                return Err(ContainerWireError::Crc32cMismatch {
                    region: "arena_lite",
                    expected: preamble.arena_crc32c_lite,
                    computed: crc,
                });
            }
        }
        let full_end = preamble.arena_offset_full_end() as usize;
        if (preamble.flags & FLAG_HAS_FULL_DELTA) != 0
            && plain_arena.len() >= full_end
            && full_end > lite_end
        {
            crc = crc32c_update(crc, &plain_arena[lite_end..full_end]);
            if crc != preamble.arena_crc32c_full {
                return Err(ContainerWireError::Crc32cMismatch {
                    region: "arena_full",
                    expected: preamble.arena_crc32c_full,
                    computed: crc,
                });
            }
        }
        let pro_end = preamble.arena_offset_pro_end() as usize;
        if (preamble.flags & FLAG_HAS_PRO_DELTA) != 0
            && plain_arena.len() >= pro_end
            && pro_end > full_end
        {
            crc = crc32c_update(crc, &plain_arena[full_end..pro_end]);
            if crc != preamble.arena_crc32c_pro {
                return Err(ContainerWireError::Crc32cMismatch {
                    region: "arena_pro",
                    expected: preamble.arena_crc32c_pro,
                    computed: crc,
                });
            }
        }
        let ultra_end = preamble.arena_offset_ultra_end() as usize;
        if (preamble.flags & FLAG_HAS_ULTRA_DELTA) != 0
            && plain_arena.len() >= ultra_end
            && ultra_end > pro_end
        {
            crc = crc32c_update(crc, &plain_arena[pro_end..ultra_end]);
            if crc != preamble.arena_crc32c_ultra {
                return Err(ContainerWireError::Crc32cMismatch {
                    region: "arena_ultra",
                    expected: preamble.arena_crc32c_ultra,
                    computed: crc,
                });
            }
        }
        Ok(())
    }

    /// Verifies `arena_crc32c_lite`, `arena_crc32c_full`, `arena_crc32c_pro`, and `arena_crc32c_ultra`
    /// over the available prefix of `plain_arena` in a single incremental pass.
    pub fn verify_arena_prefix_crcs(
        preamble: &DnamPreamble,
        plain_arena: &[u8],
    ) -> Result<(), DnamError> {
        Self::verify_arena_prefix_crcs_rt(preamble, plain_arena)
            .map_err(ContainerWireError::into_dnam_error)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::provenance::DefaultCryptoProvider;
    use crate::schema::DnamJsonHeader;

    #[test]
    fn test_protection_profile_and_dau1_error_branches() {
        let hdr = DnamJsonHeader::default_reference();
        assert_eq!(
            resolve_protection_profile_and_policy(&hdr, 0, false, true).unwrap(),
            DnamProtectionProfile::EnclaveSealed
        );
        assert_eq!(
            resolve_protection_profile_and_policy(&hdr, 0, true, false).unwrap(),
            DnamProtectionProfile::DeviceAllowlisted
        );
        assert_eq!(
            resolve_protection_profile_and_policy(&hdr, 1, false, false).unwrap(),
            DnamProtectionProfile::DeviceAllowlisted
        );
        assert_eq!(
            resolve_protection_profile_and_policy(&hdr, 2, false, false).unwrap(),
            DnamProtectionProfile::EnclaveSealed
        );
        assert!(resolve_protection_profile_and_policy(&hdr, 3, false, false).is_err());

        #[cfg(feature = "crypto")]
        {
            use crate::provenance::{
                COMPOSITE_SIG_BYTES, Dau2Envelope, RustCryptoProvider,
                SUITE_SIG_MLDSA87_ECDSA_P384_SHA384, build_creator_manifest_v2,
                compute_plaintext_prefixes_v1, sha256_digest,
            };

            let mut bytes = alloc::vec![0u8; 512];
            let json = br#"{}"#;
            let shared = b"";
            let tier0 = &bytes[256..320];
            let hdr_sha = sha256_digest(json);
            let shared_framing = crate::provenance::build_plaintext_shared_v1(
                &bytes[0..64],
                &bytes[64..192],
                shared,
            );
            let master_pfx = compute_plaintext_prefixes_v1(
                b"DNAM-MASTER-PREFIX-V1",
                &hdr_sha,
                &shared_framing,
                &[tier0],
            )
            .unwrap();
            let creator_seed = [9u8; 32];
            let creator_pk = RustCryptoProvider::composite_pubkey_from_seed(&creator_seed).unwrap();
            let creator_manifest = build_creator_manifest_v2(
                SUITE_SIG_MLDSA87_ECDSA_P384_SHA384,
                &creator_pk,
                &hdr_sha,
                &master_pfx,
            )
            .unwrap();
            let creator_sig =
                RustCryptoProvider::composite_sign(&creator_seed, &creator_manifest).unwrap();

            let env_creator = Dau2Envelope {
                creator_sig_suite_id: SUITE_SIG_MLDSA87_ECDSA_P384_SHA384,
                auth_kind: 0,
                creator_pubkey: creator_pk,
                creator_max_tier: 0,
                master_prefixes: master_pfx.clone(),
                creator_signature: creator_sig,
                buyer_sig_suite_id: None,
                marketplace_pubkey: None,
                policy_bytes: alloc::vec![],
                buyer_max_tier: None,
                buyer_prefixes: alloc::vec![],
                marketplace_signature: None,
            };
            let env_creator_bytes = env_creator.to_bytes().unwrap();

            let mut layout = V4ContainerLayout {
                magic: *b"DNAM",
                protection_profile: 0,
                auth_kind: 1, // mismatch with env.auth_kind = 0
                maximum_tier: 0,
                retained_tier: 0,
                sample_rate_train_hz: 48_000,
                header_extent: (192, json.len()),
                shared_extent: (256, 0),
                auth_extent: (256, env_creator_bytes.len()),
                dbin_extent: (0, 0),
                tier_start: 256,
                tier_ends: [320, 320, 320, 320],
                mutable_extent: (320, 32),
            };
            let crypto = DefaultCryptoProvider::default();
            assert!(
                verify_dau1_or_legacy_provenance(
                    &Dau1VerifyContext {
                        bytes: &bytes,
                        auth_slice: &env_creator_bytes,
                        json_slice: json,
                        shared_slice: shared,
                        layout: &layout,
                        header: &hdr,
                        preamble_has_signatures: true,
                        retained_tier: Tier::Lite,
                        plain_bytes: tier0,
                    },
                    &crypto,
                )
                .is_err()
            );

            // creator_max_tier mismatch
            layout.auth_kind = 0;
            layout.maximum_tier = 1;
            assert!(
                verify_dau1_or_legacy_provenance(
                    &Dau1VerifyContext {
                        bytes: &bytes,
                        auth_slice: &env_creator_bytes,
                        json_slice: json,
                        shared_slice: shared,
                        layout: &layout,
                        header: &hdr,
                        preamble_has_signatures: true,
                        retained_tier: Tier::Lite,
                        plain_bytes: tier0,
                    },
                    &crypto,
                )
                .is_err()
            );

            // Valid auth_kind == 1 envelope, trigger buyer_max_tier & buyer_prefix mismatches
            let mkt_seed = [10u8; 32];
            let mkt_pk = RustCryptoProvider::composite_pubkey_from_seed(&mkt_seed).unwrap();
            let mut env_buyer = env_creator;
            env_buyer.auth_kind = 1;
            env_buyer.buyer_sig_suite_id = Some(SUITE_SIG_MLDSA87_ECDSA_P384_SHA384);
            env_buyer.marketplace_pubkey = Some(mkt_pk);
            env_buyer.buyer_max_tier = Some(0);
            env_buyer.buyer_prefixes = alloc::vec![[0xAA; 32]]; // mismatched digest
            env_buyer.marketplace_signature = Some(alloc::vec![0u8; COMPOSITE_SIG_BYTES]);
            let env_buyer_bytes = env_buyer.to_bytes().unwrap();

            layout.auth_kind = 1;
            layout.maximum_tier = 1; // b_max (0) != maximum_tier (1)
            assert!(
                verify_dau1_or_legacy_provenance(
                    &Dau1VerifyContext {
                        bytes: &bytes,
                        auth_slice: &env_buyer_bytes,
                        json_slice: json,
                        shared_slice: shared,
                        layout: &layout,
                        header: &hdr,
                        preamble_has_signatures: true,
                        retained_tier: Tier::Lite,
                        plain_bytes: tier0,
                    },
                    &crypto,
                )
                .is_err()
            );

            layout.maximum_tier = 0; // buyer_prefixes mismatch
            assert!(
                verify_dau1_or_legacy_provenance(
                    &Dau1VerifyContext {
                        bytes: &bytes,
                        auth_slice: &env_buyer_bytes,
                        json_slice: json,
                        shared_slice: shared,
                        layout: &layout,
                        header: &hdr,
                        preamble_has_signatures: true,
                        retained_tier: Tier::Lite,
                        plain_bytes: tier0,
                    },
                    &crypto,
                )
                .is_err()
            );
            bytes.clear();
        }
    }

    #[test]
    fn test_dau1_marketplace_key_mismatches_merge_mutable_and_crc_short_arena() {
        use crate::container::{ARENA_OFFSET_LITE_END, build_dnam_container};
        use crate::schema::{ControlKind, ControlSchemaDef};
        use alloc::collections::BTreeMap;
        use alloc::string::String;

        let mut hdr = DnamJsonHeader::default_reference();
        let arena = alloc::vec![0u8; ARENA_OFFSET_LITE_END as usize];
        let c = build_dnam_container(&mut hdr, &arena, &arena, false).unwrap();
        let pre = DnamPreamble::from_bytes(&c).unwrap();
        DnamContainerView::verify_arena_prefix_crcs(&pre, &[]).unwrap();

        hdr.controls_schema.push(ControlSchemaDef {
            id: String::from("drive"),
            name: String::from("Drive"),
            kind: ControlKind::Range,
            unit: None,
            lobatto_degree: None,
            anchor_nodes_norm: None,
            declared_range: None,
            safe_clamped_range: None,
            default: serde_json::json!(0.5),
            conditional_bounds: alloc::vec![],
            represented_switch_options: None,
            declared_options: None,
            active_options: None,
            clamp_warning: None,
            calibration: None,
            ui_hints: Default::default(),
            user_metadata: BTreeMap::new(),
        });
        let doc = serde_json::json!({
            "presets": [{"id": "p1", "name": "P1", "controls": {"drive": 1.0}}],
            "user_metadata": {"k": "v"},
            "control_user_metadata": {"drive": {"color": "blue"}},
            "stem_user_metadata": {"s0": {"tag": "lead"}},
        });
        merge_mutable_doc_into_header(&mut hdr, &doc).unwrap();
        assert_eq!(hdr.presets.len(), 1);
        assert!(hdr.controls_schema[0].user_metadata.contains_key("color"));
        assert!(hdr.stem_user_metadata.contains_key("s0"));

        #[cfg(feature = "crypto")]
        {
            use crate::provenance::{
                COMPOSITE_SIG_BYTES, COMPOSITE_SIG_PUBKEY_BYTES, Dau2Envelope, RustCryptoProvider,
                SUITE_SIG_MLDSA87_ECDSA_P384_SHA384, build_creator_manifest_v2,
                compute_plaintext_prefixes_v1, sha256_digest,
            };

            let bytes = alloc::vec![0u8; 512];
            let json = br#"{}"#;
            let shared = b"";
            let tier0 = &bytes[256..320];
            let hdr_sha = sha256_digest(json);
            let shared_framing = crate::provenance::build_plaintext_shared_v1(
                &bytes[0..64],
                &bytes[64..192],
                shared,
            );
            let master_pfx = compute_plaintext_prefixes_v1(
                b"DNAM-MASTER-PREFIX-V1",
                &hdr_sha,
                &shared_framing,
                &[tier0],
            )
            .unwrap();
            let creator_seed = [9u8; 32];
            let creator_pk = RustCryptoProvider::composite_pubkey_from_seed(&creator_seed).unwrap();
            let creator_manifest = build_creator_manifest_v2(
                SUITE_SIG_MLDSA87_ECDSA_P384_SHA384,
                &creator_pk,
                &hdr_sha,
                &master_pfx,
            )
            .unwrap();
            let creator_sig =
                RustCryptoProvider::composite_sign(&creator_seed, &creator_manifest).unwrap();
            let mkt_pk = RustCryptoProvider::composite_pubkey_from_seed(&[10u8; 32]).unwrap();
            let env_buyer = Dau2Envelope {
                creator_sig_suite_id: SUITE_SIG_MLDSA87_ECDSA_P384_SHA384,
                auth_kind: 1,
                creator_pubkey: creator_pk,
                creator_max_tier: 0,
                master_prefixes: master_pfx,
                creator_signature: creator_sig,
                buyer_sig_suite_id: Some(SUITE_SIG_MLDSA87_ECDSA_P384_SHA384),
                marketplace_pubkey: Some(mkt_pk.clone()),
                policy_bytes: alloc::vec![],
                buyer_max_tier: Some(0),
                buyer_prefixes: alloc::vec![[0xAA; 32]],
                marketplace_signature: Some(alloc::vec![0u8; COMPOSITE_SIG_BYTES]),
            };
            let env_bytes = env_buyer.to_bytes().unwrap();
            let mut layout = V4ContainerLayout {
                magic: *b"DNAM",
                protection_profile: 0,
                auth_kind: 1,
                maximum_tier: 1,
                retained_tier: 0,
                sample_rate_train_hz: 48_000,
                header_extent: (192, json.len()),
                shared_extent: (256, 0),
                auth_extent: (256, env_bytes.len()),
                dbin_extent: (0, 0),
                tier_start: 256,
                tier_ends: [320, 320, 320, 320],
                mutable_extent: (320, 32),
            };

            let wrong_crypto = RustCryptoProvider::new()
                .with_marketplace_pubkey(alloc::vec![0xBB; COMPOSITE_SIG_PUBKEY_BYTES]);
            assert!(
                verify_dau1_or_legacy_provenance(
                    &Dau1VerifyContext {
                        bytes: &bytes,
                        auth_slice: &env_bytes,
                        json_slice: json,
                        shared_slice: shared,
                        layout: &layout,
                        header: &hdr,
                        preamble_has_signatures: true,
                        retained_tier: Tier::Lite,
                        plain_bytes: tier0,
                    },
                    &wrong_crypto,
                )
                .is_err()
            );

            let right_crypto = RustCryptoProvider::new().with_marketplace_pubkey(mkt_pk);
            assert!(
                verify_dau1_or_legacy_provenance(
                    &Dau1VerifyContext {
                        bytes: &bytes,
                        auth_slice: &env_bytes,
                        json_slice: json,
                        shared_slice: shared,
                        layout: &layout,
                        header: &hdr,
                        preamble_has_signatures: true,
                        retained_tier: Tier::Lite,
                        plain_bytes: tier0,
                    },
                    &right_crypto,
                )
                .is_err()
            );

            layout.maximum_tier = 0;
            assert!(
                verify_dau1_or_legacy_provenance(
                    &Dau1VerifyContext {
                        bytes: &bytes,
                        auth_slice: &env_bytes,
                        json_slice: json,
                        shared_slice: shared,
                        layout: &layout,
                        header: &hdr,
                        preamble_has_signatures: true,
                        retained_tier: Tier::Lite,
                        plain_bytes: tier0,
                    },
                    &right_crypto,
                )
                .is_err()
            );
        }
    }

    #[cfg(feature = "crypto")]
    #[test]
    fn test_dau2_auth_kind_1_pinned_marketplace_key_and_mono_flag() {
        use crate::container::ARENA_OFFSET_LITE_END;
        use crate::container::wire::build_v4_open_dnam_container;
        use crate::provenance::{
            COMPOSITE_SIG_BYTES, COMPOSITE_SIG_PUBKEY_BYTES, Dau2Envelope, RustCryptoProvider,
            SUITE_SIG_MLDSA87_ECDSA_P384_SHA384, build_buyer_receipt_v2, build_creator_manifest_v2,
            build_plaintext_shared_v1, compute_creator_signed_manifest_sha256,
            compute_license_policy_sha256, compute_plaintext_prefixes_v1, sha256_digest,
        };

        let build_signed = |output_mode: &str| {
            let mut hdr = DnamJsonHeader::default_reference();
            hdr.io_config.output_mode = output_mode.to_string();
            let json = serde_json::to_vec(&hdr).unwrap();
            let hdr_sha = sha256_digest(&json);
            let t0 = [0u8; ARENA_OFFSET_LITE_END as usize];
            let tiers: [&[u8]; 1] = [&t0];
            let c_seed = [0x31u8; 32];
            let m_seed = [0x42u8; 32];
            let c_pk = RustCryptoProvider::composite_pubkey_from_seed(&c_seed).unwrap();
            let m_pk = RustCryptoProvider::composite_pubkey_from_seed(&m_seed).unwrap();
            let policy = b"tier=lite;offline=1".to_vec();
            let dummy = Dau2Envelope {
                creator_sig_suite_id: SUITE_SIG_MLDSA87_ECDSA_P384_SHA384,
                auth_kind: 1,
                creator_pubkey: c_pk.clone(),
                creator_max_tier: 0,
                master_prefixes: alloc::vec![[0u8; 32]],
                creator_signature: alloc::vec![0u8; COMPOSITE_SIG_BYTES],
                buyer_sig_suite_id: Some(SUITE_SIG_MLDSA87_ECDSA_P384_SHA384),
                marketplace_pubkey: Some(m_pk.clone()),
                policy_bytes: policy.clone(),
                buyer_max_tier: Some(0),
                buyer_prefixes: alloc::vec![[0u8; 32]],
                marketplace_signature: Some(alloc::vec![0u8; COMPOSITE_SIG_BYTES]),
            }
            .to_bytes()
            .unwrap();
            let probe =
                build_v4_open_dnam_container(&json, &[0u8; 64], &dummy, &tiers, None, 1).unwrap();
            let shared_f = build_plaintext_shared_v1(&probe[0..64], &probe[64..192], &[0u8; 64]);
            let m_pfxs = compute_plaintext_prefixes_v1(
                b"DNAM-MASTER-PREFIX-V1",
                &hdr_sha,
                &shared_f,
                &tiers,
            )
            .unwrap();
            let b_pfxs =
                compute_plaintext_prefixes_v1(b"DNAM-BUYER-PREFIX-V1", &hdr_sha, &shared_f, &tiers)
                    .unwrap();
            let c_man = build_creator_manifest_v2(
                SUITE_SIG_MLDSA87_ECDSA_P384_SHA384,
                &c_pk,
                &hdr_sha,
                &m_pfxs,
            )
            .unwrap();
            let c_sig = RustCryptoProvider::composite_sign(&c_seed, &c_man).unwrap();
            let c_id = compute_creator_signed_manifest_sha256(&c_man, &c_sig);
            let pol_sha = compute_license_policy_sha256(&policy);
            let b_rec = build_buyer_receipt_v2(
                SUITE_SIG_MLDSA87_ECDSA_P384_SHA384,
                &m_pk,
                &c_id,
                &pol_sha,
                0,
                &b_pfxs,
                None,
                &[],
            )
            .unwrap();
            let m_sig = RustCryptoProvider::composite_sign(&m_seed, &b_rec).unwrap();
            let real = Dau2Envelope {
                creator_sig_suite_id: SUITE_SIG_MLDSA87_ECDSA_P384_SHA384,
                auth_kind: 1,
                creator_pubkey: c_pk,
                creator_max_tier: 0,
                master_prefixes: m_pfxs,
                creator_signature: c_sig,
                buyer_sig_suite_id: Some(SUITE_SIG_MLDSA87_ECDSA_P384_SHA384),
                marketplace_pubkey: Some(m_pk.clone()),
                policy_bytes: policy,
                buyer_max_tier: Some(0),
                buyer_prefixes: b_pfxs,
                marketplace_signature: Some(m_sig),
            }
            .to_bytes()
            .unwrap();
            let container =
                build_v4_open_dnam_container(&json, &[0u8; 64], &real, &tiers, None, 1).unwrap();
            (container, m_pk)
        };

        let (signed_stereo, m_pk) = build_signed("stereo");
        let pinned_ok = RustCryptoProvider::new().with_marketplace_pubkey(m_pk);
        let pinned_bad = RustCryptoProvider::new()
            .with_marketplace_pubkey(alloc::vec![0x99u8; COMPOSITE_SIG_PUBKEY_BYTES]);
        let unpinned = RustCryptoProvider::new();
        assert!(DnamContainerView::from_bytes(&signed_stereo, &pinned_ok).is_ok());
        assert!(matches!(
            DnamContainerView::from_bytes(&signed_stereo, &pinned_bad),
            Err(DnamError::CryptoVerificationFailed(_))
        ));
        assert!(matches!(
            DnamContainerView::from_bytes(&signed_stereo, &unpinned),
            Err(DnamError::CryptoVerificationFailed(_))
        ));

        let mut bad_prof = signed_stereo;
        bad_prof[8] = 1;
        assert!(matches!(
            DnamContainerView::from_bytes(&bad_prof, &pinned_ok),
            Err(DnamError::CryptoVerificationFailed(_))
        ));

        let (signed_mono, _) = build_signed("mono");
        let mono_view = DnamContainerView::from_bytes(&signed_mono, &pinned_ok).unwrap();
        assert!(!mono_view.preamble.is_stereo_out());
    }
}
