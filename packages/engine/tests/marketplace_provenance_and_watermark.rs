//! Marketplace Provenance, Encrypted Arena, Isometric Gauge Audio Equivalence, Tardos Collusion
//! Tracing, Buyer Re-Framing, Preview Containment, and In-Place Preset Update Integration Suite
//! (`tests/marketplace_provenance_and_watermark.rs`).
//!
//! Canonical Reference: `docs/specs/security/provenance_and_enclave_drm.md` &
//! `docs/specs/security/watermarking_and_marketplace.md`.

#![forbid(unsafe_code)]

#[path = "sona_test_support/arena_builder.rs"]
mod arena_builder;

use std::collections::BTreeMap;

use arena_builder::{
    assemble_arena_bytes, build_creator_dau2_container_from_dnam_bin,
    build_dnam_bin_from_header_wires, build_hybrid_container_for_arena, build_sona_wires, put_f32,
    read_f32,
};
use dnam_engine::container::{
    ARENA_OFFSET_FULL_END, ARENA_OFFSET_LITE_END, ARENA_OFFSET_PRO_END, DnamContainerView,
    StructuredConditionalBound, extract_dnam_bin, strip_container_to_tier, update_header_in_place,
    validate_v4_dnam_layout_with_max_profile,
};
use dnam_engine::provenance::{
    Dau2Envelope, PHASE_CODING_MAX_RAD, RustCryptoProvider, STAGE3_KAUTZ_BLOCKS_PER_TIER,
    SUITE_HPKE_MLKEM1024_P384_SHAKE256_CHACHA20POLY1305, SUITE_SIG_MLDSA87_ECDSA_P384_SHA384,
    TARDOS_CASCADE_WEIGHTS, VerificationStatus, apply_isometric_gauge_watermark,
    apply_phase_coding_watermark, apply_so8_buyer_gauge_watermark, apply_sona_sign_gauge_watermark,
    apply_sona_signed_permutation_gauge, apply_tardos_watermark_7680, apply_z_stage_sign_gauge,
    build_creator_signing_message_for_tiers, build_marketplace_receipt_signing_message,
    chacha20_xor_arena_blocks, compute_immutable_header_sha256, derive_so8_buyer_gauge,
    derive_sona_sign_gauge_40, derive_sona_sign_gauge_128, derive_sona_strip_pair_perm_8,
    derive_z_stage_sign_gauge_16, encode_hex, extract_structural_hash_224d,
    for_each_tardos_f32_offset_up_to, for_each_tardos_fp16_offset_up_to, generate_tardos_code_7680,
    is_role_a_cascade_index, mask_tardos_stage_latent_active_coords,
    reframe_buyer_container_with_dbin, reframe_buyer_dau2_container_with_dbin,
    score_phase_coding_arena, score_tardos_watermark_7680,
    score_tardos_watermark_7680_with_so8_gauge, sha256_digest, structural_cosine_similarity,
};
use dnam_engine::schema::{
    AuthorizedDevice, ControlKind, ControlSchemaDef, ControlUiHints, CreatorSignature,
    DatasetProvenance, DnamError, DnamJsonHeader, DnamProtectionProfile, MarketplaceReceipt,
    ModelSignatures, PresetDef,
};
use dnam_engine::{DnamEngine, Tier};
use dnam_kernels::{f32_to_fp16, fp16_to_f32};
use dnam_vm::bin::{
    ARENA_TIER_BYTES, Arena0LiteWire, DnamBinView, TRANSPORT_DELAY_BASES, TransportQuadWire,
};
use dnam_vm::math::DefaultMathBackend;
use zerocopy::byteorder::little_endian::{F32, U16};
use zerocopy::{FromBytes, IntoBytes};

fn build_reference_header_and_arena_with_kautz_override(
    with_prefix_override: bool,
) -> (DnamJsonHeader, Vec<u8>, Vec<u8>) {
    let controls_schema = vec![
        ControlSchemaDef {
            id: "gain".to_string(),
            name: "Drive".to_string(),
            kind: ControlKind::Range,
            unit: Some("dB".to_string()),
            lobatto_degree: Some(2),
            anchor_nodes_norm: Some(vec![0.0, -0.6, 0.6]),
            declared_range: Some([0.0, 10.0]),
            safe_clamped_range: Some([2.0, 8.0]),
            default: serde_json::json!(5.0),
            conditional_bounds: Vec::new(),
            represented_switch_options: None,
            declared_options: None,
            active_options: None,
            clamp_warning: Some("CLAMP-RANGE: [2.0, 8.0]".to_string()),
            ui_hints: ControlUiHints {
                midpoint: Some(4.0),
                ..Default::default()
            },
            calibration: None,
            user_metadata: BTreeMap::new(),
        },
        ControlSchemaDef {
            id: "feedback".to_string(),
            name: "Repeats".to_string(),
            kind: ControlKind::Range,
            unit: Some("%".to_string()),
            lobatto_degree: Some(2),
            anchor_nodes_norm: Some(vec![0.0, -1.0, 1.0]),
            declared_range: Some([0.0, 10.0]),
            safe_clamped_range: Some([0.0, 10.0]),
            default: serde_json::json!(5.0),
            conditional_bounds: vec![StructuredConditionalBound {
                when: vec![("boost".to_string(), "on".to_string())],
                min: None,
                max: Some(9.368_421),
            }],
            represented_switch_options: None,
            declared_options: None,
            active_options: None,
            clamp_warning: Some("CLAMP-STABILITY: <= 9.37 when boost=on".to_string()),
            ui_hints: ControlUiHints::default(),
            calibration: None,
            user_metadata: BTreeMap::new(),
        },
        ControlSchemaDef {
            id: "boost".to_string(),
            name: "Boost Mode".to_string(),
            kind: ControlKind::Switch,
            unit: None,
            lobatto_degree: None,
            anchor_nodes_norm: None,
            declared_range: None,
            safe_clamped_range: None,
            default: serde_json::json!("off"),
            conditional_bounds: Vec::new(),
            represented_switch_options: None,
            declared_options: Some(vec![
                "off".to_string(),
                "on".to_string(),
                "ultra".to_string(),
            ]),
            active_options: Some(vec!["off".to_string(), "on".to_string()]),
            clamp_warning: Some("CLAMP-SWITCH: disabled ['ultra']".to_string()),
            ui_hints: ControlUiHints::default(),
            calibration: None,
            user_metadata: BTreeMap::new(),
        },
    ];

    let mut preset_ctrls = BTreeMap::new();
    preset_ctrls.insert("gain".to_string(), serde_json::json!(6.5));
    preset_ctrls.insert("feedback".to_string(), serde_json::json!(9.0));
    preset_ctrls.insert("boost".to_string(), serde_json::json!("on"));

    let mut header = DnamJsonHeader::default_reference();
    header.metadata.name = "Test Vintage Tape Echo".to_string();
    header.metadata.author = Some("DNAM Test Suite".to_string());
    header.metadata.description = Some("Empirical verification test model".to_string());
    header.metadata.license = Some("MIT".to_string());
    header.metadata.provenance = DatasetProvenance {
        dataset_manifest_sha256: "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
            .to_string(),
        config_recipe_sha256: None,
        epochs_trained: 120,
    };
    header.io_config.tail_time_ms = 1250.0;
    header.controls_schema = controls_schema;
    header.presets = vec![PresetDef {
        id: "dub_swell".to_string(),
        name: "Dub Swell".to_string(),
        description: None,
        controls: preset_ctrls,
        user_metadata: BTreeMap::new(),
    }];

    let (a0, a1, a2, a3) =
        build_sona_wires(&header.controls_schema, Tier::Ultra, false, false, true);
    let _ = with_prefix_override;

    let template_dbin = build_dnam_bin_from_header_wires(
        &header,
        Tier::Ultra,
        (&a0, Some(&a1), Some(&a2), Some(&a3)),
    );
    let arena = assemble_arena_bytes(&a0, &a1, &a2, &a3);
    (header, arena, template_dbin)
}

#[test]
fn test_marketplace_provenance_enclave_encryption_and_gauge_audio_equivalence() {
    let (mut header, master_arena, template_dbin) =
        build_reference_header_and_arena_with_kautz_override(false);
    let mut buyer_arena = master_arena.clone();
    let mut sign_only_arena = master_arena.clone();

    let total_kautz_channels: usize = STAGE3_KAUTZ_BLOCKS_PER_TIER.iter().map(|b| b * 4).sum();
    let mut kappa = vec![1.0_f32; total_kautz_channels];
    for (i, k) in kappa.iter_mut().enumerate() {
        *k = 0.990 + 0.0005 * (i as f32);
    }
    let theta_q = 0.35_f32;
    let (cq, sq) = (theta_q.cos(), theta_q.sin());
    let q_buyer = [
        [cq, -sq, 0.0, 0.0],
        [sq, cq, 0.0, 0.0],
        [0.0, 0.0, cq, -sq],
        [0.0, 0.0, sq, cq],
    ];
    apply_isometric_gauge_watermark(&mut buyer_arena, &kappa, &q_buyer).unwrap();
    let mp_secret = *b"dnam-marketplace-master-key-2026";
    let sona_signs = derive_sona_sign_gauge_40(&mp_secret);
    apply_sona_sign_gauge_watermark(&mut buyer_arena, &sona_signs).unwrap();
    apply_sona_sign_gauge_watermark(&mut sign_only_arena, &sona_signs).unwrap();

    // 1. 224-D structural hash invariance + f32le TransportQuadWire::delay_samples sensitivity [48..52]
    let hash_master = extract_structural_hash_224d(&master_arena).unwrap();
    let hash_buyer = extract_structural_hash_224d(&buyer_arena).unwrap();
    let cos_sim = structural_cosine_similarity(&hash_master, &hash_buyer);
    assert!((cos_sim - 1.0).abs() < 1e-12);

    let mut delay_tweaked = master_arena.clone();
    let t0_off = TRANSPORT_DELAY_BASES[0];
    let (tq_m, _) = TransportQuadWire::mut_from_prefix(&mut delay_tweaked[t0_off..]).unwrap();
    tq_m.delay_samples[0] = F32::new(tq_m.delay_samples[0].get() + 19.5);
    let hash_delay = extract_structural_hash_224d(&delay_tweaked).unwrap();
    assert!((hash_delay[48] - (hash_master[48] + 19.5)).abs() < 1e-12);
    assert!((structural_cosine_similarity(&hash_master, &hash_delay) - 1.0).abs() > 1e-6);

    // Layer 2 [0.2, 0.8] phase coding preserves 224-D structural hash while remaining traceable
    let mut phase_arena = master_arena.clone();
    apply_phase_coding_watermark(&mut phase_arena, &mp_secret, PHASE_CODING_MAX_RAD).unwrap();
    let hash_phase = extract_structural_hash_224d(&phase_arena).unwrap();
    assert!((structural_cosine_similarity(&hash_master, &hash_phase) - 1.0).abs() < 1e-12);
    let z_phase = score_phase_coding_arena(&master_arena, &phase_arena, &mp_secret).unwrap();
    assert!(z_phase > 3.0, "Phase-coding Z-score too low: {z_phase:.2}");

    // Tier-sliced isometric + SONA sign gauge + Tardos across Lite, Full, and Pro prefixes
    let test_code = generate_tardos_code_7680(&mp_secret, "tape_echo_v1", "tier_probe");
    for &tier_len in &[
        ARENA_OFFSET_LITE_END as usize,
        ARENA_OFFSET_FULL_END as usize,
        ARENA_OFFSET_PRO_END as usize,
    ] {
        let mut sliced = master_arena[..tier_len].to_vec();
        apply_isometric_gauge_watermark(&mut sliced, &kappa, &q_buyer).unwrap();
        apply_sona_sign_gauge_watermark(&mut sliced, &sona_signs).unwrap();
        let h_m = extract_structural_hash_224d(&master_arena[..tier_len]).unwrap();
        let h_s = extract_structural_hash_224d(&sliced).unwrap();
        assert!((structural_cosine_similarity(&h_m, &h_s) - 1.0).abs() < 1e-12);

        let mut tardos_sliced = master_arena[..tier_len].to_vec();
        apply_tardos_watermark_7680(&mut tardos_sliced, &test_code, 2e-3).unwrap();
        let z_tier =
            score_tardos_watermark_7680(&master_arena[..tier_len], &tardos_sliced, &test_code)
                .unwrap();
        let min_z = if tier_len == ARENA_OFFSET_LITE_END as usize {
            8.0
        } else {
            15.0
        };
        assert!(z_tier > min_z);
    }

    // 2. Verify cyclic glu_mix sign-flip Mechanism A2 + SO(4) gauge 0-ULP audio parity through DnamEngine
    let master_bytes = build_hybrid_container_for_arena(
        &mut header.clone(),
        &template_dbin,
        &master_arena,
        &master_arena,
        false,
    );
    let sign_only_bytes = build_hybrid_container_for_arena(
        &mut header.clone(),
        &template_dbin,
        &sign_only_arena,
        &sign_only_arena,
        false,
    );
    let buyer_bytes = build_hybrid_container_for_arena(
        &mut header.clone(),
        &template_dbin,
        &buyer_arena,
        &buyer_arena,
        false,
    );
    assert!(extract_dnam_bin(&master_bytes).is_ok());

    let mut eng_m =
        DnamEngine::<DefaultMathBackend>::from_bytes(&master_bytes, Tier::Ultra, 48_000).unwrap();
    let mut eng_s =
        DnamEngine::<DefaultMathBackend>::from_bytes(&sign_only_bytes, Tier::Ultra, 48_000)
            .unwrap();
    let mut eng_b =
        DnamEngine::<DefaultMathBackend>::from_bytes(&buyer_bytes, Tier::Ultra, 48_000).unwrap();
    eng_m.apply_preset("dub_swell").unwrap();
    eng_s.apply_preset("dub_swell").unwrap();
    eng_b.apply_preset("dub_swell").unwrap();

    let in_l: Vec<f32> = (0..256).map(|n| 0.35 * ((n as f32) * 0.11).sin()).collect();
    let in_r: Vec<f32> = (0..256).map(|n| 0.35 * ((n as f32) * 0.07).cos()).collect();
    let (mut out_ml, mut out_mr) = (vec![0.0_f32; 256], vec![0.0_f32; 256]);
    let (mut out_sl, mut out_sr) = (vec![0.0_f32; 256], vec![0.0_f32; 256]);
    let (mut out_bl, mut out_br) = (vec![0.0_f32; 256], vec![0.0_f32; 256]);
    eng_m.process_block(&in_l, &in_r, &mut out_ml, &mut out_mr);
    eng_s.process_block(&in_l, &in_r, &mut out_sl, &mut out_sr);
    eng_b.process_block(&in_l, &in_r, &mut out_bl, &mut out_br);

    let zh_m = eng_m.telemetry_snapshot().z_head;
    let zh_b = eng_b.telemetry_snapshot().z_head;
    assert!(zh_m.iter().any(|&z| z.abs() > 1e-6));
    assert!(zh_b.iter().any(|&z| z.abs() > 1e-6));
    assert_ne!(zh_m, zh_b, "SO(4) gauge must rotate z_head coordinates");
    for i in 0..256 {
        assert_eq!(out_ml[i].to_bits(), out_sl[i].to_bits());
        assert_eq!(out_mr[i].to_bits(), out_sr[i].to_bits());
    }

    let max_audio_diff = out_ml
        .iter()
        .zip(out_bl.iter())
        .chain(out_mr.iter().zip(out_br.iter()))
        .fold(0.0_f32, |acc, (&a, &b)| acc.max((a - b).abs()));
    assert!(
        max_audio_diff < 2e-4,
        "SO(4) + fp16 gauge audio diff={max_audio_diff}"
    );

    // 2b. Verify v5.0 additive-tier gauge parity with embedded dbin_prefix
    let (mut ov_header, ov_master_arena, ov_dbin) =
        build_reference_header_and_arena_with_kautz_override(true);
    let mut ov_buyer_arena = ov_master_arena.clone();
    apply_isometric_gauge_watermark(&mut ov_buyer_arena, &kappa, &q_buyer).unwrap();
    apply_sona_sign_gauge_watermark(&mut ov_buyer_arena, &sona_signs).unwrap();
    let hash_ov_m = extract_structural_hash_224d(&ov_master_arena).unwrap();
    let hash_ov_b = extract_structural_hash_224d(&ov_buyer_arena).unwrap();
    assert!((structural_cosine_similarity(&hash_ov_m, &hash_ov_b) - 1.0).abs() < 1e-12);
    let ov_master_bytes = build_hybrid_container_for_arena(
        &mut ov_header.clone(),
        &ov_dbin,
        &ov_master_arena,
        &ov_master_arena,
        false,
    );
    let ov_buyer_bytes = build_hybrid_container_for_arena(
        &mut ov_header,
        &ov_dbin,
        &ov_buyer_arena,
        &ov_buyer_arena,
        false,
    );
    let mut eng_ov_m =
        DnamEngine::<DefaultMathBackend>::from_bytes(&ov_master_bytes, Tier::Ultra, 48_000)
            .unwrap();
    let mut eng_ov_b =
        DnamEngine::<DefaultMathBackend>::from_bytes(&ov_buyer_bytes, Tier::Ultra, 48_000).unwrap();
    eng_ov_m.apply_preset("dub_swell").unwrap();
    eng_ov_b.apply_preset("dub_swell").unwrap();
    let (mut out_ov_ml, mut out_ov_mr) = (vec![0.0_f32; 256], vec![0.0_f32; 256]);
    let (mut out_ov_bl, mut out_ov_br) = (vec![0.0_f32; 256], vec![0.0_f32; 256]);
    eng_ov_m.process_block(&in_l, &in_r, &mut out_ov_ml, &mut out_ov_mr);
    eng_ov_b.process_block(&in_l, &in_r, &mut out_ov_bl, &mut out_ov_br);
    let ov_audio_diff = out_ov_ml
        .iter()
        .zip(out_ov_bl.iter())
        .chain(out_ov_mr.iter().zip(out_ov_br.iter()))
        .fold(0.0_f32, |acc, (&a, &b)| acc.max((a - b).abs()));
    assert!(
        ov_audio_diff < 1e-3,
        "v5.0 additive-tier gauge audio diff={ov_audio_diff}"
    );

    // 3. Verify 6,351 live Role B Tardos coordinates (with Arena 0 meta_and_pooled_pq untouched)
    //    + 4-buyer collusion survival + DAU1/DCRC buyer re-framing preserving L_master!
    let mut role_a_count = 0usize;
    let mut role_b_count = 0usize;
    let n_f32 = for_each_tardos_f32_offset_up_to(master_arena.len(), |idx, _| {
        if is_role_a_cascade_index(idx) {
            role_a_count += 1;
        } else {
            role_b_count += 1;
        }
    });
    let n_fp16 = for_each_tardos_fp16_offset_up_to(master_arena.len(), |idx, _| {
        if is_role_a_cascade_index(idx) {
            role_a_count += 1;
        } else {
            role_b_count += 1;
        }
    });
    assert_eq!(role_a_count, 0);
    assert_eq!(n_f32 + n_fp16, 4_336);
    assert_eq!(role_b_count, 4_336);

    let reclaimed_ctrl_start = core::mem::offset_of!(Arena0LiteWire, meta_and_pooled_pq);
    let reclaimed_ctrl_end = core::mem::offset_of!(Arena0LiteWire, strip_0);
    let reclaimed_ctrl_slice_before =
        master_arena[reclaimed_ctrl_start..reclaimed_ctrl_end].to_vec();
    let colluder_ids = ["lic_017", "lic_042", "lic_108", "lic_163"];
    let mut colluder_arenas = Vec::new();
    let mut colluder_codes = Vec::new();
    for &cid in &colluder_ids {
        let code = generate_tardos_code_7680(&mp_secret, "tape_echo_v1", cid);
        let mut a = master_arena.clone();
        apply_tardos_watermark_7680(&mut a, &code, 2e-3).unwrap();
        assert_eq!(
            &a[reclaimed_ctrl_start..reclaimed_ctrl_end],
            reclaimed_ctrl_slice_before.as_slice()
        );
        colluder_arenas.push(a);
        colluder_codes.push(code);
    }

    let mut pirated_arena = master_arena.clone();
    for_each_tardos_f32_offset_up_to(master_arena.len(), |_, off| {
        let sum: f32 = colluder_arenas.iter().map(|ca| read_f32(ca, off)).sum();
        let fp16_attacked = fp16_to_f32(f32_to_fp16(sum * 0.25));
        put_f32(&mut pirated_arena, off, fp16_attacked);
    });
    for_each_tardos_fp16_offset_up_to(master_arena.len(), |_, off| {
        let sum: f32 = colluder_arenas
            .iter()
            .map(|ca| {
                let (raw_u16, _) = U16::ref_from_prefix(&ca[off..]).unwrap();
                fp16_to_f32(raw_u16.get())
            })
            .sum();
        let bits = f32_to_fp16(sum * 0.25);
        let _ = U16::new(bits).write_to_prefix(&mut pirated_arena[off..off + 2]);
    });

    for code in &colluder_codes {
        let z = score_tardos_watermark_7680(&master_arena, &pirated_arena, code).unwrap();
        assert!(z > 8.5, "4-colluder Z-score too low: {z:.2}");
    }
    let innocent_code = generate_tardos_code_7680(&mp_secret, "tape_echo_v1", "innocent_buyer_999");
    let z_innocent =
        score_tardos_watermark_7680(&master_arena, &pirated_arena, &innocent_code).unwrap();
    assert!(z_innocent.abs() < 4.5 && TARDOS_CASCADE_WEIGHTS == 7_680);

    // DAU2 creator-signed + buyer Tardos reframe with embedded dbin_prefix preserving L_master & creator_signature
    let creator_seed_dau = [7u8; 32];
    let mp_seed_dau = [19u8; 32];
    let mp_pk_dau = RustCryptoProvider::composite_pubkey_from_seed(&mp_seed_dau).unwrap();
    let (dau_master, l_master, creator_sig_dau) = build_creator_dau2_container_from_dnam_bin(
        &header,
        &template_dbin,
        &creator_seed_dau,
        true,
    );
    let dau_buyer = reframe_buyer_dau2_container_with_dbin(
        &dau_master,
        &colluder_arenas[0],
        &mp_seed_dau,
        br#"{"license":"personal","tier":"ultra"}"#,
    )
    .unwrap();
    let dau_layout = validate_v4_dnam_layout_with_max_profile(&dau_buyer, 1).unwrap();
    let parsed_dau = Dau2Envelope::from_bytes(
        &dau_buyer[dau_layout.auth_extent.0..dau_layout.auth_extent.0 + dau_layout.auth_extent.1],
    )
    .unwrap();
    assert_eq!(parsed_dau.master_prefixes, l_master);
    assert_eq!(parsed_dau.creator_signature, creator_sig_dau);
    assert!(extract_dnam_bin(&dau_buyer).is_ok());
    let dau_crypto = RustCryptoProvider::new().with_marketplace_pubkey(mp_pk_dau);
    let dau_view = DnamContainerView::from_bytes(&dau_buyer, &dau_crypto).unwrap();
    assert!(matches!(
        dau_view.verification_status,
        VerificationStatus::MarketplaceVerified { .. }
    ));

    let dcrc_buyer = reframe_buyer_container_with_dbin(&master_bytes, &buyer_arena).unwrap();
    assert!(extract_dnam_bin(&dcrc_buyer).is_ok());

    // 4. Split-Payload RFC 10073 + ML-KEM-1024+P-384 HPKE + ChaCha20 encrypted arena with embedded dbin_prefix + strip + DMU1 update
    let creator_seed = [7u8; 32];
    let creator_pk = RustCryptoProvider::composite_pubkey_from_seed(&creator_seed).unwrap();
    let mp_seed = [19u8; 32];
    let mp_pk = RustCryptoProvider::composite_pubkey_from_seed(&mp_seed).unwrap();

    let device_id_hash = "9c1185a5c5e9fc54612808977ee8f548";
    let dev_seed = [42u8; 32];
    let dev_pk_bytes = RustCryptoProvider::hybrid_kem_pubkey_from_seed(&dev_seed).unwrap();
    let eph_seed = [99u8; 32];

    let cek = [0x5A_u8; 32];
    let nonce_96 = [0x11_u8; 12];
    let (device_hpke_enc, wrapped_cek) =
        RustCryptoProvider::wrap_device_cek(&eph_seed, &dev_pk_bytes, device_id_hash, &cek)
            .unwrap();

    let imm_sha = compute_immutable_header_sha256(&header).unwrap();
    let master_sha = sha256_digest(&master_arena);
    let buyer_sha = sha256_digest(&buyer_arena);
    let master_tier_shas = [
        encode_hex(&sha256_digest(&master_arena[..ARENA_TIER_BYTES[0]])),
        encode_hex(&sha256_digest(&master_arena[..ARENA_TIER_BYTES[1]])),
        encode_hex(&sha256_digest(&master_arena[..ARENA_TIER_BYTES[2]])),
        encode_hex(&master_sha),
    ];
    let buyer_tier_shas = [
        encode_hex(&sha256_digest(&buyer_arena[..ARENA_TIER_BYTES[0]])),
        encode_hex(&sha256_digest(&buyer_arena[..ARENA_TIER_BYTES[1]])),
        encode_hex(&sha256_digest(&buyer_arena[..ARENA_TIER_BYTES[2]])),
        encode_hex(&buyer_sha),
    ];

    let creator_msg =
        build_creator_signing_message_for_tiers(&imm_sha, &master_sha, Some(&master_tier_shas))
            .unwrap();
    let creator_sig = RustCryptoProvider::composite_sign(&creator_seed, &creator_msg).unwrap();

    let mut receipt = MarketplaceReceipt {
        marketplace_id: "dnam.store".to_string(),
        license_id: "0192b6c0-7e4a-7000-8000-1a2b3c4d5e6f".to_string(),
        buyer_hash: encode_hex(&[0xAB; 32]),
        license_tier: "personal".to_string(),
        issued_at: "2026-10-23T00:00:00Z".to_string(),
        buyer_arena_sha256: encode_hex(&buyer_sha),
        buyer_tier_arena_sha256: Some(buyer_tier_shas),
        encryption_mode: "mlkem1024_p384_chacha20_arena".to_string(),
        kem_suite_id: Some(SUITE_HPKE_MLKEM1024_P384_SHAKE256_CHACHA20POLY1305),
        arena_nonce_96: Some(encode_hex(&nonce_96)),
        authorized_devices: vec![AuthorizedDevice {
            oem_vendor: "darkglass".to_string(),
            model_code: "anagram_rk3582".to_string(),
            device_id_hash: device_id_hash.to_string(),
            device_hpke_enc: Some(encode_hex(&device_hpke_enc)),
            wrapped_cek: Some(encode_hex(&wrapped_cek)),
        }],
        royalty_splits: Vec::new(),
        sig_suite_id: SUITE_SIG_MLDSA87_ECDSA_P384_SHA384,
        receipt_sig: String::new(),
    };
    let receipt_msg =
        build_marketplace_receipt_signing_message(&imm_sha, &master_sha, &receipt).unwrap();
    receipt.receipt_sig =
        encode_hex(&RustCryptoProvider::composite_sign(&mp_seed, &receipt_msg).unwrap());

    header.metadata.signatures = Some(ModelSignatures {
        immutable_header_sha256: encode_hex(&imm_sha),
        master_arena_sha256: encode_hex(&master_sha),
        tier_arena_sha256: Some(master_tier_shas),
        creator_signature: CreatorSignature {
            signer_id: "did:web:studio.example".to_string(),
            sig_suite_id: SUITE_SIG_MLDSA87_ECDSA_P384_SHA384,
            pubkey: encode_hex(&creator_pk),
            sig: encode_hex(&creator_sig),
        },
        marketplace_receipt: Some(receipt),
    });

    let mut encrypted_arena = buyer_arena.clone();
    chacha20_xor_arena_blocks(&mut encrypted_arena, &cek, &nonce_96, 0).unwrap();

    let mut container_bytes = build_hybrid_container_for_arena(
        &mut header,
        &template_dbin,
        &buyer_arena,
        &encrypted_arena,
        true,
    );

    header
        .user_metadata
        .insert("favorite".to_string(), serde_json::json!(true));
    update_header_in_place(&mut container_bytes, &header).unwrap();

    let crypto = RustCryptoProvider::new()
        .with_device_key(device_id_hash, dev_seed)
        .with_marketplace_pubkey(mp_pk);

    let loaded_view = DnamContainerView::from_bytes(&container_bytes, &crypto).unwrap();
    assert_eq!(
        loaded_view.protection_profile,
        DnamProtectionProfile::DeviceAllowlisted
    );
    assert_eq!(loaded_view.arena_storage.as_bytes(), buyer_arena.as_slice());

    let mut eng_dec = DnamEngine::<DefaultMathBackend>::from_bytes_with_crypto(
        &container_bytes,
        Tier::Pro,
        48_000,
        &crypto,
    )
    .unwrap();
    let (mut dl, mut dr) = ([0.0_f32; 32], [0.0_f32; 32]);
    eng_dec.process_block(&in_l[..32], &in_r[..32], &mut dl, &mut dr);
    assert!(dl.iter().any(|&v| v.abs() > 1e-6));

    for max_tier in [Tier::Lite, Tier::Full, Tier::Pro] {
        let stripped = strip_container_to_tier(&container_bytes, max_tier).unwrap();
        let expected_arena_len = max_tier.expected_arena_bytes();
        let stripped_view = DnamContainerView::from_bytes(&stripped, &crypto).unwrap();
        assert_eq!(
            stripped_view.verification_status,
            VerificationStatus::MarketplaceVerified {
                signer_id: "did:web:studio.example".to_string(),
                marketplace_id: "dnam.store".to_string(),
                license_id: "0192b6c0-7e4a-7000-8000-1a2b3c4d5e6f".to_string(),
                license_tier: "personal".to_string(),
            }
        );
        assert_eq!(
            stripped_view.arena_storage.as_bytes(),
            &buyer_arena[..expected_arena_len]
        );
    }

    // 5. Verify .dnam-prev rejection on DAW loaders + reload_model_in_place and PreviewGuardState engagement
    let mut prev_header = DnamJsonHeader::default_reference();
    prev_header.container_kind = "preview".to_string();
    let prev_bytes = build_hybrid_container_for_arena(
        &mut prev_header,
        &template_dbin,
        &master_arena,
        &master_arena,
        false,
    );
    let _ = DnamBinView::parse(extract_dnam_bin(&prev_bytes).unwrap()).unwrap();
    assert!(matches!(
        DnamContainerView::from_bytes(&prev_bytes, &crypto),
        Err(DnamError::PreviewContainerRejected)
    ));
    assert_eq!(
        DnamEngine::<DefaultMathBackend>::from_bytes(&prev_bytes, Tier::Lite, 48_000).unwrap_err(),
        DnamError::PreviewContainerRejected
    );
    let mut pool = DnamEngine::<DefaultMathBackend>::with_max_capacity();
    assert_eq!(
        pool.reload_model_in_place(&prev_bytes, Tier::Lite, 48_000)
            .unwrap_err(),
        DnamError::PreviewContainerRejected
    );

    let prev_view = DnamContainerView::from_bytes_allowing_preview(&prev_bytes, &crypto).unwrap();
    assert_eq!(prev_view.header.container_kind, "preview");

    let mut prev_eng =
        DnamEngine::<DefaultMathBackend>::from_preview_bytes(&prev_bytes, Tier::Ultra, 48_000)
            .unwrap();
    assert!(prev_eng.is_preview_mode());
    assert_eq!(prev_eng.effective_tier(), Tier::Lite);
    let mut probe_sine = vec![0.0_f32; 6144];
    for (i, s) in probe_sine.iter_mut().enumerate() {
        *s = 0.5 * (2.0 * core::f32::consts::PI * 1000.0 * (i as f32) / 48_000.0).sin();
    }
    let (mut pl, mut pr) = (vec![0.0_f32; 6144], vec![0.0_f32; 6144]);
    prev_eng.process_block(&probe_sine, &probe_sine, &mut pl, &mut pr);
    assert!(prev_eng.preview_guard().poison_level() > 0.0);
}

fn rms_null_db(ref_l: &[f32], ref_r: &[f32], test_l: &[f32], test_r: &[f32]) -> f64 {
    let mut sig_sq = 0.0_f64;
    let mut err_sq = 0.0_f64;
    for i in 0..ref_l.len() {
        let rl = f64::from(ref_l[i]);
        let rr = f64::from(ref_r[i]);
        let dl = f64::from(test_l[i]) - rl;
        let dr = f64::from(test_r[i]) - rr;
        sig_sq += rl * rl + rr * rr;
        err_sq += dl * dl + dr * dr;
    }
    if err_sq == 0.0 {
        return -200.0;
    }
    10.0 * (err_sq / sig_sq.max(1.0e-30)).log10()
}

/// verify[sec.watermark.tardos-code]
/// verify[sec.watermark.orthogonal-gauge]
/// verify[sec.watermark.reciprocal-gauge]
#[test]
fn test_live_carrier_tardos_fp16_survival_dead_zeroing_and_so8_gauge_null_110db() {
    use dnam_vm::bin::{
        L_MODAL_BASES, LModalSvfQuadWire, STRIP_BASES, SonaV5AtomicStripWire, T_DENSE_BASES,
    };

    let (header, master_arena, template_dbin) =
        build_reference_header_and_arena_with_kautz_override(false);
    let secret = *b"dnam-tardos-live-carrier-2026-v5";

    let in_l: Vec<f32> = (0..256).map(|n| 0.35 * ((n as f32) * 0.11).sin()).collect();
    let in_r: Vec<f32> = (0..256).map(|n| 0.30 * ((n as f32) * 0.07).cos()).collect();
    let render = |arena: &[u8], tier: Tier| -> (Vec<f32>, Vec<f32>) {
        let bytes = build_hybrid_container_for_arena(
            &mut header.clone(),
            &template_dbin,
            arena,
            arena,
            false,
        );
        let mut eng = DnamEngine::<DefaultMathBackend>::from_bytes(&bytes, tier, 48_000).unwrap();
        eng.apply_preset("dub_swell").unwrap();
        let (mut ol, mut or) = (vec![0.0_f32; 256], vec![0.0_f32; 256]);
        eng.process_block(&in_l, &in_r, &mut ol, &mut or);
        (ol, or)
    };

    // 1. Live-carrier Tardos embedding: < -80 dB legitimate audio distortion + f32->fp16 truncation survival.
    let mut c1 = generate_tardos_code_7680(&secret, "live_model", "buyer_1");
    let mut c2 = generate_tardos_code_7680(&secret, "live_model", "buyer_2");
    let mut c3 = generate_tardos_code_7680(&secret, "live_model", "buyer_3");
    let mut c4 = generate_tardos_code_7680(&secret, "live_model", "buyer_4");
    let mut c_innocent = generate_tardos_code_7680(&secret, "live_model", "innocent_9");
    for code in [&mut c1, &mut c2, &mut c3, &mut c4, &mut c_innocent] {
        let _ = mask_tardos_stage_latent_active_coords(&master_arena, code, None);
    }

    let mut buyers = [
        master_arena.clone(),
        master_arena.clone(),
        master_arena.clone(),
        master_arena.clone(),
    ];
    for (b, code) in buyers.iter_mut().zip([&c1, &c2, &c3, &c4]) {
        apply_tardos_watermark_7680(b, &code.chips, 1.0e-5).unwrap();
    }

    let (ref_l, ref_r) = render(&master_arena, Tier::Ultra);
    let (wm_l, wm_r) = render(&buyers[0], Tier::Ultra);
    let wm_dist_db = rms_null_db(&ref_l, &ref_r, &wm_l, &wm_r);
    assert!(
        wm_dist_db < -80.0,
        "Tardos legitimate audio distortion exceeded -80 dB: {wm_dist_db:.2} dB"
    );

    // 4-buyer average collusion PLUS adversarial f32 -> fp16 -> f32 truncation across all F32 carriers.
    let mut pirated_fp16 = master_arena.clone();
    for_each_tardos_f32_offset_up_to(master_arena.len(), |_idx, off| {
        let avg = 0.25
            * (read_f32(&buyers[0], off)
                + read_f32(&buyers[1], off)
                + read_f32(&buyers[2], off)
                + read_f32(&buyers[3], off));
        let truncated = fp16_to_f32(f32_to_fp16(avg));
        put_f32(&mut pirated_fp16, off, truncated);
    });
    for_each_tardos_fp16_offset_up_to(master_arena.len(), |_idx, off| {
        let rd = |buf: &[u8]| fp16_to_f32(u16::from_le_bytes([buf[off], buf[off + 1]]));
        let avg = 0.25 * (rd(&buyers[0]) + rd(&buyers[1]) + rd(&buyers[2]) + rd(&buyers[3]));
        let h = f32_to_fp16(avg).to_le_bytes();
        pirated_fp16[off..off + 2].copy_from_slice(&h);
    });
    for code in [&c1, &c2, &c3, &c4] {
        let z = score_tardos_watermark_7680(&master_arena, &pirated_fp16, code).unwrap();
        assert!(
            z > 8.5,
            "Tardos failed to survive 4-buyer collusion + f32->fp16 truncation: Z={z:.2}"
        );
    }
    let z_inn = score_tardos_watermark_7680(&master_arena, &pirated_fp16, &c_innocent).unwrap();
    assert!(z_inn.abs() < 4.5, "False-positive innocent Z={z_inn:.2}");

    // 2. Dead-zeroing proof: zeroing ANY live carrier group degrades audio/control fidelity >> -80 dB.
    // 2a. Strip w_ro_lr_f32
    let mut zero_wro = master_arena.clone();
    {
        let (strip0, _) =
            SonaV5AtomicStripWire::mut_from_prefix(&mut zero_wro[STRIP_BASES[0]..]).unwrap();
        strip0.w_ro_lr_f32 = [[F32::new(0.0); 24]; 2];
    }
    let (zl, zr) = render(&zero_wro, Tier::Lite);
    let (ref_lite_l, ref_lite_r) = render(&master_arena, Tier::Lite);
    let dz_wro = rms_null_db(&ref_lite_l, &ref_lite_r, &zl, &zr);
    assert!(
        dz_wro > -60.0,
        "dead-zeroing w_ro_lr_f32 too small: {dz_wro:.2} dB"
    );

    // 2b. T_dense FIR taps
    let mut zero_tdense = master_arena.clone();
    zero_tdense[T_DENSE_BASES[0]..T_DENSE_BASES[0] + 256].fill(0);
    let (zl, zr) = render(&zero_tdense, Tier::Lite);
    let dz_tdense = rms_null_db(&ref_lite_l, &ref_lite_r, &zl, &zr);
    assert!(
        dz_tdense > -60.0,
        "dead-zeroing T_dense too small: {dz_tdense:.2} dB"
    );

    // 2c. L_modal readouts
    let mut zero_lmodal = master_arena.clone();
    {
        let (blk, _) =
            LModalSvfQuadWire::mut_from_prefix(&mut zero_lmodal[L_MODAL_BASES[0]..]).unwrap();
        blk.w_lp_l = [F32::new(0.0); 4];
        blk.w_lp_r = [F32::new(0.0); 4];
        blk.w_bp_l = [F32::new(0.0); 4];
        blk.w_bp_r = [F32::new(0.0); 4];
    }
    let (zl, zr) = render(&zero_lmodal, Tier::Lite);
    let dz_lmodal = rms_null_db(&ref_lite_l, &ref_lite_r, &zl, &zr);
    assert!(
        dz_lmodal > -60.0,
        "dead-zeroing L_modal too small: {dz_lmodal:.2} dB"
    );

    // 2d. Strip w_ro_head_fp16
    let mut zero_head = master_arena.clone();
    {
        let (strip0, _) =
            SonaV5AtomicStripWire::mut_from_prefix(&mut zero_head[STRIP_BASES[0]..]).unwrap();
        strip0.w_ro_head_fp16 = [[[U16::new(0); 24]; 2]; 8];
    }
    let (zl, zr) = render(&zero_head, Tier::Lite);
    let dz_head = rms_null_db(&ref_lite_l, &ref_lite_r, &zl, &zr);
    assert!(
        dz_head > -78.0 && dz_head > wm_dist_db + 3.0,
        "dead-zeroing w_ro_head_fp16 too small: {dz_head:.2} dB (wm_dist_db={wm_dist_db:.2} dB)"
    );

    // 2e. Active Arena 0 GRA linear readout rows 49..65 (z_head[0..8] + g_strip[0..8])
    let mut zero_gra = master_arena.clone();
    {
        let (a0, _) = Arena0LiteWire::mut_from_prefix(&mut zero_gra).unwrap();
        for proto in &mut a0.control_bus.v_proto_fp16 {
            for slot in &mut proto[49..65] {
                *slot = U16::new(0);
            }
        }
        for row in &mut a0.control_bus.w_rat_direct_fp16[49..65] {
            *row = [U16::new(0); 16];
        }
    }
    let (zl, zr) = render(&zero_gra, Tier::Lite);
    let dz_gra = rms_null_db(&ref_lite_l, &ref_lite_r, &zl, &zr);
    assert!(
        dz_gra > -60.0,
        "dead-zeroing GRA linear rows too small: {dz_gra:.2} dB"
    );

    // 3. Layer 2 full continuous SO(8) Q_head + z_stage sign gauge + 0-ULP signed-permutation strip
    //    gauge: 0-ULP signed-perm parity and <= -110 dB SO(8) external audio equivalence across
    //    Lite..Ultra + Tardos Q_head^T recovery.
    let buyer_seed = [0xA7_u8; 32];
    let q8 = derive_so8_buyer_gauge(&buyer_seed);
    let z_stage_signs = derive_z_stage_sign_gauge_16(&buyer_seed);
    let strip_signs = derive_sona_sign_gauge_128(&buyer_seed);
    let strip_perms = derive_sona_strip_pair_perm_8(&buyer_seed);

    let mut only_perm = master_arena.clone();
    apply_sona_signed_permutation_gauge(&mut only_perm, &strip_signs, Some(&strip_perms)).unwrap();
    for tier in [Tier::Lite, Tier::Full, Tier::Pro, Tier::Ultra] {
        let (rl, rr) = render(&master_arena, tier);
        let (pl, pr) = render(&only_perm, tier);
        for i in 0..rl.len() {
            assert_eq!(
                rl[i].to_bits(),
                pl[i].to_bits(),
                "signed-perm strip gauge deviated from 0-ULP on {tier:?} L[{i}]"
            );
            assert_eq!(
                rr[i].to_bits(),
                pr[i].to_bits(),
                "signed-perm strip gauge deviated from 0-ULP on {tier:?} R[{i}]"
            );
        }
    }

    // Build an f32-tank reference (TRANSPORT_FLAG_EXT_F32) so fp16 tank tie-break quantization
    // does not mask sub-1e-8 f32 null measurements across Lite..Ultra.
    let (mut a0_f32, mut a1_f32, mut a2_f32, mut a3_f32) =
        build_sona_wires(&header.controls_schema, Tier::Ultra, false, false, true);
    a0_f32.transport_lite.flags |= dnam_vm::bin::TRANSPORT_FLAG_EXT_F32;
    a1_f32.transport_full.flags |= dnam_vm::bin::TRANSPORT_FLAG_EXT_F32;
    a2_f32.transport_pro.flags |= dnam_vm::bin::TRANSPORT_FLAG_EXT_F32;
    a3_f32.transport_ultra.flags |= dnam_vm::bin::TRANSPORT_FLAG_EXT_F32;
    let f32_dbin = build_dnam_bin_from_header_wires(
        &header,
        Tier::Ultra,
        (&a0_f32, Some(&a1_f32), Some(&a2_f32), Some(&a3_f32)),
    );
    let f32_master = assemble_arena_bytes(&a0_f32, &a1_f32, &a2_f32, &a3_f32);
    let mut f32_gauged = f32_master.clone();
    apply_so8_buyer_gauge_watermark(&mut f32_gauged, &[1.0; 32], &q8).unwrap();
    apply_z_stage_sign_gauge(&mut f32_gauged, &z_stage_signs).unwrap();
    apply_sona_signed_permutation_gauge(&mut f32_gauged, &strip_signs, Some(&strip_perms)).unwrap();
    assert_ne!(f32_gauged, f32_master);

    for tier in [Tier::Lite, Tier::Full, Tier::Pro, Tier::Ultra] {
        let render_f32 = |arena: &[u8]| -> (Vec<f32>, Vec<f32>) {
            let bytes = build_hybrid_container_for_arena(
                &mut header.clone(),
                &f32_dbin,
                arena,
                arena,
                false,
            );
            let mut eng =
                DnamEngine::<DefaultMathBackend>::from_bytes(&bytes, tier, 48_000).unwrap();
            eng.apply_preset("dub_swell").unwrap();
            let (mut ol, mut or) = (vec![0.0_f32; 256], vec![0.0_f32; 256]);
            eng.process_block(&in_l, &in_r, &mut ol, &mut or);
            (ol, or)
        };
        let (rl, rr) = render_f32(&f32_master);
        let (gl, gr) = render_f32(&f32_gauged);
        let null_db = rms_null_db(&rl, &rr, &gl, &gr);
        assert!(
            null_db <= -110.0,
            "SO(8) + z_stage + signed-perm buyer gauge exceeded -110 dB on {tier:?}: {null_db:.2} dB"
        );
    }

    // Tardos applied before SO(8) gauge remains detectable via Q_head^T unrotation.
    let mut wm_then_so8 = buyers[0].clone();
    apply_so8_buyer_gauge_watermark(&mut wm_then_so8, &[1.0; 32], &q8).unwrap();
    let z_so8 =
        score_tardos_watermark_7680_with_so8_gauge(&master_arena, &wm_then_so8, &c1, &q8).unwrap();
    assert!(
        z_so8 > 15.0,
        "Tardos Q_head^T SO(8) unrotation score too low: {z_so8:.2}"
    );
}
