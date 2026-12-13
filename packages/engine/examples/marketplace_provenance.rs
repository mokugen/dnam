//! Example 3: Digital Marketplace Provenance, Isometric Gauge Watermarking & Tardos Tracing
//! (`examples/marketplace_provenance.rs`).
//!
//! Demonstrates:
//! 1. Extracting the 224-D Gauge-Invariant Structural Hash (`extract_structural_hash_224d`).
//! 2. Embedding a buyer-specific Exact Isometric Gauge Watermark (`apply_isometric_gauge_watermark`)
//!    and 128-lane `0-ULP` `SONA v5.0` signed-permutation strip gauge (`apply_sona_signed_permutation_gauge`)
//!    that preserve the 224-D structural hash (`cosine_similarity == 1.000000`).
//! 3. Embedding and scoring the 7,680-coordinate `TardosCodebook7680` live-carrier watermark
//!    with `Q_buyer` unrotation (`score_tardos_watermark_7680_with_buyer_gauge`).
//! 4. License-scoped HMAC-SHA256 seed derivation and `L_modal` tier-local structural fingerprinting.
//! 5. Anti-clone revocation gate evaluation and `.dnam-prev` storefront preview containment.
//!
//! Run with:
//!   `cargo run -p dnam-engine --example marketplace_provenance`

use dnam_engine::container::{
    ARENA_OFFSET_ULTRA_END, DnamContainerView, build_dnam_container_from_dnam_bin,
};
use dnam_engine::provenance::security::{
    WatermarkSeedScope, derive_watermark_seed_hmac_sha256, evaluate_anticlone_revocation_policy,
    extract_cabinet_tier_fingerprint_component,
};
use dnam_engine::provenance::{
    KAUTZ_TOTAL_CHANNELS, OpenArenaCryptoProvider, STAGE3_KAUTZ_BASES,
    apply_isometric_gauge_watermark, apply_sona_signed_permutation_gauge,
    apply_tardos_watermark_7680, derive_sona_sign_gauge_128, derive_sona_strip_pair_perm_8,
    extract_structural_hash_224d, generate_tardos_code_7680,
    score_tardos_watermark_7680_with_buyer_gauge, structural_cosine_similarity,
};
use dnam_engine::schema::{DnamError, DnamJsonHeader};
use dnam_kernels::f32_to_fp16;
use dnam_vm::bin::{
    Arena0LiteWire, Arena1FullDeltaWire, Arena2ProDeltaWire, Arena3UltraDeltaWire,
    DNBN_FLAG_AUTO_UNITY, DNBN_FLAG_STEREO_OUT, DnamBinBuildInput, LModalSvfQuadWire,
    SonaV5AtomicStripWire, encode_dnam_bin,
};
use dnam_vm::math::TANK_DC_BLOCKER_48K_F32;
use zerocopy::IntoBytes;
use zerocopy::byteorder::little_endian::{F32, U16};

fn populate_modal_bank(blk: &mut LModalSvfQuadWire, base_log2_fc: f32) {
    for lane in 0..4 {
        blk.log2_fc_hz[lane] = F32::new(base_log2_fc + 0.25 * (lane as f32));
        blk.k_fp16[lane] = U16::new(f32_to_fp16(0.22));
        blk.b_gamma[lane] = F32::new(0.35);
        blk.w_lp_l[lane] = F32::new(0.20);
        blk.w_bp_l[lane] = F32::new(-0.10);
        blk.w_lp_r[lane] = F32::new(0.16);
        blk.w_bp_r[lane] = F32::new(-0.08);
    }
}

fn populate_strip(strip: &mut SonaV5AtomicStripWire) {
    for ch in 0..2 {
        for tap in 0..24 {
            strip.w_ro_lr_f32[ch][tap] = F32::new(0.05 * (((tap + ch) % 5) as f32 + 1.0));
        }
    }
}

fn build_populated_tiers() -> (
    Arena0LiteWire,
    Arena1FullDeltaWire,
    Arena2ProDeltaWire,
    Arena3UltraDeltaWire,
) {
    let mut a0 = DnamBinBuildInput::default_arena0_lite();
    a0.meta_and_pooled_pq.cell_desc.tier_flags = U16::new(0x000F);
    a0.meta_and_pooled_pq.g_di_lr = [F32::new(1.0), F32::new(1.0)];
    populate_strip(&mut a0.strip_0);
    for (idx, blk) in a0.l_modal_lite.iter_mut().enumerate() {
        populate_modal_bank(blk, 7.0 + 0.5 * (idx as f32));
    }

    let mut a1 = Arena1FullDeltaWire::default_v5();
    populate_strip(&mut a1.strip_1);
    for (idx, blk) in a1.l_modal_full.iter_mut().enumerate() {
        populate_modal_bank(blk, 8.0 + 0.5 * (idx as f32));
    }

    let mut a2 = Arena2ProDeltaWire::default_v5();
    for s in &mut a2.strips_pro {
        populate_strip(s);
    }
    for (idx, blk) in a2.l_modal_pro.iter_mut().enumerate() {
        populate_modal_bank(blk, 9.0 + 0.5 * (idx as f32));
    }

    let mut a3 = Arena3UltraDeltaWire::default_v5();
    for s in &mut a3.strips_ultra {
        populate_strip(s);
    }
    for (idx, blk) in a3.l_modal_ultra.iter_mut().enumerate() {
        populate_modal_bank(blk, 10.0 + 0.5 * (idx as f32));
    }

    (a0, a1, a2, a3)
}

fn main() {
    // 1. Construct a 33,728-byte `SONA v5.0` `Arena 0..3` buffer from wire structs
    let (a0, a1, a2, a3) = build_populated_tiers();
    let mut master_arena = Vec::with_capacity(ARENA_OFFSET_ULTRA_END as usize);
    master_arena.extend_from_slice(a0.as_bytes());
    master_arena.extend_from_slice(a1.as_bytes());
    master_arena.extend_from_slice(a2.as_bytes());
    master_arena.extend_from_slice(a3.as_bytes());
    assert_eq!(master_arena.len(), ARENA_OFFSET_ULTRA_END as usize);

    // 2. Extract the 224-D gauge-invariant structural hash from the master model
    let hash_master = extract_structural_hash_224d(&master_arena).expect("valid master arena");

    // 3. Embed Mechanism A watermarks: 32-ch modal reciprocal scaling + SO(4) rotation + 128-lane 0-ULP SONA sign/perm gauge
    let mut buyer1_arena = master_arena.clone();
    let mut kappa = [1.0_f32; KAUTZ_TOTAL_CHANNELS];
    for (c, k) in kappa.iter_mut().enumerate() {
        *k = if c % 2 == 0 { 1.03 } else { 0.97 };
    }
    let theta = 0.25_f32;
    let (ct, st) = (theta.cos(), theta.sin());
    let q_rot = [
        [ct, -st, 0.0, 0.0],
        [st, ct, 0.0, 0.0],
        [0.0, 0.0, ct, -st],
        [0.0, 0.0, st, ct],
    ];
    apply_isometric_gauge_watermark(&mut buyer1_arena, &kappa, &q_rot)
        .expect("isometric gauge watermark applied");
    let sona_signs = derive_sona_sign_gauge_128(&[0x42_u8; 32]);
    let sona_perms = derive_sona_strip_pair_perm_8(&[0x42_u8; 32]);
    apply_sona_signed_permutation_gauge(&mut buyer1_arena, &sona_signs, Some(&sona_perms))
        .expect("SONA v5.0 0-ULP signed-permutation gauge watermark applied");

    // 4. Verify the 224-D structural hash is invariant under both gauge transformations
    let hash_buyer1 = extract_structural_hash_224d(&buyer1_arena).expect("valid buyer1 arena");
    let cos_sim = structural_cosine_similarity(&hash_master, &hash_buyer1);
    println!(
        "224-D Structural Hash Cosine Similarity (Master vs. Gauge-Rotated Buyer #1): {:.8}",
        cos_sim
    );

    // 5. Embed & detect 7,680-coordinate Coupled Tardos Traitor-Tracing Code for Buyer #1
    let secret_seed = [0x42_u8; 32];
    let code_buyer1 = generate_tardos_code_7680(&secret_seed, "model_uuid_001", "buyer_1001");
    let code_buyer2 = generate_tardos_code_7680(&secret_seed, "model_uuid_001", "buyer_1002");
    let code_buyer3 = generate_tardos_code_7680(&secret_seed, "model_uuid_001", "buyer_1003");

    apply_tardos_watermark_7680(&mut buyer1_arena, &code_buyer1, 1.5e-3)
        .expect("Tardos watermark applied");

    for (buyer_id, code) in [
        ("buyer_1001 (actual)", &code_buyer1),
        ("buyer_1002 (innocent)", &code_buyer2),
        ("buyer_1003 (innocent)", &code_buyer3),
    ] {
        let score = score_tardos_watermark_7680_with_buyer_gauge(
            &master_arena,
            &buyer1_arena,
            code,
            Some(&q_rot),
        )
        .expect("Tardos correlation computed");
        println!(
            "Candidate {:<22} -> Tardos correlation score: {:+.4}",
            buyer_id, score
        );
    }

    // 6. License-scoped HMAC-SHA256 watermark seed derivation & L_modal tier-local fingerprint (`Lite`: 2 banks = 256 B)
    let wm_key = [0x5A_u8; 32];
    let scope = WatermarkSeedScope {
        sig_suite_id: dnam_engine::provenance::SUITE_SIG_MLDSA87_ECDSA_P384_SHA384,
        marketplace_pubkey: vec![0x11; dnam_engine::provenance::COMPOSITE_SIG_PUBKEY_BYTES],
        watermark_key_id: [0x22; 16],
        creator_signed_manifest_sha256: [0x33; 32],
        model_id: [0x44; 16],
        watermark_profile_sha256: [0x55; 32],
        owning_tier: 1,
    };
    let buyer_seed =
        derive_watermark_seed_hmac_sha256(&wm_key, &scope, Some((&[0xAA; 16], &[0xBB; 16])))
            .expect("valid buyer seed");
    let modal0 = STAGE3_KAUTZ_BASES[0];
    let cabinet_fp =
        extract_cabinet_tier_fingerprint_component(&[], &master_arena[modal0..modal0 + 256], 8)
            .expect("valid L_modal tier-local fingerprint");
    println!(
        "Derived Buyer HMAC-SHA256 Seed[0..4]: {:02x?} | L_modal Fingerprint Dims: {}",
        &buyer_seed[..4],
        cabinet_fp.len(),
    );

    // 7. Verify 3-stage anti-cloning gate policy & `v5.0` `"container_kind": "preview"` rejection (`PreviewContainerRejected`)
    let gate_action = evaluate_anticlone_revocation_policy(true, true, false);
    let mut prev_hdr = DnamJsonHeader::default_reference();
    prev_hdr.container_kind = String::from("preview");
    let dnam_bin = encode_dnam_bin(&DnamBinBuildInput {
        reference_sample_rate_hz: prev_hdr.sample_rate_train_hz,
        header_flags: DNBN_FLAG_STEREO_OUT | DNBN_FLAG_AUTO_UNITY,
        ext_ring_pow2_frames: 0,
        ext_ring_lines: 0,
        ext_ring_format: 0,
        declared_max_delay_48k: 128,
        dc_blocker_pole_5hz: TANK_DC_BLOCKER_48K_F32,
        tail_time_ms: prev_hdr.io_config.tail_time_ms,
        switch_xfade_samples: prev_hdr.transport.switch_xfade_samples,
        content_hash_prefix: [0; 8],
        controls: &[],
        tsyn: &[],
        arena0: &a0,
        arena1: Some(&a1),
        arena2: Some(&a2),
        arena3: Some(&a3),
    })
    .expect("encode preview .dnam-bin");
    let prev_bytes = build_dnam_container_from_dnam_bin(&mut prev_hdr, &dnam_bin)
        .expect("build preview hybrid container");
    let preview_err =
        DnamContainerView::from_bytes(&prev_bytes, &OpenArenaCryptoProvider).unwrap_err();
    assert!(matches!(preview_err, DnamError::PreviewContainerRejected));
    println!(
        "Anti-clone gate action (no device evidence): {gate_action:?} | Preview container guard: {preview_err}"
    );
}
