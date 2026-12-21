#![forbid(unsafe_code)]
//! 16-stem `2.5 s` stereo `.dnam-proj` container size budget verification (`< 20 MB`).

use std::collections::BTreeMap;

use dnam_capture::CORESET_FP32_MAX_FRAMES_PER_STEM;
use dnam_capture::proj::{
    DnamProjView, PROJ_STAT_BYTES_ULTRA, ProjChunkInput, ProjChunkKind, STMC_FLAG_ENABLED,
    STMC_FLAG_REFERENCE_PIVOT, STMC_FLAG_STEREO, StemProvenance, StemRegistryEntry,
    StmcTrajectoryWindow, build_dnam_proj_container, build_proj_inpc_capsule,
    build_proj_stmc_capsule,
};
use dnam_capture::stimulus::waveforms::{
    compute_stmc_psd_88_and_spectral_4096, deterministic_seed_256, encode_coreset_fp32_with_frames,
};
use dnam_engine::provenance::DefaultCryptoProvider;

use super::targets::{base_manifest, make_range_control};

#[test]
fn test_case_26_sixteen_stem_25s_stereo_proj_container_under_20mb() {
    let seed = deterministic_seed_256(0x2426);
    let n_frames = CORESET_FP32_MAX_FRAMES_PER_STEM;
    let dry: Vec<f32> = (0..n_frames)
        .map(|i| 0.35 * (std::f32::consts::TAU * 440.0 * (i as f32) / 48_000.0).sin())
        .collect();
    let stereo_fp32 = encode_coreset_fp32_with_frames(n_frames, &dry, Some(&dry));
    let inpc_chunk = build_proj_inpc_capsule(2, &seed, &[0u8; 320], &stereo_fp32).unwrap();
    let (psd_88, spec_4096) = compute_stmc_psd_88_and_spectral_4096(&dry, Some(&dry));

    let mut manifest = base_manifest(false);
    manifest.base.controls_schema = vec![make_range_control("gain", 0.0, 1.0, 0.5)];
    let mut chunks = vec![
        ProjChunkInput {
            kind: ProjChunkKind::Inpc,
            chunk_id: 0,
            payload: inpc_chunk,
        },
        ProjChunkInput {
            kind: ProjChunkKind::Stat,
            chunk_id: 0,
            payload: vec![0u8; PROJ_STAT_BYTES_ULTRA],
        },
    ];
    let win = vec![StmcTrajectoryWindow {
        control_id: 0,
        ctrl_kind: 0,
        active_opt: 0,
        u_phys: 0.5,
        window_weight: 1.0,
        emr_velocity: 0.0,
    }];
    for stem_idx in 0..16_u16 {
        let stem_flags = if stem_idx == 0 {
            STMC_FLAG_ENABLED | STMC_FLAG_STEREO | STMC_FLAG_REFERENCE_PIVOT
        } else {
            STMC_FLAG_ENABLED | STMC_FLAG_STEREO
        };
        let stmc = build_proj_stmc_capsule(
            stem_idx,
            stem_flags,
            1.0,
            0.0,
            &psd_88,
            64,
            &win,
            &spec_4096,
            &stereo_fp32,
        )
        .unwrap();
        chunks.push(ProjChunkInput {
            kind: ProjChunkKind::Stmc,
            chunk_id: u32::from(stem_idx),
            payload: stmc,
        });
        manifest.stems_registry.push(StemRegistryEntry {
            stem_id: if stem_idx == 0 {
                "reference_pivot".to_string()
            } else {
                format!("stem_{stem_idx}")
            },
            chunk_id: u32::from(stem_idx),
            enabled: true,
            is_reference_pivot: stem_idx == 0,
            controls_meta: BTreeMap::new(),
            provenance: StemProvenance {
                input_pcm_sha256: "0".repeat(64),
                target_pcm_sha256: "0".repeat(64),
                num_frames: n_frames as u64,
            },
            user_metadata: BTreeMap::new(),
            extracted_physics: None,
        });
    }
    let proj_bytes = build_dnam_proj_container(&manifest, &chunks).unwrap();
    assert!(
        proj_bytes.len() + 262_144 < 20 * 1024 * 1024,
        "16-stem 2.5 s stereo .dnam-proj + 256 KB WGHT/CALB headroom must stay < 20 MB (got {} bytes)",
        proj_bytes.len()
    );
    let crypto = DefaultCryptoProvider::default();
    let view = DnamProjView::from_bytes(&proj_bytes, &crypto).unwrap();
    assert_eq!(view.manifest.stems_registry.len(), 16);
}
