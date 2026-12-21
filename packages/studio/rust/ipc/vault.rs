#![forbid(unsafe_code)]
//! SONA v5.0 `Live`/`Master` PDC helper and instant `.dnam-proj` v5.0 `STAT`/`GRAS` Capture Vault
//! IPC handlers (`< 0.2 ms` `STAT` & `< 10 ms` `GRAS` zero-WAV edits).

use std::fs;
use std::path::Path;
use std::time::Instant;

use dnam_capture::proj::{
    DnamProjView, ProjChunkKind, export_runtime_dnam_bin, resolve_proj_stat_zero_wav,
    set_capture_enabled,
};
use dnam_capture::solver::AfarsGrasCapsuleWire;
use dnam_engine::provenance::DefaultCryptoProvider;
use serde_json::{Value, json};

use crate::error::{StudioError, StudioResult};

use super::{StudioIpcRequest, StudioIpcResponse};

/// Exact `64 B`-aligned wire size of one `AFARS` `"GRAS"` pullback sufficiency record (`7,104 B`).
pub const AFARS_GRAS_RECORD_BYTES: usize = core::mem::size_of::<AfarsGrasCapsuleWire>();

const _: () = assert!(AFARS_GRAS_RECORD_BYTES == 7_104);
const _: () = assert!(AFARS_GRAS_RECORD_BYTES.is_multiple_of(64));

/// Returns `true` when `byte_len` encodes `W_s >= 1` contiguous `7,104 B` `"GRAS"` records
/// (`W_s = 1` stationary `7,104 B`, `W_s = 5` V-fold sweep `35,520 B`;
/// `ref[container.proj.stat-uplo-u]`).
#[must_use]
pub const fn is_valid_gras_chunk_len(byte_len: usize) -> bool {
    byte_len >= AFARS_GRAS_RECORD_BYTES && byte_len.is_multiple_of(AFARS_GRAS_RECORD_BYTES)
}

/// Canonical SONA v5.0 host-sample `PDC` latency across `44.1..384 kHz` for `Live` (`20 / 20 / 3`)
/// and `Master` (`38 / 32 / 3`) render modes.
#[must_use]
pub const fn sona_v5_pdc_samples(sample_rate_hz: u32, is_master: bool) -> u32 {
    if sample_rate_hz <= 96_000 {
        if is_master { 38 } else { 20 }
    } else if sample_rate_hz <= 192_000 {
        if is_master { 32 } else { 20 }
    } else {
        3
    }
}

/// Validates and parses the requested render mode (`"live"` | `"master"`).
pub fn parse_render_mode(req: &StudioIpcRequest) -> StudioResult<&'static str> {
    let raw = req
        .args
        .get("mode")
        .and_then(Value::as_str)
        .ok_or_else(|| StudioError::Validation("Missing render mode ('live' | 'master')".into()))?;
    match raw {
        "live" => Ok("live"),
        "master" => Ok("master"),
        other => Err(StudioError::Validation(format!(
            "Unsupported render mode '{other}' (expected 'live' or 'master')"
        ))),
    }
}

/// Handles `"toggle_vault_stem"` by mutating a stem's enabled flag inside a `.dnam-proj` v5.0
/// Capture Vault via `dnam_capture::proj::set_capture_enabled` (`< 10 ms` zero-WAV `GRAS` path).
pub fn handle_toggle_vault_stem(
    req: &StudioIpcRequest,
    project_path: Option<&Path>,
) -> StudioResult<StudioIpcResponse> {
    let Some(path) = project_path else {
        return Ok(StudioIpcResponse {
            ok: false,
            data: json!({ "error": "No .dnam-proj project path provided" }),
        });
    };
    let stem_id = req
        .args
        .get("stemId")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| StudioError::Validation("Missing non-empty 'stemId' argument".into()))?;
    let enabled = req
        .args
        .get("enabled")
        .and_then(Value::as_bool)
        .ok_or_else(|| StudioError::Validation("Missing boolean 'enabled' argument".into()))?;

    let bytes = fs::read(path)?;
    let started = Instant::now();
    let updated_bytes = set_capture_enabled(&bytes, stem_id, enabled)?;
    let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
    fs::write(path, &updated_bytes)?;

    let crypto = DefaultCryptoProvider::default();
    let view = DnamProjView::from_bytes(&updated_bytes, &crypto)?;
    let active_stems = view
        .manifest
        .stems_registry
        .iter()
        .filter(|s| s.enabled)
        .count();
    let mut gras_total_bytes = 0_usize;
    for stem in &view.manifest.stems_registry {
        if let Some(gras_slice) = view.chunk_slice(ProjChunkKind::Gras, stem.chunk_id) {
            if !is_valid_gras_chunk_len(gras_slice.len()) {
                return Err(StudioError::Validation(format!(
                    "Invalid GRAS chunk byte length {} for stem '{}' (expected non-empty multiple of {AFARS_GRAS_RECORD_BYTES} B)",
                    gras_slice.len(),
                    stem.stem_id
                )));
            }
            gras_total_bytes += gras_slice.len();
        }
    }
    let gras_record_count = gras_total_bytes / AFARS_GRAS_RECORD_BYTES;

    let active_reference_pivot_stem_id = view
        .manifest
        .stems_registry
        .iter()
        .find(|s| s.enabled && s.is_reference_pivot)
        .map(|s| s.stem_id.as_str());

    Ok(StudioIpcResponse {
        ok: true,
        data: json!({
            "stemId": stem_id,
            "enabled": enabled,
            "elapsedMs": elapsed_ms,
            "projBytesLen": updated_bytes.len(),
            "activeStems": active_stems,
            "totalStems": view.manifest.stems_registry.len(),
            "activeReferencePivotStemId": active_reference_pivot_stem_id,
            "grasTotalBytes": gras_total_bytes,
            "grasRecordCount": gras_record_count,
        }),
    })
}

/// Handles `"resolve_vault_stat"` by executing a `< 0.2 ms` zero-WAV `STAT` `uplo='U'` re-solve
/// directly from the `.dnam-proj` container without touching any raw `.wav` files.
pub fn handle_resolve_vault_stat(
    req: &StudioIpcRequest,
    project_path: Option<&Path>,
) -> StudioResult<StudioIpcResponse> {
    let Some(path) = project_path else {
        return Ok(StudioIpcResponse {
            ok: false,
            data: json!({ "error": "No .dnam-proj project path provided" }),
        });
    };
    let ridge_rel = req
        .args
        .get("ridgeRel")
        .and_then(Value::as_f64)
        .unwrap_or(1.0e-6);
    if !ridge_rel.is_finite() || ridge_rel < 0.0 {
        return Err(StudioError::Validation(
            "Invalid non-negative finite 'ridgeRel' argument".into(),
        ));
    }

    let bytes = fs::read(path)?;
    let crypto = DefaultCryptoProvider::default();
    let view = DnamProjView::from_bytes(&bytes, &crypto)?;
    let Some(stat_bytes) = view.chunk_slice(ProjChunkKind::Stat, 0) else {
        return Ok(StudioIpcResponse {
            ok: false,
            data: json!({ "error": "Project container does not include a STAT chunk" }),
        });
    };
    let dnam_bin = export_runtime_dnam_bin(&bytes, None)?;
    let started = Instant::now();
    let updated_dbin = resolve_proj_stat_zero_wav(stat_bytes, &dnam_bin, ridge_rel)?;
    let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;

    Ok(StudioIpcResponse {
        ok: true,
        data: json!({
            "ridgeRel": ridge_rel,
            "elapsedMs": elapsed_ms,
            "dnamBinBytesLen": updated_dbin.len(),
        }),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::env;
    use std::path::PathBuf;
    use std::time::{SystemTime, UNIX_EPOCH};

    use dnam_capture::CORESET_FP32_FRAMES_PER_STEM;
    use dnam_capture::proj::{
        DnamProjManifest, ProjChunkInput, StemProvenance, StemRegistryEntry, StmcTrajectoryWindow,
        build_dnam_proj_container, build_dnam_proj_container_with_dnam_bin,
        build_proj_inpc_capsule, build_proj_stmc_capsule, pack_block_triangular_stat_uplo_u,
        set_stmc_capsule_reference_pivot_flag,
    };
    use dnam_capture::solver::{
        BlockTriangularStatPayload, SonaV5ModelF64, encode_v5_model_to_dnam_bin,
    };
    use dnam_engine::Tier;
    use std::collections::BTreeMap;

    use crate::ipc::StudioIpcHandler;

    fn temp_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = env::temp_dir().join(format!("dnam_studio_vault_{tag}_{nanos}"));
        let _ = fs::create_dir_all(&dir);
        dir
    }

    #[test]
    fn sona_v5_pdc_matches_multirate_table() {
        assert_eq!(sona_v5_pdc_samples(44_100, false), 20);
        assert_eq!(sona_v5_pdc_samples(48_000, false), 20);
        assert_eq!(sona_v5_pdc_samples(96_000, false), 20);
        assert_eq!(sona_v5_pdc_samples(176_400, false), 20);
        assert_eq!(sona_v5_pdc_samples(192_000, false), 20);
        assert_eq!(sona_v5_pdc_samples(352_800, false), 3);
        assert_eq!(sona_v5_pdc_samples(384_000, false), 3);

        assert_eq!(sona_v5_pdc_samples(44_100, true), 38);
        assert_eq!(sona_v5_pdc_samples(48_000, true), 38);
        assert_eq!(sona_v5_pdc_samples(96_000, true), 38);
        assert_eq!(sona_v5_pdc_samples(176_400, true), 32);
        assert_eq!(sona_v5_pdc_samples(192_000, true), 32);
        assert_eq!(sona_v5_pdc_samples(352_800, true), 3);
        assert_eq!(sona_v5_pdc_samples(384_000, true), 3);

        assert!(!is_valid_gras_chunk_len(0));
        assert!(!is_valid_gras_chunk_len(64));
        assert!(is_valid_gras_chunk_len(AFARS_GRAS_RECORD_BYTES));
        assert!(is_valid_gras_chunk_len(AFARS_GRAS_RECORD_BYTES * 5));
        assert!(!is_valid_gras_chunk_len(AFARS_GRAS_RECORD_BYTES + 64));
    }

    #[test]
    fn vault_ipc_validates_modes_paths_and_arguments() {
        assert_eq!(
            parse_render_mode(&StudioIpcRequest {
                command: "set_render_mode".into(),
                args: json!({"mode": "live"}),
            })
            .expect("live"),
            "live"
        );
        assert_eq!(
            parse_render_mode(&StudioIpcRequest {
                command: "set_render_mode".into(),
                args: json!({"mode": "master"}),
            })
            .expect("master"),
            "master"
        );
        assert!(
            parse_render_mode(&StudioIpcRequest {
                command: "set_render_mode".into(),
                args: json!({"mode": "invalid"}),
            })
            .is_err()
        );

        let no_proj_toggle = handle_toggle_vault_stem(
            &StudioIpcRequest {
                command: "toggle_vault_stem".into(),
                args: json!({"stemId": "s1", "enabled": false}),
            },
            None,
        )
        .expect("none path returns ok=false");
        assert!(!no_proj_toggle.ok);

        let no_proj_stat = handle_resolve_vault_stat(
            &StudioIpcRequest {
                command: "resolve_vault_stat".into(),
                args: json!({}),
            },
            None,
        )
        .expect("none path returns ok=false");
        assert!(!no_proj_stat.ok);

        let dir = temp_dir("stat_missing");
        let proj_path = dir.join("empty.dnam-proj");
        let manifest = DnamProjManifest::default_reference();
        let bytes = build_dnam_proj_container(&manifest, &[]).expect("build proj");
        fs::write(&proj_path, bytes).expect("write proj");

        assert!(
            handle_toggle_vault_stem(
                &StudioIpcRequest {
                    command: "toggle_vault_stem".into(),
                    args: json!({"stemId": "", "enabled": true}),
                },
                Some(&proj_path),
            )
            .is_err()
        );
        assert!(
            handle_resolve_vault_stat(
                &StudioIpcRequest {
                    command: "resolve_vault_stat".into(),
                    args: json!({"ridgeRel": -1.0}),
                },
                Some(&proj_path),
            )
            .is_err()
        );
        let missing_stat = handle_resolve_vault_stat(
            &StudioIpcRequest {
                command: "resolve_vault_stat".into(),
                args: json!({"ridgeRel": 1.0e-6}),
            },
            Some(&proj_path),
        )
        .expect("missing stat returns ok=false");
        assert!(!missing_stat.ok);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn vault_ipc_resolves_stat_and_toggles_gras_stem_end_to_end() {
        let dir = temp_dir("stat_gras_ok");
        let proj_path = dir.join("vault_v5.dnam-proj");

        let model = SonaV5ModelF64::new(48_000.0);
        let dbin = encode_v5_model_to_dnam_bin(&model, Tier::Lite).expect("encode dnam-bin");

        let dim = 30usize;
        let uplo_len = dim * (dim + 1) / 2;
        let mut gram = vec![0.0_f64; uplo_len];
        let mut rhs_l = vec![0.0_f64; dim];
        let mut rhs_r = vec![0.0_f64; dim];
        for j in 0..dim {
            let diag_idx = j * (j + 1) / 2 + j;
            gram[diag_idx] = 2.0;
            rhs_l[j] = 0.001 * (j as f64 + 1.0);
            rhs_r[j] = -0.001 * (j as f64 + 1.0);
        }
        let stat_payload = BlockTriangularStatPayload {
            dim,
            block_dims: vec![dim],
            gram_l: gram.clone(),
            gram_r: gram,
            rhs_l,
            rhs_r,
            input_digest_v3: [0_u8; 32],
            mono_shared_gram: true,
        };
        let stat_bytes = pack_block_triangular_stat_uplo_u(&stat_payload).expect("pack STAT");

        let wet_fp32 = vec![0_u8; CORESET_FP32_FRAMES_PER_STEM * 4];
        let mut sched = [0x44_u8; 320];
        sched[8..12].copy_from_slice(&1_024_u32.to_le_bytes());
        let inpc = build_proj_inpc_capsule(1, &[0x11; 256], &sched, &wet_fp32).expect("build INPC");

        let mut stmc_pivot = build_proj_stmc_capsule(
            0,
            1,
            1.0,
            0.0,
            &[0; 88],
            0,
            &[StmcTrajectoryWindow {
                control_id: 0,
                ctrl_kind: 0,
                active_opt: 0,
                u_phys: 0.5,
                window_weight: 1.0,
                emr_velocity: 0.0,
            }],
            &[0; 4_096],
            &wet_fp32,
        )
        .expect("build pivot STMC");
        set_stmc_capsule_reference_pivot_flag(&mut stmc_pivot, true).expect("set pivot flag");
        let stmc_axis = build_proj_stmc_capsule(
            1,
            1,
            1.0,
            0.0,
            &[0; 88],
            0,
            &[StmcTrajectoryWindow {
                control_id: 0,
                ctrl_kind: 0,
                active_opt: 0,
                u_phys: 0.9,
                window_weight: 1.0,
                emr_velocity: 0.0,
            }],
            &[0; 4_096],
            &wet_fp32,
        )
        .expect("build axis STMC");

        let sha = "0".repeat(64);
        let mut manifest = DnamProjManifest::default_reference();
        manifest.base.io_config.output_mode = "mono".into();
        manifest.stems_registry = vec![
            StemRegistryEntry {
                stem_id: "stem_00_reference_pivot".into(),
                chunk_id: 0,
                enabled: true,
                is_reference_pivot: true,
                controls_meta: BTreeMap::new(),
                provenance: StemProvenance {
                    input_pcm_sha256: sha.clone(),
                    target_pcm_sha256: sha.clone(),
                    num_frames: CORESET_FP32_FRAMES_PER_STEM as u64,
                },
                user_metadata: BTreeMap::new(),
                extracted_physics: None,
            },
            StemRegistryEntry {
                stem_id: "stem_axis".into(),
                chunk_id: 1,
                enabled: true,
                is_reference_pivot: false,
                controls_meta: BTreeMap::new(),
                provenance: StemProvenance {
                    input_pcm_sha256: sha.clone(),
                    target_pcm_sha256: sha,
                    num_frames: CORESET_FP32_FRAMES_PER_STEM as u64,
                },
                user_metadata: BTreeMap::new(),
                extracted_physics: None,
            },
        ];

        let proj_bytes = build_dnam_proj_container_with_dnam_bin(
            &mut manifest,
            &[
                ProjChunkInput {
                    kind: ProjChunkKind::Inpc,
                    chunk_id: 0,
                    payload: inpc,
                },
                ProjChunkInput {
                    kind: ProjChunkKind::Stmc,
                    chunk_id: 0,
                    payload: stmc_pivot,
                },
                ProjChunkInput {
                    kind: ProjChunkKind::Stmc,
                    chunk_id: 1,
                    payload: stmc_axis,
                },
                ProjChunkInput {
                    kind: ProjChunkKind::Stat,
                    chunk_id: 0,
                    payload: stat_bytes,
                },
            ],
            &dbin,
        )
        .expect("build v5 proj");
        fs::write(&proj_path, proj_bytes).expect("write v5 proj");

        let mut handler = StudioIpcHandler::default();
        let stat_resp = handler
            .handle(
                &StudioIpcRequest {
                    command: "resolve_vault_stat".into(),
                    args: json!({"ridgeRel": 1.0e-6}),
                },
                Some(&proj_path),
            )
            .expect("resolve_vault_stat");
        assert!(stat_resp.ok);
        assert!(stat_resp.data["dnamBinBytesLen"].as_u64().unwrap_or(0) > 0);

        let toggle_resp = handler
            .handle(
                &StudioIpcRequest {
                    command: "toggle_vault_stem".into(),
                    args: json!({"stemId": "stem_axis", "enabled": false}),
                },
                Some(&proj_path),
            )
            .expect("toggle_vault_stem");
        assert!(toggle_resp.ok);
        assert_eq!(toggle_resp.data["activeStems"], json!(1));
        assert_eq!(toggle_resp.data["totalStems"], json!(2));
        assert_eq!(
            toggle_resp.data["activeReferencePivotStemId"],
            json!("stem_00_reference_pivot")
        );
        let gras_bytes = toggle_resp.data["grasTotalBytes"].as_u64().unwrap_or(0) as usize;
        assert!(gras_bytes == 0 || is_valid_gras_chunk_len(gras_bytes));

        // Re-enable stem_axis and then mute the active Reference Pivot to verify auto-promotion.
        let reenable_resp = handler
            .handle(
                &StudioIpcRequest {
                    command: "toggle_vault_stem".into(),
                    args: json!({"stemId": "stem_axis", "enabled": true}),
                },
                Some(&proj_path),
            )
            .expect("re-enable stem_axis");
        assert!(reenable_resp.ok);
        assert_eq!(reenable_resp.data["activeStems"], json!(2));

        let promote_resp = handler
            .handle(
                &StudioIpcRequest {
                    command: "toggle_vault_stem".into(),
                    args: json!({"stemId": "stem_00_reference_pivot", "enabled": false}),
                },
                Some(&proj_path),
            )
            .expect("disable reference pivot and auto-promote stem_axis");
        assert!(promote_resp.ok);
        assert_eq!(promote_resp.data["activeStems"], json!(1));
        assert_eq!(
            promote_resp.data["activeReferencePivotStemId"],
            json!("stem_axis")
        );

        let _ = fs::remove_dir_all(&dir);
    }
}
