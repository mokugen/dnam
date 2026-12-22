#![forbid(unsafe_code)]
//! Non-Destructive `.dnam-proj` (`DNPJ`, `v5.0`) Capture Vault Editing (`proj::vault`):
//! `add_capture`, `remove_capture`, `replace_capture`, `set_capture_enabled`,
//! `solve_captures_batch_into_proj`, and Two-Path (`Path 1` `0-ULP` `< 10 ms` Zero-WAV `CTLC`
//! Incremental vs. `Path 2` Deterministic Full Re-Pool) `SONA v5.0` Solve.
//!
//! Canonical References:
//! - `docs/specs/containers/project_container_format.md` (`ref[container.proj.lifecycle-states]`)
//! - `docs/specs/training/webgpu_and_varpro_solver.md` (`ref[train.pipeline.dispatch-solve]`)
//! - `docs/specs/training/iterative_resume_and_caching.md` (`ref[train.resume.kronecker-reassembly]`, `ref[train.cache.proj-vault]`)

pub mod edit;

use std::collections::{BTreeMap, BTreeSet};

use dnam_engine::Tier;
use dnam_engine::schema::DnamError;
use dnam_train::{AfarsAssemblyConfig, SonaV5ModelF64, encode_v5_model_to_dnam_bin};
use dnam_vm::bin::DnamBinView;
use zerocopy::FromBytes;
use zerocopy::byteorder::little_endian::{U16, U32};

pub use crate::audit::{
    recompute_vault_phase1_audit_and_clamps, recompute_vault_phase1_audit_and_clamps_with_windows,
};
use crate::solver::{
    SolverOptions, SolverQualityMode, StageBBackboneSpec, StageBSolveConfig, StageDAuditOptions,
    StageDFinalizeInputs, TrainerProgressHandle, TrainerProgressSnapshot, TrainingPhase,
    TrainingStatus, decode_coreset_lr, finalize_stage_d_and_audit_with_ctlc,
    run_stage_a_physics_probe_with_result, solve_stage_b_backbone_with_pass1,
};

use super::bundle::{VaultChunkInput, build_dnam_proj_container_from_vault_dbin};
use super::capsules::stat::{resolve_proj_ctlc_zero_wav, verify_proj_ctlc_slice};
use super::directory::{
    InpcHeader64BWire, ProjChunkKind, StmcHeader128BWire, StmcTrajectoryWindow,
    build_proj_stmc_capsule, verify_proj_inpc_capsule, verify_proj_stmc_capsule,
};
use super::schema::{DnamProjManifest, ExtractedPhysics, StemProvenance, StemRegistryEntry};
use super::{
    STMC_FLAG_ENABLED, STMC_FLAG_MODE_A_SWEEP, STMC_FLAG_REFERENCE_PIVOT, STMC_FLAG_STEREO,
    STMC_FLAG_WET_POLARITY_INVERTED,
};

pub use edit::{
    add_capture, add_capture_with_options, add_capture_with_progress, remove_capture,
    remove_capture_with_options, replace_capture, replace_capture_with_options,
    set_capture_enabled, set_capture_enabled_with_options, solve_captures_batch_into_proj,
    solve_captures_batch_with_options, solve_captures_batch_with_progress,
};

/// Specification of a single captured stem inserted or replaced in the `.dnam-proj` Capture Vault.
#[derive(Debug, Clone, PartialEq)]
pub struct VaultCaptureSpec {
    /// Unique stem identifier within the project.
    pub stem_id: String,
    /// True if this stem is the `ReferencePivot` (`w*`) anchor backing `STAT`.
    pub is_reference_pivot: bool,
    /// Initial enable state (`true` = active in solve & Phase-1 audit).
    pub enabled: bool,
    /// True if wet audio in `wet_coreset_fp32` is interleaved stereo (`2` channels).
    pub is_stereo: bool,
    /// Input pad linear gain applied during capture (`1.0` default).
    pub pad_gain_f32: f32,
    /// Sub-sample alignment lag in samples at `48 kHz`.
    pub fractional_lag_samples_f32: f32,
    /// Active physical control coordinates (`control_id -> f64 | String`).
    pub controls_meta: BTreeMap<String, serde_json::Value>,
    /// Dry/wet PCM SHA-256 provenance and frame count.
    pub provenance: StemProvenance,
    /// Creator stem notes/tags (excluded from immutable JCS digest).
    pub user_metadata: BTreeMap<String, serde_json::Value>,
    /// Optional white-box / blind extracted physical descriptors.
    pub extracted_physics: Option<ExtractedPhysics>,
    /// `1..=36` trajectory windows (`R = 1` for stationary stops, `R > 1` for Mode A sweeps).
    pub windows: Vec<StmcTrajectoryWindow>,
    /// `88 B` `uplo='U'` band-energy PSD summary.
    pub band_psd_summary_88: [u8; 88],
    /// Disjoint-comb carrier count recorded in `STMC`.
    pub n_comb_bins: u32,
    /// `4,096 B` spectral, sideband, and ballistic summary block.
    pub spectral_summary_4096: [u8; 4_096],
    /// Full-bandwidth `fp32` (`<f4`) wet coreset bytes (`384,000–480,000 B` mono or `768,000–960,000 B` stereo at `2.0–2.5 s`).
    pub wet_coreset_fp32: Vec<u8>,
    /// Optional raw `SPCM` chunk (`b"SPCM"` header + aligned PCM samples).
    pub optional_spcm: Option<Vec<u8>>,
}

impl VaultCaptureSpec {
    pub(super) fn to_stmc_bytes(&self, stem_index: u16) -> Result<Vec<u8>, DnamError> {
        let mut flags = 0u16;
        if self.enabled {
            flags |= STMC_FLAG_ENABLED;
        }
        if self.is_reference_pivot {
            flags |= STMC_FLAG_REFERENCE_PIVOT;
        }
        if self.windows.len() > 1 {
            flags |= STMC_FLAG_MODE_A_SWEEP;
        }
        if self.is_stereo {
            flags |= STMC_FLAG_STEREO;
        }
        if self
            .user_metadata
            .get("wet_polarity_inverted")
            .and_then(serde_json::Value::as_bool)
            == Some(true)
        {
            flags |= STMC_FLAG_WET_POLARITY_INVERTED;
        }
        build_proj_stmc_capsule(
            stem_index,
            flags,
            self.pad_gain_f32,
            self.fractional_lag_samples_f32,
            &self.band_psd_summary_88,
            self.n_comb_bins,
            &self.windows,
            &self.spectral_summary_4096,
            &self.wet_coreset_fp32,
        )
    }
}

/// Initializes a canonical 4-tier `SONA v5.0` `.dnam-bin` (`Ultra = 33,728 B` arena) from
/// `existing_dbin` or resting neutral identity.
pub(crate) fn initialize_backbone_dnam_bin_if_needed(
    existing_dbin: Option<&[u8]>,
) -> Result<Vec<u8>, DnamError> {
    if let Some(bytes) = existing_dbin
        && let Ok(view) = DnamBinView::parse(bytes)
        && view.retained_tier == Tier::Ultra
    {
        return Ok(bytes.to_vec());
    }
    let model = SonaV5ModelF64::new(48_000.0);
    encode_v5_model_to_dnam_bin(&model, Tier::Ultra)
        .map_err(|e| DnamError::SchemaValidationError(format!("{e}")))
}

pub(super) type ChunkDigest = (u32, [u8; 32]);

pub(super) struct VaultState {
    pub manifest: DnamProjManifest,
    pub calb: Option<(Vec<u8>, Option<ChunkDigest>)>,
    pub inpc: Option<(Vec<u8>, Option<ChunkDigest>)>,
    pub spcm_by_id: BTreeMap<u32, (Vec<u8>, Option<ChunkDigest>)>,
    pub stmc_by_id: BTreeMap<u32, Vec<u8>>,
    pub stmc_digests: BTreeMap<u32, ChunkDigest>,
    pub stat: Option<(Vec<u8>, Option<ChunkDigest>)>,
    pub ctlc_by_id: BTreeMap<u32, (Vec<u8>, Option<ChunkDigest>)>,
    pub wght_dnam_bin: Option<Vec<u8>>,
    pub compacted: bool,
}

pub(super) fn parse_validated_stmc_windows(
    stmc_buf: &[u8],
) -> Result<Vec<StmcTrajectoryWindow>, DnamError> {
    if stmc_buf.len() < 704 {
        return Ok(verify_proj_stmc_capsule(stmc_buf)?.windows);
    }
    let Ok((hdr, _)) = StmcHeader128BWire::ref_from_prefix(stmc_buf) else {
        return Ok(verify_proj_stmc_capsule(stmc_buf)?.windows);
    };
    let n_windows = usize::from(hdr.n_windows.get());
    let mut windows = Vec::with_capacity(n_windows);
    for idx in 0..n_windows {
        let off = 128 + idx * 16;
        windows.push(StmcTrajectoryWindow::from_bytes(&stmc_buf[off..off + 16])?);
    }
    Ok(windows)
}

pub(super) fn find_stem_pos(
    manifest: &DnamProjManifest,
    stem_id: &str,
) -> Result<usize, DnamError> {
    manifest
        .stems_registry
        .iter()
        .position(|s| s.stem_id == stem_id)
        .ok_or_else(|| {
            DnamError::SchemaValidationError(format!(
                "stem_id '{stem_id}' not found in stems_registry"
            ))
        })
}

pub(super) fn promote_first_enabled_star(stems: &mut [StemRegistryEntry]) {
    for entry in stems.iter_mut() {
        entry.is_reference_pivot = false;
    }
    // Prefer an enabled stationary non-sweep stem (excluding boundary supervision stems if an
    // active interior stationary stem exists), falling back to the first enabled stem.
    let preferred_pos = stems
        .iter()
        .position(|s| {
            s.enabled
                && !s.stem_id.starts_with("sweep_")
                && s.stem_id != "default_boundary_supervision"
        })
        .or_else(|| {
            stems
                .iter()
                .position(|s| s.enabled && !s.stem_id.starts_with("sweep_"))
        })
        .or_else(|| stems.iter().position(|s| s.enabled));
    if let Some(pos) = preferred_pos {
        stems[pos].is_reference_pivot = true;
    }
}

fn audit_clamp_count(manifest: &DnamProjManifest) -> u16 {
    manifest.audit_report.as_ref().map_or(0, |a| {
        (a.phase1_clamps.len() + a.phase3_clamps.len()) as u16
    })
}

fn emit_vault_phase(
    progress: &TrainerProgressHandle,
    phase: TrainingPhase,
    permille: u16,
    clamped_controls: u16,
    tier_phase_lock_db: [f32; 4],
) {
    if !progress.is_active() {
        return;
    }
    progress.emit(&TrainerProgressSnapshot {
        status: if phase == TrainingPhase::Completed {
            TrainingStatus::Completed
        } else {
            TrainingStatus::Running
        },
        phase,
        clamped_controls,
        progress_permille: permille,
        tier_phase_lock_db,
        ..Default::default()
    });
}

pub(super) fn rebuild_vault_container(
    state: VaultState,
    inpc_entry: (Vec<u8>, Option<ChunkDigest>),
    force_full_repool: bool,
    touched_controls: Option<BTreeSet<u16>>,
    options: SolverOptions,
) -> Result<Vec<u8>, DnamError> {
    rebuild_vault_container_with_progress(
        state,
        inpc_entry,
        force_full_repool,
        touched_controls,
        options,
        &TrainerProgressHandle::default(),
    )
}

pub(super) fn rebuild_vault_container_with_progress(
    mut state: VaultState,
    inpc_entry: (Vec<u8>, Option<ChunkDigest>),
    force_full_repool: bool,
    touched_controls: Option<BTreeSet<u16>>,
    options: SolverOptions,
    progress: &TrainerProgressHandle,
) -> Result<Vec<u8>, DnamError> {
    let (inpc_bytes, inpc_digest) = inpc_entry;
    let inpc_channels = if inpc_digest.is_some()
        && let Ok((hdr, _)) = InpcHeader64BWire::ref_from_prefix(&inpc_bytes)
        && inpc_bytes.len() >= 640
    {
        usize::from(hdr.channels.get())
    } else {
        usize::from(verify_proj_inpc_capsule(&inpc_bytes)?.channels)
    };

    let mut enabled_windows = BTreeMap::new();
    for stem in &state.manifest.stems_registry {
        if let Some(stmc_buf) = state.stmc_by_id.get_mut(&stem.chunk_id) {
            if stmc_buf.len() < 4_800 {
                let _ = verify_proj_stmc_capsule(stmc_buf)?;
            }
            let (hdr, _) =
                StmcHeader128BWire::mut_from_prefix(stmc_buf.as_mut_slice()).map_err(|_| {
                    DnamError::SchemaValidationError("truncated STMC header".to_string())
                })?;
            let cur_flags = hdr.flags.get();
            let mut new_flags = cur_flags;
            if stem.enabled {
                new_flags |= STMC_FLAG_ENABLED;
            } else {
                new_flags &= !STMC_FLAG_ENABLED;
            }
            if stem.is_reference_pivot {
                new_flags |= STMC_FLAG_REFERENCE_PIVOT;
            } else {
                new_flags &= !STMC_FLAG_REFERENCE_PIVOT;
            }
            if new_flags != cur_flags {
                hdr.flags = U16::new(new_flags);
                state.stmc_digests.remove(&stem.chunk_id);
            }
            if stem.enabled {
                enabled_windows.insert(stem.chunk_id, parse_validated_stmc_windows(stmc_buf)?);
            }
        }
    }
    recompute_vault_phase1_audit_and_clamps_with_windows(&mut state.manifest, &enabled_windows);

    let has_prior_wght = state.wght_dnam_bin.is_some();
    let mut dnam_bin = initialize_backbone_dnam_bin_if_needed(state.wght_dnam_bin.as_deref())?;
    let _ = state.manifest.base.compile_clamp_descriptors()?;

    let active_star = state
        .manifest
        .stems_registry
        .iter()
        .find(|s| s.enabled && s.is_reference_pivot)
        .cloned();

    let need_path2 =
        force_full_repool || !has_prior_wght || (active_star.is_some() != state.stat.is_some());

    let dry_lr = decode_coreset_lr(&inpc_bytes[640..], inpc_channels);
    let hint_raw = inpc_bytes
        .get(328..332)
        .and_then(|s| U32::ref_from_bytes(s).ok())
        .map_or(0_usize, |v| v.get() as usize);
    let active_frames = if hint_raw > 0 && hint_raw <= dry_lr.len() {
        hint_raw
    } else {
        dry_lr.len()
    };

    let mut stat_out = state.stat;
    let mut star_wet_opt: Option<Vec<[f32; 2]>> = None;
    let mut fallback_phase_lock: Option<[f32; 4]> = state
        .manifest
        .solver_telemetry
        .as_ref()
        .map(|s| s.tier_phase_lock_db);
    let mut accum_solve_ms = 0.0_f32;
    let _ = touched_controls;

    if need_path2 && options.clear_dynamic_w_ctrl {
        crate::solver::stage_c_knobs::clear_dnam_bin_control_bus_state(&mut dnam_bin)?;
    }

    let mut stage_b_certified_pass5 = false;
    let mut ran_unified_matryoshka = false;
    if need_path2 {
        if let Some(ref star_entry) = active_star
            && let Some(star_stmc_bytes) = state.stmc_by_id.get(&star_entry.chunk_id)
        {
            let star_flags = StmcHeader128BWire::ref_from_prefix(star_stmc_bytes)
                .map_or(0, |(h, _)| h.flags.get());
            let wet_lr = decode_coreset_lr(
                &star_stmc_bytes[4_800..],
                if (star_flags & STMC_FLAG_STEREO) != 0 {
                    2
                } else {
                    1
                },
            );
            let spec_arr: Option<&[u8; 4_096]> = star_stmc_bytes[704..4_800].try_into().ok();
            let eval_n = active_frames.min(wet_lr.len());
            let clamped = audit_clamp_count(&state.manifest);
            emit_vault_phase(
                progress,
                TrainingPhase::StageAPhysicsProbe,
                50,
                clamped,
                [f32::NAN; 4],
            );

            // Stage A: Physics Probe & Initial SONA Seeding (passed directly to Path 2 solver)
            let (stage_a_rep, pass1_res) = run_stage_a_physics_probe_with_result(
                &state.manifest,
                &mut dnam_bin,
                &dry_lr[..eval_n],
                &wet_lr[..eval_n],
                spec_arr,
                options.stage_a,
            );
            accum_solve_ms += stage_a_rep.elapsed_ms;
            if let Some(warn) = stage_a_rep.phase2_rail_warning {
                let ar = state
                    .manifest
                    .audit_report
                    .get_or_insert_with(Default::default);
                if !ar.phase2_rail_warnings.contains(&warn) {
                    ar.phase2_rail_warnings.push(warn);
                }
            }

            let (contrastive_stems, star_regime_offsets) = if stage_a_rep.preserved_backbone {
                (Vec::new(), None)
            } else {
                (
                    crate::solver::stage_b_backbone::contrastive_stems::collect_contrastive_offcenter_stems(
                        &state.manifest,
                        &state.stmc_by_id,
                        active_frames,
                    ),
                    crate::solver::stage_b_backbone::contrastive_stems::extract_star_regime_offsets(
                        &state.manifest,
                        active_frames,
                    ),
                )
            };

            let inpc_seed_256: Option<&[u8; 256]> =
                inpc_bytes.get(64..320).and_then(|s| s.try_into().ok());
            let bla_framing = if stage_a_rep.preserved_backbone {
                None
            } else {
                crate::solver::stage_b_backbone::build_bla_stimulus_framing_from_manifest(
                    &state.manifest,
                    inpc_seed_256,
                    active_frames,
                )
            };

            let series_constraints = if stage_a_rep.preserved_backbone
                || state.manifest.base.controls_schema.is_empty()
            {
                None
            } else {
                Some(
                    crate::solver::stage_b_backbone::contrastive_stems::collect_series_board_constraints(
                        &state.manifest,
                        &state.stmc_by_id,
                        &dry_lr,
                        &wet_lr,
                        active_frames,
                    ),
                )
            };

            if stage_a_rep.preserved_backbone {
                // White-box preservation path: preserve populated backbone & contract STAT.
                let stage_b = solve_stage_b_backbone_with_pass1(
                    &state.manifest,
                    &mut dnam_bin,
                    &dry_lr,
                    &wet_lr,
                    StageBBackboneSpec {
                        active_frames_hint: active_frames,
                        config: StageBSolveConfig {
                            gram_frame_stride: options.gram_frame_stride,
                            preserve_existing_backbone: true,
                            quality_mode: options.quality_mode,
                            backend_preference: options.backend_preference,
                            rep_profiles: options.rep_profiles,
                            finalize_pass5: true,
                        },
                        precomputed_pass1: pass1_res,
                        contrastive_stems,
                        star_regime_offsets,
                        repeatability_baseline: None,
                        bla_framing,
                        series_constraints,
                    },
                    &progress.subrange(120, 760),
                )?;
                stage_b_certified_pass5 = true;
                accum_solve_ms += stage_b.elapsed_ms;
                stat_out = Some((stage_b.stat_bytes, None));
                fallback_phase_lock = Some(stage_b.prefix_phase_lock_db);
                star_wet_opt = Some(wet_lr);
            } else {
                // Unified progressive t = 0 -> 1 -> 2 -> 3 Multi-Stem Matryoshka solver (`ADR-0030`).
                let mat = crate::solver::matryoshka_solve::solve_vault_path2_matryoshka(
                    &state.manifest,
                    &mut dnam_bin,
                    crate::solver::matryoshka_solve::Path2MatryoshkaSpec {
                        stmc_by_id: &state.stmc_by_id,
                        dry_lr: &dry_lr,
                        wet_lr: &wet_lr,
                        active_frames_hint: active_frames,
                        config: StageBSolveConfig {
                            gram_frame_stride: options.gram_frame_stride,
                            preserve_existing_backbone: false,
                            quality_mode: options.quality_mode,
                            backend_preference: options.backend_preference,
                            rep_profiles: options.rep_profiles,
                            finalize_pass5: true,
                        },
                        precomputed_pass1: pass1_res,
                        contrastive_stems,
                        star_regime_offsets,
                        bla_framing,
                        series_constraints,
                    },
                    &progress.subrange(120, 760),
                )?;
                stage_b_certified_pass5 = true;
                ran_unified_matryoshka = true;
                accum_solve_ms += mat.stage_b.elapsed_ms;
                stat_out = Some((mat.stage_b.stat_bytes, None));
                fallback_phase_lock = Some(mat.stage_b.prefix_phase_lock_db);
                star_wet_opt = Some(wet_lr);
                state.ctlc_by_id.clear();
                for (cid, raw_ctlc) in mat.ctlc_chunks_by_id {
                    state.ctlc_by_id.insert(cid, (raw_ctlc, None));
                }
            }
        } else {
            stat_out = None;
            state.ctlc_by_id.clear();
            if !options.stage_a.preserve_existing_backbone {
                dnam_bin = initialize_backbone_dnam_bin_if_needed(None)?;
            }
        }
    }

    // Stage C: Path-1 `< 2 ms` Zero-WAV CTLC Incremental Resume or Path-1 / Preserved-Backbone Solve
    emit_vault_phase(
        progress,
        TrainingPhase::StageCKnobs,
        if need_path2 { 780 } else { 250 },
        audit_clamp_count(&state.manifest),
        fallback_phase_lock.unwrap_or([f32::NAN; 4]),
    );
    let enabled_non_star: Vec<u32> = state
        .manifest
        .stems_registry
        .iter()
        .filter(|s| s.enabled && !s.is_reference_pivot)
        .map(|s| s.chunk_id)
        .collect();
    let can_zero_wav_ctlc_resume = !need_path2
        && !state.manifest.base.controls_schema.is_empty()
        && !state.ctlc_by_id.is_empty()
        && enabled_non_star
            .iter()
            .all(|cid| state.ctlc_by_id.contains_key(cid));

    if ran_unified_matryoshka {
        // Unified Path-2 Matryoshka pass already solved AFARS + Kronecker + SO(7) SpinQuant +
        // CTLC writeback across `Lite -> Full -> Pro -> Ultra`.
    } else if can_zero_wav_ctlc_resume {
        #[cfg(not(target_arch = "wasm32"))]
        let t_ctlc = std::time::Instant::now();
        let mut ctlc_inputs: Vec<(&[u8], bool, f64)> = Vec::new();
        for stem in &state.manifest.stems_registry {
            if let Some((raw, _)) = state.ctlc_by_id.get(&stem.chunk_id) {
                ctlc_inputs.push((raw.as_slice(), stem.enabled, 1.0));
            }
        }
        let (updated_dbin, resolved) =
            resolve_proj_ctlc_zero_wav(&ctlc_inputs, &dnam_bin, &AfarsAssemblyConfig::default())?;
        dnam_bin = updated_dbin;
        #[cfg(not(target_arch = "wasm32"))]
        {
            accum_solve_ms += t_ctlc.elapsed().as_secs_f32() * 1_000.0;
        }
        let _ = resolved;
    } else {
        let fast_stage_c = matches!(
            options.quality_mode,
            SolverQualityMode::ThresholdStop {
                max_polish_iters, ..
            } if max_polish_iters <= 1
        );
        let stage_c = crate::solver::stage_c_knobs::solve_stage_c_knobs_with_options(
            &state.manifest,
            &mut dnam_bin,
            &state.stmc_by_id,
            &dry_lr,
            crate::solver::stage_c_knobs::StageCKnobsOptions {
                active_frames_hint: active_frames,
                clear_dynamic_w_ctrl: need_path2 && options.clear_dynamic_w_ctrl,
                fast_mode: fast_stage_c,
                preserve_backbone_0ulp: !need_path2,
                rep_profiles: options.rep_profiles,
            },
        )?;
        accum_solve_ms += stage_c.elapsed_ms;
        if need_path2 {
            state.ctlc_by_id.clear();
        }
        for (cid, raw_ctlc) in stage_c.ctlc_chunks_by_id {
            state.ctlc_by_id.insert(cid, (raw_ctlc, None));
        }
    }

    // Stage D: 3-Phase Audit, LUFS Loudness Trims (on Path 2), and `[STAB-ZERO-DC]` Certification
    emit_vault_phase(
        progress,
        TrainingPhase::StageDAudit,
        if need_path2 { 900 } else { 750 },
        audit_clamp_count(&state.manifest),
        fallback_phase_lock.unwrap_or([f32::NAN; 4]),
    );
    let fast_threshold_stop = matches!(
        options.quality_mode,
        SolverQualityMode::ThresholdStop {
            max_polish_iters, ..
        } if max_polish_iters <= 1
    );
    let audit_opts = if stage_b_certified_pass5 {
        if fast_threshold_stop {
            StageDAuditOptions::PATH2_POST_STAGE_B_FAST_STOP
        } else {
            StageDAuditOptions::PATH2_POST_STAGE_B_CERTIFIED
        }
    } else if need_path2 {
        StageDAuditOptions::PATH2_FULL
    } else {
        StageDAuditOptions::PATH1_HEAD_ONLY
    };
    let active_end = active_frames.min(dry_lr.len());
    let eval_end = star_wet_opt
        .as_deref()
        .map_or(active_end, |w| active_end.min(w.len()));
    let mut live_ctlc_refs: Vec<&dnam_train::AfarsCtlcCapsuleWire> = Vec::new();
    for stem in &state.manifest.stems_registry {
        if stem.enabled
            && let Some((raw, _)) = state.ctlc_by_id.get(&stem.chunk_id)
            && let Ok(caps) = verify_proj_ctlc_slice(raw)
        {
            live_ctlc_refs.extend(caps.iter());
        }
    }
    let _stage_d = finalize_stage_d_and_audit_with_ctlc(
        &mut state.manifest,
        &mut dnam_bin,
        StageDFinalizeInputs {
            dry_lr: &dry_lr[..eval_end],
            star_wet_lr: star_wet_opt.as_deref().map(|w| &w[..eval_end]),
            fallback_phase_lock,
            prior_solve_ms: accum_solve_ms,
            audit_opts,
            ctlc_capsules: &live_ctlc_refs,
        },
    )?;
    if !can_zero_wav_ctlc_resume
        && !state.ctlc_by_id.is_empty()
        && let Ok(final_model) = dnam_train::decode_dnam_bin_to_v5_model(&dnam_bin)
    {
        let final_digest = dnam_train::compute_board_digest(&final_model, Tier::Ultra);
        for (raw_ctlc, cached_dig) in state.ctlc_by_id.values_mut() {
            if let Ok(caps) =
                <[dnam_train::AfarsCtlcCapsuleWire] as zerocopy::FromBytes>::mut_from_bytes(
                    raw_ctlc.as_mut_slice(),
                )
            {
                let mut changed = false;
                for cap in caps {
                    if cap.board_digest != final_digest {
                        cap.board_digest = final_digest;
                        changed = true;
                    }
                }
                if changed {
                    *cached_dig = None;
                }
            }
        }
    }

    let mut chunks = Vec::new();
    if let Some((calb, calb_dig)) = state.calb {
        chunks.push(VaultChunkInput {
            kind: ProjChunkKind::Calb,
            chunk_id: 0,
            payload: calb,
            cached_digest: calb_dig,
        });
    }
    for (&cid, (spcm, spcm_dig)) in &state.spcm_by_id {
        chunks.push(VaultChunkInput {
            kind: ProjChunkKind::Spcm,
            chunk_id: cid,
            payload: spcm.clone(),
            cached_digest: *spcm_dig,
        });
    }
    if !state.stmc_by_id.is_empty() {
        chunks.push(VaultChunkInput {
            kind: ProjChunkKind::Inpc,
            chunk_id: 0,
            payload: inpc_bytes,
            cached_digest: inpc_digest,
        });
        for stem in &state.manifest.stems_registry {
            if let Some(stmc) = state.stmc_by_id.get(&stem.chunk_id) {
                chunks.push(VaultChunkInput {
                    kind: ProjChunkKind::Stmc,
                    chunk_id: stem.chunk_id,
                    payload: stmc.clone(),
                    cached_digest: state.stmc_digests.get(&stem.chunk_id).copied(),
                });
            }
        }
    }
    if let Some((stat, stat_dig)) = stat_out {
        chunks.push(VaultChunkInput {
            kind: ProjChunkKind::Stat,
            chunk_id: 0,
            payload: stat,
            cached_digest: stat_dig,
        });
    }
    for stem in &state.manifest.stems_registry {
        if let Some((ctlc, ctlc_dig)) = state.ctlc_by_id.get(&stem.chunk_id) {
            chunks.push(VaultChunkInput {
                kind: ProjChunkKind::Ctlc,
                chunk_id: stem.chunk_id,
                payload: ctlc.clone(),
                cached_digest: *ctlc_dig,
            });
        }
    }

    let keep_compacted =
        state.compacted && state.spcm_by_id.is_empty() && !state.stmc_by_id.is_empty();
    let built = build_dnam_proj_container_from_vault_dbin(
        &mut state.manifest,
        chunks,
        &dnam_bin,
        keep_compacted,
    )?;
    let final_phase_lock = state
        .manifest
        .solver_telemetry
        .as_ref()
        .map_or(fallback_phase_lock.unwrap_or([f32::NAN; 4]), |s| {
            s.tier_phase_lock_db
        });
    emit_vault_phase(
        progress,
        TrainingPhase::Completed,
        1_000,
        audit_clamp_count(&state.manifest),
        final_phase_lock,
    );
    Ok(built)
}
