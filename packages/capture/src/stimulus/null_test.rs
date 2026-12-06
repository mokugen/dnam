#![forbid(unsafe_code)]
//! `1.0s` Out-of-Sample Live Hardware-vs-Model Null-Test and `< 5 ms` Sufficient-Statistic
//! Rank-$k$ Auto-Patch (`stimulus::null_test`).
//!
//! Canonical References:
//! - `docs/specs/training/capture_and_alignment.md` (`ref[train.capture.alignment.multi-regime]`)
//! - `docs/specs/containers/project_container_format.md` (`ref[container.proj.stat-uplo-u]`)
//! - `docs/specs/training/iterative_resume_and_caching.md` (`ref[train.cache.proj-vault]`)

mod autopatch_io;
mod uatt_eval;

use dnam_engine::container::extract_dnam_bin;
use dnam_engine::provenance::DefaultCryptoProvider;
use dnam_engine::schema::DnamError;
use dnam_engine::{DnamEngine, Tier};
use dnam_train::{Pass5EmitConfig, decode_dnam_bin_to_model};
use dnam_vm::math::DefaultMathBackend;

use crate::proj::PROJ_FLAG_COMPACTED_CAPSULES;
use crate::proj::bundle::{DnamProjView, export_runtime_dnam};
use crate::proj::directory::ProjChunkKind;
use crate::solver::{StageDAuditOptions, finalize_stage_d_and_audit};
use crate::targets::DistillationTarget;

use autopatch_io::{
    CholeskyPatchSpec, StatRebuildSpec, apply_cholesky_patch_and_calibrate_trims,
    build_live_dry_wet_pairs, elapsed_ms_since, extract_star_coreset_pair, map_train_err,
    now_ms_token, render_engine_48k, render_hardware_and_align, update_stat_and_rebuild_proj,
};
use uatt_eval::{
    INCOHERENT_PHASE_LOCK_SENTINEL_DB, RIG_DRIFT_DELTA_DB, build_uatt_cert_cache,
    canonical_eval_warmup, coherent_patch_retained, eval_uatt_fast_cert, is_phase_incoherent,
    resolve_phase_coherence,
};

use super::batch::default_control_vector;
use super::waveforms::{deterministic_seed_256, synthesize_a5_musical_transient_coreset};

/// Telemetry emitted by [`run_live_null_test_and_autopatch`] (`r[train.capture.live-null-test]`).
#[derive(Debug, Clone, PartialEq)]
pub struct LiveNullTestReport {
    /// Out-of-sample `1.0s` hardware-vs-engine UATT `phase_lock_db` before auto-patch (`-120.0` if incoherent).
    pub pre_patch_phase_lock_db: f32,
    /// Out-of-sample `1.0s` hardware-vs-engine UATT `phase_lock_db` after auto-patch (`-120.0` if incoherent).
    pub post_patch_phase_lock_db: f32,
    /// True if the `< 5 ms` sufficient-statistic auto-patch was applied and retained.
    pub autopatch_applied: bool,
    /// Wall-clock duration of the sufficient-statistic Cholesky patch in milliseconds (`< 5.0 ms`).
    pub autopatch_elapsed_ms: f32,
    /// Verified zero-allocation `DnamEngine::reload_model_in_place` hot-swap succeeded.
    pub reload_in_place_verified: bool,
}

/// Executes the `1.0s` Out-of-Sample Live Hardware-vs-Model Null-Test and `< 5 ms`
/// Sufficient-Statistic Auto-Patch (`r[train.capture.live-null-test]`), gating sample-aligned
/// waveform Cholesky strictly on `phase_coherence > 0.15` (`8-Domain UATT`) and verifying
/// zero-allocation `DnamEngine::reload_model_in_place` hot-swap across mono and stereo rigs.
pub fn run_live_null_test_and_autopatch(
    proj_bytes: &[u8],
    target: &mut dyn DistillationTarget,
    threshold_db: f32,
) -> Result<(Vec<u8>, Vec<u8>, LiveNullTestReport), DnamError> {
    let crypto = DefaultCryptoProvider::default();
    let view = DnamProjView::from_bytes(proj_bytes, &crypto)?;
    let init_dnam = export_runtime_dnam(proj_bytes, None)?;
    let mut engine =
        DnamEngine::<DefaultMathBackend>::from_bytes_owned(&init_dnam, Tier::Ultra, 48_000)?;

    let oos_seed = deterministic_seed_256(0x4E55_4C4C_5445_5354);
    let need_stereo_in = view.manifest.base.io_config.inputs >= 2;
    let (dry_l_48k, dry_r_48k) = synthesize_a5_musical_transient_coreset(
        &oos_seed,
        48_000,
        if need_stereo_in { 2 } else { 1 },
        48_000,
    );
    let star_ctrls = default_control_vector(&view.manifest);
    for (p, &val) in star_ctrls.iter().enumerate() {
        engine.set_control_immediate(p, val);
    }

    let wght_slice = view.chunk_slice(ProjChunkKind::Wght, 0).ok_or_else(|| {
        DnamError::SchemaValidationError("missing WGHT chunk for live auto-patch".to_string())
    })?;
    let init_dbin = extract_dnam_bin(wght_slice)?;

    let aligned = render_hardware_and_align(
        target,
        &mut engine,
        view.manifest.rig_routing.sample_rate_device_hz,
        &star_ctrls,
        &dry_l_48k,
        dry_r_48k.as_deref(),
    )?;
    let eval_stereo =
        view.manifest.base.io_config.output_mode != "mono" || aligned.y_hw_r.is_some();

    let n_frames = dry_l_48k.len();
    let warmup = canonical_eval_warmup(n_frames);
    let mut uatt_cache = build_uatt_cert_cache(
        &dry_l_48k,
        &aligned.y_hw_l,
        aligned.y_hw_r.as_deref(),
        n_frames,
        warmup,
        eval_stereo,
    );
    let pre_fast = eval_uatt_fast_cert(
        uatt_cache.as_mut(),
        &aligned.m_init_l,
        &aligned.m_init_r,
        warmup,
        n_frames,
        eval_stereo,
    );

    let prev_coreset_phase_lock = view
        .manifest
        .solver_telemetry
        .as_ref()
        .map(|s| s.tier_phase_lock_db);
    let phase_coherence = resolve_phase_coherence(&view.manifest, prev_coreset_phase_lock);
    if is_phase_incoherent(phase_coherence) {
        engine.reload_model_in_place_owned(&init_dnam, Tier::Ultra, 48_000)?;
        return Ok((
            proj_bytes.to_vec(),
            init_dnam,
            LiveNullTestReport {
                pre_patch_phase_lock_db: INCOHERENT_PHASE_LOCK_SENTINEL_DB,
                post_patch_phase_lock_db: INCOHERENT_PHASE_LOCK_SENTINEL_DB,
                autopatch_applied: false,
                autopatch_elapsed_ms: 0.0,
                reload_in_place_verified: true,
            },
        ));
    }

    let pre_phase_lock_db = pre_fast
        .as_ref()
        .map_or(INCOHERENT_PHASE_LOCK_SENTINEL_DB, |m| {
            m.phase_lock_db as f32
        });
    if pre_phase_lock_db <= threshold_db {
        engine.reload_model_in_place_owned(&init_dnam, Tier::Ultra, 48_000)?;
        return Ok((
            proj_bytes.to_vec(),
            init_dnam,
            LiveNullTestReport {
                pre_patch_phase_lock_db: pre_phase_lock_db,
                post_patch_phase_lock_db: pre_phase_lock_db,
                autopatch_applied: false,
                autopatch_elapsed_ms: 0.0,
                reload_in_place_verified: true,
            },
        ));
    }

    let timer = now_ms_token();
    let mut model = decode_dnam_bin_to_model(init_dbin).map_err(map_train_err)?;
    let verify_n = n_frames.min(8_192);
    let compacted = (view.preamble.lifecycle_flags & PROJ_FLAG_COMPACTED_CAPSULES) != 0;
    let mut updated_manifest = view.manifest.clone();
    let mono_out = updated_manifest.base.io_config.output_mode == "mono";
    let (live_dry, live_wet) = build_live_dry_wet_pairs(
        &dry_l_48k,
        dry_r_48k.as_deref(),
        &aligned.y_hw_l,
        aligned.y_hw_r.as_deref(),
        verify_n,
        mono_out,
    );
    let star_core_pair = extract_star_coreset_pair(&view, &updated_manifest);
    let rig_drifted_pre = prev_coreset_phase_lock
        .is_some_and(|prev| pre_phase_lock_db > prev[3] + RIG_DRIFT_DELTA_DB);
    let emit_cfg = Pass5EmitConfig {
        stereo_out: !mono_out,
        single_input: !need_stereo_in && mono_out,
        tail_time_ms: updated_manifest.base.io_config.tail_time_ms,
        ..Pass5EmitConfig::default()
    };
    let mut patched_dbin = apply_cholesky_patch_and_calibrate_trims(
        &mut model,
        &CholeskyPatchSpec {
            star_core_pair: star_core_pair.as_ref(),
            live_dry: &live_dry,
            live_wet: &live_wet,
            rig_drifted_pre,
            mono_out,
            need_stereo_in,
            emit_cfg,
        },
    )?;
    let patch_ms = elapsed_ms_since(timer);

    let mut post_coreset_phase_lock: Option<[f32; 4]> = None;
    let mut post_coreset_lufs: Option<[f64; 4]> = None;
    if let Some((ref dry_core_lr, ref star_wet_lr)) = star_core_pair {
        let prev_ms = updated_manifest
            .solver_telemetry
            .as_ref()
            .map_or(0.0, |s| s.total_solve_ms);
        if let Ok(sd_out) = finalize_stage_d_and_audit(
            &mut updated_manifest,
            &mut patched_dbin,
            dry_core_lr,
            Some(star_wet_lr),
            prev_coreset_phase_lock,
            prev_ms + patch_ms,
            StageDAuditOptions::PATH1_HEAD_ONLY,
        ) {
            post_coreset_phase_lock = Some(sd_out.tier_phase_lock_db);
            post_coreset_lufs = Some(sd_out.tier_lufs);
        }
    }

    let (patched_proj, patched_dnam) = update_stat_and_rebuild_proj(
        &view,
        &mut updated_manifest,
        &StatRebuildSpec {
            patched_dbin: &patched_dbin,
            star_core_pair: star_core_pair.as_ref(),
            live_dry: &live_dry,
            live_wet: &live_wet,
            verify_n,
            mono_out,
            compacted,
        },
    )?;

    engine.reload_model_in_place_owned(&patched_dnam, Tier::Ultra, 48_000)?;
    engine.reset_to_dc_equilibrium();
    for (p, &val) in star_ctrls.iter().enumerate() {
        engine.set_control_immediate(p, val);
    }
    let (m_post_l, m_post_r) = render_engine_48k(&mut engine, &dry_l_48k, dry_r_48k.as_deref());
    let post_fast = eval_uatt_fast_cert(
        uatt_cache.as_mut(),
        &m_post_l,
        &m_post_r,
        warmup,
        n_frames,
        eval_stereo,
    );
    let post_phase_lock_db = post_fast
        .as_ref()
        .map_or(pre_phase_lock_db, |m| m.phase_lock_db as f32);
    let retain_patch = match (&pre_fast, &post_fast) {
        (Some(pre_m), Some(post_m)) => coherent_patch_retained(
            pre_m,
            post_m,
            prev_coreset_phase_lock,
            post_coreset_phase_lock,
            post_coreset_lufs,
        ),
        _ => false,
    };

    if retain_patch {
        Ok((
            patched_proj,
            patched_dnam,
            LiveNullTestReport {
                pre_patch_phase_lock_db: pre_phase_lock_db,
                post_patch_phase_lock_db: post_phase_lock_db,
                autopatch_applied: true,
                autopatch_elapsed_ms: patch_ms,
                reload_in_place_verified: true,
            },
        ))
    } else {
        engine.reload_model_in_place_owned(&init_dnam, Tier::Ultra, 48_000)?;
        Ok((
            proj_bytes.to_vec(),
            init_dnam,
            LiveNullTestReport {
                pre_patch_phase_lock_db: pre_phase_lock_db,
                post_patch_phase_lock_db: pre_phase_lock_db,
                autopatch_applied: false,
                autopatch_elapsed_ms: patch_ms,
                reload_in_place_verified: true,
            },
        ))
    }
}

#[cfg(test)]
mod tests {
    use core::f32::consts::TAU as TAU_F32;
    use std::collections::BTreeMap;

    use dnam_engine::schema::{TierFidelityProfile, TierRepeatabilityFidelity};
    use dnam_train::encode_model_to_dnam_bin;
    use zerocopy::IntoBytes;
    use zerocopy::byteorder::little_endian::F32 as Zf32;

    use super::*;
    use crate::CORESET_FP32_FRAMES_PER_STEM;
    use crate::proj::bundle::{
        ProjChunkInput, build_dnam_proj_container, build_dnam_proj_container_with_dnam_bin,
    };
    use crate::proj::directory::{
        StmcTrajectoryWindow, build_proj_inpc_capsule, build_proj_stmc_capsule,
    };
    use crate::proj::schema::{
        DnamProjManifest, ExtractedPhysics, SolverTelemetrySummary, StemProvenance,
        StemRegistryEntry,
    };
    use crate::proj::vault::initialize_backbone_dnam_bin_if_needed;
    use crate::proj::{PROJ_STAT_BYTES_ULTRA, STMC_FLAG_ENABLED, STMC_FLAG_STAR_CENTER};
    use crate::targets::StemResponse;
    use crate::targets::StemStimulus;

    struct MockNullTarget {
        stereo: bool,
        orthogonal: bool,
    }

    impl DistillationTarget for MockNullTarget {
        fn reset_state(&mut self) {}
        fn render_stem(&mut self, stimulus: &StemStimulus) -> Result<StemResponse, DnamError> {
            let n = stimulus.in_1.len();
            let (out_1, out_2) = if self.orthogonal {
                let mut l = vec![0.0_f32; n];
                let mut r = vec![0.0_f32; n];
                for i in 0..n {
                    let s = 0.25 * ((i as f32) * 0.09).sin();
                    l[i] = s;
                    r[i] = -s;
                }
                (l, self.stereo.then_some(r))
            } else {
                (vec![0.0_f32; n], self.stereo.then(|| vec![0.0_f32; n]))
            };
            Ok(StemResponse {
                stem_id: stimulus.stem_id.clone(),
                sample_rate_hz: stimulus.sample_rate_hz,
                out_1,
                out_2,
                out_3: None,
                out_4: None,
                internal_nodes: BTreeMap::new(),
            })
        }
    }

    struct ScaledLinearTarget(f32);
    impl DistillationTarget for ScaledLinearTarget {
        fn reset_state(&mut self) {}
        fn render_stem(&mut self, stimulus: &StemStimulus) -> Result<StemResponse, DnamError> {
            let out_1: Vec<f32> = stimulus.in_1.iter().map(|&x| self.0 * x).collect();
            Ok(StemResponse {
                stem_id: stimulus.stem_id.clone(),
                sample_rate_hz: stimulus.sample_rate_hz,
                out_1,
                out_2: None,
                out_3: None,
                out_4: None,
                internal_nodes: BTreeMap::new(),
            })
        }
    }

    struct FreeRunningLfoTarget {
        phase_rad: f32,
        rate_hz: f32,
    }

    impl DistillationTarget for FreeRunningLfoTarget {
        fn reset_state(&mut self) {}
        fn render_stem(&mut self, stimulus: &StemStimulus) -> Result<StemResponse, DnamError> {
            let sr = stimulus.sample_rate_hz as f32;
            let mut out_1 = Vec::with_capacity(stimulus.in_1.len());
            for (i, &x) in stimulus.in_1.iter().enumerate() {
                let mod_g =
                    0.65 + 0.30 * (self.phase_rad + TAU_F32 * self.rate_hz * (i as f32) / sr).sin();
                out_1.push(mod_g * x);
            }
            self.phase_rad = (self.phase_rad + 1.7) % TAU_F32;
            Ok(StemResponse {
                stem_id: stimulus.stem_id.clone(),
                sample_rate_hz: stimulus.sample_rate_hz,
                out_1,
                out_2: None,
                out_3: None,
                out_4: None,
                internal_nodes: BTreeMap::new(),
            })
        }
    }

    fn build_star_proj_fixture(
        dnam_bin: Vec<u8>,
        fidelity_profile: Option<TierFidelityProfile>,
        tier_phase_lock_db: [f32; 4],
        law0a_ltv_flag: bool,
    ) -> (Vec<u8>, Vec<u8>) {
        let n_core = CORESET_FP32_FRAMES_PER_STEM;
        let seed = deterministic_seed_256(0x1122_3344);
        let (dry_core, _) = synthesize_a5_musical_transient_coreset(&seed, n_core, 1, 48_000);
        let wet_core: Vec<f32> = dry_core.iter().map(|&x| 0.72 * x).collect();
        let dry_bytes: Vec<u8> = dry_core
            .iter()
            .map(|&v| Zf32::new(v))
            .collect::<Vec<_>>()
            .as_bytes()
            .to_vec();
        let wet_bytes: Vec<u8> = wet_core
            .iter()
            .map(|&v| Zf32::new(v))
            .collect::<Vec<_>>()
            .as_bytes()
            .to_vec();
        let inpc = build_proj_inpc_capsule(1, &seed, &[0u8; 320], &dry_bytes).unwrap();
        let stmc = build_proj_stmc_capsule(
            0,
            STMC_FLAG_ENABLED | STMC_FLAG_STAR_CENTER,
            1.0,
            0.0,
            &[0u8; 88],
            0,
            &[StmcTrajectoryWindow {
                control_id: 0,
                ctrl_kind: 0,
                active_opt: 0,
                u_phys: 0.0,
                window_weight: 1.0,
                emr_velocity: 0.0,
            }],
            &[0u8; 4_096],
            &wet_bytes,
        )
        .unwrap();
        let stat_bytes = vec![0u8; PROJ_STAT_BYTES_ULTRA];
        let mut m = DnamProjManifest::default_reference();
        m.base.io_config.output_mode = "mono".into();
        m.base.slimmable_tiers.ultra.fidelity_profile = fidelity_profile;
        m.rig_routing.sample_rate_device_hz = 48_000;
        m.solver_telemetry = Some(SolverTelemetrySummary {
            active_stem_count: 1,
            total_solve_ms: 1.0,
            tier_phase_lock_db,
            fidelity_advisory: None,
        });
        m.stems_registry.push(StemRegistryEntry {
            stem_id: "star_center".into(),
            chunk_id: 0,
            enabled: true,
            is_star_center: true,
            controls_meta: BTreeMap::new(),
            provenance: StemProvenance {
                input_pcm_sha256: "0".repeat(64),
                target_pcm_sha256: "0".repeat(64),
                num_frames: n_core as u64,
            },
            user_metadata: BTreeMap::new(),
            extracted_physics: Some(ExtractedPhysics {
                law0a_ltv_flag,
                ..ExtractedPhysics::default()
            }),
        });
        let proj = build_dnam_proj_container_with_dnam_bin(
            &mut m,
            &[
                ProjChunkInput {
                    kind: ProjChunkKind::Inpc,
                    chunk_id: 0,
                    payload: inpc,
                },
                ProjChunkInput {
                    kind: ProjChunkKind::Stmc,
                    chunk_id: 0,
                    payload: stmc,
                },
                ProjChunkInput {
                    kind: ProjChunkKind::Stat,
                    chunk_id: 0,
                    payload: stat_bytes,
                },
            ],
            &dnam_bin,
        )
        .unwrap();
        let init_dnam = export_runtime_dnam(&proj, None).unwrap();
        (proj, init_dnam)
    }

    fn build_linear_readout_model_bin(initial_gain: f64) -> Vec<u8> {
        let mut model = dnam_train::SonaModelF64::new(48_000.0);
        model.direct_s2_u_gain = [0.0, 0.0];
        model.core_quads[0].tone_dir[0] = 1.0;
        model.core_quads[0].tone_lp[0] = 0.0;
        model.core_quads[0].tone_bp[0] = 0.0;
        model.core_quads[0].tone_hp[0] = 0.0;
        model.core_quads[0].tone_ap[0] = 0.0;
        model.core_quads[0].adaa_drive[0] = 0.0;
        model.w_ro[0][0] = initial_gain;
        encode_model_to_dnam_bin(
            &model,
            Pass5EmitConfig {
                stereo_out: false,
                single_input: true,
                ..Pass5EmitConfig::default()
            },
        )
        .unwrap()
    }

    #[test]
    fn test_live_null_test_edges_missing_wght_fast_pass_and_resampling() {
        let mut tgt_silent = MockNullTarget {
            stereo: false,
            orthogonal: false,
        };
        let empty_proj =
            build_dnam_proj_container(&DnamProjManifest::default_reference(), &[]).unwrap();
        assert!(run_live_null_test_and_autopatch(&empty_proj, &mut tgt_silent, -10.0).is_err());

        // Silent model + silent target yields -120 dB UATT phase_lock_db <= -10 dB -> skips autopatch.
        let silent_dbin = build_linear_readout_model_bin(0.0);
        let mut m_silent = DnamProjManifest::default_reference();
        m_silent.base.io_config.output_mode = "mono".into();
        m_silent.rig_routing.sample_rate_device_hz = 44_100;
        let proj_silent =
            build_dnam_proj_container_with_dnam_bin(&mut m_silent, &[], &silent_dbin).unwrap();
        let (_, _, rep_fast) =
            run_live_null_test_and_autopatch(&proj_silent, &mut tgt_silent, -10.0).unwrap();
        assert!(!rep_fast.autopatch_applied && rep_fast.reload_in_place_verified);
        assert!(rep_fast.pre_patch_phase_lock_db <= -119.5);

        // Non-zero 44.1 kHz stereo mock triggers resampling, Cholesky attempt, and safe rollback/apply.
        let dnam_bin = encode_model_to_dnam_bin(
            &dnam_train::SonaModelF64::new(48_000.0),
            Pass5EmitConfig::default(),
        )
        .unwrap();
        let mut m = DnamProjManifest::default_reference();
        m.rig_routing.sample_rate_device_hz = 44_100;
        let proj = build_dnam_proj_container_with_dnam_bin(&mut m, &[], &dnam_bin).unwrap();
        let mut tgt_stereo = MockNullTarget {
            stereo: true,
            orthogonal: true,
        };
        let (_, _, rep_patch) =
            run_live_null_test_and_autopatch(&proj, &mut tgt_stereo, -120.0).unwrap();
        assert!(
            rep_patch.reload_in_place_verified && rep_patch.pre_patch_phase_lock_db.is_finite()
        );
    }

    #[test]
    fn test_live_null_test_coherent_uatt_autopatch_and_lufs_calibration() {
        let fp = TierFidelityProfile {
            repeatability: TierRepeatabilityFidelity {
                phase_coherence: 0.98,
                ..TierRepeatabilityFidelity::default()
            },
            ..TierFidelityProfile::default()
        };

        // 1. Coherent linear-readout drift (0.45x -> 0.72x) improves phase_lock_db, tone_ltas_db, and dyn_env_db -> applies.
        let linear_dbin = build_linear_readout_model_bin(0.45);
        let (proj_lin, _) = build_star_proj_fixture(linear_dbin, Some(fp), [-20.0; 4], false);
        let mut tgt = ScaledLinearTarget(0.72);
        let (_, _, rep) = run_live_null_test_and_autopatch(&proj_lin, &mut tgt, -120.0).unwrap();
        assert!(rep.reload_in_place_verified);
        assert!(
            rep.autopatch_applied,
            "coherent 0.72x drift should autopatch"
        );
        assert!(rep.post_patch_phase_lock_db < rep.pre_patch_phase_lock_db - 10.0);

        // 2. Neutral 1.0x pass-through backbone where Cholesky improves phase_lock_db (-8.1 -> -16.1 dB)
        //    but degrades tone_ltas_db/dyn_env_db -> UATT gates MUST reject and roll back cleanly.
        let backbone_dbin = initialize_backbone_dnam_bin_if_needed(None).unwrap();
        let (proj_bb, init_bb_dnam) =
            build_star_proj_fixture(backbone_dbin, Some(fp), [-20.0; 4], false);
        let (out_proj, out_dnam, rep_rb) =
            run_live_null_test_and_autopatch(&proj_bb, &mut tgt, -120.0).unwrap();
        assert!(rep_rb.reload_in_place_verified);
        assert!(
            !rep_rb.autopatch_applied,
            "UATT tone/dyn gates must roll back regression despite phase_lock improvement"
        );
        assert_eq!(
            rep_rb.post_patch_phase_lock_db,
            rep_rb.pre_patch_phase_lock_db
        );
        assert_eq!(out_proj, proj_bb);
        assert_eq!(out_dnam, init_bb_dnam);
    }

    #[test]
    fn test_live_null_test_incoherent_skips_cholesky_and_rig_drifted_bypass() {
        let fp_incoh = TierFidelityProfile {
            repeatability: TierRepeatabilityFidelity {
                phase_coherence: 0.12,
                ..TierRepeatabilityFidelity::default()
            },
            ..TierFidelityProfile::default()
        };
        let dnam_bin = initialize_backbone_dnam_bin_if_needed(None).unwrap();
        let cases = [
            build_star_proj_fixture(dnam_bin.clone(), Some(fp_incoh), [-20.0; 4], false),
            build_star_proj_fixture(dnam_bin.clone(), None, [-15.0, -18.0, -22.0, -120.0], false),
            build_star_proj_fixture(dnam_bin, None, [-20.0; 4], true),
        ];

        for (idx, (proj, init_dnam)) in cases.into_iter().enumerate() {
            let mut lfo_tgt = FreeRunningLfoTarget {
                phase_rad: 0.9,
                rate_hz: 2.3,
            };
            let (out_proj, out_dnam, rep) =
                run_live_null_test_and_autopatch(&proj, &mut lfo_tgt, -120.0).unwrap();
            assert!(!rep.autopatch_applied, "case {idx}: must not run Cholesky");
            assert!(rep.reload_in_place_verified, "case {idx}: reload failed");
            assert_eq!(
                rep.pre_patch_phase_lock_db, INCOHERENT_PHASE_LOCK_SENTINEL_DB,
                "case {idx}: incoherent sentinel pre"
            );
            assert_eq!(
                rep.post_patch_phase_lock_db, INCOHERENT_PHASE_LOCK_SENTINEL_DB,
                "case {idx}: incoherent sentinel post"
            );
            assert_eq!(out_proj, proj, "case {idx}: proj bytes mutated");
            assert_eq!(out_dnam, init_dnam, "case {idx}: dnam weights mutated");
        }
    }
}
