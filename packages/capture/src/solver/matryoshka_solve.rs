#![forbid(unsafe_code)]
//! Unified Vault Path-2 Progressive Multi-Stem Matryoshka Circuit-Board Orchestrator
//! (`t = 0 (Lite) -> 1 (Full) -> 2 (Pro) -> 3 (Ultra)`), replacing split-brain Stage B + Stage C
//! double-work on Path 2 (`ADR-0030`, `REQ-1.6`, `REQ-5.3`, `REQ-5.5`, `REQ-5.6`).

use std::collections::BTreeMap;

use dnam_engine::schema::DnamError;
use dnam_train::{
    AfarsControlMeta, AfarsHomotopyConfig, BlaStimulusFraming, KroneckerZHeadPolishConfig,
    MatryoshkaSolverConfig, SeriesBoardConstraints, SpinQuantGaugeConfig, StereoTrainingPairs,
    compute_board_digest, decode_dnam_bin_to_v5_model, run_unified_matryoshka_circuit_board_solver,
    uplo_u_packed_len,
};
use dnam_vm::Tier;

use crate::proj::PROJ_STAT_BYTES_ULTRA;
use crate::proj::bundle::compile_tsyn_entries_from_schema;
use crate::proj::schema::DnamProjManifest;
use crate::proj::verify_dnam_bin_zero_dc;
use crate::solver::progress::telemetry::VisualProbeAnchor;
use crate::solver::progress::{
    TrainerProgressHandle, TrainerProgressSnapshot, TrainingPhase, TrainingStatus,
};
use crate::solver::stage_a_probe::{StageAPhysicsSeed, encode_v5_with_preserved_controls};
use crate::solver::stage_b_backbone::contrastive_stems::{
    ContrastiveStemAudio, MultiRhsSelectionInput, select_diverse_multi_rhs_stems,
};
use crate::solver::stage_b_backbone::{
    StageBHandoffAudio, StageBOutputs, StageBSolveConfig, V5_TRAIN_PDC_2X, build_stereo_buffers,
    calibrate_inter_tier_lufs_trims_mode_matched, elapsed_ms_since, emit_stage_b_milestone,
    eval_all_four_tier_phase_lock_db_at_rate, map_stage_err, now_ms_token,
    payload_to_ultra_stat_triple, populate_stage_b_seed_and_wh_handoff,
    resolve_mean_phase_coherence, select_booster_config, select_broadband_fit_window_start,
    shift_v5_target_by_pdc, validate_ultra_dnam_bin,
};
use crate::solver::stage_c_knobs::{
    apply_extracted_lfo_physics_to_control_bus, decode_enabled_afars_stems,
    extract_coreset_regime_offsets, serialize_ctlc_capsules_by_chunk_id,
};
use crate::solver::{SolverQualityMode, canonical_eval_warmup, resolve_eval_active_len};

/// Inputs bundled for [`solve_vault_path2_matryoshka`].
pub(crate) struct Path2MatryoshkaSpec<'a> {
    pub(crate) stmc_by_id: &'a BTreeMap<u32, Vec<u8>>,
    pub(crate) dry_lr: &'a [[f32; 2]],
    pub(crate) wet_lr: &'a [[f32; 2]],
    pub(crate) active_frames_hint: usize,
    pub(crate) config: StageBSolveConfig,
    pub(crate) precomputed_pass1: Option<StageAPhysicsSeed>,
    pub(crate) contrastive_stems: Vec<ContrastiveStemAudio>,
    pub(crate) star_regime_offsets: Option<(usize, usize)>,
    pub(crate) bla_framing: Option<BlaStimulusFraming>,
    pub(crate) series_constraints: Option<SeriesBoardConstraints>,
}

/// Complete Vault Path-2 output combining `STAT` (`uplo='U'`), per-tier `PhaseLock_dB`, and
/// de-blurred `7,104 B` `"CTLC"` capsules emitted directly from the locked `Ultra` board.
pub(crate) struct Path2MatryoshkaOutput {
    pub(crate) stage_b: StageBOutputs,
    pub(crate) ctlc_chunks_by_id: BTreeMap<u32, Vec<u8>>,
}

/// Executes the unified `t = 0 -> 1 -> 2 -> 3` Multi-Stem Matryoshka Circuit-Board solver for
/// Vault Path 2 (`P = 0` and `P >= 1`), emitting `STAT` (`uplo='U'`) and `7,104 B` `"CTLC"`
/// capsules directly from the final locked `Ultra` board.
pub(crate) fn solve_vault_path2_matryoshka(
    manifest: &DnamProjManifest,
    dnam_bin: &mut Vec<u8>,
    spec: Path2MatryoshkaSpec<'_>,
    progress: &TrainerProgressHandle,
) -> Result<Path2MatryoshkaOutput, DnamError> {
    validate_ultra_dnam_bin(dnam_bin)?;
    let timer = now_ms_token();
    let mono_out = manifest.base.io_config.output_mode == "mono";
    let dual_in = manifest.base.io_config.inputs >= 2;
    let avail = spec.dry_lr.len().min(spec.wet_lr.len());
    let active_samples = if spec.active_frames_hint == 0 {
        avail
    } else {
        spec.active_frames_hint.min(avail)
    };
    let eval_len =
        resolve_eval_active_len(manifest, spec.dry_lr, Some(spec.wet_lr), active_samples);
    let runner = spec.config.backend_preference.resolve_runner()?;
    let sr_hz = f64::from(manifest.base.sample_rate_train_hz.max(8_000));
    let zero_polish_stop = matches!(
        spec.config.quality_mode,
        SolverQualityMode::ThresholdStop {
            max_polish_iters: 0,
            ..
        }
    );
    let fast_mode = matches!(
        spec.config.quality_mode,
        SolverQualityMode::ThresholdStop {
            max_polish_iters, ..
        } if max_polish_iters <= 1
    );

    let fit_samples = if zero_polish_stop {
        active_samples.min(3_072)
    } else if fast_mode {
        active_samples.min(12_288)
    } else if let Some((_, r2_end)) = spec.star_regime_offsets
        && r2_end >= 48_000
    {
        active_samples.min(r2_end.saturating_add(48_000).min(120_000))
    } else {
        active_samples.min(96_000)
    };

    let decoded_opt = if !manifest.base.controls_schema.is_empty() {
        Some(decode_enabled_afars_stems(
            manifest,
            spec.stmc_by_id,
            spec.dry_lr,
            spec.active_frames_hint,
            fast_mode,
        )?)
    } else {
        None
    };
    let has_non_star = decoded_opt
        .as_ref()
        .is_some_and(|d| d.min_fit_len >= 128 && d.has_non_star());

    let fit_start =
        if spec.contrastive_stems.is_empty() && !has_non_star && active_samples > fit_samples {
            select_broadband_fit_window_start(spec.dry_lr, active_samples, fit_samples)
        } else {
            0
        };
    let warmup = canonical_eval_warmup(fit_samples).min(fit_samples.saturating_sub(1));

    if fit_samples <= warmup + 1 {
        return Ok(Path2MatryoshkaOutput {
            stage_b: StageBOutputs {
                elapsed_ms: elapsed_ms_since(timer),
                stat_bytes: vec![0_u8; PROJ_STAT_BYTES_ULTRA],
                packed_gram_256: vec![0.0_f64; uplo_u_packed_len(256)],
                cross_256: [[0.0_f64; 2]; 256],
                prefix_phase_lock_db: [0.0; 4],
            },
            ctlc_chunks_by_id: BTreeMap::new(),
        });
    }

    let (in_l, in_r, tgt_l_phys, tgt_r_phys) = build_stereo_buffers(
        &spec.dry_lr[fit_start..],
        &spec.wet_lr[fit_start..],
        mono_out,
        dual_in,
        fit_samples,
    );
    let tgt_l = shift_v5_target_by_pdc(&tgt_l_phys, V5_TRAIN_PDC_2X);
    let tgt_r = shift_v5_target_by_pdc(&tgt_r_phys, V5_TRAIN_PDC_2X);
    let warmup_train = (warmup + V5_TRAIN_PDC_2X).min(fit_samples.saturating_sub(1));

    let mut anchor = if progress.is_active() {
        let wet_l_f32: Vec<f32> = spec.wet_lr[..fit_samples].iter().map(|lr| lr[0]).collect();
        VisualProbeAnchor::from_stereo_probe(&wet_l_f32, warmup, sr_hz)
    } else {
        None
    };

    let mean_gamma = resolve_mean_phase_coherence(spec.config.rep_profiles, mono_out);
    let mut booster_cfg = select_booster_config(
        spec.config.quality_mode,
        sr_hz,
        warmup_train,
        !mono_out,
        mean_gamma,
    );
    let compiled_wire_controls = decoded_opt
        .as_ref()
        .map(|d| {
            d.compiled_descs
                .iter()
                .map(|c| c.to_wire())
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();
    if !compiled_wire_controls.is_empty() {
        booster_cfg.controls = compiled_wire_controls.clone();
    }
    if let Some(sc) = spec.series_constraints {
        booster_cfg.lock_g_di_zero = sc.lock_g_di_zero;
        booster_cfg.lock_dynamics_dormant = sc.lock_dynamics_dormant;
    }

    populate_stage_b_seed_and_wh_handoff(
        &mut booster_cfg,
        manifest,
        &StageBHandoffAudio {
            dry_lr: spec.dry_lr,
            wet_lr: spec.wet_lr,
            active_samples,
            fit_start,
            fit_samples,
        },
        spec.precomputed_pass1.as_ref(),
        &spec.contrastive_stems,
        spec.bla_framing.as_ref(),
    );
    if !manifest.base.controls_schema.is_empty() && !spec.contrastive_stems.is_empty() {
        booster_cfg.multi_rhs_stems = select_diverse_multi_rhs_stems(
            &MultiRhsSelectionInput {
                dry_l: &in_l,
                dry_r: &in_r,
                pivot_l_phys: &tgt_l_phys,
                pivot_r_phys: &tgt_r_phys,
                sample_rate_hz: sr_hz,
                mono_out,
                fit_start,
                fit_samples,
                warmup,
                pdc_samples: V5_TRAIN_PDC_2X,
            },
            &spec.contrastive_stems,
        );
    }
    if !fast_mode && !zero_polish_stop && !has_non_star && eval_len >= 512 {
        let (cl, cr, ctl_phys, ctr_phys) =
            build_stereo_buffers(spec.dry_lr, spec.wet_lr, mono_out, dual_in, eval_len);
        let ctl = shift_v5_target_by_pdc(&ctl_phys, V5_TRAIN_PDC_2X);
        let ctr = shift_v5_target_by_pdc(&ctr_phys, V5_TRAIN_PDC_2X);
        booster_cfg.cert_coreset_audio = Some(Box::new([cl, cr, ctl, ctr]));
    }
    if let Some(ref seed) = spec.precomputed_pass1 {
        emit_stage_b_milestone(progress, &seed.model, spec.dry_lr, &mut anchor, 180, 1);
    }

    let empty_meta = AfarsControlMeta::default();
    let (afars_stems, meta, fast_fit_len) = if has_non_star && let Some(ref dec) = decoded_opt {
        (dec.as_control_stems(), &dec.meta, dec.fast_fit_len)
    } else {
        (Vec::new(), &empty_meta, fit_samples.min(1_536))
    };

    let coreset_regime_offsets = extract_coreset_regime_offsets(manifest);
    let mat_cfg = MatryoshkaSolverConfig {
        booster: booster_cfg,
        homotopy: AfarsHomotopyConfig {
            tier: Tier::Lite,
            sample_rate_hz: sr_hz,
            oversample_factor: 2,
            warmup_frames: 256_usize.min(fit_samples / 4),
            is_stereo: !mono_out,
            max_iters_per_setting: if fast_mode { 4 } else { 32 },
            max_eval_frames: if fast_mode { fast_fit_len } else { 0 },
            num_controls_hint: meta.num_controls,
            coreset_regime_offsets,
            enable_multiple_shooting: !fast_mode,
            enable_macro_polish: !fast_mode,
            ..AfarsHomotopyConfig::default()
        },
        kronecker: KroneckerZHeadPolishConfig::default(),
        spinquant: SpinQuantGaugeConfig::default(),
        fast_mode,
        preserve_backbone_0ulp: false,
        // Use full coreset on full convergence so multi-RHS reps (`K_rep <= 4`) and cross-stem
        // JND monotonicity cover every regime (`R1..R4`) without truncation.
        cross_stem_max_eval_frames: if fast_mode { 4_096 } else { 0 },
        target_pdc_samples: V5_TRAIN_PDC_2X,
    };

    let mut solved = run_unified_matryoshka_circuit_board_solver(
        StereoTrainingPairs {
            in_l: &in_l,
            in_r: &in_r,
            target_l: &tgt_l,
            target_r: &tgt_r,
        },
        &afars_stems,
        meta,
        &mat_cfg,
        Some(&runner),
    )
    .map_err(map_stage_err)?;
    emit_stage_b_milestone(progress, &solved.model, spec.dry_lr, &mut anchor, 680, 2);

    if !compiled_wire_controls.is_empty() {
        solved.model.controls = compiled_wire_controls;
        solved.model.tsyn = compile_tsyn_entries_from_schema(manifest);
    }
    let _ = apply_extracted_lfo_physics_to_control_bus(manifest, &mut solved.model.control_bus);

    let encoded = if spec.config.finalize_pass5 {
        calibrate_inter_tier_lufs_trims_mode_matched(
            &mut solved.model,
            dnam_bin,
            mono_out,
            dual_in,
            &spec.dry_lr[..eval_len],
            sr_hz,
        )?
    } else {
        encode_v5_with_preserved_controls(&mut solved.model, dnam_bin, mono_out, dual_in)?
    };
    *dnam_bin = encoded;
    verify_dnam_bin_zero_dc(dnam_bin)?;
    emit_stage_b_milestone(progress, &solved.model, spec.dry_lr, &mut anchor, 920, 3);

    let ctlc_chunks_by_id = if !solved.converged_settings.is_empty() {
        let decoded_persisted = decode_dnam_bin_to_v5_model(dnam_bin).map_err(map_stage_err)?;
        let persisted_board_digest = compute_board_digest(&decoded_persisted, Tier::Ultra);
        serialize_ctlc_capsules_by_chunk_id(
            &solved.converged_settings,
            meta,
            Tier::Ultra,
            persisted_board_digest,
            &solved.absorbed_deltas,
            &solved.absorbed_z_head,
        )
    } else {
        BTreeMap::new()
    };

    let (stat_bytes, packed_gram_256, cross_256) =
        payload_to_ultra_stat_triple(&solved.stat_payload)?;
    let eval_cap = if fast_mode {
        eval_len.min(16_384)
    } else {
        eval_len
    };
    let prefix_phase_lock_db = eval_all_four_tier_phase_lock_db_at_rate(
        dnam_bin,
        mono_out,
        dual_in,
        &spec.dry_lr[..eval_cap],
        &spec.wet_lr[..eval_cap],
        sr_hz,
    )?;

    if progress.is_active() {
        progress.emit(&TrainerProgressSnapshot {
            status: TrainingStatus::Running,
            phase: TrainingPhase::StageBBackbone,
            active_tier: Some(Tier::Ultra),
            progress_permille: 1_000,
            tier_phase_lock_db: prefix_phase_lock_db,
            ..Default::default()
        });
    }

    Ok(Path2MatryoshkaOutput {
        stage_b: StageBOutputs {
            elapsed_ms: elapsed_ms_since(timer),
            stat_bytes,
            packed_gram_256,
            cross_256,
            prefix_phase_lock_db,
        },
        ctlc_chunks_by_id,
    })
}

#[cfg(test)]
mod tests {
    use core::f64::consts::TAU;

    use dnam_engine::schema::ControlSchemaDef;
    use dnam_vm::bin::{DnamBinView, strip_dnam_bin_to_tier};
    use zerocopy::IntoBytes;
    use zerocopy::byteorder::little_endian::F32;

    use super::*;
    use crate::proj::capsules::build_proj_stmc_capsule;
    use crate::proj::capsules::stat::{resolve_proj_ctlc_zero_wav, verify_proj_ctlc_slice};
    use crate::proj::directory::StmcTrajectoryWindow;
    use crate::proj::schema::{StemProvenance, StemRegistryEntry};
    use crate::proj::vault::initialize_backbone_dnam_bin_if_needed;
    use crate::proj::{STMC_FLAG_ENABLED, STMC_FLAG_REFERENCE_PIVOT};
    use crate::solver::ComputeBackendPreference;

    #[test]
    fn test_vault_path2_matryoshka_parametric_emits_stat_ctlc_and_zero_wav_resolves() {
        let mut manifest = DnamProjManifest::default_reference();
        manifest.base.io_config.inputs = 1;
        manifest.base.io_config.output_mode = "mono".into();
        let ctrl: ControlSchemaDef = serde_json::from_value(serde_json::json!({
            "id": "drive",
            "name": "Drive",
            "type": "range",
            "lobatto_degree": 3,
            "declared_range": [0.0, 10.0],
            "safe_clamped_range": [0.0, 10.0],
            "default": 5.0
        }))
        .unwrap();
        manifest.base.controls_schema = vec![ctrl];

        let n_stmc = crate::CORESET_FP32_MIN_FRAMES_PER_STEM;
        let n_fit = 4_096_usize;
        let dry_lr: Vec<[f32; 2]> = (0..n_stmc)
            .map(|i| {
                let t = (i as f32) / 48_000.0;
                let s = 0.28 * ((TAU as f32) * 190.0 * t).sin()
                    + 0.20 * ((TAU as f32) * 710.0 * t).cos()
                    + 0.14 * ((TAU as f32) * 2_050.0 * t).sin();
                [s, s]
            })
            .collect();
        let mk_wet = |drive: f32| -> Vec<f32> {
            dry_lr
                .iter()
                .map(|&[x, _]| (drive * x).tanh() * 0.7)
                .collect()
        };
        let wet_mid = mk_wet(2.5);
        let wet_low = mk_wet(1.2);
        let wet_hi = mk_wet(5.0);
        let wet_mid_lr: Vec<[f32; 2]> = wet_mid.iter().map(|&y| [y, y]).collect();

        let mk_stmc = |cid: u32, is_pivot: bool, drv: f32, vals: &[f32]| {
            let words: Vec<F32> = vals.iter().copied().map(F32::new).collect();
            build_proj_stmc_capsule(
                cid as u16,
                STMC_FLAG_ENABLED
                    | if is_pivot {
                        STMC_FLAG_REFERENCE_PIVOT
                    } else {
                        0
                    },
                1.0,
                0.0,
                &[0_u8; 88],
                0,
                &[StmcTrajectoryWindow {
                    control_id: 0,
                    ctrl_kind: 0,
                    active_opt: 0,
                    u_phys: drv,
                    window_weight: 1.0,
                    emr_velocity: 0.0,
                }],
                &[0_u8; 4_096],
                words.as_bytes(),
            )
            .unwrap()
        };
        let mut stmc_by_id = BTreeMap::new();
        stmc_by_id.insert(0, mk_stmc(0, true, 5.0, &wet_mid));
        stmc_by_id.insert(1, mk_stmc(1, false, 0.0, &wet_low));
        stmc_by_id.insert(2, mk_stmc(2, false, 10.0, &wet_hi));

        let mk_entry = |id: &str, cid: u32, is_pivot: bool, drv: f64| {
            let mut cm = BTreeMap::new();
            cm.insert("drive".into(), serde_json::json!(drv));
            StemRegistryEntry {
                stem_id: id.into(),
                chunk_id: cid,
                enabled: true,
                is_reference_pivot: is_pivot,
                controls_meta: cm,
                provenance: StemProvenance {
                    input_pcm_sha256: "a".repeat(64),
                    target_pcm_sha256: format!("{cid:064x}"),
                    num_frames: n_stmc as u64,
                },
                extracted_physics: None,
                user_metadata: BTreeMap::new(),
            }
        };
        manifest.stems_registry = vec![
            mk_entry("pivot", 0, true, 5.0),
            mk_entry("low", 1, false, 0.0),
            mk_entry("high", 2, false, 10.0),
        ];

        let mut dnam_bin = initialize_backbone_dnam_bin_if_needed(None).unwrap();
        let out = solve_vault_path2_matryoshka(
            &manifest,
            &mut dnam_bin,
            Path2MatryoshkaSpec {
                stmc_by_id: &stmc_by_id,
                dry_lr: &dry_lr,
                wet_lr: &wet_mid_lr,
                active_frames_hint: n_fit,
                config: StageBSolveConfig {
                    quality_mode: SolverQualityMode::ThresholdStop {
                        target_slack_milli_db: 0,
                        max_polish_iters: 1,
                    },
                    backend_preference: ComputeBackendPreference::Cpu,
                    finalize_pass5: true,
                    ..StageBSolveConfig::default()
                },
                precomputed_pass1: None,
                contrastive_stems: Vec::new(),
                star_regime_offsets: None,
                bla_framing: None,
                series_constraints: None,
            },
            &TrainerProgressHandle::default(),
        )
        .expect("unified path2 matryoshka succeeds");

        assert_eq!(out.stage_b.stat_bytes.len(), PROJ_STAT_BYTES_ULTRA);
        assert_eq!(out.ctlc_chunks_by_id.len(), 3);
        for raw in out.ctlc_chunks_by_id.values() {
            assert!(!verify_proj_ctlc_slice(raw).unwrap().is_empty());
        }
        for tier in [Tier::Lite, Tier::Full, Tier::Pro, Tier::Ultra] {
            let sliced = strip_dnam_bin_to_tier(&dnam_bin, tier).unwrap();
            assert_eq!(DnamBinView::parse(sliced).unwrap().retained_tier, tier);
        }

        // Zero-WAV Studio CTLC toggle roundtrip succeeds directly against persisted `dnam_bin`.
        let ctlc_inputs: Vec<(&[u8], bool, f64)> = out
            .ctlc_chunks_by_id
            .values()
            .map(|raw| (raw.as_slice(), true, 1.0))
            .collect();
        let (rebuilt_bin, resolved) = resolve_proj_ctlc_zero_wav(
            &ctlc_inputs,
            &dnam_bin,
            &dnam_train::AfarsAssemblyConfig::default(),
        )
        .unwrap();
        assert!(resolved.bibo_report.vm_report.is_bibo_safe);
        assert!(DnamBinView::parse(&rebuilt_bin).is_ok());
    }
}
