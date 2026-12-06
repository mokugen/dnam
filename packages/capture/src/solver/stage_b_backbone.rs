#![forbid(unsafe_code)]
//! Stage B (`Joint 4-Tier SONA Backbone` & `256-D` `uplo='U'` `STAT` Contraction, `solver::stage_b_backbone`).
//!
//! Canonical Reference: `docs/specs/training/webgpu_and_varpro_solver.md` (`ref[train.pipeline.backbone-trajectory-opt]`).

pub mod contrastive_stems;
mod eval_cert;
mod mono_symmetry;
pub(crate) mod spectral_bus;

pub use contrastive_stems::ContrastiveStemAudio;
use dnam_engine::schema::DnamError;
use dnam_train::solver::StereoTrainingPairs;
use dnam_train::solver::pass2_opt::{
    ContrastiveStemsSpec, Pass2OptConfig, run_pass2_optimize_with_contrastive,
};
use dnam_train::solver::pass3_varpro::patch_model_readouts_weighted_cholesky_with_options;
use dnam_train::{
    Pass1ProbeResult, Pass5EmitConfig, SonaModelF64, TrainRunner, WeightedReadoutStem,
    decode_dnam_bin_to_model, extract_stat_256d_gram, run_pass1_probe, run_pass2_optimize,
    run_pass3_varpro_readout_with_options, run_pass5_emit_and_certify, uplo_u_packed_len,
};
use dnam_vm::Tier;
use dnam_vm::bin::{ARENA_TIER_BYTES, DNBN_FLAG_STEREO_OUT, DnamBinView};
use eval_cert::{
    eval_all_four_tier_fast_cert, eval_all_four_tier_phase_lock_db,
    pass3_varpro_options_from_profiles, patch_readout_options_from_profiles,
};
use zerocopy::IntoBytes;
use zerocopy::byteorder::little_endian::F64;

use crate::proj::PROJ_STAT_BYTES_ULTRA;
use crate::proj::capsules::verify_proj_stat_uplo_u;
use crate::proj::schema::DnamProjManifest;
use crate::proj::verify_dnam_bin_zero_dc;
use crate::solver::progress::telemetry::{
    VisualMilestoneMeta, VisualProbeAnchor, emit_sona_visual_milestone,
};
use crate::solver::progress::{
    TrainerProgressHandle, TrainerProgressSnapshot, TrainingPhase, TrainingStatus,
};
use crate::solver::stage_a_probe::{encode_with_preserved_controls, has_populated_v3_backbone};
use crate::solver::{ComputeBackendPreference, SolverQualityMode, canonical_eval_warmup};

/// Borrowed stereo stem reference and regression weight for fast weighted readout patching.
#[derive(Debug, Clone, Copy)]
pub struct WeightedStemRef<'a> {
    /// Dry stereo input waveform at `48 kHz`.
    pub dry_lr: &'a [[f32; 2]],
    /// Target wet stereo waveform at `48 kHz`.
    pub wet_lr: &'a [[f32; 2]],
    /// Non-negative stem weight in the `uplo='U'` normal equations.
    pub weight: f64,
}

const ALL_TIERS: [Tier; 4] = [Tier::Lite, Tier::Full, Tier::Pro, Tier::Ultra];
const _: () = assert!(ALL_TIERS.len() == 4);

/// Output summary and `uplo='U'` sufficient statistics from [`solve_stage_b_backbone`].
#[derive(Debug, Clone)]
pub struct StageBOutputs {
    /// Wall-clock Stage B duration in milliseconds.
    pub elapsed_ms: f32,
    /// Canonical `267,264 B` `uplo='U'` `STAT` chunk payload (`PROJ_STAT_BYTES_ULTRA`).
    pub stat_bytes: Vec<u8>,
    /// Packed upper-triangular `256 × 256` `StarCenter` Gram matrix (`32,896` elements).
    pub packed_gram_256: Vec<f64>,
    /// `256 × 2` stereo `StarCenter` feature-target cross-correlations.
    pub cross_256: [[f64; 2]; 256],
    /// Post-warmup `[Lite, Full, Pro, Ultra]` `StarCenter` `PhaseLock_dB` in dB.
    pub prefix_phase_lock_db: [f32; 4],
}

/// Configuration for [`solve_stage_b_backbone_with_progress`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StageBSolveConfig {
    /// Frame stride when contracting `256 × 256` `uplo='U'` Gram statistics (`default = 4`).
    pub gram_frame_stride: usize,
    /// Preserve pre-populated white-box `SONA` backbone weights while solving readouts.
    pub preserve_existing_backbone: bool,
    /// Optimization convergence vs. threshold-stop quality policy.
    pub quality_mode: SolverQualityMode,
    /// Compute backend selection policy (`Auto`, `Cpu`, or fail-closed `Wgpu`).
    pub backend_preference: ComputeBackendPreference,
    /// Optional empirical left/right repeatability profiles measured strictly from `(x, y)` probes.
    pub rep_profiles: Option<[crate::metrics::TargetRepeatabilityProfile; 2]>,
    /// Optional audio-driven `TPT-SVF` spectral control-bus pivot frequency in Hz for Stage C eq/voicing modulation.
    pub spectral_control_pivot_hz: Option<f64>,
    /// When `true`, finalizes Pass-5 `LUFS` trim calibration, monotone repair & certification at the end of Stage B.
    pub finalize_pass5: bool,
}

impl Default for StageBSolveConfig {
    fn default() -> Self {
        Self {
            gram_frame_stride: 4,
            preserve_existing_backbone: false,
            quality_mode: SolverQualityMode::BestUntilDiminishingReturns,
            backend_preference: ComputeBackendPreference::Auto,
            rep_profiles: None,
            spectral_control_pivot_hz: None,
            finalize_pass5: false,
        }
    }
}

#[inline]
fn now_ms_token() -> Option<std::time::Instant> {
    #[cfg(not(target_arch = "wasm32"))]
    {
        Some(std::time::Instant::now())
    }
    #[cfg(target_arch = "wasm32")]
    {
        None
    }
}

#[inline]
fn elapsed_ms_since(token: Option<std::time::Instant>) -> f32 {
    token.map_or(0.0, |t| t.elapsed().as_secs_f32() * 1_000.0)
}

#[inline]
fn map_stage_err(err: impl core::fmt::Display) -> DnamError {
    DnamError::SchemaValidationError(format!("{err}"))
}

fn validate_ultra_dnam_bin(dnam_bin: &[u8]) -> Result<(), DnamError> {
    let view = DnamBinView::parse(dnam_bin).map_err(|_| DnamError::BufferTooSmall {
        expected: ARENA_TIER_BYTES[3],
        actual: dnam_bin.len(),
    })?;
    if view.retained_tier != Tier::Ultra {
        return Err(DnamError::BufferTooSmall {
            expected: ARENA_TIER_BYTES[3],
            actual: view.retained_tier.arena_bytes(),
        });
    }
    Ok(())
}

fn build_stereo_buffers(
    dry_lr: &[[f32; 2]],
    wet_lr: &[[f32; 2]],
    mono_out: bool,
    dual_in: bool,
    n: usize,
) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let keep_in_r = dual_in || !mono_out;
    let in_l: Vec<f64> = dry_lr[..n].iter().map(|lr| f64::from(lr[0])).collect();
    let in_r: Vec<f64> = dry_lr[..n]
        .iter()
        .map(|lr| f64::from(if keep_in_r { lr[1] } else { lr[0] }))
        .collect();
    let tgt_l: Vec<f64> = wet_lr[..n].iter().map(|lr| f64::from(lr[0])).collect();
    let tgt_r: Vec<f64> = wet_lr[..n]
        .iter()
        .map(|lr| f64::from(if mono_out { lr[0] } else { lr[1] }))
        .collect();
    (in_l, in_r, tgt_l, tgt_r)
}

/// Serializes `(packed_gram_256, cross_256)` into the canonical `267,264 B` `uplo='U'` `STAT` chunk
/// (`PROJ_STAT_BYTES_ULTRA`, `ref[container.proj.stat-uplo-u]`).
#[must_use]
pub fn serialize_v3_stat_chunk_ultra(
    packed_gram_256: &[f64],
    cross_256: &[[f64; 2]; 256],
) -> Vec<u8> {
    let n_pack = uplo_u_packed_len(256);
    let mut words = Vec::<F64>::with_capacity(n_pack + 512);
    for idx in 0..n_pack {
        let v = packed_gram_256.get(idx).copied().unwrap_or(0.0);
        words.push(F64::new(if v.is_finite() { v } else { 0.0 }));
    }
    for &[cl, cr] in cross_256 {
        words.push(F64::new(if cl.is_finite() { cl } else { 0.0 }));
        words.push(F64::new(if cr.is_finite() { cr } else { 0.0 }));
    }
    debug_assert_eq!(words.as_bytes().len(), PROJ_STAT_BYTES_ULTRA);
    words.as_bytes().to_vec()
}

/// Serializes `dnam_bin`'s `Ultra` trajectory Gram statistics (`267,264 B` `uplo='U'` `STAT`) directly.
pub fn compute_v3_stat_chunk_bytes(
    dnam_bin: &[u8],
    mono_out: bool,
    dry_lr: &[[f32; 2]],
    wet_lr: &[[f32; 2]],
    active_samples: usize,
    stride: usize,
) -> Result<Vec<u8>, DnamError> {
    validate_ultra_dnam_bin(dnam_bin)?;
    let n = active_samples.min(dry_lr.len()).min(wet_lr.len());
    let warmup = canonical_eval_warmup(n).min(n.saturating_sub(1));
    let (packed_gram_256, cross_256) = if n > warmup + 1 {
        let model = decode_dnam_bin_to_model(dnam_bin).map_err(map_stage_err)?;
        let (in_l, in_r, tgt_l, tgt_r) = build_stereo_buffers(dry_lr, wet_lr, mono_out, true, n);
        extract_stat_256d_gram(
            &TrainRunner::cpu(),
            &model,
            &StereoTrainingPairs {
                in_l: &in_l,
                in_r: &in_r,
                target_l: &tgt_l,
                target_r: &tgt_r,
            },
            warmup,
            stride.max(1),
        )
        .map_err(map_stage_err)?
    } else {
        (vec![0.0; uplo_u_packed_len(256)], [[0.0; 2]; 256])
    };
    let stat_bytes = serialize_v3_stat_chunk_ultra(&packed_gram_256, &cross_256);
    let _ = verify_proj_stat_uplo_u(&stat_bytes)?;
    Ok(stat_bytes)
}

fn select_pass2_config(quality_mode: SolverQualityMode, warmup: usize) -> Pass2OptConfig {
    match quality_mode {
        SolverQualityMode::BestUntilDiminishingReturns => {
            Pass2OptConfig::desktop_full(48_000.0, warmup)
        }
        SolverQualityMode::ThresholdStop {
            max_polish_iters, ..
        } if max_polish_iters <= 1 => Pass2OptConfig {
            num_prescreen_seeds: 2,
            top_k_seeds: 1,
            max_epochs: 1,
            adamw_steps: 1,
            ssbroyden_block_iters: 1,
            diminishing_patience: 1,
            qat_polish_steps: 0,
            use_progressive_matryoshka: false,
            use_pcgrad: false,
            ..Pass2OptConfig::browser_webgpu(48_000.0, warmup)
        },
        SolverQualityMode::ThresholdStop {
            max_polish_iters, ..
        } => Pass2OptConfig {
            num_prescreen_seeds: (max_polish_iters * 4).clamp(16, 64),
            top_k_seeds: max_polish_iters.clamp(2, 4),
            max_epochs: max_polish_iters.clamp(2, 16),
            adamw_steps: (max_polish_iters * 2).clamp(4, 24),
            ssbroyden_block_iters: max_polish_iters.clamp(2, 12),
            diminishing_patience: 2,
            qat_polish_steps: (max_polish_iters / 2).clamp(1, 4),
            ..Pass2OptConfig::browser_webgpu(48_000.0, warmup)
        },
    }
}

fn emit_stage_b_milestone(
    progress: &TrainerProgressHandle,
    model: &SonaModelF64,
    dry_lr: &[[f32; 2]],
    anchor: &mut Option<VisualProbeAnchor>,
    permille: u16,
    step: u32,
) {
    if let Some(a) = anchor.as_mut() {
        let m = a.render_len.min(dry_lr.len());
        let in_l: Vec<f32> = dry_lr[..m].iter().map(|lr| lr[0]).collect();
        let in_r: Vec<f32> = dry_lr[..m].iter().map(|lr| lr[1]).collect();
        emit_sona_visual_milestone(
            progress,
            model,
            &in_l,
            &in_r,
            a,
            VisualMilestoneMeta {
                phase: TrainingPhase::StageBBackbone,
                permille,
                step,
                total_steps: 2,
                stage_step: step,
                stage_total_steps: 2,
                tier: Tier::Ultra,
                best_loss: f32::NAN,
                dyn_env_db: f32::NAN,
                tier_phase_lock_db: [f32::NAN; 4],
                tier_ltas_db: [f32::NAN; 4],
            },
        );
    }
}

/// Executes Stage B (`Joint 4-Tier SONA Backbone` fit or white-box preservation) and
/// contracts the canonical `267,264 B` `uplo='U'` `STAT` chunk (`ref[train.pipeline.backbone-trajectory-opt]`).
pub fn solve_stage_b_backbone(
    manifest: &DnamProjManifest,
    dnam_bin: &mut Vec<u8>,
    dry_lr: &[[f32; 2]],
    wet_lr: &[[f32; 2]],
    active_frames_hint: usize,
    gram_frame_stride: usize,
    preserve_existing_backbone: bool,
) -> Result<StageBOutputs, DnamError> {
    solve_stage_b_backbone_with_progress(
        manifest,
        dnam_bin,
        dry_lr,
        wet_lr,
        active_frames_hint,
        StageBSolveConfig {
            gram_frame_stride,
            preserve_existing_backbone,
            quality_mode: SolverQualityMode::BestUntilDiminishingReturns,
            backend_preference: ComputeBackendPreference::Auto,
            rep_profiles: None,
            spectral_control_pivot_hz: None,
            finalize_pass5: false,
        },
        &TrainerProgressHandle::default(),
    )
}

/// Arguments controlling [`solve_stage_b_backbone_with_pass1`].
#[derive(Debug, Clone)]
pub struct StageBBackboneSpec {
    /// Optional non-zero prefix frame limit (`0` = use all aligned frames).
    pub active_frames_hint: usize,
    /// Backbone solve configuration (`gram_frame_stride`, `quality_mode`, etc.).
    pub config: StageBSolveConfig,
    /// Optional precomputed Stage A [`Pass1ProbeResult`] reused without re-probing.
    pub precomputed_pass1: Option<Pass1ProbeResult>,
    /// Optional stationary off-center stems for Pass 2B contrastive FiLM backbone training.
    pub contrastive_stems: Vec<ContrastiveStemAudio>,
    /// Optional `StarCenter` Regime-2 frame range `(start, end)` from `coreset_regime_offsets`.
    pub star_regime_offsets: Option<(usize, usize)>,
}

/// Variant of [`solve_stage_b_backbone`] accepting [`StageBSolveConfig`] and a hybrid
/// [`TrainerProgressHandle`] (`AtomicTrainerProgress` seqlock + coarse callback).
pub fn solve_stage_b_backbone_with_progress(
    manifest: &DnamProjManifest,
    dnam_bin: &mut Vec<u8>,
    dry_lr: &[[f32; 2]],
    wet_lr: &[[f32; 2]],
    active_frames_hint: usize,
    config: StageBSolveConfig,
    progress: &TrainerProgressHandle,
) -> Result<StageBOutputs, DnamError> {
    solve_stage_b_backbone_with_pass1(
        manifest,
        dnam_bin,
        dry_lr,
        wet_lr,
        StageBBackboneSpec {
            active_frames_hint,
            config,
            precomputed_pass1: None,
            contrastive_stems: Vec::new(),
            star_regime_offsets: None,
        },
        progress,
    )
}

/// Variant of [`solve_stage_b_backbone_with_progress`] accepting [`StageBBackboneSpec`] (with an
/// optional Stage A [`Pass1ProbeResult`]) so Stage B never repeats Pass 1 physics/pole probing.
pub fn solve_stage_b_backbone_with_pass1(
    manifest: &DnamProjManifest,
    dnam_bin: &mut Vec<u8>,
    dry_lr: &[[f32; 2]],
    wet_lr: &[[f32; 2]],
    spec: StageBBackboneSpec,
    progress: &TrainerProgressHandle,
) -> Result<StageBOutputs, DnamError> {
    let StageBBackboneSpec {
        active_frames_hint,
        config,
        precomputed_pass1,
        contrastive_stems,
        star_regime_offsets,
    } = spec;
    validate_ultra_dnam_bin(dnam_bin)?;
    let timer = now_ms_token();
    let mono_out = manifest.base.io_config.output_mode == "mono";
    let dual_in = manifest.base.io_config.inputs >= 2;
    let avail = dry_lr.len().min(wet_lr.len());
    let active_samples = if active_frames_hint == 0 {
        avail
    } else {
        active_frames_hint.min(avail)
    };
    let eval_len =
        crate::solver::resolve_eval_active_len(manifest, dry_lr, Some(wet_lr), active_samples);

    let runner = config.backend_preference.resolve_runner()?;
    let fast_threshold_stop = matches!(
        config.quality_mode,
        SolverQualityMode::ThresholdStop {
            max_polish_iters, ..
        } if max_polish_iters <= 1
    );
    let fit_samples = if fast_threshold_stop {
        active_samples.min(24_000)
    } else {
        active_samples
    };
    let warmup = canonical_eval_warmup(fit_samples).min(fit_samples.saturating_sub(1));

    let eval_warmup = canonical_eval_warmup(eval_len).min(eval_len.saturating_sub(1));
    let mut pass5_phase_lock_opt: Option<[f32; 4]> = None;
    if fit_samples > warmup + 1 {
        let (in_l, in_r, tgt_l, tgt_r) =
            build_stereo_buffers(dry_lr, wet_lr, mono_out, dual_in, fit_samples);
        let mut anchor = if progress.is_active() {
            let wet_l_f32: Vec<f32> = wet_lr[..fit_samples].iter().map(|lr| lr[0]).collect();
            VisualProbeAnchor::from_stereo_probe(&wet_l_f32, warmup, 48_000.0)
        } else {
            None
        };

        if config.preserve_existing_backbone && has_populated_v3_backbone(dnam_bin) {
            let init_certs = eval_all_four_tier_fast_cert(
                dnam_bin,
                mono_out,
                dual_in,
                &dry_lr[..eval_len],
                &wet_lr[..eval_len],
            )?;
            let ultra_clear = init_certs.iter().all(|c| {
                c.as_ref().is_some_and(|m| {
                    m.phase_lock_db.is_finite()
                        && m.tone_ltas_db.is_finite()
                        && m.dyn_env_db.is_finite()
                })
            }) && init_certs[3].as_ref().is_some_and(|m| {
                m.phase_lock_db <= -60.0 && m.tone_ltas_db <= 0.05 && m.dyn_env_db <= 0.08
            });
            if !ultra_clear {
                let mut existing =
                    Box::new(decode_dnam_bin_to_model(dnam_bin).map_err(map_stage_err)?);
                if existing.active_fir_taps == 0 {
                    existing.active_fir_taps = Tier::Ultra.early_fir_taps();
                }
                if mono_out && !dual_in {
                    mono_symmetry::symmetrize_mono_model_readouts(&mut existing);
                }
                let stem: WeightedReadoutStem<'_> = (&in_l, &in_r, &tgt_l, &tgt_r, 1.0);
                let patch_opts = patch_readout_options_from_profiles(config.rep_profiles, mono_out);
                patch_model_readouts_weighted_cholesky_with_options(
                    &runner,
                    &mut existing,
                    &[stem],
                    warmup,
                    patch_opts,
                )
                .map_err(map_stage_err)?;
                if mono_out && !dual_in {
                    mono_symmetry::symmetrize_mono_model_readouts(&mut existing);
                }
                *dnam_bin =
                    encode_with_preserved_controls(&mut existing, dnam_bin, mono_out, dual_in)?;
                verify_dnam_bin_zero_dc(dnam_bin)?;
            }
        } else {
            let mut model = Box::new(if let Some(p1) = precomputed_pass1 {
                p1.model
            } else {
                run_pass1_probe(&in_l, &in_r, &tgt_l, &tgt_r, 48_000.0, 128, 32)
                    .map_err(map_stage_err)?
                    .1
            });
            emit_stage_b_milestone(progress, &model, dry_lr, &mut anchor, 250, 1);

            let pairs = StereoTrainingPairs {
                in_l: &in_l,
                in_r: &in_r,
                target_l: &tgt_l,
                target_r: &tgt_r,
            };
            let pass2_cfg = select_pass2_config(config.quality_mode, warmup);
            let stem_buffers = if !fast_threshold_stop
                && !config.preserve_existing_backbone
                && !contrastive_stems.is_empty()
            {
                contrastive_stems::prepare_contrastive_stem_buffers(
                    &contrastive_stems,
                    mono_out,
                    active_samples,
                    warmup,
                )
            } else {
                Vec::new()
            };
            if stem_buffers.is_empty() {
                run_pass2_optimize(&runner, &mut model, &pairs, pass2_cfg, None)
                    .map_err(map_stage_err)?;
            } else {
                let contrastive_pairs =
                    contrastive_stems::borrow_contrastive_stem_pairs(&stem_buffers, &in_l, &in_r);
                let regime2_range = star_regime_offsets
                    .filter(|&(r2, r3)| r2 < r3 && r3 <= active_samples && r3 - r2 >= 256);
                run_pass2_optimize_with_contrastive(
                    &runner,
                    &mut model,
                    &pairs,
                    None,
                    Some(ContrastiveStemsSpec {
                        stems: &contrastive_pairs,
                        regime2_range,
                    }),
                    pass2_cfg,
                    None,
                )
                .map_err(map_stage_err)?;
            }
            let spectral_applied = if let Some(pivot_hz) = config.spectral_control_pivot_hz {
                spectral_bus::try_apply_spectral_control_bus_pass3_with_options(
                    &runner,
                    &mut model,
                    &pairs,
                    warmup,
                    pivot_hz,
                    fast_threshold_stop,
                )?
            } else {
                false
            };
            if !spectral_applied {
                let pass3_opts = pass3_varpro_options_from_profiles(
                    config.rep_profiles,
                    mono_out,
                    fast_threshold_stop,
                );
                run_pass3_varpro_readout_with_options(
                    &runner, &mut model, &pairs, warmup, pass3_opts,
                )
                .map_err(map_stage_err)?;
            }
            emit_stage_b_milestone(progress, &model, dry_lr, &mut anchor, 900, 2);

            *dnam_bin = encode_with_preserved_controls(&mut model, dnam_bin, mono_out, dual_in)?;
            verify_dnam_bin_zero_dc(dnam_bin)?;
        }

        if config.finalize_pass5 && eval_len > eval_warmup + 8 {
            let prev_stereo = DnamBinView::parse(dnam_bin).ok().map_or(!mono_out, |v| {
                (v.header.flags.get() & DNBN_FLAG_STEREO_OUT) != 0
            });
            let (eval_in_l, eval_in_r, eval_tgt_l, eval_tgt_r) =
                build_stereo_buffers(dry_lr, wet_lr, mono_out, dual_in, eval_len);
            let mut p5_model = Box::new(decode_dnam_bin_to_model(dnam_bin).map_err(map_stage_err)?);
            let skip_monotone_repair = matches!(
                config.quality_mode,
                SolverQualityMode::ThresholdStop {
                    max_polish_iters, ..
                } if max_polish_iters <= 1
            );
            let emit_cfg = Pass5EmitConfig {
                stereo_out: prev_stereo,
                single_input: !dual_in && !prev_stereo,
                calibrate_lufs_trims: true,
                skip_monotone_repair,
                ..Default::default()
            };
            let p5_res = run_pass5_emit_and_certify(
                &mut p5_model,
                &eval_in_l,
                &eval_in_r,
                &eval_tgt_l,
                &eval_tgt_r,
                eval_warmup,
                emit_cfg,
            )
            .map_err(map_stage_err)?;
            *dnam_bin = p5_res.dnam_bin;
            verify_dnam_bin_zero_dc(dnam_bin)?;
            let mono_phase_lock_opt = if mono_out && !dual_in {
                let updated = mono_symmetry::enforce_mono_symmetry_and_lufs_parity(
                    dnam_bin,
                    &eval_in_l,
                    &eval_tgt_l,
                    eval_warmup,
                    emit_cfg,
                )?;
                if updated.is_some() {
                    verify_dnam_bin_zero_dc(dnam_bin)?;
                }
                updated
            } else {
                None
            };
            pass5_phase_lock_opt = Some(mono_phase_lock_opt.unwrap_or_else(|| {
                core::array::from_fn(|t| p5_res.tier_reports[t].phase_lock_db as f32)
            }));
        }
    }

    let prefix_phase_lock_db = if let Some(pl) = pass5_phase_lock_opt {
        pl
    } else {
        eval_all_four_tier_phase_lock_db(
            dnam_bin,
            mono_out,
            dual_in,
            &dry_lr[..eval_len],
            &wet_lr[..eval_len],
        )?
    };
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

    let (packed_gram_256, cross_256) = if active_samples > warmup + 1 {
        let model = Box::new(decode_dnam_bin_to_model(dnam_bin).map_err(map_stage_err)?);
        let (in_l, in_r, tgt_l, tgt_r) =
            build_stereo_buffers(dry_lr, wet_lr, mono_out, dual_in, active_samples);
        extract_stat_256d_gram(
            &runner,
            &model,
            &StereoTrainingPairs {
                in_l: &in_l,
                in_r: &in_r,
                target_l: &tgt_l,
                target_r: &tgt_r,
            },
            warmup,
            config.gram_frame_stride.max(1),
        )
        .map_err(map_stage_err)?
    } else {
        (vec![0.0; uplo_u_packed_len(256)], [[0.0; 2]; 256])
    };
    let stat_bytes = serialize_v3_stat_chunk_ultra(&packed_gram_256, &cross_256);
    let _ = verify_proj_stat_uplo_u(&stat_bytes)?;

    Ok(StageBOutputs {
        elapsed_ms: elapsed_ms_since(timer),
        stat_bytes,
        packed_gram_256,
        cross_256,
        prefix_phase_lock_db,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::proj::vault::initialize_backbone_dnam_bin_if_needed;
    use dnam_train::{Pass5EmitConfig, encode_model_to_dnam_bin};
    use std::f64::consts::TAU;

    #[test]
    fn test_stage_b_backbone_fast_solve_preserve_and_stat_roundtrip() {
        let mut small_bin = vec![0u8; 256];
        let manifest = DnamProjManifest::default_reference();
        assert!(solve_stage_b_backbone(&manifest, &mut small_bin, &[], &[], 0, 1, false).is_err());

        let mut dnam_bin = initialize_backbone_dnam_bin_if_needed(None).expect("neutral dnam-bin");
        let centers = dnam_train::losses::canonical_ltas_33_centers_hz();
        let n = 4_096usize;
        let dry: Vec<[f32; 2]> = (0..n)
            .map(|i| {
                let t = (i as f64) / 48_000.0;
                let mut sum = 0.0_f64;
                for (k, &hz) in centers.iter().enumerate() {
                    sum += (TAU * hz * t + 0.37 * (k as f64)).sin();
                }
                let s = (0.045 * sum) as f32;
                [s, s]
            })
            .collect();
        let wet: Vec<[f32; 2]> = dry
            .iter()
            .map(|&[l, r]| [0.75 * (2.2 * l).tanh(), 0.75 * (2.2 * r).tanh()])
            .collect();

        let out = solve_stage_b_backbone_with_progress(
            &manifest,
            &mut dnam_bin,
            &dry,
            &wet,
            n,
            StageBSolveConfig {
                gram_frame_stride: 2,
                preserve_existing_backbone: false,
                quality_mode: SolverQualityMode::ThresholdStop {
                    target_slack_milli_db: 0,
                    max_polish_iters: 1,
                },
                backend_preference: ComputeBackendPreference::Cpu,
                rep_profiles: None,
                spectral_control_pivot_hz: None,
                finalize_pass5: true,
            },
            &TrainerProgressHandle::default(),
        )
        .expect("stage b fresh solve should succeed");
        assert_eq!(out.stat_bytes.len(), PROJ_STAT_BYTES_ULTRA);
        assert_eq!(verify_proj_stat_uplo_u(&out.stat_bytes).unwrap(), 256);
        assert!(
            out.prefix_phase_lock_db[3] < -12.0,
            "got {:?}",
            out.prefix_phase_lock_db
        );

        // White-box preservation path: zeroed readouts recovered while preserving nonlinear quads.
        let mut preserved = decode_dnam_bin_to_model(&dnam_bin).expect("decode");
        preserved.core_quads[0].adaa_drive[0] = 0.65;
        let saved_q0 = preserved.core_quads[0];
        preserved.direct_s2_u_gain = [0.0; 2];
        preserved.w_ro = [[0.0; 12]; 40];
        preserved.fir_l = [0.0; 128];
        preserved.fir_r = [0.0; 128];
        preserved.tier_overrides = [None, None, None, None];
        dnam_bin =
            encode_model_to_dnam_bin(&preserved, Pass5EmitConfig::default()).expect("encode");

        let out_pres = solve_stage_b_backbone(&manifest, &mut dnam_bin, &dry, &wet, n, 2, true)
            .expect("stage b preserve solve should succeed");
        let after = decode_dnam_bin_to_model(&dnam_bin).expect("decode after");
        assert!((after.core_quads[0].adaa_drive[0] - saved_q0.adaa_drive[0]).abs() < 0.05);
        assert!(
            out_pres.prefix_phase_lock_db[3] < -12.0,
            "got {:?}",
            out_pres.prefix_phase_lock_db
        );
    }

    #[test]
    fn test_stage_b_stat_nan_progress_and_short_guards() {
        let mut bad_gram = vec![0.0; uplo_u_packed_len(256)];
        bad_gram[0] = f64::NAN;
        let stat = serialize_v3_stat_chunk_ultra(&bad_gram, &[[f64::INFINITY, -2.0]; 256]);
        assert_eq!(verify_proj_stat_uplo_u(&stat).unwrap(), 256);

        let dnam_bin = initialize_backbone_dnam_bin_if_needed(None).expect("neutral dnam-bin");
        assert_eq!(
            eval_cert::eval_tier_phase_lock_db(&dnam_bin, Tier::Lite, true, false, &[], &[])
                .unwrap(),
            0.0
        );
        let z = [[0.0_f32; 2]; 128];
        let nz = [[0.25_f32; 2]; 2_048];
        assert_eq!(
            eval_cert::eval_tier_phase_lock_db(&dnam_bin, Tier::Lite, true, false, &z, &z).unwrap(),
            -120.0
        );
        assert_eq!(
            eval_cert::eval_tier_phase_lock_db(&dnam_bin, Tier::Lite, false, true, &z, &nz[..128])
                .unwrap(),
            0.0
        );

        let short_stat =
            compute_v3_stat_chunk_bytes(&dnam_bin, true, &z[..1], &z[..1], 1, 1).unwrap();
        assert_eq!(verify_proj_stat_uplo_u(&short_stat).unwrap(), 256);
        let ok_stat = compute_v3_stat_chunk_bytes(&dnam_bin, false, &nz, &nz, 2_048, 4).unwrap();
        assert_eq!(verify_proj_stat_uplo_u(&ok_stat).unwrap(), 256);

        let full_cfg = select_pass2_config(SolverQualityMode::BestUntilDiminishingReturns, 64);
        assert!(full_cfg.max_epochs >= 2);
        let manifest = DnamProjManifest::default_reference();
        let cb_calls = std::sync::Arc::new(std::sync::Mutex::new(0usize));
        let prog = TrainerProgressHandle::from_callback({
            let cb_calls = std::sync::Arc::clone(&cb_calls);
            move |_| *cb_calls.lock().unwrap() += 1
        });
        let mut bin_mut = dnam_bin;
        let out_short = solve_stage_b_backbone_with_progress(
            &manifest,
            &mut bin_mut,
            &nz[..1],
            &nz[..1],
            1,
            StageBSolveConfig::default(),
            &prog,
        )
        .unwrap();
        assert_eq!(out_short.stat_bytes.len(), PROJ_STAT_BYTES_ULTRA);
        assert_eq!(*cb_calls.lock().unwrap(), 1);
        assert!(
            solve_stage_b_backbone_with_progress(
                &manifest,
                &mut bin_mut,
                &nz[..8],
                &nz[..8],
                8,
                StageBSolveConfig::default(),
                &prog,
            )
            .is_err()
        );

        let n_smoke = 512_usize;
        let dry_smoke: Vec<[f32; 2]> = (0..n_smoke)
            .map(|t| {
                let s = 0.25 * (std::f32::consts::TAU * 310.0 * (t as f32) / 48_000.0).sin();
                [s, s]
            })
            .collect();
        let wet_smoke: Vec<[f32; 2]> = dry_smoke
            .iter()
            .map(|&[l, r]| [0.65 * l, 0.65 * r])
            .collect();
        let mut full_bin = initialize_backbone_dnam_bin_if_needed(None).unwrap();
        let out_full = solve_stage_b_backbone_with_pass1(
            &manifest,
            &mut full_bin,
            &dry_smoke,
            &wet_smoke,
            StageBBackboneSpec {
                active_frames_hint: n_smoke,
                config: StageBSolveConfig {
                    gram_frame_stride: 1,
                    preserve_existing_backbone: false,
                    quality_mode: SolverQualityMode::ThresholdStop {
                        target_slack_milli_db: 0,
                        max_polish_iters: 2,
                    },
                    backend_preference: ComputeBackendPreference::Cpu,
                    rep_profiles: None,
                    spectral_control_pivot_hz: None,
                    finalize_pass5: true,
                },
                precomputed_pass1: None,
                contrastive_stems: vec![ContrastiveStemAudio {
                    wet_lr: dry_smoke.iter().map(|&[l, r]| [0.5 * l, 0.5 * r]).collect(),
                }],
                star_regime_offsets: None,
            },
            &TrainerProgressHandle::default(),
        )
        .unwrap();
        assert_eq!(out_full.stat_bytes.len(), PROJ_STAT_BYTES_ULTRA);
    }
}
