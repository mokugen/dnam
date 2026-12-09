#![forbid(unsafe_code)]
//! Stage B (`Joint 4-Tier SONA Backbone` & `256-D` `uplo='U'` `STAT` Contraction, `solver::stage_b_backbone`).
//!
//! Canonical Reference: `docs/specs/training/webgpu_and_varpro_solver.md` (`ref[train.pipeline.backbone-trajectory-opt]`).

pub mod contrastive_stems;
mod eval_cert;
mod mono_symmetry;
pub(crate) mod spectral_bus;
mod stat_helpers;
mod warm_start;

pub use contrastive_stems::ContrastiveStemAudio;
use dnam_engine::schema::DnamError;
use dnam_train::perceptual::UattRepeatabilityBaseline;
use dnam_train::solver::StereoTrainingPairs;
use dnam_train::solver::pass2_opt::{
    ContrastiveStemsSpec, run_pass2_continuous_with_repeatability,
    run_pass2d_joint_ste_qat_with_repeatability,
};
use dnam_train::solver::pass3_varpro::cond_metric::ultra_weights_changed;
use dnam_train::solver::pass3_varpro::patch_model_readouts_weighted_cholesky_with_options;
use dnam_train::{
    Pass1ProbeResult, Pass5EmitConfig, WeightedReadoutStem, decode_dnam_bin_to_model,
    run_pass1_probe, run_pass5_emit_and_certify_with_repeatability,
};
use dnam_vm::Tier;
use dnam_vm::bin::{DNBN_FLAG_STEREO_OUT, DnamBinView};
use eval_cert::{
    eval_all_four_tier_fast_cert_at_rate, eval_all_four_tier_phase_lock_db_at_rate,
    pass3_varpro_options_from_profiles, patch_readout_options_from_profiles,
};
use stat_helpers::{
    build_stereo_buffers, elapsed_ms_since, emit_stage_b_milestone, map_stage_err, now_ms_token,
    select_pass2_config, validate_ultra_dnam_bin,
};
pub use stat_helpers::{compute_v3_stat_chunk_bytes, serialize_v3_stat_chunk_ultra};
use warm_start::{
    ContractedStatBundle, Pass3WarmStartGate, StatContractionInput, contract_stat_from_dnam_bin,
};

use crate::proj::schema::DnamProjManifest;
use crate::proj::verify_dnam_bin_zero_dc;
use crate::solver::progress::telemetry::VisualProbeAnchor;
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
    /// Optional lossless empirical `R = 3` repeatability baseline propagated to Pass-2 UATT loss.
    pub repeatability_baseline: Option<UattRepeatabilityBaseline>,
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
            repeatability_baseline: None,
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
        repeatability_baseline,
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
    let sr_hz = f64::from(manifest.base.sample_rate_train_hz.max(8_000));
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
    let mut stat_bundle_opt: Option<ContractedStatBundle> = None;
    if fit_samples > warmup + 1 {
        let (in_l, in_r, tgt_l, tgt_r) =
            build_stereo_buffers(dry_lr, wet_lr, mono_out, dual_in, fit_samples);
        let mut anchor = if progress.is_active() {
            let wet_l_f32: Vec<f32> = wet_lr[..fit_samples].iter().map(|lr| lr[0]).collect();
            VisualProbeAnchor::from_stereo_probe(&wet_l_f32, warmup, sr_hz)
        } else {
            None
        };
        let derived_baseline = repeatability_baseline.or_else(|| {
            config.rep_profiles.map(|profs| {
                crate::metrics::TargetRepeatabilityProfile::combine_profiles_to_uatt_baseline(
                    profs, mono_out, sr_hz,
                )
            })
        });

        if config.preserve_existing_backbone && has_populated_v3_backbone(dnam_bin) {
            let init_certs = eval_all_four_tier_fast_cert_at_rate(
                dnam_bin,
                mono_out,
                dual_in,
                &dry_lr[..eval_len],
                &wet_lr[..eval_len],
                sr_hz,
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
                run_pass1_probe(&in_l, &in_r, &tgt_l, &tgt_r, sr_hz, 128, 32)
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
            let mut pass2_cfg =
                select_pass2_config(config.quality_mode, sr_hz, warmup, !dual_in, !mono_out);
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
            let p2c_rep = if stem_buffers.is_empty() {
                run_pass2_continuous_with_repeatability(
                    &runner,
                    &mut model,
                    &pairs,
                    None,
                    derived_baseline.as_ref(),
                    None,
                    pass2_cfg,
                    None,
                )
                .map_err(map_stage_err)?
            } else {
                let contrastive_pairs =
                    contrastive_stems::borrow_contrastive_stem_pairs(&stem_buffers, &in_l, &in_r);
                let regime2_range = star_regime_offsets
                    .filter(|&(r2, r3)| r2 < r3 && r3 <= active_samples && r3 - r2 >= 256);
                run_pass2_continuous_with_repeatability(
                    &runner,
                    &mut model,
                    &pairs,
                    None,
                    derived_baseline.as_ref(),
                    Some(ContrastiveStemsSpec {
                        stems: &contrastive_pairs,
                        regime2_range,
                    }),
                    pass2_cfg,
                    None,
                )
                .map_err(map_stage_err)?
            };
            let mut p2c_anchor = p2c_rep.control_leverage_anchor;
            let spectral_applied = if let Some(pivot_hz) = config.spectral_control_pivot_hz {
                spectral_bus::try_apply_spectral_control_bus_pass3_with_repeatability(
                    &runner,
                    &mut model,
                    &pairs,
                    warmup,
                    spectral_bus::SpectralBusRepeatabilityOpts {
                        pivot_hz,
                        skip_spectral_refine: fast_threshold_stop,
                        repeatability: derived_baseline.as_ref(),
                        single_input: pass2_cfg.single_input,
                        is_stereo: pass2_cfg.is_stereo,
                        control_leverage_anchor: p2c_anchor.as_mut(),
                    },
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
                let gate = Pass3WarmStartGate {
                    runner: &runner,
                    pairs,
                    warmup,
                    repeatability: derived_baseline.as_ref(),
                    single_input: pass2_cfg.single_input,
                    is_stereo: pass2_cfg.is_stereo,
                    fast_threshold_stop,
                    active_quads: pass2_cfg.active_quads,
                    control_leverage_anchor: p2c_anchor.as_ref(),
                };
                let _ = gate.apply(&mut model, pass3_opts)?;
            }
            if !fast_threshold_stop && pass2_cfg.qat_polish_steps > 0 {
                pass2_cfg.control_leverage_anchor = p2c_anchor;
                run_pass2d_joint_ste_qat_with_repeatability(
                    &runner,
                    &mut model,
                    &pairs,
                    None,
                    derived_baseline.as_ref(),
                    pass2_cfg,
                    None,
                )
                .map_err(map_stage_err)?;
            }
            emit_stage_b_milestone(progress, &model, dry_lr, &mut anchor, 900, 2);

            *dnam_bin = encode_with_preserved_controls(&mut model, dnam_bin, mono_out, dual_in)?;
            verify_dnam_bin_zero_dc(dnam_bin)?;
        }

        let stat_input = StatContractionInput {
            mono_out,
            dual_in,
            dry_lr,
            wet_lr,
            active_samples,
            warmup,
            stride: config.gram_frame_stride,
        };
        let mut stat_bundle = contract_stat_from_dnam_bin(&runner, dnam_bin, stat_input)?;

        if config.finalize_pass5 && eval_len > eval_warmup + 8 {
            let prev_stereo = DnamBinView::parse(dnam_bin).ok().map_or(!mono_out, |v| {
                (v.header.flags.get() & DNBN_FLAG_STEREO_OUT) != 0
            });
            let (eval_in_l, eval_in_r, eval_tgt_l, eval_tgt_r) =
                build_stereo_buffers(dry_lr, wet_lr, mono_out, dual_in, eval_len);
            let eval_pairs = StereoTrainingPairs {
                in_l: &eval_in_l,
                in_r: &eval_in_r,
                target_l: &eval_tgt_l,
                target_r: &eval_tgt_r,
            };
            let mut p5_model = Box::new(decode_dnam_bin_to_model(dnam_bin).map_err(map_stage_err)?);
            let pre_p5_model = p5_model.clone();
            if mono_out && !dual_in {
                mono_symmetry::symmetrize_mono_model_readouts(&mut p5_model);
            }
            let emit_cfg = Pass5EmitConfig {
                stereo_out: prev_stereo,
                single_input: !dual_in && !prev_stereo,
                calibrate_lufs_trims: true,
                skip_monotone_repair: fast_threshold_stop,
                ..Default::default()
            };
            let p5_res = run_pass5_emit_and_certify_with_repeatability(
                &mut p5_model,
                &eval_pairs,
                eval_warmup,
                emit_cfg,
                Some(stat_bundle.stat_gram_digest),
                derived_baseline.as_ref(),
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
                    let mut re_p5_model =
                        Box::new(decode_dnam_bin_to_model(dnam_bin).map_err(map_stage_err)?);
                    let re_cfg = Pass5EmitConfig {
                        calibrate_lufs_trims: false,
                        skip_monotone_repair: fast_threshold_stop,
                        ..emit_cfg
                    };
                    let re_p5_res = run_pass5_emit_and_certify_with_repeatability(
                        &mut re_p5_model,
                        &eval_pairs,
                        eval_warmup,
                        re_cfg,
                        Some(stat_bundle.stat_gram_digest),
                        derived_baseline.as_ref(),
                    )
                    .map_err(map_stage_err)?;
                    *dnam_bin = re_p5_res.dnam_bin;
                    verify_dnam_bin_zero_dc(dnam_bin)?;
                    Some(core::array::from_fn(|t| {
                        re_p5_res.tier_reports[t].phase_lock_db as f32
                    }))
                } else {
                    None
                }
            } else {
                None
            };
            if p5_res.head_gain_scale != 1.0
                || mono_phase_lock_opt.is_some()
                || ultra_weights_changed(&pre_p5_model, &p5_model)
            {
                stat_bundle = contract_stat_from_dnam_bin(&runner, dnam_bin, stat_input)?;
            }
            pass5_phase_lock_opt = Some(mono_phase_lock_opt.unwrap_or_else(|| {
                core::array::from_fn(|t| p5_res.tier_reports[t].phase_lock_db as f32)
            }));
        }
        stat_bundle_opt = Some(stat_bundle);
    }

    let prefix_phase_lock_db = if let Some(pl) = pass5_phase_lock_opt {
        pl
    } else {
        eval_all_four_tier_phase_lock_db_at_rate(
            dnam_bin,
            mono_out,
            dual_in,
            &dry_lr[..eval_len],
            &wet_lr[..eval_len],
            sr_hz,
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

    let stat_bundle = match stat_bundle_opt {
        Some(bundle) => bundle,
        None => contract_stat_from_dnam_bin(
            &runner,
            dnam_bin,
            StatContractionInput {
                mono_out,
                dual_in,
                dry_lr,
                wet_lr,
                active_samples,
                warmup,
                stride: config.gram_frame_stride,
            },
        )?,
    };

    Ok(StageBOutputs {
        elapsed_ms: elapsed_ms_since(timer),
        stat_bytes: stat_bundle.stat_bytes,
        packed_gram_256: stat_bundle.packed_gram_256,
        cross_256: stat_bundle.cross_256,
        prefix_phase_lock_db,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::proj::PROJ_STAT_BYTES_ULTRA;
    use crate::proj::capsules::verify_proj_stat_uplo_u;
    use crate::proj::vault::initialize_backbone_dnam_bin_if_needed;
    use dnam_train::{Pass5EmitConfig, encode_model_to_dnam_bin, uplo_u_packed_len};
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

        let full_cfg = select_pass2_config(
            SolverQualityMode::BestUntilDiminishingReturns,
            48_000.0,
            64,
            false,
            true,
        );
        assert!(full_cfg.max_epochs >= 2);
        assert!(!full_cfg.single_input && full_cfg.is_stereo);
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
                repeatability_baseline: None,
            },
            &TrainerProgressHandle::default(),
        )
        .unwrap();
        assert_eq!(out_full.stat_bytes.len(), PROJ_STAT_BYTES_ULTRA);
    }
}
