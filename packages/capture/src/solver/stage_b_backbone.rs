#![forbid(unsafe_code)]
//! Stage B (`Constructive Strip Booster`, `Anchor Co-Training`, and Block-Triangular `STAT`,
//! `solver::stage_b_backbone`).
//!
//! Delegates all mathematical system identification cleanly onto `dnam-train`:
//! - `< 5 ms` ERB Vector Fitting + Zone/ERB `VarPro` + Constructive Wire-Snapped
//!   `[1, 2, 4, 8]` Strip Booster + Block-Triangular `STAT` (`ADR-0030`).
//! - Anchor Co-Training (`{ReferencePivot} U K_anchor` when `P >= 1` and off-center stems are
//!   present) before locking `Arena 0`.
//!
//! Canonical Reference: `docs/specs/training/webgpu_and_varpro_solver.md`
//! (`ref[train.pipeline.backbone-trajectory-opt]`, `ref[train.pipeline.joint-qat-monotone-and-stat]`).

pub mod contrastive_stems;
pub(crate) mod eval_cert;
mod seed_handoff;
mod stat_helpers;

pub use contrastive_stems::ContrastiveStemAudio;
use dnam_engine::schema::DnamError;
use dnam_train::perceptual::UattRepeatabilityBaseline;
use dnam_train::{
    AfarsControlMeta, AfarsControlStem, BlaStimulusFraming, CircuitUnionBoardConfig,
    SeriesBoardConstraints, SonaV5EvalConfig, apply_block_triangular_stat_to_model,
    build_simo_circuit_union_board, contract_v5_stat_from_basis, decode_dnam_bin_to_v5_model,
    extract_v5_basis_matrix_1x, filter_basis_by_t_reflections, probe_series_board_constraints,
    run_constructive_strip_booster, uplo_u_packed_len,
};
use dnam_vm::SonaVm;
use dnam_vm::Tier;
use dnam_vm::bin::{ControlBusAfarsV5Wire, DnamBinView, strip_dnam_bin_to_tier};
use dnam_vm::math::DefaultMathBackend;
use eval_cert::{eval_all_four_tier_fast_cert_at_rate, is_master_certification_tier};
pub(crate) use eval_cert::{
    eval_all_four_tier_phase_lock_db_at_rate, resolve_mean_phase_coherence,
};
pub(crate) use seed_handoff::{StageBHandoffAudio, populate_stage_b_seed_and_wh_handoff};
pub(crate) use stat_helpers::{
    TRAIN_CORE_PDC_LIVE_2X as V5_TRAIN_PDC_2X, build_bla_stimulus_framing_from_manifest,
    build_stereo_buffers, elapsed_ms_since, emit_stage_b_milestone, map_stage_err, now_ms_token,
    payload_to_ultra_stat_triple, select_booster_config,
    shift_target_right_by_pdc as shift_v5_target_by_pdc, validate_ultra_dnam_bin,
};
use stat_helpers::{TRAIN_CORE_PDC_LIVE_2X, shift_target_right_by_pdc};
pub use stat_helpers::{compute_v3_stat_chunk_bytes, serialize_v3_stat_chunk_ultra};

use crate::proj::PROJ_STAT_BYTES_ULTRA;
use crate::proj::schema::DnamProjManifest;
use crate::proj::verify_dnam_bin_zero_dc;
use crate::solver::progress::telemetry::VisualProbeAnchor;
use crate::solver::progress::{
    TrainerProgressHandle, TrainerProgressSnapshot, TrainingPhase, TrainingStatus,
};
use crate::solver::stage_a_probe::{
    StageAPhysicsSeed, encode_v5_with_preserved_controls, has_populated_v5_backbone,
};
use crate::solver::stage_d_audit::compute_integrated_lufs;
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
    /// Packed upper-triangular `256 × 256` `ReferencePivot` Gram matrix (`32,896` elements).
    pub packed_gram_256: Vec<f64>,
    /// `256 × 2` stereo `ReferencePivot` feature-target cross-correlations.
    pub cross_256: [[f64; 2]; 256],
    /// Post-warmup `[Lite, Full, Pro, Ultra]` `ReferencePivot` `PhaseLock_dB` in dB.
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
    /// When `true`, calibrates inter-tier `<= 0.05 LU` `tier_gain_trim` multipliers at end of Stage B.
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
            finalize_pass5: false,
        }
    }
}

/// Arguments controlling [`solve_stage_b_backbone_with_pass1`].
#[derive(Debug, Clone)]
pub struct StageBBackboneSpec {
    /// Optional non-zero prefix frame limit (`0` = use all aligned frames).
    pub active_frames_hint: usize,
    /// Backbone solve configuration (`gram_frame_stride`, `quality_mode`, etc.).
    pub config: StageBSolveConfig,
    /// Optional precomputed Stage A [`StageAPhysicsSeed`] reused without re-probing.
    pub precomputed_pass1: Option<StageAPhysicsSeed>,
    /// Optional stationary off-center stems for Anchor Co-Training (`P >= 1`).
    pub contrastive_stems: Vec<ContrastiveStemAudio>,
    /// Optional `ReferencePivot` Regime-2 frame range `(start, end)` from `coreset_regime_offsets`.
    pub star_regime_offsets: Option<(usize, usize)>,
    /// Optional lossless empirical `R = 3` repeatability baseline.
    pub repeatability_baseline: Option<UattRepeatabilityBaseline>,
    /// Optional explicit stimulus framing metadata (`period_fft_len`, `sample_range`,
    /// `excited_bins`) for zero-leakage periodic multisine Pass-1 BLA estimation.
    pub bla_framing: Option<BlaStimulusFraming>,
    /// Optional multi-stem series-topology & memory-dynamics constraints probed across all enabled
    /// stems (stationary + sweep) prior to Stage B (`lock_g_di_zero`, `lock_dynamics_dormant`).
    pub series_constraints: Option<SeriesBoardConstraints>,
}

/// Executes Stage B (`Constructive Strip Booster` or white-box preservation) and contracts the
/// canonical `267,264 B` Block-Triangular `uplo='U'` `STAT` chunk (`ref[train.pipeline.backbone-trajectory-opt]`).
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
            finalize_pass5: false,
        },
        &TrainerProgressHandle::default(),
    )
}

/// Variant of [`solve_stage_b_backbone`] accepting [`StageBSolveConfig`] and a
/// [`TrainerProgressHandle`].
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
            bla_framing: None,
            series_constraints: None,
        },
        progress,
    )
}

pub(crate) fn calibrate_inter_tier_lufs_trims_mode_matched(
    model: &mut dnam_train::SonaV5ModelF64,
    prev_dbin: &[u8],
    mono_out: bool,
    dual_in: bool,
    dry_lr: &[[f32; 2]],
    sr_hz: f64,
) -> Result<Vec<u8>, DnamError> {
    let n = dry_lr.len().min(16_384);
    let warmup = canonical_eval_warmup(n).min(n.saturating_sub(1));
    if n <= warmup + 64 {
        return encode_v5_with_preserved_controls(model, prev_dbin, mono_out, dual_in);
    }
    model.tier_gain_trim = [1.0; 4];
    let probe_bin = encode_v5_with_preserved_controls(model, prev_dbin, mono_out, dual_in)?;
    let keep_in_r = dual_in || !mono_out;
    let in_l: Vec<f32> = dry_lr[..n].iter().map(|lr| lr[0]).collect();
    let in_r: Vec<f32> = dry_lr[..n]
        .iter()
        .map(|lr| if keep_in_r { lr[1] } else { lr[0] })
        .collect();
    let mut lufs = [-120.0_f64; 4];
    for (t_idx, &tier) in ALL_TIERS.iter().enumerate() {
        let sliced = strip_dnam_bin_to_tier(&probe_bin, tier).map_err(map_stage_err)?;
        let view = DnamBinView::parse(sliced).map_err(map_stage_err)?;
        let mut vm = SonaVm::<DefaultMathBackend>::from_view_owned(
            &view,
            tier,
            sr_hz as f32,
            is_master_certification_tier(tier),
        )
        .map_err(map_stage_err)?;
        let lat = vm.get_latency_samples();
        let mut pad_l = in_l.clone();
        pad_l.resize(n + lat, 0.0);
        let mut pad_r = in_r.clone();
        pad_r.resize(n + lat, 0.0);
        let (mut ol, mut or) = (vec![0.0_f32; n + lat], vec![0.0_f32; n + lat]);
        vm.process_block(&pad_l, &pad_r, &mut ol, &mut or)
            .map_err(map_stage_err)?;
        let post: Vec<[f32; 2]> = ol[lat + warmup..lat + n]
            .iter()
            .zip(&or[lat + warmup..lat + n])
            .map(|(&l, &r)| [l, if mono_out { l } else { r }])
            .collect();
        lufs[t_idx] = compute_integrated_lufs(&post, sr_hz.round() as u32);
    }
    if lufs[3] > -100.0 {
        for t in 0..3 {
            if lufs[t] > -100.0 {
                let delta_lu = (lufs[3] - lufs[t]).clamp(-12.0, 12.0);
                model.tier_gain_trim[t] = 10.0_f64.powf(delta_lu / 20.0).clamp(0.0625, 16.0);
            }
        }
    }
    encode_v5_with_preserved_controls(model, prev_dbin, mono_out, dual_in)
}

/// Selects the contiguous `fit_samples`-wide window within `dry_lr[..active_samples]` that
/// maximizes broadband excitation (`rms * hf_diff_energy_ratio`) so sub-windowed fast fits lift
/// broadband segments instead of narrowband low-frequency openings, while keeping `start = 0`
/// (exact zero-onset causal state) whenever the opening window is already broadband (`REQ-1.6`).
pub(crate) fn select_broadband_fit_window_start(
    dry_lr: &[[f32; 2]],
    active_samples: usize,
    fit_samples: usize,
) -> usize {
    if active_samples <= fit_samples || fit_samples < 256 {
        return 0;
    }
    let window_score = |start: usize| -> f64 {
        let end = (start + fit_samples).min(active_samples);
        if end - start < fit_samples {
            return -1.0;
        }
        let mut e_sig = 0.0_f64;
        let mut e_diff = 0.0_f64;
        let mut prev = 0.5 * (f64::from(dry_lr[start][0]) + f64::from(dry_lr[start][1]));
        for lr in &dry_lr[start + 1..end] {
            let x = 0.5 * (f64::from(lr[0]) + f64::from(lr[1]));
            let d = x - prev;
            e_sig += x * x;
            e_diff += d * d;
            prev = x;
        }
        let n_f = (fit_samples - 1) as f64;
        let rms = (e_sig / n_f).sqrt();
        let hf_ratio = e_diff / (e_sig + 1.0e-12);
        rms * hf_ratio
    };

    let score_0 = window_score(0);
    let step = (fit_samples / 2).max(1);
    let mut best_start = 0_usize;
    let mut best_score = score_0;
    let mut start = step;
    while start + fit_samples <= active_samples {
        let score = window_score(start);
        if score > best_score {
            best_score = score;
            best_start = start;
        }
        if start + fit_samples == active_samples {
            break;
        }
        start = (start + step).min(active_samples - fit_samples);
    }
    if score_0 >= 0.5 * best_score {
        0
    } else {
        best_start
    }
}

/// Variant of [`solve_stage_b_backbone_with_progress`] accepting [`StageBBackboneSpec`] (with an
/// optional Stage A [`StageAPhysicsSeed`]).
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
        repeatability_baseline: _,
        bla_framing,
        series_constraints,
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
    let zero_polish_stop = matches!(
        config.quality_mode,
        SolverQualityMode::ThresholdStop {
            max_polish_iters: 0,
            ..
        }
    );
    let fast_threshold_stop = matches!(
        config.quality_mode,
        SolverQualityMode::ThresholdStop {
            max_polish_iters, ..
        } if max_polish_iters <= 1
    );
    // Cover all four Schoukens regimes (`R1 + R2 + R3 + R4`) on full-convergence Stage B solves
    // so `R3` log-chirp/tritone-IMD and `R4` two-tone modulation bursts directly supervise
    // `am_rough_db`, `fm_vib_cents`, and `spin_2d_db`, while keeping fast/zero-polish lanes short.
    let fit_samples = if zero_polish_stop {
        active_samples.min(3_072)
    } else if fast_threshold_stop {
        active_samples.min(12_288)
    } else if let Some((_, r2_end)) = star_regime_offsets
        && r2_end >= 48_000
    {
        active_samples.min(r2_end.saturating_add(48_000).min(120_000))
    } else {
        active_samples.min(96_000)
    };
    let fit_start = if contrastive_stems.is_empty() && active_samples > fit_samples {
        select_broadband_fit_window_start(dry_lr, active_samples, fit_samples)
    } else {
        0
    };
    let warmup = canonical_eval_warmup(fit_samples).min(fit_samples.saturating_sub(1));

    if fit_samples <= warmup + 1 {
        let stat_bytes = vec![0_u8; PROJ_STAT_BYTES_ULTRA];
        return Ok(StageBOutputs {
            elapsed_ms: elapsed_ms_since(timer),
            stat_bytes,
            packed_gram_256: vec![0.0_f64; uplo_u_packed_len(256)],
            cross_256: [[0.0_f64; 2]; 256],
            prefix_phase_lock_db: [0.0; 4],
        });
    }

    let (in_l, in_r, tgt_l_phys, tgt_r_phys) = build_stereo_buffers(
        &dry_lr[fit_start..],
        &wet_lr[fit_start..],
        mono_out,
        dual_in,
        fit_samples,
    );
    let tgt_l = shift_target_right_by_pdc(&tgt_l_phys, TRAIN_CORE_PDC_LIVE_2X);
    let tgt_r = shift_target_right_by_pdc(&tgt_r_phys, TRAIN_CORE_PDC_LIVE_2X);
    let warmup_train = (warmup + TRAIN_CORE_PDC_LIVE_2X).min(fit_samples.saturating_sub(1));
    let mut anchor = if progress.is_active() {
        let wet_l_f32: Vec<f32> = wet_lr[..fit_samples].iter().map(|lr| lr[0]).collect();
        VisualProbeAnchor::from_stereo_probe(&wet_l_f32, warmup, sr_hz)
    } else {
        None
    };

    let stat_payload = if config.preserve_existing_backbone && has_populated_v5_backbone(dnam_bin) {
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

        let mut existing = decode_dnam_bin_to_v5_model(dnam_bin).map_err(map_stage_err)?;
        let os = existing.oversample_factor.clamp(1, 2);
        let pdc = if os >= 2 { TRAIN_CORE_PDC_LIVE_2X } else { 0 };
        let tgt_l_ex = shift_target_right_by_pdc(&tgt_l_phys, pdc);
        let tgt_r_ex = shift_target_right_by_pdc(&tgt_r_phys, pdc);
        let eval_cfg = SonaV5EvalConfig {
            tier: Tier::Ultra,
            sample_rate_hz: sr_hz,
            oversample_factor: os,
            ..SonaV5EvalConfig::default()
        };
        let phi = extract_v5_basis_matrix_1x(&existing, &in_l, &in_r, &eval_cfg)
            .map_err(map_stage_err)?;
        let psi = filter_basis_by_t_reflections(&phi, &existing, &eval_cfg);
        let payload = contract_v5_stat_from_basis(
            &psi,
            &tgt_l_ex,
            &tgt_r_ex,
            (warmup + pdc).min(fit_samples.saturating_sub(1)),
            Some(&runner),
        )
        .map_err(map_stage_err)?;
        if !ultra_clear {
            let _ =
                apply_block_triangular_stat_to_model(&mut existing, &payload, Tier::Ultra, 1e-6)
                    .map_err(map_stage_err)?;
            *dnam_bin =
                encode_v5_with_preserved_controls(&mut existing, dnam_bin, mono_out, dual_in)?;
            verify_dnam_bin_zero_dc(dnam_bin)?;
        }
        payload
    } else {
        let mean_gamma = resolve_mean_phase_coherence(config.rep_profiles, mono_out);
        let mut booster_cfg = select_booster_config(
            config.quality_mode,
            sr_hz,
            warmup_train,
            !mono_out,
            mean_gamma,
        );
        if !manifest.base.controls_schema.is_empty()
            && let Ok(descs) = manifest.base.compile_clamp_descriptors()
        {
            let wire_descs: Vec<_> = descs.iter().map(|d| d.to_wire()).collect();
            booster_cfg.controls = wire_descs.clone();
            let resolved_sc = series_constraints.unwrap_or_else(|| {
                let meta = AfarsControlMeta::from_descriptors(&wire_descs);
                let mut stems = Vec::with_capacity(1 + contrastive_stems.len());
                stems.push(AfarsControlStem {
                    stem_index: 0,
                    is_reference_pivot: true,
                    is_sweep: false,
                    enabled: true,
                    stem_weight: 1.0,
                    switch_opts: [0; 16],
                    u_norm: [0.0; 16],
                    dry_l: &in_l,
                    dry_r: &in_r,
                    target_l: &tgt_l_phys,
                    target_r: &tgt_r_phys,
                    sweep_windows: &[],
                    freeze_hold_window: None,
                });
                let off = contrastive_stems::prepare_contrastive_stem_buffers(
                    &contrastive_stems,
                    mono_out,
                    fit_samples,
                    warmup.min(fit_samples / 4),
                );
                for (i, b) in off.iter().enumerate() {
                    let nb = b.len.min(in_l.len());
                    stems.push(AfarsControlStem {
                        stem_index: (i + 1) as u16,
                        is_reference_pivot: false,
                        is_sweep: false,
                        enabled: true,
                        stem_weight: 1.0,
                        switch_opts: [0; 16],
                        u_norm: [0.0; 16],
                        dry_l: &in_l[..nb],
                        dry_r: &in_r[..nb],
                        target_l: &b.target_l[..nb],
                        target_r: &b.target_r[..nb],
                        sweep_windows: &[],
                        freeze_hold_window: None,
                    });
                }
                probe_series_board_constraints(&stems, &meta, sr_hz, !mono_out, 0)
            });
            booster_cfg.lock_g_di_zero = resolved_sc.lock_g_di_zero;
            booster_cfg.lock_dynamics_dormant = resolved_sc.lock_dynamics_dormant;
        }
        populate_stage_b_seed_and_wh_handoff(
            &mut booster_cfg,
            manifest,
            &StageBHandoffAudio {
                dry_lr,
                wet_lr,
                active_samples,
                fit_start,
                fit_samples,
            },
            precomputed_pass1.as_ref(),
            &contrastive_stems,
            bla_framing.as_ref(),
        );
        if !manifest.base.controls_schema.is_empty() && !contrastive_stems.is_empty() {
            booster_cfg.multi_rhs_stems = contrastive_stems::select_diverse_multi_rhs_stems(
                &contrastive_stems::MultiRhsSelectionInput {
                    dry_l: &in_l,
                    dry_r: &in_r,
                    pivot_l_phys: &tgt_l_phys,
                    pivot_r_phys: &tgt_r_phys,
                    sample_rate_hz: sr_hz,
                    mono_out,
                    fit_start,
                    fit_samples,
                    warmup,
                    pdc_samples: TRAIN_CORE_PDC_LIVE_2X,
                },
                &contrastive_stems,
            );
        }
        if !fast_threshold_stop && !zero_polish_stop && eval_len >= 512 {
            let (cl, cr, ctl_phys, ctr_phys) =
                build_stereo_buffers(dry_lr, wet_lr, mono_out, dual_in, eval_len);
            let ctl = shift_target_right_by_pdc(&ctl_phys, TRAIN_CORE_PDC_LIVE_2X);
            let ctr = shift_target_right_by_pdc(&ctr_phys, TRAIN_CORE_PDC_LIVE_2X);
            booster_cfg.cert_coreset_audio = Some(Box::new([cl, cr, ctl, ctr]));
        }
        if let Some(ref seed) = precomputed_pass1 {
            emit_stage_b_milestone(progress, &seed.model, dry_lr, &mut anchor, 180, 1);
        }

        let mut boosted = run_constructive_strip_booster(
            &in_l,
            &in_r,
            &tgt_l,
            &tgt_r,
            &booster_cfg,
            Some(&runner),
        )
        .map_err(map_stage_err)?;
        emit_stage_b_milestone(progress, &boosted.model, dry_lr, &mut anchor, 680, 2);

        // If `P >= 1` and stationary off-center stems exist, prepare the SIMO Circuit-Union board
        // (`Theta_board`): wake dormant off-center operators, seed `Strip 0` `w_ro_head[0..8]` via
        // `R_s^2`-weighted SVD + tap-mode-orthogonal complement, and activate resting `AFARS`
        // (`0-ULP` transparent at `ReferencePivot`; `ADR-0030`).
        if !manifest.base.controls_schema.is_empty()
            && !contrastive_stems.is_empty()
            && let Ok(descs) = manifest.base.compile_clamp_descriptors()
        {
            let wire_descs: Vec<_> = descs.iter().map(|d| d.to_wire()).collect();
            let meta = AfarsControlMeta::from_descriptors(&wire_descs);
            boosted.model.controls = wire_descs;
            let anchor_len = if fast_threshold_stop {
                fit_samples.min(2_048)
            } else {
                fit_samples.min(4_096)
            };
            let off_bufs = contrastive_stems::prepare_contrastive_stem_buffers(
                &contrastive_stems,
                mono_out,
                anchor_len,
                warmup.min(anchor_len / 4),
            );
            if !off_bufs.is_empty() {
                let shifted_off: Vec<(Vec<f64>, Vec<f64>)> = off_bufs
                    .iter()
                    .map(|b| {
                        let n_b = b.len.min(anchor_len);
                        (
                            shift_target_right_by_pdc(&b.target_l[..n_b], TRAIN_CORE_PDC_LIVE_2X),
                            shift_target_right_by_pdc(&b.target_r[..n_b], TRAIN_CORE_PDC_LIVE_2X),
                        )
                    })
                    .collect();
                let to_norm_and_sw = |phys: &[f64]| -> ([u8; 16], [f32; 16]) {
                    let mut sw = meta.default_switch_opts;
                    let mut u = meta.default_u_norm;
                    let p = descs.len().min(16);
                    let mut phys_f32 = [0.0_f32; 16];
                    for c in 0..p {
                        phys_f32[c] = phys.get(c).copied().unwrap_or(0.0) as f32;
                    }
                    let mut clamped_out = [0.0_f32; 16];
                    let mut norm_out = [0.0_f32; 16];
                    dnam_vm::control::ControlClampDescriptor::clamp_and_normalize_all(
                        &descs[..p],
                        p,
                        &phys_f32[..p],
                        &mut clamped_out[..p],
                        &mut norm_out[..p],
                        &mut sw[..p],
                    );
                    for c in 0..p {
                        if !meta.is_switch(c) {
                            u[c] = norm_out[c].clamp(-1.0, 1.0);
                        }
                    }
                    (sw, u)
                };
                let mut stems = Vec::with_capacity(1 + off_bufs.len());
                stems.push(AfarsControlStem {
                    stem_index: 0,
                    is_reference_pivot: true,
                    is_sweep: false,
                    enabled: true,
                    stem_weight: 1.0,
                    switch_opts: meta.default_switch_opts,
                    u_norm: meta.default_u_norm,
                    dry_l: &in_l[..anchor_len],
                    dry_r: &in_r[..anchor_len],
                    target_l: &tgt_l[..anchor_len],
                    target_r: &tgt_r[..anchor_len],
                    sweep_windows: &[],
                    freeze_hold_window: None,
                });
                for (idx, (buf, (st_l, st_r))) in off_bufs.iter().zip(&shifted_off).enumerate() {
                    let n_b = st_l.len();
                    let (sw, u) = to_norm_and_sw(&buf.phys_controls);
                    stems.push(AfarsControlStem {
                        stem_index: (idx + 1) as u16,
                        is_reference_pivot: false,
                        is_sweep: false,
                        enabled: true,
                        stem_weight: 1.0,
                        switch_opts: sw,
                        u_norm: u,
                        dry_l: &in_l[..n_b],
                        dry_r: &in_r[..n_b],
                        target_l: st_l,
                        target_r: st_r,
                        sweep_windows: &[],
                        freeze_hold_window: None,
                    });
                }
                if let Ok(board_res) = build_simo_circuit_union_board(
                    Some(&boosted.model),
                    &stems,
                    &meta,
                    CircuitUnionBoardConfig {
                        tier: Tier::Lite,
                        sample_rate_hz: sr_hz,
                        oversample_factor: 2,
                        warmup_frames: warmup.min(anchor_len / 4),
                        is_stereo: !mono_out,
                        target_pdc_samples: TRAIN_CORE_PDC_LIVE_2X,
                        ..CircuitUnionBoardConfig::default()
                    },
                ) {
                    // Adopt `R_s^2`-weighted SVD `w_ro_head[0..8]` and active resting `AFARS`
                    // while keeping locked Stage-B ReferencePivot strips 0-ULP invariant (`z_head == 0`).
                    boosted.model.strips[0].w_ro_head = board_res.board_model.strips[0].w_ro_head;
                    *boosted.model.control_bus = ControlBusAfarsV5Wire::active_empty();
                    boosted.model.control_bus.hdr.switch_ctrl_mask =
                        zerocopy::byteorder::little_endian::U16::new(meta.switch_ctrl_mask);
                    boosted.model.control_bus.hdr.default_switch_opts = meta.default_switch_opts;
                }
            }
        }

        let encoded = if config.finalize_pass5 {
            calibrate_inter_tier_lufs_trims_mode_matched(
                &mut boosted.model,
                dnam_bin,
                mono_out,
                dual_in,
                &dry_lr[..eval_len],
                sr_hz,
            )?
        } else {
            encode_v5_with_preserved_controls(&mut boosted.model, dnam_bin, mono_out, dual_in)?
        };
        *dnam_bin = encoded;
        verify_dnam_bin_zero_dc(dnam_bin)?;
        emit_stage_b_milestone(progress, &boosted.model, dry_lr, &mut anchor, 920, 3);
        boosted.stat_payload
    };

    let (stat_bytes, packed_gram_256, cross_256) = payload_to_ultra_stat_triple(&stat_payload)?;
    let eval_cap = if fast_threshold_stop {
        eval_len.min(16_384)
    } else {
        eval_len
    };
    let prefix_phase_lock_db = eval_all_four_tier_phase_lock_db_at_rate(
        dnam_bin,
        mono_out,
        dual_in,
        &dry_lr[..eval_cap],
        &wet_lr[..eval_cap],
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

    #[test]
    fn test_stage_b_constructive_booster_and_block_triangular_stat() {
        let mut manifest = DnamProjManifest::default_reference();
        manifest.base.io_config.output_mode = "mono".into();
        let mut dnam_bin = initialize_backbone_dnam_bin_if_needed(None).expect("neutral");

        let n = 4_096_usize;
        let dry: Vec<[f32; 2]> = (0..n)
            .map(|i| {
                let t = (i as f32) / 48_000.0;
                let s = 0.25 * (core::f32::consts::TAU * 180.0 * t).sin()
                    + 0.18 * (core::f32::consts::TAU * 740.0 * t).cos()
                    + 0.12 * (core::f32::consts::TAU * 2_100.0 * t).sin();
                [s, s]
            })
            .collect();
        let wet: Vec<[f32; 2]> = dry
            .iter()
            .map(|&[l, _]| {
                let y = (1.6 * l).tanh() * 0.7;
                [y, y]
            })
            .collect();

        let out = solve_stage_b_backbone_with_progress(
            &manifest,
            &mut dnam_bin,
            &dry,
            &wet,
            n,
            StageBSolveConfig {
                quality_mode: SolverQualityMode::ThresholdStop {
                    target_slack_milli_db: 0,
                    max_polish_iters: 1,
                },
                backend_preference: ComputeBackendPreference::Cpu,
                finalize_pass5: true,
                ..StageBSolveConfig::default()
            },
            &TrainerProgressHandle::default(),
        )
        .expect("stage b succeeds");
        assert_eq!(out.stat_bytes.len(), PROJ_STAT_BYTES_ULTRA);
        assert!(out.prefix_phase_lock_db.iter().all(|v| v.is_finite()));
        assert!(DnamBinView::parse(&dnam_bin).is_ok());
    }
}
