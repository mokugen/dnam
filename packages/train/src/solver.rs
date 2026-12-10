//! End-to-end 5-pass universal black-box `SONA v4.0` system identification orchestrator
//! (`Phase 1..3 Control Audit` + `Pass 1 Probe` + `Pass 2 WebGPU/CPU Adjoint Trajectory` +
//! `Pass 3 Nested VarPro/Schur` + `Pass 4 CP1/Wiener` + `Pass 5 Certified .dnam-bin Export`).

pub mod model;
pub mod pass1_probe;
pub mod pass2_opt;
pub mod pass3_varpro;
pub mod pass5_emit;
pub mod progress;

pub use model::{
    CoreQuadF64, InterBlockTileF64, KautzPairF64, NUM_CORE_QUADS_ULTRA, NUM_FIR_TAPS_ULTRA,
    NUM_INTER_BLOCK_TILES_ULTRA, NUM_KAUTZ_PAIRS_ULTRA, NUM_TRANSPORT_QUADS_ULTRA, SonaModelF64,
    SonaStageLatentModsF64, StereoTrainingPairs, TierReadoutPrefixF64, TransportQuadF64,
};
pub use pass1_probe::{
    OpPProbeSummary, Pass1PhysicsHint, Pass1ProbeConfig, Pass1ProbeReport, Pass1ProbeResult,
    run_cpu_op_p_probe, run_pass1_probe, run_pass1_probe_with_hint, steiglitz_mcbride_poles,
    synth_kautz_unit_mode,
};
pub use pass2_opt::{
    ContrastiveStemPair, ContrastiveStemsSpec, DIMINISHING_RETURNS_DELTA_DB, OpNPreGrads,
    Pass2OptConfig, Pass2OptReport, eval_kautz_modal_and_adjoint, eval_op_n_pre_and_adjoint,
    eval_op_t_transport_and_adjoint, generate_generic_sobol_seeds,
    run_pass2_continuous_with_repeatability, run_pass2_optimize,
    run_pass2_optimize_with_contrastive, run_pass2_optimize_with_noise,
    run_pass2_optimize_with_repeatability, run_pass2d_joint_ste_qat_with_repeatability,
};
pub use pass3_varpro::{
    HostFirLinearBasis, Pass3VarProOptions, Pass3VarProReport, WeightedReadoutStem,
    extract_stat_256d_gram, patch_model_readouts_weighted_cholesky, run_pass3_varpro_readout,
    run_pass3_varpro_readout_with_options,
};
pub use pass5_emit::{
    MAX_INTER_TIER_LU_DRIFT, Pass5EmitConfig, Pass5EmitResult, compute_itu_bs1770_lufs,
    decode_dnam_bin_to_model, encode_model_to_dnam_bin, run_pass5_emit_and_certify,
    run_pass5_emit_and_certify_with_repeatability,
};
pub use progress::{
    AtomicDnprProgress, DNPR_MAGIC, DnprProgressWire, PROGRESS_MAGIC_DNPR, ProgressMetrics,
    TrainingPhase, TrainingStatus, quantize_kautz_pole_q8,
};

use dnam_vm::control::STAGE_TARGET_SLOTS;
use dnam_vm::math::DefaultMathBackend;
use dnam_vm::{SonaVm, Tier};

use crate::control::adjoint::{
    StageTargetSolveConfig, StageTargetSolveInput, solve_point_stage_targets_adjoint,
};
use crate::control::clamp::{
    ControlSpec, Phase1ClampOutput, StageStabilityConstraint, audit_phase1_controls,
};
use crate::control::cp1::{
    Cp1ControlSample, Cp1FitConfig, Cp1WireBundle, fit_and_pack_cp1_audited,
};
use crate::control::stability::StageTargetBounds;
use crate::control::wiener::{FourBandTptBank, solve_two_pass_four_band_wiener};
use crate::error::TrainError;
use crate::perceptual::loss::UattLossWeights;
use crate::perceptual::{UattCertTargetCache, project_36erb_to_dnpr_q20_i8};
use crate::runner::TrainRunner;
use pass3_varpro::cond_metric::{
    NestedUattEvalConfig, compute_model_stat_digest, eval_nested_uatt_scores_db, macro_capsule_len,
    max_tier_for_quads, should_commit_pass3_warm_start_per_tier, ultra_weights_changed,
};

/// Raw stereo audio capture at one physical control operating point used for Pass-4 Wiener
/// + 32-slot Jacobian extraction (`ref[train.pipeline.control-projection-fit]`).
#[derive(Clone, Debug)]
pub struct ControlAudioStem {
    /// Physical continuous control values matching [`SonaTrainDataset::controls`].
    pub phys_controls: Vec<f32>,
    /// Active discrete switch options matching [`SonaTrainDataset::controls`].
    pub switch_options: Vec<u8>,
    /// Dry Left excitation waveform.
    pub input_l: Vec<f64>,
    /// Dry Right excitation waveform.
    pub input_r: Vec<f64>,
    /// Aligned wet Left target captured at this control point.
    pub target_l: Vec<f64>,
    /// Aligned wet Right target captured at this control point.
    pub target_r: Vec<f64>,
}

/// Full training dataset supplied to [`solve_sona_model`] (zero fixture/brand assumptions).
#[derive(Clone, Debug)]
pub struct SonaTrainDataset {
    /// Sample rate in Hz (`44_100.0..=192_000.0`).
    pub sample_rate_hz: f64,
    /// Pre-roll warmup sample count.
    pub warmup_frames: usize,
    /// Dry stereo reference excitation `(input_l, input_r)`.
    pub input_l: Vec<f64>,
    /// Dry stereo Right channel (`== input_l` for mono-to-stereo / single-in).
    pub input_r: Vec<f64>,
    /// Aligned wet stereo target `(target_l, target_r)` at `StarCenter`.
    pub target_l: Vec<f64>,
    /// Aligned Right wet target at `StarCenter`.
    pub target_r: Vec<f64>,
    /// Parametric control schema specs (`len <= 255`).
    pub controls: Vec<ControlSpec>,
    /// Stability constraint linking control excursions to stage delay/loop limits.
    pub stability_constraint: StageStabilityConstraint,
    /// Multi-control operating points for `CP1` ANOVA/FM + `"CEXT"` dispatch fitting.
    pub control_samples: Vec<Cp1ControlSample>,
    /// Optional raw audio stems at non-center control points for Pass-4 Wiener + Jacobian extraction.
    pub control_audio_stems: Vec<ControlAudioStem>,
    /// Optional pure-binary `"TSYN"` tempo-sync rows.
    pub tsyn_entries: Vec<dnam_vm::bin::TempoSyncEntryWire>,
}

/// Top-level solver pipeline configuration.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SonaSolverConfig {
    /// Early FIR tap capacity (`32 / 48 / 96 / 128`).
    pub max_fir_taps: usize,
    /// Kautz modal pair capacity (`8 / 12 / 24 / 32`).
    pub max_kautz_pairs: usize,
    /// Pass-2 optimization configuration (`BestUntilDiminishingReturns`).
    pub pass2: Pass2OptConfig,
    /// `CP1` regression configuration.
    pub cp1: Cp1FitConfig,
    /// Pass-5 `.dnam-bin` emission and calibration configuration.
    pub pass5: Pass5EmitConfig,
}

impl Default for SonaSolverConfig {
    fn default() -> Self {
        Self {
            max_fir_taps: 128,
            max_kautz_pairs: 32,
            pass2: Pass2OptConfig::default(),
            cp1: Cp1FitConfig::default(),
            pass5: Pass5EmitConfig::default(),
        }
    }
}

/// End-to-end solved SONA v4.0 artifact & diagnostic summary.
#[derive(Clone, Debug)]
pub struct SonaSolveResult {
    /// Final converged and stability-audited model parameters.
    pub model: SonaModelF64,
    /// Phase-1 control clamp audit report & serialized `64 B` descriptors.
    pub phase1_audit: Option<Phase1ClampOutput>,
    /// Fitted `CP1` + `"CEXT"` + `"TSYN"` control bus bundle.
    pub control_bus: Option<Cp1WireBundle>,
    /// Pass-1 universal probe report.
    pub pass1: Pass1ProbeReport,
    /// Pass-2 trajectory optimization report.
    pub pass2: Pass2OptReport,
    /// Pass-3 nested VarPro readout report.
    pub pass3: Pass3VarProReport,
    /// Pass-5 certified `.dnam-bin`, tier strips, LUFS & 4-metric reports.
    pub pass5: Pass5EmitResult,
}

/// Executes the complete 5-pass universal black-box `SONA v4.0` solver on `runner` (`CPU` or `wgpu`).
pub fn solve_sona_model(
    runner: &TrainRunner,
    dataset: &SonaTrainDataset,
    config: &SonaSolverConfig,
    progress: Option<&AtomicDnprProgress>,
) -> Result<SonaSolveResult, TrainError> {
    solve_sona_model_with_pass1(runner, dataset, config, progress, None)
}

/// Executes the complete 5-pass `SONA v4.0` solver reusing an already-computed [`Pass1ProbeResult`]
/// when supplied (Stage A -> Stage B handoff), eliminating duplicate Pass 1 execution
/// (`ref[train.pipeline.physics-probe]`).
pub fn solve_sona_model_with_pass1(
    runner: &TrainRunner,
    dataset: &SonaTrainDataset,
    config: &SonaSolverConfig,
    progress: Option<&AtomicDnprProgress>,
    precomputed_pass1: Option<Pass1ProbeResult>,
) -> Result<SonaSolveResult, TrainError> {
    let n = dataset
        .input_l
        .len()
        .min(dataset.input_r.len())
        .min(dataset.target_l.len())
        .min(dataset.target_r.len());
    let warmup = dataset.warmup_frames.min(n / 4);

    if let Some(p) = progress {
        p.publish_metrics(&ProgressMetrics {
            status: progress::TrainingStatus::Running,
            phase: progress::TrainingPhase::Pass1Probe,
            ..ProgressMetrics::default()
        });
    }

    // Phase 1: `[CLAMP-RANGE]`, `[CLAMP-SWITCH]`, `[CLAMP-STABILITY]` audit.
    let phase1_audit = if dataset.controls.is_empty() {
        None
    } else {
        Some(audit_phase1_controls(
            &dataset.controls,
            &dataset.stability_constraint,
        )?)
    };

    // Pass 1: `< 0.5 ms` CPU `Op-P` probe + Steiglitz-McBride / FIR / Kautz / Op-T init (reused if passed).
    let (pass1, mut model) = if let Some(p1) = precomputed_pass1 {
        (p1.report, p1.model)
    } else {
        run_pass1_probe(
            &dataset.input_l[..n],
            &dataset.input_r[..n],
            &dataset.target_l[..n],
            &dataset.target_r[..n],
            dataset.sample_rate_hz,
            config.max_fir_taps,
            config.max_kautz_pairs,
        )?
    };
    model.stability_constraint = dataset.stability_constraint.clone();

    // Pass 2A–2C: Continuous trajectory optimization.
    let pairs = StereoTrainingPairs {
        in_l: &dataset.input_l[..n],
        in_r: &dataset.input_r[..n],
        target_l: &dataset.target_l[..n],
        target_r: &dataset.target_r[..n],
    };
    let pass2_cfg = Pass2OptConfig {
        sample_rate_hz: dataset.sample_rate_hz,
        warmup_frames: warmup,
        ..config.pass2
    };
    let mut pass2 = run_pass2_continuous_with_repeatability(
        runner, &mut model, &pairs, None, None, None, pass2_cfg, progress,
    )?;

    // Pass 3: Joint 4-tier nested VarPro readout warm-start gated by composite `UattScore`.
    let pre_pass3_model = model.clone();
    let pass3 = run_pass3_varpro_readout(
        runner,
        &mut model,
        &dataset.input_l[..n],
        &dataset.input_r[..n],
        &dataset.target_l[..n],
        &dataset.target_r[..n],
        warmup,
    )?;
    let n_macro = macro_capsule_len(dataset.sample_rate_hz, n, pass2_cfg.fast_threshold_stop);
    if n_macro > warmup + 16 {
        let macro_pairs = StereoTrainingPairs {
            in_l: &pairs.in_l[..n_macro],
            in_r: &pairs.in_r[..n_macro],
            target_l: &pairs.target_l[..n_macro],
            target_r: &pairs.target_r[..n_macro],
        };
        let max_ti = max_tier_for_quads(pass2_cfg.active_quads.clamp(1, 10));
        let eval_cfg = NestedUattEvalConfig {
            warmup,
            repeatability: None,
            single_input: pass2_cfg.single_input,
            is_stereo: pass2_cfg.is_stereo,
            max_tier: max_ti,
        };
        let pre_eval = eval_nested_uatt_scores_db(runner, &pre_pass3_model, &macro_pairs, eval_cfg);
        let cand_eval = eval_nested_uatt_scores_db(runner, &model, &macro_pairs, eval_cfg);
        if let (Ok((pre_u, pre_tiers)), Ok((cand_u, cand_tiers))) = (pre_eval, cand_eval)
            && !should_commit_pass3_warm_start_per_tier(
                pre_u,
                cand_u,
                &pre_tiers,
                &cand_tiers,
                max_ti,
                pass3.pre_readout_cond_number,
                pass3.post_readout_cond_number,
            )
        {
            model = pre_pass3_model;
        }
    }

    // Pass 2D: Joint 4-tier macro STE-QAT with stop-gradient monotone hinge and Arena-Scoped PCGrad.
    if !pass2_cfg.fast_threshold_stop && pass2_cfg.qat_polish_steps > 0 {
        let pass2d = run_pass2d_joint_ste_qat_with_repeatability(
            runner, &mut model, &pairs, None, None, pass2_cfg, progress,
        )?;
        pass2.qat_polish_steps_run = pass2d.qat_polish_steps_run;
        pass2.qat_baseline_loss = pass2d.qat_baseline_loss;
        pass2.best_loss = pass2d.best_loss;
        pass2.best_phase_lock_db = pass2d.best_phase_lock_db;
    }

    // Frozen post-Pass-2D 256 x 256 uplo='U' STAT digest (conditionally re-contracted only if
    // Pass 5 safety or emergency Ultra fallback mutates weights).
    let frozen_stat_digest = if n.saturating_sub(warmup) >= 32 {
        compute_model_stat_digest(runner, &model, &pairs, warmup)?
    } else {
        pass3.stat_gram_digest
    };

    // Pass 4: Wiener/32-slot stem extraction + `CP1` Lobatto ANOVA/FM + `"CEXT"` / `"TSYN"` fitting.
    model.control_audit = phase1_audit.clone();
    model.control_bus = None;

    let control_bus = if let Some(ref p1) = phase1_audit {
        let wiener_samps = synthesize_wiener_control_samples(
            runner,
            &model,
            &dataset.control_audio_stems,
            warmup,
            config.pass5,
        )?;
        let mut samps = dataset.control_samples.clone();
        samps.extend(wiener_samps);
        if samps.is_empty() {
            samps.push(Cp1ControlSample {
                phys_controls: vec![0.0; dataset.controls.len()],
                switch_options: vec![0; dataset.controls.len()],
                stage_targets_base: [0.0; STAGE_TARGET_SLOTS],
                stage_targets_ultra_delta: None,
            });
        }
        Some(fit_and_pack_cp1_audited(
            &dataset.controls,
            p1,
            &samps,
            &dataset.tsyn_entries,
            config.cp1,
        )?)
    } else {
        None
    };

    model.control_bus = control_bus.clone().map(Box::new);

    // Pass 5: `.dnam-bin` emit + LUFS calibration + Phase-2/3 final certification + 4-metric check.
    let pass5_pairs = model::StereoTrainingPairs {
        in_l: &dataset.input_l[..n],
        in_r: &dataset.input_r[..n],
        target_l: &dataset.target_l[..n],
        target_r: &dataset.target_r[..n],
    };
    let pre_pass5_model = model.clone();
    let mut pass5 = run_pass5_emit_and_certify_with_repeatability(
        &mut model,
        &pass5_pairs,
        warmup,
        config.pass5,
        Some(frozen_stat_digest),
        None,
    )?;
    if n.saturating_sub(warmup) >= 32
        && (pass5.head_gain_scale != 1.0 || ultra_weights_changed(&pre_pass5_model, &model))
        && let Ok(wire_model) = decode_dnam_bin_to_model(&pass5.dnam_bin)
    {
        pass5.stat_gram_digest = compute_model_stat_digest(runner, &wire_model, &pairs, warmup)?;
    }

    if let Some(p) = progress {
        let u = &pass5.tier_reports[3];
        let clamped_ctrls = phase1_audit.as_ref().map_or(0_u16, |a| {
            a.locked_controls.iter().filter(|&&l| l).count() as u16
        });
        let win = n.saturating_sub(warmup).min(64);
        let peak_t = dataset.target_l[warmup..warmup + win]
            .iter()
            .fold(1.0e-6_f64, |acc, &v| acc.max(v.abs()));
        let inv_peak = 127.0 / peak_t;
        let mut target_wave_i8 = [0_i8; 64];
        let mut model_wave_i8 = [0_i8; 64];
        for k in 0..win {
            target_wave_i8[k] = (dataset.target_l[warmup + k] * inv_peak)
                .round()
                .clamp(-127.0, 127.0) as i8;
            model_wave_i8[k] = (pass5.vm_renders[3].0[warmup + k] * inv_peak)
                .round()
                .clamp(-127.0, 127.0) as i8;
        }
        let mut tier_phase_lock_db = [f32::NAN; 4];
        let mut tier_ltas_db = [f32::NAN; 4];
        for (i, rep) in pass5.tier_reports.iter().enumerate() {
            tier_phase_lock_db[i] = rep.phase_lock_db as f32;
            tier_ltas_db[i] = rep.ltas_max_db as f32;
        }
        let mut poles = [[0_u8; 2]; 16];
        for (i, kp) in model
            .kautz
            .iter()
            .take(model.active_kautz_pairs.min(16))
            .enumerate()
        {
            poles[i] = quantize_kautz_pole_q8(kp.r_low, kp.theta, dataset.sample_rate_hz);
        }
        let q20 = if n > warmup {
            match UattCertTargetCache::new(
                &dataset.input_l[warmup..n],
                &dataset.target_l[warmup..n],
                &dataset.target_l[warmup..n],
                dataset.sample_rate_hz,
                0.0,
            ) {
                Ok(mut uatt_cache) => match uatt_cache.eval_fast_cert_cached(
                    &pass5.vm_renders[3].0[warmup..n],
                    &pass5.vm_renders[3].0[warmup..n],
                ) {
                    Ok(fast) => project_36erb_to_dnpr_q20_i8(
                        &fast.model_erb_power,
                        &fast.target_erb_power,
                        uatt_cache.baseline().active_perceptual_floor_sq,
                    ),
                    Err(_) => [0_i8; 32],
                },
                Err(_) => [0_i8; 32],
            }
        } else {
            [0_i8; 32]
        };
        p.publish_metrics(&ProgressMetrics {
            status: TrainingStatus::Completed,
            phase: TrainingPhase::Completed,
            active_tier: Some(Tier::Ultra),
            progress_permille: 1_000,
            step: 5,
            total_steps: 5,
            stage_step: pass2.epochs_run as u32,
            stage_total_steps: config.pass2.max_epochs as u32,
            best_loss: pass2.best_loss,
            dyn_env_db: u.dyn_env_db,
            clamped_controls: clamped_ctrls,
            has_visual_frame: true,
            tier_phase_lock_db,
            tier_ltas_db,
            target_wave_i8,
            model_wave_i8,
            ltas_error_q20_i8: q20,
            kautz_poles_q8: poles,
        });
    }

    Ok(SonaSolveResult {
        model,
        phase1_audit,
        control_bus,
        pass1,
        pass2,
        pass3,
        pass5,
    })
}

const PASS4_ACTIVE_SLOTS: [usize; STAGE_TARGET_SLOTS - 1] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
    26, 27, 28, 29, 30,
];

type StarVmRenderChannels = (Vec<f64>, Vec<f64>, Vec<f64>);

fn render_star_with_persistent_vm(
    vm: &mut SonaVm<'_, DefaultMathBackend>,
    in_l: &[f64],
    in_r: &[f64],
    st32: &[f64; STAGE_TARGET_SLOTS],
) -> Result<StarVmRenderChannels, TrainError> {
    let mut st32_f32 = [0.0_f32; STAGE_TARGET_SLOTS];
    for (dst, &src) in st32_f32[..STAGE_TARGET_SLOTS - 1]
        .iter_mut()
        .zip(&st32[..STAGE_TARGET_SLOTS - 1])
    {
        *dst = if src.is_finite() { src as f32 } else { 0.0 };
    }
    vm.reset_with_latched_stage_targets(&st32_f32, &[0.0; 8]);

    let n = in_l.len().min(in_r.len());
    let in_l32: Vec<f32> = in_l[..n].iter().map(|&v| v as f32).collect();
    let in_r32: Vec<f32> = in_r[..n].iter().map(|&v| v as f32).collect();
    let mut out_l32 = vec![0.0_f32; n];
    let mut out_r32 = vec![0.0_f32; n];
    vm.process_block(&in_l32, &in_r32, &mut out_l32, &mut out_r32)?;
    let out_l: Vec<f64> = out_l32.into_iter().map(f64::from).collect();
    let out_r: Vec<f64> = out_r32.into_iter().map(f64::from).collect();
    let mono: Vec<f64> = out_l
        .iter()
        .zip(&out_r)
        .map(|(&l, &r)| 0.5 * (l + r))
        .collect();
    Ok((mono, out_l, out_r))
}

fn synthesize_wiener_control_samples(
    runner: &TrainRunner,
    model: &SonaModelF64,
    stems: &[ControlAudioStem],
    warmup: usize,
    pass5_cfg: Pass5EmitConfig,
) -> Result<Vec<Cp1ControlSample>, TrainError> {
    if stems.is_empty() {
        return Ok(Vec::new());
    }
    let star_bin = encode_model_to_dnam_bin(model, pass5_cfg)?;
    let sliced_u = dnam_vm::bin::strip_dnam_bin_to_tier(&star_bin, Tier::Ultra)?;
    let sliced_l = dnam_vm::bin::strip_dnam_bin_to_tier(&star_bin, Tier::Lite)?;
    let mut vm_u = SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(
        sliced_u,
        Tier::Ultra,
        model.sample_rate_hz as f32,
    )?;
    let mut vm_l = SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(
        sliced_l,
        Tier::Lite,
        model.sample_rate_hz as f32,
    )?;

    let bank = FourBandTptBank::new(model.sample_rate_hz);
    let min_tau =
        model.transport_quads[0]
            .delay_samples
            .iter()
            .copied()
            .fold(
                48_000.0_f64,
                |a, v| if v.is_finite() { a.min(v) } else { a },
            );
    let coupled = pass2_opt::is_op_t_crossbar_coupled(model, 10);
    let bounds = StageTargetBounds::canonical(coupled, min_tau);
    let solve_cfg = StageTargetSolveConfig {
        active_slots: PASS4_ACTIVE_SLOTS.to_vec(),
        tier: Tier::Ultra,
        warmup_frames: warmup,
        vm_micro_polish_iters: 1,
        ..StageTargetSolveConfig::default()
    };
    let zero_st = [0.0_f64; STAGE_TARGET_SLOTS];
    let mut out = Vec::with_capacity(stems.len());

    for stem in stems {
        let m = stem
            .input_l
            .len()
            .min(stem.input_r.len())
            .min(stem.target_l.len())
            .min(stem.target_r.len());
        if m <= warmup {
            return Err(TrainError::InvalidDimensions {
                context: "synthesize_wiener_control_samples",
                expected: warmup + 1,
                actual: m,
            });
        }
        let tgt_m: Vec<f64> = (0..m)
            .map(|t| 0.5 * (stem.target_l[t] + stem.target_r[t]))
            .collect();
        let in_l = &stem.input_l[..m];
        let in_r = &stem.input_r[..m];
        let (y_star_u, _, _) = render_star_with_persistent_vm(&mut vm_u, in_l, in_r, &zero_st)?;
        let (y_star_l, _, _) = render_star_with_persistent_vm(&mut vm_l, in_l, in_r, &zero_st)?;

        let rep1 = solve_point_stage_targets_adjoint(
            &StageTargetSolveInput {
                runner,
                base: model,
                in_l,
                in_r,
                target_l: &stem.target_l[..m],
                target_r: &stem.target_r[..m],
                init_targets: &zero_st,
                z_stage: &[0.0; 8],
                bounds: &bounds,
            },
            &solve_cfg,
            Some(&mut vm_u),
        )?;
        let st_pass1 = rep1.stage_targets;
        let (y_mdl_u, _, _) = render_star_with_persistent_vm(&mut vm_u, in_l, in_r, &st_pass1)?;
        let (y_mdl_l, _, _) = render_star_with_persistent_vm(&mut vm_l, in_l, in_r, &st_pass1)?;

        let wr = solve_two_pass_four_band_wiener(
            &bank, &tgt_m, &y_star_u, &y_star_l, &y_mdl_u, &y_mdl_l, warmup,
        )?;
        let mut st_final = st_pass1;
        if wr.pass2_triggered {
            let incoh_cfg = StageTargetSolveConfig {
                loss_weights: UattLossWeights {
                    w_phase_lock: 0.0,
                    w_mse: 0.0,
                    ..solve_cfg.loss_weights
                },
                ..solve_cfg.clone()
            };
            let rep2 = solve_point_stage_targets_adjoint(
                &StageTargetSolveInput {
                    runner,
                    base: model,
                    in_l,
                    in_r,
                    target_l: &stem.target_l[..m],
                    target_r: &stem.target_r[..m],
                    init_targets: &st_pass1,
                    z_stage: &[0.0; 8],
                    bounds: &bounds,
                },
                &incoh_cfg,
                Some(&mut vm_u),
            )?;
            st_final = rep2.stage_targets;
        }

        out.push(Cp1ControlSample {
            phys_controls: stem.phys_controls.clone(),
            switch_options: stem.switch_options.clone(),
            stage_targets_base: st_final,
            stage_targets_ultra_delta: None,
        });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_solve_sona_model_end_to_end_cpu_smoke() {
        let runner = TrainRunner::cpu();
        let n = 512_usize;
        let sr = 48_000.0_f64;
        let in_l: Vec<f64> = (0..n)
            .map(|i| {
                0.35 * ((i as f64) * 0.06).sin()
                    + 0.2 * ((i as f64) * 0.31).cos()
                    + 0.1 * ((i as f64) * 0.95).sin()
            })
            .collect();
        let tgt_l: Vec<f64> = in_l.iter().map(|&v| 0.8 * v).collect();
        let ds = SonaTrainDataset {
            sample_rate_hz: sr,
            warmup_frames: 64,
            input_l: in_l.clone(),
            input_r: in_l,
            target_l: tgt_l.clone(),
            target_r: tgt_l,
            controls: Vec::new(),
            stability_constraint: StageStabilityConstraint::default(),
            control_samples: Vec::new(),
            control_audio_stems: Vec::new(),
            tsyn_entries: Vec::new(),
        };
        let prog = AtomicDnprProgress::new();
        let mut cfg = SonaSolverConfig::default();
        cfg.pass2.max_epochs = 4;
        let res = solve_sona_model(&runner, &ds, &cfg, Some(&prog)).unwrap();
        assert!(dnam_vm::bin::DnamBinView::parse(&res.pass5.dnam_bin).is_ok());
        let snap = prog.snapshot();
        assert_eq!(snap.magic.get(), PROGRESS_MAGIC_DNPR);
        assert_eq!(snap.status(), TrainingStatus::Completed);
        assert_eq!(snap.phase(), TrainingPhase::Completed);
        assert_eq!(snap.progress_permille(), 1_000);
    }

    #[test]
    fn test_solve_sona_model_with_controls_wiener_stems_and_tsyn_smoke() {
        use crate::control::clamp::ControlKindSpec;
        use crate::control::cp1::build_tsyn_entry_wire;

        let runner = TrainRunner::cpu();
        let n = 128_usize;
        let sr = 48_000.0_f64;
        let in_l: Vec<f64> = (0..n)
            .map(|i| {
                0.35 * ((i as f64) * 0.08).sin()
                    + 0.20 * ((i as f64) * 0.37).cos()
                    + 0.10 * ((i as f64) * 0.89).sin()
            })
            .collect();
        let tgt_l: Vec<f64> = in_l.iter().map(|&v| 0.8 * v).collect();
        let stem_hi_l: Vec<f64> = in_l
            .iter()
            .enumerate()
            .map(|(i, &v)| (1.6 * v).tanh() + if i >= 3 { 0.35 * in_l[i - 3] } else { 0.0 })
            .collect();
        let controls = vec![ControlSpec {
            kind: ControlKindSpec::Range {
                declared_min: 0.0,
                declared_max: 10.0,
                default_val: 5.0,
                obs_min: 2.0,
                obs_max: 8.0,
                unique_values: 3,
                lobatto_anchors: [2.0, 5.0, 8.0],
            },
        }];
        let samples = vec![Cp1ControlSample {
            phys_controls: vec![2.0],
            switch_options: vec![0],
            stage_targets_base: [0.0; STAGE_TARGET_SLOTS],
            stage_targets_ultra_delta: None,
        }];
        let stems = vec![ControlAudioStem {
            phys_controls: vec![8.0],
            switch_options: vec![0],
            input_l: in_l.clone(),
            input_r: in_l.clone(),
            target_l: stem_hi_l.clone(),
            target_r: stem_hi_l,
        }];
        let tsyn = vec![
            build_tsyn_entry_wire(0, false, 1.0, 120.0, [2.0, 5.0, 8.0], (2.0, 8.0), true)
                .expect("valid tsyn entry"),
        ];
        let ds = SonaTrainDataset {
            sample_rate_hz: sr,
            warmup_frames: 16,
            input_l: in_l.clone(),
            input_r: in_l,
            target_l: tgt_l.clone(),
            target_r: tgt_l,
            controls,
            stability_constraint: StageStabilityConstraint::default(),
            control_samples: samples,
            control_audio_stems: stems,
            tsyn_entries: tsyn,
        };
        let cfg = SonaSolverConfig {
            max_fir_taps: 4,
            max_kautz_pairs: 0,
            pass2: Pass2OptConfig {
                num_prescreen_seeds: 2,
                top_k_seeds: 1,
                max_epochs: 1,
                adamw_steps: 1,
                ssbroyden_block_iters: 1,
                diminishing_patience: 1,
                qat_polish_steps: 0,
                active_quads: 4,
                use_progressive_matryoshka: false,
                ..Pass2OptConfig::default()
            },
            ..SonaSolverConfig::default()
        };
        let prog = AtomicDnprProgress::new();
        let res = solve_sona_model(&runner, &ds, &cfg, Some(&prog)).unwrap();
        assert!(res.phase1_audit.is_some());
        assert!(res.control_bus.is_some());
        let view = dnam_vm::bin::DnamBinView::parse(&res.pass5.dnam_bin).unwrap();
        assert_eq!(view.control_descriptors.len(), 1);
        assert_eq!(view.tsyn_entries.len(), 1);
    }
}
