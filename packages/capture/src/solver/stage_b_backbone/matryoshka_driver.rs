#![forbid(unsafe_code)]
//! Stage B delegation onto [`dnam_train::run_matryoshka_strip_highway_solver`] across un-truncated
//! `{StarCenter} U contrastive_stems U sweep_stems` multi-scale horizons (`0` `85 ms` truncation,
//! `ADR-0030`, `REQ-1.6`, `REQ-1.9`, `REQ-5.6`, `ref[train.pipeline.backbone-trajectory-opt]`,
//! `ref[train.pipeline.control-projection-fit]`).

use dnam_engine::schema::DnamError;
use dnam_train::runner::parallel::ParallelRunnerConfig;
use dnam_train::solver::gra::select_max_divergence_anchor_stems;
use dnam_train::{
    BlockTriangularStatPayload, ConstructiveBoosterConfig, GraControlStem, MatryoshkaSolverConfig,
    MultiScaleWindowConfig, SonaV5ModelF64, TrainRunner, run_matryoshka_strip_highway_solver,
};
use dnam_vm::control::bus::dispatch::control_stride_for_rate;

use crate::proj::schema::DnamProjManifest;
use crate::solver::SolverQualityMode;
use crate::solver::stage_c_knobs::star_center_control_values;

use super::contrastive_stems::{
    ContrastiveStemAudio, ModeASweepStemAudio, prepare_contrastive_stem_buffers,
    prepare_mode_a_sweep_stem_buffers,
};
use super::stat_helpers::{TRAIN_CORE_PDC_LIVE_2X, map_stage_err, shift_target_right_by_pdc};

pub(super) struct StageBMatryoshkaInput<'a> {
    pub(super) manifest: &'a DnamProjManifest,
    pub(super) quality_mode: SolverQualityMode,
    pub(super) mono_out: bool,
    pub(super) warmup: usize,
    pub(super) fit_samples: usize,
    pub(super) in_l: &'a [f64],
    pub(super) in_r: &'a [f64],
    pub(super) tgt_l: &'a [f64],
    pub(super) tgt_r: &'a [f64],
    pub(super) booster_cfg: ConstructiveBoosterConfig,
    pub(super) contrastive_stems: &'a [ContrastiveStemAudio],
    pub(super) sweep_stems: &'a [ModeASweepStemAudio],
    pub(super) runner: &'a TrainRunner,
}

pub(super) struct StageBMatryoshkaOutput {
    pub(super) model: SonaV5ModelF64,
    pub(super) stat_payload: BlockTriangularStatPayload,
    pub(super) co_trained_arena0_control_bus: bool,
}

fn matryoshka_config_from_booster(
    booster_cfg: ConstructiveBoosterConfig,
    quality_mode: SolverQualityMode,
    has_multistem_p: bool,
) -> (MatryoshkaSolverConfig, usize, usize) {
    let (
        arena0_steps,
        upper_steps,
        ste_steps,
        varpro_interval,
        mb_stems,
        max_stat_anchors,
        max_sweeps,
        lite_lbfgs,
        tier_lbfgs,
        cands,
        parallel,
    ) = match quality_mode {
        SolverQualityMode::ThresholdStop {
            max_polish_iters: 0,
            ..
        } => (
            2_usize,
            1_usize,
            0_usize,
            2_usize,
            3_usize,
            3_usize,
            1_usize,
            booster_cfg.lite_lbfgs_steps.min(2),
            booster_cfg.tier_lbfgs_steps.min(1),
            1_usize,
            ParallelRunnerConfig::single_thread(),
        ),
        SolverQualityMode::ThresholdStop {
            max_polish_iters, ..
        } if max_polish_iters <= 1 => (
            3,
            1,
            0,
            3,
            3,
            3,
            1,
            if has_multistem_p {
                2
            } else {
                booster_cfg.lite_lbfgs_steps
            },
            if has_multistem_p {
                1
            } else {
                booster_cfg.tier_lbfgs_steps
            },
            if has_multistem_p {
                1
            } else {
                booster_cfg.candidates_per_tier
            },
            ParallelRunnerConfig::single_thread(),
        ),
        SolverQualityMode::ThresholdStop {
            max_polish_iters, ..
        } => {
            let s = max_polish_iters.clamp(2, 20);
            (
                s.max(8),
                (s / 2).max(4),
                1,
                4,
                4,
                6,
                3,
                booster_cfg.lite_lbfgs_steps,
                booster_cfg.tier_lbfgs_steps,
                booster_cfg.candidates_per_tier,
                ParallelRunnerConfig::with_threads(4),
            )
        }
        SolverQualityMode::BestUntilDiminishingReturns => (
            16,
            8,
            2,
            4,
            6,
            8,
            4,
            booster_cfg.lite_lbfgs_steps,
            booster_cfg.tier_lbfgs_steps,
            booster_cfg.candidates_per_tier,
            ParallelRunnerConfig::with_threads(4),
        ),
    };
    let multiscale = MultiScaleWindowConfig {
        minibatch_stems: mb_stems,
        ..MultiScaleWindowConfig::default()
    };
    let cfg = MatryoshkaSolverConfig {
        sample_rate_hz: booster_cfg.sample_rate_hz,
        oversample_factor: booster_cfg.oversample_factor,
        warmup_frames: booster_cfg.warmup_frames,
        is_stereo: booster_cfg.is_stereo,
        run_erb_vector_fit: booster_cfg.run_erb_vector_fit,
        vf_num_modal_biquads: booster_cfg.vf_num_modal_biquads,
        vf_max_t_reflections: booster_cfg.vf_max_t_reflections,
        candidates_per_tier: cands,
        lite_lbfgs_steps: lite_lbfgs,
        tier_lbfgs_steps: tier_lbfgs,
        ste_polish_steps: if has_multistem_p {
            ste_steps
        } else {
            booster_cfg.ste_polish_steps
        },
        arena0_adamw_steps: arena0_steps,
        upper_tier_adamw_steps: upper_steps,
        varpro_refresh_interval: varpro_interval,
        multiscale,
        ridge_rel: booster_cfg.ridge_rel,
        mean_gamma_phase_sq: booster_cfg.mean_gamma_phase_sq,
        controls: booster_cfg.controls,
        parallel: if has_multistem_p {
            parallel
        } else {
            booster_cfg.parallel
        },
        initial_physics_seed: booster_cfg.initial_physics_seed,
        precomputed_bla_spec: booster_cfg.precomputed_bla_spec,
        anchor_bla_spectra: booster_cfg.anchor_bla_spectra,
        bla_framing: booster_cfg.bla_framing,
        cert_coreset_audio: booster_cfg.cert_coreset_audio,
        ..MatryoshkaSolverConfig::default()
    };
    (cfg, max_stat_anchors, max_sweeps)
}

/// Runs the unified progressive Matryoshka Strip-Highway solver across `{StarCenter}` (`P == 0`)
/// or un-truncated `{StarCenter} U contrastive_stems U sweep_stems` (`P >= 1`, `0` `85 ms` cap).
pub(super) fn run_stage_b_matryoshka(
    inp: StageBMatryoshkaInput<'_>,
) -> Result<StageBMatryoshkaOutput, DnamError> {
    let sr_hz = inp.booster_cfg.sample_rate_hz;
    let has_multistem_p = !inp.booster_cfg.controls.is_empty()
        && (!inp.contrastive_stems.is_empty() || !inp.sweep_stems.is_empty());
    let (mat_cfg, max_stat_anchors, max_sweeps) =
        matryoshka_config_from_booster(inp.booster_cfg, inp.quality_mode, has_multistem_p);
    let star_phys: Vec<f64> = star_center_control_values(inp.manifest)
        .into_iter()
        .map(f64::from)
        .collect();

    let off_bufs = prepare_contrastive_stem_buffers(
        inp.contrastive_stems,
        inp.mono_out,
        inp.fit_samples,
        inp.warmup.min(inp.fit_samples / 4),
    );
    let tick_stride = (control_stride_for_rate(sr_hz as f32) as usize).max(4);
    let mut sweep_bufs = prepare_mode_a_sweep_stem_buffers(
        inp.sweep_stems,
        inp.mono_out,
        inp.fit_samples,
        inp.warmup.min(inp.fit_samples / 4),
        tick_stride,
    );
    sweep_bufs.truncate(max_sweeps);

    let shifted_off: Vec<(Vec<f64>, Vec<f64>)> = off_bufs
        .iter()
        .map(|b| {
            let n_b = b.len.min(inp.fit_samples);
            (
                shift_target_right_by_pdc(&b.target_l[..n_b], TRAIN_CORE_PDC_LIVE_2X),
                shift_target_right_by_pdc(&b.target_r[..n_b], TRAIN_CORE_PDC_LIVE_2X),
            )
        })
        .collect();
    let shifted_sweep: Vec<(Vec<f64>, Vec<f64>)> = sweep_bufs
        .iter()
        .map(|b| {
            let n_b = b.len.min(inp.fit_samples);
            (
                shift_target_right_by_pdc(&b.target_l[..n_b], TRAIN_CORE_PDC_LIVE_2X),
                shift_target_right_by_pdc(&b.target_r[..n_b], TRAIN_CORE_PDC_LIVE_2X),
            )
        })
        .collect();

    // Select top max-divergence stationary anchors when large multi-knob grids (`20+` stems) are
    // supplied, keeping Stage B's dual-horizon UATT bank footprint bounded while Stage C `"GRAS"`
    // captures every stem in the project vault.
    let selected_off_indices: Vec<usize> = if off_bufs.len() > max_stat_anchors {
        let mut probe_stems = Vec::with_capacity(1 + off_bufs.len());
        probe_stems.push(GraControlStem {
            stem_id: "star_center",
            is_star_center: true,
            is_sweep: false,
            dry_l: inp.in_l,
            dry_r: inp.in_r,
            target_l: inp.tgt_l,
            target_r: inp.tgt_r,
            phys_controls: &star_phys,
            sweep_phys_ticks: None,
            stem_weight: 1.0,
        });
        for (buf, (st_l, st_r)) in off_bufs.iter().zip(&shifted_off) {
            let n_b = st_l.len().min(inp.in_l.len());
            probe_stems.push(GraControlStem {
                stem_id: &buf.stem_id,
                is_star_center: false,
                is_sweep: false,
                dry_l: &inp.in_l[..n_b],
                dry_r: &inp.in_r[..n_b],
                target_l: &st_l[..n_b],
                target_r: &st_r[..n_b],
                phys_controls: &buf.phys_controls,
                sweep_phys_ticks: None,
                stem_weight: 1.0,
            });
        }
        select_max_divergence_anchor_stems(&probe_stems, &mat_cfg.controls, max_stat_anchors)
            .into_iter()
            .filter_map(|idx| idx.checked_sub(1))
            .collect()
    } else {
        (0..off_bufs.len()).collect()
    };

    let mut stems = Vec::with_capacity(1 + selected_off_indices.len() + sweep_bufs.len());
    stems.push(GraControlStem {
        stem_id: "star_center",
        is_star_center: true,
        is_sweep: false,
        dry_l: inp.in_l,
        dry_r: inp.in_r,
        target_l: inp.tgt_l,
        target_r: inp.tgt_r,
        phys_controls: &star_phys,
        sweep_phys_ticks: None,
        stem_weight: 1.0,
    });
    for &off_idx in &selected_off_indices {
        let buf = &off_bufs[off_idx];
        let (ref st_l, ref st_r) = shifted_off[off_idx];
        let n_b = st_l.len().min(inp.in_l.len());
        stems.push(GraControlStem {
            stem_id: &buf.stem_id,
            is_star_center: false,
            is_sweep: false,
            dry_l: &inp.in_l[..n_b],
            dry_r: &inp.in_r[..n_b],
            target_l: &st_l[..n_b],
            target_r: &st_r[..n_b],
            phys_controls: &buf.phys_controls,
            sweep_phys_ticks: None,
            stem_weight: 1.0,
        });
    }
    for (buf, (st_l, st_r)) in sweep_bufs.iter().zip(&shifted_sweep) {
        let n_b = st_l.len().min(inp.in_l.len());
        stems.push(GraControlStem {
            stem_id: &buf.stem_id,
            is_star_center: false,
            is_sweep: true,
            dry_l: &inp.in_l[..n_b],
            dry_r: &inp.in_r[..n_b],
            target_l: &st_l[..n_b],
            target_r: &st_r[..n_b],
            phys_controls: &buf.phys_controls,
            sweep_phys_ticks: Some(&buf.sweep_phys_ticks),
            stem_weight: 1.0,
        });
    }

    let res = run_matryoshka_strip_highway_solver(&stems, &mat_cfg, Some(inp.runner))
        .map_err(map_stage_err)?;
    Ok(StageBMatryoshkaOutput {
        model: res.model,
        stat_payload: res.stat_payload,
        co_trained_arena0_control_bus: res.used_bilevel_multistem_adamw,
    })
}

#[cfg(test)]
mod tests {
    use core::f64::consts::TAU;
    use std::collections::BTreeMap;

    use dnam_engine::schema::ControlSchemaDef;
    use dnam_train::solver::gra::GraRowPartitionMask;
    use dnam_vm::bin::DnamBinView;
    use dnam_vm::math::DefaultMathBackend;
    use dnam_vm::{SonaVm, Tier};
    use zerocopy::IntoBytes;
    use zerocopy::byteorder::little_endian::F32;

    use crate::proj::capsules::build_proj_stmc_capsule;
    use crate::proj::directory::StmcTrajectoryWindow;
    use crate::proj::schema::{DnamProjManifest, StemProvenance, StemRegistryEntry};
    use crate::proj::vault::initialize_backbone_dnam_bin_if_needed;
    use crate::proj::{STMC_FLAG_ENABLED, STMC_FLAG_MODE_A_SWEEP, STMC_FLAG_STAR_CENTER};
    use crate::solver::progress::TrainerProgressHandle;
    use crate::solver::stage_b_backbone::{
        StageBBackboneSpec, StageBSolveConfig, solve_stage_b_backbone_with_sweeps,
    };
    use crate::solver::stage_c_knobs::{StageCKnobsOptions, solve_stage_c_knobs_with_options};
    use crate::solver::{ComputeBackendPreference, SolverQualityMode};

    use super::*;

    fn encode_fp32_mono(samples: &[f32]) -> Vec<u8> {
        let words: Vec<F32> = samples.iter().copied().map(F32::new).collect();
        words.as_bytes().to_vec()
    }

    #[test]
    fn test_stage_b_to_stage_c_clean_star_center_locks_arena0_with_0ulp_lite_invariance() {
        let sr = 48_000.0;
        let n = 3_072_usize;
        let mut manifest = DnamProjManifest::default_reference();
        manifest.base.io_config.inputs = 1;
        manifest.base.io_config.output_mode = "mono".into();
        let ctrl0: ControlSchemaDef = serde_json::from_value(serde_json::json!({
            "id": "c0",
            "name": "ParamA",
            "type": "range",
            "declared_range": [0.0, 1.0],
            "safe_clamped_range": [0.0, 1.0],
            "default": 0.0
        }))
        .unwrap();
        let ctrl1: ControlSchemaDef = serde_json::from_value(serde_json::json!({
            "id": "c1",
            "name": "ParamB",
            "type": "range",
            "declared_range": [0.0, 1.0],
            "safe_clamped_range": [0.0, 1.0],
            "default": 0.0
        }))
        .unwrap();
        manifest.base.controls_schema = vec![ctrl0, ctrl1];

        let dry_f64: Vec<f64> = (0..n)
            .map(|i| {
                let t = (i as f64) / sr;
                let env = if (i / 512) % 2 == 0 { 0.7 } else { 0.15 };
                env * (0.5 * (TAU * 210.0 * t).sin() + 0.3 * (TAU * 830.0 * t).cos())
            })
            .collect();
        let dry_lr: Vec<[f32; 2]> = dry_f64.iter().map(|&x| [x as f32, x as f32]).collect();

        // StarCenter `(0, 0)` is 100% clean & dry (`y = x`); off-center anchor `(1, 1)` applies
        // saturation + 240-sample slapback echo, and a MODE_A_SWEEP ramps `c0` from 0 to 1.
        let wet_star: Vec<[f32; 2]> = dry_lr.clone();
        let synth_wet = |a: f64, b: f64, idx: usize| -> f32 {
            let x = dry_f64[idx];
            let core = if a <= 1.0e-9 {
                x
            } else {
                let g = 1.0 + 3.2 * a;
                (g * x).tanh() / (1.0 + 0.35 * a)
            };
            let echo = if idx >= 240 { dry_f64[idx - 240] } else { 0.0 };
            ((1.0 - 0.4 * b) * core + 0.45 * b * echo) as f32
        };
        let wet_off: Vec<[f32; 2]> = (0..n)
            .map(|i| {
                let y = synth_wet(1.0, 1.0, i);
                [y, y]
            })
            .collect();
        let wet_swp: Vec<[f32; 2]> = (0..n)
            .map(|i| {
                let u = (i as f64) / ((n - 1) as f64);
                let y = synth_wet(u, 0.5 * u, i);
                [y, y]
            })
            .collect();

        let off_stems = vec![ContrastiveStemAudio {
            stem_id: "off_1".into(),
            phys_controls: vec![1.0, 1.0],
            wet_lr: wet_off.clone(),
        }];
        let sweep_ticks: Vec<Vec<f64>> = (0..n.div_ceil(16))
            .map(|tk| {
                let u = ((tk * 16).min(n - 1) as f64) / ((n - 1) as f64);
                vec![u, 0.5 * u]
            })
            .collect();
        let swp_stems = vec![ModeASweepStemAudio {
            stem_id: "swp_1".into(),
            phys_controls: vec![1.0, 0.5],
            sweep_phys_ticks: sweep_ticks,
            wet_lr: wet_swp.clone(),
        }];

        let mut dbin = initialize_backbone_dnam_bin_if_needed(None).unwrap();
        let sb = solve_stage_b_backbone_with_sweeps(
            &manifest,
            &mut dbin,
            &dry_lr,
            &wet_star,
            StageBBackboneSpec {
                active_frames_hint: n,
                config: StageBSolveConfig {
                    quality_mode: SolverQualityMode::ThresholdStop {
                        target_slack_milli_db: 0,
                        max_polish_iters: 0,
                    },
                    backend_preference: ComputeBackendPreference::Cpu,
                    finalize_pass5: false,
                    ..StageBSolveConfig::default()
                },
                precomputed_pass1: None,
                contrastive_stems: off_stems,
                star_regime_offsets: None,
                repeatability_baseline: None,
                bla_framing: None,
            },
            &swp_stems,
            &TrainerProgressHandle::default(),
        )
        .unwrap();
        assert!(sb.co_trained_arena0_control_bus);

        let view_b = DnamBinView::parse(&dbin).unwrap();
        let strip0_bytes_b = view_b.arena0.strip_0.as_bytes().to_vec();
        let cb_after_b = view_b.arena0.control_bus;

        // Render Lite output at off-center `(1.0, 1.0)` right after Stage B.
        let render_lite = |bin: &[u8]| -> Vec<f32> {
            let mut vm =
                SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(bin, Tier::Lite, sr as f32)
                    .unwrap();
            vm.reset_and_set_controls_immediate(&[(0, 1.0), (1, 1.0)])
                .unwrap();
            let in_m: Vec<f32> = dry_lr.iter().map(|lr| lr[0]).collect();
            let mut ol = vec![0.0_f32; n];
            let mut or = vec![0.0_f32; n];
            vm.process_block(&in_m, &in_m, &mut ol, &mut or).unwrap();
            ol
        };
        let lite_out_b = render_lite(&dbin);

        // Run Stage C with `arena0_locked_by_stage_b = true` and verify 0-ULP Arena 0 byte & Lite
        // output invariance plus valid `"GRAS"` chunk emission!
        let stmc_frames = crate::CORESET_FP32_MIN_FRAMES_PER_STEM;
        let prov = StemProvenance {
            input_pcm_sha256: "a".repeat(64),
            target_pcm_sha256: "b".repeat(64),
            num_frames: stmc_frames as u64,
        };
        manifest.stems_registry = vec![
            StemRegistryEntry {
                stem_id: "star".into(),
                chunk_id: 0,
                enabled: true,
                is_star_center: true,
                controls_meta: BTreeMap::new(),
                provenance: prov.clone(),
                user_metadata: BTreeMap::new(),
                extracted_physics: None,
            },
            StemRegistryEntry {
                stem_id: "off_1".into(),
                chunk_id: 1,
                enabled: true,
                is_star_center: false,
                controls_meta: BTreeMap::from([
                    ("c0".into(), serde_json::json!(1.0)),
                    ("c1".into(), serde_json::json!(1.0)),
                ]),
                provenance: prov,
                user_metadata: BTreeMap::new(),
                extracted_physics: None,
            },
        ];
        let win0 = StmcTrajectoryWindow {
            control_id: 0,
            ctrl_kind: 0,
            active_opt: 0,
            u_phys: 0.0,
            window_weight: 1.0,
            emr_velocity: 0.0,
        };
        let mut star_m: Vec<f32> = wet_star.iter().map(|lr| lr[0]).collect();
        star_m.resize(stmc_frames, 0.0);
        let mut off_m: Vec<f32> = wet_off.iter().map(|lr| lr[0]).collect();
        off_m.resize(stmc_frames, 0.0);
        let mut stmc_map = BTreeMap::new();
        stmc_map.insert(
            0,
            build_proj_stmc_capsule(
                0,
                STMC_FLAG_ENABLED | STMC_FLAG_STAR_CENTER,
                1.0,
                0.0,
                &[0; 88],
                0,
                &[win0],
                &[0; 4_096],
                &encode_fp32_mono(&star_m),
            )
            .unwrap(),
        );
        stmc_map.insert(
            1,
            build_proj_stmc_capsule(
                1,
                STMC_FLAG_ENABLED,
                1.0,
                0.0,
                &[0; 88],
                0,
                &[win0],
                &[0; 4_096],
                &encode_fp32_mono(&off_m),
            )
            .unwrap(),
        );
        let _ = STMC_FLAG_MODE_A_SWEEP;

        let sc = solve_stage_c_knobs_with_options(
            &manifest,
            &mut dbin,
            &stmc_map,
            &dry_lr,
            StageCKnobsOptions {
                active_frames_hint: n,
                clear_dynamic_w_ctrl: false,
                fast_mode: false,
                arena0_locked_by_stage_b: true,
                rep_profiles: None,
            },
        )
        .unwrap();
        assert_eq!(sc.gras_chunks_by_id.len(), 2);

        let view_c = DnamBinView::parse(&dbin).unwrap();
        assert_eq!(
            strip0_bytes_b,
            view_c.arena0.strip_0.as_bytes(),
            "Stage C must preserve locked Stage B Strip 0 bytes at 0-ULP"
        );
        let lite_mask = GraRowPartitionMask::for_tier(Tier::Lite);
        let mut cb_ref = cb_after_b;
        let mut cb_check = view_c.arena0.control_bus;
        lite_mask.restore_frozen_wire(&mut cb_ref, &cb_after_b);
        lite_mask.restore_frozen_wire(&mut cb_check, &view_c.arena0.control_bus);
        assert_eq!(
            cb_ref.as_bytes(),
            cb_check.as_bytes(),
            "Stage C must preserve GRA shared trunk and all 62 Lite-read ControlBusV5Wire rows at 0-ULP"
        );
        let lite_out_c = render_lite(&dbin);
        for i in 0..n {
            assert_eq!(lite_out_b[i].to_bits(), lite_out_c[i].to_bits());
        }
    }
}
