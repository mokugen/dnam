#![forbid(unsafe_code)]
//! Mode-2 Sans-IO batch response alignment, sealing, and distillation solve
//! (`solve_from_responses`, `solve_from_responses_with_options`,
//! `solve_from_responses_with_progress`).

use std::collections::{BTreeMap, BTreeSet};

use dnam_engine::schema::{ControlKind, DnamError};

use super::super::physics_probe::{StarAudioProbeInput, extract_star_physics_from_input};
use super::super::safeguards::{CaptureWarning, SafeguardState, evaluate_frame_safeguards};
use super::super::sealing::{
    CORESET_A5_FRAMES_48K, CORESET_WITH_SETTLE_48K, StemSealRequest,
    align_full_stem_and_seal_vault_with_override, build_controls_meta_map, default_control_vector,
    normalize_stem_channel_to_48k,
};
use super::super::waveforms::deterministic_seed_256;
use super::super::{ADAPTIVE_FRAME_SAMPLES, PEDESTAL_BIN_MONO, build_disjoint_comb_schedule};
use crate::proj::bundle::{
    ProjChunkInput, build_dnam_proj_container_with_dnam_bin, export_runtime_dnam,
};
use crate::proj::capsules::CalbChunk64B;
use crate::proj::directory::{ProjChunkKind, StmcTrajectoryWindow};
use crate::proj::schema::DnamProjManifest;
use crate::proj::vault::{
    initialize_backbone_dnam_bin_if_needed, solve_captures_batch_with_progress,
};
use crate::solver::{SolverOptions, TrainerProgressHandle, TrainingPhase, TrainingStatus};
use crate::targets::{StemResponse, StemStimulus, StemStimulusBatch};

/// Output of Mode-2 Sans-IO [`solve_from_responses`].
#[derive(Debug, Clone)]
pub struct BatchSolveReport {
    /// Validated single-file `.dnam-proj` (`DNPJ`) container bytes.
    pub proj_bytes: Vec<u8>,
    /// Exported runtime `.dnam` (`v2.0`) container bytes.
    pub runtime_dnam_bytes: Vec<u8>,
    /// Accumulated hardware safeguard warnings detected across batch stems.
    pub warnings: Vec<CaptureWarning>,
    /// Total stems sealed into `.dnam-proj`.
    pub stem_count: usize,
}

fn infer_batch_stem_windows_and_switches(
    manifest: &DnamProjManifest,
    base_ctrls: &[f32],
    stim: &StemStimulus,
) -> (
    Vec<StmcTrajectoryWindow>,
    BTreeMap<usize, String>,
    BTreeMap<String, serde_json::Value>,
) {
    let mut switch_overrides = BTreeMap::new();
    let mut user_meta = BTreeMap::new();

    if let Some([n0, n1]) = stim.freeze_transition_window {
        user_meta.insert(
            "freeze_transition_window".to_string(),
            serde_json::json!([n0, n1]),
        );
        let freeze_p = stim
            .control_trajectories
            .as_ref()
            .and_then(|trajs| {
                trajs.iter().position(|tr| {
                    let first = tr.first().copied().unwrap_or(0.0);
                    let last = tr.last().copied().unwrap_or(0.0);
                    (last - first).abs() > 1.0e-3
                })
            })
            .unwrap_or(0);
        let is_sw = manifest
            .base
            .controls_schema
            .get(freeze_p)
            .is_some_and(|c| c.kind == ControlKind::Switch);
        if is_sw
            && let Some(opt_name) = manifest.base.controls_schema[freeze_p]
                .declared_options
                .as_ref()
                .and_then(|o| o.get(1))
        {
            switch_overrides.insert(freeze_p, opt_name.clone());
        }
        let hi_val = stim.control_values.get(freeze_p).copied().unwrap_or(1.0);
        let windows = vec![
            StmcTrajectoryWindow {
                control_id: freeze_p as u16,
                ctrl_kind: u8::from(is_sw),
                active_opt: 0,
                u_phys: 0.0,
                window_weight: 1.0,
                emr_velocity: 0.1,
            },
            StmcTrajectoryWindow {
                control_id: freeze_p as u16,
                ctrl_kind: u8::from(is_sw),
                active_opt: u8::from(is_sw),
                u_phys: hi_val,
                window_weight: 1.0,
                emr_velocity: 0.1,
            },
        ];
        return (windows, switch_overrides, user_meta);
    }

    if let Some(ref trajs) = stim.control_trajectories
        && !trajs.is_empty()
    {
        let swept: Vec<(usize, f32, f32)> = trajs
            .iter()
            .enumerate()
            .filter_map(|(p, tr)| {
                let (&a, &b) = tr.first().zip(tr.last())?;
                ((b - a).abs() > 1.0e-5).then_some((p, a, b))
            })
            .collect();
        if !swept.is_empty() {
            let knots = (36 / swept.len()).clamp(2, 6);
            let mut windows = Vec::with_capacity(knots * swept.len());
            for k in 0..knots {
                let frac = (k as f32) / ((knots - 1) as f32);
                for &(p, a, b) in &swept {
                    windows.push(StmcTrajectoryWindow {
                        control_id: p as u16,
                        ctrl_kind: 0,
                        active_opt: 0,
                        u_phys: a + (b - a) * frac,
                        window_weight: 1.0,
                        emr_velocity: 1.0 / (knots as f32),
                    });
                }
            }
            return (windows, switch_overrides, user_meta);
        }
    }

    for (p, ctrl) in manifest.base.controls_schema.iter().enumerate() {
        if ctrl.kind == ControlKind::Switch {
            let opt_idx = stim
                .control_values
                .get(p)
                .map(|&v| v.round().max(0.0) as usize)
                .unwrap_or(0);
            if opt_idx > 0 {
                if let Some(opt_name) = ctrl
                    .declared_options
                    .as_ref()
                    .and_then(|opts| opts.get(opt_idx))
                {
                    switch_overrides.insert(p, opt_name.clone());
                }
                return (
                    vec![StmcTrajectoryWindow {
                        control_id: p as u16,
                        ctrl_kind: 1,
                        active_opt: opt_idx as u8,
                        u_phys: opt_idx as f32,
                        window_weight: 1.0,
                        emr_velocity: 0.0,
                    }],
                    switch_overrides,
                    user_meta,
                );
            }
        }
    }

    let parsed_stop_p = stim
        .stem_id
        .strip_prefix("stop_ctrl_")
        .and_then(|rest| rest.split('_').next())
        .and_then(|tok| tok.parse::<usize>().ok())
        .filter(|&p| p < manifest.base.controls_schema.len());
    let active_p = parsed_stop_p.or_else(|| {
        manifest
            .base
            .controls_schema
            .iter()
            .enumerate()
            .find_map(|(p, ctrl)| {
                (ctrl.kind == ControlKind::Range
                    && stim
                        .control_values
                        .get(p)
                        .zip(base_ctrls.get(p))
                        .is_some_and(|(&u, &def_u)| (u - def_u).abs() > 1.0e-5))
                .then_some(p)
            })
    });
    let p_id = active_p.unwrap_or(0);
    let u_val = stim
        .control_values
        .get(p_id)
        .or_else(|| stim.control_values.first())
        .copied()
        .unwrap_or(0.0);
    (
        vec![StmcTrajectoryWindow {
            control_id: p_id as u16,
            ctrl_kind: 0,
            active_opt: 0,
            u_phys: u_val,
            window_weight: 1.0,
            emr_velocity: 0.0,
        }],
        switch_overrides,
        user_meta,
    )
}

/// Mode 2 (Sans-IO Solve): Aligns & safeguards 1-or-2-pass batch responses across arbitrary
/// `8..384 kHz` device sample rates and seals `.dnam-proj` (`INPC`, `STMC`, `STAT`, `WGHT`) + `.dnam`.
pub fn solve_from_responses(
    manifest: DnamProjManifest,
    batches: &[(&StemStimulusBatch, &[StemResponse])],
    calb: Option<CalbChunk64B>,
) -> Result<BatchSolveReport, DnamError> {
    solve_from_responses_with_options_and_progress(
        manifest,
        batches,
        calb,
        SolverOptions::default(),
        &TrainerProgressHandle::default(),
    )
}

/// Variant of [`solve_from_responses`] overriding [`SolverOptions`] (e.g.
/// [`SolverOptions::fast_threshold_stop`]).
pub fn solve_from_responses_with_options(
    manifest: DnamProjManifest,
    batches: &[(&StemStimulusBatch, &[StemResponse])],
    calb: Option<CalbChunk64B>,
    options: SolverOptions,
) -> Result<BatchSolveReport, DnamError> {
    solve_from_responses_with_options_and_progress(
        manifest,
        batches,
        calb,
        options,
        &TrainerProgressHandle::default(),
    )
}

/// Variant of [`solve_from_responses`] emitting alignment and solver milestones into [`TrainerProgressHandle`].
pub fn solve_from_responses_with_progress(
    manifest: DnamProjManifest,
    batches: &[(&StemStimulusBatch, &[StemResponse])],
    calb: Option<CalbChunk64B>,
    progress: &TrainerProgressHandle,
) -> Result<BatchSolveReport, DnamError> {
    solve_from_responses_with_options_and_progress(
        manifest,
        batches,
        calb,
        SolverOptions::default(),
        progress,
    )
}

/// Variant of [`solve_from_responses`] accepting explicit [`SolverOptions`] and [`TrainerProgressHandle`].
pub fn solve_from_responses_with_options_and_progress(
    mut manifest: DnamProjManifest,
    batches: &[(&StemStimulusBatch, &[StemResponse])],
    calb: Option<CalbChunk64B>,
    options: SolverOptions,
    progress: &TrainerProgressHandle,
) -> Result<BatchSolveReport, DnamError> {
    if batches.is_empty() {
        return Err(DnamError::SchemaValidationError(
            "solve_from_responses requires at least one stimulus/response batch".to_string(),
        ));
    }
    progress.emit_phase(TrainingStatus::Running, TrainingPhase::Capture, 40);
    manifest.stems_registry.clear();
    let mut init_chunks = Vec::new();
    if let Some(c) = calb {
        init_chunks.push(ProjChunkInput {
            kind: ProjChunkKind::Calb,
            chunk_id: 0,
            payload: c.to_bytes().to_vec(),
        });
    }
    let seeded_dbin = initialize_backbone_dnam_bin_if_needed(None)?;
    let mut proj_bytes =
        build_dnam_proj_container_with_dnam_bin(&mut manifest, &init_chunks, &seeded_dbin)?;

    let seed_256 = deterministic_seed_256(0xACE5_2026_BA7C);
    let empty_mask = BTreeSet::new();
    let sched =
        build_disjoint_comb_schedule(48_000, false, Some(PEDESTAL_BIN_MONO), &empty_mask, &[]);
    let base_ctrls = default_control_vector(&manifest);
    let loopback_inverse = manifest
        .calibration_summary
        .as_ref()
        .and_then(|c| c.loopback_inverse);
    let mut inpc_built: Option<Vec<u8>> = None;
    let mut warnings = Vec::new();
    let mut specs = Vec::new();
    let mut shared_align: Option<(f64, bool)> = None;

    for &(batch, resps) in batches {
        if batch.stems.len() != resps.len() {
            return Err(DnamError::SchemaValidationError(format!(
                "batch stimulus count ({}) != response count ({})",
                batch.stems.len(),
                resps.len()
            )));
        }
        for (stim, resp) in batch.stems.iter().zip(resps) {
            let dry_48k_l = normalize_stem_channel_to_48k(&stim.in_1, stim.sample_rate_hz);
            let dry_48k_r = stim
                .in_2
                .as_ref()
                .map(|r| normalize_stem_channel_to_48k(r, stim.sample_rate_hz));
            let wet_48k_l = normalize_stem_channel_to_48k(&resp.out_1, resp.sample_rate_hz);
            let wet_48k_r = resp
                .out_2
                .as_ref()
                .map(|r| normalize_stem_channel_to_48k(r, resp.sample_rate_hz));

            if dry_48k_l.len() < CORESET_A5_FRAMES_48K || wet_48k_l.len() < CORESET_A5_FRAMES_48K {
                return Err(DnamError::SchemaValidationError(format!(
                    "stem '{}' shorter than {} coreset frames at 48 kHz",
                    stim.stem_id, CORESET_A5_FRAMES_48K
                )));
            }
            let mut sg = SafeguardState::new(
                stim.stem_id.clone(),
                false,
                calb.map_or(-100.0, |c| c.noise_floor_dbfs),
            );
            let comb_off = if dry_48k_l.len() >= CORESET_WITH_SETTLE_48K + ADAPTIVE_FRAME_SAMPLES
                && wet_48k_l.len() >= CORESET_WITH_SETTLE_48K + ADAPTIVE_FRAME_SAMPLES
            {
                CORESET_WITH_SETTLE_48K
            } else {
                0
            };
            if dry_48k_l.len() >= comb_off + ADAPTIVE_FRAME_SAMPLES
                && wet_48k_l.len() >= comb_off + ADAPTIVE_FRAME_SAMPLES
            {
                let _ = evaluate_frame_safeguards(
                    &mut sg,
                    0,
                    &dry_48k_l[comb_off..comb_off + ADAPTIVE_FRAME_SAMPLES],
                    &wet_48k_l[comb_off..comb_off + ADAPTIVE_FRAME_SAMPLES],
                    wet_48k_r.as_deref().map(|r| {
                        let end = (comb_off + ADAPTIVE_FRAME_SAMPLES).min(r.len());
                        let st = comb_off.min(end);
                        &r[st..end]
                    }),
                    &sched,
                );
            }
            warnings.extend(sg.warnings);

            let (windows, sw_overrides, mut user_meta) =
                infer_batch_stem_windows_and_switches(&manifest, &base_ctrls, stim);
            let is_star = specs.is_empty();
            let is_freeze = stim.freeze_transition_window.is_some();
            let tail_start = (comb_off + 6 * ADAPTIVE_FRAME_SAMPLES).min(wet_48k_l.len());
            let lfo_probe_start = comb_off + 14 * ADAPTIVE_FRAME_SAMPLES;
            let lfo_probe_common = dry_48k_l
                .len()
                .min(wet_48k_l.len())
                .saturating_sub(lfo_probe_start);
            let has_appended_lfo_probe = is_star
                && comb_off > 0
                && lfo_probe_common >= 48_000
                && dry_48k_l.len() >= lfo_probe_start
                && tail_start + 1_024 < lfo_probe_start
                && dry_48k_l[tail_start + 512..lfo_probe_start - 512]
                    .iter()
                    .all(|&x| x.abs() < 1.0e-3);
            let seal_dry_len = if has_appended_lfo_probe {
                lfo_probe_start
            } else {
                dry_48k_l.len()
            };
            let seal_wet_len = if has_appended_lfo_probe {
                wet_48k_l.len().min(lfo_probe_start)
            } else {
                wet_48k_l.len()
            };
            let meta = build_controls_meta_map(&manifest, &stim.control_values, &sw_overrides);
            let (inpc, mut spec, lag, pol) = align_full_stem_and_seal_vault_with_override(
                StemSealRequest {
                    stem_id: &stim.stem_id,
                    is_reference_pivot: is_star,
                    seed_256: &seed_256,
                    carrier_bins: &sched.carrier_bins,
                    valid_frames: 2,
                    dry_48k_l: &dry_48k_l[..seal_dry_len],
                    dry_48k_r: dry_48k_r
                        .as_deref()
                        .map(|r| &r[..r.len().min(seal_dry_len)]),
                    wet_48k_l: &wet_48k_l[..seal_wet_len],
                    wet_48k_r: wet_48k_r
                        .as_deref()
                        .map(|r| &r[..r.len().min(seal_wet_len)]),
                    windows,
                    controls_meta: meta,
                    user_metadata: BTreeMap::new(),
                    loopback_inverse: loopback_inverse.as_ref(),
                },
                if is_star || is_freeze {
                    None
                } else {
                    shared_align
                },
            )?;
            if is_star {
                shared_align = Some((lag, pol));
                let coreset_end = CORESET_WITH_SETTLE_48K
                    .min(dry_48k_l.len())
                    .min(wet_48k_l.len());
                let coreset_dry_l = &dry_48k_l[..coreset_end];
                let coreset_dry_r = dry_48k_r.as_deref().map(|r| &r[..coreset_end.min(r.len())]);
                let coreset_wet_l = &wet_48k_l[..coreset_end];
                let coreset_wet_r = wet_48k_r.as_deref().map(|r| &r[..coreset_end.min(r.len())]);
                let comb_end = (comb_off + ADAPTIVE_FRAME_SAMPLES)
                    .min(dry_48k_l.len())
                    .min(wet_48k_l.len());
                let comb_dry_l = &dry_48k_l[comb_off.min(comb_end)..comb_end];
                let comb_wet_l = &wet_48k_l[comb_off.min(comb_end)..comb_end];
                let comb_wet_r = wet_48k_r.as_deref().map(|r| {
                    let end = (comb_off + ADAPTIVE_FRAME_SAMPLES).min(r.len());
                    let st = comb_off.min(end);
                    &r[st..end]
                });
                let tail_end = (tail_start + 8 * ADAPTIVE_FRAME_SAMPLES).min(wet_48k_l.len());
                let tail_wet_l = &wet_48k_l[tail_start..tail_end];
                let tail_wet_r = wet_48k_r.as_deref().map(|r| {
                    let re = tail_end.min(r.len());
                    let rs = tail_start.min(re);
                    &r[rs..re]
                });
                let (lfo_probe_dry_l, lfo_probe_wet_l, lfo_probe_wet_r) =
                    if lfo_probe_common >= 48_000 {
                        let e = lfo_probe_start + lfo_probe_common;
                        (
                            Some(&dry_48k_l[lfo_probe_start..e]),
                            Some(&wet_48k_l[lfo_probe_start..e]),
                            wet_48k_r
                                .as_deref()
                                .filter(|r| r.len() >= e)
                                .map(|r| &r[lfo_probe_start..e]),
                        )
                    } else {
                        (None, None, None)
                    };
                let phys = extract_star_physics_from_input(&StarAudioProbeInput {
                    coreset_dry_l,
                    coreset_dry_r,
                    coreset_wet_l,
                    coreset_wet_r,
                    comb_dry_l,
                    comb_wet_l,
                    comb_wet_r,
                    tail_wet_l,
                    tail_wet_r,
                    lfo_probe_dry_l,
                    lfo_probe_wet_l,
                    lfo_probe_wet_r,
                    carrier_bins: &sched.carrier_bins,
                });
                spec.extracted_physics = Some(phys.extracted);
                user_meta.extend(phys.metadata);
            }
            spec.user_metadata = user_meta;
            if inpc_built.is_none() {
                inpc_built = Some(inpc);
            }
            specs.push(spec);
        }
    }

    let stem_count = specs.len();
    progress.emit_phase(TrainingStatus::Running, TrainingPhase::Capture, 300);
    proj_bytes = solve_captures_batch_with_progress(
        &proj_bytes,
        specs,
        inpc_built.as_deref(),
        options,
        &progress.subrange(300, 960),
    )?;
    let runtime_dnam_bytes = export_runtime_dnam(&proj_bytes, None)?;
    progress.emit_phase(TrainingStatus::Completed, TrainingPhase::Completed, 1_000);
    Ok(BatchSolveReport {
        proj_bytes,
        runtime_dnam_bytes,
        warnings,
        stem_count,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stimulus::batch::generate::{BatchStimulusOptions, generate_stimulus_batch};
    use crate::stimulus::laws::TopologyProbeMode;
    use serde_json::json;

    fn mk_range(id: &str, lo: f32, hi: f32, def: f32) -> dnam_engine::schema::ControlSchemaDef {
        serde_json::from_value(json!({
            "id": id,
            "name": id,
            "type": "range",
            "lobatto_degree": 2,
            "declared_range": [lo, hi],
            "safe_clamped_range": [lo, hi],
            "default": def
        }))
        .unwrap()
    }

    fn mk_switch(id: &str, opts: &[&str], def: usize) -> dnam_engine::schema::ControlSchemaDef {
        serde_json::from_value(json!({
            "id": id,
            "name": id,
            "type": "switch",
            "declared_options": opts,
            "active_options": opts,
            "default": def
        }))
        .unwrap()
    }

    #[test]
    fn test_infer_batch_stem_windows_and_switches_branches() {
        let mut manifest = DnamProjManifest::default_reference();
        manifest.base.controls_schema = vec![
            mk_range("drive", 0.0, 1.0, 0.25),
            mk_switch("chan", &["Clean", "Crunch"], 0),
        ];
        let base = default_control_vector(&manifest);

        // Freeze transition on Switch
        let sw_freeze = StemStimulus {
            stem_id: "freeze_sw".to_string(),
            sample_rate_hz: 48_000,
            in_1: vec![0.0; 16],
            in_2: None,
            in_3: None,
            in_4: None,
            control_values: vec![0.25, 1.0],
            control_trajectories: Some(vec![vec![0.25; 16], vec![0.0, 1.0]]),
            freeze_transition_window: Some([4, 12]),
        };
        let (w_frz, ov_frz, meta_frz) =
            infer_batch_stem_windows_and_switches(&manifest, &base, &sw_freeze);
        assert_eq!(w_frz.len(), 2);
        assert_eq!(ov_frz.get(&1).map(String::as_str), Some("Crunch"));
        assert!(meta_frz.contains_key("freeze_transition_window"));

        // Continuous trajectory sweep
        let sweep = StemStimulus {
            stem_id: "sweep_ctrl_0".to_string(),
            sample_rate_hz: 48_000,
            in_1: vec![0.0; 16],
            in_2: None,
            in_3: None,
            in_4: None,
            control_values: vec![1.0, 0.0],
            control_trajectories: Some(vec![vec![0.0, 1.0], vec![0.0, 0.0]]),
            freeze_transition_window: None,
        };
        let (w_swp, _, _) = infer_batch_stem_windows_and_switches(&manifest, &base, &sweep);
        assert_eq!(w_swp.len(), 6);

        // Switch discrete stem
        let sw_stem = StemStimulus {
            stem_id: "switch_1_opt_1".to_string(),
            sample_rate_hz: 48_000,
            in_1: vec![0.0; 16],
            in_2: None,
            in_3: None,
            in_4: None,
            control_values: vec![0.25, 1.0],
            control_trajectories: None,
            freeze_transition_window: None,
        };
        let (w_sw, ov_sw, _) = infer_batch_stem_windows_and_switches(&manifest, &base, &sw_stem);
        assert_eq!(w_sw[0].ctrl_kind, 1);
        assert_eq!(ov_sw.get(&1).map(String::as_str), Some("Crunch"));

        // Stop control parsed & delta-fallback paths
        let stop_stem = StemStimulus {
            stem_id: "stop_ctrl_0_1".to_string(),
            sample_rate_hz: 48_000,
            in_1: vec![0.0; 16],
            in_2: None,
            in_3: None,
            in_4: None,
            control_values: vec![0.9, 0.0],
            control_trajectories: None,
            freeze_transition_window: None,
        };
        let (w_stop, _, _) = infer_batch_stem_windows_and_switches(&manifest, &base, &stop_stem);
        assert_eq!((w_stop[0].control_id, w_stop[0].u_phys), (0, 0.9));

        let delta_stem = StemStimulus {
            stem_id: "custom_stem".to_string(),
            ..stop_stem
        };
        let (w_del, _, _) = infer_batch_stem_windows_and_switches(&manifest, &base, &delta_stem);
        assert_eq!(w_del[0].control_id, 0);
    }

    #[test]
    fn test_solve_from_responses_guards_and_fast_threshold_solve() {
        let manifest = DnamProjManifest::default_reference();
        assert!(
            solve_from_responses_with_options(
                manifest.clone(),
                &[],
                None,
                SolverOptions::fast_threshold_stop()
            )
            .is_err()
        );

        let batch = generate_stimulus_batch(
            &manifest,
            &BatchStimulusOptions {
                topology_mode: TopologyProbeMode::Mono1To1,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(
            solve_from_responses_with_progress(
                manifest.clone(),
                &[(&batch, &[])],
                None,
                &TrainerProgressHandle::default()
            )
            .is_err()
        );

        let short_resps = vec![StemResponse {
            stem_id: "reference_pivot".to_string(),
            sample_rate_hz: 48_000,
            out_1: vec![0.0; 128],
            out_2: None,
            out_3: None,
            out_4: None,
            internal_nodes: BTreeMap::new(),
        }];
        assert!(
            solve_from_responses_with_options(
                manifest.clone(),
                &[(&batch, &short_resps)],
                None,
                SolverOptions::fast_threshold_stop()
            )
            .is_err()
        );

        let calb = CalbChunk64B {
            sample_rate_device_hz: 48_000,
            bit_depth_code: 4,
            polarity_inverted: false,
            loopback_lag_samples: 0.0,
            signed_gain: 1.0,
            input_reference_dbfs: -18.0,
            noise_floor_dbfs: -96.0,
        };
        let mut mini_batch = batch;
        let star = &mut mini_batch.stems[0];
        let keep_len = CORESET_WITH_SETTLE_48K + ADAPTIVE_FRAME_SAMPLES;
        star.in_1.truncate(keep_len);
        let resps = vec![StemResponse {
            stem_id: star.stem_id.clone(),
            sample_rate_hz: 48_000,
            out_1: star.in_1.iter().map(|&x| 0.7 * x).collect(),
            out_2: None,
            out_3: None,
            out_4: None,
            internal_nodes: BTreeMap::new(),
        }];
        let rep = solve_from_responses_with_options(
            manifest,
            &[(&mini_batch, &resps)],
            Some(calb),
            SolverOptions::fast_threshold_stop(),
        )
        .unwrap();
        assert_eq!(rep.stem_count, 1);
        assert!(!rep.runtime_dnam_bytes.is_empty());
    }
}
