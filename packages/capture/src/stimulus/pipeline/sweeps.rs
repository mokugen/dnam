#![forbid(unsafe_code)]
#![warn(missing_docs, missing_debug_implementations)]
//! Hub-Free 9-Knot Symmetric V-Fold Sweep, Strength-2 OA Switch Anchor, Default-Boundary
//! Supervision, and Pullback Fisher D-Optimal Multi-Control Probe Capturers
//! (`stimulus::pipeline::sweeps`).

use std::collections::BTreeMap;

use dnam_engine::schema::DnamError;
use zerocopy::FromBytes;
use zerocopy::byteorder::little_endian::F32;

use crate::proj::directory::StmcTrajectoryWindow;
use crate::proj::schema::{DnamProjManifest, LoopbackInverseFilter};
use crate::proj::vault::VaultCaptureSpec;
use crate::targets::DistillationTarget;

use super::AdaptiveTrainingOptions;
use super::fullband::{
    FullbandStemRequest, FullbandVFoldStemRequest, render_and_seal_fullband_stem,
    render_and_seal_fullband_vfold_stem,
};
use super::hub_free_plan::{
    PlannedStationaryStem, PlannedVFoldSweep, WaveAVFoldProfile, build_hub_free_capture_plan,
    ctrls_to_pafa_pose, extract_wave_a_vfold_profile_from_stem,
    select_pafa_closed_loop_wave_b_probes,
};
use super::stems::{
    render_endpoint_probe_48k, run_single_closed_loop_stem, spectral_tilt_from_stmc_4096,
};
use super::thermal_conditioning::PeriodicThermalPilotSession;
use crate::stimulus::StimulusConfig;
use crate::stimulus::batch::{build_controls_meta_map, control_declared_bounds};
use crate::stimulus::fft::{ADAPTIVE_FRAME_SAMPLES, DisjointCombSchedule};
use crate::stimulus::laws::{
    SweepExecutionMode, classify_knob_from_endpoint_probe, select_sweep_execution_mode,
};
use crate::stimulus::safeguards::CaptureWarning;
use crate::stimulus::sealing::SharedStemAlignment;

/// Shared immutable context passed across hub-free V-fold sweep, switch, and D-optimal capturers.
pub(super) struct SweepCaptureContext<'a> {
    pub manifest: &'a DnamProjManifest,
    pub options: &'a AdaptiveTrainingOptions,
    pub base_ctrls: &'a [f32],
    pub seed_256: &'a [u8; 256],
    pub probe_sched: &'a DisjointCombSchedule,
    pub probe_dry_l_48k: &'a [f32],
    pub star_probe_wet_l: &'a [f32],
    pub full_dry_pair: &'a Option<(Vec<f32>, Option<Vec<f32>>)>,
    pub full_dry_aux: &'a Option<Vec<f32>>,
    pub shared_align_stereo: SharedStemAlignment,
    pub shared_align: Option<(f64, bool)>,
    pub star_tilt: f64,
    pub noise_floor_dbfs: f32,
    pub loopback_inverse: Option<&'a LoopbackInverseFilter>,
    pub presoak_48k: Option<&'a [f32]>,
}

/// Captured 1D sweep/stop, switch OA, and default-boundary outputs returned to Mode-1 pipeline.
pub(super) struct SweepStageOutput {
    pub specs: Vec<VaultCaptureSpec>,
    pub warnings: Vec<CaptureWarning>,
    pub active_range_indices: Vec<usize>,
    pub shape_spread_by_ctrl: Vec<f64>,
    pub wave_a_profiles: Vec<WaveAVFoldProfile>,
}

fn capture_stationary_planned_stem(
    target: &mut dyn DistillationTarget,
    ctx: &SweepCaptureContext<'_>,
    planned: &PlannedStationaryStem,
    active_control_id: u16,
    ctrl_kind: u8,
    active_opt: u8,
    u_phys: f32,
) -> Result<(VaultCaptureSpec, Vec<CaptureWarning>), DnamError> {
    let meta = build_controls_meta_map(ctx.manifest, &planned.ctrls, &planned.switch_map);
    let windows = vec![StmcTrajectoryWindow {
        control_id: active_control_id,
        ctrl_kind,
        active_opt,
        u_phys,
        window_weight: 1.0,
        emr_velocity: 0.0,
    }];
    if let Some((fb_l, fb_r)) = ctx.full_dry_pair {
        let (_, fb_spec) = render_and_seal_fullband_stem(
            target,
            FullbandStemRequest {
                stem_id: &planned.stem_id,
                sample_rate_hz: ctx.options.sample_rate_hz,
                topology_mode: ctx.options.topology_mode,
                seed_256: ctx.seed_256,
                carrier_bins: &ctx.probe_sched.carrier_bins,
                valid_frames: 6,
                full_dry_l_48k: fb_l,
                full_dry_r_48k: fb_r.as_deref(),
                aux_in_3_48k: ctx.full_dry_aux.as_deref(),
                ctrl_start: &planned.ctrls,
                ctrl_end: None,
                is_reference_pivot: false,
                windows,
                controls_meta: meta,
                user_metadata: BTreeMap::new(),
                shared_align: ctx.shared_align_stereo,
                optional_spcm: None,
                pre_extracted_physics: None,
                pre_rendered_aligned_wet: None,
                loopback_inverse: ctx.loopback_inverse,
                presoak_48k: ctx.presoak_48k,
            },
        )?;
        Ok((fb_spec, Vec::new()))
    } else {
        let cfg = StimulusConfig {
            stem_id: planned.stem_id.clone(),
            sample_rate_hz: ctx.options.sample_rate_hz,
            topology_mode: ctx.options.topology_mode,
            control_values: planned.ctrls.clone(),
            sweep_end_control_values: None,
            active_control_id,
            is_master_volume_sweep: false,
            fixed_duration: ctx.options.fixed_duration,
            max_frames: 6,
            max_tail_frames: 2,
            noise_floor_dbfs: ctx.noise_floor_dbfs,
            seed_256: *ctx.seed_256,
        };
        let (_, mut cl_spec, warns, _, _, _) =
            run_single_closed_loop_stem(target, cfg, false, meta, ctx.shared_align, None)?;
        cl_spec.windows = windows;
        Ok((cl_spec, warns))
    }
}

fn capture_vfold_range_sweep(
    target: &mut dyn DistillationTarget,
    ctx: &SweepCaptureContext<'_>,
    sw: &PlannedVFoldSweep,
    out: &mut SweepStageOutput,
    mut pilot_session: Option<&mut PeriodicThermalPilotSession>,
    stem_counter: &mut usize,
) -> Result<(), DnamError> {
    let p_idx = sw.ctrl_idx;
    let ctrl = &ctx.manifest.base.controls_schema[p_idx];
    let (lo, hi) = control_declared_bounds(ctrl);
    let probe_u = if (lo - ctx.base_ctrls[p_idx]).abs() >= (hi - ctx.base_ctrls[p_idx]).abs() {
        lo
    } else {
        hi
    };
    let mut probe_v = sw.companion_ctrls.clone();
    probe_v[p_idx] = probe_u;
    let (end_probe_wet, _) = render_endpoint_probe_48k(
        target,
        ctx.probe_dry_l_48k,
        ctx.options.sample_rate_hz,
        ctx.options.topology_mode,
        &probe_v,
    )?;
    let ep = classify_knob_from_endpoint_probe(
        ctx.star_probe_wet_l,
        &end_probe_wet,
        ADAPTIVE_FRAME_SAMPLES,
        ctx.probe_sched,
    );
    let is_master = ep.is_master_volume_stage;
    let probe_spread = ep.spectral_shape_spread;
    let mode =
        select_sweep_execution_mode(ep.delta_t_mem_ms, ep.knob_class, ctx.options.prefer_mode_b);

    if mode == SweepExecutionMode::ModeAContinuousSweep {
        let meta = build_controls_meta_map(ctx.manifest, &sw.companion_ctrls, &sw.switch_map);
        let vfold_windows: Vec<StmcTrajectoryWindow> = sw
            .knot_u_phys
            .iter()
            .map(|&u_phys| StmcTrajectoryWindow {
                control_id: p_idx as u16,
                ctrl_kind: 0,
                active_opt: 0,
                u_phys,
                window_weight: 1.0,
                emr_velocity: 0.25,
            })
            .collect();
        let (spec, tilt) = if let Some((fb_l, fb_r)) = ctx.full_dry_pair {
            let (_, fb_spec) = render_and_seal_fullband_vfold_stem(
                target,
                FullbandVFoldStemRequest {
                    stem_id: &format!("sweep_ctrl_{p_idx}"),
                    sample_rate_hz: ctx.options.sample_rate_hz,
                    topology_mode: ctx.options.topology_mode,
                    seed_256: ctx.seed_256,
                    carrier_bins: &ctx.probe_sched.carrier_bins,
                    valid_frames: ctx.options.max_frames_per_stem.max(6),
                    full_dry_l_48k: fb_l,
                    full_dry_r_48k: fb_r.as_deref(),
                    aux_in_3_48k: ctx.full_dry_aux.as_deref(),
                    knot_vectors: &sw.knot_vectors,
                    windows: vfold_windows,
                    controls_meta: meta,
                    shared_align: ctx.shared_align_stereo,
                    loopback_inverse: ctx.loopback_inverse,
                },
            )?;
            let fb_tilt = spectral_tilt_from_stmc_4096(&fb_spec.spectral_summary_4096);
            if let Ok(words) = <[F32] as FromBytes>::ref_from_bytes(&fb_spec.wet_coreset_fp32) {
                if fb_spec.is_stereo {
                    let pairs = words.as_chunks::<2>().0;
                    let wl: Vec<f32> = pairs.iter().map(|c| c[0].get()).collect();
                    let wr: Vec<f32> = pairs.iter().map(|c| c[1].get()).collect();
                    out.wave_a_profiles
                        .push(extract_wave_a_vfold_profile_from_stem(
                            p_idx,
                            fb_l,
                            &wl,
                            Some(&wr),
                        ));
                } else {
                    let wl: Vec<f32> = words.iter().map(|w| w.get()).collect();
                    out.wave_a_profiles
                        .push(extract_wave_a_vfold_profile_from_stem(
                            p_idx, fb_l, &wl, None,
                        ));
                }
            }
            (fb_spec, fb_tilt)
        } else {
            let mut start_v = sw.companion_ctrls.clone();
            let mut end_v = sw.companion_ctrls.clone();
            start_v[p_idx] = lo;
            end_v[p_idx] = hi;
            let cfg = StimulusConfig {
                stem_id: format!("sweep_ctrl_{p_idx}"),
                sample_rate_hz: ctx.options.sample_rate_hz,
                topology_mode: ctx.options.topology_mode,
                control_values: start_v,
                sweep_end_control_values: Some(end_v),
                active_control_id: p_idx as u16,
                is_master_volume_sweep: is_master,
                fixed_duration: ctx.options.fixed_duration,
                max_frames: ctx.options.max_frames_per_stem.max(6),
                max_tail_frames: 2,
                noise_floor_dbfs: ctx.noise_floor_dbfs,
                seed_256: *ctx.seed_256,
            };
            let (_, mut cl_spec, warns, cl_tilt, _, _) =
                run_single_closed_loop_stem(target, cfg, false, meta, ctx.shared_align, None)?;
            cl_spec.windows = vec![
                StmcTrajectoryWindow {
                    control_id: p_idx as u16,
                    ctrl_kind: 0,
                    active_opt: 0,
                    u_phys: lo,
                    window_weight: 1.0,
                    emr_velocity: 0.1,
                },
                StmcTrajectoryWindow {
                    control_id: p_idx as u16,
                    ctrl_kind: 0,
                    active_opt: 0,
                    u_phys: hi,
                    window_weight: 1.0,
                    emr_velocity: 0.1,
                },
            ];
            out.warnings.extend(warns);
            (cl_spec, cl_tilt)
        };
        out.shape_spread_by_ctrl[p_idx] = (tilt - ctx.star_tilt).abs().max(probe_spread);
        out.specs.push(spec);
        *stem_counter += 1;
        if let Some(session) = pilot_session.as_deref_mut() {
            session.on_physical_stem_captured(target, *stem_counter)?;
        }
        return Ok(());
    }

    // Mode B stationary stops: interior-anchored companion pose spanning full `[lo, hi]`.
    let mut tilts = Vec::new();
    let span = (hi - lo).max(1.0e-6);
    let mid_u = 0.5 * (lo + hi);
    let stops = if (ctx.base_ctrls[p_idx] - lo).abs() < 0.08 * span {
        [mid_u, hi]
    } else if (ctx.base_ctrls[p_idx] - hi).abs() < 0.08 * span {
        [lo, mid_u]
    } else {
        [lo, hi]
    };
    for (s_idx, &stop_u) in stops.iter().enumerate() {
        let mut v = sw.companion_ctrls.clone();
        v[p_idx] = stop_u;
        let meta = build_controls_meta_map(ctx.manifest, &v, &sw.switch_map);
        let (spec, tilt) = if let Some((fb_l, fb_r)) = ctx.full_dry_pair {
            let stop_windows = vec![StmcTrajectoryWindow {
                control_id: p_idx as u16,
                ctrl_kind: 0,
                active_opt: 0,
                u_phys: stop_u,
                window_weight: 1.0,
                emr_velocity: 0.0,
            }];
            let (_, fb_spec) = render_and_seal_fullband_stem(
                target,
                FullbandStemRequest {
                    stem_id: &format!("stop_ctrl_{p_idx}_{s_idx}"),
                    sample_rate_hz: ctx.options.sample_rate_hz,
                    topology_mode: ctx.options.topology_mode,
                    seed_256: ctx.seed_256,
                    carrier_bins: &ctx.probe_sched.carrier_bins,
                    valid_frames: 8,
                    full_dry_l_48k: fb_l,
                    full_dry_r_48k: fb_r.as_deref(),
                    aux_in_3_48k: ctx.full_dry_aux.as_deref(),
                    ctrl_start: &v,
                    ctrl_end: None,
                    is_reference_pivot: false,
                    windows: stop_windows,
                    controls_meta: meta,
                    user_metadata: BTreeMap::new(),
                    shared_align: ctx.shared_align_stereo,
                    optional_spcm: None,
                    pre_extracted_physics: None,
                    pre_rendered_aligned_wet: None,
                    loopback_inverse: ctx.loopback_inverse,
                    presoak_48k: ctx.presoak_48k,
                },
            )?;
            let fb_tilt = spectral_tilt_from_stmc_4096(&fb_spec.spectral_summary_4096);
            if let Ok(words) = <[F32] as FromBytes>::ref_from_bytes(&fb_spec.wet_coreset_fp32) {
                if fb_spec.is_stereo {
                    let pairs = words.as_chunks::<2>().0;
                    let wl: Vec<f32> = pairs.iter().map(|c| c[0].get()).collect();
                    let wr: Vec<f32> = pairs.iter().map(|c| c[1].get()).collect();
                    out.wave_a_profiles
                        .push(extract_wave_a_vfold_profile_from_stem(
                            p_idx,
                            fb_l,
                            &wl,
                            Some(&wr),
                        ));
                } else {
                    let wl: Vec<f32> = words.iter().map(|w| w.get()).collect();
                    out.wave_a_profiles
                        .push(extract_wave_a_vfold_profile_from_stem(
                            p_idx, fb_l, &wl, None,
                        ));
                }
            }
            (fb_spec, fb_tilt)
        } else {
            let cfg = StimulusConfig {
                stem_id: format!("stop_ctrl_{p_idx}_{s_idx}"),
                sample_rate_hz: ctx.options.sample_rate_hz,
                topology_mode: ctx.options.topology_mode,
                control_values: v,
                sweep_end_control_values: None,
                active_control_id: p_idx as u16,
                is_master_volume_sweep: is_master,
                fixed_duration: ctx.options.fixed_duration,
                max_frames: 8,
                max_tail_frames: 2,
                noise_floor_dbfs: ctx.noise_floor_dbfs,
                seed_256: *ctx.seed_256,
            };
            let (_, cl_spec, warns, cl_tilt, _, _) =
                run_single_closed_loop_stem(target, cfg, false, meta, ctx.shared_align, None)?;
            out.warnings.extend(warns);
            (cl_spec, cl_tilt)
        };
        tilts.push(tilt);
        out.specs.push(spec);
        *stem_counter += 1;
        if let Some(session) = pilot_session.as_deref_mut() {
            session.on_physical_stem_captured(target, *stem_counter)?;
        }
    }
    out.shape_spread_by_ctrl[p_idx] = (tilts[tilts.len() - 1] - tilts[0]).abs().max(probe_spread);
    Ok(())
}

/// Captures hub-free 9-knot symmetric V-fold `Range` sweeps (or Mode-B stops), exhaustive /
/// Strength-2 OA `Switch` anchors, and the optional default-boundary supervision stem.
pub(super) fn capture_range_and_switch_stems(
    target: &mut dyn DistillationTarget,
    ctx: &SweepCaptureContext<'_>,
    mut pilot_session: Option<&mut PeriodicThermalPilotSession>,
    stem_counter: &mut usize,
) -> Result<SweepStageOutput, DnamError> {
    let is_stereo_out = ctx.manifest.base.io_config.output_mode != "mono";
    let plan = build_hub_free_capture_plan(
        ctx.manifest,
        ctx.base_ctrls,
        is_stereo_out,
        ctx.options.coreset_frames_48k,
    );
    let mut out = SweepStageOutput {
        specs: Vec::new(),
        warnings: Vec::new(),
        active_range_indices: plan.vfold_sweeps.iter().map(|sw| sw.ctrl_idx).collect(),
        shape_spread_by_ctrl: vec![0.0_f64; ctx.manifest.base.controls_schema.len()],
        wave_a_profiles: Vec::new(),
    };

    for sw in &plan.vfold_sweeps {
        capture_vfold_range_sweep(
            target,
            ctx,
            sw,
            &mut out,
            pilot_session.as_deref_mut(),
            stem_counter,
        )?;
    }

    for anchor in &plan.switch_anchors {
        let first_sw = anchor.switch_map.keys().next().copied().unwrap_or(0);
        let opt_val = anchor.ctrls.get(first_sw).copied().unwrap_or(0.0).round() as u8;
        let (spec, warns) = capture_stationary_planned_stem(
            target,
            ctx,
            anchor,
            first_sw as u16,
            1,
            opt_val,
            f32::from(opt_val),
        )?;
        out.warnings.extend(warns);
        out.specs.push(spec);
        *stem_counter += 1;
        if let Some(session) = pilot_session.as_deref_mut() {
            session.on_physical_stem_captured(target, *stem_counter)?;
        }
    }

    if let Some(ref def_stem) = plan.default_boundary_stem {
        let u0 = def_stem.ctrls.first().copied().unwrap_or(0.0);
        let (spec, warns) = capture_stationary_planned_stem(target, ctx, def_stem, 0, 0, 0, u0)?;
        out.warnings.extend(warns);
        out.specs.push(spec);
        *stem_counter += 1;
        if let Some(session) = pilot_session {
            session.on_physical_stem_captured(target, *stem_counter)?;
        }
    }

    Ok(out)
}

/// Captures `1..=2` active `PAFA` interior probes (`+0` extra total stems): when empirical Wave-A
/// V-fold ERB/gain profiles are present, runs mid-session closed-loop `< 1.5 ms` Wave-B placement
/// targeting `10A` audio-taper pot cliffs and non-additive 2D/3D interaction ridges; otherwise falls
/// back to open-loop isotropic `PAFA`.
pub(super) fn capture_hadamard_diagonal_stems(
    target: &mut dyn DistillationTarget,
    ctx: &SweepCaptureContext<'_>,
    active_range_indices: &[usize],
    shape_spread_by_ctrl: &[f64],
    wave_a_profiles: &[WaveAVFoldProfile],
    mut pilot_session: Option<&mut PeriodicThermalPilotSession>,
    stem_counter: &mut usize,
) -> Result<(Vec<VaultCaptureSpec>, Vec<CaptureWarning>, usize, usize), DnamError> {
    let total_possible_pairs = if active_range_indices.len() >= 2 {
        (active_range_indices.len() * (active_range_indices.len() - 1)) / 2
    } else {
        0
    };
    if active_range_indices.len() < 2 {
        return Ok((Vec::new(), Vec::new(), 0, 0));
    }

    let _ = shape_spread_by_ctrl;
    let is_stereo_out = ctx.manifest.base.io_config.output_mode != "mono";
    let plan = build_hub_free_capture_plan(
        ctx.manifest,
        ctx.base_ctrls,
        is_stereo_out,
        ctx.options.coreset_frames_48k,
    );
    let open_loop_probes = if active_range_indices.len() == plan.vfold_sweeps.len()
        && active_range_indices
            .iter()
            .zip(plan.vfold_sweeps.iter())
            .all(|(&idx, sw)| idx == sw.ctrl_idx)
    {
        plan.pafa_probes
    } else {
        super::hub_free_plan::select_pafa_open_loop_probes(
            ctx.manifest,
            ctx.base_ctrls,
            active_range_indices,
            &[],
        )
    };
    let probes = if !wave_a_profiles.is_empty() && !open_loop_probes.is_empty() {
        let mut planned_poses = Vec::with_capacity(
            1 + plan.vfold_sweeps.len() * 5
                + plan.switch_anchors.len()
                + usize::from(plan.default_boundary_stem.is_some()),
        );
        planned_poses.push(ctrls_to_pafa_pose(ctx.manifest, ctx.base_ctrls));
        for sw in &plan.vfold_sweeps {
            for kv in sw.knot_vectors.iter().take(5) {
                planned_poses.push(ctrls_to_pafa_pose(ctx.manifest, kv));
            }
        }
        for anc in &plan.switch_anchors {
            planned_poses.push(ctrls_to_pafa_pose(ctx.manifest, &anc.ctrls));
        }
        if let Some(ref def_stem) = plan.default_boundary_stem {
            planned_poses.push(ctrls_to_pafa_pose(ctx.manifest, &def_stem.ctrls));
        }
        select_pafa_closed_loop_wave_b_probes(
            ctx.manifest,
            ctx.base_ctrls,
            active_range_indices,
            &planned_poses,
            wave_a_profiles,
            open_loop_probes.len(),
        )
    } else {
        open_loop_probes
    };
    let pruned_count = total_possible_pairs.saturating_sub(probes.len());
    let mut specs = Vec::with_capacity(probes.len());
    let mut warnings = Vec::new();
    let first_r = active_range_indices[0];
    for probe in &probes {
        let u_p = probe.ctrls.get(first_r).copied().unwrap_or(0.0);
        let (spec, warns) =
            capture_stationary_planned_stem(target, ctx, probe, first_r as u16, 0, 0, u_p)?;
        warnings.extend(warns);
        specs.push(spec);
        *stem_counter += 1;
        if let Some(session) = pilot_session.as_deref_mut() {
            session.on_physical_stem_captured(target, *stem_counter)?;
        }
    }
    let probes_run = specs.len();
    Ok((specs, warnings, probes_run, pruned_count))
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;
    use crate::stimulus::fft::{
        ADC_PEAK_GOVERNOR_FS, PEDESTAL_BIN_MONO, build_disjoint_comb_schedule,
        synthesize_cyclic_comb_frame,
    };
    use crate::stimulus::pipeline::schoukens::build_schoukens_pintelon_coreset_48k;
    use crate::stimulus::waveforms::deterministic_seed_256;
    use crate::targets::{StemResponse, StemStimulus};
    use dnam_engine::schema::{ControlKind, ControlSchemaDef, ControlUiHints};

    struct GainTarget;
    impl DistillationTarget for GainTarget {
        fn reset_state(&mut self) {}
        fn render_stem(&mut self, stim: &StemStimulus) -> Result<StemResponse, DnamError> {
            let g0 = f64::from(stim.control_values.first().copied().unwrap_or(0.5));
            let g1 = f64::from(stim.control_values.get(1).copied().unwrap_or(0.5));
            let out_1: Vec<f32> = stim
                .in_1
                .iter()
                .enumerate()
                .map(|(i, &x)| {
                    let c0 = stim
                        .control_trajectories
                        .as_ref()
                        .and_then(|t| t.first())
                        .and_then(|v| v.get(i))
                        .map_or(g0, |&z| f64::from(z));
                    let c1 = stim
                        .control_trajectories
                        .as_ref()
                        .and_then(|t| t.get(1))
                        .and_then(|v| v.get(i))
                        .map_or(g1, |&z| f64::from(z));
                    (0.5 * (0.2 + c0 + c1) * f64::from(x)) as f32
                })
                .collect();
            Ok(StemResponse {
                stem_id: stim.stem_id.clone(),
                sample_rate_hz: stim.sample_rate_hz,
                out_1,
                out_2: None,
                out_3: None,
                out_4: None,
                internal_nodes: BTreeMap::new(),
            })
        }

        fn render_frame(
            &mut self,
            frame: &crate::targets::StimulusFrame,
        ) -> Result<StemResponse, DnamError> {
            self.render_stem(&StemStimulus {
                stem_id: format!("f_{}", frame.frame_index),
                sample_rate_hz: frame.sample_rate_hz,
                in_1: frame.in_1.clone(),
                in_2: frame.in_2.clone(),
                in_3: frame.in_3.clone(),
                in_4: frame.in_4.clone(),
                control_values: frame.control_values.clone(),
                control_trajectories: frame.control_trajectories.clone(),
                freeze_transition_window: None,
            })
        }
    }

    fn mk_range(id: &str, default_val: f32) -> ControlSchemaDef {
        ControlSchemaDef {
            id: id.to_string(),
            name: id.to_string(),
            kind: ControlKind::Range,
            unit: None,
            lobatto_degree: Some(2),
            anchor_nodes_norm: None,
            declared_range: Some([0.0, 1.0]),
            safe_clamped_range: Some([0.0, 1.0]),
            default: serde_json::json!(default_val),
            conditional_bounds: Vec::new(),
            represented_switch_options: None,
            declared_options: None,
            active_options: None,
            clamp_warning: None,
            calibration: None,
            ui_hints: ControlUiHints::default(),
            user_metadata: BTreeMap::new(),
        }
    }

    #[test]
    fn test_fullband_vfold_mode_a_mode_b_stops_and_d_optimal_probes_without_solver() {
        let mut manifest = DnamProjManifest::default_reference();
        manifest.base.controls_schema = vec![mk_range("a", 0.02), mk_range("b", 0.98)];
        let seed_256 = deterministic_seed_256(0x7001);
        let probe_sched = build_disjoint_comb_schedule(
            48_000,
            false,
            Some(PEDESTAL_BIN_MONO),
            &BTreeSet::new(),
            &[],
        );
        let amps: Vec<(usize, f64)> = probe_sched.carrier_bins.iter().map(|&b| (b, 1.0)).collect();
        let mut probe_dry = synthesize_cyclic_comb_frame(
            &amps,
            Some(PEDESTAL_BIN_MONO),
            0.05,
            0.16,
            ADC_PEAK_GOVERNOR_FS,
            &[0.0; 64],
        )
        .samples;
        probe_dry.resize(10 * ADAPTIVE_FRAME_SAMPLES, 0.0);

        let mut target = GainTarget;
        let pivot_ctrls = [0.50_f32, 0.50];
        let (star_probe_wet_l, _) = render_endpoint_probe_48k(
            &mut target,
            &probe_dry,
            48_000,
            crate::stimulus::laws::TopologyProbeMode::Mono1To1,
            &pivot_ctrls,
        )
        .unwrap();
        let full_dry = build_schoukens_pintelon_coreset_48k(
            &seed_256,
            crate::stimulus::laws::TopologyProbeMode::Mono1To1,
            96_000,
            &BTreeSet::new(),
        )
        .dry_l;
        let pair = Some((full_dry, None));

        // 1. Mode A: 9-knot symmetric V-fold sweeps + default-boundary supervision + D-optimal probe.
        let opts_a = AdaptiveTrainingOptions {
            max_frames_per_stem: 6,
            fixed_duration: true,
            prefer_mode_b: false,
            ..Default::default()
        };
        let ctx_a = SweepCaptureContext {
            manifest: &manifest,
            options: &opts_a,
            base_ctrls: &pivot_ctrls,
            seed_256: &seed_256,
            probe_sched: &probe_sched,
            probe_dry_l_48k: &probe_dry,
            star_probe_wet_l: &star_probe_wet_l,
            full_dry_pair: &pair,
            full_dry_aux: &None,
            shared_align_stereo: SharedStemAlignment {
                lag_samples: 0.0,
                clock_drift_ppm: 0.0,
                invert_l: false,
                invert_r: false,
            },
            shared_align: Some((0.0, false)),
            star_tilt: 0.0,
            noise_floor_dbfs: -100.0,
            loopback_inverse: None,
            presoak_48k: None,
        };
        let mut count_a = 1_usize;
        let sw_a = capture_range_and_switch_stems(&mut target, &ctx_a, None, &mut count_a).unwrap();
        // 2 V-fold sweeps + 1 default-boundary supervision stem (||u_0 - u_pivot||_inf = 0.96 > 0.75)
        assert_eq!(sw_a.specs.len(), 3);
        assert_eq!(sw_a.specs[0].windows.len(), 9);
        assert_eq!(sw_a.specs[1].windows.len(), 9);
        assert_eq!(sw_a.specs[2].stem_id, "default_boundary_supervision");
        let (dopt_a, _, run_a, pruned_a) = capture_hadamard_diagonal_stems(
            &mut target,
            &ctx_a,
            &sw_a.active_range_indices,
            &[1.0, 1.0],
            &sw_a.wave_a_profiles,
            None,
            &mut count_a,
        )
        .unwrap();
        assert_eq!((dopt_a.len(), run_a, pruned_a), (1, 1, 0));
        assert_eq!(
            dopt_a[0].provenance.input_pcm_sha256,
            sw_a.specs[0].provenance.input_pcm_sha256
        );

        // 2. Mode B stationary stops
        let opts_b = AdaptiveTrainingOptions {
            max_frames_per_stem: 6,
            fixed_duration: false,
            prefer_mode_b: true,
            ..Default::default()
        };
        let ctx_b = SweepCaptureContext {
            options: &opts_b,
            ..ctx_a
        };
        let mut count_b = 1_usize;
        let sw_b = capture_range_and_switch_stems(&mut target, &ctx_b, None, &mut count_b).unwrap();
        assert_eq!(sw_b.specs.len(), 5); // 4 stops + 1 default-boundary stem
        assert_eq!(sw_b.specs[0].stem_id, "stop_ctrl_0_0");
    }

    #[test]
    fn test_closed_loop_sweeps_stops_and_switches_without_fullband() {
        let mut manifest = DnamProjManifest::default_reference();
        manifest.base.controls_schema = vec![
            mk_range("a", 0.50),
            ControlSchemaDef {
                id: "mode".to_string(),
                name: "Mode".to_string(),
                kind: ControlKind::Switch,
                unit: None,
                lobatto_degree: None,
                anchor_nodes_norm: None,
                declared_range: None,
                safe_clamped_range: None,
                default: serde_json::json!(0),
                conditional_bounds: Vec::new(),
                represented_switch_options: None,
                declared_options: Some(vec!["Clean".to_string(), "Drive".to_string()]),
                active_options: Some(vec!["Clean".to_string(), "Drive".to_string()]),
                clamp_warning: None,
                calibration: None,
                ui_hints: ControlUiHints::default(),
                user_metadata: BTreeMap::new(),
            },
        ];
        let seed_256 = deterministic_seed_256(0x7002);
        let probe_sched = build_disjoint_comb_schedule(
            48_000,
            false,
            Some(PEDESTAL_BIN_MONO),
            &BTreeSet::new(),
            &[],
        );
        let amps: Vec<(usize, f64)> = probe_sched.carrier_bins.iter().map(|&b| (b, 1.0)).collect();
        let mut probe_dry = synthesize_cyclic_comb_frame(
            &amps,
            Some(PEDESTAL_BIN_MONO),
            0.05,
            0.16,
            ADC_PEAK_GOVERNOR_FS,
            &[0.0; 64],
        )
        .samples;
        probe_dry.resize(10 * ADAPTIVE_FRAME_SAMPLES, 0.0);
        let mut target = GainTarget;
        let base_ctrls = [0.50_f32, 0.0];
        let (star_probe_wet_l, _) = render_endpoint_probe_48k(
            &mut target,
            &probe_dry,
            48_000,
            crate::stimulus::laws::TopologyProbeMode::Mono1To1,
            &base_ctrls,
        )
        .unwrap();
        let opts_cl = AdaptiveTrainingOptions {
            max_frames_per_stem: 6,
            fixed_duration: true,
            prefer_mode_b: false,
            ..Default::default()
        };
        let ctx_cl = SweepCaptureContext {
            manifest: &manifest,
            options: &opts_cl,
            base_ctrls: &base_ctrls,
            seed_256: &seed_256,
            probe_sched: &probe_sched,
            probe_dry_l_48k: &probe_dry,
            star_probe_wet_l: &star_probe_wet_l,
            full_dry_pair: &None,
            full_dry_aux: &None,
            shared_align_stereo: SharedStemAlignment {
                lag_samples: 0.0,
                clock_drift_ppm: 0.0,
                invert_l: false,
                invert_r: false,
            },
            shared_align: Some((0.0, false)),
            star_tilt: 0.0,
            noise_floor_dbfs: -100.0,
            loopback_inverse: None,
            presoak_48k: None,
        };
        let mut count_cl = 1_usize;
        let sw_cl =
            capture_range_and_switch_stems(&mut target, &ctx_cl, None, &mut count_cl).unwrap();
        assert_eq!(sw_cl.specs.len(), 2);

        let opts_b = AdaptiveTrainingOptions {
            prefer_mode_b: true,
            ..opts_cl
        };
        let mut count_cl_b = 1_usize;
        let sw_b = capture_range_and_switch_stems(
            &mut target,
            &SweepCaptureContext {
                options: &opts_b,
                ..ctx_cl
            },
            None,
            &mut count_cl_b,
        )
        .unwrap();
        assert_eq!(sw_b.specs.len(), 3);
    }
}
