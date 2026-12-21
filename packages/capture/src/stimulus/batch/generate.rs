#![forbid(unsafe_code)]
//! Mode-2 Sans-IO batch stimulus synthesis (`generate_stimulus_batch` and
//! `generate_refinement_stimulus_batch`).

use std::collections::BTreeSet;

use dnam_engine::schema::{ControlKind, DnamError};

use super::super::laws::TopologyProbeMode;
use super::super::safeguards::{SafeguardState, evaluate_frame_safeguards};
use super::super::sealing::{
    CORESET_A5_FRAMES_48K, CORESET_WITH_SETTLE_48K, control_declared_bounds,
    default_control_vector, normalize_stem_channel_to_48k, resample_48k_channels_to_sr,
};
use super::super::waveforms::{
    ActivePrimitiveKind, deterministic_seed_256, synthesize_a3_monophonic_glissando,
    synthesize_a5_musical_transient_coreset, synthesize_active_primitive_frame,
};
use super::super::{
    ADAPTIVE_FRAME_SAMPLES, ADC_PEAK_GOVERNOR_FS, PEDESTAL_BIN_MONO, PEDESTAL_BIN_STEREO_R,
    build_disjoint_comb_schedule, synthesize_cyclic_comb_frame,
};
use super::lfo_probe::{SUSTAINED_LFO_PROBE_FRAMES_48K, synthesize_sustained_4band_lfo_probe_48k};
use crate::proj::schema::DnamProjManifest;
use crate::targets::{StemResponse, StemStimulus, StemStimulusBatch};

/// Options for Mode-2 Sans-IO batch stimulus generation (`generate_stimulus_batch`).
#[derive(Debug, Clone)]
pub struct BatchStimulusOptions {
    /// Sample rate in Hz (`48_000` canonical; `8_000..=384_000` supported).
    pub sample_rate_hz: u32,
    /// Multi-port / multi-channel probe topology.
    pub topology_mode: TopologyProbeMode,
    /// Force stationary `Mode B` stops instead of `Mode A` continuous sweeps.
    pub prefer_mode_b: bool,
    /// Deterministic master seed.
    pub master_seed: u64,
}

impl Default for BatchStimulusOptions {
    fn default() -> Self {
        Self {
            sample_rate_hz: 48_000,
            topology_mode: TopologyProbeMode::Mono1To1,
            prefer_mode_b: false,
            master_seed: 0xACE5_2026_BA7C,
        }
    }
}

/// Mode 2 (Pass 1): Synthesizes a deterministic [`StemStimulusBatch`] (`ReferencePivot` + 1D sweeps/stops
/// + discrete `Switch` options + explicit freeze-transition windows) for offline/parallel runners.
pub fn generate_stimulus_batch(
    manifest: &DnamProjManifest,
    options: &BatchStimulusOptions,
) -> Result<StemStimulusBatch, DnamError> {
    let sr = options.sample_rate_hz;
    if !(8_000..=384_000).contains(&sr) {
        return Err(DnamError::InvalidSampleRate(sr));
    }
    let seed_256 = deterministic_seed_256(options.master_seed);
    let empty_mask = BTreeSet::new();
    let sched_l =
        build_disjoint_comb_schedule(48_000, false, Some(PEDESTAL_BIN_MONO), &empty_mask, &[]);
    let bin_amps_l: Vec<(usize, f64)> = sched_l.carrier_bins.iter().map(|&b| (b, 1.0)).collect();
    let comb_l = synthesize_cyclic_comb_frame(
        &bin_amps_l,
        Some(PEDESTAL_BIN_MONO),
        0.05,
        0.15,
        ADC_PEAK_GOVERNOR_FS,
        &[0.0; 64],
    );
    let need_stereo = matches!(
        options.topology_mode,
        TopologyProbeMode::TrueStereo2To2 | TopologyProbeMode::DualInToMono2To1
    );
    let need_aux = matches!(
        options.topology_mode,
        TopologyProbeMode::FourCableMethod4Cm | TopologyProbeMode::DualInToMono2To1
    );
    let (mut coreset_l, mut coreset_r) = synthesize_a5_musical_transient_coreset(
        &seed_256,
        CORESET_A5_FRAMES_48K,
        if need_stereo { 2 } else { 1 },
        48_000,
    );
    coreset_l.resize(CORESET_WITH_SETTLE_48K, 0.0);
    if let Some(ref mut cr) = coreset_r {
        cr.resize(CORESET_WITH_SETTLE_48K, 0.0);
    }

    let mut base_wave_l_48k =
        Vec::with_capacity(6 * ADAPTIVE_FRAME_SAMPLES + CORESET_WITH_SETTLE_48K);
    base_wave_l_48k.extend_from_slice(&coreset_l);
    base_wave_l_48k.extend_from_slice(&comb_l.samples);
    base_wave_l_48k.extend_from_slice(&comb_l.samples);
    for ep_f in 0..4 {
        base_wave_l_48k.extend_from_slice(&synthesize_active_primitive_frame(
            ActivePrimitiveKind::P5PumpAndProbeBloom,
            ep_f,
            false,
            ADC_PEAK_GOVERNOR_FS,
        ));
    }

    let base_wave_r_48k = coreset_r.map(|mut cr| {
        cr.extend_from_slice(&base_wave_l_48k[CORESET_WITH_SETTLE_48K..]);
        cr
    });
    let base_aux_48k = if need_aux {
        let sched_r = build_disjoint_comb_schedule(
            48_000,
            true,
            Some(PEDESTAL_BIN_STEREO_R),
            &empty_mask,
            &[],
        );
        let bin_amps_r: Vec<(usize, f64)> =
            sched_r.carrier_bins.iter().map(|&b| (b, 1.0)).collect();
        let comb_aux = synthesize_cyclic_comb_frame(
            &bin_amps_r,
            Some(PEDESTAL_BIN_STEREO_R),
            0.05,
            0.15,
            ADC_PEAK_GOVERNOR_FS,
            &[0.0; 64],
        );
        let mut aux = Vec::with_capacity(base_wave_l_48k.len());
        aux.extend_from_slice(&coreset_l);
        aux.extend_from_slice(&comb_aux.samples);
        aux.extend_from_slice(&comb_aux.samples);
        aux.extend_from_slice(
            &base_wave_l_48k[CORESET_WITH_SETTLE_48K + 2 * ADAPTIVE_FRAME_SAMPLES..],
        );
        Some(aux)
    } else {
        None
    };

    let tail_pad = 8 * ADAPTIVE_FRAME_SAMPLES;
    let sustained_lfo_probe_48k =
        synthesize_sustained_4band_lfo_probe_48k(&seed_256, SUSTAINED_LFO_PROBE_FRAMES_48K);
    let mut star_wave_l_48k =
        Vec::with_capacity(base_wave_l_48k.len() + tail_pad + sustained_lfo_probe_48k.len());
    star_wave_l_48k.extend_from_slice(&base_wave_l_48k);
    star_wave_l_48k.resize(base_wave_l_48k.len() + tail_pad, 0.0);
    star_wave_l_48k.extend_from_slice(&sustained_lfo_probe_48k);
    let star_wave_r_48k = base_wave_r_48k.as_ref().map(|r| {
        let mut sr_buf = Vec::with_capacity(r.len() + tail_pad + sustained_lfo_probe_48k.len());
        sr_buf.extend_from_slice(r);
        sr_buf.resize(r.len() + tail_pad, 0.0);
        sr_buf.extend_from_slice(&sustained_lfo_probe_48k);
        sr_buf
    });
    let star_aux_48k = base_aux_48k.as_ref().map(|a| {
        let mut sa_buf = Vec::with_capacity(a.len() + tail_pad + sustained_lfo_probe_48k.len());
        sa_buf.extend_from_slice(a);
        sa_buf.resize(a.len() + tail_pad, 0.0);
        sa_buf.extend_from_slice(&sustained_lfo_probe_48k);
        sa_buf
    });
    let (star_wave_l, star_wave_r, star_aux) = resample_48k_channels_to_sr(
        sr,
        &star_wave_l_48k,
        star_wave_r_48k.as_deref(),
        star_aux_48k.as_deref(),
    );

    let (base_wave_l, base_wave_r, base_aux) = resample_48k_channels_to_sr(
        sr,
        &base_wave_l_48k,
        base_wave_r_48k.as_deref(),
        base_aux_48k.as_deref(),
    );

    let base_ctrls = default_control_vector(manifest);
    // Hub-free Mode-2 Sans-IO batch planner: anchor Reference Pivot at interior midpoint `u = 0.0`
    // whenever default departs from midpoint by `> 0.15`, emit antithetic Halton 9-knot symmetric
    // V-fold sweeps (or Mode-B stops), OA switch anchors, D-optimal probes, and default-boundary
    // supervision (`ref[train.capture.planner.schedule]`).
    let pivot_ctrls: Vec<f32> = manifest
        .base
        .controls_schema
        .iter()
        .enumerate()
        .map(|(i, ctrl)| match ctrl.kind {
            ControlKind::Range => {
                let (lo, hi) = control_declared_bounds(ctrl);
                let mid = 0.5 * (lo + hi);
                let half = (0.5 * (hi - lo)).max(1.0e-6);
                if (base_ctrls[i] - mid).abs() / half <= 0.15 {
                    base_ctrls[i]
                } else {
                    mid
                }
            }
            ControlKind::Switch => base_ctrls[i],
        })
        .collect();
    let is_stereo_out = manifest.base.io_config.output_mode != "mono";
    let hub_plan = crate::stimulus::pipeline::hub_free_plan::build_hub_free_capture_plan(
        manifest,
        &pivot_ctrls,
        is_stereo_out,
        crate::CORESET_FP32_CANONICAL_25S_FRAMES,
    );

    let mut stems = vec![StemStimulus {
        stem_id: "reference_pivot".to_string(),
        sample_rate_hz: sr,
        in_1: star_wave_l,
        in_2: star_wave_r,
        in_3: star_aux,
        in_4: None,
        control_values: pivot_ctrls.clone(),
        control_trajectories: None,
        freeze_transition_window: None,
    }];

    for sw in &hub_plan.vfold_sweeps {
        let p_idx = sw.ctrl_idx;
        let (lo, hi) = control_declared_bounds(&manifest.base.controls_schema[p_idx]);
        if options.prefer_mode_b {
            let span = (hi - lo).max(1.0e-6);
            let mid_u = 0.5 * (lo + hi);
            let stops = if (pivot_ctrls[p_idx] - lo).abs() < 0.08 * span {
                [mid_u, hi]
            } else if (pivot_ctrls[p_idx] - hi).abs() < 0.08 * span {
                [lo, mid_u]
            } else {
                [lo, hi]
            };
            for (si, &u) in stops.iter().enumerate() {
                let mut v = sw.companion_ctrls.clone();
                v[p_idx] = u;
                stems.push(StemStimulus {
                    stem_id: format!("stop_ctrl_{p_idx}_{si}"),
                    sample_rate_hz: sr,
                    in_1: base_wave_l.clone(),
                    in_2: base_wave_r.clone(),
                    in_3: base_aux.clone(),
                    in_4: None,
                    control_values: v,
                    control_trajectories: None,
                    freeze_transition_window: None,
                });
            }
        } else {
            let n = base_wave_l.len();
            let trajs = crate::stimulus::pipeline::fullband::interpolate_uniform_knot_trajectories(
                &sw.knot_vectors,
                n,
                n,
            );
            stems.push(StemStimulus {
                stem_id: format!("sweep_ctrl_{p_idx}"),
                sample_rate_hz: sr,
                in_1: base_wave_l.clone(),
                in_2: base_wave_r.clone(),
                in_3: base_aux.clone(),
                in_4: None,
                control_values: sw.companion_ctrls.clone(),
                control_trajectories: (!trajs.is_empty()).then_some(trajs),
                freeze_transition_window: None,
            });
        }
    }

    for anchor in &hub_plan.switch_anchors {
        stems.push(StemStimulus {
            stem_id: anchor.stem_id.clone(),
            sample_rate_hz: sr,
            in_1: base_wave_l.clone(),
            in_2: base_wave_r.clone(),
            in_3: base_aux.clone(),
            in_4: None,
            control_values: anchor.ctrls.clone(),
            control_trajectories: None,
            freeze_transition_window: None,
        });
    }

    for probe in &hub_plan.pafa_probes {
        stems.push(StemStimulus {
            stem_id: probe.stem_id.clone(),
            sample_rate_hz: sr,
            in_1: base_wave_l.clone(),
            in_2: base_wave_r.clone(),
            in_3: base_aux.clone(),
            in_4: None,
            control_values: probe.ctrls.clone(),
            control_trajectories: None,
            freeze_transition_window: None,
        });
    }

    if let Some(ref def_stem) = hub_plan.default_boundary_stem {
        stems.push(StemStimulus {
            stem_id: def_stem.stem_id.clone(),
            sample_rate_hz: sr,
            in_1: base_wave_l.clone(),
            in_2: base_wave_r.clone(),
            in_3: base_aux.clone(),
            in_4: None,
            control_values: def_stem.ctrls.clone(),
            control_trajectories: None,
            freeze_transition_window: None,
        });
    }

    Ok(StemStimulusBatch {
        sample_rate_hz: sr,
        stems,
    })
}

/// Mode 2 (Optional Pass 2): Analyzes all Pass-1 responses using `Laws 0.A–0.F` & `Laws 1–3` and emits
/// a targeted refinement [`StemStimulusBatch`] if sub-harmonic (`Law 0.E`), gated (`Branch 1A`), or
/// clipped (`Law 0.D`/`0.F`) behavior is detected (`None` if Pass 1 already converged).
pub fn generate_refinement_stimulus_batch(
    manifest: &DnamProjManifest,
    pass1_batch: &StemStimulusBatch,
    pass1_responses: &[StemResponse],
) -> Result<Option<StemStimulusBatch>, DnamError> {
    if pass1_batch.stems.is_empty() || pass1_responses.is_empty() {
        return Ok(None);
    }
    let sr = pass1_batch.sample_rate_hz.clamp(8_000, 384_000);
    let empty_mask = BTreeSet::new();
    let sched =
        build_disjoint_comb_schedule(48_000, false, Some(PEDESTAL_BIN_MONO), &empty_mask, &[]);
    let seed_256 = deterministic_seed_256(0xACE5_2026_BA7C);
    let (mut coreset_l_48k, _) =
        synthesize_a5_musical_transient_coreset(&seed_256, CORESET_A5_FRAMES_48K, 1, 48_000);
    coreset_l_48k.resize(CORESET_WITH_SETTLE_48K, 0.0);

    let default_ctrls = default_control_vector(manifest);
    let mut sub_harmonic_ctrls: Option<Vec<f32>> = None;
    let mut gate_ctrls: Option<Vec<f32>> = None;
    let mut clip_backoff: Option<(Vec<f32>, f64)> = None;

    for (stim, resp) in pass1_batch.stems.iter().zip(pass1_responses) {
        let dry_48k = normalize_stem_channel_to_48k(&stim.in_1, stim.sample_rate_hz);
        let wet_48k = normalize_stem_channel_to_48k(&resp.out_1, resp.sample_rate_hz);
        if dry_48k.len() < ADAPTIVE_FRAME_SAMPLES || wet_48k.len() < ADAPTIVE_FRAME_SAMPLES {
            continue;
        }
        let wet_r_48k = resp
            .out_2
            .as_ref()
            .map(|r| normalize_stem_channel_to_48k(r, resp.sample_rate_hz));

        let mut sg = SafeguardState::new(stim.stem_id.clone(), false, -100.0);
        let comb_off = if dry_48k.len() >= CORESET_WITH_SETTLE_48K + ADAPTIVE_FRAME_SAMPLES
            && wet_48k.len() >= CORESET_WITH_SETTLE_48K + ADAPTIVE_FRAME_SAMPLES
        {
            CORESET_WITH_SETTLE_48K
        } else {
            0
        };
        let _ = evaluate_frame_safeguards(
            &mut sg,
            0,
            &dry_48k[comb_off..comb_off + ADAPTIVE_FRAME_SAMPLES],
            &wet_48k[comb_off..comb_off + ADAPTIVE_FRAME_SAMPLES],
            wet_r_48k.as_deref().map(|r| {
                let end = (comb_off + ADAPTIVE_FRAME_SAMPLES).min(r.len());
                let st = comb_off.min(end);
                &r[st..end]
            }),
            &sched,
        );

        let check_end = (comb_off + 2 * ADAPTIVE_FRAME_SAMPLES).min(wet_48k.len());
        let check_len = check_end.saturating_sub(comb_off).max(1);
        let out_rms = (wet_48k[comb_off..check_end]
            .iter()
            .map(|&x| f64::from(x) * f64::from(x))
            .sum::<f64>()
            / (check_len as f64))
            .sqrt();

        let ctrls = if stim.control_values.is_empty() {
            default_ctrls.clone()
        } else {
            stim.control_values.clone()
        };
        if sg.sub_harmonic_glissando_handoff && sub_harmonic_ctrls.is_none() {
            sub_harmonic_ctrls = Some(ctrls.clone());
        }
        if out_rms < 1.0e-3 && gate_ctrls.is_none() {
            gate_ctrls = Some(ctrls.clone());
        }
        if sg.excitation_gain_scale < 0.99 && clip_backoff.is_none() {
            clip_backoff = Some((ctrls, sg.excitation_gain_scale));
        }
    }

    let mut ref_stems = Vec::new();
    if let Some(ctrls) = sub_harmonic_ctrls {
        let mut wave_48k = coreset_l_48k.clone();
        wave_48k.extend_from_slice(&synthesize_a3_monophonic_glissando(
            48_000,
            0.75 * ADC_PEAK_GOVERNOR_FS,
        ));
        let (in_1, _, _) = resample_48k_channels_to_sr(sr, &wave_48k, None, None);
        ref_stems.push(StemStimulus {
            stem_id: "refinement_sub_harmonic_glissando".to_string(),
            sample_rate_hz: sr,
            in_1,
            in_2: None,
            in_3: None,
            in_4: None,
            control_values: ctrls,
            control_trajectories: None,
            freeze_transition_window: None,
        });
    } else if let Some(ctrls) = gate_ctrls {
        let mut wave_48k = coreset_l_48k.clone();
        wave_48k.extend_from_slice(&synthesize_active_primitive_frame(
            ActivePrimitiveKind::P2MultiDriveBurst,
            0,
            false,
            ADC_PEAK_GOVERNOR_FS,
        ));
        let (in_1, _, _) = resample_48k_channels_to_sr(sr, &wave_48k, None, None);
        ref_stems.push(StemStimulus {
            stem_id: "refinement_gate_open".to_string(),
            sample_rate_hz: sr,
            in_1,
            in_2: None,
            in_3: None,
            in_4: None,
            control_values: ctrls,
            control_trajectories: None,
            freeze_transition_window: None,
        });
    } else if let Some((ctrls, scale)) = clip_backoff {
        let bin_amps: Vec<(usize, f64)> = sched.carrier_bins.iter().map(|&b| (b, 1.0)).collect();
        let comb = synthesize_cyclic_comb_frame(
            &bin_amps,
            Some(PEDESTAL_BIN_MONO),
            0.05 * scale,
            0.15 * scale,
            ADC_PEAK_GOVERNOR_FS * scale,
            &[0.0; 64],
        );
        let mut wave_48k: Vec<f32> = coreset_l_48k.iter().map(|&s| s * (scale as f32)).collect();
        wave_48k.extend_from_slice(&comb.samples);
        let (in_1, _, _) = resample_48k_channels_to_sr(sr, &wave_48k, None, None);
        ref_stems.push(StemStimulus {
            stem_id: "refinement_clip_backoff".to_string(),
            sample_rate_hz: sr,
            in_1,
            in_2: None,
            in_3: None,
            in_4: None,
            control_values: ctrls,
            control_trajectories: None,
            freeze_transition_window: None,
        });
    }

    if ref_stems.is_empty() {
        Ok(None)
    } else {
        Ok(Some(StemStimulusBatch {
            sample_rate_hz: sr,
            stems: ref_stems,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn make_range(id: &str, lo: f32, hi: f32, def: f32) -> dnam_engine::schema::ControlSchemaDef {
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

    fn make_switch(
        id: &str,
        opts: &[&str],
        def_idx: usize,
    ) -> dnam_engine::schema::ControlSchemaDef {
        serde_json::from_value(json!({
            "id": id,
            "name": id,
            "type": "switch",
            "declared_options": opts,
            "active_options": opts,
            "default": def_idx
        }))
        .unwrap()
    }

    #[test]
    fn test_generate_stimulus_batch_topologies_mode_b_bounds_and_switches() {
        let mut manifest = DnamProjManifest::default_reference();
        manifest.base.controls_schema = vec![
            make_range("low_def", 0.0, 1.0, 0.0),
            make_range("high_def", 0.0, 1.0, 1.0),
            make_range("mid_def", 0.0, 1.0, 0.5),
            make_switch("mode", &["Clean", "Crunch", "Lead"], 1),
        ];

        assert!(
            generate_stimulus_batch(
                &manifest,
                &BatchStimulusOptions {
                    sample_rate_hz: 4_000,
                    ..Default::default()
                }
            )
            .is_err()
        );

        let batch_b_dual = generate_stimulus_batch(
            &manifest,
            &BatchStimulusOptions {
                sample_rate_hz: 48_000,
                topology_mode: TopologyProbeMode::DualInToMono2To1,
                prefer_mode_b: true,
                master_seed: 0x1234,
            },
        )
        .unwrap();
        // 1 pivot + 6 Mode-B stops + 2 switch anchors + 2 D-optimal probes + 1 default-boundary stem
        assert_eq!(batch_b_dual.stems.len(), 1 + 6 + 2 + 2 + 1);
        assert!(batch_b_dual.stems[0].in_2.is_some());
        assert!(batch_b_dual.stems[0].in_3.is_some());
        assert!(
            batch_b_dual
                .stems
                .iter()
                .any(|s| s.stem_id == "stop_ctrl_0_0")
        );
        assert!(
            batch_b_dual
                .stems
                .iter()
                .any(|s| s.stem_id == "stop_ctrl_1_1")
        );
        assert!(
            batch_b_dual
                .stems
                .iter()
                .any(|s| s.stem_id == "switch_3_opt_0")
        );
        assert!(
            batch_b_dual
                .stems
                .iter()
                .any(|s| s.stem_id == "switch_3_opt_2")
        );
        assert!(
            batch_b_dual
                .stems
                .iter()
                .any(|s| s.stem_id == "pafa_probe_0")
        );
        assert!(
            batch_b_dual
                .stems
                .iter()
                .any(|s| s.stem_id == "default_boundary_supervision")
        );

        let batch_a_4cm = generate_stimulus_batch(
            &manifest,
            &BatchStimulusOptions {
                sample_rate_hz: 44_100,
                topology_mode: TopologyProbeMode::FourCableMethod4Cm,
                prefer_mode_b: false,
                master_seed: 0x5678,
            },
        )
        .unwrap();
        assert_eq!(batch_a_4cm.sample_rate_hz, 44_100);
        assert!(batch_a_4cm.stems[0].in_2.is_none());
        assert!(batch_a_4cm.stems[0].in_3.is_some());
        let sw0_traj = batch_a_4cm
            .stems
            .iter()
            .find(|s| s.stem_id == "sweep_ctrl_0")
            .unwrap()
            .control_trajectories
            .as_ref()
            .unwrap();
        // Symmetric 9-knot V-fold sweep returns to `lo` at start and end, peaking at `hi` at midpoint!
        let n_sw = sw0_traj[0].len();
        assert!((sw0_traj[0][0] - 0.0).abs() < 1.0e-5);
        assert!((sw0_traj[0][n_sw / 2] - 1.0).abs() < 1.0e-3);
        assert!((sw0_traj[0][n_sw - 1] - 0.0).abs() < 1.0e-5);
    }

    #[test]
    fn test_generate_refinement_stimulus_batch_branches() {
        let mut manifest = DnamProjManifest::default_reference();
        manifest.base.controls_schema = vec![make_range("gain", 0.0, 1.0, 0.5)];
        let empty = StemStimulusBatch {
            sample_rate_hz: 48_000,
            stems: Vec::new(),
        };
        assert!(
            generate_refinement_stimulus_batch(&manifest, &empty, &[])
                .unwrap()
                .is_none()
        );

        let batch = generate_stimulus_batch(&manifest, &BatchStimulusOptions::default()).unwrap();
        let short_resps: Vec<StemResponse> = batch
            .stems
            .iter()
            .map(|s| StemResponse {
                stem_id: s.stem_id.clone(),
                sample_rate_hz: 48_000,
                out_1: vec![0.0; 128],
                out_2: None,
                out_3: None,
                out_4: None,
                internal_nodes: std::collections::BTreeMap::new(),
            })
            .collect();
        assert!(
            generate_refinement_stimulus_batch(&manifest, &batch, &short_resps)
                .unwrap()
                .is_none()
        );

        // Gated quiet branch
        let gated_resps: Vec<StemResponse> = batch
            .stems
            .iter()
            .map(|s| StemResponse {
                stem_id: s.stem_id.clone(),
                sample_rate_hz: 48_000,
                out_1: vec![0.0; s.in_1.len()],
                out_2: Some(vec![0.0; s.in_1.len()]),
                out_3: None,
                out_4: None,
                internal_nodes: std::collections::BTreeMap::new(),
            })
            .collect();
        let ref_gate = generate_refinement_stimulus_batch(&manifest, &batch, &gated_resps)
            .unwrap()
            .unwrap();
        assert_eq!(ref_gate.stems[0].stem_id, "refinement_gate_open");

        // Clipped Law 0.F branch
        let clipped_resps: Vec<StemResponse> = batch
            .stems
            .iter()
            .map(|s| StemResponse {
                stem_id: s.stem_id.clone(),
                sample_rate_hz: 48_000,
                out_1: vec![0.9999_f32; s.in_1.len()],
                out_2: None,
                out_3: None,
                out_4: None,
                internal_nodes: std::collections::BTreeMap::new(),
            })
            .collect();
        let ref_clip = generate_refinement_stimulus_batch(&manifest, &batch, &clipped_resps)
            .unwrap()
            .unwrap();
        assert_eq!(ref_clip.stems[0].stem_id, "refinement_clip_backoff");

        // Sub-harmonic Law 0.E branch (synthetic half-rate tone inside comb slice)
        let comb_off = CORESET_WITH_SETTLE_48K;
        let sub_resps: Vec<StemResponse> = batch
            .stems
            .iter()
            .map(|s| {
                let mut out_1 = s.in_1.clone();
                for (i, slot) in out_1[comb_off..comb_off + ADAPTIVE_FRAME_SAMPLES]
                    .iter_mut()
                    .enumerate()
                {
                    let sub_hz = 135.0_f32;
                    *slot = 0.25 * (std::f32::consts::TAU * sub_hz * (i as f32) / 48_000.0).sin();
                }
                StemResponse {
                    stem_id: s.stem_id.clone(),
                    sample_rate_hz: 48_000,
                    out_1,
                    out_2: None,
                    out_3: None,
                    out_4: None,
                    internal_nodes: std::collections::BTreeMap::new(),
                }
            })
            .collect();
        let ref_sub = generate_refinement_stimulus_batch(&manifest, &batch, &sub_resps)
            .unwrap()
            .unwrap();
        assert_eq!(
            ref_sub.stems[0].stem_id,
            "refinement_sub_harmonic_glissando"
        );

        // Clean linear passthrough -> no refinement needed
        let clean_resps: Vec<StemResponse> = batch
            .stems
            .iter()
            .map(|s| StemResponse {
                stem_id: s.stem_id.clone(),
                sample_rate_hz: 48_000,
                out_1: s.in_1.iter().map(|&v| 0.5 * v).collect(),
                out_2: None,
                out_3: None,
                out_4: None,
                internal_nodes: std::collections::BTreeMap::new(),
            })
            .collect();
        assert!(
            generate_refinement_stimulus_batch(&manifest, &batch, &clean_resps)
                .unwrap()
                .is_none()
        );
    }
}
