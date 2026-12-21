#![forbid(unsafe_code)]
//! Endpoint Probing, Closed-Loop Stem Rendering, and Freeze-Transition Helpers
//! (`stimulus::pipeline::stems`).

use std::collections::BTreeMap;

use dnam_engine::schema::DnamError;
use zerocopy::FromBytes;
use zerocopy::byteorder::little_endian::F32;

use crate::proj::vault::VaultCaptureSpec;
use crate::resampler::{resample_arbitrary_rate_to_48k, resampled_frame_len};
use crate::targets::{DistillationTarget, StemResponse, StemStimulus};

use super::super::batch::resample_48k_channels_to_sr;
use super::super::fft::ADAPTIVE_FRAME_SAMPLES;
use super::super::laws::TopologyProbeMode;
use super::super::physics_probe;
use super::super::safeguards::CaptureWarning;
use super::super::{AdaptiveStimulusController, StimulusConfig};

pub(super) type StarProbe<'a> = (&'a [f32], &'a [f32], Option<&'a [f32]>, &'a [usize]);
pub(super) type ClosedLoopStemOut = (
    Vec<u8>,
    VaultCaptureSpec,
    Vec<CaptureWarning>,
    f64,
    f64,
    bool,
);

pub(super) fn spectral_tilt_from_stmc_4096(spec_4096: &[u8; 4_096]) -> f64 {
    let Ok(bins) = <[F32]>::ref_from_bytes(spec_4096) else {
        return 0.0;
    };
    let mut weighted_e = 0.0_f64;
    let mut total_e = 0.0_f64;
    for (i, bin) in bins.iter().enumerate().take(512).skip(1) {
        let m = f64::from(bin.get());
        let p = m * m;
        weighted_e += ((i as f64) / 32.0) * p;
        total_e += p;
    }
    weighted_e / (total_e + 1.0e-18)
}

/// Renders the deterministic endpoint probe (`1` `96 ms` comb frame + `9` `96 ms` silent tail
/// frames = `864 ms` tail) and normalizes the wet response to `48 kHz` (`r[train.capture.invariants]`).
pub(super) fn render_endpoint_probe_48k(
    target: &mut dyn DistillationTarget,
    probe_dry_l_48k: &[f32],
    sample_rate_hz: u32,
    topology_mode: TopologyProbeMode,
    control_values: &[f32],
) -> Result<(Vec<f32>, Option<Vec<f32>>), DnamError> {
    let sr = sample_rate_hz.clamp(8_000, 384_000);
    let need_stereo = matches!(
        topology_mode,
        TopologyProbeMode::TrueStereo2To2 | TopologyProbeMode::DualInToMono2To1
    );
    let need_aux = matches!(
        topology_mode,
        TopologyProbeMode::FourCableMethod4Cm | TopologyProbeMode::DualInToMono2To1
    );
    let dry_r_48k = need_stereo.then_some(probe_dry_l_48k);
    let aux_48k = need_aux.then_some(probe_dry_l_48k);
    let (in_1, in_2, in_3) = resample_48k_channels_to_sr(sr, probe_dry_l_48k, dry_r_48k, aux_48k);

    target.reset_state();
    let resp = target.render_stem(&StemStimulus {
        stem_id: "endpoint_probe".to_string(),
        sample_rate_hz: sr,
        in_1,
        in_2,
        in_3,
        in_4: None,
        control_values: control_values.to_vec(),
        control_trajectories: None,
        freeze_transition_window: None,
    })?;

    let resp_sr = resp.sample_rate_hz.clamp(8_000, 384_000);
    let to_48k = |ch: &[f32]| -> Vec<f32> {
        if resp_sr == 48_000 {
            ch.to_vec()
        } else {
            let dst = resampled_frame_len(ch.len(), resp_sr, 48_000);
            resample_arbitrary_rate_to_48k(ch, resp_sr, Some(dst))
        }
    };
    let out_l = to_48k(&resp.out_1);
    let out_r = resp.out_2.as_deref().map(to_48k);
    Ok((out_l, out_r))
}

pub(super) fn run_single_closed_loop_stem(
    target: &mut dyn DistillationTarget,
    cfg: StimulusConfig,
    is_reference_pivot: bool,
    controls_meta: BTreeMap<String, serde_json::Value>,
    shared_align: Option<(f64, bool)>,
    star_probe: Option<StarProbe<'_>>,
) -> Result<ClosedLoopStemOut, DnamError> {
    target.reset_state();
    let mut ctrl = AdaptiveStimulusController::new(cfg);
    let mut last_resp: Option<StemResponse> = None;
    while let Some(frame) = ctrl.next_frame(last_resp.as_ref()) {
        if ctrl.is_entering_coreset() {
            target.reset_state();
        }
        last_resp = Some(target.render_frame(&frame)?);
    }
    let warnings = ctrl.warnings().to_vec();
    let (inpc, mut spec, lag, pol) = ctrl.seal_inpc_and_vault_spec_with_shared_align(
        is_reference_pivot,
        controls_meta,
        shared_align,
    )?;
    if is_reference_pivot
        && let Some((probe_dry_l, probe_wet_l, probe_wet_r, carrier_bins)) = star_probe
    {
        let (cdl, cdr, cwl, cwr) = ctrl.coreset_buffers_48k();
        let comb_len = ADAPTIVE_FRAME_SAMPLES
            .min(probe_dry_l.len())
            .min(probe_wet_l.len());
        let comb_wet_r = probe_wet_r.map(|r| &r[..comb_len.min(r.len())]);
        let tail_wet_l = if probe_wet_l.len() > ADAPTIVE_FRAME_SAMPLES {
            &probe_wet_l[ADAPTIVE_FRAME_SAMPLES..]
        } else {
            &[]
        };
        let tail_wet_r = probe_wet_r.map(|r| {
            if r.len() > ADAPTIVE_FRAME_SAMPLES {
                &r[ADAPTIVE_FRAME_SAMPLES..]
            } else {
                &[][..]
            }
        });
        let phys = physics_probe::extract_star_physics_from_audio(
            cdl,
            cdr,
            cwl,
            cwr,
            &probe_dry_l[..comb_len],
            &probe_wet_l[..comb_len],
            comb_wet_r,
            tail_wet_l,
            tail_wet_r,
            carrier_bins,
        );
        spec.extracted_physics = Some(phys.extracted);
        spec.user_metadata.extend(phys.metadata);
    }
    let tilt = spectral_tilt_from_stmc_4096(&spec.spectral_summary_4096);
    Ok((inpc, spec, warnings, tilt, lag, pol))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::targets::StimulusFrame;

    struct PassThroughTarget;
    impl DistillationTarget for PassThroughTarget {
        fn reset_state(&mut self) {}
        fn render_stem(&mut self, stim: &StemStimulus) -> Result<StemResponse, DnamError> {
            Ok(StemResponse {
                stem_id: stim.stem_id.clone(),
                sample_rate_hz: stim.sample_rate_hz,
                out_1: stim.in_1.iter().map(|&v| 0.6 * v).collect(),
                out_2: stim
                    .in_2
                    .as_ref()
                    .map(|r| r.iter().map(|&v| 0.5 * v).collect()),
                out_3: None,
                out_4: None,
                internal_nodes: BTreeMap::new(),
            })
        }
        fn render_frame(&mut self, frame: &StimulusFrame) -> Result<StemResponse, DnamError> {
            Ok(StemResponse {
                stem_id: format!("f_{}", frame.frame_index),
                sample_rate_hz: frame.sample_rate_hz,
                out_1: frame.in_1.iter().map(|&v| 0.6 * v).collect(),
                out_2: frame
                    .in_2
                    .as_ref()
                    .map(|r| r.iter().map(|&v| 0.5 * v).collect()),
                out_3: None,
                out_4: None,
                internal_nodes: BTreeMap::new(),
            })
        }
    }

    #[test]
    fn test_pipeline_stems_spectral_tilt_endpoint_probe_and_closed_loop() {
        let mut bad_bytes = [0_u8; 4_096];
        for (i, chunk) in bad_bytes.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            let v = if i == 10 { 2.0_f32 } else { 0.0_f32 };
            *chunk = v.to_le_bytes();
        }
        assert!(spectral_tilt_from_stmc_4096(&bad_bytes) > 0.0);

        let mut tgt = PassThroughTarget;
        let dry: Vec<f32> = (0..1_024)
            .map(|i| 0.2 * ((i as f32) * 0.07).sin())
            .collect();
        let (out_l, out_r) = render_endpoint_probe_48k(
            &mut tgt,
            &dry,
            44_100,
            TopologyProbeMode::TrueStereo2To2,
            &[0.5],
        )
        .unwrap();
        assert_eq!(out_l.len(), dry.len());
        assert_eq!(out_r.as_ref().map(Vec::len), Some(dry.len()));

        let (_, out_4cm_r) = render_endpoint_probe_48k(
            &mut tgt,
            &dry,
            48_000,
            TopologyProbeMode::FourCableMethod4Cm,
            &[],
        )
        .unwrap();
        assert!(out_4cm_r.is_none());

        let cfg = StimulusConfig {
            stem_id: "reference_pivot".to_string(),
            sample_rate_hz: 48_000,
            topology_mode: TopologyProbeMode::TrueStereo2To2,
            max_frames: 6,
            max_tail_frames: 1,
            ..StimulusConfig::default()
        };
        let (inpc, spec, _warns, tilt, _lag, pol) = run_single_closed_loop_stem(
            &mut tgt,
            cfg,
            true,
            BTreeMap::new(),
            None,
            Some((&dry, &out_l, out_r.as_deref(), &[8, 24])),
        )
        .unwrap();
        assert!(!inpc.is_empty());
        assert!(spec.extracted_physics.is_some());
        assert!(tilt.is_finite() && !pol);
    }
}
