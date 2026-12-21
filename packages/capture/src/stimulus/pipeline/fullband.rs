#![forbid(unsafe_code)]
#![warn(missing_docs, missing_debug_implementations)]
//! Full-Bandwidth `2.0–2.5 s` (`96,000–120,000`-frame) `Schoukens–Pintelon` Stem Rendering,
//! Hybrid Alignment Sealing, Repeatability Profiling & Causal Probe Bridge (`stimulus::pipeline::fullband`).

use std::collections::BTreeMap;

use dnam_engine::schema::DnamError;

use crate::align::realign_fractional_kaiser64;
use crate::metrics::{TargetRepeatabilityProfile, build_r3_repeatability_probe_stream};
use crate::proj::directory::StmcTrajectoryWindow;
use crate::proj::schema::{ExtractedPhysics, LoopbackInverseFilter};
use crate::proj::vault::VaultCaptureSpec;
use crate::resampler::{resample_arbitrary_rate_to_48k, resampled_frame_len};
use crate::stimulus::laws::TopologyProbeMode;
use crate::stimulus::physics_probe;
use crate::stimulus::sealing::{
    SharedStemAlignment, StemSealRequest, resample_48k_channels_to_sr,
    seal_coresets_to_inpc_and_vault_with_full_align,
};
use crate::targets::{DistillationTarget, StemStimulus};

use crate::stimulus::pipeline::causal_probe::build_v3_causal_probe_excitation;
use crate::stimulus::pipeline::schoukens::{
    OddRandomMultisinePlan, Regime2DecayInput, SchoukensAnalysisConfig,
    analyze_schoukens_pintelon_physics,
};

mod active_align;
mod causal_guard;
mod star_schoukens;
mod vfold_render;

pub(crate) use active_align::compute_default_departure_inf;
pub(super) use active_align::run_active_alignment_probe_cascade;
pub use active_align::{StudioPrecheckReport, evaluate_studio_active_signal_precheck_400ms};
pub(super) use star_schoukens::{
    ReferencePivotCaptureRequest, capture_fullband_reference_pivot_schoukens,
};
pub(crate) use vfold_render::interpolate_uniform_knot_trajectories;
pub(super) use vfold_render::{FullbandVFoldStemRequest, render_and_seal_fullband_vfold_stem};

/// Returns the mono left channel of [`build_v3_causal_probe_excitation`] at `48 kHz`.
#[must_use]
pub(super) fn build_v3_causal_probe_excitation_48k() -> Vec<f32> {
    build_v3_causal_probe_excitation()
        .into_iter()
        .map(|lr| lr[0])
        .collect()
}

/// Resamples a rendered target response slice from `resp_sr` back onto the canonical `48 kHz` grid.
pub(super) fn normalize_response_to_48k(ch: &[f32], resp_sr: u32) -> Vec<f32> {
    let clamped = resp_sr.clamp(8_000, 384_000);
    if clamped == 48_000 {
        ch.to_vec()
    } else {
        let dst = resampled_frame_len(ch.len(), clamped, 48_000);
        resample_arbitrary_rate_to_48k(ch, clamped, Some(dst))
    }
}

/// Computes trailing zero-flush length at `48 kHz` required so fractional Kaiser-64 left-shift
/// alignment by `lag_samples` reads true flushed device output all the way to the final frame
/// instead of introducing a trailing brickwall zero-cliff (`REQ-1.6`).
#[inline]
pub(super) fn latency_tail_pad_48k(lag_samples: f64) -> usize {
    if !lag_samples.is_finite() || lag_samples <= 0.0 {
        0
    } else {
        (lag_samples.ceil() as usize).saturating_add(64).min(2_112)
    }
}

/// Input stem buffers and control sweeps for [`render_stem_48k`].
#[derive(Debug)]
pub(super) struct StemRenderRequest<'a> {
    pub stem_id: &'a str,
    pub sample_rate_hz: u32,
    pub topology_mode: TopologyProbeMode,
    pub dry_l_48k: &'a [f32],
    pub dry_r_48k: Option<&'a [f32]>,
    pub aux_in_3_48k: Option<&'a [f32]>,
    pub ctrl_start: &'a [f32],
    pub ctrl_end: Option<&'a [f32]>,
    pub tail_pad_48k: usize,
}

/// Renders a canonical `48 kHz` multi-channel stem through `target` (resampling cleanly to/from
/// `sample_rate_hz`) and returns `(wet_l_48k, Option<wet_r_48k>)`.
pub(super) fn render_stem_48k(
    target: &mut dyn DistillationTarget,
    req: StemRenderRequest<'_>,
) -> Result<(Vec<f32>, Option<Vec<f32>>), DnamError> {
    let sr = req.sample_rate_hz.clamp(8_000, 384_000);
    let need_aux = matches!(
        req.topology_mode,
        TopologyProbeMode::FourCableMethod4Cm | TopologyProbeMode::DualInToMono2To1
    );
    let fallback_aux = need_aux.then_some(req.dry_l_48k);
    let eff_aux = req.aux_in_3_48k.or(fallback_aux);
    let pad = req.tail_pad_48k;
    let padded_l;
    let padded_r;
    let padded_aux;
    let (dry_l_use, dry_r_use, aux_use) = if pad > 0 {
        padded_l = {
            let mut v = Vec::with_capacity(req.dry_l_48k.len() + pad);
            v.extend_from_slice(req.dry_l_48k);
            v.resize(req.dry_l_48k.len() + pad, 0.0);
            v
        };
        padded_r = req.dry_r_48k.map(|r| {
            let mut v = Vec::with_capacity(r.len() + pad);
            v.extend_from_slice(r);
            v.resize(r.len() + pad, 0.0);
            v
        });
        padded_aux = eff_aux.map(|a| {
            let mut v = Vec::with_capacity(a.len() + pad);
            v.extend_from_slice(a);
            v.resize(a.len() + pad, 0.0);
            v
        });
        (
            padded_l.as_slice(),
            padded_r.as_deref(),
            padded_aux.as_deref(),
        )
    } else {
        (req.dry_l_48k, req.dry_r_48k, eff_aux)
    };
    let (in_1, in_2, in_3) = resample_48k_channels_to_sr(sr, dry_l_use, dry_r_use, aux_use);

    let trajs = req.ctrl_end.map(|end_c| {
        let len = in_1.len().max(1);
        let ramp_len = if pad > 0 {
            resampled_frame_len(req.dry_l_48k.len(), 48_000, sr)
                .min(len)
                .max(1)
        } else {
            len
        };
        req.ctrl_start
            .iter()
            .zip(end_c.iter())
            .map(|(&c0, &c1)| {
                if (c1 - c0).abs() <= 1.0e-7 {
                    vec![c0; len]
                } else {
                    (0..len)
                        .map(|t| {
                            let alpha =
                                ((t.min(ramp_len - 1)) as f32) / ((ramp_len - 1).max(1) as f32);
                            c0 + (c1 - c0) * alpha
                        })
                        .collect()
                }
            })
            .collect::<Vec<Vec<f32>>>()
    });

    let stim = StemStimulus {
        stem_id: req.stem_id.to_string(),
        sample_rate_hz: sr,
        in_1,
        in_2,
        in_3,
        in_4: None,
        control_values: req.ctrl_start.to_vec(),
        control_trajectories: trajs,
        freeze_transition_window: None,
    };
    target.reset_state();
    let resp = target.render_stem(&stim)?;
    let wet_l_48k = normalize_response_to_48k(&resp.out_1, resp.sample_rate_hz);
    let wet_r_48k = resp
        .out_2
        .as_deref()
        .map(|o2| normalize_response_to_48k(o2, resp.sample_rate_hz));
    Ok((wet_l_48k, wet_r_48k))
}

/// Parameters describing a full-bandwidth (`96,000–120,000`-frame) stem seal request.
#[derive(Debug)]
pub(super) struct FullbandStemRequest<'a> {
    pub stem_id: &'a str,
    pub sample_rate_hz: u32,
    pub topology_mode: TopologyProbeMode,
    pub seed_256: &'a [u8; 256],
    pub carrier_bins: &'a [usize],
    pub valid_frames: usize,
    pub full_dry_l_48k: &'a [f32],
    pub full_dry_r_48k: Option<&'a [f32]>,
    pub aux_in_3_48k: Option<&'a [f32]>,
    pub ctrl_start: &'a [f32],
    pub ctrl_end: Option<&'a [f32]>,
    pub is_reference_pivot: bool,
    pub windows: Vec<StmcTrajectoryWindow>,
    pub controls_meta: BTreeMap<String, serde_json::Value>,
    pub user_metadata: BTreeMap<String, serde_json::Value>,
    pub shared_align: SharedStemAlignment,
    pub optional_spcm: Option<Vec<u8>>,
    pub pre_extracted_physics: Option<(ExtractedPhysics, BTreeMap<String, serde_json::Value>)>,
    pub pre_rendered_aligned_wet: Option<(Vec<f32>, Option<Vec<f32>>)>,
    pub loopback_inverse: Option<&'a LoopbackInverseFilter>,
}

/// Input slices for [`compute_star_schoukens_physics`].
#[derive(Debug)]
pub(super) struct StarPhysicsInputs<'a> {
    pub plan: &'a OddRandomMultisinePlan,
    pub r1_dry_period_l: &'a [f32],
    pub r1_settled_periods_l: &'a [&'a [f32]],
    pub r1_settled_periods_r: Option<&'a [&'a [f32]]>,
    pub aligned_wet_r2_l: &'a [f32],
    pub aligned_wet_r2_r: Option<&'a [f32]>,
    pub r2_gap_ranges: &'a [(usize, usize)],
    pub coreset_dry_l: &'a [f32],
    pub coreset_dry_r: Option<&'a [f32]>,
    pub coreset_wet_l: &'a [f32],
    pub coreset_wet_r: Option<&'a [f32]>,
    pub probe_comb_dry_l: &'a [f32],
    pub probe_comb_wet_l: &'a [f32],
    pub probe_comb_wet_r: Option<&'a [f32]>,
    pub probe_carrier_bins: &'a [usize],
    pub coreset_regime_offsets: [u32; 5],
    pub calb_noise_floor_dbfs: f32,
}

/// Computes merged `ExtractedPhysics` + `user_metadata` combining comb/echo probe telemetry and
/// `Schoukens–Pintelon` (`BLA`, even/odd distortion, `Law 0.A` variance, `EDC` $T_{60}$, offsets).
pub(super) fn compute_star_schoukens_physics(
    inputs: StarPhysicsInputs<'_>,
) -> (ExtractedPhysics, BTreeMap<String, serde_json::Value>) {
    let coreset_probe_len = 13_824
        .min(inputs.coreset_dry_l.len())
        .min(inputs.coreset_wet_l.len());
    let comb_len = 4_608
        .min(inputs.probe_comb_dry_l.len())
        .min(inputs.probe_comb_wet_l.len());
    let tail_start = inputs.r2_gap_ranges.last().map_or(
        inputs.probe_comb_wet_l.len().saturating_sub(4_608),
        |&(gs, ge)| {
            if ge.saturating_sub(gs) >= 4_608 && ge <= inputs.aligned_wet_r2_l.len() {
                gs
            } else {
                inputs.probe_comb_wet_l.len().saturating_sub(4_608)
            }
        },
    );
    let (tail_l, tail_r) = if let Some(&(gs, ge)) = inputs.r2_gap_ranges.last()
        && ge.saturating_sub(gs) >= 4_608
        && ge <= inputs.aligned_wet_r2_l.len()
    {
        (
            &inputs.aligned_wet_r2_l[tail_start..tail_start + 4_608],
            inputs
                .aligned_wet_r2_r
                .filter(|r| tail_start + 4_608 <= r.len())
                .map(|r| &r[tail_start..tail_start + 4_608])
                .or_else(|| {
                    inputs
                        .probe_comb_wet_r
                        .map(|r| &r[r.len().saturating_sub(4_608)..])
                }),
        )
    } else {
        (
            &inputs.probe_comb_wet_l[inputs.probe_comb_wet_l.len().saturating_sub(4_608)..],
            inputs
                .probe_comb_wet_r
                .map(|r| &r[r.len().saturating_sub(4_608)..]),
        )
    };

    let full_core_len = inputs.coreset_dry_l.len().min(inputs.coreset_wet_l.len());
    let mut r1_cat_dry = Vec::new();
    let mut r1_cat_wet_l = Vec::new();
    let mut r1_cat_wet_r = Vec::new();
    let (lfo_probe_dry_l, lfo_probe_wet_l, lfo_probe_wet_r) = if full_core_len >= 4 * 48_000 {
        (
            Some(&inputs.coreset_dry_l[..full_core_len]),
            Some(&inputs.coreset_wet_l[..full_core_len]),
            inputs
                .coreset_wet_r
                .filter(|r| r.len() >= full_core_len)
                .map(|r| &r[..full_core_len]),
        )
    } else if !inputs.r1_dry_period_l.is_empty() && !inputs.r1_settled_periods_l.is_empty() {
        let p_len = inputs.r1_dry_period_l.len();
        let total_r1: usize = inputs
            .r1_settled_periods_l
            .iter()
            .map(|p| p.len().min(p_len))
            .sum();
        if total_r1 >= 48_000.max(full_core_len) {
            r1_cat_dry.reserve(total_r1);
            r1_cat_wet_l.reserve(total_r1);
            let has_r = inputs
                .r1_settled_periods_r
                .is_some_and(|rs| rs.len() == inputs.r1_settled_periods_l.len());
            if has_r {
                r1_cat_wet_r.reserve(total_r1);
            }
            for (idx, wl_p) in inputs.r1_settled_periods_l.iter().enumerate() {
                let n_p = wl_p.len().min(p_len);
                r1_cat_dry.extend_from_slice(&inputs.r1_dry_period_l[..n_p]);
                r1_cat_wet_l.extend_from_slice(&wl_p[..n_p]);
                if let Some(wr_ps) = inputs.r1_settled_periods_r
                    && has_r
                    && wr_ps[idx].len() >= n_p
                {
                    r1_cat_wet_r.extend_from_slice(&wr_ps[idx][..n_p]);
                }
            }
            (
                Some(r1_cat_dry.as_slice()),
                Some(r1_cat_wet_l.as_slice()),
                (has_r && r1_cat_wet_r.len() == r1_cat_wet_l.len())
                    .then_some(r1_cat_wet_r.as_slice()),
            )
        } else if full_core_len > coreset_probe_len {
            (
                Some(&inputs.coreset_dry_l[..full_core_len]),
                Some(&inputs.coreset_wet_l[..full_core_len]),
                inputs
                    .coreset_wet_r
                    .filter(|r| r.len() >= full_core_len)
                    .map(|r| &r[..full_core_len]),
            )
        } else {
            (None, None, None)
        }
    } else if full_core_len > coreset_probe_len {
        (
            Some(&inputs.coreset_dry_l[..full_core_len]),
            Some(&inputs.coreset_wet_l[..full_core_len]),
            inputs
                .coreset_wet_r
                .filter(|r| r.len() >= full_core_len)
                .map(|r| &r[..full_core_len]),
        )
    } else {
        (None, None, None)
    };

    let mut base =
        physics_probe::extract_star_physics_from_input(&physics_probe::StarAudioProbeInput {
            coreset_dry_l: &inputs.coreset_dry_l[..coreset_probe_len],
            coreset_dry_r: inputs
                .coreset_dry_r
                .map(|r| &r[..coreset_probe_len.min(r.len())]),
            coreset_wet_l: &inputs.coreset_wet_l[..coreset_probe_len],
            coreset_wet_r: inputs
                .coreset_wet_r
                .map(|r| &r[..coreset_probe_len.min(r.len())]),
            comb_dry_l: &inputs.probe_comb_dry_l[..comb_len],
            comb_wet_l: &inputs.probe_comb_wet_l[..comb_len],
            comb_wet_r: inputs.probe_comb_wet_r.map(|r| &r[..comb_len.min(r.len())]),
            tail_wet_l: tail_l,
            tail_wet_r: tail_r,
            lfo_probe_dry_l,
            lfo_probe_wet_l,
            lfo_probe_wet_r,
            carrier_bins: inputs.probe_carrier_bins,
        });

    let sp = analyze_schoukens_pintelon_physics(
        inputs.plan,
        inputs.r1_dry_period_l,
        inputs.r1_settled_periods_l,
        inputs.r1_settled_periods_r,
        Regime2DecayInput {
            wet_l: inputs.aligned_wet_r2_l,
            wet_r: inputs.aligned_wet_r2_r,
            gap_ranges: inputs.r2_gap_ranges,
        },
        SchoukensAnalysisConfig {
            calb_noise_floor_dbfs: inputs.calb_noise_floor_dbfs,
            coreset_regime_offsets: inputs.coreset_regime_offsets,
        },
    );
    sp.apply_to_extracted_physics(&mut base.extracted);
    if inputs.r1_settled_periods_l.len() >= 2 && !sp.law0a_ltv_flag {
        base.extracted.lfo_freqs_hz.clear();
        base.metadata
            .insert("phys_lfo_hz".to_string(), serde_json::json!(0.0));
        base.metadata
            .insert("phys_lfo_depth".to_string(), serde_json::json!(0.0));
    }
    if !sp.edc_t60_s.is_finite() || sp.edc_t60_s == 0.0 {
        base.extracted.edc_t60_s = 0.0;
    } else {
        base.metadata.insert(
            "phys_rt60_s".to_string(),
            serde_json::json!(f64::from(sp.edc_t60_s)),
        );
    }
    (base.extracted, base.metadata)
}

/// Renders a shared `full_dry` coreset through `target` (or seals pre-rendered condensed `SPCM`
/// slices) and seals `INPC` + `VaultCaptureSpec` under full hybrid lag + PPM alignment.
pub(super) fn render_and_seal_fullband_stem(
    target: &mut dyn DistillationTarget,
    mut req: FullbandStemRequest<'_>,
) -> Result<(Vec<u8>, VaultCaptureSpec), DnamError> {
    let used_pre_rendered = req.pre_rendered_aligned_wet.is_some();
    let (wet_l_48k, wet_r_48k, eff_align) =
        if let Some((al_l, al_r)) = req.pre_rendered_aligned_wet.take() {
            (
                al_l,
                al_r,
                SharedStemAlignment {
                    lag_samples: 0.0,
                    clock_drift_ppm: 0.0,
                    invert_l: false,
                    invert_r: false,
                },
            )
        } else {
            let (wl, wr) = render_stem_48k(
                target,
                StemRenderRequest {
                    stem_id: req.stem_id,
                    sample_rate_hz: req.sample_rate_hz,
                    topology_mode: req.topology_mode,
                    dry_l_48k: req.full_dry_l_48k,
                    dry_r_48k: req.full_dry_r_48k,
                    aux_in_3_48k: req.aux_in_3_48k,
                    ctrl_start: req.ctrl_start,
                    ctrl_end: req.ctrl_end,
                    tail_pad_48k: latency_tail_pad_48k(req.shared_align.lag_samples),
                },
            )?;
            (wl, wr, req.shared_align)
        };

    let mut extracted_opt = None;
    if let Some((ep, meta)) = req.pre_extracted_physics.take() {
        req.user_metadata.extend(meta);
        extracted_opt = Some(ep);
    }

    let (inpc, mut spec, _, _) = seal_coresets_to_inpc_and_vault_with_full_align(
        StemSealRequest {
            stem_id: req.stem_id,
            is_reference_pivot: req.is_reference_pivot,
            seed_256: req.seed_256,
            carrier_bins: req.carrier_bins,
            valid_frames: req.valid_frames,
            dry_48k_l: req.full_dry_l_48k,
            dry_48k_r: req.full_dry_r_48k,
            wet_48k_l: &wet_l_48k,
            wet_48k_r: wet_r_48k.as_deref(),
            windows: req.windows,
            controls_meta: req.controls_meta,
            user_metadata: req.user_metadata,
            loopback_inverse: if used_pre_rendered {
                None
            } else {
                req.loopback_inverse
            },
        },
        Some(eff_align),
    )?;
    if used_pre_rendered {
        spec.fractional_lag_samples_f32 = req.shared_align.lag_samples as f32;
        if req.shared_align.invert_l {
            spec.user_metadata
                .insert("wet_polarity_inverted".to_string(), serde_json::json!(true));
        }
        if req.shared_align.invert_r {
            spec.user_metadata.insert(
                "wet_r_polarity_inverted".to_string(),
                serde_json::json!(true),
            );
        }
        if req.shared_align.clock_drift_ppm != 0.0 {
            spec.user_metadata.insert(
                "clock_drift_ppm".to_string(),
                serde_json::json!(req.shared_align.clock_drift_ppm),
            );
        }
    }
    if let Some(ext) = extracted_opt {
        spec.extracted_physics = Some(ext);
    }
    if req.optional_spcm.is_some() {
        spec.optional_spcm = req.optional_spcm;
    }
    Ok((inpc, spec))
}

/// Renders [`build_r3_repeatability_probe_stream`] through `target` and measures empirical `R = 3`
/// nominal + quiet repeatability floors (`TargetRepeatabilityProfile`) strictly from `(x, y)` probes.
pub(super) fn probe_target_repeatability_profiles(
    target: &mut dyn DistillationTarget,
    sample_rate_hz: u32,
    topology_mode: TopologyProbeMode,
    control_values: &[f32],
    shared_align: SharedStemAlignment,
) -> Result<[TargetRepeatabilityProfile; 2], DnamError> {
    let sr = sample_rate_hz.clamp(8_000, 384_000);
    let rep_bundle = build_r3_repeatability_probe_stream(48_000.0);
    let dry_l: Vec<f32> = rep_bundle.stream.iter().map(|lr| lr[0]).collect();
    let dry_r: Vec<f32> = rep_bundle.stream.iter().map(|lr| lr[1]).collect();
    let need_stereo = matches!(
        topology_mode,
        TopologyProbeMode::TrueStereo2To2 | TopologyProbeMode::DualInToMono2To1
    );
    let (wet_l_48k, wet_r_48k) = render_stem_48k(
        target,
        StemRenderRequest {
            stem_id: "repeatability_probe",
            sample_rate_hz: sr,
            topology_mode,
            dry_l_48k: &dry_l,
            dry_r_48k: need_stereo.then_some(dry_r.as_slice()),
            aux_in_3_48k: None,
            ctrl_start: control_values,
            ctrl_end: None,
            tail_pad_48k: latency_tail_pad_48k(shared_align.lag_samples),
        },
    )?;
    let mut al_l = realign_fractional_kaiser64(
        &wet_l_48k,
        shared_align.lag_samples,
        shared_align.clock_drift_ppm,
        shared_align.invert_l,
    );
    al_l.truncate(dry_l.len());
    let wl: Vec<f64> = al_l.iter().map(|&v| f64::from(v)).collect();
    let wr_opt = wet_r_48k.as_deref().map(|o2| {
        let mut al_r = realign_fractional_kaiser64(
            o2,
            shared_align.lag_samples,
            shared_align.clock_drift_ppm,
            shared_align.invert_r,
        );
        al_r.truncate(dry_l.len());
        al_r.into_iter().map(f64::from).collect::<Vec<f64>>()
    });
    let prof = TargetRepeatabilityProfile::from_r3_probe_response(
        &rep_bundle,
        &wl,
        wr_opt.as_deref(),
        48_000.0,
        wr_opt.is_some(),
    );
    Ok([prof, prof])
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;
    use crate::proj::capsules::{decode_proj_inpc_f32, decode_proj_stmc_f32};
    use crate::proj::directory::{verify_proj_inpc_capsule, verify_proj_stmc_capsule};
    use crate::stimulus::pipeline::schoukens::{
        SCHOUKENS_CORESET_25S_OFFSETS, build_schoukens_pintelon_coreset_48k,
    };
    use crate::targets::StemResponse;

    struct PassTarget;
    impl DistillationTarget for PassTarget {
        fn reset_state(&mut self) {}
        fn render_stem(&mut self, s: &StemStimulus) -> Result<StemResponse, DnamError> {
            Ok(StemResponse {
                stem_id: s.stem_id.clone(),
                sample_rate_hz: s.sample_rate_hz,
                out_1: s.in_1.clone(),
                out_2: None,
                out_3: None,
                out_4: None,
                internal_nodes: BTreeMap::new(),
            })
        }
    }

    #[test]
    fn test_fullband_render_and_seal_120k_schoukens_with_ppm_and_aux() {
        let seed = [0x61_u8; 256];
        let exc = build_schoukens_pintelon_coreset_48k(
            &seed,
            TopologyProbeMode::Mono1To1,
            120_000,
            &BTreeSet::new(),
        );
        let mut target = PassTarget;
        let win = vec![StmcTrajectoryWindow {
            control_id: 0,
            ctrl_kind: 0,
            active_opt: 0,
            u_phys: 0.0,
            window_weight: 1.0,
            emr_velocity: 0.0,
        }];
        let align = SharedStemAlignment {
            lag_samples: 0.0,
            clock_drift_ppm: 0.0,
            invert_l: false,
            invert_r: false,
        };
        let (inpc, spec) = render_and_seal_fullband_stem(
            &mut target,
            FullbandStemRequest {
                stem_id: "star_120k",
                sample_rate_hz: 48_000,
                topology_mode: TopologyProbeMode::Mono1To1,
                seed_256: &seed,
                carrier_bins: &[23, 57],
                valid_frames: 6,
                full_dry_l_48k: &exc.dry_l,
                full_dry_r_48k: None,
                aux_in_3_48k: None,
                ctrl_start: &[],
                ctrl_end: None,
                is_reference_pivot: true,
                windows: win,
                controls_meta: BTreeMap::new(),
                user_metadata: BTreeMap::new(),
                shared_align: align,
                optional_spcm: None,
                pre_extracted_physics: None,
                pre_rendered_aligned_wet: None,
                loopback_inverse: None,
            },
        )
        .unwrap();
        let inpc_view = verify_proj_inpc_capsule(&inpc).unwrap();
        assert_eq!(inpc_view.num_frames, 120_000);
        let (dl, _) = decode_proj_inpc_f32(&inpc_view);
        assert_eq!(dl.len(), SCHOUKENS_CORESET_25S_OFFSETS[4] as usize);

        let stmc_bytes = {
            let mut f = crate::proj::STMC_FLAG_ENABLED | crate::proj::STMC_FLAG_REFERENCE_PIVOT;
            if spec.is_stereo {
                f |= crate::proj::STMC_FLAG_STEREO;
            }
            crate::proj::capsules::build_proj_stmc_capsule(
                0,
                f,
                spec.pad_gain_f32,
                spec.fractional_lag_samples_f32,
                &spec.band_psd_summary_88,
                spec.n_comb_bins,
                &spec.windows,
                &spec.spectral_summary_4096,
                &spec.wet_coreset_fp32,
            )
            .unwrap()
        };
        let stmc_view = verify_proj_stmc_capsule(&stmc_bytes).unwrap();
        let (wl, _) = decode_proj_stmc_f32(&stmc_view);
        assert_eq!(wl.len(), 120_000);
    }

    #[test]
    fn test_fullband_96k_ctrl_end_4cm_and_short_r2_r_guard() {
        let seed = [0x62_u8; 256];
        let exc = build_schoukens_pintelon_coreset_48k(
            &seed,
            TopologyProbeMode::FourCableMethod4Cm,
            96_000,
            &BTreeSet::new(),
        );
        let mut target = PassTarget;
        let win = vec![StmcTrajectoryWindow {
            control_id: 0,
            ctrl_kind: 0,
            active_opt: 0,
            u_phys: 0.25,
            window_weight: 1.0,
            emr_velocity: 0.5,
        }];
        let align = SharedStemAlignment {
            lag_samples: 0.0,
            clock_drift_ppm: 12.0,
            invert_l: false,
            invert_r: false,
        };
        let (inpc, spec) = render_and_seal_fullband_stem(
            &mut target,
            FullbandStemRequest {
                stem_id: "sweep_4cm_96k",
                sample_rate_hz: 96_000,
                topology_mode: TopologyProbeMode::FourCableMethod4Cm,
                seed_256: &seed,
                carrier_bins: &[23, 57],
                valid_frames: 6,
                full_dry_l_48k: &exc.dry_l,
                full_dry_r_48k: exc.dry_r.as_deref(),
                aux_in_3_48k: exc.aux_in_3.as_deref(),
                ctrl_start: &[0.25],
                ctrl_end: Some(&[0.75]),
                is_reference_pivot: false,
                windows: win.clone(),
                controls_meta: BTreeMap::new(),
                user_metadata: BTreeMap::new(),
                shared_align: align,
                optional_spcm: None,
                pre_extracted_physics: None,
                pre_rendered_aligned_wet: None,
                loopback_inverse: None,
            },
        )
        .unwrap();
        assert_eq!(verify_proj_inpc_capsule(&inpc).unwrap().num_frames, 96_000);
        assert_eq!(spec.stem_id, "sweep_4cm_96k");

        // Exercise `compute_star_schoukens_physics` short `aligned_wet_r2_r` tail bounds guard
        // plus `pre_extracted_physics`, `pre_rendered_aligned_wet`, and `optional_spcm` paths.
        let plan = crate::stimulus::pipeline::schoukens::build_odd_random_multisine_plan(
            &seed,
            &BTreeSet::new(),
        );
        let r1 = &exc.dry_l[..16_384];
        let r2 = &exc.dry_l[..12_000];
        let pre_phys = compute_star_schoukens_physics(StarPhysicsInputs {
            plan: &plan,
            r1_dry_period_l: r1,
            r1_settled_periods_l: &[r1],
            r1_settled_periods_r: None,
            aligned_wet_r2_l: r2,
            aligned_wet_r2_r: Some(&r2[..100]),
            r2_gap_ranges: &[(5_000, 10_000)],
            coreset_dry_l: &exc.dry_l[..13_824],
            coreset_dry_r: None,
            coreset_wet_l: &exc.dry_l[..13_824],
            coreset_wet_r: None,
            probe_comb_dry_l: &exc.dry_l[..4_608],
            probe_comb_wet_l: &exc.dry_l[..4_608],
            probe_comb_wet_r: Some(&exc.dry_l[..4_608]),
            probe_carrier_bins: &[23, 57],
            coreset_regime_offsets:
                crate::stimulus::pipeline::schoukens::SCHOUKENS_CORESET_20S_OFFSETS,
            calb_noise_floor_dbfs: -100.0,
        });
        let comb_r_mismatch: Vec<f32> = exc.dry_l[..4_608].iter().map(|&v| -0.4 * v).collect();
        let (lti_ep, lti_meta) = compute_star_schoukens_physics(StarPhysicsInputs {
            plan: &plan,
            r1_dry_period_l: r1,
            r1_settled_periods_l: &[r1, r1],
            r1_settled_periods_r: Some(&[r1, r1]),
            aligned_wet_r2_l: r2,
            aligned_wet_r2_r: Some(r2),
            r2_gap_ranges: &[(5_000, 10_000)],
            coreset_dry_l: &exc.dry_l[..13_824],
            coreset_dry_r: None,
            coreset_wet_l: &exc.dry_l[..13_824],
            coreset_wet_r: Some(&exc.dry_l[..13_824]),
            probe_comb_dry_l: &exc.dry_l[..4_608],
            probe_comb_wet_l: &exc.dry_l[..4_608],
            probe_comb_wet_r: Some(&comb_r_mismatch),
            probe_carrier_bins: &[23, 57],
            coreset_regime_offsets:
                crate::stimulus::pipeline::schoukens::SCHOUKENS_CORESET_20S_OFFSETS,
            calb_noise_floor_dbfs: -100.0,
        });
        assert!(!lti_ep.law0a_ltv_flag);
        assert!(lti_ep.lfo_freqs_hz.is_empty());
        assert_eq!(lti_meta.get("phys_lfo_hz"), Some(&serde_json::json!(0.0)));
        let (_, spec_short_r) = render_and_seal_fullband_stem(
            &mut target,
            FullbandStemRequest {
                stem_id: "pre_short_r",
                sample_rate_hz: 48_000,
                topology_mode: TopologyProbeMode::MonoToStereo1To2,
                seed_256: &seed,
                carrier_bins: &[23, 57],
                valid_frames: 6,
                full_dry_l_48k: &exc.dry_l,
                full_dry_r_48k: None,
                aux_in_3_48k: None,
                ctrl_start: &[],
                ctrl_end: None,
                is_reference_pivot: true,
                windows: win,
                controls_meta: BTreeMap::new(),
                user_metadata: BTreeMap::new(),
                shared_align: SharedStemAlignment {
                    lag_samples: 1.5,
                    clock_drift_ppm: 0.0,
                    invert_l: true,
                    invert_r: false,
                },
                optional_spcm: Some(vec![0_u8; 64]),
                pre_extracted_physics: Some(pre_phys),
                pre_rendered_aligned_wet: Some((exc.dry_l.clone(), Some(exc.dry_l.clone()))),
                loopback_inverse: None,
            },
        )
        .unwrap();
        assert!(spec_short_r.extracted_physics.is_some());
        assert_eq!(
            spec_short_r.user_metadata.get("wet_polarity_inverted"),
            Some(&serde_json::json!(true))
        );
    }

    #[test]
    fn test_latency_tail_pad_flushes_delayed_target_without_trailing_zero_cliff() {
        struct DelayedTarget(usize);
        impl DistillationTarget for DelayedTarget {
            fn reset_state(&mut self) {}
            fn render_stem(&mut self, s: &StemStimulus) -> Result<StemResponse, DnamError> {
                let mut out = vec![0.0_f32; s.in_1.len()];
                if self.0 < s.in_1.len() {
                    out[self.0..].copy_from_slice(&s.in_1[..s.in_1.len() - self.0]);
                }
                Ok(StemResponse {
                    stem_id: s.stem_id.clone(),
                    sample_rate_hz: s.sample_rate_hz,
                    out_1: out,
                    out_2: None,
                    out_3: None,
                    out_4: None,
                    internal_nodes: BTreeMap::new(),
                })
            }
        }
        let seed = [0x42_u8; 256];
        let n = crate::CORESET_FP32_MIN_FRAMES_PER_STEM;
        let dry: Vec<f32> = (0..n)
            .map(|i| 0.35 * (std::f32::consts::TAU * 220.0 * (i as f32) / 48_000.0).sin())
            .collect();
        let mut target = DelayedTarget(37);
        let (_, spec) = render_and_seal_fullband_stem(
            &mut target,
            FullbandStemRequest {
                stem_id: "delayed_37",
                sample_rate_hz: 48_000,
                topology_mode: TopologyProbeMode::Mono1To1,
                seed_256: &seed,
                carrier_bins: &[23],
                valid_frames: 6,
                full_dry_l_48k: &dry,
                full_dry_r_48k: None,
                aux_in_3_48k: None,
                ctrl_start: &[],
                ctrl_end: None,
                is_reference_pivot: false,
                windows: Vec::new(),
                controls_meta: BTreeMap::new(),
                user_metadata: BTreeMap::new(),
                shared_align: SharedStemAlignment {
                    lag_samples: 37.0,
                    clock_drift_ppm: 0.0,
                    invert_l: false,
                    invert_r: false,
                },
                optional_spcm: None,
                pre_extracted_physics: None,
                pre_rendered_aligned_wet: None,
                loopback_inverse: None,
            },
        )
        .unwrap();
        let wet_f32 =
            <[zerocopy::byteorder::little_endian::F32] as zerocopy::FromBytes>::ref_from_bytes(
                &spec.wet_coreset_fp32,
            )
            .unwrap();
        let tail_max_err = dry[n - 64..n]
            .iter()
            .zip(&wet_f32[n - 64..n])
            .map(|(&d, w)| (d - w.get()).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            tail_max_err < 1.0e-4,
            "trailing 37-sample latency flush must preserve final frames without zero cliff: max_err={tail_max_err}"
        );
    }
}
