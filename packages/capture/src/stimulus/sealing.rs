#![forbid(unsafe_code)]
//! `INPC`/`STMC` Capsule Sealing Helpers, Freeze-Transition Stem Synthesis, Control-Meta
//! Mapping, and `400 ms` Differential Mic-Pad Re-Capture (`stimulus::sealing`).
//!
//! Canonical References:
//! - `docs/specs/training/capture_and_alignment.md`
//!   (`ref[train.capture.planner.freeze-transition]`, `ref[train.capture.calib.clean-pad]`)
//! - `docs/specs/training/iterative_resume_and_caching.md` (`ref[train.cache.proj-vault]`)

use std::collections::BTreeMap;

use dnam_engine::schema::DnamError;
use zerocopy::IntoBytes;
use zerocopy::byteorder::little_endian::U32;

use crate::align::{compute_pcm_sha256, realign_fractional_kaiser64};
use crate::proj::capsules::build_proj_inpc_capsule;
use crate::proj::directory::StmcTrajectoryWindow;
use crate::proj::schema::LoopbackInverseFilter;
use crate::proj::vault::VaultCaptureSpec;
use crate::{
    CORESET_FP32_FRAMES_PER_STEM, CORESET_FP32_MAX_FRAMES_PER_STEM,
    CORESET_FP32_MIN_FRAMES_PER_STEM,
};

use super::ADAPTIVE_FRAME_SAMPLES;
use super::waveforms::{compute_stmc_psd_88_and_spectral_4096, encode_coreset_fp32_with_frames};

mod bulk_align;
pub(crate) mod controls;
pub(crate) mod freeze_and_pad;

pub(crate) use bulk_align::{
    clamp_lag_to_coherent_hf_wavefront, estimate_causal_bulk_alignment,
    refine_causal_wavefront_against_pre_ringing,
};
pub(crate) use controls::{
    TrajectoryInterpSpec, build_controls_meta_map, control_declared_bounds, default_control_vector,
    interpolate_frame_trajectories,
};
pub(crate) use freeze_and_pad::{normalize_stem_channel_to_48k, resample_48k_channels_to_sr};
pub use freeze_and_pad::{recapture_clipped_stem, recapture_clipped_stem_with_options};

/// `250 ms` (`12,000` samples at `48 kHz`) active `A5` coreset span inside streaming handoff frames.
pub(crate) const CORESET_A5_FRAMES_48K: usize = 12_000;
/// `3 * 4,608 = 13,824` samples at `48 kHz` (`12,000` `A5` coreset frames + `1,824` settle zeros).
pub(crate) const CORESET_WITH_SETTLE_48K: usize = 3 * ADAPTIVE_FRAME_SAMPLES;
pub(super) const SETTLE_PAD_SAMPLES_48K: usize = CORESET_WITH_SETTLE_48K - CORESET_A5_FRAMES_48K;

/// Cohesive inputs for encoding `INPC` dry provenance and `STMC` `VaultCaptureSpec` metadata.
pub(crate) struct StemSealRequest<'a> {
    pub stem_id: &'a str,
    pub is_reference_pivot: bool,
    pub seed_256: &'a [u8; 256],
    pub carrier_bins: &'a [usize],
    pub valid_frames: usize,
    pub dry_48k_l: &'a [f32],
    pub dry_48k_r: Option<&'a [f32]>,
    pub wet_48k_l: &'a [f32],
    pub wet_48k_r: Option<&'a [f32]>,
    pub windows: Vec<StmcTrajectoryWindow>,
    pub controls_meta: BTreeMap<String, serde_json::Value>,
    pub user_metadata: BTreeMap<String, serde_json::Value>,
    pub loopback_inverse: Option<&'a LoopbackInverseFilter>,
}

/// Shared sub-sample, clock-drift (`ppm`), and independent L/R polarity alignment parameters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct SharedStemAlignment {
    pub lag_samples: f64,
    pub clock_drift_ppm: f64,
    pub invert_l: bool,
    pub invert_r: bool,
}

struct AlignedCoresetSlices<'a> {
    dry_l: &'a [f32],
    dry_r: Option<&'a [f32]>,
    wet_l: &'a [f32],
    wet_r: Option<&'a [f32]>,
    lag_samples: f64,
    inv_pol: bool,
}

fn build_inpc_and_vault_spec(
    mut req: StemSealRequest<'_>,
    slices: &AlignedCoresetSlices<'_>,
) -> Result<(Vec<u8>, VaultCaptureSpec, f64, bool), DnamError> {
    let canonical_frames = if slices.dry_l.len() >= CORESET_FP32_MIN_FRAMES_PER_STEM {
        (slices.dry_l.len().min(CORESET_FP32_MAX_FRAMES_PER_STEM)) & !15
    } else {
        CORESET_FP32_FRAMES_PER_STEM
    };
    let active_samples = slices.dry_l.len().min(canonical_frames);
    let dry_fp32 = encode_coreset_fp32_with_frames(canonical_frames, slices.dry_l, slices.dry_r);
    let inpc_channels = if slices.dry_r.is_some() { 2_u16 } else { 1_u16 };

    let mut schedule_words = [U32::new(0); 80];
    schedule_words[0] = U32::new(req.carrier_bins.len() as u32);
    schedule_words[1] = U32::new(req.valid_frames as u32);
    schedule_words[2] = U32::new(active_samples as u32);
    for (idx, &b) in req.carrier_bins.iter().take(76).enumerate() {
        schedule_words[4 + idx] = U32::new(b as u32);
    }
    let mut schedule_320 = [0u8; 320];
    schedule_320.copy_from_slice(schedule_words.as_bytes());
    let inpc_bytes =
        build_proj_inpc_capsule(inpc_channels, req.seed_256, &schedule_320, &dry_fp32)?;

    let wet_fp32 = encode_coreset_fp32_with_frames(canonical_frames, slices.wet_l, slices.wet_r);
    let (psd_88, spec_4096) = compute_stmc_psd_88_and_spectral_4096(slices.wet_l, slices.wet_r);

    let provenance = crate::proj::schema::StemProvenance {
        input_pcm_sha256: compute_pcm_sha256(slices.dry_l),
        target_pcm_sha256: compute_pcm_sha256(
            &slices.wet_l[..slices.wet_l.len().min(canonical_frames)],
        ),
        num_frames: active_samples as u64,
    };
    req.user_metadata.insert(
        "wet_polarity_inverted".to_string(),
        serde_json::Value::Bool(slices.inv_pol),
    );

    let spec = VaultCaptureSpec {
        stem_id: req.stem_id.to_string(),
        is_reference_pivot: req.is_reference_pivot,
        enabled: true,
        is_stereo: slices.wet_r.is_some(),
        pad_gain_f32: 1.0,
        fractional_lag_samples_f32: slices.lag_samples as f32,
        controls_meta: req.controls_meta,
        provenance,
        user_metadata: req.user_metadata,
        extracted_physics: None,
        windows: req.windows,
        band_psd_summary_88: psd_88,
        n_comb_bins: req.carrier_bins.len() as u32,
        spectral_summary_4096: spec_4096,
        wet_coreset_fp32: wet_fp32,
        optional_spcm: None,
    };
    Ok((inpc_bytes, spec, slices.lag_samples, slices.inv_pol))
}

/// Seals `2.0–2.5 s` (`96,000–120,000`-frame `fp32`) dry/wet coresets into `(INPC, VaultCaptureSpec)`
/// with optional full sub-sample lag, `ppm` clock drift, and independent stereo polarities.
pub(crate) fn seal_coresets_to_inpc_and_vault_with_full_align(
    req: StemSealRequest<'_>,
    shared_align: Option<SharedStemAlignment>,
) -> Result<(Vec<u8>, VaultCaptureSpec, f64, bool), DnamError> {
    let take_frames = if req.dry_48k_l.len() >= CORESET_FP32_MIN_FRAMES_PER_STEM {
        (req.dry_48k_l.len().min(CORESET_FP32_MAX_FRAMES_PER_STEM)) & !15
    } else {
        req.dry_48k_l.len().min(CORESET_A5_FRAMES_48K)
    };
    let dry_l = &req.dry_48k_l[..take_frames];
    let dry_r = req.dry_48k_r.map(|r| &r[..r.len().min(take_frames)]);
    let dry_ref = &req.dry_48k_l[..req.wet_48k_l.len().min(req.dry_48k_l.len())];
    let wet_ref = &req.wet_48k_l[..dry_ref.len()];
    let align = shared_align.unwrap_or_else(|| {
        let (lag, pol, _) = estimate_causal_bulk_alignment(dry_ref, wet_ref);
        SharedStemAlignment {
            lag_samples: lag,
            clock_drift_ppm: 0.0,
            invert_l: pol,
            invert_r: pol,
        }
    });

    let mut aligned_wet_l = realign_fractional_kaiser64(
        req.wet_48k_l,
        align.lag_samples,
        align.clock_drift_ppm,
        align.invert_l,
    );
    let mut aligned_wet_r = req.wet_48k_r.filter(|r| !r.is_empty()).map(|r| {
        realign_fractional_kaiser64(r, align.lag_samples, align.clock_drift_ppm, align.invert_r)
    });
    if let Some(inv) = req.loopback_inverse
        && !inv.is_identity()
    {
        aligned_wet_l = inv.deconvolve_aligned_at_rate(&aligned_wet_l, 48_000);
        aligned_wet_r = aligned_wet_r.map(|r| inv.deconvolve_aligned_at_rate(&r, 48_000));
    }

    let wet_take_l = aligned_wet_l.len().min(take_frames);
    let slices = AlignedCoresetSlices {
        dry_l,
        dry_r,
        wet_l: &aligned_wet_l[..wet_take_l],
        wet_r: aligned_wet_r
            .as_deref()
            .map(|r| &r[..r.len().min(take_frames)]),
        lag_samples: align.lag_samples,
        inv_pol: align.invert_l,
    };
    build_inpc_and_vault_spec(req, &slices)
}

/// Seals `2.0–2.5 s` (`96,000–120,000`-frame `fp32`, zero-padded if shorter) dry/wet coresets into
/// `(INPC, VaultCaptureSpec)` with optional shared causal lag and independent stereo polarities.
pub(crate) fn seal_coresets_to_inpc_and_vault_with_stereo_override(
    req: StemSealRequest<'_>,
    shared_align: Option<(f64, bool, bool)>,
) -> Result<(Vec<u8>, VaultCaptureSpec, f64, bool), DnamError> {
    seal_coresets_to_inpc_and_vault_with_full_align(
        req,
        shared_align.map(|(lag, inv_l, inv_r)| SharedStemAlignment {
            lag_samples: lag,
            clock_drift_ppm: 0.0,
            invert_l: inv_l,
            invert_r: inv_r,
        }),
    )
}

/// Seals `2.0–2.5 s` (`96,000–120,000`-frame `fp32`, zero-padded if shorter) dry/wet coresets into
/// `(INPC, VaultCaptureSpec)` with optional shared alignment override.
pub(crate) fn seal_coresets_to_inpc_and_vault_with_override(
    req: StemSealRequest<'_>,
    shared_align: Option<(f64, bool)>,
) -> Result<(Vec<u8>, VaultCaptureSpec, f64, bool), DnamError> {
    seal_coresets_to_inpc_and_vault_with_stereo_override(
        req,
        shared_align.map(|(lag, inv)| (lag, inv, inv)),
    )
}

fn locate_coreset_align_span(dry_48k_l: &[f32]) -> (usize, usize, usize) {
    if dry_48k_l.len() >= CORESET_FP32_MIN_FRAMES_PER_STEM {
        let frames = (dry_48k_l.len().min(CORESET_FP32_MAX_FRAMES_PER_STEM)) & !15;
        return (0, dry_48k_l.len().min(CORESET_WITH_SETTLE_48K), frames);
    }
    const RING_GUARD: usize = 128;
    let has_leading_coreset = dry_48k_l.len() >= CORESET_WITH_SETTLE_48K + ADAPTIVE_FRAME_SAMPLES
        && dry_48k_l[CORESET_A5_FRAMES_48K + RING_GUARD..CORESET_WITH_SETTLE_48K - RING_GUARD]
            .iter()
            .all(|&v| v.abs() < 1.0e-3)
        && dry_48k_l[..CORESET_A5_FRAMES_48K]
            .iter()
            .any(|&v| v.abs() > 1.0e-3);
    let has_settle_pad = dry_48k_l.len() >= CORESET_WITH_SETTLE_48K
        && dry_48k_l[dry_48k_l.len() - SETTLE_PAD_SAMPLES_48K + RING_GUARD..]
            .iter()
            .all(|&v| v.abs() < 1.0e-3);
    let tail_span = if has_settle_pad {
        CORESET_WITH_SETTLE_48K
    } else {
        CORESET_A5_FRAMES_48K
    };
    let core_start = if has_leading_coreset {
        0
    } else {
        dry_48k_l.len().saturating_sub(tail_span)
    };
    let align_span = if has_leading_coreset {
        CORESET_WITH_SETTLE_48K
    } else {
        tail_span
    };
    (core_start, align_span, CORESET_A5_FRAMES_48K)
}

/// Aligns a full `48 kHz`-normalized stem on its onset window FIRST (handling bulk converter/DSP
/// latency without periodic comb aliases) before sealing up to `96,000` `fp32` frames.
pub(crate) fn align_full_stem_and_seal_vault_with_override(
    req: StemSealRequest<'_>,
    shared_align: Option<(f64, bool)>,
) -> Result<(Vec<u8>, VaultCaptureSpec, f64, bool), DnamError> {
    let (core_start, align_span, coreset_frames) = locate_coreset_align_span(req.dry_48k_l);
    let dry_align_slice =
        &req.dry_48k_l[core_start..(core_start + align_span).min(req.dry_48k_l.len())];
    let wet_align_end = req.wet_48k_l.len().min(core_start + dry_align_slice.len());
    let wet_align_slice = if core_start < wet_align_end {
        &req.wet_48k_l[core_start..wet_align_end]
    } else {
        &[]
    };
    let common_len = dry_align_slice.len().min(wet_align_slice.len());
    let (lag_samples, inv_pol) = shared_align.unwrap_or_else(|| {
        let (lag, pol, _) = estimate_causal_bulk_alignment(
            &dry_align_slice[..common_len],
            &wet_align_slice[..common_len],
        );
        (lag, pol)
    });

    let mut full_aligned_l = realign_fractional_kaiser64(req.wet_48k_l, lag_samples, 0.0, inv_pol);
    let mut full_aligned_r = req
        .wet_48k_r
        .filter(|r| !r.is_empty())
        .map(|r| realign_fractional_kaiser64(r, lag_samples, 0.0, inv_pol));
    if let Some(inv) = req.loopback_inverse
        && !inv.is_identity()
    {
        full_aligned_l = inv.deconvolve_aligned_at_rate(&full_aligned_l, 48_000);
        full_aligned_r = full_aligned_r.map(|r| inv.deconvolve_aligned_at_rate(&r, 48_000));
    }

    let dry_end = (core_start + coreset_frames).min(req.dry_48k_l.len());
    let dry_l = &req.dry_48k_l[core_start..dry_end];
    let dry_r = req
        .dry_48k_r
        .filter(|r| r.len() > core_start)
        .map(|r| &r[core_start..(core_start + dry_l.len()).min(r.len())]);

    let wet_start = core_start.min(full_aligned_l.len().saturating_sub(dry_l.len()));
    let wet_end = (wet_start + coreset_frames).min(full_aligned_l.len());
    let wet_l = &full_aligned_l[wet_start..wet_end];
    let wet_r = full_aligned_r.as_deref().map(|r| {
        let ws = core_start.min(r.len().saturating_sub(dry_l.len()));
        let we = (ws + coreset_frames).min(r.len());
        &r[ws..we]
    });

    let slices = AlignedCoresetSlices {
        dry_l,
        dry_r,
        wet_l,
        wet_r,
        lag_samples,
        inv_pol,
    };
    build_inpc_and_vault_spec(req, &slices)
}

#[cfg(test)]
mod tests {
    use super::super::waveforms::synthesize_a5_musical_transient_coreset;
    use super::*;

    #[test]
    fn test_seal_coresets_and_align_full_stem_variants() {
        let seed = [0x71u8; 256];
        let (dry_core, r_opt) =
            synthesize_a5_musical_transient_coreset(&seed, CORESET_A5_FRAMES_48K, 2, 48_000);
        let dry_r = r_opt.unwrap();
        let meta = BTreeMap::new();
        let win = vec![StmcTrajectoryWindow {
            control_id: 0,
            ctrl_kind: 0,
            active_opt: 0,
            u_phys: 0.5,
            window_weight: 1.0,
            emr_velocity: 0.0,
        }];

        let (inpc_a, spec_a, _, _) = seal_coresets_to_inpc_and_vault_with_override(
            StemSealRequest {
                stem_id: "seal_a",
                is_reference_pivot: true,
                seed_256: &seed,
                carrier_bins: &[6, 12],
                valid_frames: 2,
                dry_48k_l: &dry_core,
                dry_48k_r: None,
                wet_48k_l: &dry_core,
                wet_48k_r: None,
                windows: win.clone(),
                controls_meta: meta.clone(),
                user_metadata: BTreeMap::new(),
                loopback_inverse: None,
            },
            None,
        )
        .unwrap();
        assert!(!inpc_a.is_empty());
        assert_eq!(spec_a.stem_id, "seal_a");

        // Leading coreset + frame + settle span
        let mut lead_dry = dry_core.clone();
        lead_dry.resize(CORESET_WITH_SETTLE_48K + ADAPTIVE_FRAME_SAMPLES, 0.0);
        let (inpc_lead, spec_lead, _, _) = align_full_stem_and_seal_vault_with_override(
            StemSealRequest {
                stem_id: "seal_lead",
                is_reference_pivot: false,
                seed_256: &seed,
                carrier_bins: &[6, 12],
                valid_frames: 3,
                dry_48k_l: &lead_dry,
                dry_48k_r: Some(&dry_r),
                wet_48k_l: &lead_dry,
                wet_48k_r: Some(&lead_dry),
                windows: win.clone(),
                controls_meta: meta.clone(),
                user_metadata: BTreeMap::new(),
                loopback_inverse: None,
            },
            None,
        )
        .unwrap();
        assert!(!inpc_lead.is_empty());
        assert_eq!(spec_lead.stem_id, "seal_lead");

        // Deconvolution during sealing scales/equalizes wet stem before coreset packing.
        let (_, spec_ref0, _, _) = seal_coresets_to_inpc_and_vault_with_override(
            StemSealRequest {
                stem_id: "seal_ref0",
                is_reference_pivot: false,
                seed_256: &seed,
                carrier_bins: &[6, 12],
                valid_frames: 2,
                dry_48k_l: &dry_core,
                dry_48k_r: Some(&dry_r),
                wet_48k_l: &dry_core,
                wet_48k_r: Some(&dry_core),
                windows: win.clone(),
                controls_meta: meta.clone(),
                user_metadata: BTreeMap::new(),
                loopback_inverse: None,
            },
            Some((0.0, false)),
        )
        .unwrap();
        let mut inv = LoopbackInverseFilter::identity(48_000);
        inv.gain = 2.0;
        let half_wet: Vec<f32> = dry_core.iter().map(|&x| 0.5 * x).collect();
        let (_, spec_deconv, _, _) = seal_coresets_to_inpc_and_vault_with_override(
            StemSealRequest {
                stem_id: "seal_deconv",
                is_reference_pivot: false,
                seed_256: &seed,
                carrier_bins: &[6, 12],
                valid_frames: 2,
                dry_48k_l: &dry_core,
                dry_48k_r: Some(&dry_r),
                wet_48k_l: &half_wet,
                wet_48k_r: Some(&half_wet),
                windows: win.clone(),
                controls_meta: meta.clone(),
                user_metadata: BTreeMap::new(),
                loopback_inverse: Some(&inv),
            },
            Some((0.0, false)),
        )
        .unwrap();
        let decode_f32_le = |bytes: &[u8]| -> Vec<f32> {
            use zerocopy::FromBytes;
            use zerocopy::byteorder::little_endian::F32;
            <[F32]>::ref_from_bytes(bytes)
                .unwrap()
                .iter()
                .map(|w| w.get())
                .collect()
        };
        let ref0_pcm = decode_f32_le(&spec_ref0.wet_coreset_fp32);
        let deconv_pcm = decode_f32_le(&spec_deconv.wet_coreset_fp32);
        assert_eq!(ref0_pcm.len(), deconv_pcm.len());
        let max_diff_a = ref0_pcm
            .iter()
            .zip(&deconv_pcm)
            .fold(0.0_f32, |m, (&a, &b)| m.max((a - b).abs()));
        assert!(max_diff_a < 1.0e-5, "max_diff_a={max_diff_a}");

        let (_, spec_lead_ref0, _, _) = align_full_stem_and_seal_vault_with_override(
            StemSealRequest {
                stem_id: "seal_lead_ref0",
                is_reference_pivot: false,
                seed_256: &seed,
                carrier_bins: &[6, 12],
                valid_frames: 3,
                dry_48k_l: &lead_dry,
                dry_48k_r: Some(&dry_r),
                wet_48k_l: &lead_dry,
                wet_48k_r: Some(&lead_dry),
                windows: win.clone(),
                controls_meta: meta.clone(),
                user_metadata: BTreeMap::new(),
                loopback_inverse: None,
            },
            Some((0.0, false)),
        )
        .unwrap();
        let half_lead: Vec<f32> = lead_dry.iter().map(|&x| 0.5 * x).collect();
        let (_, spec_lead_deconv, _, _) = align_full_stem_and_seal_vault_with_override(
            StemSealRequest {
                stem_id: "seal_lead_deconv",
                is_reference_pivot: false,
                seed_256: &seed,
                carrier_bins: &[6, 12],
                valid_frames: 3,
                dry_48k_l: &lead_dry,
                dry_48k_r: Some(&dry_r),
                wet_48k_l: &half_lead,
                wet_48k_r: Some(&half_lead),
                windows: win,
                controls_meta: meta,
                user_metadata: BTreeMap::new(),
                loopback_inverse: Some(&inv),
            },
            Some((0.0, false)),
        )
        .unwrap();
        let lead_ref0_pcm = decode_f32_le(&spec_lead_ref0.wet_coreset_fp32);
        let lead_deconv_pcm = decode_f32_le(&spec_lead_deconv.wet_coreset_fp32);
        let max_diff_b = lead_ref0_pcm
            .iter()
            .zip(&lead_deconv_pcm)
            .fold(0.0_f32, |m, (&a, &b)| m.max((a - b).abs()));
        assert!(max_diff_b < 1.0e-5, "max_diff_b={max_diff_b}");
    }
}
