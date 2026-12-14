#![forbid(unsafe_code)]
#![warn(missing_docs, missing_debug_implementations)]
//! Data-driven off-center `STMC` stem extraction for Stage B Anchor Co-Training (`REQ-1.6`, `REQ-1.9`).

use std::collections::BTreeMap;

use dnam_vm::control::bus::dispatch::control_stride_for_rate;

use crate::proj::capsules::verify_proj_stmc_capsule;
use crate::proj::schema::DnamProjManifest;
use crate::proj::{STMC_FLAG_MODE_A_SWEEP, STMC_FLAG_STEREO};
use crate::solver::decode_coreset_lr;
use crate::solver::stage_c_knobs::decode_sweep_windows_to_3khz_ticks;

const MIN_CONTRASTIVE_STEM_FRAMES: usize = 64;
const MIN_REGIME2_FRAMES: usize = 256;

/// Stationary off-center candidate stem wet coreset audio passed into Stage B Anchor Co-Training.
#[derive(Debug, Clone)]
pub struct ContrastiveStemAudio {
    /// Deterministic stem identifier from `stems_registry`.
    pub stem_id: String,
    /// Physical control coordinates parsed from `controls_meta`.
    pub phys_controls: Vec<f64>,
    /// Stereo (`[L, R]`) target waveform decoded from an enabled non-`StarCenter` `STMC` capsule.
    pub wet_lr: Vec<[f32; 2]>,
}

/// Dynamic `MODE_A_SWEEP` stem coreset audio and `3 kHz` control trajectory passed into Stage B
/// multi-scale Matryoshka optimization (`REQ-1.6`, `REQ-1.9`).
#[derive(Debug, Clone)]
pub struct ModeASweepStemAudio {
    /// Deterministic stem identifier from `stems_registry`.
    pub stem_id: String,
    /// Anchor physical control coordinates parsed from `controls_meta`.
    pub phys_controls: Vec<f64>,
    /// Per-tick (`3 kHz`, `16` samples @ `48 kHz`) physical control vectors across `wet_lr`.
    pub sweep_phys_ticks: Vec<Vec<f64>>,
    /// Stereo (`[L, R]`) target waveform decoded from an enabled `STMC_FLAG_MODE_A_SWEEP` capsule.
    pub wet_lr: Vec<[f32; 2]>,
}

/// Owned `f64` target buffers for one valid off-center stem ready for `GraControlStem`.
pub(super) struct ContrastiveStemF64 {
    pub(super) stem_id: String,
    pub(super) phys_controls: Vec<f64>,
    pub(super) len: usize,
    pub(super) target_l: Vec<f64>,
    pub(super) target_r: Vec<f64>,
}

/// Owned `f64` target buffers and `3 kHz` trajectory for one `MODE_A_SWEEP` stem.
pub(super) struct ModeASweepStemF64 {
    pub(super) stem_id: String,
    pub(super) phys_controls: Vec<f64>,
    pub(super) sweep_phys_ticks: Vec<Vec<f64>>,
    pub(super) len: usize,
    pub(super) target_l: Vec<f64>,
    pub(super) target_r: Vec<f64>,
}

fn stem_matches_star_inpc_dry(
    manifest: &DnamProjManifest,
    stem: &crate::proj::schema::StemRegistryEntry,
) -> bool {
    let star_sha = manifest
        .stems_registry
        .iter()
        .find(|s| s.enabled && s.is_star_center)
        .map(|s| s.provenance.input_pcm_sha256.as_str())
        .filter(|h| !h.is_empty());
    match star_sha {
        Some(ref_sha) if !stem.provenance.input_pcm_sha256.is_empty() => {
            stem.provenance.input_pcm_sha256 == ref_sha
        }
        _ => true,
    }
}

/// Extracts enabled, verified, stationary (`!STMC_FLAG_MODE_A_SWEEP`) non-`StarCenter` stems from
/// `manifest` + `stmc_by_id` using purely audio/flag metadata (`0` control-name heuristics).
#[must_use]
pub(crate) fn collect_contrastive_offcenter_stems(
    manifest: &DnamProjManifest,
    stmc_by_id: &BTreeMap<u32, Vec<u8>>,
    active_frames: usize,
) -> Vec<ContrastiveStemAudio> {
    if manifest.base.controls_schema.is_empty() {
        return Vec::new();
    }
    let base_ctrls = crate::solver::stage_c_knobs::star_center_control_values(manifest);
    let mut out = Vec::new();
    for stem in manifest
        .stems_registry
        .iter()
        .filter(|s| s.enabled && !s.is_star_center && stem_matches_star_inpc_dry(manifest, s))
    {
        let Some(stmc_raw) = stmc_by_id.get(&stem.chunk_id) else {
            continue;
        };
        let Ok(view) = verify_proj_stmc_capsule(stmc_raw) else {
            continue;
        };
        if (view.flags & STMC_FLAG_MODE_A_SWEEP) != 0 {
            continue;
        }
        let ch = if (view.flags & STMC_FLAG_STEREO) != 0 {
            2
        } else {
            1
        };
        let mut wet_lr = decode_coreset_lr(view.wet_coreset_fp32, ch);
        if active_frames > 0 && wet_lr.len() > active_frames {
            wet_lr.truncate(active_frames);
        }
        if wet_lr.len() < MIN_CONTRASTIVE_STEM_FRAMES
            || !wet_lr.iter().all(|&[l, r]| l.is_finite() && r.is_finite())
        {
            continue;
        }
        let phys_f32 = crate::solver::stage_c_knobs::parse_stem_control_values(
            manifest,
            &stem.controls_meta,
            &base_ctrls,
        );
        out.push(ContrastiveStemAudio {
            stem_id: stem.stem_id.clone(),
            phys_controls: phys_f32.into_iter().map(f64::from).collect(),
            wet_lr,
        });
    }
    out
}

/// Extracts enabled, verified `STMC_FLAG_MODE_A_SWEEP` stems matching `StarCenter`'s `INPC` dry
/// provenance along with their `3 kHz` uniform-knot physical trajectories (`REQ-1.6`, `REQ-1.9`).
#[must_use]
pub(crate) fn collect_mode_a_sweep_stems(
    manifest: &DnamProjManifest,
    stmc_by_id: &BTreeMap<u32, Vec<u8>>,
    active_frames: usize,
    sr_hz: f64,
) -> Vec<ModeASweepStemAudio> {
    if manifest.base.controls_schema.is_empty() {
        return Vec::new();
    }
    let base_ctrls = crate::solver::stage_c_knobs::star_center_control_values(manifest);
    let tick_stride = (control_stride_for_rate(sr_hz as f32) as usize).max(4);
    let mut out = Vec::new();
    for stem in manifest
        .stems_registry
        .iter()
        .filter(|s| s.enabled && !s.is_star_center && stem_matches_star_inpc_dry(manifest, s))
    {
        let Some(stmc_raw) = stmc_by_id.get(&stem.chunk_id) else {
            continue;
        };
        let Ok(view) = verify_proj_stmc_capsule(stmc_raw) else {
            continue;
        };
        if (view.flags & STMC_FLAG_MODE_A_SWEEP) == 0 {
            continue;
        }
        let ch = if (view.flags & STMC_FLAG_STEREO) != 0 {
            2
        } else {
            1
        };
        let mut wet_lr = decode_coreset_lr(view.wet_coreset_fp32, ch);
        let prov_frames = usize::try_from(stem.provenance.num_frames).unwrap_or(0);
        let bound = if active_frames > 0 {
            if prov_frames >= MIN_CONTRASTIVE_STEM_FRAMES {
                active_frames.min(prov_frames)
            } else {
                active_frames
            }
        } else {
            prov_frames
        };
        if bound > 0 && wet_lr.len() > bound {
            wet_lr.truncate(bound);
        }
        if wet_lr.len() < MIN_CONTRASTIVE_STEM_FRAMES
            || !wet_lr.iter().all(|&[l, r]| l.is_finite() && r.is_finite())
        {
            continue;
        }
        let phys_f32 = crate::solver::stage_c_knobs::parse_stem_control_values(
            manifest,
            &stem.controls_meta,
            &base_ctrls,
        );
        let sweep_phys_ticks =
            decode_sweep_windows_to_3khz_ticks(&view.windows, &phys_f32, wet_lr.len(), tick_stride);
        out.push(ModeASweepStemAudio {
            stem_id: stem.stem_id.clone(),
            phys_controls: phys_f32.into_iter().map(f64::from).collect(),
            sweep_phys_ticks,
            wet_lr,
        });
    }
    out
}

/// Extracts valid `StarCenter` Regime-2 frame offsets `(r2, r3)` from `extracted_physics` when
/// available and bounded by `active_frames`.
#[must_use]
pub(crate) fn extract_star_regime_offsets(
    manifest: &DnamProjManifest,
    active_frames: usize,
) -> Option<(usize, usize)> {
    let star = manifest
        .stems_registry
        .iter()
        .find(|s| s.enabled && s.is_star_center)?;
    let ep = star.extracted_physics.as_ref()?;
    let o = ep.coreset_regime_offsets;
    let bound = if active_frames > 0 {
        active_frames
    } else {
        o[4] as usize
    };
    let valid = o[4] > 0
        && o[0] == 0
        && o[0] <= o[1]
        && o[1] <= o[2]
        && o[2] < o[3]
        && o[3] <= o[4]
        && (o[3] as usize) <= bound
        && (o[3] - o[2]) as usize >= MIN_REGIME2_FRAMES;
    if valid {
        Some((o[2] as usize, o[3] as usize))
    } else {
        None
    }
}

/// Converts valid off-center [`ContrastiveStemAudio`] stems to `f64` target buffers honoring
/// `mono_out` and minimum length `> warmup + 8`.
pub(super) fn prepare_contrastive_stem_buffers(
    stems: &[ContrastiveStemAudio],
    mono_out: bool,
    active_samples: usize,
    warmup: usize,
) -> Vec<ContrastiveStemF64> {
    let min_len = warmup.saturating_add(9);
    let mut out = Vec::new();
    for stem in stems {
        let n = stem.wet_lr.len().min(active_samples);
        if n < min_len {
            continue;
        }
        let target_l: Vec<f64> = stem.wet_lr[..n].iter().map(|lr| f64::from(lr[0])).collect();
        let target_r: Vec<f64> = stem.wet_lr[..n]
            .iter()
            .map(|lr| f64::from(if mono_out { lr[0] } else { lr[1] }))
            .collect();
        out.push(ContrastiveStemF64 {
            stem_id: stem.stem_id.clone(),
            phys_controls: stem.phys_controls.clone(),
            len: n,
            target_l,
            target_r,
        });
    }
    out
}

/// Converts valid [`ModeASweepStemAudio`] stems to `f64` target buffers honoring `mono_out` and
/// minimum length `> warmup + 8`.
pub(super) fn prepare_mode_a_sweep_stem_buffers(
    stems: &[ModeASweepStemAudio],
    mono_out: bool,
    active_samples: usize,
    warmup: usize,
    tick_stride: usize,
) -> Vec<ModeASweepStemF64> {
    let min_len = warmup.saturating_add(9);
    let stride = tick_stride.max(4);
    let mut out = Vec::new();
    for stem in stems {
        let n = stem.wet_lr.len().min(active_samples);
        if n < min_len {
            continue;
        }
        let target_l: Vec<f64> = stem.wet_lr[..n].iter().map(|lr| f64::from(lr[0])).collect();
        let target_r: Vec<f64> = stem.wet_lr[..n]
            .iter()
            .map(|lr| f64::from(if mono_out { lr[0] } else { lr[1] }))
            .collect();
        let n_ticks = n.div_ceil(stride).max(1).min(stem.sweep_phys_ticks.len());
        if n_ticks == 0 {
            continue;
        }
        out.push(ModeASweepStemF64 {
            stem_id: stem.stem_id.clone(),
            phys_controls: stem.phys_controls.clone(),
            sweep_phys_ticks: stem.sweep_phys_ticks[..n_ticks].to_vec(),
            len: n,
            target_l,
            target_r,
        });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::proj::capsules::{StmcTrajectoryWindow, build_proj_stmc_capsule};
    use crate::proj::schema::{ExtractedPhysics, StemProvenance, StemRegistryEntry};
    use crate::proj::{STMC_FLAG_ENABLED, STMC_FLAG_STAR_CENTER};
    use dnam_engine::schema::ControlSchemaDef;

    fn mk_stem_entry(chunk_id: u32, is_star: bool, enabled: bool) -> StemRegistryEntry {
        StemRegistryEntry {
            stem_id: format!("stem_{chunk_id}"),
            chunk_id,
            is_star_center: is_star,
            enabled,
            provenance: StemProvenance {
                input_pcm_sha256: "a".repeat(64),
                target_pcm_sha256: "b".repeat(64),
                num_frames: 96_000,
            },
            controls_meta: BTreeMap::new(),
            user_metadata: BTreeMap::new(),
            extracted_physics: None,
        }
    }

    fn encode_fp32_stereo(samples: &[[f32; 2]]) -> Vec<u8> {
        let mut out = Vec::with_capacity(samples.len() * 8);
        for &[l, r] in samples {
            out.extend_from_slice(&l.to_le_bytes());
            out.extend_from_slice(&r.to_le_bytes());
        }
        out
    }

    fn mk_capsule(chunk_id: u16, flags: u16, samples: &[[f32; 2]]) -> Vec<u8> {
        let win = StmcTrajectoryWindow {
            control_id: 0,
            ctrl_kind: 0,
            active_opt: 0,
            u_phys: 0.5,
            window_weight: 1.0,
            emr_velocity: 0.0,
        };
        let fp32 = encode_fp32_stereo(samples);
        build_proj_stmc_capsule(
            chunk_id,
            flags,
            0.0,
            0.0,
            &[0_u8; 88],
            0,
            &[win],
            &[0_u8; 4_096],
            &fp32,
        )
        .expect("build stmc capsule")
    }

    #[test]
    fn test_collect_contrastive_stems_filters_star_sweeps_and_disabled() {
        let mut manifest = DnamProjManifest::default_reference();
        let samples = vec![[0.25_f32, -0.25_f32]; 96_000];
        let mut stmc = BTreeMap::new();
        stmc.insert(
            0,
            mk_capsule(
                0,
                STMC_FLAG_ENABLED | STMC_FLAG_STEREO | STMC_FLAG_STAR_CENTER,
                &samples,
            ),
        );
        stmc.insert(
            1,
            mk_capsule(1, STMC_FLAG_ENABLED | STMC_FLAG_STEREO, &samples),
        );
        stmc.insert(
            2,
            mk_capsule(
                2,
                STMC_FLAG_ENABLED | STMC_FLAG_STEREO | STMC_FLAG_MODE_A_SWEEP,
                &samples,
            ),
        );
        stmc.insert(3, mk_capsule(3, STMC_FLAG_STEREO, &samples));
        manifest.stems_registry = vec![
            mk_stem_entry(0, true, true),
            mk_stem_entry(1, false, true),
            mk_stem_entry(2, false, true),
            mk_stem_entry(3, false, false),
        ];

        assert!(collect_contrastive_offcenter_stems(&manifest, &stmc, 200).is_empty());

        let ctrl: ControlSchemaDef = serde_json::from_value(serde_json::json!({
            "id": "ctrl_a",
            "name": "ArbitraryControl",
            "type": "range",
            "declared_range": [0.0, 10.0],
            "safe_clamped_range": [0.0, 10.0],
            "default": 5.0
        }))
        .expect("control schema");
        manifest.base.controls_schema.push(ctrl);

        let collected = collect_contrastive_offcenter_stems(&manifest, &stmc, 128);
        assert_eq!(collected.len(), 1);
        assert_eq!(collected[0].wet_lr.len(), 128);

        let buffers = prepare_contrastive_stem_buffers(&collected, true, 128, 16);
        assert_eq!(buffers.len(), 1);
        assert_eq!(buffers[0].target_r, buffers[0].target_l);
    }

    #[test]
    fn test_extract_star_regime_offsets_validates_bounds() {
        let mut manifest = DnamProjManifest::default_reference();
        let mut star = mk_stem_entry(0, true, true);
        star.extracted_physics = Some(ExtractedPhysics {
            coreset_regime_offsets: [0, 300, 700, 1_100, 1_500],
            ..ExtractedPhysics::default()
        });
        manifest.stems_registry.push(star);

        assert_eq!(
            extract_star_regime_offsets(&manifest, 1_500),
            Some((700, 1_100))
        );
        assert_eq!(extract_star_regime_offsets(&manifest, 1_000), None);
    }
}
