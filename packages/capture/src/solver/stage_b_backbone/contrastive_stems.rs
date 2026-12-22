#![forbid(unsafe_code)]
#![warn(missing_docs, missing_debug_implementations)]
//! Data-driven off-center `STMC` stem extraction for Stage B Anchor Co-Training (`REQ-1.6`, `REQ-1.9`).

mod multi_rhs_select;

use std::collections::BTreeMap;

use dnam_train::{
    AfarsControlMeta, AfarsControlStem, SeriesBoardConstraints, probe_series_board_constraints,
};

pub(crate) use multi_rhs_select::{MultiRhsSelectionInput, select_diverse_multi_rhs_stems};

use crate::proj::capsules::verify_proj_stmc_capsule;
use crate::proj::schema::DnamProjManifest;
use crate::proj::{STMC_FLAG_MODE_A_SWEEP, STMC_FLAG_STEREO};
use crate::solver::decode_coreset_lr;

const MIN_CONTRASTIVE_STEM_FRAMES: usize = 64;
const MIN_REGIME2_FRAMES: usize = 256;

/// Stationary off-center candidate stem wet coreset audio passed into Stage B Anchor Co-Training.
#[derive(Debug, Clone)]
pub struct ContrastiveStemAudio {
    /// Deterministic stem identifier from `stems_registry`.
    pub stem_id: String,
    /// Physical control coordinates parsed from `controls_meta`.
    pub phys_controls: Vec<f64>,
    /// Stereo (`[L, R]`) target waveform decoded from an enabled non-`ReferencePivot` `STMC` capsule.
    pub wet_lr: Vec<[f32; 2]>,
}

/// Owned `f64` target buffers for one valid off-center stem ready for `AfarsControlStem`.
pub(super) struct ContrastiveStemF64 {
    pub(super) phys_controls: Vec<f64>,
    pub(super) len: usize,
    pub(super) target_l: Vec<f64>,
    pub(super) target_r: Vec<f64>,
}

/// Extracts enabled, verified, stationary (`!STMC_FLAG_MODE_A_SWEEP`) non-`ReferencePivot` stems from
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
    let base_ctrls = crate::solver::stage_c_knobs::default_origin_control_values(manifest);
    let mut out = Vec::new();
    for stem in manifest
        .stems_registry
        .iter()
        .filter(|s| s.enabled && !s.is_reference_pivot)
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

/// Extracts valid `ReferencePivot` Regime-2 frame offsets `(r2, r3)` from `extracted_physics` when
/// available and bounded by `active_frames`.
#[must_use]
pub(crate) fn extract_star_regime_offsets(
    manifest: &DnamProjManifest,
    active_frames: usize,
) -> Option<(usize, usize)> {
    let star = manifest
        .stems_registry
        .iter()
        .find(|s| s.enabled && s.is_reference_pivot)?;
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

/// Probes `ReferencePivot` and all enabled off-center stems (both stationary and `MODE_A_SWEEP`) in
/// `< 3 ms` to infer Stage-B series `G_di` lock and dormant `D_c` constraints (`REQ-1.6`).
#[must_use]
pub(crate) fn collect_series_board_constraints(
    manifest: &DnamProjManifest,
    stmc_by_id: &BTreeMap<u32, Vec<u8>>,
    dry_lr: &[[f32; 2]],
    star_wet_lr: &[[f32; 2]],
    active_frames: usize,
) -> SeriesBoardConstraints {
    if manifest.base.controls_schema.is_empty() {
        return SeriesBoardConstraints::default();
    }
    let Ok(descs) = manifest.base.compile_clamp_descriptors() else {
        return SeriesBoardConstraints::default();
    };
    let wire_descs: Vec<_> = descs.iter().map(|d| d.to_wire()).collect();
    let meta = AfarsControlMeta::from_descriptors(&wire_descs);
    let mono_out = manifest.base.io_config.output_mode == "mono";
    let dual_in = manifest.base.io_config.inputs >= 2;
    let keep_in_r = dual_in || !mono_out;
    let sr_hz = f64::from(manifest.base.sample_rate_train_hz.max(8_000));

    let max_probe = 65_536_usize;
    let avail = dry_lr.len();
    let cap_n = if active_frames > 0 {
        active_frames.min(avail)
    } else {
        avail
    };
    let star_n = cap_n.min(star_wet_lr.len()).min(max_probe);
    if star_n < 256 {
        return SeriesBoardConstraints::default();
    }

    let mut owned: Vec<(bool, bool, Vec<f64>, Vec<f64>)> = Vec::new();
    let mut max_len = star_n;
    let star_l: Vec<f64> = star_wet_lr[..star_n]
        .iter()
        .map(|lr| f64::from(lr[0]))
        .collect();
    let star_r: Vec<f64> = star_wet_lr[..star_n]
        .iter()
        .map(|lr| f64::from(if mono_out { lr[0] } else { lr[1] }))
        .collect();
    owned.push((true, false, star_l, star_r));

    for stem in manifest
        .stems_registry
        .iter()
        .filter(|s| s.enabled && !s.is_reference_pivot)
    {
        let Some(stmc_raw) = stmc_by_id.get(&stem.chunk_id) else {
            continue;
        };
        let Ok(view) = verify_proj_stmc_capsule(stmc_raw) else {
            continue;
        };
        let ch = if (view.flags & STMC_FLAG_STEREO) != 0 {
            2
        } else {
            1
        };
        let is_sweep = (view.flags & STMC_FLAG_MODE_A_SWEEP) != 0;
        let wet_lr = decode_coreset_lr(view.wet_coreset_fp32, ch);
        let n_s = wet_lr
            .len()
            .min(cap_n)
            .min(if is_sweep { cap_n } else { max_probe });
        if n_s < 256 {
            continue;
        }
        max_len = max_len.max(n_s);
        let tl: Vec<f64> = wet_lr[..n_s].iter().map(|lr| f64::from(lr[0])).collect();
        let tr: Vec<f64> = wet_lr[..n_s]
            .iter()
            .map(|lr| f64::from(if mono_out { lr[0] } else { lr[1] }))
            .collect();
        owned.push((false, is_sweep, tl, tr));
    }

    let dry_len = max_len.min(avail);
    let in_l: Vec<f64> = dry_lr[..dry_len]
        .iter()
        .map(|lr| f64::from(lr[0]))
        .collect();
    let in_r: Vec<f64> = dry_lr[..dry_len]
        .iter()
        .map(|lr| f64::from(if keep_in_r { lr[1] } else { lr[0] }))
        .collect();

    let stems: Vec<AfarsControlStem<'_>> = owned
        .iter()
        .enumerate()
        .map(|(idx, (is_star, is_sweep, tl, tr))| {
            let n = tl.len().min(dry_len);
            AfarsControlStem {
                stem_index: idx as u16,
                is_reference_pivot: *is_star,
                is_sweep: *is_sweep,
                enabled: true,
                stem_weight: 1.0,
                switch_opts: [0; 16],
                u_norm: [0.0; 16],
                dry_l: &in_l[..n],
                dry_r: &in_r[..n],
                target_l: &tl[..n],
                target_r: &tr[..n],
                sweep_windows: &[],
                freeze_hold_window: None,
            }
        })
        .collect();
    probe_series_board_constraints(&stems, &meta, sr_hz, !mono_out, 0)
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
            phys_controls: stem.phys_controls.clone(),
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
    use crate::proj::{STMC_FLAG_ENABLED, STMC_FLAG_REFERENCE_PIVOT};
    use dnam_engine::schema::ControlSchemaDef;

    fn mk_stem_entry(chunk_id: u32, is_star: bool, enabled: bool) -> StemRegistryEntry {
        StemRegistryEntry {
            stem_id: format!("stem_{chunk_id}"),
            chunk_id,
            is_reference_pivot: is_star,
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
                STMC_FLAG_ENABLED | STMC_FLAG_STEREO | STMC_FLAG_REFERENCE_PIVOT,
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
