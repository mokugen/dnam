#![forbid(unsafe_code)]
//! `StarCenter` anchor preservation for Stage C point collection
//! (`solver::stage_c_knobs::collect::anchor`).

use dnam_train::control::{ControlKindSpec, ControlSpec, Cp1ControlSample};
use dnam_vm::control::STAGE_TARGET_SLOTS;

use crate::proj::schema::DnamProjManifest;

/// Inserts an exact zero-residual `StarCenter` sample at index `0` when an enabled `StarCenter`
/// stem exists and no solved pending point coincides with `base_ctrls`, preventing single
/// off-center captures from subtracting themselves as the `CP1` origin.
pub(in crate::solver::stage_c_knobs) fn ensure_star_center_anchor_gra(
    manifest: &DnamProjManifest,
    base_ctrls: &[f32],
    specs: &[ControlSpec],
    samples: &mut Vec<dnam_train::control::gra::GraControlSample>,
) {
    let mut cp1_view: Vec<Cp1ControlSample> = samples
        .iter()
        .map(|s| Cp1ControlSample {
            phys_controls: s.phys_controls.clone(),
            switch_options: s.switch_options.clone(),
            stage_targets_base: s.stage_targets_base,
            stage_targets_ultra_delta: s.stage_targets_ultra_delta,
        })
        .collect();
    let before = cp1_view.len();
    ensure_star_center_anchor(manifest, base_ctrls, specs, &mut cp1_view);
    if cp1_view.len() > before {
        samples.insert(
            0,
            dnam_train::control::gra::GraControlSample::from_cp1(&cp1_view[0]),
        );
    }
}

pub(in crate::solver::stage_c_knobs) fn ensure_star_center_anchor(
    manifest: &DnamProjManifest,
    base_ctrls: &[f32],
    specs: &[ControlSpec],
    samples: &mut Vec<Cp1ControlSample>,
) {
    let has_star = manifest
        .stems_registry
        .iter()
        .any(|s| s.enabled && s.is_star_center);
    if !has_star {
        return;
    }
    let already_present = samples.iter().any(|samp| {
        samp.phys_controls.len() == base_ctrls.len()
            && samp
                .phys_controls
                .iter()
                .zip(base_ctrls)
                .all(|(&a, &b)| (a - b).abs() <= 1.0e-3)
    });
    if already_present {
        return;
    }
    let switch_options = specs
        .iter()
        .map(|sp| match sp.kind {
            ControlKindSpec::Switch { default_opt, .. } => default_opt,
            ControlKindSpec::Range { .. } => 0,
        })
        .collect();
    samples.insert(
        0,
        Cp1ControlSample {
            phys_controls: base_ctrls.to_vec(),
            switch_options,
            stage_targets_base: [0.0; STAGE_TARGET_SLOTS],
            stage_targets_ultra_delta: None,
        },
    );
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;

    #[test]
    fn test_ensure_star_center_anchor_inserts_zero_origin_once() {
        let mut manifest = DnamProjManifest::default_reference();
        manifest
            .stems_registry
            .push(crate::proj::schema::StemRegistryEntry {
                stem_id: String::from("star"),
                chunk_id: 0,
                enabled: true,
                is_star_center: true,
                controls_meta: BTreeMap::new(),
                provenance: crate::proj::schema::StemProvenance {
                    input_pcm_sha256: "0".repeat(64),
                    target_pcm_sha256: "1".repeat(64),
                    num_frames: 64,
                },
                user_metadata: BTreeMap::new(),
                extracted_physics: None,
            });
        let specs = vec![
            ControlSpec {
                kind: ControlKindSpec::Range {
                    declared_min: 0.0,
                    declared_max: 10.0,
                    default_val: 5.0,
                    obs_min: 5.0,
                    obs_max: 8.0,
                    unique_values: 2,
                    lobatto_anchors: [5.0, 5.0, 8.0],
                },
            },
            ControlSpec {
                kind: ControlKindSpec::Switch {
                    num_options: 2,
                    default_opt: 1,
                    declared_mask: 0b11,
                    observed_mask: 0b11,
                },
            },
        ];
        let mut samples = vec![Cp1ControlSample {
            phys_controls: vec![8.0, 0.0],
            switch_options: vec![0, 0],
            stage_targets_base: [1.0; STAGE_TARGET_SLOTS],
            stage_targets_ultra_delta: None,
        }];
        ensure_star_center_anchor(&manifest, &[5.0, 1.0], &specs, &mut samples);
        assert_eq!(samples.len(), 2);
        assert_eq!(samples[0].phys_controls, vec![5.0, 1.0]);
        assert_eq!(samples[0].switch_options, vec![0, 1]);
        assert_eq!(samples[0].stage_targets_base, [0.0; STAGE_TARGET_SLOTS]);

        ensure_star_center_anchor(&manifest, &[5.0, 1.0], &specs, &mut samples);
        assert_eq!(samples.len(), 2);
    }
}
