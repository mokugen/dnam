#![forbid(unsafe_code)]
#![warn(missing_docs, missing_debug_implementations)]
//! Deterministic `< 1.5 ms` `PAFA` (`uatt_jnd`) audit-time probe prescription generator consuming
//! packed `7,104 B` `"GRAS"` pullback capsules (`dnam_capture::audit::dynamic_and_pafa::pafa`).

use dnam_engine::schema::{ControlKind, DnamError};
use dnam_train::{
    AfarsGrasCapsuleWire, PafaConfig, PafaControlDesc, PafaControlKind, PafaInput, PafaOutput,
    recommend_pafa_probes,
};
use dnam_vm::bin::DnamBinView;
use dnam_vm::control::ControlClampDescriptor;

use super::corners::switch_active_options;
use super::map_err;
use crate::proj::schema::DnamProjManifest;

/// Evaluates deterministic `< 1.5 ms` `PAFA` (`uatt_jnd`) probe recommendations directly over
/// packed `"GRAS"` pullback capsules, replacing any stale `[AFARS-PROBE]` entries in
/// `manifest.audit_report.prescriptions` (`ref[train.audit.report.prescription]`).
pub fn append_pafa_prescriptions(
    manifest: &mut DnamProjManifest,
    dnam_bin: &[u8],
    gras_capsules: &[&AfarsGrasCapsuleWire],
) -> Result<Option<PafaOutput>, DnamError> {
    if let Some(ar) = manifest.audit_report.as_mut() {
        ar.prescriptions.retain(|p| !p.starts_with("[AFARS-PROBE]"));
    }
    if gras_capsules.is_empty() || manifest.base.controls_schema.is_empty() {
        return Ok(None);
    }

    let view = DnamBinView::parse(dnam_bin).map_err(map_err)?;
    let pivot_meta = manifest
        .stems_registry
        .iter()
        .find(|s| s.enabled && s.is_reference_pivot)
        .map(|s| &s.controls_meta);

    let controls: Vec<PafaControlDesc> = manifest
        .base
        .controls_schema
        .iter()
        .enumerate()
        .map(|(wire_ctrl_idx, ctrl)| {
            let kind = match ctrl.kind {
                ControlKind::Range => {
                    let [lo, hi] = ctrl
                        .safe_clamped_range
                        .or(ctrl.declared_range)
                        .unwrap_or([0.0, 1.0]);
                    let safe_min = f64::from(lo);
                    let safe_max = f64::from(hi).max(safe_min);
                    let default_val = ctrl
                        .default
                        .as_f64()
                        .unwrap_or(safe_min)
                        .clamp(safe_min, safe_max);
                    let pivot_val = pivot_meta
                        .and_then(|m| m.get(&ctrl.id))
                        .and_then(serde_json::Value::as_f64)
                        .unwrap_or(default_val)
                        .clamp(safe_min, safe_max);
                    PafaControlKind::Range {
                        safe_min,
                        safe_max,
                        default_val,
                        pivot_val,
                    }
                }
                ControlKind::Switch => {
                    let declared_option_names = ctrl.declared_options.clone().unwrap_or_default();
                    let mut active_options: Vec<u8> = if let Some(ref act) = ctrl.active_options {
                        act.iter()
                            .filter_map(|name| {
                                declared_option_names
                                    .iter()
                                    .position(|d| d == name)
                                    .map(|idx| idx as u8)
                            })
                            .collect()
                    } else if let Some(w) = view.control_descriptors.get(wire_ctrl_idx) {
                        let d = ControlClampDescriptor::from_wire(w);
                        switch_active_options(&d).0
                    } else {
                        (0..declared_option_names.len().min(16) as u8).collect()
                    };
                    active_options.sort_unstable();
                    active_options.dedup();
                    let parse_opt = |val: &serde_json::Value| -> Option<u8> {
                        val.as_str()
                            .and_then(|s| {
                                declared_option_names
                                    .iter()
                                    .position(|d| d == s)
                                    .map(|idx| idx as u8)
                            })
                            .or_else(|| val.as_u64().map(|v| v as u8))
                    };
                    let fallback = active_options.first().copied().unwrap_or(0);
                    let default_option = parse_opt(&ctrl.default).unwrap_or(fallback);
                    let pivot_option = pivot_meta
                        .and_then(|m| m.get(&ctrl.id))
                        .and_then(parse_opt)
                        .filter(|o| active_options.contains(o))
                        .unwrap_or(default_option);
                    PafaControlKind::Switch {
                        active_options,
                        declared_option_names,
                        default_option,
                        pivot_option,
                    }
                }
            };
            PafaControlDesc {
                control_id: ctrl.id.clone(),
                wire_ctrl_idx,
                kind,
            }
        })
        .collect();

    let out = recommend_pafa_probes(&PafaInput {
        view: Some(&view),
        controls: &controls,
        gras_capsules,
        open_loop_poses: &[],
        config: PafaConfig::vault_prescriptions(),
    })
    .map_err(map_err)?;

    if !out.recommendations.is_empty() {
        let ar = manifest.audit_report.get_or_insert_with(Default::default);
        ar.prescriptions
            .extend(out.recommendations.iter().map(|r| r.prescription.clone()));
    }
    Ok(Some(out))
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;
    use crate::proj::schema::{AuditReport, StemProvenance, StemRegistryEntry};
    use crate::proj::vault::initialize_backbone_dnam_bin_if_needed;
    use dnam_engine::schema::{ControlSchemaDef, ControlUiHints};
    use dnam_kernels::SONA_V5_MAX_STRIPS;
    use dnam_train::{AfarsGrasBuildInput, GRAS_FLAG_ENABLED};
    use dnam_vm::bin::{
        AFARS_Z_HEAD_DIM, AfarsTargetId, AfarsTargetKind, ControlClampDescriptorWire,
        DnamBinBuildInput, StripLParam, StripSParam, encode_dnam_bin,
    };

    fn mk_range_wire(min: f32, max: f32, def: f32) -> ControlClampDescriptorWire {
        let mut d = ControlClampDescriptor::empty();
        d.ctrl_kind = 0;
        d.lobatto_degree = 3;
        d.default_val = def;
        d.safe_min_base = min;
        d.safe_max_base = max;
        d.to_wire()
    }

    #[test]
    fn test_append_pafa_prescriptions_replaces_stale_lines_and_uses_pivot_anchor() {
        let mut manifest = DnamProjManifest::default_reference();
        let mk_ctrl = |id: &str, def: f64| ControlSchemaDef {
            id: id.into(),
            name: id.into(),
            kind: ControlKind::Range,
            unit: None,
            lobatto_degree: Some(3),
            anchor_nodes_norm: None,
            declared_range: Some([0.0, 10.0]),
            safe_clamped_range: Some([0.0, 10.0]),
            default: serde_json::json!(def),
            conditional_bounds: Vec::new(),
            represented_switch_options: None,
            declared_options: None,
            active_options: None,
            clamp_warning: None,
            calibration: None,
            ui_hints: ControlUiHints::default(),
            user_metadata: BTreeMap::new(),
        };
        manifest.base.controls_schema = vec![mk_ctrl("drive", 0.0), mk_ctrl("tone", 0.0)];
        let mut controls_meta = BTreeMap::new();
        controls_meta.insert("drive".into(), serde_json::json!(5.0));
        controls_meta.insert("tone".into(), serde_json::json!(5.0));
        manifest.stems_registry = vec![StemRegistryEntry {
            stem_id: "s0".into(),
            chunk_id: 1,
            enabled: true,
            is_reference_pivot: true,
            controls_meta,
            provenance: StemProvenance {
                input_pcm_sha256: "a".repeat(64),
                target_pcm_sha256: "b".repeat(64),
                num_frames: 48_000,
            },
            user_metadata: BTreeMap::new(),
            extracted_physics: None,
        }];
        manifest.audit_report = Some(AuditReport {
            prescriptions: vec![
                "[CLAMP-RANGE] 'x'".into(),
                "[AFARS-PROBE] Probe (stale=1.0000) (uatt_jnd=0.5000)".into(),
            ],
            ..Default::default()
        });

        let base_bin = initialize_backbone_dnam_bin_if_needed(None).unwrap();
        let v0 = DnamBinView::parse(&base_bin).unwrap();
        let ctrls = [mk_range_wire(0.0, 10.0, 0.0), mk_range_wire(0.0, 10.0, 0.0)];
        let dbin = encode_dnam_bin(&DnamBinBuildInput {
            reference_sample_rate_hz: v0.header.reference_sample_rate_hz.get(),
            header_flags: v0.header.flags.get(),
            ext_ring_pow2_frames: v0.runtime_meta.ext_ring_pow2_frames,
            ext_ring_lines: v0.runtime_meta.ext_ring_lines,
            ext_ring_format: v0.runtime_meta.ext_ring_format,
            declared_max_delay_48k: v0.runtime_meta.declared_max_delay_48k.get(),
            dc_blocker_pole_5hz: v0.runtime_meta.dc_blocker_pole_5hz.get(),
            tail_time_ms: v0.runtime_meta.tail_time_ms.get(),
            switch_xfade_samples: v0.runtime_meta.switch_xfade_samples.get(),
            content_hash_prefix: v0.runtime_meta.content_hash_prefix,
            controls: &ctrls,
            tsyn: &[],
            arena0: v0.arena0,
            arena1: v0.arena1,
            arena2: v0.arena2,
            arena3: v0.arena3,
        })
        .unwrap();

        let tids = [
            AfarsTargetId::encode(AfarsTargetKind::StripS {
                strip: 0,
                cell: 0,
                lane: 0,
                param: StripSParam::Log2Drive,
            })
            .unwrap(),
            AfarsTargetId::encode(AfarsTargetKind::StripL {
                strip: 0,
                stage: 0,
                lane: 0,
                param: StripLParam::Log2Fc,
            })
            .unwrap(),
        ];
        let b_row = [2.0_f32, 2.0];
        let mut caps = Vec::new();
        for (idx, &(u0, u1)) in [
            (0.0_f32, 0.0_f32),
            (-1.0, 0.0),
            (1.0, 0.0),
            (0.0, -1.0),
            (0.0, 1.0),
        ]
        .iter()
        .enumerate()
        {
            let mut u = [0.0_f32; 16];
            u[0] = u0;
            u[1] = u1;
            caps.push(
                AfarsGrasCapsuleWire::from_components(&AfarsGrasBuildInput {
                    stem_index: idx as u16,
                    flags: GRAS_FLAG_ENABLED,
                    num_controls: 2,
                    active_tier: 0,
                    switch_opts: [0; 16],
                    u_norm: u,
                    stem_weight: 1.0,
                    uatt_loss: 0.01,
                    board_digest: [0; 32],
                    target_ids: &tids,
                    theta_hat_delta: &[f64::from(u0), f64::from(u1)],
                    z_head_hat_per_strip: [[0.0; AFARS_Z_HEAD_DIM]; SONA_V5_MAX_STRIPS],
                    z_head_prec: [[0.0; AFARS_Z_HEAD_DIM]; SONA_V5_MAX_STRIPS],
                    hess_diag: &[16.0, 16.0],
                    pullback_b_rows: &[&b_row],
                })
                .unwrap(),
            );
        }
        let cap_refs: Vec<&AfarsGrasCapsuleWire> = caps.iter().map(Box::as_ref).collect();

        let out = append_pafa_prescriptions(&mut manifest, &dbin, &cap_refs)
            .unwrap()
            .unwrap();
        assert!(!out.recommendations.is_empty());
        let _ = append_pafa_prescriptions(&mut manifest, &dbin, &cap_refs).unwrap();
        let presc = &manifest.audit_report.as_ref().unwrap().prescriptions;
        assert!(presc.iter().any(|l| l == "[CLAMP-RANGE] 'x'"));
        assert!(!presc.iter().any(|l| l.contains("stale=1.0000")));
        assert_eq!(
            presc
                .iter()
                .filter(|l| l.starts_with("[AFARS-PROBE]"))
                .count(),
            out.recommendations.len()
        );
    }
}
