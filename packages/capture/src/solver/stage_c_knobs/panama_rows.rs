#![forbid(unsafe_code)]
//! Pass-4 `PANAMA` sample-row construction (`M_max` synchronous `MODE_A_SWEEP` + stationary
//! stems, sorted ascending `(stem_id, window_idx)`, slot-`12` variance gating) and continuous
//! `3 kHz` `eval_control_trajectory_3khz_vm` verification (`ref[train.pipeline.dispatch-solve]`).

use std::collections::BTreeMap;

use dnam_engine::schema::DnamError;
use dnam_train::{
    CP1_DELAY_VARIANCE_GATE_SAMPLES2, PANAMA_TARGET_DIM, PanamaSampleRow,
    eval_static_control_bus_targets,
};
use dnam_vm::bin::DnamBinView;
use dnam_vm::control::{ControlBus, STAGE_TARGET_SLOTS};
use dnam_vm::math::DefaultMathBackend;

use super::sweep_windows::{build_mode_a_sweep_schedule, sample_synchronous_m_max_controls};
use super::{map_stage_err, parse_stem_control_values, star_center_control_values};
use crate::proj::capsules::verify_proj_stmc_capsule;
use crate::proj::schema::DnamProjManifest;
use crate::proj::{STMC_FLAG_MODE_A_SWEEP, STMC_FLAG_STEREO};

/// Builds a `54-D` (`PANAMA_TARGET_DIM`) feature row from `32` static `stage_targets` slots,
/// `6` `g_edge` crossover gains (`bus.gra_cache.static_flat[45..51]`), and `16` `op_t_q` / `stage_latent`
/// dimensions (`38..54`) with clean finite zero-variance fallback.
#[inline]
fn assemble_panama_54d_targets(
    bus: &ControlBus<'_, DefaultMathBackend>,
    st32: [f64; STAGE_TARGET_SLOTS],
) -> [f64; PANAMA_TARGET_DIM] {
    let mut out = [0.0_f64; PANAMA_TARGET_DIM];
    out[..STAGE_TARGET_SLOTS].copy_from_slice(&st32);
    if bus.gra_cache.valid && (bus.gra_base.active || bus.gra_ultra.active) {
        for (dst, &src) in out[STAGE_TARGET_SLOTS..38]
            .iter_mut()
            .zip(&bus.gra_cache.static_flat[45..51])
        {
            let v = f64::from(src);
            if v.is_finite() {
                *dst = v;
            }
        }
        let mut op_t_nonzero = false;
        for (dst, &src) in out[38..PANAMA_TARGET_DIM]
            .iter_mut()
            .zip(&bus.gra_cache.static_flat[51..67])
        {
            let v = f64::from(src);
            if v.is_finite() && v != 0.0 {
                *dst = v;
                op_t_nonzero = true;
            }
        }
        if !op_t_nonzero {
            for (idx, dst) in out[38..46].iter_mut().enumerate() {
                let v = f64::from(bus.gra_cache.static_flat[33 + idx]);
                if v.is_finite() {
                    *dst = v;
                }
            }
            for (idx, dst) in out[46..50].iter_mut().enumerate() {
                let v = f64::from(bus.gra_cache.static_flat[41 + idx]);
                if v.is_finite() {
                    *dst = v;
                }
            }
        }
    } else {
        let zs = bus.z_stage();
        for (idx, dst) in out[38..46].iter_mut().enumerate() {
            let v = f64::from(zs[idx]);
            if v.is_finite() {
                *dst = v;
            }
        }
    }
    out
}

/// Assembles sorted Pass-4 `(stem_id, window_idx)` sample rows across all enabled stems
/// (stationary + synchronous `M_max` `MODE_A_SWEEP`) from the fitted static `ControlBus`, zeroing
/// slot `12` (`tank_delay_mod`) when its sample population variance falls below `0.2` samples².
pub(super) fn build_panama_sample_rows_from_fitted_bus(
    manifest: &DnamProjManifest,
    dnam_bin: &[u8],
    stmc_by_id: &BTreeMap<u32, Vec<u8>>,
    active_frames_hint: usize,
) -> Result<Vec<PanamaSampleRow>, DnamError> {
    let view = DnamBinView::parse(dnam_bin).map_err(map_stage_err)?;
    if view.header.num_controls.get() == 0 || manifest.base.controls_schema.is_empty() {
        return Ok(Vec::new());
    }
    let mut bus =
        ControlBus::<DefaultMathBackend>::from_dnam_bin_owned(&view, view.retained_tier, 48_000.0)
            .map_err(map_stage_err)?;
    let base_ctrls = star_center_control_values(manifest);
    let mut rows = Vec::new();

    for stem in manifest.stems_registry.iter().filter(|s| s.enabled) {
        let base_meta = parse_stem_control_values(manifest, &stem.controls_meta, &base_ctrls);
        let stmc_opt = stmc_by_id
            .get(&stem.chunk_id)
            .and_then(|raw| verify_proj_stmc_capsule(raw).ok());

        let is_mode_a = stmc_opt
            .as_ref()
            .is_some_and(|sv| (sv.flags & STMC_FLAG_MODE_A_SWEEP) != 0);

        if let Some(ref sv) = stmc_opt
            && is_mode_a
        {
            let ch = if (sv.flags & STMC_FLAG_STEREO) != 0 {
                2
            } else {
                1
            };
            let wet_frames = (sv.wet_coreset_fp32.len() / (4 * ch)).max(1);
            let n_active = if active_frames_hint == 0 {
                wet_frames
            } else {
                active_frames_hint.min(wet_frames).max(1)
            };
            let sched = build_mode_a_sweep_schedule(&sv.windows, &base_meta);
            for (window_idx, ctrl_vec) in sample_synchronous_m_max_controls(&sched, n_active) {
                let updates: Vec<(usize, f32)> = ctrl_vec.iter().copied().enumerate().collect();
                let (st32, _) =
                    eval_static_control_bus_targets(&mut bus, &updates).map_err(map_stage_err)?;
                let targets = assemble_panama_54d_targets(&bus, st32);
                rows.push(PanamaSampleRow {
                    stem_id: stem.stem_id.clone(),
                    window_idx,
                    control_values: ctrl_vec.into_iter().map(f64::from).collect(),
                    stage_targets: targets,
                });
            }
        } else {
            let updates: Vec<(usize, f32)> = base_meta.iter().copied().enumerate().collect();
            let (st32, _) =
                eval_static_control_bus_targets(&mut bus, &updates).map_err(map_stage_err)?;
            let targets = assemble_panama_54d_targets(&bus, st32);
            rows.push(PanamaSampleRow {
                stem_id: stem.stem_id.clone(),
                window_idx: 0,
                control_values: base_meta.into_iter().map(f64::from).collect(),
                stage_targets: targets,
            });
        }
    }

    if !rows.is_empty() {
        let n_f = rows.len() as f64;
        let mean12 = rows.iter().map(|r| r.stage_targets[12]).sum::<f64>() / n_f;
        let var12 = rows
            .iter()
            .map(|r| (r.stage_targets[12] - mean12).powi(2))
            .sum::<f64>()
            / n_f;
        if var12 < CP1_DELAY_VARIANCE_GATE_SAMPLES2 {
            for r in &mut rows {
                r.stage_targets[12] = 0.0;
            }
        }
    }

    rows.sort_by(|a, b| {
        a.stem_id
            .cmp(&b.stem_id)
            .then(a.window_idx.cmp(&b.window_idx))
    });
    Ok(rows)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::proj::capsules::build_proj_stmc_capsule;
    use crate::proj::schema::StemProvenance;
    use crate::proj::vault::initialize_backbone_dnam_bin_if_needed;
    use crate::proj::{STMC_FLAG_ENABLED, STMC_FLAG_MODE_A_SWEEP, STMC_FLAG_STAR_CENTER};
    use dnam_train::audit_phase1_controls;
    use dnam_train::control::{ControlKindSpec, ControlSpec, StageStabilityConstraint};
    use dnam_vm::bin::{DnamBinBuildInput, encode_dnam_bin};
    use dnam_vm::control::Cp1ContributorSlot;

    #[test]
    fn test_panama_rows_m_max_sorting_slot12_variance_gate_and_3khz_sweep() {
        let mut manifest = DnamProjManifest::default_reference();
        manifest.base.controls_schema = vec![
            serde_json::from_value(serde_json::json!({
                "id": "drive", "name": "Drive", "type": "range",
                "declared_range": [-1.0, 1.0], "safe_clamped_range": [-1.0, 1.0], "default": 0.0
            }))
            .unwrap(),
        ];

        let base_bin = initialize_backbone_dnam_bin_if_needed(None).unwrap();
        let bv = DnamBinView::parse(&base_bin).unwrap();
        let a0 = *bv.arena0;
        let p1 = audit_phase1_controls(
            &[ControlSpec {
                kind: ControlKindSpec::Range {
                    declared_min: -1.0,
                    declared_max: 1.0,
                    default_val: 0.0,
                    obs_min: -1.0,
                    obs_max: 1.0,
                    unique_values: 3,
                    lobatto_anchors: [-1.0, 0.0, 1.0],
                },
            }],
            &StageStabilityConstraint::default(),
        )
        .unwrap();
        let mut slot = Cp1ContributorSlot::zero();
        slot.control_idx = 0;
        slot.lanes = 1;
        slot.aux = 0xFF;
        slot.main_base[0][0] = 1.0;
        let mut cp1_ov = dnam_engine::container::encode_cp1_shared_stream(&[slot]).unwrap();
        let mut gra = dnam_vm::control::gra::GraBaseWeights::zeros(
            dnam_vm::control::gra::GraTierProfile::Lite,
        );
        gra.active = true;
        gra.xi_dim = 1;
        gra.has_rat_direct = true;
        gra.w_in[0][0] = 1.0;
        gra.w_num[1][0] = 1.0;
        gra.w_rat_direct[0][1] = 0.5;
        gra.enforce_anchor_invariant();
        let mut gra_buf = [0_u8; 4_096];
        let gra_len = dnam_vm::control::bus::load::wire_gra::encode_overflow_gra_stream_into(
            Some(&gra),
            None,
            &mut gra_buf,
        )
        .unwrap();
        cp1_ov.extend_from_slice(&gra_buf[..gra_len]);
        let dbin = encode_dnam_bin(&DnamBinBuildInput {
            reference_sample_rate_hz: bv.header.reference_sample_rate_hz.get(),
            header_flags: bv.header.flags.get(),
            ext_ring_pow2_frames: bv.runtime_meta.ext_ring_pow2_frames,
            ext_ring_lines: bv.runtime_meta.ext_ring_lines,
            ext_ring_format: bv.runtime_meta.ext_ring_format,
            declared_max_delay_48k: bv.runtime_meta.declared_max_delay_48k.get(),
            dc_blocker_pole_5hz: bv.runtime_meta.dc_blocker_pole_5hz.get(),
            tail_time_ms: bv.runtime_meta.tail_time_ms.get(),
            ro_pole_48k: bv.runtime_meta.ro_pole_48k.get(),
            switch_xfade_samples: bv.runtime_meta.switch_xfade_samples.get(),
            content_hash_prefix: bv.runtime_meta.content_hash_prefix,
            controls: &p1.wire_descriptors,
            cp1_overflow: &cp1_ov,
            tsyn: &[],
            cext: None,
            arena0: &a0,
            arena1: bv.arena1,
            arena2: bv.arena2,
            arena3: bv.arena3,
        })
        .unwrap();

        let cap_n = crate::CORESET_FP32_FRAMES_PER_STEM;
        let stmc_bytes = vec![0u8; cap_n * 4];
        let win = |u: f32| crate::proj::capsules::StmcTrajectoryWindow {
            control_id: 0,
            ctrl_kind: 0,
            active_opt: 0xFF,
            u_phys: u,
            window_weight: 1.0,
            emr_velocity: 0.1,
        };
        let mut stmc_by_id = BTreeMap::new();
        stmc_by_id.insert(
            0,
            build_proj_stmc_capsule(
                0,
                STMC_FLAG_ENABLED | STMC_FLAG_STAR_CENTER,
                1.0,
                0.0,
                &[0u8; 88],
                0,
                &[win(0.0)],
                &[0u8; 4_096],
                &stmc_bytes,
            )
            .unwrap(),
        );
        stmc_by_id.insert(
            1,
            build_proj_stmc_capsule(
                1,
                STMC_FLAG_ENABLED | STMC_FLAG_MODE_A_SWEEP,
                1.0,
                0.0,
                &[0u8; 88],
                0,
                &[win(-1.0), win(0.0), win(1.0)],
                &[0u8; 4_096],
                &stmc_bytes,
            )
            .unwrap(),
        );
        let prov = StemProvenance {
            input_pcm_sha256: "0".repeat(64),
            target_pcm_sha256: "1".repeat(64),
            num_frames: cap_n as u64,
        };
        manifest.stems_registry = vec![
            crate::proj::schema::StemRegistryEntry {
                stem_id: "b_star".into(),
                chunk_id: 0,
                enabled: true,
                is_star_center: true,
                controls_meta: BTreeMap::from([("drive".into(), serde_json::json!(0.0))]),
                provenance: prov.clone(),
                user_metadata: BTreeMap::new(),
                extracted_physics: None,
            },
            crate::proj::schema::StemRegistryEntry {
                stem_id: "a_sweep".into(),
                chunk_id: 1,
                enabled: true,
                is_star_center: false,
                controls_meta: BTreeMap::from([("drive".into(), serde_json::json!(0.0))]),
                provenance: prov,
                user_metadata: BTreeMap::new(),
                extracted_physics: None,
            },
        ];

        let rows =
            build_panama_sample_rows_from_fitted_bus(&manifest, &dbin, &stmc_by_id, 97).unwrap();
        assert_eq!(rows.len(), 4);
        assert_eq!(rows[0].stem_id, "a_sweep");
        assert_eq!(rows[0].window_idx, 0);
        assert_eq!(rows[1].window_idx, 1);
        assert_eq!(rows[2].window_idx, 2);
        assert_eq!(rows[3].stem_id, "b_star");
        assert!((rows[0].stage_targets[0] - (-0.5)).abs() < 1.0e-5);
        assert!(rows.iter().all(|r| r.stage_targets[12] == 0.0));
    }
}
