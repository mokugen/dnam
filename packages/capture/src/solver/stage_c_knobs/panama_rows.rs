#![forbid(unsafe_code)]
//! Pass-4 `NW-PANAMA` `54-D` sample-row construction from unified Arena 0 `ControlBusAfarsV5Wire`
//! (sorted ascending `(stem_id, window_idx)`, delay-slot variance gating,
//! `ref[train.pipeline.dispatch-solve]`).

use std::collections::BTreeMap;

use dnam_engine::schema::DnamError;
use dnam_train::control::DELAY_VARIANCE_GATE_SAMPLES2;
use dnam_train::{PANAMA_TARGET_DIM, PanamaSampleRow, eval_static_control_bus_targets};
use dnam_vm::bin::{
    AFARS_MAX_TARGETS, AFARS_Z_HEAD_DIM, AfarsTargetId, AfarsTargetKind, DnamBinView, OpTQuadParam,
};

use super::sweep_windows::{build_mode_a_sweep_schedule, sample_synchronous_m_max_controls};
use super::{map_stage_err, parse_stem_control_values};
use crate::proj::capsules::verify_proj_stmc_capsule;
use crate::proj::schema::DnamProjManifest;
use crate::proj::{STMC_FLAG_MODE_A_SWEEP, STMC_FLAG_STEREO};
use crate::stimulus::batch::default_control_vector;

/// Packs static `AFARS` target deltas (`0..46`) and dense `SO(8)` `z_head[0..8]` (`46..54`) into
/// one `54-D` (`PANAMA_TARGET_DIM`) feature row, mapping any `OpTQuad::DelaySamp` target into
/// canonical slot `12` when inactive so delay-variance gating stays exact.
#[inline]
fn assemble_panama_54d_targets(
    view: &DnamBinView<'_>,
    st_targets: &[f32; AFARS_MAX_TARGETS],
    st_z_head: &[f32; AFARS_Z_HEAD_DIM],
) -> [f64; PANAMA_TARGET_DIM] {
    let mut out = [0.0_f64; PANAMA_TARGET_DIM];
    let n_targets = usize::from(view.arena0.control_bus.hdr.num_targets).min(AFARS_MAX_TARGETS);
    let head_offset = PANAMA_TARGET_DIM - AFARS_Z_HEAD_DIM;
    for slot in 0..n_targets.min(head_offset) {
        let v = f64::from(st_targets[slot]);
        if v.is_finite() {
            out[slot] = v;
        }
    }
    // Fold any overflow targets (`46..n_targets`) deterministically into `0..46` so no active
    // modulation axis is invisible to PANAMA active-corner ranking.
    for slot in head_offset..n_targets {
        let v = f64::from(st_targets[slot]);
        if v.is_finite() {
            out[slot % head_offset] += v;
        }
    }
    for (m, &z) in st_z_head.iter().enumerate() {
        let v = f64::from(z);
        if v.is_finite() {
            out[head_offset + m] = v;
        }
    }
    out
}

/// Assembles sorted Pass-4 `(stem_id, window_idx)` sample rows across all enabled stems
/// (stationary + synchronous `M_max` `MODE_A_SWEEP`) from the fitted static `ControlBusAfarsV5Wire`,
/// zeroing `OpTQuad::DelaySamp` slots whose sample population variance falls below `0.2` samples².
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
    let tier = view.retained_tier;
    let base_ctrls = default_control_vector(manifest);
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
                let (st_t, st_z) = eval_static_control_bus_targets(&view, tier, &updates)
                    .map_err(map_stage_err)?;
                let targets = assemble_panama_54d_targets(&view, &st_t, &st_z);
                rows.push(PanamaSampleRow {
                    stem_id: stem.stem_id.clone(),
                    window_idx,
                    control_values: ctrl_vec.into_iter().map(f64::from).collect(),
                    stage_targets: targets,
                });
            }
        } else {
            let updates: Vec<(usize, f32)> = base_meta.iter().copied().enumerate().collect();
            let (st_t, st_z) =
                eval_static_control_bus_targets(&view, tier, &updates).map_err(map_stage_err)?;
            let targets = assemble_panama_54d_targets(&view, &st_t, &st_z);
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
        let head_offset = PANAMA_TARGET_DIM - AFARS_Z_HEAD_DIM;
        let n_targets = usize::from(view.arena0.control_bus.hdr.num_targets).min(head_offset);
        for slot in 0..n_targets {
            let is_delay_samp = matches!(
                AfarsTargetId(view.arena0.control_bus.target_ids[slot].get()).decode(),
                Some(AfarsTargetKind::OpTQuad {
                    param: OpTQuadParam::DelaySamp,
                    ..
                })
            );
            if is_delay_samp {
                let mean = rows.iter().map(|r| r.stage_targets[slot]).sum::<f64>() / n_f;
                let var = rows
                    .iter()
                    .map(|r| (r.stage_targets[slot] - mean).powi(2))
                    .sum::<f64>()
                    / n_f;
                if var < DELAY_VARIANCE_GATE_SAMPLES2 {
                    for r in &mut rows {
                        r.stage_targets[slot] = 0.0;
                    }
                }
            }
        }
    }

    rows.sort_by(|a, b| {
        a.stem_id
            .cmp(&b.stem_id)
            .then_with(|| a.window_idx.cmp(&b.window_idx))
    });
    Ok(rows)
}
