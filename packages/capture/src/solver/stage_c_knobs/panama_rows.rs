#![forbid(unsafe_code)]
//! Pass-4 `NW-PANAMA` `54-D` sample-row construction from unified Arena 0 `ControlBusV5Wire`
//! (`81`-row `GRA(u)`, sorted ascending `(stem_id, window_idx)`, slot-`12` variance gating,
//! `ref[train.pipeline.dispatch-solve]`).

use std::collections::BTreeMap;

use dnam_engine::schema::DnamError;
use dnam_train::control::DELAY_VARIANCE_GATE_SAMPLES2;
use dnam_train::{PANAMA_TARGET_DIM, PanamaSampleRow, eval_static_control_bus_targets};
use dnam_vm::bin::DnamBinView;
use dnam_vm::control::gra::{GRA_OFF_G_STRIP, GRA_OFF_OP_T_Q, GRA_OFF_Z_HEAD, GRA_OFF_Z_STAGE};
use dnam_vm::control::{ControlBus, STAGE_TARGET_SLOTS};
use dnam_vm::math::DefaultMathBackend;

use super::sweep_windows::{build_mode_a_sweep_schedule, sample_synchronous_m_max_controls};
use super::{map_stage_err, parse_stem_control_values, star_center_control_values};
use crate::proj::capsules::verify_proj_stmc_capsule;
use crate::proj::schema::DnamProjManifest;
use crate::proj::{STMC_FLAG_MODE_A_SWEEP, STMC_FLAG_STEREO};

/// Builds a `54-D` (`PANAMA_TARGET_DIM`) feature row from `32` static `stage_targets` slots,
/// `6` `g_strip` modulation gains (`bus.gra_cache.static_flat[GRA_OFF_G_STRIP..+6]`), and `16`
/// `op_t_q` / `z_stage` + `z_head` dimensions (`38..54`).
#[inline]
fn assemble_panama_54d_targets(
    bus: &ControlBus<'_, DefaultMathBackend>,
    st32: [f32; STAGE_TARGET_SLOTS],
) -> [f64; PANAMA_TARGET_DIM] {
    let mut out = [0.0_f64; PANAMA_TARGET_DIM];
    for (dst, &src) in out[..STAGE_TARGET_SLOTS].iter_mut().zip(st32.iter()) {
        let v = f64::from(src);
        if v.is_finite() {
            *dst = v;
        }
    }
    if bus.gra_cache.valid && bus.gra.active {
        for (dst, &src) in out[STAGE_TARGET_SLOTS..38]
            .iter_mut()
            .zip(&bus.gra_cache.static_flat[GRA_OFF_G_STRIP..GRA_OFF_G_STRIP + 6])
        {
            let v = f64::from(src);
            if v.is_finite() {
                *dst = v;
            }
        }
        let mut op_t_nonzero = false;
        for (dst, &src) in out[38..PANAMA_TARGET_DIM]
            .iter_mut()
            .zip(&bus.gra_cache.static_flat[GRA_OFF_OP_T_Q..GRA_OFF_OP_T_Q + 16])
        {
            let v = f64::from(src);
            if v.is_finite() && v != 0.0 {
                *dst = v;
                op_t_nonzero = true;
            }
        }
        if !op_t_nonzero {
            for (idx, dst) in out[38..46].iter_mut().enumerate() {
                let v = f64::from(bus.gra_cache.static_flat[GRA_OFF_Z_STAGE + idx]);
                if v.is_finite() {
                    *dst = v;
                }
            }
            for (idx, dst) in out[46..54].iter_mut().enumerate() {
                let v = f64::from(bus.gra_cache.static_flat[GRA_OFF_Z_HEAD + idx]);
                if v.is_finite() {
                    *dst = v;
                }
            }
        }
    } else {
        let zs = bus.current_z_stage_16();
        for (idx, dst) in out[38..54].iter_mut().enumerate() {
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
        if var12 < DELAY_VARIANCE_GATE_SAMPLES2 {
            for r in &mut rows {
                r.stage_targets[12] = 0.0;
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
