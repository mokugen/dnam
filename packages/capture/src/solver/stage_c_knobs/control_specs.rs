#![forbid(unsafe_code)]
//! Builds Stage C `ControlSpec` descriptors from manifest schemas, observed points, and STMC trajectory windows.

use std::collections::BTreeSet;

use dnam_engine::schema::ControlKind;
use dnam_train::control::{ControlKindSpec, ControlSpec};

use crate::proj::capsules::StmcTrajectoryWindow;
use crate::proj::schema::DnamProjManifest;

pub(super) fn build_control_specs_from_observations(
    manifest: &DnamProjManifest,
    base_ctrls: &[f32],
    observed_points: &[Vec<f32>],
    observed_windows: &[&[StmcTrajectoryWindow]],
) -> Vec<ControlSpec> {
    let has_star = manifest
        .stems_registry
        .iter()
        .any(|s| s.enabled && s.is_star_center);
    manifest
        .base
        .controls_schema
        .iter()
        .enumerate()
        .map(|(p, ctrl)| match ctrl.kind {
            ControlKind::Range => {
                let decl = ctrl.declared_range.unwrap_or([0.0, 1.0]);
                let d_min = f64::from(decl[0]);
                let d_max = f64::from(decl[1].max(decl[0]));
                let def_val =
                    f64::from(base_ctrls.get(p).copied().unwrap_or(decl[0])).clamp(d_min, d_max);

                let mut vals = Vec::new();
                if has_star {
                    vals.push(def_val);
                }
                for entry in manifest.stems_registry.iter().filter(|s| s.enabled) {
                    if let Some(v) = entry.controls_meta.get(&ctrl.id).and_then(|j| j.as_f64())
                        && v.is_finite()
                    {
                        vals.push(v.clamp(d_min, d_max));
                    }
                }
                for pt in observed_points {
                    if let Some(&v) = pt.get(p)
                        && v.is_finite()
                    {
                        vals.push(f64::from(v).clamp(d_min, d_max));
                    }
                }
                for wins in observed_windows {
                    for w in *wins {
                        if usize::from(w.control_id) == p
                            && w.ctrl_kind == 0
                            && w.window_weight > 0.0
                            && w.u_phys.is_finite()
                        {
                            vals.push(f64::from(w.u_phys).clamp(d_min, d_max));
                        }
                    }
                }

                let (obs_min, obs_max, unique_values) = if vals.is_empty() {
                    (def_val, def_val, 1)
                } else {
                    vals.sort_by(f64::total_cmp);
                    let mut uniq = 1_usize;
                    for pair in vals.windows(2) {
                        if (pair[1] - pair[0]).abs() > 1.0e-4 {
                            uniq += 1;
                        }
                    }
                    (vals[0], *vals.last().unwrap_or(&vals[0]), uniq)
                };
                ControlSpec {
                    kind: ControlKindSpec::Range {
                        declared_min: d_min,
                        declared_max: d_max,
                        default_val: def_val,
                        obs_min,
                        obs_max,
                        unique_values,
                        lobatto_anchors: [
                            obs_min as f32,
                            def_val.clamp(obs_min, obs_max) as f32,
                            obs_max as f32,
                        ],
                    },
                }
            }
            ControlKind::Switch => {
                let n_opts = ctrl
                    .declared_options
                    .as_ref()
                    .map_or(1, Vec::len)
                    .clamp(1, 16) as u8;
                let def_opt = base_ctrls
                    .get(p)
                    .copied()
                    .unwrap_or(0.0)
                    .round()
                    .clamp(0.0, f32::from(n_opts.saturating_sub(1)))
                    as u8;
                let declared_mask = if n_opts >= 16 {
                    u16::MAX
                } else {
                    (1_u16 << n_opts) - 1
                };
                let mut obs_set = BTreeSet::new();
                if has_star {
                    obs_set.insert(def_opt);
                }
                for pt in observed_points {
                    if let Some(&v) = pt.get(p)
                        && v.is_finite()
                    {
                        let idx = (v.round().max(0.0) as u8).min(n_opts.saturating_sub(1));
                        obs_set.insert(idx);
                    }
                }
                for entry in manifest.stems_registry.iter().filter(|s| s.enabled) {
                    if let Some(opt_str) =
                        entry.controls_meta.get(&ctrl.id).and_then(|v| v.as_str())
                        && let Some(idx) = ctrl
                            .declared_options
                            .as_ref()
                            .and_then(|opts| opts.iter().position(|o| o == opt_str))
                    {
                        obs_set.insert(idx as u8);
                    }
                }
                for wins in observed_windows {
                    for w in *wins {
                        if usize::from(w.control_id) == p
                            && w.ctrl_kind == 1
                            && w.window_weight > 0.0
                            && usize::from(w.active_opt) < usize::from(n_opts)
                        {
                            obs_set.insert(w.active_opt);
                        }
                    }
                }
                let mut observed_mask = 0_u16;
                for idx in obs_set {
                    observed_mask |= 1_u16 << idx;
                }
                if observed_mask == 0 {
                    observed_mask = 1_u16 << def_opt;
                }
                ControlSpec {
                    kind: ControlKindSpec::Switch {
                        num_options: n_opts,
                        default_opt: def_opt,
                        declared_mask,
                        observed_mask,
                    },
                }
            }
        })
        .collect()
}
