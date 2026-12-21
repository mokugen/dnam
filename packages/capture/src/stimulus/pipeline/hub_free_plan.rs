#![forbid(unsafe_code)]
#![warn(missing_docs, missing_debug_implementations)]
//! Hub-Free Space-Filling Capture Planner (`stimulus::pipeline::hub_free_plan`):
//! - Antithetic Halton interior-anchored (`[-0.60, +0.60]^{P-1}`) 9-knot symmetric V-fold 1-knob
//!   sweeps (`[-1, -0.5, 0, +0.5, +1, +0.5, 0, -0.5, -1]`) canceling first-order `-du/dt * tau`
//!   ballistic slew while keeping conditionally gated companion controls open,
//! - Exhaustive (`|S| <= 8`) / Strength-2 Orthogonal Array (`|S| > 8`) switch strata anchors,
//! - Open-loop `PAFA` (`uatt_jnd`, isotropic prior) 2D/3D active interior probes (`±0.75`),
//! - Geometric default-boundary supervision stem when `||u_0 - u_pivot||_inf > 0.75`,
//! - Adaptive `96,000`-frame stereo coreset sizing when `n_out == 2 && planned_stems > 16`
//!   (`REQ-3.3` `< 20 MB` ceiling up to `P = 16`),
//! - Gray-code minimum-pot-turn walk ordering for manual Studio physical-pot rigs.
//!
//! Canonical Reference: `docs/specs/training/capture_and_alignment.md`
//! (`ref[train.capture.planner.schedule]`).

use std::collections::BTreeMap;

use dnam_engine::schema::ControlKind;
use dnam_train::{
    PafaConfig, PafaControlDesc, PafaControlKind, PafaInput, PafaObservationPose,
    recommend_pafa_probes,
};

use crate::CORESET_FP32_CANONICAL_25S_FRAMES;
use crate::proj::schema::DnamProjManifest;
use crate::stimulus::batch::{control_declared_bounds, default_control_vector};
use crate::stimulus::pipeline::schoukens::SCHOUKENS_CORESET_20S_OFFSETS;

pub mod wave_b_pafa;

pub use wave_b_pafa::{
    WAVE_A_ERB_BANDS, WAVE_A_FOLDED_KNOTS, WaveAVFoldProfile,
    extract_wave_a_vfold_profile_from_stem, select_pafa_closed_loop_wave_b_probes,
};

/// Canonical `2.0 s` (`96,000`-frame) adaptive stereo coreset length (`REQ-3.3` `< 20 MB` ceiling).
pub(crate) const ADAPTIVE_STEREO_CORESET_20S_FRAMES: usize =
    SCHOUKENS_CORESET_20S_OFFSETS[4] as usize;

use super::fullband::compute_default_departure_inf;

/// Canonical 9-knot symmetric V-fold normalized trajectory (`[-1, -0.5, 0, +0.5, +1, +0.5, 0, -0.5, -1]`).
pub(crate) const VFOLD_9_KNOTS_NORM: [f32; 9] = [-1.0, -0.5, 0.0, 0.5, 1.0, 0.5, 0.0, -0.5, -1.0];

/// Maximum absolute normalized companion anchor coordinate during antithetic Halton sweeps.
pub(crate) const HALTON_COMPANION_BOUND: f32 = 0.60;

/// Infinity-norm departure threshold triggering a dedicated default-boundary supervision stem.
pub(crate) const DEFAULT_BOUNDARY_SUPERVISION_INF_NORM: f32 = 0.75;

/// Stereo stem count threshold above which the adaptive `96,000`-frame (`2.0 s`) coreset activates
/// to keep high-control stereo `.dnam-proj` vaults (`P <= 16`) strictly under `20 MB` (`REQ-3.3`).
pub(crate) const ADAPTIVE_STEREO_96K_STEM_THRESHOLD: usize = 16;

const HALTON_PRIMES: [usize; 16] = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53];

/// Deterministic radical-inverse Halton sequence in `(0, 1)`.
#[must_use]
fn halton_radical_inverse(mut index: usize, base: usize) -> f32 {
    let mut f = 1.0_f64;
    let mut r = 0.0_f64;
    let b = base.max(2) as f64;
    while index > 0 {
        f /= b;
        r += f * ((index % base.max(2)) as f64);
        index /= base.max(2);
    }
    r as f32
}

/// Converts normalized `u_norm in [-1, 1]` to physical value inside `[lo, hi]`.
#[inline]
pub(super) fn norm_to_phys_scalar(u_norm: f32, lo: f32, hi: f32) -> f32 {
    let alpha = 0.5 * (u_norm.clamp(-1.0, 1.0) + 1.0);
    lo + (hi - lo) * alpha
}

/// Converts physical value inside `[lo, hi]` to normalized `u_norm in [-1, 1]`.
#[inline]
pub(super) fn phys_to_norm_scalar(u_phys: f32, lo: f32, hi: f32) -> f32 {
    let span = (hi - lo).max(1.0e-6);
    (((u_phys - lo) / span) * 2.0 - 1.0).clamp(-1.0, 1.0)
}

/// Planned 9-knot symmetric V-fold 1-knob sweep with antithetic Halton interior companion pose.
#[derive(Debug, Clone)]
pub(crate) struct PlannedVFoldSweep {
    /// Swept continuous control index in `controls_schema`.
    pub ctrl_idx: usize,
    /// Companion physical control vector (swept control initialized at midpoint).
    pub companion_ctrls: Vec<f32>,
    /// Explicit switch option names active during this sweep.
    pub switch_map: BTreeMap<usize, String>,
    /// 9 physical knot values for `ctrl_idx` (`[-1, -0.5, 0, +0.5, +1, +0.5, 0, -0.5, -1]`).
    pub knot_u_phys: [f32; 9],
    /// Full 9-knot control vectors (`9 x P`) for piecewise-linear stem rendering.
    pub knot_vectors: Vec<Vec<f32>>,
}

/// Planned stationary stem (OA switch anchor, D-optimal 2D/3D interior probe, or default boundary).
#[derive(Debug, Clone)]
pub struct PlannedStationaryStem {
    /// Deterministic stem identifier.
    pub stem_id: String,
    /// Physical control vector.
    pub ctrls: Vec<f32>,
    /// Explicit switch option names active on this stem.
    pub switch_map: BTreeMap<usize, String>,
}

/// Complete hub-free space-filling capture schedule shared across Mode-1 streaming and Mode-2
/// Sans-IO batch synthesis (`ref[train.capture.planner.schedule]`).
#[derive(Debug, Clone)]
pub(crate) struct HubFreeCapturePlan {
    /// `P_range` antithetic Halton interior-anchored 9-knot symmetric V-fold 1-knob sweeps.
    pub vfold_sweeps: Vec<PlannedVFoldSweep>,
    /// Exhaustive (`|S| <= 8`) or Strength-2 OA (`|S| > 8`) stationary switch anchors.
    pub switch_anchors: Vec<PlannedStationaryStem>,
    /// `1..=2` open-loop `PAFA` (`uatt_jnd`) 2D/3D active interior probes (`±0.75`).
    pub pafa_probes: Vec<PlannedStationaryStem>,
    /// Optional dedicated default-boundary supervision stem when `||u_0 - u_pivot||_inf > 0.75`.
    pub default_boundary_stem: Option<PlannedStationaryStem>,
    /// Recommended coreset frame count (`96,000` when stereo & `planned_stems > 16`).
    pub recommended_coreset_frames_48k: usize,
}

impl HubFreeCapturePlan {
    /// Total planned stems including the Reference Pivot `w*`.
    #[must_use]
    pub(crate) fn total_planned_stems(&self) -> usize {
        1 + self.vfold_sweeps.len()
            + self.switch_anchors.len()
            + self.pafa_probes.len()
            + usize::from(self.default_boundary_stem.is_some())
    }
}

/// Builds switch-option name map from `ctrls` for `build_controls_meta_map`.
pub(super) fn switch_name_map_from_ctrls(
    manifest: &DnamProjManifest,
    ctrls: &[f32],
) -> BTreeMap<usize, String> {
    let mut out = BTreeMap::new();
    for (idx, ctrl) in manifest.base.controls_schema.iter().enumerate() {
        if ctrl.kind == ControlKind::Switch
            && let Some(opts) = ctrl.declared_options.as_deref()
            && !opts.is_empty()
        {
            let opt_idx =
                (ctrls.get(idx).copied().unwrap_or(0.0).round() as usize).min(opts.len() - 1);
            out.insert(idx, opts[opt_idx].clone());
        }
    }
    out
}

/// Generates non-pivot switch tuples covering every option and pairwise combination via exhaustive
/// enumeration (`|S| <= 8`) or a deterministic Strength-2 Orthogonal Array (`|S| > 8`).
fn build_switch_oa_tuples(opt_counts: &[usize], pivot_opts: &[usize]) -> Vec<Vec<usize>> {
    let s = opt_counts.len();
    if s == 0 {
        return Vec::new();
    }
    let total: usize = opt_counts
        .iter()
        .try_fold(1_usize, |acc, &o| acc.checked_mul(o.max(1)))
        .unwrap_or(usize::MAX);

    if total <= 8 {
        let mut all = vec![Vec::with_capacity(s)];
        for &o in opt_counts {
            let mut next = Vec::with_capacity(all.len() * o.max(1));
            for prefix in &all {
                for opt in 0..o.max(1) {
                    let mut row = prefix.clone();
                    row.push(opt);
                    next.push(row);
                }
            }
            all = next;
        }
        return all
            .into_iter()
            .filter(|r| r.as_slice() != pivot_opts)
            .collect();
    }

    // Strength-2 greedy pairwise-covering Orthogonal Array capped to compact budget (`<= 6` anchors):
    // guarantees every single switch option and maximal pairwise interaction coverage.
    let mut uncovered_singles: Vec<(usize, usize)> = Vec::new();
    for i in 0..s {
        for opt in 0..opt_counts[i].max(1) {
            if opt != pivot_opts[i] {
                uncovered_singles.push((i, opt));
            }
        }
    }
    let mut uncovered_pairs: Vec<(usize, usize, usize, usize)> = Vec::new();
    for i in 0..s {
        for j in (i + 1)..s {
            for oi in 0..opt_counts[i].max(1) {
                for oj in 0..opt_counts[j].max(1) {
                    if oi == pivot_opts[i] && oj == pivot_opts[j] {
                        continue;
                    }
                    uncovered_pairs.push((i, oi, j, oj));
                }
            }
        }
    }

    let max_anchors = match s {
        2 => 4,
        3 => 5,
        _ => 6,
    };
    let mut chosen: Vec<Vec<usize>> = Vec::with_capacity(max_anchors);
    for row_idx in 0..max_anchors {
        if uncovered_singles.is_empty() && chosen.len() >= 4 {
            break;
        }
        let mut best_row = pivot_opts.to_vec();
        // Deterministic coordinate ascent maximizing newly covered singles (10x) + pairs (1x).
        for sw in 0..s {
            let o_cnt = opt_counts[sw].max(1);
            let mut best_opt = (pivot_opts[sw] + row_idx + 1) % o_cnt;
            let mut best_gain = 0_usize;
            for cand_opt in 0..o_cnt {
                best_row[sw] = cand_opt;
                let single_gain = usize::from(uncovered_singles.contains(&(sw, cand_opt))) * 10;
                let pair_gain = (0..sw)
                    .filter(|&prev| uncovered_pairs.contains(&(prev, best_row[prev], sw, cand_opt)))
                    .count();
                let gain = single_gain + pair_gain;
                if gain > best_gain {
                    best_gain = gain;
                    best_opt = cand_opt;
                }
            }
            best_row[sw] = best_opt;
        }
        if best_row.as_slice() == pivot_opts || chosen.contains(&best_row) {
            // Ensure distinct non-pivot row by advancing one uncovered single.
            if let Some(&(sw, opt)) = uncovered_singles.first() {
                best_row = pivot_opts.to_vec();
                best_row[sw] = opt;
            } else {
                break;
            }
        }
        uncovered_singles.retain(|&(sw, opt)| best_row[sw] != opt);
        uncovered_pairs.retain(|&(i, oi, j, oj)| !(best_row[i] == oi && best_row[j] == oj));
        chosen.push(best_row);
    }
    chosen
}

pub(crate) fn ctrls_to_pafa_pose(
    manifest: &DnamProjManifest,
    ctrls: &[f32],
) -> PafaObservationPose {
    let mut switch_opts = [0_u8; 16];
    let mut u_norm = [0.0_f64; 16];
    for (idx, ctrl) in manifest.base.controls_schema.iter().enumerate().take(16) {
        let v = ctrls.get(idx).copied().unwrap_or(0.0);
        match ctrl.kind {
            ControlKind::Range => {
                let (lo, hi) = control_declared_bounds(ctrl);
                u_norm[idx] = f64::from(phys_to_norm_scalar(v, lo, hi));
            }
            ControlKind::Switch => {
                let max_opt = ctrl
                    .declared_options
                    .as_deref()
                    .map_or(0, |o| o.len().saturating_sub(1));
                switch_opts[idx] = (v.round().max(0.0) as usize).min(max_opt).min(15) as u8;
            }
        }
    }
    PafaObservationPose {
        switch_opts,
        u_norm,
        weight: 1.0,
    }
}

/// Selects `1..=2` mutually orthogonal `±0.75` interior 2D/3D active probes using `dnam-train`'s
/// unified `PAFA` acquisition engine in open-loop isotropic prior mode (`W_gras == 0`,
/// `interior_only = true`, `ref[train.capture.planner.schedule]`, `ref[train.audit.report.prescription]`).
#[must_use]
pub(crate) fn select_pafa_open_loop_probes(
    manifest: &DnamProjManifest,
    pivot_ctrls: &[f32],
    active_range_indices: &[usize],
    planned_poses: &[PafaObservationPose],
) -> Vec<PlannedStationaryStem> {
    let pr = active_range_indices.len();
    if pr < 2 {
        return Vec::new();
    }
    let n_probes = if pr >= 3 { 2 } else { 1 };
    let default_ctrls = default_control_vector(manifest);
    let schema = &manifest.base.controls_schema;

    let mut pafa_controls = Vec::with_capacity(schema.len().min(16));
    for (idx, ctrl) in schema.iter().enumerate().take(16) {
        let piv = pivot_ctrls.get(idx).copied().unwrap_or(0.0);
        let def = default_ctrls.get(idx).copied().unwrap_or(piv);
        let kind = match ctrl.kind {
            ControlKind::Range => {
                let (lo, hi) = control_declared_bounds(ctrl);
                let (s_min, s_max) = if active_range_indices.contains(&idx) {
                    (f64::from(lo), f64::from(hi).max(f64::from(lo)))
                } else {
                    let pv = f64::from(piv.clamp(lo, hi));
                    (pv, pv)
                };
                PafaControlKind::Range {
                    safe_min: s_min,
                    safe_max: s_max,
                    default_val: f64::from(def),
                    pivot_val: f64::from(piv).clamp(s_min, s_max),
                }
            }
            ControlKind::Switch => {
                // Keep switches locked at active ReferencePivot during interior continuous-probe
                // selection (OA/exhaustive switch anchors already cover discrete switch strata).
                let opts = ctrl.declared_options.clone().unwrap_or_default();
                let max_opt = opts.len().saturating_sub(1);
                let piv_opt = (piv.round().max(0.0) as usize).min(max_opt).min(15) as u8;
                let def_opt = (def.round().max(0.0) as usize).min(max_opt).min(15) as u8;
                PafaControlKind::Switch {
                    active_options: vec![piv_opt],
                    declared_option_names: opts,
                    default_option: def_opt,
                    pivot_option: piv_opt,
                }
            }
        };
        pafa_controls.push(PafaControlDesc {
            control_id: ctrl.id.clone(),
            wire_ctrl_idx: idx,
            kind,
        });
    }

    let mut fallback_poses = Vec::new();
    let obs_poses: &[PafaObservationPose] = if !planned_poses.is_empty() {
        planned_poses
    } else {
        let base_pose = ctrls_to_pafa_pose(manifest, pivot_ctrls);
        fallback_poses.push(base_pose);
        for &r_idx in active_range_indices {
            if r_idx >= 16 {
                continue;
            }
            for &kn in &VFOLD_9_KNOTS_NORM[..5] {
                let mut pose = base_pose;
                pose.u_norm[r_idx] = f64::from(kn);
                fallback_poses.push(pose);
            }
        }
        &fallback_poses
    };

    let Ok(pafa_out) = recommend_pafa_probes(&PafaInput {
        view: None,
        controls: &pafa_controls,
        gras_capsules: &[],
        open_loop_poses: obs_poses,
        config: PafaConfig::open_loop_planner(n_probes),
    }) else {
        return Vec::new();
    };

    let mut out = Vec::with_capacity(pafa_out.recommendations.len());
    for (probe_idx, rec) in pafa_out.recommendations.into_iter().enumerate() {
        let mut ctrls = pivot_ctrls.to_vec();
        for (idx, val) in rec.control_values.into_iter().enumerate() {
            if idx < ctrls.len() {
                ctrls[idx] = val as f32;
            }
        }
        let sw_map = switch_name_map_from_ctrls(manifest, &ctrls);
        out.push(PlannedStationaryStem {
            stem_id: format!("pafa_probe_{probe_idx}"),
            ctrls,
            switch_map: sw_map,
        });
    }
    out
}

/// Builds the complete hub-free space-filling capture schedule anchored on active Reference Pivot
/// `pivot_ctrls` (`ref[train.capture.planner.schedule]`).
#[must_use]
pub(crate) fn build_hub_free_capture_plan(
    manifest: &DnamProjManifest,
    pivot_ctrls: &[f32],
    is_stereo: bool,
    requested_coreset_frames_48k: usize,
) -> HubFreeCapturePlan {
    let schema = &manifest.base.controls_schema;
    let default_ctrls = default_control_vector(manifest);
    let range_indices: Vec<usize> = schema
        .iter()
        .enumerate()
        .filter_map(|(i, c)| (c.kind == ControlKind::Range).then_some(i))
        .collect();
    let switch_indices: Vec<usize> = schema
        .iter()
        .enumerate()
        .filter_map(|(i, c)| (c.kind == ControlKind::Switch).then_some(i))
        .collect();

    let pivot_sw_map = switch_name_map_from_ctrls(manifest, pivot_ctrls);

    // 1. P_range antithetic Halton interior-anchored 9-knot symmetric V-fold 1-knob sweeps.
    let mut vfold_sweeps = Vec::with_capacity(range_indices.len());
    let mut prev_halton_norm: Vec<f32> = vec![0.0_f32; schema.len()];
    for (k, &p_idx) in range_indices.iter().enumerate() {
        let mut comp_ctrls = pivot_ctrls.to_vec();
        let pair_idx = (k / 2) + 1;
        let is_antithetic = (k % 2) == 1;
        for (r_pos, &q_idx) in range_indices.iter().enumerate() {
            if q_idx == p_idx {
                continue;
            }
            let (q_lo, q_hi) = control_declared_bounds(&schema[q_idx]);
            let u_norm = if is_antithetic {
                (-prev_halton_norm[q_idx]).clamp(-HALTON_COMPANION_BOUND, HALTON_COMPANION_BOUND)
            } else {
                let prime = HALTON_PRIMES[r_pos % HALTON_PRIMES.len()];
                let raw = (2.0 * halton_radical_inverse(pair_idx, prime) - 1.0) * 0.55;
                let clamped = raw.clamp(-HALTON_COMPANION_BOUND, HALTON_COMPANION_BOUND);
                prev_halton_norm[q_idx] = clamped;
                clamped
            };
            comp_ctrls[q_idx] = norm_to_phys_scalar(u_norm, q_lo, q_hi);
        }

        let (p_lo, p_hi) = control_declared_bounds(&schema[p_idx]);
        let mut knot_u_phys = [0.0_f32; 9];
        let mut knot_vectors = Vec::with_capacity(9);
        for (j, &kn) in VFOLD_9_KNOTS_NORM.iter().enumerate() {
            let up = norm_to_phys_scalar(kn, p_lo, p_hi);
            knot_u_phys[j] = up;
            let mut kv = comp_ctrls.clone();
            kv[p_idx] = up;
            knot_vectors.push(kv);
        }
        comp_ctrls[p_idx] = knot_u_phys[2]; // midpoint (u_norm = 0.0)
        vfold_sweeps.push(PlannedVFoldSweep {
            ctrl_idx: p_idx,
            companion_ctrls: comp_ctrls,
            switch_map: pivot_sw_map.clone(),
            knot_u_phys,
            knot_vectors,
        });
    }

    // 2. Exhaustive (|S| <= 8) or Strength-2 OA (|S| > 8) switch strata anchors at active `pivot_ctrls`.
    let opt_counts: Vec<usize> = switch_indices
        .iter()
        .map(|&idx| {
            schema[idx]
                .declared_options
                .as_deref()
                .map_or(1, |o| o.len().max(1))
        })
        .collect();
    let pivot_sw_opts: Vec<usize> = switch_indices
        .iter()
        .enumerate()
        .map(|(j, &idx)| {
            (pivot_ctrls.get(idx).copied().unwrap_or(0.0).round() as usize)
                .min(opt_counts[j].saturating_sub(1))
        })
        .collect();
    let oa_tuples = build_switch_oa_tuples(&opt_counts, &pivot_sw_opts);
    let mut switch_anchors = Vec::with_capacity(oa_tuples.len());
    for (row_idx, tuple) in oa_tuples.into_iter().enumerate() {
        let mut ctrls = pivot_ctrls.to_vec();
        for (j, &sw_idx) in switch_indices.iter().enumerate() {
            ctrls[sw_idx] = tuple[j] as f32;
        }
        let stem_id = if switch_indices.len() == 1 {
            format!("switch_{}_opt_{}", switch_indices[0], tuple[0])
        } else {
            format!("switch_oa_{row_idx}")
        };
        let sw_map = switch_name_map_from_ctrls(manifest, &ctrls);
        switch_anchors.push(PlannedStationaryStem {
            stem_id,
            ctrls,
            switch_map: sw_map,
        });
    }

    // 3. Dedicated default-boundary supervision stem whenever `||u_0 - u_pivot||_inf > 0.75`.
    let dep = compute_default_departure_inf(manifest, &default_ctrls, pivot_ctrls);
    let default_boundary_stem = if dep > DEFAULT_BOUNDARY_SUPERVISION_INF_NORM {
        let sw_map = switch_name_map_from_ctrls(manifest, &default_ctrls);
        Some(PlannedStationaryStem {
            stem_id: "default_boundary_supervision".to_string(),
            ctrls: default_ctrls,
            switch_map: sw_map,
        })
    } else {
        None
    };

    // 4. 1..=2 open-loop `PAFA` (`uatt_jnd`) 2D/3D interior probes (`±0.75`), conditioned on all
    //    planned pivot, 5-knot V-fold sweeps, OA switch anchors, and default-boundary poses.
    let mut planned_poses = Vec::with_capacity(
        1 + vfold_sweeps.len() * 5
            + switch_anchors.len()
            + usize::from(default_boundary_stem.is_some()),
    );
    planned_poses.push(ctrls_to_pafa_pose(manifest, pivot_ctrls));
    for sw in &vfold_sweeps {
        for kv in sw.knot_vectors.iter().take(5) {
            planned_poses.push(ctrls_to_pafa_pose(manifest, kv));
        }
    }
    for anc in &switch_anchors {
        planned_poses.push(ctrls_to_pafa_pose(manifest, &anc.ctrls));
    }
    if let Some(ref def_stem) = default_boundary_stem {
        planned_poses.push(ctrls_to_pafa_pose(manifest, &def_stem.ctrls));
    }
    let pafa_probes =
        select_pafa_open_loop_probes(manifest, pivot_ctrls, &range_indices, &planned_poses);

    let mut plan = HubFreeCapturePlan {
        vfold_sweeps,
        switch_anchors,
        pafa_probes,
        default_boundary_stem,
        recommended_coreset_frames_48k: requested_coreset_frames_48k,
    };

    // 5. Adaptive stereo coreset sizing (`96,000` frames when stereo & > 16 stems -> `< 20 MB`).
    if is_stereo && plan.total_planned_stems() > ADAPTIVE_STEREO_96K_STEM_THRESHOLD {
        plan.recommended_coreset_frames_48k =
            requested_coreset_frames_48k.min(ADAPTIVE_STEREO_CORESET_20S_FRAMES);
    } else if requested_coreset_frames_48k == 0 {
        plan.recommended_coreset_frames_48k = CORESET_FP32_CANONICAL_25S_FRAMES;
    }

    plan
}

/// Orders a sequence of manual physical-pot control poses (`poses[k]`) along a Gray-code
/// minimum-pot-turn walk starting from `start_pose`, minimizing `L_0` knob turns plus `L_1`
/// normalized travel distance (`ref[train.capture.planner.schedule]`).
#[must_use]
pub fn plan_gray_code_minimum_turn_walk(
    manifest: &DnamProjManifest,
    start_pose: &[f32],
    poses: &[Vec<f32>],
) -> Vec<usize> {
    if poses.is_empty() {
        return Vec::new();
    }
    let to_norm = |v: &[f32]| -> Vec<f32> {
        manifest
            .base
            .controls_schema
            .iter()
            .enumerate()
            .map(|(i, ctrl)| {
                let x = v.get(i).copied().unwrap_or(0.0);
                match ctrl.kind {
                    ControlKind::Range => {
                        let (lo, hi) = control_declared_bounds(ctrl);
                        phys_to_norm_scalar(x, lo, hi)
                    }
                    ControlKind::Switch => x.round(),
                }
            })
            .collect()
    };
    let mut cur = to_norm(start_pose);
    let norm_poses: Vec<Vec<f32>> = poses.iter().map(|p| to_norm(p)).collect();
    let mut remaining: Vec<usize> = (0..poses.len()).collect();
    let mut order = Vec::with_capacity(poses.len());
    while !remaining.is_empty() {
        let mut best_pos = 0_usize;
        let mut best_cost = f64::INFINITY;
        for (pos, &idx) in remaining.iter().enumerate() {
            let mut l0 = 0_usize;
            let mut l1 = 0.0_f64;
            for (&a, &b) in cur.iter().zip(&norm_poses[idx]) {
                let d = f64::from((a - b).abs());
                if d > 1.0e-3 {
                    l0 += 1;
                    l1 += d;
                }
            }
            let cost = (l0 as f64) * 2.0 + l1;
            if cost < best_cost {
                best_cost = cost;
                best_pos = pos;
            }
        }
        let chosen = remaining.remove(best_pos);
        cur = norm_poses[chosen].clone();
        order.push(chosen);
    }
    order
}

#[cfg(test)]
mod tests {
    use dnam_engine::schema::{ControlSchemaDef, ControlUiHints};

    use super::*;

    fn mk_range(id: &str, lo: f32, hi: f32, def: f32) -> ControlSchemaDef {
        ControlSchemaDef {
            id: id.to_string(),
            name: id.to_string(),
            kind: ControlKind::Range,
            unit: None,
            lobatto_degree: Some(2),
            anchor_nodes_norm: None,
            declared_range: Some([lo, hi]),
            safe_clamped_range: Some([lo, hi]),
            default: serde_json::json!(def),
            conditional_bounds: Vec::new(),
            represented_switch_options: None,
            declared_options: None,
            active_options: None,
            clamp_warning: None,
            calibration: None,
            ui_hints: ControlUiHints::default(),
            user_metadata: BTreeMap::new(),
        }
    }

    fn mk_switch(id: &str, opts: &[&str], def_idx: usize) -> ControlSchemaDef {
        ControlSchemaDef {
            id: id.to_string(),
            name: id.to_string(),
            kind: ControlKind::Switch,
            unit: None,
            lobatto_degree: None,
            anchor_nodes_norm: None,
            declared_range: None,
            safe_clamped_range: None,
            default: serde_json::json!(def_idx),
            conditional_bounds: Vec::new(),
            represented_switch_options: None,
            declared_options: Some(opts.iter().map(|s| (*s).to_string()).collect()),
            active_options: Some(opts.iter().map(|s| (*s).to_string()).collect()),
            clamp_warning: None,
            calibration: None,
            ui_hints: ControlUiHints::default(),
            user_metadata: BTreeMap::new(),
        }
    }

    #[test]
    fn test_hub_free_plan_vfold_antithetic_halton_oa_and_stereo_p16_budget() {
        // 1. Dead-default P=4 rig triggers default-boundary supervision, antithetic Halton bounds,
        //    9-knot symmetric V-fold sweeps, and 2 D-optimal probes.
        let mut m4 = DnamProjManifest::default_reference();
        m4.base.controls_schema = vec![
            mk_range("master", 0.0, 1.0, 0.0),
            mk_range("mix", 0.0, 1.0, 0.0),
            mk_range("rate", 0.0, 1.0, 0.5),
            mk_range("depth", 0.0, 1.0, 0.0),
        ];
        let pivot4 = vec![0.5, 0.5, 0.5, 0.5];
        let plan4 =
            build_hub_free_capture_plan(&m4, &pivot4, true, CORESET_FP32_CANONICAL_25S_FRAMES);
        assert_eq!(plan4.vfold_sweeps.len(), 4);
        assert_eq!(plan4.pafa_probes.len(), 2);
        assert!(plan4.default_boundary_stem.is_some());
        for probe in &plan4.pafa_probes {
            assert!(probe.stem_id.starts_with("pafa_probe_"));
            for &v in &probe.ctrls {
                assert!(
                    (0.10..=0.90).contains(&v),
                    "PAFA interior probe must avoid extreme muted boundaries: {v}"
                );
            }
        }
        assert_eq!(
            plan4.recommended_coreset_frames_48k,
            CORESET_FP32_CANONICAL_25S_FRAMES
        );
        // Every companion control in every sweep stays strictly inside `[-0.60, +0.60]`, i.e., `[0.20, 0.80]`.
        for sw in &plan4.vfold_sweeps {
            assert_eq!(sw.knot_vectors.len(), 9);
            assert!((sw.knot_u_phys[0] - 0.0).abs() < 1.0e-5);
            assert!((sw.knot_u_phys[4] - 1.0).abs() < 1.0e-5);
            assert!((sw.knot_u_phys[8] - 0.0).abs() < 1.0e-5);
            for (q, &v) in sw.companion_ctrls.iter().enumerate() {
                if q != sw.ctrl_idx {
                    assert!(
                        (0.19..=0.81).contains(&v),
                        "companion {q} escaped [-0.60, +0.60]: {v}"
                    );
                }
            }
        }
        // Pairwise antithetic symmetry between sweep 0 and sweep 1 on shared companion controls `2, 3`.
        let sum_c2 =
            plan4.vfold_sweeps[0].companion_ctrls[2] + plan4.vfold_sweeps[1].companion_ctrls[2];
        assert!((sum_c2 - 1.0).abs() < 1.0e-5);

        // 2. P = 16 stereo rig (`12` ranges + `4` switches -> `|S| = 16 > 8`) uses Strength-2 OA
        //    and switches adaptively to `96,000`-frame stereo coreset (`< 20 MB` REQ-3.3).
        let mut m16 = DnamProjManifest::default_reference();
        for i in 0..12 {
            m16.base
                .controls_schema
                .push(mk_range(&format!("k{i}"), 0.0, 1.0, 0.5));
        }
        for i in 0..4 {
            m16.base
                .controls_schema
                .push(mk_switch(&format!("s{i}"), &["A", "B"], 0));
        }
        let pivot16: Vec<f32> = (0..12).map(|_| 0.5).chain((0..4).map(|_| 0.0)).collect();
        let plan16 =
            build_hub_free_capture_plan(&m16, &pivot16, true, CORESET_FP32_CANONICAL_25S_FRAMES);
        assert_eq!(plan16.vfold_sweeps.len(), 12);
        assert!(plan16.switch_anchors.len() <= 6);
        assert_eq!(
            plan16.recommended_coreset_frames_48k,
            ADAPTIVE_STEREO_CORESET_20S_FRAMES
        );
        let est_stereo_bytes = (plan16.total_planned_stems() + 1) * 96_000 * 8 + 700_000;
        assert!(
            est_stereo_bytes < 20_000_000,
            "P=16 stereo vault exceeded 20 MB: {est_stereo_bytes}"
        );

        // 3. Gray-code walk visits 1-turn neighbors before multi-turn jumps.
        let poses = vec![
            vec![1.0, 1.0, 1.0, 1.0],
            vec![0.5, 0.5, 0.5, 1.0],
            vec![0.5, 1.0, 0.5, 1.0],
        ];
        let order = plan_gray_code_minimum_turn_walk(&m4, &pivot4, &poses);
        assert_eq!(order, vec![1, 2, 0]);
    }
}
