//! `PAFA` 5-level interior + boundary candidate generation, `ReferencePivot` companion anchoring,
//! hard safety exclusions `(a)`/`(b)`/`(c)`, deterministic total ordering, and
//! `"[AFARS-PROBE] Probe (<id>=<val>, ...) (uatt_jnd=<x.xxxx>)"` formatting
//! (`ref[train.audit.report.prescription]`).

use std::cmp::Ordering;

use dnam_vm::bin::{AFARS_MAX_TARGETS, AfarsTargetId, AfarsTargetKind, DnamBinView, StripLParam};
use dnam_vm::control::{AfarsPhysicalBasesF32, ControlClampDescriptor};

use crate::control::afars_bibo::AFARS_MAX_Z_HEAD_ABS_F32;
use crate::control::clamp::dynamic::{
    DynamicCornerViolation, check_corner_dynamic_stability, eval_static_control_bus_targets,
};
use crate::control::stability::MIN_DELAY_CROSSBAR_SAMP;
use crate::error::TrainError;

use super::design::{
    AxisKind, VaryingAxis, clamp_companion_to_cond_bounds, decode_switch_opt, delta_axis,
    delta_control_from_default, normalize_axis_01, phys_to_u_norm, round_half_away_i64,
    u_norm_to_phys,
};
use super::{
    PAFA_COND_BOUND_TOL, PAFA_DELTA_TOL, PAFA_FULL_GRID_MAX_CARTESIAN, PAFA_FULL_GRID_MAX_PVAR,
    PAFA_TOP_TRIPLES_COUNT, PafaControlDesc, PafaControlKind,
};

const MIN_BISECT_GAP_FRAC: f64 = 0.05;
const MAX_SWITCH_GRID_HIGH_PVAR: usize = 5;
const MIN_TPT_K_F32: f32 = 0.01;
const STATIC_BOUND_SLACK_F32: f32 = 1.0e-4;

/// Formats an IEEE-754 binary64 scalar to 4 decimals (`RNE`), normalizing `"-0.0000"` to `"0.0000"`.
#[inline]
pub(super) fn format_f64_4dp_no_neg_zero(v: f64) -> String {
    let s = format!("{v:.4}");
    if s == "-0.0000" {
        "0.0000".to_string()
    } else {
        s
    }
}

#[inline]
pub(super) fn quantize_axis_elem(axis: &VaryingAxis, v: f64) -> i64 {
    match axis.kind {
        AxisKind::Range { .. } => round_half_away_i64(v * 1.0e4),
        AxisKind::Switch { .. } => i64::from(decode_switch_opt(v)) * 10_000,
    }
}

#[inline]
pub(super) fn d_inf_norm_masked(
    axes: &[VaryingAxis],
    a_norm01: &[f64; 16],
    a_sw: &[u8; 16],
    b_norm01: &[f64; 16],
    b_sw: &[u8; 16],
    union_mask: u16,
) -> f64 {
    let mut m = union_mask;
    let mut max_d = 0.0_f64;
    while m != 0 {
        let ax_idx = m.trailing_zeros() as usize;
        m &= m - 1;
        let d = match axes[ax_idx].kind {
            AxisKind::Range { .. } => (a_norm01[ax_idx] - b_norm01[ax_idx]).abs(),
            AxisKind::Switch { .. } => {
                if a_sw[ax_idx] == b_sw[ax_idx] {
                    0.0
                } else {
                    1.0
                }
            }
        };
        if d > max_d {
            max_d = d;
        }
    }
    max_d
}

/// Fixed-capacity open-addressing deduplication set for `[i64; 16]` quantized tuples (zero
/// per-candidate heap allocation, 100% deterministic because iteration order is never read).
struct TupleDedupSet {
    slots: Vec<([i64; 16], bool)>,
    mask: usize,
}

impl TupleDedupSet {
    fn with_expected(n: usize) -> Self {
        let cap = (n.saturating_mul(2).max(64)).next_power_of_two();
        Self {
            slots: vec![([0; 16], false); cap],
            mask: cap - 1,
        }
    }

    #[inline]
    fn hash_key(key: &[i64; 16], p_var: usize) -> usize {
        let mut h = 0x517c_c1b7_2722_0a95_u64;
        for &x in key.iter().take(p_var) {
            h ^= (x as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
            h = h.rotate_left(27).wrapping_mul(0x94d0_49bb_1331_11eb);
        }
        (h ^ (h >> 32)) as usize
    }

    #[inline]
    fn insert(&mut self, key: [i64; 16], p_var: usize) -> bool {
        let mut idx = Self::hash_key(&key, p_var) & self.mask;
        loop {
            let (slot_k, occupied) = &mut self.slots[idx];
            if !*occupied {
                *slot_k = key;
                *occupied = true;
                return true;
            }
            if *slot_k == key {
                return false;
            }
            idx = (idx + 1) & self.mask;
        }
    }
}

/// Generates per-axis grid levels and 1D bisection midpoints.
pub(super) fn build_axis_grids_and_midpoints(
    axes: &[VaryingAxis],
    obs_var_phys: &[Vec<f64>],
    interior_only: bool,
) -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
    let p_var = axes.len();
    let mut main_grids = Vec::with_capacity(p_var);
    let mut midpoints_by_axis = Vec::with_capacity(p_var);

    for (ax_idx, ax) in axes.iter().enumerate() {
        let mut levels = Vec::new();
        let mut mids = Vec::new();
        match &ax.kind {
            AxisKind::Range {
                safe_min,
                safe_max,
                u_pivot_norm,
                ..
            } => {
                let span = (safe_max - safe_min).max(1.0e-12);
                let push_unique = |dst: &mut Vec<f64>, val: f64| {
                    let vc = val.clamp(*safe_min, *safe_max);
                    if !dst.iter().any(|&x| (x - vc).abs() <= 1.0e-6 * span) {
                        dst.push(vc);
                    }
                };
                if interior_only {
                    push_unique(&mut levels, u_norm_to_phys(-0.75, *safe_min, *safe_max));
                    if (u_pivot_norm + 0.75).abs() < 0.1 {
                        push_unique(&mut levels, u_norm_to_phys(-0.25, *safe_min, *safe_max));
                    }
                    push_unique(&mut levels, ax.pivot_val);
                    if (u_pivot_norm - 0.75).abs() < 0.1 {
                        push_unique(&mut levels, u_norm_to_phys(0.25, *safe_min, *safe_max));
                    }
                    push_unique(&mut levels, u_norm_to_phys(0.75, *safe_min, *safe_max));
                } else {
                    push_unique(&mut levels, *safe_min);
                    push_unique(&mut levels, u_norm_to_phys(-0.75, *safe_min, *safe_max));
                    push_unique(&mut levels, ax.pivot_val);
                    push_unique(&mut levels, u_norm_to_phys(0.75, *safe_min, *safe_max));
                    push_unique(&mut levels, *safe_max);
                }

                // 1D bisection midpoints between consecutive observed coordinates on this axis.
                let mut obs_vals: Vec<f64> = obs_var_phys
                    .iter()
                    .map(|r| r[ax_idx].clamp(*safe_min, *safe_max))
                    .collect();
                if !interior_only {
                    obs_vals.push(*safe_min);
                    obs_vals.push(*safe_max);
                }
                obs_vals.sort_by(f64::total_cmp);
                let mut dedup_obs: Vec<f64> = Vec::with_capacity(obs_vals.len());
                for v in obs_vals {
                    if dedup_obs
                        .last()
                        .is_none_or(|&prev| (v - prev).abs() > 1.0e-4 * span)
                    {
                        dedup_obs.push(v);
                    }
                }
                for win in dedup_obs.windows(2) {
                    if win[1] - win[0] >= MIN_BISECT_GAP_FRAC * span {
                        let mid = 0.5 * (win[0] + win[1]);
                        if !interior_only || phys_to_u_norm(mid, *safe_min, *safe_max).abs() <= 0.85
                        {
                            push_unique(&mut mids, mid);
                        }
                    }
                }
                if p_var == 1 {
                    for &m in &mids {
                        push_unique(&mut levels, m);
                    }
                }
            }
            AxisKind::Switch {
                sorted_active_opts,
                pivot_opt,
                ..
            } => {
                if p_var > PAFA_FULL_GRID_MAX_PVAR
                    && sorted_active_opts.len() > MAX_SWITCH_GRID_HIGH_PVAR
                {
                    let mut kept = Vec::with_capacity(MAX_SWITCH_GRID_HIGH_PVAR);
                    kept.push(*pivot_opt);
                    for &o in sorted_active_opts {
                        if o != *pivot_opt && kept.len() < MAX_SWITCH_GRID_HIGH_PVAR {
                            kept.push(o);
                        }
                    }
                    kept.sort_unstable();
                    for o in kept {
                        levels.push(f64::from(o));
                    }
                } else {
                    for &o in sorted_active_opts {
                        levels.push(f64::from(o));
                    }
                }
            }
        }
        main_grids.push(levels);
        midpoints_by_axis.push(mids);
    }
    (main_grids, midpoints_by_axis)
}

/// Raw deduplicated candidate that has already passed Exclusion `(b)` (`conditional_bounds`) with
/// uninvolved companions anchored at `ReferencePivot` and clamped to `conditional_bounds`.
/// Uses fixed `[T; 16]` stack arrays (`controls.len() <= 16`) for zero per-candidate heap allocs.
#[derive(Clone, Debug)]
pub(super) struct RawCandidate {
    pub all_vals: [f64; 16],
    pub var_norm01: [f64; 16],
    pub var_sw: [u8; 16],
    pub tuple_q: [i64; 16],
    pub moved_phys: [(usize, f64); 16],
    pub moved_len: u8,
    pub moved_mask: u16,
    pub cand_sw: [u8; 16],
}

fn passes_exclusion_b(
    wire_descs: &[ControlClampDescriptor],
    controls: &[PafaControlDesc],
    all_vals: &[f64],
    cand_sw: &[u8; 16],
) -> bool {
    if wire_descs.is_empty() {
        return true;
    }
    for (idx, ctrl) in controls.iter().enumerate() {
        if !matches!(ctrl.kind, PafaControlKind::Range { .. }) {
            continue;
        }
        if let Some(desc) = wire_descs.get(ctrl.wire_ctrl_idx) {
            let (eff_min, eff_max) = desc.effective_bounds(cand_sw);
            let lo = f64::from(eff_min);
            let hi = f64::from(eff_max).max(lo);
            let u_c = all_vals[idx];
            let clamped = u_c.clamp(lo, hi);
            if (u_c - clamped).abs() > PAFA_COND_BOUND_TOL {
                return false;
            }
        }
    }
    true
}

/// Synthesizes deduplicated candidates anchored at `ReferencePivot`, clamped for companions, and
/// filtered by Exclusion `(b)`.
pub(super) fn generate_candidates(
    controls: &[PafaControlDesc],
    axes: &[VaryingAxis],
    fixed_pivots: &[f64],
    wire_descs: &[ControlClampDescriptor],
    main_grids: &[Vec<f64>],
    midpoints_by_axis: &[Vec<f64>],
    top_triples: &[(usize, usize, usize)],
) -> Vec<RawCandidate> {
    let p_var = axes.len();
    let n_ctrl = controls.len();
    let has_cond_bounds = !wire_descs.is_empty();

    let mut pivot_all = [0.0_f64; 16];
    for (i, &v) in fixed_pivots.iter().enumerate().take(16) {
        pivot_all[i] = v;
    }
    let mut pivot_norm01 = [0.0_f64; 16];
    let mut pivot_var_sw = [0_u8; 16];
    let mut pivot_tuple_q = [0_i64; 16];
    for (ax_idx, ax) in axes.iter().enumerate() {
        pivot_norm01[ax_idx] = normalize_axis_01(ax, ax.pivot_val);
        pivot_var_sw[ax_idx] = decode_switch_opt(ax.pivot_val);
        pivot_tuple_q[ax_idx] = quantize_axis_elem(ax, ax.pivot_val);
    }
    let mut pivot_cand_sw = [0_u8; 16];
    for (idx, ctrl) in controls.iter().enumerate() {
        if matches!(ctrl.kind, PafaControlKind::Switch { .. }) && ctrl.wire_ctrl_idx < 16 {
            pivot_cand_sw[ctrl.wire_ctrl_idx] = decode_switch_opt(pivot_all[idx]);
        }
    }

    let expected_cap = if p_var <= PAFA_FULL_GRID_MAX_PVAR {
        1024
    } else {
        3200
    };
    let mut seen = if has_cond_bounds {
        Some(TupleDedupSet::with_expected(expected_cap))
    } else {
        None
    };
    let mut out = Vec::with_capacity(expected_cap);

    let mut try_push = |var_override: &[(usize, f64)]| {
        let mut all_vals = pivot_all;
        let mut moved_orig_mask = 0_u32;
        for &(ax_idx, val) in var_override {
            let orig = axes[ax_idx].orig_idx;
            all_vals[orig] = val;
            if orig < 32 {
                moved_orig_mask |= 1_u32 << orig;
            }
        }
        let mut cand_sw = pivot_cand_sw;
        for &(ax_idx, val) in var_override {
            let ax = &axes[ax_idx];
            if matches!(ax.kind, AxisKind::Switch { .. }) {
                cand_sw[ax.wire_ctrl_idx] = decode_switch_opt(val);
            }
        }
        if has_cond_bounds {
            clamp_companion_to_cond_bounds(
                wire_descs,
                controls,
                &mut all_vals[..n_ctrl],
                moved_orig_mask,
            );
            if !passes_exclusion_b(wire_descs, controls, &all_vals[..n_ctrl], &cand_sw) {
                return;
            }
        }

        let mut var_norm01 = pivot_norm01;
        let mut var_sw = pivot_var_sw;
        let mut tuple_q = pivot_tuple_q;
        let mut moved_phys = [(0_usize, 0.0_f64); 16];
        let mut moved_len = 0_usize;
        let mut moved_mask = 0_u16;

        if has_cond_bounds {
            for (ax_idx, ax) in axes.iter().enumerate() {
                let v = all_vals[ax.orig_idx];
                var_norm01[ax_idx] = normalize_axis_01(ax, v);
                var_sw[ax_idx] = decode_switch_opt(v);
                tuple_q[ax_idx] = quantize_axis_elem(ax, v);
                if delta_axis(ax, v, ax.pivot_val) > PAFA_DELTA_TOL {
                    moved_phys[moved_len] = (ax_idx, v);
                    moved_len += 1;
                    moved_mask |= 1_u16 << ax_idx;
                }
            }
        } else {
            for &(ax_idx, val) in var_override {
                let ax = &axes[ax_idx];
                var_norm01[ax_idx] = normalize_axis_01(ax, val);
                var_sw[ax_idx] = decode_switch_opt(val);
                tuple_q[ax_idx] = quantize_axis_elem(ax, val);
                if delta_axis(ax, val, ax.pivot_val) > PAFA_DELTA_TOL {
                    moved_phys[moved_len] = (ax_idx, val);
                    moved_len += 1;
                    moved_mask |= 1_u16 << ax_idx;
                }
            }
        }

        if let Some(ref mut set) = seen
            && !set.insert(tuple_q, p_var)
        {
            return;
        }
        out.push(RawCandidate {
            all_vals,
            var_norm01,
            var_sw,
            tuple_q,
            moved_phys,
            moved_len: moved_len as u8,
            moved_mask,
            cand_sw,
        });
    };

    let cartesian_size: usize = main_grids
        .iter()
        .try_fold(1_usize, |acc, g| acc.checked_mul(g.len()))
        .unwrap_or(usize::MAX);

    if p_var <= PAFA_FULL_GRID_MAX_PVAR && cartesian_size <= PAFA_FULL_GRID_MAX_CARTESIAN {
        let mut idx = vec![0_usize; p_var];
        let mut overrides = Vec::with_capacity(p_var);
        loop {
            overrides.clear();
            for c in 0..p_var {
                overrides.push((c, main_grids[c][idx[c]]));
            }
            try_push(&overrides);
            let mut pos = p_var;
            let mut advanced = false;
            while pos > 0 {
                pos -= 1;
                idx[pos] += 1;
                if idx[pos] < main_grids[pos].len() {
                    advanced = true;
                    break;
                }
                idx[pos] = 0;
            }
            if !advanced {
                break;
            }
        }
        if p_var > 1 {
            for (ax_idx, mids) in midpoints_by_axis.iter().enumerate() {
                for &m in mids {
                    if main_grids[ax_idx]
                        .iter()
                        .any(|&g| delta_axis(&axes[ax_idx], m, g) <= PAFA_DELTA_TOL)
                    {
                        continue;
                    }
                    try_push(&[(ax_idx, m)]);
                }
            }
        }
        return out;
    }

    // High-dimensional sparse candidate set (`P_var > 4` or large switch fan-out):
    // 1. 1D lines + 1D bisection midpoints (dedup midpoints against main_grids; emit pivot once).
    try_push(&[]);
    for ax_idx in 0..p_var {
        for &v in &main_grids[ax_idx] {
            if delta_axis(&axes[ax_idx], v, axes[ax_idx].pivot_val) <= PAFA_DELTA_TOL {
                continue;
            }
            try_push(&[(ax_idx, v)]);
        }
        for &m in &midpoints_by_axis[ax_idx] {
            if delta_axis(&axes[ax_idx], m, axes[ax_idx].pivot_val) <= PAFA_DELTA_TOL
                || main_grids[ax_idx]
                    .iter()
                    .any(|&g| delta_axis(&axes[ax_idx], m, g) <= PAFA_DELTA_TOL)
            {
                continue;
            }
            try_push(&[(ax_idx, m)]);
        }
    }
    // 2. All 2D pairs (non-pivot levels on both axes; 1D rays already emitted above).
    for i in 0..p_var {
        for j in (i + 1)..p_var {
            for &vi in &main_grids[i] {
                if delta_axis(&axes[i], vi, axes[i].pivot_val) <= PAFA_DELTA_TOL {
                    continue;
                }
                for &vj in &main_grids[j] {
                    if delta_axis(&axes[j], vj, axes[j].pivot_val) <= PAFA_DELTA_TOL {
                        continue;
                    }
                    try_push(&[(i, vi), (j, vj)]);
                }
            }
        }
    }
    // 3. Top-6 `tau_pqr^2` 3D triples (non-pivot levels on all three axes).
    for &(a, b, c) in top_triples.iter().take(PAFA_TOP_TRIPLES_COUNT) {
        if a >= p_var || b >= p_var || c >= p_var {
            continue;
        }
        for &va in &main_grids[a] {
            if delta_axis(&axes[a], va, axes[a].pivot_val) <= PAFA_DELTA_TOL {
                continue;
            }
            for &vb in &main_grids[b] {
                if delta_axis(&axes[b], vb, axes[b].pivot_val) <= PAFA_DELTA_TOL {
                    continue;
                }
                for &vc in &main_grids[c] {
                    if delta_axis(&axes[c], vc, axes[c].pivot_val) <= PAFA_DELTA_TOL {
                        continue;
                    }
                    try_push(&[(a, va), (b, vb), (c, vc)]);
                }
            }
        }
    }
    out
}

/// Evaluates Exclusion `(c)` (static Arena 0 `AFARS` physical target intervals + `[CLAMP-DYNAMIC]`
/// 48 kHz stability bounds) lazily on a top-ranked candidate.
pub(super) fn candidate_passes_exclusion_c(
    view: &DnamBinView<'_>,
    controls: &[PafaControlDesc],
    all_vals: &[f64],
    dyn_excursion: &[f64; AFARS_MAX_TARGETS],
    phys_bases: Option<&AfarsPhysicalBasesF32>,
) -> Result<bool, TrainError> {
    let updates: Vec<(usize, f32)> = controls
        .iter()
        .enumerate()
        .map(|(idx, c)| (c.wire_ctrl_idx, all_vals[idx] as f32))
        .collect();
    let (static_targets, static_z_head) =
        eval_static_control_bus_targets(view, view.retained_tier, &updates)?;

    for &z in &static_z_head {
        if !z.is_finite() || z.abs() > AFARS_MAX_Z_HEAD_ABS_F32 {
            return Ok(false);
        }
    }

    let wire = &view.arena0.control_bus;
    if wire.is_active() {
        let n_targets = usize::from(wire.hdr.tier_target_end[view.retained_tier.index()])
            .min(AFARS_MAX_TARGETS);
        for slot in 0..n_targets {
            let st = static_targets[slot];
            if !st.is_finite() {
                return Ok(false);
            }
            if let Some(kind) = AfarsTargetId(wire.target_ids[slot].get()).decode() {
                let (lo, hi) = AfarsTargetId::canonical_delta_bounds_for_kind(
                    kind,
                    MIN_DELAY_CROSSBAR_SAMP as f32,
                );
                if st < lo - STATIC_BOUND_SLACK_F32 || st > hi + STATIC_BOUND_SLACK_F32 {
                    return Ok(false);
                }
                if let (
                    Some(pb),
                    AfarsTargetKind::StripL {
                        strip,
                        stage,
                        lane,
                        param: StripLParam::K,
                    },
                ) = (phys_bases, kind)
                {
                    let kb = pb.strip_l_k_base[usize::from(strip)][usize::from(stage)]
                        [usize::from(lane)];
                    if kb + st < MIN_TPT_K_F32 - STATIC_BOUND_SLACK_F32 {
                        return Ok(false);
                    }
                }
            }
        }
    }

    let report = check_corner_dynamic_stability(
        view,
        view.retained_tier,
        &static_targets,
        dyn_excursion,
        true,
    );
    Ok(!report
        .violations
        .iter()
        .any(DynamicCornerViolation::is_pafa_exclusion))
}

/// Deterministic total order: `score_q` descending, then `tuple_q` ascending.
#[inline]
pub(super) fn compare_score_and_tuple(
    a_score_q: i64,
    a_tuple_q: &[i64],
    b_score_q: i64,
    b_tuple_q: &[i64],
) -> Ordering {
    b_score_q
        .cmp(&a_score_q)
        .then_with(|| a_tuple_q.cmp(b_tuple_q))
}

/// Formats `"[AFARS-PROBE] Probe (<id>=<val>, ...) (uatt_jnd=<x.xxxx>)"` listing every control
/// departing from `DefaultOrigin` `(s0, u0)` (`Delta_default > 1e-6`) in ascending `control_id`
/// order (`ref[train.audit.report.prescription]`).
pub(super) fn format_pafa_prescription(
    controls: &[PafaControlDesc],
    axes: &[VaryingAxis],
    all_vals: &[f64],
    uatt_jnd: f64,
) -> String {
    let mut ordered_indices: Vec<usize> = (0..controls.len()).collect();
    ordered_indices.sort_by(|&a, &b| controls[a].control_id.cmp(&controls[b].control_id));

    let format_entry = |ctrl: &PafaControlDesc, val: f64| -> String {
        let formatted_val = match &ctrl.kind {
            PafaControlKind::Range { .. } => format_f64_4dp_no_neg_zero(val),
            PafaControlKind::Switch {
                declared_option_names,
                ..
            } => {
                let opt = usize::from(decode_switch_opt(val));
                let label = declared_option_names
                    .get(opt)
                    .map_or_else(|| opt.to_string(), Clone::clone);
                format!("'{label}'")
            }
        };
        format!("{}={formatted_val}", ctrl.control_id)
    };

    let mut parts = Vec::new();
    for idx in ordered_indices {
        let ctrl = &controls[idx];
        let val = all_vals[idx];
        if delta_control_from_default(ctrl, val) > PAFA_DELTA_TOL {
            parts.push(format_entry(ctrl, val));
        }
    }
    if parts.is_empty() {
        for ax in axes {
            let ctrl = &controls[ax.orig_idx];
            parts.push(format_entry(ctrl, all_vals[ax.orig_idx]));
        }
    }

    format!(
        "[AFARS-PROBE] Probe ({}) (uatt_jnd={})",
        parts.join(", "),
        format_f64_4dp_no_neg_zero(uatt_jnd),
    )
}

#[cfg(test)]
mod tests {
    use super::super::design::build_varying_axes;
    use super::*;

    #[test]
    fn test_format_pafa_prescription_default_origin_diff_neg_zero_and_switches() {
        let controls = vec![
            PafaControlDesc {
                control_id: "tone".into(),
                wire_ctrl_idx: 2,
                kind: PafaControlKind::Range {
                    safe_min: -1.0,
                    safe_max: 1.0,
                    default_val: 0.5,
                    pivot_val: 0.0,
                },
            },
            PafaControlDesc {
                control_id: "boost".into(),
                wire_ctrl_idx: 1,
                kind: PafaControlKind::Switch {
                    active_options: vec![0, 1],
                    declared_option_names: vec!["off".into(), "on".into()],
                    default_option: 0,
                    pivot_option: 1,
                },
            },
            PafaControlDesc {
                control_id: "master".into(),
                wire_ctrl_idx: 0,
                kind: PafaControlKind::Range {
                    safe_min: 0.0,
                    safe_max: 1.0,
                    default_val: 0.0,
                    pivot_val: 0.7,
                },
            },
        ];
        let axes = build_varying_axes(None, &controls).unwrap().axes;
        // tone = -0.00001 -> formats as 0.0000 (not -0.0000); boost='on'; master=0.7000 (pivot companion != default 0.0)
        let s = format_pafa_prescription(&controls, &axes, &[-0.000_01, 1.0, 0.7], 0.41234);
        assert_eq!(
            s,
            "[AFARS-PROBE] Probe (boost='on', master=0.7000, tone=0.0000) (uatt_jnd=0.4123)"
        );

        // When candidate equals DefaultOrigin exactly, falls back to listing varying controls.
        let s_def = format_pafa_prescription(&controls, &axes, &[0.5, 0.0, 0.0], 0.2);
        assert_eq!(
            s_def,
            "[AFARS-PROBE] Probe (boost='off', master=0.0000, tone=0.5000) (uatt_jnd=0.2000)"
        );
    }

    #[test]
    fn test_candidate_generation_respects_interior_only_and_1d_bisection() {
        let ctrls = vec![PafaControlDesc {
            control_id: "drive".into(),
            wire_ctrl_idx: 0,
            kind: PafaControlKind::Range {
                safe_min: 0.0,
                safe_max: 10.0,
                default_val: 5.0,
                pivot_val: 5.0,
            },
        }];
        let spec = build_varying_axes(None, &ctrls).unwrap();
        let (axes, pivs, descs) = (spec.axes, spec.fixed_pivots, spec.wire_descs);
        let obs = vec![vec![0.0], vec![5.0], vec![10.0]];
        let (grids, mids) = build_axis_grids_and_midpoints(&axes, &obs, false);
        assert!(mids[0].iter().any(|&v| (v - 2.5).abs() < 1.0e-6));
        assert!(mids[0].iter().any(|&v| (v - 7.5).abs() < 1.0e-6));
        let cands = generate_candidates(&ctrls, &axes, &pivs, &descs, &grids, &mids, &[]);
        assert!(cands.iter().any(|c| (c.all_vals[0] - 2.5).abs() < 1.0e-6));

        let (grids_int, mids_int) = build_axis_grids_and_midpoints(&axes, &obs, true);
        for &v in &grids_int[0] {
            let u = phys_to_u_norm(v, 0.0, 10.0);
            assert!(u.abs() <= 0.76, "interior_only must exclude boundary {v}");
        }
        assert!(
            mids_int[0]
                .iter()
                .all(|&v| phys_to_u_norm(v, 0.0, 10.0).abs() <= 0.85)
        );
    }
}
