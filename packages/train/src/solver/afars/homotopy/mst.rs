//! Control-space Minimum Spanning Tree (MST) homotopy scheduler and anisotropic `1.5-Entmax`
//! multi-parent kernel cross-attention warm-start predictor rooted at the max-observability
//! Reference Pivot `w*` (`ADR-0030`, `REQ-4.3`, `ref[train.pipeline.control-projection-fit]`).
//!
//! Uses router-salience-weighted Prim's MST grouped into BFS depth waves (`0-ULP` `1`-worker ==
//! `N`-worker determinism), warm-starting each unsolved pose via exact 1D ray-secant extrapolation
//! on collinear rays, 1-switch inclusion-exclusion addition on multi-switch combinations `(1, 1)`,
//! and sparse multi-parent `1.5-Entmax` kernel cross-attention (`tau_hom = 0.50`) elsewhere.

use dnam_vm::bin::AFARS_Z_HEAD_DIM;

use crate::linalg::entmax::entmax15_forward_into;

use super::super::router::AfarsRoutingPlan;
use super::super::stem::{AfarsControlMeta, AfarsControlStem};
use super::PerSettingSolveResult;

/// Squared multiplier applied to discrete switch differences in anisotropic control-space metric.
const SWITCH_METRIC_SCALE: f64 = 2.25;
/// Base structural salience weight for every active control (`w_c = 0.25 + |slots_c| / 16.0`).
const CTRL_SALIENCE_BASE: f64 = 0.25;
/// Slot-count divisor in structural control salience weighting (`|slots_c| / 16.0`).
const CTRL_SALIENCE_SLOT_DIV: f64 = 16.0;
/// Temperature $\tau_{\text{hom}} = 0.50$ for sparse multi-parent `1.5-Entmax` warm-start attention.
pub const HOMOTOPY_ATTENTION_TAU: f64 = 0.50;

const _: () = assert!(SWITCH_METRIC_SCALE > 1.0 && HOMOTOPY_ATTENTION_TAU > 0.0);
const _: () = assert!(CTRL_SALIENCE_BASE > 0.0 && CTRL_SALIENCE_SLOT_DIV > 0.0);

/// Single node in the control-space homotopy MST.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct MstNode {
    /// Index into the caller's `stems` slice.
    pub stem_idx: usize,
    /// Parent index into `stems` (`None` only for the root pivot `depth == 0`).
    pub parent_idx: Option<usize>,
    /// Grandparent index into `stems` (for collinear ray-secant warm-start extrapolation).
    pub grandparent_idx: Option<usize>,
    /// BFS tree depth from the root pivot (`0` = root).
    pub depth: usize,
}

/// RMS threshold (`-80 dBFS`) below which a stationary stem is treated as muted and kept as an
/// MST leaf (never warm-starting active children or sweeps from zero-signal dead zones).
const MST_MUTED_RMS_THRESHOLD: f64 = 1.0e-4;

fn stem_rms_energy(s: &AfarsControlStem<'_>) -> f64 {
    let n = s.aligned_len().min(16_384);
    if n == 0 {
        return 0.0;
    }
    let e: f64 = s.target_l[..n]
        .iter()
        .zip(&s.target_r[..n])
        .map(|(&l, &r)| 0.5 * (l * l + r * r))
        .sum();
    (e / (n as f64)).sqrt()
}

/// Selects the Stage 2B homotopy root: the declared enabled stationary Reference Pivot
/// (`is_reference_pivot`), or the highest-RMS enabled stationary stem if no star flag is present.
#[must_use]
pub(super) fn select_homotopy_root(
    stems: &[AfarsControlStem<'_>],
    stationary_idxs: &[usize],
) -> Option<usize> {
    if let Some(&idx) = stationary_idxs
        .iter()
        .find(|&&i| stems[i].is_reference_pivot && stems[i].enabled)
    {
        return Some(idx);
    }
    stationary_idxs.iter().copied().max_by(|&a, &b| {
        stem_rms_energy(&stems[a])
            .total_cmp(&stem_rms_energy(&stems[b]))
            .then_with(|| stems[b].stem_index.cmp(&stems[a].stem_index))
    })
}

/// Computes audio-derived per-control salience weights `w_c = 0.25 + |slots_c| / 16.0` from
/// [`AfarsRoutingPlan::per_ctrl_slots`] (`ref[train.pipeline.control-projection-fit]`).
#[must_use]
pub fn compute_control_salience_weights(
    routing: &AfarsRoutingPlan,
    meta: &AfarsControlMeta,
) -> [f64; 16] {
    let mut w = [0.0_f64; 16];
    let p = meta.num_controls.min(16);
    for (c, slot) in w.iter_mut().enumerate().take(p) {
        let n_slots = routing.per_ctrl_slots.get(c).map_or(0, Vec::len) as f64;
        *slot = CTRL_SALIENCE_BASE + n_slots / CTRL_SALIENCE_SLOT_DIV;
    }
    w
}

/// Anisotropic squared control-space distance between two poses `(sw_a, u_a)` and `(sw_b, u_b)`
/// weighted by per-control structural salience `ctrl_weights`.
#[must_use]
pub fn anisotropic_pose_dist_sq(
    sw_a: &[u8; 16],
    u_a: &[f32; 16],
    sw_b: &[u8; 16],
    u_b: &[f32; 16],
    meta: &AfarsControlMeta,
    ctrl_weights: &[f64; 16],
) -> f64 {
    let p = meta.num_controls.min(16);
    let mut d2 = 0.0_f64;
    for c in 0..p {
        let wc = ctrl_weights[c].max(0.0);
        if wc == 0.0 {
            continue;
        }
        if meta.is_switch(c) {
            if sw_a[c] != sw_b[c] {
                d2 += SWITCH_METRIC_SCALE * wc;
            }
        } else {
            let du = f64::from(u_a[c]) - f64::from(u_b[c]);
            d2 += wc * du * du;
        }
    }
    d2
}

/// Returns sorted control indices where `(sw, u)` differs from `(pivot_sw, pivot_u)`.
#[must_use]
pub(super) fn controls_differing_from_pose(
    sw: &[u8; 16],
    u: &[f32; 16],
    pivot_sw: &[u8; 16],
    pivot_u: &[f32; 16],
    meta: &AfarsControlMeta,
) -> Vec<usize> {
    let p = meta.num_controls.min(16);
    let mut moved = Vec::new();
    for c in 0..p {
        let differs = if meta.is_switch(c) {
            sw[c] != pivot_sw[c]
        } else {
            (u[c] - pivot_u[c]).abs() > 1.0e-3
        };
        if differs {
            moved.push(c);
        }
    }
    moved
}

/// Builds a deterministic Prim's control-space MST over `stationary_idxs` rooted at `root_idx`
/// using uniform Euclidean control weights.
#[cfg(test)]
#[must_use]
pub(super) fn build_control_space_mst_waves(
    stems: &[AfarsControlStem<'_>],
    stationary_idxs: &[usize],
    root_idx: usize,
    meta: &AfarsControlMeta,
) -> Vec<Vec<MstNode>> {
    build_control_space_mst_waves_weighted(stems, stationary_idxs, root_idx, meta, &[1.0; 16])
}

/// Builds a deterministic Prim's control-space MST over `stationary_idxs` rooted at `root_idx`
/// under anisotropic control salience weights `ctrl_weights`, grouped into BFS depth waves sorted
/// by `stem_idx` within every wave (`0-ULP` deterministic).
#[must_use]
pub(super) fn build_control_space_mst_waves_weighted(
    stems: &[AfarsControlStem<'_>],
    stationary_idxs: &[usize],
    root_idx: usize,
    meta: &AfarsControlMeta,
    ctrl_weights: &[f64; 16],
) -> Vec<Vec<MstNode>> {
    if stationary_idxs.is_empty() {
        return Vec::new();
    }
    let m = stationary_idxs.len();
    let Some(root_pos) = stationary_idxs.iter().position(|&i| i == root_idx) else {
        return Vec::new();
    };

    let is_active: Vec<bool> = stationary_idxs
        .iter()
        .map(|&idx| stem_rms_energy(&stems[idx]) >= MST_MUTED_RMS_THRESHOLD)
        .collect();
    let mut in_tree = vec![false; m];
    let mut parent_pos: Vec<Option<usize>> = vec![None; m];
    let mut depth = vec![0_usize; m];
    in_tree[root_pos] = true;

    for _step in 1..m {
        let any_active_in_tree = (0..m).any(|p| in_tree[p] && is_active[p]);
        let mut best: Option<(f64, usize, usize)> = None; // (dist_sq, u_pos_in_tree, v_pos_outside)
        for v_pos in 0..m {
            if in_tree[v_pos] {
                continue;
            }
            let sv = &stems[stationary_idxs[v_pos]];
            for u_pos in 0..m {
                if !in_tree[u_pos] {
                    continue;
                }
                // Never propagate warm-start from a muted `-inf dBFS` leaf to another stem when
                // any active in-tree parent exists.
                if any_active_in_tree && !is_active[u_pos] {
                    continue;
                }
                let su = &stems[stationary_idxs[u_pos]];
                let d2 = anisotropic_pose_dist_sq(
                    &su.switch_opts,
                    &su.u_norm,
                    &sv.switch_opts,
                    &sv.u_norm,
                    meta,
                    ctrl_weights,
                );
                let replace = match best {
                    None => true,
                    Some((bd2, bu, bv)) => {
                        d2 < bd2 - 1.0e-12
                            || ((d2 - bd2).abs() <= 1.0e-12
                                && (stationary_idxs[u_pos], stationary_idxs[v_pos])
                                    < (stationary_idxs[bu], stationary_idxs[bv]))
                    }
                };
                if replace {
                    best = Some((d2, u_pos, v_pos));
                }
            }
        }
        let Some((_, u_pos, v_pos)) = best else {
            break;
        };
        in_tree[v_pos] = true;
        parent_pos[v_pos] = Some(u_pos);
        depth[v_pos] = depth[u_pos] + 1;
    }

    let max_depth = depth.iter().copied().max().unwrap_or(0);
    let mut waves: Vec<Vec<MstNode>> = vec![Vec::new(); max_depth + 1];
    for pos in 0..m {
        if !in_tree[pos] {
            continue;
        }
        let p_pos = parent_pos[pos];
        let gp_pos = p_pos.and_then(|pp| parent_pos[pp]);
        waves[depth[pos]].push(MstNode {
            stem_idx: stationary_idxs[pos],
            parent_idx: p_pos.map(|pp| stationary_idxs[pp]),
            grandparent_idx: gp_pos.map(|gp| stationary_idxs[gp]),
            depth: depth[pos],
        });
    }
    for wave in &mut waves {
        wave.sort_by_key(|n| n.stem_idx);
    }
    waves
}

/// Predicts warm-start `(theta_pred, z_pred)` for unsolved pose `(target_sw, target_u)` over
/// solved active stationary poses using:
/// 1. 1-switch inclusion-exclusion addition `(theta_{(1,0)} - theta_{(0,0)}) + (theta_{(0,1)} - theta_{(0,0)})`
///    whenever `>= 2` discrete switches differ from `pivot_idx` and matching 1-switch anchors exist,
/// 2. Sparse multi-parent `1.5-Entmax` kernel cross-attention (`tau_hom = 0.50`) under the
///    anisotropic router-salience control metric `d_aniso^2` (`ref[train.pipeline.control-projection-fit]`).
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn predict_anisotropic_entmax_warm_start(
    target_sw: &[u8; 16],
    target_u: &[f32; 16],
    pivot_idx: Option<usize>,
    stems: &[AfarsControlStem<'_>],
    solved_by_idx: &[Option<PerSettingSolveResult>],
    meta: &AfarsControlMeta,
    ctrl_weights: &[f64; 16],
    n_coords: usize,
) -> (Vec<f64>, [f64; AFARS_Z_HEAD_DIM]) {
    let mut pred_th = vec![0.0_f64; n_coords];
    let mut pred_z = [0.0_f64; AFARS_Z_HEAD_DIM];

    let mut active_solved: Vec<usize> = Vec::new();
    let mut any_solved: Vec<usize> = Vec::new();
    for (idx, res_opt) in solved_by_idx.iter().enumerate() {
        if res_opt.is_none() || idx >= stems.len() || stems[idx].is_sweep {
            continue;
        }
        any_solved.push(idx);
        if stem_rms_energy(&stems[idx]) >= MST_MUTED_RMS_THRESHOLD {
            active_solved.push(idx);
        }
    }
    let pool = if !active_solved.is_empty() {
        &active_solved
    } else {
        &any_solved
    };
    if pool.is_empty() {
        return (pred_th, pred_z);
    }

    // Exact match short-circuit (`0-ULP` identity).
    for &idx in pool {
        let d2 = anisotropic_pose_dist_sq(
            &stems[idx].switch_opts,
            &stems[idx].u_norm,
            target_sw,
            target_u,
            meta,
            ctrl_weights,
        );
        if d2 <= 1.0e-12
            && let Some(res) = &solved_by_idx[idx]
        {
            for i in 0..n_coords {
                pred_th[i] = res.theta_hat_delta.get(i).copied().unwrap_or(0.0);
            }
            for k in 0..AFARS_Z_HEAD_DIM {
                pred_z[k] = f64::from(res.z_head_hat_per_strip[0][k]);
            }
            return (pred_th, pred_z);
        }
    }

    // 1. Multi-switch inclusion-exclusion addition on `>= 2` flipped switches when 1-switch anchors
    //    are solved at the pivot continuous pose.
    let p = meta.num_controls.min(16);
    let piv_opt = pivot_idx
        .filter(|&pi| pi < stems.len() && solved_by_idx[pi].is_some())
        .or_else(|| {
            pool.iter()
                .copied()
                .find(|&idx| stems[idx].is_reference_pivot)
        });
    if let Some(piv_i) = piv_opt
        && let Some(piv_res) = &solved_by_idx[piv_i]
    {
        let piv = &stems[piv_i];
        let flipped_sw: Vec<usize> = (0..p)
            .filter(|&c| meta.is_switch(c) && target_sw[c] != piv.switch_opts[c])
            .collect();
        if flipped_sw.len() >= 2 {
            let mut single_sw_anchors: Vec<usize> = Vec::with_capacity(flipped_sw.len());
            for &sw_c in &flipped_sw {
                let anchor_opt = pool
                    .iter()
                    .copied()
                    .filter(|&idx| {
                        if idx == piv_i {
                            return false;
                        }
                        let s = &stems[idx];
                        if s.switch_opts[sw_c] != target_sw[sw_c] {
                            return false;
                        }
                        let other_sw_match = (0..p).all(|c| {
                            !meta.is_switch(c)
                                || c == sw_c
                                || s.switch_opts[c] == piv.switch_opts[c]
                        });
                        if !other_sw_match {
                            return false;
                        }
                        let cont_diff = (0..p)
                            .filter(|&c| !meta.is_switch(c))
                            .map(|c| (s.u_norm[c] - piv.u_norm[c]).abs())
                            .fold(0.0_f32, f32::max);
                        cont_diff <= 0.15
                    })
                    .min_by_key(|&idx| stems[idx].stem_index);
                if let Some(a_idx) = anchor_opt {
                    single_sw_anchors.push(a_idx);
                }
            }
            if single_sw_anchors.len() >= 2 {
                for i in 0..n_coords {
                    pred_th[i] = piv_res.theta_hat_delta.get(i).copied().unwrap_or(0.0);
                }
                for k in 0..AFARS_Z_HEAD_DIM {
                    pred_z[k] = f64::from(piv_res.z_head_hat_per_strip[0][k]);
                }
                for a_idx in single_sw_anchors {
                    if let Some(a_res) = &solved_by_idx[a_idx] {
                        for i in 0..n_coords {
                            let av = a_res.theta_hat_delta.get(i).copied().unwrap_or(0.0);
                            let pv = piv_res.theta_hat_delta.get(i).copied().unwrap_or(0.0);
                            pred_th[i] += av - pv;
                        }
                        for k in 0..AFARS_Z_HEAD_DIM {
                            let az = f64::from(a_res.z_head_hat_per_strip[0][k]);
                            let pz = f64::from(piv_res.z_head_hat_per_strip[0][k]);
                            pred_z[k] += az - pz;
                        }
                    }
                }
                // Also add any continuous-axis displacement via sparse `1.5-Entmax` over pivot-switch
                // continuous neighbors if `target_u` departs from `piv.u_norm`.
                let cont_moved = (0..p)
                    .any(|c| !meta.is_switch(c) && (target_u[c] - piv.u_norm[c]).abs() > 1.0e-3);
                if cont_moved {
                    let cont_neighbors: Vec<usize> = pool
                        .iter()
                        .copied()
                        .filter(|&idx| idx != piv_i && stems[idx].switch_opts == piv.switch_opts)
                        .collect();
                    if !cont_neighbors.is_empty() {
                        let mut c_pool = Vec::with_capacity(1 + cont_neighbors.len());
                        c_pool.push(piv_i);
                        c_pool.extend(cont_neighbors);
                        let (cth, cz) = entmax_kernel_blend(
                            &piv.switch_opts,
                            target_u,
                            &c_pool,
                            stems,
                            solved_by_idx,
                            meta,
                            ctrl_weights,
                            n_coords,
                        );
                        for i in 0..n_coords {
                            let pv = piv_res.theta_hat_delta.get(i).copied().unwrap_or(0.0);
                            pred_th[i] += cth[i] - pv;
                        }
                        for k in 0..AFARS_Z_HEAD_DIM {
                            let pz = f64::from(piv_res.z_head_hat_per_strip[0][k]);
                            pred_z[k] += cz[k] - pz;
                        }
                    }
                }
                return (pred_th, pred_z);
            }
        }
    }

    // 2. Sparse multi-parent `1.5-Entmax` kernel cross-attention (`tau_hom = 0.50`).
    entmax_kernel_blend(
        target_sw,
        target_u,
        pool,
        stems,
        solved_by_idx,
        meta,
        ctrl_weights,
        n_coords,
    )
}

#[allow(clippy::too_many_arguments)]
fn entmax_kernel_blend(
    target_sw: &[u8; 16],
    target_u: &[f32; 16],
    pool: &[usize],
    stems: &[AfarsControlStem<'_>],
    solved_by_idx: &[Option<PerSettingSolveResult>],
    meta: &AfarsControlMeta,
    ctrl_weights: &[f64; 16],
    n_coords: usize,
) -> (Vec<f64>, [f64; AFARS_Z_HEAD_DIM]) {
    let m = pool.len();
    let inv_tau = 1.0 / HOMOTOPY_ATTENTION_TAU;
    let logits: Vec<f64> = pool
        .iter()
        .map(|&idx| {
            let d2 = anisotropic_pose_dist_sq(
                &stems[idx].switch_opts,
                &stems[idx].u_norm,
                target_sw,
                target_u,
                meta,
                ctrl_weights,
            );
            -d2 * inv_tau
        })
        .collect();
    let mut probs = vec![0.0_f64; m];
    let mut q_buf = vec![0.0_f64; m];
    let mut scratch = Vec::with_capacity(m);
    if entmax15_forward_into(&logits, &mut probs, &mut q_buf, &mut scratch).is_err() {
        let best_pos = logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map_or(0, |(i, _)| i);
        probs[best_pos] = 1.0;
    }

    let mut pred_th = vec![0.0_f64; n_coords];
    let mut pred_z = [0.0_f64; AFARS_Z_HEAD_DIM];
    for (&idx, &alpha) in pool.iter().zip(&probs) {
        if alpha <= 0.0 {
            continue;
        }
        if let Some(res) = &solved_by_idx[idx] {
            for i in 0..n_coords {
                pred_th[i] += alpha * res.theta_hat_delta.get(i).copied().unwrap_or(0.0);
            }
            for k in 0..AFARS_Z_HEAD_DIM {
                pred_z[k] += alpha * f64::from(res.z_head_hat_per_strip[0][k]);
            }
        }
    }
    (pred_th, pred_z)
}

/// Predicts warm-start `(theta_pred, z_pred)` for an MST child node: uses exact ray-secant
/// extrapolation when `(grandparent, parent, child)` are collinear on a single continuous control
/// axis, and otherwise delegates to anisotropic `1.5-Entmax` multi-parent kernel cross-attention
/// with 1-switch inclusion-exclusion addition.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub(super) fn predict_mst_child_warm_start(
    node: MstNode,
    pivot_idx: Option<usize>,
    stems: &[AfarsControlStem<'_>],
    solved_by_idx: &[Option<PerSettingSolveResult>],
    meta: &AfarsControlMeta,
    ctrl_weights: &[f64; 16],
    n_coords: usize,
) -> (Vec<f64>, [f64; AFARS_Z_HEAD_DIM]) {
    if let Some(p_idx) = node.parent_idx
        && let Some(p_res) = &solved_by_idx[p_idx]
        && let Some(gp_idx) = node.grandparent_idx
        && let Some(gp_res) = &solved_by_idx[gp_idx]
    {
        let sc = &stems[node.stem_idx];
        let sp = &stems[p_idx];
        let sgp = &stems[gp_idx];
        let m_cp = controls_differing_from_pose(
            &sc.switch_opts,
            &sc.u_norm,
            &sp.switch_opts,
            &sp.u_norm,
            meta,
        );
        let m_pg = controls_differing_from_pose(
            &sp.switch_opts,
            &sp.u_norm,
            &sgp.switch_opts,
            &sgp.u_norm,
            meta,
        );
        if m_cp.len() == 1 && m_pg == m_cp && !meta.is_switch(m_cp[0]) {
            let c = m_cp[0];
            let du_prev = f64::from(sp.u_norm[c] - sgp.u_norm[c]);
            let du_step = f64::from(sc.u_norm[c] - sp.u_norm[c]);
            if du_prev.abs() > 1.0e-4 && du_step * du_prev > 0.0 {
                let ratio = (du_step / du_prev).clamp(0.25, 2.0);
                let mut pred_th = vec![0.0_f64; n_coords];
                let mut pred_z = [0.0_f64; AFARS_Z_HEAD_DIM];
                for i in 0..n_coords {
                    let pv = p_res.theta_hat_delta.get(i).copied().unwrap_or(0.0);
                    let gp_v = gp_res.theta_hat_delta.get(i).copied().unwrap_or(0.0);
                    pred_th[i] = pv + ratio * (pv - gp_v);
                }
                for k in 0..AFARS_Z_HEAD_DIM {
                    let pz = f64::from(p_res.z_head_hat_per_strip[0][k]);
                    let gp_z = f64::from(gp_res.z_head_hat_per_strip[0][k]);
                    pred_z[k] = pz + ratio * (pz - gp_z);
                }
                return (pred_th, pred_z);
            }
        }
    }
    let sc = &stems[node.stem_idx];
    predict_anisotropic_entmax_warm_start(
        &sc.switch_opts,
        &sc.u_norm,
        pivot_idx,
        stems,
        solved_by_idx,
        meta,
        ctrl_weights,
        n_coords,
    )
}

/// Predicts warm-start `(theta_pred, z_pred)` for an interior-anchored or Halton-companion
/// `MODE_A_SWEEP` stem via anisotropic `1.5-Entmax` multi-parent kernel cross-attention and
/// 1-switch inclusion-exclusion addition.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub(super) fn nearest_solved_stationary_pred(
    sw: &[u8; 16],
    u: &[f32; 16],
    stems: &[AfarsControlStem<'_>],
    solved_by_idx: &[Option<PerSettingSolveResult>],
    meta: &AfarsControlMeta,
    ctrl_weights: &[f64; 16],
    n_coords: usize,
) -> (Vec<f64>, [f64; AFARS_Z_HEAD_DIM]) {
    predict_anisotropic_entmax_warm_start(
        sw,
        u,
        None,
        stems,
        solved_by_idx,
        meta,
        ctrl_weights,
        n_coords,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_control_space_mst_waves_and_max_rms_fallback() {
        let dry = [0.5_f64; 256];
        let silent = [0.0_f64; 256];
        let loud = [0.8_f64; 256];
        let mk_u = |a: f32, b: f32| {
            let mut u = [0.0_f32; 16];
            u[0] = a;
            u[1] = b;
            u
        };
        let stems = [
            AfarsControlStem {
                stem_index: 0,
                is_reference_pivot: false,
                is_sweep: false,
                enabled: true,
                stem_weight: 1.0,
                switch_opts: [0; 16],
                u_norm: mk_u(-1.0, -1.0),
                dry_l: &dry,
                dry_r: &dry,
                target_l: &silent,
                target_r: &silent,
                sweep_windows: &[],
                freeze_hold_window: None,
            },
            AfarsControlStem {
                stem_index: 1,
                is_reference_pivot: false,
                is_sweep: false,
                enabled: true,
                stem_weight: 1.0,
                switch_opts: [0; 16],
                u_norm: mk_u(0.0, 0.0),
                dry_l: &dry,
                dry_r: &dry,
                target_l: &loud,
                target_r: &loud,
                sweep_windows: &[],
                freeze_hold_window: None,
            },
            AfarsControlStem {
                stem_index: 2,
                is_reference_pivot: false,
                is_sweep: false,
                enabled: true,
                stem_weight: 1.0,
                switch_opts: [0; 16],
                u_norm: mk_u(0.5, 0.0),
                dry_l: &dry,
                dry_r: &dry,
                target_l: &dry,
                target_r: &dry,
                sweep_windows: &[],
                freeze_hold_window: None,
            },
            AfarsControlStem {
                stem_index: 3,
                is_reference_pivot: false,
                is_sweep: false,
                enabled: true,
                stem_weight: 1.0,
                switch_opts: [0; 16],
                u_norm: mk_u(1.0, 0.0),
                dry_l: &dry,
                dry_r: &dry,
                target_l: &dry,
                target_r: &dry,
                sweep_windows: &[],
                freeze_hold_window: None,
            },
        ];
        let meta = AfarsControlMeta {
            num_controls: 2,
            ..AfarsControlMeta::default()
        };
        let stat = [0, 1, 2, 3];
        // No star flag -> selects loudest active stem (index 1).
        let root = select_homotopy_root(&stems, &stat).unwrap();
        assert_eq!(root, 1);

        let waves = build_control_space_mst_waves(&stems, &stat, root, &meta);
        assert_eq!(waves.len(), 3);
        assert_eq!(waves[0].len(), 1);
        assert_eq!(waves[0][0].stem_idx, 1);
        // Stem 2 (0.5, 0) connects directly to root 1 (0, 0); stem 3 (1.0, 0) chains off stem 2!
        assert!(
            waves[1]
                .iter()
                .any(|n| n.stem_idx == 2 && n.parent_idx == Some(1))
        );
        assert!(waves[2].iter().any(|n| {
            n.stem_idx == 3 && n.parent_idx == Some(2) && n.grandparent_idx == Some(1)
        }));
    }

    #[test]
    fn test_anisotropic_entmax_and_two_switch_inclusion_exclusion_warm_start() {
        use dnam_kernels::SONA_V5_MAX_STRIPS;
        use dnam_vm::bin::ControlClampDescriptorWire;
        use zerocopy::FromZeros;
        use zerocopy::byteorder::little_endian::U16;

        let dry = [0.5_f64; 256];
        let mut sw0 = ControlClampDescriptorWire::new_zeroed();
        sw0.ctrl_kind = 1;
        sw0.active_options_mask = U16::new(0b11);
        let sw1 = sw0;
        let mut kn = ControlClampDescriptorWire::new_zeroed();
        kn.ctrl_kind = 0;
        let meta = AfarsControlMeta::from_descriptors(&[sw0, sw1, kn]);

        let mk_stem = |idx: u16, s0: u8, s1: u8, u2: f32, is_piv: bool| AfarsControlStem {
            stem_index: idx,
            is_reference_pivot: is_piv,
            is_sweep: false,
            enabled: true,
            stem_weight: 1.0,
            switch_opts: {
                let mut sw = [0_u8; 16];
                sw[0] = s0;
                sw[1] = s1;
                sw
            },
            u_norm: {
                let mut u = [0.0_f32; 16];
                u[2] = u2;
                u
            },
            dry_l: &dry,
            dry_r: &dry,
            target_l: &dry,
            target_r: &dry,
            sweep_windows: &[],
            freeze_hold_window: None,
        };
        let mk_res = |idx: u16, th: [f64; 3], z0: f32| PerSettingSolveResult {
            stem_index: idx,
            is_reference_pivot: idx == 0,
            is_sweep: false,
            is_switch_flip: idx != 0,
            enabled: true,
            switch_opts: [0; 16],
            u_norm: [0.0; 16],
            stem_weight: 1.0,
            uatt_loss: 0.0,
            target_ids: Vec::new(),
            theta_hat_delta: th.to_vec(),
            z_head_hat_per_strip: {
                let mut z = [[0.0_f32; AFARS_Z_HEAD_DIM]; SONA_V5_MAX_STRIPS];
                z[0][0] = z0;
                z
            },
            z_head_prec: [[1.0; AFARS_Z_HEAD_DIM]; SONA_V5_MAX_STRIPS],
            hess_diag: vec![1.0; 3],
            pullback_b_rows: Vec::new(),
        };

        let stems = [
            mk_stem(0, 0, 0, 0.0, true),  // pivot (0, 0)
            mk_stem(1, 1, 0, 0.0, false), // 1-switch A: (1, 0)
            mk_stem(2, 0, 1, 0.0, false), // 1-switch B: (0, 1)
            mk_stem(3, 0, 0, 1.0, false), // knob = +1.0
            mk_stem(4, 0, 0, -1.0, false),
        ];
        let solved = [
            Some(mk_res(0, [0.1, 0.0, 0.0], 0.2)),
            Some(mk_res(1, [0.1 + 0.8, 0.0, 0.0], 0.5)),
            Some(mk_res(2, [0.1, 0.6, 0.0], 0.1)),
            Some(mk_res(3, [0.1, 0.0, 1.0], 0.2)),
            Some(mk_res(4, [0.1, 0.0, -1.0], 0.2)),
        ];
        let routing = AfarsRoutingPlan {
            target_ids: Vec::new(),
            target_kinds: Vec::new(),
            per_ctrl_slots: vec![vec![0; 16], vec![1; 16], vec![2; 2]],
            per_ctrl_effects: Vec::new(),
            enable_gdi: false,
            enable_lfo_dyn: false,
            enable_freeze_mix: false,
        };
        let weights = compute_control_salience_weights(&routing, &meta);
        assert!((weights[0] - 1.25).abs() < 1.0e-12);
        assert!((weights[2] - 0.375).abs() < 1.0e-12);

        // 1. 2-switch OA anchor `(1, 1)` gets exact 1-switch inclusion-exclusion addition:
        //    theta = (0.1 + 0.8, 0.6, 0.0) = [0.9, 0.6, 0.0], z0 = 0.2 + 0.3 - 0.1 = 0.4!
        let mut sw11 = [0_u8; 16];
        sw11[0] = 1;
        sw11[1] = 1;
        let (th11, z11) = predict_anisotropic_entmax_warm_start(
            &sw11,
            &[0.0; 16],
            Some(0),
            &stems,
            &solved,
            &meta,
            &weights,
            3,
        );
        assert!((th11[0] - 0.9).abs() < 1.0e-12);
        assert!((th11[1] - 0.6).abs() < 1.0e-12);
        assert!((z11[0] - 0.4).abs() < 1.0e-6);

        // 2. Midpoint continuous pose `u[2] = 0.5` blends `(0, 0, 0)` and `(0, 0, 1)` symmetrically
        //    via sparse 1.5-Entmax (`tau_hom = 0.50`) while zeroing distant switch poses.
        let mut u_mid = [0.0_f32; 16];
        u_mid[2] = 0.5;
        let (th_mid, _) = predict_anisotropic_entmax_warm_start(
            &[0; 16],
            &u_mid,
            Some(0),
            &stems,
            &solved,
            &meta,
            &weights,
            3,
        );
        assert!(
            (th_mid[2] - 0.5).abs() < 1.0e-3 && th_mid[1].abs() < 1.0e-9,
            "midpoint entmax blend expected th[2] ~ 0.5, th[1] == 0: {th_mid:?}"
        );
    }
}
