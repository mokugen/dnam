//! Control-space Minimum Spanning Tree (MST) homotopy scheduler rooted at the max-observability
//! Reference Pivot `w*` (`ADR-0030`, `REQ-4.3`, `ref[train.pipeline.control-projection-fit]`).
//!
//! Replaces star-ray-only batching with Prim's Euclidean control-space MST grouped into tree-depth
//! waves (`0-ULP` `1`-worker == `N`-worker determinism), warm-starting each child from its closest
//! solved parent (with collinear ray-secant extrapolation when a grandparent lies on the same axis).

use dnam_vm::bin::AFARS_Z_HEAD_DIM;

use super::super::stem::{AfarsControlMeta, AfarsControlStem};
use super::PerSettingSolveResult;

/// Weight applied to each discrete switch Hamming difference in control-space MST distance.
const SWITCH_HAMMING_WEIGHT: f64 = 1.5;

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

/// Squared control-space Euclidean distance between two poses `(sw_a, u_a)` and `(sw_b, u_b)`.
#[must_use]
pub(super) fn control_pose_dist_sq(
    sw_a: &[u8; 16],
    u_a: &[f32; 16],
    sw_b: &[u8; 16],
    u_b: &[f32; 16],
    meta: &AfarsControlMeta,
) -> f64 {
    let p = meta.num_controls.min(16);
    let mut d2 = 0.0_f64;
    for c in 0..p {
        if meta.is_switch(c) {
            if sw_a[c] != sw_b[c] {
                d2 += SWITCH_HAMMING_WEIGHT * SWITCH_HAMMING_WEIGHT;
            }
        } else {
            let du = f64::from(u_a[c]) - f64::from(u_b[c]);
            d2 += du * du;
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

/// Builds a deterministic Prim's control-space MST over `stationary_idxs` rooted at `root_idx`,
/// grouped into BFS depth waves sorted by `stem_idx` within every wave (`0-ULP` deterministic).
#[must_use]
pub(super) fn build_control_space_mst_waves(
    stems: &[AfarsControlStem<'_>],
    stationary_idxs: &[usize],
    root_idx: usize,
    meta: &AfarsControlMeta,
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
                let d2 = control_pose_dist_sq(
                    &su.switch_opts,
                    &su.u_norm,
                    &sv.switch_opts,
                    &sv.u_norm,
                    meta,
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

/// Predicts warm-start `(theta_pred, z_pred)` for an MST child node from its solved parent (using
/// exact ray-secant extrapolation when `(grandparent, parent, child)` are collinear on a single
/// continuous control axis).
#[must_use]
pub(super) fn predict_mst_child_warm_start(
    node: MstNode,
    stems: &[AfarsControlStem<'_>],
    solved_by_idx: &[Option<PerSettingSolveResult>],
    meta: &AfarsControlMeta,
    n_coords: usize,
) -> (Vec<f64>, [f64; AFARS_Z_HEAD_DIM]) {
    let mut pred_th = vec![0.0_f64; n_coords];
    let mut pred_z = [0.0_f64; AFARS_Z_HEAD_DIM];
    let Some(p_idx) = node.parent_idx else {
        return (pred_th, pred_z);
    };
    let Some(p_res) = &solved_by_idx[p_idx] else {
        return (pred_th, pred_z);
    };
    for i in 0..n_coords {
        pred_th[i] = p_res.theta_hat_delta.get(i).copied().unwrap_or(0.0);
    }
    for k in 0..AFARS_Z_HEAD_DIM {
        pred_z[k] = f64::from(p_res.z_head_hat_per_strip[0][k]);
    }

    if let Some(gp_idx) = node.grandparent_idx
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
                for i in 0..n_coords {
                    let gp_v = gp_res.theta_hat_delta.get(i).copied().unwrap_or(0.0);
                    pred_th[i] += ratio * (pred_th[i] - gp_v);
                }
                for k in 0..AFARS_Z_HEAD_DIM {
                    let gp_z = f64::from(gp_res.z_head_hat_per_strip[0][k]);
                    pred_z[k] += ratio * (pred_z[k] - gp_z);
                }
            }
        }
    }
    (pred_th, pred_z)
}

/// Finds the solved stationary setting closest in control space to `(sw, u)` to warm-start an
/// interior-anchored `MODE_A_SWEEP` stem.
#[must_use]
pub(super) fn nearest_solved_stationary_pred(
    sw: &[u8; 16],
    u: &[f32; 16],
    stems: &[AfarsControlStem<'_>],
    solved_by_idx: &[Option<PerSettingSolveResult>],
    meta: &AfarsControlMeta,
    n_coords: usize,
) -> (Vec<f64>, [f64; AFARS_Z_HEAD_DIM]) {
    let mut best_active: Option<(f64, usize)> = None;
    let mut best_any: Option<(f64, usize)> = None;
    for (idx, res_opt) in solved_by_idx.iter().enumerate() {
        if res_opt.is_none() || stems[idx].is_sweep {
            continue;
        }
        let d2 = control_pose_dist_sq(&stems[idx].switch_opts, &stems[idx].u_norm, sw, u, meta);
        if best_any.is_none_or(|(bd2, _)| d2 < bd2 - 1.0e-12) {
            best_any = Some((d2, idx));
        }
        if stem_rms_energy(&stems[idx]) >= MST_MUTED_RMS_THRESHOLD
            && best_active.is_none_or(|(bd2, _)| d2 < bd2 - 1.0e-12)
        {
            best_active = Some((d2, idx));
        }
    }
    let best_idx = best_active.or(best_any);
    let mut pred_th = vec![0.0_f64; n_coords];
    let mut pred_z = [0.0_f64; AFARS_Z_HEAD_DIM];
    if let Some((_, idx)) = best_idx
        && let Some(res) = &solved_by_idx[idx]
    {
        for i in 0..n_coords {
            pred_th[i] = res.theta_hat_delta.get(i).copied().unwrap_or(0.0);
        }
        for k in 0..AFARS_Z_HEAD_DIM {
            pred_z[k] = f64::from(res.z_head_hat_per_strip[0][k]);
        }
    }
    (pred_th, pred_z)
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
}
