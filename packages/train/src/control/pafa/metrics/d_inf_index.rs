//! SoA-transposed exact sparse Chebyshev distance (`d_inf`) index and pose conversion helpers
//! for `PAFA` (`ref[train.audit.report.prescription]`).

use super::super::design::{
    AxisKind, VaryingAxis, decode_switch_opt, delta_axis, normalize_axis_01, u_norm_to_phys,
};

/// SoA-transposed exact O(k <= 3) sparse Chebyshev distance index against observed poses relative
/// to `ReferencePivot`.
///
/// Stores columns `col_norm01[ax_idx][w]` contiguously in L1D along with bitmask-encoded top-4
/// unmoved deltas so `min_d_inf_moved` executes stride-1 vectorizable loops with zero gather loads.
#[derive(Clone, Debug)]
pub(in super::super) struct SparseDInfIndex {
    w_len: usize,
    col_norm01: Vec<Vec<f64>>,
    col_sw: Vec<Vec<u8>>,
    is_range_axis: [bool; 16],
    top0_bit: Vec<u16>,
    top0_delta: Vec<f64>,
    top1_bit: Vec<u16>,
    top1_delta: Vec<f64>,
    top2_bit: Vec<u16>,
    top2_delta: Vec<f64>,
    top3_bit: Vec<u16>,
    top3_delta: Vec<f64>,
}

/// Reusable per-`moved_mask` partition of observation indices into zero-unmoved (`base == 0`)
/// and ascending-`base` nonzero entries, amortizing `unmoved_base` across all grid combinations
/// sharing the same pair `(a0, a1)` or triple `(a0, a1, a2)`.
#[derive(Clone, Debug, Default)]
pub(in super::super) struct MaskDInfCache {
    valid: bool,
    last_mask: u16,
    zero_idxs: Vec<usize>,
    nz_entries: Vec<(f64, usize)>,
}

impl SparseDInfIndex {
    #[inline]
    fn ensure_mask_cache(&self, moved_mask: u16, cache: &mut MaskDInfCache) {
        if cache.valid && cache.last_mask == moved_mask {
            return;
        }
        cache.valid = true;
        cache.last_mask = moved_mask;
        cache.zero_idxs.clear();
        cache.nz_entries.clear();
        for w in 0..self.w_len {
            let base = self.unmoved_base(w, moved_mask);
            if base == 0.0 {
                cache.zero_idxs.push(w);
            } else {
                cache.nz_entries.push((base, w));
            }
        }
        cache
            .nz_entries
            .sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    }
    pub(in super::super) fn build(axes: &[VaryingAxis], obs_phys: &[Vec<f64>]) -> Self {
        let p_var = axes.len();
        let w_len = obs_phys.len();
        let top4_len = p_var.min(4);
        let mut col_norm01 = vec![vec![0.0_f64; w_len]; p_var];
        let mut col_sw = vec![vec![0_u8; w_len]; p_var];
        let mut is_range_axis = [false; 16];
        for (ax_idx, ax) in axes.iter().enumerate() {
            is_range_axis[ax_idx] = matches!(ax.kind, AxisKind::Range { .. });
        }

        let mut top0_bit = vec![0_u16; w_len];
        let mut top0_delta = vec![0.0_f64; w_len];
        let mut top1_bit = vec![0_u16; w_len];
        let mut top1_delta = vec![0.0_f64; w_len];
        let mut top2_bit = vec![0_u16; w_len];
        let mut top2_delta = vec![0.0_f64; w_len];
        let mut top3_bit = vec![0_u16; w_len];
        let mut top3_delta = vec![0.0_f64; w_len];

        for (w, row) in obs_phys.iter().enumerate() {
            let mut deltas = [(0.0_f64, 0_usize); 16];
            for (ax_idx, ax) in axes.iter().enumerate() {
                col_norm01[ax_idx][w] = normalize_axis_01(ax, row[ax_idx]);
                col_sw[ax_idx][w] = decode_switch_opt(row[ax_idx]);
                deltas[ax_idx] = (delta_axis(ax, ax.pivot_val, row[ax_idx]), ax_idx);
            }
            deltas[..p_var].sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            if top4_len > 0 {
                top0_bit[w] = 1_u16 << deltas[0].1;
                top0_delta[w] = deltas[0].0;
            }
            if top4_len > 1 {
                top1_bit[w] = 1_u16 << deltas[1].1;
                top1_delta[w] = deltas[1].0;
            }
            if top4_len > 2 {
                top2_bit[w] = 1_u16 << deltas[2].1;
                top2_delta[w] = deltas[2].0;
            }
            if top4_len > 3 {
                top3_bit[w] = 1_u16 << deltas[3].1;
                top3_delta[w] = deltas[3].0;
            }
        }

        Self {
            w_len,
            col_norm01,
            col_sw,
            is_range_axis,
            top0_bit,
            top0_delta,
            top1_bit,
            top1_delta,
            top2_bit,
            top2_delta,
            top3_bit,
            top3_delta,
        }
    }

    #[inline(always)]
    fn unmoved_base(&self, w: usize, moved_mask: u16) -> f64 {
        if (moved_mask & self.top0_bit[w]) == 0 {
            self.top0_delta[w]
        } else if (moved_mask & self.top1_bit[w]) == 0 {
            self.top1_delta[w]
        } else if (moved_mask & self.top2_bit[w]) == 0 {
            self.top2_delta[w]
        } else if (moved_mask & self.top3_bit[w]) == 0 {
            self.top3_delta[w]
        } else {
            0.0
        }
    }

    /// Exact minimum Chebyshev distance `d_inf` in `[0, 1]` from a candidate with displaced axes
    /// `moved_phys = &[(ax_idx, phys_val)]` and bitmask `moved_mask` to all indexed poses.
    #[cfg(test)]
    pub(in super::super) fn min_d_inf_moved(
        &self,
        axes: &[VaryingAxis],
        cand_norm01: &[f64; 16],
        cand_sw_var: &[u8; 16],
        moved_phys: &[(usize, f64)],
        moved_mask: u16,
    ) -> f64 {
        let mut cache = MaskDInfCache::default();
        self.min_d_inf_moved_cached(
            axes,
            cand_norm01,
            cand_sw_var,
            moved_phys,
            moved_mask,
            &mut cache,
        )
    }

    /// Cached-mask exact minimum Chebyshev distance `d_inf` in `[0, 1]` (bit-for-bit identical
    /// to scanning all `W` records, amortized across consecutive candidates sharing `moved_mask`).
    #[inline]
    pub(in super::super) fn min_d_inf_moved_cached(
        &self,
        axes: &[VaryingAxis],
        cand_norm01: &[f64; 16],
        cand_sw_var: &[u8; 16],
        moved_phys: &[(usize, f64)],
        moved_mask: u16,
        cache: &mut MaskDInfCache,
    ) -> f64 {
        let w_len = self.w_len;
        if w_len == 0 {
            return 1.0;
        }
        let k = moved_phys.len();

        // Fast specializations for all-range k = 1, 2, 3 using cached zero/ascending-base split.
        if k == 1 && self.is_range_axis[moved_phys[0].0] {
            self.ensure_mask_cache(moved_mask, cache);
            let a0 = moved_phys[0].0;
            let v0 = cand_norm01[a0];
            let c0 = &self.col_norm01[a0];
            let mut best = f64::INFINITY;
            for &w in &cache.zero_idxs {
                let d = (v0 - c0[w]).abs();
                if d < best {
                    best = d;
                }
            }
            for &(base, w) in &cache.nz_entries {
                if base >= best {
                    break;
                }
                let d = base.max((v0 - c0[w]).abs());
                if d < best {
                    best = d;
                }
            }
            return best;
        }
        if k == 2 && self.is_range_axis[moved_phys[0].0] && self.is_range_axis[moved_phys[1].0] {
            self.ensure_mask_cache(moved_mask, cache);
            let (a0, a1) = (moved_phys[0].0, moved_phys[1].0);
            let (v0, v1) = (cand_norm01[a0], cand_norm01[a1]);
            let (c0, c1) = (&self.col_norm01[a0], &self.col_norm01[a1]);
            let mut best = f64::INFINITY;
            for &w in &cache.zero_idxs {
                let d = (v0 - c0[w]).abs().max((v1 - c1[w]).abs());
                if d < best {
                    best = d;
                }
            }
            for &(base, w) in &cache.nz_entries {
                if base >= best {
                    break;
                }
                let d = base.max((v0 - c0[w]).abs()).max((v1 - c1[w]).abs());
                if d < best {
                    best = d;
                }
            }
            return best;
        }
        if k == 3
            && self.is_range_axis[moved_phys[0].0]
            && self.is_range_axis[moved_phys[1].0]
            && self.is_range_axis[moved_phys[2].0]
        {
            self.ensure_mask_cache(moved_mask, cache);
            let (a0, a1, a2) = (moved_phys[0].0, moved_phys[1].0, moved_phys[2].0);
            let (v0, v1, v2) = (cand_norm01[a0], cand_norm01[a1], cand_norm01[a2]);
            let (c0, c1, c2) = (
                &self.col_norm01[a0],
                &self.col_norm01[a1],
                &self.col_norm01[a2],
            );
            let mut best = f64::INFINITY;
            for &w in &cache.zero_idxs {
                let d = (v0 - c0[w])
                    .abs()
                    .max((v1 - c1[w]).abs())
                    .max((v2 - c2[w]).abs());
                if d < best {
                    best = d;
                }
            }
            for &(base, w) in &cache.nz_entries {
                if base >= best {
                    break;
                }
                let d = base
                    .max((v0 - c0[w]).abs())
                    .max((v1 - c1[w]).abs())
                    .max((v2 - c2[w]).abs());
                if d < best {
                    best = d;
                }
            }
            return best;
        }

        let mut best = f64::INFINITY;
        if k <= 3 {
            for w in 0..w_len {
                let mut d = self.unmoved_base(w, moved_mask);
                if d >= best {
                    continue;
                }
                for &(ax_idx, _) in moved_phys {
                    let da = if self.is_range_axis[ax_idx] {
                        (cand_norm01[ax_idx] - self.col_norm01[ax_idx][w]).abs()
                    } else if cand_sw_var[ax_idx] == self.col_sw[ax_idx][w] {
                        0.0
                    } else {
                        1.0
                    };
                    if da > d {
                        d = da;
                        if d >= best {
                            break;
                        }
                    }
                }
                if d < best {
                    best = d;
                }
            }
        } else {
            for w in 0..w_len {
                let mut d = 0.0_f64;
                for (ax_idx, _) in axes.iter().enumerate() {
                    let da = if self.is_range_axis[ax_idx] {
                        (cand_norm01[ax_idx] - self.col_norm01[ax_idx][w]).abs()
                    } else if cand_sw_var[ax_idx] == self.col_sw[ax_idx][w] {
                        0.0
                    } else {
                        1.0
                    };
                    if da > d {
                        d = da;
                        if d >= best {
                            break;
                        }
                    }
                }
                if d < best {
                    best = d;
                }
            }
        }
        if best.is_finite() { best } else { 1.0 }
    }
}

/// Converts normalized `(sw, u_norm)` observation poses into physical varying-axis coordinates.
pub(in super::super) fn obs_poses_to_var_phys(
    axes: &[VaryingAxis],
    obs_poses: &[([u8; 16], [f64; 16], f64)],
) -> Vec<Vec<f64>> {
    obs_poses
        .iter()
        .map(|(sw, u, _)| {
            axes.iter()
                .map(|ax| match ax.kind {
                    AxisKind::Range {
                        safe_min, safe_max, ..
                    } => u_norm_to_phys(u[ax.wire_ctrl_idx], safe_min, safe_max),
                    AxisKind::Switch { .. } => f64::from(sw[ax.wire_ctrl_idx]),
                })
                .collect()
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::super::super::design::build_varying_axes;
    use super::super::super::{PafaControlDesc, PafaControlKind};
    use super::*;

    #[test]
    fn test_sparse_d_inf_index_matches_exhaustive_chebyshev_exact() {
        let ctrls: Vec<PafaControlDesc> = (0..8)
            .map(|i| PafaControlDesc {
                control_id: format!("k{i:02}"),
                wire_ctrl_idx: i,
                kind: PafaControlKind::Range {
                    safe_min: 0.0,
                    safe_max: 1.0,
                    default_val: 0.0,
                    pivot_val: 0.5,
                },
            })
            .collect();
        let axes = build_varying_axes(None, &ctrls).unwrap().axes;
        let obs = vec![
            vec![0.5; 8],
            vec![0.0, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5],
            vec![0.5, 0.9, 0.1, 0.5, 0.5, 0.5, 0.5, 0.5],
            vec![0.2, 0.8, 0.7, 0.6, 0.4, 0.5, 0.5, 0.5],
        ];
        let idx = SparseDInfIndex::build(&axes, &obs);
        let moved = [(1, 0.875), (2, 0.125), (3, 0.55)];
        let moved_mask = (1_u16 << 1) | (1_u16 << 2) | (1_u16 << 3);
        let mut cand = [0.5; 8];
        for &(ax, v) in &moved {
            cand[ax] = v;
        }
        let mut cand_norm = [0.0_f64; 16];
        let cand_sw = [0_u8; 16];
        for (i, &v) in cand.iter().enumerate() {
            cand_norm[i] = normalize_axis_01(&axes[i], v);
        }
        let fast = idx.min_d_inf_moved(&axes, &cand_norm, &cand_sw, &moved, moved_mask);
        let brute = obs
            .iter()
            .map(|r| {
                axes.iter()
                    .enumerate()
                    .map(|(i, ax)| delta_axis(ax, cand[i], r[i]))
                    .fold(0.0_f64, f64::max)
            })
            .fold(f64::INFINITY, f64::min);
        assert!((fast - brute).abs() < 1.0e-15);

        // Empty index returns 1.0; k >= 4 full-scan branch with switch matches exact Chebyshev.
        let empty = SparseDInfIndex::build(&axes, &[]);
        assert_eq!(
            empty.min_d_inf_moved(&axes, &cand_norm, &cand_sw, &moved, moved_mask),
            1.0
        );
        let moved4 = [(0, 0.2), (1, 0.8), (2, 0.7), (3, 0.6)];
        let mask4 = 0b1111_u16;
        let mut cand4 = [0.5; 16];
        for &(a, v) in &moved4 {
            cand4[a] = v;
        }
        let d4 = idx.min_d_inf_moved(&axes, &cand4, &cand_sw, &moved4, mask4);
        assert!((d4 - 0.1).abs() < 1.0e-12);

        // Switch axis in both k <= 3 and k > 3 paths.
        let sw_ctrls = vec![
            PafaControlDesc {
                control_id: "a".into(),
                wire_ctrl_idx: 0,
                kind: PafaControlKind::Range {
                    safe_min: 0.0,
                    safe_max: 1.0,
                    default_val: 0.5,
                    pivot_val: 0.5,
                },
            },
            PafaControlDesc {
                control_id: "b".into(),
                wire_ctrl_idx: 1,
                kind: PafaControlKind::Range {
                    safe_min: 0.0,
                    safe_max: 1.0,
                    default_val: 0.5,
                    pivot_val: 0.5,
                },
            },
            PafaControlDesc {
                control_id: "c".into(),
                wire_ctrl_idx: 2,
                kind: PafaControlKind::Range {
                    safe_min: 0.0,
                    safe_max: 1.0,
                    default_val: 0.5,
                    pivot_val: 0.5,
                },
            },
            PafaControlDesc {
                control_id: "sw".into(),
                wire_ctrl_idx: 3,
                kind: PafaControlKind::Switch {
                    active_options: vec![0, 1],
                    declared_option_names: vec!["lo".into(), "hi".into()],
                    default_option: 0,
                    pivot_option: 0,
                },
            },
        ];
        let sw_axes = build_varying_axes(None, &sw_ctrls).unwrap().axes;
        let mut sw_obs_poses = vec![([0_u8; 16], [0.0_f64; 16], 1.0)];
        let mut sw1 = [0_u8; 16];
        sw1[3] = 1;
        let mut u1 = [0.0_f64; 16];
        u1[0] = 0.5;
        sw_obs_poses.push((sw1, u1, 1.0));
        let sw_var_obs = obs_poses_to_var_phys(&sw_axes, &sw_obs_poses);
        assert_eq!(sw_var_obs[1][3], 1.0);
        let sw_idx = SparseDInfIndex::build(&sw_axes, &sw_var_obs);
        let mut sw_cand_n = [0.5_f64; 16];
        sw_cand_n[0] = 0.75;
        let mut sw_cand_s = [0_u8; 16];
        sw_cand_s[3] = 1;
        let d_sw_small = sw_idx.min_d_inf_moved(
            &sw_axes,
            &sw_cand_n,
            &sw_cand_s,
            &[(0, 0.75), (3, 1.0)],
            (1 << 0) | (1 << 3),
        );
        assert!(d_sw_small < 1.0e-12);
        sw_cand_n[1] = 0.6;
        sw_cand_n[2] = 0.4;
        let d_sw_full = sw_idx.min_d_inf_moved(
            &sw_axes,
            &sw_cand_n,
            &sw_cand_s,
            &[(0, 0.75), (1, 0.6), (2, 0.4), (3, 1.0)],
            0b1111,
        );
        assert!((d_sw_full - 0.1).abs() < 1.0e-12);
    }
}
