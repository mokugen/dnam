//! Vanishing-boundary potential interaction bases (`2D` quadrants, top-6 `3D` octants, `cond_sw`
//! halves, and 2-switch pairs), Box–Draper alias vectors `a_c`, and orthogonal information
//! `I_tilde_c` (`ref[train.audit.report.prescription]`).

use std::collections::BTreeMap;

use super::super::PAFA_TOP_TRIPLES_COUNT;
use super::{
    AxisKind, HALF_SPAN_MIN, PrimaryDesign, VaryingAxis, decode_switch_opt, eval_half_axis,
    phys_to_u_norm,
};

/// Kind of vanishing-boundary potential interaction basis `phi_c(x) in [0, 1]`.
#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in super::super) enum PotentialBasisKind {
    Pair2D {
        ax_a: usize,
        ax_b: usize,
        pos_a: bool,
        pos_b: bool,
    },
    Triple3D {
        ax_a: usize,
        ax_b: usize,
        ax_c: usize,
        pos_a: bool,
        pos_b: bool,
        pos_c: bool,
    },
    CondSwitchRange {
        sw_ax: usize,
        sw_opt: u8,
        rng_ax: usize,
        pos_r: bool,
    },
    SwitchPair {
        sw_a: usize,
        opt_a: u8,
        sw_b: usize,
        opt_b: u8,
    },
}

/// One DuMouchel–Jones potential interaction basis with Box–Draper alias vector `a_c` and
/// orthogonal information `I_tilde_c`.
#[derive(Clone, Debug)]
pub(in super::super) struct PotentialBasis {
    #[cfg(test)]
    pub kind: PotentialBasisKind,
    pub tau_sq: f64,
    pub gamma_info: f64,
    pub i_tilde: f64,
    pub weight: f64,
    /// Box–Draper alias vector `a_c` (`len == M_prim` when non-zero, empty when identically `0`).
    pub alias_a: Vec<f64>,
}

/// Complete collection of potential interaction bases plus O(1) flat candidate lookup indices.
#[derive(Clone, Debug)]
pub(in super::super) struct PotentialBasisSet {
    pub bases: Vec<PotentialBasis>,
    pub top_triples: Vec<(usize, usize, usize)>,
    p_var: usize,
    pair_lookup: Vec<[Option<usize>; 4]>,
    triple_slots: Vec<[Option<usize>; 8]>,
    cond_sw_lookup: BTreeMap<(usize, u8, usize), [Option<usize>; 2]>,
    sw_pair_lookup: BTreeMap<(usize, u8, usize, u8), usize>,
}

impl PotentialBasisSet {
    /// Builds all potential 2D quadrant, top-6 3D octant, `cond_sw`, and 2-switch bases,
    /// projecting each off `PrimaryDesign` via `P_prim` to compute `a_c` and `I_tilde_c`.
    pub(in super::super) fn build(
        axes: &[VaryingAxis],
        primary: &PrimaryDesign,
        obs_poses: &[([u8; 16], [f64; 16], f64)],
        pair_tau_sq: &[Vec<f64>],
        top_triples_with_tau: &[(usize, usize, usize, f64)],
        sigma_obs_sq: f64,
        gamma_info_min: f64,
    ) -> Self {
        let p_var = axes.len();
        let mut bases: Vec<PotentialBasis> = Vec::new();
        let mut pair_lookup: Vec<[Option<usize>; 4]> = vec![[None; 4]; p_var * p_var];
        let mut triple_slots: Vec<[Option<usize>; 8]> = Vec::with_capacity(PAFA_TOP_TRIPLES_COUNT);
        let mut cond_sw_lookup: BTreeMap<(usize, u8, usize), [Option<usize>; 2]> = BTreeMap::new();
        let mut sw_pair_lookup: BTreeMap<(usize, u8, usize, u8), usize> = BTreeMap::new();

        let range_axes: Vec<usize> = axes
            .iter()
            .enumerate()
            .filter_map(|(i, a)| matches!(a.kind, AxisKind::Range { .. }).then_some(i))
            .collect();
        let switch_axes: Vec<usize> = axes
            .iter()
            .enumerate()
            .filter_map(|(i, a)| matches!(a.kind, AxisKind::Switch { .. }).then_some(i))
            .collect();

        let half_active = |ax_idx: usize, pos: bool| -> bool {
            match axes[ax_idx].kind {
                AxisKind::Range {
                    span_neg, span_pos, ..
                } => {
                    if pos {
                        span_pos > HALF_SPAN_MIN
                    } else {
                        span_neg > HALF_SPAN_MIN
                    }
                }
                AxisKind::Switch { .. } => false,
            }
        };

        #[cfg(test)]
        let mk_basis = |kind: PotentialBasisKind, tau_sq: f64| -> PotentialBasis {
            let t = tau_sq.max(0.0);
            let gamma = (t / sigma_obs_sq.max(1.0e-6)).max(gamma_info_min);
            PotentialBasis {
                kind,
                tau_sq: t,
                gamma_info: gamma,
                i_tilde: 0.0,
                weight: t,
                alias_a: Vec::new(),
            }
        };
        #[cfg(not(test))]
        let mk_basis = |tau_sq: f64| -> PotentialBasis {
            let t = tau_sq.max(0.0);
            let gamma = (t / sigma_obs_sq.max(1.0e-6)).max(gamma_info_min);
            PotentialBasis {
                tau_sq: t,
                gamma_info: gamma,
                i_tilde: 0.0,
                weight: t,
                alias_a: Vec::new(),
            }
        };

        // 1. All 2D continuous pairs (up to 4 quadrants per pair).
        for idx_a in 0..range_axes.len() {
            let a = range_axes[idx_a];
            for &b in &range_axes[(idx_a + 1)..] {
                let tau_sq = pair_tau_sq[a][b];
                let mut slots = [None; 4];
                for q in 0..4_usize {
                    let pos_a = (q & 1) != 0;
                    let pos_b = (q & 2) != 0;
                    if half_active(a, pos_a) && half_active(b, pos_b) {
                        let id = bases.len();
                        #[cfg(test)]
                        bases.push(mk_basis(
                            PotentialBasisKind::Pair2D {
                                ax_a: a,
                                ax_b: b,
                                pos_a,
                                pos_b,
                            },
                            tau_sq,
                        ));
                        #[cfg(not(test))]
                        bases.push(mk_basis(tau_sq));
                        slots[q] = Some(id);
                    }
                }
                pair_lookup[a * p_var + b] = slots;
            }
        }

        // 2. Top-6 3D continuous triples (up to 8 octants per triple).
        let mut top_triples = Vec::with_capacity(PAFA_TOP_TRIPLES_COUNT);
        for &(a, b, c, tau_sq) in top_triples_with_tau.iter().take(PAFA_TOP_TRIPLES_COUNT) {
            if a >= p_var || b >= p_var || c >= p_var {
                continue;
            }
            top_triples.push((a, b, c));
            let mut slots = [None; 8];
            for o in 0..8_usize {
                let pos_a = (o & 1) != 0;
                let pos_b = (o & 2) != 0;
                let pos_c = (o & 4) != 0;
                if half_active(a, pos_a) && half_active(b, pos_b) && half_active(c, pos_c) {
                    let id = bases.len();
                    #[cfg(test)]
                    bases.push(mk_basis(
                        PotentialBasisKind::Triple3D {
                            ax_a: a,
                            ax_b: b,
                            ax_c: c,
                            pos_a,
                            pos_b,
                            pos_c,
                        },
                        tau_sq,
                    ));
                    #[cfg(not(test))]
                    bases.push(mk_basis(tau_sq));
                    slots[o] = Some(id);
                }
            }
            triple_slots.push(slots);
        }

        // 3. Switch x continuous `cond_sw` halves.
        for &sw_ax in &switch_axes {
            let AxisKind::Switch {
                ref sorted_active_opts,
                pivot_opt,
                ..
            } = axes[sw_ax].kind
            else {
                continue;
            };
            for &opt in sorted_active_opts {
                if opt == pivot_opt {
                    continue;
                }
                for &rng_ax in &range_axes {
                    let tau_sq = pair_tau_sq[sw_ax][rng_ax];
                    let mut slots = [None; 2];
                    for side in 0..2_usize {
                        let pos_r = side == 1;
                        if half_active(rng_ax, pos_r) {
                            let id = bases.len();
                            #[cfg(test)]
                            bases.push(mk_basis(
                                PotentialBasisKind::CondSwitchRange {
                                    sw_ax,
                                    sw_opt: opt,
                                    rng_ax,
                                    pos_r,
                                },
                                tau_sq,
                            ));
                            #[cfg(not(test))]
                            bases.push(mk_basis(tau_sq));
                            slots[side] = Some(id);
                        }
                    }
                    cond_sw_lookup.insert((sw_ax, opt, rng_ax), slots);
                }
            }
        }

        // 4. 2-switch interaction pairs.
        for idx_a in 0..switch_axes.len() {
            let sw_a = switch_axes[idx_a];
            let AxisKind::Switch {
                sorted_active_opts: ref opts_a,
                pivot_opt: piv_a,
                ..
            } = axes[sw_a].kind
            else {
                continue;
            };
            for &sw_b in &switch_axes[(idx_a + 1)..] {
                let AxisKind::Switch {
                    sorted_active_opts: ref opts_b,
                    pivot_opt: piv_b,
                    ..
                } = axes[sw_b].kind
                else {
                    continue;
                };
                let tau_sq = pair_tau_sq[sw_a][sw_b];
                for &oa in opts_a {
                    if oa == piv_a {
                        continue;
                    }
                    for &ob in opts_b {
                        if ob == piv_b {
                            continue;
                        }
                        let id = bases.len();
                        #[cfg(test)]
                        bases.push(mk_basis(
                            PotentialBasisKind::SwitchPair {
                                sw_a,
                                opt_a: oa,
                                sw_b,
                                opt_b: ob,
                            },
                            tau_sq,
                        ));
                        #[cfg(not(test))]
                        bases.push(mk_basis(tau_sq));
                        sw_pair_lookup.insert((sw_a, oa, sw_b, ob), id);
                    }
                }
            }
        }

        let mut set = Self {
            bases,
            top_triples,
            p_var,
            pair_lookup,
            triple_slots,
            cond_sw_lookup,
            sw_pair_lookup,
        };
        set.project_box_draper_aliases(axes, primary, obs_poses);
        set
    }

    fn project_box_draper_aliases(
        &mut self,
        axes: &[VaryingAxis],
        primary: &PrimaryDesign,
        obs_poses: &[([u8; 16], [f64; 16], f64)],
    ) {
        let m = primary.total_cols;
        let n_bases = self.bases.len();
        let mut active_obs_per_basis: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n_bases];
        let mut rhs_per_basis: Vec<Vec<f64>> = vec![Vec::new(); n_bases];

        let mut active_buf: Vec<(usize, f64)> = Vec::with_capacity(160);
        for (w, (sw, u, _)) in obs_poses.iter().enumerate() {
            let pi = primary.obs_pi_weights[w];
            if pi <= 0.0 {
                continue;
            }
            self.eval_active_at_pose(axes, sw, u, &mut active_buf);
            let psi_w = &primary.obs_psi_rows[w];
            for &(c_idx, phi_val) in &active_buf {
                active_obs_per_basis[c_idx].push((w, phi_val));
                let r_vec = &mut rhs_per_basis[c_idx];
                if r_vec.is_empty() {
                    r_vec.resize(m, 0.0);
                }
                let scale = pi * phi_val;
                for j in 0..m {
                    r_vec[j] += scale * psi_w[j];
                }
            }
        }

        for (c_idx, basis) in self.bases.iter_mut().enumerate() {
            if rhs_per_basis[c_idx].is_empty() {
                basis.i_tilde = 0.0;
                basis.weight = basis.tau_sq;
                continue;
            }
            let r_vec = &rhs_per_basis[c_idx];
            let mut a_c = vec![0.0_f64; m];
            for i in 0..m {
                let row_off = i * m;
                let mut sum = 0.0_f64;
                for j in 0..m {
                    sum += primary.p_prim_inv[row_off + j] * r_vec[j];
                }
                a_c[i] = sum;
            }

            let mut active_map_idx = 0_usize;
            let active_list = &active_obs_per_basis[c_idx];
            let mut i_tilde = 0.0_f64;
            for (w, psi_w) in primary.obs_psi_rows.iter().enumerate() {
                let pi = primary.obs_pi_weights[w];
                if pi <= 0.0 {
                    continue;
                }
                let phi_w =
                    if active_map_idx < active_list.len() && active_list[active_map_idx].0 == w {
                        let v = active_list[active_map_idx].1;
                        active_map_idx += 1;
                        v
                    } else {
                        0.0
                    };
                let mut proj = 0.0_f64;
                for j in 0..m {
                    proj += psi_w[j] * a_c[j];
                }
                let resid = phi_w - proj;
                i_tilde += pi * resid * resid;
            }
            basis.alias_a = a_c;
            basis.i_tilde = i_tilde.max(0.0);
            basis.weight = basis.tau_sq / (1.0 + basis.gamma_info * basis.i_tilde);
        }
    }

    /// Evaluates all nonzero `(basis_idx, phi_val)` entries at an arbitrary pose `(sw, u_norm)`.
    pub(in super::super) fn eval_active_at_pose(
        &self,
        axes: &[VaryingAxis],
        sw: &[u8; 16],
        u_norm: &[f64; 16],
        out: &mut Vec<(usize, f64)>,
    ) {
        out.clear();
        let mut moved_ranges: Vec<(usize, bool, f64)> = Vec::new();
        let mut moved_switches: Vec<(usize, u8)> = Vec::new();
        for (ax_idx, ax) in axes.iter().enumerate() {
            match ax.kind {
                AxisKind::Range { u_pivot_norm, .. } => {
                    let u = u_norm[ax.wire_ctrl_idx];
                    if u > u_pivot_norm {
                        let t = eval_half_axis(ax, u, true);
                        if t > 0.0 {
                            moved_ranges.push((ax_idx, true, t));
                        }
                    } else if u < u_pivot_norm {
                        let t = eval_half_axis(ax, u, false);
                        if t > 0.0 {
                            moved_ranges.push((ax_idx, false, t));
                        }
                    }
                }
                AxisKind::Switch { pivot_opt, .. } => {
                    let opt = sw[ax.wire_ctrl_idx];
                    if opt != pivot_opt {
                        moved_switches.push((ax_idx, opt));
                    }
                }
            }
        }
        self.emit_from_moved_parts(&moved_ranges, &moved_switches, out);
    }

    /// Evaluates all nonzero `(basis_idx, phi_val)` entries in O(k^2) time with zero heap
    /// allocations for a candidate whose displaced axes from `ReferencePivot` are `moved_phys`.
    pub(in super::super) fn eval_active_for_moved(
        &self,
        axes: &[VaryingAxis],
        moved_phys: &[(usize, f64)],
        out: &mut Vec<(usize, f64)>,
    ) {
        out.clear();
        let mut moved_ranges = [(0_usize, false, 0.0_f64); 16];
        let mut r_len = 0_usize;
        let mut moved_switches = [(0_usize, 0_u8); 16];
        let mut s_len = 0_usize;
        for &(ax_idx, phys_val) in moved_phys {
            let ax = &axes[ax_idx];
            match ax.kind {
                AxisKind::Range {
                    safe_min,
                    safe_max,
                    u_pivot_norm,
                    ..
                } => {
                    let u = phys_to_u_norm(phys_val, safe_min, safe_max);
                    if u > u_pivot_norm {
                        let t = eval_half_axis(ax, u, true);
                        if t > 0.0 && r_len < 16 {
                            moved_ranges[r_len] = (ax_idx, true, t);
                            r_len += 1;
                        }
                    } else if u < u_pivot_norm {
                        let t = eval_half_axis(ax, u, false);
                        if t > 0.0 && r_len < 16 {
                            moved_ranges[r_len] = (ax_idx, false, t);
                            r_len += 1;
                        }
                    }
                }
                AxisKind::Switch { pivot_opt, .. } => {
                    let opt = decode_switch_opt(phys_val);
                    if opt != pivot_opt && s_len < 16 {
                        moved_switches[s_len] = (ax_idx, opt);
                        s_len += 1;
                    }
                }
            }
        }
        // `moved_phys` is emitted in ascending `ax_idx` order; sort only if out of order.
        let r_slice = &mut moved_ranges[..r_len];
        if r_len > 1 && r_slice.windows(2).any(|w| w[0].0 > w[1].0) {
            r_slice.sort_unstable_by_key(|&(idx, _, _)| idx);
        }
        let s_slice = &mut moved_switches[..s_len];
        if s_len > 1 && s_slice.windows(2).any(|w| w[0].0 > w[1].0) {
            s_slice.sort_unstable_by_key(|&(idx, _)| idx);
        }
        self.emit_from_moved_parts(r_slice, s_slice, out);
    }

    fn emit_from_moved_parts(
        &self,
        moved_ranges: &[(usize, bool, f64)],
        moved_switches: &[(usize, u8)],
        out: &mut Vec<(usize, f64)>,
    ) {
        for i in 0..moved_ranges.len() {
            let (a, pos_a, ta) = moved_ranges[i];
            let row_off = a * self.p_var;
            for &(b, pos_b, tb) in &moved_ranges[(i + 1)..] {
                let q = usize::from(pos_a) | (usize::from(pos_b) << 1);
                if let Some(id) = self.pair_lookup[row_off + b][q] {
                    out.push((id, ta * tb));
                }
            }
        }
        if moved_ranges.len() >= 3 && !self.top_triples.is_empty() {
            for (t_idx, &(a, b, c)) in self.top_triples.iter().enumerate() {
                let fa = moved_ranges.iter().find(|&&(idx, _, _)| idx == a);
                let fb = moved_ranges.iter().find(|&&(idx, _, _)| idx == b);
                let fc = moved_ranges.iter().find(|&&(idx, _, _)| idx == c);
                if let (Some(&(_, pa, ta)), Some(&(_, pb, tb)), Some(&(_, pc, tc))) = (fa, fb, fc) {
                    let o = usize::from(pa) | (usize::from(pb) << 1) | (usize::from(pc) << 2);
                    if let Some(id) = self.triple_slots[t_idx][o] {
                        out.push((id, ta * tb * tc));
                    }
                }
            }
        }
        if !moved_switches.is_empty() {
            for &(sw_ax, opt) in moved_switches {
                for &(rng_ax, pos_r, tr) in moved_ranges {
                    if let Some(slots) = self.cond_sw_lookup.get(&(sw_ax, opt, rng_ax))
                        && let Some(id) = slots[usize::from(pos_r)]
                    {
                        out.push((id, tr));
                    }
                }
            }
            for i in 0..moved_switches.len() {
                let (sa, oa) = moved_switches[i];
                for &(sb, ob) in &moved_switches[(i + 1)..] {
                    if let Some(&id) = self.sw_pair_lookup.get(&(sa, oa, sb, ob)) {
                        out.push((id, 1.0));
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::{PafaControlDesc, PafaControlKind};
    use super::super::{CANON_5_KNOTS, build_varying_axes};
    use super::*;

    fn mk_range(id: &str, idx: usize, def: f64, piv: f64) -> PafaControlDesc {
        PafaControlDesc {
            control_id: id.into(),
            wire_ctrl_idx: idx,
            kind: PafaControlKind::Range {
                safe_min: 0.0,
                safe_max: 1.0,
                default_val: def,
                pivot_val: piv,
            },
        }
    }

    #[test]
    fn test_confounded_diagonal_vs_dealiased_and_switch_cond_bases() {
        let ctrls = vec![mk_range("a", 0, 0.5, 0.5), mk_range("b", 1, 0.5, 0.5)];
        let axes = build_varying_axes(None, &ctrls).unwrap().axes;
        let mut diag_obs = Vec::new();
        for &k in &CANON_5_KNOTS {
            let mut u = [0.0_f64; 16];
            u[0] = k;
            u[1] = k;
            diag_obs.push(([0_u8; 16], u, 1.0));
        }
        let prim = PrimaryDesign::build(&axes, &diag_obs).unwrap();
        let tau = vec![vec![1.0; 2]; 2];
        let pot = PotentialBasisSet::build(&axes, &prim, &diag_obs, &tau, &[], 0.005, 20.0);
        let pp = pot
            .bases
            .iter()
            .find(|b| {
                b.kind
                    == PotentialBasisKind::Pair2D {
                        ax_a: 0,
                        ax_b: 1,
                        pos_a: true,
                        pos_b: true,
                    }
            })
            .unwrap();
        assert!(pp.i_tilde < 0.02);
        assert!(!pp.alias_a.is_empty());

        let mut dealiased_obs = diag_obs.clone();
        for &k in &CANON_5_KNOTS {
            let mut u0 = [0.0_f64; 16];
            u0[0] = k;
            dealiased_obs.push(([0_u8; 16], u0, 1.0));
            let mut u1 = [0.0_f64; 16];
            u1[1] = k;
            dealiased_obs.push(([0_u8; 16], u1, 1.0));
        }
        let prim2 = PrimaryDesign::build(&axes, &dealiased_obs).unwrap();
        let pot2 = PotentialBasisSet::build(&axes, &prim2, &dealiased_obs, &tau, &[], 0.005, 20.0);
        let pp2 = pot2
            .bases
            .iter()
            .find(|b| {
                b.kind
                    == PotentialBasisKind::Pair2D {
                        ax_a: 0,
                        ax_b: 1,
                        pos_a: true,
                        pos_b: true,
                    }
            })
            .unwrap();
        assert!(
            pp2.i_tilde > 0.20 && pp2.i_tilde > 10.0 * pp.i_tilde,
            "de-aliased (+,+) must have strong orthogonal info vs confounded: pp2={}, pp={}",
            pp2.i_tilde,
            pp.i_tilde
        );

        let mixed = vec![
            mk_range("drive", 0, 0.0, 0.5),
            PafaControlDesc {
                control_id: "sw_a".into(),
                wire_ctrl_idx: 1,
                kind: PafaControlKind::Switch {
                    active_options: vec![0, 1],
                    declared_option_names: vec!["clean".into(), "hot".into()],
                    default_option: 0,
                    pivot_option: 0,
                },
            },
            PafaControlDesc {
                control_id: "sw_b".into(),
                wire_ctrl_idx: 2,
                kind: PafaControlKind::Switch {
                    active_options: vec![0, 1],
                    declared_option_names: vec!["lo".into(), "hi".into()],
                    default_option: 0,
                    pivot_option: 0,
                },
            },
        ];
        let axes_m = build_varying_axes(None, &mixed).unwrap().axes;
        let prim_m = PrimaryDesign::build(&axes_m, &[]).unwrap();
        let tau_m = vec![vec![1.0; 3]; 3];
        let pot_m = PotentialBasisSet::build(&axes_m, &prim_m, &[], &tau_m, &[], 0.005, 20.0);
        let mut act = Vec::new();
        pot_m.eval_active_for_moved(&axes_m, &[(0, 0.875), (1, 1.0), (2, 1.0)], &mut act);
        assert_eq!(act.len(), 3);
    }
}
