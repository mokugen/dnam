//! Factorized zero-`exp()` Riemannian Gaussian-Hamming audibility tables, precomputed per-axis
//! muted/dry-bypass rail gates, and SoA-transposed exact O(k <= 3) sparse Chebyshev distance
//! queries (`ref[train.audit.report.prescription]`).

use std::collections::BTreeMap;

use super::super::design::{AxisKind, VaryingAxis, decode_switch_opt, phys_to_u_norm};
use super::super::{
    PAFA_KERNEL_GAMMA_S, PAFA_KERNEL_LU, PAFA_RAIL_MATCH_DIST, PAFA_RAIL_MUTE_RATIO,
};
use super::GrasMetricsBundle;

#[inline]
pub(super) fn kernel_inv_var() -> f64 {
    1.0 / (PAFA_KERNEL_LU * PAFA_KERNEL_LU)
}

/// Evaluates the product Gaussian-Hamming kernel `K(x_a, x_b) = exp(-||u_a - u_b||^2 / l_u^2 - gamma_s * d_H)`.
#[inline]
pub(super) fn gauss_hamming_kernel(
    axes: &[VaryingAxis],
    sw_a: &[u8; 16],
    u_a: &[f64; 16],
    sw_b: &[u8; 16],
    u_b: &[f64; 16],
) -> f64 {
    let inv_lu2 = kernel_inv_var();
    let mut dist_u_sq = 0.0_f64;
    let mut hamming = 0.0_f64;
    for ax in axes {
        let wi = ax.wire_ctrl_idx;
        match ax.kind {
            AxisKind::Range { .. } => {
                let d = u_a[wi] - u_b[wi];
                dist_u_sq += d * d;
            }
            AxisKind::Switch { .. } => {
                if sw_a[wi] != sw_b[wi] {
                    hamming += 1.0;
                }
            }
        }
    }
    (-dist_u_sq * inv_lu2 - PAFA_KERNEL_GAMMA_S * hamming).exp()
}

#[inline]
fn level_bits_key(phys_val: f64) -> u64 {
    if phys_val == 0.0 {
        0.0_f64.to_bits()
    } else {
        phys_val.to_bits()
    }
}

/// Precomputed product-kernel and rail-gate tables for zero-`exp()` O(W) candidate evaluation.
#[derive(Clone, Debug)]
pub(in super::super) struct FastAudibilityTables {
    k_piv: Vec<f64>,
    k_piv_m_tot: Vec<f64>,
    k_piv_m_nl: Vec<f64>,
    k_piv_cusp: Vec<f64>,
    axis_ratios: Vec<Vec<(u64, Vec<f64>)>>,
    no_switch_rail_gates: Vec<Vec<(u64, f64, f64)>>,
    switch_rail_gates: BTreeMap<(usize, u64, u64), (f64, f64)>,
    switch_wire_indices: Vec<usize>,
    mean_m_tot: f64,
    mean_m_nl: f64,
    has_any_cusp: bool,
    all_nl_equal_tot: bool,
    uniform_m_tot: bool,
    all_unit_rail_gates: bool,
    closed_loop: bool,
}

#[inline]
fn pack_switch_stratum_key(switch_wire_indices: &[usize], sw: &[u8; 16]) -> u64 {
    let mut key = 0_u64;
    for (pos, &wi) in switch_wire_indices.iter().take(8).enumerate() {
        key |= u64::from(sw[wi]) << (pos * 8);
    }
    key
}

fn compute_axis_rail_gate(
    ax: &VaryingAxis,
    phys_val: f64,
    switch_wire_indices: &[usize],
    cand_sw: &[u8; 16],
    bundle: &GrasMetricsBundle,
) -> (f64, f64) {
    let AxisKind::Range {
        safe_min, safe_max, ..
    } = ax.kind
    else {
        return (1.0, 1.0);
    };
    let u_cand = phys_to_u_norm(phys_val, safe_min, safe_max);
    let wi = ax.wire_ctrl_idx;
    let mut saw_match = false;
    let mut max_tot = 0.0_f64;
    let mut max_nl = 0.0_f64;
    for rec in &bundle.records {
        let sw_match = switch_wire_indices
            .iter()
            .all(|&swi| rec.switch_opts[swi] == cand_sw[swi]);
        if sw_match && (rec.u_norm[wi] - u_cand).abs() <= PAFA_RAIL_MATCH_DIST {
            saw_match = true;
            max_tot = max_tot.max(rec.m_tot);
            max_nl = max_nl.max(rec.m_nl);
        }
    }
    if !saw_match {
        return (1.0, 1.0);
    }
    let thresh_tot = PAFA_RAIL_MUTE_RATIO * bundle.mean_m_tot.max(1.0e-9);
    let rail_tot = if max_tot < thresh_tot {
        (max_tot / thresh_tot).clamp(0.0, 1.0)
    } else {
        1.0
    };
    let rail_nl = if bundle.mean_m_nl > 1.0e-9 {
        let thresh_nl = PAFA_RAIL_MUTE_RATIO * bundle.mean_m_nl.max(1.0e-9);
        if max_nl < thresh_nl {
            (max_nl / thresh_nl).clamp(0.0, 1.0)
        } else {
            1.0
        }
    } else {
        rail_tot
    };
    (rail_tot, rail_nl)
}

impl FastAudibilityTables {
    /// Precomputes factorized product-kernel lookup tables and per-axis muted/dry rail gates
    /// across all `(axis, grid_level)` values.
    pub(in super::super) fn build(
        axes: &[VaryingAxis],
        grid_levels_by_axis: &[Vec<f64>],
        bundle: &GrasMetricsBundle,
    ) -> Self {
        if bundle.records.is_empty() {
            return Self {
                k_piv: Vec::new(),
                k_piv_m_tot: Vec::new(),
                k_piv_m_nl: Vec::new(),
                k_piv_cusp: Vec::new(),
                axis_ratios: Vec::new(),
                no_switch_rail_gates: Vec::new(),
                switch_rail_gates: BTreeMap::new(),
                switch_wire_indices: Vec::new(),
                mean_m_tot: 1.0,
                mean_m_nl: 1.0,
                has_any_cusp: false,
                all_nl_equal_tot: true,
                uniform_m_tot: true,
                all_unit_rail_gates: true,
                closed_loop: false,
            };
        }

        let inv_lu2 = kernel_inv_var();
        let w_len = bundle.records.len();
        let mut piv_sw = [0_u8; 16];
        let mut piv_u = [0.0_f64; 16];
        let mut switch_wire_indices = Vec::new();
        for ax in axes {
            match ax.kind {
                AxisKind::Range { u_pivot_norm, .. } => piv_u[ax.wire_ctrl_idx] = u_pivot_norm,
                AxisKind::Switch { pivot_opt, .. } => {
                    piv_sw[ax.wire_ctrl_idx] = pivot_opt;
                    switch_wire_indices.push(ax.wire_ctrl_idx);
                }
            }
        }

        let mut k_piv = Vec::with_capacity(w_len);
        let mut k_piv_m_tot = Vec::with_capacity(w_len);
        let mut k_piv_m_nl = Vec::with_capacity(w_len);
        let mut k_piv_cusp = Vec::with_capacity(w_len);
        let mut min_m_tot = f64::INFINITY;
        let mut max_m_tot = 0.0_f64;
        for rec in &bundle.records {
            let k0 = gauss_hamming_kernel(axes, &piv_sw, &piv_u, &rec.switch_opts, &rec.u_norm);
            let kp = rec.density_weight * k0;
            k_piv.push(kp);
            k_piv_m_tot.push(kp * rec.m_tot);
            k_piv_m_nl.push(kp * rec.m_nl);
            k_piv_cusp.push(kp * rec.e_fit_sq);
            min_m_tot = min_m_tot.min(rec.m_tot);
            max_m_tot = max_m_tot.max(rec.m_tot);
        }
        let uniform_m_tot = !bundle.has_any_cusp
            && bundle.all_nl_equal_tot
            && max_m_tot > 1.0e-9
            && (max_m_tot - min_m_tot) <= 1.0e-12 * max_m_tot;

        let mut observed_sw_strata: Vec<(u64, [u8; 16])> = Vec::new();
        if !switch_wire_indices.is_empty() {
            let mut seen_keys = std::collections::BTreeSet::new();
            for rec in &bundle.records {
                let k = pack_switch_stratum_key(&switch_wire_indices, &rec.switch_opts);
                if seen_keys.insert(k) {
                    observed_sw_strata.push((k, rec.switch_opts));
                }
            }
        }

        let mut axis_ratios = Vec::with_capacity(axes.len());
        let mut no_switch_rail_gates = Vec::with_capacity(axes.len());
        let mut switch_rail_gates = BTreeMap::new();

        for (ax_idx, ax) in axes.iter().enumerate() {
            let wi = ax.wire_ctrl_idx;
            let mut entries: Vec<(u64, Vec<f64>)> = Vec::new();
            let mut ns_gates: Vec<(u64, f64, f64)> = Vec::new();
            for &phys_val in &grid_levels_by_axis[ax_idx] {
                let key = level_bits_key(phys_val);
                if entries.iter().any(|&(k, _)| k == key) {
                    continue;
                }
                let mut ratios = Vec::with_capacity(w_len);
                match ax.kind {
                    AxisKind::Range {
                        safe_min,
                        safe_max,
                        u_pivot_norm,
                        ..
                    } => {
                        let u_cand = phys_to_u_norm(phys_val, safe_min, safe_max);
                        for rec in &bundle.records {
                            let d_c = u_cand - rec.u_norm[wi];
                            let d_p = u_pivot_norm - rec.u_norm[wi];
                            ratios.push((-(d_c * d_c - d_p * d_p) * inv_lu2).exp());
                        }
                        if switch_wire_indices.is_empty() {
                            let (rt, rn) =
                                compute_axis_rail_gate(ax, phys_val, &[], &piv_sw, bundle);
                            ns_gates.push((key, rt, rn));
                        } else {
                            for &(sw_key, ref sw_arr) in &observed_sw_strata {
                                let (rt, rn) = compute_axis_rail_gate(
                                    ax,
                                    phys_val,
                                    &switch_wire_indices,
                                    sw_arr,
                                    bundle,
                                );
                                switch_rail_gates.insert((ax_idx, sw_key, key), (rt, rn));
                            }
                        }
                    }
                    AxisKind::Switch { pivot_opt, .. } => {
                        let sw_cand = decode_switch_opt(phys_val);
                        for rec in &bundle.records {
                            let h_c = f64::from(u8::from(sw_cand != rec.switch_opts[wi]));
                            let h_p = f64::from(u8::from(pivot_opt != rec.switch_opts[wi]));
                            ratios.push((-PAFA_KERNEL_GAMMA_S * (h_c - h_p)).exp());
                        }
                    }
                }
                entries.push((key, ratios));
            }
            axis_ratios.push(entries);
            no_switch_rail_gates.push(ns_gates);
        }

        let all_unit_rail_gates = switch_wire_indices.is_empty()
            && no_switch_rail_gates.iter().all(|g| {
                g.iter()
                    .all(|&(_, rt, rn)| (rt - 1.0).abs() <= 1.0e-12 && (rn - 1.0).abs() <= 1.0e-12)
            });

        Self {
            k_piv,
            k_piv_m_tot,
            k_piv_m_nl,
            k_piv_cusp,
            axis_ratios,
            no_switch_rail_gates,
            switch_rail_gates,
            switch_wire_indices,
            mean_m_tot: bundle.mean_m_tot,
            mean_m_nl: bundle.mean_m_nl,
            has_any_cusp: bundle.has_any_cusp,
            all_nl_equal_tot: bundle.all_nl_equal_tot,
            uniform_m_tot,
            all_unit_rail_gates,
            closed_loop: true,
        }
    }

    #[inline]
    fn accumulate_1(&self, r0: &[f64]) -> (f64, f64, f64, f64) {
        let (mut ks, mut tn, mut nn, mut cn) = (0.0, 0.0, 0.0, 0.0);
        let w_len = self.k_piv.len();
        if !self.has_any_cusp && self.all_nl_equal_tot {
            for w in 0..w_len {
                let rw = r0[w];
                ks += self.k_piv[w] * rw;
                tn += self.k_piv_m_tot[w] * rw;
            }
            return (ks, tn, tn, 0.0);
        }
        for w in 0..w_len {
            let rw = r0[w];
            ks += self.k_piv[w] * rw;
            tn += self.k_piv_m_tot[w] * rw;
            nn += self.k_piv_m_nl[w] * rw;
            cn += self.k_piv_cusp[w] * rw;
        }
        (ks, tn, nn, cn)
    }

    #[inline]
    fn accumulate_2(&self, r0: &[f64], r1: &[f64]) -> (f64, f64, f64, f64) {
        let (mut ks, mut tn, mut nn, mut cn) = (0.0, 0.0, 0.0, 0.0);
        let w_len = self.k_piv.len();
        if !self.has_any_cusp && self.all_nl_equal_tot {
            for w in 0..w_len {
                let rw = r0[w] * r1[w];
                ks += self.k_piv[w] * rw;
                tn += self.k_piv_m_tot[w] * rw;
            }
            return (ks, tn, tn, 0.0);
        }
        for w in 0..w_len {
            let rw = r0[w] * r1[w];
            ks += self.k_piv[w] * rw;
            tn += self.k_piv_m_tot[w] * rw;
            nn += self.k_piv_m_nl[w] * rw;
            cn += self.k_piv_cusp[w] * rw;
        }
        (ks, tn, nn, cn)
    }

    #[inline]
    fn accumulate_3(&self, r0: &[f64], r1: &[f64], r2: &[f64]) -> (f64, f64, f64, f64) {
        let (mut ks, mut tn, mut nn, mut cn) = (0.0, 0.0, 0.0, 0.0);
        let w_len = self.k_piv.len();
        if !self.has_any_cusp && self.all_nl_equal_tot {
            for w in 0..w_len {
                let rw = r0[w] * r1[w] * r2[w];
                ks += self.k_piv[w] * rw;
                tn += self.k_piv_m_tot[w] * rw;
            }
            return (ks, tn, tn, 0.0);
        }
        for w in 0..w_len {
            let rw = r0[w] * r1[w] * r2[w];
            ks += self.k_piv[w] * rw;
            tn += self.k_piv_m_tot[w] * rw;
            nn += self.k_piv_m_nl[w] * rw;
            cn += self.k_piv_cusp[w] * rw;
        }
        (ks, tn, nn, cn)
    }

    /// Evaluates `(s_aud_prim, s_aud_pot, cusp_ratio)` at a candidate with displaced axes
    /// `moved_phys = &[(ax_idx, phys_val)]`.
    #[inline]
    pub(in super::super) fn eval_candidate_static(
        &self,
        axes: &[VaryingAxis],
        bundle: &GrasMetricsBundle,
        moved_phys: &[(usize, f64)],
        cand_sw: &[u8; 16],
    ) -> (f64, f64, f64) {
        if !self.closed_loop {
            return (1.0, 1.0, 0.0);
        }
        if self.uniform_m_tot && self.all_unit_rail_gates {
            let mut all_on_grid = true;
            for &(ax_idx, phys_val) in moved_phys {
                let key = level_bits_key(phys_val);
                if !self.no_switch_rail_gates[ax_idx]
                    .iter()
                    .any(|&(k, _, _)| k == key)
                {
                    all_on_grid = false;
                    break;
                }
            }
            if all_on_grid {
                return (1.0, 1.0, 0.0);
            }
        }

        let w_len = self.k_piv.len();
        let mut ratio_slices: [&[f64]; 4] = [&[]; 4];
        let mut n_fast = 0_usize;
        let mut extra_slices: Vec<&[f64]> = Vec::new();
        let mut fallback_ratios: Vec<Vec<f64>> = Vec::new();

        for &(ax_idx, phys_val) in moved_phys {
            let key = level_bits_key(phys_val);
            if let Some((_, sl)) = self.axis_ratios[ax_idx].iter().find(|&(k, _)| *k == key) {
                if n_fast < 4 {
                    ratio_slices[n_fast] = sl.as_slice();
                    n_fast += 1;
                } else {
                    extra_slices.push(sl.as_slice());
                }
            } else {
                let inv_lu2 = kernel_inv_var();
                let ax = &axes[ax_idx];
                let wi = ax.wire_ctrl_idx;
                let mut v = Vec::with_capacity(w_len);
                match ax.kind {
                    AxisKind::Range {
                        safe_min,
                        safe_max,
                        u_pivot_norm,
                        ..
                    } => {
                        let u_cand = phys_to_u_norm(phys_val, safe_min, safe_max);
                        for rec in &bundle.records {
                            let d_c = u_cand - rec.u_norm[wi];
                            let d_p = u_pivot_norm - rec.u_norm[wi];
                            v.push((-(d_c * d_c - d_p * d_p) * inv_lu2).exp());
                        }
                    }
                    AxisKind::Switch { pivot_opt, .. } => {
                        let sw_cand = decode_switch_opt(phys_val);
                        for rec in &bundle.records {
                            let h_c = f64::from(u8::from(sw_cand != rec.switch_opts[wi]));
                            let h_p = f64::from(u8::from(pivot_opt != rec.switch_opts[wi]));
                            v.push((-PAFA_KERNEL_GAMMA_S * (h_c - h_p)).exp());
                        }
                    }
                }
                fallback_ratios.push(v);
            }
        }
        for v in &fallback_ratios {
            if n_fast < 4 {
                ratio_slices[n_fast] = v.as_slice();
                n_fast += 1;
            } else {
                extra_slices.push(v.as_slice());
            }
        }

        let (k_sum, tot_num, nl_num, cusp_num) = if extra_slices.is_empty() {
            match n_fast {
                0 => {
                    let (mut ks, mut tn, mut nn, mut cn) = (0.0, 0.0, 0.0, 0.0);
                    for w in 0..w_len {
                        ks += self.k_piv[w];
                        tn += self.k_piv_m_tot[w];
                        nn += self.k_piv_m_nl[w];
                        cn += self.k_piv_cusp[w];
                    }
                    (ks, tn, nn, cn)
                }
                1 => self.accumulate_1(ratio_slices[0]),
                2 => self.accumulate_2(ratio_slices[0], ratio_slices[1]),
                3 => self.accumulate_3(ratio_slices[0], ratio_slices[1], ratio_slices[2]),
                _ => {
                    let (mut ks, mut tn, mut nn, mut cn) = (0.0, 0.0, 0.0, 0.0);
                    let (r0, r1, r2, r3) = (
                        ratio_slices[0],
                        ratio_slices[1],
                        ratio_slices[2],
                        ratio_slices[3],
                    );
                    for w in 0..w_len {
                        let rw = r0[w] * r1[w] * r2[w] * r3[w];
                        ks += self.k_piv[w] * rw;
                        tn += self.k_piv_m_tot[w] * rw;
                        nn += self.k_piv_m_nl[w] * rw;
                        cn += self.k_piv_cusp[w] * rw;
                    }
                    (ks, tn, nn, cn)
                }
            }
        } else {
            let (mut ks, mut tn, mut nn, mut cn) = (0.0, 0.0, 0.0, 0.0);
            for w in 0..w_len {
                let mut rw = 1.0_f64;
                for r in ratio_slices.iter().take(n_fast) {
                    rw *= r[w];
                }
                for r in &extra_slices {
                    rw *= r[w];
                }
                ks += self.k_piv[w] * rw;
                tn += self.k_piv_m_tot[w] * rw;
                nn += self.k_piv_m_nl[w] * rw;
                cn += self.k_piv_cusp[w] * rw;
            }
            (ks, tn, nn, cn)
        };

        if k_sum <= 1.0e-300 {
            return (0.0, 0.0, 0.0);
        }

        let s_nw_tot = (tot_num / k_sum) / self.mean_m_tot.max(1.0e-9);
        let s_nw_nl = if self.all_nl_equal_tot {
            s_nw_tot
        } else if self.mean_m_nl > 1.0e-9 {
            (nl_num / k_sum) / self.mean_m_nl.max(1.0e-9)
        } else {
            s_nw_tot
        };

        let mut rail_tot = 1.0_f64;
        let mut rail_nl = 1.0_f64;
        let sw_key = if self.switch_wire_indices.is_empty() {
            0
        } else {
            pack_switch_stratum_key(&self.switch_wire_indices, cand_sw)
        };
        for &(ax_idx, phys_val) in moved_phys {
            let ax = &axes[ax_idx];
            if !matches!(ax.kind, AxisKind::Range { .. }) {
                continue;
            }
            let key = level_bits_key(phys_val);
            let (rt, rn) = if self.switch_wire_indices.is_empty() {
                if let Some(&(_, rt, rn)) = self.no_switch_rail_gates[ax_idx]
                    .iter()
                    .find(|&&(k, _, _)| k == key)
                {
                    (rt, rn)
                } else {
                    compute_axis_rail_gate(ax, phys_val, &[], cand_sw, bundle)
                }
            } else if let Some(&(rt, rn)) = self.switch_rail_gates.get(&(ax_idx, sw_key, key)) {
                (rt, rn)
            } else {
                compute_axis_rail_gate(ax, phys_val, &self.switch_wire_indices, cand_sw, bundle)
            };
            rail_tot *= rt;
            rail_nl *= rn;
        }

        let s_aud_prim = (s_nw_tot * rail_tot).max(0.0);
        let s_aud_pot = (s_nw_nl * rail_nl).max(0.0);
        let cusp_ratio = if self.has_any_cusp {
            (rail_tot * (cusp_num / k_sum)).max(0.0)
        } else {
            0.0
        };
        (s_aud_prim, s_aud_pot, cusp_ratio)
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::design::{PrimaryDesign, build_varying_axes};
    use super::super::super::{PafaControlDesc, PafaControlKind};
    use super::super::build_gras_metrics_bundle;
    use super::*;
    use crate::solver::afars::gras_capsule::{
        AfarsGrasBuildInput, AfarsGrasCapsuleWire, GRAS_FLAG_ENABLED,
    };
    use dnam_kernels::SONA_V5_MAX_STRIPS;
    use dnam_vm::bin::{AFARS_Z_HEAD_DIM, AfarsTargetId, AfarsTargetKind, StripSParam};

    #[test]
    fn test_audibility_switch_strata_and_multi_axis_fallback() {
        let mut ctrls: Vec<PafaControlDesc> = (0..5)
            .map(|i| PafaControlDesc {
                control_id: format!("k{i}"),
                wire_ctrl_idx: i,
                kind: PafaControlKind::Range {
                    safe_min: 0.0,
                    safe_max: 1.0,
                    default_val: 0.5,
                    pivot_val: 0.5,
                },
            })
            .collect();
        ctrls.push(PafaControlDesc {
            control_id: "sw".into(),
            wire_ctrl_idx: 5,
            kind: PafaControlKind::Switch {
                active_options: vec![0, 1],
                declared_option_names: vec!["lo".into(), "hi".into()],
                default_option: 0,
                pivot_option: 0,
            },
        });
        let axes = build_varying_axes(None, &ctrls).unwrap().axes;
        let tid = AfarsTargetId::encode(AfarsTargetKind::StripS {
            strip: 0,
            cell: 0,
            lane: 0,
            param: StripSParam::Log2Drive,
        })
        .unwrap();
        let b0 = [2.0_f32];
        let mut caps = Vec::new();
        for &(idx, sw_opt, u0) in &[(0_u16, 0_u8, 0.0_f32), (1, 1, 0.5), (2, 0, -1.0)] {
            let mut sw = [0_u8; 16];
            sw[5] = sw_opt;
            let mut u = [0.0_f32; 16];
            u[0] = u0;
            caps.push(
                AfarsGrasCapsuleWire::from_components(&AfarsGrasBuildInput {
                    stem_index: idx,
                    flags: GRAS_FLAG_ENABLED,
                    num_controls: 6,
                    active_tier: 0,
                    switch_opts: sw,
                    u_norm: u,
                    stem_weight: 1.0,
                    uatt_loss: 0.01,
                    board_digest: [0; 32],
                    target_ids: &[tid],
                    theta_hat_delta: &[0.2],
                    z_head_hat_per_strip: [[0.0; AFARS_Z_HEAD_DIM]; SONA_V5_MAX_STRIPS],
                    z_head_prec: [[0.0; AFARS_Z_HEAD_DIM]; SONA_V5_MAX_STRIPS],
                    hess_diag: &[4.0],
                    pullback_b_rows: &[&b0],
                })
                .unwrap(),
            );
        }
        let refs: Vec<&AfarsGrasCapsuleWire> = caps.iter().map(Box::as_ref).collect();
        let obs_poses: Vec<([u8; 16], [f64; 16], f64)> = refs
            .iter()
            .map(|c| {
                let mut u = [0.0_f64; 16];
                for i in 0..16 {
                    u[i] = f64::from(c.u_norm[i].get());
                }
                (c.switch_opts, u, c.stem_weight.get())
            })
            .collect();
        let prim = PrimaryDesign::build(&axes, &obs_poses).unwrap();
        let bundle = build_gras_metrics_bundle(&axes, None, &refs, &prim);
        let grids = vec![vec![0.0, 0.5, 1.0]; 5]
            .into_iter()
            .chain(core::iter::once(vec![0.0, 1.0]))
            .collect::<Vec<_>>();
        let tables = FastAudibilityTables::build(&axes, &grids, &bundle);
        // 0 moved axes (pivot fast path)
        let (st0, _, _) = tables.eval_candidate_static(&axes, &bundle, &[], &[0; 16]);
        assert!(st0 > 0.0);
        // 6 moved axes with off-grid range + switch -> exercises extra_slices + fallback_ratios
        let moved6 = [
            (0, 0.33),
            (1, 0.77),
            (2, 0.22),
            (3, 0.88),
            (4, 0.11),
            (5, 1.0),
        ];
        let mut sw1 = [0_u8; 16];
        sw1[5] = 1;
        let (st6, _, _) = tables.eval_candidate_static(&axes, &bundle, &moved6, &sw1);
        assert!(st6 > 0.0);
        // Unobserved switch stratum triggers live fallback rail gate lookup.
        let mut sw2 = [0_u8; 16];
        sw2[5] = 2;
        let (st_unobs, _, _) =
            tables.eval_candidate_static(&axes, &bundle, &[(0, 0.0), (5, 2.0)], &sw2);
        assert!(st_unobs >= 0.0);
    }
}
