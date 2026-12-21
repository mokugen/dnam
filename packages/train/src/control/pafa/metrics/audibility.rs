//! Factorized zero-`exp()` Riemannian Gaussian-Hamming audibility tables, precomputed per-axis
//! muted/dry-bypass rail gates, and SoA-transposed exact O(k <= 3) sparse Chebyshev distance
//! queries (`ref[train.audit.report.prescription]`).

use std::collections::BTreeMap;

use super::super::design::{
    AxisKind, VaryingAxis, decode_switch_opt, delta_axis, normalize_axis_01, phys_to_u_norm,
    u_norm_to_phys,
};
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
    axis_ratios: Vec<Vec<(u64, Vec<f64>)>>,
    no_switch_rail_gates: Vec<Vec<(u64, f64, f64)>>,
    switch_rail_gates: BTreeMap<(usize, u64, u64), (f64, f64)>,
    switch_wire_indices: Vec<usize>,
    rec_m_tot: Vec<f64>,
    rec_m_nl: Vec<f64>,
    rec_e_fit_sq: Vec<f64>,
    mean_m_tot: f64,
    mean_m_nl: f64,
    has_any_cusp: bool,
    all_nl_equal_tot: bool,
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
                axis_ratios: Vec::new(),
                no_switch_rail_gates: Vec::new(),
                switch_rail_gates: BTreeMap::new(),
                switch_wire_indices: Vec::new(),
                rec_m_tot: Vec::new(),
                rec_m_nl: Vec::new(),
                rec_e_fit_sq: Vec::new(),
                mean_m_tot: 1.0,
                mean_m_nl: 1.0,
                has_any_cusp: false,
                all_nl_equal_tot: true,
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
        let mut rec_m_tot = Vec::with_capacity(w_len);
        let mut rec_m_nl = Vec::with_capacity(w_len);
        let mut rec_e_fit_sq = Vec::with_capacity(w_len);
        for rec in &bundle.records {
            let k0 = gauss_hamming_kernel(axes, &piv_sw, &piv_u, &rec.switch_opts, &rec.u_norm);
            k_piv.push(rec.density_weight * k0);
            rec_m_tot.push(rec.m_tot);
            rec_m_nl.push(rec.m_nl);
            rec_e_fit_sq.push(rec.e_fit_sq);
        }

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

        Self {
            k_piv,
            axis_ratios,
            no_switch_rail_gates,
            switch_rail_gates,
            switch_wire_indices,
            rec_m_tot,
            rec_m_nl,
            rec_e_fit_sq,
            mean_m_tot: bundle.mean_m_tot,
            mean_m_nl: bundle.mean_m_nl,
            has_any_cusp: bundle.has_any_cusp,
            all_nl_equal_tot: bundle.all_nl_equal_tot,
            closed_loop: true,
        }
    }

    #[inline]
    fn accumulate_1(&self, r0: &[f64]) -> (f64, f64, f64, f64) {
        let (mut ks, mut tn, mut nn, mut cn) = (0.0, 0.0, 0.0, 0.0);
        let w_len = self.k_piv.len();
        if !self.has_any_cusp && self.all_nl_equal_tot {
            for w in 0..w_len {
                let kw = self.k_piv[w] * r0[w];
                ks += kw;
                tn += kw * self.rec_m_tot[w];
            }
            return (ks, tn, tn, 0.0);
        }
        for w in 0..w_len {
            let kw = self.k_piv[w] * r0[w];
            ks += kw;
            tn += kw * self.rec_m_tot[w];
            nn += kw * self.rec_m_nl[w];
            cn += kw * self.rec_e_fit_sq[w];
        }
        (ks, tn, nn, cn)
    }

    #[inline]
    fn accumulate_2(&self, r0: &[f64], r1: &[f64]) -> (f64, f64, f64, f64) {
        let (mut ks, mut tn, mut nn, mut cn) = (0.0, 0.0, 0.0, 0.0);
        let w_len = self.k_piv.len();
        if !self.has_any_cusp && self.all_nl_equal_tot {
            for w in 0..w_len {
                let kw = self.k_piv[w] * r0[w] * r1[w];
                ks += kw;
                tn += kw * self.rec_m_tot[w];
            }
            return (ks, tn, tn, 0.0);
        }
        for w in 0..w_len {
            let kw = self.k_piv[w] * r0[w] * r1[w];
            ks += kw;
            tn += kw * self.rec_m_tot[w];
            nn += kw * self.rec_m_nl[w];
            cn += kw * self.rec_e_fit_sq[w];
        }
        (ks, tn, nn, cn)
    }

    #[inline]
    fn accumulate_3(&self, r0: &[f64], r1: &[f64], r2: &[f64]) -> (f64, f64, f64, f64) {
        let (mut ks, mut tn, mut nn, mut cn) = (0.0, 0.0, 0.0, 0.0);
        let w_len = self.k_piv.len();
        if !self.has_any_cusp && self.all_nl_equal_tot {
            for w in 0..w_len {
                let kw = self.k_piv[w] * r0[w] * r1[w] * r2[w];
                ks += kw;
                tn += kw * self.rec_m_tot[w];
            }
            return (ks, tn, tn, 0.0);
        }
        for w in 0..w_len {
            let kw = self.k_piv[w] * r0[w] * r1[w] * r2[w];
            ks += kw;
            tn += kw * self.rec_m_tot[w];
            nn += kw * self.rec_m_nl[w];
            cn += kw * self.rec_e_fit_sq[w];
        }
        (ks, tn, nn, cn)
    }

    /// Evaluates `(s_aud_prim, s_aud_pot, cusp_ratio)` at a candidate with displaced axes
    /// `moved_phys = &[(ax_idx, phys_val)]`.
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
                        let kw = self.k_piv[w];
                        ks += kw;
                        tn += kw * self.rec_m_tot[w];
                        nn += kw * self.rec_m_nl[w];
                        cn += kw * self.rec_e_fit_sq[w];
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
                        let kw = self.k_piv[w] * r0[w] * r1[w] * r2[w] * r3[w];
                        ks += kw;
                        tn += kw * self.rec_m_tot[w];
                        nn += kw * self.rec_m_nl[w];
                        cn += kw * self.rec_e_fit_sq[w];
                    }
                    (ks, tn, nn, cn)
                }
            }
        } else {
            let (mut ks, mut tn, mut nn, mut cn) = (0.0, 0.0, 0.0, 0.0);
            for w in 0..w_len {
                let mut kw = self.k_piv[w];
                for r in ratio_slices.iter().take(n_fast) {
                    kw *= r[w];
                }
                for r in &extra_slices {
                    kw *= r[w];
                }
                ks += kw;
                tn += kw * self.rec_m_tot[w];
                nn += kw * self.rec_m_nl[w];
                cn += kw * self.rec_e_fit_sq[w];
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

impl SparseDInfIndex {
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
    pub(in super::super) fn min_d_inf_moved(
        &self,
        axes: &[VaryingAxis],
        cand_norm01: &[f64; 16],
        cand_sw_var: &[u8; 16],
        moved_phys: &[(usize, f64)],
        moved_mask: u16,
    ) -> f64 {
        let w_len = self.w_len;
        if w_len == 0 {
            return 1.0;
        }
        let k = moved_phys.len();

        // Fast stride-1 SoA specializations for all-range k = 1, 2, 3 (covers >99% of candidates).
        if k == 1 && self.is_range_axis[moved_phys[0].0] {
            let a0 = moved_phys[0].0;
            let v0 = cand_norm01[a0];
            let c0 = &self.col_norm01[a0];
            let mut best = f64::INFINITY;
            for w in 0..w_len {
                let d = self.unmoved_base(w, moved_mask).max((v0 - c0[w]).abs());
                if d < best {
                    best = d;
                }
            }
            return best;
        }
        if k == 2 && self.is_range_axis[moved_phys[0].0] && self.is_range_axis[moved_phys[1].0] {
            let (a0, a1) = (moved_phys[0].0, moved_phys[1].0);
            let (v0, v1) = (cand_norm01[a0], cand_norm01[a1]);
            let (c0, c1) = (&self.col_norm01[a0], &self.col_norm01[a1]);
            let mut best = f64::INFINITY;
            for w in 0..w_len {
                let d = self
                    .unmoved_base(w, moved_mask)
                    .max((v0 - c0[w]).abs())
                    .max((v1 - c1[w]).abs());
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
            let (a0, a1, a2) = (moved_phys[0].0, moved_phys[1].0, moved_phys[2].0);
            let (v0, v1, v2) = (cand_norm01[a0], cand_norm01[a1], cand_norm01[a2]);
            let (c0, c1, c2) = (
                &self.col_norm01[a0],
                &self.col_norm01[a1],
                &self.col_norm01[a2],
            );
            let mut best = f64::INFINITY;
            for w in 0..w_len {
                let d = self
                    .unmoved_base(w, moved_mask)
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
    }
}
