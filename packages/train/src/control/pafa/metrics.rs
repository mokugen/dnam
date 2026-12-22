//! `PAFA` nonlinear SONA subunit partitioning (`AfarsTargetKind`), `"CTLC"` capsule sensitivity
//! extraction, operator non-commutativity heredity prior (`tau_pq^2`, `tau_pqr^2`, zero
//! control-name heuristics `REQ-1.6`), and empirical `"CTLC"` underfit cusp energy
//! (`ref[train.audit.report.prescription]`).

pub(super) mod audibility;
pub(super) mod d_inf_index;

use std::collections::BTreeMap;

use dnam_kernels::SONA_V5_MAX_STRIPS;
use dnam_vm::bin::{
    AFARS_MAX_TARGETS, AFARS_Z_HEAD_DIM, AfarsTargetId, AfarsTargetKind, ControlBusAfarsV5Wire,
    DnamBinView,
};
use dnam_vm::control::afars::eval_afars_wire_point_f32;

use crate::solver::afars::ctlc_capsule::{AfarsCtlcCapsuleWire, CTLC_MAX_RANK};

use super::design::{AxisKind, PrimaryDesign, VaryingAxis};
use super::{
    PAFA_CUSP_FLOOR_SQ, PAFA_ETA_3, PAFA_ETA_GN, PAFA_ETA_NL, PAFA_NONLINEAR_SUBUNITS,
    PAFA_SIGMA_OBS_FLOOR_SQ, PAFA_TAU_FLOOR_SQ, PAFA_TOP_TRIPLES_COUNT,
};
use audibility::gauss_hamming_kernel;

pub(super) use audibility::FastAudibilityTables;
pub(super) use d_inf_index::{MaskDInfCache, SparseDInfIndex, obs_poses_to_var_phys};

/// Returns the nonlinear causal SONA subunit index `0..22` for `kind`, or `None` for post-core
/// linear scaling (`G_di`, `Slot31`, `StripLog2Gain`, `1x T` linear reflections) (`REQ-1.6`).
#[inline]
pub(super) const fn nonlinear_subunit_of(kind: AfarsTargetKind) -> Option<usize> {
    match kind {
        AfarsTargetKind::StripL { strip, stage, .. } => {
            if strip < 8 {
                if stage <= 3 {
                    Some(strip as usize)
                } else {
                    Some(8 + strip as usize)
                }
            } else {
                None
            }
        }
        AfarsTargetKind::StripS { strip, .. }
        | AfarsTargetKind::StripD { strip, .. }
        | AfarsTargetKind::StripHighwayIntertier { strip }
        | AfarsTargetKind::StripHighwayVtReturn { strip } => {
            if strip < 8 {
                Some(strip as usize)
            } else {
                None
            }
        }
        AfarsTargetKind::OpTQuad { quad, .. } => {
            if quad < 4 {
                Some(16 + quad as usize)
            } else {
                None
            }
        }
        AfarsTargetKind::PooledQ { .. } => Some(20),
        AfarsTargetKind::PooledPPhasorRateOct
        | AfarsTargetKind::D0SenseVcaLogBias
        | AfarsTargetKind::GlobalHighwayIntertier
        | AfarsTargetKind::GlobalHighwayVtReturn
        | AfarsTargetKind::LfoRateDelta { .. }
        | AfarsTargetKind::LfoSkewDelta { .. }
        | AfarsTargetKind::DynGateCh { .. } => Some(21),
        AfarsTargetKind::StripLog2Gain { .. }
        | AfarsTargetKind::ReflTap { .. }
        | AfarsTargetKind::ReflBankGain { .. }
        | AfarsTargetKind::GlobalReflGainMod
        | AfarsTargetKind::GDi { .. }
        | AfarsTargetKind::Slot31 { .. } => None,
    }
}

const _: () = assert!(PAFA_NONLINEAR_SUBUNITS == 22);

#[inline]
const fn strips_for_tier(active_tier: u8) -> usize {
    match active_tier {
        0 => 1,
        1 => 2,
        2 => 4,
        _ => SONA_V5_MAX_STRIPS,
    }
}

/// Extracted per-record unaliased sensitivity & fit-error metrics from one `"CTLC"` capsule.
#[derive(Clone, Debug)]
pub(super) struct CtlcRecordSummary {
    pub switch_opts: [u8; 16],
    pub u_norm: [f64; 16],
    pub stem_weight: f64,
    pub density_weight: f64,
    pub m_tot: f64,
    pub m_nl: f64,
    pub e_fit_sq: f64,
}

/// Complete extracted `"CTLC"` dataset metrics and operator non-commutativity heredity priors.
#[derive(Clone, Debug)]
pub(super) struct CtlcMetricsBundle {
    pub records: Vec<CtlcRecordSummary>,
    pub mean_m_tot: f64,
    pub mean_m_nl: f64,
    pub sigma_obs_sq: f64,
    pub has_any_cusp: bool,
    pub all_nl_equal_tot: bool,
    pub pair_tau_sq: Vec<Vec<f64>>,
    pub top_triples_with_tau: Vec<(usize, usize, usize, f64)>,
}

/// Sorts enabled `"CTLC"` capsules into canonical deterministic order so summation order never
/// depends on input slice ordering.
pub(super) fn sort_enabled_ctlc<'a>(
    capsules: &[&'a AfarsCtlcCapsuleWire],
) -> Vec<&'a AfarsCtlcCapsuleWire> {
    let mut enabled: Vec<&'a AfarsCtlcCapsuleWire> = capsules
        .iter()
        .copied()
        .filter(|c| {
            let w = c.stem_weight.get();
            c.is_enabled() && w.is_finite() && w > 0.0
        })
        .collect();
    enabled.sort_by(|a, b| {
        a.stem_index
            .get()
            .cmp(&b.stem_index.get())
            .then_with(|| a.switch_opts.cmp(&b.switch_opts))
            .then_with(|| {
                for c in 0..16 {
                    let ord = a.u_norm[c].get().total_cmp(&b.u_norm[c].get());
                    if ord != core::cmp::Ordering::Equal {
                        return ord;
                    }
                }
                core::cmp::Ordering::Equal
            })
    });
    enabled
}

fn eval_wire_mapped_to_capsule(
    wire: &ControlBusAfarsV5Wire,
    tier_idx: usize,
    sw: &[u8; 16],
    u_norm_f64: &[f64; 16],
    cap_tids: &[u16],
    wire_slot_by_tid: &BTreeMap<u16, usize>,
) -> (Vec<f64>, [f64; AFARS_Z_HEAD_DIM]) {
    let mut u_f32 = [0.0_f32; 16];
    for i in 0..16 {
        u_f32[i] = u_norm_f64[i] as f32;
    }
    let (wt, wz) = eval_afars_wire_point_f32(wire, tier_idx, sw, &u_f32, &[0.0; 8], &[0.0; 4]);
    let mut mapped_t = vec![0.0_f64; cap_tids.len()];
    for (i, &tid) in cap_tids.iter().enumerate() {
        if let Some(&wslot) = wire_slot_by_tid.get(&tid) {
            mapped_t[i] = f64::from(wt[wslot]);
        }
    }
    let mut mapped_z = [0.0_f64; AFARS_Z_HEAD_DIM];
    for m in 0..AFARS_Z_HEAD_DIM {
        mapped_z[m] = f64::from(wz[m]);
    }
    (mapped_t, mapped_z)
}

fn extract_control_1d_excursions(
    axes: &[VaryingAxis],
    view: Option<&DnamBinView<'_>>,
    cap_tids: &[u16],
    wire_slot_by_tid: &BTreeMap<u16, usize>,
    enabled_caps: &[&AfarsCtlcCapsuleWire],
    primary: &PrimaryDesign,
) -> Vec<Vec<f64>> {
    let p_var = axes.len();
    let d = cap_tids.len();
    let total_dim = d + AFARS_Z_HEAD_DIM;
    let mut delta_by_axis = vec![vec![0.0_f64; total_dim]; p_var];

    let mut wire_has_signal = false;
    if let Some(v) = view
        && v.arena0.control_bus.is_active()
    {
        let wire = &v.arena0.control_bus;
        let tier_idx = v.retained_tier.index();
        let mut piv_sw = [0_u8; 16];
        let mut piv_u = [0.0_f64; 16];
        for ax in axes {
            match ax.kind {
                AxisKind::Range { u_pivot_norm, .. } => piv_u[ax.wire_ctrl_idx] = u_pivot_norm,
                AxisKind::Switch { pivot_opt, .. } => piv_sw[ax.wire_ctrl_idx] = pivot_opt,
            }
        }
        let (piv_t, piv_z) = eval_wire_mapped_to_capsule(
            wire,
            tier_idx,
            &piv_sw,
            &piv_u,
            cap_tids,
            wire_slot_by_tid,
        );
        for (ax_idx, ax) in axes.iter().enumerate() {
            match &ax.kind {
                AxisKind::Range { .. } => {
                    for &u_val in &[-1.0_f64, -0.5, 0.0, 0.5, 1.0] {
                        let mut u = piv_u;
                        u[ax.wire_ctrl_idx] = u_val;
                        let (t, z) = eval_wire_mapped_to_capsule(
                            wire,
                            tier_idx,
                            &piv_sw,
                            &u,
                            cap_tids,
                            wire_slot_by_tid,
                        );
                        for i in 0..d {
                            let diff = (t[i] - piv_t[i]).abs();
                            delta_by_axis[ax_idx][i] = delta_by_axis[ax_idx][i].max(diff);
                            if diff > 1.0e-7 {
                                wire_has_signal = true;
                            }
                        }
                        for m in 0..AFARS_Z_HEAD_DIM {
                            let diff = (z[m] - piv_z[m]).abs();
                            delta_by_axis[ax_idx][d + m] = delta_by_axis[ax_idx][d + m].max(diff);
                            if diff > 1.0e-7 {
                                wire_has_signal = true;
                            }
                        }
                    }
                }
                AxisKind::Switch {
                    sorted_active_opts, ..
                } => {
                    for &opt in sorted_active_opts {
                        let mut sw = piv_sw;
                        sw[ax.wire_ctrl_idx] = opt;
                        let (t, z) = eval_wire_mapped_to_capsule(
                            wire,
                            tier_idx,
                            &sw,
                            &piv_u,
                            cap_tids,
                            wire_slot_by_tid,
                        );
                        for i in 0..d {
                            let diff = (t[i] - piv_t[i]).abs();
                            delta_by_axis[ax_idx][i] = delta_by_axis[ax_idx][i].max(diff);
                            if diff > 1.0e-7 {
                                wire_has_signal = true;
                            }
                        }
                        for m in 0..AFARS_Z_HEAD_DIM {
                            let diff = (z[m] - piv_z[m]).abs();
                            delta_by_axis[ax_idx][d + m] = delta_by_axis[ax_idx][d + m].max(diff);
                            if diff > 1.0e-7 {
                                wire_has_signal = true;
                            }
                        }
                    }
                }
            }
        }
    }

    if wire_has_signal || enabled_caps.is_empty() {
        return delta_by_axis;
    }

    // Fallback: Helmert main-effect regression directly on `"CTLC"` `theta_hat_delta` + `z_head`.
    let m = primary.total_cols;
    for j in 0..total_dim {
        let mut rhs = vec![0.0_f64; m];
        let mut any_nz = false;
        for (w, &cap) in enabled_caps.iter().enumerate() {
            let pi = primary.obs_pi_weights[w];
            if pi <= 0.0 {
                continue;
            }
            let y = if j < d {
                if j < usize::from(cap.num_coords) {
                    cap.theta_hat_delta[j].get()
                } else {
                    0.0
                }
            } else {
                f64::from(cap.z_head_hat_per_strip[0][j - d].get())
            };
            if y.abs() > 1.0e-12 {
                any_nz = true;
                let psi_w = &primary.obs_psi_rows[w];
                let sy = pi * y;
                for c in 0..m {
                    rhs[c] += sy * psi_w[c];
                }
            }
        }
        if !any_nz {
            continue;
        }
        let mut beta = vec![0.0_f64; m];
        for r in 0..m {
            let off = r * m;
            let mut dot = 0.0_f64;
            for c in 0..m {
                dot += primary.p_prim_inv[off + c] * rhs[c];
            }
            beta[r] = dot;
        }
        for (ax_idx, blk) in primary.blocks.iter().enumerate() {
            if blk.col_count == 0 {
                continue;
            }
            let mut v_min = f64::INFINITY;
            let mut v_max = f64::NEG_INFINITY;
            for h_row in &blk.helmert {
                let mut val = 0.0_f64;
                for c in 0..blk.col_count {
                    val += h_row[c] * beta[blk.col_start + c];
                }
                v_min = v_min.min(val);
                v_max = v_max.max(val);
            }
            if v_max > v_min {
                delta_by_axis[ax_idx][j] = 0.5 * (v_max - v_min);
            }
        }
    }
    delta_by_axis
}

/// Builds the complete `CtlcMetricsBundle` from enabled `"CTLC"` capsules (or open-loop isotropic
/// priors when `enabled_caps.is_empty()`).
pub(super) fn build_ctlc_metrics_bundle(
    axes: &[VaryingAxis],
    view: Option<&DnamBinView<'_>>,
    enabled_caps: &[&AfarsCtlcCapsuleWire],
    primary: &PrimaryDesign,
) -> CtlcMetricsBundle {
    let p_var = axes.len();
    if enabled_caps.is_empty() {
        let mut pair_tau_sq = vec![vec![1.0_f64; p_var]; p_var];
        for (i, row) in pair_tau_sq.iter_mut().enumerate() {
            row[i] = 0.0;
        }
        let range_axes: Vec<usize> = axes
            .iter()
            .enumerate()
            .filter_map(|(i, a)| matches!(a.kind, AxisKind::Range { .. }).then_some(i))
            .collect();
        let mut triples = Vec::new();
        'outer: for i in 0..range_axes.len() {
            for j in (i + 1)..range_axes.len() {
                for k in (j + 1)..range_axes.len() {
                    triples.push((range_axes[i], range_axes[j], range_axes[k], PAFA_ETA_3));
                    if triples.len() >= PAFA_TOP_TRIPLES_COUNT {
                        break 'outer;
                    }
                }
            }
        }
        return CtlcMetricsBundle {
            records: Vec::new(),
            mean_m_tot: 1.0,
            mean_m_nl: 1.0,
            sigma_obs_sq: PAFA_SIGMA_OBS_FLOOR_SQ,
            has_any_cusp: false,
            all_nl_equal_tot: true,
            pair_tau_sq,
            top_triples_with_tau: triples,
        };
    }

    let first = enabled_caps[0];
    let n_coords = usize::from(first.num_coords).min(AFARS_MAX_TARGETS);
    let cap_tids: Vec<u16> = (0..n_coords).map(|i| first.target_ids[i].get()).collect();
    let target_subunits: Vec<Option<usize>> = cap_tids
        .iter()
        .map(|&raw| AfarsTargetId(raw).decode().and_then(nonlinear_subunit_of))
        .collect();

    let mut wire_slot_by_tid: BTreeMap<u16, usize> = BTreeMap::new();
    let active_wire = view.and_then(|v| {
        if v.arena0.control_bus.is_active() {
            let nt = usize::from(v.arena0.control_bus.hdr.num_targets).min(AFARS_MAX_TARGETS);
            for slot in 0..nt {
                wire_slot_by_tid.insert(v.arena0.control_bus.target_ids[slot].get(), slot);
            }
            Some((&v.arena0.control_bus, v.retained_tier.index()))
        } else {
            None
        }
    });

    let total_dim = n_coords + AFARS_Z_HEAD_DIM;
    let mut mean_m_vec = vec![0.0_f64; total_dim];
    let mut records = Vec::with_capacity(enabled_caps.len());
    let mut sum_m_tot = 0.0_f64;
    let mut sum_m_nl = 0.0_f64;
    let mut sum_e_fit_sq = 0.0_f64;
    let mut has_any_cusp = false;
    let mut all_nl_equal_tot = true;

    for &cap in enabled_caps {
        let nc = usize::from(cap.num_coords).min(n_coords);
        let rank_r = usize::from(cap.rank_r).min(CTLC_MAX_RANK);
        let s_tier = strips_for_tier(cap.active_tier);
        let mut u_norm = [0.0_f64; 16];
        for c in 0..16 {
            u_norm[c] = f64::from(cap.u_norm[c].get());
        }

        let mut m_tot = 0.0_f64;
        let mut m_nl = 0.0_f64;
        for i in 0..nc {
            let d_wi = cap.hess_diag[i].get().max(0.0);
            let mut b2 = 0.0_f64;
            for r in 0..rank_r {
                let bv = f64::from(cap.pullback_b_factors[r][i].get());
                b2 += bv * bv;
            }
            let m_wi = d_wi.max(b2);
            mean_m_vec[i] += m_wi;
            m_tot += m_wi;
            if target_subunits[i].is_some() {
                m_nl += m_wi;
            }
        }
        for h in 0..AFARS_Z_HEAD_DIM {
            let mut pz = 0.0_f64;
            for s in 0..s_tier {
                pz += f64::from(cap.z_head_prec[s][h].get()).max(0.0);
            }
            mean_m_vec[n_coords + h] += pz;
            m_tot += pz;
        }

        let e_fit_sq = if let Some((wire, tier_idx)) = active_wire {
            let (pred_t, pred_z) = eval_wire_mapped_to_capsule(
                wire,
                tier_idx,
                &cap.switch_opts,
                &u_norm,
                &cap_tids[..nc],
                &wire_slot_by_tid,
            );
            let mut delta_t = vec![0.0_f64; nc];
            for i in 0..nc {
                delta_t[i] = pred_t[i] - cap.theta_hat_delta[i].get();
            }
            let mut e_uatt = cap.pullback_quadratic_energy(&delta_t);
            let mut z_e = 0.0_f64;
            for h in 0..AFARS_Z_HEAD_DIM {
                let dz = pred_z[h] - f64::from(cap.z_head_hat_per_strip[0][h].get());
                let zp = f64::from(cap.z_head_prec[0][h].get()).max(0.0);
                z_e += zp * dz * dz;
            }
            e_uatt += 0.5 * z_e;
            (2.0 * e_uatt - PAFA_CUSP_FLOOR_SQ).max(0.0)
        } else {
            0.0
        };

        if e_fit_sq > 0.0 {
            has_any_cusp = true;
        }
        if (m_tot - m_nl).abs() > 1.0e-12 {
            all_nl_equal_tot = false;
        }
        sum_m_tot += m_tot;
        sum_m_nl += m_nl;
        sum_e_fit_sq += e_fit_sq;
        records.push(CtlcRecordSummary {
            switch_opts: cap.switch_opts,
            u_norm,
            stem_weight: cap.stem_weight.get(),
            density_weight: cap.stem_weight.get(),
            m_tot,
            m_nl,
            e_fit_sq,
        });
    }

    let w_f = records.len() as f64;
    for v in &mut mean_m_vec {
        *v /= w_f;
    }
    let mean_m_tot = sum_m_tot / w_f;
    let mean_m_nl = sum_m_nl / w_f;
    let mean_e_fit_sq = sum_e_fit_sq / w_f;
    let sigma_obs_sq = PAFA_SIGMA_OBS_FLOOR_SQ + 0.25 * mean_e_fit_sq.min(4.0);

    // Density-debias NW record weights using symmetric upper-triangle kernel evaluation (2x fewer exp()).
    let mut densities = vec![0.0_f64; records.len()];
    for i in 0..records.len() {
        densities[i] += records[i].stem_weight;
        for j in (i + 1)..records.len() {
            let k_ij = gauss_hamming_kernel(
                axes,
                &records[i].switch_opts,
                &records[i].u_norm,
                &records[j].switch_opts,
                &records[j].u_norm,
            );
            densities[i] += records[j].stem_weight * k_ij;
            densities[j] += records[i].stem_weight * k_ij;
        }
    }
    for (rec, rho) in records.iter_mut().zip(densities) {
        rec.density_weight = rec.stem_weight / rho.max(1.0e-12);
    }

    // Operator non-commutativity heredity prior `tau_pq^2`, `tau_pqr^2` (`0` control-name rules).
    let delta_by_axis = extract_control_1d_excursions(
        axes,
        view,
        &cap_tids,
        &wire_slot_by_tid,
        enabled_caps,
        primary,
    );

    let mut subunit_energy = vec![[0.0_f64; PAFA_NONLINEAR_SUBUNITS]; p_var];
    for p in 0..p_var {
        for i in 0..n_coords {
            if let Some(sub) = target_subunits[i] {
                let d_pi = delta_by_axis[p][i];
                subunit_energy[p][sub] += mean_m_vec[i] * d_pi * d_pi;
            }
        }
    }

    let mut g_pw: Vec<Vec<[f64; CTLC_MAX_RANK]>> =
        vec![vec![[0.0_f64; CTLC_MAX_RANK]; records.len()]; p_var];
    let mut cap_ranks = Vec::with_capacity(enabled_caps.len());
    for (w, &cap) in enabled_caps.iter().enumerate() {
        let nc = usize::from(cap.num_coords).min(n_coords);
        let rank_r = usize::from(cap.rank_r).min(CTLC_MAX_RANK);
        cap_ranks.push(rank_r);
        for r in 0..rank_r {
            let b_row = &cap.pullback_b_factors[r];
            for p in 0..p_var {
                let dp = &delta_by_axis[p];
                let mut dot = 0.0_f64;
                for i in 0..nc {
                    let dpi = dp[i];
                    if dpi != 0.0 {
                        dot += f64::from(b_row[i].get()) * dpi;
                    }
                }
                g_pw[p][w][r] = dot;
            }
        }
    }

    let mut pair_tau_sq = vec![vec![0.0_f64; p_var]; p_var];
    for p in 0..p_var {
        for q in (p + 1)..p_var {
            let mut nl_sum = 0.0_f64;
            for u in 0..PAFA_NONLINEAR_SUBUNITS {
                let prod = subunit_energy[p][u] * subunit_energy[q][u];
                if prod > 0.0 {
                    nl_sum += prod.sqrt();
                }
            }
            let mut gn_sum = 0.0_f64;
            for (w, &rank_r) in cap_ranks.iter().enumerate() {
                let mut dot = 0.0_f64;
                for r in 0..rank_r {
                    dot += g_pw[p][w][r] * g_pw[q][w][r];
                }
                gn_sum += dot.abs();
            }
            let tau_pq = (PAFA_ETA_NL * nl_sum + PAFA_ETA_GN * (gn_sum / w_f) + PAFA_TAU_FLOOR_SQ)
                .min(1.0e6);
            pair_tau_sq[p][q] = tau_pq;
            pair_tau_sq[q][p] = tau_pq;
        }
    }

    let range_axes: Vec<usize> = axes
        .iter()
        .enumerate()
        .filter_map(|(i, a)| matches!(a.kind, AxisKind::Range { .. }).then_some(i))
        .collect();
    let mut scored_triples: Vec<(usize, usize, usize, f64)> = Vec::new();
    for i in 0..range_axes.len() {
        let a = range_axes[i];
        for j in (i + 1)..range_axes.len() {
            let b = range_axes[j];
            for &c in &range_axes[(j + 1)..] {
                let prod = pair_tau_sq[a][b] * pair_tau_sq[b][c] * pair_tau_sq[a][c];
                let tau_3 = PAFA_ETA_3 * prod.cbrt();
                scored_triples.push((a, b, c, tau_3));
            }
        }
    }
    scored_triples.sort_by(|x, y| {
        y.3.total_cmp(&x.3)
            .then_with(|| (x.0, x.1, x.2).cmp(&(y.0, y.1, y.2)))
    });
    scored_triples.truncate(PAFA_TOP_TRIPLES_COUNT);

    CtlcMetricsBundle {
        records,
        mean_m_tot,
        mean_m_nl,
        sigma_obs_sq,
        has_any_cusp,
        all_nl_equal_tot,
        pair_tau_sq,
        top_triples_with_tau: scored_triples,
    }
}

#[cfg(test)]
mod tests {
    use dnam_vm::bin::{
        OpTQuadParam, PooledQParam, ReflTapParam, StripDParam, StripLParam, StripSParam,
    };

    use crate::solver::afars::ctlc_capsule::{AfarsCtlcBuildInput, CTLC_FLAG_ENABLED};

    use super::super::design::build_varying_axes;
    use super::super::{PafaControlDesc, PafaControlKind};
    use super::*;

    #[test]
    fn test_nonlinear_subunit_partition_separates_core_from_linear_readout() {
        assert_eq!(
            nonlinear_subunit_of(AfarsTargetKind::StripS {
                strip: 0,
                cell: 0,
                lane: 0,
                param: StripSParam::Log2Drive,
            }),
            Some(0)
        );
        assert_eq!(
            nonlinear_subunit_of(AfarsTargetKind::StripD {
                strip: 0,
                cell: 1,
                lane: 0,
                param: StripDParam::BDyn,
            }),
            Some(0)
        );
        assert_eq!(
            nonlinear_subunit_of(AfarsTargetKind::StripL {
                strip: 0,
                stage: 4,
                lane: 0,
                param: StripLParam::Log2Fc,
            }),
            Some(8)
        );
        assert_eq!(
            nonlinear_subunit_of(AfarsTargetKind::OpTQuad {
                quad: 2,
                param: OpTQuadParam::DelayOct,
            }),
            Some(18)
        );
        assert_eq!(
            nonlinear_subunit_of(AfarsTargetKind::PooledQ {
                param: PooledQParam::BetaQ,
            }),
            Some(20)
        );
        assert_eq!(
            nonlinear_subunit_of(AfarsTargetKind::PooledPPhasorRateOct),
            Some(21)
        );
        assert_eq!(nonlinear_subunit_of(AfarsTargetKind::GDi { ch: 0 }), None);
        assert_eq!(
            nonlinear_subunit_of(AfarsTargetKind::Slot31 { ch: 0 }),
            None
        );
        assert_eq!(
            nonlinear_subunit_of(AfarsTargetKind::StripLog2Gain { strip: 0 }),
            None
        );
        assert_eq!(
            nonlinear_subunit_of(AfarsTargetKind::ReflTap {
                bank: 0,
                tap: 0,
                param: ReflTapParam::GainL,
            }),
            None
        );
    }

    #[test]
    fn test_heredity_prior_ranks_shared_strip_nonlinear_above_linear_trim() {
        let tids = [
            AfarsTargetId::encode(AfarsTargetKind::StripL {
                strip: 0,
                stage: 0,
                lane: 0,
                param: StripLParam::Log2Fc,
            })
            .unwrap(),
            AfarsTargetId::encode(AfarsTargetKind::StripS {
                strip: 0,
                cell: 0,
                lane: 0,
                param: StripSParam::Log2Drive,
            })
            .unwrap(),
            AfarsTargetId::encode(AfarsTargetKind::Slot31 { ch: 0 }).unwrap(),
        ];
        let mk_cap = |idx: u16, u0: f32, u1: f32, u2: f32| {
            let mut u = [0.0_f32; 16];
            u[0] = u0;
            u[1] = u1;
            u[2] = u2;
            let th = [f64::from(u1), f64::from(u0), f64::from(u2)];
            let b0 = [2.0_f32, 2.0, 0.2];
            AfarsCtlcCapsuleWire::from_components(&AfarsCtlcBuildInput {
                stem_index: idx,
                flags: CTLC_FLAG_ENABLED,
                num_controls: 3,
                active_tier: 0,
                switch_opts: [0; 16],
                u_norm: u,
                stem_weight: 1.0,
                uatt_loss: 0.01,
                board_digest: [0; 32],
                target_ids: &tids,
                theta_hat_delta: &th,
                z_head_hat_per_strip: [[0.0; AFARS_Z_HEAD_DIM]; SONA_V5_MAX_STRIPS],
                z_head_prec: [[0.0; AFARS_Z_HEAD_DIM]; SONA_V5_MAX_STRIPS],
                hess_diag: &[16.0, 16.0, 16.0],
                pullback_b_rows: &[&b0],
            })
            .unwrap()
        };

        let caps = [
            mk_cap(0, 0.0, 0.0, 0.0),
            mk_cap(1, -1.0, 0.0, 0.0),
            mk_cap(2, 1.0, 0.0, 0.0),
            mk_cap(3, 0.0, -1.0, 0.0),
            mk_cap(4, 0.0, 1.0, 0.0),
            mk_cap(5, 0.0, 0.0, -1.0),
            mk_cap(6, 0.0, 0.0, 1.0),
        ];
        let cap_refs: Vec<&AfarsCtlcCapsuleWire> = caps.iter().map(Box::as_ref).collect();
        let ctrls: Vec<PafaControlDesc> = (0..3)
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
        let axes = build_varying_axes(None, &ctrls).unwrap().axes;
        let obs_poses: Vec<([u8; 16], [f64; 16], f64)> = cap_refs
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
        let bundle = build_ctlc_metrics_bundle(&axes, None, &cap_refs, &prim);
        assert!(bundle.pair_tau_sq[0][1] > 4.0 * bundle.pair_tau_sq[0][2]);
    }

    #[test]
    fn test_target_subunit_classification_and_tier_strip_counts() {
        assert_eq!(strips_for_tier(0), 1);
        assert_eq!(strips_for_tier(1), 2);
        assert_eq!(strips_for_tier(2), 4);
        assert_eq!(strips_for_tier(3), SONA_V5_MAX_STRIPS);

        assert_eq!(
            nonlinear_subunit_of(AfarsTargetKind::StripL {
                strip: 1,
                stage: 4,
                lane: 0,
                param: dnam_vm::bin::StripLParam::K,
            }),
            Some(9)
        );
        assert_eq!(
            nonlinear_subunit_of(AfarsTargetKind::OpTQuad {
                quad: 2,
                param: dnam_vm::bin::OpTQuadParam::DelayOct,
            }),
            Some(18)
        );
        assert_eq!(
            nonlinear_subunit_of(AfarsTargetKind::PooledQ {
                param: dnam_vm::bin::PooledQParam::GammaBc,
            }),
            Some(20)
        );
        assert_eq!(
            nonlinear_subunit_of(AfarsTargetKind::PooledPPhasorRateOct),
            Some(21)
        );
        assert_eq!(nonlinear_subunit_of(AfarsTargetKind::GDi { ch: 0 }), None);
        assert_eq!(
            nonlinear_subunit_of(AfarsTargetKind::StripL {
                strip: 9,
                stage: 0,
                lane: 0,
                param: dnam_vm::bin::StripLParam::K,
            }),
            None
        );
        assert_eq!(
            nonlinear_subunit_of(AfarsTargetKind::StripS {
                strip: 9,
                cell: 0,
                lane: 0,
                param: StripSParam::Log2Drive,
            }),
            None
        );
        assert_eq!(
            nonlinear_subunit_of(AfarsTargetKind::OpTQuad {
                quad: 5,
                param: dnam_vm::bin::OpTQuadParam::DelayOct,
            }),
            None
        );
    }
}
