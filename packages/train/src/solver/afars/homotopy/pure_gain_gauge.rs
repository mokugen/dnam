//! `PureOutputGain`-first (`Slot31`) multiplicative gauge factorization and Wave-1 -> Wave-2
//! additive warm-start synthesis for hub-free homotopy (`ADR-0030`, `REQ-1.6`,
//! `ref[train.pipeline.control-projection-fit]`).

mod erb_transfer;

pub(super) use erb_transfer::extract_pure_gain_curve_from_erb_transfer;

use dnam_vm::bin::{AFARS_MAX_TARGETS, AFARS_Z_HEAD_DIM, AfarsTargetId, AfarsTargetKind};

use crate::error::TrainError;
use crate::solver::model::SonaV5ModelF64;

use super::super::router::AfarsRoutingPlan;
use super::super::stem::{AfarsControlMeta, AfarsControlStem};
use super::sweep_rollout::{SweepDynamicSummary, solve_mode_a_sweep_stem_warm_state_with_anchor};
use super::{
    AfarsHomotopyConfig, PerSettingSolveResult, expand_subset_result, routed_slots_for_moved,
};

/// Solved 1D multiplicative `Slot31` octave curve `g_pure(u)` anchored at `pivot_u[ctrl_idx]`.
#[derive(Clone, Debug)]
pub(super) struct PureGainCurve1D {
    pub(super) ctrl_idx: usize,
    pub(super) pts: Vec<(f64, [f64; 2])>,
}

impl PureGainCurve1D {
    /// Evaluates `[delta_slot31_l, delta_slot31_r]` in octaves at `u_norm` via piecewise-linear
    /// interpolation across observed canonical knots (clamped to `[-4.0, 4.0]`).
    #[must_use]
    pub(super) fn eval(&self, u_norm: f32) -> [f64; 2] {
        let n = self.pts.len();
        if n == 0 {
            return [0.0, 0.0];
        }
        let u = f64::from(u_norm);
        if n == 1 || u <= self.pts[0].0 {
            if n >= 2 && u < self.pts[0].0 {
                let (u0, g0) = self.pts[0];
                let (u1, g1) = self.pts[1];
                let h = (u1 - u0).max(1.0e-3);
                let t = (u - u0) / h;
                return [
                    (g0[0] + t * (g1[0] - g0[0])).clamp(-4.0, 4.0),
                    (g0[1] + t * (g1[1] - g0[1])).clamp(-4.0, 4.0),
                ];
            }
            return self.pts[0].1;
        }
        if u >= self.pts[n - 1].0 {
            if n >= 2 && u > self.pts[n - 1].0 {
                let (u0, g0) = self.pts[n - 2];
                let (u1, g1) = self.pts[n - 1];
                let h = (u1 - u0).max(1.0e-3);
                let t = (u - u1) / h;
                return [
                    (g1[0] + t * (g1[0] - g0[0])).clamp(-4.0, 4.0),
                    (g1[1] + t * (g1[1] - g0[1])).clamp(-4.0, 4.0),
                ];
            }
            return self.pts[n - 1].1;
        }
        for w in self.pts.windows(2) {
            if u >= w[0].0 && u <= w[1].0 {
                let h = (w[1].0 - w[0].0).max(1.0e-6);
                let t = ((u - w[0].0) / h).clamp(0.0, 1.0);
                return [
                    (w[0].1[0] + t * (w[1].1[0] - w[0].1[0])).clamp(-4.0, 4.0),
                    (w[0].1[1] + t * (w[1].1[1] - w[0].1[1])).clamp(-4.0, 4.0),
                ];
            }
        }
        [0.0, 0.0]
    }
}

/// Pure 1D continuous delta curve `delta_c(u)` anchored at `(pivot_u[c], 0, 0)` collected during
/// Wave 1 to warm-start Wave-2 multi-control stationary probes (`dopt_probe_*`) in the exact same
/// parameter gauge as the 1D sweeps.
#[derive(Clone, Debug)]
pub(super) struct OneDimAxisCurve {
    pub(super) ctrl_idx: usize,
    pub(super) pts: Vec<(f64, Vec<f64>, [f64; AFARS_Z_HEAD_DIM])>,
}

impl OneDimAxisCurve {
    /// Builds a sorted 1D curve anchored at `(pivot_u_c, 0, 0)` from pure 1D delta knot results.
    #[must_use]
    pub(super) fn from_pure_deltas(
        ctrl_idx: usize,
        pivot_u_c: f32,
        deltas: &[(f32, Vec<f64>, [f64; AFARS_Z_HEAD_DIM])],
        n_coords: usize,
    ) -> Self {
        let anchor = f64::from(pivot_u_c);
        let mut pts = Vec::with_capacity(deltas.len() + 1);
        pts.push((anchor, vec![0.0_f64; n_coords], [0.0_f64; AFARS_Z_HEAD_DIM]));
        for (u, th, zh) in deltas {
            let uf = f64::from(*u);
            if (uf - anchor).abs() > 1.0e-3 {
                pts.push((uf, th.clone(), *zh));
            }
        }
        pts.sort_by(|a, b| a.0.total_cmp(&b.0));
        Self { ctrl_idx, pts }
    }

    /// Accumulates piecewise-linearly interpolated `(delta_th, delta_z)` at `u_norm` into `(th_acc, z_acc)`.
    pub(super) fn add_eval(
        &self,
        u_norm: f32,
        th_acc: &mut [f64],
        z_acc: &mut [f64; AFARS_Z_HEAD_DIM],
    ) {
        let n = self.pts.len();
        if n == 0 {
            return;
        }
        let u = f64::from(u_norm).clamp(self.pts[0].0, self.pts[n - 1].0);
        let (i0, i1, t) = if n == 1 || u <= self.pts[0].0 {
            (0, 0, 0.0)
        } else if u >= self.pts[n - 1].0 {
            (n - 1, n - 1, 0.0)
        } else {
            let mut seg = (0, 0, 0.0);
            for idx in 0..(n - 1) {
                if u >= self.pts[idx].0 && u <= self.pts[idx + 1].0 {
                    let h = (self.pts[idx + 1].0 - self.pts[idx].0).max(1.0e-6);
                    seg = (idx, idx + 1, ((u - self.pts[idx].0) / h).clamp(0.0, 1.0));
                    break;
                }
            }
            seg
        };
        let w0 = 1.0 - t;
        let w1 = t;
        let p0 = &self.pts[i0];
        let p1 = &self.pts[i1];
        for (i, dst) in th_acc.iter_mut().enumerate() {
            let v0 = p0.1.get(i).copied().unwrap_or(0.0);
            let v1 = p1.1.get(i).copied().unwrap_or(0.0);
            *dst += w0 * v0 + w1 * v1;
        }
        for m in 0..AFARS_Z_HEAD_DIM {
            z_acc[m] += w0 * p0.2[m] + w1 * p1.2[m];
        }
    }
}

/// Synthesizes an additive Wave-2 warm-start `(pred_th, pred_z)` at `(target_sw, target_u)` by
/// summing Wave-1 1D continuous sweep curves and 1-switch stationary deltas onto `(star_theta, star_z)`,
/// keeping multi-control D-optimal probes in the exact same gauge as 1D sweeps.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub(super) fn predict_additive_multi_control_warm_start(
    target_sw: &[u8; 16],
    target_u: &[f32; 16],
    pivot_sw: &[u8; 16],
    pivot_u: &[f32; 16],
    star_theta: &[f64],
    star_z: &[f64; AFARS_Z_HEAD_DIM],
    wave1_curves: &[OneDimAxisCurve],
    stems: &[AfarsControlStem<'_>],
    solved_by_idx: &[Option<PerSettingSolveResult>],
    meta: &AfarsControlMeta,
    n_coords: usize,
) -> (Vec<f64>, [f64; AFARS_Z_HEAD_DIM]) {
    let mut pred_th = star_theta.to_vec();
    pred_th.resize(n_coords, 0.0);
    let mut pred_z = *star_z;
    let p = meta.num_controls.min(16);

    for curve in wave1_curves {
        if curve.ctrl_idx < p && (target_u[curve.ctrl_idx] - pivot_u[curve.ctrl_idx]).abs() > 1.0e-3
        {
            curve.add_eval(target_u[curve.ctrl_idx], &mut pred_th, &mut pred_z);
        }
    }
    // Add any Wave-1 1-switch deltas matching `target_sw[c] != pivot_sw[c]`.
    for c in 0..p {
        if !meta.is_switch(c) || target_sw[c] == pivot_sw[c] {
            continue;
        }
        if let Some(sw_res) = stems.iter().enumerate().find_map(|(idx, s)| {
            let res = solved_by_idx.get(idx)?.as_ref()?;
            if s.is_sweep || s.is_star_center || s.switch_opts[c] != target_sw[c] {
                return None;
            }
            let only_c = (0..p).all(|q| {
                if q == c {
                    true
                } else if meta.is_switch(q) {
                    s.switch_opts[q] == pivot_sw[q]
                } else {
                    (s.u_norm[q] - pivot_u[q]).abs() <= 1.0e-3
                }
            });
            only_c.then_some(res)
        }) {
            for (i, dst) in pred_th.iter_mut().enumerate().take(n_coords) {
                let d = sw_res.theta_hat_delta.get(i).copied().unwrap_or(0.0)
                    - star_theta.get(i).copied().unwrap_or(0.0);
                *dst += d;
            }
            for m in 0..AFARS_Z_HEAD_DIM {
                pred_z[m] += f64::from(sw_res.z_head_hat_per_strip[0][m]) - star_z[m];
            }
        }
    }
    (pred_th, pred_z)
}

/// Output of Phase-0 `PureOutputGain`-first sweep analysis & closed-form solving.
pub(super) struct Phase0PureGainOutput {
    pub(super) curves: Vec<PureGainCurve1D>,
    pub(super) wave1_axis_curves: Vec<OneDimAxisCurve>,
    pub(super) sweep_solved_early: Vec<bool>,
    pub(super) early_settings: Vec<PerSettingSolveResult>,
    pub(super) early_summaries: Vec<SweepDynamicSummary>,
}

/// Detects the single varying continuous axis of a sweep stem (returning `None` if 0 or >= 2 axes
/// vary or if any switch varies across windows).
#[must_use]
pub(super) fn detect_sweep_varying_axis(
    stem: &AfarsControlStem<'_>,
    meta: &AfarsControlMeta,
) -> Option<usize> {
    if stem.sweep_windows.len() < 2 {
        return None;
    }
    let sw0 = stem.sweep_windows[0].switch_opts;
    if stem.sweep_windows.iter().any(|w| w.switch_opts != sw0) {
        return None;
    }
    let p = meta.num_controls.min(16);
    let mut varying = None;
    for c in 0..p {
        if meta.is_switch(c) {
            continue;
        }
        let lo = stem
            .sweep_windows
            .iter()
            .map(|w| w.u_norm[c])
            .fold(f32::INFINITY, f32::min);
        let hi = stem
            .sweep_windows
            .iter()
            .map(|w| w.u_norm[c])
            .fold(f32::NEG_INFINITY, f32::max);
        if hi - lo > 1.0e-3 {
            if varying.is_some() {
                return None;
            }
            varying = Some(c);
        }
    }
    varying
}

/// Checks whether a sweep stem's non-varying companion controls and switches match the Reference
/// Pivot `(pivot_sw, pivot_u)`, treating controls already factored into `pure_curves` as matched.
#[must_use]
pub(super) fn sweep_companion_matches_pivot(
    stem: &AfarsControlStem<'_>,
    axis_c: usize,
    pivot_sw: &[u8; 16],
    pivot_u: &[f32; 16],
    meta: &AfarsControlMeta,
    pure_curves: &[PureGainCurve1D],
) -> bool {
    let Some(w0) = stem.sweep_windows.first() else {
        return false;
    };
    if (pivot_u[axis_c] - meta.default_u_norm[axis_c]).abs() > 1.0e-3 {
        return false;
    }
    let p = meta.num_controls.min(16);
    (0..p).all(|c| {
        if c == axis_c {
            true
        } else if meta.is_switch(c) {
            w0.switch_opts[c] == pivot_sw[c]
        } else {
            (w0.u_norm[c] - pivot_u[c]).abs() <= 1.0e-3
                || pure_curves.iter().any(|pc| pc.ctrl_idx == c)
        }
    })
}

/// Extracts a sorted [`PureGainCurve1D`] anchored at `(pivot_u[ctrl_idx], [0, 0])` from the
/// converged `Slot31` results of a `PureOutputGain` sweep.
#[must_use]
pub(super) fn extract_pure_gain_curve_from_results(
    ctrl_idx: usize,
    pivot_u_c: f32,
    results: &[PerSettingSolveResult],
    full_kinds: &[AfarsTargetKind],
) -> Option<PureGainCurve1D> {
    let slot0 = full_kinds
        .iter()
        .position(|k| matches!(k, AfarsTargetKind::Slot31 { ch: 0 }))?;
    let slot1 = full_kinds
        .iter()
        .position(|k| matches!(k, AfarsTargetKind::Slot31 { ch: 1 }));
    let anchor = f64::from(pivot_u_c);
    let mut pts: Vec<(f64, [f64; 2])> = Vec::with_capacity(results.len() + 1);
    pts.push((anchor, [0.0, 0.0]));
    for r in results {
        let u = f64::from(r.u_norm[ctrl_idx]);
        let g0 = r.theta_hat_delta.get(slot0).copied().unwrap_or(0.0);
        let g1 = slot1
            .and_then(|s1| r.theta_hat_delta.get(s1).copied())
            .unwrap_or(g0);
        if g0.is_finite() && g1.is_finite() {
            pts.push((u, [g0, g1]));
        }
    }
    pts.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut dedup: Vec<(f64, [f64; 2])> = Vec::with_capacity(pts.len());
    for (u, g) in pts {
        if let Some(last) = dedup.last_mut()
            && (u - last.0).abs() <= 1.0e-3
        {
            if (last.0 - anchor).abs() > 1.0e-3 {
                last.1[0] = 0.5 * (last.1[0] + g[0]);
                last.1[1] = 0.5 * (last.1[1] + g[1]);
            }
        } else {
            dedup.push((u, g));
        }
    }
    (dedup.len() >= 2).then_some(PureGainCurve1D {
        ctrl_idx,
        pts: dedup,
    })
}

/// Phase-0 orchestration: solves pivot-aligned `PureOutputGain` sweeps in exact closed form AND
/// extracts 36-ERB companion-transfer `PureGainCurve1D`s for Halton-offset `PureOutputGain`
/// sweeps (`P >= 3`, `k >= 2`) before non-pure sweeps or multi-control probes execute.
#[allow(clippy::too_many_arguments)]
pub(super) fn run_phase0_pure_gain_sweeps(
    board_model: &SonaV5ModelF64,
    stems: &[AfarsControlStem<'_>],
    sweep_idxs: &[usize],
    pivot_sw: &[u8; 16],
    pivot_u: &[f32; 16],
    star_theta: &[f64],
    star_z: &[f64; AFARS_Z_HEAD_DIM],
    meta: &AfarsControlMeta,
    routing: &AfarsRoutingPlan,
    cfg: &AfarsHomotopyConfig,
) -> Result<Phase0PureGainOutput, TrainError> {
    let n_coords = routing.target_ids.len().min(AFARS_MAX_TARGETS);
    let mut curves: Vec<PureGainCurve1D> = Vec::new();
    let mut wave1_axis_curves: Vec<OneDimAxisCurve> = Vec::new();
    let mut sweep_solved_early = vec![false; stems.len()];
    let mut early_settings: Vec<PerSettingSolveResult> = Vec::new();
    let mut early_summaries: Vec<SweepDynamicSummary> = Vec::new();

    for &sidx in sweep_idxs {
        let s = &stems[sidx];
        let Some(axis_c) = detect_sweep_varying_axis(s, meta) else {
            continue;
        };
        if !routing
            .per_ctrl_effects
            .get(axis_c)
            .is_some_and(|e| e.pure_output_gain)
        {
            continue;
        }
        if sweep_companion_matches_pivot(s, axis_c, pivot_sw, pivot_u, meta, &[]) {
            let slots = routed_slots_for_moved(routing, &[axis_c], &[], n_coords);
            let sub_ids: Vec<AfarsTargetId> =
                slots.iter().map(|&i| routing.target_ids[i]).collect();
            let sub_kinds: Vec<_> = slots.iter().map(|&i| routing.target_kinds[i]).collect();
            let sub_pred: Vec<f64> = slots.iter().map(|&i| star_theta[i]).collect();
            let out = solve_mode_a_sweep_stem_warm_state_with_anchor(
                board_model,
                s,
                meta,
                &sub_ids,
                &sub_kinds,
                &sub_pred,
                star_z,
                true,
                cfg,
            )?;
            let expanded: Vec<PerSettingSolveResult> = out
                .window_results
                .into_iter()
                .map(|r| expand_subset_result(r, &slots, &routing.target_ids[..n_coords]))
                .collect();
            if let Some(curve) = extract_pure_gain_curve_from_results(
                axis_c,
                pivot_u[axis_c],
                &expanded,
                &routing.target_kinds[..n_coords],
            ) {
                curves.push(curve);
            }
            let pure_deltas: Vec<(f32, Vec<f64>, [f64; AFARS_Z_HEAD_DIM])> = expanded
                .iter()
                .map(|r| {
                    (
                        r.u_norm[axis_c],
                        r.theta_hat_delta.clone(),
                        [0.0; AFARS_Z_HEAD_DIM],
                    )
                })
                .collect();
            wave1_axis_curves.push(OneDimAxisCurve::from_pure_deltas(
                axis_c,
                pivot_u[axis_c],
                &pure_deltas,
                n_coords,
            ));
            early_settings.extend(expanded);
            early_summaries.push(out.dynamic_summary);
            sweep_solved_early[sidx] = true;
        } else if let Some(curve) = extract_pure_gain_curve_from_erb_transfer(
            s,
            axis_c,
            pivot_u[axis_c],
            cfg.sample_rate_hz,
            cfg.is_stereo,
        ) {
            curves.push(curve);
        }
    }

    Ok(Phase0PureGainOutput {
        curves,
        wave1_axis_curves,
        sweep_solved_early,
        early_settings,
        early_summaries,
    })
}

/// Sums active [`PureGainCurve1D`] octave gains at `u_norm`, optionally skipping `skip_ctrl`.
#[must_use]
pub(super) fn eval_pure_gain_sum(
    curves: &[PureGainCurve1D],
    u_norm: &[f32; 16],
    skip_ctrl: Option<usize>,
) -> [f64; 2] {
    let mut acc = [0.0_f64; 2];
    for c in curves {
        if skip_ctrl == Some(c.ctrl_idx) {
            continue;
        }
        let g = c.eval(u_norm[c.ctrl_idx]);
        acc[0] += g[0];
        acc[1] += g[1];
    }
    [acc[0].clamp(-4.0, 4.0), acc[1].clamp(-4.0, 4.0)]
}

/// Returns `true` iff `g` carries a non-trivial multiplicative `Slot31` offset (`> 1e-5` octaves).
#[inline]
#[must_use]
pub(super) fn has_nonzero_pure_gain(g: [f64; 2]) -> bool {
    g[0].abs() > 1.0e-5 || g[1].abs() > 1.0e-5
}

/// Demodulates stem targets `(target_l, target_r)` by `2^{-slot31_oct}` so solving non-pure
/// controls against the demodulated target sees exact post-circuit `Slot31` gauge factorization.
#[must_use]
pub(super) fn demodulate_targets_by_slot31(
    target_l: &[f64],
    target_r: &[f64],
    slot31_oct: [f64; 2],
) -> (Vec<f64>, Vec<f64>) {
    let inv_l = (-slot31_oct[0]).clamp(-4.0, 4.0).exp2();
    let inv_r = (-slot31_oct[1]).clamp(-4.0, 4.0).exp2();
    let dl: Vec<f64> = target_l.iter().map(|&v| v * inv_l).collect();
    let dr: Vec<f64> = target_r.iter().map(|&v| v * inv_r).collect();
    (dl, dr)
}

/// Subtracts `slot31_oct` from `pred_th`'s `Slot31` coordinates when warming up a demodulated solve.
pub(super) fn subtract_slot31_offset_from_pred(
    pred_th: &mut [f64],
    slot31_oct: [f64; 2],
    full_kinds: &[AfarsTargetKind],
) {
    for (i, &k) in full_kinds.iter().enumerate().take(pred_th.len()) {
        if let AfarsTargetKind::Slot31 { ch } = k
            && usize::from(ch) < 2
        {
            pred_th[i] -= slot31_oct[usize::from(ch)];
        }
    }
}

/// Adds factored `slot31_oct` back onto a converged full-dimension [`PerSettingSolveResult`],
/// optionally flooring `Slot31` precision (`>= 1.0`) when `lift_prec` is true.
pub(super) fn add_slot31_offset_to_result(
    res: &mut PerSettingSolveResult,
    slot31_oct: [f64; 2],
    full_kinds: &[AfarsTargetKind],
    lift_prec: bool,
) {
    for (i, &k) in full_kinds.iter().enumerate() {
        if let AfarsTargetKind::Slot31 { ch } = k
            && usize::from(ch) < 2
            && i < res.theta_hat_delta.len()
        {
            res.theta_hat_delta[i] += slot31_oct[usize::from(ch)];
            if lift_prec && i < res.hess_diag.len() {
                res.hess_diag[i] = res.hess_diag[i].max(1.0);
            }
        }
    }
}

/// Strips already-factored `PureOutputGain` controls from `moved` when at least one non-pure
/// control also departs, preventing unnecessary routing bloat on gauge-demodulated stems.
#[must_use]
pub(super) fn strip_factored_pure_controls(
    moved: &[usize],
    curves: &[PureGainCurve1D],
    routing: &AfarsRoutingPlan,
) -> Vec<usize> {
    if curves.is_empty() || moved.len() <= 1 {
        return moved.to_vec();
    }
    let filtered: Vec<usize> = moved
        .iter()
        .copied()
        .filter(|&c| {
            !(routing
                .per_ctrl_effects
                .get(c)
                .is_some_and(|e| e.pure_output_gain)
                && curves.iter().any(|pc| pc.ctrl_idx == c))
        })
        .collect();
    if filtered.is_empty() {
        moved.to_vec()
    } else {
        filtered
    }
}

#[cfg(test)]
mod tests {
    use core::f64::consts::TAU;

    use dnam_kernels::SONA_V5_MAX_STRIPS;
    use dnam_vm::Tier;
    use dnam_vm::bin::{ControlClampDescriptorWire, DNBN_FLAG_STEREO_OUT};
    use dnam_vm::control::ControlClampDescriptor;
    use dnam_vm::control::afars::eval_afars_wire_point_f32;

    use super::*;
    use crate::solver::afars::assemble::{
        AfarsAssemblyConfig, assemble_afars_from_solved_settings,
    };
    use crate::solver::afars::board::{CircuitUnionBoardConfig, build_simo_circuit_union_board};
    use crate::solver::afars::ctrl_latch::eval_v5_afars_stationary_forward;
    use crate::solver::afars::homotopy::solve_stems_two_wave_homotopy;
    use crate::solver::afars::router::route_controls_from_audio_observables;
    use crate::solver::afars::stem::SweepWindowSlice;
    use crate::solver::booster::set_strip_unity_passthrough;
    use crate::solver::eval::SonaV5EvalConfig;

    #[test]
    fn test_hub_free_vfold_halton_parametric_drive_holds_all_l4_l6_and_trim() {
        let sr = 48_000.0;
        let n = 16_000;
        let freqs = [
            63.0, 110.0, 196.0, 330.0, 587.0, 1_046.0, 1_864.0, 3_322.0, 5_919.0, 10_548.0,
            15_800.0,
        ];
        let mut dry = vec![0.0_f64; n];
        let mut st = 0xCAFE_BABE_0001_u64;
        for &f in &freqs {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1);
            let phi = ((st >> 33) as f64 / (u32::MAX as f64)) * TAU;
            for (i, dst) in dry.iter_mut().enumerate() {
                *dst += 0.045 * (TAU * f * (i as f64) / sr + phi).sin();
            }
        }
        let synth =
            |x_buf: &[f64], u0_fn: &dyn Fn(usize) -> f64, u1_fn: &dyn Fn(usize) -> f64, sw: u8| {
                let pdc = crate::CORE_PDC_BYPASS_1X;
                let mut out = vec![0.0_f64; x_buf.len()];
                let pole = if sw == 1 { 0.45 } else { 0.0 };
                let mut lp = 0.0_f64;
                for (i, &x) in x_buf.iter().enumerate() {
                    let d = (0.65 + 0.25 * u0_fn(i)) * x;
                    let nl = (0.85 + 0.15 * u1_fn(i)) * (d - 0.04 * d * d * d);
                    lp = (1.0 - pole) * nl + pole * lp;
                    if i + pdc < out.len() {
                        out[i + pdc] = lp;
                    }
                }
                out
            };
        let vfold_at = |i: usize| -> f64 {
            let frac = (i as f64) / ((n - 1) as f64);
            if frac <= 0.5 {
                -1.0 + 4.0 * frac
            } else {
                3.0 - 4.0 * frac
            }
        };

        let y_star = synth(&dry[..4_096], &|_| 0.0, &|_| 0.0, 0);
        let y_sw1 = synth(&dry[..4_096], &|_| 0.0, &|_| 0.0, 1);
        let y_dopt = synth(&dry[..4_096], &|_| 0.75, &|_| 0.75, 0);
        let y_swp0 = synth(&dry, &vfold_at, &|_| -0.183_333_34, 0);
        let y_swp1 = synth(&dry, &|_| 0.0, &vfold_at, 0);

        let mk_vfold_wins = |ctrl_idx: usize, comp_u: [f32; 16]| -> Vec<SweepWindowSlice> {
            let win_w = 1_536_usize;
            let max_s = n - win_w;
            (0..9)
                .map(|k| {
                    let s = (k * max_s) / 8;
                    let e = s + win_w;
                    let sample_f = s + (win_w * 27) / 40;
                    let mut u = comp_u;
                    u[ctrl_idx] = vfold_at(sample_f) as f32;
                    SweepWindowSlice {
                        start_frame: s,
                        end_frame: e,
                        switch_opts: [0; 16],
                        u_norm: u,
                        weight: 1.0,
                    }
                })
                .collect()
        };
        let mut comp0 = [0.0_f32; 16];
        comp0[1] = -0.183_333_34;
        let wins0 = mk_vfold_wins(0, comp0);
        let wins1 = mk_vfold_wins(1, [0.0_f32; 16]);

        let mk_d = |is_sw: bool| -> ControlClampDescriptorWire {
            if is_sw {
                ControlClampDescriptor {
                    ctrl_kind: 1,
                    active_options_mask: 0b11,
                    safe_max_base: 1.0,
                    scale_norm: 1.0,
                    ..ControlClampDescriptor::default()
                }
                .to_wire()
            } else {
                ControlClampDescriptor {
                    ctrl_kind: 0,
                    lobatto_degree: 2,
                    safe_min_base: -1.0,
                    safe_max_base: 1.0,
                    scale_norm: 1.0,
                    ..ControlClampDescriptor::default()
                }
                .to_wire()
            }
        };
        let descs = vec![mk_d(false), mk_d(false), mk_d(true)];
        let meta = AfarsControlMeta::from_descriptors(&descs);

        let mut seed = SonaV5ModelF64::new(sr);
        seed.oversample_factor = 1;
        seed.header_flags &= !DNBN_FLAG_STEREO_OUT;
        set_strip_unity_passthrough(&mut seed.strips[0]);
        seed.strips[0].w_ro_lr = [[0.0; 28]; 2];
        seed.g_di_lr = [0.5525, 0.5525];
        seed.controls = descs;

        let stems = [
            AfarsControlStem {
                stem_index: 0,
                is_star_center: true,
                is_sweep: false,
                enabled: true,
                stem_weight: 1.0,
                switch_opts: [0; 16],
                u_norm: [0.0; 16],
                dry_l: &dry[..4_096],
                dry_r: &dry[..4_096],
                target_l: &y_star,
                target_r: &y_star,
                sweep_windows: &[],
                freeze_hold_window: None,
            },
            AfarsControlStem {
                stem_index: 1,
                is_star_center: false,
                is_sweep: false,
                enabled: true,
                stem_weight: 1.0,
                switch_opts: {
                    let mut sw = [0; 16];
                    sw[2] = 1;
                    sw
                },
                u_norm: [0.0; 16],
                dry_l: &dry[..4_096],
                dry_r: &dry[..4_096],
                target_l: &y_sw1,
                target_r: &y_sw1,
                sweep_windows: &[],
                freeze_hold_window: None,
            },
            AfarsControlStem {
                stem_index: 2,
                is_star_center: false,
                is_sweep: true,
                enabled: true,
                stem_weight: 1.0,
                switch_opts: [0; 16],
                u_norm: comp0,
                dry_l: &dry,
                dry_r: &dry,
                target_l: &y_swp0,
                target_r: &y_swp0,
                sweep_windows: &wins0,
                freeze_hold_window: None,
            },
            AfarsControlStem {
                stem_index: 3,
                is_star_center: false,
                is_sweep: true,
                enabled: true,
                stem_weight: 1.0,
                switch_opts: [0; 16],
                u_norm: [0.0; 16],
                dry_l: &dry,
                dry_r: &dry,
                target_l: &y_swp1,
                target_r: &y_swp1,
                sweep_windows: &wins1,
                freeze_hold_window: None,
            },
            AfarsControlStem {
                stem_index: 4,
                is_star_center: false,
                is_sweep: false,
                enabled: true,
                stem_weight: 1.0,
                switch_opts: [0; 16],
                u_norm: {
                    let mut u = [0.0; 16];
                    u[0] = 0.75;
                    u[1] = 0.75;
                    u
                },
                dry_l: &dry[..4_096],
                dry_r: &dry[..4_096],
                target_l: &y_dopt,
                target_r: &y_dopt,
                sweep_windows: &[],
                freeze_hold_window: None,
            },
        ];

        let board = build_simo_circuit_union_board(
            Some(&seed),
            &stems,
            &meta,
            CircuitUnionBoardConfig {
                tier: Tier::Lite,
                sample_rate_hz: sr,
                oversample_factor: 1,
                is_stereo: false,
                target_pdc_samples: crate::CORE_PDC_BYPASS_1X,
                ..CircuitUnionBoardConfig::default()
            },
        )
        .unwrap();
        let routing =
            route_controls_from_audio_observables(&board, &stems, &meta, Tier::Lite, false);
        assert!(routing.per_ctrl_effects[1].pure_output_gain);
        let h_cfg = AfarsHomotopyConfig {
            tier: Tier::Lite,
            sample_rate_hz: sr,
            oversample_factor: 1,
            is_stereo: false,
            max_iters_per_setting: 32,
            ..AfarsHomotopyConfig::default()
        };
        let mut h_res =
            solve_stems_two_wave_homotopy(&board.board_model, &stems, &meta, &routing, &h_cfg)
                .unwrap();
        for s in &mut h_res.settings {
            if s.is_star_center {
                s.theta_hat_delta.fill(0.0);
                s.z_head_hat_per_strip = [[0.0; AFARS_Z_HEAD_DIM]; SONA_V5_MAX_STRIPS];
            }
        }
        let asm = assemble_afars_from_solved_settings(
            &board.board_model,
            &h_res.settings,
            &meta,
            &h_res.sweep_summaries,
            &AfarsAssemblyConfig {
                tier: Tier::Lite,
                verify_board_digest: true,
                enable_cliques: true,
                enable_origin_shift: false,
            },
        )
        .unwrap();

        let eval_cfg = SonaV5EvalConfig {
            tier: Tier::Lite,
            sample_rate_hz: sr,
            oversample_factor: 1,
            ..SonaV5EvalConfig::default()
        };
        let cases: &[(&str, f32, f32, u8, f64)] = &[
            ("l4_drive_hi", 0.57, 0.0, 0, -28.0),
            ("l4_drive_corner", 1.0, 0.0, 0, -27.0),
            ("l4_trim_hi", 0.0, 0.57, 0, -34.0),
            ("l4_trim_corner", 0.0, 1.0, 0, -34.0),
            ("l4_trim_lo", 0.0, -1.0, 0, -34.0),
            ("l3_switch_1", 0.0, 0.0, 1, -24.0),
            ("l6_same", 1.0, 1.0, 0, -24.0),
            ("l6_opposed", 1.0, -1.0, 0, -24.0),
            ("l6_neg_pair", -0.61, -0.61, 0, -28.0),
        ];
        let slot31_idx = routing
            .target_kinds
            .iter()
            .position(|k| matches!(k, AfarsTargetKind::Slot31 { ch: 0 }));
        let mut diag = String::new();
        let mut any_fail = false;
        for &(name, u0, u1, sw, gate_db) in cases {
            let tgt = synth(&dry[..4_096], &|_| f64::from(u0), &|_| f64::from(u1), sw);
            let mut u = [0.0_f32; 16];
            u[0] = u0;
            u[1] = u1;
            let mut sw_opts = [0_u8; 16];
            sw_opts[2] = sw;
            let fwd = eval_v5_afars_stationary_forward(
                &asm.model,
                &sw_opts,
                &u,
                &dry[..4_096],
                &dry[..4_096],
                &eval_cfg,
            )
            .unwrap();
            let mut err = 0.0_f64;
            let mut ref_e = 1.0e-12_f64;
            for (&p, &t) in fwd.out_l[256..].iter().zip(&tgt[256..]) {
                err += (p - t) * (p - t);
                ref_e += t * t;
            }
            let pl = 10.0 * (err / ref_e).max(1.0e-12).log10();
            let (t_ev, z_ev) =
                eval_afars_wire_point_f32(&asm.wire, 0, &sw_opts, &u, &[0.0; 8], &[0.0; 4]);
            let s31_ev = slot31_idx.map_or(0.0, |si| t_ev[si]);
            diag.push_str(&format!(
                "{name}={pl:.2}dB(s31={s31_ev:.4},z0={:.3}) ",
                z_ev[0]
            ));
            if pl > gate_db {
                any_fail = true;
            }
            if u0 == 0.0 && sw == 0 && u1 != 0.0 {
                assert!(
                    z_ev[0].abs() <= 1.0e-5,
                    "PureOutputGain level_trim must keep z_head === 0 (got {:.6})",
                    z_ev[0]
                );
            }
        }
        assert!(!any_fail, "hub-free V-fold drive holdout failed: {diag}");
    }
}
