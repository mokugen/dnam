//! Deterministic parallel stationary-batch execution and Wave-1B sweep dispatching for hub-free
//! homotopy (`ADR-0030`, `REQ-4.3`, `ref[train.pipeline.control-projection-fit]`).

use dnam_vm::bin::{AFARS_MAX_TARGETS, AFARS_Z_HEAD_DIM, AfarsTargetId, AfarsTargetKind};

use crate::error::TrainError;
use crate::runner::parallel::deterministic_map_ordered;
use crate::solver::model::SonaV5ModelF64;

use super::super::router::AfarsRoutingPlan;
use super::super::stem::{AfarsControlMeta, AfarsControlStem};
use super::anova_consensus::{
    ProvisionalHelmertAnova, assemble_provisional_wave1_anova, collect_canonical_wave1_records,
};
use super::companion_sweep::{CompanionSweepSolveOutput, solve_companion_shifted_1d_sweep};
use super::mst::{
    compute_control_salience_weights, controls_differing_from_pose, nearest_solved_stationary_pred,
    predict_anisotropic_entmax_warm_start,
};
use super::pure_gain_gauge::{
    OneDimAxisCurve, PureGainCurve1D, add_slot31_offset_to_result, demodulate_targets_by_slot31,
    detect_sweep_varying_axis, eval_pure_gain_sum, has_nonzero_pure_gain,
    predict_additive_multi_control_warm_start, strip_factored_pure_controls,
    subtract_slot31_offset_from_pred, sweep_companion_matches_pivot,
};
use super::single_setting::{
    solve_single_setting_with_carry, solve_stationary_batch_with_wave1_tangents,
};
use super::sweep_rollout::{SweepDynamicSummary, solve_mode_a_sweep_stem_warm_state_with_anchor};
use super::{
    AfarsHomotopyConfig, PerSettingSolveResult, expand_subset_result, routed_slots_for_moved,
};

/// Shared immutable context for Wave-1 / Wave-2 stationary and sweep dispatch.
pub(super) struct HomotopyWaveCtx<'a> {
    pub(super) board_model: &'a SonaV5ModelF64,
    pub(super) stems: &'a [AfarsControlStem<'a>],
    pub(super) pivot_sw: &'a [u8; 16],
    pub(super) pivot_u: &'a [f32; 16],
    pub(super) star_theta: &'a [f64],
    pub(super) star_z: &'a [f64; AFARS_Z_HEAD_DIM],
    pub(super) pure_gain_curves: &'a [PureGainCurve1D],
    pub(super) meta: &'a AfarsControlMeta,
    pub(super) routing: &'a AfarsRoutingPlan,
    pub(super) cfg: &'a AfarsHomotopyConfig,
}

/// One stationary-stem homotopy work item `(stem_idx, depth, is_sw, pred_th, pred_z)`.
pub(super) type StationaryBatchJob = (usize, usize, bool, Vec<f64>, [f64; AFARS_Z_HEAD_DIM]);

/// One Wave-2/3 multi-control stationary homotopy work item carrying its warm-start plus optional
/// `(I - U_r U_r^T)` nullspace-projected Level-1/2 Helmert-ANOVA consensus prior.
pub(super) struct StationaryConsensusJob {
    pub(super) stem_idx: usize,
    pub(super) is_sw: bool,
    pub(super) pred_th: Vec<f64>,
    pub(super) pred_z: [f64; AFARS_Z_HEAD_DIM],
    pub(super) theta_prior: Option<Vec<f64>>,
    pub(super) lambda_nullspace: f64,
}

/// Dispatches Wave-2 (`2`-control) and Wave-3 (`>= 3`-control) stationary probes across the
/// deterministic Wave-1 synchronization barrier: assembles `< 1 ms` provisional Level-1/2
/// Helmert-ANOVA `(theta_ANOVA, z_ANOVA)` from canonical ascending `(stem_index, window_idx)`
/// Wave-1 records and passes `(theta_prior, lambda_nullspace)` into `Subspace-LM` strictly
/// projected onto `(I - U_r U_r^T)` (`0-ULP` `1`-vs-`N` determinism).
#[allow(clippy::too_many_arguments)]
pub(super) fn run_wave2_and_wave3_with_anova_consensus(
    wctx: &HomotopyWaveCtx<'_>,
    root_idx: Option<usize>,
    wave2_stat_idxs: &[usize],
    ctrl_weights: &[f64; 16],
    wave1_axis_curves: &[OneDimAxisCurve],
    sweep_settings: &[PerSettingSolveResult],
    solved_by_idx: &mut [Option<PerSettingSolveResult>],
) -> Result<(), TrainError> {
    if wave2_stat_idxs.is_empty() {
        return Ok(());
    }
    let n_coords = wctx.routing.target_ids.len().min(AFARS_MAX_TARGETS);
    let wave1_records = collect_canonical_wave1_records(solved_by_idx, sweep_settings);
    let provisional_anova: ProvisionalHelmertAnova = assemble_provisional_wave1_anova(
        &wave1_records,
        wctx.meta,
        Some(wctx.routing),
        wctx.pivot_sw,
        wctx.pivot_u,
        n_coords,
    );
    let use_prior = provisional_anova.is_active()
        && wctx.cfg.anova_nullspace_lambda.is_finite()
        && wctx.cfg.anova_nullspace_lambda > 0.0;

    let mut wave2_idxs = Vec::new();
    let mut wave3_idxs = Vec::new();
    for &idx in wave2_stat_idxs {
        let s = &wctx.stems[idx];
        let moved_n = controls_differing_from_pose(
            &s.switch_opts,
            &s.u_norm,
            wctx.pivot_sw,
            wctx.pivot_u,
            wctx.meta,
        )
        .len();
        if moved_n <= 2 {
            wave2_idxs.push(idx);
        } else {
            wave3_idxs.push(idx);
        }
    }
    wave2_idxs.sort_by_key(|&idx| (wctx.stems[idx].stem_index, idx));
    wave3_idxs.sort_by_key(|&idx| (wctx.stems[idx].stem_index, idx));

    for wave_group in [wave2_idxs, wave3_idxs] {
        if wave_group.is_empty() {
            continue;
        }
        let jobs: Vec<StationaryConsensusJob> = wave_group
            .iter()
            .map(|&idx| {
                let s = &wctx.stems[idx];
                let is_sw = (0..wctx.meta.num_controls.min(16)).any(|c| {
                    wctx.meta.is_switch(c) && s.switch_opts[c] != wctx.meta.default_switch_opts[c]
                });
                let moved = controls_differing_from_pose(
                    &s.switch_opts,
                    &s.u_norm,
                    wctx.pivot_sw,
                    wctx.pivot_u,
                    wctx.meta,
                );
                let (anova_th, anova_z) = if provisional_anova.is_active() {
                    provisional_anova.predict(&s.switch_opts, &s.u_norm)
                } else {
                    (vec![0.0; n_coords], [0.0; AFARS_Z_HEAD_DIM])
                };
                let (pred_th, pred_z) = if !wave1_axis_curves.is_empty() {
                    predict_additive_multi_control_warm_start(
                        &s.switch_opts,
                        &s.u_norm,
                        wctx.pivot_sw,
                        wctx.pivot_u,
                        wctx.star_theta,
                        wctx.star_z,
                        wave1_axis_curves,
                        wctx.stems,
                        solved_by_idx,
                        wctx.meta,
                        n_coords,
                    )
                } else if provisional_anova.is_active() && provisional_anova.covers_controls(&moved)
                {
                    (anova_th.clone(), anova_z)
                } else {
                    predict_anisotropic_entmax_warm_start(
                        &s.switch_opts,
                        &s.u_norm,
                        root_idx,
                        wctx.stems,
                        solved_by_idx,
                        wctx.meta,
                        ctrl_weights,
                        n_coords,
                    )
                };
                StationaryConsensusJob {
                    stem_idx: idx,
                    is_sw,
                    pred_th,
                    pred_z,
                    theta_prior: use_prior.then_some(anova_th),
                    lambda_nullspace: if use_prior {
                        wctx.cfg.anova_nullspace_lambda
                    } else {
                        0.0
                    },
                }
            })
            .collect();
        for (idx, res) in
            solve_stationary_batch_with_wave1_tangents(wctx, &jobs, wave1_axis_curves)?
        {
            solved_by_idx[idx] = Some(res);
        }
    }
    Ok(())
}

/// Executes a batch of stationary stems deterministically in parallel with `PureOutputGain`
/// `Slot31` gauge factorization.
pub(super) fn solve_stationary_batch_parallel(
    wctx: &HomotopyWaveCtx<'_>,
    jobs: &[StationaryBatchJob],
) -> Result<Vec<(usize, PerSettingSolveResult)>, TrainError> {
    let n_coords = wctx.routing.target_ids.len().min(AFARS_MAX_TARGETS);
    deterministic_map_ordered(jobs.len(), wctx.cfg.pool_cfg, |pos| {
        let (idx, depth, is_sw, ref pred_th, pred_z) = jobs[pos];
        let s = &wctx.stems[idx];
        let raw_moved = controls_differing_from_pose(
            &s.switch_opts,
            &s.u_norm,
            wctx.pivot_sw,
            wctx.pivot_u,
            wctx.meta,
        );
        let g_pure = eval_pure_gain_sum(wctx.pure_gain_curves, &s.u_norm, None);
        let use_demod = has_nonzero_pure_gain(g_pure);
        let moved = if use_demod {
            strip_factored_pure_controls(&raw_moved, wctx.pure_gain_curves, wctx.routing)
        } else {
            raw_moved
        };
        let mut adj_pred = pred_th.clone();
        if use_demod {
            subtract_slot31_offset_from_pred(
                &mut adj_pred,
                g_pure,
                &wctx.routing.target_kinds[..n_coords],
            );
        }
        let carry_pred: &[f64] = if depth <= 1 { &[] } else { &adj_pred };
        let slots = routed_slots_for_moved(wctx.routing, &moved, carry_pred, n_coords);
        let sub_ids: Vec<AfarsTargetId> =
            slots.iter().map(|&i| wctx.routing.target_ids[i]).collect();
        let sub_kinds: Vec<_> = slots
            .iter()
            .map(|&i| wctx.routing.target_kinds[i])
            .collect();
        let sub_pred: Vec<f64> = slots.iter().map(|&i| adj_pred[i]).collect();
        let (res, _) = if use_demod {
            let (dl, dr) = demodulate_targets_by_slot31(s.target_l, s.target_r, g_pure);
            let mut demod_stem = *s;
            demod_stem.target_l = &dl;
            demod_stem.target_r = &dr;
            solve_single_setting_with_carry(
                wctx.board_model,
                &demod_stem,
                &sub_ids,
                &sub_kinds,
                &sub_pred,
                &pred_z,
                None,
                is_sw,
                wctx.cfg,
            )?
        } else {
            solve_single_setting_with_carry(
                wctx.board_model,
                s,
                &sub_ids,
                &sub_kinds,
                &sub_pred,
                &pred_z,
                None,
                is_sw,
                wctx.cfg,
            )?
        };
        let mut expanded = expand_subset_result(res, &slots, &wctx.routing.target_ids[..n_coords]);
        if use_demod {
            add_slot31_offset_to_result(
                &mut expanded,
                g_pure,
                &wctx.routing.target_kinds[..n_coords],
                true,
            );
        }
        Ok((idx, expanded))
    })
}

/// Solves all remaining Wave-1B `MODE_A_SWEEP` stems, dispatching nonzero Halton companions via
/// [`solve_companion_shifted_1d_sweep`] and recording pure 1D curves for Wave-2 additive warm-starts.
#[allow(clippy::too_many_arguments)]
pub(super) fn run_wave1b_sweeps(
    wctx: &HomotopyWaveCtx<'_>,
    sweep_idxs: &[usize],
    sweep_solved_early: &[bool],
    solved_by_idx: &[Option<PerSettingSolveResult>],
    wave1_axis_curves: &mut Vec<OneDimAxisCurve>,
    sweep_settings: &mut Vec<PerSettingSolveResult>,
    sweep_summaries: &mut Vec<SweepDynamicSummary>,
) -> Result<(), TrainError> {
    let n_coords = wctx.routing.target_ids.len().min(AFARS_MAX_TARGETS);
    let ctrl_weights = compute_control_salience_weights(wctx.routing, wctx.meta);
    let mut deferred_companion_sweeps: Vec<CompanionSweepSolveOutput> = Vec::new();
    for &sidx in sweep_idxs {
        if sweep_solved_early[sidx] {
            continue;
        }
        let s = &wctx.stems[sidx];
        let varying_axis = detect_sweep_varying_axis(s, wctx.meta);
        let g_pure = s.sweep_windows.first().map_or([0.0, 0.0], |w0| {
            eval_pure_gain_sum(wctx.pure_gain_curves, &w0.u_norm, varying_axis)
        });
        let use_demod = has_nonzero_pure_gain(g_pure);

        let mut raw_sweep_moved: Vec<usize> = s
            .sweep_windows
            .iter()
            .flat_map(|w| {
                controls_differing_from_pose(
                    &w.switch_opts,
                    &w.u_norm,
                    wctx.pivot_sw,
                    wctx.pivot_u,
                    wctx.meta,
                )
            })
            .collect();
        raw_sweep_moved.sort_unstable();
        raw_sweep_moved.dedup();
        let sweep_moved = if use_demod {
            strip_factored_pure_controls(&raw_sweep_moved, wctx.pure_gain_curves, wctx.routing)
        } else {
            raw_sweep_moved
        };

        let companion_matches_pivot = varying_axis.is_some_and(|axis_c| {
            sweep_companion_matches_pivot(
                s,
                axis_c,
                wctx.pivot_sw,
                wctx.pivot_u,
                wctx.meta,
                wctx.pure_gain_curves,
            )
        });

        let (mut init_th, init_z) = if companion_matches_pivot {
            (wctx.star_theta.to_vec(), *wctx.star_z)
        } else if let Some(w0) = s.sweep_windows.first() {
            let mut mean_u = [0.0_f32; 16];
            let inv_w = 1.0 / (s.sweep_windows.len().max(1) as f32);
            for w in s.sweep_windows {
                for c in 0..16 {
                    mean_u[c] += w.u_norm[c] * inv_w;
                }
            }
            nearest_solved_stationary_pred(
                &w0.switch_opts,
                &mean_u,
                wctx.stems,
                solved_by_idx,
                wctx.meta,
                &ctrl_weights,
                n_coords,
            )
        } else {
            (wctx.star_theta.to_vec(), *wctx.star_z)
        };
        if use_demod && !companion_matches_pivot {
            subtract_slot31_offset_from_pred(
                &mut init_th,
                g_pure,
                &wctx.routing.target_kinds[..n_coords],
            );
        }

        if let Some(axis_c) = varying_axis
            && !companion_matches_pivot
        {
            let comp_out = if use_demod {
                let (dl, dr) = demodulate_targets_by_slot31(s.target_l, s.target_r, g_pure);
                let mut demod_stem = *s;
                demod_stem.target_l = &dl;
                demod_stem.target_r = &dr;
                solve_companion_shifted_1d_sweep(
                    wctx.board_model,
                    &demod_stem,
                    axis_c,
                    wctx.pivot_sw,
                    wctx.pivot_u,
                    &init_th,
                    &init_z,
                    g_pure,
                    wctx.pure_gain_curves,
                    wctx.meta,
                    wctx.routing,
                    wctx.cfg,
                )?
            } else {
                solve_companion_shifted_1d_sweep(
                    wctx.board_model,
                    s,
                    axis_c,
                    wctx.pivot_sw,
                    wctx.pivot_u,
                    &init_th,
                    &init_z,
                    [0.0, 0.0],
                    wctx.pure_gain_curves,
                    wctx.meta,
                    wctx.routing,
                    wctx.cfg,
                )?
            };
            let is_pivot_sw = s
                .sweep_windows
                .first()
                .is_none_or(|w0| w0.switch_opts == *wctx.pivot_sw);
            if !wave1_axis_curves.iter().any(|c| c.ctrl_idx == axis_c) && is_pivot_sw {
                wave1_axis_curves.push(comp_out.axis_curve.clone());
            }
            sweep_summaries.push(comp_out.dynamic_summary.clone());
            deferred_companion_sweeps.push(comp_out);
            continue;
        }

        let carry_pred: &[f64] = if companion_matches_pivot {
            &[]
        } else {
            &init_th
        };
        let slots = routed_slots_for_moved(wctx.routing, &sweep_moved, carry_pred, n_coords);
        let sub_ids: Vec<AfarsTargetId> =
            slots.iter().map(|&i| wctx.routing.target_ids[i]).collect();
        let sub_kinds: Vec<_> = slots
            .iter()
            .map(|&i| wctx.routing.target_kinds[i])
            .collect();
        let sub_pred: Vec<f64> = slots.iter().map(|&i| init_th[i]).collect();
        let anchor_override = varying_axis.map(|c| wctx.pivot_u[c]);
        let out = if use_demod {
            let (dl, dr) = demodulate_targets_by_slot31(s.target_l, s.target_r, g_pure);
            let mut demod_stem = *s;
            demod_stem.target_l = &dl;
            demod_stem.target_r = &dr;
            solve_mode_a_sweep_stem_warm_state_with_anchor(
                wctx.board_model,
                &demod_stem,
                wctx.meta,
                &sub_ids,
                &sub_kinds,
                &sub_pred,
                &init_z,
                companion_matches_pivot,
                anchor_override,
                wctx.cfg,
            )?
        } else {
            solve_mode_a_sweep_stem_warm_state_with_anchor(
                wctx.board_model,
                s,
                wctx.meta,
                &sub_ids,
                &sub_kinds,
                &sub_pred,
                &init_z,
                companion_matches_pivot,
                anchor_override,
                wctx.cfg,
            )?
        };
        let mut pure_deltas = Vec::with_capacity(out.window_results.len());
        for r in out.window_results {
            let mut expanded =
                expand_subset_result(r, &slots, &wctx.routing.target_ids[..n_coords]);
            if let Some(axis_c) = varying_axis {
                let mut dz = [0.0_f64; AFARS_Z_HEAD_DIM];
                for m in 0..AFARS_Z_HEAD_DIM {
                    dz[m] = f64::from(expanded.z_head_hat_per_strip[0][m]);
                }
                pure_deltas.push((
                    expanded.u_norm[axis_c],
                    expanded.theta_hat_delta.clone(),
                    dz,
                ));
            }
            if use_demod {
                add_slot31_offset_to_result(
                    &mut expanded,
                    g_pure,
                    &wctx.routing.target_kinds[..n_coords],
                    false,
                );
            }
            sweep_settings.push(expanded);
        }
        if let Some(axis_c) = varying_axis
            && !pure_deltas.is_empty()
            && !wave1_axis_curves.iter().any(|c| c.ctrl_idx == axis_c)
        {
            wave1_axis_curves.push(OneDimAxisCurve::from_pure_deltas(
                axis_c,
                wctx.pivot_u[axis_c],
                &pure_deltas,
                n_coords,
            ));
        }
        sweep_summaries.push(out.dynamic_summary);
    }

    // Recompose every companion-shifted 1D sweep in the single order-independent Wave-1 global
    // additive gauge once all 1D axes have been solved (falling back to the per-stem `w_anc`
    // companion baseline only if a non-pivot companion lacks a Wave-1 curve/anchor).
    for comp_out in deferred_companion_sweeps {
        if let Some(first) = comp_out.pure_knot_results.first() {
            let mut comp_u = first.u_norm;
            comp_u[comp_out.axis_c] = wctx.pivot_u[comp_out.axis_c];
            let covered = all_companions_covered_by_wave1(
                &first.switch_opts,
                &comp_u,
                comp_out.axis_c,
                wctx,
                wave1_axis_curves,
                solved_by_idx,
            );
            let (base_th, base_z) = if covered {
                predict_additive_multi_control_warm_start(
                    &first.switch_opts,
                    &comp_u,
                    wctx.pivot_sw,
                    wctx.pivot_u,
                    wctx.star_theta,
                    wctx.star_z,
                    wave1_axis_curves,
                    wctx.stems,
                    solved_by_idx,
                    wctx.meta,
                    n_coords,
                )
            } else {
                let mut fb = comp_out.fallback_comp_th.clone();
                for i in 0..n_coords.min(fb.len()) {
                    if let AfarsTargetKind::Slot31 { ch } = wctx.routing.target_kinds[i]
                        && usize::from(ch) < 2
                    {
                        fb[i] += comp_out.g_pure_comp[usize::from(ch)];
                    }
                }
                (fb, comp_out.fallback_comp_z)
            };
            for mut r in comp_out.pure_knot_results {
                for i in 0..n_coords.min(r.theta_hat_delta.len()).min(base_th.len()) {
                    r.theta_hat_delta[i] += base_th[i];
                }
                for m in 0..AFARS_Z_HEAD_DIM {
                    r.z_head_hat_per_strip[0][m] += base_z[m] as f32;
                }
                sweep_settings.push(r);
            }
        }
    }
    Ok(())
}

/// Returns `true` iff every non-pivot companion control `q != axis_c` of `(sw, u)` is covered by
/// either `wave1_axis_curves` (continuous) or a solved Wave-1A 1-switch anchor (discrete).
fn all_companions_covered_by_wave1(
    sw: &[u8; 16],
    u: &[f32; 16],
    axis_c: usize,
    wctx: &HomotopyWaveCtx<'_>,
    wave1_axis_curves: &[OneDimAxisCurve],
    solved_by_idx: &[Option<PerSettingSolveResult>],
) -> bool {
    let p = wctx.meta.num_controls.min(16);
    for q in 0..p {
        if q == axis_c {
            continue;
        }
        if wctx.meta.is_switch(q) {
            if sw[q] == wctx.pivot_sw[q] {
                continue;
            }
            let has_sw_anchor = wctx.stems.iter().enumerate().any(|(idx, s)| {
                solved_by_idx.get(idx).and_then(Option::as_ref).is_some()
                    && !s.is_sweep
                    && !s.is_reference_pivot
                    && s.switch_opts[q] == sw[q]
                    && (0..p).all(|k| {
                        if k == q {
                            true
                        } else if wctx.meta.is_switch(k) {
                            s.switch_opts[k] == wctx.pivot_sw[k]
                        } else {
                            (s.u_norm[k] - wctx.pivot_u[k]).abs() <= 1.0e-3
                        }
                    })
            });
            if !has_sw_anchor {
                return false;
            }
        } else if (u[q] - wctx.pivot_u[q]).abs() > 1.0e-3
            && !wave1_axis_curves.iter().any(|c| c.ctrl_idx == q)
        {
            return false;
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use core::f64::consts::TAU;

    use dnam_kernels::SONA_V5_MAX_STRIPS;
    use dnam_vm::bin::{AfarsTargetId, AfarsTargetKind, ControlClampDescriptorWire};
    use zerocopy::FromZeros;
    use zerocopy::byteorder::little_endian::{F32, U16};

    use super::*;
    use crate::solver::afars::router::{AfarsRoutingPlan, ControlEffectMask};
    use crate::solver::afars::stem::SweepWindowSlice;

    fn mk_dummy_model_and_routing() -> (SonaV5ModelF64, AfarsControlMeta, AfarsRoutingPlan) {
        let sr = 48_000.0;
        let mut model = SonaV5ModelF64::new(sr);
        model.strips[0].w_in_mid = [0.5, 0.3, 0.2, 0.1];
        model.strips[0].w_ro_lr[0][16] = 0.6;
        model.strips[0].w_ro_lr[1][16] = 0.6;
        let mut c0 = ControlClampDescriptorWire::new_zeroed();
        c0.default_val = F32::new(0.5);
        let mut c1 = ControlClampDescriptorWire::new_zeroed();
        c1.default_val = F32::new(0.5);
        let mut sw2 = ControlClampDescriptorWire::new_zeroed();
        sw2.ctrl_kind = 1;
        sw2.active_options_mask = U16::new(0b11);
        model.controls = vec![c0, c1, sw2];
        let meta = AfarsControlMeta::from_descriptors(&model.controls);
        let id0 = AfarsTargetId::encode(AfarsTargetKind::Slot31 { ch: 0 }).unwrap();
        let id1 = AfarsTargetId::encode(AfarsTargetKind::Slot31 { ch: 1 }).unwrap();
        let pure_mask = ControlEffectMask {
            pure_output_gain: true,
            ..Default::default()
        };
        let active_mask = ControlEffectMask {
            post_nonlinear: true,
            ..Default::default()
        };
        let routing = AfarsRoutingPlan {
            target_ids: vec![id0, id1],
            target_kinds: vec![
                AfarsTargetKind::Slot31 { ch: 0 },
                AfarsTargetKind::Slot31 { ch: 1 },
            ],
            per_ctrl_slots: vec![vec![0, 1], vec![0, 1], vec![0, 1]],
            per_ctrl_effects: vec![active_mask, pure_mask, active_mask],
            enable_gdi: false,
            enable_lfo_dyn: false,
            enable_freeze_mix: false,
        };
        (model, meta, routing)
    }

    #[test]
    fn test_all_companions_covered_by_wave1_switch_and_continuous_branches() {
        let (model, meta, routing) = mk_dummy_model_and_routing();
        let dry = [0.0_f64; 32];
        let mut sw_on = [0_u8; 16];
        sw_on[2] = 1;
        let stems = [AfarsControlStem {
            stem_index: 0,
            is_reference_pivot: false,
            is_sweep: false,
            enabled: true,
            stem_weight: 1.0,
            switch_opts: sw_on,
            u_norm: [0.0; 16],
            dry_l: &dry,
            dry_r: &dry,
            target_l: &dry,
            target_r: &dry,
            sweep_windows: &[],
            freeze_hold_window: None,
        }];
        let solved = [Some(PerSettingSolveResult {
            stem_index: 0,
            is_reference_pivot: false,
            is_sweep: false,
            is_switch_flip: true,
            enabled: true,
            stem_weight: 1.0,
            switch_opts: sw_on,
            u_norm: [0.0; 16],
            uatt_loss: 0.0,
            target_ids: routing.target_ids.clone(),
            theta_hat_delta: vec![0.1, 0.1],
            z_head_hat_per_strip: [[0.0; AFARS_Z_HEAD_DIM]; SONA_V5_MAX_STRIPS],
            z_head_prec: [[1.0; AFARS_Z_HEAD_DIM]; SONA_V5_MAX_STRIPS],
            hess_diag: vec![1.0, 1.0],
            pullback_b_rows: Vec::new(),
        })];
        let cfg = AfarsHomotopyConfig::default();
        let wctx = HomotopyWaveCtx {
            board_model: &model,
            stems: &stems,
            pivot_sw: &[0; 16],
            pivot_u: &[0.0; 16],
            star_theta: &[0.0, 0.0],
            star_z: &[0.0; AFARS_Z_HEAD_DIM],
            pure_gain_curves: &[],
            meta: &meta,
            routing: &routing,
            cfg: &cfg,
        };
        let c1_curve = OneDimAxisCurve::from_pure_deltas(1, 0.0, &[], 2);
        let mut u_comp = [0.0_f32; 16];
        u_comp[1] = 0.4;

        // Covered when c1 curve + sw2 solved anchor both exist.
        assert!(all_companions_covered_by_wave1(
            &sw_on,
            &u_comp,
            0,
            &wctx,
            std::slice::from_ref(&c1_curve),
            &solved,
        ));
        // Uncovered when continuous companion lacks Wave-1 curve.
        assert!(!all_companions_covered_by_wave1(
            &sw_on,
            &u_comp,
            0,
            &wctx,
            &[],
            &solved,
        ));
        // Uncovered when switch companion lacks Wave-1 solved anchor.
        assert!(!all_companions_covered_by_wave1(
            &sw_on,
            &u_comp,
            0,
            &wctx,
            &[c1_curve],
            &[None],
        ));
    }

    #[test]
    fn test_run_wave1b_sweeps_demodulated_pivot_and_deferred_companion_fallback() {
        let (model, meta, routing) = mk_dummy_model_and_routing();
        let sr = 48_000.0;
        let win_len = 512;
        let n = win_len * 3;
        let dry: Vec<f64> = (0..n)
            .map(|i| 0.25 * (TAU * 310.0 * (i as f64) / sr).sin())
            .collect();
        let mut wins_demod = Vec::new();
        let mut wins_uncov = Vec::new();
        for (idx, &u0) in [-0.5_f32, 0.0, 0.5].iter().enumerate() {
            let mut u_d = [0.0_f32; 16];
            u_d[0] = u0;
            u_d[1] = 0.5; // factored into pure_gain_curves -> companion matches pivot!
            wins_demod.push(SweepWindowSlice {
                start_frame: idx * win_len,
                end_frame: (idx + 1) * win_len,
                switch_opts: [0; 16],
                u_norm: u_d,
                weight: 1.0,
            });
            let mut sw_u = [0_u8; 16];
            sw_u[2] = 1; // uncovered switch companion -> deferred fallback path!
            wins_uncov.push(SweepWindowSlice {
                start_frame: idx * win_len,
                end_frame: (idx + 1) * win_len,
                switch_opts: sw_u,
                u_norm: u_d,
                weight: 1.0,
            });
        }
        let stems = [
            AfarsControlStem {
                stem_index: 0,
                is_reference_pivot: false,
                is_sweep: true,
                enabled: true,
                stem_weight: 1.0,
                switch_opts: [0; 16],
                u_norm: [0.0; 16],
                dry_l: &dry,
                dry_r: &dry,
                target_l: &dry,
                target_r: &dry,
                sweep_windows: &wins_demod,
                freeze_hold_window: None,
            },
            AfarsControlStem {
                stem_index: 1,
                is_reference_pivot: false,
                is_sweep: true,
                enabled: true,
                stem_weight: 1.0,
                switch_opts: [0; 16],
                u_norm: [0.0; 16],
                dry_l: &dry,
                dry_r: &dry,
                target_l: &dry,
                target_r: &dry,
                sweep_windows: &wins_uncov,
                freeze_hold_window: None,
            },
        ];
        let pure_curve = PureGainCurve1D {
            ctrl_idx: 1,
            pts: vec![(0.0, [0.0, 0.0]), (0.5, [0.5, 0.5])],
        };
        let cfg = AfarsHomotopyConfig {
            max_iters_per_setting: 2,
            max_eval_frames: n,
            warmup_frames: 32,
            ..AfarsHomotopyConfig::default()
        };
        let wctx = HomotopyWaveCtx {
            board_model: &model,
            stems: &stems,
            pivot_sw: &[0; 16],
            pivot_u: &[0.0; 16],
            star_theta: &[0.0, 0.0],
            star_z: &[0.0; AFARS_Z_HEAD_DIM],
            pure_gain_curves: &[pure_curve],
            meta: &meta,
            routing: &routing,
            cfg: &cfg,
        };
        let mut wave1_curves = Vec::new();
        let mut sweep_settings = Vec::new();
        let mut sweep_summaries = Vec::new();
        run_wave1b_sweeps(
            &wctx,
            &[0, 1],
            &[false, false],
            &[None, None],
            &mut wave1_curves,
            &mut sweep_settings,
            &mut sweep_summaries,
        )
        .unwrap();
        assert_eq!(wave1_curves.len(), 1);
        assert_eq!(sweep_summaries.len(), 2);
        assert!(sweep_settings.len() >= 6);
    }
}
