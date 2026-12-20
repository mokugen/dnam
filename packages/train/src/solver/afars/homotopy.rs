//! Stage 2B per-setting `P = 0` natural-coordinate solver and 2-wave parallel star-ray homotopy
//! schedule (`ADR-0030`, `REQ-4.3`, `ref[train.pipeline.control-projection-fit]`).
//!
//! Solves each observed control setting independently on the frozen SIMO Circuit-Union board
//! `Theta_board` directly against `8-Domain UATT` (`w_mse == 0.0`) with closed-form `VarPro`
//! `z_head[0..8]` readout projection and nullspace-projected proximal gauge anchoring, exporting
//! `(\hat{\theta}^{(s)}, \hat{z}_{head}^{(s)}, d_s, B_s)` and `7,104 B` `"GRAS"` capsules with
//! `0-ULP` `1`-worker == `N`-worker determinism.

mod lbfgs;
mod single_setting;
mod sweep_curve;
pub mod sweep_rollout;
mod z_head_varpro;

pub use single_setting::{afars_target_trust_bounds, solve_single_setting_with_carry};

use dnam_kernels::SONA_V5_MAX_STRIPS;
use dnam_vm::Tier;
use dnam_vm::bin::{AFARS_MAX_TARGETS, AFARS_Z_HEAD_DIM, AfarsTargetId};

use crate::error::TrainError;
use crate::perceptual::loss::UattLossWeights;
use crate::runner::parallel::{ParallelRunnerConfig, deterministic_map_ordered};
use crate::solver::model::SonaV5ModelF64;

use super::gras_capsule::{
    AfarsGrasBuildInput, AfarsGrasCapsuleWire, GRAS_FLAG_ENABLED, GRAS_FLAG_MODE_A_SWEEP,
    GRAS_FLAG_STAR_CENTER, GRAS_FLAG_SWITCH_FLIP, GRAS_MAX_RANK,
};
use super::router::AfarsRoutingPlan;
use super::stem::{AfarsControlMeta, AfarsControlStem};
use sweep_rollout::{SweepDynamicSummary, solve_mode_a_sweep_stem_warm_state};

/// Configuration for Stage 2B per-setting ray-homotopy natural-coordinate optimization.
#[derive(Clone, Copy, Debug)]
pub struct AfarsHomotopyConfig {
    /// Target model tier (`Lite..Ultra`).
    pub tier: Tier,
    /// Host `1x` sample rate in Hz (`48_000.0` canonical).
    pub sample_rate_hz: f64,
    /// Core oversampling factor (`2` live / `4` master / `1` bypass).
    pub oversample_factor: u16,
    /// Warmup frames skipped before scoring `8-Domain UATT`.
    pub warmup_frames: usize,
    /// Stereo output flag.
    pub is_stereo: bool,
    /// Maximum gradient/quasi-Newton iterations per setting (`12..=24` typical).
    pub max_iters_per_setting: usize,
    /// Nullspace-projected proximal gauge anchoring weight `lambda >= 0`.
    pub proximal_lambda: f64,
    /// `8-Domain UATT` perceptual weights (`w_mse` is forcibly cleared to `0.0`).
    pub uatt_weights: UattLossWeights,
    /// Deterministic multi-core sharding configuration (`0-ULP` `1`-thread == `N`-thread).
    pub pool_cfg: ParallelRunnerConfig,
    /// Optional host-frame cap per stem during per-setting optimization (`0` = full clip).
    pub max_eval_frames: usize,
}

impl Default for AfarsHomotopyConfig {
    fn default() -> Self {
        let mut w = UattLossWeights::homotopy_at(0.75);
        w.w_mse = 0.0;
        Self {
            tier: Tier::Lite,
            sample_rate_hz: 48_000.0,
            oversample_factor: 2,
            warmup_frames: 256,
            is_stereo: true,
            max_iters_per_setting: 14,
            proximal_lambda: 1.0e-3,
            uatt_weights: w,
            pool_cfg: ParallelRunnerConfig::default(),
            max_eval_frames: 65_536,
        }
    }
}

/// Converged natural-coordinate optimum and Gauss-Newton pullback factors for one observed setting.
#[derive(Clone, Debug)]
pub struct PerSettingSolveResult {
    /// Deterministic stem index matching `.dnam-proj` `stems_registry[*].chunk_id`.
    pub stem_index: u16,
    /// `true` if this setting is the declared `StarCenter`.
    pub is_star_center: bool,
    /// `true` if this setting came from a `MODE_A_SWEEP` window.
    pub is_sweep: bool,
    /// `true` if discrete switch options differ from declared defaults.
    pub is_switch_flip: bool,
    /// Studio enable flag carried into `"GRAS"`.
    pub enabled: bool,
    /// Studio stem weighting scalar (`>= 0.0`).
    pub stem_weight: f64,
    /// Discrete switch options active on this setting.
    pub switch_opts: [u8; 16],
    /// Normalized continuous knob coordinates in `[-1.0, +1.0]`.
    pub u_norm: [f32; 16],
    /// Converged `8-Domain UATT` loss (`w_mse == 0.0`).
    pub uatt_loss: f64,
    /// Active tier-sorted `AfarsTargetId` slots matching Arena 0.
    pub target_ids: Vec<AfarsTargetId>,
    /// Solved natural-coordinate deltas relative to `Theta_board`.
    pub theta_hat_delta: Vec<f64>,
    /// Solved per-strip `SO(8)` `z_head` readout coordinates (`[8][8]`).
    pub z_head_hat_per_strip: [[f32; AFARS_Z_HEAD_DIM]; SONA_V5_MAX_STRIPS],
    /// Non-negative precision weights for `z_head_hat_per_strip` (`[8][8]`).
    pub z_head_prec: [[f32; AFARS_Z_HEAD_DIM]; SONA_V5_MAX_STRIPS],
    /// Non-negative diagonal `8-Domain UATT` curvature weights (`len == target_ids.len()`).
    pub hess_diag: Vec<f64>,
    /// Rank-`<= 8` `8-Domain UATT` Gauss-Newton pullback factor rows (`B_s`).
    pub pullback_b_rows: Vec<Vec<f32>>,
}

impl PerSettingSolveResult {
    /// Serializes this setting's solved optimum and pullback metric into a validated `7,104 B`
    /// [`AfarsGrasCapsuleWire`].
    pub fn to_gras_capsule(
        &self,
        num_controls: usize,
        active_tier: Tier,
        board_digest: [u8; 32],
    ) -> Result<Box<AfarsGrasCapsuleWire>, TrainError> {
        let mut flags = 0_u32;
        if self.enabled {
            flags |= GRAS_FLAG_ENABLED;
        }
        if self.is_star_center {
            flags |= GRAS_FLAG_STAR_CENTER;
        }
        if self.is_sweep {
            flags |= GRAS_FLAG_MODE_A_SWEEP;
        }
        if self.is_switch_flip {
            flags |= GRAS_FLAG_SWITCH_FLIP;
        }
        let row_slices: Vec<&[f32]> = self
            .pullback_b_rows
            .iter()
            .take(GRAS_MAX_RANK)
            .map(Vec::as_slice)
            .collect();
        AfarsGrasCapsuleWire::from_components(&AfarsGrasBuildInput {
            stem_index: self.stem_index,
            flags,
            num_controls: num_controls.min(16) as u8,
            active_tier: active_tier.index() as u8,
            switch_opts: self.switch_opts,
            u_norm: self.u_norm,
            stem_weight: self.stem_weight,
            uatt_loss: self.uatt_loss,
            board_digest,
            target_ids: &self.target_ids,
            theta_hat_delta: &self.theta_hat_delta,
            z_head_hat_per_strip: self.z_head_hat_per_strip,
            z_head_prec: self.z_head_prec,
            hess_diag: &self.hess_diag,
            pullback_b_rows: &row_slices,
        })
    }
}

/// Output of the complete Stage 2B 2-wave star-ray parallel homotopy solve across all stems.
#[derive(Clone, Debug)]
pub struct TwoWaveHomotopyResult {
    /// All converged per-setting results (stationary stems + any decoded `MODE_A_SWEEP` windows).
    pub settings: Vec<PerSettingSolveResult>,
    /// Extracted dynamic sweep summaries from `MODE_A_SWEEP` stems (if any).
    pub sweep_summaries: Vec<SweepDynamicSummary>,
}

/// Collects sorted unique active target slot indices routed to the controls moved on a setting,
/// falling back to all `0..n_coords` when `moved` is empty or has no routed slots.
fn routed_slots_for_moved(
    routing: &AfarsRoutingPlan,
    moved: &[usize],
    n_coords: usize,
) -> Vec<usize> {
    if moved.is_empty() {
        return (0..n_coords).collect();
    }
    let mut slots = Vec::new();
    for &c in moved {
        if let Some(cs) = routing.per_ctrl_slots.get(c) {
            slots.extend(cs.iter().copied().filter(|&s| s < n_coords));
        }
    }
    slots.sort_unstable();
    slots.dedup();
    if slots.is_empty() {
        (0..n_coords).collect()
    } else {
        slots
    }
}

/// Scatters a setting result solved on a routed subset `slots` back onto the full `0..n_coords`
/// target registry (leaving unrouted targets strictly `0.0`).
fn expand_subset_result(
    mut sub: PerSettingSolveResult,
    slots: &[usize],
    full_ids: &[AfarsTargetId],
) -> PerSettingSolveResult {
    let n_coords = full_ids.len();
    if slots.len() == n_coords {
        return sub;
    }
    let mut theta = vec![0.0_f64; n_coords];
    let mut hess_diag = vec![1.0e-4_f64; n_coords];
    for (sub_i, &full_i) in slots.iter().enumerate() {
        if sub_i < sub.theta_hat_delta.len() && full_i < n_coords {
            theta[full_i] = sub.theta_hat_delta[sub_i];
        }
        if sub_i < sub.hess_diag.len() && full_i < n_coords {
            hess_diag[full_i] = sub.hess_diag[sub_i];
        }
    }
    let pullback_b_rows: Vec<Vec<f32>> = sub
        .pullback_b_rows
        .into_iter()
        .map(|row| {
            let mut full_row = vec![0.0_f32; n_coords];
            for (sub_i, &full_i) in slots.iter().enumerate() {
                if sub_i < row.len() && full_i < n_coords {
                    full_row[full_i] = row[sub_i];
                }
            }
            full_row
        })
        .collect();
    sub.target_ids = full_ids.to_vec();
    sub.theta_hat_delta = theta;
    sub.hess_diag = hess_diag;
    sub.pullback_b_rows = pullback_b_rows;
    sub
}

/// Solves all observed control settings via the 2-wave parallel star-ray homotopy schedule
/// (`StarCenter` anchor -> inner ray knots & 1-switch flips -> outer endpoints & coupled 2D/3D
/// corners + warm-state `MODE_A_SWEEP` rollout) with `0-ULP` `1`-worker == `N`-worker
/// determinism (`REQ-4.3`, `ADR-0030`).
pub fn solve_stems_two_wave_homotopy(
    board_model: &SonaV5ModelF64,
    stems: &[AfarsControlStem<'_>],
    meta: &AfarsControlMeta,
    routing: &AfarsRoutingPlan,
    cfg: &AfarsHomotopyConfig,
) -> Result<TwoWaveHomotopyResult, TrainError> {
    let n_coords = routing.target_ids.len().min(AFARS_MAX_TARGETS);
    let zero_theta = vec![0.0_f64; n_coords];
    let zero_z = [0.0_f64; AFARS_Z_HEAD_DIM];

    let mut star_idx: Option<usize> = None;
    let mut stationary_idxs = Vec::new();
    let mut sweep_idxs = Vec::new();
    for (idx, s) in stems.iter().enumerate() {
        if !s.enabled {
            continue;
        }
        if s.is_sweep {
            sweep_idxs.push(idx);
        } else {
            if s.is_star_center && star_idx.is_none() {
                star_idx = Some(idx);
            }
            stationary_idxs.push(idx);
        }
    }

    let mut solved_by_idx: Vec<Option<PerSettingSolveResult>> = vec![None; stems.len()];

    let (star_theta, star_z) = if let Some(sidx) = star_idx {
        let (res, _) = solve_single_setting_with_carry(
            board_model,
            &stems[sidx],
            &routing.target_ids,
            &routing.target_kinds,
            &zero_theta,
            &zero_z,
            None,
            false,
            cfg,
        )?;
        let th = res.theta_hat_delta.clone();
        let mut zh = [0.0_f64; AFARS_Z_HEAD_DIM];
        for k in 0..AFARS_Z_HEAD_DIM {
            zh[k] = f64::from(res.z_head_hat_per_strip[0][k]);
        }
        solved_by_idx[sidx] = Some(res);
        (th, zh)
    } else {
        (zero_theta.clone(), zero_z)
    };

    let mut ray_innermost: std::collections::BTreeMap<(usize, i8), (usize, f32)> =
        std::collections::BTreeMap::new();
    let mut inner_batch_idxs: Vec<(usize, bool)> = Vec::new();
    let mut outer_batch_idxs: Vec<(usize, bool)> = Vec::new();

    for &idx in &stationary_idxs {
        if Some(idx) == star_idx {
            continue;
        }
        let s = &stems[idx];
        let moved = meta.moved_controls_from_default(&s.switch_opts, &s.u_norm);
        if moved.len() == 1 {
            let c = moved[0];
            if meta.is_switch(c) {
                inner_batch_idxs.push((idx, true));
            } else {
                let du = s.u_norm[c] - meta.default_u_norm[c];
                let dir = if du >= 0.0 { 1_i8 } else { -1_i8 };
                let dist = du.abs();
                let key = (c, dir);
                match ray_innermost.get(&key).copied() {
                    Some((_, best_d)) if dist >= best_d => {}
                    _ => {
                        ray_innermost.insert(key, (idx, dist));
                    }
                }
            }
        }
    }
    let inner_set: std::collections::BTreeSet<usize> =
        ray_innermost.values().map(|&(idx, _)| idx).collect();
    for &idx in &stationary_idxs {
        if Some(idx) == star_idx || inner_batch_idxs.iter().any(|&(w, _)| w == idx) {
            continue;
        }
        let s = &stems[idx];
        let moved = meta.moved_controls_from_default(&s.switch_opts, &s.u_norm);
        let is_sw = moved.iter().any(|&c| meta.is_switch(c));
        if inner_set.contains(&idx) {
            inner_batch_idxs.push((idx, is_sw));
        } else {
            outer_batch_idxs.push((idx, is_sw));
        }
    }

    // Inner homotopy batch (parallel deterministic): warm-started from StarCenter, masked strictly
    // to the union of routed target slots for the moved control(s) (`REQ-1.6`).
    let inner_out = deterministic_map_ordered(inner_batch_idxs.len(), cfg.pool_cfg, |pos| {
        let (idx, is_sw) = inner_batch_idxs[pos];
        let s = &stems[idx];
        let moved = meta.moved_controls_from_default(&s.switch_opts, &s.u_norm);
        let slots = routed_slots_for_moved(routing, &moved, n_coords);
        let sub_ids: Vec<AfarsTargetId> = slots.iter().map(|&i| routing.target_ids[i]).collect();
        let sub_kinds: Vec<_> = slots.iter().map(|&i| routing.target_kinds[i]).collect();
        let sub_pred: Vec<f64> = slots.iter().map(|&i| star_theta[i]).collect();
        let (res, _) = solve_single_setting_with_carry(
            board_model,
            s,
            &sub_ids,
            &sub_kinds,
            &sub_pred,
            &star_z,
            None,
            is_sw,
            cfg,
        )?;
        Ok((
            idx,
            expand_subset_result(res, &slots, &routing.target_ids[..n_coords]),
        ))
    })?;
    for (idx, res) in inner_out {
        solved_by_idx[idx] = Some(res);
    }

    // Build ray-secant & additive-ANOVA predictors for outer ray knots & coupled corners.
    let outer_preds: Vec<(usize, bool, Vec<f64>, [f64; AFARS_Z_HEAD_DIM])> = outer_batch_idxs
        .iter()
        .map(|&(idx, is_sw)| {
            let s = &stems[idx];
            let moved = meta.moved_controls_from_default(&s.switch_opts, &s.u_norm);
            let mut pred_th = star_theta.clone();
            let mut pred_z = star_z;

            if moved.len() == 1 && !meta.is_switch(moved[0]) {
                let c = moved[0];
                let du = s.u_norm[c] - meta.default_u_norm[c];
                let dir = if du >= 0.0 { 1_i8 } else { -1_i8 };
                if let Some(&(in_idx, in_dist)) = ray_innermost.get(&(c, dir))
                    && in_dist > 1.0e-4
                    && let Some(in_res) = &solved_by_idx[in_idx]
                {
                    let scale = (f64::from(du.abs()) / f64::from(in_dist)).clamp(0.5, 2.5);
                    for i in 0..n_coords {
                        pred_th[i] =
                            star_theta[i] + scale * (in_res.theta_hat_delta[i] - star_theta[i]);
                    }
                    for k in 0..AFARS_Z_HEAD_DIM {
                        pred_z[k] = star_z[k]
                            + scale * (f64::from(in_res.z_head_hat_per_strip[0][k]) - star_z[k]);
                    }
                }
            } else {
                for &c in &moved {
                    if meta.is_switch(c) {
                        if let Some((sw_idx, _)) = inner_batch_idxs.iter().find(|&&(widx, w_sw)| {
                            w_sw && stems[widx].switch_opts[c] == s.switch_opts[c]
                        }) && let Some(sw_res) = &solved_by_idx[*sw_idx]
                        {
                            for i in 0..n_coords {
                                pred_th[i] += sw_res.theta_hat_delta[i] - star_theta[i];
                            }
                            for k in 0..AFARS_Z_HEAD_DIM {
                                pred_z[k] +=
                                    f64::from(sw_res.z_head_hat_per_strip[0][k]) - star_z[k];
                            }
                        }
                    } else {
                        let du = s.u_norm[c] - meta.default_u_norm[c];
                        let dir = if du >= 0.0 { 1_i8 } else { -1_i8 };
                        if let Some(&(in_idx, in_dist)) = ray_innermost.get(&(c, dir))
                            && in_dist > 1.0e-4
                            && let Some(in_res) = &solved_by_idx[in_idx]
                        {
                            let scale = (f64::from(du.abs()) / f64::from(in_dist)).clamp(0.25, 2.0);
                            for i in 0..n_coords {
                                pred_th[i] += scale * (in_res.theta_hat_delta[i] - star_theta[i]);
                            }
                            for k in 0..AFARS_Z_HEAD_DIM {
                                pred_z[k] += scale
                                    * (f64::from(in_res.z_head_hat_per_strip[0][k]) - star_z[k]);
                            }
                        }
                    }
                }
            }
            (idx, is_sw, pred_th, pred_z)
        })
        .collect();

    // Outer homotopy batch (parallel deterministic): outer ray knots & coupled corners.
    let outer_out = deterministic_map_ordered(outer_preds.len(), cfg.pool_cfg, |pos| {
        let (idx, is_sw, ref pred_th, pred_z) = outer_preds[pos];
        let s = &stems[idx];
        let moved = meta.moved_controls_from_default(&s.switch_opts, &s.u_norm);
        let slots = routed_slots_for_moved(routing, &moved, n_coords);
        let sub_ids: Vec<AfarsTargetId> = slots.iter().map(|&i| routing.target_ids[i]).collect();
        let sub_kinds: Vec<_> = slots.iter().map(|&i| routing.target_kinds[i]).collect();
        let sub_pred: Vec<f64> = slots.iter().map(|&i| pred_th[i]).collect();
        let (res, _) = solve_single_setting_with_carry(
            board_model,
            s,
            &sub_ids,
            &sub_kinds,
            &sub_pred,
            &pred_z,
            None,
            is_sw,
            cfg,
        )?;
        Ok((
            idx,
            expand_subset_result(res, &slots, &routing.target_ids[..n_coords]),
        ))
    })?;
    for (idx, res) in outer_out {
        solved_by_idx[idx] = Some(res);
    }

    let mut settings: Vec<PerSettingSolveResult> = solved_by_idx.into_iter().flatten().collect();
    let mut sweep_summaries = Vec::with_capacity(sweep_idxs.len());

    for &sidx in &sweep_idxs {
        let s = &stems[sidx];
        let mut sweep_moved: Vec<usize> = s
            .sweep_windows
            .iter()
            .flat_map(|w| meta.moved_controls_from_default(&w.switch_opts, &w.u_norm))
            .collect();
        sweep_moved.sort_unstable();
        sweep_moved.dedup();
        let slots = routed_slots_for_moved(routing, &sweep_moved, n_coords);
        let sub_ids: Vec<AfarsTargetId> = slots.iter().map(|&i| routing.target_ids[i]).collect();
        let sub_kinds: Vec<_> = slots.iter().map(|&i| routing.target_kinds[i]).collect();
        let sub_pred: Vec<f64> = slots.iter().map(|&i| star_theta[i]).collect();
        let out = solve_mode_a_sweep_stem_warm_state(
            board_model,
            s,
            meta,
            &sub_ids,
            &sub_kinds,
            &sub_pred,
            &star_z,
            cfg,
        )?;
        settings.extend(
            out.window_results
                .into_iter()
                .map(|r| expand_subset_result(r, &slots, &routing.target_ids[..n_coords])),
        );
        sweep_summaries.push(out.dynamic_summary);
    }

    Ok(TwoWaveHomotopyResult {
        settings,
        sweep_summaries,
    })
}

#[cfg(test)]
mod tests {
    use core::f64::consts::TAU;

    use super::*;
    use crate::solver::afars::board::{CircuitUnionBoardConfig, build_simo_circuit_union_board};
    use crate::solver::afars::router::route_controls_from_audio_observables;
    use crate::solver::eval::{SonaV5EvalConfig, eval_v5_model_forward};

    #[test]
    fn test_two_wave_homotopy_1w_vs_4w_0ulp_determinism_and_gras_roundtrip() {
        let sr = 48_000.0;
        let n = 4_096;
        let dry: Vec<f64> = (0..n)
            .map(|i| {
                let t = (i as f64) / sr;
                0.35 * (TAU * 220.0 * t).sin() + 0.25 * (TAU * 1_180.0 * t).cos()
            })
            .collect();

        let mut target_base = SonaV5ModelF64::new(sr);
        target_base.oversample_factor = 1;
        target_base.strips[0].w_in_mid = [0.6, 0.4, 0.3, 0.2];
        target_base.strips[0].w_ro_lr[0][16] = 0.7;
        target_base.strips[0].w_ro_lr[1][16] = 0.7;

        let eval_cfg = SonaV5EvalConfig {
            tier: Tier::Lite,
            sample_rate_hz: sr,
            oversample_factor: 1,
            ..SonaV5EvalConfig::default()
        };
        let y_star = eval_v5_model_forward(&target_base, &dry, &dry, &eval_cfg).unwrap();

        let mut m_mid = target_base.clone();
        m_mid.strips[0].w_ro_lr[0][16] = 0.95;
        m_mid.strips[0].w_ro_lr[1][16] = 0.95;
        let y_mid = eval_v5_model_forward(&m_mid, &dry, &dry, &eval_cfg).unwrap();

        let mut m_hi = target_base.clone();
        m_hi.strips[0].w_ro_lr[0][16] = 1.25;
        m_hi.strips[0].w_ro_lr[1][16] = 1.25;
        let y_hi = eval_v5_model_forward(&m_hi, &dry, &dry, &eval_cfg).unwrap();

        let mk_u = |v: f32| {
            let mut u = [0.0_f32; 16];
            u[0] = v;
            u
        };
        let stems = [
            AfarsControlStem {
                stem_index: 0,
                is_star_center: true,
                is_sweep: false,
                enabled: true,
                stem_weight: 1.0,
                switch_opts: [0; 16],
                u_norm: mk_u(0.0),
                dry_l: &dry,
                dry_r: &dry,
                target_l: &y_star.out_l,
                target_r: &y_star.out_r,
                sweep_windows: &[],
                freeze_hold_window: None,
            },
            AfarsControlStem {
                stem_index: 1,
                is_star_center: false,
                is_sweep: false,
                enabled: true,
                stem_weight: 1.0,
                switch_opts: [0; 16],
                u_norm: mk_u(0.5),
                dry_l: &dry,
                dry_r: &dry,
                target_l: &y_mid.out_l,
                target_r: &y_mid.out_r,
                sweep_windows: &[],
                freeze_hold_window: None,
            },
            AfarsControlStem {
                stem_index: 2,
                is_star_center: false,
                is_sweep: false,
                enabled: true,
                stem_weight: 1.0,
                switch_opts: [0; 16],
                u_norm: mk_u(1.0),
                dry_l: &dry,
                dry_r: &dry,
                target_l: &y_hi.out_l,
                target_r: &y_hi.out_r,
                sweep_windows: &[],
                freeze_hold_window: None,
            },
        ];

        let meta = AfarsControlMeta {
            num_controls: 1,
            ..AfarsControlMeta::default()
        };
        let board = build_simo_circuit_union_board(
            Some(&target_base),
            &stems,
            &meta,
            CircuitUnionBoardConfig {
                tier: Tier::Lite,
                sample_rate_hz: sr,
                oversample_factor: 1,
                is_stereo: false,
                ..CircuitUnionBoardConfig::default()
            },
        )
        .unwrap();
        let routing =
            route_controls_from_audio_observables(&board, &stems, &meta, Tier::Lite, false);

        let cfg_1w = AfarsHomotopyConfig {
            tier: Tier::Lite,
            sample_rate_hz: sr,
            oversample_factor: 1,
            is_stereo: false,
            max_iters_per_setting: 4,
            pool_cfg: ParallelRunnerConfig::single_thread(),
            ..AfarsHomotopyConfig::default()
        };
        let cfg_4w = AfarsHomotopyConfig {
            pool_cfg: ParallelRunnerConfig::with_threads(4),
            ..cfg_1w
        };

        let r1 =
            solve_stems_two_wave_homotopy(&board.board_model, &stems, &meta, &routing, &cfg_1w)
                .unwrap();
        let r4 =
            solve_stems_two_wave_homotopy(&board.board_model, &stems, &meta, &routing, &cfg_4w)
                .unwrap();
        assert_eq!(r1.settings.len(), 3);
        assert_eq!(r4.settings.len(), 3);
        for (a, b) in r1.settings.iter().zip(&r4.settings) {
            assert_eq!(a.theta_hat_delta, b.theta_hat_delta, "0-ULP 1w vs 4w");
            assert_eq!(
                a.z_head_hat_per_strip, b.z_head_hat_per_strip,
                "0-ULP z_head"
            );
            let cap = a
                .to_gras_capsule(1, Tier::Lite, board.board_digest)
                .unwrap();
            cap.validate().unwrap();
            assert_eq!(zerocopy::IntoBytes::as_bytes(cap.as_ref()).len(), 7_104);
        }
    }

    #[test]
    fn test_single_setting_1pole_lp_switch_convergence_depth() {
        let sr = 48_000.0;
        let n = 4_096;
        let mut dry = vec![0.0_f64; n];
        let freqs = [
            63.0, 110.0, 196.0, 330.0, 587.0, 1_046.0, 1_864.0, 3_322.0, 5_919.0, 10_548.0,
            15_800.0,
        ];
        for (idx, &f) in freqs.iter().enumerate() {
            let phi = (idx as f64) * 1.13;
            for (i, d) in dry.iter_mut().enumerate() {
                *d += 0.045 * (TAU * f * (i as f64) / sr + phi).sin();
            }
        }
        let pdc = crate::CORE_PDC_BYPASS_1X;
        let mut y_star = vec![0.0_f64; n];
        let mut y_sw1 = vec![0.0_f64; n];
        let mut lp = 0.0_f64;
        for i in 0..n {
            let nl = 0.5525 * dry[i];
            lp = 0.55 * nl + 0.45 * lp;
            if i + pdc < n {
                y_star[i + pdc] = nl;
                y_sw1[i + pdc] = lp;
            }
        }
        let mut seed = SonaV5ModelF64::new(sr);
        seed.oversample_factor = 1;
        seed.header_flags &= !dnam_vm::bin::DNBN_FLAG_STEREO_OUT;
        crate::solver::booster::set_strip_unity_passthrough(&mut seed.strips[0]);
        seed.strips[0].w_ro_lr = [[0.0; 28]; 2];
        seed.g_di_lr = [0.5525, 0.5525];

        let sw_desc = dnam_vm::control::ControlClampDescriptor {
            ctrl_kind: 1,
            active_options_mask: 0b11,
            safe_max_base: 1.0,
            ..dnam_vm::control::ControlClampDescriptor::default()
        };
        let descs = vec![sw_desc.to_wire()];
        let meta = AfarsControlMeta::from_descriptors(&descs);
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
                dry_l: &dry,
                dry_r: &dry,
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
                    let mut s = [0; 16];
                    s[0] = 1;
                    s
                },
                u_norm: [0.0; 16],
                dry_l: &dry,
                dry_r: &dry,
                target_l: &y_sw1,
                target_r: &y_sw1,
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
                target_pdc_samples: pdc,
                ..CircuitUnionBoardConfig::default()
            },
        )
        .unwrap();
        let routing =
            route_controls_from_audio_observables(&board, &stems, &meta, Tier::Lite, false);
        let cfg = AfarsHomotopyConfig {
            tier: Tier::Lite,
            sample_rate_hz: sr,
            oversample_factor: 1,
            is_stereo: false,
            max_iters_per_setting: 40,
            ..AfarsHomotopyConfig::default()
        };
        let zero_th = vec![0.0_f64; routing.target_ids.len()];
        let (res, _) = solve_single_setting_with_carry(
            &board.board_model,
            &stems[1],
            &routing.target_ids,
            &routing.target_kinds,
            &zero_th,
            &[0.0; AFARS_Z_HEAD_DIM],
            None,
            true,
            &cfg,
        )
        .unwrap();
        let eval_cfg = SonaV5EvalConfig {
            tier: Tier::Lite,
            sample_rate_hz: sr,
            oversample_factor: 1,
            ..SonaV5EvalConfig::default()
        };
        let z64 = res.z_head_hat_per_strip[0].map(f64::from);
        let app = crate::solver::afars::ctrl_latch::apply_afars_targets_to_model_f64(
            &board.board_model,
            &eval_cfg,
            &routing.target_kinds,
            &res.theta_hat_delta,
            &z64,
        );
        let fwd = eval_v5_model_forward(&app.model, &dry, &dry, &app.eval_cfg).unwrap();
        let mut err = 0.0_f64;
        let mut ref_e = 1.0e-12_f64;
        for (&p, &t) in fwd.out_l[256..].iter().zip(&y_sw1[256..]) {
            let d = p - t;
            err += d * d;
            ref_e += t * t;
        }
        let pl_db = 10.0 * (err / ref_e).max(1.0e-12).log10();
        assert!(
            pl_db <= -25.0,
            "1-pole LP switch 40-iter convergence: pl_db={pl_db:.2}dB uatt={:.5}",
            res.uatt_loss,
        );
    }
}
