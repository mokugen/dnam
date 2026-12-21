//! Stage 2B per-setting `P = 0` natural-coordinate solver and 2-wave parallel star-ray homotopy
//! schedule (`ADR-0030`, `REQ-4.3`, `ref[train.pipeline.control-projection-fit]`).
//!
//! Solves each observed control setting independently on the frozen SIMO Circuit-Union board
//! `Theta_board` directly against `8-Domain UATT` (`w_mse == 0.0`) with closed-form `VarPro`
//! `z_head[0..8]` readout projection and nullspace-projected proximal gauge anchoring, exporting
//! `(\hat{\theta}^{(s)}, \hat{z}_{head}^{(s)}, d_s, B_s)` and `7,104 B` `"GRAS"` capsules with
//! `0-ULP` `1`-worker == `N`-worker determinism.

mod companion_sweep;
mod lbfgs;
mod mst;
mod muted_setting;
mod pure_gain_gauge;
mod single_setting;
mod subspace_lm;
mod sweep_curve;
pub mod sweep_rollout;
mod wave_dispatch;
mod z_head_varpro;

pub use mst::{
    HOMOTOPY_ATTENTION_TAU, anisotropic_pose_dist_sq, compute_control_salience_weights,
    predict_anisotropic_entmax_warm_start,
};
pub use single_setting::{
    MACRO_POLISH_MAX_FRAMES, MACRO_POLISH_MIN_FRAMES, MACRO_POLISH_STEPS,
    MULTIPLE_SHOOTING_NUM_SHOTS, MULTIPLE_SHOOTING_TOTAL_FRAMES, MultipleShootingPlan, SHOT_LEN_R1,
    SHOT_LEN_R2, SHOT_LEN_R3, SHOT_LEN_R4, ShootingWindow, afars_target_trust_bounds,
    build_four_regime_shooting_plan, latch_multiple_shooting_carries, latch_prefix_carry,
    requires_macro_horizon_polish, solve_single_setting_with_carry,
    solve_single_setting_with_options,
};
pub use subspace_lm::{
    ObservableSubspaceBasis, SUBSPACE_LM_GROUP_COUNT, SUBSPACE_LM_MAX_RANK, SUBSPACE_LM_MIN_RANK,
    SubspaceLmSolveOptions, group_weights_active, observable_subspace_rank_cap,
    split_uatt_four_domain_groups, uatt_four_group_root_residuals,
};
pub use z_head_varpro::{
    RADIAL_GATE_LOCK_DB, RADIAL_GATE_UNLOCK_DB, project_z_head_varpro_closed_form,
    project_z_head_varpro_with_radial_gate,
};

use dnam_kernels::SONA_V5_MAX_STRIPS;
use dnam_vm::Tier;
use dnam_vm::bin::{AFARS_MAX_TARGETS, AFARS_Z_HEAD_DIM, AfarsTargetId};

use crate::error::TrainError;
use crate::perceptual::loss::UattLossWeights;
use crate::runner::parallel::ParallelRunnerConfig;
use crate::solver::model::SonaV5ModelF64;

use super::gras_capsule::{
    AfarsGrasBuildInput, AfarsGrasCapsuleWire, GRAS_FLAG_ENABLED, GRAS_FLAG_MODE_A_SWEEP,
    GRAS_FLAG_REFERENCE_PIVOT, GRAS_FLAG_SWITCH_FLIP, GRAS_MAX_RANK,
};
use super::router::AfarsRoutingPlan;
use super::stem::{AfarsControlMeta, AfarsControlStem};
use mst::{
    build_control_space_mst_waves_weighted, controls_differing_from_pose,
    predict_mst_child_warm_start, select_homotopy_root,
};
use pure_gain_gauge::{predict_additive_multi_control_warm_start, run_phase0_pure_gain_sweeps};
use single_setting::solve_stationary_batch_with_wave1_tangents;
use sweep_rollout::SweepDynamicSummary;
use wave_dispatch::{HomotopyWaveCtx, run_wave1b_sweeps, solve_stationary_batch_parallel};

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
    /// Control count `P` hint used by `Subspace-LM` to compute `r = min(D, max(12, 2P + 6)) <= 24`.
    pub num_controls_hint: usize,
    /// Optional monotonic coreset regime boundaries `[0, r2_start, r3_start, r4_start, total_frames]`.
    pub coreset_regime_offsets: Option<[u32; 5]>,
    /// Enables stratified 4-regime `16,384`-frame warm-carried multiple-shooting when `n > 16,384`.
    pub enable_multiple_shooting: bool,
    /// Enables `4` contiguous `>= 32,768`-frame macro-horizon polish steps for temporal, dynamic,
    /// and carrier-LFO routed controls.
    pub enable_macro_polish: bool,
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
            num_controls_hint: 0,
            coreset_regime_offsets: None,
            enable_multiple_shooting: true,
            enable_macro_polish: true,
        }
    }
}

/// Converged natural-coordinate optimum and Gauss-Newton pullback factors for one observed setting.
#[derive(Clone, Debug)]
pub struct PerSettingSolveResult {
    /// Deterministic stem index matching `.dnam-proj` `stems_registry[*].chunk_id`.
    pub stem_index: u16,
    /// `true` if this setting is the declared `ReferencePivot`.
    pub is_reference_pivot: bool,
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
        if self.is_reference_pivot {
            flags |= GRAS_FLAG_REFERENCE_PIVOT;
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

/// Collects sorted unique active target slot indices routed to `moved` controls plus any slots
/// carrying non-zero warm-start offsets from `pred_th`, falling back to `0..n_coords` when empty.
fn routed_slots_for_moved(
    routing: &AfarsRoutingPlan,
    moved: &[usize],
    pred_th: &[f64],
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
    for (i, &v) in pred_th.iter().enumerate().take(n_coords) {
        if v.abs() > 1.0e-5 {
            slots.push(i);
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

/// Solves all observed control settings via control-space MST tree-depth homotopy waves rooted at
/// the max-observability Reference Pivot `w*` (`is_reference_pivot`, or loudest stationary fallback)
/// plus coupled V-fold `MODE_A_SWEEP` curve fitting with `0-ULP` `1`-worker == `N`-worker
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

    let mut effective_cfg = *cfg;
    if effective_cfg.num_controls_hint == 0 {
        effective_cfg.num_controls_hint = meta.num_controls;
    }
    let cfg = &effective_cfg;

    let mut stationary_idxs = Vec::new();
    let mut sweep_idxs = Vec::new();
    for (idx, s) in stems.iter().enumerate() {
        if !s.enabled {
            continue;
        }
        if s.is_sweep {
            sweep_idxs.push(idx);
        } else {
            stationary_idxs.push(idx);
        }
    }

    let root_idx = select_homotopy_root(stems, &stationary_idxs);
    let mut solved_by_idx: Vec<Option<PerSettingSolveResult>> = vec![None; stems.len()];

    let (pivot_sw, pivot_u, star_theta, star_z) = if let Some(ridx) = root_idx {
        let (res, _) = solve_single_setting_with_carry(
            board_model,
            &stems[ridx],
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
        solved_by_idx[ridx] = Some(res);
        (stems[ridx].switch_opts, stems[ridx].u_norm, th, zh)
    } else {
        (
            meta.default_switch_opts,
            meta.default_u_norm,
            zero_theta.clone(),
            zero_z,
        )
    };

    // Phase 0: Solve pivot-aligned `PureOutputGain` sweeps in exact closed form AND extract 36-ERB
    // companion-transfer `Slot31` curves for Halton-offset `PureOutputGain` sweeps (`P >= 3`).
    let phase0 = run_phase0_pure_gain_sweeps(
        board_model,
        stems,
        &sweep_idxs,
        &pivot_sw,
        &pivot_u,
        &star_theta,
        &star_z,
        meta,
        routing,
        cfg,
    )?;
    let pure_gain_curves = phase0.curves;
    let mut wave1_axis_curves = phase0.wave1_axis_curves;
    let sweep_solved_early = phase0.sweep_solved_early;
    let early_sweep_settings = phase0.early_settings;
    let early_sweep_summaries = phase0.early_summaries;

    // Split non-root stationary stems into Wave 1 (1-control anchors: single-switch & 1-knob
    // stops) and Wave 2 (multi-control probes: `dopt_probe_*`, multi-switch OA anchors) so all 1D
    // V-fold sweeps converge BEFORE multi-control probes and provide exact same-gauge additive
    // warm-starts `sum_c f_c(u_c)` to Wave 2.
    let mut wave1_stat_idxs = Vec::new();
    let mut wave2_stat_idxs = Vec::new();
    for &idx in &stationary_idxs {
        if Some(idx) == root_idx {
            continue;
        }
        let s = &stems[idx];
        let moved_n =
            controls_differing_from_pose(&s.switch_opts, &s.u_norm, &pivot_sw, &pivot_u, meta)
                .len();
        if moved_n <= 1 {
            wave1_stat_idxs.push(idx);
        } else {
            wave2_stat_idxs.push(idx);
        }
    }

    let wctx = HomotopyWaveCtx {
        board_model,
        stems,
        pivot_sw: &pivot_sw,
        pivot_u: &pivot_u,
        star_theta: &star_theta,
        star_z: &star_z,
        pure_gain_curves: &pure_gain_curves,
        meta,
        routing,
        cfg,
    };

    // Wave 1A: 1-control stationary anchors (1-switch & 1-knob stops) in deterministic parallel.
    let ctrl_weights = compute_control_salience_weights(routing, meta);
    if let Some(ridx) = root_idx
        && !wave1_stat_idxs.is_empty()
    {
        let mut w1_all = Vec::with_capacity(1 + wave1_stat_idxs.len());
        w1_all.push(ridx);
        w1_all.extend_from_slice(&wave1_stat_idxs);
        let waves =
            build_control_space_mst_waves_weighted(stems, &w1_all, ridx, meta, &ctrl_weights);
        for wave in waves.iter().skip(1) {
            if wave.is_empty() {
                continue;
            }
            let jobs: Vec<_> = wave
                .iter()
                .map(|&node| {
                    let s = &stems[node.stem_idx];
                    let is_sw = (0..meta.num_controls.min(16)).any(|c| {
                        meta.is_switch(c) && s.switch_opts[c] != meta.default_switch_opts[c]
                    });
                    let (pred_th, pred_z) = predict_mst_child_warm_start(
                        node,
                        root_idx,
                        stems,
                        &solved_by_idx,
                        meta,
                        &ctrl_weights,
                        n_coords,
                    );
                    (node.stem_idx, node.depth, is_sw, pred_th, pred_z)
                })
                .collect();
            for (idx, res) in solve_stationary_batch_parallel(&wctx, &jobs)? {
                solved_by_idx[idx] = Some(res);
            }
        }
    }

    // Wave 1B: All remaining 1D V-fold sweeps (recording pure 1D curves for Wave-2 warm-starts).
    let mut sweep_settings: Vec<PerSettingSolveResult> = early_sweep_settings;
    let mut sweep_summaries = Vec::with_capacity(sweep_idxs.len());
    sweep_summaries.extend(early_sweep_summaries);
    run_wave1b_sweeps(
        &wctx,
        &sweep_idxs,
        &sweep_solved_early,
        &solved_by_idx,
        &mut wave1_axis_curves,
        &mut sweep_settings,
        &mut sweep_summaries,
    )?;

    // Wave 2: Multi-control stationary probes (`dopt_probe_*`, multi-switch OA anchors), warm-
    // started additively from Wave-1 1D sweep curves & 1-switch deltas in the exact same gauge!
    if !wave2_stat_idxs.is_empty() {
        let has_additive_1d = !wave1_axis_curves.is_empty();
        if has_additive_1d {
            let jobs: Vec<_> = wave2_stat_idxs
                .iter()
                .map(|&idx| {
                    let s = &stems[idx];
                    let is_sw = (0..meta.num_controls.min(16)).any(|c| {
                        meta.is_switch(c) && s.switch_opts[c] != meta.default_switch_opts[c]
                    });
                    let (pred_th, pred_z) = predict_additive_multi_control_warm_start(
                        &s.switch_opts,
                        &s.u_norm,
                        &pivot_sw,
                        &pivot_u,
                        &star_theta,
                        &star_z,
                        &wave1_axis_curves,
                        stems,
                        &solved_by_idx,
                        meta,
                        n_coords,
                    );
                    (idx, 2_usize, is_sw, pred_th, pred_z)
                })
                .collect();
            for (idx, res) in
                solve_stationary_batch_with_wave1_tangents(&wctx, &jobs, &wave1_axis_curves)?
            {
                solved_by_idx[idx] = Some(res);
            }
        } else if let Some(ridx) = root_idx {
            let mut w2_all = Vec::with_capacity(1 + wave1_stat_idxs.len() + wave2_stat_idxs.len());
            w2_all.push(ridx);
            w2_all.extend_from_slice(&wave1_stat_idxs);
            w2_all.extend_from_slice(&wave2_stat_idxs);
            let waves =
                build_control_space_mst_waves_weighted(stems, &w2_all, ridx, meta, &ctrl_weights);
            for wave in waves.iter().skip(1) {
                let jobs: Vec<_> = wave
                    .iter()
                    .filter(|n| solved_by_idx[n.stem_idx].is_none())
                    .map(|&node| {
                        let s = &stems[node.stem_idx];
                        let is_sw = (0..meta.num_controls.min(16)).any(|c| {
                            meta.is_switch(c) && s.switch_opts[c] != meta.default_switch_opts[c]
                        });
                        let (pred_th, pred_z) = predict_mst_child_warm_start(
                            node,
                            root_idx,
                            stems,
                            &solved_by_idx,
                            meta,
                            &ctrl_weights,
                            n_coords,
                        );
                        (node.stem_idx, node.depth, is_sw, pred_th, pred_z)
                    })
                    .collect();
                if !jobs.is_empty() {
                    for (idx, res) in solve_stationary_batch_parallel(&wctx, &jobs)? {
                        solved_by_idx[idx] = Some(res);
                    }
                }
            }
        }
    }

    let mut settings: Vec<PerSettingSolveResult> =
        solved_by_idx.iter().flatten().cloned().collect();
    settings.extend(sweep_settings);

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
                is_reference_pivot: true,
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
                is_reference_pivot: false,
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
                is_reference_pivot: false,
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
                is_reference_pivot: true,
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
                is_reference_pivot: false,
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
