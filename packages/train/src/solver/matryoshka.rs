//! Unified Progressive Multi-Stem Matryoshka Circuit-Board Solver (`t = 0 (Lite) -> 1 (Full) ->
//! 2 (Pro) -> 3 (Ultra)`) unifying `P = 0` (`M = 1`, `0` controls) and `P >= 1` (`M >= 2` stems)
//! into a single tier-causal loop (`ADR-0030`, `REQ-1.6`, `REQ-5.3`, `REQ-5.5`, `REQ-5.6`).
//!
//! At each tier `t = 0..=3`:
//! 1. **Prefix Trajectory Cache (`0-ULP` `REQ-5.6`):** Locks frozen wire-evaluated lower-tier
//!    trajectories `y_hat_m^{(<t)}` across all `M` enabled stems (`strip_dnam_bin_to_tier` exact).
//! 2. **Multi-Stem Topological Strip Optimization (`K_rep <= 4` via `1.5-Entmax`):** Optimizes
//!    newly unlocked strip(s) (`Strip 0`, `Strip 1`, `Strips 2..3`, `Strips 4..7`) across parallel
//!    ERB residual, serial `w_hwy` preamp cascade, Hadamard/`PARAFAC` `M_0`, and tier-causal `v_T`
//!    topologies using Multi-RHS `GNvpro` + `Poincaré H^2` + `H_diff` + `Babai` wire-snap.
//! 3. **Tier-Sliced Full-Coreset `AFARS` Solve (`P >= 1`):** At `t = 0`, runs Circuit-Union board,
//!    Wave-1->2/3 nullspace ANOVA consensus, De Boor/warped cliques/BGS, `< 1 ms` Kronecker
//!    `z_head` Functional-`VarPro`, and `SO(7)` SpinQuant (`Head 0` pinned `0-ULP` at `1.0`) with
//!    dual `fp16` Babai. At `t = 1..3`, solves full-coreset upper-strip `w_ro_head[s]` and
//!    exclusive tier-`t` `AFARS` target slices (`tier_target_end[t-1]..tier_target_end[t]`) under
//!    strict cross-stem JND monotonicity gating.
//! 4. **Locked `Ultra` `STAT` (`uplo='U'`) & De-Blurred `CTLC` Writeback:** Refreshes converged
//!    settings via `writeback_afars_z_head_to_settings` before `"CTLC"` emission and contracts
//!    Block-Triangular `STAT` directly from the final locked `Ultra` board.

mod prefix_cache;
mod tier_afars;
mod tier_strips;

use dnam_vm::Tier;
use dnam_vm::bin::AFARS_Z_HEAD_DIM;

use crate::error::TrainError;
use crate::perceptual::uatt::{UattTierSummary, check_uatt_adjacent_monotone};
use crate::runner::TrainRunner;
use crate::solver::afars::assemble::{
    KroneckerZHeadPolishConfig, KroneckerZHeadPolishReport, writeback_afars_z_head_to_settings,
};
use crate::solver::afars::homotopy::sweep_rollout::SweepDynamicSummary;
use crate::solver::afars::homotopy::{AfarsHomotopyConfig, PerSettingSolveResult};
use crate::solver::afars::ro_head_svd::{SpinQuantGaugeConfig, SpinQuantGaugeReport};
use crate::solver::afars::stem::{AfarsControlMeta, AfarsControlStem};
use crate::solver::booster::cert_gate::FullCoresetCertGate;
use crate::solver::booster::lite_stage::{BoosterLiteStageOutput, run_booster_lite_stage};
use crate::solver::booster::{
    ConstructiveBoosterConfig, find_top_erb_residual_peaks, snap_tier_to_exact_wire,
    zero_init_additive_tier,
};
use crate::solver::eval::{SonaV5EvalConfig, eval_v5_model_forward};
use crate::solver::model::{SonaV5ModelF64, StereoTrainingPairs, encode_v5_model_to_dnam_bin};
use crate::solver::stat::{BlockTriangularStatPayload, contract_v5_stat_from_basis};
use crate::solver::varpro::{extract_v5_basis_matrix_1x, filter_basis_by_t_reflections};

use prefix_cache::{MatryoshkaPrefixCache, PrefixCacheBuildSpec};
use tier_afars::{
    LiteAfarsSolveCtx, LiteAfarsState, UpperTierAfarsCtx,
    solve_lite_tier_afars_spinquant_kronecker, solve_upper_tier_afars_and_gate,
};
use tier_strips::{TierStripsInput, optimize_matryoshka_tier_strips};

/// Configuration for [`run_unified_matryoshka_circuit_board_solver`].
#[derive(Clone, Debug)]
pub struct MatryoshkaSolverConfig {
    /// Core constructive strip booster settings (`sample_rate_hz`, `oversample_factor`, steps, etc.).
    pub booster: ConstructiveBoosterConfig,
    /// Multi-stem `AFARS` homotopy solver configuration (`Subspace-LM` + Wave-1->2/3 consensus).
    pub homotopy: AfarsHomotopyConfig,
    /// `< 1 ms` Block-Kronecker `z_head` Functional-`VarPro` polish configuration.
    pub kronecker: KroneckerZHeadPolishConfig,
    /// `SO(7)` SpinQuant Cayley-Hadamard gauge + dual `fp16` Babai configuration.
    pub spinquant: SpinQuantGaugeConfig,
    /// Fast contract-test mode (`max_polish_iters <= 1`), bounding upper-tier slice eval frames.
    pub fast_mode: bool,
    /// Preserve `ReferencePivot` `Lite` physical strip backbone at `0-ULP` when `true`.
    pub preserve_backbone_0ulp: bool,
    /// Maximum per-stem evaluation frames for cross-stem monotonicity checks (`0` = full clip).
    pub cross_stem_max_eval_frames: usize,
    /// Core `Live 2x` PDC sample offset already applied to aligned stem targets (`20` canonical).
    pub target_pdc_samples: usize,
}

impl Default for MatryoshkaSolverConfig {
    fn default() -> Self {
        Self {
            booster: ConstructiveBoosterConfig::default(),
            homotopy: AfarsHomotopyConfig::default(),
            kronecker: KroneckerZHeadPolishConfig::default(),
            spinquant: SpinQuantGaugeConfig::default(),
            fast_mode: false,
            preserve_backbone_0ulp: false,
            cross_stem_max_eval_frames: 65_536,
            target_pdc_samples: crate::solver::eval::CORE_PDC_LIVE_2X,
        }
    }
}

/// Decision recorded for one upper tier (`Full`, `Pro`, `Ultra`) of the Matryoshka loop.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MatryoshkaTierDecision {
    /// Target tier (`Full`, `Pro`, or `Ultra`).
    pub tier: Tier,
    /// `true` when newly unlocked strip(s)/reflection(s) improved without regressing any stem.
    pub accepted_strips: bool,
    /// `true` when tier-`t`'s exclusive `AFARS` target slice was accepted on top of lower tiers.
    pub accepted_afars_slice: bool,
    /// Number of newly unlocked `AFARS` target slots appended at `tier`.
    pub added_afars_targets: usize,
    /// Number of stems verified for JND monotonicity at `tier`.
    pub stems_checked: usize,
}

/// Complete output of [`run_unified_matryoshka_circuit_board_solver`].
#[derive(Clone, Debug)]
pub struct MatryoshkaSolverResult {
    /// Final locked `SONA v5.0` model (`Arena 0..3`, `Lite ⊂ Full ⊂ Pro ⊂ Ultra`).
    pub model: SonaV5ModelF64,
    /// Serialized `v5.0` `.dnam-bin` bytes (`0-ULP` prefix-strippable across all 4 tiers).
    pub dnam_bin: Vec<u8>,
    /// Frozen-feature Block-Triangular `uplo='U'` `STAT` sufficient statistics from final `Ultra`.
    pub stat_payload: BlockTriangularStatPayload,
    /// `ReferencePivot` `8-Domain UATT` summaries for `[Lite, Full, Pro, Ultra]`.
    pub tier_summaries: [UattTierSummary; 4],
    /// Locked `Arena 0` `Phi_0` cache footprint in bytes (`<= 12 MiB`).
    pub phi0_cache_bytes: usize,
    /// JND-guarded adjacent-tier monotonicity flag on `ReferencePivot`.
    pub adjacent_monotone_ok: bool,
    /// Final converged per-setting results with de-blurred `z_head` & `diag(A_w)` written back,
    /// ready for `7,104 B` `"CTLC"` capsule emission (`empty` when `P = 0`).
    pub converged_settings: Vec<PerSettingSolveResult>,
    /// Absorbed Level-0 origin-shift target deltas (`empty` when `P = 0`).
    pub absorbed_deltas: Vec<f64>,
    /// Absorbed Level-0 `Strip 0` `z_head[0..8]` offsets (`0.0` when `P = 0`).
    pub absorbed_z_head: [f64; AFARS_Z_HEAD_DIM],
    /// Dynamic sweep inertia / LFO wake summaries extracted from `MODE_A_SWEEP` stems.
    pub sweep_summaries: Vec<SweepDynamicSummary>,
    /// Per-tier decisions for `[Full, Pro, Ultra]`.
    pub tier_decisions: [MatryoshkaTierDecision; 3],
    /// Optional `< 1 ms` Block-Kronecker `z_head` polish diagnostic report (`Some` when `P >= 1`).
    pub kronecker_report: Option<KroneckerZHeadPolishReport>,
    /// Optional `SO(7)` SpinQuant + dual-`fp16` Babai diagnostic report (`Some` when `P >= 1`).
    pub spinquant_report: Option<SpinQuantGaugeReport>,
}

/// Executes the unified progressive `t = 0 (Lite) -> 1 (Full) -> 2 (Pro) -> 3 (Ultra)` Multi-Stem
/// Matryoshka Circuit-Board solver for both `P = 0` (`stems.is_empty()` or `meta.num_controls == 0`)
/// and `P >= 1` (`M >= 2` stems) (`ADR-0030`, `REQ-1.6`, `REQ-5.3`, `REQ-5.5`, `REQ-5.6`).
pub fn run_unified_matryoshka_circuit_board_solver(
    pivot: StereoTrainingPairs<'_>,
    stems: &[AfarsControlStem<'_>],
    meta: &AfarsControlMeta,
    cfg: &MatryoshkaSolverConfig,
    runner: Option<&TrainRunner>,
) -> Result<MatryoshkaSolverResult, TrainError> {
    let n = pivot
        .in_l
        .len()
        .min(pivot.in_r.len())
        .min(pivot.target_l.len())
        .min(pivot.target_r.len());
    if n < 256 {
        return Err(TrainError::InvalidDimensions {
            context: "run_unified_matryoshka_circuit_board_solver: min frames",
            expected: 256,
            actual: n,
        });
    }
    let dl = &pivot.in_l[..n];
    let dr = &pivot.in_r[..n];
    let tl = &pivot.target_l[..n];
    let tr = &pivot.target_r[..n];

    let parametric_active =
        meta.num_controls > 0 && stems.iter().any(|s| s.enabled && !s.is_reference_pivot);

    // =========================================================================
    // Stage t = 0: Lite (Arena 0) — Pass-0/Pass-1/Lite Pool + optional AFARS/Kronecker/SpinQuant
    // =========================================================================
    let BoosterLiteStageOutput {
        mut cur_model,
        mut sum_lite,
        phi0_locked: _,
        phi0_cache_bytes,
        dry_guide,
        uatt_eval,
        uatt_master: uatt_master_owned,
        acoustic_spec,
        er_pool,
        tpq_handoff,
        pass1_modal_valid,
        pass1_is_pure_lti,
        lite_used_unity_g0,
        pss_period_frames,
        eff_lock_dynamics,
    } = run_booster_lite_stage(dl, dr, tl, tr, &cfg.booster)?;
    let uatt_master = uatt_master_owned.as_ref();

    let mut afars_state: Option<LiteAfarsState> = if parametric_active {
        let state = solve_lite_tier_afars_spinquant_kronecker(
            &cur_model,
            stems,
            meta,
            &LiteAfarsSolveCtx {
                sample_rate_hz: cfg.booster.sample_rate_hz,
                oversample_factor: cfg.booster.oversample_factor,
                warmup_frames: cfg.booster.warmup_frames.min(n / 4),
                is_stereo: cfg.booster.is_stereo,
                target_pdc_samples: cfg.target_pdc_samples,
                homotopy_cfg: &cfg.homotopy,
                kronecker_cfg: &cfg.kronecker,
                spinquant_cfg: &cfg.spinquant,
                preserve_backbone_0ulp: cfg.preserve_backbone_0ulp,
            },
        )?;
        cur_model = state.model.clone();
        // Refresh pivot Lite UATT summary after Arena 0 origin-shift/SpinQuant lock.
        let fwd0 = eval_v5_model_forward(
            &cur_model,
            dl,
            dr,
            &SonaV5EvalConfig {
                tier: Tier::Lite,
                sample_rate_hz: cfg.booster.sample_rate_hz,
                oversample_factor: cfg.booster.oversample_factor,
                pss_period_frames,
                ..SonaV5EvalConfig::default()
            },
        )?;
        sum_lite = uatt_eval.evaluate(Tier::Lite, &fwd0.out_l, &fwd0.out_r, false)?;
        Some(state)
    } else {
        None
    };

    // Build frozen `0-ULP` Prefix Trajectory Cache across all enabled stems when `P >= 1`.
    let mut prefix_cache: Option<MatryoshkaPrefixCache> = if parametric_active {
        Some(MatryoshkaPrefixCache::build_for_tier(
            &cur_model,
            Tier::Lite,
            stems,
            meta,
            &PrefixCacheBuildSpec {
                sample_rate_hz: cfg.booster.sample_rate_hz,
                oversample_factor: cfg.booster.oversample_factor,
                warmup_frames: cfg.booster.warmup_frames.min(256),
                is_stereo: cfg.booster.is_stereo,
                max_eval_frames: if cfg.fast_mode {
                    4_096
                } else {
                    cfg.cross_stem_max_eval_frames
                },
                star_max_eval_frames: 0,
                parallel: cfg.booster.parallel,
            },
        )?)
    } else {
        None
    };

    let use_acoustic_cert = pass1_modal_valid && lite_used_unity_g0 && acoustic_spec.is_some();
    let mut cert_gate = if use_acoustic_cert && !parametric_active {
        let mut g = FullCoresetCertGate::from_config(&cfg.booster, n)?;
        if let Some(ref mut gate) = g {
            gate.record_accepted(&cur_model, Tier::Lite, &cfg.booster)?;
        }
        g
    } else {
        None
    };

    let mut summaries = Vec::with_capacity(4);
    summaries.push(sum_lite);
    let mut decisions = [
        MatryoshkaTierDecision {
            tier: Tier::Full,
            accepted_strips: false,
            accepted_afars_slice: false,
            added_afars_targets: 0,
            stems_checked: 1,
        },
        MatryoshkaTierDecision {
            tier: Tier::Pro,
            accepted_strips: false,
            accepted_afars_slice: false,
            added_afars_targets: 0,
            stems_checked: 1,
        },
        MatryoshkaTierDecision {
            tier: Tier::Ultra,
            accepted_strips: false,
            accepted_afars_slice: false,
            added_afars_targets: 0,
            stems_checked: 1,
        },
    ];

    // =========================================================================
    // Stages t = 1..=3: Full -> Pro -> Ultra (unified P = 0 and P >= 1 loop)
    // =========================================================================
    for (d_idx, (prev_tier, tier)) in [
        (Tier::Lite, Tier::Full),
        (Tier::Full, Tier::Pro),
        (Tier::Pro, Tier::Ultra),
    ]
    .into_iter()
    .enumerate()
    {
        let prev_sum = summaries
            .last()
            .expect("previous tier summary exists")
            .clone();
        let (multi_rhs_stems, multi_rhs_locked_lower, attended_peaks) =
            if let Some(ref pcache) = prefix_cache {
                let (aux, lo) = pcache.select_multi_rhs_reps(n, cfg.booster.is_stereo);
                let peaks = pcache.attended_residual_peaks(
                    n,
                    cfg.booster.warmup_frames,
                    cfg.booster.sample_rate_hz,
                    cfg.booster.is_stereo,
                );
                (aux, lo, peaks)
            } else {
                let prev_fwd = eval_v5_model_forward(
                    &cur_model,
                    dl,
                    dr,
                    &SonaV5EvalConfig {
                        tier: prev_tier,
                        sample_rate_hz: cfg.booster.sample_rate_hz,
                        oversample_factor: cfg.booster.oversample_factor,
                        pss_period_frames,
                        ..SonaV5EvalConfig::default()
                    },
                )?;
                let res_l: Vec<f64> = (0..n).map(|i| tl[i] - prev_fwd.out_l[i]).collect();
                let res_r: Vec<f64> = (0..n).map(|i| tr[i] - prev_fwd.out_r[i]).collect();
                let peaks = find_top_erb_residual_peaks(
                    &res_l,
                    &res_r,
                    cfg.booster.sample_rate_hz,
                    cfg.booster.warmup_frames,
                );
                (Vec::new(), Vec::new(), peaks)
            };

        // When parametric controls are active and ReferencePivot is already deeply converged at
        // `prev_tier` (<= -42 dB phase lock, <= 0.10 dB LTAS), skip redundant pivot-only Live-2x
        // L-BFGS and let upper-tier AFARS seed non-collinear attended strips for mode-matched
        // Live-2x / Master-4x VarPro and `w_ro_head[s]` solving (`REQ-5.5`).
        let skip_pivot_strip_lbfgs = parametric_active
            && !pass1_is_pure_lti
            && prev_sum.domains.phase_lock_db <= -42.0
            && prev_sum.domains.tone_ltas_db <= 0.10;
        let (cand_strips_model, mut next_sum) = if skip_pivot_strip_lbfgs {
            let mut zero_cand = cur_model.clone();
            zero_init_additive_tier(&mut zero_cand, tier);
            snap_tier_to_exact_wire(&mut zero_cand, tier)?;
            (zero_cand, prev_sum.clone())
        } else {
            optimize_matryoshka_tier_strips(&TierStripsInput {
                cur_model: &cur_model,
                prev_tier,
                tier,
                prev_sum: &prev_sum,
                dry_guide: &dry_guide,
                dl,
                dr,
                tl,
                tr,
                attended_peaks: &attended_peaks,
                multi_rhs_stems: &multi_rhs_stems,
                multi_rhs_locked_lower: &multi_rhs_locked_lower,
                er_pool: &er_pool,
                acoustic_spec: acoustic_spec.as_ref(),
                pass1_modal_valid,
                pass1_is_pure_lti,
                lite_used_unity_g0,
                has_active_op_t: tpq_handoff.has_active_op_t,
                eff_lock_dynamics,
                pss_period_frames,
                uatt_eval: &uatt_eval,
                uatt_master,
                cert_gate: cert_gate.as_ref(),
                cfg: &cfg.booster,
            })?
        };

        if let (Some(astate), Some(pcache)) = (afars_state.as_mut(), prefix_cache.as_mut()) {
            let outcome = solve_upper_tier_afars_and_gate(
                &cur_model,
                &cand_strips_model,
                pcache,
                &mut astate.routing,
                &mut astate.settings,
                &UpperTierAfarsCtx {
                    prev_tier,
                    tier,
                    absorbed_deltas: &astate.absorbed_deltas,
                    stems,
                    meta,
                    sample_rate_hz: cfg.booster.sample_rate_hz,
                    oversample_factor: cfg.booster.oversample_factor,
                    warmup_frames: cfg.booster.warmup_frames.min(256),
                    is_stereo: cfg.booster.is_stereo,
                    fast_mode: cfg.fast_mode,
                    homotopy_cfg: &cfg.homotopy,
                    parallel: cfg.booster.parallel,
                },
            )?;
            cur_model = outcome.model;
            decisions[d_idx] = MatryoshkaTierDecision {
                tier,
                accepted_strips: outcome.accepted_strips,
                accepted_afars_slice: outcome.accepted_afars_slice,
                added_afars_targets: outcome.added_afars_targets,
                stems_checked: outcome.stems_checked,
            };
            let fwd_t = eval_v5_model_forward(
                &cur_model,
                dl,
                dr,
                &SonaV5EvalConfig {
                    tier,
                    sample_rate_hz: cfg.booster.sample_rate_hz,
                    oversample_factor: cfg.booster.oversample_factor,
                    pss_period_frames,
                    ..SonaV5EvalConfig::default()
                },
            )?;
            next_sum = uatt_eval.evaluate(tier, &fwd_t.out_l, &fwd_t.out_r, false)?;
            if tier != Tier::Ultra {
                pcache.refresh_for_locked_tier(
                    &cur_model,
                    tier,
                    meta,
                    cfg.booster.sample_rate_hz,
                    cfg.booster.is_stereo,
                    cfg.booster.parallel,
                )?;
            }
        } else {
            cur_model = cand_strips_model;
            decisions[d_idx] = MatryoshkaTierDecision {
                tier,
                accepted_strips: true,
                accepted_afars_slice: false,
                added_afars_targets: 0,
                stems_checked: 1,
            };
            if let Some(ref mut gate) = cert_gate {
                gate.record_accepted(&cur_model, tier, &cfg.booster)?;
            }
        }
        summaries.push(next_sum);
    }

    // =========================================================================
    // Finalize Locked Ultra Board: CTLC z_head writeback, .dnam-bin, and STAT (uplo='U')
    // =========================================================================
    let (
        converged_settings,
        absorbed_deltas,
        absorbed_z_head,
        sweep_summaries,
        kronecker_report,
        spinquant_report,
    ) = if let Some(mut astate) = afars_state {
        writeback_afars_z_head_to_settings(
            &cur_model.control_bus,
            Tier::Ultra,
            &astate.absorbed_z_head,
            &astate.per_setting_diag_a,
            &mut astate.settings,
        );
        (
            astate.settings,
            astate.absorbed_deltas,
            astate.absorbed_z_head,
            astate.sweep_summaries,
            astate.kronecker_report,
            astate.spinquant_report,
        )
    } else {
        (
            Vec::new(),
            Vec::new(),
            [0.0; AFARS_Z_HEAD_DIM],
            Vec::new(),
            None,
            None,
        )
    };

    let dnam_bin = encode_v5_model_to_dnam_bin(&cur_model, Tier::Ultra)?;
    let eval_ultra_cfg = SonaV5EvalConfig {
        tier: Tier::Ultra,
        sample_rate_hz: cfg.booster.sample_rate_hz,
        oversample_factor: cfg.booster.oversample_factor,
        ..SonaV5EvalConfig::default()
    };
    let phi_ultra = extract_v5_basis_matrix_1x(&cur_model, dl, dr, &eval_ultra_cfg)?;
    let psi_ultra = filter_basis_by_t_reflections(&phi_ultra, &cur_model, &eval_ultra_cfg);
    let stat_payload =
        contract_v5_stat_from_basis(&psi_ultra, tl, tr, cfg.booster.warmup_frames, runner)?;

    let tier_summaries = [
        summaries[0].clone(),
        summaries[1].clone(),
        summaries[2].clone(),
        summaries[3].clone(),
    ];
    let adjacent_monotone_ok = check_uatt_adjacent_monotone(&tier_summaries);

    Ok(MatryoshkaSolverResult {
        model: cur_model,
        dnam_bin,
        stat_payload,
        tier_summaries,
        phi0_cache_bytes,
        adjacent_monotone_ok,
        converged_settings,
        absorbed_deltas,
        absorbed_z_head,
        sweep_summaries,
        tier_decisions: decisions,
        kronecker_report,
        spinquant_report,
    })
}

#[cfg(test)]
mod tests {
    use core::f64::consts::TAU;

    use dnam_vm::bin::{DnamBinView, strip_dnam_bin_to_tier};
    use dnam_vm::control::ControlClampDescriptor;
    use dnam_vm::control::afars::eval_afars_wire_point_f32;
    use sha2::{Digest, Sha256};

    use super::*;
    use crate::runner::parallel::ParallelRunnerConfig;
    use crate::solver::afars::assemble::{
        AfarsAssemblyConfig, resolve_afars_from_vault_ctlc_zero_wav,
    };
    use crate::solver::afars::ctlc_capsule::{
        AfarsCtlcBuildInput, AfarsCtlcCapsuleWire, CTLC_FLAG_ENABLED, CTLC_FLAG_REFERENCE_PIVOT,
    };
    use crate::solver::afars::stem::compute_board_digest;

    #[test]
    fn test_unified_matryoshka_1_vs_4_thread_0ulp_parity_prefix_strip_and_zero_wav_ctlc() {
        let sr = 48_000.0;
        let n = 1_024;
        let dry: Vec<f64> = (0..n)
            .map(|i| {
                let t = (i as f64) / sr;
                0.35 * (TAU * 190.0 * t).sin()
                    + 0.28 * (TAU * 710.0 * t).cos()
                    + 0.18 * (TAU * 1_920.0 * t).sin()
            })
            .collect();
        let y_low: Vec<f64> = dry.iter().map(|&x| (1.2 * x).tanh() * 0.65).collect();
        let y_mid: Vec<f64> = dry.iter().map(|&x| (2.8 * x).tanh() * 0.72).collect();
        let y_hi: Vec<f64> = dry.iter().map(|&x| (6.0 * x).tanh() * 0.78).collect();

        let mut meta = AfarsControlMeta {
            num_controls: 1,
            ..AfarsControlMeta::default()
        };
        meta.descriptors =
            vec![ControlClampDescriptor::range(0.0, 10.0, 5.0, 3, [-1.0, 0.0, 1.0]).to_wire()];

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
                target_l: &y_mid,
                target_r: &y_mid,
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
                u_norm: mk_u(-1.0),
                dry_l: &dry,
                dry_r: &dry,
                target_l: &y_low,
                target_r: &y_low,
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
                target_l: &y_hi,
                target_r: &y_hi,
                sweep_windows: &[],
                freeze_hold_window: None,
            },
        ];

        let mk_cfg = |workers: usize| MatryoshkaSolverConfig {
            booster: ConstructiveBoosterConfig {
                sample_rate_hz: sr,
                oversample_factor: 1,
                warmup_frames: 64,
                is_stereo: false,
                lite_lbfgs_steps: 2,
                tier_lbfgs_steps: 1,
                ste_polish_steps: 1,
                candidates_per_tier: 2,
                controls: meta.descriptors.clone(),
                parallel: ParallelRunnerConfig::with_threads(workers),
                ..ConstructiveBoosterConfig::default()
            },
            homotopy: AfarsHomotopyConfig {
                sample_rate_hz: sr,
                oversample_factor: 1,
                warmup_frames: 64,
                is_stereo: false,
                max_iters_per_setting: 3,
                enable_multiple_shooting: false,
                enable_macro_polish: false,
                pool_cfg: ParallelRunnerConfig::with_threads(workers),
                ..AfarsHomotopyConfig::default()
            },
            fast_mode: false,
            cross_stem_max_eval_frames: 1_024,
            target_pdc_samples: 0,
            ..MatryoshkaSolverConfig::default()
        };

        let pivot_pairs = StereoTrainingPairs {
            in_l: &dry,
            in_r: &dry,
            target_l: &y_mid,
            target_r: &y_mid,
        };
        let r1 = run_unified_matryoshka_circuit_board_solver(
            pivot_pairs,
            &stems,
            &meta,
            &mk_cfg(1),
            None,
        )
        .unwrap();
        let r4 = run_unified_matryoshka_circuit_board_solver(
            pivot_pairs,
            &stems,
            &meta,
            &mk_cfg(4),
            None,
        )
        .unwrap();

        // 1. Exact 0-ULP 1-vs-4 thread parity on `.dnam-bin` and converged settings.
        assert_eq!(
            r1.dnam_bin, r4.dnam_bin,
            "1-vs-4 thread .dnam-bin must match 0-ULP"
        );
        assert_eq!(r1.converged_settings.len(), 3);
        assert!(r1.kronecker_report.is_some());
        assert!(r1.spinquant_report.is_some());

        // 2. Prefix stripping (`REQ-5.6`) parses cleanly at every tier Lite..Ultra.
        for tier in [Tier::Lite, Tier::Full, Tier::Pro, Tier::Ultra] {
            let sliced = strip_dnam_bin_to_tier(&r1.dnam_bin, tier).unwrap();
            let view = DnamBinView::parse(sliced).unwrap();
            assert_eq!(view.retained_tier, tier);
        }

        // 3. CTLC capsule SHA-256 parity across 1 vs 4 threads + zero-WAV CTLC roundtrip.
        let digest1 = compute_board_digest(&r1.model, Tier::Ultra);
        let digest4 = compute_board_digest(&r4.model, Tier::Ultra);
        assert_eq!(digest1, digest4);

        let build_caps = |res: &MatryoshkaSolverResult, digest: [u8; 32]| {
            res.converged_settings
                .iter()
                .map(|s| {
                    let b_refs: Vec<&[f32]> = s.pullback_b_rows.iter().map(Vec::as_slice).collect();
                    AfarsCtlcCapsuleWire::from_components(&AfarsCtlcBuildInput {
                        stem_index: s.stem_index,
                        num_controls: meta.num_controls as u8,
                        active_tier: Tier::Ultra.index() as u8,
                        flags: CTLC_FLAG_ENABLED
                            | if s.is_reference_pivot {
                                CTLC_FLAG_REFERENCE_PIVOT
                            } else {
                                0
                            },
                        stem_weight: s.stem_weight,
                        uatt_loss: s.uatt_loss,
                        switch_opts: s.switch_opts,
                        u_norm: s.u_norm,
                        board_digest: digest,
                        target_ids: &s.target_ids,
                        theta_hat_delta: &s.theta_hat_delta,
                        z_head_hat_per_strip: s.z_head_hat_per_strip,
                        z_head_prec: s.z_head_prec,
                        hess_diag: &s.hess_diag,
                        pullback_b_rows: &b_refs,
                    })
                    .unwrap()
                })
                .collect::<Vec<_>>()
        };
        let caps1 = build_caps(&r1, digest1);
        let caps4 = build_caps(&r4, digest4);
        let sha = |caps: &[Box<AfarsCtlcCapsuleWire>]| -> [u8; 32] {
            let mut h = Sha256::new();
            for c in caps {
                h.update(c.to_bytes());
            }
            h.finalize().into()
        };
        assert_eq!(
            sha(&caps1),
            sha(&caps4),
            "1-vs-4 thread CTLC SHA-256 must match 0-ULP"
        );

        // Zero-WAV re-solve from CTLC capsules validates and preserves wire accuracy.
        let cap_refs: Vec<&AfarsCtlcCapsuleWire> = caps1.iter().map(Box::as_ref).collect();
        let resolved = resolve_afars_from_vault_ctlc_zero_wav(
            &r1.model,
            &cap_refs,
            None,
            &meta,
            &r1.sweep_summaries,
            &AfarsAssemblyConfig {
                tier: Tier::Ultra,
                enable_origin_shift: false,
                ..AfarsAssemblyConfig::default()
            },
        )
        .unwrap();
        assert!(resolved.bibo_report.vm_report.is_bibo_safe);
        let zero_lfo = [0.0_f32; 8];
        let zero_env = [0.0_f32; 4];
        let (_, z_orig) = eval_afars_wire_point_f32(
            &r1.model.control_bus,
            3,
            &[0; 16],
            &mk_u(1.0),
            &zero_lfo,
            &zero_env,
        );
        let (_, z_res) = eval_afars_wire_point_f32(
            &resolved.wire,
            3,
            &[0; 16],
            &mk_u(1.0),
            &zero_lfo,
            &zero_env,
        );
        for m in 0..AFARS_Z_HEAD_DIM {
            assert!((z_res[m] - z_orig[m]).abs() < 0.05, "z[{m}] zero-WAV drift");
        }

        // 4. Verify unified P = 0 (`M = 1`, `0` controls) executes the exact same loop cleanly.
        let r_p0 = run_unified_matryoshka_circuit_board_solver(
            pivot_pairs,
            &[],
            &AfarsControlMeta::default(),
            &MatryoshkaSolverConfig {
                booster: ConstructiveBoosterConfig {
                    sample_rate_hz: sr,
                    oversample_factor: 1,
                    warmup_frames: 64,
                    is_stereo: false,
                    lite_lbfgs_steps: 2,
                    tier_lbfgs_steps: 1,
                    ste_polish_steps: 1,
                    candidates_per_tier: 2,
                    parallel: ParallelRunnerConfig::with_threads(1),
                    ..ConstructiveBoosterConfig::default()
                },
                ..MatryoshkaSolverConfig::default()
            },
            None,
        )
        .unwrap();
        assert!(r_p0.converged_settings.is_empty());
        assert!(DnamBinView::parse(&r_p0.dnam_bin).is_ok());
    }
}
