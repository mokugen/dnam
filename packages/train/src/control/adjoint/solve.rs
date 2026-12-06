//! Differentiable 31-slot stage-target optimization (`eval_stage_targets_loss_and_grad`,
//! `solve_point_stage_targets_adjoint`) using `Pass2` adjoints + [`SharedUattLossEvaluator`] +
//! `SsBroydenState` + optional zero-alloc persistent `SonaVm` micro-polish, plus streaming
//! `3 kHz` VM trajectory evaluation (`eval_control_trajectory_3khz_vm`).

mod backend;
mod vm_eval;

use dnam_vm::Tier;
use dnam_vm::control::STAGE_TARGET_SLOTS;
use dnam_vm::math::DefaultMathBackend;

use crate::control::stability::{StageTargetBounds, eval_corner_barrier_loss_and_grad};
use crate::error::TrainError;
use crate::linalg::{OptResult, ParamBoundSpec, SsBroydenConfig, SsBroydenState};
use crate::perceptual::loss::{SharedUattLossEvaluator, UattLossBreakdown, UattLossWeights};
use crate::perceptual::uatt::RepeatabilityBaseline;
use crate::runner::TrainRunner;
use crate::solver::model::SonaModelF64;
use crate::solver::pass2_opt::eval::{
    Pass2AdjInput, assemble_pass2_gradients, eval_model_pass2_audio_with_checkpoints,
};

use super::hoist::{
    StageTargetAndLatentGrads, hoist_stage_targets_onto_model,
    pullback_stage_targets_and_latent_grads,
};
use backend::TargetLossBackend;
pub use vm_eval::eval_control_trajectory_3khz_vm;
use vm_eval::{VmObjectiveCtx, run_vm_micro_polish};

/// Evaluation result returned by [`eval_stage_targets_loss_and_grad`].
#[derive(Clone, Debug)]
pub struct StageTargetEvalResult {
    /// Perceptual UATT loss breakdown across all active terms.
    pub breakdown: UattLossBreakdown,
    /// Analytical gradients wrt `stage_targets[0..32]` and `SonaStageLatentModsF64`, if requested.
    pub grads: Option<StageTargetAndLatentGrads>,
}

/// Configuration for [`solve_point_stage_targets_adjoint`].
#[derive(Clone, Debug, PartialEq)]
pub struct StageTargetSolveConfig {
    /// Active dispatch slot indices in `0..31` to optimize (`slot 31` always forced `0.0`).
    pub active_slots: Vec<usize>,
    /// Execution tier (`Lite`, `Full`, `Pro`, `Ultra`).
    pub tier: Tier,
    /// Pre-roll warmup frames excluded from loss scoring.
    pub warmup_frames: usize,
    /// Multi-objective UATT perceptual loss weights.
    pub loss_weights: UattLossWeights,
    /// Smooth logarithmic corner barrier weight on `StageTargetBounds`.
    pub barrier_weight: f64,
    /// Quadratic L2 regularization weight anchoring `stage_targets` toward `0.0`.
    pub l2_reg: f64,
    /// Bounded quasi-Newton solver configuration (`SsBroydenState`).
    pub opt: SsBroydenConfig,
    /// Number of zero-alloc persistent `SonaVm` coordinate micro-polish sweeps (`0` skips).
    pub vm_micro_polish_iters: usize,
    /// Fixed FD step for persistent-`SonaVm` micro-polish (`1e-2` canonical).
    pub vm_micro_polish_eps: f64,
    /// Enable Domain 6 stereo cross-coherence (`IC`/`IPD`) + `ILD` penalties (`!mono_out`).
    pub is_stereo: bool,
    /// When `true`, `DryGuide` derives strictly from `in_l` (`!dual_in`).
    pub single_input: bool,
}

impl Default for StageTargetSolveConfig {
    fn default() -> Self {
        Self {
            active_slots: (0..(STAGE_TARGET_SLOTS - 1)).collect(),
            tier: Tier::Ultra,
            warmup_frames: 64,
            loss_weights: UattLossWeights::default(),
            barrier_weight: 1.0e-4,
            l2_reg: 1.0e-5,
            opt: SsBroydenConfig {
                max_iters: 24,
                ..SsBroydenConfig::default()
            },
            vm_micro_polish_iters: 0,
            vm_micro_polish_eps: 1.0e-2,
            is_stereo: false,
            single_input: false,
        }
    }
}

/// Result bundle produced by [`solve_point_stage_targets_adjoint`].
#[derive(Clone, Debug, PartialEq)]
pub struct StageTargetSolveReport {
    /// Solved `32`-slot `stage_targets` vector (`slot 31 == 0.0`).
    pub stage_targets: [f64; STAGE_TARGET_SLOTS],
    /// Initial objective loss (composite + barrier + L2) before optimization.
    pub initial_loss: f64,
    /// Final objective loss after `SsBroydenState` and optional `SonaVm` micro-polish.
    pub final_loss: f64,
    /// Number of quasi-Newton iterations completed.
    pub iters_run: usize,
    /// Number of objective/gradient evaluations performed.
    pub evals: usize,
    /// Whether the final persistent `SonaVm` micro-polish improved the objective.
    pub micro_polish_accepted: bool,
}

/// Borrowed input bundle for [`eval_stage_targets_loss_and_grad`].
#[derive(Clone, Copy)]
pub struct StageTargetEvalContext<'a> {
    /// Compiled `SONA` CPU/GPU forward and adjoint runner.
    pub runner: &'a TrainRunner,
    /// Unmodulated baseline continuous `f64` model.
    pub base: &'a SonaModelF64,
    /// Target runtime tier evaluated across Pass 2.
    pub tier: Tier,
    /// Left reference/stimulus channel in `f64`.
    pub in_l: &'a [f64],
    /// Right reference/stimulus channel in `f64`.
    pub in_r: &'a [f64],
    /// Configured UATT perceptual loss evaluator.
    pub loss_eval: &'a SharedUattLossEvaluator,
    /// Active UATT perceptual loss scalar weights.
    pub weights: UattLossWeights,
}

impl core::fmt::Debug for StageTargetEvalContext<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("StageTargetEvalContext")
            .field("tier", &self.tier)
            .field("in_len", &self.in_l.len().min(self.in_r.len()))
            .field("weights", &self.weights)
            .finish_non_exhaustive()
    }
}

/// Borrowed input bundle for [`solve_point_stage_targets_adjoint`].
#[derive(Clone, Copy)]
pub struct StageTargetSolveInput<'a> {
    /// Compiled `SONA` CPU/GPU forward and adjoint runner.
    pub runner: &'a TrainRunner,
    /// Unmodulated baseline continuous `f64` model.
    pub base: &'a SonaModelF64,
    /// Left reference/stimulus channel in `f64`.
    pub in_l: &'a [f64],
    /// Right reference/stimulus channel in `f64`.
    pub in_r: &'a [f64],
    /// Left wet target channel in `f64`.
    pub target_l: &'a [f64],
    /// Right wet target channel in `f64`.
    pub target_r: &'a [f64],
    /// Initial `32`-slot `stage_targets` seed (`slot 31` always forced `0.0`).
    pub init_targets: &'a [f64; STAGE_TARGET_SLOTS],
    /// Stage latent conditioning vector `z_stage[0..8]`.
    pub z_stage: &'a [f64; 8],
    /// Safety and dynamic stability bounds across all `32` slots.
    pub bounds: &'a StageTargetBounds,
}

impl core::fmt::Debug for StageTargetSolveInput<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("StageTargetSolveInput")
            .field("in_len", &self.in_l.len().min(self.in_r.len()))
            .field("target_len", &self.target_l.len().min(self.target_r.len()))
            .field("z_stage", &self.z_stage)
            .finish_non_exhaustive()
    }
}

/// Evaluates [`SharedUattLossEvaluator`] and (optionally) exact reverse-mode gradients wrt
/// `stage_targets[0..32]` and `SonaStageLatentModsF64` via [`eval_model_pass2_audio`] +
/// [`assemble_pass2_gradients`].
pub fn eval_stage_targets_loss_and_grad(
    ctx: &StageTargetEvalContext<'_>,
    stage_targets: &[f64; STAGE_TARGET_SLOTS],
    z_stage: &[f64; 8],
    compute_grad: bool,
) -> Result<StageTargetEvalResult, TrainError> {
    let n = ctx.in_l.len().min(ctx.in_r.len());
    let q_count = ctx.tier.simd_groups();
    let hoisted = hoist_stage_targets_onto_model(ctx.base, stage_targets, z_stage, ctx.tier);
    let buf = eval_model_pass2_audio_with_checkpoints(
        ctx.runner,
        &hoisted.model,
        &ctx.in_l[..n],
        &ctx.in_r[..n],
        q_count,
        compute_grad,
    )?;

    let (breakdown, grads) = if compute_grad {
        let mut gl = vec![0.0_f64; n];
        let mut gr = vec![0.0_f64; n];
        let bd = ctx.loss_eval.eval_and_adjoint(
            &buf.pred_l,
            &buf.pred_r,
            &ctx.weights,
            Some(&mut gl),
            Some(&mut gr),
        )?;
        let active_k = hoisted
            .model
            .active_kautz_pairs
            .min(hoisted.model.kautz.len());
        let p2_grads = assemble_pass2_gradients(
            ctx.runner,
            &Pass2AdjInput {
                model: &hoisted.model,
                in_l: &ctx.in_l[..n],
                in_r: &ctx.in_r[..n],
                buf: &buf,
                gl: &gl,
                gr: &gr,
                q_opt: q_count,
                k_opt: active_k,
            },
        )?;
        let st_grads =
            pullback_stage_targets_and_latent_grads(ctx.base, &hoisted, z_stage, &p2_grads);
        (bd, Some(st_grads))
    } else {
        let bd =
            ctx.loss_eval
                .eval_and_adjoint(&buf.pred_l, &buf.pred_r, &ctx.weights, None, None)?;
        (bd, None)
    };

    Ok(StageTargetEvalResult { breakdown, grads })
}

/// Evaluates the exact reverse-mode gradient wrt `stage_targets[0..32]` at `input.init_targets`
/// for zero-sensitivity slot screening (`ref[train.pipeline.control-projection-fit]`).
pub fn eval_point_stage_target_grad(
    input: &StageTargetSolveInput<'_>,
    config: &StageTargetSolveConfig,
) -> Result<[f64; STAGE_TARGET_SLOTS], TrainError> {
    eval_point_stage_target_grad_with_repeatability(input, config, None)
}

/// Evaluates the exact reverse-mode gradient wrt `stage_targets[0..32]` at `input.init_targets`
/// using optional [`RepeatabilityBaseline`] coherence gating and stereo `DryGuide` wiring.
pub fn eval_point_stage_target_grad_with_repeatability(
    input: &StageTargetSolveInput<'_>,
    config: &StageTargetSolveConfig,
    repeatability: Option<&RepeatabilityBaseline>,
) -> Result<[f64; STAGE_TARGET_SLOTS], TrainError> {
    let n = input
        .in_l
        .len()
        .min(input.in_r.len())
        .min(input.target_l.len())
        .min(input.target_r.len());
    if n <= config.warmup_frames {
        return Err(TrainError::InvalidDimensions {
            context: "eval_point_stage_target_grad",
            expected: config.warmup_frames + 1,
            actual: n,
        });
    }
    let loss_backend = TargetLossBackend::build_for_input(input, config, n, repeatability)?;
    let mut cur = *input.init_targets;
    cur[STAGE_TARGET_SLOTS - 1] = 0.0;
    let ev = loss_backend.eval_stage_targets(input, config, n, &cur, true)?;
    Ok(ev
        .grads
        .map_or([0.0; STAGE_TARGET_SLOTS], |g| g.d_stage_targets))
}

/// Optimizes bounded `stage_targets[0..31]` against `(target_l, target_r)` via reverse-mode
/// `Pass2` adjoints + [`SharedUattLossEvaluator`] + `SsBroydenState` + optional zero-alloc persistent
/// `SonaVm` coordinate micro-polish (`ref[train.pipeline.control-projection-fit]`).
pub fn solve_point_stage_targets_adjoint(
    input: &StageTargetSolveInput<'_>,
    config: &StageTargetSolveConfig,
    vm_polish_opt: Option<&mut dnam_vm::SonaVm<'_, DefaultMathBackend>>,
) -> Result<StageTargetSolveReport, TrainError> {
    solve_point_stage_targets_adjoint_with_repeatability(input, config, None, vm_polish_opt)
}

/// Optimizes bounded `stage_targets[0..31]` against `(target_l, target_r)` with explicit
/// [`RepeatabilityBaseline`] coherence gating and stereo `DryGuide` configuration.
pub fn solve_point_stage_targets_adjoint_with_repeatability(
    input: &StageTargetSolveInput<'_>,
    config: &StageTargetSolveConfig,
    repeatability: Option<&RepeatabilityBaseline>,
    vm_polish_opt: Option<&mut dnam_vm::SonaVm<'_, DefaultMathBackend>>,
) -> Result<StageTargetSolveReport, TrainError> {
    let StageTargetSolveInput {
        runner,
        base,
        in_l,
        in_r,
        target_l,
        target_r,
        init_targets,
        z_stage,
        bounds,
    } = *input;
    let n = in_l
        .len()
        .min(in_r.len())
        .min(target_l.len())
        .min(target_r.len());
    if n <= config.warmup_frames {
        return Err(TrainError::InvalidDimensions {
            context: "solve_point_stage_targets_adjoint",
            expected: config.warmup_frames + 1,
            actual: n,
        });
    }

    let uatt_weights = config.loss_weights;
    let loss_backend = TargetLossBackend::build_for_input(input, config, n, repeatability)?;

    let mut opt_slots = Vec::new();
    let mut param_bounds = Vec::new();
    let mut init_vec = Vec::new();
    let mut coord_scales = Vec::new();
    let mut seen = [false; STAGE_TARGET_SLOTS];
    for &slot in &config.active_slots {
        if slot + 1 >= STAGE_TARGET_SLOTS || seen[slot] {
            continue;
        }
        seen[slot] = true;
        let lo = bounds.min[slot];
        let hi = bounds.max[slot];
        if !lo.is_finite() || !hi.is_finite() || hi - lo <= 1.0e-8 {
            continue;
        }
        let margin = 1.0e-6 * (hi - lo);
        let init_v = if init_targets[slot].is_finite() {
            init_targets[slot].clamp(lo + margin, hi - margin)
        } else {
            (0.5 * (lo + hi)).clamp(lo + margin, hi - margin)
        };
        opt_slots.push(slot);
        param_bounds.push(ParamBoundSpec::Box { lo, hi });
        init_vec.push(init_v);
        coord_scales.push((0.5 * (hi - lo)).clamp(0.1, 16.0));
    }

    let mut base_targets = *init_targets;
    base_targets[STAGE_TARGET_SLOTS - 1] = 0.0;
    for (i, dst) in base_targets[..STAGE_TARGET_SLOTS - 1]
        .iter_mut()
        .enumerate()
    {
        let lo = bounds.min[i];
        let hi = bounds.max[i];
        *dst = if dst.is_finite() && hi >= lo {
            dst.clamp(lo, hi)
        } else if hi >= lo && lo.is_finite() && hi.is_finite() {
            0.0_f64.clamp(lo, hi)
        } else {
            0.0
        };
    }

    if opt_slots.is_empty() {
        let mut res = match &loss_backend {
            TargetLossBackend::Full(ev) => {
                let eval_ctx = StageTargetEvalContext {
                    runner,
                    base,
                    tier: config.tier,
                    in_l: &in_l[..n],
                    in_r: &in_r[..n],
                    loss_eval: ev,
                    weights: uatt_weights,
                };
                eval_stage_targets_loss_and_grad(&eval_ctx, &base_targets, z_stage, false)?
            }
            mse_backend @ TargetLossBackend::MseOnly { .. } => {
                let q_count = config.tier.simd_groups();
                let hoisted =
                    hoist_stage_targets_onto_model(base, &base_targets, z_stage, config.tier);
                let buf = eval_model_pass2_audio_with_checkpoints(
                    runner,
                    &hoisted.model,
                    &in_l[..n],
                    &in_r[..n],
                    q_count,
                    false,
                )?;
                StageTargetEvalResult {
                    breakdown: mse_backend.eval_and_adjoint(
                        &buf.pred_l,
                        &buf.pred_r,
                        &uatt_weights,
                        None,
                        None,
                    )?,
                    grads: None,
                }
            }
        };
        let (bar, _) =
            eval_corner_barrier_loss_and_grad(&base_targets, bounds, config.barrier_weight, None);
        let loss = res.breakdown.total + bar;
        let _ = &mut res;
        return Ok(StageTargetSolveReport {
            stage_targets: base_targets,
            initial_loss: loss,
            final_loss: loss,
            iters_run: 0,
            evals: 1,
            micro_polish_accepted: false,
        });
    }

    let mut init_total_loss: Option<f64> = None;
    let l2_reg = config.l2_reg.max(0.0);
    let mut g_bar_buf = [0.0_f64; STAGE_TARGET_SLOTS];

    let OptResult {
        best_params,
        best_loss,
        iters_run,
        mut evals,
    } = SsBroydenState::minimize_scaled(
        &init_vec,
        &param_bounds,
        Some(&coord_scales),
        &config.opt,
        |x, gx_opt| {
            let mut cur = base_targets;
            for (&slot, &xv) in opt_slots.iter().zip(x) {
                cur[slot] = xv;
            }
            cur[STAGE_TARGET_SLOTS - 1] = 0.0;

            let need_grad = gx_opt.is_some();
            let ev = loss_backend.eval_stage_targets(input, config, n, &cur, need_grad)?;
            let (bar_loss, _) = eval_corner_barrier_loss_and_grad(
                &cur,
                bounds,
                config.barrier_weight,
                need_grad.then_some(&mut g_bar_buf),
            );
            let l2_sum: f64 = cur[..STAGE_TARGET_SLOTS - 1].iter().map(|&v| v * v).sum();
            let tot = ev.breakdown.total + bar_loss + 0.5 * l2_reg * l2_sum;
            if init_total_loss.is_none() {
                init_total_loss = Some(tot);
            }
            if let (Some(gx), Some(g_st)) = (gx_opt, ev.grads.as_ref()) {
                for (dst, &slot) in gx.iter_mut().zip(&opt_slots) {
                    *dst = g_st.d_stage_targets[slot] + g_bar_buf[slot] + l2_reg * cur[slot];
                }
            }
            Ok(tot)
        },
    )?;

    let mut solved = base_targets;
    for (&slot, &xv) in opt_slots.iter().zip(&best_params) {
        solved[slot] = xv.clamp(bounds.min[slot], bounds.max[slot]);
    }
    solved[STAGE_TARGET_SLOTS - 1] = 0.0;

    let mut final_loss = best_loss;
    let mut micro_polish_accepted = false;
    if config.vm_micro_polish_iters > 0
        && let Some(vm) = vm_polish_opt
    {
        let in_l32: Vec<f32> = in_l[..n].iter().map(|&v| v as f32).collect();
        let in_r32: Vec<f32> = in_r[..n].iter().map(|&v| v as f32).collect();
        let vm_ctx = VmObjectiveCtx {
            loss_eval: &loss_backend,
            weights: uatt_weights,
            bounds,
            barrier_weight: config.barrier_weight,
            l2_reg,
            in_l32: &in_l32,
            in_r32: &in_r32,
        };
        let (vm_loss, polish_evals, accepted) = run_vm_micro_polish(
            vm,
            &vm_ctx,
            &mut solved,
            &opt_slots,
            z_stage,
            config.vm_micro_polish_iters,
            config.vm_micro_polish_eps,
        )?;
        evals += polish_evals;
        micro_polish_accepted = accepted;
        final_loss = vm_loss;
    }

    Ok(StageTargetSolveReport {
        stage_targets: solved,
        initial_loss: init_total_loss.unwrap_or(best_loss),
        final_loss,
        iters_run,
        evals,
        micro_polish_accepted,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_solve_point_stage_targets_validation_empty_opt_slots_and_mse_only() {
        let runner = TrainRunner::cpu();
        let n = 128_usize;
        let warmup = 16_usize;
        let sr = 48_000.0_f64;
        let in_l: Vec<f64> = (0..n)
            .map(|i| 0.30 * ((i as f64) * 0.09).sin() + 0.12 * ((i as f64) * 0.27).cos())
            .collect();
        let in_r: Vec<f64> = (0..n)
            .map(|i| 0.25 * ((i as f64) * 0.11).cos() - 0.10 * ((i as f64) * 0.21).sin())
            .collect();
        let mut base = SonaModelF64::new(sr);
        base.direct_s2_u_gain = [0.6, 0.5];
        base.core_quads[0].tone_dir = [0.4; 4];
        base.core_quads[0].adaa_drive = [0.5; 4];
        base.w_ro[0][6] = 0.25;
        base.w_ro[0][7] = 0.20;

        let mut true_st = [0.0_f64; STAGE_TARGET_SLOTS];
        true_st[0] = 0.25;
        true_st[22] = -0.20;
        let hoisted_tgt = hoist_stage_targets_onto_model(&base, &true_st, &[0.0; 8], Tier::Lite);
        let tgt_buf = eval_model_pass2_audio_with_checkpoints(
            &runner,
            &hoisted_tgt.model,
            &in_l,
            &in_r,
            4,
            false,
        )
        .unwrap();

        let bounds = StageTargetBounds::canonical(true, 16.0);
        let z_stage = [0.0_f64; 8];
        let mut init_st = [0.0_f64; STAGE_TARGET_SLOTS];
        init_st[0] = f64::NAN;
        init_st[31] = 1.0;

        let ev_full = SharedUattLossEvaluator::new(
            &in_l,
            &tgt_buf.pred_l,
            &tgt_buf.pred_r,
            crate::perceptual::loss::UattLossConfig {
                sample_rate_hz: sr,
                warmup,
                is_stereo: false,
                ..Default::default()
            },
        )
        .unwrap();
        let eval_ctx = StageTargetEvalContext {
            runner: &runner,
            base: &base,
            tier: Tier::Lite,
            in_l: &in_l,
            in_r: &in_r,
            loss_eval: &ev_full,
            weights: UattLossWeights::default(),
        };
        assert!(format!("{eval_ctx:?}").contains("StageTargetEvalContext"));

        let short_input = StageTargetSolveInput {
            runner: &runner,
            base: &base,
            in_l: &in_l[..8],
            in_r: &in_r[..8],
            target_l: &tgt_buf.pred_l[..8],
            target_r: &tgt_buf.pred_r[..8],
            init_targets: &init_st,
            z_stage: &z_stage,
            bounds: &bounds,
        };
        assert!(format!("{short_input:?}").contains("StageTargetSolveInput"));

        let mut cfg = StageTargetSolveConfig {
            tier: Tier::Lite,
            warmup_frames: warmup,
            ..StageTargetSolveConfig::default()
        };
        assert!(matches!(
            eval_point_stage_target_grad(&short_input, &cfg),
            Err(TrainError::InvalidDimensions { .. })
        ));
        assert!(matches!(
            solve_point_stage_targets_adjoint(&short_input, &cfg, None),
            Err(TrainError::InvalidDimensions { .. })
        ));

        let input = StageTargetSolveInput {
            runner: &runner,
            base: &base,
            in_l: &in_l,
            in_r: &in_r,
            target_l: &tgt_buf.pred_l,
            target_r: &tgt_buf.pred_r,
            init_targets: &init_st,
            z_stage: &z_stage,
            bounds: &bounds,
        };
        let point_grad = eval_point_stage_target_grad(&input, &cfg).unwrap();
        assert_eq!(point_grad[31], 0.0);

        // Empty `opt_slots` (duplicates, slot 31, and inverted/collapsed bounds) across both
        // `Full` and `MseOnly` backends must return 1-eval reports with clamped `base_targets`.
        let mut collapsed_bounds = bounds.clone();
        collapsed_bounds.min[0] = 0.0;
        collapsed_bounds.max[0] = 0.0;
        collapsed_bounds.min[1] = 1.0;
        collapsed_bounds.max[1] = 0.0;
        let input_collapsed = StageTargetSolveInput {
            bounds: &collapsed_bounds,
            ..input
        };
        cfg.active_slots = vec![31, 0, 0, 1];
        let rep_empty_full =
            solve_point_stage_targets_adjoint(&input_collapsed, &cfg, None).unwrap();
        assert_eq!(rep_empty_full.iters_run, 0);
        assert_eq!(rep_empty_full.evals, 1);
        assert_eq!(rep_empty_full.stage_targets[31], 0.0);

        cfg.loss_weights = UattLossWeights {
            w_mse: 1.0,
            ..UattLossWeights::zero()
        };
        let rep_empty_mse =
            solve_point_stage_targets_adjoint(&input_collapsed, &cfg, None).unwrap();
        assert_eq!(rep_empty_mse.iters_run, 0);
        assert_eq!(rep_empty_mse.evals, 1);

        // Active optimization under `MseOnly` with non-finite seed slot `0` falls back to midpoint.
        let canonical_bounds = StageTargetBounds::canonical(true, 16.0);
        let input_mse = StageTargetSolveInput {
            bounds: &canonical_bounds,
            ..input
        };
        cfg.active_slots = vec![0, 0, 22, 31];
        cfg.opt.max_iters = 10;
        let rep_mse = solve_point_stage_targets_adjoint(&input_mse, &cfg, None).unwrap();
        assert!(rep_mse.final_loss <= rep_mse.initial_loss);
        assert_eq!(rep_mse.stage_targets[31], 0.0);
    }
}
