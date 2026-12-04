//! Persistent zero-alloc `SonaVm` objective evaluation, coordinate micro-polish, and
//! streaming `3 kHz` (`16`-sample) control-trajectory rendering.

use dnam_vm::control::STAGE_TARGET_SLOTS;
use dnam_vm::math::DefaultMathBackend;

use crate::control::stability::{StageTargetBounds, eval_corner_barrier_loss_and_grad};
use crate::error::TrainError;
use crate::perceptual::loss::UattLossWeights;

use super::backend::TargetLossBackend;

#[derive(Clone, Copy)]
pub(super) struct VmObjectiveCtx<'a> {
    pub loss_eval: &'a TargetLossBackend,
    pub weights: UattLossWeights,
    pub bounds: &'a StageTargetBounds,
    pub barrier_weight: f64,
    pub l2_reg: f64,
    pub in_l32: &'a [f32],
    pub in_r32: &'a [f32],
}

pub(super) fn eval_vm_objective_with_reuse(
    vm: &mut dnam_vm::SonaVm<'_, DefaultMathBackend>,
    ctx: &VmObjectiveCtx<'_>,
    st: &[f64; STAGE_TARGET_SLOTS],
    z32: &[f32; 8],
) -> Result<f64, TrainError> {
    let n = ctx.in_l32.len().min(ctx.in_r32.len());
    let st32: [f32; STAGE_TARGET_SLOTS] = core::array::from_fn(|i| {
        if i + 1 < STAGE_TARGET_SLOTS && st[i].is_finite() {
            st[i] as f32
        } else {
            0.0
        }
    });
    vm.reset_with_latched_stage_targets(&st32, z32);
    let lat = vm.get_latency_samples();
    let mut in_pad_l = Vec::with_capacity(n + lat);
    in_pad_l.extend_from_slice(&ctx.in_l32[..n]);
    in_pad_l.resize(n + lat, 0.0);
    let mut in_pad_r = Vec::with_capacity(n + lat);
    in_pad_r.extend_from_slice(&ctx.in_r32[..n]);
    in_pad_r.resize(n + lat, 0.0);
    let mut out_l32 = vec![0.0_f32; n + lat];
    let mut out_r32 = vec![0.0_f32; n + lat];
    vm.process_block(&in_pad_l, &in_pad_r, &mut out_l32, &mut out_r32)?;
    let pred_l: Vec<f64> = out_l32[lat..lat + n]
        .iter()
        .copied()
        .map(f64::from)
        .collect();
    let pred_r: Vec<f64> = out_r32[lat..lat + n]
        .iter()
        .copied()
        .map(f64::from)
        .collect();
    let bd = ctx
        .loss_eval
        .eval_and_adjoint(&pred_l, &pred_r, &ctx.weights, None, None)?;
    let (bar, _) = eval_corner_barrier_loss_and_grad(st, ctx.bounds, ctx.barrier_weight, None);
    let l2: f64 = st[..STAGE_TARGET_SLOTS - 1]
        .iter()
        .map(|&v| v * v)
        .sum::<f64>();
    Ok(bd.total + bar + 0.5 * ctx.l2_reg * l2)
}

pub(super) fn run_vm_micro_polish(
    vm: &mut dnam_vm::SonaVm<'_, DefaultMathBackend>,
    ctx: &VmObjectiveCtx<'_>,
    solved: &mut [f64; STAGE_TARGET_SLOTS],
    opt_slots: &[usize],
    z_stage: &[f64; 8],
    iters: usize,
    eps_init: f64,
) -> Result<(f64, usize, bool), TrainError> {
    let z32: [f32; 8] = core::array::from_fn(|k| {
        if z_stage[k].is_finite() {
            z_stage[k] as f32
        } else {
            0.0
        }
    });
    let mut best_vm_loss = eval_vm_objective_with_reuse(vm, ctx, solved, &z32)?;
    let mut evals = 1_usize;
    let mut micro_polish_accepted = false;
    let eps = eps_init.abs().clamp(1.0e-4, 0.25);
    for sweep in 0..iters {
        let step = eps * 0.5_f64.powi(sweep as i32);
        let mut improved = false;
        for &slot in opt_slots {
            let cur_v = solved[slot];
            let (lo, hi) = (ctx.bounds.min[slot], ctx.bounds.max[slot]);
            for cand_v in [(cur_v + step).clamp(lo, hi), (cur_v - step).clamp(lo, hi)] {
                if (cand_v - cur_v).abs() <= 1.0e-12 {
                    continue;
                }
                let mut cand = *solved;
                cand[slot] = cand_v;
                let cand_loss = eval_vm_objective_with_reuse(vm, ctx, &cand, &z32)?;
                evals += 1;
                if cand_loss.is_finite() && cand_loss < best_vm_loss {
                    best_vm_loss = cand_loss;
                    *solved = cand;
                    micro_polish_accepted = true;
                    improved = true;
                    break;
                }
            }
        }
        if !improved {
            break;
        }
    }
    Ok((best_vm_loss, evals, micro_polish_accepted))
}

/// Renders stereo audio through a single persistent `SonaVm` across a continuous `3 kHz`
/// (`16`-sample) trajectory without `.dnam-bin` re-parsing (`ref[dsp.ctrl.dispatch.micro-ramp]`).
pub fn eval_control_trajectory_3khz_vm(
    vm: &mut dnam_vm::SonaVm<'_, DefaultMathBackend>,
    in_l: &[f32],
    in_r: &[f32],
    trajectory_3khz: &[[f32; STAGE_TARGET_SLOTS]],
    z_stage_3khz: &[[f32; 8]],
) -> Result<(Vec<f64>, Vec<f64>), TrainError> {
    let n = in_l.len().min(in_r.len());
    let mut out_l = vec![0.0_f64; n];
    let mut out_r = vec![0.0_f64; n];
    if n == 0 {
        return Ok((out_l, out_r));
    }
    let zero_t = [0.0_f32; STAGE_TARGET_SLOTS];
    let zero_z = [0.0_f32; 8];
    let t0 = trajectory_3khz.first().unwrap_or(&zero_t);
    let z0 = z_stage_3khz.first().unwrap_or(&zero_z);
    vm.reset_with_latched_stage_targets(t0, z0);

    let mut off = 0_usize;
    let mut tick = 0_usize;
    let mut blk_l = [0.0_f32; 16];
    let mut blk_r = [0.0_f32; 16];
    while off < n {
        let chunk = (n - off).min(16);
        if tick > 0 {
            let st = trajectory_3khz
                .get(tick)
                .or_else(|| trajectory_3khz.last())
                .unwrap_or(&zero_t);
            let zs = z_stage_3khz
                .get(tick)
                .or_else(|| z_stage_3khz.last())
                .unwrap_or(&zero_z);
            vm.set_latched_stage_targets_tick(st, zs);
        }
        vm.process_block(
            &in_l[off..off + chunk],
            &in_r[off..off + chunk],
            &mut blk_l[..chunk],
            &mut blk_r[..chunk],
        )?;
        for i in 0..chunk {
            out_l[off + i] = f64::from(blk_l[i]);
            out_r[off + i] = f64::from(blk_r[i]);
        }
        off += chunk;
        tick += 1;
    }
    Ok((out_l, out_r))
}

#[cfg(test)]
mod tests {
    use dnam_vm::{SonaVm, Tier};

    use super::*;
    use crate::perceptual::loss::UattLossWeights;
    use crate::solver::model::SonaModelF64;
    use crate::solver::pass5_emit::{Pass5EmitConfig, encode_model_to_dnam_bin};

    #[test]
    fn test_vm_micro_polish_and_empty_trajectory_paths() {
        let sr = 48_000.0_f64;
        let mut model = SonaModelF64::new(sr);
        model.oversample_upper_tiers_2x = false;
        model.direct_s2_u_gain = [0.6, 0.5];
        let dnam_bin = encode_model_to_dnam_bin(&model, Pass5EmitConfig::default()).unwrap();
        let mut vm =
            SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(&dnam_bin, Tier::Lite, sr as f32)
                .unwrap();

        let (empty_l, empty_r) =
            eval_control_trajectory_3khz_vm(&mut vm, &[], &[], &[], &[]).expect("empty trajectory");
        assert!(empty_l.is_empty() && empty_r.is_empty());

        let n = 96_usize;
        let in_l32: Vec<f32> = (0..n).map(|i| 0.3 * ((i as f32) * 0.1).sin()).collect();
        let in_r32: Vec<f32> = (0..n).map(|i| 0.25 * ((i as f32) * 0.12).cos()).collect();
        let lat = vm.get_latency_samples();
        let mut pad_l = in_l32.clone();
        let mut pad_r = in_r32.clone();
        pad_l.resize(n + lat, 0.0);
        pad_r.resize(n + lat, 0.0);
        let mut tgt_l32 = vec![0.0_f32; n + lat];
        let mut tgt_r32 = vec![0.0_f32; n + lat];
        let mut true_st = [0.0_f32; STAGE_TARGET_SLOTS];
        true_st[22] = 0.20;
        vm.reset_with_latched_stage_targets(&true_st, &[0.0; 8]);
        vm.process_block(&pad_l, &pad_r, &mut tgt_l32, &mut tgt_r32)
            .unwrap();

        let warmup = 16_usize;
        let tgt_l: Vec<f64> = tgt_l32[lat + warmup..lat + n]
            .iter()
            .map(|&v| f64::from(v))
            .collect();
        let tgt_r: Vec<f64> = tgt_r32[lat + warmup..lat + n]
            .iter()
            .map(|&v| f64::from(v))
            .collect();
        let active_rms_sq =
            (tgt_l.iter().map(|&v| v * v).sum::<f64>() / (tgt_l.len().max(1) as f64)).max(1.0e-18);
        let backend = TargetLossBackend::MseOnly {
            target_l: tgt_l,
            target_r: tgt_r,
            warmup,
            active_rms_sq,
            external_noise_sq: 0.0,
        };
        let bounds = StageTargetBounds::canonical(true, 16.0);
        let ctx = VmObjectiveCtx {
            loss_eval: &backend,
            weights: UattLossWeights {
                w_mse: 1.0,
                ..UattLossWeights::zero()
            },
            bounds: &bounds,
            barrier_weight: 1.0e-6,
            l2_reg: 0.0,
            in_l32: &in_l32,
            in_r32: &in_r32,
        };

        // Slot 31 in `st` must be forced to `0.0` in `st32`, and non-finite `z_stage` entries
        // sanitize to `0.0` inside `run_vm_micro_polish`.
        let mut st_slot31 = [0.0_f64; STAGE_TARGET_SLOTS];
        st_slot31[31] = 1.0;
        let bad_z = [f64::NAN; 8];
        let loss_slot31 =
            eval_vm_objective_with_reuse(&mut vm, &ctx, &st_slot31, &[0.0; 8]).unwrap();
        assert!(loss_slot31.is_finite());

        // Start off target on slot 22: polish improves, then stops on a tight already-optimal point.
        let mut solved = [0.0_f64; STAGE_TARGET_SLOTS];
        solved[22] = 0.05;
        let (loss_after, evals_after, accepted) =
            run_vm_micro_polish(&mut vm, &ctx, &mut solved, &[22], &bad_z, 2, 0.10).unwrap();
        assert!(accepted);
        assert!(evals_after >= 2);
        assert!(loss_after.is_finite() && solved[22] > 0.05);

        // Already at exact target: zero step improvement triggers early break (`!improved`).
        let mut exact = [0.0_f64; STAGE_TARGET_SLOTS];
        exact[22] = 0.20;
        let (_loss_exact, _evals_exact, accepted_exact) =
            run_vm_micro_polish(&mut vm, &ctx, &mut exact, &[22], &[0.0; 8], 3, 0.05).unwrap();
        assert!(!accepted_exact);
    }
}
