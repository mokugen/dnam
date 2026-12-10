//! Fast prefix `CoreSvfG + CoreAdaaDrive` polish for Phase-2A prescreen candidates
//! (`ref[train.pipeline.backbone-trajectory-opt]`, `REQ-1.9`).

use crate::error::TrainError;
use crate::linalg::adamw::{AdamWConfig, AdamWState, cosine_lr_with_warmup};
use crate::linalg::coords::ScaledCoordSpace;

use super::super::super::model::SonaModelF64;
use super::super::eval::{
    Pass2AdjInput, assemble_pass2_gradients, eval_model_pass2_audio_pred_only,
    eval_model_pass2_audio_with_checkpoints,
};
use super::super::theta::{ParamKind, TIER_QUADS, ThetaLayout};
use super::super::varpro_sync::{
    VarProSyncCtx, materialize_tier_view, refresh_tier_readouts_varpro,
};

pub(super) const PRESCREEN_SVF_DRIVE_POLISH_STEPS: usize = 8;

/// Runs a short `CoreSvfG + CoreAdaaDrive` AdamW polish + `VarPro` readout refresh on `model`
/// over the prescreen prefix window (`w0 = homotopy_at(0.0)`), keeping the better of `init_loss`
/// and the polished basin so driven seeds with offset initial `fc` can align before final pruning.
pub(super) fn polish_prescreen_svf_drive(
    ctx: &VarProSyncCtx<'_>,
    model: &mut SonaModelF64,
    eval_ti: usize,
    sync_top: bool,
    init_loss: f64,
) -> Result<f64, TrainError> {
    let n = ctx.pairs.aligned_len();
    let ti = eval_ti.min(3);
    let q_count = TIER_QUADS[ti];
    let layout = ThetaLayout::for_tier_from_model_pass2(model, ti, false, false, 128.0, 0.9992);
    let svf_drive_mask: Vec<bool> = layout
        .entries_kinds()
        .iter()
        .map(|k| {
            matches!(
                k,
                ParamKind::CoreSvfG(_, _) | ParamKind::CoreAdaaDrive(_, _)
            )
        })
        .collect();
    if !svf_drive_mask.iter().any(|&keep| keep) {
        return Ok(init_loss);
    }

    let orig = Box::new(model.clone());
    let (init_phys, bounds) = layout.pack(model);
    let scales = layout.coord_scales(n);
    let (space, mut u) = ScaledCoordSpace::new(
        "prescreen_svf_drive_polish",
        &init_phys,
        &bounds,
        Some(&scales),
    )?;
    let dim = layout.dim();
    let mut x = vec![0.0_f64; dim];
    let mut jac = vec![0.0_f64; dim];
    let mut gx = vec![0.0_f64; dim];
    let mut gu = vec![0.0_f64; dim];
    let mut gl = vec![0.0_f64; n];
    let mut gr = vec![0.0_f64; n];
    let mut adamw = AdamWState::new(dim);
    let cfg = AdamWConfig {
        lr_max: 2.0e-2,
        lr_min: 4.0e-3,
        warmup_steps: 1,
        weight_decay: 0.0,
        grad_clip_norm: 10.0,
        ..AdamWConfig::default()
    };

    let mut work = Box::new(model.clone());
    let mut best_model = Box::new(model.clone());
    let mut best_loss = if init_loss.is_finite() {
        init_loss
    } else {
        f64::INFINITY
    };

    for step in 0..PRESCREEN_SVF_DRIVE_POLISH_STEPS {
        space.decode(&u, &mut x, &mut jac);
        layout.unpack_masked(&x, &mut work, &svf_drive_mask);
        let view = materialize_tier_view(&work, ti);
        let buf = eval_model_pass2_audio_with_checkpoints(
            ctx.runner,
            &view,
            ctx.pairs.in_l,
            ctx.pairs.in_r,
            q_count,
            true,
        )?;
        gl.fill(0.0);
        gr.fill(0.0);
        let bd = ctx.loss_eval.eval_and_adjoint(
            &buf.pred_l,
            &buf.pred_r,
            &ctx.weights,
            Some(&mut gl),
            Some(&mut gr),
        )?;
        if bd.total.is_finite() && bd.total < best_loss {
            best_loss = bd.total;
            best_model.clone_from(&work);
        }
        let grads = assemble_pass2_gradients(
            ctx.runner,
            &Pass2AdjInput {
                model: &view,
                in_l: ctx.pairs.in_l,
                in_r: ctx.pairs.in_r,
                buf: &buf,
                gl: &gl,
                gr: &gr,
                q_opt: layout.q_opt,
                k_opt: layout.k_opt,
            },
        )?;
        layout.write_grad(&view, &grads, &mut gx);
        space.pullback_grad(&gx, &jac, &mut gu);
        for (dst, &keep) in gu.iter_mut().zip(&svf_drive_mask) {
            if !keep {
                *dst = 0.0;
            }
        }
        let lr = cosine_lr_with_warmup(step, PRESCREEN_SVF_DRIVE_POLISH_STEPS, &cfg);
        adamw.step_u(&mut u, &mut gu, lr, &cfg, Some(space.scales()));
        if step == 3 {
            space.decode(&u, &mut x, &mut jac);
            layout.unpack_masked(&x, &mut work, &svf_drive_mask);
            let _ = refresh_tier_readouts_varpro(ctx, &mut work, ti, sync_top)?;
            let mid_view = materialize_tier_view(&work, ti);
            let (ml, mr) = eval_model_pass2_audio_pred_only(
                ctx.runner,
                &mid_view,
                ctx.pairs.in_l,
                ctx.pairs.in_r,
                q_count,
            )?;
            let mid_loss = ctx
                .loss_eval
                .eval_and_adjoint(&ml, &mr, &ctx.weights, None, None)?
                .total;
            if mid_loss.is_finite() && mid_loss < best_loss {
                best_loss = mid_loss;
                best_model.clone_from(&work);
            }
            adamw.reset_moments();
        }
    }

    space.decode(&u, &mut x, &mut jac);
    layout.unpack_masked(&x, &mut work, &svf_drive_mask);
    let _ = refresh_tier_readouts_varpro(ctx, &mut work, ti, sync_top)?;
    let work_view = materialize_tier_view(&work, ti);
    let (pl, pr) = eval_model_pass2_audio_pred_only(
        ctx.runner,
        &work_view,
        ctx.pairs.in_l,
        ctx.pairs.in_r,
        q_count,
    )?;
    let work_loss = ctx
        .loss_eval
        .eval_and_adjoint(&pl, &pr, &ctx.weights, None, None)?
        .total;

    let mut chosen = if work_loss.is_finite() && work_loss < best_loss {
        best_loss = work_loss;
        work
    } else {
        best_model
    };
    if best_loss < init_loss {
        let _ = refresh_tier_readouts_varpro(ctx, &mut chosen, ti, sync_top)?;
        let fin_view = materialize_tier_view(&chosen, ti);
        let (fl, fr) = eval_model_pass2_audio_pred_only(
            ctx.runner,
            &fin_view,
            ctx.pairs.in_l,
            ctx.pairs.in_r,
            q_count,
        )?;
        let fin_loss = ctx
            .loss_eval
            .eval_and_adjoint(&fl, &fr, &ctx.weights, None, None)?
            .total;
        if fin_loss.is_finite() && fin_loss < init_loss {
            *model = *chosen;
            return Ok(fin_loss);
        }
    }

    *model = *orig;
    Ok(init_loss)
}

#[cfg(test)]
mod tests {
    use core::f64::consts::TAU;

    use crate::perceptual::loss::{SharedUattLossEvaluator, UattLossConfig, UattLossWeights};
    use crate::runner::TrainRunner;
    use crate::solver::model::StereoTrainingPairs;

    use super::*;

    #[test]
    fn test_polish_prescreen_svf_drive_improves_offset_fc_driven_basin() {
        let runner = TrainRunner::cpu();
        let sr = 48_000.0_f64;
        let n = 1_024_usize;
        let in_l: Vec<f64> = (0..n)
            .map(|t| {
                let s = (t as f64) / sr;
                0.35 * (TAU * 220.0 * s).sin()
                    + 0.25 * (TAU * 1_100.0 * s).cos()
                    + 0.15 * (TAU * 3_400.0 * s).sin()
            })
            .collect();
        // Target: 1.5 kHz HPF + tanh nonlinearity.
        let a_hp = (-TAU * 1_500.0 / sr).exp();
        let mut st = 0.0_f64;
        let mut prev_x = 0.0_f64;
        let tgt_l: Vec<f64> = in_l
            .iter()
            .map(|&x| {
                st = a_hp * (st + x - prev_x);
                prev_x = x;
                (3.0 * st).tanh() * 0.65
            })
            .collect();
        let pairs = StereoTrainingPairs {
            in_l: &in_l,
            in_r: &in_l,
            target_l: &tgt_l,
            target_r: &tgt_l,
        };
        let loss_eval = SharedUattLossEvaluator::from_stereo_pairs_and_repeatability(
            pairs,
            None,
            None,
            UattLossConfig {
                sample_rate_hz: sr,
                warmup: 64,
                ..UattLossConfig::default()
            },
        )
        .unwrap();
        let ctx = VarProSyncCtx {
            runner: &runner,
            pairs,
            loss_eval: &loss_eval,
            weights: UattLossWeights::homotopy_at(0.0),
            warmup: 64,
        };
        let mut model = SonaModelF64::new(sr);
        // Deliberately mis-tuned initial CoreQuad[0] cutoff (~120 Hz) and drive (1.0).
        model.core_quads[0].svf_g = [(core::f64::consts::PI * 120.0 / sr).tan(); 4];
        model.core_quads[0].tone_hp = [1.0; 4];
        model.core_quads[0].tone_dir = [0.0; 4];
        model.core_quads[0].adaa_drive = [1.0; 4];
        let _ = refresh_tier_readouts_varpro(&ctx, &mut model, 0, true).unwrap();
        let init_view = materialize_tier_view(&model, 0);
        let (pl, pr) =
            eval_model_pass2_audio_pred_only(&runner, &init_view, &in_l, &in_l, 4).unwrap();
        let init_loss = loss_eval
            .eval_and_adjoint(&pl, &pr, &ctx.weights, None, None)
            .unwrap()
            .total;
        let fin_loss = polish_prescreen_svf_drive(&ctx, &mut model, 0, true, init_loss).unwrap();
        assert!(
            fin_loss < init_loss * 0.92,
            "expected CoreSvfG+CoreAdaaDrive polish to reduce loss: init={init_loss} fin={fin_loss}"
        );
    }

    #[test]
    fn test_unpack_masked_preserves_svf_g_tan_pi_r_and_zero_sentinels() {
        let mut model = SonaModelF64::new(48_000.0);
        model.core_quads[0].svf_g = [0.02, 0.08, 0.25, 0.75];
        model.core_quads[0].adaa_drive = [0.5, 1.5, 3.0, 6.0];
        model.op_n_pre_beta_q = 0.0;
        let layout = ThetaLayout::for_tier_from_model_pass2(&model, 0, false, false, 128.0, 0.9992);
        let svf_drive_mask: Vec<bool> = layout
            .entries_kinds()
            .iter()
            .map(|k| {
                matches!(
                    k,
                    ParamKind::CoreSvfG(_, _) | ParamKind::CoreAdaaDrive(_, _)
                )
            })
            .collect();
        let (init_phys, _) = layout.pack(&model);
        let mut work = model.clone();
        layout.unpack_masked(&init_phys, &mut work, &svf_drive_mask);
        for q in 0..4 {
            for l in 0..4 {
                assert!(
                    (work.core_quads[q].svf_g[l] - model.core_quads[q].svf_g[l]).abs() < 1.0e-12,
                    "q{q}.svf_g[{l}] changed: got={} exp={}",
                    work.core_quads[q].svf_g[l],
                    model.core_quads[q].svf_g[l]
                );
            }
        }
        assert_eq!(work.op_n_pre_beta_q, 0.0);
    }
}
