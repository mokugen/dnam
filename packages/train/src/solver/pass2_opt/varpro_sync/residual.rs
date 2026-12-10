//! Linear-residual and Golub-Pereyra VarPro orthogonalized core-lane readout solvers
//! for [`super`], eliminating the `0.5`-sample `ADAA1` linear delay barrier between
//! early `FIR` taps and `CoreQuad` nonlinear readouts (`ref[train.pipeline.backbone-trajectory-opt]`).

mod orthogonal;
pub(in super::super) use orthogonal::optimize_varpro_orthogonal_core_readouts;

use crate::error::TrainError;

use super::super::super::model::SonaModelF64;
use super::super::super::model::cascade::downsample_lane_2x_f64;
use super::super::eval::{Pass2EvalBuffers, eval_model_pass2_audio_with_checkpoints};
use super::super::theta::TIER_QUADS;
use super::basis::apply_readout_solution;
use super::tier_refresh::eval_post_core_linear_pred_from_buf;
use super::{
    VarProSyncCtx, materialize_tier_view, reconstruct_pre_conv_stereo,
    solve_channel_readouts_with_zero_core_opt,
};

pub(super) fn zero_nonlinear_readouts(view: &mut SonaModelF64) {
    view.direct_s2_u_gain = [0.0; 2];
    view.direct_s2_hp_gain = [0.0; 2];
    view.fir_l.fill(0.0);
    view.fir_r.fill(0.0);
    for kz in &mut view.kautz {
        kz.c_re_l = 0.0;
        kz.c_im_l = 0.0;
        kz.c_re_r = 0.0;
        kz.c_im_r = 0.0;
    }
}

pub(super) fn build_pure_linear_view(base_view: &SonaModelF64) -> SonaModelF64 {
    let mut lin = base_view.clone();
    zero_nonlinear_readouts(&mut lin);
    lin.w_ro = [[0.0; 12]; 40];
    for q in lin.core_quads.iter_mut() {
        q.tone_lp = [0.0; 4];
        q.tone_bp = [0.0; 4];
        q.tone_hp = [0.0; 4];
        q.tone_ap = [0.0; 4];
        q.tone_dir = [0.0; 4];
    }
    lin
}

/// Solves a linear-residual VarPro problem holding `base_view`'s `w_ro` fixed so low-drive
/// `CoreQuad` nonlinearities are not washed out by collinear linear `FIR` columns.
pub(super) fn try_linear_residual_varpro_preserving_w_ro(
    ctx: &VarProSyncCtx<'_>,
    model: &SonaModelF64,
    base_view: &SonaModelF64,
    ti: usize,
    sync_top_level: bool,
) -> Result<Option<(f64, Box<SonaModelF64>)>, TrainError> {
    let n = ctx.pairs.aligned_len();
    let q_count = TIER_QUADS[ti];
    let has_active_dir = base_view.w_ro[..(q_count * 4)]
        .iter()
        .any(|row| row[6..12].iter().any(|&v| v.abs() > 1.0e-9));
    let has_active_pre = base_view.w_ro[..(q_count * 4)]
        .iter()
        .any(|row| row[0..6].iter().any(|&v| v.abs() > 1.0e-9));
    if !has_active_dir && !has_active_pre {
        return Ok(None);
    }
    let base_buf = eval_model_pass2_audio_with_checkpoints(
        ctx.runner,
        base_view,
        &ctx.pairs.in_l[..n],
        &ctx.pairs.in_r[..n],
        q_count,
        false,
    )?;
    if base_buf.causal_loop.is_some() {
        return Ok(None);
    }
    let (pre_conv_l, pre_conv_r) = reconstruct_pre_conv_stereo(base_view, &base_buf, q_count);
    try_linear_residual_varpro_preserving_w_ro_with_buf(
        ctx,
        model,
        base_view,
        &base_buf,
        (&pre_conv_l, &pre_conv_r),
        ti,
        sync_top_level,
    )
}

/// Cached-buffer variant of [`try_linear_residual_varpro_preserving_w_ro`] avoiding any redundant
/// core cascade recomputation.
pub(super) fn try_linear_residual_varpro_preserving_w_ro_with_buf(
    ctx: &VarProSyncCtx<'_>,
    model: &SonaModelF64,
    base_view: &SonaModelF64,
    base_buf: &Pass2EvalBuffers,
    base_pre_lr: (&[f64], &[f64]),
    ti: usize,
    sync_top_level: bool,
) -> Result<Option<(f64, Box<SonaModelF64>)>, TrainError> {
    if base_buf.causal_loop.is_some() {
        return Ok(None);
    }
    let n = ctx.pairs.aligned_len();
    let q_count = TIER_QUADS[ti];
    let has_active_dir = base_view.w_ro[..(q_count * 4)]
        .iter()
        .any(|row| row[6..12].iter().any(|&v| v.abs() > 1.0e-9));
    let has_active_pre = base_view.w_ro[..(q_count * 4)]
        .iter()
        .any(|row| row[0..6].iter().any(|&v| v.abs() > 1.0e-9));
    if !has_active_dir && !has_active_pre {
        return Ok(None);
    }

    let (res_l, res_r): (Vec<f64>, Vec<f64>) = if has_active_dir {
        let mut nl_view = Box::new(base_view.clone());
        zero_nonlinear_readouts(&mut nl_view);
        for row in &mut nl_view.w_ro {
            row[0..6].fill(0.0);
        }
        let (nl_pred_l, nl_pred_r) =
            eval_post_core_linear_pred_from_buf(&nl_view, base_buf, (&[], &[]), q_count);
        (
            (0..n)
                .map(|t| ctx.pairs.target_l[t] - nl_pred_l[t])
                .collect(),
            (0..n)
                .map(|t| ctx.pairs.target_r[t] - nl_pred_r[t])
                .collect(),
        )
    } else {
        (
            ctx.pairs.target_l[..n].to_vec(),
            ctx.pairs.target_r[..n].to_vec(),
        )
    };

    let mut lin_view = Box::new(build_pure_linear_view(base_view));
    if has_active_pre {
        for r in 0..(q_count * 4) {
            lin_view.w_ro[r][0..6].copy_from_slice(&base_view.w_ro[r][0..6]);
        }
        lin_view.core_quads[..q_count].copy_from_slice(&base_view.core_quads[..q_count]);
    }
    let (owned_pre_l, owned_pre_r) = if has_active_pre {
        reconstruct_pre_conv_stereo(&lin_view, base_buf, q_count)
    } else {
        let (c_ux_l, c_ux_r): (&[f64], &[f64]) = if base_buf.os2x {
            (&base_buf.core_ux_l, &base_buf.core_ux_r)
        } else {
            (&base_buf.ux_l, &base_buf.ux_r)
        };
        let n_core = c_ux_l.len();
        let (pc_l, pc_r) = (lin_view.pre_conv_u_gain[0], lin_view.pre_conv_u_gain[1]);
        let (pc_hp_l, pc_hp_r) = (lin_view.pre_conv_hp_gain[0], lin_view.pre_conv_hp_gain[1]);
        let core_pre_l: Vec<f64> = (0..n_core)
            .map(|t| pc_l * c_ux_l[t] + pc_hp_l * base_buf.core_ro_hp_l[t])
            .collect();
        let core_pre_r: Vec<f64> = (0..n_core)
            .map(|t| pc_r * c_ux_r[t] + pc_hp_r * base_buf.core_ro_hp_r[t])
            .collect();
        if base_buf.os2x {
            (
                downsample_lane_2x_f64(&core_pre_l),
                downsample_lane_2x_f64(&core_pre_r),
            )
        } else {
            (core_pre_l, core_pre_r)
        }
    };
    let res_ctx = VarProSyncCtx {
        runner: ctx.runner,
        pairs: super::super::super::model::StereoTrainingPairs {
            in_l: &ctx.pairs.in_l[..n],
            in_r: &ctx.pairs.in_r[..n],
            target_l: &res_l,
            target_r: &res_r,
        },
        loss_eval: ctx.loss_eval,
        weights: ctx.weights,
        warmup: ctx.warmup,
    };
    let onset_lr = (owned_pre_l.as_slice(), owned_pre_r.as_slice());
    let mut sol_l = solve_channel_readouts_with_zero_core_opt(
        &res_ctx,
        &lin_view,
        base_buf,
        &owned_pre_l,
        onset_lr,
        false,
        ti,
        true,
    )?;
    let mut sol_r = solve_channel_readouts_with_zero_core_opt(
        &res_ctx,
        &lin_view,
        base_buf,
        &owned_pre_r,
        onset_lr,
        true,
        ti,
        true,
    )?;
    let n_rows = sol_l.w_ro_6_to_11.len().min(sol_r.w_ro_6_to_11.len());
    for row in 0..n_rows {
        sol_l.w_ro_6_to_11[row] = [
            base_view.w_ro[row][6],
            base_view.w_ro[row][8],
            base_view.w_ro[row][10],
        ];
        sol_r.w_ro_6_to_11[row] = [
            base_view.w_ro[row][7],
            base_view.w_ro[row][9],
            base_view.w_ro[row][11],
        ];
    }

    let mut sol_model = Box::new(model.clone());
    apply_readout_solution(
        &mut sol_model,
        base_view,
        ti,
        (&sol_l, &sol_r),
        sync_top_level,
        1.0,
    );
    let sol_view = Box::new(materialize_tier_view(&sol_model, ti));
    let (sol_pred_l, sol_pred_r) =
        eval_post_core_linear_pred_from_buf(&sol_view, base_buf, base_pre_lr, q_count);

    let mut best_loss = f64::INFINITY;
    let mut best_alpha: Option<f64> = None;
    let mut half_l = vec![0.0_f64; n];
    let mut half_r = vec![0.0_f64; n];
    for alpha in [1.0_f64, 0.5] {
        let (cand_pl, cand_pr): (&[f64], &[f64]) = if alpha >= 1.0 {
            (&sol_pred_l, &sol_pred_r)
        } else {
            for t in 0..n {
                half_l[t] = base_buf.pred_l[t] + alpha * (sol_pred_l[t] - base_buf.pred_l[t]);
                half_r[t] = base_buf.pred_r[t] + alpha * (sol_pred_r[t] - base_buf.pred_r[t]);
            }
            (&half_l, &half_r)
        };
        let cand_loss = ctx
            .loss_eval
            .eval_and_adjoint(cand_pl, cand_pr, &ctx.weights, None, None)?
            .total;
        if cand_loss.is_finite() && cand_loss < best_loss {
            best_loss = cand_loss;
            best_alpha = Some(alpha);
        }
    }
    let best = best_alpha.map(|alpha| {
        if alpha >= 1.0 {
            (best_loss, sol_model)
        } else {
            let mut cand_model = Box::new(model.clone());
            apply_readout_solution(
                &mut cand_model,
                base_view,
                ti,
                (&sol_l, &sol_r),
                sync_top_level,
                alpha,
            );
            (best_loss, cand_model)
        }
    });
    Ok(best)
}
