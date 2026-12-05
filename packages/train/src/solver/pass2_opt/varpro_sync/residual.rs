//! Linear-residual and Golub-Pereyra VarPro orthogonalized core-lane readout solvers
//! for [`super`], eliminating the `0.5`-sample `ADAA1` linear delay barrier between
//! early `FIR` taps and `CoreQuad` nonlinear readouts (`ref[train.pipeline.backbone-trajectory-opt]`).

mod orthogonal;
pub(in super::super) use orthogonal::optimize_varpro_orthogonal_core_readouts;

use crate::error::TrainError;

use super::super::super::model::SonaModelF64;
use super::super::eval::eval_model_pass2_audio_with_checkpoints;
use super::super::theta::TIER_QUADS;
use super::basis::apply_readout_solution;
use super::{
    VarProSyncCtx, materialize_tier_view, reconstruct_pre_conv_stereo, solve_channel_readouts,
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
    for q in &mut lin.core_quads {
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

    let (res_l, res_r): (Vec<f64>, Vec<f64>) = if has_active_dir {
        let mut nl_view = Box::new(base_view.clone());
        zero_nonlinear_readouts(&mut nl_view);
        for row in &mut nl_view.w_ro {
            row[0..6].fill(0.0);
        }
        let nl_buf = eval_model_pass2_audio_with_checkpoints(
            ctx.runner,
            &nl_view,
            &ctx.pairs.in_l[..n],
            &ctx.pairs.in_r[..n],
            q_count,
            false,
        )?;
        if nl_buf.causal_loop.is_some() {
            return Ok(None);
        }
        (
            (0..n)
                .map(|t| ctx.pairs.target_l[t] - nl_buf.pred_l[t])
                .collect(),
            (0..n)
                .map(|t| ctx.pairs.target_r[t] - nl_buf.pred_r[t])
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
    let mut lin_buf = eval_model_pass2_audio_with_checkpoints(
        ctx.runner,
        &lin_view,
        &ctx.pairs.in_l[..n],
        &ctx.pairs.in_r[..n],
        q_count,
        false,
    )?;
    let (lin_pre_l, lin_pre_r) = reconstruct_pre_conv_stereo(&lin_view, &lin_buf, q_count);
    lin_buf.cascade.feature_outputs.fill([0.0; 4]);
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
    let mut sol_l = solve_channel_readouts(&res_ctx, &lin_view, &lin_buf, &lin_pre_l, false, ti)?;
    let mut sol_r = solve_channel_readouts(&res_ctx, &lin_view, &lin_buf, &lin_pre_r, true, ti)?;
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

    let mut best: Option<(f64, Box<SonaModelF64>)> = None;
    for alpha in [1.0_f64, 0.5] {
        let mut cand_model = Box::new(model.clone());
        apply_readout_solution(
            &mut cand_model,
            base_view,
            ti,
            (&sol_l, &sol_r),
            sync_top_level,
            alpha,
        );
        let cand_view = Box::new(materialize_tier_view(&cand_model, ti));
        let cand_buf = eval_model_pass2_audio_with_checkpoints(
            ctx.runner,
            &cand_view,
            &ctx.pairs.in_l[..n],
            &ctx.pairs.in_r[..n],
            q_count,
            false,
        )?;
        let cand_loss = ctx
            .loss_eval
            .eval_and_adjoint(&cand_buf.pred_l, &cand_buf.pred_r, &ctx.weights, None, None)?
            .total;
        if cand_loss.is_finite() && best.as_ref().is_none_or(|(b_loss, _)| cand_loss < *b_loss) {
            best = Some((cand_loss, cand_model));
        }
    }
    Ok(best)
}
