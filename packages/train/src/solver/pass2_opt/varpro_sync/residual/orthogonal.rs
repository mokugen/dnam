//! Golub-Pereyra VarPro orthogonalized core-lane basis optimization over active `CoreQuad[0]`
//! lanes (`ref[train.pipeline.backbone-trajectory-opt]`).

mod search;
use search::search_orthogonal_lane_weights;

use crate::error::TrainError;
use crate::perceptual::loss::UattLossWeights;

use super::super::super::super::model::SonaModelF64;
use super::super::super::super::model::cascade::sanitize_unit_f64;
use super::super::super::causal_loop::is_op_t_crossbar_coupled;
use super::super::super::eval::core_adj::active_opt_quads_for_core_quads;
use super::super::super::eval::{Pass2EvalBuffers, eval_model_pass2_audio_with_checkpoints};
use super::super::super::op_t_quad::has_wet_op_t_output;
use super::super::super::theta::TIER_QUADS;
use super::super::basis::{ChannelReadoutSol, apply_readout_solution};
use super::super::{
    VarProSyncCtx, materialize_tier_view, reconstruct_pre_conv_stereo, solve_channel_readouts,
};
use super::{build_pure_linear_view, zero_nonlinear_readouts};

pub(super) struct OrthogonalCoreLane {
    pub(super) row: usize,
    pub(super) sol_l: ChannelReadoutSol,
    pub(super) sol_r: ChannelReadoutSol,
    pub(super) r_l: Vec<f64>,
    pub(super) r_r: Vec<f64>,
    pub(super) rms_lr: [f64; 2],
    pub(super) pre_proj_lr: [f64; 2],
}

fn combine_orthogonal_channel_sol(
    sol_tgt: &ChannelReadoutSol,
    lanes: &[OrthogonalCoreLane],
    w: &[f64],
    is_right: bool,
) -> ChannelReadoutSol {
    let mut out = sol_tgt.clone();
    for (k, lane) in lanes.iter().enumerate() {
        let wk = w[k];
        if wk.abs() <= 0.0 {
            continue;
        }
        let sk = if is_right { &lane.sol_r } else { &lane.sol_l };
        out.direct_s2_u -= wk * sk.direct_s2_u;
        out.direct_s2_hp -= wk * sk.direct_s2_hp;
        for (dst, &src) in out.fir.iter_mut().zip(&sk.fir) {
            *dst -= wk * src;
        }
        for (dst, &src) in out.kautz_c_re.iter_mut().zip(&sk.kautz_c_re) {
            *dst -= wk * src;
        }
        for (dst, &src) in out.kautz_c_im.iter_mut().zip(&sk.kautz_c_im) {
            *dst -= wk * src;
        }
        if lane.row < out.w_ro_6_to_11.len() {
            out.w_ro_6_to_11[lane.row][0] = wk;
        }
    }
    out
}

struct OrthogonalLinBaseline<'a> {
    lin_view: &'a SonaModelF64,
    lin_buf: &'a Pass2EvalBuffers,
    lin_pre_lr: (&'a [f64], &'a [f64]),
    lin_tgt_mat: &'a SonaModelF64,
}

fn build_orthogonal_core_lanes(
    ctx: &VarProSyncCtx<'_>,
    base_view: &SonaModelF64,
    lin: &OrthogonalLinBaseline<'_>,
    ti: usize,
    use_pre_conv: bool,
) -> Result<Vec<OrthogonalCoreLane>, TrainError> {
    let lin_view = lin.lin_view;
    let lin_buf = lin.lin_buf;
    let (lin_pre_l, lin_pre_r) = lin.lin_pre_lr;
    let lin_tgt_mat = lin.lin_tgt_mat;
    let n = ctx.pairs.aligned_len();
    let q_count = TIER_QUADS[ti];
    let q0 = &base_view.core_quads[0];
    let empty_sol = ChannelReadoutSol {
        direct_s2_u: 0.0,
        direct_s2_hp: 0.0,
        w_ro_6_to_11: Vec::new(),
        fir: Vec::new(),
        kautz_indices: Vec::new(),
        kautz_c_re: Vec::new(),
        kautz_c_im: Vec::new(),
    };
    let w0 = ctx.warmup.min(n.saturating_sub(1));
    let sample_count = n.saturating_sub(w0).max(1) as f64;
    let pre_unit_lr = if use_pre_conv {
        let mut yx_view = Box::new(lin_tgt_mat.clone());
        yx_view.direct_s2_u_gain = [0.0; 2];
        yx_view.direct_s2_hp_gain = [0.0; 2];
        yx_view.pre_conv_u_gain = [1.0, 1.0];
        yx_view.pre_conv_hp_gain = [0.0; 2];
        yx_view.w_ro = [[0.0; 12]; 40];
        yx_view.tier_overrides = [None, None, None, None];
        let yx_buf = eval_model_pass2_audio_with_checkpoints(
            ctx.runner,
            &yx_view,
            &ctx.pairs.in_l[..n],
            &ctx.pairs.in_r[..n],
            q_count,
            false,
        )?;
        Some((yx_buf.pred_l, yx_buf.pred_r))
    } else {
        None
    };

    let mut lanes = Vec::new();
    for row in 0..4_usize.min(q_count * 4) {
        let tone_mag = q0.tone_dir[row].abs()
            + q0.tone_lp[row].abs()
            + q0.tone_bp[row].abs()
            + q0.tone_hp[row].abs()
            + q0.tone_ap[row].abs();
        if q0.adaa_drive[row] <= 0.0 || tone_mag <= 1.0e-9 {
            continue;
        }
        let mut unit_view = Box::new(if use_pre_conv {
            lin_tgt_mat.clone()
        } else {
            base_view.clone()
        });
        if use_pre_conv {
            *unit_view.core_quads = *base_view.core_quads;
            unit_view.direct_s2_u_gain = [0.0; 2];
            unit_view.direct_s2_hp_gain = [0.0; 2];
            unit_view.pre_conv_u_gain = [0.0; 2];
            unit_view.pre_conv_hp_gain = [0.0; 2];
            unit_view.w_ro = [[0.0; 12]; 40];
            unit_view.w_ro[row][0] = 1.0;
            unit_view.w_ro[row][1] = 1.0;
            unit_view.tier_overrides = [None, None, None, None];
        } else {
            zero_nonlinear_readouts(&mut unit_view);
            unit_view.w_ro = [[0.0; 12]; 40];
            unit_view.w_ro[row][6] = 1.0;
            unit_view.w_ro[row][7] = 1.0;
        }
        let unit_buf = eval_model_pass2_audio_with_checkpoints(
            ctx.runner,
            &unit_view,
            &ctx.pairs.in_l[..n],
            &ctx.pairs.in_r[..n],
            q_count,
            false,
        )?;
        if let Some((ref yx_l, ref yx_r)) = pre_unit_lr {
            let proj = |yk: &[f64], yx: &[f64]| -> f64 {
                let (mut num, mut den) = (0.0_f64, 0.0_f64);
                for t in w0..n {
                    num += yk[t] * yx[t];
                    den += yx[t] * yx[t];
                }
                if den > 1.0e-18 { num / den } else { 0.0 }
            };
            let cl = proj(&unit_buf.pred_l, yx_l);
            let cr = proj(&unit_buf.pred_r, yx_r);
            let r_l: Vec<f64> = unit_buf
                .pred_l
                .iter()
                .zip(yx_l)
                .map(|(&u, &x)| u - cl * x)
                .collect();
            let r_r: Vec<f64> = unit_buf
                .pred_r
                .iter()
                .zip(yx_r)
                .map(|(&u, &x)| u - cr * x)
                .collect();
            let max_r = r_l
                .iter()
                .chain(&r_r)
                .fold(0.0_f64, |acc, &v| acc.max(v.abs()));
            if max_r > 1.0e-9 {
                let rms_l = (r_l[w0..n].iter().map(|&v| v * v).sum::<f64>() / sample_count).sqrt();
                let rms_r = (r_r[w0..n].iter().map(|&v| v * v).sum::<f64>() / sample_count).sqrt();
                lanes.push(OrthogonalCoreLane {
                    row,
                    sol_l: empty_sol.clone(),
                    sol_r: empty_sol.clone(),
                    r_l,
                    r_r,
                    rms_lr: [rms_l, rms_r],
                    pre_proj_lr: [cl, cr],
                });
            }
            continue;
        }
        let unit_ctx = VarProSyncCtx {
            runner: ctx.runner,
            pairs: super::super::super::super::model::StereoTrainingPairs {
                in_l: &ctx.pairs.in_l[..n],
                in_r: &ctx.pairs.in_r[..n],
                target_l: &unit_buf.pred_l,
                target_r: &unit_buf.pred_r,
            },
            loss_eval: ctx.loss_eval,
            weights: UattLossWeights::homotopy_at(1.0),
            warmup: ctx.warmup,
        };
        let sol_k_l = solve_channel_readouts(&unit_ctx, lin_view, lin_buf, lin_pre_l, false, ti)?;
        let sol_k_r = solve_channel_readouts(&unit_ctx, lin_view, lin_buf, lin_pre_r, true, ti)?;
        let mut proj_view = Box::new(lin_view.clone());
        apply_readout_solution(
            &mut proj_view,
            lin_view,
            ti,
            (&sol_k_l, &sol_k_r),
            true,
            1.0,
        );
        let proj_mat = Box::new(materialize_tier_view(&proj_view, ti));
        let proj_buf = eval_model_pass2_audio_with_checkpoints(
            ctx.runner,
            &proj_mat,
            &ctx.pairs.in_l[..n],
            &ctx.pairs.in_r[..n],
            q_count,
            false,
        )?;
        let r_l: Vec<f64> = unit_buf
            .pred_l
            .iter()
            .zip(&proj_buf.pred_l)
            .map(|(&u, &p)| u - p)
            .collect();
        let r_r: Vec<f64> = unit_buf
            .pred_r
            .iter()
            .zip(&proj_buf.pred_r)
            .map(|(&u, &p)| u - p)
            .collect();
        let max_r = r_l
            .iter()
            .chain(&r_r)
            .fold(0.0_f64, |acc, &v| acc.max(v.abs()));
        if max_r > 1.0e-9 {
            let rms_l = (r_l[w0..n].iter().map(|&v| v * v).sum::<f64>() / sample_count).sqrt();
            let rms_r = (r_r[w0..n].iter().map(|&v| v * v).sum::<f64>() / sample_count).sqrt();
            lanes.push(OrthogonalCoreLane {
                row,
                sol_l: sol_k_l,
                sol_r: sol_k_r,
                r_l,
                r_r,
                rms_lr: [rms_l, rms_r],
                pre_proj_lr: [0.0; 2],
            });
        }
    }
    Ok(lanes)
}

/// Golub-Pereyra VarPro orthogonalized basis optimization over active `CoreQuad[0]`
/// nonlinear lanes: factors out each lane's linear `FIR + direct_s2` projection
/// `r_k = y_nl_k - P_lin(y_nl_k)` across `direct_s2` and (when `FIR` is active) `pre_conv`
/// so perceptual `SharedUattLossEvaluator` optimization runs barrier-free via exact gradients.
pub(in super::super::super) fn optimize_varpro_orthogonal_core_readouts(
    ctx: &VarProSyncCtx<'_>,
    model: &mut SonaModelF64,
    ti: usize,
    sync_top_level: bool,
) -> Result<bool, TrainError> {
    let ti = ti.min(3);
    let q_count = TIER_QUADS[ti];
    let active_opt = active_opt_quads_for_core_quads(q_count);
    let n = ctx.pairs.aligned_len();
    let dry_mix = sanitize_unit_f64(model.tank_dry_mix, -2.0, 2.0, 1.0);
    let op_t_wet_or_loop = is_op_t_crossbar_coupled(model, q_count)
        || model.transport_quads[..active_opt]
            .iter()
            .any(|tq| has_wet_op_t_output(tq) || tq.g_loop.abs() > 1.0e-9);
    if op_t_wet_or_loop || n <= ctx.warmup + 4 || dry_mix.abs() < 1.0e-6 {
        return Ok(false);
    }

    let base_view = Box::new(materialize_tier_view(model, ti));
    let base_buf = eval_model_pass2_audio_with_checkpoints(
        ctx.runner,
        &base_view,
        &ctx.pairs.in_l[..n],
        &ctx.pairs.in_r[..n],
        q_count,
        false,
    )?;
    if base_buf.causal_loop.is_some() {
        return Ok(false);
    }
    let prev_loss = ctx
        .loss_eval
        .eval_and_adjoint(&base_buf.pred_l, &base_buf.pred_r, &ctx.weights, None, None)?
        .total;
    if !prev_loss.is_finite() {
        return Ok(false);
    }

    let lin_view = Box::new(build_pure_linear_view(&base_view));
    let lin_buf = eval_model_pass2_audio_with_checkpoints(
        ctx.runner,
        &lin_view,
        &ctx.pairs.in_l[..n],
        &ctx.pairs.in_r[..n],
        q_count,
        false,
    )?;
    let (lin_pre_l, lin_pre_r) = reconstruct_pre_conv_stereo(&lin_view, &lin_buf, q_count);
    let sol_tgt_l = solve_channel_readouts(ctx, &lin_view, &lin_buf, &lin_pre_l, false, ti)?;
    let sol_tgt_r = solve_channel_readouts(ctx, &lin_view, &lin_buf, &lin_pre_r, true, ti)?;
    let mut lin_tgt_view = Box::new((*lin_view).clone());
    apply_readout_solution(
        &mut lin_tgt_view,
        &lin_view,
        ti,
        (&sol_tgt_l, &sol_tgt_r),
        true,
        1.0,
    );
    let lin_tgt_mat = Box::new(materialize_tier_view(&lin_tgt_view, ti));
    let lin_tgt_buf = eval_model_pass2_audio_with_checkpoints(
        ctx.runner,
        &lin_tgt_mat,
        &ctx.pairs.in_l[..n],
        &ctx.pairs.in_r[..n],
        q_count,
        false,
    )?;

    let lin_baseline = OrthogonalLinBaseline {
        lin_view: &lin_view,
        lin_buf: &lin_buf,
        lin_pre_lr: (&lin_pre_l, &lin_pre_r),
        lin_tgt_mat: &lin_tgt_mat,
    };
    let dir_lanes = build_orthogonal_core_lanes(ctx, &base_view, &lin_baseline, ti, false)?;
    let can_pre_conv = base_view.active_fir_taps > 0
        && base_view.pre_conv_u_gain.iter().any(|&g| g.abs() > 1.0e-6);
    let pre_lanes = if can_pre_conv {
        build_orthogonal_core_lanes(ctx, &base_view, &lin_baseline, ti, true)?
    } else {
        Vec::new()
    };
    if dir_lanes.is_empty() && pre_lanes.is_empty() {
        return Ok(false);
    }

    let assemble_cand =
        |is_pre: bool, lanes: &[OrthogonalCoreLane], w: &(f64, Vec<f64>, Vec<f64>)| {
            let (sl, sr) = if is_pre {
                (sol_tgt_l.clone(), sol_tgt_r.clone())
            } else {
                (
                    combine_orthogonal_channel_sol(&sol_tgt_l, lanes, &w.1, false),
                    combine_orthogonal_channel_sol(&sol_tgt_r, lanes, &w.2, true),
                )
            };
            let mut cm = Box::new(model.clone());
            apply_readout_solution(&mut cm, &base_view, ti, (&sl, &sr), sync_top_level, 1.0);
            if is_pre {
                for (k, lane) in lanes.iter().enumerate() {
                    cm.w_ro[lane.row][0] = w.1[k];
                    cm.w_ro[lane.row][1] = w.2[k];
                    cm.pre_conv_u_gain[0] -= w.1[k] * lane.pre_proj_lr[0];
                    cm.pre_conv_u_gain[1] -= w.2[k] * lane.pre_proj_lr[1];
                    cm.w_ro[lane.row][6] = 0.0;
                    cm.w_ro[lane.row][7] = 0.0;
                }
                for t_ovr in cm.tier_overrides.iter_mut().take(ti + 1).flatten() {
                    t_ovr.pre_conv_u_gain = cm.pre_conv_u_gain;
                    for lane in lanes {
                        t_ovr.w_ro[lane.row][0] = cm.w_ro[lane.row][0];
                        t_ovr.w_ro[lane.row][1] = cm.w_ro[lane.row][1];
                        t_ovr.w_ro[lane.row][6] = 0.0;
                        t_ovr.w_ro[lane.row][7] = 0.0;
                    }
                }
            }
            cm
        };
    let eval_cand_loss = |cm: &SonaModelF64, tier_i: usize| -> Result<f64, TrainError> {
        let cv = Box::new(materialize_tier_view(cm, tier_i));
        let cb = eval_model_pass2_audio_with_checkpoints(
            ctx.runner,
            &cv,
            &ctx.pairs.in_l[..n],
            &ctx.pairs.in_r[..n],
            TIER_QUADS[tier_i],
            false,
        )?;
        Ok(ctx
            .loss_eval
            .eval_and_adjoint(&cb.pred_l, &cb.pred_r, &ctx.weights, None, None)?
            .total)
    };

    let dir_best = if !dir_lanes.is_empty() {
        Some(search_orthogonal_lane_weights(
            ctx,
            &base_view,
            (&lin_tgt_buf.pred_l, &lin_tgt_buf.pred_r),
            &dir_lanes,
            false,
        )?)
    } else {
        None
    };
    let pre_best = if !pre_lanes.is_empty() {
        Some(search_orthogonal_lane_weights(
            ctx,
            &base_view,
            (&lin_tgt_buf.pred_l, &lin_tgt_buf.pred_r),
            &pre_lanes,
            true,
        )?)
    } else {
        None
    };

    let fir_tail_limit = lin_tgt_mat.active_fir_taps.min(lin_tgt_mat.fir_l.len());
    let fir_has_tail = lin_tgt_mat.active_kautz_pairs > 0
        || (fir_tail_limit > 1
            && lin_tgt_mat.fir_l[1..fir_tail_limit]
                .iter()
                .chain(&lin_tgt_mat.fir_r[1..fir_tail_limit])
                .any(|&v| v.abs() > 1.0e-3));

    let (cand_model, cand_loss) = match (dir_best, pre_best) {
        (None, None) => return Ok(false),
        (Some(d), None) => {
            let cm = assemble_cand(false, &dir_lanes, &d);
            let l = eval_cand_loss(&cm, ti)?;
            (cm, l)
        }
        (None, Some(p)) => {
            let cm = assemble_cand(true, &pre_lanes, &p);
            let l = eval_cand_loss(&cm, ti)?;
            (cm, l)
        }
        (Some(d), Some(p)) => {
            if fir_has_tail && ti > 0 {
                let mut cm_dir = assemble_cand(false, &dir_lanes, &d);
                let mut cm_pre = assemble_cand(true, &pre_lanes, &p);
                let pre_v_hi = Box::new(materialize_tier_view(&cm_pre, ti));
                let l_pre_hi = if let Some((l_p, m_p)) =
                    super::try_linear_residual_varpro_preserving_w_ro(
                        ctx,
                        &cm_pre,
                        &pre_v_hi,
                        ti,
                        sync_top_level,
                    )? {
                    cm_pre = m_p;
                    l_p
                } else {
                    eval_cand_loss(&cm_pre, ti)?
                };
                let l_dir_hi = eval_cand_loss(&cm_dir, ti)?;
                cm_dir.tier_overrides[0] = None;
                cm_pre.tier_overrides[0] = None;
                let dir_v0 = Box::new(materialize_tier_view(&cm_dir, 0));
                let pre_v0 = Box::new(materialize_tier_view(&cm_pre, 0));
                let l_dir_lo = super::try_linear_residual_varpro_preserving_w_ro(
                    ctx, &cm_dir, &dir_v0, 0, false,
                )?
                .map_or_else(|| eval_cand_loss(&cm_dir, 0), |v| Ok(v.0))?;
                let l_pre_lo = super::try_linear_residual_varpro_preserving_w_ro(
                    ctx, &cm_pre, &pre_v0, 0, false,
                )?
                .map_or_else(|| eval_cand_loss(&cm_pre, 0), |v| Ok(v.0))?;
                if l_pre_hi + l_pre_lo <= (l_dir_hi + l_dir_lo) * 1.15 {
                    (cm_pre, l_pre_hi)
                } else {
                    (cm_dir, l_dir_hi)
                }
            } else if p.0 < d.0 * 0.90 {
                let cm = assemble_cand(true, &pre_lanes, &p);
                let l = eval_cand_loss(&cm, ti)?;
                (cm, l)
            } else {
                let cm = assemble_cand(false, &dir_lanes, &d);
                let l = eval_cand_loss(&cm, ti)?;
                (cm, l)
            }
        }
    };
    if cand_loss.is_finite() && cand_loss < prev_loss {
        *model = *cand_model;
        return Ok(true);
    }
    Ok(false)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::losses::canonical_ltas_33_centers_hz;
    use crate::perceptual::loss::{SharedUattLossEvaluator, UattLossConfig, UattLossWeights};
    use crate::runner::TrainRunner;
    use crate::solver::model::StereoTrainingPairs;

    #[test]
    fn test_orthogonal_core_varpro_clears_adaa_half_sample_barrier() {
        let runner = TrainRunner::cpu();
        let n = 4_096_usize;
        let warmup = 64_usize;
        let centers = canonical_ltas_33_centers_hz();
        let make_sig = |phase: f64| -> Vec<f64> {
            (0..n)
                .map(|t| {
                    let tf = t as f64;
                    let sec = tf / 48_000.0;
                    let env =
                        0.25 + 0.75 * (0.5 - 0.5 * (core::f64::consts::TAU * 3.0 * sec).cos());
                    let tones: f64 = centers
                        .iter()
                        .enumerate()
                        .map(|(b, &fc)| {
                            0.045
                                * (core::f64::consts::TAU * fc * sec + phase + 0.37 * (b as f64))
                                    .sin()
                        })
                        .sum();
                    env * tones
                })
                .collect()
        };
        let in_l = make_sig(0.0);
        let in_r = make_sig(0.7);
        let tgt_l: Vec<f64> = in_l
            .iter()
            .map(|&x| {
                let d = 0.9 * x;
                d - 0.08 * d * d * d
            })
            .collect();
        let tgt_r: Vec<f64> = in_r
            .iter()
            .map(|&x| {
                let d = 0.85 * x;
                d - 0.07 * d * d * d
            })
            .collect();

        let loss_eval = SharedUattLossEvaluator::from_stereo_pairs_and_repeatability(
            StereoTrainingPairs {
                in_l: &in_l,
                in_r: &in_r,
                target_l: &tgt_l,
                target_r: &tgt_r,
            },
            None,
            None,
            UattLossConfig {
                sample_rate_hz: 48_000.0,
                warmup,
                ..UattLossConfig::default()
            },
        )
        .unwrap();
        let ctx = VarProSyncCtx {
            runner: &runner,
            pairs: StereoTrainingPairs {
                in_l: &in_l,
                in_r: &in_r,
                target_l: &tgt_l,
                target_r: &tgt_r,
            },
            loss_eval: &loss_eval,
            weights: UattLossWeights::homotopy_at(1.0),
            warmup,
        };

        let mut model = SonaModelF64::new(48_000.0);
        model.pre_conv_u_gain = [1.0, 1.0];
        model.direct_s2_u_gain = [0.85, 0.80];
        model.active_fir_taps = 64;
        model.core_quads[0].tone_dir = [1.0; 4];
        model.core_quads[0].adaa_drive = [0.25, 0.50, 1.0, 2.0];

        let pre_buf =
            eval_model_pass2_audio_with_checkpoints(&runner, &model, &in_l, &in_r, 4, false)
                .unwrap();
        let pre_loss = loss_eval
            .eval_and_adjoint(&pre_buf.pred_l, &pre_buf.pred_r, &ctx.weights, None, None)
            .unwrap()
            .total;

        assert!(optimize_varpro_orthogonal_core_readouts(&ctx, &mut model, 0, true).unwrap());
        let post_buf =
            eval_model_pass2_audio_with_checkpoints(&runner, &model, &in_l, &in_r, 4, false)
                .unwrap();
        let post_loss = loss_eval
            .eval_and_adjoint(&post_buf.pred_l, &post_buf.pred_r, &ctx.weights, None, None)
            .unwrap()
            .total;
        assert!(
            post_loss < 0.25 * pre_loss,
            "expected large orthogonal VarPro improvement: pre={pre_loss}, post={post_loss}"
        );
        let active_nl: f64 = (0..4)
            .map(|r| model.w_ro[r][6].abs() + model.w_ro[r][7].abs())
            .sum();
        assert!(
            active_nl > 0.1,
            "expected nonzero nonlinear CoreQuad[0] readout, got {active_nl}"
        );
    }

    #[test]
    fn test_orthogonal_core_multi_regime_env_ols_ssbroyden_clears_cubic_chirp_gaps() {
        use crate::perceptual::loss::dual_weights::{
            AdaptiveDualWeights, ULTRA_TAU_SQ, UattDualDomain, uatt_score_db,
        };
        use dnam_vm::Tier;

        let runner = TrainRunner::cpu();
        let n = 16_384_usize;
        let sr = 48_000.0_f64;
        let warmup = 64_usize;
        let centers = canonical_ltas_33_centers_hz();
        let make_multi_regime = |phase: f64| -> Vec<f64> {
            (0..n)
                .map(|t| {
                    let sec = (t as f64) / sr;
                    if t < 6_000 {
                        // Regime 1: hot stationary multisine (~0.25 RMS).
                        let tones: f64 = centers
                            .iter()
                            .enumerate()
                            .step_by(2)
                            .map(|(b, &fc)| {
                                0.062
                                    * (core::f64::consts::TAU * fc * sec
                                        + phase
                                        + 0.31 * (b as f64))
                                        .sin()
                            })
                            .sum();
                        tones
                    } else if t < 10_000 {
                        // Regime 2: quiet decay into silent gap.
                        if t > 7_500 && t < 8_600 {
                            0.0
                        } else {
                            0.03 * (core::f64::consts::TAU * 330.0 * sec + phase).sin()
                        }
                    } else {
                        // Regime 3: monophonic broadband log chirp with dynamic envelope.
                        let u = ((t - 10_000) as f64) / 6_384.0;
                        let f_inst = 90.0 * (120.0_f64).powf(u);
                        let ph = core::f64::consts::TAU
                            * 90.0
                            * (6_384.0 / sr)
                            * ((120.0_f64).powf(u) - 1.0)
                            / 120.0_f64.ln();
                        let env = 0.35 + 0.50 * (core::f64::consts::TAU * 3.5 * sec).sin().abs();
                        let _ = f_inst;
                        env * (ph + phase).sin()
                    }
                })
                .collect()
        };
        let in_l = make_multi_regime(0.0);
        let in_r = make_multi_regime(0.35);
        // Causal cubic nonlinear target behind a 2-sample FIR delay.
        let delay_and_cubic = |x: &[f64]| -> Vec<f64> {
            (0..x.len())
                .map(|t| {
                    let y = if t >= 2 { 0.85 * x[t - 2] } else { 0.0 }
                        + if t >= 3 { 0.15 * x[t - 3] } else { 0.0 };
                    let u = 0.65 * y;
                    u - 0.04 * u * u * u
                })
                .collect()
        };
        let tgt_l = delay_and_cubic(&in_l);
        let tgt_r = delay_and_cubic(&in_r);

        let pairs = StereoTrainingPairs {
            in_l: &in_l,
            in_r: &in_r,
            target_l: &tgt_l,
            target_r: &tgt_r,
        };
        let loss_eval = SharedUattLossEvaluator::from_stereo_pairs_and_repeatability(
            pairs,
            None,
            None,
            UattLossConfig {
                sample_rate_hz: sr,
                warmup,
                is_stereo: true,
                ..UattLossConfig::default()
            },
        )
        .unwrap();

        let mut model = SonaModelF64::new(sr);
        model.pre_conv_u_gain = [1.0, 1.0];
        model.active_fir_taps = 64;
        model.fir_l[2] = 0.55;
        model.fir_l[3] = 0.10;
        model.fir_r[2] = 0.55;
        model.fir_r[3] = 0.10;
        model.core_quads[0].tone_dir = [1.0; 4];
        model.core_quads[0].adaa_drive = [0.25, 0.50, 1.0, 2.0];
        model.w_ro[0][6] = 0.15;
        model.w_ro[0][7] = 0.15;

        let active_mask = loss_eval.active_domain_mask();
        let mut dual = AdaptiveDualWeights::new(Tier::Ultra, active_mask);
        let init_buf =
            eval_model_pass2_audio_with_checkpoints(&runner, &model, &in_l, &in_r, 10, false)
                .unwrap();
        let init_bd = loss_eval
            .eval_and_adjoint(
                &init_buf.pred_l,
                &init_buf.pred_r,
                &dual.to_uatt_weights(),
                None,
                None,
            )
            .unwrap();
        dual.step_outer(&init_bd.raw);

        let ctx = VarProSyncCtx {
            runner: &runner,
            pairs,
            loss_eval: &loss_eval,
            weights: dual.to_uatt_weights(),
            warmup,
        };
        assert!(optimize_varpro_orthogonal_core_readouts(&ctx, &mut model, 3, true).unwrap());

        let post_buf =
            eval_model_pass2_audio_with_checkpoints(&runner, &model, &in_l, &in_r, 10, false)
                .unwrap();
        let post_bd = loss_eval
            .eval_and_adjoint(
                &post_buf.pred_l,
                &post_buf.pred_r,
                &dual.to_uatt_weights(),
                None,
                None,
            )
            .unwrap();
        let dyn_db = post_bd.raw.dyn_env.max(0.0).sqrt();
        let spin_db = post_bd.raw.fm_spin.max(0.0).sqrt();
        let score_db = uatt_score_db(Tier::Ultra, &post_bd.raw, active_mask);
        let _ = ULTRA_TAU_SQ[UattDualDomain::DynEnv as usize];
        assert!(dyn_db <= 0.45, "expected DynEnv <= 0.45 dB, got {dyn_db}");
        assert!(spin_db <= 0.15, "expected Spin <= 0.15 dB, got {spin_db}");
        assert!(
            score_db < -3.0,
            "expected Ultra uatt_score_db < -3.0 dB, got {score_db}"
        );
    }
}
