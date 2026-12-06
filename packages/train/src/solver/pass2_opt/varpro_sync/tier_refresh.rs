//! Tier-scoped model view materialization and exact host `binary64` `uplo='U'` VarPro
//! readout refresh (`ref[train.pipeline.backbone-trajectory-opt]`).

use crate::error::TrainError;
use crate::gpu::abi::FEATURE_VEC4_STRIDE;

use super::super::super::model::cascade::{downsample_lane_2x_f64, sanitize_unit_f64};
use super::super::super::model::{NUM_FIR_TAPS_ULTRA, SonaModelF64};
use super::super::causal_loop::is_op_t_crossbar_coupled;
use super::super::eval::core_adj::active_opt_quads_for_core_quads;
use super::super::eval::eval_model_pass2_audio_with_checkpoints;
use super::super::op_t_quad::has_wet_op_t_output;
use super::super::theta::{TIER_FIR_TAPS, TIER_KAUTZ, TIER_QUADS};
use super::basis::apply_readout_solution;
use super::residual::try_linear_residual_varpro_preserving_w_ro;
use super::{VarProSyncCtx, solve_channel_readouts};

/// Builds a tier-scoped view of `model`, capping active FIR/Kautz counts to `tier_idx`,
/// zeroing `phasor_stereo_phase` at `Lite`, and overlaying any Pass-2/3 linear readout overrides.
#[must_use]
pub(in crate::solver) fn materialize_tier_view(
    model: &SonaModelF64,
    tier_idx: usize,
) -> SonaModelF64 {
    let ti = tier_idx.min(3);
    let q_count = TIER_QUADS[ti];
    let mut out = model.clone();
    out.active_fir_taps = model.active_fir_taps.min(TIER_FIR_TAPS[ti]);
    out.active_kautz_pairs = model.active_kautz_pairs.min(TIER_KAUTZ[ti]);
    if ti == 0 {
        out.phasor_stereo_phase = [0.0; 4];
    }
    if let Some(ref ovr) = model.tier_overrides[ti] {
        out.direct_s2_u_gain = ovr.direct_s2_u_gain;
        out.direct_s2_hp_gain = ovr.direct_s2_hp_gain;
        for row in 0..(q_count * 4) {
            out.w_ro[row][6..12].copy_from_slice(&ovr.w_ro[row][6..12]);
        }
        let f_cap = out.active_fir_taps.min(NUM_FIR_TAPS_ULTRA);
        out.fir_l[..f_cap].copy_from_slice(&ovr.fir_l[..f_cap]);
        out.fir_r[..f_cap].copy_from_slice(&ovr.fir_r[..f_cap]);
        let k_cap = out.active_kautz_pairs.min(out.kautz.len());
        for k in 0..k_cap {
            if out.kautz[k].r_low > 0.0 && out.kautz[k].b_gamma > 0.0 {
                out.kautz[k].c_re_l = ovr.kautz_c_re_l[k];
                out.kautz[k].c_im_l = ovr.kautz_c_im_l[k];
                out.kautz[k].c_re_r = ovr.kautz_c_re_r[k];
                out.kautz[k].c_im_r = ovr.kautz_c_im_r[k];
            } else {
                out.kautz[k].c_re_l = 0.0;
                out.kautz[k].c_im_l = 0.0;
                out.kautz[k].c_re_r = 0.0;
                out.kautz[k].c_im_r = 0.0;
            }
        }
    }
    out
}

pub(in crate::solver::pass2_opt) fn reconstruct_pre_conv_stereo(
    view: &SonaModelF64,
    buf: &super::super::eval::Pass2EvalBuffers,
    q_count: usize,
) -> (Vec<f64>, Vec<f64>) {
    let (c_ux_l, c_ux_r): (&[f64], &[f64]) = if buf.os2x {
        (&buf.core_ux_l, &buf.core_ux_r)
    } else {
        (&buf.ux_l, &buf.ux_r)
    };
    let n_core = c_ux_l.len();
    let (pc_l, pc_r) = (view.pre_conv_u_gain[0], view.pre_conv_u_gain[1]);
    let (pc_hp_l, pc_hp_r) = (view.pre_conv_hp_gain[0], view.pre_conv_hp_gain[1]);
    let mut core_pre_l = vec![0.0_f64; n_core];
    let mut core_pre_r = vec![0.0_f64; n_core];

    for t in 0..n_core {
        let mut bl = pc_l * c_ux_l[t] + pc_hp_l * buf.core_ro_hp_l[t];
        let mut br = pc_r * c_ux_r[t] + pc_hp_r * buf.core_ro_hp_r[t];
        for q in 0..q_count {
            let fbase = (q * n_core + t) * FEATURE_VEC4_STRIDE;
            let v_eff_l = buf.cascade.feature_outputs[fbase];
            let v_eff_r = buf.cascade.feature_outputs[fbase + 1];
            let odd_l = buf.cascade.feature_outputs[fbase + 2];
            let odd_r = buf.cascade.feature_outputs[fbase + 3];
            let even_l = buf.cascade.feature_outputs[fbase + 4];
            let even_r = buf.cascade.feature_outputs[fbase + 5];
            for k in 0..4 {
                let r = &view.w_ro[q * 4 + k];
                bl += r[0] * f64::from(odd_l[k])
                    + r[2] * f64::from(even_l[k])
                    + r[4] * f64::from(v_eff_l[k]);
                br += r[1] * f64::from(odd_r[k])
                    + r[3] * f64::from(even_r[k])
                    + r[5] * f64::from(v_eff_r[k]);
            }
        }
        core_pre_l[t] = bl;
        core_pre_r[t] = br;
    }

    if buf.os2x {
        (
            downsample_lane_2x_f64(&core_pre_l),
            downsample_lane_2x_f64(&core_pre_r),
        )
    } else {
        (core_pre_l, core_pre_r)
    }
}

/// Refreshes strictly linear-in-output readouts (`direct_s2`, `w_ro[..][6..12]`, active early
/// `fir`, and active Kautz residues) for tier `tier_idx` using exact host `uplo='U'` Cholesky,
/// enforcing §2.2 Op-T separability and monotone composite-loss non-regression.
pub(in crate::solver::pass2_opt) fn refresh_tier_readouts_varpro(
    ctx: &VarProSyncCtx<'_>,
    model: &mut SonaModelF64,
    tier_idx: usize,
    sync_top_level: bool,
) -> Result<bool, TrainError> {
    refresh_tier_readouts_varpro_with_options(ctx, model, tier_idx, sync_top_level, true)
}

pub(in crate::solver::pass2_opt) fn refresh_tier_readouts_varpro_with_options(
    ctx: &VarProSyncCtx<'_>,
    model: &mut SonaModelF64,
    tier_idx: usize,
    sync_top_level: bool,
    allow_residual_fir_fallback: bool,
) -> Result<bool, TrainError> {
    let ti = tier_idx.min(3);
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

    let base_view = materialize_tier_view(model, ti);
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

    let (pre_conv_l, pre_conv_r) = reconstruct_pre_conv_stereo(&base_view, &base_buf, q_count);
    let sol_l = solve_channel_readouts(ctx, &base_view, &base_buf, &pre_conv_l, false, ti)?;
    let sol_r = solve_channel_readouts(ctx, &base_view, &base_buf, &pre_conv_r, true, ti)?;

    let mut best_loss = prev_loss;
    let mut best_model: Option<SonaModelF64> = None;
    for alpha in [1.0_f64, 0.5, 0.25, 0.125] {
        let mut cand_model = model.clone();
        apply_readout_solution(
            &mut cand_model,
            &base_view,
            ti,
            (&sol_l, &sol_r),
            sync_top_level,
            alpha,
        );
        let cand_view = materialize_tier_view(&cand_model, ti);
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
        if cand_loss.is_finite() && cand_loss <= best_loss {
            best_loss = cand_loss;
            best_model = Some(cand_model);
        }
    }
    let base_w_ro_sq: f64 = base_view.w_ro[..(q_count * 4)]
        .iter()
        .flat_map(|row| row.iter())
        .map(|&v| v * v)
        .sum();
    let std_w_ro_sq: f64 = best_model.as_ref().map_or(0.0, |m| {
        let v = materialize_tier_view(m, ti);
        v.w_ro[..(q_count * 4)]
            .iter()
            .flat_map(|row| row.iter())
            .map(|&val| val * val)
            .sum()
    });
    let blowup = std_w_ro_sq > 2.0 * base_w_ro_sq + 0.05;
    if allow_residual_fir_fallback
        && base_w_ro_sq > 1.0e-8
        && (best_model.is_none() || std_w_ro_sq < 0.70 * base_w_ro_sq || blowup)
        && let Some((res_loss, res_model)) =
            try_linear_residual_varpro_preserving_w_ro(ctx, model, &base_view, ti, sync_top_level)?
        && (res_loss <= best_loss || (blowup && res_loss <= prev_loss * 1.02))
    {
        best_model = Some(*res_model);
    }
    if let Some(winning) = best_model {
        *model = winning;
        return Ok(true);
    }
    Ok(false)
}
