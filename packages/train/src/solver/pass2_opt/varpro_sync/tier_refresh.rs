//! Tier-scoped model view materialization and exact host `binary64` `uplo='U'` VarPro
//! readout refresh (`ref[train.pipeline.backbone-trajectory-opt]`).

use crate::error::TrainError;
use crate::gpu::abi::FEATURE_VEC4_STRIDE;

use super::super::super::model::cascade::{downsample_lane_2x_f64, sanitize_unit_f64};
use super::super::super::model::{NUM_FIR_TAPS_ULTRA, SonaModelF64};
use super::super::adjoints::eval_kautz_bank_stereo_v4_and_adjoint;
use super::super::causal_loop::is_op_t_crossbar_coupled;
use super::super::eval::core_adj::active_opt_quads_for_core_quads;
use super::super::eval::{
    Pass2EvalBuffers, eval_model_pass2_audio_with_checkpoints, resolve_host_fir_kernels,
};
use super::super::op_t_quad::has_wet_op_t_output;
use super::super::theta::{TIER_FIR_TAPS, TIER_KAUTZ, TIER_QUADS};
use super::basis::apply_readout_solution;
use super::residual::try_linear_residual_varpro_preserving_w_ro_with_buf;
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
        out.pre_conv_u_gain = ovr.pre_conv_u_gain;
        out.pre_conv_hp_gain = ovr.pre_conv_hp_gain;
        out.direct_s2_u_gain = ovr.direct_s2_u_gain;
        out.direct_s2_hp_gain = ovr.direct_s2_hp_gain;
        for row in 0..(q_count * 4) {
            out.w_ro[row][0..6].copy_from_slice(&ovr.w_ro[row][0..6]);
            out.w_ro[row][6..12].copy_from_slice(&ovr.w_ro[row][6..12]);
        }
        let f_cap = out.active_fir_taps.min(NUM_FIR_TAPS_ULTRA);
        out.fir_l[..f_cap].copy_from_slice(&ovr.fir_l[..f_cap]);
        out.fir_r[..f_cap].copy_from_slice(&ovr.fir_r[..f_cap]);
        let k_cap = out.active_kautz_pairs.min(out.kautz.len());
        for k in 0..k_cap {
            if out.kautz[k].r_low > 0.0 && out.kautz[k].b_gamma > 0.0 {
                out.kautz[k].b_gamma = ovr.kautz_b_gamma[k];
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

/// Evaluates `(pred_l, pred_r)` for a post-core linear readout modification (`direct_s2`,
/// `w_ro[..][6..12]`, `fir`, `kautz_c`) reusing cached core features and pre-conv traces from `buf`
/// without re-running `run_causal_core_cascade_with_crossbar` (`op_t_wet` assumed zero).
pub(super) fn eval_post_core_linear_pred_from_buf(
    view: &SonaModelF64,
    buf: &Pass2EvalBuffers,
    pre_conv_lr: (&[f64], &[f64]),
    q_count: usize,
) -> (Vec<f64>, Vec<f64>) {
    let (c_ux_l, c_ux_r): (&[f64], &[f64]) = if buf.os2x {
        (&buf.core_ux_l, &buf.core_ux_r)
    } else {
        (&buf.ux_l, &buf.ux_r)
    };
    let n_core = c_ux_l.len();
    let n_eff = buf.x_tank_l.len();
    let n = buf.pred_l.len();
    let os_lat = buf.os_lat;
    let sr_base = if view.sample_rate_hz.is_finite() && view.sample_rate_hz > 0.0 {
        view.sample_rate_hz
    } else {
        48_000.0
    };
    let (dir_l, dir_r) = (view.direct_s2_u_gain[0], view.direct_s2_u_gain[1]);
    let (dir_hp_l, dir_hp_r) = (view.direct_s2_hp_gain[0], view.direct_s2_hp_gain[1]);
    let mut core_dir_l = vec![0.0_f64; n_core];
    let mut core_dir_r = vec![0.0_f64; n_core];
    for t in 0..n_core {
        let mut tank_l = dir_l * c_ux_l[t] + dir_hp_l * buf.core_ro_hp_l[t];
        let mut tank_r = dir_r * c_ux_r[t] + dir_hp_r * buf.core_ro_hp_r[t];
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
                tank_l += r[6] * f64::from(odd_l[k])
                    + r[8] * f64::from(even_l[k])
                    + r[10] * f64::from(v_eff_l[k]);
                tank_r += r[7] * f64::from(odd_r[k])
                    + r[9] * f64::from(even_r[k])
                    + r[11] * f64::from(v_eff_r[k]);
            }
        }
        core_dir_l[t] = tank_l;
        core_dir_r[t] = tank_r;
    }

    let (mut x_tank_l, mut x_tank_r) = if buf.os2x {
        (
            downsample_lane_2x_f64(&core_dir_l),
            downsample_lane_2x_f64(&core_dir_r),
        )
    } else {
        (core_dir_l, core_dir_r)
    };

    let (pre_conv_l, pre_conv_r) = pre_conv_lr;
    let active_fir = view.active_fir_taps.min(NUM_FIR_TAPS_ULTRA);
    let (eff_fir_l, eff_fir_r) = resolve_host_fir_kernels(view, active_fir, q_count, sr_base);
    let eff_fir_len = eff_fir_l.len().min(eff_fir_r.len());
    if eff_fir_len > 0 && !pre_conv_l.is_empty() {
        for t in 0..n_eff {
            let (mut fl, mut fr) = (0.0_f64, 0.0_f64);
            for k in 0..eff_fir_len.min(t + 1) {
                fl += eff_fir_l[k] * pre_conv_l[t - k];
                fr += eff_fir_r[k] * pre_conv_r[t - k];
            }
            x_tank_l[t] += fl;
            x_tank_r[t] += fr;
        }
    }

    let active_k = view.active_kautz_pairs.min(view.kautz.len());
    if active_k > 0 && !pre_conv_l.is_empty() {
        let (kl, kr, _) = eval_kautz_bank_stereo_v4_and_adjoint(
            pre_conv_l,
            pre_conv_r,
            &view.kautz[..active_k],
            view.sample_rate_hz,
            None,
            None,
        );
        for t in 0..n_eff {
            x_tank_l[t] += kl[t];
            x_tank_r[t] += kr[t];
        }
    }

    let dry_mix = sanitize_unit_f64(view.tank_dry_mix, -2.0, 2.0, 1.0);
    let pred_l: Vec<f64> = x_tank_l[os_lat..os_lat + n]
        .iter()
        .map(|&v| dry_mix * v)
        .collect();
    let pred_r: Vec<f64> = x_tank_r[os_lat..os_lat + n]
        .iter()
        .map(|&v| dry_mix * v)
        .collect();
    (pred_l, pred_r)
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

    let (pre_conv_l, pre_conv_r) = reconstruct_pre_conv_stereo(&base_view, &base_buf, q_count);
    let mono_identical = n > 0
        && ctx.pairs.in_l[..n] == ctx.pairs.in_r[..n]
        && ctx.pairs.target_l[..n] == ctx.pairs.target_r[..n];
    let sol_l = solve_channel_readouts(ctx, &base_view, &base_buf, &pre_conv_l, false, ti)?;
    let sol_r = if mono_identical {
        sol_l.clone()
    } else {
        solve_channel_readouts(ctx, &base_view, &base_buf, &pre_conv_r, true, ti)?
    };

    let mut best_loss = prev_loss;
    let mut best_alpha: Option<f64> = None;
    let mut sol_model = Box::new(model.clone());
    apply_readout_solution(
        &mut sol_model,
        &base_view,
        ti,
        (&sol_l, &sol_r),
        sync_top_level,
        1.0,
    );
    let sol_view = Box::new(materialize_tier_view(&sol_model, ti));
    let (sol_pred_l, sol_pred_r) = eval_post_core_linear_pred_from_buf(
        &sol_view,
        &base_buf,
        (&pre_conv_l, &pre_conv_r),
        q_count,
    );
    let mut interp_l = vec![0.0_f64; n];
    let mut interp_r = vec![0.0_f64; n];
    for alpha in [1.0_f64, 0.5, 0.25, 0.125] {
        let (cand_pl, cand_pr): (&[f64], &[f64]) = if alpha >= 1.0 {
            (&sol_pred_l, &sol_pred_r)
        } else {
            for t in 0..n {
                interp_l[t] = base_buf.pred_l[t] + alpha * (sol_pred_l[t] - base_buf.pred_l[t]);
                interp_r[t] = base_buf.pred_r[t] + alpha * (sol_pred_r[t] - base_buf.pred_r[t]);
            }
            (&interp_l, &interp_r)
        };
        let cand_loss = ctx
            .loss_eval
            .eval_and_adjoint(cand_pl, cand_pr, &ctx.weights, None, None)?
            .total;
        if cand_loss.is_finite() && cand_loss <= best_loss {
            best_loss = cand_loss;
            best_alpha = Some(alpha);
        }
    }
    let mut best_model: Option<Box<SonaModelF64>> = best_alpha.map(|alpha| {
        if alpha >= 1.0 {
            sol_model
        } else {
            let mut cand_model = Box::new(model.clone());
            apply_readout_solution(
                &mut cand_model,
                &base_view,
                ti,
                (&sol_l, &sol_r),
                sync_top_level,
                alpha,
            );
            cand_model
        }
    });
    let base_pre_sq: f64 = base_view.w_ro[..(q_count * 4).min(16)]
        .iter()
        .flat_map(|row| row[..6].iter())
        .map(|&v| v * v)
        .sum();
    let base_dir_sq: f64 = base_view.w_ro[..(q_count * 4)]
        .iter()
        .flat_map(|row| row[6..12].iter())
        .map(|&v| v * v)
        .sum();
    let pre_conv_only_core =
        base_view.active_fir_taps > 0 && base_pre_sq > 1.0e-8 && base_dir_sq <= 1.0e-10;
    let base_w_ro_sq: f64 = base_view.w_ro[..(q_count * 4)]
        .iter()
        .flat_map(|row| row.iter())
        .map(|&v| v * v)
        .sum();
    let std_w_ro_sq: f64 = best_model.as_ref().map_or(0.0, |m| {
        let w_ro = m.tier_overrides[ti].as_deref().map_or(&m.w_ro, |o| &o.w_ro);
        w_ro[..(q_count * 4)]
            .iter()
            .flat_map(|row| row.iter())
            .map(|&val| val * val)
            .sum()
    });
    let blowup = std_w_ro_sq > 2.0 * base_w_ro_sq + 0.05;
    if allow_residual_fir_fallback
        && base_w_ro_sq > 1.0e-8
        && (pre_conv_only_core
            || best_model.is_none()
            || std_w_ro_sq < 0.70 * base_w_ro_sq
            || blowup)
        && let Some((res_loss, res_model)) = try_linear_residual_varpro_preserving_w_ro_with_buf(
            ctx,
            model,
            &base_view,
            &base_buf,
            (&pre_conv_l, &pre_conv_r),
            ti,
            sync_top_level,
        )?
        && (res_loss <= best_loss
            || (blowup && res_loss <= prev_loss * 1.02)
            || (pre_conv_only_core && res_loss <= best_loss * 1.02))
    {
        best_loss = res_loss;
        best_model = Some(res_model);
    }
    let cur_best_loss = if best_model.is_some() {
        best_loss
    } else {
        prev_loss
    };
    let bilinear_start = best_model.as_deref().unwrap_or(model);
    if let Some((_, bilinear_model)) = super::bilinear_preconv::try_bilinear_preconv_varpro(
        &super::bilinear_preconv::BilinearPreconvSpec {
            ctx,
            base_model: model,
            start_model: bilinear_start,
            base_buf: &base_buf,
            ti,
            sync_top_level,
            mono_identical,
            prev_loss,
            cur_best_loss,
        },
    )? {
        best_model = Some(bilinear_model);
    }
    if let Some(winning) = best_model {
        *model = *winning;
        return Ok(true);
    }
    Ok(false)
}

#[cfg(test)]
mod tests {
    use core::f64::consts::TAU;

    use super::*;
    use crate::perceptual::loss::{SharedUattLossEvaluator, UattLossConfig, UattLossWeights};
    use crate::runner::TrainRunner;
    use crate::solver::model::StereoTrainingPairs;

    #[test]
    fn test_mono_varpro_refresh_produces_bit_exact_lr_readouts() {
        let sr = 48_000.0_f64;
        let n = 1_024_usize;
        let warmup = 32_usize;
        let in_l: Vec<f64> = (0..n)
            .map(|t| {
                let s = (t as f64) / sr;
                0.30 * (TAU * 210.0 * s).sin() + 0.18 * (TAU * 1_150.0 * s).cos()
            })
            .collect();
        let in_r = in_l.clone();
        let tgt_l: Vec<f64> = in_l
            .iter()
            .enumerate()
            .map(|(t, &x)| {
                let prev = if t > 0 { in_l[t - 1] } else { 0.0 };
                0.55 * x + 0.22 * prev + 0.12 * (2.5 * x).tanh()
            })
            .collect();
        let tgt_r = tgt_l.clone();
        let noise = vec![1.0e-5_f64; n];
        let pairs = StereoTrainingPairs {
            in_l: &in_l,
            in_r: &in_r,
            target_l: &tgt_l,
            target_r: &tgt_r,
        };
        let loss_eval = SharedUattLossEvaluator::from_stereo_pairs_and_repeatability(
            pairs,
            Some((&noise, &noise)),
            None,
            UattLossConfig {
                sample_rate_hz: sr,
                warmup,
                single_input: true,
                is_stereo: false,
                ..UattLossConfig::default()
            },
        )
        .unwrap();
        let runner = TrainRunner::cpu();
        let ctx = VarProSyncCtx {
            runner: &runner,
            pairs,
            loss_eval: &loss_eval,
            weights: UattLossWeights::homotopy_at(1.0),
            warmup,
        };

        let mut model = SonaModelF64::new(sr);
        model.active_fir_taps = 32;
        model.core_quads[0].tone_dir = [1.0; 4];
        model.core_quads[0].adaa_drive = [1.5; 4];
        model.w_ro[0][6] = 0.25;
        model.w_ro[0][7] = -0.10;
        let updated = refresh_tier_readouts_varpro(&ctx, &mut model, 0, true).unwrap();
        assert!(updated);
        assert_eq!(model.direct_s2_u_gain[0], model.direct_s2_u_gain[1]);
        assert_eq!(model.direct_s2_hp_gain[0], model.direct_s2_hp_gain[1]);
        for row in &model.w_ro[..16] {
            for p in 0..6 {
                assert_eq!(row[2 * p], row[2 * p + 1], "L != R readout pair {p}");
            }
        }
        assert_eq!(model.fir_l[..32], model.fir_r[..32]);
    }
}
