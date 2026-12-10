//! Alternating bilinear `binary64` `uplo='U'` `VarPro` solver coupling `CoreQuad` nonlinear
//! features (`w_ro[..][0..6]`), shared `pre_conv` gains, `direct_s2` gains, and `ModalConvolver`
//! early `FIR` taps (`ref[train.pipeline.backbone-trajectory-opt]`).
//!
//! Resolves the bilinear plateau where `Pass 1` initializes `pre_conv_u_gain != 0, w_ro[..][0..6] = 0`
//! on series `Nonlinear -> Linear IR/Cab/Oversampler` chains and standard frozen-`pre_conv` `VarPro`
//! becomes trapped in parallel `FIR(u) + Direct(CoreQuad)`.

mod basis_step;

use crate::error::TrainError;

use super::super::super::model::cascade::sanitize_unit_f64;
use super::super::super::model::{NUM_FIR_TAPS_ULTRA, SonaModelF64};
use super::super::eval::{Pass2EvalBuffers, resolve_host_fir_kernels};
use super::super::theta::{TIER_FIR_TAPS, TIER_QUADS};
use super::basis::{apply_readout_solution, compute_inverse_rms_sample_weights_f32};
use super::tier_refresh::eval_post_core_linear_pred_from_buf;
use super::{
    VarProSyncCtx, materialize_tier_view, reconstruct_pre_conv_stereo, solve_channel_readouts,
};
use basis_step::{
    ChannelPreconvStepSol, JointPreconvSolveSpec, apply_preconv_step_with_gauge_norm,
    extract_channel_basis_1x, has_active_core_nonlinearity, restore_top_level_preconv,
    solve_channel_joint_preconv_and_direct, sync_sibling_tier_overrides_preconv,
};

const MAX_BILINEAR_PRECONV_SWEEPS_SMALL: usize = 12;
const MAX_BILINEAR_PRECONV_SWEEPS_LARGE: usize = 3;
const BILINEAR_LARGE_FRAME_THRESHOLD: usize = 4_096;
const BILINEAR_STRICT_IMPROVE_EPS: f64 = 1.0e-12;
const BILINEAR_EARLY_STOP_REL: f64 = 5.0e-3;

pub(super) struct BilinearPreconvSpec<'a> {
    pub ctx: &'a VarProSyncCtx<'a>,
    pub base_model: &'a SonaModelF64,
    pub start_model: &'a SonaModelF64,
    pub base_buf: &'a Pass2EvalBuffers,
    pub ti: usize,
    pub sync_top_level: bool,
    pub mono_identical: bool,
    pub prev_loss: f64,
    pub cur_best_loss: f64,
}

/// Runs alternating bilinear `VarPro` sweeps (`pre_conv + CoreQuad` -> gauge norm ->
/// `FIR + direct_s2`) using cached `base_buf` cascade features, committing strictly when full
/// `ctx.loss_eval` beats both `prev_loss` and `cur_best_loss`.
pub(super) fn try_bilinear_preconv_varpro(
    spec: &BilinearPreconvSpec<'_>,
) -> Result<Option<(f64, Box<SonaModelF64>)>, TrainError> {
    let ctx = spec.ctx;
    let base_model = spec.base_model;
    let start_model = spec.start_model;
    let base_buf = spec.base_buf;
    let ti = spec.ti;
    let sync_top_level = spec.sync_top_level;
    let mono_identical = spec.mono_identical;
    let prev_loss = spec.prev_loss;
    let cur_best_loss = spec.cur_best_loss;
    if base_buf.causal_loop.is_some() {
        return Ok(None);
    }
    let ti = ti.min(3);
    let q_count = TIER_QUADS[ti];
    let lite_rows = (q_count.min(4)) * 4;
    let start_view = Box::new(materialize_tier_view(start_model, ti));
    let base_view = Box::new(materialize_tier_view(base_model, ti));
    if start_view.active_fir_taps == 0 || start_view.active_kautz_pairs > 0 {
        return Ok(None);
    }
    let start_pre_u_active = start_view.pre_conv_u_gain[0].abs() > 1.0e-6
        || start_view.pre_conv_u_gain[1].abs() > 1.0e-6
        || start_view.pre_conv_hp_gain[0].abs() > 1.0e-6
        || start_view.pre_conv_hp_gain[1].abs() > 1.0e-6;
    const PRE_CONV_DRAIN_FLOOR: f64 = 0.02;
    let start_pre_u_large = start_view.pre_conv_u_gain[0].abs() >= PRE_CONV_DRAIN_FLOOR
        || start_view.pre_conv_u_gain[1].abs() >= PRE_CONV_DRAIN_FLOOR
        || start_view.pre_conv_hp_gain[0].abs() >= PRE_CONV_DRAIN_FLOOR
        || start_view.pre_conv_hp_gain[1].abs() >= PRE_CONV_DRAIN_FLOOR;
    let start_pre_w_sq: f64 = start_view.w_ro[..lite_rows]
        .iter()
        .flat_map(|row| row[..6].iter())
        .map(|&v| v * v)
        .sum();
    if !(start_pre_u_active || start_pre_w_sq > 1.0e-6) {
        return Ok(None);
    }
    let use_two_phase_pre_u = start_pre_u_large || (start_pre_u_active && start_pre_w_sq <= 1.0e-6);
    if !has_active_core_nonlinearity(&start_view, base_buf, q_count) {
        return Ok(None);
    }

    let n = ctx.pairs.aligned_len();
    let lat = base_buf.os_lat;
    let n_eff = n + lat;
    let w = ctx.warmup.min(n.saturating_sub(1));
    let w_eff = w + lat;
    if n_eff <= w_eff {
        return Ok(None);
    }
    let active_fir = start_view
        .active_fir_taps
        .min(TIER_FIR_TAPS[ti])
        .min(NUM_FIR_TAPS_ULTRA);
    if active_fir == 0 {
        return Ok(None);
    }

    let sr_base = if start_view.sample_rate_hz.is_finite() && start_view.sample_rate_hz > 0.0 {
        start_view.sample_rate_hz
    } else {
        48_000.0
    };
    let (start_fir_l, start_fir_r) =
        resolve_host_fir_kernels(&start_view, active_fir, q_count, sr_base);
    let start_fir_norm_sq: f64 = start_fir_l.iter().chain(&start_fir_r).map(|&v| v * v).sum();
    if start_fir_norm_sq < 0.02 && start_pre_w_sq > 1.0e-6 {
        return Ok(None);
    }
    let work_model = if start_fir_norm_sq > 1.0e-12 {
        Box::new(start_model.clone())
    } else {
        let (base_fir_l, base_fir_r) =
            resolve_host_fir_kernels(&base_view, active_fir, q_count, sr_base);
        let base_fir_norm_sq: f64 = base_fir_l.iter().chain(&base_fir_r).map(|&v| v * v).sum();
        if base_fir_norm_sq <= 1.0e-12 {
            return Ok(None);
        }
        Box::new(base_model.clone())
    };
    drop(start_view);
    drop(base_view);

    let basis_l = extract_channel_basis_1x(base_buf, q_count, false);
    let basis_r = if mono_identical {
        None
    } else {
        Some(extract_channel_basis_1x(base_buf, q_count, true))
    };
    let sw_f32 = compute_inverse_rms_sample_weights_f32(
        &ctx.pairs.target_l[w..n],
        &ctx.pairs.target_r[w..n],
        sr_base,
    );
    let tgts_l_f32: Vec<f32> = ctx.pairs.target_l[w..n]
        .iter()
        .zip(sw_f32.iter())
        .map(|(&v, &wi)| (v as f32) * wi)
        .collect();
    let tgts_r_f32: Vec<f32> = if mono_identical {
        Vec::new()
    } else {
        ctx.pairs.target_r[w..n]
            .iter()
            .zip(sw_f32.iter())
            .map(|(&v, &wi)| (v as f32) * wi)
            .collect()
    };

    let sync_pre_conv = ti == 0 && base_model.tier_overrides[1..].iter().all(Option::is_none);
    let sync_top_pre_conv = ti == 0 || sync_top_level || base_model.tier_overrides[0].is_none();
    let entry_best_loss = cur_best_loss.min(prev_loss);
    let mut best_loss = entry_best_loss;
    let mut best_model: Option<Box<SonaModelF64>> = None;

    let base_w_ro_sq: f64 = {
        let bv = materialize_tier_view(base_model, ti);
        bv.w_ro[..(q_count * 4)]
            .iter()
            .flat_map(|r| r.iter())
            .map(|&v| v * v)
            .sum()
    };
    let base_fir_l2_sq: f64 = {
        let bv = materialize_tier_view(base_model, ti);
        bv.fir_l[..active_fir]
            .iter()
            .chain(&bv.fir_r[..active_fir])
            .map(|&v| v * v)
            .sum()
    };

    let base_sweeps = if n > BILINEAR_LARGE_FRAME_THRESHOLD {
        MAX_BILINEAR_PRECONV_SWEEPS_LARGE
    } else {
        MAX_BILINEAR_PRECONV_SWEEPS_SMALL
    };
    let max_sweeps = if !use_two_phase_pre_u && n > 4_096 {
        base_sweeps.min(2)
    } else {
        base_sweeps
    };

    let run_sweep_step = |cur_model: &SonaModelF64,
                          include_pre_u_hp: bool|
     -> Result<(f64, Box<SonaModelF64>, bool), TrainError> {
        let cur_view = Box::new(materialize_tier_view(cur_model, ti));
        let dry_mix = sanitize_unit_f64(cur_view.tank_dry_mix, -2.0, 2.0, 1.0);
        let (eff_fir_l, eff_fir_r) =
            resolve_host_fir_kernels(&cur_view, active_fir, q_count, sr_base);
        let fir_sq: f64 = eff_fir_l.iter().chain(&eff_fir_r).map(|&v| v * v).sum();
        if fir_sq <= 1.0e-12 {
            return Ok((f64::INFINITY, Box::new(cur_model.clone()), true));
        }
        let sol_l = solve_channel_joint_preconv_and_direct(&JointPreconvSolveSpec {
            ctx,
            view: &cur_view,
            basis: &basis_l,
            eff_fir: &eff_fir_l,
            sw_f32: &sw_f32,
            tgts_f32: &tgts_l_f32,
            w_eff,
            n_eff,
            dry_mix,
            q_count,
            is_right: false,
            include_pre_u_hp,
            include_dir_core: true,
        })?;
        let sol_r = if let Some(ref br) = basis_r {
            solve_channel_joint_preconv_and_direct(&JointPreconvSolveSpec {
                ctx,
                view: &cur_view,
                basis: br,
                eff_fir: &eff_fir_r,
                sw_f32: &sw_f32,
                tgts_f32: &tgts_r_f32,
                w_eff,
                n_eff,
                dry_mix,
                q_count,
                is_right: true,
                include_pre_u_hp,
                include_dir_core: true,
            })?
        } else {
            ChannelPreconvStepSol {
                pre_u: sol_l.pre_u,
                pre_hp: sol_l.pre_hp,
                pre_w_ro: sol_l.pre_w_ro.clone(),
                dir_u: sol_l.dir_u,
                dir_hp: sol_l.dir_hp,
                dir_w_ro: sol_l.dir_w_ro.clone(),
            }
        };

        let mut cand_model = Box::new(cur_model.clone());
        apply_preconv_step_with_gauge_norm(
            &mut cand_model,
            &sol_l,
            &sol_r,
            ti,
            active_fir,
            q_count,
            sync_top_level,
        );
        let cand_view = Box::new(materialize_tier_view(&cand_model, ti));
        let (pre_conv_l, pre_conv_r) = reconstruct_pre_conv_stereo(&cand_view, base_buf, q_count);

        let ro_l = solve_channel_readouts(ctx, &cand_view, base_buf, &pre_conv_l, false, ti)?;
        let ro_r = if mono_identical {
            ro_l.clone()
        } else {
            solve_channel_readouts(ctx, &cand_view, base_buf, &pre_conv_r, true, ti)?
        };

        let mut step_c_model = cand_model;
        apply_readout_solution(
            &mut step_c_model,
            &cand_view,
            ti,
            (&ro_l, &ro_r),
            sync_top_level,
            1.0,
        );
        if sync_pre_conv {
            sync_sibling_tier_overrides_preconv(&mut step_c_model, lite_rows);
        } else if !sync_top_pre_conv {
            restore_top_level_preconv(&mut step_c_model, cur_model, lite_rows);
        }

        let step_c_view = Box::new(materialize_tier_view(&step_c_model, ti));
        let (pred_c_l, pred_c_r) = eval_post_core_linear_pred_from_buf(
            &step_c_view,
            base_buf,
            (&pre_conv_l, &pre_conv_r),
            q_count,
        );
        let loss_c = ctx
            .loss_eval
            .eval_and_adjoint(&pred_c_l, &pred_c_r, &ctx.weights, None, None)?
            .total;

        Ok((loss_c, step_c_model, false))
    };

    let mut run_chain = |include_pre_u_hp: bool| -> Result<(), TrainError> {
        let mut chain_model = work_model.clone();
        let mut chain_best = entry_best_loss;
        for sweep in 0..max_sweeps {
            let (chosen_loss, chosen_model, fir_empty) =
                run_sweep_step(&chain_model, include_pre_u_hp)?;
            if fir_empty || !chosen_loss.is_finite() {
                break;
            }
            let cand_w_ro_sq: f64 = {
                let cv = Box::new(materialize_tier_view(&chosen_model, ti));
                cv.w_ro[..(q_count * 4)]
                    .iter()
                    .flat_map(|r| r.iter())
                    .map(|&v| v * v)
                    .sum()
            };
            let cand_fir_sq: f64 = {
                let cv = Box::new(materialize_tier_view(&chosen_model, ti));
                cv.fir_l[..active_fir]
                    .iter()
                    .chain(&cv.fir_r[..active_fir])
                    .map(|&v| v * v)
                    .sum()
            };
            let rel_vs_entry = if entry_best_loss.is_finite() && entry_best_loss > 1.0e-12 {
                (entry_best_loss - chosen_loss) / entry_best_loss
            } else {
                0.0
            };
            let norm_blowup = (cand_w_ro_sq > 8.0 * base_w_ro_sq.max(0.25) + 4.0
                || cand_fir_sq > 4.0 * base_fir_l2_sq.max(0.25) + 0.5)
                && rel_vs_entry < 0.15;
            if norm_blowup {
                break;
            }
            if chosen_loss + BILINEAR_STRICT_IMPROVE_EPS < best_loss
                && chosen_loss + BILINEAR_STRICT_IMPROVE_EPS < prev_loss
            {
                best_loss = chosen_loss;
                best_model = Some(chosen_model.clone());
            }
            let rel_gain = (chain_best - chosen_loss) / chain_best.max(1.0e-12);
            if chosen_loss + BILINEAR_STRICT_IMPROVE_EPS < chain_best || sweep == 0 {
                chain_best = chain_best.min(chosen_loss);
                chain_model = chosen_model;
                if sweep > 0 && rel_gain < BILINEAR_EARLY_STOP_REL {
                    break;
                }
            } else {
                break;
            }
        }
        Ok(())
    };

    if use_two_phase_pre_u {
        run_chain(true)?;
        if work_model.pre_conv_u_gain[0].abs() > 1.0e-4
            || work_model.pre_conv_u_gain[1].abs() > 1.0e-4
        {
            run_chain(false)?;
        }
    } else {
        run_chain(false)?;
    }

    Ok(best_model.map(|m| (best_loss, m)))
}

#[cfg(test)]
mod tests {
    use core::f64::consts::TAU;

    use super::*;
    use crate::perceptual::loss::{SharedUattLossEvaluator, UattLossConfig, UattLossWeights};
    use crate::runner::TrainRunner;
    use crate::solver::model::StereoTrainingPairs;
    use crate::solver::pass2_opt::eval::eval_model_pass2_audio;
    use crate::solver::pass2_opt::varpro_sync::refresh_tier_readouts_varpro;

    #[test]
    fn test_bilinear_preconv_escapes_parallel_trap_on_series_core_to_fir() {
        let sr = 48_000.0_f64;
        let n = 1_536_usize;
        let warmup = 64_usize;
        let in_l: Vec<f64> = (0..n)
            .map(|t| {
                let s = (t as f64) / sr;
                0.35 * (TAU * 190.0 * s).sin()
                    + 0.28 * (TAU * 740.0 * s + 0.4).cos()
                    + 0.22 * (TAU * 2_150.0 * s + 1.1).sin()
            })
            .collect();
        let in_r = in_l.clone();

        let mut oracle = SonaModelF64::new(sr);
        oracle.active_fir_taps = 32;
        oracle.core_quads[0].svf_g = [0.06, 0.14, 0.35, 0.85];
        oracle.core_quads[0].svf_k = [0.8, 0.9, 1.0, 0.85];
        oracle.core_quads[0].tone_dir = [0.0; 4];
        oracle.core_quads[0].tone_hp = [0.8, 0.5, 0.3, 0.2];
        oracle.core_quads[0].tone_bp = [0.6, 0.7, 0.5, 0.4];
        oracle.core_quads[0].adaa_drive = [3.0, 2.2, 1.6, 1.2];
        oracle.w_ro[0][0] = 0.85;
        oracle.w_ro[0][1] = 0.85;
        oracle.w_ro[1][0] = -0.35;
        oracle.w_ro[1][1] = -0.35;
        for k in 0..32 {
            let decay = (-0.16 * (k as f64)).exp();
            let tap = 0.35 * decay * (0.31 * (k as f64)).cos();
            oracle.fir_l[k] = tap;
            oracle.fir_r[k] = tap;
        }
        let tgt_buf =
            eval_model_pass2_audio(&TrainRunner::cpu(), &oracle, &in_l, &in_r, 4).unwrap();
        let pairs = StereoTrainingPairs {
            in_l: &in_l,
            in_r: &in_r,
            target_l: &tgt_buf.pred_l,
            target_r: &tgt_buf.pred_r,
        };
        let noise = vec![1.0e-6_f64; n];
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
        model.core_quads[0] = oracle.core_quads[0];
        model.pre_conv_u_gain = [1.0, 1.0];
        model.fir_l[0] = 0.6;
        model.fir_r[0] = 0.6;

        let updated = refresh_tier_readouts_varpro(&ctx, &mut model, 0, true).unwrap();
        assert!(updated);
        let post_buf = eval_model_pass2_audio(&runner, &model, &in_l, &in_r, 4).unwrap();
        let pl_db = loss_eval
            .eval_and_adjoint(&post_buf.pred_l, &post_buf.pred_r, &ctx.weights, None, None)
            .unwrap()
            .phase_lock_db();
        assert!(
            pl_db <= -40.0,
            "expected PhaseLock_dB <= -40 dB on series CoreQuad->FIR target, got {pl_db:.2} dB (pre_conv_u={:?})",
            model.pre_conv_u_gain
        );
        assert!(
            model.pre_conv_u_gain[0].abs() < 0.1 && model.pre_conv_u_gain[1].abs() < 0.1,
            "expected pre_conv_u_gain -> ~0.0, got {:?} (pl_db={pl_db:.2} dB, w_ro[0]={:?})",
            model.pre_conv_u_gain,
            &model.w_ro[0][..6]
        );
        let pre_w_sq: f64 = model.w_ro[..16]
            .iter()
            .flat_map(|row| row[..6].iter())
            .map(|v| v * v)
            .sum();
        assert!(
            pre_w_sq > 0.1,
            "expected CoreQuad pre_conv routing active, got {pre_w_sq}"
        );
        // Mono L == R exact parity check
        assert_eq!(model.pre_conv_u_gain[0], model.pre_conv_u_gain[1]);
        assert_eq!(model.direct_s2_u_gain[0], model.direct_s2_u_gain[1]);
        assert_eq!(model.fir_l[..32], model.fir_r[..32]);
        for row in &model.w_ro[..16] {
            for p in 0..6 {
                assert_eq!(row[2 * p], row[2 * p + 1], "L != R readout pair {p}");
            }
        }

        // Also escape the pre_conv_u_gain=1.0 trap when w_ro[..][0..6] already has active
        // non-zero AdamW weights (`start_pre_w_sq > 1e-6`, as occurs on every Phase 2B refresh).
        let mut active_wro_model = SonaModelF64::new(sr);
        active_wro_model.active_fir_taps = 32;
        active_wro_model.core_quads[0] = oracle.core_quads[0];
        active_wro_model.pre_conv_u_gain = [0.10, 0.10];
        active_wro_model.fir_l[0] = 0.6;
        active_wro_model.fir_r[0] = 0.6;
        active_wro_model.w_ro[0][0] = 0.05;
        active_wro_model.w_ro[0][1] = 0.05;
        let _ = basis_step::ensure_tier_override(&mut active_wro_model, 0);
        let _ = basis_step::ensure_tier_override(&mut active_wro_model, 1);
        assert!(refresh_tier_readouts_varpro(&ctx, &mut active_wro_model, 0, true).unwrap());
        let active_buf =
            eval_model_pass2_audio(&runner, &active_wro_model, &in_l, &in_r, 4).unwrap();
        let active_pl_db = loss_eval
            .eval_and_adjoint(
                &active_buf.pred_l,
                &active_buf.pred_r,
                &ctx.weights,
                None,
                None,
            )
            .unwrap()
            .phase_lock_db();
        assert!(
            active_pl_db <= -40.0 && active_wro_model.pre_conv_u_gain[0].abs() < 0.02,
            "expected bilinear pre_conv drain below 0.02 with active w_ro, got pl={active_pl_db:.2} dB pre_conv_u={:?}",
            active_wro_model.pre_conv_u_gain
        );
        let ovr0 = active_wro_model.tier_overrides[0].as_deref().unwrap();
        let ovr1 = active_wro_model.tier_overrides[1].as_deref().unwrap();
        assert_eq!(ovr0.pre_conv_u_gain, active_wro_model.pre_conv_u_gain);
        assert_eq!(ovr0.pre_conv_hp_gain, active_wro_model.pre_conv_hp_gain);
        for row in 0..16 {
            assert_eq!(ovr0.w_ro[row][0..6], active_wro_model.w_ro[row][0..6]);
        }
        // Existing sibling tier_overrides[1] stays isolated when ti == 0 refreshes Lite.
        assert_eq!(ovr1.pre_conv_u_gain, [0.10, 0.10]);
        assert_eq!(ovr1.w_ro[0][0..2], [0.05, 0.05]);

        // When ti > 0 (both sync_top_level = false and sync_top_level = true), tier_overrides[0] stays bit-for-bit untouched.
        for sync_top in [false, true] {
            let mut isolated_full = SonaModelF64::new(sr);
            isolated_full.active_fir_taps = 32;
            isolated_full.core_quads[0] = oracle.core_quads[0];
            isolated_full.pre_conv_u_gain = [1.0, 1.0];
            isolated_full.fir_l[0] = 0.6;
            isolated_full.fir_r[0] = 0.6;
            let ovr0_before = basis_step::ensure_tier_override(&mut isolated_full, 0).clone();
            let _ = basis_step::ensure_tier_override(&mut isolated_full, 1);
            let _ = refresh_tier_readouts_varpro(&ctx, &mut isolated_full, 1, sync_top).unwrap();
            if !sync_top {
                assert_eq!(isolated_full.pre_conv_u_gain, [1.0, 1.0]);
            }
            assert_eq!(
                isolated_full.tier_overrides[0]
                    .as_deref()
                    .unwrap()
                    .pre_conv_u_gain,
                ovr0_before.pre_conv_u_gain
            );
            assert_eq!(
                isolated_full.tier_overrides[0].as_deref().unwrap().w_ro,
                ovr0_before.w_ro
            );
            assert!(
                isolated_full.tier_overrides[1]
                    .as_deref()
                    .unwrap()
                    .pre_conv_u_gain[0]
                    .abs()
                    < 0.1,
                "expected tier_overrides[1] pre_conv to update cleanly (sync_top={sync_top})"
            );
        }
    }

    #[test]
    fn test_bilinear_preconv_skips_pure_linear_and_zero_core_models() {
        let sr = 48_000.0_f64;
        let n = 1_024_usize;
        let warmup = 32_usize;
        let in_l: Vec<f64> = (0..n)
            .map(|t| {
                0.35 * (TAU * 310.0 * (t as f64) / sr).sin()
                    + 0.15 * (TAU * 1_420.0 * (t as f64) / sr).cos()
            })
            .collect();
        let in_r = in_l.clone();
        let tgt_l: Vec<f64> = (0..n)
            .map(|t| {
                let x0 = in_l[t];
                let x1 = if t >= 1 { in_l[t - 1] } else { 0.0 };
                let x2 = if t >= 2 { in_l[t - 2] } else { 0.0 };
                0.55 * x0 - 0.25 * x1 + 0.12 * x2
            })
            .collect();
        let tgt_r = tgt_l.clone();
        let pairs = StereoTrainingPairs {
            in_l: &in_l,
            in_r: &in_r,
            target_l: &tgt_l,
            target_r: &tgt_r,
        };
        let noise = vec![1.0e-6_f64; n];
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

        // Inactive CoreQuad with zero core feature cols: w_ro stays identically 0.0.
        let mut lin_model = SonaModelF64::new(sr);
        lin_model.active_fir_taps = 32;
        lin_model.pre_conv_u_gain = [1.0, 1.0];
        for q in lin_model.core_quads.iter_mut() {
            q.tone_dir = [0.0; 4];
        }
        let updated = refresh_tier_readouts_varpro(&ctx, &mut lin_model, 0, true).unwrap();
        assert!(updated);
        let w_ro_sq: f64 = lin_model
            .w_ro
            .iter()
            .flat_map(|r| r.iter())
            .map(|v| v * v)
            .sum();
        assert_eq!(
            w_ro_sq, 0.0,
            "pure linear model must leave w_ro identically 0.0"
        );

        // Zero-drive default CoreQuads: bilinear pre_conv solver skips cleanly without changing pre_conv.
        let mut default_lin = SonaModelF64::new(sr);
        default_lin.active_fir_taps = 32;
        default_lin.pre_conv_u_gain = [1.0, 1.0];
        let _ = refresh_tier_readouts_varpro(&ctx, &mut default_lin, 0, true).unwrap();
        assert_eq!(default_lin.pre_conv_u_gain, [1.0, 1.0]);
    }

    #[test]
    fn test_bilinear_preconv_re_solves_drained_pre_u_with_active_w_ro_without_reinjecting_u() {
        let sr = 48_000.0_f64;
        let n = 4_096_usize;
        let warmup = 64_usize;
        let in_l: Vec<f64> = (0..n)
            .map(|t| {
                let s = (t as f64) / sr;
                0.35 * (core::f64::consts::TAU * 220.0 * s).sin()
                    + 0.25 * (core::f64::consts::TAU * 1_100.0 * s).cos()
            })
            .collect();
        let in_r = in_l.clone();

        // Series target: CoreQuad[0] odd saturation -> 16-tap decaying FIR.
        let mut tgt_model = SonaModelF64::new(sr);
        tgt_model.active_fir_taps = 32;
        tgt_model.pre_conv_u_gain = [0.0, 0.0];
        tgt_model.core_quads[0].adaa_drive = [1.8; 4];
        tgt_model.core_quads[0].tone_dir = [1.0, 0.0, 0.0, 0.0];
        tgt_model.w_ro[0][0] = 0.8;
        tgt_model.w_ro[0][1] = 0.8;
        for tap in 0..16_usize {
            let h = 0.35 * (-(tap as f64) * 0.25).exp();
            tgt_model.fir_l[tap] = h;
            tgt_model.fir_r[tap] = h;
        }
        let runner = TrainRunner::cpu();
        let (tgt_l, tgt_r) = crate::solver::pass2_opt::eval::eval_model_pass2_audio_pred_only(
            &runner, &tgt_model, &in_l, &in_r, 4,
        )
        .unwrap();

        let pairs = StereoTrainingPairs {
            in_l: &in_l,
            in_r: &in_r,
            target_l: &tgt_l,
            target_r: &tgt_r,
        };
        let noise = vec![1.0e-6_f64; n];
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
        let ctx = VarProSyncCtx {
            runner: &runner,
            pairs,
            loss_eval: &loss_eval,
            weights: UattLossWeights::homotopy_at(1.0),
            warmup,
        };

        // Start from drained pre_conv_u_gain (< 0.02) and stale non-zero w_ro[0][0..2],
        // verifying that bilinear_preconv runs chain(false) without re-injecting pre_conv_u_gain.
        let mut mdl = tgt_model.clone();
        mdl.pre_conv_u_gain = [0.005, 0.005];
        mdl.w_ro[0][0] = 0.25;
        mdl.w_ro[0][1] = 0.25;
        mdl.fir_l = [0.0; 128];
        mdl.fir_r = [0.0; 128];
        mdl.fir_l[0] = 0.4;
        mdl.fir_r[0] = 0.4;

        let updated = refresh_tier_readouts_varpro(&ctx, &mut mdl, 0, true).unwrap();
        assert!(updated);
        assert_eq!(mdl.pre_conv_u_gain, [0.0, 0.0]);
        assert_eq!(mdl.pre_conv_hp_gain, [0.0, 0.0]);

        let (out_l, _out_r) = crate::solver::pass2_opt::eval::eval_model_pass2_audio_pred_only(
            &runner, &mdl, &in_l, &in_r, 4,
        )
        .unwrap();
        let err_sq: f64 = out_l[warmup..]
            .iter()
            .zip(&tgt_l[warmup..])
            .map(|(a, b)| (a - b) * (a - b))
            .sum();
        let ref_sq: f64 = tgt_l[warmup..].iter().map(|a| a * a).sum();
        let err_db = 10.0 * (err_sq / ref_sq.max(1.0e-18)).max(1.0e-18).log10();
        assert!(
            err_db < -35.0,
            "expected continuous bilinear refinement with drained pre_conv_u to clear <-35 dB, got {err_db:.2} dB"
        );
    }
}
