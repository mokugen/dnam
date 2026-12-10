//! Windowed chunking, single/joint-tier evaluation, VarPro refresh wrappers, progress reporting,
//! and progressive step scheduling helpers for [`super::hybrid`].

use core::ops::RangeInclusive;

mod acceptance;
mod explore;
pub(in crate::solver::pass2_opt) mod schedule;

pub(in crate::solver::pass2_opt) use acceptance::{
    UattCapsuleMetrics, eval_full_capsule_metrics, eval_tier_prefix_metrics,
    is_pass2_metrics_acceptable, tier_for_index,
};
pub(super) use explore::{
    explore_candidate_short, sync_single_tier_override_readouts_from_model,
    sync_tier_override_from_top_level, sync_tier_overrides_readouts_from_model,
    sync_tier_overrides_shared_preconv_from_model,
};
pub(super) use schedule::build_dry_stratified_windows;
pub(super) use schedule::run_phase2d_guarded_qat;
pub(in crate::solver::pass2_opt) use schedule::{
    STREAMING_CHUNK_FRAMES, compute_two_scale_schedule,
};

use dnam_vm::Tier;

use crate::error::TrainError;
use crate::perceptual::loss::{
    SharedUattLossEvaluator, UattDomainRawLoss, UattLossConfig, UattLossWeights,
};
use crate::perceptual::uatt::RepeatabilityBaseline;
use crate::runner::TrainRunner;

use super::super::super::model::{NUM_FIR_TAPS_ULTRA, SonaModelF64, StereoTrainingPairs};
use super::super::super::progress::{
    AtomicDnprProgress, ProgressMetrics, TrainingPhase, TrainingStatus,
};
use super::super::Pass2OptConfig;
use super::super::eval::macro_stream::{
    eval_macro_capsule_backward_streaming, eval_macro_capsule_forward_streaming,
};
use super::super::eval::{
    Pass2AdjInput, assemble_pass2_gradients, eval_model_pass2_audio_with_checkpoints,
};
use super::super::matryoshka::hinge::compute_single_tier_monotone_hinge_and_weights;
use super::super::prescreen::pick_representative_window_start;
use super::super::theta::{TIER_FIR_TAPS, TIER_KAUTZ, TIER_QUADS, ThetaLayout};
use super::super::varpro_sync::{
    VarProSyncCtx, materialize_tier_view, refresh_tier_readouts_varpro_with_options,
};

#[derive(Clone, Copy)]
pub(in crate::solver::pass2_opt) struct HybridCtx<'a> {
    pub runner: &'a TrainRunner,
    pub pairs: StereoTrainingPairs<'a>,
    pub noise_pair: Option<(&'a [f64], &'a [f64])>,
    pub repeatability: Option<&'a RepeatabilityBaseline>,
    pub contrastive: Option<crate::solver::pass2_opt::ContrastiveStemsSpec<'a>>,
    pub full_loss: &'a SharedUattLossEvaluator,
    pub config: Pass2OptConfig,
    pub warmup: usize,
    pub max_tau: f64,
    pub kautz_r_max: f64,
    pub max_tier: usize,
    pub fast_mode: bool,
    pub progress: Option<&'a AtomicDnprProgress>,
}

impl HybridCtx<'_> {
    #[inline]
    #[must_use]
    pub(super) fn has_contrastive(&self) -> bool {
        self.contrastive.is_some_and(|c| !c.stems.is_empty())
    }
}

pub(super) struct WindowEval {
    pub start: usize,
    pub end: usize,
    pub warmup: usize,
    pub loss_eval: Option<SharedUattLossEvaluator>,
}

impl WindowEval {
    pub(super) fn pairs<'a>(&self, full: StereoTrainingPairs<'a>) -> StereoTrainingPairs<'a> {
        StereoTrainingPairs {
            in_l: &full.in_l[self.start..self.end],
            in_r: &full.in_r[self.start..self.end],
            target_l: &full.target_l[self.start..self.end],
            target_r: &full.target_r[self.start..self.end],
        }
    }

    pub(super) fn loss<'a>(
        &'a self,
        full_loss: &'a SharedUattLossEvaluator,
    ) -> &'a SharedUattLossEvaluator {
        self.loss_eval.as_ref().unwrap_or(full_loss)
    }

    #[inline]
    pub(super) fn len(&self) -> usize {
        self.end - self.start
    }
}

fn build_window_at(ctx: &HybridCtx<'_>, start: usize, wl: usize) -> Result<WindowEval, TrainError> {
    build_window_at_with_cutoff(ctx, start, wl, None)
}

pub(super) fn build_window_at_with_cutoff(
    ctx: &HybridCtx<'_>,
    start: usize,
    wl: usize,
    mask_slow_modulation_below_hz: Option<f64>,
) -> Result<WindowEval, TrainError> {
    let n = ctx.pairs.aligned_len();
    if wl >= n && mask_slow_modulation_below_hz.is_none() {
        return Ok(WindowEval {
            start: 0,
            end: n,
            warmup: ctx.warmup,
            loss_eval: None,
        });
    }
    let start = if wl >= n { 0 } else { start };
    let end = (start + wl).min(n);
    let actual_wl = end - start;
    let w_warmup = ctx.warmup.min(actual_wl / 4);
    let noise_win = ctx
        .noise_pair
        .map(|(l, r)| (&l[start..end], &r[start..end]));
    let win_pairs = StereoTrainingPairs {
        in_l: &ctx.pairs.in_l[start..end],
        in_r: &ctx.pairs.in_r[start..end],
        target_l: &ctx.pairs.target_l[start..end],
        target_r: &ctx.pairs.target_r[start..end],
    };
    let eval = SharedUattLossEvaluator::from_stereo_pairs_and_repeatability(
        win_pairs,
        noise_win,
        ctx.repeatability,
        UattLossConfig {
            sample_rate_hz: ctx.config.sample_rate_hz,
            warmup: w_warmup,
            single_input: ctx.config.single_input,
            is_stereo: ctx.config.is_stereo,
            mask_slow_modulation_below_hz,
            ..UattLossConfig::default()
        },
    )?;
    Ok(WindowEval {
        start,
        end,
        warmup: w_warmup,
        loss_eval: Some(eval),
    })
}

pub(super) fn build_windows(
    ctx: &HybridCtx<'_>,
    win_len: usize,
    max_windows: usize,
) -> Result<Vec<WindowEval>, TrainError> {
    let n = ctx.pairs.aligned_len();
    let wl = win_len.clamp(64.min(n), n);
    if wl >= n {
        return Ok(vec![build_window_at(ctx, 0, wl)?]);
    }
    let count = max_windows.max(1);
    if count == 1 {
        let start =
            pick_representative_window_start(&ctx.pairs.in_l[..n], &ctx.pairs.in_r[..n], wl);
        return Ok(vec![build_window_at(ctx, start, wl)?]);
    }
    let q_base = n / count;
    let mut windows = Vec::with_capacity(count);
    for w_i in 0..count {
        let qs = w_i * q_base;
        let qe = if w_i + 1 == count {
            n
        } else {
            (w_i + 1) * q_base
        };
        let q_len = qe - qs;
        let start = if q_len > wl {
            qs + pick_representative_window_start(
                &ctx.pairs.in_l[qs..qe],
                &ctx.pairs.in_r[qs..qe],
                wl,
            )
        } else {
            qs.min(n - wl)
        };
        windows.push(build_window_at(ctx, start, wl)?);
    }
    Ok(windows)
}

#[must_use]
pub(super) fn is_pure_linear_pass1_model(model: &SonaModelF64) -> bool {
    let has_modal = model.active_fir_taps > 0 || model.active_kautz_pairs > 0;
    let core_inert = model.core_quads.iter().all(|q| {
        q.adaa_drive.iter().all(|&d| d.abs() <= 1.0e-12)
            && q.wavefolder_mix.iter().all(|&v| v.abs() <= 1.0e-12)
            && q.svf_k_nl.iter().all(|&v| v.abs() <= 1.0e-12)
    });
    let w_ro_zero = model
        .w_ro
        .iter()
        .all(|row| row.iter().all(|&v| v.abs() <= 1.0e-12));
    let op_n_pre_inert = model.op_n_pre_gamma_bc.abs() <= 1.0e-12
        && model.op_n_pre_zoh_hold_depth.abs() <= 1.0e-12
        && model.op_n_pre_beta_q.abs() <= 1.0e-12;
    has_modal && core_inert && w_ro_zero && op_n_pre_inert
}

#[must_use]
pub(super) fn phase2_layout_for_tier(
    model: &SonaModelF64,
    tier_idx: usize,
    linear_only: bool,
    include_extras: bool,
    include_direct_readouts: bool,
    max_tau: f64,
    kautz_r_max: f64,
) -> ThetaLayout {
    if linear_only {
        ThetaLayout::for_tier_from_model_linear_modal(
            model,
            tier_idx,
            include_extras,
            include_direct_readouts,
            max_tau,
            kautz_r_max,
        )
    } else {
        ThetaLayout::for_tier_from_model_pass2(
            model,
            tier_idx,
            include_extras,
            include_direct_readouts,
            max_tau,
            kautz_r_max,
        )
    }
}

pub(super) fn build_representative_window(
    ctx: &HybridCtx<'_>,
    win_len: usize,
) -> Result<WindowEval, TrainError> {
    let n = ctx.pairs.aligned_len();
    let wl = win_len.clamp(64.min(n), n);
    let start = pick_representative_window_start(&ctx.pairs.in_l[..n], &ctx.pairs.in_r[..n], wl);
    build_window_at(ctx, start, wl)
}

fn refresh_tier_range_varpro(
    ctx: &HybridCtx<'_>,
    win_opt: Option<&WindowEval>,
    tier_weights: [UattLossWeights; 4],
    model: &mut SonaModelF64,
    tier_range: RangeInclusive<usize>,
    sync_max_tier: bool,
) -> Result<(), TrainError> {
    let (pairs, loss_eval, warmup) = match win_opt {
        Some(win) => (win.pairs(ctx.pairs), win.loss(ctx.full_loss), win.warmup),
        None => (ctx.pairs, ctx.full_loss, ctx.warmup),
    };
    // Allow regularized residual FIR fitting after `#7` FiLM has separated CoreQuad carrier lanes,
    // except when `#7` FiLM has parallel `pre_conv == 0` where static FIR only steals knob EQ.
    let pre_conv_w_sq: f64 = model
        .w_ro
        .iter()
        .flat_map(|row| row[..6].iter())
        .map(|&w| w * w)
        .sum();
    let keep_contrastive_fir_expelled = ctx.has_contrastive()
        && model.pre_conv_u_gain[0].abs() < 0.05
        && model.pre_conv_u_gain[1].abs() < 0.05
        && model.pre_conv_hp_gain[0].abs() < 0.05
        && model.pre_conv_hp_gain[1].abs() < 0.05
        && pre_conv_w_sq < 0.05;
    let allow_residual_fir = !keep_contrastive_fir_expelled;
    let saved_active_fir = model.active_fir_taps;
    if keep_contrastive_fir_expelled {
        model.active_fir_taps = 0;
        model.fir_l.fill(0.0);
        model.fir_r.fill(0.0);
        for ovr in model.tier_overrides.iter_mut().flatten() {
            ovr.fir_l.fill(0.0);
            ovr.fir_r.fill(0.0);
        }
    }
    let end_ti = *tier_range.end();
    for ti in tier_range {
        let vctx = VarProSyncCtx {
            runner: ctx.runner,
            pairs,
            loss_eval,
            weights: tier_weights[ti.min(3)],
            warmup,
        };
        let sync_top = sync_max_tier && ti == end_ti;
        super::super::varpro_sync::basis::project_model_direct_s2_within_6db(model, Some(ti));
        let _ = refresh_tier_readouts_varpro_with_options(
            &vctx,
            model,
            ti,
            sync_top,
            allow_residual_fir,
        )?;
        super::super::varpro_sync::basis::project_model_direct_s2_within_6db(model, Some(ti));
    }
    if keep_contrastive_fir_expelled {
        model.active_fir_taps = saved_active_fir;
        model.fir_l.fill(0.0);
        model.fir_r.fill(0.0);
        for ovr in model.tier_overrides.iter_mut().flatten() {
            ovr.fir_l.fill(0.0);
            ovr.fir_r.fill(0.0);
        }
    }
    super::super::varpro_sync::basis::project_model_direct_s2_within_6db(model, None);
    Ok(())
}

pub(super) fn refresh_active_tiers_varpro(
    ctx: &HybridCtx<'_>,
    win_opt: Option<&WindowEval>,
    weights: UattLossWeights,
    model: &mut SonaModelF64,
    highest_ti: usize,
    use_joint: bool,
) -> Result<(), TrainError> {
    refresh_active_tiers_varpro_per_tier(ctx, win_opt, [weights; 4], model, highest_ti, use_joint)
}

pub(super) fn refresh_active_tiers_varpro_per_tier(
    ctx: &HybridCtx<'_>,
    win_opt: Option<&WindowEval>,
    tier_weights: [UattLossWeights; 4],
    model: &mut SonaModelF64,
    highest_ti: usize,
    use_joint: bool,
) -> Result<(), TrainError> {
    let start_ti = if use_joint { 0 } else { highest_ti };
    refresh_tier_range_varpro(
        ctx,
        win_opt,
        tier_weights,
        model,
        start_ti..=highest_ti,
        true,
    )
}

pub(super) fn refresh_lower_tiers_varpro_full(
    ctx: &HybridCtx<'_>,
    weights: UattLossWeights,
    model: &mut SonaModelF64,
) -> Result<(), TrainError> {
    if ctx.max_tier == 0 {
        return Ok(());
    }
    refresh_tier_range_varpro(
        ctx,
        None,
        [weights; 4],
        model,
        0..=(ctx.max_tier - 1),
        false,
    )
}

pub(super) fn sync_top_level_from_tier_override(model: &mut SonaModelF64, tier_idx: usize) {
    let ti = tier_idx.min(3);
    let Some(ref ovr) = model.tier_overrides[ti] else {
        return;
    };
    let n_rows = TIER_QUADS[ti] * 4;
    model.pre_conv_u_gain = ovr.pre_conv_u_gain;
    model.pre_conv_hp_gain = ovr.pre_conv_hp_gain;
    model.direct_s2_u_gain = ovr.direct_s2_u_gain;
    model.direct_s2_hp_gain = ovr.direct_s2_hp_gain;
    for row in 0..n_rows {
        model.w_ro[row][0..6].copy_from_slice(&ovr.w_ro[row][0..6]);
        model.w_ro[row][6..12].copy_from_slice(&ovr.w_ro[row][6..12]);
    }
    let f_cap = model
        .active_fir_taps
        .min(TIER_FIR_TAPS[ti])
        .min(NUM_FIR_TAPS_ULTRA);
    model.fir_l[..f_cap].copy_from_slice(&ovr.fir_l[..f_cap]);
    model.fir_r[..f_cap].copy_from_slice(&ovr.fir_r[..f_cap]);
    let k_cap = model
        .active_kautz_pairs
        .min(TIER_KAUTZ[ti])
        .min(model.kautz.len());
    for k in 0..k_cap {
        if model.kautz[k].r_low > 0.0 && model.kautz[k].b_gamma > 0.0 {
            model.kautz[k].b_gamma = ovr.kautz_b_gamma[k];
            model.kautz[k].c_re_l = ovr.kautz_c_re_l[k];
            model.kautz[k].c_im_l = ovr.kautz_c_im_l[k];
            model.kautz[k].c_re_r = ovr.kautz_c_re_r[k];
            model.kautz[k].c_im_r = ovr.kautz_c_im_r[k];
        }
    }
}

pub(super) fn eval_single_tier_raw_only(
    ctx: &HybridCtx<'_>,
    win: &WindowEval,
    model: &SonaModelF64,
    tier_idx: usize,
) -> Result<UattDomainRawLoss, TrainError> {
    let pairs = win.pairs(ctx.pairs);
    let loss_eval = win.loss(ctx.full_loss);
    let n = pairs.aligned_len();
    let ti = tier_idx.min(3);
    let q_t = TIER_QUADS[ti];
    let view = materialize_tier_view(model, ti);
    let active_mask = loss_eval.active_domain_mask();
    let need_bands = active_mask[1..].iter().any(|&a| a);
    let snap = if n > STREAMING_CHUNK_FRAMES {
        let sf = eval_macro_capsule_forward_streaming(
            ctx.runner,
            &view,
            &pairs.in_l[..n],
            &pairs.in_r[..n],
            q_t,
        )?;
        loss_eval.eval_forward_snapshot(&sf.pred_l, &sf.pred_r, need_bands)?
    } else {
        let mb = eval_model_pass2_audio_with_checkpoints(
            ctx.runner,
            &view,
            &pairs.in_l[..n],
            &pairs.in_r[..n],
            q_t,
            false,
        )?;
        loss_eval.eval_forward_snapshot(&mb.pred_l, &mb.pred_r, need_bands)?
    };
    Ok(snap.raw)
}

pub(super) fn eval_single_tier_with_grad(
    ctx: &HybridCtx<'_>,
    win: &WindowEval,
    model: &SonaModelF64,
    weights: UattLossWeights,
    grad_layout: Option<&ThetaLayout>,
    tier_idx: usize,
) -> Result<(f64, Vec<f64>), TrainError> {
    eval_single_tier_with_hinge_and_grad(ctx, win, model, weights, grad_layout, tier_idx, None)
}

pub(super) fn eval_single_tier_with_hinge_and_grad(
    ctx: &HybridCtx<'_>,
    win: &WindowEval,
    model: &SonaModelF64,
    weights: UattLossWeights,
    grad_layout: Option<&ThetaLayout>,
    tier_idx: usize,
    prev_tier_raw: Option<&UattDomainRawLoss>,
) -> Result<(f64, Vec<f64>), TrainError> {
    let pairs = win.pairs(ctx.pairs);
    let loss_eval = win.loss(ctx.full_loss);
    let need_grad = grad_layout.is_some();
    let n = pairs.aligned_len();
    let ti = tier_idx.min(3);
    let q_t = TIER_QUADS[ti];
    let view = materialize_tier_view(model, ti);
    let use_streaming = n > STREAMING_CHUNK_FRAMES;
    let stream_fwd = if use_streaming {
        Some(eval_macro_capsule_forward_streaming(
            ctx.runner,
            &view,
            &pairs.in_l[..n],
            &pairs.in_r[..n],
            q_t,
        )?)
    } else {
        None
    };
    let mono_buf = if use_streaming {
        None
    } else {
        Some(eval_model_pass2_audio_with_checkpoints(
            ctx.runner,
            &view,
            &pairs.in_l[..n],
            &pairs.in_r[..n],
            q_t,
            need_grad,
        )?)
    };
    let (pred_l, pred_r): (&[f64], &[f64]) = match (&stream_fwd, &mono_buf) {
        (Some(sf), _) => (&sf.pred_l, &sf.pred_r),
        (_, Some(mb)) => (&mb.pred_l, &mb.pred_r),
        _ => unreachable!(),
    };
    let mut gl = if need_grad {
        vec![0.0_f64; n]
    } else {
        Vec::new()
    };
    let mut gr = if need_grad {
        vec![0.0_f64; n]
    } else {
        Vec::new()
    };
    let total_loss = if let Some(prev_raw) = prev_tier_raw {
        let active_mask = loss_eval.active_domain_mask();
        let need_bands = weights.needs_bands() || active_mask[1..].iter().any(|&a| a);
        let snap = loss_eval.eval_forward_snapshot(pred_l, pred_r, need_bands)?;
        let (hinge_loss, eff_weights) = compute_single_tier_monotone_hinge_and_weights(
            &snap.raw,
            prev_raw,
            &weights,
            active_mask,
        );
        let base_bd = loss_eval.eval_adjoint_from_snapshot(&snap, &weights, None, None)?;
        if need_grad {
            let _ = loss_eval.eval_adjoint_from_snapshot(
                &snap,
                &eff_weights,
                Some(&mut gl),
                Some(&mut gr),
            )?;
        }
        base_bd.total + hinge_loss
    } else if need_grad {
        loss_eval
            .eval_and_adjoint(pred_l, pred_r, &weights, Some(&mut gl), Some(&mut gr))?
            .total
    } else {
        loss_eval
            .eval_and_adjoint(pred_l, pred_r, &weights, None, None)?
            .total
    };
    let mut gx = Vec::new();
    if let Some(layout) = grad_layout {
        let grads = if let Some(ref sf) = stream_fwd {
            eval_macro_capsule_backward_streaming(
                ctx.runner,
                &view,
                &pairs.in_l[..n],
                &pairs.in_r[..n],
                sf,
                &gl,
                &gr,
                layout.q_opt,
                layout.k_opt,
            )?
        } else {
            let buf = mono_buf.as_ref().expect("mono buf");
            assemble_pass2_gradients(
                ctx.runner,
                &Pass2AdjInput {
                    model: &view,
                    in_l: &pairs.in_l[..n],
                    in_r: &pairs.in_r[..n],
                    buf,
                    gl: &gl,
                    gr: &gr,
                    q_opt: layout.q_opt,
                    k_opt: layout.k_opt,
                },
            )?
        };
        gx.resize(layout.dim(), 0.0);
        layout.write_grad(&view, &grads, &mut gx);
    }
    Ok((total_loss, gx))
}

pub(super) fn publish_progress(
    progress: Option<&AtomicDnprProgress>,
    permille: u16,
    step: usize,
    total_steps: usize,
    best_loss: f64,
    active_tier: Tier,
) {
    if let Some(p) = progress {
        p.publish_metrics(&ProgressMetrics {
            status: TrainingStatus::Running,
            phase: TrainingPhase::Pass2Backbone,
            active_tier: Some(active_tier),
            progress_permille: permille.min(1000),
            step: step as u32,
            total_steps: total_steps as u32,
            stage_step: step as u32,
            stage_total_steps: total_steps as u32,
            best_loss,
            ..ProgressMetrics::default()
        });
    }
}

pub(super) fn allocate_stage_steps(stages: &[usize], total_steps: usize) -> Vec<(usize, usize)> {
    let raw_weights: Vec<usize> = stages
        .iter()
        .map(|&ti| match ti {
            0 => 3,
            1 | 2 => 2,
            _ => 2,
        })
        .collect();
    let w_sum: usize = raw_weights.iter().sum::<usize>().max(1);
    let mut assigned = vec![1_usize; stages.len()];
    let rem = total_steps.saturating_sub(stages.len());
    let mut used = stages.len();
    for (i, &rw) in raw_weights.iter().enumerate() {
        if i + 1 == stages.len() {
            assigned[i] += total_steps.saturating_sub(used);
        } else {
            let extra = (rem * rw) / w_sum;
            assigned[i] += extra;
            used += extra;
        }
    }
    stages.iter().copied().zip(assigned).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::losses::canonical_ltas_33_centers_hz;
    use crate::solver::progress::TrainingStatus;

    #[test]
    fn test_windows_stage_plan_metrics_and_progress() {
        let plan = allocate_stage_steps(&[0, 1, 2, 3], 24);
        assert_eq!(plan.len(), 4);
        assert_eq!(plan.iter().map(|&(_, s)| s).sum::<usize>(), 24);
        assert!(plan.iter().all(|&(_, s)| s >= 1));

        let single = allocate_stage_steps(&[3], 5);
        assert_eq!(single, vec![(3, 5)]);

        let prog = AtomicDnprProgress::new();
        publish_progress(Some(&prog), 420, 7, 20, 0.0125, Tier::Pro);
        let snap = prog.snapshot();
        assert_eq!(snap.status(), TrainingStatus::Running);
        assert_eq!(snap.phase(), TrainingPhase::Pass2Backbone);
        assert_eq!(snap.progress_permille(), 420);

        let runner = TrainRunner::cpu();
        let n = 1_024_usize;
        let centers = canonical_ltas_33_centers_hz();
        let make_sig = |phase: f64| -> Vec<f64> {
            (0..n)
                .map(|t| {
                    let sec = (t as f64) / 48_000.0;
                    centers
                        .iter()
                        .enumerate()
                        .map(|(b, &fc)| {
                            0.02 * (core::f64::consts::TAU * fc * sec + phase + 0.31 * (b as f64))
                                .sin()
                        })
                        .sum()
                })
                .collect()
        };
        let in_l = make_sig(0.0);
        let in_r = make_sig(0.5);
        let tgt_l: Vec<f64> = in_l.iter().map(|&v| 0.7 * v + 0.1 * v * v * v).collect();
        let tgt_r: Vec<f64> = in_r.iter().map(|&v| 0.65 * v - 0.1 * v * v * v).collect();
        let noise = vec![1.0e-4_f64; n];
        let cfg = Pass2OptConfig {
            sample_rate_hz: 48_000.0,
            warmup_frames: 32,
            active_quads: 6,
            ..Pass2OptConfig::default()
        };
        let pairs = StereoTrainingPairs {
            in_l: &in_l,
            in_r: &in_r,
            target_l: &tgt_l,
            target_r: &tgt_r,
        };
        let full_loss = SharedUattLossEvaluator::from_stereo_pairs_and_repeatability(
            pairs,
            Some((&noise, &noise)),
            None,
            UattLossConfig {
                sample_rate_hz: cfg.sample_rate_hz,
                warmup: cfg.warmup_frames,
                ..UattLossConfig::default()
            },
        )
        .unwrap();
        let ctx = HybridCtx {
            runner: &runner,
            pairs,
            noise_pair: Some((&noise, &noise)),
            repeatability: None,
            contrastive: None,
            full_loss: &full_loss,
            config: cfg,
            warmup: 32,
            max_tau: 512.0,
            kautz_r_max: 0.9992,
            max_tier: 1,
            fast_mode: true,
            progress: Some(&prog),
        };

        let full_w = build_windows(&ctx, 2_048, 3).unwrap();
        assert_eq!(full_w.len(), 1);
        assert_eq!(full_w[0].len(), n);
        assert!(full_w[0].loss_eval.is_none());

        let sub_w = build_windows(&ctx, 512, 3).unwrap();
        assert_eq!(sub_w.len(), 3);
        assert!(
            sub_w
                .iter()
                .all(|w| w.len() == 512 && w.loss_eval.is_some())
        );

        let mut model = SonaModelF64::new(48_000.0);
        model.core_quads[0].tone_dir = [0.6; 4];
        model.w_ro[0][6] = 0.25;
        model.w_ro[0][7] = -0.20;
        let w1 = UattLossWeights::homotopy_at(1.0);
        let ms = eval_full_capsule_metrics(&ctx, &model, false, [w1; 4]).unwrap();
        let mj = eval_full_capsule_metrics(&ctx, &model, true, [w1; 4]).unwrap();
        assert!(ms.accept_obj.is_finite() && ms.top_tier_loss.is_finite());
        assert!(mj.accept_obj.is_finite() && mj.top_tier_loss.is_finite());

        let (sw_l, gx) = eval_single_tier_with_grad(&ctx, &sub_w[0], &model, w1, None, 0).unwrap();
        assert!(sw_l.is_finite() && gx.is_empty());
        refresh_active_tiers_varpro(&ctx, Some(&sub_w[0]), w1, &mut model, 1, false).unwrap();
        let pm = eval_tier_prefix_metrics(&ctx, &model, 0, true, [w1; 4]).unwrap();
        assert!(pm.accept_obj.is_finite() && pm.top_tier_loss.is_finite());
        sync_tier_override_from_top_level(&mut model, 0);
        let mut sync_src = SonaModelF64::new(48_000.0);
        sync_src.active_fir_taps = 4;
        sync_src.active_kautz_pairs = 1;
        sync_src.kautz[0].r_low = 0.85;
        sync_src.kautz[0].b_gamma = 0.25;
        let mut ovr = crate::solver::model::TierReadoutPrefixF64 {
            pre_conv_u_gain: [0.42, -0.31],
            pre_conv_hp_gain: [0.18, -0.09],
            direct_s2_u_gain: [0.75, 0.65],
            ..Default::default()
        };
        ovr.w_ro[0][0..6].copy_from_slice(&[0.11, -0.22, 0.33, -0.44, 0.55, -0.66]);
        ovr.w_ro[0][6..12].copy_from_slice(&[0.12, -0.13, 0.14, -0.15, 0.16, -0.17]);
        ovr.fir_l[..4].copy_from_slice(&[0.5, -0.25, 0.125, -0.0625]);
        ovr.kautz_b_gamma[0] = 1.45;
        ovr.kautz_c_re_l[0] = 0.35;
        sync_src.tier_overrides[1] = Some(Box::new(ovr.clone()));
        sync_top_level_from_tier_override(&mut sync_src, 1);
        assert_eq!(sync_src.pre_conv_u_gain, ovr.pre_conv_u_gain);
        assert_eq!(sync_src.pre_conv_hp_gain, ovr.pre_conv_hp_gain);
        assert_eq!(sync_src.direct_s2_u_gain, ovr.direct_s2_u_gain);
        assert_eq!(sync_src.w_ro[0], ovr.w_ro[0]);
        assert_eq!(sync_src.kautz[0].b_gamma, 1.45);
        assert_eq!(sync_src.kautz[0].c_re_l, 0.35);
        let exp_l = explore_candidate_short(&ctx, &mut model, &sub_w[..1], 0, 2).unwrap();
        assert!(exp_l.is_finite());
    }
}
