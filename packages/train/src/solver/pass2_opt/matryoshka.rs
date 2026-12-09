//! Progressive `4 -> 6 -> 8 -> 10` core-quad expansion and Joint 4-Tier Matryoshka gradient
//! assembly with log-scaled tier losses and Arena-Scoped Deterministic `PCGrad`
//! (`ref[train.pipeline.backbone-trajectory-opt]`).

pub(super) mod hinge;
mod wire_snap;

use dnam_kernels::SONA_V4_INTERBLOCK_TILES;

use crate::error::TrainError;
use crate::linalg::adamw::apply_arena_scoped_pcgrad;
use crate::linalg::coords::ScaledCoordSpace;
use crate::perceptual::loss::{SharedUattLossEvaluator, UattDomainRawLoss, UattLossWeights};
use crate::runner::TrainRunner;

use super::super::model::{SonaModelF64, StereoTrainingPairs, snap_model_fp16};
use super::eval::core_adj::active_tiles_for_quads;
#[cfg(test)]
use super::eval::eval_model_pass2_audio;
use super::eval::macro_stream::{
    MacroCapsuleForward, eval_macro_capsule_backward_streaming,
    eval_macro_capsule_forward_streaming,
};
use super::eval::{
    Pass2AdjInput, assemble_pass2_gradients, eval_model_pass2_audio_with_checkpoints,
};
use super::hybrid::windows::STREAMING_CHUNK_FRAMES;
use super::theta::{TIER_FIR_TAPS, TIER_KAUTZ, TIER_QUADS, ThetaLayout};
use super::varpro_sync::materialize_tier_view;
use hinge::compute_monotone_hinge_and_folded_weights;
pub(super) use wire_snap::{
    snap_override_prefix_wire_fp16_bands, snap_tier_override_wire_fp16_bands,
    tier_prefix_override_active,
};

/// Canonical Matryoshka log-loss weights across `[Lite, Full, Pro, Ultra]`.
pub(super) const MATRYOSHKA_TIER_WEIGHTS: [f64; 4] = [0.15, 0.20, 0.25, 0.40];
/// Canonical additive floor inside `ln(L_t + 1e-8)` preventing log-zero singularities.
pub(super) const MATRYOSHKA_LOG_EPS: f64 = 1.0e-8;

const _: () = assert!(
    MATRYOSHKA_TIER_WEIGHTS[0] > 0.0
        && MATRYOSHKA_TIER_WEIGHTS[1] > 0.0
        && MATRYOSHKA_TIER_WEIGHTS[2] > 0.0
        && MATRYOSHKA_TIER_WEIGHTS[3] > 0.0
        && (MATRYOSHKA_TIER_WEIGHTS[0]
            + MATRYOSHKA_TIER_WEIGHTS[1]
            + MATRYOSHKA_TIER_WEIGHTS[2]
            + MATRYOSHKA_TIER_WEIGHTS[3])
            > 0.999_999
        && (MATRYOSHKA_TIER_WEIGHTS[0]
            + MATRYOSHKA_TIER_WEIGHTS[1]
            + MATRYOSHKA_TIER_WEIGHTS[2]
            + MATRYOSHKA_TIER_WEIGHTS[3])
            < 1.000_001
);
const _: () = assert!(MATRYOSHKA_LOG_EPS > 0.0 && MATRYOSHKA_LOG_EPS < 1.0e-6);

/// Normalizes [`MATRYOSHKA_TIER_WEIGHTS`] over active tiers `0..=max_tier` (`0.0` above).
#[must_use]
pub(super) fn normalized_tier_weights(max_tier: usize) -> [f64; 4] {
    let mt = max_tier.min(3);
    let mut w = [0.0_f64; 4];
    let sum: f64 = MATRYOSHKA_TIER_WEIGHTS[..=mt].iter().sum();
    let inv = if sum > 0.0 { 1.0 / sum } else { 1.0 };
    for t in 0..=mt {
        w[t] = MATRYOSHKA_TIER_WEIGHTS[t] * inv;
    }
    w
}

/// Progressively expands `model` from `prev_tier` to `next_tier` (`4 -> 6 -> 8 -> 10` quads):
/// - Zero-initializes every newly unlocked `InterBlockTile` targeting an existing lower-tier quad
///   (`SONA_INTERBLOCK_TILES[t].1 < TIER_QUADS[prev_tier]`, keeping lower-tier features invariant).
/// - Zeroes newly unlocked readout rows `w_ro[(prev_q * 4)..(next_q * 4)]` and seeds
///   `tier_overrides[next_tier]` from `tier_overrides[prev_tier]`.
pub(super) fn expand_model_to_tier(model: &mut SonaModelF64, prev_tier: usize, next_tier: usize) {
    let pt = prev_tier.min(3);
    let nt = next_tier.min(3);
    if nt <= pt {
        return;
    }
    let prev_q = TIER_QUADS[pt];
    let next_q = TIER_QUADS[nt];
    let prev_tiles = active_tiles_for_quads(prev_q);
    let next_tiles = active_tiles_for_quads(next_q);

    for (t_idx, tile) in model
        .tiles
        .iter_mut()
        .enumerate()
        .take(next_tiles)
        .skip(prev_tiles)
    {
        if SONA_V4_INTERBLOCK_TILES[t_idx].1 < prev_q {
            *tile = Default::default();
        }
    }

    for row in (prev_q * 4)..(next_q * 4) {
        model.w_ro[row] = [0.0; 12];
    }

    let has_extra_modal =
        model.active_fir_taps > TIER_FIR_TAPS[pt] || model.active_kautz_pairs > TIER_KAUTZ[pt];
    if let Some(ref prev_ovr) = model.tier_overrides[pt] {
        let mut next_ovr = prev_ovr.clone();
        for row in (prev_q * 4)..(next_q * 4) {
            next_ovr.w_ro[row] = [0.0; 12];
        }
        let prev_f = TIER_FIR_TAPS[pt].min(next_ovr.fir_l.len());
        let next_f = TIER_FIR_TAPS[nt].min(next_ovr.fir_l.len());
        if has_extra_modal && let Some(ref cur_next) = model.tier_overrides[nt] {
            next_ovr.fir_l[prev_f..next_f].copy_from_slice(&cur_next.fir_l[prev_f..next_f]);
            next_ovr.fir_r[prev_f..next_f].copy_from_slice(&cur_next.fir_r[prev_f..next_f]);
        } else {
            next_ovr.fir_l[prev_f..next_f].copy_from_slice(&model.fir_l[prev_f..next_f]);
            next_ovr.fir_r[prev_f..next_f].copy_from_slice(&model.fir_r[prev_f..next_f]);
        }
        let prev_k = TIER_KAUTZ[pt].min(next_ovr.kautz_c_re_l.len());
        let next_k = TIER_KAUTZ[nt].min(next_ovr.kautz_c_re_l.len());
        for k in prev_k..next_k {
            if has_extra_modal && let Some(ref cur_next) = model.tier_overrides[nt] {
                next_ovr.kautz_b_gamma[k] = cur_next.kautz_b_gamma[k];
                next_ovr.kautz_c_re_l[k] = cur_next.kautz_c_re_l[k];
                next_ovr.kautz_c_im_l[k] = cur_next.kautz_c_im_l[k];
                next_ovr.kautz_c_re_r[k] = cur_next.kautz_c_re_r[k];
                next_ovr.kautz_c_im_r[k] = cur_next.kautz_c_im_r[k];
            } else {
                next_ovr.kautz_b_gamma[k] = model.kautz[k].b_gamma;
                next_ovr.kautz_c_re_l[k] = model.kautz[k].c_re_l;
                next_ovr.kautz_c_im_l[k] = model.kautz[k].c_im_l;
                next_ovr.kautz_c_re_r[k] = model.kautz[k].c_re_r;
                next_ovr.kautz_c_im_r[k] = model.kautz[k].c_im_r;
            }
        }
        model.tier_overrides[nt] = Some(next_ovr);
    }
}

/// Shared evaluation parameters for [`eval_joint_matryoshka_and_grad`].
pub(super) struct MatryoshkaEvalCtx<'a> {
    pub runner: &'a TrainRunner,
    pub pairs: StereoTrainingPairs<'a>,
    pub loss_eval: &'a SharedUattLossEvaluator,
    pub tier_weights: [UattLossWeights; 4],
    pub layout: &'a ThetaLayout,
    pub space_jac: Option<(&'a ScaledCoordSpace<'a>, &'a [f64])>,
    pub max_tier: usize,
    pub use_pcgrad: bool,
}

/// Output of [`eval_joint_matryoshka_and_grad`] and [`eval_joint_matryoshka_with_hinge_and_grad`].
#[derive(Clone, Debug)]
pub(super) struct MatryoshkaEvalOutcome {
    pub joint_loss: f64,
    #[allow(dead_code)]
    pub hinge_loss: f64,
    pub monotone_violation_count: usize,
    pub tier_losses: [f64; 4],
    pub tier_phase_lock_db: [f64; 4],
    pub tier_raws: [UattDomainRawLoss; 4],
    pub grad_out: Vec<f64>,
}

struct SingleTierEvalOut {
    loss: f64,
    phase_lock_db: f64,
    raw: UattDomainRawLoss,
    grad: Vec<f64>,
}

fn eval_single_matryoshka_tier(
    ctx: &MatryoshkaEvalCtx<'_>,
    model: &SonaModelF64,
    ti: usize,
    need_grad: bool,
) -> Result<SingleTierEvalOut, TrainError> {
    let n = ctx.pairs.aligned_len();
    let dim = ctx.layout.dim();
    let view = materialize_tier_view(model, ti);
    let q_t = TIER_QUADS[ti];
    let k_t = view.active_kautz_pairs.min(TIER_KAUTZ[ti]);
    let use_streaming = n > STREAMING_CHUNK_FRAMES;
    let stream_fwd = if use_streaming {
        Some(eval_macro_capsule_forward_streaming(
            ctx.runner,
            &view,
            &ctx.pairs.in_l[..n],
            &ctx.pairs.in_r[..n],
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
            &ctx.pairs.in_l[..n],
            &ctx.pairs.in_r[..n],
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
    let tw = &ctx.tier_weights[ti];
    let bd = if need_grad {
        ctx.loss_eval
            .eval_and_adjoint(pred_l, pred_r, tw, Some(&mut gl), Some(&mut gr))?
    } else {
        ctx.loss_eval
            .eval_and_adjoint(pred_l, pred_r, tw, None, None)?
    };
    let lt = if bd.total.is_finite() {
        bd.total.max(0.0)
    } else {
        1.0e12
    };
    let mut grad = Vec::new();
    if need_grad {
        let log_scale = 1.0 / (lt + MATRYOSHKA_LOG_EPS);
        for v in &mut gl {
            *v *= log_scale;
        }
        for v in &mut gr {
            *v *= log_scale;
        }
        let grads = if let Some(ref sf) = stream_fwd {
            eval_macro_capsule_backward_streaming(
                ctx.runner,
                &view,
                &ctx.pairs.in_l[..n],
                &ctx.pairs.in_r[..n],
                sf,
                &gl,
                &gr,
                q_t,
                k_t,
            )?
        } else {
            let buf = mono_buf.as_ref().expect("mono buf");
            assemble_pass2_gradients(
                ctx.runner,
                &Pass2AdjInput {
                    model: &view,
                    in_l: &ctx.pairs.in_l[..n],
                    in_r: &ctx.pairs.in_r[..n],
                    buf,
                    gl: &gl,
                    gr: &gr,
                    q_opt: q_t,
                    k_opt: k_t,
                },
            )?
        };
        let mut gx = vec![0.0_f64; dim];
        ctx.layout.write_grad(&view, &grads, &mut gx);
        grad = if ctx.use_pcgrad
            && let Some((space, jac)) = ctx.space_jac
        {
            let mut gu = vec![0.0_f64; dim];
            space.pullback_grad(&gx, jac, &mut gu);
            gu
        } else {
            gx
        };
    }
    Ok(SingleTierEvalOut {
        loss: lt,
        phase_lock_db: bd.phase_lock_db(),
        raw: bd.raw,
        grad,
    })
}

/// Evaluates nested Matryoshka objective $\sum_{t \le T_{\max}} w_t \ln(L_t + 10^{-8})$ over active
/// tiers `0..=max_tier` and optionally assembles exact (`use_pcgrad = false`) or Arena-Scoped
/// `PCGrad` (`use_pcgrad = true`) parameter gradients.
pub(super) fn eval_joint_matryoshka_and_grad(
    ctx: &MatryoshkaEvalCtx<'_>,
    model: &SonaModelF64,
    need_grad: bool,
) -> Result<MatryoshkaEvalOutcome, TrainError> {
    let mt = ctx.max_tier.min(3);
    let tier_weights = normalized_tier_weights(mt);
    let dim = ctx.layout.dim();

    let mut tier_results: [Option<Result<SingleTierEvalOut, TrainError>>; 4] = Default::default();
    let active_tiers: [usize; 4] = [0, 1, 2, 3];
    let n_active = active_tiers[..=mt]
        .iter()
        .filter(|&&ti| tier_weights[ti] > 0.0)
        .count();
    let run_sequential = |results: &mut [Option<Result<SingleTierEvalOut, TrainError>>; 4]| {
        for ti in (0..=mt).rev() {
            if tier_weights[ti] <= 0.0 {
                continue;
            }
            results[ti] = Some(eval_single_matryoshka_tier(ctx, model, ti, need_grad));
        }
    };
    #[cfg(not(target_arch = "wasm32"))]
    {
        let parallel_tiers = n_active > 1
            && matches!(
                ctx.runner.active_backend(),
                crate::runner::ActiveComputeBackend::CpuSimd { .. }
            );
        if parallel_tiers {
            std::thread::scope(|s| {
                let mut handles = [None, None, None, None];
                let mut heaviest_ti: Option<usize> = None;
                for ti in (0..=mt).rev() {
                    if tier_weights[ti] <= 0.0 {
                        continue;
                    }
                    if heaviest_ti.is_none() {
                        heaviest_ti = Some(ti);
                        continue;
                    }
                    handles[ti] = Some(s.spawn(move || {
                        let _guard = crate::cpu::core_and_adjoint::enter_parallel_tier();
                        eval_single_matryoshka_tier(ctx, model, ti, need_grad)
                    }));
                }
                if let Some(ti) = heaviest_ti {
                    tier_results[ti] = Some(eval_single_matryoshka_tier(ctx, model, ti, need_grad));
                }
                for (ti, h_opt) in handles.into_iter().enumerate() {
                    if let Some(h) = h_opt {
                        tier_results[ti] =
                            Some(h.join().map_err(|_| TrainError::NonFiniteInput {
                                context: "eval_joint_matryoshka_and_grad(worker panicked)",
                            })?);
                    }
                }
                Ok::<(), TrainError>(())
            })?;
        } else {
            run_sequential(&mut tier_results);
        }
    }
    #[cfg(target_arch = "wasm32")]
    {
        let _ = n_active;
        run_sequential(&mut tier_results);
    }

    let mut joint_loss = 0.0_f64;
    let mut tier_losses = [0.0_f64; 4];
    let mut tier_phase_lock_db = [0.0_f64; 4];
    let mut tier_raws = [UattDomainRawLoss::default(); 4];
    let mut tier_grads: [Vec<f64>; 4] = Default::default();
    for (ti, &wt) in tier_weights.iter().enumerate().take(mt + 1) {
        if wt <= 0.0 {
            continue;
        }
        let out = tier_results[ti].take().expect("active tier result")?;
        tier_losses[ti] = out.loss;
        tier_phase_lock_db[ti] = out.phase_lock_db;
        tier_raws[ti] = out.raw;
        tier_grads[ti] = out.grad;
        joint_loss += wt * (out.loss + MATRYOSHKA_LOG_EPS).ln();
    }

    let mut grad_out = Vec::new();
    if need_grad {
        if ctx.use_pcgrad {
            grad_out =
                apply_arena_scoped_pcgrad(&tier_grads, tier_weights, &ctx.layout.arena_of_param);
        } else {
            grad_out = vec![0.0_f64; dim];
            for (ti, g_vec) in tier_grads.iter().enumerate().take(mt + 1) {
                let wt = tier_weights[ti];
                if g_vec.len() == dim && wt > 0.0 {
                    for (dst, &gv) in grad_out.iter_mut().zip(g_vec) {
                        if gv.is_finite() {
                            *dst += wt * gv;
                        }
                    }
                }
            }
        }
    }

    Ok(MatryoshkaEvalOutcome {
        joint_loss,
        hinge_loss: 0.0,
        monotone_violation_count: 0,
        tier_losses,
        tier_phase_lock_db,
        tier_raws,
        grad_out,
    })
}

/// Evaluates the nested 4-tier macro-capsule Matryoshka objective augmented with the stop-gradient
/// monotone hinge penalty (`SPEC.md` §3.4.2), using single-pass `UattForwardSnapshot` transforms
/// and `16,384`-frame streaming chunked BPTT per tier.
pub(super) fn eval_joint_matryoshka_with_hinge_and_grad(
    ctx: &MatryoshkaEvalCtx<'_>,
    model: &SonaModelF64,
    need_grad: bool,
    wire_snap_each_tier: bool,
) -> Result<MatryoshkaEvalOutcome, TrainError> {
    let mt = ctx.max_tier.min(3);
    let tier_weights = normalized_tier_weights(mt);
    let n = ctx.pairs.aligned_len();
    let dim = ctx.layout.dim();
    let active_mask = ctx.loss_eval.active_domain_mask();
    let active_ov = if wire_snap_each_tier {
        tier_prefix_override_active(model)
    } else {
        [false; 4]
    };

    let mut joint_loss = 0.0_f64;
    let mut tier_losses = [0.0_f64; 4];
    let mut log_scales = [0.0_f64; 4];
    let mut tier_phase_lock_db = [0.0_f64; 4];
    let mut tier_raws = [UattDomainRawLoss::default(); 4];
    let mut views: [Option<SonaModelF64>; 4] = [None, None, None, None];
    let mut fwds: [Option<MacroCapsuleForward>; 4] = [None, None, None, None];
    let mut snaps = [None, None, None, None];

    for (ti, &wt) in tier_weights.iter().enumerate().take(mt + 1) {
        if wt <= 0.0 {
            continue;
        }
        let mut view = materialize_tier_view(model, ti);
        if wire_snap_each_tier {
            snap_model_fp16(&mut view);
            if active_ov[ti] {
                snap_tier_override_wire_fp16_bands(&mut view, ti);
            }
        }
        let q_t = TIER_QUADS[ti];
        let fwd = eval_macro_capsule_forward_streaming(
            ctx.runner,
            &view,
            &ctx.pairs.in_l[..n],
            &ctx.pairs.in_r[..n],
            q_t,
        )?;
        let need_bands = ctx.tier_weights[ti].needs_bands() || active_mask[1..].iter().any(|&a| a);
        let snap = ctx
            .loss_eval
            .eval_forward_snapshot(&fwd.pred_l, &fwd.pred_r, need_bands)?;
        let bd =
            ctx.loss_eval
                .eval_adjoint_from_snapshot(&snap, &ctx.tier_weights[ti], None, None)?;
        let lt = if bd.total.is_finite() {
            bd.total.max(0.0)
        } else {
            1.0e12
        };
        tier_losses[ti] = lt;
        log_scales[ti] = 1.0 / (lt + MATRYOSHKA_LOG_EPS);
        tier_phase_lock_db[ti] = bd.phase_lock_db();
        tier_raws[ti] = snap.raw;
        joint_loss += wt * (lt + MATRYOSHKA_LOG_EPS).ln();
        views[ti] = Some(view);
        fwds[ti] = Some(fwd);
        snaps[ti] = Some(snap);
    }

    let hinge_out = compute_monotone_hinge_and_folded_weights(
        &tier_raws,
        &ctx.tier_weights,
        &log_scales,
        &tier_weights,
        active_mask,
        mt,
    );
    joint_loss += hinge_out.hinge_loss;

    let mut grad_out = Vec::new();
    if need_grad {
        let mut gl = vec![0.0_f64; n];
        let mut gr = vec![0.0_f64; n];
        let mut tier_grads: [Vec<f64>; 4] = Default::default();
        for (ti, &wt) in tier_weights.iter().enumerate().take(mt + 1) {
            if wt <= 0.0 {
                continue;
            }
            let (Some(view), Some(fwd), Some(snap)) =
                (views[ti].as_ref(), fwds[ti].as_ref(), snaps[ti].as_ref())
            else {
                continue;
            };
            gl.fill(0.0);
            gr.fill(0.0);
            let _ = ctx.loss_eval.eval_adjoint_from_snapshot(
                snap,
                &hinge_out.eff_weights[ti],
                Some(&mut gl),
                Some(&mut gr),
            )?;
            let q_t = TIER_QUADS[ti];
            let k_t = view.active_kautz_pairs.min(TIER_KAUTZ[ti]);
            let grads = eval_macro_capsule_backward_streaming(
                ctx.runner,
                view,
                &ctx.pairs.in_l[..n],
                &ctx.pairs.in_r[..n],
                fwd,
                &gl,
                &gr,
                q_t,
                k_t,
            )?;
            let mut gx = vec![0.0_f64; dim];
            ctx.layout.write_grad(view, &grads, &mut gx);
            tier_grads[ti] = if ctx.use_pcgrad
                && let Some((space, jac)) = ctx.space_jac
            {
                let mut gu = vec![0.0_f64; dim];
                space.pullback_grad(&gx, jac, &mut gu);
                gu
            } else {
                gx
            };
        }

        if ctx.use_pcgrad {
            grad_out =
                apply_arena_scoped_pcgrad(&tier_grads, tier_weights, &ctx.layout.arena_of_param);
        } else {
            grad_out = vec![0.0_f64; dim];
            for (ti, g_vec) in tier_grads.iter().enumerate().take(mt + 1) {
                let wt = tier_weights[ti];
                if g_vec.len() == dim && wt > 0.0 {
                    for (dst, &gv) in grad_out.iter_mut().zip(g_vec) {
                        if gv.is_finite() {
                            *dst += wt * gv;
                        }
                    }
                }
            }
        }
    }

    Ok(MatryoshkaEvalOutcome {
        joint_loss,
        hinge_loss: hinge_out.hinge_loss,
        monotone_violation_count: hinge_out.monotone_violation_count,
        tier_losses,
        tier_phase_lock_db,
        tier_raws,
        grad_out,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::losses::canonical_ltas_33_centers_hz;
    use crate::perceptual::loss::UattLossConfig;
    use crate::solver::pass2_opt::theta::ParamKind;

    #[test]
    fn test_expand_zero_init_preserves_lite_exactness_and_matryoshka_fd_parity() {
        let runner = TrainRunner::cpu();
        let n = 512_usize;
        let centers = canonical_ltas_33_centers_hz();
        let make_sig = |phase: f64| -> Vec<f64> {
            (0..n)
                .map(|t| {
                    let sec = (t as f64) / 48_000.0;
                    centers
                        .iter()
                        .enumerate()
                        .map(|(b, &fc)| {
                            0.02 * (core::f64::consts::TAU * fc * sec + phase + 0.3 * (b as f64))
                                .sin()
                        })
                        .sum()
                })
                .collect()
        };
        let in_l = make_sig(0.0);
        let in_r = make_sig(0.6);
        let tgt_l: Vec<f64> = in_l.iter().map(|&v| 0.7 * v + 0.1 * v * v * v).collect();
        let tgt_r: Vec<f64> = in_r.iter().map(|&v| 0.6 * v - 0.1 * v * v * v).collect();

        let mut model = SonaModelF64::new(48_000.0);
        model.core_quads[0].tone_bp = [0.6, -0.4, 0.3, 0.2];
        model.core_quads[0].adaa_drive = [1.4, 1.0, 0.8, 0.6];
        model.w_ro[0][6] = 0.25;
        model.w_ro[0][7] = -0.20;
        // Pre-fill Full delta tiles (`5..13`) with nonzero probes so expand_model_to_tier proves selective zeroing.
        for t in 5..13 {
            model.tiles[t].w_odd_4x4[0][0] = 0.77;
        }
        let lite_before = eval_model_pass2_audio(&runner, &model, &in_l, &in_r, 4).unwrap();
        expand_model_to_tier(&mut model, 0, 1);
        let lite_after = eval_model_pass2_audio(&runner, &model, &in_l, &in_r, 4).unwrap();
        assert_eq!(lite_before.pred_l, lite_after.pred_l);
        assert_eq!(lite_before.pred_r, lite_after.pred_r);
        let zeroed_dst_lt4 = (5..13)
            .filter(|&t| SONA_V4_INTERBLOCK_TILES[t].1 < 4)
            .inspect(|&t| assert_eq!(model.tiles[t].w_odd_4x4[0][0], 0.0))
            .count();
        assert_eq!(zeroed_dst_lt4, 6);
        assert_eq!(model.tiles[6].w_odd_4x4[0][0], 0.77);
        assert_eq!(model.tiles[8].w_odd_4x4[0][0], 0.77);

        // Central FD parity on 2-tier Matryoshka joint log-loss (without PCGrad).
        model.core_quads[4].tone_dir = [0.4; 4];
        model.w_ro[16][6] = 0.15;
        model.w_ro[16][7] = -0.15;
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
                sample_rate_hz: 48_000.0,
                warmup: 32,
                ..UattLossConfig::default()
            },
        )
        .unwrap();
        let layout = ThetaLayout::for_tier_from_model(&model, 1, false, false, 128.0);
        let (theta0, bounds) = layout.pack(&model);
        let ctx = MatryoshkaEvalCtx {
            runner: &runner,
            pairs,
            loss_eval: &loss_eval,
            tier_weights: [UattLossWeights::homotopy_at(0.5); 4],
            layout: &layout,
            space_jac: None,
            max_tier: 1,
            use_pcgrad: false,
        };
        let res = eval_joint_matryoshka_and_grad(&ctx, &model, true).unwrap();

        // Pure-f64-path Core[4].tone_dir[0] and Core[0].in_mid_weight[0] FD checks.
        let mut work = model.clone();
        let mut eval_at = |idx: usize, delta: f64| -> f64 {
            let mut t = theta0.clone();
            t[idx] += delta;
            layout.unpack(&t, &mut work);
            eval_joint_matryoshka_and_grad(&ctx, &work, false)
                .unwrap()
                .joint_loss
        };
        let eps = 2.0e-3_f64;
        let idx_tone_dir = layout
            .entries_kinds()
            .iter()
            .position(|k| matches!(k, ParamKind::CoreToneDir(4, 0)))
            .expect("CoreToneDir(4, 0)");
        let idx_in_mid = layout
            .entries_kinds()
            .iter()
            .position(|k| matches!(k, ParamKind::CoreInMid(0, 0)))
            .expect("CoreInMid(0, 0)");
        for idx in [idx_tone_dir, idx_in_mid] {
            let fd = (eval_at(idx, eps) - eval_at(idx, -eps)) / (2.0 * eps);
            let ana = res.grad_out[idx];
            let scale = ana.abs().max(fd.abs()).max(1.0e-3);
            assert!(
                (ana - fd).abs() <= 5.0e-2 * scale,
                "idx={idx} Matryoshka FD mismatch: ana={ana} fd={fd}"
            );
        }

        // With PCGrad, gradient in u-space stays finite and non-empty.
        let scales = layout.coord_scales(n);
        let (space, u0) =
            ScaledCoordSpace::new("matryoshka_test", &theta0, &bounds, Some(&scales)).unwrap();
        let mut x0 = vec![0.0; layout.dim()];
        let mut jac0 = vec![0.0; layout.dim()];
        space.decode(&u0, &mut x0, &mut jac0);
        let ctx_pc = MatryoshkaEvalCtx {
            space_jac: Some((&space, &jac0)),
            use_pcgrad: true,
            ..ctx
        };
        let res_pc = eval_joint_matryoshka_and_grad(&ctx_pc, &model, true).unwrap();
        assert_eq!(res_pc.grad_out.len(), layout.dim());
        assert!(res_pc.grad_out.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn test_expand_with_tier_overrides_and_hinge_with_wire_snap_and_pcgrad() {
        use crate::solver::model::TierReadoutPrefixF64;

        let runner = TrainRunner::cpu();
        let n = 512_usize;
        let centers = canonical_ltas_33_centers_hz();
        let in_l: Vec<f64> = (0..n)
            .map(|t| {
                let sec = (t as f64) / 48_000.0;
                centers
                    .iter()
                    .step_by(4)
                    .enumerate()
                    .map(|(b, &fc)| {
                        0.05 * (core::f64::consts::TAU * fc * sec + 0.3 * (b as f64)).sin()
                    })
                    .sum()
            })
            .collect();
        let tgt_l: Vec<f64> = in_l.iter().map(|&v| 0.7 * v + 0.08 * v * v * v).collect();

        let mut model = SonaModelF64::new(48_000.0);
        model.core_quads[0].adaa_drive = [1.2, 0.9, 0.7, 0.5];
        model.w_ro[0][6] = 0.25;
        model.fir_l[17] = 0.05;
        model.prefix_override_needed = [false, true, false, false];
        model.tier_overrides[0] = Some(Box::new(TierReadoutPrefixF64::default()));
        expand_model_to_tier(&mut model, 1, 1);
        expand_model_to_tier(&mut model, 0, 1);
        assert!(model.tier_overrides[1].is_some());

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
                sample_rate_hz: 48_000.0,
                warmup: 32,
                ..UattLossConfig::default()
            },
        )
        .unwrap();
        let layout = ThetaLayout::for_tier_from_model(&model, 1, false, false, 128.0);
        let (theta0, bounds) = layout.pack(&model);
        let scales = layout.coord_scales(n);
        let (space, u0) =
            ScaledCoordSpace::new("hinge_test", &theta0, &bounds, Some(&scales)).unwrap();
        let mut x0 = vec![0.0; layout.dim()];
        let mut jac0 = vec![0.0; layout.dim()];
        space.decode(&u0, &mut x0, &mut jac0);

        let ctx_pc = MatryoshkaEvalCtx {
            runner: &runner,
            pairs,
            loss_eval: &loss_eval,
            tier_weights: [UattLossWeights::homotopy_at(0.5); 4],
            layout: &layout,
            space_jac: Some((&space, &jac0)),
            max_tier: 1,
            use_pcgrad: true,
        };
        let out_pc =
            eval_joint_matryoshka_with_hinge_and_grad(&ctx_pc, &model, true, true).unwrap();
        assert!(out_pc.joint_loss.is_finite());
        assert_eq!(out_pc.grad_out.len(), layout.dim());
        assert!(out_pc.grad_out.iter().all(|v| v.is_finite()));

        let ctx_seq = MatryoshkaEvalCtx {
            space_jac: None,
            max_tier: 0,
            use_pcgrad: false,
            ..ctx_pc
        };
        let out_seq = eval_joint_matryoshka_and_grad(&ctx_seq, &model, true).unwrap();
        assert_eq!(out_seq.grad_out.len(), layout.dim());
        let out_hinge_seq =
            eval_joint_matryoshka_with_hinge_and_grad(&ctx_seq, &model, true, false).unwrap();
        assert_eq!(out_hinge_seq.grad_out.len(), layout.dim());
    }
}
