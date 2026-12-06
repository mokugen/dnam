//! Perceptual (`SharedUattLossEvaluator`) vs. waveform-MSE (`MseOnly`) loss backend for
//! `solve_point_stage_targets_adjoint` and `eval_point_stage_target_grad`.

use dnam_vm::control::STAGE_TARGET_SLOTS;

use crate::error::TrainError;
use crate::losses::noise_floor::smooth_excess_sq;
use crate::perceptual::loss::{
    SharedUattLossEvaluator, UattDomainRawLoss, UattLossBreakdown, UattLossConfig, UattLossWeights,
    build_dry_guide_signal,
};
use crate::perceptual::rba::RBA_CELLS;
use crate::perceptual::uatt::RepeatabilityBaseline;
use crate::solver::pass2_opt::eval::{
    Pass2AdjInput, assemble_pass2_gradients, eval_model_pass2_audio_with_checkpoints,
};

use super::super::hoist::{
    hoist_stage_targets_onto_model, pullback_stage_targets_and_latent_grads,
};
use super::{
    StageTargetEvalContext, StageTargetEvalResult, StageTargetSolveConfig, StageTargetSolveInput,
    eval_stage_targets_loss_and_grad,
};

pub(super) enum TargetLossBackend {
    Full(Box<SharedUattLossEvaluator>),
    MseOnly {
        target_l: Vec<f64>,
        target_r: Vec<f64>,
        warmup: usize,
        active_rms_sq: f64,
        external_noise_sq: f64,
    },
}

impl TargetLossBackend {
    pub(super) fn build_for_input(
        input: &StageTargetSolveInput<'_>,
        config: &StageTargetSolveConfig,
        n: usize,
        repeatability: Option<&RepeatabilityBaseline>,
    ) -> Result<Self, TrainError> {
        let uatt_weights = config.loss_weights;
        if uatt_weights.is_mse_only() {
            let tl = &input.target_l[config.warmup_frames..n];
            let tr = &input.target_r[config.warmup_frames..n];
            let sig_len = tl.len();
            let e_sum =
                tl.iter().map(|&v| v * v).sum::<f64>() + tr.iter().map(|&v| v * v).sum::<f64>();
            let active_rms_sq = (e_sum / ((2 * sig_len).max(1) as f64)).max(1.0e-18);
            Ok(Self::MseOnly {
                target_l: tl.to_vec(),
                target_r: tr.to_vec(),
                warmup: config.warmup_frames,
                active_rms_sq,
                external_noise_sq: 0.0,
            })
        } else {
            let dry_guide =
                build_dry_guide_signal(&input.in_l[..n], &input.in_r[..n], config.single_input);
            Ok(Self::Full(Box::new(
                SharedUattLossEvaluator::new_with_repeatability(
                    &dry_guide,
                    &input.target_l[..n],
                    &input.target_r[..n],
                    repeatability,
                    UattLossConfig {
                        sample_rate_hz: input.base.sample_rate_hz,
                        warmup: config.warmup_frames,
                        is_stereo: config.is_stereo,
                        single_input: config.single_input,
                        weights: uatt_weights,
                        ..UattLossConfig::default()
                    },
                )?,
            )))
        }
    }

    pub(super) fn eval_stage_targets(
        &self,
        input: &StageTargetSolveInput<'_>,
        config: &StageTargetSolveConfig,
        n: usize,
        cur: &[f64; STAGE_TARGET_SLOTS],
        need_grad: bool,
    ) -> Result<StageTargetEvalResult, TrainError> {
        let uatt_weights = config.loss_weights;
        match self {
            Self::Full(ev_full) => {
                let eval_ctx = StageTargetEvalContext {
                    runner: input.runner,
                    base: input.base,
                    tier: config.tier,
                    in_l: &input.in_l[..n],
                    in_r: &input.in_r[..n],
                    loss_eval: ev_full,
                    weights: uatt_weights,
                };
                eval_stage_targets_loss_and_grad(&eval_ctx, cur, input.z_stage, need_grad)
            }
            Self::MseOnly { .. } => {
                let q_count = config.tier.simd_groups();
                let hoisted =
                    hoist_stage_targets_onto_model(input.base, cur, input.z_stage, config.tier);
                let buf = eval_model_pass2_audio_with_checkpoints(
                    input.runner,
                    &hoisted.model,
                    &input.in_l[..n],
                    &input.in_r[..n],
                    q_count,
                    need_grad,
                )?;
                if need_grad {
                    let mut gl = vec![0.0_f64; n];
                    let mut gr = vec![0.0_f64; n];
                    let bd = self.eval_and_adjoint(
                        &buf.pred_l,
                        &buf.pred_r,
                        &uatt_weights,
                        Some(&mut gl),
                        Some(&mut gr),
                    )?;
                    let active_k = hoisted
                        .model
                        .active_kautz_pairs
                        .min(hoisted.model.kautz.len());
                    let p2_grads = assemble_pass2_gradients(
                        input.runner,
                        &Pass2AdjInput {
                            model: &hoisted.model,
                            in_l: &input.in_l[..n],
                            in_r: &input.in_r[..n],
                            buf: &buf,
                            gl: &gl,
                            gr: &gr,
                            q_opt: q_count,
                            k_opt: active_k,
                        },
                    )?;
                    let st_grads = pullback_stage_targets_and_latent_grads(
                        input.base,
                        &hoisted,
                        input.z_stage,
                        &p2_grads,
                    );
                    Ok(StageTargetEvalResult {
                        breakdown: bd,
                        grads: Some(st_grads),
                    })
                } else {
                    let bd =
                        self.eval_and_adjoint(&buf.pred_l, &buf.pred_r, &uatt_weights, None, None)?;
                    Ok(StageTargetEvalResult {
                        breakdown: bd,
                        grads: None,
                    })
                }
            }
        }
    }

    pub(super) fn eval_and_adjoint(
        &self,
        model_l: &[f64],
        model_r: &[f64],
        weights: &UattLossWeights,
        grad_l_out: Option<&mut [f64]>,
        grad_r_out: Option<&mut [f64]>,
    ) -> Result<UattLossBreakdown, TrainError> {
        match self {
            Self::Full(ev) => {
                ev.eval_and_adjoint(model_l, model_r, weights, grad_l_out, grad_r_out)
            }
            Self::MseOnly {
                target_l,
                target_r,
                warmup,
                active_rms_sq,
                external_noise_sq,
            } => {
                let sig_len = target_l.len().min(target_r.len());
                let w = *warmup;
                let total_len = w + sig_len;
                let ml = &model_l[w..total_len];
                let mr = &model_r[w..total_len];
                let mut raw_mse = 0.0_f64;
                let mut mse = 0.0_f64;
                if let Some(gl) = grad_l_out {
                    gl.fill(0.0);
                    if weights.w_mse != 0.0 {
                        let denom = active_rms_sq * (sig_len as f64);
                        let sum_sq: f64 = (0..sig_len)
                            .map(|i| {
                                let dl = ml[i] - target_l[i];
                                let dr = mr[i] - target_r[i];
                                0.5 * (dl * dl + dr * dr)
                            })
                            .sum();
                        raw_mse = sum_sq / denom;
                        let (ex, dex) =
                            smooth_excess_sq(raw_mse, external_noise_sq / active_rms_sq);
                        mse = weights.w_mse * ex;
                        let g_c = weights.w_mse * dex / denom;
                        for i in 0..sig_len {
                            gl[w + i] = g_c * (ml[i] - target_l[i]);
                        }
                        if let Some(gr) = grad_r_out {
                            gr.fill(0.0);
                            for i in 0..sig_len {
                                gr[w + i] = g_c * (mr[i] - target_r[i]);
                            }
                        }
                    } else if let Some(gr) = grad_r_out {
                        gr.fill(0.0);
                    }
                } else {
                    if let Some(gr) = grad_r_out {
                        gr.fill(0.0);
                    }
                    if weights.w_mse != 0.0 {
                        let denom = active_rms_sq * (sig_len as f64);
                        let sum_sq: f64 = (0..sig_len)
                            .map(|i| {
                                let dl = ml[i] - target_l[i];
                                let dr = mr[i] - target_r[i];
                                0.5 * (dl * dl + dr * dr)
                            })
                            .sum();
                        raw_mse = sum_sq / denom;
                        let (ex, _) = smooth_excess_sq(raw_mse, external_noise_sq / active_rms_sq);
                        mse = weights.w_mse * ex;
                    }
                }
                Ok(UattLossBreakdown {
                    phase_lock: 0.0,
                    ltas_erb: 0.0,
                    harm_fine: 0.0,
                    skew_5view: 0.0,
                    dyn_env: 0.0,
                    mod_am: 0.0,
                    bispectrum: 0.0,
                    fm_spin: 0.0,
                    stereo: 0.0,
                    env_ot: 0.0,
                    oob: 0.0,
                    rba: 0.0,
                    tf_sinkhorn: 0.0,
                    mse,
                    total: mse,
                    raw: UattDomainRawLoss {
                        mse: raw_mse,
                        ..UattDomainRawLoss::default()
                    },
                    rba_weights: [0.0; RBA_CELLS],
                })
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use dnam_vm::Tier;

    use super::*;
    use crate::control::stability::StageTargetBounds;
    use crate::runner::TrainRunner;
    use crate::solver::model::SonaModelF64;

    #[test]
    fn test_mse_only_backend_forward_and_adjoint_central_fd_parity() {
        let runner = TrainRunner::cpu();
        let n = 128_usize;
        let warmup = 16_usize;
        let sr = 48_000.0_f64;
        let in_l: Vec<f64> = (0..n)
            .map(|i| 0.3 * ((i as f64) * 0.08).sin() + 0.1 * ((i as f64) * 0.23).cos())
            .collect();
        let in_r: Vec<f64> = (0..n)
            .map(|i| 0.25 * ((i as f64) * 0.11).cos() - 0.08 * ((i as f64) * 0.19).sin())
            .collect();
        let mut base = SonaModelF64::new(sr);
        base.direct_s2_u_gain = [0.6, 0.5];
        base.core_quads[0].tone_dir = [0.4; 4];
        base.core_quads[0].adaa_drive = [0.6; 4];
        base.w_ro[0][6] = 0.25;
        base.w_ro[0][7] = 0.20;

        let mut true_st = [0.0_f64; STAGE_TARGET_SLOTS];
        true_st[0] = 0.30;
        true_st[22] = 0.20;
        let hoisted_tgt = hoist_stage_targets_onto_model(&base, &true_st, &[0.0; 8], Tier::Lite);
        let tgt_buf = eval_model_pass2_audio_with_checkpoints(
            &runner,
            &hoisted_tgt.model,
            &in_l,
            &in_r,
            4,
            false,
        )
        .unwrap();

        let bounds = StageTargetBounds::canonical(true, 16.0);
        let z_stage = [0.0_f64; 8];
        let mut init_st = [0.0_f64; STAGE_TARGET_SLOTS];
        init_st[0] = 0.05;
        init_st[22] = -0.04;

        let cfg_mse = StageTargetSolveConfig {
            tier: Tier::Lite,
            warmup_frames: warmup,
            loss_weights: UattLossWeights {
                w_mse: 1.0,
                ..UattLossWeights::zero()
            },
            ..StageTargetSolveConfig::default()
        };
        let input = StageTargetSolveInput {
            runner: &runner,
            base: &base,
            in_l: &in_l,
            in_r: &in_r,
            target_l: &tgt_buf.pred_l,
            target_r: &tgt_buf.pred_r,
            init_targets: &init_st,
            z_stage: &z_stage,
            bounds: &bounds,
        };
        let backend = TargetLossBackend::build_for_input(&input, &cfg_mse, n, None).unwrap();

        let ev_nograd = backend
            .eval_stage_targets(&input, &cfg_mse, n, &init_st, false)
            .unwrap();
        assert!(ev_nograd.grads.is_none());
        let ev_grad = backend
            .eval_stage_targets(&input, &cfg_mse, n, &init_st, true)
            .unwrap();
        assert!((ev_grad.breakdown.total - ev_nograd.breakdown.total).abs() < 1.0e-12);
        let grads = ev_grad.grads.unwrap();

        let eps = 1.0e-5_f64;
        for slot in [0_usize, 22_usize] {
            let (mut stp, mut stm) = (init_st, init_st);
            stp[slot] += eps;
            stm[slot] -= eps;
            let lp = backend
                .eval_stage_targets(&input, &cfg_mse, n, &stp, false)
                .unwrap()
                .breakdown
                .total;
            let lm = backend
                .eval_stage_targets(&input, &cfg_mse, n, &stm, false)
                .unwrap()
                .breakdown
                .total;
            let fd = (lp - lm) / (2.0 * eps);
            let ana = grads.d_stage_targets[slot];
            let scale = ana.abs().max(fd.abs()).max(1.0e-4);
            assert!(
                (ana - fd).abs() < 1.0e-3 * scale,
                "slot={slot}: ana={ana} fd={fd}"
            );
        }

        // Also cover zero-weight `w_mse == 0.0` across all optional gradient slice paths.
        let mut gl = vec![1.0_f64; n];
        let mut gr = vec![1.0_f64; n];
        let zero_w = UattLossWeights::zero();
        let bd_z1 = backend
            .eval_and_adjoint(
                &tgt_buf.pred_l,
                &tgt_buf.pred_r,
                &zero_w,
                Some(&mut gl),
                Some(&mut gr),
            )
            .unwrap();
        assert_eq!(bd_z1.total, 0.0);
        assert!(gl.iter().all(|&v| v == 0.0) && gr.iter().all(|&v| v == 0.0));
        let mut gr_only = vec![1.0_f64; n];
        let bd_z2 = backend
            .eval_and_adjoint(
                &tgt_buf.pred_l,
                &tgt_buf.pred_r,
                &zero_w,
                None,
                Some(&mut gr_only),
            )
            .unwrap();
        assert_eq!(bd_z2.total, 0.0);
        assert!(gr_only.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn test_stereo_stage_target_domain6_fd_and_incoherent_repeatability_optimization() {
        use core::f64::consts::TAU;

        use super::super::{
            eval_point_stage_target_grad_with_repeatability,
            solve_point_stage_targets_adjoint_with_repeatability,
        };
        use crate::perceptual::loss::dual_weights::UattDualDomain;

        let runner = TrainRunner::cpu();
        let sr = 48_000.0_f64;
        let n = 768_usize;
        let warmup = 64_usize;
        let mut base = SonaModelF64::new(sr);
        base.core_quads[0].svf_g = [0.18, 0.34, 0.52, 0.78];
        base.core_quads[0].svf_k = [0.70, 0.72, 0.75, 0.78];
        base.core_quads[0].in_mid_weight = [0.65, 0.45, 0.35, 0.25];
        base.w_ro[0][6] = 0.40;
        base.w_ro[1][7] = 0.38;
        base.transport_quads[0].delay_samples = [18.0, 24.0, 30.0, 36.0];
        base.transport_quads[0].input_gains = [0.45, 0.45, 0.35, 0.35];
        base.transport_quads[0].lfo_rate_hz = 4.0;
        base.transport_quads[0].lfo_depths = [1.5, -1.5, 1.2, -1.2];
        base.transport_quads[0].wet_tap_l = [0.45, 0.0, 0.35, 0.0];
        base.transport_quads[0].wet_tap_r = [0.0, -0.45, 0.0, -0.35];
        base.opt_to_lr[0] = [0.55, -0.40];
        base.opt_to_lr[1] = [-0.35, 0.55];
        base.clamp_all_stability_bounds(true);

        let in_l: Vec<f64> = (0..n)
            .map(|t| 0.35 * (TAU * 220.0 * (t as f64) / sr).sin())
            .collect();
        let in_r: Vec<f64> = (0..n)
            .map(|t| 0.15 * (TAU * 220.0 * (t as f64) / sr + 0.25).sin())
            .collect();
        let z_stage = [0.0_f64; 8];
        let mut true_st = [0.0_f64; STAGE_TARGET_SLOTS];
        true_st[15] = 0.28;
        true_st[0] = 0.18;
        let hoisted_true =
            hoist_stage_targets_onto_model(&base, &true_st, &z_stage, dnam_vm::Tier::Lite);
        let tgt_buf = eval_model_pass2_audio_with_checkpoints(
            &runner,
            &hoisted_true.model,
            &in_l,
            &in_r,
            4,
            false,
        )
        .unwrap();

        // Free-running rotary target shifted in carrier phase + suppressed gamma_r^2 <= 0.15.
        let mut unsynced_l = tgt_buf.pred_l.clone();
        let mut unsynced_r = tgt_buf.pred_r.clone();
        for i in warmup..n {
            let tmp = unsynced_l[i];
            unsynced_l[i] = 0.72 * tmp - 0.12 * unsynced_r[i];
            unsynced_r[i] = 1.25 * unsynced_r[i] + 0.12 * tmp;
        }
        let mut rep_incoherent = RepeatabilityBaseline::deterministic(0.25, sr, 0.0);
        rep_incoherent.mean_gamma_phase = 0.08;

        let bounds = StageTargetBounds::canonical_v4(false, 4.0);
        let init_st = [0.0_f64; STAGE_TARGET_SLOTS];
        let cfg = StageTargetSolveConfig {
            active_slots: vec![0, 15, STAGE_TARGET_SLOTS - 1],
            tier: dnam_vm::Tier::Lite,
            warmup_frames: warmup,
            loss_weights: UattLossWeights {
                w_phase_lock: 1.0,
                w_stereo: 1.5,
                ..UattLossWeights::default()
            },
            barrier_weight: 0.0,
            l2_reg: 0.0,
            is_stereo: true,
            single_input: true,
            ..StageTargetSolveConfig::default()
        };
        let input = StageTargetSolveInput {
            runner: &runner,
            base: &base,
            in_l: &in_l,
            in_r: &in_r,
            target_l: &unsynced_l,
            target_r: &unsynced_r,
            init_targets: &init_st,
            z_stage: &z_stage,
            bounds: &bounds,
        };

        let backend =
            TargetLossBackend::build_for_input(&input, &cfg, n, Some(&rep_incoherent)).unwrap();
        let active = match &backend {
            TargetLossBackend::Full(ev) => ev.active_domain_mask(),
            TargetLossBackend::MseOnly { .. } => unreachable!(),
        };
        assert!(!active[UattDualDomain::PhaseLock as usize]);
        assert!(active[UattDualDomain::Stereo as usize]);

        let grad =
            eval_point_stage_target_grad_with_repeatability(&input, &cfg, Some(&rep_incoherent))
                .unwrap();
        assert_eq!(grad[STAGE_TARGET_SLOTS - 1], 0.0);

        let eps = 1.0e-5_f64;
        for slot in [0_usize, 15_usize] {
            let (mut sp, mut sm) = (init_st, init_st);
            sp[slot] += eps;
            sm[slot] -= eps;
            let lp = backend
                .eval_stage_targets(&input, &cfg, n, &sp, false)
                .unwrap()
                .breakdown
                .total;
            let lm = backend
                .eval_stage_targets(&input, &cfg, n, &sm, false)
                .unwrap()
                .breakdown
                .total;
            let fd = (lp - lm) / (2.0 * eps);
            let ana = grad[slot];
            let scale = ana.abs().max(fd.abs()).max(1.0e-4);
            assert!(
                (ana - fd).abs() < 1.0e-6 * scale,
                "stereo slot={slot}: ana={ana} fd={fd}"
            );
        }

        let rep = solve_point_stage_targets_adjoint_with_repeatability(
            &input,
            &cfg,
            Some(&rep_incoherent),
            None,
        )
        .unwrap();
        assert!(rep.final_loss < rep.initial_loss);
        assert_eq!(rep.stage_targets[STAGE_TARGET_SLOTS - 1], 0.0);
    }
}
