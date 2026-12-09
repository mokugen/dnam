//! Four-phase Pass-2 hybrid trajectory optimizer (`Phase 2A..2D`):
//! 1. **Phase 2A:** Generic Sobol/log-spaced prescreening + Top-K diverse basin selection.
//! 2. **Phase 2B:** Progressive `4 -> 6 -> 8 -> 10` core-quad growth, chunked `AdamW` with
//!    8-term cosine homotopy, periodic `uplo='U'` VarPro readout refresh, and Arena-Scoped `PCGrad`.
//! 3. **Phase 2C:** Alternating block-coordinate `L-SSBroyden` (`phi = 0`, Strong Wolfe, no `PCGrad`)
//!    paired with monotone-gated VarPro refresh and `BestUntilDiminishingReturns` stopping.
//! 4. **Phase 2D:** Conditioned `u`-space STE `fp16` QAT polish under monotone non-regression.

pub(super) mod contrastive_film;
mod phase2a;
mod phase2b;
mod phase2c;
pub(super) mod windows;

use dnam_vm::Tier;

use crate::error::TrainError;
use crate::perceptual::loss::{SharedUattLossEvaluator, UattLossConfig, UattLossWeights};
use crate::perceptual::uatt::RepeatabilityBaseline;
use crate::runner::TrainRunner;

use super::super::model::{SonaModelF64, StereoTrainingPairs};
use super::super::progress::AtomicDnprProgress;
use super::Pass2OptConfig;
use super::prescreen::tier_index_for_quads;
pub use contrastive_film::ControlLeverageAnchor;
use phase2a::run_phase2a;
use phase2b::run_phase2b_progressive_adamw;
use phase2c::run_phase2c_ssbroyden;
use windows::{HybridCtx, eval_full_capsule_metrics, publish_progress, run_phase2d_guarded_qat};

/// Raw outcome of the hybrid Phase 2A–2D pipeline prior to timing annotation.
pub(super) struct HybridRunOutcome {
    pub epochs_run: usize,
    pub qat_polish_steps_run: usize,
    pub qat_baseline_loss: f64,
    pub converged_diminishing_returns: bool,
    pub best_phase_lock_db: f64,
    pub best_loss: f64,
    pub winning_seed_index: usize,
    pub control_leverage_anchor: Option<ControlLeverageAnchor>,
}

/// Input bundle for [`run_hybrid_pass2_optimize`] and split Phase 2A–2C / 2D runners.
pub(super) struct HybridPass2Input<'a> {
    pub pairs: StereoTrainingPairs<'a>,
    pub noise_pair: Option<(&'a [f64], &'a [f64])>,
    pub repeatability: Option<&'a RepeatabilityBaseline>,
    pub contrastive: Option<super::ContrastiveStemsSpec<'a>>,
    pub config: Pass2OptConfig,
    pub progress: Option<&'a AtomicDnprProgress>,
}

struct PreparedHybridMeta<'a> {
    clipped_pairs: StereoTrainingPairs<'a>,
    clipped_noise: Option<(&'a [f64], &'a [f64])>,
    full_loss: SharedUattLossEvaluator,
    warmup: usize,
    max_tau: f64,
    kautz_r_max: f64,
    max_tier: usize,
    fast_mode: bool,
}

fn prepare_hybrid_meta<'a>(
    context: &'static str,
    input: &HybridPass2Input<'a>,
) -> Result<PreparedHybridMeta<'a>, TrainError> {
    let n = input.pairs.aligned_len();
    if n == 0 {
        return Err(TrainError::InvalidDimensions {
            context,
            expected: 1,
            actual: 0,
        });
    }
    let config = input.config;
    let q_target = config.active_quads.clamp(1, 10);
    let max_tier = tier_index_for_quads(q_target);
    let warmup = config.warmup_frames.min(n / 4);
    let max_tau = ((n / 2).min(4_096) as f64).max(8.0);
    let fast_mode = config.max_epochs <= 6 || config.fast_threshold_stop;
    let kautz_r_max = super::super::pass1_probe::kautz_fit::estimate_physical_kautz_r_ceil(
        &input.pairs.in_l[..n],
        &input.pairs.in_r[..n],
        &input.pairs.target_l[..n],
        &input.pairs.target_r[..n],
        warmup,
        config.sample_rate_hz,
    );
    let clipped_pairs = StereoTrainingPairs {
        in_l: &input.pairs.in_l[..n],
        in_r: &input.pairs.in_r[..n],
        target_l: &input.pairs.target_l[..n],
        target_r: &input.pairs.target_r[..n],
    };
    let clipped_noise = input.noise_pair.map(|(nl, nr)| (&nl[..n], &nr[..n]));
    let full_loss = SharedUattLossEvaluator::from_stereo_pairs_and_repeatability(
        clipped_pairs,
        clipped_noise,
        input.repeatability,
        UattLossConfig {
            sample_rate_hz: config.sample_rate_hz,
            warmup,
            single_input: config.single_input,
            is_stereo: config.is_stereo,
            ..UattLossConfig::default()
        },
    )?;
    Ok(PreparedHybridMeta {
        clipped_pairs,
        clipped_noise,
        full_loss,
        warmup,
        max_tau,
        kautz_r_max,
        max_tier,
        fast_mode,
    })
}

#[allow(clippy::type_complexity)]
fn run_hybrid_continuous_with_ctx(
    ctx: &HybridCtx<'_>,
    model: &mut SonaModelF64,
) -> Result<
    (
        windows::UattCapsuleMetrics,
        usize,
        usize,
        bool,
        bool,
        Option<ControlLeverageAnchor>,
    ),
    TrainError,
> {
    let (mut work_model, winning_seed_index, linear_only) = run_phase2a(ctx, model)?;
    publish_progress(ctx.progress, 50, 0, 1, f64::INFINITY, Tier::Lite);

    let mut epochs_run = 0_usize;
    let film_ctx = if let Some(spec) = ctx.contrastive {
        let n_aligned = ctx.pairs.aligned_len();
        let sr = if work_model.sample_rate_hz.is_finite() && work_model.sample_rate_hz > 0.0 {
            work_model.sample_rate_hz
        } else {
            48_000.0
        };
        let c_ctx = contrastive_film::ContrastiveFilmContext::from_specs(
            StereoTrainingPairs {
                in_l: &ctx.pairs.in_l[..n_aligned],
                in_r: &ctx.pairs.in_r[..n_aligned],
                target_l: &ctx.pairs.target_l[..n_aligned],
                target_r: &ctx.pairs.target_r[..n_aligned],
            },
            &spec,
            contrastive_film::ContrastiveLossSpec {
                sample_rate_hz: sr,
                warmup: ctx.warmup,
                repeatability: ctx.repeatability,
                single_input: ctx.config.single_input,
                is_stereo: ctx.config.is_stereo,
            },
        )?;
        c_ctx.has_representatives().then_some(c_ctx)
    } else {
        None
    };
    let keep_clean_quad0 = winning_seed_index == usize::MAX;
    let film_signals = if let Some(ref c_ctx) = film_ctx {
        Some(
            contrastive_film::discover_contrastive_signals_and_expel_fir(
                ctx,
                c_ctx,
                &mut work_model,
                &mut epochs_run,
                linear_only,
            )?,
        )
    } else {
        None
    };
    let phase2b_metrics = run_phase2b_progressive_adamw(
        ctx,
        &mut work_model,
        &mut epochs_run,
        linear_only,
        keep_clean_quad0,
    )?;
    let discovered_anchor = film_signals.as_ref().and_then(|signals| {
        contrastive_film::finalize_control_leverage_anchor(signals, &work_model)
    });
    let anchor_opt = discovered_anchor.or(ctx.config.control_leverage_anchor);
    let (phase2c_metrics, converged) = run_phase2c_ssbroyden(
        ctx,
        &mut work_model,
        &mut epochs_run,
        phase2b_metrics,
        linear_only,
        anchor_opt.as_ref(),
    )?;
    *model = work_model;
    Ok((
        phase2c_metrics,
        epochs_run,
        winning_seed_index,
        converged,
        linear_only,
        anchor_opt,
    ))
}

/// Executes Phase 2A–2C continuous optimization without Pass-2D `STE-QAT`.
pub(super) fn run_hybrid_pass2_continuous(
    runner: &TrainRunner,
    model: &mut SonaModelF64,
    input: HybridPass2Input<'_>,
) -> Result<HybridRunOutcome, TrainError> {
    let meta = prepare_hybrid_meta("run_pass2_continuous", &input)?;
    let ctx = HybridCtx {
        runner,
        pairs: meta.clipped_pairs,
        noise_pair: meta.clipped_noise,
        repeatability: input.repeatability,
        full_loss: &meta.full_loss,
        config: input.config,
        warmup: meta.warmup,
        max_tau: meta.max_tau,
        kautz_r_max: meta.kautz_r_max,
        max_tier: meta.max_tier,
        fast_mode: meta.fast_mode,
        progress: input.progress,
        contrastive: input.contrastive,
    };
    let (m, epochs_run, winning_seed_index, converged, _, anchor_opt) =
        run_hybrid_continuous_with_ctx(&ctx, model)?;
    publish_progress(
        input.progress,
        1_000,
        epochs_run,
        epochs_run.max(1),
        m.top_tier_loss,
        Tier::Ultra,
    );
    Ok(HybridRunOutcome {
        epochs_run,
        qat_polish_steps_run: 0,
        qat_baseline_loss: m.top_tier_loss,
        converged_diminishing_returns: converged,
        best_phase_lock_db: m.top_tier_phase_lock_db,
        best_loss: m.top_tier_loss,
        winning_seed_index,
        control_leverage_anchor: anchor_opt,
    })
}

/// Executes Pass-2D Joint 4-Tier Macro `STE-QAT` (`run_phase2d_guarded_qat`) independently.
pub(super) fn run_hybrid_pass2d_joint_ste_qat(
    runner: &TrainRunner,
    model: &mut SonaModelF64,
    input: HybridPass2Input<'_>,
) -> Result<HybridRunOutcome, TrainError> {
    let meta = prepare_hybrid_meta("run_pass2d_joint_ste_qat", &input)?;
    let ctx = HybridCtx {
        runner,
        pairs: meta.clipped_pairs,
        noise_pair: meta.clipped_noise,
        repeatability: input.repeatability,
        full_loss: &meta.full_loss,
        config: input.config,
        warmup: meta.warmup,
        max_tau: meta.max_tau,
        kautz_r_max: meta.kautz_r_max,
        max_tier: meta.max_tier,
        fast_mode: meta.fast_mode,
        progress: input.progress,
        contrastive: None,
    };
    let use_joint = ctx.config.use_progressive_matryoshka && ctx.max_tier > 0;
    let w_final = [UattLossWeights::homotopy_at(1.0); 4];
    let pre_m = eval_full_capsule_metrics(&ctx, model, use_joint, w_final)?;
    let (steps_run, baseline_loss, best_loss, best_phase_lock_db) = run_phase2d_guarded_qat(
        &ctx,
        model,
        pre_m.top_tier_loss,
        pre_m.top_tier_phase_lock_db,
        false,
    )?;
    publish_progress(
        input.progress,
        1_000,
        steps_run,
        steps_run.max(1),
        best_loss,
        Tier::Ultra,
    );
    Ok(HybridRunOutcome {
        epochs_run: steps_run,
        qat_polish_steps_run: steps_run,
        qat_baseline_loss: baseline_loss,
        converged_diminishing_returns: false,
        best_phase_lock_db,
        best_loss,
        winning_seed_index: 0,
        control_leverage_anchor: ctx.config.control_leverage_anchor,
    })
}

/// Executes the complete 4-phase hybrid Pass-2 solver (`Phase 2A..2D`).
pub(super) fn run_hybrid_pass2_optimize(
    runner: &TrainRunner,
    model: &mut SonaModelF64,
    input: HybridPass2Input<'_>,
) -> Result<HybridRunOutcome, TrainError> {
    let meta = prepare_hybrid_meta("run_pass2_optimize", &input)?;
    let ctx = HybridCtx {
        runner,
        pairs: meta.clipped_pairs,
        noise_pair: meta.clipped_noise,
        repeatability: input.repeatability,
        full_loss: &meta.full_loss,
        config: input.config,
        warmup: meta.warmup,
        max_tau: meta.max_tau,
        kautz_r_max: meta.kautz_r_max,
        max_tier: meta.max_tier,
        fast_mode: meta.fast_mode,
        progress: input.progress,
        contrastive: input.contrastive,
    };
    let (phase2c_metrics, epochs_run, winning_seed_index, converged, linear_only, anchor_opt) =
        run_hybrid_continuous_with_ctx(&ctx, model)?;

    let mut qat_ctx = ctx;
    qat_ctx.config.control_leverage_anchor = anchor_opt;
    let (qat_polish_steps_run, qat_baseline_loss, best_loss, best_phase_lock_db) =
        run_phase2d_guarded_qat(
            &qat_ctx,
            model,
            phase2c_metrics.top_tier_loss,
            phase2c_metrics.top_tier_phase_lock_db,
            linear_only,
        )?;

    publish_progress(
        input.progress,
        1_000,
        epochs_run,
        epochs_run.max(1),
        best_loss,
        Tier::Ultra,
    );

    Ok(HybridRunOutcome {
        epochs_run,
        qat_polish_steps_run,
        qat_baseline_loss,
        converged_diminishing_returns: converged,
        best_phase_lock_db,
        best_loss,
        winning_seed_index,
        control_leverage_anchor: anchor_opt,
    })
}

#[cfg(test)]
mod tests {
    use super::super::super::pass3_varpro::run_pass3_varpro_readout;
    use super::super::eval::eval_model_pass2_audio;
    use super::super::prescreen::generate_generic_sobol_seeds_with_offset;
    use super::super::run_pass2_optimize;
    use super::super::theta::TIER_QUADS;
    use super::super::varpro_sync::materialize_tier_view;
    use super::*;
    use crate::losses::canonical_ltas_33_centers_hz;
    use crate::perceptual::loss::{SharedUattLossEvaluator, UattLossConfig, UattLossWeights};
    use crate::solver::pass1_probe::{Pass1ProbeConfig, run_pass1_probe_with_hint};

    fn render_nonlinear_multimode_target(in_l: &[f64], in_r: &[f64]) -> (Vec<f64>, Vec<f64>) {
        // Nonlinear waveshaper + delayed 16-mode resonant bank spanning `[100 Hz, 8 kHz]` so
        // `Lite (8) -> Full (12) -> Pro/Ultra (24/32)` progressively capture more modes natively.
        const MODES: [(f64, f64, f64); 16] = [
            (0.945, 0.04, 0.14),
            (0.940, 0.09, -0.13),
            (0.935, 0.15, 0.12),
            (0.930, 0.22, -0.11),
            (0.925, 0.30, 0.10),
            (0.920, 0.40, -0.09),
            (0.915, 0.52, 0.09),
            (0.910, 0.66, -0.08),
            (0.905, 0.82, 0.08),
            (0.900, 1.00, -0.07),
            (0.895, 1.20, 0.07),
            (0.890, 1.42, -0.06),
            (0.885, 1.66, 0.06),
            (0.880, 1.92, -0.05),
            (0.875, 2.20, 0.05),
            (0.870, 2.50, -0.04),
        ];
        let n = in_l.len().min(in_r.len());
        let mut tgt_l = vec![0.0_f64; n];
        let mut tgt_r = vec![0.0_f64; n];
        let mut st_l = [[0.0_f64; 2]; 16];
        let mut st_r = [[0.0_f64; 2]; 16];
        let mut ring_l = [0.0_f64; 64];
        let mut ring_r = [0.0_f64; 64];
        for t in 0..n {
            let nl_l = 0.55 * (1.8 * in_l[t]).tanh();
            let nl_r = 0.50 * (1.6 * in_r[t]).tanh();
            let del_l = ring_l[(t + 48) & 63];
            let del_r = ring_r[(t + 48) & 63];
            ring_l[t & 63] = nl_l;
            ring_r[t & 63] = nl_r;
            let (mut acc_l, mut acc_r) = (0.45 * nl_l, 0.45 * nl_r);
            for (m, &(r, th, c_re)) in MODES.iter().enumerate() {
                let bg = (1.0 - r * r).sqrt();
                let (st, ct) = th.sin_cos();
                let nl_nxt = r * (ct * st_l[m][0] - st * st_l[m][1]) + bg * del_l;
                st_l[m] = [nl_nxt, r * (st * st_l[m][0] + ct * st_l[m][1])];
                let nr_nxt = r * (ct * st_r[m][0] - st * st_r[m][1]) + bg * del_r;
                st_r[m] = [nr_nxt, r * (st * st_r[m][0] + ct * st_r[m][1])];
                acc_l += c_re * nl_nxt;
                acc_r += c_re * nr_nxt;
            }
            tgt_l[t] = acc_l;
            tgt_r[t] = acc_r;
        }
        (tgt_l, tgt_r)
    }

    #[test]
    #[ignore = "3-seed full-convergence Pass-2/3 qualification test (75s debug); run via moon run train:qualify"]
    fn test_hybrid_multiseed_phase_lock_consistency_and_native_matryoshka_monotonicity() {
        let runner = TrainRunner::cpu();
        let n = 1_024_usize;
        let warmup = 64_usize;
        let centers = canonical_ltas_33_centers_hz();
        let make_signal = |ch_phase: f64| -> Vec<f64> {
            (0..n)
                .map(|t| {
                    let sec = (t as f64) / 48_000.0;
                    centers
                        .iter()
                        .enumerate()
                        .map(|(b, &fc)| {
                            let ph = ch_phase + 0.43 * (b as f64) + 1.17 * (b as f64).sin();
                            let amp = if fc <= 10_000.0 { 0.025 } else { 0.008 };
                            amp * (core::f64::consts::TAU * fc * sec + ph).sin()
                        })
                        .sum()
                })
                .collect()
        };

        let in_l = make_signal(0.0);
        let in_r = make_signal(0.85);
        let (tgt_l, tgt_r) = render_nonlinear_multimode_target(&in_l, &in_r);
        let base_p1 = run_pass1_probe_with_hint(
            &in_l,
            &in_r,
            &tgt_l,
            &tgt_r,
            Pass1ProbeConfig {
                sample_rate_hz: 48_000.0,
                max_fir_taps: 128,
                max_kautz_pairs: 24,
                hint: None,
            },
        )
        .unwrap()
        .model;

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
                warmup,
                ..UattLossConfig::default()
            },
        )
        .unwrap();
        let w1 = UattLossWeights::homotopy_at(1.0);
        let seed_offsets = [0_usize, 32, 64];
        let s0 = generate_generic_sobol_seeds_with_offset(32, 48_000.0, seed_offsets[0]);
        let s1 = generate_generic_sobol_seeds_with_offset(32, 48_000.0, seed_offsets[1]);
        let s2 = generate_generic_sobol_seeds_with_offset(32, 48_000.0, seed_offsets[2]);
        assert!(s0 != s1 && s1 != s2 && s0 != s2);

        let mut ultra_phase_locks = [0.0_f64; 3];
        let mut pre3_ultra_phase_locks = [0.0_f64; 3];
        let mut all_tier_phase_locks = [[0.0_f64; 4]; 3];
        for (s_idx, dst) in ultra_phase_locks.iter_mut().enumerate() {
            let mut model = base_p1.clone();
            let cfg = Pass2OptConfig {
                num_prescreen_seeds: 32,
                prescreen_seed_offset: seed_offsets[s_idx],
                max_epochs: 8,
                diminishing_patience: 3,
                sample_rate_hz: 48_000.0,
                warmup_frames: warmup,
                active_quads: 10,
                qat_polish_steps: 4,
                top_k_seeds: 4,
                adamw_steps: 20,
                chunk_frames: 1_024,
                varpro_refresh_interval: 10,
                use_progressive_matryoshka: true,
                use_pcgrad: true,
                ssbroyden_block_iters: 6,
                ssbroyden_history_m: 16,
                ..Pass2OptConfig::default()
            };
            let rep = run_pass2_optimize(&runner, &mut model, &pairs, cfg, None).unwrap();
            assert!(rep.best_loss.is_finite());

            let pre3_view = materialize_tier_view(&model, 3);
            let pre3_buf =
                eval_model_pass2_audio(&runner, &pre3_view, &in_l, &in_r, TIER_QUADS[3]).unwrap();
            let pre3_bd = loss_eval
                .eval_and_adjoint(&pre3_buf.pred_l, &pre3_buf.pred_r, &w1, None, None)
                .unwrap();
            pre3_ultra_phase_locks[s_idx] = pre3_bd.phase_lock_db();

            run_pass3_varpro_readout(&runner, &mut model, &in_l, &in_r, &tgt_l, &tgt_r, warmup)
                .unwrap();

            let mut tier_phase_lock = [0.0_f64; 4];
            for ti in 0..4 {
                let view = materialize_tier_view(&model, ti);
                let buf =
                    eval_model_pass2_audio(&runner, &view, &in_l, &in_r, TIER_QUADS[ti]).unwrap();
                let bd = loss_eval
                    .eval_and_adjoint(&buf.pred_l, &buf.pred_r, &w1, None, None)
                    .unwrap();
                tier_phase_lock[ti] = bd.phase_lock_db();
            }
            all_tier_phase_locks[s_idx] = tier_phase_lock;
            *dst = tier_phase_lock[3];
        }

        for s_idx in 0..3 {
            assert!(
                pre3_ultra_phase_locks[s_idx] < -20.0,
                "seed {s_idx} pre-Pass-3 Ultra PhaseLock_dB too weak: {:.3} dB",
                pre3_ultra_phase_locks[s_idx]
            );
            for ti in 1..4 {
                assert!(
                    all_tier_phase_locks[s_idx][ti] <= all_tier_phase_locks[s_idx][ti - 1] + 0.10,
                    "seed {s_idx} pre-Pass-5 tier {} regressed vs {}: phase_lock={:?}",
                    ti,
                    ti - 1,
                    all_tier_phase_locks[s_idx]
                );
            }
            assert!(
                all_tier_phase_locks[s_idx][3] < -25.0,
                "seed {s_idx} Ultra PhaseLock_dB too weak: phase_lock={:?}",
                all_tier_phase_locks[s_idx]
            );
        }

        let mean = ultra_phase_locks.iter().sum::<f64>() / 3.0;
        let var = ultra_phase_locks
            .iter()
            .map(|&v| (v - mean) * (v - mean))
            .sum::<f64>()
            / 3.0;
        let std_db = var.sqrt();
        // At deep `< -40 dB` PhaseLock convergence (`~3e-5` residual), `0.5..0.75 dB` corresponds to `< 5e-6` ESR variance.
        let max_std_db = if mean < -40.0 { 0.75 } else { 0.5 };
        assert!(
            std_db < max_std_db,
            "multi-seed Ultra PhaseLock_dB std {std_db:.4} dB >= {max_std_db} dB ({ultra_phase_locks:?})"
        );
    }

    #[test]
    fn test_contrastive_film_phase2b_to_2c_to_2d_discovers_and_preserves_leverage_anchor() {
        use core::f64::consts::TAU;

        use super::super::{
            ContrastiveStemPair, ContrastiveStemsSpec, run_pass2_optimize_with_repeatability,
        };
        use crate::solver::pass2_opt::hybrid::contrastive_film::leverage_anchor::preserves_control_leverage_floors;

        let runner = TrainRunner::cpu();
        let sr = 48_000.0_f64;
        let n = 512_usize;
        let warmup = 32_usize;
        let in_l: Vec<f64> = (0..n)
            .map(|t| 0.42 * (TAU * 210.0 * (t as f64) / sr).sin())
            .collect();
        let in_r: Vec<f64> = (0..n)
            .map(|t| 0.36 * (TAU * 210.0 * (t as f64) / sr + 0.3).sin())
            .collect();
        let star_tgt_l: Vec<f64> = in_l.iter().map(|&x| 0.55 * x + 0.08 * x * x * x).collect();
        let star_tgt_r: Vec<f64> = in_r.iter().map(|&x| 0.50 * x + 0.07 * x * x * x).collect();
        let drive_tgt_l: Vec<f64> = in_l
            .iter()
            .map(|&x| 0.65 * (3.4 * x + 0.65 * x * x).tanh())
            .collect();
        let drive_tgt_r: Vec<f64> = in_r
            .iter()
            .map(|&x| 0.60 * (3.4 * x + 0.65 * x * x).tanh())
            .collect();

        let pairs = StereoTrainingPairs {
            in_l: &in_l,
            in_r: &in_r,
            target_l: &star_tgt_l,
            target_r: &star_tgt_r,
        };
        let rep_stems = [ContrastiveStemPair {
            in_l: &in_l,
            in_r: &in_r,
            target_l: &drive_tgt_l,
            target_r: &drive_tgt_r,
        }];
        let contrastive = ContrastiveStemsSpec {
            stems: &rep_stems,
            regime2_range: None,
        };
        let mut model = SonaModelF64::new(sr);
        let cfg = Pass2OptConfig {
            num_prescreen_seeds: 8,
            max_epochs: 3,
            diminishing_patience: 2,
            sample_rate_hz: sr,
            warmup_frames: warmup,
            active_quads: 6,
            qat_polish_steps: 2,
            top_k_seeds: 2,
            adamw_steps: 4,
            chunk_frames: 256,
            use_progressive_matryoshka: true,
            use_pcgrad: true,
            ssbroyden_block_iters: 4,
            ssbroyden_history_m: 16,
            is_stereo: true,
            ..Pass2OptConfig::default()
        };

        let rep = run_pass2_optimize_with_repeatability(
            &runner,
            &mut model,
            &pairs,
            None,
            None,
            Some(contrastive),
            cfg,
            None,
        )
        .expect("phase 2B -> 2C -> 2D with contrastive anchor must succeed");

        let anchor = rep
            .control_leverage_anchor
            .expect("divergent drive stem must activate ControlLeverageAnchor");
        assert!(anchor.anchor_weight > 0.0);
        assert!(anchor.active_lane_mask.iter().any(|&a| a));
        assert!(
            preserves_control_leverage_floors(Some(&anchor), &model),
            "Arena 0 leverage floors must remain preserved after Phase 2C and Phase 2D"
        );
        assert!(rep.best_loss.is_finite());

        // Confirm standalone Pass 2D with PCGrad preserves the active Arena 0 leverage floors.
        let mut qat_cfg = cfg;
        qat_cfg.control_leverage_anchor = Some(anchor);
        let qat_rep = super::super::run_pass2d_joint_ste_qat_with_repeatability(
            &runner, &mut model, &pairs, None, None, qat_cfg, None,
        )
        .expect("standalone Pass 2D with anchor");
        assert!(qat_rep.best_loss.is_finite());
        assert!(preserves_control_leverage_floors(Some(&anchor), &model));
    }
}
