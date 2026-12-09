//! Phase 2B multi-stem contrastive FiLM optimization (`#7`,
//! `ref[train.pipeline.backbone-trajectory-opt]`).
//!
//! Coordinates `68-D` descriptor extraction, `K_rep <= 12` representative stem
//! selection, Scale-1 `N_fast` windowed `WaveCoreCascade` / `WaveCoreAdjoint` AdamW
//! updates over shared `θ_base` + per-stem FiLM deltas `δφ_s` (`δφ_0 ≡ 0`), stacked
//! `uplo='U'` multi-stem VarPro synchronization, and smooth `L_disent -> 0.0`
//! tapering strictly before Phase 2C `L-SSBroyden`.

pub(crate) mod context;
pub(crate) mod discovery;
pub(crate) mod leverage_anchor;
pub(crate) mod multistem_eval;
mod varpro;

pub(crate) use context::{ContrastiveFilmContext, ContrastiveLossSpec};
#[cfg(test)]
use discovery::{build_scale1_contrastive_window, run_contrastive_tier_loop};
pub(crate) use discovery::{
    discover_contrastive_signals_and_expel_fir, finalize_control_leverage_anchor,
};
pub use leverage_anchor::ControlLeverageAnchor;
#[cfg(test)]
use leverage_anchor::discover_control_leverage_anchor;

#[cfg(test)]
use crate::TrainError;
#[cfg(test)]
use crate::perceptual::loss::UattLossWeights;
#[cfg(test)]
use crate::solver::model::{SonaModelF64, snap_model_fp16};

#[cfg(test)]
use super::windows::{HybridCtx, UattCapsuleMetrics};

/// Runs batched Phase 2B multi-stem contrastive FiLM AdamW + stacked VarPro synchronization,
/// optimizing shared `θ_base` alongside per-stem FiLM deltas `δφ_s` (`δφ_0 ≡ 0`) over a
/// representative Scale-1 `N_fast` window while tapering `L_disent` smoothly to `0.0`, and
/// returns any discovered `Arena 0` [`ControlLeverageAnchor`].
#[cfg(test)]
pub(crate) fn run_phase2b_contrastive_adamw(
    ctx: &HybridCtx<'_>,
    film_ctx: &ContrastiveFilmContext<'_>,
    model: &mut SonaModelF64,
    epochs_run: &mut usize,
    linear_only: bool,
) -> Result<(UattCapsuleMetrics, Option<ControlLeverageAnchor>), TrainError> {
    let win = build_scale1_contrastive_window(ctx, film_ctx)?;
    let tier_seq: Vec<usize> = if ctx.fast_mode {
        vec![ctx.max_tier.min(3)]
    } else {
        (0..=ctx.max_tier.min(3)).collect()
    };
    let steps_per_tier = if ctx.fast_mode {
        ctx.config
            .adamw_steps
            .min(ctx.config.max_epochs.max(1).saturating_mul(3))
            .clamp(4, 6)
    } else {
        ctx.config.adamw_steps.clamp(8, 28)
    };

    let mut work_model = model.clone();
    let res = run_contrastive_tier_loop(
        ctx,
        film_ctx,
        &win,
        &mut work_model,
        &tier_seq,
        steps_per_tier,
        epochs_run,
        linear_only,
    )?;

    if res.final_best_loss.is_finite() && res.final_best_loss <= res.initial_loss_at_max * 1.05 {
        *model = work_model;
    }
    snap_model_fp16(model);

    let anchor_opt = discover_control_leverage_anchor(&res.rep_div_profiles, &res.film, model);
    let max_ti = ctx.max_tier.min(3);
    let use_joint = ctx.config.use_progressive_matryoshka && ctx.max_tier > 0;
    if use_joint && max_ti > 0 {
        super::windows::refresh_lower_tiers_varpro_full(
            ctx,
            UattLossWeights::homotopy_at(1.0),
            model,
        )?;
    }
    let metrics = super::windows::eval_full_capsule_metrics(
        ctx,
        model,
        use_joint,
        [UattLossWeights::homotopy_at(1.0); 4],
    )?;
    Ok((metrics, anchor_opt))
}

#[cfg(test)]
mod tests {
    use core::f64::consts::PI;

    use super::*;
    use crate::perceptual::contrastive_film::disentanglement_taper;
    use crate::perceptual::loss::SharedUattLossEvaluator;
    use crate::runner::TrainRunner;
    use crate::solver::model::StereoTrainingPairs;
    use crate::solver::pass2_opt::eval::eval_model_pass2_audio;
    use crate::solver::pass2_opt::theta::TIER_QUADS;
    use crate::solver::pass2_opt::varpro_sync::materialize_tier_view;
    use crate::solver::pass2_opt::{
        ContrastiveStemPair, ContrastiveStemsSpec, Pass2OptConfig,
        run_pass2_optimize_with_contrastive,
    };
    use discovery::fir_l2_energy;

    fn synth_svf_band_target(
        in_l: &[f64],
        in_r: &[f64],
        sr: f64,
        fc_hz: f64,
        q_res: f64,
        bp_gain: f64,
        lp_gain: f64,
    ) -> (Vec<f64>, Vec<f64>) {
        let g = (PI * fc_hz / sr).tan();
        let k = 1.0 / q_res.max(0.2);
        let a1 = 1.0 / (1.0 + g * (g + k));
        let a2 = g * a1;
        let a3 = g * a2;
        let proc_ch = |sig: &[f64]| -> Vec<f64> {
            let mut out = vec![0.0_f64; sig.len()];
            let (mut s1, mut s2) = (0.0_f64, 0.0_f64);
            for (t, &u) in sig.iter().enumerate() {
                let v3 = u - s2;
                let v1 = a1 * s1 + a2 * v3;
                let v2 = s2 + a2 * s1 + a3 * v3;
                s1 = 2.0 * v1 - s1;
                s2 = 2.0 * v2 - s2;
                out[t] = 0.65 * u + bp_gain * v1 + lp_gain * v2;
            }
            out
        };
        (proc_ch(in_l), proc_ch(in_r))
    }

    fn esr_db(pred_l: &[f64], pred_r: &[f64], tgt_l: &[f64], tgt_r: &[f64], warmup: usize) -> f64 {
        let (mut sig, mut err) = (0.0_f64, 0.0_f64);
        for t in warmup..pred_l.len() {
            sig += tgt_l[t] * tgt_l[t] + tgt_r[t] * tgt_r[t];
            err += (pred_l[t] - tgt_l[t]).powi(2) + (pred_r[t] - tgt_r[t]).powi(2);
        }
        10.0 * (err / sig.max(1.0e-18)).max(1.0e-16).log10()
    }

    #[test]
    fn test_phase2b_contrastive_film_expels_knob_eq_from_static_fir() {
        let runner = TrainRunner::cpu();
        let sr = 48_000.0;
        let n = 768_usize;
        let warmup = 32_usize;
        let freqs = [140.0, 350.0, 850.0, 1800.0, 4200.0, 8100.0];
        let in_l: Vec<f64> = (0..n)
            .map(|t| {
                let sec = (t as f64) / sr;
                let env = if (t / 192) % 2 == 0 { 0.35 } else { 0.22 };
                freqs
                    .iter()
                    .enumerate()
                    .map(|(i, &f)| env * 0.25 * (2.0 * PI * f * sec + 0.3 * (i as f64)).sin())
                    .sum()
            })
            .collect();
        let in_r: Vec<f64> = (0..n)
            .map(|t| {
                let sec = (t as f64) / sr;
                let env = if (t / 192) % 2 == 0 { 0.33 } else { 0.20 };
                freqs
                    .iter()
                    .enumerate()
                    .map(|(i, &f)| env * 0.23 * (2.0 * PI * f * sec + 0.7 * (i as f64)).cos())
                    .sum()
            })
            .collect();

        let (star_tl, star_tr) = synth_svf_band_target(&in_l, &in_r, sr, 850.0, 1.8, 0.35, 0.10);
        let (s1_tl, s1_tr) = synth_svf_band_target(&in_l, &in_r, sr, 350.0, 2.2, 0.65, 0.35);
        let (s2_tl, s2_tr) = synth_svf_band_target(&in_l, &in_r, sr, 1800.0, 2.0, -0.55, -0.25);
        let (s3_tl, s3_tr) = synth_svf_band_target(&in_l, &in_r, sr, 4200.0, 2.4, 0.75, -0.15);

        let mut model = SonaModelF64::new(sr);
        model.active_fir_taps = 16;
        for k in 0..16 {
            let decay = (-0.25 * (k as f64)).exp();
            let tap = 0.22 * decay * (0.11 * (k as f64)).cos();
            model.fir_l[k] = tap;
            model.fir_r[k] = tap;
        }
        let seeded_fir_energy = fir_l2_energy(&model);
        assert!(seeded_fir_energy > 0.1);

        let init_buf = eval_model_pass2_audio(&runner, &model, &in_l, &in_r, 4).expect("init eval");
        let init_esr_db = esr_db(
            &init_buf.pred_l,
            &init_buf.pred_r,
            &star_tl,
            &star_tr,
            warmup,
        );

        let pairs = StereoTrainingPairs {
            in_l: &in_l,
            in_r: &in_r,
            target_l: &star_tl,
            target_r: &star_tr,
        };
        let off_stems = [
            ContrastiveStemPair {
                in_l: &in_l,
                in_r: &in_r,
                target_l: &s1_tl,
                target_r: &s1_tr,
            },
            ContrastiveStemPair {
                in_l: &in_l,
                in_r: &in_r,
                target_l: &s2_tl,
                target_r: &s2_tr,
            },
            ContrastiveStemPair {
                in_l: &in_l,
                in_r: &in_r,
                target_l: &s3_tl,
                target_r: &s3_tr,
            },
        ];
        let spec = ContrastiveStemsSpec {
            stems: &off_stems,
            regime2_range: Some((192, 576)),
        };
        let cfg = Pass2OptConfig {
            sample_rate_hz: sr,
            warmup_frames: warmup,
            active_quads: 4,
            max_epochs: 36,
            adamw_steps: 24,
            num_prescreen_seeds: 16,
            top_k_seeds: 2,
            qat_polish_steps: 0,
            ..Pass2OptConfig::default()
        };

        let report = run_pass2_optimize_with_contrastive(
            &runner,
            &mut model,
            &pairs,
            None,
            Some(spec),
            cfg,
            None,
        )
        .expect("contrastive pass2");

        assert_eq!(disentanglement_taper(1.0), 0.0);

        let final_fir_energy = fir_l2_energy(&model);
        let core_ro_energy: f64 = model.w_ro[..16]
            .iter()
            .flat_map(|r| r[6..12].iter())
            .map(|v| v * v)
            .sum();
        assert!(
            final_fir_energy < 0.35 * seeded_fir_energy,
            "static FIR energy must drop sharply under contrastive FiLM: seeded={seeded_fir_energy:.4}, final={final_fir_energy:.4}, core_ro={core_ro_energy:.4}"
        );
        assert!(
            core_ro_energy > 1.0e-3,
            "CoreQuad readouts must absorb signal path instead of static FIR: core_ro={core_ro_energy:.6}"
        );
        assert!(
            report.best_phase_lock_db < init_esr_db,
            "Phase 2 must improve StarCenter PhaseLock_dB: init={init_esr_db:.2} dB, best={:.2} dB",
            report.best_phase_lock_db
        );
    }

    #[test]
    fn test_phase2b_contrastive_adamw_non_fast_mode_ultra_multistem_runs_cleanly() {
        let runner = TrainRunner::cpu();
        let sr = 48_000.0;
        let n = 192_usize;
        let warmup = 16_usize;
        let in_l: Vec<f64> = (0..n)
            .map(|t| 0.35 * (2.0 * PI * 350.0 * (t as f64) / sr).sin())
            .collect();
        let in_r: Vec<f64> = (0..n)
            .map(|t| 0.32 * (2.0 * PI * 420.0 * (t as f64) / sr).cos())
            .collect();
        let (star_tl, star_tr) = synth_svf_band_target(&in_l, &in_r, sr, 850.0, 1.5, 0.3, 0.1);
        let (rep1_tl, rep1_tr) = synth_svf_band_target(&in_l, &in_r, sr, 420.0, 1.9, 0.5, 0.25);
        let (rep2_tl, rep2_tr) = synth_svf_band_target(&in_l, &in_r, sr, 1800.0, 1.8, -0.4, -0.2);

        let mut model = SonaModelF64::new(sr);
        let pairs = StereoTrainingPairs {
            in_l: &in_l,
            in_r: &in_r,
            target_l: &star_tl,
            target_r: &star_tr,
        };
        let off_stems = [
            ContrastiveStemPair {
                in_l: &in_l,
                in_r: &in_r,
                target_l: &rep1_tl,
                target_r: &rep1_tr,
            },
            ContrastiveStemPair {
                in_l: &in_l,
                in_r: &in_r,
                target_l: &rep2_tl,
                target_r: &rep2_tr,
            },
        ];
        let spec = ContrastiveStemsSpec {
            stems: &off_stems,
            regime2_range: None,
        };
        let film_ctx = ContrastiveFilmContext::from_specs(
            pairs,
            &spec,
            ContrastiveLossSpec {
                sample_rate_hz: sr,
                warmup,
                repeatability: None,
                single_input: true,
                is_stereo: true,
            },
        )
        .expect("film ctx");
        assert!(!film_ctx.rep_stems.is_empty());

        let full_loss = SharedUattLossEvaluator::from_stereo_pairs_and_repeatability(
            pairs,
            None,
            None,
            crate::perceptual::loss::UattLossConfig {
                sample_rate_hz: sr,
                warmup,
                ..crate::perceptual::loss::UattLossConfig::default()
            },
        )
        .expect("full loss");
        let cfg = Pass2OptConfig {
            sample_rate_hz: sr,
            warmup_frames: warmup,
            active_quads: 10,
            max_epochs: 8,
            ..Pass2OptConfig::default()
        };
        let ctx = HybridCtx {
            runner: &runner,
            pairs,
            noise_pair: None,
            repeatability: None,
            contrastive: Some(spec),
            full_loss: &full_loss,
            config: cfg,
            warmup,
            max_tau: 64.0,
            kautz_r_max: 0.99,
            max_tier: 3,
            fast_mode: false,
            progress: None,
        };
        let mut epochs_run = 0_usize;
        let (metrics, _anchor_opt) =
            run_phase2b_contrastive_adamw(&ctx, &film_ctx, &mut model, &mut epochs_run, false)
                .expect("!fast_mode max_tier=3 contrastive FiLM must not panic");
        assert!(metrics.top_tier_loss.is_finite() && metrics.top_tier_phase_lock_db.is_finite());
        assert_eq!(epochs_run, 4 * 28);
    }

    #[test]
    fn test_phase2a_to_2b_contrastive_to_2c_multiscale_quads_chain01_and_chain03() {
        use super::super::{HybridPass2Input, run_hybrid_pass2_continuous};
        use crate::losses::canonical_ltas_33_centers_hz;

        let runner = TrainRunner::cpu();
        let sr = 48_000.0;
        let n = 768_usize;
        let warmup = 32_usize;
        let centers = canonical_ltas_33_centers_hz();
        let in_l: Vec<f64> = (0..n)
            .map(|t| {
                let sec = (t as f64) / sr;
                centers
                    .iter()
                    .enumerate()
                    .map(|(b, &fc)| 0.03 * (2.0 * PI * fc * sec + 0.29 * (b as f64)).sin())
                    .sum()
            })
            .collect();
        let in_r = in_l.clone();

        // Chain-01-like sweep: 720 Hz 1st-order HPF -> tanh(gain * hp) -> 2263 Hz 1st-order LPF.
        let synth_c1 = |gain: f64| -> Vec<f64> {
            let a_hp = (-2.0 * PI * 720.0 / sr).exp();
            let a_lp = (-2.0 * PI * 2_263.0 / sr).exp();
            let (mut lp_h, mut lp_o) = (0.0_f64, 0.0_f64);
            in_l.iter()
                .map(|&x| {
                    lp_h = a_hp * lp_h + (1.0 - a_hp) * x;
                    let hp = x - lp_h;
                    let sat = (gain * hp).tanh();
                    lp_o = a_lp * lp_o + (1.0 - a_lp) * sat;
                    0.35 * lp_o
                })
                .collect()
        };
        let c1_star = synth_c1(3.98);
        let c1_lo = synth_c1(1.50);
        let c1_hi = synth_c1(7.50);
        let c1_stems = [
            ContrastiveStemPair {
                in_l: &in_l,
                in_r: &in_r,
                target_l: &c1_lo,
                target_r: &c1_lo,
            },
            ContrastiveStemPair {
                in_l: &in_l,
                in_r: &in_r,
                target_l: &c1_hi,
                target_r: &c1_hi,
            },
        ];
        let cfg = Pass2OptConfig {
            sample_rate_hz: sr,
            warmup_frames: warmup,
            active_quads: 10,
            use_progressive_matryoshka: true,
            max_epochs: 12,
            adamw_steps: 8,
            ssbroyden_block_iters: 12,
            num_prescreen_seeds: 24,
            top_k_seeds: 2,
            qat_polish_steps: 0,
            is_stereo: false,
            ..Pass2OptConfig::default()
        };
        let mut c1_model = SonaModelF64::new(sr);
        c1_model.active_fir_taps = 16;
        c1_model.pre_conv_u_gain = [1.0, 1.0];
        c1_model.fir_l[0] = 0.25;
        c1_model.fir_r[0] = 0.25;
        let c1_out = run_hybrid_pass2_continuous(
            &runner,
            &mut c1_model,
            HybridPass2Input {
                pairs: StereoTrainingPairs {
                    in_l: &in_l,
                    in_r: &in_r,
                    target_l: &c1_star,
                    target_r: &c1_star,
                },
                noise_pair: None,
                repeatability: None,
                contrastive: Some(ContrastiveStemsSpec {
                    stems: &c1_stems,
                    regime2_range: None,
                }),
                config: cfg,
                progress: None,
            },
        )
        .expect("Chain-01-like Phase 2A->2B contrastive->2C");
        assert!(
            c1_model.core_quads[1..]
                .iter()
                .all(|q| q.adaa_drive.iter().any(|&d| d > 0.0)),
            "Chain-01-like contrastive Phase 2B must populate core_quads[1..] multiscale drives"
        );

        // Chain-03-like sweep: clean mid LPF blend + 458 Hz HPF -> tanh(gain * hp).
        let synth_c3 = |gain: f64| -> Vec<f64> {
            let a_mid = (-2.0 * PI * 764.0 / sr).exp();
            let a_drv = (-2.0 * PI * 458.0 / sr).exp();
            let (mut st_mid, mut st_drv) = (0.0_f64, 0.0_f64);
            in_l.iter()
                .map(|&x| {
                    st_mid += (1.0 - a_mid) * (x - st_mid);
                    let clean = 0.575 * (0.65 * x + 0.35 * st_mid);
                    st_drv += (1.0 - a_drv) * (x - st_drv);
                    let hp = x - st_drv;
                    let clipped = ((gain * hp).clamp(-1.8, 1.8) / 1.8).tanh();
                    0.45 * (clean + 0.575 * clipped)
                })
                .collect()
        };
        let c3_star = synth_c3(8.5);
        let c3_lo = synth_c3(3.0);
        let c3_hi = synth_c3(16.0);
        let c3_stems = [
            ContrastiveStemPair {
                in_l: &in_l,
                in_r: &in_r,
                target_l: &c3_lo,
                target_r: &c3_lo,
            },
            ContrastiveStemPair {
                in_l: &in_l,
                in_r: &in_r,
                target_l: &c3_hi,
                target_r: &c3_hi,
            },
        ];
        let mut c3_model = SonaModelF64::new(sr);
        c3_model.active_fir_taps = 16;
        c3_model.pre_conv_u_gain = [1.0, 1.0];
        c3_model.fir_l[0] = 0.25;
        c3_model.fir_r[0] = 0.25;
        let c3_out = run_hybrid_pass2_continuous(
            &runner,
            &mut c3_model,
            HybridPass2Input {
                pairs: StereoTrainingPairs {
                    in_l: &in_l,
                    in_r: &in_r,
                    target_l: &c3_star,
                    target_r: &c3_star,
                },
                noise_pair: None,
                repeatability: None,
                contrastive: Some(ContrastiveStemsSpec {
                    stems: &c3_stems,
                    regime2_range: None,
                }),
                config: Pass2OptConfig {
                    is_stereo: true,
                    ..cfg
                },
                progress: None,
            },
        )
        .expect("Chain-03-like Phase 2A->2B contrastive->2C");
        assert!(
            c3_model.core_quads[1..]
                .iter()
                .all(|q| q.adaa_drive.iter().any(|&d| d > 0.0)),
            "Chain-03-like contrastive Phase 2B must populate core_quads[1..] multiscale drives"
        );
        assert!(
            c1_model.tier_overrides[..3].iter().all(Option::is_some)
                && c3_model.tier_overrides[..3].iter().all(Option::is_some),
            "contrastive Phase 2B->2C must preserve lower tier_overrides[0..3]"
        );
        assert!(
            c1_out.best_phase_lock_db < -16.5 && c3_out.best_phase_lock_db < -14.0,
            "Chain-01 and Chain-03 StarCenter PhaseLock_dB must clear -16.5 / -14.0 dB, got c1={:.2} dB c3={:.2} dB",
            c1_out.best_phase_lock_db,
            c3_out.best_phase_lock_db
        );
    }

    #[test]
    fn test_decoupled_scale2_multistem_clears_all_four_tiers_without_operator_poisoning() {
        use super::super::{HybridPass2Input, run_hybrid_pass2_continuous};
        use crate::losses::canonical_ltas_33_centers_hz;
        use crate::perceptual::loss::UattLossConfig;

        let runner = TrainRunner::cpu();
        let sr = 48_000.0;
        let n = 16_384_usize;
        let warmup = 128_usize;
        let centers = canonical_ltas_33_centers_hz();
        let in_l: Vec<f64> = (0..n)
            .map(|t| {
                let sec = (t as f64) / sr;
                let env = if (t / 2_048) % 2 == 0 { 1.0 } else { 0.45 };
                env * centers
                    .iter()
                    .enumerate()
                    .map(|(b, &fc)| 0.024 * (2.0 * PI * fc * sec + 0.27 * (b as f64)).sin())
                    .sum::<f64>()
            })
            .collect();
        let in_r = in_l.clone();

        // StarCenter: clean level + 700 Hz HPF -> tanh saturation (no ZOH, no dynamics distortion).
        let a_hp = (-2.0 * PI * 700.0 / sr).exp();
        let a_lp = (-2.0 * PI * 2_400.0 / sr).exp();
        let mut lp_h = 0.0_f64;
        let mut lp_o = 0.0_f64;
        let star_tgt: Vec<f64> = in_l
            .iter()
            .map(|&x| {
                lp_h = a_hp * lp_h + (1.0 - a_hp) * x;
                let hp = x - lp_h;
                let sat = (3.5 * hp).tanh();
                lp_o = a_lp * lp_o + (1.0 - a_lp) * sat;
                0.35 * x + 0.30 * lp_o
            })
            .collect();

        // Off-center stem 1: 6 kHz sample-and-hold ZOH + low clean blend + heavy drive.
        let rep1_tgt: Vec<f64> = {
            let mut held = 0.0_f64;
            let mut h = 0.0_f64;
            in_l.iter()
                .enumerate()
                .map(|(t, &x)| {
                    if t % 8 == 0 {
                        held = x;
                    }
                    h = a_hp * h + (1.0 - a_hp) * held;
                    0.04 * held + 0.55 * (6.5 * (held - h)).tanh()
                })
                .collect()
        };

        // Off-center stem 2: strong dynamic gate attenuation + clean-only gain (opposing slope).
        let rep2_tgt: Vec<f64> = {
            let mut env = 0.0_f64;
            let mut h = 0.0_f64;
            in_l.iter()
                .map(|&x| {
                    env = 0.995 * env + 0.005 * x.abs();
                    let gate = if env > 0.08 { 1.0 } else { 0.1 };
                    h = a_hp * h + (1.0 - a_hp) * x;
                    gate * (0.75 * x + 0.15 * (1.2 * (x - h)).tanh())
                })
                .collect()
        };

        let pairs = StereoTrainingPairs {
            in_l: &in_l,
            in_r: &in_r,
            target_l: &star_tgt,
            target_r: &star_tgt,
        };
        let off_stems = [
            ContrastiveStemPair {
                in_l: &in_l,
                in_r: &in_r,
                target_l: &rep1_tgt,
                target_r: &rep1_tgt,
            },
            ContrastiveStemPair {
                in_l: &in_l,
                in_r: &in_r,
                target_l: &rep2_tgt,
                target_r: &rep2_tgt,
            },
        ];

        let mut model = SonaModelF64::new(sr);
        model.active_fir_taps = 16;
        model.pre_conv_u_gain = [1.0, 1.0];
        let cfg = Pass2OptConfig {
            sample_rate_hz: sr,
            warmup_frames: warmup,
            active_quads: 10,
            use_progressive_matryoshka: true,
            use_pcgrad: true,
            max_epochs: 12,
            adamw_steps: 12,
            ssbroyden_block_iters: 6,
            num_prescreen_seeds: 16,
            top_k_seeds: 2,
            qat_polish_steps: 0,
            is_stereo: false,
            ..Pass2OptConfig::default()
        };

        let out = run_hybrid_pass2_continuous(
            &runner,
            &mut model,
            HybridPass2Input {
                pairs,
                noise_pair: None,
                repeatability: None,
                contrastive: Some(ContrastiveStemsSpec {
                    stems: &off_stems,
                    regime2_range: None,
                }),
                config: cfg,
                progress: None,
            },
        )
        .expect("Scale-2 decoupled multi-stem Pass 2 must succeed");

        assert!(
            out.control_leverage_anchor.is_some(),
            "#7 FiLM must discover ControlLeverageAnchor on Scale-1 window"
        );
        assert!(
            model.op_n_pre_beta_q.abs() < 1.0e-6 && model.op_n_pre_kappa_h.abs() < 1.0e-6,
            "off-center ZOH stem must not poison StarCenter Op-N[Pre]: beta_q={}, kappa_h={}",
            model.op_n_pre_beta_q,
            model.op_n_pre_kappa_h
        );
        assert!(
            model.sense_vca_s_slope.abs() < 0.25,
            "off-center gated stem must not drag StarCenter SensoryQuad slope: {}",
            model.sense_vca_s_slope
        );
        assert!(
            model.direct_s2_u_gain[0] > 0.15 && model.direct_s2_u_gain[0] < 0.65,
            "direct_s2_u_gain must match StarCenter clean blend without poisoning: {:?}",
            model.direct_s2_u_gain
        );

        let full_loss = SharedUattLossEvaluator::from_stereo_pairs_and_repeatability(
            pairs,
            None,
            None,
            UattLossConfig {
                sample_rate_hz: sr,
                warmup,
                is_stereo: false,
                ..UattLossConfig::default()
            },
        )
        .expect("full loss");
        let w1 = UattLossWeights::homotopy_at(1.0);
        for ti in 0..4 {
            let view = materialize_tier_view(&model, ti);
            let buf = eval_model_pass2_audio(&runner, &view, &in_l, &in_r, TIER_QUADS[ti])
                .expect("tier audio");
            let bd = full_loss
                .eval_and_adjoint(&buf.pred_l, &buf.pred_r, &w1, None, None)
                .expect("tier loss");
            assert!(
                bd.phase_lock_db() < -20.0,
                "Tier {ti} StarCenter PhaseLock_dB must clear < -20 dB, got {:.2} dB",
                bd.phase_lock_db()
            );
        }
    }
}
