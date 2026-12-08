//! Phase 2B multi-stem contrastive FiLM optimization (`#7`,
//! `ref[train.pipeline.backbone-trajectory-opt]`).
//!
//! Coordinates `68-D` descriptor extraction, `K_rep <= 12` representative stem
//! selection, batched `WaveCoreCascade` / `WaveCoreAdjoint` AdamW updates over
//! shared `θ_base` + per-stem FiLM deltas `δφ_s` (`δφ_0 ≡ 0`), stacked `uplo='U'`
//! multi-stem VarPro synchronization, and smooth `L_disent -> 0.0` tapering
//! strictly before Phase 2C `L-SSBroyden`.

pub(crate) mod context;
pub(crate) mod leverage_anchor;
pub(crate) mod multistem_eval;
mod varpro;

use core::f64::consts::PI;

use crate::TrainError;
use crate::linalg::ScaledCoordSpace;
use crate::perceptual::contrastive_film::DisentanglementConfig;
use crate::perceptual::loss::UattLossWeights;
use crate::solver::model::{SonaModelF64, snap_model_fp16};
use crate::solver::pass2_opt::theta::{ParamKind, TIER_QUADS, ThetaLayout};

use super::windows::{HybridCtx, UattCapsuleMetrics};
pub(crate) use context::{ContrastiveFilmContext, ContrastiveLossSpec};
pub use leverage_anchor::ControlLeverageAnchor;
use leverage_anchor::{
    compute_contrastive_stem_profiles_and_weights, discover_control_leverage_anchor,
};
use multistem_eval::{
    FILM_LANE_STRIDE, MultiStemAudioEvalSpec, MultiStemAudioSlice, MultiStemEvalSpec,
    PerStemFilmState, eval_multistem_audio_losses_only, eval_multistem_film_and_grad,
};
use varpro::{MultiStemVarProSpec, refresh_multistem_varpro};

struct AdamWVec {
    m: Vec<f64>,
    v: Vec<f64>,
    step_t: usize,
}

impl AdamWVec {
    fn new(dim: usize) -> Self {
        Self {
            m: vec![0.0_f64; dim],
            v: vec![0.0_f64; dim],
            step_t: 0,
        }
    }

    fn step(
        &mut self,
        params: &mut [f64],
        grads: &[f64],
        lr: f64,
        weight_decay: f64,
        clamp_abs: f64,
    ) {
        self.step_t += 1;
        let b1 = 0.9_f64;
        let b2 = 0.999_f64;
        let eps = 1.0e-8_f64;
        let bc1 = 1.0 - b1.powi(self.step_t as i32);
        let bc2 = 1.0 - b2.powi(self.step_t as i32);
        let g_norm: f64 = grads.iter().map(|&g| g * g).sum::<f64>().sqrt();
        let g_scale = if g_norm > 5.0 { 5.0 / g_norm } else { 1.0 };

        for i in 0..params.len() {
            let g = if grads[i].is_finite() {
                grads[i] * g_scale
            } else {
                0.0
            };
            self.m[i] = b1 * self.m[i] + (1.0 - b1) * g;
            self.v[i] = b2 * self.v[i] + (1.0 - b2) * g * g;
            let m_hat = self.m[i] / bc1;
            let v_hat = self.v[i] / bc2;
            let decayed = params[i] * (1.0 - lr * weight_decay);
            let updated = decayed - lr * m_hat / (v_hat.sqrt() + eps);
            params[i] = updated.clamp(-clamp_abs, clamp_abs);
        }
    }
}

fn ensure_film_carrier_excitation(model: &mut SonaModelF64, q_opt: usize) {
    let w_ro_norm: f64 = model.w_ro[..q_opt * 4]
        .iter()
        .flat_map(|row| row[6..12].iter())
        .map(|v| v * v)
        .sum();
    if w_ro_norm < 1.0e-10 {
        for q in 0..q_opt {
            for c in 0..4 {
                if model.core_quads[q].svf_g[c] <= 0.01 {
                    let octave = (q * 4 + c) as f64 / ((q_opt * 4).max(1) as f64);
                    model.core_quads[q].svf_g[c] = 0.03 * (2.0_f64).powf(6.5 * octave);
                }
                if model.core_quads[q].svf_k[c] <= 0.05 {
                    model.core_quads[q].svf_k[c] = 0.7;
                }
                if model.core_quads[q].out_gain[c].abs() < 1.0e-6 {
                    model.core_quads[q].out_gain[c] = 0.25;
                }
                model.w_ro[q * 4 + c][6] = 0.08;
                model.w_ro[q * 4 + c][7] = 0.08;
            }
        }
    }
}

/// Runs batched Phase 2B multi-stem contrastive FiLM AdamW + stacked VarPro synchronization,
/// optimizing shared `θ_base` alongside per-stem FiLM deltas `δφ_s` (`δφ_0 ≡ 0`) while
/// tapering `L_disent` smoothly to exact `0.0` before Phase 2C starts, and returns any discovered
/// `Arena 0` [`ControlLeverageAnchor`].
pub(crate) fn run_phase2b_contrastive_adamw(
    ctx: &HybridCtx<'_>,
    film_ctx: &ContrastiveFilmContext<'_>,
    model: &mut SonaModelF64,
    epochs_run: &mut usize,
    linear_only: bool,
) -> Result<(UattCapsuleMetrics, Option<ControlLeverageAnchor>), TrainError> {
    let n = ctx.pairs.aligned_len();
    let k_rep = film_ctx.rep_stems.len();
    let mut stems = Vec::with_capacity(1 + k_rep);
    stems.push(MultiStemAudioSlice {
        in_l: &ctx.pairs.in_l[..n],
        in_r: &ctx.pairs.in_r[..n],
        tgt_l: &ctx.pairs.target_l[..n],
        tgt_r: &ctx.pairs.target_r[..n],
    });
    stems.extend_from_slice(&film_ctx.rep_stems);

    let star_weights = UattLossWeights::default();
    let (rep_div_profiles, stem_weights) = compute_contrastive_stem_profiles_and_weights(
        ctx.full_loss,
        star_weights,
        &film_ctx.rep_stems,
        ctx.config.is_stereo,
    )?;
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
    let total_steps = tier_seq.len() * steps_per_tier;

    let mut work_model = model.clone();
    work_model.tier_overrides.fill(None);
    let max_ti = ctx.max_tier.min(3);
    let max_q = TIER_QUADS[max_ti];
    let initial_q = TIER_QUADS[tier_seq[0]];
    let mut film = PerStemFilmState::zeros(k_rep, initial_q);

    // Measure incoming baseline before multiscale initialization / carrier excitation so
    // the non-regression guard at the end compares against the true pre-Phase-2B model.
    let initial_loss_at_max = if initial_q == max_q {
        eval_multistem_audio_losses_only(&MultiStemAudioEvalSpec {
            runner: ctx.runner,
            model: &work_model,
            film: &film,
            stems: &stems,
            star_loss_eval: ctx.full_loss,
            rep_loss_evals: &film_ctx.rep_loss_evals,
            stem_weights: &stem_weights,
            q_opt: max_q,
            k_opt: work_model.active_kautz_pairs.min(work_model.kautz.len()),
        })?
        .0
    } else {
        let initial_film_max = PerStemFilmState::zeros(k_rep, max_q);
        eval_multistem_audio_losses_only(&MultiStemAudioEvalSpec {
            runner: ctx.runner,
            model: &work_model,
            film: &initial_film_max,
            stems: &stems,
            star_loss_eval: ctx.full_loss,
            rep_loss_evals: &film_ctx.rep_loss_evals,
            stem_weights: &stem_weights,
            q_opt: max_q,
            k_opt: work_model.active_kautz_pairs.min(work_model.kautz.len()),
        })?
        .0
    };

    if !linear_only
        && ctx.config.use_progressive_matryoshka
        && max_ti > 0
        && work_model.core_quads[1..]
            .iter()
            .all(|q| q.adaa_drive.iter().all(|&d| d.abs() < 1.0e-9))
    {
        super::super::prescreen::init_universal_multiscale_core_quads(
            &mut work_model,
            ctx.config.sample_rate_hz,
        );
    }
    ensure_film_carrier_excitation(&mut work_model, initial_q);

    let mut final_best_loss = f64::INFINITY;
    let mut global_step = 0_usize;

    for &ti in &tier_seq {
        let q_opt = TIER_QUADS[ti];
        let k_opt = work_model.active_kautz_pairs.min(work_model.kautz.len());
        ensure_film_carrier_excitation(&mut work_model, q_opt);
        film.resize_for_quads(q_opt);

        let _ = refresh_multistem_varpro(
            &mut work_model,
            &MultiStemVarProSpec {
                runner: ctx.runner,
                film: &film,
                stems: &stems,
                rep_loss_evals: &film_ctx.rep_loss_evals,
                star_loss_eval: ctx.full_loss,
                stem_weights: &stem_weights,
                warmup: ctx.warmup,
                tier_idx: ti,
            },
        )?;

        let (tier_start_loss, _) = eval_multistem_audio_losses_only(&MultiStemAudioEvalSpec {
            runner: ctx.runner,
            model: &work_model,
            film: &film,
            stems: &stems,
            star_loss_eval: ctx.full_loss,
            rep_loss_evals: &film_ctx.rep_loss_evals,
            stem_weights: &stem_weights,
            q_opt,
            k_opt,
        })?;
        let mut tier_best_model = work_model.clone();
        let mut tier_best_film = film.clone();
        let mut tier_best_loss = if tier_start_loss.is_finite() {
            tier_start_loss
        } else {
            f64::INFINITY
        };

        let layout = ThetaLayout::for_tier_from_model_pass2(
            &work_model,
            ti,
            true,
            true,
            ctx.max_tau,
            ctx.kautz_r_max,
        );
        let (mut theta_vec, bounds) = layout.pack(&work_model);
        let scales = layout.coord_scales(n);
        let (space, mut u_vec) =
            ScaledCoordSpace::new("phase2b_contrastive", &theta_vec, &bounds, Some(&scales))?;
        let mut jac_vec = vec![1.0_f64; layout.dim()];
        let mut g_u = vec![0.0_f64; layout.dim()];
        let mut adam_u = AdamWVec::new(layout.dim());
        let mut adam_film = AdamWVec::new(film.delta_phi.len());
        let disent_cfg = DisentanglementConfig {
            num_lanes: q_opt * 4,
            lane_stride: FILM_LANE_STRIDE,
            ..DisentanglementConfig::default()
        };

        for local_step in 0..steps_per_tier {
            let phase_progress = if total_steps > 1 {
                (global_step as f64) / ((total_steps - 1) as f64)
            } else {
                1.0
            };
            space.decode(&u_vec, &mut theta_vec, &mut jac_vec);
            layout.unpack(&theta_vec, &mut work_model);
            let out = eval_multistem_film_and_grad(&MultiStemEvalSpec {
                runner: ctx.runner,
                model: &work_model,
                film: &film,
                stems: &stems,
                star_loss_eval: ctx.full_loss,
                rep_loss_evals: &film_ctx.rep_loss_evals,
                stem_weights: &stem_weights,
                cosine_rep: &film_ctx.cosine_rep,
                disent_cfg: &disent_cfg,
                phase_progress,
                q_opt,
                k_opt,
            })?;
            *epochs_run += 1;
            if out.total_loss.is_finite()
                && out.mean_audio_loss.is_finite()
                && out.mean_audio_loss < tier_best_loss
            {
                tier_best_loss = out.mean_audio_loss;
                tier_best_model = work_model.clone();
                tier_best_film = film.clone();
            }

            let mut g_theta = vec![0.0_f64; layout.dim()];
            layout.write_grad(&work_model, &out.base_grads, &mut g_theta);
            for (idx, kind) in layout.entries_kinds().iter().enumerate() {
                if matches!(kind, ParamKind::PreConvU(_) | ParamKind::PreConvHp(_)) {
                    g_theta[idx] *= 0.25;
                }
            }
            space.pullback_grad(&g_theta, &jac_vec, &mut g_u);

            let local_progress = if steps_per_tier > 1 {
                (local_step as f64) / ((steps_per_tier - 1) as f64)
            } else {
                1.0
            };
            let cos_lr = 0.5 * (1.0 + (PI * local_progress).cos());
            let lr_u = 0.0015 + 0.0085 * cos_lr;
            let lr_film = 0.006 + 0.024 * cos_lr;
            adam_u.step(&mut u_vec, &g_u, lr_u, 1.0e-5, 16.0);
            adam_film.step(
                &mut film.delta_phi,
                &out.grad_delta_phi,
                lr_film,
                1.0e-5,
                4.0,
            );
            space.decode(&u_vec, &mut theta_vec, &mut jac_vec);
            layout.unpack(&theta_vec, &mut work_model);

            if (local_step == steps_per_tier / 2 || local_step + 2 == steps_per_tier)
                && refresh_multistem_varpro(
                    &mut work_model,
                    &MultiStemVarProSpec {
                        runner: ctx.runner,
                        film: &film,
                        stems: &stems,
                        rep_loss_evals: &film_ctx.rep_loss_evals,
                        star_loss_eval: ctx.full_loss,
                        stem_weights: &stem_weights,
                        warmup: ctx.warmup,
                        tier_idx: ti,
                    },
                )?
            {
                (theta_vec, _) = layout.pack(&work_model);
                space.encode(&theta_vec, &mut u_vec);
                adam_u.m.fill(0.0);
                adam_u.v.fill(0.0);
                adam_u.step_t = 0;
            }
            global_step += 1;
        }

        let (post_mean, _) = eval_multistem_audio_losses_only(&MultiStemAudioEvalSpec {
            runner: ctx.runner,
            model: &work_model,
            film: &film,
            stems: &stems,
            star_loss_eval: ctx.full_loss,
            rep_loss_evals: &film_ctx.rep_loss_evals,
            stem_weights: &stem_weights,
            q_opt,
            k_opt,
        })?;
        if post_mean.is_finite() && post_mean < tier_best_loss {
            tier_best_loss = post_mean;
            tier_best_model = work_model.clone();
            tier_best_film = film.clone();
        }
        if tier_best_loss.is_finite() {
            work_model = tier_best_model;
            film = tier_best_film;
            final_best_loss = tier_best_loss;
        }
    }

    if final_best_loss.is_finite() && final_best_loss <= initial_loss_at_max * 1.05 {
        *model = work_model;
    }
    snap_model_fp16(model);

    let anchor_opt = discover_control_leverage_anchor(&rep_div_profiles, &film, model);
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
    use super::*;
    use crate::perceptual::contrastive_film::disentanglement_taper;
    use crate::perceptual::loss::SharedUattLossEvaluator;
    use crate::runner::TrainRunner;
    use crate::solver::model::StereoTrainingPairs;
    use crate::solver::pass2_opt::eval::eval_model_pass2_audio;
    use crate::solver::pass2_opt::{
        ContrastiveStemPair, ContrastiveStemsSpec, Pass2OptConfig,
        run_pass2_optimize_with_contrastive,
    };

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

    fn fir_l2_energy(model: &SonaModelF64) -> f64 {
        let taps = model.active_fir_taps.min(model.fir_l.len());
        model.fir_l[..taps]
            .iter()
            .zip(&model.fir_r[..taps])
            .map(|(l, r)| l * l + r * r)
            .sum()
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
        // Check Chain-03 before Chain-01 temporarily to observe both scores cleanly.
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
}
