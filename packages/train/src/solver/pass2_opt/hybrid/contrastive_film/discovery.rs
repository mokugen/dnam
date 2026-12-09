//! Lightweight Scale-1 contrastive `FiLM` anchor discovery and static-`FIR` expulsion (`#7`)
//! plus shared Scale-1 multi-stem AdamW + stacked `uplo='U'` VarPro loop helpers.

use core::f64::consts::PI;

use crate::TrainError;
use crate::control::adjoint::divergence_weights::StemDivergenceProfile;
use crate::linalg::ScaledCoordSpace;
use crate::perceptual::contrastive_film::DisentanglementConfig;
use crate::perceptual::loss::{SharedUattLossEvaluator, UattLossConfig, UattLossWeights};
use crate::solver::model::{SonaModelF64, StereoTrainingPairs, snap_model_fp16};
use crate::solver::pass2_opt::eval::eval_model_pass2_audio;
use crate::solver::pass2_opt::theta::{ParamKind, TIER_QUADS, ThetaLayout};
use crate::solver::pass2_opt::varpro_sync::materialize_tier_view;

use super::super::windows::{HybridCtx, compute_two_scale_schedule};
use super::context::ContrastiveFilmContext;
use super::leverage_anchor::{
    ControlLeverageAnchor, compute_contrastive_stem_profiles_and_weights,
    discover_control_leverage_anchor,
};
use super::multistem_eval::{
    FILM_LANE_STRIDE, MultiStemAudioEvalSpec, MultiStemAudioSlice, MultiStemEvalSpec,
    PerStemFilmState, eval_multistem_audio_losses_only, eval_multistem_film_and_grad,
};
use super::varpro::{MultiStemVarProSpec, refresh_multistem_varpro};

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

pub(super) fn ensure_film_carrier_excitation(model: &mut SonaModelF64, q_opt: usize) {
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

#[inline]
#[must_use]
pub(super) fn fir_l2_energy(model: &SonaModelF64) -> f64 {
    let taps = model.active_fir_taps.min(model.fir_l.len());
    model.fir_l[..taps]
        .iter()
        .zip(&model.fir_r[..taps])
        .map(|(l, r)| l * l + r * r)
        .sum()
}

pub(super) struct Scale1ContrastiveWindow<'a> {
    pub stems: Vec<MultiStemAudioSlice<'a>>,
    pub warmup_win: usize,
    pub actual_win: usize,
    star_loss_owned: Option<SharedUattLossEvaluator>,
    rep_losses_owned: Vec<SharedUattLossEvaluator>,
}

impl<'a> Scale1ContrastiveWindow<'a> {
    #[inline]
    pub(super) fn star_loss(
        &self,
        full_loss: &'a SharedUattLossEvaluator,
    ) -> &SharedUattLossEvaluator {
        self.star_loss_owned.as_ref().unwrap_or(full_loss)
    }

    #[inline]
    pub(super) fn rep_losses(
        &self,
        full_rep_losses: &'a [SharedUattLossEvaluator],
    ) -> &[SharedUattLossEvaluator] {
        if self.star_loss_owned.is_some() {
            &self.rep_losses_owned
        } else {
            full_rep_losses
        }
    }
}

/// Slices `StarCenter` and representative off-center stems to a single representative `Scale-1`
/// `N_fast` window (`<= sched.n_fast`) so `#7` Contrastive `FiLM` stays bounded in `< 5 s` even
/// on `>= 120k`-frame captures.
pub(super) fn build_scale1_contrastive_window<'a>(
    ctx: &HybridCtx<'a>,
    film_ctx: &ContrastiveFilmContext<'a>,
) -> Result<Scale1ContrastiveWindow<'a>, TrainError> {
    let n = ctx.pairs.aligned_len();
    let sched = compute_two_scale_schedule(ctx.config.sample_rate_hz, n, true);
    let n_win = n.min(sched.n_fast.max(64_usize.min(n)));
    let win_start = if n_win < n {
        super::super::super::prescreen::pick_representative_window_start(
            &ctx.pairs.in_l[..n],
            &ctx.pairs.in_r[..n],
            n_win,
        )
    } else {
        0
    };
    let win_end = (win_start + n_win).min(n);
    let actual_win = win_end - win_start;
    let k_rep = film_ctx.rep_stems.len();
    let mut stems = Vec::with_capacity(1 + k_rep);
    stems.push(MultiStemAudioSlice {
        in_l: &ctx.pairs.in_l[win_start..win_end],
        in_r: &ctx.pairs.in_r[win_start..win_end],
        tgt_l: &ctx.pairs.target_l[win_start..win_end],
        tgt_r: &ctx.pairs.target_r[win_start..win_end],
    });
    for st in &film_ctx.rep_stems {
        stems.push(MultiStemAudioSlice {
            in_l: &st.in_l[win_start..win_end],
            in_r: &st.in_r[win_start..win_end],
            tgt_l: &st.tgt_l[win_start..win_end],
            tgt_r: &st.tgt_r[win_start..win_end],
        });
    }

    if win_start == 0 && actual_win == n {
        return Ok(Scale1ContrastiveWindow {
            stems,
            warmup_win: ctx.warmup,
            actual_win,
            star_loss_owned: None,
            rep_losses_owned: Vec::new(),
        });
    }

    let warmup_win = ctx.warmup.min(actual_win / 4);
    let sr = if ctx.config.sample_rate_hz.is_finite() && ctx.config.sample_rate_hz > 0.0 {
        ctx.config.sample_rate_hz
    } else {
        48_000.0
    };
    let loss_cfg = UattLossConfig {
        sample_rate_hz: sr,
        warmup: warmup_win,
        single_input: ctx.config.single_input,
        is_stereo: ctx.config.is_stereo,
        ..UattLossConfig::default()
    };
    let noise_win = ctx
        .noise_pair
        .map(|(nl, nr)| (&nl[win_start..win_end], &nr[win_start..win_end]));
    let star_loss = SharedUattLossEvaluator::from_stereo_pairs_and_repeatability(
        StereoTrainingPairs {
            in_l: stems[0].in_l,
            in_r: stems[0].in_r,
            target_l: stems[0].tgt_l,
            target_r: stems[0].tgt_r,
        },
        noise_win,
        ctx.repeatability,
        loss_cfg.clone(),
    )?;
    let mut rep_losses = Vec::with_capacity(k_rep);
    for st in &stems[1..] {
        rep_losses.push(
            SharedUattLossEvaluator::from_stereo_pairs_and_repeatability(
                StereoTrainingPairs {
                    in_l: st.in_l,
                    in_r: st.in_r,
                    target_l: st.tgt_l,
                    target_r: st.tgt_r,
                },
                None,
                ctx.repeatability,
                loss_cfg.clone(),
            )?,
        );
    }

    Ok(Scale1ContrastiveWindow {
        stems,
        warmup_win,
        actual_win,
        star_loss_owned: Some(star_loss),
        rep_losses_owned: rep_losses,
    })
}

pub(super) struct ContrastiveLoopResult {
    pub film: PerStemFilmState,
    pub rep_div_profiles: Vec<StemDivergenceProfile>,
    #[cfg(test)]
    pub initial_loss_at_max: f64,
    #[cfg(test)]
    pub final_best_loss: f64,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run_contrastive_tier_loop(
    ctx: &HybridCtx<'_>,
    film_ctx: &ContrastiveFilmContext<'_>,
    win: &Scale1ContrastiveWindow<'_>,
    work_model: &mut SonaModelF64,
    tier_seq: &[usize],
    steps_per_tier: usize,
    epochs_run: &mut usize,
    linear_only: bool,
) -> Result<ContrastiveLoopResult, TrainError> {
    let star_loss_eval = win.star_loss(ctx.full_loss);
    let rep_loss_evals = win.rep_losses(&film_ctx.rep_loss_evals);
    let star_weights = UattLossWeights::default();
    let (rep_div_profiles, stem_weights) = compute_contrastive_stem_profiles_and_weights(
        star_loss_eval,
        star_weights,
        &win.stems[1..],
        ctx.config.is_stereo,
    )?;

    let k_rep = film_ctx.rep_stems.len();
    let max_ti = ctx.max_tier.min(3);
    #[cfg(test)]
    let max_q = TIER_QUADS[max_ti];
    let initial_q = TIER_QUADS[tier_seq[0]];
    let mut film = PerStemFilmState::zeros(k_rep, initial_q);
    let total_steps = tier_seq.len() * steps_per_tier;

    work_model.tier_overrides.fill(None);

    #[cfg(test)]
    let initial_loss_at_max = if initial_q == max_q {
        eval_multistem_audio_losses_only(&MultiStemAudioEvalSpec {
            runner: ctx.runner,
            model: work_model,
            film: &film,
            stems: &win.stems,
            star_loss_eval,
            rep_loss_evals,
            stem_weights: &stem_weights,
            q_opt: max_q,
            k_opt: work_model.active_kautz_pairs.min(work_model.kautz.len()),
        })?
        .0
    } else {
        let initial_film_max = PerStemFilmState::zeros(k_rep, max_q);
        eval_multistem_audio_losses_only(&MultiStemAudioEvalSpec {
            runner: ctx.runner,
            model: work_model,
            film: &initial_film_max,
            stems: &win.stems,
            star_loss_eval,
            rep_loss_evals,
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
        super::super::super::prescreen::init_universal_multiscale_core_quads(
            work_model,
            ctx.config.sample_rate_hz,
        );
    }
    ensure_film_carrier_excitation(work_model, initial_q);

    #[cfg(test)]
    let mut final_best_loss = f64::INFINITY;
    let mut global_step = 0_usize;

    for &ti in tier_seq {
        let q_opt = TIER_QUADS[ti];
        let k_opt = work_model.active_kautz_pairs.min(work_model.kautz.len());
        ensure_film_carrier_excitation(work_model, q_opt);
        film.resize_for_quads(q_opt);

        let _ = refresh_multistem_varpro(
            work_model,
            &MultiStemVarProSpec {
                runner: ctx.runner,
                film: &film,
                stems: &win.stems,
                rep_loss_evals,
                star_loss_eval,
                stem_weights: &stem_weights,
                warmup: win.warmup_win,
                tier_idx: ti,
            },
        )?;

        let (tier_start_loss, _) = eval_multistem_audio_losses_only(&MultiStemAudioEvalSpec {
            runner: ctx.runner,
            model: work_model,
            film: &film,
            stems: &win.stems,
            star_loss_eval,
            rep_loss_evals,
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
            work_model,
            ti,
            true,
            true,
            ctx.max_tau,
            ctx.kautz_r_max,
        );
        let (mut theta_vec, bounds) = layout.pack(work_model);
        let scales = layout.coord_scales(win.actual_win);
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
            layout.unpack(&theta_vec, work_model);
            let out = eval_multistem_film_and_grad(&MultiStemEvalSpec {
                runner: ctx.runner,
                model: work_model,
                film: &film,
                stems: &win.stems,
                star_loss_eval,
                rep_loss_evals,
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
            layout.write_grad(work_model, &out.base_grads, &mut g_theta);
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
            layout.unpack(&theta_vec, work_model);

            if (local_step == steps_per_tier / 2 || local_step + 2 == steps_per_tier)
                && refresh_multistem_varpro(
                    work_model,
                    &MultiStemVarProSpec {
                        runner: ctx.runner,
                        film: &film,
                        stems: &win.stems,
                        rep_loss_evals,
                        star_loss_eval,
                        stem_weights: &stem_weights,
                        warmup: win.warmup_win,
                        tier_idx: ti,
                    },
                )?
            {
                (theta_vec, _) = layout.pack(work_model);
                space.encode(&theta_vec, &mut u_vec);
                adam_u.m.fill(0.0);
                adam_u.v.fill(0.0);
                adam_u.step_t = 0;
            }
            global_step += 1;
        }

        let (post_mean, _) = eval_multistem_audio_losses_only(&MultiStemAudioEvalSpec {
            runner: ctx.runner,
            model: work_model,
            film: &film,
            stems: &win.stems,
            star_loss_eval,
            rep_loss_evals,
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
            *work_model = tier_best_model;
            film = tier_best_film;
            #[cfg(test)]
            {
                final_best_loss = tier_best_loss;
            }
        }
    }

    Ok(ContrastiveLoopResult {
        film,
        rep_div_profiles,
        #[cfg(test)]
        initial_loss_at_max,
        #[cfg(test)]
        final_best_loss,
    })
}

fn eval_star_scale1_loss(
    ctx: &HybridCtx<'_>,
    star_win: &MultiStemAudioSlice<'_>,
    star_loss_eval: &SharedUattLossEvaluator,
    model: &SonaModelF64,
    tier_idx: usize,
) -> Result<f64, TrainError> {
    let view = materialize_tier_view(model, tier_idx);
    let q_opt = TIER_QUADS[tier_idx.min(3)];
    let buf = eval_model_pass2_audio(ctx.runner, &view, star_win.in_l, star_win.in_r, q_opt)?;
    let bd = star_loss_eval.eval_and_adjoint(
        &buf.pred_l,
        &buf.pred_r,
        &UattLossWeights::default(),
        None,
        None,
    )?;
    Ok(bd.total)
}

/// Discovered cross-stem divergence profiles and per-stem `FiLM` deltas from lightweight Scale-1
/// `#7` Contrastive `FiLM` pre-pass, consumed by [`finalize_control_leverage_anchor`] after
/// `StarCenter`'s 4-tier Phase 2B finishes.
pub(crate) struct ContrastiveFilmSignals {
    pub rep_div_profiles: Vec<StemDivergenceProfile>,
    pub film: PerStemFilmState,
}

/// Runs lightweight Scale-1 `#7` Contrastive `FiLM` on a scratch clone `film_model` strictly to:
/// 1. Extract cross-stem divergence profiles and `FiLM` control-lane deltas, and
/// 2. Expel knob-varying EQ from static `FIR` (`model.fir_l`/`fir_r` copied when FIR energy drops,
///    plus seeding `CoreQuad` carrier lanes / `w_ro[..][6..12]` ONLY when `film_model` does not
///    degrade `StarCenter`).
///
/// Never copies `SensoryQuad`, `Op-N[Pre]`, `direct_s2_u_gain`, `direct_s2_hp_gain`, or overwrites
/// `tier_overrides`, leaving `StarCenter`'s 4-tier progressive Matryoshka optimization completely
/// unpoisoned.
pub(crate) fn discover_contrastive_signals_and_expel_fir(
    ctx: &HybridCtx<'_>,
    film_ctx: &ContrastiveFilmContext<'_>,
    model: &mut SonaModelF64,
    epochs_run: &mut usize,
    linear_only: bool,
) -> Result<ContrastiveFilmSignals, TrainError> {
    let win = build_scale1_contrastive_window(ctx, film_ctx)?;
    let max_ti = ctx.max_tier.min(3);
    let q_max = TIER_QUADS[max_ti].min(model.core_quads.len());
    let star_loss_eval = win.star_loss(ctx.full_loss);
    let pre_star_loss = eval_star_scale1_loss(ctx, &win.stems[0], star_loss_eval, model, max_ti)?;
    let pre_fir_energy = fir_l2_energy(model);

    let steps = if ctx.fast_mode {
        ctx.config
            .adamw_steps
            .min(ctx.config.max_epochs.max(1).saturating_mul(2))
            .clamp(4, 8)
    } else {
        ctx.config.adamw_steps.clamp(6, 12)
    };

    let mut film_model = model.clone();
    let res = run_contrastive_tier_loop(
        ctx,
        film_ctx,
        &win,
        &mut film_model,
        &[max_ti],
        steps,
        epochs_run,
        linear_only,
    )?;
    snap_model_fp16(&mut film_model);

    let film_star_loss =
        eval_star_scale1_loss(ctx, &win.stems[0], star_loss_eval, &film_model, max_ti)?;
    let post_fir_energy = fir_l2_energy(&film_model);
    let star_strict_improved = film_star_loss.is_finite()
        && (!pre_star_loss.is_finite() || film_star_loss < pre_star_loss * 0.95);
    let fir_expelled = pre_fir_energy > 1.0e-3 && post_fir_energy < 0.5 * pre_fir_energy;
    if fir_expelled || (star_strict_improved && post_fir_energy + 1.0e-12 < pre_fir_energy) {
        model.fir_l = film_model.fir_l;
        model.fir_r = film_model.fir_r;
        for ovr in model.tier_overrides.iter_mut().flatten() {
            ovr.fir_l = film_model.fir_l;
            ovr.fir_r = film_model.fir_r;
        }
    }

    if star_strict_improved {
        model.core_quads[..q_max].copy_from_slice(&film_model.core_quads[..q_max]);
        let rows = (q_max * 4).min(model.w_ro.len());
        for row in 0..rows {
            model.w_ro[row][6..12].copy_from_slice(&film_model.w_ro[row][6..12]);
        }
    }

    Ok(ContrastiveFilmSignals {
        rep_div_profiles: res.rep_div_profiles,
        film: res.film,
    })
}

/// Calibrates the `Arena 0` [`ControlLeverageAnchor`] against `StarCenter`'s converged post-Phase-2B
/// `model` using `#7` Contrastive `FiLM` signals discovered prior to Phase 2B.
#[must_use]
pub(crate) fn finalize_control_leverage_anchor(
    signals: &ContrastiveFilmSignals,
    model: &SonaModelF64,
) -> Option<ControlLeverageAnchor> {
    discover_control_leverage_anchor(&signals.rep_div_profiles, &signals.film, model)
}

#[cfg(test)]
pub(crate) fn discover_contrastive_anchor_and_expel_fir(
    ctx: &HybridCtx<'_>,
    film_ctx: &ContrastiveFilmContext<'_>,
    model: &mut SonaModelF64,
    epochs_run: &mut usize,
    linear_only: bool,
) -> Result<Option<ControlLeverageAnchor>, TrainError> {
    let signals =
        discover_contrastive_signals_and_expel_fir(ctx, film_ctx, model, epochs_run, linear_only)?;
    Ok(finalize_control_leverage_anchor(&signals, model))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::perceptual::loss::SharedUattLossEvaluator;
    use crate::runner::TrainRunner;
    use crate::solver::model::TierReadoutPrefixF64;
    use crate::solver::pass2_opt::hybrid::contrastive_film::context::ContrastiveLossSpec;
    use crate::solver::pass2_opt::{ContrastiveStemPair, ContrastiveStemsSpec, Pass2OptConfig};

    #[test]
    fn test_scale1_window_and_discovery_never_poison_sensory_opn_direct_or_overrides() {
        let runner = TrainRunner::cpu();
        let sr = 48_000.0;
        let n = 16_384_usize;
        let warmup = 64_usize;
        let in_l: Vec<f64> = (0..n)
            .map(|t| {
                let sec = (t as f64) / sr;
                let env = if (t / 2_048) % 2 == 0 { 0.45 } else { 0.12 };
                env * (0.5 * (2.0 * PI * 320.0 * sec).sin()
                    + 0.35 * (2.0 * PI * 1_450.0 * sec + 0.4).cos())
            })
            .collect();
        let in_r = in_l.clone();
        // StarCenter: clean nonlinear saturator; off-center stems vary compression/level strongly.
        let star_tl: Vec<f64> = in_l.iter().map(|&x| (2.5 * x).tanh() * 0.4).collect();
        let rep1_tl: Vec<f64> = in_l.iter().map(|&x| 0.10 * x).collect();
        let rep2_tl: Vec<f64> = in_l.iter().map(|&x| (8.0 * x).tanh() * 0.85).collect();

        let pairs = StereoTrainingPairs {
            in_l: &in_l,
            in_r: &in_r,
            target_l: &star_tl,
            target_r: &star_tl,
        };
        let off_stems = [
            ContrastiveStemPair {
                in_l: &in_l,
                in_r: &in_r,
                target_l: &rep1_tl,
                target_r: &rep1_tl,
            },
            ContrastiveStemPair {
                in_l: &in_l,
                in_r: &in_r,
                target_l: &rep2_tl,
                target_r: &rep2_tl,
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
                single_input: false,
                is_stereo: false,
            },
        )
        .expect("film ctx");
        let full_loss = SharedUattLossEvaluator::from_stereo_pairs_and_repeatability(
            pairs,
            None,
            None,
            UattLossConfig {
                sample_rate_hz: sr,
                warmup,
                single_input: false,
                is_stereo: false,
                ..UattLossConfig::default()
            },
        )
        .expect("full loss");
        let cfg = Pass2OptConfig {
            sample_rate_hz: sr,
            warmup_frames: warmup,
            active_quads: 10,
            max_epochs: 12,
            adamw_steps: 8,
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
            max_tau: 512.0,
            kautz_r_max: 0.99,
            max_tier: 3,
            fast_mode: false,
            progress: None,
        };

        let win = build_scale1_contrastive_window(&ctx, &film_ctx).expect("scale1 window");
        assert_eq!(win.actual_win, 4_096);
        assert!(win.star_loss_owned.is_some());

        let mut model = SonaModelF64::new(sr);
        model.sense_vca_s_slope = -1.25;
        model.sense_vca_w = [0.4, 0.2, 0.0, 0.0];
        model.op_n_pre_gamma_bc = 0.5;
        model.op_n_pre_zoh_hold_depth = 0.75;
        model.op_n_pre_kappa_h = 0.85;
        model.op_n_pre_beta_q = 4.5;
        model.direct_s2_u_gain = [0.33, 0.37];
        model.direct_s2_hp_gain = [0.11, -0.09];
        let sentinel_ovr = TierReadoutPrefixF64 {
            direct_s2_u_gain: [0.42, 0.42],
            ..TierReadoutPrefixF64::default()
        };
        model.tier_overrides[0] = Some(Box::new(sentinel_ovr));

        let mut epochs_run = 0_usize;
        let _anchor = discover_contrastive_anchor_and_expel_fir(
            &ctx,
            &film_ctx,
            &mut model,
            &mut epochs_run,
            false,
        )
        .expect("discovery");

        assert_eq!(model.sense_vca_s_slope, -1.25);
        assert_eq!(model.sense_vca_w, [0.4, 0.2, 0.0, 0.0]);
        assert_eq!(model.op_n_pre_gamma_bc, 0.5);
        assert_eq!(model.op_n_pre_zoh_hold_depth, 0.75);
        assert_eq!(model.op_n_pre_kappa_h, 0.85);
        assert_eq!(model.op_n_pre_beta_q, 4.5);
        assert_eq!(model.direct_s2_u_gain, [0.33, 0.37]);
        assert_eq!(model.direct_s2_hp_gain, [0.11, -0.09]);
        assert_eq!(
            model.tier_overrides[0].as_ref().unwrap().direct_s2_u_gain,
            [0.42, 0.42]
        );
        assert_eq!(epochs_run, 8);
    }
}
