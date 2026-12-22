//! Deterministic `0-ULP` parallel `Lite` (`Stage t = 0`) candidate pool combining
//! Wiener–Hammerstein `pre_spec` (`H_BLA / H_post`) `L_0` / `L_0 -> L_1` warm-starts paired with
//! `H_post` post-clip `[L_4 -> M_4 -> L_5]` + `[16..64]` `1x` `T` reflections, unseeded post-clip
//! candidates, parametric `P > 0` broadband seeds, and `{T, P, Q}` carrier seeds (`ADR-0030`,
//! `REQ-1.6`).

use dnam_vm::Tier;

use crate::error::TrainError;
use crate::perceptual::uatt::{UattEvaluator, UattTierSummary};
use crate::solver::eval::eval_v5_model_forward;
use crate::solver::model::{SonaV5ModelF64, SonaV5StripF64, StereoTrainingPairs};
use crate::solver::varpro::PreweightedVarProContext;
use crate::solver::vector_fit::wh_split::seed_strip_parafac_multibranch;
use crate::solver::vector_fit::{
    ErbSpectrum2048, WienerHammersteinSplitResult, seed_strip_l0_from_pre_spectrum,
    seed_strip_l0_l1_allpass_sections, seed_strip_two_stage_pre_cascade,
};

use super::super::ConstructiveBoosterConfig;
use super::super::seeding::{
    DynamicVarProConfig, seed_broadband_modulatable_strip, seed_linear_svf_strip_from_spectrum,
    seed_model_harmonic_then_dynamic_varpro, seed_strip_at_erb_peak,
};
use super::super::tier_stage::{TierCandidateCtx, optimize_single_tier_candidate_scored};
use super::super::wire_snap::prepare_unfrozen_additive_t_reflections;
use super::TpqHandoffState;

/// Inputs bundled for [`run_lite_candidate_pool`].
pub(in crate::solver::booster) struct LiteCandidatePoolInput<'a> {
    pub base_model: &'a SonaV5ModelF64,
    pub lite_ctx: &'a TierCandidateCtx<'a>,
    pub lite_peaks: &'a [f64; 4],
    pub acoustic_spec: Option<&'a ErbSpectrum2048>,
    pub wh_split: Option<&'a WienerHammersteinSplitResult>,
    pub tpq: &'a TpqHandoffState,
    pub pass1_modal_valid: bool,
    pub zero_direct_tap: bool,
    pub cfg: &'a ConstructiveBoosterConfig,
    pub uatt_eval: &'a UattEvaluator,
}

#[inline]
fn restore_pass1_post_clip_modal(dst: &mut SonaV5StripF64, pass1_strip0: &SonaV5StripF64) {
    dst.stages_l[4] = pass1_strip0.stages_l[4];
    dst.stages_m[4] = pass1_strip0.stages_m[4];
    dst.stages_l[5] = pass1_strip0.stages_l[5];
    dst.post_s3_b_modal = pass1_strip0.post_s3_b_modal;
}

/// Applies `Harmonic-VarPro` (`Atom S`) strictly before series `5x5` `Dynamic-VarPro` (`Atom D`)
/// on `Strip 0`, returning `Some(seeded)` strictly when `Lite` `UattScore` improves after
/// closed-form `VarPro` readout projection (`ADR-0030`, `REQ-1.6`).
fn build_uatt_gated_harmonic_dynamic_cell_seed(
    base_seed: &SonaV5ModelF64,
    ctx: &TierCandidateCtx<'_>,
    uatt_eval: &UattEvaluator,
) -> Option<SonaV5ModelF64> {
    let mut trial = base_seed.clone();
    let dyn_cfg = DynamicVarProConfig {
        sample_rate_hz: ctx.eval_cfg.sample_rate_hz,
        oversample_factor: ctx.eval_cfg.oversample_factor,
        warmup_frames: ctx.warmup,
        is_stereo: ctx.is_stereo,
        has_active_dynamics: !ctx.lock_dynamics_dormant,
        lock_dynamics_dormant: ctx.lock_dynamics_dormant,
    };
    seed_model_harmonic_then_dynamic_varpro(
        &mut trial,
        ctx.dry_l,
        ctx.dry_r,
        ctx.target_l,
        ctx.target_r,
        &dyn_cfg,
    )
    .ok()?;
    let pairs = StereoTrainingPairs {
        in_l: ctx.dry_l,
        in_r: ctx.dry_r,
        target_l: ctx.target_l,
        target_r: ctx.target_r,
    };
    let vp_ctx = PreweightedVarProContext::build(
        pairs,
        ctx.eval_cfg.sample_rate_hz,
        ctx.warmup,
        ctx.ridge_rel.max(1.0e-6),
        ctx.mean_gamma_phase_sq,
        0,
    )
    .ok()?
    .with_lock_g_di_zero(ctx.lock_g_di_zero);
    let mut base_eval = base_seed.clone();
    let mut trial_eval = trial.clone();
    vp_ctx
        .project_readout_exact_cholesky(&mut base_eval, ctx.dry_l, ctx.dry_r, &ctx.eval_cfg)
        .ok()?;
    vp_ctx
        .project_readout_exact_cholesky(&mut trial_eval, ctx.dry_l, ctx.dry_r, &ctx.eval_cfg)
        .ok()?;
    let fb = eval_v5_model_forward(&base_eval, ctx.dry_l, ctx.dry_r, &ctx.eval_cfg).ok()?;
    let ft = eval_v5_model_forward(&trial_eval, ctx.dry_l, ctx.dry_r, &ctx.eval_cfg).ok()?;
    let sb = uatt_eval
        .evaluate(Tier::Lite, &fb.out_l, &fb.out_r, false)
        .ok()?;
    let st = uatt_eval
        .evaluate(Tier::Lite, &ft.out_l, &ft.out_r, false)
        .ok()?;
    (st.composite_score(ctx.is_stereo, false) < sb.composite_score(ctx.is_stereo, false))
        .then_some(trial)
}

/// Evaluates `Lite` (`Stage t = 0`) candidate seeds in deterministic `0-ULP` parallel order.
pub(in crate::solver::booster) fn run_lite_candidate_pool(
    inp: &LiteCandidatePoolInput<'_>,
) -> Result<(SonaV5ModelF64, UattTierSummary), TrainError> {
    let base_model = inp.base_model;
    let lite_ctx = inp.lite_ctx;
    let lite_peaks = inp.lite_peaks;
    let acoustic_spec = inp.acoustic_spec;
    let wh_split = inp.wh_split;
    let tpq = inp.tpq;
    let pass1_modal_valid = inp.pass1_modal_valid;
    let zero_direct_tap = inp.zero_direct_tap;
    let cfg = inp.cfg;
    let uatt_eval = inp.uatt_eval;
    let k_lite = cfg.candidates_per_tier.clamp(1, 4);
    let compact_pool = k_lite <= 2;
    let wh_active = wh_split.is_some_and(|w| w.split_active);
    let has_controls = !base_model.controls.is_empty();

    let add_unseeded_post =
        !compact_pool && !zero_direct_tap && cfg.run_erb_vector_fit && !tpq.has_active_tpq;
    let cross_stem_wh = wh_active && !cfg.anchor_bla_spectra.is_empty();
    let add_broadband_mod =
        has_controls && !zero_direct_tap && cfg.run_erb_vector_fit && !cross_stem_wh;
    let add_pre_broadband_mod =
        !compact_pool && has_controls && !zero_direct_tap && cfg.run_erb_vector_fit && wh_active;
    let add_tpq_carrier = tpq.carrier_strip0_seed.is_some();
    let add_allpass_seed = !compact_pool
        && wh_split.is_some_and(|w| w.split_active && !w.pre_allpass_sections.is_empty());
    let add_parafac_seed = !compact_pool
        && wh_split.is_some_and(|w| {
            w.parafac
                .as_ref()
                .is_some_and(|pf| pf.rank >= 2 || pf.faraday.detected)
        });
    let cell_seed_opt = if (!compact_pool || k_lite >= 2)
        && !zero_direct_tap
        && !tpq.has_active_tpq
        && (!has_controls || !cfg.multi_rhs_stems.is_empty())
    {
        let mut cell_base = base_model.clone();
        seed_strip_at_erb_peak(
            &mut cell_base.strips[0],
            lite_peaks[0],
            0,
            cfg.sample_rate_hz,
            false,
        );
        if pass1_modal_valid {
            restore_pass1_post_clip_modal(&mut cell_base.strips[0], &base_model.strips[0]);
        }
        if let Some(wh) = wh_split.filter(|w| w.split_active) {
            seed_strip_l0_from_pre_spectrum(
                &mut cell_base.strips[0],
                &wh.pre_spec,
                cfg.sample_rate_hz,
                cfg.oversample_factor,
            );
        }
        build_uatt_gated_harmonic_dynamic_cell_seed(&cell_base, lite_ctx, uatt_eval)
    } else {
        None
    };
    let inline_cell_into_slot1 = compact_pool && k_lite >= 2 && cell_seed_opt.is_some();
    let add_cell_seed = !inline_cell_into_slot1 && cell_seed_opt.is_some();

    let idx_unseeded_post = k_lite;
    let idx_broadband = idx_unseeded_post + usize::from(add_unseeded_post);
    let idx_pre_broadband = idx_broadband + usize::from(add_broadband_mod);
    let idx_tpq_carrier = idx_pre_broadband + usize::from(add_pre_broadband_mod);
    let idx_allpass = idx_tpq_carrier + usize::from(add_tpq_carrier);
    let idx_parafac = idx_allpass + usize::from(add_allpass_seed);
    let idx_cell_seed = idx_parafac + usize::from(add_parafac_seed);
    let total_lite = idx_cell_seed + usize::from(add_cell_seed);

    let results =
        crate::runner::parallel::deterministic_map_ordered(total_lite, cfg.parallel, |c_idx| {
            let mut lite_seed = base_model.clone();
            let mut cand_ctx = *lite_ctx;

            if zero_direct_tap
                && c_idx < 2
                && let Some(spec) = acoustic_spec
            {
                seed_linear_svf_strip_from_spectrum(
                    &mut lite_seed.strips[0],
                    spec,
                    c_idx,
                    cfg.sample_rate_hz,
                );
            } else if add_unseeded_post && c_idx == idx_unseeded_post {
                lite_seed.t_reflections.fill(Default::default());
                cand_ctx.opt_acoustic = false;
                cand_ctx.lock_post_clip_tail = false;
                seed_strip_at_erb_peak(
                    &mut lite_seed.strips[0],
                    lite_peaks[1 % lite_peaks.len()],
                    1,
                    cfg.sample_rate_hz,
                    false,
                );
                if let Some(wh) = wh_split.filter(|w| w.split_active) {
                    seed_strip_l0_from_pre_spectrum(
                        &mut lite_seed.strips[0],
                        &wh.pre_spec,
                        cfg.sample_rate_hz,
                        cfg.oversample_factor,
                    );
                }
            } else if add_broadband_mod && c_idx == idx_broadband {
                seed_broadband_modulatable_strip(&mut lite_seed.strips[0], cfg.sample_rate_hz);
                if pass1_modal_valid {
                    restore_pass1_post_clip_modal(&mut lite_seed.strips[0], &base_model.strips[0]);
                }
            } else if add_pre_broadband_mod && c_idx == idx_pre_broadband {
                seed_broadband_modulatable_strip(&mut lite_seed.strips[0], cfg.sample_rate_hz);
                if pass1_modal_valid {
                    restore_pass1_post_clip_modal(&mut lite_seed.strips[0], &base_model.strips[0]);
                }
                if let Some(wh) = wh_split {
                    seed_strip_l0_from_pre_spectrum(
                        &mut lite_seed.strips[0],
                        &wh.pre_spec,
                        cfg.sample_rate_hz,
                        cfg.oversample_factor,
                    );
                }
            } else if add_tpq_carrier
                && c_idx == idx_tpq_carrier
                && let Some(s0) = tpq.carrier_strip0_seed.as_deref()
            {
                let fitted_s0 = lite_seed.strips[0];
                lite_seed.strips[0] = *s0;
                if pass1_modal_valid {
                    restore_pass1_post_clip_modal(&mut lite_seed.strips[0], &fitted_s0);
                }
            } else if add_allpass_seed
                && c_idx == idx_allpass
                && let Some(wh) = wh_split
            {
                seed_strip_at_erb_peak(
                    &mut lite_seed.strips[0],
                    lite_peaks[0],
                    0,
                    cfg.sample_rate_hz,
                    false,
                );
                if pass1_modal_valid {
                    restore_pass1_post_clip_modal(&mut lite_seed.strips[0], &base_model.strips[0]);
                }
                seed_strip_l0_l1_allpass_sections(
                    &mut lite_seed.strips[0],
                    &wh.pre_allpass_sections,
                    cfg.sample_rate_hz,
                    cfg.oversample_factor,
                );
            } else if add_parafac_seed
                && c_idx == idx_parafac
                && let Some(pf) = wh_split.and_then(|w| w.parafac.as_ref())
            {
                seed_strip_at_erb_peak(
                    &mut lite_seed.strips[0],
                    lite_peaks[0],
                    0,
                    cfg.sample_rate_hz,
                    false,
                );
                if pass1_modal_valid {
                    restore_pass1_post_clip_modal(&mut lite_seed.strips[0], &base_model.strips[0]);
                }
                seed_strip_parafac_multibranch(
                    &mut lite_seed.strips[0],
                    pf,
                    cfg.sample_rate_hz,
                    cfg.oversample_factor,
                );
                if pf.bypass_active && !cand_ctx.lock_g_di_zero {
                    lite_seed.g_di_lr = [
                        pf.bypass_gain_est.clamp(-2.0, 2.0),
                        pf.bypass_gain_est.clamp(-2.0, 2.0),
                    ];
                }
            } else if ((add_cell_seed && c_idx == idx_cell_seed)
                || (inline_cell_into_slot1 && c_idx == 1))
                && let Some(seeded) = cell_seed_opt.as_ref()
            {
                lite_seed = seeded.clone();
            } else {
                seed_strip_at_erb_peak(
                    &mut lite_seed.strips[0],
                    lite_peaks[c_idx % lite_peaks.len()],
                    c_idx,
                    cfg.sample_rate_hz,
                    false,
                );
                if pass1_modal_valid {
                    restore_pass1_post_clip_modal(&mut lite_seed.strips[0], &base_model.strips[0]);
                }
                if let Some(wh) = wh_split.filter(|w| w.split_active) {
                    if c_idx == 2 && k_lite >= 3 {
                        seed_strip_two_stage_pre_cascade(
                            &mut lite_seed.strips[0],
                            &wh.pre_spec,
                            cfg.sample_rate_hz,
                            cfg.oversample_factor,
                        );
                    } else if c_idx == 0 {
                        seed_strip_l0_from_pre_spectrum(
                            &mut lite_seed.strips[0],
                            &wh.pre_spec,
                            cfg.sample_rate_hz,
                            cfg.oversample_factor,
                        );
                    } else if c_idx == 1 && pass1_modal_valid {
                        cand_ctx.lock_post_clip_tail = true;
                    }
                }
            }
            if cand_ctx.opt_acoustic {
                prepare_unfrozen_additive_t_reflections(
                    &mut lite_seed,
                    Tier::Lite,
                    lite_ctx.er_pool,
                );
            }
            optimize_single_tier_candidate_scored(lite_seed, &cand_ctx, uatt_eval, None, None)
        })?;

    let mut iter = results.into_iter();
    let (mut best_m, mut best_s, mut best_sc) = iter.next().expect("total_lite >= 1");
    for (m, s, sc) in iter {
        if sc < best_sc {
            best_m = m;
            best_s = s;
            best_sc = sc;
        }
    }
    Ok((best_m, best_s))
}

#[cfg(test)]
mod tests {
    use core::f64::consts::{PI, TAU};

    use dnam_vm::bin::{ControlClampDescriptorWire, DNBN_FLAG_SINGLE_INPUT};
    use zerocopy::FromZeros;

    use crate::losses::fft::Radix2FftPlan;
    use crate::runner::parallel::ParallelRunnerConfig;
    use crate::solver::booster::seeding::apply_post_modal_fit_to_model;
    use crate::solver::booster::wire_snap::set_strip_unity_passthrough;
    use crate::solver::booster::{
        ConstructiveBoosterConfig, find_top_erb_residual_peaks, run_constructive_strip_booster,
        tier_new_t_refl_range, zero_init_additive_tier,
    };
    use crate::solver::eval::{CORE_PDC_LIVE_2X, SonaV5EvalConfig, eval_v5_model_forward};
    use crate::solver::model::SparseErTapF64;
    use crate::solver::vector_fit::{
        BlaStimulusFraming, ErbVectorFitConfig, NUM_ERB_VF_BINS, build_erb_frequency_grid,
        estimate_erb_bla_spectrum_with_framing, fit_acoustic_erb_vector_fit,
    };

    use super::*;
    use crate::solver::booster::tier_stage::optimize_single_tier_candidate;

    fn synth_periodic_odd_multisine(sr: f64, n_per: usize) -> (Vec<f64>, BlaStimulusFraming) {
        let plan = Radix2FftPlan::new(n_per).unwrap();
        let mut excited_bins = Vec::new();
        let mut rng = 0x5EED_2828_CAFE_BEEF_u64;
        let max_k = ((20_000.0 * (n_per as f64) / sr) as usize).min(n_per / 2 - 2);
        let mut odds: Vec<usize> = (3..=max_k).step_by(2).collect();
        for grp in odds.chunks_mut(4) {
            if grp.len() == 4 && grp[0] >= 9 {
                rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                let omit = ((rng >> 33) as usize) % 4;
                for (j, &k) in grp.iter().enumerate() {
                    if j != omit {
                        excited_bins.push(k);
                    }
                }
            } else {
                excited_bins.extend_from_slice(&*grp);
            }
        }
        let mut u_re = vec![0.0_f64; n_per];
        let mut u_im = vec![0.0_f64; n_per];
        let mut sq = 0.0_f64;
        for &k in &excited_bins {
            let f = (k as f64) * sr / (n_per as f64);
            let a = (1.0 + (f / 2_400.0).powi(2)).powf(-0.25);
            sq += a * a;
        }
        let scale = 0.36 * (n_per as f64) / sq.sqrt();
        for &k in &excited_bins {
            let f = (k as f64) * sr / (n_per as f64);
            let a = scale * (1.0 + (f / 2_400.0).powi(2)).powf(-0.25);
            rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            let ph = ((rng >> 11) as f64) / ((1_u64 << 53) as f64) * TAU;
            let (si, co) = ph.sin_cos();
            u_re[k] = a * co;
            u_im[k] = a * si;
            u_re[n_per - k] = a * co;
            u_im[n_per - k] = -a * si;
        }
        plan.ifft_in_place(&mut u_re, &mut u_im);
        let mut two = Vec::with_capacity(2 * n_per);
        two.extend_from_slice(&u_re);
        two.extend_from_slice(&u_re);
        let framing = BlaStimulusFraming {
            period_fft_len: Some(n_per),
            sample_range: Some((n_per, 2 * n_per)),
            excited_bins: Some(excited_bins),
        };
        (two, framing)
    }

    fn apply_svf_biquad(
        sig: &[f64],
        sr: f64,
        fc: f64,
        k: f64,
        cu: f64,
        cbp: f64,
        clp: f64,
    ) -> Vec<f64> {
        let g = (PI * fc / sr).tan();
        let a1 = 1.0 / (1.0 + g * (g + k));
        let a2 = g * a1;
        let a3 = g * a2;
        let (mut s1, mut s2) = (0.0_f64, 0.0_f64);
        sig.iter()
            .map(|&u| {
                let v3 = u - s2;
                let v1 = a1 * s1 + a2 * v3;
                let v2 = s2 + a2 * s1 + a3 * v3;
                s1 = 2.0 * v1 - s1;
                s2 = 2.0 * v2 - s2;
                cu * u + cbp * v1 + clp * v2
            })
            .collect()
    }

    fn apply_4x12_cab(sig: &[f64], sr: f64) -> Vec<f64> {
        let s1 = apply_svf_biquad(sig, sr, 95.0, 0.85, 1.0, -0.85, -1.0);
        let s2 = apply_svf_biquad(&s1, sr, 2_400.0, 0.65, 1.0, 0.55, 0.0);
        apply_svf_biquad(&s2, sr, 4_600.0, 1.15, 0.0, 0.0, 1.0)
    }

    /// Evaluates the isolated post-`S_3` `[L_4 -> M_4 -> L_5]` + `1x` `T` reflection gain in dB
    /// on `Strip 0` (setting pre-clip `L_0..S_3` to unity linear pass-through and zeroing `L_2`
    /// readout cols `0..8`).
    fn eval_post_modal_only_gain_db(model: &SonaV5ModelF64, tier: Tier, f_hz: f64) -> f64 {
        let sr = model.sample_rate_hz;
        let os = model.oversample_factor;
        let mut probe = SonaV5ModelF64::new(sr);
        probe.oversample_factor = os;
        probe.header_flags = DNBN_FLAG_SINGLE_INPUT;
        set_strip_unity_passthrough(&mut probe.strips[0]);
        probe.strips[0].stages_l[4] = model.strips[0].stages_l[4];
        probe.strips[0].stages_m[4] = model.strips[0].stages_m[4];
        probe.strips[0].stages_l[5] = model.strips[0].stages_l[5];
        probe.strips[0].post_s3_b_modal = model.strips[0].post_s3_b_modal;
        probe.strips[0].w_ro_lr = model.strips[0].w_ro_lr;
        for ch in 0..2 {
            probe.strips[0].w_ro_lr[ch][..8].fill(0.0);
        }
        probe.t_reflections.clone_from(&model.t_reflections);
        let mut imp = vec![0.0_f64; 512];
        imp[32] = 1.0;
        let fwd = eval_v5_model_forward(
            &probe,
            &imp,
            &imp,
            &SonaV5EvalConfig {
                tier,
                sample_rate_hz: sr,
                oversample_factor: os,
                ..SonaV5EvalConfig::default()
            },
        )
        .unwrap();
        let w = TAU * f_hz / sr;
        let (mut re, mut im) = (0.0_f64, 0.0_f64);
        for (n, &y) in fwd.out_l.iter().enumerate() {
            let ang = -w * ((n as f64) - 34.0);
            re += y * ang.cos();
            im += y * ang.sin();
        }
        20.0 * (re * re + im * im).max(1.0e-24).sqrt().log10()
    }

    #[test]
    fn test_wh_720hz_pre_hpf_clipper_4x12_cab_wh_split_outperforms_unsplit_bla_post_modal() {
        let sr = 48_000.0;
        let n_per = 2_048;
        let pdc = CORE_PDC_LIVE_2X;
        let (dry, framing) = synth_periodic_odd_multisine(sr, n_per);

        let g = (PI * 720.0 / sr).tan();
        let a1 = 1.0 / (1.0 + g);
        let mut st = 0.0_f64;
        let x_pre: Vec<f64> = dry
            .iter()
            .map(|&u| {
                let v = (u - st) * a1;
                let lp = g * v + st;
                st = g * v + lp;
                u - lp
            })
            .collect();
        let x_clip: Vec<f64> = x_pre
            .iter()
            .map(|&x| (4.2 * x + 0.10).tanh() - 0.10_f64.tanh())
            .collect();
        let wet_phys = apply_4x12_cab(&x_clip, sr);
        let mut target = vec![0.0_f64; dry.len()];
        target[pdc..].copy_from_slice(&wet_phys[..dry.len() - pdc]);

        let cfg_wh = ConstructiveBoosterConfig {
            sample_rate_hz: sr,
            oversample_factor: 2,
            warmup_frames: n_per,
            is_stereo: false,
            run_erb_vector_fit: true,
            lite_lbfgs_steps: 6,
            tier_lbfgs_steps: 0,
            ste_polish_steps: 1,
            candidates_per_tier: 2,
            bla_framing: Some(framing.clone()),
            parallel: ParallelRunnerConfig::with_threads(4),
            ..ConstructiveBoosterConfig::default()
        };
        let res_wh =
            run_constructive_strip_booster(&dry, &dry, &target, &target, &cfg_wh, None).unwrap();
        assert!(res_wh.adjacent_monotone_ok);

        let raw_bla = estimate_erb_bla_spectrum_with_framing(
            &dry[..dry.len() - pdc],
            &dry[..dry.len() - pdc],
            &target[pdc..],
            &target[pdc..],
            sr,
            NUM_ERB_VF_BINS,
            Some(&framing),
        )
        .unwrap();
        let fit_unsplit = fit_acoustic_erb_vector_fit(
            &raw_bla,
            &ErbVectorFitConfig {
                num_modal_biquads: 8,
                max_t_reflections: 16,
                core_oversample_factor: 2,
                core_os_delay_samples: 0.0,
                ..ErbVectorFitConfig::default()
            },
        )
        .unwrap();
        let mut unsplit_base = SonaV5ModelF64::new(sr);
        unsplit_base.oversample_factor = 2;
        unsplit_base.header_flags = DNBN_FLAG_SINGLE_INPUT;
        apply_post_modal_fit_to_model(&mut unsplit_base, &fit_unsplit);
        let unsplit_bass_drop = eval_post_modal_only_gain_db(&unsplit_base, Tier::Lite, 2_000.0)
            - eval_post_modal_only_gain_db(&unsplit_base, Tier::Lite, 140.0);

        let peaks = find_top_erb_residual_peaks(&target, &target, sr, n_per);
        let mut unsplit_cand = unsplit_base.clone();
        seed_strip_at_erb_peak(&mut unsplit_cand.strips[0], peaks[0], 0, sr, false);
        restore_pass1_post_clip_modal(&mut unsplit_cand.strips[0], &unsplit_base.strips[0]);
        let dry_guide = crate::perceptual::loss::build_dry_guide_signal(&dry, &dry, true);
        let uatt_eval = UattEvaluator::new(&dry_guide, &target, &target, sr, 0.0, false).unwrap();
        let unsplit_ctx = TierCandidateCtx {
            locked_base: &unsplit_base,
            lower_cache: None,
            dry_guide: &dry_guide,
            dry_l: &dry,
            dry_r: &dry,
            target_l: &target,
            target_r: &target,
            eval_cfg: SonaV5EvalConfig {
                tier: Tier::Lite,
                sample_rate_hz: sr,
                oversample_factor: 2,
                ..SonaV5EvalConfig::default()
            },
            uatt_live: Some(&uatt_eval),
            uatt_master: Some(&uatt_eval),
            er_pool: &[],
            multi_rhs_stems: &[],
            multi_rhs_locked_lower: &[],
            warmup: n_per,
            is_stereo: false,
            opt_acoustic: false,
            lock_g_di_zero: false,
            lock_dynamics_dormant: false,
            lock_post_clip_tail: true,
            min_svf_k: 0.05,
            lbfgs_steps: 6,
            ste_polish_steps: 1,
            ridge_rel: 1.0e-6,
            mean_gamma_phase_sq: 0.95,
        };
        let (_, unsplit_sum) =
            optimize_single_tier_candidate(unsplit_cand, &unsplit_ctx, &uatt_eval, None, None)
                .unwrap();

        let wh_score = res_wh.tier_summaries[3].composite_score(false, false);
        let wh_lite_score = res_wh.tier_summaries[0].composite_score(false, false);
        let unsplit_score = unsplit_sum.composite_score(false, false);
        assert!(
            wh_lite_score < unsplit_score && wh_score < unsplit_score * 0.85,
            "WH split (Lite={wh_lite_score:.4}, Ultra={wh_score:.4}) must beat unsplit-BLA post-modal seed ({unsplit_score:.4})"
        );

        let wh_post_bass_drop = eval_post_modal_only_gain_db(&res_wh.model, Tier::Lite, 2_000.0)
            - eval_post_modal_only_gain_db(&res_wh.model, Tier::Lite, 140.0);
        assert!(
            wh_post_bass_drop < unsplit_bass_drop - 5.0,
            "WH post-clip [L_4 -> M_4 -> L_5] bass drop ({wh_post_bass_drop:.2} dB) must exclude 720 Hz pre-HPF vs unsplit BLA ({unsplit_bass_drop:.2} dB)"
        );
    }

    #[test]
    fn test_unfrozen_upper_tier_t_reflections_refine_post_clip_acoustic_delta() {
        let sr = 48_000.0;
        let n = 1_024;
        let dry: Vec<f64> = (0..n)
            .map(|i| {
                let t = (i as f64) / sr;
                0.35 * (TAU * 180.0 * t).sin()
                    + 0.28 * (TAU * 710.0 * t).cos()
                    + 0.22 * (TAU * 2_300.0 * t).sin()
            })
            .collect();
        let clipped: Vec<f64> = dry.iter().map(|&x| (3.2 * x).tanh()).collect();
        let mut target = vec![0.0_f64; n];
        for i in 2..n {
            target[i] = clipped[i - 2] + if i >= 42 { 0.32 * clipped[i - 42] } else { 0.0 };
        }

        let mut locked_lite = SonaV5ModelF64::new(sr);
        locked_lite.oversample_factor = 1;
        locked_lite.header_flags = DNBN_FLAG_SINGLE_INPUT;
        seed_strip_at_erb_peak(&mut locked_lite.strips[0], 710.0, 0, sr, false);
        for l in 0..4 {
            locked_lite.strips[0].w_ro_lr[0][16 + l] = 0.25;
            locked_lite.strips[0].w_ro_lr[1][16 + l] = 0.25;
        }
        let mut er_pool = vec![SparseErTapF64::default(); 32];
        er_pool[16] = SparseErTapF64 {
            delay_samples_48k: 40.0,
            gain_l: 0.25,
            gain_r: 0.25,
            damp_log2_fc_hz: 0.0,
        };

        let dry_guide = crate::perceptual::loss::build_dry_guide_signal(&dry, &dry, true);
        let uatt_eval =
            UattEvaluator::new(&dry_guide, &target, &target, sr, 64.0 / sr, false).unwrap();
        let mut full_cand = locked_lite.clone();
        zero_init_additive_tier(&mut full_cand, Tier::Full);
        prepare_unfrozen_additive_t_reflections(&mut full_cand, Tier::Full, &er_pool);
        assert_eq!(full_cand.t_reflections[16].gain_l, 0.0);
        assert_eq!(full_cand.t_reflections[16].delay_samples_48k, 40.0);
        seed_strip_at_erb_peak(&mut full_cand.strips[1], 1_400.0, 1, sr, true);
        let full_ctx = TierCandidateCtx {
            locked_base: &locked_lite,
            lower_cache: None,
            dry_guide: &dry_guide,
            dry_l: &dry,
            dry_r: &dry,
            target_l: &target,
            target_r: &target,
            eval_cfg: SonaV5EvalConfig {
                tier: Tier::Full,
                sample_rate_hz: sr,
                oversample_factor: 1,
                ..SonaV5EvalConfig::default()
            },
            uatt_live: None,
            uatt_master: None,
            er_pool: &er_pool,
            multi_rhs_stems: &[],
            multi_rhs_locked_lower: &[],
            warmup: 64,
            is_stereo: false,
            opt_acoustic: true,
            lock_g_di_zero: false,
            lock_dynamics_dormant: false,
            lock_post_clip_tail: false,
            min_svf_k: 0.05,
            lbfgs_steps: 6,
            ste_polish_steps: 0,
            ridge_rel: 1.0e-6,
            mean_gamma_phase_sq: 0.95,
        };
        let (full_unfrozen, _) =
            optimize_single_tier_candidate(full_cand, &full_ctx, &uatt_eval, None, None).unwrap();
        assert_eq!(
            full_unfrozen.t_reflections[..16],
            locked_lite.t_reflections[..16]
        );
        assert!(
            tier_new_t_refl_range(Tier::Full)
                .any(|r| full_unfrozen.t_reflections[r].gain_l.abs() > 1.0e-4),
            "expected Full unfrozen T_refl[16..32] to refine additive reflection delta"
        );
    }

    #[test]
    fn test_cross_stem_anchor_spectra_keep_movable_fmv_notch_out_of_static_post_modal() {
        let sr = 48_000.0;
        let n = 2_048;
        let pdc = CORE_PDC_LIVE_2X;
        let dry: Vec<f64> = (0..n)
            .map(|i| {
                let t = (i as f64) / sr;
                let fade = if i + 256 < n { 1.0 } else { 0.0 };
                fade * (0.25 * (TAU * 160.0 * t).sin()
                    + 0.30 * (TAU * 680.0 * t).cos()
                    + 0.25 * (TAU * 2_200.0 * t).sin())
            })
            .collect();

        let s_notch_star = apply_svf_biquad(&dry, sr, 680.0, 0.80, 1.0, -0.64, 0.0);
        let s_clip: Vec<f64> = s_notch_star.iter().map(|&x| (1.6 * x).tanh()).collect();
        let wet_star_phys = apply_4x12_cab(&s_clip, sr);
        let mut target = vec![0.0_f64; n];
        target[pdc..].copy_from_slice(&wet_star_phys[..n - pdc]);

        let freqs = build_erb_frequency_grid(sr, 512);
        let eval_biquad_c = |f_hz: f64, fc: f64, k: f64, cu: f64, cbp: f64, clp: f64| -> [f64; 2] {
            let g = (PI * fc / sr).tan();
            let g2 = g * g;
            let s_im = (PI * f_hz / sr).tan();
            let den = [g2 - s_im * s_im, k * g * s_im];
            let d2 = (den[0] * den[0] + den[1] * den[1]).max(1.0e-24);
            let bp = [(g * s_im * den[1]) / d2, (g * s_im * den[0]) / d2];
            let lp = [(g2 * den[0]) / d2, (-g2 * den[1]) / d2];
            [cu + cbp * bp[0] + clp * lp[0], cbp * bp[1] + clp * lp[1]]
        };
        let cmul =
            |a: [f64; 2], b: [f64; 2]| [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]];
        let cab_c = |f: f64| {
            cmul(
                cmul(
                    eval_biquad_c(f, 95.0, 0.85, 1.0, -0.85, -1.0),
                    eval_biquad_c(f, 2_400.0, 0.65, 1.0, 0.55, 0.0),
                ),
                eval_biquad_c(f, 4_600.0, 1.15, 0.0, 0.0, 1.0),
            )
        };
        let mk_spec = |fc_n: f64, cbp_n: f64| ErbSpectrum2048 {
            sample_rate_hz: sr,
            freqs_hz: freqs.clone(),
            h_l: freqs
                .iter()
                .map(|&f| cmul(eval_biquad_c(f, fc_n, 0.80, 1.0, cbp_n, 0.0), cab_c(f)))
                .collect(),
            h_r: freqs
                .iter()
                .map(|&f| cmul(eval_biquad_c(f, fc_n, 0.80, 1.0, cbp_n, 0.0), cab_c(f)))
                .collect(),
            weights: vec![1.0; freqs.len()],
            ir_l: Vec::new(),
            ir_r: Vec::new(),
        };
        let star_spec = mk_spec(680.0, -0.64);
        let anchors = vec![mk_spec(680.0, -0.05), mk_spec(420.0, -0.68)];

        let cfg = ConstructiveBoosterConfig {
            sample_rate_hz: sr,
            oversample_factor: 2,
            warmup_frames: 64,
            is_stereo: false,
            run_erb_vector_fit: true,
            lite_lbfgs_steps: 4,
            tier_lbfgs_steps: 2,
            ste_polish_steps: 0,
            candidates_per_tier: 2,
            precomputed_bla_spec: Some(star_spec),
            anchor_bla_spectra: anchors,
            controls: vec![ControlClampDescriptorWire::new_zeroed()],
            parallel: ParallelRunnerConfig::with_threads(2),
            ..ConstructiveBoosterConfig::default()
        };
        let res = run_constructive_strip_booster(&dry, &dry, &target, &target, &cfg, None).unwrap();
        assert!(res.adjacent_monotone_ok);

        let post_680 = eval_post_modal_only_gain_db(&res.model, Tier::Lite, 680.0);
        let post_1200 = eval_post_modal_only_gain_db(&res.model, Tier::Lite, 1_200.0);
        assert!(
            (post_680 - post_1200).abs() < 3.0,
            "Static Strip 0 [L_4 -> M_4 -> L_5] must not bake in ReferencePivot's -14 dB 680 Hz FMV notch: 680Hz={post_680:.2} dB vs 1200Hz={post_1200:.2} dB"
        );
    }
}
