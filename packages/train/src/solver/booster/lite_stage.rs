//! Shared Stage `t = 0` (`Lite` / `Arena 0`) constructive bootstrap shared by both
//! [`super::run_constructive_strip_booster`] and the unified multi-stem Matryoshka circuit-board
//! solver (`ADR-0030`, `REQ-5.6`).

use dnam_vm::Tier;
use dnam_vm::bin::{DNBN_FLAG_SINGLE_INPUT, DNBN_FLAG_STEREO_OUT};

use crate::error::TrainError;
use crate::perceptual::loss::build_dry_guide_signal;
use crate::perceptual::uatt::{UattEvaluator, UattTierSummary};
use crate::solver::eval::{SonaV5EvalConfig, eval_v5_model_forward};
use crate::solver::model::{SonaV5ModelF64, SparseErTapF64, StereoTrainingPairs};
use crate::solver::varpro::{SonaV5BasisMatrix, extract_v5_basis_matrix_1x};
use crate::solver::vector_fit::ErbSpectrum2048;

use super::ConstructiveBoosterConfig;
use super::seeding::{
    apply_post_modal_fit_to_model, build_aligned_master4x_uatt_evaluator,
    find_top_erb_residual_peaks, spec_has_narrowband_resonance, stimulus_has_dynamic_level_spread,
};
use super::tier_stage::TierCandidateCtx;
use super::tpq_handoff::{
    LiteCandidatePoolInput, TpqHandoffState, apply_and_refine_initial_physics_seed,
    fit_deconvolved_post_modal_over_active_tpq, run_lite_candidate_pool,
    run_pass1_non_tpq_acoustic_bootstrap,
};
use super::wire_snap::{snap_tier_to_exact_wire, zero_init_additive_tier};

/// Locked `Arena 0` (`Lite`) model, cached `Phi_0` basis, Pass-1 acoustic/TPQ state, and
/// prebuilt `Live 2x` / `Master 4x` `UATT` evaluators shared across `t = 1..3`.
pub(crate) struct BoosterLiteStageOutput {
    pub cur_model: SonaV5ModelF64,
    pub sum_lite: UattTierSummary,
    pub phi0_locked: SonaV5BasisMatrix,
    pub phi0_cache_bytes: usize,
    pub dry_guide: Vec<f64>,
    pub uatt_eval: UattEvaluator,
    pub uatt_master: Option<UattEvaluator>,
    pub acoustic_spec: Option<ErbSpectrum2048>,
    pub er_pool: Vec<SparseErTapF64>,
    pub tpq_handoff: TpqHandoffState,
    pub pass1_modal_valid: bool,
    pub pass1_is_pure_lti: bool,
    pub lite_used_unity_g0: bool,
    pub pss_period_frames: Option<usize>,
    pub eff_lock_dynamics: bool,
}

/// Executes Pass-0 `{T, P, Q}` handoff, Pass-1 ERB Vector Fitting + Wiener–Hammerstein split,
/// and Stage `t = 0` (`Lite` / `Arena 0`) constructive candidate pool, locking `Arena 0` (`0-ULP`).
pub(crate) fn run_booster_lite_stage(
    dl: &[f64],
    dr: &[f64],
    tl: &[f64],
    tr: &[f64],
    cfg: &ConstructiveBoosterConfig,
) -> Result<BoosterLiteStageOutput, TrainError> {
    let n = dl.len().min(dr.len()).min(tl.len()).min(tr.len());
    let single_input = dl == dr;
    let dry_guide = build_dry_guide_signal(dl, dr, single_input);
    let uatt_eval = UattEvaluator::new(&dry_guide, tl, tr, cfg.sample_rate_hz, 0.0, cfg.is_stereo)?;
    let uatt_master = build_aligned_master4x_uatt_evaluator(
        &dry_guide,
        tl,
        tr,
        cfg.sample_rate_hz,
        cfg.oversample_factor,
        cfg.is_stereo,
    )?;

    let mut model = SonaV5ModelF64::new(cfg.sample_rate_hz);
    model.oversample_factor = cfg.oversample_factor;
    model.controls.clone_from(&cfg.controls);
    model.header_flags = if cfg.is_stereo {
        DNBN_FLAG_STEREO_OUT
    } else {
        0
    } | if single_input {
        DNBN_FLAG_SINGLE_INPUT
    } else {
        0
    };

    let full_pairs = StereoTrainingPairs {
        in_l: dl,
        in_r: dr,
        target_l: tl,
        target_r: tr,
    };
    let tpq_handoff = apply_and_refine_initial_physics_seed(&mut model, full_pairs, cfg)?;

    let mut acoustic_spec: Option<ErbSpectrum2048> = None;
    let mut wh_split = None;
    let mut er_pool: Vec<SparseErTapF64> = Vec::new();
    let mut pass1_fit_opt = None;
    let mut pass1_modal_valid = false;
    let mut pass1_is_pure_lti = false;
    if cfg.run_erb_vector_fit && tpq_handoff.has_active_tpq {
        let deconv = fit_deconvolved_post_modal_over_active_tpq(
            &mut model,
            &tpq_handoff,
            full_pairs,
            cfg,
            &uatt_eval,
        )?;
        acoustic_spec = deconv.acoustic_spec;
        er_pool = deconv.er_pool;
        pass1_fit_opt = deconv.fit_opt;
        pass1_modal_valid = deconv.modal_valid;
        for t in [Tier::Full, Tier::Pro, Tier::Ultra] {
            zero_init_additive_tier(&mut model, t);
        }
    } else if cfg.run_erb_vector_fit {
        let p1 = run_pass1_non_tpq_acoustic_bootstrap(
            &mut model,
            &tpq_handoff,
            full_pairs,
            cfg,
            &uatt_eval,
        )?;
        acoustic_spec = p1.acoustic_spec;
        wh_split = p1.wh_split;
        er_pool = p1.er_pool;
        pass1_fit_opt = p1.fit_opt;
        pass1_modal_valid = p1.modal_valid;
        pass1_is_pure_lti = p1.is_pure_lti;
    }

    let pass1_lite_acoustic = model.clone();
    let pss_period_frames = cfg.bla_framing.as_ref().and_then(|framing| {
        let np = framing.period_fft_len?;
        let settled_full_slice = framing.sample_range.is_none_or(|(s, e)| s == 0 && e == n);
        (settled_full_slice
            && np >= crate::solver::eval::PSS_MIN_PERIOD_FRAMES
            && n >= np
            && n.is_multiple_of(np)
            && crate::solver::eval::pss::inputs_are_periodic(dl, dr, np))
        .then_some(np)
    });

    let eff_lock_dynamics = cfg.lock_dynamics_dormant
        || (cfg.multi_rhs_stems.is_empty()
            && !stimulus_has_dynamic_level_spread(
                &dry_guide,
                cfg.warmup_frames,
                cfg.sample_rate_hz,
            ));

    let eval_lite_cfg = SonaV5EvalConfig {
        tier: Tier::Lite,
        sample_rate_hz: cfg.sample_rate_hz,
        oversample_factor: cfg.oversample_factor,
        pss_period_frames,
        ..SonaV5EvalConfig::default()
    };
    let mut lite_used_unity_g0 = false;
    let (cur_model, sum_lite) = if pass1_is_pure_lti {
        let mut ac_lite = pass1_lite_acoustic;
        for t in [Tier::Full, Tier::Pro, Tier::Ultra] {
            zero_init_additive_tier(&mut ac_lite, t);
        }
        if let Some(ref fit) = pass1_fit_opt {
            apply_post_modal_fit_to_model(&mut ac_lite, fit);
            for t in [Tier::Full, Tier::Pro, Tier::Ultra] {
                zero_init_additive_tier(&mut ac_lite, t);
            }
        }
        snap_tier_to_exact_wire(&mut ac_lite, Tier::Lite)?;
        let fwd_ac0 = eval_v5_model_forward(&ac_lite, dl, dr, &eval_lite_cfg)?;
        let sum_ac0 = uatt_eval.evaluate(Tier::Lite, &fwd_ac0.out_l, &fwd_ac0.out_r, false)?;
        lite_used_unity_g0 = true;
        (ac_lite, sum_ac0)
    } else {
        let lite_peaks = find_top_erb_residual_peaks(tl, tr, cfg.sample_rate_hz, cfg.warmup_frames);
        let lite_min_svf_k = if !model.controls.is_empty()
            && !acoustic_spec
                .as_ref()
                .is_some_and(spec_has_narrowband_resonance)
        {
            0.35
        } else {
            0.05
        };
        let lite_ctx = TierCandidateCtx {
            locked_base: &model,
            lower_cache: None,
            dry_guide: &dry_guide,
            dry_l: dl,
            dry_r: dr,
            target_l: tl,
            target_r: tr,
            eval_cfg: eval_lite_cfg,
            uatt_live: Some(&uatt_eval),
            uatt_master: uatt_master.as_ref(),
            er_pool: &er_pool,
            multi_rhs_stems: &cfg.multi_rhs_stems,
            multi_rhs_locked_lower: &[],
            warmup: cfg.warmup_frames,
            is_stereo: cfg.is_stereo,
            opt_acoustic: cfg.run_erb_vector_fit
                && pass1_modal_valid
                && !tpq_handoff.has_active_op_t,
            lock_g_di_zero: cfg.lock_g_di_zero,
            lock_dynamics_dormant: eff_lock_dynamics,
            lock_post_clip_tail: !cfg.anchor_bla_spectra.is_empty() && pass1_modal_valid,
            min_svf_k: lite_min_svf_k,
            lbfgs_steps: cfg.lite_lbfgs_steps,
            ste_polish_steps: cfg.ste_polish_steps,
            ridge_rel: cfg.ridge_rel,
            mean_gamma_phase_sq: cfg.mean_gamma_phase_sq,
        };
        let zero_direct_tap = cfg.run_erb_vector_fit && !pass1_modal_valid;
        let (mut best_m, mut best_s) = run_lite_candidate_pool(&LiteCandidatePoolInput {
            base_model: &model,
            lite_ctx: &lite_ctx,
            lite_peaks: &lite_peaks,
            acoustic_spec: acoustic_spec.as_ref(),
            wh_split: wh_split.as_ref(),
            tpq: &tpq_handoff,
            pass1_modal_valid,
            zero_direct_tap,
            cfg,
            uatt_eval: &uatt_eval,
        })?;
        let wh_is_active = wh_split.as_ref().is_some_and(|w| w.split_active);
        if model.controls.is_empty()
            && !tpq_handoff.has_active_tpq
            && !wh_is_active
            && cfg.run_erb_vector_fit
            && pass1_modal_valid
        {
            let mut ac_lite = pass1_lite_acoustic;
            if let Some(ref fit) = pass1_fit_opt {
                apply_post_modal_fit_to_model(&mut ac_lite, fit);
            }
            for t in [Tier::Full, Tier::Pro, Tier::Ultra] {
                zero_init_additive_tier(&mut ac_lite, t);
            }
            snap_tier_to_exact_wire(&mut ac_lite, Tier::Lite)?;
            let fwd_ac0 = eval_v5_model_forward(&ac_lite, dl, dr, &eval_lite_cfg)?;
            let sum_ac0 = uatt_eval.evaluate(Tier::Lite, &fwd_ac0.out_l, &fwd_ac0.out_r, false)?;
            if sum_ac0.composite_score(cfg.is_stereo, false)
                < best_s.composite_score(cfg.is_stereo, false)
            {
                best_m = ac_lite;
                best_s = sum_ac0;
                lite_used_unity_g0 = true;
            }
        }
        (best_m, best_s)
    };

    let phi0_locked = extract_v5_basis_matrix_1x(&cur_model, dl, dr, &eval_lite_cfg)?;
    let phi0_cache_bytes = phi0_locked.f32_cache_bytes();

    Ok(BoosterLiteStageOutput {
        cur_model,
        sum_lite,
        phi0_locked,
        phi0_cache_bytes,
        dry_guide,
        uatt_eval,
        uatt_master,
        acoustic_spec,
        er_pool,
        tpq_handoff,
        pass1_modal_valid,
        pass1_is_pure_lti,
        lite_used_unity_g0,
        pss_period_frames,
        eff_lock_dynamics,
    })
}
