//! Stage A `{T, P, Q}` physics seed handoff and deconvolved `Strip 0` post-clip
//! `[L_4 -> M_4 -> L_5]` + `[16..64]` `1x` `T` reflection Pass-1 fitting over active pooled
//! operators for [`super::run_constructive_strip_booster`] (`ADR-0030`, `REQ-1.6`, `REQ-1.9`,
//! `ref[train.pipeline.physics-probe]`, `ref[train.pipeline.backbone-trajectory-opt]`).

mod lite_pool;

use dnam_kernels::OS_RATE_THRESH_192K_352K8_HZ;
use dnam_vm::Tier;
use dnam_vm::bin::STRIP_POST_S3_MODAL_BIQUADS;

pub(super) use lite_pool::{LiteCandidatePoolInput, run_lite_candidate_pool};

use crate::error::TrainError;
use crate::perceptual::uatt::UattEvaluator;
use crate::solver::eval::{
    CORE_PDC_BYPASS_1X, CORE_PDC_LIVE_2X, PooledPParamsF64, SonaV5EvalConfig, eval_v5_model_forward,
};
use crate::solver::model::{SonaV5ModelF64, SonaV5StripF64, SparseErTapF64, StereoTrainingPairs};
use crate::solver::pooled::{
    PooledRefineConfig, PooledTpqMask, has_wet_op_t_output, pack_pooled_tpq_params,
    refine_pooled_tpq_coordinates,
};
use crate::solver::varpro::{
    VarProConfig, extract_v5_basis_matrix_1x, solve_alternating_monic_varpro,
};
use crate::solver::vector_fit::{
    ErbSpectrum2048, ErbVectorFitConfig, ErbVectorFitResult, NUM_ERB_VF_BINS,
    WienerHammersteinSplitResult, estimate_erb_bla_spectrum_with_framing,
    fit_acoustic_erb_vector_fit,
};

use super::ConstructiveBoosterConfig;
use super::seeding::{
    Pass1AcousticSeedInput, apply_post_modal_fit_for_model, seed_broadband_modulatable_strip,
    seed_pass1_acoustic_spectrum_and_model, seed_strip_staggered_m_and_d,
};
use super::wire_snap::{
    set_strip_unity_passthrough, snap_tier_to_exact_wire, zero_init_additive_tier,
};

/// Active `{T, P, Q}` handoff metadata produced by [`apply_and_refine_initial_physics_seed`].
#[derive(Clone, Debug, Default)]
pub(crate) struct TpqHandoffState {
    pub has_active_tpq: bool,
    pub suppress_unexcited_wh_split: bool,
    pub has_active_op_t: bool,
    pub carrier_strip0_seed: Option<Box<SonaV5StripF64>>,
}

/// Result of [`fit_deconvolved_post_modal_over_active_tpq`].
pub(super) struct DeconvolvedPostModalFit {
    pub acoustic_spec: Option<ErbSpectrum2048>,
    pub er_pool: Vec<SparseErTapF64>,
    pub fit_opt: Option<ErbVectorFitResult>,
    pub modal_valid: bool,
}

/// Copies `{T, P, Q}` fields (`pooled_p`, `pooled_q`, `temporal_route`, `transport_quads`)
/// from `cfg.initial_physics_seed` onto `model` and runs continuous `{T, P, Q}` coordinate
/// refinement (`refine_pooled_tpq_coordinates`) when any pooled coordinate is unlocked.
pub(super) fn apply_and_refine_initial_physics_seed(
    model: &mut SonaV5ModelF64,
    pairs: StereoTrainingPairs<'_>,
    cfg: &ConstructiveBoosterConfig,
) -> Result<TpqHandoffState, TrainError> {
    let Some(seed) = cfg.initial_physics_seed.as_deref() else {
        return Ok(TpqHandoffState::default());
    };
    model.pooled_p = seed.pooled_p;
    model.pooled_q = seed.pooled_q;
    model.temporal_route = seed.temporal_route;
    model.transport_quads.clone_from(&seed.transport_quads);
    if seed.g_di_lr.iter().any(|&g| g.abs() > 1.0e-9) {
        model.g_di_lr = seed.g_di_lr;
    }

    let m_core = if model.oversample_factor >= 2
        && (model.sample_rate_hz as f32) <= OS_RATE_THRESH_192K_352K8_HZ
    {
        2_usize
    } else {
        1_usize
    };
    let p_active =
        PooledPParamsF64::from_model(&model.pooled_p, model.sample_rate_hz, m_core).active;
    let q_active = model.pooled_q.pre_mix > 1.0e-4 || model.pooled_q.post_mix > 1.0e-4;
    let op_t_active = model.transport_quads.iter().any(has_wet_op_t_output)
        || model.is_temporal_crossbar_coupled();

    if !p_active && !q_active && !op_t_active {
        return Ok(TpqHandoffState::default());
    }

    let has_mod_op_t = model.transport_quads.iter().any(|q| {
        q.lfo_rate_hz > 1.0e-4 && q.lfo_depths.iter().any(|&d| d > 1.0e-4)
            || q.ramp_rate_hz.abs() > 1.0e-4 && q.ramp_spans_samples.iter().any(|&s| s > 1.0e-4)
    });
    let has_carrier_p = p_active
        && model
            .pooled_p
            .carrier_basis_w
            .iter()
            .flatten()
            .any(|&w| w.abs() > 1.0e-4);

    if has_carrier_p {
        seed_carrier_coupled_strip0(&mut model.strips[0], &seed.strips[0], model.sample_rate_hz);
    } else {
        set_strip_unity_passthrough(&mut model.strips[0]);
    }

    let eval_cfg = SonaV5EvalConfig {
        tier: Tier::Lite,
        sample_rate_hz: cfg.sample_rate_hz,
        oversample_factor: cfg.oversample_factor,
        ..SonaV5EvalConfig::default()
    };
    let vp_cfg = VarProConfig {
        warmup_frames: cfg.warmup_frames,
        ridge_rel: cfg.ridge_rel.max(1.0e-6),
        mean_gamma_phase_sq: cfg.mean_gamma_phase_sq,
        alternating_rounds: 1,
        gauss_seidel_polish: true,
        unlock_from_col: 0,
        lock_g_di_zero: cfg.lock_g_di_zero,
    };
    let phi_init = extract_v5_basis_matrix_1x(model, pairs.in_l, pairs.in_r, &eval_cfg)?;
    let _ = solve_alternating_monic_varpro(model, &phi_init, pairs, &eval_cfg, &vp_cfg, false)?;

    let n = pairs.aligned_len();
    let mask = PooledTpqMask::from_model(model, Tier::Lite, cfg.is_stereo, n);
    if !pack_pooled_tpq_params(model, mask).0.is_empty() {
        let refine_cfg = PooledRefineConfig {
            tier: Tier::Lite,
            is_stereo: cfg.is_stereo,
            warmup_frames: cfg.warmup_frames,
            ridge_rel: cfg.ridge_rel.max(1.0e-6),
            mean_gamma_phase_sq: cfg.mean_gamma_phase_sq,
            finite_step_rounds: 2,
            lbfgs_steps: cfg.lite_lbfgs_steps.clamp(8, 28),
            project_readout_varpro: true,
        };
        let _ = refine_pooled_tpq_coordinates(model, pairs, &eval_cfg, &refine_cfg)?;
        let phi_post = extract_v5_basis_matrix_1x(model, pairs.in_l, pairs.in_r, &eval_cfg)?;
        let _ = solve_alternating_monic_varpro(model, &phi_post, pairs, &eval_cfg, &vp_cfg, false)?;
    }

    Ok(TpqHandoffState {
        has_active_tpq: true,
        suppress_unexcited_wh_split: p_active || q_active || has_mod_op_t,
        has_active_op_t: op_t_active,
        carrier_strip0_seed: Some(Box::new(model.strips[0])),
    })
}

/// Fits a deconvolved residual `Strip 0` `[L_4 -> M_4 -> L_5]` + `[16]` `1x` `T` reflection slice
/// on `(tpq_core_out -> target)` when `{T, P, Q}` is active, accepting the acoustic seed strictly
/// when it improves `UATT` composite fidelity over identity post-`S_3` modal stages (avoiding ZOH
/// delay or `Op-T` echo double-counting).
pub(super) fn fit_deconvolved_post_modal_over_active_tpq(
    model: &mut SonaV5ModelF64,
    tpq: &TpqHandoffState,
    pairs: StereoTrainingPairs<'_>,
    cfg: &ConstructiveBoosterConfig,
    uatt_eval: &UattEvaluator,
) -> Result<DeconvolvedPostModalFit, TrainError> {
    let eval_cfg = SonaV5EvalConfig {
        tier: Tier::Lite,
        sample_rate_hz: cfg.sample_rate_hz,
        oversample_factor: cfg.oversample_factor,
        ..SonaV5EvalConfig::default()
    };
    let mut base_probe = model.clone();
    if let Some(s0) = tpq.carrier_strip0_seed.as_deref() {
        base_probe.strips[0] = *s0;
    } else {
        set_strip_unity_passthrough(&mut base_probe.strips[0]);
    }
    snap_tier_to_exact_wire(&mut base_probe, Tier::Lite)?;
    let fwd_id = eval_v5_model_forward(&base_probe, pairs.in_l, pairs.in_r, &eval_cfg)?;
    let sum_id = uatt_eval.evaluate(Tier::Lite, &fwd_id.out_l, &fwd_id.out_r, false)?;

    let mut unit_tpq = model.clone();
    set_strip_unity_passthrough(&mut unit_tpq.strips[0]);
    unit_tpq.g_di_lr = [0.0, 0.0];
    let fwd_unit = eval_v5_model_forward(&unit_tpq, pairs.in_l, pairs.in_r, &eval_cfg)?;
    let res_spec = estimate_erb_bla_spectrum_with_framing(
        &fwd_unit.out_l,
        &fwd_unit.out_r,
        pairs.target_l,
        pairs.target_r,
        cfg.sample_rate_hz,
        NUM_ERB_VF_BINS,
        cfg.bla_framing.as_ref(),
    )?;
    let m_core = if cfg.oversample_factor >= 2
        && (cfg.sample_rate_hz as f32) <= OS_RATE_THRESH_192K_352K8_HZ
    {
        2_usize
    } else {
        1_usize
    };
    let vf_cfg = ErbVectorFitConfig {
        num_modal_biquads: cfg.vf_num_modal_biquads.min(STRIP_POST_S3_MODAL_BIQUADS),
        max_t_reflections: if tpq.has_active_op_t {
            0
        } else {
            cfg.vf_max_t_reflections.min(16)
        },
        core_oversample_factor: m_core,
        core_os_delay_samples: 0.0,
        bla_framing: cfg.bla_framing.clone(),
        ..ErbVectorFitConfig::default()
    };
    let mut fit = fit_acoustic_erb_vector_fit(&res_spec, &vf_cfg)?;
    if !fit.modal_valid {
        return Ok(DeconvolvedPostModalFit {
            acoustic_spec: Some(res_spec),
            er_pool: fit.er_pool,
            fit_opt: None,
            modal_valid: true,
        });
    }

    let mut ac_cand = model.clone();
    let saved_g_di = model.g_di_lr;
    apply_post_modal_fit_for_model(
        &mut ac_cand,
        &mut fit,
        &res_spec,
        !model.controls.is_empty(),
    );
    if tpq.has_active_op_t {
        ac_cand.g_di_lr = saved_g_di;
    }
    if let Some(s0) = tpq.carrier_strip0_seed.as_deref() {
        let fitted_l4 = ac_cand.strips[0].stages_l[4];
        let fitted_m4 = ac_cand.strips[0].stages_m[4];
        let fitted_l5 = ac_cand.strips[0].stages_l[5];
        let fitted_b = ac_cand.strips[0].post_s3_b_modal;
        ac_cand.strips[0] = *s0;
        ac_cand.strips[0].stages_l[4] = fitted_l4;
        ac_cand.strips[0].stages_m[4] = fitted_m4;
        ac_cand.strips[0].stages_l[5] = fitted_l5;
        ac_cand.strips[0].post_s3_b_modal = fitted_b;
    }
    let vp_cfg = VarProConfig {
        warmup_frames: cfg.warmup_frames,
        ridge_rel: cfg.ridge_rel.max(1.0e-6),
        mean_gamma_phase_sq: cfg.mean_gamma_phase_sq,
        alternating_rounds: 1,
        gauss_seidel_polish: true,
        unlock_from_col: 0,
        lock_g_di_zero: cfg.lock_g_di_zero,
    };
    let phi = extract_v5_basis_matrix_1x(&ac_cand, pairs.in_l, pairs.in_r, &eval_cfg)?;
    let _ = solve_alternating_monic_varpro(&mut ac_cand, &phi, pairs, &eval_cfg, &vp_cfg, false)?;
    snap_tier_to_exact_wire(&mut ac_cand, Tier::Lite)?;
    let fwd_ac = eval_v5_model_forward(&ac_cand, pairs.in_l, pairs.in_r, &eval_cfg)?;
    let sum_ac = uatt_eval.evaluate(Tier::Lite, &fwd_ac.out_l, &fwd_ac.out_r, false)?;

    if sum_ac.composite_score(cfg.is_stereo, false) + 1.0e-3
        < sum_id.composite_score(cfg.is_stereo, false)
    {
        *model = ac_cand;
        let er_pool = fit.er_pool.clone();
        Ok(DeconvolvedPostModalFit {
            acoustic_spec: Some(res_spec),
            er_pool,
            fit_opt: Some(fit),
            modal_valid: true,
        })
    } else {
        *model = base_probe;
        Ok(DeconvolvedPostModalFit {
            acoustic_spec: Some(res_spec),
            er_pool: Vec::new(),
            fit_opt: None,
            modal_valid: true,
        })
    }
}

/// Result of Pass-1 non-`{T, P, Q}` ERB Vector Fitting + Wiener-Hammerstein split bootstrap.
pub(super) struct Pass1AcousticBootstrap {
    pub acoustic_spec: Option<ErbSpectrum2048>,
    pub wh_split: Option<WienerHammersteinSplitResult>,
    pub er_pool: Vec<SparseErTapF64>,
    pub fit_opt: Option<ErbVectorFitResult>,
    pub modal_valid: bool,
    pub is_pure_lti: bool,
}

/// Runs Pass-1 ERB Vector Fitting + Wiener-Hammerstein factorization + pure-LTI fast-path probe
/// for [`super::run_constructive_strip_booster`].
pub(super) fn run_pass1_non_tpq_acoustic_bootstrap(
    model: &mut SonaV5ModelF64,
    tpq: &TpqHandoffState,
    pairs: StereoTrainingPairs<'_>,
    cfg: &ConstructiveBoosterConfig,
    uatt_eval: &UattEvaluator,
) -> Result<Pass1AcousticBootstrap, TrainError> {
    let n = pairs.aligned_len();
    let (dl, dr, tl, tr) = (pairs.in_l, pairs.in_r, pairs.target_l, pairs.target_r);
    let m_core = if cfg.oversample_factor >= 2
        && (cfg.sample_rate_hz as f32) <= OS_RATE_THRESH_192K_352K8_HZ
    {
        2_usize
    } else {
        1_usize
    };
    let core_pdc_f = if m_core == 2 {
        CORE_PDC_LIVE_2X as f64
    } else {
        CORE_PDC_BYPASS_1X as f64
    };
    let pdc_u = core_pdc_f as usize;
    let (dl_ac, dr_ac, tl_ac, tr_ac) = if n > pdc_u + 256 {
        (
            &dl[..n - pdc_u],
            &dr[..n - pdc_u],
            &tl[pdc_u..n],
            &tr[pdc_u..n],
        )
    } else {
        (dl, dr, tl, tr)
    };
    let vf_lite_cfg = ErbVectorFitConfig {
        num_modal_biquads: cfg.vf_num_modal_biquads.min(STRIP_POST_S3_MODAL_BIQUADS),
        max_t_reflections: cfg.vf_max_t_reflections.min(16),
        core_oversample_factor: m_core,
        core_os_delay_samples: core_pdc_f,
        bla_framing: cfg.bla_framing.clone(),
        ..ErbVectorFitConfig::default()
    };
    let (spec, fit_lite, wh_res) = seed_pass1_acoustic_spectrum_and_model(
        model,
        &Pass1AcousticSeedInput {
            precomputed_bla_spec: cfg.precomputed_bla_spec.as_ref(),
            anchor_bla_spectra: &cfg.anchor_bla_spectra,
            allow_unexcited_wh_split: !tpq.suppress_unexcited_wh_split,
            full: pairs,
            aligned: StereoTrainingPairs {
                in_l: dl_ac,
                in_r: dr_ac,
                target_l: tl_ac,
                target_r: tr_ac,
            },
            vf_lite_cfg: &vf_lite_cfg,
        },
    )?;
    let modal_valid = fit_lite.modal_valid;
    let er_pool = fit_lite.er_pool.clone();
    for t in [Tier::Full, Tier::Pro, Tier::Ultra] {
        zero_init_additive_tier(model, t);
    }
    let mut is_pure_lti = false;
    if model.controls.is_empty() && !wh_res.split_active && modal_valid {
        let mut seq_probe = model.clone();
        snap_tier_to_exact_wire(&mut seq_probe, Tier::Lite)?;
        let eval_l_cfg = SonaV5EvalConfig {
            tier: Tier::Lite,
            sample_rate_hz: cfg.sample_rate_hz,
            oversample_factor: cfg.oversample_factor,
            ..SonaV5EvalConfig::default()
        };
        let fwd_l = eval_v5_model_forward(&seq_probe, dl, dr, &eval_l_cfg)?;
        let sum_l = uatt_eval.evaluate(Tier::Lite, &fwd_l.out_l, &fwd_l.out_r, false)?;
        is_pure_lti = sum_l.domains.phase_lock_db <= -30.0
            && sum_l.domains.am_slow_db <= 0.25
            && sum_l.domains.fm_vib_cents <= 3.5
            && sum_l.domains.spin_2d_db <= 0.12;
    }
    Ok(Pass1AcousticBootstrap {
        acoustic_spec: Some(spec),
        wh_split: Some(wh_res),
        er_pool,
        fit_opt: Some(fit_lite),
        modal_valid,
        is_pure_lti,
    })
}

fn seed_carrier_coupled_strip0(
    dst: &mut SonaV5StripF64,
    seed_s0: &SonaV5StripF64,
    sample_rate_hz: f64,
) {
    let seed_has_couplings = seed_s0
        .stages_l
        .iter()
        .skip(1)
        .any(|l| l.p_w_g.iter().any(|&v| v.abs() > 1.0e-4))
        || seed_s0
            .stages_d
            .iter()
            .any(|d| d.w_p.iter().any(|&v| v.abs() > 1.0e-4));
    if seed_has_couplings {
        *dst = *seed_s0;
        return;
    }
    seed_broadband_modulatable_strip(dst, sample_rate_hz);
    seed_strip_staggered_m_and_d(dst);
    for st in &mut dst.stages_l[1..4] {
        st.p_w_g = [0.45, -0.35, 0.30, -0.25];
        st.c_u = [0.80, 0.80, 0.80, 0.80];
        st.c_bp = [0.35, -0.30, 0.25, -0.20];
    }
    for d in &mut dst.stages_d {
        d.w_p = [0.25, -0.20, 0.15, -0.10];
    }
}

#[cfg(test)]
mod tests {
    use core::f64::consts::TAU;

    use dnam_vm::bin::DNBN_FLAG_SINGLE_INPUT;

    use crate::runner::parallel::ParallelRunnerConfig;
    use crate::solver::booster::{ConstructiveBoosterConfig, run_constructive_strip_booster};
    use crate::solver::eval::{SonaV5EvalConfig, eval_v5_model_forward};
    use crate::solver::model::decode_dnam_bin_to_v5_model;

    use super::*;

    #[test]
    fn test_initial_physics_seed_handoff_refines_pooled_q_p_and_op_t_in_booster() {
        let sr = 48_000.0;
        let n = 1_536;
        let dry: Vec<f64> = (0..n)
            .map(|i| {
                let t = (i as f64) / sr;
                let env = 0.35 + 0.55 * (0.5 * (1.0 + (TAU * 9.0 * t).sin()));
                env * (0.40 * (TAU * 145.0 * t).sin()
                    + 0.30 * (TAU * 430.0 * t).cos()
                    + 0.22 * (TAU * 1_180.0 * t).sin()
                    + 0.15 * (TAU * 2_750.0 * t).cos())
            })
            .collect();

        // 1. PooledBusQ bitcrusher target (`zoh_rate_hz = 4_000 Hz`, `beta_q = 4.0`, `pre_mix = 0.90`).
        let mut true_q = SonaV5ModelF64::new(sr);
        true_q.oversample_factor = 1;
        true_q.header_flags = DNBN_FLAG_SINGLE_INPUT;
        set_strip_unity_passthrough(&mut true_q.strips[0]);
        true_q.pooled_q.pre_mix = 0.90;
        true_q.pooled_q.gamma_bc = 0.92;
        true_q.pooled_q.zoh_rate_hz = 4_000.0;
        true_q.pooled_q.beta_q = 4.0;
        true_q.pooled_q.kappa_h = 0.70;
        let tgt_q = eval_v5_model_forward(
            &true_q,
            &dry,
            &dry,
            &SonaV5EvalConfig {
                tier: Tier::Lite,
                sample_rate_hz: sr,
                oversample_factor: 1,
                ..SonaV5EvalConfig::default()
            },
        )
        .unwrap();

        let mut seed_q = SonaV5ModelF64::new(sr);
        seed_q.pooled_q.pre_mix = 0.85;
        seed_q.pooled_q.gamma_bc = 0.88;
        seed_q.pooled_q.zoh_rate_hz = 3_650.0;
        seed_q.pooled_q.beta_q = 4.6;
        seed_q.pooled_q.kappa_h = 0.60;

        let cfg_q = ConstructiveBoosterConfig {
            sample_rate_hz: sr,
            oversample_factor: 1,
            warmup_frames: 64,
            is_stereo: false,
            run_erb_vector_fit: true,
            lite_lbfgs_steps: 10,
            tier_lbfgs_steps: 2,
            ste_polish_steps: 0,
            candidates_per_tier: 1,
            initial_physics_seed: Some(Box::new(seed_q)),
            parallel: ParallelRunnerConfig::with_threads(1),
            ..ConstructiveBoosterConfig::default()
        };
        let res_q =
            run_constructive_strip_booster(&dry, &dry, &tgt_q.out_l, &tgt_q.out_r, &cfg_q, None)
                .unwrap();
        assert!(res_q.adjacent_monotone_ok);
        assert!(
            (res_q.model.pooled_q.zoh_rate_hz - 4_000.0).abs() < 120.0,
            "expected refined zoh_rate_hz ~ 4000 Hz, got {:.2}",
            res_q.model.pooled_q.zoh_rate_hz
        );
        let decoded_q = decode_dnam_bin_to_v5_model(&res_q.dnam_bin).unwrap();
        assert_eq!(decoded_q.pooled_q, res_q.model.pooled_q);

        // 2. PooledBusP sub-octave + Op-T modulated chorus/echo handoff preservation & refinement.
        let mut true_pt = SonaV5ModelF64::new(sr);
        true_pt.oversample_factor = 1;
        true_pt.header_flags = DNBN_FLAG_SINGLE_INPUT;
        set_strip_unity_passthrough(&mut true_pt.strips[0]);
        true_pt.pooled_p.crossbar_op_gains[0] = 0.45;
        true_pt.pooled_p.op_p_fc_trk_log2_hz = 240.0_f64.log2();
        true_pt.pooled_p.op_p_alpha_oct = 0.55;
        true_pt.pooled_p.op_p_beta_oc2 = 0.25;
        true_pt.transport_quads[0].delay_samples = [240.0, 320.0, 410.0, 520.0];
        true_pt.transport_quads[0].input_gains = [0.45; 4];
        true_pt.transport_quads[0].wet_tap_l = [0.35, 0.25, 0.20, 0.15];
        true_pt.transport_quads[0].wet_tap_r = [0.35, 0.25, 0.20, 0.15];
        true_pt.transport_quads[0].g_loop = 0.35;
        true_pt.transport_quads[0].lfo_rate_hz = 1.8;
        true_pt.transport_quads[0].lfo_depths = [4.0, 3.0, 2.5, 2.0];
        let tgt_pt = eval_v5_model_forward(
            &true_pt,
            &dry,
            &dry,
            &SonaV5EvalConfig {
                tier: Tier::Lite,
                sample_rate_hz: sr,
                oversample_factor: 1,
                ..SonaV5EvalConfig::default()
            },
        )
        .unwrap();

        let mut seed_pt = SonaV5ModelF64::new(sr);
        seed_pt.pooled_p = true_pt.pooled_p;
        seed_pt.pooled_p.op_p_alpha_oct = 0.40;
        seed_pt.transport_quads[0] = true_pt.transport_quads[0];
        seed_pt.transport_quads[0].g_loop = 0.25;

        let mut cfg_pt = cfg_q;
        cfg_pt.initial_physics_seed = Some(Box::new(seed_pt));
        let res_pt =
            run_constructive_strip_booster(&dry, &dry, &tgt_pt.out_l, &tgt_pt.out_r, &cfg_pt, None)
                .unwrap();
        assert!(res_pt.adjacent_monotone_ok);
        assert!(res_pt.model.pooled_p.crossbar_op_gains[0] > 0.10);
        assert!(res_pt.model.transport_quads[0].g_loop > 0.15);
        assert!(
            res_pt.tier_summaries[0].domains.phase_lock_db <= -16.0,
            "expected P + T seeded booster PhaseLock <= -16 dB, got {:.2} dB",
            res_pt.tier_summaries[0].domains.phase_lock_db
        );
    }
}
