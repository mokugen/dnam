//! Stage `t = 0` (`Arena 0`, `Lite`) joint Strip-Highway + `{T_Lite, P, Q}` + `ControlBusV5Wire`
//! `GRA(u)` solver *before* locking `Arena 0` (`ADR-0030`, `REQ-1.6`, `REQ-1.9`, `REQ-5.6`,
//! `ref[train.pipeline.backbone-trajectory-opt]`, `ref[train.pipeline.control-projection-fit]`).
//!
//! Warm-starts `Strip 0` pre-clip `L_0..L_1` (`H_BLA / H_post`) and post-clip `[L_4 -> M_4 -> L_5]`
//! plus `t_reflections[0..16]` (`H_post`) from Pass-1 Wiener-Hammerstein Vector Fitting (augmented
//! automatically with off-center anchor spectra, off-center GCC-PHAT delay discovery, and long-window
//! `<= 16 Hz` LFO discovery when `StarCenter` is clean `Drive = 0` or dry `Mix = 0`), then jointly
//! optimizes `Strip 0`, `{T_Lite, P, Q}`, and `Arena 0` `GRA(u)` (`0-ULP` `GRA(0) === 0`, full-rank
//! `z_stage[0..16]` & `z_head[0..8]`) before wire-snapping and permanently locking `Arena 0`.

mod lfo_echo_discovery;

use dnam_kernels::OS_RATE_THRESH_192K_352K8_HZ;
use dnam_vm::Tier;
use dnam_vm::bin::{
    CTRL_BUS_V5_FLAG_ACTIVE, ControlBusV5Wire, DNBN_FLAG_SINGLE_INPUT, DNBN_FLAG_STEREO_OUT,
    STRIP_POST_S3_MODAL_BIQUADS,
};

use self::lfo_echo_discovery::discover_off_center_echo_and_lfo_seeds;
use crate::control::gra_bibo::GraBiboProjectionReport;
use crate::error::TrainError;
use crate::perceptual::loss::build_dry_guide_signal;
use crate::perceptual::uatt::{UattEvaluator, UattTierSummary};
use crate::solver::booster::seeding::{
    Pass1AcousticSeedInput, eval_master4x_aligned_uatt, seed_broadband_modulatable_strip,
    seed_pass1_acoustic_spectrum_and_model,
};
use crate::solver::booster::tier_stage::TierCandidateCtx;
use crate::solver::booster::tpq_handoff::{
    LiteCandidatePoolInput, apply_and_refine_initial_physics_seed,
    fit_deconvolved_post_modal_over_active_tpq, run_lite_candidate_pool,
};
use crate::solver::booster::{
    ConstructiveBoosterConfig, find_top_erb_residual_peaks, seed_strip_staggered_m_and_d,
    snap_tier_to_exact_wire, zero_init_additive_tier,
};
use crate::solver::eval::{
    CORE_PDC_BYPASS_1X, CORE_PDC_LIVE_2X, SonaV5EvalConfig, eval_v5_model_forward,
};
use crate::solver::gra::{
    GraControlStem, GraParamsF64, fill_xi_from_controls_f64,
    preserve_full_rank_strip0_latent_basis, seed_strip_ctrl_modulation_basis,
    select_max_divergence_anchor_stems,
};
use crate::solver::model::{SonaV5ModelF64, SonaV5StripF64, SparseErTapF64, StereoTrainingPairs};
use crate::solver::varpro::VarProConfig;
use crate::solver::vector_fit::{
    ErbSpectrum2048, ErbVectorFitConfig, NUM_ERB_VF_BINS, WienerHammersteinSplitResult,
    estimate_erb_bla_spectrum_with_framing,
};

use super::MatryoshkaSolverConfig;
use super::multiscale::{PreparedMultiScaleStem, prepare_multiscale_stems};
use super::tier_joint_step::{
    DualHorizonStemCache, TierBilevelOptInput, TierJointCodec, project_star_center_varpro_picard,
    run_tier_multiscale_bilevel_adamw,
};

/// Locked `Arena 0` (`t = 0`, `Lite`) artifacts handed off to progressive upper tiers `t = 1..3`.
pub(super) struct Arena0JointLocked {
    pub(super) model: SonaV5ModelF64,
    pub(super) gra: GraParamsF64,
    pub(super) control_bus_wire: ControlBusV5Wire,
    pub(super) bibo_report: GraBiboProjectionReport,
    pub(super) star_lite_summary: UattTierSummary,
    pub(super) star_lite_master_summary: Option<UattTierSummary>,
    pub(super) er_pool: Vec<SparseErTapF64>,
    pub(super) pass1_modal_valid: bool,
    pub(super) has_active_op_t: bool,
}

/// Extends `Strip 0` `D_2..D_3` release time constants across `[105 ms, 350 ms, 600 ms, 1,500 ms]`
/// (`vca_slope = 0, b_dyn = 0` unity step-0 pass-through) and ensures `S_0..S_3` retain active
/// non-zero base drives (`>= 0.25`) so multiplicative `2^drv_oct` modulation and `105..2,000 ms`
/// B+ sag / optical release envelopes are immediately non-degenerate even when `StarCenter` is
/// clean (`Drive = 0`).
fn ensure_modulatable_nonlinear_and_long_horizon_d_on_strip0(
    strip: &mut SonaV5StripF64,
    sample_rate_hz: f64,
) {
    let max_active_drv = strip
        .stages_s
        .iter()
        .map(|s| {
            (0..4)
                .map(|l| s.drive[l] * (1.0 - s.lin_mix[l].clamp(0.0, 1.0)))
                .fold(0.0_f64, f64::max)
        })
        .fold(0.0_f64, f64::max);

    if max_active_drv < 0.08 {
        // Preserve Pass-1 L_0..L_1 (`H_pre`) and L_4..L_5 (`H_post` modal biquads), while waking
        // multi-regime S_0..S_1 nonlinear lanes (`lin_mix < 1`) and staggered D_0..D_3 envelopes.
        let saved_l0 = strip.stages_l[0];
        let saved_l1 = strip.stages_l[1];
        let saved_l4 = strip.stages_l[4];
        let saved_l5 = strip.stages_l[5];
        let saved_m4 = strip.stages_m[4];
        let saved_b_modal = strip.post_s3_b_modal;
        seed_broadband_modulatable_strip(strip, sample_rate_hz);
        strip.stages_l[0] = saved_l0;
        strip.stages_l[1] = saved_l1;
        strip.stages_l[4] = saved_l4;
        strip.stages_l[5] = saved_l5;
        strip.stages_m[4] = saved_m4;
        strip.post_s3_b_modal = saved_b_modal;
    }

    for stage_s in &mut strip.stages_s {
        for l in 0..4 {
            if stage_s.drive[l].abs() < 0.20 {
                stage_s.drive[l] = 0.25 + 0.35 * (l as f64);
            }
        }
    }

    let d_inactive = strip
        .stages_d
        .iter()
        .all(|d| d.beta_rect.iter().all(|&b| b.abs() < 1.0e-6));
    if d_inactive {
        seed_strip_staggered_m_and_d(strip);
    }
    // Stagger cells 2 and 3 onto slow B+ sag (`105 ms`, `350 ms`) and optical compressor release
    // (`600 ms`, `1,500 ms`) when not yet active (`vca_slope == 0 && b_dyn == 0` => 0-ULP step-0).
    if strip.stages_d[2]
        .vca_slope
        .iter()
        .all(|&v| v.abs() < 1.0e-9)
        && strip.stages_d[2].b_dyn.iter().all(|&v| v.abs() < 1.0e-9)
    {
        strip.stages_d[2].tau_rel_inv_hz[2] = 1.0 / 0.105;
        strip.stages_d[2].tau_rel_inv_hz[3] = 1.0 / 0.350;
    }
    if strip.stages_d[3]
        .vca_slope
        .iter()
        .all(|&v| v.abs() < 1.0e-9)
        && strip.stages_d[3].b_dyn.iter().all(|&v| v.abs() < 1.0e-9)
    {
        strip.stages_d[3].tau_rel_inv_hz[2] = 1.0 / 0.600;
        strip.stages_d[3].tau_rel_inv_hz[3] = 1.0 / 1.500;
    }
}

/// Executes Stage `t = 0` (`Arena 0`, `Lite`): Pass-0/Pass-1 Wiener-Hammerstein Vector-Fit +
/// off-center anchor spectral/delay/LFO warm-start, followed by joint multi-scale bi-level
/// optimization of `Strip 0` + `{T_Lite, P, Q}` + `Arena 0` `ControlBusV5Wire` `GRA(u)`
/// (`0-ULP` `GRA(0) === 0`, full-rank `z_stage[0..16]` & `z_head[0..8]`) *before* wire-snapping
/// and locking `Arena 0`.
pub(super) fn run_arena0_joint_solve(
    stems: &[GraControlStem<'_>],
    prepared_all: &[PreparedMultiScaleStem],
    star_idx: usize,
    cfg: &MatryoshkaSolverConfig,
) -> Result<Arena0JointLocked, TrainError> {
    let star = &stems[star_idx];
    let star_prep_pos = prepared_all
        .iter()
        .position(|p| p.stem_idx == star_idx)
        .unwrap_or(0);
    let macro_rng = prepared_all[star_prep_pos].macro_range.clone();
    let dl = &star.dry_l[macro_rng.clone()];
    let dr = &star.dry_r[macro_rng.clone()];
    let tl = &star.target_l[macro_rng.clone()];
    let tr = &star.target_r[macro_rng];
    let n = dl.len();

    let single_input = dl == dr;
    let dry_guide = build_dry_guide_signal(dl, dr, single_input);
    let uatt_eval = UattEvaluator::new(&dry_guide, tl, tr, cfg.sample_rate_hz, 0.0, cfg.is_stereo)?;
    let pdc_live = CORE_PDC_LIVE_2X;
    let pdc_master = dnam_kernels::SONA_V5_MASTER_4X_PDC;
    let uatt_master =
        if cfg.oversample_factor >= 2 && cfg.sample_rate_hz <= 100_000.0 && n > pdc_master + 256 {
            let n_m4 = n - pdc_master;
            Some(UattEvaluator::new(
                &dry_guide[..n_m4],
                &tl[pdc_live..pdc_live + n_m4],
                &tr[pdc_live..pdc_live + n_m4],
                cfg.sample_rate_hz,
                0.0,
                cfg.is_stereo,
            )?)
        } else {
            None
        };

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

    // Select `K_anchor` max-divergence off-center stems for `Arena 0` warm-start & co-training.
    let anchor_indices = select_max_divergence_anchor_stems(stems, &model.controls, cfg.k_anchor);

    let booster_like = cfg.to_booster_config();
    let full_pairs = StereoTrainingPairs {
        in_l: dl,
        in_r: dr,
        target_l: tl,
        target_r: tr,
    };
    let tpq_handoff = apply_and_refine_initial_physics_seed(&mut model, full_pairs, &booster_like)?;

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

    // Build off-center anchor BLA spectra automatically when not pre-supplied so WH split extracts
    // unexcited-bin `H_post` (`[L_4 -> M_4 -> L_5]`) even when `StarCenter` is clean (`Drive = 0`).
    let mut auto_anchor_spectra: Vec<ErbSpectrum2048> = cfg.anchor_bla_spectra.clone();
    if cfg.run_erb_vector_fit && auto_anchor_spectra.is_empty() && !tpq_handoff.has_active_tpq {
        for &a_idx in anchor_indices.iter().take(4) {
            let ast = &stems[a_idx];
            let an = ast
                .dry_l
                .len()
                .min(ast.dry_r.len())
                .min(ast.target_l.len())
                .min(ast.target_r.len())
                .min(n);
            if an > pdc_u + 512
                && let Ok(spec_a) = estimate_erb_bla_spectrum_with_framing(
                    &ast.dry_l[..an - pdc_u],
                    &ast.dry_r[..an - pdc_u],
                    &ast.target_l[pdc_u..an],
                    &ast.target_r[pdc_u..an],
                    cfg.sample_rate_hz,
                    NUM_ERB_VF_BINS,
                    cfg.bla_framing.as_ref(),
                )
            {
                auto_anchor_spectra.push(spec_a);
            }
        }
    }

    let mut acoustic_spec: Option<ErbSpectrum2048> = None;
    let mut wh_split: Option<WienerHammersteinSplitResult> = None;
    let mut er_pool: Vec<SparseErTapF64> = Vec::new();
    let mut pass1_modal_valid = false;
    if cfg.run_erb_vector_fit && tpq_handoff.has_active_tpq {
        let deconv = fit_deconvolved_post_modal_over_active_tpq(
            &mut model,
            &tpq_handoff,
            full_pairs,
            &booster_like,
            &uatt_eval,
        )?;
        acoustic_spec = deconv.acoustic_spec;
        er_pool = deconv.er_pool;
        pass1_modal_valid = deconv.modal_valid;
    } else if cfg.run_erb_vector_fit {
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
            &mut model,
            &Pass1AcousticSeedInput {
                precomputed_bla_spec: cfg.precomputed_bla_spec.as_ref(),
                anchor_bla_spectra: &auto_anchor_spectra,
                allow_unexcited_wh_split: !tpq_handoff.suppress_unexcited_wh_split,
                full: full_pairs,
                aligned: StereoTrainingPairs {
                    in_l: dl_ac,
                    in_r: dr_ac,
                    target_l: tl_ac,
                    target_r: tr_ac,
                },
                vf_lite_cfg: &vf_lite_cfg,
            },
        )?;
        pass1_modal_valid = fit_lite.modal_valid;
        er_pool = fit_lite.er_pool;
        acoustic_spec = Some(spec);
        wh_split = Some(wh_res);
    }
    for t in [Tier::Full, Tier::Pro, Tier::Ultra] {
        zero_init_additive_tier(&mut model, t);
    }

    // Warm-start Strip 0 on StarCenter via K-candidate Lite pool on a bounded `<= 16,384`-frame
    // prefix before full `32,768+`-frame multi-stem joint bi-level optimization.
    let eval_lite_cfg = SonaV5EvalConfig {
        tier: Tier::Lite,
        sample_rate_hz: cfg.sample_rate_hz,
        oversample_factor: cfg.oversample_factor,
        allow_mono_4lane: !cfg.is_stereo,
        ..SonaV5EvalConfig::default()
    };
    if cfg.lite_lbfgs_steps > 0 {
        let ws_n = n.min(16_384);
        let ws_uatt = if ws_n == n {
            uatt_eval.clone()
        } else {
            UattEvaluator::new(
                &dry_guide[..ws_n],
                &tl[..ws_n],
                &tr[..ws_n],
                cfg.sample_rate_hz,
                0.0,
                cfg.is_stereo,
            )?
        };
        let lite_peaks = find_top_erb_residual_peaks(
            &tl[..ws_n],
            &tr[..ws_n],
            cfg.sample_rate_hz,
            cfg.warmup_frames.min(ws_n / 4),
        );
        let lite_ctx = TierCandidateCtx {
            locked_base: &model,
            lower_cache: None,
            dry_guide: &dry_guide[..ws_n],
            dry_l: &dl[..ws_n],
            dry_r: &dr[..ws_n],
            target_l: &tl[..ws_n],
            target_r: &tr[..ws_n],
            eval_cfg: eval_lite_cfg,
            uatt_master: (ws_n == n).then_some(uatt_master.as_ref()).flatten(),
            er_pool: &er_pool,
            warmup: cfg.warmup_frames.min(ws_n / 4),
            is_stereo: cfg.is_stereo,
            opt_acoustic: cfg.run_erb_vector_fit
                && pass1_modal_valid
                && !tpq_handoff.has_active_op_t,
            lbfgs_steps: (cfg.lite_lbfgs_steps / 2).max(2),
            ste_polish_steps: 0,
            ridge_rel: cfg.ridge_rel,
            mean_gamma_phase_sq: cfg.mean_gamma_phase_sq,
        };
        let (warm_m, _) = run_lite_candidate_pool(&LiteCandidatePoolInput {
            base_model: &model,
            lite_ctx: &lite_ctx,
            lite_peaks: &lite_peaks,
            acoustic_spec: acoustic_spec.as_ref(),
            wh_split: wh_split.as_ref(),
            tpq: &tpq_handoff,
            pass1_modal_valid,
            zero_direct_tap: cfg.run_erb_vector_fit && !pass1_modal_valid,
            cfg: &booster_like,
            uatt_eval: &ws_uatt,
        })?;
        model = warm_m;
    }

    // Wake active S_0..S_3 drives (`Drive = 0` StarCenter guard), multi-decade `1.5..1,500 ms` D,
    // and off-center echo/LFO seeds (`Mix = 0` / `Depth = 0` StarCenter guard).
    ensure_modulatable_nonlinear_and_long_horizon_d_on_strip0(
        &mut model.strips[0],
        cfg.sample_rate_hz,
    );
    let discovered_op_t = discover_off_center_echo_and_lfo_seeds(
        &mut model,
        stems,
        star_idx,
        &anchor_indices,
        cfg.sample_rate_hz,
        cfg.warmup_frames,
        pdc_u,
    );
    let has_active_op_t = tpq_handoff.has_active_op_t || discovered_op_t;

    let vp_cfg = VarProConfig {
        warmup_frames: cfg.warmup_frames.min(n / 4),
        ridge_rel: cfg.ridge_rel.max(1.0e-6),
        mean_gamma_phase_sq: cfg.mean_gamma_phase_sq,
        alternating_rounds: 1,
        gauss_seidel_polish: true,
        unlock_from_col: 0,
    };
    let init_lock = model.clone();
    let _ = project_star_center_varpro_picard(
        &mut model,
        &init_lock,
        star,
        &prepared_all[star_prep_pos],
        &eval_lite_cfg,
        None,
        &vp_cfg,
        true,
    )?;

    seed_strip_ctrl_modulation_basis(&mut model.strips[0]);
    preserve_full_rank_strip0_latent_basis(&mut model.strips[0]);
    for t in [Tier::Full, Tier::Pro, Tier::Ultra] {
        zero_init_additive_tier(&mut model, t);
    }

    let (_, xi_dim) = fill_xi_from_controls_f64(&model.controls, &[]);
    let mut gra = if (model.control_bus.flags & CTRL_BUS_V5_FLAG_ACTIVE) != 0 {
        let mut g = GraParamsF64::from_wire(&model.control_bus)?;
        g.xi_dim = xi_dim;
        g.active = xi_dim > 0;
        g
    } else {
        GraParamsF64::identity_conditioned(xi_dim)
    };
    gra.has_rat_direct = true;
    gra.enforce_anchor_invariant();
    let zero_base_gra = GraParamsF64::zeros(xi_dim);

    // Build Arena 0 optimization stem subset: `{StarCenter} U K_anchor U all MODE_A_SWEEP stems`
    // (or all prepared stems when dataset size `<= k_anchor + 4`).
    let arena0_stems_subset: Vec<GraControlStem<'_>> = if stems.len() <= cfg.k_anchor + 4 {
        stems.to_vec()
    } else {
        stems
            .iter()
            .enumerate()
            .filter(|(idx, s)| {
                *idx == star_idx
                    || s.is_sweep && s.stem_weight > 0.0
                    || anchor_indices.contains(idx)
            })
            .map(|(_, s)| s.clone())
            .collect()
    };
    let arena0_prepared = prepare_multiscale_stems(
        &arena0_stems_subset,
        &model.controls,
        cfg.sample_rate_hz,
        cfg.warmup_frames,
        cfg.is_stereo,
        &cfg.multiscale,
        cfg.parallel,
    )?;
    let empty_caches: Vec<DualHorizonStemCache> = (0..arena0_prepared.len())
        .map(|_| DualHorizonStemCache::empty())
        .collect();

    let opt_acoustic = cfg.run_erb_vector_fit && pass1_modal_valid && !has_active_op_t;
    let codec = TierJointCodec::for_tier(&model, Tier::Lite, cfg.is_stereo, opt_acoustic, n);
    let locked_ref = model.clone();
    let joint_out = run_tier_multiscale_bilevel_adamw(
        model,
        gra,
        &TierBilevelOptInput {
            codec,
            locked_base: &locked_ref,
            frozen_base_gra: &zero_base_gra,
            frozen_wire_opt: None,
            stems: &arena0_stems_subset,
            prepared: &arena0_prepared,
            stem_caches: &empty_caches,
            eval_cfg: eval_lite_cfg,
            win_cfg: cfg.multiscale,
            vp_cfg,
            steps: cfg.arena0_adamw_steps,
            ste_polish_steps: cfg.ste_polish_steps,
            varpro_refresh_interval: cfg.varpro_refresh_interval,
            lr: cfg.arena0_lr,
            weight_decay: cfg.weight_decay,
            star_center_weight: cfg.star_center_weight,
            parallel: cfg.parallel,
        },
    )?;

    let mut locked_model = joint_out.model;
    preserve_full_rank_strip0_latent_basis(&mut locked_model.strips[0]);
    for t in [Tier::Full, Tier::Pro, Tier::Ultra] {
        zero_init_additive_tier(&mut locked_model, t);
    }
    snap_tier_to_exact_wire(&mut locked_model, Tier::Lite)?;
    *locked_model.control_bus = joint_out.control_bus_wire;

    let fwd_star = eval_v5_model_forward(&locked_model, dl, dr, &eval_lite_cfg)?;
    let star_lite_summary =
        uatt_eval.evaluate(Tier::Lite, &fwd_star.out_l, &fwd_star.out_r, false)?;
    let star_lite_master_summary = eval_master4x_aligned_uatt(
        &locked_model,
        Tier::Lite,
        dl,
        dr,
        cfg.sample_rate_hz,
        cfg.oversample_factor,
        uatt_master.as_ref(),
    );

    let _ = ConstructiveBoosterConfig::default;
    Ok(Arena0JointLocked {
        model: locked_model,
        gra: joint_out.gra,
        control_bus_wire: joint_out.control_bus_wire,
        bibo_report: joint_out.bibo_report,
        star_lite_summary,
        star_lite_master_summary,
        er_pool,
        pass1_modal_valid,
        has_active_op_t,
    })
}
