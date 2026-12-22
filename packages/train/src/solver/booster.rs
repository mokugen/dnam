//! Sequential Wire-Snapped Constructive Strip Booster (`Lite -> Full -> Pro -> Ultra`, `[1, 2, 4, 8]`
//! strips) with `< 12 MiB` locked `Phi_0` cache, deterministic `0-ULP` multi-core candidate sharding,
//! JND-guarded adjacent-tier monotonicity (`check_uatt_adjacent_monotone`), and frozen-feature
//! Block-Triangular `STAT` emission (`ADR-0030`, `REQ-5.3`, `REQ-5.6`,
//! `ref[train.pipeline.joint-qat-monotone-and-stat]`).

mod cert_gate;
mod params;
pub mod seeding;
mod tier_stage;
mod tpq_handoff;
mod wire_snap;

use dnam_vm::Tier;
use dnam_vm::bin::{
    ControlClampDescriptorWire, DNBN_FLAG_SINGLE_INPUT, DNBN_FLAG_STEREO_OUT,
    STRIP_POST_S3_MODAL_BIQUADS,
};

use crate::error::TrainError;
use crate::perceptual::loss::build_dry_guide_signal;
use crate::perceptual::uatt::{UattEvaluator, UattTierSummary, check_uatt_adjacent_monotone};
use crate::runner::TrainRunner;
use crate::runner::parallel::ParallelRunnerConfig;
use crate::solver::eval::{
    LowerTierStripCache, SonaV5EvalConfig, eval_v5_model_forward, eval_v5_model_forward_cached,
};
use crate::solver::model::{
    NUM_SPARSE_ER_TAPS_ULTRA, SonaV5ModelF64, SparseErTapF64, StereoTrainingPairs,
    encode_v5_model_to_dnam_bin,
};
use crate::solver::stat::{BlockTriangularStatPayload, contract_v5_stat_from_basis};
use crate::solver::varpro::{
    MultiRhsAuxStem, SonaV5BasisMatrix, extract_v5_basis_matrix_1x, filter_basis_by_t_reflections,
};
use crate::solver::vector_fit::{
    BlaStimulusFraming, ErbSpectrum2048, WienerHammersteinSplitResult,
};

use cert_gate::{
    AcousticTierSelectionCtx, FullCoresetCertGate, select_monotone_acoustic_tier_candidate,
};

pub use params::{
    ARMIJO_BACKTRACK_FALLBACK_RATIO, ARMIJO_BACKTRACK_MAX_RATIO, ARMIJO_BACKTRACK_MIN_RATIO,
    EmpiricalFisherLbfgs, KAUFMAN_BAND_EDGES_HZ, KAUFMAN_SKETCH_BANDS, KREIN_CAYLEY_M4_DIM,
    KaufmanSketch4, POINCARE_H2_MAX_K, POINCARE_H2_MIN_K, SVF_K_MAX, TierParamMask,
    decode_contractive_m4, encode_contractive_m4, pack_tier_grads, pack_tier_params,
    pack_tier_poincare_h0_scales, partition_4band_kaufman_adjoints, poincare_h0_scale_for_k,
    pullback_contractive_m4, safeguarded_quadratic_armijo_step, spectral_norm_4x4,
    unpack_tier_params,
};
pub use seeding::{
    DYNAMIC_VARPRO_ACTIVE_QUANTILE_MARGIN_OCT, DYNAMIC_VARPRO_GATE_MAX_PEAK_OCT,
    DYNAMIC_VARPRO_INTRA_CELL_STAGGER, DYNAMIC_VARPRO_MIN_GAIN_SHIFT_DB,
    DYNAMIC_VARPRO_SADDLE_BREAKER_SLOPE, DYNAMIC_VARPRO_SERIES_TAU_S,
    DYNAMIC_VARPRO_THETA_QUANTILES, DynamicGateDiagnostics, DynamicVarProConfig,
    DynamicVarProResult, H_DIFF_DEFAULT_REL_WEIGHT, H_DIFF_NUM_BINS, HARMONIC_VARPRO_HPF_HZ,
    HARMONIC_VARPRO_NL_ACTIVE_FLOOR, HARMONIC_VARPRO_WF_RANK_FLOOR, HarmonicThenDynamicSeedResult,
    HarmonicVarProConfig, HarmonicVarProLaneSeed, SEEDED_M_INTERIOR_DIAG, STAGGERED_D_DEFAULT_KNEE,
    STAGGERED_D_DEFAULT_L_SCALE, STAGGERED_D_DEFAULT_THETA_LIN, STAGGERED_D_TAU_INV_HZ,
    STAGGERED_D_TAU_SECONDS, build_analytical_h_diff_gram_uplo_u, build_shape_s_basis_columns,
    evaluate_dynamic_varpro_gate, find_top_erb_residual_peaks,
    seed_model_harmonic_then_dynamic_varpro, seed_staggered_dynamic_stage,
    seed_strip_dynamic_varpro, seed_strip_harmonic_varpro, seed_strip_staggered_m_and_d,
    solve_h_diff_regularized_varpro_readout, solve_shape_s_harmonic_varpro_lane,
};
pub use tier_stage::{
    ReducedManifoldOptStats, S3_HOMOTOPY_MAX_G_DI_ENERGY_FRAC, S3_HOMOTOPY_MIN_HF_ROLLOFF_DB,
    S3_HOMOTOPY_PLATEAU_BETAS, S3_WIENER_MIN_REL_FLOOR, S3HomotopyContext, S3HomotopyEval,
    S3HomotopyGate, build_uatt_dual_active_mask, optimize_single_tier_reduced_manifold_with_stats,
    s3_homotopy_beta_for_step,
};
pub use wire_snap::{
    enforce_lower_tier_lock, prepare_unfrozen_additive_t_reflections, set_strip_unity_passthrough,
    set_strip_unity_passthrough_with_gain, snap_tier_to_exact_wire, snap_tier_to_exact_wire_babai,
    tier_new_er_range, tier_new_strip_range, tier_new_t_refl_range, tier_new_transport_quad_range,
    zero_init_additive_tier,
};

use seeding::{
    apply_post_modal_fit_to_model, build_aligned_master4x_uatt_evaluator,
    eval_master4x_aligned_uatt, spec_has_narrowband_resonance,
};
use tier_stage::{TierCandidateCtx, run_incremental_tier_stage};
use tpq_handoff::{
    LiteCandidatePoolInput, apply_and_refine_initial_physics_seed,
    fit_deconvolved_post_modal_over_active_tpq, run_lite_candidate_pool,
    run_pass1_non_tpq_acoustic_bootstrap,
};

/// Maximum locked `Arena 0` `Phi_0` `f32` feature-cache footprint (`12 MiB` budget per `ADR-0030`).
pub const MAX_LOCKED_PHI0_CACHE_BYTES: usize = 12 * 1024 * 1024;

const _: () = assert!(MAX_LOCKED_PHI0_CACHE_BYTES == 12_582_912);

/// Configuration for the Sequential Wire-Snapped Constructive Strip Booster.
#[derive(Clone, Debug)]
pub struct ConstructiveBoosterConfig {
    /// Host `1x` sample rate in Hz (`48_000.0` canonical).
    pub sample_rate_hz: f64,
    /// Core oversampling factor (`2` = direct `DECIM47_LIVE` `2x`; `1` = `1x` bypass).
    pub oversample_factor: u16,
    /// Warmup host frames excluded from perceptual and Gram objectives (`64` default).
    pub warmup_frames: usize,
    /// `true` for stereo outputs (`false` activates `1 -> 1` 4-lane mono fast path).
    pub is_stereo: bool,
    /// Run `< 5 ms` ERB Vector Fitting pass-1 acoustic seeder before `Lite` (`true` default).
    pub run_erb_vector_fit: bool,
    /// Number of coupled `[L_4 -> M_4 -> L_5]` modal biquads fitted during Pass-1 (`8` default).
    pub vf_num_modal_biquads: usize,
    /// Maximum `[16, 32, 48, 64]` `1x` `T` reflection taps extracted during Pass-1 (`64` default).
    pub vf_max_t_reflections: usize,
    /// Empirical-Fisher `L-BFGS` steps for `Lite` (`t = 0`, `30..60` recommended).
    pub lite_lbfgs_steps: usize,
    /// Empirical-Fisher `L-BFGS` steps per candidate for `Full` / `Pro` / `Ultra` (`t = 1..3`).
    pub tier_lbfgs_steps: usize,
    /// Wire-snapped `fp16` `STE` polish iterations per tier (`4` default).
    pub ste_polish_steps: usize,
    /// Number of residual-seeded candidates sharded per incremental tier (`K <= 4`).
    pub candidates_per_tier: usize,
    /// Relative Cholesky ridge regularization for `VarPro` and `STAT` (`1e-6` default).
    pub ridge_rel: f64,
    /// Empirical phase coherence $\gamma_{\text{phase}}^2$ (`0.95` deterministic default).
    pub mean_gamma_phase_sq: f64,
    /// Deterministic multi-core parallel runner configuration (`0-ULP` `1`-vs-`N`-thread).
    pub parallel: ParallelRunnerConfig,
    /// Optional explicit stimulus framing (`period_fft_len`, `sample_range`, `excited_bins`)
    /// forwarded to Pass-1 ERB BLA estimation (`None` -> Hann-windowed Welch).
    pub bla_framing: Option<BlaStimulusFraming>,
    /// Optional precomputed Pass-1 [`ErbSpectrum2048`] evaluated over a full settled periodic
    /// regime (e.g. `16,384`-sample `Regime 1`) when `dry`/`target` use a shorter training window.
    pub precomputed_bla_spec: Option<ErbSpectrum2048>,
    /// Off-center stationary anchor-stem `H_BLA` spectra (`K_anchor` when `P >= 1`) used for
    /// cross-stem knob-invariant post-clip `[L_4 -> M_4 -> L_5]` extraction.
    pub anchor_bla_spectra: Vec<ErbSpectrum2048>,
    /// Optional Stage A `{T, P, Q}` physics seed model (`pooled_p`, `pooled_q`, `temporal_route`,
    /// `transport_quads`) handed off for coordinate refinement and boosting.
    pub initial_physics_seed: Option<Box<SonaV5ModelF64>>,
    /// Compiled `ControlClampDescriptorWire` descriptors (`P` parametric controls).
    /// When non-empty (`P > 0`), `ReferencePivot`-only pure-LTI strip-lock shortcuts are disabled
    /// so `Arena 0..3` preserve active nonlinear/SVF strip basis capacity for `Stage C` `GRA(u)`.
    pub controls: Vec<ControlClampDescriptorWire>,
    /// Optional full-coreset `[dry_l, dry_r, target_l_pdc, target_r_pdc]` evaluation audio
    /// guarding incremental tier monotonicity across regimes outside the `L-BFGS` fit window.
    pub cert_coreset_audio: Option<Box<[Vec<f64>; 4]>>,
    /// Lock direct-dry `G_di` (`col = 28`) strictly to `0.0` so `Strip 0` carries 100% of the
    /// signal through post-clip `[L_4 -> M_4 -> L_5]` on series `P >= 1` circuits (`false` default).
    pub lock_g_di_zero: bool,
    /// Lock bidirectional `D_0..D_3` to `identity()` and `L_1..L_5.{env_w_g, env_w_k}` to `0.0`
    /// on memoryless static circuits without time-varying envelope dynamics (`false` default).
    pub lock_dynamics_dormant: bool,
    /// Up to `3` diverse PDC-aligned off-pivot shared-`INPC` stems (`K_rep <= 4` including
    /// `ReferencePivot`) co-trained in Multi-RHS `VarPro` on `Tier::Lite` so shared `M_0..M_4`
    /// and `L/D/S` retain off-pivot control-mode leverage while locking `w_ro_lr` to stem `0`.
    pub multi_rhs_stems: Vec<MultiRhsAuxStem>,
}

impl Default for ConstructiveBoosterConfig {
    fn default() -> Self {
        Self {
            sample_rate_hz: 48_000.0,
            oversample_factor: 2,
            warmup_frames: 64,
            is_stereo: true,
            run_erb_vector_fit: true,
            vf_num_modal_biquads: STRIP_POST_S3_MODAL_BIQUADS,
            vf_max_t_reflections: NUM_SPARSE_ER_TAPS_ULTRA,
            lite_lbfgs_steps: 32,
            tier_lbfgs_steps: 20,
            ste_polish_steps: 4,
            candidates_per_tier: 4,
            ridge_rel: 1.0e-6,
            mean_gamma_phase_sq: 0.95,
            parallel: ParallelRunnerConfig::default(),
            bla_framing: None,
            precomputed_bla_spec: None,
            anchor_bla_spectra: Vec::new(),
            initial_physics_seed: None,
            controls: Vec::new(),
            cert_coreset_audio: None,
            lock_g_di_zero: false,
            lock_dynamics_dormant: false,
            multi_rhs_stems: Vec::new(),
        }
    }
}

/// Complete output of [`run_constructive_strip_booster`].
#[derive(Clone, Debug)]
pub struct ConstructiveBoosterResult {
    /// Final wire-snapped `SONA v5.0` model containing locked `Arena 0..3`.
    pub model: SonaV5ModelF64,
    /// Serialized `v5.0` `.dnam-bin` container bytes (`Lite ⊂ Full ⊂ Pro ⊂ Ultra`).
    pub dnam_bin: Vec<u8>,
    /// Frozen-feature Block-Triangular `uplo='U'` `STAT` sufficient statistics (`[30..226]`-D `<= 256`).
    pub stat_payload: BlockTriangularStatPayload,
    /// Exact wire-evaluated `8-Domain UATT` summaries for `[Lite, Full, Pro, Ultra]`.
    pub tier_summaries: [UattTierSummary; 4],
    /// Locked `Arena 0` `Phi_0` `f32` cache footprint in bytes (`<= 12 MiB`).
    pub phi0_cache_bytes: usize,
    /// Cached locked `Arena 0` `Phi_0` basis matrix (computed once after `Lite`, never recomputed).
    pub phi0_locked: SonaV5BasisMatrix,
    /// Result of `#3`'s JND-guarded `check_uatt_adjacent_monotone(&tier_summaries)`.
    pub adjacent_monotone_ok: bool,
}

/// Executes the full Sequential Wire-Snapped Constructive Strip Booster (`Lite -> Full -> Pro -> Ultra`)
/// on aligned stereo dry + target audio, emitting a wire-snapped `.dnam-bin` v5.0 container and
/// frozen-feature Block-Triangular `STAT` payload (`ref[train.pipeline.joint-qat-monotone-and-stat]`).
pub fn run_constructive_strip_booster(
    dry_l: &[f64],
    dry_r: &[f64],
    target_l: &[f64],
    target_r: &[f64],
    cfg: &ConstructiveBoosterConfig,
    runner: Option<&TrainRunner>,
) -> Result<ConstructiveBoosterResult, TrainError> {
    let n = dry_l
        .len()
        .min(dry_r.len())
        .min(target_l.len())
        .min(target_r.len());
    if n < 256 {
        return Err(TrainError::InvalidDimensions {
            context: "run_constructive_strip_booster: min frames",
            expected: 256,
            actual: n,
        });
    }
    let dl = &dry_l[..n];
    let dr = &dry_r[..n];
    let tl = &target_l[..n];
    let tr = &target_r[..n];

    let single_input = dl == dr;
    let dry_guide = build_dry_guide_signal(dl, dr, single_input);
    let uatt_eval = UattEvaluator::new(&dry_guide, tl, tr, cfg.sample_rate_hz, 0.0, cfg.is_stereo)?;
    let uatt_master_owned = build_aligned_master4x_uatt_evaluator(
        &dry_guide,
        tl,
        tr,
        cfg.sample_rate_hz,
        cfg.oversample_factor,
        cfg.is_stereo,
    )?;
    let uatt_master = uatt_master_owned.as_ref();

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

    // Pass-0: Apply optional Stage A `{T, P, Q}` physics seed and refine pooled coordinates.
    let full_pairs = StereoTrainingPairs {
        in_l: dl,
        in_r: dr,
        target_l: tl,
        target_r: tr,
    };
    let tpq_handoff = apply_and_refine_initial_physics_seed(&mut model, full_pairs, cfg)?;

    // Pass-1: < 5 ms ERB Vector Fitting acoustic seed into Strip 0 post-S_3 `[L_4 -> M_4 -> L_5]`
    // (`8` coupled modal biquads + algebraic `g0_lr` `HP_5` direct tap) and Arena 0 `1x` `T`
    // reflections (`0..16`), with Wiener-Hammerstein pre-clip (`L_0..L_1` `H_BLA / H_post`) vs.
    // post-clip (`H_post`) factorization and up to `64` reflections in `er_pool`.
    let mut acoustic_spec: Option<ErbSpectrum2048> = None;
    let mut wh_split: Option<WienerHammersteinSplitResult> = None;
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
    // Activate analytical PSS strictly on settled full-slice integer-period Regime-1 buffers
    // (`sample_range` covering `0..n`, excluding cold-start Period-0 warmup prefixes).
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
            && !seeding::stimulus_has_dynamic_level_spread(
                &dry_guide,
                cfg.warmup_frames,
                cfg.sample_rate_hz,
            ));

    // =========================================================================
    // Stage t = 0: Lite (Arena 0, Strip 0 + Lite reflections, K-candidate 0-ULP parallel)
    // =========================================================================
    let eval_lite_cfg = SonaV5EvalConfig {
        tier: Tier::Lite,
        sample_rate_hz: cfg.sample_rate_hz,
        oversample_factor: cfg.oversample_factor,
        pss_period_frames,
        ..SonaV5EvalConfig::default()
    };
    let mut lite_used_unity_g0 = false;
    let (mut cur_model, sum_lite) = if pass1_is_pure_lti {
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
            uatt_master,
            er_pool: &er_pool,
            multi_rhs_stems: &cfg.multi_rhs_stems,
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

    // Permanently lock Arena 0 and cache Phi_0 (< 12 MiB).
    let phi0_locked = extract_v5_basis_matrix_1x(&cur_model, dl, dr, &eval_lite_cfg)?;
    let phi0_cache_bytes = phi0_locked.f32_cache_bytes();

    // =========================================================================
    // Stages t = 1..3: Full (+1 strip), Pro (+2 strips), Ultra (+4 strips)
    // =========================================================================
    let use_acoustic_tier_unlock =
        pass1_modal_valid && lite_used_unity_g0 && acoustic_spec.is_some();
    let mut cert_gate = if use_acoustic_tier_unlock {
        let mut g = FullCoresetCertGate::from_config(cfg, n)?;
        if let Some(ref mut gate) = g {
            gate.record_accepted(&cur_model, Tier::Lite, cfg)?;
        }
        g
    } else {
        None
    };
    let mut summaries = Vec::with_capacity(4);
    summaries.push(sum_lite);

    for (prev_tier, tier) in [
        (Tier::Lite, Tier::Full),
        (Tier::Full, Tier::Pro),
        (Tier::Pro, Tier::Ultra),
    ] {
        let prev_eval_cfg = SonaV5EvalConfig {
            tier: prev_tier,
            sample_rate_hz: cfg.sample_rate_hz,
            oversample_factor: cfg.oversample_factor,
            pss_period_frames,
            ..SonaV5EvalConfig::default()
        };
        let prev_fwd = eval_v5_model_forward(&cur_model, dl, dr, &prev_eval_cfg)?;
        let res_l: Vec<f64> = (0..n).map(|i| tl[i] - prev_fwd.out_l[i]).collect();
        let res_r: Vec<f64> = (0..n).map(|i| tr[i] - prev_fwd.out_r[i]).collect();

        let eval_tier_cfg = SonaV5EvalConfig {
            tier,
            sample_rate_hz: cfg.sample_rate_hz,
            oversample_factor: cfg.oversample_factor,
            pss_period_frames,
            ..SonaV5EvalConfig::default()
        };
        let lower_cache = if pass1_is_pure_lti {
            None
        } else {
            LowerTierStripCache::build(&cur_model, dl, dr, &eval_tier_cfg)?
        };
        let tier_ctx = TierCandidateCtx {
            locked_base: &cur_model,
            lower_cache: lower_cache.as_ref(),
            dry_guide: &dry_guide,
            dry_l: dl,
            dry_r: dr,
            target_l: tl,
            target_r: tr,
            eval_cfg: eval_tier_cfg,
            uatt_live: Some(&uatt_eval),
            uatt_master,
            er_pool: &er_pool,
            multi_rhs_stems: &[],
            warmup: cfg.warmup_frames,
            is_stereo: cfg.is_stereo,
            opt_acoustic: !pass1_is_pure_lti
                && cfg.run_erb_vector_fit
                && pass1_modal_valid
                && !tpq_handoff.has_active_op_t
                && !er_pool.is_empty(),
            lock_g_di_zero: cfg.lock_g_di_zero,
            lock_dynamics_dormant: eff_lock_dynamics,
            lock_post_clip_tail: false,
            min_svf_k: 0.05,
            lbfgs_steps: cfg.tier_lbfgs_steps,
            ste_polish_steps: cfg.ste_polish_steps,
            ridge_rel: cfg.ridge_rel,
            mean_gamma_phase_sq: cfg.mean_gamma_phase_sq,
        };
        let prev_sum = summaries.last().expect("previous tier summary exists");

        // Evaluate both strip-residual candidates AND optional Pass-1 acoustic delta unlock
        // (for LTI cabinet/room targets where extra [16..64] T reflection taps and additive modal
        // strips reside in Full/Pro/Ultra) — accepting ONLY if JND-guarded monotonicity holds!
        // When Pass-1 already identified a pure LTI acoustic system (`<= -30 dB` complex fit),
        // constructively boost reflections and post-modal strips directly against `spec` so
        // Live-2x ADAA1 droop never induces spurious droop-compensating nonlinear strips.
        let prev_master_sum = eval_master4x_aligned_uatt(
            &cur_model,
            prev_tier,
            dl,
            dr,
            cfg.sample_rate_hz,
            cfg.oversample_factor,
            uatt_master,
        );
        let (mut next_model, mut next_sum) = if pass1_is_pure_lti {
            let mut z = cur_model.clone();
            zero_init_additive_tier(&mut z, tier);
            snap_tier_to_exact_wire(&mut z, tier)?;
            let fwd_z =
                eval_v5_model_forward_cached(&z, dl, dr, &eval_tier_cfg, lower_cache.as_ref())?;
            let sum_z = uatt_eval.evaluate(tier, &fwd_z.out_l, &fwd_z.out_r, false)?;
            (z, sum_z)
        } else {
            run_incremental_tier_stage(
                prev_sum,
                prev_master_sum.as_ref(),
                &res_l,
                &res_r,
                &tier_ctx,
                &uatt_eval,
                cfg.candidates_per_tier,
                cfg.parallel,
            )?
        };

        if pass1_modal_valid
            && lite_used_unity_g0
            && let Some(spec) = acoustic_spec.as_ref()
        {
            select_monotone_acoustic_tier_candidate(
                &mut next_model,
                &mut next_sum,
                &AcousticTierSelectionCtx {
                    cur_model: &cur_model,
                    prev_tier,
                    prev_sum,
                    prev_master_sum: prev_master_sum.as_ref(),
                    tier,
                    spec,
                    er_pool: &er_pool,
                    pass1_is_pure_lti,
                    train_pairs: StereoTrainingPairs {
                        in_l: dl,
                        in_r: dr,
                        target_l: tl,
                        target_r: tr,
                    },
                    eval_tier_cfg,
                    uatt_eval: &uatt_eval,
                    uatt_master,
                    cfg,
                },
                cert_gate.as_ref(),
            )?;
        }

        enforce_lower_tier_lock(&mut next_model, &cur_model, tier);
        if tier != Tier::Ultra
            && let Some(ref mut gate) = cert_gate
        {
            gate.record_accepted(&next_model, tier, cfg)?;
        }
        cur_model = next_model;
        summaries.push(next_sum);
    }

    let tier_summaries: [UattTierSummary; 4] =
        summaries.try_into().expect("four nested tiers Lite..Ultra");
    let adjacent_monotone_ok = check_uatt_adjacent_monotone(&tier_summaries);

    // Emit final frozen-feature Block-Triangular uplo='U' STAT payload & .dnam-bin v5.0 bytes.
    let eval_ultra_cfg = SonaV5EvalConfig {
        tier: Tier::Ultra,
        sample_rate_hz: cfg.sample_rate_hz,
        oversample_factor: cfg.oversample_factor,
        pss_period_frames,
        ..SonaV5EvalConfig::default()
    };
    let phi_ultra = extract_v5_basis_matrix_1x(&cur_model, dl, dr, &eval_ultra_cfg)?;
    let psi_ultra = filter_basis_by_t_reflections(&phi_ultra, &cur_model, &eval_ultra_cfg);
    let stat_payload = contract_v5_stat_from_basis(&psi_ultra, tl, tr, cfg.warmup_frames, runner)?;
    let dnam_bin = encode_v5_model_to_dnam_bin(&cur_model, Tier::Ultra)?;

    Ok(ConstructiveBoosterResult {
        model: cur_model,
        dnam_bin,
        stat_payload,
        tier_summaries,
        phi0_cache_bytes,
        phi0_locked,
        adjacent_monotone_ok,
    })
}

#[cfg(test)]
mod tests {
    use core::f64::consts::TAU;

    use crate::solver::model::encode_v5_model_to_arenas;
    use zerocopy::{FromZeros, IntoBytes};

    use super::*;

    #[test]
    fn test_constructive_booster_1_vs_4_thread_0ulp_parity_and_phi0_budget() {
        let sr = 48_000.0;
        let n = 1_024;
        let dry: Vec<f64> = (0..n)
            .map(|i| {
                let t = (i as f64) / sr;
                0.45 * (TAU * 220.0 * t).sin()
                    + 0.30 * (TAU * 690.0 * t).cos()
                    + 0.20 * (TAU * 1_850.0 * t).sin()
            })
            .collect();
        let target: Vec<f64> = dry.iter().map(|&x| (2.2 * x).tanh() * 0.7).collect();

        let base_cfg = ConstructiveBoosterConfig {
            sample_rate_hz: sr,
            oversample_factor: 1,
            warmup_frames: 64,
            is_stereo: false,
            run_erb_vector_fit: false,
            lite_lbfgs_steps: 4,
            tier_lbfgs_steps: 3,
            ste_polish_steps: 1,
            candidates_per_tier: 4,
            parallel: ParallelRunnerConfig::with_threads(1),
            ..ConstructiveBoosterConfig::default()
        };
        let res_1t =
            run_constructive_strip_booster(&dry, &dry, &target, &target, &base_cfg, None).unwrap();

        let mut cfg_4t = base_cfg;
        cfg_4t.parallel = ParallelRunnerConfig::with_threads(4);
        let res_4t =
            run_constructive_strip_booster(&dry, &dry, &target, &target, &cfg_4t, None).unwrap();

        // Exact 0-ULP 1-thread == 4-thread parity on final container bytes & tier scores!
        assert_eq!(res_1t.dnam_bin, res_4t.dnam_bin);
        assert!(res_1t.adjacent_monotone_ok);
        assert!(
            res_1t.phi0_cache_bytes < MAX_LOCKED_PHI0_CACHE_BYTES,
            "Phi_0 cache ({} B) must stay < 12 MiB",
            res_1t.phi0_cache_bytes
        );

        // Verify Arena 0 bytes match a standalone Lite export bit-for-bit!
        let arenas = encode_v5_model_to_arenas(&res_1t.model, Tier::Ultra);
        let mut lite_only = res_1t.model.clone();
        for t in [Tier::Full, Tier::Pro, Tier::Ultra] {
            zero_init_additive_tier(&mut lite_only, t);
        }
        let arenas_lite = encode_v5_model_to_arenas(&lite_only, Tier::Ultra);
        assert_eq!(arenas.arena0.as_bytes(), arenas_lite.arena0.as_bytes());
    }

    #[test]
    fn test_constructive_booster_sub_unity_g0_and_zero_direct_tap_bandpass() {
        let sr = 48_000.0;
        let n = 4_096;
        let pdc = crate::solver::eval::CORE_PDC_LIVE_2X;
        let mut s_rng = 0x5EED_CAFE_1234_5678_u64;
        let mut dry = vec![0.0_f64; n];
        for v in &mut dry {
            s_rng = s_rng
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let u = ((s_rng >> 11) as f64) / ((1_u64 << 53) as f64);
            *v = 0.4 * (2.0 * u - 1.0);
        }
        // Smooth cosine fade-out + 512-sample decay tail for zero-wraparound FFT BLA estimation.
        for k in 0..128 {
            let fade = 0.5 * (1.0 + (core::f64::consts::PI * (k as f64) / 128.0).cos());
            dry[n - 640 + k] *= fade;
        }
        dry[n - 512..].fill(0.0);

        // 1. Sub-unity cabinet (g_0 = 0.20) with coupled `[L_4 -> M_4 -> L_5]` resonant biquad + reflection tap.
        let mut ref_m = SonaV5ModelF64::new(sr);
        ref_m.oversample_factor = 2;
        set_strip_unity_passthrough(&mut ref_m.strips[0]);
        crate::solver::vector_fit::project_coupled_modal_into_strip_l45(
            &mut ref_m.strips[0],
            [0.20, 0.20],
            &[crate::solver::vector_fit::CoupledModalBiquadF64 {
                log2_fc_hz: 240.0_f64.log2(),
                k: 0.32,
                b_gamma: 1.0,
                w_lp_l: 0.06,
                w_lp_r: 0.06,
                w_bp_l: -0.036,
                w_bp_r: -0.036,
            }],
        );
        ref_m.t_reflections[0] = SparseErTapF64 {
            delay_samples_48k: 12.0,
            gain_l: 0.22,
            gain_r: 0.22,
            damp_log2_fc_hz: 12.5,
        };
        let fwd_sub = eval_v5_model_forward(
            &ref_m,
            &dry,
            &dry,
            &SonaV5EvalConfig {
                tier: Tier::Lite,
                sample_rate_hz: sr,
                oversample_factor: 2,
                ..SonaV5EvalConfig::default()
            },
        )
        .unwrap();
        let cfg_sub = ConstructiveBoosterConfig {
            sample_rate_hz: sr,
            oversample_factor: 2,
            warmup_frames: 64,
            is_stereo: false,
            run_erb_vector_fit: true,
            lite_lbfgs_steps: 2,
            tier_lbfgs_steps: 1,
            ste_polish_steps: 0,
            candidates_per_tier: 1,
            parallel: ParallelRunnerConfig::with_threads(2),
            ..ConstructiveBoosterConfig::default()
        };
        let res_sub = run_constructive_strip_booster(
            &dry,
            &dry,
            &fwd_sub.out_l,
            &fwd_sub.out_r,
            &cfg_sub,
            None,
        )
        .unwrap();
        assert!(res_sub.adjacent_monotone_ok);
        assert!(
            res_sub.tier_summaries[0].domains.phase_lock_db <= -30.0
                && res_sub.tier_summaries[3].domains.phase_lock_db <= -30.0,
            "sub-unity g_0=0.20 cabinet must clear <= -30 dB, got Lite={:.2} Ultra={:.2}",
            res_sub.tier_summaries[0].domains.phase_lock_db,
            res_sub.tier_summaries[3].domains.phase_lock_db
        );

        // 2. Zero-direct-tap steep brickwall bandpass (8-pole 450 Hz HP + 8-pole 800 Hz LP):
        //    routes algebraically to Strip 0 linear cascaded SVF seeding and clears < -12 dB!
        let r_hp = (-TAU * 450.0 / sr).exp();
        let r_lp = (-TAU * 800.0 / sr).exp();
        let (mut s_hp8, mut s_lp8) = ([0.0_f64; 8], [0.0_f64; 8]);
        let mut bp_phys = vec![0.0_f64; n];
        for (i, &x) in dry.iter().enumerate() {
            let mut v = x;
            for st in &mut s_hp8 {
                let lp = (1.0 - r_hp) * v + r_hp * *st;
                *st = lp;
                v -= lp;
            }
            for st in &mut s_lp8 {
                *st = (1.0 - r_lp) * v + r_lp * *st;
                v = *st;
            }
            bp_phys[i] = 3.5 * v;
        }
        let mut bp_tgt = vec![0.0_f64; n];
        bp_tgt[pdc..n].copy_from_slice(&bp_phys[..n - pdc]);
        let cfg_bp = ConstructiveBoosterConfig {
            sample_rate_hz: sr,
            oversample_factor: 2,
            warmup_frames: 64,
            is_stereo: false,
            run_erb_vector_fit: true,
            lite_lbfgs_steps: 10,
            tier_lbfgs_steps: 6,
            ste_polish_steps: 1,
            candidates_per_tier: 2,
            parallel: ParallelRunnerConfig::with_threads(2),
            ..ConstructiveBoosterConfig::default()
        };
        let res_bp =
            run_constructive_strip_booster(&dry, &dry, &bp_tgt, &bp_tgt, &cfg_bp, None).unwrap();
        assert!(res_bp.adjacent_monotone_ok);
        assert!(
            res_bp.tier_summaries[3].domains.phase_lock_db <= -12.0,
            "zero-direct-tap brickwall bandpass must clear <= -12 dB PhaseLock, got {:?}",
            res_bp
                .tier_summaries
                .iter()
                .map(|s| s.domains.phase_lock_db)
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn test_parametric_mild_reference_pivot_preserves_nonlinear_strip_and_monotone_scores() {
        let sr = 48_000.0;
        let n = 2_048;
        let pdc = crate::solver::eval::CORE_PDC_LIVE_2X;
        let dry: Vec<f64> = (0..n)
            .map(|i| {
                let t = (i as f64) / sr;
                let env = if i + 256 < n { 1.0 } else { 0.0 };
                env * (0.28 * (TAU * 185.0 * t).sin()
                    + 0.22 * (TAU * 610.0 * t).cos()
                    + 0.14 * (TAU * 2_150.0 * t).sin())
            })
            .collect();
        // Mild ReferencePivot cubic saturation (`<= -40 dB` nonlinear residual) shifted by Live-2x PDC.
        let mut target = vec![0.0_f64; n];
        for i in pdc..n {
            let x = dry[i - pdc];
            target[i] = 0.85 * (x - 0.02 * x * x * x);
        }

        let cfg_param = ConstructiveBoosterConfig {
            sample_rate_hz: sr,
            oversample_factor: 2,
            warmup_frames: 64,
            is_stereo: false,
            run_erb_vector_fit: true,
            lite_lbfgs_steps: 3,
            tier_lbfgs_steps: 2,
            ste_polish_steps: 0,
            candidates_per_tier: 2,
            parallel: ParallelRunnerConfig::with_threads(2),
            controls: vec![ControlClampDescriptorWire::new_zeroed()],
            ..ConstructiveBoosterConfig::default()
        };
        let res_param =
            run_constructive_strip_booster(&dry, &dry, &target, &target, &cfg_param, None).unwrap();
        assert_eq!(res_param.model.controls.len(), 1);
        assert!(res_param.adjacent_monotone_ok);
        // Strip 0 must NOT be collapsed to a pure linear unity wire (`drive == 0, lin_mix == 1`).
        let s0 = &res_param.model.strips[0].stages_s[0];
        assert!(
            s0.drive.iter().any(|&d| d > 1.0e-3) && s0.lin_mix.iter().any(|&m| m < 0.999),
            "parametric P>0 target must preserve nonlinear Strip 0 capacity: drive={:?}, lin_mix={:?}",
            s0.drive,
            s0.lin_mix
        );
        for pair in res_param.tier_summaries.windows(2) {
            assert!(
                pair[1].composite_score(false, false)
                    <= pair[0].composite_score(false, false) + 1.0e-4,
                "composite UattScore regressed across tiers: {:.6} -> {:.6}",
                pair[0].composite_score(false, false),
                pair[1].composite_score(false, false)
            );
        }

        // Fixed zero-control (`P == 0`) run on the same mild/LTI-like target enforces strict
        // composite-score non-regression across Full..Ultra acoustic unlocks.
        let mut cfg_fixed = cfg_param;
        cfg_fixed.controls.clear();
        let res_fixed =
            run_constructive_strip_booster(&dry, &dry, &target, &target, &cfg_fixed, None).unwrap();
        assert!(res_fixed.adjacent_monotone_ok);
        for pair in res_fixed.tier_summaries.windows(2) {
            assert!(
                pair[1].composite_score(false, false)
                    <= pair[0].composite_score(false, false) + 1.0e-4,
                "fixed P=0 composite UattScore regressed across tiers: {:.6} -> {:.6}",
                pair[0].composite_score(false, false),
                pair[1].composite_score(false, false)
            );
        }
    }
}
