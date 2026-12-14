//! Sequential Wire-Snapped Constructive Strip Booster (`Lite -> Full -> Pro -> Ultra`, `[1, 2, 4, 8]`
//! strips) with `< 12 MiB` locked `Phi_0` cache, deterministic `0-ULP` multi-core candidate sharding,
//! JND-guarded adjacent-tier monotonicity (`check_uatt_adjacent_monotone`), and frozen-feature
//! Block-Triangular `STAT` emission (`ADR-0030`, `REQ-5.3`, `REQ-5.6`,
//! `ref[train.pipeline.joint-qat-monotone-and-stat]`).

mod cert_gate;
mod params;
mod seeding;
mod tier_stage;
mod wire_snap;

use dnam_kernels::OS_RATE_THRESH_192K_352K8_HZ;
use dnam_vm::Tier;
use dnam_vm::bin::{
    ControlClampDescriptorWire, DNBN_FLAG_SINGLE_INPUT, DNBN_FLAG_STEREO_OUT,
    STRIP_POST_S3_MODAL_BIQUADS,
};

use crate::error::TrainError;
use crate::perceptual::loss::build_dry_guide_signal;
use crate::perceptual::uatt::{UattEvaluator, UattTierSummary, check_uatt_adjacent_monotone};
use crate::runner::TrainRunner;
use crate::runner::parallel::{ParallelRunnerConfig, deterministic_map_ordered};
use crate::solver::eval::{
    CORE_PDC_BYPASS_1X, CORE_PDC_LIVE_2X, LowerTierStripCache, SonaV5EvalConfig,
    eval_v5_model_forward, eval_v5_model_forward_cached,
};
use crate::solver::model::{
    NUM_SPARSE_ER_TAPS_ULTRA, SonaV5ModelF64, SparseErTapF64, StereoTrainingPairs,
    encode_v5_model_to_dnam_bin,
};
use crate::solver::stat::{BlockTriangularStatPayload, contract_v5_stat_from_basis};
use crate::solver::varpro::{
    SonaV5BasisMatrix, extract_v5_basis_matrix_1x, filter_basis_by_t_reflections,
};
use crate::solver::vector_fit::{BlaStimulusFraming, ErbSpectrum2048, ErbVectorFitConfig};

use cert_gate::{
    AcousticTierSelectionCtx, FullCoresetCertGate, select_monotone_acoustic_tier_candidate,
};

pub use params::{
    EmpiricalFisherLbfgs, KREIN_CAYLEY_M4_DIM, TierParamMask, decode_contractive_m4,
    encode_contractive_m4, pack_tier_grads, pack_tier_params, pullback_contractive_m4,
    spectral_norm_4x4, unpack_tier_params,
};
pub use seeding::{
    SEEDED_M_INTERIOR_DIAG, STAGGERED_D_DEFAULT_KNEE, STAGGERED_D_DEFAULT_L_SCALE,
    STAGGERED_D_DEFAULT_THETA_LIN, STAGGERED_D_TAU_INV_HZ, STAGGERED_D_TAU_SECONDS,
    find_top_erb_residual_peaks, seed_staggered_dynamic_stage, seed_strip_staggered_m_and_d,
};
pub use wire_snap::{
    enforce_lower_tier_lock, set_strip_unity_passthrough, set_strip_unity_passthrough_with_gain,
    snap_tier_to_exact_wire, tier_new_er_range, tier_new_strip_range, tier_new_t_refl_range,
    zero_init_additive_tier,
};

use seeding::{
    apply_post_modal_fit_to_model, eval_master4x_aligned_uatt, seed_broadband_modulatable_strip,
    seed_linear_svf_strip_from_spectrum, seed_pass1_acoustic_spectrum_and_model,
    seed_strip_at_erb_peak,
};
use tier_stage::{TierCandidateCtx, optimize_single_tier_candidate, run_incremental_tier_stage};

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
    /// Compiled `ControlClampDescriptorWire` descriptors (`P` parametric controls).
    /// When non-empty (`P > 0`), `StarCenter`-only pure-LTI strip-lock shortcuts are disabled
    /// so `Arena 0..3` preserve active nonlinear/SVF strip basis capacity for `Stage C` `GRA(u)`.
    pub controls: Vec<ControlClampDescriptorWire>,
    /// Optional full-coreset `[dry_l, dry_r, target_l_pdc, target_r_pdc]` evaluation audio
    /// guarding incremental tier monotonicity across regimes outside the `L-BFGS` fit window.
    pub cert_coreset_audio: Option<Box<[Vec<f64>; 4]>>,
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
            controls: Vec::new(),
            cert_coreset_audio: None,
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
    let pdc_live = crate::solver::eval::CORE_PDC_LIVE_2X;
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

    // Pass-1: < 5 ms ERB Vector Fitting acoustic seed into Strip 0 post-S_3 `[L_4 -> M_4 -> L_5]`
    // (`8` coupled modal biquads + algebraic `g0_lr` `HP_5` direct tap) and Arena 0 `1x` `T`
    // reflections (`0..16`), keeping up to `64` detected reflections in `er_pool` for incremental
    // `Full` (`16..32`), `Pro` (`32..48`), and `Ultra` (`48..64`) unlocks.
    let mut acoustic_spec: Option<ErbSpectrum2048> = None;
    let mut er_pool: Vec<SparseErTapF64> = Vec::new();
    let mut pass1_fit_opt = None;
    let mut pass1_modal_valid = false;
    let mut pass1_is_pure_lti = false;
    if cfg.run_erb_vector_fit {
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
        let (spec, fit_lite) = seed_pass1_acoustic_spectrum_and_model(
            &mut model,
            cfg.precomputed_bla_spec.as_ref(),
            StereoTrainingPairs {
                in_l: dl,
                in_r: dr,
                target_l: tl,
                target_r: tr,
            },
            StereoTrainingPairs {
                in_l: dl_ac,
                in_r: dr_ac,
                target_l: tl_ac,
                target_r: tr_ac,
            },
            &vf_lite_cfg,
        )?;
        pass1_modal_valid = fit_lite.modal_valid;
        er_pool = fit_lite.er_pool.clone();
        pass1_fit_opt = Some(fit_lite);
        for t in [Tier::Full, Tier::Pro, Tier::Ultra] {
            zero_init_additive_tier(&mut model, t);
        }

        // Verify pure-LTI time-domain purity on fixed zero-control (`P == 0`) targets without
        // contaminating Arena 0 with higher-tier modes. Parametric (`P > 0`) targets retain
        // nonlinear Strip 0..7 modulation capacity.
        if model.controls.is_empty() && pass1_modal_valid {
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
            pass1_is_pure_lti = sum_l.domains.phase_lock_db <= -30.0;
        }
        acoustic_spec = Some(spec);
    }

    let pass1_lite_acoustic = model.clone();

    // =========================================================================
    // Stage t = 0: Lite (Arena 0, Strip 0 + Lite reflections, K-candidate 0-ULP parallel)
    // =========================================================================
    let eval_lite_cfg = SonaV5EvalConfig {
        tier: Tier::Lite,
        sample_rate_hz: cfg.sample_rate_hz,
        oversample_factor: cfg.oversample_factor,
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
        let lite_ctx = TierCandidateCtx {
            locked_base: &model,
            lower_cache: None,
            dry_guide: &dry_guide,
            dry_l: dl,
            dry_r: dr,
            target_l: tl,
            target_r: tr,
            eval_cfg: eval_lite_cfg,
            uatt_master: uatt_master.as_ref(),
            warmup: cfg.warmup_frames,
            is_stereo: cfg.is_stereo,
            opt_acoustic: cfg.run_erb_vector_fit && pass1_modal_valid,
            lbfgs_steps: cfg.lite_lbfgs_steps,
            ste_polish_steps: cfg.ste_polish_steps,
            ridge_rel: cfg.ridge_rel,
            mean_gamma_phase_sq: cfg.mean_gamma_phase_sq,
        };
        let k_lite = cfg.candidates_per_tier.clamp(1, 4);
        let zero_direct_tap = cfg.run_erb_vector_fit && !pass1_modal_valid;
        let add_unseeded_post_cand = !zero_direct_tap && cfg.run_erb_vector_fit;
        let add_broadband_mod_cand =
            !model.controls.is_empty() && !zero_direct_tap && cfg.run_erb_vector_fit;
        let broadband_mod_idx = k_lite + usize::from(add_unseeded_post_cand);
        let total_lite =
            k_lite + usize::from(add_unseeded_post_cand) + usize::from(add_broadband_mod_cand);
        let pass1_l4 = model.strips[0].stages_l[4];
        let pass1_m4 = model.strips[0].stages_m[4];
        let pass1_l5 = model.strips[0].stages_l[5];
        let pass1_b_modal = model.strips[0].post_s3_b_modal;
        let lite_results = deterministic_map_ordered(total_lite, cfg.parallel, |c_idx| {
            let mut lite_seed = model.clone();
            let mut cand_ctx = lite_ctx;
            if zero_direct_tap
                && c_idx < 2
                && let Some(spec) = acoustic_spec.as_ref()
            {
                seed_linear_svf_strip_from_spectrum(
                    &mut lite_seed.strips[0],
                    spec,
                    c_idx,
                    cfg.sample_rate_hz,
                );
            } else if add_unseeded_post_cand && c_idx == k_lite {
                lite_seed.t_reflections.fill(Default::default());
                cand_ctx.opt_acoustic = false;
                seed_strip_at_erb_peak(
                    &mut lite_seed.strips[0],
                    lite_peaks[1 % lite_peaks.len()],
                    1,
                    cfg.sample_rate_hz,
                    false,
                );
            } else if add_broadband_mod_cand && c_idx == broadband_mod_idx {
                seed_broadband_modulatable_strip(&mut lite_seed.strips[0], cfg.sample_rate_hz);
                if pass1_modal_valid {
                    lite_seed.strips[0].stages_l[4] = pass1_l4;
                    lite_seed.strips[0].stages_m[4] = pass1_m4;
                    lite_seed.strips[0].stages_l[5] = pass1_l5;
                    lite_seed.strips[0].post_s3_b_modal = pass1_b_modal;
                }
            } else {
                seed_strip_at_erb_peak(
                    &mut lite_seed.strips[0],
                    lite_peaks[c_idx % lite_peaks.len()],
                    c_idx,
                    cfg.sample_rate_hz,
                    false,
                );
                if pass1_modal_valid {
                    lite_seed.strips[0].stages_l[4] = pass1_l4;
                    lite_seed.strips[0].stages_m[4] = pass1_m4;
                    lite_seed.strips[0].stages_l[5] = pass1_l5;
                    lite_seed.strips[0].post_s3_b_modal = pass1_b_modal;
                }
            }
            optimize_single_tier_candidate(lite_seed, &cand_ctx, &uatt_eval, None, None)
        })?;
        let mut lite_iter = lite_results.into_iter();
        let (mut best_m, mut best_s) = lite_iter.next().expect("k_lite >= 1");
        for (m, s) in lite_iter {
            if s.composite_score(cfg.is_stereo, false)
                < best_s.composite_score(cfg.is_stereo, false)
            {
                best_m = m;
                best_s = s;
            }
        }
        if model.controls.is_empty() && cfg.run_erb_vector_fit && pass1_modal_valid {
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
    let mut cert_gate = FullCoresetCertGate::from_config(cfg, n)?;
    if let Some(ref mut gate) = cert_gate {
        gate.record_accepted(&cur_model, Tier::Lite, cfg)?;
    }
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
            ..SonaV5EvalConfig::default()
        };
        let prev_fwd = eval_v5_model_forward(&cur_model, dl, dr, &prev_eval_cfg)?;
        let res_l: Vec<f64> = (0..n).map(|i| tl[i] - prev_fwd.out_l[i]).collect();
        let res_r: Vec<f64> = (0..n).map(|i| tr[i] - prev_fwd.out_r[i]).collect();

        let eval_tier_cfg = SonaV5EvalConfig {
            tier,
            sample_rate_hz: cfg.sample_rate_hz,
            oversample_factor: cfg.oversample_factor,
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
            uatt_master: uatt_master.as_ref(),
            warmup: cfg.warmup_frames,
            is_stereo: cfg.is_stereo,
            opt_acoustic: false,
            lbfgs_steps: cfg.tier_lbfgs_steps,
            ste_polish_steps: cfg.ste_polish_steps,
            ridge_rel: cfg.ridge_rel,
            mean_gamma_phase_sq: cfg.mean_gamma_phase_sq,
        };
        let prev_sum = summaries.last().expect("previous tier summary exists");

        // Evaluate both strip-residual candidates AND optional Pass-1 acoustic delta unlock
        // (for LTI cabinet/room targets where extra L_modal/T_dense/T_sparse_ER slots reside in
        // Full/Pro/Ultra) — accepting ONLY if JND-guarded monotonicity holds!
        // When Pass-1 already identified a pure LTI acoustic system (`<= -30 dB` complex fit),
        // constructively boost Node 2 directly against `spec` so Live-2x ADAA1 droop never
        // induces spurious droop-compensating nonlinear strips that would over-boost Master 4x.
        let prev_master_sum = eval_master4x_aligned_uatt(
            &cur_model,
            prev_tier,
            dl,
            dr,
            cfg.sample_rate_hz,
            cfg.oversample_factor,
            uatt_master.as_ref(),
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
                    uatt_master: uatt_master.as_ref(),
                    cfg,
                },
                cert_gate.as_ref(),
            )?;
        }

        enforce_lower_tier_lock(&mut next_model, &cur_model, tier);
        if let Some(ref mut gate) = cert_gate {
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
    fn test_parametric_mild_star_center_preserves_nonlinear_strip_and_monotone_scores() {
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
        // Mild StarCenter cubic saturation (`<= -40 dB` nonlinear residual) shifted by Live-2x PDC.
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
