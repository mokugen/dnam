//! Sequential Wire-Snapped Constructive Strip Booster (`Lite -> Full -> Pro -> Ultra`, `[1, 2, 4, 8]`
//! strips) with `< 12 MiB` locked `Phi_0` cache, deterministic `0-ULP` multi-core candidate sharding,
//! JND-guarded adjacent-tier monotonicity (`check_uatt_adjacent_monotone`), and frozen-feature
//! Block-Triangular `STAT` emission (`ADR-0030`, `REQ-5.3`, `REQ-5.6`,
//! `ref[train.pipeline.joint-qat-monotone-and-stat]`).

mod params;
mod tier_stage;
mod wire_snap;

use dnam_vm::Tier;
use dnam_vm::bin::{DNBN_FLAG_SINGLE_INPUT, DNBN_FLAG_STEREO_OUT};

use crate::error::TrainError;
use crate::perceptual::loss::build_dry_guide_signal;
use crate::perceptual::uatt::{UattEvaluator, UattTierSummary, check_uatt_adjacent_monotone};
use crate::runner::TrainRunner;
use crate::runner::parallel::ParallelRunnerConfig;
use crate::solver::eval::{SonaV5EvalConfig, eval_v5_model_forward};
use crate::solver::model::{SonaV5ModelF64, encode_v5_model_to_dnam_bin};
use crate::solver::stat::{BlockTriangularStatPayload, contract_v5_stat_from_basis};
use crate::solver::varpro::{
    SonaV5BasisMatrix, extract_v5_basis_matrix_1x, filter_basis_by_node2_acoustic,
};
use crate::solver::vector_fit::{ErbVectorFitConfig, seed_v5_acoustic_and_temporal_from_audio};

pub use params::{
    EmpiricalFisherLbfgs, TierParamMask, pack_tier_grads, pack_tier_params, unpack_tier_params,
};
pub use tier_stage::find_top_erb_residual_peaks;
pub use wire_snap::{
    enforce_lower_tier_lock, snap_tier_to_exact_wire, tier_new_er_range, tier_new_l_modal_range,
    tier_new_strip_range, tier_new_t_dense_range, zero_init_additive_tier,
};

use tier_stage::{
    TierCandidateCtx, optimize_single_tier_candidate, run_incremental_tier_stage,
    seed_strip_at_erb_peak,
};

/// Maximum locked `Arena 0` `Phi_0` `f32` feature-cache footprint (`12 MiB` budget per `ADR-0030`).
pub const MAX_LOCKED_PHI0_CACHE_BYTES: usize = 12 * 1024 * 1024;

const _: () = assert!(MAX_LOCKED_PHI0_CACHE_BYTES == 12_582_912);

/// Configuration for the Sequential Wire-Snapped Constructive Strip Booster.
#[derive(Clone, Copy, Debug)]
pub struct ConstructiveBoosterConfig {
    /// Host `1x` sample rate in Hz (`48_000.0` canonical).
    pub sample_rate_hz: f64,
    /// Core oversampling factor (`2` = direct `HB31_LIVE` `2x`; `1` = `1x` bypass).
    pub oversample_factor: u16,
    /// Warmup host frames excluded from perceptual and Gram objectives (`64` default).
    pub warmup_frames: usize,
    /// `true` for stereo outputs (`false` activates `1 -> 1` 4-lane mono fast path).
    pub is_stereo: bool,
    /// Run `< 5 ms` ERB Vector Fitting pass-1 acoustic seeder before `Lite` (`true` default).
    pub run_erb_vector_fit: bool,
    /// Number of `L_modal` biquads fitted during Pass-1 ERB Vector Fitting (`16` default).
    pub vf_num_l_modal: usize,
    /// Number of `T_dense` taps fitted during Pass-1 ERB Vector Fitting (`64` default).
    pub vf_num_t_dense: usize,
    /// Maximum `T_sparse_ER` taps fitted during Pass-1 ERB Vector Fitting (`16` default).
    pub vf_max_sparse_er: usize,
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
}

impl Default for ConstructiveBoosterConfig {
    fn default() -> Self {
        Self {
            sample_rate_hz: 48_000.0,
            oversample_factor: 2,
            warmup_frames: 64,
            is_stereo: true,
            run_erb_vector_fit: true,
            vf_num_l_modal: 16,
            vf_num_t_dense: 64,
            vf_max_sparse_er: 16,
            lite_lbfgs_steps: 32,
            tier_lbfgs_steps: 20,
            ste_polish_steps: 4,
            candidates_per_tier: 4,
            ridge_rel: 1.0e-6,
            mean_gamma_phase_sq: 0.95,
            parallel: ParallelRunnerConfig::default(),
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
    /// Frozen-feature Block-Triangular `uplo='U'` `STAT` sufficient statistics (`194`-D `<= 256`).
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

    let mut model = SonaV5ModelF64::new(cfg.sample_rate_hz);
    model.oversample_factor = cfg.oversample_factor;
    model.header_flags = if cfg.is_stereo {
        DNBN_FLAG_STEREO_OUT
    } else {
        0
    } | if single_input {
        DNBN_FLAG_SINGLE_INPUT
    } else {
        0
    };

    // Pass-1: < 5 ms ERB Vector Fitting acoustic seed (L_modal, T_dense, T_sparse_ER) into model.
    if cfg.run_erb_vector_fit {
        let vf_cfg = ErbVectorFitConfig {
            num_l_modal: cfg.vf_num_l_modal.min(32),
            num_t_dense: cfg.vf_num_t_dense.min(128),
            max_sparse_er: cfg.vf_max_sparse_er.min(32),
            core_os_delay_samples: if cfg.oversample_factor >= 2 {
                16.0
            } else {
                0.0
            },
            ..ErbVectorFitConfig::default()
        };
        let _ = seed_v5_acoustic_and_temporal_from_audio(&mut model, dl, dr, tl, tr, &vf_cfg)?;
    }

    // Preserve any Pass-1 full-order acoustic slots outside Lite so later tiers can opt into them,
    // while strictly zeroing additive delta slots during Lite -> Full -> Pro -> Ultra construction.
    let pass1_acoustic = model.clone();

    // =========================================================================
    // Stage t = 0: Lite (Arena 0, Strip 0 + Lite acoustic slice)
    // =========================================================================
    let eval_lite_cfg = SonaV5EvalConfig {
        tier: Tier::Lite,
        sample_rate_hz: cfg.sample_rate_hz,
        oversample_factor: cfg.oversample_factor,
        ..SonaV5EvalConfig::default()
    };
    let lite_peaks = find_top_erb_residual_peaks(tl, tr, cfg.sample_rate_hz, cfg.warmup_frames);
    let mut lite_seed = model.clone();
    seed_strip_at_erb_peak(
        &mut lite_seed.strips[0],
        lite_peaks[0],
        0,
        cfg.sample_rate_hz,
    );
    // Keep identity fallback in case acoustic-only path already clears the target.
    let lite_ctx = TierCandidateCtx {
        locked_base: &model,
        dry_guide: &dry_guide,
        dry_l: dl,
        dry_r: dr,
        target_l: tl,
        target_r: tr,
        eval_cfg: eval_lite_cfg,
        warmup: cfg.warmup_frames,
        is_stereo: cfg.is_stereo,
        opt_acoustic: true,
        lbfgs_steps: cfg.lite_lbfgs_steps,
        ste_polish_steps: cfg.ste_polish_steps,
        ridge_rel: cfg.ridge_rel,
        mean_gamma_phase_sq: cfg.mean_gamma_phase_sq,
    };
    let (mut cur_model, sum_lite) =
        optimize_single_tier_candidate(lite_seed, &lite_ctx, &uatt_eval)?;

    // Permanently lock Arena 0 and cache Phi_0 (< 12 MiB).
    let phi0_locked = extract_v5_basis_matrix_1x(&cur_model, dl, dr, &eval_lite_cfg)?;
    let phi0_cache_bytes = phi0_locked.f32_cache_bytes();

    // =========================================================================
    // Stages t = 1..3: Full (+1 strip), Pro (+2 strips), Ultra (+4 strips)
    // =========================================================================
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
        let tier_ctx = TierCandidateCtx {
            locked_base: &cur_model,
            dry_guide: &dry_guide,
            dry_l: dl,
            dry_r: dr,
            target_l: tl,
            target_r: tr,
            eval_cfg: eval_tier_cfg,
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
        let (mut next_model, mut next_sum) = run_incremental_tier_stage(
            prev_sum,
            &res_l,
            &res_r,
            &tier_ctx,
            &uatt_eval,
            cfg.candidates_per_tier,
            cfg.parallel,
        )?;

        if cfg.run_erb_vector_fit {
            let mut ac_cand = cur_model.clone();
            zero_init_additive_tier(&mut ac_cand, tier);
            for k in tier_new_t_dense_range(tier) {
                ac_cand.t_dense_l[k] = pass1_acoustic.t_dense_l[k];
                ac_cand.t_dense_r[k] = pass1_acoustic.t_dense_r[k];
            }
            for m in tier_new_l_modal_range(tier) {
                ac_cand.l_modal[m] = pass1_acoustic.l_modal[m];
            }
            for r in tier_new_er_range(tier) {
                ac_cand.t_sparse_er[r] = pass1_acoustic.t_sparse_er[r];
            }
            enforce_lower_tier_lock(&mut ac_cand, &cur_model, tier);
            snap_tier_to_exact_wire(&mut ac_cand, tier)?;
            let fwd_ac = eval_v5_model_forward(&ac_cand, dl, dr, &eval_tier_cfg)?;
            let sum_ac = uatt_eval.evaluate(tier, &fwd_ac.out_l, &fwd_ac.out_r, false)?;
            if crate::perceptual::uatt::is_uatt_pair_monotone(prev_sum, &sum_ac)
                && sum_ac.composite_score(cfg.is_stereo, false)
                    < next_sum.composite_score(cfg.is_stereo, false)
            {
                next_model = ac_cand;
                next_sum = sum_ac;
            }
        }

        enforce_lower_tier_lock(&mut next_model, &cur_model, tier);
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
    let psi_ultra = filter_basis_by_node2_acoustic(&phi_ultra, &cur_model, &eval_ultra_cfg);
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
    use zerocopy::IntoBytes;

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
}
