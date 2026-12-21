//! Single-tier constructive boosting stage (`K <= 4` deterministic `0-ULP` parallel candidate
//! evaluation via `runner::parallel`, reduced-manifold Envelope-Theorem `VarPro` + Empirical-Fisher
//! `L-BFGS` + wire-snapped `STE` polish, mode-matched `Master 4x` `VarPro` readout projection, and
//! JND-guarded `is_uatt_pair_monotone` acceptance; `ADR-0030`, `REQ-5.5`,
//! `ref[train.pipeline.backbone-trajectory-opt]`, `ref[train.pipeline.joint-qat-monotone-and-stat]`).

mod reduced_opt;
mod s3_homotopy;

pub use s3_homotopy::{
    S3_HOMOTOPY_MAX_G_DI_ENERGY_FRAC, S3_HOMOTOPY_MIN_HF_ROLLOFF_DB, S3_HOMOTOPY_PLATEAU_BETAS,
    S3_WIENER_MIN_REL_FLOOR, S3HomotopyContext, S3HomotopyEval, S3HomotopyGate,
    s3_homotopy_beta_for_step,
};

use dnam_vm::Tier;

use crate::error::TrainError;
use crate::perceptual::uatt::{UattEvaluator, UattTierSummary, is_uatt_pair_monotone};
use crate::runner::parallel::{ParallelRunnerConfig, deterministic_map_ordered};
use crate::solver::eval::{
    LowerTierStripCache, SonaV5EvalConfig, eval_v5_model_forward_cached,
    extract_v5_basis_matrix_1x_cached,
};
use crate::solver::model::{SonaV5ModelF64, SparseErTapF64, StereoTrainingPairs, StripDStageF64};
use crate::solver::varpro::{
    MultiRhsAuxStem, PreweightedVarProContext, VarProConfig, tier_basis_dim,
};

use super::params::TierParamMask;
use super::seeding::{
    dual_mode_score, dual_mode_score_with_rms_guard, eval_master4x_aligned_uatt,
    eval_master4x_aligned_uatt_and_rms, eval_small_signal_live_master_parity_db,
    find_top_erb_residual_peaks, seed_strip_at_erb_peak, signal_rms_db_slice,
    solve_dual_mode_varpro_readout_pair, solve_master4x_varpro_readout,
};
use super::wire_snap::{
    enforce_lower_tier_lock, prepare_unfrozen_additive_t_reflections, snap_tier_to_exact_wire,
    snap_tier_to_exact_wire_babai, tier_new_strip_range, zero_init_additive_tier,
};
pub use reduced_opt::{ReducedManifoldOptStats, build_uatt_dual_active_mask};
use reduced_opt::{
    refresh_closed_form_readouts, run_reduced_manifold_candidate_opt,
    run_reduced_manifold_candidate_opt_with_stats,
};

/// Context passed into single-candidate Empirical-Fisher `L-BFGS` + STE wire polish.
#[derive(Clone, Copy)]
pub(super) struct TierCandidateCtx<'a> {
    pub locked_base: &'a SonaV5ModelF64,
    pub lower_cache: Option<&'a LowerTierStripCache>,
    pub dry_guide: &'a [f64],
    pub dry_l: &'a [f64],
    pub dry_r: &'a [f64],
    pub target_l: &'a [f64],
    pub target_r: &'a [f64],
    pub eval_cfg: SonaV5EvalConfig,
    pub uatt_live: Option<&'a UattEvaluator>,
    pub uatt_master: Option<&'a UattEvaluator>,
    pub er_pool: &'a [SparseErTapF64],
    pub multi_rhs_stems: &'a [MultiRhsAuxStem],
    pub warmup: usize,
    pub is_stereo: bool,
    pub opt_acoustic: bool,
    pub lock_g_di_zero: bool,
    pub lock_dynamics_dormant: bool,
    pub lock_post_clip_tail: bool,
    pub min_svf_k: f64,
    pub lbfgs_steps: usize,
    pub ste_polish_steps: usize,
    pub ridge_rel: f64,
    pub mean_gamma_phase_sq: f64,
}

/// Runs single-tier reduced-manifold Envelope-Theorem `VarPro` + `UATT` `L-BFGS` + `STE` polish
/// on `cand` against `pairs` and returns diagnostic curvature-persistence and outer-dual statistics.
#[allow(clippy::too_many_arguments)]
pub fn optimize_single_tier_reduced_manifold_with_stats(
    cand: &mut SonaV5ModelF64,
    locked_base: &SonaV5ModelF64,
    pairs: StereoTrainingPairs<'_>,
    eval_cfg: SonaV5EvalConfig,
    mask: TierParamMask,
    warmup: usize,
    lbfgs_steps: usize,
    ste_polish_steps: usize,
    ridge_rel: f64,
    mean_gamma_phase_sq: f64,
) -> Result<ReducedManifoldOptStats, TrainError> {
    let tier = eval_cfg.tier;
    let unlock_col = match tier {
        Tier::Lite => 0,
        Tier::Full => tier_basis_dim(Tier::Lite),
        Tier::Pro => tier_basis_dim(Tier::Full),
        Tier::Ultra => tier_basis_dim(Tier::Pro),
    };
    let dry_guide =
        crate::perceptual::loss::build_dry_guide_signal(pairs.in_l, pairs.in_r, !mask.is_stereo);
    let vp_ctx = PreweightedVarProContext::build(
        pairs,
        eval_cfg.sample_rate_hz,
        warmup,
        ridge_rel.max(1.0e-6),
        mean_gamma_phase_sq,
        unlock_col,
    )?;
    let vp_cfg = VarProConfig {
        warmup_frames: warmup,
        ridge_rel: ridge_rel.max(1.0e-6),
        mean_gamma_phase_sq,
        alternating_rounds: 1,
        gauss_seidel_polish: true,
        unlock_from_col: unlock_col,
        lock_g_di_zero: false,
    };
    let ctx = TierCandidateCtx {
        locked_base,
        lower_cache: None,
        dry_guide: &dry_guide,
        dry_l: pairs.in_l,
        dry_r: pairs.in_r,
        target_l: pairs.target_l,
        target_r: pairs.target_r,
        eval_cfg,
        uatt_live: None,
        uatt_master: None,
        er_pool: &[],
        multi_rhs_stems: &[],
        warmup,
        is_stereo: mask.is_stereo,
        opt_acoustic: mask.opt_acoustic,
        lock_g_di_zero: false,
        lock_dynamics_dormant: !mask.opt_dynamics,
        lock_post_clip_tail: mask.lock_post_clip_tail,
        min_svf_k: mask.min_svf_k,
        lbfgs_steps,
        ste_polish_steps,
        ridge_rel,
        mean_gamma_phase_sq,
    };
    refresh_closed_form_readouts(cand, &ctx, &vp_ctx, &vp_cfg)?;
    run_reduced_manifold_candidate_opt_with_stats(cand, &ctx, &vp_ctx, &vp_cfg, mask)
}

/// Evaluates one candidate seed for `tier`, returning the wire-snapped model and its `UattTierSummary`.
pub(super) fn optimize_single_tier_candidate(
    cand: SonaV5ModelF64,
    ctx: &TierCandidateCtx<'_>,
    uatt_eval: &UattEvaluator,
    prev_summary: Option<&UattTierSummary>,
    prev_master_summary: Option<&UattTierSummary>,
) -> Result<(SonaV5ModelF64, UattTierSummary), TrainError> {
    let (m, s, _) = optimize_single_tier_candidate_scored(
        cand,
        ctx,
        uatt_eval,
        prev_summary,
        prev_master_summary,
    )?;
    Ok((m, s))
}

/// Evaluates one candidate seed for `tier`, returning `(model, live_summary, dual_mode_selection_score)`
/// so `Lite` candidate pools rank seeds consistently across `Live 2x` and `Master 4x` (`REQ-5.5`).
pub(super) fn optimize_single_tier_candidate_scored(
    mut cand: SonaV5ModelF64,
    ctx: &TierCandidateCtx<'_>,
    uatt_eval: &UattEvaluator,
    prev_summary: Option<&UattTierSummary>,
    prev_master_summary: Option<&UattTierSummary>,
) -> Result<(SonaV5ModelF64, UattTierSummary, f64), TrainError> {
    let tier = ctx.eval_cfg.tier;
    if !ctx.is_stereo {
        for s in tier_new_strip_range(tier) {
            cand.strips[s].w_in_side = [0.0; 4];
            cand.strips[s].w_hwy_side = [0.0; 4];
            cand.strips[s].w_vt_side = [0.0; 4];
            for m in &mut cand.strips[s].stages_m {
                m.ms_couple = 0.0;
            }
        }
    }
    let sr = ctx.eval_cfg.sample_rate_hz;
    if ctx.lock_dynamics_dormant
        || should_suppress_unsettled_short_window_dynamics(ctx.dry_guide, ctx.warmup, sr)
    {
        for s in tier_new_strip_range(tier) {
            cand.strips[s].stages_d = [StripDStageF64::identity(); 4];
            for i in 1..dnam_kernels::SONA_V5_STAGES_L {
                cand.strips[s].stages_l[i].env_w_g = [0.0; 4];
                cand.strips[s].stages_l[i].env_w_k = [0.0; 4];
            }
        }
    }
    if ctx.lock_g_di_zero && tier == Tier::Lite {
        cand.g_di_lr = [0.0, 0.0];
    }
    let min_k = ctx.min_svf_k.clamp(0.05, 1.9);
    if min_k > 0.05 {
        for s in tier_new_strip_range(tier) {
            for st in &mut cand.strips[s].stages_l {
                for k in &mut st.k {
                    if *k < min_k {
                        *k = min_k;
                    }
                }
            }
        }
    }
    let unlock_col = match tier {
        Tier::Lite => 0,
        Tier::Full => tier_basis_dim(Tier::Lite),
        Tier::Pro => tier_basis_dim(Tier::Full),
        Tier::Ultra => tier_basis_dim(Tier::Pro),
    };

    // 1. Pre-weight Zone+ERB operator once and run immediate closed-form VarPro readout projection.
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
        unlock_col,
    )?
    .with_lock_g_di_zero(ctx.lock_g_di_zero);
    let vp_cfg = VarProConfig {
        warmup_frames: ctx.warmup,
        ridge_rel: ctx.ridge_rel.max(1.0e-6),
        mean_gamma_phase_sq: ctx.mean_gamma_phase_sq,
        alternating_rounds: 1,
        gauss_seidel_polish: true,
        unlock_from_col: unlock_col,
        lock_g_di_zero: ctx.lock_g_di_zero,
    };
    refresh_closed_form_readouts(&mut cand, ctx, &vp_ctx, &vp_cfg)?;
    // When Multi-RHS shared-backbone co-training is active on `Lite`, skip pre-optimization
    // single-stem `cand_init_*` snapshots so single-stem `ReferencePivot` ranking cannot silently
    // discard co-trained `M_0..M_4` and `L/D/S` weights.
    let retain_pre_opt_snapshots = !(tier == Tier::Lite && !ctx.multi_rhs_stems.is_empty());
    let (cand_init_dual, cand_init_dual_ss) = if retain_pre_opt_snapshots {
        solve_dual_mode_varpro_readout_pair(&cand, ctx.locked_base, pairs, &ctx.eval_cfg, &vp_cfg)?
    } else {
        (None, None)
    };
    let cand_init_m4 = if retain_pre_opt_snapshots {
        solve_master4x_varpro_readout(&cand, ctx.locked_base, pairs, &ctx.eval_cfg, &vp_cfg)?
    } else {
        None
    };

    // 2. Reduced-manifold Envelope-Theorem VarPro + 8-Domain UATT L-BFGS + STE wire polish.
    let mask = TierParamMask {
        tier,
        is_stereo: ctx.is_stereo,
        opt_acoustic: ctx.opt_acoustic,
        opt_dynamics: !ctx.lock_dynamics_dormant,
        min_svf_k: min_k,
        lock_post_clip_tail: ctx.lock_post_clip_tail,
    };
    run_reduced_manifold_candidate_opt(&mut cand, ctx, &vp_ctx, &vp_cfg, mask)?;

    // 3. Snap nonlinear/mixer/dynamic strip fields (`fp16` + `MixMParams::from_cols_contractive`)
    //    to exact wire precision FIRST, then lock final closed-form `f32` VarPro readouts across
    //    Live 2x, Master 4x, and joint dual-mode (`0.5 * Live 2x + 0.5 * Master 4x`, `REQ-5.5`).
    let mut cand_wire_pre = cand.clone();
    snap_tier_to_exact_wire(&mut cand_wire_pre, tier)?;
    let (cand_fin_dual, cand_fin_dual_ss) = solve_dual_mode_varpro_readout_pair(
        &cand_wire_pre,
        ctx.locked_base,
        pairs,
        &ctx.eval_cfg,
        &vp_cfg,
    )?;
    let cand_fin_m4 = solve_master4x_varpro_readout(
        &cand_wire_pre,
        ctx.locked_base,
        pairs,
        &ctx.eval_cfg,
        &vp_cfg,
    )?;
    let mut cand_vp = cand_wire_pre;
    refresh_closed_form_readouts(&mut cand_vp, ctx, &vp_ctx, &vp_cfg)?;
    let phi_babai = extract_v5_basis_matrix_1x_cached(
        &cand_vp,
        ctx.dry_l,
        ctx.dry_r,
        &ctx.eval_cfg,
        ctx.lower_cache,
    )?;
    snap_tier_to_exact_wire(&mut cand, tier)?;
    snap_tier_to_exact_wire_babai(&mut cand_vp, tier, &phi_babai, &vp_ctx, &ctx.eval_cfg)?;

    let mut raw_models = vec![cand.clone(), cand_vp];
    if let Some(m) = cand_fin_dual {
        raw_models.push(m);
    }
    if let Some(m) = cand_fin_dual_ss {
        raw_models.push(m);
    }
    if let Some(m) = cand_fin_m4 {
        raw_models.push(m);
    }
    if let Some(m) = cand_init_dual {
        raw_models.push(m);
    }
    if let Some(m) = cand_init_dual_ss {
        raw_models.push(m);
    }
    if let Some(m) = cand_init_m4 {
        raw_models.push(m);
    }

    let pdc_live = crate::solver::eval::CORE_PDC_LIVE_2X;
    let mut candidates = Vec::with_capacity(raw_models.len());
    for m in raw_models {
        let fwd =
            eval_v5_model_forward_cached(&m, ctx.dry_l, ctx.dry_r, &ctx.eval_cfg, ctx.lower_cache)?;
        let s_live = uatt_eval.evaluate(tier, &fwd.out_l, &fwd.out_r, false)?;
        let n_out = fwd.out_l.len().min(fwd.out_r.len());
        let live_rms_db = if n_out > pdc_live {
            signal_rms_db_slice(
                &fwd.out_l[pdc_live..n_out],
                &fwd.out_r[pdc_live..n_out],
                ctx.is_stereo,
            )
        } else {
            signal_rms_db_slice(&fwd.out_l, &fwd.out_r, ctx.is_stereo)
        };
        let s_m4 = eval_master4x_aligned_uatt_and_rms(
            &m,
            tier,
            (ctx.dry_l, ctx.dry_r),
            ctx.eval_cfg.sample_rate_hz,
            ctx.eval_cfg.oversample_factor,
            ctx.uatt_master,
            ctx.is_stereo,
        );
        let ss_parity_db = if tier == Tier::Lite {
            eval_small_signal_live_master_parity_db(
                &m,
                tier,
                ctx.eval_cfg.sample_rate_hz,
                ctx.eval_cfg.oversample_factor,
                ctx.is_stereo,
            )
        } else {
            None
        };
        let sel_sc = dual_mode_score_with_rms_guard(
            &s_live,
            live_rms_db,
            s_m4.as_ref(),
            ss_parity_db,
            ctx.is_stereo,
        );
        candidates.push((m, s_live, s_m4, sel_sc));
    }

    if let Some(prev) = prev_summary {
        let mut best_dual: Option<(SonaV5ModelF64, UattTierSummary, f64)> = None;
        let mut best_live: Option<(SonaV5ModelF64, UattTierSummary, f64)> = None;
        for (m, s, m4_pair, sel_sc) in &candidates {
            if !is_uatt_pair_monotone(prev, s) {
                continue;
            }
            let sc = *sel_sc;
            let m4_ok = match (prev_master_summary, m4_pair.as_ref()) {
                (Some(pm), Some((cm, _))) => {
                    is_uatt_pair_monotone(pm, cm)
                        && (tier != Tier::Full || is_uatt_pair_monotone(s, cm))
                        && cm.composite_score(ctx.is_stereo, false)
                            <= pm.composite_score(ctx.is_stereo, false) * 0.995
                }
                _ => true,
            };
            if m4_ok && best_dual.as_ref().is_none_or(|(_, _, bs)| sc < *bs) {
                best_dual = Some((m.clone(), s.clone(), sc));
            }
            if best_live.as_ref().is_none_or(|(_, _, bs)| sc < *bs) {
                best_live = Some((m.clone(), s.clone(), sc));
            }
        }
        if let Some((m, s, sc)) = best_dual {
            return Ok((m, s, sc));
        }
        if let Some((m, s, sc)) = best_live {
            return Ok((m, s, sc));
        }
        let base_pick = candidates
            .iter()
            .min_by(|a, b| a.3.total_cmp(&b.3))
            .map(|(m, _, _, _)| m)
            .unwrap_or(&cand);
        let new_strips = tier_new_strip_range(tier);
        for gamma in [0.75_f64, 0.50, 0.25] {
            let mut damped = base_pick.clone();
            for s_idx in new_strips.clone() {
                for ch in 0..2 {
                    for w in &mut damped.strips[s_idx].w_ro_lr[ch] {
                        *w *= gamma;
                    }
                }
            }
            enforce_lower_tier_lock(&mut damped, ctx.locked_base, tier);
            snap_tier_to_exact_wire(&mut damped, tier)?;
            let fd = eval_v5_model_forward_cached(
                &damped,
                ctx.dry_l,
                ctx.dry_r,
                &ctx.eval_cfg,
                ctx.lower_cache,
            )?;
            let sd = uatt_eval.evaluate(tier, &fd.out_l, &fd.out_r, false)?;
            if is_uatt_pair_monotone(prev, &sd) {
                let sc = sd.composite_score(ctx.is_stereo, false);
                return Ok((damped, sd, sc));
            }
        }
    }

    let (best_m, best_s, _, best_sc) = candidates
        .into_iter()
        .min_by(|a, b| a.3.total_cmp(&b.3))
        .expect("non-empty candidates");
    Ok((best_m, best_s, best_sc))
}

/// Evaluates `K <= 4` residual-seeded candidates in parallel with exact `0-ULP` `1`-thread ==
/// `N`-thread parity via [`deterministic_map_ordered`], returning the best JND-monotone wire-snapped
/// model and summary (or exact zero-delta fallback if no candidate improves monotonically).
#[allow(clippy::too_many_arguments)]
pub(super) fn run_incremental_tier_stage(
    prev_summary: &UattTierSummary,
    prev_master_summary: Option<&UattTierSummary>,
    res_l: &[f64],
    res_r: &[f64],
    ctx: &TierCandidateCtx<'_>,
    uatt_eval: &UattEvaluator,
    num_candidates: usize,
    parallel_cfg: ParallelRunnerConfig,
) -> Result<(SonaV5ModelF64, UattTierSummary), TrainError> {
    let locked_base = ctx.locked_base;
    let tier = ctx.eval_cfg.tier;
    let k_cand = num_candidates.clamp(1, 4);
    let peaks = find_top_erb_residual_peaks(res_l, res_r, ctx.eval_cfg.sample_rate_hz, ctx.warmup);
    let new_strips = tier_new_strip_range(tier);

    // Step-0 exact zero-delta baseline (guaranteed 0.000000 dB / 0-ULP parity with tier t - 1).
    let mut zero_fallback = locked_base.clone();
    zero_init_additive_tier(&mut zero_fallback, tier);
    snap_tier_to_exact_wire(&mut zero_fallback, tier)?;
    let fwd_zero = eval_v5_model_forward_cached(
        &zero_fallback,
        ctx.dry_l,
        ctx.dry_r,
        &ctx.eval_cfg,
        ctx.lower_cache,
    )?;
    let sum_zero = uatt_eval.evaluate(tier, &fwd_zero.out_l, &fwd_zero.out_r, false)?;
    let m4_zero = eval_master4x_aligned_uatt(
        &zero_fallback,
        tier,
        ctx.dry_l,
        ctx.dry_r,
        ctx.eval_cfg.sample_rate_hz,
        ctx.eval_cfg.oversample_factor,
        ctx.uatt_master,
    );

    let results = deterministic_map_ordered(k_cand, parallel_cfg, |c_idx| {
        let mut cand = zero_fallback.clone();
        if ctx.opt_acoustic {
            prepare_unfrozen_additive_t_reflections(&mut cand, tier, ctx.er_pool);
        }
        for (local_i, s) in new_strips.clone().enumerate() {
            let peak_fc = peaks[(c_idx + local_i) % peaks.len()];
            seed_strip_at_erb_peak(
                &mut cand.strips[s],
                peak_fc,
                c_idx + local_i,
                ctx.eval_cfg.sample_rate_hz,
                true,
            );
            if c_idx == 1 {
                cand.strips[s].stages_l[0] = locked_base.strips[0].stages_l[0];
                cand.strips[s].stages_l[2] = locked_base.strips[0].stages_l[2];
                cand.strips[s].stages_l[4] = locked_base.strips[0].stages_l[4];
                cand.strips[s].stages_l[5] = locked_base.strips[0].stages_l[5];
            }
        }
        optimize_single_tier_candidate(
            cand,
            ctx,
            uatt_eval,
            Some(prev_summary),
            prev_master_summary,
        )
    })?;

    let mut best_model = zero_fallback;
    let mut best_summary = sum_zero;
    let mut best_score = dual_mode_score(&best_summary, m4_zero.as_ref(), ctx.is_stereo);
    let zero_live_score = best_summary.composite_score(ctx.is_stereo, false);
    for (m, s) in results {
        if !is_uatt_pair_monotone(prev_summary, &s)
            || s.composite_score(ctx.is_stereo, false) + 5.0e-4 > zero_live_score
        {
            continue;
        }
        let m4 = eval_master4x_aligned_uatt(
            &m,
            tier,
            ctx.dry_l,
            ctx.dry_r,
            ctx.eval_cfg.sample_rate_hz,
            ctx.eval_cfg.oversample_factor,
            ctx.uatt_master,
        );
        let m4_ok = match (prev_master_summary, m4.as_ref()) {
            (Some(pm), Some(cm)) => {
                is_uatt_pair_monotone(pm, cm)
                    && cm.composite_score(ctx.is_stereo, false)
                        <= pm.composite_score(ctx.is_stereo, false) * 0.995
            }
            _ => true,
        };
        let sc = dual_mode_score(&s, m4.as_ref(), ctx.is_stereo);
        if m4_ok && sc + 1.0e-6 < best_score {
            best_model = m;
            best_summary = s;
            best_score = sc;
        }
    }
    enforce_lower_tier_lock(&mut best_model, locked_base, tier);
    Ok((best_model, best_summary))
}

/// Minimum active training horizon (`0.25 s`, equal to the slowest `250 ms` staggered `D_c` pole)
/// above which staggered `D_0..D_3` ballistics settle within the fit window regardless of excursion.
const SHORT_DYNAMIC_HORIZON_SECONDS: f64 = 0.25;

/// Minimum post-warmup short-time block-power ratio (`4.0`, i.e. `>= 6.02 dB` RMS excursion across
/// `~5.33 ms` overlapping frames) required for dynamic VCA ballistics to carry non-degenerate
/// Fisher information distinct from static waveshaping on short `< 250 ms` windows.
const MIN_DYNAMIC_ENVELOPE_POWER_RATIO: f64 = 4.0;

fn should_suppress_unsettled_short_window_dynamics(
    dry_guide: &[f64],
    warmup: usize,
    sample_rate_hz: f64,
) -> bool {
    let active_frames = dry_guide.len().saturating_sub(warmup);
    let min_settled_frames = (SHORT_DYNAMIC_HORIZON_SECONDS * sample_rate_hz).round() as usize;
    active_frames < min_settled_frames
        && !has_identifiable_dynamic_envelope_spread(dry_guide, warmup, sample_rate_hz)
}

fn has_identifiable_dynamic_envelope_spread(
    dry_guide: &[f64],
    warmup: usize,
    sample_rate_hz: f64,
) -> bool {
    let start = warmup.min(dry_guide.len());
    let active = &dry_guide[start..];
    let block = ((0.005_333 * sample_rate_hz).round() as usize).clamp(64, 512);
    if active.len() < block * 2 {
        return false;
    }
    let hop = (block / 2).max(1);
    let inv_b = 1.0 / (block as f64);
    let mut min_ms = f64::INFINITY;
    let mut max_ms = 0.0_f64;
    let mut pos = 0_usize;
    while pos + block <= active.len() {
        let ms = active[pos..pos + block].iter().map(|&x| x * x).sum::<f64>() * inv_b;
        min_ms = min_ms.min(ms);
        max_ms = max_ms.max(ms);
        pos += hop;
    }
    max_ms > 1.0e-18 && max_ms >= MIN_DYNAMIC_ENVELOPE_POWER_RATIO * min_ms.max(1.0e-18 * max_ms)
}

#[cfg(test)]
mod tests {
    use core::f64::consts::TAU;

    use crate::perceptual::loss::{
        UattLossConfig, UattLossEvaluator, UattLossWeights, build_dry_guide_signal,
    };
    use crate::solver::booster::params::{pack_tier_grads, pack_tier_params, unpack_tier_params};
    use crate::solver::eval::{eval_v5_model_chunked_bptt, eval_v5_model_forward};

    use super::*;

    #[test]
    fn test_tier_param_pack_and_grad_match_central_fd_mono_and_stereo() {
        let sr = 48_000.0;
        let n = 512;
        let in_l: Vec<f64> = (0..n)
            .map(|i| {
                let t = (i as f64) / sr;
                0.5 * (TAU * 240.0 * t).sin() + 0.3 * (TAU * 1_100.0 * t).cos()
            })
            .collect();
        let in_r: Vec<f64> = (0..n)
            .map(|i| {
                let t = (i as f64) / sr;
                0.45 * (TAU * 310.0 * t).cos() + 0.25 * (TAU * 1_450.0 * t).sin()
            })
            .collect();
        let target_l: Vec<f64> = in_l.iter().map(|&x| (2.4 * x).tanh() * 0.6).collect();
        let target_r: Vec<f64> = in_r.iter().map(|&x| (2.1 * x).tanh() * 0.55).collect();

        for is_stereo in [false, true] {
            let (dl, dr, tl, tr) = if is_stereo {
                (&in_l, &in_r, &target_l, &target_r)
            } else {
                (&in_l, &in_l, &target_l, &target_l)
            };
            let dry_guide = build_dry_guide_signal(dl, dr, !is_stereo);
            let mut loss_eval = UattLossEvaluator::new(
                &dry_guide,
                tl,
                tr,
                UattLossConfig {
                    sample_rate_hz: sr,
                    warmup: 32,
                    is_stereo,
                    ..UattLossConfig::default()
                },
            )
            .unwrap();
            let weights = UattLossWeights {
                w_phase_lock: 1.0,
                w_ltas_erb: 0.5,
                w_mse: 0.0,
                ..UattLossWeights::zero()
            };

            let mut model = SonaV5ModelF64::new(sr);
            model.oversample_factor = 1;
            model.header_flags = if is_stereo {
                dnam_vm::bin::DNBN_FLAG_STEREO_OUT
            } else {
                dnam_vm::bin::DNBN_FLAG_SINGLE_INPUT
            };
            seed_strip_at_erb_peak(&mut model.strips[0], 600.0, 0, sr, false);
            for c in 0..4 {
                model.strips[0].stages_s[c].wf_mix = [0.15; 4];
                model.strips[0].stages_s[c].lin_mix = [0.25; 4];
                if is_stereo {
                    model.strips[0].stages_d[c].stereo_link = [0.35; 4];
                }
            }
            for st_idx in 1..6 {
                model.strips[0].stages_l[st_idx].env_w_k = [0.25; 4];
            }
            if is_stereo {
                for m_idx in 0..5 {
                    model.strips[0].stages_m[m_idx].ms_couple = 0.22;
                }
            }
            model.strips[0].w_ro_lr[0][12] = 0.35;
            model.strips[0].w_ro_lr[1][12] = if is_stereo { 0.28 } else { 0.35 };
            model.g_di_lr = [0.25, if is_stereo { 0.20 } else { 0.25 }];

            let eval_cfg = SonaV5EvalConfig {
                tier: Tier::Lite,
                sample_rate_hz: sr,
                oversample_factor: 1,
                ..SonaV5EvalConfig::default()
            };
            let mask = TierParamMask {
                tier: Tier::Lite,
                is_stereo,
                opt_acoustic: false,
                opt_dynamics: true,
                min_svf_k: 0.05,
                lock_post_clip_tail: false,
            };
            let (x, _, _) = pack_tier_params(&model, mask);
            let fwd = eval_v5_model_forward(&model, dl, dr, &eval_cfg).unwrap();
            let mut gl = vec![0.0_f64; n];
            let mut gr = vec![0.0_f64; n];
            let _ = loss_eval
                .eval_and_adjoint(
                    &fwd.out_l,
                    &fwd.out_r,
                    &weights,
                    Some(&mut gl),
                    Some(&mut gr),
                )
                .unwrap();
            let bptt = eval_v5_model_chunked_bptt(&model, dl, dr, &gl, &gr, &eval_cfg).unwrap();
            let grad = pack_tier_grads(&model, &bptt.grads, mask);
            assert_eq!(grad.len(), x.len());

            let eps = 1.0e-6;
            let mut max_rel = 0.0_f64;
            let mut worst_idx = 0_usize;
            let mut worst_pair = (0.0, 0.0);
            for k in (0..x.len()).step_by(7) {
                let mut xp = x.clone();
                let mut xm = x.clone();
                xp[k] += eps;
                xm[k] -= eps;
                let mut mp = model.clone();
                let mut mm = model.clone();
                unpack_tier_params(&mut mp, mask, &xp);
                unpack_tier_params(&mut mm, mask, &xm);
                let fp = eval_v5_model_forward(&mp, dl, dr, &eval_cfg).unwrap();
                let fm = eval_v5_model_forward(&mm, dl, dr, &eval_cfg).unwrap();
                let lp = loss_eval
                    .eval_and_adjoint(&fp.out_l, &fp.out_r, &weights, None, None)
                    .unwrap()
                    .total;
                let lm = loss_eval
                    .eval_and_adjoint(&fm.out_l, &fm.out_r, &weights, None, None)
                    .unwrap()
                    .total;
                let fd = (lp - lm) / (2.0 * eps);
                let rel = (grad[k] - fd).abs() / fd.abs().max(grad[k].abs()).max(1.0e-7);
                if rel > max_rel {
                    max_rel = rel;
                    worst_idx = k;
                    worst_pair = (grad[k], fd);
                }
            }
            assert!(
                max_rel < 1.0e-4,
                "is_stereo={is_stereo}: grad mismatch at idx={worst_idx} analytic={:.6e} fd={:.6e} rel={max_rel:.3e}",
                worst_pair.0,
                worst_pair.1
            );
        }
    }

    #[test]
    fn test_dynamic_envelope_spread_distinguishes_stationary_multisine_from_bursts() {
        let sr = 48_000.0;
        let stationary: Vec<f64> = (0..1_024)
            .map(|i| {
                let t = i as f64;
                0.12 * (t * 0.017).sin()
                    + 0.11 * (t * 0.053).sin()
                    + 0.10 * (t * 0.137).sin()
                    + 0.09 * (t * 0.331).sin()
                    + 0.08 * (t * 0.719).sin()
            })
            .collect();
        assert!(!has_identifiable_dynamic_envelope_spread(
            &stationary,
            64,
            sr
        ));
        assert!(should_suppress_unsettled_short_window_dynamics(
            &stationary,
            64,
            sr
        ));

        let bursty: Vec<f64> = (0..1_024)
            .map(|i| {
                let env = if (i / 320) % 2 == 0 { 0.85 } else { 0.05 };
                env * (TAU * 310.0 * (i as f64) / sr).sin()
            })
            .collect();
        assert!(has_identifiable_dynamic_envelope_spread(&bursty, 64, sr));
        assert!(!should_suppress_unsettled_short_window_dynamics(
            &bursty, 64, sr
        ));

        // Windows with `active_frames >= 0.25 * f_s` (>= 12,000 active frames at 48 kHz) always
        // retain staggered D_0..D_3 even when envelope modulation is gentle (< 6 dB).
        let long_gentle: Vec<f64> = (0..12_128)
            .map(|i| {
                let t = i as f64;
                (1.0 + 0.15 * (TAU * 3.0 * t / sr).sin())
                    * (0.14 * (t * 0.031).sin() + 0.12 * (t * 0.173).cos())
            })
            .collect();
        assert!(!has_identifiable_dynamic_envelope_spread(
            &long_gentle,
            64,
            sr
        ));
        assert!(!should_suppress_unsettled_short_window_dynamics(
            &long_gentle,
            64,
            sr
        ));
    }
}
