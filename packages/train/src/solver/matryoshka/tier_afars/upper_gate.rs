//! Upper-tier (`Full`, `Pro`, `Ultra`) full-coreset `AFARS` modulation (`w_ro_head[s]`),
//! exclusive tier-`t` `AFARS` target slice solving (`tier_target_end[t-1]..tier_target_end[t]`),
//! and cross-stem JND monotonicity gating (`ADR-0030`, `REQ-5.3`, `REQ-5.5`, `REQ-5.6`).

use dnam_kernels::{SONA_V5_FEATURES_PER_STRIP, SONA_V5_MAX_STRIPS};
use dnam_vm::Tier;
use dnam_vm::bin::{AFARS_MAX_TARGETS, AFARS_Z_HEAD_DIM, AfarsTargetId, ControlBusAfarsV5Wire};
use dnam_vm::control::afars::eval_afars_wire_point_f32;

use crate::error::TrainError;
use crate::runner::parallel::{ParallelRunnerConfig, deterministic_map_ordered};
use crate::solver::afars::assemble::assemble_afars_tier_slice_preserving_prefix;
use crate::solver::afars::ctrl_latch::apply_afars_targets_to_model_f64;
use crate::solver::afars::homotopy::{
    AfarsHomotopyConfig, PerSettingSolveResult, SubspaceLmSolveOptions,
    solve_single_setting_with_options,
};
use crate::solver::afars::router::{AfarsRoutingPlan, extend_routing_plan_for_tier};
use crate::solver::afars::stem::{AfarsControlMeta, AfarsControlStem};
use crate::solver::afars::tier_boost::AfarsTierBoostConfig;
use crate::solver::afars::tier_boost::accept::{
    StemModeScores, all_stems_monotone_and_non_regressing, star_tier_boost_improves,
};
use crate::solver::afars::tier_boost::upper_ro_head::{
    ModulatedUpperStripContext, solve_modulated_upper_strip_candidate,
};
use crate::solver::booster::{
    enforce_lower_tier_lock, snap_tier_to_exact_wire, tier_new_strip_range, zero_init_additive_tier,
};
use crate::solver::eval::SonaV5EvalConfig;
use crate::solver::model::SonaV5ModelF64;

use super::super::prefix_cache::MatryoshkaPrefixCache;

/// Output of one upper-tier (`Full`/`Pro`/`Ultra`) `AFARS` + JND monotonicity acceptance step.
pub(crate) struct UpperTierGateOutcome {
    pub model: SonaV5ModelF64,
    pub accepted_strips: bool,
    pub accepted_afars_slice: bool,
    pub added_afars_targets: usize,
    pub stems_checked: usize,
}

/// Context bundled for [`solve_upper_tier_afars_and_gate`].
pub(crate) struct UpperTierAfarsCtx<'a> {
    pub prev_tier: Tier,
    pub tier: Tier,
    pub absorbed_deltas: &'a [f64],
    pub stems: &'a [AfarsControlStem<'a>],
    pub meta: &'a AfarsControlMeta,
    pub sample_rate_hz: f64,
    pub oversample_factor: u16,
    pub warmup_frames: usize,
    pub is_stereo: bool,
    pub fast_mode: bool,
    pub homotopy_cfg: &'a AfarsHomotopyConfig,
    pub parallel: ParallelRunnerConfig,
}

/// Latches `prev_wire`'s locked lower-tier (`< tier`) deltas and `z_head` readouts for one stem's
/// pose `(switch_opts, u_norm)` into a copy of `base_model` so tier-`t`'s exclusive `AFARS` slice
/// solves around that stem's exact lower-tier operating point.
fn latch_lower_tier_pose_into_model(
    base_model: &SonaV5ModelF64,
    prev_wire: &ControlBusAfarsV5Wire,
    prev_tier: Tier,
    switch_opts: &[u8; 16],
    u_norm: &[f32; 16],
    sample_rate_hz: f64,
    oversample_factor: u16,
) -> SonaV5ModelF64 {
    let zero_lfo = [0.0_f32; 8];
    let zero_env = [0.0_f32; 4];
    let (deltas_f32, z_f32) = eval_afars_wire_point_f32(
        prev_wire,
        prev_tier.index(),
        switch_opts,
        u_norm,
        &zero_lfo,
        &zero_env,
    );
    let n_prev = usize::from(prev_wire.hdr.tier_target_end[prev_tier.index()])
        .min(usize::from(prev_wire.hdr.num_targets))
        .min(AFARS_MAX_TARGETS);
    let mut kinds = Vec::with_capacity(n_prev);
    let mut vals = Vec::with_capacity(n_prev);
    for slot in 0..n_prev {
        if let Some(k) = AfarsTargetId(prev_wire.target_ids[slot].get()).decode() {
            kinds.push(k);
            vals.push(f64::from(deltas_f32[slot]));
        }
    }
    let mut z_head_f64 = [0.0_f64; AFARS_Z_HEAD_DIM];
    for (dst, &src) in z_head_f64.iter_mut().zip(&z_f32) {
        *dst = f64::from(src);
    }
    let base_cfg = SonaV5EvalConfig {
        tier: prev_tier,
        sample_rate_hz,
        oversample_factor,
        ..SonaV5EvalConfig::default()
    };
    let applied =
        apply_afars_targets_to_model_f64(base_model, &base_cfg, &kinds, &vals, &z_head_f64);
    let mut out = applied.model;
    // Also apply `z_head` onto upper strips (`s >= 1`) since `apply_afars_targets_to_model_f64`
    // latches `Strip 0` `z_head` directly.
    for s in 1..SONA_V5_MAX_STRIPS {
        for m in 0..AFARS_Z_HEAD_DIM {
            let zm = z_head_f64[m];
            if zm.abs() <= 1.0e-12 {
                continue;
            }
            for ch in 0..2 {
                for f in 0..SONA_V5_FEATURES_PER_STRIP {
                    out.strips[s].w_ro_lr[ch][f] += zm * out.strips[s].w_ro_head[m][ch][f];
                }
            }
        }
    }
    out
}

/// Solves exclusive tier-`t` (`Full`/`Pro`/`Ultra`) `AFARS` target deltas (`prev_end..new_end`)
/// per enabled non-pivot stationary stem in canonical `0-ULP` parallel order and merges them onto
/// a cloned settings vector (leaving slots `0..prev_end` and `z_head` `0-ULP` immutable).
fn solve_exclusive_tier_afars_slice(
    cand_model: &SonaV5ModelF64,
    prev_wire: &ControlBusAfarsV5Wire,
    extended_routing: &AfarsRoutingPlan,
    prev_settings: &[PerSettingSolveResult],
    ctx: &UpperTierAfarsCtx<'_>,
) -> Option<Vec<PerSettingSolveResult>> {
    let prev_end = usize::from(prev_wire.hdr.num_targets);
    let new_end = extended_routing.target_ids.len().min(AFARS_MAX_TARGETS);
    if new_end <= prev_end {
        return None;
    }
    let slice_ids = &extended_routing.target_ids[prev_end..new_end];
    let slice_kinds = &extended_routing.target_kinds[prev_end..new_end];
    let slice_len = slice_ids.len();

    let mut slice_cfg = *ctx.homotopy_cfg;
    slice_cfg.tier = ctx.tier;
    slice_cfg.max_iters_per_setting = slice_cfg.max_iters_per_setting.clamp(2, 6);
    slice_cfg.enable_multiple_shooting = false;
    slice_cfg.enable_macro_polish = false;
    slice_cfg.max_eval_frames = if slice_cfg.max_eval_frames > 0 {
        slice_cfg.max_eval_frames.min(16_384)
    } else {
        16_384
    };

    let solved_slices: Vec<Option<PerSettingSolveResult>> =
        deterministic_map_ordered(prev_settings.len(), ctx.parallel, |idx| {
            let prev_s = &prev_settings[idx];
            if !prev_s.enabled || prev_s.is_reference_pivot || prev_s.is_sweep {
                return Ok(None);
            }
            let Some(stem) = ctx
                .stems
                .iter()
                .find(|st| st.stem_index == prev_s.stem_index && st.enabled && !st.is_sweep)
            else {
                return Ok(None);
            };
            let latched = latch_lower_tier_pose_into_model(
                cand_model,
                prev_wire,
                ctx.prev_tier,
                &prev_s.switch_opts,
                &prev_s.u_norm,
                slice_cfg.sample_rate_hz,
                slice_cfg.oversample_factor,
            );
            let zeros = vec![0.0_f64; slice_len];
            let zero_z = [0.0_f64; AFARS_Z_HEAD_DIM];
            let opts = SubspaceLmSolveOptions::default();
            Ok(solve_single_setting_with_options(
                &latched,
                stem,
                slice_ids,
                slice_kinds,
                &zeros,
                &zero_z,
                None,
                prev_s.is_switch_flip,
                &slice_cfg,
                &opts,
            )
            .ok()
            .map(|(res, _)| res))
        })
        .ok()?;

    let mut merged = prev_settings.to_vec();
    for (dst, opt_res) in merged.iter_mut().zip(solved_slices) {
        dst.target_ids = extended_routing.target_ids[..new_end].to_vec();
        dst.theta_hat_delta.resize(new_end, 0.0);
        dst.hess_diag.resize(new_end, 1.0e-4);
        for row in &mut dst.pullback_b_rows {
            row.resize(new_end, 0.0);
        }
        if let Some(res) = opt_res {
            for local in 0..slice_len {
                let slot = prev_end + local;
                dst.theta_hat_delta[slot] = res.theta_hat_delta.get(local).copied().unwrap_or(0.0);
                dst.hess_diag[slot] = res.hess_diag.get(local).copied().unwrap_or(1.0e-4);
            }
            for (r, src_row) in res.pullback_b_rows.iter().enumerate() {
                if r < dst.pullback_b_rows.len() {
                    for local in 0..slice_len {
                        dst.pullback_b_rows[r][prev_end + local] =
                            src_row.get(local).copied().unwrap_or(0.0);
                    }
                }
            }
        }
    }
    Some(merged)
}

fn mean_composite_score(scores: &[StemModeScores], tier: Tier, is_stereo: bool) -> f64 {
    if scores.is_empty() {
        return f64::INFINITY;
    }
    let sum: f64 = scores
        .iter()
        .map(|s| match (tier, s.master.as_ref()) {
            (Tier::Pro | Tier::Ultra, Some(m)) => m.composite_score(is_stereo, false),
            _ => s.live.composite_score(is_stereo, false),
        })
        .sum();
    sum / (scores.len() as f64)
}

/// Evaluates upper-strip `w_ro_head[s]` regression + exclusive tier-`t` `AFARS` slice assembly on
/// top of `cand_strips_model`, then applies strict cross-stem JND monotonicity gating across
/// `ReferencePivot` AND all off-center stems (falling back cleanly to `0-ULP` `W_ro,t = 0` when
/// every upper candidate regresses any stem).
pub(crate) fn solve_upper_tier_afars_and_gate(
    locked_prev_model: &SonaV5ModelF64,
    cand_strips_model: &SonaV5ModelF64,
    prefix_cache: &MatryoshkaPrefixCache,
    routing: &mut AfarsRoutingPlan,
    settings: &mut Vec<PerSettingSolveResult>,
    ctx: &UpperTierAfarsCtx<'_>,
) -> Result<UpperTierGateOutcome, TrainError> {
    let prev_tier = ctx.prev_tier;
    let tier = ctx.tier;
    let absorbed_deltas = ctx.absorbed_deltas;
    let stems = ctx.stems;
    let meta = ctx.meta;
    let sample_rate_hz = ctx.sample_rate_hz;
    let oversample_factor = ctx.oversample_factor;
    let warmup_frames = ctx.warmup_frames;
    let is_stereo = ctx.is_stereo;
    let fast_mode = ctx.fast_mode;
    let parallel = ctx.parallel;
    let saved_cb = *locked_prev_model.control_bus;
    let prev_scores = prefix_cache.current_scores();
    let star_idx = prefix_cache.star_entry_idx;
    let stem_salience = prefix_cache.compute_entmax_stem_salience(is_stereo);
    let use_master4x = oversample_factor >= 2 && sample_rate_hz <= 100_000.0;

    // 1. Full-coreset upper-strip modulated `w_ro_head[s]` regression onto frozen Arena 0 `z_head`.
    let mut cand_ro_head = cand_strips_model.clone();
    *cand_ro_head.control_bus = saved_cb;
    let tb_cfg = AfarsTierBoostConfig {
        sample_rate_hz,
        oversample_factor,
        warmup_frames,
        is_stereo,
        max_eval_frames: if fast_mode { 4_096 } else { 32_768 },
        star_max_eval_frames: 0,
        ..AfarsTierBoostConfig::default()
    };
    let ro_head_ok = solve_modulated_upper_strip_candidate(
        &mut cand_ro_head,
        &ModulatedUpperStripContext {
            locked_snapshot: locked_prev_model,
            saved_cb: &saved_cb,
            tier,
            prev_tier,
            stems,
            meta,
            cfg: &tb_cfg,
            use_master4x,
            stem_salience: &stem_salience,
        },
    );
    if ro_head_ok {
        enforce_lower_tier_lock(&mut cand_ro_head, locked_prev_model, tier);
        *cand_ro_head.control_bus = saved_cb;
        let _ = snap_tier_to_exact_wire(&mut cand_ro_head, tier);
    }

    // 2. Exclusive tier-`t` `AFARS` target slice (`tier_target_end[t-1]..tier_target_end[t]`).
    let extended_routing = extend_routing_plan_for_tier(routing, &cand_ro_head, tier);
    let prev_end = usize::from(saved_cb.hdr.num_targets);
    let slice_added_targets = extended_routing.target_ids.len().saturating_sub(prev_end);
    let cand_with_slice: Option<(SonaV5ModelF64, Vec<PerSettingSolveResult>)> =
        if !fast_mode && slice_added_targets > 0 {
            let base_for_slice = if ro_head_ok {
                &cand_ro_head
            } else {
                cand_strips_model
            };
            if let Some(merged_settings) = solve_exclusive_tier_afars_slice(
                base_for_slice,
                &saved_cb,
                &extended_routing,
                settings,
                ctx,
            ) {
                let mut m_slice = base_for_slice.clone();
                if assemble_afars_tier_slice_preserving_prefix(
                    &mut m_slice,
                    &saved_cb,
                    tier,
                    &merged_settings,
                    meta,
                    absorbed_deltas,
                )
                .is_ok()
                {
                    enforce_lower_tier_lock(&mut m_slice, locked_prev_model, tier);
                    let _ = snap_tier_to_exact_wire(&mut m_slice, tier);
                    Some((m_slice, merged_settings))
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };

    // 3. Cross-stem JND monotonicity gate comparing slice, ro_head, strips-only, and 0-ULP fallback.
    let prev_mean = mean_composite_score(&prev_scores, tier, is_stereo);
    let mut best_model: Option<SonaV5ModelF64> = None;
    let mut best_mean = prev_mean;
    let mut best_used_slice = false;
    let mut best_merged_settings: Option<Vec<PerSettingSolveResult>> = None;

    let mut consider = |cand: &SonaV5ModelF64,
                        used_slice: bool,
                        merged_opt: Option<&Vec<PerSettingSolveResult>>| {
        let Some(sc) = prefix_cache.eval_candidate_scores(
            cand,
            tier,
            meta,
            sample_rate_hz,
            is_stereo,
            parallel,
        ) else {
            return;
        };
        if !all_stems_monotone_and_non_regressing(&prev_scores, &sc, tier, is_stereo) {
            return;
        }
        let m_sc = mean_composite_score(&sc, tier, is_stereo);
        let star_ok = star_idx < prev_scores.len()
            && star_tier_boost_improves(&prev_scores[star_idx], &sc[star_idx], tier, is_stereo);
        let improves = star_ok || m_sc < prev_mean - (0.01 * prev_mean.abs()).clamp(1.0e-4, 0.01);
        if improves && (best_model.is_none() || m_sc < best_mean) {
            best_mean = m_sc;
            best_model = Some(cand.clone());
            best_used_slice = used_slice;
            best_merged_settings = merged_opt.cloned();
        }
    };

    if let Some((ref m_sl, ref m_set)) = cand_with_slice {
        consider(m_sl, true, Some(m_set));
    }
    if ro_head_ok {
        consider(&cand_ro_head, false, None);
    }
    let mut strips_clean = cand_strips_model.clone();
    *strips_clean.control_bus = saved_cb;
    consider(&strips_clean, false, None);

    if let Some(winner) = best_model {
        if best_used_slice && let Some(merged) = best_merged_settings {
            *routing = extended_routing;
            *settings = merged;
        }
        return Ok(UpperTierGateOutcome {
            model: winner,
            accepted_strips: true,
            accepted_afars_slice: best_used_slice,
            added_afars_targets: if best_used_slice {
                slice_added_targets
            } else {
                0
            },
            stems_checked: prev_scores.len(),
        });
    }

    // Exact `0-ULP` `W_ro,t = 0` additive pass-through fallback preserving `saved_cb` untouched.
    let mut fallback = locked_prev_model.clone();
    zero_init_additive_tier(&mut fallback, tier);
    for s in tier_new_strip_range(tier) {
        if s < SONA_V5_MAX_STRIPS {
            fallback.strips[s].w_ro_head = [[[0.0; 28]; 2]; 8];
        }
    }
    enforce_lower_tier_lock(&mut fallback, locked_prev_model, tier);
    *fallback.control_bus = saved_cb;
    snap_tier_to_exact_wire(&mut fallback, tier)?;
    Ok(UpperTierGateOutcome {
        model: fallback,
        accepted_strips: false,
        accepted_afars_slice: false,
        added_afars_targets: 0,
        stems_checked: prev_scores.len(),
    })
}
