//! Upper-tier (`Full`, `Pro`, `Ultra`) full-coreset `AFARS` modulation (`w_ro_head[s]`),
//! exclusive tier-`t` `AFARS` target slice solving (`tier_target_end[t-1]..tier_target_end[t]`),
//! and cross-stem JND monotonicity gating (`ADR-0030`, `REQ-5.3`, `REQ-5.5`, `REQ-5.6`).

use dnam_kernels::{SONA_V5_FEATURES_PER_STRIP, SONA_V5_MASTER_4X_PDC, SONA_V5_MAX_STRIPS};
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
use crate::solver::afars::tier_boost::accept::{
    StemModeScores, all_stems_monotone_and_non_regressing, star_tier_boost_improves,
};
use crate::solver::afars::tier_boost::upper_ro_head::{
    ModulatedUpperStripContext, solve_modulated_upper_strip_candidate,
};
use crate::solver::afars::tier_boost::{
    AfarsTierBoostConfig, seed_upper_tier_strips_from_attended_residuals,
};
use crate::solver::booster::{
    enforce_lower_tier_lock, snap_tier_to_exact_wire, tier_new_strip_range, zero_init_additive_tier,
};
use crate::solver::eval::{CORE_PDC_LIVE_2X, SonaV5EvalConfig};
use crate::solver::model::{SonaV5ModelF64, StereoTrainingPairs};
use crate::solver::varpro::{
    VarProConfig, extract_v5_basis_matrix_1x, extract_v5_basis_matrix_master4x,
    filter_basis_by_t_reflections, solve_alternating_monic_varpro, tier_basis_dim,
};

use super::super::prefix_cache::MatryoshkaPrefixCache;

const ATTENDED_RESIDUAL_MAX_FRAMES: usize = 16_384;
const ATTENDED_SEED_MIN_ALPHA: f64 = 0.05;
const ATTENDED_SEED_MAX_STEMS: usize = 4;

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

/// Returns `true` when at least one strip newly unlocked at `tier` has non-zero readout weights
/// (`w_ro_lr` or `w_ro_head`), so modulating its physical targets produces non-zero audio gradient.
fn tier_has_active_strip_readout(model: &SonaV5ModelF64, tier: Tier) -> bool {
    tier_new_strip_range(tier).any(|s| {
        if s >= SONA_V5_MAX_STRIPS {
            return false;
        }
        let st = &model.strips[s];
        st.w_ro_lr.iter().flatten().any(|&v| v.abs() > 1.0e-5)
            || st
                .w_ro_head
                .iter()
                .flatten()
                .flatten()
                .any(|&v| v.abs() > 1.0e-5)
    })
}

/// Solves exclusive tier-`t` (`Full`/`Pro`/`Ultra`) `AFARS` target deltas (`prev_end..new_end`)
/// per enabled non-pivot stationary stem in canonical `0-ULP` parallel order and merges them onto
/// a cloned settings vector (leaving slots `0..prev_end` and `z_head` `0-ULP` immutable).
fn solve_exclusive_tier_afars_slice(
    cand_model: &SonaV5ModelF64,
    prev_wire: &ControlBusAfarsV5Wire,
    extended_routing: &AfarsRoutingPlan,
    prev_settings: &[PerSettingSolveResult],
    prefix_cache: &MatryoshkaPrefixCache,
    ctx: &UpperTierAfarsCtx<'_>,
) -> Option<Vec<PerSettingSolveResult>> {
    let prev_end = usize::from(prev_wire.hdr.num_targets);
    let new_end = extended_routing.target_ids.len().min(AFARS_MAX_TARGETS);
    if new_end <= prev_end || !tier_has_active_strip_readout(cand_model, ctx.tier) {
        return None;
    }
    let slice_ids = &extended_routing.target_ids[prev_end..new_end];
    let slice_kinds = &extended_routing.target_kinds[prev_end..new_end];
    let slice_len = slice_ids.len();

    let mut slice_cfg = *ctx.homotopy_cfg;
    slice_cfg.tier = ctx.tier;
    slice_cfg.max_iters_per_setting = slice_cfg.max_iters_per_setting.clamp(2, 3);
    slice_cfg.enable_multiple_shooting = false;
    slice_cfg.enable_macro_polish = false;
    slice_cfg.max_eval_frames = if slice_cfg.max_eval_frames > 0 {
        slice_cfg.max_eval_frames.min(4_096)
    } else {
        4_096
    };

    let solved_slices: Vec<Option<PerSettingSolveResult>> =
        deterministic_map_ordered(prev_settings.len(), ctx.parallel, |idx| {
            let prev_s = &prev_settings[idx];
            if !prev_s.enabled || prev_s.is_reference_pivot || prev_s.is_sweep {
                return Ok(None);
            }
            // Skip upper-tier slice BPTT on stems already deeply converged at `prev_tier`.
            if let Some(entry) = prefix_cache
                .entries
                .iter()
                .find(|e| e.stem_index == prev_s.stem_index)
            {
                let sc = match (ctx.tier, entry.scores.master.as_ref()) {
                    (Tier::Pro | Tier::Ultra, Some(m)) => m,
                    _ => &entry.scores.live,
                };
                if sc.domains.phase_lock_db <= -42.0 && sc.domains.tone_ltas_db <= 0.12 {
                    return Ok(None);
                }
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
            let opts = SubspaceLmSolveOptions {
                lock_z_head_zero: true,
                ..SubspaceLmSolveOptions::default()
            };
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
    if solved_slices.iter().all(Option::is_none) {
        return None;
    }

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

/// Returns `true` when at least one strip newly unlocked at `tier` has non-zero ingress gains.
fn tier_has_active_strip_ingress(model: &SonaV5ModelF64, tier: Tier) -> bool {
    tier_new_strip_range(tier).any(|s| {
        if s >= SONA_V5_MAX_STRIPS {
            return false;
        }
        let st = &model.strips[s];
        st.w_in_mid.iter().any(|&v| v.abs() > 1.0e-6)
            || st.w_in_side.iter().any(|&v| v.abs() > 1.0e-6)
            || st.w_hwy_mid.iter().any(|&v| v.abs() > 1.0e-6)
            || st.w_hwy_side.iter().any(|&v| v.abs() > 1.0e-6)
            || st.w_vt_mid.iter().any(|&v| v.abs() > 1.0e-6)
            || st.w_vt_side.iter().any(|&v| v.abs() > 1.0e-6)
    })
}

/// Seeds active non-collinear upper-tier strips directly from `prefix_cache`'s already-evaluated
/// `1.5-Entmax` per-stem residuals (`< 2 ms`, zero extra VM rollouts).
fn build_attended_seed_from_prefix_cache(
    locked_prev_model: &SonaV5ModelF64,
    saved_cb: &ControlBusAfarsV5Wire,
    prefix_cache: &MatryoshkaPrefixCache,
    stem_salience: &[(u16, f64)],
    ctx: &UpperTierAfarsCtx<'_>,
) -> SonaV5ModelF64 {
    let mut ranked: Vec<(usize, f64)> = prefix_cache
        .entries
        .iter()
        .enumerate()
        .filter_map(|(idx, e)| {
            let w = stem_salience
                .iter()
                .find(|&&(id, _)| id == e.stem_index)
                .map_or(0.0, |&(_, a)| a);
            (w > ATTENDED_SEED_MIN_ALPHA).then_some((idx, w))
        })
        .collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    ranked.truncate(ATTENDED_SEED_MAX_STEMS);

    let mut res_bufs: Vec<(Vec<f64>, Vec<f64>, f64)> = Vec::with_capacity(ranked.len().max(1));
    for (idx, alpha) in ranked {
        let e = &prefix_cache.entries[idx];
        let n = e
            .target_l
            .len()
            .min(e.live_out_l.len())
            .min(ATTENDED_RESIDUAL_MAX_FRAMES);
        let w = e.warmup.min(n / 4);
        if n <= w + 64 {
            continue;
        }
        let rl: Vec<f64> = e.target_l[w..n]
            .iter()
            .zip(&e.live_out_l[w..n])
            .map(|(&t, &y)| t - y)
            .collect();
        let rr: Vec<f64> = e.target_r[w..n]
            .iter()
            .zip(&e.live_out_r[w..n])
            .map(|(&t, &y)| t - y)
            .collect();
        res_bufs.push((rl, rr, alpha));
    }
    let refs: Vec<(&[f64], &[f64], f64)> = res_bufs
        .iter()
        .map(|(l, r, a)| (l.as_slice(), r.as_slice(), *a))
        .collect();
    seed_upper_tier_strips_from_attended_residuals(
        locked_prev_model,
        saved_cb,
        ctx.tier,
        ctx.prev_tier,
        &refs,
        ctx.sample_rate_hz,
        ctx.is_stereo,
    )
}

/// Solves a closed-form mode-matched (`Live 2x` on `Full`, `Master 4x` with `delta_pdc` alignment
/// on `Pro` and `Ultra`) upper-strip `VarPro` candidate on `ReferencePivot` when it sits at
/// default control settings (`REQ-5.5`).
fn solve_mode_matched_star_varpro_candidate(
    seeded_cand: &SonaV5ModelF64,
    locked_prev_model: &SonaV5ModelF64,
    saved_cb: &ControlBusAfarsV5Wire,
    ctx: &UpperTierAfarsCtx<'_>,
    use_master4x: bool,
) -> Option<SonaV5ModelF64> {
    let star = ctx
        .stems
        .iter()
        .find(|s| s.enabled && !s.is_sweep && s.is_reference_pivot)?;
    if !ctx
        .meta
        .moved_controls_from_default(&star.switch_opts, &star.u_norm)
        .is_empty()
    {
        return None;
    }
    let cap = if ctx.fast_mode { 8_192 } else { 65_536 };
    let n_star = star.aligned_len().min(cap);
    let w = ctx.warmup_frames.min(n_star / 4);
    let dl = &star.dry_l[..n_star];
    let dr = if ctx.is_stereo {
        &star.dry_r[..n_star]
    } else {
        dl
    };
    let tl = &star.target_l[..n_star];
    let tr = if ctx.is_stereo {
        &star.target_r[..n_star]
    } else {
        tl
    };
    let eval_cfg = SonaV5EvalConfig {
        tier: ctx.tier,
        sample_rate_hz: ctx.sample_rate_hz,
        oversample_factor: ctx.oversample_factor,
        ..SonaV5EvalConfig::default()
    };
    let unlock_col = tier_basis_dim(ctx.prev_tier);
    let mut cand = seeded_cand.clone();
    let solved_ok = if matches!(ctx.tier, Tier::Pro | Tier::Ultra)
        && use_master4x
        && n_star > SONA_V5_MASTER_4X_PDC + w + 256
    {
        if let Ok(phi_m4) = extract_v5_basis_matrix_master4x(&cand, dl, dr, &eval_cfg) {
            let delta_pdc = SONA_V5_MASTER_4X_PDC.saturating_sub(CORE_PDC_LIVE_2X);
            let mut tl_shift = vec![0.0_f64; n_star];
            let mut tr_shift = vec![0.0_f64; n_star];
            tl_shift[delta_pdc..n_star].copy_from_slice(&tl[..n_star - delta_pdc]);
            tr_shift[delta_pdc..n_star].copy_from_slice(&tr[..n_star - delta_pdc]);
            let vp_cfg = VarProConfig {
                warmup_frames: w + delta_pdc,
                ridge_rel: 1.0e-5,
                mean_gamma_phase_sq: 0.95,
                alternating_rounds: 1,
                gauss_seidel_polish: true,
                unlock_from_col: unlock_col,
                lock_g_di_zero: false,
            };
            solve_alternating_monic_varpro(
                &mut cand,
                &phi_m4,
                StereoTrainingPairs {
                    in_l: dl,
                    in_r: dr,
                    target_l: &tl_shift,
                    target_r: &tr_shift,
                },
                &eval_cfg,
                &vp_cfg,
                false,
            )
            .is_ok()
        } else {
            false
        }
    } else if let Ok(phi_raw) = extract_v5_basis_matrix_1x(&cand, dl, dr, &eval_cfg) {
        let phi = filter_basis_by_t_reflections(&phi_raw, &cand, &eval_cfg);
        let vp_cfg = VarProConfig {
            warmup_frames: w,
            ridge_rel: 1.0e-5,
            mean_gamma_phase_sq: 0.95,
            alternating_rounds: 1,
            gauss_seidel_polish: true,
            unlock_from_col: unlock_col,
            lock_g_di_zero: false,
        };
        solve_alternating_monic_varpro(
            &mut cand,
            &phi,
            StereoTrainingPairs {
                in_l: dl,
                in_r: dr,
                target_l: tl,
                target_r: tr,
            },
            &eval_cfg,
            &vp_cfg,
            false,
        )
        .is_ok()
    } else {
        false
    };
    if !solved_ok {
        return None;
    }
    enforce_lower_tier_lock(&mut cand, locked_prev_model, ctx.tier);
    *cand.control_bus = *saved_cb;
    let _ = snap_tier_to_exact_wire(&mut cand, ctx.tier);
    enforce_lower_tier_lock(&mut cand, locked_prev_model, ctx.tier);
    *cand.control_bus = *saved_cb;
    Some(cand)
}

/// Evaluates upper-strip `w_ro_head[s]` regression + mode-matched attended-residual seeding +
/// exclusive tier-`t` `AFARS` slice assembly on top of `cand_strips_model`, then applies strict
/// cross-stem JND monotonicity gating across `ReferencePivot` AND all off-center stems (falling
/// back cleanly to `0-ULP` `W_ro,t = 0` when every upper candidate regresses any stem).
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
    let strips_active = tier_has_active_strip_ingress(cand_strips_model, tier);

    let tb_cfg = AfarsTierBoostConfig {
        sample_rate_hz,
        oversample_factor,
        warmup_frames,
        is_stereo,
        max_eval_frames: if fast_mode { 4_096 } else { 32_768 },
        star_max_eval_frames: 0,
        ..AfarsTierBoostConfig::default()
    };
    let run_ro_head = |model: &mut SonaV5ModelF64| -> bool {
        *model.control_bus = saved_cb;
        let ok = solve_modulated_upper_strip_candidate(
            model,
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
        if ok {
            enforce_lower_tier_lock(model, locked_prev_model, tier);
            *model.control_bus = saved_cb;
            let _ = snap_tier_to_exact_wire(model, tier);
            enforce_lower_tier_lock(model, locked_prev_model, tier);
            *model.control_bus = saved_cb;
        }
        ok
    };

    // 1. Full-coreset upper-strip modulated `w_ro_head[s]` regression onto frozen Arena 0 `z_head`,
    //    paired with active non-collinear attended-residual seeds when `cand_strips_model` fell
    //    back to dead zeroed strips or when `Pro`/`Ultra` can directly resolve `Master 4x` errors.
    let mut cand_ro_head_opt: Option<SonaV5ModelF64> = None;
    if strips_active {
        let mut m = cand_strips_model.clone();
        if run_ro_head(&mut m) {
            cand_ro_head_opt = Some(m);
        }
    }

    let mut seeded_ro_head_opt: Option<SonaV5ModelF64> = None;
    let mut seeded_varpro_opt: Option<SonaV5ModelF64> = None;
    if !strips_active || matches!(tier, Tier::Pro | Tier::Ultra) {
        let attended_seed = build_attended_seed_from_prefix_cache(
            locked_prev_model,
            &saved_cb,
            prefix_cache,
            &stem_salience,
            ctx,
        );
        let mut m_mod = attended_seed.clone();
        if run_ro_head(&mut m_mod) {
            seeded_ro_head_opt = Some(m_mod);
        }
        seeded_varpro_opt = solve_mode_matched_star_varpro_candidate(
            &attended_seed,
            locked_prev_model,
            &saved_cb,
            ctx,
            use_master4x,
        );
    }

    // 2. Exclusive tier-`t` `AFARS` target slice (`tier_target_end[t-1]..tier_target_end[t]`).
    let base_for_slice_opt: Option<&SonaV5ModelF64> = cand_ro_head_opt
        .as_ref()
        .or(seeded_ro_head_opt.as_ref())
        .or(seeded_varpro_opt.as_ref())
        .or_else(|| strips_active.then_some(cand_strips_model));
    let (extended_routing, slice_added_targets, cand_with_slice) =
        if let Some(base_for_slice) = base_for_slice_opt {
            let ext_routing = extend_routing_plan_for_tier(routing, base_for_slice, tier);
            let prev_end = usize::from(saved_cb.hdr.num_targets);
            let added = ext_routing.target_ids.len().saturating_sub(prev_end);
            let solved = if !fast_mode && added > 0 {
                if let Some(merged_settings) = solve_exclusive_tier_afars_slice(
                    base_for_slice,
                    &saved_cb,
                    &ext_routing,
                    settings,
                    prefix_cache,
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
            (ext_routing, added, solved)
        } else {
            (routing.clone(), 0, None)
        };

    // 3. Cross-stem JND monotonicity gate across slice, modulated ro_head, mode-matched VarPro,
    //    strips-only, and 0-ULP fallback.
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
    if let Some(ref m_ro) = cand_ro_head_opt {
        consider(m_ro, false, None);
    }
    if let Some(ref m_sro) = seeded_ro_head_opt {
        consider(m_sro, false, None);
    }
    if let Some(ref m_svp) = seeded_varpro_opt {
        consider(m_svp, false, None);
    }
    if strips_active {
        let mut strips_clean = cand_strips_model.clone();
        *strips_clean.control_bus = saved_cb;
        consider(&strips_clean, false, None);
    }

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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tier_has_active_strip_ingress_detects_zero_vs_seeded_strips() {
        let mut model = SonaV5ModelF64::new(48_000.0);
        zero_init_additive_tier(&mut model, Tier::Full);
        assert!(!tier_has_active_strip_ingress(&model, Tier::Full));
        model.strips[1].w_in_mid[0] = 0.5;
        assert!(tier_has_active_strip_ingress(&model, Tier::Full));
        zero_init_additive_tier(&mut model, Tier::Pro);
        assert!(!tier_has_active_strip_ingress(&model, Tier::Pro));
        model.strips[3].w_hwy_mid[1] = -0.25;
        assert!(tier_has_active_strip_ingress(&model, Tier::Pro));
    }
}
