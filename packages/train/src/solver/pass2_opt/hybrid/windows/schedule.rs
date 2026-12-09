//! Sample-rate-invariant two-scale training schedule (`Scale 1` fast windows + `Scale 2` macro
//! capsule) and dry-guided Zone `1..3` stratification (`SPEC.md` §3.1.1, §3.1.2, `ADR-0029` §2.3).

use crate::error::TrainError;
use crate::perceptual::loss::dual_weights::{
    MAX_ULTRA_UATT_SCORE_REGRESSION_DB, uatt_max_ratio, uatt_score_db,
};
use crate::perceptual::loss::{UattLossWeights, build_dry_guide_signal};
use crate::perceptual::uatt::repeatability::DryGuide;

use super::super::super::super::model::{SonaModelF64, snap_model_fp16, snap_non_readout_fp16};
use super::super::super::matryoshka::{
    MatryoshkaEvalCtx, eval_joint_matryoshka_with_hinge_and_grad, normalized_tier_weights,
};
use super::super::super::qat_polish::{
    run_pass2_ste_qat_polish, run_pass2d_joint_ste_qat, snap_tier_overrides_fp16,
};
use super::super::super::theta::{TIER_QUADS, ThetaLayout, has_active_op_t};
use super::super::contrastive_film::leverage_anchor::{
    preserves_control_leverage_floors, reconcile_anchored_tier_overrides,
};
use super::{
    HybridCtx, UattCapsuleMetrics, WindowEval, build_representative_window,
    build_window_at_with_cutoff, eval_full_capsule_metrics, is_pass2_metrics_acceptable,
    refresh_lower_tiers_varpro_full, sync_tier_override_from_top_level,
    sync_top_level_from_tier_override, tier_for_index,
};

/// Canonical fast-scale window duration in seconds (`4_096 / 48_000 ~= 0.08533 s`).
pub(in crate::solver::pass2_opt) const FAST_SCALE_DURATION_SEC: f64 = 4_096.0 / 48_000.0;
/// Minimum clamped fast-scale window length (`2_048` samples).
pub(in crate::solver::pass2_opt) const FAST_SCALE_MIN_FRAMES: usize = 2_048;
/// Maximum clamped fast-scale window length (`16_384` samples).
pub(in crate::solver::pass2_opt) const FAST_SCALE_MAX_FRAMES: usize = 16_384;
/// Number of dry-stratified fast-scale windows evaluated per step (`K_win = 3`: Peak, Nominal, Quiet).
pub(in crate::solver::pass2_opt) const FAST_SCALE_WINDOW_COUNT: usize = 3;
/// High-pass modulation frequency cutoff (`24.0 Hz`) applied to fast-scale windows.
pub(in crate::solver::pass2_opt) const FAST_SCALE_SLOW_MOD_CUTOFF_HZ: f64 = 24.0;
/// Macro-capsule duration cap (`2.0 s`) under normal full-convergence runs.
pub(in crate::solver::pass2_opt) const MACRO_DURATION_SEC: f64 = 2.0;
/// Macro-capsule sample cap (`24_000` frames) when `fast_threshold_stop` is enabled.
pub(in crate::solver::pass2_opt) const MACRO_FAST_THRESHOLD_CAP_FRAMES: usize = 24_000;
/// Streaming macro-capsule chunk size in `1x` frames (`16_384 = 64 * 256` tiles).
pub(in crate::solver::pass2_opt) const STREAMING_CHUNK_FRAMES: usize = 16_384;

const _: () = assert!(FAST_SCALE_MIN_FRAMES < FAST_SCALE_MAX_FRAMES);
const _: () = assert!(FAST_SCALE_MAX_FRAMES == STREAMING_CHUNK_FRAMES);
const _: () = assert!(STREAMING_CHUNK_FRAMES.is_multiple_of(256));
const _: () = assert!(FAST_SCALE_WINDOW_COUNT == 3);
const _: () = assert!(MACRO_FAST_THRESHOLD_CAP_FRAMES > FAST_SCALE_MAX_FRAMES);

/// Derived sample-rate-invariant fast-window (`Scale 1`) and macro-capsule (`Scale 2`) schedule.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(in crate::solver::pass2_opt) struct TwoScaleSchedule {
    /// Fast-window length (`N_fast = clamp(round(0.08533 * fs), 2048, 16384).min(n_active)`).
    pub n_fast: usize,
    /// Number of dry-guided stratified fast windows (`K_win = 3`).
    pub k_fast_windows: usize,
    /// Macro-capsule frame budget (`min(n_active, 24_000)` if `fast_threshold_stop`, else `min(n_active, round(2.0 * fs))`).
    pub n_macro: usize,
    /// Streaming chunk size in `1x` frames (`16_384`).
    pub streaming_chunk_frames: usize,
    /// Slow-modulation cutoff (`Some(24.0)` Hz) enforced on `Scale 1` fast windows.
    pub mask_slow_modulation_below_hz: Option<f64>,
}

/// Computes the canonical sample-rate-invariant [`TwoScaleSchedule`] for `sample_rate_hz`,
/// un-warmed/aligned length `n_active`, and `fast_threshold_stop`.
#[must_use]
pub(in crate::solver::pass2_opt) fn compute_two_scale_schedule(
    sample_rate_hz: f64,
    n_active: usize,
    fast_threshold_stop: bool,
) -> TwoScaleSchedule {
    if n_active == 0 {
        return TwoScaleSchedule {
            n_fast: 0,
            k_fast_windows: FAST_SCALE_WINDOW_COUNT,
            n_macro: 0,
            streaming_chunk_frames: STREAMING_CHUNK_FRAMES,
            mask_slow_modulation_below_hz: Some(FAST_SCALE_SLOW_MOD_CUTOFF_HZ),
        };
    }
    let sr = if sample_rate_hz.is_finite() && sample_rate_hz > 0.0 {
        sample_rate_hz
    } else {
        48_000.0
    };
    let raw_fast = (FAST_SCALE_DURATION_SEC * sr).round() as usize;
    let n_fast = raw_fast
        .clamp(FAST_SCALE_MIN_FRAMES, FAST_SCALE_MAX_FRAMES)
        .min(n_active);
    let raw_macro = (MACRO_DURATION_SEC * sr).round() as usize;
    let n_macro = if fast_threshold_stop {
        n_active.min(MACRO_FAST_THRESHOLD_CAP_FRAMES)
    } else {
        n_active.min(raw_macro)
    };
    TwoScaleSchedule {
        n_fast,
        k_fast_windows: FAST_SCALE_WINDOW_COUNT,
        n_macro,
        streaming_chunk_frames: STREAMING_CHUNK_FRAMES,
        mask_slow_modulation_below_hz: Some(FAST_SCALE_SLOW_MOD_CUTOFF_HZ),
    }
}

/// Selects `count` deterministic window start offsets stratified across `DryGuide` Zones `3`
/// (peak), `2` (nominal sustain), and `1` (quiet/decay) solely from dry input `(in_l, in_r)`,
/// making placement invariant to target scaling, compression, or saturation.
#[must_use]
pub(in crate::solver::pass2_opt) fn select_dry_stratified_window_starts(
    in_l: &[f64],
    in_r: &[f64],
    sample_rate_hz: f64,
    single_input: bool,
    win_len: usize,
    count: usize,
) -> Vec<usize> {
    let n = in_l.len().min(in_r.len());
    let k = count.max(1);
    let wl = win_len.clamp(1, n.max(1));
    if n == 0 || wl >= n {
        return vec![0; 1];
    }
    let dry = build_dry_guide_signal(&in_l[..n], &in_r[..n], single_input);
    let guide = DryGuide::new(&dry, sample_rate_hz);
    let nf = guide.zone.len();
    let hop = guide.hop.max(1);

    // Prefix sums over Zone 0..=3 grid counts plus dry energy per sample window.
    let mut pref = vec![[0_usize; 4]; nf + 1];
    for (idx, &z) in guide.zone.iter().enumerate() {
        pref[idx + 1] = pref[idx];
        pref[idx + 1][z.min(3)] += 1;
    }

    let slack = n - wl;
    let max_candidates = 64_usize;
    let stride = (slack / max_candidates).max(1);
    let mut candidates: Vec<usize> = (0..=slack).step_by(stride).collect();
    if *candidates.last().unwrap_or(&0) != slack {
        candidates.push(slack);
    }

    let span_zones = |s: usize| -> [f64; 4] {
        let e = s + wl;
        let g0 = (s / hop).min(nf.saturating_sub(1));
        let g1 = e.div_ceil(hop).clamp(g0 + 1, nf);
        let cnt = (g1 - g0).max(1) as f64;
        [
            (pref[g1][0] - pref[g0][0]) as f64 / cnt,
            (pref[g1][1] - pref[g0][1]) as f64 / cnt,
            (pref[g1][2] - pref[g0][2]) as f64 / cnt,
            (pref[g1][3] - pref[g0][3]) as f64 / cnt,
        ]
    };

    let dry_rms_sq = |s: usize| -> f64 {
        let step = (wl / 128).max(1);
        let mut sum = 0.0_f64;
        let mut cnt = 0.0_f64;
        let mut i = s;
        while i < s + wl {
            sum += dry[i] * dry[i];
            cnt += 1.0;
            i += step;
        }
        sum / cnt.max(1.0)
    };

    let overlap_pen = |s: usize, chosen: &[usize]| -> f64 {
        let mut pen = 0.0_f64;
        let wlf = wl as f64;
        for &c in chosen {
            let ov = (s + wl).min(c + wl).saturating_sub(s.max(c));
            pen = pen.max((ov as f64) / wlf);
        }
        pen
    };

    // Order target zone focus: Peak (Zone 3) -> Nominal (Zone 2) -> Quiet/Decay (Zone 1),
    // preferring a quiet/decay boundary spanning a Zone 0 silent gap when silent gaps exist.
    let has_zone0_gaps = pref[nf][0] > 0;
    let zone_order = [3_usize, 2_usize, 1_usize];
    let mut chosen = Vec::with_capacity(k);
    for slot in 0..k {
        let target_zone = zone_order[slot % zone_order.len()];
        let mut best_s = candidates[0];
        let mut best_score = f64::NEG_INFINITY;
        for &s in &candidates {
            let zf = span_zones(s);
            let active = zf[1] + zf[2] + zf[3];
            let rms = dry_rms_sq(s);
            let ov = overlap_pen(s, &chosen);
            let score = match target_zone {
                3 => 2.0 * zf[3] + 0.35 * active + 0.05 * rms.sqrt() - 1.25 * ov,
                2 => 2.0 * zf[2] + 0.35 * active + 0.02 * rms.sqrt() - 1.25 * ov,
                _ => {
                    let active_gate = if active > 0.05 { 0.4 * active } else { -1.0 };
                    let gap_boundary_bonus = if has_zone0_gaps
                        && zf[0] >= 0.10
                        && active >= 0.20
                        && (zf[1] >= 0.10 || zf[2] >= 0.20)
                    {
                        1.5 + 0.5 * zf[0].min(0.45)
                    } else {
                        0.0
                    };
                    2.0 * zf[1] + 0.25 * zf[2] + active_gate + gap_boundary_bonus - 1.25 * ov
                }
            };
            if score > best_score {
                best_score = score;
                best_s = s;
            }
        }
        chosen.push(best_s);
    }
    chosen
}

/// Builds `Scale 1` dry-`DryGuide`-stratified [`WindowEval`] windows with `mask_slow_modulation_below_hz = Some(24.0)`.
pub(in crate::solver::pass2_opt::hybrid) fn build_dry_stratified_windows(
    ctx: &HybridCtx<'_>,
    win_len: usize,
    count: usize,
) -> Result<Vec<WindowEval>, TrainError> {
    let n = ctx.pairs.aligned_len();
    let wl = win_len.clamp(64.min(n), n);
    let starts = select_dry_stratified_window_starts(
        &ctx.pairs.in_l[..n],
        &ctx.pairs.in_r[..n],
        ctx.config.sample_rate_hz,
        ctx.config.single_input,
        wl,
        count,
    );
    let mut windows = Vec::with_capacity(starts.len());
    for s in starts {
        windows.push(build_window_at_with_cutoff(
            ctx,
            s,
            wl,
            Some(FAST_SCALE_SLOW_MOD_CUTOFF_HZ),
        )?);
    }
    Ok(windows)
}

#[must_use]
fn should_revert_outer_qat_guard(
    pre: UattCapsuleMetrics,
    post: UattCapsuleMetrics,
    pre_viol: usize,
    post_viol: usize,
    use_joint: bool,
    linear_only: bool,
    anchor_preserved: bool,
) -> bool {
    if !anchor_preserved {
        return true;
    }
    let post_finite = post.accept_obj.is_finite()
        && post.top_tier_loss.is_finite()
        && post.top_tier_uatt_score_db.is_finite()
        && post.top_tier_max_ratio.is_finite();
    if !post_finite {
        return true;
    }
    let top_tier_worse = post.top_tier_uatt_score_db > pre.top_tier_uatt_score_db
        && post.top_tier_phase_lock_db > pre.top_tier_phase_lock_db;
    let within_cap = !pre.accept_obj.is_finite()
        || !pre.top_tier_uatt_score_db.is_finite()
        || (post.accept_obj <= pre.accept_obj + MAX_ULTRA_UATT_SCORE_REGRESSION_DB
            && post.top_tier_uatt_score_db
                <= pre.top_tier_uatt_score_db + MAX_ULTRA_UATT_SCORE_REGRESSION_DB);
    if use_joint && !linear_only {
        if !within_cap
            || post_viol > pre_viol
            || !is_pass2_metrics_acceptable(pre, post, true, false)
        {
            true
        } else if post_viol < pre_viol {
            false
        } else {
            top_tier_worse
        }
    } else {
        top_tier_worse || !is_pass2_metrics_acceptable(pre, post, use_joint, false)
    }
}

fn eval_full_capsule_qat_metrics_and_viol(
    ctx: &HybridCtx<'_>,
    model: &SonaModelF64,
    use_joint: bool,
    linear_only: bool,
    tier_weights: [UattLossWeights; 4],
) -> Result<(UattCapsuleMetrics, usize), TrainError> {
    if !use_joint || linear_only || ctx.max_tier == 0 {
        let m = eval_full_capsule_metrics(ctx, model, use_joint, tier_weights)?;
        return Ok((m, 0));
    }
    let ti = ctx.max_tier.min(3);
    let top_tier = tier_for_index(ti);
    let active_mask = ctx.full_loss.active_domain_mask();
    let layout = ThetaLayout::for_tier_from_model(model, ti, false, false, ctx.max_tau);
    let out = eval_joint_matryoshka_with_hinge_and_grad(
        &MatryoshkaEvalCtx {
            runner: ctx.runner,
            pairs: ctx.pairs,
            loss_eval: ctx.full_loss,
            tier_weights,
            layout: &layout,
            space_jac: None,
            max_tier: ti,
            use_pcgrad: false,
        },
        model,
        false,
        true,
    )?;
    let nwt = normalized_tier_weights(ti);
    let mut accept_obj = 0.0_f64;
    for t in 0..=ti {
        let wt = nwt[t];
        if wt <= 0.0 {
            continue;
        }
        let sc = uatt_score_db(tier_for_index(t), &out.tier_raws[t], active_mask);
        if !sc.is_finite() {
            accept_obj = f64::INFINITY;
            break;
        }
        accept_obj += wt * sc;
    }
    let top_raw = out.tier_raws[ti];
    let top_loss = if out.tier_losses[ti].is_finite() {
        out.tier_losses[ti]
    } else {
        f64::INFINITY
    };
    let top_score = uatt_score_db(top_tier, &top_raw, active_mask);
    let top_ratio = uatt_max_ratio(top_tier, &top_raw, active_mask);
    let metrics = UattCapsuleMetrics {
        accept_obj,
        top_tier_loss: top_loss,
        top_tier_phase_lock_db: out.tier_phase_lock_db[ti],
        top_tier_uatt_score_db: top_score,
        top_tier_max_ratio: top_ratio,
        top_tier_raw: top_raw,
        all_tier_raws: out.tier_raws,
        active_mask,
        top_tier,
    };
    Ok((metrics, out.monotone_violation_count))
}

pub(in crate::solver::pass2_opt::hybrid) fn run_phase2d_guarded_qat(
    ctx: &HybridCtx<'_>,
    work_model: &mut SonaModelF64,
    pre_qat_loss: f64,
    pre_qat_phase_lock_db: f64,
    linear_only: bool,
) -> Result<(usize, f64, f64, f64), TrainError> {
    let max_tier = ctx.max_tier;
    reconcile_anchored_tier_overrides(
        ctx.config.control_leverage_anchor.as_ref(),
        work_model,
        max_tier,
    );
    sync_top_level_from_tier_override(work_model, max_tier);
    if ctx.config.qat_polish_steps == 0 {
        if linear_only {
            snap_non_readout_fp16(work_model);
        } else {
            snap_model_fp16(work_model);
            snap_tier_overrides_fp16(work_model);
        }
        return Ok((0_usize, pre_qat_loss, pre_qat_loss, pre_qat_phase_lock_db));
    }

    let n = ctx.pairs.aligned_len();
    let use_joint = ctx.config.use_progressive_matryoshka && max_tier > 0;
    let weights_final = UattLossWeights::homotopy_at(1.0);
    let mut pre_qat_snapped = work_model.clone();
    if linear_only {
        snap_non_readout_fp16(&mut pre_qat_snapped);
    } else {
        snap_model_fp16(&mut pre_qat_snapped);
        snap_tier_overrides_fp16(&mut pre_qat_snapped);
    }

    let q_final = TIER_QUADS[max_tier];
    let include_extras = has_active_op_t(work_model, q_final) || work_model.active_kautz_pairs > 0;
    let qat_layout = if linear_only {
        ThetaLayout::for_tier_from_model_linear_modal(
            work_model,
            max_tier,
            true,
            true,
            ctx.max_tau,
            ctx.kautz_r_max,
        )
    } else {
        ThetaLayout::for_tier_from_model_qat(
            work_model,
            max_tier,
            include_extras,
            ctx.max_tau,
            ctx.kautz_r_max,
        )
    };
    let sched =
        compute_two_scale_schedule(ctx.config.sample_rate_hz, n, ctx.config.fast_threshold_stop);
    let qat_win = build_representative_window(ctx, sched.n_macro.max(64.min(n)))?;
    let (pre_qat_full, pre_viol) = eval_full_capsule_qat_metrics_and_viol(
        ctx,
        &pre_qat_snapped,
        use_joint,
        linear_only,
        [weights_final; 4],
    )?;

    let qat = if linear_only {
        let out = run_pass2_ste_qat_polish(
            ctx.runner,
            work_model,
            &qat_win.pairs(ctx.pairs),
            qat_win.loss(ctx.full_loss),
            weights_final,
            &qat_layout,
            ctx.config,
        )?;
        sync_tier_override_from_top_level(work_model, max_tier);
        if use_joint {
            refresh_lower_tiers_varpro_full(ctx, weights_final, work_model)?;
        }
        out
    } else {
        run_pass2d_joint_ste_qat(
            ctx.runner,
            work_model,
            &qat_win.pairs(ctx.pairs),
            qat_win.loss(ctx.full_loss),
            [weights_final; 4],
            &qat_layout,
            ctx.config,
            max_tier,
        )?
    };
    if !qat.baseline_loss.is_finite()
        || !qat.best_loss.is_finite()
        || !qat.best_phase_lock_db.is_finite()
    {
        *work_model = pre_qat_snapped;
        return Ok((
            qat.steps_run,
            pre_qat_full.top_tier_loss,
            pre_qat_full.top_tier_loss,
            pre_qat_full.top_tier_phase_lock_db,
        ));
    }

    let (post_qat_full, post_viol) = eval_full_capsule_qat_metrics_and_viol(
        ctx,
        work_model,
        use_joint,
        linear_only,
        [weights_final; 4],
    )?;
    let anchor_opt = ctx.config.control_leverage_anchor.as_ref();
    let pre_anchor_ok = preserves_control_leverage_floors(anchor_opt, &pre_qat_snapped);
    let post_anchor_ok = preserves_control_leverage_floors(anchor_opt, work_model);
    let anchor_preserved = !pre_anchor_ok || post_anchor_ok;
    if should_revert_outer_qat_guard(
        pre_qat_full,
        post_qat_full,
        pre_viol,
        post_viol,
        use_joint,
        linear_only,
        anchor_preserved,
    ) {
        *work_model = pre_qat_snapped;
        Ok((
            qat.steps_run,
            pre_qat_full.top_tier_loss,
            pre_qat_full.top_tier_loss,
            pre_qat_full.top_tier_phase_lock_db,
        ))
    } else {
        Ok((
            qat.steps_run,
            pre_qat_full.top_tier_loss.max(post_qat_full.top_tier_loss),
            post_qat_full.top_tier_loss,
            post_qat_full.top_tier_phase_lock_db,
        ))
    }
}

#[cfg(test)]
mod tests {
    use core::f64::consts::TAU;

    use crate::perceptual::loss::build_dry_guide_signal;
    use crate::perceptual::uatt::repeatability::DryGuide;

    use super::*;

    #[test]
    fn test_two_scale_schedule_formula_across_all_standard_sample_rates() {
        let cases = [
            (44_100.0_f64, 3_763_usize, 88_200_usize),
            (48_000.0, 4_096, 96_000),
            (88_200.0, 7_526, 176_400),
            (96_000.0, 8_192, 192_000),
            (176_400.0, 15_053, 352_800),
            (192_000.0, 16_384, 384_000),
        ];
        for &(sr, exp_fast, exp_macro) in &cases {
            let n_active = 500_000_usize;
            let full = compute_two_scale_schedule(sr, n_active, false);
            assert_eq!(full.n_fast, exp_fast, "n_fast mismatch at {sr} Hz");
            assert_eq!(full.k_fast_windows, 3);
            assert_eq!(full.n_macro, exp_macro, "n_macro mismatch at {sr} Hz");
            assert_eq!(full.streaming_chunk_frames, 16_384);
            assert_eq!(full.mask_slow_modulation_below_hz, Some(24.0));

            let capped = compute_two_scale_schedule(sr, n_active, true);
            assert_eq!(capped.n_fast, exp_fast);
            assert_eq!(capped.n_macro, 24_000);

            let short = compute_two_scale_schedule(sr, 2_500, false);
            assert_eq!(short.n_fast, 2_500);
            assert_eq!(short.n_macro, 2_500);
        }
    }

    #[test]
    fn test_dry_stratified_windows_cover_zones_and_remain_invariant_to_wet_compression() {
        let sr = 48_000.0_f64;
        let seg = 8_192_usize;
        let n = 4 * seg;
        let mut in_l = vec![0.0_f64; n];
        let mut in_r = vec![0.0_f64; n];
        // Seg 0: Quiet Zone 1 (-23 dBFS vs peak)
        // Seg 1: Nominal Zone 2 (-11 dBFS vs peak)
        // Seg 2: Peak Zone 3 (0 dBFS)
        // Seg 3: Quiet Gate/Silence (-45 dBFS)
        let amps = [0.07_f64, 0.28_f64, 1.0_f64, 0.004_f64];
        for (idx, (&amp, chunk)) in amps.iter().zip(in_l.chunks_mut(seg)).enumerate() {
            for (t, v) in chunk.iter_mut().enumerate() {
                let g = (idx * seg + t) as f64;
                *v = amp * (TAU * 330.0 * g / sr).sin();
            }
        }
        for i in 0..n {
            in_r[i] = 0.85 * in_l[i];
        }

        let wl = 4_096_usize;
        let starts = select_dry_stratified_window_starts(&in_l, &in_r, sr, false, wl, 3);
        assert_eq!(starts.len(), 3);

        let dry = build_dry_guide_signal(&in_l, &in_r, false);
        let guide = DryGuide::new(&dry, sr);
        let zone_of = |s: usize| guide.at_sample(s + wl / 2).1;
        assert_eq!(zone_of(starts[0]), 3, "slot 0 must cover Zone 3 peak");
        assert_eq!(zone_of(starts[1]), 2, "slot 1 must cover Zone 2 nominal");
        assert_eq!(zone_of(starts[2]), 1, "slot 2 must cover Zone 1 quiet");

        // Starts rely exclusively on (in_l, in_r); any repeated call or wet nonlinearity
        // (`target_l/r = tanh(10 * in)`) leaves the stratified start indices identical.
        let starts_repeat = select_dry_stratified_window_starts(&in_l, &in_r, sr, false, wl, 3);
        assert_eq!(starts, starts_repeat);
    }

    #[test]
    fn test_dry_stratified_windows_slot2_captures_zone1_to_zone0_silent_gap_tail() {
        let sr = 48_000.0_f64;
        let n = 32_768_usize;
        let mut in_l = vec![0.0_f64; n];
        for (t, v) in in_l.iter_mut().enumerate() {
            let amp = if t < 8_192 {
                1.0
            } else if t < 16_384 {
                0.28
            } else if t < 20_480 {
                0.08
            } else if t < 24_576 {
                0.0
            } else {
                0.08
            };
            *v = amp * (TAU * 330.0 * (t as f64) / sr).sin();
        }
        let in_r = in_l.clone();
        let wl = 4_096_usize;
        let starts = select_dry_stratified_window_starts(&in_l, &in_r, sr, true, wl, 3);
        assert_eq!(starts.len(), 3);

        let dry = build_dry_guide_signal(&in_l, &in_r, true);
        let guide = DryGuide::new(&dry, sr);
        let s2 = starts[2];
        let mut z0 = 0_usize;
        let mut active = 0_usize;
        for sample in (s2..s2 + wl).step_by(32) {
            if guide.at_sample(sample).1 == 0 {
                z0 += 1;
            } else {
                active += 1;
            }
        }
        let total = (z0 + active).max(1) as f64;
        assert!(
            (z0 as f64) / total >= 0.10 && (active as f64) / total >= 0.20,
            "slot 2 must span both active signal and Zone 0 silent gap (z0={z0}, active={active})"
        );
    }

    #[test]
    fn test_phase2d_guarded_qat_skips_redundant_rollback_and_tracks_wire_snapped_violations() {
        use crate::perceptual::loss::{SharedUattLossEvaluator, UattLossConfig};
        use crate::runner::TrainRunner;
        use crate::solver::model::StereoTrainingPairs;
        use crate::solver::pass2_opt::Pass2OptConfig;

        let runner = TrainRunner::cpu();
        let n = 512_usize;
        let in_l: Vec<f64> = (0..n).map(|t| 0.32 * ((t as f64) * 0.08).sin()).collect();
        let in_r: Vec<f64> = (0..n).map(|t| 0.28 * ((t as f64) * 0.11).cos()).collect();
        let tgt_l: Vec<f64> = in_l.iter().map(|&v| 0.72 * v).collect();
        let tgt_r: Vec<f64> = in_r.iter().map(|&v| 0.68 * v).collect();
        let pairs = StereoTrainingPairs {
            in_l: &in_l,
            in_r: &in_r,
            target_l: &tgt_l,
            target_r: &tgt_r,
        };
        let full_loss = SharedUattLossEvaluator::from_stereo_pairs_and_repeatability(
            pairs,
            None,
            None,
            UattLossConfig {
                sample_rate_hz: 48_000.0,
                warmup: 32,
                ..UattLossConfig::default()
            },
        )
        .unwrap();
        let cfg = Pass2OptConfig {
            sample_rate_hz: 48_000.0,
            warmup_frames: 32,
            active_quads: 6,
            qat_polish_steps: 2,
            use_progressive_matryoshka: true,
            ..Pass2OptConfig::default()
        };
        let ctx = HybridCtx {
            runner: &runner,
            pairs,
            noise_pair: None,
            repeatability: None,
            contrastive: None,
            full_loss: &full_loss,
            config: cfg,
            warmup: 32,
            max_tau: 512.0,
            kautz_r_max: 0.9992,
            max_tier: 1,
            fast_mode: false,
            progress: None,
        };

        let mut model = SonaModelF64::new(48_000.0);
        model.core_quads[0].in_mid_weight = [1.0; 4];
        model.core_quads[0].adaa_drive = [1.1; 4];
        model.w_ro[0][6] = 0.65;
        model.w_ro[0][7] = 0.60;
        model.core_quads[4].in_mid_weight = [1.0; 4];
        // Perturb Full readout so Full > Lite (`monotone_violation_count >= 1`).
        model.w_ro[16][6] = 1.15;
        model.w_ro[16][7] = -1.10;

        let (steps, base_l, best_l, _) =
            run_phase2d_guarded_qat(&ctx, &mut model, 1.0, 0.0, false).unwrap();
        assert_eq!(steps, 2);
        assert!(base_l.is_finite() && best_l.is_finite());
        // Verify returned model has full wire snapping (both non-readouts and readouts).
        let mut wire_ref = model.clone();
        snap_model_fp16(&mut wire_ref);
        snap_tier_overrides_fp16(&mut wire_ref);
        assert_eq!(model.w_ro, wire_ref.w_ro);
        assert_eq!(model.core_quads, wire_ref.core_quads);

        let w1 = UattLossWeights::homotopy_at(1.0);
        let (m_wire, viol) =
            eval_full_capsule_qat_metrics_and_viol(&ctx, &model, true, false, [w1; 4]).unwrap();
        assert!(m_wire.top_tier_loss.is_finite());
        assert!(viol <= 1);
        // Violation reduction (`post_viol < pre_viol`) within the 0.25 dB regression cap is accepted,
        // whereas violation increase or a > 0.25 dB score blowup always reverts.
        assert!(!should_revert_outer_qat_guard(
            m_wire, m_wire, 2, 1, true, false, true
        ));
        assert!(should_revert_outer_qat_guard(
            m_wire, m_wire, 1, 2, true, false, true
        ));
        assert!(should_revert_outer_qat_guard(
            m_wire, m_wire, 2, 1, true, false, false
        ));
        let mut blown = m_wire;
        blown.accept_obj += 1.0;
        assert!(should_revert_outer_qat_guard(
            m_wire, blown, 2, 1, true, false, true
        ));
        // Even if violation count decreases (`2 -> 1`), a lower-tier UattScore collapse (> +0.25 dB)
        // must revert under the joint outer QAT guard.
        let mut lite_collapse = m_wire;
        let lite_vars =
            crate::perceptual::loss::dual_weights::tier_budget_variances(dnam_vm::Tier::Lite);
        lite_collapse.all_tier_raws[0].phase_lock =
            (m_wire.all_tier_raws[0].phase_lock * 100.0).max(100.0 * lite_vars[0]);
        assert!(should_revert_outer_qat_guard(
            m_wire,
            lite_collapse,
            2,
            1,
            true,
            false,
            true
        ));
    }

    #[test]
    fn test_pass2d_reconciles_collapsed_tier_overrides_after_pass3_and_preserves_anchor() {
        use core::f64::consts::TAU;

        use crate::runner::TrainRunner;
        use crate::solver::model::{StereoTrainingPairs, TierReadoutPrefixF64};
        use crate::solver::pass2_opt::{
            ControlLeverageAnchor, Pass2OptConfig, run_pass2d_joint_ste_qat_with_repeatability,
        };

        let runner = TrainRunner::cpu();
        let sr = 48_000.0_f64;
        let n = 512_usize;
        let warmup = 32_usize;
        let in_l: Vec<f64> = (0..n)
            .map(|t| 0.35 * (TAU * 220.0 * (t as f64) / sr).sin())
            .collect();
        let in_r: Vec<f64> = (0..n)
            .map(|t| 0.30 * (TAU * 220.0 * (t as f64) / sr + 0.2).sin())
            .collect();
        let tgt_l: Vec<f64> = in_l.iter().map(|&v| 0.72 * v + 0.1 * v * v * v).collect();
        let tgt_r: Vec<f64> = in_r.iter().map(|&v| 0.68 * v + 0.1 * v * v * v).collect();
        let pairs = StereoTrainingPairs {
            in_l: &in_l,
            in_r: &in_r,
            target_l: &tgt_l,
            target_r: &tgt_r,
        };

        let mut model = SonaModelF64::new(sr);
        model.core_quads[2].in_mid_weight = [1.0; 4];
        model.core_quads[2].adaa_drive[2] = 1.25;
        model.core_quads[2].out_gain[2] = 0.40;
        // Lane 10 = CoreQuad[2], lane 2: healthy top-level readout leverage.
        model.w_ro[10][6] = 0.40;
        model.w_ro[10][7] = -0.22;

        // Simulate stale/collapsed tier_overrides[0..=3].w_ro[10][6..12] left over from Pass 3.
        for ti in 0..4 {
            let mut ov = Box::new(TierReadoutPrefixF64 {
                pre_conv_u_gain: model.pre_conv_u_gain,
                pre_conv_hp_gain: model.pre_conv_hp_gain,
                direct_s2_u_gain: model.direct_s2_u_gain,
                direct_s2_hp_gain: model.direct_s2_hp_gain,
                w_ro: model.w_ro,
                fir_l: model.fir_l,
                fir_r: model.fir_r,
                kautz_b_gamma: core::array::from_fn(|k| model.kautz[k].b_gamma),
                kautz_c_re_l: core::array::from_fn(|k| model.kautz[k].c_re_l),
                kautz_c_im_l: core::array::from_fn(|k| model.kautz[k].c_im_l),
                kautz_c_re_r: core::array::from_fn(|k| model.kautz[k].c_re_r),
                kautz_c_im_r: core::array::from_fn(|k| model.kautz[k].c_im_r),
            });
            for c in 6..12 {
                ov.w_ro[10][c] = 0.01;
            }
            model.tier_overrides[ti] = Some(ov);
        }

        let mut active_lane_mask = [false; 16];
        active_lane_mask[10] = true;
        let mut lane_floor_carrier_sq = [0.0_f64; 16];
        lane_floor_carrier_sq[10] = 0.25;
        let mut lane_floor_readout_sq = [0.0_f64; 16];
        lane_floor_readout_sq[10] = 0.19;
        let anchor = ControlLeverageAnchor {
            active_lane_mask,
            lane_floor_carrier_sq,
            lane_floor_readout_sq,
            anchor_weight: 0.05,
        };

        let cfg = Pass2OptConfig {
            sample_rate_hz: sr,
            warmup_frames: warmup,
            active_quads: 10,
            qat_polish_steps: 2,
            use_progressive_matryoshka: true,
            use_pcgrad: true,
            fast_threshold_stop: true,
            control_leverage_anchor: Some(anchor),
            ..Pass2OptConfig::default()
        };
        let rep = run_pass2d_joint_ste_qat_with_repeatability(
            &runner, &mut model, &pairs, None, None, cfg, None,
        )
        .unwrap();
        assert!(rep.best_loss.is_finite());
        assert!(
            preserves_control_leverage_floors(Some(&anchor), &model),
            "Pass 2D must preserve both top-level and tier_override leverage on anchored lane 10"
        );
    }
}
