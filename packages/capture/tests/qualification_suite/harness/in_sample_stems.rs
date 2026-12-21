#![forbid(unsafe_code)]
//! In-sample stored non-`ReferencePivot` `STMC` capsule evaluation for the symmetric 6-level ladder:
//! - **`L3` (`1` Knob Moved, `\|u - u_0\|_0 = 1`, In-Sample Single-Knob):** Evaluates stored
//!   single-knob / single-switch enabled stems (`sweep_ctrl_*`, `stop_ctrl_*`, `switch_*`) against
//!   stored `INPC[..n_s]` (`0` extra captures), isolating 1-D Lobatto marginal `phi_p(u_p)` fit.
//! - **`L5` (`>= 2` Knobs Moved, `\|u - u_0\|_0 >= 2`, In-Sample Multi-Knob):** Evaluates stored
//!   multi-knob Hadamard diagonal stems (`hadamard_diag_*`) against stored `INPC[..n_s]`, isolating
//!   rank-`D=16` `GRA` interaction training fit (`None` when `P <= 1` or `0` multi-knob stems).

use dnam_capture::CORESET_FP32_CANONICAL_25S_FRAMES;
use dnam_capture::metrics::repeatability::TargetRepeatabilityProfile;
use dnam_capture::proj::STMC_FLAG_MODE_A_SWEEP;
use dnam_capture::proj::bundle::DnamProjView;
use dnam_capture::proj::capsules::{decode_proj_stmc_f32, verify_proj_stmc_capsule};
use dnam_capture::proj::directory::{ProjChunkKind, StmcTrajectoryWindow};
use dnam_capture::solver::{canonical_eval_warmup, resolve_eval_active_len};
use dnam_engine::Tier;

use super::super::excitations::parse_manifest_stem_controls;
use super::eval::{
    CONTROL_RESPONSE_JND_SCORE_MARGIN, EvalMatrixConfig, ParametricCaseReport,
    SingleContainerRenderSpec, TierRenderSpec, eval_single_tier_uatt,
    evaluate_tier_outputs_uatt_with_bridge, log_level_summary, render_dnam_tiers_from_spec,
    render_single_dnam_container, target_diverges_from_star_jnd,
};

struct StoredModeASchedule {
    per_ctrl_knots: Vec<Vec<f32>>,
    per_ctrl_is_switch: Vec<bool>,
}

fn decode_stmc_mode_a_schedule(
    windows: &[StmcTrajectoryWindow],
    base_ctrls: &[f32],
) -> StoredModeASchedule {
    let p_count = base_ctrls.len();
    let mut per_ctrl_knots: Vec<Vec<f32>> = vec![Vec::new(); p_count];
    let mut per_ctrl_is_switch = vec![false; p_count];
    for w in windows {
        let p = usize::from(w.control_id);
        if p >= p_count || !w.window_weight.is_finite() || w.window_weight <= 0.0 {
            continue;
        }
        if w.ctrl_kind == 1 {
            per_ctrl_is_switch[p] = true;
            per_ctrl_knots[p].push(f32::from(w.active_opt));
        } else if w.ctrl_kind == 0 && w.u_phys.is_finite() {
            per_ctrl_knots[p].push(w.u_phys);
        }
    }
    for (p, knots) in per_ctrl_knots.iter_mut().enumerate() {
        if knots.is_empty() {
            let v = base_ctrls[p];
            knots.push(if v.is_finite() { v } else { 0.0 });
        }
    }
    StoredModeASchedule {
        per_ctrl_knots,
        per_ctrl_is_switch,
    }
}

fn eval_stmc_schedule_frame(
    sched: &StoredModeASchedule,
    frame_idx: usize,
    full_wet_len: usize,
) -> Vec<f32> {
    let last = full_wet_len.saturating_sub(1);
    let t = frame_idx.min(last);
    sched
        .per_ctrl_knots
        .iter()
        .enumerate()
        .map(|(p, knots)| {
            let m = knots.len();
            if m == 0 {
                0.0
            } else if m == 1 || last == 0 {
                knots[0]
            } else {
                let knot_t = |j: usize| -> usize { (j * last) / (m - 1) };
                let mut j = 0_usize;
                while j + 1 < m - 1 && t >= knot_t(j + 1) {
                    j += 1;
                }
                let t_j = knot_t(j);
                let t_next = knot_t(j + 1);
                if sched.per_ctrl_is_switch[p] {
                    let midpoint = (t_j + t_next) / 2;
                    if t < midpoint { knots[j] } else { knots[j + 1] }
                } else if t_next <= t_j {
                    knots[j + 1]
                } else {
                    let alpha = ((t - t_j) as f64 / (t_next - t_j) as f64).clamp(0.0, 1.0);
                    (f64::from(knots[j]) + alpha * (f64::from(knots[j + 1]) - f64::from(knots[j])))
                        as f32
                }
            }
        })
        .collect()
}

fn stem_departing_control_arity(
    base_ctrls: &[f32],
    windows: &[StmcTrajectoryWindow],
    is_sweep: bool,
    star_ctrls: &[f32],
) -> usize {
    let p_count = star_ctrls.len();
    if is_sweep {
        // For hub-free 9-knot symmetric V-fold sweeps anchored at interior companion poses,
        // classify arity by the number of distinct control axes that actually vary within the
        // sweep trajectory (`1` -> L3 single-axis V-fold sweep; `>= 2` -> L5 multi-axis sweep).
        let mut min_v = vec![f32::INFINITY; p_count];
        let mut max_v = vec![f32::NEG_INFINITY; p_count];
        for w in windows {
            let p = usize::from(w.control_id);
            if p >= p_count || !w.window_weight.is_finite() || w.window_weight <= 0.0 {
                continue;
            }
            let val = if w.ctrl_kind == 1 {
                f32::from(w.active_opt)
            } else {
                w.u_phys
            };
            if val.is_finite() {
                min_v[p] = min_v[p].min(val);
                max_v[p] = max_v[p].max(val);
            }
        }
        let varying_axes = (0..p_count)
            .filter(|&p| min_v[p].is_finite() && (max_v[p] - min_v[p]).abs() > 1.0e-4)
            .count();
        if varying_axes > 0 {
            return varying_axes;
        }
    }
    let mut moved = vec![false; p_count];
    for p in 0..p_count.min(base_ctrls.len()) {
        if (base_ctrls[p] - star_ctrls[p]).abs() > 1.0e-4 {
            moved[p] = true;
        }
    }
    moved.into_iter().filter(|&b| b).count()
}

pub(super) struct InSampleStemsContext<'a> {
    pub fixture_id: &'a str,
    pub proj_bytes: &'a [u8],
    pub proj_view: &'a DnamProjView<'a>,
    pub lite_stripped_dnam: &'a [u8],
    pub min_certified_tier: Tier,
    pub n_in: usize,
    pub n_out: usize,
    pub star_ctrls: &'a [f32],
    pub star_profiles: &'a [TargetRepeatabilityProfile; 2],
    pub inpc_l: &'a [f32],
    pub inpc_r: Option<&'a [f32]>,
    pub star_stmc_l: &'a [f32],
    pub star_stmc_r: Option<&'a [f32]>,
    pub eval_l3: bool,
    pub eval_l5: bool,
}

/// Evaluates stored non-`ReferencePivot` enabled stems in `.dnam-proj`, partitioning them cleanly into
/// `L3` (`arity == 1` single-knob/switch stems) and `L5` (`arity >= 2` multi-knob diagonal stems).
pub(super) fn evaluate_stored_l3_and_l5_stems(
    ctx: &InSampleStemsContext<'_>,
) -> (
    Option<Vec<ParametricCaseReport>>,
    Option<Vec<ParametricCaseReport>>,
) {
    if ctx.star_ctrls.is_empty() || (!ctx.eval_l3 && !ctx.eval_l5) {
        return (None, None);
    }
    let p_count = ctx.star_ctrls.len();
    let is_stereo = ctx.n_out >= 2;
    let mut l3_reports = Vec::new();
    let mut l5_reports = Vec::new();

    for stem in ctx
        .proj_view
        .manifest
        .stems_registry
        .iter()
        .filter(|s| s.enabled && !s.is_reference_pivot)
    {
        let Some(raw_stmc) = ctx
            .proj_view
            .chunk_slice(ProjChunkKind::Stmc, stem.chunk_id)
        else {
            continue;
        };
        let Ok(stmc_view) = verify_proj_stmc_capsule(raw_stmc) else {
            continue;
        };
        let (stmc_l, stmc_r) = decode_proj_stmc_f32(&stmc_view);
        let full_wet_len = stmc_l.len();
        let n_common = ctx
            .inpc_l
            .len()
            .min(full_wet_len)
            .min(ctx.star_stmc_l.len());
        if n_common < 256 {
            continue;
        }
        let base_ctrls = parse_manifest_stem_controls(
            &ctx.proj_view.manifest,
            &stem.controls_meta,
            ctx.star_ctrls,
        );
        let is_sweep = (stmc_view.flags & STMC_FLAG_MODE_A_SWEEP) != 0;
        let arity =
            stem_departing_control_arity(&base_ctrls, &stmc_view.windows, is_sweep, ctx.star_ctrls);
        if arity == 0
            || (arity == 1 && !ctx.eval_l3)
            || (arity >= 2 && (!ctx.eval_l5 || p_count < 2))
        {
            continue;
        }
        let level_prefix = if arity == 1 { "L3" } else { "L5" };

        let dry_lr: Vec<[f32; 2]> = (0..n_common)
            .map(|i| [ctx.inpc_l[i], ctx.inpc_r.map_or(ctx.inpc_l[i], |r| r[i])])
            .collect();
        let wet_lr: Vec<[f32; 2]> = (0..n_common)
            .map(|i| [stmc_l[i], stmc_r.as_deref().map_or(stmc_l[i], |r| r[i])])
            .collect();
        let n_eval = if is_sweep {
            n_common
        } else {
            resolve_eval_active_len(&ctx.proj_view.manifest, &dry_lr, Some(&wet_lr), n_common)
        };
        if n_eval < 256 {
            continue;
        }
        let warmup = canonical_eval_warmup(n_eval);
        let is_sparse_holdout = n_eval < CORESET_FP32_CANONICAL_25S_FRAMES;

        let traj_opt: Option<Vec<Vec<f32>>> = is_sweep.then(|| {
            let sched = decode_stmc_mode_a_schedule(&stmc_view.windows, &base_ctrls);
            let mut trajs = vec![Vec::with_capacity(n_eval); p_count];
            for frame in 0..n_eval {
                let u_frame = eval_stmc_schedule_frame(&sched, frame, full_wet_len);
                for (p, &val) in u_frame.iter().enumerate() {
                    trajs[p].push(val);
                }
            }
            trajs
        });
        let init_ctrls: Vec<f32> = traj_opt.as_ref().map_or_else(
            || base_ctrls.clone(),
            |trajs| trajs.iter().map(|t| t[0]).collect(),
        );
        let dry_r_slice = (ctx.n_in >= 2)
            .then(|| ctx.inpc_r.map(|r| &r[..n_eval]))
            .flatten();

        let mut stem_targets = vec![
            stmc_l[..n_eval]
                .iter()
                .copied()
                .map(f64::from)
                .collect::<Vec<f64>>(),
        ];
        let mut star_targets = vec![
            ctx.star_stmc_l[..n_eval]
                .iter()
                .copied()
                .map(f64::from)
                .collect::<Vec<f64>>(),
        ];
        let mut dry_f64 = vec![
            ctx.inpc_l[..n_eval]
                .iter()
                .copied()
                .map(f64::from)
                .collect::<Vec<f64>>(),
        ];
        if is_stereo {
            let sr = stmc_r.as_deref().unwrap_or(&stmc_l);
            stem_targets.push(sr[..n_eval].iter().copied().map(f64::from).collect());
            let star_r = ctx.star_stmc_r.unwrap_or(ctx.star_stmc_l);
            star_targets.push(star_r[..n_eval].iter().copied().map(f64::from).collect());
            let dr = dry_r_slice.unwrap_or(&ctx.inpc_l[..n_eval]);
            dry_f64.push(dr.iter().copied().map(f64::from).collect());
        }

        let active_render = render_dnam_tiers_from_spec(TierRenderSpec {
            proj_bytes: ctx.proj_bytes,
            n_out: ctx.n_out,
            dry_l: &ctx.inpc_l[..n_eval],
            dry_r: dry_r_slice,
            ctrls: &init_ctrls,
            control_trajectories: traj_opt.as_deref(),
            warmup,
            check_zero_dc_passive: false,
        })
        .expect("in-sample stored stem 4-tier render");
        let lite_stripped_chs = render_single_dnam_container(SingleContainerRenderSpec {
            dnam_bytes: ctx.lite_stripped_dnam,
            tier: Tier::Lite,
            offline_bounce_override: None,
            n_out: ctx.n_out,
            dry_l: &ctx.inpc_l[..n_eval],
            dry_r: dry_r_slice,
            ctrls: &init_ctrls,
            control_trajectories: traj_opt.as_deref(),
            warmup,
            check_zero_dc_passive: false,
        })
        .expect("in-sample Lite-stripped render")
        .channels;

        let frozen_render = render_dnam_tiers_from_spec(TierRenderSpec {
            proj_bytes: ctx.proj_bytes,
            n_out: ctx.n_out,
            dry_l: &ctx.inpc_l[..n_eval],
            dry_r: dry_r_slice,
            ctrls: ctx.star_ctrls,
            control_trajectories: None,
            warmup,
            check_zero_dc_passive: false,
        })
        .expect("in-sample frozen ReferencePivot render");
        let frozen_lite_chs: Vec<Vec<f64>> = (0..ctx.n_out.clamp(1, 2))
            .map(|c| frozen_render.models_by_channel[c][0].clone())
            .collect();
        let frozen_ultra_chs: Vec<Vec<f64>> = (0..ctx.n_out.clamp(1, 2))
            .map(|c| frozen_render.models_by_channel[c][3].clone())
            .collect();

        let mut eval = evaluate_tier_outputs_uatt_with_bridge(
            EvalMatrixConfig {
                level_name: &format!("{level_prefix}:{}", stem.stem_id),
                min_certified_tier: ctx.min_certified_tier,
                is_holdout_eval: is_sparse_holdout,
                require_reference_ceilings: true,
                require_monotone: true,
                require_lufs_parity: false,
                sample_rate_hz: 48_000.0,
                warmup,
                zero_dc_ok: true,
            },
            &stem_targets,
            Some(&dry_f64),
            &active_render.models_by_channel,
            Some(&active_render.full_master4x_by_channel),
            ctx.star_profiles,
            &active_render.lufs_by_channel,
        );

        let target_div = eval_single_tier_uatt(
            Tier::Ultra,
            is_sparse_holdout,
            &dry_f64,
            &stem_targets,
            &star_targets,
            ctx.star_profiles,
            warmup,
        );
        let target_diverged = target_diverges_from_star_jnd(&target_div);
        let star_self_ultra = eval_single_tier_uatt(
            Tier::Ultra,
            is_sparse_holdout,
            &dry_f64,
            &star_targets,
            &frozen_ultra_chs,
            ctx.star_profiles,
            warmup,
        )
        .composite_score(is_stereo, is_sparse_holdout);
        let star_self_lite = eval_single_tier_uatt(
            Tier::Lite,
            is_sparse_holdout,
            &dry_f64,
            &star_targets,
            &frozen_lite_chs,
            ctx.star_profiles,
            warmup,
        )
        .composite_score(is_stereo, is_sparse_holdout);

        let frozen_ultra = eval_single_tier_uatt(
            Tier::Ultra,
            is_sparse_holdout,
            &dry_f64,
            &stem_targets,
            &frozen_ultra_chs,
            ctx.star_profiles,
            warmup,
        );
        let frozen_lite = eval_single_tier_uatt(
            Tier::Lite,
            is_sparse_holdout,
            &dry_f64,
            &stem_targets,
            &frozen_lite_chs,
            ctx.star_profiles,
            warmup,
        );
        let active_lite = eval_single_tier_uatt(
            Tier::Lite,
            is_sparse_holdout,
            &dry_f64,
            &stem_targets,
            &lite_stripped_chs,
            ctx.star_profiles,
            warmup,
        );

        let frozen_ultra_score = frozen_ultra.composite_score(is_stereo, is_sparse_holdout);
        let active_ultra_score = eval.tiers_by_channel[0][3].composite_score;
        let frozen_lite_score = frozen_lite.composite_score(is_stereo, is_sparse_holdout);
        let active_lite_score = active_lite.composite_score(is_stereo, is_sparse_holdout);

        let mut active_control_response_ok = true;
        if target_diverged
            && frozen_ultra_score > star_self_ultra + CONTROL_RESPONSE_JND_SCORE_MARGIN
            && (!active_ultra_score.is_finite() || active_ultra_score >= frozen_ultra_score)
        {
            active_control_response_ok = false;
            eval.failure_reasons.push(format!(
                "{level_prefix}:{} Ultra ControlBus failed active response: UattScore(active)={active_ultra_score:.4} >= UattScore(frozen_ReferencePivot)={frozen_ultra_score:.4}",
                stem.stem_id
            ));
            eval.passes = false;
        }
        if target_diverged
            && frozen_lite_score > star_self_lite + CONTROL_RESPONSE_JND_SCORE_MARGIN
            && (!active_lite_score.is_finite() || active_lite_score >= frozen_lite_score)
        {
            active_control_response_ok = false;
            eval.failure_reasons.push(format!(
                "{level_prefix}:{} REQ-5.6 Lite-stripped ControlBus failed active response: UattScore(active)={active_lite_score:.4} >= UattScore(frozen_ReferencePivot)={frozen_lite_score:.4}",
                stem.stem_id
            ));
            eval.passes = false;
        }

        log_level_summary(
            ctx.fixture_id,
            &eval,
            &format!(
                " arity={arity} div={target_diverged} lite({active_lite_score:.3}<{frozen_lite_score:.3}) ultra({active_ultra_score:.3}<{frozen_ultra_score:.3})"
            ),
        );
        let row = ParametricCaseReport {
            label: stem.stem_id.clone(),
            active_control_arity: arity,
            is_continuous_sweep: is_sweep,
            target_diverged_from_star: target_diverged,
            frozen_lite_score,
            active_lite_stripped_score: active_lite_score,
            frozen_ultra_score,
            active_ultra_score,
            frozen_ultra_phase_lock_db: frozen_ultra.domains.phase_lock_db,
            active_control_response_ok,
            eval,
        };
        if arity == 1 {
            l3_reports.push(row);
        } else {
            l5_reports.push(row);
        }
    }

    let l3_opt = (!l3_reports.is_empty()).then_some(l3_reports);
    let l5_opt = (!l5_reports.is_empty()).then_some(l5_reports);
    (l3_opt, l5_opt)
}
