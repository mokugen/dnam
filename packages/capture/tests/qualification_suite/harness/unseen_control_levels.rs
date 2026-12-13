#![forbid(unsafe_code)]
//! Out-of-sample unseen holdout parametric levels (`L4` & `L6`):
//! - **`L4` (`1` Knob Moved, `\|u - u_0\|_0 = 1`, Out-of-Sample Single-Knob):** Evaluates unseen
//!   holdout audio across single-knob captured corners/switches, single-knob unseen interior
//!   off-knot points, and a 1-D single-knob continuous `MODE_A_SWEEP`, plus `0-ULP` `GRA(0) === 0`
//!   reset invariance and active control response on both `Ultra` and `REQ-5.6` `Lite`-stripped `.dnam`.
//! - **`L6` (`>= 2` Knobs Moved, `\|u - u_0\|_0 >= 2`, Out-of-Sample Multi-Knob):** Evaluates
//!   unseen holdout audio across simultaneous multi-knob corners, interior points, audited
//!   switch+range combinations strictly inside `[CLAMP-CORNER]` `conditional_bounds`, and
//!   simultaneous multi-knob Lissajous `MODE_A_SWEEP` trajectories.

use dnam_capture::metrics::repeatability::TargetRepeatabilityProfile;
use dnam_capture::solver::canonical_eval_warmup;
use dnam_capture::{DistillationTarget, StemStimulus, TopologyProbeMode};
use dnam_engine::schema::DnamError;
use dnam_engine::{DnamEngine, Tier};
use dnam_fixtures::BlackBoxModel;
use dnam_vm::math::DefaultMathBackend;

use super::super::adapter::{
    FixtureDistillationAdapter, measure_empirical_repeatability_at_setting,
};
use super::super::excitations::{OutOfSampleControlCase, build_unseen_holdout_excitation_48k};
use super::eval::{
    CONTROL_RESPONSE_JND_SCORE_MARGIN, EvalMatrixConfig, ParametricCaseReport,
    SingleContainerRenderSpec, TierRenderSpec, eval_single_tier_uatt,
    evaluate_tier_outputs_uatt_with_bridge, log_level_summary, render_dnam_tiers,
    render_dnam_tiers_from_spec, render_single_dnam_container, target_diverges_from_star_jnd,
};
use super::{StarAlignmentParams, align_live_response};

/// Verifies `0-ULP` `StarCenter` invariance (`GRA(0) === 0`) across untouched equilibrium,
/// explicit `star_ctrls`, and `unseen_ctrls -> reset -> star_ctrls` on both `Ultra` and the
/// `REQ-5.6` `Lite`-stripped `.dnam` container.
fn check_star_center_zero_ulp_invariance(
    ultra_dnam: &[u8],
    lite_stripped_dnam: &[u8],
    star_ctrls: &[f32],
    unseen_ctrls: &[f32],
    dry_l: &[f32],
    dry_r: Option<&[f32]>,
    n_out: usize,
) -> Result<bool, DnamError> {
    let mono_only = n_out < 2;
    let probe_len = dry_l.len().min(256);
    for (tier, dnam_bytes) in [(Tier::Ultra, ultra_dnam), (Tier::Lite, lite_stripped_dnam)] {
        let mut eng_default =
            DnamEngine::<DefaultMathBackend>::from_bytes_owned(dnam_bytes, tier, 48_000)?;
        eng_default.reset_to_dc_equilibrium();

        let mut eng_star =
            DnamEngine::<DefaultMathBackend>::from_bytes_owned(dnam_bytes, tier, 48_000)?;
        eng_star.reset_to_dc_equilibrium();
        for (p, &v) in star_ctrls.iter().enumerate() {
            eng_star.set_control_immediate(p, v);
        }

        let mut eng_perturbed =
            DnamEngine::<DefaultMathBackend>::from_bytes_owned(dnam_bytes, tier, 48_000)?;
        for (p, &v) in unseen_ctrls.iter().enumerate() {
            eng_perturbed.set_control_immediate(p, v);
        }
        let _ = eng_perturbed.step_frame_sona(0.15, -0.15, mono_only);
        eng_perturbed.reset_to_dc_equilibrium();
        for (p, &v) in star_ctrls.iter().enumerate() {
            eng_perturbed.set_control_immediate(p, v);
        }

        for t in 0..probe_len {
            let dl = dry_l[t];
            let dr = dry_r.map_or(dl, |r| r[t]);
            let y_def = eng_default.step_frame_sona(dl, dr, mono_only);
            let y_star = eng_star.step_frame_sona(dl, dr, mono_only);
            let y_pert = eng_perturbed.step_frame_sona(dl, dr, mono_only);
            if y_def[0].to_bits() != y_star[0].to_bits()
                || y_pert[0].to_bits() != y_star[0].to_bits()
                || (!mono_only
                    && (y_def[1].to_bits() != y_star[1].to_bits()
                        || y_pert[1].to_bits() != y_star[1].to_bits()))
            {
                return Ok(false);
            }
        }
    }
    Ok(true)
}

pub(super) struct OutOfSampleLevelInput<'a> {
    pub level_prefix: &'a str,
    pub seed_tag: u64,
    pub check_zero_ulp_reset: bool,
    pub fixture_id: &'a str,
    pub proj_bytes: &'a [u8],
    pub ultra_dnam: &'a [u8],
    pub lite_stripped_dnam: &'a [u8],
    pub min_certified_tier: Tier,
    pub topo: TopologyProbeMode,
    pub n_in: usize,
    pub n_out: usize,
    pub holdout_frames_48k: usize,
    pub star_align: StarAlignmentParams,
    pub star_ctrls: &'a [f32],
    pub star_profiles: &'a [TargetRepeatabilityProfile; 2],
    pub cases: &'a [OutOfSampleControlCase],
}

pub(super) fn evaluate_out_of_sample_control_cases<M: BlackBoxModel>(
    adapter: &mut FixtureDistillationAdapter<M>,
    inp: OutOfSampleLevelInput<'_>,
) -> Option<Vec<ParametricCaseReport>> {
    if inp.cases.is_empty() {
        return None;
    }
    let is_stereo = inp.n_out >= 2;
    let (dry_l, dry_r) =
        build_unseen_holdout_excitation_48k(inp.seed_tag, inp.topo, inp.holdout_frames_48k);
    let mut dry_f64 = vec![dry_l.iter().copied().map(f64::from).collect::<Vec<f64>>()];
    if is_stereo {
        let dr = if inp.n_in >= 2 {
            dry_r.as_deref().unwrap_or(&dry_l)
        } else {
            &dry_l
        };
        dry_f64.push(dr.iter().copied().map(f64::from).collect());
    }
    let warmup = canonical_eval_warmup(dry_l.len());

    let zero_ulp_ok = if inp.check_zero_ulp_reset {
        check_star_center_zero_ulp_invariance(
            inp.ultra_dnam,
            inp.lite_stripped_dnam,
            inp.star_ctrls,
            &inp.cases[0].control_values,
            &dry_l,
            dry_r.as_deref(),
            inp.n_out,
        )
        .expect("0-ULP StarCenter invariance check")
    } else {
        true
    };

    let live_star = adapter
        .render_stem(&StemStimulus {
            stem_id: format!("qualify_{}_star_ref", inp.level_prefix),
            sample_rate_hz: 48_000,
            in_1: dry_l.clone(),
            in_2: dry_r.clone(),
            in_3: None,
            in_4: None,
            control_values: inp.star_ctrls.to_vec(),
            control_trajectories: None,
            freeze_transition_window: None,
        })
        .expect("star reference render");
    let star_targets = align_live_response(
        &live_star.out_1,
        live_star.out_2.as_deref(),
        inp.n_out,
        inp.star_align,
    );

    let frozen_render = render_dnam_tiers(
        inp.proj_bytes,
        inp.n_out,
        &dry_l,
        dry_r.as_deref(),
        inp.star_ctrls,
        warmup,
        false,
    )
    .expect("frozen StarCenter 4-tier render");
    let frozen_lite_chs = render_single_dnam_container(SingleContainerRenderSpec {
        dnam_bytes: inp.lite_stripped_dnam,
        tier: Tier::Lite,
        offline_bounce_override: None,
        n_out: inp.n_out,
        dry_l: &dry_l,
        dry_r: dry_r.as_deref(),
        ctrls: inp.star_ctrls,
        control_trajectories: None,
        warmup,
        check_zero_dc_passive: false,
    })
    .expect("frozen Lite-stripped render")
    .channels;
    let frozen_ultra_chs: Vec<Vec<f64>> = (0..inp.n_out.clamp(1, 2))
        .map(|c| frozen_render.models_by_channel[c][3].clone())
        .collect();

    let star_self_lite_score = eval_single_tier_uatt(
        Tier::Lite,
        true,
        &dry_f64,
        &star_targets,
        &frozen_lite_chs,
        inp.star_profiles,
        warmup,
    )
    .composite_score(is_stereo, true);
    let star_self_ultra_score = eval_single_tier_uatt(
        Tier::Ultra,
        true,
        &dry_f64,
        &star_targets,
        &frozen_ultra_chs,
        inp.star_profiles,
        warmup,
    )
    .composite_score(is_stereo, true);

    let mut reports = Vec::with_capacity(inp.cases.len());
    for (idx, case) in inp.cases.iter().enumerate() {
        let live_case = adapter
            .render_stem(&StemStimulus {
                stem_id: format!("qualify_{}_{}", inp.level_prefix, case.label),
                sample_rate_hz: 48_000,
                in_1: dry_l.clone(),
                in_2: dry_r.clone(),
                in_3: None,
                in_4: None,
                control_values: case.control_values.clone(),
                control_trajectories: case.control_trajectories.clone(),
                freeze_transition_window: None,
            })
            .expect("out-of-sample target render");
        let case_targets = align_live_response(
            &live_case.out_1,
            live_case.out_2.as_deref(),
            inp.n_out,
            inp.star_align,
        );
        let prof_for_case = if case.flips_switch {
            measure_empirical_repeatability_at_setting(
                adapter,
                inp.topo,
                &case.control_values,
                (
                    inp.star_align.lag_samples,
                    inp.star_align.clock_drift_ppm,
                    inp.star_align.invert_l,
                    inp.star_align.invert_r,
                ),
            )
        } else {
            *inp.star_profiles
        };

        let case_render = render_dnam_tiers_from_spec(TierRenderSpec {
            proj_bytes: inp.proj_bytes,
            n_out: inp.n_out,
            dry_l: &dry_l,
            dry_r: dry_r.as_deref(),
            ctrls: &case.control_values,
            control_trajectories: case.control_trajectories.as_deref(),
            warmup,
            check_zero_dc_passive: false,
        })
        .expect("out-of-sample 4-tier render");
        let lite_stripped_chs = render_single_dnam_container(SingleContainerRenderSpec {
            dnam_bytes: inp.lite_stripped_dnam,
            tier: Tier::Lite,
            offline_bounce_override: None,
            n_out: inp.n_out,
            dry_l: &dry_l,
            dry_r: dry_r.as_deref(),
            ctrls: &case.control_values,
            control_trajectories: case.control_trajectories.as_deref(),
            warmup,
            check_zero_dc_passive: false,
        })
        .expect("out-of-sample REQ-5.6 Lite-stripped render")
        .channels;

        let check_z = inp.check_zero_ulp_reset && idx == 0;
        let mut eval = evaluate_tier_outputs_uatt_with_bridge(
            EvalMatrixConfig {
                level_name: &format!("{}:{}", inp.level_prefix, case.label),
                min_certified_tier: inp.min_certified_tier,
                is_holdout_eval: true,
                require_reference_ceilings: true,
                require_monotone: true,
                require_lufs_parity: false,
                sample_rate_hz: 48_000.0,
                warmup,
                zero_dc_ok: !check_z || zero_ulp_ok,
            },
            &case_targets,
            Some(&dry_f64),
            &case_render.models_by_channel,
            Some(&case_render.full_master4x_by_channel),
            &prof_for_case,
            &case_render.lufs_by_channel,
        );
        if check_z && !zero_ulp_ok {
            eval.failure_reasons.push(format!(
                "{}: StarCenter 0-ULP reset invariance (GRA(0) === 0) failed across Ultra/Lite",
                inp.level_prefix
            ));
            eval.passes = false;
        }

        // REQ-5.6: Lite-stripped .dnam container must match exported Tier::Lite 0-ULP at unseen u.
        for c in 0..inp.n_out.clamp(1, 2) {
            let mismatch = lite_stripped_chs[c]
                .iter()
                .zip(&case_render.models_by_channel[c][0])
                .any(|(a, b)| a.to_bits() != b.to_bits());
            if mismatch {
                eval.failure_reasons.push(format!(
                    "{}:{} ch{c} REQ-5.6 Lite-stripped .dnam diverged from exported Tier::Lite",
                    inp.level_prefix, case.label
                ));
                eval.passes = false;
            }
        }

        let target_div = eval_single_tier_uatt(
            Tier::Ultra,
            true,
            &dry_f64,
            &case_targets,
            &star_targets,
            &prof_for_case,
            warmup,
        );
        let target_diverged = target_diverges_from_star_jnd(&target_div);
        let frozen_ultra = eval_single_tier_uatt(
            Tier::Ultra,
            true,
            &dry_f64,
            &case_targets,
            &frozen_ultra_chs,
            &prof_for_case,
            warmup,
        );
        let frozen_lite = eval_single_tier_uatt(
            Tier::Lite,
            true,
            &dry_f64,
            &case_targets,
            &frozen_lite_chs,
            &prof_for_case,
            warmup,
        );
        let active_lite = eval_single_tier_uatt(
            Tier::Lite,
            true,
            &dry_f64,
            &case_targets,
            &lite_stripped_chs,
            &prof_for_case,
            warmup,
        );

        let frozen_ultra_score = frozen_ultra.composite_score(is_stereo, true);
        let active_ultra_score = eval.tiers_by_channel[0][3].composite_score;
        let frozen_lite_score = frozen_lite.composite_score(is_stereo, true);
        let active_lite_score = active_lite.composite_score(is_stereo, true);

        let mut active_control_response_ok = true;
        if target_diverged
            && frozen_ultra_score > star_self_ultra_score + CONTROL_RESPONSE_JND_SCORE_MARGIN
            && (!active_ultra_score.is_finite() || active_ultra_score >= frozen_ultra_score)
        {
            active_control_response_ok = false;
            eval.failure_reasons.push(format!(
                "{}:{} Ultra ControlBus failed active response: UattScore(active)={active_ultra_score:.4} >= UattScore(frozen_StarCenter)={frozen_ultra_score:.4}",
                inp.level_prefix, case.label
            ));
            eval.passes = false;
        }
        if target_diverged
            && frozen_lite_score > star_self_lite_score + CONTROL_RESPONSE_JND_SCORE_MARGIN
            && (!active_lite_score.is_finite() || active_lite_score >= frozen_lite_score)
        {
            active_control_response_ok = false;
            eval.failure_reasons.push(format!(
                "{}:{} REQ-5.6 Lite-stripped ControlBus failed active response: UattScore(active)={active_lite_score:.4} >= UattScore(frozen_StarCenter)={frozen_lite_score:.4}",
                inp.level_prefix, case.label
            ));
            eval.passes = false;
        }

        log_level_summary(
            inp.fixture_id,
            &eval,
            &format!(
                " arity={} div={target_diverged} lite({active_lite_score:.3}<{frozen_lite_score:.3}) ultra({active_ultra_score:.3}<{frozen_ultra_score:.3})",
                case.active_control_arity
            ),
        );
        reports.push(ParametricCaseReport {
            label: case.label.clone(),
            active_control_arity: case.active_control_arity,
            is_continuous_sweep: case.is_continuous_sweep,
            target_diverged_from_star: target_diverged,
            frozen_lite_score,
            active_lite_stripped_score: active_lite_score,
            frozen_ultra_score,
            active_ultra_score,
            frozen_ultra_phase_lock_db: frozen_ultra.domains.phase_lock_db,
            active_control_response_ok,
            eval,
        });
    }

    Some(reports)
}
