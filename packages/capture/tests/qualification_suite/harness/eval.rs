#![forbid(unsafe_code)]
//! 4-Tier (`Lite`, `Full`, `Pro`, `Ultra`) VM render & 8-Domain `UATT` certification evaluator
//! for SONA v5.0 unified 1-capture 6-level (`L1`–`L6`) qualification
//! (`psychoacoustic_quality_and_tiers.md` §4).

use dnam_capture::metrics::certification::universal::{
    UniversalAllTiersUattSpec, UniversalUattEvalSpec, certify_uatt_all_tiers_universal,
    certify_uatt_universal,
};
use dnam_capture::metrics::repeatability::TargetRepeatabilityProfile;
use dnam_capture::metrics::{MAX_TIER_LOUDNESS_STEP_LU, UattSummary, check_uatt_adjacent_monotone};
use dnam_capture::proj::bundle::export_runtime_dnam;
use dnam_capture::solver::{
    ComputeBackendPreference, certification_offline_bounce_for_tier, compute_integrated_lufs,
};
use dnam_engine::schema::DnamError;
use dnam_engine::{DnamEngine, Tier};
use dnam_train::perceptual::{UattThresholds, is_phase_coherent, is_uatt_pair_monotone};
use dnam_vm::math::DefaultMathBackend;

use super::structural::ContainerStructuralReport;

pub(crate) const ALL_TIERS: [Tier; 4] = [Tier::Lite, Tier::Full, Tier::Pro, Tier::Ultra];

/// `48 kHz` -> `3 kHz` `ControlBus` tick period (`16` audio frames).
const CONTROL_BUS_TICK_FRAMES_48K: usize = 16;

/// Perceptual JND domain thresholds (`psychoacoustic_quality_and_tiers.md` §4.1,
/// `ref[qual.tiers.stratification]`).
pub(crate) const JND_TONE_LTAS_DB: f64 = 0.05;
pub(crate) const JND_TONE_ZMAX_DB: f64 = 0.10;
pub(crate) const JND_PHASE_LOCK_DB: f64 = 0.25;
pub(crate) const JND_DYN_ENV_DB: f64 = 0.05;
pub(crate) const JND_CREST_ERR_DB: f64 = 0.05;
pub(crate) const JND_HARM_FINE_DB: f64 = 0.03;
pub(crate) const JND_SKEW_AMP_ERR: f64 = 0.03;
pub(crate) const JND_SKEW_SLOPE_ERR: f64 = 0.03;
pub(crate) const JND_SPIN_2D_DB: f64 = 0.03;
pub(crate) const JND_ARTIFACTS_DB: f64 = 0.25;

/// Perceptual JND composite `UattScore` excursion threshold above the `ReferencePivot` baseline floor
/// beyond which active `ControlBus` `GRA(u)` must outperform `frozen_ReferencePivot`.
pub(crate) const CONTROL_RESPONSE_JND_SCORE_MARGIN: f64 = 0.10;

const _: () = assert!(
    JND_TONE_LTAS_DB == 0.05
        && JND_TONE_ZMAX_DB == 0.10
        && JND_PHASE_LOCK_DB == 0.25
        && JND_DYN_ENV_DB == 0.05
        && JND_CREST_ERR_DB == 0.05
        && JND_HARM_FINE_DB == 0.03
        && JND_SKEW_AMP_ERR == 0.03
        && JND_SKEW_SLOPE_ERR == 0.03
        && JND_SPIN_2D_DB == 0.03
        && JND_ARTIFACTS_DB == 0.25
        && CONTROL_RESPONSE_JND_SCORE_MARGIN > 0.0
);

/// Per-tier, per-channel certification result for a single qualification level.
#[derive(Clone, Debug)]
pub(crate) struct TierChannelReport {
    pub tier: Tier,
    pub channel: usize,
    pub summary: UattSummary,
    pub composite_score: f64,
    pub is_certified_tier: bool,
    pub meets_reference_profile: bool,
    pub lufs: f64,
}

/// Complete 4-tier evaluation report for one qualification level or parametric case.
#[derive(Clone, Debug)]
pub(crate) struct LevelEvaluationReport {
    pub level_name: String,
    pub min_certified_tier: Tier,
    pub tiers_by_channel: Vec<[TierChannelReport; 4]>,
    pub monotone_ok: Vec<bool>,
    pub lufs_step_lu: Vec<f64>,
    pub lufs_ok: Vec<bool>,
    pub zero_dc_ok: bool,
    pub passes: bool,
    pub failure_reasons: Vec<String>,
}

impl LevelEvaluationReport {
    /// Constructs a passing skipped placeholder when `DNAM_DIAG_MAX_LEVEL` stops earlier.
    #[must_use]
    pub(crate) fn skipped(level_name: &str, min_certified_tier: Tier) -> Self {
        Self {
            level_name: level_name.to_string(),
            min_certified_tier,
            tiers_by_channel: Vec::new(),
            monotone_ok: vec![true],
            lufs_step_lu: vec![0.0],
            lufs_ok: vec![true],
            zero_dc_ok: true,
            passes: true,
            failure_reasons: Vec::new(),
        }
    }
}

/// Per-case evaluation report inside parametric generalization levels (`L3`, `L4`, `L5`, `L6`).
#[derive(Clone, Debug)]
pub(crate) struct ParametricCaseReport {
    pub label: String,
    pub active_control_arity: usize,
    pub is_continuous_sweep: bool,
    pub target_diverged_from_star: bool,
    pub frozen_lite_score: f64,
    pub active_lite_stripped_score: f64,
    pub frozen_ultra_score: f64,
    pub active_ultra_score: f64,
    pub frozen_ultra_phase_lock_db: f64,
    pub active_control_response_ok: bool,
    pub eval: LevelEvaluationReport,
}

/// Aggregated unified 1-capture symmetric 6-level (`L1`–`L6`) + structural qualification outcome.
#[derive(Clone, Debug)]
pub(crate) struct FixtureQualificationReport {
    pub fixture_id: String,
    pub num_controls: usize,
    pub min_certified_tier: Tier,
    pub backend: ComputeBackendPreference,
    pub max_evaluated_level: u8,
    pub structural: ContainerStructuralReport,
    /// `L1`: `0` Knobs Moved, In-Sample (`ReferencePivot` stored `INPC`/`STMC`).
    pub level1: LevelEvaluationReport,
    /// `L2`: `0` Knobs Moved, Out-of-Sample (`ReferencePivot` unseen holdout + `-24..-36 dBFS` quiet probe).
    pub level2: LevelEvaluationReport,
    /// `L3`: `1` Knob Moved (`\|u - u_0\|_0 = 1`), In-Sample stored single-knob/switch `STMC` stems.
    pub level3: Option<Vec<ParametricCaseReport>>,
    /// `L4`: `1` Knob Moved (`\|u - u_0\|_0 = 1`), Out-of-Sample single-knob holdout & 1-D `MODE_A_SWEEP`.
    pub level4: Option<Vec<ParametricCaseReport>>,
    /// `L5`: `>= 2` Knobs Moved (`\|u - u_0\|_0 >= 2`), In-Sample stored multi-knob Hadamard `STMC` stems.
    pub level5: Option<Vec<ParametricCaseReport>>,
    /// `L6`: `>= 2` Knobs Moved (`\|u - u_0\|_0 >= 2`), Out-of-Sample simultaneous multi-knob holdout & Lissajous `MODE_A_SWEEP`.
    pub level6: Option<Vec<ParametricCaseReport>>,
    pub overall_pass: bool,
}

/// Parameters controlling [`evaluate_tier_outputs_uatt`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct EvalMatrixConfig<'a> {
    pub level_name: &'a str,
    pub min_certified_tier: Tier,
    pub is_holdout_eval: bool,
    pub require_reference_ceilings: bool,
    pub require_monotone: bool,
    pub require_lufs_parity: bool,
    pub sample_rate_hz: f64,
    pub warmup: usize,
    pub zero_dc_ok: bool,
}

pub(crate) struct SingleContainerRenderSpec<'a> {
    pub dnam_bytes: &'a [u8],
    pub tier: Tier,
    pub offline_bounce_override: Option<bool>,
    pub n_out: usize,
    pub dry_l: &'a [f32],
    pub dry_r: Option<&'a [f32]>,
    pub ctrls: &'a [f32],
    pub control_trajectories: Option<&'a [Vec<f32>]>,
    pub warmup: usize,
    pub check_zero_dc_passive: bool,
}

pub(crate) struct SingleContainerRenderOutput {
    pub channels: Vec<Vec<f64>>,
    pub lufs: Vec<f64>,
    pub zero_dc_ok: bool,
}

/// Input specification for 4-tier (`Lite..Ultra`) rendering from a single `.dnam-proj` container.
pub(crate) struct TierRenderSpec<'a> {
    pub proj_bytes: &'a [u8],
    pub n_out: usize,
    pub dry_l: &'a [f32],
    pub dry_r: Option<&'a [f32]>,
    pub ctrls: &'a [f32],
    pub control_trajectories: Option<&'a [Vec<f32>]>,
    pub warmup: usize,
    pub check_zero_dc_passive: bool,
}

pub(crate) struct TierRenderOutput {
    pub models_by_channel: Vec<[Vec<f64>; 4]>,
    pub full_master4x_by_channel: Vec<Vec<f64>>,
    pub lufs_by_channel: Vec<[f64; 4]>,
    pub zero_dc_ok: bool,
}

fn apply_controls_switches_first(
    eng: &mut DnamEngine<'_, DefaultMathBackend>,
    values: &[f32],
    immediate: bool,
) {
    let n_desc = eng.control_descriptors().len();
    for pass_switches in [true, false] {
        for (p, &v) in values.iter().enumerate() {
            let is_sw = p < n_desc && eng.control_descriptors()[p].ctrl_kind == 1;
            if is_sw == pass_switches {
                if immediate {
                    eng.set_control_immediate(p, v);
                } else {
                    eng.set_control_value(p, v);
                }
            }
        }
    }
}

/// Renders a single runtime `.dnam` container at `spec.tier` for stationary `spec.ctrls` or
/// optional continuous `[P][n]` `spec.control_trajectories`.
pub(crate) fn render_single_dnam_container(
    spec: SingleContainerRenderSpec<'_>,
) -> Result<SingleContainerRenderOutput, DnamError> {
    let ch_out = spec.n_out.clamp(1, 2);
    let mono_only = ch_out < 2;
    let n = spec.dry_l.len();
    let mut zero_dc_ok = true;

    let mut eng =
        DnamEngine::<DefaultMathBackend>::from_bytes_owned(spec.dnam_bytes, spec.tier, 48_000)?;
    let offline = spec
        .offline_bounce_override
        .unwrap_or_else(|| certification_offline_bounce_for_tier(spec.tier));
    eng.set_offline_bounce(offline);
    eng.reset_to_dc_equilibrium();
    apply_controls_switches_first(&mut eng, spec.ctrls, true);
    if spec.check_zero_dc_passive {
        for _ in 0..256 {
            let yz = eng.step_frame_sona(0.0, 0.0, mono_only);
            if !yz[0].is_finite()
                || yz[0].abs() >= 1.0e-5
                || (!mono_only && (!yz[1].is_finite() || yz[1].abs() >= 1.0e-5))
            {
                zero_dc_ok = false;
            }
        }
        eng.reset_to_dc_equilibrium();
        apply_controls_switches_first(&mut eng, spec.ctrls, true);
    }

    let lat = eng.latency_samples();
    let mut channels: Vec<Vec<f64>> = (0..ch_out).map(|_| Vec::with_capacity(n)).collect();
    let mut lufs_frames: Vec<[f32; 2]> = Vec::with_capacity(n.saturating_sub(spec.warmup));
    let mut tick_vals = Vec::new();

    for i in 0..(n + lat) {
        if let Some(trajs) = spec.control_trajectories {
            let idx = i.min(n.saturating_sub(1));
            if i == 0 || (i < n && i % CONTROL_BUS_TICK_FRAMES_48K == 0) {
                tick_vals.clear();
                tick_vals.extend(trajs.iter().map(|tr| tr.get(idx).copied().unwrap_or(0.0)));
                apply_controls_switches_first(&mut eng, &tick_vals, i == 0);
            }
        }
        let dl = if i < n { spec.dry_l[i] } else { 0.0 };
        let dr = if i < n {
            spec.dry_r.map_or(dl, |r| r[i])
        } else {
            0.0
        };
        let y = eng.step_frame_sona(dl, dr, mono_only);
        if i >= lat {
            let t = i - lat;
            for c in 0..ch_out {
                channels[c].push(f64::from(y[c]));
            }
            if t >= spec.warmup {
                lufs_frames.push([y[0], if ch_out >= 2 { y[1] } else { y[0] }]);
            }
        }
    }
    let prog_lufs = compute_integrated_lufs(&lufs_frames, 48_000);
    let lufs: Vec<f64> = vec![prog_lufs; ch_out];
    Ok(SingleContainerRenderOutput {
        channels,
        lufs,
        zero_dc_ok,
    })
}

/// Renders all 4 runtime tiers (`Lite` & `Full` in `Live 2x`, `Pro` & `Ultra` in `Master 4x`,
/// plus `Full` in `Master 4x` for perimeter-matched `Full -> Pro` monotonicity verification)
/// from `spec.proj_bytes`.
pub(crate) fn render_dnam_tiers_from_spec(
    spec: TierRenderSpec<'_>,
) -> Result<TierRenderOutput, DnamError> {
    let ch_out = spec.n_out.clamp(1, 2);
    let mut models_by_channel: Vec<[Vec<f64>; 4]> = (0..ch_out)
        .map(|_| std::array::from_fn(|_| Vec::new()))
        .collect();
    let mut lufs_by_channel: Vec<[f64; 4]> = vec![[0.0; 4]; ch_out];
    let mut zero_dc_ok = true;
    let mut full_dnam_bytes = Vec::new();

    for (t_idx, &tier) in ALL_TIERS.iter().enumerate() {
        let tier_dnam = export_runtime_dnam(spec.proj_bytes, Some(tier))?;
        if tier == Tier::Full {
            full_dnam_bytes.clone_from(&tier_dnam);
        }
        let out = render_single_dnam_container(SingleContainerRenderSpec {
            dnam_bytes: &tier_dnam,
            tier,
            offline_bounce_override: None,
            n_out: spec.n_out,
            dry_l: spec.dry_l,
            dry_r: spec.dry_r,
            ctrls: spec.ctrls,
            control_trajectories: spec.control_trajectories,
            warmup: spec.warmup,
            check_zero_dc_passive: spec.check_zero_dc_passive,
        })?;
        zero_dc_ok &= out.zero_dc_ok;
        for c in 0..ch_out {
            models_by_channel[c][t_idx] = out.channels[c].clone();
            lufs_by_channel[c][t_idx] = out.lufs[c];
        }
    }

    let full_m4 = render_single_dnam_container(SingleContainerRenderSpec {
        dnam_bytes: &full_dnam_bytes,
        tier: Tier::Full,
        offline_bounce_override: Some(true),
        n_out: spec.n_out,
        dry_l: spec.dry_l,
        dry_r: spec.dry_r,
        ctrls: spec.ctrls,
        control_trajectories: spec.control_trajectories,
        warmup: spec.warmup,
        check_zero_dc_passive: false,
    })?
    .channels;

    Ok(TierRenderOutput {
        models_by_channel,
        full_master4x_by_channel: full_m4,
        lufs_by_channel,
        zero_dc_ok,
    })
}

/// Stationary 4-tier render helper wrapping [`render_dnam_tiers_from_spec`].
pub(crate) fn render_dnam_tiers(
    proj_bytes: &[u8],
    n_out: usize,
    dry_l: &[f32],
    dry_r: Option<&[f32]>,
    ctrls: &[f32],
    warmup: usize,
    check_zero_dc_passive: bool,
) -> Result<TierRenderOutput, DnamError> {
    render_dnam_tiers_from_spec(TierRenderSpec {
        proj_bytes,
        n_out,
        dry_l,
        dry_r,
        ctrls,
        control_trajectories: None,
        warmup,
        check_zero_dc_passive,
    })
}

/// Combines `[L, R]` empirical repeatability profiles conservatively across stereo channels.
#[must_use]
pub(crate) fn combine_stereo_repeatability_profiles(
    profiles: &[TargetRepeatabilityProfile],
) -> TargetRepeatabilityProfile {
    let p0 = profiles[0];
    let Some(&p1) = profiles.get(1) else {
        return p0;
    };
    TargetRepeatabilityProfile {
        phase_coherence: p0.phase_coherence.min(p1.phase_coherence),
        env_repeat_db: p0.env_repeat_db.max(p1.env_repeat_db),
        quiet_noise_rms: p0.quiet_noise_rms.max(p1.quiet_noise_rms),
        noise_rms: p0.noise_rms.max(p1.noise_rms),
        tone_ltas_rep_db: p0.tone_ltas_rep_db.max(p1.tone_ltas_rep_db),
        tone_zmax_rep_db: p0.tone_zmax_rep_db.max(p1.tone_zmax_rep_db),
        harm_fine_rep_db: p0.harm_fine_rep_db.max(p1.harm_fine_rep_db),
        skew_amp_rep: p0.skew_amp_rep.max(p1.skew_amp_rep),
        skew_slope_rep: p0.skew_slope_rep.max(p1.skew_slope_rep),
        dyn_env_rep_db: p0.dyn_env_rep_db.max(p1.dyn_env_rep_db),
        crest_rep_db: p0.crest_rep_db.max(p1.crest_rep_db),
        am_slow_rep_db: p0.am_slow_rep_db.max(p1.am_slow_rep_db),
        am_rough_rep_db: p0.am_rough_rep_db.max(p1.am_rough_rep_db),
        fm_vib_rep_cents: p0.fm_vib_rep_cents.max(p1.fm_vib_rep_cents),
        fm_detune_rep_cents: p0.fm_detune_rep_cents.max(p1.fm_detune_rep_cents),
        spin_2d_rep_db: p0.spin_2d_rep_db.max(p1.spin_2d_rep_db),
        ic_rep: p0.ic_rep.max(p1.ic_rep),
        tail_ic_rep: p0.tail_ic_rep.max(p1.tail_ic_rep),
        ipd_rep: p0.ipd_rep.max(p1.ipd_rep),
        ild_stat_rep_db: p0.ild_stat_rep_db.max(p1.ild_stat_rep_db),
        ild_mod_rep_db: p0.ild_mod_rep_db.max(p1.ild_mod_rep_db),
        has_diffuse_tail: p0.has_diffuse_tail || p1.has_diffuse_tail,
        reg_coherent: [
            p0.reg_coherent[0] && p1.reg_coherent[0],
            p0.reg_coherent[1] && p1.reg_coherent[1],
            p0.reg_coherent[2] && p1.reg_coherent[2],
        ],
        reg_rep_diff_e: core::array::from_fn(|r| p0.reg_rep_diff_e[r].max(p1.reg_rep_diff_e[r])),
        reg_rep_sig_e: core::array::from_fn(|r| p0.reg_rep_sig_e[r].max(p1.reg_rep_sig_e[r])),
        active_rms: p0.active_rms.max(p1.active_rms),
        am_bisp_rep: p0.am_bisp_rep.max(p1.am_bisp_rep),
    }
}

/// Evaluates single-tier `8-Domain UATT` summary over mono or stereo channel slices.
pub(crate) fn eval_single_tier_uatt(
    tier: Tier,
    is_holdout: bool,
    dry_by_channel: &[Vec<f64>],
    targets_by_channel: &[Vec<f64>],
    model_by_channel: &[Vec<f64>],
    profiles: &[TargetRepeatabilityProfile],
    warmup: usize,
) -> UattSummary {
    let is_stereo = targets_by_channel.len() >= 2 && model_by_channel.len() >= 2;
    let prof = if is_stereo {
        combine_stereo_repeatability_profiles(profiles)
    } else {
        profiles[0]
    };
    let dry_mid: Vec<f64>;
    let dry_ref: &[f64] = if is_stereo && dry_by_channel.len() >= 2 {
        let len = dry_by_channel[0].len().min(dry_by_channel[1].len());
        dry_mid = (0..len)
            .map(|i| 0.5 * (dry_by_channel[0][i] + dry_by_channel[1][i]))
            .collect();
        &dry_mid
    } else {
        &dry_by_channel[0]
    };
    let tgt_l = &targets_by_channel[0];
    let tgt_r = if is_stereo {
        &targets_by_channel[1]
    } else {
        tgt_l
    };
    let mdl_l = &model_by_channel[0];
    let mdl_r = if is_stereo {
        &model_by_channel[1]
    } else {
        mdl_l
    };
    certify_uatt_universal(UniversalUattEvalSpec {
        tier,
        dry: dry_ref,
        target_l: tgt_l,
        target_r: tgt_r,
        model_l: mdl_l,
        model_r: mdl_r,
        profile: &prof,
        sample_rate_hz: 48_000.0,
        warmup_samples: warmup,
        is_stereo,
        is_holdout,
    })
    .expect("single-tier UATT evaluation")
}

/// Returns `true` iff the target hardware response at `u` diverges perceptually from the target
/// hardware response at `ReferencePivot` above empirical `R = 3` repeatability + `1 JND`.
#[must_use]
pub(crate) fn target_diverges_from_star_jnd(div: &UattSummary) -> bool {
    let d = &div.domains;
    d.tone_ltas_db > JND_TONE_LTAS_DB
        || d.tone_zmax_db > JND_TONE_ZMAX_DB
        || d.dyn_env_db > JND_DYN_ENV_DB
        || d.harm_fine_db > JND_HARM_FINE_DB
        || (is_phase_coherent(div.phase_coherence) && d.phase_lock_db > -26.0)
}

fn cross_mode_full_to_pro_jnd_and_ceilings_ok(
    full_live: &UattSummary,
    pro_master: &UattSummary,
) -> bool {
    let l = &full_live.domains;
    let h = &pro_master.domains;
    let tl = UattThresholds::for_tier(Tier::Full);
    let th = UattThresholds::for_tier(Tier::Pro);
    let coherent = is_phase_coherent(full_live.phase_coherence)
        && is_phase_coherent(pro_master.phase_coherence);
    let no_new_breach = !(l.tone_ltas_db <= tl.ltas_max_db && h.tone_ltas_db > th.ltas_max_db)
        && !(l.tone_zmax_db <= tl.zone_worst_db && h.tone_zmax_db > th.zone_worst_db)
        && !(l.harm_fine_db <= tl.harm_fine_db && h.harm_fine_db > th.harm_fine_db)
        && !(l.dyn_env_db <= tl.dyn_env_db && h.dyn_env_db > th.dyn_env_db)
        && (!coherent
            || !(l.phase_lock_db <= tl.phase_lock_db && h.phase_lock_db > th.phase_lock_db));
    let jnd_ok = h.tone_ltas_db <= l.tone_ltas_db + JND_TONE_LTAS_DB
        && h.tone_zmax_db <= l.tone_zmax_db + JND_TONE_ZMAX_DB
        && (!coherent || h.phase_lock_db <= l.phase_lock_db + JND_PHASE_LOCK_DB)
        && h.dyn_env_db <= l.dyn_env_db + JND_DYN_ENV_DB
        && h.crest_err_db <= l.crest_err_db + JND_CREST_ERR_DB
        && h.harm_fine_db <= l.harm_fine_db + JND_HARM_FINE_DB
        && h.skew_amp_err <= l.skew_amp_err + JND_SKEW_AMP_ERR
        && h.skew_slope_err <= l.skew_slope_err + JND_SKEW_SLOPE_ERR
        && h.spin_2d_db <= l.spin_2d_db + JND_SPIN_2D_DB
        && h.subsonic_db <= l.subsonic_db + JND_ARTIFACTS_DB
        && h.alias_zwicker_db <= l.alias_zwicker_db + JND_ARTIFACTS_DB
        && h.ultrasonic_db <= l.ultrasonic_db + JND_ARTIFACTS_DB;
    no_new_breach && jnd_ok
}

/// Evaluates `[Lite, Full, Pro, Ultra]` outputs with optional `Full@Master4x` perimeter-matched
/// bridge for `Full -> Pro` monotonicity verification.
#[must_use]
pub(crate) fn evaluate_tier_outputs_uatt_with_bridge(
    cfg: EvalMatrixConfig<'_>,
    targets_by_channel: &[Vec<f64>],
    dry_by_channel: Option<&[Vec<f64>]>,
    models_by_channel: &[[Vec<f64>; 4]],
    full_master4x_by_channel: Option<&[Vec<f64>]>,
    profiles: &[TargetRepeatabilityProfile],
    lufs_by_channel: &[[f64; 4]],
) -> LevelEvaluationReport {
    let n_ch = targets_by_channel.len().min(models_by_channel.len());
    let is_stereo = n_ch >= 2;
    let mut tiers_by_channel = Vec::with_capacity(1);
    let mut monotone_ok = Vec::with_capacity(1);
    let mut lufs_step_lu = Vec::with_capacity(n_ch);
    let mut lufs_ok = Vec::with_capacity(n_ch);
    let mut failure_reasons = Vec::new();
    if !cfg.zero_dc_ok {
        failure_reasons.push(format!(
            "{}: zero-DC / silence stability failed",
            cfg.level_name
        ));
    }

    if n_ch > 0 {
        let prof = if is_stereo {
            combine_stereo_repeatability_profiles(profiles)
        } else {
            profiles[0]
        };
        let tgt_l = &targets_by_channel[0];
        let tgt_r = if is_stereo {
            &targets_by_channel[1]
        } else {
            tgt_l
        };
        let dry_mid_owned: Vec<f64>;
        let dry_ref: &[f64] = if is_stereo {
            match dry_by_channel {
                Some(d) if d.len() >= 2 => {
                    let len = d[0].len().min(d[1].len());
                    dry_mid_owned = (0..len).map(|i| 0.5 * (d[0][i] + d[1][i])).collect();
                    &dry_mid_owned
                }
                Some(d) if !d.is_empty() => &d[0],
                _ => {
                    let len = tgt_l.len().min(tgt_r.len());
                    dry_mid_owned = (0..len).map(|i| 0.5 * (tgt_l[i] + tgt_r[i])).collect();
                    &dry_mid_owned
                }
            }
        } else {
            dry_by_channel
                .and_then(|d| d.first())
                .map_or(tgt_l.as_slice(), Vec::as_slice)
        };
        let models_lr: [(&[f64], &[f64]); 4] = if is_stereo {
            [
                (&models_by_channel[0][0], &models_by_channel[1][0]),
                (&models_by_channel[0][1], &models_by_channel[1][1]),
                (&models_by_channel[0][2], &models_by_channel[1][2]),
                (&models_by_channel[0][3], &models_by_channel[1][3]),
            ]
        } else {
            [
                (&models_by_channel[0][0], &models_by_channel[0][0]),
                (&models_by_channel[0][1], &models_by_channel[0][1]),
                (&models_by_channel[0][2], &models_by_channel[0][2]),
                (&models_by_channel[0][3], &models_by_channel[0][3]),
            ]
        };
        let summaries = certify_uatt_all_tiers_universal(UniversalAllTiersUattSpec {
            dry: dry_ref,
            target_l: tgt_l,
            target_r: tgt_r,
            models_lr: &models_lr,
            profile: &prof,
            sample_rate_hz: cfg.sample_rate_hz,
            warmup_samples: cfg.warmup,
            is_stereo,
            is_holdout: cfg.is_holdout_eval,
        })
        .unwrap_or_else(|e| panic!("{} UATT evaluation failed: {e:?}", cfg.level_name));

        let min_idx = cfg.min_certified_tier as usize;
        let mut reports: Vec<TierChannelReport> = Vec::with_capacity(4);
        for t_idx in 0..4 {
            let tier = ALL_TIERS[t_idx];
            let summary = summaries[t_idx].clone();
            let composite_score = summary.composite_score(is_stereo, cfg.is_holdout_eval);
            let is_certified_tier = t_idx >= min_idx;
            let meets_reference_profile = summary.profile.meets_reference_profile;
            let tier_pass =
                !cfg.require_reference_ceilings || !is_certified_tier || meets_reference_profile;
            if !tier_pass {
                failure_reasons.push(format!(
                    "{} {:?} (holdout={}, score={:.3}): phase_lock={:.2} ltas={:.3} zmax={:.3} harm={:.3} skewA={:.3} skewS={:.3} dyn={:.3} crest={:.3} amS={:.3} amR={:.3} fmV={:.2} fmD={:.2} spin={:.3} ic={:.3} ipd={:.3} ild={:.2} sub={:.2} alias={:.2} ultra={:.2}",
                    cfg.level_name,
                    tier,
                    cfg.is_holdout_eval,
                    composite_score,
                    summary.domains.phase_lock_db,
                    summary.domains.tone_ltas_db,
                    summary.domains.tone_zmax_db,
                    summary.domains.harm_fine_db,
                    summary.domains.skew_amp_err,
                    summary.domains.skew_slope_err,
                    summary.domains.dyn_env_db,
                    summary.domains.crest_err_db,
                    summary.domains.am_slow_db,
                    summary.domains.am_rough_db,
                    summary.domains.fm_vib_cents,
                    summary.domains.fm_detune_cents,
                    summary.domains.spin_2d_db,
                    summary.domains.stereo_ic_err,
                    summary.domains.stereo_ipd_err,
                    summary.domains.stereo_ild_stat_db,
                    summary.domains.subsonic_db,
                    summary.domains.alias_zwicker_db,
                    summary.domains.ultrasonic_db,
                ));
            }
            reports.push(TierChannelReport {
                tier,
                channel: 0,
                summary,
                composite_score,
                is_certified_tier,
                meets_reference_profile,
                lufs: lufs_by_channel.first().map_or(0.0, |row| row[t_idx]),
            });
        }
        let arr: [TierChannelReport; 4] = reports.try_into().expect("4 tiers");
        let mut mono = check_uatt_adjacent_monotone(&summaries);
        if !mono && let Some(full_m4_chs) = full_master4x_by_channel {
            let fm_l = &full_m4_chs[0];
            let fm_r = if is_stereo && full_m4_chs.len() >= 2 {
                &full_m4_chs[1]
            } else {
                fm_l
            };
            if let Ok(full_m4_sum) = certify_uatt_universal(UniversalUattEvalSpec {
                tier: Tier::Full,
                dry: dry_ref,
                target_l: tgt_l,
                target_r: tgt_r,
                model_l: fm_l,
                model_r: fm_r,
                profile: &prof,
                sample_rate_hz: cfg.sample_rate_hz,
                warmup_samples: cfg.warmup,
                is_stereo,
                is_holdout: cfg.is_holdout_eval,
            }) {
                mono = is_uatt_pair_monotone(&summaries[0], &summaries[1])
                    && is_uatt_pair_monotone(&full_m4_sum, &summaries[2])
                    && is_uatt_pair_monotone(&summaries[2], &summaries[3])
                    && cross_mode_full_to_pro_jnd_and_ceilings_ok(&summaries[1], &summaries[2]);
            }
        }
        if cfg.require_monotone && !mono {
            failure_reasons.push(format!(
                "{}: 4-tier JND monotone non-regression failed (scores=[{:.4}, {:.4}, {:.4}, {:.4}], phase_lock={:?}, tone_ltas={:?}, dyn_env={:?})",
                cfg.level_name,
                arr[0].composite_score,
                arr[1].composite_score,
                arr[2].composite_score,
                arr[3].composite_score,
                [
                    arr[0].summary.domains.phase_lock_db,
                    arr[1].summary.domains.phase_lock_db,
                    arr[2].summary.domains.phase_lock_db,
                    arr[3].summary.domains.phase_lock_db,
                ],
                [
                    arr[0].summary.domains.tone_ltas_db,
                    arr[1].summary.domains.tone_ltas_db,
                    arr[2].summary.domains.tone_ltas_db,
                    arr[3].summary.domains.tone_ltas_db,
                ],
                [
                    arr[0].summary.domains.dyn_env_db,
                    arr[1].summary.domains.dyn_env_db,
                    arr[2].summary.domains.dyn_env_db,
                    arr[3].summary.domains.dyn_env_db,
                ],
            ));
        }
        monotone_ok.push(mono);
        tiers_by_channel.push(arr);
        let row_lufs = lufs_by_channel.first().copied().unwrap_or([0.0; 4]);
        let mut max_step = 0.0_f64;
        let mut lufs_valid = row_lufs.iter().all(|v| v.is_finite());
        for t in 0..3 {
            let d = (row_lufs[t + 1] - row_lufs[t]).abs();
            if !d.is_finite() {
                lufs_valid = false;
            } else {
                max_step = max_step.max(d);
            }
        }
        let step_ok = lufs_valid && max_step <= MAX_TIER_LOUDNESS_STEP_LU;
        if cfg.require_lufs_parity && !step_ok {
            failure_reasons.push(format!(
                "{}: ITU-R BS.1770 LUFS parity step {max_step:.4} > {MAX_TIER_LOUDNESS_STEP_LU:.2}",
                cfg.level_name
            ));
        }
        lufs_step_lu.push(max_step);
        lufs_ok.push(step_ok);
    }

    let passes = failure_reasons.is_empty();
    LevelEvaluationReport {
        level_name: cfg.level_name.to_string(),
        min_certified_tier: cfg.min_certified_tier,
        tiers_by_channel,
        monotone_ok,
        lufs_step_lu,
        lufs_ok,
        zero_dc_ok: cfg.zero_dc_ok,
        passes,
        failure_reasons,
    }
}

/// Evaluates `[Lite, Full, Pro, Ultra]` outputs without a separate `Full@Master4x` bridge.
#[must_use]
pub(crate) fn evaluate_tier_outputs_uatt(
    cfg: EvalMatrixConfig<'_>,
    targets_by_channel: &[Vec<f64>],
    dry_by_channel: Option<&[Vec<f64>]>,
    models_by_channel: &[[Vec<f64>; 4]],
    profiles: &[TargetRepeatabilityProfile],
    lufs_by_channel: &[[f64; 4]],
) -> LevelEvaluationReport {
    evaluate_tier_outputs_uatt_with_bridge(
        cfg,
        targets_by_channel,
        dry_by_channel,
        models_by_channel,
        None,
        profiles,
        lufs_by_channel,
    )
}

pub(crate) fn log_level_summary(fixture_id: &str, rep: &LevelEvaluationReport, suffix: &str) {
    for row in &rep.tiers_by_channel {
        let ch = row[0].channel;
        println!(
            "[UATT-QUAL] {fixture_id} [{}] ch{} minTier={:?} PhaseLock=[{:.2}, {:.2}, {:.2}, {:.2}]dB LTAS=[{:.3}, {:.3}, {:.3}, {:.3}]dB DynEnv=[{:.3}, {:.3}, {:.3}, {:.3}] Score=[{:.3},{:.3},{:.3},{:.3}] Ref=[{},{},{},{}] LUFS=[{:.2},{:.2},{:.2},{:.2}](d={:.4},ok={}) mono={} zdc={} pass={}{}",
            rep.level_name,
            ch,
            rep.min_certified_tier,
            row[0].summary.domains.phase_lock_db,
            row[1].summary.domains.phase_lock_db,
            row[2].summary.domains.phase_lock_db,
            row[3].summary.domains.phase_lock_db,
            row[0].summary.domains.tone_ltas_db,
            row[1].summary.domains.tone_ltas_db,
            row[2].summary.domains.tone_ltas_db,
            row[3].summary.domains.tone_ltas_db,
            row[0].summary.domains.dyn_env_db,
            row[1].summary.domains.dyn_env_db,
            row[2].summary.domains.dyn_env_db,
            row[3].summary.domains.dyn_env_db,
            row[0].composite_score,
            row[1].composite_score,
            row[2].composite_score,
            row[3].composite_score,
            row[0].meets_reference_profile,
            row[1].meets_reference_profile,
            row[2].meets_reference_profile,
            row[3].meets_reference_profile,
            row[0].lufs,
            row[1].lufs,
            row[2].lufs,
            row[3].lufs,
            rep.lufs_step_lu[ch],
            rep.lufs_ok[ch],
            rep.monotone_ok[ch],
            rep.zero_dc_ok,
            rep.passes,
            suffix,
        );
    }
}

/// Asserts that `report` passed all structural invariants and every evaluated level across the
/// symmetric 6-level (`L1`–`L6`) qualification ladder.
pub(crate) fn assert_qualification_passed(report: &FixtureQualificationReport) {
    if report.overall_pass {
        return;
    }
    let mut all_msgs = Vec::new();
    all_msgs.extend(report.structural.failure_reasons.iter().cloned());
    all_msgs.extend(report.level1.failure_reasons.iter().cloned());
    all_msgs.extend(report.level2.failure_reasons.iter().cloned());
    for rows in [
        &report.level3,
        &report.level4,
        &report.level5,
        &report.level6,
    ]
    .into_iter()
    .flatten()
    {
        for s in rows {
            for r in &s.eval.failure_reasons {
                all_msgs.push(format!("[{}] {r}", s.label));
            }
        }
    }
    panic!(
        "Fixture {} ({:?}, P={}, min_certified_tier={:?}, max_level=L{}) failed SONA v5.0 unified qualification:\n{}",
        report.fixture_id,
        report.backend,
        report.num_controls,
        report.min_certified_tier,
        report.max_evaluated_level,
        all_msgs.join("\n")
    );
}
