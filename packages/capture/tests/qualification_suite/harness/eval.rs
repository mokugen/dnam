#![forbid(unsafe_code)]
//! 4-Tier (`Lite`, `Full`, `Pro`, `Ultra`) VM render & 4-metric certification evaluator for `M25`.

use dnam_capture::metrics::certification::universal::{
    UniversalAllTiersUattSpec, certify_uatt_all_tiers_universal,
};
use dnam_capture::metrics::repeatability::TargetRepeatabilityProfile;
use dnam_capture::metrics::{MAX_TIER_LOUDNESS_STEP_LU, UattSummary, check_uatt_adjacent_monotone};
use dnam_capture::proj::bundle::export_runtime_dnam;
use dnam_capture::solver::{
    ComputeBackendPreference, certification_offline_bounce_for_tier, compute_integrated_lufs,
};
use dnam_engine::schema::DnamError;
use dnam_engine::{DnamEngine, Tier};
use dnam_vm::math::DefaultMathBackend;

pub(crate) const ALL_TIERS: [Tier; 4] = [Tier::Lite, Tier::Full, Tier::Pro, Tier::Ultra];

/// Per-tier, per-channel certification result for a single qualification level.
#[derive(Clone, Debug)]
pub(crate) struct TierChannelReport {
    pub tier: Tier,
    pub channel: usize,
    pub summary: UattSummary,
    pub holdout_phase_lock_db: f64,
    pub holdout_pass: bool,
    pub lufs: f64,
}

/// Complete 4-tier evaluation report for one qualification level (`L1`, `L2`, or `L3` setting).
#[derive(Clone, Debug)]
pub(crate) struct LevelEvaluationReport {
    pub level_name: String,
    pub tiers_by_channel: Vec<[TierChannelReport; 4]>,
    pub monotone_ok: Vec<bool>,
    pub lufs_step_lu: Vec<f64>,
    pub lufs_ok: Vec<bool>,
    pub zero_dc_ok: bool,
    pub passes: bool,
    pub failure_reasons: Vec<String>,
}

/// Per-setting report inside Level 3 multi-control/switch qualification.
#[derive(Clone, Debug)]
pub(crate) struct Level3SettingReport {
    pub label: String,
    pub frozen_ultra_phase_lock_db: f64,
    pub eval: LevelEvaluationReport,
}

/// Aggregated `L1` / `L2` / `L3` qualification outcome for a fixture & compute backend.
#[derive(Clone, Debug)]
pub(crate) struct FixtureQualificationReport {
    pub fixture_id: String,
    pub num_controls: usize,
    pub backend: ComputeBackendPreference,
    pub level1: LevelEvaluationReport,
    pub level2: LevelEvaluationReport,
    pub level3: Option<Vec<Level3SettingReport>>,
    pub overall_pass: bool,
}

/// Parameters controlling [`evaluate_tier_outputs_4metric`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct EvalMatrixConfig<'a> {
    pub level_name: &'a str,
    pub is_holdout_eval: bool,
    pub require_target_floors: bool,
    pub require_monotone: bool,
    pub require_lufs_parity: bool,
    pub sample_rate_hz: f64,
    pub warmup: usize,
    pub zero_dc_ok: bool,
}

pub(crate) struct TierRenderOutput {
    pub models_by_channel: Vec<[Vec<f64>; 4]>,
    pub lufs_by_channel: Vec<[f64; 4]>,
    pub zero_dc_ok: bool,
}

pub(crate) fn render_dnam_tiers(
    proj_bytes: &[u8],
    n_out: usize,
    dry_l: &[f32],
    dry_r: Option<&[f32]>,
    ctrls: &[f32],
    warmup: usize,
    check_zero_dc_passive: bool,
) -> Result<TierRenderOutput, DnamError> {
    let ch_out = n_out.clamp(1, 2);
    let mono_only = ch_out < 2;
    let n = dry_l.len();
    let mut models_by_channel: Vec<[Vec<f64>; 4]> = (0..ch_out)
        .map(|_| std::array::from_fn(|_| Vec::with_capacity(n)))
        .collect();
    let mut lufs_by_channel: Vec<[f64; 4]> = vec![[0.0; 4]; ch_out];
    let mut zero_dc_ok = true;

    for (t_idx, &tier) in ALL_TIERS.iter().enumerate() {
        let tier_dnam = export_runtime_dnam(proj_bytes, Some(tier))?;
        let mut eng = DnamEngine::<DefaultMathBackend>::from_bytes_owned(&tier_dnam, tier, 48_000)?;
        eng.set_offline_bounce(certification_offline_bounce_for_tier(tier));
        eng.reset_to_dc_equilibrium();
        for (p, &v) in ctrls.iter().enumerate() {
            eng.set_control_immediate(p, v);
        }
        if check_zero_dc_passive {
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
            for (p, &v) in ctrls.iter().enumerate() {
                eng.set_control_immediate(p, v);
            }
        }
        let lat = eng.latency_samples();
        let mut lufs_frames: Vec<Vec<[f32; 2]>> =
            vec![Vec::with_capacity(n.saturating_sub(warmup)); ch_out];
        for i in 0..(n + lat) {
            let dl = if i < n { dry_l[i] } else { 0.0 };
            let dr = if i < n {
                dry_r.map_or(dl, |r| r[i])
            } else {
                0.0
            };
            let y = eng.step_frame_sona(dl, dr, mono_only);
            if i >= lat {
                let t = i - lat;
                for c in 0..ch_out {
                    models_by_channel[c][t_idx].push(f64::from(y[c]));
                    if t >= warmup {
                        lufs_frames[c].push([y[c], y[c]]);
                    }
                }
            }
        }
        for c in 0..ch_out {
            lufs_by_channel[c][t_idx] = compute_integrated_lufs(&lufs_frames[c], 48_000);
        }
    }

    Ok(TierRenderOutput {
        models_by_channel,
        lufs_by_channel,
        zero_dc_ok,
    })
}

fn combine_stereo_profiles(profiles: &[TargetRepeatabilityProfile]) -> TargetRepeatabilityProfile {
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

/// Evaluates `[Lite, Full, Pro, Ultra]` outputs across mono or joint stereo under canonical UATT
/// certification, monotonicity, cross-tier loudness parity, and zero-DC stability.
#[must_use]
pub(crate) fn evaluate_tier_outputs_4metric(
    cfg: EvalMatrixConfig<'_>,
    targets_by_channel: &[Vec<f64>],
    dry_by_channel: Option<&[Vec<f64>]>,
    models_by_channel: &[[Vec<f64>; 4]],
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
            combine_stereo_profiles(profiles)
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

        let mut reports: Vec<TierChannelReport> = Vec::with_capacity(4);
        for t_idx in 0..4 {
            let tier = ALL_TIERS[t_idx];
            let summary = summaries[t_idx].clone();
            let holdout_phase_lock_db = summary.domains.phase_lock_db;
            let holdout_pass = if prof.is_incoherent() {
                summary.domains.tone_ltas_db <= 1.125 && summary.domains.dyn_env_db <= 2.0
            } else {
                summary.domains.phase_lock_db <= -15.0 && summary.domains.tone_ltas_db <= 1.125
            };
            let tier_pass = if cfg.require_target_floors {
                summary.profile.meets_reference_profile
            } else {
                holdout_pass
            };
            if !tier_pass {
                failure_reasons.push(format!(
                    "{} {:?}: phase_lock={:.2} ltas={:.3} zmax={:.3} harm={:.3} skewA={:.3} skewS={:.3} dyn={:.3} crest={:.3} amS={:.3} amR={:.3} fmV={:.2} fmD={:.2} spin={:.3} sub={:.2} alias={:.2} ultra={:.2} (meets_ref={} holdout_ok={})",
                    cfg.level_name,
                    tier,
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
                    summary.domains.subsonic_db,
                    summary.domains.alias_zwicker_db,
                    summary.domains.ultrasonic_db,
                    summary.profile.meets_reference_profile,
                    holdout_pass
                ));
            }
            reports.push(TierChannelReport {
                tier,
                channel: 0,
                summary,
                holdout_phase_lock_db,
                holdout_pass,
                lufs: lufs_by_channel.first().map_or(0.0, |row| row[t_idx]),
            });
        }
        let arr: [TierChannelReport; 4] = reports.try_into().expect("4 tiers");
        let mono = check_uatt_adjacent_monotone(&summaries);
        if cfg.require_monotone && !mono {
            failure_reasons.push(format!(
                "{}: 4-tier monotone non-regression failed (phase_lock={:?}, tone_ltas={:?}, tone_zmax={:?}, dyn_env={:?}, harm_fine={:?}, skew_amp={:?}, skew_slope={:?})",
                cfg.level_name,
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
                    arr[0].summary.domains.tone_zmax_db,
                    arr[1].summary.domains.tone_zmax_db,
                    arr[2].summary.domains.tone_zmax_db,
                    arr[3].summary.domains.tone_zmax_db,
                ],
                [
                    arr[0].summary.domains.dyn_env_db,
                    arr[1].summary.domains.dyn_env_db,
                    arr[2].summary.domains.dyn_env_db,
                    arr[3].summary.domains.dyn_env_db,
                ],
                [
                    arr[0].summary.domains.harm_fine_db,
                    arr[1].summary.domains.harm_fine_db,
                    arr[2].summary.domains.harm_fine_db,
                    arr[3].summary.domains.harm_fine_db,
                ],
                [
                    arr[0].summary.domains.skew_amp_err,
                    arr[1].summary.domains.skew_amp_err,
                    arr[2].summary.domains.skew_amp_err,
                    arr[3].summary.domains.skew_amp_err,
                ],
                [
                    arr[0].summary.domains.skew_slope_err,
                    arr[1].summary.domains.skew_slope_err,
                    arr[2].summary.domains.skew_slope_err,
                    arr[3].summary.domains.skew_slope_err,
                ]
            ));
        }
        monotone_ok.push(mono);
        tiers_by_channel.push(arr);
        for c in 0..n_ch {
            let row_lufs = lufs_by_channel.get(c).copied().unwrap_or([0.0; 4]);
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
                    "{} ch{c}: LUFS parity step {max_step:.4} > {MAX_TIER_LOUDNESS_STEP_LU:.2}",
                    cfg.level_name
                ));
            }
            lufs_step_lu.push(max_step);
            lufs_ok.push(step_ok);
        }
    }

    let passes = failure_reasons.is_empty();
    LevelEvaluationReport {
        level_name: cfg.level_name.to_string(),
        tiers_by_channel,
        monotone_ok,
        lufs_step_lu,
        lufs_ok,
        zero_dc_ok: cfg.zero_dc_ok,
        passes,
        failure_reasons,
    }
}

pub(crate) fn log_level_summary(fixture_id: &str, rep: &LevelEvaluationReport, suffix: &str) {
    for row in &rep.tiers_by_channel {
        let ch = row[0].channel;
        println!(
            "[UATT-QUAL] {fixture_id} [{}] ch{} tiers=[{:?},{:?},{:?},{:?}] PhaseLock=[{:.2}, {:.2}, {:.2}, {:.2}]dB hold=[{:.2}({}),{:.2}({}),{:.2}({}),{:.2}({})] LTAS=[{:.3}, {:.3}, {:.3}, {:.3}]dB DynEnv=[{:.3}, {:.3}, {:.3}, {:.3}] LUFS=[{:.2},{:.2},{:.2},{:.2}](d={:.4},ok={}) mono={} zdc={} pass={}{}",
            rep.level_name,
            ch,
            row[0].tier,
            row[1].tier,
            row[2].tier,
            row[3].tier,
            row[0].summary.domains.phase_lock_db,
            row[1].summary.domains.phase_lock_db,
            row[2].summary.domains.phase_lock_db,
            row[3].summary.domains.phase_lock_db,
            row[0].holdout_phase_lock_db,
            row[0].holdout_pass,
            row[1].holdout_phase_lock_db,
            row[1].holdout_pass,
            row[2].holdout_phase_lock_db,
            row[2].holdout_pass,
            row[3].holdout_phase_lock_db,
            row[3].holdout_pass,
            row[0].summary.domains.tone_ltas_db,
            row[1].summary.domains.tone_ltas_db,
            row[2].summary.domains.tone_ltas_db,
            row[3].summary.domains.tone_ltas_db,
            row[0].summary.domains.dyn_env_db,
            row[1].summary.domains.dyn_env_db,
            row[2].summary.domains.dyn_env_db,
            row[3].summary.domains.dyn_env_db,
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

/// Asserts that `report` passed every applicable level (`L1`, `L2`, and `L3` when `P > 0`),
/// formatting all diagnostic failures clearly.
pub(crate) fn assert_qualification_passed(report: &FixtureQualificationReport) {
    if report.overall_pass {
        return;
    }
    let mut all_msgs = Vec::new();
    all_msgs.extend(report.level1.failure_reasons.iter().cloned());
    all_msgs.extend(report.level2.failure_reasons.iter().cloned());
    if let Some(ref l3) = report.level3 {
        for s in l3 {
            for r in &s.eval.failure_reasons {
                all_msgs.push(format!("[{}] {r}", s.label));
            }
        }
    }
    panic!(
        "Fixture {} ({:?}, P={}) failed 3-level qualification:\n{}",
        report.fixture_id,
        report.backend,
        report.num_controls,
        all_msgs.join("\n")
    );
}
