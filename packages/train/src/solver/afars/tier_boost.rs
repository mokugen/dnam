//! Mode-matched `Live 2x` (`Full`) and `Master 4x` (`Pro`, `Ultra` at `sr <= 96 kHz`, aligning
//! `PDC = 38` vs `20`) progressive strip boosting for parametric `AFARS` models with strict
//! cross-stem JND non-regression (`is_uatt_pair_monotone` + `cross_mode_full_to_pro`) across BOTH
//! `StarCenter` and off-center stems (`ADR-0030`, `REQ-5.3`, `REQ-5.5`, `REQ-5.6`).
//!
//! Falls back to exact `0-ULP` `W_ro,t = 0` pass-through (`zero_init_additive_tier`) whenever a
//! tier is already converged or adding new strips/reflections regresses any observed stem.

use dnam_kernels::{SONA_V5_MASTER_4X_PDC, SONA_V5_MAX_STRIPS};
use dnam_vm::bin::{ControlBusAfarsV5Wire, DnamBinView};
use dnam_vm::math::DefaultMathBackend;
use dnam_vm::{SonaVm, Tier};

use crate::error::TrainError;
use crate::perceptual::loss::build_dry_guide_signal;
use crate::perceptual::uatt::{UattEvaluator, UattTierSummary, is_uatt_pair_monotone};
use crate::solver::booster::{
    enforce_lower_tier_lock, find_top_erb_residual_peaks, seed_strip_staggered_m_and_d,
    set_strip_unity_passthrough, snap_tier_to_exact_wire, tier_new_strip_range,
    zero_init_additive_tier,
};
use crate::solver::eval::{CORE_PDC_LIVE_2X, SonaV5EvalConfig, eval_v5_model_forward};
use crate::solver::model::{SonaV5ModelF64, encode_v5_model_to_dnam_bin};
use crate::solver::varpro::{
    VarProConfig, extract_v5_basis_matrix_1x, extract_v5_basis_matrix_master4x,
    filter_basis_by_t_reflections, solve_alternating_monic_varpro,
};

use super::stem::{AfarsControlMeta, AfarsControlStem};

/// Configuration for mode-matched `AFARS` progressive upper-tier boosting (`Full`, `Pro`, `Ultra`).
#[derive(Clone, Copy, Debug)]
pub struct AfarsTierBoostConfig {
    /// Host `1x` sample rate in Hz (`48_000.0` canonical).
    pub sample_rate_hz: f64,
    /// Core oversampling factor (`2` live / `1` bypass).
    pub oversample_factor: u16,
    /// Warmup host frames skipped during `UattEvaluator` scoring.
    pub warmup_frames: usize,
    /// Stereo output flag.
    pub is_stereo: bool,
    /// Relative Cholesky ridge regularization for upper-tier `VarPro` readout projection.
    pub ridge_rel: f64,
    /// Optional host-frame cap per stem for fast monotonicity gating (`0` = full clip).
    pub max_eval_frames: usize,
    /// Composite score threshold (dB) below which a tier is considered already converged (`-42.0 dB`).
    pub converged_score_db: f64,
}

impl Default for AfarsTierBoostConfig {
    fn default() -> Self {
        Self {
            sample_rate_hz: 48_000.0,
            oversample_factor: 2,
            warmup_frames: 256,
            is_stereo: true,
            ridge_rel: 1.0e-5,
            max_eval_frames: 65_536,
            converged_score_db: -42.0,
        }
    }
}

/// Summary of one tier's progressive boost decision (`Full`, `Pro`, or `Ultra`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AfarsTierBoostDecision {
    /// Boosted tier (`Full`, `Pro`, or `Ultra`).
    pub tier: Tier,
    /// `true` if newly unlocked strips improved or preserved every stem and were accepted;
    /// `false` if locked to `0-ULP` `W_ro,t = 0` pass-through fallback.
    pub accepted_boost: bool,
    /// Number of stems verified for JND non-regression.
    pub stems_checked: usize,
}

/// Output of [`boost_afars_upper_tiers_monotone`].
#[derive(Clone, Debug)]
pub struct AfarsTierBoostReport {
    /// Per-tier decisions for `[Full, Pro, Ultra]`.
    pub decisions: [AfarsTierBoostDecision; 3],
}

struct VmSettingSpec<'a> {
    tier: Tier,
    sample_rate_hz: f64,
    master_mode: bool,
    meta: &'a AfarsControlMeta,
    switch_opts: &'a [u8; 16],
    u_norm: &'a [f32; 16],
}

/// Evaluates `model` compiled via `SonaVm` at a fixed control setting `(switch_opts, u_norm)` in
/// either `Live 2x` (`master_mode = false`, `PDC = 20`) or `Master 4x` (`master_mode = true`,
/// `PDC = 38` at `sr <= 96 kHz`).
fn eval_vm_at_setting(
    view: &DnamBinView<'_>,
    spec: &VmSettingSpec<'_>,
    dry_l: &[f64],
    dry_r: &[f64],
) -> Option<(Vec<f64>, Vec<f64>, usize)> {
    let mut vm = SonaVm::<DefaultMathBackend>::from_view_owned(
        view,
        spec.tier,
        spec.sample_rate_hz as f32,
        spec.master_mode,
    )
    .ok()?;
    let mut pairs = [(0_usize, 0.0_f32); 16];
    let p = spec.meta.num_controls.min(16);
    for (c, slot) in pairs.iter_mut().enumerate().take(p) {
        let val = if spec.meta.is_switch(c) {
            f32::from(spec.switch_opts[c])
        } else if let Some(desc) = spec.meta.descriptors.get(c) {
            let scale = desc.scale_norm.get();
            let offset = desc.offset_norm.get();
            if scale.abs() > 1.0e-9 {
                (spec.u_norm[c] - offset) / scale
            } else {
                desc.default_val.get()
            }
        } else {
            spec.u_norm[c]
        };
        *slot = (c, val);
    }
    if p > 0 {
        vm.set_controls_batch(&pairs[..p]).ok()?;
    }
    let pdc = vm.get_latency_samples();
    let n = dry_l.len().min(dry_r.len());
    let delta_pdc = if spec.master_mode && pdc >= CORE_PDC_LIVE_2X {
        pdc - CORE_PDC_LIVE_2X
    } else {
        0
    };
    let n_pad = n + delta_pdc;
    let mut in_l = Vec::with_capacity(n_pad);
    let mut in_r = Vec::with_capacity(n_pad);
    in_l.extend(dry_l[..n].iter().map(|&v| v as f32));
    in_r.extend(dry_r[..n].iter().map(|&v| v as f32));
    in_l.resize(n_pad, 0.0);
    in_r.resize(n_pad, 0.0);
    let mut out_l = vec![0.0_f32; n_pad];
    let mut out_r = vec![0.0_f32; n_pad];
    vm.process_block(&in_l, &in_r, &mut out_l, &mut out_r)
        .ok()?;
    let yl: Vec<f64> = out_l[delta_pdc..delta_pdc + n]
        .iter()
        .map(|&v| f64::from(v))
        .collect();
    let yr: Vec<f64> = out_r[delta_pdc..delta_pdc + n]
        .iter()
        .map(|&v| f64::from(v))
        .collect();
    Some((yl, yr, pdc))
}

struct StemEvalPack {
    is_star: bool,
    switch_opts: [u8; 16],
    u_norm: [f32; 16],
    dry_l: Vec<f64>,
    dry_r: Vec<f64>,
    warmup: usize,
    live_eval: UattEvaluator,
    eval_master: bool,
}

#[derive(Clone)]
struct StemModeScores {
    live: UattTierSummary,
    master: Option<UattTierSummary>,
    rms_db_live: f64,
    rms_db_master: Option<f64>,
}

fn signal_rms_db(l: &[f64], r: &[f64], is_stereo: bool) -> f64 {
    let n = l.len().min(r.len());
    if n == 0 {
        return -120.0;
    }
    let mut e = 0.0_f64;
    for i in 0..n {
        e += l[i] * l[i];
        if is_stereo {
            e += r[i] * r[i];
        }
    }
    let denom = if is_stereo {
        2.0 * (n as f64)
    } else {
        n as f64
    };
    let rms = (e / denom).sqrt();
    if rms > 1.0e-12 {
        20.0 * rms.log10()
    } else {
        -120.0
    }
}

fn tier_has_active_delta(model: &SonaV5ModelF64, tier: Tier) -> bool {
    let strip_rng = tier_new_strip_range(tier);
    let any_strip = strip_rng.into_iter().any(|s| {
        s < SONA_V5_MAX_STRIPS
            && (model.strips[s].w_ro_lr[0].iter().any(|&v| v.abs() > 1.0e-7)
                || model.strips[s].w_ro_lr[1].iter().any(|&v| v.abs() > 1.0e-7))
    });
    let refl_rng = crate::solver::booster::tier_new_t_refl_range(tier);
    let any_refl = model.t_reflections[refl_rng]
        .iter()
        .any(|t| t.gain_l.abs() + t.gain_r.abs() > 1.0e-7);
    let quad_rng = crate::solver::booster::tier_new_transport_quad_range(tier);
    let any_quad = quad_rng
        .into_iter()
        .any(|q| crate::solver::pooled::op_t_quad::is_op_t_quad_active(&model.transport_quads[q]));
    any_strip || any_refl || any_quad
}

fn evaluate_all_stems_for_tier(
    model: &SonaV5ModelF64,
    tier: Tier,
    meta: &AfarsControlMeta,
    packs: &[StemEvalPack],
    cfg: &AfarsTierBoostConfig,
) -> Option<Vec<StemModeScores>> {
    let bin = encode_v5_model_to_dnam_bin(model, tier).ok()?;
    let view = DnamBinView::parse(&bin).ok()?;
    let mut out = Vec::with_capacity(packs.len());
    for pk in packs {
        let live_spec = VmSettingSpec {
            tier,
            sample_rate_hz: cfg.sample_rate_hz,
            master_mode: false,
            meta,
            switch_opts: &pk.switch_opts,
            u_norm: &pk.u_norm,
        };
        let (yl_live, yr_live, _) = eval_vm_at_setting(&view, &live_spec, &pk.dry_l, &pk.dry_r)?;
        let live = pk
            .live_eval
            .evaluate(tier, &yl_live[pk.warmup..], &yr_live[pk.warmup..], false)
            .ok()?;
        let rms_db_live =
            signal_rms_db(&yl_live[pk.warmup..], &yr_live[pk.warmup..], cfg.is_stereo);

        let (master, rms_db_master) = if pk.eval_master {
            let master_spec = VmSettingSpec {
                master_mode: true,
                ..live_spec
            };
            let (yl_m, yr_m, pdc_m) =
                eval_vm_at_setting(&view, &master_spec, &pk.dry_l, &pk.dry_r)?;
            if pdc_m >= CORE_PDC_LIVE_2X {
                let ms = pk
                    .live_eval
                    .evaluate(tier, &yl_m[pk.warmup..], &yr_m[pk.warmup..], false)
                    .ok();
                let m_rms = ms
                    .as_ref()
                    .map(|_| signal_rms_db(&yl_m[pk.warmup..], &yr_m[pk.warmup..], cfg.is_stereo));
                (ms, m_rms)
            } else {
                (None, None)
            }
        } else {
            (None, None)
        };
        out.push(StemModeScores {
            live,
            master,
            rms_db_live,
            rms_db_master,
        });
    }
    Some(out)
}

/// Checks strict JND non-regression (`is_uatt_pair_monotone` + non-regressing composite score +
/// `cross_mode_full_to_pro` + `REQ-5.5` loudness parity `<= 0.045 dB`) across EVERY evaluated stem.
fn all_stems_monotone_and_non_regressing(
    prev: &[StemModeScores],
    cand: &[StemModeScores],
    tier: Tier,
    is_stereo: bool,
) -> bool {
    if prev.len() != cand.len() {
        return false;
    }
    const MAX_TIER_RMS_STEP_DB: f64 = 0.045;
    for (p, c) in prev.iter().zip(cand) {
        if !is_uatt_pair_monotone(&p.live, &c.live) {
            return false;
        }
        let p_live_sc = p.live.composite_score(is_stereo, false);
        let c_live_sc = c.live.composite_score(is_stereo, false);
        if c_live_sc > p_live_sc + 0.03 {
            return false;
        }
        if (c.rms_db_live - p.rms_db_live).abs() > MAX_TIER_RMS_STEP_DB {
            return false;
        }
        match (tier, p.master.as_ref(), c.master.as_ref()) {
            (Tier::Pro, _, Some(cm)) => {
                if !is_uatt_pair_monotone(&p.live, cm) {
                    return false;
                }
                if let Some(c_m_rms) = c.rms_db_master
                    && (c_m_rms - p.rms_db_live).abs() > MAX_TIER_RMS_STEP_DB
                {
                    return false;
                }
                if let Some(pm) = p.master.as_ref()
                    && (!is_uatt_pair_monotone(pm, cm)
                        || cm.composite_score(is_stereo, false)
                            > pm.composite_score(is_stereo, false) + 0.03)
                {
                    return false;
                }
            }
            (Tier::Ultra, Some(pm), Some(cm)) => {
                if !is_uatt_pair_monotone(pm, cm)
                    || cm.composite_score(is_stereo, false)
                        > pm.composite_score(is_stereo, false) + 0.03
                {
                    return false;
                }
                if let (Some(p_m_rms), Some(c_m_rms)) = (p.rms_db_master, c.rms_db_master)
                    && (c_m_rms - p_m_rms).abs() > MAX_TIER_RMS_STEP_DB
                {
                    return false;
                }
            }
            _ => {}
        }
    }
    true
}

/// Progressively boosts upper tiers (`Full` in `Live 2x`, `Pro` & `Ultra` in `Master 4x` when
/// `sr <= 96 kHz`) with frozen lower tiers and strict JND non-regression across BOTH `StarCenter`
/// and all enabled stationary off-center stems, falling back to `0-ULP` `W_ro,t = 0` pass-through
/// whenever a tier is already converged or adding strips regresses any stem.
pub fn boost_afars_upper_tiers_monotone(
    model: &mut SonaV5ModelF64,
    stems: &[AfarsControlStem<'_>],
    meta: &AfarsControlMeta,
    cfg: &AfarsTierBoostConfig,
) -> Result<AfarsTierBoostReport, TrainError> {
    let use_master4x = cfg.oversample_factor >= 2 && cfg.sample_rate_hz <= 96_000.0;
    let mut packs = Vec::new();
    let mut star_stem_opt: Option<&AfarsControlStem<'_>> = None;

    for s in stems {
        if !s.enabled {
            continue;
        }
        if s.is_sweep {
            // Also guard outer settled sweep windows against unmodulated upper-tier leakage.
            for win in s.sweep_windows.iter().take(2) {
                let st = win.start_frame.min(s.aligned_len());
                let en = win.end_frame.min(s.aligned_len());
                let n = en.saturating_sub(st);
                let w = (n / 3).min(n.saturating_sub(256));
                if n <= w + 256 || packs.len() >= 10 {
                    continue;
                }
                let dl = s.dry_l[st..en].to_vec();
                let dr = if cfg.is_stereo {
                    s.dry_r[st..en].to_vec()
                } else {
                    s.dry_l[st..en].to_vec()
                };
                let tl = &s.target_l[st..en];
                let tr = if cfg.is_stereo {
                    &s.target_r[st..en]
                } else {
                    &s.target_l[st..en]
                };
                let guide = build_dry_guide_signal(&dl, &dr, !cfg.is_stereo);
                if let Ok(live_eval) = UattEvaluator::new(
                    &guide[w..n],
                    &tl[w..n],
                    &tr[w..n],
                    cfg.sample_rate_hz,
                    0.0,
                    cfg.is_stereo,
                ) {
                    let eval_master = use_master4x && n > SONA_V5_MASTER_4X_PDC + w + 256;
                    packs.push(StemEvalPack {
                        is_star: false,
                        switch_opts: win.switch_opts,
                        u_norm: win.u_norm,
                        dry_l: dl,
                        dry_r: dr,
                        warmup: w,
                        live_eval,
                        eval_master,
                    });
                }
            }
            continue;
        }
        if s.is_star_center && star_stem_opt.is_none() {
            star_stem_opt = Some(s);
        }
        let n_full = s.aligned_len();
        let n = if cfg.max_eval_frames > 0 {
            n_full.min(cfg.max_eval_frames)
        } else {
            n_full
        };
        let w = cfg.warmup_frames.min(n / 4);
        if n <= w + 256 {
            continue;
        }
        let dl = s.dry_l[..n].to_vec();
        let dr = if cfg.is_stereo {
            s.dry_r[..n].to_vec()
        } else {
            s.dry_l[..n].to_vec()
        };
        let tl = &s.target_l[..n];
        let tr = if cfg.is_stereo {
            &s.target_r[..n]
        } else {
            &s.target_l[..n]
        };
        let guide = build_dry_guide_signal(&dl, &dr, !cfg.is_stereo);
        let live_eval = UattEvaluator::new(
            &guide[w..n],
            &tl[w..n],
            &tr[w..n],
            cfg.sample_rate_hz,
            0.0,
            cfg.is_stereo,
        )?;
        let eval_master = use_master4x && n > SONA_V5_MASTER_4X_PDC + w + 256;
        packs.push(StemEvalPack {
            is_star: s.is_star_center,
            switch_opts: s.switch_opts,
            u_norm: s.u_norm,
            dry_l: dl,
            dry_r: dr,
            warmup: w,
            live_eval,
            eval_master,
        });
    }

    let mut decisions = [
        AfarsTierBoostDecision {
            tier: Tier::Full,
            accepted_boost: false,
            stems_checked: packs.len(),
        },
        AfarsTierBoostDecision {
            tier: Tier::Pro,
            accepted_boost: false,
            stems_checked: packs.len(),
        },
        AfarsTierBoostDecision {
            tier: Tier::Ultra,
            accepted_boost: false,
            stems_checked: packs.len(),
        },
    ];

    // Baseline locked Lite evaluation across all stems.
    let Some(mut prev_scores) = evaluate_all_stems_for_tier(model, Tier::Lite, meta, &packs, cfg)
    else {
        for tier in [Tier::Full, Tier::Pro, Tier::Ultra] {
            zero_init_additive_tier(model, tier);
        }
        return Ok(AfarsTierBoostReport { decisions });
    };

    let star_stem = star_stem_opt.or_else(|| stems.iter().find(|s| s.enabled && !s.is_sweep));
    let saved_cb: ControlBusAfarsV5Wire = *model.control_bus;

    for (d_idx, tier) in [Tier::Full, Tier::Pro, Tier::Ultra].into_iter().enumerate() {
        let prev_tier = match tier {
            Tier::Full => Tier::Lite,
            Tier::Pro => Tier::Full,
            _ => Tier::Pro,
        };
        let locked_snapshot = model.clone();

        // If Stage B already populated this tier, verify it across StarCenter + all off-center
        // stems first; keep it only when strictly monotone + LUFS-matched on every stem.
        if tier_has_active_delta(model, tier)
            && let Some(existing_sc) = evaluate_all_stems_for_tier(model, tier, meta, &packs, cfg)
            && all_stems_monotone_and_non_regressing(
                &prev_scores,
                &existing_sc,
                tier,
                cfg.is_stereo,
            )
        {
            let star_improved = packs
                .iter()
                .enumerate()
                .find(|(_, pk)| pk.is_star)
                .is_none_or(|(idx, _)| {
                    let (p_s, c_s) = match (
                        tier,
                        prev_scores[idx].master.as_ref(),
                        existing_sc[idx].master.as_ref(),
                    ) {
                        (Tier::Pro | Tier::Ultra, Some(pm), Some(cm)) => (pm, cm),
                        _ => (&prev_scores[idx].live, &existing_sc[idx].live),
                    };
                    let p_ref = UattTierSummary::from_domains(
                        tier,
                        p_s.domains.clone(),
                        p_s.phase_coherence,
                        p_s.env_repeat_db,
                        cfg.is_stereo,
                        false,
                    )
                    .meets_reference_profile;
                    let c_ref = UattTierSummary::from_domains(
                        tier,
                        c_s.domains.clone(),
                        c_s.phase_coherence,
                        c_s.env_repeat_db,
                        cfg.is_stereo,
                        false,
                    )
                    .meets_reference_profile;
                    let p_sc = p_s.composite_score(cfg.is_stereo, false);
                    let c_sc = c_s.composite_score(cfg.is_stereo, false);
                    (c_ref && !p_ref) || c_sc < p_sc - 0.005
                });
            if star_improved {
                prev_scores = existing_sc;
                decisions[d_idx].accepted_boost = true;
                continue;
            }
        }

        // Check if StarCenter already satisfies target-tier reference ceilings -> 0-ULP W_ro,t = 0.
        let already_converged = packs.iter().enumerate().any(|(idx, pk)| {
            if !pk.is_star {
                return false;
            }
            let sc = &prev_scores[idx];
            let s = match (tier, sc.master.as_ref()) {
                (Tier::Pro | Tier::Ultra, Some(m)) => m,
                _ => &sc.live,
            };
            let meets_target_tier = UattTierSummary::from_domains(
                tier,
                s.domains.clone(),
                s.phase_coherence,
                s.env_repeat_db,
                cfg.is_stereo,
                false,
            )
            .meets_reference_profile;
            let cross_mode_ok = match (tier, sc.master.as_ref()) {
                (Tier::Pro, Some(m)) => is_uatt_pair_monotone(&sc.live, m),
                _ => true,
            };
            meets_target_tier && cross_mode_ok && s.domains.phase_lock_db <= cfg.converged_score_db
        });

        if already_converged || star_stem.is_none() {
            zero_init_additive_tier(model, tier);
            enforce_lower_tier_lock(model, &locked_snapshot, prev_tier);
            *model.control_bus = saved_cb;
            if let Some(next_sc) = evaluate_all_stems_for_tier(model, tier, meta, &packs, cfg) {
                prev_scores = next_sc;
            }
            continue;
        }

        let star = star_stem.expect("checked Some");
        let n_star = if cfg.max_eval_frames > 0 {
            star.aligned_len().min(cfg.max_eval_frames)
        } else {
            star.aligned_len()
        };
        let dl = &star.dry_l[..n_star];
        let dr = if cfg.is_stereo {
            &star.dry_r[..n_star]
        } else {
            dl
        };
        let tl = &star.target_l[..n_star];
        let tr = if cfg.is_stereo {
            &star.target_r[..n_star]
        } else {
            tl
        };
        let w = cfg.warmup_frames.min(n_star / 4);

        // Candidate upper-tier boost: seed new strips on StarCenter residual ERB peaks and solve
        // mode-matched VarPro readout (Live 2x on Full; Master 4x on Pro/Ultra when sr <= 96 kHz).
        let mut cand = locked_snapshot.clone();
        zero_init_additive_tier(&mut cand, tier);
        let prev_fwd = eval_v5_model_forward(
            &locked_snapshot,
            dl,
            dr,
            &SonaV5EvalConfig {
                tier: prev_tier,
                sample_rate_hz: cfg.sample_rate_hz,
                oversample_factor: cfg.oversample_factor,
                ..SonaV5EvalConfig::default()
            },
        )?;
        let res_l: Vec<f64> = tl
            .iter()
            .zip(&prev_fwd.out_l)
            .map(|(&t, &y)| t - y)
            .collect();
        let res_r: Vec<f64> = tr
            .iter()
            .zip(&prev_fwd.out_r)
            .map(|(&t, &y)| t - y)
            .collect();
        let peaks = find_top_erb_residual_peaks(&res_l[w..], &res_r[w..], cfg.sample_rate_hz, 4);

        let new_strips = tier_new_strip_range(tier);
        let unlock_col = crate::solver::varpro::tier_basis_dim(prev_tier);
        for s_idx in new_strips.clone() {
            if s_idx >= SONA_V5_MAX_STRIPS {
                continue;
            }
            set_strip_unity_passthrough(&mut cand.strips[s_idx]);
            seed_strip_staggered_m_and_d(&mut cand.strips[s_idx]);
            cand.strips[s_idx].w_in_mid = [0.5, 0.35, 0.25, 0.2];
            if cfg.is_stereo {
                cand.strips[s_idx].w_in_side = [0.25, -0.2, 0.15, -0.1];
            }
            for l in 0..4 {
                let f_hz = peaks
                    .get(l)
                    .copied()
                    .unwrap_or(200.0 * 2.5_f64.powi(l as i32))
                    .clamp(60.0, 14_000.0);
                cand.strips[s_idx].stages_l[4].log2_fc_hz[l] = f_hz.log2();
                cand.strips[s_idx].stages_l[5].log2_fc_hz[l] = (f_hz * 1.15).min(16_000.0).log2();
            }
            cand.strips[s_idx].w_ro_lr = [[0.0; 28]; 2];
        }

        let eval_cfg = SonaV5EvalConfig {
            tier,
            sample_rate_hz: cfg.sample_rate_hz,
            oversample_factor: cfg.oversample_factor,
            ..SonaV5EvalConfig::default()
        };
        let solved_ok = if matches!(tier, Tier::Pro | Tier::Ultra)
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
                    ridge_rel: cfg.ridge_rel,
                    mean_gamma_phase_sq: 0.95,
                    alternating_rounds: 1,
                    gauss_seidel_polish: true,
                    unlock_from_col: unlock_col,
                    lock_g_di_zero: false,
                };
                solve_alternating_monic_varpro(
                    &mut cand,
                    &phi_m4,
                    crate::solver::model::StereoTrainingPairs {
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
                ridge_rel: cfg.ridge_rel,
                mean_gamma_phase_sq: 0.95,
                alternating_rounds: 1,
                gauss_seidel_polish: true,
                unlock_from_col: unlock_col,
                lock_g_di_zero: false,
            };
            solve_alternating_monic_varpro(
                &mut cand,
                &phi,
                crate::solver::model::StereoTrainingPairs {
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

        if solved_ok {
            enforce_lower_tier_lock(&mut cand, &locked_snapshot, prev_tier);
            *cand.control_bus = saved_cb;
            let _ = snap_tier_to_exact_wire(&mut cand, tier);
            enforce_lower_tier_lock(&mut cand, &locked_snapshot, prev_tier);
            *cand.control_bus = saved_cb;

            if let Some(cand_scores) = evaluate_all_stems_for_tier(&cand, tier, meta, &packs, cfg)
                && all_stems_monotone_and_non_regressing(
                    &prev_scores,
                    &cand_scores,
                    tier,
                    cfg.is_stereo,
                )
            {
                let star_improved = packs
                    .iter()
                    .enumerate()
                    .find(|(_, pk)| pk.is_star)
                    .is_none_or(|(idx, _)| {
                        let (p_s, c_s) = match (
                            tier,
                            prev_scores[idx].master.as_ref(),
                            cand_scores[idx].master.as_ref(),
                        ) {
                            (Tier::Pro | Tier::Ultra, Some(pm), Some(cm)) => (pm, cm),
                            _ => (&prev_scores[idx].live, &cand_scores[idx].live),
                        };
                        let p_ref = UattTierSummary::from_domains(
                            tier,
                            p_s.domains.clone(),
                            p_s.phase_coherence,
                            p_s.env_repeat_db,
                            cfg.is_stereo,
                            false,
                        )
                        .meets_reference_profile;
                        let c_ref = UattTierSummary::from_domains(
                            tier,
                            c_s.domains.clone(),
                            c_s.phase_coherence,
                            c_s.env_repeat_db,
                            cfg.is_stereo,
                            false,
                        )
                        .meets_reference_profile;
                        let p_sc = p_s.composite_score(cfg.is_stereo, false);
                        let c_sc = c_s.composite_score(cfg.is_stereo, false);
                        (c_ref && !p_ref) || c_sc < p_sc - 0.01
                    });
                if star_improved {
                    *model = cand;
                    prev_scores = cand_scores;
                    decisions[d_idx].accepted_boost = true;
                    continue;
                }
            }
        }

        // Fallback: exact `0-ULP` `W_ro,t = 0` additive pass-through guaranteeing zero regression.
        *model = locked_snapshot;
        zero_init_additive_tier(model, tier);
        *model.control_bus = saved_cb;
        if let Some(next_sc) = evaluate_all_stems_for_tier(model, tier, meta, &packs, cfg) {
            prev_scores = next_sc;
        }
    }

    Ok(AfarsTierBoostReport { decisions })
}

#[cfg(test)]
mod tests {
    use core::f64::consts::TAU;

    use super::*;

    #[test]
    fn test_afars_tier_boost_preserves_0ulp_passthrough_on_converged_model() {
        let sr = 48_000.0;
        let n = 4_096;
        let dry: Vec<f64> = (0..n)
            .map(|i| {
                let t = (i as f64) / sr;
                0.3 * (TAU * 260.0 * t).sin() + 0.2 * (TAU * 1_240.0 * t).cos()
            })
            .collect();

        let mut model = SonaV5ModelF64::new(sr);
        model.oversample_factor = 2;
        model.strips[0].w_in_mid = [0.6, 0.4, 0.3, 0.2];
        model.strips[0].w_ro_lr[0][16] = 0.7;
        model.strips[0].w_ro_lr[1][16] = 0.7;

        let bin = encode_v5_model_to_dnam_bin(&model, Tier::Lite).unwrap();
        let view = DnamBinView::parse(&bin).unwrap();
        let meta = AfarsControlMeta::default();
        let spec = VmSettingSpec {
            tier: Tier::Lite,
            sample_rate_hz: sr,
            master_mode: false,
            meta: &meta,
            switch_opts: &[0; 16],
            u_norm: &[0.0; 16],
        };
        let (tl, tr, _) = eval_vm_at_setting(&view, &spec, &dry, &dry).unwrap();

        let stems = [AfarsControlStem {
            stem_index: 0,
            is_star_center: true,
            is_sweep: false,
            enabled: true,
            stem_weight: 1.0,
            switch_opts: [0; 16],
            u_norm: [0.0; 16],
            dry_l: &dry,
            dry_r: &dry,
            target_l: &tl,
            target_r: &tr,
            sweep_windows: &[],
            freeze_hold_window: None,
        }];

        let report = boost_afars_upper_tiers_monotone(
            &mut model,
            &stems,
            &meta,
            &AfarsTierBoostConfig {
                is_stereo: false,
                ..AfarsTierBoostConfig::default()
            },
        )
        .unwrap();
        // Already converged at Lite -> all 3 upper tiers keep exact 0-ULP W_ro = 0 pass-through.
        for dec in &report.decisions {
            assert!(!dec.accepted_boost);
        }
        for s in 1..SONA_V5_MAX_STRIPS {
            assert!(model.strips[s].w_ro_lr.iter().flatten().all(|&v| v == 0.0));
        }
    }
}
