//! Saddle-breaking series `5x5` `Dynamic-VarPro` seeder for `SONA v5.0` Atom `D_0..D_3`
//! (`UnifiedLogKneeVca`), breaking the `vca_slope = 0` (`dg_de = 0`) saddle point across
//! `[1.5, 12, 60, 250] ms` series timescales while strictly preserving
//! `stagger_d::seed_staggered_dynamic_stage` and enforcing the 4-point stationary multisine
//! false-positive guard (`ADR-0030`, `ref[train.pipeline.backbone-trajectory-opt]`,
//! `ref[dsp.op-n.core.matryoshka-blocks]`).

mod gate;

use dnam_kernels::{LOG_VCA_MAX_ENV, LOG_VCA_MIN_C_KNEE};
use dnam_vm::Tier;

use crate::error::TrainError;
use crate::linalg::cholesky::solve_uplo_u_cholesky;
use crate::perceptual::loss::build_dry_guide_signal;
use crate::perceptual::uatt::UattEvaluator;
use crate::solver::eval::{SonaV5EvalConfig, eval_v5_model_forward};
use crate::solver::model::{SonaV5ModelF64, SonaV5StripF64, StereoTrainingPairs};
use crate::wide_gram::{uplo_u_index, uplo_u_packed_len};

use super::harmonic_s::{HarmonicVarProConfig, HarmonicVarProLaneSeed, seed_strip_harmonic_varpro};
use super::stagger_d::{STAGGERED_D_DEFAULT_KNEE, STAGGERED_D_TAU_SECONDS};

pub use gate::evaluate_dynamic_varpro_gate;
pub(in crate::solver::booster) use gate::stimulus_has_dynamic_level_spread;

use gate::{
    RmsWindowFrames, estimate_stereo_link, extract_10ms_rms_frames, filter_l0_subband_lane,
    l0_is_subband_split, quantile_sorted, trace_envelope_at_centers,
};

/// Series ballistic timescales `[1.5, 12, 60, 250] ms` mapped across cells `D_0 -> D_1 -> D_2 -> D_3`.
pub const DYNAMIC_VARPRO_SERIES_TAU_S: [f64; 4] = STAGGERED_D_TAU_SECONDS;

/// Mild intra-cell lane stagger `[0.80, 0.95, 1.05, 1.25] * tau_c` keeping all 4 lanes active and
/// linearly independent inside each series `D_c` cell.
pub const DYNAMIC_VARPRO_INTRA_CELL_STAGGER: [f64; 4] = [0.80, 0.95, 1.05, 1.25];

/// Envelope quantiles `[15%, 30%, 45%, 60%]` initializing `vca_theta_lin` across `D_0..D_3`.
pub const DYNAMIC_VARPRO_THETA_QUANTILES: [f64; 4] = [0.15, 0.30, 0.45, 0.60];

/// Small step-0 `vca_slope` saddle-breaker magnitude (`±0.05`) retained whenever genuine dynamics
/// are confirmed even if raw `Lite` `UattScore` awaits readout refit, ensuring `dg_de != 0`.
pub const DYNAMIC_VARPRO_SADDLE_BREAKER_SLOPE: f64 = 0.05;

/// Active-quantile margin (`0.05` octaves) guaranteeing `log2(e_{p90} - theta + c_knee) - l_scale >= 0.05`.
pub const DYNAMIC_VARPRO_ACTIVE_QUANTILE_MARGIN_OCT: f64 = 0.05;

/// Downward-gate peak boost ceiling (`0.25` octaves = `+1.505 dB`) enforced via `b_c <= 0.25 + s_c * psi_95`.
pub const DYNAMIC_VARPRO_GATE_MAX_PEAK_OCT: f64 = 0.25;

/// Minimum confirmed multi-level gain shift or attack/release hysteresis in dB (`>= 1.0 dB`).
pub const DYNAMIC_VARPRO_MIN_GAIN_SHIFT_DB: f64 = 1.0;

const _: () = {
    assert!(DYNAMIC_VARPRO_INTRA_CELL_STAGGER[0] < DYNAMIC_VARPRO_INTRA_CELL_STAGGER[1]);
    assert!(DYNAMIC_VARPRO_INTRA_CELL_STAGGER[1] < DYNAMIC_VARPRO_INTRA_CELL_STAGGER[2]);
    assert!(DYNAMIC_VARPRO_INTRA_CELL_STAGGER[2] < DYNAMIC_VARPRO_INTRA_CELL_STAGGER[3]);
    assert!(
        DYNAMIC_VARPRO_SADDLE_BREAKER_SLOPE > 0.0 && DYNAMIC_VARPRO_SADDLE_BREAKER_SLOPE <= 0.2
    );
    assert!(DYNAMIC_VARPRO_ACTIVE_QUANTILE_MARGIN_OCT == 0.05);
    assert!(DYNAMIC_VARPRO_GATE_MAX_PEAK_OCT == 0.25);
};

/// Configuration and 4-point gating flags for series `5x5` `Dynamic-VarPro`.
#[derive(Clone, Copy, Debug)]
pub struct DynamicVarProConfig {
    /// Host `1x` sample rate in Hz (`48_000.0` canonical).
    pub sample_rate_hz: f64,
    /// Core oversampling factor (`1` or `2`; `2` at Live `2x`).
    pub oversample_factor: u16,
    /// Leading warmup host frames excluded from statistics (`64` default).
    pub warmup_frames: usize,
    /// `true` for stereo models (`false` skips `stereo_link` correlation check).
    pub is_stereo: bool,
    /// Upstream probe indicator that nonlinear dynamics are present (`true` to allow gating).
    pub has_active_dynamics: bool,
    /// Explicit lock forbidding dynamics activation on pure LTI / static models (`false` default).
    pub lock_dynamics_dormant: bool,
}

impl Default for DynamicVarProConfig {
    fn default() -> Self {
        Self {
            sample_rate_hz: 48_000.0,
            oversample_factor: 1,
            warmup_frames: 64,
            is_stereo: false,
            has_active_dynamics: true,
            lock_dynamics_dormant: false,
        }
    }
}

/// Diagnostic summary returned by the 4-point stationary multisine false-positive guard.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DynamicGateDiagnostics {
    /// `true` iff all 4 guard conditions passed and `Dynamic-VarPro` may arm `Atom D`.
    pub enabled: bool,
    /// `true` when window `< 250 ms` lacked `>= 6 dB` block-power excursion.
    pub suppressed_short_window: bool,
    /// Input `p90 - p10` level spread across `10 ms` RMS frames (dB).
    pub input_spread_db: f64,
    /// Median empirical gain shift between upper (`>= p75`) and lower (`<= p25`) input quartiles (dB).
    pub level_gain_shift_db: f64,
    /// Median empirical gain difference between rising and falling mid-level envelopes (dB).
    pub hysteresis_db: f64,
}

/// Result of `5x5` `Dynamic-VarPro` seeding (including `Harmonic-VarPro` ordering diagnostics).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DynamicVarProResult {
    /// Gate evaluation diagnostics (stationary multisine false-positive guard).
    pub gate: DynamicGateDiagnostics,
    /// `true` when `L_0` split subbands (`max_fc / min_fc > 2.0`) triggered per-lane `5x5` solves.
    pub used_subband_mode: bool,
    /// `true` when full `5x5` `Dynamic-VarPro` improved `Lite` `UattScore` (or direct strip solve).
    pub accepted_full_seed: bool,
    /// `true` when `±0.05` `vca_slope` saddle-breaker was retained after `UattScore` tie/fallback.
    pub retained_saddle_breaker: bool,
    /// Detected `stereo_link` coupling in `[0.0, 1.0]` (`0.0` dual-mono, `1.0` stereo-linked).
    pub stereo_link: f64,
    /// Solved per-cell `vca_slope` across `D_0..D_3` (lane `0` summary in subband mode).
    pub cell_slopes: [f64; 4],
    /// Solved per-cell `vca_b_makeup` across `D_0..D_3` (lane `0` summary in subband mode).
    pub cell_makeups: [f64; 4],
}

/// Combined result of running `Harmonic-VarPro` (`Atom S`) strictly before `Dynamic-VarPro` (`Atom D`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct HarmonicThenDynamicSeedResult {
    /// Per-lane `Harmonic-VarPro` (`ShapeS`) seeding results on `S_0`.
    pub harmonic_s0: [HarmonicVarProLaneSeed; 4],
    /// Series `5x5` `Dynamic-VarPro` (`Atom D_0..D_3`) seeding results.
    pub dynamic_d: DynamicVarProResult,
}

#[derive(Clone, Copy, Debug)]
struct SeriesCellVcaFit {
    theta: [f64; 4],
    c_knee: [f64; 4],
    l_scale: [f64; 4],
    slope: [f64; 4],
    b_makeup: [f64; 4],
    psi_95: [f64; 4],
    sse: f64,
}

/// Solves the `5x5` `uplo='U'` log2-envelope Cholesky system across series timescales
/// `D_0 -> D_1 -> D_2 -> D_3`, enforcing the active-quantile `l_scale` guard and downward-gate
/// peak-boost clamp (`b_c <= 0.25 + s_c * psi_95`).
fn solve_series_5x5_log_vca(
    env_sig: &[f64],
    frames: &RmsWindowFrames,
    sr: f64,
) -> Option<SeriesCellVcaFit> {
    let m = frames.centers.len();
    if m < 6 {
        return None;
    }

    let mut theta = [0.0_f64; 4];
    let mut c_knee = [STAGGERED_D_DEFAULT_KNEE; 4];
    let mut l_scale = [0.0_f64; 4];
    let mut psi = [
        vec![0.0_f64; m],
        vec![0.0_f64; m],
        vec![0.0_f64; m],
        vec![0.0_f64; m],
    ];
    let mut psi_95 = [0.0_f64; 4];
    let min_ck = f64::from(LOG_VCA_MIN_C_KNEE);
    let max_env = f64::from(LOG_VCA_MAX_ENV);

    for c in 0..4 {
        let e_win =
            trace_envelope_at_centers(env_sig, sr, DYNAMIC_VARPRO_SERIES_TAU_S[c], &frames.centers);
        let mut sorted = e_win.clone();
        sorted.sort_by(f64::total_cmp);
        let th = quantile_sorted(&sorted, DYNAMIC_VARPRO_THETA_QUANTILES[c]).clamp(0.0, max_env);
        let e_p90 = quantile_sorted(&sorted, 0.90).clamp(0.0, max_env);
        let ck = (0.15 * e_p90).clamp(min_ck, STAGGERED_D_DEFAULT_KNEE);
        let max_ls =
            ((e_p90 - th).max(0.0) + ck).log2() - DYNAMIC_VARPRO_ACTIVE_QUANTILE_MARGIN_OCT;
        let ls = ck.log2().min(max_ls).clamp(-16.0, 16.0);
        theta[c] = th;
        c_knee[c] = ck;
        l_scale[c] = ls;

        for i in 0..m {
            let ex = (e_win[i] - th).max(0.0) + ck;
            psi[c][i] = (ex.log2() - ls).max(0.0);
        }
        let mut p_sort = psi[c].clone();
        p_sort.sort_by(f64::total_cmp);
        psi_95[c] = quantile_sorted(&p_sort, 0.95);
    }

    let mut gram = vec![0.0_f64; uplo_u_packed_len(5)];
    let mut rhs = [0.0_f64; 5];
    for i in 0..m {
        let row = [1.0, -psi[0][i], -psi[1][i], -psi[2][i], -psi[3][i]];
        let y = frames.dg_oct[i];
        for c in 0..5 {
            rhs[c] += row[c] * y;
            let off = uplo_u_index(0, c);
            for r in 0..=c {
                gram[off + r] += row[r] * row[c];
            }
        }
    }
    let mut dmax = 0.0_f64;
    for c in 0..5 {
        dmax = dmax.max(gram[uplo_u_index(c, c)]);
    }
    let slope_ridge = (dmax * 1.0e-3).max(1.0e-6);
    for c in 1..5 {
        let idx = uplo_u_index(c, c);
        gram[idx] += slope_ridge;
    }
    let sol = solve_uplo_u_cholesky(&gram, &rhs, 1.0e-10).ok()?;

    let b_tot = sol[0].clamp(-16.0, 12.0);
    let mut slope = [0.0_f64; 4];
    let mut b_makeup = [0.0_f64; 4];
    for c in 0..4 {
        let sc = sol[c + 1].clamp(-3.0, 3.0);
        let mut bc = b_tot * 0.25;
        if sc < 0.0 {
            let max_gate_b = DYNAMIC_VARPRO_GATE_MAX_PEAK_OCT + sc * psi_95[c];
            bc = bc.min(max_gate_b);
        }
        slope[c] = sc;
        b_makeup[c] = bc.clamp(-5.0, 4.0);
    }

    let mut sse = 0.0_f64;
    for i in 0..m {
        let mut pred = 0.0_f64;
        for c in 0..4 {
            pred += (b_makeup[c] - slope[c] * psi[c][i]).clamp(-5.0, 4.0);
        }
        let err = pred - frames.dg_oct[i];
        sse += err * err;
    }

    Some(SeriesCellVcaFit {
        theta,
        c_knee,
        l_scale,
        slope,
        b_makeup,
        psi_95,
        sse,
    })
}

fn write_cell_lane_fit(
    strip: &mut SonaV5StripF64,
    lane: usize,
    fit: &SeriesCellVcaFit,
    stereo_link: f64,
    saddle_breaker_only: bool,
) {
    let dom_sign = if fit.slope.iter().sum::<f64>() < 0.0 {
        -1.0
    } else {
        1.0
    };
    for c in 0..4 {
        let tau_cl = DYNAMIC_VARPRO_SERIES_TAU_S[c] * DYNAMIC_VARPRO_INTRA_CELL_STAGGER[lane];
        let rate = 1.0 / tau_cl;
        let ds = &mut strip.stages_d[c];
        ds.tau_atk_inv_hz[lane] = rate;
        ds.tau_rel_inv_hz[lane] = rate;
        ds.beta_signed[lane] = 0.0;
        ds.beta_rect[lane] = 1.0;
        ds.stereo_link[lane] = stereo_link;
        ds.vca_theta_lin[lane] = fit.theta[c];
        ds.vca_c_knee[lane] = fit.c_knee[c];
        ds.vca_l_scale[lane] = fit.l_scale[c];
        if saddle_breaker_only {
            let s_sb = dom_sign * DYNAMIC_VARPRO_SADDLE_BREAKER_SLOPE;
            ds.vca_slope[lane] = s_sb;
            ds.vca_b_makeup[lane] = if s_sb < 0.0 {
                (DYNAMIC_VARPRO_GATE_MAX_PEAK_OCT + s_sb * fit.psi_95[c]).min(0.0)
            } else {
                0.0
            };
        } else {
            ds.vca_slope[lane] = fit.slope[c];
            ds.vca_b_makeup[lane] = fit.b_makeup[c];
        }
    }
}

/// Runs series `5x5` `Dynamic-VarPro` on `strip.stages_d[0..4]` (mapping `[1.5, 12, 60, 250] ms`
/// across cells `D_0..D_3`, or per `L_0` subband lane when `max_fc / min_fc > 2.0`), strictly gated
/// by the 4-point stationary multisine false-positive guard.
pub fn seed_strip_dynamic_varpro(
    strip: &mut SonaV5StripF64,
    dry_l: &[f64],
    dry_r: &[f64],
    target_l: &[f64],
    target_r: &[f64],
    cfg: &DynamicVarProConfig,
) -> DynamicVarProResult {
    let mut res = DynamicVarProResult {
        gate: evaluate_dynamic_varpro_gate(dry_l, dry_r, target_l, target_r, cfg),
        ..DynamicVarProResult::default()
    };
    if !res.gate.enabled {
        return res;
    }

    let n = dry_l
        .len()
        .min(dry_r.len())
        .min(target_l.len())
        .min(target_r.len());
    let sr = cfg.sample_rate_hz.max(8_000.0);
    let stereo_link = if cfg.is_stereo {
        estimate_stereo_link(dry_l, dry_r, target_l, target_r, sr, cfg.warmup_frames)
    } else {
        0.0
    };
    res.stereo_link = stereo_link;

    let dry_g = build_dry_guide_signal(&dry_l[..n], &dry_r[..n], !cfg.is_stereo);
    let tgt_g = build_dry_guide_signal(&target_l[..n], &target_r[..n], !cfg.is_stereo);
    let subband = l0_is_subband_split(&strip.stages_l[0]);
    res.used_subband_mode = subband;

    if subband {
        let l0 = strip.stages_l[0];
        let mut any_fit = false;
        for lane in 0..4 {
            let dl_sub = filter_l0_subband_lane(&l0, lane, &dry_g, sr);
            let tl_sub = filter_l0_subband_lane(&l0, lane, &tgt_g, sr);
            let frames = extract_10ms_rms_frames(&dl_sub, &tl_sub, sr, cfg.warmup_frames);
            if let Some(fit) = solve_series_5x5_log_vca(&dl_sub, &frames, sr) {
                write_cell_lane_fit(strip, lane, &fit, stereo_link, false);
                if lane == 0 {
                    res.cell_slopes = fit.slope;
                    res.cell_makeups = fit.b_makeup;
                }
                any_fit = true;
            }
        }
        res.accepted_full_seed = any_fit;
    } else {
        let frames = extract_10ms_rms_frames(&dry_g, &tgt_g, sr, cfg.warmup_frames);
        if let Some(fit) = solve_series_5x5_log_vca(&dry_g, &frames, sr) {
            for lane in 0..4 {
                write_cell_lane_fit(strip, lane, &fit, stereo_link, false);
            }
            res.cell_slopes = fit.slope;
            res.cell_makeups = fit.b_makeup;
            res.accepted_full_seed = true;
        }
    }
    res
}

/// Runs `4x4` `Harmonic-VarPro` (`Atom S`) **strictly before** series `5x5` `Dynamic-VarPro`
/// (`Atom D`) on `model.strips[0]` (`Tier::Lite`), gating full `Dynamic-VarPro` acceptance on
/// `Lite` `UattScore` improvement and retaining a signed `±0.05` `vca_slope` saddle-breaker when
/// genuine dynamics are confirmed (`ADR-0030`, Safeguards #1 and #2).
pub fn seed_model_harmonic_then_dynamic_varpro(
    model: &mut SonaV5ModelF64,
    dry_l: &[f64],
    dry_r: &[f64],
    target_l: &[f64],
    target_r: &[f64],
    dyn_cfg: &DynamicVarProConfig,
) -> Result<HarmonicThenDynamicSeedResult, TrainError> {
    let n = dry_l
        .len()
        .min(dry_r.len())
        .min(target_l.len())
        .min(target_r.len());
    let sr = dyn_cfg.sample_rate_hz.max(8_000.0);
    let os = dyn_cfg.oversample_factor.max(1);

    let harm_cfg = HarmonicVarProConfig {
        sample_rate_core_hz: sr * f64::from(os),
        warmup_frames: dyn_cfg.warmup_frames,
        master_4x_box2: os >= 4,
        ridge_rel: 1.0e-8,
    };
    let harmonic_s0 = seed_strip_harmonic_varpro(
        &mut model.strips[0],
        0,
        StereoTrainingPairs {
            in_l: &dry_l[..n],
            in_r: &dry_r[..n],
            target_l: &target_l[..n],
            target_r: &target_r[..n],
        },
        &harm_cfg,
    );

    let gate = evaluate_dynamic_varpro_gate(dry_l, dry_r, target_l, target_r, dyn_cfg);
    if !gate.enabled {
        return Ok(HarmonicThenDynamicSeedResult {
            harmonic_s0,
            dynamic_d: DynamicVarProResult {
                gate,
                ..DynamicVarProResult::default()
            },
        });
    }

    let eval_cfg = SonaV5EvalConfig {
        tier: Tier::Lite,
        sample_rate_hz: sr,
        oversample_factor: os,
        ..SonaV5EvalConfig::default()
    };
    let dry_guide = build_dry_guide_signal(&dry_l[..n], &dry_r[..n], !dyn_cfg.is_stereo);
    let uatt = UattEvaluator::new(
        &dry_guide,
        &target_l[..n],
        &target_r[..n],
        sr,
        0.0,
        dyn_cfg.is_stereo,
    )?;
    let fwd_base = eval_v5_model_forward(model, &dry_l[..n], &dry_r[..n], &eval_cfg)?;
    let base_score = uatt
        .evaluate(Tier::Lite, &fwd_base.out_l, &fwd_base.out_r, false)?
        .composite_score(dyn_cfg.is_stereo, false);

    let mut cand = model.clone();
    let mut dyn_res = seed_strip_dynamic_varpro(
        &mut cand.strips[0],
        dry_l,
        dry_r,
        target_l,
        target_r,
        dyn_cfg,
    );
    if !dyn_res.accepted_full_seed {
        return Ok(HarmonicThenDynamicSeedResult {
            harmonic_s0,
            dynamic_d: dyn_res,
        });
    }

    let fwd_cand = eval_v5_model_forward(&cand, &dry_l[..n], &dry_r[..n], &eval_cfg)?;
    let cand_score = uatt
        .evaluate(Tier::Lite, &fwd_cand.out_l, &fwd_cand.out_r, false)?
        .composite_score(dyn_cfg.is_stereo, false);

    if cand_score <= base_score {
        *model = cand;
    } else {
        let dom_sign = if dyn_res.cell_slopes.iter().sum::<f64>() < 0.0 {
            -1.0
        } else {
            1.0
        };
        let s_sb = dom_sign * DYNAMIC_VARPRO_SADDLE_BREAKER_SLOPE;
        for c in 0..4 {
            model.strips[0].stages_d[c] = cand.strips[0].stages_d[c];
            for l in 0..4 {
                model.strips[0].stages_d[c].vca_slope[l] = s_sb;
                model.strips[0].stages_d[c].vca_b_makeup[l] = if s_sb < 0.0 {
                    cand.strips[0].stages_d[c].vca_b_makeup[l].min(0.0)
                } else {
                    0.0
                };
            }
            dyn_res.cell_slopes[c] = s_sb;
            dyn_res.cell_makeups[c] = model.strips[0].stages_d[c].vca_b_makeup[0];
        }
        dyn_res.accepted_full_seed = false;
        dyn_res.retained_saddle_breaker = true;
    }

    Ok(HarmonicThenDynamicSeedResult {
        harmonic_s0,
        dynamic_d: dyn_res,
    })
}

#[cfg(test)]
mod tests {
    use core::f64::consts::TAU;

    use crate::solver::booster::set_strip_unity_passthrough;

    use super::*;

    fn burst_signal(n: usize, sr: f64) -> Vec<f64> {
        (0..n)
            .map(|i| {
                let t = (i as f64) / sr;
                let amp = if (i / 4_000) % 2 == 0 { 0.85 } else { 0.06 };
                amp * (0.7 * (TAU * 220.0 * t).sin() + 0.3 * (TAU * 580.0 * t + 0.5).sin())
            })
            .collect()
    }

    #[test]
    fn test_dynamic_varpro_breaks_vca_saddle_on_compressor_and_clamps_downward_gate_boost() {
        let sr = 48_000.0;
        let n = 16_000_usize;
        let dry = burst_signal(n, sr);

        let alpha = (-1.0 / (0.012 * sr)).exp();
        let mut env = 0.0_f64;
        let tgt_comp: Vec<f64> = dry
            .iter()
            .map(|&u| {
                env = alpha * env + (1.0 - alpha) * u.abs();
                let ex = (env - 0.10).max(0.0) + 0.0625;
                let psi = (ex.log2() - 0.0625_f64.log2()).max(0.0);
                u * 2.0_f64.powf((-0.65 * psi).clamp(-5.0, 4.0))
            })
            .collect();

        let cfg = DynamicVarProConfig {
            sample_rate_hz: sr,
            oversample_factor: 1,
            warmup_frames: 64,
            is_stereo: false,
            has_active_dynamics: true,
            lock_dynamics_dormant: false,
        };
        let mut model = SonaV5ModelF64::new(sr);
        model.oversample_factor = 1;
        set_strip_unity_passthrough(&mut model.strips[0]);
        let res = seed_model_harmonic_then_dynamic_varpro(
            &mut model, &dry, &dry, &tgt_comp, &tgt_comp, &cfg,
        )
        .unwrap();
        assert!(res.dynamic_d.gate.enabled);
        assert!(res.dynamic_d.cell_slopes.iter().sum::<f64>() > 0.1);
        let mut any_nonzero_dg_de = false;
        for c in 0..4 {
            let ds = &model.strips[0].stages_d[c];
            for l in 0..4 {
                assert!(ds.tau_atk_inv_hz[l] > 0.0 && ds.tau_rel_inv_hz[l] > 0.0);
                let e_probe = ds.vca_theta_lin[l] + 0.45;
                let oct = ((e_probe - ds.vca_theta_lin[l]).max(0.0) + ds.vca_c_knee[l]).log2()
                    - ds.vca_l_scale[l];
                if oct > 0.0 && ds.vca_slope[l].abs() > 1.0e-3 {
                    any_nonzero_dg_de = true;
                }
            }
        }
        assert!(any_nonzero_dg_de);

        env = 0.0;
        let tgt_gate: Vec<f64> = dry
            .iter()
            .map(|&u| {
                env = alpha * env + (1.0 - alpha) * u.abs();
                let gain = if env < 0.12 { 0.15 } else { 1.0 };
                u * gain
            })
            .collect();
        let mut strip_g = SonaV5StripF64::identity();
        let res_g = seed_strip_dynamic_varpro(&mut strip_g, &dry, &dry, &tgt_gate, &tgt_gate, &cfg);
        assert!(res_g.gate.enabled);
        assert!(res_g.cell_slopes.iter().sum::<f64>() < -0.1);
        let frames_g = extract_10ms_rms_frames(&dry, &tgt_gate, sr, 64);
        for c in 0..4 {
            let ds = &strip_g.stages_d[c];
            if ds.vca_slope[0] < 0.0 {
                let mut e_win = trace_envelope_at_centers(
                    &dry,
                    sr,
                    DYNAMIC_VARPRO_SERIES_TAU_S[c],
                    &frames_g.centers,
                );
                e_win.sort_by(f64::total_cmp);
                let e_95 = quantile_sorted(&e_win, 0.95);
                let psi_95 = (((e_95 - ds.vca_theta_lin[0]).max(0.0) + ds.vca_c_knee[0]).log2()
                    - ds.vca_l_scale[0])
                    .max(0.0);
                let log2_g = ds.vca_b_makeup[0] - ds.vca_slope[0] * psi_95;
                assert!(
                    log2_g <= DYNAMIC_VARPRO_GATE_MAX_PEAK_OCT + 1.0e-9,
                    "downward gate cell {c} p95 gain exceeded +1.5 dB clamp: {log2_g:.4} oct"
                );
            }
        }
    }

    #[test]
    fn test_dynamic_varpro_rejects_stationary_multisine_and_detects_stereo_link_and_subbands() {
        let sr = 48_000.0;
        let n = 16_000_usize;
        let r1: Vec<f64> = (0..n)
            .map(|i| {
                let t = (i as f64) / sr;
                let mut s = 0.0;
                for k in [1_u32, 3, 5, 7, 11, 17, 29, 47] {
                    let f = f64::from(k) * 43.0;
                    s += 0.12 * (TAU * f * t + f64::from(k) * 0.7).sin();
                }
                s
            })
            .collect();
        let r1_clip: Vec<f64> = r1.iter().map(|&u| (2.5 * u).tanh()).collect();
        let cfg = DynamicVarProConfig {
            sample_rate_hz: sr,
            has_active_dynamics: true,
            lock_dynamics_dormant: false,
            ..DynamicVarProConfig::default()
        };
        let gate_r1 = evaluate_dynamic_varpro_gate(&r1, &r1, &r1_clip, &r1_clip, &cfg);
        assert!(!gate_r1.enabled);

        let dry_l = burst_signal(n, sr);
        let dry_r: Vec<f64> = (0..n)
            .map(|i| {
                let t = (i as f64) / sr;
                let amp = if ((i + 2_000) / 4_000) % 2 == 0 {
                    0.85
                } else {
                    0.06
                };
                amp * (TAU * 310.0 * t).sin()
            })
            .collect();
        let alpha = (-1.0 / (0.015 * sr)).exp();
        let (mut e_bus, mut el, mut er) = (0.0_f64, 0.0_f64, 0.0_f64);
        let (mut tl_link, mut tr_link, mut tl_ind, mut tr_ind) =
            (vec![0.0; n], vec![0.0; n], vec![0.0; n], vec![0.0; n]);
        for i in 0..n {
            let det = 0.5 * (dry_l[i].abs() + dry_r[i].abs());
            e_bus = alpha * e_bus + (1.0 - alpha) * det;
            let g_bus = 1.0 / (1.0 + 4.0 * e_bus);
            tl_link[i] = dry_l[i] * g_bus;
            tr_link[i] = dry_r[i] * g_bus;

            el = alpha * el + (1.0 - alpha) * dry_l[i].abs();
            er = alpha * er + (1.0 - alpha) * dry_r[i].abs();
            tl_ind[i] = dry_l[i] / (1.0 + 4.0 * el);
            tr_ind[i] = dry_r[i] / (1.0 + 4.0 * er);
        }
        let link_bus = estimate_stereo_link(&dry_l, &dry_r, &tl_link, &tr_link, sr, 64);
        let link_ind = estimate_stereo_link(&dry_l, &dry_r, &tl_ind, &tr_ind, sr, 64);
        assert!(link_bus > 0.25 && link_ind < 0.05);

        let mut strip_sub = SonaV5StripF64::identity();
        strip_sub.stages_l[0].log2_fc_hz = [
            150.0_f64.log2(),
            600.0_f64.log2(),
            2_400.0_f64.log2(),
            8_000.0_f64.log2(),
        ];
        let res_sub =
            seed_strip_dynamic_varpro(&mut strip_sub, &dry_l, &dry_l, &tl_ind, &tl_ind, &cfg);
        assert!(res_sub.used_subband_mode && res_sub.accepted_full_seed);

        // Verify disabled gate and saddle-breaker fallback when full dynamic seed regresses UATT.
        let mut model_r1 = SonaV5ModelF64::new(sr);
        model_r1.oversample_factor = 1;
        let r1_res = seed_model_harmonic_then_dynamic_varpro(
            &mut model_r1,
            &r1,
            &r1,
            &r1_clip,
            &r1_clip,
            &cfg,
        )
        .unwrap();
        assert!(!r1_res.dynamic_d.gate.enabled && !r1_res.dynamic_d.accepted_full_seed);

        let mut strip_noop = SonaV5StripF64::identity();
        let noop_res =
            seed_strip_dynamic_varpro(&mut strip_noop, &r1, &r1, &r1_clip, &r1_clip, &cfg);
        assert!(!noop_res.gate.enabled);

        // Verify UATT rejection retains signed +/-0.05 saddle-breaker when base model already
        // matches target more closely than the closed-form 5x5 VCA approximation.
        let mut model_sb = SonaV5ModelF64::new(sr);
        model_sb.oversample_factor = 1;
        set_strip_unity_passthrough(&mut model_sb.strips[0]);
        let _ = seed_strip_dynamic_varpro(
            &mut model_sb.strips[0],
            &dry_l,
            &dry_l,
            &tl_ind,
            &tl_ind,
            &DynamicVarProConfig {
                oversample_factor: 1,
                ..cfg
            },
        );
        let exact_fwd = eval_v5_model_forward(
            &model_sb,
            &dry_l,
            &dry_l,
            &SonaV5EvalConfig {
                tier: Tier::Lite,
                sample_rate_hz: sr,
                oversample_factor: 1,
                ..SonaV5EvalConfig::default()
            },
        )
        .unwrap();
        let sb_res = seed_model_harmonic_then_dynamic_varpro(
            &mut model_sb,
            &dry_l,
            &dry_l,
            &exact_fwd.out_l,
            &exact_fwd.out_r,
            &DynamicVarProConfig {
                oversample_factor: 1,
                ..cfg
            },
        )
        .unwrap();
        assert!(sb_res.dynamic_d.gate.enabled && sb_res.dynamic_d.retained_saddle_breaker);
        assert!(!sb_res.dynamic_d.accepted_full_seed);

        let mut strip_sb = SonaV5StripF64::identity();
        let fit_neg = SeriesCellVcaFit {
            theta: [0.05; 4],
            c_knee: [0.02; 4],
            l_scale: [-4.0; 4],
            slope: [-0.25; 4],
            b_makeup: [-0.1; 4],
            psi_95: [1.5; 4],
            sse: 0.0,
        };
        let fit_pos = SeriesCellVcaFit {
            slope: [0.25; 4],
            ..fit_neg
        };
        write_cell_lane_fit(&mut strip_sb, 0, &fit_neg, 0.0, true);
        write_cell_lane_fit(&mut strip_sb, 1, &fit_pos, 0.0, true);
        assert!(strip_sb.stages_d[0].vca_slope[0] < 0.0 && strip_sb.stages_d[0].vca_slope[1] > 0.0);
    }
}
