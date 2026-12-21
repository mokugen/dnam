//! 4-point stationary multisine false-positive guard, `10 ms` (`2 ms` hop) windowed RMS
//! gain-trajectory extraction, `L_0` subband filter, and stereo-link detector for series `5x5`
//! `Dynamic-VarPro` (`ADR-0030`, `ref[train.pipeline.backbone-trajectory-opt]`,
//! `ref[dsp.op-n.core.matryoshka-blocks]`).

use core::f64::consts::PI;

use dnam_kernels::SOFT_RECT_EPS;

use crate::perceptual::loss::build_dry_guide_signal;
use crate::solver::model::StripLStageF64;

use super::{
    DYNAMIC_VARPRO_MIN_GAIN_SHIFT_DB, DynamicGateDiagnostics, DynamicVarProConfig,
    solve_series_5x5_log_vca,
};

/// Minimum input level spread (`p90 - p10 >= 4.0 dB`) required to distinguish stepped/burst
/// dynamics from stationary R1 multisine excitation.
const DYNAMIC_VARPRO_MIN_INPUT_SPREAD_DB: f64 = 4.0;
const SHORT_DYNAMIC_HORIZON_S: f64 = 0.25;
const MIN_DYNAMIC_BLOCK_POWER_RATIO: f64 = 4.0;
const SUBBAND_FC_RATIO_THRESHOLD: f64 = 2.0;

#[inline]
pub(super) fn smooth_full_wave_f64(u: f64) -> f64 {
    let eps = f64::from(SOFT_RECT_EPS);
    let ax = u.abs();
    if ax >= eps {
        return ax;
    }
    let up = (u + eps) / (2.0 * eps);
    let un = (-u + eps) / (2.0 * eps);
    eps * (up * up * up * (2.0 - up) + un * un * un * (2.0 - un))
}

#[inline]
pub(super) fn quantile_sorted(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx =
        ((q.clamp(0.0, 1.0) * ((sorted.len() - 1) as f64)).round() as usize).min(sorted.len() - 1);
    sorted[idx]
}

fn median_of_slice(vals: &[f64]) -> Option<f64> {
    if vals.is_empty() {
        return None;
    }
    let mut s = vals.to_vec();
    s.sort_by(f64::total_cmp);
    Some(quantile_sorted(&s, 0.5))
}

/// Evaluates whether a `< 250 ms` active window lacks `>= 4.0` (`6.02 dB`) short-time block-power
/// excursion, mirroring `tier_stage::should_suppress_unsettled_short_window_dynamics`.
#[must_use]
pub fn should_suppress_unsettled_short_window_dynamics(
    dry_guide: &[f64],
    warmup: usize,
    sample_rate_hz: f64,
) -> bool {
    let active_frames = dry_guide.len().saturating_sub(warmup);
    let min_settled = (SHORT_DYNAMIC_HORIZON_S * sample_rate_hz.max(8_000.0)).round() as usize;
    if active_frames >= min_settled {
        return false;
    }
    let start = warmup.min(dry_guide.len());
    let active = &dry_guide[start..];
    let block = ((0.005_333 * sample_rate_hz.max(8_000.0)).round() as usize).clamp(64, 512);
    if active.len() < block * 2 {
        return true;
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
    !(max_ms > 1.0e-18 && max_ms >= MIN_DYNAMIC_BLOCK_POWER_RATIO * min_ms.max(1.0e-18 * max_ms))
}

/// Active `10 ms` (`2 ms` hop) windowed RMS empirical log-gain trajectory.
pub(super) struct RmsWindowFrames {
    pub(super) centers: Vec<usize>,
    pub(super) dry_rms: Vec<f64>,
    pub(super) dg_oct: Vec<f64>,
    pub(super) u_db: Vec<f64>,
}

pub(super) fn extract_10ms_rms_frames(
    dry: &[f64],
    tgt: &[f64],
    sr: f64,
    warmup: usize,
) -> RmsWindowFrames {
    let n = dry.len().min(tgt.len());
    let win = ((0.010 * sr).round() as usize).clamp(32, 4_096);
    let hop = ((0.002 * sr).round() as usize).clamp(8, win / 2);
    let start = warmup.min(n);
    if n < start + win {
        return RmsWindowFrames {
            centers: Vec::new(),
            dry_rms: Vec::new(),
            dg_oct: Vec::new(),
            u_db: Vec::new(),
        };
    }

    let inv_w = 1.0 / (win as f64);
    let mut raw_c = Vec::new();
    let mut raw_d = Vec::new();
    let mut raw_t = Vec::new();
    let mut pos = start;
    while pos + win <= n {
        let mut sd = 0.0_f64;
        let mut st = 0.0_f64;
        for i in pos..pos + win {
            sd += dry[i] * dry[i];
            st += tgt[i] * tgt[i];
        }
        raw_c.push(pos + win / 2);
        raw_d.push((sd * inv_w).sqrt());
        raw_t.push((st * inv_w).sqrt());
        pos += hop;
    }
    let max_d = raw_d.iter().copied().fold(0.0_f64, f64::max);
    let max_t = raw_t.iter().copied().fold(0.0_f64, f64::max);
    let floor_d = max_d * 1.0e-4;
    let floor_t = max_t * 1.0e-6;

    let mut centers = Vec::with_capacity(raw_c.len());
    let mut dry_rms = Vec::with_capacity(raw_c.len());
    let mut dg_oct = Vec::with_capacity(raw_c.len());
    let mut u_db = Vec::with_capacity(raw_c.len());
    for i in 0..raw_c.len() {
        if raw_d[i] > floor_d && raw_t[i] > floor_t {
            centers.push(raw_c[i]);
            dry_rms.push(raw_d[i]);
            dg_oct.push((raw_t[i] / raw_d[i]).log2());
            u_db.push(20.0 * raw_d[i].log10());
        }
    }
    RmsWindowFrames {
        centers,
        dry_rms,
        dg_oct,
        u_db,
    }
}

/// Evaluates the 4-point stationary multisine false-positive guard before enabling `Dynamic-VarPro`.
#[must_use]
pub fn evaluate_dynamic_varpro_gate(
    dry_l: &[f64],
    dry_r: &[f64],
    target_l: &[f64],
    target_r: &[f64],
    cfg: &DynamicVarProConfig,
) -> DynamicGateDiagnostics {
    let mut diag = DynamicGateDiagnostics::default();
    if !cfg.has_active_dynamics || cfg.lock_dynamics_dormant {
        return diag;
    }
    let n = dry_l
        .len()
        .min(dry_r.len())
        .min(target_l.len())
        .min(target_r.len());
    if n <= cfg.warmup_frames + 64 {
        diag.suppressed_short_window = true;
        return diag;
    }
    let sr = cfg.sample_rate_hz.max(8_000.0);
    let dry_guide = build_dry_guide_signal(&dry_l[..n], &dry_r[..n], !cfg.is_stereo);
    if should_suppress_unsettled_short_window_dynamics(&dry_guide, cfg.warmup_frames, sr) {
        diag.suppressed_short_window = true;
        return diag;
    }
    let tgt_guide = build_dry_guide_signal(&target_l[..n], &target_r[..n], !cfg.is_stereo);
    let frames = extract_10ms_rms_frames(&dry_guide, &tgt_guide, sr, cfg.warmup_frames);
    if frames.u_db.len() < 8 {
        return diag;
    }

    let mut u_sorted = frames.u_db.clone();
    u_sorted.sort_by(f64::total_cmp);
    let u_p10 = quantile_sorted(&u_sorted, 0.10);
    let u_p25 = quantile_sorted(&u_sorted, 0.25);
    let u_p75 = quantile_sorted(&u_sorted, 0.75);
    let u_p90 = quantile_sorted(&u_sorted, 0.90);
    diag.input_spread_db = (u_p90 - u_p10).max(0.0);
    if diag.input_spread_db < DYNAMIC_VARPRO_MIN_INPUT_SPREAD_DB {
        return diag;
    }

    let (mut g_lo, mut g_hi, mut g_rise, mut g_fall) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for i in 0..frames.u_db.len() {
        let gdb = frames.dg_oct[i] * 6.020_599_913_279_624;
        if frames.u_db[i] <= u_p25 {
            g_lo.push(gdb);
        } else if frames.u_db[i] >= u_p75 {
            g_hi.push(gdb);
        } else if i > 0 {
            if frames.dry_rms[i] > frames.dry_rms[i - 1] * 1.05 {
                g_rise.push(gdb);
            } else if frames.dry_rms[i] < frames.dry_rms[i - 1] * 0.95 {
                g_fall.push(gdb);
            }
        }
    }
    if let (Some(ml), Some(mh)) = (median_of_slice(&g_lo), median_of_slice(&g_hi)) {
        diag.level_gain_shift_db = (mh - ml).abs();
    }
    if let (Some(mr), Some(mf)) = (median_of_slice(&g_rise), median_of_slice(&g_fall)) {
        diag.hysteresis_db = (mr - mf).abs();
    }
    diag.enabled = diag.level_gain_shift_db >= DYNAMIC_VARPRO_MIN_GAIN_SHIFT_DB
        || diag.hysteresis_db >= DYNAMIC_VARPRO_MIN_GAIN_SHIFT_DB;
    diag
}

/// Traces a single 1-pole soft-full-wave envelope at time constant `tau_s` and returns its values
/// sampled at `centers`.
pub(super) fn trace_envelope_at_centers(
    sig: &[f64],
    sr: f64,
    tau_s: f64,
    centers: &[usize],
) -> Vec<f64> {
    let alpha = (-1.0 / (tau_s.max(1.0e-5) * sr))
        .exp()
        .clamp(0.0, 0.999_999);
    let one_m_a = 1.0 - alpha;
    let mut env = 0.0_f64;
    let mut out = vec![0.0_f64; centers.len()];
    let mut next_c = 0_usize;
    for (t, &x) in sig.iter().enumerate() {
        env = alpha * env + one_m_a * smooth_full_wave_f64(x);
        while next_c < centers.len() && centers[next_c] == t {
            out[next_c] = env;
            next_c += 1;
        }
    }
    out
}

/// Applies `L_0` lane `l` folded `TPT-SVF` response to `input` for subband `Dynamic-VarPro`.
pub(super) fn filter_l0_subband_lane(
    l0: &StripLStageF64,
    lane: usize,
    input: &[f64],
    sr: f64,
) -> Vec<f64> {
    let fc = 2.0_f64.powf(l0.log2_fc_hz[lane]).clamp(10.0, 0.48 * sr);
    let g = (PI * fc / sr).tan();
    let k = l0.k[lane].clamp(0.01, 8.0);
    let a1 = 1.0 / (1.0 + g * (g + k));
    let a2 = g * a1;
    let a3 = g * a2;
    let (mut s1, mut s2) = (0.0_f64, 0.0_f64);
    let mut out = vec![0.0_f64; input.len()];
    for (i, &u) in input.iter().enumerate() {
        let v3 = u - s2;
        let v1 = a1 * s1 + a2 * v3;
        let v2 = s2 + a2 * s1 + a3 * v3;
        s1 = 2.0 * v1 - s1;
        s2 = 2.0 * v2 - s2;
        out[i] = l0.c_u[lane] * u + l0.c_lp[lane] * v2 + l0.c_bp[lane] * v1;
    }
    out
}

/// Returns `true` when `L_0` splits frequency subbands (`max_fc / min_fc > 2.0`).
#[inline]
pub(super) fn l0_is_subband_split(l0: &StripLStageF64) -> bool {
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for &lf in &l0.log2_fc_hz {
        lo = lo.min(lf);
        hi = hi.max(lf);
    }
    2.0_f64.powf(hi - lo) > SUBBAND_FC_RATIO_THRESHOLD
}

/// Estimates `stereo_link in [0, 1]` by comparing independent per-channel vs linked mono-sum
/// `5x5` log2-envelope SSE when `is_stereo && dry_l != dry_r`.
pub(super) fn estimate_stereo_link(
    dry_l: &[f64],
    dry_r: &[f64],
    tgt_l: &[f64],
    tgt_r: &[f64],
    sr: f64,
    warmup: usize,
) -> f64 {
    let n = dry_l
        .len()
        .min(dry_r.len())
        .min(tgt_l.len())
        .min(tgt_r.len());
    let (mut diff_e, mut sum_e) = (0.0_f64, 0.0_f64);
    for i in warmup.min(n)..n {
        let d = dry_l[i] - dry_r[i];
        let s = dry_l[i] + dry_r[i];
        diff_e += d * d;
        sum_e += s * s;
    }
    if diff_e <= 1.0e-8 * sum_e.max(1.0e-18) {
        return 0.0;
    }
    let fl = extract_10ms_rms_frames(&dry_l[..n], &tgt_l[..n], sr, warmup);
    let fr = extract_10ms_rms_frames(&dry_r[..n], &tgt_r[..n], sr, warmup);
    let avg_sig: Vec<f64> = (0..n)
        .map(|i| 0.5 * (smooth_full_wave_f64(dry_l[i]) + smooth_full_wave_f64(dry_r[i])))
        .collect();
    let (Some(il), Some(ir), Some(ll), Some(lr)) = (
        solve_series_5x5_log_vca(&dry_l[..n], &fl, sr),
        solve_series_5x5_log_vca(&dry_r[..n], &fr, sr),
        solve_series_5x5_log_vca(&avg_sig, &fl, sr),
        solve_series_5x5_log_vca(&avg_sig, &fr, sr),
    ) else {
        return 0.0;
    };
    let sse_indep = (il.sse + ir.sse).max(1.0e-12);
    let sse_link = ll.sse + lr.sse;
    if sse_link <= 0.98 * sse_indep {
        ((1.0 - sse_link / sse_indep) / 0.15).clamp(0.25, 1.0)
    } else {
        0.0
    }
}

#[cfg(test)]
mod tests {
    use core::f64::consts::TAU;

    use super::*;

    #[test]
    fn test_short_window_and_lock_dormant_gates_suppress_dynamic_varpro() {
        let sr = 48_000.0;
        let short_sine: Vec<f64> = (0..2_048)
            .map(|i| 0.5 * (TAU * 330.0 * (i as f64) / sr).sin())
            .collect();
        assert!(should_suppress_unsettled_short_window_dynamics(
            &short_sine,
            64,
            sr
        ));
        let dormant_cfg = DynamicVarProConfig {
            sample_rate_hz: sr,
            has_active_dynamics: true,
            lock_dynamics_dormant: true,
            ..DynamicVarProConfig::default()
        };
        let diag = evaluate_dynamic_varpro_gate(
            &short_sine,
            &short_sine,
            &short_sine,
            &short_sine,
            &dormant_cfg,
        );
        assert!(!diag.enabled);

        // Cover active-flag short-window suppression, empty/short helpers, and mono stereo_link.
        let active_cfg = DynamicVarProConfig {
            sample_rate_hz: sr,
            has_active_dynamics: true,
            lock_dynamics_dormant: false,
            ..DynamicVarProConfig::default()
        };
        let short_diag = evaluate_dynamic_varpro_gate(
            &short_sine,
            &short_sine,
            &short_sine,
            &short_sine,
            &active_cfg,
        );
        assert!(!short_diag.enabled && short_diag.suppressed_short_window);
        assert!(should_suppress_unsettled_short_window_dynamics(
            &short_sine[..32],
            64,
            sr
        ));
        assert_eq!(quantile_sorted(&[], 0.5), 0.0);
        assert!(
            extract_10ms_rms_frames(&short_sine[..32], &short_sine[..32], sr, 64)
                .centers
                .is_empty()
        );
        assert_eq!(
            estimate_stereo_link(&short_sine, &short_sine, &short_sine, &short_sine, sr, 64),
            0.0
        );
        assert!(
            solve_series_5x5_log_vca(
                &short_sine[..32],
                &extract_10ms_rms_frames(&short_sine[..32], &short_sine[..32], sr, 64),
                sr
            )
            .is_none()
        );
    }
}
