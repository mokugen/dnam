//! 4-point stationary multisine false-positive guard, `10 ms` (`2 ms` hop) windowed RMS
//! gain-trajectory extraction, branchless `[0, 2*eps]` asymmetric `ParaLRU` envelope tracer,
//! `L_0` subband filter, and stereo-link detector for series `6x6` asymmetric `Dynamic-VarPro`
//! (`ADR-0030`, `ref[train.pipeline.backbone-trajectory-opt]`,
//! `ref[dsp.op-n.core.matryoshka-blocks]`).

use core::f64::consts::PI;

use dnam_kernels::SOFT_RECT_EPS;

use crate::perceptual::loss::build_dry_guide_signal;
use crate::solver::model::StripLStageF64;

use super::solve::solve_series_6x6_log_vca;
use super::{DYNAMIC_VARPRO_MIN_GAIN_SHIFT_DB, DynamicGateDiagnostics, DynamicVarProConfig};

/// Minimum input level spread (`p90 - p10 >= 4.0 dB`) required to distinguish stepped/burst
/// dynamics from stationary R1 multisine excitation.
const DYNAMIC_VARPRO_MIN_INPUT_SPREAD_DB: f64 = 4.0;
const SUBBAND_FC_RATIO_THRESHOLD: f64 = 2.0;

/// Branchless $C^2$ quartic soft-rectifier on `[0, 2*eps]` matching
/// `dnam_kernels::soft_rect_quartic_f32` and `strip_bptt::cell_math::soft_rect_quartic_f64`
/// (`phi(x <= 0) == 0.0`, `[STAB-ZERO-DC]`).
#[inline]
pub(super) fn soft_rect_quartic_val_f64(x: f64) -> f64 {
    let eps = f64::from(SOFT_RECT_EPS);
    let two_eps = 2.0 * eps;
    if x <= 0.0 || !x.is_finite() {
        return 0.0;
    }
    if x >= two_eps {
        return x - eps;
    }
    let t = x / two_eps;
    let t2 = t * t;
    eps * (t2 * t) * (2.0 - t)
}

#[inline]
pub(super) fn smooth_full_wave_f64(u: f64) -> f64 {
    soft_rect_quartic_val_f64(u) + soft_rect_quartic_val_f64(-u)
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

/// Returns `true` when `dry_guide[warmup..]` carries identifiable dynamic level variation
/// (`p90 - p10 >= 4.0 dB` across `10 ms` RMS frames, `2 ms` hop) so `Atom D` VCA and `L_c`
/// envelope couplings carry non-collinear Fisher information (returns `true` fail-open when
/// fewer than `8` frames are available).
#[must_use]
pub(in crate::solver::booster) fn stimulus_has_dynamic_level_spread(
    dry_guide: &[f64],
    warmup: usize,
    sample_rate_hz: f64,
) -> bool {
    let sr = sample_rate_hz.max(8_000.0);
    let frames = extract_10ms_rms_frames(dry_guide, dry_guide, sr, warmup);
    if frames.u_db.len() < 8 {
        return true;
    }
    let mut u_sorted = frames.u_db;
    u_sorted.sort_by(f64::total_cmp);
    let spread_db = (quantile_sorted(&u_sorted, 0.90) - quantile_sorted(&u_sorted, 0.10)).max(0.0);
    spread_db >= DYNAMIC_VARPRO_MIN_INPUT_SPREAD_DB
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

/// Traces a branchless `[0, 2*eps]` asymmetric `ParaLRU` envelope `(tau_atk_s, tau_rel_s)`
/// matching `strip_bptt::forward` bit-for-bit and returns its values sampled at `centers`.
#[cfg(test)]
pub(super) fn trace_asym_envelope_at_centers(
    sig: &[f64],
    sr: f64,
    tau_atk_s: f64,
    tau_rel_s: f64,
    centers: &[usize],
) -> Vec<f64> {
    let alpha_atk = (-1.0 / (tau_atk_s.max(1.0e-5) * sr))
        .exp()
        .clamp(0.0, 0.999_999_5);
    let alpha_rel = (-1.0 / (tau_rel_s.max(tau_atk_s.max(1.0e-5)) * sr))
        .exp()
        .clamp(alpha_atk, 0.999_999_5);
    let one_m_rel = 1.0 - alpha_rel;
    let delta_alpha = (alpha_rel - alpha_atk).max(0.0);
    let mut env = 0.0_f64;
    let mut out = vec![0.0_f64; centers.len()];
    let mut next_c = 0_usize;
    for (t, &x) in sig.iter().enumerate() {
        let drive = smooth_full_wave_f64(x);
        let e_lin = alpha_rel * env + one_m_rel * drive;
        env = if delta_alpha > 0.0 {
            e_lin + delta_alpha * soft_rect_quartic_val_f64(drive - env)
        } else {
            e_lin
        };
        while next_c < centers.len() && centers[next_c] == t {
            out[next_c] = env;
            next_c += 1;
        }
    }
    out
}

/// Fused single-pass tracer evaluating all `4` staggered asymmetric `(tau_atk, tau_rel)` `ParaLRU`
/// envelopes plus the fast symmetric attack reference `tau_atk[0]` at `centers` in one memory scan.
pub(super) fn trace_series_asym_envelopes_at_centers(
    sig: &[f64],
    sr: f64,
    tau_atk_s: [f64; 4],
    tau_rel_s: [f64; 4],
    centers: &[usize],
) -> ([Vec<f64>; 4], Vec<f64>) {
    let m = centers.len();
    let mut alpha_rel = [0.0_f64; 4];
    let mut one_m_rel = [0.0_f64; 4];
    let mut delta_alpha = [0.0_f64; 4];
    for c in 0..4 {
        let a_atk = (-1.0 / (tau_atk_s[c].max(1.0e-5) * sr))
            .exp()
            .clamp(0.0, 0.999_999_5);
        let a_rel = (-1.0 / (tau_rel_s[c].max(tau_atk_s[c].max(1.0e-5)) * sr))
            .exp()
            .clamp(a_atk, 0.999_999_5);
        alpha_rel[c] = a_rel;
        one_m_rel[c] = 1.0 - a_rel;
        delta_alpha[c] = (a_rel - a_atk).max(0.0);
    }
    let a_fast = (-1.0 / (tau_atk_s[0].max(1.0e-5) * sr))
        .exp()
        .clamp(0.0, 0.999_999_5);
    let one_m_fast = 1.0 - a_fast;

    let mut env = [0.0_f64; 4];
    let mut env_fast = 0.0_f64;
    let mut out = [
        vec![0.0_f64; m],
        vec![0.0_f64; m],
        vec![0.0_f64; m],
        vec![0.0_f64; m],
    ];
    let mut out_fast = vec![0.0_f64; m];
    let mut next_c = 0_usize;

    for (t, &x) in sig.iter().enumerate() {
        let drive = smooth_full_wave_f64(x);
        for c in 0..4 {
            let e_lin = alpha_rel[c] * env[c] + one_m_rel[c] * drive;
            env[c] = if delta_alpha[c] > 0.0 {
                e_lin + delta_alpha[c] * soft_rect_quartic_val_f64(drive - env[c])
            } else {
                e_lin
            };
        }
        env_fast = a_fast * env_fast + one_m_fast * drive;
        while next_c < m && centers[next_c] == t {
            for c in 0..4 {
                out[c][next_c] = env[c];
            }
            out_fast[next_c] = env_fast;
            next_c += 1;
        }
    }
    (out, out_fast)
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
        solve_series_6x6_log_vca(&dry_l[..n], &fl, sr),
        solve_series_6x6_log_vca(&dry_r[..n], &fr, sr),
        solve_series_6x6_log_vca(&avg_sig, &fl, sr),
        solve_series_6x6_log_vca(&avg_sig, &fr, sr),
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

        // Cover stationary flat-envelope rejection, degenerate short buffer, and mono stereo_link.
        let active_cfg = DynamicVarProConfig {
            sample_rate_hz: sr,
            has_active_dynamics: true,
            lock_dynamics_dormant: false,
            ..DynamicVarProConfig::default()
        };
        let flat_diag = evaluate_dynamic_varpro_gate(
            &short_sine,
            &short_sine,
            &short_sine,
            &short_sine,
            &active_cfg,
        );
        assert!(!flat_diag.enabled);
        let tiny_diag = evaluate_dynamic_varpro_gate(
            &short_sine[..64],
            &short_sine[..64],
            &short_sine[..64],
            &short_sine[..64],
            &active_cfg,
        );
        assert!(!tiny_diag.enabled && tiny_diag.suppressed_short_window);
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
            solve_series_6x6_log_vca(
                &short_sine[..32],
                &extract_10ms_rms_frames(&short_sine[..32], &short_sine[..32], sr, 64),
                sr
            )
            .is_none()
        );
        assert_eq!(soft_rect_quartic_val_f64(0.0), 0.0);
        assert_eq!(smooth_full_wave_f64(0.0), 0.0);
        let tr = trace_asym_envelope_at_centers(&short_sine[..128], sr, 1.5e-3, 40.0e-3, &[64]);
        assert_eq!(tr.len(), 1);
        assert!(tr[0] > 0.0);
    }
}
