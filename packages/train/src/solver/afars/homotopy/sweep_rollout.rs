//! Warm-state causal prefix rollout across consecutive `MODE_A_SWEEP` windows, Hilbert rotary
//! inertia $(\tau_{\text{up}}, \tau_{\text{dn}})$ estimation, sliding GCC-PHAT BBD Doppler
//! $\tau(u)$ tracking, and coherence-drop `WE` `freeze_mix` extraction (`ADR-0030`,
//! `ref[train.pipeline.control-projection-fit]`).

use dnam_vm::Tier;
use dnam_vm::bin::{AFARS_Z_HEAD_DIM, AfarsTargetId, AfarsTargetKind};
use dnam_vm::math::LOG_INERTIA_ALPHA_3K_LUT;

use crate::error::TrainError;
use crate::perceptual::loss::UattLossWeights;
use crate::solver::eval::{
    SonaV5CarryState, SonaV5EvalConfig, eval_v5_model_forward_carrying_state,
};
use crate::solver::model::SonaV5ModelF64;
use crate::solver::seeders::{detect_gcc_phat_cepstrum_peaks, scaled_gcc_max_lag};

use super::super::ctrl_latch::apply_afars_targets_to_model_f64;
use super::super::stem::{AfarsControlMeta, AfarsControlStem, SweepWindowSlice};
use super::sweep_curve::{detect_1d_sweep_axis, solve_mode_a_sweep_coupled_1d_curve};
use super::{AfarsHomotopyConfig, PerSettingSolveResult, solve_single_setting_with_carry};

/// Default settled tail fraction scored on each `MODE_A_SWEEP` window (`65%`, skipping the first
/// `35%` mechanical/filter transition transient without resetting recursive DSP state).
pub const MODE_A_SWEEP_SETTLED_TAIL_FRAC: f64 = 0.65;
const INERTIA_RATE_HZ: f64 = 3_000.0;
const MIN_INERTIA_TAU_SEC: f64 = 1.0e-3;
const MAX_INERTIA_TAU_SEC: f64 = 5.0;
const FREEZE_MIN_HOLD_FRAMES: usize = 512;

/// Dynamic sweep observables extracted from `MODE_A_SWEEP` trajectories (`0` control-name heuristics).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SweepDynamicSummary {
    /// Dominant LFO modulation rate observed across the sweep in Hz (`0.0` if unmodulated).
    pub dominant_lfo_rate_hz: f64,
    /// Estimated rotary spin-up time constant $\tau_{\text{up}}$ in seconds.
    pub tau_up_sec: f64,
    /// Estimated rotary coast-down time constant $\tau_{\text{dn}}$ in seconds.
    pub tau_dn_sec: f64,
    /// Quantized `LOG_INERTIA_ALPHA_3K_LUT` attack index (`0..=255`).
    pub lfo_alpha_up_q8: u8,
    /// Quantized `LOG_INERTIA_ALPHA_3K_LUT` release index (`0..=255`).
    pub lfo_alpha_dn_q8: u8,
    /// Tracked sliding GCC-PHAT delay `(u_scalar, delay_48k)` samples across sweep windows.
    pub doppler_delay_track_48k: Vec<(f32, f64)>,
    /// Detected continuous passive `OpTQuad::FreezeMix` in `[0.0, 1.0]`.
    pub freeze_mix_detected: f64,
    /// Whether a sustained coherence-drop freeze hold was detected.
    pub has_freeze_hold: bool,
}

/// Output of warm-state `MODE_A_SWEEP` rollout across all ordered windows of a sweep stem.
#[derive(Clone, Debug)]
pub struct SweepRolloutOutput {
    /// Per-window converged `AFARS` setting solutions ready for Level 2/3 spline assembly.
    pub window_results: Vec<PerSettingSolveResult>,
    /// Extracted dynamic observables (rotary inertia, BBD Doppler track, freeze-hold score).
    pub dynamic_summary: SweepDynamicSummary,
}

/// Quantizes a continuous time constant $\tau$ (in seconds) onto `dnam-vm`'s canonical `3 kHz`
/// `LOG_INERTIA_ALPHA_3K_LUT` (`0..=255`) by nearest exponential smoothing factor
/// $\alpha = 1 - \exp(-1 / (3000 \tau))$.
#[must_use]
pub fn quantize_tau_sec_to_inertia_q8(tau_sec: f64) -> u8 {
    if !tau_sec.is_finite() || tau_sec <= 0.0 {
        return 255;
    }
    let tau = tau_sec.clamp(MIN_INERTIA_TAU_SEC, MAX_INERTIA_TAU_SEC);
    let target_alpha = (1.0 - (-1.0 / (INERTIA_RATE_HZ * tau)).exp()).clamp(0.0, 1.0);
    let mut best_idx = 0_u8;
    let mut best_err = f64::INFINITY;
    for (idx, &entry) in LOG_INERTIA_ALPHA_3K_LUT.iter().enumerate() {
        let err = (f64::from(entry) - target_alpha).abs();
        if err < best_err {
            best_err = err;
            best_idx = idx as u8;
        }
    }
    best_idx
}

/// Computes short-time Hilbert / analytic-envelope modulation rate trajectory across a stereo
/// waveform and estimates asymmetric spin-up / coast-down rotary inertia $(\tau_{\text{up}}, \tau_{\text{dn}})$.
#[must_use]
pub fn estimate_rotary_inertia_hilbert(
    wet_l: &[f64],
    wet_r: &[f64],
    sample_rate_hz: f64,
) -> (f64, f64, f64) {
    let n = wet_l.len().min(wet_r.len());
    let sr = sample_rate_hz.max(8_000.0);
    // Decimate envelope at ~200 Hz (`hop = sr / 200`) so 0.5..16 Hz rotary rates resolve cleanly.
    let hop = ((sr / 200.0).round() as usize).max(16);
    let n_env = n / hop;
    if n_env < 32 {
        return (0.0, 0.05, 0.05);
    }
    let fs_env = sr / (hop as f64);

    let mut env = vec![0.0_f64; n_env];
    for k in 0..n_env {
        let s0 = k * hop;
        let s1 = (s0 + hop).min(n);
        let mut e_sq = 0.0_f64;
        for i in s0..s1 {
            let m = 0.5 * (wet_l[i] + wet_r[i]);
            e_sq += m * m;
        }
        env[k] = (e_sq / ((s1 - s0) as f64)).sqrt();
    }

    // Remove DC mean of envelope to isolate AM/rotary modulation oscillation.
    let mean_env = env.iter().sum::<f64>() / (n_env as f64);
    if mean_env < 1.0e-7 {
        return (0.0, 0.05, 0.05);
    }
    let ac: Vec<f64> = env.iter().map(|&e| (e - mean_env) / mean_env).collect();

    // Sliding-window discrete quadrature (discrete Hilbert approximation via +/- 90 deg kernel)
    // to track instantaneous modulation frequency f_inst(t) in [0.4, 16.0] Hz.
    let half_w = 15_usize;
    let mut imag = vec![0.0_f64; n_env];
    for i in 0..n_env {
        let mut acc = 0.0_f64;
        for d in 1..=half_w {
            if d % 2 == 1 {
                let w = 2.0 / (core::f64::consts::PI * (d as f64));
                let xp = if i + d < n_env { ac[i + d] } else { 0.0 };
                let xm = if i >= d { ac[i - d] } else { 0.0 };
                acc += w * (xp - xm);
            }
        }
        imag[i] = acc;
    }

    let mut f_inst = vec![0.0_f64; n_env];
    let mut amp_sum = 0.0_f64;
    let mut rate_weighted = 0.0_f64;
    for i in 1..n_env {
        let re0 = ac[i - 1];
        let im0 = imag[i - 1];
        let re1 = ac[i];
        let im1 = imag[i];
        let dot = re0 * re1 + im0 * im1;
        let cross = re0 * im1 - im0 * re1;
        let dphi = cross.atan2(dot).abs();
        let hz = (dphi * fs_env / core::f64::consts::TAU).clamp(0.0, 16.0);
        f_inst[i] = hz;
        let mag = (re1 * re1 + im1 * im1).sqrt();
        amp_sum += mag;
        rate_weighted += mag * hz;
    }
    if amp_sum < 1.0e-4 {
        return (0.0, 0.05, 0.05);
    }
    let dom_hz = (rate_weighted / amp_sum).clamp(0.0, 16.0);

    // Smooth f_inst with a short 5-tap boxcar and estimate 10%->90% rise / 90%->10% fall durations.
    let mut smooth = vec![0.0_f64; n_env];
    for i in 0..n_env {
        let a = i.saturating_sub(2);
        let b = (i + 3).min(n_env);
        smooth[i] = smooth_mean(&f_inst[a..b]);
    }
    let f_min = smooth.iter().copied().fold(f64::INFINITY, f64::min);
    let f_max = smooth.iter().copied().fold(0.0_f64, f64::max);
    let span = f_max - f_min;
    if span < 0.8 {
        return (dom_hz, 0.05, 0.05);
    }

    let lo_th = f_min + 0.15 * span;
    let hi_th = f_min + 0.85 * span;
    let mut rise_samples = Vec::new();
    let mut fall_samples = Vec::new();

    let mut rise_start: Option<usize> = None;
    let mut fall_start: Option<usize> = None;
    for (i, &val) in smooth.iter().enumerate() {
        if val <= lo_th {
            rise_start = Some(i);
            if let Some(fs) = fall_start.take()
                && i > fs
            {
                fall_samples.push((i - fs) as f64 / fs_env);
            }
        } else if val >= hi_th {
            fall_start = Some(i);
            if let Some(rs) = rise_start.take()
                && i > rs
            {
                rise_samples.push((i - rs) as f64 / fs_env);
            }
        }
    }

    // For a first-order exponential transition, 15%->85% spans ~ln(0.85/0.15) ≈ 1.735 * tau.
    let tau_up = if rise_samples.is_empty() {
        0.15
    } else {
        (median_f64(&mut rise_samples) / 1.735).clamp(MIN_INERTIA_TAU_SEC, MAX_INERTIA_TAU_SEC)
    };
    let tau_dn = if fall_samples.is_empty() {
        tau_up
    } else {
        (median_f64(&mut fall_samples) / 1.735).clamp(MIN_INERTIA_TAU_SEC, MAX_INERTIA_TAU_SEC)
    };
    (dom_hz, tau_up, tau_dn)
}

fn smooth_mean(slice: &[f64]) -> f64 {
    if slice.is_empty() {
        0.0
    } else {
        slice.iter().sum::<f64>() / (slice.len() as f64)
    }
}

fn median_f64(vals: &mut [f64]) -> f64 {
    vals.sort_by(|a, b| a.total_cmp(b));
    vals[vals.len() / 2]
}

/// Detects continuous passive `OpTQuad::FreezeMix` (`[0.0, 1.0]`) from coherence collapse during a
/// hold window where wet output sustains energy despite low dry-wet linear coherence.
#[must_use]
pub fn detect_coherence_drop_freeze_mix(
    dry_l: &[f64],
    wet_l: &[f64],
    hold_window: Option<(usize, usize)>,
) -> (bool, f64) {
    let n = dry_l.len().min(wet_l.len());
    if n < FREEZE_MIN_HOLD_FRAMES {
        return (false, 0.0);
    }
    let (a, b) = match hold_window {
        Some((s, e)) => {
            let s = s.min(n);
            let e = e.min(n);
            if e.saturating_sub(s) < 128 {
                return (false, 0.0);
            }
            (s, e)
        }
        None => {
            // Auto-detect quiet dry tail with sustained wet energy in the last 25% of the stem.
            let s = (n * 3) / 4;
            (s, n)
        }
    };
    let mut e_dry_full = 0.0_f64;
    let mut e_wet_full = 0.0_f64;
    for i in 0..n {
        e_dry_full += dry_l[i] * dry_l[i];
        e_wet_full += wet_l[i] * wet_l[i];
    }
    let rms_wet_full = (e_wet_full / (n as f64)).sqrt();
    if rms_wet_full < 1.0e-5 || e_dry_full < 1.0e-10 {
        return (false, 0.0);
    }

    let m = (b - a) as f64;
    let mut e_d = 0.0_f64;
    let mut e_w = 0.0_f64;
    let mut cross = 0.0_f64;
    for i in a..b {
        e_d += dry_l[i] * dry_l[i];
        e_w += wet_l[i] * wet_l[i];
        cross += dry_l[i] * wet_l[i];
    }
    let rms_w_hold = (e_w / m).sqrt();
    let sustain_ratio = (rms_w_hold / rms_wet_full).clamp(0.0, 2.0);
    if sustain_ratio < 0.12 {
        return (false, 0.0);
    }
    let coh_sq = if e_d > 1.0e-12 && e_w > 1.0e-12 {
        ((cross * cross) / (e_d * e_w)).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let has_explicit = hold_window.is_some();
    if has_explicit || (coh_sq < 0.12 && sustain_ratio > 0.25) {
        let freeze = ((1.0 - coh_sq) * sustain_ratio.min(1.0)).clamp(0.0, 1.0);
        (freeze > 0.15, freeze)
    } else {
        (false, 0.0)
    }
}

/// Checks whether `wet` contains genuine periodic AM/LFO modulation not explained by a smooth
/// linear gain ramp applied to `dry`'s own transient envelope.
fn has_differential_lfo_modulation(
    dry_l: &[f64],
    dry_r: &[f64],
    wet_l: &[f64],
    wet_r: &[f64],
    sample_rate_hz: f64,
) -> bool {
    let n = dry_l
        .len()
        .min(dry_r.len())
        .min(wet_l.len())
        .min(wet_r.len());
    let hop = ((sample_rate_hz.max(8_000.0) / 200.0).round() as usize).max(16);
    let n_env = n / hop;
    if n_env < 32 {
        return false;
    }
    let mut ratios = Vec::with_capacity(n_env);
    let mut max_dry = 0.0_f64;
    let mut dry_e = vec![0.0_f64; n_env];
    let mut wet_e = vec![0.0_f64; n_env];
    for k in 0..n_env {
        let s0 = k * hop;
        let s1 = (s0 + hop).min(n);
        let len = (s1 - s0) as f64;
        let mut de = 0.0_f64;
        let mut we = 0.0_f64;
        for i in s0..s1 {
            let d = 0.5 * (dry_l[i] + dry_r[i]);
            let w = 0.5 * (wet_l[i] + wet_r[i]);
            de += d * d;
            we += w * w;
        }
        dry_e[k] = (de / len).sqrt();
        wet_e[k] = (we / len).sqrt();
        max_dry = max_dry.max(dry_e[k]);
    }
    if max_dry < 1.0e-5 {
        return false;
    }
    let floor = 0.15 * max_dry;
    for k in 0..n_env {
        if dry_e[k] >= floor {
            ratios.push((k as f64, wet_e[k] / dry_e[k]));
        }
    }
    if ratios.len() < 16 {
        return false;
    }
    // Remove linear trend (from continuous knob sweep) before measuring residual AM oscillation.
    let m = ratios.len() as f64;
    let mx = ratios.iter().map(|&(x, _)| x).sum::<f64>() / m;
    let my = ratios.iter().map(|&(_, y)| y).sum::<f64>() / m;
    if my.abs() < 1.0e-5 {
        return false;
    }
    let mut sxx = 0.0_f64;
    let mut sxy = 0.0_f64;
    for &(x, y) in &ratios {
        let dx = x - mx;
        sxx += dx * dx;
        sxy += dx * (y - my);
    }
    let slope = if sxx > 1.0e-9 { sxy / sxx } else { 0.0 };
    let mut res = Vec::with_capacity(ratios.len());
    let mut var = 0.0_f64;
    for &(x, y) in &ratios {
        let r = (y - (my + slope * (x - mx))) / my;
        var += r * r;
        res.push(r);
    }
    let rms_ac = (var / m).sqrt();
    if rms_ac < 0.08 {
        return false;
    }
    // Require genuine oscillatory sign reversals (`>= 4` zero crossings across active sweep).
    let mut crossings = 0_usize;
    for w in res.windows(2) {
        if (w[0] < 0.0 && w[1] > 0.0) || (w[0] > 0.0 && w[1] < 0.0) {
            crossings += 1;
        }
    }
    crossings >= 4
}

/// Runs warm-state causal prefix rollout (`0` `reset()` calls between adjacent windows) across a
/// `MODE_A_SWEEP` stem, optimizing each window's settled latter `65%` against `8-Domain UATT`
/// (`w_mse == 0.0`) while tracking Hilbert rotary inertia, sliding GCC-PHAT Doppler delay, and
/// coherence-drop `freeze_mix`.
#[allow(clippy::too_many_arguments)]
pub fn solve_mode_a_sweep_stem_warm_state(
    board_model: &SonaV5ModelF64,
    stem: &AfarsControlStem<'_>,
    meta: &AfarsControlMeta,
    target_ids: &[AfarsTargetId],
    target_kinds: &[AfarsTargetKind],
    initial_theta_pred: &[f64],
    initial_z_head: &[f64; AFARS_Z_HEAD_DIM],
    cfg: &AfarsHomotopyConfig,
) -> Result<SweepRolloutOutput, TrainError> {
    let init_zero = initial_theta_pred.iter().all(|&v| v.abs() <= 1.0e-5)
        && initial_z_head.iter().all(|&v| v.abs() <= 1.0e-5);
    let pin_anchor_zero = init_zero
        && stem.sweep_windows.first().is_some_and(|w| {
            let p = meta.num_controls.min(16);
            let mut varying = None;
            for c in 0..p {
                if !meta.is_switch(c) {
                    let lo = stem
                        .sweep_windows
                        .iter()
                        .map(|sw| sw.u_norm[c])
                        .fold(f32::INFINITY, f32::min);
                    let hi = stem
                        .sweep_windows
                        .iter()
                        .map(|sw| sw.u_norm[c])
                        .fold(f32::NEG_INFINITY, f32::max);
                    if hi - lo > 1.0e-3 {
                        varying = Some(c);
                        break;
                    }
                }
            }
            (0..p).all(|c| {
                if Some(c) == varying {
                    true
                } else if meta.is_switch(c) {
                    w.switch_opts[c] == meta.default_switch_opts[c]
                } else {
                    (w.u_norm[c] - meta.default_u_norm[c]).abs() <= 1.0e-3
                }
            })
        });
    solve_mode_a_sweep_stem_warm_state_with_anchor(
        board_model,
        stem,
        meta,
        target_ids,
        target_kinds,
        initial_theta_pred,
        initial_z_head,
        pin_anchor_zero,
        None,
        cfg,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn solve_mode_a_sweep_stem_warm_state_with_anchor(
    board_model: &SonaV5ModelF64,
    stem: &AfarsControlStem<'_>,
    meta: &AfarsControlMeta,
    target_ids: &[AfarsTargetId],
    target_kinds: &[AfarsTargetKind],
    initial_theta_pred: &[f64],
    initial_z_head: &[f64; AFARS_Z_HEAD_DIM],
    pin_anchor_zero: bool,
    anchor_u_override: Option<f32>,
    cfg: &AfarsHomotopyConfig,
) -> Result<SweepRolloutOutput, TrainError> {
    let n_total = stem.aligned_len();
    let windows: Vec<SweepWindowSlice> = if !stem.sweep_windows.is_empty() {
        stem.sweep_windows.to_vec()
    } else if n_total >= 1_024 {
        // Fallback single window covering the sweep stem when explicit windows are omitted.
        vec![SweepWindowSlice {
            start_frame: 0,
            end_frame: n_total,
            switch_opts: stem.switch_opts,
            u_norm: stem.u_norm,
            weight: stem.stem_weight.max(1.0e-3),
        }]
    } else {
        Vec::new()
    };

    let (dom_hz, tau_up, tau_dn) = if has_differential_lfo_modulation(
        &stem.dry_l[..n_total],
        &stem.dry_r[..n_total],
        &stem.target_l[..n_total],
        &stem.target_r[..n_total],
        cfg.sample_rate_hz,
    ) {
        estimate_rotary_inertia_hilbert(
            &stem.target_l[..n_total],
            &stem.target_r[..n_total],
            cfg.sample_rate_hz,
        )
    } else {
        (0.0, 0.05, 0.05)
    };
    let lfo_alpha_up_q8 = quantize_tau_sec_to_inertia_q8(tau_up);
    let lfo_alpha_dn_q8 = quantize_tau_sec_to_inertia_q8(tau_dn);
    let (has_freeze_hold, freeze_mix_detected) = detect_coherence_drop_freeze_mix(
        &stem.dry_l[..n_total],
        &stem.target_l[..n_total],
        stem.freeze_hold_window,
    );

    let mut base_eval_cfg = SonaV5EvalConfig {
        tier: cfg.tier,
        sample_rate_hz: cfg.sample_rate_hz,
        oversample_factor: cfg.oversample_factor,
        ..SonaV5EvalConfig::default()
    };
    if base_eval_cfg.tier == Tier::Lite && cfg.oversample_factor == 0 {
        base_eval_cfg.oversample_factor = 2;
    }

    let mut carry: Option<SonaV5CarryState> = None;
    let mut prev_end = 0_usize;
    let mut prev_theta = initial_theta_pred.to_vec();
    if prev_theta.len() != target_ids.len() {
        prev_theta.resize(target_ids.len(), 0.0);
    }
    let mut prev_z = *initial_z_head;

    let mut window_results = Vec::with_capacity(windows.len());
    let mut doppler_delay_track_48k = Vec::with_capacity(windows.len());
    let uatt_weights = UattLossWeights {
        w_mse: 0.0,
        ..cfg.uatt_weights
    };

    if let Some(axis) = detect_1d_sweep_axis(&windows, meta, anchor_u_override) {
        // Track sliding GCC-PHAT delay across all windows for BBD Doppler trajectory telemetry.
        for win in &windows {
            let start = win.start_frame.min(n_total);
            let end = win.end_frame.min(n_total);
            if end.saturating_sub(start) < 256 {
                continue;
            }
            let tail_start = start + (((end - start) as f64) * 0.35).round() as usize;
            let max_lag = scaled_gcc_max_lag(end.saturating_sub(tail_start), cfg.sample_rate_hz);
            let gcc = detect_gcc_phat_cepstrum_peaks(
                &stem.dry_l[tail_start..end],
                &stem.dry_r[tail_start..end],
                &stem.target_l[tail_start..end],
                &stem.target_r[tail_start..end],
                0,
                max_lag,
            );
            if gcc.phat_z > 6.5 && gcc.top_lag >= 4 {
                let scale_48k = 48_000.0 / cfg.sample_rate_hz.max(8_000.0);
                doppler_delay_track_48k
                    .push((win.u_norm[axis.ctrl_idx], (gcc.top_lag as f64) * scale_48k));
            }
        }
        let window_results = solve_mode_a_sweep_coupled_1d_curve(
            board_model,
            stem,
            meta,
            &windows,
            &axis,
            target_ids,
            target_kinds,
            initial_theta_pred,
            initial_z_head,
            pin_anchor_zero,
            &uatt_weights,
            cfg,
        )?;
        return Ok(SweepRolloutOutput {
            window_results,
            dynamic_summary: SweepDynamicSummary {
                dominant_lfo_rate_hz: dom_hz,
                tau_up_sec: tau_up,
                tau_dn_sec: tau_dn,
                lfo_alpha_up_q8,
                lfo_alpha_dn_q8,
                doppler_delay_track_48k,
                freeze_mix_detected,
                has_freeze_hold,
            },
        });
    }

    for win in windows {
        let start = win.start_frame.min(n_total);
        let end = win.end_frame.min(n_total);
        if end.saturating_sub(start) < 256 {
            continue;
        }

        // Propagate causal gap frames without resetting recursive state.
        if start > prev_end {
            let applied_gap = apply_afars_targets_to_model_f64(
                board_model,
                &base_eval_cfg,
                target_kinds,
                &prev_theta,
                &prev_z,
            );
            let (_, next_c) = eval_v5_model_forward_carrying_state(
                &applied_gap.model,
                &stem.dry_l[prev_end..start],
                &stem.dry_r[prev_end..start],
                &applied_gap.eval_cfg,
                carry.as_ref(),
            )?;
            carry = Some(next_c);
        }

        let win_len = end - start;
        // When `cfg.max_eval_frames` caps per-window BPTT cost, roll the early unsettled prefix
        // forward causally with zero state reset and optimize on the settled trailing span.
        let opt_cap = if cfg.max_eval_frames > 0 {
            cfg.max_eval_frames.max(512)
        } else {
            win_len
        };
        let opt_start = if win_len > opt_cap {
            let prefix_end = end - opt_cap;
            let applied_pre = apply_afars_targets_to_model_f64(
                board_model,
                &base_eval_cfg,
                target_kinds,
                &prev_theta,
                &prev_z,
            );
            let (_, next_c) = eval_v5_model_forward_carrying_state(
                &applied_pre.model,
                &stem.dry_l[start..prefix_end],
                &stem.dry_r[start..prefix_end],
                &applied_pre.eval_cfg,
                carry.as_ref(),
            )?;
            carry = Some(next_c);
            prefix_end
        } else {
            start
        };
        let opt_len = end - opt_start;
        let settled_warmup = if opt_start > start {
            (opt_len / 5).min(opt_len.saturating_sub(128))
        } else {
            (((win_len as f64) * (1.0 - MODE_A_SWEEP_SETTLED_TAIL_FRAC)).round() as usize)
                .min(win_len.saturating_sub(128))
        };

        // Track sliding GCC-PHAT delay on the settled tail for BBD Doppler trajectory telemetry.
        let tail_start = opt_start + settled_warmup;
        let max_lag = scaled_gcc_max_lag(end - tail_start, cfg.sample_rate_hz);
        let gcc = detect_gcc_phat_cepstrum_peaks(
            &stem.dry_l[tail_start..end],
            &stem.dry_r[tail_start..end],
            &stem.target_l[tail_start..end],
            &stem.target_r[tail_start..end],
            0,
            max_lag,
        );
        if gcc.phat_z > 6.5 && gcc.top_lag >= 4 {
            let scale_48k = 48_000.0 / cfg.sample_rate_hz.max(8_000.0);
            let moved = meta.moved_controls_from_default(&win.switch_opts, &win.u_norm);
            let u_scalar = moved.first().map_or(0.0_f32, |&c| win.u_norm[c]);
            doppler_delay_track_48k.push((u_scalar, (gcc.top_lag as f64) * scale_48k));
        }

        let mut win_cfg = *cfg;
        win_cfg.warmup_frames = settled_warmup;
        win_cfg.uatt_weights = uatt_weights;
        win_cfg.max_iters_per_setting = cfg.max_iters_per_setting.clamp(4, 16);

        let moved = meta.moved_controls_from_default(&win.switch_opts, &win.u_norm);
        let is_sw_flip = moved.iter().any(|&c| meta.is_switch(c));

        let win_stem = AfarsControlStem {
            stem_index: stem.stem_index,
            is_reference_pivot: false,
            is_sweep: true,
            enabled: stem.enabled,
            stem_weight: (stem.stem_weight * win.weight).max(1.0e-4),
            switch_opts: win.switch_opts,
            u_norm: win.u_norm,
            dry_l: &stem.dry_l[opt_start..end],
            dry_r: &stem.dry_r[opt_start..end],
            target_l: &stem.target_l[opt_start..end],
            target_r: &stem.target_r[opt_start..end],
            sweep_windows: &[],
            freeze_hold_window: stem.freeze_hold_window,
        };

        let (mut res, next_carry) = solve_single_setting_with_carry(
            board_model,
            &win_stem,
            target_ids,
            target_kinds,
            &prev_theta,
            &prev_z,
            carry,
            is_sw_flip,
            &win_cfg,
        )?;
        res.is_sweep = true;

        prev_theta.clone_from(&res.theta_hat_delta);
        for k in 0..AFARS_Z_HEAD_DIM {
            prev_z[k] = f64::from(res.z_head_hat_per_strip[0][k]);
        }
        carry = Some(next_carry);
        prev_end = end;
        window_results.push(res);
    }

    Ok(SweepRolloutOutput {
        window_results,
        dynamic_summary: SweepDynamicSummary {
            dominant_lfo_rate_hz: dom_hz,
            tau_up_sec: tau_up,
            tau_dn_sec: tau_dn,
            lfo_alpha_up_q8,
            lfo_alpha_dn_q8,
            doppler_delay_track_48k,
            freeze_mix_detected,
            has_freeze_hold,
        },
    })
}

#[cfg(test)]
mod tests {
    use core::f64::consts::TAU;

    use super::*;

    #[test]
    fn test_hilbert_inertia_quantization_and_freeze_mix_detector() {
        let q_fast = quantize_tau_sec_to_inertia_q8(0.01);
        let q_slow = quantize_tau_sec_to_inertia_q8(1.50);
        assert!(
            q_fast > q_slow,
            "faster inertia must map to larger alpha q8"
        );

        // Synthetic AM-modulated sweep stepping from 1.0 Hz to 6.5 Hz with asymmetric spin-up/down.
        let sr = 48_000.0;
        let n = 96_000; // 2.0 s
        let mut wet = vec![0.0_f64; n];
        let mut phase = 0.0_f64;
        let mut freq = 1.0_f64;
        for (i, sample) in wet.iter_mut().enumerate() {
            let t = (i as f64) / sr;
            let target_f = if t < 0.35 {
                1.0
            } else if t < 1.15 {
                6.5
            } else {
                1.0
            };
            let tau = if target_f > freq { 0.08 } else { 0.25 };
            let alpha = 1.0 - (-1.0 / (sr * tau)).exp();
            freq += alpha * (target_f - freq);
            phase += TAU * freq / sr;
            let carrier = (TAU * 440.0 * t).sin();
            *sample = carrier * (0.65 + 0.35 * phase.sin());
        }
        let (dom_hz, tau_up, tau_dn) = estimate_rotary_inertia_hilbert(&wet, &wet, sr);
        assert!(dom_hz > 1.2 && dom_hz < 8.0, "dom_hz={dom_hz}");
        assert!(tau_up.is_finite() && tau_dn.is_finite() && tau_up > 0.0 && tau_dn > 0.0);

        // Synthetic freeze hold: dry drops to near zero in hold window while wet rings on.
        let m = 4_096;
        let mut dry = vec![0.0_f64; m];
        let mut wet_f = vec![0.0_f64; m];
        for i in 0..m {
            let t = (i as f64) / sr;
            dry[i] = if i < 2_048 {
                0.5 * (TAU * 310.0 * t).sin()
            } else {
                0.002 * (TAU * 310.0 * t).sin()
            };
            wet_f[i] = 0.45 * (TAU * 520.0 * t + 1.1).cos();
        }
        let (has_freeze, mix) =
            detect_coherence_drop_freeze_mix(&dry, &wet_f, Some((2_048, 4_096)));
        assert!(
            has_freeze && mix > 0.75,
            "has_freeze={has_freeze} mix={mix}"
        );

        // Edge cases: auto-tail freeze detection (`None`), invalid inertia inputs, differential LFO.
        let (auto_f, _) = detect_coherence_drop_freeze_mix(&dry, &wet_f, None);
        assert!(auto_f);
        assert!(!detect_coherence_drop_freeze_mix(&dry[..128], &wet_f[..128], None).0);
        assert!(!detect_coherence_drop_freeze_mix(&dry, &wet_f, Some((10, 40))).0);
        assert_eq!(quantize_tau_sec_to_inertia_q8(f64::NAN), 255);
        assert_eq!(quantize_tau_sec_to_inertia_q8(0.0), 255);
        let dry_lfo: Vec<f64> = (0..12_288)
            .map(|i| 0.4 * (TAU * 330.0 * (i as f64) / sr).sin())
            .collect();
        let wet_lfo: Vec<f64> = dry_lfo
            .iter()
            .enumerate()
            .map(|(i, &x)| x * (0.7 + 0.3 * (TAU * 12.0 * (i as f64) / sr).sin()))
            .collect();
        assert!(has_differential_lfo_modulation(
            &dry_lfo, &dry_lfo, &wet_lfo, &wet_lfo, sr
        ));
        assert!(!has_differential_lfo_modulation(
            &dry_lfo, &dry_lfo, &dry_lfo, &dry_lfo, sr
        ));
        assert!(!has_differential_lfo_modulation(
            &dry_lfo[..256],
            &dry_lfo[..256],
            &wet_lfo[..256],
            &wet_lfo[..256],
            sr
        ));

        // Exercise fallback multi-control warm-state rollout (gap carry + opt_cap prefix carry +
        // short window skip + sliding GCC-PHAT delay tracking).
        let mut board = SonaV5ModelF64::new(sr);
        crate::solver::booster::set_strip_unity_passthrough(&mut board.strips[0]);
        board.strips[0].w_ro_lr[0][16] = 0.5;
        board.strips[0].w_ro_lr[1][16] = 0.5;
        let dry_sw: Vec<f64> = (0..3_200)
            .map(|i| {
                let t = (i as f64) / sr;
                0.3 * (TAU * 220.0 * t).sin() + 0.2 * (TAU * 910.0 * t).cos()
            })
            .collect();
        let tgt_sw: Vec<f64> = dry_sw.iter().map(|&x| 0.5 * x).collect();
        let wins = [
            SweepWindowSlice {
                start_frame: 0,
                end_frame: 120,
                switch_opts: [0; 16],
                u_norm: [0.0; 16],
                weight: 1.0,
            },
            SweepWindowSlice {
                start_frame: 128,
                end_frame: 1_280,
                switch_opts: [0; 16],
                u_norm: [
                    0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                ],
                weight: 1.0,
            },
            SweepWindowSlice {
                start_frame: 1_600,
                end_frame: 3_000,
                switch_opts: [0; 16],
                u_norm: [
                    0.8, -0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                ],
                weight: 1.0,
            },
        ];
        let stem = AfarsControlStem {
            stem_index: 1,
            is_reference_pivot: false,
            is_sweep: true,
            enabled: true,
            stem_weight: 1.0,
            switch_opts: [0; 16],
            u_norm: [0.0; 16],
            dry_l: &dry_sw,
            dry_r: &dry_sw,
            target_l: &tgt_sw,
            target_r: &tgt_sw,
            sweep_windows: &wins,
            freeze_hold_window: None,
        };
        let meta = AfarsControlMeta {
            num_controls: 2,
            ..AfarsControlMeta::default()
        };
        let kinds = [AfarsTargetKind::Slot31 { ch: 0 }];
        let ids = [AfarsTargetId::encode(kinds[0]).unwrap()];
        let out = solve_mode_a_sweep_stem_warm_state(
            &board,
            &stem,
            &meta,
            &ids,
            &kinds,
            &[],
            &[0.0; AFARS_Z_HEAD_DIM],
            &AfarsHomotopyConfig {
                tier: Tier::Lite,
                sample_rate_hz: sr,
                oversample_factor: 1,
                max_iters_per_setting: 2,
                max_eval_frames: 640,
                ..AfarsHomotopyConfig::default()
            },
        )
        .unwrap();
        assert_eq!(out.window_results.len(), 2);
        assert!(out.window_results.iter().all(|r| r.is_sweep));
    }
}
