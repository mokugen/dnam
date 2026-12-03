#![forbid(unsafe_code)]
//! Stage-C Log-`u8` LFO Speed-Transition Inertia Fitter (`solver::stage_c_knobs::lfo_inertia`).
//!
//! Fits asymmetric acceleration/deceleration time constants `(alpha_up_q8, alpha_dn_q8)` directly on
//! the canonical `LOG_INERTIA_ALPHA_3K_LUT` manifold (`alpha(q) = 2^(-16*(255-q)/255)`) from `O1..O4`
//! / `u_1` step or ramp transitions, including smooth `0 Hz` Brake deceleration (`r[train.pipeline.control-projection-fit]`).

use core::f64::consts::TAU;

use dnam_vm::math::LOG_INERTIA_ALPHA_3K_LUT;

use crate::stimulus::physics_probe::lfo_tracker::butterworth4_25hz_decimate_32;

const SR_DECIM_HZ: f64 = 1_500.0; // 48_000 / 32
const SR_3K_HZ: f64 = 3_000.0;

/// Quantized `LOG_INERTIA_ALPHA_3K_LUT` per-LFO acceleration and deceleration fit for Stage C.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct StageCLfoInertiaFit {
    /// Quantized Log-`u8` acceleration (`Slow -> Fast`) indices `[0..255]`.
    pub alpha_up_q8: [u8; 4],
    /// Quantized Log-`u8` deceleration (`Fast -> Slow / Brake`) indices `[0..255]`.
    pub alpha_dn_q8: [u8; 4],
    /// Exact hydrated `3 kHz` acceleration coefficients from `LOG_INERTIA_ALPHA_3K_LUT`.
    pub alpha_up_3k: [f32; 4],
    /// Exact hydrated `3 kHz` deceleration coefficients from `LOG_INERTIA_ALPHA_3K_LUT`.
    pub alpha_dn_3k: [f32; 4],
    /// Per-lane flags indicating observed deceleration toward `0 Hz` Brake.
    pub brake_to_zero_detected: [bool; 4],
}

impl Default for StageCLfoInertiaFit {
    fn default() -> Self {
        Self {
            alpha_up_q8: [239; 4],
            alpha_dn_q8: [223; 4],
            alpha_up_3k: [LOG_INERTIA_ALPHA_3K_LUT[239]; 4],
            alpha_dn_3k: [LOG_INERTIA_ALPHA_3K_LUT[223]; 4],
            brake_to_zero_detected: [false; 4],
        }
    }
}

/// Converts a continuous time constant `tau_s` (seconds) to an exact `3 kHz` one-pole slew coefficient.
#[inline]
#[must_use]
pub(crate) fn alpha_3k_from_tau_seconds(tau_s: f64) -> f32 {
    if !tau_s.is_finite() || tau_s <= 0.0 {
        return 1.0;
    }
    let a = 1.0 - (-1.0 / (SR_3K_HZ * tau_s)).exp();
    (a as f32).clamp(LOG_INERTIA_ALPHA_3K_LUT[0], 1.0)
}

/// Converts a `3 kHz` one-pole coefficient into its physical time constant `tau_s` in seconds.
#[inline]
#[must_use]
pub(crate) fn tau_seconds_from_alpha_3k(alpha_3k: f32) -> f64 {
    let a = f64::from(alpha_3k).clamp(f64::from(LOG_INERTIA_ALPHA_3K_LUT[0]), 1.0);
    if a >= 1.0 - 1.0e-7 {
        0.0
    } else {
        -1.0 / (SR_3K_HZ * (1.0 - a).ln())
    }
}

/// Quantizes `alpha_3k` to the closest `LOG_INERTIA_ALPHA_3K_LUT` index in log-`alpha` space.
#[must_use]
pub(crate) fn quantize_alpha_3k_to_q8(alpha_3k: f32) -> u8 {
    if !alpha_3k.is_finite() || alpha_3k <= LOG_INERTIA_ALPHA_3K_LUT[0] {
        return 0;
    }
    if alpha_3k >= 1.0 {
        return 255;
    }
    let target_ln = f64::from(alpha_3k).ln();
    let mut best_q = 0u8;
    let mut best_err = f64::INFINITY;
    for (q, &cand) in LOG_INERTIA_ALPHA_3K_LUT.iter().enumerate() {
        let err = (f64::from(cand).ln() - target_ln).abs();
        if err < best_err {
            best_err = err;
            best_q = q as u8;
        }
    }
    best_q
}

#[inline]
fn hydrate_3k_to_obs_alpha(alpha_3k: f32, obs_sr_hz: f64) -> f64 {
    let a = f64::from(alpha_3k).clamp(f64::from(LOG_INERTIA_ALPHA_3K_LUT[0]), 1.0);
    if a >= 1.0 - 1.0e-7 {
        1.0
    } else {
        1.0 - (1.0 - a).powf(SR_3K_HZ / obs_sr_hz.max(1.0))
    }
}

/// Scores `(c + a*cos(phi) + b*sin(phi))` least-squares variance explained (`R^2`) of `obs` under
/// an exponential frequency slew `f_start_hz -> f_end_hz` starting at `switch_idx` with `alpha_3k`.
fn score_candidate_inertia_r2(
    obs: &[f64],
    obs_var: f64,
    obs_sr_hz: f64,
    f_start_hz: f64,
    f_end_hz: f64,
    switch_idx: usize,
    alpha_3k: f32,
) -> f64 {
    let n = obs.len();
    if n < 16 || obs_var <= 1.0e-18 {
        return 0.0;
    }
    let alpha_obs = hydrate_3k_to_obs_alpha(alpha_3k, obs_sr_hz);
    let dt = 1.0 / obs_sr_hz;
    let mut f_cur = f_start_hz.max(0.0);
    let mut phase = 0.0_f64;

    // Accumulate 3x3 normal equations for basis [1, cos(phi), sin(phi)] -> obs.
    let (mut s1c, mut s1s, mut scc, mut scs, mut sss) = (0.0, 0.0, 0.0, 0.0, 0.0);
    let (mut sy1, mut syc, mut sys, mut sy2) = (0.0, 0.0, 0.0, 0.0);
    for (idx, &y) in obs.iter().enumerate() {
        if idx >= switch_idx {
            f_cur += alpha_obs * (f_end_hz.max(0.0) - f_cur);
        }
        let (sin_p, cos_p) = phase.sin_cos();
        phase += TAU * f_cur * dt;
        s1c += cos_p;
        s1s += sin_p;
        scc += cos_p * cos_p;
        scs += cos_p * sin_p;
        sss += sin_p * sin_p;
        sy1 += y;
        syc += y * cos_p;
        sys += y * sin_p;
        sy2 += y * y;
    }
    let nf = n as f64;
    let mut a = [
        [nf, s1c, s1s],
        [s1c, scc + 1.0e-9, scs],
        [s1s, scs, sss + 1.0e-9],
    ];
    let mut b = [sy1, syc, sys];
    // 3x3 Gaussian elimination with partial pivoting
    for col in 0..3 {
        let mut piv = col;
        for row in (col + 1)..3 {
            if a[row][col].abs() > a[piv][col].abs() {
                piv = row;
            }
        }
        if a[piv][col].abs() <= 1.0e-15 {
            return 0.0;
        }
        a.swap(col, piv);
        b.swap(col, piv);
        let inv = 1.0 / a[col][col];
        for row in (col + 1)..3 {
            let f = a[row][col] * inv;
            for k in col..3 {
                a[row][k] -= f * a[col][k];
            }
            b[row] -= f * b[col];
        }
    }
    let x2 = b[2] / a[2][2];
    let x1 = (b[1] - a[1][2] * x2) / a[1][1];
    let x0 = (b[0] - a[0][1] * x1 - a[0][2] * x2) / a[0][0];

    let expl = x0 * sy1 + x1 * syc + x2 * sys;
    let mean_y = sy1 / nf;
    let total_centered = (sy2 - nf * mean_y * mean_y).max(1.0e-18);
    let resid = (sy2 - expl).max(0.0);
    (1.0 - resid / total_centered).clamp(0.0, 1.0)
}

/// Fits the quantized `LOG_INERTIA_ALPHA_3K_LUT` index `q8` (`0..=255`) and implied time constant
/// `tau_s` from a decimated `1.5 kHz` observable trace undergoing a step `f_start_hz -> f_end_hz`.
#[must_use]
pub(crate) fn fit_lfo_transition_inertia_q8(
    obs_1k5: &[f64],
    f_start_hz: f64,
    f_end_hz: f64,
    switch_idx_hint: Option<usize>,
) -> (u8, f64) {
    let n = obs_1k5.len();
    if n < 64 || (f_start_hz - f_end_hz).abs() < 0.05 {
        return (
            239,
            tau_seconds_from_alpha_3k(LOG_INERTIA_ALPHA_3K_LUT[239]),
        );
    }
    let nf = n as f64;
    let mean = obs_1k5.iter().sum::<f64>() / nf;
    let var = obs_1k5
        .iter()
        .map(|&v| (v - mean) * (v - mean))
        .sum::<f64>()
        / nf;
    if var <= 1.0e-12 {
        return (
            239,
            tau_seconds_from_alpha_3k(LOG_INERTIA_ALPHA_3K_LUT[239]),
        );
    }

    let step_candidates: Vec<usize> = if let Some(hint) = switch_idx_hint {
        let max_sw = n.saturating_sub(16).max(8);
        let lo = hint.saturating_sub(375).max(8).min(max_sw);
        let hi = (hint + 375).min(max_sw).max(lo);
        let mut cands: Vec<usize> = (lo..=hi).step_by(25).collect();
        let clamped_hint = hint.min(max_sw);
        if !cands.contains(&clamped_hint) {
            cands.push(clamped_hint);
        }
        cands
    } else {
        let lo = (n / 12).max(8);
        let hi = (n * 5 / 6).max(lo + 1);
        let stride = ((hi - lo) / 16).max(1);
        (lo..hi).step_by(stride).collect()
    };

    // Coarse search across full LUT [0..=255] every 4 steps + best switch index, followed by local refinement.
    let (mut best_q, mut best_sw, mut best_r2) = (239u8, step_candidates[0], -1.0_f64);
    for &sw in &step_candidates {
        for q in (0..=255_usize).step_by(4).chain(core::iter::once(255)) {
            let r2 = score_candidate_inertia_r2(
                obs_1k5,
                var,
                SR_DECIM_HZ,
                f_start_hz,
                f_end_hz,
                sw,
                LOG_INERTIA_ALPHA_3K_LUT[q],
            );
            if r2 > best_r2 {
                best_r2 = r2;
                best_q = q as u8;
                best_sw = sw;
            }
        }
    }
    let fine_lo = usize::from(best_q).saturating_sub(4);
    let fine_hi = (usize::from(best_q) + 4).min(255);
    for q in fine_lo..=fine_hi {
        let r2 = score_candidate_inertia_r2(
            obs_1k5,
            var,
            SR_DECIM_HZ,
            f_start_hz,
            f_end_hz,
            best_sw,
            LOG_INERTIA_ALPHA_3K_LUT[q],
        );
        if r2 > best_r2 {
            best_r2 = r2;
            best_q = q as u8;
        }
    }
    (
        best_q,
        tau_seconds_from_alpha_3k(LOG_INERTIA_ALPHA_3K_LUT[usize::from(best_q)]),
    )
}

fn audio_to_decimated_log_env(dry: Option<&[f32]>, wet: &[f32]) -> Vec<f64> {
    if wet.len() < 256 {
        return Vec::new();
    }
    let wp: Vec<f64> = wet
        .iter()
        .map(|&v| {
            let f = f64::from(v);
            f * f
        })
        .collect();
    let wp_dec = butterworth4_25hz_decimate_32(&wp);
    if wp_dec.len() < 64 {
        return Vec::new();
    }
    let mean_w = (wp_dec.iter().sum::<f64>() / (wp_dec.len() as f64)).max(1.0e-12);
    let eps = 1.0e-4 * mean_w;
    if let Some(d) = dry
        && d.len() >= wet.len()
    {
        let dp: Vec<f64> = d[..wet.len()]
            .iter()
            .map(|&v| {
                let f = f64::from(v);
                f * f
            })
            .collect();
        let dp_dec = butterworth4_25hz_decimate_32(&dp);
        let mean_d = (dp_dec.iter().sum::<f64>() / (dp_dec.len().max(1) as f64)).max(1.0e-12);
        let eps_d = 1.0e-4 * mean_d;
        return wp_dec
            .iter()
            .zip(&dp_dec)
            .map(|(&w, &dr)| (w.max(0.0) + eps).ln() - (dr.max(0.0) + eps_d).ln())
            .collect();
    }
    wp_dec.iter().map(|&w| (w.max(0.0) + eps).ln()).collect()
}

/// Extracts Stage-C Log-`u8` inertia coefficients (`alpha_up_q8`, `alpha_dn_q8`) from speed-switch
/// / knob-step audio traces (`Slow -> Fast` and `Fast -> Slow / 0 Hz Brake`).
#[cfg(test)]
#[must_use]
pub(crate) fn fit_stage_c_lfo_inertia_from_traces(
    up_wet: Option<&[f32]>,
    dn_wet: Option<&[f32]>,
    dry_up: Option<&[f32]>,
    dry_dn: Option<&[f32]>,
    f_lo_hz: f64,
    f_hi_hz: f64,
) -> StageCLfoInertiaFit {
    let mut out = StageCLfoInertiaFit::default();
    let default_up = quantize_alpha_3k_to_q8(alpha_3k_from_tau_seconds(0.02));
    out.alpha_up_q8 = [default_up; 4];
    out.alpha_up_3k = [LOG_INERTIA_ALPHA_3K_LUT[usize::from(default_up)]; 4];
    if let Some(w_up) = up_wet {
        let obs = audio_to_decimated_log_env(dry_up, w_up);
        if obs.len() >= 64 {
            let (q_up, _) = fit_lfo_transition_inertia_q8(&obs, f_lo_hz, f_hi_hz, None);
            out.alpha_up_q8[0] = q_up;
            out.alpha_up_3k[0] = LOG_INERTIA_ALPHA_3K_LUT[usize::from(q_up)];
        }
    }
    if let Some(w_dn) = dn_wet {
        let obs = audio_to_decimated_log_env(dry_dn, w_dn);
        if obs.len() >= 64 {
            let (q_dn, _) = fit_lfo_transition_inertia_q8(&obs, f_hi_hz, f_lo_hz, None);
            out.alpha_dn_q8[0] = q_dn;
            out.alpha_dn_3k[0] = LOG_INERTIA_ALPHA_3K_LUT[usize::from(q_dn)];
            if f_lo_hz <= 0.05 {
                out.brake_to_zero_detected[0] = true;
            }
        }
    }
    out
}

fn estimate_window_dom_hz(obs: &[f64]) -> (f64, f64, f64) {
    let n = obs.len();
    if n < 64 {
        return (0.0, 0.0, 0.0);
    }
    let nf = (n - 1).max(1) as f64;
    let mean = obs.iter().sum::<f64>() / (n as f64);
    let ac_var = obs
        .iter()
        .map(|&v| {
            let d = v - mean;
            d * d
        })
        .sum::<f64>()
        / (n as f64);
    if ac_var < 1.0e-7 {
        return (0.0, 0.0, ac_var);
    }
    let mut freqs = Vec::with_capacity(64);
    let mut pows = Vec::with_capacity(64);
    let mut best_idx = 0_usize;
    let mut best_pow = 0.0_f64;
    let mut sum_pow = 0.0_f64;
    let mut hz = 0.25_f64;
    while hz <= 16.0 {
        let w = TAU * hz / SR_DECIM_HZ;
        let (mut re, mut im) = (0.0_f64, 0.0_f64);
        for (i, &v) in obs.iter().enumerate() {
            let hann = 0.5 * (1.0 - (TAU * (i as f64) / nf).cos());
            let (s, c) = (w * (i as f64)).sin_cos();
            re += (v - mean) * hann * c;
            im -= (v - mean) * hann * s;
        }
        let p = re * re + im * im;
        if p > best_pow {
            best_pow = p;
            best_idx = pows.len();
        }
        freqs.push(hz);
        pows.push(p);
        sum_pow += p;
        hz += 0.25;
    }
    let avg = (sum_pow / (pows.len().max(1) as f64)).max(1.0e-18);
    let snr = best_pow / avg;
    if snr >= 2.2 {
        let refined = if best_idx > 0 && best_idx + 1 < pows.len() {
            let y0 = pows[best_idx - 1];
            let y1 = pows[best_idx];
            let y2 = pows[best_idx + 1];
            let den = 2.0 * (y0 - 2.0 * y1 + y2);
            let frac = if den.abs() > 1.0e-12 {
                ((y0 - y2) / den).clamp(-0.5, 0.5)
            } else {
                0.0
            };
            freqs[best_idx] + frac * 0.25
        } else {
            freqs[best_idx]
        };
        (refined, snr, ac_var)
    } else {
        (0.0, snr, ac_var)
    }
}

#[derive(Clone, Copy)]
struct RateTransitionSegment {
    start_idx: usize,
    end_idx: usize,
    switch_rel: usize,
    f_start_hz: f64,
    f_end_hz: f64,
}

fn detect_rate_transitions(obs: &[f64]) -> Vec<RateTransitionSegment> {
    let n = obs.len();
    let w_len = 1_500_usize.min(n / 3);
    let hop = 150_usize.min((w_len / 2).max(32));
    if w_len < 96 || n < w_len + hop {
        return Vec::new();
    }
    let mut raw: Vec<(usize, f64, f64)> = Vec::new();
    let mut peak_ac_var = 0.0_f64;
    let mut pos = 0_usize;
    while pos + w_len <= n {
        let (f_dom, _, ac_var) = estimate_window_dom_hz(&obs[pos..pos + w_len]);
        peak_ac_var = peak_ac_var.max(ac_var);
        raw.push((pos + w_len / 2, f_dom, ac_var));
        pos += hop;
    }
    let traj: Vec<(usize, f64)> = raw
        .into_iter()
        .map(|(c, f_dom, ac_var)| {
            if ac_var < 0.15 * peak_ac_var || (f_dom <= 0.25 && ac_var < 0.50 * peak_ac_var) {
                (c, 0.0)
            } else {
                (c, f_dom)
            }
        })
        .collect();
    if traj.len() < 3 {
        return Vec::new();
    }

    let mut out = Vec::new();
    let mut best_up: Option<(f64, RateTransitionSegment)> = None;
    let mut best_dn: Option<(f64, RateTransitionSegment)> = None;
    for i in 1..traj.len().saturating_sub(1) {
        let f_prev = traj[i - 1].1;
        let f_cur = traj[i].1;
        let f_next = traj[i + 1].1;
        let seg_start = traj[i.saturating_sub(2)].0.saturating_sub(w_len / 2);
        let sw_rel = traj[i].0.saturating_sub(seg_start);

        if f_next > f_prev + 0.55 && f_prev > 0.1 {
            // Track forward up to ~3.0 s (`30` hops) to capture slow acceleration settling.
            let end_k = (i + 30).min(traj.len() - 1);
            let mut f_settled = f_next;
            let mut k_settled = i + 1;
            for (k, &(_, fk)) in traj.iter().enumerate().take(end_k + 1).skip(i + 1) {
                if fk >= f_settled {
                    f_settled = fk;
                    k_settled = k;
                }
            }
            let seg_end = (traj[k_settled].0 + w_len / 2).min(n);
            let delta = f_settled - f_prev;
            if seg_end > seg_start + 64
                && delta > 0.55
                && best_up.as_ref().is_none_or(|b| delta > b.0)
            {
                best_up = Some((
                    delta,
                    RateTransitionSegment {
                        start_idx: seg_start,
                        end_idx: seg_end,
                        switch_rel: sw_rel,
                        f_start_hz: f_prev,
                        f_end_hz: f_settled,
                    },
                ));
            }
        } else if (f_next < f_prev - 0.55 || (f_cur < f_prev - 0.35 && f_next == 0.0))
            && f_prev > 0.25
        {
            // Track forward up to ~6.0 s (`60` hops) to capture long rotary deceleration tails.
            let end_k = (i + 60).min(traj.len() - 1);
            let mut f_settled = f_next;
            let mut k_settled = i + 1;
            for (k, &(_, fk)) in traj.iter().enumerate().take(end_k + 1).skip(i + 1) {
                if fk <= f_settled {
                    f_settled = fk;
                    k_settled = k;
                }
            }
            let seg_end = (traj[k_settled].0 + w_len / 2).min(n);
            let mag = f_prev - f_settled;
            if seg_end > seg_start + 64 && mag > 0.55 && best_dn.as_ref().is_none_or(|b| mag > b.0)
            {
                best_dn = Some((
                    mag,
                    RateTransitionSegment {
                        start_idx: seg_start,
                        end_idx: seg_end,
                        switch_rel: sw_rel,
                        f_start_hz: f_prev,
                        f_end_hz: f_settled,
                    },
                ));
            }
        }
    }
    if let Some((_, u)) = best_up {
        out.push(u);
    }
    if let Some((_, d)) = best_dn {
        out.push(d);
    }
    out
}

/// Evaluates Stage-C LFO transition inertia from `MODE_A_SWEEP` wet/dry trajectories across
/// active LFO channels `0..4`, detecting real upward/downward speed-switch transitions rather
/// than splitting blindly at `n / 2`.
#[must_use]
pub(super) fn fit_stage_c_lfo_inertia_from_sweeps(
    sweeps: &[super::collect::ModeASweepStem],
    dry_lr: &[[f32; 2]],
    lfo_freqs_hz: &[f32],
) -> Option<StageCLfoInertiaFit> {
    let mut active_lfos = [0.0_f64; 4];
    let mut num_active = 0_usize;
    for &f in lfo_freqs_hz {
        if f.is_finite() && f > 0.15 && num_active < 4 {
            active_lfos[num_active] = f64::from(f);
            num_active += 1;
        }
    }
    if dry_lr.len() < 4_800 {
        return None;
    }

    let mut out = StageCLfoInertiaFit::default();
    let mut matched_any_transition = false;

    for sweep in sweeps {
        if sweep.n_active < 4_800 {
            continue;
        }
        let n = sweep.n_active.min(dry_lr.len()).min(sweep.wet_lr.len());
        let dry_l: Vec<f32> = dry_lr[..n].iter().map(|lr| lr[0]).collect();
        let wet_l: Vec<f32> = sweep.wet_lr[..n].iter().map(|lr| lr[0]).collect();
        let wet_r: Vec<f32> = sweep.wet_lr[..n].iter().map(|lr| lr[1]).collect();
        let dry_r: Vec<f32> = dry_lr[..n].iter().map(|lr| lr[1]).collect();
        let obs_l = audio_to_decimated_log_env(Some(&dry_l), &wet_l);
        let obs_r = audio_to_decimated_log_env(Some(&dry_r), &wet_r);
        let obs_ild: Vec<f64> = obs_l.iter().zip(&obs_r).map(|(&l, &r)| l - r).collect();

        for obs in [&obs_l, &obs_ild] {
            if obs.len() < 128 {
                continue;
            }
            let mean_o = obs.iter().sum::<f64>() / (obs.len() as f64);
            let var_o = obs
                .iter()
                .map(|&v| (v - mean_o) * (v - mean_o))
                .sum::<f64>()
                / (obs.len() as f64);
            if var_o < 1.0e-5 {
                continue;
            }
            for tr in detect_rate_transitions(obs) {
                matched_any_transition = true;
                let seg = &obs[tr.start_idx..tr.end_idx];
                let (q, _) = fit_lfo_transition_inertia_q8(
                    seg,
                    tr.f_start_hz,
                    tr.f_end_hz,
                    Some(tr.switch_rel),
                );
                let is_up = tr.f_end_hz > tr.f_start_hz;
                // Assign to nearest active LFO channel `0..num_active.max(1)` or broadcast if shared.
                let lane_count = num_active.clamp(1, 4);
                let mut best_lane = 0_usize;
                if num_active > 1 {
                    let mut best_d = f64::INFINITY;
                    for (lane, &lf) in active_lfos.iter().enumerate().take(num_active) {
                        let d = (lf - tr.f_start_hz).abs().min((lf - tr.f_end_hz).abs());
                        if d < best_d {
                            best_d = d;
                            best_lane = lane;
                        }
                    }
                    if is_up {
                        out.alpha_up_q8[best_lane] = q;
                        out.alpha_up_3k[best_lane] = LOG_INERTIA_ALPHA_3K_LUT[usize::from(q)];
                    } else {
                        out.alpha_dn_q8[best_lane] = q;
                        out.alpha_dn_3k[best_lane] = LOG_INERTIA_ALPHA_3K_LUT[usize::from(q)];
                        if tr.f_end_hz <= 0.20 {
                            out.brake_to_zero_detected[best_lane] = true;
                        }
                    }
                } else {
                    for lane in 0..lane_count {
                        if is_up {
                            out.alpha_up_q8[lane] = q;
                            out.alpha_up_3k[lane] = LOG_INERTIA_ALPHA_3K_LUT[usize::from(q)];
                        } else {
                            out.alpha_dn_q8[lane] = q;
                            out.alpha_dn_3k[lane] = LOG_INERTIA_ALPHA_3K_LUT[usize::from(q)];
                            if tr.f_end_hz <= 0.20 {
                                out.brake_to_zero_detected[lane] = true;
                            }
                        }
                    }
                }
            }
        }
    }

    // Fall back when two distinct stationary LFO frequencies exist without an intra-sweep transition.
    if !matched_any_transition {
        let f_lo = active_lfos[..num_active]
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min);
        let f_hi = active_lfos[..num_active]
            .iter()
            .copied()
            .fold(0.0_f64, f64::max);
        if !f_lo.is_finite() || f_hi <= f_lo + 0.1 {
            return (num_active > 0).then_some(out);
        }
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synth_step_observable(
        len_1k5: usize,
        switch_idx: usize,
        f_start: f64,
        f_end: f64,
        tau_s: f64,
        phase0: f64,
    ) -> (Vec<f64>, u8) {
        let a3k = alpha_3k_from_tau_seconds(tau_s);
        let q = quantize_alpha_3k_to_q8(a3k);
        let a_obs = hydrate_3k_to_obs_alpha(LOG_INERTIA_ALPHA_3K_LUT[usize::from(q)], SR_DECIM_HZ);
        let mut f = f_start;
        let mut phi = phase0;
        let mut out = Vec::with_capacity(len_1k5);
        for i in 0..len_1k5 {
            if i >= switch_idx {
                f += a_obs * (f_end - f);
            }
            out.push(0.45 * phi.cos());
            phi += TAU * f / SR_DECIM_HZ;
        }
        (out, q)
    }

    #[test]
    fn test_quantize_roundtrip_and_asymmetric_horn_inertia_fit() {
        for q in [0_u8, 64, 128, 172, 223, 255] {
            assert_eq!(
                quantize_alpha_3k_to_q8(LOG_INERTIA_ALPHA_3K_LUT[usize::from(q)]),
                q
            );
        }
        // Slow -> Fast (0.8 Hz -> 6.5 Hz) with tau_up = 0.65 s
        let (up_obs, true_up_q) = synth_step_observable(6_000, 1_500, 0.8, 6.5, 0.65, 0.4);
        let (fit_up_q, fit_up_tau) = fit_lfo_transition_inertia_q8(&up_obs, 0.8, 6.5, Some(1_500));
        assert!(
            fit_up_q.abs_diff(true_up_q) <= 2,
            "up fit q={fit_up_q} (tau={fit_up_tau:.3}s) vs true {true_up_q}"
        );

        // Fast -> 0 Hz Brake (6.5 Hz -> 0.0 Hz) with tau_dn = 1.60 s
        let (dn_obs, true_dn_q) = synth_step_observable(7_500, 1_500, 6.5, 0.0, 1.60, -0.7);
        let (fit_dn_q, fit_dn_tau) = fit_lfo_transition_inertia_q8(&dn_obs, 6.5, 0.0, None);
        assert!(
            fit_dn_q.abs_diff(true_dn_q) <= 4,
            "brake fit q={fit_dn_q} (tau={fit_dn_tau:.3}s) vs true {true_dn_q}"
        );
    }

    #[test]
    fn test_stage_c_lfo_inertia_from_audio_traces_with_brake() {
        let n = 4 * 48_000;
        let dry: Vec<f32> = (0..n)
            .map(|i| 0.35 * (TAU * 330.0 * (i as f64) / 48_000.0).sin() as f32)
            .collect();
        let a_dn = alpha_3k_from_tau_seconds(1.1);
        let true_q = quantize_alpha_3k_to_q8(a_dn);
        let a48 = hydrate_3k_to_obs_alpha(LOG_INERTIA_ALPHA_3K_LUT[usize::from(true_q)], 48_000.0);
        let mut f = 5.5_f64;
        let mut phi = 0.2_f64;
        let mut wet_dn = vec![0.0_f32; n];
        for i in 0..n {
            if i >= n / 4 {
                f += a48 * (0.0 - f);
            }
            let am = 1.0 + 0.35 * phi.cos();
            wet_dn[i] = (am * f64::from(dry[i])) as f32;
            phi += TAU * f / 48_000.0;
        }
        let fit =
            fit_stage_c_lfo_inertia_from_traces(None, Some(&wet_dn), None, Some(&dry), 0.0, 5.5);
        assert!(fit.brake_to_zero_detected[0]);
        assert!(
            fit.alpha_dn_q8[0].abs_diff(true_q) <= 5,
            "audio trace brake fit q={} vs true {true_q}",
            fit.alpha_dn_q8[0]
        );
    }

    #[test]
    fn test_fit_stage_c_lfo_inertia_from_sweeps_detects_non_midpoint_rate_transitions() {
        use super::super::collect::ModeASweepStem;
        use super::super::sweep_windows::ModeASweepSchedule;

        let n = 6 * 48_000;
        let dry_lr: Vec<[f32; 2]> = (0..n)
            .map(|i| {
                let s = 0.35 * (TAU * 330.0 * (i as f64) / 48_000.0).sin() as f32;
                [s, s]
            })
            .collect();
        // Upward transition near 20% (1.2 -> 5.4 Hz, tau=0.25s), downward brake near 55% (5.4 -> 0 Hz, tau=0.30s).
        let a_up = alpha_3k_from_tau_seconds(0.25);
        let a_dn = alpha_3k_from_tau_seconds(0.30);
        let q_up_true = quantize_alpha_3k_to_q8(a_up);
        let q_dn_true = quantize_alpha_3k_to_q8(a_dn);
        let au48 =
            hydrate_3k_to_obs_alpha(LOG_INERTIA_ALPHA_3K_LUT[usize::from(q_up_true)], 48_000.0);
        let ad48 =
            hydrate_3k_to_obs_alpha(LOG_INERTIA_ALPHA_3K_LUT[usize::from(q_dn_true)], 48_000.0);
        let mut f = 1.2_f64;
        let mut phi = 0.0_f64;
        let mut wet_lr = Vec::with_capacity(n);
        let sw_up = (n * 20) / 100;
        let sw_dn = (n * 55) / 100;
        for i in 0..n {
            if i >= sw_dn {
                f += ad48 * (0.0 - f);
            } else if i >= sw_up {
                f += au48 * (5.4 - f);
            }
            let am = 1.0 + 0.32 * phi.cos();
            wet_lr.push([(am * f64::from(dry_lr[i][0])) as f32; 2]);
            phi += TAU * f / 48_000.0;
        }
        let sweep = ModeASweepStem {
            n_active: n,
            wet_lr,
            schedule: ModeASweepSchedule {
                m_max: 2,
                per_ctrl_knots: vec![vec![0.0, 1.0]],
                per_ctrl_is_switch: vec![false],
            },
        };
        let fit = fit_stage_c_lfo_inertia_from_sweeps(&[sweep], &dry_lr, &[1.2, 5.4])
            .expect("non-midpoint sweep transitions detected");
        assert!(fit.brake_to_zero_detected.iter().any(|&b| b));
        assert!(
            fit.alpha_up_q8[0].abs_diff(q_up_true) <= 12
                || fit.alpha_up_q8[1].abs_diff(q_up_true) <= 12,
            "expected up q near {q_up_true}, got {:?}",
            fit.alpha_up_q8
        );
        assert!(
            fit.alpha_dn_q8[0].abs_diff(q_dn_true) <= 12
                || fit.alpha_dn_q8[1].abs_diff(q_dn_true) <= 12,
            "expected dn q near {q_dn_true}, got {:?}",
            fit.alpha_dn_q8
        );
    }

    #[test]
    fn test_slow_rotary_inertia_q34_q39_q53_and_no_transition_plateau() {
        // 4.0 s decel (6.4 -> 0.8 Hz, q ~ 39)
        let (obs_4s, q_4s) = synth_step_observable(12_000, 1_500, 6.4, 0.8, 4.0, 0.2);
        assert!(q_4s.abs_diff(39) <= 1, "expected q_4s ~ 39, got {q_4s}");
        let (fit_4s, tau_4s) = fit_lfo_transition_inertia_q8(&obs_4s, 6.4, 0.8, Some(1_500));
        assert!(
            fit_4s.abs_diff(39) <= 2,
            "4.0 s decel fit q={fit_4s} (tau={tau_4s:.3}s) vs q=39"
        );

        // 5.0 s decel (5.7 -> 0.68 Hz, q ~ 34)
        let (obs_5s, q_5s) = synth_step_observable(13_500, 1_500, 5.7, 0.68, 5.0, -0.5);
        assert!(q_5s.abs_diff(34) <= 1, "expected q_5s ~ 34, got {q_5s}");
        let (fit_5s, tau_5s) = fit_lfo_transition_inertia_q8(&obs_5s, 5.7, 0.68, Some(1_500));
        assert!(
            fit_5s.abs_diff(34) <= 2,
            "5.0 s decel fit q={fit_5s} (tau={tau_5s:.3}s) vs q=34"
        );

        // 2.2 s accel (0.68 -> 5.7 Hz, q ~ 53)
        let (obs_22s, q_22s) = synth_step_observable(9_000, 1_500, 0.68, 5.7, 2.2, 0.9);
        assert!(q_22s.abs_diff(53) <= 1, "expected q_22s ~ 53, got {q_22s}");
        let (fit_22s, tau_22s) = fit_lfo_transition_inertia_q8(&obs_22s, 0.68, 5.7, Some(1_500));
        assert!(
            fit_22s.abs_diff(53) <= 2,
            "2.2 s accel fit q={fit_22s} (tau={tau_22s:.3}s) vs q=53"
        );

        // Constant 1.3 Hz plateau + deterministic ripple -> default q=239, zero rate transitions.
        let plateau: Vec<f64> = (0..6_000)
            .map(|i| {
                let t = (i as f64) / SR_DECIM_HZ;
                0.45 * (TAU * 1.3 * t).cos() + 0.01 * ((i % 7) as f64 - 3.0)
            })
            .collect();
        let (fit_plat, _) = fit_lfo_transition_inertia_q8(&plateau, 1.3, 1.3, None);
        assert_eq!(fit_plat, 239);
        assert!(detect_rate_transitions(&plateau).is_empty());
    }

    #[test]
    fn test_log_u8_zero_instant_step_fit() {
        assert_eq!(alpha_3k_from_tau_seconds(0.0), 1.0);
        assert_eq!(quantize_alpha_3k_to_q8(1.0), 255);
        assert_eq!(
            tau_seconds_from_alpha_3k(LOG_INERTIA_ALPHA_3K_LUT[255]),
            0.0
        );
        let (obs, true_q) = synth_step_observable(6_000, 1_500, 0.8, 6.5, 0.0, 0.25);
        assert_eq!(true_q, 255);
        let (fit_q, fit_tau) = fit_lfo_transition_inertia_q8(&obs, 0.8, 6.5, Some(1_500));
        assert!(
            fit_q >= 253,
            "instant zero-inertia step fit q={fit_q} (tau={fit_tau:.5}s) vs true {true_q}"
        );
    }
}
