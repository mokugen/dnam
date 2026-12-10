#![forbid(unsafe_code)]
//! Causal black-box deadtime and first-arrival polarity estimation for `SONA v4.0` alignment.

/// Deterministic zero-preceded broadband black-box probe (`48 kHz`, `12,288` samples) for causal
/// deadtime and first-arrival polarity estimation without any fixture-specific metadata.
#[must_use]
pub fn build_v3_causal_probe_excitation() -> Vec<[f32; 2]> {
    use std::f64::consts::PI;
    const N: usize = 12_288;
    const SR: f64 = 48_000.0;
    let mut out = vec![[0.0_f32; 2]; N];
    for (i, slot) in out.iter_mut().enumerate().take(4_096).skip(512) {
        let k = i - 512;
        let t = k as f64 / SR;
        let burst = 0.58 * (-(k as f64) / 24.0).exp();
        let lf = 0.14 * (2.0 * PI * 110.0 * t).cos();
        let hf = 0.04 * (2.0 * PI * 733.0 * t).cos()
            + 0.02 * (2.0 * PI * 2_410.0 * t).cos()
            + 0.02 * (2.0 * PI * 6_910.0 * t).cos();
        let v = (burst + lf + hf).clamp(-0.85, 0.85) as f32;
        *slot = [v, v];
    }
    for (i, slot) in out.iter_mut().enumerate().take(8_192).skip(4_608) {
        let k = (i - 4_608) as f64 / 3_584.0;
        let f = 45.0 * (18_000.0_f64 / 45.0).powf(k);
        let ph = 2.0 * PI * f * ((i - 4_608) as f64 / SR);
        let env = if i == 4_608 { 1.0 } else { 0.85 };
        let v = (0.38 * env * (ph.sin() + 0.35 * (2.0 * PI * 90.0 * (i as f64 / SR)).sin()))
            .clamp(-0.48, 0.48) as f32;
        *slot = [v, v];
    }
    for (i, slot) in out.iter_mut().enumerate().skip(8_192) {
        let t = (i - 8_192) as f64 / SR;
        let step_gain = 0.15 + 0.20 * ((i - 8_192) / 1_024) as f64 / 3.0;
        let v = (step_gain
            * ((2.0 * PI * 85.0 * t).sin()
                + 0.6 * (2.0 * PI * 330.0 * t).sin()
                + 0.4 * (2.0 * PI * 2_500.0 * t).cos()))
        .clamp(-0.48, 0.48) as f32;
        *slot = [v, v];
    }
    out
}

fn corr_based_polarity(
    dry: &[f32],
    wet: &[f32],
    dry_onset: usize,
    lag_samples: usize,
    idle_dc: f64,
) -> bool {
    let n = dry.len().min(wet.len());
    let active_n = (n - dry_onset).saturating_sub(lag_samples);
    let (mut dlf1, mut dlf2, mut wlf1, mut wlf2) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    let (mut dmid1, mut dmid2, mut wmid1, mut wmid2) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    let (mut corr_lf, mut dlf_e, mut wlf_e) = (0.0_f64, 0.0_f64, 0.0_f64);
    let (mut corr_mid, mut dmid_e, mut wmid_e) = (0.0_f64, 0.0_f64, 0.0_f64);
    let (mut corr_raw, mut dr_e, mut wr_e) = (0.0_f64, 0.0_f64, 0.0_f64);
    for t in 0..active_n {
        let d_raw = dry[dry_onset + t];
        let w_raw = wet[dry_onset + lag_samples + t];
        let d = if d_raw.is_finite() {
            f64::from(d_raw)
        } else {
            0.0
        };
        let w = if w_raw.is_finite() {
            f64::from(w_raw) - idle_dc
        } else {
            0.0
        };
        dlf1 += 0.025 * (d - dlf1);
        dlf2 += 0.025 * (dlf1 - dlf2);
        wlf1 += 0.025 * (w - wlf1);
        wlf2 += 0.025 * (wlf1 - wlf2);
        corr_lf += dlf2 * wlf2;
        dlf_e += dlf2 * dlf2;
        wlf_e += wlf2 * wlf2;

        dmid1 += 0.075 * (d - dmid1);
        dmid2 += 0.075 * (dmid1 - dmid2);
        wmid1 += 0.075 * (w - wmid1);
        wmid2 += 0.075 * (wmid1 - wmid2);
        corr_mid += dmid2 * wmid2;
        dmid_e += dmid2 * dmid2;
        wmid_e += wmid2 * wmid2;

        corr_raw += d * w;
        dr_e += d * d;
        wr_e += w * w;
    }
    let n_lf = corr_lf / (dlf_e * wlf_e).sqrt().max(1.0e-18);
    let n_mid = corr_mid / (dmid_e * wmid_e).sqrt().max(1.0e-18);
    let n_raw = corr_raw / (dr_e * wr_e).sqrt().max(1.0e-18);
    let best_lp = if n_lf.abs() >= n_mid.abs() * 0.65 && n_lf.abs() > 1.0e-3 {
        n_lf
    } else {
        n_mid
    };
    if best_lp.abs() >= n_raw.abs() * 0.35 && best_lp.abs() > 1.0e-4 {
        best_lp < 0.0
    } else {
        n_raw < 0.0
    }
}

/// Estimates strictly causal non-negative integer deadtime (samples) and causal first-arrival
/// polarity inversion (`true` if wet is globally inverted relative to dry) from `(dry, wet)`.
#[must_use]
pub fn estimate_v3_causal_deadtime_and_polarity(dry: &[f32], wet: &[f32]) -> (f64, bool) {
    let n = dry.len().min(wet.len());
    if n < 64 {
        return (0.0, false);
    }
    let dry_peak = dry[..n]
        .iter()
        .map(|&v| {
            if v.is_finite() {
                f64::from(v.abs())
            } else {
                0.0
            }
        })
        .fold(0.0_f64, f64::max);
    if dry_peak <= 1.0e-9 {
        return (0.0, false);
    }
    let dry_onset = dry[..n]
        .iter()
        .position(|&v| v.is_finite() && f64::from(v.abs()) > dry_peak * 1.0e-4)
        .unwrap_or(n);
    if dry_onset >= n {
        return (0.0, false);
    }

    let (idle_dc, lag_samples) = if dry_onset >= 64 {
        let sum: f64 = wet[..dry_onset]
            .iter()
            .map(|&v| if v.is_finite() { f64::from(v) } else { 0.0 })
            .sum();
        let dc = sum / (dry_onset as f64);
        let idle_noise = wet[..dry_onset]
            .iter()
            .map(|&v| {
                if v.is_finite() {
                    (f64::from(v) - dc).abs()
                } else {
                    0.0
                }
            })
            .fold(0.0_f64, f64::max);
        let wet_ac_peak = wet[dry_onset..n]
            .iter()
            .map(|&v| {
                if v.is_finite() {
                    (f64::from(v) - dc).abs()
                } else {
                    0.0
                }
            })
            .fold(0.0_f64, f64::max);
        if wet_ac_peak <= idle_noise * 2.0 + 1.0e-8 {
            return (0.0, false);
        }
        let dc_ulp = (dc.abs() * f64::from(f32::EPSILON)).max(1.0e-12);
        let onset_thr = idle_noise * 6.0 + 4.0 * dc_ulp;
        let max_scan = n.min(dry_onset + 4_096);
        let raw_lag = (dry_onset..max_scan)
            .find(|&t| wet[t].is_finite() && (f64::from(wet[t]) - dc).abs() > onset_thr)
            .map_or(0, |t| t - dry_onset);
        let mut lag = raw_lag;
        if raw_lag > 0 {
            let ten_pct_lag = (dry_onset..max_scan)
                .find(|&t| {
                    wet[t].is_finite() && (f64::from(wet[t]) - dc).abs() >= 0.10 * wet_ac_peak
                })
                .map(|t| t - dry_onset);
            if let Some(ten_pct_lag) = ten_pct_lag
                && ten_pct_lag > raw_lag + 4
            {
                let s10 = (f64::from(wet[dry_onset + ten_pct_lag]) - dc).signum();
                let mut t = dry_onset + ten_pct_lag;
                while t > dry_onset + raw_lag {
                    let prev = wet[t - 1];
                    if !prev.is_finite() {
                        break;
                    }
                    let dv = f64::from(prev) - dc;
                    if dv * s10 > 0.0 && dv.abs() > 2.0e-2 * wet_ac_peak {
                        t -= 1;
                    } else {
                        break;
                    }
                }
                let wavefront_lag = t - dry_onset;
                if wavefront_lag > raw_lag + 4 {
                    let has_opp_pre_ring = (dry_onset + raw_lag..dry_onset + wavefront_lag)
                        .any(|k| wet[k].is_finite() && (f64::from(wet[k]) - dc) * s10 < -onset_thr);
                    let pre_wf_end = dry_onset + wavefront_lag.saturating_sub(2);
                    let pre_wf_small = (dry_onset + raw_lag..pre_wf_end).all(|k| {
                        !wet[k].is_finite() || (f64::from(wet[k]) - dc).abs() < 0.05 * wet_ac_peak
                    });
                    if has_opp_pre_ring && pre_wf_small {
                        lag = wavefront_lag.saturating_sub(2);
                    }
                }
            }
        }
        (dc, lag)
    } else {
        let sum: f64 = wet[..n]
            .iter()
            .map(|&v| if v.is_finite() { f64::from(v) } else { 0.0 })
            .sum();
        let dc = sum / (n as f64);
        let max_lag = (n / 4).min(512);
        let mut best_lag = 0usize;
        let mut best_abs = -1.0_f64;
        for lag in 0..=max_lag {
            let mut acc = 0.0_f64;
            for t in 0..(n - lag) {
                let d = if dry[t].is_finite() {
                    f64::from(dry[t])
                } else {
                    0.0
                };
                let w = if wet[t + lag].is_finite() {
                    f64::from(wet[t + lag]) - dc
                } else {
                    0.0
                };
                acc += d * w;
            }
            if acc.abs() > best_abs {
                best_abs = acc.abs();
                best_lag = lag;
            }
        }
        (dc, best_lag)
    };

    let lag_f64 = lag_samples as f64;
    if dry_onset >= 64 && dry_onset + lag_samples < n {
        let dry_end = n.min(dry_onset + 16);
        let dry_onset_peak = dry[dry_onset..dry_end]
            .iter()
            .map(|&v| {
                if v.is_finite() {
                    f64::from(v.abs())
                } else {
                    0.0
                }
            })
            .fold(0.0_f64, f64::max);
        let wet_start = dry_onset + lag_samples;
        let wet_end = n.min(wet_start + 16);
        let wet_onset_peak = wet[wet_start..wet_end]
            .iter()
            .map(|&v| {
                if v.is_finite() {
                    (f64::from(v) - idle_dc).abs()
                } else {
                    0.0
                }
            })
            .fold(0.0_f64, f64::max);
        if dry_onset_peak > 1.0e-9 && wet_onset_peak > 1.0e-5 {
            let d_thr = 0.20 * dry_onset_peak;
            let dry_lead_sign = dry[dry_onset..dry_end]
                .iter()
                .find_map(|&v| {
                    let fv = if v.is_finite() { f64::from(v) } else { 0.0 };
                    (fv.abs() >= d_thr).then_some(if fv >= 0.0 { 1.0 } else { -1.0 })
                })
                .unwrap_or(1.0);
            let w_thr = 0.20 * wet_onset_peak;
            if let Some(w_lead) = wet[wet_start..wet_end].iter().find_map(|&v| {
                let fv = if v.is_finite() {
                    f64::from(v) - idle_dc
                } else {
                    0.0
                };
                (fv.abs() >= w_thr).then_some(fv)
            }) {
                return (lag_f64, (w_lead * dry_lead_sign) < 0.0);
            }
        }
    }

    (
        lag_f64,
        corr_based_polarity(dry, wet, dry_onset, lag_samples, idle_dc),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_v3_causal_deadtime_and_polarity_zero_and_delayed() {
        let probe = build_v3_causal_probe_excitation();
        let dry: Vec<f32> = probe.iter().map(|v| v[0]).collect();

        // Zero-lag minimum-phase lowpass + asymmetric tube-like waveshaper with DC offset.
        let mut lp = 0.0_f64;
        let mut zero_lag_wet = vec![0.0_f32; dry.len()];
        let mut zero_lag_inv = vec![0.0_f32; dry.len()];
        for (i, &x) in dry.iter().enumerate() {
            lp = 0.78 * lp + 0.22 * f64::from(x);
            let y = (2.2 * lp + 0.15 * f64::from(x) - 0.12).tanh() + 0.12_f64.tanh();
            zero_lag_wet[i] = y as f32;
            zero_lag_inv[i] = (-y) as f32;
        }
        assert_eq!(
            estimate_v3_causal_deadtime_and_polarity(&dry, &zero_lag_wet),
            (0.0, false)
        );
        assert_eq!(
            estimate_v3_causal_deadtime_and_polarity(&dry, &zero_lag_inv),
            (0.0, true)
        );

        // Synthetic 24-sample pure causal deadtime (+ filtered wave) in normal and inverted polarity.
        let mut del_pos = vec![0.0_f32; dry.len()];
        let mut del_neg = vec![0.0_f32; dry.len()];
        for i in 24..dry.len() {
            del_pos[i] = zero_lag_wet[i - 24];
            del_neg[i] = -zero_lag_wet[i - 24];
        }
        assert_eq!(
            estimate_v3_causal_deadtime_and_polarity(&dry, &del_pos),
            (24.0, false)
        );
        assert_eq!(
            estimate_v3_causal_deadtime_and_polarity(&dry, &del_neg),
            (24.0, true)
        );

        // 8-pole IIR + cubic noise gate with nonzero idle DC bias at lag = 0 and lag = 24.
        let mut s = [0.0_f64; 8];
        let mut gate_wet = vec![0.0_f32; dry.len()];
        let mut gate_inv = vec![0.0_f32; dry.len()];
        for (i, &x) in dry.iter().enumerate() {
            let u = f64::from(x);
            let mut v = u * u * u / (u * u + 0.03);
            for pole in &mut s {
                *pole += 0.45 * (v - *pole);
                v = *pole;
            }
            let y = (2.4 * v - 0.14).tanh();
            gate_wet[i] = y as f32;
            gate_inv[i] = (-y) as f32;
        }
        assert_eq!(
            estimate_v3_causal_deadtime_and_polarity(&dry, &gate_wet),
            (0.0, false)
        );
        assert_eq!(
            estimate_v3_causal_deadtime_and_polarity(&dry, &gate_inv),
            (0.0, true)
        );
        let mut gate_del = vec![gate_wet[0]; dry.len()];
        let mut gate_del_inv = vec![gate_inv[0]; dry.len()];
        gate_del[24..dry.len()].copy_from_slice(&gate_wet[..(dry.len() - 24)]);
        gate_del_inv[24..dry.len()].copy_from_slice(&gate_inv[..(dry.len() - 24)]);
        assert_eq!(
            estimate_v3_causal_deadtime_and_polarity(&dry, &gate_del),
            (24.0, false)
        );
        assert_eq!(
            estimate_v3_causal_deadtime_and_polarity(&dry, &gate_del_inv),
            (24.0, true)
        );

        // Resonant SVF BP (fc = 1100 Hz, Q = 7.0) and HP (fc = 900 Hz, Q = 4.0) with +2 OS delay.
        for (fc, q, is_hp) in [(1_100.0_f64, 7.0_f64, false), (900.0_f64, 4.0_f64, true)] {
            let g = (std::f64::consts::PI * fc / 48_000.0).tan();
            let k = 1.0 / q;
            let a1 = 1.0 / (1.0 + g * (g + k));
            let mut ic1 = 0.0_f64;
            let mut ic2 = 0.0_f64;
            let mut raw = vec![0.0_f32; dry.len()];
            for (i, &x) in dry.iter().enumerate() {
                let hp = (f64::from(x) - (k + g) * ic1 - ic2) * a1;
                let bp = g * hp + ic1;
                let lp = g * bp + ic2;
                ic1 = 2.0 * bp - ic1;
                ic2 = 2.0 * lp - ic2;
                raw[i] = if is_hp { hp } else { bp } as f32;
            }
            let mut pos = vec![0.0_f32; dry.len()];
            let mut neg = vec![0.0_f32; dry.len()];
            for i in 2..dry.len() {
                pos[i] = raw[i - 2];
                neg[i] = -raw[i - 2];
            }
            assert_eq!(
                estimate_v3_causal_deadtime_and_polarity(&dry, &pos),
                (2.0, false)
            );
            assert_eq!(
                estimate_v3_causal_deadtime_and_polarity(&dry, &neg),
                (2.0, true)
            );
        }
    }

    #[test]
    fn test_v3_alignment_early_onset_corr_polarity_and_guards() {
        use std::f64::consts::PI;

        // Short buffer and silent dry buffer guards
        assert_eq!(
            estimate_v3_causal_deadtime_and_polarity(&[0.1; 32], &[0.1; 32]),
            (0.0, false)
        );
        assert_eq!(
            estimate_v3_causal_deadtime_and_polarity(&vec![0.0; 256], &vec![0.2; 256]),
            (0.0, false)
        );

        // Delayed onset (>= 64) with silent/idle-only wet signal & NaN samples
        let mut dry_late = vec![0.0_f32; 256];
        let mut wet_idle = vec![0.0_f32; 256];
        dry_late[10] = f32::NAN;
        dry_late[80] = 0.5;
        wet_idle[10] = f32::NAN;
        wet_idle[80] = 1.0e-10;
        assert_eq!(
            estimate_v3_causal_deadtime_and_polarity(&dry_late, &wet_idle),
            (0.0, false)
        );

        // Early onset (< 64) broadband + LF cross-correlation lag & corr_based_polarity (+NaN)
        let n = 4_096_usize;
        let mut dry_early = vec![0.0_f32; n];
        for (t, dst) in dry_early.iter_mut().enumerate().skip(8) {
            let phase = (t - 8) as f64 / 48_000.0;
            *dst = (0.45 * (2.0 * PI * 95.0 * phase).sin()
                + 0.25 * (2.0 * PI * 640.0 * phase).cos()) as f32;
        }
        dry_early[5] = f32::NAN;
        dry_early[120] = f32::NAN;
        let mut wet_pos = vec![0.05_f32; n];
        let mut wet_neg = vec![0.05_f32; n];
        for t in 23..n {
            let src = dry_early[t - 23];
            let clean = if src.is_finite() { src } else { 0.0 };
            wet_pos[t] = 0.05 + 0.8 * clean;
            wet_neg[t] = 0.05 - 0.8 * clean;
        }
        wet_pos[30] = f32::NAN;
        wet_neg[30] = f32::NAN;
        assert_eq!(
            estimate_v3_causal_deadtime_and_polarity(&dry_early, &wet_pos),
            (23.0, false)
        );
        assert_eq!(
            estimate_v3_causal_deadtime_and_polarity(&dry_early, &wet_neg),
            (23.0, true)
        );

        // HF alternating burst (dry_onset < 64) where raw correlation decides polarity over LP
        let mut dry_hf = vec![0.0_f32; 128];
        let mut wet_hf_pos = vec![0.0_f32; 128];
        let mut wet_hf_neg = vec![0.0_f32; 128];
        for t in 4..100 {
            let v = if t % 2 == 0 { 0.6_f32 } else { -0.6_f32 };
            dry_hf[t] = v;
            wet_hf_pos[t + 5] = v;
            wet_hf_neg[t + 5] = -v;
        }
        assert_eq!(
            estimate_v3_causal_deadtime_and_polarity(&dry_hf, &wet_hf_pos),
            (5.0, false)
        );
        assert_eq!(
            estimate_v3_causal_deadtime_and_polarity(&dry_hf, &wet_hf_neg),
            (5.0, true)
        );

        // Mid-frequency tone (dry_onset < 64) where mid LP dominates low LP in corr_based_polarity
        let mut dry_mid = vec![0.0_f32; 512];
        let mut wet_mid_neg = vec![0.0_f32; 512];
        for t in 10..500 {
            let s = 0.5 * (2.0 * PI * 1_600.0 * (t as f64) / 48_000.0).sin() as f32;
            dry_mid[t] = s;
            wet_mid_neg[t] = -s;
        }
        assert_eq!(
            estimate_v3_causal_deadtime_and_polarity(&dry_mid, &wet_mid_neg),
            (0.0, true)
        );

        // Delayed onset (>= 64) with small wet peak (<= 1e-5) falling back to corr_based_polarity
        let mut dry_low_amp = vec![0.0_f32; 512];
        let mut wet_low_amp = vec![0.0_f32; 512];
        for t in 80..480 {
            let s = 5.0e-5_f32 * (2.0 * PI * 90.0 * (t as f64) / 48_000.0).sin() as f32;
            dry_low_amp[t] = s;
            wet_low_amp[t] = -0.1 * s;
        }
        let (lag_low, pol_low) =
            estimate_v3_causal_deadtime_and_polarity(&dry_low_amp, &wet_low_amp);
        assert_eq!(lag_low, 0.0);
        assert!(pol_low);
    }

    #[test]
    fn test_v3_pre_ringing_wavefront_guard_and_shift_invariance() {
        use std::f64::consts::PI;

        let probe = build_v3_causal_probe_excitation();
        let dry: Vec<f32> = probe.iter().map(|v| v[0]).collect();
        let n = dry.len();

        // Build symmetric 75-tap Kaiser-windowed half-band interpolation kernel (center = 37) at 2x
        // representing a real linear-phase 2x oversampler (zero linear even-tap pre-ringing,
        // small < 5% opposite-sign pre-ringing after nonlinear clipping + decimation).
        let center_2x = 37_usize;
        let taps_2x = 2 * center_2x + 1;
        let mut hb = vec![0.0_f64; taps_2x];
        let mut hb_even_sum = 0.0_f64;
        for (i, dst) in hb.iter_mut().enumerate() {
            let m = i as isize - center_2x as isize;
            let val = if m == 0 {
                0.5
            } else if m % 2 == 0 {
                0.0
            } else {
                let x = PI * 0.5 * (m as f64);
                x.sin() / (PI * (m as f64))
            };
            let w = 0.5 - 0.5 * (2.0 * PI * (i as f64) / ((taps_2x - 1) as f64)).cos();
            *dst = val * w;
            hb_even_sum += *dst;
        }
        let scale_hb = 2.0 / hb_even_sum.max(1.0e-12);
        for v in &mut hb {
            *v *= scale_hb;
        }
        let apply_os2x_with_fn = |xs: &[f32], mut f_nl: Box<dyn FnMut(f64) -> f64>| -> Vec<f64> {
            let mut up = vec![0.0_f64; xs.len() * 2];
            for i in 0..xs.len() {
                for sub in 0..2 {
                    let idx_2x = 2 * i + sub;
                    let mut acc = 0.0_f64;
                    for (k, &hk) in hb.iter().enumerate() {
                        if idx_2x >= k && (idx_2x - k) % 2 == 0 {
                            let src_i = (idx_2x - k) / 2;
                            acc += hk * f64::from(xs[src_i]);
                        }
                    }
                    up[idx_2x] = f_nl(acc);
                }
            }
            let mut down = vec![0.0_f64; xs.len()];
            for (i, dst) in down.iter_mut().enumerate() {
                let idx_2x = 2 * i;
                let mut acc = 0.0_f64;
                for (k, &hk) in hb.iter().enumerate() {
                    if idx_2x >= k {
                        acc += 0.5 * hk * up[idx_2x - k];
                    }
                }
                *dst = acc;
            }
            down
        };

        // 1. Linear-phase 2x OS pre-ringing + nonlinear clipping (non-inverted & inverted):
        // guard must advance past tiny alternating pre-ringing to wavefront - 2 with exact polarity.
        let nl_y = apply_os2x_with_fn(&dry, Box::new(|v| (2.8 * v).tanh()));
        let nl_pos: Vec<f32> = nl_y.iter().map(|&v| v as f32).collect();
        let nl_neg: Vec<f32> = nl_pos.iter().map(|&v| -v).collect();
        let (lag_nl_pos, inv_nl_pos) = estimate_v3_causal_deadtime_and_polarity(&dry, &nl_pos);
        let (lag_nl_neg, inv_nl_neg) = estimate_v3_causal_deadtime_and_polarity(&dry, &nl_neg);
        assert!(
            (32.0..=38.0).contains(&lag_nl_pos),
            "expected guarded wavefront lag near 35, got {lag_nl_pos}"
        );
        assert_eq!(lag_nl_neg, lag_nl_pos);
        assert!(!inv_nl_pos);
        assert!(inv_nl_neg);

        // Exact +24-sample shift invariance on linear-phase nonlinear path.
        let mut nl_pos_24 = vec![0.0_f32; n];
        nl_pos_24[24..].copy_from_slice(&nl_pos[..(n - 24)]);
        let (lag_nl_24, inv_nl_24) = estimate_v3_causal_deadtime_and_polarity(&dry, &nl_pos_24);
        assert_eq!(lag_nl_24, lag_nl_pos + 24.0);
        assert!(!inv_nl_24);

        // 2. Linear-phase 2x OS + minimum-phase resonant LPF: stops at converter wavefront, not ten_pct.
        let g = (PI * 1_800.0 / 48_000.0).tan();
        let k_svf = 1.0 / 4.0;
        let a1 = 1.0 / (1.0 + g * (g + k_svf));
        let (mut ic1, mut ic2) = (0.0_f64, 0.0_f64);
        let lin_res_y = apply_os2x_with_fn(
            &dry,
            Box::new(|v| {
                let hp = (v - (k_svf + g) * ic1 - ic2) * a1;
                let bp = g * hp + ic1;
                let lp = g * bp + ic2;
                ic1 = 2.0 * bp - ic1;
                ic2 = 2.0 * lp - ic2;
                (2.4 * lp).tanh()
            }),
        );
        let lin_res: Vec<f32> = lin_res_y.iter().map(|&v| v as f32).collect();
        let (lag_lin_res, inv_lin_res) = estimate_v3_causal_deadtime_and_polarity(&dry, &lin_res);
        assert!(
            (32.0..=38.0).contains(&lag_lin_res),
            "linear-phase + resonant LPF must lock near wavefront (32..=38), got {lag_lin_res}"
        );
        assert!(!inv_lin_res);

        // 3. Minimum-phase resonant LPF at 0 and +24 delay (must NOT false-advance past onset).
        (ic1, ic2) = (0.0, 0.0);
        let mut min_res = vec![0.0_f32; n];
        for (i, &x) in dry.iter().enumerate() {
            let hp = (f64::from(x) - (k_svf + g) * ic1 - ic2) * a1;
            let bp = g * hp + ic1;
            let lp = g * bp + ic2;
            ic1 = 2.0 * bp - ic1;
            ic2 = 2.0 * lp - ic2;
            min_res[i] = lp as f32;
        }
        assert_eq!(
            estimate_v3_causal_deadtime_and_polarity(&dry, &min_res),
            (0.0, false)
        );
        let mut min_res_24 = vec![0.0_f32; n];
        min_res_24[24..].copy_from_slice(&min_res[..(n - 24)]);
        assert_eq!(
            estimate_v3_causal_deadtime_and_polarity(&dry, &min_res_24),
            (24.0, false)
        );

        // 4. 16-stage dispersive all-pass + 24-sample delay stays within |tau - 24| <= 2.0.
        let mut ap_state = [0.0_f64; 16];
        let a_ap = 0.65_f64;
        let mut ap_24 = vec![0.0_f32; n];
        for (i, &x) in dry.iter().enumerate() {
            let mut v = f64::from(x);
            for z in &mut ap_state {
                let vn = v - a_ap * *z;
                v = a_ap * vn + *z;
                *z = vn;
            }
            if i + 24 < n {
                ap_24[i + 24] = v as f32;
            }
        }
        let (tau_ap, _) = estimate_v3_causal_deadtime_and_polarity(&dry, &ap_24);
        assert!(
            (tau_ap - 24.0).abs() <= 2.0,
            "16-stage all-pass + 24 must stay within 2 samples of 24, got {tau_ap}"
        );

        // 5. Linear-phase impulse with early alternating pre-ringing and a ~0.5% / ~1.9% same-sign
        // pre-cursor foot at lag 36 ahead of the main impulse at lag 37: must lock at wf = 37 -> 35.
        for foot_amp in [0.005_f64, 0.019_f64] {
            let mut fir_pre = vec![0.0_f32; n];
            let mut h_ir = [0.0_f64; 75];
            h_ir[20] = -0.002;
            h_ir[28] = 0.002;
            h_ir[35] = -0.002;
            h_ir[36] = foot_amp;
            h_ir[37] = 1.0;
            h_ir[38] = 0.25;
            for t in 0..n {
                let mut acc = 0.0_f64;
                for (k, &hk) in h_ir.iter().enumerate() {
                    if t >= k {
                        acc += hk * f64::from(dry[t - k]);
                    }
                }
                fir_pre[t] = acc as f32;
            }
            let (tau_pre, inv_pre) = estimate_v3_causal_deadtime_and_polarity(&dry, &fir_pre);
            assert_eq!(
                tau_pre, 35.0,
                "same-sign pre-cursor foot {foot_amp} at lag 36 must stay wf=37 -> 35, got {tau_pre}"
            );
            assert!(!inv_pre);
        }
    }
}
