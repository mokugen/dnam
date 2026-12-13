#![forbid(unsafe_code)]
#![warn(missing_docs, missing_debug_implementations)]
//! Causal Pre-Ringing Probe Guard & Finite AC Activity Helpers (`stimulus::pipeline::fullband::causal_guard`).

use crate::align::estimate_hybrid_multiregime_alignment;
use crate::stimulus::sealing::refine_causal_wavefront_against_pre_ringing;

/// Returns `true` when `wet` contains an active probe response above quiescent pre-onset noise.
#[must_use]
pub(super) fn has_causal_probe_activity(dry: &[f32], wet: &[f32]) -> bool {
    if dry.is_empty() || wet.is_empty() {
        return false;
    }
    let Some(onset_dry) = dry.iter().position(|v| v.is_finite() && v.abs() > 1.0e-4) else {
        return false;
    };
    let wet_ac_peak = finite_ac_peak(wet);
    if onset_dry < 32 {
        return wet_ac_peak > 1.0e-8;
    }
    let pre_end = (onset_dry / 2).max(16).min(wet.len());
    let pre = &wet[..pre_end];
    let (mut sum, mut cnt) = (0.0_f64, 0_usize);
    for &v in pre {
        if v.is_finite() {
            sum += f64::from(v);
            cnt += 1;
        }
    }
    if cnt == 0 {
        return false;
    }
    let dc = sum / (cnt as f64);
    let mut idle_noise = 0.0_f64;
    for &v in pre {
        if v.is_finite() {
            idle_noise = idle_noise.max((f64::from(v) - dc).abs());
        }
    }
    let dc_ulp = dc.abs() * f64::from(f32::EPSILON);
    let onset_thr = idle_noise * 6.0 + 4.0 * dc_ulp + 1.0e-8;
    wet_ac_peak > onset_thr
}

/// Computes the peak finite AC deviation `max |v - mean|` across `samples`.
#[must_use]
fn finite_ac_peak(samples: &[f32]) -> f64 {
    let mut sum = 0.0_f64;
    let mut cnt = 0_usize;
    for &v in samples {
        if v.is_finite() {
            sum += f64::from(v);
            cnt += 1;
        }
    }
    if cnt == 0 {
        return 0.0;
    }
    let mean = sum / (cnt as f64);
    let mut peak = 0.0_f64;
    for &v in samples {
        if v.is_finite() {
            peak = peak.max((f64::from(v) - mean).abs());
        }
    }
    peak
}

/// Guards `raw_causal_lag` from synthetic Kaiser-sinc pre-ringing false triggers while preserving
/// strict causal first-wavefront deadtime on IIR/all-pass/nonlinear targets (`|coh| < 0.98`).
#[must_use]
pub(super) fn refine_causal_probe_tau_coarse(dry: &[f32], wet: &[f32], raw_causal_lag: f64) -> f64 {
    let n = dry.len().min(wet.len());
    if n < 512 {
        return raw_causal_lag;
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
    let Some(dry_onset) = dry[..n]
        .iter()
        .position(|&v| v.is_finite() && f64::from(v.abs()) > dry_peak * 1.0e-4)
    else {
        return raw_causal_lag;
    };
    if dry_onset < 64 || dry_onset + 32 >= n {
        return raw_causal_lag;
    }
    let dc: f64 = wet[..dry_onset]
        .iter()
        .map(|&v| if v.is_finite() { f64::from(v) } else { 0.0 })
        .sum::<f64>()
        / (dry_onset as f64);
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
    if wet_ac_peak <= 1.0e-8 {
        return raw_causal_lag;
    }
    let ten_pct_thr = 0.10 * wet_ac_peak;
    let raw_lag_idx = raw_causal_lag.round().max(0.0) as usize;
    let max_scan = n.min(dry_onset + 4_096);
    let ten_pct_lag = (dry_onset..max_scan)
        .find(|&t| wet[t].is_finite() && (f64::from(wet[t]) - dc).abs() >= ten_pct_thr)
        .map_or(raw_lag_idx, |t| t - dry_onset);
    if let Some(wf_lag) =
        refine_causal_wavefront_against_pre_ringing(&dry[..n], &wet[..n], raw_causal_lag)
    {
        return wf_lag;
    }
    if ten_pct_lag > raw_lag_idx + 4 || (raw_lag_idx > 0 && ten_pct_lag > raw_lag_idx + 1) {
        let win = (n - dry_onset).min(4_096);
        let wet_ac: Vec<f32> = wet[..dry_onset + win]
            .iter()
            .map(|&v| {
                if v.is_finite() {
                    (f64::from(v) - dc) as f32
                } else {
                    0.0
                }
            })
            .collect();
        let max_lag = (ten_pct_lag + 64).min(2_048);
        let search_anchor = Some(ten_pct_lag as f64);
        if let Ok(est) = estimate_hybrid_multiregime_alignment(
            &dry[..wet_ac.len()],
            &wet_ac,
            48_000,
            max_lag,
            search_anchor,
            false,
        ) {
            let coh = est.linear_coherence.abs();
            if coh >= 0.98 {
                return est.total_lag_samples.round().max(0.0);
            }
            // Linear-phase ADC/DAC/oversampler pre-ringing triggers `raw_lag_idx` 2..4 samples
            // before the true main wavefront (`ten_pct_lag`) even when a downstream cabinet or
            // amplifier lowers single-probe linear coherence below 0.98.
            if raw_lag_idx > 0
                && ten_pct_lag > raw_lag_idx + 1
                && ten_pct_lag <= raw_lag_idx + 4
                && coh >= 0.50
                && est.total_lag_samples >= raw_causal_lag
                && (est.total_lag_samples - (ten_pct_lag as f64)).abs() <= 2.5
            {
                return (ten_pct_lag as f64).max(raw_causal_lag);
            }
        }
    }
    raw_causal_lag
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::align::realign_fractional_kaiser64;
    use crate::stimulus::pipeline::fullband::build_v3_causal_probe_excitation_48k;

    #[test]
    fn test_finite_ac_peak_and_causal_guard_edges() {
        assert_eq!(finite_ac_peak(&[]), 0.0);
        assert_eq!(finite_ac_peak(&[f32::NAN, f32::INFINITY]), 0.0);
        assert_eq!(finite_ac_peak(&[0.25, 0.25, 0.25]), 0.0);
        assert!((finite_ac_peak(&[1.0, -1.0, f32::NAN]) - 1.0).abs() < 1.0e-6);

        // Short, silent-dry, silent-wet, and early-onset fallback edges
        assert_eq!(
            refine_causal_probe_tau_coarse(&[0.0; 64], &[0.0; 64], 7.0),
            7.0
        );
        assert_eq!(
            refine_causal_probe_tau_coarse(&[0.0; 600], &[0.0; 600], 9.0),
            9.0
        );
        let mut early = vec![0.0_f32; 600];
        early[4] = 1.0;
        assert_eq!(refine_causal_probe_tau_coarse(&early, &early, 5.0), 5.0);

        let dry = build_v3_causal_probe_excitation_48k();
        assert_eq!(
            refine_causal_probe_tau_coarse(&dry, &vec![0.1_f32; dry.len()], 11.0),
            11.0
        );

        // Pre-ringing guard: 24-sample delayed Kaiser-64 probe passed raw_causal_lag = 4.0
        // (simulating an early 1.5% pre-ring crossing before the main impulse peak).
        let wet_delayed = realign_fractional_kaiser64(&dry, -24.0, 0.0, false);
        let guarded = refine_causal_probe_tau_coarse(&dry, &wet_delayed, 4.0);
        assert!((guarded - 24.0).abs() <= 1.0, "guarded={guarded}");

        // Wavefront-guarded lag (raw_causal_lag = 34.0 vs ten_pct_lag ~ 37..38) on coherent
        // fractional Kaiser-64 delay 37.38 still triggers |coh| >= 0.98 refinement to 37.0.
        let wet_37 = realign_fractional_kaiser64(&dry, -37.38, 0.0, false);
        let guarded_37 = refine_causal_probe_tau_coarse(&dry, &wet_37, 34.0);
        assert!((guarded_37 - 37.0).abs() <= 1.0, "guarded_37={guarded_37}");

        // Activity gate rejects pure -80 dBFS idle noise, non-finite slices, constant DC, and silent dry,
        // while preserving genuine delayed probe energy above the quiescent pre-onset noise floor.
        assert!(!has_causal_probe_activity(&[], &dry));
        assert!(!has_causal_probe_activity(&dry, &[]));
        assert!(!has_causal_probe_activity(&[0.0; 600], &dry));
        assert!(!has_causal_probe_activity(&dry, &vec![f32::NAN; dry.len()]));
        assert!(!has_causal_probe_activity(&dry, &vec![0.25_f32; dry.len()]));
        assert!(has_causal_probe_activity(
            &[1.0_f32; 4],
            &[0.5_f32, -0.5_f32]
        ));
        let mut rng = 0x9E37_79B9_7F4A_7C15_u64;
        let idle_noise: Vec<f32> = (0..dry.len())
            .map(|_| {
                rng = rng
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let u = ((rng >> 32) as f64) / f64::from(u32::MAX) - 0.5;
                (2.0e-4 * u) as f32
            })
            .collect();
        assert!(!has_causal_probe_activity(&dry, &idle_noise));
        let probe_plus_noise: Vec<f32> = wet_delayed
            .iter()
            .zip(idle_noise.iter())
            .map(|(&s, &n)| 0.02 * s + n)
            .collect();
        assert!(has_causal_probe_activity(&dry, &probe_plus_noise));
    }

    fn run_sym_4x_oversampler<F>(dry: &[f32], mut nl_4x: F) -> Vec<f32>
    where
        F: FnMut(f64) -> f64,
    {
        use core::f64::consts::PI;
        fn bessel_i0(x: f64) -> f64 {
            let mut sum = 1.0_f64;
            let mut term = 1.0_f64;
            let half_sq = 0.25 * x * x;
            for k in 1..=28 {
                let kf = f64::from(k);
                term *= half_sq / (kf * kf);
                sum += term;
            }
            sum
        }
        fn halfband(radius: usize, beta: f64) -> Vec<f64> {
            let inv_i0 = 1.0 / bessel_i0(beta);
            let mut h = vec![0.0_f64; 2 * radius + 1];
            let mut sum = 0.0_f64;
            for (i, slot) in h.iter_mut().enumerate() {
                let m = (i as isize) - (radius as isize);
                let v = if m == 0 {
                    0.5
                } else if m % 2 == 0 {
                    0.0
                } else {
                    let mf = m as f64;
                    let r = (mf.abs() / (radius as f64)).clamp(0.0, 1.0);
                    ((0.5 * PI * mf).sin() / (PI * mf))
                        * bessel_i0(beta * (1.0 - r * r).sqrt())
                        * inv_i0
                };
                *slot = v;
                sum += v;
            }
            for slot in &mut h {
                *slot /= sum;
            }
            h
        }
        let hb63 = halfband(31, 10.5);
        let hb23 = halfband(11, 9.0);
        let mut up2 = vec![0.0_f64; dry.len() * 2];
        let mut h_u2 = vec![0.0_f64; hb63.len()];
        for (i, slot) in up2.iter_mut().enumerate() {
            h_u2.rotate_right(1);
            h_u2[0] = if i % 2 == 0 {
                2.0 * f64::from(dry[i / 2])
            } else {
                0.0
            };
            *slot = hb63.iter().zip(&h_u2).map(|(&c, &s)| c * s).sum();
        }
        let mut down2 = vec![0.0_f64; up2.len()];
        let mut h_u4 = vec![0.0_f64; hb23.len()];
        let mut h_d4 = vec![0.0_f64; hb23.len()];
        for (i2, &u2) in up2.iter().enumerate() {
            let mut dec = 0.0_f64;
            for sub in 0..2 {
                h_u4.rotate_right(1);
                h_u4[0] = if sub == 0 { 2.0 * u2 } else { 0.0 };
                let y4_in: f64 = hb23.iter().zip(&h_u4).map(|(&c, &s)| c * s).sum();
                h_d4.rotate_right(1);
                h_d4[0] = nl_4x(y4_in);
                if sub == 0 {
                    dec = hb23.iter().zip(&h_d4).map(|(&c, &s)| c * s).sum();
                }
            }
            down2[i2] = dec;
        }
        let mut out = Vec::with_capacity(dry.len());
        let mut prev_d2 = 0.0_f64;
        let mut h_d2 = vec![0.0_f64; hb63.len()];
        for (i2, &d2) in down2.iter().enumerate() {
            h_d2.rotate_right(1);
            h_d2[0] = prev_d2;
            prev_d2 = d2;
            if i2 % 2 == 0 {
                out.push(hb63.iter().zip(&h_d2).map(|(&c, &s)| c * s).sum::<f64>() as f32);
            }
        }
        out
    }

    #[test]
    fn test_refine_causal_probe_tau_coarse_oversampler_vs_minimum_phase() {
        use crate::stimulus::pipeline::causal_probe::estimate_v3_causal_deadtime_and_polarity;
        use core::f64::consts::PI;

        let dry = build_v3_causal_probe_excitation_48k();

        // 1. 37-sample symmetric 4x FIR oversampler + mild cubic (pre-ringing triggers raw_lag = 0).
        let wet_mild = run_sym_4x_oversampler(&dry, |u| 0.5525 * u - 0.0093 * u * u * u);
        let (raw_mild, _) = estimate_v3_causal_deadtime_and_polarity(&dry, &wet_mild);
        let tau_mild = refine_causal_probe_tau_coarse(&dry, &wet_mild, raw_mild);
        assert!(
            (tau_mild - 37.0).abs() <= 1.0,
            "expected ~37.0 on 4x oversampler + mild cubic (raw={raw_mild}), got {tau_mild}"
        );

        // 2. 37-sample symmetric 4x FIR oversampler + 720 Hz HPF -> tanh(4.0) -> 2263 Hz post-LPF.
        let mut hp = 0.0_f64;
        let mut lp = 0.0_f64;
        let a_hp = 1.0 - (-2.0 * PI * 720.0 / 192_000.0).exp();
        let a_lp = 1.0 - (-2.0 * PI * 2_262.7 / 192_000.0).exp();
        let wet_od = run_sym_4x_oversampler(&dry, |u| {
            hp += a_hp * (u - hp);
            let nl = (4.0 * (u - hp)).tanh();
            lp += a_lp * (nl - lp);
            0.35 * lp
        });
        let (raw_od, _) = estimate_v3_causal_deadtime_and_polarity(&dry, &wet_od);
        let tau_od = refine_causal_probe_tau_coarse(&dry, &wet_od, raw_od);
        assert!(
            (tau_od - 37.0).abs() <= 1.0,
            "expected ~37.0 on 4x oversampler + HPF/tanh/LPF overdrive (raw={raw_od}), got {tau_od}"
        );

        // 3. 1x (zero converter delay) minimum-phase resonant cabinet + room reflections AND
        //    1x dark 4-pole 400 Hz minimum-phase LPF: tau_coarse must stay at 0.0!
        let a_dark = 1.0 - (-2.0 * PI * 400.0 / 48_000.0).exp();
        let mut poles = [0.0_f64; 4];
        let wet_dark: Vec<f32> = dry
            .iter()
            .map(|&x| {
                let mut v = f64::from(x);
                for p in &mut poles {
                    *p += a_dark * (v - *p);
                    v = *p;
                }
                v as f32
            })
            .collect();
        let (raw_dark, _) = estimate_v3_causal_deadtime_and_polarity(&dry, &wet_dark);
        let tau_dark = refine_causal_probe_tau_coarse(&dry, &wet_dark, raw_dark);
        assert!(
            tau_dark <= 1.0,
            "dark 4-pole minimum-phase LPF at 0 converter delay must stay <= 1.0, got {tau_dark}"
        );

        // 4. 37-sample symmetric 4x FIR oversampler + 0.20*u direct cone + 6 resonant cabinet
        //    modes (55..4450 Hz) + early room reflections (+356/+932 @4x): tau_coarse must lock
        //    strictly to the 37.0-sample converter HF wavefront without advancing into cabinet
        //    minimum-phase group delay or room reflections!
        let radii = [0.9985_f64, 0.9940, 0.9890, 0.9850, 0.9810, 0.9760];
        let freqs = [55.0_f64, 140.0, 1_250.0, 2_150.0, 3_300.0, 4_450.0];
        let weights = [0.35_f64, 0.20, 0.28, -0.18, 0.22, -0.15];
        let mut mre = [0.0_f64; 6];
        let mut mim = [0.0_f64; 6];
        let mut rbuf = vec![0.0_f64; 1_024];
        let mut rwr = 0_usize;
        let wet_cab_4x = run_sym_4x_oversampler(&dry, |u| {
            let mut acc = 0.20 * u;
            for m in 0..6 {
                let (s, c) = (2.0 * PI * freqs[m] / 192_000.0).sin_cos();
                let r = radii[m];
                let nr = r * (c * mre[m] - s * mim[m]) + u;
                let ni = r * (s * mre[m] + c * mim[m]);
                mre[m] = nr;
                mim[m] = ni;
                acc += weights[m] * (1.0 - r) * nr;
            }
            let er =
                0.24 * rbuf[(rwr + 1_024 - 356) & 1_023] - 0.14 * rbuf[(rwr + 1_024 - 932) & 1_023];
            rbuf[rwr] = acc;
            rwr = (rwr + 1) & 1_023;
            acc + er
        });
        let (raw_cab4x, _) = estimate_v3_causal_deadtime_and_polarity(&dry, &wet_cab_4x);
        let tau_cab4x = refine_causal_probe_tau_coarse(&dry, &wet_cab_4x, raw_cab4x);
        assert_eq!(
            tau_cab4x, 37.0,
            "4x converter + resonant cabinet + room must lock strictly to 37.0 (raw={raw_cab4x}), got {tau_cab4x}"
        );
    }
}
