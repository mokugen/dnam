#![forbid(unsafe_code)]
#![warn(missing_docs, missing_debug_implementations)]
//! `Law 0.A`-gated early/late quarter clock-drift (`ppm`) estimator
//! (`align::regimes::ppm_drift`, `ref[train.capture.alignment.multi-regime]`).

use crate::align::estimate_subsample_lag_and_gain;

use super::hybrid_parabolic::refine_fractional_lag_hybrid;

/// Minimum stem length (`24,000` samples = `0.5 s` @ `48 kHz`) required for `[0..N/4)` vs `[3N/4..N)`
/// clock-drift estimation.
pub const PPM_MIN_SAMPLES: usize = 24_000;

/// Minimum normalized cross-correlation coherence required in BOTH leading `[0..N/4)` and
/// trailing `[3N/4..N)` quarters before applying polyphase drift resampling.
pub const PPM_QUARTER_MIN_COHERENCE: f64 = 0.75;

/// Deadband floor (`|ppm| > 1.0`): drift within `[-1.0, +1.0] ppm` is skipped cleanly (`0.0`).
pub const PPM_DEADBAND_MIN: f64 = 1.0;

/// Maximum plausible hardware sample-clock drift (`|ppm| <= 250.0`).
pub const PPM_MAX_ABS: f64 = 250.0;

/// Minimum per-band energy fraction (`1e-4`) required to apply the LP/HP drift uniformity check.
const BAND_ACTIVE_ENERGY_RATIO: f64 = 1.0e-4;

/// Maximum integer-lag excursion (`+/- 2` samples around broadband lag) searched per band.
const BAND_LAG_SEARCH_RADIUS: isize = 2;

/// Dimensionless normalized crossover frequency (`~1.1 kHz` at `48 kHz`).
const SPLIT_NORM_FC: f64 = 1_100.0 / 48_000.0;

const fn const_tan_small_angle(x: f64) -> f64 {
    let x2 = x * x;
    let mut sin_x = x;
    let mut cos_x = 1.0;
    let mut term_s = x;
    let mut term_c = 1.0;
    let mut k = 1usize;
    while k <= 8 {
        let m1 = (2 * k) as f64;
        let m2 = (2 * k + 1) as f64;
        term_c = -term_c * x2 / ((m1 - 1.0) * m1);
        cos_x += term_c;
        term_s = -term_s * x2 / (m1 * m2);
        sin_x += term_s;
        k += 1;
    }
    sin_x / cos_x
}

const fn const_tpt_split_gain(norm_fc: f64) -> f64 {
    let g = const_tan_small_angle(core::f64::consts::PI * norm_fc);
    g / (1.0 + g)
}

/// 1st-order TPT LP/HP crossover coefficient (`g / (1 + g)` for `g = tan(pi * 1100 / 48000)`).
const SPLIT_TPT_K: f64 = const_tpt_split_gain(SPLIT_NORM_FC);
const _: () = assert!(SPLIT_TPT_K > 0.066 && SPLIT_TPT_K < 0.069);

/// Result of `[0..N/4)` vs `[3N/4..N)` clock-skew estimation and `Law 0.A` / coherence gating.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PpmDriftEstimate {
    /// Un-gated raw linear drift estimate in parts-per-million (`0.0` if quarters invalid).
    pub raw_ppm: f64,
    /// Gated drift applied to polyphase resampling (`0.0` unless all spec gates pass).
    pub applied_ppm: f64,
    /// Extrapolated `n = 0` sample lag (`l_early - (raw_ppm * 1e-6) * centroid_early`) matching
    /// [`crate::align::realign_fractional_kaiser64`] (`center = n + lag_0 + drift * n`).
    pub lag_at_zero_samples: f64,
    /// Normalized correlation magnitude over the leading quarter `[0..N/4)`.
    pub early_coherence: f64,
    /// Normalized correlation magnitude over the trailing quarter `[3N/4..N)`.
    pub late_coherence: f64,
    /// True iff `law0a_ltv_flag == false`, both quarter coherences `>= 0.75`, and `1.0 < |raw_ppm| <= 250.0`.
    pub gated_applied: bool,
}

fn peak_energy_subwindow(
    dry: &[f32],
    q_start: usize,
    q_end: usize,
    max_len: usize,
) -> (usize, usize, f64) {
    let q_len = q_end.saturating_sub(q_start);
    let w = q_len.min(max_len);
    let best_s = if w >= q_len || w == 0 {
        q_start
    } else {
        let mut cur_e: f64 = dry[q_start..q_start + w]
            .iter()
            .map(|&x| f64::from(x) * f64::from(x))
            .sum();
        let mut max_e = cur_e;
        let mut max_s = q_start;
        for s in (q_start + 1)..=(q_end - w) {
            let out_v = f64::from(dry[s - 1]);
            let in_v = f64::from(dry[s + w - 1]);
            cur_e += in_v * in_v - out_v * out_v;
            if cur_e > max_e {
                max_e = cur_e;
                max_s = s;
            }
        }
        max_s
    };
    let best_e = best_s + w;
    let mut e = 0.0_f64;
    let mut num = 0.0_f64;
    for (i, &x) in dry[best_s..best_e].iter().enumerate() {
        let p = f64::from(x) * f64::from(x);
        e += p;
        num += ((best_s + i) as f64) * p;
    }
    let centroid = if e > 1.0e-18 {
        num / e
    } else {
        (best_s as f64) + 0.5 * (w as f64)
    };
    (best_s, best_e, centroid)
}

fn split_first_order_lp_hp(sig: &[f32]) -> (Vec<f32>, Vec<f32>, f64, f64, f64) {
    let mut lp = Vec::with_capacity(sig.len());
    let mut hp = Vec::with_capacity(sig.len());
    let mut state = 0.0_f64;
    let mut e_tot = 0.0_f64;
    let mut e_lp = 0.0_f64;
    let mut e_hp = 0.0_f64;
    for &s in sig {
        let x = f64::from(s);
        let v = (x - state) * SPLIT_TPT_K;
        let y_lp = v + state;
        state = y_lp + v;
        let y_hp = x - y_lp;
        e_tot += x * x;
        e_lp += y_lp * y_lp;
        e_hp += y_hp * y_hp;
        lp.push(y_lp as f32);
        hp.push(y_hp as f32);
    }
    (lp, hp, e_tot, e_lp, e_hp)
}

fn band_subwindow_lag(
    dry_band: &[f32],
    wet_band: &[f32],
    broad_lag: f64,
    broad_signed_coh: f64,
) -> (f64, f64) {
    let n = dry_band.len().min(wet_band.len()) as isize;
    let center = broad_lag.round() as isize;
    let pol_sign = if broad_signed_coh < 0.0 { -1.0 } else { 1.0 };
    let mut best_k = center;
    let mut best_corr = f64::NEG_INFINITY;
    for lag in (center - BAND_LAG_SEARCH_RADIUS)..=(center + BAND_LAG_SEARCH_RADIUS) {
        let start = (-lag).max(0);
        let end = (n - lag).min(n);
        if end <= start + 8 {
            continue;
        }
        let mut dot = 0.0_f64;
        let mut ed = 0.0_f64;
        let mut ew = 0.0_f64;
        for i in start..end {
            let d = f64::from(dry_band[i as usize]);
            let w = f64::from(wet_band[(i + lag) as usize]);
            dot += d * w;
            ed += d * d;
            ew += w * w;
        }
        let denom = (ed * ew).sqrt();
        if denom > 1.0e-18 {
            let c = pol_sign * (dot / denom);
            if c > best_corr {
                best_corr = c;
                best_k = lag;
            }
        }
    }
    let (lag, coh, _) = refine_fractional_lag_hybrid(dry_band, wet_band, best_k as f64, None);
    (lag, coh.abs().clamp(0.0, 1.0))
}

#[allow(clippy::too_many_arguments)]
fn bands_agree_on_ppm_drift(
    dry_e: &[f32],
    wet_e: &[f32],
    dry_l: &[f32],
    wet_l: &[f32],
    l_early: f64,
    l_late: f64,
    coh_early: f64,
    coh_late: f64,
    seed_span: f64,
    ppm_cur: f64,
) -> bool {
    let (d_e_lp, d_e_hp, ed_e, ed_e_lp, ed_e_hp) = split_first_order_lp_hp(dry_e);
    let (w_e_lp, w_e_hp, ew_e, ew_e_lp, ew_e_hp) = split_first_order_lp_hp(wet_e);
    let (d_l_lp, d_l_hp, ed_l, ed_l_lp, ed_l_hp) = split_first_order_lp_hp(dry_l);
    let (w_l_lp, w_l_hp, ew_l, ew_l_lp, ew_l_hp) = split_first_order_lp_hp(wet_l);

    let lp_active = ed_e_lp >= BAND_ACTIVE_ENERGY_RATIO * ed_e.max(1.0e-18)
        && ew_e_lp >= BAND_ACTIVE_ENERGY_RATIO * ew_e.max(1.0e-18)
        && ed_l_lp >= BAND_ACTIVE_ENERGY_RATIO * ed_l.max(1.0e-18)
        && ew_l_lp >= BAND_ACTIVE_ENERGY_RATIO * ew_l.max(1.0e-18);
    let hp_active = ed_e_hp >= BAND_ACTIVE_ENERGY_RATIO * ed_e.max(1.0e-18)
        && ew_e_hp >= BAND_ACTIVE_ENERGY_RATIO * ew_e.max(1.0e-18)
        && ed_l_hp >= BAND_ACTIVE_ENERGY_RATIO * ed_l.max(1.0e-18)
        && ew_l_hp >= BAND_ACTIVE_ENERGY_RATIO * ew_l.max(1.0e-18);
    if !lp_active || !hp_active {
        return true;
    }

    let (l_lp_e, coh_lp_e) = band_subwindow_lag(&d_e_lp, &w_e_lp, l_early, coh_early);
    let (l_lp_l, coh_lp_l) = band_subwindow_lag(&d_l_lp, &w_l_lp, l_late, coh_late);
    let (l_hp_e, coh_hp_e) = band_subwindow_lag(&d_e_hp, &w_e_hp, l_early, coh_early);
    let (l_hp_l, coh_hp_l) = band_subwindow_lag(&d_l_hp, &w_l_hp, l_late, coh_late);

    if coh_lp_e < 0.35 || coh_lp_l < 0.35 || coh_hp_e < 0.35 || coh_hp_l < 0.35 {
        return false;
    }
    let ppm_lp = ((l_lp_l - l_lp_e) / seed_span) * 1.0e6;
    let ppm_hp = ((l_hp_l - l_hp_e) / seed_span) * 1.0e6;
    if !ppm_lp.is_finite() || !ppm_hp.is_finite() {
        return false;
    }
    let tol = 5.0_f64.max(0.42 * ppm_cur.abs());
    (ppm_lp - ppm_hp).abs() <= tol
}

/// Estimates linear sample-clock skew (`ppm`) between `dry` and `wet` over `[0..N/4)` and
/// `[3N/4..N)`, gating polyphase resampling strictly to `law0a_ltv_flag == false`,
/// `early_coherence >= 0.75 && late_coherence >= 0.75`, and `1.0 < |ppm| <= 250.0`
/// (`ref[train.capture.alignment.multi-regime]`).
#[must_use]
pub fn estimate_ppm_clock_drift(
    dry: &[f32],
    wet: &[f32],
    max_lag_samples: usize,
    law0a_ltv_flag: bool,
) -> PpmDriftEstimate {
    let n = dry.len().min(wet.len());
    let mut out = PpmDriftEstimate {
        raw_ppm: 0.0,
        applied_ppm: 0.0,
        lag_at_zero_samples: 0.0,
        early_coherence: 0.0,
        late_coherence: 0.0,
        gated_applied: false,
    };
    if n < PPM_MIN_SAMPLES {
        return out;
    }

    let seg_len = n / 4;
    let late_start = n - seg_len;
    let (_, _, centroid_early) = peak_energy_subwindow(dry, 0, seg_len, seg_len);
    let (_, _, centroid_late) = peak_energy_subwindow(dry, late_start, n, seg_len);
    let e_early: f64 = dry[..seg_len]
        .iter()
        .map(|&x| f64::from(x) * f64::from(x))
        .sum();
    let e_late: f64 = dry[late_start..n]
        .iter()
        .map(|&x| f64::from(x) * f64::from(x))
        .sum();
    if e_early <= 1.0e-5 || e_late <= 1.0e-5 {
        return out;
    }

    let seed_len = if seg_len > 16_384 { 8_192 } else { seg_len };
    let (es, ee, c_early_seed) = peak_energy_subwindow(dry, 0, seg_len, seed_len);
    let (ls, le, c_late_seed) = peak_energy_subwindow(dry, late_start, n, seed_len);
    let max_drift_shift = ((n as f64) * PPM_MAX_ABS * 1.0e-6).ceil() as usize + 8;
    let search = max_lag_samples
        .saturating_add(max_drift_shift)
        .min(seed_len / 3)
        .max(8);
    let (Ok(c_early), Ok(c_late)) = (
        estimate_subsample_lag_and_gain(&dry[es..ee], &wet[es..ee], search),
        estimate_subsample_lag_and_gain(&dry[ls..le], &wet[ls..le], search),
    ) else {
        return out;
    };

    let (l_early, coh_e, _) =
        refine_fractional_lag_hybrid(&dry[es..ee], &wet[es..ee], c_early.total_lag_samples, None);
    let (l_late, coh_l, _) =
        refine_fractional_lag_hybrid(&dry[ls..le], &wet[ls..le], c_late.total_lag_samples, None);
    out.early_coherence = coh_e.abs().clamp(0.0, 1.0);
    out.late_coherence = coh_l.abs().clamp(0.0, 1.0);

    let seed_span = (c_late_seed - c_early_seed).max(1_000.0);
    let full_span = (centroid_late - centroid_early).max(1_000.0);
    let raw_ppm = ((l_late - l_early) / seed_span) * 1.0e6;
    if !raw_ppm.is_finite() {
        return out;
    }
    out.raw_ppm = raw_ppm;
    out.lag_at_zero_samples = (l_early - (raw_ppm * 1.0e-6) * c_early_seed).max(0.0);

    let abs_ppm = raw_ppm.abs();
    if !law0a_ltv_flag
        && abs_ppm > PPM_DEADBAND_MIN
        && abs_ppm <= PPM_MAX_ABS
        && out.early_coherence >= 0.50
        && out.late_coherence >= 0.50
    {
        let mut ppm_cur = raw_ppm;
        let mut lag_zero_cur = out.lag_at_zero_samples;
        let mut final_coh_e = out.early_coherence;
        let mut final_coh_l = out.late_coherence;
        for _ in 0..2 {
            let wet_u = crate::align::realign_fractional_kaiser64(wet, 0.0, ppm_cur, false);
            let center_int = lag_zero_cur.round() as isize;
            let best_late_seed = (center_int - 8..=center_int + 8)
                .max_by(|&a, &b| {
                    let score = |lag: isize| -> f64 {
                        let start = (-lag).max(0) as usize;
                        let end = ((seg_len as isize) - lag).min(seg_len as isize).max(0) as usize;
                        let mut dot = 0.0_f64;
                        for idx in start..end {
                            let j = (idx as isize + lag) as usize;
                            dot +=
                                f64::from(dry[late_start + idx]) * f64::from(wet_u[late_start + j]);
                        }
                        dot.abs()
                    };
                    score(a).total_cmp(&score(b))
                })
                .unwrap_or(center_int) as f64;
            let (l_e_u, ce_u, _) = refine_fractional_lag_hybrid(
                &dry[..seg_len],
                &wet_u[..seg_len],
                lag_zero_cur,
                None,
            );
            let (l_l_u, cl_u, _) = refine_fractional_lag_hybrid(
                &dry[late_start..n],
                &wet_u[late_start..n],
                best_late_seed,
                None,
            );
            final_coh_e = ce_u.abs().clamp(0.0, 1.0);
            final_coh_l = cl_u.abs().clamp(0.0, 1.0);
            let delta_ppm = ((l_l_u - l_e_u) / full_span) * 1.0e6;
            if !delta_ppm.is_finite() {
                break;
            }
            ppm_cur = (ppm_cur + delta_ppm).clamp(-2.0 * PPM_MAX_ABS, 2.0 * PPM_MAX_ABS);
            lag_zero_cur = (l_e_u - (delta_ppm * 1.0e-6) * centroid_early).max(0.0);
        }
        out.early_coherence = final_coh_e;
        out.late_coherence = final_coh_l;
        if final_coh_e >= PPM_QUARTER_MIN_COHERENCE
            && final_coh_l >= PPM_QUARTER_MIN_COHERENCE
            && ppm_cur.abs() > PPM_DEADBAND_MIN
            && ppm_cur.abs() <= PPM_MAX_ABS
            && bands_agree_on_ppm_drift(
                &dry[es..ee],
                &wet[es..ee],
                &dry[ls..le],
                &wet[ls..le],
                l_early,
                l_late,
                coh_e,
                coh_l,
                seed_span,
                ppm_cur,
            )
        {
            out.gated_applied = true;
            out.applied_ppm = ppm_cur;
            out.lag_at_zero_samples = lag_zero_cur;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::align::realign_fractional_kaiser64;

    #[test]
    fn test_ppm_clock_drift_gating_deadband_coherence_ltv_and_recovery() {
        let seed = [0x71_u8; 256];
        let (dry, _) = crate::stimulus::waveforms::synthesize_a5_musical_transient_coreset(
            &seed, 48_000, 1, 48_000,
        );

        // Short slice (< 24,000) returns zero
        let short = estimate_ppm_clock_drift(&dry[..16_000], &dry[..16_000], 64, false);
        assert_eq!(short.applied_ppm, 0.0);
        assert!(!short.gated_applied);

        // Deadband (<= 1.0 ppm) keeps applied_ppm = 0.0
        let wet_tiny = realign_fractional_kaiser64(&dry, -5.0, -0.4, false);
        let deadband = estimate_ppm_clock_drift(&dry, &wet_tiny, 64, false);
        assert!(deadband.raw_ppm.abs() <= 1.0);
        assert_eq!(deadband.applied_ppm, 0.0);
        assert!(!deadband.gated_applied);

        // +45 ppm LTI recovers accurate drift & passes coherence >= 0.75
        let wet_45 = realign_fractional_kaiser64(&dry, -18.4, -45.0, false);
        let est_45 = estimate_ppm_clock_drift(&dry, &wet_45, 128, false);
        assert!(est_45.gated_applied);
        assert!(est_45.early_coherence >= 0.75 && est_45.late_coherence >= 0.75);
        assert!((est_45.applied_ppm - 45.0).abs() < 3.0);

        // Law 0.A LTV flag blocks false clock-drift resampling on identical input
        let blocked_ltv = estimate_ppm_clock_drift(&dry, &wet_45, 128, true);
        assert!(!blocked_ltv.gated_applied);
        assert_eq!(blocked_ltv.applied_ppm, 0.0);
        assert!((blocked_ltv.raw_ppm - 45.0).abs() < 3.0);

        // Out-of-range (> 250 ppm) and borderline (+260 ppm) drifts rejected cleanly without clamping
        let wet_350 = realign_fractional_kaiser64(&dry, -10.0, -350.0, false);
        let rejected = estimate_ppm_clock_drift(&dry, &wet_350, 128, false);
        assert!(!rejected.gated_applied);
        assert_eq!(rejected.applied_ppm, 0.0);
        let wet_260 = realign_fractional_kaiser64(&dry, -10.0, -260.0, false);
        let est_260 = estimate_ppm_clock_drift(&dry, &wet_260, 128, false);
        assert!(!est_260.gated_applied);
        assert_eq!(est_260.applied_ppm, 0.0);

        // Uncorrelated noise fails >= 0.75 coherence gate
        let noise_wet: Vec<f32> = (0..dry.len())
            .map(|i| 0.2 * ((i as f32) * 1.17).sin())
            .collect();
        let low_coh = estimate_ppm_clock_drift(&dry, &noise_wet, 64, false);
        assert!(!low_coh.gated_applied);
        assert_eq!(low_coh.applied_ppm, 0.0);

        // Long SPCM-scale capture (192,000 samples > 65,536) at +45 ppm recovers drift cleanly,
        // while borderline +260 ppm is rejected cleanly without clamping at 250 ppm.
        let (dry_long, _) = crate::stimulus::waveforms::synthesize_a5_musical_transient_coreset(
            &seed, 192_000, 1, 48_000,
        );
        let wet_long = realign_fractional_kaiser64(&dry_long, -37.38, -45.0, false);
        let long_est = estimate_ppm_clock_drift(&dry_long, &wet_long, 128, false);
        assert!(long_est.gated_applied);
        assert!(long_est.early_coherence >= 0.75 && long_est.late_coherence >= 0.75);
        assert!((long_est.applied_ppm - 45.0).abs() < 2.0);

        let wet_long_260 = realign_fractional_kaiser64(&dry_long, -10.0, -260.0, false);
        let long_260 = estimate_ppm_clock_drift(&dry_long, &wet_long_260, 128, false);
        assert!(!long_260.gated_applied);
        assert_eq!(long_260.applied_ppm, 0.0);
    }

    fn process_720hz_hpf_tanh_clean_blend(dry: &[f32]) -> Vec<f32> {
        let a_hp = 2.0 * core::f64::consts::PI * 720.0 / 48_000.0;
        let g_hp = a_hp / (1.0 + a_hp);
        let mut drive_lp = 0.0_f64;
        let mut out = Vec::with_capacity(dry.len());
        for &s in dry {
            let x = f64::from(s);
            let clean_branch = 0.60 * x;
            drive_lp += g_hp * (x - drive_lp);
            let hp = x - drive_lp;
            let dirty_branch = 0.40 * (3.5 * hp).tanh();
            out.push((clean_branch + dirty_branch) as f32);
        }
        out
    }

    #[test]
    fn test_ppm_clock_drift_rejects_nonlinear_phase_bias_and_keeps_drifted_nonlinear() {
        let seed = [0x3D_u8; 256];
        let exc = crate::stimulus::pipeline::schoukens::build_schoukens_pintelon_coreset_48k(
            &seed,
            crate::stimulus::laws::TopologyProbeMode::Mono1To1,
            120_000,
            &std::collections::BTreeSet::new(),
        );
        let wet_nl_zero = process_720hz_hpf_tanh_clean_blend(&exc.dry_l);
        let est_zero = estimate_ppm_clock_drift(&exc.dry_l, &wet_nl_zero, 128, false);
        assert!(
            !est_zero.gated_applied && est_zero.applied_ppm == 0.0,
            "0-drift parallel clean-blend nonlinear signal must be rejected: {est_zero:?}"
        );

        let wet_nl_45 = realign_fractional_kaiser64(&wet_nl_zero, -12.3, -45.0, false);
        let est_45 = estimate_ppm_clock_drift(&exc.dry_l, &wet_nl_45, 128, false);
        assert!(
            est_45.gated_applied && (est_45.applied_ppm - 45.0).abs() < 10.0,
            "+45 ppm clock-drifted nonlinear signal must accept drift: {est_45:?}"
        );

        let p_len = crate::stimulus::pipeline::schoukens::SCHOUKENS_R1_PERIOD_SAMPLES;
        let mut full_dry = Vec::with_capacity(p_len + exc.dry_l.len());
        full_dry.extend_from_slice(&exc.dry_l[..p_len]);
        full_dry.extend_from_slice(&exc.dry_l);
        let full_nl_zero = process_720hz_hpf_tanh_clean_blend(&full_dry);
        let full_est_zero = estimate_ppm_clock_drift(&full_dry, &full_nl_zero, 128, false);
        assert!(
            !full_est_zero.gated_applied && full_est_zero.applied_ppm == 0.0,
            "0-drift R1-prepended nonlinear signal must be rejected: {full_est_zero:?}"
        );
        let full_nl_45 = realign_fractional_kaiser64(&full_nl_zero, -12.3, -45.0, false);
        let full_est_45 = estimate_ppm_clock_drift(&full_dry, &full_nl_45, 128, false);
        assert!(
            full_est_45.gated_applied && (full_est_45.applied_ppm - 45.0).abs() < 5.0,
            "+45 ppm clock-drifted R1-prepended nonlinear signal must recover +45 ppm: {full_est_45:?}"
        );
    }
}
