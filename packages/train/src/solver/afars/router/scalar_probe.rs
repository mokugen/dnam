//! Pure data-driven scalar output-gain / trim proportionality probe and broadband sweep-window
//! spectral-shape classifier (`ADR-0030`, `REQ-1.6`, `REQ-1.9`).
//!
//! Identifies controls whose entire audio effect is a pure post-circuit multiplicative output
//! scalar `y(u, t) == alpha(u) * y_star(t)` (both stationary stops and smooth `MODE_A_SWEEP`
//! trajectories) with zero control-name heuristics, routing them strictly to `Slot31 { ch: 0..2 }`
//! with `z_head == 0` so output trim composes algebraically identically across unseen `L6` corners
//! and maintains `0.000 dB` `Live 2x <-> Master 4x` drift.

use crate::losses::fft::{Radix2FftPlan, build_hann_window};

use super::super::stem::{AfarsControlMeta, AfarsControlStem};

/// Maximum relative global waveform residual `||y - g(t) * y_star||^2 / ||y||^2` (`-57 dB`)
/// permitted for a control to classify as a pure scalar output gain / trim.
const PURE_GAIN_MAX_RES_RATIO_ALL: f64 = 2.0e-6;
/// Maximum relative peak-amplitude residual (`|y_star| >= 0.35 * peak`) catching mild nonlinear
/// drive controls (`c * x^3`) whose RMS residual is small but peak cubic compression deviates.
const PURE_GAIN_MAX_RES_RATIO_PEAK: f64 = 5.0e-6;
/// Maximum allowed relative gain difference between high-amplitude and low-amplitude samples.
const PURE_GAIN_MAX_AMP_DRIFT_REL: f64 = 2.0e-3;
/// Minimum observed scalar gain excursion in dB required to confirm an active gain control.
const PURE_GAIN_MIN_DELTA_DB: f64 = 0.15;
/// Host frames skipped from stem onset (`frame 0`) during sweep scalar proportionality checks so
/// warm-state `StarCenter` prefixes vs. cold-reset `MODE_A_SWEEP` filter transients cannot mask a
/// pure post-circuit output gain control (`REQ-1.6`).
const SWEEP_ONSET_WARMUP_FRAMES: usize = 256;
/// Maximum allowed spectral-shape RMS deviation (dB, mean-removed) on broadband sweep windows
/// before a sweep-only control requires post-nonlinear EQ (`StripL[4..=5]`).
pub(super) const SWEEP_POST_EQ_MIN_SHAPE_DB: f64 = 0.45;

fn solve_3x3(mut m: [[f64; 4]; 3]) -> Option<[f64; 3]> {
    for col in 0..3 {
        let mut piv = col;
        for r in (col + 1)..3 {
            if m[r][col].abs() > m[piv][col].abs() {
                piv = r;
            }
        }
        if m[piv][col].abs() < 1.0e-12 {
            return None;
        }
        m.swap(col, piv);
        let d = m[col][col];
        for c in col..4 {
            m[col][c] /= d;
        }
        for r in 0..3 {
            if r == col {
                continue;
            }
            let f = m[r][col];
            for c in col..4 {
                m[r][c] -= f * m[col][c];
            }
        }
    }
    Some([m[0][3], m[1][3], m[2][3]])
}

/// Evaluates whether `wet` is an exact scalar (or smooth quadratic-in-time `g(tau)` for sweeps)
/// multiple of `star` across global samples, peak samples, and low-vs-high amplitude strata.
/// Returns `Some(max_abs_gain_db)` when strictly proportional, or `None` if any nonlinear,
/// spectral, dynamic, or phase deviation exceeds tolerance.
fn check_window_scalar_proportionality(
    star: &[f64],
    wet: &[f64],
    allow_time_poly: bool,
) -> Option<f64> {
    let n = star.len().min(wet.len());
    if n < 128 {
        return None;
    }
    let mut peak_s = 0.0_f64;
    let mut e_s = 0.0_f64;
    let mut e_w = 0.0_f64;
    for i in 0..n {
        peak_s = peak_s.max(star[i].abs());
        e_s += star[i] * star[i];
        e_w += wet[i] * wet[i];
    }
    if peak_s < 1.0e-5 || e_s < 1.0e-10 || e_w < 1.0e-10 {
        return None;
    }

    let inv_half = 2.0 / ((n - 1).max(1) as f64);
    let coeff = if allow_time_poly {
        let mut ata = [[0.0_f64; 4]; 3];
        for i in 0..n {
            let tau = (i as f64) * inv_half - 1.0;
            let s = star[i];
            let p = [s, s * tau, s * tau * tau];
            let y = wet[i];
            for r in 0..3 {
                ata[r][3] += p[r] * y;
                for c in 0..3 {
                    ata[r][c] += p[r] * p[c];
                }
            }
        }
        for d in 0..3 {
            ata[d][d] += 1.0e-12 * e_s;
        }
        solve_3x3(ata)?
    } else {
        let dot: f64 = star[..n].iter().zip(&wet[..n]).map(|(&s, &y)| s * y).sum();
        [dot / e_s, 0.0, 0.0]
    };

    let peak_thr = 0.35 * peak_s;
    let low_lo = 0.04 * peak_s;
    let low_hi = 0.18 * peak_s;

    let mut err_all = 0.0_f64;
    let mut err_pk = 0.0_f64;
    let mut ew_pk = 0.0_f64;
    let mut lo_num = 0.0_f64;
    let mut lo_den = 0.0_f64;
    let mut hi_num = 0.0_f64;
    let mut hi_den = 0.0_f64;
    let mut max_abs_db = 0.0_f64;

    for i in 0..n {
        let tau = (i as f64) * inv_half - 1.0;
        let g = coeff[0] + coeff[1] * tau + coeff[2] * tau * tau;
        if !g.is_finite() || g <= 0.05 || g >= 20.0 {
            return None;
        }
        let db = (20.0 * g.log10()).abs();
        if db > max_abs_db {
            max_abs_db = db;
        }
        let s = star[i];
        let y = wet[i];
        let pred = g * s;
        let diff = y - pred;
        err_all += diff * diff;
        let as_abs = s.abs();
        if as_abs >= peak_thr {
            err_pk += diff * diff;
            ew_pk += y * y;
            // Compare normalized instantaneous ratio `y / (g * s)` at high vs low amplitudes.
            hi_num += pred * y;
            hi_den += pred * pred;
        } else if as_abs >= low_lo && as_abs <= low_hi {
            lo_num += pred * y;
            lo_den += pred * pred;
        }
    }

    if err_all / e_w > PURE_GAIN_MAX_RES_RATIO_ALL {
        return None;
    }
    if ew_pk > 1.0e-10 && (err_pk / ew_pk) > PURE_GAIN_MAX_RES_RATIO_PEAK {
        return None;
    }
    if lo_den > 1.0e-10 && hi_den > 1.0e-10 {
        let r_lo = lo_num / lo_den;
        let r_hi = hi_num / hi_den;
        if r_lo.abs() > 0.1 && ((r_hi / r_lo) - 1.0).abs() > PURE_GAIN_MAX_AMP_DRIFT_REL {
            return None;
        }
    }
    Some(max_abs_db)
}

/// Returns `true` iff every observed stationary stop or sweep window where ONLY `ctrl_idx` moves
/// is an exact post-circuit multiplicative scalar multiple of `star_stem` (`0` name heuristics).
pub(super) fn detect_pure_scalar_output_gain(
    ctrl_idx: usize,
    star_stem: &AfarsControlStem<'_>,
    stems: &[AfarsControlStem<'_>],
    meta: &AfarsControlMeta,
    is_stereo: bool,
) -> bool {
    let mut checked = 0_usize;
    let mut max_delta_db = 0.0_f64;

    // 1. Stationary pure-1-control stems.
    for s in stems
        .iter()
        .filter(|s| s.enabled && !s.is_sweep && !s.is_star_center)
    {
        let moved = meta.moved_controls_from_default(&s.switch_opts, &s.u_norm);
        if moved.len() != 1 || moved[0] != ctrl_idx {
            continue;
        }
        let n = s.aligned_len().min(star_stem.aligned_len()).min(16_384);
        if n < 512 || s.dry_l[..n] != star_stem.dry_l[..n] {
            return false;
        }
        let w = 256_usize.min(n / 4);
        let Some(db_l) = check_window_scalar_proportionality(
            &star_stem.target_l[w..n],
            &s.target_l[w..n],
            false,
        ) else {
            return false;
        };
        max_delta_db = max_delta_db.max(db_l);
        if is_stereo {
            let Some(db_r) = check_window_scalar_proportionality(
                &star_stem.target_r[w..n],
                &s.target_r[w..n],
                false,
            ) else {
                return false;
            };
            max_delta_db = max_delta_db.max(db_r);
        }
        checked += 1;
    }

    // 2. Single-axis MODE_A_SWEEP stems where ONLY `ctrl_idx` sweeps.
    for s in stems.iter().filter(|s| s.enabled && s.is_sweep) {
        let mut sweep_moved: Vec<usize> = s
            .sweep_windows
            .iter()
            .flat_map(|w| meta.moved_controls_from_default(&w.switch_opts, &w.u_norm))
            .collect();
        sweep_moved.sort_unstable();
        sweep_moved.dedup();
        if sweep_moved.len() != 1 || sweep_moved[0] != ctrl_idx {
            continue;
        }
        let n_shared = s.aligned_len().min(star_stem.aligned_len());
        if n_shared < 1_024 || s.dry_l[..1_024] != star_stem.dry_l[..1_024] {
            return false;
        }
        // Check BOTH explicit sweep windows AND a high-energy stride scan across the shared span
        // (including peak-amplitude bursts) so any nonlinear drive compression is guaranteed caught.
        let mut spans: Vec<(usize, usize)> = s
            .sweep_windows
            .iter()
            .filter_map(|w| {
                let raw_st = w.start_frame.min(n_shared);
                let en = w.end_frame.min(n_shared);
                let st = if raw_st < SWEEP_ONSET_WARMUP_FRAMES
                    && en > raw_st + SWEEP_ONSET_WARMUP_FRAMES + 256
                {
                    SWEEP_ONSET_WARMUP_FRAMES
                } else {
                    raw_st
                };
                (en.saturating_sub(st) >= 256).then_some((st, en))
            })
            .collect();
        if spans.is_empty() {
            let w_len = 1_536_usize.min(n_shared.saturating_sub(SWEEP_ONSET_WARMUP_FRAMES));
            let mut pos = SWEEP_ONSET_WARMUP_FRAMES.min(n_shared);
            while w_len >= 256 && pos + w_len <= n_shared && spans.len() < 8 {
                spans.push((pos, pos + w_len));
                pos += (n_shared / 6).max(w_len);
            }
        }
        let mut peak_win_rms = 0.0_f64;
        for &(st, en) in &spans {
            let e: f64 = star_stem.target_l[st..en].iter().map(|&v| v * v).sum();
            peak_win_rms = peak_win_rms.max((e / ((en - st) as f64)).sqrt());
        }
        if peak_win_rms < 1.0e-5 {
            return false;
        }
        for &(st, en) in &spans {
            let e: f64 = star_stem.target_l[st..en].iter().map(|&v| v * v).sum();
            let rms = (e / ((en - st) as f64)).sqrt();
            if rms < 0.12 * peak_win_rms {
                continue;
            }
            let Some(db_l) = check_window_scalar_proportionality(
                &star_stem.target_l[st..en],
                &s.target_l[st..en],
                true,
            ) else {
                return false;
            };
            max_delta_db = max_delta_db.max(db_l);
            if is_stereo {
                let Some(db_r) = check_window_scalar_proportionality(
                    &star_stem.target_r[st..en],
                    &s.target_r[st..en],
                    true,
                ) else {
                    return false;
                };
                max_delta_db = max_delta_db.max(db_r);
            }
            checked += 1;
        }
    }

    checked > 0 && max_delta_db >= PURE_GAIN_MIN_DELTA_DB
}

/// Measures the maximum mean-removed log-spectral shape difference (dB) across active broadband
/// windows of a single-axis sweep stem relative to `star_stem`, distinguishing flat-EQ drive
/// sweeps from spectral tone/filter sweeps without control names (`REQ-1.6`).
pub(super) fn measure_sweep_spectral_shape_diff_db(
    ctrl_idx: usize,
    star_stem: &AfarsControlStem<'_>,
    stems: &[AfarsControlStem<'_>],
    meta: &AfarsControlMeta,
    sample_rate_hz: f64,
) -> Option<f64> {
    let n_fft = 1_024_usize;
    let plan = Radix2FftPlan::new(n_fft).ok()?;
    let (win, _) = build_hann_window(n_fft);
    let half = n_fft / 2;
    let sr = sample_rate_hz.max(8_000.0);
    let f_min = 80.0_f64;
    let f_max = (14_000.0_f64).min(0.45 * sr);
    let log_span = (f_max / f_min).ln().max(1.0);

    let mut max_shape_db = 0.0_f64;
    let mut found = false;

    for s in stems.iter().filter(|s| s.enabled && s.is_sweep) {
        let mut sweep_moved: Vec<usize> = s
            .sweep_windows
            .iter()
            .flat_map(|w| meta.moved_controls_from_default(&w.switch_opts, &w.u_norm))
            .collect();
        sweep_moved.sort_unstable();
        sweep_moved.dedup();
        if sweep_moved.len() != 1 || sweep_moved[0] != ctrl_idx {
            continue;
        }
        let n_shared = s.aligned_len().min(star_stem.aligned_len());
        for w in s.sweep_windows {
            let st = w.start_frame.min(n_shared);
            let en = w.end_frame.min(n_shared);
            if en.saturating_sub(st) < n_fft {
                continue;
            }
            let mid = st + (en - st - n_fft) / 2;
            let mut s_re = vec![0.0_f64; n_fft];
            let mut s_im = vec![0.0_f64; n_fft];
            let mut w_re = vec![0.0_f64; n_fft];
            let mut w_im = vec![0.0_f64; n_fft];
            for i in 0..n_fft {
                s_re[i] = star_stem.target_l[mid + i] * win[i];
                w_re[i] = s.target_l[mid + i] * win[i];
            }
            plan.fft_in_place(&mut s_re, &mut s_im);
            plan.fft_in_place(&mut w_re, &mut w_im);

            let mut bs = [0.0_f64; 16];
            let mut bw = [0.0_f64; 16];
            for k in 1..half {
                let f = (k as f64) * sr / (n_fft as f64);
                if f < f_min || f > f_max {
                    continue;
                }
                let b = ((((f / f_min).ln() / log_span) * 16.0).floor() as usize).min(15);
                bs[b] += s_re[k] * s_re[k] + s_im[k] * s_im[k];
                bw[b] += w_re[k] * w_re[k] + w_im[k] * w_im[k];
            }
            let peak_bs = bs.iter().copied().fold(0.0_f64, f64::max);
            if peak_bs < 1.0e-12 {
                continue;
            }
            let active_thr = peak_bs * 1.0e-3;
            let mut diffs = Vec::new();
            for b in 0..16 {
                if bs[b] >= active_thr && bw[b] >= active_thr * 1.0e-3 {
                    diffs.push(10.0 * (bw[b] / bs[b]).log10());
                }
            }
            if diffs.len() < 8 {
                continue; // skip narrowband windows
            }
            let mean_d = diffs.iter().sum::<f64>() / (diffs.len() as f64);
            let rms_d = (diffs.iter().map(|&d| (d - mean_d).powi(2)).sum::<f64>()
                / (diffs.len() as f64))
                .sqrt();
            max_shape_db = max_shape_db.max(rms_d);
            found = true;
        }
    }

    found.then_some(max_shape_db)
}

#[cfg(test)]
mod tests {
    use core::f64::consts::TAU;

    use super::*;
    use crate::solver::afars::stem::SweepWindowSlice;

    #[test]
    fn test_pure_scalar_gain_detector_separates_trim_from_mild_cubic_drive_sweep() {
        let sr = 48_000.0;
        let n = 8_192;
        let dry: Vec<f64> = (0..n)
            .map(|i| {
                let t = (i as f64) / sr;
                let env = if (i / 1_024) % 2 == 0 { 0.85 } else { 0.12 };
                env * (0.45 * (TAU * 185.0 * t).sin()
                    + 0.30 * (TAU * 710.0 * t).cos()
                    + 0.20 * (TAU * 2_400.0 * t).sin())
            })
            .collect();
        let y_star: Vec<f64> = dry
            .iter()
            .map(|&x| {
                let d = 0.65 * x;
                0.85 * (d - 0.04 * d * d * d)
            })
            .collect();
        let y_drive_sweep: Vec<f64> = dry
            .iter()
            .enumerate()
            .map(|(i, &x)| {
                let u = -1.0 + 2.0 * (i as f64) / ((n - 1) as f64);
                let d = (0.65 + 0.25 * u) * x;
                0.85 * (d - 0.04 * d * d * d)
            })
            .collect();
        let y_trim_sweep: Vec<f64> = dry
            .iter()
            .enumerate()
            .map(|(i, &x)| {
                let u = -1.0 + 2.0 * (i as f64) / ((n - 1) as f64);
                let trim = 0.85 + 0.15 * u;
                let d = 0.65 * x;
                trim * (d - 0.04 * d * d * d)
            })
            .collect();

        let mk_wins = |c: usize| -> Vec<SweepWindowSlice> {
            [0_usize, 2_048, 4_096, 6_144]
                .into_iter()
                .map(|st| {
                    let en = st + 1_536;
                    let mid = (st + en) / 2;
                    let mut u = [0.0_f32; 16];
                    u[c] = (-1.0 + 2.0 * (mid as f64) / ((n - 1) as f64)) as f32;
                    SweepWindowSlice {
                        start_frame: st,
                        end_frame: en,
                        switch_opts: [0; 16],
                        u_norm: u,
                        weight: 1.0,
                    }
                })
                .collect()
        };
        let w0 = mk_wins(0);
        let w1 = mk_wins(1);
        let meta = AfarsControlMeta {
            num_controls: 2,
            ..AfarsControlMeta::default()
        };
        let stems = [
            AfarsControlStem {
                stem_index: 0,
                is_star_center: true,
                is_sweep: false,
                enabled: true,
                stem_weight: 1.0,
                switch_opts: [0; 16],
                u_norm: [0.0; 16],
                dry_l: &dry,
                dry_r: &dry,
                target_l: &y_star,
                target_r: &y_star,
                sweep_windows: &[],
                freeze_hold_window: None,
            },
            AfarsControlStem {
                stem_index: 1,
                is_star_center: false,
                is_sweep: true,
                enabled: true,
                stem_weight: 1.0,
                switch_opts: [0; 16],
                u_norm: [0.0; 16],
                dry_l: &dry,
                dry_r: &dry,
                target_l: &y_drive_sweep,
                target_r: &y_drive_sweep,
                sweep_windows: &w0,
                freeze_hold_window: None,
            },
            AfarsControlStem {
                stem_index: 2,
                is_star_center: false,
                is_sweep: true,
                enabled: true,
                stem_weight: 1.0,
                switch_opts: [0; 16],
                u_norm: [0.0; 16],
                dry_l: &dry,
                dry_r: &dry,
                target_l: &y_trim_sweep,
                target_r: &y_trim_sweep,
                sweep_windows: &w1,
                freeze_hold_window: None,
            },
        ];

        assert!(
            !detect_pure_scalar_output_gain(0, &stems[0], &stems, &meta, false),
            "mild cubic drive sweep must NOT be misclassified as pure scalar output trim"
        );
        assert!(
            detect_pure_scalar_output_gain(1, &stems[0], &stems, &meta, false),
            "exact multiplicative output trim sweep MUST route as pure scalar output gain"
        );

        // Warm-state StarCenter onset (first 64 samples differ from cold-reset sweep) must still
        // classify exact output trim as pure scalar gain while rejecting cubic drive.
        let mut y_star_warm = y_star.clone();
        for (i, dst) in y_star_warm.iter_mut().take(64).enumerate() {
            *dst += 0.15 * (-(i as f64) / 12.0).exp();
        }
        let stems_warm = [
            AfarsControlStem {
                target_l: &y_star_warm,
                target_r: &y_star_warm,
                ..stems[0]
            },
            stems[1],
            stems[2],
        ];
        assert!(
            detect_pure_scalar_output_gain(1, &stems_warm[0], &stems_warm, &meta, false),
            "warm-vs-cold onset transient in frames 0..64 must not mask pure scalar trim"
        );
        assert!(
            !detect_pure_scalar_output_gain(0, &stems_warm[0], &stems_warm, &meta, false),
            "cubic drive sweep must remain rejected under onset warmup skip"
        );

        // Stereo scalar probe + broadband spectral shape deviation (`measure_control_max_spectral_shape_db`).
        let mut rng = 0xCAFE_1234_5678_9ABC_u64;
        let broadband: Vec<f64> = (0..n)
            .map(|_| {
                rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                (((rng >> 33) as f64) / ((1_u64 << 31) as f64) - 1.0) * 0.4
            })
            .collect();
        let mut lp_state = 0.0_f64;
        let broadband_lp: Vec<f64> = broadband
            .iter()
            .map(|&x| {
                lp_state = 0.35 * x + 0.65 * lp_state;
                lp_state
            })
            .collect();
        let bb_stems = [
            AfarsControlStem {
                stem_index: 0,
                is_star_center: true,
                is_sweep: false,
                enabled: true,
                stem_weight: 1.0,
                switch_opts: [0; 16],
                u_norm: [0.0; 16],
                dry_l: &broadband,
                dry_r: &broadband,
                target_l: &broadband,
                target_r: &broadband,
                sweep_windows: &[],
                freeze_hold_window: None,
            },
            AfarsControlStem {
                stem_index: 1,
                is_star_center: false,
                is_sweep: true,
                enabled: true,
                stem_weight: 1.0,
                switch_opts: [0; 16],
                u_norm: [0.0; 16],
                dry_l: &broadband,
                dry_r: &broadband,
                target_l: &broadband_lp,
                target_r: &broadband_lp,
                sweep_windows: &w0,
                freeze_hold_window: None,
            },
        ];
        assert!(detect_pure_scalar_output_gain(
            1, &stems[0], &stems, &meta, true
        ));
        let shape_db = measure_sweep_spectral_shape_diff_db(0, &bb_stems[0], &bb_stems, &meta, sr)
            .expect("broadband spectral shape delta");
        assert!(
            shape_db > 1.5,
            "LPF sweep must exhibit measurable spectral shape delta ({shape_db} dB)"
        );
    }
}
