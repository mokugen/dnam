//! Pure data-driven scalar output-gain / trim proportionality probe and broadband sweep-window
//! spectral-shape classifier (`ADR-0030`, `REQ-1.6`, `REQ-1.9`).
//!
//! Identifies controls whose entire audio effect is a pure post-circuit multiplicative output
//! scalar `y(u, t) == alpha(u) * y_star(t)` (both stationary stops and smooth `MODE_A_SWEEP`
//! trajectories) with zero control-name heuristics, routing them strictly to `Slot31 { ch: 0..2 }`
//! with `z_head == 0` so output trim composes algebraically identically across unseen `L6` corners
//! and maintains `0.000 dB` `Live 2x <-> Master 4x` drift.

use super::super::stem::{AfarsControlMeta, AfarsControlStem};
use super::invariants::{MUTE_RMS_THRESHOLD, WindowInvariants, detect_single_varying_sweep_axis};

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

/// Minimum allowed linear gain ratio (`-22 dB`) before rejecting `PureOutputGain` so deep-mute
/// controls (`Master = 0%`) route via `z_head` linear-mute shift rather than clamping in `Slot31`.
const PURE_GAIN_MIN_LINEAR_RATIO: f64 = 0.08;
/// Maximum normalized transfer-function spectral shape residual `rho_gain` (`< 3%`) on
/// interior-anchored within-stem single-axis sweeps for `PureOutputGain` classification.
const WITHIN_STEM_PURE_GAIN_MAX_RHO: f64 = 0.03;

fn controls_differ_only_on(
    a_sw: &[u8; 16],
    a_u: &[f32; 16],
    b_sw: &[u8; 16],
    b_u: &[f32; 16],
    ctrl_idx: usize,
    meta: &AfarsControlMeta,
) -> bool {
    let p = meta.num_controls.min(16);
    if ctrl_idx >= p {
        return false;
    }
    let mut target_differs = false;
    for c in 0..p {
        let differs = if meta.is_switch(c) {
            a_sw[c] != b_sw[c]
        } else {
            (a_u[c] - b_u[c]).abs() > 1.0e-3
        };
        if c == ctrl_idx {
            target_differs = differs;
        } else if differs {
            return false;
        }
    }
    target_differs
}

fn companion_controls_match(
    a_sw: &[u8; 16],
    a_u: &[f32; 16],
    b_sw: &[u8; 16],
    b_u: &[f32; 16],
    ctrl_idx: usize,
    meta: &AfarsControlMeta,
) -> bool {
    let p = meta.num_controls.min(16);
    for c in 0..p {
        if c == ctrl_idx {
            continue;
        }
        let differs = if meta.is_switch(c) {
            a_sw[c] != b_sw[c]
        } else {
            (a_u[c] - b_u[c]).abs() > 1.0e-3
        };
        if differs {
            return false;
        }
    }
    true
}

/// Checks exact scale-invariance (`rho_gain < 0.03`, invariant THD/crest/slope/ZOH/dry-coherence,
/// no muted or deep-cut windows) across active windows of an interior-anchored single-axis sweep.
fn check_within_stem_sweep_pure_gain(stem_pos: usize, windows: &[WindowInvariants]) -> Option<f64> {
    let stem_wins: Vec<&WindowInvariants> =
        windows.iter().filter(|w| w.stem_pos == stem_pos).collect();
    if stem_wins.len() < 2 {
        return None;
    }
    // Deep mute (`< -70 dBFS`) cannot be represented by `Slot31` (`[0.0625, 16.0]`); route via
    // `z_head` linear-mute instead.
    if stem_wins.iter().any(|w| w.is_muted) {
        return None;
    }
    let min_db = stem_wins
        .iter()
        .map(|w| w.rms_gain_db)
        .fold(f64::INFINITY, f64::min);
    let max_db = stem_wins
        .iter()
        .map(|w| w.rms_gain_db)
        .fold(f64::NEG_INFINITY, f64::max);
    let span_db = max_db - min_db;
    if !span_db.is_finite() || span_db < 0.60 {
        return None;
    }
    // Reject > 22 dB dynamic attenuation span so `Slot31` never saturates at its -24 dB floor.
    if 10.0_f64.powf(-span_db / 20.0) < PURE_GAIN_MIN_LINEAR_RATIO {
        return None;
    }

    let mut compared = 0_usize;
    for (i, wa) in stem_wins.iter().enumerate() {
        for wb in stem_wins.iter().skip(i + 1) {
            if (wa.rms_gain_db - wb.rms_gain_db).abs() < 0.25 {
                continue;
            }
            let shared = wa.band16_valid_mask & wb.band16_valid_mask;
            // Skip narrowband chirp/two-tone pairs without aborting broadband pairs.
            if shared.count_ones() < 8 {
                continue;
            }
            // Pool adjacent band pairs into 8 octave-spaced super-bands to suppress 1-bin
            // low-frequency variance while remaining sensitive to >= 0.25 dB EQ tilt.
            let mut sb_diffs = [0.0_f64; 8];
            let mut sb_cnt = 0_usize;
            let mut sb_sum = 0.0_f64;
            for pair in 0..8 {
                let k0 = pair * 2;
                let k1 = k0 + 1;
                let mut acc = 0.0_f64;
                let mut n_in = 0_usize;
                for k in [k0, k1] {
                    if (shared & (1_u16 << k)) != 0 {
                        acc += wa.band16_bla_db[k] - wb.band16_bla_db[k];
                        n_in += 1;
                    }
                }
                if n_in > 0 {
                    let d = acc / (n_in as f64);
                    sb_diffs[sb_cnt] = d;
                    sb_sum += d;
                    sb_cnt += 1;
                }
            }
            if sb_cnt < 4 {
                continue;
            }
            let mean_db = sb_sum / (sb_cnt as f64);
            let mut err_sq = 0.0_f64;
            for &d in &sb_diffs[..sb_cnt] {
                let ratio = 10.0_f64.powf((d - mean_db) / 20.0);
                err_sq += (ratio - 1.0) * (ratio - 1.0);
            }
            let rho_gain = (err_sq / (sb_cnt as f64)).sqrt();
            if rho_gain >= WITHIN_STEM_PURE_GAIN_MAX_RHO {
                return None;
            }
            let nl_max = wa.nonlinear_ratio.max(wb.nonlinear_ratio);
            if (wa.nonlinear_ratio - wb.nonlinear_ratio).abs() > 0.02
                || (nl_max > 0.025 && (wa.feat[1] - wb.feat[1]).abs() >= 0.15)
            {
                return None;
            }
            if (wa.crest_ratio - wb.crest_ratio).abs() > 0.05
                || (wa.feat[5] - wb.feat[5]).abs() > 0.04
                || (wa.zoh_staircase_score - wb.zoh_staircase_score).abs() > 0.02
                || (wa.dry_corr_r2 - wb.dry_corr_r2).abs() > 0.03
            {
                return None;
            }
            compared += 1;
        }
    }
    (compared > 0).then_some(span_db)
}

/// Returns `true` iff every observed stationary 1-axis pair or single-axis sweep where ONLY
/// `ctrl_idx` varies is an exact post-circuit multiplicative scalar gain (and does not hit deep
/// mute `< -22 dB` requiring `z_head` linear-mute origin shift; `0` name heuristics).
pub(super) fn detect_pure_scalar_output_gain(
    ctrl_idx: usize,
    star_stem: &AfarsControlStem<'_>,
    stems: &[AfarsControlStem<'_>],
    meta: &AfarsControlMeta,
    is_stereo: bool,
    windows: &[WindowInvariants],
) -> bool {
    let mut checked = 0_usize;
    let mut max_delta_db = 0.0_f64;

    // 1. Stationary pairs differing strictly in `ctrl_idx` (works at any reference pivot or
    //    companion pose, not only `u_0 == 0`).
    let stat_stems: Vec<&AfarsControlStem<'_>> =
        stems.iter().filter(|s| s.enabled && !s.is_sweep).collect();
    for (i, sa) in stat_stems.iter().enumerate() {
        for sb in stat_stems.iter().skip(i + 1) {
            if !controls_differ_only_on(
                &sa.switch_opts,
                &sa.u_norm,
                &sb.switch_opts,
                &sb.u_norm,
                ctrl_idx,
                meta,
            ) {
                continue;
            }
            let n = sa.aligned_len().min(sb.aligned_len()).min(16_384);
            if n < 512 || sa.dry_l[..n] != sb.dry_l[..n] {
                return false;
            }
            let w = 256_usize.min(n / 4);
            let rms_a =
                (sa.target_l[w..n].iter().map(|&v| v * v).sum::<f64>() / ((n - w) as f64)).sqrt();
            let rms_b =
                (sb.target_l[w..n].iter().map(|&v| v * v).sum::<f64>() / ((n - w) as f64)).sqrt();
            if rms_a < MUTE_RMS_THRESHOLD || rms_b < MUTE_RMS_THRESHOLD {
                return false;
            }
            let (ref_s, cmp_s) = if rms_a >= rms_b { (sa, sb) } else { (sb, sa) };
            let Some(db_l) = check_window_scalar_proportionality(
                &ref_s.target_l[w..n],
                &cmp_s.target_l[w..n],
                false,
            ) else {
                return false;
            };
            if 10.0_f64.powf(-db_l / 20.0) < PURE_GAIN_MIN_LINEAR_RATIO {
                return false;
            }
            max_delta_db = max_delta_db.max(db_l);
            if is_stereo {
                let Some(db_r) = check_window_scalar_proportionality(
                    &ref_s.target_r[w..n],
                    &cmp_s.target_r[w..n],
                    false,
                ) else {
                    return false;
                };
                if 10.0_f64.powf(-db_r / 20.0) < PURE_GAIN_MIN_LINEAR_RATIO {
                    return false;
                }
                max_delta_db = max_delta_db.max(db_r);
            }
            checked += 1;
        }
    }

    // 2. Single-axis MODE_A_SWEEP stems where ONLY `ctrl_idx` varies across sweep windows.
    for (stem_pos, s) in stems.iter().enumerate() {
        if detect_single_varying_sweep_axis(s, meta) != Some(ctrl_idx) {
            continue;
        }
        let matches_star_companion = s.sweep_windows.first().is_some_and(|w| {
            companion_controls_match(
                &w.switch_opts,
                &w.u_norm,
                &star_stem.switch_opts,
                &star_stem.u_norm,
                ctrl_idx,
                meta,
            )
        });
        if matches_star_companion {
            let n_shared = s.aligned_len().min(star_stem.aligned_len());
            if n_shared < 1_024 || s.dry_l[..1_024] != star_stem.dry_l[..1_024] {
                return false;
            }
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
            if peak_win_rms < MUTE_RMS_THRESHOLD {
                return false;
            }
            for &(st, en) in &spans {
                let e: f64 = star_stem.target_l[st..en].iter().map(|&v| v * v).sum();
                let rms = (e / ((en - st) as f64)).sqrt();
                if rms < 0.12 * peak_win_rms {
                    continue;
                }
                let e_wet: f64 = s.target_l[st..en].iter().map(|&v| v * v).sum();
                if (e_wet / ((en - st) as f64)).sqrt() < MUTE_RMS_THRESHOLD {
                    return false;
                }
                let Some(db_l) = check_window_scalar_proportionality(
                    &star_stem.target_l[st..en],
                    &s.target_l[st..en],
                    true,
                ) else {
                    return false;
                };
                if 10.0_f64.powf(-db_l / 20.0) < PURE_GAIN_MIN_LINEAR_RATIO {
                    return false;
                }
                max_delta_db = max_delta_db.max(db_l);
                if is_stereo {
                    let Some(db_r) = check_window_scalar_proportionality(
                        &star_stem.target_r[st..en],
                        &s.target_r[st..en],
                        true,
                    ) else {
                        return false;
                    };
                    if 10.0_f64.powf(-db_r / 20.0) < PURE_GAIN_MIN_LINEAR_RATIO {
                        return false;
                    }
                    max_delta_db = max_delta_db.max(db_r);
                }
                checked += 1;
            }
        } else {
            let Some(span_db) = check_within_stem_sweep_pure_gain(stem_pos, windows) else {
                return false;
            };
            max_delta_db = max_delta_db.max(span_db);
            checked += 1;
        }
    }

    checked > 0 && max_delta_db >= PURE_GAIN_MIN_DELTA_DB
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
            !detect_pure_scalar_output_gain(0, &stems[0], &stems, &meta, false, &[]),
            "mild cubic drive sweep must NOT be misclassified as pure scalar output trim"
        );
        assert!(
            detect_pure_scalar_output_gain(1, &stems[0], &stems, &meta, false, &[]),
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
            detect_pure_scalar_output_gain(1, &stems_warm[0], &stems_warm, &meta, false, &[]),
            "warm-vs-cold onset transient in frames 0..64 must not mask pure scalar trim"
        );
        assert!(
            !detect_pure_scalar_output_gain(0, &stems_warm[0], &stems_warm, &meta, false, &[]),
            "cubic drive sweep must remain rejected under onset warmup skip"
        );

        assert!(detect_pure_scalar_output_gain(
            1,
            &stems[0],
            &stems,
            &meta,
            true,
            &[]
        ));
    }
}
