//! 36-ERB anchor-window companion power-transfer estimator for `PureOutputGain` sweeps on
//! arbitrary nonzero Halton companion poses (`P >= 3`, `k >= 2`; `ADR-0030`, `REQ-1.6`).

use crate::losses::fft::{Radix2FftPlan, build_hann_window};

use super::super::super::stem::AfarsControlStem;
use super::PureGainCurve1D;

const ERB_BANDS: usize = 36;
const ERB_FFT_N: usize = 512;
const ERB_F_LO_HZ: f64 = 20.0;
const ERB_F_HI_HZ: f64 = 20_000.0;
const MUTED_WIN_RMS: f64 = 3.162_277_660_168_379_5e-4; // -70 dBFS

fn hz_to_erb(f_hz: f64) -> f64 {
    21.4 * (0.004_37 * f_hz.max(0.0) + 1.0).log10()
}

fn erb_band_for_bin(bin: usize, sr_hz: f64) -> Option<usize> {
    let f = (bin as f64) * sr_hz / (ERB_FFT_N as f64);
    let f_hi = ERB_F_HI_HZ.min(0.49 * sr_hz);
    if f < ERB_F_LO_HZ || f > f_hi || f_hi <= ERB_F_LO_HZ {
        return None;
    }
    let e_lo = hz_to_erb(ERB_F_LO_HZ);
    let e_hi = hz_to_erb(f_hi);
    let t = ((hz_to_erb(f) - e_lo) / (e_hi - e_lo).max(1.0e-6)).clamp(0.0, 0.999_999);
    Some((t * (ERB_BANDS as f64)) as usize)
}

fn compute_window_erb36_psd(
    sig: &[f64],
    plan: &Radix2FftPlan,
    hann: &[f64],
    bin_band: &[Option<usize>],
) -> [f64; ERB_BANDS] {
    let mut psd = [0.0_f64; ERB_BANDS];
    let n = sig.len();
    if n < ERB_FFT_N {
        return psd;
    }
    let hop = ERB_FFT_N / 2;
    let mut re = vec![0.0_f64; ERB_FFT_N];
    let mut im = vec![0.0_f64; ERB_FFT_N];
    let mut segs = 0_usize;
    let mut pos = 0_usize;
    while pos + ERB_FFT_N <= n {
        for k in 0..ERB_FFT_N {
            re[k] = sig[pos + k] * hann[k];
            im[k] = 0.0;
        }
        plan.fft_in_place(&mut re, &mut im);
        for (bin, &band_opt) in bin_band.iter().enumerate() {
            if let Some(b) = band_opt {
                psd[b] += re[bin] * re[bin] + im[bin] * im[bin];
            }
        }
        segs += 1;
        pos += hop;
    }
    if segs > 0 {
        let inv = 1.0 / (segs as f64);
        for v in &mut psd {
            *v *= inv;
        }
    }
    psd
}

fn normalized_collinearity_rmse(pts: &[(f64, f64)]) -> f64 {
    if pts.len() < 3 {
        return 0.0;
    }
    let n = pts.len() as f64;
    let mu = pts.iter().map(|&(u, _)| u).sum::<f64>() / n;
    let my = pts.iter().map(|&(_, y)| y).sum::<f64>() / n;
    let (mut sxx, mut sxy) = (0.0_f64, 0.0_f64);
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for &(u, y) in pts {
        sxx += (u - mu) * (u - mu);
        sxy += (u - mu) * (y - my);
        lo = lo.min(y);
        hi = hi.max(y);
    }
    let span = (hi - lo).max(1.0e-6);
    if sxx <= 1.0e-12 {
        return 0.0;
    }
    let slope = sxy / sxx;
    let mse = pts
        .iter()
        .map(|&(u, y)| {
            let e = y - (my + slope * (u - mu));
            e * e
        })
        .sum::<f64>()
        / n;
    mse.sqrt() / span
}

/// Extracts exact `PureOutputGain` `Slot31` octave curve `g_pure(u)` on a sweep whose constant
/// Halton companions `u_{-c}` depart from `pivot_u` (`P >= 3`, `k >= 2`): measures the exact
/// 36-ERB companion power transfer `T_b(u_{-c}) = E_wet,b(w_anc) / E_dry,b(w_anc)` on the
/// broadband anchor window `w_anc` (`u_c ~ pivot_u[c]`) over the exact tail-centroid slice
/// `[start + 0.35 * len .. end]` matching `u_norm`, so `0.5 * log2(sum E_wet,b / sum T_b E_dry,b)`
/// recovers `Slot31` across all 9 V-fold windows (`R1..R4`) with `0.00 dB` companion EQ bias.
pub(in super::super) fn extract_pure_gain_curve_from_erb_transfer(
    stem: &AfarsControlStem<'_>,
    axis_c: usize,
    pivot_u_c: f32,
    sr_hz: f64,
    is_stereo: bool,
) -> Option<PureGainCurve1D> {
    let n_al = stem.aligned_len();
    if stem.sweep_windows.len() < 2 || n_al < ERB_FFT_N {
        return None;
    }
    let plan = Radix2FftPlan::new(ERB_FFT_N).ok()?;
    let (hann, _) = build_hann_window(ERB_FFT_N);
    let bin_band: Vec<Option<usize>> = (0..=(ERB_FFT_N / 2))
        .map(|bin| erb_band_for_bin(bin, sr_hz))
        .collect();

    struct WinErb {
        u_val: f64,
        e_dry_l: [f64; ERB_BANDS],
        e_dry_r: [f64; ERB_BANDS],
        e_wet_l: [f64; ERB_BANDS],
        e_wet_r: [f64; ERB_BANDS],
        active_bands: usize,
    }

    let mut wins = Vec::with_capacity(stem.sweep_windows.len());
    for w in stem.sweep_windows {
        let st = w.start_frame.min(n_al);
        let en = w.end_frame.min(n_al);
        let len = en.saturating_sub(st);
        // Align strictly to the `[0.35 .. 1.00]` tail slice whose energy centroid defines `w.u_norm`.
        let tail_off = (len * 7) / 20;
        let lo = (st + tail_off).min(en);
        let hi = en;
        if hi.saturating_sub(lo) < ERB_FFT_N {
            continue;
        }
        let rms_l =
            (stem.target_l[lo..hi].iter().map(|&v| v * v).sum::<f64>() / ((hi - lo) as f64)).sqrt();
        if rms_l < MUTED_WIN_RMS {
            continue;
        }
        let e_dry_l = compute_window_erb36_psd(&stem.dry_l[lo..hi], &plan, &hann, &bin_band);
        let e_wet_l = compute_window_erb36_psd(&stem.target_l[lo..hi], &plan, &hann, &bin_band);
        let (e_dry_r, e_wet_r) = if is_stereo {
            (
                compute_window_erb36_psd(&stem.dry_r[lo..hi], &plan, &hann, &bin_band),
                compute_window_erb36_psd(&stem.target_r[lo..hi], &plan, &hann, &bin_band),
            )
        } else {
            (e_dry_l, e_wet_l)
        };
        let max_d = e_dry_l.iter().copied().fold(0.0_f64, f64::max);
        if max_d <= 1.0e-14 {
            continue;
        }
        let active_bands = e_dry_l.iter().filter(|&&e| e >= 1.0e-3 * max_d).count();
        wins.push(WinErb {
            u_val: f64::from(w.u_norm[axis_c]),
            e_dry_l,
            e_dry_r,
            e_wet_l,
            e_wet_r,
            active_bands,
        });
    }
    if wins.len() < 2 {
        return None;
    }

    let anchor = f64::from(pivot_u_c);
    let max_active = wins.iter().map(|w| w.active_bands).max().unwrap_or(0);
    let bw_floor = (max_active * 2 / 3).max(8).min(max_active);
    let anc_idx = wins
        .iter()
        .enumerate()
        .filter(|(_, w)| w.active_bands >= bw_floor)
        .min_by(|(_, a), (_, b)| {
            (a.u_val - anchor)
                .abs()
                .total_cmp(&(b.u_val - anchor).abs())
        })
        .map(|(i, _)| i)?;
    let anc = &wins[anc_idx];
    let max_anc_l = anc.e_dry_l.iter().copied().fold(0.0_f64, f64::max);
    let max_anc_r = anc.e_dry_r.iter().copied().fold(0.0_f64, f64::max);
    let mut t_l = [0.0_f64; ERB_BANDS];
    let mut t_r = [0.0_f64; ERB_BANDS];
    let mut t_valid = [false; ERB_BANDS];
    for b in 0..ERB_BANDS {
        if anc.e_dry_l[b] >= 1.0e-4 * max_anc_l && anc.e_wet_l[b] > 1.0e-18 {
            t_l[b] = anc.e_wet_l[b] / anc.e_dry_l[b];
            t_r[b] =
                if is_stereo && anc.e_dry_r[b] >= 1.0e-4 * max_anc_r && anc.e_wet_r[b] > 1.0e-18 {
                    anc.e_wet_r[b] / anc.e_dry_r[b]
                } else {
                    t_l[b]
                };
            t_valid[b] = true;
        }
    }

    let mut raw_pts: Vec<(f64, [f64; 2])> = Vec::with_capacity(wins.len());
    for w in &wins {
        let max_dl = w.e_dry_l.iter().copied().fold(0.0_f64, f64::max);
        let max_dr = w.e_dry_r.iter().copied().fold(0.0_f64, f64::max);
        let (mut num_l, mut den_l, mut num_r, mut den_r) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
        for b in 0..ERB_BANDS {
            if !t_valid[b] {
                continue;
            }
            if w.e_dry_l[b] >= 1.0e-3 * max_dl {
                num_l += w.e_wet_l[b];
                den_l += t_l[b] * w.e_dry_l[b];
            }
            if is_stereo && w.e_dry_r[b] >= 1.0e-3 * max_dr {
                num_r += w.e_wet_r[b];
                den_r += t_r[b] * w.e_dry_r[b];
            }
        }
        if den_l <= 1.0e-16 || num_l <= 1.0e-16 {
            continue;
        }
        let rl = (num_l / den_l).sqrt().clamp(0.0625, 16.0);
        let rr = if is_stereo && den_r > 1.0e-16 && num_r > 1.0e-16 {
            (num_r / den_r).sqrt().clamp(0.0625, 16.0)
        } else {
            rl
        };
        raw_pts.push((w.u_val, [rl, rr]));
    }
    if raw_pts.len() < 2 {
        return None;
    }

    // Merge near-identical abscissae (`<= 0.04`) while preserving distinct slope points near edges.
    raw_pts.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut merged: Vec<(f64, [f64; 2], usize)> = Vec::with_capacity(raw_pts.len());
    for (u, r) in raw_pts {
        if let Some(last) = merged.last_mut()
            && (u - last.0).abs() <= 0.04
        {
            let cnt = last.2 as f64;
            last.0 = (last.0 * cnt + u) / (cnt + 1.0);
            last.1[0] = (last.1[0] * cnt + r[0]) / (cnt + 1.0);
            last.1[1] = (last.1[1] * cnt + r[1]) / (cnt + 1.0);
            last.2 += 1;
        } else {
            merged.push((u, r, 1));
        }
    }
    if merged.len() < 2 {
        return None;
    }

    // Choose linear-amplitude vs. log2-octave taper by collinearity (REQ-1.6) to extrapolate cleanly
    // to canonical endpoints `[-1, -0.5, 0, +0.5, +1]`.
    let mut use_lin = [true; 2];
    for c in 0..2 {
        if merged.len() >= 3 {
            let pr: Vec<(f64, f64)> = merged.iter().map(|&(u, r, _)| (u, r[c])).collect();
            let po: Vec<(f64, f64)> = merged
                .iter()
                .map(|&(u, r, _)| (u, r[c].max(0.0625).log2()))
                .collect();
            use_lin[c] = normalized_collinearity_rmse(&pr) <= normalized_collinearity_rmse(&po);
        }
    }
    let eval_at = |uk: f64, c: usize| -> f64 {
        let map = |r: f64| if use_lin[c] { r } else { r.max(0.0625).log2() };
        let y = if uk <= merged[0].0 {
            let (u0, y0) = (merged[0].0, map(merged[0].1[c]));
            let (u1, y1) = (merged[1].0, map(merged[1].1[c]));
            y0 + ((y1 - y0) / (u1 - u0).max(1.0e-3)) * (uk - u0)
        } else if let Some(&(ul, rl, _)) = merged.last()
            && uk >= ul
        {
            let (up, yp) = (
                merged[merged.len() - 2].0,
                map(merged[merged.len() - 2].1[c]),
            );
            let yl = map(rl[c]);
            yl + ((yl - yp) / (ul - up).max(1.0e-3)) * (uk - ul)
        } else {
            let mut val = map(1.0);
            for w in merged.windows(2) {
                if uk >= w[0].0 && uk <= w[1].0 {
                    let t = ((uk - w[0].0) / (w[1].0 - w[0].0).max(1.0e-6)).clamp(0.0, 1.0);
                    val = map(w[0].1[c]) + t * (map(w[1].1[c]) - map(w[0].1[c]));
                    break;
                }
            }
            val
        };
        if use_lin[c] {
            y.clamp(0.0625, 16.0).log2()
        } else {
            y.clamp(-4.0, 4.0)
        }
    };

    let anc_g = [eval_at(anchor, 0), eval_at(anchor, 1)];
    let mut knots = vec![-1.0_f64, -0.5, 0.0, 0.5, 1.0];
    if !knots.iter().any(|&k| (k - anchor).abs() <= 1.0e-3) {
        knots.push(anchor);
        knots.sort_by(f64::total_cmp);
    }
    let pts: Vec<(f64, [f64; 2])> = knots
        .into_iter()
        .map(|k| {
            let g0 = if (k - anchor).abs() <= 1.0e-3 {
                0.0
            } else {
                (eval_at(k, 0) - anc_g[0]).clamp(-4.0, 4.0)
            };
            let g1 = if (k - anchor).abs() <= 1.0e-3 {
                0.0
            } else {
                (eval_at(k, 1) - anc_g[1]).clamp(-4.0, 4.0)
            };
            (k, [g0, g1])
        })
        .collect();

    Some(PureGainCurve1D {
        ctrl_idx: axis_c,
        pts,
    })
}

#[cfg(test)]
mod tests {
    use core::f64::consts::TAU;

    use dnam_vm::bin::{AFARS_Z_HEAD_DIM, ControlClampDescriptorWire};
    use zerocopy::FromZeros;
    use zerocopy::byteorder::little_endian::{F32, U16};

    use super::super::super::PerSettingSolveResult;
    use super::super::{
        OneDimAxisCurve, detect_sweep_varying_axis, predict_additive_multi_control_warm_start,
        sweep_companion_matches_pivot,
    };
    use super::*;
    use crate::solver::afars::stem::{AfarsControlMeta, SweepWindowSlice};

    fn broadband_signal(n: usize, sr: f64, seed_shift: f64) -> Vec<f64> {
        let mut out = vec![0.0_f64; n];
        for (i, dst) in out.iter_mut().enumerate() {
            let t = (i as f64) / sr;
            let mut v = 0.0;
            for k in 0..24 {
                let f = 80.0 * 1.24_f64.powi(k);
                v += (TAU * f * t + seed_shift + (k as f64) * 0.7).sin();
            }
            *dst = 0.04 * v;
        }
        out
    }

    #[test]
    fn test_extract_pure_gain_curve_from_erb_transfer_stereo_and_fallbacks() {
        let sr = 48_000.0;
        let win_len = 2_048;
        let u_vals = [-1.0_f32, -0.5, 0.0, 0.5, 1.0, 0.5, 0.0];
        let n = win_len * u_vals.len();
        let dry_l = broadband_signal(n, sr, 0.0);
        let dry_r = broadband_signal(n, sr, 1.3);
        let mut wet_l = vec![0.0_f64; n];
        let mut wet_r = vec![0.0_f64; n];
        let mut wins = Vec::new();
        for (idx, &u) in u_vals.iter().enumerate() {
            let st = idx * win_len;
            let en = st + win_len;
            // First window muted (`< -70 dBFS`); remaining windows carry distinct L (linear taper)
            // and R (exponential octave taper) pure gains.
            let (gl, gr) = if idx == 0 {
                (0.0, 0.0)
            } else {
                (1.0 + 0.5 * f64::from(u), (0.6 * f64::from(u)).exp2())
            };
            for i in st..en {
                wet_l[i] = gl * dry_l[i];
                wet_r[i] = gr * dry_r[i];
            }
            let mut u_norm = [0.0_f32; 16];
            u_norm[0] = u;
            wins.push(SweepWindowSlice {
                start_frame: st,
                end_frame: en,
                switch_opts: [0; 16],
                u_norm,
                weight: 1.0,
            });
        }
        let stem = AfarsControlStem {
            stem_index: 0,
            is_reference_pivot: false,
            is_sweep: true,
            enabled: true,
            stem_weight: 1.0,
            switch_opts: [0; 16],
            u_norm: [0.0; 16],
            dry_l: &dry_l,
            dry_r: &dry_r,
            target_l: &wet_l,
            target_r: &wet_r,
            sweep_windows: &wins,
            freeze_hold_window: None,
        };
        let curve = extract_pure_gain_curve_from_erb_transfer(&stem, 0, 0.15, sr, true).unwrap();
        assert_eq!(curve.ctrl_idx, 0);
        // Anchor is pinned to exact 0.0 octaves; u = +1.0 exceeds u = 0.0 on both L and R.
        let g_anc = curve.eval(0.15);
        assert!(g_anc[0].abs() < 1.0e-6 && g_anc[1].abs() < 1.0e-6);
        let g_hi = curve.eval(1.0);
        assert!(g_hi[0] > 0.3 && g_hi[1] > 0.3);

        // Short/empty fallbacks return None.
        let mut short_stem = stem;
        short_stem.sweep_windows = &wins[..1];
        assert!(
            extract_pure_gain_curve_from_erb_transfer(&short_stem, 0, 0.0, sr, false).is_none()
        );
        assert_eq!(normalized_collinearity_rmse(&[(0.0, 1.0), (1.0, 2.0)]), 0.0);
        assert_eq!(
            normalized_collinearity_rmse(&[(0.5, 1.0), (0.5, 1.0), (0.5, 1.0)]),
            0.0
        );
    }

    #[test]
    fn test_pure_gain_curve_eval_axis_curve_and_additive_warm_start() {
        // PureGainCurve1D edge cases: empty, 1-point, left/right extrapolation, interior.
        let empty = PureGainCurve1D {
            ctrl_idx: 0,
            pts: vec![],
        };
        assert_eq!(empty.eval(0.0), [0.0, 0.0]);
        let single = PureGainCurve1D {
            ctrl_idx: 0,
            pts: vec![(0.0, [0.5, -0.5])],
        };
        assert_eq!(single.eval(-1.0), [0.5, -0.5]);
        let two = PureGainCurve1D {
            ctrl_idx: 0,
            pts: vec![(-0.5, [-0.5, -0.25]), (0.5, [0.5, 0.25])],
        };
        assert!((two.eval(-1.0)[0] - (-1.0)).abs() < 1.0e-9);
        assert!((two.eval(1.0)[0] - 1.0).abs() < 1.0e-9);
        assert!(two.eval(0.0)[0].abs() < 1.0e-9);

        // OneDimAxisCurve edge cases + additive multi-control warm start with 1-switch anchor.
        let empty_axis = OneDimAxisCurve {
            ctrl_idx: 0,
            pts: vec![],
        };
        let mut th = vec![0.0_f64; 2];
        let mut zh = [0.0_f64; AFARS_Z_HEAD_DIM];
        empty_axis.add_eval(0.0, &mut th, &mut zh);
        assert_eq!(th, vec![0.0, 0.0]);

        let curve = OneDimAxisCurve::from_pure_deltas(
            0,
            0.0,
            &[
                (
                    -0.5,
                    vec![-0.4, 0.2],
                    [0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                ),
                (
                    0.5,
                    vec![0.4, -0.2],
                    [-0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                ),
            ],
            2,
        );
        curve.add_eval(-1.0, &mut th, &mut zh);
        assert!((th[0] - (-0.4)).abs() < 1.0e-9);
        curve.add_eval(1.0, &mut th, &mut zh);
        assert!(th[0].abs() < 1.0e-9);

        let mut c0 = ControlClampDescriptorWire::new_zeroed();
        c0.default_val = F32::new(0.5);
        let mut sw1 = ControlClampDescriptorWire::new_zeroed();
        sw1.ctrl_kind = 1;
        sw1.active_options_mask = U16::new(0b11);
        let meta = AfarsControlMeta::from_descriptors(&[c0, sw1]);

        let mut sw_on = [0_u8; 16];
        sw_on[1] = 1;
        let dry = [0.0_f64; 16];
        let sw_stem = AfarsControlStem {
            stem_index: 0,
            is_reference_pivot: false,
            is_sweep: false,
            enabled: true,
            stem_weight: 1.0,
            switch_opts: sw_on,
            u_norm: [0.0; 16],
            dry_l: &dry,
            dry_r: &dry,
            target_l: &dry,
            target_r: &dry,
            sweep_windows: &[],
            freeze_hold_window: None,
        };
        let mut sw_res = PerSettingSolveResult {
            stem_index: 0,
            is_reference_pivot: false,
            is_sweep: false,
            is_switch_flip: true,
            enabled: true,
            stem_weight: 1.0,
            switch_opts: sw_on,
            u_norm: [0.0; 16],
            uatt_loss: 0.0,
            target_ids: Vec::new(),
            theta_hat_delta: vec![0.3, -0.1],
            z_head_hat_per_strip: [[0.0; AFARS_Z_HEAD_DIM]; dnam_kernels::SONA_V5_MAX_STRIPS],
            z_head_prec: [[1.0; AFARS_Z_HEAD_DIM]; dnam_kernels::SONA_V5_MAX_STRIPS],
            hess_diag: vec![1.0, 1.0],
            pullback_b_rows: Vec::new(),
        };
        sw_res.z_head_hat_per_strip[0][1] = 0.5;
        let mut target_u = [0.0_f32; 16];
        target_u[0] = 0.25;
        let (pred_th, pred_z) = predict_additive_multi_control_warm_start(
            &sw_on,
            &target_u,
            &[0; 16],
            &[0.0; 16],
            &[0.0, 0.0],
            &[0.0; AFARS_Z_HEAD_DIM],
            &[curve],
            &[sw_stem],
            &[Some(sw_res)],
            &meta,
            2,
        );
        assert!((pred_th[0] - 0.5).abs() < 1.0e-9);
        assert!((pred_z[1] - 0.5).abs() < 1.0e-6);

        // detect_sweep_varying_axis & sweep_companion_matches_pivot edge cases.
        assert_eq!(detect_sweep_varying_axis(&sw_stem, &meta), None);
        assert!(!sweep_companion_matches_pivot(
            &sw_stem,
            0,
            &[0; 16],
            &[0.0; 16],
            &meta,
            &[two],
        ));
        let wins_sw = [
            SweepWindowSlice {
                start_frame: 0,
                end_frame: 8,
                switch_opts: [0; 16],
                u_norm: [0.0; 16],
                weight: 1.0,
            },
            SweepWindowSlice {
                start_frame: 8,
                end_frame: 16,
                switch_opts: sw_on,
                u_norm: [0.0; 16],
                weight: 1.0,
            },
        ];
        let mut sw_var_stem = sw_stem;
        sw_var_stem.sweep_windows = &wins_sw;
        assert_eq!(detect_sweep_varying_axis(&sw_var_stem, &meta), None);
    }
}
