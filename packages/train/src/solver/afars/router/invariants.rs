//! Per-window `10-D` acoustic invariant extraction for Stage 2A harmonic-scaling control routing
//! (`ADR-0030`, `REQ-1.6`, `REQ-1.9`, `ref[train.pipeline.control-projection-fit]`).
//!
//! Extracts stationary and per-sweep-window gain, THD, spectral tilt/mid, crest, envelope slope,
//! tail/delay, LFO sideband, ZOH alias, and dry-coherence observables while masking muted
//! (`< -70 dBFS`) windows out of spectral/distortion ratios so silent poses never inject `0/0`
//! noise.

use crate::losses::fft::{Radix2FftPlan, build_hann_window};

use super::super::board::{CircuitUnionBoardResult, StemPhysicsProfile};
use super::super::stem::{AfarsControlMeta, AfarsControlStem};

/// Number of per-window physical acoustic invariants used for multivariate control routing.
pub(super) const NUM_ACOUSTIC_INVARIANTS: usize = 10;

/// Linear RMS floor corresponding to `-70 dBFS` (`10^(-70/20)`), below which spectral, harmonic,
/// crest, and coherence ratios are masked as muted to avoid `0/0` noise pollution.
pub(super) const MUTE_RMS_THRESHOLD: f64 = 3.162_277_660_168_379_5e-4;

/// Minimum span on a continuous control coordinate before adding linear/hinge regression columns.
pub(super) const MIN_CTRL_SPAN: f64 = 1.0e-3;
/// Conversion factor from dB (`20 * log10`) to octaves (`log2`).
pub(super) const DB_PER_OCTAVE: f64 = 6.020_599_913_279_624;

/// Maximum frames analyzed per sweep window to keep router latency under `< 2 ms`.
const WINDOW_PROBE_MAX_FRAMES: usize = 4_096;
/// Onset frames skipped on sweep windows starting at frame `0` (cold-vs-warm filter transient).
const SWEEP_WINDOW_ONSET_SKIP: usize = 256;

/// `10-D` acoustic observable vector extracted for one stationary stem or sweep window.
#[derive(Clone, Debug)]
pub(super) struct WindowInvariants {
    /// Owning stem index into `stems`.
    pub stem_pos: usize,
    /// Active discrete switch options at this observation.
    pub switch_opts: [u8; 16],
    /// Normalized continuous coordinates `[-1, +1]` at this observation.
    pub u_norm: [f32; 16],
    /// Quadrature regression weight (`stem_weight / n_windows_in_stem`).
    pub weight: f64,
    /// `true` when wet RMS is below `-70 dBFS` (excluded from spectral ratios `1..10`).
    pub is_muted: bool,
    /// `true` when window duration is sufficient to resolve LFO sideband modulation.
    pub lfo_valid: bool,
    /// `true` when delay/tail invariant is resolved (`!is_muted` stationary stem).
    pub tail_valid: bool,
    /// `10-D` invariants:
    /// `[0] log2_rms_gain`, `[1] log2_thd`, `[2] log2_tilt`, `[3] log2_mid`,
    /// `[4] log2_crest`, `[5] log2_env_slope`, `[6] log2_tail`, `[7] log2_lfo`,
    /// `[8] log2_alias_zoh`, `[9] atanh_dry_coh`.
    pub feat: [f64; NUM_ACOUSTIC_INVARIANTS],
    /// Raw linear-scale auxiliary metrics for exact threshold comparisons.
    pub nonlinear_ratio: f64,
    pub rms_gain_db: f64,
    pub crest_ratio: f64,
    pub delay_strength: f64,
    pub peak_delay_48k: f64,
    pub lfo_rate_hz: f64,
    pub lfo_depth_score: f64,
    pub zoh_staircase_score: f64,
    pub dry_corr_r2: f64,
    /// `16`-band normalized BLA log-magnitude spectrum (dB) for within-stem shape comparisons.
    pub band16_bla_db: [f64; 16],
    /// Bitmask of valid excited bands in `band16_bla_db`.
    pub band16_valid_mask: u16,
}

/// Detects whether an enabled `MODE_A_SWEEP` stem varies strictly one control axis across its
/// `sweep_windows` regardless of companion knob positions or switch strata.
#[must_use]
pub(super) fn detect_single_varying_sweep_axis(
    stem: &AfarsControlStem<'_>,
    meta: &AfarsControlMeta,
) -> Option<usize> {
    if !stem.enabled || !stem.is_sweep || stem.sweep_windows.len() < 2 {
        return None;
    }
    let p = meta.num_controls.min(16);
    let first = &stem.sweep_windows[0];
    let mut varying: Option<usize> = None;
    for c in 0..p {
        let mut varies = false;
        if meta.is_switch(c) {
            let s0 = first.switch_opts[c];
            if stem.sweep_windows.iter().any(|w| w.switch_opts[c] != s0) {
                varies = true;
            }
        } else {
            let mut lo = f64::from(first.u_norm[c]);
            let mut hi = lo;
            for w in stem.sweep_windows {
                let u = f64::from(w.u_norm[c]);
                lo = lo.min(u);
                hi = hi.max(u);
            }
            if hi - lo > MIN_CTRL_SPAN {
                varies = true;
            }
        }
        if varies {
            if varying.is_some() {
                return None;
            }
            varying = Some(c);
        }
    }
    varying
}

fn slice_rms_and_crest(sig_l: &[f64], sig_r: &[f64], is_stereo: bool) -> (f64, f64) {
    let n = sig_l.len().min(sig_r.len());
    if n == 0 {
        return (0.0, 1.0);
    }
    let mut sum_sq = 0.0_f64;
    let mut peak = 0.0_f64;
    if is_stereo {
        for i in 0..n {
            let l = sig_l[i];
            let r = sig_r[i];
            if l.is_finite() {
                sum_sq += 0.5 * l * l;
                peak = peak.max(l.abs());
            }
            if r.is_finite() {
                sum_sq += 0.5 * r * r;
                peak = peak.max(r.abs());
            }
        }
    } else {
        for &l in &sig_l[..n] {
            if l.is_finite() {
                sum_sq += l * l;
                peak = peak.max(l.abs());
            }
        }
    }
    let rms = (sum_sq / (n as f64)).sqrt();
    let crest = if rms > 1.0e-9 { peak / rms } else { 1.0 };
    (rms, crest)
}

/// Computes `log2(gain_hi / gain_lo)` across `128`-sample blocks to quantify compression or
/// downward gating slope within a window.
fn compute_env_slope_oct(dry: &[f64], wet: &[f64]) -> f64 {
    let n = dry.len().min(wet.len());
    let blk = 128_usize;
    if n < blk * 4 {
        return 0.0;
    }
    let n_blks = n / blk;
    let mut pairs = Vec::with_capacity(n_blks);
    let mut max_d = 0.0_f64;
    for b in 0..n_blks {
        let st = b * blk;
        let mut ed = 0.0_f64;
        let mut ew = 0.0_f64;
        for i in st..(st + blk) {
            ed += dry[i] * dry[i];
            ew += wet[i] * wet[i];
        }
        let rd = (ed / (blk as f64)).sqrt();
        let rw = (ew / (blk as f64)).sqrt();
        max_d = max_d.max(rd);
        pairs.push((rd, rw));
    }
    if max_d < 1.0e-5 {
        return 0.0;
    }
    let mut lo_num = 0.0_f64;
    let mut lo_den = 0.0_f64;
    let mut hi_num = 0.0_f64;
    let mut hi_den = 0.0_f64;
    for (rd, rw) in pairs {
        if rd >= 0.04 * max_d && rd <= 0.25 * max_d {
            lo_num += rw;
            lo_den += rd;
        } else if rd >= 0.45 * max_d {
            hi_num += rw;
            hi_den += rd;
        }
    }
    if lo_den > 1.0e-8 && hi_den > 1.0e-8 && lo_num > 1.0e-9 && hi_num > 1.0e-9 {
        let g_lo = lo_num / lo_den;
        let g_hi = hi_num / hi_den;
        (g_hi / g_lo).clamp(1.0 / 16.0, 16.0).log2()
    } else {
        0.0
    }
}

fn compute_window_zoh_score(wet: &[f64], dry: &[f64]) -> f64 {
    let n = wet.len().min(dry.len());
    if n < 256 {
        return 0.0;
    }
    let (rms_w, _) = slice_rms_and_crest(wet, wet, false);
    if rms_w < MUTE_RMS_THRESHOLD {
        return 0.0;
    }
    let eps_flat = 1.0e-4 * rms_w;
    let eps_active = 2.0e-2 * rms_w;
    let mut flat = 0_usize;
    let mut active = 0_usize;
    for i in 1..n {
        if wet[i].abs() > eps_active && (dry[i] - dry[i - 1]).abs() > 5.0 * eps_flat {
            active += 1;
            if (wet[i] - wet[i - 1]).abs() <= eps_flat {
                flat += 1;
            }
        }
    }
    if active < 32 {
        0.0
    } else {
        (flat as f64) / (active as f64)
    }
}

/// Computes `16`-band coherent BLA log-magnitude spectrum, spectral tilt/mid octaves, and
/// incoherent harmonic distortion ratio on a short window via overlapped Welch FFT.
fn compute_window_spectral_stats(
    dry: &[f64],
    wet: &[f64],
    sample_rate_hz: f64,
) -> (f64, f64, f64, [f64; 16], u16) {
    let n = dry.len().min(wet.len());
    let n_fft = if n >= 2_048 {
        1_024
    } else if n >= 1_024 {
        512
    } else if n >= 256 {
        256
    } else {
        return (0.0, 0.0, 0.0, [0.0; 16], 0);
    };
    let Ok(plan) = Radix2FftPlan::new(n_fft) else {
        return (0.0, 0.0, 0.0, [0.0; 16], 0);
    };
    let (hann, _) = build_hann_window(n_fft);
    let win: Vec<f64> = hann.iter().map(|&w| w * w).collect();
    let hop = n_fft / 2;
    let bins = n_fft / 2 + 1;
    let mut s_xx = vec![0.0_f64; bins];
    let mut s_yy = vec![0.0_f64; bins];
    let mut s_xy_re = vec![0.0_f64; bins];
    let mut s_xy_im = vec![0.0_f64; bins];
    let mut x_re = vec![0.0_f64; n_fft];
    let mut x_im = vec![0.0_f64; n_fft];
    let mut y_re = vec![0.0_f64; n_fft];
    let mut y_im = vec![0.0_f64; n_fft];

    let mut segs = 0_usize;
    let mut pos = 0_usize;
    while pos + n_fft <= n {
        for i in 0..n_fft {
            x_re[i] = dry[pos + i] * win[i];
            x_im[i] = 0.0;
            y_re[i] = wet[pos + i] * win[i];
            y_im[i] = 0.0;
        }
        plan.fft_in_place(&mut x_re, &mut x_im);
        plan.fft_in_place(&mut y_re, &mut y_im);
        for k in 0..bins {
            let px = x_re[k] * x_re[k] + x_im[k] * x_im[k];
            let py = y_re[k] * y_re[k] + y_im[k] * y_im[k];
            s_xx[k] += px;
            s_yy[k] += py;
            s_xy_re[k] += x_re[k] * y_re[k] + x_im[k] * y_im[k];
            s_xy_im[k] += x_re[k] * y_im[k] - x_im[k] * y_re[k];
        }
        segs += 1;
        pos += hop;
    }

    let sr = sample_rate_hz.max(8_000.0);
    let f_min = 80.0_f64;
    let f_max = (14_000.0_f64).min(0.45 * sr);
    let log_span = (f_max / f_min).ln().max(1.0);
    let max_px = s_xx[1..(bins - 1)].iter().copied().fold(0.0_f64, f64::max);
    let excited_floor = (max_px * 1.0e-4).max(1.0e-18);

    let mut e_tot = 0.0_f64;
    let mut e_coh = 0.0_f64;
    let mut band_px = [0.0_f64; 16];
    let mut band_coh_py = [0.0_f64; 16];
    let mut e_lo = 0.0_f64;
    let mut e_mid = 0.0_f64;
    let mut e_hi = 0.0_f64;
    let mut x_lo = 0.0_f64;
    let mut x_mid = 0.0_f64;
    let mut x_hi = 0.0_f64;

    for k in 1..(bins - 1) {
        let px = s_xx[k];
        let py = s_yy[k];
        let mut coh_py = 0.0_f64;
        if py > 1.0e-18 {
            e_tot += py;
            if px > excited_floor {
                let sxy2 = s_xy_re[k] * s_xy_re[k] + s_xy_im[k] * s_xy_im[k];
                coh_py = (sxy2 / px).min(py);
                if segs >= 2 {
                    e_coh += (sxy2 / (px * py)).clamp(0.0, 1.0) * py;
                }
            }
        }
        let f = (k as f64) * sr / (n_fft as f64);
        if f >= f_min && f <= f_max {
            let b = ((((f / f_min).ln() / log_span) * 16.0).floor() as usize).min(15);
            band_px[b] += px;
            band_coh_py[b] += coh_py;
            if f < 500.0 {
                e_lo += py;
                x_lo += px;
            } else if f < 2_000.0 {
                e_mid += py;
                x_mid += px;
            } else {
                e_hi += py;
                x_hi += px;
            }
        }
    }

    let nl_ratio = if e_tot > 1.0e-18 && segs >= 2 {
        (1.0 - (e_coh / e_tot).clamp(0.0, 1.0)).clamp(0.0, 1.0)
    } else {
        0.0
    };

    let g_lo = if x_lo > 1.0e-16 { e_lo / x_lo } else { 0.0 };
    let g_mid = if x_mid > 1.0e-16 { e_mid / x_mid } else { 0.0 };
    let g_hi = if x_hi > 1.0e-16 { e_hi / x_hi } else { 0.0 };
    let tilt_oct = if g_lo > 1.0e-12 && g_hi > 1.0e-12 {
        (0.5 * (g_hi / g_lo).log2()).clamp(-12.0, 12.0)
    } else {
        0.0
    };
    let mid_oct = if g_lo > 1.0e-12 && g_hi > 1.0e-12 && g_mid > 1.0e-12 {
        (0.5 * (g_mid / (g_lo * g_hi).sqrt()).log2()).clamp(-12.0, 12.0)
    } else {
        0.0
    };

    let peak_bpx = band_px.iter().copied().fold(0.0_f64, f64::max);
    let b_thr = (peak_bpx * 1.0e-3).max(1.0e-16);
    let mut band_db = [0.0_f64; 16];
    let mut valid_mask = 0_u16;
    for b in 0..16 {
        if band_px[b] >= b_thr && band_coh_py[b] > 1.0e-18 {
            band_db[b] = 10.0 * (band_coh_py[b] / band_px[b]).log10();
            valid_mask |= 1_u16 << b;
        }
    }
    (nl_ratio, tilt_oct, mid_oct, band_db, valid_mask)
}

fn summarize_erb36_tilt_mid_and_16(erb_db: &[f64; 36]) -> (f64, f64, [f64; 16], u16) {
    let mean = |s: usize, e: usize| -> f64 {
        let len = e.saturating_sub(s).max(1) as f64;
        erb_db[s..e].iter().sum::<f64>() / len
    };
    let lo_db = mean(2, 12);
    let mid_db = mean(12, 24);
    let hi_db = mean(24, 36);
    let tilt_oct = ((hi_db - lo_db) / DB_PER_OCTAVE).clamp(-12.0, 12.0);
    let mid_oct = ((mid_db - 0.5 * (lo_db + hi_db)) / DB_PER_OCTAVE).clamp(-12.0, 12.0);
    let mut b16 = [0.0_f64; 16];
    for (b, slot) in b16.iter_mut().enumerate() {
        let s = (b * 36) / 16;
        let e = (((b + 1) * 36) / 16).max(s + 1).min(36);
        *slot = mean(s, e);
    }
    (tilt_oct, mid_oct, b16, 0xFFFF)
}

fn build_stationary_invariants(
    stem_pos: usize,
    stem: &AfarsControlStem<'_>,
    prof: &StemPhysicsProfile,
    is_stereo: bool,
) -> WindowInvariants {
    let n = stem.aligned_len().min(WINDOW_PROBE_MAX_FRAMES * 2);
    let (rms_w, _) = slice_rms_and_crest(&stem.target_l[..n], &stem.target_r[..n], is_stereo);
    let is_muted = rms_w < MUTE_RMS_THRESHOLD;
    let gain_oct = if is_muted {
        -12.0
    } else {
        (prof.rms_gain_db / DB_PER_OCTAVE).clamp(-12.0, 12.0)
    };
    let (tilt_oct, mid_oct, band16_bla_db, band16_valid_mask) =
        summarize_erb36_tilt_mid_and_16(&prof.erb36_mag_db);
    let env_slope = if is_muted {
        0.0
    } else {
        compute_env_slope_oct(&stem.dry_l[..n], &stem.target_l[..n])
    };
    let tail_oct = if is_muted {
        -10.0
    } else {
        (prof.delay_strength / 6.5).max(1.0e-3).log2()
    };
    let lfo_score = prof.lfo_depth_score + 0.1 * (prof.lfo_rate_hz / 8.0).min(1.0);
    let lfo_oct = if is_muted {
        -13.2877
    } else {
        lfo_score.max(1.0e-4).log2()
    };
    let dry_coh = if is_muted {
        0.0
    } else {
        prof.dry_corr_r2.clamp(0.0, 0.99).sqrt().atanh()
    };
    WindowInvariants {
        stem_pos,
        switch_opts: stem.switch_opts,
        u_norm: stem.u_norm,
        weight: stem.stem_weight.max(1.0e-3),
        is_muted,
        lfo_valid: !is_muted,
        tail_valid: !is_muted,
        feat: [
            gain_oct,
            prof.nonlinear_ratio.clamp(1.0e-4, 1.0).log2(),
            tilt_oct,
            mid_oct,
            prof.crest_ratio.clamp(0.1, 10.0).log2(),
            env_slope,
            tail_oct,
            lfo_oct,
            prof.zoh_staircase_score.max(1.0e-4).log2(),
            dry_coh,
        ],
        nonlinear_ratio: prof.nonlinear_ratio,
        rms_gain_db: if is_muted { -72.0 } else { prof.rms_gain_db },
        crest_ratio: prof.crest_ratio,
        delay_strength: prof.delay_strength,
        peak_delay_48k: prof.peak_delay_48k,
        lfo_rate_hz: prof.lfo_rate_hz,
        lfo_depth_score: prof.lfo_depth_score,
        zoh_staircase_score: prof.zoh_staircase_score,
        dry_corr_r2: prof.dry_corr_r2,
        band16_bla_db,
        band16_valid_mask,
    }
}

fn build_sweep_window_invariants(
    stem_pos: usize,
    stem: &AfarsControlStem<'_>,
    sample_rate_hz: f64,
    is_stereo: bool,
    out: &mut Vec<WindowInvariants>,
) {
    let n_aligned = stem.aligned_len();
    let n_wins = stem.sweep_windows.len().max(1);
    let base_w = stem.stem_weight.max(1.0e-3) / (n_wins as f64);
    for w in stem.sweep_windows {
        let raw_st = w.start_frame.min(n_aligned);
        let en = w.end_frame.min(n_aligned);
        let st = if raw_st < SWEEP_WINDOW_ONSET_SKIP && en > raw_st + SWEEP_WINDOW_ONSET_SKIP + 256
        {
            SWEEP_WINDOW_ONSET_SKIP
        } else {
            raw_st
        };
        let span = en.saturating_sub(st);
        if span < 256 {
            continue;
        }
        let len = span.min(WINDOW_PROBE_MAX_FRAMES);
        let mid_st = st + (span - len) / 2;
        let dl = &stem.dry_l[mid_st..mid_st + len];
        let dr = &stem.dry_r[mid_st..mid_st + len];
        let tl = &stem.target_l[mid_st..mid_st + len];
        let tr = &stem.target_r[mid_st..mid_st + len];

        let (rms_d, crest_d) = slice_rms_and_crest(dl, dr, is_stereo);
        let (rms_w, crest_w) = slice_rms_and_crest(tl, tr, is_stereo);
        let is_muted = rms_w < MUTE_RMS_THRESHOLD;
        let gain_db = if is_muted {
            -72.0
        } else {
            20.0 * ((rms_w + 1.0e-9) / (rms_d + 1.0e-9)).log10()
        };
        let gain_oct = if is_muted {
            -12.0
        } else {
            (gain_db / DB_PER_OCTAVE).clamp(-12.0, 12.0)
        };

        let (nl_ratio, tilt_oct, mid_oct, band16_bla_db, band16_valid_mask) = if is_muted {
            (0.0, 0.0, 0.0, [0.0; 16], 0)
        } else {
            compute_window_spectral_stats(dl, tl, sample_rate_hz)
        };
        let crest_ratio = if !is_muted && crest_d > 1.0e-6 {
            (crest_w / crest_d).clamp(0.1, 10.0)
        } else {
            1.0
        };
        let env_slope = if is_muted {
            0.0
        } else {
            compute_env_slope_oct(dl, tl)
        };
        let zoh = if is_muted {
            0.0
        } else {
            compute_window_zoh_score(tl, dl)
        };
        let dry_corr_r2 = if is_muted {
            0.0
        } else {
            let mut dot = 0.0_f64;
            let mut ed = 0.0_f64;
            let mut ew = 0.0_f64;
            for i in 0..len {
                dot += dl[i] * tl[i];
                ed += dl[i] * dl[i];
                ew += tl[i] * tl[i];
            }
            if ed > 1.0e-12 && ew > 1.0e-12 {
                ((dot * dot) / (ed * ew)).clamp(0.0, 1.0)
            } else {
                0.0
            }
        };
        let dry_coh = dry_corr_r2.clamp(0.0, 0.99).sqrt().atanh();
        let rw = base_w * w.weight.clamp(0.1, 4.0);
        out.push(WindowInvariants {
            stem_pos,
            switch_opts: w.switch_opts,
            u_norm: w.u_norm,
            weight: rw,
            is_muted,
            lfo_valid: false,
            tail_valid: false,
            feat: [
                gain_oct,
                nl_ratio.clamp(1.0e-4, 1.0).log2(),
                tilt_oct,
                mid_oct,
                crest_ratio.log2(),
                env_slope,
                -10.0,
                -13.2877,
                zoh.max(1.0e-4).log2(),
                dry_coh,
            ],
            nonlinear_ratio: nl_ratio,
            rms_gain_db: gain_db,
            crest_ratio,
            delay_strength: 0.0,
            peak_delay_48k: 0.0,
            lfo_rate_hz: 0.0,
            lfo_depth_score: 0.0,
            zoh_staircase_score: zoh,
            dry_corr_r2,
            band16_bla_db,
            band16_valid_mask,
        });
    }
}

/// Collects per-window `10-D` acoustic invariants across all enabled stationary and sweep stems.
#[must_use]
pub(super) fn extract_all_window_invariants(
    board: &CircuitUnionBoardResult,
    stems: &[AfarsControlStem<'_>],
    is_stereo: bool,
) -> Vec<WindowInvariants> {
    let sr = board.board_model.sample_rate_hz;
    let mut out = Vec::new();
    for (idx, stem) in stems.iter().enumerate() {
        if !stem.enabled {
            continue;
        }
        if stem.is_sweep && !stem.sweep_windows.is_empty() {
            build_sweep_window_invariants(idx, stem, sr, is_stereo, &mut out);
        } else if let Some(prof) = board.stem_profiles.get(idx) {
            out.push(build_stationary_invariants(idx, stem, prof, is_stereo));
        }
    }
    out
}

/// Mean-removed `16`-band spectral shape RMS distance (dB) between two active windows.
#[must_use]
pub(super) fn band16_shape_diff_db(a: &WindowInvariants, b: &WindowInvariants) -> Option<f64> {
    let shared = a.band16_valid_mask & b.band16_valid_mask;
    if shared.count_ones() < 6 {
        return None;
    }
    let mut diffs = [0.0_f64; 16];
    let mut count = 0_usize;
    let mut sum = 0.0_f64;
    for k in 0..16 {
        if (shared & (1_u16 << k)) != 0 {
            let d = a.band16_bla_db[k] - b.band16_bla_db[k];
            diffs[count] = d;
            sum += d;
            count += 1;
        }
    }
    let mean = sum / (count as f64);
    let rms = (diffs[..count]
        .iter()
        .map(|&d| (d - mean) * (d - mean))
        .sum::<f64>()
        / (count as f64))
        .sqrt();
    Some(rms)
}
