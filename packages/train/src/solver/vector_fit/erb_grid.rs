//! Glasberg–Moore `2,048`-bin ERB frequency grid, zero-dependency Welch BLA spectrum estimator,
//! Catmull-Rom + 1-pole damped `1x` `T` reflection frequency evaluator, and deconvolved reflection
//! lag/damping extractor (`ADR-0030`, `ref[train.pipeline.physics-probe]`,
//! `ref[dsp.op-m.kautz.pole-extraction]`, `ref[dsp.op-t.ring.declaration]`).

use core::f64::consts::{PI, TAU};

use dnam_kernels::MAX_PARALRU_R_F32;

use crate::error::TrainError;
use crate::losses::fft::{Radix2FftPlan, build_hann_window, compute_welch_seg_starts};
use crate::perceptual::erblet::erb_to_hz;
use crate::solver::eval::Y_STRIPS_RING_CAP;
use crate::solver::model::SparseErTapF64;
use crate::solver::seeders::seed_sparse_er_from_gcc_phat;

/// Canonical number of ERB-spaced complex frequency bins for `< 5 ms` acoustic Vector Fitting.
pub const NUM_ERB_VF_BINS: usize = 2_048;

/// Lower frequency bound (`20 Hz`) for the ERB Vector Fitting grid.
pub const ERB_VF_MIN_HZ: f64 = 20.0;

/// Upper frequency ceiling (`20 kHz`, clamped to `0.48 * fs`) for the ERB Vector Fitting grid.
pub const ERB_VF_MAX_HZ: f64 = 20_000.0;

/// Maximum `48 kHz`-normalized reflection delay supported by `1x` `T` (`4,096` samples).
pub const T_REFL_VF_MAX_DELAY_48K: f64 = 4_096.0;

const T_REFL_VF_MAX_TAU_HOST: f64 = (Y_STRIPS_RING_CAP - 4) as f64;
const MIN_DAMP_LOG2_FC: f64 = core::f32::consts::LOG2_10 as f64;
const MAX_DAMP_LOG2_FC: f64 = 18.5;

/// Converts Hz to Glasberg–Moore ERB-rate scale (`21.4 * log10(0.00437 * f + 1)`).
#[inline]
#[must_use]
pub fn hz_to_erb(hz: f64) -> f64 {
    21.4 * (0.004_37 * hz.max(0.0) + 1.0).log10()
}

/// Builds `num_bins` strictly ascending Glasberg–Moore ERB-spaced frequencies in
/// `[ERB_VF_MIN_HZ, min(ERB_VF_MAX_HZ, 0.48 * sample_rate_hz)]`.
#[must_use]
pub fn build_erb_frequency_grid(sample_rate_hz: f64, num_bins: usize) -> Vec<f64> {
    let n = num_bins.max(2);
    let f_hi = ERB_VF_MAX_HZ.min(0.48 * sample_rate_hz.max(8_000.0));
    let f_lo = ERB_VF_MIN_HZ.min(f_hi * 0.5);
    let e_lo = hz_to_erb(f_lo);
    let e_hi = hz_to_erb(f_hi);
    let inv_m = 1.0 / ((n - 1) as f64);
    (0..n)
        .map(|k| erb_to_hz(e_lo + (e_hi - e_lo) * (k as f64) * inv_m))
        .collect()
}

/// Explicit stimulus framing metadata passed from `dnam-capture` into Pass-1 ERB BLA estimation
/// (`ADR-0030`, `ref[train.capture.excitation.codesigned]`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BlaStimulusFraming {
    /// Power-of-two period FFT length (`Some(16_384)` for periodic multisines; `None` for Welch).
    pub period_fft_len: Option<usize>,
    /// Optional explicit steady-state sample range `(start, end)` within the aligned buffers.
    pub sample_range: Option<(usize, usize)>,
    /// Optional explicit excited DFT bin indices (`k in 1..n_fft/2`) for sparse-tone multisines.
    pub excited_bins: Option<Vec<usize>>,
}

/// Empirical `2,048`-bin ERB-spaced complex transfer spectrum $\hat{H}_{\text{BLA}}(e^{j\omega_k})$
/// with optional time-domain impulse response estimates for reflection lag extraction.
#[derive(Clone, Debug)]
pub struct ErbSpectrum2048 {
    /// Sample rate in Hz.
    pub sample_rate_hz: f64,
    /// ERB-spaced bin center frequencies in Hz (`len == num_bins`, default `2,048`).
    pub freqs_hz: Vec<f64>,
    /// Left complex transfer function `[re, im]` per ERB bin.
    pub h_l: Vec<[f64; 2]>,
    /// Right complex transfer function `[re, im]` per ERB bin.
    pub h_r: Vec<[f64; 2]>,
    /// Per-bin nonnegative coherence / leverage weights.
    pub weights: Vec<f64>,
    /// Optional time-domain impulse response estimate (Left, truncated to `<= 8192` samples).
    pub ir_l: Vec<f64>,
    /// Optional time-domain impulse response estimate (Right, truncated to `<= 8192` samples).
    pub ir_r: Vec<f64>,
}

/// Estimates an empirical stereo [`ErbSpectrum2048`] from aligned dry/wet audio pairs using
/// zero-dependency Welch cross-spectral averaging via [`Radix2FftPlan`].
pub fn estimate_erb_bla_spectrum(
    dry_l: &[f64],
    dry_r: &[f64],
    target_l: &[f64],
    target_r: &[f64],
    sample_rate_hz: f64,
    num_bins: usize,
) -> Result<ErbSpectrum2048, TrainError> {
    estimate_erb_bla_spectrum_with_framing(
        dry_l,
        dry_r,
        target_l,
        target_r,
        sample_rate_hz,
        num_bins,
        None,
    )
}

/// Estimates an empirical stereo [`ErbSpectrum2048`] using optional explicit stimulus framing
/// (`period_fft_len`, `sample_range`, and `excited_bins`) for zero-leakage periodic multisine
/// captures or Hann-windowed Welch averaging when `framing` is `None`.
pub fn estimate_erb_bla_spectrum_with_framing(
    dry_l: &[f64],
    dry_r: &[f64],
    target_l: &[f64],
    target_r: &[f64],
    sample_rate_hz: f64,
    num_bins: usize,
    framing: Option<&BlaStimulusFraming>,
) -> Result<ErbSpectrum2048, TrainError> {
    let n_total = dry_l
        .len()
        .min(dry_r.len())
        .min(target_l.len())
        .min(target_r.len());
    if n_total < 64 {
        return Err(TrainError::InvalidDimensions {
            context: "estimate_erb_bla_spectrum",
            expected: 64,
            actual: n_total,
        });
    }
    let period_opt = framing
        .and_then(|f| f.period_fft_len)
        .filter(|&p| p.is_power_of_two() && (256..=32_768).contains(&p) && n_total >= p);

    let (slice_start, slice_end) =
        if let Some((req_s, req_e)) = framing.and_then(|f| f.sample_range) {
            let mut e = req_e.min(n_total);
            let mut s = req_s.min(e);
            if let Some(p_len) = period_opt
                && e.saturating_sub(s) < p_len
                && e >= p_len
            {
                s = e - p_len;
            }
            if e.saturating_sub(s) >= 64 {
                (s, e)
            } else {
                e = n_total;
                (0, e)
            }
        } else {
            (0, n_total)
        };
    let dry_l = &dry_l[slice_start..slice_end];
    let dry_r = &dry_r[slice_start..slice_end];
    let target_l = &target_l[slice_start..slice_end];
    let target_r = &target_r[slice_start..slice_end];
    let n = slice_end - slice_start;
    let sr = sample_rate_hz.clamp(8_000.0, 384_000.0);
    let n_bins = num_bins.max(32);

    let (n_fft, seg_len, starts, use_window) = if let Some(p_len) = period_opt.filter(|&p| n >= p) {
        let mut s_vec = Vec::new();
        let mut st = 0_usize;
        while st + p_len <= n {
            s_vec.push(st);
            st += p_len;
        }
        (p_len, p_len, s_vec, false)
    } else {
        let target_fft = 8_192_usize.min(n.next_power_of_two());
        let nf = target_fft.clamp(256, 8_192);
        let sl = n.min(nf);
        let s_vec = if n <= nf {
            vec![0_usize]
        } else {
            compute_welch_seg_starts(n, nf).1
        };
        let uw = s_vec.len() > 1;
        (nf, sl, s_vec, uw)
    };
    let plan = Radix2FftPlan::new(n_fft)?;
    let half = n_fft / 2;
    let (win, _) = if use_window {
        build_hann_window(seg_len)
    } else {
        (vec![1.0_f64; seg_len], seg_len as f64)
    };

    let mut suu_l = vec![0.0_f64; half + 1];
    let mut suu_r = vec![0.0_f64; half + 1];
    let mut syy_l = vec![0.0_f64; half + 1];
    let mut syy_r = vec![0.0_f64; half + 1];
    let mut syu_l = vec![[0.0_f64; 2]; half + 1];
    let mut syu_r = vec![[0.0_f64; 2]; half + 1];

    let mut u_re = vec![0.0_f64; n_fft];
    let mut u_im = vec![0.0_f64; n_fft];
    let mut y_re = vec![0.0_f64; n_fft];
    let mut y_im = vec![0.0_f64; n_fft];

    for &st in &starts {
        u_re.fill(0.0);
        u_im.fill(0.0);
        y_re.fill(0.0);
        y_im.fill(0.0);
        let lim = (st + seg_len).min(n) - st;
        for i in 0..lim {
            let w = win[i];
            u_re[i] = dry_l[st + i] * w;
            u_im[i] = dry_r[st + i] * w;
            y_re[i] = target_l[st + i] * w;
            y_im[i] = target_r[st + i] * w;
        }
        plan.fft_in_place(&mut u_re, &mut u_im);
        plan.fft_in_place(&mut y_re, &mut y_im);

        for k in 0..=half {
            let km = if k == 0 || k == half { k } else { n_fft - k };
            let ul_re = 0.5 * (u_re[k] + u_re[km]);
            let ul_im = 0.5 * (u_im[k] - u_im[km]);
            let ur_re = 0.5 * (u_im[k] + u_im[km]);
            let ur_im = 0.5 * (u_re[km] - u_re[k]);

            let yl_re = 0.5 * (y_re[k] + y_re[km]);
            let yl_im = 0.5 * (y_im[k] - y_im[km]);
            let yr_re = 0.5 * (y_im[k] + y_im[km]);
            let yr_im = 0.5 * (y_re[km] - y_re[k]);

            suu_l[k] += ul_re * ul_re + ul_im * ul_im;
            suu_r[k] += ur_re * ur_re + ur_im * ur_im;
            syy_l[k] += yl_re * yl_re + yl_im * yl_im;
            syy_r[k] += yr_re * yr_re + yr_im * yr_im;
            syu_l[k][0] += yl_re * ul_re + yl_im * ul_im;
            syu_l[k][1] += yl_im * ul_re - yl_re * ul_im;
            syu_r[k][0] += yr_re * ur_re + yr_im * ur_im;
            syu_r[k][1] += yr_im * ur_re - yr_re * ur_im;
        }
    }

    let max_suu = suu_l
        .iter()
        .chain(suu_r.iter())
        .copied()
        .fold(0.0_f64, f64::max);
    let ridge = (max_suu * 1.0e-10).max(1.0e-18);

    let mut fft_hl = vec![[0.0_f64; 2]; half + 1];
    let mut fft_hr = vec![[0.0_f64; 2]; half + 1];
    let mut fft_coh = vec![1.0_f64; half + 1];
    for k in 0..=half {
        let dl = suu_l[k] + ridge;
        let dr = suu_r[k] + ridge;
        fft_hl[k] = [syu_l[k][0] / dl, syu_l[k][1] / dl];
        fft_hr[k] = [syu_r[k][0] / dr, syu_r[k][1] / dr];
        let num_l = syu_l[k][0] * syu_l[k][0] + syu_l[k][1] * syu_l[k][1];
        let coh_l = if suu_l[k] > ridge && syy_l[k] > 1.0e-24 {
            (num_l / (suu_l[k] * syy_l[k])).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let num_r = syu_r[k][0] * syu_r[k][0] + syu_r[k][1] * syu_r[k][1];
        let coh_r = if suu_r[k] > ridge && syy_r[k] > 1.0e-24 {
            (num_r / (suu_r[k] * syy_r[k])).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let coh_eff = if suu_r[k] > suu_l[k] * 1.5 {
            coh_r
        } else if suu_l[k] > suu_r[k] * 1.5 {
            coh_l
        } else {
            0.5 * (coh_l + coh_r)
        };
        let suu_max_k = suu_l[k].max(suu_r[k]);
        let energy_gate = (suu_max_k / (max_suu * 1.0e-4 + 1.0e-24)).clamp(0.0, 1.0);
        fft_coh[k] = coh_eff * energy_gate;
    }

    let explicit_bins: Option<Vec<usize>> = framing
        .and_then(|f| f.excited_bins.as_ref())
        .filter(|b| !b.is_empty())
        .map(|bins| {
            let mut valid: Vec<usize> = bins
                .iter()
                .copied()
                .filter(|&k| k > 0 && k < half && suu_l[k].max(suu_r[k]) > ridge)
                .collect();
            valid.sort_unstable();
            valid.dedup();
            valid
        })
        .filter(|v| v.len() >= 16);

    if let Some(valid_bins) = explicit_bins {
        let mut ir_l_re = vec![0.0_f64; n_fft];
        let mut ir_l_im = vec![0.0_f64; n_fft];
        let mut ir_r_re = vec![0.0_f64; n_fft];
        let mut ir_r_im = vec![0.0_f64; n_fft];
        let ir_scale = (half as f64) / (valid_bins.len() as f64);
        for &k in &valid_bins {
            ir_l_re[k] = fft_hl[k][0] * ir_scale;
            ir_l_im[k] = fft_hl[k][1] * ir_scale;
            ir_r_re[k] = fft_hr[k][0] * ir_scale;
            ir_r_im[k] = fft_hr[k][1] * ir_scale;
            ir_l_re[n_fft - k] = fft_hl[k][0] * ir_scale;
            ir_l_im[n_fft - k] = -fft_hl[k][1] * ir_scale;
            ir_r_re[n_fft - k] = fft_hr[k][0] * ir_scale;
            ir_r_im[n_fft - k] = -fft_hr[k][1] * ir_scale;
        }
        plan.ifft_in_place(&mut ir_l_re, &mut ir_l_im);
        plan.ifft_in_place(&mut ir_r_re, &mut ir_r_im);
        let ir_len = half.min(4_096);
        let ir_l = ir_l_re[..ir_len].to_vec();
        let ir_r = ir_r_re[..ir_len].to_vec();

        let df = sr / (n_fft as f64);
        let selected_bins: Vec<usize> = if valid_bins.len() <= n_bins {
            valid_bins
        } else {
            let erb_targets = build_erb_frequency_grid(sr, n_bins);
            let mut chosen = Vec::with_capacity(n_bins);
            for &f_t in &erb_targets {
                let k_t = (f_t / df).round() as usize;
                let pos = valid_bins.partition_point(|&b| b < k_t);
                let cand = if pos == 0 {
                    valid_bins[0]
                } else if pos >= valid_bins.len() {
                    valid_bins[valid_bins.len() - 1]
                } else {
                    let b0 = valid_bins[pos - 1];
                    let b1 = valid_bins[pos];
                    if k_t - b0 <= b1 - k_t { b0 } else { b1 }
                };
                if chosen.last().copied() != Some(cand) {
                    chosen.push(cand);
                }
            }
            chosen
        };
        let m = selected_bins.len();
        let freqs_hz: Vec<f64> = selected_bins.iter().map(|&k| (k as f64) * df).collect();
        let erbs: Vec<f64> = freqs_hz.iter().map(|&f| hz_to_erb(f)).collect();
        let mut d_erb = vec![1.0_f64; m];
        if m >= 2 {
            d_erb[0] = (erbs[1] - erbs[0]).max(1.0e-6);
            d_erb[m - 1] = (erbs[m - 1] - erbs[m - 2]).max(1.0e-6);
            for i in 1..(m - 1) {
                d_erb[i] = (0.5 * (erbs[i + 1] - erbs[i - 1])).max(1.0e-6);
            }
            let mean_de = d_erb.iter().sum::<f64>() / (m as f64);
            let inv_mean = 1.0 / mean_de.max(1.0e-12);
            for v in &mut d_erb {
                *v *= inv_mean;
            }
        }
        let mut h_l = Vec::with_capacity(m);
        let mut h_r = Vec::with_capacity(m);
        let mut weights = Vec::with_capacity(m);
        for (i, &k) in selected_bins.iter().enumerate() {
            h_l.push(fft_hl[k]);
            h_r.push(fft_hr[k]);
            let coh_k = if suu_r[k] > suu_l[k] * 1.5 {
                let nr = syu_r[k][0] * syu_r[k][0] + syu_r[k][1] * syu_r[k][1];
                let cr = if suu_r[k] > ridge && syy_r[k] > 1.0e-24 {
                    (nr / (suu_r[k] * syy_r[k])).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                cr.max(1.0e-4)
            } else {
                fft_coh[k]
            };
            weights.push((coh_k * d_erb[i]).clamp(1.0e-4, 4.0));
        }
        return Ok(ErbSpectrum2048 {
            sample_rate_hz: sr,
            freqs_hz,
            h_l,
            h_r,
            weights,
            ir_l,
            ir_r,
        });
    }

    let mut ir_l_re = vec![0.0_f64; n_fft];
    let mut ir_l_im = vec![0.0_f64; n_fft];
    let mut ir_r_re = vec![0.0_f64; n_fft];
    let mut ir_r_im = vec![0.0_f64; n_fft];
    for k in 0..=half {
        ir_l_re[k] = fft_hl[k][0];
        ir_l_im[k] = fft_hl[k][1];
        ir_r_re[k] = fft_hr[k][0];
        ir_r_im[k] = fft_hr[k][1];
        if k > 0 && k < half {
            ir_l_re[n_fft - k] = fft_hl[k][0];
            ir_l_im[n_fft - k] = -fft_hl[k][1];
            ir_r_re[n_fft - k] = fft_hr[k][0];
            ir_r_im[n_fft - k] = -fft_hr[k][1];
        }
    }
    plan.ifft_in_place(&mut ir_l_re, &mut ir_l_im);
    plan.ifft_in_place(&mut ir_r_re, &mut ir_r_im);
    let ir_len = half.min(4_096);
    let ir_l = ir_l_re[..ir_len].to_vec();
    let ir_r = ir_r_re[..ir_len].to_vec();

    let freqs_hz = build_erb_frequency_grid(sr, n_bins);
    let mut h_l = vec![[0.0_f64; 2]; n_bins];
    let mut h_r = vec![[0.0_f64; 2]; n_bins];
    let mut weights = vec![1.0_f64; n_bins];
    let bin_scale = (n_fft as f64) / sr;
    let half_i = half as isize;
    let fetch_sym = |arr: &[[f64; 2]], m: isize| -> [f64; 2] {
        if m < 0 {
            let k = (-m).min(half_i) as usize;
            [arr[k][0], -arr[k][1]]
        } else if m > half_i {
            let k = (2 * half_i - m).max(0) as usize;
            [arr[k][0], -arr[k][1]]
        } else {
            arr[m as usize]
        }
    };
    let fetch_coh = |m: isize| -> f64 {
        let k = if m < 0 {
            (-m).min(half_i) as usize
        } else if m > half_i {
            (2 * half_i - m).max(0) as usize
        } else {
            m as usize
        };
        fft_coh[k]
    };
    const LANCZOS_A: isize = 4;
    let inv_a = 1.0 / (LANCZOS_A as f64);
    for i in 0..n_bins {
        let pos = (freqs_hz[i] * bin_scale).clamp(0.0, (half - 1) as f64);
        let idx_f = pos.floor() as isize;
        let frac = pos - (idx_f as f64);
        let idx = idx_f as usize;
        let idx1 = (idx + 1).min(half);
        let edge_coh = fft_coh[idx].min(fft_coh[idx1]);
        if frac.abs() < 1.0e-12 {
            let k = idx_f as usize;
            h_l[i] = fft_hl[k];
            h_r[i] = fft_hr[k];
            weights[i] = if fft_coh[k] < 0.05 {
                0.0
            } else {
                fft_coh[k].clamp(0.0, 1.0)
            };
        } else {
            let mut lr = 0.0_f64;
            let mut li = 0.0_f64;
            let mut rr = 0.0_f64;
            let mut ri = 0.0_f64;
            let mut w_sum = 0.0_f64;
            let gate_unexcited = edge_coh >= 0.05;
            for j in (1 - LANCZOS_A)..=LANCZOS_A {
                let m = idx_f + j;
                let coh_m = fetch_coh(m);
                if gate_unexcited && coh_m < 0.05 {
                    continue;
                }
                let d = frac - (j as f64);
                let pd = PI * d;
                let s1 = pd.sin() / pd;
                let pda = pd * inv_a;
                let s2 = pda.sin() / pda;
                let w = s1 * s2;
                let vl = fetch_sym(&fft_hl, m);
                let vr = fetch_sym(&fft_hr, m);
                lr += w * vl[0];
                li += w * vl[1];
                rr += w * vr[0];
                ri += w * vr[1];
                w_sum += w;
            }
            if w_sum.abs() > 1.0e-6 {
                let inv_w = 1.0 / w_sum;
                h_l[i] = [lr * inv_w, li * inv_w];
                h_r[i] = [rr * inv_w, ri * inv_w];
            } else {
                h_l[i] = fft_hl[idx];
                h_r[i] = fft_hr[idx];
            }
            weights[i] = if edge_coh < 0.05 {
                0.0
            } else {
                (fft_coh[idx] + frac * (fft_coh[idx1] - fft_coh[idx])).clamp(0.0, 1.0)
            };
        }
    }

    Ok(ErbSpectrum2048 {
        sample_rate_hz: sr,
        freqs_hz,
        h_l,
        h_r,
        weights,
        ir_l,
        ir_r,
    })
}

/// Evaluates the exact 4-tap Catmull-Rom + 1-pole damped frequency response $\tau_r(e^{j\omega})$
/// of a single `1x` `T` reflection tap at `w = 2 * pi * f / fs` (`(sw, cw) = w.sin_cos()`),
/// matching `dnam_vm::graph::t_reflections::TransportReflBank16Hot` and `t_refl_bptt` bit-for-bit.
#[inline]
pub(crate) fn eval_single_t_refl_tap_phasor(
    d_int: usize,
    catmull_w: [f64; 4],
    damp_p: f64,
    w_rad: f64,
    sw: f64,
    cw: f64,
) -> [f64; 2] {
    let (sd, cd) = (w_rad * (d_int as f64)).sin_cos();
    let cw2 = cw * cw - sw * sw;
    let sw2 = 2.0 * sw * cw;
    // Catmull-Rom taps at lags (d_int - 1, d_int, d_int + 1, d_int + 2):
    // z^{-(d_int)} * (w0 * e^{+jw} + w1 + w2 * e^{-jw} + w3 * e^{-2jw})
    let ir_re = catmull_w[1] + (catmull_w[0] + catmull_w[2]) * cw + catmull_w[3] * cw2;
    let ir_im = (catmull_w[0] - catmull_w[2]) * sw - catmull_w[3] * sw2;
    let mut tr = cd * ir_re + sd * ir_im;
    let mut ti = cd * ir_im - sd * ir_re;
    if damp_p > 0.0 {
        let one_m_p = 1.0 - damp_p;
        let dr = 1.0 - damp_p * cw;
        let di = damp_p * sw;
        let inv_den = one_m_p / (dr * dr + di * di).max(1.0e-24);
        let nr = (tr * dr + ti * di) * inv_den;
        let ni = (ti * dr - tr * di) * inv_den;
        tr = nr;
        ti = ni;
    }
    [tr, ti]
}

#[inline]
pub(crate) fn hydrate_t_refl_tap_freq_params(
    tap: &SparseErTapF64,
    sample_rate_hz: f64,
) -> Option<(usize, [f64; 4], f64)> {
    if !tap.delay_samples_48k.is_finite() || tap.delay_samples_48k <= 0.0 {
        return None;
    }
    let sr = sample_rate_hz.max(8_000.0);
    let d48 = tap.delay_samples_48k.clamp(1.0, T_REFL_VF_MAX_DELAY_48K);
    let tau_host = (d48 * (sr / 48_000.0)).clamp(1.0, T_REFL_VF_MAX_TAU_HOST);
    let d_int = (tau_host.floor() as usize).max(1);
    let mu = tau_host - (d_int as f64);
    let mu2 = mu * mu;
    let mu3 = mu2 * mu;
    let w = [
        -0.5 * mu + mu2 - 0.5 * mu3,
        1.0 - 2.5 * mu2 + 1.5 * mu3,
        0.5 * mu + 2.0 * mu2 - 1.5 * mu3,
        -0.5 * mu2 + 0.5 * mu3,
    ];
    let damp_p = if tap.damp_log2_fc_hz.is_finite() && tap.damp_log2_fc_hz > 0.0 {
        let fc = 2.0_f64.powf(
            tap.damp_log2_fc_hz
                .clamp(MIN_DAMP_LOG2_FC, MAX_DAMP_LOG2_FC),
        );
        (-TAU * fc / sr)
            .exp()
            .clamp(0.0, f64::from(MAX_PARALRU_R_F32))
    } else {
        0.0
    };
    Some((d_int, w, damp_p))
}

/// Evaluates the unified `1x` `T` continuous-lag Catmull-Rom + 1-pole damped reflection bank
/// transfer function $T_{\text{refl}}(e^{j\omega})$ across `freqs_hz`.
#[must_use]
pub fn eval_sparse_er_at_freqs(
    taps: &[SparseErTapF64],
    freqs_hz: &[f64],
    sample_rate_hz: f64,
) -> (Vec<[f64; 2]>, Vec<[f64; 2]>) {
    let n = freqs_hz.len();
    let mut out_l = vec![[0.0_f64; 2]; n];
    let mut out_r = vec![[0.0_f64; 2]; n];
    let sr = sample_rate_hz.max(8_000.0);

    for tap in taps {
        let gl = tap.gain_l.clamp(-8.0, 8.0);
        let gr = tap.gain_r.clamp(-8.0, 8.0);
        if gl == 0.0 && gr == 0.0 {
            continue;
        }
        let Some((d_int, cat_w, damp_p)) = hydrate_t_refl_tap_freq_params(tap, sr) else {
            continue;
        };
        for (i, &f_hz) in freqs_hz.iter().enumerate() {
            let w = TAU * f_hz / sr;
            let (sw, cw) = w.sin_cos();
            let [tr, ti] = eval_single_t_refl_tap_phasor(d_int, cat_w, damp_p, w, sw, cw);
            out_l[i][0] += gl * tr;
            out_l[i][1] += gl * ti;
            out_r[i][0] += gr * tr;
            out_r[i][1] += gr * ti;
        }
    }
    (out_l, out_r)
}

/// Extracts up to `max_taps` continuous-lag `1x` `T` reflection lag/damping candidates (`[1..4096]`
/// samples at `48 kHz`) from a deconvolved residual impulse response, optionally fused with
/// `524,288`-pt GCC-PHAT delay candidates.
#[must_use]
pub fn extract_sparse_er_candidates(
    ir_er_l: &[f64],
    ir_er_r: &[f64],
    dry_l: Option<&[f64]>,
    target_l: Option<&[f64]>,
    sample_rate_hz: f64,
    min_lag_samples: usize,
    max_taps: usize,
) -> Vec<SparseErTapF64> {
    let n = ir_er_l.len().min(ir_er_r.len());
    let scale_to_48k = 48_000.0 / sample_rate_hz.max(8_000.0);
    let max_host_48k = ((T_REFL_VF_MAX_DELAY_48K / scale_to_48k).floor() as usize).max(4);
    let max_lag = max_host_48k.min(n.saturating_sub(3)).max(min_lag_samples);
    let min_lag = min_lag_samples.max(4);

    let mut peaks: Vec<(usize, f64, f64, f64)> = Vec::new();
    if n > min_lag + 3 {
        let mut onset_e = vec![0.0_f64; n];
        let mut peak_e = vec![0.0_f64; n];
        let mut max_e = 0.0_f64;
        for i in min_lag..=max_lag {
            let dl = ir_er_l[i] - 0.85 * ir_er_l[i - 1];
            let dr = ir_er_r[i] - 0.85 * ir_er_r[i - 1];
            let e = dl * dl + dr * dr;
            onset_e[i] = e;
            let amp_curr = ir_er_l[i] * ir_er_l[i] + ir_er_r[i] * ir_er_r[i];
            let amp_prev = ir_er_l[i - 1] * ir_er_l[i - 1] + ir_er_r[i - 1] * ir_er_r[i - 1];
            if amp_curr * 4.0 >= amp_prev {
                peak_e[i] = e;
                if e > max_e {
                    max_e = e;
                }
            }
        }
        let global_thresh = max_e * 2.0e-3;
        if max_e > 1.0e-12 {
            for i in (min_lag + 1)..max_lag {
                let e = peak_e[i];
                if e <= global_thresh || e < peak_e[i - 1] || e < peak_e[i + 1] {
                    continue;
                }
                let mut bg_sum = 0.0_f64;
                let mut bg_cnt = 0_usize;
                let lo = i.saturating_sub(20).max(min_lag);
                let hi = (i + 20).min(max_lag);
                for (k, &ek) in onset_e.iter().enumerate().take(hi + 1).skip(lo) {
                    if k.abs_diff(i) >= 4 {
                        bg_sum += ek;
                        bg_cnt += 1;
                    }
                }
                let bg_mean = if bg_cnt > 0 {
                    bg_sum / (bg_cnt as f64)
                } else {
                    0.0
                };
                if e < bg_mean * 6.0 {
                    continue;
                }
                peaks.push((i, e, ir_er_l[i], ir_er_r[i]));
            }
        }
    }

    peaks.sort_by(|a, b| b.1.total_cmp(&a.1));
    let mut selected: Vec<SparseErTapF64> = Vec::with_capacity(max_taps);
    let mut used_lags: Vec<usize> = Vec::with_capacity(max_taps);
    for (lag, _e, gl, gr) in peaks {
        if selected.len() >= max_taps {
            break;
        }
        if used_lags.iter().any(|&u| u.abs_diff(lag) < 6) {
            continue;
        }
        let dom_is_l = gl.abs() >= gr.abs();
        let s = if dom_is_l { ir_er_l } else { ir_er_r };
        let (frac, damp_log2_fc) = estimate_tap_frac_and_damping(s, lag, sample_rate_hz);
        let d_host = ((lag as f64) + frac).clamp(1.0, T_REFL_VF_MAX_TAU_HOST);
        let dc_scale = if damp_log2_fc > 0.0 {
            let p = (-TAU * 2.0_f64.powf(damp_log2_fc) / sample_rate_hz)
                .exp()
                .clamp(0.0, 0.985);
            1.0 / (1.0 - p).max(0.05)
        } else {
            1.0
        };
        used_lags.push(lag);
        selected.push(SparseErTapF64 {
            delay_samples_48k: (d_host * scale_to_48k).clamp(1.0, T_REFL_VF_MAX_DELAY_48K),
            gain_l: (gl * dc_scale).clamp(-4.0, 4.0),
            gain_r: (gr * dc_scale).clamp(-4.0, 4.0),
            damp_log2_fc_hz: damp_log2_fc,
        });
    }

    if selected.len() < max_taps
        && n > min_lag + 3
        && let (Some(dl), Some(tl)) = (dry_l, target_l)
        && dl.len() >= 128
        && tl.len() >= 128
    {
        let gcc_taps = seed_sparse_er_from_gcc_phat(dl, dl, tl, tl, sample_rate_hz, max_taps);
        for mut t in gcc_taps {
            if selected.len() >= max_taps {
                break;
            }
            let lag_host = (t.delay_samples_48k / scale_to_48k).round() as usize;
            if lag_host < min_lag
                || lag_host > max_lag
                || used_lags.iter().any(|&u| u.abs_diff(lag_host) < 6)
            {
                continue;
            }
            let gl = ir_er_l[lag_host];
            let gr = ir_er_r[lag_host];
            if gl.abs().max(gr.abs()) < 1.0e-2 {
                continue;
            }
            t.delay_samples_48k = t.delay_samples_48k.clamp(1.0, T_REFL_VF_MAX_DELAY_48K);
            t.gain_l = gl.clamp(-4.0, 4.0);
            t.gain_r = gr.clamp(-4.0, 4.0);
            used_lags.push(lag_host);
            selected.push(t);
        }
    }

    selected
}

fn estimate_tap_frac_and_damping(sig: &[f64], lag: usize, sample_rate_hz: f64) -> (f64, f64) {
    let y0 = sig[lag];
    if y0.abs() < 1.0e-12 || lag == 0 || lag + 2 >= sig.len() {
        return (0.0, 0.0);
    }
    let y_next = sig[lag + 1];
    let y_next2 = sig[lag + 2];

    let r1 = y_next / y0;
    let r2 = if y_next.abs() > 1.0e-12 {
        y_next2 / y_next
    } else {
        0.0
    };
    if r1 > 0.04 && r1 < 0.97 && r2 > 0.02 {
        let end = (lag + 5).min(sig.len() - 1);
        let mut num = 0.0_f64;
        let mut den = 0.0_f64;
        for k in lag..end {
            num += sig[k] * sig[k + 1];
            den += sig[k] * sig[k];
        }
        let p_est = (num / den.max(1.0e-24)).clamp(0.02, 0.985);
        let fc = (-sample_rate_hz * p_est.ln() / TAU).clamp(80.0, 0.45 * sample_rate_hz);
        return (0.0, fc.log2());
    }

    let y_prev = sig[lag - 1];
    if y_next * y0 > 0.0 && y_prev.abs() < 0.25 * y0.abs() && y_next2.abs() < 0.1 * y0.abs() {
        let frac = (y_next.abs() / (y0.abs() + y_next.abs())).clamp(0.0, 0.95);
        return (frac, 0.0);
    }
    (0.0, 0.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_erb_grid_monotonic_and_bla_impulse_recovery() {
        let grid = build_erb_frequency_grid(48_000.0, NUM_ERB_VF_BINS);
        assert_eq!(grid.len(), NUM_ERB_VF_BINS);
        assert!((grid[0] - 20.0).abs() < 1.0e-6);
        assert!((grid[NUM_ERB_VF_BINS - 1] - 20_000.0).abs() < 1.0e-4);
        for w in grid.windows(2) {
            assert!(w[1] > w[0]);
        }

        let n = 1_024_usize;
        let mut dry = vec![0.0_f64; n];
        dry[0] = 1.0;
        let mut wet = vec![0.0_f64; n];
        wet[0] = 1.0;
        let p = (-TAU * 4_000.0 / 48_000.0).exp();
        let mut d = 0.0_f64;
        for (i, slot) in wet.iter_mut().enumerate().skip(120) {
            let x = if i == 120 { 0.35 } else { 0.0 };
            d = (1.0 - p) * x + p * d;
            *slot += d;
        }
        let spec = estimate_erb_bla_spectrum(&dry, &dry, &wet, &wet, 48_000.0, 256).unwrap();
        assert_eq!(spec.freqs_hz.len(), 256);
        let taps = extract_sparse_er_candidates(
            &spec.ir_l,
            &spec.ir_r,
            Some(&dry),
            Some(&wet),
            48_000.0,
            32,
            16,
        );
        assert!(!taps.is_empty());
        assert!((taps[0].delay_samples_48k - 120.0).abs() < 1.5);
        assert!(taps[0].damp_log2_fc_hz > 10.0);
        assert!(
            estimate_erb_bla_spectrum(&[0.0; 16], &[0.0; 16], &[0.0; 16], &[0.0; 16], 48_000.0, 64)
                .is_err()
        );
    }

    #[test]
    fn test_explicit_excited_bin_multisine_framing_zero_leakage_and_er_recovery() {
        let sr = 48_000.0;
        let n_per = 16_384_usize;
        let plan = Radix2FftPlan::new(n_per).unwrap();
        let mut excited_bins = Vec::new();
        for g in 0..850_usize {
            let base = 7 + 8 * g;
            for j in 0..4_usize {
                let k = base + 2 * j;
                if k >= n_per / 2 - 1 {
                    break;
                }
                if j != (g % 4) {
                    excited_bins.push(k);
                }
            }
        }
        let mut u_re = vec![0.0_f64; n_per];
        let mut u_im = vec![0.0_f64; n_per];
        let mut s = 0x1234_5678_9ABC_DEF0_u64;
        for &k in &excited_bins {
            s = s
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let ph = ((s >> 11) as f64) / ((1_u64 << 53) as f64) * TAU;
            let (si, co) = ph.sin_cos();
            u_re[k] = co;
            u_im[k] = si;
            u_re[n_per - k] = co;
            u_im[n_per - k] = -si;
        }
        plan.ifft_in_place(&mut u_re, &mut u_im);
        let mut dry = Vec::with_capacity(2 * n_per);
        dry.extend_from_slice(&u_re);
        dry.extend_from_slice(&u_re);
        let mut wet = vec![0.0_f64; 2 * n_per];
        for i in 0..2 * n_per {
            wet[i] = 0.8 * dry[i] + if i >= 180 { 0.25 * dry[i - 180] } else { 0.0 };
        }
        let framing = BlaStimulusFraming {
            period_fft_len: Some(n_per),
            sample_range: Some((n_per, 2 * n_per)),
            excited_bins: Some(excited_bins),
        };
        let spec =
            estimate_erb_bla_spectrum_with_framing(&dry, &dry, &wet, &wet, sr, 512, Some(&framing))
                .unwrap();
        let taps = extract_sparse_er_candidates(&spec.ir_l, &spec.ir_r, None, None, sr, 32, 16);
        assert!(!taps.is_empty());
        assert!((taps[0].delay_samples_48k - 180.0).abs() < 1.5);
    }
}
