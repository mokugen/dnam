#![forbid(unsafe_code)]
//! Dry-normalized LFO modulation detectors (Chorus/Flanger delay LFO and dry-orthogonal carrier
//! gain LFO) and post-strip residual-gated `Op-T` Echo / Comb / Schroeder FDN seeding for
//! [`super::seed_stage_a_tpq_from_audio`] (`ADR-0030`, `REQ-1.6`, `REQ-1.9`,
//! `ref[train.pipeline.physics-probe]`).

use core::f64::consts::TAU;

use dnam_train::{
    ErbVectorFitResult, SonaV5EvalConfig, SonaV5ModelF64, TransportQuadF64,
    detect_gcc_phat_cepstrum_peaks, eval_v5_model_forward, scaled_gcc_max_lag,
    set_strip_unity_passthrough,
};
use dnam_vm::Tier;

use crate::stimulus::fft::{Complex64, fft_radix2_in_place};

use super::super::Pass1PhysicsHint;

const LFO_HOP_48K: usize = 192;
const LFO_PHAT_WIN: usize = 1_024;
const LFO_PHAT_FFT: usize = 2_048;
const MIN_POST_STRIP_RES_RATIO: f64 = 0.025;

pub(super) fn detect_periodic_delay_modulation(
    in_l: &[f64],
    tgt_l: &[f64],
    sr: f64,
) -> Option<(f64, f64, f64)> {
    let n = in_l.len().min(tgt_l.len()).min(48_000);
    let max_lag = ((0.020 * sr) as usize).clamp(64, LFO_PHAT_FFT - LFO_PHAT_WIN - 8);
    if n < LFO_PHAT_WIN + 16 * LFO_HOP_48K {
        return None;
    }
    let hop = ((sr / 250.0).round() as usize).max(32);
    let total_u_rms = (in_l[..n].iter().map(|&v| v * v).sum::<f64>() / (n as f64)).sqrt();
    if total_u_rms <= 1.0e-6 {
        return None;
    }

    // Remove best constant direct-dry feedthrough `g_dry * u[t]` so wet chorus delay lag stands out.
    let dot_0: f64 = (0..n).map(|i| in_l[i] * tgt_l[i]).sum();
    let den_0: f64 = (0..n).map(|i| in_l[i] * in_l[i]).sum();
    let g_dry = if den_0 > 1.0e-18 { dot_0 / den_0 } else { 0.0 };
    let wet_res: Vec<f64> = (0..n).map(|i| tgt_l[i] - g_dry * in_l[i]).collect();
    let res_rms = (wet_res.iter().map(|&v| v * v).sum::<f64>() / (n as f64)).sqrt();
    let tgt_rms = (tgt_l[..n].iter().map(|&v| v * v).sum::<f64>() / (n as f64)).sqrt();
    let probe_y = if res_rms >= 0.12 * tgt_rms {
        wet_res.as_slice()
    } else {
        &tgt_l[..n]
    };

    // Short-time zero-padded GCC-PHAT (`1,024`-sample Hann window in `2,048`-pt FFT) whitens tonal
    // pitch harmonics so the modulated physical delay line `d(t)` forms a sharp impulse peak.
    let hann: Vec<f64> = (0..LFO_PHAT_WIN)
        .map(|i| 0.5 - 0.5 * (TAU * (i as f64) / (LFO_PHAT_WIN as f64)).cos())
        .collect();
    let mut u_fft = vec![Complex64::default(); LFO_PHAT_FFT];
    let mut y_fft = vec![Complex64::default(); LFO_PHAT_FFT];
    let mut lags = Vec::new();
    let (mut active_blks, mut sharp_blks) = (0_usize, 0_usize);
    let mut st = 0_usize;
    while st + LFO_PHAT_WIN <= n {
        let blk_rms = (in_l[st..st + LFO_PHAT_WIN]
            .iter()
            .map(|&v| v * v)
            .sum::<f64>()
            / (LFO_PHAT_WIN as f64))
            .sqrt();
        if blk_rms >= 0.15 * total_u_rms {
            active_blks += 1;
            u_fft.fill(Complex64::default());
            y_fft.fill(Complex64::default());
            for i in 0..LFO_PHAT_WIN {
                u_fft[i] = Complex64::new(in_l[st + i] * hann[i], 0.0);
                y_fft[i] = Complex64::new(probe_y[st + i] * hann[i], 0.0);
            }
            fft_radix2_in_place(&mut u_fft, false);
            fft_radix2_in_place(&mut y_fft, false);
            let mut max_mag = 0.0_f64;
            for k in 0..LFO_PHAT_FFT {
                let yk = y_fft[k];
                let uk = u_fft[k];
                let c =
                    Complex64::new(yk.re * uk.re + yk.im * uk.im, yk.im * uk.re - yk.re * uk.im);
                max_mag = max_mag.max(c.norm_sqr().sqrt());
                y_fft[k] = c;
            }
            let eps = (1.0e-3 * max_mag).max(1.0e-18);
            for c in &mut y_fft {
                let inv = 1.0 / (c.norm_sqr().sqrt() + eps);
                *c = Complex64::new(c.re * inv, c.im * inv);
            }
            fft_radix2_in_place(&mut y_fft, true);

            let mut best_l = 4_usize;
            let mut best_c = -1.0_f64;
            let mut sum_sq = 0.0_f64;
            for (lag, bin) in y_fft.iter().enumerate().take(max_lag + 1).skip(4) {
                let r = bin.re;
                sum_sq += r * r;
                if r > best_c {
                    best_c = r;
                    best_l = lag;
                }
            }
            let floor_rms = (sum_sq / ((max_lag - 3) as f64)).sqrt().max(1.0e-15);
            if best_c >= 3.8 * floor_rms {
                sharp_blks += 1;
            }
            let frac = if best_l > 4 && best_l < max_lag {
                let a = y_fft[best_l - 1].re;
                let b = y_fft[best_l].re;
                let c = y_fft[best_l + 1].re;
                let den = a - 2.0 * b + c;
                if den.abs() > 1.0e-12 {
                    (0.5 * (a - c) / den).clamp(-0.5, 0.5)
                } else {
                    0.0
                }
            } else {
                0.0
            };
            lags.push((best_l as f64) + frac);
        } else if let Some(&last) = lags.last() {
            lags.push(last);
        }
        st += hop;
    }

    if lags.len() < 20 || active_blks == 0 || sharp_blks * 5 < active_blks * 3 {
        return None;
    }
    let mean_lag = lags.iter().sum::<f64>() / (lags.len() as f64);
    let ac: Vec<f64> = lags.iter().map(|&l| l - mean_lag).collect();
    let mut clean_ac = ac.clone();
    for i in 1..ac.len() - 1 {
        let mut tri = [ac[i - 1], ac[i], ac[i + 1]];
        tri.sort_by(f64::total_cmp);
        clean_ac[i] = tri[1];
    }
    let rms_tau = (clean_ac.iter().map(|&v| v * v).sum::<f64>() / (clean_ac.len() as f64)).sqrt();
    if !(0.45..=180.0).contains(&rms_tau) {
        return None;
    }
    let env_sr = sr / (hop as f64);
    let (f_lfo, r2) = dominant_lfo_peak_and_concentration(&clean_ac, env_sr)?;
    if r2 >= 0.48 {
        Some((
            f_lfo,
            mean_lag.max(24.0),
            (1.414 * rms_tau).clamp(0.6, 120.0),
        ))
    } else {
        None
    }
}

pub(super) fn detect_dry_orthogonal_gain_lfo(
    in_l: &[f64],
    tgt_l: &[f64],
    sr: f64,
    hint: &Pass1PhysicsHint,
) -> Option<f64> {
    let n = in_l.len().min(tgt_l.len()).min(48_000);
    let hop = ((sr / 250.0).round() as usize).max(32);
    let m = n / hop;
    if m < 20 {
        return hint
            .modulation_rate_hz
            .filter(|&f| (0.10..=16.0).contains(&f));
    }
    let mut lu = Vec::with_capacity(m);
    let mut ly = Vec::with_capacity(m);
    for b in 0..m {
        let base = b * hop;
        let ru = (in_l[base..base + hop].iter().map(|&v| v * v).sum::<f64>() / (hop as f64)).sqrt();
        let ry =
            (tgt_l[base..base + hop].iter().map(|&v| v * v).sum::<f64>() / (hop as f64)).sqrt();
        lu.push((ru + 1.0e-5).ln());
        ly.push((ry + 1.0e-5).ln());
    }

    // Orthogonalize `ly` against `{1, lu, lu^2}` so static waveshapers/compressors driven by `dry`
    // amplitude bursts cancel identically (`0` false positives).
    let mut cols: [Vec<f64>; 3] = [
        vec![1.0; m],
        lu.clone(),
        lu.iter().map(|&v| v * v).collect(),
    ];
    let mut res = ly;
    for c in 0..3 {
        for p in 0..c {
            let den: f64 = cols[p].iter().map(|&v| v * v).sum();
            if den > 1.0e-18 {
                let dot: f64 = (0..m).map(|i| cols[c][i] * cols[p][i]).sum();
                let g = dot / den;
                for i in 0..m {
                    cols[c][i] -= g * cols[p][i];
                }
            }
        }
        let den: f64 = cols[c].iter().map(|&v| v * v).sum();
        if den > 1.0e-18 {
            let dot: f64 = (0..m).map(|i| res[i] * cols[c][i]).sum();
            let g = dot / den;
            for i in 0..m {
                res[i] -= g * cols[c][i];
            }
        }
    }

    let rms_mod = (res.iter().map(|&v| v * v).sum::<f64>() / (m as f64)).sqrt();
    if rms_mod < 0.055 {
        return hint
            .modulation_rate_hz
            .filter(|&f| (0.10..=16.0).contains(&f));
    }
    let env_sr = sr / (hop as f64);
    if let Some((f_lfo, r2)) = dominant_lfo_peak_and_concentration(&res, env_sr)
        && r2 >= 0.50
    {
        return Some(f_lfo);
    }
    hint.modulation_rate_hz
        .filter(|&f| (0.10..=16.0).contains(&f))
}

/// Variable-projection sinusoid regression over `{1, cos(2*pi*f*t), sin(2*pi*f*t)}`: eliminates
/// partial-cycle Hann-FFT mean-removal bias so sub-second records (`>= 0.55` LFO cycles) lock onto
/// the exact continuous LFO frequency `f` and report unbiased sinusoid `R^2 in [0, 1]`.
fn dominant_lfo_peak_and_concentration(seq: &[f64], env_sr: f64) -> Option<(f64, f64)> {
    let m = seq.len().min(2_048);
    if m < 16 || env_sr <= 1.0 {
        return None;
    }
    let s = &seq[..m];
    let mean = s.iter().sum::<f64>() / (m as f64);
    let tot_ss: f64 = s.iter().map(|&v| (v - mean) * (v - mean)).sum();
    if tot_ss <= 1.0e-18 {
        return None;
    }
    let dur_s = ((m - 1) as f64) / env_sr;
    let f_lo = (0.55 / dur_s.max(1.0e-3)).max(0.15);
    let f_hi = 15.5_f64.min(0.45 * env_sr);
    if f_hi <= f_lo {
        return None;
    }

    let eval_sin_r2 = |f_hz: f64| -> f64 {
        let w = TAU * f_hz / env_sr;
        // Orthogonalize `{cos(w*i), sin(w*i)}` against constant `1` analytically (`c_i - mean_c`,
        // `s_i - mean_s`), reducing the 3x3 normal equations to an exact 2x2 symmetric solve.
        let (mut sum_c, mut sum_s) = (0.0_f64, 0.0_f64);
        for i in 0..m {
            let (si, ci) = (w * (i as f64)).sin_cos();
            sum_c += ci;
            sum_s += si;
        }
        let mc = sum_c / (m as f64);
        let ms = sum_s / (m as f64);
        let (mut g_cc, mut g_cs, mut g_ss, mut r_c, mut r_s) = (0.0, 0.0, 0.0, 0.0, 0.0);
        for (i, &yi) in s.iter().enumerate() {
            let (si, ci) = (w * (i as f64)).sin_cos();
            let dc = ci - mc;
            let ds = si - ms;
            let dy = yi - mean;
            g_cc += dc * dc;
            g_cs += dc * ds;
            g_ss += ds * ds;
            r_c += dc * dy;
            r_s += ds * dy;
        }
        let det = g_cc * g_ss - g_cs * g_cs;
        if det <= 1.0e-18 {
            return 0.0;
        }
        let b = (g_ss * r_c - g_cs * r_s) / det;
        let c = (g_cc * r_s - g_cs * r_c) / det;
        let explained = (b * r_c + c * r_s).max(0.0);
        (explained / tot_ss).clamp(0.0, 1.0)
    };

    let n_grid = ((dur_s * 64.0).ceil() as usize).clamp(160, 512);
    let step = (f_hi - f_lo) / (n_grid as f64);
    let mut best_f = f_lo;
    let mut best_r2 = 0.0_f64;
    for k in 0..=n_grid {
        let f = f_lo + (k as f64) * step;
        let r2 = eval_sin_r2(f);
        if r2 > best_r2 {
            best_r2 = r2;
            best_f = f;
        }
    }
    // Fine local polish (`±step`) to sub-0.01 Hz resolution.
    let fine_step = step * 0.125;
    let center = best_f;
    for j in -8..=8_i32 {
        let f = (center + (j as f64) * fine_step).clamp(f_lo, f_hi);
        let r2 = eval_sin_r2(f);
        if r2 > best_r2 {
            best_r2 = r2;
            best_f = f;
        }
    }
    Some((best_f, best_r2))
}

pub(super) fn seed_chorus_transport_quad(
    model: &mut SonaV5ModelF64,
    f_lfo_hz: f64,
    mean_lag_samp: f64,
    depth_samp: f64,
    sr: f64,
) {
    let scale_48k = 48_000.0 / sr;
    let d0 = (mean_lag_samp * scale_48k).clamp(24.0, 2_400.0);
    let dp = (depth_samp * scale_48k).clamp(0.6, 120.0);
    model.transport_quads[0] = TransportQuadF64 {
        delay_samples: [d0, d0 * 1.18, d0 * 1.39, d0 * 1.63],
        lfo_rate_hz: f_lfo_hz.clamp(0.10, 15.9),
        lfo_depths: [dp, 0.85 * dp, 0.70 * dp, 0.55 * dp],
        lfo_phase_off_q16: [0, 16_384, 32_768, 49_152],
        input_gains: [0.55, 0.45, 0.35, 0.25],
        wet_tap_l: [0.42, 0.28, 0.18, 0.12],
        wet_tap_r: [0.14, 0.22, 0.32, 0.40],
        g_loop: 0.18,
        ..TransportQuadF64::default()
    };
    let strip0_silent = model.strips[0].w_ro_lr[0]
        .iter()
        .chain(&model.strips[0].w_ro_lr[1])
        .all(|w| w.abs() < 1.0e-9);
    if strip0_silent {
        model.g_di_lr = [0.65, 0.65];
    }
}

pub(super) fn seed_quadrature_carrier_lfo(
    model: &mut SonaV5ModelF64,
    f_lfo_hz: f64,
    keep_sub_octave: bool,
) {
    let f0 = f_lfo_hz.clamp(0.10, 15.9);
    model.pooled_p.phasor_freq_hz[0] = f0;
    model.pooled_p.phasor_freq_hz[1] = (2.0 * f0).min(15.9);
    if !keep_sub_octave {
        model.pooled_p.op_p_fc_trk_log2_hz = 3.45;
        model.pooled_p.crossbar_op_gains[0] = 0.08;
    }
    model.pooled_p.carrier_basis_w[0][0] = 4.0;
    model.pooled_p.carrier_basis_w[1][1] = 4.0;
    model.pooled_p.carrier_basis_w[2][0] = 1.5;
    model.pooled_p.carrier_basis_w[2][1] = -1.5;
    for st in &mut model.strips[0].stages_l[1..4] {
        st.p_w_g = [0.45, -0.35, 0.30, -0.25];
    }
    for d in &mut model.strips[0].stages_d {
        d.w_p = [0.25, -0.20, 0.15, -0.10];
    }
}

pub(super) fn maybe_seed_post_strip_op_t_echo_or_fdn(
    model: &mut SonaV5ModelF64,
    audio_lr: (&[f64], &[f64], &[f64], &[f64]),
    sr: f64,
    hint: &Pass1PhysicsHint,
    vf_fit: Option<&ErbVectorFitResult>,
) -> bool {
    let (in_l, in_r, tgt_l, tgt_r) = audio_lr;
    let n = in_l
        .len()
        .min(in_r.len())
        .min(tgt_l.len())
        .min(tgt_r.len())
        .min(48_000);
    if n < 512 {
        return false;
    }

    // Evaluate Pass-1 Strip 0 `[L_4 -> M_4 -> L_5]` + `[16..64]` `1x` `T` reflections at `Ultra`
    // to gate out targets already explained by post-clip modal cabinet and early reflections.
    let has_modal = vf_fit.is_some_and(|f| f.modal_valid);
    let mut post_modal_probe = model.clone();
    post_modal_probe.oversample_factor = 1;
    if !has_modal {
        set_strip_unity_passthrough(&mut post_modal_probe.strips[0]);
    }
    post_modal_probe.g_di_lr = [0.0, 0.0];
    let eval_cfg = SonaV5EvalConfig {
        tier: Tier::Ultra,
        sample_rate_hz: sr,
        oversample_factor: 1,
        ..SonaV5EvalConfig::default()
    };
    let Ok(fwd_post) = eval_v5_model_forward(&post_modal_probe, &in_l[..n], &in_r[..n], &eval_cfg)
    else {
        return false;
    };

    // Align 1x unity-strip 2-sample ADAA delay (`lag in 0..=4`) before computing residual.
    let mut best_lag = 0_usize;
    let mut min_err = f64::INFINITY;
    for lag in 0..=4 {
        let len = n - lag;
        let e: f64 = (64..len)
            .map(|i| (tgt_l[i] - fwd_post.out_l[i + lag]).powi(2))
            .sum();
        if e < min_err {
            min_err = e;
            best_lag = lag;
        }
    }
    let len = n - best_lag;
    let y_pow: f64 = tgt_l[64..len].iter().map(|&v| v * v).sum();
    if y_pow <= 1.0e-18 || min_err < MIN_POST_STRIP_RES_RATIO * y_pow {
        return false;
    }

    let res_l: Vec<f64> = (0..len)
        .map(|i| tgt_l[i] - fwd_post.out_l[i + best_lag])
        .collect();
    let res_r: Vec<f64> = (0..len)
        .map(|i| tgt_r[i] - fwd_post.out_r[i + best_lag])
        .collect();
    let max_lag = scaled_gcc_max_lag(len, sr);
    let gcc =
        detect_gcc_phat_cepstrum_peaks(&in_l[..len], &in_r[..len], &res_l, &res_r, 24, max_lag);

    let scale_48k = 48_000.0 / sr;
    let raw_delays_48k: Vec<(f64, f64)> = gcc
        .peaks
        .iter()
        .filter(|&&(lag, str_pk)| lag >= 24.0 && str_pk >= 0.04)
        .map(|&(lag, str_pk)| ((lag * scale_48k).clamp(24.0, 120_000.0), str_pk))
        .collect();
    // De-duplicate integer-multiple feedback-comb repeats (`2*d0, 3*d0, 4*d0`) so a single crisp
    // feedback echo line is not misclassified as an allpass-diffused 4-delay Schroeder FDN.
    let mut delays_48k: Vec<f64> = Vec::with_capacity(4);
    let mut repeat_gain_est: Option<f64> = None;
    for &(d, str_pk) in &raw_delays_48k {
        let is_integer_repeat = delays_48k.iter().enumerate().any(|(idx, &base)| {
            let ratio = d / base;
            let mult = ratio.round();
            let hit = mult >= 2.0 && (ratio - mult).abs() <= 0.04 * mult;
            if hit && idx == 0 && (mult - 2.0).abs() < 0.1 && raw_delays_48k[0].1 > 1.0e-6 {
                repeat_gain_est = Some((str_pk / raw_delays_48k[0].1).clamp(0.15, 0.82));
            }
            hit
        });
        if !is_integer_repeat {
            delays_48k.push(d);
            if delays_48k.len() == 4 {
                break;
            }
        }
    }
    if delays_48k.is_empty()
        && let Some(d_ms) = hint.delay_ms.filter(|&d| d >= 0.6)
    {
        delays_48k.push((d_ms * 48.0).clamp(24.0, 120_000.0));
    }
    if delays_48k.is_empty() {
        return false;
    }

    let d0 = delays_48k[0];
    let is_diffuse_fdn = delays_48k.len() >= 3 && hint.rt60_s.is_some_and(|rt| rt >= 0.25);
    let g_loop = if let Some(rt) = hint.rt60_s.filter(|&r| r > 0.05) {
        10.0_f64.powf(-3.0 * (d0 / 48_000.0) / rt).clamp(0.15, 0.86)
    } else if let Some(rg) = repeat_gain_est {
        rg
    } else if gcc.peaks.len() >= 2 && gcc.peaks[0].1 > 1.0e-6 {
        (gcc.peaks[1].1 / gcc.peaks[0].1).clamp(0.15, 0.78)
    } else {
        0.35
    };

    let mut tq = TransportQuadF64::default();
    if is_diffuse_fdn {
        tq.delay_samples = [
            d0,
            *delays_48k.get(1).unwrap_or(&(d0 * 1.27)),
            *delays_48k.get(2).unwrap_or(&(d0 * 1.61)),
            *delays_48k.get(3).unwrap_or(&(d0 * 2.03)),
        ];
        tq.input_gains = [0.50, 0.45, 0.40, 0.35];
        tq.wet_tap_l = [0.38, -0.30, 0.26, -0.22];
        tq.wet_tap_r = [0.24, 0.34, -0.28, 0.32];
        tq.g_loop = g_loop;
        tq.fb_psi = 0.62;
        tq.scat_psi = 0.48;
        tq.damp_pole = 0.25;
    } else if delays_48k.len() >= 2 {
        let d1 = delays_48k[1];
        tq.delay_samples = [d0, d1, d0 * 1.61, d1 * 1.61];
        tq.input_gains = [0.65, 0.35, 0.0, 0.0];
        tq.wet_tap_l = [0.55, 0.30, 0.0, 0.0];
        tq.wet_tap_r = [0.55, 0.30, 0.0, 0.0];
        tq.g_loop = g_loop;
    } else {
        tq.delay_samples = [d0, d0 * 1.37, d0 * 1.73, d0 * 2.11];
        tq.input_gains = [0.75, 0.0, 0.0, 0.0];
        tq.wet_tap_l = [0.60, 0.0, 0.0, 0.0];
        tq.wet_tap_r = [0.60, 0.0, 0.0, 0.0];
        tq.g_loop = g_loop;
    }

    // Closed-loop verification: evaluate wet-only `Op-T` response and accept only if optimal wet
    // scale reduces post-strip waveform residual energy by >= 10%.
    let mut opt_only = post_modal_probe.clone();
    opt_only.transport_quads[0] = tq;
    let Ok(fwd_opt) = eval_v5_model_forward(&opt_only, &in_l[..n], &in_r[..n], &eval_cfg) else {
        return false;
    };
    let (mut dot_rw, mut den_w) = (0.0_f64, 0.0_f64);
    for i in 64..len {
        let w = fwd_opt.out_l[i + best_lag] - fwd_post.out_l[i + best_lag];
        dot_rw += res_l[i] * w;
        den_w += w * w;
    }
    if den_w <= 1.0e-18 || dot_rw <= 0.0 {
        return false;
    }
    let scale_w = (dot_rw / den_w).clamp(0.10, 3.5);
    let explained = (dot_rw * dot_rw) / den_w;
    if explained < 0.10 * min_err {
        return false;
    }

    for k in 0..4 {
        tq.wet_tap_l[k] = (tq.wet_tap_l[k] * scale_w).clamp(-3.5, 3.5);
        tq.wet_tap_r[k] = (tq.wet_tap_r[k] * scale_w).clamp(-3.5, 3.5);
    }
    model.transport_quads[0] = tq;
    if !has_modal {
        model.g_di_lr = [1.0, 1.0];
    }
    true
}
