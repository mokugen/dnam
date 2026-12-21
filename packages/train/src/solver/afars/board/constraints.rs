//! Fast `< 3 ms` multi-stem series-topology & memory-dynamics physics probe (`ADR-0030`,
//! `REQ-1.6`, `REQ-1.9`, `ref[train.pipeline.backbone-trajectory-opt]`).
//!
//! Determines before Stage B runs whether a `P >= 1` parametric capture:
//! 1. Is a series circuit (`lock_g_di_zero = true`) vs. a parallel dry/wet blend bus
//!    (`needs_parallel_gdi = true`), preventing Stage B from splitting linear gain into `G_di`
//!    outside post-clip `[L_4 -> M_4 -> L_5]`, and
//! 2. Exhibits genuine time-varying envelope memory (downward gating, attack/release ballistic
//!    hysteresis, or level-dependent dynamic EQ beyond static BLA + memoryless waveshaping),
//!    locking `D_0..D_3 = identity()` and `L_1..L_5.{env_w_g, env_w_k} = 0` when static.

use crate::linalg::cholesky::solve_uplo_u_cholesky;
use crate::losses::fft::Radix2FftPlan;
use crate::solver::afars::stem::{AfarsControlMeta, AfarsControlStem};
use crate::solver::seeders::{detect_gcc_phat_cepstrum_peaks, scaled_gcc_max_lag};
use crate::wide_gram::{uplo_u_index, uplo_u_packed_len};

use super::{
    PARALLEL_GDI_MIN_DELTA_R2, PARALLEL_GDI_MIN_DRY_R2, analyze_stem_physics_profile_with_pdc,
};

/// Minimum host-rate delay lag (`12` samples = `0.25 ms` at `48 kHz`) required for `Op-T`
/// transport activation, excluding `1..=11`-sample IIR filter group delay and short-lag ER tails.
pub(super) const OP_T_MIN_TRANSPORT_LAG_SAMPLES: f64 = 12.0;
const SHORT_FIR_STRIP_TAPS: usize = 8;

/// Strips an `8`-tap causal short-FIR linear projection (`lags 0..8`) from `(tl, tr)` before
/// running whitened `GCC-PHAT` so 1-pole/2-pole minimum-phase IIR filter impulse tails (`0.45^k`)
/// never false-trigger `Op-T` transport while real echoes/combs (`lag >= 12` samples) remain intact.
pub(super) fn detect_long_lag_transport_peak(
    dl: &[f64],
    dr: &[f64],
    tl: &[f64],
    tr: &[f64],
    ew: f64,
    sample_rate_hz: f64,
) -> (f64, f64) {
    let n = dl.len().min(dr.len()).min(tl.len()).min(tr.len());
    if n <= SHORT_FIR_STRIP_TAPS + 64 || ew <= 1.0e-12 {
        return (0.0, 0.0);
    }
    let strip_1ch = |x: &[f64], y: &[f64]| -> (Vec<f64>, f64) {
        let mut gram = vec![0.0_f64; uplo_u_packed_len(SHORT_FIR_STRIP_TAPS)];
        let mut rhs = [0.0_f64; SHORT_FIR_STRIP_TAPS];
        let mut max_d = 0.0_f64;
        for c in 0..SHORT_FIR_STRIP_TAPS {
            let mut r_dot = 0.0_f64;
            for i in SHORT_FIR_STRIP_TAPS..n {
                r_dot += x[i - c] * y[i];
            }
            rhs[c] = r_dot;
            for r in 0..=c {
                let mut dot = 0.0_f64;
                for i in SHORT_FIR_STRIP_TAPS..n {
                    dot += x[i - r] * x[i - c];
                }
                gram[uplo_u_index(r, c)] = dot;
                if r == c {
                    max_d = max_d.max(dot);
                }
            }
        }
        let ridge = (max_d * 1.0e-4).max(1.0e-10);
        let h = solve_uplo_u_cholesky(&gram, &rhs, ridge)
            .unwrap_or_else(|_| vec![0.0; SHORT_FIR_STRIP_TAPS]);
        let mut res = vec![0.0_f64; n];
        let mut e_r = 0.0_f64;
        for i in SHORT_FIR_STRIP_TAPS..n {
            let mut pred = 0.0_f64;
            for (k, &hk) in h.iter().enumerate() {
                pred += hk * x[i - k];
            }
            let r = y[i] - pred;
            res[i] = r;
            e_r += r * r;
        }
        (res, e_r)
    };

    let (res_l, er_l) = strip_1ch(dl, tl);
    let (res_r, er_r) = if dl == dr && tl == tr {
        (res_l.clone(), er_l)
    } else {
        strip_1ch(dr, tr)
    };
    if ((er_l + er_r) / ew) <= 0.015 {
        return (0.0, 0.0);
    }

    let max_lag = scaled_gcc_max_lag(n, sample_rate_hz);
    let gcc = detect_gcc_phat_cepstrum_peaks(dl, dr, &res_l, &res_r, 0, max_lag);
    let scale_48k = 48_000.0 / sample_rate_hz.max(8_000.0);
    let min_lag = OP_T_MIN_TRANSPORT_LAG_SAMPLES * (sample_rate_hz.max(8_000.0) / 48_000.0);
    let mut peak_delay_48k = 0.0_f64;
    let mut delay_strength = 0.0_f64;
    for &(lag_samples, peak_strength) in &gcc.peaks {
        if lag_samples >= min_lag && peak_strength > delay_strength {
            delay_strength = peak_strength;
            peak_delay_48k = lag_samples * scale_48k;
        }
    }
    if gcc.phat_z > delay_strength && (gcc.top_lag as f64) >= min_lag {
        delay_strength = gcc.phat_z;
        peak_delay_48k = (gcc.top_lag as f64) * scale_48k;
    }
    (peak_delay_48k, delay_strength)
}

const DYN_PROBE_MAX_FRAMES: usize = 65_536;
const DYN_SWEEP_SLICE_FRAMES: usize = 4_096;
/// Downward-gating threshold: median low-level `wet / y_BLA` ratio `< 0.78` of high-level ratio.
const GATE_LOW_TO_HIGH_RATIO_MAX: f64 = 0.78;
/// Minimum residual RMS (dB) of `log(wet_rms / y_bla_rms)` after removing a 2nd-order static
/// memoryless polynomial in `log(dry_rms)` indicating genuine envelope memory / dynamic EQ.
const DYN_MEMORY_RESID_DB_MIN: f64 = 0.70;
/// Minimum attack-vs-release hysteresis spread (dB) after static level-curve removal.
const DYN_HYSTERESIS_DB_MIN: f64 = 0.55;
/// Maximum `36`-ERB log-magnitude std (dB) confirming an uncolored parallel dry-bypass stem.
const UNCOLORED_DRY_ERB_STD_MAX_DB: f64 = 1.0;
const UNCOLORED_DRY_MIN_R2: f64 = 0.96;

/// Stage-B structural constraints inferred strictly from `(dry, wet)` audio across all stems.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SeriesBoardConstraints {
    /// `true` on `P >= 1` series circuits without a parallel dry blend bus (`g_di_lr = [0, 0]`).
    pub lock_g_di_zero: bool,
    /// `true` on `P >= 1` memoryless static circuits without envelope ballistics (`D_c = identity`).
    pub lock_dynamics_dormant: bool,
    /// `true` when cross-stem observables confirm an unclipped parallel dry/wet blend bus.
    pub needs_parallel_gdi: bool,
    /// `true` when any enabled stem exhibits genuine time-varying envelope memory / gating / auto-wah.
    pub has_active_dynamics: bool,
    /// `true` when any enabled stem exhibits ZOH / quantizer staircase artifacts.
    pub has_active_quantizer: bool,
    /// `true` when any enabled stem exhibits delay/comb/reverb transport.
    pub has_active_transport: bool,
}

/// Computes a fast `1`-FFT linear BLA prediction `y_bla` of `wet` from `dry` so block-RMS gain
/// comparisons isolate dynamic memory & gating cleanly without LTI spectral-tilt confounding.
fn compute_fast_bla_linear_prediction(dry: &[f64], wet: &[f64]) -> Vec<f64> {
    let n = dry.len().min(wet.len());
    if n < 256 {
        return dry[..n].to_vec();
    }
    let n_fft = n.next_power_of_two().min(65_536);
    let m = n.min(n_fft);
    let Ok(plan) = Radix2FftPlan::new(n_fft) else {
        return dry[..n].to_vec();
    };
    let mut x_re = vec![0.0_f64; n_fft];
    let mut x_im = vec![0.0_f64; n_fft];
    let mut y_re = vec![0.0_f64; n_fft];
    let mut y_im = vec![0.0_f64; n_fft];
    x_re[..m].copy_from_slice(&dry[..m]);
    y_re[..m].copy_from_slice(&wet[..m]);
    plan.fft_in_place(&mut x_re, &mut x_im);
    plan.fft_in_place(&mut y_re, &mut y_im);

    let half = n_fft / 2;
    let mut max_px = 0.0_f64;
    for k in 0..=half {
        max_px = max_px.max(x_re[k] * x_re[k] + x_im[k] * x_im[k]);
    }
    let ridge = (max_px * 1.0e-5).max(1.0e-18);

    // Smooth H(k) across +/- 2 bins to estimate the stationary LTI Best Linear Approximation.
    let mut h_re = vec![0.0_f64; half + 1];
    let mut h_im = vec![0.0_f64; half + 1];
    for k in 0..=half {
        let lo = k.saturating_sub(2);
        let hi = (k + 2).min(half);
        let mut sxx = 0.0_f64;
        let mut sxy_r = 0.0_f64;
        let mut sxy_i = 0.0_f64;
        for b in lo..=hi {
            sxx += x_re[b] * x_re[b] + x_im[b] * x_im[b];
            sxy_r += y_re[b] * x_re[b] + y_im[b] * x_im[b];
            sxy_i += y_im[b] * x_re[b] - y_re[b] * x_im[b];
        }
        let den = sxx + ridge * ((hi - lo + 1) as f64);
        h_re[k] = (sxy_r / den).clamp(-64.0, 64.0);
        h_im[k] = (sxy_i / den).clamp(-64.0, 64.0);
    }

    let mut out_re = vec![0.0_f64; n_fft];
    let mut out_im = vec![0.0_f64; n_fft];
    for k in 0..=half {
        let xr = x_re[k];
        let xi = x_im[k];
        let yr = h_re[k] * xr - h_im[k] * xi;
        let yi = h_re[k] * xi + h_im[k] * xr;
        out_re[k] = yr;
        out_im[k] = yi;
        if k > 0 && k < half {
            out_re[n_fft - k] = yr;
            out_im[n_fft - k] = -yi;
        }
    }
    plan.ifft_in_place(&mut out_re, &mut out_im);
    out_re.truncate(m);
    out_re
}

fn solve_3x3_symmetric(a: [[f64; 3]; 3], b: [f64; 3]) -> Option<[f64; 3]> {
    let mut m = [[0.0_f64; 4]; 3];
    for r in 0..3 {
        for c in 0..3 {
            m[r][c] = a[r][c];
        }
        m[r][3] = b[r];
    }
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
        let diag = m[col][col];
        for c in col..4 {
            m[col][c] /= diag;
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

fn median_of(vals: &mut [f64]) -> f64 {
    if vals.is_empty() {
        return 1.0;
    }
    vals.sort_by(f64::total_cmp);
    vals[vals.len() / 2]
}

/// Detects genuine time-varying envelope dynamics (downward noise gating, attack/release ballistic
/// hysteresis, or envelope-driven dynamic filtering) cleanly separated from static LTI EQ and
/// static memoryless waveshaping (`REQ-1.6`).
pub(crate) fn detect_envelope_memory_dynamics(
    dry: &[f64],
    wet: &[f64],
    sample_rate_hz: f64,
) -> bool {
    let n = dry.len().min(wet.len()).min(DYN_PROBE_MAX_FRAMES);
    let block = ((0.010_667 * sample_rate_hz.max(8_000.0)).round() as usize).clamp(128, 1_024);
    if n < block * 6 {
        return false;
    }
    let y_bla = compute_fast_bla_linear_prediction(&dry[..n], &wet[..n]);
    let m = n.min(y_bla.len());
    let hop = block / 2;
    let inv_b = 1.0 / (block as f64);

    let mut d_rms = Vec::new();
    let mut b_rms = Vec::new();
    let mut w_rms = Vec::new();
    let mut max_d = 0.0_f64;
    let mut max_b = 0.0_f64;
    let mut pos = block; // skip initial FFT wraparound block
    while pos + block + block <= m {
        let (mut ed, mut eb, mut ew) = (0.0_f64, 0.0_f64, 0.0_f64);
        for i in pos..pos + block {
            ed += dry[i] * dry[i];
            eb += y_bla[i] * y_bla[i];
            ew += wet[i] * wet[i];
        }
        let rd = (ed * inv_b).sqrt();
        let rb = (eb * inv_b).sqrt();
        let rw = (ew * inv_b).sqrt();
        max_d = max_d.max(rd);
        max_b = max_b.max(rb);
        d_rms.push(rd);
        b_rms.push(rb);
        w_rms.push(rw);
        pos += hop;
    }
    if max_d < 1.0e-5 || max_b < 1.0e-5 || d_rms.len() < 8 {
        return false;
    }

    let d_floor = 0.02 * max_d;
    let b_floor = 0.02 * max_b;
    let mut active: Vec<(usize, f64, f64)> = Vec::new(); // (block_idx, ln(d_rms), ln(w_rms / b_rms))
    let mut low_ratios = Vec::new();
    let mut high_ratios = Vec::new();
    let mut min_act_d = f64::INFINITY;
    for i in 0..d_rms.len() {
        if d_rms[i] >= d_floor && b_rms[i] >= b_floor {
            let ratio = (w_rms[i] / b_rms[i]).clamp(1.0e-4, 1.0e4);
            min_act_d = min_act_d.min(d_rms[i]);
            active.push((i, d_rms[i].ln(), ratio.ln()));
            if d_rms[i] < 0.22 * max_d {
                low_ratios.push(ratio);
            } else if d_rms[i] > 0.50 * max_d {
                high_ratios.push(ratio);
            }
        }
    }
    if active.len() < 8 {
        return false;
    }

    // 1. Downward noise gate / expander: quiet blocks attenuated markedly below loud blocks.
    if low_ratios.len() >= 2 && high_ratios.len() >= 2 {
        let g_lo = median_of(&mut low_ratios);
        let g_hi = median_of(&mut high_ratios);
        if g_hi > 1.0e-4 && (g_lo / g_hi) < GATE_LOW_TO_HIGH_RATIO_MAX {
            return true;
        }
    }

    // Need >= 4 dB input RMS dynamic variation to separate envelope memory from stationary signals.
    if max_d / min_act_d.max(1.0e-9) < 1.58 {
        return false;
    }

    // 2. Fit static memoryless 2nd-order polynomial `ln(w/y_bla) ~ c0 + c1*u + c2*u^2` (`u = ln(d)`).
    let mean_u = active.iter().map(|a| a.1).sum::<f64>() / (active.len() as f64);
    let mut ata = [[0.0_f64; 3]; 3];
    let mut atb = [0.0_f64; 3];
    for &(_, u_raw, lg) in &active {
        let u = u_raw - mean_u;
        let phi = [1.0, u, u * u];
        for r in 0..3 {
            atb[r] += phi[r] * lg;
            for c in 0..3 {
                ata[r][c] += phi[r] * phi[c];
            }
        }
    }
    for d in 0..3 {
        ata[d][d] += 1.0e-6;
    }
    let Some(coeff) = solve_3x3_symmetric(ata, atb) else {
        return false;
    };

    let db_scale = 20.0 / core::f64::consts::LN_10;
    let mut resid_sq = 0.0_f64;
    let mut rise_res = Vec::new();
    let mut fall_res = Vec::new();
    for &(b_idx, u_raw, lg) in &active {
        let u = u_raw - mean_u;
        let pred = coeff[0] + coeff[1] * u + coeff[2] * u * u;
        let err_db = (lg - pred) * db_scale;
        resid_sq += err_db * err_db;
        if b_idx > 0 {
            let prev_d = d_rms[b_idx - 1];
            if d_rms[b_idx] > 1.25 * prev_d {
                rise_res.push(err_db);
            } else if d_rms[b_idx] < 0.80 * prev_d {
                fall_res.push(err_db);
            }
        }
    }
    let resid_rms_db = (resid_sq / (active.len() as f64)).sqrt();
    if resid_rms_db >= DYN_MEMORY_RESID_DB_MIN {
        return true;
    }
    if rise_res.len() >= 2 && fall_res.len() >= 2 {
        let hys_db = (median_of(&mut rise_res) - median_of(&mut fall_res)).abs();
        if hys_db >= DYN_HYSTERESIS_DB_MIN {
            return true;
        }
    }
    false
}

fn erb36_std_db(erb_db: &[f64; 36]) -> f64 {
    let mean = erb_db.iter().sum::<f64>() / 36.0;
    let var = erb_db.iter().map(|&v| (v - mean) * (v - mean)).sum::<f64>() / 36.0;
    var.sqrt()
}

/// Probes all enabled stems (stationary and start/mid/end slices of `MODE_A_SWEEP` stems) in
/// `< 3 ms` to derive series `G_di` lock and dormant `D_c` constraints prior to Stage B (`REQ-1.6`).
#[must_use]
pub fn probe_series_board_constraints(
    stems: &[AfarsControlStem<'_>],
    meta: &AfarsControlMeta,
    sample_rate_hz: f64,
    is_stereo: bool,
    target_pdc_samples: usize,
) -> SeriesBoardConstraints {
    if meta.num_controls == 0 || stems.is_empty() {
        return SeriesBoardConstraints::default();
    }
    let sr = sample_rate_hz.clamp(44_100.0, 192_000.0);

    let mut max_nl = 0.0_f64;
    let mut max_zoh = 0.0_f64;
    let mut max_delay_snr = 0.0_f64;
    let mut max_dry_r2 = 0.0_f64;
    let mut min_dry_r2 = 1.0_f64;
    let mut has_uncolored_dry_stem = false;
    let mut has_active_dynamics = false;

    let mut inspect_slice = |stem: &AfarsControlStem<'_>, check_dynamics: bool| {
        let prof = analyze_stem_physics_profile_with_pdc(stem, sr, is_stereo, target_pdc_samples);
        max_nl = max_nl.max(prof.nonlinear_ratio);
        max_zoh = max_zoh.max(prof.zoh_staircase_score);
        max_delay_snr = max_delay_snr.max(prof.delay_strength);
        if prof.rms_gain_db > -65.0 {
            max_dry_r2 = max_dry_r2.max(prof.dry_corr_r2);
            min_dry_r2 = min_dry_r2.min(prof.dry_corr_r2);
        }
        if prof.dry_corr_r2 >= UNCOLORED_DRY_MIN_R2
            && erb36_std_db(&prof.erb36_mag_db) <= UNCOLORED_DRY_ERB_STD_MAX_DB
        {
            has_uncolored_dry_stem = true;
        }
        if check_dynamics && !has_active_dynamics {
            let n_tot = stem.aligned_len().min(DYN_PROBE_MAX_FRAMES);
            let pdc = if n_tot > target_pdc_samples + 256 {
                target_pdc_samples
            } else {
                0
            };
            let n = n_tot.saturating_sub(pdc);
            if n >= 1_024
                && (detect_envelope_memory_dynamics(
                    &stem.dry_l[..n],
                    &stem.target_l[pdc..pdc + n],
                    sr,
                ) || (is_stereo
                    && detect_envelope_memory_dynamics(
                        &stem.dry_r[..n],
                        &stem.target_r[pdc..pdc + n],
                        sr,
                    )))
            {
                has_active_dynamics = true;
            }
        }
    };

    for s in stems.iter().filter(|s| s.enabled) {
        if !s.is_sweep {
            inspect_slice(s, true);
        } else {
            let n_tot = s.aligned_len();
            if n_tot < 512 {
                continue;
            }
            let w = DYN_SWEEP_SLICE_FRAMES.min(n_tot);
            let mid = n_tot.saturating_sub(w) / 2;
            let end_s = n_tot.saturating_sub(w);
            for start in [0_usize, mid, end_s] {
                let end = (start + w).min(n_tot);
                if end <= start + 256 {
                    continue;
                }
                let sub = AfarsControlStem {
                    dry_l: &s.dry_l[start..end],
                    dry_r: &s.dry_r[start..end],
                    target_l: &s.target_l[start..end],
                    target_r: &s.target_r[start..end],
                    sweep_windows: &[],
                    ..*s
                };
                inspect_slice(&sub, false);
            }
        }
    }

    let has_active_nonlinear = max_nl > 0.005;
    let has_active_quantizer = max_zoh > 0.08;
    let has_active_transport = max_delay_snr > 6.5;
    let needs_parallel_gdi =
        (has_active_quantizer || has_active_transport || has_uncolored_dry_stem)
            && max_dry_r2 > PARALLEL_GDI_MIN_DRY_R2
            && (max_dry_r2 - min_dry_r2) > PARALLEL_GDI_MIN_DELTA_R2
            && (has_active_nonlinear || has_active_quantizer || has_active_transport);

    SeriesBoardConstraints {
        lock_g_di_zero: !needs_parallel_gdi,
        lock_dynamics_dormant: !has_active_dynamics,
        needs_parallel_gdi,
        has_active_dynamics,
        has_active_quantizer,
        has_active_transport,
    }
}

#[cfg(test)]
mod tests {
    use core::f64::consts::{PI, TAU};

    use super::*;

    fn make_dynamic_burst_stimulus(sr: f64, n: usize) -> Vec<f64> {
        let mut out = vec![0.0_f64; n];
        for (i, dst) in out.iter_mut().enumerate() {
            let t = (i as f64) / sr;
            let env = match (i / 2_048) % 4 {
                0 => 0.06,
                1 => 0.78,
                2 => 0.25,
                _ => 0.90 * (-((i % 2_048) as f64) / 700.0).exp() + 0.04,
            };
            *dst = env
                * (0.45 * (TAU * 185.0 * t).sin()
                    + 0.30 * (TAU * 680.0 * t).cos()
                    + 0.20 * (TAU * 2_150.0 * t).sin());
        }
        out
    }

    #[test]
    fn test_series_board_constraints_separates_static_gate_env_svf_and_parallel_mix() {
        let sr = 48_000.0;
        let n = 16_384;
        let dry = make_dynamic_burst_stimulus(sr, n);
        let meta = AfarsControlMeta {
            num_controls: 2,
            ..AfarsControlMeta::default()
        };

        // 1. Memoryless series cubic overdrive + 1-pole LP voicing switch -> both locked!
        let wet_star: Vec<f64> = dry
            .iter()
            .map(|&x| {
                let d = 0.65 * x;
                0.85 * (d - 0.04 * d * d * d)
            })
            .collect();
        let mut lp = 0.0_f64;
        let wet_sw1: Vec<f64> = wet_star
            .iter()
            .map(|&y| {
                lp = 0.55 * y + 0.45 * lp;
                lp
            })
            .collect();
        let stems_static = [
            AfarsControlStem {
                stem_index: 0,
                is_reference_pivot: true,
                is_sweep: false,
                enabled: true,
                stem_weight: 1.0,
                switch_opts: [0; 16],
                u_norm: [0.0; 16],
                dry_l: &dry,
                dry_r: &dry,
                target_l: &wet_star,
                target_r: &wet_star,
                sweep_windows: &[],
                freeze_hold_window: None,
            },
            AfarsControlStem {
                stem_index: 1,
                is_reference_pivot: false,
                is_sweep: false,
                enabled: true,
                stem_weight: 1.0,
                switch_opts: [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                u_norm: [0.0; 16],
                dry_l: &dry,
                dry_r: &dry,
                target_l: &wet_sw1,
                target_r: &wet_sw1,
                sweep_windows: &[],
                freeze_hold_window: None,
            },
        ];
        let c_static = probe_series_board_constraints(&stems_static, &meta, sr, false, 0);
        assert!(c_static.lock_g_di_zero, "series cubic OD must lock G_di=0");
        assert!(
            c_static.lock_dynamics_dormant,
            "memoryless cubic OD + LP must lock D_c dormant"
        );

        // 2. Downward noise gate (Chain-02 style) -> unlocks D_c!
        let mut env_g = 0.0_f64;
        let wet_gate: Vec<f64> = dry
            .iter()
            .map(|&x| {
                let ax = x.abs();
                let a = if ax > env_g { 0.01 } else { 0.001 };
                env_g += a * (ax - env_g);
                let g = if env_g > 0.12 {
                    1.0
                } else {
                    (env_g / 0.12).powi(3)
                };
                g * (3.0 * x).tanh()
            })
            .collect();
        assert!(
            detect_envelope_memory_dynamics(&dry, &wet_gate, sr),
            "downward noise gate must activate dynamics"
        );

        // 3. Envelope-follower resonant SVF (Chain-06 style) -> unlocks D_c!
        let mut env_f = 0.0_f64;
        let (mut s1, mut s2) = (0.0_f64, 0.0_f64);
        let wet_svf: Vec<f64> = dry
            .iter()
            .map(|&x| {
                let ax = x.abs();
                let a = if ax > env_f { 0.008 } else { 0.0015 };
                env_f += a * (ax - env_f);
                let fc = (280.0 + 3_200.0 * env_f).clamp(100.0, 8_000.0);
                let g = (PI * fc / sr).tan();
                let k = 0.25;
                let a1 = 1.0 / (1.0 + g * (g + k));
                let a2 = g * a1;
                let a3 = g * a2;
                let v3 = x - s2;
                let v1 = a1 * s1 + a2 * v3;
                let v2 = s2 + a2 * s1 + a3 * v3;
                s1 = 2.0 * v1 - s1;
                s2 = 2.0 * v2 - s2;
                v1
            })
            .collect();
        assert!(
            detect_envelope_memory_dynamics(&dry, &wet_svf, sr),
            "envelope resonant SVF must activate dynamics"
        );

        // 4. Parallel ZOH bitcrusher with dry/wet Mix (Chain-18 style) -> unlocks G_di!
        let wet_zoh: Vec<f64> = (0..n).map(|i| dry[(i / 10) * 10]).collect();
        let stems_mix = [
            AfarsControlStem {
                stem_index: 0,
                is_reference_pivot: true,
                is_sweep: false,
                enabled: true,
                stem_weight: 1.0,
                switch_opts: [0; 16],
                u_norm: [0.0; 16],
                dry_l: &dry,
                dry_r: &dry,
                target_l: &dry,
                target_r: &dry,
                sweep_windows: &[],
                freeze_hold_window: None,
            },
            AfarsControlStem {
                stem_index: 1,
                is_reference_pivot: false,
                is_sweep: false,
                enabled: true,
                stem_weight: 1.0,
                switch_opts: [0; 16],
                u_norm: {
                    let mut u = [0.0; 16];
                    u[0] = 1.0;
                    u
                },
                dry_l: &dry,
                dry_r: &dry,
                target_l: &wet_zoh,
                target_r: &wet_zoh,
                sweep_windows: &[],
                freeze_hold_window: None,
            },
        ];
        let c_mix = probe_series_board_constraints(&stems_mix, &meta, sr, false, 0);
        assert!(
            c_mix.needs_parallel_gdi && !c_mix.lock_g_di_zero,
            "parallel ZOH dry/wet Mix must keep G_di unlocked"
        );
    }
}
