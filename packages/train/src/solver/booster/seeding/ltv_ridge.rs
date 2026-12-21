//! Sub-`0.3 ms` short-time spectral log2-centroid and log2-spread ridge regression seeding
//! causal `L_1..L_3` LTV `TPT-SVF` couplings `(env_w_g, env_w_k, p_w_g)` against `(e_0, p_car)`
//! while strictly preserving `L_0` `env_w_g == 0.0` and `env_w_k == 0.0` (`ADR-0030`,
//! `ref[train.pipeline.backbone-trajectory-opt]`).

use dnam_kernels::{MAX_LTV_OCT_WEIGHT, MAX_LTV_TPT_W_K, SOFT_RECT_EPS};

use crate::linalg::cholesky::solve_uplo_u_cholesky;
use crate::losses::fft::{Radix2FftPlan, build_hann_window};
use crate::solver::model::SonaV5StripF64;
use crate::wide_gram::{uplo_u_index, uplo_u_packed_len};

/// Short-time FFT window length (`256` samples = `5.33 ms` at `48 kHz`) using single-FFT complex
/// packing of real `(dry, wet)` frames for `< 0.3 ms` total extraction.
pub const LTV_RIDGE_FFT_LEN: usize = 256;

/// Maximum evenly spaced analysis frames (`<= 48` frames -> `<= 48` packed `256`-pt FFTs).
pub const LTV_RIDGE_MAX_FRAMES: usize = 48;

/// Minimum linear regression `R^2` required to wake `L_1..L_3` cutoff modulation (`env_w_g`, `p_w_g`).
pub const LTV_RIDGE_MIN_R2: f64 = 0.25;

/// Minimum predicted octave excursion (`>= 0.15` oct) required to wake `env_w_g` or `p_w_g`.
pub const LTV_RIDGE_MIN_EXCURSION_OCT: f64 = 0.15;

/// Minimum spread regression `R^2` required to wake passive damping `env_w_k >= 0`.
pub const LTV_RIDGE_MIN_SPREAD_R2: f64 = 0.35;

/// Minimum spectral log2-spread excursion (`>= 0.08` oct) required to wake passive damping `env_w_k >= 0`.
pub const LTV_RIDGE_MIN_SPREAD_EXCURSION_OCT: f64 = 0.08;

/// Mild non-collinear lane stagger multipliers across lanes `0..4` of `L_1..L_3`.
const LTV_LANE_STAGGER: [f64; 4] = [0.85, 1.0, 1.15, 0.70];

const _: () = {
    assert!(LTV_RIDGE_FFT_LEN.is_power_of_two() && LTV_RIDGE_FFT_LEN >= 128);
    assert!(LTV_RIDGE_MAX_FRAMES >= 16 && LTV_RIDGE_MAX_FRAMES <= 64);
    assert!(LTV_RIDGE_MIN_R2 > 0.1 && LTV_RIDGE_MIN_R2 < 0.9);
    assert!(LTV_RIDGE_MIN_EXCURSION_OCT > 0.05 && LTV_RIDGE_MIN_EXCURSION_OCT < 1.0);
};

/// Configuration for `< 0.3 ms` `L_1..L_3` short-time log-centroid ridge regression.
#[derive(Clone, Copy, Debug)]
pub struct LtvCentroidRidgeConfig {
    /// Audio sample rate in Hz (`48_000.0` canonical).
    pub sample_rate_hz: f64,
    /// Leading warmup samples excluded from frame placement (`64` default).
    pub warmup_frames: usize,
    /// Relative diagonal ridge on the `<= 3x3` `uplo='U'` Cholesky Gram (`1e-3` default).
    pub ridge_rel: f64,
    /// Fallback asymmetric envelope attack time constant (s) when `env_e0` is `None`.
    pub default_env_tau_atk_s: f64,
    /// Fallback asymmetric envelope release time constant (s) when `env_e0` is `None`.
    pub default_env_tau_rel_s: f64,
}

impl Default for LtvCentroidRidgeConfig {
    fn default() -> Self {
        Self {
            sample_rate_hz: 48_000.0,
            warmup_frames: 64,
            ridge_rel: 1.0e-3,
            default_env_tau_atk_s: 5.0e-3,
            default_env_tau_rel_s: 120.0e-3,
        }
    }
}

/// Recovered causal `L_1..L_3` LTV modulation slopes and identifiability diagnostics.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LtvCentroidRidgeResult {
    /// Regressed envelope-to-log2-cutoff weight `env_w_g` (`oct / env_unit`).
    pub env_w_g: f64,
    /// Regressed envelope-to-damping weight `env_w_k >= 0` (`k_unit / env_unit`).
    pub env_w_k: f64,
    /// Regressed carrier-to-log2-cutoff weight `p_w_g` (`oct / carrier_unit`).
    pub p_w_g: f64,
    /// Mean transfer-normalized spectral log2-centroid (`log2(Hz)`).
    pub mean_log2_fc_hz: f64,
    /// Coefficient of determination `R^2` of the centroid regression `[1, e_0, p_car]`.
    pub r2_centroid: f64,
    /// Coefficient of determination `R^2` of the spectral spread regression `[1, e_0]`.
    pub r2_spread: f64,
    /// Predicted centroid excursion attributable to `e_0` (`|env_w_g| * span(e_0)` in octaves).
    pub excursion_oct_env: f64,
    /// Predicted centroid excursion attributable to `p_car` (`|p_w_g| * span(p_car)` in octaves).
    pub excursion_oct_car: f64,
    /// `true` when `env_w_g` passed `R^2` and octave-excursion gates.
    pub active_env_g: bool,
    /// `true` when `env_w_k` passed spread `R^2` and excursion gates.
    pub active_env_k: bool,
    /// `true` when `p_w_g` passed `R^2` and octave-excursion gates.
    pub active_p_g: bool,
    /// Number of active non-silent STFT frames included in the ridge solve.
    pub frames_used: usize,
}

#[inline]
fn soft_rect_val(x: f64) -> f64 {
    let eps = f64::from(SOFT_RECT_EPS);
    let two_eps = 2.0 * eps;
    if x <= 0.0 || !x.is_finite() {
        return 0.0;
    }
    if x >= two_eps {
        return x - eps;
    }
    let t = x / two_eps;
    let t2 = t * t;
    eps * (t2 * t) * (2.0 - t)
}

fn trace_fallback_asym_env_at_windows(
    dry: &[f64],
    sr: f64,
    tau_atk_s: f64,
    tau_rel_s: f64,
    win_starts: &[usize],
) -> Vec<f64> {
    let a_atk = (-1.0 / (tau_atk_s.max(1.0e-5) * sr))
        .exp()
        .clamp(0.0, 0.999_999_5);
    let a_rel = (-1.0 / (tau_rel_s.max(tau_atk_s.max(1.0e-5)) * sr))
        .exp()
        .clamp(a_atk, 0.999_999_5);
    let one_m_rel = 1.0 - a_rel;
    let da = (a_rel - a_atk).max(0.0);

    let mut env = 0.0_f64;
    let mut vals = vec![0.0_f64; win_starts.len()];
    let mut w_idx = 0_usize;
    let last_end = win_starts
        .last()
        .map_or(0, |&s| (s + LTV_RIDGE_FFT_LEN).min(dry.len()));
    let inv_len = 1.0 / (LTV_RIDGE_FFT_LEN as f64);

    for (t, &x) in dry.iter().enumerate().take(last_end) {
        let drive = soft_rect_val(x) + soft_rect_val(-x);
        let e_lin = a_rel * env + one_m_rel * drive;
        env = if da > 0.0 {
            e_lin + da * soft_rect_val(drive - env)
        } else {
            e_lin
        };
        while w_idx < win_starts.len() && t >= win_starts[w_idx] + LTV_RIDGE_FFT_LEN {
            w_idx += 1;
        }
        let mut j = w_idx;
        while j < win_starts.len() && t >= win_starts[j] {
            vals[j] += env * inv_len;
            j += 1;
        }
    }
    vals
}

fn span_of(xs: &[f64]) -> f64 {
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for &x in xs {
        lo = lo.min(x);
        hi = hi.max(x);
    }
    if hi > lo { hi - lo } else { 0.0 }
}

fn r2_of_preds(y: &[f64], preds: &[f64]) -> f64 {
    let n = y.len().min(preds.len());
    if n < 2 {
        return 0.0;
    }
    let mean = y[..n].iter().sum::<f64>() / (n as f64);
    let mut ss_tot = 0.0_f64;
    let mut ss_res = 0.0_f64;
    for i in 0..n {
        let dt = y[i] - mean;
        let dr = y[i] - preds[i];
        ss_tot += dt * dt;
        ss_res += dr * dr;
    }
    if ss_tot <= 1.0e-18 {
        0.0
    } else {
        (1.0 - ss_res / ss_tot).clamp(0.0, 1.0)
    }
}

/// Estimates `L_1..L_3` causal LTV couplings `(env_w_g, env_w_k, p_w_g)` via `< 0.3 ms`
/// short-time transfer-normalized spectral log2-centroid and log2-spread ridge regression
/// against `(e_0, p_car)`.
#[must_use]
pub fn estimate_ltv_centroid_ridge(
    dry: &[f64],
    wet: &[f64],
    env_e0: Option<&[f64]>,
    p_car: Option<&[f64]>,
    cfg: &LtvCentroidRidgeConfig,
) -> LtvCentroidRidgeResult {
    let n = dry.len().min(wet.len());
    let w0 = cfg.warmup_frames.min(n);
    if n.saturating_sub(w0) < LTV_RIDGE_FFT_LEN + 64 {
        return LtvCentroidRidgeResult::default();
    }
    let Ok(plan) = Radix2FftPlan::new(LTV_RIDGE_FFT_LEN) else {
        return LtvCentroidRidgeResult::default();
    };
    let sr = cfg.sample_rate_hz.max(8_000.0);
    let (hann, _) = build_hann_window(LTV_RIDGE_FFT_LEN);
    let max_start = n - LTV_RIDGE_FFT_LEN;
    let avail = max_start.saturating_sub(w0);
    let n_frames = (avail / (LTV_RIDGE_FFT_LEN / 2) + 1).clamp(1, LTV_RIDGE_MAX_FRAMES);
    if n_frames < 6 {
        return LtvCentroidRidgeResult::default();
    }

    let mut win_starts = Vec::with_capacity(n_frames);
    for m in 0..n_frames {
        let st = if n_frames > 1 {
            w0 + (m * avail) / (n_frames - 1)
        } else {
            w0
        };
        win_starts.push(st);
    }

    let env_vals: Vec<f64> = if let Some(e) = env_e0 {
        let inv_len = 1.0 / (LTV_RIDGE_FFT_LEN as f64);
        win_starts
            .iter()
            .map(|&st| {
                let end = (st + LTV_RIDGE_FFT_LEN).min(e.len());
                if end > st {
                    e[st..end].iter().sum::<f64>() / ((end - st) as f64)
                } else {
                    0.0 * inv_len
                }
            })
            .collect()
    } else {
        trace_fallback_asym_env_at_windows(
            &dry[..n],
            sr,
            cfg.default_env_tau_atk_s,
            cfg.default_env_tau_rel_s,
            &win_starts,
        )
    };

    let car_vals: Vec<f64> = if let Some(p) = p_car {
        win_starts
            .iter()
            .map(|&st| {
                let end = (st + LTV_RIDGE_FFT_LEN).min(p.len());
                if end > st {
                    p[st..end].iter().sum::<f64>() / ((end - st) as f64)
                } else {
                    0.0
                }
            })
            .collect()
    } else {
        vec![0.0; n_frames]
    };

    // Map FFT bins in `[max(40 Hz, df), min(16 kHz, 0.42 sr)]` onto 12 uniform log2-frequency bands
    // so every octave gets equal measure and single-bin `1/px[k]` ratio noise never biases clipped
    // broadband signals.
    const NUM_LOG_BANDS: usize = 12;
    struct FrameBandSample {
        dry_e: f64,
        wet_e: f64,
        b_px: [f64; NUM_LOG_BANDS],
        b_py: [f64; NUM_LOG_BANDS],
        env: f64,
        car: f64,
    }
    let half = LTV_RIDGE_FFT_LEN / 2;
    let df = sr / (LTV_RIDGE_FFT_LEN as f64);
    let f_lo = 40.0_f64.max(df);
    let f_hi = 16_000.0_f64.min(0.42 * sr).max(f_lo * 2.0);
    let nu_lo = f_lo.log2();
    let nu_hi = f_hi.log2();
    let d_nu = (nu_hi - nu_lo) / (NUM_LOG_BANDS as f64);
    let mut band_centers = [0.0_f64; NUM_LOG_BANDS];
    for (b, slot) in band_centers.iter_mut().enumerate() {
        *slot = nu_lo + ((b as f64) + 0.5) * d_nu;
    }
    let mut bin_to_band = [usize::MAX; LTV_RIDGE_FFT_LEN / 2];
    let mut band_bin_cnt = [0_usize; NUM_LOG_BANDS];
    for k in 1..half {
        let f = (k as f64) * df;
        if f >= f_lo && f <= f_hi {
            let b = (((f.log2() - nu_lo) / d_nu).floor() as usize).min(NUM_LOG_BANDS - 1);
            bin_to_band[k] = b;
            band_bin_cnt[b] += 1;
        }
    }

    let mut re = [0.0_f64; LTV_RIDGE_FFT_LEN];
    let mut im = [0.0_f64; LTV_RIDGE_FFT_LEN];
    let mut frame_bands: Vec<FrameBandSample> = Vec::with_capacity(n_frames);
    let mut max_dry_e = 0.0_f64;
    let mut max_wet_e = 0.0_f64;

    for m in 0..n_frames {
        let st = win_starts[m];
        let mut d_mean = 0.0_f64;
        let mut w_mean = 0.0_f64;
        for i in 0..LTV_RIDGE_FFT_LEN {
            d_mean += dry[st + i];
            w_mean += wet[st + i];
        }
        let inv_n = 1.0 / (LTV_RIDGE_FFT_LEN as f64);
        d_mean *= inv_n;
        w_mean *= inv_n;

        let mut dry_e = 0.0_f64;
        let mut wet_e = 0.0_f64;
        for i in 0..LTV_RIDGE_FFT_LEN {
            let d = dry[st + i] - d_mean;
            let w = wet[st + i] - w_mean;
            dry_e += d * d;
            wet_e += w * w;
            let hw = hann[i];
            re[i] = d * hw;
            im[i] = w * hw;
        }
        max_dry_e = max_dry_e.max(dry_e);
        max_wet_e = max_wet_e.max(wet_e);
        if dry_e <= 1.0e-18 || wet_e <= 1.0e-18 {
            continue;
        }
        plan.fft_in_place(&mut re, &mut im);

        let mut b_px = [0.0_f64; NUM_LOG_BANDS];
        let mut b_py = [0.0_f64; NUM_LOG_BANDS];
        for k in 1..half {
            let b = bin_to_band[k];
            if b == usize::MAX {
                continue;
            }
            let km = LTV_RIDGE_FFT_LEN - k;
            let xr = 0.5 * (re[k] + re[km]);
            let xi = 0.5 * (im[k] - im[km]);
            let yr = 0.5 * (im[k] + im[km]);
            let yi = 0.5 * (re[km] - re[k]);
            b_px[b] += xr * xr + xi * xi;
            b_py[b] += yr * yr + yi * yi;
        }
        for b in 0..NUM_LOG_BANDS {
            if band_bin_cnt[b] > 0 {
                let inv_cnt = 1.0 / (band_bin_cnt[b] as f64);
                b_px[b] *= inv_cnt;
                b_py[b] *= inv_cnt;
            }
        }
        frame_bands.push(FrameBandSample {
            dry_e,
            wet_e,
            b_px,
            b_py,
            env: env_vals[m],
            car: car_vals[m],
        });
    }

    let dry_floor = max_dry_e * 1.0e-6;
    let wet_floor = max_wet_e * 1.0e-8;
    let active_frames: Vec<FrameBandSample> = frame_bands
        .into_iter()
        .filter(|s| s.dry_e >= dry_floor && s.wet_e >= wet_floor)
        .collect();
    let m_act = active_frames.len();
    if m_act < 6 {
        return LtvCentroidRidgeResult {
            frames_used: m_act,
            ..LtvCentroidRidgeResult::default()
        };
    }

    // Time-averaged normalized dry PSD across active frames avoids per-frame `1/px` variance blow-up.
    let mut dry_psd_avg = [0.0_f64; NUM_LOG_BANDS];
    for s in &active_frames {
        let inv_de = 1.0 / s.dry_e.max(1.0e-18);
        for b in 0..NUM_LOG_BANDS {
            dry_psd_avg[b] += s.b_px[b] * inv_de;
        }
    }
    let mut max_dry_psd = 0.0_f64;
    for b in 0..NUM_LOG_BANDS {
        dry_psd_avg[b] /= m_act as f64;
        if band_bin_cnt[b] > 0 {
            max_dry_psd = max_dry_psd.max(dry_psd_avg[b]);
        }
    }
    let psd_thr = (max_dry_psd * 1.0e-3).max(1.0e-18);
    let psd_floor = (max_dry_psd * 5.0e-2).max(1.0e-18);

    let mut mus = Vec::with_capacity(m_act);
    let mut sigmas = Vec::with_capacity(m_act);
    let mut es = Vec::with_capacity(m_act);
    let mut ps = Vec::with_capacity(m_act);
    let mut mean_wet_mu = 0.0_f64;
    for s in &active_frames {
        let inv_de = 1.0 / s.dry_e.max(1.0e-18);
        let inv_we = 1.0 / s.wet_e.max(1.0e-18);
        let mut w_wet_sum = 0.0_f64;
        let mut mu_wet_num = 0.0_f64;
        let mut w_dry_sum = 0.0_f64;
        let mut mu_dry_num = 0.0_f64;
        let mut w_wet = [0.0_f64; NUM_LOG_BANDS];
        for b in 0..NUM_LOG_BANDS {
            if band_bin_cnt[b] == 0 || dry_psd_avg[b] < psd_thr {
                continue;
            }
            let denom = dry_psd_avg[b] + psd_floor;
            let ww = (s.b_py[b] * inv_we) / denom;
            let wd = (s.b_px[b] * inv_de) / denom;
            w_wet[b] = ww;
            w_wet_sum += ww;
            mu_wet_num += ww * band_centers[b];
            w_dry_sum += wd;
            mu_dry_num += wd * band_centers[b];
        }
        if w_wet_sum <= 1.0e-18 || w_dry_sum <= 1.0e-18 {
            continue;
        }
        let mu_w = mu_wet_num / w_wet_sum;
        let mu_d = mu_dry_num / w_dry_sum;
        let mut var_w = 0.0_f64;
        for b in 0..NUM_LOG_BANDS {
            if w_wet[b] > 0.0 {
                let d = band_centers[b] - mu_w;
                var_w += w_wet[b] * d * d;
            }
        }
        mean_wet_mu += mu_w;
        mus.push(mu_w - mu_d);
        sigmas.push((var_w / w_wet_sum).max(0.0).sqrt());
        es.push(s.env);
        ps.push(s.car);
    }
    let m_act = mus.len();
    if m_act < 6 {
        return LtvCentroidRidgeResult {
            frames_used: m_act,
            ..LtvCentroidRidgeResult::default()
        };
    }

    let mean_mu = mean_wet_mu / (m_act as f64);
    let e_span = span_of(&es);
    let p_span = span_of(&ps);
    let has_e = e_span > 1.0e-3;
    let has_p = p_car.is_some() && p_span > 1.0e-3;
    if !has_e && !has_p {
        return LtvCentroidRidgeResult {
            mean_log2_fc_hz: mean_mu,
            frames_used: m_act,
            ..LtvCentroidRidgeResult::default()
        };
    }

    // Solve regularized `uplo='U'` Cholesky for centroid `mu_m ~ b0 + w_g * e_m + w_p * p_m`.
    let dim = 1 + usize::from(has_e) + usize::from(has_p);
    let mut gram = vec![0.0_f64; uplo_u_packed_len(dim)];
    let mut rhs = vec![0.0_f64; dim];
    let e_mean = es.iter().sum::<f64>() / (m_act as f64);
    let p_mean = ps.iter().sum::<f64>() / (m_act as f64);
    for i in 0..m_act {
        let mut row = [0.0_f64; 3];
        row[0] = 1.0;
        let mut idx = 1;
        if has_e {
            row[idx] = es[i] - e_mean;
            idx += 1;
        }
        if has_p {
            row[idx] = ps[i] - p_mean;
        }
        let y = mus[i];
        for c in 0..dim {
            rhs[c] += row[c] * y;
            let off = uplo_u_index(0, c);
            for r in 0..=c {
                gram[off + r] += row[r] * row[c];
            }
        }
    }
    let mut dmax = 0.0_f64;
    for c in 1..dim {
        dmax = dmax.max(gram[uplo_u_index(c, c)]);
    }
    let ridge = (dmax * cfg.ridge_rel.clamp(1.0e-8, 1.0e-1)).max(1.0e-10);
    for c in 1..dim {
        gram[uplo_u_index(c, c)] += ridge;
    }
    let Ok(sol) = solve_uplo_u_cholesky(&gram, &rhs, 1.0e-12) else {
        return LtvCentroidRidgeResult {
            mean_log2_fc_hz: mean_mu,
            frames_used: m_act,
            ..LtvCentroidRidgeResult::default()
        };
    };

    let b0 = sol[0];
    let raw_wg = if has_e { sol[1] } else { 0.0 };
    let raw_wp = if has_p {
        sol[1 + usize::from(has_e)]
    } else {
        0.0
    };
    let preds: Vec<f64> = (0..m_act)
        .map(|i| b0 + raw_wg * (es[i] - e_mean) + raw_wp * (ps[i] - p_mean))
        .collect();
    let r2_centroid = r2_of_preds(&mus, &preds);
    let max_wg = f64::from(MAX_LTV_OCT_WEIGHT);
    let wg_clamped = raw_wg.clamp(-max_wg, max_wg);
    let wp_clamped = raw_wp.clamp(-max_wg, max_wg);
    let exc_env = (wg_clamped * e_span).abs();
    let exc_car = (wp_clamped * p_span).abs();
    let active_env_g =
        has_e && r2_centroid >= LTV_RIDGE_MIN_R2 && exc_env >= LTV_RIDGE_MIN_EXCURSION_OCT;
    let active_p_g =
        has_p && r2_centroid >= LTV_RIDGE_MIN_R2 && exc_car >= LTV_RIDGE_MIN_EXCURSION_OCT;

    // Solve 2x2 ridge for spectral spread `sigma_m ~ c0 + w_s * e_m` -> passive `env_w_k >= 0`.
    let mut env_w_k = 0.0_f64;
    let mut r2_spread = 0.0_f64;
    let mut active_env_k = false;
    if has_e {
        let mut s_ee = 0.0_f64;
        let mut s_es = 0.0_f64;
        let s_mean = sigmas.iter().sum::<f64>() / (m_act as f64);
        for i in 0..m_act {
            let de = es[i] - e_mean;
            s_ee += de * de;
            s_es += de * (sigmas[i] - s_mean);
        }
        let w_sigma = s_es / (s_ee + (s_ee * cfg.ridge_rel).max(1.0e-10));
        let sp_preds: Vec<f64> = (0..m_act)
            .map(|i| s_mean + w_sigma * (es[i] - e_mean))
            .collect();
        r2_spread = r2_of_preds(&sigmas, &sp_preds);
        let spread_exc = w_sigma * e_span;
        if r2_spread >= LTV_RIDGE_MIN_SPREAD_R2
            && spread_exc >= LTV_RIDGE_MIN_SPREAD_EXCURSION_OCT
            && w_sigma > 0.0
        {
            env_w_k = (2.0 * w_sigma).clamp(0.0, f64::from(MAX_LTV_TPT_W_K));
            active_env_k = env_w_k > 0.0;
        }
    }

    LtvCentroidRidgeResult {
        env_w_g: if active_env_g { wg_clamped } else { 0.0 },
        env_w_k,
        p_w_g: if active_p_g { wp_clamped } else { 0.0 },
        mean_log2_fc_hz: mean_mu,
        r2_centroid,
        r2_spread,
        excursion_oct_env: exc_env,
        excursion_oct_car: exc_car,
        active_env_g,
        active_env_k,
        active_p_g,
        frames_used: m_act,
    }
}

/// Seeds `strip.stages_l[1..4]` causal LTV couplings `(env_w_g, env_w_k, p_w_g)` via
/// [`estimate_ltv_centroid_ridge`] while strictly preserving `L_0` `env_w_g == 0.0` and
/// `env_w_k == 0.0`.
pub fn seed_strip_ltv_centroid_ridge(
    strip: &mut SonaV5StripF64,
    dry: &[f64],
    wet: &[f64],
    env_e0: Option<&[f64]>,
    p_car: Option<&[f64]>,
    cfg: &LtvCentroidRidgeConfig,
) -> LtvCentroidRidgeResult {
    strip.stages_l[0].env_w_g = [0.0; 4];
    strip.stages_l[0].env_w_k = [0.0; 4];
    let res = estimate_ltv_centroid_ridge(dry, wet, env_e0, p_car, cfg);
    let max_wg = f64::from(MAX_LTV_OCT_WEIGHT);
    let max_wk = f64::from(MAX_LTV_TPT_W_K);
    for stage in 1..4 {
        for (l, &stag) in LTV_LANE_STAGGER.iter().enumerate() {
            if res.active_env_g {
                strip.stages_l[stage].env_w_g[l] = (res.env_w_g * stag).clamp(-max_wg, max_wg);
            }
            if res.active_env_k {
                strip.stages_l[stage].env_w_k[l] = (res.env_w_k * stag).clamp(0.0, max_wk);
            }
            if res.active_p_g {
                strip.stages_l[stage].p_w_g[l] = (res.p_w_g * stag).clamp(-max_wg, max_wg);
            }
        }
    }
    res
}

#[cfg(test)]
mod tests {
    use core::f64::consts::{PI, TAU};

    use super::*;

    fn broadband_burst_dry(n: usize, sr: f64) -> Vec<f64> {
        let mut rng = 0x9E37_79B9_7F4A_7C15_u64;
        (0..n)
            .map(|i| {
                rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                let noise = (((rng >> 32) as f64) / ((1_u64 << 31) as f64) - 1.0) * 0.8;
                let env_mod = 0.15 + 0.85 * (0.5 - 0.5 * (TAU * 3.0 * (i as f64) / sr).cos());
                noise * env_mod
            })
            .collect()
    }

    struct LtvBpSpec {
        fc_base: f64,
        k_base: f64,
        w_g: f64,
        w_k: f64,
        w_p: f64,
    }

    fn apply_ltv_bp_svf(
        dry: &[f64],
        spec: LtvBpSpec,
        env: &[f64],
        car: &[f64],
        sr: f64,
    ) -> Vec<f64> {
        let (mut s1, mut s2) = (0.0_f64, 0.0_f64);
        let mut out = vec![0.0_f64; dry.len()];
        for i in 0..dry.len() {
            let fc = (spec.fc_base * 2.0_f64.powf(spec.w_g * env[i] + spec.w_p * car[i]))
                .clamp(60.0, 0.42 * sr);
            let k = (spec.k_base + spec.w_k * env[i].max(0.0)).clamp(0.05, 4.0);
            let g = (PI * fc / sr).tan();
            let a1 = 1.0 / (1.0 + g * (g + k));
            let a2 = g * a1;
            let a3 = g * a2;
            let v3 = dry[i] - s2;
            let v1 = a1 * s1 + a2 * v3;
            let v2 = s2 + a2 * s1 + a3 * v3;
            s1 = 2.0 * v1 - s1;
            s2 = 2.0 * v2 - s2;
            out[i] = v1;
        }
        out
    }

    #[test]
    fn test_ltv_centroid_ridge_recovers_autowah_lfo_and_rejects_static_filters() {
        let sr = 48_000.0;
        let n = 16_384_usize;
        let dry = broadband_burst_dry(n, sr);
        let a_atk = (-1.0 / (5.0e-3 * sr)).exp();
        let a_rel = (-1.0 / (120.0e-3 * sr)).exp();
        let mut e = 0.0_f64;
        let env: Vec<f64> = dry
            .iter()
            .map(|&x| {
                let d = soft_rect_val(x) + soft_rect_val(-x);
                e = a_rel * e + (1.0 - a_rel) * d + (a_rel - a_atk) * soft_rect_val(d - e);
                e
            })
            .collect();
        let car: Vec<f64> = (0..n)
            .map(|i| (TAU * 5.0 * (i as f64) / sr).sin())
            .collect();
        let zero = vec![0.0_f64; n];

        // 1. Auto-wah envelope filter (`w_g = +4.0` oct/env) + LFO phaser (`w_p = +1.2` oct/car).
        let wet_both = apply_ltv_bp_svf(
            &dry,
            LtvBpSpec {
                fc_base: 500.0,
                k_base: 0.35,
                w_g: 4.0,
                w_k: 0.0,
                w_p: 1.2,
            },
            &env,
            &car,
            sr,
        );
        let cfg = LtvCentroidRidgeConfig {
            sample_rate_hz: sr,
            ..LtvCentroidRidgeConfig::default()
        };
        let mut strip = SonaV5StripF64::identity();
        strip.stages_l[0].env_w_g = [9.0; 4];
        strip.stages_l[0].env_w_k = [9.0; 4];
        let res = seed_strip_ltv_centroid_ridge(
            &mut strip,
            &dry,
            &wet_both,
            Some(&env),
            Some(&car),
            &cfg,
        );
        assert!(res.active_env_g && res.active_p_g, "res={res:?}");
        assert!(res.env_w_g > 1.5 && res.p_w_g > 0.5, "res={res:?}");
        assert_eq!(strip.stages_l[0].env_w_g, [0.0; 4]);
        assert_eq!(strip.stages_l[0].env_w_k, [0.0; 4]);
        assert!(strip.stages_l[1].env_w_g[1] > 1.5 && strip.stages_l[1].p_w_g[1] > 0.5);

        // 2. Envelope-damped resonant filter (`w_k = +6.0`, fixed `fc`) wakes `env_w_k > 0`.
        let wet_damp = apply_ltv_bp_svf(
            &dry,
            LtvBpSpec {
                fc_base: 1_400.0,
                k_base: 0.08,
                w_g: 0.0,
                w_k: 6.0,
                w_p: 0.0,
            },
            &env,
            &zero,
            sr,
        );
        let res_damp = estimate_ltv_centroid_ridge(&dry, &wet_damp, None, None, &cfg);
        assert!(
            res_damp.active_env_k && res_damp.env_w_k > 0.5,
            "expected env_w_k > 0.5, got {res_damp:?}"
        );

        // 3. Static LTI bandpass filter and static memoryless clipper yield 0 false positives.
        let wet_static = apply_ltv_bp_svf(
            &dry,
            LtvBpSpec {
                fc_base: 900.0,
                k_base: 0.4,
                w_g: 0.0,
                w_k: 0.0,
                w_p: 0.0,
            },
            &zero,
            &zero,
            sr,
        );
        let res_lti = estimate_ltv_centroid_ridge(&dry, &wet_static, Some(&env), Some(&car), &cfg);
        assert!(
            !res_lti.active_env_g && !res_lti.active_p_g && !res_lti.active_env_k,
            "static LTI false positive: {res_lti:?}"
        );
        let wet_clip: Vec<f64> = dry.iter().map(|&x| (3.0 * x).tanh()).collect();
        let res_clip = estimate_ltv_centroid_ridge(&dry, &wet_clip, Some(&env), Some(&car), &cfg);
        assert!(
            !res_clip.active_env_g && !res_clip.active_p_g,
            "static clipper false positive: {res_clip:?}"
        );

        // Degenerate short buffer returns default cleanly.
        assert_eq!(
            estimate_ltv_centroid_ridge(&dry[..32], &dry[..32], None, None, &cfg).frames_used,
            0
        );
    }
}
