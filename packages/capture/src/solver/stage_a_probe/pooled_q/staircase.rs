#![forbid(unsafe_code)]
//! Discrete staircase quantization lattice detectors (`2..16 bits`), pre-core vs. post-core
//! placement disambiguation, and causal FIR / polynomial projection helpers for [`super`].

use core::f64::consts::TAU;

use dnam_train::{solve_uplo_u_cholesky, uplo_u_index, uplo_u_packed_len};

use super::{LIN_FIR_TAPS, MATCH_FIR_TAPS, MAX_STAIRCASE_BITS, MIN_STAIRCASE_BITS};

pub(super) fn detect_direct_output_staircase_lattice(
    y: &[f64],
    y_peak99: f64,
) -> (Option<f64>, f64) {
    let lo = 0.025 * y_peak99;
    let hi = 0.68 * y_peak99;
    let mut interior: Vec<f64> = Vec::with_capacity(y.len().min(4_096));
    for &v in y {
        let av = v.abs();
        if (lo..=hi).contains(&av) {
            interior.push(v);
            if interior.len() == 4_096 {
                break;
            }
        }
    }
    if interior.len() < 128 {
        return (None, 0.0);
    }

    let lattice_coh = |beta: f64| -> (f64, usize) {
        let scale = beta.exp2();
        let (mut sum_c, mut sum_s) = (0.0_f64, 0.0_f64);
        let mut min_cell = i64::MAX;
        let mut max_cell = i64::MIN;
        let mut occupied = [false; 64];
        let mut occ_cnt = 0_usize;
        for &v in &interior {
            let scaled = v * scale;
            let cell = scaled.round() as i64;
            min_cell = min_cell.min(cell);
            max_cell = max_cell.max(cell);
            let slot = (cell.rem_euclid(64)) as usize;
            if !occupied[slot] {
                occupied[slot] = true;
                occ_cnt += 1;
            }
            let (si, co) = (TAU * scaled).sin_cos();
            sum_c += co;
            sum_s += si;
        }
        if max_cell - min_cell < 2 || occ_cnt < 3 {
            return (0.0, 0);
        }
        let coh = (sum_c * sum_c + sum_s * sum_s).sqrt() / (interior.len() as f64);
        (coh, occ_cnt)
    };

    // Scan from coarsest (`2.0` bits) to finest (`16.0` bits); return the smallest `beta`
    // (largest quantization step `2^{-beta}`) achieving strong lattice alignment `C(beta) >= 0.76`.
    let mut idx = 0_usize;
    while idx <= 280 {
        let beta = MIN_STAIRCASE_BITS + (idx as f64) * 0.05;
        let (coh, _) = lattice_coh(beta);
        if coh >= 0.72 {
            let mut best_b = beta;
            let mut best_c = coh;
            for step in -4..=4_i32 {
                let b_try =
                    (beta + (step as f64) * 0.0125).clamp(MIN_STAIRCASE_BITS, MAX_STAIRCASE_BITS);
                let (c_try, _) = lattice_coh(b_try);
                if c_try > best_c {
                    best_c = c_try;
                    best_b = b_try;
                }
            }
            if best_c >= 0.76 {
                return (Some(best_b), best_c);
            }
        }
        idx += 1;
    }
    (None, 0.0)
}

pub(super) fn detect_filtered_staircase_sawtooth(
    u: &[f64],
    y: &[f64],
    y_lin: &[f64],
    zoh_rate_hz: Option<f64>,
    sr: f64,
) -> (Option<f64>, f64) {
    let n = u.len().min(y.len()).min(2_048);
    let s0 = LIN_FIR_TAPS.min(n);
    if n <= s0 + 128 {
        return (None, 0.0);
    }

    // Project `y[..n]` orthogonal to smooth waveshaper polynomial basis `{1, u, y_lin, y_lin^2..y_lin^5}`
    // so smooth analog clippers (`tanh`, asymmetric tube/diode) leave ~0 residual correlation.
    let y_poly_res = project_out_smooth_polynomial(&u[..n], &y_lin[..n], &y[..n], s0);
    let y_pow: f64 = y[s0..n].iter().map(|&v| v * v).sum();
    let res_pow: f64 = y_poly_res[s0..n].iter().map(|&v| v * v).sum();
    if res_pow <= 2.5e-4 * y_pow.max(1.0e-24) {
        return (None, 0.0);
    }

    let u_base = if let Some(fz) = zoh_rate_hz {
        simulate_ideal_zoh(&u[..n], (fz / sr).clamp(1.0e-4, 1.0), 0.0)
    } else {
        u[..n].to_vec()
    };
    let y_base = if let Some(fz) = zoh_rate_hz {
        simulate_ideal_zoh(&y_lin[..n], (fz / sr).clamp(1.0e-4, 1.0), 0.0)
    } else {
        y_lin[..n].to_vec()
    };
    let u_pk = abs_quantile(&u_base[s0..n], 0.98);
    let y_pk = abs_quantile(&y_base[s0..n], 0.98);

    let mut best_beta = 0.0_f64;
    let mut best_r2 = 0.0_f64;
    for idx in 0..=80_usize {
        let beta = 2.0 + (idx as f64) * 0.10;
        let scale = beta.exp2();
        let inv_scale = 1.0 / scale;

        if u_pk * scale >= 1.6 {
            let saw_u: Vec<f64> = u_base
                .iter()
                .map(|&x| (x * scale).round() * inv_scale - x)
                .collect();
            let saw_u_orth = project_out_smooth_polynomial(&u[..n], &y_lin[..n], &saw_u, s0);
            let pred = fit_causal_fir_prediction(&saw_u_orth, &y_poly_res, MATCH_FIR_TAPS);
            let r2 = corr_sq_slice(&y_poly_res[s0..n], &pred[s0..n]);
            if r2 > best_r2 {
                best_r2 = r2;
                best_beta = beta;
            }
        }
        if y_pk * scale >= 1.6 {
            let saw_y: Vec<f64> = y_base
                .iter()
                .map(|&x| (x * scale).round() * inv_scale - x)
                .collect();
            let saw_y_orth = project_out_smooth_polynomial(&u[..n], &y_lin[..n], &saw_y, s0);
            let r2 = corr_sq_slice(&y_poly_res[s0..n], &saw_y_orth[s0..n]);
            if r2 > best_r2 {
                best_r2 = r2;
                best_beta = beta;
            }
        }
    }

    if best_r2 >= 0.28 {
        (Some(best_beta), best_r2.sqrt().clamp(0.4, 1.0))
    } else {
        (None, 0.0)
    }
}

pub(super) fn decide_post_vs_pre_placement(
    signals: (&[f64], &[f64], &[f64]),
    q_cfg: (Option<f64>, Option<f64>, f64),
    raw_metrics: (f64, f64),
) -> bool {
    let (u, y, y_lin) = signals;
    let (zoh_rate_hz, beta_q, sr) = q_cfg;
    let (direct_lattice_coh, held_frac) = raw_metrics;
    let n = u.len().min(y.len()).min(4_096);
    let s0 = LIN_FIR_TAPS.min(n);
    if n <= s0 + 64 {
        return false;
    }
    let rho = zoh_rate_hz.map_or(1.0, |f| (f / sr).clamp(1.0e-4, 1.0));
    let apply_q = |sig: &[f64]| -> Vec<f64> {
        let z = if zoh_rate_hz.is_some() {
            simulate_ideal_zoh(sig, rho, 0.0)
        } else {
            sig.to_vec()
        };
        if let Some(b) = beta_q {
            let sc = b.exp2();
            let inv = 1.0 / sc;
            z.into_iter().map(|x| (x * sc).round() * inv).collect()
        } else {
            z
        }
    };

    let q_u = apply_q(&u[..n]);
    let y_hat_pre = fit_causal_fir_prediction(&q_u, &y[..n], LIN_FIR_TAPS);
    let err_pre: f64 = (s0..n).map(|i| (y[i] - y_hat_pre[i]).powi(2)).sum();

    let q_ylin = apply_q(&y_lin[..n]);
    let (mut dot, mut den) = (0.0_f64, 0.0_f64);
    for i in s0..n {
        dot += y[i] * q_ylin[i];
        den += q_ylin[i] * q_ylin[i];
    }
    let g_post = if den > 1.0e-18 { dot / den } else { 1.0 };
    let err_post: f64 = (s0..n).map(|i| (y[i] - g_post * q_ylin[i]).powi(2)).sum();

    if direct_lattice_coh >= 0.80 || held_frac >= 0.45 {
        err_post < err_pre * 0.92
    } else {
        err_post < err_pre * 0.85
    }
}

pub(super) fn measure_interior_slewing_plateau_fraction(
    u: &[f64],
    y: &[f64],
    y_peak99: f64,
) -> f64 {
    let n = u.len().min(y.len());
    if n < 32 {
        return 0.0;
    }
    let du_rms = ((1..n).map(|i| (u[i] - u[i - 1]).powi(2)).sum::<f64>() / ((n - 1) as f64)).sqrt();
    let min_du = 0.30 * du_rms;
    let lo_y = 0.04 * y_peak99;
    let hi_y = 0.65 * y_peak99;
    let flat_eps = 1.5e-4 * y_peak99;
    let (mut total, mut held) = (0_usize, 0_usize);
    for i in 1..n {
        let ay = y[i].abs();
        if (lo_y..=hi_y).contains(&ay) && (u[i] - u[i - 1]).abs() >= min_du {
            total += 1;
            if (y[i] - y[i - 1]).abs() <= flat_eps {
                held += 1;
            }
        }
    }
    if total >= 64 {
        (held as f64) / (total as f64)
    } else {
        0.0
    }
}

pub(super) fn simulate_ideal_zoh(sig: &[f64], rho: f64, phase0: f64) -> Vec<f64> {
    let mut out = Vec::with_capacity(sig.len());
    let mut held = sig.first().copied().unwrap_or(0.0);
    let mut prev_tick = -1_i64;
    for (t, &x) in sig.iter().enumerate() {
        let tick = (phase0 + (t as f64) * rho).floor() as i64;
        if tick != prev_tick {
            held = x;
            prev_tick = tick;
        }
        out.push(held);
    }
    out
}

pub(super) fn fit_causal_fir_prediction(x: &[f64], y: &[f64], taps: usize) -> Vec<f64> {
    let n = x.len().min(y.len());
    if n <= taps + 8 || taps == 0 {
        return vec![0.0_f64; n];
    }
    let mut gram = vec![0.0_f64; uplo_u_packed_len(taps)];
    let mut rhs = vec![0.0_f64; taps];
    for t in taps..n {
        for col in 0..taps {
            let xc = x[t - col];
            let base = uplo_u_index(0, col);
            for row in 0..=col {
                gram[base + row] += x[t - row] * xc;
            }
            rhs[col] += xc * y[t];
        }
    }
    let Ok(h) = solve_uplo_u_cholesky(&gram, &rhs, 1.0e-6) else {
        return vec![0.0_f64; n];
    };
    let mut pred = vec![0.0_f64; n];
    for t in taps..n {
        let mut s = 0.0_f64;
        for (l, &hl) in h.iter().enumerate() {
            s += hl * x[t - l];
        }
        pred[t] = s;
    }
    pred
}

pub(super) fn project_out_smooth_polynomial(
    u: &[f64],
    y_lin: &[f64],
    target: &[f64],
    s0: usize,
) -> Vec<f64> {
    let n = target.len();
    let yn_scale = 1.0 / abs_quantile(&y_lin[s0..n], 0.98).max(1.0e-9);
    let mut cols: [Vec<f64>; 7] = core::array::from_fn(|_| vec![0.0_f64; n]);
    for t in s0..n {
        let z = (y_lin[t] * yn_scale).clamp(-2.0, 2.0);
        let z2 = z * z;
        cols[0][t] = 1.0;
        cols[1][t] = u[t];
        cols[2][t] = z;
        cols[3][t] = z2;
        cols[4][t] = z2 * z;
        cols[5][t] = z2 * z2;
        cols[6][t] = z2 * z2 * z;
    }
    let mut out = target.to_vec();
    for b in 0..7 {
        for prev in 0..b {
            let den: f64 = (s0..n).map(|t| cols[prev][t] * cols[prev][t]).sum();
            if den > 1.0e-18 {
                let dot: f64 = (s0..n).map(|t| cols[b][t] * cols[prev][t]).sum();
                let g = dot / den;
                for t in s0..n {
                    cols[b][t] -= g * cols[prev][t];
                }
            }
        }
        let den: f64 = (s0..n).map(|t| cols[b][t] * cols[b][t]).sum();
        if den > 1.0e-18 {
            let dot: f64 = (s0..n).map(|t| out[t] * cols[b][t]).sum();
            let g = dot / den;
            for t in s0..n {
                out[t] -= g * cols[b][t];
            }
        }
    }
    out
}

pub(super) fn estimate_bulk_lag(u: &[f64], y: &[f64], max_lag: usize) -> usize {
    let n = u.len().min(y.len()).min(8_192);
    let cap = max_lag.min(n / 4);
    if n <= cap + 64 {
        return 0;
    }
    // Correlate first differences `(du, dy)` and pick the earliest causal onset lag reaching
    // `>= 45%` of peak correlation so an M-sample ZOH boxcar (`[L_phys .. L_phys + M - 1]`) locks
    // onto true causal `L_phys` instead of shifting `y` acausally by `(M - 1) / 2` samples.
    let mut corrs = vec![0.0_f64; cap + 1];
    let mut best_c = 0.0_f64;
    let len = (n - cap).min(4_096);
    for (lag, slot) in corrs.iter_mut().enumerate() {
        let mut dot = 0.0_f64;
        for i in 1..len {
            let du = u[i] - u[i - 1];
            let dy = y[i + lag] - y[i + lag - 1];
            dot += du * dy;
        }
        let c = dot.abs();
        *slot = c;
        best_c = best_c.max(c);
    }
    if best_c <= 1.0e-18 {
        return 0;
    }
    corrs.iter().position(|&c| c >= 0.45 * best_c).unwrap_or(0)
}

pub(super) fn first_diff(sig: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0_f64; sig.len()];
    for i in 1..sig.len() {
        out[i] = sig[i] - sig[i - 1];
    }
    out
}

pub(super) fn second_diff(sig: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0_f64; sig.len()];
    for i in 2..sig.len() {
        out[i] = sig[i] - 2.0 * sig[i - 1] + sig[i - 2];
    }
    out
}

pub(super) fn rms_slice(s: &[f64]) -> f64 {
    if s.is_empty() {
        0.0
    } else {
        (s.iter().map(|&v| v * v).sum::<f64>() / (s.len() as f64)).sqrt()
    }
}

pub(super) fn corr_sq_slice(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    let (mut dot, mut da, mut db) = (0.0_f64, 0.0_f64, 0.0_f64);
    for i in 0..n {
        dot += a[i] * b[i];
        da += a[i] * a[i];
        db += b[i] * b[i];
    }
    if da > 1.0e-20 && db > 1.0e-20 && dot > 0.0 {
        (dot * dot) / (da * db)
    } else {
        0.0
    }
}

pub(super) fn abs_quantile(s: &[f64], q: f64) -> f64 {
    if s.is_empty() {
        return 0.0;
    }
    let mut v: Vec<f64> = s.iter().map(|x| x.abs()).collect();
    v.sort_by(f64::total_cmp);
    let idx = (((v.len() - 1) as f64) * q.clamp(0.0, 1.0)).round() as usize;
    v[idx.min(v.len() - 1)]
}

pub(super) fn median_slice(vals: &mut [f64]) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    vals.sort_by(f64::total_cmp);
    let m = vals.len();
    if m % 2 == 1 {
        vals[m / 2]
    } else {
        0.5 * (vals[m / 2 - 1] + vals[m / 2])
    }
}
