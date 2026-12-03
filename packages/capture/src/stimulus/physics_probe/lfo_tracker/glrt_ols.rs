#![forbid(unsafe_code)]
//! Exact Joint Multi-Tone OLS (`solve_ols`), `[0.15, 20.0] Hz` GLRT periodogram with golden-section
//! continuous refinement, BIC/MDL greedy peeling (`alpha <= 1e-5`), post-peel residual SNR
//! evaluation, and Rayleigh/wing suppression (`lfo_tracker::glrt_ols`).

use core::f64::consts::{LN_2, SQRT_2, TAU};

use super::observables::{SR_DECIM_HZ, StreamKind};

pub(super) const LFO_SEARCH_LO_HZ: f64 = 0.15;
pub(super) const LFO_SEARCH_HI_HZ: f64 = 20.0;
const LFO_SCAN_STEP_HZ: f64 = 0.05;
const GLRT_FAMILY_ALPHA: f64 = 1.0e-5;
const N_EFF_TRIALS: f64 = 450.0;
const BIC_SINUSOID_PENALTY_DOF: f64 = 3.0;
const MAX_PEEL_PER_STREAM: usize = 6;
const MAX_WING_ABSORB: usize = 2;
const RAYLEIGH_SPLIT_HZ: f64 = 0.25;
const WING_SPAN_HZ: f64 = 0.65;
const WING_AMP_RATIO: f64 = 0.85;
const RIDGE_LAMBDA_PER_SAMPLE: f64 = 1.0e-9;

const fn const_ln(x: f64) -> f64 {
    if x <= 0.0 {
        return f64::NAN;
    }
    let mut y = x;
    let mut k = 0_i32;
    while y >= 2.0 {
        y *= 0.5;
        k += 1;
    }
    while y < 1.0 {
        y *= 2.0;
        k -= 1;
    }
    let z = (y - 1.0) / (y + 1.0);
    let z2 = z * z;
    let mut term = z;
    let mut sum = 0.0_f64;
    let mut m = 1_usize;
    while m <= 25 {
        sum += term / (m as f64);
        term *= z2;
        m += 2;
    }
    2.0 * sum + (k as f64) * LN_2
}

/// Exact critical GLRT ratio `ln(N_eff / alpha) / ln(2) ≈ 25.429` controlling family-wise `alpha <= 1e-5`.
pub(super) const GLRT_SNR_CRIT: f64 = const_ln(N_EFF_TRIALS / GLRT_FAMILY_ALPHA) / LN_2;

const _: () = assert!(
    LFO_SEARCH_LO_HZ == 0.15
        && LFO_SEARCH_HI_HZ == 20.0
        && LFO_SCAN_STEP_HZ == 0.05
        && GLRT_FAMILY_ALPHA == 1.0e-5
        && N_EFF_TRIALS == 450.0
        && GLRT_SNR_CRIT > 25.40
        && GLRT_SNR_CRIT < 25.46
        && BIC_SINUSOID_PENALTY_DOF == 3.0
        && RAYLEIGH_SPLIT_HZ == 0.25
        && WING_SPAN_HZ == 0.65
        && WING_AMP_RATIO == 0.85
);

#[derive(Clone, Debug)]
pub(super) struct StreamPeak {
    pub freq_hz: f64,
    pub snr: f64,
    pub stream_idx: usize,
    pub stream_kind: StreamKind,
}

#[derive(Clone, Debug)]
pub(super) struct OlsSolution {
    pub amps: Vec<f64>,
    pub residual: Vec<f64>,
    pub rss: f64,
}

#[inline]
fn dirichlet_cs(theta: f64, n: usize) -> (f64, f64) {
    let nf = n as f64;
    let half_sin = (0.5 * theta).sin();
    if half_sin.abs() < 1.0e-14 {
        return (nf, 0.5 * nf * (nf - 1.0) * theta);
    }
    let amp = (0.5 * theta * nf).sin() / half_sin;
    let (sn, cs) = (0.5 * theta * (nf - 1.0)).sin_cos();
    (amp * cs, amp * sn)
}

fn solve_cholesky(dim: usize, a: &mut [f64], rhs: &mut [f64]) -> bool {
    for i in 0..dim {
        for j in 0..=i {
            let mut sum = a[i * dim + j];
            for k in 0..j {
                sum -= a[i * dim + k] * a[j * dim + k];
            }
            if i == j {
                if !sum.is_finite() || sum <= 1.0e-18 {
                    return false;
                }
                a[i * dim + j] = sum.sqrt();
            } else {
                a[i * dim + j] = sum / a[j * dim + j];
            }
        }
    }
    for i in 0..dim {
        let mut sum = rhs[i];
        for k in 0..i {
            sum -= a[i * dim + k] * rhs[k];
        }
        rhs[i] = sum / a[i * dim + i];
    }
    for i in (0..dim).rev() {
        let mut sum = rhs[i];
        for k in (i + 1)..dim {
            sum -= a[k * dim + i] * rhs[k];
        }
        rhs[i] = sum / a[i * dim + i];
    }
    true
}

/// Solves joint OLS over `[1, cos(w_m t), sin(w_m t)]` (`1.5 kHz`) via Dirichlet normal equations.
#[must_use]
pub(super) fn solve_ols(vals: &[f64], freqs_hz: &[f64]) -> Option<OlsSolution> {
    let n = vals.len();
    if n < 16 {
        return None;
    }
    if freqs_hz.is_empty() {
        let mean = vals.iter().sum::<f64>() / (n as f64);
        let residual: Vec<f64> = vals.iter().map(|&y| y - mean).collect();
        let rss = residual.iter().map(|&r| r * r).sum();
        return Some(OlsSolution {
            amps: Vec::new(),
            residual,
            rss,
        });
    }
    let m = freqs_hz.len();
    let dim = 1 + 2 * m;
    let ws: Vec<f64> = freqs_hz.iter().map(|&f| TAU * f / SR_DECIM_HZ).collect();
    let mut ata = vec![0.0_f64; dim * dim];
    let mut aty = vec![0.0_f64; dim];
    let ridge = RIDGE_LAMBDA_PER_SAMPLE * (n as f64);

    ata[0] = (n as f64) + ridge;
    for (p, &wp) in ws.iter().enumerate() {
        let (cp, sp) = dirichlet_cs(wp, n);
        let (c_idx, s_idx) = (1 + 2 * p, 2 + 2 * p);
        ata[c_idx] = cp;
        ata[c_idx * dim] = cp;
        ata[s_idx] = sp;
        ata[s_idx * dim] = sp;
        for (q, &wq) in ws.iter().enumerate().take(p + 1) {
            let (cd, sd) = dirichlet_cs(wp - wq, n);
            let (cs, ss) = dirichlet_cs(wp + wq, n);
            let (qc, qs) = (1 + 2 * q, 2 + 2 * q);
            let cc = 0.5 * (cd + cs);
            let ssin = 0.5 * (cd - cs);
            let cs_val = 0.5 * (ss - sd);
            let sc_val = 0.5 * (ss + sd);
            ata[c_idx * dim + qc] = cc;
            ata[qc * dim + c_idx] = cc;
            ata[s_idx * dim + qs] = ssin;
            ata[qs * dim + s_idx] = ssin;
            ata[c_idx * dim + qs] = cs_val;
            ata[qs * dim + c_idx] = cs_val;
            ata[s_idx * dim + qc] = sc_val;
            ata[qc * dim + s_idx] = sc_val;
        }
        ata[c_idx * dim + c_idx] += ridge;
        ata[s_idx * dim + s_idx] += ridge;
    }

    aty[0] = vals.iter().sum::<f64>();
    for (p, &wp) in ws.iter().enumerate() {
        let (mut rc, mut rs) = (0.0_f64, 0.0_f64);
        for (i, &y) in vals.iter().enumerate() {
            let (sn, cs) = (wp * (i as f64)).sin_cos();
            rc += y * cs;
            rs += y * sn;
        }
        aty[1 + 2 * p] = rc;
        aty[2 + 2 * p] = rs;
    }

    if !solve_cholesky(dim, &mut ata, &mut aty) {
        return None;
    }

    let mut amps = Vec::with_capacity(m);
    for p in 0..m {
        amps.push(aty[1 + 2 * p].hypot(aty[2 + 2 * p]));
    }
    let mut residual = vals.to_vec();
    let dc = aty[0];
    for r in &mut residual {
        *r -= dc;
    }
    for (p, &wp) in ws.iter().enumerate() {
        let (ac, as_) = (aty[1 + 2 * p], aty[2 + 2 * p]);
        for (i, r) in residual.iter_mut().enumerate() {
            let (sn, cs) = (wp * (i as f64)).sin_cos();
            *r -= ac * cs + as_ * sn;
        }
    }
    let rss = residual.iter().map(|&r| r * r).sum();
    Some(OlsSolution {
        amps,
        residual,
        rss,
    })
}

/// Projects out `freqs_hz` (plus DC) from `vals` using [`solve_ols`].
#[must_use]
pub(super) fn project_out_tones(vals: &[f64], freqs_hz: &[f64]) -> Vec<f64> {
    if let Some(sol) = solve_ols(vals, freqs_hz) {
        sol.residual
    } else {
        let mean = vals.iter().sum::<f64>() / (vals.len().max(1) as f64);
        vals.iter().map(|&v| v - mean).collect()
    }
}

fn hann_periodogram(vals: &[f64], freqs: &[f64]) -> Vec<f64> {
    let n = vals.len();
    if n < 16 {
        return vec![0.0; freqs.len()];
    }
    let nf = (n - 1).max(1) as f64;
    let mut w_vals = Vec::with_capacity(n);
    let mut sum_w2 = 0.0_f64;
    for (i, &v) in vals.iter().enumerate() {
        let w = 0.5 * (1.0 - (TAU * (i as f64) / nf).cos());
        w_vals.push(w * v);
        sum_w2 += w * w;
    }
    let scale = 2.0 / sum_w2.max(1.0e-18);
    freqs
        .iter()
        .map(|&f| {
            let step = TAU * f / SR_DECIM_HZ;
            let (mut re, mut im) = (0.0_f64, 0.0_f64);
            for (i, &wv) in w_vals.iter().enumerate() {
                let (sn, cs) = (step * (i as f64)).sin_cos();
                re += wv * cs;
                im -= wv * sn;
            }
            (re * re + im * im) * scale
        })
        .collect()
}

fn median_slice(vals: &[f64]) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    let mut s = vals.to_vec();
    s.sort_by(f64::total_cmp);
    s[s.len() / 2]
}

fn refine_freq_ols(vals: &[f64], fixed: &[f64], f_init: f64) -> f64 {
    let mut scratch = fixed.to_vec();
    scratch.push(f_init);
    let last = scratch.len() - 1;
    let mut eval_rss = |f: f64| -> f64 {
        scratch[last] = f;
        solve_ols(vals, &scratch).map_or(f64::INFINITY, |s| s.rss)
    };
    let mut best_f = f_init.clamp(LFO_SEARCH_LO_HZ, LFO_SEARCH_HI_HZ);
    let mut best_rss = eval_rss(best_f);
    for k in -4..=4 {
        let f = (f_init + 0.012 * (k as f64)).clamp(LFO_SEARCH_LO_HZ, LFO_SEARCH_HI_HZ);
        let rss = eval_rss(f);
        if rss < best_rss {
            best_rss = rss;
            best_f = f;
        }
    }
    let mut a = (best_f - 0.015).max(LFO_SEARCH_LO_HZ);
    let mut b = (best_f + 0.015).min(LFO_SEARCH_HI_HZ);
    let inv_phi = 0.5 * (5.0_f64.sqrt() - 1.0);
    let mut c = b - inv_phi * (b - a);
    let mut d = a + inv_phi * (b - a);
    let mut fc = eval_rss(c);
    let mut fd = eval_rss(d);
    for _ in 0..10 {
        if fc < fd {
            b = d;
            d = c;
            fd = fc;
            c = b - inv_phi * (b - a);
            fc = eval_rss(c);
        } else {
            a = c;
            c = d;
            fc = fd;
            d = a + inv_phi * (b - a);
            fd = eval_rss(d);
        }
    }
    0.5 * (a + b)
}

fn is_coherent_with_dry_stream(
    vals: &[f64],
    f_hz: f64,
    dry_band_logs: Option<&[Vec<f64>; 4]>,
) -> bool {
    let Some(dbl) = dry_band_logs else {
        return false;
    };
    let n = vals.len();
    if n < 96 {
        return false;
    }
    let sl = ((2 * n) / (if n >= 240 { 5 } else { 4 })).max(48);
    let hop = ((n - sl) / (if n >= 240 { 3 } else { 2 })).max(1);
    let w_step = TAU * f_hz / SR_DECIM_HZ;
    let phasor_at = |slice: &[f64]| -> (f64, f64) {
        let nf = (slice.len() - 1).max(1) as f64;
        let (mut re, mut im) = (0.0_f64, 0.0_f64);
        for (i, &x) in slice.iter().enumerate() {
            let hann = 0.5 * (1.0 - (TAU * (i as f64) / nf).cos());
            let (s, c) = (w_step * (i as f64)).sin_cos();
            re += x * hann * c;
            im -= x * hann * s;
        }
        (re, im)
    };
    let wet_pow = {
        let (r, im) = phasor_at(vals);
        r * r + im * im
    };
    dbl.iter().any(|dv| {
        if dv.len() < n {
            return false;
        }
        let dry_pow = {
            let (r, im) = phasor_at(dv);
            r * r + im * im
        };
        if dry_pow < 0.01 * wet_pow {
            return false;
        }
        let (mut syy, mut sdd, mut sr, mut si) = (0.0, 0.0, 0.0, 0.0);
        for p in (0..=n - sl).step_by(hop) {
            let ((yr, yi), (dr, di)) = (phasor_at(&vals[p..p + sl]), phasor_at(&dv[p..p + sl]));
            syy += yr * yr + yi * yi;
            sdd += dr * dr + di * di;
            sr += yr * dr + yi * di;
            si += yi * dr - yr * di;
        }
        (sr * sr + si * si) / (syy * sdd + 1.0e-18) >= 0.70
    })
}

/// Extracts GLRT/BIC-qualified peaks (`0.15..20.0 Hz`, `alpha <= 1e-5`, `delta_BIC > 0`) from one
/// observable stream with post-peel residual floor verification and Rayleigh/wing suppression.
pub(super) fn extract_stream_peaks_glrt(
    vals: &[f64],
    min_std: f64,
    stream_idx: usize,
    stream_kind: StreamKind,
    dry_band_logs: Option<&[Vec<f64>; 4]>,
    check_dry_coherence: bool,
) -> Vec<StreamPeak> {
    let m = vals.len();
    if m < 48 {
        return Vec::new();
    }
    let steps = ((LFO_SEARCH_HI_HZ - LFO_SEARCH_LO_HZ) / LFO_SCAN_STEP_HZ).round() as usize;
    let freqs: Vec<f64> = (0..=steps)
        .map(|k| LFO_SEARCH_LO_HZ + (k as f64) * LFO_SCAN_STEP_HZ)
        .collect();
    let quant_med_floor = 2.0 * LN_2 * (0.15 * min_std).powi(2);

    let Some(base_sol) = solve_ols(vals, &[]) else {
        return Vec::new();
    };
    let mut cur_res = base_sol.residual;
    let mut rss_prev = base_sol.rss;
    let mut all_peeled: Vec<f64> = Vec::with_capacity(MAX_PEEL_PER_STREAM + MAX_WING_ABSORB);
    let mut is_wing: Vec<bool> = Vec::with_capacity(MAX_PEEL_PER_STREAM + MAX_WING_ABSORB);
    let mut wing_count = 0_usize;
    let mut emitted_count = 0_usize;

    for _ in 0..(MAX_PEEL_PER_STREAM + MAX_WING_ABSORB) {
        if emitted_count >= MAX_PEEL_PER_STREAM {
            break;
        }
        let p_spec = hann_periodogram(&cur_res, &freqs);
        let med_global = median_slice(&p_spec).max(quant_med_floor).max(1.0e-18);
        let best_bin = freqs
            .iter()
            .enumerate()
            .filter(|&(_, &f)| {
                all_peeled
                    .iter()
                    .all(|&pf| (f - pf).abs() > RAYLEIGH_SPLIT_HZ)
            })
            .max_by(|(i, _), (j, _)| p_spec[*i].total_cmp(&p_spec[*j]))
            .map(|(i, _)| i);
        let Some(b_star) = best_bin else {
            break;
        };
        if p_spec[b_star] < 0.25 * GLRT_SNR_CRIT * med_global {
            break;
        }
        let f_cand = refine_freq_ols(vals, &all_peeled, freqs[b_star]);
        let mut trial_freqs = all_peeled.clone();
        trial_freqs.push(f_cand);
        let Some(new_sol) = solve_ols(vals, &trial_freqs) else {
            break;
        };
        let amp_cand = new_sol.amps.last().copied().unwrap_or(0.0);
        let p_ref = 0.5 * (m as f64) * amp_cand * amp_cand;
        let delta_bic = (m as f64) * (rss_prev / new_sol.rss.max(1.0e-18)).ln()
            - BIC_SINUSOID_PENALTY_DOF * (m as f64).ln();
        if p_ref / med_global < GLRT_SNR_CRIT || delta_bic <= 0.0 {
            break;
        }
        let wing_hit =
            all_peeled
                .iter()
                .zip(&new_sol.amps)
                .zip(&is_wing)
                .any(|((&fp, &ap), &w)| {
                    let df = (f_cand - fp).abs();
                    !w && (df <= RAYLEIGH_SPLIT_HZ
                        || (df <= 0.18 && amp_cand < 0.85 * ap)
                        || (df <= WING_SPAN_HZ && amp_cand < WING_AMP_RATIO * ap))
                });
        all_peeled.push(f_cand);
        is_wing.push(wing_hit);
        if wing_hit {
            wing_count += 1;
            if wing_count > MAX_WING_ABSORB {
                break;
            }
        } else {
            emitted_count += 1;
        }
        cur_res = new_sol.residual;
        rss_prev = new_sol.rss;
    }

    if emitted_count == 0 {
        return Vec::new();
    }
    let Some(final_sol) = solve_ols(vals, &all_peeled) else {
        return Vec::new();
    };
    let final_spec = hann_periodogram(&final_sol.residual, &freqs);
    let final_med_global = median_slice(&final_spec).max(quant_med_floor).max(1.0e-18);

    let mut out = Vec::with_capacity(emitted_count);
    for (idx, ((&f_hz, &amp), &w)) in all_peeled
        .iter()
        .zip(&final_sol.amps)
        .zip(&is_wing)
        .enumerate()
    {
        if w || !(LFO_SEARCH_LO_HZ..=16.5).contains(&f_hz) {
            continue;
        }
        let _ = idx;
        if (amp / SQRT_2) < 0.35 * min_std {
            continue;
        }
        let loc_vals: Vec<f64> = freqs
            .iter()
            .zip(&final_spec)
            .filter(|&(&f, _)| (f - f_hz).abs() <= 2.0)
            .map(|(_, &p)| p)
            .collect();
        let final_med_loc = median_slice(&loc_vals);
        let snr_final = 0.5 * (m as f64) * amp * amp / final_med_global.max(final_med_loc);
        if snr_final >= GLRT_SNR_CRIT
            && (!check_dry_coherence || !is_coherent_with_dry_stream(vals, f_hz, dry_band_logs))
        {
            out.push(StreamPeak {
                freq_hz: f_hz,
                snr: snr_final,
                stream_idx,
                stream_kind,
            });
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_glrt_crit_chi2_false_alarm_and_post_peel_snr_ordering() {
        // Verify GLRT_SNR_CRIT guarantees chi2_2 tail <= 1e-5 / 450
        let tail_prob = N_EFF_TRIALS * (-GLRT_SNR_CRIT * LN_2).exp();
        assert!((tail_prob - GLRT_FAMILY_ALPHA).abs() < 1.0e-12);

        // Pure Gaussian-like pseudo-random noise must produce 0 detections
        let n = 5_684_usize;
        let mut s = 0x1234_5678_9ABC_DEF0_u64;
        let noise: Vec<f64> = (0..n)
            .map(|_| {
                let mut acc = 0.0_f64;
                for _ in 0..6 {
                    s ^= s << 13;
                    s ^= s >> 7;
                    s ^= s << 17;
                    acc += ((s >> 40) as f64) / ((1_u32 << 24) as f64) - 0.5;
                }
                0.02 * acc
            })
            .collect();
        assert!(
            extract_stream_peaks_glrt(&noise, 0.004, 0, StreamKind::O1LogAm, None, false)
                .is_empty()
        );

        // Strong 2f vs 1f step-order check: post-peel SNR must still report 1f > 2f when amp_1f > amp_2f
        let sig: Vec<f64> = noise
            .iter()
            .enumerate()
            .map(|(i, &nv)| {
                let t = (i as f64) / SR_DECIM_HZ;
                nv + 0.30 * (TAU * 1.65 * t + 0.3).sin() + 0.21 * (TAU * 3.30 * t + 0.6).sin()
            })
            .collect();
        let peaks = extract_stream_peaks_glrt(&sig, 0.004, 0, StreamKind::O1LogAm, None, false);
        assert_eq!(peaks.len(), 2);
        let p1 = peaks
            .iter()
            .find(|p| (p.freq_hz - 1.65).abs() < 0.05)
            .unwrap();
        let p2 = peaks
            .iter()
            .find(|p| (p.freq_hz - 3.30).abs() < 0.05)
            .unwrap();
        assert!(p1.snr > p2.snr);
    }

    #[test]
    fn test_glrt_rayleigh_wing_suppression_and_24hz_rolloff_immunity() {
        let n = 5_684_usize;
        let sig: Vec<f64> = (0..n)
            .map(|i| {
                let t = (i as f64) / SR_DECIM_HZ;
                // Slightly drifting 6.35 Hz rotary + sub-noise 24.187 Hz out-of-passband ripple
                let ph = TAU * (6.35 * t + 0.03 * (TAU * 0.2 * t).sin());
                0.35 * ph.sin() + 0.20 * (TAU * 24.187 * t).sin()
            })
            .collect();
        let peaks =
            extract_stream_peaks_glrt(&sig, 0.004, 0, StreamKind::O4ItdLowBand, None, false);
        assert_eq!(peaks.len(), 1);
        assert!((peaks[0].freq_hz - 6.35).abs() < 0.15);

        // Short/zero guards & dry-stream coherent leakage rejection
        assert!(
            extract_stream_peaks_glrt(&[0.0; 16], 0.004, 0, StreamKind::O1LogAm, None, false)
                .is_empty()
        );
        assert!(
            extract_stream_peaks_glrt(&vec![0.0; 500], 0.004, 0, StreamKind::O1LogAm, None, false)
                .is_empty()
        );
        let dry_leak: Vec<f64> = (0..600)
            .map(|i| 0.35 * (TAU * 2.20 * (i as f64) / SR_DECIM_HZ + 0.1).sin())
            .collect();
        let dry_bundle = [
            dry_leak.clone(),
            vec![0.0; 600],
            vec![0.0; 600],
            vec![0.0; 600],
        ];
        assert!(
            extract_stream_peaks_glrt(
                &dry_leak,
                0.004,
                0,
                StreamKind::O1LogAm,
                Some(&dry_bundle),
                true,
            )
            .is_empty()
        );
    }
}
