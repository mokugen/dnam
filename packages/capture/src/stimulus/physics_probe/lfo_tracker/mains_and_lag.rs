#![forbid(unsafe_code)]
//! Coreset/periodic stereo Haas lag estimation and `76,800`-aligned sideband-decoupled
//! `50/60 Hz` mains harmonic projection (`lfo_tracker::mains_and_lag`).

use core::f64::consts::{FRAC_1_SQRT_2, TAU};

const SR_48K: f64 = 48_000.0;
const STEREO_LAG_MAX_CORESET: isize = 1_024;
const STEREO_LAG_MAX_PERIODIC: isize = 480;
const STEREO_LAG_BLK_48K: usize = 256;
const MAINS_LCM_SAMPLES_48K: usize = 76_800;
const MAINS_FALLBACK_BLOCK_SAMPLES_48K: usize = 4_800;
const MAINS_FUND_MIN_POWER: f64 = 1.0e-9;
const MAINS_FUND_RATIO_MIN: f64 = 20.0;
const MAINS_ISOLATED_RATIO_MIN: f64 = 16.0;
const MAINS_CENTER_PROBE_BIN_FRAC: f64 = 0.58;
const MAINS_UNCONDITIONAL_HZ: [f64; 2] = [50.0, 60.0];
const MAINS_HARMONIC_MULTS: [(usize, f64); 7] = [
    (0, 2.0),
    (0, 3.0),
    (0, 5.0),
    (1, 2.0),
    (1, 3.0),
    (1, 4.0),
    (1, 5.0),
];

const _: () = assert!(
    STEREO_LAG_MAX_CORESET == 1_024
        && STEREO_LAG_MAX_PERIODIC < 512
        && STEREO_LAG_BLK_48K >= 128
        && MAINS_LCM_SAMPLES_48K == 76_800
        && MAINS_LCM_SAMPLES_48K.is_multiple_of(1_024)
        && MAINS_LCM_SAMPLES_48K.is_multiple_of(960)
        && MAINS_LCM_SAMPLES_48K.is_multiple_of(800)
        && MAINS_FALLBACK_BLOCK_SAMPLES_48K == 4_800
        && MAINS_FUND_RATIO_MIN >= 16.0
        && MAINS_ISOLATED_RATIO_MIN >= 12.0
        && MAINS_CENTER_PROBE_BIN_FRAC > 0.40
        && MAINS_CENTER_PROBE_BIN_FRAC < 0.75
);

#[inline]
fn sum_sq(xs: &[f64]) -> f64 {
    xs.iter().map(|&v| v * v).sum()
}

pub(super) fn biquad_48k(input: &[f64], fc_hz: f64, q: f64, hp: bool, zero_step: bool) -> Vec<f64> {
    let k = (core::f64::consts::PI * (fc_hz / SR_48K).clamp(1.0e-5, 0.45)).tan();
    let (k2, inv_q) = (k * k, 1.0 / q.max(0.1));
    let d = 1.0 + k * inv_q + k2;
    let b0 = if hp { 1.0 / d } else { k2 / d };
    let (b1, a1, a2) = (
        if hp { -2.0 * b0 } else { 2.0 * b0 },
        2.0 * (k2 - 1.0) / d,
        (1.0 - k * inv_q + k2) / d,
    );
    let x0 = if zero_step && !input.is_empty() {
        input[0]
    } else {
        0.0
    };
    let (mut z1, mut z2, mut out) = (0.0, 0.0, Vec::with_capacity(input.len()));
    for &r in input {
        let x = r - x0;
        let y = b0 * x + z1;
        (z1, z2) = (b1 * x - a1 * y + z2, b0 * x - a2 * y);
        out.push(y + x0);
    }
    out
}

fn estimate_stereo_lag_inner(wet_l: &[f32], wet_r: &[f32], max_lag: isize) -> Option<isize> {
    let (n, max_u) = (wet_l.len().min(wet_r.len()), max_lag.unsigned_abs());
    if max_u > (STEREO_LAG_MAX_CORESET as usize) || n < 2 * max_u + 1_024 {
        return None;
    }
    let mut wl_u: Vec<f64> = wet_l[..n].iter().map(|&v| f64::from(v)).collect();
    let mut wr_u: Vec<f64> = wet_r[..n].iter().map(|&v| f64::from(v)).collect();
    let [lbp, rbp] = [&wl_u, &wr_u].map(|s| {
        biquad_48k(
            &biquad_48k(s, 1_400.0, FRAC_1_SQRT_2, true, false),
            4_800.0,
            FRAC_1_SQRT_2,
            false,
            false,
        )
    });
    if sum_sq(&lbp) >= 0.01 * sum_sq(&wl_u).max(1.0e-18)
        && sum_sq(&rbp) >= 0.01 * sum_sq(&wr_u).max(1.0e-18)
    {
        (wl_u, wr_u) = (lbp, rbp);
    }
    let (blk, max4) = (
        STEREO_LAG_BLK_48K.min(n - 2 * max_u),
        ((max_u / 4) * 4) as isize,
    );
    let min_blk_e = 0.05 * (sum_sq(&wl_u) / (n as f64)) * (blk as f64);
    if blk < 64 || min_blk_e <= 1.0e-18 {
        return None;
    }
    let xcorr = |p: usize, lo: isize, hi: isize, step: usize| {
        let e_l: f64 = wl_u[p..p + blk].iter().step_by(step).map(|&v| v * v).sum();
        let (mut bc, mut bl) = (0.0_f64, 0_isize);
        for lag in (lo..=hi).step_by(step) {
            let (rs, mut er, mut dot) = (((p as isize) + lag) as usize, 0.0, 0.0);
            for j in (0..blk).step_by(step) {
                er += wr_u[rs + j] * wr_u[rs + j];
                dot += wl_u[p + j] * wr_u[rs + j];
            }
            let c = dot.abs() / (e_l * er).sqrt().max(1.0e-12);
            if c > bc + 1.0e-6 || ((c - bc).abs() <= 1.0e-6 && lag.abs() < bl.abs()) {
                (bc, bl) = (c, lag);
            }
        }
        (bc, bl)
    };
    let stride = ((n - 2 * max_u - blk) / 23).max(blk / 2);
    let (mut active, mut lags) = (0_usize, Vec::new());
    for pos in (max_u..=n - blk - max_u).step_by(stride) {
        if sum_sq(&wl_u[pos..pos + blk]) >= min_blk_e && sum_sq(&wr_u[pos..pos + blk]) > 1.0e-15 {
            active += 1;
            let l4 = xcorr(pos, -max4, max4, 4).1;
            let (bc, bl) = xcorr(pos, (l4 - 6).max(-max_lag), (l4 + 6).min(max_lag), 1);
            if bc >= 0.25 {
                lags.push(bl);
            }
        }
    }
    if lags.len() < (active / 4).max(1) {
        return Some(0);
    }
    lags.sort_unstable();
    Some(lags[lags.len() / 2])
}

/// Estimates static Haas L-to-R lag (`max_lag = 1_024`) on the aperiodic `coreset` segment so lags
/// `> 512` samples never wrap modulo `P = 1_024`. Returns `None` if coreset is too short or silent.
#[must_use]
pub(crate) fn estimate_coreset_stereo_lag_lr(wet_l: &[f32], wet_r: &[f32]) -> Option<isize> {
    estimate_stereo_lag_inner(wet_l, wet_r, STEREO_LAG_MAX_CORESET)
}

/// Standalone L-to-R lag fallback capped at `480 < P/2` on `P = 1_024` periodic probes or `1_024`
/// on aperiodic probes.
#[must_use]
pub(super) fn estimate_periodic_stereo_lag_lr(
    wet_l: &[f32],
    wet_r: &[f32],
    is_periodic_1024: bool,
) -> isize {
    let max_lag = if is_periodic_1024 {
        STEREO_LAG_MAX_PERIODIC
    } else {
        STEREO_LAG_MAX_CORESET
    };
    estimate_stereo_lag_inner(wet_l, wet_r, max_lag).unwrap_or(0)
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

fn tone_amp_sq_hann(win: &[f64], f_hz: f64) -> f64 {
    let n = win.len();
    if n < 16 {
        return 0.0;
    }
    let nf = n as f64;
    let w = TAU * f_hz / SR_48K;
    let (mut re, mut im) = (0.0_f64, 0.0_f64);
    for (i, &y) in win.iter().enumerate() {
        let hann = 0.5 * (1.0 - (TAU * (i as f64) / nf).cos());
        let (sn, cs) = (w * (i as f64)).sin_cos();
        re += y * hann * cs;
        im += y * hann * sn;
    }
    16.0 * (re * re + im * im) / (nf * nf)
}

fn find_sideband(win: &[f64], p_hum: f64, lo_hz: f64, hi_hz: f64) -> Option<f64> {
    let mut best_f = 0.0_f64;
    let mut best_p = 0.0_f64;
    let mut f = lo_hz;
    while f <= hi_hz + 1.0e-9 {
        let p = tone_amp_sq_hann(win, f);
        if p > best_p {
            best_p = p;
            best_f = f;
        }
        f += 0.20;
    }
    if best_p < 0.02 * p_hum.max(1.0e-12) || best_p < 1.0e-11 {
        return None;
    }
    let mut fine_f = best_f;
    let mut fine_p = best_p;
    for step in -10..=10 {
        let fc = (best_f + 0.02 * (step as f64)).clamp(lo_hz, hi_hz);
        let p = tone_amp_sq_hann(win, fc);
        if p > fine_p {
            fine_p = p;
            fine_f = fc;
        }
    }
    Some(fine_f)
}

fn solve_and_subtract_hum_line(sig: &mut [f64], offset: usize, win_len: usize, f_hum: f64) {
    let win = &sig[offset..offset + win_len];
    let p_hum = tone_amp_sq_hann(win, f_hum);
    let mut tones = vec![f_hum];
    if f_hum > 73.0 {
        if let Some(f_lo) = find_sideband(win, p_hum, f_hum - 4.0, f_hum - 0.35) {
            tones.push(f_lo);
        }
        if let Some(f_hi) = find_sideband(win, p_hum, f_hum + 0.35, f_hum + 4.0) {
            tones.push(f_hi);
        }
    }
    let m = tones.len();
    let dim = 2 * m;
    let ws: Vec<f64> = tones.iter().map(|&f| TAU * f / SR_48K).collect();
    let mut ata = vec![0.0_f64; dim * dim];
    let mut aty = vec![0.0_f64; dim];
    let ridge = 1.0e-11 * (win_len as f64);

    for (p, &wp) in ws.iter().enumerate() {
        let (pc, ps) = (2 * p, 2 * p + 1);
        for (q, &wq) in ws.iter().enumerate().take(p + 1) {
            let (cd, sd) = dirichlet_cs(wp - wq, win_len);
            let (cs, ss) = dirichlet_cs(wp + wq, win_len);
            let (qc, qs) = (2 * q, 2 * q + 1);
            let cc = 0.5 * (cd + cs);
            let ssin = 0.5 * (cd - cs);
            let cs_val = 0.5 * (ss - sd);
            let sc_val = 0.5 * (ss + sd);
            ata[pc * dim + qc] = cc;
            ata[qc * dim + pc] = cc;
            ata[ps * dim + qs] = ssin;
            ata[qs * dim + ps] = ssin;
            ata[pc * dim + qs] = cs_val;
            ata[qs * dim + pc] = cs_val;
            ata[ps * dim + qc] = sc_val;
            ata[qc * dim + ps] = sc_val;
        }
        ata[pc * dim + pc] += ridge;
        ata[ps * dim + ps] += ridge;

        let (mut rc, mut rs) = (0.0_f64, 0.0_f64);
        for (k, &y) in win.iter().enumerate() {
            let (sn, cs) = (wp * (k as f64)).sin_cos();
            rc += y * cs;
            rs += y * sn;
        }
        aty[pc] = rc;
        aty[ps] = rs;
    }

    if !solve_cholesky(dim, &mut ata, &mut aty) {
        return;
    }
    let w_hum = ws[0];
    let (ac, as_) = (aty[0], aty[1]);
    for (i, slot) in sig.iter_mut().enumerate() {
        let t_rel = (i as isize - offset as isize) as f64;
        let (sn, cs) = (w_hum * t_rel).sin_cos();
        *slot -= ac * cs + as_ * sn;
    }
}

/// Projects out `50/60 Hz` mains hum (unconditional `< 73 Hz` empty guard band) and `100..300 Hz`
/// harmonics (gated by narrowband `>= 20x` fundamental or `>= 16x` isolated SNR) using
/// `76,800`-aligned (`1.60 s` LCM of `46.875/50/60 Hz`) sideband-decoupled `4x4/6x6` joint OLS.
pub(super) fn project_out_mains_harmonics(sig: &mut [f64], _is_periodic_1024: bool) {
    let n = sig.len();
    let win_len = if n >= MAINS_LCM_SAMPLES_48K {
        (n / MAINS_LCM_SAMPLES_48K) * MAINS_LCM_SAMPLES_48K
    } else if n >= MAINS_FALLBACK_BLOCK_SAMPLES_48K {
        (n / MAINS_FALLBACK_BLOCK_SAMPLES_48K) * MAINS_FALLBACK_BLOCK_SAMPLES_48K
    } else {
        return;
    };
    let offset = (n - win_len) / 2;

    let mut fund_present = [false; 2];
    let mut fund_eff_hz = MAINS_UNCONDITIONAL_HZ;
    for (idx, &f_nom) in MAINS_UNCONDITIONAL_HZ.iter().enumerate() {
        let win = &sig[offset..offset + win_len];
        let p_neigh = [f_nom - 1.5, f_nom - 0.8, f_nom + 0.8, f_nom + 1.5]
            .into_iter()
            .map(|f| tone_amp_sq_hann(win, f))
            .fold(0.0_f64, f64::max)
            .max(1.0e-18);
        let p_nom = tone_amp_sq_hann(win, f_nom);
        let mut best_f = f_nom;
        let mut best_p = p_nom;
        for step in -5..=5 {
            let f = f_nom + 0.05 * (step as f64);
            let p = tone_amp_sq_hann(win, f);
            if p > best_p {
                best_p = p;
                best_f = f;
            }
        }
        let present = best_p >= MAINS_FUND_MIN_POWER && (best_p / p_neigh) >= MAINS_FUND_RATIO_MIN;
        fund_present[idx] = present;
        if present && best_p > 1.20 * p_nom {
            let mut refined_f = best_f;
            let mut refined_p = best_p;
            for step in -5..=5 {
                let f = best_f + 0.01 * (step as f64);
                let p = tone_amp_sq_hann(win, f);
                if p > refined_p {
                    refined_p = p;
                    refined_f = f;
                }
            }
            fund_eff_hz[idx] = refined_f;
            solve_and_subtract_hum_line(sig, offset, win_len, refined_f);
        } else {
            solve_and_subtract_hum_line(sig, offset, win_len, f_nom);
        }
    }

    for &(fund_idx, mult) in &MAINS_HARMONIC_MULTS {
        let f_harm = mult * fund_eff_hz[fund_idx];
        let win = &sig[offset..offset + win_len];
        let p_line = tone_amp_sq_hann(win, f_harm);
        let p_neigh = [f_harm - 1.5, f_harm - 0.8, f_harm + 0.8, f_harm + 1.5]
            .into_iter()
            .map(|f| tone_amp_sq_hann(win, f))
            .fold(0.0_f64, f64::max)
            .max(1.0e-18);
        let df_hz = SR_48K / (win_len as f64).max(1.0);
        let center_probe_hz = MAINS_CENTER_PROBE_BIN_FRAC * df_hz;
        let is_centered_peak = p_line >= tone_amp_sq_hann(win, f_harm - center_probe_hz)
            && p_line >= tone_amp_sq_hann(win, f_harm + center_probe_hz);
        let isolated_hit = is_centered_peak
            && p_line >= MAINS_FUND_MIN_POWER
            && (p_line / p_neigh) >= MAINS_ISOLATED_RATIO_MIN;
        if fund_present[fund_idx] || isolated_hit {
            solve_and_subtract_hum_line(sig, offset, win_len, f_harm);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_coreset_haas_lag_handles_29_37_600_and_periodic_cap() {
        let n = 13_824_usize;
        let mut s = 0x55AA_1234_9988_7766_u64;
        let dry: Vec<f32> = (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                ((((s >> 40) as f64) / ((1_u32 << 24) as f64) - 0.5) * 0.4) as f32
            })
            .collect();
        for lag in [29_usize, 37, 600] {
            let mut wr = vec![0.0_f32; n];
            wr[lag..].copy_from_slice(&dry[..n - lag]);
            assert_eq!(
                estimate_coreset_stereo_lag_lr(&dry, &wr),
                Some(lag as isize)
            );
            assert_eq!(
                estimate_coreset_stereo_lag_lr(&wr, &dry),
                Some(-(lag as isize))
            );
        }
        assert_eq!(
            estimate_coreset_stereo_lag_lr(&dry[..512], &dry[..512]),
            None
        );
        assert_eq!(
            estimate_coreset_stereo_lag_lr(&vec![0.0_f32; n], &vec![0.0_f32; n]),
            None
        );

        let per_len = 192_000_usize;
        let mut per = vec![0.0_f32; per_len];
        for i in 0..per_len {
            let ph = TAU * 3.0 * ((i % 1_024) as f64) / 1_024.0;
            per[i] = (0.3 * ph.sin() + 0.1 * (5.0 * ph).cos()) as f32;
        }
        let mut per_600 = vec![0.0_f32; per_len];
        per_600[600..].copy_from_slice(&per[..per_len - 600]);
        assert!(estimate_periodic_stereo_lag_lr(&per, &per_600, true).abs() <= 480);
    }

    #[test]
    fn test_mains_projection_removes_50_60_harmonics_and_preserves_adjacent_fm_sideband() {
        let n = 192_000_usize;
        let mut sig = vec![0.0_f64; n];
        for (i, slot) in sig.iter_mut().enumerate() {
            let t = (i as f64) / SR_48K;
            // Probe carrier k=2 (93.75 Hz) + FM sideband at 100.45 Hz (93.75 + 6.70 Hz)
            // + -40 dBFS 50/100/150 Hz and 60/120/180 Hz mains hum.
            let carrier = 0.25 * (TAU * 93.75 * t + 0.4).sin();
            let sideband = 0.025 * (TAU * 100.45 * t + 1.1).sin();
            let hum50 = 0.01
                * ((TAU * 50.0 * t).sin()
                    + 0.5 * (TAU * 100.0 * t + 0.3).sin()
                    + 0.3 * (TAU * 150.0 * t).cos());
            let hum60 = 0.01
                * ((TAU * 60.0 * t + 0.2).sin()
                    + 0.5 * (TAU * 120.0 * t).cos()
                    + 0.3 * (TAU * 180.0 * t).sin());
            *slot = carrier + sideband + hum50 + hum60;
        }
        project_out_mains_harmonics(&mut sig, true);
        // Verify 50/60/100/120/150/180 Hz removed while 93.75 Hz carrier and 100.45 Hz FM sideband remain intact.
        // Subtract the intact 100.45 Hz sideband on a copy to measure true 100.0 Hz residual without
        // 0.45 Hz Dirichlet/Hann mainlobe overlap.
        let win = &sig[19_200..19_200 + 153_600];
        let p50 = tone_amp_sq_hann(win, 50.0);
        let p60 = tone_amp_sq_hann(win, 60.0);
        let p120 = tone_amp_sq_hann(win, 120.0);
        let p150 = tone_amp_sq_hann(win, 150.0);
        let p180 = tone_amp_sq_hann(win, 180.0);
        let p93 = tone_amp_sq_hann(win, 93.75);
        let p100_45 = tone_amp_sq_hann(win, 100.45);
        assert!(p50 < 1.0e-8, "p50={p50:e}");
        assert!(p60 < 1.0e-8, "p60={p60:e}");
        assert!(p120 < 1.0e-7, "p120={p120:e}");
        assert!(p150 < 1.0e-7, "p150={p150:e}");
        assert!(p180 < 1.0e-7, "p180={p180:e}");
        assert!(p93 > 0.05, "p93={p93:e}");
        assert!(p100_45 > 5.0e-4, "p100_45={p100_45:e}");
        let mut sig_no_sb = sig.clone();
        for (i, slot) in sig_no_sb.iter_mut().enumerate() {
            let t = (i as f64) / SR_48K;
            *slot -= 0.025 * (TAU * 100.45 * t + 1.1).sin();
        }
        let p100_clean = tone_amp_sq_hann(&sig_no_sb[19_200..19_200 + 153_600], 100.0);
        assert!(p100_clean < 1.0e-7, "p100_clean={p100_clean:e}");

        // Short fallback path (< 4_800 returns safely without modifying)
        let mut tiny = vec![1.0_f64; 1_024];
        project_out_mains_harmonics(&mut tiny, false);
        assert_eq!(tiny[0], 1.0);

        // Short 4,800-block fallback path (24,000 samples @ 50 Hz) + off-grid 50.15/150.45 Hz refinement
        let mut short_50: Vec<f64> = (0..24_000)
            .map(|i| 0.015 * (TAU * 50.0 * (i as f64) / SR_48K).sin())
            .collect();
        project_out_mains_harmonics(&mut short_50, false);
        assert!(tone_amp_sq_hann(&short_50[2_400..21_600], 50.0) < 1.0e-8);

        let mut off_grid: Vec<f64> = (0..n)
            .map(|i| {
                let t = (i as f64) / SR_48K;
                0.015 * (TAU * 50.15 * t).sin() + 0.012 * (TAU * 150.45 * t).cos()
            })
            .collect();
        project_out_mains_harmonics(&mut off_grid, false);
        assert!(
            tone_amp_sq_hann(&off_grid[19_200..19_200 + 153_600], 50.15) < 1.0e-7
                && tone_amp_sq_hann(&off_grid[19_200..19_200 + 153_600], 150.45) < 1.0e-7
        );

        let mut iso: Vec<f64> = (0..n)
            .map(|i| 0.01 * (TAU * 150.0 * (i as f64) / SR_48K).sin())
            .collect();
        project_out_mains_harmonics(&mut iso, true);
        assert!(tone_amp_sq_hann(&iso[19_200..19_200 + 153_600], 150.0) < 1.0e-8);

        // Off-center 150.225 Hz comb sideband (3*46.875 + 9.6 Hz) must NOT trigger isolated 150 Hz subtraction
        let mut off_center: Vec<f64> = (0..n)
            .map(|i| 0.01 * (TAU * 150.225 * (i as f64) / SR_48K).sin())
            .collect();
        project_out_mains_harmonics(&mut off_center, true);
        assert!(tone_amp_sq_hann(&off_center[19_200..19_200 + 153_600], 150.225) > 5.0e-5);

        assert!(biquad_48k(&[], 1_000.0, 0.707, false, true).is_empty());
        assert_eq!(biquad_48k(&[0.5, 0.5], 1_000.0, 0.707, false, true)[0], 0.5);
        assert_eq!(
            estimate_periodic_stereo_lag_lr(&vec![0.0_f32; 8_192], &vec![0.0_f32; 8_192], false),
            0
        );
    }
}
