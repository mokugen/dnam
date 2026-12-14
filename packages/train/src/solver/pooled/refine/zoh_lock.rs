//! Direct scalar `OpNPreResolved` multi-horizon ZOH clock-rate (`zoh_rate_hz`) and staircase
//! quantization bit-depth (`beta_q`) candidate extractors (`ADR-0030`,
//! `ref[dsp.op-n.bitcrusher.quantizer]`, `ref[train.pipeline.backbone-trajectory-opt]`).

use crate::solver::model::{SonaV5ModelF64, StereoTrainingPairs};
use crate::solver::pooled::op_n_pre::OpNPreResolved;

use super::coords::{self, PooledTpqMask, TpqCoordKind};

pub(super) fn zoh_rate_coord_index(mask: PooledTpqMask, kinds: &[TpqCoordKind]) -> Option<usize> {
    if !mask.q_has_zoh_rate {
        return None;
    }
    let tail_after_zoh = usize::from(mask.q_has_beta_q)
        + usize::from(mask.q_has_gamma_bc)
        + usize::from(mask.q_has_kappa_h);
    kinds.len().checked_sub(1 + tail_after_zoh)
}

/// Estimates integer bulk I/O group delay (`0..=24` host frames, e.g. `CORE_PDC_LIVE_2X = 18`)
/// via maximum absolute cross-correlation between `in_l` and `target_l` after `start`.
#[must_use]
pub fn detect_bulk_io_lag(in_l: &[f64], target_l: &[f64], start: usize) -> usize {
    let n = in_l.len().min(target_l.len());
    if n <= start + 48 {
        return 0;
    }
    let end = (start + 1_024).min(n - 24);
    if end <= start + 16 {
        return 0;
    }
    let mut best_lag = 0_usize;
    let mut best_corr = -1.0_f64;
    for lag in 0..=24 {
        let mut dot = 0.0_f64;
        for t in start..end {
            dot += in_l[t] * target_l[t + lag];
        }
        let c = dot.abs();
        if c > best_corr {
            best_corr = c;
            best_lag = lag;
        }
    }
    best_lag
}

/// Multi-horizon (`256 -> 768 -> full N`) direct `OpNPreResolved` ZOH clock detector using
/// second-difference pre-emphasis (`x[t] - 2*x[t-1] + x[t-2]`) and 12-tap causal dry
/// orthogonalization so downstream linear EQ/phase shifts never mask `f_zoh`.
pub(super) fn propose_zoh_clock_candidates_direct_op_n_pre(
    model: &SonaV5ModelF64,
    audio: StereoTrainingPairs<'_>,
    sample_rate_hz: f64,
    warmup: usize,
    bounds_u: (f64, f64),
) -> Vec<f64> {
    let n_raw = audio.aligned_len();
    let lag = detect_bulk_io_lag(audio.in_l, audio.target_l, warmup.min(n_raw));
    let n = n_raw.saturating_sub(lag);
    let in_aligned = &audio.in_l[..n];
    let tgt_aligned = &audio.target_l[lag..lag + n];
    let clk_phase_off = if model.pooled_q.post_mix > model.pooled_q.pre_mix {
        lag
    } else {
        0
    };
    let start = warmup.saturating_sub(lag).max(14).min(n);
    if n <= start + 32 {
        return Vec::new();
    }
    let d2_and_project_out_dry = |sig: &[f64], dry: &[f64], len: usize| -> Vec<f64> {
        let s0 = start.min(len);
        let mut r = vec![0.0_f64; len];
        for t in 2..len {
            r[t] = sig[t] - 2.0 * sig[t - 1] + sig[t - 2];
        }
        let mut d2_dry = vec![0.0_f64; len];
        for t in 2..len {
            d2_dry[t] = dry[t] - 2.0 * dry[t - 1] + dry[t - 2];
        }
        for lag in 0..12 {
            let mut num = 0.0_f64;
            let mut den = 0.0_f64;
            for t in s0..len {
                let d = d2_dry[t - lag];
                num += r[t] * d;
                den += d * d;
            }
            if den > 1.0e-12 {
                let g = num / den;
                for t in s0..len {
                    r[t] -= g * d2_dry[t - lag];
                }
            }
        }
        r
    };

    let pq = &model.pooled_q;
    let gamma = pq.gamma_bc.clamp(0.05, 1.0);
    let kappa = pq.kappa_h.clamp(0.0, 1.0);
    let beta = pq.beta_q;
    let mut q_buf = vec![0.0_f64; n];

    let mut score_zoh_u = |uk: f64, len: usize, ry_l: &[f64]| -> f64 {
        let s0 = start.min(len);
        let f_hz = (uk / coords::LOG_COORD_SCALE).exp().clamp(20.0, 47_500.0);
        let z_hold = (1.0 - f_hz / 48_000.0).clamp(0.0, 1.0);
        let op = OpNPreResolved::new_with_kappa(gamma, z_hold, kappa, beta, sample_rate_hz);
        let mut held = 0.0_f64;
        for t in 0..len {
            q_buf[t] = op
                .step_forward_frame(t + clk_phase_off, in_aligned[t], &mut held)
                .0;
        }
        let rq = d2_and_project_out_dry(&q_buf, in_aligned, len);
        let mut dot = 0.0_f64;
        let mut norm_q = 0.0_f64;
        for t in s0..len {
            dot += ry_l[t] * rq[t];
            norm_q += rq[t] * rq[t];
        }
        if norm_q > 1.0e-15 {
            (dot * dot) / norm_q
        } else {
            0.0
        }
    };

    let (lo_u, hi_u) = bounds_u;
    let n1 = 256.min(n);
    let ry1 = d2_and_project_out_dry(tgt_aligned, in_aligned, n1);
    let u_min = (coords::LOG_COORD_SCALE * 120.0_f64.ln()).max(lo_u);
    let u_max = (coords::LOG_COORD_SCALE * 46_000.0_f64.ln()).min(hi_u);
    let mut grid: Vec<(f64, f64)> = Vec::with_capacity(1_400);
    let mut uk = u_min;
    while uk <= u_max {
        grid.push((uk, score_zoh_u(uk, n1, &ry1)));
        uk += 0.018;
    }

    let mut peaks: Vec<(f64, f64)> = Vec::new();
    for i in 1..grid.len().saturating_sub(1) {
        if grid[i].1 > 0.0 && grid[i].1 >= grid[i - 1].1 && grid[i].1 >= grid[i + 1].1 {
            peaks.push(grid[i]);
        }
    }
    peaks.sort_by(|a, b| b.1.total_cmp(&a.1));

    let mut finalists: Vec<f64> = Vec::with_capacity(6);
    for &(upk, _) in &peaks {
        if finalists.iter().all(|&p| (p - upk).abs() >= 0.045) {
            finalists.push(upk);
            if finalists.len() == 6 {
                break;
            }
        }
    }

    let n2 = 768.min(n);
    let ry2 = d2_and_project_out_dry(tgt_aligned, in_aligned, n2);
    let ry_full = d2_and_project_out_dry(tgt_aligned, in_aligned, n);
    let mut ranked: Vec<(f64, f64)> = Vec::with_capacity(finalists.len());
    for mut cu in finalists {
        let mut best_s2 = score_zoh_u(cu, n2, &ry2);
        for &step in &[0.006_f64, 0.002] {
            let c0 = cu;
            for idx in -4..=4_i32 {
                if idx == 0 {
                    continue;
                }
                let u_tr = (c0 + (idx as f64) * step).clamp(lo_u, hi_u);
                let s = score_zoh_u(u_tr, n2, &ry2);
                if s > best_s2 {
                    best_s2 = s;
                    cu = u_tr;
                }
            }
        }
        let mut best_sf = score_zoh_u(cu, n, &ry_full);
        for &step in &[0.0008_f64, 0.00025] {
            let c0 = cu;
            for idx in -4..=4_i32 {
                if idx == 0 {
                    continue;
                }
                let u_tr = (c0 + (idx as f64) * step).clamp(lo_u, hi_u);
                let s = score_zoh_u(u_tr, n, &ry_full);
                if s > best_sf {
                    best_sf = s;
                    cu = u_tr;
                }
            }
        }
        ranked.push((cu, best_sf));
    }
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
    ranked.into_iter().take(3).map(|(u, _)| u).collect()
}

/// Scans staircase quantization bit-depth `beta_q` at `0.05`-bit resolution against the
/// `{dry, ZOH(dry)}`-orthogonalized target residual so incommensurate non-integer bit-depth
/// barriers never trap greedy local coordinate search.
pub(super) fn propose_beta_q_candidates_direct_op_n_pre(
    model: &SonaV5ModelF64,
    audio: StereoTrainingPairs<'_>,
    sample_rate_hz: f64,
    warmup: usize,
    bounds_u: (f64, f64),
) -> Vec<f64> {
    let n_raw = audio.aligned_len();
    let lag = detect_bulk_io_lag(audio.in_l, audio.target_l, warmup.min(n_raw));
    let n = n_raw.saturating_sub(lag);
    let in_aligned = &audio.in_l[..n];
    let tgt_aligned = &audio.target_l[lag..lag + n];
    let clk_phase_off = if model.pooled_q.post_mix > model.pooled_q.pre_mix {
        lag
    } else {
        0
    };
    let start = warmup.saturating_sub(lag).max(4).min(n);
    if n <= start + 32 {
        return Vec::new();
    }
    let pq = &model.pooled_q;
    let gamma = pq.gamma_bc.clamp(0.05, 1.0);
    let kappa = pq.kappa_h.clamp(0.0, 1.0);
    let z_hold = pq.zoh_hold_depth_48k();

    let op_zoh_only = OpNPreResolved::new_with_kappa(0.0, z_hold, kappa, 0.0, sample_rate_hz);
    let mut zoh_orth = vec![0.0_f64; n];
    let mut h0 = 0.0_f64;
    for t in 0..n {
        zoh_orth[t] = op_zoh_only
            .step_forward_frame(t + clk_phase_off, in_aligned[t], &mut h0)
            .0;
    }
    {
        let mut num = 0.0_f64;
        let mut den = 0.0_f64;
        for t in start..n {
            num += zoh_orth[t] * in_aligned[t];
            den += in_aligned[t] * in_aligned[t];
        }
        if den > 1.0e-12 {
            let g = num / den;
            for t in start..n {
                zoh_orth[t] -= g * in_aligned[t];
            }
        }
    }

    let n_scan = 512.min(n).max(start + 16).min(n);
    let project_2basis = |sig: &[f64]| -> Vec<f64> {
        let mut r = sig[..n_scan].to_vec();
        for basis in [in_aligned, zoh_orth.as_slice()] {
            let mut num = 0.0_f64;
            let mut den = 0.0_f64;
            for t in start..n_scan {
                num += r[t] * basis[t];
                den += basis[t] * basis[t];
            }
            if den > 1.0e-12 {
                let g = num / den;
                for t in start..n_scan {
                    r[t] -= g * basis[t];
                }
            }
        }
        r
    };
    let ry = project_2basis(tgt_aligned);
    let mut q_buf = vec![0.0_f64; n_scan];

    let mut grid: Vec<(f64, f64)> = Vec::with_capacity(240);
    let (lo_u, hi_u) = bounds_u;
    for idx in 0..236 {
        let beta = 0.25 + (idx as f64) * 0.05;
        let op = OpNPreResolved::new_with_kappa(gamma, z_hold, kappa, beta, sample_rate_hz);
        let mut held = 0.0_f64;
        for t in 0..n_scan {
            q_buf[t] = op
                .step_forward_frame(t + clk_phase_off, in_aligned[t], &mut held)
                .0;
        }
        let rq = project_2basis(&q_buf);
        let mut dot = 0.0_f64;
        let mut norm_q = 0.0_f64;
        for t in start..n_scan {
            dot += ry[t] * rq[t];
            norm_q += rq[t] * rq[t];
        }
        let score = if norm_q > 1.0e-15 && dot > 0.0 {
            (dot * dot) / norm_q
        } else {
            0.0
        };
        let uk = coords::enc_tanh(beta, 0.05, 15.95).clamp(lo_u, hi_u);
        grid.push((uk, score));
    }
    let mut peaks: Vec<(f64, f64)> = Vec::new();
    for i in 0..grid.len() {
        let is_peak = (i == 0 || grid[i].1 >= grid[i - 1].1)
            && (i + 1 == grid.len() || grid[i].1 >= grid[i + 1].1);
        if is_peak && grid[i].1 > 0.0 {
            peaks.push(grid[i]);
        }
    }
    peaks.sort_by(|a, b| b.1.total_cmp(&a.1));
    peaks.into_iter().take(5).map(|(u, _)| u).collect()
}
