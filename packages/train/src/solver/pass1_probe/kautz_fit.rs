//! Pass-1 $\mathcal{H}_2$-normalized Kautz basis synthesis, sub-bass to `0.9992` high-Q candidate
//! generation, and 2-pass OMP + Steiglitz–McBride stereo `2K × 2K` Cholesky modal fitting
//! (`ref[train.pipeline.physics-probe]`, `ref[dsp.op-m.init.log-octave-h2]`,
//! `ref[dsp.op-m.kautz.pole-extraction]`).

mod candidates;

#[cfg(test)]
use core::f64::consts::TAU;

use crate::linalg::cholesky::solve_uplo_adaptive_ridge;
use crate::wide_gram::{uplo_u_index, uplo_u_packed_len};

use super::super::model::{KautzPairF64, NUM_KAUTZ_PAIRS_ULTRA};
use super::super::pass2_opt::adjoints::kautz_host_onset_delay;
use super::kautz_varpro::select_multiregime_blocks;
use super::steiglitz_mcbride::steiglitz_mcbride_poles;
use super::zoh_conv::{host_pole_to_48k_zoh, kautz_48k_zoh_to_host, max_pass1_kautz_r_host};

pub use candidates::synth_kautz_unit_mode;
#[cfg(test)]
use candidates::{MAX_PASS1_KAUTZ_PEAK_GAIN, MIN_PHYS_KAUTZ_R_CEIL};
use candidates::{
    MAX_PASS1_KAUTZ_PROBE_FRAMES, MIN_BOUNDARY_POLE_R, MIN_KAUTZ_RESIDUE_NORM,
    kautz_sol_within_bibo_bounds, project_kautz_sol_bibo,
};
pub(crate) use candidates::{
    MAX_PASS1_KAUTZ_R, append_log_octave_h2_candidates, audible_kautz_theta_bounds,
    estimate_physical_kautz_r_ceil, poles_too_close,
};
pub(super) use candidates::{MIN_PASS1_KAUTZ_R, h2_norm_b_gamma};

/// Borrowed inputs for [`fit_joint_kautz_bank`].
pub(crate) struct KautzFitInputs<'a> {
    pub candidates: &'a [(f64, f64)],
    pub input_l: &'a [f64],
    pub input_r: &'a [f64],
    pub res_in_l: &'a [f64],
    pub res_in_r: &'a [f64],
    pub start: usize,
    pub k_limit: usize,
    pub sample_rate_hz: f64,
    pub r_max: f64,
    pub lock_prefix_lens: [usize; 2],
}

type JointKautzSurvivor = (KautzPairF64, Vec<f64>, Vec<f64>, f64, u8);

fn solve_joint_kautz_candidates(
    sanitized: &[(f64, f64, f64)],
    inp: &KautzFitInputs<'_>,
    blocks: &[(usize, usize)],
    lock_lens: [usize; 2],
) -> (Vec<KautzPairF64>, Vec<f64>, Vec<f64>, f64, [usize; 2]) {
    let (input_l, input_r, res_in_l, res_in_r, start) = (
        inp.input_l,
        inp.input_r,
        inp.res_in_l,
        inp.res_in_r,
        inp.start,
    );
    let n = input_l
        .len()
        .min(input_r.len())
        .min(res_in_l.len())
        .min(res_in_r.len());
    let fit_end = blocks.last().map_or(start, |&(_, be)| be.min(n));
    let k_act = sanitized.len();
    let m: usize = blocks.iter().map(|&(bs, be)| be.saturating_sub(bs)).sum();
    if k_act == 0 || fit_end <= start || m == 0 {
        return (
            Vec::new(),
            res_in_l[..n].to_vec(),
            res_in_r[..n].to_vec(),
            f64::INFINITY,
            [0, 0],
        );
    }

    let onset_host = kautz_host_onset_delay(16, inp.sample_rate_hz);
    let mut onset_fit_l = vec![0.0_f64; fit_end];
    let mut onset_fit_r = vec![0.0_f64; fit_end];
    if fit_end > onset_host {
        onset_fit_l[onset_host..fit_end].copy_from_slice(&input_l[..(fit_end - onset_host)]);
        onset_fit_r[onset_host..fit_end].copy_from_slice(&input_r[..(fit_end - onset_host)]);
    }

    let dim = 2 * k_act;
    let mut cols_l = Vec::with_capacity(dim);
    let mut cols_r = Vec::with_capacity(dim);
    let gather_blocks = |sig: &[f64], sign_scale: f64| -> Vec<f64> {
        let mut out = Vec::with_capacity(m);
        for &(bs, be) in blocks {
            for &v in &sig[bs..be] {
                out.push(sign_scale * v);
            }
        }
        out
    };
    for &(r_eff, th_eff, b_gamma) in sanitized {
        let scale = 2.0 * b_gamma;
        let (mr_l, mi_l) = synth_kautz_unit_mode(r_eff, th_eff, &onset_fit_l);
        let (mr_r, mi_r) = synth_kautz_unit_mode(r_eff, th_eff, &onset_fit_r);
        cols_l.push(gather_blocks(&mr_l, scale));
        cols_l.push(gather_blocks(&mi_l, -scale));
        cols_r.push(gather_blocks(&mr_r, scale));
        cols_r.push(gather_blocks(&mi_r, -scale));
    }

    let res_seg_l = gather_blocks(res_in_l, 1.0);
    let res_seg_r = gather_blocks(res_in_r, 1.0);
    let solve_side = |cols: &[Vec<f64>], res: &[f64]| -> Vec<f64> {
        let mut g_u = vec![0.0_f64; uplo_u_packed_len(dim)];
        let mut rhs = vec![0.0_f64; dim];
        let mut diag_sum = 0.0_f64;
        for c in 0..dim {
            let col_off = c * (c + 1) / 2;
            let cc = &cols[c];
            for r in 0..=c {
                let cr = &cols[r];
                let dot: f64 = (0..m).map(|t| cr[t] * cc[t]).sum();
                g_u[col_off + r] = dot;
                if r == c {
                    diag_sum += dot.max(0.0);
                }
            }
            rhs[c] = (0..m).map(|t| cc[t] * res[t]).sum();
        }
        let mean_diag = (diag_sum / (dim as f64)).max(0.0);
        // Compact refined pole banks (<= 8 pairs) need tighter ridge than dense 32-pole grids.
        let _ = uplo_u_index(0, 0);
        let (rel_ridge, min_ridge, max_ridge) = if sanitized.len() <= 8 {
            (1.0e-5, 1.0e-8, 1.0e-2)
        } else {
            (1.0e-3, 1.0e-6, 1.0e-1)
        };
        let mut ridge = (rel_ridge * mean_diag).clamp(min_ridge, max_ridge);
        let mut best_sol = vec![0.0_f64; dim];
        for _retry in 0..7 {
            if let Ok((sol, used)) = solve_uplo_adaptive_ridge(dim, &g_u, &rhs, &[], None, ridge) {
                if kautz_sol_within_bibo_bounds(&sol, sanitized) {
                    best_sol = sol;
                    break;
                }
                best_sol = project_kautz_sol_bibo(&sol, sanitized);
                ridge = (used * 10.0)
                    .max(ridge * 10.0)
                    .min(mean_diag.max(1.0) * 1.0e3);
            } else {
                break;
            }
        }
        best_sol
    };

    let coef_l = solve_side(&cols_l, &res_seg_l);
    let coef_r = solve_side(&cols_r, &res_seg_r);

    let mut survivors: Vec<JointKautzSurvivor> = Vec::with_capacity(k_act);
    for (idx, &(r_eff, th_eff, _b_gamma)) in sanitized.iter().enumerate() {
        let cl_re = coef_l[2 * idx];
        let cl_im = coef_l[2 * idx + 1];
        let cr_re = coef_r[2 * idx];
        let cr_im = coef_r[2 * idx + 1];
        if cl_re.hypot(cl_im) + cr_re.hypot(cr_im) <= MIN_KAUTZ_RESIDUE_NORM {
            continue;
        }
        let contrib_l: Vec<f64> = (0..m)
            .map(|t| cl_re * cols_l[2 * idx][t] + cl_im * cols_l[2 * idx + 1][t])
            .collect();
        let contrib_r: Vec<f64> = (0..m)
            .map(|t| cr_re * cols_r[2 * idx][t] + cr_im * cols_r[2 * idx + 1][t])
            .collect();
        let self_e: f64 = contrib_l.iter().map(|v| v * v).sum::<f64>()
            + contrib_r.iter().map(|v| v * v).sum::<f64>();
        let bucket = if idx < lock_lens[0] {
            0_u8
        } else if idx < lock_lens[1] {
            1_u8
        } else {
            2_u8
        };
        let (r_48k, th_48k) = host_pole_to_48k_zoh(r_eff, th_eff, inp.sample_rate_hz);
        survivors.push((
            KautzPairF64 {
                r_low: r_48k,
                onset_delay_samp: 16,
                c_cross: 0.0,
                theta: th_48k,
                b_gamma: h2_norm_b_gamma(r_48k),
                c_re_l: cl_re,
                c_im_l: cl_im,
                c_re_r: cr_re,
                c_im_r: cr_im,
            },
            contrib_l,
            contrib_r,
            self_e,
            bucket,
        ));
    }
    if survivors.is_empty() {
        return (
            Vec::new(),
            res_in_l[..n].to_vec(),
            res_in_r[..n].to_vec(),
            f64::INFINITY,
            [0, 0],
        );
    }

    // Order surviving pairs into nested tier prefixes (`0..8` Lite, `0..12` Full, `0..24` Pro,
    // `0..32` Ultra) strictly bucket-by-bucket (`0`: locked Lite, `1`: locked Full, `2`: upper)
    // by non-negative scalar OMP projection gain `<rem, c>^2 / ||c||^2`.
    let mut rem_l = res_seg_l;
    let mut rem_r = res_seg_r;
    let mut used = vec![false; survivors.len()];
    let mut accepted = Vec::with_capacity(survivors.len());
    let mut bucket_counts = [0_usize; 3];
    for target_bucket in 0..=2_u8 {
        loop {
            let mut best_i = None;
            let mut best_alpha = 0.0_f64;
            let mut best_gain = -1.0_f64;
            for (i, (_, cl, cr, self_e, bucket)) in survivors.iter().enumerate() {
                if used[i] || *bucket != target_bucket {
                    continue;
                }
                let dot: f64 = (0..m).map(|t| rem_l[t] * cl[t] + rem_r[t] * cr[t]).sum();
                let (alpha, gain) = if *self_e > 1.0e-18 {
                    let a = dot / self_e;
                    (a, a * dot)
                } else {
                    (0.0, 0.0)
                };
                if gain > best_gain {
                    best_gain = gain;
                    best_alpha = alpha;
                    best_i = Some(i);
                }
            }
            let Some(pick) = best_i else {
                break;
            };
            used[pick] = true;
            if best_alpha != 0.0 {
                for t in 0..m {
                    rem_l[t] -= best_alpha * survivors[pick].1[t];
                    rem_r[t] -= best_alpha * survivors[pick].2[t];
                }
            }
            accepted.push(survivors[pick].0);
            bucket_counts[target_bucket as usize] += 1;
        }
    }

    let mut onset_full_l = vec![0.0_f64; n];
    let mut onset_full_r = vec![0.0_f64; n];
    if n > onset_host {
        onset_full_l[onset_host..n].copy_from_slice(&input_l[..(n - onset_host)]);
        onset_full_r[onset_host..n].copy_from_slice(&input_r[..(n - onset_host)]);
    }
    let mut out_l = res_in_l[..n].to_vec();
    let mut out_r = res_in_r[..n].to_vec();
    for pair in &accepted {
        let (r_h, th_h) = kautz_48k_zoh_to_host(pair.r_low, pair.theta, inp.sample_rate_hz);
        let (mr_l, mi_l) = synth_kautz_unit_mode(r_h, th_h, &onset_full_l);
        let (mr_r, mi_r) = synth_kautz_unit_mode(r_h, th_h, &onset_full_r);
        let scale = 2.0 * h2_norm_b_gamma(r_h);
        for t in 0..n {
            out_l[t] -= scale * (pair.c_re_l * mr_l[t] - pair.c_im_l * mi_l[t]);
            out_r[t] -= scale * (pair.c_re_r * mr_r[t] - pair.c_im_r * mi_r[t]);
        }
    }
    let after_e: f64 = out_l[start..n]
        .iter()
        .zip(&out_r[start..n])
        .map(|(a, b)| a * a + b * b)
        .sum();
    let kept_lock0 = bucket_counts[0];
    let kept_lock1 = kept_lock0 + bucket_counts[1];
    (accepted, out_l, out_r, after_e, [kept_lock0, kept_lock1])
}

fn check_kautz_full_and_chunks(
    inp: &KautzFitInputs<'_>,
    out_l: &[f64],
    out_r: &[f64],
    after_e: f64,
    before_e: f64,
    fit_end: usize,
) -> Result<(), Option<(usize, usize)>> {
    let n = out_l.len().min(out_r.len());
    let start = inp.start;
    if n <= start {
        return Ok(());
    }
    let span = n - start;
    let short_covered = n < 8_192 && fit_end >= n;
    let max_after = if short_covered {
        before_e * 0.995
    } else {
        before_e * 0.985
    };
    let chunk_len = span.clamp(1, 4_096);
    let n_chunks = span.div_ceil(chunk_len).max(1);
    let mean_chunk_e = before_e / (n_chunks as f64);

    let mut worst_excess = 0.0_f64;
    let mut worst_chunk = None;
    let mut cs = start;
    while cs < n {
        let ce = (cs + chunk_len).min(n);
        let mut res_in_chunk_e = 0.0_f64;
        let mut kautz_chunk_e = 0.0_f64;
        for t in cs..ce {
            let rl = inp.res_in_l[t];
            let rr = inp.res_in_r[t];
            let pl = rl - out_l[t];
            let pr = rr - out_r[t];
            res_in_chunk_e += rl * rl + rr * rr;
            kautz_chunk_e += pl * pl + pr * pr;
        }
        let excess = kautz_chunk_e - (2.25 * res_in_chunk_e + 0.05 * mean_chunk_e);
        if !kautz_chunk_e.is_finite() || excess > worst_excess {
            worst_excess = if excess.is_finite() {
                excess
            } else {
                f64::INFINITY
            };
            worst_chunk = Some((cs, ce));
        }
        cs = ce;
    }

    if worst_chunk.is_some() || !after_e.is_finite() || after_e >= max_after {
        Err(worst_chunk)
    } else {
        Ok(())
    }
}

fn worst_chunk_offender_idx(
    acc: &[KautzPairF64],
    inp: &KautzFitInputs<'_>,
    cs: usize,
    ce: usize,
) -> usize {
    let onset_host = kautz_host_onset_delay(16, inp.sample_rate_hz);
    let mut onset_l = vec![0.0_f64; ce];
    let mut onset_r = vec![0.0_f64; ce];
    if ce > onset_host {
        onset_l[onset_host..ce].copy_from_slice(&inp.input_l[..(ce - onset_host)]);
        onset_r[onset_host..ce].copy_from_slice(&inp.input_r[..(ce - onset_host)]);
    }
    let mut worst_idx = acc.len().saturating_sub(1);
    let mut worst_e = -1.0_f64;
    for (idx, pair) in acc.iter().enumerate() {
        let (r_h, th_h) = kautz_48k_zoh_to_host(pair.r_low, pair.theta, inp.sample_rate_hz);
        let (mr_l, mi_l) = synth_kautz_unit_mode(r_h, th_h, &onset_l);
        let (mr_r, mi_r) = synth_kautz_unit_mode(r_h, th_h, &onset_r);
        let scale = 2.0 * h2_norm_b_gamma(r_h);
        let mut e = 0.0_f64;
        for t in cs..ce {
            let yl = scale * (pair.c_re_l * mr_l[t] - pair.c_im_l * mi_l[t]);
            let yr = scale * (pair.c_re_r * mr_r[t] - pair.c_im_r * mi_r[t]);
            e += yl * yl + yr * yr;
        }
        if !e.is_finite() || e > worst_e {
            worst_e = if e.is_finite() { e } else { f64::INFINITY };
            worst_idx = idx;
        }
    }
    worst_idx
}

type ValidatedKautzSol = (Vec<KautzPairF64>, Vec<f64>, Vec<f64>, f64, [usize; 2]);

fn validate_and_prune_kautz_bank(
    sol: ValidatedKautzSol,
    inp: &KautzFitInputs<'_>,
    blocks: &[(usize, usize)],
    before_e: f64,
    fit_end: usize,
) -> Option<ValidatedKautzSol> {
    let (mut acc, mut out_l, mut out_r, mut err, mut locks) = sol;
    if acc.is_empty() {
        return None;
    }
    let mut worst_chunk =
        match check_kautz_full_and_chunks(inp, &out_l, &out_r, err, before_e, fit_end) {
            Ok(()) => return Some((acc, out_l, out_r, err, locks)),
            Err(wc) => wc,
        };

    while acc.len() > 1 {
        let drop_idx = match worst_chunk {
            Some((cs, ce)) => worst_chunk_offender_idx(&acc, inp, cs, ce),
            None => acc.len() - 1,
        };
        acc.remove(drop_idx);
        if drop_idx < locks[0] {
            locks[0] -= 1;
        }
        if drop_idx < locks[1] {
            locks[1] -= 1;
        }
        let poles: Vec<(f64, f64, f64)> = acc
            .iter()
            .map(|p| {
                let (r_h, th_h) = kautz_48k_zoh_to_host(p.r_low, p.theta, inp.sample_rate_hz);
                (r_h, th_h, h2_norm_b_gamma(r_h))
            })
            .collect();
        let (next_acc, next_ol, next_or, next_err, next_locks) =
            solve_joint_kautz_candidates(&poles, inp, blocks, locks);
        if next_acc.is_empty() {
            return None;
        }
        acc = next_acc;
        out_l = next_ol;
        out_r = next_or;
        err = next_err;
        locks = next_locks;
        match check_kautz_full_and_chunks(inp, &out_l, &out_r, err, before_e, fit_end) {
            Ok(()) => return Some((acc, out_l, out_r, err, locks)),
            Err(wc) => worst_chunk = wc,
        }
    }
    None
}

/// Fits a 2-pass OMP + Steiglitz–McBride refined `2K × 2K` joint stereo Kautz bank (up to `32`
/// pairs, `r_low in [0.25, r_max]`, `dr = 0.0`) on the `t >= 16` onset residual
/// (`ref[train.pipeline.physics-probe]`, `ref[dsp.op-m.kautz.pole-extraction]`).
pub(crate) fn fit_joint_kautz_bank(
    inp: &KautzFitInputs<'_>,
) -> (Vec<KautzPairF64>, Vec<f64>, Vec<f64>) {
    let (candidates, input_l, input_r, res_in_l, res_in_r, start, k_limit) = (
        inp.candidates,
        inp.input_l,
        inp.input_r,
        inp.res_in_l,
        inp.res_in_r,
        inp.start,
        inp.k_limit,
    );
    let n = input_l
        .len()
        .min(input_r.len())
        .min(res_in_l.len())
        .min(res_in_r.len());
    let k_cap = k_limit.min(NUM_KAUTZ_PAIRS_ULTRA);
    let k_cand = candidates.len().min(k_cap);
    if k_cand == 0 || n <= start + 8 {
        return (Vec::new(), res_in_l[..n].to_vec(), res_in_r[..n].to_vec());
    }

    let blocks = select_multiregime_blocks(res_in_l, res_in_r, start, MAX_PASS1_KAUTZ_PROBE_FRAMES);
    let fit_end = blocks.last().map_or(start, |&(_, be)| be.min(n));
    let before_e: f64 = res_in_l[start..n]
        .iter()
        .zip(&res_in_r[start..n])
        .map(|(a, b)| a * a + b * b)
        .sum();
    if before_e <= 1.0e-18 || blocks.is_empty() {
        return (Vec::new(), res_in_l[..n].to_vec(), res_in_r[..n].to_vec());
    }

    let sr = inp.sample_rate_hz;
    let is_48k = sr.is_finite() && (sr - 48_000.0).abs() <= 1.0e-6;
    let (th_min, th_max) = audible_kautz_theta_bounds(sr);
    let r_zoh_max = max_pass1_kautz_r_host(sr, MAX_PASS1_KAUTZ_R);
    let r_cap = if (inp.r_max - MAX_PASS1_KAUTZ_R).abs() <= 1.0e-12 {
        r_zoh_max
    } else {
        inp.r_max.clamp(MIN_PASS1_KAUTZ_R, r_zoh_max)
    };
    let sanitize = |r: f64, theta: f64| -> Option<(f64, f64, f64)> {
        if r.is_finite()
            && theta.is_finite()
            && r > 0.0
            && theta <= th_max
            && !(theta <= th_min + 1.0e-4 && r < MIN_BOUNDARY_POLE_R)
        {
            let th_eff = theta.clamp(th_min, th_max);
            let mut r_eff = r.clamp(MIN_PASS1_KAUTZ_R, r_cap);
            if !is_48k {
                let (r_48k, th_48k) = host_pole_to_48k_zoh(r_eff, th_eff, sr);
                r_eff = kautz_48k_zoh_to_host(r_48k, th_48k, sr).0;
            }
            Some((r_eff, th_eff, h2_norm_b_gamma(r_eff)))
        } else {
            None
        }
    };

    let lock_req0 = inp.lock_prefix_lens[0]
        .min(inp.lock_prefix_lens[1])
        .min(k_cand);
    let lock_req1 = inp.lock_prefix_lens[1].min(k_cand);
    let mut base_poles: Vec<(f64, f64, f64)> = Vec::with_capacity(k_cand);
    let (mut base_lock0, mut base_lock1) = (0_usize, 0_usize);
    for (idx, &(r, th)) in candidates.iter().take(k_cand).enumerate() {
        if let Some(s) = sanitize(r, th) {
            if idx < lock_req0 {
                base_lock0 += 1;
            }
            if idx < lock_req1 {
                base_lock1 += 1;
            }
            base_poles.push(s);
        }
    }
    if base_poles.is_empty() {
        return (Vec::new(), res_in_l[..n].to_vec(), res_in_r[..n].to_vec());
    }

    // Pass A (OMP Stage 1): Solve joint Cholesky across initial candidate bank & validate chunks.
    let sol_a = solve_joint_kautz_candidates(&base_poles, inp, &blocks, [base_lock0, base_lock1]);
    let valid_a = validate_and_prune_kautz_bank(sol_a, inp, &blocks, before_e, fit_end);
    let (acc_a, err_a, kept_locks, mut best) = match valid_a {
        Some((acc, out_l, out_r, err, locks)) => {
            (acc.clone(), err, locks, Some((acc, out_l, out_r, err)))
        }
        None => (Vec::new(), before_e, [0, 0], None),
    };

    // Pass B (OMP Stage 2 + Steiglitz–McBride residual refinement): keep top modes from Pass A,
    // extract missed poles only when Pass A leaves substantial (> 5%) residual energy, and
    // re-solve joint 2K x 2K Cholesky cleanly.
    if err_a > 0.05 * before_e && k_cap >= 2 && !acc_a.is_empty() && fit_end > 24 {
        let keep_n = acc_a.len().min((k_cap / 2).max(kept_locks[1]).max(1));
        let onset_host = kautz_host_onset_delay(16, inp.sample_rate_hz);
        let mut onset_sm_l = vec![0.0_f64; fit_end];
        let mut onset_sm_r = vec![0.0_f64; fit_end];
        if fit_end > onset_host {
            onset_sm_l[onset_host..fit_end].copy_from_slice(&input_l[..(fit_end - onset_host)]);
            onset_sm_r[onset_host..fit_end].copy_from_slice(&input_r[..(fit_end - onset_host)]);
        }

        let acc_a_host: Vec<(f64, f64, f64)> = acc_a[..keep_n]
            .iter()
            .map(|p| {
                let (r_h, th_h) = kautz_48k_zoh_to_host(p.r_low, p.theta, inp.sample_rate_hz);
                (r_h, th_h, h2_norm_b_gamma(r_h))
            })
            .collect();
        let (_, res_mid_l, res_mid_r, _, _) = solve_joint_kautz_candidates(
            &acc_a_host,
            inp,
            &blocks,
            [kept_locks[0].min(keep_n), kept_locks[1].min(keep_n)],
        );
        let (sm_s, sm_e) = blocks
            .iter()
            .copied()
            .max_by(|&(s1, e1), &(s2, e2)| {
                let en1: f64 = res_mid_l[s1..e1]
                    .iter()
                    .zip(&res_mid_r[s1..e1])
                    .map(|(a, b)| a * a + b * b)
                    .sum();
                let en2: f64 = res_mid_l[s2..e2]
                    .iter()
                    .zip(&res_mid_r[s2..e2])
                    .map(|(a, b)| a * a + b * b)
                    .sum();
                en1.total_cmp(&en2)
            })
            .unwrap_or((start, fit_end));
        let sm_len = sm_e.min(sm_s + 16_384);
        let sm_order = (k_cap - keep_n).clamp(2, 16);
        let mut combined = acc_a_host;
        for (r, th) in steiglitz_mcbride_poles(
            &onset_sm_l[sm_s..sm_len],
            &res_mid_l[sm_s..sm_len],
            sm_order,
            4,
        )
        .into_iter()
        .chain(steiglitz_mcbride_poles(
            &onset_sm_r[sm_s..sm_len],
            &res_mid_r[sm_s..sm_len],
            sm_order,
            4,
        )) {
            if combined.len() >= k_cap {
                break;
            }
            if let Some(s) = sanitize(r, th)
                && !combined
                    .iter()
                    .any(|&(pr, pt, _)| poles_too_close(pr, pt, s.0, s.1))
            {
                combined.push(s);
            }
        }
        for s in base_poles.drain(..) {
            if combined.len() >= k_cap {
                break;
            }
            if !combined
                .iter()
                .any(|&(pr, pt, _)| poles_too_close(pr, pt, s.0, s.1))
            {
                combined.push(s);
            }
        }
        if combined.len() > acc_a.len().min(keep_n) {
            let sol_b = solve_joint_kautz_candidates(
                &combined,
                inp,
                &blocks,
                [kept_locks[0].min(keep_n), kept_locks[1].min(keep_n)],
            );
            if let Some((acc_b, out_bl, out_br, err_b, _)) =
                validate_and_prune_kautz_bank(sol_b, inp, &blocks, before_e, fit_end)
            {
                let cur_best_err = best.as_ref().map_or(before_e * 0.985, |b| b.3);
                if err_b < cur_best_err && !acc_b.is_empty() {
                    best = Some((acc_b, out_bl, out_br, err_b));
                }
            }
        }
    }

    if let Some((acc, out_l, out_r, _)) = best {
        (acc, out_l, out_r)
    } else {
        (Vec::new(), res_in_l[..n].to_vec(), res_in_r[..n].to_vec())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_kautz_2pass_omp_recovers_r0999_and_50hz_modes() {
        let n = 8_192_usize;
        let sr = 48_000.0_f64;
        let mut x = vec![0.0_f64; n];
        let mut seed = 0x5555_AAAA_1111_9999_u64;
        for v in &mut x {
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            *v = 2.0 * (((seed >> 33) as f64) / ((1_u64 << 31) as f64)) - 1.0;
        }

        let mut onset_x = vec![0.0_f64; n];
        onset_x[16..].copy_from_slice(&x[..(n - 16)]);

        let (r1, th1) = (0.9990_f64, TAU * 1_400.0 / sr);
        let (r2, th2) = (0.995_f64, TAU * 50.0 / sr);
        let (mr1, mi1) = synth_kautz_unit_mode(r1, th1, &onset_x);
        let (mr2, mi2) = synth_kautz_unit_mode(r2, th2, &onset_x);
        let s1 = 2.0 * h2_norm_b_gamma(r1);
        let s2 = 2.0 * h2_norm_b_gamma(r2);
        let mut y = vec![0.0_f64; n];
        for t in 0..n {
            y[t] = s1 * (0.4 * mr1[t] - 0.15 * mi1[t]) + s2 * (-0.35 * mr2[t] + 0.2 * mi2[t]);
        }

        let mut cands = vec![(r1, th1)];
        append_log_octave_h2_candidates(&mut cands, sr, 24);
        let (accepted, res_l, _) = fit_joint_kautz_bank(&KautzFitInputs {
            candidates: &cands,
            input_l: &x,
            input_r: &x,
            res_in_l: &y,
            res_in_r: &y,
            start: 32,
            k_limit: 24,
            sample_rate_hz: sr,
            r_max: MAX_PASS1_KAUTZ_R,
            lock_prefix_lens: [0, 0],
        });
        assert!(!accepted.is_empty());
        assert!(accepted.iter().any(|p| p.r_low > 0.997));
        let y_e: f64 = y[32..].iter().map(|v| v * v).sum();
        let r_e: f64 = res_l[32..].iter().map(|v| v * v).sum();
        assert!(
            r_e / y_e < 0.05,
            "2-pass Kautz OMP residual ratio={}",
            r_e / y_e
        );

        // Unexcited r = 0.9992 pole on a short ill-conditioned window obeys the BIBO peak-gain bound.
        let short_n = 256_usize;
        let short_x: Vec<f64> = (0..short_n)
            .map(|i| 0.25 * (TAU * 220.0 * (i as f64) / sr).sin())
            .collect();
        let short_y: Vec<f64> = short_x.iter().map(|&v| 0.8 * v).collect();
        let mut cands_bibo = vec![(0.9992_f64, TAU * 13_300.0 / sr)];
        append_log_octave_h2_candidates(&mut cands_bibo, sr, 16);
        let (acc_bibo, _, _) = fit_joint_kautz_bank(&KautzFitInputs {
            candidates: &cands_bibo,
            input_l: &short_x,
            input_r: &short_x,
            res_in_l: &short_y,
            res_in_r: &short_y,
            start: 16,
            k_limit: 16,
            sample_rate_hz: sr,
            r_max: MAX_PASS1_KAUTZ_R,
            lock_prefix_lens: [0, 0],
        });
        for p in &acc_bibo {
            let peak_l = 2.0 * p.b_gamma * p.c_re_l.hypot(p.c_im_l) / (1.0 - p.r_low).max(1.0e-6);
            assert!(
                peak_l <= MAX_PASS1_KAUTZ_PEAK_GAIN + 1.0e-9,
                "kautz peak_l={peak_l} exceeded {MAX_PASS1_KAUTZ_PEAK_GAIN}"
            );
        }

        // Physical r_max estimation: continuous or long-tail stays MAX_PASS1_KAUTZ_R, while short-decay
        // gaps derive a bounded ceiling < 0.9985; ultrasonic (> 19.5 kHz) candidates are rejected.
        assert_eq!(
            estimate_physical_kautz_r_ceil(&x, &x, &y, &y, 32, sr),
            MAX_PASS1_KAUTZ_R
        );
        let mut dry_g = vec![0.0_f64; 16_384];
        let mut tgt_short = vec![0.0_f64; 16_384];
        let mut tgt_long = vec![0.0_f64; 16_384];
        for i in 0..16_384 {
            if !(2_400..12_000).contains(&i) {
                let s = 0.3 * (TAU * 350.0 * (i as f64) / sr).sin();
                dry_g[i] = s;
                tgt_short[i] = s;
                tgt_long[i] = s;
            } else {
                tgt_short[i] = if i < 2_600 { 1.0e-2 } else { 0.0 };
                tgt_long[i] = 0.02 * (-((i - 2_400) as f64) / 3_500.0).exp();
            }
        }
        let r_short =
            estimate_physical_kautz_r_ceil(&dry_g, &dry_g, &tgt_short, &tgt_short, 32, sr);
        let r_long = estimate_physical_kautz_r_ceil(&dry_g, &dry_g, &tgt_long, &tgt_long, 32, sr);
        assert!(
            (MIN_PHYS_KAUTZ_R_CEIL..0.9985).contains(&r_short),
            "r_short={r_short}"
        );
        let tgt_short_dc: Vec<f64> = tgt_short.iter().map(|&v| v + 0.08).collect();
        let r_short_dc =
            estimate_physical_kautz_r_ceil(&dry_g, &dry_g, &tgt_short_dc, &tgt_short_dc, 32, sr);
        assert!(
            (MIN_PHYS_KAUTZ_R_CEIL..0.9985).contains(&r_short_dc),
            "r_short_dc={r_short_dc}"
        );
        assert_eq!(r_long, MAX_PASS1_KAUTZ_R);

        let th_ultra = TAU * 22_000.0 / sr;
        let lock_cands = vec![(0.95_f64, TAU * 250.0 / sr), (0.9992, th_ultra), (r1, th1)];
        let (acc_locked, _, _) = fit_joint_kautz_bank(&KautzFitInputs {
            candidates: &lock_cands,
            input_l: &x,
            input_r: &x,
            res_in_l: &y,
            res_in_r: &y,
            start: 32,
            k_limit: 8,
            sample_rate_hz: sr,
            r_max: r_short,
            lock_prefix_lens: [1, 2],
        });
        assert!(
            acc_locked
                .iter()
                .all(|p| p.theta < th_ultra && p.r_low <= r_short + 1.0e-12)
        );
        if !acc_locked.is_empty() {
            assert!(
                (acc_locked[0].theta - TAU * 250.0 / sr).abs() < 1.0e-3
                    || acc_locked[0].theta == th1
            );
        }
    }

    #[test]
    fn test_kautz_full_signal_chunk_guard_rejects_nonlinear_distortion_blowup() {
        let n = 16_384_usize;
        let sr = 48_000.0_f64;
        let mut x = vec![0.0_f64; n];
        let mut hp = 0.0_f64;
        let hp_a = 1.0 - (-TAU * 720.0 / sr).exp();
        let mut nl_res = vec![0.0_f64; n];
        for t in 0..n {
            let s = (t as f64) / sr;
            let env = if (4_096..8_192).contains(&t) {
                0.0
            } else {
                0.6 + 0.4 * (TAU * 3.0 * s).sin()
            };
            let v = env * (0.5 * (TAU * 180.0 * s).sin() + 0.3 * (TAU * 1_100.0 * s).cos());
            x[t] = v;
            hp += hp_a * (v - hp);
            nl_res[t] = (4.0 * (v - hp)).tanh() - 0.85 * v;
        }
        let mut cands = vec![(0.994_f64, TAU * 20.0 / sr)];
        append_log_octave_h2_candidates(&mut cands, sr, 24);
        let inp = KautzFitInputs {
            candidates: &cands,
            input_l: &x,
            input_r: &x,
            res_in_l: &nl_res,
            res_in_r: &nl_res,
            start: 32,
            k_limit: 24,
            sample_rate_hz: sr,
            r_max: MAX_PASS1_KAUTZ_R,
            lock_prefix_lens: [0, 0],
        };
        let (acc, out_l, _) = fit_joint_kautz_bank(&inp);
        let before_e: f64 = nl_res[32..].iter().map(|v| 2.0 * v * v).sum();
        let n_chunks = (n - 32).div_ceil(4_096);
        let mean_chunk_e = before_e / (n_chunks as f64);
        for cs in (32..n).step_by(4_096) {
            let ce = (cs + 4_096).min(n);
            let res_in_ce: f64 = nl_res[cs..ce].iter().map(|v| 2.0 * v * v).sum();
            let kautz_ce: f64 = (cs..ce)
                .map(|t| {
                    let p = nl_res[t] - out_l[t];
                    2.0 * p * p
                })
                .sum();
            assert!(
                kautz_ce <= 2.25 * res_in_ce + 0.05 * mean_chunk_e + 1.0e-12,
                "acc_len={} cs={cs} kautz_ce={kautz_ce} res_in_ce={res_in_ce}",
                acc.len()
            );
        }
    }
}
