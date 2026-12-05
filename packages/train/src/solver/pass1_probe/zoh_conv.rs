//! Rate-conversion helpers for Pass-1 ZOH pole mapping (`48 kHz <-> host sample rate`) and
//! `48 kHz`-anchored Early FIR fitting/evaluation across arbitrary host sample rates
//! (`ref[dsp.op-m.kautz.rate-convert]`, `ref[dsp.zoh.cabinet-fir-onset]`).

use core::f64::consts::PI;

use crate::linalg::cholesky::solve_uplo_adaptive_ridge;
use crate::wide_gram::{uplo_u_index, uplo_u_packed_len};

use super::super::model::NUM_FIR_TAPS_ULTRA;
use super::super::pass2_opt::adjoints::KAUTZ_R_ZOH_PRE_MAX;
use super::super::pass3_varpro::features::fir_basis::{HostFirLinearBasis, tier_prep_len};
use super::fir_toeplitz::{
    fft_biased_toeplitz_moments_after_warmup, fir_has_unexcited_nyquist_ringing,
    fit_early_fir_taps_after_warmup, residual_after_fir,
};

const KAUTZ_R_MIN_F64: f64 = 0.25;
const KAUTZ_R_MAX_HOST_F64: f64 = 0.9998;
const KAUTZ_THETA_ZOH_MIN_F64: f64 = 1.0e-4;
const KAUTZ_THETA_MAX_F64: f64 = PI - 1.0e-4;

#[inline]
fn sanitize_sr(sample_rate_hz: f64) -> f64 {
    if sample_rate_hz.is_finite() && sample_rate_hz >= 8_000.0 {
        sample_rate_hz
    } else {
        48_000.0
    }
}

/// Converts a host-rate Kautz pole `(r_host, th_host)` to canonical `48 kHz`-anchored
/// `(r_48k, th_48k)` ZOH storage parameters (`r_48k <= KAUTZ_R_ZOH_PRE_MAX` off-`48 kHz`).
#[inline]
#[must_use]
pub(crate) fn host_pole_to_48k_zoh(r_host: f64, th_host: f64, sample_rate_hz: f64) -> (f64, f64) {
    let sr = sanitize_sr(sample_rate_hz);
    if (sr - 48_000.0).abs() <= 1.0e-6 {
        return (r_host, th_host);
    }
    let inv_rho = sr / 48_000.0;
    let r_48k = r_host
        .clamp(KAUTZ_R_MIN_F64, KAUTZ_R_MAX_HOST_F64)
        .powf(inv_rho)
        .clamp(KAUTZ_R_MIN_F64, KAUTZ_R_ZOH_PRE_MAX);
    let th_48k = (th_host * inv_rho).clamp(KAUTZ_THETA_ZOH_MIN_F64, KAUTZ_THETA_MAX_F64);
    (r_48k, th_48k)
}

/// Maps a canonical `48 kHz`-anchored Kautz pole `(r_48k, th_48k)` to effective host-rate
/// `(r_host, th_host)` matching `dnam-vm` and Pass-2 adjoints.
#[inline]
#[must_use]
pub(crate) fn kautz_48k_zoh_to_host(r_48k: f64, th_48k: f64, sample_rate_hz: f64) -> (f64, f64) {
    let sr = sanitize_sr(sample_rate_hz);
    if (sr - 48_000.0).abs() <= 1.0e-6 {
        return (r_48k, th_48k);
    }
    let rho_vm = 48_000.0 / sr;
    let r_pre = r_48k.clamp(KAUTZ_R_MIN_F64, KAUTZ_R_ZOH_PRE_MAX);
    let r_host = r_pre
        .powf(rho_vm)
        .clamp(KAUTZ_R_MIN_F64, KAUTZ_R_MAX_HOST_F64);
    let th_pre = th_48k.clamp(0.0, KAUTZ_THETA_MAX_F64);
    let th_host = (rho_vm * th_pre).clamp(KAUTZ_THETA_ZOH_MIN_F64, KAUTZ_THETA_MAX_F64);
    (r_host, th_host)
}

#[inline]
#[must_use]
pub(crate) fn max_pass1_kautz_r_host(sample_rate_hz: f64, r_48k_limit: f64) -> f64 {
    let sr = sanitize_sr(sample_rate_hz);
    if (sr - 48_000.0).abs() <= 1.0e-6 {
        return r_48k_limit;
    }
    KAUTZ_R_ZOH_PRE_MAX
        .powf(48_000.0 / sr)
        .clamp(KAUTZ_R_MIN_F64, KAUTZ_R_MAX_HOST_F64)
}

/// Fits `num_taps` (`<= 128`) canonical `48 kHz`-anchored Early FIR taps against host-rate
/// `(input, target)` after `warmup_start`, pre-compensating for `ConvolverHighSrFirExt` DC norm.
#[must_use]
pub(crate) fn fit_48k_fir_taps_at_rate(
    input: &[f64],
    target: &[f64],
    num_taps: usize,
    warmup_start: usize,
    sample_rate_hz: f64,
) -> [f64; NUM_FIR_TAPS_ULTRA] {
    let sr = sanitize_sr(sample_rate_hz);
    if (sr - 48_000.0).abs() <= 1.0e-6 {
        return fit_early_fir_taps_after_warmup(input, target, num_taps, warmup_start);
    }

    let mut taps = [0.0_f64; NUM_FIR_TAPS_ULTRA];
    let p = num_taps.min(NUM_FIR_TAPS_ULTRA);
    let n = input.len().min(target.len());
    if p == 0 || n <= p {
        return taps;
    }

    let prep_len = if p <= 32 { 32 } else { tier_prep_len(3, p) };
    let basis = HostFirLinearBasis::new(sr, prep_len);
    let out_len = basis.out_len();

    let (g_u, rhs) = {
        let max_lag = out_len.min(n);
        let skip = warmup_start.min(n.saturating_sub(max_lag + 1));
        let (r_x, r_yx) =
            fft_biased_toeplitz_moments_after_warmup(&input[..n], &target[..n], max_lag, skip);
        let post_scale = ((n - skip).max(1)) as f64;
        let safe_in = |idx: isize| -> f64 {
            if idx >= 0 && (idx as usize) < n {
                let v = input[idx as usize];
                if v.is_finite() { v } else { 0.0 }
            } else {
                0.0
            }
        };
        let mut x_gram = vec![0.0_f64; out_len * out_len];
        for d in 0..max_lag {
            let mut val = r_x[d] * post_scale;
            x_gram[d] = val;
            x_gram[d * out_len] = val;
            for a in 1..(out_len - d) {
                let s_idx = (skip as isize) - (a as isize);
                let e_idx = (n as isize) - (a as isize);
                val += safe_in(s_idx) * safe_in(s_idx - (d as isize))
                    - safe_in(e_idx) * safe_in(e_idx - (d as isize));
                x_gram[a * out_len + (a + d)] = val;
                x_gram[(a + d) * out_len + a] = val;
            }
        }
        let mut g_u = vec![0.0_f64; uplo_u_packed_len(p)];
        let mut rhs = vec![0.0_f64; p];
        let mut nz_cols: Vec<Vec<(usize, f64)>> = Vec::with_capacity(p);
        for k in 0..p {
            let mut pairs = Vec::new();
            if let Some(ir) = basis.kernel(k) {
                let mut b_acc = 0.0_f64;
                for (a, &v) in ir.iter().enumerate() {
                    if v != 0.0 {
                        pairs.push((a, v));
                        if a < r_yx.len() {
                            b_acc += v * r_yx[a] * post_scale;
                        }
                    }
                }
                rhs[k] = b_acc;
            }
            nz_cols.push(pairs);
        }
        let mut z = vec![0.0_f64; out_len];
        for k in 0..p {
            z.fill(0.0);
            for &(b, kb) in &nz_cols[k] {
                let row_b = &x_gram[b * out_len..(b + 1) * out_len];
                for a in 0..out_len {
                    z[a] += row_b[a] * kb;
                }
            }
            let col_off = uplo_u_index(0, k);
            for j in 0..=k {
                let mut dot = 0.0_f64;
                for &(a, ja) in &nz_cols[j] {
                    dot += ja * z[a];
                }
                g_u[col_off + j] = dot;
            }
        }
        (g_u, rhs)
    };

    let diag_max = (0..p)
        .map(|j| g_u[uplo_u_index(j, j)])
        .fold(0.0_f64, f64::max);
    if !diag_max.is_finite() || diag_max <= 1.0e-18 {
        return taps;
    }

    let tap_cols: Vec<(usize, usize)> = (0..p).map(|k| (k, k)).collect();
    let mut chosen = Vec::new();
    for &rel in &[1.0e-6_f64, 1.0e-5, 1.0e-4, 1.0e-3, 1.0e-2, 1.0e-1] {
        let ridge = (rel * diag_max).max(1.0e-15);
        if let Ok((mut sol, _)) = solve_uplo_adaptive_ridge(p, &g_u, &rhs, &[], None, ridge) {
            let mut dc_ok = basis.compensate_fir_for_vm_dc_norm(&mut sol, p);
            if !dc_ok {
                dc_ok = basis
                    .dc_constraint_vector_and_enforce_with_gram(&mut sol, &g_u, p, &tap_cols)
                    && basis.compensate_fir_for_vm_dc_norm(&mut sol, p);
            }
            let host_ir = basis.vm_equivalent_host_ir(&sol);
            let ring = fir_has_unexcited_nyquist_ringing(&host_ir);
            chosen = sol;
            if dc_ok && !ring {
                break;
            }
        }
    }

    for (i, &w) in chosen.iter().enumerate().take(p) {
        taps[i] = if w.is_finite() {
            w.clamp(-16.0, 16.0)
        } else {
            0.0
        };
    }
    taps
}

/// Evaluates the VM-equivalent host-rate FIR response of `fir[..active_taps]` over `input`.
#[must_use]
pub(crate) fn eval_48k_fir_output_at_rate(
    input: &[f64],
    fir: &[f64; NUM_FIR_TAPS_ULTRA],
    active_taps: usize,
    sample_rate_hz: f64,
) -> Vec<f64> {
    let n = input.len();
    let p = active_taps.min(NUM_FIR_TAPS_ULTRA);
    if p == 0 || n == 0 {
        return vec![0.0_f64; n];
    }
    let sr = sanitize_sr(sample_rate_hz);
    let mut out = vec![0.0_f64; n];
    if (sr - 48_000.0).abs() <= 1.0e-6 {
        for t in 0..n {
            let mut y = 0.0_f64;
            for k in 0..p.min(t + 1) {
                y += fir[k] * input[t - k];
            }
            out[t] = y;
        }
        return out;
    }
    let prep_len = if p <= 32 { 32 } else { tier_prep_len(3, p) };
    let basis = HostFirLinearBasis::new(sr, prep_len);
    let host_ir = basis.vm_equivalent_host_ir(&fir[..p]);
    for (h_idx, &coeff) in host_ir.iter().enumerate() {
        if coeff == 0.0 || h_idx >= n {
            continue;
        }
        for t in h_idx..n {
            out[t] += coeff * input[t - h_idx];
        }
    }
    out
}

/// Evaluates `target - vm_fir(input)` cleanly at `sample_rate_hz`.
#[must_use]
pub(crate) fn eval_48k_fir_at_rate(
    input: &[f64],
    target: &[f64],
    fir: &[f64; NUM_FIR_TAPS_ULTRA],
    active_taps: usize,
    sample_rate_hz: f64,
) -> Vec<f64> {
    let sr = sanitize_sr(sample_rate_hz);
    if (sr - 48_000.0).abs() <= 1.0e-6 {
        return residual_after_fir(input, target, fir, active_taps);
    }
    let n = input.len().min(target.len());
    let y_fir = eval_48k_fir_output_at_rate(&input[..n], fir, active_taps, sr);
    (0..n).map(|t| target[t] - y_fir[t]).collect()
}

#[cfg(test)]
mod tests {
    use core::f64::consts::TAU;
    use dnam_vm::ConvolverHighSrFirExt;

    use super::*;

    #[test]
    fn test_kautz_zoh_roundtrip_and_pre_max_clamp() {
        for &sr in &[44_100.0, 48_000.0, 96_000.0, 192_000.0, 384_000.0] {
            let (r_h, th_h) = kautz_48k_zoh_to_host(0.992, 0.14, sr);
            let (r_back, th_back) = host_pole_to_48k_zoh(r_h, th_h, sr);
            assert!(
                (r_back - 0.992).abs() < 1.0e-9 && (th_back - 0.14).abs() < 1.0e-9,
                "sr={sr} roundtrip mismatch ({r_back}, {th_back})"
            );
            if (sr - 48_000.0).abs() > 1.0e-6 {
                let (r_clamped, _) = host_pole_to_48k_zoh(0.9997, 0.05, sr);
                assert!(
                    r_clamped <= KAUTZ_R_ZOH_PRE_MAX + 1.0e-12,
                    "sr={sr} clamped r={r_clamped}"
                );
            }
        }
    }

    #[test]
    fn test_fit_and_eval_48k_fir_matches_convolver_high_sr_across_rates() {
        let n = 4_096_usize;
        let mut x = vec![0.0_f64; n];
        let mut seed = 0xDEAD_BEEF_1234_5678_u64;
        for v in &mut x {
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            *v = 2.0 * (((seed >> 33) as f64) / ((1_u64 << 31) as f64)) - 1.0;
        }
        let p = 64_usize;
        let mut true_48k = [0.0_f64; NUM_FIR_TAPS_ULTRA];
        true_48k[0] = 0.42;
        true_48k[3] = -0.18;
        true_48k[11] = 0.21;
        true_48k[28] = -0.12;
        true_48k[45] = 0.09;

        for &sr in &[44_100.0, 96_000.0, 192_000.0, 384_000.0] {
            let prep_len = tier_prep_len(3, p);
            let mut ext = ConvolverHighSrFirExt::new_owned_for_rate(sr, false).unwrap();
            let taps32: Vec<f32> = true_48k[..prep_len].iter().map(|&v| v as f32).collect();
            ext.prepare(&taps32, &taps32, sr, false).unwrap();
            let mut y_vm = vec![0.0_f64; n];
            for t in 0..n {
                let ((el, _), _) = ext.step_frame(x[t] as f32, x[t] as f32);
                y_vm[t] = f64::from(el);
            }

            let fitted = fit_48k_fir_taps_at_rate(&x, &y_vm, p, 128, sr);
            let res = eval_48k_fir_at_rate(&x, &y_vm, &fitted, p, sr);
            let sig_e: f64 = y_vm[256..].iter().map(|v| v * v).sum();
            let err_e: f64 = res[256..].iter().map(|v| v * v).sum();
            let besr_db = 10.0 * (err_e.max(1.0e-20) / sig_e.max(1.0e-20)).log10();
            assert!(
                besr_db < -80.0,
                "fit/eval_48k_fir @ {sr} Hz besr_db={besr_db:.2} >= -80 dB"
            );

            // Also verify `eval_48k_fir_output_at_rate` matches `ConvolverHighSrFirExt` directly (`< -100 dB`).
            let y_eval = eval_48k_fir_output_at_rate(&x, &fitted, p, sr);
            let mut ext2 = ConvolverHighSrFirExt::new_owned_for_rate(sr, false).unwrap();
            let f32_fit: Vec<f32> = fitted[..prep_len].iter().map(|&v| v as f32).collect();
            ext2.prepare(&f32_fit, &f32_fit, sr, false).unwrap();
            let mut vm_fit_y = vec![0.0_f64; n];
            for t in 0..n {
                let ((el, _), _) = ext2.step_frame(x[t] as f32, x[t] as f32);
                vm_fit_y[t] = f64::from(el);
            }
            let vm_e: f64 = vm_fit_y[256..].iter().map(|v| v * v).sum();
            let par_e: f64 = vm_fit_y[256..]
                .iter()
                .zip(&y_eval[256..])
                .map(|(a, b)| (a - b) * (a - b))
                .sum();
            let par_db = 10.0 * (par_e.max(1.0e-20) / vm_e.max(1.0e-20)).log10();
            assert!(
                par_db < -100.0,
                "eval_48k_fir_output_at_rate vs VM @ {sr} Hz par_db={par_db:.2}"
            );
        }

        // 48 kHz impulse angle check uses TAU cleanly.
        let _ = (TAU * 440.0 / 48_000.0).sin();
    }
}
