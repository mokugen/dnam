//! Packed-FFT Gauss–Newton kernel and Kaufman VarPro Jacobian step for `O(N log N)` Cubic-IM
//! Allpass Phase Tomography (`ADR-0030`, `ref[train.pipeline.physics-probe]`).

use crate::linalg::cholesky::solve_uplo_u_cholesky;
use crate::losses::fft::Radix2FftPlan;
use crate::wide_gram::{uplo_u_index, uplo_u_packed_len};

use super::{ALLPASS_TOMO_ETA_RIDGE, ALLPASS_TOMO_MAX_ABS_A, MAX_ALLPASS_TOMO_POLES};

/// Reusable FFT scratch buffers for `<= 5` packed complex FFT pairs per Gauss–Newton iteration.
pub(super) struct AllpassFftWorkspace {
    pub(super) re: Vec<f64>,
    pub(super) im: Vec<f64>,
    pub(super) x_ap: Vec<f64>,
    pub(super) dx: [Vec<f64>; MAX_ALLPASS_TOMO_POLES],
    pub(super) a_spec: Vec<[f64; 2]>,
    pub(super) d_phase: [Vec<f64>; MAX_ALLPASS_TOMO_POLES],
}

impl AllpassFftWorkspace {
    pub(super) fn new(n_fft: usize) -> Self {
        let half = n_fft / 2;
        Self {
            re: vec![0.0_f64; n_fft],
            im: vec![0.0_f64; n_fft],
            x_ap: vec![0.0_f64; n_fft],
            dx: core::array::from_fn(|_| vec![0.0_f64; n_fft]),
            a_spec: vec![[1.0_f64, 0.0]; half + 1],
            d_phase: core::array::from_fn(|_| vec![0.0_f64; half + 1]),
        }
    }
}

/// Output of one Kaufman-projected Gauss–Newton step on unconstrained allpass poles `eta`.
pub(super) struct GnStepOut {
    pub(super) err_norm: f64,
    pub(super) c3: f64,
    pub(super) delta_eta: [f64; MAX_ALLPASS_TOMO_POLES],
}

#[allow(clippy::too_many_arguments)]
pub(super) fn eval_allpass_residual_only(
    plan: &Radix2FftPlan,
    ws: &mut AllpassFftWorkspace,
    x0_spec: &[[f64; 2]],
    exc_bins: &[usize],
    active_odd: &[(usize, [f64; 2], f64)],
    y_norm_sq: f64,
    cos_bin: &[f64],
    sin_bin: &[f64],
    a_poles: &[f64],
) -> (f64, f64) {
    let n_fft = ws.re.len();
    ws.re.fill(0.0);
    ws.im.fill(0.0);
    for &k in exc_bins {
        let ap = eval_allpass_at_bin(a_poles, cos_bin[k], sin_bin[k]);
        let x0 = x0_spec[k];
        let xk = [x0[0] * ap[0] - x0[1] * ap[1], x0[0] * ap[1] + x0[1] * ap[0]];
        ws.re[k] = xk[0];
        ws.im[k] = xk[1];
        ws.re[n_fft - k] = xk[0];
        ws.im[n_fft - k] = -xk[1];
    }
    plan.ifft_in_place(&mut ws.re, &mut ws.im);
    for i in 0..n_fft {
        let v = ws.re[i];
        ws.re[i] = v * v * v;
        ws.im[i] = 0.0;
    }
    plan.fft_in_place(&mut ws.re, &mut ws.im);

    let mut num = 0.0_f64;
    let mut den = 0.0_f64;
    for &(k, yt, w) in active_odd {
        let ap = eval_allpass_at_bin(a_poles, cos_bin[k], sin_bin[k]);
        let zr = ws.re[k];
        let zi = ws.im[k];
        let mr = ap[0] * zr + ap[1] * zi;
        let mi = ap[0] * zi - ap[1] * zr;
        num += w * (yt[0] * mr + yt[1] * mi);
        den += w * (mr * mr + mi * mi);
    }
    let c3 = num / den.max(1.0e-30);
    let mut err_sq = 0.0_f64;
    for &(k, yt, w) in active_odd {
        let ap = eval_allpass_at_bin(a_poles, cos_bin[k], sin_bin[k]);
        let zr = ws.re[k];
        let zi = ws.im[k];
        let mr = ap[0] * zr + ap[1] * zi;
        let mi = ap[0] * zi - ap[1] * zr;
        let dr = yt[0] - c3 * mr;
        let di = yt[1] - c3 * mi;
        err_sq += w * (dr * dr + di * di);
    }
    (err_sq / y_norm_sq.max(1.0e-30), c3)
}

#[inline]
fn eval_allpass_at_bin(a_poles: &[f64], cw: f64, sw: f64) -> [f64; 2] {
    let mut acc = [1.0_f64, 0.0];
    for &a_raw in a_poles {
        let a = a_raw.clamp(-ALLPASS_TOMO_MAX_ABS_A, ALLPASS_TOMO_MAX_ABS_A);
        let nr = cw - a;
        let ni = -sw;
        let dr = 1.0 - a * cw;
        let di = a * sw;
        let inv_d = 1.0 / (dr * dr + di * di).max(1.0e-24);
        let ar = (nr * dr + ni * di) * inv_d;
        let ai = (ni * dr - nr * di) * inv_d;
        acc = [acc[0] * ar - acc[1] * ai, acc[0] * ai + acc[1] * ar];
    }
    acc
}

/// Executes 1 Gauss–Newton iteration for `M_ap = 4` poles using `3` packed complex IFFTs +
/// `3` packed complex FFTs (`3 <= 5` FFT pairs total!).
#[allow(clippy::too_many_arguments)]
pub(super) fn run_single_gn_step_4poles(
    plan: &Radix2FftPlan,
    ws: &mut AllpassFftWorkspace,
    x0_spec: &[[f64; 2]],
    exc_bins: &[usize],
    active_odd: &[(usize, [f64; 2], f64)],
    y_norm_sq: f64,
    cos_bin: &[f64],
    sin_bin: &[f64],
    eta: &[f64; MAX_ALLPASS_TOMO_POLES],
    a_poles: &[f64; MAX_ALLPASS_TOMO_POLES],
) -> GnStepOut {
    let n_fft = ws.re.len();
    let half = n_fft / 2;

    for k in 0..=half {
        let cw = cos_bin[k];
        let sw = sin_bin[k];
        let mut acc = [1.0_f64, 0.0];
        for m in 0..MAX_ALLPASS_TOMO_POLES {
            let a = a_poles[m];
            let nr = cw - a;
            let ni = -sw;
            let dr = 1.0 - a * cw;
            let di = a * sw;
            let den = (dr * dr + di * di).max(1.0e-24);
            let inv_d = 1.0 / den;
            let ar = (nr * dr + ni * di) * inv_d;
            let ai = (ni * dr - nr * di) * inv_d;
            acc = [acc[0] * ar - acc[1] * ai, acc[0] * ai + acc[1] * ar];
            ws.d_phase[m][k] = -2.0 * (1.0 - a * a) * sw * inv_d;
        }
        ws.a_spec[k] = acc;
    }

    // Packed IFFT #1: real -> x_ap, imag -> dx_0
    pack_hermitian_pair_for_ifft(
        &mut ws.re,
        &mut ws.im,
        n_fft,
        exc_bins,
        x0_spec,
        &ws.a_spec,
        None,
        Some(&ws.d_phase[0]),
    );
    plan.ifft_in_place(&mut ws.re, &mut ws.im);
    ws.x_ap.copy_from_slice(&ws.re);
    ws.dx[0].copy_from_slice(&ws.im);

    // Packed IFFT #2: real -> dx_1, imag -> dx_2
    pack_hermitian_pair_for_ifft(
        &mut ws.re,
        &mut ws.im,
        n_fft,
        exc_bins,
        x0_spec,
        &ws.a_spec,
        Some(&ws.d_phase[1]),
        Some(&ws.d_phase[2]),
    );
    plan.ifft_in_place(&mut ws.re, &mut ws.im);
    ws.dx[1].copy_from_slice(&ws.re);
    ws.dx[2].copy_from_slice(&ws.im);

    // Packed IFFT #3: real -> dx_3
    pack_hermitian_pair_for_ifft(
        &mut ws.re,
        &mut ws.im,
        n_fft,
        exc_bins,
        x0_spec,
        &ws.a_spec,
        Some(&ws.d_phase[3]),
        None,
    );
    plan.ifft_in_place(&mut ws.re, &mut ws.im);
    ws.dx[3].copy_from_slice(&ws.re);

    let n_odd = active_odd.len();
    let mut m_hat = vec![[0.0_f64; 2]; n_odd];
    let mut dm = vec![[[0.0_f64; 2]; MAX_ALLPASS_TOMO_POLES]; n_odd];

    // Packed FFT #1: real -> x_ap^3, imag -> 3 x_ap^2 dx_0
    for i in 0..n_fft {
        let x = ws.x_ap[i];
        let x2 = x * x;
        ws.re[i] = x2 * x;
        ws.im[i] = 3.0 * x2 * ws.dx[0][i];
    }
    plan.fft_in_place(&mut ws.re, &mut ws.im);
    for (idx, &(k, _, _)) in active_odd.iter().enumerate() {
        let km = n_fft - k;
        let z3 = [0.5 * (ws.re[k] + ws.re[km]), 0.5 * (ws.im[k] - ws.im[km])];
        let dz0 = [0.5 * (ws.im[k] + ws.im[km]), 0.5 * (ws.re[km] - ws.re[k])];
        let ap = ws.a_spec[k];
        let mh = [ap[0] * z3[0] + ap[1] * z3[1], ap[0] * z3[1] - ap[1] * z3[0]];
        m_hat[idx] = mh;
        let t0 = [
            ap[0] * dz0[0] + ap[1] * dz0[1],
            ap[0] * dz0[1] - ap[1] * dz0[0],
        ];
        let d0 = ws.d_phase[0][k];
        dm[idx][0] = [t0[0] + d0 * mh[1], t0[1] - d0 * mh[0]];
    }

    // Packed FFT #2: real -> 3 x_ap^2 dx_1, imag -> 3 x_ap^2 dx_2
    for i in 0..n_fft {
        let x32 = 3.0 * ws.x_ap[i] * ws.x_ap[i];
        ws.re[i] = x32 * ws.dx[1][i];
        ws.im[i] = x32 * ws.dx[2][i];
    }
    plan.fft_in_place(&mut ws.re, &mut ws.im);
    for (idx, &(k, _, _)) in active_odd.iter().enumerate() {
        let km = n_fft - k;
        let dz1 = [0.5 * (ws.re[k] + ws.re[km]), 0.5 * (ws.im[k] - ws.im[km])];
        let dz2 = [0.5 * (ws.im[k] + ws.im[km]), 0.5 * (ws.re[km] - ws.re[k])];
        let ap = ws.a_spec[k];
        let mh = m_hat[idx];
        let t1 = [
            ap[0] * dz1[0] + ap[1] * dz1[1],
            ap[0] * dz1[1] - ap[1] * dz1[0],
        ];
        let d1 = ws.d_phase[1][k];
        dm[idx][1] = [t1[0] + d1 * mh[1], t1[1] - d1 * mh[0]];
        let t2 = [
            ap[0] * dz2[0] + ap[1] * dz2[1],
            ap[0] * dz2[1] - ap[1] * dz2[0],
        ];
        let d2 = ws.d_phase[2][k];
        dm[idx][2] = [t2[0] + d2 * mh[1], t2[1] - d2 * mh[0]];
    }

    // Packed FFT #3: real -> 3 x_ap^2 dx_3
    for i in 0..n_fft {
        let x32 = 3.0 * ws.x_ap[i] * ws.x_ap[i];
        ws.re[i] = x32 * ws.dx[3][i];
        ws.im[i] = 0.0;
    }
    plan.fft_in_place(&mut ws.re, &mut ws.im);
    for (idx, &(k, _, _)) in active_odd.iter().enumerate() {
        let dz3 = [ws.re[k], ws.im[k]];
        let ap = ws.a_spec[k];
        let mh = m_hat[idx];
        let t3 = [
            ap[0] * dz3[0] + ap[1] * dz3[1],
            ap[0] * dz3[1] - ap[1] * dz3[0],
        ];
        let d3 = ws.d_phase[3][k];
        dm[idx][3] = [t3[0] + d3 * mh[1], t3[1] - d3 * mh[0]];
    }

    // Closed-form c_3 elimination + Kaufman VarPro projection of Jacobian columns.
    let mut num = 0.0_f64;
    let mut m_sq = 0.0_f64;
    let mut dm_dot_m = [0.0_f64; MAX_ALLPASS_TOMO_POLES];
    for (idx, &(_, yt, w)) in active_odd.iter().enumerate() {
        let mh = m_hat[idx];
        num += w * (yt[0] * mh[0] + yt[1] * mh[1]);
        m_sq += w * (mh[0] * mh[0] + mh[1] * mh[1]);
        for m in 0..MAX_ALLPASS_TOMO_POLES {
            dm_dot_m[m] += w * (dm[idx][m][0] * mh[0] + dm[idx][m][1] * mh[1]);
        }
    }
    let inv_m_sq = 1.0 / m_sq.max(1.0e-30);
    let c3 = num * inv_m_sq;
    let proj_coeff = dm_dot_m.map(|v| v * inv_m_sq);

    // Accumulate dimensionless 4x4 Gauss-Newton normal equations (`||r||_W^2 / ||y||_W^2 + 1e-3 ||eta||^2`).
    let inv_y = 1.0 / y_norm_sq.max(1.0e-30);
    let mut gram = [0.0_f64; uplo_u_packed_len(MAX_ALLPASS_TOMO_POLES)];
    let mut rhs = [0.0_f64; MAX_ALLPASS_TOMO_POLES];
    let mut err_sq = 0.0_f64;

    for (idx, &(_, yt, w)) in active_odd.iter().enumerate() {
        let mh = m_hat[idx];
        let r = [yt[0] - c3 * mh[0], yt[1] - c3 * mh[1]];
        err_sq += w * (r[0] * r[0] + r[1] * r[1]);
        let mut j_col = [[0.0_f64; 2]; MAX_ALLPASS_TOMO_POLES];
        for m in 0..MAX_ALLPASS_TOMO_POLES {
            let pm = proj_coeff[m];
            j_col[m] = [
                c3 * (dm[idx][m][0] - pm * mh[0]),
                c3 * (dm[idx][m][1] - pm * mh[1]),
            ];
        }
        let wn = w * inv_y;
        for col in 0..MAX_ALLPASS_TOMO_POLES {
            rhs[col] += wn * (j_col[col][0] * r[0] + j_col[col][1] * r[1]);
            for row in 0..=col {
                gram[uplo_u_index(row, col)] +=
                    wn * (j_col[row][0] * j_col[col][0] + j_col[row][1] * j_col[col][1]);
            }
        }
    }

    for m in 0..MAX_ALLPASS_TOMO_POLES {
        gram[uplo_u_index(m, m)] += ALLPASS_TOMO_ETA_RIDGE;
        rhs[m] -= ALLPASS_TOMO_ETA_RIDGE * eta[m];
    }

    let delta_eta = match solve_uplo_u_cholesky(&gram, &rhs, 1.0e-6) {
        Ok(sol) => [sol[0], sol[1], sol[2], sol[3]],
        Err(_) => [0.0; MAX_ALLPASS_TOMO_POLES],
    };

    GnStepOut {
        err_norm: err_sq * inv_y,
        c3,
        delta_eta,
    }
}

/// Packs two Hermitian-symmetric excitation spectra `S_A` and `S_B` into one complex FFT buffer
/// so a single `ifft_in_place` recovers `(a[n], b[n])` in `(re, im)`.
#[allow(clippy::too_many_arguments)]
fn pack_hermitian_pair_for_ifft(
    re: &mut [f64],
    im: &mut [f64],
    n_fft: usize,
    exc_bins: &[usize],
    x0_spec: &[[f64; 2]],
    a_spec: &[[f64; 2]],
    d_phase_a: Option<&[f64]>,
    d_phase_b: Option<&[f64]>,
) {
    re.fill(0.0);
    im.fill(0.0);
    for &k in exc_bins {
        let x0 = x0_spec[k];
        let ap = a_spec[k];
        let xk = [x0[0] * ap[0] - x0[1] * ap[1], x0[0] * ap[1] + x0[1] * ap[0]];
        let sa = match d_phase_a {
            Some(dp) => {
                let d = dp[k];
                [-d * xk[1], d * xk[0]]
            }
            None => xk,
        };
        let sb = match d_phase_b {
            Some(dp) => {
                let d = dp[k];
                [-d * xk[1], d * xk[0]]
            }
            None => [0.0, 0.0],
        };
        re[k] = sa[0] - sb[1];
        im[k] = sa[1] + sb[0];
        let km = n_fft - k;
        re[km] = sa[0] + sb[1];
        im[km] = -sa[1] + sb[0];
    }
}

#[cfg(test)]
mod tests {
    use core::f64::consts::TAU;

    use super::*;

    #[test]
    fn test_packed_fft_gn_step_descends_exact_varpro_objective() {
        let n_fft = 256_usize;
        let plan = Radix2FftPlan::new(n_fft).unwrap();
        let mut ws = AllpassFftWorkspace::new(n_fft);
        let half = n_fft / 2;
        let mut cos_bin = vec![0.0_f64; half + 1];
        let mut sin_bin = vec![0.0_f64; half + 1];
        for k in 0..=half {
            let (s, c) = (TAU * (k as f64) / (n_fft as f64)).sin_cos();
            cos_bin[k] = c;
            sin_bin[k] = s;
        }
        let exc_bins = vec![5_usize, 11, 17, 25, 33, 45];
        let mut x0_spec = vec![[0.0_f64; 2]; half + 1];
        for (i, &k) in exc_bins.iter().enumerate() {
            let (s, c) = ((i as f64) * 1.13).sin_cos();
            x0_spec[k] = [0.4 * c, 0.4 * s];
        }

        // Synthesize target odd IM bins with true 2-pole allpass `a = [0.72, 0.72, 0.0, 0.0]`.
        let true_a = [0.72_f64, 0.72, 0.0, 0.0];
        ws.re.fill(0.0);
        ws.im.fill(0.0);
        for &k in &exc_bins {
            let ap = eval_allpass_at_bin(&true_a, cos_bin[k], sin_bin[k]);
            let x0 = x0_spec[k];
            let xk = [x0[0] * ap[0] - x0[1] * ap[1], x0[0] * ap[1] + x0[1] * ap[0]];
            ws.re[k] = xk[0];
            ws.im[k] = xk[1];
            ws.re[n_fft - k] = xk[0];
            ws.im[n_fft - k] = -xk[1];
        }
        plan.ifft_in_place(&mut ws.re, &mut ws.im);
        for i in 0..n_fft {
            ws.re[i] = -0.35 * ws.re[i].powi(3);
            ws.im[i] = 0.0;
        }
        plan.fft_in_place(&mut ws.re, &mut ws.im);
        let mut active_odd = Vec::new();
        let mut y_sq = 0.0_f64;
        for k in (3..half).step_by(2) {
            if exc_bins.contains(&k) {
                continue;
            }
            let ap = eval_allpass_at_bin(&true_a, cos_bin[k], sin_bin[k]);
            let yt = [
                ap[0] * ws.re[k] + ap[1] * ws.im[k],
                ap[0] * ws.im[k] - ap[1] * ws.re[k],
            ];
            let p = yt[0] * yt[0] + yt[1] * yt[1];
            if p > 1.0e-12 {
                active_odd.push((k, yt, 1.0));
                y_sq += p;
            }
        }

        // Perturbed initial poles must experience a strictly descending GN step.
        let eta = [0.65_f64, 0.65, 0.0, 0.0];
        let a_init = eta.map(f64::tanh);
        let step = run_single_gn_step_4poles(
            &plan,
            &mut ws,
            &x0_spec,
            &exc_bins,
            &active_odd,
            y_sq,
            &cos_bin,
            &sin_bin,
            &eta,
            &a_init,
        );
        let eta_next: [f64; 4] = core::array::from_fn(|m| eta[m] + 0.5 * step.delta_eta[m]);
        let a_next = eta_next.map(f64::tanh);
        let (err_after, _) = eval_allpass_residual_only(
            &plan,
            &mut ws,
            &x0_spec,
            &exc_bins,
            &active_odd,
            y_sq,
            &cos_bin,
            &sin_bin,
            &a_next,
        );
        assert!(
            err_after < step.err_norm,
            "GN step failed to descend: before={} after={}",
            step.err_norm,
            err_after
        );
    }
}
