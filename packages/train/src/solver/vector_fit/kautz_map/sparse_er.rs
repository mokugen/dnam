//! Linear ERB-grid `T_sparse_ER` reflection gain solver against the undeconvolved cascade
//! residual `H_BLA(e^{jw}) - H_cab(e^{jw}) = T_sparse_ER(e^{jw}) * H_cab(e^{jw})` (`ADR-0030`,
//! `ref[dsp.op-m.kautz.pole-extraction]`).

use core::f64::consts::TAU;

use dnam_kernels::ER_SPARSE_MAX_DELAY_INT;

use crate::error::TrainError;
use crate::linalg::cholesky::solve_uplo_u_cholesky;
use crate::solver::model::SparseErTapF64;
use crate::wide_gram::{uplo_u_index, uplo_u_packed_len};

/// Input slices for linear ERB `T_sparse_ER` gain solving against `H_BLA - H_cab`.
pub(in crate::solver::vector_fit) struct SparseErErbCtx<'a> {
    pub freqs_hz: &'a [f64],
    pub h_cab_l: &'a [[f64; 2]],
    pub h_cab_r: &'a [[f64; 2]],
    pub h_bla_l: &'a [[f64; 2]],
    pub h_bla_r: &'a [[f64; 2]],
    pub weights: &'a [f64],
    pub sample_rate_hz: f64,
    pub ridge_rel: f64,
}

/// Solves stereo `T_sparse_ER` reflection gains linearly on `2,048` ERB bins given `H_cab(e^{jw})`
/// against residual `H_BLA(e^{jw}) - H_cab(e^{jw}) = T_sparse_ER(e^{jw}) * H_cab(e^{jw})`.
pub(in crate::solver::vector_fit) fn solve_sparse_er_gains_erb(
    taps: &mut [SparseErTapF64],
    ctx: &SparseErErbCtx<'_>,
) -> Result<(), TrainError> {
    let freqs_hz = ctx.freqs_hz;
    let h_cab_l = ctx.h_cab_l;
    let h_cab_r = ctx.h_cab_r;
    let h_bla_l = ctx.h_bla_l;
    let h_bla_r = ctx.h_bla_r;
    let weights = ctx.weights;
    let sample_rate_hz = ctx.sample_rate_hz;
    let ridge_rel = ctx.ridge_rel;
    let m = taps.len();
    if m == 0 {
        return Ok(());
    }
    let n = freqs_hz
        .len()
        .min(h_cab_l.len())
        .min(h_cab_r.len())
        .min(h_bla_l.len())
        .min(h_bla_r.len())
        .min(weights.len());
    let scale_48k = sample_rate_hz / 48_000.0;
    let max_d = (ER_SPARSE_MAX_DELAY_INT - 2) as f64;
    let max_p = f64::from(dnam_kernels::MAX_PARALRU_R_F32);
    let log2_10 = 10.0_f64.log2();

    // Solve Left and Right independently because H_cab_l and H_cab_r can differ in stereo.
    for is_right in [false, true] {
        let h_cab = if is_right { h_cab_r } else { h_cab_l };
        let h_bla = if is_right { h_bla_r } else { h_bla_l };
        let mut col_re = vec![0.0_f64; m * n];
        let mut col_im = vec![0.0_f64; m * n];
        let mut res_re = vec![0.0_f64; n];
        let mut res_im = vec![0.0_f64; n];

        for i in 0..n {
            let sw = weights[i].max(1.0e-12).sqrt();
            res_re[i] = (h_bla[i][0] - h_cab[i][0]) * sw;
            res_im[i] = (h_bla[i][1] - h_cab[i][1]) * sw;
        }
        for (j, tap) in taps.iter().enumerate() {
            let d48 = tap.delay_samples_48k.clamp(0.0, 2_048.0);
            if d48 <= 0.0 {
                continue;
            }
            let d_host = (d48 * scale_48k).clamp(1.0, max_d);
            let d_int = d_host.floor() as usize;
            let frac = d_host - (d_int as f64);
            let damp_p = if tap.damp_log2_fc_hz.is_finite() && tap.damp_log2_fc_hz > 0.0 {
                let fc = 2.0_f64.powf(tap.damp_log2_fc_hz.clamp(log2_10, 18.0));
                (-TAU * fc / sample_rate_hz).exp().clamp(0.0, max_p)
            } else {
                0.0
            };
            let one_m_p = 1.0 - damp_p;
            let base = j * n;
            for i in 0..n {
                let w = TAU * freqs_hz[i] / sample_rate_hz;
                let (sw_a, cw_a) = w.sin_cos();
                let (sd, cd) = (w * (d_int as f64)).sin_cos();
                let ir_re = (1.0 - frac) + frac * cw_a;
                let ir_im = -frac * sw_a;
                let mut tr = cd * ir_re + sd * ir_im;
                let mut ti = cd * ir_im - sd * ir_re;
                if damp_p > 0.0 {
                    let dr = 1.0 - damp_p * cw_a;
                    let di = damp_p * sw_a;
                    let inv_den = one_m_p / (dr * dr + di * di).max(1.0e-24);
                    let nr = (tr * dr + ti * di) * inv_den;
                    let ni = (ti * dr - tr * di) * inv_den;
                    tr = nr;
                    ti = ni;
                }
                let [cr, ci] = h_cab[i];
                let sw = weights[i].max(1.0e-12).sqrt();
                col_re[base + i] = (tr * cr - ti * ci) * sw;
                col_im[base + i] = (tr * ci + ti * cr) * sw;
            }
        }

        let mut gram = vec![0.0_f64; uplo_u_packed_len(m)];
        let mut rhs = vec![0.0_f64; m];
        for c in 0..m {
            let cr = &col_re[c * n..(c + 1) * n];
            let ci = &col_im[c * n..(c + 1) * n];
            let mut acc_rhs = 0.0_f64;
            for i in 0..n {
                acc_rhs += cr[i] * res_re[i] + ci[i] * res_im[i];
            }
            rhs[c] = acc_rhs;
            let col_off = uplo_u_index(0, c);
            for r in 0..=c {
                let rr = &col_re[r * n..(r + 1) * n];
                let ri = &col_im[r * n..(r + 1) * n];
                let mut acc = 0.0_f64;
                for i in 0..n {
                    acc += rr[i] * cr[i] + ri[i] * ci[i];
                }
                gram[col_off + r] = acc;
            }
        }
        let mut diag_max = 0.0_f64;
        for c in 0..m {
            diag_max = diag_max.max(gram[uplo_u_index(c, c)]);
        }
        let ridge = (diag_max * ridge_rel).max(1.0e-12);
        let sol = solve_uplo_u_cholesky(&gram, &rhs, ridge)?;
        for (j, tap) in taps.iter_mut().enumerate() {
            if is_right {
                tap.gain_r = sol[j].clamp(-4.0, 4.0);
            } else {
                tap.gain_l = sol[j].clamp(-4.0, 4.0);
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::solver::vector_fit::build_erb_frequency_grid;

    #[test]
    fn test_solve_sparse_er_gains_erb_empty_inactive_undamped_and_damped() {
        let sr = 48_000.0;
        let freqs = build_erb_frequency_grid(sr, 64);
        let weights = vec![1.0_f64; freqs.len()];
        let ones = vec![[1.0_f64, 0.0]; freqs.len()];
        let ctx = SparseErErbCtx {
            freqs_hz: &freqs,
            h_cab_l: &ones,
            h_cab_r: &ones,
            h_bla_l: &ones,
            h_bla_r: &ones,
            weights: &weights,
            sample_rate_hz: sr,
            ridge_rel: 1.0e-6,
        };
        solve_sparse_er_gains_erb(&mut [], &ctx).unwrap();
        let mut taps = vec![
            SparseErTapF64 {
                delay_samples_48k: 0.0,
                gain_l: 0.0,
                gain_r: 0.0,
                damp_log2_fc_hz: 0.0,
            },
            SparseErTapF64 {
                delay_samples_48k: 120.0,
                gain_l: 0.1,
                gain_r: 0.1,
                damp_log2_fc_hz: 0.0,
            },
            SparseErTapF64 {
                delay_samples_48k: 210.0,
                gain_l: 0.1,
                gain_r: 0.1,
                damp_log2_fc_hz: 11.5,
            },
        ];
        solve_sparse_er_gains_erb(&mut taps, &ctx).unwrap();
        assert!(taps[1].gain_l.is_finite() && taps[2].gain_r.is_finite());
    }
}
