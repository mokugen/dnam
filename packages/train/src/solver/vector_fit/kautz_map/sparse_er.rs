//! Linear ERB-grid `1x` `T` reflection gain solver against the undeconvolved cascade
//! residual `H_BLA(e^{jw}) - H_modal(e^{jw}) = T_refl(e^{jw}) * H_modal(e^{jw})` (`ADR-0030`,
//! `ref[dsp.op-m.kautz.pole-extraction]`, `ref[dsp.op-t.ring.declaration]`).

use core::f64::consts::TAU;

use crate::error::TrainError;
use crate::linalg::cholesky::solve_uplo_u_cholesky;
use crate::solver::model::SparseErTapF64;
use crate::wide_gram::{uplo_u_index, uplo_u_packed_len};

use super::super::erb_grid::{eval_single_t_refl_tap_phasor, hydrate_t_refl_tap_freq_params};

/// Input slices for linear ERB `1x` `T` reflection gain solving against `H_BLA - H_modal`.
pub(crate) struct SparseErErbCtx<'a> {
    pub freqs_hz: &'a [f64],
    pub h_cab_l: &'a [[f64; 2]],
    pub h_cab_r: &'a [[f64; 2]],
    pub h_bla_l: &'a [[f64; 2]],
    pub h_bla_r: &'a [[f64; 2]],
    pub weights: &'a [f64],
    pub sample_rate_hz: f64,
    pub ridge_rel: f64,
}

/// Solves stereo `1x` `T` reflection gains linearly on `2,048` ERB bins given `H_modal(e^{jw})`
/// against residual `H_BLA(e^{jw}) - H_modal(e^{jw}) = T_refl(e^{jw}) * H_modal(e^{jw})`.
pub(crate) fn solve_sparse_er_gains_erb(
    taps: &mut [SparseErTapF64],
    ctx: &SparseErErbCtx<'_>,
) -> Result<(), TrainError> {
    let m = taps.len();
    if m == 0 {
        return Ok(());
    }
    let n = ctx
        .freqs_hz
        .len()
        .min(ctx.h_cab_l.len())
        .min(ctx.h_cab_r.len())
        .min(ctx.h_bla_l.len())
        .min(ctx.h_bla_r.len())
        .min(ctx.weights.len());
    let sr = ctx.sample_rate_hz.max(8_000.0);

    for is_right in [false, true] {
        let h_cab = if is_right { ctx.h_cab_r } else { ctx.h_cab_l };
        let h_bla = if is_right { ctx.h_bla_r } else { ctx.h_bla_l };
        let mut col_re = vec![0.0_f64; m * n];
        let mut col_im = vec![0.0_f64; m * n];
        let mut res_re = vec![0.0_f64; n];
        let mut res_im = vec![0.0_f64; n];

        for i in 0..n {
            let sw = if ctx.weights[i] > 0.0 {
                ctx.weights[i].sqrt()
            } else {
                0.0
            };
            res_re[i] = (h_bla[i][0] - h_cab[i][0]) * sw;
            res_im[i] = (h_bla[i][1] - h_cab[i][1]) * sw;
        }
        for (j, tap) in taps.iter().enumerate() {
            let Some((d_int, cat_w, damp_p)) = hydrate_t_refl_tap_freq_params(tap, sr) else {
                continue;
            };
            let base = j * n;
            for i in 0..n {
                let sw = if ctx.weights[i] > 0.0 {
                    ctx.weights[i].sqrt()
                } else {
                    0.0
                };
                if sw == 0.0 {
                    continue;
                }
                let w = TAU * ctx.freqs_hz[i] / sr;
                let (sw_a, cw_a) = w.sin_cos();
                let [tr, ti] = eval_single_t_refl_tap_phasor(d_int, cat_w, damp_p, w, sw_a, cw_a);
                let [cr, ci] = h_cab[i];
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
        let ridge = (diag_max * ctx.ridge_rel).max(1.0e-12);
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
                delay_samples_48k: 120.25,
                gain_l: 0.1,
                gain_r: 0.1,
                damp_log2_fc_hz: 0.0,
            },
            SparseErTapF64 {
                delay_samples_48k: 2_850.5,
                gain_l: 0.1,
                gain_r: 0.1,
                damp_log2_fc_hz: 11.5,
            },
        ];
        solve_sparse_er_gains_erb(&mut taps, &ctx).unwrap();
        assert!(taps[1].gain_l.is_finite() && taps[2].gain_r.is_finite());
    }
}
