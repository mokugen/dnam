//! Exact `4m x 4m` analytic coupled ERB Gauss–Newton refinement of `1x` `T` reflection stereo
//! gains `(gain_l, gain_r)`, 1-pole HF damping `p_r = exp(-2*pi*fc_r/fs)`, and continuous host-frame
//! lag `tau_r` (`ADR-0030`, `ref[dsp.op-t.ring.declaration]`).

use core::f64::consts::TAU;

use dnam_kernels::MAX_PARALRU_R_F32;

use crate::error::TrainError;
use crate::linalg::cholesky::solve_uplo_u_cholesky;
use crate::solver::eval::Y_STRIPS_RING_CAP;
use crate::solver::model::SparseErTapF64;
use crate::solver::vector_fit::erb_grid::{T_REFL_VF_MAX_DELAY_48K, eval_single_t_refl_tap_phasor};
use crate::solver::vector_fit::kautz_map::{SparseErErbCtx, solve_sparse_er_gains_erb};
use crate::wide_gram::{uplo_u_index, uplo_u_packed_len};

use super::sfw::{SFW_MIN_TAP_SEPARATION_HOST, catmull_rom_weights_and_derivs};

const ERB_GN_MAX_TAU_HOST: f64 = (Y_STRIPS_RING_CAP - 4) as f64;

/// Evaluates weighted stereo ERB SSE for candidate `(taps, p_vec, tau_host)`.
#[allow(clippy::too_many_arguments)]
fn eval_erb_er_sse(
    ctx: &SparseErErbCtx<'_>,
    taps: &[SparseErTapF64],
    p_vec: &[f64],
    tau_host: &[f64],
    w_rad: &[f64],
    sin_w: &[f64],
    cos_w: &[f64],
    sw_wt: &[f64],
    n: usize,
) -> f64 {
    let m = taps.len();
    let mut d_ints = vec![1_usize; m];
    let mut c_ws = vec![[0.0_f64; 4]; m];
    for r in 0..m {
        let d_int = (tau_host[r].floor() as usize).max(1);
        let mu = (tau_host[r] - (d_int as f64)).clamp(0.0, 1.0 - 1.0e-12);
        d_ints[r] = d_int;
        c_ws[r] = catmull_rom_weights_and_derivs(mu).0;
    }

    let mut sse = 0.0_f64;
    for i in 0..n {
        let wt = sw_wt[i];
        if wt <= 0.0 {
            continue;
        }
        let [cl_r, cl_i] = ctx.h_cab_l[i];
        let [cr_r, cr_i] = ctx.h_cab_r[i];
        let mut el_r = ctx.h_bla_l[i][0] - cl_r;
        let mut el_i = ctx.h_bla_l[i][1] - cl_i;
        let mut er_r = ctx.h_bla_r[i][0] - cr_r;
        let mut er_i = ctx.h_bla_r[i][1] - cr_i;
        for r in 0..m {
            let [tr, ti] = eval_single_t_refl_tap_phasor(
                d_ints[r], c_ws[r], p_vec[r], w_rad[i], sin_w[i], cos_w[i],
            );
            el_r -= taps[r].gain_l * (tr * cl_r - ti * cl_i);
            el_i -= taps[r].gain_l * (tr * cl_i + ti * cl_r);
            er_r -= taps[r].gain_r * (tr * cr_r - ti * cr_i);
            er_i -= taps[r].gain_r * (tr * cr_i + ti * cr_r);
        }
        let w2 = wt * wt;
        sse += w2 * (el_r * el_r + el_i * el_i + er_r * er_r + er_i * er_i);
    }
    sse
}

/// Refines `1x` `T` reflection stereo gains `(gain_l, gain_r)` and 1-pole damping
/// `p_r = exp(-2*pi*fc_r/fs)` at fixed reflection lags via exact analytic `3m x 3m` coupled
/// Gauss–Newton iterations over all ERB bins.
pub(crate) fn refine_sparse_er_damping_and_gains(
    taps: &mut [SparseErTapF64],
    ctx: &SparseErErbCtx<'_>,
) -> Result<(), TrainError> {
    refine_sparse_er_impl(taps, ctx, false)
}

/// Refines `1x` `T` reflection stereo gains `(gain_l, gain_r)`, 1-pole damping
/// `p_r = exp(-2*pi*fc_r/fs)`, and continuous fractional lag `tau_r` simultaneously via exact
/// analytic `4m x 4m` coupled Gauss–Newton iterations over all ERB bins.
pub(crate) fn refine_sparse_er_damping_gains_and_lags(
    taps: &mut [SparseErTapF64],
    ctx: &SparseErErbCtx<'_>,
) -> Result<(), TrainError> {
    refine_sparse_er_impl(taps, ctx, true)
}

fn refine_sparse_er_impl(
    taps: &mut [SparseErTapF64],
    ctx: &SparseErErbCtx<'_>,
    refine_lags: bool,
) -> Result<(), TrainError> {
    let m = taps.len();
    if m == 0 {
        return Ok(());
    }
    let sr = ctx.sample_rate_hz.max(8_000.0);
    let scale_to_48k = 48_000.0 / sr;
    let max_tau_host = (T_REFL_VF_MAX_DELAY_48K / scale_to_48k).min(ERB_GN_MAX_TAU_HOST);
    let n = ctx
        .freqs_hz
        .len()
        .min(ctx.h_cab_l.len())
        .min(ctx.h_cab_r.len())
        .min(ctx.h_bla_l.len())
        .min(ctx.h_bla_r.len())
        .min(ctx.weights.len());
    let max_p = f64::from(MAX_PARALRU_R_F32).min(0.985);
    let log2_10 = 10.0_f64.log2();

    let mut p_vec: Vec<f64> = taps
        .iter()
        .map(|t| {
            if t.damp_log2_fc_hz.is_finite() && t.damp_log2_fc_hz > 0.0 {
                let fc = 2.0_f64.powf(t.damp_log2_fc_hz.clamp(log2_10, 18.0));
                (-TAU * fc / sr).exp().clamp(0.0, max_p)
            } else {
                0.0
            }
        })
        .collect();
    let mut tau_vec: Vec<f64> = taps
        .iter()
        .map(|t| (t.delay_samples_48k / scale_to_48k).clamp(1.0, max_tau_host))
        .collect();
    for (t, &p) in taps.iter_mut().zip(&p_vec) {
        t.damp_log2_fc_hz = pole_to_log2_fc(p, sr);
    }
    solve_sparse_er_gains_erb(taps, ctx)?;

    let mut w_rad = vec![0.0_f64; n];
    let mut cos_w = vec![0.0_f64; n];
    let mut sin_w = vec![0.0_f64; n];
    let mut sw_wt = vec![0.0_f64; n];
    for i in 0..n {
        let w = TAU * ctx.freqs_hz[i] / sr;
        let (sw, cw) = w.sin_cos();
        w_rad[i] = w;
        cos_w[i] = cw;
        sin_w[i] = sw;
        sw_wt[i] = if ctx.weights[i] > 0.0 {
            ctx.weights[i].sqrt()
        } else {
            0.0
        };
    }

    let dim = if refine_lags { 4 * m } else { 3 * m };
    let mut cols_l_re = vec![0.0_f64; dim * n];
    let mut cols_l_im = vec![0.0_f64; dim * n];
    let mut cols_r_re = vec![0.0_f64; dim * n];
    let mut cols_r_im = vec![0.0_f64; dim * n];
    let mut err_l = vec![[0.0_f64; 2]; n];
    let mut err_r = vec![[0.0_f64; 2]; n];
    let mut cur_sse = eval_erb_er_sse(
        ctx, taps, &p_vec, &tau_vec, &w_rad, &sin_w, &cos_w, &sw_wt, n,
    );

    for _iter in 0..6 {
        cols_l_re.fill(0.0);
        cols_l_im.fill(0.0);
        cols_r_re.fill(0.0);
        cols_r_im.fill(0.0);
        for i in 0..n {
            let wt = sw_wt[i];
            err_l[i] = [
                (ctx.h_bla_l[i][0] - ctx.h_cab_l[i][0]) * wt,
                (ctx.h_bla_l[i][1] - ctx.h_cab_l[i][1]) * wt,
            ];
            err_r[i] = [
                (ctx.h_bla_r[i][0] - ctx.h_cab_r[i][0]) * wt,
                (ctx.h_bla_r[i][1] - ctx.h_cab_r[i][1]) * wt,
            ];
        }

        let is_short_cone: Vec<bool> = tau_vec.iter().map(|&t| t < 12.0).collect();

        for (r, tap) in taps.iter().enumerate() {
            let short_cone = is_short_cone[r];
            let p = p_vec[r];
            let one_m_p = 1.0 - p;
            let d_int = (tau_vec[r].floor() as usize).max(1);
            let mu = (tau_vec[r] - (d_int as f64)).clamp(0.0, 1.0 - 1.0e-12);
            let (cat_w, cat_dw) = catmull_rom_weights_and_derivs(mu);
            let c_gl = r * n;
            let c_gr = (m + r) * n;
            let c_p = (2 * m + r) * n;
            let c_tau = (3 * m + r) * n;

            for i in 0..n {
                let wt = sw_wt[i];
                if wt <= 0.0 {
                    continue;
                }
                let cw = cos_w[i];
                let sw = sin_w[i];
                let [zr, zi] = eval_single_t_refl_tap_phasor(d_int, cat_w, 0.0, w_rad[i], sw, cw);

                let dr = 1.0 - p * cw;
                let di = p * sw;
                let inv_d2 = 1.0 / (dr * dr + di * di).max(1.0e-24);
                let id_r = dr * inv_d2;
                let id_i = -di * inv_d2;
                let hd_r = one_m_p * id_r;
                let hd_i = one_m_p * id_i;
                let tr = zr * hd_r - zi * hd_i;
                let ti = zr * hd_i + zi * hd_r;

                let [cl_r, cl_i] = ctx.h_cab_l[i];
                let [cr_r, cr_i] = ctx.h_cab_r[i];
                let tcl_r = (tr * cl_r - ti * cl_i) * wt;
                let tcl_i = (tr * cl_i + ti * cl_r) * wt;
                let tcr_r = (tr * cr_r - ti * cr_i) * wt;
                let tcr_i = (tr * cr_i + ti * cr_r) * wt;
                cols_l_re[c_gl + i] = tcl_r;
                cols_l_im[c_gl + i] = tcl_i;
                cols_r_re[c_gr + i] = tcr_r;
                cols_r_im[c_gr + i] = tcr_i;
                err_l[i][0] -= tap.gain_l * tcl_r;
                err_l[i][1] -= tap.gain_l * tcl_i;
                err_r[i][0] -= tap.gain_r * tcr_r;
                err_r[i][1] -= tap.gain_r * tcr_i;

                if short_cone {
                    continue;
                }

                let id2_r = id_r * id_r - id_i * id_i;
                let id2_i = 2.0 * id_r * id_i;
                let num_r = cw - 1.0;
                let num_i = -sw;
                let dhd_r = num_r * id2_r - num_i * id2_i;
                let dhd_i = num_r * id2_i + num_i * id2_r;
                let dp_tr = zr * dhd_r - zi * dhd_i;
                let dp_ti = zr * dhd_i + zi * dhd_r;
                cols_l_re[c_p + i] = tap.gain_l * (dp_tr * cl_r - dp_ti * cl_i) * wt;
                cols_l_im[c_p + i] = tap.gain_l * (dp_tr * cl_i + dp_ti * cl_r) * wt;
                cols_r_re[c_p + i] = tap.gain_r * (dp_tr * cr_r - dp_ti * cr_i) * wt;
                cols_r_im[c_p + i] = tap.gain_r * (dp_tr * cr_i + dp_ti * cr_r) * wt;

                if refine_lags {
                    let [dzr, dzi] =
                        eval_single_t_refl_tap_phasor(d_int, cat_dw, 0.0, w_rad[i], sw, cw);
                    let dt_tr = dzr * hd_r - dzi * hd_i;
                    let dt_ti = dzr * hd_i + dzi * hd_r;
                    cols_l_re[c_tau + i] = tap.gain_l * (dt_tr * cl_r - dt_ti * cl_i) * wt;
                    cols_l_im[c_tau + i] = tap.gain_l * (dt_tr * cl_i + dt_ti * cl_r) * wt;
                    cols_r_re[c_tau + i] = tap.gain_r * (dt_tr * cr_r - dt_ti * cr_i) * wt;
                    cols_r_im[c_tau + i] = tap.gain_r * (dt_tr * cr_i + dt_ti * cr_r) * wt;
                }
            }
        }

        let mut gram = vec![0.0_f64; uplo_u_packed_len(dim)];
        let mut rhs = vec![0.0_f64; dim];
        for c in 0..dim {
            let bc = c * n;
            let mut acc_r = 0.0_f64;
            for i in 0..n {
                acc_r += cols_l_re[bc + i] * err_l[i][0]
                    + cols_l_im[bc + i] * err_l[i][1]
                    + cols_r_re[bc + i] * err_r[i][0]
                    + cols_r_im[bc + i] * err_r[i][1];
            }
            rhs[c] = acc_r;
            let col_off = uplo_u_index(0, c);
            for r in 0..=c {
                let br = r * n;
                let mut acc = 0.0_f64;
                for i in 0..n {
                    acc += cols_l_re[br + i] * cols_l_re[bc + i]
                        + cols_l_im[br + i] * cols_l_im[bc + i]
                        + cols_r_re[br + i] * cols_r_re[bc + i]
                        + cols_r_im[br + i] * cols_r_im[bc + i];
                }
                gram[col_off + r] = acc;
            }
        }
        for c in 0..dim {
            let idx = uplo_u_index(c, c);
            gram[idx] += (gram[idx] * 1.0e-5).max(1.0e-10);
        }

        let Ok(delta) = solve_uplo_u_cholesky(&gram, &rhs, 1.0e-12) else {
            break;
        };

        let mut accepted = false;
        let mut max_step = 0.0_f64;
        for &scale in &[1.0_f64, 0.5, 0.25] {
            let mut cand_taps = taps.to_vec();
            let mut cand_p = p_vec.clone();
            let mut cand_tau = tau_vec.clone();
            let mut step_norm = 0.0_f64;
            for r in 0..m {
                cand_taps[r].gain_l =
                    (taps[r].gain_l + scale * delta[r].clamp(-0.5, 0.5)).clamp(-4.0, 4.0);
                cand_taps[r].gain_r =
                    (taps[r].gain_r + scale * delta[m + r].clamp(-0.5, 0.5)).clamp(-4.0, 4.0);
                if is_short_cone[r] {
                    cand_p[r] = 0.0;
                    cand_taps[r].damp_log2_fc_hz = 0.0;
                } else {
                    let dp = scale * delta[2 * m + r].clamp(-0.30, 0.30);
                    cand_p[r] = (p_vec[r] + dp).clamp(0.0, max_p);
                    cand_taps[r].damp_log2_fc_hz = pole_to_log2_fc(cand_p[r], sr);
                    step_norm = step_norm.max(dp.abs());

                    if refine_lags {
                        let dtau = scale * delta[3 * m + r].clamp(-0.45, 0.45);
                        let next_tau = (tau_vec[r] + dtau).clamp(1.0, max_tau_host);
                        let collides = cand_tau.iter().enumerate().any(|(j, &other)| {
                            j != r && (other - next_tau).abs() < SFW_MIN_TAP_SEPARATION_HOST
                        });
                        if !collides {
                            cand_tau[r] = next_tau;
                            cand_taps[r].delay_samples_48k =
                                (next_tau * scale_to_48k).clamp(1.0, T_REFL_VF_MAX_DELAY_48K);
                            step_norm = step_norm.max((next_tau - tau_vec[r]).abs());
                        }
                    }
                }
            }
            let cand_sse = eval_erb_er_sse(
                ctx, &cand_taps, &cand_p, &cand_tau, &w_rad, &sin_w, &cos_w, &sw_wt, n,
            );
            if cand_sse <= cur_sse + 1.0e-15 {
                taps.copy_from_slice(&cand_taps);
                p_vec = cand_p;
                tau_vec = cand_tau;
                cur_sse = cand_sse;
                max_step = step_norm;
                accepted = true;
                break;
            }
        }
        if !accepted || max_step < 1.0e-5 {
            break;
        }
    }
    Ok(())
}

pub(crate) fn pole_to_log2_fc(p: f64, sr: f64) -> f64 {
    if p <= 1.0e-4 {
        0.0
    } else {
        let max_fc = 262_144.0_f64.min(4.0 * sr);
        let fc = (-sr * p.ln() / TAU).clamp(10.0, max_fc);
        fc.log2().min(18.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::solver::vector_fit::deconv::eval_post_modal_and_refl_at_bins;
    use crate::solver::vector_fit::erb_grid::build_erb_frequency_grid;

    #[test]
    fn test_erb_4m_gn_converges_from_perturbed_lag_and_damping_to_sub_millisecond() {
        let sr = 48_000.0;
        let freqs = build_erb_frequency_grid(sr, 256);
        let true_taps = [
            SparseErTapF64 {
                delay_samples_48k: 112.35,
                gain_l: 0.24,
                gain_r: 0.20,
                damp_log2_fc_hz: 5_500.0_f64.log2(),
            },
            SparseErTapF64 {
                delay_samples_48k: 198.70,
                gain_l: -0.18,
                gain_r: 0.16,
                damp_log2_fc_hz: 3_200.0_f64.log2(),
            },
        ];
        let (h_bla_l, h_bla_r) =
            eval_post_modal_and_refl_at_bins([1.0, 1.0], &[], &true_taps, &freqs, sr, sr);
        let h_cab = vec![[1.0_f64, 0.0]; freqs.len()];
        let weights = vec![1.0_f64; freqs.len()];
        let ctx = SparseErErbCtx {
            freqs_hz: &freqs,
            h_cab_l: &h_cab,
            h_cab_r: &h_cab,
            h_bla_l: &h_bla_l,
            h_bla_r: &h_bla_r,
            weights: &weights,
            sample_rate_hz: sr,
            ridge_rel: 1.0e-8,
        };
        let mut est = [
            SparseErTapF64 {
                delay_samples_48k: 112.65,
                gain_l: 0.20,
                gain_r: 0.18,
                damp_log2_fc_hz: 4_000.0_f64.log2(),
            },
            SparseErTapF64 {
                delay_samples_48k: 198.40,
                gain_l: -0.14,
                gain_r: 0.12,
                damp_log2_fc_hz: 4_000.0_f64.log2(),
            },
        ];
        refine_sparse_er_damping_gains_and_lags(&mut est, &ctx).unwrap();
        assert!(
            (est[0].delay_samples_48k - 112.35).abs() < 1.0e-3,
            "tap0 lag={}",
            est[0].delay_samples_48k
        );
        assert!(
            (est[1].delay_samples_48k - 198.70).abs() < 1.0e-3,
            "tap1 lag={}",
            est[1].delay_samples_48k
        );
    }
}
