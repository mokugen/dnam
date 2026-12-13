//! Exact coupled Gauss–Newton `uplo='U'` Cholesky solver for `(L_modal, T_dense, T_sparse_ER)`
//! over `2,048` ERB bins:
//! $$(1 + T_{\text{er}}^{\text{cur}})(L_{\text{modal}} + T_{\text{dense}}) + H_{\text{cab}}^{\text{cur}}\sum_r \Delta g_r \tau_r = H_{\text{BLA}} - (1 + T_{\text{er}}^{\text{cur}})$$
//! breaking bilinear gauge saddles with quadratic convergence (`ADR-0030`,
//! `ref[dsp.op-m.kautz.pole-extraction]`).

use core::f64::consts::TAU;

use dnam_kernels::{ER_SPARSE_MAX_DELAY_INT, MAX_PARALRU_R_F32};

use crate::error::TrainError;
use crate::linalg::cholesky::solve_uplo_u_cholesky;
use crate::solver::model::{LModalBiquadF64, SparseErTapF64};
use crate::wide_gram::{uplo_u_index, uplo_u_packed_len};

use super::super::erb_grid::eval_sparse_er_at_freqs;
use super::super::sk_solver::RelocatedModalPole;
use super::{JointCabSolution, eval_ap_modal_basis};

/// Simultaneously solves `(L_modal, T_dense, delta_g_er)` via the exact first-order Gauss–Newton
/// linearization of `H_cab * (1 + T_er) = H_BLA`, updating `er_taps` gains in place.
#[allow(clippy::too_many_arguments)]
pub(in super::super) fn solve_joint_cab_and_er_gains_erb(
    poles: &[RelocatedModalPole],
    freqs_hz: &[f64],
    h_cab_cur_l: &[[f64; 2]],
    h_cab_cur_r: &[[f64; 2]],
    h_bla_l: &[[f64; 2]],
    h_bla_r: &[[f64; 2]],
    er_taps: &mut [SparseErTapF64],
    weights: &[f64],
    sample_rate_hz: f64,
    num_taps: usize,
    ridge_rel: f64,
) -> Result<JointCabSolution, TrainError> {
    let m = poles.len();
    let d_mod = 2 * m;
    let n_fir = num_taps + 1;
    let d_er = er_taps.len();
    let cab_dim = d_mod + n_fir;
    let dim = cab_dim + d_er;
    let n = freqs_hz
        .len()
        .min(h_cab_cur_l.len())
        .min(h_cab_cur_r.len())
        .min(h_bla_l.len())
        .min(h_bla_r.len())
        .min(weights.len());

    let basis = eval_ap_modal_basis(poles, &freqs_hz[..n], sample_rate_hz);
    let (er_cur_l, er_cur_r) = eval_sparse_er_at_freqs(er_taps, &freqs_hz[..n], sample_rate_hz);

    let sw_vec: Vec<f64> = (0..n).map(|i| weights[i].max(1.0e-12).sqrt()).collect();
    let mut cos_w = vec![0.0_f64; n];
    let mut sin_w = vec![0.0_f64; n];
    for i in 0..n {
        let (sw_a, cw_a) = (TAU * freqs_hz[i] / sample_rate_hz).sin_cos();
        cos_w[i] = cw_a;
        sin_w[i] = sw_a;
    }

    // Precompute channel-independent ER tap transfer columns `tau_r(e^{jw})`.
    let scale_48k = sample_rate_hz / 48_000.0;
    let max_d = (ER_SPARSE_MAX_DELAY_INT - 2) as f64;
    let max_p = f64::from(MAX_PARALRU_R_F32);
    let log2_10 = 10.0_f64.log2();
    let mut tau_re = vec![0.0_f64; d_er * n];
    let mut tau_im = vec![0.0_f64; d_er * n];
    for (r, tap) in er_taps.iter().enumerate() {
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
        let base = r * n;
        let d_f = d_int as f64;
        for i in 0..n {
            let cw_a = cos_w[i];
            let sw_a = sin_w[i];
            let (sd, cd) = ((TAU * freqs_hz[i] / sample_rate_hz) * d_f).sin_cos();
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
            tau_re[base + i] = tr;
            tau_im[base + i] = ti;
        }
    }

    let mut sols = [vec![0.0_f64; dim], vec![0.0_f64; dim]];
    let mut mod_re = vec![0.0_f64; d_mod * n];
    let mut mod_im = vec![0.0_f64; d_mod * n];
    let mut mod_re_t = vec![0.0_f64; n * d_mod];
    let mut mod_im_t = vec![0.0_f64; n * d_mod];
    let mut er_re = vec![0.0_f64; d_er * n];
    let mut er_im = vec![0.0_f64; d_er * n];
    let mut er_re_t = vec![0.0_f64; n * d_er];
    let mut er_im_t = vec![0.0_f64; n * d_er];

    for ch in 0..2 {
        let h_cab_cur = if ch == 0 { h_cab_cur_l } else { h_cab_cur_r };
        let h_bla = if ch == 0 { h_bla_l } else { h_bla_r };
        let er_cur = if ch == 0 { &er_cur_l } else { &er_cur_r };

        // Weight modal basis by `sw * (1 + T_er_cur)` and ER basis by `sw * H_cab_cur`.
        for j in 0..m {
            let lp_off = (2 * j) * n;
            let bp_off = (2 * j + 1) * n;
            for i in 0..n {
                let sw = sw_vec[i];
                let e_r = (1.0 + er_cur[i][0]) * sw;
                let e_i = er_cur[i][1] * sw;
                let [lr, li] = basis.lp[j][i];
                let [br, bi] = basis.bp[j][i];
                let lpr = lr * e_r - li * e_i;
                let lpi = lr * e_i + li * e_r;
                let bpr = br * e_r - bi * e_i;
                let bpi = br * e_i + bi * e_r;
                mod_re[lp_off + i] = lpr;
                mod_im[lp_off + i] = lpi;
                mod_re[bp_off + i] = bpr;
                mod_im[bp_off + i] = bpi;
                let row_off = i * d_mod;
                mod_re_t[row_off + 2 * j] = lpr;
                mod_im_t[row_off + 2 * j] = lpi;
                mod_re_t[row_off + 2 * j + 1] = bpr;
                mod_im_t[row_off + 2 * j + 1] = bpi;
            }
        }
        for r in 0..d_er {
            let base = r * n;
            for i in 0..n {
                let sw = sw_vec[i];
                let tr = tau_re[base + i];
                let ti = tau_im[base + i];
                let [cr, ci] = h_cab_cur[i];
                let err = (tr * cr - ti * ci) * sw;
                let eri = (tr * ci + ti * cr) * sw;
                er_re[base + i] = err;
                er_im[base + i] = eri;
                er_re_t[i * d_er + r] = err;
                er_im_t[i * d_er + r] = eri;
            }
        }

        // Target residual: y_gn = sw * H_BLA (lag-0 g_0 column is included at FIR index d = 0).
        let mut y_re = vec![0.0_f64; n];
        let mut y_im = vec![0.0_f64; n];
        for i in 0..n {
            let sw = sw_vec[i];
            y_re[i] = h_bla[i][0] * sw;
            y_im[i] = h_bla[i][1] * sw;
        }

        let mut gram = vec![0.0_f64; uplo_u_packed_len(dim)];
        let mut rhs = vec![0.0_f64; dim];

        // 1. Modal x Modal block + Modal RHS
        for c in 0..d_mod {
            let cr = &mod_re[c * n..(c + 1) * n];
            let ci = &mod_im[c * n..(c + 1) * n];
            let mut acc_r = 0.0_f64;
            for i in 0..n {
                acc_r += cr[i] * y_re[i] + ci[i] * y_im[i];
            }
            rhs[c] = acc_r;
            let col_off = uplo_u_index(0, c);
            for r in 0..=c {
                let rr = &mod_re[r * n..(r + 1) * n];
                let ri = &mod_im[r * n..(r + 1) * n];
                let mut acc = 0.0_f64;
                for i in 0..n {
                    acc += rr[i] * cr[i] + ri[i] * ci[i];
                }
                gram[col_off + r] = acc;
            }
        }

        // 2. Toeplitz FIR block (lags 0..=num_taps) weighted by `w_eff = w_i * |1 + T_er_cur|^2` + cross blocks.
        let mut r_lag = vec![0.0_f64; n_fir];
        let mut cross_mf = vec![0.0_f64; n_fir * d_mod];
        let mut cross_fe = vec![0.0_f64; d_er * n_fir];
        for i in 0..n {
            let cw_a = cos_w[i];
            let sw_a = sin_w[i];
            let sw = sw_vec[i];
            let e_r = (1.0 + er_cur[i][0]) * sw;
            let e_i = er_cur[i][1] * sw;
            let w_eff = e_r * e_r + e_i * e_i;
            let yr = y_re[i];
            let yi = y_im[i];

            let m_re_i = &mod_re_t[i * d_mod..(i + 1) * d_mod];
            let m_im_i = &mod_im_t[i * d_mod..(i + 1) * d_mod];
            let e_re_i = &er_re_t[i * d_er..(i + 1) * d_er];
            let e_im_i = &er_im_t[i * d_er..(i + 1) * d_er];
            let mut c_d = 1.0_f64;
            let mut s_d = 0.0_f64;
            for d in 0..n_fir {
                r_lag[d] += w_eff * c_d;
                // Weighted FIR column at lag d: (c_d - j*s_d) * (e_r + j*e_i)
                let fr = c_d * e_r + s_d * e_i;
                let fi = c_d * e_i - s_d * e_r;
                rhs[d_mod + d] += fr * yr + fi * yi;
                let mf_row = &mut cross_mf[d * d_mod..(d + 1) * d_mod];
                for r in 0..d_mod {
                    mf_row[r] += m_re_i[r] * fr + m_im_i[r] * fi;
                }
                for r in 0..d_er {
                    cross_fe[r * n_fir + d] += fr * e_re_i[r] + fi * e_im_i[r];
                }
                let next_c = c_d * cw_a - s_d * sw_a;
                let next_s = s_d * cw_a + c_d * sw_a;
                c_d = next_c;
                s_d = next_s;
            }
        }
        for d in 0..n_fir {
            let col = d_mod + d;
            let col_off = uplo_u_index(0, col);
            gram[col_off..col_off + d_mod].copy_from_slice(&cross_mf[d * d_mod..(d + 1) * d_mod]);
            for row_d in 0..=d {
                gram[col_off + d_mod + row_d] = r_lag[d - row_d];
            }
        }

        // 3. ER columns: Modal x ER, FIR x ER, ER x ER, ER RHS
        for e_c in 0..d_er {
            let col = cab_dim + e_c;
            let col_off = uplo_u_index(0, col);
            let ecr = &er_re[e_c * n..(e_c + 1) * n];
            let eci = &er_im[e_c * n..(e_c + 1) * n];
            let mut acc_rhs = 0.0_f64;
            for i in 0..n {
                acc_rhs += ecr[i] * y_re[i] + eci[i] * y_im[i];
            }
            rhs[col] = acc_rhs;
            for r in 0..d_mod {
                let mr = &mod_re[r * n..(r + 1) * n];
                let mi = &mod_im[r * n..(r + 1) * n];
                let mut acc = 0.0_f64;
                for i in 0..n {
                    acc += mr[i] * ecr[i] + mi[i] * eci[i];
                }
                gram[col_off + r] = acc;
            }
            gram[col_off + d_mod..col_off + cab_dim]
                .copy_from_slice(&cross_fe[e_c * n_fir..(e_c + 1) * n_fir]);
            for e_r in 0..=e_c {
                let err = &er_re[e_r * n..(e_r + 1) * n];
                let eri = &er_im[e_r * n..(e_r + 1) * n];
                let mut acc = 0.0_f64;
                for i in 0..n {
                    acc += err[i] * ecr[i] + eri[i] * eci[i];
                }
                gram[col_off + cab_dim + e_r] = acc;
            }
        }

        let mut dmax = 0.0_f64;
        for c in 0..dim {
            dmax = dmax.max(gram[uplo_u_index(c, c)]);
        }
        let ridge = (dmax * ridge_rel).max(1.0e-12);
        let oob_scale = r_lag[0] * super::T_DENSE_OOB_H1_WEIGHT_REL;
        for d in 1..n_fir {
            let lag_c = d as f64;
            let col = d_mod + d;
            let col_off = uplo_u_index(0, col);
            for row_d in 1..=d {
                let lag_r = row_d as f64;
                gram[col_off + d_mod + row_d] += oob_scale
                    * lag_c
                    * lag_r
                    * super::oob_ultrasonic_toeplitz_lag(d - row_d, sample_rate_hz);
            }
        }
        sols[ch] = solve_uplo_u_cholesky(&gram, &rhs, ridge)?;
    }

    let l_modal = poles
        .iter()
        .enumerate()
        .map(|(j, pole)| LModalBiquadF64 {
            log2_fc_hz: pole.log2_fc_hz,
            k: pole.k,
            b_gamma: 1.0,
            w_lp_l: sols[0][2 * j].clamp(-64.0, 64.0),
            w_lp_r: sols[1][2 * j].clamp(-64.0, 64.0),
            w_bp_l: sols[0][2 * j + 1].clamp(-64.0, 64.0),
            w_bp_r: sols[1][2 * j + 1].clamp(-64.0, 64.0),
            ..LModalBiquadF64::default()
        })
        .collect();
    let g0_lr = [sols[0][d_mod], sols[1][d_mod]];
    let t_dense_l = sols[0][d_mod + 1..cab_dim].to_vec();
    let t_dense_r = sols[1][d_mod + 1..cab_dim].to_vec();
    for (r, tap) in er_taps.iter_mut().enumerate() {
        tap.gain_l = (tap.gain_l + sols[0][cab_dim + r]).clamp(-4.0, 4.0);
        tap.gain_r = (tap.gain_r + sols[1][cab_dim + r]).clamp(-4.0, 4.0);
    }
    Ok(JointCabSolution {
        g0_lr,
        l_modal,
        t_dense_l,
        t_dense_r,
    })
}
