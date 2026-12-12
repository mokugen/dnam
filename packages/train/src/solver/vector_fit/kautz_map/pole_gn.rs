//! Exact analytic Gauss–Newton pole refinement `(ln g_m, k_m)` for AP-chained `L_modal`
//! biquads directly under the undeconvolved cascade objective
//! `||(1 + T_dense + L_modal) * (1 + T_sparse_ER) - H_BLA||_W^2` (`ADR-0030`,
//! `ref[dsp.op-m.kautz.pole-extraction]`).

use core::f64::consts::PI;

use dnam_kernels::{L_MODAL_MAX_K, L_MODAL_MIN_K, MIN_TPT_G};

use crate::error::TrainError;
use crate::linalg::cholesky::solve_uplo_u_cholesky;
use crate::solver::model::LModalBiquadF64;
use crate::wide_gram::{uplo_u_index, uplo_u_packed_len};

#[inline(always)]
fn c_mul(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]]
}

#[inline(always)]
fn c_conj(a: [f64; 2]) -> [f64; 2] {
    [a[0], -a[1]]
}

#[inline(always)]
fn c_div(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    let inv = 1.0 / (b[0] * b[0] + b[1] * b[1]).max(1.0e-30);
    [
        (a[0] * b[0] + a[1] * b[1]) * inv,
        (a[1] * b[0] - a[0] * b[1]) * inv,
    ]
}

/// Inputs for analytic Gauss–Newton refinement of `L_modal` poles `(ln g_m, k_m)`.
pub(in super::super) struct ModalPoleGnCtx<'a> {
    pub freqs_hz: &'a [f64],
    pub t_dense_l: &'a [[f64; 2]],
    pub t_dense_r: &'a [[f64; 2]],
    pub er_l: &'a [[f64; 2]],
    pub er_r: &'a [[f64; 2]],
    pub h_bla_l: &'a [[f64; 2]],
    pub h_bla_r: &'a [[f64; 2]],
    pub weights: &'a [f64],
    pub sample_rate_hz: f64,
    pub num_iters: usize,
}

/// Evaluates `L_modal`, its linear basis `(v_lp, v_bp)`, and its exact per-biquad Jacobians w.r.t.
/// `(ln g_j, k_j)` at a single bin `omega = tan(pi * f / fs)` for one channel using the unitary
/// all-pass identity `A_j^{-1} = A_j*`.
#[allow(clippy::too_many_arguments)]
fn eval_modal_and_jac_bin(
    biquads: &[LModalBiquadF64],
    g_vec: &[f64],
    k_vec: &[f64],
    omega: f64,
    is_right: bool,
    out_v_lp: &mut [[f64; 2]],
    out_v_bp: &mut [[f64; 2]],
    out_jac_lng: &mut [[f64; 2]],
    out_jac_k: &mut [[f64; 2]],
) -> [f64; 2] {
    let m = biquads.len();
    let mut u_in = [[0.0_f64; 2]; 32];
    let mut ap = [[0.0_f64; 2]; 32];
    let mut h_lp = [[0.0_f64; 2]; 32];
    let mut h_bp = [[0.0_f64; 2]; 32];
    let mut contrib = [[0.0_f64; 2]; 32];
    let mut u = [1.0_f64, 0.0];
    let mut total = [0.0_f64, 0.0];

    for j in 0..m {
        let g = g_vec[j];
        let k = k_vec[j];
        let d = [g * g - omega * omega, k * g * omega];
        let inv_d = 1.0 / (d[0] * d[0] + d[1] * d[1]).max(1.0e-30);
        let lp = [g * g * d[0] * inv_d, -g * g * d[1] * inv_d];
        let g_om = g * omega;
        let bp = [g_om * d[1] * inv_d, g_om * d[0] * inv_d];
        let a_j = [1.0 - 2.0 * k * bp[0], -2.0 * k * bp[1]];

        u_in[j] = u;
        ap[j] = a_j;
        h_lp[j] = lp;
        h_bp[j] = bp;

        let b = &biquads[j];
        let bg = b.b_gamma.clamp(-64.0, 64.0);
        let wlp = (bg * if is_right { b.w_lp_r } else { b.w_lp_l }).clamp(-64.0, 64.0);
        let wbp = (bg * if is_right { b.w_bp_r } else { b.w_bp_l }).clamp(-64.0, 64.0);
        let v_lp = c_mul(u, lp);
        let v_bp = c_mul(u, bp);
        out_v_lp[j] = v_lp;
        out_v_bp[j] = v_bp;
        let cj = [wlp * v_lp[0] + wbp * v_bp[0], wlp * v_lp[1] + wbp * v_bp[1]];
        contrib[j] = cj;
        total[0] += cj[0];
        total[1] += cj[1];
        u = c_mul(u, a_j);
    }

    // Reverse suffix-sum sweep: S_{j+1} = sum_{r > j} contrib[r], and dS_{j+1}/dA_j = S_{j+1} * A_j*.
    let mut suffix = [0.0_f64, 0.0];
    for j in (0..m).rev() {
        let g = g_vec[j];
        let k = k_vec[j];
        let d = [g * g - omega * omega, k * g * omega];
        let lp = h_lp[j];
        let bp = h_bp[j];
        let dd_dg = [2.0 * g, k * omega];

        // dH_lp/dg = (2*g - H_lp * dD/dg) / D
        let lp_dd = c_mul(lp, dd_dg);
        let dlp_dg = c_div([2.0 * g - lp_dd[0], -lp_dd[1]], d);
        // dH_lp/dk = -H_lp * H_bp
        let dlp_dk_raw = c_mul(lp, bp);
        let dlp_dk = [-dlp_dk_raw[0], -dlp_dk_raw[1]];

        // dH_bp/dg = (j*omega - H_bp * dD/dg) / D
        let bp_dd = c_mul(bp, dd_dg);
        let dbp_dg = c_div([-bp_dd[0], omega - bp_dd[1]], d);
        // dH_bp/dk = -H_bp^2
        let bp2 = c_mul(bp, bp);
        let dbp_dk = [-bp2[0], -bp2[1]];

        // dA/dg = -2*k * dH_bp/dg; dA/dk = -2*H_bp - 2*k * dH_bp/dk
        let da_dg = [-2.0 * k * dbp_dg[0], -2.0 * k * dbp_dg[1]];
        let da_dk = [
            -2.0 * bp[0] - 2.0 * k * dbp_dk[0],
            -2.0 * bp[1] - 2.0 * k * dbp_dk[1],
        ];

        let b = &biquads[j];
        let bg = b.b_gamma.clamp(-64.0, 64.0);
        let wlp = (bg * if is_right { b.w_lp_r } else { b.w_lp_l }).clamp(-64.0, 64.0);
        let wbp = (bg * if is_right { b.w_bp_r } else { b.w_bp_l }).clamp(-64.0, 64.0);

        let local_dg = c_mul(
            u_in[j],
            [
                wlp * dlp_dg[0] + wbp * dbp_dg[0],
                wlp * dlp_dg[1] + wbp * dbp_dg[1],
            ],
        );
        let local_dk = c_mul(
            u_in[j],
            [
                wlp * dlp_dk[0] + wbp * dbp_dk[0],
                wlp * dlp_dk[1] + wbp * dbp_dk[1],
            ],
        );
        let s_tilde = c_mul(suffix, c_conj(ap[j]));
        let down_dg = c_mul(s_tilde, da_dg);
        let down_dk = c_mul(s_tilde, da_dk);

        // Chain rule d/d(ln g) = g * d/dg.
        out_jac_lng[j] = [
            g * (local_dg[0] + down_dg[0]),
            g * (local_dg[1] + down_dg[1]),
        ];
        out_jac_k[j] = [local_dk[0] + down_dk[0], local_dk[1] + down_dk[1]];

        suffix[0] += contrib[j][0];
        suffix[1] += contrib[j][1];
    }
    total
}

/// Refines `L_modal` pole coordinates `(log2_fc_hz, k)` in place via exact analytic
/// Levenberg–Marquardt Gauss–Newton steps directly on the cascade error
/// `||(1 + T_dense + L_modal) * (1 + T_er) - H_BLA||_W^2`.
pub(in super::super) fn refine_l_modal_poles_gn(
    biquads: &mut [LModalBiquadF64],
    ctx: &ModalPoleGnCtx<'_>,
) -> Result<(), TrainError> {
    let m = biquads.len().min(32);
    if m == 0 || ctx.num_iters == 0 {
        return Ok(());
    }
    let sr = ctx.sample_rate_hz;
    let n_all = ctx
        .freqs_hz
        .len()
        .min(ctx.t_dense_l.len())
        .min(ctx.t_dense_r.len())
        .min(ctx.er_l.len())
        .min(ctx.er_r.len())
        .min(ctx.h_bla_l.len())
        .min(ctx.h_bla_r.len())
        .min(ctx.weights.len());
    // Subsample to <= 512 ERB bins (zero comb aliasing on <= 1,020-sample delays, < 0.2 ms/iter).
    let stride = (n_all / 512).max(1);
    let sub_idx: Vec<usize> = (0..n_all).step_by(stride).collect();
    let omegas: Vec<f64> = sub_idx
        .iter()
        .map(|&i| (PI * ctx.freqs_hz[i].clamp(1.0, 0.49 * sr) / sr).tan())
        .collect();
    let sw_vec: Vec<f64> = sub_idx
        .iter()
        .map(|&i| ctx.weights[i].max(1.0e-12).sqrt())
        .collect();

    let min_g = f64::from(MIN_TPT_G);
    let max_g = (PI * 0.47).tan();
    let min_k = f64::from(L_MODAL_MIN_K);
    let max_k = f64::from(L_MODAL_MAX_K);

    let mut g_vec: Vec<f64> = biquads[..m]
        .iter()
        .map(|b| {
            let fc = 2.0_f64.powf(b.log2_fc_hz).clamp(15.0, 0.47 * sr);
            (PI * fc / sr).tan().clamp(min_g, max_g)
        })
        .collect();
    let mut k_vec: Vec<f64> = biquads[..m]
        .iter()
        .map(|b| b.k.clamp(min_k, max_k))
        .collect();

    // Jointly solve [dw_lp_l, dw_bp_l (2*m), dw_lp_r, dw_bp_r (2*m), d_lng, dk (2*m)] so poles
    // and linear residues move together without Q^2 alternating coordinate-descent zigzagging.
    let d_w = 2 * m;
    let dim = 6 * m;
    let mut gram = vec![0.0_f64; uplo_u_packed_len(dim)];
    let mut rhs = vec![0.0_f64; dim];
    let mut row_l = vec![[0.0_f64; 2]; dim];
    let mut row_r = vec![[0.0_f64; 2]; dim];
    let mut v_lp = vec![[0.0_f64; 2]; m];
    let mut v_bp = vec![[0.0_f64; 2]; m];
    let mut jac_lng = vec![[0.0_f64; 2]; m];
    let mut jac_k = vec![[0.0_f64; 2]; m];

    let mut lambda = 1.0e-3_f64;
    let eval_cost = |bqs: &[LModalBiquadF64], gv: &[f64], kv: &[f64]| -> f64 {
        let mut vl = [[0.0_f64; 2]; 32];
        let mut vb = [[0.0_f64; 2]; 32];
        let mut jl = [[0.0_f64; 2]; 32];
        let mut jk = [[0.0_f64; 2]; 32];
        let mut loss = 0.0_f64;
        for (si, &i) in sub_idx.iter().enumerate() {
            let om = omegas[si];
            let ml = eval_modal_and_jac_bin(
                bqs,
                gv,
                kv,
                om,
                false,
                &mut vl[..m],
                &mut vb[..m],
                &mut jl[..m],
                &mut jk[..m],
            );
            let mr = eval_modal_and_jac_bin(
                bqs,
                gv,
                kv,
                om,
                true,
                &mut vl[..m],
                &mut vb[..m],
                &mut jl[..m],
                &mut jk[..m],
            );
            let hl = [
                1.0 + ctx.t_dense_l[i][0] + ml[0],
                ctx.t_dense_l[i][1] + ml[1],
            ];
            let hr = [
                1.0 + ctx.t_dense_r[i][0] + mr[0],
                ctx.t_dense_r[i][1] + mr[1],
            ];
            let el = [1.0 + ctx.er_l[i][0], ctx.er_l[i][1]];
            let er = [1.0 + ctx.er_r[i][0], ctx.er_r[i][1]];
            let pl = c_mul(hl, el);
            let pr = c_mul(hr, er);
            let dl0 = pl[0] - ctx.h_bla_l[i][0];
            let dl1 = pl[1] - ctx.h_bla_l[i][1];
            let dr0 = pr[0] - ctx.h_bla_r[i][0];
            let dr1 = pr[1] - ctx.h_bla_r[i][1];
            let w = ctx.weights[i].max(1.0e-12);
            loss += w * (dl0 * dl0 + dl1 * dl1 + dr0 * dr0 + dr1 * dr1);
        }
        loss
    };
    let mut cur_cost = eval_cost(&biquads[..m], &g_vec, &k_vec);

    for _ in 0..ctx.num_iters {
        gram.fill(0.0);
        rhs.fill(0.0);
        for (si, &i) in sub_idx.iter().enumerate() {
            let om = omegas[si];
            let sw = sw_vec[si];
            let el = [1.0 + ctx.er_l[i][0], ctx.er_l[i][1]];
            let er = [1.0 + ctx.er_r[i][0], ctx.er_r[i][1]];
            let el_w = [el[0] * sw, el[1] * sw];
            let er_w = [er[0] * sw, er[1] * sw];

            let ml = eval_modal_and_jac_bin(
                &biquads[..m],
                &g_vec,
                &k_vec,
                om,
                false,
                &mut v_lp,
                &mut v_bp,
                &mut jac_lng,
                &mut jac_k,
            );
            let hl = [
                1.0 + ctx.t_dense_l[i][0] + ml[0],
                ctx.t_dense_l[i][1] + ml[1],
            ];
            let pl = c_mul(hl, el);
            let res_l = [
                (ctx.h_bla_l[i][0] - pl[0]) * sw,
                (ctx.h_bla_l[i][1] - pl[1]) * sw,
            ];
            for j in 0..m {
                let bg = biquads[j].b_gamma.clamp(-64.0, 64.0);
                let vl_e = c_mul(v_lp[j], el_w);
                let vb_e = c_mul(v_bp[j], el_w);
                row_l[2 * j] = [bg * vl_e[0], bg * vl_e[1]];
                row_l[2 * j + 1] = [bg * vb_e[0], bg * vb_e[1]];
                row_l[d_w + 2 * j] = [0.0, 0.0];
                row_l[d_w + 2 * j + 1] = [0.0, 0.0];
                row_l[2 * d_w + 2 * j] = c_mul(jac_lng[j], el_w);
                row_l[2 * d_w + 2 * j + 1] = c_mul(jac_k[j], el_w);
            }

            let mr = eval_modal_and_jac_bin(
                &biquads[..m],
                &g_vec,
                &k_vec,
                om,
                true,
                &mut v_lp,
                &mut v_bp,
                &mut jac_lng,
                &mut jac_k,
            );
            let hr = [
                1.0 + ctx.t_dense_r[i][0] + mr[0],
                ctx.t_dense_r[i][1] + mr[1],
            ];
            let pr = c_mul(hr, er);
            let res_r = [
                (ctx.h_bla_r[i][0] - pr[0]) * sw,
                (ctx.h_bla_r[i][1] - pr[1]) * sw,
            ];
            for j in 0..m {
                let bg = biquads[j].b_gamma.clamp(-64.0, 64.0);
                let vl_e = c_mul(v_lp[j], er_w);
                let vb_e = c_mul(v_bp[j], er_w);
                row_r[2 * j] = [0.0, 0.0];
                row_r[2 * j + 1] = [0.0, 0.0];
                row_r[d_w + 2 * j] = [bg * vl_e[0], bg * vl_e[1]];
                row_r[d_w + 2 * j + 1] = [bg * vb_e[0], bg * vb_e[1]];
                row_r[2 * d_w + 2 * j] = c_mul(jac_lng[j], er_w);
                row_r[2 * d_w + 2 * j + 1] = c_mul(jac_k[j], er_w);
            }

            // Exploit zero L-weight x R-weight cross-block while accumulating Gram & RHS.
            for c in 0..d_w {
                let lc = row_l[c];
                rhs[c] += lc[0] * res_l[0] + lc[1] * res_l[1];
                let col_off = uplo_u_index(0, c);
                for r in 0..=c {
                    let lr = row_l[r];
                    gram[col_off + r] += lr[0] * lc[0] + lr[1] * lc[1];
                }
            }
            for c in d_w..(2 * d_w) {
                let rc = row_r[c];
                rhs[c] += rc[0] * res_r[0] + rc[1] * res_r[1];
                let col_off = uplo_u_index(0, c);
                for r in d_w..=c {
                    let rr = row_r[r];
                    gram[col_off + r] += rr[0] * rc[0] + rr[1] * rc[1];
                }
            }
            for c in (2 * d_w)..dim {
                let lc = row_l[c];
                let rc = row_r[c];
                rhs[c] += lc[0] * res_l[0] + lc[1] * res_l[1] + rc[0] * res_r[0] + rc[1] * res_r[1];
                let col_off = uplo_u_index(0, c);
                for r in 0..d_w {
                    let lr = row_l[r];
                    gram[col_off + r] += lr[0] * lc[0] + lr[1] * lc[1];
                }
                for r in d_w..(2 * d_w) {
                    let rr = row_r[r];
                    gram[col_off + r] += rr[0] * rc[0] + rr[1] * rc[1];
                }
                for r in (2 * d_w)..=c {
                    let lr = row_l[r];
                    let rr = row_r[r];
                    gram[col_off + r] +=
                        lr[0] * lc[0] + lr[1] * lc[1] + rr[0] * rc[0] + rr[1] * rc[1];
                }
            }
        }

        // Damped LM step with per-column relative damping and monotone acceptance.
        let mut accepted = false;
        for _bt in 0..3 {
            let mut g_damped = gram.clone();
            for c in 0..dim {
                let idx = uplo_u_index(c, c);
                g_damped[idx] += (g_damped[idx] * lambda).max(1.0e-8);
            }
            let Ok(step) = solve_uplo_u_cholesky(&g_damped, &rhs, 1.0e-12) else {
                lambda *= 10.0;
                continue;
            };
            let mut cand_bq = biquads[..m].to_vec();
            let mut cand_g = g_vec.clone();
            let mut cand_k = k_vec.clone();
            for j in 0..m {
                cand_bq[j].w_lp_l = (biquads[j].w_lp_l + step[2 * j]).clamp(-64.0, 64.0);
                cand_bq[j].w_bp_l = (biquads[j].w_bp_l + step[2 * j + 1]).clamp(-64.0, 64.0);
                cand_bq[j].w_lp_r = (biquads[j].w_lp_r + step[d_w + 2 * j]).clamp(-64.0, 64.0);
                cand_bq[j].w_bp_r = (biquads[j].w_bp_r + step[d_w + 2 * j + 1]).clamp(-64.0, 64.0);
                let dlng = step[2 * d_w + 2 * j].clamp(-0.25, 0.25);
                let dk = step[2 * d_w + 2 * j + 1].clamp(-0.25, 0.25);
                cand_g[j] = (g_vec[j] * dlng.exp()).clamp(min_g, max_g);
                cand_k[j] = (k_vec[j] + dk).clamp(min_k, max_k);
            }
            let cand_cost = eval_cost(&cand_bq, &cand_g, &cand_k);
            if cand_cost < cur_cost {
                biquads[..m].copy_from_slice(&cand_bq);
                g_vec = cand_g;
                k_vec = cand_k;
                cur_cost = cand_cost;
                lambda = (lambda * 0.25).max(1.0e-7);
                accepted = true;
                break;
            }
            lambda = (lambda * 5.0).min(1.0e2);
        }
        if !accepted {
            break;
        }
    }

    for j in 0..m {
        let fc = (g_vec[j].atan() * sr / PI).clamp(15.0, 0.47 * sr);
        biquads[j].log2_fc_hz = fc.log2();
        biquads[j].k = k_vec[j];
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ap_modal_pole_jacobian_matches_central_fd() {
        let sr = 48_000.0;
        let biquads = [
            LModalBiquadF64 {
                log2_fc_hz: 180.0_f64.log2(),
                k: 0.22,
                b_gamma: 1.0,
                w_lp_l: 0.35,
                w_lp_r: -0.20,
                w_bp_l: -0.25,
                w_bp_r: 0.30,
                ..LModalBiquadF64::default()
            },
            LModalBiquadF64 {
                log2_fc_hz: 920.0_f64.log2(),
                k: 0.18,
                b_gamma: 1.0,
                w_lp_l: -0.28,
                w_lp_r: 0.15,
                w_bp_l: 0.40,
                w_bp_r: -0.32,
                ..LModalBiquadF64::default()
            },
            LModalBiquadF64 {
                log2_fc_hz: 3_100.0_f64.log2(),
                k: 0.25,
                b_gamma: 1.0,
                w_lp_l: 0.19,
                w_lp_r: 0.24,
                w_bp_l: -0.17,
                w_bp_r: 0.21,
                ..LModalBiquadF64::default()
            },
        ];
        let g_vec: Vec<f64> = biquads
            .iter()
            .map(|b| (PI * 2.0_f64.powf(b.log2_fc_hz) / sr).tan())
            .collect();
        let k_vec: Vec<f64> = biquads.iter().map(|b| b.k).collect();
        let omega = (PI * 740.0 / sr).tan();
        let mut v_lp = vec![[0.0; 2]; 3];
        let mut v_bp = vec![[0.0; 2]; 3];
        let mut jac_lng = vec![[0.0; 2]; 3];
        let mut jac_k = vec![[0.0; 2]; 3];
        let _ = eval_modal_and_jac_bin(
            &biquads,
            &g_vec,
            &k_vec,
            omega,
            false,
            &mut v_lp,
            &mut v_bp,
            &mut jac_lng,
            &mut jac_k,
        );

        let eps = 1.0e-6_f64;
        let mut dv_a = vec![[0.0; 2]; 3];
        let mut dv_b = vec![[0.0; 2]; 3];
        let mut dummy_a = vec![[0.0; 2]; 3];
        let mut dummy_b = vec![[0.0; 2]; 3];
        for j in 0..3 {
            let mut gp = g_vec.clone();
            let mut gm = g_vec.clone();
            gp[j] *= eps.exp();
            gm[j] *= (-eps).exp();
            let vp = eval_modal_and_jac_bin(
                &biquads,
                &gp,
                &k_vec,
                omega,
                false,
                &mut dv_a,
                &mut dv_b,
                &mut dummy_a,
                &mut dummy_b,
            );
            let vm = eval_modal_and_jac_bin(
                &biquads,
                &gm,
                &k_vec,
                omega,
                false,
                &mut dv_a,
                &mut dv_b,
                &mut dummy_a,
                &mut dummy_b,
            );
            let fd_g = [(vp[0] - vm[0]) / (2.0 * eps), (vp[1] - vm[1]) / (2.0 * eps)];
            let err_g = (jac_lng[j][0] - fd_g[0]).hypot(jac_lng[j][1] - fd_g[1]);
            let norm_g = fd_g[0].hypot(fd_g[1]).max(1.0e-8);
            assert!(
                err_g / norm_g < 1.0e-7,
                "biquad {j} d/d(ln g) FD mismatch: rel={:.2e}",
                err_g / norm_g
            );

            let mut kp = k_vec.clone();
            let mut km = k_vec.clone();
            kp[j] += eps;
            km[j] -= eps;
            let vp = eval_modal_and_jac_bin(
                &biquads,
                &g_vec,
                &kp,
                omega,
                false,
                &mut dv_a,
                &mut dv_b,
                &mut dummy_a,
                &mut dummy_b,
            );
            let vm = eval_modal_and_jac_bin(
                &biquads,
                &g_vec,
                &km,
                omega,
                false,
                &mut dv_a,
                &mut dv_b,
                &mut dummy_a,
                &mut dummy_b,
            );
            let fd_k = [(vp[0] - vm[0]) / (2.0 * eps), (vp[1] - vm[1]) / (2.0 * eps)];
            let err_k = (jac_k[j][0] - fd_k[0]).hypot(jac_k[j][1] - fd_k[1]);
            let norm_k = fd_k[0].hypot(fd_k[1]).max(1.0e-8);
            assert!(
                err_k / norm_k < 1.0e-7,
                "biquad {j} d/dk FD mismatch: rel={:.2e}",
                err_k / norm_k
            );
        }
    }
}
