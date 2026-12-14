//! Golub–Pereyra Variable-Projection line search for stereo-asymmetric coupled
//! `([L_4 -> M_4 -> L_5], g_0, T_refl)` Gauss–Newton steps (`ADR-0030`,
//! `ref[dsp.op-m.kautz.pole-extraction]`, `ref[dsp.op-t.ring.declaration]`).
//!
//! Common-onset stereo alignment shifts both channels by $\min(\tau_L, \tau_R)$ to preserve
//! inter-aural time differences (`ITD`), leaving any delayed channel with zero lag-0 direct
//! feedthrough ($h_c[0] = 0$). Re-solving `(w_lp, w_bp, g_0)` in closed form (`cab_dim x cab_dim`
//! `uplo='U'` Cholesky) onto `(1 + T_refl(alpha))` across `alpha in [1.0, 0.5, 0.25, 0.125, 0.0]`
//! eliminates second-order bilinear $\Delta H_{\text{post}} \cdot \Delta T_{\text{refl}}$ cross-term
//! error on asymmetric stereo channels while leaving symmetric/mono Gauss–Newton `0-ULP` unchanged.

use crate::linalg::cholesky::solve_uplo_u_cholesky;
use crate::wide_gram::{uplo_u_index, uplo_u_packed_len};

use super::super::CoupledModalBasis;

pub(super) struct VarProBacktrackCtx<'a> {
    pub(super) m: usize,
    pub(super) n: usize,
    pub(super) n_rows: usize,
    pub(super) use_dual_m4: bool,
    pub(super) cab_dim: usize,
    pub(super) d_er: usize,
    pub(super) ridge_rel: f64,
    pub(super) basis: &'a CoupledModalBasis,
    pub(super) basis_m4_opt: Option<&'a CoupledModalBasis>,
    pub(super) sw_vec: &'a [f64],
    pub(super) h_bla: &'a [[f64; 2]],
    pub(super) er_cur_gains: &'a [f64],
    pub(super) tau_re: &'a [f64],
    pub(super) tau_im: &'a [f64],
}

#[must_use]
pub(super) fn has_stereo_channel_asymmetry(h_l: &[[f64; 2]], h_r: &[[f64; 2]], n: usize) -> bool {
    let lim = n.min(h_l.len()).min(h_r.len());
    let max_mag_sq = (0..lim)
        .map(|i| {
            (h_l[i][0] * h_l[i][0] + h_l[i][1] * h_l[i][1])
                .max(h_r[i][0] * h_r[i][0] + h_r[i][1] * h_r[i][1])
        })
        .fold(0.0_f64, f64::max);
    let h_tol_sq = (1.0e-12 * max_mag_sq).max(1.0e-20);
    (0..lim).any(|i| {
        let dr = h_l[i][0] - h_r[i][0];
        let di = h_l[i][1] - h_r[i][1];
        dr * dr + di * di > h_tol_sq
    })
}

pub(super) fn resolve_stereo_channel_step_varpro(
    gn_sol: Vec<f64>,
    ctx: &VarProBacktrackCtx<'_>,
) -> Vec<f64> {
    if ctx.d_er == 0 {
        return gn_sol;
    }
    let mut best_cab_sol = gn_sol[..ctx.cab_dim].to_vec();
    let mut best_er_gains: Vec<f64> = (0..ctx.d_er)
        .map(|r| (ctx.er_cur_gains[r] + gn_sol[ctx.cab_dim + r]).clamp(-4.0, 4.0))
        .collect();
    let mut best_err = f64::INFINITY;
    let mut cab_cols_re = vec![0.0_f64; ctx.cab_dim * ctx.n_rows];
    let mut cab_cols_im = vec![0.0_f64; ctx.cab_dim * ctx.n_rows];
    let mut cab_gram = vec![0.0_f64; uplo_u_packed_len(ctx.cab_dim)];
    let mut cab_rhs = vec![0.0_f64; ctx.cab_dim];
    let mut er_freq = vec![[0.0_f64; 2]; ctx.n];

    for alpha in [1.0_f64, 0.5, 0.25, 0.125, 0.0] {
        let cand_er: Vec<f64> = (0..ctx.d_er)
            .map(|r| (ctx.er_cur_gains[r] + alpha * gn_sol[ctx.cab_dim + r]).clamp(-4.0, 4.0))
            .collect();
        populate_cab_design_for_er_gains(
            &cand_er,
            ctx,
            &mut er_freq,
            &mut cab_cols_re,
            &mut cab_cols_im,
        );
        cab_gram.fill(0.0);
        cab_rhs.fill(0.0);
        for c in 0..ctx.cab_dim {
            let cr = &cab_cols_re[c * ctx.n_rows..(c + 1) * ctx.n_rows];
            let ci = &cab_cols_im[c * ctx.n_rows..(c + 1) * ctx.n_rows];
            let mut acc_rhs = 0.0_f64;
            for i in 0..ctx.n {
                let sw = ctx.sw_vec[i];
                let br = ctx.h_bla[i][0] * sw;
                let bi = ctx.h_bla[i][1] * sw;
                acc_rhs += cr[i] * br + ci[i] * bi;
                if ctx.use_dual_m4 {
                    acc_rhs += cr[ctx.n + i] * br + ci[ctx.n + i] * bi;
                }
            }
            cab_rhs[c] = acc_rhs;
            let col_off = uplo_u_index(0, c);
            for r in 0..=c {
                let rr = &cab_cols_re[r * ctx.n_rows..(r + 1) * ctx.n_rows];
                let ri = &cab_cols_im[r * ctx.n_rows..(r + 1) * ctx.n_rows];
                let mut acc = 0.0_f64;
                for i in 0..ctx.n_rows {
                    acc += rr[i] * cr[i] + ri[i] * ci[i];
                }
                cab_gram[col_off + r] = acc;
            }
        }
        let mut cdmax = 0.0_f64;
        for c in 0..ctx.cab_dim {
            cdmax = cdmax.max(cab_gram[uplo_u_index(c, c)]);
        }
        let Ok(cab_sol) =
            solve_uplo_u_cholesky(&cab_gram, &cab_rhs, (cdmax * ctx.ridge_rel).max(1.0e-12))
        else {
            continue;
        };
        let err = eval_cab_sol_cascade_err(&cab_sol, ctx, &cab_cols_re, &cab_cols_im);
        if err < best_err {
            best_err = err;
            best_cab_sol = cab_sol;
            best_er_gains = cand_er;
        }
    }

    let mut out = vec![0.0_f64; ctx.cab_dim + ctx.d_er];
    out[..ctx.cab_dim].copy_from_slice(&best_cab_sol);
    for (r, &g_new) in best_er_gains.iter().enumerate() {
        out[ctx.cab_dim + r] = g_new - ctx.er_cur_gains[r];
    }
    out
}

fn populate_cab_design_for_er_gains(
    er_gains: &[f64],
    ctx: &VarProBacktrackCtx<'_>,
    er_freq: &mut [[f64; 2]],
    cab_cols_re: &mut [f64],
    cab_cols_im: &mut [f64],
) {
    er_freq.fill([0.0, 0.0]);
    for (r, &g_r) in er_gains.iter().enumerate() {
        if g_r == 0.0 {
            continue;
        }
        let src_off = r * ctx.n;
        for (i, slot) in er_freq.iter_mut().enumerate().take(ctx.n) {
            slot[0] += g_r * ctx.tau_re[src_off + i];
            slot[1] += g_r * ctx.tau_im[src_off + i];
        }
    }
    for j in 0..ctx.m {
        let lp_off = (2 * j) * ctx.n_rows;
        let bp_off = (2 * j + 1) * ctx.n_rows;
        for (i, ef) in er_freq.iter().enumerate().take(ctx.n) {
            let sw = ctx.sw_vec[i];
            let e_r = (1.0 + ef[0]) * sw;
            let e_i = ef[1] * sw;
            let [lr, li] = ctx.basis.lp[j][i];
            let [br, bi] = ctx.basis.bp[j][i];
            cab_cols_re[lp_off + i] = lr * e_r - li * e_i;
            cab_cols_im[lp_off + i] = lr * e_i + li * e_r;
            cab_cols_re[bp_off + i] = br * e_r - bi * e_i;
            cab_cols_im[bp_off + i] = br * e_i + bi * e_r;
            if let Some(b4) = ctx.basis_m4_opt {
                let [lr4, li4] = b4.lp[j][i];
                let [br4, bi4] = b4.bp[j][i];
                cab_cols_re[lp_off + ctx.n + i] = lr4 * e_r - li4 * e_i;
                cab_cols_im[lp_off + ctx.n + i] = lr4 * e_i + li4 * e_r;
                cab_cols_re[bp_off + ctx.n + i] = br4 * e_r - bi4 * e_i;
                cab_cols_im[bp_off + ctx.n + i] = br4 * e_i + bi4 * e_r;
            }
        }
    }
    let g0_off = (2 * ctx.m) * ctx.n_rows;
    for (i, ef) in er_freq.iter().enumerate().take(ctx.n) {
        let sw = ctx.sw_vec[i];
        cab_cols_re[g0_off + i] = (1.0 + ef[0]) * sw;
        cab_cols_im[g0_off + i] = ef[1] * sw;
        if ctx.use_dual_m4 {
            cab_cols_re[g0_off + ctx.n + i] = (1.0 + ef[0]) * sw;
            cab_cols_im[g0_off + ctx.n + i] = ef[1] * sw;
        }
    }
}

fn eval_cab_sol_cascade_err(
    cab_sol: &[f64],
    ctx: &VarProBacktrackCtx<'_>,
    cab_cols_re: &[f64],
    cab_cols_im: &[f64],
) -> f64 {
    let mut err = 0.0_f64;
    for i in 0..ctx.n {
        let sw = ctx.sw_vec[i];
        let (mut pr, mut pi) = (0.0_f64, 0.0_f64);
        for (c, &wc) in cab_sol.iter().enumerate() {
            let wc_c = wc.clamp(-64.0, 64.0);
            pr += wc_c * cab_cols_re[c * ctx.n_rows + i];
            pi += wc_c * cab_cols_im[c * ctx.n_rows + i];
        }
        let dr = pr - ctx.h_bla[i][0] * sw;
        let di = pi - ctx.h_bla[i][1] * sw;
        err += dr * dr + di * di;
        if ctx.use_dual_m4 {
            let (mut pr4, mut pi4) = (0.0_f64, 0.0_f64);
            for (c, &wc) in cab_sol.iter().enumerate() {
                let wc_c = wc.clamp(-64.0, 64.0);
                pr4 += wc_c * cab_cols_re[c * ctx.n_rows + ctx.n + i];
                pi4 += wc_c * cab_cols_im[c * ctx.n_rows + ctx.n + i];
            }
            let dr4 = pr4 - ctx.h_bla[i][0] * sw;
            let di4 = pi4 - ctx.h_bla[i][1] * sw;
            err += dr4 * dr4 + di4 * di4;
        }
    }
    err
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_stereo_asymmetry_tolerance_and_zero_er_passthrough() {
        let h_l = [[1.0_f64, 0.0], [0.5, -0.25]];
        let h_r_near = [[1.0 + 1.0e-11, 0.0], [0.5, -0.25 - 1.0e-11]];
        let h_r_asym = [[0.0, -0.68], [0.2, 0.4]];
        assert!(!has_stereo_channel_asymmetry(&h_l, &h_r_near, 2));
        assert!(has_stereo_channel_asymmetry(&h_l, &h_r_asym, 2));

        let basis = CoupledModalBasis {
            lp: Vec::new(),
            bp: Vec::new(),
        };
        let ctx = VarProBacktrackCtx {
            m: 0,
            n: 2,
            n_rows: 2,
            use_dual_m4: false,
            cab_dim: 1,
            d_er: 0,
            ridge_rel: 1.0e-6,
            basis: &basis,
            basis_m4_opt: None,
            sw_vec: &[1.0, 1.0],
            h_bla: &h_l,
            er_cur_gains: &[],
            tau_re: &[],
            tau_im: &[],
        };
        assert_eq!(
            resolve_stereo_channel_step_varpro(vec![0.75], &ctx),
            vec![0.75]
        );
    }
}
