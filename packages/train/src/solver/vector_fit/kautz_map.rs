//! Exact AP-chained `L_modal` frequency-domain Kautz basis evaluation, energy-ranked Matryoshka
//! pole ordering (`[8, 16, 24, 32]`), `O(K * N_bins)` symmetric-Toeplitz monic `T_dense` FIR
//! solver, and linear `T_sparse_ER` gain solver (`ADR-0030`, `ref[dsp.op-m.kautz.pole-extraction]`).

use core::f64::consts::{PI, TAU};

use dnam_kernels::{ER_SPARSE_MAX_DELAY_INT, L_MODAL_MAX_K, L_MODAL_MIN_K, MIN_TPT_G};

use crate::error::TrainError;
use crate::linalg::cholesky::solve_uplo_u_cholesky_2ch;
use crate::solver::model::{LModalBiquadF64, SparseErTapF64};
use crate::wide_gram::{uplo_u_index, uplo_u_packed_len};

use super::sk_solver::RelocatedModalPole;

mod joint_er;
mod pole_gn;
pub(super) use joint_er::solve_joint_cab_and_er_gains_erb;
pub(crate) use pole_gn::{ModalPoleGnCtx, refine_l_modal_poles_gn};

/// Evaluated AP-chained `L_modal` frequency-domain basis `(LP, BP)` across ERB bins.
pub(super) struct ApModalBasis {
    pub lp: Vec<Vec<[f64; 2]>>,
    pub bp: Vec<Vec<[f64; 2]>>,
}

/// Evaluates the exact AP-chained `L_modal` basis `(psi_lp[m][k], psi_bp[m][k])` at `freqs_hz`
/// matching `node2_bptt::step_node2_cab_and_er_forward` to machine precision.
pub(super) fn eval_ap_modal_basis(
    poles: &[RelocatedModalPole],
    freqs_hz: &[f64],
    sample_rate_hz: f64,
) -> ApModalBasis {
    let m = poles.len();
    let n = freqs_hz.len();
    let mut psi_lp = vec![vec![[0.0_f64; 2]; n]; m];
    let mut psi_bp = vec![vec![[0.0_f64; 2]; n]; m];
    let omegas: Vec<f64> = freqs_hz
        .iter()
        .map(|&f| (PI * f.clamp(1.0, 0.49 * sample_rate_hz) / sample_rate_hz).tan())
        .collect();
    let mut u_ap = vec![[1.0_f64, 0.0]; n];

    for (j, pole) in poles.iter().enumerate() {
        let g = pole.g.clamp(f64::from(MIN_TPT_G), 64.0);
        let k = pole
            .k
            .clamp(f64::from(L_MODAL_MIN_K), f64::from(L_MODAL_MAX_K));
        let g2 = g * g;
        let two_k = 2.0 * k;
        let lp_row = &mut psi_lp[j];
        let bp_row = &mut psi_bp[j];
        for i in 0..n {
            let om = omegas[i];
            let dr = g2 - om * om;
            let di = k * g * om;
            let inv_d = 1.0 / (dr * dr + di * di).max(1.0e-30);
            // H_lp = g^2 / (dr + j*di)
            let h_lp_re = g2 * dr * inv_d;
            let h_lp_im = -g2 * di * inv_d;
            // H_bp = (j*g*om) / (dr + j*di)
            let g_om = g * om;
            let h_bp_re = g_om * di * inv_d;
            let h_bp_im = g_om * dr * inv_d;

            let [ur, ui] = u_ap[i];
            lp_row[i] = [ur * h_lp_re - ui * h_lp_im, ur * h_lp_im + ui * h_lp_re];
            let bp_re = ur * h_bp_re - ui * h_bp_im;
            let bp_im = ur * h_bp_im + ui * h_bp_re;
            bp_row[i] = [bp_re, bp_im];
            // u_{j+1} = u_j - 2*k * v_bp
            u_ap[i] = [ur - two_k * bp_re, ui - two_k * bp_im];
        }
    }
    ApModalBasis {
        lp: psi_lp,
        bp: psi_bp,
    }
}

/// Evaluates `L_modal(e^{jw})` for a slice of [`LModalBiquadF64`] across `freqs_hz`.
#[must_use]
pub fn eval_l_modal_at_freqs(
    biquads: &[LModalBiquadF64],
    freqs_hz: &[f64],
    sample_rate_hz: f64,
) -> (Vec<[f64; 2]>, Vec<[f64; 2]>) {
    let n = freqs_hz.len();
    let mut out_l = vec![[0.0_f64; 2]; n];
    let mut out_r = vec![[0.0_f64; 2]; n];
    if biquads.is_empty() || n == 0 {
        return (out_l, out_r);
    }
    let poles: Vec<RelocatedModalPole> = biquads
        .iter()
        .map(|b| {
            let fc = 2.0_f64
                .powf(b.log2_fc_hz)
                .clamp(10.0, 0.48 * sample_rate_hz);
            let g = (PI * fc / sample_rate_hz)
                .tan()
                .clamp(f64::from(MIN_TPT_G), 64.0);
            RelocatedModalPole {
                g,
                log2_fc_hz: b.log2_fc_hz,
                k: b.k
                    .clamp(f64::from(L_MODAL_MIN_K), f64::from(L_MODAL_MAX_K)),
            }
        })
        .collect();
    let basis = eval_ap_modal_basis(&poles, freqs_hz, sample_rate_hz);
    let (psi_lp, psi_bp) = (&basis.lp, &basis.bp);
    for (j, b) in biquads.iter().enumerate() {
        let bg = b.b_gamma.clamp(-64.0, 64.0);
        let wlp_l = (bg * b.w_lp_l).clamp(-64.0, 64.0);
        let wlp_r = (bg * b.w_lp_r).clamp(-64.0, 64.0);
        let wbp_l = (bg * b.w_bp_l).clamp(-64.0, 64.0);
        let wbp_r = (bg * b.w_bp_r).clamp(-64.0, 64.0);
        if wlp_l == 0.0 && wlp_r == 0.0 && wbp_l == 0.0 && wbp_r == 0.0 {
            continue;
        }
        for i in 0..n {
            let [lpr, lpi] = psi_lp[j][i];
            let [bpr, bpi] = psi_bp[j][i];
            out_l[i][0] += wlp_l * lpr + wbp_l * bpr;
            out_l[i][1] += wlp_l * lpi + wbp_l * bpi;
            out_r[i][0] += wlp_r * lpr + wbp_r * bpr;
            out_r[i][1] += wlp_r * lpi + wbp_r * bpi;
        }
    }
    (out_l, out_r)
}

/// Evaluates monic `T_dense` causal FIR $\sum_{k=1}^{K} h_{k-1} e^{-j k \omega}$ across `freqs_hz`.
#[must_use]
pub fn eval_t_dense_at_freqs(
    t_dense_l: &[f64],
    t_dense_r: &[f64],
    freqs_hz: &[f64],
    sample_rate_hz: f64,
) -> (Vec<[f64; 2]>, Vec<[f64; 2]>) {
    let n = freqs_hz.len();
    let mut out_l = vec![[0.0_f64; 2]; n];
    let mut out_r = vec![[0.0_f64; 2]; n];
    let k_len = t_dense_l.len().min(t_dense_r.len());
    if k_len == 0 || n == 0 {
        return (out_l, out_r);
    }
    for (i, &f_hz) in freqs_hz.iter().enumerate() {
        let w = TAU * f_hz / sample_rate_hz;
        let (sw, cw) = w.sin_cos();
        // Recurrence z^{-k} starting from k = 1: (cw, -sw)
        let mut zr = cw;
        let mut zi = -sw;
        let (mut rl, mut il, mut rr, mut ir) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
        for k in 0..k_len {
            let hl = t_dense_l[k];
            let hr = t_dense_r[k];
            rl += hl * zr;
            il += hl * zi;
            rr += hr * zr;
            ir += hr * zi;
            let next_zr = zr * cw + zi * sw;
            let next_zi = zi * cw - zr * sw;
            zr = next_zr;
            zi = next_zi;
        }
        out_l[i] = [rl, il];
        out_r[i] = [rr, ir];
    }
    (out_l, out_r)
}

/// Solves stereo AP-chained `L_modal` readout weights `(w_lp_l/r, w_bp_l/r)` on `2,048` ERB bins
/// against `target_l/r`, ranks biquads by descending modal energy so Matryoshka prefixes
/// `[8, 16, 24, 32]` carry maximum energy, and re-solves once in the canonical AP order.
pub(super) fn solve_ap_l_modal_weights(
    poles: &[RelocatedModalPole],
    freqs_hz: &[f64],
    target_l: &[[f64; 2]],
    target_r: &[[f64; 2]],
    weights: &[f64],
    sample_rate_hz: f64,
    ridge_rel: f64,
) -> Result<Vec<LModalBiquadF64>, TrainError> {
    let m = poles.len();
    if m == 0 {
        return Ok(Vec::new());
    }
    let first = solve_ap_weights_for_order(
        poles,
        freqs_hz,
        target_l,
        target_r,
        weights,
        sample_rate_hz,
        ridge_rel,
    )?;

    // Rank poles by descending modal contribution energy so Lite (0..8) captures the strongest modes.
    let mut ranked: Vec<(usize, f64)> = first
        .iter()
        .enumerate()
        .map(|(j, b)| {
            let e = b.w_lp_l * b.w_lp_l
                + b.w_lp_r * b.w_lp_r
                + b.w_bp_l * b.w_bp_l
                + b.w_bp_r * b.w_bp_r;
            (j, e)
        })
        .collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
    let ordered_poles: Vec<RelocatedModalPole> = ranked.iter().map(|&(j, _)| poles[j]).collect();

    solve_ap_weights_for_order(
        &ordered_poles,
        freqs_hz,
        target_l,
        target_r,
        weights,
        sample_rate_hz,
        ridge_rel,
    )
}

fn solve_ap_weights_for_order(
    poles: &[RelocatedModalPole],
    freqs_hz: &[f64],
    target_l: &[[f64; 2]],
    target_r: &[[f64; 2]],
    weights: &[f64],
    sample_rate_hz: f64,
    ridge_rel: f64,
) -> Result<Vec<LModalBiquadF64>, TrainError> {
    let m = poles.len();
    let n = freqs_hz
        .len()
        .min(target_l.len())
        .min(target_r.len())
        .min(weights.len());
    let basis = eval_ap_modal_basis(poles, &freqs_hz[..n], sample_rate_hz);
    let (psi_lp, psi_bp) = (&basis.lp, &basis.bp);
    let dim = 2 * m;
    let mut gram = vec![0.0_f64; uplo_u_packed_len(dim)];
    let mut rhs_lr = vec![[0.0_f64; 2]; dim];

    // Flatten weighted basis columns for cache-friendly inner loops.
    let mut col_re = vec![0.0_f64; dim * n];
    let mut col_im = vec![0.0_f64; dim * n];
    for j in 0..m {
        let lp_off = (2 * j) * n;
        let bp_off = (2 * j + 1) * n;
        for i in 0..n {
            let sw = weights[i].max(1.0e-12).sqrt();
            col_re[lp_off + i] = psi_lp[j][i][0] * sw;
            col_im[lp_off + i] = psi_lp[j][i][1] * sw;
            col_re[bp_off + i] = psi_bp[j][i][0] * sw;
            col_im[bp_off + i] = psi_bp[j][i][1] * sw;
        }
    }

    for c in 0..dim {
        let cr = &col_re[c * n..(c + 1) * n];
        let ci = &col_im[c * n..(c + 1) * n];
        let mut rl = 0.0_f64;
        let mut rr = 0.0_f64;
        for i in 0..n {
            let sw = weights[i].max(1.0e-12).sqrt();
            rl += (cr[i] * target_l[i][0] + ci[i] * target_l[i][1]) * sw;
            rr += (cr[i] * target_r[i][0] + ci[i] * target_r[i][1]) * sw;
        }
        rhs_lr[c] = [rl, rr];

        let col_off = uplo_u_index(0, c);
        for r in 0..=c {
            let rr_s = &col_re[r * n..(r + 1) * n];
            let ri_s = &col_im[r * n..(r + 1) * n];
            let mut acc = 0.0_f64;
            for i in 0..n {
                acc += rr_s[i] * cr[i] + ri_s[i] * ci[i];
            }
            gram[col_off + r] = acc;
        }
    }

    let mut diag_max = 0.0_f64;
    for c in 0..dim {
        diag_max = diag_max.max(gram[uplo_u_index(c, c)]);
    }
    let ridge = (diag_max * ridge_rel).max(1.0e-12);
    let sol = solve_uplo_u_cholesky_2ch(&gram, &rhs_lr, ridge)?;
    Ok(poles
        .iter()
        .enumerate()
        .map(|(j, pole)| LModalBiquadF64 {
            log2_fc_hz: pole.log2_fc_hz,
            k: pole.k,
            b_gamma: 1.0,
            w_lp_l: sol[2 * j][0].clamp(-64.0, 64.0),
            w_lp_r: sol[2 * j][1].clamp(-64.0, 64.0),
            w_bp_l: sol[2 * j + 1][0].clamp(-64.0, 64.0),
            w_bp_r: sol[2 * j + 1][1].clamp(-64.0, 64.0),
            ..LModalBiquadF64::default()
        })
        .collect())
}

/// Jointly solved `[L_modal, T_dense]` cabinet parameters on `2,048` ERB bins.
pub(super) struct JointCabSolution {
    pub l_modal: Vec<LModalBiquadF64>,
    pub t_dense_l: Vec<f64>,
    pub t_dense_r: Vec<f64>,
}

/// Solves AP-chained `L_modal` readout weights (`2*M` columns) and monic `T_dense` causal FIR
/// taps (`K` columns) **simultaneously** in one `uplo='U'` Cholesky system across `2,048` ERB
/// bins, using the exact `O(K * N)` Toeplitz lag recurrence for the `K x K` FIR Gram block.
#[allow(clippy::too_many_arguments)]
pub(super) fn solve_joint_l_modal_and_t_dense_erb(
    poles: &[RelocatedModalPole],
    freqs_hz: &[f64],
    target_l: &[[f64; 2]],
    target_r: &[[f64; 2]],
    weights: &[f64],
    sample_rate_hz: f64,
    num_taps: usize,
    ridge_rel: f64,
) -> Result<JointCabSolution, TrainError> {
    let m = poles.len();
    if m == 0 {
        let (hl, hr) = solve_t_dense_toeplitz_erb(
            freqs_hz,
            target_l,
            target_r,
            weights,
            sample_rate_hz,
            num_taps,
            ridge_rel,
        )?;
        return Ok(JointCabSolution {
            l_modal: Vec::new(),
            t_dense_l: hl,
            t_dense_r: hr,
        });
    }
    if num_taps == 0 {
        let l_modal = solve_ap_l_modal_weights(
            poles,
            freqs_hz,
            target_l,
            target_r,
            weights,
            sample_rate_hz,
            ridge_rel,
        )?;
        return Ok(JointCabSolution {
            l_modal,
            t_dense_l: Vec::new(),
            t_dense_r: Vec::new(),
        });
    }

    // Rank poles by descending modal energy on a fast <= 256-bin subgrid (< 0.15 ms) so Lite (0..8)
    // captures the strongest resonances, then perform ONE full-resolution 2,048-bin joint solve.
    let n_all = freqs_hz
        .len()
        .min(target_l.len())
        .min(target_r.len())
        .min(weights.len());
    let stride = (n_all / 256).max(1);
    let ordered_poles: Vec<RelocatedModalPole> = if stride > 1 && poles.len() > 1 {
        let sub_f: Vec<f64> = (0..n_all).step_by(stride).map(|i| freqs_hz[i]).collect();
        let sub_l: Vec<[f64; 2]> = (0..n_all).step_by(stride).map(|i| target_l[i]).collect();
        let sub_r: Vec<[f64; 2]> = (0..n_all).step_by(stride).map(|i| target_r[i]).collect();
        let sub_w: Vec<f64> = (0..n_all).step_by(stride).map(|i| weights[i]).collect();
        let first = solve_joint_for_order(
            poles,
            &sub_f,
            &sub_l,
            &sub_r,
            &sub_w,
            sample_rate_hz,
            num_taps,
            ridge_rel,
        )?;
        let mut ranked: Vec<(usize, f64)> = first
            .l_modal
            .iter()
            .enumerate()
            .map(|(j, b)| {
                let e = b.w_lp_l * b.w_lp_l
                    + b.w_lp_r * b.w_lp_r
                    + b.w_bp_l * b.w_bp_l
                    + b.w_bp_r * b.w_bp_r;
                (j, e)
            })
            .collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
        ranked.iter().map(|&(j, _)| poles[j]).collect()
    } else {
        poles.to_vec()
    };
    solve_joint_for_order(
        &ordered_poles,
        freqs_hz,
        target_l,
        target_r,
        weights,
        sample_rate_hz,
        num_taps,
        ridge_rel,
    )
}

#[allow(clippy::too_many_arguments)]
fn solve_joint_for_order(
    poles: &[RelocatedModalPole],
    freqs_hz: &[f64],
    target_l: &[[f64; 2]],
    target_r: &[[f64; 2]],
    weights: &[f64],
    sample_rate_hz: f64,
    num_taps: usize,
    ridge_rel: f64,
) -> Result<JointCabSolution, TrainError> {
    let m = poles.len();
    let d_mod = 2 * m;
    let dim = d_mod + num_taps;
    let n = freqs_hz
        .len()
        .min(target_l.len())
        .min(target_r.len())
        .min(weights.len());
    let basis = eval_ap_modal_basis(poles, &freqs_hz[..n], sample_rate_hz);

    let mut gram = vec![0.0_f64; uplo_u_packed_len(dim)];
    let mut rhs_lr = vec![[0.0_f64; 2]; dim];

    // Store weighted modal basis both column-major (for modal x modal dot products) and
    // bin-major `[i * d_mod + r]` (contiguous L1D NEON vectorization for modal x FIR cross-block).
    let mut mod_re = vec![0.0_f64; d_mod * n];
    let mut mod_im = vec![0.0_f64; d_mod * n];
    let mut mod_re_t = vec![0.0_f64; n * d_mod];
    let mut mod_im_t = vec![0.0_f64; n * d_mod];
    let mut sw_vec = vec![0.0_f64; n];
    for i in 0..n {
        sw_vec[i] = weights[i].max(1.0e-12).sqrt();
    }
    for j in 0..m {
        let lp_off = (2 * j) * n;
        let bp_off = (2 * j + 1) * n;
        for i in 0..n {
            let sw = sw_vec[i];
            let lpr = basis.lp[j][i][0] * sw;
            let lpi = basis.lp[j][i][1] * sw;
            let bpr = basis.bp[j][i][0] * sw;
            let bpi = basis.bp[j][i][1] * sw;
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

    // 1. Top-left modal Gram block (d_mod x d_mod) and modal RHS.
    for c in 0..d_mod {
        let cr = &mod_re[c * n..(c + 1) * n];
        let ci = &mod_im[c * n..(c + 1) * n];
        let mut rl = 0.0_f64;
        let mut rr = 0.0_f64;
        for i in 0..n {
            let sw = sw_vec[i];
            rl += (cr[i] * target_l[i][0] + ci[i] * target_l[i][1]) * sw;
            rr += (cr[i] * target_r[i][0] + ci[i] * target_r[i][1]) * sw;
        }
        rhs_lr[c] = [rl, rr];
        let col_off = uplo_u_index(0, c);
        let gram_col = &mut gram[col_off..col_off + c + 1];
        for (r, dst) in gram_col.iter_mut().enumerate() {
            let rr_s = &mod_re[r * n..(r + 1) * n];
            let ri_s = &mod_im[r * n..(r + 1) * n];
            let mut acc0 = 0.0_f64;
            let mut acc1 = 0.0_f64;
            let mut k = 0_usize;
            while k + 2 <= n {
                acc0 += rr_s[k] * cr[k] + ri_s[k] * ci[k];
                acc1 += rr_s[k + 1] * cr[k + 1] + ri_s[k + 1] * ci[k + 1];
                k += 2;
            }
            if k < n {
                acc0 += rr_s[k] * cr[k] + ri_s[k] * ci[k];
            }
            *dst = acc0 + acc1;
        }
    }

    // 2. Toeplitz FIR Gram lags + FIR RHS + cross-block (modal x FIR) in one frequency pass.
    let mut r_lag = vec![0.0_f64; num_taps];
    // cross[d * d_mod + r] = Re(sum_i w_i * conj(psi_r[i]) * z^{-(d+1)})
    let mut cross = vec![0.0_f64; num_taps * d_mod];
    // 4-bin register-blocked outer loop cuts `cross` L1D load/store traffic by 4x.
    let mut i = 0_usize;
    while i + 4 <= n {
        let mut sw_a = [0.0_f64; 4];
        let mut cw_a = [0.0_f64; 4];
        let mut wi = [0.0_f64; 4];
        let mut sw = [0.0_f64; 4];
        for lane in 0..4 {
            let idx = i + lane;
            let (s, c) = (TAU * freqs_hz[idx] / sample_rate_hz).sin_cos();
            sw_a[lane] = s;
            cw_a[lane] = c;
            wi[lane] = weights[idx].max(1.0e-12);
            sw[lane] = sw_vec[idx];
        }
        let mr0 = &mod_re_t[i * d_mod..(i + 1) * d_mod];
        let mi0 = &mod_im_t[i * d_mod..(i + 1) * d_mod];
        let mr1 = &mod_re_t[(i + 1) * d_mod..(i + 2) * d_mod];
        let mi1 = &mod_im_t[(i + 1) * d_mod..(i + 2) * d_mod];
        let mr2 = &mod_re_t[(i + 2) * d_mod..(i + 3) * d_mod];
        let mi2 = &mod_im_t[(i + 2) * d_mod..(i + 3) * d_mod];
        let mr3 = &mod_re_t[(i + 3) * d_mod..(i + 4) * d_mod];
        let mi3 = &mod_im_t[(i + 3) * d_mod..(i + 4) * d_mod];

        let mut c_d = [1.0_f64; 4];
        let mut s_d = [0.0_f64; 4];
        for d in 0..num_taps {
            let mut zr = [0.0_f64; 4];
            let mut zi = [0.0_f64; 4];
            for lane in 0..4 {
                let idx = i + lane;
                r_lag[d] += wi[lane] * c_d[lane];
                let nc = c_d[lane] * cw_a[lane] - s_d[lane] * sw_a[lane];
                let ns = s_d[lane] * cw_a[lane] + c_d[lane] * sw_a[lane];
                let [rl, il] = target_l[idx];
                let [rr, ir] = target_r[idx];
                rhs_lr[d_mod + d][0] += wi[lane] * (nc * rl - ns * il);
                rhs_lr[d_mod + d][1] += wi[lane] * (nc * rr - ns * ir);
                zr[lane] = nc * sw[lane];
                zi[lane] = -ns * sw[lane];
                c_d[lane] = nc;
                s_d[lane] = ns;
            }
            let c_row = &mut cross[d * d_mod..(d + 1) * d_mod];
            let (zr0, zi0, zr1, zi1) = (zr[0], zi[0], zr[1], zi[1]);
            let (zr2, zi2, zr3, zi3) = (zr[2], zi[2], zr[3], zi[3]);
            for ((((((((dst, &a0), &b0), &a1), &b1), &a2), &b2), &a3), &b3) in c_row
                .iter_mut()
                .zip(mr0)
                .zip(mi0)
                .zip(mr1)
                .zip(mi1)
                .zip(mr2)
                .zip(mi2)
                .zip(mr3)
                .zip(mi3)
            {
                *dst += (a0 * zr0 + b0 * zi0)
                    + (a1 * zr1 + b1 * zi1)
                    + (a2 * zr2 + b2 * zi2)
                    + (a3 * zr3 + b3 * zi3);
            }
        }
        i += 4;
    }
    while i < n {
        let w = TAU * freqs_hz[i] / sample_rate_hz;
        let (sw_a, cw_a) = w.sin_cos();
        let wi = weights[i].max(1.0e-12);
        let sw = sw_vec[i];
        let [rl_i, il_i] = target_l[i];
        let [rr_i, ir_i] = target_r[i];

        let m_re_i = &mod_re_t[i * d_mod..(i + 1) * d_mod];
        let m_im_i = &mod_im_t[i * d_mod..(i + 1) * d_mod];
        let mut c_d = 1.0_f64;
        let mut s_d = 0.0_f64;
        for d in 0..num_taps {
            r_lag[d] += wi * c_d;
            let next_c = c_d * cw_a - s_d * sw_a;
            let next_s = s_d * cw_a + c_d * sw_a;
            rhs_lr[d_mod + d][0] += wi * (next_c * rl_i - next_s * il_i);
            rhs_lr[d_mod + d][1] += wi * (next_c * rr_i - next_s * ir_i);
            let zr_w = next_c * sw;
            let zi_w = -next_s * sw;
            let c_row = &mut cross[d * d_mod..(d + 1) * d_mod];
            for r in 0..d_mod {
                c_row[r] += m_re_i[r] * zr_w + m_im_i[r] * zi_w;
            }
            c_d = next_c;
            s_d = next_s;
        }
        i += 1;
    }
    for d in 0..num_taps {
        let col = d_mod + d;
        let col_off = uplo_u_index(0, col);
        let c_row = &cross[d * d_mod..(d + 1) * d_mod];
        gram[col_off..col_off + d_mod].copy_from_slice(c_row);
        for row_d in 0..=d {
            gram[col_off + d_mod + row_d] = r_lag[d - row_d];
        }
    }

    let mut diag_max = 0.0_f64;
    for c in 0..dim {
        diag_max = diag_max.max(gram[uplo_u_index(c, c)]);
    }
    let ridge = (diag_max * ridge_rel).max(1.0e-12);
    let sol = solve_uplo_u_cholesky_2ch(&gram, &rhs_lr, ridge)?;
    let l_modal = poles
        .iter()
        .enumerate()
        .map(|(j, pole)| LModalBiquadF64 {
            log2_fc_hz: pole.log2_fc_hz,
            k: pole.k,
            b_gamma: 1.0,
            w_lp_l: sol[2 * j][0].clamp(-64.0, 64.0),
            w_lp_r: sol[2 * j][1].clamp(-64.0, 64.0),
            w_bp_l: sol[2 * j + 1][0].clamp(-64.0, 64.0),
            w_bp_r: sol[2 * j + 1][1].clamp(-64.0, 64.0),
            ..LModalBiquadF64::default()
        })
        .collect();
    let t_dense_l = sol[d_mod..].iter().map(|s| s[0]).collect();
    let t_dense_r = sol[d_mod..].iter().map(|s| s[1]).collect();
    Ok(JointCabSolution {
        l_modal,
        t_dense_l,
        t_dense_r,
    })
}

/// Solves monic `T_dense` causal FIR taps `k = 1..=num_taps` on `2,048` ERB bins in `O(K * N_bins)`
/// time by exploiting the exact symmetric-Toeplitz Gram identity
/// `G[a, b] = sum_i w_i * cos((b - a) * omega_i)`.
pub(super) fn solve_t_dense_toeplitz_erb(
    freqs_hz: &[f64],
    res_l: &[[f64; 2]],
    res_r: &[[f64; 2]],
    weights: &[f64],
    sample_rate_hz: f64,
    num_taps: usize,
    ridge_rel: f64,
) -> Result<(Vec<f64>, Vec<f64>), TrainError> {
    if num_taps == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    let n = freqs_hz
        .len()
        .min(res_l.len())
        .min(res_r.len())
        .min(weights.len());
    let mut r_lag = vec![0.0_f64; num_taps];
    let mut rhs_lr = vec![[0.0_f64; 2]; num_taps];

    for i in 0..n {
        let w = TAU * freqs_hz[i] / sample_rate_hz;
        let (sw, cw) = w.sin_cos();
        let wi = weights[i].max(1.0e-12);
        let [rl_i, il_i] = res_l[i];
        let [rr_i, ir_i] = res_r[i];

        // Recurrence for lag d = 0..num_taps (cos(d*w), sin(d*w)) and basis z^{-(d+1)} = (c_{d+1}, -s_{d+1}).
        let mut c_d = 1.0_f64;
        let mut s_d = 0.0_f64;
        for d in 0..num_taps {
            r_lag[d] += wi * c_d;
            let next_c = c_d * cw - s_d * sw;
            let next_s = s_d * cw + c_d * sw;
            // Basis at tap d is z^{-(d+1)} = next_c - j*next_s.
            // Re(conj(z^{-(d+1)}) * res) = next_c * re - next_s * im.
            rhs_lr[d][0] += wi * (next_c * rl_i - next_s * il_i);
            rhs_lr[d][1] += wi * (next_c * rr_i - next_s * ir_i);
            c_d = next_c;
            s_d = next_s;
        }
    }

    let mut gram = vec![0.0_f64; uplo_u_packed_len(num_taps)];
    for col in 0..num_taps {
        let col_off = uplo_u_index(0, col);
        for row in 0..=col {
            gram[col_off + row] = r_lag[col - row];
        }
    }
    let ridge = (r_lag[0] * ridge_rel).max(1.0e-10);
    let sol = solve_uplo_u_cholesky_2ch(&gram, &rhs_lr, ridge)?;
    let hl: Vec<f64> = sol.iter().map(|s| s[0]).collect();
    let hr: Vec<f64> = sol.iter().map(|s| s[1]).collect();
    Ok((hl, hr))
}

/// Input slices for linear ERB `T_sparse_ER` gain solving against `H_BLA - H_cab`.
pub(super) struct SparseErErbCtx<'a> {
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
pub(super) fn solve_sparse_er_gains_erb(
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
        let sol = crate::linalg::cholesky::solve_uplo_u_cholesky(&gram, &rhs, ridge)?;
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
