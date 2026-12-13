//! Exact AP-chained `L_modal` frequency-domain Kautz basis evaluation, energy-ranked Matryoshka
//! pole ordering (`[8, 16, 24, 32]`), `O(K * N_bins)` symmetric-Toeplitz monic `T_dense` FIR
//! solver, and linear `T_sparse_ER` gain solver (`ADR-0030`, `ref[dsp.op-m.kautz.pole-extraction]`).

use core::f64::consts::{PI, TAU};

use dnam_kernels::{L_MODAL_MAX_K, L_MODAL_MIN_K, MIN_TPT_G};

use crate::error::TrainError;
use crate::linalg::cholesky::solve_uplo_u_cholesky_2ch;
use crate::solver::model::LModalBiquadF64;
use crate::wide_gram::{uplo_u_index, uplo_u_packed_len};

use super::sk_solver::RelocatedModalPole;

mod joint_er;
mod pole_gn;
mod sparse_er;
pub(super) use joint_er::solve_joint_cab_and_er_gains_erb;
pub(crate) use pole_gn::{ModalPoleGnCtx, refine_l_modal_poles_gn};
pub(crate) use sparse_er::SparseErErbCtx;
pub(super) use sparse_er::solve_sparse_er_gains_erb;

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

/// Relative weight for the Sobolev `H^1` ultrasonic-band (`[ERB_VF_MAX_HZ, fs/2]`) smoothness
/// penalty on causal `T_dense[k >= 1]` taps (`P_{km} = k * m * R_oob[|k - m|]`, equal to
/// `(1/pi) int_{w_c}^{pi} |d/dw (g_0 + T(e^{jw}))|^2 dw`), suppressing unexcited high-lag Nyquist
/// Slepian ringing while leaving constant lag-0 `g_0` (`d/dw g_0 == 0`) and passband taps unbiased.
pub(crate) const T_DENSE_OOB_H1_WEIGHT_REL: f64 = 2.0e-7;

/// Evaluates the exact symmetric-Toeplitz lag-`d` entry of the ultrasonic-band energy operator
/// $R_{\mathrm{oob}}[d] = \frac{1}{\pi}\int_{\omega_c}^{\pi} \cos(\omega d)\,d\omega$
/// for $\omega_c = 2\pi \min(f_{\max}, 0.48 f_s) / f_s$ (`ERB_VF_MAX_HZ = 20 kHz`).
#[inline]
#[must_use]
pub(crate) fn oob_ultrasonic_toeplitz_lag(d: usize, sample_rate_hz: f64) -> f64 {
    let sr = sample_rate_hz.max(8_000.0);
    let f_c = super::ERB_VF_MAX_HZ.min(0.48 * sr);
    let frac = (2.0 * f_c / sr).clamp(0.0, 0.99);
    if d == 0 {
        1.0 - frac
    } else {
        let df = d as f64;
        -(PI * frac * df).sin() / (PI * df)
    }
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

/// Jointly solved `[g_0, L_modal, T_dense]` cabinet parameters on `2,048` ERB bins.
pub(super) struct JointCabSolution {
    pub g0_lr: [f64; 2],
    pub l_modal: Vec<LModalBiquadF64>,
    pub t_dense_l: Vec<f64>,
    pub t_dense_r: Vec<f64>,
}

/// Solves AP-chained `L_modal` readout weights (`2*M` columns), optional scalar lag-0 gain `g_0`
/// (`include_lag0`), and causal `T_dense` FIR taps (`K` columns) **simultaneously** in one
/// `uplo='U'` Cholesky system across `2,048` ERB bins, using the exact `O(K * N)` Toeplitz lag
/// recurrence for the FIR Gram block.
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
    include_lag0: bool,
) -> Result<JointCabSolution, TrainError> {
    let m = poles.len();
    if m == 0 {
        let fir = solve_t_dense_toeplitz_erb_impl(
            freqs_hz,
            target_l,
            target_r,
            weights,
            sample_rate_hz,
            num_taps,
            ridge_rel,
            include_lag0,
        )?;
        return Ok(JointCabSolution {
            g0_lr: fir.g0_lr,
            l_modal: Vec::new(),
            t_dense_l: fir.hl,
            t_dense_r: fir.hr,
        });
    }
    if num_taps == 0 && !include_lag0 {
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
            g0_lr: [1.0, 1.0],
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
            include_lag0,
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
        include_lag0,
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
    include_lag0: bool,
) -> Result<JointCabSolution, TrainError> {
    let m = poles.len();
    let d_mod = 2 * m;
    let n_fir = num_taps + usize::from(include_lag0);
    let dim = d_mod + n_fir;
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
    let mut r_lag = vec![0.0_f64; n_fir];
    // cross[d * d_mod + r] = Re(sum_i w_i * conj(psi_r[i]) * z^{-lag(d)})
    let mut cross = vec![0.0_f64; n_fir * d_mod];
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
        for d in 0..n_fir {
            let mut zr = [0.0_f64; 4];
            let mut zi = [0.0_f64; 4];
            for lane in 0..4 {
                let idx = i + lane;
                r_lag[d] += wi[lane] * c_d[lane];
                let nc = c_d[lane] * cw_a[lane] - s_d[lane] * sw_a[lane];
                let ns = s_d[lane] * cw_a[lane] + c_d[lane] * sw_a[lane];
                let (bc, bs) = if include_lag0 {
                    (c_d[lane], s_d[lane])
                } else {
                    (nc, ns)
                };
                let [rl, il] = target_l[idx];
                let [rr, ir] = target_r[idx];
                rhs_lr[d_mod + d][0] += wi[lane] * (bc * rl - bs * il);
                rhs_lr[d_mod + d][1] += wi[lane] * (bc * rr - bs * ir);
                zr[lane] = bc * sw[lane];
                zi[lane] = -bs * sw[lane];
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
        for d in 0..n_fir {
            r_lag[d] += wi * c_d;
            let next_c = c_d * cw_a - s_d * sw_a;
            let next_s = s_d * cw_a + c_d * sw_a;
            let (bc, bs) = if include_lag0 {
                (c_d, s_d)
            } else {
                (next_c, next_s)
            };
            rhs_lr[d_mod + d][0] += wi * (bc * rl_i - bs * il_i);
            rhs_lr[d_mod + d][1] += wi * (bc * rr_i - bs * ir_i);
            let zr_w = bc * sw;
            let zi_w = -bs * sw;
            let c_row = &mut cross[d * d_mod..(d + 1) * d_mod];
            for r in 0..d_mod {
                c_row[r] += m_re_i[r] * zr_w + m_im_i[r] * zi_w;
            }
            c_d = next_c;
            s_d = next_s;
        }
        i += 1;
    }
    for d in 0..n_fir {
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
    let oob_scale = r_lag[0] * T_DENSE_OOB_H1_WEIGHT_REL;
    let td_start = usize::from(include_lag0);
    for d in td_start..n_fir {
        let lag_c = (d + 1 - td_start) as f64;
        let col = d_mod + d;
        let col_off = uplo_u_index(0, col);
        for row_d in td_start..=d {
            let lag_r = (row_d + 1 - td_start) as f64;
            gram[col_off + d_mod + row_d] +=
                oob_scale * lag_c * lag_r * oob_ultrasonic_toeplitz_lag(d - row_d, sample_rate_hz);
        }
    }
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
    let (g0_lr, fir_off) = if include_lag0 {
        (sol[d_mod], d_mod + 1)
    } else {
        ([1.0, 1.0], d_mod)
    };
    let t_dense_l = sol[fir_off..].iter().map(|s| s[0]).collect();
    let t_dense_r = sol[fir_off..].iter().map(|s| s[1]).collect();
    Ok(JointCabSolution {
        g0_lr,
        l_modal,
        t_dense_l,
        t_dense_r,
    })
}

struct ToeplitzFirSolution {
    g0_lr: [f64; 2],
    hl: Vec<f64>,
    hr: Vec<f64>,
}

/// Solves causal `T_dense` FIR taps (`k = 1..=num_taps`, plus optional lag-0 `g_0`) on `2,048` ERB
/// bins in `O(K * N_bins)` time via the exact symmetric-Toeplitz Gram identity.
#[allow(clippy::too_many_arguments)]
fn solve_t_dense_toeplitz_erb_impl(
    freqs_hz: &[f64],
    res_l: &[[f64; 2]],
    res_r: &[[f64; 2]],
    weights: &[f64],
    sample_rate_hz: f64,
    num_taps: usize,
    ridge_rel: f64,
    include_lag0: bool,
) -> Result<ToeplitzFirSolution, TrainError> {
    let n_fir = num_taps + usize::from(include_lag0);
    if n_fir == 0 {
        return Ok(ToeplitzFirSolution {
            g0_lr: [1.0, 1.0],
            hl: Vec::new(),
            hr: Vec::new(),
        });
    }
    let n = freqs_hz
        .len()
        .min(res_l.len())
        .min(res_r.len())
        .min(weights.len());
    let mut r_lag = vec![0.0_f64; n_fir];
    let mut rhs_lr = vec![[0.0_f64; 2]; n_fir];

    for i in 0..n {
        let w = TAU * freqs_hz[i] / sample_rate_hz;
        let (sw, cw) = w.sin_cos();
        let wi = weights[i].max(1.0e-12);
        let [rl_i, il_i] = res_l[i];
        let [rr_i, ir_i] = res_r[i];

        let mut c_d = 1.0_f64;
        let mut s_d = 0.0_f64;
        for d in 0..n_fir {
            r_lag[d] += wi * c_d;
            let next_c = c_d * cw - s_d * sw;
            let next_s = s_d * cw + c_d * sw;
            let (bc, bs) = if include_lag0 {
                (c_d, s_d)
            } else {
                (next_c, next_s)
            };
            rhs_lr[d][0] += wi * (bc * rl_i - bs * il_i);
            rhs_lr[d][1] += wi * (bc * rr_i - bs * ir_i);
            c_d = next_c;
            s_d = next_s;
        }
    }

    let mut gram = vec![0.0_f64; uplo_u_packed_len(n_fir)];
    for col in 0..n_fir {
        let col_off = uplo_u_index(0, col);
        for row in 0..=col {
            gram[col_off + row] = r_lag[col - row];
        }
    }
    let ridge = (r_lag[0] * ridge_rel).max(1.0e-10);
    let oob_scale = r_lag[0] * T_DENSE_OOB_H1_WEIGHT_REL;
    let td_start = usize::from(include_lag0);
    for col in td_start..n_fir {
        let lag_c = (col + 1 - td_start) as f64;
        let col_off = uplo_u_index(0, col);
        for row in td_start..=col {
            let lag_r = (row + 1 - td_start) as f64;
            gram[col_off + row] +=
                oob_scale * lag_c * lag_r * oob_ultrasonic_toeplitz_lag(col - row, sample_rate_hz);
        }
    }
    let sol = solve_uplo_u_cholesky_2ch(&gram, &rhs_lr, ridge)?;
    if include_lag0 {
        let g0_lr = sol[0];
        let hl: Vec<f64> = sol[1..].iter().map(|s| s[0]).collect();
        let hr: Vec<f64> = sol[1..].iter().map(|s| s[1]).collect();
        Ok(ToeplitzFirSolution { g0_lr, hl, hr })
    } else {
        let hl: Vec<f64> = sol.iter().map(|s| s[0]).collect();
        let hr: Vec<f64> = sol.iter().map(|s| s[1]).collect();
        Ok(ToeplitzFirSolution {
            g0_lr: [1.0, 1.0],
            hl,
            hr,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::solver::vector_fit::build_erb_frequency_grid;

    #[test]
    fn test_kautz_map_modal_only_fir_only_and_odd_bin_remainder() {
        let sr = 48_000.0;
        let freqs = build_erb_frequency_grid(sr, 67);
        let weights = vec![1.0_f64; freqs.len()];
        let poles = vec![
            RelocatedModalPole {
                g: 0.04,
                log2_fc_hz: 600.0_f64.log2(),
                k: 0.4,
            },
            RelocatedModalPole {
                g: 0.12,
                log2_fc_hz: 1_800.0_f64.log2(),
                k: 0.5,
            },
        ];
        let (tl, tr) = eval_t_dense_at_freqs(&[0.2, -0.1, 0.05], &[0.15, -0.08, 0.04], &freqs, sr);
        assert_eq!(eval_l_modal_at_freqs(&[], &freqs, sr).0.len(), freqs.len());
        assert_eq!(
            eval_t_dense_at_freqs(&[], &[], &freqs, sr).0.len(),
            freqs.len()
        );

        let mod_only = solve_joint_l_modal_and_t_dense_erb(
            &poles, &freqs, &tl, &tr, &weights, sr, 0, 1e-6, false,
        )
        .unwrap();
        assert_eq!(mod_only.l_modal.len(), 2);
        assert!(
            solve_ap_l_modal_weights(&[], &freqs, &tl, &tr, &weights, sr, 1e-6)
                .unwrap()
                .is_empty()
        );

        let fir_only = solve_joint_l_modal_and_t_dense_erb(
            &[],
            &freqs,
            &tl,
            &tr,
            &weights,
            sr,
            4,
            1e-6,
            false,
        )
        .unwrap();
        assert!((fir_only.t_dense_l[0] - 0.2).abs() < 1e-2);
        let empty_fir =
            solve_t_dense_toeplitz_erb_impl(&freqs, &tl, &tr, &weights, sr, 0, 1e-6, false)
                .unwrap();
        assert!(empty_fir.hl.is_empty());

        let joint = solve_joint_l_modal_and_t_dense_erb(
            &poles, &freqs, &tl, &tr, &weights, sr, 3, 1e-6, false,
        )
        .unwrap();
        assert_eq!(joint.t_dense_l.len(), 3);

        // Verify algebraic lag-0 g_0 recovery with include_lag0 = true.
        let tl_g0: Vec<[f64; 2]> = tl.iter().map(|&[r, i]| [0.20 + r, i]).collect();
        let tr_g0: Vec<[f64; 2]> = tr.iter().map(|&[r, i]| [-0.35 + r, i]).collect();
        let joint_g0 = solve_joint_l_modal_and_t_dense_erb(
            &poles, &freqs, &tl_g0, &tr_g0, &weights, sr, 3, 1e-8, true,
        )
        .unwrap();
        assert!((joint_g0.g0_lr[0] - 0.20).abs() < 1e-3);
        assert!((joint_g0.g0_lr[1] + 0.35).abs() < 1e-3);
    }
}
