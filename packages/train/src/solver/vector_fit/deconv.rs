//! Cabinet-to-ER frequency-domain deconvolution and analytic Gauss–Newton refinement for
//! `T_sparse_ER` reflection delays and 1-pole HF damping (`ADR-0030`,
//! `ref[dsp.op-m.kautz.pole-extraction]`).

use core::f64::consts::TAU;

use dnam_kernels::{ER_SPARSE_MAX_DELAY_INT, MAX_PARALRU_R_F32};

use crate::error::TrainError;
use crate::linalg::cholesky::solve_uplo_u_cholesky;
use crate::losses::fft::Radix2FftPlan;
use crate::solver::model::{LModalBiquadF64, SparseErTapF64};
use crate::wide_gram::{uplo_u_index, uplo_u_packed_len};

use super::erb_grid::{eval_sparse_er_at_freqs, extract_sparse_er_candidates};
use super::kautz_map::{
    ModalPoleGnCtx, SparseErErbCtx, eval_l_modal_at_freqs, eval_t_dense_at_freqs,
    refine_l_modal_poles_gn, solve_joint_l_modal_and_t_dense_erb, solve_sparse_er_gains_erb,
};
use super::sk_solver::{
    RelocatedModalPole, relocate_poles_vector_fitting, relocate_poles_vector_fitting_warm,
};

/// Intermediate fitted cabinet parameters `[g_0, L_modal, T_dense]`.
#[derive(Clone)]
pub(super) struct CabModalDenseFit {
    pub g0_lr: [f64; 2],
    pub l_modal: Vec<LModalBiquadF64>,
    pub t_dense_l: Vec<f64>,
    pub t_dense_r: Vec<f64>,
}

pub(super) fn eval_cab_only(
    g0_lr: [f64; 2],
    td_l: &[f64],
    td_r: &[f64],
    l_modal: &[LModalBiquadF64],
    freqs_hz: &[f64],
    sr: f64,
) -> (Vec<[f64; 2]>, Vec<[f64; 2]>) {
    let n = freqs_hz.len();
    let (t_l, t_r) = eval_t_dense_at_freqs(td_l, td_r, freqs_hz, sr);
    let (m_l, m_r) = eval_l_modal_at_freqs(l_modal, freqs_hz, sr);
    let mut out_l = vec![[0.0_f64; 2]; n];
    let mut out_r = vec![[0.0_f64; 2]; n];
    for i in 0..n {
        out_l[i] = [g0_lr[0] + t_l[i][0] + m_l[i][0], t_l[i][1] + m_l[i][1]];
        out_r[i] = [g0_lr[1] + t_r[i][0] + m_r[i][0], t_r[i][1] + m_r[i][1]];
    }
    (out_l, out_r)
}

/// Independent per-channel ER-deconvolved spectra and exact cascade weights `w_c = w * |1 + T_er,c|^2`.
pub(super) struct StereoDeconvSpectrum {
    pub h_l: Vec<[f64; 2]>,
    pub w_l: Vec<f64>,
    pub h_r: Vec<[f64; 2]>,
    pub w_r: Vec<f64>,
}

/// Deconvolves `(1 + T_sparse_ER)` independently per stereo channel, preserving the exact
/// cascade objective without mixing `H_cab_L != H_cab_R` across stereo comb notches.
pub(super) fn deconvolve_er_per_channel(
    h_l: &[[f64; 2]],
    h_r: &[[f64; 2]],
    er_taps: &[SparseErTapF64],
    freqs_hz: &[f64],
    weights: &[f64],
    sr: f64,
) -> StereoDeconvSpectrum {
    let n = freqs_hz
        .len()
        .min(h_l.len())
        .min(h_r.len())
        .min(weights.len());
    if er_taps.is_empty() {
        return StereoDeconvSpectrum {
            h_l: h_l[..n].to_vec(),
            w_l: weights[..n].to_vec(),
            h_r: h_r[..n].to_vec(),
            w_r: weights[..n].to_vec(),
        };
    }
    let (er_l, er_r) = eval_sparse_er_at_freqs(er_taps, &freqs_hz[..n], sr);
    let mut out_l = vec![[0.0_f64; 2]; n];
    let mut out_r = vec![[0.0_f64; 2]; n];
    let mut w_l = vec![0.0_f64; n];
    let mut w_r = vec![0.0_f64; n];
    for i in 0..n {
        let el_r = 1.0 + er_l[i][0];
        let el_i = er_l[i][1];
        let nl = el_r * el_r + el_i * el_i;
        let dl = nl.max(1.0e-3);
        out_l[i] = [
            (h_l[i][0] * el_r + h_l[i][1] * el_i) / dl,
            (h_l[i][1] * el_r - h_l[i][0] * el_i) / dl,
        ];
        w_l[i] = weights[i].max(1.0e-12) * nl;

        let er_re = 1.0 + er_r[i][0];
        let er_im = er_r[i][1];
        let nr = er_re * er_re + er_im * er_im;
        let dr = nr.max(1.0e-3);
        out_r[i] = [
            (h_r[i][0] * er_re + h_r[i][1] * er_im) / dr,
            (h_r[i][1] * er_re - h_r[i][0] * er_im) / dr,
        ];
        w_r[i] = weights[i].max(1.0e-12) * nr;
    }
    StereoDeconvSpectrum {
        h_l: out_l,
        w_l,
        h_r: out_r,
        w_r,
    }
}

pub(crate) fn prune_and_sort_er_taps(er_taps: &mut Vec<SparseErTapF64>) {
    let max_g2 = er_taps
        .iter()
        .map(|t| t.gain_l * t.gain_l + t.gain_r * t.gain_r)
        .fold(0.0_f64, f64::max);
    if max_g2 > 1.0e-10 {
        er_taps.retain(|t| t.gain_l * t.gain_l + t.gain_r * t.gain_r >= max_g2 * 1.0e-3);
    }
    er_taps.sort_by(|a, b| {
        let ea = a.gain_l * a.gain_l + a.gain_r * a.gain_r;
        let eb = b.gain_l * b.gain_l + b.gain_r * b.gain_r;
        eb.total_cmp(&ea)
    });
}

#[allow(clippy::too_many_arguments)]
pub(super) fn fit_cab_modal_and_dense(
    poles: &[RelocatedModalPole],
    freqs_hz: &[f64],
    h_cab_l: &[[f64; 2]],
    h_cab_r: &[[f64; 2]],
    weights: &[f64],
    sr: f64,
    n_dense: usize,
    ridge_rel: f64,
) -> Result<CabModalDenseFit, TrainError> {
    let sol = solve_joint_l_modal_and_t_dense_erb(
        poles, freqs_hz, h_cab_l, h_cab_r, weights, sr, n_dense, ridge_rel, true,
    )?;
    Ok(CabModalDenseFit {
        g0_lr: sol.g0_lr,
        l_modal: sol.l_modal,
        t_dense_l: sol.t_dense_l,
        t_dense_r: sol.t_dense_r,
    })
}

#[allow(clippy::too_many_arguments)]
pub(super) fn fit_refined_cabinet(
    freqs_hz: &[f64],
    h_cab_l: &[[f64; 2]],
    h_cab_r: &[[f64; 2]],
    weights: &[f64],
    sr: f64,
    n_modal: usize,
    n_dense: usize,
    vf_iters: usize,
    ridge_rel: f64,
) -> Result<CabModalDenseFit, TrainError> {
    let n = freqs_hz.len();
    let h_mono: Vec<[f64; 2]> = (0..n)
        .map(|i| {
            [
                0.5 * (h_cab_l[i][0] + h_cab_r[i][0]),
                0.5 * (h_cab_l[i][1] + h_cab_r[i][1]),
            ]
        })
        .collect();
    let poles1 = if n_modal > 0 {
        relocate_poles_vector_fitting(freqs_hz, &h_mono, weights, sr, n_modal, vf_iters)
    } else {
        Vec::new()
    };
    if n_modal == 0 || n_dense == 0 {
        return fit_cab_modal_and_dense(
            &poles1, freqs_hz, h_cab_l, h_cab_r, weights, sr, n_dense, ridge_rel,
        );
    }

    // Pass 1: estimate early (g_0, T_dense) on a fast <= 256-bin subgrid (< 0.25 ms) solely to
    // strip short FIR structure before relocating Pass 2 modal poles cleanly.
    let stride = (n / 256).max(1);
    let sub_f: Vec<f64> = (0..n).step_by(stride).map(|i| freqs_hz[i]).collect();
    let sub_l: Vec<[f64; 2]> = (0..n).step_by(stride).map(|i| h_cab_l[i]).collect();
    let sub_r: Vec<[f64; 2]> = (0..n).step_by(stride).map(|i| h_cab_r[i]).collect();
    let sub_w: Vec<f64> = (0..n).step_by(stride).map(|i| weights[i]).collect();
    let fit1_sub = fit_cab_modal_and_dense(
        &poles1, &sub_f, &sub_l, &sub_r, &sub_w, sr, n_dense, ridge_rel,
    )?;
    let (td_l, td_r) = eval_t_dense_at_freqs(&fit1_sub.t_dense_l, &fit1_sub.t_dense_r, &sub_f, sr);
    let g0_m = 0.5 * (fit1_sub.g0_lr[0] + fit1_sub.g0_lr[1]);
    let modal_only_sub: Vec<[f64; 2]> = (0..sub_f.len())
        .map(|i| {
            [
                0.5 * ((sub_l[i][0] - td_l[i][0]) + (sub_r[i][0] - td_r[i][0])) - g0_m,
                0.5 * ((sub_l[i][1] - td_l[i][1]) + (sub_r[i][1] - td_r[i][1])),
            ]
        })
        .collect();
    let poles2 = relocate_poles_vector_fitting_warm(
        &sub_f,
        &modal_only_sub,
        &sub_w,
        sr,
        n_modal,
        vf_iters.min(2),
        Some(&poles1),
    );
    // Single full-resolution 2,048-bin joint solve in Matryoshka energy-ranked pole order,
    // followed by 4 analytic LM-GN pole refinement steps and one linear re-lock.
    let mut fit = fit_cab_modal_and_dense(
        &poles2, freqs_hz, h_cab_l, h_cab_r, weights, sr, n_dense, ridge_rel,
    )?;
    if !fit.l_modal.is_empty() {
        let (mut td_l, mut td_r) =
            eval_t_dense_at_freqs(&fit.t_dense_l, &fit.t_dense_r, freqs_hz, sr);
        let g0_off_l = fit.g0_lr[0] - 1.0;
        let g0_off_r = fit.g0_lr[1] - 1.0;
        for i in 0..n {
            td_l[i][0] += g0_off_l;
            td_r[i][0] += g0_off_r;
        }
        let zero_er = vec![[0.0_f64; 2]; n];
        refine_l_modal_poles_gn(
            &mut fit.l_modal,
            &ModalPoleGnCtx {
                freqs_hz,
                t_dense_l: &td_l,
                t_dense_r: &td_r,
                er_l: &zero_er,
                er_r: &zero_er,
                h_bla_l: h_cab_l,
                h_bla_r: h_cab_r,
                weights,
                sample_rate_hz: sr,
                num_iters: 4,
            },
        )?;
        let refined_poles: Vec<RelocatedModalPole> = fit
            .l_modal
            .iter()
            .map(|b| {
                let fc = 2.0_f64.powf(b.log2_fc_hz).clamp(15.0, 0.47 * sr);
                RelocatedModalPole {
                    g: (core::f64::consts::PI * fc / sr).tan(),
                    log2_fc_hz: b.log2_fc_hz,
                    k: b.k,
                }
            })
            .collect();
        fit = fit_cab_modal_and_dense(
            &refined_poles,
            freqs_hz,
            h_cab_l,
            h_cab_r,
            weights,
            sr,
            n_dense,
            ridge_rel,
        )?;
    }
    Ok(fit)
}

/// Isolates cascaded `T_sparse_ER` room reflections using Oppenheim–Schafer homomorphic causal
/// cepstral liftering:
/// 1. Compute real cepstrum `c[n] = IFFT(0.5 * ln(|H_BLA|^2))` (suppressing cabinet poles by `1/n`).
/// 2. Lifter the causal ER quefrency band `n >= min_lag` (`c_er[n] = 2 * c[n]`), reconstruct the
///    exact minimum-phase echo transfer `E(e^{jw}) = exp(FFT(c_er))` (cancelling all nonlinear
///    `-1/2 T_er^2` cepstral harmonics like `2*d_0` and `d_0 + d_1`), and extract the pure linear
///    early-reflection impulse train `IFFT(E - 1)`.
#[allow(clippy::too_many_arguments)]
pub(super) fn extract_er_via_homomorphic_cepstrum(
    ir_l: &[f64],
    ir_r: &[f64],
    dry_l: Option<&[f64]>,
    target_l: Option<&[f64]>,
    sr: f64,
    min_lag: usize,
    max_taps: usize,
) -> Vec<SparseErTapF64> {
    let n = ir_l.len().min(ir_r.len());
    if n <= min_lag + 8 {
        return Vec::new();
    }
    let n_fft = (2 * n).next_power_of_two().clamp(512, 8_192);
    let Ok(plan) = Radix2FftPlan::new(n_fft) else {
        return Vec::new();
    };
    let half = n_fft / 2;

    let lifter_ch = |ir: &[f64]| -> Vec<f64> {
        let mut re = vec![0.0_f64; n_fft];
        let mut im = vec![0.0_f64; n_fft];
        re[..n].copy_from_slice(&ir[..n]);
        plan.fft_in_place(&mut re, &mut im);
        let mut max_p = 0.0_f64;
        for k in 0..=half {
            max_p = max_p.max(re[k] * re[k] + im[k] * im[k]);
        }
        let eps = (max_p * 1.0e-10).max(1.0e-20);
        for k in 0..=half {
            let p = re[k] * re[k] + im[k] * im[k];
            let lp = 0.5 * (p + eps).ln();
            re[k] = lp;
            im[k] = 0.0;
            if k > 0 && k < half {
                re[n_fft - k] = lp;
                im[n_fft - k] = 0.0;
            }
        }
        plan.ifft_in_place(&mut re, &mut im);

        // Lifter causal quefrencies `n >= min_lag` (multiply by 2 for strictly causal analytic log).
        let mut c_re = vec![0.0_f64; n_fft];
        let mut c_im = vec![0.0_f64; n_fft];
        let hi_lag = half.min(n);
        for k in min_lag..hi_lag {
            c_re[k] = 2.0 * re[k];
        }
        plan.fft_in_place(&mut c_re, &mut c_im);

        // Reconstruct E(e^{jw}) - 1 = exp(FFT(c_er)) - 1, cancelling -1/2 T_er^2 cepstral ghosts!
        for k in 0..n_fft {
            let mag = c_re[k].clamp(-12.0, 12.0).exp();
            let (s, c) = c_im[k].sin_cos();
            c_re[k] = mag * c - 1.0;
            c_im[k] = mag * s;
        }
        plan.ifft_in_place(&mut c_re, &mut c_im);
        c_re[..n].to_vec()
    };

    let er_l = lifter_ch(ir_l);
    let er_r = lifter_ch(ir_r);
    extract_sparse_er_candidates(&er_l, &er_r, dry_l, target_l, sr, min_lag, max_taps)
}

/// Refines `T_sparse_ER` 1-pole damping `p_r = exp(-2*pi*fc_r/fs)` and stereo gains
/// `(gain_l, gain_r)` simultaneously via exact analytic coupled Gauss–Newton iterations over all
/// ERB bins (`< 0.4 ms`), eliminating the `(gain, p)` correlation valley.
pub(crate) fn refine_sparse_er_damping_and_gains(
    taps: &mut [SparseErTapF64],
    ctx: &SparseErErbCtx<'_>,
) -> Result<(), TrainError> {
    let m = taps.len();
    if m == 0 {
        return Ok(());
    }
    let sr = ctx.sample_rate_hz;
    let n = ctx
        .freqs_hz
        .len()
        .min(ctx.h_cab_l.len())
        .min(ctx.h_cab_r.len())
        .min(ctx.h_bla_l.len())
        .min(ctx.h_bla_r.len())
        .min(ctx.weights.len());
    let scale_48k = sr / 48_000.0;
    let max_d = (ER_SPARSE_MAX_DELAY_INT - 2) as f64;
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
    for (t, &p) in taps.iter_mut().zip(&p_vec) {
        t.damp_log2_fc_hz = pole_to_log2_fc(p, sr);
    }
    solve_sparse_er_gains_erb(taps, ctx)?;

    // Precompute trig, weights, and fractional-delay phasors z^{-d_r} once across all iterations.
    let mut cos_w = vec![0.0_f64; n];
    let mut sin_w = vec![0.0_f64; n];
    let mut sw_wt = vec![0.0_f64; n];
    for i in 0..n {
        let (sw, cw) = (TAU * ctx.freqs_hz[i] / sr).sin_cos();
        cos_w[i] = cw;
        sin_w[i] = sw;
        sw_wt[i] = ctx.weights[i].max(1.0e-12).sqrt();
    }
    let mut z_re = vec![0.0_f64; m * n];
    let mut z_im = vec![0.0_f64; m * n];
    for (r, tap) in taps.iter().enumerate() {
        let d_host = (tap.delay_samples_48k.clamp(1.0, 2_048.0) * scale_48k).clamp(1.0, max_d);
        let d_int = d_host.floor() as usize;
        let frac = d_host - (d_int as f64);
        let base = r * n;
        let d_f = d_int as f64;
        for i in 0..n {
            let cw = cos_w[i];
            let sw = sin_w[i];
            let (sd, cd) = ((TAU * ctx.freqs_hz[i] / sr) * d_f).sin_cos();
            let ir_re = (1.0 - frac) + frac * cw;
            let ir_im = -frac * sw;
            z_re[base + i] = cd * ir_re + sd * ir_im;
            z_im[base + i] = cd * ir_im - sd * ir_re;
        }
    }

    // Jointly solve [dg_l(0..m), dg_r(0..m), dp(0..m)] (dim = 3 * m) in 4 GN steps.
    let dim = 3 * m;
    let mut gl_re = vec![0.0_f64; m * n];
    let mut gl_im = vec![0.0_f64; m * n];
    let mut gr_re = vec![0.0_f64; m * n];
    let mut gr_im = vec![0.0_f64; m * n];
    let mut pl_re = vec![0.0_f64; m * n];
    let mut pl_im = vec![0.0_f64; m * n];
    let mut pr_re = vec![0.0_f64; m * n];
    let mut pr_im = vec![0.0_f64; m * n];
    let mut err_l = vec![[0.0_f64; 2]; n];
    let mut err_r = vec![[0.0_f64; 2]; n];

    for _iter in 0..4 {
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
        for (r, tap) in taps.iter().enumerate() {
            let p = p_vec[r];
            let one_m_p = 1.0 - p;
            let base = r * n;
            for i in 0..n {
                let cw = cos_w[i];
                let sw = sin_w[i];
                let wt = sw_wt[i];
                let zr = z_re[base + i];
                let zi = z_im[base + i];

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
                gl_re[base + i] = tcl_r;
                gl_im[base + i] = tcl_i;
                gr_re[base + i] = tcr_r;
                gr_im[base + i] = tcr_i;
                err_l[i][0] -= tap.gain_l * tcl_r;
                err_l[i][1] -= tap.gain_l * tcl_i;
                err_r[i][0] -= tap.gain_r * tcr_r;
                err_r[i][1] -= tap.gain_r * tcr_i;

                let id2_r = id_r * id_r - id_i * id_i;
                let id2_i = 2.0 * id_r * id_i;
                let num_r = cw - 1.0;
                let num_i = -sw;
                let dhd_r = num_r * id2_r - num_i * id2_i;
                let dhd_i = num_r * id2_i + num_i * id2_r;
                let dtr = zr * dhd_r - zi * dhd_i;
                let dti = zr * dhd_i + zi * dhd_r;
                pl_re[base + i] = tap.gain_l * (dtr * cl_r - dti * cl_i) * wt;
                pl_im[base + i] = tap.gain_l * (dtr * cl_i + dti * cl_r) * wt;
                pr_re[base + i] = tap.gain_r * (dtr * cr_r - dti * cr_i) * wt;
                pr_im[base + i] = tap.gain_r * (dtr * cr_i + dti * cr_r) * wt;
            }
        }

        let mut gram = vec![0.0_f64; uplo_u_packed_len(dim)];
        let mut rhs = vec![0.0_f64; dim];

        // Block (g_l, g_l) and rhs(g_l)
        for c in 0..m {
            let bc = c * n;
            let mut acc_r = 0.0_f64;
            for i in 0..n {
                acc_r += gl_re[bc + i] * err_l[i][0] + gl_im[bc + i] * err_l[i][1];
            }
            rhs[c] = acc_r;
            let col_off = uplo_u_index(0, c);
            for r in 0..=c {
                let br = r * n;
                let mut acc = 0.0_f64;
                for i in 0..n {
                    acc += gl_re[br + i] * gl_re[bc + i] + gl_im[br + i] * gl_im[bc + i];
                }
                gram[col_off + r] = acc;
            }
        }
        // Block (g_r, g_r) and rhs(g_r) (g_l x g_r is identically zero!)
        for c in 0..m {
            let bc = c * n;
            let col = m + c;
            let mut acc_r = 0.0_f64;
            for i in 0..n {
                acc_r += gr_re[bc + i] * err_r[i][0] + gr_im[bc + i] * err_r[i][1];
            }
            rhs[col] = acc_r;
            let col_off = uplo_u_index(0, col);
            for r in 0..=c {
                let br = r * n;
                let mut acc = 0.0_f64;
                for i in 0..n {
                    acc += gr_re[br + i] * gr_re[bc + i] + gr_im[br + i] * gr_im[bc + i];
                }
                gram[col_off + m + r] = acc;
            }
        }
        // Block (g_l x p), (g_r x p), (p x p) and rhs(p)
        for c in 0..m {
            let bc = c * n;
            let col = 2 * m + c;
            let mut acc_r = 0.0_f64;
            for i in 0..n {
                acc_r += pl_re[bc + i] * err_l[i][0]
                    + pl_im[bc + i] * err_l[i][1]
                    + pr_re[bc + i] * err_r[i][0]
                    + pr_im[bc + i] * err_r[i][1];
            }
            rhs[col] = acc_r;
            let col_off = uplo_u_index(0, col);
            for r in 0..m {
                let br = r * n;
                let mut acc_l = 0.0_f64;
                let mut acc_rr = 0.0_f64;
                for i in 0..n {
                    acc_l += gl_re[br + i] * pl_re[bc + i] + gl_im[br + i] * pl_im[bc + i];
                    acc_rr += gr_re[br + i] * pr_re[bc + i] + gr_im[br + i] * pr_im[bc + i];
                }
                gram[col_off + r] = acc_l;
                gram[col_off + m + r] = acc_rr;
            }
            for r in 0..=c {
                let br = r * n;
                let mut acc = 0.0_f64;
                for i in 0..n {
                    acc += pl_re[br + i] * pl_re[bc + i]
                        + pl_im[br + i] * pl_im[bc + i]
                        + pr_re[br + i] * pr_re[bc + i]
                        + pr_im[br + i] * pr_im[bc + i];
                }
                gram[col_off + 2 * m + r] = acc;
            }
        }
        // Per-column Levenberg–Marquardt relative damping so weak taps converge equally fast.
        for c in 0..dim {
            let idx = uplo_u_index(c, c);
            gram[idx] += (gram[idx] * 1.0e-5).max(1.0e-10);
        }
        if let Ok(delta) = solve_uplo_u_cholesky(&gram, &rhs, 1.0e-12) {
            let mut max_dp = 0.0_f64;
            for r in 0..m {
                let dp = delta[2 * m + r].clamp(-0.30, 0.30);
                max_dp = max_dp.max(dp.abs());
                p_vec[r] = (p_vec[r] + dp).clamp(0.0, max_p);
                taps[r].damp_log2_fc_hz = pole_to_log2_fc(p_vec[r], sr);
                taps[r].gain_l = (taps[r].gain_l + delta[r].clamp(-0.5, 0.5)).clamp(-4.0, 4.0);
                taps[r].gain_r = (taps[r].gain_r + delta[m + r].clamp(-0.5, 0.5)).clamp(-4.0, 4.0);
            }
            if max_dp < 1.0e-5 {
                break;
            }
        } else {
            break;
        }
    }
    Ok(())
}

fn pole_to_log2_fc(p: f64, sr: f64) -> f64 {
    if p <= 1.0e-4 {
        0.0
    } else {
        let max_fc = 262_144.0_f64.min(4.0 * sr);
        let fc = (-sr * p.ln() / TAU).clamp(10.0, max_fc);
        fc.log2().min(18.0)
    }
}
