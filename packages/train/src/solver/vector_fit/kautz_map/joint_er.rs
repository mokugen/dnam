//! Exact coupled Gauss–Newton `uplo='U'` Cholesky solver for `([L_4 -> M_4 -> L_5], g_0, T_refl)`
//! over `2,048` ERB bins:
//! $$(1 + T_{\text{refl}}^{\text{cur}})(g_0 + H_{\text{modal}}) + H_{\text{post}}^{\text{cur}}\sum_r \Delta g_r \tau_r = H_{\text{BLA}}$$
//! breaking bilinear gauge saddles with quadratic convergence (`ADR-0030`,
//! `ref[dsp.op-m.kautz.pole-extraction]`, `ref[dsp.op-t.ring.declaration]`).

mod varpro_backtrack;

use core::f64::consts::{PI, TAU};

use dnam_kernels::MIN_TPT_G;
use dnam_vm::bin::STRIP_POST_S3_MODAL_BIQUADS;

use crate::error::TrainError;
use crate::linalg::cholesky::solve_uplo_u_cholesky;
use crate::solver::model::SparseErTapF64;
use crate::wide_gram::{uplo_u_index, uplo_u_packed_len};

use super::super::erb_grid::{
    eval_single_t_refl_tap_phasor, eval_sparse_er_at_freqs, hydrate_t_refl_tap_freq_params,
};
use super::super::sk_solver::RelocatedModalPole;
use super::{
    CoupledModalBiquadF64, JointModalSolution, eval_coupled_l45_modal_basis,
    eval_coupled_modal_at_freqs,
};

/// Simultaneously solves `(biquads[0..<=8], g_0, delta_g_refl)` via the exact first-order
/// Gauss–Newton linearization of `H_post * (1 + T_refl) = H_BLA`, updating `er_taps` gains in place.
///
/// When `core_sr_hz == 2 * sample_rate_hz` (`Live 2x`, `sample_rate_hz <= 100 kHz`), stacks the
/// `Live 2x` (`2 * f_s`) and `Master 4x` (`4 * f_s`) TPT-SVF modal blocks with equal energy weight
/// (`0.5` each) against the rate-invariant `1x` `T_refl` columns (`REQ-5.5`), evaluating the
/// `Master 4x` linearization point `H_post,4x` analytically at `2 * core_sr_hz`.
#[allow(clippy::too_many_arguments)]
pub(in super::super) fn solve_joint_modal_and_er_gains_dual_erb(
    poles: &[RelocatedModalPole],
    cur_g0_lr: [f64; 2],
    cur_biquads: &[CoupledModalBiquadF64],
    freqs_hz: &[f64],
    h_post_cur_l: &[[f64; 2]],
    h_post_cur_r: &[[f64; 2]],
    h_bla_l: &[[f64; 2]],
    h_bla_r: &[[f64; 2]],
    er_taps: &mut [SparseErTapF64],
    weights: &[f64],
    sample_rate_hz: f64,
    core_sr_hz: f64,
    ridge_rel: f64,
) -> Result<JointModalSolution, TrainError> {
    solve_joint_modal_and_er_inner(
        poles,
        freqs_hz,
        h_post_cur_l,
        h_post_cur_r,
        Some((cur_g0_lr, cur_biquads)),
        h_bla_l,
        h_bla_r,
        er_taps,
        weights,
        sample_rate_hz,
        core_sr_hz,
        ridge_rel,
    )
}

#[allow(clippy::too_many_arguments)]
fn solve_joint_modal_and_er_inner(
    poles: &[RelocatedModalPole],
    freqs_hz: &[f64],
    h_post_cur_l: &[[f64; 2]],
    h_post_cur_r: &[[f64; 2]],
    cur_modal_opt: Option<([f64; 2], &[CoupledModalBiquadF64])>,
    h_bla_l: &[[f64; 2]],
    h_bla_r: &[[f64; 2]],
    er_taps: &mut [SparseErTapF64],
    weights: &[f64],
    sample_rate_hz: f64,
    core_sr_hz: f64,
    ridge_rel: f64,
) -> Result<JointModalSolution, TrainError> {
    let m = poles.len().min(STRIP_POST_S3_MODAL_BIQUADS);
    let d_mod = 2 * m;
    let cab_dim = d_mod + 1; // +1 for g_0
    let d_er = er_taps.len();
    let dim = cab_dim + d_er;
    let n = freqs_hz
        .len()
        .min(h_post_cur_l.len())
        .min(h_post_cur_r.len())
        .min(h_bla_l.len())
        .min(h_bla_r.len())
        .min(weights.len());
    let sr = sample_rate_hz.max(8_000.0);
    let use_dual_m4 = m > 0 && sr <= 100_000.0 && (core_sr_hz - 2.0 * sr).abs() < 1.0;
    let n_rows = if use_dual_m4 { 2 * n } else { n };
    let mode_scale = if use_dual_m4 { 0.5_f64.sqrt() } else { 1.0 };

    let basis = eval_coupled_l45_modal_basis(&poles[..m], &freqs_hz[..n], core_sr_hz);
    let (basis_m4_opt, h_post_m4_l, h_post_m4_r) = if use_dual_m4 {
        let m4_sr = 2.0 * core_sr_hz;
        let poles_m4: Vec<RelocatedModalPole> = poles[..m]
            .iter()
            .map(|p| {
                let fc = 2.0_f64.powf(p.log2_fc_hz).clamp(10.0, 0.48 * m4_sr);
                RelocatedModalPole {
                    g: (PI * fc / m4_sr).tan().clamp(f64::from(MIN_TPT_G), 64.0),
                    log2_fc_hz: p.log2_fc_hz,
                    k: p.k,
                }
            })
            .collect();
        let b4 = eval_coupled_l45_modal_basis(&poles_m4, &freqs_hz[..n], m4_sr);
        if let Some((g0, bqs)) = cur_modal_opt {
            let (ml, mr) = eval_coupled_modal_at_freqs(bqs, &freqs_hz[..n], m4_sr);
            let hl: Vec<[f64; 2]> = (0..n).map(|i| [g0[0] + ml[i][0], ml[i][1]]).collect();
            let hr: Vec<[f64; 2]> = (0..n).map(|i| [g0[1] + mr[i][0], mr[i][1]]).collect();
            (Some(b4), hl, hr)
        } else {
            (
                Some(b4),
                h_post_cur_l[..n].to_vec(),
                h_post_cur_r[..n].to_vec(),
            )
        }
    } else {
        (None, Vec::new(), Vec::new())
    };

    let (er_cur_l, er_cur_r) = eval_sparse_er_at_freqs(er_taps, &freqs_hz[..n], sr);
    let sw_vec: Vec<f64> = (0..n)
        .map(|i| {
            if weights[i] > 0.0 {
                weights[i].sqrt() * mode_scale
            } else {
                0.0
            }
        })
        .collect();

    let mut tau_re = vec![0.0_f64; d_er * n];
    let mut tau_im = vec![0.0_f64; d_er * n];
    for (r, tap) in er_taps.iter().enumerate() {
        let Some((d_int, cat_w, damp_p)) = hydrate_t_refl_tap_freq_params(tap, sr) else {
            continue;
        };
        let base = r * n;
        for i in 0..n {
            let w = TAU * freqs_hz[i] / sr;
            let (sw_a, cw_a) = w.sin_cos();
            let [tr, ti] = eval_single_t_refl_tap_phasor(d_int, cat_w, damp_p, w, sw_a, cw_a);
            tau_re[base + i] = tr;
            tau_im[base + i] = ti;
        }
    }

    let stereo_asym = varpro_backtrack::has_stereo_channel_asymmetry(h_bla_l, h_bla_r, n);
    let mut sols = [vec![0.0_f64; dim], vec![0.0_f64; dim]];
    let mut col_re = vec![0.0_f64; dim * n_rows];
    let mut col_im = vec![0.0_f64; dim * n_rows];

    for ch in 0..2 {
        let h_post_cur = if ch == 0 { h_post_cur_l } else { h_post_cur_r };
        let h_post_m4 = if ch == 0 { &h_post_m4_l } else { &h_post_m4_r };
        let h_bla = if ch == 0 { h_bla_l } else { h_bla_r };
        let er_cur = if ch == 0 { &er_cur_l } else { &er_cur_r };

        col_re.fill(0.0);
        col_im.fill(0.0);
        for j in 0..m {
            let lp_off = (2 * j) * n_rows;
            let bp_off = (2 * j + 1) * n_rows;
            for i in 0..n {
                let sw = sw_vec[i];
                let e_r = (1.0 + er_cur[i][0]) * sw;
                let e_i = er_cur[i][1] * sw;
                let [lr, li] = basis.lp[j][i];
                let [br, bi] = basis.bp[j][i];
                col_re[lp_off + i] = lr * e_r - li * e_i;
                col_im[lp_off + i] = lr * e_i + li * e_r;
                col_re[bp_off + i] = br * e_r - bi * e_i;
                col_im[bp_off + i] = br * e_i + bi * e_r;
                if let Some(ref b4) = basis_m4_opt {
                    let [lr4, li4] = b4.lp[j][i];
                    let [br4, bi4] = b4.bp[j][i];
                    col_re[lp_off + n + i] = lr4 * e_r - li4 * e_i;
                    col_im[lp_off + n + i] = lr4 * e_i + li4 * e_r;
                    col_re[bp_off + n + i] = br4 * e_r - bi4 * e_i;
                    col_im[bp_off + n + i] = br4 * e_i + bi4 * e_r;
                }
            }
        }
        let g0_off = d_mod * n_rows;
        for i in 0..n {
            let sw = sw_vec[i];
            col_re[g0_off + i] = (1.0 + er_cur[i][0]) * sw;
            col_im[g0_off + i] = er_cur[i][1] * sw;
            if use_dual_m4 {
                col_re[g0_off + n + i] = (1.0 + er_cur[i][0]) * sw;
                col_im[g0_off + n + i] = er_cur[i][1] * sw;
            }
        }
        for r in 0..d_er {
            let src_off = r * n;
            let dst_off = (cab_dim + r) * n_rows;
            for i in 0..n {
                let sw = sw_vec[i];
                let tr = tau_re[src_off + i];
                let ti = tau_im[src_off + i];
                let [cr, ci] = h_post_cur[i];
                col_re[dst_off + i] = (tr * cr - ti * ci) * sw;
                col_im[dst_off + i] = (tr * ci + ti * cr) * sw;
                if use_dual_m4 {
                    let [cr4, ci4] = h_post_m4[i];
                    col_re[dst_off + n + i] = (tr * cr4 - ti * ci4) * sw;
                    col_im[dst_off + n + i] = (tr * ci4 + ti * cr4) * sw;
                }
            }
        }

        let mut gram = vec![0.0_f64; uplo_u_packed_len(dim)];
        let mut rhs = vec![0.0_f64; dim];
        for c in 0..dim {
            let cr = &col_re[c * n_rows..(c + 1) * n_rows];
            let ci = &col_im[c * n_rows..(c + 1) * n_rows];
            let mut acc_rhs = 0.0_f64;
            for i in 0..n {
                let sw = sw_vec[i];
                let br = h_bla[i][0] * sw;
                let bi = h_bla[i][1] * sw;
                acc_rhs += cr[i] * br + ci[i] * bi;
                if use_dual_m4 {
                    acc_rhs += cr[n + i] * br + ci[n + i] * bi;
                }
            }
            rhs[c] = acc_rhs;
            let col_off = uplo_u_index(0, c);
            for r in 0..=c {
                let rr = &col_re[r * n_rows..(r + 1) * n_rows];
                let ri = &col_im[r * n_rows..(r + 1) * n_rows];
                let mut acc = 0.0_f64;
                for i in 0..n_rows {
                    acc += rr[i] * cr[i] + ri[i] * ci[i];
                }
                gram[col_off + r] = acc;
            }
        }

        let mut dmax = 0.0_f64;
        for c in 0..dim {
            dmax = dmax.max(gram[uplo_u_index(c, c)]);
        }
        let ridge = (dmax * ridge_rel).max(1.0e-12);
        let gn_sol = solve_uplo_u_cholesky(&gram, &rhs, ridge)?;
        sols[ch] = if stereo_asym && d_er > 0 {
            let er_cur_gains: Vec<f64> = er_taps
                .iter()
                .map(|t| if ch == 0 { t.gain_l } else { t.gain_r })
                .collect();
            varpro_backtrack::resolve_stereo_channel_step_varpro(
                gn_sol,
                &varpro_backtrack::VarProBacktrackCtx {
                    m,
                    n,
                    n_rows,
                    use_dual_m4,
                    cab_dim,
                    d_er,
                    ridge_rel,
                    basis: &basis,
                    basis_m4_opt: basis_m4_opt.as_ref(),
                    sw_vec: &sw_vec,
                    h_bla: &h_bla[..n],
                    er_cur_gains: &er_cur_gains,
                    tau_re: &tau_re,
                    tau_im: &tau_im,
                },
            )
        } else {
            gn_sol
        };
    }

    let biquads = poles[..m]
        .iter()
        .enumerate()
        .map(|(j, pole)| CoupledModalBiquadF64 {
            log2_fc_hz: pole.log2_fc_hz,
            k: pole.k,
            b_gamma: 1.0,
            w_lp_l: sols[0][2 * j].clamp(-64.0, 64.0),
            w_lp_r: sols[1][2 * j].clamp(-64.0, 64.0),
            w_bp_l: sols[0][2 * j + 1].clamp(-64.0, 64.0),
            w_bp_r: sols[1][2 * j + 1].clamp(-64.0, 64.0),
        })
        .collect();
    let g0_lr = [
        sols[0][d_mod].clamp(-64.0, 64.0),
        sols[1][d_mod].clamp(-64.0, 64.0),
    ];
    for (r, tap) in er_taps.iter_mut().enumerate() {
        tap.gain_l = (tap.gain_l + sols[0][cab_dim + r]).clamp(-4.0, 4.0);
        tap.gain_r = (tap.gain_r + sols[1][cab_dim + r]).clamp(-4.0, 4.0);
    }
    Ok(JointModalSolution { g0_lr, biquads })
}

#[cfg(test)]
mod tests {
    use core::f64::consts::TAU;

    use crate::solver::vector_fit::{
        ErbSpectrum2048, ErbVectorFitConfig, build_erb_frequency_grid, fit_acoustic_erb_vector_fit,
    };

    #[test]
    fn test_simo_stereo_vector_fit_and_varpro_joint_er_fit_delayed_right_channel_below_neg45db() {
        let sr = 48_000.0;
        let n_bins = 512_usize;
        let freqs = build_erb_frequency_grid(sr, n_bins);
        let mut h_l = Vec::with_capacity(n_bins);
        let mut h_r = Vec::with_capacity(n_bins);
        for &f in &freqs {
            let w = TAU * f / sr;
            let (s1, c1) = w.sin_cos();
            let (s2, c2) = (2.0 * w).sin_cos();
            let (s3, c3) = (3.0 * w).sin_cos();
            // Left: 0.72 + 0.14 * z^{-2}; Right: 0.68 * z^{-1} - 0.11 * z^{-3} (zero lag-0 tap).
            h_l.push([0.72 + 0.14 * c2, -0.14 * s2]);
            h_r.push([0.68 * c1 - 0.11 * c3, -0.68 * s1 + 0.11 * s3]);
        }
        let mut ir_l = vec![0.0_f64; 64];
        let mut ir_r = vec![0.0_f64; 64];
        ir_l[0] = 0.72;
        ir_l[2] = 0.14;
        ir_r[1] = 0.68;
        ir_r[3] = -0.11;
        let spec = ErbSpectrum2048 {
            sample_rate_hz: sr,
            freqs_hz: freqs,
            h_l,
            h_r,
            weights: vec![1.0_f64; n_bins],
            ir_l,
            ir_r,
        };
        let cfg = ErbVectorFitConfig {
            core_oversample_factor: 2,
            ..ErbVectorFitConfig::default()
        };
        let res = fit_acoustic_erb_vector_fit(&spec, &cfg).expect("SIMO stereo VF succeeds");
        assert!(res.modal_valid);
        assert!(
            res.complex_fit_err_db <= -45.0,
            "expected SIMO delayed-right stereo fit <= -45 dB, got {:.2} dB",
            res.complex_fit_err_db
        );
    }
}
