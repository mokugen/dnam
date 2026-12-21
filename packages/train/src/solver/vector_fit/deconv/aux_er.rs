//! Unbiased auxiliary-order (`20`-biquad dual-rate rational cabinet + ridge-stabilized `1x`
//! short-cone $\times$ room reflection) identifier for Pass-1 ERB Vector Fitting (`ADR-0030`,
//! `REQ-5.5`, `ref[dsp.op-m.kautz.pole-extraction]`, `ref[dsp.op-t.ring.declaration]`).
//!
//! Identifies $(C_{\text{short}}, T_{\text{room}})$ against an internal `20`-biquad dual-rate
//! (`Live 2x` + `Master 4x`) rational cabinet
//! $$H_{\text{aux}}(\omega)\big(1 + C_{\text{short}}(\omega)\big)\big(1 + T_{\text{room}}(\omega)\big) \approx H_{\text{BLA}}(\omega)$$
//! with Tikhonov stabilization (`2.0e-3`) on the `4` short-cone columns `lags 1..=4` so
//! `C_short` absorbs only genuine `1x` speaker-cone dispersion without nullspace inflation.

use core::f64::consts::{PI, TAU};

use dnam_kernels::MIN_TPT_G;

use crate::error::TrainError;
use crate::linalg::cholesky::solve_uplo_u_cholesky;
use crate::solver::model::SparseErTapF64;
use crate::wide_gram::{uplo_u_index, uplo_u_packed_len};

use super::super::erb_grid::{
    eval_single_t_refl_tap_phasor, eval_sparse_er_at_freqs, hydrate_t_refl_tap_freq_params,
};
use super::super::kautz_map::SparseErErbCtx;
use super::super::sk_solver::{
    POST_MODAL_MAX_K, POST_MODAL_MIN_K, RelocatedModalPole, relocate_poles_vector_fitting,
};
use super::{
    deconvolve_er_per_channel, prune_and_sort_er_taps, refine_sparse_er_damping_and_gains,
    refine_sparse_er_damping_gains_and_lags,
};

/// Auxiliary rational cabinet order (`20` biquads = `40` real/complex poles) used during Pass-1
/// reflection identification so multi-strip cabinets (`> 8` modes) do not bias `Arena 0` taps.
const AUX_CAB_BIQUADS: usize = 20;

/// Number of `1x` short-lag (`1..=4` host samples) minimum-phase cone taps separated alongside
/// `T_room` during dual-rate reflection identification.
const AUX_SHORT_CONE_TAPS: usize = 4;

/// Relative Tikhonov regularization on the `4` short-cone columns preventing `(H_aux, C_short)`
/// gauge-nullspace drift while leaving `T_room` columns unpenalized (`ridge_rel = 1e-8`).
const SHORT_CONE_RIDGE_REL: f64 = 1.0e-5;

/// Conservative minimum-phase $\ell_1$ bound $\sum_m |c_m| \le 0.48 < 1$ on `C_short`.
const MAX_SHORT_CONE_ABS_SUM: f64 = 0.48;

struct UncoupledBiquadBasis {
    lp: Vec<Vec<[f64; 2]>>,
    bp: Vec<Vec<[f64; 2]>>,
}

fn eval_uncoupled_biquad_basis(
    poles: &[RelocatedModalPole],
    freqs_hz: &[f64],
    sr_c: f64,
) -> UncoupledBiquadBasis {
    let m = poles.len();
    let n = freqs_hz.len();
    let mut lp = vec![vec![[0.0_f64; 2]; n]; m];
    let mut bp = vec![vec![[0.0_f64; 2]; n]; m];
    let sr = sr_c.max(8_000.0);
    let omegas: Vec<f64> = freqs_hz
        .iter()
        .map(|&f| (PI * f.clamp(1.0, 0.49 * sr) / sr).tan())
        .collect();
    for (j, p) in poles.iter().enumerate() {
        let fc = 2.0_f64.powf(p.log2_fc_hz).clamp(10.0, 0.48 * sr);
        let g = (PI * fc / sr).tan().clamp(f64::from(MIN_TPT_G), 64.0);
        let k =
            p.k.clamp(f64::from(POST_MODAL_MIN_K), f64::from(POST_MODAL_MAX_K));
        let g2 = g * g;
        for i in 0..n {
            let om = omegas[i];
            let dr = g2 - om * om;
            let di = k * g * om;
            let inv_d = 1.0 / (dr * dr + di * di).max(1.0e-30);
            lp[j][i] = [g2 * dr * inv_d, -g2 * di * inv_d];
            let gom = g * om;
            bp[j][i] = [gom * di * inv_d, gom * dr * inv_d];
        }
    }
    UncoupledBiquadBasis { lp, bp }
}

fn eval_aux_cab_response(
    basis: &UncoupledBiquadBasis,
    weights_cab: &[f64],
    n: usize,
) -> Vec<[f64; 2]> {
    let m = basis.lp.len();
    let g0 = weights_cab[2 * m];
    let mut out = vec![[g0, 0.0_f64]; n];
    for j in 0..m {
        let w_lp = weights_cab[2 * j];
        let w_bp = weights_cab[2 * j + 1];
        if w_lp == 0.0 && w_bp == 0.0 {
            continue;
        }
        for i in 0..n {
            out[i][0] += w_lp * basis.lp[j][i][0] + w_bp * basis.bp[j][i][0];
            out[i][1] += w_lp * basis.lp[j][i][1] + w_bp * basis.bp[j][i][1];
        }
    }
    out
}

fn clamp_short_cone_minimum_phase(short_taps: &mut [SparseErTapF64]) {
    let sum_l: f64 = short_taps.iter().map(|t| t.gain_l.abs()).sum();
    if sum_l > MAX_SHORT_CONE_ABS_SUM {
        let s = MAX_SHORT_CONE_ABS_SUM / sum_l;
        for t in short_taps.iter_mut() {
            t.gain_l *= s;
        }
    }
    let sum_r: f64 = short_taps.iter().map(|t| t.gain_r.abs()).sum();
    if sum_r > MAX_SHORT_CONE_ABS_SUM {
        let s = MAX_SHORT_CONE_ABS_SUM / sum_r;
        for t in short_taps.iter_mut() {
            t.gain_r *= s;
        }
    }
}

/// Identifies unbiased primary `1x` `T` reflection taps (`room_er` + ridge-stabilized `short_cone`
/// lags `1..=4`) against an internal `20`-biquad dual-rate rational cabinet, returning
/// `(combined_primary_taps, aux_complex_err_db)` ready for
/// [`super::expand_factored_er_pool_with_cross_terms`].
#[allow(clippy::too_many_arguments)]
pub(in super::super) fn identify_unbiased_er_with_aux_cabinet(
    initial_room_er: &[SparseErTapF64],
    freqs_hz: &[f64],
    h_bla_l: &[[f64; 2]],
    h_bla_r: &[[f64; 2]],
    weights: &[f64],
    sr: f64,
    core_sr: f64,
    vf_iters: usize,
    ridge_rel: f64,
) -> Result<(Vec<SparseErTapF64>, f64), TrainError> {
    let n = freqs_hz
        .len()
        .min(h_bla_l.len())
        .min(h_bla_r.len())
        .min(weights.len());
    let scale_48k = 48_000.0 / sr.max(8_000.0);
    let mut room_er: Vec<SparseErTapF64> = initial_room_er
        .iter()
        .copied()
        .filter(|t| (t.delay_samples_48k / scale_48k) >= 8.0)
        .collect();
    let mut short_cone: Vec<SparseErTapF64> = (1..=AUX_SHORT_CONE_TAPS)
        .map(|lag| SparseErTapF64 {
            delay_samples_48k: (lag as f64) * scale_48k,
            gain_l: 0.0,
            gain_r: 0.0,
            damp_log2_fc_hz: 0.0,
        })
        .collect();

    let use_dual_m4 = sr <= 100_000.0 && (core_sr - 2.0 * sr).abs() < 1.0;
    let m4_sr = 2.0 * core_sr;
    let n_rows = if use_dual_m4 { 2 * n } else { n };
    let mode_scale = if use_dual_m4 { 0.5_f64.sqrt() } else { 1.0 };
    let sw_vec: Vec<f64> = (0..n)
        .map(|i| {
            if weights[i] > 0.0 {
                weights[i].sqrt() * mode_scale
            } else {
                0.0
            }
        })
        .collect();

    let dec0 = deconvolve_er_per_channel(h_bla_l, h_bla_r, &room_er, freqs_hz, weights, sr);
    let use_r0 = dec0.w_r.iter().sum::<f64>() > dec0.w_l.iter().sum::<f64>() * 1.5;
    let (hp0, wp0) = if use_r0 {
        (&dec0.h_r, &dec0.w_r)
    } else {
        (&dec0.h_l, &dec0.w_l)
    };
    let mut poles = relocate_poles_vector_fitting(
        &freqs_hz[..n],
        hp0,
        wp0,
        core_sr,
        AUX_CAB_BIQUADS,
        vf_iters.max(4),
    );
    if poles.is_empty() {
        return Ok((initial_room_er.to_vec(), 0.0));
    }

    let mut cab_w = [
        vec![0.0_f64; 2 * poles.len() + 1],
        vec![0.0_f64; 2 * poles.len() + 1],
    ];
    cab_w[0][2 * poles.len()] = 1.0;
    cab_w[1][2 * poles.len()] = 1.0;

    for outer in 0..4 {
        if outer == 1 || outer == 2 {
            let dec_r =
                deconvolve_er_per_channel(h_bla_l, h_bla_r, &room_er, freqs_hz, weights, sr);
            let dec_rc = deconvolve_er_per_channel(
                &dec_r.h_l,
                &dec_r.h_r,
                &short_cone,
                freqs_hz,
                &dec_r.w_l,
                sr,
            );
            let use_r = dec_r.w_r.iter().sum::<f64>() > dec_r.w_l.iter().sum::<f64>() * 1.5;
            let (hp, wp) = if use_r {
                (&dec_rc.h_r, &dec_r.w_r)
            } else {
                (&dec_rc.h_l, &dec_r.w_l)
            };
            let new_poles = relocate_poles_vector_fitting(
                &freqs_hz[..n],
                hp,
                wp,
                core_sr,
                AUX_CAB_BIQUADS,
                vf_iters.max(4),
            );
            if new_poles.len() == poles.len() {
                poles = new_poles;
            }
        }

        let m = poles.len();
        let cab_dim = 2 * m + 1;
        let n_sc = short_cone.len();
        let n_rm = room_er.len();
        let dim = cab_dim + n_sc + n_rm;

        let basis_live = eval_uncoupled_biquad_basis(&poles, &freqs_hz[..n], core_sr);
        let basis_m4 =
            use_dual_m4.then(|| eval_uncoupled_biquad_basis(&poles, &freqs_hz[..n], m4_sr));

        for gn_it in 0..2 {
            let (sc_l, sc_r) = eval_sparse_er_at_freqs(&short_cone, &freqs_hz[..n], sr);
            let (rm_l, rm_r) = eval_sparse_er_at_freqs(&room_er, &freqs_hz[..n], sr);

            if outer <= 2 && gn_it == 0 {
                init_aux_cab_weights(
                    &basis_live,
                    basis_m4.as_ref(),
                    &sc_l,
                    &sc_r,
                    &rm_l,
                    &rm_r,
                    h_bla_l,
                    h_bla_r,
                    &sw_vec,
                    ridge_rel,
                    &mut cab_w,
                )?;
            }

            let h_aux_live_l = eval_aux_cab_response(&basis_live, &cab_w[0], n);
            let h_aux_live_r = eval_aux_cab_response(&basis_live, &cab_w[1], n);
            let (h_aux_m4_l, h_aux_m4_r) = if let Some(ref b4) = basis_m4 {
                (
                    eval_aux_cab_response(b4, &cab_w[0], n),
                    eval_aux_cab_response(b4, &cab_w[1], n),
                )
            } else {
                (Vec::new(), Vec::new())
            };

            let sc_phasors = build_tap_phasors(&short_cone, &freqs_hz[..n], sr);
            let rm_phasors = build_tap_phasors(&room_er, &freqs_hz[..n], sr);

            let mut col_re = vec![0.0_f64; dim * n_rows];
            let mut col_im = vec![0.0_f64; dim * n_rows];

            for ch in 0..2 {
                let sc_cur = if ch == 0 { &sc_l } else { &sc_r };
                let rm_cur = if ch == 0 { &rm_l } else { &rm_r };
                let ha_live = if ch == 0 {
                    &h_aux_live_l
                } else {
                    &h_aux_live_r
                };
                let ha_m4 = if ch == 0 { &h_aux_m4_l } else { &h_aux_m4_r };
                let h_bla = if ch == 0 { h_bla_l } else { h_bla_r };

                col_re.fill(0.0);
                col_im.fill(0.0);
                let mut prod_sc_rm = vec![[0.0_f64; 2]; n];
                for i in 0..n {
                    let c_re = 1.0 + sc_cur[i][0];
                    let c_im = sc_cur[i][1];
                    let r_re = 1.0 + rm_cur[i][0];
                    let r_im = rm_cur[i][1];
                    prod_sc_rm[i] = [c_re * r_re - c_im * r_im, c_re * r_im + c_im * r_re];
                }

                for j in 0..m {
                    let lp_off = (2 * j) * n_rows;
                    let bp_off = (2 * j + 1) * n_rows;
                    for i in 0..n {
                        let sw = sw_vec[i];
                        let pr = prod_sc_rm[i][0] * sw;
                        let pi = prod_sc_rm[i][1] * sw;
                        let [lr, li] = basis_live.lp[j][i];
                        let [br, bi] = basis_live.bp[j][i];
                        col_re[lp_off + i] = lr * pr - li * pi;
                        col_im[lp_off + i] = lr * pi + li * pr;
                        col_re[bp_off + i] = br * pr - bi * pi;
                        col_im[bp_off + i] = br * pi + bi * pr;
                        if let Some(ref b4) = basis_m4 {
                            let [lr4, li4] = b4.lp[j][i];
                            let [br4, bi4] = b4.bp[j][i];
                            col_re[lp_off + n + i] = lr4 * pr - li4 * pi;
                            col_im[lp_off + n + i] = lr4 * pi + li4 * pr;
                            col_re[bp_off + n + i] = br4 * pr - bi4 * pi;
                            col_im[bp_off + n + i] = br4 * pi + bi4 * pr;
                        }
                    }
                }
                let g0_off = (2 * m) * n_rows;
                for i in 0..n {
                    let sw = sw_vec[i];
                    let pr = prod_sc_rm[i][0] * sw;
                    let pi = prod_sc_rm[i][1] * sw;
                    col_re[g0_off + i] = pr;
                    col_im[g0_off + i] = pi;
                    if use_dual_m4 {
                        col_re[g0_off + n + i] = pr;
                        col_im[g0_off + n + i] = pi;
                    }
                }
                for s_idx in 0..n_sc {
                    let off = (cab_dim + s_idx) * n_rows;
                    let p_base = s_idx * n;
                    for i in 0..n {
                        let sw = sw_vec[i];
                        let [tr, ti] = sc_phasors[p_base + i];
                        let r_re = 1.0 + rm_cur[i][0];
                        let r_im = rm_cur[i][1];
                        let tr_r = (tr * r_re - ti * r_im) * sw;
                        let tr_i = (tr * r_im + ti * r_re) * sw;
                        let [al_r, al_i] = ha_live[i];
                        col_re[off + i] = al_r * tr_r - al_i * tr_i;
                        col_im[off + i] = al_r * tr_i + al_i * tr_r;
                        if use_dual_m4 {
                            let [am_r, am_i] = ha_m4[i];
                            col_re[off + n + i] = am_r * tr_r - am_i * tr_i;
                            col_im[off + n + i] = am_r * tr_i + am_i * tr_r;
                        }
                    }
                }
                for r_idx in 0..n_rm {
                    let off = (cab_dim + n_sc + r_idx) * n_rows;
                    let p_base = r_idx * n;
                    for i in 0..n {
                        let sw = sw_vec[i];
                        let [tr, ti] = rm_phasors[p_base + i];
                        let c_re = 1.0 + sc_cur[i][0];
                        let c_im = sc_cur[i][1];
                        let tc_r = (tr * c_re - ti * c_im) * sw;
                        let tc_i = (tr * c_im + ti * c_re) * sw;
                        let [al_r, al_i] = ha_live[i];
                        col_re[off + i] = al_r * tc_r - al_i * tc_i;
                        col_im[off + i] = al_r * tc_i + al_i * tc_r;
                        if use_dual_m4 {
                            let [am_r, am_i] = ha_m4[i];
                            col_re[off + n + i] = am_r * tc_r - am_i * tc_i;
                            col_im[off + n + i] = am_r * tc_i + am_i * tc_r;
                        }
                    }
                }

                let mut y_re = vec![0.0_f64; n_rows];
                let mut y_im = vec![0.0_f64; n_rows];
                for i in 0..n {
                    let sw = sw_vec[i];
                    y_re[i] = h_bla[i][0] * sw;
                    y_im[i] = h_bla[i][1] * sw;
                    if use_dual_m4 {
                        y_re[n + i] = h_bla[i][0] * sw;
                        y_im[n + i] = h_bla[i][1] * sw;
                    }
                }

                let sol = solve_complex_ls_cone_ridge(
                    &col_re,
                    &col_im,
                    &y_re,
                    &y_im,
                    dim,
                    cab_dim..cab_dim + n_sc,
                    n_rows,
                    ridge_rel,
                    SHORT_CONE_RIDGE_REL,
                )?;
                cab_w[ch].copy_from_slice(&sol[..cab_dim]);
                for s_idx in 0..n_sc {
                    let dg = sol[cab_dim + s_idx].clamp(-0.25, 0.25);
                    if ch == 0 {
                        short_cone[s_idx].gain_l = (short_cone[s_idx].gain_l + dg).clamp(-0.4, 0.4);
                    } else {
                        short_cone[s_idx].gain_r = (short_cone[s_idx].gain_r + dg).clamp(-0.4, 0.4);
                    }
                }
                for r_idx in 0..n_rm {
                    let dg = sol[cab_dim + n_sc + r_idx].clamp(-0.5, 0.5);
                    if ch == 0 {
                        room_er[r_idx].gain_l = (room_er[r_idx].gain_l + dg).clamp(-4.0, 4.0);
                    } else {
                        room_er[r_idx].gain_r = (room_er[r_idx].gain_r + dg).clamp(-4.0, 4.0);
                    }
                }
            }
            clamp_short_cone_minimum_phase(&mut short_cone);
        }

        if !room_er.is_empty() {
            let (sc_l, sc_r) = eval_sparse_er_at_freqs(&short_cone, &freqs_hz[..n], sr);
            let ha_l = eval_aux_cab_response(&basis_live, &cab_w[0], n);
            let ha_r = eval_aux_cab_response(&basis_live, &cab_w[1], n);
            let ha_eff_l: Vec<[f64; 2]> = if let Some(ref b4) = basis_m4 {
                let hm4_l = eval_aux_cab_response(b4, &cab_w[0], n);
                (0..n)
                    .map(|i| {
                        let a = [
                            0.5 * (ha_l[i][0] + hm4_l[i][0]),
                            0.5 * (ha_l[i][1] + hm4_l[i][1]),
                        ];
                        let c = [1.0 + sc_l[i][0], sc_l[i][1]];
                        [a[0] * c[0] - a[1] * c[1], a[0] * c[1] + a[1] * c[0]]
                    })
                    .collect()
            } else {
                (0..n)
                    .map(|i| {
                        let a = ha_l[i];
                        let c = [1.0 + sc_l[i][0], sc_l[i][1]];
                        [a[0] * c[0] - a[1] * c[1], a[0] * c[1] + a[1] * c[0]]
                    })
                    .collect()
            };
            let ha_eff_r: Vec<[f64; 2]> = if let Some(ref b4) = basis_m4 {
                let hm4_r = eval_aux_cab_response(b4, &cab_w[1], n);
                (0..n)
                    .map(|i| {
                        let a = [
                            0.5 * (ha_r[i][0] + hm4_r[i][0]),
                            0.5 * (ha_r[i][1] + hm4_r[i][1]),
                        ];
                        let c = [1.0 + sc_r[i][0], sc_r[i][1]];
                        [a[0] * c[0] - a[1] * c[1], a[0] * c[1] + a[1] * c[0]]
                    })
                    .collect()
            } else {
                (0..n)
                    .map(|i| {
                        let a = ha_r[i];
                        let c = [1.0 + sc_r[i][0], sc_r[i][1]];
                        [a[0] * c[0] - a[1] * c[1], a[0] * c[1] + a[1] * c[0]]
                    })
                    .collect()
            };
            let er_ctx = SparseErErbCtx {
                freqs_hz: &freqs_hz[..n],
                h_cab_l: &ha_eff_l,
                h_cab_r: &ha_eff_r,
                h_bla_l: &h_bla_l[..n],
                h_bla_r: &h_bla_r[..n],
                weights: &weights[..n],
                sample_rate_hz: sr,
                ridge_rel,
            };
            if outer == 3 {
                refine_sparse_er_damping_gains_and_lags(&mut room_er, &er_ctx)?;
            } else {
                refine_sparse_er_damping_and_gains(&mut room_er, &er_ctx)?;
            }
        }
    }

    let basis_final = eval_uncoupled_biquad_basis(&poles, &freqs_hz[..n], core_sr);
    let sw_single: Vec<f64> = (0..n)
        .map(|i| {
            if weights[i] > 0.0 {
                weights[i].sqrt()
            } else {
                0.0
            }
        })
        .collect();
    let (sc_l, sc_r) = eval_sparse_er_at_freqs(&short_cone, &freqs_hz[..n], sr);
    let (rm_l, rm_r) = eval_sparse_er_at_freqs(&room_er, &freqs_hz[..n], sr);
    init_aux_cab_weights(
        &basis_final,
        None,
        &sc_l,
        &sc_r,
        &rm_l,
        &rm_r,
        h_bla_l,
        h_bla_r,
        &sw_single,
        ridge_rel,
        &mut cab_w,
    )?;
    let ha_l = eval_aux_cab_response(&basis_final, &cab_w[0], n);
    let ha_r = eval_aux_cab_response(&basis_final, &cab_w[1], n);
    let mut err_num = 0.0_f64;
    let mut err_den = 0.0_f64;
    for i in 0..n {
        let w = weights[i].max(0.0);
        if w <= 0.0 {
            continue;
        }
        let cl = [1.0 + sc_l[i][0], sc_l[i][1]];
        let rl = [1.0 + rm_l[i][0], rm_l[i][1]];
        let pl = [cl[0] * rl[0] - cl[1] * rl[1], cl[0] * rl[1] + cl[1] * rl[0]];
        let hat_l = [
            ha_l[i][0] * pl[0] - ha_l[i][1] * pl[1],
            ha_l[i][0] * pl[1] + ha_l[i][1] * pl[0],
        ];
        let dl0 = hat_l[0] - h_bla_l[i][0];
        let dl1 = hat_l[1] - h_bla_l[i][1];

        let cr = [1.0 + sc_r[i][0], sc_r[i][1]];
        let rr = [1.0 + rm_r[i][0], rm_r[i][1]];
        let pr = [cr[0] * rr[0] - cr[1] * rr[1], cr[0] * rr[1] + cr[1] * rr[0]];
        let hat_r = [
            ha_r[i][0] * pr[0] - ha_r[i][1] * pr[1],
            ha_r[i][0] * pr[1] + ha_r[i][1] * pr[0],
        ];
        let dr0 = hat_r[0] - h_bla_r[i][0];
        let dr1 = hat_r[1] - h_bla_r[i][1];

        err_num += w * (dl0 * dl0 + dl1 * dl1 + dr0 * dr0 + dr1 * dr1);
        err_den += w
            * (h_bla_l[i][0] * h_bla_l[i][0]
                + h_bla_l[i][1] * h_bla_l[i][1]
                + h_bla_r[i][0] * h_bla_r[i][0]
                + h_bla_r[i][1] * h_bla_r[i][1]);
    }
    let aux_err_db = 10.0 * (err_num.max(1.0e-30) / err_den.max(1.0e-30)).log10();

    let mut combined = room_er;
    combined.extend(short_cone);
    prune_and_sort_er_taps(&mut combined);
    Ok((combined, aux_err_db))
}

fn build_tap_phasors(taps: &[SparseErTapF64], freqs_hz: &[f64], sr: f64) -> Vec<[f64; 2]> {
    let n = freqs_hz.len();
    let mut out = vec![[0.0_f64; 2]; taps.len() * n];
    for (idx, tap) in taps.iter().enumerate() {
        let Some((d_int, cat_w, damp_p)) = hydrate_t_refl_tap_freq_params(tap, sr) else {
            continue;
        };
        let base = idx * n;
        for (i, &f) in freqs_hz.iter().enumerate() {
            let w = TAU * f / sr;
            let (sw, cw) = w.sin_cos();
            out[base + i] = eval_single_t_refl_tap_phasor(d_int, cat_w, damp_p, w, sw, cw);
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn init_aux_cab_weights(
    basis_live: &UncoupledBiquadBasis,
    basis_m4: Option<&UncoupledBiquadBasis>,
    sc_l: &[[f64; 2]],
    sc_r: &[[f64; 2]],
    rm_l: &[[f64; 2]],
    rm_r: &[[f64; 2]],
    h_bla_l: &[[f64; 2]],
    h_bla_r: &[[f64; 2]],
    sw_vec: &[f64],
    ridge_rel: f64,
    cab_w: &mut [Vec<f64>; 2],
) -> Result<(), TrainError> {
    let m = basis_live.lp.len();
    let dim = 2 * m + 1;
    let n = sw_vec.len();
    let use_m4 = basis_m4.is_some();
    let n_rows = if use_m4 { 2 * n } else { n };
    let mut col_re = vec![0.0_f64; dim * n_rows];
    let mut col_im = vec![0.0_f64; dim * n_rows];
    for ch in 0..2 {
        let sc = if ch == 0 { sc_l } else { sc_r };
        let rm = if ch == 0 { rm_l } else { rm_r };
        let h_bla = if ch == 0 { h_bla_l } else { h_bla_r };
        col_re.fill(0.0);
        col_im.fill(0.0);
        for i in 0..n {
            let sw = sw_vec[i];
            let c = [1.0 + sc[i][0], sc[i][1]];
            let r = [1.0 + rm[i][0], rm[i][1]];
            let pr = (c[0] * r[0] - c[1] * r[1]) * sw;
            let pi = (c[0] * r[1] + c[1] * r[0]) * sw;
            for j in 0..m {
                let lp_off = (2 * j) * n_rows;
                let bp_off = (2 * j + 1) * n_rows;
                let [lr, li] = basis_live.lp[j][i];
                let [br, bi] = basis_live.bp[j][i];
                col_re[lp_off + i] = lr * pr - li * pi;
                col_im[lp_off + i] = lr * pi + li * pr;
                col_re[bp_off + i] = br * pr - bi * pi;
                col_im[bp_off + i] = br * pi + bi * pr;
                if let Some(b4) = basis_m4 {
                    let [lr4, li4] = b4.lp[j][i];
                    let [br4, bi4] = b4.bp[j][i];
                    col_re[lp_off + n + i] = lr4 * pr - li4 * pi;
                    col_im[lp_off + n + i] = lr4 * pi + li4 * pr;
                    col_re[bp_off + n + i] = br4 * pr - bi4 * pi;
                    col_im[bp_off + n + i] = br4 * pi + bi4 * pr;
                }
            }
            let g0_off = (2 * m) * n_rows;
            col_re[g0_off + i] = pr;
            col_im[g0_off + i] = pi;
            if use_m4 {
                col_re[g0_off + n + i] = pr;
                col_im[g0_off + n + i] = pi;
            }
        }
        let mut y_re = vec![0.0_f64; n_rows];
        let mut y_im = vec![0.0_f64; n_rows];
        for i in 0..n {
            let sw = sw_vec[i];
            y_re[i] = h_bla[i][0] * sw;
            y_im[i] = h_bla[i][1] * sw;
            if use_m4 {
                y_re[n + i] = h_bla[i][0] * sw;
                y_im[n + i] = h_bla[i][1] * sw;
            }
        }
        let sol = solve_complex_ls_cone_ridge(
            &col_re,
            &col_im,
            &y_re,
            &y_im,
            dim,
            0..0,
            n_rows,
            ridge_rel,
            ridge_rel,
        )?;
        cab_w[ch].copy_from_slice(&sol);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn solve_complex_ls_cone_ridge(
    col_re: &[f64],
    col_im: &[f64],
    y_re: &[f64],
    y_im: &[f64],
    dim: usize,
    cone_cols: core::ops::Range<usize>,
    n_rows: usize,
    ridge_rel: f64,
    cone_ridge_rel: f64,
) -> Result<Vec<f64>, TrainError> {
    let mut gram = vec![0.0_f64; uplo_u_packed_len(dim)];
    let mut rhs = vec![0.0_f64; dim];
    let mut max_diag = 0.0_f64;
    for c in 0..dim {
        let cr_c = &col_re[c * n_rows..(c + 1) * n_rows];
        let ci_c = &col_im[c * n_rows..(c + 1) * n_rows];
        let mut acc_rhs = 0.0_f64;
        for i in 0..n_rows {
            acc_rhs += cr_c[i] * y_re[i] + ci_c[i] * y_im[i];
        }
        rhs[c] = acc_rhs;
        let col_off = uplo_u_index(0, c);
        for r in 0..=c {
            let cr_r = &col_re[r * n_rows..(r + 1) * n_rows];
            let ci_r = &col_im[r * n_rows..(r + 1) * n_rows];
            let mut acc = 0.0_f64;
            for i in 0..n_rows {
                acc += cr_r[i] * cr_c[i] + ci_r[i] * ci_c[i];
            }
            gram[col_off + r] = acc;
            if r == c && acc > max_diag {
                max_diag = acc;
            }
        }
    }
    let eff_rel = ridge_rel.max(1.0e-8);
    let eff_cone = cone_ridge_rel.max(eff_rel);
    for c in 0..dim {
        let rel = if cone_cols.contains(&c) {
            eff_cone
        } else {
            eff_rel
        };
        let floor = (max_diag * rel).max(1.0e-12);
        let d = uplo_u_index(c, c);
        gram[d] += (gram[d] * rel).max(floor);
    }
    solve_uplo_u_cholesky(&gram, &rhs, 1.0e-12)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::solver::vector_fit::build_erb_frequency_grid;

    #[test]
    fn test_aux_cabinet_identifies_unbiased_room_and_cone_on_12mode_cabinet() {
        let sr = 48_000.0;
        let freqs = build_erb_frequency_grid(sr, 512);
        let modes: [(f64, f64, f64, f64); 12] = [
            (98.0, 0.35, 0.28, 0.24),
            (165.0, 0.42, -0.22, -0.19),
            (260.0, 0.48, 0.25, 0.22),
            (410.0, 0.50, -0.18, -0.21),
            (640.0, 0.55, 0.20, 0.17),
            (920.0, 0.45, -0.16, -0.14),
            (1_280.0, 0.40, 0.19, 0.16),
            (1_760.0, 0.38, -0.14, -0.17),
            (2_340.0, 0.42, 0.15, 0.12),
            (3_050.0, 0.46, -0.11, -0.13),
            (3_820.0, 0.52, 0.09, 0.08),
            (4_650.0, 0.60, -0.07, -0.06),
        ];
        let fir_l = [1.0_f64, 0.22, -0.11, 0.06];
        let fir_r = [1.0_f64, 0.19, -0.09, 0.05];
        let ers: [(usize, f64, f64, f64); 4] = [
            (144, 0.16, 0.11, 0.35),
            (218, -0.12, 0.14, 0.40),
            (305, 0.10, -0.09, 0.45),
            (392, -0.08, -0.10, 0.50),
        ];

        let n = freqs.len();
        let mut h_l = vec![[0.0_f64; 2]; n];
        let mut h_r = vec![[0.0_f64; 2]; n];
        let mut weights = vec![0.0_f64; n];
        for (i, &f) in freqs.iter().enumerate() {
            if (25.0..=18_000.0).contains(&f) {
                weights[i] = 1.0;
            }
            let w = TAU * f / sr;
            let mut cl = [0.0_f64; 2];
            let mut cr = [0.0_f64; 2];
            for k in 0..4 {
                let (s, c) = (w * (k as f64)).sin_cos();
                cl[0] += fir_l[k] * c;
                cl[1] -= fir_l[k] * s;
                cr[0] += fir_r[k] * c;
                cr[1] -= fir_r[k] * s;
            }
            let om = (PI * f / sr).tan();
            for &(fc, kd, gl, gr) in &modes {
                let g = (PI * fc / sr).tan();
                let dr = g * g - om * om;
                let di = kd * g * om;
                let inv = 1.0 / (dr * dr + di * di);
                let bp = [g * om * di * inv, g * om * dr * inv];
                cl[0] += gl * bp[0];
                cl[1] += gl * bp[1];
                cr[0] += gr * bp[0];
                cr[1] += gr * bp[1];
            }
            let mut rl = [1.0_f64, 0.0];
            let mut rr = [1.0_f64, 0.0];
            let (sw, cw) = w.sin_cos();
            for &(d, gl, gr, p) in &ers {
                let (sd, cd) = (w * (d as f64)).sin_cos();
                let dr = 1.0 - p * cw;
                let di = p * sw;
                let inv = (1.0 - p) / (dr * dr + di * di);
                let lp = [dr * inv, -di * inv];
                let tr = cd * lp[0] + sd * lp[1];
                let ti = cd * lp[1] - sd * lp[0];
                rl[0] += gl * tr;
                rl[1] += gl * ti;
                rr[0] += gr * tr;
                rr[1] += gr * ti;
            }
            h_l[i] = [cl[0] * rl[0] - cl[1] * rl[1], cl[0] * rl[1] + cl[1] * rl[0]];
            h_r[i] = [cr[0] * rr[0] - cr[1] * rr[1], cr[0] * rr[1] + cr[1] * rr[0]];
        }

        let init_er: Vec<SparseErTapF64> = ers
            .iter()
            .map(|&(d, gl, gr, _)| SparseErTapF64 {
                delay_samples_48k: d as f64,
                gain_l: gl * 1.15,
                gain_r: gr * 0.85,
                damp_log2_fc_hz: 11.5,
            })
            .collect();
        let (taps, aux_err_db) = identify_unbiased_er_with_aux_cabinet(
            &init_er,
            &freqs,
            &h_l,
            &h_r,
            &weights,
            sr,
            2.0 * sr,
            4,
            1.0e-8,
        )
        .expect("aux er");
        assert!(
            aux_err_db <= -38.0,
            "expected aux_err_db <= -38 dB, got {aux_err_db:.2} dB"
        );
        let t144 = taps
            .iter()
            .find(|t| (t.delay_samples_48k - 144.0).abs() < 0.5)
            .expect("tap 144");
        assert!(
            (t144.gain_l - 0.16).abs() < 4.0e-3,
            "expected r_144.gain_l ~ 0.1600, got {}",
            t144.gain_l
        );
        let c1 = taps
            .iter()
            .find(|t| (t.delay_samples_48k - 1.0).abs() < 0.5)
            .expect("cone tap 1");
        assert!(
            c1.gain_l > 0.05 && c1.gain_l < 0.35,
            "expected stabilized positive short-cone tap c_1, got {}",
            c1.gain_l
        );
    }
}
