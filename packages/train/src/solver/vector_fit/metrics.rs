//! Wire-bounded algebraic lag-0 scalar gain factorization (`g_0 -> Strip 0 W_ro` + monic `Node 2`)
//! and complex/LTAS/single-bin ERB fit metrics for [`super::fit_acoustic_erb_vector_fit`]
//! (`ADR-0030`, `ref[dsp.op-m.kautz.pole-extraction]`).

use crate::solver::model::{LModalBiquadF64, SparseErTapF64};

use super::deconv::{CabModalDenseFit, eval_cab_only};
use super::erb_grid::eval_sparse_er_at_freqs;
use super::eval_acoustic_transfer_with_g0_at_bins;

/// Maximum normalized `T_dense` tap magnitude matching `SonaV5ModelF64::clamp_stability_bounds`.
const MAX_T_DENSE_NORM: f64 = 16.0;
/// Maximum normalized `L_modal` readout weight magnitude matching wire limits.
const MAX_L_MODAL_NORM: f64 = 64.0;
/// Maximum `Strip 0` scalar lag-0 gain magnitude (`W_ro` wire limit).
const MAX_G0_ABS: f64 = 64.0;
/// Minimum lag-0 direct-tap fraction relative to weighted passband RMS.
/// Derived from `fp16` `2^-10` (`~1e-3`) mantissa precision: dividing by `|g_0| < 0.02 * ||H||_RMS`
/// amplifies monic `1 + (-1)` cancellation noise by `> 50x` (`> 34 dB` floor loss).
const MIN_G0_RMS_RATIO: f64 = 0.02;

const _: () = {
    assert!(MAX_T_DENSE_NORM == 16.0);
    assert!(MAX_L_MODAL_NORM == 64.0);
    assert!(MAX_G0_ABS == 64.0);
    assert!(MIN_G0_RMS_RATIO > 0.0 && MIN_G0_RMS_RATIO < 0.1);
};

/// Wire-bounded algebraic lag-0 factorization of `[g_0, T_dense_raw, L_modal_raw]` into
/// `Strip 0` scalar gain `g0_lr` and strictly monic `Node 2` `(1 + T_dense + L_modal)`.
/// Returns `(g0_lr, factorizable)`. When lag-0 direct gain vanishes relative to passband RMS
/// or dividing by `g_0` would clip `T_dense` / `L_modal` wire bounds, returns `([0.0, 0.0], false)`
/// and zeroes Node 2 weights so downstream stages route cleanly to `Strip 0` SVF seeding.
pub(super) fn normalize_cab_with_g0(
    cab: &mut CabModalDenseFit,
    er_taps: &mut Vec<SparseErTapF64>,
    h_l: &[[f64; 2]],
    h_r: &[[f64; 2]],
    weights: &[f64],
) -> ([f64; 2], bool) {
    let n = h_l.len().min(h_r.len()).min(weights.len());
    let mut w_sum = 0.0_f64;
    let mut e_l = 0.0_f64;
    let mut e_r = 0.0_f64;
    for i in 0..n {
        let w = weights[i].max(1.0e-12);
        w_sum += w;
        e_l += w * (h_l[i][0] * h_l[i][0] + h_l[i][1] * h_l[i][1]);
        e_r += w * (h_r[i][0] * h_r[i][0] + h_r[i][1] * h_r[i][1]);
    }
    let inv_w = 1.0 / w_sum.max(1.0e-18);
    let h_rms = [(e_l * inv_w).sqrt(), (e_r * inv_w).sqrt()];
    let active = [h_rms[0] > 1.0e-9, h_rms[1] > 1.0e-9];
    if !active[0] && !active[1] {
        zero_node2_weights(cab, er_taps);
        return ([0.0, 0.0], false);
    }

    let mut factorizable = true;
    for ch in 0..2 {
        if !active[ch] {
            continue;
        }
        let g0 = cab.g0_lr[ch];
        let g0_abs = g0.abs();
        if !g0.is_finite() || g0_abs < MIN_G0_RMS_RATIO * h_rms[ch] || g0_abs > MAX_G0_ABS {
            factorizable = false;
            break;
        }
        let td = if ch == 0 {
            &cab.t_dense_l
        } else {
            &cab.t_dense_r
        };
        let max_td = td.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
        let max_lm = cab.l_modal.iter().fold(0.0_f64, |acc, b| {
            let (wlp, wbp) = if ch == 0 {
                (b.w_lp_l, b.w_bp_l)
            } else {
                (b.w_lp_r, b.w_bp_r)
            };
            acc.max(wlp.abs()).max(wbp.abs())
        });
        if max_td / g0_abs > MAX_T_DENSE_NORM || max_lm / g0_abs > MAX_L_MODAL_NORM {
            factorizable = false;
            break;
        }
    }

    if !factorizable {
        zero_node2_weights(cab, er_taps);
        return ([0.0, 0.0], false);
    }

    let mut out_g0 = [0.0_f64; 2];
    for ch in 0..2 {
        if active[ch] {
            let g0 = cab.g0_lr[ch];
            let inv_g0 = 1.0 / g0;
            out_g0[ch] = g0;
            let td = if ch == 0 {
                &mut cab.t_dense_l
            } else {
                &mut cab.t_dense_r
            };
            for v in td.iter_mut() {
                *v *= inv_g0;
            }
            for b in &mut cab.l_modal {
                if ch == 0 {
                    b.w_lp_l *= inv_g0;
                    b.w_bp_l *= inv_g0;
                } else {
                    b.w_lp_r *= inv_g0;
                    b.w_bp_r *= inv_g0;
                }
            }
        } else {
            out_g0[ch] = 0.0;
            let td = if ch == 0 {
                &mut cab.t_dense_l
            } else {
                &mut cab.t_dense_r
            };
            td.fill(0.0);
            for b in &mut cab.l_modal {
                if ch == 0 {
                    b.w_lp_l = 0.0;
                    b.w_bp_l = 0.0;
                } else {
                    b.w_lp_r = 0.0;
                    b.w_bp_r = 0.0;
                }
            }
            for tap in er_taps.iter_mut() {
                if ch == 0 {
                    tap.gain_l = 0.0;
                } else {
                    tap.gain_r = 0.0;
                }
            }
        }
    }
    cab.g0_lr = out_g0;
    (out_g0, true)
}

fn zero_node2_weights(cab: &mut CabModalDenseFit, er_taps: &mut Vec<SparseErTapF64>) {
    cab.g0_lr = [0.0, 0.0];
    cab.t_dense_l.fill(0.0);
    cab.t_dense_r.fill(0.0);
    for b in &mut cab.l_modal {
        b.w_lp_l = 0.0;
        b.w_lp_r = 0.0;
        b.w_bp_l = 0.0;
        b.w_bp_r = 0.0;
    }
    er_taps.clear();
}

/// Evaluates complex/LTAS/peak ERB fit metrics for an unnormalized `[g_0, T_dense_raw, L_modal_raw]`
/// cabinet cascaded with `(1 + T_sparse_ER)`.
#[allow(clippy::too_many_arguments)]
pub(super) fn complex_fit_metrics_raw(
    g0_lr: [f64; 2],
    td_l: &[f64],
    td_r: &[f64],
    l_modal: &[LModalBiquadF64],
    er_taps: &[SparseErTapF64],
    freqs_hz: &[f64],
    target_l: &[[f64; 2]],
    target_r: &[[f64; 2]],
    weights: &[f64],
    sr: f64,
) -> (f64, f64, f64) {
    let n = freqs_hz.len();
    let (cab_l, cab_r) = eval_cab_only(g0_lr, td_l, td_r, l_modal, freqs_hz, sr);
    let (er_l, er_r) = eval_sparse_er_at_freqs(er_taps, freqs_hz, sr);
    let mut hat_l = vec![[0.0_f64; 2]; n];
    let mut hat_r = vec![[0.0_f64; 2]; n];
    for i in 0..n {
        let p_lr = 1.0 + er_l[i][0];
        let p_li = er_l[i][1];
        hat_l[i] = [
            cab_l[i][0] * p_lr - cab_l[i][1] * p_li,
            cab_l[i][0] * p_li + cab_l[i][1] * p_lr,
        ];
        let p_rr = 1.0 + er_r[i][0];
        let p_ri = er_r[i][1];
        hat_r[i] = [
            cab_r[i][0] * p_rr - cab_r[i][1] * p_ri,
            cab_r[i][0] * p_ri + cab_r[i][1] * p_rr,
        ];
    }
    complex_fit_metrics_from_hat(&hat_l, &hat_r, target_l, target_r, weights)
}

/// Evaluates complex/LTAS/peak ERB fit metrics for a factored `g_0 * (1 + T_dense + L_modal) * (1 + T_er)` cascade.
#[allow(clippy::too_many_arguments)]
pub(super) fn complex_fit_metrics(
    g0_lr: [f64; 2],
    td_l: &[f64],
    td_r: &[f64],
    l_modal: &[LModalBiquadF64],
    er_taps: &[SparseErTapF64],
    freqs_hz: &[f64],
    target_l: &[[f64; 2]],
    target_r: &[[f64; 2]],
    weights: &[f64],
    sr: f64,
) -> (f64, f64, f64) {
    let (hat_l, hat_r) =
        eval_acoustic_transfer_with_g0_at_bins(g0_lr, td_l, td_r, l_modal, er_taps, freqs_hz, sr);
    complex_fit_metrics_from_hat(&hat_l, &hat_r, target_l, target_r, weights)
}

fn complex_fit_metrics_from_hat(
    hat_l: &[[f64; 2]],
    hat_r: &[[f64; 2]],
    target_l: &[[f64; 2]],
    target_r: &[[f64; 2]],
    weights: &[f64],
) -> (f64, f64, f64) {
    let n = hat_l.len().min(target_l.len()).min(weights.len());
    let mut err_e = 0.0_f64;
    let mut ref_e = 0.0_f64;
    let mut max_mag_db = 0.0_f64;
    const NUM_LTAS_BANDS: usize = 36;
    let mut band_hat = [0.0_f64; NUM_LTAS_BANDS];
    let mut band_ref = [0.0_f64; NUM_LTAS_BANDS];
    for i in 0..n {
        let w = weights[i].max(1.0e-12);
        let dl_r = hat_l[i][0] - target_l[i][0];
        let dl_i = hat_l[i][1] - target_l[i][1];
        let dr_r = hat_r[i][0] - target_r[i][0];
        let dr_i = hat_r[i][1] - target_r[i][1];
        err_e += w * (dl_r * dl_r + dl_i * dl_i + dr_r * dr_r + dr_i * dr_i);
        let rl2 = target_l[i][0] * target_l[i][0] + target_l[i][1] * target_l[i][1];
        let rr2 = target_r[i][0] * target_r[i][0] + target_r[i][1] * target_r[i][1];
        let hl2 = hat_l[i][0] * hat_l[i][0] + hat_l[i][1] * hat_l[i][1];
        let hr2 = hat_r[i][0] * hat_r[i][0] + hat_r[i][1] * hat_r[i][1];
        ref_e += w * (rl2 + rr2);
        let b = (i * NUM_LTAS_BANDS) / n.max(1);
        band_hat[b.min(NUM_LTAS_BANDS - 1)] += w * (hl2 + hr2);
        band_ref[b.min(NUM_LTAS_BANDS - 1)] += w * (rl2 + rr2);
        if rl2 > 1.0e-6 {
            let db = (10.0 * (hl2.max(1.0e-12) / rl2).log10()).abs();
            max_mag_db = max_mag_db.max(db);
        }
    }
    let mut ltas_max_db = 0.0_f64;
    for b in 0..NUM_LTAS_BANDS {
        if band_ref[b] > 1.0e-12 {
            let db = (10.0 * (band_hat[b].max(1.0e-18) / band_ref[b]).log10()).abs();
            ltas_max_db = ltas_max_db.max(db);
        }
    }
    let ratio = err_e / ref_e.max(1.0e-24);
    (10.0 * ratio.max(1.0e-18).log10(), ltas_max_db, max_mag_db)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::solver::vector_fit::{
        ErbSpectrum2048, ErbVectorFitConfig, NUM_ERB_VF_BINS, build_erb_frequency_grid,
        fit_acoustic_erb_vector_fit,
    };

    #[test]
    fn test_algebraic_g0_factorization_sub_unity_negative_and_zero_direct_tap() {
        let sr = 48_000.0;
        let freqs = build_erb_frequency_grid(sr, NUM_ERB_VF_BINS);
        let weights = vec![1.0_f64; freqs.len()];

        // 1. Sub-unity stereo cabinet (g_0_L = 0.20, g_0_R = -0.35) clears < -50 dB.
        let td_l = [0.22, -0.14, 0.08, -0.04];
        let td_r = [0.18, -0.11, 0.06, -0.03];
        let lm = [
            LModalBiquadF64 {
                log2_fc_hz: 180.0_f64.log2(),
                k: 0.35,
                b_gamma: 1.0,
                w_lp_l: 0.32,
                w_lp_r: 0.28,
                w_bp_l: -0.18,
                w_bp_r: -0.15,
                ..LModalBiquadF64::default()
            },
            LModalBiquadF64 {
                log2_fc_hz: 1_250.0_f64.log2(),
                k: 0.42,
                b_gamma: 1.0,
                w_lp_l: -0.24,
                w_lp_r: -0.20,
                w_bp_l: 0.21,
                w_bp_r: 0.19,
                ..LModalBiquadF64::default()
            },
        ];
        let (hl, hr) = eval_acoustic_transfer_with_g0_at_bins(
            [0.20, -0.35],
            &td_l,
            &td_r,
            &lm,
            &[],
            &freqs,
            sr,
        );
        let spec_sub = ErbSpectrum2048 {
            sample_rate_hz: sr,
            freqs_hz: freqs.clone(),
            h_l: hl,
            h_r: hr,
            weights: weights.clone(),
            ir_l: Vec::new(),
            ir_r: Vec::new(),
        };
        let fit_sub = fit_acoustic_erb_vector_fit(
            &spec_sub,
            &ErbVectorFitConfig {
                num_l_modal: 8,
                num_t_dense: 32,
                max_sparse_er: 0,
                ..ErbVectorFitConfig::default()
            },
        )
        .unwrap();
        assert!(fit_sub.g0_factorizable);
        assert!(
            (fit_sub.g0_lr[0] - 0.20).abs() < 5.0e-3,
            "g0_l={}",
            fit_sub.g0_lr[0]
        );
        assert!(
            (fit_sub.g0_lr[1] + 0.35).abs() < 5.0e-3,
            "g0_r={}",
            fit_sub.g0_lr[1]
        );
        assert!(
            fit_sub.complex_fit_err_db <= -50.0,
            "sub-unity cabinet complex err {:.2} dB > -50 dB",
            fit_sub.complex_fit_err_db
        );

        // 2. Zero-direct-tap steep brickwall bandpass (8-pole 450 Hz HP + 8-pole 800 Hz LP):
        //    g_0 vanishes (~3e-8), so g0_factorizable MUST be false with zeroed Node 2 weights!
        let r_hp = (-core::f64::consts::TAU * 450.0 / sr).exp();
        let r_lp = (-core::f64::consts::TAU * 800.0 / sr).exp();
        let mut h_bp = vec![[0.0_f64; 2]; freqs.len()];
        for (i, &f) in freqs.iter().enumerate() {
            let w = core::f64::consts::TAU * f / sr;
            let (sw, cw) = w.sin_cos();
            // 1-pole HP: r_hp * (1 - z^-1) / (1 - r_hp * z^-1)
            let d_hp = [1.0 - r_hp * cw, r_hp * sw];
            let n_hp = [r_hp * (1.0 - cw), r_hp * sw];
            let inv_dhp = 1.0 / (d_hp[0] * d_hp[0] + d_hp[1] * d_hp[1]);
            let hp1 = [
                (n_hp[0] * d_hp[0] + n_hp[1] * d_hp[1]) * inv_dhp,
                (n_hp[1] * d_hp[0] - n_hp[0] * d_hp[1]) * inv_dhp,
            ];
            // 1-pole LP: (1 - r_lp) / (1 - r_lp * z^-1)
            let d_lp = [1.0 - r_lp * cw, r_lp * sw];
            let inv_dlp = (1.0 - r_lp) / (d_lp[0] * d_lp[0] + d_lp[1] * d_lp[1]);
            let lp1 = [d_lp[0] * inv_dlp, -d_lp[1] * inv_dlp];
            // Combine (hp1 * lp1)^8 * 3.5
            let p1 = [
                hp1[0] * lp1[0] - hp1[1] * lp1[1],
                hp1[0] * lp1[1] + hp1[1] * lp1[0],
            ];
            let mut acc = [3.5_f64, 0.0];
            for _ in 0..8 {
                acc = [
                    acc[0] * p1[0] - acc[1] * p1[1],
                    acc[0] * p1[1] + acc[1] * p1[0],
                ];
            }
            h_bp[i] = acc;
        }
        let spec_bp = ErbSpectrum2048 {
            sample_rate_hz: sr,
            freqs_hz: freqs.clone(),
            h_l: h_bp.clone(),
            h_r: h_bp,
            weights: weights.clone(),
            ir_l: Vec::new(),
            ir_r: Vec::new(),
        };
        let fit_bp = fit_acoustic_erb_vector_fit(
            &spec_bp,
            &ErbVectorFitConfig {
                num_l_modal: 8,
                num_t_dense: 32,
                max_sparse_er: 0,
                ..ErbVectorFitConfig::default()
            },
        )
        .unwrap();
        assert!(
            !fit_bp.g0_factorizable,
            "zero-direct-tap brickwall bandpass must route to Strip 0 SVF seeding (got g0={:?})",
            fit_bp.g0_lr
        );
        assert_eq!(fit_bp.g0_lr, [0.0, 0.0]);
        assert!(fit_bp.t_dense_l.iter().all(|&v| v == 0.0));

        // 3. Silent target cleanly returns non-factorizable zeroed result.
        let spec_zero = ErbSpectrum2048 {
            sample_rate_hz: sr,
            freqs_hz: freqs,
            h_l: vec![[0.0, 0.0]; NUM_ERB_VF_BINS],
            h_r: vec![[0.0, 0.0]; NUM_ERB_VF_BINS],
            weights,
            ir_l: Vec::new(),
            ir_r: Vec::new(),
        };
        let fit_zero =
            fit_acoustic_erb_vector_fit(&spec_zero, &ErbVectorFitConfig::default()).unwrap();
        assert!(!fit_zero.g0_factorizable);
        assert_eq!(fit_zero.g0_lr, [0.0, 0.0]);
    }
}
