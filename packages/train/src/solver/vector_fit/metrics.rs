//! Complex, `36`-ERB LTAS, and single-bin ERB fit metrics for Strip-Highway post-`S_3`
//! `[L_4 -> M_4 -> L_5]` + `[16..64]` `1x` `T` reflection Vector Fitting (`ADR-0030`,
//! `ref[dsp.op-m.kautz.pole-extraction]`).

use crate::solver::model::SparseErTapF64;

use super::eval_post_modal_and_refl_at_bins;
use super::kautz_map::CoupledModalBiquadF64;

/// Returns `true` when `(h_l, h_r)` carries non-negligible passband energy (`> 1e-9` RMS).
pub(super) fn spectrum_has_signal(h_l: &[[f64; 2]], h_r: &[[f64; 2]], weights: &[f64]) -> bool {
    let n = h_l.len().min(h_r.len()).min(weights.len());
    let mut w_sum = 0.0_f64;
    let mut e_l = 0.0_f64;
    let mut e_r = 0.0_f64;
    for i in 0..n {
        let w = weights[i].max(0.0);
        w_sum += w;
        e_l += w * (h_l[i][0] * h_l[i][0] + h_l[i][1] * h_l[i][1]);
        e_r += w * (h_r[i][0] * h_r[i][0] + h_r[i][1] * h_r[i][1]);
    }
    let inv_w = 1.0 / w_sum.max(1.0e-18);
    (e_l * inv_w).sqrt().max((e_r * inv_w).sqrt()) > 1.0e-9
}

/// Evaluates complex/LTAS/peak ERB fit metrics for `(g_0 + H_modal) * (1 + T_refl)`.
#[allow(clippy::too_many_arguments)]
pub(super) fn complex_fit_metrics(
    g0_lr: [f64; 2],
    biquads: &[CoupledModalBiquadF64],
    er_taps: &[SparseErTapF64],
    freqs_hz: &[f64],
    target_l: &[[f64; 2]],
    target_r: &[[f64; 2]],
    weights: &[f64],
    sample_rate_hz: f64,
    core_sr_hz: f64,
) -> (f64, f64, f64) {
    let (hat_l, hat_r) = eval_post_modal_and_refl_at_bins(
        g0_lr,
        biquads,
        er_taps,
        freqs_hz,
        sample_rate_hz,
        core_sr_hz,
    );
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
        let w = weights[i].max(0.0);
        if w == 0.0 {
            continue;
        }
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
