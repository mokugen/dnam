//! Stereo `ro_pole_48k` 1-D sweep under ERB-whitened `G_ERB` residual scoring and per-tier RHS
//! extraction helpers for Pass-3 nested `VarPro` (`ref[train.pipeline.nested-varpro-schur]`).

use crate::control::clamp::{MAX_GAIN_6DB_LIN, evaluate_readout_spectral_magnitudes};
use crate::control::stability::MAX_RO_POLE_48K_F64;
use crate::wide_gram::uplo_u_index;

use super::super::model::SonaModelF64;
use super::erb_whitening::ErbWhiteningFilter;
use super::eval_hp_post_for_ro;
use super::features::{StereoFeatureSet, TIER_KAUTZ_CAPS, has_higher_tier_wet_op_t};
use super::spectral_refine::{
    LinearFirCheck, fir_nyquist_band_within_6db, solve_diag_ridge_uplo_u,
};

pub(super) struct SweepStereoResult {
    pub best_ro: f64,
    pub best_gram_l: Vec<f64>,
    pub best_rhs_l: Vec<f64>,
    pub best_hp_l: Vec<f32>,
    pub best_hp_w_l: Vec<f32>,
    pub best_gram_r: Vec<f64>,
    pub best_rhs_r: Vec<f64>,
    pub best_hp_r: Vec<f32>,
    pub best_hp_w_r: Vec<f32>,
}

pub(super) struct RoSweepInputs<'a> {
    pub model: &'a SonaModelF64,
    pub fset: &'a StereoFeatureSet,
    pub feats_w_l: &'a [f32],
    pub feats_w_r: &'a [f32],
    pub tgts_w_l: &'a [f32],
    pub tgts_w_r: &'a [f32],
    pub w_l: Option<&'a ErbWhiteningFilter>,
    pub w_r: Option<&'a ErbWhiteningFilter>,
    pub base_gram_l: &'a [f64],
    pub base_rhs_l: &'a [f64],
    pub base_gram_r: &'a [f64],
    pub base_rhs_r: &'a [f64],
    pub warmup: usize,
}

pub(super) fn patch_col1_gram_and_rhs(
    base_gram: &[f64],
    base_rhs: &[f64],
    feats_post: &[f32],
    tgts_post: &[f32],
    hp_post: &[f32],
    dim: usize,
) -> (Vec<f64>, Vec<f64>) {
    let m = tgts_post.len();
    let mut g = base_gram.to_vec();
    let mut r = base_rhs.to_vec();
    g[uplo_u_index(0, 1)] = hp_post
        .iter()
        .zip(&feats_post[0..m])
        .map(|(&h, &f)| f64::from(h) * f64::from(f))
        .sum();
    g[uplo_u_index(1, 1)] = hp_post
        .iter()
        .map(|&h| {
            let hf = f64::from(h);
            hf * hf
        })
        .sum();
    for c in 2..dim {
        let col_slice = &feats_post[c * m..(c + 1) * m];
        g[uplo_u_index(1, c)] = hp_post
            .iter()
            .zip(col_slice)
            .map(|(&h, &f)| f64::from(h) * f64::from(f))
            .sum();
    }
    r[1] = hp_post
        .iter()
        .zip(tgts_post)
        .map(|(&h, &y)| f64::from(h) * f64::from(y))
        .sum();
    (g, r)
}

#[inline]
fn eval_whitened_residual_sq(
    weights: &[f64],
    feats_w: &[f32],
    col1_w: &[f32],
    tgts_w: &[f32],
    dim: usize,
) -> f64 {
    const BLOCK: usize = 1024;
    let m = tgts_w.len();
    let mut sq = 0.0_f64;
    let mut pred = [0.0_f64; BLOCK];
    for t0 in (0..m).step_by(BLOCK) {
        let len = (m - t0).min(BLOCK);
        pred[..len].fill(0.0);
        for (c, &wc) in weights.iter().enumerate().take(dim) {
            if wc == 0.0 {
                continue;
            }
            let col = if c == 1 {
                &col1_w[t0..t0 + len]
            } else {
                &feats_w[c * m + t0..c * m + t0 + len]
            };
            for (dst, &fv) in pred[..len].iter_mut().zip(col) {
                *dst += wc * f64::from(fv);
            }
        }
        for (&tgt, &p) in tgts_w[t0..t0 + len].iter().zip(&pred[..len]) {
            let d = f64::from(tgt) - p;
            sq += d * d;
        }
    }
    sq
}

pub(super) fn sweep_ro_pole_48k_joint_stereo(inputs: &RoSweepInputs<'_>) -> SweepStereoResult {
    let model = inputs.model;
    let fset = inputs.fset;
    let dim = fset.dims[3];
    let m = inputs.tgts_w_l.len();
    let w = inputs.warmup;
    let candidates = [0.0, 0.5, 0.8, 0.92, 0.97, 0.992, MAX_RO_POLE_48K_F64];

    let mut best_ro = 0.0_f64;
    let mut best_err = f64::INFINITY;
    let mut err_zero = f64::INFINITY;
    let mut best_gram_l = inputs.base_gram_l.to_vec();
    let mut best_rhs_l = inputs.base_rhs_l.to_vec();
    let mut best_gram_r = inputs.base_gram_r.to_vec();
    let mut best_rhs_r = inputs.base_rhs_r.to_vec();
    let mut best_hp_l = vec![0.0_f32; m];
    let mut best_hp_w_l = vec![0.0_f32; m];
    let mut best_hp_r = vec![0.0_f32; m];
    let mut best_hp_w_r = vec![0.0_f32; m];

    for &ro in &candidates {
        let hp_l = eval_hp_post_for_ro(
            model,
            &fset.raw_l_col0,
            fset.raw_l_2x.as_deref(),
            ro,
            w,
            false,
            4,
        );
        let hp_r = eval_hp_post_for_ro(
            model,
            &fset.raw_r_col0,
            fset.raw_r_2x.as_deref(),
            ro,
            w,
            true,
            4,
        );
        let hp_w_l = match inputs.w_l {
            Some(wl_flt) => wl_flt
                .filter_col_f32(&hp_l)
                .unwrap_or_else(|_| hp_l.clone()),
            None => hp_l.clone(),
        };
        let hp_w_r = match inputs.w_r {
            Some(wr_flt) => wr_flt
                .filter_col_f32(&hp_r)
                .unwrap_or_else(|_| hp_r.clone()),
            None => hp_r.clone(),
        };
        let (gl, rl) = patch_col1_gram_and_rhs(
            inputs.base_gram_l,
            inputs.base_rhs_l,
            inputs.feats_w_l,
            inputs.tgts_w_l,
            &hp_w_l,
            dim,
        );
        let (gr, rr) = patch_col1_gram_and_rhs(
            inputs.base_gram_r,
            inputs.base_rhs_r,
            inputs.feats_w_r,
            inputs.tgts_w_r,
            &hp_w_r,
            dim,
        );
        let (Ok(wl), Ok(wr)) = (
            solve_diag_ridge_uplo_u(&gl, &rl, dim, 1.0e-5),
            solve_diag_ridge_uplo_u(&gr, &rr, dim, 1.0e-5),
        ) else {
            continue;
        };
        let mags_l =
            evaluate_readout_spectral_magnitudes(&[wl[0], wl[1]], ro, model.sample_rate_hz, 16);
        let mags_r =
            evaluate_readout_spectral_magnitudes(&[wr[0], wr[1]], ro, model.sample_rate_hz, 16);
        let fir_ok_l = fir_nyquist_band_within_6db(
            &wl,
            ro,
            model.sample_rate_hz,
            LinearFirCheck {
                tier_idx: 3,
                active_fir_taps: fset.active_fir_taps,
                pre_conv_u_gain: fset.pc_gain[0],
            },
        );
        let fir_ok_r = fir_nyquist_band_within_6db(
            &wr,
            ro,
            model.sample_rate_hz,
            LinearFirCheck {
                tier_idx: 3,
                active_fir_taps: fset.active_fir_taps,
                pre_conv_u_gain: fset.pc_gain[1],
            },
        );
        if mags_l.iter().chain(&mags_r).any(|&v| v > MAX_GAIN_6DB_LIN) || !fir_ok_l || !fir_ok_r {
            continue;
        }
        let err = eval_whitened_residual_sq(&wl, inputs.feats_w_l, &hp_w_l, inputs.tgts_w_l, dim)
            + eval_whitened_residual_sq(&wr, inputs.feats_w_r, &hp_w_r, inputs.tgts_w_r, dim);
        if ro == 0.0 {
            err_zero = err;
        }
        if (ro == 0.0 && err < best_err) || (ro > 0.0 && err < err_zero * 0.98 && err < best_err) {
            best_err = err;
            best_ro = ro;
            best_gram_l = gl;
            best_rhs_l = rl;
            best_hp_l = hp_l;
            best_hp_w_l = hp_w_l;
            best_gram_r = gr;
            best_rhs_r = rr;
            best_hp_r = hp_r;
            best_hp_w_r = hp_w_r;
        }
    }

    SweepStereoResult {
        best_ro,
        best_gram_l,
        best_rhs_l,
        best_hp_l,
        best_hp_w_l,
        best_gram_r,
        best_rhs_r,
        best_hp_r,
        best_hp_w_r,
    }
}

/// Computes per-tier RHS `feats^T y` vectors over post-warmup targets when `active_k` exceeds a
/// lower tier's Kautz pair cap (and higher `Op-T` quads are dormant); otherwise reuses the Ultra
/// RHS prefix (`ti == 0..3` with higher wet `Op-T` solve independently against tier features).
pub(super) fn build_per_tier_rhs(
    model: &SonaModelF64,
    feats_post: &[f32],
    fset: &StereoFeatureSet,
    tgts_tier: &[&[f32]; 4],
    ultra_rhs: &[f64],
    active_k: usize,
) -> [Vec<f64>; 4] {
    let m = fset.tgts_l_post.len();
    core::array::from_fn(|ti| {
        let dim_t = fset.dims[ti];
        if ti == 3 || (active_k <= TIER_KAUTZ_CAPS[ti] && !has_higher_tier_wet_op_t(model, ti)) {
            ultra_rhs[..dim_t].to_vec()
        } else {
            let tgts = tgts_tier[ti];
            (0..dim_t)
                .map(|c| {
                    let col = &feats_post[c * m..(c + 1) * m];
                    col.iter()
                        .zip(tgts)
                        .map(|(&fv, &tv)| f64::from(fv) * f64::from(tv))
                        .sum::<f64>()
                })
                .collect()
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_patch_col1_and_per_tier_rhs_and_ro_sweep() {
        let model = SonaModelF64::new(48_000.0);
        let n = 96_usize;
        let w = 16_usize;
        let m = n - w;
        let dim = 2 + 40 * 3;
        let raw_l: Vec<f64> = (0..n).map(|t| 0.25 * ((t as f64) * 0.23).sin()).collect();
        let raw_r: Vec<f64> = (0..n).map(|t| 0.25 * ((t as f64) * 0.17).cos()).collect();
        let mut feats_l = vec![0.0_f32; dim * m];
        let mut feats_r = vec![0.0_f32; dim * m];
        for (dst, &src) in feats_l[0..m].iter_mut().zip(&raw_l[w..n]) {
            *dst = src as f32;
        }
        for (dst, &src) in feats_r[0..m].iter_mut().zip(&raw_r[w..n]) {
            *dst = src as f32;
        }
        let tgts_l: Vec<f32> = feats_l[0..m].iter().map(|&v| 0.5 * v).collect();
        let tgts_r: Vec<f32> = feats_r[0..m].iter().map(|&v| 0.5 * v).collect();

        let base_g = vec![0.0_f64; crate::wide_gram::uplo_u_packed_len(dim)];
        let mut gl0 = base_g.clone();
        gl0[uplo_u_index(0, 0)] = feats_l[0..m].iter().map(|&v| f64::from(v * v)).sum();
        let mut gr0 = base_g;
        gr0[uplo_u_index(0, 0)] = feats_r[0..m].iter().map(|&v| f64::from(v * v)).sum();
        let mut rl0 = vec![0.0_f64; dim];
        rl0[0] = feats_l[0..m]
            .iter()
            .zip(&tgts_l)
            .map(|(&a, &b)| f64::from(a) * f64::from(b))
            .sum();
        let mut rr0 = vec![0.0_f64; dim];
        rr0[0] = feats_r[0..m]
            .iter()
            .zip(&tgts_r)
            .map(|(&a, &b)| f64::from(a) * f64::from(b))
            .sum();

        let fset = StereoFeatureSet {
            feats_l_post: feats_l.clone(),
            feats_r_post: feats_r.clone(),
            tgts_l_post: tgts_l.clone(),
            tgts_r_post: tgts_r.clone(),
            tier_tgts_l_prefix: [tgts_l.clone(), tgts_l.clone(), tgts_l.clone()],
            tier_tgts_r_prefix: [tgts_r.clone(), tgts_r.clone(), tgts_r.clone()],
            tier_opt_feats_post: [None, None, None],
            raw_l_col0: raw_l,
            raw_r_col0: raw_r,
            raw_l_2x: None,
            raw_r_2x: None,
            dims: [38, 62, 122, dim],
            active_fir_taps: 0,
            pc_gain: [0.0; 2],
        };
        let res = sweep_ro_pole_48k_joint_stereo(&RoSweepInputs {
            model: &model,
            fset: &fset,
            feats_w_l: &feats_l,
            feats_w_r: &feats_r,
            tgts_w_l: &tgts_l,
            tgts_w_r: &tgts_r,
            w_l: None,
            w_r: None,
            base_gram_l: &gl0,
            base_rhs_l: &rl0,
            base_gram_r: &gr0,
            base_rhs_r: &rr0,
            warmup: w,
        });
        assert_eq!(res.best_ro, 0.0);

        let tl_refs: [&[f32]; 4] = [
            fset.tier_tgts_l(0),
            fset.tier_tgts_l(1),
            fset.tier_tgts_l(2),
            fset.tier_tgts_l(3),
        ];
        let rhs_all = build_per_tier_rhs(&model, &feats_l, &fset, &tl_refs, &rl0, 40);
        assert_eq!(rhs_all[0].len(), 38);
        assert_eq!(rhs_all[3].len(), dim);

        // Even at ro == 0.0, a candidate exceeding MAX_GAIN_6DB_LIN (gain = 2.5) must be rejected
        // by the +6 dB guard rather than winning as err_zero.
        let hot_tgts_l: Vec<f32> = fset.feats_l_post[0..m].iter().map(|&v| 2.5 * v).collect();
        let hot_tgts_r: Vec<f32> = fset.feats_r_post[0..m].iter().map(|&v| 2.5 * v).collect();
        let mut hot_gl0 = gl0.clone();
        hot_gl0[uplo_u_index(1, 1)] = 123.0;
        let mut hot_rl0 = vec![0.0_f64; dim];
        hot_rl0[0] = 2.5 * rl0[0] / 0.5;
        hot_rl0[1] = 456.0;
        let mut hot_rr0 = vec![0.0_f64; dim];
        hot_rr0[0] = 2.5 * rr0[0] / 0.5;
        let res_hot = sweep_ro_pole_48k_joint_stereo(&RoSweepInputs {
            model: &model,
            fset: &fset,
            feats_w_l: &fset.feats_l_post,
            feats_w_r: &fset.feats_r_post,
            tgts_w_l: &hot_tgts_l,
            tgts_w_r: &hot_tgts_r,
            w_l: None,
            w_r: None,
            base_gram_l: &hot_gl0,
            base_rhs_l: &hot_rl0,
            base_gram_r: &gr0,
            base_rhs_r: &hot_rr0,
            warmup: w,
        });
        assert_eq!(res_hot.best_ro, 0.0);
        assert_eq!(res_hot.best_gram_l[uplo_u_index(1, 1)], 123.0);
        assert_eq!(res_hot.best_rhs_l[1], 456.0);
    }
}
