//! Cross-stem common LTI transfer invariance (`{ReferencePivot} U K_anchor`, `P >= 1`) and
//! telescoping pre-clip log-magnitude fusion for [`super::factorize_wiener_hammerstein_spectra`]
//! (`ADR-0030`, `REQ-1.6`, `REQ-1.9`, `ref[train.pipeline.physics-probe]`).

use crate::solver::vector_fit::erb_grid::ErbSpectrum2048;

use super::{
    MAX_LN_PRE_GAIN, MIN_LN_PRE_GAIN, UNEXC_SMOOTH_SIGMA_ERB, complex_ln_mag,
    interp_scalar_by_freq, median_in_place, normalize_passband_upper_quantile_with_offset,
    smooth_erb_curve,
};

/// Wide ERB moving-baseline bandwidth (`5.5` ERB, `~1.5` octaves) used to detect localized
/// movable/closable EQ notches across `{ReferencePivot} U K_anchor` without altering broad tilt shelves.
const CROSS_STEM_DIP_BASELINE_SIGMA_ERB: f64 = 5.5;

pub(super) fn extract_cross_stem_common_ln_mag(
    freqs_hz: &[f64],
    erbs: &[f64],
    ell_star: &[f64],
    anchors: &[ErbSpectrum2048],
    right_ch: bool,
) -> (Vec<f64>, f64) {
    let m = freqs_hz.len();
    if anchors.is_empty() {
        return (ell_star.to_vec(), 0.0);
    }
    let mut aligned_stems: Vec<Vec<f64>> = Vec::with_capacity(1 + anchors.len());
    aligned_stems.push(ell_star.to_vec());

    for anc in anchors {
        let na = anc.freqs_hz.len().min(anc.h_l.len()).min(anc.h_r.len());
        if na < 16 {
            continue;
        }
        let src_h = if right_ch {
            &anc.h_r[..na]
        } else {
            &anc.h_l[..na]
        };
        let src_ln: Vec<f64> = src_h.iter().map(|&c| complex_ln_mag(c)).collect();
        let mut interp: Vec<f64> = freqs_hz
            .iter()
            .map(|&f| interp_scalar_by_freq(&anc.freqs_hz[..na], &src_ln, f))
            .collect();

        let mut diffs = Vec::new();
        for i in 0..m {
            if (150.0..=3_500.0).contains(&freqs_hz[i]) {
                diffs.push(interp[i] - ell_star[i]);
            }
        }
        let delta_g = median_in_place(&mut diffs);
        for v in &mut interp {
            *v -= delta_g;
        }
        aligned_stems.push(interp);
    }

    if aligned_stems.len() < 2 {
        return (ell_star.to_vec(), 0.0);
    }

    let s_cnt = aligned_stems.len();
    let mut ell_med = vec![0.0_f64; m];
    let mut ell_max = vec![0.0_f64; m];
    let mut spread_ln = vec![0.0_f64; m];
    let mut col = Vec::with_capacity(s_cnt);
    for i in 0..m {
        col.clear();
        for st in &aligned_stems {
            col.push(st[i]);
        }
        col.sort_by(f64::total_cmp);
        ell_med[i] = if s_cnt % 2 == 1 {
            col[s_cnt / 2]
        } else {
            0.5 * (col[s_cnt / 2 - 1] + col[s_cnt / 2])
        };
        ell_max[i] = col[s_cnt - 1];
        spread_ln[i] = col[s_cnt - 1] - col[0];
    }

    let wide_base = smooth_erb_curve(erbs, &ell_med, CROSS_STEM_DIP_BASELINE_SIGMA_ERB);
    let mut ell_common = Vec::with_capacity(m);
    for i in 0..m {
        let dip = (wide_base[i] - ell_med[i]).max(0.0);
        let heal = dip.min((ell_max[i] - ell_med[i]).max(0.0));
        ell_common.push(ell_med[i] + heal);
    }

    let knob_diff_raw: Vec<f64> = (0..m).map(|i| ell_star[i] - ell_common[i]).collect();
    let knob_diff_sm = smooth_erb_curve(erbs, &knob_diff_raw, 0.12);
    let clean_common: Vec<f64> = (0..m).map(|i| ell_star[i] - knob_diff_sm[i]).collect();

    let smooth_spread = smooth_erb_curve(erbs, &spread_ln, 0.85);
    let max_spread_ln = smooth_spread
        .iter()
        .enumerate()
        .filter(|&(i, _)| (40.0..=16_000.0).contains(&freqs_hz[i]))
        .map(|(_, &v)| v)
        .fold(0.0_f64, f64::max);
    (
        clean_common,
        max_spread_ln * (20.0 / core::f64::consts::LN_10),
    )
}

pub(super) fn fuse_and_normalize_pre_ln_mag(
    freqs_hz: &[f64],
    erbs: &[f64],
    ell_bla: &[f64],
    ell_common: &[f64],
    ln_pre_unexc: &[f64],
    alpha_unexc: f64,
    has_anchors: bool,
) -> Vec<f64> {
    let m = freqs_hz.len();
    let a = alpha_unexc.clamp(0.0, 1.0);
    let mut out = if !has_anchors {
        let scaled: Vec<f64> = ln_pre_unexc.iter().map(|&v| a * v).collect();
        if a > 0.0 {
            smooth_erb_curve(erbs, &scaled, 0.20)
        } else {
            scaled
        }
    } else {
        let knob_diff: Vec<f64> = (0..m).map(|i| ell_bla[i] - ell_common[i]).collect();
        if a > 0.0 {
            let fixed_res: Vec<f64> = (0..m).map(|i| ln_pre_unexc[i] - knob_diff[i]).collect();
            let fixed_sm = smooth_erb_curve(erbs, &fixed_res, UNEXC_SMOOTH_SIGMA_ERB);
            (0..m).map(|i| knob_diff[i] + a * fixed_sm[i]).collect()
        } else {
            knob_diff
        }
    };
    let _ = normalize_passband_upper_quantile_with_offset(freqs_hz, &mut out);
    for v in &mut out {
        *v = v.clamp(MIN_LN_PRE_GAIN, MAX_LN_PRE_GAIN);
    }
    out
}

#[cfg(test)]
mod tests {
    use core::f64::consts::PI;

    use crate::solver::vector_fit::erb_grid::build_erb_frequency_grid;
    use crate::solver::vector_fit::wh_split::tests::eval_4x12_cab_complex;
    use crate::solver::vector_fit::wh_split::{
        WienerHammersteinSplitInput, cdiv_reg, factorize_wiener_hammerstein_spectra,
    };

    use super::*;

    #[test]
    fn test_cross_stem_common_invariance_keeps_movable_fmv_and_tilt_eq_out_of_post_modal() {
        let sr = 48_000.0;
        let freqs = build_erb_frequency_grid(sr, 512);
        let notch_biquad = |f_hz: f64, fc: f64, depth_lin: f64| -> [f64; 2] {
            let k = 0.80;
            let g = (PI * fc / sr).tan();
            let g2 = g * g;
            let s_im = (PI * f_hz / sr).tan();
            let den = [g2 - s_im * s_im, k * g * s_im];
            let bp = cdiv_reg([0.0, g * s_im], den);
            [
                1.0 - (1.0 - depth_lin) * k * bp[0],
                -(1.0 - depth_lin) * k * bp[1],
            ]
        };
        let cmul =
            |a: [f64; 2], b: [f64; 2]| [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]];
        let mk_stem = |fc_notch: f64, depth_lin: f64| -> ErbSpectrum2048 {
            let h: Vec<[f64; 2]> = freqs
                .iter()
                .map(|&f| {
                    cmul(
                        notch_biquad(f, fc_notch, depth_lin),
                        eval_4x12_cab_complex(f, sr),
                    )
                })
                .collect();
            ErbSpectrum2048 {
                sample_rate_hz: sr,
                freqs_hz: freqs.clone(),
                h_l: h.clone(),
                h_r: h,
                weights: vec![1.0; freqs.len()],
                ir_l: Vec::new(),
                ir_r: Vec::new(),
            }
        };

        let star = mk_stem(680.0, 0.20);
        let anc_mid_up = mk_stem(680.0, 0.90);
        let anc_shifted = mk_stem(450.0, 0.15);
        let anchors = [anc_mid_up, anc_shifted];

        let split = factorize_wiener_hammerstein_spectra(&WienerHammersteinSplitInput {
            star_bla_spec: &star,
            aligned_audio: None,
            bla_framing: None,
            anchor_bla_spectra: &anchors,
        })
        .unwrap();
        assert!(split.split_active);
        assert!(split.cross_stem_spread_db > 10.0);

        let i_680 = freqs.partition_point(|&f| f < 680.0);
        let cab_680_db = 20.0 * complex_ln_mag(eval_4x12_cab_complex(freqs[i_680], sr))
            / core::f64::consts::LN_10;
        let post_680_db =
            20.0 * complex_ln_mag(split.post_spec.h_l[i_680]) / core::f64::consts::LN_10;
        let star_680_db = 20.0 * complex_ln_mag(star.h_l[i_680]) / core::f64::consts::LN_10;
        assert!(
            (post_680_db - cab_680_db).abs() < 2.0 && post_680_db > star_680_db + 10.0,
            "expected cross-stem post_spec at 680 Hz ({post_680_db:.2} dB) to match true 4x12 cab ({cab_680_db:.2} dB) without ReferencePivot's -14 dB FMV notch ({star_680_db:.2} dB)"
        );
    }
}
