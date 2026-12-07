//! `.dnam-bin` `PrefixOverride` `fp16` delta-band snapping helpers for `Matryoshka` tier views
//! (`ref[train.pipeline.backbone-trajectory-opt]`).

use dnam_kernels::{f32_to_fp16, fp16_to_f32};

use super::super::super::model::SonaModelF64;

/// Returns whether `.dnam-bin` serialization activates `SONA_META_CONVOLVER_PREFIX_OVERRIDES`,
/// matching `pass5_emit::pack::encode_model_to_dnam_bin`.
#[must_use]
pub(in crate::solver::pass2_opt) fn has_prefix_overrides(model: &SonaModelF64) -> bool {
    let lite_differs_from_model = model.tier_overrides[0].as_deref().is_some_and(|t0| {
        t0.fir_l[..32]
            .iter()
            .zip(model.fir_l[..32].iter())
            .any(|(a, b)| (a - b).abs() > 1.0e-7)
            || t0.fir_r[..32]
                .iter()
                .zip(model.fir_r[..32].iter())
                .any(|(a, b)| (a - b).abs() > 1.0e-7)
            || t0.kautz_b_gamma[..8]
                .iter()
                .zip(model.kautz.iter().take(8))
                .any(|(bg, k)| (*bg - k.b_gamma).abs() > 1.0e-7)
            || t0.kautz_c_re_l[..8]
                .iter()
                .zip(model.kautz.iter().take(8))
                .any(|(c, k)| (*c - k.c_re_l).abs() > 1.0e-7)
            || t0.kautz_c_im_l[..8]
                .iter()
                .zip(model.kautz.iter().take(8))
                .any(|(c, k)| (*c - k.c_im_l).abs() > 1.0e-7)
            || t0.kautz_c_re_r[..8]
                .iter()
                .zip(model.kautz.iter().take(8))
                .any(|(c, k)| (*c - k.c_re_r).abs() > 1.0e-7)
            || t0.kautz_c_im_r[..8]
                .iter()
                .zip(model.kautz.iter().take(8))
                .any(|(c, k)| (*c - k.c_im_r).abs() > 1.0e-7)
    });
    model.prefix_override_needed[1..].iter().any(|&v| v) || lite_differs_from_model
}

#[inline]
fn snap_fp16_band_wire(v: f64, lo: f32, hi: f32) -> f64 {
    let x = if v.is_finite() {
        (v as f32).clamp(lo, hi)
    } else {
        0.0
    };
    let snapped = fp16_to_f32(f32_to_fp16(if x == 0.0 { 0.0 } else { x }));
    f64::from(if snapped == 0.0 { 0.0 } else { snapped })
}

/// Snaps the `.dnam-bin` `PrefixOverride` `fp16` delta bands on a materialized tier view
/// right after `snap_model_fp16` when `SONA_META_CONVOLVER_PREFIX_OVERRIDES` is active
/// (`Full`: `fir[16..32]`, `b_gamma[0..8]`, `c[4..8]`; `Pro`: `fir[32..48]`, `b_gamma[0..12]`,
/// `c[8..12]`; `Ultra`: `fir[48..96]`, `b_gamma[0..24]`, `c[12..24]`), leaving `Lite` (`ti == 0`)
/// untouched (`F32` wire).
pub(in crate::solver::pass2_opt) fn snap_tier_override_wire_fp16_bands(
    tier_view: &mut SonaModelF64,
    ti: usize,
) {
    let (fir_range, bg_end, c_range) = match ti {
        1 => (16..32, 8, 4..8),
        2 => (32..48, 12, 8..12),
        3 => (48..96, 24, 12..24),
        _ => return,
    };
    for i in fir_range {
        tier_view.fir_l[i] = snap_fp16_band_wire(tier_view.fir_l[i], -16.0, 16.0);
        tier_view.fir_r[i] = snap_fp16_band_wire(tier_view.fir_r[i], -16.0, 16.0);
    }
    for m in 0..bg_end.min(tier_view.kautz.len()) {
        tier_view.kautz[m].b_gamma = snap_fp16_band_wire(tier_view.kautz[m].b_gamma, 0.0, 8.0);
    }
    for k in c_range {
        if k < tier_view.kautz.len() {
            tier_view.kautz[k].c_re_l = snap_fp16_band_wire(tier_view.kautz[k].c_re_l, -8.0, 8.0);
            tier_view.kautz[k].c_im_l = snap_fp16_band_wire(tier_view.kautz[k].c_im_l, -8.0, 8.0);
            tier_view.kautz[k].c_re_r = snap_fp16_band_wire(tier_view.kautz[k].c_re_r, -8.0, 8.0);
            tier_view.kautz[k].c_im_r = snap_fp16_band_wire(tier_view.kautz[k].c_im_r, -8.0, 8.0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::solver::model::snap_model_fp16;
    use crate::solver::pass2_opt::theta::{TIER_FIR_TAPS, TIER_KAUTZ};
    use crate::solver::pass2_opt::varpro_sync::materialize_tier_view;
    use crate::solver::pass5_emit::{
        Pass5EmitConfig, decode_dnam_bin_to_model, encode_model_to_dnam_bin,
    };

    #[test]
    fn test_snap_tier_override_wire_fp16_bands_matches_dnam_bin_roundtrip_and_skips_lite() {
        let mut model = SonaModelF64::new(48_000.0);
        model.active_fir_taps = 128;
        model.active_kautz_pairs = 32;
        model.prefix_override_needed = [false, true, true, true];
        for i in 0..128 {
            model.fir_l[i] = 0.123_456_7 * ((i as f64) + 1.0) * 0.01;
            model.fir_r[i] = -0.098_765_4 * ((i as f64) + 1.0) * 0.01;
        }
        for k in 0..32 {
            model.kautz[k].r_low = 0.85;
            model.kautz[k].theta = 0.1 + 0.05 * (k as f64);
            model.kautz[k].b_gamma = 0.314_159 + 0.01 * (k as f64);
            model.kautz[k].c_re_l = 0.271_828 + 0.003 * (k as f64);
            model.kautz[k].c_im_l = -0.141_592 - 0.002 * (k as f64);
            model.kautz[k].c_re_r = 0.173_205 + 0.004 * (k as f64);
            model.kautz[k].c_im_r = -0.223_606 - 0.001 * (k as f64);
        }
        assert!(has_prefix_overrides(&model));
        let mut lite_view = materialize_tier_view(&model, 0);
        snap_model_fp16(&mut lite_view);
        let lite_before = lite_view.clone();
        snap_tier_override_wire_fp16_bands(&mut lite_view, 0);
        assert_eq!(lite_view.fir_l, lite_before.fir_l);
        assert_eq!(lite_view.fir_r, lite_before.fir_r);
        assert_eq!(lite_view.kautz, lite_before.kautz);

        let wire_bytes = encode_model_to_dnam_bin(&model, Pass5EmitConfig::default()).unwrap();
        let decoded = decode_dnam_bin_to_model(&wire_bytes).unwrap();

        for ti in 1..=3_usize {
            let mut view = materialize_tier_view(&model, ti);
            snap_model_fp16(&mut view);
            snap_tier_override_wire_fp16_bands(&mut view, ti);
            let dec_pfx = decoded.tier_overrides[ti].as_ref().unwrap();
            let f_cap = TIER_FIR_TAPS[ti];
            let k_cap = TIER_KAUTZ[ti];
            assert_eq!(
                view.fir_l[..f_cap],
                dec_pfx.fir_l[..f_cap],
                "tier={ti} fir_l"
            );
            assert_eq!(
                view.fir_r[..f_cap],
                dec_pfx.fir_r[..f_cap],
                "tier={ti} fir_r"
            );
            for k in 0..k_cap {
                assert_eq!(
                    view.kautz[k].b_gamma, dec_pfx.kautz_b_gamma[k],
                    "tier={ti} k={k} b_gamma"
                );
                assert_eq!(
                    view.kautz[k].c_re_l, dec_pfx.kautz_c_re_l[k],
                    "tier={ti} k={k} c_re_l"
                );
                assert_eq!(
                    view.kautz[k].c_im_l, dec_pfx.kautz_c_im_l[k],
                    "tier={ti} k={k} c_im_l"
                );
                assert_eq!(
                    view.kautz[k].c_re_r, dec_pfx.kautz_c_re_r[k],
                    "tier={ti} k={k} c_re_r"
                );
                assert_eq!(
                    view.kautz[k].c_im_r, dec_pfx.kautz_c_im_r[k],
                    "tier={ti} k={k} c_im_r"
                );
            }
        }
    }
}
