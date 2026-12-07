//! Zero-fallback prefix synchronization and `F32 -> fp16` delta-band parity helpers for
//! Pass-5 monotone tier enforcement (`ref[train.pipeline.host-parity-and-export]`).

use dnam_kernels::{f32_to_fp16, fp16_to_f32};

use super::super::super::model::{InterBlockTileF64, SonaModelF64, TierReadoutPrefixF64};
use super::super::pack::{resolve_prefix_override_flags, sanitize_clamp_f32};

#[inline]
fn snap_scalar_fp16(val: &mut f64, lo: f32, hi: f32) {
    let clamped = if val.is_finite() {
        (*val as f32).clamp(lo, hi)
    } else {
        0.0
    };
    *val = f64::from(fp16_to_f32(f32_to_fp16(clamped)));
}

fn snap_slice_fp16(vals: &mut [f64], lo: f32, hi: f32) {
    for v in vals {
        snap_scalar_fp16(v, lo, hi);
    }
}

/// Returns whether `.dnam-bin` serialization activates `SONA_META_CONVOLVER_PREFIX_OVERRIDES`,
/// matching `pack::encode_model_to_dnam_bin`.
pub(in crate::solver::pass5_emit) fn has_prefix_overrides(model: &SonaModelF64) -> bool {
    resolve_prefix_override_flags(model).0
}

fn copy_prefix_from_model(model: &SonaModelF64) -> TierReadoutPrefixF64 {
    TierReadoutPrefixF64 {
        pre_conv_u_gain: model.pre_conv_u_gain,
        pre_conv_hp_gain: model.pre_conv_hp_gain,
        direct_s2_u_gain: model.direct_s2_u_gain,
        direct_s2_hp_gain: model.direct_s2_hp_gain,
        w_ro: model.w_ro,
        fir_l: model.fir_l,
        fir_r: model.fir_r,
        kautz_b_gamma: core::array::from_fn(|k| model.kautz[k].b_gamma),
        kautz_c_re_l: core::array::from_fn(|k| model.kautz[k].c_re_l),
        kautz_c_im_l: core::array::from_fn(|k| model.kautz[k].c_im_l),
        kautz_c_re_r: core::array::from_fn(|k| model.kautz[k].c_re_r),
        kautz_c_im_r: core::array::from_fn(|k| model.kautz[k].c_im_r),
    }
}

fn sync_fp16_fallback_band(
    cur_opt: Option<&mut TierReadoutPrefixF64>,
    fir_band: core::ops::Range<usize>,
    bg_band: core::ops::Range<usize>,
    c_band: core::ops::Range<usize>,
) {
    if let Some(cur) = cur_opt {
        snap_slice_fp16(&mut cur.fir_l[fir_band.clone()], -16.0, 16.0);
        snap_slice_fp16(&mut cur.fir_r[fir_band], -16.0, 16.0);
        for k in bg_band {
            let bg_orig = f64::from(sanitize_clamp_f32(cur.kautz_b_gamma[k], 0.0, 8.0, 0.0));
            cur.kautz_b_gamma[k] = bg_orig;
            snap_scalar_fp16(&mut cur.kautz_b_gamma[k], 0.0, 8.0);
            let bg_fp16 = cur.kautz_b_gamma[k];
            let scale = if bg_fp16 > 0.0 && bg_orig > 0.0 {
                bg_orig / bg_fp16
            } else {
                1.0
            };
            for c in [
                &mut cur.kautz_c_re_l[k],
                &mut cur.kautz_c_im_l[k],
                &mut cur.kautz_c_re_r[k],
                &mut cur.kautz_c_im_r[k],
            ] {
                let c_san = f64::from(sanitize_clamp_f32(*c, -8.0, 8.0, 0.0));
                *c = f64::from(sanitize_clamp_f32(c_san * scale, -8.0, 8.0, 0.0));
            }
        }
        snap_slice_fp16(&mut cur.kautz_c_re_l[c_band.clone()], -8.0, 8.0);
        snap_slice_fp16(&mut cur.kautz_c_im_l[c_band.clone()], -8.0, 8.0);
        snap_slice_fp16(&mut cur.kautz_c_re_r[c_band.clone()], -8.0, 8.0);
        snap_slice_fp16(&mut cur.kautz_c_im_r[c_band], -8.0, 8.0);
    }
}

pub(in crate::solver::pass5_emit) fn zero_tier_delta_weights(
    model: &mut SonaModelF64,
    tier_idx: usize,
) {
    model.prefix_override_needed[tier_idx] = model.prefix_override_needed[tier_idx - 1];
    let (lane_range, fir_range, kautz_range, tile_range) = match tier_idx {
        1 => (16..24, 32..48, 8..12, 5..13),
        2 => (24..32, 48..96, 12..24, 13..24),
        3 => (32..40, 96..128, 24..32, 24..37),
        _ => return,
    };
    for lane in &mut model.w_ro[lane_range.clone()] {
        *lane = [0.0; 12];
    }
    for k in fir_range.clone() {
        model.fir_l[k] = 0.0;
        model.fir_r[k] = 0.0;
    }
    for kz in &mut model.kautz[kautz_range.clone()] {
        kz.c_re_l = 0.0;
        kz.c_im_l = 0.0;
        kz.c_re_r = 0.0;
        kz.c_im_r = 0.0;
    }
    for tile in &mut model.tiles[tile_range] {
        *tile = InterBlockTileF64::default();
    }
    model.transport_quads[tier_idx].input_gains = [0.0; 4];
    model.transport_quads[tier_idx].wet_tap_l = [0.0; 4];
    model.transport_quads[tier_idx].wet_tap_r = [0.0; 4];
    model.tier_gain_trim[tier_idx] = model.tier_gain_trim[tier_idx - 1];

    let mut cur_opt = model.tier_overrides[tier_idx - 1].as_deref().cloned();
    if let Some(ref mut cur) = cur_opt {
        for lane in &mut cur.w_ro[lane_range] {
            *lane = [0.0; 12];
        }
        for k in fir_range {
            cur.fir_l[k] = 0.0;
            cur.fir_r[k] = 0.0;
        }
        for k in kautz_range {
            cur.kautz_c_re_l[k] = 0.0;
            cur.kautz_c_im_l[k] = 0.0;
            cur.kautz_c_re_r[k] = 0.0;
            cur.kautz_c_im_r[k] = 0.0;
        }
    } else {
        model.prefix_override_needed[tier_idx] = false;
    }
    model.tier_overrides[tier_idx] = cur_opt.map(Box::new);

    let (emit_prefix_overrides, _skip_full, skip_pro) = resolve_prefix_override_flags(model);
    if emit_prefix_overrides {
        let dst_opt = model.tier_overrides[tier_idx].as_deref_mut();
        match tier_idx {
            1 => {
                // `Full` inherits `Arena 0` `f32` prefix verbatim via `SKIP_FULL` (`0-ULP`).
            }
            2 if !skip_pro => {
                let mut dst = dst_opt;
                sync_fp16_fallback_band(dst.as_deref_mut(), 16..32, 0..8, 4..8);
                sync_fp16_fallback_band(dst, 32..48, 8..12, 8..12);
            }
            3 => {
                let mut dst = dst_opt;
                if skip_pro {
                    // `Pro` inherits `0..48` FIR & `0..12` Kautz `c` in `f32` via `SKIP_PRO`; only
                    // compensate `b_gamma[0..12]` `fp16` quantization into `F32` `c[0..12]`.
                    sync_fp16_fallback_band(dst.as_deref_mut(), 0..0, 0..12, 0..0);
                } else {
                    sync_fp16_fallback_band(dst.as_deref_mut(), 32..48, 0..12, 8..12);
                }
                sync_fp16_fallback_band(dst, 48..96, 12..24, 12..24);
            }
            _ => {}
        }
    }
}

/// When `SONA_META_CONVOLVER_PREFIX_OVERRIDES` is active and tier `tier_idx` (`2` = `Pro`,
/// `3` = `Ultra`) still regresses vs `tier_idx - 1` after `zero_tier_delta_weights` solely due to
/// `F32 -> fp16` precision loss across `tier_idx - 1`'s own delta band (`Full` `[32..48]` /
/// `[8..12]`; `Pro` `[48..96]` / `[12..24]`), snaps ONLY that delta band on `tier_overrides[tier_idx - 1]`
/// (never touching `Lite` `t == 0` or `model.fir_l`/`kautz`) and re-copies into tier `tier_idx`.
pub(in crate::solver::pass5_emit) fn snap_prev_tier_delta_fp16_band(
    model: &mut SonaModelF64,
    tier_idx: usize,
) -> bool {
    let (fir_band, kautz_band) = match tier_idx {
        2 => (32..48, 8..12),
        3 => (48..96, 12..24),
        _ => return false,
    };
    let (_, _, was_skip_pro) = resolve_prefix_override_flags(model);
    let prev_idx = tier_idx - 1;
    let mut prev_pfx = model.tier_overrides[prev_idx]
        .as_deref()
        .cloned()
        .unwrap_or_else(|| copy_prefix_from_model(model));
    sync_fp16_fallback_band(
        Some(&mut prev_pfx),
        fir_band,
        kautz_band.clone(),
        kautz_band,
    );
    model.tier_overrides[prev_idx] = Some(Box::new(prev_pfx));
    if !(tier_idx == 3 && was_skip_pro) {
        model.prefix_override_needed[prev_idx] = true;
    }
    if tier_idx < 3 && (tier_idx + 1..=3).any(|u| model.tier_overrides[u].is_none()) {
        super::super::monotone::isolate_tier_delta_zero_to_prev_prefix(model, tier_idx);
    } else {
        zero_tier_delta_weights(model, tier_idx);
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::solver::pass5_emit::Pass5EmitConfig;
    use crate::solver::pass5_emit::pack::encode_model_to_dnam_bin;
    use crate::solver::pass5_emit::unpack::decode_dnam_bin_to_model;

    #[test]
    fn test_zero_tier_delta_weights_syncs_tier1_and_tier2_fp16_bands() {
        let mut model = SonaModelF64::new(48_000.0);
        model.prefix_override_needed = [false, true, true, true];
        model.fir_l[20] = 1.234_567_89;
        model.kautz[2].c_re_l = -0.345_678_9;
        model.kautz[2].b_gamma = 0.214_305_15;
        model.kautz[5].c_re_l = 0.456_789_12;
        model.kautz[5].b_gamma = 0.789_123_45;
        let mut base = TierReadoutPrefixF64::default();
        base.fir_l[20] = 1.234_567_89;
        base.kautz_c_re_l[2] = -0.345_678_9;
        base.kautz_b_gamma[2] = 0.214_305_15;
        base.kautz_c_re_l[5] = 0.456_789_12;
        base.kautz_b_gamma[5] = 0.789_123_45;
        model.tier_overrides = [
            Some(Box::new(base.clone())),
            Some(Box::new(base.clone())),
            Some(Box::new(base.clone())),
            Some(Box::new(base)),
        ];
        zero_tier_delta_weights(&mut model, 1);
        assert!(!model.prefix_override_needed[1]);
        assert_eq!(resolve_prefix_override_flags(&model), (true, true, false));
        assert_eq!(model.fir_l[20], 1.234_567_89);
        let ov1 = model.tier_overrides[1].as_deref().unwrap();
        assert_eq!(ov1.fir_l[20], 1.234_567_89);
        assert_eq!(ov1.kautz_b_gamma[2], 0.214_305_15);
        assert_eq!(ov1.kautz_c_re_l[2], -0.345_678_9);

        // When Full uses `PrefixOverrideFull`, `t=2` fallback cannot skip and must sync `fp16`.
        let mut model2 = SonaModelF64::new(48_000.0);
        model2.prefix_override_needed = [false, true, false, true];
        let mut ov = TierReadoutPrefixF64::default();
        ov.fir_r[35] = -0.321_654_98;
        ov.kautz_b_gamma[9] = 1.111_222_33;
        model2.tier_overrides = [
            Some(Box::new(ov.clone())),
            Some(Box::new(ov.clone())),
            Some(Box::new(ov.clone())),
            Some(Box::new(ov)),
        ];
        zero_tier_delta_weights(&mut model2, 2);
        let snapped_bg = f64::from(fp16_to_f32(f32_to_fp16(1.111_222_33_f64 as f32)));
        assert_eq!(
            model2.tier_overrides[1].as_deref().unwrap().kautz_b_gamma[9],
            1.111_222_33
        );
        assert_eq!(
            model2.tier_overrides[2].as_deref().unwrap().kautz_b_gamma[9],
            snapped_bg
        );

        // When Full uses `SKIP_FULL`, `t=2` fallback preserves Full's `f32` prefix via `SKIP_PRO`.
        let mut model3 = SonaModelF64::new(48_000.0);
        model3.prefix_override_needed = [false, false, false, true];
        let mut ov_f32 = TierReadoutPrefixF64::default();
        ov_f32.fir_r[35] = -0.321_654_98;
        ov_f32.kautz_b_gamma[9] = 1.111_222_33;
        model3.tier_overrides = [
            Some(Box::new(ov_f32.clone())),
            Some(Box::new(ov_f32.clone())),
            Some(Box::new(ov_f32.clone())),
            Some(Box::new(ov_f32)),
        ];
        zero_tier_delta_weights(&mut model3, 2);
        assert_eq!(resolve_prefix_override_flags(&model3), (true, true, true));
        assert_eq!(
            model3.tier_overrides[2].as_deref().unwrap().kautz_b_gamma[9],
            1.111_222_33
        );
        assert_eq!(
            model3.tier_overrides[2].as_deref().unwrap().fir_r[35],
            -0.321_654_98
        );

        // Edge-clamping (`c = ±8.0` with `scale > 1.0`, non-finite `c`) & 0-ULP `.dnam-bin` roundtrip parity.
        let mut edge = TierReadoutPrefixF64::default();
        edge.kautz_b_gamma[0] = 0.214_40;
        edge.kautz_c_re_l[0] = 8.0;
        edge.kautz_c_im_l[0] = -8.0;
        edge.kautz_c_re_r[0] = f64::NAN;
        edge.kautz_c_im_r[0] = f64::INFINITY;
        edge.kautz_b_gamma[4] = 0.214_40;
        edge.kautz_c_re_l[4] = 8.0;
        edge.kautz_c_im_l[4] = f64::NEG_INFINITY;
        let mut edge_model = SonaModelF64::new(48_000.0);
        edge_model.prefix_override_needed = [false, true, false, true];
        edge_model.tier_overrides[1] = Some(Box::new(edge.clone()));
        edge_model.tier_overrides[2] = Some(Box::new(edge));
        let bin_edge = encode_model_to_dnam_bin(&edge_model, Pass5EmitConfig::default()).unwrap();
        let dec_edge = decode_dnam_bin_to_model(&bin_edge).unwrap();
        let dec_full = dec_edge.tier_overrides[1].as_deref().unwrap();
        let mut synced = edge_model.tier_overrides[1].as_deref().unwrap().clone();
        sync_fp16_fallback_band(Some(&mut synced), 16..32, 0..8, 4..8);
        assert_eq!(synced.kautz_b_gamma[0], dec_full.kautz_b_gamma[0]);
        assert!(synced.kautz_b_gamma[0] < 0.214_40);
        assert_eq!(synced.kautz_c_re_l[0], 8.0);
        assert_eq!(synced.kautz_c_im_l[0], -8.0);
        assert_eq!(synced.kautz_c_re_l[0], dec_full.kautz_c_re_l[0]);
        assert_eq!(synced.kautz_c_im_l[0], dec_full.kautz_c_im_l[0]);
        assert_eq!(synced.kautz_c_re_r[0], 0.0);
        assert_eq!(synced.kautz_c_im_r[0], 0.0);
        assert_eq!(synced.kautz_c_re_l[4], 8.0);
        assert_eq!(synced.kautz_c_re_l[4], dec_full.kautz_c_re_l[4]);
        assert_eq!(synced.kautz_c_im_l[4], 0.0);

        // `t=3` fallback under `SKIP_FULL | SKIP_PRO` preserves `ov2`'s `F32` `32..48`/`8..12`.
        let mut m4 = model3;
        for ti in 0..4 {
            let slot = m4.tier_overrides[ti].as_deref_mut().unwrap();
            slot.fir_l[10] = 0.25;
            slot.kautz_c_re_l[9] = 0.432_198_76;
            slot.kautz_b_gamma[10] = 1.0;
            slot.kautz_c_re_l[10] = 0.432_198_76;
            if ti >= 2 {
                slot.fir_r[35] = -0.321_654_98;
            }
        }
        zero_tier_delta_weights(&mut m4, 3);
        assert_eq!(resolve_prefix_override_flags(&m4), (true, true, true));
        let ov2_4 = m4.tier_overrides[2].as_deref().unwrap();
        let ov3_4 = m4.tier_overrides[3].as_deref().unwrap();
        assert_eq!(ov3_4.fir_r[35], ov2_4.fir_r[35]);
        assert_eq!(ov3_4.kautz_c_re_l[10], f64::from(0.432_198_76_f32));
        assert_ne!(
            ov3_4.kautz_c_re_l[9],
            f64::from(fp16_to_f32(f32_to_fp16(0.432_198_76)))
        );
        assert!(
            (ov3_4.kautz_b_gamma[9] * ov3_4.kautz_c_re_l[9]
                - ov2_4.kautz_b_gamma[9] * ov2_4.kautz_c_re_l[9])
                .abs()
                < 1.0e-7
        );
    }
}
