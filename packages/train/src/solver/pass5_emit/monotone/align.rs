//! Adjacent-tier wire-precision prefix alignment helpers (`Lite` `f32` alignment, `Full`
//! anchor alignment, and overlapping `fp16` delta-band snapping) for [`super`].

use core::ops::Range;

use dnam_kernels::{f32_to_fp16, fp16_to_f32};

use crate::error::TrainError;

use super::super::super::model::{SonaModelF64, TierReadoutPrefixF64};
use super::helpers::{
    MonotoneCheckAcc, TIER_FIR_TAPS, TIER_KAUTZ_COUNTS, TIER_LANE_COUNTS, commit_dirty_eval,
    has_nonzero_tier_tiles_or_transport, re_eval_dirty_tiers_no_reanchor,
    zero_tier_tiles_and_transport,
};
use super::uatt_check::pair_monotone_from_summaries;

#[inline]
fn snap_fp16_val(v: &mut f64, lo: f32, hi: f32) {
    let c = if v.is_finite() {
        (*v as f32).clamp(lo, hi)
    } else {
        0.0
    };
    *v = f64::from(fp16_to_f32(f32_to_fp16(c)));
}

pub(super) fn snap_wire_overlap_fp16(
    pfx: &mut TierReadoutPrefixF64,
    fir_band: Range<usize>,
    bg_band: Range<usize>,
    c_band: Range<usize>,
) {
    for k in fir_band {
        snap_fp16_val(&mut pfx.fir_l[k], -16.0, 16.0);
        snap_fp16_val(&mut pfx.fir_r[k], -16.0, 16.0);
    }
    for k in bg_band {
        snap_fp16_val(&mut pfx.kautz_b_gamma[k], 0.0, 8.0);
    }
    for k in c_band {
        snap_fp16_val(&mut pfx.kautz_c_re_l[k], -8.0, 8.0);
        snap_fp16_val(&mut pfx.kautz_c_im_l[k], -8.0, 8.0);
        snap_fp16_val(&mut pfx.kautz_c_re_r[k], -8.0, 8.0);
        snap_fp16_val(&mut pfx.kautz_c_im_r[k], -8.0, 8.0);
    }
}

/// When every upper tier (`1..=3`) falls back to `Lite`, aligns the shared `F32` convolver prefix
/// (`fir[..32]`, `kautz[..8]`) and restores unsnapped `ov0` copies on `tier_overrides[1..=3]`
/// (zeroed above `Lite`) so `SONA_META_CONVOLVER_PREFIX_OVERRIDES` clears cleanly and `Full..Ultra`
/// match `Lite` bit-for-bit without `fp16` quantization loss.
pub(super) fn align_all_upper_tiers_to_lite_f32_prefix(
    model: &mut SonaModelF64,
    ov0: &TierReadoutPrefixF64,
) {
    let lite_firs = TIER_FIR_TAPS[0];
    let lite_kautz = TIER_KAUTZ_COUNTS[0];
    model.fir_l[..lite_firs].copy_from_slice(&ov0.fir_l[..lite_firs]);
    model.fir_r[..lite_firs].copy_from_slice(&ov0.fir_r[..lite_firs]);
    for (k, kz) in model.kautz.iter_mut().enumerate().take(lite_kautz) {
        kz.b_gamma = ov0.kautz_b_gamma[k];
        kz.c_re_l = ov0.kautz_c_re_l[k];
        kz.c_im_l = ov0.kautz_c_im_l[k];
        kz.c_re_r = ov0.kautz_c_re_r[k];
        kz.c_im_r = ov0.kautz_c_im_r[k];
    }
    for (ti, slot) in model.tier_overrides.iter_mut().enumerate().skip(1) {
        let mut copy = ov0.clone();
        for lane in &mut copy.w_ro[TIER_LANE_COUNTS[ti]..] {
            *lane = [0.0; 12];
        }
        copy.fir_l[lite_firs..].fill(0.0);
        copy.fir_r[lite_firs..].fill(0.0);
        copy.kautz_c_re_l[lite_kautz..].fill(0.0);
        copy.kautz_c_im_l[lite_kautz..].fill(0.0);
        copy.kautz_c_re_r[lite_kautz..].fill(0.0);
        copy.kautz_c_im_r[lite_kautz..].fill(0.0);
        *slot = Some(Box::new(copy));
    }
}

/// Aligns `Pro` and `Ultra` (`2..=3`) cleanly onto `Full`'s `tier_overrides[1]` (`ov1`) when both
/// higher tiers fall back to `Full`, preserving `Lite` (`0`) and `Full` (`1`) intact without
/// collapsing `Full` down onto `Lite`.
pub(super) fn align_upper_tiers_to_full_prefix(
    model: &mut SonaModelF64,
    ov1: &TierReadoutPrefixF64,
) {
    let full_lanes = TIER_LANE_COUNTS[1];
    let full_firs = TIER_FIR_TAPS[1];
    let full_kautz = TIER_KAUTZ_COUNTS[1];
    for lane in &mut model.w_ro[full_lanes..] {
        *lane = [0.0; 12];
    }
    model.fir_l[..full_firs].copy_from_slice(&ov1.fir_l[..full_firs]);
    model.fir_r[..full_firs].copy_from_slice(&ov1.fir_r[..full_firs]);
    model.fir_l[full_firs..].fill(0.0);
    model.fir_r[full_firs..].fill(0.0);
    for (k, kz) in model.kautz.iter_mut().enumerate() {
        if k < full_kautz {
            kz.b_gamma = ov1.kautz_b_gamma[k];
            kz.c_re_l = ov1.kautz_c_re_l[k];
            kz.c_im_l = ov1.kautz_c_im_l[k];
            kz.c_re_r = ov1.kautz_c_re_r[k];
            kz.c_im_r = ov1.kautz_c_im_r[k];
        } else {
            kz.c_re_l = 0.0;
            kz.c_im_l = 0.0;
            kz.c_re_r = 0.0;
            kz.c_im_r = 0.0;
        }
    }
    zero_tier_tiles_and_transport(model, 2);
    zero_tier_tiles_and_transport(model, 3);

    for slot in model.tier_overrides.iter_mut().skip(2) {
        let mut copy = ov1.clone();
        for lane in &mut copy.w_ro[full_lanes..] {
            *lane = [0.0; 12];
        }
        copy.fir_l[full_firs..].fill(0.0);
        copy.fir_r[full_firs..].fill(0.0);
        copy.kautz_c_re_l[full_kautz..].fill(0.0);
        copy.kautz_c_im_l[full_kautz..].fill(0.0);
        copy.kautz_c_re_r[full_kautz..].fill(0.0);
        copy.kautz_c_im_r[full_kautz..].fill(0.0);
        *slot = Some(Box::new(copy));
    }
    let (emit_ov, skip_full, _) = super::super::pack::resolve_prefix_override_flags(model);
    if emit_ov && !skip_full {
        model.prefix_override_needed[1] = true;
        model.prefix_override_needed[2] = true;
        model.prefix_override_needed[3] = true;
        for slot in model.tier_overrides.iter_mut().skip(1).flatten() {
            snap_wire_overlap_fp16(slot, 16..48, 0..12, 4..12);
        }
    } else if skip_full {
        model.prefix_override_needed[2] = false;
        model.prefix_override_needed[3] = false;
    }
    let full_trim = model.tier_gain_trim[1];
    model.tier_gain_trim[2..].fill(full_trim);
}

/// When `t in 2..=3` still violates `pair_monotone[t]` or `uatt_ok[t]` after zero-fallback while
/// `SONA_META_CONVOLVER_PREFIX_OVERRIDES` is active, snaps only tier `t - 1`'s own wire-`F32`
/// delta band (`t == 2`: Full; `t == 3`: Pro) plus shared `fp16` overlap bands, re-evaluates
/// affected tiers, and commits iff `(t - 1, t)` reconcile without regressing upper tiers `u > t`.
pub(super) fn try_snap_prev_wire_f32_delta_band(
    model: &mut SonaModelF64,
    t: usize,
    acc: &mut MonotoneCheckAcc<'_>,
) -> Result<(), TrainError> {
    if !(t == 2 || t == 3) {
        return Ok(());
    }
    let (emit_ov, _skip_full, skip_pro) = super::super::pack::resolve_prefix_override_flags(model);
    if !emit_ov || (t == 2 && skip_pro) {
        return Ok(());
    }
    let use_isolate = t < 3
        && (model.tier_overrides[t - 1].is_none()
            || (t + 1..=3).any(|u| model.tier_overrides[u].is_none()));
    let cleared_shared_tiles_or_transport =
        !use_isolate && t < 3 && has_nonzero_tier_tiles_or_transport(model, t);
    let prev_model = model.clone();
    if !super::super::certify::snap_prev_tier_delta_fp16_band(model, t) {
        return Ok(());
    }
    if t == 2 {
        for slot in model.tier_overrides[1..=2].iter_mut().flatten() {
            snap_wire_overlap_fp16(slot, 16..48, 0..12, 4..12);
        }
    } else if t == 3 {
        for slot in model.tier_overrides[2..=3].iter_mut().flatten() {
            snap_wire_overlap_fp16(slot, 32..96, 0..24, 8..24);
        }
    }
    let mut retry_mask = (1_u8 << (t - 1)) | (1_u8 << t);
    for u in (t + 1)..=3 {
        if cleared_shared_tiles_or_transport || model.tier_overrides[u].is_none() {
            retry_mask |= 1_u8 << u;
        }
    }
    let res = re_eval_dirty_tiers_no_reanchor(model, acc.eval, &acc.state, retry_mask)?;
    let mut cand_sums = acc.uatt_sums.clone();
    if let (Some(chk), Some(sums)) = (acc.checkers, cand_sums.as_mut()) {
        for (ti, slot) in res.dirty_renders.iter().enumerate() {
            if let Some(render) = slot.as_ref() {
                sums[ti] = chk.evaluate_tier(ti, render)?;
            }
        }
    }
    let cand_uatt_ok = cand_sums
        .as_ref()
        .map_or([true; 4], pair_monotone_from_summaries);
    let prev_was_ok = acc.state.cert.pair_monotone[t - 1] && acc.uatt_ok[t - 1];
    let prev_still_ok = !prev_was_ok || (res.cert.pair_monotone[t - 1] && cand_uatt_ok[t - 1]);
    let upper_tiers_non_regressing = ((t + 1)..=3).all(|u| {
        let was_ok = acc.state.cert.pair_monotone[u] && acc.uatt_ok[u];
        !was_ok || (res.cert.pair_monotone[u] && cand_uatt_ok[u])
    });
    let accept =
        prev_still_ok && res.cert.pair_monotone[t] && cand_uatt_ok[t] && upper_tiers_non_regressing;
    if accept {
        acc.uatt_sums = cand_sums;
        acc.uatt_ok = cand_uatt_ok;
        commit_dirty_eval(&mut acc.state, res)?;
    } else {
        *model = prev_model;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::helpers::materialize_tier_overrides;
    use super::super::tests::{run_monotone_test, test_multitone_signal};
    use super::*;
    use crate::Pass5EmitConfig;

    #[test]
    fn test_monotone_preserves_unconverged_upper_tiers_and_aligns_pro_ultra_to_full() {
        let (n, sr) = (1_024_usize, 48_000.0_f64);
        let in_l = test_multitone_signal(n, sr);
        let in_r = in_l.clone();
        let cfg = Pass5EmitConfig {
            calibrate_lufs_trims: false,
            ..Pass5EmitConfig::default()
        };

        // Case 1: Lite is weak (`0.60x`), Full (`0.82x`), Pro (`0.96x`), Ultra (`1.00x + core[8]`)
        // improve monotonically while an unmodeled residual keeps all 4 tiers above strict
        // `UattThresholds` (`meets_floor == false` / rising normalized `UattScore` due to `tau_3 << tau_0`).
        // `monotone.rs` must compare raw domain metrics and NEVER collapse `Full..Ultra` onto `Lite`.
        let mut model_unconv = SonaModelF64::new(sr);
        model_unconv.active_fir_taps = 128;
        model_unconv.pre_conv_u_gain = [1.0, 1.0];
        model_unconv.direct_s2_u_gain = [1.00, 1.00];
        model_unconv.core_quads[8].svf_g = [4.0; 4];
        model_unconv.core_quads[8].svf_k = [0.707; 4];
        model_unconv.core_quads[8].adaa_drive = [2.0; 4];
        model_unconv.core_quads[8].tone_dir = [1.0; 4];
        model_unconv.core_quads[8].out_gain = [1.0; 4];
        model_unconv.w_ro[32][6] = 0.06;
        model_unconv.w_ro[32][7] = 0.06;
        materialize_tier_overrides(&mut model_unconv);
        if let Some(ref mut ov0) = model_unconv.tier_overrides[0] {
            ov0.direct_s2_u_gain = [0.60, 0.60];
        }
        if let Some(ref mut ov1) = model_unconv.tier_overrides[1] {
            ov1.direct_s2_u_gain = [0.82, 0.82];
        }
        if let Some(ref mut ov2) = model_unconv.tier_overrides[2] {
            ov2.direct_s2_u_gain = [0.96, 0.96];
        }

        let mut teacher = model_unconv.clone();
        let (_, tb, _) =
            super::super::helpers::re_eval(&mut teacher, &in_l, &in_r, &in_l, &in_r, 64, cfg)
                .unwrap();
        let tgt_l: Vec<f64> = (0..n)
            .map(|i| tb.renders[3].0[i] + 0.14 * (3.5 * in_l[i]).tanh())
            .collect();
        let tgt_r = tgt_l.clone();

        let cert_unconv =
            run_monotone_test(&mut model_unconv, &in_l, &in_r, &tgt_l, &tgt_r, cfg, None);
        assert!(cert_unconv.pair_monotone[1..].iter().all(|&m| m));
        assert!(
            !cert_unconv.tier_reports[3].meets_floor,
            "Ultra should stay unconverged in this test case"
        );
        assert!(
            cert_unconv.tier_reports[1].phase_lock_db
                < cert_unconv.tier_reports[0].phase_lock_db - 1.0,
            "Full improvement over Lite must be preserved: lite={:.2}, full={:.2}",
            cert_unconv.tier_reports[0].phase_lock_db,
            cert_unconv.tier_reports[1].phase_lock_db
        );
        assert!(
            cert_unconv.tier_reports[2].phase_lock_db
                < cert_unconv.tier_reports[1].phase_lock_db - 1.0,
            "Pro/Ultra improvement over Full must not be collapsed: full={:.2}, pro={:.2}",
            cert_unconv.tier_reports[1].phase_lock_db,
            cert_unconv.tier_reports[2].phase_lock_db
        );

        // Case 2: `Full` (`t = 1`, cleaner `0..32` prefix) improves clearly over `Lite`,
        // while `Pro` (`t = 2`) and `Ultra` (`t = 3`) inject a regression over `Full`.
        // Fallback must align `Pro/Ultra` bit-for-bit onto `Full` WITHOUT collapsing `Full` to `Lite`.
        let mut model_pro_bad = model_unconv;
        if let Some(ref mut ov1) = model_pro_bad.tier_overrides[1] {
            ov1.fir_l[10] = 0.0;
            ov1.fir_r[10] = 0.0;
            ov1.fir_l[36] = 0.02;
            ov1.fir_r[36] = 0.02;
        }
        if let Some(ref mut ov0) = model_pro_bad.tier_overrides[0] {
            ov0.fir_l[10] = -0.15;
            ov0.fir_r[10] = -0.15;
        }
        model_pro_bad.prefix_override_needed = [false, true, true, true];
        model_pro_bad.fir_l[60] = 1.25;
        model_pro_bad.fir_r[60] = 1.25;
        if let Some(ref mut ov2) = model_pro_bad.tier_overrides[2] {
            ov2.fir_l[60] = 1.25;
            ov2.fir_r[60] = 1.25;
        }
        if let Some(ref mut ov3) = model_pro_bad.tier_overrides[3] {
            ov3.fir_l[60] = 1.25;
            ov3.fir_r[60] = 1.25;
        }

        let cert_fixed =
            run_monotone_test(&mut model_pro_bad, &in_l, &in_r, &tgt_l, &tgt_r, cfg, None);
        assert!(cert_fixed.pair_monotone[1..].iter().all(|&m| m));
        assert!(
            cert_fixed.tier_reports[1].phase_lock_db
                < cert_fixed.tier_reports[0].phase_lock_db - 1.0,
            "Full must not collapse to Lite when Pro/Ultra regress: lite={:.2}, full={:.2}",
            cert_fixed.tier_reports[0].phase_lock_db,
            cert_fixed.tier_reports[1].phase_lock_db
        );
        for t in 2..=3 {
            assert!(
                (cert_fixed.tier_reports[t].phase_lock_db
                    - cert_fixed.tier_reports[1].phase_lock_db)
                    .abs()
                    <= 1.0e-4,
                "tier {t} must align to Full cleanly without fp16 drift: full={:.5}, tier={:.5}",
                cert_fixed.tier_reports[1].phase_lock_db,
                cert_fixed.tier_reports[t].phase_lock_db
            );
        }
    }
}
