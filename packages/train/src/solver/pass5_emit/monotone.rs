//! Single-pass deterministic `alpha = 0.0` zero-fallback Pass-5 adjacent-tier monotone
//! fail-safe preserving lower tiers `0..t` (`Lite` immutable) and avoiding post-fallback LUFS
//! re-anchoring (`SPEC.md` §3.5, `ADR-0029` Pillar 4).

mod helpers;
mod uatt_check;

use crate::error::TrainError;

use super::super::model::{SonaModelF64, TierReadoutPrefixF64};
use super::certify::{
    has_prefix_overrides, snap_prev_tier_delta_fp16_band, zero_tier_delta_weights,
};
pub(super) use helpers::{MonotoneEvalCtx, MonotoneState, re_eval_with_ctx};
use helpers::{commit_dirty_eval, re_eval_dirty_tiers_no_reanchor};
use uatt_check::{TierUattSummaries, UattPairCheckers, pair_monotone_from_summaries};

/// When every upper tier (`1..=3`) falls back to `Lite`, aligns the shared `F32` convolver prefix
/// (`fir[..32]`, `kautz[..8]`) and restores unsnapped `ov0` copies on `tier_overrides[1..=3]`
/// (zeroed above `Lite`) so `SONA_META_CONVOLVER_PREFIX_OVERRIDES` clears cleanly and `Full..Ultra`
/// match `Lite` bit-for-bit without `fp16` quantization loss.
fn align_all_upper_tiers_to_lite_f32_prefix(model: &mut SonaModelF64, ov0: &TierReadoutPrefixF64) {
    model.fir_l[..32].copy_from_slice(&ov0.fir_l[..32]);
    model.fir_r[..32].copy_from_slice(&ov0.fir_r[..32]);
    for (k, kz) in model.kautz.iter_mut().enumerate().take(8) {
        kz.b_gamma = ov0.kautz_b_gamma[k];
        kz.c_re_l = ov0.kautz_c_re_l[k];
        kz.c_im_l = ov0.kautz_c_im_l[k];
        kz.c_re_r = ov0.kautz_c_re_r[k];
        kz.c_im_r = ov0.kautz_c_im_r[k];
    }
    for (ti, slot) in model.tier_overrides.iter_mut().enumerate().skip(1) {
        let mut copy = ov0.clone();
        let lane_start = match ti {
            1 => 16,
            2 => 24,
            _ => 32,
        };
        for lane in &mut copy.w_ro[lane_start..] {
            *lane = [0.0; 12];
        }
        copy.fir_l[32..].fill(0.0);
        copy.fir_r[32..].fill(0.0);
        copy.kautz_c_re_l[8..].fill(0.0);
        copy.kautz_c_im_l[8..].fill(0.0);
        copy.kautz_c_re_r[8..].fill(0.0);
        copy.kautz_c_im_r[8..].fill(0.0);
        *slot = Some(Box::new(copy));
    }
}

/// When `t in 2..=3` still violates `pair_monotone[t]` or `uatt_ok[t]` after
/// `zero_tier_delta_weights(model, t)` while `SONA_META_CONVOLVER_PREFIX_OVERRIDES` is active,
/// snaps only tier `t - 1`'s own wire-`F32` delta band (`t == 2`: `[32..48]` / `[8..12]`;
/// `t == 3`: `[48..96]` / `[12..24]`), re-evaluates `(t - 1, t)`, and commits iff both
/// `t - 1` and `t` satisfy pair monotonicity.
fn try_snap_prev_wire_f32_delta_band(
    model: &mut SonaModelF64,
    t: usize,
    eval: &MonotoneEvalCtx<'_>,
    checkers: Option<&UattPairCheckers>,
    state: &mut MonotoneState,
    uatt_sums: &mut Option<TierUattSummaries>,
    uatt_ok: &mut [bool; 4],
) -> Result<(), TrainError> {
    if !(t == 2 || t == 3) || !has_prefix_overrides(model) {
        return Ok(());
    }
    let prev_model = model.clone();
    if !snap_prev_tier_delta_fp16_band(model, t) {
        return Ok(());
    }
    let mut retry_mask = (1_u8 << (t - 1)) | (1_u8 << t);
    for u in (t + 1)..=3 {
        if model.tier_overrides[u].is_none() {
            retry_mask |= 1_u8 << u;
        }
    }
    let res = re_eval_dirty_tiers_no_reanchor(model, eval, state, retry_mask)?;
    let mut cand_sums = uatt_sums.clone();
    if let (Some(chk), Some(sums)) = (checkers, cand_sums.as_mut()) {
        for (ti, slot) in res.dirty_renders.iter().enumerate() {
            if let Some(render) = slot.as_ref() {
                sums[ti] = chk.evaluate_tier(ti, render)?;
            }
        }
    }
    let cand_uatt_ok = cand_sums
        .as_ref()
        .map_or([true; 4], pair_monotone_from_summaries);
    let accept = res.cert.pair_monotone[t - 1]
        && res.cert.pair_monotone[t]
        && cand_uatt_ok[t - 1]
        && cand_uatt_ok[t];
    if accept {
        *uatt_sums = cand_sums;
        *uatt_ok = cand_uatt_ok;
        commit_dirty_eval(state, res)?;
    } else {
        *model = prev_model;
    }
    Ok(())
}

/// Enforces adjacent-tier monotonicity across `(t - 1, t)` for `t in 1..=3` in strictly increasing
/// order via single-pass deterministic `alpha = 0.0` zero-fallback (`zero_tier_delta_weights`).
///
/// Lower tiers `0..t` (`Lite` included) remain strictly immutable, and `t == 3` (`Ultra`)
/// fallback copies `tier_gain_trim[2]` without re-anchoring `0..=2`.
pub(super) fn enforce_monotone_tiers_non_destructive(
    model: &mut SonaModelF64,
    eval: &MonotoneEvalCtx<'_>,
    mut state: MonotoneState,
) -> Result<MonotoneState, TrainError> {
    let checkers = UattPairCheckers::try_new(eval, model.sample_rate_hz, eval.repeatability);
    let mut uatt_sums = if let Some(ref chk) = checkers {
        Some(chk.evaluate_all_tiers(&state.final_bundle.renders)?)
    } else {
        None
    };
    let mut uatt_ok = uatt_sums
        .as_ref()
        .map_or([true; 4], pair_monotone_from_summaries);

    if state.cert.pair_monotone[1..].iter().all(|&m| m) && uatt_ok[1..].iter().all(|&ok| ok) {
        return Ok(state);
    }

    let mut fell_back = [false; 4];
    for t in 1..=3 {
        if state.cert.pair_monotone[t] && uatt_ok[t] {
            continue;
        }
        fell_back[t] = true;
        zero_tier_delta_weights(model, t);

        let mut dirty_mask = 1_u8 << t;
        if t < 3 {
            for u in (t + 1)..=3 {
                if model.tier_overrides[u].is_none() {
                    dirty_mask |= 1_u8 << u;
                }
            }
        }

        if t < 3 && (dirty_mask & (1_u8 << 3)) != 0 && eval.config.calibrate_lufs_trims {
            let (b, bdl, c) = re_eval_with_ctx(model, eval)?;
            state.final_bin = b;
            state.final_bundle = bdl;
            state.cert = c;
            if let Some(ref chk) = checkers {
                let next_sums = chk.evaluate_all_tiers(&state.final_bundle.renders)?;
                uatt_ok = pair_monotone_from_summaries(&next_sums);
                uatt_sums = Some(next_sums);
            }
        } else {
            let res = re_eval_dirty_tiers_no_reanchor(model, eval, &state, dirty_mask)?;
            if let (Some(chk), Some(prev_sums)) = (checkers.as_ref(), uatt_sums.as_mut()) {
                for (ti, slot) in res.dirty_renders.iter().enumerate() {
                    if let Some(render) = slot.as_ref() {
                        prev_sums[ti] = chk.evaluate_tier(ti, render)?;
                    }
                }
                uatt_ok = pair_monotone_from_summaries(prev_sums);
            }
            commit_dirty_eval(&mut state, res)?;
        }
        if !(state.cert.pair_monotone[t] && uatt_ok[t]) {
            try_snap_prev_wire_f32_delta_band(
                model,
                t,
                eval,
                checkers.as_ref(),
                &mut state,
                &mut uatt_sums,
                &mut uatt_ok,
            )?;
        }
    }

    if fell_back == [false, true, true, true]
        && !model.prefix_override_needed[1..].iter().any(|&v| v)
        && let Some(ov0) = model.tier_overrides[0].as_deref().cloned()
    {
        align_all_upper_tiers_to_lite_f32_prefix(model, &ov0);
        let res = re_eval_dirty_tiers_no_reanchor(model, eval, &state, 0b1110)?;
        if let (Some(chk), Some(prev_sums)) = (checkers.as_ref(), uatt_sums.as_mut()) {
            for (ti, slot) in res.dirty_renders.iter().enumerate() {
                if let Some(render) = slot.as_ref() {
                    prev_sums[ti] = chk.evaluate_tier(ti, render)?;
                }
            }
            uatt_ok = pair_monotone_from_summaries(prev_sums);
        }
        commit_dirty_eval(&mut state, res)?;
    }

    for t in 1..4 {
        state.cert.pair_monotone[t] &= uatt_ok[t];
    }
    Ok(state)
}

#[cfg(test)]
mod tests {
    use super::super::Pass5EmitConfig;
    use super::super::certify::{
        MAX_INTER_TIER_LU_DRIFT, StereoCertBundle, apply_full_quad_phase3_audit,
    };
    use super::*;
    use crate::losses::{DrySilentGapMask, check_adjacent_tier_monotone};
    use crate::perceptual::uatt::RepeatabilityBaseline;
    use helpers::{materialize_tier_overrides, re_eval};

    fn run_monotone_test(
        model: &mut SonaModelF64,
        in_l: &[f64],
        in_r: &[f64],
        target_l: &[f64],
        target_r: &[f64],
        config: Pass5EmitConfig,
        repeatability: Option<&RepeatabilityBaseline>,
    ) -> StereoCertBundle {
        let gap_masks = [
            DrySilentGapMask::detect(in_l, target_l, 64, model.sample_rate_hz),
            DrySilentGapMask::detect(in_r, target_r, 64, model.sample_rate_hz),
        ];
        let eval = MonotoneEvalCtx::with_repeatability(
            (in_l, in_r),
            (target_l, target_r),
            64,
            &gap_masks,
            config,
            model.sample_rate_hz,
            repeatability,
        )
        .unwrap();
        let (final_bin, final_bundle, cert) = re_eval_with_ctx(model, &eval).unwrap();
        enforce_monotone_tiers_non_destructive(
            model,
            &eval,
            MonotoneState {
                final_bin,
                final_bundle,
                cert,
            },
        )
        .unwrap()
        .cert
    }

    #[test]
    fn test_non_destructive_monotone_repair_preserves_ultra_kautz_and_recovers_exploding_tier() {
        let n = 1_024_usize;
        let sr = 48_000.0_f64;
        let in_l: Vec<f64> = (0..n)
            .map(|i| 0.3 * ((i as f64) * 0.08).sin() + 0.15 * ((i as f64) * 0.35).cos())
            .collect();
        let in_r = in_l.clone();
        let mut z1 = 0.0_f64;
        let mut tgt_l = vec![0.0_f64; n];
        for (i, &x) in in_l.iter().enumerate() {
            z1 = 0.85 * z1 + 0.15 * x;
            let tap12 = if i >= 12 { 0.15 * in_l[i - 12] } else { 0.0 };
            tgt_l[i] = 0.55 * x + 0.35 * z1 + tap12;
        }
        let tgt_r = tgt_l.clone();

        let mut model = SonaModelF64::new(sr);
        model.ro_pole_48k = 0.85;
        model.active_fir_taps = 64;
        model.active_kautz_pairs = 16;
        model.direct_s2_u_gain = [0.55, 0.55];
        model.fir_l[12] = 0.15;
        model.fir_r[12] = 0.15;
        for k in 0..16 {
            model.kautz[k].r_low = 0.85;
            model.kautz[k].theta = 0.08 + 0.12 * (k as f64);
            model.kautz[k].b_gamma = 0.52;
            model.kautz[k].c_re_l = if k < 8 { 0.08 } else { 0.04 };
            model.kautz[k].c_re_r = model.kautz[k].c_re_l;
        }
        materialize_tier_overrides(&mut model);
        if let Some(ref mut full_ov) = model.tier_overrides[1] {
            full_ov.direct_s2_hp_gain = [0.65, 0.65];
        }
        let cfg = Pass5EmitConfig::default();
        let _ = apply_full_quad_phase3_audit(&mut model).unwrap();
        let (_init_bin, _init_bundle, init_cert) =
            re_eval(&mut model, &in_l, &in_r, &tgt_l, &tgt_r, 64, cfg).unwrap();
        assert!(!init_cert.pair_monotone[1]);

        let final_cert = run_monotone_test(&mut model, &in_l, &in_r, &tgt_l, &tgt_r, cfg, None);
        assert!(check_adjacent_tier_monotone(&final_cert.tier_reports));
        assert!(
            model.kautz[12].c_re_l.abs() > 0.01,
            "Ultra Kautz residues above Lite must be preserved: {}",
            model.kautz[12].c_re_l
        );

        let mut explode_model = SonaModelF64::new(sr);
        explode_model.direct_s2_u_gain = [0.55, 0.55];
        explode_model.w_ro[32][6] = 3.5;
        let c3 = run_monotone_test(&mut explode_model, &in_l, &in_r, &tgt_l, &tgt_r, cfg, None);
        assert!(check_adjacent_tier_monotone(&c3.tier_reports));
    }

    #[test]
    fn test_zero_fallback_preserves_lower_tiers_and_ultra_lufs_without_reanchoring() {
        let n = 1_024_usize;
        let sr = 48_000.0_f64;
        let in_l: Vec<f64> = (0..n)
            .map(|i| 0.30 * ((i as f64) * 0.08).sin() + 0.15 * ((i as f64) * 0.31).cos())
            .collect();
        let in_r: Vec<f64> = (0..n)
            .map(|i| 0.28 * ((i as f64) * 0.11).cos() - 0.12 * ((i as f64) * 0.23).sin())
            .collect();
        let tgt_l: Vec<f64> = in_l.iter().map(|&x| 0.65 * x).collect();
        let tgt_r: Vec<f64> = in_r.iter().map(|&x| 0.60 * x).collect();

        let mut model = SonaModelF64::new(sr);
        model.active_fir_taps = 128;
        model.active_kautz_pairs = 24;
        model.direct_s2_u_gain = [0.65, 0.60];
        model.fir_l[20] = 0.012_345_67;
        model.kautz[4].r_low = 0.85;
        model.kautz[4].theta = 0.35;
        model.kautz[4].b_gamma = 0.456_789_12;
        model.kautz[4].c_re_l = 0.02;
        model.kautz[4].c_re_r = 0.02;
        materialize_tier_overrides(&mut model);
        // Regress Ultra (t = 3) strongly relative to Pro (t = 2), leaving 0..=2 clean.
        if let Some(ref mut ov3) = model.tier_overrides[3] {
            ov3.direct_s2_u_gain = [2.4, 2.4];
            ov3.fir_l[100] = 1.5;
        }
        model.direct_s2_u_gain = [2.4, 2.4];
        model.fir_l[100] = 1.5;
        let saved_ov0 = model.tier_overrides[0].clone();
        let saved_ov1 = model.tier_overrides[1].clone();
        let saved_ov2 = model.tier_overrides[2].clone();

        let cfg = Pass5EmitConfig::default();
        let gap_masks = [
            DrySilentGapMask::detect(&in_l, &tgt_l, 64, sr),
            DrySilentGapMask::detect(&in_r, &tgt_r, 64, sr),
        ];
        let eval = MonotoneEvalCtx::new((&in_l, &in_r), (&tgt_l, &tgt_r), 64, &gap_masks, cfg, sr)
            .unwrap();
        let (init_bin, init_bdl, init_cert) = re_eval_with_ctx(&mut model, &eval).unwrap();
        let trims_before = model.tier_gain_trim;
        assert!(!init_cert.pair_monotone[3]);

        let out = enforce_monotone_tiers_non_destructive(
            &mut model,
            &eval,
            MonotoneState {
                final_bin: init_bin,
                final_bundle: init_bdl,
                cert: init_cert,
            },
        )
        .unwrap();

        assert!(out.cert.pair_monotone[1..].iter().all(|&m| m));
        assert!(check_adjacent_tier_monotone(&out.cert.tier_reports));
        // Lower tiers 0..=2 and their LUFS trims MUST NOT be mutated or re-anchored!
        assert_eq!(model.tier_overrides[0], saved_ov0);
        assert_eq!(model.tier_overrides[1], saved_ov1);
        assert_eq!(model.tier_overrides[2], saved_ov2);
        assert_eq!(model.tier_gain_trim[0..3], trims_before[0..3]);
        assert_eq!(model.tier_gain_trim[3], model.tier_gain_trim[2]);
        for t in 0..3 {
            assert!(
                (out.cert.tier_lufs[t] - out.cert.tier_lufs[3]).abs() <= MAX_INTER_TIER_LU_DRIFT,
                "tier {t} lufs={} vs ultra={}",
                out.cert.tier_lufs[t],
                out.cert.tier_lufs[3]
            );
        }
    }

    #[test]
    fn test_zero_fallback_with_repeatability_baseline_repairs_full_and_preserves_lite() {
        let n = 1_024_usize;
        let sr = 48_000.0_f64;
        let in_l: Vec<f64> = (0..n)
            .map(|i| 0.32 * ((i as f64) * 0.07).sin() + 0.14 * ((i as f64) * 0.29).cos())
            .collect();
        let in_r = in_l.clone();
        let tgt_l: Vec<f64> = in_l.iter().map(|&x| 0.70 * x).collect();
        let tgt_r = tgt_l.clone();

        let mut model = SonaModelF64::new(sr);
        model.active_fir_taps = 128;
        model.direct_s2_u_gain = [0.70, 0.70];
        materialize_tier_overrides(&mut model);
        if let Some(ref mut ov1) = model.tier_overrides[1] {
            ov1.fir_r[35] = 1.25;
        }
        let saved_lite = model.tier_overrides[0].clone();
        let rep = RepeatabilityBaseline::deterministic(0.25, sr, 1.0e-5);
        let cert = run_monotone_test(
            &mut model,
            &in_l,
            &in_r,
            &tgt_l,
            &tgt_r,
            Pass5EmitConfig::default(),
            Some(&rep),
        );
        assert!(cert.pair_monotone[1..].iter().all(|&m| m));
        assert!(check_adjacent_tier_monotone(&cert.tier_reports));
        assert_eq!(model.tier_overrides[0], saved_lite);
    }

    #[test]
    fn test_all_upper_tiers_fallback_clears_prefix_override_fp16_loss() {
        let n = 1_024_usize;
        let sr = 48_000.0_f64;
        let in_l: Vec<f64> = (0..n)
            .map(|i| 0.30 * ((i as f64) * 0.09).sin() + 0.16 * ((i as f64) * 0.37).cos())
            .collect();
        let in_r = in_l.clone();
        let mut tgt_l = vec![0.0_f64; n];
        for (i, y) in tgt_l.iter_mut().enumerate() {
            let x0 = 0.55 * in_l[i];
            let x20 = if i >= 20 {
                0.181_234 * in_l[i - 20]
            } else {
                0.0
            };
            *y = x0 + x20;
        }
        let tgt_r = tgt_l.clone();

        let mut model = SonaModelF64::new(sr);
        model.active_fir_taps = 128;
        model.direct_s2_u_gain = [0.55, 0.55];
        model.fir_l[20] = 0.181_234;
        model.fir_r[20] = 0.181_234;
        materialize_tier_overrides(&mut model);
        // Poison all three upper tiers while keeping Lite's `F32` tap at index 20 exact.
        model.fir_l[20] = 0.35;
        model.fir_r[20] = 0.35;
        for ti in 1..=3 {
            if let Some(ref mut ov) = model.tier_overrides[ti] {
                ov.fir_l[20] = 0.35;
                ov.fir_r[20] = 0.35;
            }
        }
        let saved_lite = model.tier_overrides[0].clone();
        let cert = run_monotone_test(
            &mut model,
            &in_l,
            &in_r,
            &tgt_l,
            &tgt_r,
            Pass5EmitConfig::default(),
            None,
        );
        assert!(check_adjacent_tier_monotone(&cert.tier_reports));
        assert_eq!(model.tier_overrides[0], saved_lite);
        for t in 1..4 {
            assert!(
                (cert.tier_reports[t].phase_lock_db - cert.tier_reports[0].phase_lock_db).abs()
                    <= 1.0e-4,
                "tier {t}={} vs lite={}",
                cert.tier_reports[t].phase_lock_db,
                cert.tier_reports[0].phase_lock_db
            );
        }
    }

    #[test]
    fn test_pro_fallback_snaps_full_wire_f32_delta_band_preserving_lite() {
        let n = 1_024_usize;
        let sr = 48_000.0_f64;
        let in_l: Vec<f64> = (0..n)
            .map(|i| 0.30 * ((i as f64) * 0.08).sin() + 0.16 * ((i as f64) * 0.33).cos())
            .collect();
        let in_r = in_l.clone();
        let mut tgt_l = vec![0.0_f64; n];
        for (i, y) in tgt_l.iter_mut().enumerate() {
            let x0 = 0.55 * in_l[i];
            let x36 = if i >= 36 {
                0.181_234 * in_l[i - 36]
            } else {
                0.0
            };
            *y = x0 + x36;
        }
        let tgt_r = tgt_l.clone();

        let mut model = SonaModelF64::new(sr);
        model.active_fir_taps = 128;
        model.direct_s2_u_gain = [0.55, 0.55];
        // Lite differs on tap 10 so SONA_META_CONVOLVER_PREFIX_OVERRIDES stays active,
        // while Full (`t=1`) fits tap 36 in `F32` (exact) and Pro (`t=2`) packs tap 36 in `fp16`.
        model.fir_l[10] = 0.02;
        model.fir_r[10] = 0.02;
        model.fir_l[36] = 0.181_234;
        model.fir_r[36] = 0.181_234;
        materialize_tier_overrides(&mut model);
        if let Some(ref mut ov0) = model.tier_overrides[0] {
            ov0.fir_l[10] = 0.0;
            ov0.fir_r[10] = 0.0;
        }
        let saved_lite = model.tier_overrides[0].clone();
        let cert = run_monotone_test(
            &mut model,
            &in_l,
            &in_r,
            &tgt_l,
            &tgt_r,
            Pass5EmitConfig::default(),
            None,
        );
        assert!(cert.pair_monotone[1..].iter().all(|&m| m));
        assert!(check_adjacent_tier_monotone(&cert.tier_reports));
        assert_eq!(model.tier_overrides[0], saved_lite);
        assert!(
            (cert.tier_reports[2].phase_lock_db - cert.tier_reports[1].phase_lock_db).abs()
                <= 1.0e-6,
            "pro={} vs full={}",
            cert.tier_reports[2].phase_lock_db,
            cert.tier_reports[1].phase_lock_db
        );
    }
}
