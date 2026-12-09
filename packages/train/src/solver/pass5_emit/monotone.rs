//! Single-pass deterministic `alpha = 0.0` zero-fallback Pass-5 adjacent-tier monotone
//! fail-safe preserving lower tiers `0..t` (`Lite` immutable) and avoiding post-fallback LUFS
//! re-anchoring (`SPEC.md` §3.5, `ADR-0029` Pillar 4).

mod align;
mod helpers;
mod uatt_check;

use crate::error::TrainError;
use crate::losses::is_tier_pair_monotone;

use super::super::model::SonaModelF64;
use super::certify::{has_prefix_overrides, zero_tier_delta_weights};
use align::{
    align_all_upper_tiers_to_lite_f32_prefix, align_upper_tiers_to_full_prefix,
    try_snap_prev_wire_f32_delta_band,
};
pub(super) use helpers::isolate_tier_delta_zero_to_prev_prefix;
use helpers::{
    MonotoneCheckAcc, apply_dirty_eval_and_update, has_nonzero_tier_tiles_or_transport,
    try_zero_tier_tiles_and_transport,
};
pub(super) use helpers::{MonotoneEvalCtx, MonotoneState, re_eval_with_ctx};
use uatt_check::{UattPairCheckers, pair_monotone_from_summaries};

/// Enforces adjacent-tier monotonicity across `(t - 1, t)` for `t in 1..=3` in strictly increasing
/// order via single-pass deterministic `alpha = 0.0` zero-fallback (`zero_tier_delta_weights` /
/// `isolate_tier_delta_zero_to_prev_prefix`).
///
/// Lower tiers `0..t` (`Lite` included) remain strictly immutable, and `t == 3` (`Ultra`)
/// fallback copies `tier_gain_trim[2]` without re-anchoring `0..=2`.
pub(super) fn enforce_monotone_tiers_non_destructive(
    model: &mut SonaModelF64,
    eval: &MonotoneEvalCtx<'_>,
    state: MonotoneState,
) -> Result<MonotoneState, TrainError> {
    let checkers = UattPairCheckers::try_new(eval, model.sample_rate_hz, eval.repeatability);
    let uatt_sums = if let Some(ref chk) = checkers {
        Some(chk.evaluate_all_tiers(&state.final_bundle.renders)?)
    } else {
        None
    };
    let uatt_ok = uatt_sums
        .as_ref()
        .map_or([true; 4], pair_monotone_from_summaries);

    if state.cert.pair_monotone[1..].iter().all(|&m| m) && uatt_ok[1..].iter().all(|&ok| ok) {
        return Ok(state);
    }

    let mut acc = MonotoneCheckAcc {
        eval,
        checkers: checkers.as_ref(),
        state,
        uatt_sums,
        uatt_ok,
    };

    let mut fell_back = [false; 4];
    for t in 1..=3 {
        if acc.state.cert.pair_monotone[t] && acc.uatt_ok[t] {
            continue;
        }
        fell_back[t] = true;
        let had_prefix_overrides = has_prefix_overrides(model);
        let use_isolate = t < 3
            && (model.tier_overrides[t - 1].is_none()
                || (t + 1..=3).any(|u| model.tier_overrides[u].is_none()));
        let cleared_shared_tiles_or_transport =
            !use_isolate && t < 3 && has_nonzero_tier_tiles_or_transport(model, t);
        if use_isolate {
            isolate_tier_delta_zero_to_prev_prefix(model, t);
        } else {
            zero_tier_delta_weights(model, t);
        }
        let toggled_prefix_overrides = !had_prefix_overrides && has_prefix_overrides(model);

        let mut dirty_mask = 1_u8 << t;
        if t < 3 {
            for u in (t + 1)..=3 {
                if toggled_prefix_overrides
                    || cleared_shared_tiles_or_transport
                    || model.tier_overrides[u].is_none()
                {
                    dirty_mask |= 1_u8 << u;
                }
            }
        }
        apply_dirty_eval_and_update(model, dirty_mask, t < 3, &mut acc)?;

        if !(acc.state.cert.pair_monotone[t] && acc.uatt_ok[t]) {
            try_snap_prev_wire_f32_delta_band(model, t, &mut acc)?;
        }
        if !(acc.state.cert.pair_monotone[t] && acc.uatt_ok[t]) {
            try_zero_tier_tiles_and_transport(model, t, &mut acc)?;
        }
    }

    let r0 = &acc.state.cert.tier_reports[0];
    let any_upper_recovered = (1..=3).any(|t| {
        let rt = &acc.state.cert.tier_reports[t];
        is_tier_pair_monotone(r0, rt)
            && (rt.phase_lock_db < r0.phase_lock_db - 1.0e-3
                || rt.ltas_max_db < r0.ltas_max_db - 1.0e-3
                || rt.dyn_env_db < r0.dyn_env_db - 1.0e-3)
    });
    if fell_back == [false, true, true, true]
        && !any_upper_recovered
        && let Some(ov0) = model.tier_overrides[0].as_deref().cloned()
    {
        align_all_upper_tiers_to_lite_f32_prefix(model, &ov0);
        model.prefix_override_needed[1..].fill(false);
        model.tier_gain_trim = [1.0; 4];
        apply_dirty_eval_and_update(model, 0b1111, false, &mut acc)?;
    } else if fell_back == [false, false, true, true]
        && !(acc.state.cert.pair_monotone[2]
            && acc.uatt_ok[2]
            && acc.state.cert.pair_monotone[3]
            && acc.uatt_ok[3])
        && let Some(ov1) = model.tier_overrides[1].as_deref().cloned()
    {
        align_upper_tiers_to_full_prefix(model, &ov1);
        apply_dirty_eval_and_update(model, 0b1100, false, &mut acc)?;
    }

    for t in 1..4 {
        acc.state.cert.pair_monotone[t] &= acc.uatt_ok[t];
    }
    Ok(acc.state)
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

    pub(super) fn run_monotone_test(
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
        let (n, sr) = (1_024_usize, 48_000.0_f64);
        let (in_l, tgt_l) = two_tone_tap_pair(n, 20);
        let (in_r, tgt_r) = (in_l.clone(), tgt_l.clone());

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
        let (n, sr) = (1_024_usize, 48_000.0_f64);
        let (in_l, tgt_l) = two_tone_tap_pair(n, 36);
        let (in_r, tgt_r) = (in_l.clone(), tgt_l.clone());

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

    #[test]
    fn test_shared_prefix_full_fallback_preserves_pro_and_ultra() {
        let (n, sr) = (1_024_usize, 48_000.0_f64);
        let in_l = test_multitone_signal(n, sr);
        let in_r = in_l.clone();

        let mut model = SonaModelF64::new(sr);
        model.active_fir_taps = 128;
        model.pre_conv_u_gain = [1.0, 1.0];
        model.direct_s2_u_gain = [0.55, 0.55];
        model.fir_l[36] = -0.35;
        model.fir_r[36] = -0.35;
        model.fir_l[52] = 0.45;
        model.fir_r[52] = 0.45;
        model.fir_l[100] = 0.08;
        model.fir_r[100] = 0.08;
        assert!(model.tier_overrides.iter().all(Option::is_none));

        let mut teacher = model.clone();
        let (_, teacher_bundle, _) = re_eval(
            &mut teacher,
            &in_l,
            &in_r,
            &in_l,
            &in_r,
            128,
            Pass5EmitConfig::default(),
        )
        .expect("teacher render");
        let tgt_l = teacher_bundle.renders[3].0.clone();
        let tgt_r = teacher_bundle.renders[3].1.clone();

        let init_cert = re_eval(
            &mut model,
            &in_l,
            &in_r,
            &tgt_l,
            &tgt_r,
            128,
            Pass5EmitConfig::default(),
        )
        .expect("init cert")
        .2;
        assert!(
            !init_cert.pair_monotone[1],
            "Full should initially regress vs Lite on LF/HF cancellation"
        );
        assert!(init_cert.tier_reports[3].phase_lock_db < -60.0);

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
        assert!(model.tier_overrides[1].is_some());
        assert!(!model.prefix_override_needed[1]);
        assert!(model.prefix_override_needed[2] && model.prefix_override_needed[3]);
        assert!(model.tier_overrides[2].is_none());
        assert!(model.tier_overrides[3].is_none());
        assert_eq!(model.fir_l[36], -0.35);
        assert!(
            cert.tier_reports[3].phase_lock_db < -60.0,
            "Ultra must stay intact (< -60 dB), got {}",
            cert.tier_reports[3].phase_lock_db
        );
    }

    fn two_tone_tap_pair(n: usize, tap: usize) -> (Vec<f64>, Vec<f64>) {
        let in_l: Vec<f64> = (0..n)
            .map(|i| 0.30 * ((i as f64) * 0.08).sin() + 0.16 * ((i as f64) * 0.33).cos())
            .collect();
        let tgt_l: Vec<f64> = (0..n)
            .map(|i| {
                0.55 * in_l[i]
                    + if i >= tap {
                        0.181_234 * in_l[i - tap]
                    } else {
                        0.0
                    }
            })
            .collect();
        (in_l, tgt_l)
    }

    pub(super) fn test_multitone_signal(n: usize, sr: f64) -> Vec<f64> {
        let tau = core::f64::consts::TAU;
        let centers = crate::losses::ltas::canonical_ltas_33_centers_hz();
        (0..n)
            .map(|i| {
                let t = (i as f64) / sr;
                let mut s = 0.22 * (tau * 100.0 * t).sin() + 0.22 * (tau * 6_000.0 * t).cos();
                for (b, &fc) in centers.iter().enumerate() {
                    s += 0.015 * (tau * fc * t + 0.37 * (b as f64)).sin();
                }
                s
            })
            .collect()
    }

    #[test]
    fn test_full_fallback_with_transport_quads_recovers_pair_monotone() {
        let (n, sr) = (1_024_usize, 48_000.0_f64);
        let in_l = test_multitone_signal(n, sr);
        let in_r = in_l.clone();

        let mut teacher = SonaModelF64::new(sr);
        teacher.active_fir_taps = 128;
        teacher.pre_conv_u_gain = [1.0, 1.0];
        teacher.direct_s2_u_gain = [0.55, 0.55];
        let (_, tb, _) = re_eval(
            &mut teacher,
            &in_l,
            &in_r,
            &in_l,
            &in_r,
            128,
            Pass5EmitConfig::default(),
        )
        .unwrap();
        let (tgt_l, tgt_r) = (&tb.renders[3].0, &tb.renders[3].1);

        // `Full` (`t = 1`) regresses via `transport_quads[1]` while `tier_overrides[2..4] == None`.
        let mut model_tq = teacher;
        model_tq.tank_dry_mix = 1.0;
        model_tq.op_t_wet_scale = 1.0;
        model_tq.transport_quads[1].delay_samples = [8.0; 4];
        model_tq.transport_quads[1].input_gains = [0.6; 4];
        model_tq.transport_quads[1].wet_tap_l = [0.45, -0.25, 0.0, 0.0];
        model_tq.transport_quads[1].wet_tap_r = [0.45, -0.25, 0.0, 0.0];
        let cert_tq = run_monotone_test(
            &mut model_tq,
            &in_l,
            &in_r,
            tgt_l,
            tgt_r,
            Pass5EmitConfig::default(),
            None,
        );
        assert!(
            cert_tq.pair_monotone[1..].iter().all(|&m| m),
            "Full (t=1) with transport_quads[1] stayed non-monotone after isolate_tier_delta_zero_to_prev_prefix! pair_monotone={:?} reports={:?}",
            cert_tq.pair_monotone,
            cert_tq
                .tier_reports
                .iter()
                .map(|r| r.phase_lock_db)
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn test_full_fallback_with_interblock_tiles_recovers_pair_monotone() {
        let (n, sr) = (1_024_usize, 48_000.0_f64);
        let in_l = test_multitone_signal(n, sr);
        let in_r = in_l.clone();

        let mut teacher = SonaModelF64::new(sr);
        teacher.active_fir_taps = 128;
        teacher.pre_conv_u_gain = [1.0, 1.0];
        teacher.direct_s2_u_gain = [0.55, 0.55];
        let (_, tb, _) = re_eval(
            &mut teacher,
            &in_l,
            &in_r,
            &in_l,
            &in_r,
            128,
            Pass5EmitConfig::default(),
        )
        .unwrap();
        let (tgt_l, tgt_r) = (&tb.renders[3].0, &tb.renders[3].1);

        // `Full` (`t = 1`) regresses via `tiles[5]` `(0, 3)` feeding into active `Lite` quad 3.
        let mut model_tile = teacher;
        model_tile.core_quads[0].in_mid_weight = [1.0; 4];
        model_tile.core_quads[0].adaa_drive = [1.2; 4];
        model_tile.core_quads[0].tone_dir = [1.0; 4];
        model_tile.core_quads[0].out_gain = [1.0; 4];
        model_tile.core_quads[3].adaa_drive = [1.2; 4];
        model_tile.core_quads[3].tone_dir = [1.0; 4];
        model_tile.core_quads[3].out_gain = [1.0; 4];
        model_tile.w_ro[12] = [0.40; 12];
        model_tile.tiles[5].w_odd_4x4[0][0] = 2.0;
        let cert_tile = run_monotone_test(
            &mut model_tile,
            &in_l,
            &in_r,
            tgt_l,
            tgt_r,
            Pass5EmitConfig::default(),
            None,
        );
        assert!(
            cert_tile.pair_monotone[1..].iter().all(|&m| m),
            "Full (t=1) with tiles[5] stayed non-monotone! pair_monotone={:?} reports={:?}",
            cert_tile.pair_monotone,
            cert_tile
                .tier_reports
                .iter()
                .map(|r| r.phase_lock_db)
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn test_pro_line216_snap_prev_wire_preserves_shared_ultra_when_tier_overrides_3_none() {
        let n = 1_024_usize;
        let sr = 48_000.0_f64;
        let in_l: Vec<f64> = (0..n)
            .map(|i| 0.30 * ((i as f64) * 0.08).sin() + 0.16 * ((i as f64) * 0.33).cos())
            .collect();
        let in_r = in_l.clone();
        let cfg = Pass5EmitConfig {
            calibrate_lufs_trims: false,
            ..Pass5EmitConfig::default()
        };

        let mut teacher = SonaModelF64::new(sr);
        teacher.active_fir_taps = 128;
        teacher.active_kautz_pairs = 32;
        teacher.pre_conv_u_gain = [1.0, 1.0];
        teacher.direct_s2_u_gain = [0.55, 0.55];
        teacher.kautz[8] = crate::solver::model::KautzPairF64 {
            r_low: 0.85,
            theta: 0.25,
            b_gamma: 0.52,
            c_re_l: 7.0039,
            c_re_r: 7.0039,
            ..Default::default()
        };
        let (_, tb, _) = re_eval(&mut teacher, &in_l, &in_r, &in_l, &in_r, 128, cfg).unwrap();
        // `Full` (`renders[1]`) runs `kautz[8]` in `F32`, while `Pro` (`fp16` in `PrefixOverride`)
        // loses precision on `kautz[8]` and enters line 216 `try_snap_prev_wire_f32_delta_band`.
        let (tgt_l, tgt_r) = (&tb.renders[1].0, &tb.renders[1].1);

        // Lite differs on tap 10 (`tier_overrides[0] = Some`), Full encodes `kautz[8]` in `F32`,
        // Pro hits `fp16` quantization on `kautz[8]` PLUS `kautz[12]` regression (triggering isolate +
        // line 216 `try_snap_prev_wire_f32_delta_band`), while Ultra (`tier_overrides[3] = None`)
        // cancels `kautz[12]` with `kautz[24]`.
        let mut model = teacher;
        model.kautz[12] = crate::solver::model::KautzPairF64 {
            r_low: 0.85,
            theta: 0.25,
            b_gamma: 0.52,
            c_re_l: 0.10,
            c_re_r: 0.10,
            ..Default::default()
        };
        model.kautz[24] = crate::solver::model::KautzPairF64 {
            r_low: 0.85,
            theta: 0.25,
            b_gamma: 0.52,
            c_re_l: -0.10,
            c_re_r: -0.10,
            ..Default::default()
        };
        let mut ov0 = helpers::build_masked_override_from_model(&model, 0);
        ov0.fir_l[10] = 0.02;
        ov0.fir_r[10] = 0.02;
        ov0.kautz_b_gamma[8..].fill(0.0);
        model.tier_overrides[0] = Some(Box::new(ov0));

        let cert = run_monotone_test(&mut model, &in_l, &in_r, tgt_l, tgt_r, cfg, None);
        assert!(cert.pair_monotone[1..].iter().all(|&m| m));
        assert!(
            (model.kautz[12].c_re_l - 0.10).abs() < 1.0e-9,
            "line 216 try_snap_prev_wire_f32_delta_band wiped shared Ultra model.kautz[12]: k12={}",
            model.kautz[12].c_re_l,
        );
    }

    #[test]
    fn test_all_upper_tiers_fallback_with_ov0_clears_prefix_overrides_unconditionally() {
        let (n, sr) = (1_024_usize, 48_000.0_f64);
        let (in_l, tgt_l) = two_tone_tap_pair(n, 20);
        let (in_r, tgt_r) = (in_l.clone(), tgt_l.clone());

        let mut model = SonaModelF64::new(sr);
        model.active_fir_taps = 128;
        model.direct_s2_u_gain = [0.55, 0.55];
        model.fir_l[20] = 0.35;
        model.fir_r[20] = 0.35;
        let mut ov0 = helpers::build_masked_override_from_model(&model, 0);
        ov0.fir_l[20] = 0.181_234;
        ov0.fir_r[20] = 0.181_234;
        model.tier_overrides[0] = Some(Box::new(ov0.clone()));
        // Upper tiers stay `None`, so t=1,2 first isolate (`prefix_override_needed = true`),
        // then all-fallback must still align `1..=3` to `ov0` and clear `prefix_override_needed`.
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
        assert_eq!(model.prefix_override_needed, [false; 4]);
        assert_eq!(model.tier_overrides[0].as_deref(), Some(&ov0));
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
    fn test_zero_tier_delta_weights_dirty_mask_refreshes_upper_tiers_with_shared_tiles_or_transport()
     {
        let (n, sr) = (1_024_usize, 48_000.0_f64);
        let in_l = test_multitone_signal(n, sr);
        let in_r = in_l.clone();
        let cfg = Pass5EmitConfig::default();
        let tgt_l: Vec<f64> = in_l.iter().map(|&x| 0.55 * x).collect();
        let tgt_r = tgt_l.clone();

        let mut model = SonaModelF64::new(sr);
        model.active_fir_taps = 128;
        model.direct_s2_u_gain = [0.55, 0.55];
        model.tank_dry_mix = 1.0;
        model.op_t_wet_scale = 1.0;
        model.transport_quads[1].delay_samples = [8.0; 4];
        model.transport_quads[1].input_gains = [0.6; 4];
        model.transport_quads[1].wet_tap_l = [0.45, -0.25, 0.0, 0.0];
        model.transport_quads[1].wet_tap_r = [0.45, -0.25, 0.0, 0.0];
        model.transport_quads[2] = model.transport_quads[1];
        model.transport_quads[2].wet_tap_l = [-0.45, 0.25, 0.0, 0.0];
        model.transport_quads[2].wet_tap_r = [-0.45, 0.25, 0.0, 0.0];
        materialize_tier_overrides(&mut model);
        if let Some(ref mut ov1) = model.tier_overrides[1] {
            ov1.fir_l[20] = 2.0;
            ov1.fir_r[20] = 2.0;
        }
        let cert = run_monotone_test(&mut model, &in_l, &in_r, &tgt_l, &tgt_r, cfg, None);
        let (_, _, fresh_cert) =
            re_eval(&mut model, &in_l, &in_r, &tgt_l, &tgt_r, 64, cfg).unwrap();
        assert_eq!(
            cert.pair_monotone,
            fresh_cert.pair_monotone,
            "stale cert after zero_tier_delta_weights(1) cleared tq[1]: returned={:?} vs fresh={:?}, pro_db={} vs {}",
            cert.pair_monotone,
            fresh_cert.pair_monotone,
            cert.tier_reports[2].phase_lock_db,
            fresh_cert.tier_reports[2].phase_lock_db
        );
        assert!(cert.pair_monotone[1..].iter().all(|&m| m));
    }

    #[test]
    fn test_all_upper_tiers_fallback_resets_lufs_trims_to_unity_and_re_renders_lite() {
        use super::super::{
            Pass5EmitConfig, compute_itu_bs1770_lufs, run_pass5_emit_and_certify_with_repeatability,
        };
        use crate::solver::model::StereoTrainingPairs;

        let (n, sr) = (4_096_usize, 48_000.0_f64);
        let in_l = test_multitone_signal(n, sr);
        let tgt_l: Vec<f64> = (0..n)
            .map(|i| 0.30 * in_l[i] + if i >= 20 { 0.10 * in_l[i - 20] } else { 0.0 })
            .collect();
        let pairs = StereoTrainingPairs {
            in_l: &in_l,
            in_r: &in_l,
            target_l: &tgt_l,
            target_r: &tgt_l,
        };
        let mut lite_ref = SonaModelF64::new(sr);
        lite_ref.active_fir_taps = 128;
        lite_ref.direct_s2_u_gain = [0.30, 0.30];
        lite_ref.fir_l[20] = 0.10;
        lite_ref.fir_r[20] = 0.10;
        let no_cal = Pass5EmitConfig {
            calibrate_lufs_trims: false,
            ..Pass5EmitConfig::default()
        };
        let unity_res = run_pass5_emit_and_certify_with_repeatability(
            &mut lite_ref,
            &pairs,
            64,
            no_cal,
            None,
            None,
        )
        .unwrap();
        let unity_lite_lufs = compute_itu_bs1770_lufs(
            &unity_res.vm_renders[0].0,
            &unity_res.vm_renders[0].1,
            sr,
            64,
        );

        // Accurate Lite vs progressively louder/worse upper tiers: LUFS calibration scales
        // `tier_gain_trim[0] > 1.0`, then `[false, true, true, true]` fallback resets to `[1.0; 4]`.
        let mut model = SonaModelF64::new(sr);
        model.active_fir_taps = 128;
        model.direct_s2_u_gain = [0.30, 0.30];
        model.fir_l[20] = 0.10;
        model.fir_r[20] = 0.10;
        model.fir_l[36] = 0.35;
        model.fir_r[36] = 0.35;
        model.fir_l[72] = 0.45;
        model.fir_r[72] = 0.45;
        model.fir_l[108] = 0.55;
        model.fir_r[108] = 0.55;
        let ov0 = helpers::build_masked_override_from_model(&lite_ref, 0);
        let mut ov1 = helpers::build_masked_override_from_model(&model, 1);
        ov1.fir_l[72..].fill(0.0);
        ov1.fir_r[72..].fill(0.0);
        let mut ov2 = helpers::build_masked_override_from_model(&model, 2);
        ov2.fir_l[108..].fill(0.0);
        ov2.fir_r[108..].fill(0.0);
        model.tier_overrides = [
            Some(Box::new(ov0)),
            Some(Box::new(ov1)),
            Some(Box::new(ov2)),
            None,
        ];
        model.prefix_override_needed = [false, true, true, false];

        let res = run_pass5_emit_and_certify_with_repeatability(
            &mut model,
            &pairs,
            64,
            Pass5EmitConfig::default(),
            None,
            None,
        )
        .unwrap();
        assert_eq!(res.tier_gain_trim, [1.0; 4]);
        assert_eq!(model.tier_gain_trim, [1.0; 4]);
        assert!(res.adjacent_tier_monotone);
        for (ti, &lufs) in res.tier_lufs.iter().enumerate() {
            assert!(
                (lufs - unity_lite_lufs).abs() < 1.0e-4,
                "tier {ti} {lufs:.4} != {unity_lite_lufs:.4}"
            );
        }
    }
}
