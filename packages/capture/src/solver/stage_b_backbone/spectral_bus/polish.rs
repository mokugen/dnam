#![forbid(unsafe_code)]
#![warn(missing_docs, missing_debug_implementations)]
//! Closed-form nonlinear residual projection polish for `spectral_bus` (`ADR-0029` Pillar 5).

use dnam_engine::schema::DnamError;
use dnam_train::{
    ControlLeverageAnchor, Pass3VarProOptions, Pass5EmitConfig, SonaModelF64, StereoTrainingPairs,
    TrainRunner, encode_model_to_dnam_bin, run_pass3_varpro_readout_with_options,
};
use dnam_vm::math::DefaultMathBackend;
use dnam_vm::{SonaVm, Tier};

use super::builder::map_err;
use super::uatt_gate::{
    SpectralBusUattEvaluator, all_tiers_finite, composite_uatt_score_db,
    preserves_control_leverage_floors, should_commit_spectral_bus_uatt,
};

const POLISH_DRIVES: [f64; 4] = [0.5, 1.0, 0.25, 2.0];

const _: () = assert!(POLISH_DRIVES[0] > 0.0 && POLISH_DRIVES[3] <= 4.0);

fn render_ultra_stereo_f64(
    pairs: &StereoTrainingPairs<'_>,
    model: &SonaModelF64,
) -> Result<(Vec<f64>, Vec<f64>), DnamError> {
    let n = pairs.aligned_len();
    let bin = encode_model_to_dnam_bin(
        model,
        Pass5EmitConfig {
            calibrate_lufs_trims: false,
            ..Pass5EmitConfig::default()
        },
    )
    .map_err(map_err)?;
    let mut vm = SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(
        &bin,
        Tier::Ultra,
        model.sample_rate_hz as f32,
    )
    .map_err(map_err)?;
    let lat = vm.get_latency_samples();
    let mut pad_l: Vec<f32> = pairs.in_l[..n].iter().map(|&v| v as f32).collect();
    pad_l.resize(n + lat, 0.0);
    let mut pad_r: Vec<f32> = pairs.in_r[..n].iter().map(|&v| v as f32).collect();
    pad_r.resize(n + lat, 0.0);
    let (mut ol, mut or) = (vec![0.0_f32; n + lat], vec![0.0_f32; n + lat]);
    vm.process_block(&pad_l, &pad_r, &mut ol, &mut or)
        .map_err(map_err)?;
    let pred_l: Vec<f64> = ol[lat..lat + n].iter().copied().map(f64::from).collect();
    let pred_r: Vec<f64> = or[lat..lat + n].iter().copied().map(f64::from).collect();
    Ok((pred_l, pred_r))
}

fn configure_aux_nonlinear_lane(
    chosen: &SonaModelF64,
    cand: &mut SonaModelF64,
    lane: usize,
    bus_gain: f64,
    drive: f64,
    wl: f64,
    wr: f64,
) {
    let q = lane / 4;
    let l_q = lane % 4;
    for (tile_idx, &(src_q, dst_q)) in dnam_kernels::SONA_V4_INTERBLOCK_TILES.iter().enumerate() {
        if tile_idx >= cand.tiles.len() {
            break;
        }
        if src_q == q {
            cand.tiles[tile_idx].w_odd_4x4[l_q].fill(0.0);
            cand.tiles[tile_idx].w_even_4x4[l_q].fill(0.0);
            cand.tiles[tile_idx].w_lru_4x4[l_q].fill(0.0);
        }
        if dst_q == q {
            for row in 0..4 {
                cand.tiles[tile_idx].w_odd_4x4[row][l_q] = 0.0;
                cand.tiles[tile_idx].w_even_4x4[row][l_q] = 0.0;
                cand.tiles[tile_idx].w_lru_4x4[row][l_q] = 0.0;
            }
        }
    }
    cand.op_p_to_core[q][l_q] = 0.0;
    cand.phasor_to_core[q][l_q] = 0.0;
    let cq = &mut cand.core_quads[q];
    cq.svf_g[l_q] = 0.125;
    cq.svf_k[l_q] = core::f64::consts::FRAC_1_SQRT_2;
    cq.svf_k_nl[l_q] = 0.0;
    cq.sag_depth[l_q] = 0.0;
    cq.tone_lp[l_q] = 0.0;
    cq.tone_bp[l_q] = 0.0;
    cq.tone_hp[l_q] = 0.0;
    cq.tone_ap[l_q] = 0.0;
    cq.tone_dir[l_q] = 1.0;
    cq.lru_alpha_rel[l_q] = 0.0;
    cq.lru_alpha_atk[l_q] = 1.0;
    cq.lru_kappa[l_q] = 0.0;
    cq.lru_bias_drive[l_q] = 0.0;
    cq.lru_duhem_gamma[l_q] = 0.0;
    cq.lru_signed_mix[l_q] = 0.0;
    cq.lru_stereo_link[l_q] = 0.0;
    cq.wavefolder_mix[l_q] = 0.0;
    cq.glu_mix[l_q] = 0.0;
    cq.g0[l_q] = 1.0;
    cq.g_inf[l_q] = 1.0;
    cq.d_pre[l_q] = 0.0;
    cq.se_w_sq[l_q] = 0.0;
    cq.se_d_bus[l_q] = 0.0;
    cq.lin_mix[l_q] = 0.0;
    cq.out_gain[l_q] = 1.0;
    cq.in_mid_weight[l_q] = 1.0;
    cq.in_side_weight[l_q] = 1.0;
    cq.rect_sign[l_q] = 1.0;
    cq.adaa_drive[l_q] = drive;
    cand.w_ro[lane] = [0.0; 12];
    cand.w_ro[lane][0] = wl;
    cand.w_ro[lane][1] = wr;
    let scale_l = bus_gain / (bus_gain + wl * drive);
    let scale_r = bus_gain / (bus_gain + wr * drive);
    for k in 0..cand.fir_l.len() {
        cand.fir_l[k] = chosen.fir_l[k] * scale_l;
        cand.fir_r[k] = chosen.fir_r[k] * scale_r;
    }
    for (kp, base_kp) in cand.kautz.iter_mut().zip(&chosen.kautz) {
        kp.c_re_l = base_kp.c_re_l * scale_l;
        kp.c_im_l = base_kp.c_im_l * scale_l;
        kp.c_re_r = base_kp.c_re_r * scale_r;
        kp.c_im_r = base_kp.c_im_r * scale_r;
    }
    for (ti, ov_slot) in cand.tier_overrides.iter_mut().enumerate() {
        if let (Some(ov), Some(base_ov)) =
            (ov_slot.as_deref_mut(), chosen.tier_overrides[ti].as_deref())
        {
            ov.w_ro[lane] = [0.0; 12];
            ov.w_ro[lane][0] = wl;
            ov.w_ro[lane][1] = wr;
            for k in 0..ov.fir_l.len() {
                ov.fir_l[k] = base_ov.fir_l[k] * scale_l;
                ov.fir_r[k] = base_ov.fir_r[k] * scale_r;
            }
            for m in 0..ov.kautz_c_re_l.len() {
                ov.kautz_c_re_l[m] = base_ov.kautz_c_re_l[m] * scale_l;
                ov.kautz_c_im_l[m] = base_ov.kautz_c_im_l[m] * scale_l;
                ov.kautz_c_re_r[m] = base_ov.kautz_c_re_r[m] * scale_r;
                ov.kautz_c_im_r[m] = base_ov.kautz_c_im_r[m] * scale_r;
            }
        }
    }
}

fn try_update_best_polish(
    gate_eval: &SpectralBusUattEvaluator<'_>,
    anchor: Option<&ControlLeverageAnchor>,
    pure_bus: bool,
    cand: SonaModelF64,
    base_scores: [f64; 4],
    best_model: &mut SonaModelF64,
    best_scores: &mut [f64; 4],
) -> Result<(), DnamError> {
    if !pure_bus && !preserves_control_leverage_floors(anchor, &cand) {
        return Ok(());
    }
    let scores = gate_eval.eval_vm_all_tier_scores(&cand)?;
    if !all_tiers_finite(scores) {
        return Ok(());
    }
    let cand_clears = should_commit_spectral_bus_uatt(scores, base_scores);
    let best_clears = should_commit_spectral_bus_uatt(*best_scores, base_scores);
    let better = (cand_clears && !best_clears)
        || (cand_clears == best_clears
            && (scores[3] < best_scores[3]
                || (scores[3] <= best_scores[3] + 0.02
                    && composite_uatt_score_db(scores) < composite_uatt_score_db(*best_scores))));
    if better {
        *best_scores = scores;
        *best_model = cand;
    }
    Ok(())
}

/// Polishes `chosen` via exact least-squares nonlinear residual projection onto an idle `Arena 0`
/// saturator lane when `chosen` trails `base_scores` within
/// `SPECTRAL_BUS_POLISH_TRIGGER_MARGIN_DB` or any tier `0..4` exceeds
/// `base_scores[t] + MAX_ULTRA_UATT_SCORE_REGRESSION_DB`.
pub(super) fn polish_spectral_bus_nonlinear_residual(
    runner: &TrainRunner,
    gate_eval: &SpectralBusUattEvaluator<'_>,
    chosen: &SonaModelF64,
    chosen_scores: [f64; 4],
    base_scores: [f64; 4],
    pure_bus: bool,
    anchor: Option<&ControlLeverageAnchor>,
) -> Result<Option<(SonaModelF64, [f64; 4])>, DnamError> {
    let bus_gain = (super::DEDICATED_PRE_BAND_WEIGHT + super::DEDICATED_PRE_DIR_WEIGHT)
        * super::DEDICATED_ADAA_DRIVE;
    if bus_gain.abs() < 1.0e-9 {
        return Ok(None);
    }
    // Prefer an idle non-bus `Arena 0` lane in quads 1..3 (bypassing `front_svf[0]`) outside
    // any active `ControlLeverageAnchor`.
    let aux_lane = (4..16).chain(0..4).find(|&lane| {
        let is_bus = chosen.w_ro[lane][0].abs() > 0.5;
        let is_anchored = anchor.is_some_and(|a| a.active_lane_mask[lane]);
        let is_idle = chosen.w_ro[lane].iter().all(|&v| v.abs() < 1.0e-6)
            && chosen
                .tier_overrides
                .iter()
                .flatten()
                .all(|ov| ov.w_ro[lane].iter().all(|&v| v.abs() < 1.0e-6));
        !is_bus && !is_anchored && is_idle
    });
    let Some(lane) = aux_lane else {
        return Ok(None);
    };
    let n = gate_eval.aligned_len;
    let warmup = n / 8;
    let (base_l, base_r) = render_ultra_stereo_f64(gate_eval.pairs, chosen)?;

    let mut best_model = chosen.clone();
    let mut best_scores = chosen_scores;
    for &d in &POLISH_DRIVES {
        let probe_w = 0.5_f64 / d;
        let probe_scale = bus_gain / (bus_gain + probe_w * d);
        let mut probe = chosen.clone();
        configure_aux_nonlinear_lane(chosen, &mut probe, lane, bus_gain, d, probe_w, probe_w);
        let (probe_l, probe_r) = render_ultra_stereo_f64(gate_eval.pairs, &probe)?;
        let (mut num_l, mut den_l, mut num_r, mut den_r) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
        for t in warmup.min(n)..n {
            let ph_l = probe_l[t] - base_l[t];
            let res_l = gate_eval.pairs.target_l[t] - base_l[t];
            num_l += ph_l * res_l;
            den_l += ph_l * ph_l;
            let ph_r = probe_r[t] - base_r[t];
            let res_r = gate_eval.pairs.target_r[t] - base_r[t];
            num_r += ph_r * res_r;
            den_r += ph_r * ph_r;
        }
        if den_l < 1.0e-18 && den_r < 1.0e-18 {
            continue;
        }
        let max_neg = -0.5 * bus_gain / d;
        let solve_w = |num: f64, den: f64| -> f64 {
            let eff = (num / den) * probe_w * probe_scale;
            let denom = (bus_gain - eff * d).max(0.25 * bus_gain);
            (eff * bus_gain / denom).clamp(max_neg, 4.0)
        };
        let wl = if den_l >= 1.0e-18 {
            solve_w(num_l, den_l)
        } else {
            0.0
        };
        let wr = if den_r >= 1.0e-18 {
            solve_w(num_r, den_r)
        } else {
            wl
        };
        let mut cand = chosen.clone();
        configure_aux_nonlinear_lane(chosen, &mut cand, lane, bus_gain, d, wl, wr);
        try_update_best_polish(
            gate_eval,
            anchor,
            pure_bus,
            cand.clone(),
            base_scores,
            &mut best_model,
            &mut best_scores,
        )?;
        if !should_commit_spectral_bus_uatt(best_scores, base_scores) {
            let mut lane_mask = if pure_bus { !(1_u64 << lane) } else { 0_u64 };
            if !pure_bus {
                for l in 0..16_usize {
                    if cand.w_ro[l][0].abs() > 1.0e-6 || cand.w_ro[l][1].abs() > 1.0e-6 {
                        lane_mask |= 1_u64 << l;
                    }
                }
            }
            cand.tier_overrides = [None, None, None, None];
            cand.prefix_override_needed = [false; 4];
            let _ = run_pass3_varpro_readout_with_options(
                runner,
                &mut cand,
                gate_eval.pairs,
                warmup,
                Pass3VarProOptions {
                    suppress_direct_s2_linear: false,
                    suppress_post_core_lane_mask: lane_mask,
                    skip_spectral_refine: false,
                    ..Pass3VarProOptions::default()
                },
            )
            .map_err(map_err)?;
            try_update_best_polish(
                gate_eval,
                anchor,
                pure_bus,
                cand,
                base_scores,
                &mut best_model,
                &mut best_scores,
            )?;
        }
        if should_commit_spectral_bus_uatt(best_scores, base_scores) {
            break;
        }
    }
    if should_commit_spectral_bus_uatt(best_scores, base_scores) {
        Ok(Some((best_model, best_scores)))
    } else {
        Ok(None)
    }
}

#[cfg(test)]
mod tests {
    use core::f64::consts::TAU;

    use dnam_train::KautzPairF64;

    use super::super::preserved_hybrid::{
        is_dry_identity_tank, solve_preserved_spectral_bus_hybrid,
    };
    use super::super::uatt_gate::{
        SPECTRAL_BUS_MAX_ULTRA_REGRESS_DB, SpectralBusRepeatabilityOpts, run_spectral_bus_uatt_gate,
    };
    use super::*;

    fn mk_test_signal(n: usize, sr: f64, gain: f64) -> Vec<f64> {
        (0..n)
            .map(|i| {
                let t = (i as f64) / sr;
                gain * (0.45 * (TAU * 180.0 * t).sin()
                    + 0.30 * (TAU * 1_250.0 * t).cos()
                    + 0.25 * (TAU * 4_600.0 * t).sin())
            })
            .collect()
    }

    #[test]
    fn test_preserved_hybrid_degenerate_zero_tank_and_crossbar_guards() {
        let runner = TrainRunner::cpu();
        let sr = 48_000.0_f64;
        let base = SonaModelF64::new(sr);

        // 1. Short frames <= MIN_SOLVE_FRAMES (32) -> Ok(None).
        let short = vec![0.1_f64; 32];
        let short_pairs = StereoTrainingPairs {
            in_l: &short,
            in_r: &short,
            target_l: &short,
            target_r: &short,
        };
        assert!(
            solve_preserved_spectral_bus_hybrid(
                &runner,
                &base,
                &short_pairs,
                0,
                1_000.0,
                None,
                true,
            )
            .unwrap()
            .is_none()
        );

        // 2. Non-identity tank & crossbar gates -> Ok(None), while wet_scale == 0.0 -> dry identity.
        let sig = mk_test_signal(1_024, sr, 0.35);
        let pairs = StereoTrainingPairs {
            in_l: &sig,
            in_r: &sig,
            target_l: &sig,
            target_r: &sig,
        };
        let mut tank_mix = base.clone();
        tank_mix.tank_dry_mix = 0.5;
        assert!(!is_dry_identity_tank(&tank_mix));
        assert!(
            solve_preserved_spectral_bus_hybrid(
                &runner, &tank_mix, &pairs, 64, 1_000.0, None, true,
            )
            .unwrap()
            .is_none()
        );

        let mut tank_wet = base.clone();
        tank_wet.op_t_wet_scale = 0.3;
        tank_wet.transport_quads[0].wet_tap_l[0] = 0.2;
        assert!(!is_dry_identity_tank(&tank_wet));
        assert!(
            solve_preserved_spectral_bus_hybrid(
                &runner, &tank_wet, &pairs, 64, 1_000.0, None, true,
            )
            .unwrap()
            .is_none()
        );

        let mut tank_zero_wet = tank_wet.clone();
        tank_zero_wet.op_t_wet_scale = 0.0;
        assert!(is_dry_identity_tank(&tank_zero_wet));
        assert!(
            solve_preserved_spectral_bus_hybrid(
                &runner,
                &tank_zero_wet,
                &pairs,
                64,
                1_000.0,
                None,
                true,
            )
            .unwrap()
            .is_some()
        );

        let mut crossbar = base.clone();
        crossbar.opt_to_lr[0][0] = 0.1;
        assert!(
            solve_preserved_spectral_bus_hybrid(
                &runner, &crossbar, &pairs, 64, 1_000.0, None, true,
            )
            .unwrap()
            .is_none()
        );

        // 3. Zero input -> finite weights without NaN/Inf.
        let zeros = vec![0.0_f64; 1_024];
        let zero_pairs = StereoTrainingPairs {
            in_l: &zeros,
            in_r: &zeros,
            target_l: &zeros,
            target_r: &zeros,
        };
        let z_res = solve_preserved_spectral_bus_hybrid(
            &runner,
            &base,
            &zero_pairs,
            64,
            1_500.0,
            None,
            true,
        )
        .unwrap()
        .expect("zero input returns finite model");
        assert!(z_res.fir_l.iter().all(|v| v.is_finite()));
        assert!(z_res.w_ro.iter().flatten().all(|v| v.is_finite()));
    }

    #[test]
    fn test_preserved_hybrid_tier_override_kautz_bgamma_and_off48k_parity() {
        let runner = TrainRunner::cpu();
        let sr = 48_000.0_f64;

        // 1. Broadband input + tier_overrides[0] disabling Kautz pair 0 (b_gamma == 0.0) while
        //    top-level Ultra has Kautz pair 0 enabled (b_gamma == 0.39).
        let mut bb = vec![0.0_f64; 4_096];
        let mut rng = 0x9E37_79B9_7F4A_7C15_u64;
        for (i, dst) in bb.iter_mut().enumerate() {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            let white = ((rng >> 11) as f64 / ((1_u64 << 53) as f64)) * 2.0 - 1.0;
            let t = (i as f64) / sr;
            *dst = 0.18 * white + 0.14 * (TAU * 220.0 * t).sin() + 0.10 * (TAU * 2_400.0 * t).sin();
        }
        let mut rich = SonaModelF64::new(sr);
        rich.active_fir_taps = 64;
        rich.active_kautz_pairs = 2;
        rich.pre_conv_u_gain = [0.6, 0.6];
        rich.direct_s2_u_gain = [0.25, 0.25];
        rich.fir_l[0] = 0.8;
        rich.fir_l[1] = -0.35;
        rich.fir_r[0] = 0.8;
        rich.fir_r[1] = -0.35;
        rich.core_quads[0].adaa_drive[0] = 2.0;
        rich.core_quads[0].out_gain[0] = 0.5;
        rich.w_ro[0][6] = 0.18;
        rich.w_ro[0][7] = 0.18;
        rich.core_quads[5].adaa_drive[0] = 1.5;
        rich.core_quads[5].out_gain[0] = 0.4;
        rich.w_ro[20][6] = 0.25;
        rich.w_ro[20][7] = 0.25;
        rich.kautz[0] = KautzPairF64 {
            r_low: 0.92,
            theta: 0.15,
            b_gamma: 0.39,
            c_re_l: 0.15,
            c_im_l: -0.05,
            c_re_r: 0.15,
            c_im_r: -0.05,
            onset_delay_samp: 8,
            c_cross: 0.0,
        };
        let mut lite_ovr = dnam_train::TierReadoutPrefixF64 {
            pre_conv_u_gain: [0.9, 0.9],
            direct_s2_u_gain: [0.0, 0.0],
            ..dnam_train::TierReadoutPrefixF64::default()
        };
        lite_ovr.fir_l[2] = 0.45;
        lite_ovr.fir_r[2] = 0.45;
        lite_ovr.w_ro[0][6] = 0.35;
        lite_ovr.w_ro[0][7] = 0.35;
        rich.tier_overrides[0] = Some(Box::new(lite_ovr));
        rich.prefix_override_needed = [false, true, true, true];

        let (rich_l, rich_r) = render_ultra_stereo_f64(
            &StereoTrainingPairs {
                in_l: &bb,
                in_r: &bb,
                target_l: &bb,
                target_r: &bb,
            },
            &rich,
        )
        .unwrap();
        let bb_pairs = StereoTrainingPairs {
            in_l: &bb,
            in_r: &bb,
            target_l: &rich_l,
            target_r: &rich_r,
        };
        let hyd_rich = solve_preserved_spectral_bus_hybrid(
            &runner, &rich, &bb_pairs, 128, 1_800.0, None, false,
        )
        .unwrap()
        .expect("rich override hybrid built");
        let render_lite = |m: &SonaModelF64| -> Vec<f64> {
            let bin = encode_model_to_dnam_bin(
                m,
                Pass5EmitConfig {
                    calibrate_lufs_trims: false,
                    ..Pass5EmitConfig::default()
                },
            )
            .unwrap();
            let mut vm =
                SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(&bin, Tier::Lite, sr as f32)
                    .unwrap();
            let lat = vm.get_latency_samples();
            let mut pl: Vec<f32> = bb.iter().map(|&v| v as f32).collect();
            pl.resize(bb.len() + lat, 0.0);
            let (mut ol, mut or) = (vec![0.0_f32; pl.len()], vec![0.0_f32; pl.len()]);
            vm.process_block(&pl, &pl, &mut ol, &mut or).unwrap();
            ol[lat..lat + bb.len()]
                .iter()
                .copied()
                .map(f64::from)
                .collect()
        };
        let bl_lite = render_lite(&rich);
        let hl_lite = render_lite(&hyd_rich);
        let nmse_db = |a: &[f64], b: &[f64]| -> f64 {
            let (mut e, mut s) = (0.0_f64, 0.0_f64);
            for i in 256..a.len().min(b.len()) {
                e += (a[i] - b[i]).powi(2);
                s += b[i].powi(2);
            }
            10.0 * (e / s.max(1e-18)).log10()
        };
        let lite_nmse_db = nmse_db(&hl_lite, &bl_lite);
        assert!(
            lite_nmse_db < -35.0,
            "Lite NMSE degraded with tier_overrides[0].kautz_b_gamma[0] == 0: lite_nmse_db={lite_nmse_db:.2}"
        );

        // 2. Off-48kHz parity (44.1 kHz CaseB and 96 kHz HighSrKaiser) on causal >= 2-sample
        //    delayed audio-band pre_conv FIR model (`-24 dB/oct` 10 kHz cascaded LP).
        for sr_host in [44_100.0_f64, 96_000.0_f64] {
            let mut lp_s = [0.0_f64; 4];
            let lp_alpha = 1.0 - (-core::f64::consts::TAU * 10_000.0 / sr_host).exp();
            let in_host: Vec<f64> = bb[..2_048]
                .iter()
                .map(|&x| {
                    let mut v = x;
                    for s in &mut lp_s {
                        *s += lp_alpha * (v - *s);
                        v = *s;
                    }
                    v
                })
                .collect();
            let mut base_host = SonaModelF64::new(sr_host);
            base_host.active_fir_taps = 48;
            base_host.pre_conv_u_gain = [0.8, 0.8];
            base_host.fir_l[2] = 0.7;
            base_host.fir_l[5] = -0.25;
            base_host.fir_r[2] = 0.7;
            base_host.fir_r[5] = -0.25;
            let render_tier_host = |m: &SonaModelF64, tier: Tier| -> (Vec<f64>, Vec<f64>) {
                let bin = encode_model_to_dnam_bin(
                    m,
                    Pass5EmitConfig {
                        calibrate_lufs_trims: false,
                        ..Pass5EmitConfig::default()
                    },
                )
                .unwrap();
                let mut vm =
                    SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(&bin, tier, sr_host as f32)
                        .unwrap();
                let lat = vm.get_latency_samples();
                let mut pl: Vec<f32> = in_host.iter().map(|&v| v as f32).collect();
                pl.resize(in_host.len() + lat, 0.0);
                let (mut ol, mut or) = (vec![0.0_f32; pl.len()], vec![0.0_f32; pl.len()]);
                vm.process_block(&pl, &pl, &mut ol, &mut or).unwrap();
                (
                    ol[lat..lat + in_host.len()]
                        .iter()
                        .copied()
                        .map(f64::from)
                        .collect(),
                    or[lat..lat + in_host.len()]
                        .iter()
                        .copied()
                        .map(f64::from)
                        .collect(),
                )
            };
            let (tgt_l, tgt_r) = render_tier_host(&base_host, Tier::Ultra);
            let pairs_host = StereoTrainingPairs {
                in_l: &in_host,
                in_r: &in_host,
                target_l: &tgt_l,
                target_r: &tgt_r,
            };
            let hyd_host = solve_preserved_spectral_bus_hybrid(
                &runner,
                &base_host,
                &pairs_host,
                128,
                2_500.0,
                None,
                true,
            )
            .unwrap()
            .expect("off-48kHz hybrid built");
            let eval_host =
                SpectralBusUattEvaluator::new(&pairs_host, 128, sr_host, None, true, false)
                    .unwrap();
            let s_hyd = eval_host.eval_vm_all_tier_scores(&hyd_host).unwrap();
            let (bl_h, _) = render_tier_host(&base_host, Tier::Lite);
            let (hl_h, _) = render_tier_host(&hyd_host, Tier::Lite);
            let (hu_h, _) = render_tier_host(&hyd_host, Tier::Ultra);
            let lite_h_db = nmse_db(&hl_h, &bl_h);
            let ultra_h_db = nmse_db(&hu_h, &tgt_l);
            assert!(
                all_tiers_finite(s_hyd)
                    && s_hyd[0] < -10.0
                    && s_hyd[3] < 0.0
                    && lite_h_db < -30.0
                    && ultra_h_db < -30.0,
                "off-48kHz ({sr_host} Hz) preserved_hybrid parity failed: s_hyd={s_hyd:?}, lite_nmse={lite_h_db:.2}dB, ultra_nmse={ultra_h_db:.2}dB"
            );
        }
    }

    #[test]
    fn test_polish_and_uatt_gate_control_leverage_anchor_preservation() {
        let runner = TrainRunner::cpu();
        let sr = 48_000.0_f64;
        let n = 1_024_usize;
        let warmup = 128_usize;
        let in_l = mk_test_signal(n, sr, 0.35);

        // Build anchored nonlinear model on lane 1 with populated tier_overrides.
        let mut base = SonaModelF64::new(sr);
        base.active_fir_taps = 16;
        base.direct_s2_u_gain = [0.6, 0.6];
        base.core_quads[0].svf_g[1] = 0.25;
        base.core_quads[0].svf_k[1] = 0.8;
        base.core_quads[0].tone_dir[1] = 1.0;
        base.core_quads[0].in_mid_weight[1] = 1.0;
        base.core_quads[0].adaa_drive[1] = 1.6;
        base.core_quads[0].out_gain[1] = 0.5;
        base.w_ro[1][6] = 0.14;
        base.w_ro[1][7] = 0.14;
        let mut ovr = dnam_train::TierReadoutPrefixF64 {
            direct_s2_u_gain: [0.6, 0.6],
            ..dnam_train::TierReadoutPrefixF64::default()
        };
        ovr.w_ro[1][6] = 0.14;
        ovr.w_ro[1][7] = 0.14;
        base.tier_overrides[3] = Some(Box::new(ovr));

        let (tgt_l, tgt_r) = render_ultra_stereo_f64(
            &StereoTrainingPairs {
                in_l: &in_l,
                in_r: &in_l,
                target_l: &in_l,
                target_r: &in_l,
            },
            &base,
        )
        .unwrap();
        let pairs = StereoTrainingPairs {
            in_l: &in_l,
            in_r: &in_l,
            target_l: &tgt_l,
            target_r: &tgt_r,
        };
        let gate_eval =
            SpectralBusUattEvaluator::new(&pairs, warmup, sr, None, true, false).unwrap();
        let base_scores = gate_eval.eval_vm_all_tier_scores(&base).unwrap();

        let mut anchor = ControlLeverageAnchor::default();
        anchor.active_lane_mask[1] = true;
        anchor.lane_floor_carrier_sq[1] = 0.25 * (1.6 * 1.6 + 0.5 * 0.5);
        anchor.lane_floor_readout_sq[1] = 0.25 * (0.14 * 0.14 * 2.0);
        anchor.anchor_weight = 0.05;

        // 1. Direct polish probe on `!pure_bus` anchored model preserves anchor & never regresses any tier > 0.25 dB.
        if let Some((pol_m, pol_s)) = polish_spectral_bus_nonlinear_residual(
            &runner,
            &gate_eval,
            &base,
            base_scores.map(|v| v + 0.5),
            base_scores,
            false,
            Some(&anchor),
        )
        .unwrap()
        {
            assert!(preserves_control_leverage_floors(Some(&anchor), &pol_m));
            for t in 0..4 {
                assert!(pol_s[t] <= base_scores[t] + SPECTRAL_BUS_MAX_ULTRA_REGRESS_DB);
            }
        }

        // 2. Degenerate polish with zero audio -> Ok(None).
        let zeros = vec![0.0_f64; n];
        let z_pairs = StereoTrainingPairs {
            in_l: &zeros,
            in_r: &zeros,
            target_l: &zeros,
            target_r: &zeros,
        };
        let z_eval =
            SpectralBusUattEvaluator::new(&z_pairs, warmup, sr, None, true, false).unwrap();
        let z_scores = z_eval.eval_vm_all_tier_scores(&base).unwrap();
        assert!(
            polish_spectral_bus_nonlinear_residual(
                &runner,
                &z_eval,
                &base,
                z_scores,
                z_scores,
                false,
                Some(&anchor),
            )
            .unwrap()
            .is_none()
        );

        // 3. Full `run_spectral_bus_uatt_gate` with anchor: preserves anchor floors if rejected or
        //    hybrid-committed, and never regresses any tier `0..4` > 0.25 dB.
        let mut gated = base.clone();
        let mut anchor_copy = anchor;
        let _ = run_spectral_bus_uatt_gate(
            &runner,
            &mut gated,
            &pairs,
            warmup,
            SpectralBusRepeatabilityOpts {
                pivot_hz: 1_200.0,
                skip_spectral_refine: false,
                repeatability: None,
                single_input: true,
                is_stereo: false,
                control_leverage_anchor: Some(&mut anchor_copy),
            },
        )
        .unwrap();
        let after_scores = gate_eval.eval_vm_all_tier_scores(&gated).unwrap();
        for t in 0..4 {
            assert!(after_scores[t] <= base_scores[t] + SPECTRAL_BUS_MAX_ULTRA_REGRESS_DB);
        }
        assert!(preserves_control_leverage_floors(
            Some(&anchor_copy),
            &gated
        ));
    }
}
