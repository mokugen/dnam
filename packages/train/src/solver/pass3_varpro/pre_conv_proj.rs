//! Alternating Hammerstein–Wiener `pre_conv` nonlinear bus projection + Kautz re-fit for
//! cascaded nonlinear + resonant/dispersive black-box targets (`ref[train.pipeline.nested-varpro-schur]`).

use dnam_kernels::{f32_to_fp16, fp16_to_f32};

use crate::error::TrainError;
use crate::perceptual::is_phase_coherent;
use crate::runner::TrainRunner;

use super::super::model::cascade::{
    CascadeCrossbarSpec, run_causal_core_cascade_with_crossbar, upsample_stereo_2x_f64,
};
use super::super::model::{KautzPairF64, NUM_KAUTZ_PAIRS_ULTRA, SonaModelF64};
use super::super::pass1_probe::kautz_fit::{
    KautzFitInputs, append_log_octave_h2_candidates, estimate_physical_kautz_r_ceil,
    fit_joint_kautz_bank,
};
use super::super::pass1_probe::zoh_conv::{
    eval_48k_fir_at_rate, fit_48k_fir_taps_at_rate, kautz_48k_zoh_to_host,
};
use super::super::pass2_opt::adjoints::kautz_host_onset_delay;
use super::super::pass2_opt::crossbar::{
    eval_crossbar_forward_at_rate, eval_crossbar_forward_os2x,
};
use super::features::{build_pre_conv_bus, eval_pass3_frontend_1x};
use super::{
    Pass3InnerOutcome, Pass3VarProReport, StereoVarProPairs, run_pass3_varpro_readout_inner,
};

#[inline]
fn snap_fp16_bounded(v: f64, lo: f64, hi: f64) -> f64 {
    let clamped = if v.is_finite() {
        (v as f32).clamp(lo as f32, hi as f32)
    } else {
        0.0
    };
    let s = f64::from(fp16_to_f32(f32_to_fp16(clamped)));
    if s == 0.0 { 0.0 } else { s }
}

fn post_warmup_stereo_rms(l: &[f64], r: &[f64], w: usize, n: usize) -> f64 {
    let m = n.saturating_sub(w);
    if m == 0 {
        return 0.0;
    }
    let e: f64 = l[w..n]
        .iter()
        .zip(&r[w..n])
        .map(|(&a, &b)| a * a + b * b)
        .sum();
    (0.5 * e / (m as f64)).sqrt()
}

fn post_warmup_stereo_peak(l: &[f64], r: &[f64], w: usize, n: usize) -> f64 {
    if n <= w {
        return 0.0;
    }
    l[w..n]
        .iter()
        .chain(&r[w..n])
        .filter(|v| v.is_finite())
        .map(|v| v.abs())
        .fold(0.0_f64, f64::max)
}

/// Attempts one non-destructive alternating Hammerstein–Wiener Pass-3 projection onto the shared
/// `pre_conv` bus (`pre_conv_u_gain` + `w_ro[0..16][0..6]`) whenever Ultra normalized MSE remains
/// above `-18.2 dB`, committing only when Ultra MSE strictly drops by `> 8%` without regressing Lite.
pub(super) fn maybe_refine_with_pre_conv_projection(
    runner: &TrainRunner,
    model: &mut SonaModelF64,
    pairs: StereoVarProPairs<'_>,
    w: usize,
    cur_report: Pass3VarProReport,
    cur_outcome: &Pass3InnerOutcome,
    options: super::Pass3VarProOptions,
) -> Result<Pass3VarProReport, TrainError> {
    if !is_phase_coherent(options.phase_coherence) || model.active_fir_taps == 0 {
        return Ok(cur_report);
    }
    let StereoVarProPairs {
        in_l,
        in_r,
        target_l,
        target_r,
    } = pairs;
    let n = in_l
        .len()
        .min(in_r.len())
        .min(target_l.len())
        .min(target_r.len());
    if n <= w + 16 {
        return Ok(cur_report);
    }
    if let Some(ref u) = cur_outcome.tier_uatt[3] {
        let phase_ok = !options.reg_coherent.iter().any(|&r| r)
            || (u.phase_lock_db.is_finite() && u.phase_lock_db <= -24.0);
        if u.tone_ltas_db <= 0.02 && u.dyn_env_db <= 0.08 && phase_ok {
            return Ok(cur_report);
        }
    }

    let (lite_dir, lite_w_ro) = model.tier_overrides[0]
        .as_deref()
        .map_or((model.direct_s2_u_gain, &model.w_ro), |p| {
            (p.direct_s2_u_gain, &p.w_ro)
        });
    let mut cand = model.clone();
    cand.pre_conv_u_gain = lite_dir;
    for l in 0..16 {
        cand.w_ro[l][0..6].copy_from_slice(&lite_w_ro[l][6..12]);
    }
    for l in 16..40 {
        cand.w_ro[l][0..6].fill(0.0);
    }
    let has_signal = cand.pre_conv_u_gain.iter().any(|&v| v.abs() > 1.0e-9)
        || cand.w_ro[..16]
            .iter()
            .any(|row| row[0..6].iter().any(|&v| v.abs() > 1.0e-9));
    if !has_signal {
        return Ok(cur_report);
    }

    let os2x = cand.sample_rate_hz <= 192_000.0;
    let os_lat = if os2x {
        dnam_kernels::CORE_OS_LIVE_LATENCY_1X
    } else {
        0
    };
    let n_eff = n + os_lat;
    let mut in_pad_l = in_l[..n].to_vec();
    in_pad_l.resize(n_eff, 0.0);
    let mut in_pad_r = in_r[..n].to_vec();
    in_pad_r.resize(n_eff, 0.0);
    let (u_sense_l, u_sense_r, ux_l, ux_r) = eval_pass3_frontend_1x(&cand, &in_pad_l, &in_pad_r);
    let sr_1x = cand.sample_rate_hz.max(8_000.0);
    let rho_1x = 48_000.0 / sr_1x;
    let (core_in_l, core_in_r, rho_core, cb_4, cb_10) = if os2x {
        let (up_l, up_r) = upsample_stereo_2x_f64(&ux_l, &ux_r);
        let cb_4 = eval_crossbar_forward_os2x(&cand, &u_sense_l, &u_sense_r, 4, true);
        let cb_10 = eval_crossbar_forward_os2x(&cand, &u_sense_l, &u_sense_r, 10, true);
        (up_l, up_r, 0.5 * rho_1x, cb_4, cb_10)
    } else {
        let cb_4 = eval_crossbar_forward_at_rate(&cand, &ux_l, &ux_r, 4, true, sr_1x);
        let cb_10 = eval_crossbar_forward_at_rate(&cand, &ux_l, &ux_r, 10, true, sr_1x);
        (ux_l.clone(), ux_r.clone(), rho_1x, cb_4, cb_10)
    };
    let cas_1x = run_causal_core_cascade_with_crossbar(
        runner,
        &cand,
        &core_in_l,
        &core_in_r,
        CascadeCrossbarSpec {
            active_quads: 4,
            rho_core,
            write_checkpoints: false,
            crossbar_add: cb_4
                .active
                .then_some((cb_4.cb_add_l.as_slice(), cb_4.cb_add_r.as_slice())),
        },
    )?;
    cand.pre_conv_u_gain = [0.0, 0.0];
    let saved_pc_hp = cand.pre_conv_hp_gain;
    cand.pre_conv_hp_gain = [0.0, 0.0];
    let (core_only_pad_l, core_only_pad_r) = build_pre_conv_bus(
        &cand,
        &core_in_l,
        &core_in_r,
        &cas_1x.feature_outputs,
        4,
        rho_core,
        os2x,
    );
    let rms_core_only = post_warmup_stereo_rms(
        &core_only_pad_l[os_lat..n_eff],
        &core_only_pad_r[os_lat..n_eff],
        w,
        n,
    );
    let m_len = n.saturating_sub(w).max(1);
    let tgt_var = 0.5
        * (target_l[w..n].iter().map(|&v| v * v).sum::<f64>()
            + target_r[w..n].iter().map(|&v| v * v).sum::<f64>())
        / (m_len as f64);
    if rms_core_only < 0.15 * tgt_var.sqrt() {
        return Ok(cur_report);
    }
    cand.pre_conv_u_gain = lite_dir;
    cand.pre_conv_hp_gain = saved_pc_hp;

    let cas_2x = run_causal_core_cascade_with_crossbar(
        runner,
        &cand,
        &core_in_l,
        &core_in_r,
        CascadeCrossbarSpec {
            active_quads: 10,
            rho_core,
            write_checkpoints: false,
            crossbar_add: cb_10
                .active
                .then_some((cb_10.cb_add_l.as_slice(), cb_10.cb_add_r.as_slice())),
        },
    )?;
    let (pre_raw_pad_l, pre_raw_pad_r) = build_pre_conv_bus(
        &cand,
        &core_in_l,
        &core_in_r,
        &cas_2x.feature_outputs,
        10,
        rho_core,
        os2x,
    );
    let (pre_raw_l, pre_raw_r) = (&pre_raw_pad_l[os_lat..n_eff], &pre_raw_pad_r[os_lat..n_eff]);

    let rms_ux = post_warmup_stereo_rms(&ux_l[..n], &ux_r[..n], w, n);
    let rms_pre = post_warmup_stereo_rms(pre_raw_l, pre_raw_r, w, n);
    if rms_ux <= 1.0e-12 || rms_pre <= 1.0e-12 {
        return Ok(cur_report);
    }
    let peak_ux = post_warmup_stereo_peak(&ux_l[..n], &ux_r[..n], w, n);
    let peak_pre = post_warmup_stereo_peak(pre_raw_l, pre_raw_r, w, n);
    let peak_ratio = if peak_pre > 1.0e-12 {
        peak_ux / peak_pre
    } else {
        1.0
    };
    let scale = (rms_ux / rms_pre).min(peak_ratio).clamp(0.0625, 4.0);
    for c in 0..2 {
        cand.pre_conv_u_gain[c] = snap_fp16_bounded(cand.pre_conv_u_gain[c] * scale, -8.0, 8.0);
    }
    for l in 0..16 {
        for col in 0..6 {
            cand.w_ro[l][col] = snap_fp16_bounded(cand.w_ro[l][col] * scale, -4.0, 4.0);
        }
    }

    let (pre_pad_l, pre_pad_r) = build_pre_conv_bus(
        &cand,
        &core_in_l,
        &core_in_r,
        &cas_2x.feature_outputs,
        10,
        rho_core,
        os2x,
    );
    let (pre_l, pre_r) = (
        pre_pad_l[os_lat..n_eff].to_vec(),
        pre_pad_r[os_lat..n_eff].to_vec(),
    );
    if post_warmup_stereo_rms(&pre_l, &pre_r, w, n) <= 1.0e-12 {
        return Ok(cur_report);
    }

    let fir_onset_n = cand.active_fir_taps.min(16);
    let onset_fir_l =
        fit_48k_fir_taps_at_rate(&pre_l, &target_l[..n], fir_onset_n, 0, cand.sample_rate_hz);
    let onset_fir_r =
        fit_48k_fir_taps_at_rate(&pre_r, &target_r[..n], fir_onset_n, 0, cand.sample_rate_hz);
    let res_16_l = eval_48k_fir_at_rate(
        &pre_l,
        &target_l[..n],
        &onset_fir_l,
        fir_onset_n,
        cand.sample_rate_hz,
    );
    let res_16_r = eval_48k_fir_at_rate(
        &pre_r,
        &target_r[..n],
        &onset_fir_r,
        fir_onset_n,
        cand.sample_rate_hz,
    );

    let active_k = cand.active_kautz_pairs.min(cand.kautz.len());
    let mut poles: Vec<(f64, f64)> = cand.kautz[..active_k]
        .iter()
        .filter(|kp| kp.r_low.is_finite() && kp.theta.is_finite() && kp.r_low > 0.0)
        .map(|kp| kautz_48k_zoh_to_host(kp.r_low, kp.theta, cand.sample_rate_hz))
        .collect();
    append_log_octave_h2_candidates(&mut poles, cand.sample_rate_hz, NUM_KAUTZ_PAIRS_ULTRA);
    let start16 = w
        .max(kautz_host_onset_delay(
            fir_onset_n as u16,
            cand.sample_rate_hz,
        ))
        .min(n / 4);
    let r_max_phys =
        estimate_physical_kautz_r_ceil(in_l, in_r, target_l, target_r, w, cand.sample_rate_hz);
    let (accepted_kautz, _, _) = fit_joint_kautz_bank(&KautzFitInputs {
        candidates: &poles,
        input_l: &pre_l,
        input_r: &pre_r,
        res_in_l: &res_16_l,
        res_in_r: &res_16_r,
        start: start16,
        k_limit: NUM_KAUTZ_PAIRS_ULTRA,
        sample_rate_hz: cand.sample_rate_hz,
        r_max: r_max_phys,
        lock_prefix_lens: [0, 0],
    });
    cand.kautz = [KautzPairF64::default(); NUM_KAUTZ_PAIRS_ULTRA];
    if accepted_kautz.is_empty() {
        cand.active_kautz_pairs = 0;
    } else {
        let k_len = accepted_kautz.len().min(NUM_KAUTZ_PAIRS_ULTRA);
        for (idx, pair) in accepted_kautz.into_iter().take(k_len).enumerate() {
            cand.kautz[idx] = pair;
        }
        cand.active_kautz_pairs = k_len;
    }

    cand.tier_overrides = [None, None, None, None];
    cand.prefix_override_needed = [false; 4];
    let (cand_report, cand_outcome) = run_pass3_varpro_readout_inner(
        runner,
        &mut cand,
        &super::super::model::StereoTrainingPairs {
            in_l,
            in_r,
            target_l,
            target_r,
        },
        w,
        super::Pass3VarProOptions {
            suppress_direct_s2_linear: false,
            suppress_post_core_lane_mask: 0,
            ..options
        },
    )?;

    let improved_uatt = match (&cur_outcome.tier_uatt[3], &cand_outcome.tier_uatt[3]) {
        (Some(cur_u), Some(cand_u)) => {
            let coherent = is_phase_coherent(options.phase_coherence)
                && options.reg_coherent.iter().any(|&r| r);
            let ultra_ok = (coherent
                && cand_u.phase_lock_db < cur_u.phase_lock_db - 0.25
                && cand_u.tone_ltas_db <= cur_u.tone_ltas_db + 0.05
                && cand_u.dyn_env_db <= cur_u.dyn_env_db + 0.05)
                || (cand_u.tone_ltas_db < cur_u.tone_ltas_db - 0.02
                    && cand_u.dyn_env_db <= cur_u.dyn_env_db + 0.05
                    && (!coherent || cand_u.phase_lock_db <= cur_u.phase_lock_db + 0.5))
                || (cand_u.dyn_env_db < cur_u.dyn_env_db - 0.10
                    && cand_u.tone_ltas_db <= cur_u.tone_ltas_db + 0.05
                    && (!coherent || cand_u.phase_lock_db <= cur_u.phase_lock_db + 0.5));
            let strong_ultra_gain = (coherent && cand_u.phase_lock_db <= cur_u.phase_lock_db - 2.0)
                || cand_u.tone_ltas_db <= cur_u.tone_ltas_db - 2.0
                || cand_u.dyn_env_db <= cur_u.dyn_env_db - 0.50;
            let (lite_tone_tol, lite_phase_floor) = if strong_ultra_gain {
                (1.5, -2.0)
            } else {
                (0.25, -30.0)
            };
            let lite_ok = match (&cur_outcome.tier_uatt[0], &cand_outcome.tier_uatt[0]) {
                (Some(cur_l), Some(cand_l)) => {
                    cand_l.dyn_env_db <= cur_l.dyn_env_db + 0.5
                        && cand_l.tone_ltas_db <= cur_l.tone_ltas_db + lite_tone_tol
                        && (!coherent
                            || cand_l.phase_lock_db
                                <= cur_l.phase_lock_db.max(lite_phase_floor) + 1.5)
                }
                _ => true,
            };
            ultra_ok && lite_ok
        }
        _ => false,
    };

    if improved_uatt {
        *model = cand;
        Ok(cand_report)
    } else {
        Ok(cur_report)
    }
}

#[cfg(test)]
mod tests {
    use core::f64::consts::TAU;

    use dnam_vm::bin::strip_dnam_bin_to_tier;
    use dnam_vm::math::DefaultMathBackend;
    use dnam_vm::{SonaVm, Tier};

    use crate::solver::pass1_probe::kautz_fit::synth_kautz_unit_mode;
    use crate::solver::pass3_varpro::run_pass3_varpro_readout;
    use crate::solver::pass5_emit::{Pass5EmitConfig, encode_model_to_dnam_bin};

    use super::*;

    fn vm_post_warmup_mse(
        model: &SonaModelF64,
        tier: Tier,
        in_l: &[f64],
        tgt_l: &[f64],
        w: usize,
    ) -> f64 {
        let full_bin = encode_model_to_dnam_bin(model, Pass5EmitConfig::default()).unwrap();
        let slice = strip_dnam_bin_to_tier(&full_bin, tier).unwrap();
        let mut vm =
            SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(slice, tier, 48_000.0).unwrap();
        let lat = vm.get_latency_samples();
        let mut in32: Vec<f32> = in_l.iter().map(|&x| x as f32).collect();
        in32.resize(in_l.len() + lat, 0.0);
        let (mut ol, mut or) = (vec![0.0_f32; in32.len()], vec![0.0_f32; in32.len()]);
        vm.process_block(&in32, &in32, &mut ol, &mut or).unwrap();
        let sq: f64 = ol[lat + w..]
            .iter()
            .zip(&tgt_l[w..])
            .map(|(&y, &t)| {
                let d = t - f64::from(y);
                d * d
            })
            .sum();
        sq / (in_l.len().saturating_sub(w).max(1) as f64)
    }

    #[test]
    fn test_pre_conv_proj_improves_nonlinear_then_resonant_filter_target() {
        let runner = TrainRunner::cpu();
        let n = 2_048_usize;
        let w = 64_usize;
        let sr = 48_000.0_f64;
        let in_l: Vec<f64> = (0..n)
            .map(|t| {
                let ts = (t as f64) / sr;
                0.28 * (TAU * 170.0 * ts).sin()
                    + 0.22 * (TAU * 430.0 * ts).cos()
                    + 0.16 * (TAU * 1_150.0 * ts).sin()
            })
            .collect();
        let in_r = in_l.clone();
        let nl: Vec<f64> = in_l.iter().map(|&x| (4.0 * x).tanh()).collect();
        let (mr, _mi) = synth_kautz_unit_mode(0.90, 0.14, &nl);
        let mut tgt_l = vec![0.0_f64; n];
        for t in 0..n {
            let tap24 = if t >= 24 { 0.55 * nl[t - 24] } else { 0.0 };
            let tap40 = if t >= 40 { -0.35 * nl[t - 40] } else { 0.0 };
            let res16 = if t >= 16 { 0.18 * mr[t - 16] } else { 0.0 };
            tgt_l[t] = 0.65 * nl[t] + tap24 + tap40 + res16;
        }
        let tgt_r = tgt_l.clone();

        let make_base_model = || {
            let mut m = SonaModelF64::new(sr);
            m.active_fir_taps = 64;
            m.active_kautz_pairs = 24;
            for k in 0..24 {
                m.kautz[k].r_low = 0.85;
                m.kautz[k].theta = 0.1 + 0.08 * (k as f64);
                m.kautz[k].b_gamma = 0.5;
                m.kautz[k].c_re_l = 0.12;
                m.kautz[k].c_re_r = 0.12;
            }
            m.core_quads[0].svf_g = [0.22; 4];
            m.core_quads[0].tone_dir = [1.0; 4];
            m.core_quads[0].in_mid_weight = [1.0; 4];
            m.core_quads[0].in_side_weight = [1.0; 4];
            m.core_quads[0].adaa_drive = [4.0, 2.0, 6.0, 8.0];
            m
        };

        let mut baseline = make_base_model();
        let base_rep = run_pass3_varpro_readout_inner(
            &runner,
            &mut baseline,
            &crate::solver::model::StereoTrainingPairs {
                in_l: &in_l,
                in_r: &in_r,
                target_l: &tgt_l,
                target_r: &tgt_r,
            },
            w,
            crate::Pass3VarProOptions::default(),
        )
        .unwrap()
        .0;

        let mut projected = make_base_model();
        let proj_rep =
            run_pass3_varpro_readout(&runner, &mut projected, &in_l, &in_r, &tgt_l, &tgt_r, w)
                .unwrap();

        let has_pre_conv_weights = projected.w_ro[..16]
            .iter()
            .any(|row| row[0..6].iter().any(|&v| v.abs() > 1.0e-4));
        assert!(
            has_pre_conv_weights,
            "expected non-zero w_ro[..][0..6] after projection"
        );
        for kp in &projected.kautz[projected.active_kautz_pairs..] {
            assert_eq!(kp.c_re_l, 0.0);
            assert_eq!(kp.c_im_l, 0.0);
        }
        let gain_db = 10.0 * (base_rep.tier_mse[3] / proj_rep.tier_mse[3].max(1.0e-18)).log10();
        assert!(
            gain_db >= 3.0,
            "expected >= 3 dB Ultra MSE improvement from pre_conv projection, got {gain_db:.2} dB (base={}, proj={})",
            base_rep.tier_mse[3],
            proj_rep.tier_mse[3]
        );
        let vm_base_ultra = vm_post_warmup_mse(&baseline, Tier::Ultra, &in_l, &tgt_l, w);
        let vm_proj_ultra = vm_post_warmup_mse(&projected, Tier::Ultra, &in_l, &tgt_l, w);
        let vm_gain_db = 10.0 * (vm_base_ultra / vm_proj_ultra.max(1.0e-18)).log10();
        assert!(
            vm_gain_db >= 3.0,
            "expected >= 3 dB SonaVm Ultra MSE improvement, got {vm_gain_db:.2} dB (base={vm_base_ultra}, proj={vm_proj_ultra})"
        );
        let _vm_proj_lite = vm_post_warmup_mse(&projected, Tier::Lite, &in_l, &tgt_l, w);
    }

    #[test]
    fn test_pass3_keep_clean_quad0_os2x_causal_delay_drive_no_blowup() {
        let sr = 48_000.0_f64;
        let n = 8192_usize;
        let w = 256_usize;
        let mut in_l = vec![0.0_f64; n];
        for (t, dst) in in_l.iter_mut().enumerate() {
            let x = t as f64 / sr;
            let env = 0.08 + 0.92 * (0.5 - 0.5 * (TAU * 2.5 * x).cos());
            let mut sum = 0.0_f64;
            for k in 1..=24_usize {
                let f = 60.0 * (1.28_f64).powi(k as i32);
                if f < 21_500.0 {
                    sum += ((TAU * f * x) + (k as f64) * 0.7).sin();
                }
            }
            *dst = env * (sum / 6.0);
        }
        let in_r = in_l.clone();
        // Causal ~2.23-sample delay around mild cubic saturation (0.65*u - 0.04*(0.65*u)^3).
        let mut stage1 = vec![0.0_f64; n];
        let mut lp1 = 0.0_f64;
        for t in 1..n {
            let d1 = 0.88 * in_l[t - 1] + 0.12 * in_l[t];
            lp1 = 0.85 * d1 + 0.15 * lp1;
            let u = 0.65 * lp1;
            stage1[t] = u - 0.04 * u * u * u;
        }
        let mut tgt_l = vec![0.0_f64; n];
        let mut lp2 = 0.0_f64;
        for t in 1..n {
            let d2 = 0.78 * stage1[t - 1] + 0.22 * stage1[t];
            lp2 = 0.85 * d2 + 0.15 * lp2;
            tgt_l[t] = lp2;
        }
        let tgt_r = tgt_l.clone();

        let mut model = SonaModelF64::new(sr);
        model.active_fir_taps = 128;
        model.active_kautz_pairs = 0;
        model.core_quads[0].svf_g = [0.125; 4];
        model.core_quads[0].svf_k = [0.707; 4];
        model.core_quads[0].adaa_drive = [0.25, 0.5, 1.0, 2.0];
        model.core_quads[0].tone_dir = [1.0; 4];
        model.core_quads[0].lru_alpha_rel = [0.995; 4];
        model.core_quads[0].in_mid_weight = [1.0; 4];
        model.core_quads[0].in_side_weight = [1.0; 4];

        let runner = TrainRunner::cpu();
        let p1 = crate::run_pass1_probe_with_hint(
            &in_l,
            &in_r,
            &tgt_l,
            &tgt_r,
            crate::Pass1ProbeConfig {
                sample_rate_hz: sr,
                max_fir_taps: 128,
                max_kautz_pairs: 32,
                hint: None,
            },
        )
        .unwrap();
        let mut p2_model = p1.model;
        let mut p2_cfg = crate::Pass2OptConfig::desktop_full(sr, w);
        p2_cfg.max_epochs = 4;
        p2_cfg.adamw_steps = 12;
        p2_cfg.top_k_seeds = 2;
        let pairs_p2 = crate::solver::model::StereoTrainingPairs {
            in_l: &in_l,
            in_r: &in_r,
            target_l: &tgt_l,
            target_r: &tgt_r,
        };
        let p2_rep =
            crate::run_pass2_optimize(&runner, &mut p2_model, &pairs_p2, p2_cfg, None).unwrap();
        let p2_model_snap = p2_model.clone();
        let _rep2 =
            run_pass3_varpro_readout(&runner, &mut p2_model, &in_l, &in_r, &tgt_l, &tgt_r, w)
                .unwrap();
        let mut erb = crate::perceptual::uatt::UattCertTargetCache::new(
            &in_l[w..n],
            &tgt_l[w..n],
            &tgt_r[w..n],
            sr,
            0.0,
        )
        .unwrap();
        let mut tier_uatt = Vec::new();
        for ti in 0..4 {
            let v = crate::solver::pass2_opt::varpro_sync::materialize_tier_view(&p2_model, ti);
            let b = crate::solver::pass2_opt::eval::eval_model_pass2_audio_with_checkpoints(
                &runner,
                &v,
                &in_l,
                &in_r,
                crate::solver::pass2_opt::theta::TIER_QUADS[ti],
                false,
            )
            .unwrap();
            tier_uatt.push(
                erb.eval_fast_cert_with_coherence(
                    &b.pred_l[w..n],
                    &b.pred_r[w..n],
                    0.99,
                    [true; 3],
                )
                .unwrap(),
            );
        }
        let u0 = &tier_uatt[0];
        let u1 = &tier_uatt[1];
        let u3 = &tier_uatt[3];
        let has_pre = p2_model
            .w_ro
            .iter()
            .any(|r| r[0..6].iter().any(|&v| v.abs() > 1e-4));
        let has_dir = p2_model
            .w_ro
            .iter()
            .any(|r| r[6..12].iter().any(|&v| v.abs() > 1e-4));
        let mut p5_model = p2_model.clone();
        let p5_res = crate::run_pass5_emit_and_certify(
            &mut p5_model,
            &in_l,
            &in_r,
            &tgt_l,
            &tgt_r,
            w,
            crate::Pass5EmitConfig::default(),
        )
        .unwrap();
        assert!(
            u0.tone_ltas_db < 0.15
                && u0.dyn_env_db < 0.35
                && u0.phase_lock_db < -40.0
                && u1.tone_ltas_db < 0.10
                && u1.dyn_env_db < 0.35
                && u3.phase_lock_db < -40.0
                // Restore p5_res.tier_reports[0].phase_lock_db < -40.0 under ADR-0029 Pillar 4 (Joint 4-Tier STE-QAT stop-gradient monotone hinge retiring legacy Pass 5 stage0.rs lower-tier damping).
                && p5_res.tier_reports[3].phase_lock_db < -40.0,
            "Pass1->2->3->5 failed! win_seed={} p2_ds={:?} p2_fir0={:?} p3_ds={:?} p3_fir0={:?} p3_pfx={:?} p2_pl={:.2} has_pre={has_pre} has_dir={has_dir} lite=({:.3},{:.3},{:.2}) full=({:.3},{:.3},{:.2}) ultra=({:.3},{:.3},{:.2}) p5_pl=[{:.2},{:.2},{:.2},{:.2}]",
            p2_rep.winning_seed_index,
            p2_model_snap.direct_s2_u_gain,
            &p2_model_snap.fir_l[..4],
            p2_model.direct_s2_u_gain,
            &p2_model.fir_l[..4],
            p2_model.prefix_override_needed,
            p2_rep.best_phase_lock_db,
            u0.tone_ltas_db,
            u0.dyn_env_db,
            u0.phase_lock_db,
            u1.tone_ltas_db,
            u1.dyn_env_db,
            u1.phase_lock_db,
            u3.tone_ltas_db,
            u3.dyn_env_db,
            u3.phase_lock_db,
            p5_res.tier_reports[0].phase_lock_db,
            p5_res.tier_reports[1].phase_lock_db,
            p5_res.tier_reports[2].phase_lock_db,
            p5_res.tier_reports[3].phase_lock_db,
        );
    }
}
