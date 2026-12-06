#![forbid(unsafe_code)]
//! Tier 3 integration parity tests verifying off-`48 kHz` (`44.1 / 48 / 96 / 192 / >192 kHz`)
//! `Pass 1 -> Pass 3 -> Pass 5 -> SonaVm` realizable parity (`< -40 dB` `PhaseLock_dB`/ESR at
//! `44.1 / 48 / 96 / 192 kHz` and `CatmullRomFallback` above `192 kHz`).

use core::f64::consts::TAU;

use dnam_train::solver::pass1_probe::{Pass1ProbeConfig, run_pass1_probe_with_hint};
use dnam_train::solver::pass2_opt::eval::eval_model_pass2_audio;
use dnam_train::solver::pass3_varpro::{Pass3VarProOptions, run_pass3_varpro_readout_with_options};
use dnam_train::solver::pass5_emit::{
    Pass5EmitConfig, encode_model_to_dnam_bin, run_pass5_emit_and_certify,
};
use dnam_train::{SonaModelF64, StereoTrainingPairs, TrainRunner};
use dnam_vm::math::DefaultMathBackend;
use dnam_vm::{SonaVm, Tier};

fn make_stereo_bandlimited_noise(n: usize, sr: f64) -> (Vec<f64>, Vec<f64>) {
    let (mut s_l, mut s_r) = (0x1234_5678_9ABC_DEF0_u64, 0xFEDC_BA98_7654_3210_u64);
    let mut raw_l = vec![0.0_f64; n];
    let mut raw_r = vec![0.0_f64; n];
    for t in 0..n {
        s_l = s_l
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        s_r = s_r
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let nl = ((s_l >> 33) as f64) / ((1_u64 << 31) as f64) - 0.5;
        let nr = ((s_r >> 33) as f64) / ((1_u64 << 31) as f64) - 0.5;
        let ts = (t as f64) / sr;
        let tone_l = 0.18 * (TAU * 180.0 * ts).sin() + 0.14 * (TAU * 1_250.0 * ts + 0.3).cos();
        let tone_r = 0.16 * (TAU * 240.0 * ts + 0.4).sin() + 0.13 * (TAU * 1_650.0 * ts).cos();
        raw_l[t] = 0.35 * nl + tone_l;
        raw_r[t] = 0.32 * nr + tone_r;
    }
    (raw_l, raw_r)
}

fn render_vm_aligned(
    bin: &[u8],
    tier: Tier,
    sr_hz: f64,
    in_l: &[f64],
    in_r: &[f64],
) -> (Vec<f64>, Vec<f64>) {
    let n = in_l.len().min(in_r.len());
    let mut vm =
        SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(bin, tier, sr_hz as f32).unwrap();
    let lat = vm.get_latency_samples();
    let mut x_l: Vec<f32> = in_l[..n].iter().map(|&v| v as f32).collect();
    let mut x_r: Vec<f32> = in_r[..n].iter().map(|&v| v as f32).collect();
    x_l.resize(n + lat, 0.0);
    x_r.resize(n + lat, 0.0);
    let mut y_l = vec![0.0_f32; n + lat];
    let mut y_r = vec![0.0_f32; n + lat];
    vm.process_block(&x_l, &x_r, &mut y_l, &mut y_r).unwrap();
    (
        y_l[lat..lat + n].iter().map(|&v| f64::from(v)).collect(),
        y_r[lat..lat + n].iter().map(|&v| f64::from(v)).collect(),
    )
}

fn esr_db(tgt_l: &[f64], tgt_r: &[f64], pred_l: &[f64], pred_r: &[f64], w: usize) -> f64 {
    let n = tgt_l
        .len()
        .min(tgt_r.len())
        .min(pred_l.len())
        .min(pred_r.len());
    let sig: f64 = (w..n)
        .map(|t| tgt_l[t] * tgt_l[t] + tgt_r[t] * tgt_r[t])
        .sum();
    let err: f64 = (w..n)
        .map(|t| {
            let dl = tgt_l[t] - pred_l[t];
            let dr = tgt_r[t] - pred_r[t];
            dl * dl + dr * dr
        })
        .sum();
    10.0 * (err.max(1.0e-20) / sig.max(1.0e-20)).log10()
}

fn build_nonlinear_core_truth(sr_hz: f64, with_fir_and_kautz: bool) -> SonaModelF64 {
    let mut m = SonaModelF64::new(sr_hz);
    m.direct_s2_u_gain = [0.55, 0.42];
    m.direct_s2_hp_gain = [0.18, -0.14];
    m.ro_pole_48k = 0.85;
    m.core_quads[0].svf_g = [0.15, 0.30, 0.55, 0.95];
    m.core_quads[0].svf_k = [0.70, 0.85, 1.10, 1.40];
    m.core_quads[0].lru_alpha_rel = [0.85; 4];
    m.core_quads[0].lru_alpha_atk = [0.15, 0.30, 0.50, 0.70];
    m.core_quads[0].adaa_drive = [1.4, 1.0, 0.8, 0.6];
    m.core_quads[0].tone_dir = [0.50, 0.35, 0.25, 0.15];
    m.w_ro[0] = [
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.35, -0.22, 0.18, 0.12, 0.15, -0.10,
    ];
    m.w_ro[1] = [
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.22, 0.18, -0.14, 0.10, 0.08, 0.06,
    ];
    if with_fir_and_kautz {
        m.pre_conv_u_gain = [1.0, 1.0];
        m.active_fir_taps = 128;
        m.fir_l[8] = 0.28;
        m.fir_l[40] = -0.14;
        m.fir_l[72] = 0.11;
        m.fir_l[108] = -0.07;
        m.fir_r[8] = 0.24;
        m.fir_r[40] = -0.12;
        m.fir_r[72] = 0.09;
        m.fir_r[108] = -0.06;

        m.active_kautz_pairs = 2;
        m.kautz[0].r_low = 0.9985;
        m.kautz[0].theta = TAU * 420.0 / 48_000.0;
        m.kautz[0].b_gamma = (1.0_f64 - 0.9985 * 0.9985).sqrt();
        m.kautz[0].onset_delay_samp = 16;
        m.kautz[0].c_re_l = 0.035;
        m.kautz[0].c_im_l = -0.015;
        m.kautz[0].c_re_r = 0.028;
        m.kautz[0].c_im_r = 0.012;

        m.kautz[1].r_low = 0.96;
        m.kautz[1].theta = TAU * 1_800.0 / 48_000.0;
        m.kautz[1].b_gamma = (1.0_f64 - 0.96 * 0.96).sqrt();
        m.kautz[1].onset_delay_samp = 16;
        m.kautz[1].c_re_l = -0.06;
        m.kautz[1].c_im_l = 0.04;
        m.kautz[1].c_re_r = -0.05;
        m.kautz[1].c_im_r = -0.03;
    } else {
        // Explicit `active_fir_taps = 48` with zero target FIR taps (`c43_probe4`).
        m.active_fir_taps = 48;
        m.pre_conv_u_gain = [1.0, 1.0];
    }
    m
}

fn zero_readouts_for_pass3(truth: &SonaModelF64) -> SonaModelF64 {
    let mut m = truth.clone();
    m.direct_s2_u_gain = [0.0, 0.0];
    m.direct_s2_hp_gain = [0.0, 0.0];
    m.ro_pole_48k = 0.0;
    m.pre_conv_hp_gain = [0.0, 0.0];
    m.fir_l.fill(0.0);
    m.fir_r.fill(0.0);
    for row in &mut m.w_ro {
        row[6..12].fill(0.0);
    }
    m.tier_overrides = [None, None, None, None];
    m.prefix_override_needed = [false; 4];
    m
}

#[test]
fn test_pass3_non48k_zero_fir_realizable_vm_parity_c43_probe4() {
    let runner = TrainRunner::cpu();
    let rates = [44_100.0, 48_000.0, 96_000.0, 192_000.0, 256_000.0];

    for &sr in &rates {
        let n = 4_096_usize;
        let w = 256_usize;
        let (in_l, in_r) = make_stereo_bandlimited_noise(n, sr);
        let truth = build_nonlinear_core_truth(sr, false);
        let truth_bin = encode_model_to_dnam_bin(&truth, Pass5EmitConfig::default()).unwrap();
        let (tgt_l, tgt_r) = render_vm_aligned(&truth_bin, Tier::Ultra, sr, &in_l, &in_r);

        let mut cand = zero_readouts_for_pass3(&truth);
        if sr > 192_000.0 {
            cand.sample_rate_hz = sr;
        }
        let pairs = StereoTrainingPairs {
            in_l: &in_l,
            in_r: &in_r,
            target_l: &tgt_l,
            target_r: &tgt_r,
        };
        let p3_rep = run_pass3_varpro_readout_with_options(
            &runner,
            &mut cand,
            &pairs,
            w,
            Pass3VarProOptions::default(),
        )
        .unwrap();
        assert!(p3_rep.tier_mse.iter().all(|v| v.is_finite()));

        if sr <= 192_000.0 {
            assert!(
                (cand.sample_rate_hz - sr).abs() < 1.0,
                "expected cand.sample_rate_hz={sr}, got {}",
                cand.sample_rate_hz
            );
            let p5 = run_pass5_emit_and_certify(
                &mut cand,
                &in_l,
                &in_r,
                &tgt_l,
                &tgt_r,
                w,
                Pass5EmitConfig {
                    skip_monotone_repair: true,
                    calibrate_lufs_trims: false,
                    ..Pass5EmitConfig::default()
                },
            )
            .unwrap();
            assert!(
                p5.tier_reports[3].phase_lock_db < -40.0,
                "c43_probe4 @ {sr} Hz Ultra Pass5 phase_lock_db={:.2} >= -40 dB",
                p5.tier_reports[3].phase_lock_db
            );
            for tier in [Tier::Lite, Tier::Ultra] {
                let (pl, pr) = render_vm_aligned(&p5.dnam_bin, tier, sr, &in_l, &in_r);
                let db = esr_db(&tgt_l, &tgt_r, &pl, &pr, w);
                assert!(
                    db < -40.0,
                    "c43_probe4 @ {sr} Hz {tier:?} VM esr_db={db:.2} >= -40 dB"
                );
            }
        } else {
            let bin = encode_model_to_dnam_bin(&cand, Pass5EmitConfig::default()).unwrap();
            let (pl, pr) = render_vm_aligned(&bin, Tier::Ultra, sr, &in_l, &in_r);
            let db = esr_db(&tgt_l, &tgt_r, &pl, &pr, w);
            assert!(
                db < -40.0,
                "c43_probe4 @ {sr} Hz (>192k) VM esr_db={db:.2} >= -40 dB"
            );
        }
    }
}

#[test]
fn test_pass3_non48k_fir_and_kautz_realizable_vm_parity_c43_probe2() {
    let runner = TrainRunner::cpu();
    let rates = [44_100.0, 48_000.0, 96_000.0, 192_000.0, 256_000.0];

    for &sr in &rates {
        let scale = (sr / 48_000.0_f64).ceil() as usize;
        let n = (4_096 * scale.min(4)).max(4_096);
        let w = 512_usize.min(n / 4);
        let (in_l, in_r) = make_stereo_bandlimited_noise(n, sr);
        let truth = build_nonlinear_core_truth(sr, true);
        let truth_bin = encode_model_to_dnam_bin(&truth, Pass5EmitConfig::default()).unwrap();
        let (tgt_l, tgt_r) = render_vm_aligned(&truth_bin, Tier::Ultra, sr, &in_l, &in_r);

        let mut cand = zero_readouts_for_pass3(&truth);
        if sr > 192_000.0 {
            cand.sample_rate_hz = sr;
        }
        let pairs = StereoTrainingPairs {
            in_l: &in_l,
            in_r: &in_r,
            target_l: &tgt_l,
            target_r: &tgt_r,
        };
        let p3_rep = run_pass3_varpro_readout_with_options(
            &runner,
            &mut cand,
            &pairs,
            w,
            Pass3VarProOptions::default(),
        )
        .unwrap();
        assert!(p3_rep.tier_mse.iter().all(|v| v.is_finite()));

        if sr <= 192_000.0 {
            let p5 = run_pass5_emit_and_certify(
                &mut cand,
                &in_l,
                &in_r,
                &tgt_l,
                &tgt_r,
                w,
                Pass5EmitConfig {
                    skip_monotone_repair: true,
                    calibrate_lufs_trims: false,
                    ..Pass5EmitConfig::default()
                },
            )
            .unwrap();
            assert!(
                p5.tier_reports[3].phase_lock_db < -40.0,
                "c43_probe2 @ {sr} Hz Ultra Pass5 phase_lock_db={:.2} >= -40 dB",
                p5.tier_reports[3].phase_lock_db
            );
            let (pl, pr) = render_vm_aligned(&p5.dnam_bin, Tier::Ultra, sr, &in_l, &in_r);
            let db = esr_db(&tgt_l, &tgt_r, &pl, &pr, w);
            assert!(
                db < -40.0,
                "c43_probe2 @ {sr} Hz Ultra VM esr_db={db:.2} >= -40 dB"
            );
        } else {
            let bin = encode_model_to_dnam_bin(&cand, Pass5EmitConfig::default()).unwrap();
            let (pl, pr) = render_vm_aligned(&bin, Tier::Ultra, sr, &in_l, &in_r);
            let db = esr_db(&tgt_l, &tgt_r, &pl, &pr, w);
            assert!(
                db < -35.0,
                "c43_probe2 @ {sr} Hz (>192k CatmullRomFallback) VM esr_db={db:.2} >= -35 dB"
            );
        }
    }
}

fn eval_steep_450_800hz_bandpass(x: &[f64], sr_hz: f64) -> Vec<f64> {
    let r_hp450 = (-TAU * 450.0 / sr_hz).exp();
    let r_lp800 = (-TAU * 800.0 / sr_hz).exp();
    let (mut s_hp, mut s_lp) = ([0.0_f64; 8], [0.0_f64; 8]);
    let mut out = vec![0.0_f64; x.len()];
    for (i, &xv) in x.iter().enumerate() {
        let mut v = xv;
        for st in &mut s_hp {
            let lp = (1.0 - r_hp450) * v + r_hp450 * *st;
            *st = lp;
            v -= lp;
        }
        for st in &mut s_lp {
            *st = (1.0 - r_lp800) * v + r_lp800 * *st;
            v = *st;
        }
        out[i] = 3.5 * v;
    }
    out
}

#[test]
fn test_pass1_to_pass3_to_vm_steep_lti_450_800hz_across_rates() {
    let runner = TrainRunner::cpu();
    for &sr in &[44_100.0_f64, 48_000.0, 96_000.0, 192_000.0] {
        let scale = (sr / 48_000.0_f64).ceil() as usize;
        let n = (8_192 * scale.min(2)).max(8_192);
        let w = 512_usize;
        let mut in_l = vec![0.0_f64; n];
        let mut rng = 0x1357_2468_9ACE_BDF0_u64;
        for (i, dst) in in_l.iter_mut().enumerate() {
            rng = rng
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let white = ((rng >> 33) as f64) / ((1_u64 << 31) as f64) - 1.0;
            let t = (i as f64) / sr;
            let tone = 0.35 * (TAU * 550.0 * t).sin() + 0.25 * (TAU * 700.0 * t).cos();
            *dst = 0.45 * white + tone + if i == 64 { 0.7 } else { 0.0 };
        }
        let in_r = in_l.clone();
        let tgt_l = eval_steep_450_800hz_bandpass(&in_l, sr);
        let tgt_r = eval_steep_450_800hz_bandpass(&in_r, sr);

        let p1 = run_pass1_probe_with_hint(
            &in_l,
            &in_r,
            &tgt_l,
            &tgt_r,
            Pass1ProbeConfig {
                sample_rate_hz: sr,
                max_fir_taps: 128,
                max_kautz_pairs: 32,
                hint: None,
            },
        )
        .unwrap();
        assert!(
            p1.report.initial_esr_lin < 0.05,
            "Pass1 steep LTI @ {sr} Hz esr={:.4}",
            p1.report.initial_esr_lin
        );
        let mut model = p1.model;
        let pairs = StereoTrainingPairs {
            in_l: &in_l,
            in_r: &in_r,
            target_l: &tgt_l,
            target_r: &tgt_r,
        };
        let p3_rep = run_pass3_varpro_readout_with_options(
            &runner,
            &mut model,
            &pairs,
            w,
            Pass3VarProOptions::default(),
        )
        .unwrap();
        assert!(p3_rep.tier_mse[3].is_finite());

        let p2_buf = eval_model_pass2_audio(&runner, &model, &in_l, &in_r, 10).unwrap();
        let p5 = run_pass5_emit_and_certify(
            &mut model,
            &in_l,
            &in_r,
            &tgt_l,
            &tgt_r,
            w,
            Pass5EmitConfig {
                skip_monotone_repair: true,
                calibrate_lufs_trims: false,
                ..Pass5EmitConfig::default()
            },
        )
        .unwrap();
        let (vm_l, vm_r) = render_vm_aligned(&p5.dnam_bin, Tier::Ultra, sr, &in_l, &in_r);
        let parity_db = esr_db(p2_buf.pred_l(), p2_buf.pred_r(), &vm_l, &vm_r, w);
        assert!(
            parity_db < -40.0,
            "steep 450..800Hz Pass2/Pass3<->VM parity @ {sr} Hz parity_db={parity_db:.2} >= -40 dB"
        );
        assert!(
            p5.tier_reports[3].phase_lock_db < -10.0,
            "steep 450..800Hz Pass1->Pass3->VM @ {sr} Hz phase_lock_db={:.2} >= -10 dB",
            p5.tier_reports[3].phase_lock_db
        );
    }
}
