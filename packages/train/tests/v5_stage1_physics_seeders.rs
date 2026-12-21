#![forbid(unsafe_code)]
//! Fast (`< 15 s`) Stage-1 physics & intra-cell `VarPro` integration oracle suite verifying:
//! 1. Peak-seeded Gustavsen Relaxed-VF (`R-VF`) on clustered 4-peak resonant modes (mono + SIMO
//!    stereo, RHP pole reflection, `k >= 0.01`, monic fallback);
//! 2. Off-the-grid Sliding Frank-Wolfe (`SFW`) sub-sample 2-echo deconvolution (`0` rahmonic
//!    ghosts, `[1.0, max_lag]` host bounds, `|tau_i - tau_j| >= 0.75`, tier-range locking);
//! 3. `O(N log N)` FFT Cubic-IM Allpass Phase Tomography on `LR4` flat-magnitude pre-clip
//!    dispersion (`unexcited_odd_snr_db > 10 dB`, `L_0..L_1` `c_u = 1, c_lp = 0, c_bp = -2*k`,
//!    pure-LTI gating);
//! 4. Hann-corrected Jacobsen + `16`-pt Chirp-Z (`±0.002 Hz`) LFO super-resolution and
//!    cycle-skipping-free 1-D `Spectral-OT` pre-lock gated strictly on `mod_detected || zoh_detected`;
//! 5. Step-0 saddle-breaking `4x4` `Harmonic-VarPro` (`Atom S`, `1x/2x` + `Master 4x` binomial
//!    `d_al`, `3x3` `w_odd` rank drop) followed strictly by series `5x5` `Dynamic-VarPro`
//!    (`Atom D_0..D_3`, `dg_de != 0`, downward-gate `<= +1.5 dB` clamp, `stereo_link`, `L_0`
//!    subband split, and `0` false positives on stationary R1 multisine; `ADR-0030`,
//!    `verify[train.pipeline.physics-probe]`, `verify[train.pipeline.backbone-trajectory-opt]`).

use core::f64::consts::{PI, TAU};
use std::time::Instant;

use dnam_train::perceptual::env_ot::{SPECTRAL_OT_NUM_BINS, SpectralOtPlan};
use dnam_train::solver::booster::{
    DYNAMIC_VARPRO_GATE_MAX_PEAK_OCT, DYNAMIC_VARPRO_SERIES_TAU_S, DynamicVarProConfig,
    HarmonicVarProConfig, build_shape_s_basis_columns, evaluate_dynamic_varpro_gate,
    seed_model_harmonic_then_dynamic_varpro, seed_staggered_dynamic_stage,
    seed_strip_dynamic_varpro, set_strip_unity_passthrough, solve_shape_s_harmonic_varpro_lane,
};
use dnam_train::solver::eval::{SonaV5EvalConfig, eval_v5_model_forward};
use dnam_train::solver::model::{
    NUM_SPARSE_ER_TAPS_ULTRA, SonaV5ModelF64, SonaV5StripF64, SparseErTapF64, StereoTrainingPairs,
};
use dnam_train::solver::pooled::{
    PooledTpqMask, is_spectral_ot_gated_on, refine_pooled_tpq_spectral_ot_prelock,
};
use dnam_train::solver::seeders::seed_ssm_lfo_and_shimmer;
use dnam_train::solver::vector_fit::{
    BlaStimulusFraming, CoupledModalBiquadF64, ErbSpectrum2048, ErbVectorFitConfig,
    NUM_ERB_VF_BINS, SFW_MIN_TAP_SEPARATION_HOST, SfwDeconvConfig, WienerHammersteinSplitInput,
    build_erb_frequency_grid, estimate_erb_bla_spectrum_with_framing,
    eval_allpass_cascade_at_freqs, eval_post_modal_and_refl_at_bins,
    extract_er_via_sliding_frank_wolfe, factorize_wiener_hammerstein_spectra,
    fit_acoustic_erb_vector_fit, lock_sfw_taps_to_tier_range, relocate_poles_vector_fitting,
    relocate_poles_vector_fitting_stereo, seed_prominence_peak_poles,
    seed_strip_l0_l1_allpass_sections,
};
use dnam_vm::Tier;
use dnam_vm::bin::{DNBN_FLAG_SINGLE_INPUT, DNBN_FLAG_STEREO_OUT};

#[test]
fn oracle_clustered_four_peak_relaxed_vf_mono_and_simo_stereo() {
    let sr = 48_000.0;
    let freqs = build_erb_frequency_grid(sr, NUM_ERB_VF_BINS);
    // Four tightly clustered high-Q modes inside a single octave (`210..690 Hz`).
    let specs = [
        (210.0_f64, 0.08_f64, 0.35_f64, -0.25_f64),
        (315.0, 0.07, -0.30, 0.28),
        (465.0, 0.09, 0.26, 0.32),
        (690.0, 0.08, -0.24, -0.22),
    ];
    let biquads: Vec<CoupledModalBiquadF64> = specs
        .iter()
        .map(|&(fc, k, wlp, wbp)| CoupledModalBiquadF64 {
            log2_fc_hz: fc.log2(),
            k,
            b_gamma: 1.0,
            w_lp_l: wlp,
            w_lp_r: wlp * 0.88,
            w_bp_l: wbp,
            w_bp_r: wbp * 1.12,
        })
        .collect();
    let (h_l, h_r) = eval_post_modal_and_refl_at_bins([1.0, 1.0], &biquads, &[], &freqs, sr, sr);
    let weights = vec![1.0_f64; NUM_ERB_VF_BINS];

    let seeded = seed_prominence_peak_poles(&freqs, &h_l, &weights, sr, 4);
    assert_eq!(seeded.len(), 4);
    for p in &seeded {
        assert!(p.k >= 0.01 && p.g > 0.0);
    }

    let poles_mono = relocate_poles_vector_fitting(&freqs, &h_l, &weights, sr, 4, 4);
    let poles_stereo =
        relocate_poles_vector_fitting_stereo(&freqs, &h_l, &h_r, &weights, &weights, sr, 4, 4);
    assert_eq!(poles_mono.len(), 4);
    assert_eq!(poles_stereo.len(), 4);
    for p in poles_mono.iter().chain(&poles_stereo) {
        assert!(p.k >= 0.01 && p.g > 0.0, "unstable pole emitted: {p:?}");
    }
    for &(fc_true, _, _, _) in &specs {
        let best_rel = poles_stereo
            .iter()
            .map(|p| (2.0_f64.powf(p.log2_fc_hz) - fc_true).abs() / fc_true)
            .fold(f64::INFINITY, f64::min);
        assert!(
            best_rel < 0.03,
            "R-VF missed clustered peak {fc_true} Hz (best rel={best_rel:.4})"
        );
    }

    let spec = ErbSpectrum2048 {
        sample_rate_hz: sr,
        freqs_hz: freqs,
        h_l,
        h_r,
        weights,
        ir_l: Vec::new(),
        ir_r: Vec::new(),
    };
    let cfg = ErbVectorFitConfig {
        num_modal_biquads: 4,
        max_t_reflections: 0,
        core_os_delay_samples: 0.0,
        ..ErbVectorFitConfig::default()
    };
    let fit = fit_acoustic_erb_vector_fit(&spec, &cfg).unwrap();
    assert!(
        fit.complex_fit_err_db <= -50.0,
        "clustered 4-peak R-VF expected <= -50 dB, got {:.2} dB",
        fit.complex_fit_err_db
    );
}

#[test]
fn oracle_subsample_two_echo_sfw_zero_rahmonic_ghosts_and_tier_lock() {
    let sr = 48_000.0;
    let n = 512_usize;
    let mut ir_l = vec![0.0_f64; n];
    let mut ir_r = vec![0.0_f64; n];
    ir_l[0] = 1.0;
    ir_r[0] = 1.0;

    // Synthesize exact Catmull-Rom + 1-pole damped sub-sample echoes at 42.35 and 97.70.
    let add_echo = |dst_l: &mut [f64], dst_r: &mut [f64], tau: f64, gl: f64, gr: f64, fc: f64| {
        let d_int = tau.floor() as usize;
        let mu = tau - (d_int as f64);
        let m2 = mu * mu;
        let m3 = m2 * mu;
        let w = [
            -0.5 * mu + m2 - 0.5 * m3,
            1.0 - 2.5 * m2 + 1.5 * m3,
            0.5 * mu + 2.0 * m2 - 1.5 * m3,
            -0.5 * m2 + 0.5 * m3,
        ];
        let p = if fc > 0.0 {
            (-TAU * fc / sr).exp()
        } else {
            0.0
        };
        let start = d_int - 1;
        let mut y = 0.0_f64;
        for k in 0..48 {
            if start + k >= dst_l.len() {
                break;
            }
            let u = if k < 4 { w[k] } else { 0.0 };
            y = (1.0 - p) * u + p * y;
            dst_l[start + k] += gl * y;
            dst_r[start + k] += gr * y;
        }
    };
    add_echo(&mut ir_l, &mut ir_r, 42.35, 0.45, -0.35, 0.0);
    add_echo(&mut ir_l, &mut ir_r, 97.70, -0.30, 0.28, 2_800.0);

    let cfg = SfwDeconvConfig {
        min_lag_samples: 4,
        max_taps: 16,
        ..SfwDeconvConfig::default()
    };
    let t0 = Instant::now();
    let taps = extract_er_via_sliding_frank_wolfe(&ir_l, &ir_r, sr, &cfg);
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1_000.0;
    assert!(
        elapsed_ms < 25.0,
        "SFW 512-sample deconvolution unexpectedly slow: {elapsed_ms:.2} ms"
    );
    assert_eq!(taps.len(), 2, "expected exact 2 echoes, got {taps:?}");
    for (i, a) in taps.iter().enumerate() {
        assert!((1.0..=4_096.0).contains(&a.delay_samples_48k));
        for b in &taps[i + 1..] {
            assert!(
                (a.delay_samples_48k - b.delay_samples_48k).abs() >= SFW_MIN_TAP_SEPARATION_HOST
            );
        }
    }
    assert!(
        taps.iter()
            .any(|t| (t.delay_samples_48k - 42.35).abs() < 0.03)
    );
    assert!(
        taps.iter()
            .any(|t| (t.delay_samples_48k - 97.70).abs() < 0.03)
    );
    // Verify 0 cepstral rahmonic ghosts at 2*tau1, tau1+tau2, 2*tau2.
    for ghost in [84.70_f64, 140.05, 195.40] {
        assert!(
            taps.iter()
                .all(|t| (t.delay_samples_48k - ghost).abs() > 2.0)
        );
    }

    // Verify tier-range locking leaves Lite [0..16] untouched when writing Full [16..32].
    let mut bank = [SparseErTapF64::default(); NUM_SPARSE_ER_TAPS_ULTRA];
    bank[0] = SparseErTapF64 {
        delay_samples_48k: 15.25,
        gain_l: 0.22,
        gain_r: -0.18,
        damp_log2_fc_hz: 0.0,
    };
    let written = lock_sfw_taps_to_tier_range(&taps, &mut bank, Tier::Full);
    assert_eq!(written, 2);
    assert_eq!(bank[0].delay_samples_48k, 15.25);
    assert_eq!(bank[16], taps[0]);
    assert_eq!(bank[17], taps[1]);
}

#[test]
fn oracle_lr4_allpass_pre_clip_wh_tomography_and_pure_lti_gate() {
    let sr = 48_000.0;
    let period = 4_096_usize;
    let total = 2 * period;
    // True Schoukens odd-random multisine (1-of-4 odd bins omitted across 35 Hz..16 kHz, PRNG phases).
    let max_k = ((16_000.0 * (period as f64) / sr) as usize).min(period / 2 - 2);
    let mut rng = 0x5EED_A119_4800_1234_u64;
    let mut excited_bins = Vec::new();
    let odds: Vec<usize> = (3..=max_k).step_by(2).collect();
    for grp in odds.chunks(4) {
        if grp.len() == 4 && grp[0] >= 9 {
            rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            let omit = ((rng >> 33) as usize) % 4;
            for (j, &bin) in grp.iter().enumerate() {
                if j != omit {
                    excited_bins.push(bin);
                }
            }
        } else {
            excited_bins.extend_from_slice(grp);
        }
    }
    let mut dry_per = vec![0.0_f64; period];
    let inv_s = 0.64 / (excited_bins.len() as f64).sqrt();
    for &bin in &excited_bins {
        rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        let phase = ((rng >> 11) as f64) / ((1_u64 << 53) as f64) * TAU;
        let f = (bin as f64) * sr / (period as f64);
        for (i, dst) in dry_per.iter_mut().enumerate() {
            *dst += inv_s * (TAU * f * (i as f64) / sr + phase).cos();
        }
    }
    let mut dry = Vec::with_capacity(total);
    dry.extend_from_slice(&dry_per);
    dry.extend_from_slice(&dry_per);

    let apply_svf = |inp: &[f64], fc: f64, damp_k: f64, cu: f64, cbp: f64, clp: f64| -> Vec<f64> {
        let g = (PI * fc / sr).tan();
        let a1 = 1.0 / (1.0 + g * (g + damp_k));
        let a2 = g * a1;
        let a3 = g * a2;
        let (mut s1, mut s2) = (0.0_f64, 0.0_f64);
        inp.iter()
            .map(|&u| {
                let v3 = u - s2;
                let v1 = a1 * s1 + a2 * v3;
                let v2 = s2 + a2 * s1 + a3 * v3;
                s1 = 2.0 * v1 - s1;
                s2 = 2.0 * v2 - s2;
                cu * u + cbp * v1 + clp * v2
            })
            .collect()
    };

    // Flat-magnitude LR4 2nd-order allpass (1,200 Hz, k = sqrt(2)) -> soft-clipper -> 3.6 kHz cab.
    let k_ap = core::f64::consts::SQRT_2;
    let x_ap = apply_svf(&dry, 1_200.0, k_ap, 1.0, -2.0 * k_ap, 0.0);
    let x_nl: Vec<f64> = x_ap.iter().map(|&x| (2.8 * x).tanh()).collect();
    let wet_nl = apply_svf(&x_nl, 3_600.0, 1.1, 0.0, 0.0, 1.0);
    let wet_lti = apply_svf(&x_ap, 3_600.0, 1.1, 0.0, 0.0, 1.0);

    let framing = BlaStimulusFraming {
        period_fft_len: Some(period),
        sample_range: Some((period, total)),
        excited_bins: Some(excited_bins.clone()),
    };
    let spec_nl = estimate_erb_bla_spectrum_with_framing(
        &dry,
        &dry,
        &wet_nl,
        &wet_nl,
        sr,
        2_048,
        Some(&framing),
    )
    .unwrap();
    let wh_nl = factorize_wiener_hammerstein_spectra(&WienerHammersteinSplitInput {
        star_bla_spec: &spec_nl,
        aligned_audio: Some(StereoTrainingPairs {
            in_l: &dry,
            in_r: &dry,
            target_l: &wet_nl,
            target_r: &wet_nl,
        }),
        bla_framing: Some(&framing),
        anchor_bla_spectra: &[],
    })
    .unwrap();
    assert!(
        wh_nl.unexcited_odd_snr_db > 10.0,
        "expected unexcited odd SNR > 10 dB, got {:.2} dB",
        wh_nl.unexcited_odd_snr_db
    );
    assert!(
        wh_nl.split_active && !wh_nl.pre_allpass_sections.is_empty(),
        "LR4 pre-clip allpass must be recovered via FFT Cubic-IM tomography"
    );

    // Map onto L_0..L_1 and verify exact unit-magnitude allpass SVF parameterization.
    let mut strip = SonaV5StripF64::identity();
    seed_strip_l0_l1_allpass_sections(&mut strip, &wh_nl.pre_allpass_sections, sr, 1);
    let mut all_poles = Vec::new();
    for (stage_idx, sec) in wh_nl.pre_allpass_sections.iter().take(2).enumerate() {
        all_poles.extend_from_slice(&sec.a_poles);
        for l in 0..4 {
            let st = &strip.stages_l[stage_idx];
            assert!((st.c_u[l] - 1.0).abs() < 1.0e-12);
            assert!(st.c_lp[l].abs() < 1.0e-12);
            assert!((st.c_bp[l] + 2.0 * st.k[l]).abs() < 1.0e-10);
        }
    }
    let ap_resp = eval_allpass_cascade_at_freqs(&all_poles, &spec_nl.freqs_hz, sr);
    for &[re, im] in &ap_resp {
        assert!(((re * re + im * im).sqrt() - 1.0).abs() < 1.0e-9);
    }

    // Pure LTI allpass (no clipper) must gate tomography completely off.
    let spec_lti = estimate_erb_bla_spectrum_with_framing(
        &dry,
        &dry,
        &wet_lti,
        &wet_lti,
        sr,
        2_048,
        Some(&framing),
    )
    .unwrap();
    let wh_lti = factorize_wiener_hammerstein_spectra(&WienerHammersteinSplitInput {
        star_bla_spec: &spec_lti,
        aligned_audio: Some(StereoTrainingPairs {
            in_l: &dry,
            in_r: &dry,
            target_l: &wet_lti,
            target_r: &wet_lti,
        }),
        bla_framing: Some(&framing),
        anchor_bla_spectra: &[],
    })
    .unwrap();
    assert!(
        wh_lti.pre_allpass_sections.is_empty(),
        "pure LTI must gate off allpass tomography (snr={:.2} dB)",
        wh_lti.unexcited_odd_snr_db
    );
}

#[test]
fn oracle_jacobsen_chirp_z_lfo_and_spectral_ot_prelock_gating() {
    let sr = 48_000.0;
    let n_lfo = 48_000_usize; // 1.0 s -> DFT bin spacing 1.0 Hz, Chirp-Z resolves ±0.002 Hz.
    let f_true = 3.731_f64;
    let dry_lfo: Vec<f64> = (0..n_lfo)
        .map(|i| 0.5 * (TAU * 440.0 * (i as f64) / sr).sin())
        .collect();
    let wet_lfo: Vec<f64> = (0..n_lfo)
        .map(|i| {
            let t = (i as f64) / sr;
            let env = 0.65 + 0.30 * (TAU * f_true * t + 0.4).sin();
            dry_lfo[i] * env
        })
        .collect();
    let ssm = seed_ssm_lfo_and_shimmer(&wet_lfo, &wet_lfo, sr);
    assert!(
        (ssm.lfo_freqs_hz[0] - f_true).abs() <= 0.002,
        "Jacobsen+Chirp-Z LFO must clear ±0.002 Hz, got {:.5} Hz (true {f_true})",
        ssm.lfo_freqs_hz[0]
    );

    // 1-D Spectral-OT plan unimodality + strict mod_detected || zoh_detected gating.
    let plan = SpectralOtPlan::new(512, sr, SPECTRAL_OT_NUM_BINS, 1.0e-4).unwrap();
    let tone = |f_hz: f64| -> Vec<f64> {
        (0..1_024)
            .map(|i| 0.5 * (TAU * f_hz * (i as f64) / sr).sin())
            .collect()
    };
    let y_ref = tone(900.0);
    assert!(
        plan.loss_and_vjp(&tone(500.0), &y_ref, None).unwrap()
            > plan.loss_and_vjp(&tone(750.0), &y_ref, None).unwrap()
    );
    let n_ch = 1_024_usize;
    let dry_ch: Vec<f64> = (0..n_ch)
        .map(|i| {
            let t = (i as f64) / sr;
            0.5 * (TAU * 440.0 * t).sin() + 0.25 * (TAU * 710.0 * t).sin()
        })
        .collect();
    let eval_cfg = SonaV5EvalConfig {
        tier: Tier::Lite,
        sample_rate_hz: sr,
        oversample_factor: 1,
        ..SonaV5EvalConfig::default()
    };

    // Static model must gate Spectral-OT strictly off.
    let mut static_model = SonaV5ModelF64::new(sr);
    static_model.oversample_factor = 1;
    static_model.header_flags = DNBN_FLAG_SINGLE_INPUT;
    let static_mask = PooledTpqMask::from_model(&static_model, Tier::Lite, false, n_ch);
    assert!(!is_spectral_ot_gated_on(static_mask));
    let static_pre = refine_pooled_tpq_spectral_ot_prelock(
        &mut static_model,
        static_mask,
        StereoTrainingPairs {
            in_l: &dry_ch,
            in_r: &dry_ch,
            target_l: &dry_ch,
            target_r: &dry_ch,
        },
        &eval_cfg,
        32,
        8,
    )
    .unwrap();
    assert!(!static_pre.gated_on && static_pre.accepted_steps == 0);

    // ZOH model must gate Spectral-OT strictly on.
    let mut zoh_model = SonaV5ModelF64::new(sr);
    zoh_model.oversample_factor = 1;
    zoh_model.pooled_q.post_mix = 0.6;
    zoh_model.pooled_q.zoh_rate_hz = 6_000.0;
    let zoh_mask = PooledTpqMask::from_model(&zoh_model, Tier::Lite, false, n_ch);
    assert!(is_spectral_ot_gated_on(zoh_mask));

    // Cycle-skipping-free Op-T chorus delay/LFO lock via 1-D Spectral-OT.
    let mut target_model = SonaV5ModelF64::new(sr);
    target_model.oversample_factor = 1;
    target_model.header_flags = DNBN_FLAG_SINGLE_INPUT;
    target_model.g_di_lr = [0.65, 0.65];
    target_model.temporal_route.quad_uin_send = 1.0;
    target_model.transport_quads[0].delay_samples = [92.0, 118.0, 142.0, 170.0];
    target_model.transport_quads[0].lfo_rate_hz = 3.2;
    target_model.transport_quads[0].lfo_depths = [6.0, 0.0, 0.0, 0.0];
    target_model.transport_quads[0].g_loop = 0.25;
    target_model.transport_quads[0].input_gains = [0.75, 0.0, 0.0, 0.0];
    target_model.transport_quads[0].wet_tap_l = [0.55, 0.0, 0.0, 0.0];
    target_model.transport_quads[0].wet_tap_r = [0.55, 0.0, 0.0, 0.0];
    let y_tgt = eval_v5_model_forward(&target_model, &dry_ch, &dry_ch, &eval_cfg).unwrap();

    let mut perturbed = target_model.clone();
    perturbed.transport_quads[0].delay_samples[0] = 68.0;
    perturbed.transport_quads[0].lfo_rate_hz = 1.6;
    let mask = PooledTpqMask::from_model(&perturbed, Tier::Lite, false, n_ch);
    assert!(is_spectral_ot_gated_on(mask));
    let pre = refine_pooled_tpq_spectral_ot_prelock(
        &mut perturbed,
        mask,
        StereoTrainingPairs {
            in_l: &dry_ch,
            in_r: &dry_ch,
            target_l: &y_tgt.out_l,
            target_r: &y_tgt.out_r,
        },
        &eval_cfg,
        32,
        12,
    )
    .unwrap();
    assert!(
        pre.gated_on
            && pre.accepted_steps > 0
            && pre.final_spectral_ot < pre.initial_spectral_ot * 0.75
    );
}

#[test]
fn oracle_step0_harmonic_then_dynamic_varpro_and_multisine_guard() {
    let sr = 48_000.0;
    let n_h = 2_048_usize;
    let sig: Vec<f64> = (0..n_h)
        .map(|i| {
            let t = (i as f64) / sr;
            0.45 * (TAU * 190.0 * t).sin() + 0.30 * (TAU * 540.0 * t + 0.5).sin()
        })
        .collect();

    // 1. Harmonic-VarPro on Live 2x and Master 4x Box2 + high-drive 3x3 w_odd rank drop.
    for &master_4x in &[false, true] {
        let cols = build_shape_s_basis_columns(&sig, 0.95, master_4x);
        let target: Vec<f64> = (0..n_h)
            .map(|i| {
                let nl = (1.0 - 0.35) * cols[1][i] + 0.35 * cols[2][i] + 0.45 * cols[3][i];
                1.2 * (0.25 * cols[0][i] + 0.75 * nl) + 0.25
            })
            .collect();
        let cfg = HarmonicVarProConfig {
            sample_rate_core_hz: if master_4x { 4.0 * sr } else { 2.0 * sr },
            warmup_frames: 64,
            master_4x_box2: master_4x,
            ridge_rel: 1.0e-9,
        };
        let seed = solve_shape_s_harmonic_varpro_lane(&sig, &target, 0.95, &cfg);
        assert!(
            !seed.dropped_wf_col
                && (seed.lin_mix - 0.25).abs() < 1.5e-2
                && (seed.wf_mix - 0.35).abs() < 2.0e-2
                && (seed.g_even - 0.45).abs() < 2.0e-2,
            "master_4x={master_4x} unexpected Harmonic-VarPro seed: {seed:?}"
        );
    }

    let sig_hi: Vec<f64> = sig.iter().map(|&v| v * 6.0).collect();
    let cols_hi = build_shape_s_basis_columns(&sig_hi, 32.0, false);
    let tgt_hi: Vec<f64> = (0..n_h)
        .map(|i| 0.12 * cols_hi[0][i] + 0.88 * (cols_hi[1][i] - 0.30 * cols_hi[3][i]))
        .collect();
    let seed_hi = solve_shape_s_harmonic_varpro_lane(
        &sig_hi,
        &tgt_hi,
        32.0,
        &HarmonicVarProConfig::default(),
    );
    assert!(seed_hi.dropped_wf_col && seed_hi.wf_mix == 0.0);

    // 2. Dynamic-VarPro compressor/gate wakeup (`dg_de != 0`, gate boost clamp <= +1.5 dB)
    //    AND 0 false positives on stationary R1 multisine, preserving stagger_d unity step 0.
    let n_d = 16_000_usize;
    let dry_burst: Vec<f64> = (0..n_d)
        .map(|i| {
            let t = (i as f64) / sr;
            let amp = if (i / 4_000) % 2 == 0 { 0.85 } else { 0.06 };
            amp * (TAU * 220.0 * t).sin()
        })
        .collect();
    let alpha = (-1.0 / (0.015 * sr)).exp();
    let mut env = 0.0_f64;
    let tgt_comp: Vec<f64> = dry_burst
        .iter()
        .map(|&u| {
            env = alpha * env + (1.0 - alpha) * u.abs();
            let ex = (env - 0.10).max(0.0) + 0.0625;
            let psi = (ex.log2() - 0.0625_f64.log2()).max(0.0);
            u * 2.0_f64.powf((-0.70 * psi).clamp(-5.0, 4.0))
        })
        .collect();

    let dyn_cfg = DynamicVarProConfig {
        sample_rate_hz: sr,
        oversample_factor: 1,
        warmup_frames: 64,
        is_stereo: false,
        has_active_dynamics: true,
        lock_dynamics_dormant: false,
    };
    let mut model = SonaV5ModelF64::new(sr);
    model.oversample_factor = 1;
    set_strip_unity_passthrough(&mut model.strips[0]);
    let combined = seed_model_harmonic_then_dynamic_varpro(
        &mut model, &dry_burst, &dry_burst, &tgt_comp, &tgt_comp, &dyn_cfg,
    )
    .unwrap();
    assert!(combined.dynamic_d.gate.enabled);
    assert!(combined.dynamic_d.cell_slopes.iter().sum::<f64>() > 0.1);
    for c in 0..4 {
        let ds = &model.strips[0].stages_d[c];
        for l in 0..4 {
            assert!(ds.tau_atk_inv_hz[l] > 0.0 && ds.tau_rel_inv_hz[l] > 0.0);
        }
    }

    // Downward gate clamp <= +1.505 dB (0.25 oct) at p95 envelope.
    env = 0.0;
    let tgt_gate: Vec<f64> = dry_burst
        .iter()
        .map(|&u| {
            env = alpha * env + (1.0 - alpha) * u.abs();
            u * if env < 0.12 { 0.12 } else { 1.0 }
        })
        .collect();
    let mut gate_strip = SonaV5StripF64::identity();
    let gate_res = seed_strip_dynamic_varpro(
        &mut gate_strip,
        &dry_burst,
        &dry_burst,
        &tgt_gate,
        &tgt_gate,
        &dyn_cfg,
    );
    assert!(gate_res.gate.enabled && gate_res.cell_slopes.iter().sum::<f64>() < -0.1);
    for (c, &tau_s) in DYNAMIC_VARPRO_SERIES_TAU_S.iter().enumerate() {
        let ds = &gate_strip.stages_d[c];
        if ds.vca_slope[0] < 0.0 {
            let a_c = (-1.0 / (tau_s * sr)).exp();
            let mut ec = 0.0_f64;
            let mut vals = Vec::with_capacity(n_d);
            for &u in &dry_burst {
                ec = a_c * ec + (1.0 - a_c) * u.abs();
                vals.push(ec);
            }
            vals.sort_by(f64::total_cmp);
            let e95 = vals[(0.95 * ((n_d - 1) as f64)) as usize];
            let psi95 = (((e95 - ds.vca_theta_lin[0]).max(0.0) + ds.vca_c_knee[0]).log2()
                - ds.vca_l_scale[0])
                .max(0.0);
            let log2_g = ds.vca_b_makeup[0] - ds.vca_slope[0] * psi95;
            assert!(log2_g <= DYNAMIC_VARPRO_GATE_MAX_PEAK_OCT + 0.08);
        }
    }

    // Stationary R1 multisine MUST trigger 0 false positives.
    let r1: Vec<f64> = (0..n_d)
        .map(|i| {
            let t = (i as f64) / sr;
            let mut s = 0.0;
            for k in [1_u32, 3, 5, 7, 11, 17, 29, 43] {
                s += 0.12 * (TAU * f64::from(k) * 43.0 * t + f64::from(k) * 0.9).sin();
            }
            s
        })
        .collect();
    let r1_clip: Vec<f64> = r1.iter().map(|&u| (2.8 * u).tanh()).collect();
    assert!(!evaluate_dynamic_varpro_gate(&r1, &r1, &r1_clip, &r1_clip, &dyn_cfg).enabled);

    // Stereo-linked compression check.
    let dry_r: Vec<f64> = (0..n_d)
        .map(|i| {
            let t = (i as f64) / sr;
            let amp = if ((i + 2_000) / 4_000) % 2 == 0 {
                0.85
            } else {
                0.06
            };
            amp * (TAU * 310.0 * t).sin()
        })
        .collect();
    let mut e_bus = 0.0_f64;
    let (mut tl_bus, mut tr_bus) = (vec![0.0; n_d], vec![0.0; n_d]);
    for i in 0..n_d {
        e_bus = alpha * e_bus + (1.0 - alpha) * 0.5 * (dry_burst[i].abs() + dry_r[i].abs());
        let g = 1.0 / (1.0 + 4.0 * e_bus);
        tl_bus[i] = dry_burst[i] * g;
        tr_bus[i] = dry_r[i] * g;
    }
    let mut st_strip = SonaV5StripF64::identity();
    let st_cfg = DynamicVarProConfig {
        is_stereo: true,
        ..dyn_cfg
    };
    let st_res =
        seed_strip_dynamic_varpro(&mut st_strip, &dry_burst, &dry_r, &tl_bus, &tr_bus, &st_cfg);
    assert!(st_res.gate.enabled && st_res.stereo_link > 0.25);

    // Confirm stagger_d::seed_staggered_dynamic_stage unity step-0 invariant remains untouched.
    let mut stg = SonaV5ModelF64::new(sr);
    stg.header_flags = DNBN_FLAG_STEREO_OUT;
    seed_staggered_dynamic_stage(&mut stg.strips[0].stages_d[0]);
    assert_eq!(stg.strips[0].stages_d[0].vca_slope, [0.0; 4]);
    assert_eq!(stg.strips[0].stages_d[0].vca_b_makeup, [0.0; 4]);
}
