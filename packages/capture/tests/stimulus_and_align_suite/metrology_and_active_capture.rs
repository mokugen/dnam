#![forbid(unsafe_code)]
//! Fast (`< 10 s`) Tier-3 integration micro-oracles for complex `H_CALB^-1` loopback deconvolution,
//! `0.15 ppm` high-coherence drift recovery, `250 ms` high-memory pre-soak, `150 ms` periodic
//! thermal pilot detrending, Stage-A knee-straddling bursts, and closed-loop Wave-B `PAFA`
//! active cartography.

use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::PI;

use dnam_capture::proj::schema::{DnamProjManifest, ExtractedPhysics, StemProvenance};
use dnam_capture::proj::vault::VaultCaptureSpec;
use dnam_capture::stimulus::fft::ADC_PEAK_GOVERNOR_FS;
use dnam_capture::stimulus::waveforms::{
    compute_stmc_psd_88_and_spectral_4096, deterministic_seed_256,
};
use dnam_capture::{
    CALB_WIENER_FLOOR_DB, CaptureBitDepth, HIGH_MEMORY_PRESOAK_FRAMES_48K, KNEE_BURST_SAMPLES_48K,
    PPM_HIGH_COHERENCE_THRESHOLD, SCHOUKENS_SPCM_REGIME_OFFSETS, THERMAL_PILOT_SAMPLES_48K,
    ThermalPilotMeasurement, TopologyProbeMode, build_schoukens_pintelon_coreset_48k,
    build_schoukens_pintelon_spcm_48k_with_knee, calibrate_loopback_calb, compute_pcm_sha256,
    condense_spcm_to_coreset, detrend_audio_thermal_drift, detrend_vault_specs_with_thermal_pilots,
    estimate_empirical_knee_peak_dbfs, estimate_ppm_clock_drift,
    extract_wave_a_vfold_profile_from_stem, generate_calb_loopback_stimulus,
    measure_loopback_null_db, measure_thermal_pilot_drift, needs_high_memory_presoak,
    realign_fractional_kaiser64, select_pafa_closed_loop_wave_b_probes,
    synthesize_high_memory_presoak_250ms_48k, synthesize_stage_a_level_probe_48k,
    synthesize_thermal_pilot_150ms_48k,
};
use dnam_engine::schema::{ControlKind, ControlSchemaDef, ControlUiHints};
use zerocopy::byteorder::little_endian::F32;
use zerocopy::{FromBytes, IntoBytes};

fn apply_butterworth_biquad(samples: &mut [f32], fc_hz: f64, sr_hz: f64, q: f64, highpass: bool) {
    let w0 = 2.0 * PI * fc_hz / sr_hz;
    let cos_w0 = w0.cos();
    let alpha = w0.sin() / (2.0 * q);
    let (b0, b1, b2) = if highpass {
        let c = 0.5 * (1.0 + cos_w0);
        (c, -(1.0 + cos_w0), c)
    } else {
        let c = 0.5 * (1.0 - cos_w0);
        (c, 1.0 - cos_w0, c)
    };
    let a0 = 1.0 + alpha;
    let (nb0, nb1, nb2, na1, na2) = (
        b0 / a0,
        b1 / a0,
        b2 / a0,
        (-2.0 * cos_w0) / a0,
        (1.0 - alpha) / a0,
    );
    let (mut z1, mut z2) = (0.0_f64, 0.0_f64);
    for s in samples.iter_mut() {
        let x = f64::from(*s);
        let y = nb0 * x + z1;
        z1 = nb1 * x - na1 * y + z2;
        z2 = nb2 * x - na2 * y;
        *s = y as f32;
    }
}

fn pass_through_15hz_hpf_18khz_lpf4_converter(
    dry: &[f32],
    sr_hz: f64,
    lag_samples: f64,
) -> Vec<f32> {
    let mut y = realign_fractional_kaiser64(dry, -lag_samples, 0.0, false);
    apply_butterworth_biquad(&mut y, 15.0, sr_hz, std::f64::consts::FRAC_1_SQRT_2, true);
    apply_butterworth_biquad(&mut y, 18_000.0, sr_hz, 0.541_196_100_146_197, false);
    apply_butterworth_biquad(&mut y, 18_000.0, sr_hz, 1.306_562_964_876_376_6, false);
    y
}

#[test]
fn test_calb_complex_loopback_inverse_null_below_minus_50db_and_dut_deconvolution() {
    let sr = 48_000_u32;
    let calb_dry = generate_calb_loopback_stimulus(sr).unwrap();
    let calb_wet = pass_through_15hz_hpf_18khz_lpf4_converter(&calb_dry, f64::from(sr), 17.35);

    let report = calibrate_loopback_calb(
        &calb_dry,
        &calb_wet,
        sr,
        CaptureBitDepth::Float32,
        -18.0,
        512,
    )
    .unwrap();
    let inv = report.loopback_inverse;
    assert!(inv.validate().is_ok());
    assert!(!inv.is_identity());
    assert!(inv.min_phase_biquads.iter().all(|b| b.is_stable()));
    assert!(
        inv.allpass_biquads
            .iter()
            .all(|b| b.is_stable() && b.is_allpass())
    );

    // Peak inverse boost across 0..Nyquist must respect the -24 dB Wiener regularization ceiling.
    for k in 0..=256 {
        let omega = PI * (k as f64) / 256.0;
        let (re, im) = inv.eval_freq(omega);
        let mag_db = 20.0 * re.hypot(im).max(1.0e-12).log10();
        assert!(
            mag_db <= -CALB_WIENER_FLOOR_DB + 0.75,
            "inverse boost exceeded Wiener floor at omega={omega:.4}: {mag_db:.2} dB"
        );
    }

    let aligned = realign_fractional_kaiser64(
        &calb_wet,
        report.alignment.total_lag_samples,
        0.0,
        report.alignment.polarity_inverted,
    );
    let raw_null_db = measure_loopback_null_db(&calb_dry, &aligned, sr);
    let deconv = inv.deconvolve_aligned_at_rate(&aligned, sr);
    let deconv_null_db = measure_loopback_null_db(&calb_dry, &deconv, sr);
    assert!(
        deconv_null_db < -50.0 && deconv_null_db < raw_null_db - 20.0,
        "15 Hz HPF + 18 kHz LPF4 loopback null must clear < -50 dB: raw={raw_null_db:.2} dB, deconv={deconv_null_db:.2} dB"
    );

    // Deconvolving a captured DUT stem removes converter color so DUT response matches truth cleanly.
    let seed = deterministic_seed_256(0x5401);
    let dut_dry = build_schoukens_pintelon_coreset_48k(
        &seed,
        TopologyProbeMode::Mono1To1,
        96_000,
        &BTreeSet::new(),
    )
    .dry_l;
    let true_dut: Vec<f32> = dut_dry.iter().map(|&x| 0.8 * x).collect();
    let mut padded_dut = true_dut.clone();
    padded_dut.resize(true_dut.len() + 128, 0.0);
    let polluted_wet =
        pass_through_15hz_hpf_18khz_lpf4_converter(&padded_dut, f64::from(sr), 17.35);
    let mut aligned_dut = realign_fractional_kaiser64(
        &polluted_wet,
        report.alignment.total_lag_samples,
        0.0,
        report.alignment.polarity_inverted,
    );
    aligned_dut.truncate(true_dut.len());
    let deconv_dut = inv.deconvolve_aligned_at_rate(&aligned_dut, sr);
    let err_raw = measure_loopback_null_db(&true_dut, &aligned_dut, sr);
    let err_deconv = measure_loopback_null_db(&true_dut, &deconv_dut, sr);
    assert!(
        err_deconv < -40.0 && err_deconv < err_raw - 25.0,
        "DUT deconvolution residual must drop below -40 dB (>= 25 dB suppression): raw={err_raw:.2} dB, deconv={err_deconv:.2} dB"
    );
}

#[test]
fn test_030_ppm_drift_250ms_presoak_and_012db_thermal_pilot_detrending_oracle() {
    let seed = deterministic_seed_256(0x5402);
    let dry = build_schoukens_pintelon_coreset_48k(
        &seed,
        TopologyProbeMode::Mono1To1,
        96_000,
        &BTreeSet::new(),
    )
    .dry_l;

    // 1. Clean 0.000 ppm synthetic capture remains strictly locked at 0.0 ppm.
    let wet_clean = realign_fractional_kaiser64(&dry, -24.62, 0.0, false);
    let clean_est = estimate_ppm_clock_drift(&dry, &wet_clean, 128, false);
    assert_eq!(clean_est.applied_ppm, 0.0);
    assert!(!clean_est.gated_applied);

    // 2. High-coherence (>= 0.95) +0.30 ppm drift recovers cleanly via 0.15 ppm floor.
    let wet_030 = realign_fractional_kaiser64(&dry, -24.62, -0.30, false);
    let est_030 = estimate_ppm_clock_drift(&dry, &wet_030, 128, false);
    assert!(est_030.gated_applied, "est_030={est_030:?}");
    assert!(
        est_030.early_coherence >= PPM_HIGH_COHERENCE_THRESHOLD
            && est_030.late_coherence >= PPM_HIGH_COHERENCE_THRESHOLD
    );
    assert!(
        (est_030.applied_ppm - 0.30).abs() < 0.08,
        "0.30 ppm recovery mismatch: {}",
        est_030.applied_ppm
    );

    // 3. High-memory (> 300 ms) pre-soak trigger and waveform invariants.
    let mut meta = BTreeMap::new();
    let short_ep = ExtractedPhysics {
        edc_t60_s: 0.12,
        ..ExtractedPhysics::default()
    };
    assert!(!needs_high_memory_presoak(Some(&short_ep), &meta));
    meta.insert("phys_dyn_release_ms".to_string(), serde_json::json!(450.0));
    assert!(needs_high_memory_presoak(Some(&short_ep), &meta));
    let presoak = synthesize_high_memory_presoak_250ms_48k();
    assert_eq!(presoak.len(), HIGH_MEMORY_PRESOAK_FRAMES_48K);
    assert!(
        presoak
            .iter()
            .all(|&v| f64::from(v).abs() <= ADC_PEAK_GOVERNOR_FS + 1.0e-6)
    );

    // 4. 150 ms periodic thermal pilot measures & detrends +0.12 dB gain + +0.20 dB tilt drift
    //    across an 8-stem vault before AFARS assembly down to < 0.01 dB residual.
    let pilot = synthesize_thermal_pilot_150ms_48k();
    assert_eq!(pilot.len(), THERMAL_PILOT_SAMPLES_48K);
    let mut pilot_end = realign_fractional_kaiser64(&pilot, -12.4, 0.0, false);
    detrend_audio_thermal_drift(&mut pilot_end, -0.12, -0.20);
    let meas_end = measure_thermal_pilot_drift(&pilot, &pilot_end, 8);
    assert!((meas_end.gain_drift_db - 0.12).abs() < 0.005);
    assert!((meas_end.tilt_drift_db - 0.20).abs() < 0.005);

    let mut specs: Vec<VaultCaptureSpec> = (0..=8)
        .map(|idx| {
            let frac = (idx as f64) / 8.0;
            let mut l = pilot.clone();
            detrend_audio_thermal_drift(&mut l, -0.12 * frac, -0.20 * frac);
            let words: Vec<F32> = l.iter().map(|&v| F32::new(v)).collect();
            let (psd_88, spec_4096) = compute_stmc_psd_88_and_spectral_4096(&l, None);
            VaultCaptureSpec {
                stem_id: format!("stem_{idx}"),
                is_reference_pivot: idx == 0,
                enabled: true,
                is_stereo: false,
                pad_gain_f32: 1.0,
                fractional_lag_samples_f32: 0.0,
                controls_meta: BTreeMap::new(),
                provenance: StemProvenance {
                    input_pcm_sha256: compute_pcm_sha256(&pilot),
                    target_pcm_sha256: compute_pcm_sha256(&l),
                    num_frames: l.len() as u64,
                },
                user_metadata: BTreeMap::new(),
                extracted_physics: None,
                windows: Vec::new(),
                band_psd_summary_88: psd_88,
                n_comb_bins: 16,
                spectral_summary_4096: spec_4096,
                wet_coreset_fp32: words.as_bytes().to_vec(),
                optional_spcm: None,
            }
        })
        .collect();
    let pilots = [
        ThermalPilotMeasurement {
            stem_index: 0,
            gain_drift_db: 0.0,
            tilt_drift_db: 0.0,
        },
        meas_end,
    ];
    assert_eq!(
        detrend_vault_specs_with_thermal_pilots(&mut specs, &pilots),
        8
    );
    for (idx, spec) in specs.iter().enumerate() {
        let words = <[F32] as FromBytes>::ref_from_bytes(&spec.wet_coreset_fp32).unwrap();
        let wet_l: Vec<f32> = words.iter().map(|w| w.get()).collect();
        let res = measure_thermal_pilot_drift(&pilot, &wet_l, idx);
        assert!(
            res.gain_drift_db.abs() < 0.01 && res.tilt_drift_db.abs() < 0.01,
            "stem {idx} residual={res:?}"
        );
        assert_eq!(
            spec.provenance.target_pcm_sha256,
            compute_pcm_sha256(&wet_l)
        );
    }
}

#[test]
fn test_stage_a_knee_straddling_bursts_and_closed_loop_10a_taper_pafa_placement() {
    // 1. Amplitude Loop: Stage-A level probe detects -18 dBFS soft-clipper knee & places two
    //    150 ms bursts at A* +/- 2.0 dB in SPCM Regime 2 (preserved across condensation).
    let probe_dry = synthesize_stage_a_level_probe_48k();
    let linear_wet: Vec<f32> = probe_dry.iter().map(|&x| 0.65 * x).collect();
    assert!(estimate_empirical_knee_peak_dbfs(&probe_dry, &linear_wet).is_none());

    let thresh = 10.0_f64.powf(-18.0 / 20.0) * 0.45;
    let clip_wet: Vec<f32> = probe_dry
        .iter()
        .map(|&x| (thresh * (f64::from(x) / thresh).tanh()) as f32)
        .collect();
    let a_star = estimate_empirical_knee_peak_dbfs(&probe_dry, &clip_wet).unwrap();
    assert!((a_star - (-18.0)).abs() <= 3.0, "a_star={a_star:.2}");

    let seed = deterministic_seed_256(0x5403);
    let spcm = build_schoukens_pintelon_spcm_48k_with_knee(
        &seed,
        TopologyProbeMode::Mono1To1,
        &BTreeSet::new(),
        Some(a_star),
    );
    assert_eq!(spcm.regime_offsets, SCHOUKENS_SPCM_REGIME_OFFSETS);
    let r2_start = SCHOUKENS_SPCM_REGIME_OFFSETS[1] as usize;
    let peak_db = |s: &[f32]| -> f64 {
        20.0 * s
            .iter()
            .fold(0.0_f64, |m, &v| m.max(f64::from(v).abs()))
            .max(1.0e-12)
            .log10()
    };
    let b1_end = r2_start + 40_960 + 26_560;
    let b2_end = r2_start + 2 * 40_960 + 26_560;
    assert!(
        (peak_db(&spcm.dry_l[b1_end - KNEE_BURST_SAMPLES_48K..b1_end]) - (a_star - 2.0)).abs()
            < 0.05
    );
    assert!(
        (peak_db(&spcm.dry_l[b2_end - KNEE_BURST_SAMPLES_48K..b2_end]) - (a_star + 2.0)).abs()
            < 0.05
    );

    // Condensing SPCM -> 2.5 s coreset preserves both knee-straddling bursts bit-identically
    // and maintains exact 4.0 dB RMS straddle separation (`(A* + 2.0) - (A* - 2.0)`).
    let (core, _, offsets) = condense_spcm_to_coreset(&spcm.dry_l, None, 120_000).unwrap();
    let core_r2_start = offsets[1] as usize;
    let core_b1 = &core[core_r2_start + 6_000..core_r2_start + 9_600];
    let core_b2 = &core[core_r2_start + 12_000..core_r2_start + 16_800];
    assert_eq!(core_b1, &spcm.dry_l[b1_end - 3_600..b1_end]);
    assert_eq!(core_b2, &spcm.dry_l[b2_end - 4_800..b2_end]);
    let rms_db = |s: &[f32]| -> f64 {
        let m = s.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / (s.len() as f64);
        10.0 * m.max(1.0e-18).log10()
    };
    let straddle_sep_db = rms_db(core_b2) - rms_db(core_b1);
    assert!(
        (straddle_sep_db - 4.0).abs() < 0.15,
        "condensed knee burst RMS separation must stay 4.0 dB: got {straddle_sep_db:.2} dB"
    );

    // 2. Control-Space Loop: Render Wave-A V-fold stems on a 10A audio-taper pot + coupled
    //    high-rotation cliff + 2 mild knobs and confirm Wave-B PAFA places probes directly on the
    //    cliff & 2D ridge in < 1.5 ms per call.
    let mk_range = |id: &str| ControlSchemaDef {
        id: id.to_string(),
        name: id.to_string(),
        kind: ControlKind::Range,
        unit: None,
        lobatto_degree: Some(2),
        anchor_nodes_norm: None,
        declared_range: Some([0.0, 1.0]),
        safe_clamped_range: Some([0.0, 1.0]),
        default: serde_json::json!(0.5),
        conditional_bounds: Vec::new(),
        represented_switch_options: None,
        declared_options: None,
        active_options: None,
        clamp_warning: None,
        calibration: None,
        ui_hints: ControlUiHints::default(),
        user_metadata: BTreeMap::new(),
    };
    let mut manifest = DnamProjManifest::default_reference();
    manifest.base.controls_schema = vec![
        mk_range("k0"),
        mk_range("k1"),
        mk_range("k2"),
        mk_range("k3"),
    ];
    let dry_96k = build_schoukens_pintelon_coreset_48k(
        &seed,
        TopologyProbeMode::Mono1To1,
        96_000,
        &BTreeSet::new(),
    )
    .dry_l;
    let synth_vfold = |law: &dyn Fn(f64) -> f64| -> Vec<f32> {
        let n = dry_96k.len();
        dry_96k
            .iter()
            .enumerate()
            .map(|(i, &x)| {
                let frac = (i as f64) / ((n - 1) as f64);
                let u_norm = if frac <= 0.5 {
                    -1.0 + 4.0 * frac
                } else {
                    1.0 - 4.0 * (frac - 0.5)
                };
                (f64::from(x) * 10.0_f64.powf(law(u_norm) / 20.0)) as f32
            })
            .collect()
    };
    let w0 = synth_vfold(&|u| {
        if u <= 0.0 {
            -18.0
        } else if u <= 0.5 {
            -18.0 + 32.0 * u
        } else {
            -2.0 + 4.0 * (u - 0.5)
        }
    });
    let w1 = synth_vfold(&|u| if u <= 0.5 { 0.0 } else { 28.0 * (u - 0.5) });
    let w2 = synth_vfold(&|u| 1.5 * u);
    let w3 = synth_vfold(&|u| 0.3 * u);

    let profiles = vec![
        extract_wave_a_vfold_profile_from_stem(0, &dry_96k, &w0, None),
        extract_wave_a_vfold_profile_from_stem(1, &dry_96k, &w1, None),
        extract_wave_a_vfold_profile_from_stem(2, &dry_96k, &w2, None),
        extract_wave_a_vfold_profile_from_stem(3, &dry_96k, &w3, None),
    ];
    let pivot = [0.5_f32; 4];
    let active = [0_usize, 1, 2, 3];
    let t0 = std::time::Instant::now();
    let mut probes = Vec::new();
    for _ in 0..10 {
        probes =
            select_pafa_closed_loop_wave_b_probes(&manifest, &pivot, &active, &[], &profiles, 3);
    }
    let avg_ms = t0.elapsed().as_secs_f64() * 1_000.0 / 10.0;
    assert_eq!(probes.len(), 3);
    assert!(
        probes
            .iter()
            .any(|p| (p.ctrls[0] - 0.625).abs() < 0.01 && (p.ctrls[1] - 0.875).abs() < 0.01),
        "Wave-B PAFA must target (k0=0.625, k1=0.875) cliff ridge: {:?}",
        probes.iter().map(|p| &p.ctrls).collect::<Vec<_>>()
    );
    assert!(
        avg_ms < 1.5,
        "Wave-B PAFA avg latency exceeded 1.5 ms: {avg_ms:.3} ms"
    );
}
