#![forbid(unsafe_code)]
//! Pure-Audio Signal-Driven Physics Extractor (`REQ-1.6` Blind Identification).
//!
//! Analyzes `ReferencePivot` dry/wet coreset, periodic disjoint-comb, and zero-input decay tail
//! responses to measure linear coherence, harmonic odd/even asymmetry, sub-harmonic / shimmer
//! excess, dynamic compression / gating, resonant filter envelope sensitivity, stereo decorrelation,
//! delay-line echoes, LFO modulation rates, and reverb decay (`ExtractedPhysics`) without any
//! control-name or fixture heuristics.

use std::collections::BTreeMap;

use crate::proj::schema::ExtractedPhysics;

use super::fft::{Complex64, fft_radix2_in_place};
pub(crate) mod comb_and_dyn;
pub(crate) mod echo_peaks;
pub(crate) mod lfo_tracker;
pub(crate) mod tail;

use self::comb_and_dyn::{analyze_comb_spectrum, analyze_coreset_dynamics};
use self::lfo_tracker::{
    LfoProbeSegments, estimate_coreset_stereo_lag_lr, extract_multi_observable_lfos,
};
use self::tail::{DecayTailInput, analyze_decay_tail, detect_short_delay_and_chorus_lfo};

const SR_48K: f64 = 48_000.0;

/// Full signal-driven `ReferencePivot` physics bundle attached to `.dnam-proj` `stems_registry`.
#[derive(Debug, Clone, Default)]
pub struct StarPhysicsAnalysis {
    pub extracted: ExtractedPhysics,
    pub metadata: BTreeMap<String, serde_json::Value>,
}

/// Bundled aligned/raw `48 kHz` audio segments for [`extract_star_physics_from_input`].
#[derive(Debug, Clone, Copy)]
pub struct StarAudioProbeInput<'a> {
    pub coreset_dry_l: &'a [f32],
    pub coreset_dry_r: Option<&'a [f32]>,
    pub coreset_wet_l: &'a [f32],
    pub coreset_wet_r: Option<&'a [f32]>,
    pub comb_dry_l: &'a [f32],
    pub comb_wet_l: &'a [f32],
    pub comb_wet_r: Option<&'a [f32]>,
    pub tail_wet_l: &'a [f32],
    pub tail_wet_r: Option<&'a [f32]>,
    /// Optional sustained (`>= 4.0 s`) broadband probe slices for high-resolution LFO tracking.
    pub lfo_probe_dry_l: Option<&'a [f32]>,
    pub lfo_probe_wet_l: Option<&'a [f32]>,
    pub lfo_probe_wet_r: Option<&'a [f32]>,
    pub carrier_bins: &'a [usize],
}

/// Computes `StarPhysicsAnalysis` purely from aligned/raw 48 kHz dry & wet audio buffers.
#[allow(clippy::too_many_arguments)]
pub(crate) fn extract_star_physics_from_audio(
    coreset_dry_l: &[f32],
    coreset_dry_r: Option<&[f32]>,
    coreset_wet_l: &[f32],
    coreset_wet_r: Option<&[f32]>,
    comb_dry_l: &[f32],
    comb_wet_l: &[f32],
    comb_wet_r: Option<&[f32]>,
    tail_wet_l: &[f32],
    tail_wet_r: Option<&[f32]>,
    carrier_bins: &[usize],
) -> StarPhysicsAnalysis {
    extract_star_physics_from_input(&StarAudioProbeInput {
        coreset_dry_l,
        coreset_dry_r,
        coreset_wet_l,
        coreset_wet_r,
        comb_dry_l,
        comb_wet_l,
        comb_wet_r,
        tail_wet_l,
        tail_wet_r,
        lfo_probe_dry_l: None,
        lfo_probe_wet_l: None,
        lfo_probe_wet_r: None,
        carrier_bins,
    })
}

/// Computes `StarPhysicsAnalysis` purely from structured `48 kHz` audio buffers including an
/// optional sustained (`>= 4.0 s`) LFO probe segment.
pub fn extract_star_physics_from_input(inp: &StarAudioProbeInput<'_>) -> StarPhysicsAnalysis {
    let StarAudioProbeInput {
        coreset_dry_l,
        coreset_dry_r,
        coreset_wet_l,
        coreset_wet_r,
        comb_dry_l,
        comb_wet_l,
        comb_wet_r,
        tail_wet_l,
        tail_wet_r,
        lfo_probe_dry_l,
        lfo_probe_wet_l,
        lfo_probe_wet_r,
        carrier_bins,
    } = *inp;
    let mut meta = BTreeMap::new();

    // 1. Align coreset wet to dry within +/- 384 samples for clean coherence/dynamics comparison.
    let lag = estimate_best_lag(coreset_dry_l, coreset_wet_l, 384);
    let (dc_l, wc_l) = aligned_slices(coreset_dry_l, coreset_wet_l, lag);
    let coherence = compute_windowed_coherence(dc_l, wc_l);
    let stereo_diff = compute_stereo_diff_ratio(
        coreset_wet_l,
        coreset_wet_r,
        comb_wet_l,
        comb_wet_r,
        coreset_dry_l,
        coreset_dry_r,
    );

    // 2. Periodic comb spectral analysis (harmonics, pre-EQ tilt/HPF/LPF, subharmonic & sidebands).
    let spec = analyze_comb_spectrum(comb_dry_l, comb_wet_l, carrier_bins);

    // 3. Coreset envelope dynamics (noise gate, compressor squash, envelope-filter brightness shift).
    let dyn_stats = analyze_coreset_dynamics(dc_l, wc_l);

    // 4. Post-comb zero-input tail analysis (echo delays, feedback gains, RT60, BBD dark LPF, shimmer, LFO).
    let tail_stats = analyze_decay_tail(&DecayTailInput {
        cs_dry_l: coreset_dry_l,
        cs_wet_l: coreset_wet_l,
        cs_wet_r: coreset_wet_r,
        comb_dry: comb_dry_l,
        comb_wet_l,
        comb_wet_r,
        tail_wet_l,
        tail_wet_r,
        comb_hf_ratio: spec.mid_hf_ratio,
    });

    // 5. Short-delay (1.5..22 ms) reflection & 4-observable multi-LFO extraction (`0.15..16 Hz`),
    //    routing the sustained `>= 4.0 s` probe slice whenever available (`<= 0.25 Hz` resolution).
    let (short_delay_ms, short_delay_gain, chorus_lfo_hz, chorus_lfo_depth) =
        detect_short_delay_and_chorus_lfo(dc_l, wc_l, coreset_wet_r, comb_wet_l, comb_wet_r);
    let (lfo_dry_l, lfo_wet_l, lfo_wet_r) = if let (Some(ld), Some(lw)) =
        (lfo_probe_dry_l, lfo_probe_wet_l)
        && ld.len().min(lw.len()) >= 4_800
    {
        let (adl, awl) = aligned_slices(ld, lw, lag);
        let awr = lfo_probe_wet_r.map(|r| aligned_slices(ld, r, lag).1);
        (adl, awl, awr)
    } else {
        (dc_l, wc_l, coreset_wet_r)
    };
    let haas_lag_hint =
        coreset_wet_r.and_then(|wr| estimate_coreset_stereo_lag_lr(coreset_wet_l, wr));
    let lfo_multi = extract_multi_observable_lfos(&LfoProbeSegments {
        dc_l: lfo_dry_l,
        wc_l: lfo_wet_l,
        coreset_wet_r: lfo_wet_r,
        haas_lag_hint,
        comb_dry_l,
        comb_wet_l,
        comb_wet_r,
        tail_wet_l,
        tail_wet_r,
        tail_energy_ratio: tail_stats.tail_energy_ratio,
    });
    let mut lfo_rates_raw = lfo_multi.lfo_freqs_hz.clone();
    if !lfo_multi.analyzed && lfo_rates_raw.is_empty() {
        let legacy_hz = if tail_stats.lfo_hz > 0.15 {
            tail_stats.lfo_hz
        } else if stereo_diff > 0.05 && chorus_lfo_hz > 0.15 {
            chorus_lfo_hz
        } else {
            0.0
        };
        if legacy_hz > 0.15 {
            lfo_rates_raw.push(legacy_hz);
        }
    }
    let eff_lfo_hz = lfo_rates_raw.first().copied().unwrap_or(0.0);
    let eff_lfo_depth = if lfo_multi.primary_depth > 0.0 {
        lfo_multi.primary_depth
    } else if lfo_multi.analyzed {
        0.0
    } else if tail_stats.lfo_hz > 0.15 {
        tail_stats.lfo_depth
    } else if stereo_diff > 0.05 && chorus_lfo_hz > 0.15 {
        chorus_lfo_depth.max(tail_stats.lfo_depth)
    } else {
        tail_stats.lfo_depth
    };

    let detected_pitch = if tail_stats.shimmer_score > 0.35 {
        12.0_f32
    } else if spec.subharm_ratio > 0.12 && dyn_stats.gate_ratio >= 0.65 {
        -12.0_f32
    } else {
        0.0_f32
    };
    let detected_grain_ms = if detected_pitch.abs() > 0.5 {
        24.0_f32
    } else {
        0.0_f32
    };

    let r3 = |v: f32| -> f32 {
        if v.is_finite() {
            let x = (v * 1_000.0).round() / 1_000.0;
            if x == 0.0 { 0.0 } else { x }
        } else {
            0.0
        }
    };
    let lfo_freqs_hz: Vec<f32> = lfo_rates_raw
        .iter()
        .take(4)
        .filter(|&&v| v.is_finite() && v > 0.15)
        .map(|&v| r3(v as f32))
        .collect();

    let extracted = ExtractedPhysics {
        delays_ms: tail_stats.delays_ms.iter().map(|&v| r3(v)).collect(),
        lfo_freqs_hz,
        decay_gains_lin: tail_stats.decay_gains.iter().map(|&v| r3(v)).collect(),
        detected_grain_size_ms: r3(detected_grain_ms),
        detected_pitch_shift_semitones: r3(detected_pitch),
        ..ExtractedPhysics::default()
    };

    for &(k, v) in &[
        ("phys_coherence", coherence),
        ("phys_stereo_diff", stereo_diff),
        ("phys_odd_harm", spec.odd_harm_ratio),
        ("phys_even_harm", spec.even_harm_ratio),
        ("phys_subharm_ratio", spec.subharm_ratio),
        ("phys_sideband_ratio", spec.sideband_ratio),
        ("phys_ringmod_hz", spec.ringmod_hz),
        ("phys_pre_hpf_hz", spec.pre_hpf_hz),
        ("phys_pre_lpf_hz", spec.pre_lpf_hz),
        ("phys_sub_bass_db", spec.sub_bass_db),
        ("phys_spectral_q", spec.spectral_q),
        ("phys_mid_gain", spec.mid_gain),
        ("phys_gate_ratio", dyn_stats.gate_ratio),
        ("phys_comp_ratio", dyn_stats.comp_ratio),
        ("phys_env_bright_shift", dyn_stats.env_bright_shift),
        ("phys_rt60_ms", tail_stats.rt60_ms),
        ("phys_tail_energy_ratio", tail_stats.tail_energy_ratio),
        ("phys_bbd_delay_l_samples", tail_stats.delay_l_samples),
        ("phys_bbd_delay_r_samples", tail_stats.delay_r_samples),
        ("phys_bbd_gain_l", tail_stats.bbd_gain_l),
        ("phys_bbd_gain_r", tail_stats.bbd_gain_r),
        ("phys_bbd_fb", tail_stats.bbd_fb),
        ("phys_bbd_cross_fb", tail_stats.bbd_cross_fb),
        ("phys_bbd_lpf_pole", tail_stats.bbd_lpf_pole),
        ("phys_bbd_hf_retain", tail_stats.bbd_hf_retain),
        ("phys_shimmer_score", tail_stats.shimmer_score),
        ("phys_lfo_depth", eff_lfo_depth),
        ("phys_lfo_hz", eff_lfo_hz),
        ("phys_lfo_skew_0", lfo_multi.lfo_skew[0]),
        ("phys_lfo_skew_1", lfo_multi.lfo_skew[1]),
        ("phys_lfo_skew_2", lfo_multi.lfo_skew[2]),
        ("phys_lfo_skew_3", lfo_multi.lfo_skew[3]),
        (
            "phys_lfo_brake",
            if lfo_multi.brake_detected { 1.0 } else { 0.0 },
        ),
        (
            "phys_tsyn_polyrhythm",
            if lfo_multi.tsyn_polyrhythm_detected {
                1.0
            } else {
                0.0
            },
        ),
        ("phys_pingpong_asym", tail_stats.pingpong_asym),
        ("phys_short_delay_ms", short_delay_ms),
        ("phys_short_delay_gain", short_delay_gain),
    ] {
        insert_f64(&mut meta, k, v);
    }

    StarPhysicsAnalysis {
        extracted,
        metadata: meta,
    }
}

fn insert_f64(map: &mut BTreeMap<String, serde_json::Value>, key: &str, val: f64) {
    let clean = if val.is_finite() {
        let r = (val * 1.0e6).round() / 1.0e6;
        if r == 0.0 { 0.0 } else { r }
    } else {
        0.0
    };
    map.insert(key.to_string(), serde_json::json!(clean));
}

fn estimate_best_lag(dry: &[f32], wet: &[f32], max_lag: usize) -> isize {
    let n = dry.len().min(wet.len()).min(8_192);
    if n < 512 {
        return 0;
    }
    let (mut best_lag, mut best_corr) = (0_isize, -1.0_f64);
    let ml = max_lag.min(n / 4) as isize;
    for lag in -ml..=ml {
        let mut dot = 0.0_f64;
        let start = (-lag).max(0) as usize;
        let end = (n as isize - lag.max(0)) as usize;
        for i in (start..end).step_by(2) {
            dot += f64::from(dry[i]) * f64::from(wet[(i as isize + lag) as usize]);
        }
        if dot.abs() > best_corr {
            best_corr = dot.abs();
            best_lag = lag;
        }
    }
    best_lag
}

fn aligned_slices<'a>(dry: &'a [f32], wet: &'a [f32], lag: isize) -> (&'a [f32], &'a [f32]) {
    if lag >= 0 && (lag as usize) < wet.len() {
        let u = lag as usize;
        let len = dry.len().min(wet.len() - u);
        return (&dry[..len], &wet[u..u + len]);
    } else if lag < 0 && ((-lag) as usize) < dry.len() {
        let u = (-lag) as usize;
        let len = (dry.len() - u).min(wet.len());
        return (&dry[u..u + len], &wet[..len]);
    }
    let len = dry.len().min(wet.len());
    (&dry[..len], &wet[..len])
}

fn compute_windowed_coherence(dry: &[f32], wet: &[f32]) -> f64 {
    let (wlen, hop) = (1_024_usize, 512_usize);
    let n = dry.len().min(wet.len());
    if n < wlen {
        return 0.0;
    }
    let bins = wlen / 2 + 1;
    let (mut s_xx, mut s_yy, mut s_xy_re, mut s_xy_im) = (
        vec![0.0_f64; bins],
        vec![0.0_f64; bins],
        vec![0.0_f64; bins],
        vec![0.0_f64; bins],
    );
    let (mut buf_x, mut buf_y) = (
        vec![Complex64::default(); wlen],
        vec![Complex64::default(); wlen],
    );
    let mut pos = 0_usize;
    while pos + wlen <= n {
        for i in 0..wlen {
            let w = 0.5 - 0.5 * (2.0 * std::f64::consts::PI * (i as f64) / (wlen as f64)).cos();
            buf_x[i] = Complex64::new(f64::from(dry[pos + i]) * w, 0.0);
            buf_y[i] = Complex64::new(f64::from(wet[pos + i]) * w, 0.0);
        }
        fft_radix2_in_place(&mut buf_x, false);
        fft_radix2_in_place(&mut buf_y, false);
        for k in 1..bins {
            let (xr, xi, yr, yi) = (buf_x[k].re, buf_x[k].im, buf_y[k].re, buf_y[k].im);
            s_xx[k] += xr * xr + xi * xi;
            s_yy[k] += yr * yr + yi * yi;
            s_xy_re[k] += xr * yr + xi * yi;
            s_xy_im[k] += xr * yi - xi * yr;
        }
        pos += hop;
    }
    let k_lo = ((40.0 * wlen as f64) / SR_48K).round() as usize;
    let k_hi = (((12_000.0 * wlen as f64) / SR_48K).round() as usize).min(bins - 1);
    let (mut num, mut den) = (0.0_f64, 0.0_f64);
    for k in k_lo.max(1)..=k_hi {
        let xy2 = s_xy_re[k] * s_xy_re[k] + s_xy_im[k] * s_xy_im[k];
        let denom = s_xx[k] * s_yy[k];
        if denom > 1.0e-18 {
            num += (xy2 / denom).clamp(0.0, 1.0) * s_xx[k];
            den += s_xx[k];
        }
    }
    if den > 1.0e-18 {
        (num / den).clamp(0.0, 1.0)
    } else {
        0.0
    }
}

fn compute_stereo_diff_ratio(
    wet_l: &[f32],
    wet_r: Option<&[f32]>,
    comb_l: &[f32],
    comb_r: Option<&[f32]>,
    dry_l: &[f32],
    dry_r: Option<&[f32]>,
) -> f64 {
    let diff_energy = |l: &[f32], r: &[f32]| -> (f64, f64) {
        l.iter()
            .zip(r)
            .fold((0.0_f64, 0.0_f64), |(de, se), (&ls, &rs)| {
                let (a, b) = (f64::from(ls), f64::from(rs));
                (de + (a - b) * (a - b), se + a * a + b * b)
            })
    };
    let (mut de, mut se) = (0.0_f64, 0.0_f64);
    if let Some(wr) = wet_r {
        let (d, s) = diff_energy(wet_l, wr);
        de += d;
        se += s;
    }
    if let Some(cr) = comb_r {
        let (d, s) = diff_energy(comb_l, cr);
        de += d;
        se += s;
    }
    if se <= 1.0e-18 {
        return 0.0;
    }
    let dry_stereo = dry_r.map_or(0.0, |dr| {
        let (dd, ds) = diff_energy(dry_l, dr);
        if ds > 1.0e-18 { (dd / ds).sqrt() } else { 0.0 }
    });
    let wet_stereo = (de / se).sqrt().clamp(0.0, 1.0);
    if dry_stereo < 0.02 {
        wet_stereo
    } else {
        wet_stereo.max((wet_stereo - dry_stereo).abs())
    }
}

#[cfg(test)]
mod tests {
    use super::super::fft::{ADAPTIVE_FRAME_SAMPLES, CYCLIC_WINDOW_SAMPLES};
    use super::*;

    #[test]
    fn test_physics_probe_short_lags_stereo_comb_dynamics_and_insert_guards() {
        let mut meta = BTreeMap::new();
        insert_f64(&mut meta, "nan_key", f64::NAN);
        insert_f64(&mut meta, "neg_zero", -1.0e-9);
        assert_eq!(meta["nan_key"], serde_json::json!(0.0));
        assert_eq!(meta["neg_zero"], serde_json::json!(0.0));

        assert_eq!(estimate_best_lag(&[0.0; 100], &[0.0; 100], 64), 0);
        assert_eq!(compute_windowed_coherence(&[0.1; 128], &[0.1; 128]), 0.0);
        assert_eq!(
            compute_windowed_coherence(&vec![0.0; 2_048], &vec![0.0; 2_048]),
            0.0
        );

        let a = [0.2_f32; 8];
        let b = [0.3_f32; 8];
        assert_eq!(aligned_slices(&a, &b, -3).0.len(), 5);
        assert_eq!(aligned_slices(&a, &b, 3).1.len(), 5);
        assert_eq!(aligned_slices(&a, &b, 99).0.len(), 8);

        assert_eq!(
            compute_stereo_diff_ratio(
                &[0.0; 64],
                Some(&[0.0; 64]),
                &[0.0; 64],
                None,
                &[0.0; 64],
                None
            ),
            0.0
        );
        let l: Vec<f32> = (0..256).map(|i| 0.2 * ((i as f32) * 0.1).sin()).collect();
        let r: Vec<f32> = (0..256)
            .map(|i| 0.2 * ((i as f32) * 0.1 + 0.8).sin())
            .collect();
        assert!(compute_stereo_diff_ratio(&l, Some(&r), &l, Some(&r), &l, Some(&r)) > 0.0);

        // Multi-level coreset bursts exercise loud/mid/quiet dynamic buckets; periodic comb exercises
        // subharmonic, HPF/LPF transfer slope, and ring-mod sideband estimation.
        let mut dry = vec![0.0_f32; ADAPTIVE_FRAME_SAMPLES];
        let mut wet = vec![0.0_f32; ADAPTIVE_FRAME_SAMPLES];
        let bins = [23_usize, 57, 131];
        for i in 0..ADAPTIVE_FRAME_SAMPLES {
            let amp = if i < 1_024 {
                0.015
            } else if i < 2_048 {
                0.06
            } else {
                0.22
            };
            let phase = 2.0 * std::f64::consts::PI * (i as f64) / (CYCLIC_WINDOW_SAMPLES as f64);
            let mut d = 0.0_f64;
            for &b in &bins {
                d += amp * 0.35 * (b as f64 * phase).sin();
            }
            dry[i] = d as f32;
            let rm = 1.0 + 0.35 * (7.0 * phase).sin();
            wet[i] = (0.8 * d * rm + 0.08 * (10.0 * phase).sin()) as f32;
        }
        let res = extract_star_physics_from_audio(
            &dry,
            Some(&dry),
            &wet,
            Some(&wet),
            &dry,
            &wet,
            Some(&wet),
            &wet[..1_024],
            None,
            &bins,
        );
        assert!(res.metadata.contains_key("phys_coherence"));
        assert!(res.metadata.contains_key("phys_sideband_ratio"));
    }

    #[test]
    fn test_static_hardclip_tilt_haas_beats_do_not_trigger_legacy_chorus_lfo_fallback() {
        let render_rig = |dry: &[f32], lfo_hz: Option<f64>| -> (Vec<f32>, Vec<f32>) {
            let k = (core::f64::consts::PI * 400.0 / SR_48K).tan();
            let k2 = k * k;
            let d = 1.0 + k * core::f64::consts::SQRT_2 + k2;
            let (b0, b1, b2, a1, a2) = (
                1.0 / d,
                -2.0 / d,
                1.0 / d,
                2.0 * (k2 - 1.0) / d,
                (1.0 - k * core::f64::consts::SQRT_2 + k2) / d,
            );
            let (mut z1, mut z2) = (0.0_f64, 0.0_f64);
            let mut ring = [0.0_f64; 64];
            let mut wp = 0_usize;
            let mut wl = Vec::with_capacity(dry.len());
            let mut wr = Vec::with_capacity(dry.len());
            for (i, &x32) in dry.iter().enumerate() {
                let am = lfo_hz.map_or(1.0, |hz| {
                    1.0 + 0.35 * (core::f64::consts::TAU * hz * (i as f64) / SR_48K).sin()
                });
                let nl = (3.6 * f64::from(x32) + 0.06).clamp(-0.32, 0.41) * am;
                let hp = b0 * nl + z1;
                z1 = b1 * nl - a1 * hp + z2;
                z2 = b2 * nl - a2 * hp;
                ring[wp] = hp;
                let r_del = ring[(wp + 64 - 37) % 64];
                wp = (wp + 1) % 64;
                wl.push((0.75 * nl) as f32);
                wr.push((0.75 * r_del) as f32);
            }
            (wl, wr)
        };

        let make_probe = |len: usize, f1: f64, f2: f64| -> Vec<f32> {
            let mut s = 0x9E37_79B9_7F4A_7C15_u64;
            (0..len)
                .map(|i| {
                    s ^= s << 13;
                    s ^= s >> 7;
                    s ^= s << 17;
                    let bb = (((s >> 40) as f64) / ((1_u32 << 24) as f64) - 0.5) * 0.35;
                    let t = (i as f64) / SR_48K;
                    let chord = 0.11 * (core::f64::consts::TAU * f1 * t).sin()
                        + 0.11 * (core::f64::consts::TAU * f2 * t).sin();
                    (bb + chord) as f32
                })
                .collect()
        };

        for (f1, f2) in [(440.0, 446.5), (440.0, 450.0)] {
            let dry = make_probe(4 * 48_000, f1, f2);
            let (wl, wr) = render_rig(&dry, None);
            let cs = &dry[..13_824];
            let (cwl, cwr) = (&wl[..13_824], &wr[..13_824]);
            let phys_with_probe = extract_star_physics_from_input(&StarAudioProbeInput {
                coreset_dry_l: cs,
                coreset_dry_r: Some(cs),
                coreset_wet_l: cwl,
                coreset_wet_r: Some(cwr),
                comb_dry_l: &dry[..4_608],
                comb_wet_l: &wl[..4_608],
                comb_wet_r: Some(&wr[..4_608]),
                tail_wet_l: &[0.0; 1_024],
                tail_wet_r: None,
                lfo_probe_dry_l: Some(&dry),
                lfo_probe_wet_l: Some(&wl),
                lfo_probe_wet_r: Some(&wr),
                carrier_bins: &[23, 57],
            });
            assert!(
                phys_with_probe.extracted.lfo_freqs_hz.is_empty(),
                "beat ({f1},{f2}) emitted {:?}",
                phys_with_probe.extracted.lfo_freqs_hz
            );
            assert_eq!(phys_with_probe.metadata["phys_lfo_hz"], 0.0);
            assert_eq!(phys_with_probe.metadata["phys_lfo_depth"], 0.0);

            let phys_coreset_only = extract_star_physics_from_audio(
                cs,
                Some(cs),
                cwl,
                Some(cwr),
                &dry[..4_608],
                &wl[..4_608],
                Some(&wr[..4_608]),
                &[0.0; 1_024],
                None,
                &[23, 57],
            );
            assert!(phys_coreset_only.extracted.lfo_freqs_hz.is_empty());
            assert_eq!(phys_coreset_only.metadata["phys_lfo_hz"], 0.0);
        }

        // Genuine 1.3 Hz LFO on the same asymmetric HardClip + tilt + 37-Haas + 6.5 Hz beat survives.
        let dry_lfo = make_probe(4 * 48_000, 440.0, 446.5);
        let (wl_lfo, wr_lfo) = render_rig(&dry_lfo, Some(1.3));
        let phys_lfo = extract_star_physics_from_input(&StarAudioProbeInput {
            coreset_dry_l: &dry_lfo[..13_824],
            coreset_dry_r: Some(&dry_lfo[..13_824]),
            coreset_wet_l: &wl_lfo[..13_824],
            coreset_wet_r: Some(&wr_lfo[..13_824]),
            comb_dry_l: &dry_lfo[..4_608],
            comb_wet_l: &wl_lfo[..4_608],
            comb_wet_r: Some(&wr_lfo[..4_608]),
            tail_wet_l: &[0.0; 1_024],
            tail_wet_r: None,
            lfo_probe_dry_l: Some(&dry_lfo),
            lfo_probe_wet_l: Some(&wl_lfo),
            lfo_probe_wet_r: Some(&wr_lfo),
            carrier_bins: &[23, 57],
        });
        assert!(
            phys_lfo
                .extracted
                .lfo_freqs_hz
                .iter()
                .any(|&f| (f - 1.3).abs() < 0.2),
            "expected 1.3 Hz LFO, got {:?}",
            phys_lfo.extracted.lfo_freqs_hz
        );
        assert!(
            phys_lfo
                .extracted
                .lfo_freqs_hz
                .iter()
                .all(|&f| (f - 6.5).abs() > 0.3 && (f - 6.65).abs() > 0.2)
        );
    }

    #[test]
    fn test_physics_probe_legacy_fallback_when_insufficient_audio_and_pitch_branches() {
        // When `#5 lfo_tracker` cannot analyze any `>= 4,800`-sample segment (short coreset/comb_dry,
        // no lfo_probe, silent tail), legacy comb stereo chorus fallback still activates if >= 9,600.
        let n_comb = 14_400;
        let comb_wl: Vec<f32> = (0..n_comb)
            .map(|i| 0.35 * (core::f32::consts::TAU * 520.0 * (i as f32) / 48_000.0).sin())
            .collect();
        let comb_wr: Vec<f32> = (0..n_comb)
            .map(|i| {
                let env = 0.5 + 0.4 * (core::f32::consts::TAU * 2.4 * (i as f32) / 48_000.0).sin();
                comb_wl[i] * (1.0 - env)
            })
            .collect();
        let short_cs = [0.2_f32; 2_048];
        let fallback_res = extract_star_physics_from_audio(
            &short_cs,
            Some(&short_cs),
            &short_cs,
            Some(&short_cs),
            &short_cs,
            &comb_wl,
            Some(&comb_wr),
            &[0.0; 1_024],
            None,
            &[23],
        );
        assert!(
            fallback_res
                .extracted
                .lfo_freqs_hz
                .iter()
                .any(|&f| (f - 2.4).abs() < 0.4),
            "expected legacy chorus fallback ~2.4 Hz, got {:?}",
            fallback_res.extracted.lfo_freqs_hz
        );
        assert!(
            fallback_res.metadata["phys_lfo_depth"]
                .as_f64()
                .unwrap_or(0.0)
                > 0.0
        );

        // Shimmer +12 semitones branch when Nyquist-bright tail exceeds comb HF ratio.
        let n_comb_per = ADAPTIVE_FRAME_SAMPLES;
        let comb_d: Vec<f32> = (0..n_comb_per)
            .map(|i| 0.4 * ((i as f32) * 0.05).sin())
            .collect();
        let tail_shim: Vec<f32> = (0..14_400)
            .map(|i| if i % 2 == 0 { 0.25 } else { -0.25 })
            .collect();
        let shim = extract_star_physics_from_audio(
            &comb_d,
            None,
            &comb_d,
            None,
            &comb_d,
            &comb_d,
            None,
            &tail_shim,
            None,
            &[23],
        );
        assert_eq!(shim.extracted.detected_pitch_shift_semitones, 12.0);
        assert_eq!(shim.extracted.detected_grain_size_ms, 24.0);
    }
}
