#![forbid(unsafe_code)]
//! First-Principles Multi-Observable `Quad-LFO` Physics Extractor (`stimulus::physics_probe::lfo_tracker`).
//!
//! Single `4.0 s` `P = 1_024` periodic multisine + synchronous `P`-averaged `O1..O4` (`observables`),
//! `coreset` Haas lag & `76,800`-aligned mains projection (`mains_and_lag`), settled-interior static
//! TI detector (`periodic_ti`), `[1, e^{-t/tau}, e^{-2t/tau}]` + tail-retry Brake guard
//! (`decay_and_brake`), `[0.15, 20.0] Hz` GLRT/BIC (`glrt_ols`), Harmonic-Manifold `M1..M3`
//! selection (`manifold`), complex-phasor `2f` skew (`skew`), and `TSYN` ratios (`lfo_inertia`).

mod decay_and_brake;
mod fast_fold;
mod glrt_ols;
mod lfo_inertia;
mod mains_and_lag;
mod manifold;
mod observables;
mod periodic_ti;
mod skew;

use core::f64::consts::TAU;

use decay_and_brake::{detrend_monotone_settling_decay, extract_stream_peaks_with_brake_guard};
use glrt_ols::{StreamPeak, extract_stream_peaks_glrt, project_out_tones};
use lfo_inertia::detect_polyrhythmic_ratios;
pub(crate) use mains_and_lag::estimate_coreset_stereo_lag_lr;
use manifold::select_fundamentals;
pub(crate) use observables::butterworth4_25hz_decimate_32;
use observables::{StreamKind, build_observables_from_segment};
use periodic_ti::{is_dry_periodic_1024, is_periodic_static_ti_1024, is_periodic_static_ti_legacy};
use skew::estimate_skew_from_stream;

const MIN_ANALYZABLE_SAMPLES_48K: usize = 4_800;
const MAX_LFO_PEAKS: usize = 4;
const MIN_PEAK_SEPARATION_HZ: f64 = 0.18;

const _: () = assert!(MIN_ANALYZABLE_SAMPLES_48K >= 4_800 && MAX_LFO_PEAKS == 4);

/// Extracted multi-observable LFO summary from aligned dry/wet segments.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct LfoTrackerOutput {
    pub lfo_freqs_hz: Vec<f64>,
    pub lfo_skew: [f64; 4],
    pub primary_depth: f64,
    pub brake_detected: bool,
    pub polyrhythmic_ratios: Vec<(u8, u8)>,
    pub tsyn_polyrhythm_detected: bool,
    pub static_ti_proven: bool,
    pub analyzed: bool,
}

fn analyze_segment_observables(
    dry_opt: Option<&[f32]>,
    wet_l: &[f32],
    wet_r_opt: Option<&[f32]>,
    haas_lag_hint: Option<isize>,
) -> LfoTrackerOutput {
    let min_len = [dry_opt, wet_r_opt]
        .into_iter()
        .flatten()
        .fold(wet_l.len(), |m, s| m.min(s.len()));
    if min_len < MIN_ANALYZABLE_SAMPLES_48K {
        return LfoTrackerOutput::default();
    }
    let mut out = LfoTrackerOutput {
        analyzed: true,
        ..Default::default()
    };
    let is_p1024 = dry_opt.is_some_and(|d| is_dry_periodic_1024(d, min_len));
    if is_p1024 && dry_opt.is_some_and(|d| is_periodic_static_ti_1024(d, wet_l, wet_r_opt, min_len))
    {
        out.static_ti_proven = true;
        return out;
    }
    if !is_p1024
        && dry_opt.is_some_and(|d| is_periodic_static_ti_legacy(d, wet_l, wet_r_opt, min_len))
    {
        out.static_ti_proven = true;
        return out;
    }
    let dry_slice = dry_opt.map(|d| &d[..min_len]);
    let wet_l_slice = &wet_l[..min_len];
    let wet_r_slice = wet_r_opt.map(|r| &r[..min_len]);
    let Some(bundle) = build_observables_from_segment(
        dry_slice,
        wet_l_slice,
        wet_r_slice,
        haas_lag_hint,
        is_p1024,
    ) else {
        return out;
    };

    let mut all_peaks: Vec<StreamPeak> = Vec::new();
    let mut brake_detected = false;
    let mut any_tail_used = false;
    let mut stream_peaks: Vec<(Vec<StreamPeak>, bool)> = Vec::with_capacity(bundle.streams.len());
    let mut detrended_streams: Vec<Vec<f64>> = Vec::with_capacity(bundle.streams.len());

    for (idx, st) in bundle.streams.iter().enumerate() {
        let det = detrend_monotone_settling_decay(&st.values);
        if st.std_dev >= st.min_std {
            let (peaks, brk, tail_used) = extract_stream_peaks_with_brake_guard(
                &det,
                &bundle.wet_p_dec_trimmed,
                st.min_std,
                idx,
                st.kind,
                bundle.dry_band_logs.as_ref(),
                !is_p1024,
            );
            brake_detected |= brk;
            any_tail_used |= tail_used;
            stream_peaks.push((peaks, tail_used));
        } else {
            stream_peaks.push((Vec::new(), false));
        }
        detrended_streams.push(det);
    }

    let aligned_streams: Vec<Vec<f64>> = if any_tail_used {
        let tail_streams: Vec<Vec<f64>> = detrended_streams
            .iter()
            .map(|v| {
                let half = v.len() / 2;
                let tail = &v[half..];
                let mean = tail.iter().sum::<f64>() / (tail.len().max(1) as f64);
                tail.iter().map(|&x| x - mean).collect()
            })
            .collect();
        let tail_dry: Option<[Vec<f64>; 4]> = bundle.dry_band_logs.as_ref().map(|d| {
            core::array::from_fn(|b| {
                let sl = &d[b][d[b].len() / 2..];
                let mean = sl.iter().sum::<f64>() / (sl.len().max(1) as f64);
                sl.iter().map(|&x| x - mean).collect()
            })
        });
        for (idx, ((peaks, tail_used), st)) in
            stream_peaks.into_iter().zip(&bundle.streams).enumerate()
        {
            if tail_used {
                all_peaks.extend(peaks);
            } else if st.std_dev >= st.min_std {
                all_peaks.extend(extract_stream_peaks_glrt(
                    &tail_streams[idx],
                    st.min_std,
                    idx,
                    st.kind,
                    tail_dry.as_ref(),
                    !is_p1024,
                ));
            }
        }
        tail_streams
    } else {
        for (peaks, _) in stream_peaks {
            all_peaks.extend(peaks);
        }
        detrended_streams
    };
    let stream_slices: Vec<&[f64]> = aligned_streams.iter().map(Vec::as_slice).collect();
    let mut accepted = select_fundamentals(all_peaks, &stream_slices, is_p1024);
    if is_p1024 {
        fast_fold::filter_nonperiodic_candidates(wet_l_slice, wet_r_slice, &mut accepted);
    }

    out.brake_detected = brake_detected;
    if accepted.is_empty() {
        return out;
    }

    let accepted_freqs: Vec<f64> = accepted.iter().map(|p| p.freq_hz).collect();
    for (idx, pk) in accepted.iter().enumerate().take(MAX_LFO_PEAKS) {
        let owner_idx = pk.owner_stream_idx;
        let same_stream_2f = accepted.iter().any(|o| {
            o.owner_stream_idx == owner_idx && (o.freq_hz - 2.0 * pk.freq_hz).abs() <= 0.12
        });
        if !same_stream_2f {
            let st = &bundle.streams[owner_idx];
            let vals = stream_slices[owner_idx];
            let others: Vec<f64> = accepted_freqs
                .iter()
                .copied()
                .filter(|&f| (f - pk.freq_hz).abs() > 0.12 && (f - 2.0 * pk.freq_hz).abs() > 0.12)
                .collect();
            let clean_vals = if !st.is_log_am && !others.is_empty() {
                Some(project_out_tones(vals, &others))
            } else {
                None
            };
            out.lfo_skew[idx] = estimate_skew_from_stream(
                clean_vals.as_deref().unwrap_or(vals),
                st.is_log_am,
                pk.freq_hz,
            );
        }
    }

    let primary_idx = accepted[0].owner_stream_idx;
    let primary_std = if bundle.streams[primary_idx].kind == StreamKind::O2ContrastMonoCh {
        bundle
            .streams
            .iter()
            .find(|s| s.kind == StreamKind::O1LogAm)
            .map_or(bundle.streams[primary_idx].std_dev, |s| s.std_dev)
            .max(bundle.streams[primary_idx].std_dev)
    } else {
        bundle.streams[primary_idx].std_dev
    };
    out.primary_depth = primary_std.clamp(0.0, 1.0);
    out.lfo_freqs_hz = accepted_freqs;
    out.polyrhythmic_ratios = detect_polyrhythmic_ratios(&out.lfo_freqs_hz);
    out.tsyn_polyrhythm_detected = !out.polyrhythmic_ratios.is_empty();
    out
}

/// Aligned dry/wet segment bundle passed to [`extract_multi_observable_lfos`].
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct LfoProbeSegments<'a> {
    pub dc_l: &'a [f32],
    pub wc_l: &'a [f32],
    pub coreset_wet_r: Option<&'a [f32]>,
    pub haas_lag_hint: Option<isize>,
    pub comb_dry_l: &'a [f32],
    pub comb_wet_l: &'a [f32],
    pub comb_wet_r: Option<&'a [f32]>,
    pub tail_wet_l: &'a [f32],
    pub tail_wet_r: Option<&'a [f32]>,
    pub tail_energy_ratio: f64,
}

/// Extracts up to `4` fundamental LFO rates (`0.15..16.0 Hz`), depth, `0 Hz` Brake, and `TSYN` ratios.
#[must_use]
pub(crate) fn extract_multi_observable_lfos(segs: &LfoProbeSegments<'_>) -> LfoTrackerOutput {
    let mut best = analyze_segment_observables(
        Some(segs.dc_l),
        segs.wc_l,
        segs.coreset_wet_r,
        segs.haas_lag_hint,
    );
    let mut analyzed = best.analyzed;
    if best.lfo_freqs_hz.is_empty() && segs.comb_wet_l.len() >= MIN_ANALYZABLE_SAMPLES_48K {
        let c = analyze_segment_observables(
            Some(segs.comb_dry_l),
            segs.comb_wet_l,
            segs.comb_wet_r,
            None,
        );
        analyzed |= c.analyzed;
        if !c.lfo_freqs_hz.is_empty() || c.brake_detected {
            best = c;
        }
    }
    if !best.static_ti_proven
        && segs.wc_l.len() < 144_000
        && segs.tail_energy_ratio > 0.005
        && segs.tail_wet_l.len() >= MIN_ANALYZABLE_SAMPLES_48K
    {
        let tail = analyze_segment_observables(None, segs.tail_wet_l, segs.tail_wet_r, None);
        analyzed |= tail.analyzed;
        if best.lfo_freqs_hz.is_empty() && !tail.lfo_freqs_hz.is_empty() {
            best = tail;
        } else {
            for &f in &tail.lfo_freqs_hz {
                if best.lfo_freqs_hz.len() < MAX_LFO_PEAKS
                    && best
                        .lfo_freqs_hz
                        .iter()
                        .all(|&e| (e - f).abs() >= MIN_PEAK_SEPARATION_HZ)
                {
                    best.lfo_freqs_hz.push(f);
                }
            }
            if !tail.lfo_freqs_hz.is_empty() {
                best.polyrhythmic_ratios = detect_polyrhythmic_ratios(&best.lfo_freqs_hz);
                best.tsyn_polyrhythm_detected = !best.polyrhythmic_ratios.is_empty();
            }
        }
    }
    best.analyzed = analyzed;
    best
}

/// Estimates dominant single LFO rate (`Hz`) and modulation depth across `1 ms` RMS envelope bins.
#[must_use]
pub(super) fn estimate_lfo_modulation_1khz(env_ms: &[f64]) -> (f64, f64) {
    let mean = (env_ms.iter().sum::<f64>() / (env_ms.len().max(1) as f64)).max(1.0e-9);
    let norm: Vec<f64> = env_ms.iter().map(|&e| (e / mean) - 1.0).collect();
    let depth = (norm.iter().map(|&x| x * x).sum::<f64>() / (norm.len().max(1) as f64))
        .sqrt()
        .clamp(0.0, 1.0);
    if env_ms.len() < 200 || depth < 0.04 {
        return (0.0, if env_ms.len() < 200 { 0.0 } else { depth });
    }
    let (mut best_hz, mut best_pow, mut sum_pow) = (0.0, 0.0, 0.0);
    for k in 0..=54 {
        let hz = 0.4 + 0.25 * (k as f64);
        let w = TAU * hz * 1.0e-3;
        let (re, im) = norm.iter().enumerate().fold((0.0, 0.0), |(r, i), (t, &x)| {
            let (sn, cs) = (w * (t as f64)).sin_cos();
            (r + x * cs, i + x * sn)
        });
        let p = re * re + im * im;
        if p > best_pow {
            (best_pow, best_hz) = (p, hz);
        }
        sum_pow += p;
    }
    (
        if best_pow > 2.8 * (sum_pow / 55.0) {
            best_hz
        } else {
            0.0
        },
        depth,
    )
}

#[cfg(test)]
mod tests {
    use super::observables::SR_48K;
    use super::*;
    use crate::stimulus::batch::synthesize_sustained_4band_lfo_probe_48k;

    #[test]
    fn test_static_ti_periodic_and_quad_lfo_4band_probe() {
        let (p, n, mut z, mut zq) = (16_384_usize, 4 * 48_000, 0.0_f64, 0.0_f64);
        let r1: Vec<f32> = (0..3 * p)
            .map(|i| 0.2 * ((i % p) as f32) / (p as f32))
            .collect();
        let probe = synthesize_sustained_4band_lfo_probe_48k(&[0x77; 256], n);
        let [mut wl, mut wr, mut ql, mut qr] = core::array::from_fn(|_| vec![0.0_f32; n]);
        let mut ring = vec![0.0_f64; n];
        for (i, &x) in probe.iter().enumerate() {
            let (t, xd) = ((i as f64) / SR_48K, f64::from(x));
            z += 0.25 * ((3.6 * xd + 0.06).clamp(-0.32, 0.41) - 0.06 - z);
            wl[i] = ((2.2 * z + 0.04).clamp(-0.40, 0.45) - 0.04) as f32;
            wr[i] = if i >= 37 { wl[i - 37] } else { 0.0 };
            let (p0, tilt, pan) = (
                TAU * 0.4 * t + 0.3,
                0.38 * (TAU * 1.3 * t + 0.7).sin(),
                0.26 * (TAU * 3.7 * t - 0.5).sin(),
            );
            let am = 1.0 + 0.25 * (p0.cos() + 0.68 * (2.0 * p0).cos());
            zq += 0.30 * (xd - zq);
            ring[i] = (1.0 - tilt) * zq + (1.0 + tilt) * (xd - zq);
            let d = 18.0 + 14.0 * (TAU * 6.4 * t + 1.2).cos();
            let j = i.saturating_sub(d.floor() as usize);
            let dd = if i >= 40 {
                (1.0 - d.fract()) * ring[j] + d.fract() * ring[j - 1]
            } else {
                ring[i]
            };
            (ql[i], qr[i]) = (
                (0.8 * am * (1.0 + pan) * ring[i]) as f32,
                (0.8 * am * (1.0 - pan) * dd) as f32,
            );
        }
        let mut s = LfoProbeSegments {
            dc_l: &r1,
            wc_l: &r1,
            coreset_wet_r: Some(&r1),
            ..Default::default()
        };
        assert!(extract_multi_observable_lfos(&s).lfo_freqs_hz.is_empty());
        (s.dc_l, s.wc_l, s.coreset_wet_r) = (&probe, &wl, Some(&wr[..]));
        assert!(extract_multi_observable_lfos(&s).lfo_freqs_hz.is_empty());
        (s.wc_l, s.coreset_wet_r) = (&ql, Some(&qr[..]));
        let out = extract_multi_observable_lfos(&s);
        assert!(
            out.lfo_freqs_hz.len() == 4
                && out.lfo_skew.iter().any(|&v| v > 0.40)
                && [0.4, 1.3, 3.7, 6.4]
                    .iter()
                    .all(|&f| out.lfo_freqs_hz.iter().any(|&x| (x - f).abs() <= 0.05)),
            "got {:?} skew {:?}",
            out.lfo_freqs_hz,
            out.lfo_skew
        );
        (s.dc_l, s.wc_l, s.coreset_wet_r) = (&[], &[], None);
        (s.comb_dry_l, s.comb_wet_l, s.comb_wet_r) = (&probe, &ql, Some(&qr[..]));
        (s.tail_wet_l, s.tail_energy_ratio) = (&ql[..n / 2], 0.2);
        let env: Vec<f64> = (0..500)
            .map(|m| 1.0 + 0.35 * (TAU * 2.5 * (m as f64) * 1.0e-3).sin())
            .collect();
        assert!(extract_multi_observable_lfos(&s).lfo_freqs_hz.len() == 4);
        assert!(
            (estimate_lfo_modulation_1khz(&env).0 - 2.5).abs() < 0.4
                && estimate_lfo_modulation_1khz(&env[..100]) == (0.0, 0.0)
                && estimate_lfo_modulation_1khz(&vec![1.0; 250]).0 == 0.0
        );
    }

    #[test]
    fn test_real_dsp_harm_trem_leslie_biphase_chorus_brake_and_aperiodic_fallback() {
        let n = 4 * 48_000;
        let probe = synthesize_sustained_4band_lfo_probe_48k(&[0x99; 256], n);
        let run =
            |mode: u8, f1: f64, f2: f64, p1: f64, p2: f64, mix: f64, depth: f64, want: &[f64]| {
                let (mut zl, mut zr, mut rl, mut rr) =
                    (0.0_f64, 0.0_f64, vec![0.0; 512], vec![0.0; 512]);
                let (mut wl, mut wr) = (vec![0.0_f32; n], vec![0.0_f32; n]);
                for (i, &x) in probe.iter().enumerate() {
                    let (xd, t, wi) = (f64::from(x), (i as f64) / SR_48K, i % 512);
                    (zl, zr, rl[wi], rr[wi]) =
                        (zl + 0.14 * (xd - zl), zr + 0.14 * (xd - zr), xd, xd);
                    let (lo_l, hi_l, lo_r, hi_r) = (zl, xd - zl, zr, xd - zr);
                    let (s1, s2) = ((TAU * f1 * t + p1).sin(), (TAU * f2 * t + p2).sin());
                    let rd = |ring: &[f64], d: f64| {
                        let i0 = (wi + 512 - (d.floor() as usize)) % 512;
                        ring[i0] * (1.0 - d.fract()) + ring[(i0 + 511) % 512] * d.fract()
                    };
                    let (yl, yr) = match mode {
                        0 => {
                            let dl = 24.0 + depth * s2;
                            let dr = 24.0
                                + depth * (TAU * f2 * t + p2 + core::f64::consts::FRAC_PI_2).sin();
                            (
                                (1.0 + 0.55 * s1) * lo_l
                                    + (1.0 - 0.55 * s1) * hi_l
                                    + mix * rd(&rl, dl),
                                (1.0 - 0.55 * s1) * lo_r
                                    + (1.0 + 0.55 * s1) * hi_r
                                    + mix * rd(&rr, dr),
                            )
                        }
                        3 => {
                            let (hl, hr) = (
                                rd(&rl, 24.0 + 2.8 * s2) * (1.0 + 0.5 * s2),
                                rd(&rr, 24.0 - 2.8 * s2) * (1.0 - 0.5 * s2),
                            );
                            (
                                lo_l * (1.0 + 0.45 * s1) + mix * hl,
                                lo_r * (1.0 - 0.45 * s1) + mix * hr,
                            )
                        }
                        _ => (
                            (1.0 + 0.45 * s1) * (lo_l * (1.0 + 0.5 * s2) + hi_l * (1.0 - 0.5 * s2)),
                            (1.0 + 0.45 * s1) * (lo_r * (1.0 - 0.5 * s2) + hi_r * (1.0 + 0.5 * s2)),
                        ),
                    };
                    (wl[i], wr[i]) = (yl as f32, yr as f32);
                }
                let out = extract_multi_observable_lfos(&LfoProbeSegments {
                    dc_l: &probe,
                    wc_l: &wl,
                    coreset_wet_r: Some(&wr),
                    haas_lag_hint: Some(0),
                    ..Default::default()
                });
                let ok = out.lfo_freqs_hz.len() == want.len()
                    && want
                        .iter()
                        .all(|&w| out.lfo_freqs_hz.iter().any(|&g| (g - w).abs() <= 0.14));
                if !ok {
                    let diag_peaks: Vec<(usize, StreamKind, f64, f64, f64)> =
                        build_observables_from_segment(Some(&probe), &wl, Some(&wr), Some(0), true)
                            .map(|b| {
                                b.streams
                                    .iter()
                                    .enumerate()
                                    .flat_map(|(i, st)| {
                                        let sd = st.std_dev;
                                        glrt_ols::extract_stream_peaks_glrt(
                                            &st.values, st.min_std, i, st.kind, None, false,
                                        )
                                        .into_iter()
                                        .map(move |p| (i, st.kind, p.freq_hz, p.snr, sd))
                                    })
                                    .collect()
                            })
                            .unwrap_or_default();
                    panic!(
                        "mode={mode} got={:?} want={want:?} peaks={diag_peaks:?}",
                        out.lfo_freqs_hz
                    );
                }
            };
        run(0, 3.70, 1.80, 2.2, 0.3, 0.5, 3.2, &[3.7, 1.8]);
        run(0, 3.70, 2.00, 0.2, 0.8, 0.5, 3.2, &[3.7, 2.0]);
        run(0, 3.70, 1.71, 1.9, 2.6, 0.5, 3.2, &[3.7, 1.71]);
        run(3, 0.80, 6.70, 0.3, 0.7, 0.7, 3.2, &[0.8, 6.7]);
        run(4, 1.70, 3.40, 0.0, 1.1, 0.0, 0.0, &[1.7, 3.4]);

        // Aperiodic white noise fallback check
        let mut s = 0xDEAD_BEEF_1234_5678_u64;
        let white: Vec<f32> = (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                ((((s >> 40) as f64) / ((1_u32 << 24) as f64) - 0.5) * 0.34) as f32
            })
            .collect();
        let (mut wl_a, mut wr_a) = (vec![0.0_f32; n], vec![0.0_f32; n]);
        for i in 0..n {
            let t = (i as f64) / SR_48K;
            let x = f64::from(white[i]);
            wl_a[i] = (x * (1.0 + 0.4 * (TAU * 0.78 * t).sin())) as f32;
            wr_a[i] = (x * (1.0 - 0.4 * (TAU * 6.49 * t).cos())) as f32;
        }
        let out_ap = extract_multi_observable_lfos(&LfoProbeSegments {
            dc_l: &white,
            wc_l: &wl_a,
            coreset_wet_r: Some(&wr_a),
            ..Default::default()
        });
        assert!(
            out_ap.lfo_freqs_hz.len() == 2
                && [0.78, 6.49]
                    .iter()
                    .all(|&w| out_ap.lfo_freqs_hz.iter().any(|&g| (g - w).abs() <= 0.14)),
            "aperiodic fallback got={:?}",
            out_ap.lfo_freqs_hz
        );

        // Edge guards: empty segment, comb fallback, tail merge, and 1kHz envelope estimator
        assert!(!extract_multi_observable_lfos(&LfoProbeSegments::default()).analyzed);
        let comb_out = extract_multi_observable_lfos(&LfoProbeSegments {
            comb_dry_l: &white[..24_000],
            comb_wet_l: &wl_a[..24_000],
            tail_wet_l: &wr_a[..24_000],
            tail_energy_ratio: 0.05,
            ..Default::default()
        });
        assert!(comb_out.analyzed);
        assert!(!comb_out.lfo_freqs_hz.is_empty());
        assert_eq!(estimate_lfo_modulation_1khz(&[1.0; 100]), (0.0, 0.0));
        let env_1khz: Vec<f64> = (0..1_000)
            .map(|t| 1.0 + 0.35 * (TAU * 4.4 * (t as f64) * 1.0e-3).sin())
            .collect();
        let (r_1k, d_1k) = estimate_lfo_modulation_1khz(&env_1khz);
        assert!((r_1k - 4.4).abs() <= 0.3 && d_1k > 0.2);
    }
}
