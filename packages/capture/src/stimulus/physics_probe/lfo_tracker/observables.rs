#![forbid(unsafe_code)]
//! Synchronous `P = 1_024` boxcar + `4`-pole `25 Hz` Butterworth AA LPF (`1.5 kHz` decimation),
//! incoherent-stereo `4`-band contrast (`0.5 * (E_L,b + E_R,b)` + per-channel `O2_L/R`),
//! signed `ILD` (`O3`), broadband & `<= 1.2 kHz` lag-1 `ITD` (`O4`, `O4_lo`), and seamless
//! aperiodic fallback (`lfo_tracker::observables`).

use core::f64::consts::FRAC_1_SQRT_2;

use super::mains_and_lag::{
    biquad_48k, estimate_periodic_stereo_lag_lr, project_out_mains_harmonics,
};

pub(super) const SR_48K: f64 = 48_000.0;
pub(super) const H_DECIM: usize = 32;
pub(super) const SR_DECIM_HZ: f64 = SR_48K / (H_DECIM as f64);
pub(super) const LFO_PROBE_PERIOD_SAMPLES: usize = 1_024;
const DECIM_TRIM_START_PERIODIC: usize = 300;
const DECIM_TRIM_START_APERIODIC: usize = 75;
const DECIM_TRIM_END: usize = 8;
const ITD_LOWBAND_HZ: f64 = 1_200.0;
const MIN_STD_O1_O2: f64 = 0.004;
const MIN_STD_O3: f64 = 0.015;
const MIN_STD_O4: f64 = 0.020;
const MIN_STD_O4_LO: f64 = 0.010;

const _: () = assert!(
    SR_DECIM_HZ == 1_500.0
        && LFO_PROBE_PERIOD_SAMPLES.is_multiple_of(H_DECIM)
        && DECIM_TRIM_START_PERIODIC == 300
        && DECIM_TRIM_START_APERIODIC == 75
        && DECIM_TRIM_END == 8
        && MIN_STD_O1_O2 < MIN_STD_O4_LO
        && MIN_STD_O4_LO < MIN_STD_O3
        && MIN_STD_O3 < MIN_STD_O4
);

/// Applies a causal `4`-pole `25 Hz` Butterworth AA LPF at `48 kHz` and decimates by `32` (`1.5 kHz`).
#[must_use]
pub(crate) fn butterworth4_25hz_decimate_32(signal_48k: &[f64]) -> Vec<f64> {
    if signal_48k.len() < H_DECIM {
        return Vec::new();
    }
    let q = |a: f64| 1.0 / (2.0 * (a * core::f64::consts::PI / 8.0).cos());
    let s1 = biquad_48k(signal_48k, 25.0, q(1.0), false, true);
    biquad_48k(&s1, 25.0, q(3.0), false, true)
        .into_iter()
        .step_by(H_DECIM)
        .collect()
}

/// Applies optional synchronous `P`-sample boxcar averaging (periodic re-summation every `P` samples)
/// ahead of `butterworth4_25hz_decimate_32`, placing exact spectral zeros on `k * (48_000 / P) Hz`.
#[must_use]
pub(super) fn butterworth4_25hz_decimate_32_sync(
    signal_48k: &[f64],
    period_p: Option<usize>,
) -> Vec<f64> {
    let Some(p) = period_p.filter(|&p| p > 1 && signal_48k.len() >= p) else {
        return butterworth4_25hz_decimate_32(signal_48k);
    };
    let mut boxcar = Vec::with_capacity(signal_48k.len());
    let mut acc = 0.0_f64;
    for (i, &v) in signal_48k.iter().enumerate() {
        if i >= p && i.is_multiple_of(p) {
            acc = signal_48k[(i + 1 - p)..=i].iter().sum();
        } else {
            acc += v;
            if i >= p {
                acc -= signal_48k[i - p];
            }
        }
        let denom = (i + 1).min(p) as f64;
        boxcar.push(acc / denom);
    }
    butterworth4_25hz_decimate_32(&boxcar)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum StreamKind {
    O1LogAm,
    O2ContrastAvg,
    O2ContrastMonoCh,
    O3Ild,
    O4ItdBroadband,
    O4ItdLowBand,
}

#[derive(Clone)]
pub(super) struct ObservableStream {
    pub kind: StreamKind,
    pub values: Vec<f64>,
    pub std_dev: f64,
    pub min_std: f64,
    pub is_log_am: bool,
}

pub(super) struct SegmentObservablesBundle {
    pub streams: Vec<ObservableStream>,
    pub wet_p_dec_trimmed: Vec<f64>,
    pub dry_band_logs: Option<[Vec<f64>; 4]>,
}

#[inline]
fn sum_sq(xs: &[f64]) -> f64 {
    xs.iter().map(|&v| v * v).sum()
}

#[inline]
fn decimate_sq(sig: &[f64], period_p: Option<usize>) -> Vec<f64> {
    let sq: Vec<f64> = sig.iter().map(|&v| v * v).collect();
    butterworth4_25hz_decimate_32_sync(&sq, period_p)
}

fn lr4(sig: &[f64], fc: f64, hp: bool) -> Vec<f64> {
    let s = biquad_48k(sig, fc, FRAC_1_SQRT_2, hp, false);
    biquad_48k(&s, fc, FRAC_1_SQRT_2, hp, false)
}

fn band_decimated_energies(x: &[f64], period_p: Option<usize>) -> [Vec<f64>; 4] {
    let (lo, hi) = (lr4(x, 1_000.0, false), lr4(x, 1_000.0, true));
    [
        decimate_sq(&lr4(&lo, 250.0, false), period_p),
        decimate_sq(&lr4(&lo, 250.0, true), period_p),
        decimate_sq(&lr4(&hi, 3_500.0, false), period_p),
        decimate_sq(&lr4(&lr4(&hi, 3_500.0, true), 8_000.0, false), period_p),
    ]
}

pub(super) fn make_stream(
    kind: StreamKind,
    raw: &[f64],
    min_std: f64,
    detrend: bool,
    is_log_am: bool,
) -> ObservableStream {
    let n = raw.len();
    if n < 16 {
        return ObservableStream {
            kind,
            values: Vec::new(),
            std_dev: 0.0,
            min_std,
            is_log_am,
        };
    }
    let (mx, my) = (((n - 1) as f64) * 0.5, raw.iter().sum::<f64>() / (n as f64));
    let (mut a, mut d) = (0.0, 0.0);
    if detrend {
        for (i, &y) in raw.iter().enumerate() {
            let dx = (i as f64) - mx;
            (a, d) = (a + dx * (y - my), d + dx * dx);
        }
    }
    let slope = if d > 1.0e-12 { a / d } else { 0.0 };
    let values: Vec<f64> = raw
        .iter()
        .enumerate()
        .map(|(i, &y)| (y - my) - slope * ((i as f64) - mx))
        .collect();
    let std_dev = (sum_sq(&values) / (n as f64)).sqrt();
    ObservableStream {
        kind,
        values,
        std_dev,
        min_std,
        is_log_am,
    }
}

#[derive(Clone, Copy)]
struct ContrastStreamCfg {
    dry_mean_p: f64,
    wet_mean_p: f64,
    trim: usize,
    end_m: usize,
    emit_o1: bool,
    kind_o2: StreamKind,
    detrend_o1: bool,
}

fn push_contrast_streams(
    bands: &[Vec<f64>; 4],
    dry_bands: Option<&[Vec<f64>; 4]>,
    cfg: ContrastStreamCfg,
    out: &mut Vec<ObservableStream>,
) -> Option<[Vec<f64>; 4]> {
    let count = (cfg.end_m - cfg.trim) as f64;
    let log_band = |s: &[f64]| -> (f64, Vec<f64>) {
        let ms = s[cfg.trim..cfg.end_m].iter().sum::<f64>() / count;
        let e = 1.0e-4 * ms.max(1.0e-15);
        (
            ms,
            s[cfg.trim..cfg.end_m]
                .iter()
                .map(|&x| (x.max(0.0) + e).ln())
                .collect(),
        )
    };
    let (mut ab, mut r_b, mut dbl_arr): (u8, [Vec<f64>; 4], [Vec<f64>; 4]) = Default::default();
    for b in 0..4 {
        let (mw, mut rb) = log_band(&bands[b]);
        let mut on = mw >= 0.01 * cfg.wet_mean_p;
        if let Some(d) = dry_bands {
            let (md, dl) = log_band(&d[b]);
            rb.iter_mut().zip(&dl).for_each(|(w, &x)| *w -= x);
            dbl_arr[b] = make_stream(StreamKind::O1LogAm, &dl, 0.0, false, false).values;
            on &= md >= 0.01 * cfg.dry_mean_p;
        }
        ab |= u8::from(on) << b;
        r_b[b] = rb;
    }
    if ab == 0 {
        ab = 0b1111;
    }
    let specs: &[(u8, u8, StreamKind, bool, bool)] = if cfg.emit_o1 {
        &[
            (15, 0, StreamKind::O1LogAm, cfg.detrend_o1, true),
            (12, 3, cfg.kind_o2, false, false),
            (6, 9, cfg.kind_o2, false, false),
        ]
    } else {
        &[
            (12, 3, cfg.kind_o2, false, false),
            (6, 9, cfg.kind_o2, false, false),
        ]
    };
    for &(pm, nm, kind, det, am) in specs {
        let mp = if pm & ab != 0 { pm & ab } else { pm };
        let mn = if nm & ab != 0 { nm & ab } else { nm };
        let (dp, dn) = (mp.count_ones().max(1) as f64, mn.count_ones().max(1) as f64);
        let mut v = vec![0.0_f64; cfg.end_m - cfg.trim];
        for b in 0..4 {
            let w = f64::from((mp >> b) & 1) / dp - f64::from((mn >> b) & 1) / dn;
            if w != 0.0 {
                v.iter_mut().zip(&r_b[b]).for_each(|(y, &r)| *y += w * r);
            }
        }
        out.push(make_stream(kind, &v, MIN_STD_O1_O2, det, am));
    }
    dry_bands.map(|_| dbl_arr)
}

#[derive(Clone, Copy)]
struct ItdStreamCfg {
    kind: StreamKind,
    min_std: f64,
    trim: usize,
    end_m: usize,
    period_p: Option<usize>,
}

fn push_itd_stream(ls: &[f64], rs: &[f64], cfg: ItdStreamCfg, out: &mut Vec<ObservableStream>) {
    let [mut itd48, mut el48, mut er48] = core::array::from_fn(|_| vec![0.0_f64; ls.len()]);
    for i in 1..ls.len() {
        itd48[i] = ls[i] * rs[i - 1] - ls[i - 1] * rs[i];
        el48[i] = (ls[i] - ls[i - 1]).powi(2);
        er48[i] = (rs[i] - rs[i - 1]).powi(2);
    }
    let [itd_d, el2, er2] =
        [&itd48, &el48, &er48].map(|s| butterworth4_25hz_decimate_32_sync(s, cfg.period_p));
    if itd_d.len() >= cfg.end_m {
        let count = (cfg.end_m - cfg.trim).max(1) as f64;
        let e2 = el2[cfg.trim..cfg.end_m].iter().sum::<f64>()
            + er2[cfg.trim..cfg.end_m].iter().sum::<f64>();
        let eps = 1.0e-4 * (e2 / (2.0 * count)).max(1.0e-15);
        let itd: Vec<f64> = (cfg.trim..cfg.end_m)
            .map(|i| itd_d[i] / (el2[i].max(0.0) * er2[i].max(0.0)).sqrt().max(eps))
            .collect();
        out.push(make_stream(cfg.kind, &itd, cfg.min_std, false, false));
    }
}

fn push_stereo(
    wl: &[f64],
    wr: &[f64],
    trim: usize,
    end_m: usize,
    mp: f64,
    period_p: Option<usize>,
    out: &mut Vec<ObservableStream>,
) {
    let (el_d, er_d, eps_st) = (
        decimate_sq(wl, period_p),
        decimate_sq(wr, period_p),
        1.0e-4 * mp,
    );
    if el_d.len() >= end_m && er_d.len() >= end_m {
        let ild: Vec<f64> = (trim..end_m)
            .map(|i| (el_d[i].max(0.0) + eps_st).ln() - (er_d[i].max(0.0) + eps_st).ln())
            .collect();
        out.push(make_stream(
            StreamKind::O3Ild,
            &ild,
            MIN_STD_O3,
            false,
            false,
        ));
    }

    push_itd_stream(
        wl,
        wr,
        ItdStreamCfg {
            kind: StreamKind::O4ItdBroadband,
            min_std: MIN_STD_O4,
            trim,
            end_m,
            period_p,
        },
        out,
    );

    let (ll, rr) = (
        biquad_48k(wl, ITD_LOWBAND_HZ, FRAC_1_SQRT_2, false, false),
        biquad_48k(wr, ITD_LOWBAND_HZ, FRAC_1_SQRT_2, false, false),
    );
    if sum_sq(&ll) >= 0.01 * sum_sq(wl).max(1.0e-18)
        && sum_sq(&rr) >= 0.01 * sum_sq(wr).max(1.0e-18)
    {
        push_itd_stream(
            &ll,
            &rr,
            ItdStreamCfg {
                kind: StreamKind::O4ItdLowBand,
                min_std: MIN_STD_O4_LO,
                trim,
                end_m,
                period_p,
            },
            out,
        );
    }
}

/// Builds the synchronized `1.5 kHz` multi-observable bundle (`O1`, incoherent `O2`, per-channel
/// `O2_L/R`, signed `ILD`, broadband `ITD`, and `<= 1.2 kHz` `O4_lo`) with seamless aperiodic fallback.
pub(super) fn build_observables_from_segment(
    dry_opt: Option<&[f32]>,
    wet_l: &[f32],
    wet_r_opt: Option<&[f32]>,
    haas_lag_hint: Option<isize>,
    is_periodic_1024: bool,
) -> Option<SegmentObservablesBundle> {
    let n = wet_l
        .len()
        .min(dry_opt.map_or(usize::MAX, |d| d.len()))
        .min(wet_r_opt.map_or(usize::MAX, |r| r.len()));
    if n < 4_800 {
        return None;
    }
    let lag = if let Some(wr) = wet_r_opt {
        haas_lag_hint
            .filter(|&h| 2 * h.unsigned_abs() + 1_024 <= n && h.unsigned_abs() <= 1_024)
            .unwrap_or_else(|| {
                estimate_periodic_stereo_lag_lr(&wet_l[..n], &wr[..n], is_periodic_1024)
            })
    } else {
        0
    };
    let (sl, sr) = (lag.min(0).unsigned_abs(), lag.max(0) as usize);
    let len = n - sl.max(sr);
    if len < 4_800 {
        return None;
    }
    let mut wl64: Vec<f64> = wet_l[sl..sl + len].iter().map(|&v| f64::from(v)).collect();
    let mut wr64_opt: Option<Vec<f64>> =
        wet_r_opt.map(|wr| wr[sr..sr + len].iter().map(|&v| f64::from(v)).collect());
    let mut dry64: Vec<f64> = dry_opt
        .map(|d| d[sl..sl + len].iter().map(|&v| f64::from(v)).collect())
        .unwrap_or_default();

    project_out_mains_harmonics(&mut wl64, is_periodic_1024);
    if let Some(ref mut wr64) = wr64_opt {
        project_out_mains_harmonics(wr64, is_periodic_1024);
    }
    let dry_mean_p = sum_sq(&dry64) / (len as f64);
    let has_dry = dry_mean_p > 1.0e-10;
    if has_dry {
        project_out_mains_harmonics(&mut dry64, is_periodic_1024);
    }

    let wet_p48: Vec<f64> = (0..len)
        .map(|i| {
            let (l, r) = (wl64[i], wr64_opt.as_ref().map_or(wl64[i], |wr| wr[i]));
            0.5 * (l * l + r * r)
        })
        .collect();
    let period_p = is_periodic_1024.then_some(LFO_PROBE_PERIOD_SAMPLES);
    let wet_p_dec = butterworth4_25hz_decimate_32_sync(&wet_p48, period_p);
    let m = wet_p_dec.len();
    let end_m = m.saturating_sub(if is_periodic_1024 {
        DECIM_TRIM_END.min(m / 16)
    } else {
        0
    });
    let trim = if is_periodic_1024 {
        DECIM_TRIM_START_PERIODIC.min(end_m / 6)
    } else {
        DECIM_TRIM_START_APERIODIC.min(end_m / 8)
    };
    if end_m < trim + 96 {
        return None;
    }
    let mean_wet_p = wet_p_dec[trim..end_m].iter().sum::<f64>() / ((end_m - trim) as f64);
    if mean_wet_p < 1.0e-9 {
        return None;
    }

    let db = has_dry.then(|| band_decimated_energies(&dry64, period_p));
    let mut streams = Vec::with_capacity(10);
    let dry_band_logs = if let Some(ref wr64) = wr64_opt {
        let wbl = band_decimated_energies(&wl64, period_p);
        let wbr = band_decimated_energies(wr64, period_p);
        let wb_incoh: [Vec<f64>; 4] = core::array::from_fn(|b| {
            wbl[b]
                .iter()
                .zip(&wbr[b])
                .map(|(&l, &r)| 0.5 * (l + r))
                .collect()
        });
        let dbl = push_contrast_streams(
            &wb_incoh,
            db.as_ref(),
            ContrastStreamCfg {
                dry_mean_p,
                wet_mean_p: mean_wet_p,
                trim,
                end_m,
                emit_o1: true,
                kind_o2: StreamKind::O2ContrastAvg,
                detrend_o1: !has_dry,
            },
            &mut streams,
        );
        let mean_l = (sum_sq(&wl64) / (len as f64)).max(1.0e-12);
        let mean_r = (sum_sq(wr64) / (len as f64)).max(1.0e-12);
        let _ = push_contrast_streams(
            &wbl,
            db.as_ref(),
            ContrastStreamCfg {
                dry_mean_p,
                wet_mean_p: mean_l,
                trim,
                end_m,
                emit_o1: false,
                kind_o2: StreamKind::O2ContrastMonoCh,
                detrend_o1: false,
            },
            &mut streams,
        );
        let _ = push_contrast_streams(
            &wbr,
            db.as_ref(),
            ContrastStreamCfg {
                dry_mean_p,
                wet_mean_p: mean_r,
                trim,
                end_m,
                emit_o1: false,
                kind_o2: StreamKind::O2ContrastMonoCh,
                detrend_o1: false,
            },
            &mut streams,
        );
        push_stereo(&wl64, wr64, trim, end_m, mean_wet_p, period_p, &mut streams);
        dbl
    } else {
        let wb = band_decimated_energies(&wl64, period_p);
        push_contrast_streams(
            &wb,
            db.as_ref(),
            ContrastStreamCfg {
                dry_mean_p,
                wet_mean_p: mean_wet_p,
                trim,
                end_m,
                emit_o1: true,
                kind_o2: StreamKind::O2ContrastAvg,
                detrend_o1: !has_dry,
            },
            &mut streams,
        )
    };

    Some(SegmentObservablesBundle {
        streams,
        wet_p_dec_trimmed: wet_p_dec[trim..end_m].to_vec(),
        dry_band_logs,
    })
}

#[cfg(test)]
mod tests {
    use core::f64::consts::TAU;

    use super::*;
    use crate::stimulus::batch::synthesize_sustained_4band_lfo_probe_48k;

    #[test]
    fn test_boxcar_1024_butterworth_achieves_deep_static_ti_nulling_and_60hz_rejection() {
        let s60: Vec<f64> = (0..48_000)
            .map(|i| (TAU * 60.0 * (i as f64) / SR_48K).sin())
            .collect();
        let stop = butterworth4_25hz_decimate_32(&s60);
        assert!(sum_sq(&stop[stop.len() / 4..]) / ((stop.len() * 3 / 4) as f64) < 1.0e-3);

        let n = 192_000_usize;
        let dry = synthesize_sustained_4band_lfo_probe_48k(&[0x12; 256], n);
        let mut z = 0.0_f64;
        let wet_sq: Vec<f64> = dry
            .iter()
            .map(|&x| {
                z += 0.25 * (f64::from(x) - z);
                let y = (2.5 * z).tanh();
                y * y
            })
            .collect();
        let dec = butterworth4_25hz_decimate_32_sync(&wet_sq, Some(LFO_PROBE_PERIOD_SAMPLES));
        let end_m = dec.len() - DECIM_TRIM_END;
        let slice = &dec[DECIM_TRIM_START_PERIODIC..end_m];
        let mean = slice.iter().sum::<f64>() / (slice.len() as f64);
        let std =
            (slice.iter().map(|&v| (v - mean).powi(2)).sum::<f64>() / (slice.len() as f64)).sqrt();
        let rel_db = 20.0 * (std / mean.max(1.0e-18)).log10();
        assert!(
            rel_db <= -120.0,
            "expected <= -120 dB nulling, got {rel_db} dB"
        );
    }

    #[test]
    fn test_incoherent_o2_eliminates_periodic_chorus_cross_terms() {
        let n = 192_000_usize;
        let dry = synthesize_sustained_4band_lfo_probe_48k(&[0x99; 256], n);
        let mut ring = vec![0.0_f64; 256];
        let mut wi = 0_usize;
        let (mut wl, mut wr) = (vec![0.0_f32; n], vec![0.0_f32; n]);
        for (i, &x) in dry.iter().enumerate() {
            let xd = f64::from(x);
            let t = (i as f64) / SR_48K;
            ring[wi] = xd;
            let rd = |d: f64| {
                let i0 = d.floor() as usize;
                let fr = d - d.floor();
                (1.0 - fr) * ring[(wi + 256 - i0) % 256] + fr * ring[(wi + 255 - i0) % 256]
            };
            let dl = 24.0 + 6.0 * (TAU * 9.6 * t).sin();
            let dr = 24.0 + 6.0 * (TAU * 9.6 * t + core::f64::consts::FRAC_PI_2).sin();
            wl[i] = rd(dl) as f32;
            wr[i] = rd(dr) as f32;
            wi = (wi + 1) % 256;
        }
        let bundle =
            build_observables_from_segment(Some(&dry), &wl, Some(&wr), Some(0), true).unwrap();
        let o2_avg_stds: Vec<f64> = bundle
            .streams
            .iter()
            .filter(|s| matches!(s.kind, StreamKind::O1LogAm | StreamKind::O2ContrastAvg))
            .map(|s| s.std_dev)
            .collect();
        assert!(
            o2_avg_stds.iter().all(|&sd| sd < 0.01),
            "incoh_O2 cross-terms leaked: {o2_avg_stds:?}"
        );
        let o4_lo = bundle
            .streams
            .iter()
            .find(|s| s.kind == StreamKind::O4ItdLowBand)
            .unwrap();
        assert!(o4_lo.std_dev > 0.05, "expected strong O4_lo ITD");

        // Short buffer guard + mono dry=None branch + explicit Haas lag hint path
        assert!(
            build_observables_from_segment(Some(&dry[..4_000]), &wl[..4_000], None, None, false)
                .is_none()
        );
        let mono_nodry =
            build_observables_from_segment(None, &wl[..24_000], None, None, false).unwrap();
        assert!(mono_nodry.dry_band_logs.is_none());
        assert_eq!(mono_nodry.streams.len(), 3);
        let hinted = build_observables_from_segment(
            Some(&dry[..24_000]),
            &wl[..24_000],
            Some(&wr[..24_000]),
            Some(24),
            false,
        )
        .unwrap();
        assert!(hinted.streams.iter().any(|s| matches!(
            s.kind,
            StreamKind::O4ItdLowBand | StreamKind::O4ItdBroadband
        )));
        let hp_wl: Vec<f32> = (0..24_000)
            .map(|i| 0.2 * (TAU * 3_200.0 * (i as f64) / SR_48K).sin() as f32)
            .collect();
        let hp_wr: Vec<f32> = (0..24_000)
            .map(|i| 0.2 * (TAU * 3_200.0 * ((i + 1) as f64) / SR_48K).sin() as f32)
            .collect();
        let bb =
            build_observables_from_segment(None, &hp_wl, Some(&hp_wr), Some(0), false).unwrap();
        assert!(
            bb.streams
                .iter()
                .any(|s| s.kind == StreamKind::O4ItdBroadband)
        );
    }
}
