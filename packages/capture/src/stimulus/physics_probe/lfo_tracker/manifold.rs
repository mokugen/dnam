#![forbid(unsafe_code)]
//! Cross-stream peak clustering (`<= 0.14 Hz`), Harmonic-Manifold pruning (`M1` probe-carrier
//! folding, `M2` phase-locked `2f..9f` harmonics preserving independent `1f+2f`, `M3` intermod),
//! and `ADR-0028` 4-lane fundamental selection (`lfo_tracker::manifold`).

use core::f64::consts::TAU;

use super::super::super::fft::Complex64;
use super::glrt_ols::{GLRT_SNR_CRIT, StreamPeak, project_out_tones, solve_ols};
use super::observables::{SR_DECIM_HZ, StreamKind};

const MAX_LFO_LANES: usize = 4;
const CLUSTER_MERGE_HZ: f64 = 0.22;
const PROBE_CARRIER_F0_HZ: f64 = 48_000.0 / 1_024.0;
const MANIFOLD_COHERENCE_MIN: f64 = 0.90;
const HIGH_ORDER_MAX_SNR_RATIO: f64 = 0.25;
const STREAM_SUPPORT_MIN_SNR_RATIO: f64 = 0.30;
const QUADRATURE_SWAP_MIN_PARENT_RATIO: f64 = 0.0005;

const _: () = assert!(
    MAX_LFO_LANES == 4
        && CLUSTER_MERGE_HZ > 0.05
        && (PROBE_CARRIER_F0_HZ - 46.875).abs() < 1.0e-12
        && MANIFOLD_COHERENCE_MIN >= 0.85
        && HIGH_ORDER_MAX_SNR_RATIO <= 0.30
        && STREAM_SUPPORT_MIN_SNR_RATIO == 0.30
        && QUADRATURE_SWAP_MIN_PARENT_RATIO > 1.0e-4
        && QUADRATURE_SWAP_MIN_PARENT_RATIO < 0.01
);

#[derive(Clone, Debug)]
pub(super) struct FundamentalCandidate {
    pub freq_hz: f64,
    pub snr: f64,
    pub owner_stream_idx: usize,
    pub owner_kind: StreamKind,
    pub support_streams: Vec<(usize, StreamKind, f64, f64)>,
}

#[inline]
fn cmul(a: Complex64, b: Complex64) -> Complex64 {
    Complex64::new(a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re)
}

fn eval_hann_phasor(vals: &[f64], f_hz: f64) -> Complex64 {
    let n = vals.len();
    if n < 16 {
        return Complex64::default();
    }
    let nf = (n - 1).max(1) as f64;
    let step = TAU * f_hz / SR_DECIM_HZ;
    let (mut re, mut im) = (0.0_f64, 0.0_f64);
    for (i, &x) in vals.iter().enumerate() {
        let w = 0.5 * (1.0 - (TAU * (i as f64) / nf).cos());
        let (s, c) = (step * (i as f64)).sin_cos();
        re += x * w * c;
        im -= x * w * s;
    }
    Complex64::new(re, im)
}

fn unit_phasor(vals: &[f64], f_hz: f64) -> Option<Complex64> {
    let z = eval_hann_phasor(vals, f_hz);
    let n = z.norm_sqr().sqrt();
    (n > 1.0e-12).then(|| Complex64::new(z.re / n, z.im / n))
}

#[derive(Clone, Copy)]
struct ToneRef<'a> {
    vals: &'a [f64],
    freq_hz: f64,
    mult: usize,
    conj: bool,
}

fn phase_lock_coherent_with_min(
    a: ToneRef<'_>,
    b_opt: Option<ToneRef<'_>>,
    c_vals: &[f64],
    c_hz: f64,
    peel_ctx: &[f64],
    min_coh: f64,
) -> bool {
    let peel = |v: &[f64], ex1: f64, ex2: Option<f64>| -> Vec<f64> {
        let lines: Vec<f64> = peel_ctx
            .iter()
            .copied()
            .filter(|&f| (f - ex1).abs() > 0.12 && ex2.is_none_or(|e| (f - e).abs() > 0.12))
            .collect();
        if lines.is_empty() {
            v.to_vec()
        } else {
            project_out_tones(v, &lines)
        }
    };
    let av = peel(a.vals, a.freq_hz, None);
    let cv = peel(c_vals, c_hz, None);
    let bv = b_opt.map(|b| (peel(b.vals, b.freq_hz, None), b.freq_hz, b.mult, b.conj));
    let n = av
        .len()
        .min(bv.as_ref().map_or(usize::MAX, |x| x.0.len()))
        .min(cv.len());
    let w = n / 2;
    if w < 48 {
        return false;
    }
    let seg_p = |off: usize| -> Option<Complex64> {
        let u1 = unit_phasor(&av[off..off + w], a.freq_hz)?;
        let uc = unit_phasor(&cv[off..off + w], c_hz)?;
        let mut prod = (0..a.mult).fold(Complex64::new(1.0, 0.0), |z, _| cmul(z, u1));
        if let Some((ref bvec, bf, kb, conj)) = bv {
            let u2 = unit_phasor(&bvec[off..off + w], bf)?;
            let u2s = Complex64::new(u2.re, if conj { -u2.im } else { u2.im });
            for _ in 0..kb {
                prod = cmul(prod, u2s);
            }
        }
        Some(cmul(prod, Complex64::new(uc.re, -uc.im)))
    };
    let (Some(z0), Some(z1)) = (seg_p(0), seg_p(n - w)) else {
        return false;
    };
    let num = (z0.re + z1.re).hypot(z0.im + z1.im);
    let den = (z0.re.hypot(z0.im) + z1.re.hypot(z1.im)).max(1.0e-12);
    (num / den) >= min_coh
}

fn phase_lock_coherent(
    a_vals: &[f64],
    a_hz: f64,
    a_mult: usize,
    c_vals: &[f64],
    c_hz: f64,
    peel_ctx: &[f64],
) -> bool {
    phase_lock_coherent_with_min(
        ToneRef {
            vals: a_vals,
            freq_hz: a_hz,
            mult: a_mult,
            conj: false,
        },
        None,
        c_vals,
        c_hz,
        peel_ctx,
        MANIFOLD_COHERENCE_MIN,
    )
}

fn is_m1_probe_fold(
    cand: &FundamentalCandidate,
    accepted: &[FundamentalCandidate],
    is_periodic_1024: bool,
) -> bool {
    if !is_periodic_1024 {
        return false;
    }
    accepted.iter().any(|p| {
        let is_delay_parent = matches!(
            p.owner_kind,
            StreamKind::O4ItdBroadband
                | StreamKind::O4ItdLowBand
                | StreamKind::O2ContrastAvg
                | StreamKind::O2ContrastMonoCh
        );
        let max_dm = if cand.snr <= 0.02 * p.snr && p.snr >= 2_000.0 {
            24_usize
        } else if is_delay_parent && cand.snr <= 0.10 * p.snr && p.snr >= 500.0 {
            8_usize
        } else {
            return false;
        };
        (1_usize..=2).any(|dk| {
            (2_usize..=max_dm).any(|dm| {
                let fold = ((dk as f64) * PROBE_CARRIER_F0_HZ - (dm as f64) * p.freq_hz).abs();
                fold >= 0.15 && (cand.freq_hz - fold).abs() <= (0.015 * cand.freq_hz).max(0.06)
            })
        })
    })
}

fn is_m2_harmonic(
    cand: &FundamentalCandidate,
    accepted: &[FundamentalCandidate],
    stream_slices: &[&[f64]],
    peel_ctx: &[f64],
) -> bool {
    let c_vals = stream_slices[cand.owner_stream_idx];
    for p in accepted {
        let p_vals = stream_slices[p.owner_stream_idx];
        for h in 2..=9_usize {
            for &(si, _, csnr, _) in &cand.support_streams {
                let Some(&(_, _, psnr, pf)) =
                    p.support_streams.iter().find(|&&(pi, _, _, _)| pi == si)
                else {
                    continue;
                };
                let same_o2_comb_wrap = h == 2
                    && cand.snr <= 0.03 * p.snr
                    && matches!(
                        cand.owner_kind,
                        StreamKind::O2ContrastMonoCh | StreamKind::O2ContrastAvg
                    );
                let hf_s = (h as f64) * pf;
                let tiny_same_stream = (3..=4).contains(&h) && csnr <= 0.002 * psnr;
                let tol_s = if h == 2 {
                    ((if same_o2_comb_wrap { 0.032 } else { 0.025 }) * hf_s).max(0.06)
                } else if tiny_same_stream {
                    (0.035 * hf_s).max(0.085)
                } else if (3..=4).contains(&h) {
                    (0.015 * hf_s).max(0.065)
                } else {
                    (0.008 * hf_s).max(0.055)
                };
                if (cand.freq_hz - hf_s).abs() > tol_s {
                    continue;
                }
                if same_o2_comb_wrap {
                    return true;
                }
                if !(h >= 5 && csnr > HIGH_ORDER_MAX_SNR_RATIO * psnr) && csnr < 0.98 * psnr {
                    let mut ext_peel_s = peel_ctx.to_vec();
                    for m in 2..h {
                        ext_peel_s.push((m as f64) * pf);
                    }
                    let sv = stream_slices[si];
                    let min_coh = if tiny_same_stream {
                        0.50
                    } else {
                        MANIFOLD_COHERENCE_MIN
                    };
                    if phase_lock_coherent_with_min(
                        ToneRef {
                            vals: sv,
                            freq_hz: pf,
                            mult: h,
                            conj: false,
                        },
                        None,
                        sv,
                        cand.freq_hz,
                        &ext_peel_s,
                        min_coh,
                    ) {
                        return true;
                    }
                }
            }
            let hf = (h as f64) * p.freq_hz;
            let tol = if h == 2 {
                (0.025 * hf).max(0.06)
            } else {
                (0.008 * hf).max(0.055)
            };
            if (cand.freq_hz - hf).abs() > tol {
                continue;
            }
            if h >= 5 && cand.snr > HIGH_ORDER_MAX_SNR_RATIO * p.snr {
                continue;
            }
            let mut ext_peel = peel_ctx.to_vec();
            for m in 2..h {
                ext_peel.push((m as f64) * p.freq_hz);
            }
            let is_antisym_to_sym_even = h.is_multiple_of(2)
                && matches!(
                    p.owner_kind,
                    StreamKind::O3Ild | StreamKind::O4ItdBroadband | StreamKind::O4ItdLowBand
                )
                && matches!(
                    cand.owner_kind,
                    StreamKind::O1LogAm | StreamKind::O2ContrastAvg | StreamKind::O2ContrastMonoCh
                )
                && cand.snr < 0.85 * p.snr;
            if is_antisym_to_sym_even
                && phase_lock_coherent(p_vals, p.freq_hz, h, c_vals, cand.freq_hz, &ext_peel)
            {
                return true;
            }
            if cand.snr <= 0.15 * p.snr
                && phase_lock_coherent(p_vals, p.freq_hz, h, c_vals, cand.freq_hz, &ext_peel)
            {
                return true;
            }
        }
    }
    false
}

fn is_m3_intermod(
    cand: &FundamentalCandidate,
    accepted: &[FundamentalCandidate],
    stream_slices: &[&[f64]],
    peel_ctx: &[f64],
) -> bool {
    let c_vals = stream_slices[cand.owner_stream_idx];
    for (i, a) in accepted.iter().enumerate() {
        for b in &accepted[i + 1..] {
            let (ha, la) = if a.freq_hz >= b.freq_hz {
                (a, b)
            } else {
                (b, a)
            };
            let hv = stream_slices[ha.owner_stream_idx];
            let lv = stream_slices[la.owner_stream_idx];
            for &(kh, kl, sgn) in &[
                (1_usize, 1_usize, 1_i8),
                (1, 1, -1),
                (2, 1, 1),
                (2, 1, -1),
                (1, 2, 1),
                (1, 2, -1),
                (2, 2, 1),
                (2, 2, -1),
                (3, 1, 1),
                (3, 1, -1),
                (1, 3, 1),
                (1, 3, -1),
            ] {
                let raw = (kh as f64) * ha.freq_hz + f64::from(sgn) * (kl as f64) * la.freq_hz;
                let fc = raw.abs();
                if fc < 0.15 {
                    continue;
                }
                let tol = if kh + kl == 2 {
                    (0.02 * cand.freq_hz).max(0.06)
                } else {
                    (0.008 * cand.freq_hz).max(0.04)
                };
                if (cand.freq_hz - fc).abs() > tol {
                    continue;
                }
                let min_parent_snr = ha.snr.min(la.snr);
                if cand.snr >= 0.90 * min_parent_snr {
                    continue;
                }
                let shared_all = cand.support_streams.iter().any(|&(si, _, _, _)| {
                    ha.support_streams.iter().any(|&(hi, _, _, _)| hi == si)
                        && la.support_streams.iter().any(|&(li, _, _, _)| li == si)
                });
                let sym_cross = kh == 1
                    && kl == 1
                    && matches!(
                        cand.owner_kind,
                        StreamKind::O1LogAm
                            | StreamKind::O2ContrastAvg
                            | StreamKind::O2ContrastMonoCh
                    );
                if !(shared_all
                    || sym_cross
                    || cand.snr <= 0.25 * min_parent_snr
                    || (kh + kl >= 3 && cand.snr <= 0.15 * ha.snr.max(la.snr)))
                {
                    continue;
                }
                let min_coh = if kh + kl >= 3 && cand.snr <= 0.002 * min_parent_snr {
                    0.50
                } else {
                    MANIFOLD_COHERENCE_MIN
                };
                let coherent = if raw < 0.0 {
                    phase_lock_coherent_with_min(
                        ToneRef {
                            vals: lv,
                            freq_hz: la.freq_hz,
                            mult: kl,
                            conj: false,
                        },
                        Some(ToneRef {
                            vals: hv,
                            freq_hz: ha.freq_hz,
                            mult: kh,
                            conj: true,
                        }),
                        c_vals,
                        cand.freq_hz,
                        peel_ctx,
                        min_coh,
                    )
                } else {
                    phase_lock_coherent_with_min(
                        ToneRef {
                            vals: hv,
                            freq_hz: ha.freq_hz,
                            mult: kh,
                            conj: false,
                        },
                        Some(ToneRef {
                            vals: lv,
                            freq_hz: la.freq_hz,
                            mult: kl,
                            conj: sgn < 0,
                        }),
                        c_vals,
                        cand.freq_hz,
                        peel_ctx,
                        min_coh,
                    )
                };
                if coherent {
                    return true;
                }
            }
        }
    }
    false
}

/// Clusters cross-stream GLRT peaks (`<= 0.14 Hz`), applies Harmonic-Manifold `M1..M3` pruning,
/// and returns up to `4` independent fundamentals.
#[must_use]
pub(super) fn select_fundamentals(
    mut raw_peaks: Vec<StreamPeak>,
    stream_slices: &[&[f64]],
    is_periodic_1024: bool,
) -> Vec<FundamentalCandidate> {
    raw_peaks.sort_by(|a, b| b.snr.total_cmp(&a.snr));
    let mut clusters: Vec<FundamentalCandidate> = Vec::new();
    for pk in raw_peaks {
        if let Some(c) = clusters
            .iter_mut()
            .find(|c| (c.freq_hz - pk.freq_hz).abs() <= CLUSTER_MERGE_HZ)
        {
            c.support_streams
                .push((pk.stream_idx, pk.stream_kind, pk.snr, pk.freq_hz));
        } else {
            clusters.push(FundamentalCandidate {
                freq_hz: pk.freq_hz,
                snr: pk.snr,
                owner_stream_idx: pk.stream_idx,
                owner_kind: pk.stream_kind,
                support_streams: vec![(pk.stream_idx, pk.stream_kind, pk.snr, pk.freq_hz)],
            });
        }
    }

    let mut accepted: Vec<FundamentalCandidate> = Vec::with_capacity(MAX_LFO_LANES);
    for cand in clusters {
        if accepted.len() >= MAX_LFO_LANES {
            break;
        }
        let peel_ctx: Vec<f64> = accepted.iter().map(|a| a.freq_hz).collect();
        if cand.freq_hz <= 0.16 {
            let sv = stream_slices[cand.owner_stream_idx];
            let mut f_dc = Vec::with_capacity(peel_ctx.len() + 1);
            f_dc.extend_from_slice(&peel_ctx);
            f_dc.push(0.10);
            let mut f_c = Vec::with_capacity(peel_ctx.len() + 1);
            f_c.extend_from_slice(&peel_ctx);
            f_c.push(cand.freq_hz);
            if let (Some(s_dc), Some(s_c)) = (solve_ols(sv, &f_dc), solve_ols(sv, &f_c))
                && s_dc.rss < s_c.rss
            {
                continue;
            }
        }
        if is_m1_probe_fold(&cand, &accepted, is_periodic_1024)
            || is_m2_harmonic(&cand, &accepted, stream_slices, &peel_ctx)
            || is_m3_intermod(&cand, &accepted, stream_slices, &peel_ctx)
        {
            continue;
        }
        // Frequency-doubled allpass phasers or quadrature extrema can emit 2f above 1f;
        // replace any phase-locked 2*cand harmonic when 1f passes ratio or GLRT_SNR_CRIT
        // support on that same physical stream, inheriting parent SNR for M1 fold pruning.
        if let Some(pos) = accepted.iter().position(|p| {
            (p.freq_hz - 2.0 * cand.freq_hz).abs() <= (0.025 * p.freq_hz).max(0.06)
                && p.support_streams.iter().any(|&(pi, _, psnr, _)| {
                    if psnr < STREAM_SUPPORT_MIN_SNR_RATIO * p.snr {
                        return false;
                    }
                    let cand_on_pi = cand.support_streams.iter().any(|&(ci, _, csnr, _)| {
                        ci == pi
                            && (csnr >= STREAM_SUPPORT_MIN_SNR_RATIO * cand.snr
                                || (!matches!(cand.owner_kind, StreamKind::O1LogAm)
                                    && csnr >= QUADRATURE_SWAP_MIN_PARENT_RATIO * psnr
                                    && csnr >= GLRT_SNR_CRIT))
                    });
                    cand_on_pi && {
                        let sv = stream_slices[pi];
                        phase_lock_coherent(sv, cand.freq_hz, 2, sv, p.freq_hz, &peel_ctx)
                    }
                })
        }) {
            let mut merged = cand;
            merged.snr = merged.snr.max(accepted[pos].snr);
            accepted[pos] = merged;
        } else {
            accepted.push(cand);
        }
    }
    accepted
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stimulus::physics_probe::lfo_tracker::glrt_ols::extract_stream_peaks_glrt;

    #[test]
    fn test_manifold_prunes_leslie_intermod_and_preserves_independent_1f2f() {
        let n = 5_684_usize;
        let mut s_o1 = vec![0.0_f64; n];
        let mut s_o2l = vec![0.0_f64; n];
        let mut s_o4 = vec![0.0_f64; n];
        for i in 0..n {
            let t = (i as f64) / SR_DECIM_HZ;
            // Independent 1.7 Hz (O1) + 3.4 Hz (O2_L) must both survive
            s_o1[i] = 0.30 * (TAU * 1.70 * t + 0.2).sin();
            s_o2l[i] = 0.28 * (TAU * 3.40 * t + 0.9).sin();
            // Leslie 0.8 + 6.7 Hz with phase-locked sum/diff intermod (5.9, 7.5 Hz)
            s_o4[i] = 0.35 * (TAU * 0.80 * t).sin()
                + 0.45 * (TAU * 6.70 * t + 0.4).sin()
                + 0.10 * (TAU * 5.90 * t - 0.4).cos()
                + 0.10 * (TAU * 7.50 * t + 0.4).cos();
        }
        let p1 = extract_stream_peaks_glrt(&s_o1, 0.004, 0, StreamKind::O1LogAm, None, false);
        let p2 =
            extract_stream_peaks_glrt(&s_o2l, 0.004, 1, StreamKind::O2ContrastMonoCh, None, false);
        let mut combined = p1;
        combined.extend(p2);
        let indep = select_fundamentals(combined, &[&s_o1, &s_o2l], true);
        assert_eq!(indep.len(), 2);

        let p4 = extract_stream_peaks_glrt(&s_o4, 0.010, 0, StreamKind::O4ItdLowBand, None, false);
        let leslie = select_fundamentals(p4, &[&s_o4], true);
        assert_eq!(leslie.len(), 2);
        assert!(
            [0.80, 6.70]
                .iter()
                .all(|&w| leslie.iter().any(|c| (c.freq_hz - w).abs() < 0.05))
        );

        // M1 probe-carrier fold (46.875 - 4*9.60 = 8.475 Hz) in O4 must be pruned
        let s_m1: Vec<f64> = (0..n)
            .map(|i| {
                let t = (i as f64) / SR_DECIM_HZ;
                0.45 * (TAU * 9.60 * t + 0.2).sin() + 0.02 * (TAU * 8.475 * t).sin()
            })
            .collect();
        let pm1 =
            extract_stream_peaks_glrt(&s_m1, 0.004, 0, StreamKind::O4ItdBroadband, None, false);
        let m1_sel = select_fundamentals(pm1, &[&s_m1], true);
        assert_eq!(m1_sel.len(), 1);
        assert!((m1_sel[0].freq_hz - 9.60).abs() < 0.05);

        // Sub-0.15 Hz transient drift boundary check orthogonal to active strong fundamentals
        let s_drift: Vec<f64> = (0..n)
            .map(|i| {
                let t = (i as f64) / SR_DECIM_HZ;
                0.04 * (TAU * 6.30 * t).sin()
                    + 0.025 * (TAU * 3.00 * t).sin()
                    + 0.015 * (-t / 0.8).exp()
            })
            .collect();
        let drift_peaks = vec![
            StreamPeak {
                freq_hz: 6.30,
                snr: 5_000.0,
                stream_idx: 0,
                stream_kind: StreamKind::O2ContrastMonoCh,
            },
            StreamPeak {
                freq_hz: 3.00,
                snr: 2_300.0,
                stream_idx: 0,
                stream_kind: StreamKind::O2ContrastMonoCh,
            },
            StreamPeak {
                freq_hz: 0.1501,
                snr: 62.0,
                stream_idx: 0,
                stream_kind: StreamKind::O2ContrastMonoCh,
            },
        ];
        let drift_sel = select_fundamentals(drift_peaks, &[&s_drift], true);
        assert_eq!(drift_sel.len(), 2);

        // Same-stream 7f harmonic pruned via member stream frequency even when cluster center shifted
        let s_7f: Vec<f64> = (0..n)
            .map(|i| {
                let t = (i as f64) / SR_DECIM_HZ;
                0.40 * (TAU * 0.7976 * t).sin() + 0.012 * (TAU * 5.5832 * t).sin()
            })
            .collect();
        let p_7f = vec![
            StreamPeak {
                freq_hz: 0.810,
                snr: 144_000.0,
                stream_idx: 1,
                stream_kind: StreamKind::O2ContrastMonoCh,
            },
            StreamPeak {
                freq_hz: 0.7976,
                snr: 93_000.0,
                stream_idx: 0,
                stream_kind: StreamKind::O2ContrastMonoCh,
            },
            StreamPeak {
                freq_hz: 5.5963,
                snr: 68.0,
                stream_idx: 0,
                stream_kind: StreamKind::O2ContrastMonoCh,
            },
        ];
        let sel_7f = select_fundamentals(p_7f, &[&s_7f, &s_7f], true);
        assert_eq!(sel_7f.len(), 1);

        // Multi-stream candidate where 2f > 1f on O2 (stream 1) but 1f > 2f on O1 (stream 0)
        let s_skew_o1: Vec<f64> = (0..n)
            .map(|i| {
                let t = (i as f64) / SR_DECIM_HZ;
                0.30 * (TAU * 1.29 * t).cos() + 0.21 * (TAU * 2.58 * t).cos()
            })
            .collect();
        let s_skew_o2: Vec<f64> = (0..n)
            .map(|i| {
                let t = (i as f64) / SR_DECIM_HZ;
                0.20 * (TAU * 1.30 * t).cos() + 0.26 * (TAU * 2.60 * t).cos()
            })
            .collect();
        let p_skew = vec![
            StreamPeak {
                freq_hz: 1.29,
                snr: 95_000.0,
                stream_idx: 0,
                stream_kind: StreamKind::O1LogAm,
            },
            StreamPeak {
                freq_hz: 2.59,
                snr: 75_000.0,
                stream_idx: 0,
                stream_kind: StreamKind::O1LogAm,
            },
            StreamPeak {
                freq_hz: 2.605,
                snr: 88_000.0,
                stream_idx: 1,
                stream_kind: StreamKind::O2ContrastAvg,
            },
            StreamPeak {
                freq_hz: 1.298,
                snr: 56_000.0,
                stream_idx: 1,
                stream_kind: StreamKind::O2ContrastAvg,
            },
        ];
        let sel_skew = select_fundamentals(p_skew, &[&s_skew_o1, &s_skew_o2], true);
        assert_eq!(sel_skew.len(), 1);
        assert!(select_fundamentals(Vec::new(), &[], false).is_empty());

        // Quadrature 2f->1f swap when 1f passes GLRT_SNR_CRIT on O4_Lo (>= 3% of cand.snr) + M1 fold pruning
        let s_quad_o4: Vec<f64> = (0..n)
            .map(|i| {
                let t = (i as f64) / SR_DECIM_HZ;
                0.35 * (TAU * 12.80 * t).cos() + 0.04 * (TAU * 6.40 * t).cos()
            })
            .collect();
        let s_quad_o2: Vec<f64> = (0..n)
            .map(|i| 0.12 * (TAU * 6.40 * (i as f64) / SR_DECIM_HZ).cos())
            .collect();
        let p_quad = vec![
            StreamPeak {
                freq_hz: 12.80,
                snr: 19_510.0,
                stream_idx: 0,
                stream_kind: StreamKind::O4ItdLowBand,
            },
            StreamPeak {
                freq_hz: 6.40,
                snr: 596.0,
                stream_idx: 1,
                stream_kind: StreamKind::O2ContrastMonoCh,
            },
            StreamPeak {
                freq_hz: 6.40,
                snr: 63.0,
                stream_idx: 0,
                stream_kind: StreamKind::O4ItdLowBand,
            },
            StreamPeak {
                freq_hz: 2.075,
                snr: 130.0,
                stream_idx: 0,
                stream_kind: StreamKind::O4ItdLowBand,
            },
        ];
        let sel_quad = select_fundamentals(p_quad, &[&s_quad_o4, &s_quad_o2], true);
        assert_eq!(sel_quad.len(), 1);
        assert!((sel_quad[0].freq_hz - 6.40).abs() < 0.05);

        // O1LogAm 1f leakage (< 0.05% of O2 2f parent) must NOT overwrite independent 2f,
        // and genuine 6.394 Hz near 3.701 + 2*1.300 (93 mHz off) must survive 3rd-order M3.
        let half_n = 6_000_usize;
        let s_ind_o1: Vec<f64> = (0..half_n)
            .map(|i| {
                let t = (i as f64) / SR_DECIM_HZ;
                0.30 * (TAU * 1.10 * t + 0.1).sin()
            })
            .collect();
        let s_ind_o2: Vec<f64> = (0..half_n)
            .map(|i| {
                let t = (i as f64) / SR_DECIM_HZ;
                0.50 * (TAU * 2.20 * t + 0.2).sin() + 0.002 * (TAU * 1.10 * t + 0.1).sin()
            })
            .collect();
        let p_ind_leak = vec![
            StreamPeak {
                freq_hz: 2.20,
                snr: 1.0e9,
                stream_idx: 1,
                stream_kind: StreamKind::O2ContrastAvg,
            },
            StreamPeak {
                freq_hz: 1.10,
                snr: 500_000.0,
                stream_idx: 0,
                stream_kind: StreamKind::O1LogAm,
            },
            StreamPeak {
                freq_hz: 1.10,
                snr: 50_000.0,
                stream_idx: 1,
                stream_kind: StreamKind::O2ContrastAvg,
            },
        ];
        let sel_ind_leak = select_fundamentals(p_ind_leak, &[&s_ind_o1, &s_ind_o2], true);
        assert_eq!(sel_ind_leak.len(), 2);

        let s_q4_t: Vec<f64> = (0..half_n)
            .map(|i| {
                let t = (i as f64) / SR_DECIM_HZ;
                0.35 * (TAU * 1.30 * t).sin() + 0.25 * (TAU * 3.701 * t).sin()
            })
            .collect();
        let s_q4_ch: Vec<f64> = (0..half_n)
            .map(|i| {
                let t = (i as f64) / SR_DECIM_HZ;
                0.08 * (TAU * 6.394 * t).sin()
            })
            .collect();
        let p_q4 = vec![
            StreamPeak {
                freq_hz: 1.30,
                snr: 4.0e8,
                stream_idx: 0,
                stream_kind: StreamKind::O1LogAm,
            },
            StreamPeak {
                freq_hz: 3.701,
                snr: 213_159.0,
                stream_idx: 0,
                stream_kind: StreamKind::O2ContrastAvg,
            },
            StreamPeak {
                freq_hz: 6.394,
                snr: 376.0,
                stream_idx: 1,
                stream_kind: StreamKind::O2ContrastMonoCh,
            },
        ];
        let sel_q4 = select_fundamentals(p_q4, &[&s_q4_t, &s_q4_ch], true);
        assert_eq!(sel_q4.len(), 3);
    }
}
