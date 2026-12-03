#![forbid(unsafe_code)]
//! Non-periodic `8x`-decimated `16,384`-point FFT comb-residual verifier (`lfo_tracker::fast_fold`)
//! rejecting `> 18.5 Hz` shimmer/grain/ring-mod folding aliases and odd-half-`f0` sub-octave
//! divider locks on `P = 1_024` periodic probes while preserving genuine low-rate LFOs.

use core::f64::consts::TAU;

use super::super::super::fft::{Complex64, fft_radix2_in_place};
use super::manifold::FundamentalCandidate;

const SR_48K: f64 = 48_000.0;
const LFO_PROBE_PERIOD_SAMPLES: usize = 1_024;
const F0_COMB_HZ: f64 = SR_48K / (LFO_PROBE_PERIOD_SAMPLES as f64);
const FAST_FOLD_START_48K: usize = 48_000;
const FAST_FOLD_CYCLES: usize = 128;
const FAST_FOLD_WIN_48K: usize = FAST_FOLD_CYCLES * LFO_PROBE_PERIOD_SAMPLES;
const DECIM_8X: usize = 8;
const FFT_LEN_8X: usize = FAST_FOLD_WIN_48K / DECIM_8X;
const SR_8X_HZ: f64 = SR_48K / (DECIM_8X as f64);
const DF_8X_HZ: f64 = SR_8X_HZ / (FFT_LEN_8X as f64);
const DECIM_64X: usize = 64;
const LEN_64X: usize = FAST_FOLD_WIN_48K / DECIM_64X;
const SR_64X_HZ: f64 = SR_48K / (DECIM_64X as f64);

const MAX_SPEC_HZ: f64 = 2_000.0;
const HI_INDEP_MIN_HZ: f64 = 18.5;
const PARSEVAL_LO_BAND_HZ: f64 = 280.0;
const FINE_PROBE_OFFSET_HZ: f64 = 0.15;
const ACTIVE_CH_MIN_MEAN_SQ: f64 = 1.0e-12;
const ACTIVE_STREAM_MIN_RMS: f64 = 1.0e-9;

const LO_PEAK_MIN_AMP: f64 = 0.14;
const LO_PEAK_LOCAL_RATIO: f64 = 0.90;
const LO_VS_HI_MIN_RATIO: f64 = 0.70;
const HI_INDEP_SMALL_FLOOR: f64 = 0.25;

const SYM_MAX_HARMONICS: usize = 10;
const SYM_HALF_WIDTH_FRAC: f64 = 0.40;
const SYM_HALF_WIDTH_MAX_HZ: f64 = 0.25;
const SYM_MIN_AMP: f64 = 0.025;
const SYM_S_MAX_HI_INDEP: f64 = 0.22;
const SYM_E_MAX_HI_INDEP: f64 = 0.35;
const SYM_E_CLEAN_MIN_COUNT: usize = 4;
const SYM_CLEAN_MAX_HI_INDEP: f64 = 0.12;

const SUB_HALF_MAX_ODD_MULT: usize = 16;
const SUB_HALF_SEARCH_TOL_HZ: f64 = 0.80;
const SUB_HALF_MIN_AMP: f64 = 0.12;
const SUB_HALF_E_LO_RATIO: f64 = 0.50;
const SUB_HALF_S_LO_RATIO: f64 = 0.35;
const SUB_HALF_OVERRIDE_LO_HI280_RATIO: f64 = 0.60;
const SUB4_FREQ_HZ: f64 = F0_COMB_HZ / 4.0;
const SUB4_EXCLUSION_HZ: f64 = 0.65;

const EXCLUDE_CARRIER_HZ: f64 = 0.50;
const EXCLUDE_SIDEBAND_HZ: f64 = 0.50;
const HI_FOLD_PEAK_MIN_AMP: f64 = 0.20;
const HI_FOLD_MATCH_TOL_HZ: f64 = 0.30;

const _: () = assert!(
    LFO_PROBE_PERIOD_SAMPLES == 1_024
        && (F0_COMB_HZ - 46.875).abs() < 1.0e-12
        && FAST_FOLD_WIN_48K == 131_072
        && FFT_LEN_8X == 16_384
        && FFT_LEN_8X.is_power_of_two()
        && LEN_64X == 2_048
        && HI_INDEP_MIN_HZ > 16.5
        && PARSEVAL_LO_BAND_HZ > HI_INDEP_MIN_HZ
        && MAX_SPEC_HZ <= 0.5 * SR_8X_HZ
        && (SUB4_FREQ_HZ - 11.718_75).abs() < 1.0e-12
);

struct ChannelFoldSpec {
    s_amp_8x: Vec<f64>,
    e_amp_8x: Vec<f64>,
    e_64x: Vec<f64>,
    e_rms_280_scale: f64,
    e_has_energy: bool,
    s_has_energy: bool,
}

#[inline]
fn linear_detrend_and_rms(buf: &mut [f64]) -> f64 {
    let n = buf.len();
    if n < 8 {
        return 0.0;
    }
    let nf = n as f64;
    let mx = 0.5 * ((n - 1) as f64);
    let my = buf.iter().sum::<f64>() / nf;
    let (mut num, mut den) = (0.0_f64, 0.0_f64);
    for (i, &y) in buf.iter().enumerate() {
        let dx = (i as f64) - mx;
        num += dx * (y - my);
        den += dx * dx;
    }
    let slope = if den > 1.0e-12 { num / den } else { 0.0 };
    let mut sum_sq = 0.0_f64;
    for (i, slot) in buf.iter_mut().enumerate() {
        let v = (*slot - my) - slope * ((i as f64) - mx);
        *slot = v;
        sum_sq += v * v;
    }
    (sum_sq / nf).sqrt()
}

fn normalized_hann_fft_8x(detrended: &[f64], rms: f64) -> (Vec<f64>, f64) {
    let n = detrended.len();
    let max_bin = ((MAX_SPEC_HZ / DF_8X_HZ).ceil() as usize).min(n / 2 - 1);
    if rms <= ACTIVE_STREAM_MIN_RMS || n != FFT_LEN_8X {
        return (vec![0.0; max_bin + 1], 1.0);
    }
    let nf = (n - 1).max(1) as f64;
    let mut buf = Vec::with_capacity(n);
    for (i, &v) in detrended.iter().enumerate() {
        let w = 0.5 * (1.0 - (TAU * (i as f64) / nf).cos());
        buf.push(Complex64::new(w * v, 0.0));
    }
    fft_radix2_in_place(&mut buf, false);
    let mut e_full = 0.0_f64;
    let mut e_280 = 0.0_f64;
    let lo_max_bin = ((PARSEVAL_LO_BAND_HZ / DF_8X_HZ).floor() as usize).min(max_bin);
    for (k, c) in buf.iter().enumerate().take(n / 2).skip(1) {
        let p = c.norm_sqr();
        e_full += p;
        if k <= lo_max_bin {
            e_280 += p;
        }
    }
    if e_full <= 1.0e-24 {
        return (vec![0.0; max_bin + 1], 1.0);
    }
    let inv_norm = 1.0 / e_full.sqrt();
    let mut amp = vec![0.0_f64; max_bin + 1];
    for (k, slot) in amp.iter_mut().enumerate().take(max_bin + 1).skip(1) {
        *slot = buf[k].abs() * inv_norm;
    }
    let parseval_scale = if e_280 > 1.0e-24 && e_full > e_280 {
        (e_full / e_280).sqrt()
    } else {
        1.0
    };
    (amp, parseval_scale)
}

fn exact_hann_amp_64x(e_64x: &[f64], f_hz: f64, scale_280: f64) -> f64 {
    let n = e_64x.len();
    if n < 32 || f_hz < 0.0 || f_hz >= 0.48 * SR_64X_HZ {
        return 0.0;
    }
    let nf = (n - 1) as f64;
    let step = TAU * f_hz / SR_64X_HZ;
    let (mut re, mut im, mut sum_w, mut sum_sq) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    for (i, &v) in e_64x.iter().enumerate() {
        let w = 0.5 * (1.0 - (TAU * (i as f64) / nf).cos());
        let (sn, cs) = (step * (i as f64)).sin_cos();
        re += w * v * cs;
        im -= w * v * sn;
        sum_w += w;
        sum_sq += v * v;
    }
    let rms_64x = (sum_sq / (n as f64)).sqrt();
    if rms_64x <= ACTIVE_STREAM_MIN_RMS {
        return 0.0;
    }
    2.0 * re.hypot(im) / (sum_w * rms_64x * scale_280).max(1.0e-18)
}

fn build_channel_fold_spec(chan: &[f32]) -> Option<ChannelFoldSpec> {
    if chan.len() < FAST_FOLD_WIN_48K {
        return None;
    }
    let start = if chan.len() >= FAST_FOLD_START_48K + FAST_FOLD_WIN_48K {
        FAST_FOLD_START_48K
    } else {
        chan.len() - FAST_FOLD_WIN_48K
    };
    let seg = &chan[start..start + FAST_FOLD_WIN_48K];
    let mean_sq = seg
        .iter()
        .map(|&v| {
            let d = f64::from(v);
            d * d
        })
        .sum::<f64>()
        / (FAST_FOLD_WIN_48K as f64);
    if mean_sq <= ACTIVE_CH_MIN_MEAN_SQ {
        return None;
    }

    let mut cyc_s = [0.0_f64; LFO_PROBE_PERIOD_SAMPLES];
    let mut cyc_e = [0.0_f64; LFO_PROBE_PERIOD_SAMPLES];
    for c in 0..FAST_FOLD_CYCLES {
        let base = c * LFO_PROBE_PERIOD_SAMPLES;
        for p in 0..LFO_PROBE_PERIOD_SAMPLES {
            let y = f64::from(seg[base + p]);
            cyc_s[p] += y;
            cyc_e[p] += y * y;
        }
    }
    let inv_cyc = 1.0 / (FAST_FOLD_CYCLES as f64);
    for p in 0..LFO_PROBE_PERIOD_SAMPLES {
        cyc_s[p] *= inv_cyc;
        cyc_e[p] *= inv_cyc;
    }

    let mut s_8x = vec![0.0_f64; FFT_LEN_8X];
    let mut e_8x = vec![0.0_f64; FFT_LEN_8X];
    let inv_8 = 1.0 / (DECIM_8X as f64);
    for j in 0..FFT_LEN_8X {
        let off = j * DECIM_8X;
        let (mut acc_s, mut acc_e) = (0.0_f64, 0.0_f64);
        for m in 0..DECIM_8X {
            let idx = off + m;
            let y = f64::from(seg[idx]);
            let ph = idx & (LFO_PROBE_PERIOD_SAMPLES - 1);
            acc_s += y - cyc_s[ph];
            acc_e += y * y - cyc_e[ph];
        }
        s_8x[j] = acc_s * inv_8;
        e_8x[j] = acc_e * inv_8;
    }

    let mut e_64x = vec![0.0_f64; LEN_64X];
    for (j, slot) in e_64x.iter_mut().enumerate() {
        *slot = e_8x[j * 8..(j + 1) * 8].iter().sum::<f64>() * inv_8;
    }

    let s_rms = linear_detrend_and_rms(&mut s_8x);
    let e_rms = linear_detrend_and_rms(&mut e_8x);
    let e64_rms = linear_detrend_and_rms(&mut e_64x);
    let (s_amp_8x, _) = normalized_hann_fft_8x(&s_8x, s_rms);
    let (e_amp_8x, e_rms_280_scale) = normalized_hann_fft_8x(&e_8x, e_rms);

    Some(ChannelFoldSpec {
        s_amp_8x,
        e_amp_8x,
        e_64x,
        e_rms_280_scale,
        e_has_energy: e_rms > ACTIVE_STREAM_MIN_RMS && e64_rms > ACTIVE_STREAM_MIN_RMS,
        s_has_energy: s_rms > ACTIVE_STREAM_MIN_RMS,
    })
}

fn band_peak_amp(spec: &[f64], f_lo_hz: f64, f_hi_hz: f64) -> f64 {
    if spec.is_empty() {
        return 0.0;
    }
    let k0 = ((f_lo_hz / DF_8X_HZ).floor() as isize).max(1) as usize;
    let k1 = ((f_hi_hz / DF_8X_HZ).ceil() as usize).min(spec.len() - 1);
    if k0 > k1 {
        return 0.0;
    }
    spec[k0..=k1].iter().copied().fold(0.0_f64, f64::max)
}

fn is_local_sideband_peak(spec: &[f64], f_hz: f64, hw_hz: f64) -> bool {
    if spec.len() < 4 {
        return false;
    }
    let k0 = (((f_hz - hw_hz) / DF_8X_HZ).floor() as isize).max(2) as usize;
    let k1 = (((f_hz + hw_hz) / DF_8X_HZ).ceil() as usize).min(spec.len() - 3);
    if k0 > k1 {
        return false;
    }
    let (mut best_k, mut best_v) = (k0, 0.0_f64);
    for (k, &v) in spec.iter().enumerate().take(k1 + 1).skip(k0) {
        if v > best_v {
            best_v = v;
            best_k = k;
        }
    }
    best_v >= SYM_MIN_AMP && best_v >= spec[best_k - 1] && best_v >= spec[best_k + 1]
}

fn count_symmetric_sidebands(spec: &[f64], cand_hz: f64) -> usize {
    let hw = (SYM_HALF_WIDTH_FRAC * cand_hz).min(SYM_HALF_WIDTH_MAX_HZ);
    let mut count = 0_usize;
    for k in 1..=SYM_MAX_HARMONICS {
        let fk = (k as f64) * F0_COMB_HZ;
        if is_local_sideband_peak(spec, fk - cand_hz, hw)
            && is_local_sideband_peak(spec, fk + cand_hz, hw)
        {
            count += 1;
        }
    }
    count
}

fn max_hi_independent_with_sb(
    spec: &[f64],
    selected_freqs: &[f64],
    f_lo_hz: f64,
    f_hi_hz: f64,
    mask_comb_sb: bool,
) -> f64 {
    if spec.is_empty() {
        return 0.0;
    }
    let k0 = ((f_lo_hz / DF_8X_HZ).ceil() as isize).max(1) as usize;
    let k1 = ((f_hi_hz / DF_8X_HZ).floor() as usize).min(spec.len() - 1);
    let mut max_v = 0.0_f64;
    for (k, &v) in spec.iter().enumerate().take(k1 + 1).skip(k0) {
        let f = (k as f64) * DF_8X_HZ;
        let k_comb = (f / F0_COMB_HZ).round();
        if k_comb >= 1.0 && (f - k_comb * F0_COMB_HZ).abs() <= EXCLUDE_CARRIER_HZ {
            continue;
        }
        let explained_by_lfo = selected_freqs.iter().any(|&fl| {
            let harmonic_match =
                (1..=3).any(|m| (f - (m as f64) * fl).abs() <= EXCLUDE_SIDEBAND_HZ);
            let comb_sb_match = mask_comb_sb
                && k_comb >= 1.0
                && ((f - (k_comb * F0_COMB_HZ - fl)).abs() <= EXCLUDE_SIDEBAND_HZ
                    || (f - (k_comb * F0_COMB_HZ + fl)).abs() <= EXCLUDE_SIDEBAND_HZ);
            harmonic_match || comb_sb_match
        });
        if !explained_by_lfo && v > max_v {
            max_v = v;
        }
    }
    max_v
}

fn max_hi_independent(spec: &[f64], selected_freqs: &[f64], f_lo_hz: f64, f_hi_hz: f64) -> f64 {
    max_hi_independent_with_sb(spec, selected_freqs, f_lo_hz, f_hi_hz, true)
}

fn max_odd_half_comb_amp(spec: &[f64]) -> f64 {
    (0..=SUB_HALF_MAX_ODD_MULT)
        .map(|n| {
            let fc = ((n as f64) + 0.5) * F0_COMB_HZ;
            band_peak_amp(
                spec,
                fc - SUB_HALF_SEARCH_TOL_HZ,
                fc + SUB_HALF_SEARCH_TOL_HZ,
            )
        })
        .fold(0.0_f64, f64::max)
}

fn max_lo_non_sub4(spec: &[f64]) -> f64 {
    let k0 = ((0.25 / DF_8X_HZ).floor() as isize).max(1) as usize;
    let k1 = ((16.5 / DF_8X_HZ).ceil() as usize).min(spec.len().saturating_sub(1));
    let mut best = 0.0_f64;
    for (k, &v) in spec.iter().enumerate().take(k1 + 1).skip(k0) {
        let f = (k as f64) * DF_8X_HZ;
        if (f - SUB4_FREQ_HZ).abs() > SUB4_EXCLUSION_HZ && v > best {
            best = v;
        }
    }
    best
}

fn is_folded_from_hi_carrier(
    ch: &ChannelFoldSpec,
    cand_hz: f64,
    cand_snr: f64,
    selected: &[FundamentalCandidate],
) -> bool {
    let spec = &ch.e_amp_8x;
    if spec.len() < 4 {
        return false;
    }
    let k0 = ((HI_INDEP_MIN_HZ / DF_8X_HZ).ceil() as isize).max(2) as usize;
    let k1 = spec.len().saturating_sub(2);
    let mut hi_peaks: Vec<f64> = Vec::new();
    for k in k0..k1 {
        let v = spec[k];
        if v < HI_FOLD_PEAK_MIN_AMP || v < spec[k - 1] || v < spec[k + 1] {
            continue;
        }
        let f = (k as f64) * DF_8X_HZ;
        let k_comb = (f / F0_COMB_HZ).round();
        if k_comb >= 1.0 && (f - k_comb * F0_COMB_HZ).abs() <= EXCLUDE_CARRIER_HZ {
            continue;
        }
        let explained = selected.iter().any(|fl| {
            (1..=3).any(|m| (f - (m as f64) * fl.freq_hz).abs() <= EXCLUDE_SIDEBAND_HZ)
                || (k_comb >= 1.0
                    && ((f - (k_comb * F0_COMB_HZ - fl.freq_hz)).abs() <= EXCLUDE_SIDEBAND_HZ
                        || (f - (k_comb * F0_COMB_HZ + fl.freq_hz)).abs() <= EXCLUDE_SIDEBAND_HZ))
        });
        if !explained {
            hi_peaks.push(f);
        }
    }
    if hi_peaks.is_empty() {
        return false;
    }
    hi_peaks.into_iter().any(|f_hi| {
        (1..=3).any(|m| {
            (1..=10).any(|n| {
                let base = (m as f64) * f_hi - (n as f64) * F0_COMB_HZ;
                if (base.abs() - cand_hz).abs() <= HI_FOLD_MATCH_TOL_HZ {
                    return true;
                }
                selected.iter().any(|fo| {
                    fo.snr > cand_snr
                        && (fo.freq_hz - cand_hz).abs() > 0.18
                        && exact_hann_amp_64x(&ch.e_64x, fo.freq_hz, ch.e_rms_280_scale)
                            >= LO_PEAK_MIN_AMP
                        && (((base + fo.freq_hz).abs() - cand_hz).abs() <= HI_FOLD_MATCH_TOL_HZ
                            || ((base - fo.freq_hz).abs() - cand_hz).abs() <= HI_FOLD_MATCH_TOL_HZ)
                })
            })
        })
    })
}

fn channel_confirms_candidate(
    ch: &ChannelFoldSpec,
    cand: &FundamentalCandidate,
    selected: &[FundamentalCandidate],
) -> bool {
    if !ch.e_has_energy && !ch.s_has_energy {
        return false;
    }
    let cand_hz = cand.freq_hz;
    let selected_freqs: Vec<f64> = selected.iter().map(|c| c.freq_hz).collect();
    let a_c = exact_hann_amp_64x(&ch.e_64x, cand_hz, ch.e_rms_280_scale);
    let a_lo = exact_hann_amp_64x(
        &ch.e_64x,
        (cand_hz - FINE_PROBE_OFFSET_HZ).max(0.02),
        ch.e_rms_280_scale,
    );
    let a_hi = exact_hann_amp_64x(
        &ch.e_64x,
        cand_hz + FINE_PROBE_OFFSET_HZ,
        ch.e_rms_280_scale,
    );
    let is_local_lo_peak = a_c >= LO_PEAK_MIN_AMP
        && a_c >= LO_PEAK_LOCAL_RATIO * a_lo
        && a_c >= LO_PEAK_LOCAL_RATIO * a_hi;

    let mhi_e = max_hi_independent(&ch.e_amp_8x, &selected_freqs, HI_INDEP_MIN_HZ, MAX_SPEC_HZ);
    let mhi_s = max_hi_independent(&ch.s_amp_8x, &selected_freqs, HI_INDEP_MIN_HZ, MAX_SPEC_HZ);
    let max_hi_280 = max_hi_independent(
        &ch.e_amp_8x,
        &selected_freqs,
        HI_INDEP_MIN_HZ,
        PARSEVAL_LO_BAND_HZ,
    );

    let sub_half_e = max_odd_half_comb_amp(&ch.e_amp_8x);
    let sub_half_s = max_odd_half_comb_amp(&ch.s_amp_8x);
    let lo_non_sub4 = max_lo_non_sub4(&ch.e_amp_8x) * ch.e_rms_280_scale;
    let divider_locked = (sub_half_e >= SUB_HALF_MIN_AMP
        && lo_non_sub4 < SUB_HALF_E_LO_RATIO * sub_half_e)
        || (sub_half_s >= SUB_HALF_MIN_AMP && lo_non_sub4 < SUB_HALF_S_LO_RATIO * sub_half_s);
    if divider_locked && a_c < SUB_HALF_OVERRIDE_LO_HI280_RATIO * max_hi_280.max(1.0e-12) {
        return false;
    }

    let sym_s = count_symmetric_sidebands(&ch.s_amp_8x, cand_hz);
    let sym_e = count_symmetric_sidebands(&ch.e_amp_8x, cand_hz);
    let mhi_s_eff = if sym_s == 0 {
        max_hi_independent_with_sb(
            &ch.s_amp_8x,
            &selected_freqs,
            HI_INDEP_MIN_HZ,
            MAX_SPEC_HZ,
            false,
        )
    } else {
        mhi_s
    };
    let unpaired_hi_s_fold =
        sym_s == 0 && mhi_s_eff >= HI_INDEP_SMALL_FLOOR && a_c < LO_VS_HI_MIN_RATIO * mhi_s_eff;

    if is_local_lo_peak
        && !unpaired_hi_s_fold
        && (a_c >= LO_VS_HI_MIN_RATIO * mhi_e || mhi_e < HI_INDEP_SMALL_FLOOR)
    {
        return true;
    }

    if !is_local_lo_peak && is_folded_from_hi_carrier(ch, cand_hz, cand.snr, selected) {
        return false;
    }

    (sym_s >= 2 && sym_e >= 2 && mhi_s < SYM_S_MAX_HI_INDEP && mhi_e < SYM_E_MAX_HI_INDEP)
        || (sym_s >= 2 && mhi_s < SYM_S_MAX_HI_INDEP)
        || (sym_e >= SYM_E_CLEAN_MIN_COUNT
            && mhi_e < SYM_CLEAN_MAX_HI_INDEP
            && mhi_s < SYM_CLEAN_MAX_HI_INDEP)
}

/// Filters `selected` on `P = 1_024` periodic probes by checking the `8x`-decimated
/// non-periodic (`y - cyc_1024(y)`, `y^2 - cyc_1024(y^2)`) `16,384`-point spectrum and `64x`
/// exact low-band Hann DFT, pruning `> 18.5 Hz` shimmer/grain/ring-mod comb folds and
/// odd-half-`f0` divider locks. Must be called ONLY when `is_periodic_1024 == true`.
pub(super) fn filter_nonperiodic_candidates(
    wet_l: &[f32],
    wet_r_opt: Option<&[f32]>,
    selected: &mut Vec<FundamentalCandidate>,
) {
    if selected.is_empty() || wet_l.len() < FAST_FOLD_WIN_48K {
        return;
    }
    let mut channels = Vec::with_capacity(2);
    if let Some(ch_l) = build_channel_fold_spec(wet_l) {
        channels.push(ch_l);
    }
    if let Some(wr) = wet_r_opt
        && let Some(ch_r) = build_channel_fold_spec(wr)
    {
        channels.push(ch_r);
    }
    if channels.is_empty() {
        return;
    }
    let snapshot = selected.clone();
    selected.retain(|cand| {
        channels
            .iter()
            .any(|ch| channel_confirms_candidate(ch, cand, &snapshot))
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stimulus::batch::synthesize_sustained_4band_lfo_probe_48k;
    use crate::stimulus::physics_probe::lfo_tracker::observables::StreamKind;

    fn make_cand(freq_hz: f64, snr: f64) -> FundamentalCandidate {
        FundamentalCandidate {
            freq_hz,
            snr,
            owner_stream_idx: 0,
            owner_kind: StreamKind::O1LogAm,
            support_streams: vec![(0, StreamKind::O1LogAm, snr, freq_hz)],
        }
    }

    #[test]
    fn test_fast_fold_shimmer_64hz_leak_guard_and_active_preservation() {
        let n = 192_000_usize;
        let dry = synthesize_sustained_4band_lfo_probe_48k(&[0x42; 256], n);
        // Linear + nonlinear 64 Hz shimmer (0 LFOs): folded alias 12.625 Hz & 4.5 Hz must be rejected
        for nl_gain in [0.0_f64, 3.0, 6.0] {
            let leak: Vec<f32> = dry
                .iter()
                .enumerate()
                .map(|(i, &x)| {
                    let t = (i as f64) / SR_48K;
                    let y = f64::from(x) * (0.65 + 0.35 * (TAU * 64.0 * t).cos());
                    (if nl_gain > 0.0 {
                        (nl_gain * y).tanh()
                    } else {
                        y
                    }) as f32
                })
                .collect();
            let mut sel = vec![make_cand(12.623, 800.0), make_cand(4.498, 500.0)];
            filter_nonperiodic_candidates(&leak, None, &mut sel);
            assert!(sel.is_empty(), "nl_gain={nl_gain} leaked {sel:?}");
        }

        // Active 1.5 Hz LFO @ depth 0.35 and 0.10 alongside 64 Hz shimmer must survive while 12.623 drops
        let leak_lin: Vec<f32> = dry
            .iter()
            .enumerate()
            .map(|(i, &x)| {
                let t = (i as f64) / SR_48K;
                (f64::from(x) * (0.65 + 0.35 * (TAU * 64.0 * t).cos())) as f32
            })
            .collect();
        for depth in [0.35_f64, 0.10] {
            let act: Vec<f32> = leak_lin
                .iter()
                .enumerate()
                .map(|(i, &y)| {
                    let t = (i as f64) / SR_48K;
                    (f64::from(y) * (1.0 + depth * (TAU * 1.5 * t).sin())) as f32
                })
                .collect();
            let mut act_sel = vec![make_cand(1.500, 900.0), make_cand(12.623, 700.0)];
            filter_nonperiodic_candidates(&act, None, &mut act_sel);
            assert_eq!(
                act_sel.len(),
                1,
                "depth={depth} expected [1.5] only, got {act_sel:?}"
            );
            assert!((act_sel[0].freq_hz - 1.5).abs() < 0.05);
        }
    }

    #[test]
    fn test_fast_fold_subharmonic_odd_half_lock_parseval_and_edge_guards() {
        let n = 192_000_usize;
        let dry = synthesize_sustained_4band_lfo_probe_48k(&[0x77; 256], n);
        // Odd-half-f0 carrier at 1.5*46.875 = 70.3125 Hz + 220 Hz carrier -> 11.719 Hz rejected
        let div_sig: Vec<f32> = dry
            .iter()
            .enumerate()
            .map(|(i, &x)| {
                let t = (i as f64) / SR_48K;
                (f64::from(x)
                    * (0.4
                        + 0.45 * (TAU * 1.5 * F0_COMB_HZ * t).sin()
                        + 0.45 * (TAU * 220.0 * t).sin())) as f32
            })
            .collect();
        let mut sel = vec![make_cand(11.719, 600.0), make_cand(2.657, 200.0)];
        filter_nonperiodic_candidates(&div_sig, None, &mut sel);
        assert!(sel.is_empty(), "odd-half lock leaked {sel:?}");

        // Genuine 0.8 + 6.7 Hz AM + -40 dBFS 60 Hz hum: 0.187 Hz rising skirt must reject while 0.8/6.7 stay
        let leslie_hum: Vec<f32> = dry
            .iter()
            .enumerate()
            .map(|(i, &x)| {
                let t = (i as f64) / SR_48K;
                let am =
                    (1.0 + 0.32 * (TAU * 0.8 * t).cos()) * (1.0 + 0.35 * (TAU * 6.7 * t).cos());
                (f64::from(x) * am + 0.01 * (TAU * 60.0 * t).sin()) as f32
            })
            .collect();
        let mut lsel = vec![
            make_cand(6.701, 5_000.0),
            make_cand(0.800, 4_000.0),
            make_cand(0.187, 35.0),
        ];
        filter_nonperiodic_candidates(&leslie_hum, None, &mut lsel);
        assert_eq!(lsel.len(), 2, "expected [6.701, 0.800], got {lsel:?}");

        // Parseval scale > 1.0 when wideband HF energy exceeds 280 Hz band (e.g. stereo R only active)
        let mut short_sel = vec![make_cand(1.2, 100.0)];
        filter_nonperiodic_candidates(&dry[..4_000], None, &mut short_sel);
        assert_eq!(short_sel.len(), 1);
        let mut silent_sel = vec![make_cand(1.2, 100.0)];
        filter_nonperiodic_candidates(&vec![0.0_f32; n], Some(&vec![0.0_f32; n]), &mut silent_sel);
        assert_eq!(silent_sel.len(), 1);
        // Empty selected early exit + 131_072 exact window boundary + stereo R confirmation
        let mut empty_sel = Vec::new();
        filter_nonperiodic_candidates(&leslie_hum, Some(&leslie_hum), &mut empty_sel);
        assert!(empty_sel.is_empty());
        let mut r_confirm = vec![make_cand(0.800, 4_000.0)];
        filter_nonperiodic_candidates(
            &vec![0.0_f32; FAST_FOLD_WIN_48K],
            Some(&leslie_hum[..FAST_FOLD_WIN_48K]),
            &mut r_confirm,
        );
        assert_eq!(r_confirm.len(), 1);

        // Helper boundary checks
        let mut tiny = [1.0_f64; 4];
        assert_eq!(linear_detrend_and_rms(&mut tiny), 0.0);
        assert_eq!(normalized_hann_fft_8x(&[0.0; 16], 0.0).1, 1.0);
        assert_eq!(exact_hann_amp_64x(&[0.0; 8], 1.0, 1.0), 0.0);
        assert_eq!(band_peak_amp(&[], 1.0, 2.0), 0.0);
        assert_eq!(band_peak_amp(&[0.5; 32], 10.0, 1.0), 0.0);
        assert!(!is_local_sideband_peak(&[0.5; 2], 10.0, 0.2));
        assert!(!is_local_sideband_peak(&[0.5; 64], 50.0, 0.1));
        assert_eq!(max_hi_independent(&[], &[], 18.5, 2_000.0), 0.0);

        // Chorus 9.6 Hz + 64 Hz shimmer must preserve 9.6 Hz
        let mut ring = vec![0.0_f64; 256];
        let mut wi = 0_usize;
        let ch_sh: Vec<f32> = dry
            .iter()
            .enumerate()
            .map(|(i, &x)| {
                let xd = f64::from(x);
                let t = (i as f64) / SR_48K;
                ring[wi] = xd;
                let d = 22.0 + 7.0 * (TAU * 9.6 * t).sin();
                let i0 = d.floor() as usize;
                let fr = d - d.floor();
                let y0 =
                    (1.0 - fr) * ring[(wi + 256 - i0) % 256] + fr * ring[(wi + 255 - i0) % 256];
                wi = (wi + 1) % 256;
                (y0 * (0.65 + 0.35 * (TAU * 64.0 * t).cos())) as f32
            })
            .collect();
        let mut csel = vec![make_cand(9.600, 1_000.0)];
        filter_nonperiodic_candidates(&ch_sh, None, &mut csel);
        if csel.len() != 1 {
            let ch = build_channel_fold_spec(&ch_sh).unwrap();
            let a_c = exact_hann_amp_64x(&ch.e_64x, 9.6, ch.e_rms_280_scale);
            let mhi_e = max_hi_independent(&ch.e_amp_8x, &[9.6], HI_INDEP_MIN_HZ, MAX_SPEC_HZ);
            let mhi_s = max_hi_independent(&ch.s_amp_8x, &[9.6], HI_INDEP_MIN_HZ, MAX_SPEC_HZ);
            let sym_s = count_symmetric_sidebands(&ch.s_amp_8x, 9.6);
            let sym_e = count_symmetric_sidebands(&ch.e_amp_8x, 9.6);
            let folded = is_folded_from_hi_carrier(&ch, 9.6, 1_000.0, &csel);
            let sub_he = max_odd_half_comb_amp(&ch.e_amp_8x);
            let sub_hs = max_odd_half_comb_amp(&ch.s_amp_8x);
            let lo_ns4 = max_lo_non_sub4(&ch.e_amp_8x) * ch.e_rms_280_scale;
            panic!(
                "Chorus9.6+Shimmer64 dropped: a_c={a_c:.3} mhi=({mhi_e:.3},{mhi_s:.3}) sym=({sym_s},{sym_e}) folded={folded} sub=({sub_he:.3},{sub_hs:.3}) lo_ns4={lo_ns4:.3}"
            );
        }

        // Unpaired high-frequency tone in s_amp_8x at 2*F0 - 6.25 = 87.5 Hz with sym_s == 0
        // (granular -12 st / 50 Hz aliasing) must be rejected when Parseval-scaled a_c is small.
        let unp: Vec<f32> = dry
            .iter()
            .enumerate()
            .map(|(i, &x)| {
                let t = (i as f64) / SR_48K;
                let beat = (TAU * 87.50 * t).sin() + 0.14 * (TAU * 93.75 * t).sin();
                (0.20 * f64::from(x) + 0.55 * beat) as f32
            })
            .collect();
        let mut usel = vec![make_cand(6.250, 1.0e6)];
        filter_nonperiodic_candidates(&unp, None, &mut usel);
        assert!(
            usel.is_empty(),
            "unpaired 87.5 Hz fold should be pruned, got {usel:?}"
        );
    }
}
