#![forbid(unsafe_code)]
//! Single `4.0 s` (`192,000`-sample @ `48 kHz`) strictly `P = 1_024`-periodic (`f_0 = 46.875 Hz`)
//! band-balanced spread-phase (`SpreadBal`) broadband multisine LFO probe (`stimulus::batch::lfo_probe`).

use core::f64::consts::{PI, TAU};
use std::sync::OnceLock;

use super::super::fft::{Complex64, fft_radix2_in_place};

pub(super) const SUSTAINED_LFO_PROBE_FRAMES_48K: usize = 4 * 48_000;
const LFO_PROBE_PERIOD_SAMPLES: usize = 1_024;
const LFO_PROBE_MIN_BIN: usize = 2;
const LFO_PROBE_MAX_BIN: usize = 234;
const LFO_PROBE_NUM_BINS: usize = LFO_PROBE_MAX_BIN - LFO_PROBE_MIN_BIN + 1;
const LFO_PROBE_HANN_FADE_SAMPLES: usize = 128;
const LFO_PROBE_TARGET_RMS: f64 = 0.135;
const LFO_PROBE_AMP_EXPONENT: f64 = -0.45;
const LFO_PROBE_SPREAD_ITERS: usize = 24;
const LFO_PROBE_CLIP_RATIO: f64 = 1.35;
const LFO_PROBE_CLIP_RELAX: f64 = 1.80;
const MAINS_LCM_SAMPLES_48K: usize = 76_800;

const _: () = assert!(
    SUSTAINED_LFO_PROBE_FRAMES_48K == 192_000
        && LFO_PROBE_PERIOD_SAMPLES == 1_024
        && LFO_PROBE_PERIOD_SAMPLES.is_multiple_of(32)
        && LFO_PROBE_MIN_BIN == 2
        && LFO_PROBE_MAX_BIN == 234
        && LFO_PROBE_NUM_BINS == 233
        && LFO_PROBE_MAX_BIN * 2 < LFO_PROBE_PERIOD_SAMPLES
        && LFO_PROBE_HANN_FADE_SAMPLES == 128
        && LFO_PROBE_TARGET_RMS > 0.08
        && LFO_PROBE_TARGET_RMS < 0.20
        && 2 * MAINS_LCM_SAMPLES_48K <= SUSTAINED_LFO_PROBE_FRAMES_48K
        && (2 * MAINS_LCM_SAMPLES_48K).is_multiple_of(LFO_PROBE_PERIOD_SAMPLES)
);

#[inline]
fn hann_ramp(k: usize, fade: usize) -> f64 {
    if fade == 0 || k >= fade {
        1.0
    } else {
        0.5 - 0.5 * (PI * (k as f64) / (fade as f64)).cos()
    }
}

fn synth_period_from_phases(amps: &[f64], phases: &[f64], buf: &mut [Complex64]) -> (f64, f64) {
    let n = LFO_PROBE_PERIOD_SAMPLES;
    let half_n = 0.5 * (n as f64);
    buf.fill(Complex64::new(0.0, 0.0));
    for (idx, (&amp, &ph)) in amps.iter().zip(phases).enumerate() {
        let k = LFO_PROBE_MIN_BIN + idx;
        let re = half_n * amp * ph.cos();
        let im = half_n * amp * ph.sin();
        buf[k] = Complex64::new(re, im);
        buf[n - k] = Complex64::new(re, -im);
    }
    fft_radix2_in_place(buf, true);
    let mut peak = 0.0_f64;
    let mut sum_sq = 0.0_f64;
    for c in buf.iter() {
        let x = c.re;
        peak = peak.max(x.abs());
        sum_sq += x * x;
    }
    let rms = (sum_sq / (n as f64)).sqrt().max(1.0e-18);
    (peak / rms, rms)
}

fn build_spread_bal_unit_period() -> [f64; LFO_PROBE_PERIOD_SAMPLES] {
    let n = LFO_PROBE_PERIOD_SAMPLES;
    let amps: Vec<f64> = (LFO_PROBE_MIN_BIN..=LFO_PROBE_MAX_BIN)
        .map(|k| (k as f64).powf(LFO_PROBE_AMP_EXPONENT))
        .collect();
    let total_pow: f64 = amps.iter().map(|&a| a * a).sum::<f64>().max(1.0e-30);
    let mut phases = Vec::with_capacity(LFO_PROBE_NUM_BINS);
    let mut cum_p = 0.0_f64;
    for (idx, &a) in amps.iter().enumerate() {
        let k = (LFO_PROBE_MIN_BIN + idx) as f64;
        let pk = (a * a) / total_pow;
        phases.push(-TAU * k * cum_p);
        cum_p += pk;
    }

    let mut buf = vec![Complex64::new(0.0, 0.0); n];
    let (mut best_cf, _) = synth_period_from_phases(&amps, &phases, &mut buf);
    let mut best_phases = phases.clone();

    for _ in 0..LFO_PROBE_SPREAD_ITERS {
        let rms = (buf.iter().map(|c| c.re * c.re).sum::<f64>() / (n as f64))
            .sqrt()
            .max(1.0e-18);
        let thresh = LFO_PROBE_CLIP_RATIO * rms;
        for c in &mut buf {
            let x = c.re;
            let clipped = x.clamp(-thresh, thresh);
            c.re = x + LFO_PROBE_CLIP_RELAX * (clipped - x);
            c.im = 0.0;
        }
        fft_radix2_in_place(&mut buf, false);
        for (idx, ph) in phases.iter_mut().enumerate() {
            *ph = buf[LFO_PROBE_MIN_BIN + idx].arg();
        }
        let (cf, _) = synth_period_from_phases(&amps, &phases, &mut buf);
        if cf < best_cf {
            best_cf = cf;
            best_phases.clone_from(&phases);
        }
    }

    let (_, rms) = synth_period_from_phases(&amps, &best_phases, &mut buf);
    let scale = LFO_PROBE_TARGET_RMS / rms;
    let mut out = [0.0_f64; LFO_PROBE_PERIOD_SAMPLES];
    for (dst, c) in out.iter_mut().zip(&buf) {
        *dst = c.re * scale;
    }
    out
}

fn spread_bal_unit_period() -> &'static [f64; LFO_PROBE_PERIOD_SAMPLES] {
    static PERIOD: OnceLock<[f64; LFO_PROBE_PERIOD_SAMPLES]> = OnceLock::new();
    PERIOD.get_or_init(build_spread_bal_unit_period)
}

/// Synthesizes a stationary, low-crest (`CF <= 1.65`), strictly `P = 1_024`-periodic (`f_0 = 46.875 Hz`)
/// band-balanced spread-phase multisine (`93.75..10,968.75 Hz`, `A_k = k^{-0.45}`) of length `len`
/// with a `128`-sample Hann fade-in and fade-out, preserving exact `P = 1_024` periodicity in the interior.
pub(in super::super) fn synthesize_sustained_4band_lfo_probe_48k(
    seed_256: &[u8; 256],
    len: usize,
) -> Vec<f32> {
    if len == 0 {
        return Vec::new();
    }
    let mut s = 0x9E37_79B9_7F4A_7C15_u64;
    for &chunk in seed_256.as_chunks::<8>().0 {
        let word = u64::from_le_bytes(chunk);
        s = s.wrapping_add(word).wrapping_mul(0xBF58_476D_1CE4_E5B9) ^ (s >> 30);
    }
    if s == 0 {
        s = 0x517C_C1B7_2722_0A95;
    }
    let shift = (s as usize) % LFO_PROBE_PERIOD_SAMPLES;
    let sign = if ((s >> 10) & 1) == 1 { -1.0 } else { 1.0 };
    let period = spread_bal_unit_period();
    let fade = LFO_PROBE_HANN_FADE_SAMPLES.min(len / 8);

    let mut out = Vec::with_capacity(len);
    for i in 0..len {
        let env = if fade > 0 && i < fade {
            hann_ramp(i, fade)
        } else if fade > 0 && i >= len - fade {
            hann_ramp(len - 1 - i, fade)
        } else {
            1.0
        };
        let p_val = sign * period[(i + shift) % LFO_PROBE_PERIOD_SAMPLES];
        out.push((p_val * env) as f32);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::super::super::sealing::{
        normalize_stem_channel_to_48k, resample_48k_channels_to_sr,
    };
    use super::*;

    #[test]
    fn test_spread_bal_probe_periodicity_crest_4band_energy_and_zero_seed() {
        let zero_seed = [0_u8; 256];
        let a = synthesize_sustained_4band_lfo_probe_48k(&zero_seed, 1_024);
        let b = synthesize_sustained_4band_lfo_probe_48k(&[0x55; 256], 1_024);
        assert_eq!(a.len(), 1_024);
        assert!(a.iter().all(|v| v.is_finite()));
        assert_eq!(a[0].abs(), 0.0);
        assert_eq!(a[1_023].abs(), 0.0);
        assert_ne!(a[128], b[128]);
        assert!(synthesize_sustained_4band_lfo_probe_48k(&zero_seed, 0).is_empty());

        let sig =
            synthesize_sustained_4band_lfo_probe_48k(&[0x3C; 256], SUSTAINED_LFO_PROBE_FRAMES_48K);
        assert_eq!(sig.len(), SUSTAINED_LFO_PROBE_FRAMES_48K);
        assert_eq!(sig[0].abs(), 0.0);
        assert_eq!(sig[SUSTAINED_LFO_PROBE_FRAMES_48K - 1].abs(), 0.0);

        let i_start = LFO_PROBE_HANN_FADE_SAMPLES;
        let i_end = SUSTAINED_LFO_PROBE_FRAMES_48K - LFO_PROBE_HANN_FADE_SAMPLES;
        let max_lag_diff = (i_start..i_end - LFO_PROBE_PERIOD_SAMPLES)
            .map(|i| (sig[i] - sig[i + LFO_PROBE_PERIOD_SAMPLES]).abs())
            .fold(0.0_f32, f32::max);
        assert_eq!(max_lag_diff, 0.0);

        let interior = &sig[i_start..i_start + LFO_PROBE_PERIOD_SAMPLES];
        let mean =
            interior.iter().map(|&v| f64::from(v)).sum::<f64>() / (LFO_PROBE_PERIOD_SAMPLES as f64);
        assert!(mean.abs() < 1.0e-6, "mean={mean}");
        let rms = (interior
            .iter()
            .map(|&v| f64::from(v) * f64::from(v))
            .sum::<f64>()
            / (LFO_PROBE_PERIOD_SAMPLES as f64))
            .sqrt();
        let peak = interior
            .iter()
            .map(|&v| f64::from(v).abs())
            .fold(0.0_f64, f64::max);
        let cf = peak / rms;
        assert!(
            (0.08..=0.20).contains(&rms) && cf <= 1.65,
            "rms={rms} cf={cf}"
        );

        // Verify 4-band energy share across [B0 <250, B1 250..1k, B2 1k..3.5k, B3 3.5k..8k] >= 0.08.
        let mut buf: Vec<Complex64> = interior
            .iter()
            .map(|&v| Complex64::new(f64::from(v), 0.0))
            .collect();
        fft_radix2_in_place(&mut buf, false);
        let mut total_pow = 0.0_f64;
        let mut band_pow = [0.0_f64; 4];
        for k in 1..LFO_PROBE_PERIOD_SAMPLES / 2 {
            let p = buf[k].norm_sqr();
            total_pow += p;
            let hz = (k as f64) * 48_000.0 / (LFO_PROBE_PERIOD_SAMPLES as f64);
            if hz < 250.0 {
                band_pow[0] += p;
            } else if hz < 1_000.0 {
                band_pow[1] += p;
            } else if hz < 3_500.0 {
                band_pow[2] += p;
            } else if hz < 8_000.0 {
                band_pow[3] += p;
            }
        }
        for (b, bp) in band_pow.iter().enumerate() {
            let share = bp / total_pow.max(1.0e-18);
            assert!(share >= 0.08, "band {b} share={share}");
        }
    }

    #[test]
    fn test_spread_bal_kaiser_roundtrip_44k1_and_96k_periodicity() {
        let sig_48k =
            synthesize_sustained_4band_lfo_probe_48k(&[0x7A; 256], SUSTAINED_LFO_PROBE_FRAMES_48K);
        for sr in [44_100_u32, 96_000] {
            let (sig_sr, _, _) = resample_48k_channels_to_sr(sr, &sig_48k, None, None);
            let lin_back = normalize_stem_channel_to_48k(&sig_sr, sr);
            let wet_sr: Vec<f32> = sig_sr.iter().map(|&x| (2.5 * x).tanh()).collect();
            let nl_back = normalize_stem_channel_to_48k(&wet_sr, sr);
            let measure = |buf: &[f32]| -> f64 {
                let start = 48_000_usize;
                let end = buf.len().saturating_sub(2_048);
                let (mut ref_sq, mut diff_sq) = (0.0_f64, 0.0_f64);
                for i in start + LFO_PROBE_PERIOD_SAMPLES..end {
                    let a = f64::from(buf[i]);
                    let b = f64::from(buf[i - LFO_PROBE_PERIOD_SAMPLES]);
                    ref_sq += b * b;
                    diff_sq += (a - b) * (a - b);
                }
                (diff_sq / ref_sq.max(1.0e-18)).sqrt()
            };
            let lin_err = measure(&lin_back);
            let nl_err = measure(&nl_back);
            assert!(
                lin_err < 1.0e-3,
                "sr={sr} linear roundtrip rel_err={lin_err}"
            );
            assert!(nl_err < 1.0e-2, "sr={sr} tanh roundtrip rel_err={nl_err}");
        }
    }
}
