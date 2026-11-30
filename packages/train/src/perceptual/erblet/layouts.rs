//! Precomputed Glasberg–Moore ERBlet filterbank geometry, canonical sample-rate presets
//! (`44.1..192 kHz`), and compile-time layout invariants (`ref[qual.uatt.erblet-frame]`).

use crate::error::TrainError;

/// Canonical ERBlet subband count across `[20 Hz, min(20_000 Hz, 0.48 * fs)]`.
pub const N_ERB_BANDS: usize = 36;

/// Canonical supported studio/consumer host sample rates in Hz.
pub const SUPPORTED_SAMPLE_RATES_HZ: [u32; 6] = [44_100, 48_000, 88_200, 96_000, 176_400, 192_000];

/// Causal minimum-phase zero-pad guard duration in seconds (`120 ms`, `3.5x` 20 Hz ERB impulse).
pub const MIN_PHASE_GUARD_SECS: f64 = 0.120;

/// Lower auditory ERB edge in Hz.
pub const ERB_F_LO_HZ: f64 = 20.0;

/// Upper auditory ERB frequency cap in Hz.
pub const ERB_F_HI_CAP_HZ: f64 = 20_000.0;

/// Raised-cosine half-support width in ERB step units (`1.5x` guarantees `>= 1.07x` oversampling).
pub const OVERLAP_ERB_WIDTH: f64 = 1.5;

/// Log-magnitude floor for cepstral minimum-phase spectral factorization.
pub const CEPSTRAL_FLOOR: f64 = 1.0e-4;

/// Returns `true` when `sr_hz` is one of the six canonical studio sample rates.
#[inline]
#[must_use]
pub const fn is_supported_sample_rate(sr_hz: u32) -> bool {
    matches!(sr_hz, 44_100 | 48_000 | 88_200 | 96_000 | 176_400 | 192_000)
}

/// Computes the exact integer `ceil(0.120 * sr_hz)` zero-pad guard in samples (`>= 8`).
#[inline]
#[must_use]
pub const fn min_guard_samples(sr_hz: u32) -> usize {
    let ceil_120ms = ((sr_hz as usize) * 120).div_ceil(1_000);
    if ceil_120ms < 8 { 8 } else { ceil_120ms }
}

/// Computes the canonical power-of-two FFT length `(sig_len + guard).next_power_of_two()`.
#[inline]
#[must_use]
pub const fn frame_fft_len(sig_len: usize, sr_hz: u32) -> usize {
    let raw = sig_len + min_guard_samples(sr_hz);
    let pow2 = raw.next_power_of_two();
    if pow2 < 64 { 64 } else { pow2 }
}

/// Maps `DNPR` 32-band EQ display slot `i in 0..32` onto 36-band ERBlet index `0..36`
/// via `floor((i * 35 + 15) / 31)` (`ref[container.proj.jcs-manifest]`).
#[inline]
#[must_use]
pub const fn dnpr_erb_bin_index(slot: usize) -> usize {
    let clamped = if slot >= 32 { 31 } else { slot };
    (clamped * (N_ERB_BANDS - 1) + 15) / 31
}

const _: () = assert!(N_ERB_BANDS == 36);
const _: () = assert!(SUPPORTED_SAMPLE_RATES_HZ.len() == 6);
const _: () = assert!(is_supported_sample_rate(44_100));
const _: () = assert!(is_supported_sample_rate(48_000));
const _: () = assert!(is_supported_sample_rate(88_200));
const _: () = assert!(is_supported_sample_rate(96_000));
const _: () = assert!(is_supported_sample_rate(176_400));
const _: () = assert!(is_supported_sample_rate(192_000));
const _: () = assert!(!is_supported_sample_rate(12_345));
const _: () = assert!(min_guard_samples(44_100) == 5_292);
const _: () = assert!(min_guard_samples(48_000) == 5_760);
const _: () = assert!(min_guard_samples(88_200) == 10_584);
const _: () = assert!(min_guard_samples(96_000) == 11_520);
const _: () = assert!(min_guard_samples(176_400) == 21_168);
const _: () = assert!(min_guard_samples(192_000) == 23_040);
const _: () = assert!(frame_fft_len(96_000, 48_000) == 131_072);
const _: () = assert!(frame_fft_len(2_048, 48_000) == 8_192);
const _: () = assert!(dnpr_erb_bin_index(0) == 0);
const _: () = assert!(dnpr_erb_bin_index(31) == N_ERB_BANDS - 1);
const _: () = assert!(OVERLAP_ERB_WIDTH >= 1.5);
const _: () = assert!(CEPSTRAL_FLOOR > 0.0 && CEPSTRAL_FLOOR < 1.0e-2);

/// Converts frequency in Hz to Glasberg–Moore ERB-rate scale `21.4 * log10(0.00437 * f + 1)`.
#[inline]
#[must_use]
pub fn hz_to_erb(f_hz: f64) -> f64 {
    21.4 * (0.00437 * f_hz.max(0.0) + 1.0).log10()
}

/// Inverse Glasberg–Moore ERB-rate conversion back to frequency in Hz.
#[inline]
#[must_use]
pub fn erb_to_hz(erb: f64) -> f64 {
    (10.0_f64.powf(erb / 21.4) - 1.0) / 0.00437
}

/// Precomputed ERBlet spectral geometry for a fixed `(sample_rate_hz, sig_len)` pair.
#[derive(Clone, Debug, PartialEq)]
pub struct ErbletLayoutPreset {
    /// Host sample rate in Hz.
    pub sample_rate_hz: f64,
    /// Physical signal length in samples.
    pub sig_len: usize,
    /// Minimum-phase zero-pad guard length in samples.
    pub guard_samples: usize,
    /// Power-of-two global FFT size (`next_pow2(sig_len + guard_samples)`).
    pub n_fft: usize,
    /// Upper ERB edge `min(20_000 Hz, 0.48 * fs)`.
    pub f_hi_hz: f64,
    /// Lower ERB-rate coordinate at `20 Hz`.
    pub erb_lo: f64,
    /// Upper ERB-rate coordinate at `f_hi_hz`.
    pub erb_hi: f64,
    /// Uniform spacing between adjacent ERB centers.
    pub step_erb: f64,
    /// 36 uniform ERB-rate centers.
    pub centers_erb: [f64; N_ERB_BANDS],
    /// 36 corresponding center frequencies in Hz.
    pub centers_hz: [f64; N_ERB_BANDS],
}

impl ErbletLayoutPreset {
    /// Builds a preset for one of the six canonical sample rates (`44.1..192 kHz`).
    pub fn for_sample_rate(sr_hz: u32, sig_len: usize) -> Result<Self, TrainError> {
        if !is_supported_sample_rate(sr_hz) {
            return Err(TrainError::InvalidDimensions {
                context: "ErbletLayoutPreset::for_sample_rate(unsupported rate)",
                expected: 48_000,
                actual: sr_hz as usize,
            });
        }
        Self::build(f64::from(sr_hz), sig_len, min_guard_samples(sr_hz))
    }

    /// Builds a preset for any valid finite sample rate in `[8_000, 384_000] Hz`.
    pub fn for_sample_rate_f64(sr_hz: f64, sig_len: usize) -> Result<Self, TrainError> {
        if !sr_hz.is_finite() || !(8_000.0..=384_000.0).contains(&sr_hz) {
            return Err(TrainError::NonFiniteInput {
                context: "ErbletLayoutPreset::for_sample_rate_f64",
            });
        }
        let rounded = sr_hz.round() as u32;
        let guard =
            if (f64::from(rounded) - sr_hz).abs() < 1.0e-6 && is_supported_sample_rate(rounded) {
                min_guard_samples(rounded)
            } else {
                ((MIN_PHASE_GUARD_SECS * sr_hz).ceil() as usize).max(8)
            };
        Self::build(sr_hz, sig_len, guard)
    }

    fn build(
        sample_rate_hz: f64,
        sig_len: usize,
        guard_samples: usize,
    ) -> Result<Self, TrainError> {
        if sig_len == 0 {
            return Err(TrainError::InvalidDimensions {
                context: "ErbletLayoutPreset::build(sig_len == 0)",
                expected: 1,
                actual: 0,
            });
        }
        let n_fft = (sig_len + guard_samples).next_power_of_two().max(64);
        let f_hi_hz = ERB_F_HI_CAP_HZ.min(0.48 * sample_rate_hz);
        let erb_lo = hz_to_erb(ERB_F_LO_HZ);
        let erb_hi = hz_to_erb(f_hi_hz);
        let step_erb = (erb_hi - erb_lo) / ((N_ERB_BANDS - 1) as f64);
        let mut centers_erb = [0.0_f64; N_ERB_BANDS];
        let mut centers_hz = [0.0_f64; N_ERB_BANDS];
        for b in 0..N_ERB_BANDS {
            let e = erb_lo + step_erb * (b as f64);
            centers_erb[b] = e;
            centers_hz[b] = erb_to_hz(e);
        }
        Ok(Self {
            sample_rate_hz,
            sig_len,
            guard_samples,
            n_fft,
            f_hi_hz,
            erb_lo,
            erb_hi,
            step_erb,
            centers_erb,
            centers_hz,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_erblet_layout_presets_and_dnpr_projection() {
        for &sr in &SUPPORTED_SAMPLE_RATES_HZ {
            let preset = ErbletLayoutPreset::for_sample_rate(sr, 2_048).unwrap();
            assert_eq!(preset.n_fft, frame_fft_len(2_048, sr));
            assert!(preset.centers_hz[0] >= 19.9 && preset.centers_hz[0] <= 20.1);
            assert!(preset.centers_hz[N_ERB_BANDS - 1] <= ERB_F_HI_CAP_HZ + 1.0e-6);
            for b in 1..N_ERB_BANDS {
                assert!(preset.centers_erb[b] > preset.centers_erb[b - 1]);
            }
        }
        assert!(ErbletLayoutPreset::for_sample_rate(44_101, 2_048).is_err());
        assert!(ErbletLayoutPreset::for_sample_rate_f64(f64::NAN, 2_048).is_err());
        assert!(ErbletLayoutPreset::for_sample_rate_f64(48_000.0, 0).is_err());

        let mut prev = 0_usize;
        for slot in 0..32 {
            let idx = dnpr_erb_bin_index(slot);
            assert!(idx < N_ERB_BANDS);
            assert!(idx >= prev);
            prev = idx;
        }
        assert_eq!(dnpr_erb_bin_index(0), 0);
        assert_eq!(dnpr_erb_bin_index(31), N_ERB_BANDS - 1);
    }
}
