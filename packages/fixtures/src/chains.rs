//! `18` Black-Box Physical Musical Signal-Chain Models (`Chain-01..18`),
//! supporting configurable device sample rates (`8..384 kHz`) and bit depths
//! (`Int12`, `Int16`, `Int24`, `Int32`, `Float32`), organized into category and per-chain submodules:
//! - [`drives`]: [`Chain01SymmetricOd`], [`Chain02GatedAsymmetricFuzz`], [`Chain03ParallelCleanBlend`], [`Chain14TriBandCompDistortion`], [`Chain18ZohQuantizerBitcrusher`]
//! - [`amps_and_cabs`]: [`Chain04TubeAmpFmv4x12`], [`Chain05PureLtiCabAndRoom`], [`Chain15TubeAmpHeadDi`]
//! - [`mod_and_spatial`]: [`Chain06EnvelopeResonantSvf`], [`Chain07StereoChorusAndRotary`], [`Chain08LongBbdEchoAnd30sShimmer`], [`Chain17BarberpoleSweep`]
//! - [`dynamics_and_pitch`]: [`Chain09La2aOpticalCompressor`], [`Chain10Oc2OctaveDividerAndRingMod`], [`Chain13TriBandVcaCompressor`], [`Chain16GranularPitchShimmer`]
//! - [`rigs`]: [`Chain11BiAmpBassAndOutputIron`], [`Chain12FullEndToEndStereoRig`]

#![forbid(unsafe_code)]

pub mod amps_and_cabs;
pub mod drives;
pub mod dynamics_and_pitch;
pub mod mod_and_spatial;
pub mod oversample;
pub mod rigs;

pub use amps_and_cabs::{Chain04TubeAmpFmv4x12, Chain05PureLtiCabAndRoom, Chain15TubeAmpHeadDi};
pub use drives::{
    Chain01SymmetricOd, Chain02GatedAsymmetricFuzz, Chain03ParallelCleanBlend,
    Chain14TriBandCompDistortion, Chain18ZohQuantizerBitcrusher,
};
pub use dynamics_and_pitch::{
    Chain09La2aOpticalCompressor, Chain10Oc2OctaveDividerAndRingMod, Chain13TriBandVcaCompressor,
    Chain16GranularPitchShimmer,
};
pub use mod_and_spatial::{
    CANONICAL_SUBDIVISION_RATIOS, Chain06EnvelopeResonantSvf, Chain07StereoChorusAndRotary,
    Chain08LongBbdEchoAnd30sShimmer, Chain17BarberpoleSweep,
};
pub use oversample::{OVERSAMPLER_4X_LATENCY_1X, Oversampler4xF64};
pub use rigs::{Chain11BiAmpBassAndOutputIron, Chain12FullEndToEndStereoRig, Chain12RigMode};

use crate::clamp_sample_rate_hz;
use core::f64::consts::PI;

/// Returns the `4x` internal oversampled substep rate in Hz for `sample_rate_hz`.
#[inline]
#[must_use]
pub(crate) fn substep_rate_4x(sample_rate_hz: u32) -> f64 {
    4.0 * f64::from(clamp_sample_rate_hz(sample_rate_hz))
}

/// Maps a `192 kHz` (`4x` @ `48 kHz`) one-pole step coefficient `alpha_192k` to an arbitrary `fs_4x`
/// while preserving the exact continuous-time pole $s = \ln(1 - \alpha_{192\text{k}}) \cdot 192{,}000$.
#[inline]
#[must_use]
pub(crate) fn scale_alpha_from_192k(alpha_192k: f64, fs_4x: f64) -> f64 {
    if (fs_4x - 192_000.0).abs() <= 1.0e-9 {
        return alpha_192k;
    }
    (1.0 - (1.0 - alpha_192k.clamp(1.0e-8, 0.999)).powf(192_000.0 / fs_4x)).clamp(1.0e-8, 0.999)
}

/// Maps a `192 kHz` complex modal pole `(radius_192k, omega_rad_192k)` to an arbitrary `fs_4x`.
#[inline]
#[must_use]
pub(crate) fn scale_modal_pole_from_192k(
    radius_192k: f64,
    omega_rad_192k: f64,
    fs_4x: f64,
) -> (f64, f64) {
    if (fs_4x - 192_000.0).abs() <= 1.0e-9 {
        return (radius_192k, omega_rad_192k);
    }
    let ratio = 192_000.0 / fs_4x;
    let r = radius_192k.powf(ratio).clamp(0.5, 0.999_99);
    let omega = (omega_rad_192k * ratio).min(PI * 0.95);
    (r, omega)
}

/// Writes a single mono output channel and zeroes any extra caller output channels (`outputs[1..]`).
#[inline]
pub(crate) fn write_mono_output(outputs: &mut [f32], y: f32) {
    if let Some((first, rest)) = outputs.split_first_mut() {
        *first = y;
        rest.fill(0.0);
    }
}

/// Writes two stereo output channels and zeroes any extra caller output channels (`outputs[2..]`).
#[inline]
pub(crate) fn write_stereo_output(outputs: &mut [f32], yl: f32, yr: f32) {
    if let Some(out_l) = outputs.first_mut() {
        *out_l = yl;
    }
    if let Some(out_r) = outputs.get_mut(1) {
        *out_r = yr;
    }
    if outputs.len() > 2 {
        outputs[2..].fill(0.0);
    }
}

/// Converts a default physical control value in `[min_phys, max_phys]` into normalized `[-1.0, 1.0]`
/// at compile time (`ref[repo.code.constant-eval-and-derivations]`).
pub(crate) const fn const_phys_to_norm(phys: f32, min_phys: f32, max_phys: f32) -> f32 {
    let span = max_phys - min_phys;
    let t = (phys - min_phys) / span;
    let t_clamped = if t < 0.0 {
        0.0
    } else if t > 1.0 {
        1.0
    } else {
        t
    };
    2.0 * t_clamped - 1.0
}

const _: () = assert!(const_phys_to_norm(250.0, 50.0, 800.0) > -0.5);
const _: () = assert!(const_phys_to_norm(250.0, 50.0, 800.0) < -0.4);

#[inline]
pub(crate) fn flush_subnormal_f64(x: f64) -> f64 {
    if x.abs() < f64::MIN_POSITIVE { 0.0 } else { x }
}

/// 4-tap Catmull-Rom cubic fractional reader over a power-of-2 ring buffer (`delay_samp >= 2.0`).
#[inline]
pub(crate) fn catmull_rom_ring_read(ring: &[f64], wr_idx: usize, delay_samp: f64) -> f64 {
    let len = ring.len();
    let mask = len - 1;
    let d_clamped = delay_samp.clamp(2.0, (len.saturating_sub(4)) as f64);
    let pos = (wr_idx as f64) - d_clamped;
    let i0 = pos.floor() as isize;
    let mu = pos - (i0 as f64);
    let idx = |off: isize| -> usize { ((i0 + off).rem_euclid(len as isize)) as usize & mask };
    let ym1 = ring[idx(-1)];
    let y0 = ring[idx(0)];
    let yp1 = ring[idx(1)];
    let yp2 = ring[idx(2)];
    let c0 = y0;
    let c1 = 0.5 * (yp1 - ym1);
    let c2 = ym1 - 2.5 * y0 + 2.0 * yp1 - 0.5 * yp2;
    let c3 = -0.5 * ym1 + 1.5 * y0 - 1.5 * yp1 + 0.5 * yp2;
    flush_subnormal_f64(((c3 * mu + c2) * mu + c1) * mu + c0)
}

/// Phase-coherent 4th-order Linkwitz–Riley (`LR4`) TPT-SVF crossover splitting a signal into
/// `(lp4, hp4)` whose direct sum `(lp4 + hp4)` maintains unity all-pass magnitude (`0.00 dB` ripple).
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct TptLr4Crossover2 {
    lp_st: [[f64; 2]; 2],
    hp_st: [[f64; 2]; 2],
}

impl TptLr4Crossover2 {
    pub(crate) fn reset(&mut self) {
        self.lp_st = [[0.0; 2]; 2];
        self.hp_st = [[0.0; 2]; 2];
    }

    #[inline]
    pub(crate) fn step(&mut self, x: f64, fc_hz: f64, fs_hz: f64) -> (f64, f64) {
        let g = (PI * fc_hz.clamp(20.0, 0.42 * fs_hz) / fs_hz).tan();
        let k = core::f64::consts::SQRT_2;
        let a1 = 1.0 / (1.0 + g * (g + k));
        let a2 = g * a1;
        let a3 = g * a2;

        let mut lp = x;
        for st in &mut self.lp_st {
            let v3 = lp - st[1];
            let v1 = a1 * st[0] + a2 * v3;
            let v2 = st[1] + a2 * st[0] + a3 * v3;
            st[0] = flush_subnormal_f64(2.0 * v1 - st[0]);
            st[1] = flush_subnormal_f64(2.0 * v2 - st[1]);
            lp = flush_subnormal_f64(v2);
        }

        let mut hp = x;
        for st in &mut self.hp_st {
            let v3 = hp - st[1];
            let v1 = a1 * st[0] + a2 * v3;
            let v2 = st[1] + a2 * st[0] + a3 * v3;
            let hp_out = hp - k * v1 - v2;
            st[0] = flush_subnormal_f64(2.0 * v1 - st[0]);
            st[1] = flush_subnormal_f64(2.0 * v2 - st[1]);
            hp = flush_subnormal_f64(hp_out);
        }

        (lp, hp)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_rate_pole_scaling_and_lr4_crossover_parity() {
        assert_eq!(substep_rate_4x(48_000), 192_000.0);
        assert_eq!(substep_rate_4x(96_000), 384_000.0);
        assert_eq!(substep_rate_4x(384_000), 1_536_000.0);
        assert_eq!(scale_alpha_from_192k(0.05, 192_000.0), 0.05);
        let a_384 = scale_alpha_from_192k(0.05, 384_000.0);
        assert!(((1.0 - a_384).powi(2) - 0.95).abs() < 1.0e-12);
        let a_1536 = scale_alpha_from_192k(0.05, 1_536_000.0);
        assert!(((1.0 - a_1536).powi(8) - 0.95).abs() < 1.0e-12);
        let (r_384, w_384) = scale_modal_pole_from_192k(0.99, 0.02, 384_000.0);
        assert!((r_384 * r_384 - 0.99).abs() < 1.0e-12);
        assert!((w_384 - 0.01).abs() < 1.0e-12);
        let (r_1536, w_1536) = scale_modal_pole_from_192k(0.9985, 0.02, 1_536_000.0);
        assert!((r_1536.powi(8) - 0.9985).abs() < 1.0e-11);
        assert!((w_1536 - 0.0025).abs() < 1.0e-12);

        let mut xover = TptLr4Crossover2::default();
        assert_eq!(xover.step(0.0, 500.0, 48_000.0), (0.0, 0.0));
        xover.reset();
    }

    fn build_all_chains_at_rate(
        sr: u32,
        bd: crate::FixtureBitDepth,
    ) -> Vec<Box<dyn crate::BlackBoxModel>> {
        vec![
            Box::new(Chain01SymmetricOd::with_format(sr, bd)),
            Box::new(Chain02GatedAsymmetricFuzz::with_format(sr, bd)),
            Box::new(Chain03ParallelCleanBlend::with_format(sr, bd)),
            Box::new(Chain04TubeAmpFmv4x12::with_format(sr, bd)),
            Box::new(Chain05PureLtiCabAndRoom::with_format(sr, bd)),
            Box::new(Chain06EnvelopeResonantSvf::with_format(sr, bd)),
            Box::new(Chain07StereoChorusAndRotary::with_format(sr, bd)),
            Box::new(Chain08LongBbdEchoAnd30sShimmer::with_format(sr, bd)),
            Box::new(Chain09La2aOpticalCompressor::with_format(sr, bd)),
            Box::new(Chain10Oc2OctaveDividerAndRingMod::with_format(sr, bd)),
            Box::new(Chain11BiAmpBassAndOutputIron::with_format(sr, bd)),
            Box::new(Chain12FullEndToEndStereoRig::with_format(
                Chain12RigMode::FixedZeroKnob,
                sr,
                bd,
            )),
            Box::new(Chain12FullEndToEndStereoRig::with_format(
                Chain12RigMode::Parametric16,
                sr,
                bd,
            )),
            Box::new(Chain13TriBandVcaCompressor::with_format(sr, bd)),
            Box::new(Chain14TriBandCompDistortion::with_format(sr, bd)),
            Box::new(Chain15TubeAmpHeadDi::with_format(sr, bd)),
            Box::new(Chain16GranularPitchShimmer::with_format(sr, bd)),
            Box::new(Chain17BarberpoleSweep::with_format(sr, bd)),
            Box::new(Chain18ZohQuantizerBitcrusher::with_format(sr, bd)),
        ]
    }

    #[test]
    fn test_all_18_chains_eight_sona_v5_rates_finite_non_silent_and_extreme_sanitization() {
        use crate::{FixtureBitDepth, SONA_V5_SAMPLE_RATES_HZ};

        let extreme_burst: Vec<f32> = [
            100.0_f32,
            -100.0,
            1.0e9,
            -1.0e9,
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::from_bits(1),
        ]
        .into_iter()
        .cycle()
        .take(128)
        .collect();

        for &sr in &SONA_V5_SAMPLE_RATES_HZ {
            let n = 256_usize;
            let burst_l: Vec<f32> = (0..n)
                .map(|i| {
                    let t = (i as f32) / (sr as f32);
                    0.55 * (core::f32::consts::TAU * 330.0 * t).sin()
                        + if i == 0 { 0.45 } else { 0.0 }
                })
                .collect();
            let burst_r: Vec<f32> = (0..n)
                .map(|i| {
                    let t = (i as f32) / (sr as f32);
                    0.45 * (core::f32::consts::TAU * 520.0 * t).sin()
                        + if i == 0 { 0.35 } else { 0.0 }
                })
                .collect();

            for mut chain in build_all_chains_at_rate(sr, FixtureBitDepth::Float32) {
                let meta = chain.metadata();
                assert_eq!(chain.sample_rate_hz(), sr);
                assert_eq!(meta.sample_rate_hz, sr);
                let ctrls = meta.default_controls();
                let sws = meta.default_switches();
                let (mut yl, mut yr) = (vec![0.0_f32; n], vec![0.0_f32; n]);
                chain.process_block(&[&burst_l, &burst_r], &mut [&mut yl, &mut yr], &ctrls, &sws);
                assert!(
                    yl.iter()
                        .chain(&yr)
                        .all(|v| v.is_finite() && !v.is_subnormal()),
                    "{} emitted non-finite or subnormal output at {sr} Hz",
                    meta.id
                );
                let peak = yl
                    .iter()
                    .chain(&yr)
                    .map(|v| v.abs())
                    .fold(0.0_f32, f32::max);
                assert!(
                    peak > 1.0e-5,
                    "{} emitted silent response at {sr} Hz (peak={peak})",
                    meta.id
                );

                // Verify +-100 / +-1e9 / NaN / +-Inf / subnormal fault sanitization at 48 / 352.8 / 384 kHz.
                if matches!(sr, 48_000 | 352_800 | 384_000) {
                    chain.reset();
                    let (mut fl, mut fr) = (
                        vec![0.0_f32; extreme_burst.len()],
                        vec![0.0_f32; extreme_burst.len()],
                    );
                    chain.process_block(
                        &[&extreme_burst, &extreme_burst],
                        &mut [&mut fl, &mut fr],
                        &ctrls,
                        &sws,
                    );
                    assert!(
                        fl.iter()
                            .chain(&fr)
                            .all(|v| v.is_finite() && !v.is_subnormal()),
                        "{} failed extreme input sanitization at {sr} Hz",
                        meta.id
                    );
                }
            }
        }
    }

    #[test]
    fn test_physical_delay_and_frequency_scaling_48k_to_384k() {
        use crate::{BlackBoxModel, FixtureBitDepth};

        // 1. Chain-08 40 ms BBD echo scales by exact 8x in 1x samples between 48 kHz and 384 kHz.
        for (sr, expected_echo_1x) in [(48_000_u32, 1_920_usize), (384_000_u32, 15_360_usize)] {
            let mut c8 = Chain08LongBbdEchoAnd30sShimmer::with_format(sr, FixtureBitDepth::Float32);
            let total = expected_echo_1x + OVERSAMPLER_4X_LATENCY_1X + 256;
            let mut imp = vec![0.0_f32; total];
            imp[0] = 0.9;
            let (mut yl, mut yr) = (vec![0.0_f32; total], vec![0.0_f32; total]);
            // time = -1.0 (40 ms), feedback = -1.0 (minimum FDN), mix = +1.0 (100% wet)
            c8.process_block(
                &[&imp, &imp],
                &mut [&mut yl, &mut yr],
                &[-1.0, -1.0, 1.0],
                &[0],
            );
            let center = expected_echo_1x + OVERSAMPLER_4X_LATENCY_1X;
            let pre_peak = yl[center - 64..center - 8]
                .iter()
                .map(|v| v.abs())
                .fold(0.0_f32, f32::max);
            let echo_peak = yl[center - 4..center + 96]
                .iter()
                .map(|v| v.abs())
                .fold(0.0_f32, f32::max);
            assert!(
                echo_peak > pre_peak * 2.0 && echo_peak > 1.0e-3,
                "Chain-08 40 ms BBD echo misaligned at {sr} Hz: pre={pre_peak}, echo={echo_peak}"
            );
        }

        // 2. Physical 1 kHz tone gain stays within 0.5 dB between 48 kHz, 352.8 kHz, and 384 kHz
        //    across continuous-time scaled filter/drive/crossover/ZOH chains.
        let measure_1k_rms = |model: &mut dyn BlackBoxModel, sr: u32| -> f64 {
            model.set_sample_rate_hz(sr);
            let ctrls = model.metadata().default_controls();
            let sws = model.metadata().default_switches();
            let n = ((sr as usize) * 20) / 1_000; // 20 ms = 20 exact cycles of 1 kHz
            let settle = n / 2;
            let stim: Vec<f32> = (0..n)
                .map(|i| 0.35 * (core::f32::consts::TAU * 1_000.0 * (i as f32) / (sr as f32)).sin())
                .collect();
            let (mut yl, mut yr) = (vec![0.0_f32; n], vec![0.0_f32; n]);
            model.process_block(&[&stim, &stim], &mut [&mut yl, &mut yr], &ctrls, &sws);
            let energy: f64 = yl[settle..].iter().map(|&v| f64::from(v * v)).sum();
            (energy / ((n - settle) as f64)).sqrt()
        };

        let mut freq_models: Vec<Box<dyn BlackBoxModel>> = vec![
            Box::new(Chain01SymmetricOd::new()),
            Box::new(Chain04TubeAmpFmv4x12::new()),
            Box::new(Chain11BiAmpBassAndOutputIron::new()),
            Box::new(Chain13TriBandVcaCompressor::new()),
            Box::new(Chain18ZohQuantizerBitcrusher::new()),
        ];
        for model in &mut freq_models {
            let rms_48 = measure_1k_rms(model.as_mut(), 48_000);
            assert!(rms_48 > 1.0e-3);
            for sr in [352_800_u32, 384_000_u32] {
                let rms_hi = measure_1k_rms(model.as_mut(), sr);
                let delta_db = (20.0 * (rms_hi / rms_48).log10()).abs();
                assert!(
                    delta_db < 0.5,
                    "{} 1 kHz response drifted {delta_db:.3} dB at {sr} Hz (rms_48={rms_48}, rms_hi={rms_hi})",
                    model.metadata().id
                );
            }
        }
    }
}
