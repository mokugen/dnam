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
}
