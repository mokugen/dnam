//! `HB31_LIVE` (`31`-tap equiripple Chebyshev `Live 2x`) linear-phase half-band FIR upsamplers
//! and downsamplers for `2Ch` stereo (`304 B` = `120 B + 184 B`) and `1Ch` mono (`152 B` =
//! `60 B + 92 B`) core oversampling (`ADR-0030`, `ref[arch.bounce.oversampling]`,
//! `ref[dsp.router.signal-flow]`, `ref[dsp.op-n.commuted.causality]`).
//!
//! Strictly `#![no_std]`, `#![forbid(unsafe_code)]`, zero `FDIV`/`FSQRT`/`IDIV`/`libm`, and
//! `spirv-unknown-naga-wgsl`-clean.

use crate::simd::{
    HB31_DN_ODD_TAPS_OUTER, HB31_HALF_ORDER, HB31_ODD_TAP_COUNT, HB31_ODD_TAPS_OUTER,
    canonicalize_zero_f32_bits,
};

/// Exact `1x`-sample round-trip integer group delay of the `31`-tap `HB31_LIVE` pair (`15`).
pub const HB31_DELAY_SAMPLES_1X: usize = HB31_HALF_ORDER;

/// Past `1x`-frame history depth for symmetric `31`-tap polyphase even pairs (`15`).
pub const HB31_HIST_LEN: usize = HB31_HALF_ORDER;

/// Past `1x`-frame delay depth for the odd center-tap branch in `2x -> 1x` decimation (`8`).
pub const HB31_ODD_DELAY_LEN: usize = HB31_ODD_TAP_COUNT;

/// Total `2Ch` stereo `HB31_LIVE` hot L1D footprint (`120 B + 184 B == 304 B`).
pub const HB31_LIVE_2CH_BYTES: usize = 304;

/// Total `1Ch` mono `HB31_LIVE` hot L1D footprint (`60 B + 92 B == 152 B`).
pub const HB31_LIVE_1CH_BYTES: usize = 152;

const _: () = assert!(HB31_DELAY_SAMPLES_1X == 15 && HB31_HIST_LEN == 15);
const _: () = assert!(HB31_ODD_DELAY_LEN == 8);

/// Evaluates stateless `1x -> 2x` `31`-tap `HB31_LIVE` polyphase upsampling for stereo `[L, R]`,
/// returning `[sub0, sub1]` (`8` FMAs/ch, `0` FMAs on `sub1 = hist[6]`).
#[inline(always)]
#[must_use]
pub fn eval_hb31_upsample_stereo(
    x_1x: [f32; 2],
    hist: &[[f32; 2]; HB31_HIST_LEN],
) -> [[f32; 2]; 2] {
    let t = HB31_ODD_TAPS_OUTER;
    let x_l = canonicalize_zero_f32_bits(x_1x[0]);
    let x_r = canonicalize_zero_f32_bits(x_1x[1]);
    let mut s0_l = t[0] * (x_l + hist[HB31_HIST_LEN - 1][0]);
    let mut s0_r = t[0] * (x_r + hist[HB31_HIST_LEN - 1][1]);
    let mut k = 1_usize;
    while k < HB31_ODD_TAP_COUNT {
        let a = &hist[k - 1];
        let b = &hist[HB31_HIST_LEN - 1 - k];
        s0_l += t[k] * (a[0] + b[0]);
        s0_r += t[k] * (a[1] + b[1]);
        k += 1;
    }
    [[s0_l, s0_r], hist[HB31_ODD_TAP_COUNT - 2]]
}

/// Evaluates stateless `1x -> 2x` `31`-tap `HB31_LIVE` polyphase upsampling for `1Ch` mono
/// (`0-ULP` bit-identical to [`eval_hb31_upsample_stereo`] when `L == R`).
#[inline(always)]
#[must_use]
pub fn eval_hb31_upsample_mono(x_1x: f32, hist: &[f32; HB31_HIST_LEN]) -> [f32; 2] {
    let t = HB31_ODD_TAPS_OUTER;
    let x = canonicalize_zero_f32_bits(x_1x);
    let mut s0 = t[0] * (x + hist[HB31_HIST_LEN - 1]);
    let mut k = 1_usize;
    while k < HB31_ODD_TAP_COUNT {
        s0 += t[k] * (hist[k - 1] + hist[HB31_HIST_LEN - 1 - k]);
        k += 1;
    }
    [s0, hist[HB31_ODD_TAP_COUNT - 2]]
}

/// Evaluates stateless `2x -> 1x` `31`-tap `HB31_LIVE` decimation for a `2Ch` stereo `[L, R]` pair.
#[inline(always)]
#[must_use]
pub fn eval_hb31_downsample_2ch(
    sub0: [f32; 2],
    even_hist: &[[f32; 2]; HB31_HIST_LEN],
    odd_delayed: [f32; 2],
) -> [f32; 2] {
    let d = HB31_DN_ODD_TAPS_OUTER;
    let mut out_l = 0.5 * odd_delayed[0] + d[0] * (sub0[0] + even_hist[HB31_HIST_LEN - 1][0]);
    let mut out_r = 0.5 * odd_delayed[1] + d[0] * (sub0[1] + even_hist[HB31_HIST_LEN - 1][1]);
    let mut k = 1_usize;
    while k < HB31_ODD_TAP_COUNT {
        let a = &even_hist[k - 1];
        let b = &even_hist[HB31_HIST_LEN - 1 - k];
        out_l += d[k] * (a[0] + b[0]);
        out_r += d[k] * (a[1] + b[1]);
        k += 1;
    }
    [out_l, out_r]
}

/// Evaluates stateless `2x -> 1x` `31`-tap `HB31_LIVE` decimation for `1Ch` mono
/// (`0-ULP` bit-identical to [`eval_hb31_downsample_2ch`] when `L == R`).
#[inline(always)]
#[must_use]
pub fn eval_hb31_downsample_1ch(
    sub0: f32,
    even_hist: &[f32; HB31_HIST_LEN],
    odd_delayed: f32,
) -> f32 {
    let d = HB31_DN_ODD_TAPS_OUTER;
    let mut out = 0.5 * odd_delayed + d[0] * (sub0 + even_hist[HB31_HIST_LEN - 1]);
    let mut k = 1_usize;
    while k < HB31_ODD_TAP_COUNT {
        out += d[k] * (even_hist[k - 1] + even_hist[HB31_HIST_LEN - 1 - k]);
        k += 1;
    }
    out
}

/// Zero-allocation `120 B` (`align(4)`) `1x -> 2x` stereo `31`-tap `HB31_LIVE` upsampler
/// (`ref[arch.bounce.oversampling]`).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct HbFir31UpsamplerStereo {
    /// Past `15` `1x`-rate stereo frames `[x[n-1], ..., x[n-15]]`.
    pub hist: [[f32; 2]; HB31_HIST_LEN],
}

const _: () = assert!(core::mem::size_of::<HbFir31UpsamplerStereo>() == 120);
const _: () = assert!(core::mem::align_of::<HbFir31UpsamplerStereo>() == 4);

impl Default for HbFir31UpsamplerStereo {
    #[inline(always)]
    fn default() -> Self {
        Self::new()
    }
}

impl HbFir31UpsamplerStereo {
    /// Creates a zero-initialized [`HbFir31UpsamplerStereo`] at canonical `+0.0` equilibrium.
    #[inline(always)]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            hist: [[0.0; 2]; HB31_HIST_LEN],
        }
    }

    /// Resets all delay slots to canonical `+0.0`.
    #[inline(always)]
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Steps one `1x` stereo frame `[L, R]` into two chronological `2x` stereo frames `[sub0, sub1]`.
    #[inline(always)]
    pub fn step(&mut self, x_1x: [f32; 2]) -> [[f32; 2]; 2] {
        let out = eval_hb31_upsample_stereo(x_1x, &self.hist);
        let mut idx = HB31_HIST_LEN - 1;
        while idx > 0 {
            self.hist[idx] = self.hist[idx - 1];
            idx -= 1;
        }
        self.hist[0] = [
            canonicalize_zero_f32_bits(x_1x[0]),
            canonicalize_zero_f32_bits(x_1x[1]),
        ];
        [
            [
                canonicalize_zero_f32_bits(out[0][0]),
                canonicalize_zero_f32_bits(out[0][1]),
            ],
            [
                canonicalize_zero_f32_bits(out[1][0]),
                canonicalize_zero_f32_bits(out[1][1]),
            ],
        ]
    }
}

/// Zero-allocation `184 B` (`align(4)`) `2x -> 1x` `2Ch` stereo `31`-tap `HB31_LIVE` downsampler
/// (`120 B + 184 B = 304 B` total `2Ch` hot L1D; `ref[arch.bounce.oversampling]`).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct HbFir31Downsampler2Ch {
    /// Past `15` even-phase `2x` stereo frames `[sub0[n-1], ..., sub0[n-15]]`.
    pub even_hist: [[f32; 2]; HB31_HIST_LEN],
    /// Past `8` odd-phase `2x` stereo frames `[sub1[n-1], ..., sub1[n-8]]`.
    pub odd_delay: [[f32; 2]; HB31_ODD_DELAY_LEN],
}

const _: () = assert!(core::mem::size_of::<HbFir31Downsampler2Ch>() == 184);
const _: () = assert!(core::mem::align_of::<HbFir31Downsampler2Ch>() == 4);
const _: () = assert!(
    core::mem::size_of::<HbFir31UpsamplerStereo>() + core::mem::size_of::<HbFir31Downsampler2Ch>()
        == HB31_LIVE_2CH_BYTES
);

impl Default for HbFir31Downsampler2Ch {
    #[inline(always)]
    fn default() -> Self {
        Self::new()
    }
}

impl HbFir31Downsampler2Ch {
    /// Creates a zero-initialized [`HbFir31Downsampler2Ch`] at canonical `+0.0` equilibrium.
    #[inline(always)]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            even_hist: [[0.0; 2]; HB31_HIST_LEN],
            odd_delay: [[0.0; 2]; HB31_ODD_DELAY_LEN],
        }
    }

    /// Resets all even and odd delay histories to canonical `+0.0`.
    #[inline(always)]
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Decimates two chronological `2x` stereo `[L, R]` frames `(sub0, sub1)` into one `1x` frame.
    #[inline(always)]
    pub fn step(&mut self, sub0: [f32; 2], sub1: [f32; 2]) -> [f32; 2] {
        let s0 = [
            canonicalize_zero_f32_bits(sub0[0]),
            canonicalize_zero_f32_bits(sub0[1]),
        ];
        let s1 = [
            canonicalize_zero_f32_bits(sub1[0]),
            canonicalize_zero_f32_bits(sub1[1]),
        ];
        let odd_delayed = self.odd_delay[HB31_ODD_DELAY_LEN - 1];
        let out = eval_hb31_downsample_2ch(s0, &self.even_hist, odd_delayed);

        let mut i = HB31_HIST_LEN - 1;
        while i > 0 {
            self.even_hist[i] = self.even_hist[i - 1];
            i -= 1;
        }
        self.even_hist[0] = s0;

        let mut j = HB31_ODD_DELAY_LEN - 1;
        while j > 0 {
            self.odd_delay[j] = self.odd_delay[j - 1];
            j -= 1;
        }
        self.odd_delay[0] = s1;

        [
            canonicalize_zero_f32_bits(out[0]),
            canonicalize_zero_f32_bits(out[1]),
        ]
    }
}

/// Zero-allocation `60 B` (`align(4)`) `1x -> 2x` `1Ch` mono `31`-tap `HB31_LIVE` upsampler.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct HbFir31UpsamplerMono {
    /// Past `15` `1x`-rate mono samples `[x[n-1], ..., x[n-15]]`.
    pub hist: [f32; HB31_HIST_LEN],
}

const _: () = assert!(core::mem::size_of::<HbFir31UpsamplerMono>() == 60);
const _: () = assert!(core::mem::align_of::<HbFir31UpsamplerMono>() == 4);

impl Default for HbFir31UpsamplerMono {
    #[inline(always)]
    fn default() -> Self {
        Self::new()
    }
}

impl HbFir31UpsamplerMono {
    /// Creates a zero-initialized [`HbFir31UpsamplerMono`] at canonical `+0.0` equilibrium.
    #[inline(always)]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            hist: [0.0; HB31_HIST_LEN],
        }
    }

    /// Resets all delay slots to canonical `+0.0`.
    #[inline(always)]
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Steps one `1x` mono sample into two chronological `2x` mono samples `[sub0, sub1]`.
    #[inline(always)]
    pub fn step(&mut self, x_1x: f32) -> [f32; 2] {
        let out = eval_hb31_upsample_mono(x_1x, &self.hist);
        let mut idx = HB31_HIST_LEN - 1;
        while idx > 0 {
            self.hist[idx] = self.hist[idx - 1];
            idx -= 1;
        }
        self.hist[0] = canonicalize_zero_f32_bits(x_1x);
        [
            canonicalize_zero_f32_bits(out[0]),
            canonicalize_zero_f32_bits(out[1]),
        ]
    }
}

/// Zero-allocation `92 B` (`align(4)`) `2x -> 1x` `1Ch` mono `31`-tap `HB31_LIVE` downsampler
/// (`60 B + 92 B = 152 B` total `1Ch` mono hot L1D; `ref[arch.bounce.oversampling]`).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct HbFir31Downsampler1Ch {
    /// Past `15` even-phase `2x` mono samples `[sub0[n-1], ..., sub0[n-15]]`.
    pub even_hist: [f32; HB31_HIST_LEN],
    /// Past `8` odd-phase `2x` mono samples `[sub1[n-1], ..., sub1[n-8]]`.
    pub odd_delay: [f32; HB31_ODD_DELAY_LEN],
}

const _: () = assert!(core::mem::size_of::<HbFir31Downsampler1Ch>() == 92);
const _: () = assert!(core::mem::align_of::<HbFir31Downsampler1Ch>() == 4);
const _: () = assert!(
    core::mem::size_of::<HbFir31UpsamplerMono>() + core::mem::size_of::<HbFir31Downsampler1Ch>()
        == HB31_LIVE_1CH_BYTES
);

impl Default for HbFir31Downsampler1Ch {
    #[inline(always)]
    fn default() -> Self {
        Self::new()
    }
}

impl HbFir31Downsampler1Ch {
    /// Creates a zero-initialized [`HbFir31Downsampler1Ch`] at canonical `+0.0` equilibrium.
    #[inline(always)]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            even_hist: [0.0; HB31_HIST_LEN],
            odd_delay: [0.0; HB31_ODD_DELAY_LEN],
        }
    }

    /// Resets all even and odd delay histories to canonical `+0.0`.
    #[inline(always)]
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Decimates two chronological `2x` mono samples `(sub0, sub1)` into one `1x` sample.
    #[inline(always)]
    pub fn step(&mut self, sub0: f32, sub1: f32) -> f32 {
        let s0 = canonicalize_zero_f32_bits(sub0);
        let s1 = canonicalize_zero_f32_bits(sub1);
        let odd_delayed = self.odd_delay[HB31_ODD_DELAY_LEN - 1];
        let out = eval_hb31_downsample_1ch(s0, &self.even_hist, odd_delayed);

        let mut i = HB31_HIST_LEN - 1;
        while i > 0 {
            self.even_hist[i] = self.even_hist[i - 1];
            i -= 1;
        }
        self.even_hist[0] = s0;

        let mut j = HB31_ODD_DELAY_LEN - 1;
        while j > 0 {
            self.odd_delay[j] = self.odd_delay[j - 1];
            j -= 1;
        }
        self.odd_delay[0] = s1;

        canonicalize_zero_f32_bits(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simd::SONA_V5_LIVE_2X_PDC;
    use proptest::prelude::*;

    /// verify[arch.bounce.oversampling]
    /// verify[dsp.op-n.commuted.causality]
    #[test]
    fn test_hb31_live_exact_delay_symmetry_zero_dc_and_mono_stereo_0ulp_parity() {
        let mut up2 = HbFir31UpsamplerStereo::default();
        let mut dn2 = HbFir31Downsampler2Ch::default();
        let mut up1 = HbFir31UpsamplerMono::default();
        let mut dn1 = HbFir31Downsampler1Ch::default();

        // 1. Canonical +0.0 across -0.0, subnormals, NaN, and +-Inf.
        for &dirty in &[-0.0_f32, f32::from_bits(1), f32::NAN, f32::INFINITY] {
            let s2 = up2.step([dirty, dirty]);
            let y2 = dn2.step(s2[0], s2[1]);
            assert_eq!(y2.map(f32::to_bits), [0_u32; 2]);
            let s1 = up1.step(dirty);
            let y1 = dn1.step(s1[0], s1[1]);
            assert_eq!(y1.to_bits(), 0);
        }

        // 2. Impulse response: exact peak at 15 (1x), symmetric IR (0.000 deg dispersion),
        //    unity DC sum, and 0-ULP 2Ch == 1Ch parity.
        up2.reset();
        dn2.reset();
        up1.reset();
        dn1.reset();
        let mut ir = [0.0_f32; 40];
        for (n, dst) in ir.iter_mut().enumerate() {
            let x = if n == 0 { 1.0 } else { 0.0 };
            let s2 = up2.step([x, x]);
            let y2 = dn2.step(s2[0], s2[1]);
            let s1 = up1.step(x);
            let y1 = dn1.step(s1[0], s1[1]);
            assert_eq!(y2[0].to_bits(), y2[1].to_bits());
            assert_eq!(y2[0].to_bits(), y1.to_bits());
            *dst = y2[0];
        }
        let peak_idx = ir
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
            .expect("non-empty")
            .0;
        assert_eq!(peak_idx, HB31_DELAY_SAMPLES_1X);
        // Live 2x PDC (20) = HB31_LIVE up (7.5) + 4-S core (1.0) + DECIM47_LIVE down (11.5).
        assert_eq!(HB31_DELAY_SAMPLES_1X + 5, SONA_V5_LIVE_2X_PDC);
        for d in 1..=HB31_DELAY_SAMPLES_1X {
            assert!(
                (ir[HB31_DELAY_SAMPLES_1X - d] - ir[HB31_DELAY_SAMPLES_1X + d]).abs() < 1.0e-7,
                "HB31 IR asymmetry at d={d}"
            );
        }
        let ir_sum: f64 = ir.iter().map(|&v| f64::from(v)).sum();
        assert!((ir_sum - 1.0).abs() < 1.0e-6, "DC sum={ir_sum}");
    }

    proptest! {
        #[test]
        fn prop_hb31_mono_matches_centered_stereo_0ulp(
            xs in prop::collection::vec(-100.0_f32..100.0_f32, 48),
        ) {
            let mut up2 = HbFir31UpsamplerStereo::new();
            let mut dn2 = HbFir31Downsampler2Ch::new();
            let mut up1 = HbFir31UpsamplerMono::new();
            let mut dn1 = HbFir31Downsampler1Ch::new();
            for x in xs {
                let s2 = up2.step([x, x]);
                let y2 = dn2.step(s2[0], s2[1]);
                let s1 = up1.step(x);
                let y1 = dn1.step(s1[0], s1[1]);
                prop_assert_eq!(y2[0].to_bits(), y2[1].to_bits());
                prop_assert_eq!(y2[0].to_bits(), y1.to_bits());
            }
        }
    }
}
