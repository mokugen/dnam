//! `2Ch` stereo and `1Ch` mono half-band FIR downsamplers and mono upsamplers for `SONA v5.0`
//! `Master 4x/2x` (`HbFir63Downsampler2Ch` `376 B`, `HbFir23Downsampler2Ch` `136 B`) and gated
//! cold `Node 1` `m_core x <-> 1x` crossings (`HbFir15Downsampler2Ch` `88 B`, paired with
//! `HbFir15UpsamplerStereo` `56 B`; `ADR-0030`, `ref[arch.bounce.oversampling]`).
//!
//! Strictly `#![no_std]`, `#![forbid(unsafe_code)]`, zero `FDIV`/`FSQRT`/`IDIV`/`libm`, and
//! `spirv-unknown-naga-wgsl`-clean.

use crate::simd::{
    HB23_DN_ODD_TAPS_OUTER, HB23_ODD_TAP_COUNT, HB23_ODD_TAPS_OUTER, HB63_DN_ODD_TAPS_OUTER,
    HB63_ODD_TAP_COUNT, HB63_ODD_TAPS_OUTER, canonicalize_zero_f32_bits,
};

use super::master::{HB23_HIST_LEN, HB23_ODD_DELAY_LEN, HB63_HIST_LEN, HB63_ODD_DELAY_LEN};
use super::{HB15_HIST_LEN, HB15_ODD_DELAY_LEN, eval_hb15_downsample_stereo};

/// Evaluates stateless `2x -> 1x` `63`-tap Kaiser `HB-FIR` decimation for `2Ch` stereo `[L, R]`.
#[inline(always)]
#[must_use]
pub fn eval_hb63_downsample_2ch(
    sub0: [f32; 2],
    even_hist: &[[f32; 2]; HB63_HIST_LEN],
    odd_delayed: [f32; 2],
) -> [f32; 2] {
    let d = HB63_DN_ODD_TAPS_OUTER;
    let mut out_l = 0.5 * odd_delayed[0] + d[0] * (sub0[0] + even_hist[HB63_HIST_LEN - 1][0]);
    let mut out_r = 0.5 * odd_delayed[1] + d[0] * (sub0[1] + even_hist[HB63_HIST_LEN - 1][1]);
    let mut k = 1_usize;
    while k < HB63_ODD_TAP_COUNT {
        let a = &even_hist[k - 1];
        let b = &even_hist[HB63_HIST_LEN - 1 - k];
        out_l += d[k] * (a[0] + b[0]);
        out_r += d[k] * (a[1] + b[1]);
        k += 1;
    }
    [out_l, out_r]
}

/// Evaluates stateless `4x -> 2x` `23`-tap Remez `HB-FIR` decimation for `2Ch` stereo `[L, R]`.
#[inline(always)]
#[must_use]
pub fn eval_hb23_downsample_2ch(
    sub0: [f32; 2],
    even_hist: &[[f32; 2]; HB23_HIST_LEN],
    odd_delayed: [f32; 2],
) -> [f32; 2] {
    let d = HB23_DN_ODD_TAPS_OUTER;
    let mut out_l = 0.5 * odd_delayed[0] + d[0] * (sub0[0] + even_hist[HB23_HIST_LEN - 1][0]);
    let mut out_r = 0.5 * odd_delayed[1] + d[0] * (sub0[1] + even_hist[HB23_HIST_LEN - 1][1]);
    let mut k = 1_usize;
    while k < HB23_ODD_TAP_COUNT {
        let a = &even_hist[k - 1];
        let b = &even_hist[HB23_HIST_LEN - 1 - k];
        out_l += d[k] * (a[0] + b[0]);
        out_r += d[k] * (a[1] + b[1]);
        k += 1;
    }
    [out_l, out_r]
}

/// Zero-allocation `376 B` (`align(4)`) `2x -> 1x` `2Ch` stereo `63`-tap Kaiser `HB-FIR`
/// downsampler (`ref[arch.bounce.oversampling]`).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct HbFir63Downsampler2Ch {
    /// Past `31` even-phase `2x` stereo frames `[sub0[n-1], ..., sub0[n-31]]`.
    pub even_hist: [[f32; 2]; HB63_HIST_LEN],
    /// Past `16` odd-phase `2x` stereo frames `[sub1[n-1], ..., sub1[n-16]]`.
    pub odd_delay: [[f32; 2]; HB63_ODD_DELAY_LEN],
}

const _: () = assert!(core::mem::size_of::<HbFir63Downsampler2Ch>() == 376);
const _: () = assert!(core::mem::align_of::<HbFir63Downsampler2Ch>() == 4);

impl Default for HbFir63Downsampler2Ch {
    #[inline(always)]
    fn default() -> Self {
        Self::new()
    }
}

impl HbFir63Downsampler2Ch {
    /// Creates a zero-initialized [`HbFir63Downsampler2Ch`] at canonical `+0.0` equilibrium.
    #[inline(always)]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            even_hist: [[0.0; 2]; HB63_HIST_LEN],
            odd_delay: [[0.0; 2]; HB63_ODD_DELAY_LEN],
        }
    }

    /// Resets all delay histories to canonical `+0.0`.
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
        let odd_delayed = self.odd_delay[HB63_ODD_DELAY_LEN - 1];
        let out = eval_hb63_downsample_2ch(s0, &self.even_hist, odd_delayed);

        let mut i = HB63_HIST_LEN - 1;
        while i > 0 {
            self.even_hist[i] = self.even_hist[i - 1];
            i -= 1;
        }
        self.even_hist[0] = s0;

        let mut j = HB63_ODD_DELAY_LEN - 1;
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

/// Zero-allocation `136 B` (`align(4)`) `4x -> 2x` `2Ch` stereo `23`-tap Remez `HB-FIR`
/// downsampler (`ref[arch.bounce.oversampling]`).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct HbFir23Downsampler2Ch {
    /// Past `11` even-phase `4x` stereo frames `[sub0[n-1], ..., sub0[n-11]]`.
    pub even_hist: [[f32; 2]; HB23_HIST_LEN],
    /// Past `6` odd-phase `4x` stereo frames `[sub1[n-1], ..., sub1[n-6]]`.
    pub odd_delay: [[f32; 2]; HB23_ODD_DELAY_LEN],
}

const _: () = assert!(core::mem::size_of::<HbFir23Downsampler2Ch>() == 136);
const _: () = assert!(core::mem::align_of::<HbFir23Downsampler2Ch>() == 4);

impl Default for HbFir23Downsampler2Ch {
    #[inline(always)]
    fn default() -> Self {
        Self::new()
    }
}

impl HbFir23Downsampler2Ch {
    /// Creates a zero-initialized [`HbFir23Downsampler2Ch`] at canonical `+0.0` equilibrium.
    #[inline(always)]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            even_hist: [[0.0; 2]; HB23_HIST_LEN],
            odd_delay: [[0.0; 2]; HB23_ODD_DELAY_LEN],
        }
    }

    /// Resets all delay histories to canonical `+0.0`.
    #[inline(always)]
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Decimates two chronological `4x` stereo `[L, R]` frames `(sub0, sub1)` into one `2x` frame.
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
        let odd_delayed = self.odd_delay[HB23_ODD_DELAY_LEN - 1];
        let out = eval_hb23_downsample_2ch(s0, &self.even_hist, odd_delayed);

        let mut i = HB23_HIST_LEN - 1;
        while i > 0 {
            self.even_hist[i] = self.even_hist[i - 1];
            i -= 1;
        }
        self.even_hist[0] = s0;

        let mut j = HB23_ODD_DELAY_LEN - 1;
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

/// Zero-allocation `88 B` (`align(4)`) `2x -> 1x` `2Ch` stereo `15`-tap `HB-FIR` downsampler
/// for gated cold `Node 1` `m_core x <-> 1x` crossings (`ref[arch.pillars.universal-black-box]`).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct HbFir15Downsampler2Ch {
    /// Past `7` even-phase `2x` stereo frames `[sub0[n-1], ..., sub0[n-7]]`.
    pub even_hist: [[f32; 2]; HB15_HIST_LEN],
    /// Past `4` odd-phase `2x` stereo frames `[sub1[n-1], ..., sub1[n-4]]`.
    pub odd_delay: [[f32; 2]; HB15_ODD_DELAY_LEN],
}

const _: () = assert!(core::mem::size_of::<HbFir15Downsampler2Ch>() == 88);
const _: () = assert!(core::mem::align_of::<HbFir15Downsampler2Ch>() == 4);

impl Default for HbFir15Downsampler2Ch {
    #[inline(always)]
    fn default() -> Self {
        Self::new()
    }
}

impl HbFir15Downsampler2Ch {
    /// Creates a zero-initialized [`HbFir15Downsampler2Ch`] at canonical `+0.0` equilibrium.
    #[inline(always)]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            even_hist: [[0.0; 2]; HB15_HIST_LEN],
            odd_delay: [[0.0; 2]; HB15_ODD_DELAY_LEN],
        }
    }

    /// Resets all delay histories to canonical `+0.0`.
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
        let odd_delayed = self.odd_delay[HB15_ODD_DELAY_LEN - 1];
        let out = eval_hb15_downsample_stereo(s0, &self.even_hist, odd_delayed);

        let mut i = HB15_HIST_LEN - 1;
        while i > 0 {
            self.even_hist[i] = self.even_hist[i - 1];
            i -= 1;
        }
        self.even_hist[0] = s0;

        let mut j = HB15_ODD_DELAY_LEN - 1;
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

/// Zero-allocation `124 B` (`align(4)`) `1x -> 2x` `1Ch` mono `63`-tap Kaiser `HB-FIR` upsampler.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct HbFir63UpsamplerMono {
    /// Past `31` `1x`-rate mono samples `[x[n-1], ..., x[n-31]]`.
    pub hist: [f32; HB63_HIST_LEN],
}

const _: () = assert!(core::mem::size_of::<HbFir63UpsamplerMono>() == 124);
const _: () = assert!(core::mem::align_of::<HbFir63UpsamplerMono>() == 4);

impl Default for HbFir63UpsamplerMono {
    #[inline(always)]
    fn default() -> Self {
        Self::new()
    }
}

impl HbFir63UpsamplerMono {
    /// Creates a zero-initialized [`HbFir63UpsamplerMono`].
    #[inline(always)]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            hist: [0.0; HB63_HIST_LEN],
        }
    }

    /// Resets delay history to canonical `+0.0`.
    #[inline(always)]
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Steps one `1x` mono sample into two chronological `2x` mono samples `[sub0, sub1]`.
    #[inline(always)]
    pub fn step(&mut self, x_1x: f32) -> [f32; 2] {
        let t = HB63_ODD_TAPS_OUTER;
        let x = canonicalize_zero_f32_bits(x_1x);
        let mut s0 = t[0] * (x + self.hist[HB63_HIST_LEN - 1]);
        let mut k = 1_usize;
        while k < HB63_ODD_TAP_COUNT {
            s0 += t[k] * (self.hist[k - 1] + self.hist[HB63_HIST_LEN - 1 - k]);
            k += 1;
        }
        let s1 = self.hist[HB63_ODD_TAP_COUNT - 2];
        let mut idx = HB63_HIST_LEN - 1;
        while idx > 0 {
            self.hist[idx] = self.hist[idx - 1];
            idx -= 1;
        }
        self.hist[0] = x;
        [
            canonicalize_zero_f32_bits(s0),
            canonicalize_zero_f32_bits(s1),
        ]
    }
}

/// Zero-allocation `188 B` (`align(4)`) `2x -> 1x` `1Ch` mono `63`-tap Kaiser `HB-FIR` downsampler.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct HbFir63Downsampler1Ch {
    /// Past `31` even-phase `2x` mono samples.
    pub even_hist: [f32; HB63_HIST_LEN],
    /// Past `16` odd-phase `2x` mono samples.
    pub odd_delay: [f32; HB63_ODD_DELAY_LEN],
}

const _: () = assert!(core::mem::size_of::<HbFir63Downsampler1Ch>() == 188);
const _: () = assert!(core::mem::align_of::<HbFir63Downsampler1Ch>() == 4);

impl Default for HbFir63Downsampler1Ch {
    #[inline(always)]
    fn default() -> Self {
        Self::new()
    }
}

impl HbFir63Downsampler1Ch {
    /// Creates a zero-initialized [`HbFir63Downsampler1Ch`].
    #[inline(always)]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            even_hist: [0.0; HB63_HIST_LEN],
            odd_delay: [0.0; HB63_ODD_DELAY_LEN],
        }
    }

    /// Resets delay histories to canonical `+0.0`.
    #[inline(always)]
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Decimates two chronological `2x` mono samples `(sub0, sub1)` into one `1x` sample.
    #[inline(always)]
    pub fn step(&mut self, sub0: f32, sub1: f32) -> f32 {
        let d = HB63_DN_ODD_TAPS_OUTER;
        let s0 = canonicalize_zero_f32_bits(sub0);
        let s1 = canonicalize_zero_f32_bits(sub1);
        let mut out = 0.5 * self.odd_delay[HB63_ODD_DELAY_LEN - 1]
            + d[0] * (s0 + self.even_hist[HB63_HIST_LEN - 1]);
        let mut k = 1_usize;
        while k < HB63_ODD_TAP_COUNT {
            out += d[k] * (self.even_hist[k - 1] + self.even_hist[HB63_HIST_LEN - 1 - k]);
            k += 1;
        }
        let mut i = HB63_HIST_LEN - 1;
        while i > 0 {
            self.even_hist[i] = self.even_hist[i - 1];
            i -= 1;
        }
        self.even_hist[0] = s0;
        let mut j = HB63_ODD_DELAY_LEN - 1;
        while j > 0 {
            self.odd_delay[j] = self.odd_delay[j - 1];
            j -= 1;
        }
        self.odd_delay[0] = s1;
        canonicalize_zero_f32_bits(out)
    }
}

/// Zero-allocation `44 B` (`align(4)`) `2x -> 4x` `1Ch` mono `23`-tap Remez `HB-FIR` upsampler.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct HbFir23UpsamplerMono {
    /// Past `11` `2x`-rate mono samples.
    pub hist: [f32; HB23_HIST_LEN],
}

const _: () = assert!(core::mem::size_of::<HbFir23UpsamplerMono>() == 44);
const _: () = assert!(core::mem::align_of::<HbFir23UpsamplerMono>() == 4);

impl Default for HbFir23UpsamplerMono {
    #[inline(always)]
    fn default() -> Self {
        Self::new()
    }
}

impl HbFir23UpsamplerMono {
    /// Creates a zero-initialized [`HbFir23UpsamplerMono`].
    #[inline(always)]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            hist: [0.0; HB23_HIST_LEN],
        }
    }

    /// Resets delay history to canonical `+0.0`.
    #[inline(always)]
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Steps one `2x` mono sample into two chronological `4x` mono samples `[sub0, sub1]`.
    #[inline(always)]
    pub fn step(&mut self, x_2x: f32) -> [f32; 2] {
        let t = HB23_ODD_TAPS_OUTER;
        let x = canonicalize_zero_f32_bits(x_2x);
        let mut s0 = t[0] * (x + self.hist[HB23_HIST_LEN - 1]);
        let mut k = 1_usize;
        while k < HB23_ODD_TAP_COUNT {
            s0 += t[k] * (self.hist[k - 1] + self.hist[HB23_HIST_LEN - 1 - k]);
            k += 1;
        }
        let s1 = self.hist[HB23_ODD_TAP_COUNT - 2];
        let mut idx = HB23_HIST_LEN - 1;
        while idx > 0 {
            self.hist[idx] = self.hist[idx - 1];
            idx -= 1;
        }
        self.hist[0] = x;
        [
            canonicalize_zero_f32_bits(s0),
            canonicalize_zero_f32_bits(s1),
        ]
    }
}

/// Zero-allocation `68 B` (`align(4)`) `4x -> 2x` `1Ch` mono `23`-tap Remez `HB-FIR` downsampler.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct HbFir23Downsampler1Ch {
    /// Past `11` even-phase `4x` mono samples.
    pub even_hist: [f32; HB23_HIST_LEN],
    /// Past `6` odd-phase `4x` mono samples.
    pub odd_delay: [f32; HB23_ODD_DELAY_LEN],
}

const _: () = assert!(core::mem::size_of::<HbFir23Downsampler1Ch>() == 68);
const _: () = assert!(core::mem::align_of::<HbFir23Downsampler1Ch>() == 4);

impl Default for HbFir23Downsampler1Ch {
    #[inline(always)]
    fn default() -> Self {
        Self::new()
    }
}

impl HbFir23Downsampler1Ch {
    /// Creates a zero-initialized [`HbFir23Downsampler1Ch`].
    #[inline(always)]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            even_hist: [0.0; HB23_HIST_LEN],
            odd_delay: [0.0; HB23_ODD_DELAY_LEN],
        }
    }

    /// Resets delay histories to canonical `+0.0`.
    #[inline(always)]
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Decimates two chronological `4x` mono samples `(sub0, sub1)` into one `2x` sample.
    #[inline(always)]
    pub fn step(&mut self, sub0: f32, sub1: f32) -> f32 {
        let d = HB23_DN_ODD_TAPS_OUTER;
        let s0 = canonicalize_zero_f32_bits(sub0);
        let s1 = canonicalize_zero_f32_bits(sub1);
        let mut out = 0.5 * self.odd_delay[HB23_ODD_DELAY_LEN - 1]
            + d[0] * (s0 + self.even_hist[HB23_HIST_LEN - 1]);
        let mut k = 1_usize;
        while k < HB23_ODD_TAP_COUNT {
            out += d[k] * (self.even_hist[k - 1] + self.even_hist[HB23_HIST_LEN - 1 - k]);
            k += 1;
        }
        let mut i = HB23_HIST_LEN - 1;
        while i > 0 {
            self.even_hist[i] = self.even_hist[i - 1];
            i -= 1;
        }
        self.even_hist[0] = s0;
        let mut j = HB23_ODD_DELAY_LEN - 1;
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
    use crate::simd::{SONA_V5_MASTER_2X_PDC, SONA_V5_MASTER_4X_PDC};
    use crate::sona_core::os2x_hbfir::{
        HB15_DELAY_SAMPLES_1X, HbFir15UpsamplerStereo, HbFir23UpsamplerStereo,
        HbFir63UpsamplerStereo,
    };

    /// verify[arch.bounce.oversampling]
    #[test]
    fn test_2ch_and_1ch_master_and_node1_downsamplers_exact_delay_and_0ulp_parity() {
        // 1. Node 1 cold HB15 2Ch round-trip (delay = 7, Zero-DC +0.0).
        let mut up15 = HbFir15UpsamplerStereo::default();
        let mut dn15 = HbFir15Downsampler2Ch::default();
        assert_eq!(
            dn15.step([-0.0, f32::NAN], [f32::INFINITY, -0.0])
                .map(f32::to_bits),
            [0, 0]
        );
        up15.reset();
        dn15.reset();
        let mut ir15 = [0.0_f32; 20];
        for (n, dst) in ir15.iter_mut().enumerate() {
            let x = if n == 0 { 1.0 } else { 0.0 };
            let s = up15.step([x, -0.5 * x]);
            let y = dn15.step(s[0], s[1]);
            assert!((y[1] + 0.5 * y[0]).abs() < 1.0e-7);
            *dst = y[0];
        }
        let peak15 = ir15
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
            .expect("non-empty")
            .0;
        assert_eq!(peak15, HB15_DELAY_SAMPLES_1X);

        // 2. Master 4x 2Ch vs 1Ch mono 0-ULP parity and exact peak at 37 (+1 core = 38 PDC).
        let mut up63_2 = HbFir63UpsamplerStereo::default();
        let mut dn63_2 = HbFir63Downsampler2Ch::default();
        let mut up23_2 = HbFir23UpsamplerStereo::default();
        let mut dn23_2 = HbFir23Downsampler2Ch::default();
        let mut up63_1 = HbFir63UpsamplerMono::default();
        let mut dn63_1 = HbFir63Downsampler1Ch::default();
        let mut up23_1 = HbFir23UpsamplerMono::default();
        let mut dn23_1 = HbFir23Downsampler1Ch::default();

        up63_2.reset();
        dn63_2.reset();
        up23_2.reset();
        dn23_2.reset();
        up63_1.reset();
        dn63_1.reset();
        up23_1.reset();
        dn23_1.reset();

        let mut z2_st = [0.0_f32; 2];
        let mut z2_mo = 0.0_f32;
        let mut ir4 = [0.0_f32; 96];
        for (n, dst) in ir4.iter_mut().enumerate() {
            let x = if n == 0 { 1.0 } else { 0.0 };
            let s2_st = up63_2.step([x, x]);
            let d2a_st = z2_st;
            let d2b_st = s2_st[0];
            z2_st = s2_st[1];
            let s4a_st = up23_2.step(d2a_st);
            let s4b_st = up23_2.step(d2b_st);
            let y2a_st = dn23_2.step(s4a_st[0], s4a_st[1]);
            let y2b_st = dn23_2.step(s4b_st[0], s4b_st[1]);
            let y1_st = dn63_2.step(y2a_st, y2b_st);

            let s2_mo = up63_1.step(x);
            let d2a_mo = z2_mo;
            let d2b_mo = s2_mo[0];
            z2_mo = s2_mo[1];
            let s4a_mo = up23_1.step(d2a_mo);
            let s4b_mo = up23_1.step(d2b_mo);
            let y2a_mo = dn23_1.step(s4a_mo[0], s4a_mo[1]);
            let y2b_mo = dn23_1.step(s4b_mo[0], s4b_mo[1]);
            let y1_mo = dn63_1.step(y2a_mo, y2b_mo);

            assert_eq!(y1_st[0].to_bits(), y1_st[1].to_bits());
            assert_eq!(y1_st[0].to_bits(), y1_mo.to_bits());
            *dst = y1_st[0];
        }
        let peak4 = ir4
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
            .expect("non-empty")
            .0;
        assert_eq!(peak4 + 1, SONA_V5_MASTER_4X_PDC);

        // Master 2x (HB63 alone): peak at 31 (+1 core = 32 PDC).
        up63_2.reset();
        dn63_2.reset();
        let mut ir2 = [0.0_f32; 72];
        for (n, dst) in ir2.iter_mut().enumerate() {
            let x = if n == 0 { 1.0 } else { 0.0 };
            let s2 = up63_2.step([x, x]);
            let y1 = dn63_2.step(s2[0], s2[1]);
            *dst = y1[0];
        }
        let peak2 = ir2
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
            .expect("non-empty")
            .0;
        assert_eq!(peak2 + 1, SONA_V5_MASTER_2X_PDC);
    }
}
