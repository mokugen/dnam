//! Sinc-equalized Type-I symmetric FIR `2x -> 1x` downsamplers (`DECIM47_LIVE` `368 B` 2Ch /
//! `184 B` 1Ch; `DECIM63_MASTER` `496 B` 2Ch / `248 B` 1Ch) and `352.8..384 kHz` 3-tap post-core
//! sharpeners (`Sharpener3Stereo` `16 B` / `Sharpener3Mono` `8 B`; `ADR-0030`,
//! `ref[arch.bounce.oversampling]`, `ref[dsp.router.signal-flow]`).
//!
//! Strictly `#![no_std]`, `#![forbid(unsafe_code)]`, zero `FDIV`/`FSQRT`/`IDIV`/`libm`, and
//! `spirv-unknown-naga-wgsl`-clean.

use crate::simd::{
    DECIM47_CENTER_TAPS, DECIM47_EVEN_PAIR_COUNT, DECIM47_EVEN_PAIRS_OUTER, DECIM47_HALF_ORDER,
    DECIM47_ODD_PAIR_COUNT, DECIM47_ODD_PAIRS_OUTER, DECIM47_TABLE_COUNT, DECIM63_CENTER_TAPS,
    DECIM63_EVEN_PAIR_COUNT, DECIM63_EVEN_PAIRS_OUTER, DECIM63_HALF_ORDER, DECIM63_ODD_PAIR_COUNT,
    DECIM63_ODD_PAIRS_OUTER, DECIM63_TABLE_COUNT, SHARP3_ALPHA_TABLES, SHARP3_TABLE_COUNT,
    canonicalize_zero_f32_bits,
};

/// Past `1x`-frame history length for `DECIM47_LIVE` (`23` frames per phase = `46` `2x` samples).
pub const DECIM47_HIST_LEN: usize = DECIM47_HALF_ORDER;
/// Center tap index in `odd_hist` for `DECIM47_LIVE` (`odd_hist[11] == sub1[n - 12]`).
pub const DECIM47_ODD_CENTER_IDX: usize = DECIM47_EVEN_PAIR_COUNT;
/// Total `2Ch` stereo `Live 2x` (`HB31_LIVE` up `120 B` + `DECIM47_LIVE` down `368 B`) bytes (`488 B`).
pub const DECIM47_LIVE_2CH_BYTES: usize = 488;
/// Total `1Ch` mono `Live 2x` (`HB31_LIVE` up `60 B` + `DECIM47_LIVE` down `184 B`) bytes (`244 B`).
pub const DECIM47_LIVE_1CH_BYTES: usize = 244;

/// Past `1x`-frame history length for `DECIM63_MASTER` (`31` frames per phase = `62` `2x` samples).
pub const DECIM63_HIST_LEN: usize = DECIM63_HALF_ORDER;
/// Center tap index in `odd_hist` for `DECIM63_MASTER` (`odd_hist[15] == sub1[n - 16]`).
pub const DECIM63_ODD_CENTER_IDX: usize = DECIM63_EVEN_PAIR_COUNT;

const _: () = assert!(DECIM47_HIST_LEN == 23 && DECIM47_ODD_CENTER_IDX == 11);
const _: () = assert!(DECIM63_HIST_LEN == 31 && DECIM63_ODD_CENTER_IDX == 15);

/// Evaluates stateless `2x -> 1x` `47`-tap `DECIM47_LIVE` decimation for `2Ch` stereo `[L, R]`
/// using rate-bracketed table `table_idx in 0..3` (`0 = 44.1k`, `1 = 48k`, `2 = >=88.2k`).
#[inline(always)]
#[must_use]
pub fn eval_decim47_downsample_2ch(
    sub0: [f32; 2],
    even_hist: &[[f32; 2]; DECIM47_HIST_LEN],
    odd_hist: &[[f32; 2]; DECIM47_HIST_LEN],
    table_idx: usize,
) -> [f32; 2] {
    let idx = if table_idx < DECIM47_TABLE_COUNT {
        table_idx
    } else {
        DECIM47_TABLE_COUNT - 1
    };
    let h0 = DECIM47_CENTER_TAPS[idx];
    let odd_t = &DECIM47_ODD_PAIRS_OUTER[idx];
    let even_t = &DECIM47_EVEN_PAIRS_OUTER[idx];

    let mut out_l = h0 * odd_hist[DECIM47_ODD_CENTER_IDX][0]
        + odd_t[0] * (sub0[0] + even_hist[DECIM47_HIST_LEN - 1][0]);
    let mut out_r = h0 * odd_hist[DECIM47_ODD_CENTER_IDX][1]
        + odd_t[0] * (sub0[1] + even_hist[DECIM47_HIST_LEN - 1][1]);

    let mut k = 1_usize;
    while k < DECIM47_ODD_PAIR_COUNT {
        let a = &even_hist[k - 1];
        let b = &even_hist[DECIM47_HIST_LEN - 1 - k];
        out_l += odd_t[k] * (a[0] + b[0]);
        out_r += odd_t[k] * (a[1] + b[1]);
        k += 1;
    }

    let mut j = 0_usize;
    while j < DECIM47_EVEN_PAIR_COUNT {
        let a = &odd_hist[j];
        let b = &odd_hist[DECIM47_HIST_LEN - 1 - j];
        out_l += even_t[j] * (a[0] + b[0]);
        out_r += even_t[j] * (a[1] + b[1]);
        j += 1;
    }
    [out_l, out_r]
}

/// Evaluates stateless `2x -> 1x` `47`-tap `DECIM47_LIVE` decimation for `1Ch` mono
/// (`0-ULP` bit-identical to [`eval_decim47_downsample_2ch`] when `L == R`).
#[inline(always)]
#[must_use]
pub fn eval_decim47_downsample_1ch(
    sub0: f32,
    even_hist: &[f32; DECIM47_HIST_LEN],
    odd_hist: &[f32; DECIM47_HIST_LEN],
    table_idx: usize,
) -> f32 {
    let idx = if table_idx < DECIM47_TABLE_COUNT {
        table_idx
    } else {
        DECIM47_TABLE_COUNT - 1
    };
    let h0 = DECIM47_CENTER_TAPS[idx];
    let odd_t = &DECIM47_ODD_PAIRS_OUTER[idx];
    let even_t = &DECIM47_EVEN_PAIRS_OUTER[idx];

    let mut out =
        h0 * odd_hist[DECIM47_ODD_CENTER_IDX] + odd_t[0] * (sub0 + even_hist[DECIM47_HIST_LEN - 1]);
    let mut k = 1_usize;
    while k < DECIM47_ODD_PAIR_COUNT {
        out += odd_t[k] * (even_hist[k - 1] + even_hist[DECIM47_HIST_LEN - 1 - k]);
        k += 1;
    }
    let mut j = 0_usize;
    while j < DECIM47_EVEN_PAIR_COUNT {
        out += even_t[j] * (odd_hist[j] + odd_hist[DECIM47_HIST_LEN - 1 - j]);
        j += 1;
    }
    out
}

/// Evaluates stateless `2x -> 1x` `63`-tap `DECIM63_MASTER` decimation for `2Ch` stereo `[L, R]`
/// using table `table_idx in 0..4` (`0 = 4x 44.1k`, `1 = 4x 48k`, `2 = 4x 88.2..96k`, `3 = 2x 176.4..192k`).
#[inline(always)]
#[must_use]
pub fn eval_decim63_downsample_2ch(
    sub0: [f32; 2],
    even_hist: &[[f32; 2]; DECIM63_HIST_LEN],
    odd_hist: &[[f32; 2]; DECIM63_HIST_LEN],
    table_idx: usize,
) -> [f32; 2] {
    let idx = if table_idx < DECIM63_TABLE_COUNT {
        table_idx
    } else {
        DECIM63_TABLE_COUNT - 1
    };
    let h0 = DECIM63_CENTER_TAPS[idx];
    let odd_t = &DECIM63_ODD_PAIRS_OUTER[idx];
    let even_t = &DECIM63_EVEN_PAIRS_OUTER[idx];

    let mut out_l = h0 * odd_hist[DECIM63_ODD_CENTER_IDX][0]
        + odd_t[0] * (sub0[0] + even_hist[DECIM63_HIST_LEN - 1][0]);
    let mut out_r = h0 * odd_hist[DECIM63_ODD_CENTER_IDX][1]
        + odd_t[0] * (sub0[1] + even_hist[DECIM63_HIST_LEN - 1][1]);

    let mut k = 1_usize;
    while k < DECIM63_ODD_PAIR_COUNT {
        let a = &even_hist[k - 1];
        let b = &even_hist[DECIM63_HIST_LEN - 1 - k];
        out_l += odd_t[k] * (a[0] + b[0]);
        out_r += odd_t[k] * (a[1] + b[1]);
        k += 1;
    }

    let mut j = 0_usize;
    while j < DECIM63_EVEN_PAIR_COUNT {
        let a = &odd_hist[j];
        let b = &odd_hist[DECIM63_HIST_LEN - 1 - j];
        out_l += even_t[j] * (a[0] + b[0]);
        out_r += even_t[j] * (a[1] + b[1]);
        j += 1;
    }
    [out_l, out_r]
}

/// Evaluates stateless `2x -> 1x` `63`-tap `DECIM63_MASTER` decimation for `1Ch` mono
/// (`0-ULP` bit-identical to [`eval_decim63_downsample_2ch`] when `L == R`).
#[inline(always)]
#[must_use]
pub fn eval_decim63_downsample_1ch(
    sub0: f32,
    even_hist: &[f32; DECIM63_HIST_LEN],
    odd_hist: &[f32; DECIM63_HIST_LEN],
    table_idx: usize,
) -> f32 {
    let idx = if table_idx < DECIM63_TABLE_COUNT {
        table_idx
    } else {
        DECIM63_TABLE_COUNT - 1
    };
    let h0 = DECIM63_CENTER_TAPS[idx];
    let odd_t = &DECIM63_ODD_PAIRS_OUTER[idx];
    let even_t = &DECIM63_EVEN_PAIRS_OUTER[idx];

    let mut out =
        h0 * odd_hist[DECIM63_ODD_CENTER_IDX] + odd_t[0] * (sub0 + even_hist[DECIM63_HIST_LEN - 1]);
    let mut k = 1_usize;
    while k < DECIM63_ODD_PAIR_COUNT {
        out += odd_t[k] * (even_hist[k - 1] + even_hist[DECIM63_HIST_LEN - 1 - k]);
        k += 1;
    }
    let mut j = 0_usize;
    while j < DECIM63_EVEN_PAIR_COUNT {
        out += even_t[j] * (odd_hist[j] + odd_hist[DECIM63_HIST_LEN - 1 - j]);
        j += 1;
    }
    out
}

/// Evaluates stateless 3-tap symmetric sharpener `y = x[n-1] + a * (2*x[n-1] - (x[n] + x[n-2]))`
/// for `2Ch` stereo `[L, R]` (`0-ULP` exact unity DC, `+1.0` sample delay).
#[inline(always)]
#[must_use]
pub fn eval_sharpener3_stereo(
    x_curr: [f32; 2],
    x_prev1: [f32; 2],
    x_prev2: [f32; 2],
    table_idx: usize,
) -> [f32; 2] {
    let idx = if table_idx < SHARP3_TABLE_COUNT {
        table_idx
    } else {
        SHARP3_TABLE_COUNT - 1
    };
    let a = SHARP3_ALPHA_TABLES[idx];
    let l = x_prev1[0] + a * ((x_prev1[0] + x_prev1[0]) - (x_curr[0] + x_prev2[0]));
    let r = x_prev1[1] + a * ((x_prev1[1] + x_prev1[1]) - (x_curr[1] + x_prev2[1]));
    [l, r]
}

/// Evaluates stateless 3-tap symmetric sharpener for `1Ch` mono (`0-ULP` parity with stereo).
#[inline(always)]
#[must_use]
pub fn eval_sharpener3_mono(x_curr: f32, x_prev1: f32, x_prev2: f32, table_idx: usize) -> f32 {
    let idx = if table_idx < SHARP3_TABLE_COUNT {
        table_idx
    } else {
        SHARP3_TABLE_COUNT - 1
    };
    let a = SHARP3_ALPHA_TABLES[idx];
    x_prev1 + a * ((x_prev1 + x_prev1) - (x_curr + x_prev2))
}

/// Zero-allocation `368 B` (`align(4)`) `2x -> 1x` `2Ch` stereo `47`-tap `DECIM47_LIVE`
/// sinc-equalized downsampler (`ref[arch.bounce.oversampling]`).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Decim47Downsampler2Ch {
    /// Past `23` even-phase `2x` stereo frames `[sub0[n-1], ..., sub0[n-23]]`.
    pub even_hist: [[f32; 2]; DECIM47_HIST_LEN],
    /// Past `23` odd-phase `2x` stereo frames `[sub1[n-1], ..., sub1[n-23]]`.
    pub odd_hist: [[f32; 2]; DECIM47_HIST_LEN],
}

const _: () = assert!(core::mem::size_of::<Decim47Downsampler2Ch>() == 368);
const _: () = assert!(core::mem::align_of::<Decim47Downsampler2Ch>() == 4);

impl Default for Decim47Downsampler2Ch {
    #[inline(always)]
    fn default() -> Self {
        Self::new()
    }
}

impl Decim47Downsampler2Ch {
    /// Creates a zero-initialized [`Decim47Downsampler2Ch`] at canonical `+0.0` equilibrium.
    #[inline(always)]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            even_hist: [[0.0; 2]; DECIM47_HIST_LEN],
            odd_hist: [[0.0; 2]; DECIM47_HIST_LEN],
        }
    }

    /// Resets all delay slots to canonical `+0.0`.
    #[inline(always)]
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Decimates two chronological `2x` stereo frames `(sub0, sub1)` into one `1x` frame
    /// using rate-bracketed table `table_idx in 0..3`.
    #[inline(always)]
    pub fn step_with_table(
        &mut self,
        sub0: [f32; 2],
        sub1: [f32; 2],
        table_idx: usize,
    ) -> [f32; 2] {
        let s0 = [
            canonicalize_zero_f32_bits(sub0[0]),
            canonicalize_zero_f32_bits(sub0[1]),
        ];
        let s1 = [
            canonicalize_zero_f32_bits(sub1[0]),
            canonicalize_zero_f32_bits(sub1[1]),
        ];
        let out = eval_decim47_downsample_2ch(s0, &self.even_hist, &self.odd_hist, table_idx);

        let mut i = DECIM47_HIST_LEN - 1;
        while i > 0 {
            self.even_hist[i] = self.even_hist[i - 1];
            self.odd_hist[i] = self.odd_hist[i - 1];
            i -= 1;
        }
        self.even_hist[0] = s0;
        self.odd_hist[0] = s1;

        [
            canonicalize_zero_f32_bits(out[0]),
            canonicalize_zero_f32_bits(out[1]),
        ]
    }
}

/// Zero-allocation `184 B` (`align(4)`) `2x -> 1x` `1Ch` mono `47`-tap `DECIM47_LIVE`
/// sinc-equalized downsampler (`0-ULP` parity with [`Decim47Downsampler2Ch`]).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Decim47Downsampler1Ch {
    /// Past `23` even-phase `2x` mono samples `[sub0[n-1], ..., sub0[n-23]]`.
    pub even_hist: [f32; DECIM47_HIST_LEN],
    /// Past `23` odd-phase `2x` mono samples `[sub1[n-1], ..., sub1[n-23]]`.
    pub odd_hist: [f32; DECIM47_HIST_LEN],
}

const _: () = assert!(core::mem::size_of::<Decim47Downsampler1Ch>() == 184);
const _: () = assert!(core::mem::align_of::<Decim47Downsampler1Ch>() == 4);

impl Default for Decim47Downsampler1Ch {
    #[inline(always)]
    fn default() -> Self {
        Self::new()
    }
}

impl Decim47Downsampler1Ch {
    /// Creates a zero-initialized [`Decim47Downsampler1Ch`] at canonical `+0.0` equilibrium.
    #[inline(always)]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            even_hist: [0.0; DECIM47_HIST_LEN],
            odd_hist: [0.0; DECIM47_HIST_LEN],
        }
    }

    /// Resets all delay slots to canonical `+0.0`.
    #[inline(always)]
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Decimates two chronological `2x` mono samples `(sub0, sub1)` into one `1x` sample.
    #[inline(always)]
    pub fn step_with_table(&mut self, sub0: f32, sub1: f32, table_idx: usize) -> f32 {
        let s0 = canonicalize_zero_f32_bits(sub0);
        let s1 = canonicalize_zero_f32_bits(sub1);
        let out = eval_decim47_downsample_1ch(s0, &self.even_hist, &self.odd_hist, table_idx);

        let mut i = DECIM47_HIST_LEN - 1;
        while i > 0 {
            self.even_hist[i] = self.even_hist[i - 1];
            self.odd_hist[i] = self.odd_hist[i - 1];
            i -= 1;
        }
        self.even_hist[0] = s0;
        self.odd_hist[0] = s1;

        canonicalize_zero_f32_bits(out)
    }
}

/// Zero-allocation `496 B` (`align(4)`) `2x -> 1x` `2Ch` stereo `63`-tap `DECIM63_MASTER`
/// sinc-equalized downsampler (`ref[arch.bounce.oversampling]`).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Decim63Downsampler2Ch {
    /// Past `31` even-phase `2x` stereo frames `[sub0[n-1], ..., sub0[n-31]]`.
    pub even_hist: [[f32; 2]; DECIM63_HIST_LEN],
    /// Past `31` odd-phase `2x` stereo frames `[sub1[n-1], ..., sub1[n-31]]`.
    pub odd_hist: [[f32; 2]; DECIM63_HIST_LEN],
}

const _: () = assert!(core::mem::size_of::<Decim63Downsampler2Ch>() == 496);
const _: () = assert!(core::mem::align_of::<Decim63Downsampler2Ch>() == 4);

impl Default for Decim63Downsampler2Ch {
    #[inline(always)]
    fn default() -> Self {
        Self::new()
    }
}

impl Decim63Downsampler2Ch {
    /// Creates a zero-initialized [`Decim63Downsampler2Ch`] at canonical `+0.0` equilibrium.
    #[inline(always)]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            even_hist: [[0.0; 2]; DECIM63_HIST_LEN],
            odd_hist: [[0.0; 2]; DECIM63_HIST_LEN],
        }
    }

    /// Resets all delay slots to canonical `+0.0`.
    #[inline(always)]
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Decimates two chronological `2x` stereo frames `(sub0, sub1)` into one `1x` frame.
    #[inline(always)]
    pub fn step_with_table(
        &mut self,
        sub0: [f32; 2],
        sub1: [f32; 2],
        table_idx: usize,
    ) -> [f32; 2] {
        let s0 = [
            canonicalize_zero_f32_bits(sub0[0]),
            canonicalize_zero_f32_bits(sub0[1]),
        ];
        let s1 = [
            canonicalize_zero_f32_bits(sub1[0]),
            canonicalize_zero_f32_bits(sub1[1]),
        ];
        let out = eval_decim63_downsample_2ch(s0, &self.even_hist, &self.odd_hist, table_idx);

        let mut i = DECIM63_HIST_LEN - 1;
        while i > 0 {
            self.even_hist[i] = self.even_hist[i - 1];
            self.odd_hist[i] = self.odd_hist[i - 1];
            i -= 1;
        }
        self.even_hist[0] = s0;
        self.odd_hist[0] = s1;

        [
            canonicalize_zero_f32_bits(out[0]),
            canonicalize_zero_f32_bits(out[1]),
        ]
    }
}

/// Zero-allocation `248 B` (`align(4)`) `2x -> 1x` `1Ch` mono `63`-tap `DECIM63_MASTER`
/// sinc-equalized downsampler (`0-ULP` parity with [`Decim63Downsampler2Ch`]).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Decim63Downsampler1Ch {
    /// Past `31` even-phase `2x` mono samples `[sub0[n-1], ..., sub0[n-31]]`.
    pub even_hist: [f32; DECIM63_HIST_LEN],
    /// Past `31` odd-phase `2x` mono samples `[sub1[n-1], ..., sub1[n-31]]`.
    pub odd_hist: [f32; DECIM63_HIST_LEN],
}

const _: () = assert!(core::mem::size_of::<Decim63Downsampler1Ch>() == 248);
const _: () = assert!(core::mem::align_of::<Decim63Downsampler1Ch>() == 4);

impl Default for Decim63Downsampler1Ch {
    #[inline(always)]
    fn default() -> Self {
        Self::new()
    }
}

impl Decim63Downsampler1Ch {
    /// Creates a zero-initialized [`Decim63Downsampler1Ch`] at canonical `+0.0` equilibrium.
    #[inline(always)]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            even_hist: [0.0; DECIM63_HIST_LEN],
            odd_hist: [0.0; DECIM63_HIST_LEN],
        }
    }

    /// Resets all delay slots to canonical `+0.0`.
    #[inline(always)]
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Decimates two chronological `2x` mono samples `(sub0, sub1)` into one `1x` sample.
    #[inline(always)]
    pub fn step_with_table(&mut self, sub0: f32, sub1: f32, table_idx: usize) -> f32 {
        let s0 = canonicalize_zero_f32_bits(sub0);
        let s1 = canonicalize_zero_f32_bits(sub1);
        let out = eval_decim63_downsample_1ch(s0, &self.even_hist, &self.odd_hist, table_idx);

        let mut i = DECIM63_HIST_LEN - 1;
        while i > 0 {
            self.even_hist[i] = self.even_hist[i - 1];
            self.odd_hist[i] = self.odd_hist[i - 1];
            i -= 1;
        }
        self.even_hist[0] = s0;
        self.odd_hist[0] = s1;

        canonicalize_zero_f32_bits(out)
    }
}

/// Zero-allocation `16 B` (`align(4)`) `352.8..384 kHz` `1x` stereo 3-tap post-core sharpener
/// (`[-a, 1 + 2a, -a]`, exact `+1.0` sample delay, `0-ULP` exact unity DC).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Sharpener3Stereo {
    /// Past `2` `1x` stereo frames `[x[n-1], x[n-2]]`.
    pub hist: [[f32; 2]; 2],
}

const _: () = assert!(core::mem::size_of::<Sharpener3Stereo>() == 16);
const _: () = assert!(core::mem::align_of::<Sharpener3Stereo>() == 4);

impl Default for Sharpener3Stereo {
    #[inline(always)]
    fn default() -> Self {
        Self::new()
    }
}

impl Sharpener3Stereo {
    /// Creates a zero-initialized [`Sharpener3Stereo`] at canonical `+0.0` equilibrium.
    #[inline(always)]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            hist: [[0.0; 2]; 2],
        }
    }

    /// Resets delay slots to canonical `+0.0`.
    #[inline(always)]
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Steps one `1x` stereo frame through `[-a, 1 + 2a, -a]` using table `table_idx in 0..2`.
    #[inline(always)]
    pub fn step_with_table(&mut self, x_curr: [f32; 2], table_idx: usize) -> [f32; 2] {
        let xc = [
            canonicalize_zero_f32_bits(x_curr[0]),
            canonicalize_zero_f32_bits(x_curr[1]),
        ];
        let out = eval_sharpener3_stereo(xc, self.hist[0], self.hist[1], table_idx);
        self.hist[1] = self.hist[0];
        self.hist[0] = xc;
        [
            canonicalize_zero_f32_bits(out[0]),
            canonicalize_zero_f32_bits(out[1]),
        ]
    }
}

/// Zero-allocation `8 B` (`align(4)`) `352.8..384 kHz` `1x` mono 3-tap post-core sharpener
/// (`0-ULP` parity with [`Sharpener3Stereo`]).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Sharpener3Mono {
    /// Past `2` `1x` mono samples `[x[n-1], x[n-2]]`.
    pub hist: [f32; 2],
}

const _: () = assert!(core::mem::size_of::<Sharpener3Mono>() == 8);
const _: () = assert!(core::mem::align_of::<Sharpener3Mono>() == 4);

impl Default for Sharpener3Mono {
    #[inline(always)]
    fn default() -> Self {
        Self::new()
    }
}

impl Sharpener3Mono {
    /// Creates a zero-initialized [`Sharpener3Mono`] at canonical `+0.0` equilibrium.
    #[inline(always)]
    #[must_use]
    pub const fn new() -> Self {
        Self { hist: [0.0; 2] }
    }

    /// Resets delay slots to canonical `+0.0`.
    #[inline(always)]
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Steps one `1x` mono sample through `[-a, 1 + 2a, -a]` using table `table_idx in 0..2`.
    #[inline(always)]
    pub fn step_with_table(&mut self, x_curr: f32, table_idx: usize) -> f32 {
        let xc = canonicalize_zero_f32_bits(x_curr);
        let out = eval_sharpener3_mono(xc, self.hist[0], self.hist[1], table_idx);
        self.hist[1] = self.hist[0];
        self.hist[0] = xc;
        canonicalize_zero_f32_bits(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sona_core::os2x_hbfir::{
        HbFir23Downsampler2Ch, HbFir23UpsamplerStereo, HbFir31UpsamplerStereo,
        HbFir63UpsamplerStereo,
    };

    #[test]
    fn decim47_decim63_and_sharp3_zero_dc_and_mono_stereo_bit_parity() {
        for table in 0..DECIM47_TABLE_COUNT {
            let mut st = Decim47Downsampler2Ch::default();
            let mut mo = Decim47Downsampler1Ch::default();
            assert_eq!(
                st.step_with_table([0.0, -0.0], [-0.0, 0.0], table),
                [0.0, 0.0]
            );
            assert_eq!(mo.step_with_table(-0.0, 0.0, table).to_bits(), 0);
            st.reset();
            mo.reset();
            for n in 0..80 {
                let s0 = ((n as f32) * 0.23).sin();
                let s1 = ((n as f32) * 0.23 + 0.11).sin();
                let y2 = st.step_with_table([s0, s0], [s1, s1], table);
                let y1 = mo.step_with_table(s0, s1, table);
                assert_eq!(y2[0].to_bits(), y1.to_bits());
                assert_eq!(y2[1].to_bits(), y1.to_bits());
            }
            // Out-of-bounds table index clamps safely to last table.
            let y_clamped = st.step_with_table([0.25, -0.25], [0.5, -0.5], 99);
            assert!(y_clamped[0].is_finite() && y_clamped[1].is_finite());
        }

        for table in 0..DECIM63_TABLE_COUNT {
            let mut st = Decim63Downsampler2Ch::default();
            let mut mo = Decim63Downsampler1Ch::default();
            assert_eq!(
                st.step_with_table([0.0, -0.0], [-0.0, 0.0], table),
                [0.0, 0.0]
            );
            assert_eq!(mo.step_with_table(-0.0, 0.0, table).to_bits(), 0);
            st.reset();
            mo.reset();
            for n in 0..96 {
                let s0 = ((n as f32) * 0.19).cos();
                let s1 = ((n as f32) * 0.19 + 0.09).cos();
                let y2 = st.step_with_table([s0, s0], [s1, s1], table);
                let y1 = mo.step_with_table(s0, s1, table);
                assert_eq!(y2[0].to_bits(), y1.to_bits());
                assert_eq!(y2[1].to_bits(), y1.to_bits());
            }
            let y_clamped = mo.step_with_table(0.25, 0.5, 99);
            assert!(y_clamped.is_finite());
        }

        for table in 0..SHARP3_TABLE_COUNT {
            let mut st = Sharpener3Stereo::default();
            let mut mo = Sharpener3Mono::default();
            assert_eq!(st.step_with_table([-0.0, 0.0], table), [0.0, 0.0]);
            assert_eq!(mo.step_with_table(-0.0, table).to_bits(), 0);
            st.reset();
            mo.reset();
            // Exact 0-ULP DC unity once primed.
            for _ in 0..4 {
                let _ = st.step_with_table([1.0, -0.75], table);
                let _ = mo.step_with_table(1.0, table);
            }
            assert_eq!(st.step_with_table([1.0, -0.75], table), [1.0, -0.75]);
            assert_eq!(mo.step_with_table(1.0, table).to_bits(), 1.0_f32.to_bits());
            // Clamped index check.
            assert!(st.step_with_table([0.2, 0.3], 99)[0].is_finite());
            assert!(mo.step_with_table(0.2, 99).is_finite());
        }
    }

    #[test]
    fn exact_integer_group_delay_of_live2x_master4x_master2x_and_sharp3() {
        // 1. Live 2x: HB31_LIVE up (7.5) + 4-stage midpoint (1.0) + DECIM47_LIVE (11.5) == 20.0.
        let mut up31 = HbFir31UpsamplerStereo::new();
        let mut dn47 = Decim47Downsampler2Ch::new();
        let mut mid_prev = [0.0_f32; 4];
        let mut ir_live = [0.0_f32; 64];
        for n in 0..64 {
            let x = if n == 0 { 1.0 } else { 0.0 };
            let subs = up31.step([x, x]);
            let mut core = [[0.0_f32; 2]; 2];
            for s in 0..2 {
                let mut v = subs[s][0];
                for st in &mut mid_prev {
                    let y = 0.5 * (v + *st);
                    *st = v;
                    v = y;
                }
                core[s] = [v, v];
            }
            ir_live[n] = dn47.step_with_table(core[0], core[1], 1)[0];
        }
        let peak_live = ir_live
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
            .unwrap()
            .0;
        assert_eq!(peak_live, 20, "Live 2x impulse peak must be exact PDC = 20");
        // Verify exact symmetry around n = 20 (zero phase distortion).
        for k in 1..=15 {
            assert!(
                (ir_live[20 - k] - ir_live[20 + k]).abs() < 1.0e-5,
                "Live 2x impulse asymmetry at k={k}"
            );
        }

        // 2. Master 4x: HB63 (15.5) + z^-1@2x (0.5) + HB23 (2.75) + 4xBox2 (1.0) + HB23 (2.75) + DECIM63 (15.5) == 38.0.
        let mut up63 = HbFir63UpsamplerStereo::new();
        let mut z1_2x = [0.0_f32; 2];
        let mut up23 = HbFir23UpsamplerStereo::new();
        let mut dn23 = HbFir23Downsampler2Ch::new();
        let mut dn63 = Decim63Downsampler2Ch::new();
        let mut d1 = [0.0_f32; 4];
        let mut d2 = [0.0_f32; 4];
        let mut ir_m4x = [0.0_f32; 96];
        for n in 0..96 {
            let x = if n == 0 { 1.0 } else { 0.0 };
            let s2 = up63.step([x, x]);
            let mut s2_out = [[0.0_f32; 2]; 2];
            for h in 0..2 {
                let d_in = z1_2x;
                z1_2x = s2[h];
                let s4 = up23.step(d_in);
                let mut c4 = [[0.0_f32; 2]; 2];
                for q in 0..2 {
                    let mut v = s4[q][0];
                    for stage in 0..4 {
                        let y = 0.25 * (v + 2.0 * d1[stage] + d2[stage]);
                        d2[stage] = d1[stage];
                        d1[stage] = v;
                        v = y;
                    }
                    c4[q] = [v, v];
                }
                s2_out[h] = dn23.step(c4[0], c4[1]);
            }
            ir_m4x[n] = dn63.step_with_table(s2_out[0], s2_out[1], 1)[0];
        }
        let peak_m4x = ir_m4x
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
            .unwrap()
            .0;
        assert_eq!(
            peak_m4x, 38,
            "Master 4x impulse peak must be exact PDC = 38"
        );
        for k in 1..=24 {
            assert!(
                (ir_m4x[38 - k] - ir_m4x[38 + k]).abs() < 1.0e-5,
                "Master 4x impulse asymmetry at k={k}"
            );
        }

        // 3. 1x + SHARP3: 4-stage midpoint (2.0) + SHARP3 (1.0) == 3.0.
        let mut sharp = Sharpener3Mono::new();
        let mut m1 = [0.0_f32; 4];
        let mut ir_1x = [0.0_f32; 16];
        for n in 0..16 {
            let mut v = if n == 0 { 1.0 } else { 0.0 };
            for st in &mut m1 {
                let y = 0.5 * (v + *st);
                *st = v;
                v = y;
            }
            ir_1x[n] = sharp.step_with_table(v, 1);
        }
        let peak_1x = ir_1x
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
            .unwrap()
            .0;
        assert_eq!(peak_1x, 3, "1x + SHARP3 impulse peak must be exact PDC = 3");
        for k in 1..=3 {
            assert!((ir_1x[3 - k] - ir_1x[3 + k]).abs() < 1.0e-6);
        }
    }
}
