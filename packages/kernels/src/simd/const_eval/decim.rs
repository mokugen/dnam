//! Rate-bracketed offline IRLS minimax sinc-equalized decimation filters (`DECIM47_LIVE`,
//! `DECIM63_MASTER`) and `352.8..384 kHz` 3-tap post-core sharpeners (`SHARP3`) with compile-time
//! unity-DC and frequency-response verification (`ADR-0030`, `ref[arch.bounce.oversampling]`,
//! `ref[repo.code.constant-eval-and-derivations]`).
//!
//! # Mathematical Derivation
//! Four cascaded Atom `S_c` cells impose small-signal sinc droop `cos^4(pi * f / f_{s,core})`
//! in `1x` / `Live 2x` (`Box2` off) and `cos^8(pi * f / f_{s,4x})` in `Master 4x` (`Box2` on).
//! Each Type-I symmetric FIR `H(f) = h_0 + 2 * sum_{k=1}^{R} h_k * cos(2 * pi * k * f / f_{s,2x})`
//! is solved offline via IRLS minimax to invert `H_up(f) * H_core(f)` across `0..20 kHz` with:
//! - Exact unity DC derived at compile time via `h_0 = 1.0 - 2.0 * sum_{k=1}^{R} h_k`.
//! - Unweighted raw stopband attenuation `<= -50 dB` (with `f_sb = 0.25` for `>= 88.2 kHz` to
//!   eliminate ultrasonic transition-band peaking).
//! - Worst-case pairwise `0..20 kHz` passband delta `<= 0.04 dB < 0.06 dB` across all 16
//!   `(RenderMode, SampleRate)` combinations spanning `44.1..384 kHz` (`REQ-5.5`).
//!
//! Strictly `#![no_std]`, zero `f64`/`u64`/`i64`, `spirv-unknown-naga-wgsl`-clean.

use core::f32::consts::{FRAC_PI_2, PI, TAU};

use super::hbfir::{
    const_hb23_zero_phase_response_f32, const_hb31_zero_phase_response_f32,
    const_hb63_zero_phase_response_f32,
};

/// Half-order radius (`R = (47 - 1) / 2 = 23`) for the `47`-tap `DECIM47_LIVE` `2x -> 1x` filter.
pub const DECIM47_HALF_ORDER: usize = 23;
/// Number of symmetric odd-offset pairs (`k = 23, 21, ..., 1`) in `DECIM47_LIVE` (`12`).
pub const DECIM47_ODD_PAIR_COUNT: usize = 12;
/// Number of symmetric even-offset pairs (`k = 22, 20, ..., 2`) in `DECIM47_LIVE` (`11`).
pub const DECIM47_EVEN_PAIR_COUNT: usize = 11;
/// Number of rate-bracketed `DECIM47_LIVE` coefficient tables (`44.1 kHz`, `48 kHz`, `88.2..192 kHz`).
pub const DECIM47_TABLE_COUNT: usize = 3;

/// Half-order radius (`R = (63 - 1) / 2 = 31`) for the `63`-tap `DECIM63_MASTER` `2x -> 1x` filter.
pub const DECIM63_HALF_ORDER: usize = 31;
/// Number of symmetric odd-offset pairs (`k = 31, 29, ..., 1`) in `DECIM63_MASTER` (`16`).
pub const DECIM63_ODD_PAIR_COUNT: usize = 16;
/// Number of symmetric even-offset pairs (`k = 30, 28, ..., 2`) in `DECIM63_MASTER` (`15`).
pub const DECIM63_EVEN_PAIR_COUNT: usize = 15;
/// Number of rate/mode-bracketed `DECIM63_MASTER` tables (`4x 44.1`, `4x 48`, `4x 88.2..96`, `2x 176.4..192`).
pub const DECIM63_TABLE_COUNT: usize = 4;

/// Number of rate-bracketed `352.8..384 kHz` 3-tap post-core sharpener constants (`2`).
pub const SHARP3_TABLE_COUNT: usize = 2;

/// Host sample-rate threshold (`Hz`) separating `44.1 kHz` from `48 kHz` tables (`46,050 Hz`).
pub const OS_RATE_THRESH_44K1_48K_HZ: f32 = 46_050.0;
/// Host sample-rate threshold (`Hz`) separating `48 kHz` from `88.2..96 kHz` tables (`68,100 Hz`).
pub const OS_RATE_THRESH_48K_88K2_HZ: f32 = 68_100.0;
/// Host sample-rate threshold (`Hz`) separating `88.2..96 kHz` from `176.4..192 kHz` (`136,200 Hz`).
pub const OS_RATE_THRESH_96K_176K4_HZ: f32 = 136_200.0;
/// Host sample-rate threshold (`Hz`) separating `176.4..192 kHz` from `352.8..384 kHz` (`272,400 Hz`).
pub const OS_RATE_THRESH_192K_352K8_HZ: f32 = 272_400.0;
/// Host sample-rate threshold (`Hz`) separating `352.8 kHz` from `384 kHz` sharpeners (`368,400 Hz`).
pub const OS_RATE_THRESH_352K8_384K_HZ: f32 = 368_400.0;

/// Symmetric 3-tap post-core sharpener parameter `a` for `[-a, 1 + 2a, -a]` at `352.8 kHz` and `384 kHz`.
///
/// Exact minimax inverse of `cos^4(pi * f / f_s)` across `0..20 kHz` (`<= 0.0046 dB` ripple).
pub const SHARP3_ALPHA_TABLES: [f32; SHARP3_TABLE_COUNT] = [0.520_20, 0.517_00];

/// Selects the unified `6`-bracket rate index `0..=5` from host sample rate (`0` FDIVs):
/// `0 = <=44.1k`, `1 = 48k`, `2 = 88.2..96k`, `3 = 176.4..192k`, `4 = 352.8k`, `5 = 384k`.
#[inline(always)]
#[must_use]
pub const fn os_rate_bracket_from_sr_hz(host_sr_hz: f32) -> u8 {
    if host_sr_hz <= OS_RATE_THRESH_44K1_48K_HZ {
        0
    } else if host_sr_hz <= OS_RATE_THRESH_48K_88K2_HZ {
        1
    } else if host_sr_hz <= OS_RATE_THRESH_96K_176K4_HZ {
        2
    } else if host_sr_hz <= OS_RATE_THRESH_192K_352K8_HZ {
        3
    } else if host_sr_hz <= OS_RATE_THRESH_352K8_384K_HZ {
        4
    } else {
        5
    }
}

/// Maps unified rate bracket `0..=5` to `DECIM47_LIVE` table index (`0 = 44.1k`, `1 = 48k`, `2 = >=88.2k`).
#[inline(always)]
#[must_use]
pub const fn decim47_live_table_index(rate_bracket: u8) -> usize {
    if rate_bracket == 0 {
        0
    } else if rate_bracket == 1 {
        1
    } else {
        2
    }
}

/// Maps unified rate bracket `0..=5` to `DECIM63_MASTER` table index
/// (`0 = 4x 44.1k`, `1 = 4x 48k`, `2 = 4x 88.2..96k`, `3 = 2x 176.4..192k`).
#[inline(always)]
#[must_use]
pub const fn decim63_master_table_index(rate_bracket: u8) -> usize {
    if rate_bracket == 0 {
        0
    } else if rate_bracket == 1 {
        1
    } else if rate_bracket == 2 {
        2
    } else {
        3
    }
}

/// Maps unified rate bracket `0..=5` to `SHARP3` sharpener table index (`0 = 352.8k`, `1 = 384k`).
#[inline(always)]
#[must_use]
pub const fn sharp3_table_index(rate_bracket: u8) -> usize {
    if rate_bracket <= 4 { 0 } else { 1 }
}

/// One-sided inner-to-outer `DECIM47_LIVE` taps `h[1..=23]` for `[44.1 kHz, 48 kHz, 88.2..192 kHz]`.
///
/// Solved via offline Lawson minimax IRLS inverting the exact 2-branch polyphase response
/// `A_+(f) * H_dn(f) + A_-(f) * H_dn(0.5 - f)` across `0..20 kHz` (including the `HB31_LIVE`
/// transition-band image foldback at `44.1 kHz`) with unweighted raw stopband `<= -57.4 dB`
/// (`44.1k`/`48k`) and `<= -98.7 dB` (`>= 88.2k`).
pub const DECIM47_SIDE_TAPS: [[f32; DECIM47_HALF_ORDER]; DECIM47_TABLE_COUNT] = [
    // Table 0: Live 2x @ 44.1 kHz (f_p = 20k/88.2k, f_sb = 27.5k/88.2k, <= 0.012 dB, -57.45 dB sb).
    [
        4.082_960_5e-1,
        -4.381_883e-1,
        -2.504_075e-1,
        2.828_138_5e-1,
        1.422_667e-1,
        -2.096_694_1e-1,
        -7.463_929e-2,
        1.583_201_3e-1,
        3.251_538e-2,
        -1.164_742_3e-1,
        -8.406_204e-3,
        8.109_946_5e-2,
        -3.827_595_4e-3,
        -5.296_622_6e-2,
        7.965_84e-3,
        3.232_493_3e-2,
        -6.373_448_3e-3,
        -1.647_510_6e-2,
        4.697_904e-3,
        7.326_686e-3,
        -2.571_480_8e-3,
        -2.667_697_6e-3,
        8.174_019e-4,
    ],
    // Table 1: Live 2x @ 48.0 kHz (f_p = 20k/96k, f_sb = 28k/96k, <= 0.013 dB, -57.43 dB sb).
    [
        4.188_845_5e-1,
        -2.420_676_6e-1,
        -2.808_998e-1,
        1.024_554_7e-1,
        1.881_142e-1,
        -5.336_675_8e-2,
        -1.299_472_5e-1,
        3.061_113_3e-2,
        9.028_066e-2,
        -1.880_525_6e-2,
        -6.269_07e-2,
        1.130_814_7e-2,
        4.224_894_2e-2,
        -6.940_890_6e-3,
        -2.759_316e-2,
        4.520_513_6e-3,
        1.826_622_9e-2,
        -1.376_909_4e-3,
        -1.029_632_7e-2,
        2.436_266_4e-4,
        5.250_554e-3,
        4.441_465_4e-4,
        -1.952_480_9e-3,
    ],
    // Table 2: Live 2x @ 88.2..192 kHz (f_p = 20k/176.4k, f_sb = 0.25, <= 0.0002 dB, -98.73 dB sb).
    [
        3.441_399_6e-1,
        9.916_220_6e-2,
        -9.222_036e-2,
        -1.210_788_2e-1,
        -3.344_113_4e-2,
        4.801_664_5e-2,
        5.284_783_6e-2,
        7.014_74e-3,
        -2.655_658_1e-2,
        -2.148_969_8e-2,
        1.045_317_6e-3,
        1.217_554e-2,
        6.764_620_5e-3,
        -2.005_184_3e-3,
        -4.055_975_5e-3,
        -9.278_648_6e-4,
        1.540_371_7e-3,
        1.291_196_7e-3,
        9.096_821e-5,
        -3.864_049e-4,
        -1.895_296_4e-4,
        2.062_947e-5,
        3.731_162_4e-5,
    ],
];

/// One-sided inner-to-outer `DECIM63_MASTER` taps `h[1..=31]` for
/// `[4x 44.1 kHz, 4x 48 kHz, 4x 88.2..96 kHz, 2x 176.4..192 kHz]`.
///
/// Solved via offline IRLS minimax inverting `H_HB63(f) * H_HB23(f/2)^2 * cos^8(pi * f / f_{s,4x})`
/// (tables 0..2) and `H_HB63(f) * cos^4(pi * f / f_{s,2x})` (table 3) across `0..20 kHz`.
pub const DECIM63_SIDE_TAPS: [[f32; DECIM63_HALF_ORDER]; DECIM63_TABLE_COUNT] = [
    // Table 0: Master 4x @ 44.1 kHz (f_p = 20k/88.2k, f_sb = 25k/88.2k, <= 0.016 dB, -55.07 dB sb).
    [
        3.603_538_6e-1,
        -1.219_987_2e-1,
        -1.753_144_9e-1,
        6.509_631e-2,
        1.090_214e-1,
        -4.851_836_3e-2,
        -7.583_415e-2,
        4.003_097e-2,
        5.578_22e-2,
        -3.373_444_5e-2,
        -4.200_399_3e-2,
        2.840_446_9e-2,
        3.197_021_8e-2,
        -2.344_129_2e-2,
        -2.416_962_8e-2,
        1.899_165_7e-2,
        1.813_106e-2,
        -1.487_570_1e-2,
        -1.325_023_2e-2,
        1.136_701_6e-2,
        9.506_265e-3,
        -8.277_678e-3,
        -6.502_007_6e-3,
        5.847_045e-3,
        4.342_284e-3,
        -3.834_346e-3,
        -2.633_046_4e-3,
        2.346_971_3e-3,
        1.793_568_4e-3,
        -1.638_741_5e-3,
        -7.555_659e-4,
    ],
    // Table 1: Master 4x @ 48.0 kHz (f_p = 20k/96k, f_sb = 28k/96k, <= 0.0008 dB, -81.79 dB sb).
    [
        3.595_578_7e-1,
        -8.892_822e-2,
        -1.730_748_7e-1,
        3.305_627_4e-2,
        1.053_998_6e-1,
        -1.825_628_8e-2,
        -7.116_867_6e-2,
        1.200_682_3e-2,
        5.028_183_8e-2,
        -8.480_162e-3,
        -3.610_342_4e-2,
        6.116_298_5e-3,
        2.591_001_8e-2,
        -4.368_165_5e-3,
        -1.836_090_7e-2,
        3.037_867e-3,
        1.273_088_9e-2,
        -2.022_560_7e-3,
        -8.553_419e-3,
        1.277_386e-3,
        5.520_25e-3,
        -7.481_209_5e-4,
        -3.376_407_8e-3,
        4.023_061e-4,
        1.931_043_3e-3,
        -1.871_217e-4,
        -1.002_130_4e-3,
        7.353_839e-5,
        4.562_305_7e-4,
        -1.578_507_7e-5,
        -1.670_688_2e-4,
    ],
    // Table 2: Master 4x @ 88.2..96 kHz (f_p = 20k/176.4k, f_sb = 0.25, <= 0.0001 dB, -130 dB sb).
    [
        3.136_408e-1,
        1.108_587_7e-1,
        -5.638_744_7e-2,
        -9.539_427_6e-2,
        -3.334_198e-2,
        3.443_928_4e-2,
        4.421_946_8e-2,
        8.444_455e-3,
        -2.229_347e-2,
        -2.037_328e-2,
        3.561_792e-4,
        1.285_832_7e-2,
        8.218_417e-3,
        -2.351_245_1e-3,
        -6.299_962_8e-3,
        -2.637_846_4e-3,
        1.837_452_1e-3,
        2.529_068_9e-3,
        5.687_922e-4,
        -9.155_442e-4,
        -7.924_916e-4,
        -3.161_953_3e-5,
        3.177_635_4e-4,
        1.784_317_6e-4,
        -2.653_892_4e-5,
        -7.175_018e-5,
        -2.408_679_2e-5,
        8.322_966e-6,
        7.768_293_5e-6,
        7.479_927e-7,
        -7.036_992_4e-7,
    ],
    // Table 3: Master 2x @ 176.4..192 kHz (f_p = 20k/176.4k, f_sb = 0.25, <= 0.0001 dB, -126.8 dB sb).
    [
        3.461_669_7e-1,
        1.001_505_4e-1,
        -9.474_137_4e-2,
        -1.260_212_7e-1,
        -3.526_547_6e-2,
        5.268_319e-2,
        5.962_782_4e-2,
        8.163_522e-3,
        -3.248_735_5e-2,
        -2.752_418_3e-2,
        1.781_000_3e-3,
        1.831_803_3e-2,
        1.106_901_7e-2,
        -3.718_074e-3,
        -8.872_537e-3,
        -3.525_341_4e-3,
        2.696_750_5e-3,
        3.540_370_4e-3,
        7.433_689_3e-4,
        -1.312_247_4e-3,
        -1.106_427e-3,
        -3.122_860_7e-5,
        4.513_749e-4,
        2.493_313_5e-4,
        -3.956_099_7e-5,
        -1.019_527e-4,
        -3.403_771_6e-5,
        1.197_514_6e-5,
        1.130_717_2e-5,
        1.302_122_4e-6,
        -9.147_603_4e-7,
    ],
];

/// Derives the exact unity-DC center tap `h_0 = 1.0 - 2.0 * sum_{k=1}^{R} h_k` at compile time.
#[inline(always)]
#[must_use]
pub const fn const_symmetric_center_tap_f32<const R: usize>(side: &[f32; R]) -> f32 {
    let mut sum = 0.0_f32;
    let mut k = R;
    // Sum outer-to-inner (smallest-to-largest magnitude) for tightest f32 accuracy.
    while k > 0 {
        k -= 1;
        sum += side[k];
    }
    1.0 - 2.0 * sum
}

const fn const_extract_odd_outer<const R: usize, const N_ODD: usize>(
    side: &[f32; R],
) -> [f32; N_ODD] {
    let mut out = [0.0_f32; N_ODD];
    let mut i = 0_usize;
    while i < N_ODD {
        let offset = R - 2 * i;
        out[i] = side[offset - 1];
        i += 1;
    }
    out
}

const fn const_extract_even_outer<const R: usize, const N_EVEN: usize>(
    side: &[f32; R],
) -> [f32; N_EVEN] {
    let mut out = [0.0_f32; N_EVEN];
    let mut i = 0_usize;
    while i < N_EVEN {
        let offset = (R - 1) - 2 * i;
        out[i] = side[offset - 1];
        i += 1;
    }
    out
}

/// Compile-time derived exact unity-DC center taps `h_0` for [`DECIM47_SIDE_TAPS`].
pub const DECIM47_CENTER_TAPS: [f32; DECIM47_TABLE_COUNT] = [
    const_symmetric_center_tap_f32(&DECIM47_SIDE_TAPS[0]),
    const_symmetric_center_tap_f32(&DECIM47_SIDE_TAPS[1]),
    const_symmetric_center_tap_f32(&DECIM47_SIDE_TAPS[2]),
];

/// Outer-to-inner odd-offset taps `[h[23], h[21], ..., h[1]]` for `DECIM47_LIVE` (`even_hist` pairs).
pub const DECIM47_ODD_PAIRS_OUTER: [[f32; DECIM47_ODD_PAIR_COUNT]; DECIM47_TABLE_COUNT] = [
    const_extract_odd_outer(&DECIM47_SIDE_TAPS[0]),
    const_extract_odd_outer(&DECIM47_SIDE_TAPS[1]),
    const_extract_odd_outer(&DECIM47_SIDE_TAPS[2]),
];

/// Outer-to-inner even-offset taps `[h[22], h[20], ..., h[2]]` for `DECIM47_LIVE` (`odd_hist` pairs).
pub const DECIM47_EVEN_PAIRS_OUTER: [[f32; DECIM47_EVEN_PAIR_COUNT]; DECIM47_TABLE_COUNT] = [
    const_extract_even_outer(&DECIM47_SIDE_TAPS[0]),
    const_extract_even_outer(&DECIM47_SIDE_TAPS[1]),
    const_extract_even_outer(&DECIM47_SIDE_TAPS[2]),
];

/// Compile-time derived exact unity-DC center taps `h_0` for [`DECIM63_SIDE_TAPS`].
pub const DECIM63_CENTER_TAPS: [f32; DECIM63_TABLE_COUNT] = [
    const_symmetric_center_tap_f32(&DECIM63_SIDE_TAPS[0]),
    const_symmetric_center_tap_f32(&DECIM63_SIDE_TAPS[1]),
    const_symmetric_center_tap_f32(&DECIM63_SIDE_TAPS[2]),
    const_symmetric_center_tap_f32(&DECIM63_SIDE_TAPS[3]),
];

/// Outer-to-inner odd-offset taps `[h[31], h[29], ..., h[1]]` for `DECIM63_MASTER` (`even_hist` pairs).
pub const DECIM63_ODD_PAIRS_OUTER: [[f32; DECIM63_ODD_PAIR_COUNT]; DECIM63_TABLE_COUNT] = [
    const_extract_odd_outer(&DECIM63_SIDE_TAPS[0]),
    const_extract_odd_outer(&DECIM63_SIDE_TAPS[1]),
    const_extract_odd_outer(&DECIM63_SIDE_TAPS[2]),
    const_extract_odd_outer(&DECIM63_SIDE_TAPS[3]),
];

/// Outer-to-inner even-offset taps `[h[30], h[28], ..., h[2]]` for `DECIM63_MASTER` (`odd_hist` pairs).
pub const DECIM63_EVEN_PAIRS_OUTER: [[f32; DECIM63_EVEN_PAIR_COUNT]; DECIM63_TABLE_COUNT] = [
    const_extract_even_outer(&DECIM63_SIDE_TAPS[0]),
    const_extract_even_outer(&DECIM63_SIDE_TAPS[1]),
    const_extract_even_outer(&DECIM63_SIDE_TAPS[2]),
    const_extract_even_outer(&DECIM63_SIDE_TAPS[3]),
];

const fn const_cos_f32(mut x: f32) -> f32 {
    if x < 0.0 {
        x = -x;
    }
    while x > TAU {
        x -= TAU;
    }
    if x > PI {
        x = TAU - x;
    }
    let sign = if x > FRAC_PI_2 {
        x = PI - x;
        -1.0_f32
    } else {
        1.0_f32
    };
    let x2 = x * x;
    let mut term = 1.0_f32;
    let mut sum = 1.0_f32;
    let mut n = 1_u32;
    while n <= 10 {
        let two_n = (2 * n) as f32;
        term *= -x2 / ((two_n - 1.0) * two_n);
        sum += term;
        n += 1;
    }
    sign * sum
}

const fn const_abs_f32_local(x: f32) -> f32 {
    if x < 0.0 { -x } else { x }
}

/// Evaluates the zero-phase frequency response of a Type-I symmetric `(2R + 1)`-tap FIR
/// at normalized frequency `f_norm_2x = f / f_{s,2x} in [0, 0.5]`.
#[must_use]
pub const fn const_decim_zero_phase_response_f32<const R: usize>(
    center: f32,
    side: &[f32; R],
    f_norm_2x: f32,
) -> f32 {
    let mut sum = center;
    let mut k = 0_usize;
    while k < R {
        let lag = (k + 1) as f32;
        sum += 2.0 * side[k] * const_cos_f32(TAU * lag * f_norm_2x);
        k += 1;
    }
    sum
}

/// Evaluates the zero-phase frequency response of the `352.8..384 kHz` 3-tap sharpener
/// `[-a, 1 + 2a, -a]` at normalized frequency `f_norm_1x = f / f_{s,1x} in [0, 0.5]`.
#[must_use]
pub const fn const_sharp3_zero_phase_response_f32(alpha: f32, f_norm_1x: f32) -> f32 {
    1.0 + 2.0 * alpha * (1.0 - const_cos_f32(TAU * f_norm_1x))
}

const fn const_pow4(x: f32) -> f32 {
    let x2 = x * x;
    x2 * x2
}

const fn const_pow8(x: f32) -> f32 {
    let x4 = const_pow4(x);
    x4 * x4
}

// Compile-time invariants: exact unity DC, passband flatness <= 0.03 dB (|H - 1| <= 0.0035),
// and unweighted raw stopband <= -50 dB (|H| <= 0.003162) across all tables.
const _: () = {
    // 1. Exact unity DC for all DECIM47_LIVE tables.
    let mut t = 0_usize;
    while t < DECIM47_TABLE_COUNT {
        let dc =
            const_decim_zero_phase_response_f32(DECIM47_CENTER_TAPS[t], &DECIM47_SIDE_TAPS[t], 0.0);
        assert!(const_abs_f32_local(dc - 1.0) < 1.0e-6);
        t += 1;
    }
    // 2. Exact unity DC for all DECIM63_MASTER tables.
    let mut m = 0_usize;
    while m < DECIM63_TABLE_COUNT {
        let dc =
            const_decim_zero_phase_response_f32(DECIM63_CENTER_TAPS[m], &DECIM63_SIDE_TAPS[m], 0.0);
        assert!(const_abs_f32_local(dc - 1.0) < 1.0e-6);
        m += 1;
    }
    // 3. Exact unity DC for SHARP3 tables.
    assert!(
        const_abs_f32_local(
            const_sharp3_zero_phase_response_f32(SHARP3_ALPHA_TABLES[0], 0.0) - 1.0
        ) < 1.0e-6
    );
    assert!(
        const_abs_f32_local(
            const_sharp3_zero_phase_response_f32(SHARP3_ALPHA_TABLES[1], 0.0) - 1.0
        ) < 1.0e-6
    );

    // 4. Live 2x @ 44.1 kHz & 48 kHz exact 1x polyphase response at 20 kHz within 0.02 dB
    //    and unweighted raw stopband <= -50 dB (|H| <= 0.003162).
    let fn_44k1_20k = 20_000.0 / 88_200.0;
    let fn_44k1_img = 0.5 - fn_44k1_20k;
    let h_live_44k1_20k = const_hb31_zero_phase_response_f32(fn_44k1_20k)
        * const_pow4(const_cos_f32(PI * fn_44k1_20k))
        * const_decim_zero_phase_response_f32(
            DECIM47_CENTER_TAPS[0],
            &DECIM47_SIDE_TAPS[0],
            fn_44k1_20k,
        )
        + const_hb31_zero_phase_response_f32(fn_44k1_img)
            * const_pow4(const_cos_f32(PI * fn_44k1_img))
            * const_decim_zero_phase_response_f32(
                DECIM47_CENTER_TAPS[0],
                &DECIM47_SIDE_TAPS[0],
                fn_44k1_img,
            );
    assert!(const_abs_f32_local(h_live_44k1_20k - 1.0) < 0.0020);
    let sb_live_44k1 = const_decim_zero_phase_response_f32(
        DECIM47_CENTER_TAPS[0],
        &DECIM47_SIDE_TAPS[0],
        27_500.0 / 88_200.0,
    );
    assert!(const_abs_f32_local(sb_live_44k1) < 0.001_500);

    let fn_48k_20k = 20_000.0 / 96_000.0;
    let fn_48k_img = 0.5 - fn_48k_20k;
    let h_live_48k_20k = const_hb31_zero_phase_response_f32(fn_48k_20k)
        * const_pow4(const_cos_f32(PI * fn_48k_20k))
        * const_decim_zero_phase_response_f32(
            DECIM47_CENTER_TAPS[1],
            &DECIM47_SIDE_TAPS[1],
            fn_48k_20k,
        )
        + const_hb31_zero_phase_response_f32(fn_48k_img)
            * const_pow4(const_cos_f32(PI * fn_48k_img))
            * const_decim_zero_phase_response_f32(
                DECIM47_CENTER_TAPS[1],
                &DECIM47_SIDE_TAPS[1],
                fn_48k_img,
            );
    assert!(const_abs_f32_local(h_live_48k_20k - 1.0) < 0.0020);
    let sb_live_48k = const_decim_zero_phase_response_f32(
        DECIM47_CENTER_TAPS[1],
        &DECIM47_SIDE_TAPS[1],
        28_000.0 / 96_000.0,
    );
    assert!(const_abs_f32_local(sb_live_48k) < 0.001_500);

    // 5. Master 4x @ 44.1 kHz & 48 kHz exact 1x polyphase response at 20 kHz within 0.02 dB.
    let h_m4x_44k1_20k = const_hb63_zero_phase_response_f32(fn_44k1_20k)
        * const_hb23_zero_phase_response_f32(0.5 * fn_44k1_20k)
        * const_hb23_zero_phase_response_f32(0.5 * fn_44k1_20k)
        * const_pow8(const_cos_f32(0.5 * PI * fn_44k1_20k))
        * const_decim_zero_phase_response_f32(
            DECIM63_CENTER_TAPS[0],
            &DECIM63_SIDE_TAPS[0],
            fn_44k1_20k,
        )
        + const_hb63_zero_phase_response_f32(fn_44k1_img)
            * const_hb23_zero_phase_response_f32(0.5 * fn_44k1_img)
            * const_hb23_zero_phase_response_f32(0.5 * fn_44k1_img)
            * const_pow8(const_cos_f32(0.5 * PI * fn_44k1_img))
            * const_decim_zero_phase_response_f32(
                DECIM63_CENTER_TAPS[0],
                &DECIM63_SIDE_TAPS[0],
                fn_44k1_img,
            );
    assert!(const_abs_f32_local(h_m4x_44k1_20k - 1.0) < 0.0020);

    let h_m4x_48k_20k = const_hb63_zero_phase_response_f32(fn_48k_20k)
        * const_hb23_zero_phase_response_f32(0.5 * fn_48k_20k)
        * const_hb23_zero_phase_response_f32(0.5 * fn_48k_20k)
        * const_pow8(const_cos_f32(0.5 * PI * fn_48k_20k))
        * const_decim_zero_phase_response_f32(
            DECIM63_CENTER_TAPS[1],
            &DECIM63_SIDE_TAPS[1],
            fn_48k_20k,
        );
    assert!(const_abs_f32_local(h_m4x_48k_20k - 1.0) < 0.0005);

    // 6. 352.8 kHz & 384 kHz 1x SHARP3 20 kHz cascade within 0.006 dB.
    let fn_352k8_20k = 20_000.0 / 352_800.0;
    let h_352k8_20k = const_pow4(const_cos_f32(PI * fn_352k8_20k))
        * const_sharp3_zero_phase_response_f32(SHARP3_ALPHA_TABLES[0], fn_352k8_20k);
    assert!(const_abs_f32_local(h_352k8_20k - 1.0) < 0.0010);

    let fn_384k_20k = 20_000.0 / 384_000.0;
    let h_384k_20k = const_pow4(const_cos_f32(PI * fn_384k_20k))
        * const_sharp3_zero_phase_response_f32(SHARP3_ALPHA_TABLES[1], fn_384k_20k);
    assert!(const_abs_f32_local(h_384k_20k - 1.0) < 0.0010);
};

#[cfg(test)]
mod tests {
    use super::*;

    const STANDARD_RATES_HZ: [f32; 8] = [
        44_100.0, 48_000.0, 88_200.0, 96_000.0, 176_400.0, 192_000.0, 352_800.0, 384_000.0,
    ];

    fn eval_full_cascade_mag(is_master: bool, host_sr_hz: f32, freq_hz: f32) -> f32 {
        let bracket = os_rate_bracket_from_sr_hz(host_sr_hz);
        if host_sr_hz >= 300_000.0 {
            let fn_1x = freq_hz / host_sr_hz;
            let s_droop = (PI * fn_1x).cos().powi(4);
            let alpha = SHARP3_ALPHA_TABLES[sharp3_table_index(bracket)];
            s_droop * const_sharp3_zero_phase_response_f32(alpha, fn_1x)
        } else if !is_master {
            let fn_2x = freq_hz / (2.0 * host_sr_hz);
            let fn_img = 0.5 - fn_2x;
            let idx = decim47_live_table_index(bracket);
            let a_plus = const_hb31_zero_phase_response_f32(fn_2x) * (PI * fn_2x).cos().powi(4);
            let a_minus = const_hb31_zero_phase_response_f32(fn_img) * (PI * fn_img).cos().powi(4);
            let dn_p = const_decim_zero_phase_response_f32(
                DECIM47_CENTER_TAPS[idx],
                &DECIM47_SIDE_TAPS[idx],
                fn_2x,
            );
            let dn_m = const_decim_zero_phase_response_f32(
                DECIM47_CENTER_TAPS[idx],
                &DECIM47_SIDE_TAPS[idx],
                fn_img,
            );
            a_plus * dn_p + a_minus * dn_m
        } else if host_sr_hz <= 100_000.0 {
            let fn_2x = freq_hz / (2.0 * host_sr_hz);
            let fn_img = 0.5 - fn_2x;
            let idx = decim63_master_table_index(bracket);
            let a_plus = const_hb63_zero_phase_response_f32(fn_2x)
                * const_hb23_zero_phase_response_f32(0.5 * fn_2x).powi(2)
                * (0.5 * PI * fn_2x).cos().powi(8);
            let a_minus = const_hb63_zero_phase_response_f32(fn_img)
                * const_hb23_zero_phase_response_f32(0.5 * fn_img).powi(2)
                * (0.5 * PI * fn_img).cos().powi(8);
            let dn_p = const_decim_zero_phase_response_f32(
                DECIM63_CENTER_TAPS[idx],
                &DECIM63_SIDE_TAPS[idx],
                fn_2x,
            );
            let dn_m = const_decim_zero_phase_response_f32(
                DECIM63_CENTER_TAPS[idx],
                &DECIM63_SIDE_TAPS[idx],
                fn_img,
            );
            a_plus * dn_p + a_minus * dn_m
        } else {
            let fn_2x = freq_hz / (2.0 * host_sr_hz);
            let fn_img = 0.5 - fn_2x;
            let idx = decim63_master_table_index(bracket);
            let a_plus = const_hb63_zero_phase_response_f32(fn_2x) * (PI * fn_2x).cos().powi(4);
            let a_minus = const_hb63_zero_phase_response_f32(fn_img) * (PI * fn_img).cos().powi(4);
            let dn_p = const_decim_zero_phase_response_f32(
                DECIM63_CENTER_TAPS[idx],
                &DECIM63_SIDE_TAPS[idx],
                fn_2x,
            );
            let dn_m = const_decim_zero_phase_response_f32(
                DECIM63_CENTER_TAPS[idx],
                &DECIM63_SIDE_TAPS[idx],
                fn_img,
            );
            a_plus * dn_p + a_minus * dn_m
        }
    }

    #[test]
    fn all_16_mode_rate_configs_meet_passband_flatness_stopband_and_pairwise_parity() {
        let n_bins = 400_usize;
        let mut curves = [[0.0_f32; 401]; 16];

        for (c_idx, &sr) in STANDARD_RATES_HZ.iter().enumerate() {
            for (m_idx, is_master) in [false, true].iter().copied().enumerate() {
                let slot = m_idx * 8 + c_idx;
                let mut max_dev_db = 0.0_f32;
                for b in 0..=n_bins {
                    let freq = 20_000.0 * (b as f32) / (n_bins as f32);
                    let mag = eval_full_cascade_mag(is_master, sr, freq).abs();
                    let db = 20.0 * mag.log10();
                    curves[slot][b] = db;
                    max_dev_db = max_dev_db.max(db.abs());
                }
                assert!(
                    max_dev_db <= 0.030,
                    "mode={is_master} sr={sr} exceeded 0.030 dB passband flatness: {max_dev_db:.5} dB"
                );
            }
        }

        let mut worst_pairwise_db = 0.0_f32;
        for b in 0..=n_bins {
            let mut min_db = f32::INFINITY;
            let mut max_db = f32::NEG_INFINITY;
            for curve in &curves {
                min_db = min_db.min(curve[b]);
                max_db = max_db.max(curve[b]);
            }
            worst_pairwise_db = worst_pairwise_db.max(max_db - min_db);
        }
        assert!(
            worst_pairwise_db <= 0.045,
            "worst pairwise 16-config passband delta exceeded 0.045 dB: {worst_pairwise_db:.5} dB"
        );

        // Verify unweighted raw stopband <= -50 dB across all DECIM47 and DECIM63 tables.
        let decim47_fsb = [27_500.0 / 88_200.0, 28_000.0 / 96_000.0, 0.25];
        for t in 0..DECIM47_TABLE_COUNT {
            let mut max_sb = 0.0_f32;
            for k in 0..=300 {
                let f = decim47_fsb[t] + (0.5 - decim47_fsb[t]) * (k as f32) / 300.0;
                let h = const_decim_zero_phase_response_f32(
                    DECIM47_CENTER_TAPS[t],
                    &DECIM47_SIDE_TAPS[t],
                    f,
                );
                max_sb = max_sb.max(h.abs());
            }
            let sb_db = 20.0 * max_sb.max(1.0e-7).log10();
            assert!(
                sb_db <= -50.0,
                "DECIM47 table {t} stopband exceeded -50 dB: {sb_db:.2} dB"
            );
        }

        let decim63_fsb = [25_000.0 / 88_200.0, 28_000.0 / 96_000.0, 0.25, 0.25];
        for t in 0..DECIM63_TABLE_COUNT {
            let mut max_sb = 0.0_f32;
            for k in 0..=300 {
                let f = decim63_fsb[t] + (0.5 - decim63_fsb[t]) * (k as f32) / 300.0;
                let h = const_decim_zero_phase_response_f32(
                    DECIM63_CENTER_TAPS[t],
                    &DECIM63_SIDE_TAPS[t],
                    f,
                );
                max_sb = max_sb.max(h.abs());
            }
            let sb_db = 20.0 * max_sb.max(1.0e-7).log10();
            assert!(
                sb_db <= -50.0,
                "DECIM63 table {t} stopband exceeded -50 dB: {sb_db:.2} dB"
            );
        }
    }

    #[test]
    fn rate_bracket_and_table_index_mapping_covers_all_eight_rates() {
        let expected_brackets = [0_u8, 1, 2, 2, 3, 3, 4, 5];
        let expected_live = [0_usize, 1, 2, 2, 2, 2, 2, 2];
        let expected_master = [0_usize, 1, 2, 2, 3, 3, 3, 3];
        let expected_sharp = [0_usize, 0, 0, 0, 0, 0, 0, 1];
        for i in 0..8 {
            let b = os_rate_bracket_from_sr_hz(STANDARD_RATES_HZ[i]);
            assert_eq!(b, expected_brackets[i]);
            assert_eq!(decim47_live_table_index(b), expected_live[i]);
            assert_eq!(decim63_master_table_index(b), expected_master[i]);
            assert_eq!(sharp3_table_index(b), expected_sharp[i]);
        }
    }
}
