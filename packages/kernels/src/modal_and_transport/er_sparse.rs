//! `ErSparseBank` (`8` Lite / `16` Full–Ultra) sparse early-reflection `2x2` MIMO kernel over
//! the `1,024`-sample (`mask = 1_023`) stereo ring buffer (`ref[dsp.op-m.kautz.er-sparse-bank]`).
//!
//! All runtime execution is `#![no_std]`, `#![forbid(unsafe_code)]`, strictly 32-bit, zero-`FDIV`,
//! zero-`FSQRT`, and zero-`libm`.

use crate::simd::{
    IEEE754_FP16_EXP_ALL_ONES, IEEE754_FP16_EXP_MASK, canonicalize_zero_f32_bits, fp16_to_f32,
};

/// `ErSparseBank` tap count in `Lite` tier (`80 B`).
pub const ER_SPARSE_LITE_TAPS: usize = 8;

/// `ErSparseBank` cumulative tap count in `Full`..`Ultra` tiers (`160 B`).
pub const ER_SPARSE_FULL_TAPS: usize = 16;

/// `1,024`-sample power-of-2 stereo delay ring capacity for `ErSparseBank` and Kautz onsets.
pub const ER_SPARSE_RING_CAP: usize = 1_024;

/// Bitmask (`1_023`) for branchless power-of-2 wrap-around indexing into the `1,024`-sample ring.
pub const ER_SPARSE_RING_MASK: usize = ER_SPARSE_RING_CAP - 1;

/// Fixed-point fractional precision bits (`Q10.6`, `1/64`-sample resolution) for `delay_q6`.
pub const ER_SPARSE_DELAY_FRAC_BITS: u32 = 6;

/// Scale factor (`64.0`) mapping host-rate delay samples to `Q10.6` unsigned integers.
pub const ER_SPARSE_DELAY_FRAC_SCALE_F32: f32 = (1_u32 << ER_SPARSE_DELAY_FRAC_BITS) as f32;

/// Inverse `Q10.6` scale factor (`1.0 / 64.0`) eliminating runtime division.
pub const ER_SPARSE_DELAY_FRAC_INV_F32: f32 = 1.0 / ER_SPARSE_DELAY_FRAC_SCALE_F32;

/// Fractional bitmask (`0x3F`) extracting the 6-bit sub-sample interpolation fraction.
pub const ER_SPARSE_DELAY_FRAC_MASK: u16 = (1_u16 << ER_SPARSE_DELAY_FRAC_BITS) - 1;

/// Maximum integer lookback index (`1_022`) so `idx0 + 1 <= 1_023` fits strictly in the ring.
pub const ER_SPARSE_MAX_DELAY_INT: usize = ER_SPARSE_RING_CAP - 2;

/// Maximum encoded `Q10.6` lookback delay (`1_022.984375` samples = `65_471`).
pub const ER_SPARSE_MAX_DELAY_Q6: u16 =
    ((ER_SPARSE_MAX_DELAY_INT as u16) << ER_SPARSE_DELAY_FRAC_BITS) | ER_SPARSE_DELAY_FRAC_MASK;

const _: () = assert!(ER_SPARSE_RING_CAP.is_power_of_two());
const _: () = assert!(ER_SPARSE_RING_MASK == 1_023);
const _: () = assert!(ER_SPARSE_LITE_TAPS == 8 && ER_SPARSE_FULL_TAPS == 16);
const _: () = assert!(ER_SPARSE_MAX_DELAY_Q6 == 65_471);

/// Compact `10 B` (`align(2)`) sparse early-reflection `2x2` MIMO tap storing a `Q10.6` host-rate
/// fractional lookback delay and `fp16` coupling matrix `[g_ll, g_lr; g_rl, g_rr]`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ErSparseTapHot {
    /// Host-rate fractional delay encoded in `Q10.6` (`0..=65_471`).
    pub delay_q6: u16,
    /// Left-to-left gain (`fp16` bits).
    pub gain_ll_fp16: u16,
    /// Right-to-left gain (`fp16` bits).
    pub gain_lr_fp16: u16,
    /// Left-to-right gain (`fp16` bits).
    pub gain_rl_fp16: u16,
    /// Right-to-right gain (`fp16` bits).
    pub gain_rr_fp16: u16,
}

const _: () = assert!(core::mem::size_of::<ErSparseTapHot>() == 10);
const _: () = assert!(core::mem::align_of::<ErSparseTapHot>() == 2);

impl ErSparseTapHot {
    /// Packs a finite host-rate fractional delay (`[0.0, 1022.984375]` samples) and four `fp16`
    /// MIMO gain words into an [`ErSparseTapHot`] record, mapping non-finite values safely to zero.
    #[inline(always)]
    #[must_use]
    pub fn from_host_delay_and_fp16(
        delay_host_samples: f32,
        gain_ll_fp16: u16,
        gain_lr_fp16: u16,
        gain_rl_fp16: u16,
        gain_rr_fp16: u16,
    ) -> Self {
        let d_clamped = if delay_host_samples.is_finite() && delay_host_samples > 0.0 {
            let max_d = (ER_SPARSE_MAX_DELAY_Q6 as f32) * ER_SPARSE_DELAY_FRAC_INV_F32;
            if delay_host_samples <= max_d {
                delay_host_samples
            } else {
                max_d
            }
        } else {
            0.0
        };
        let scaled = d_clamped * ER_SPARSE_DELAY_FRAC_SCALE_F32 + 0.5;
        let q6_u32 = scaled as u32;
        let max_q6_u32 = ER_SPARSE_MAX_DELAY_Q6 as u32;
        let delay_q6 = if q6_u32 <= max_q6_u32 {
            q6_u32 as u16
        } else {
            ER_SPARSE_MAX_DELAY_Q6
        };
        Self {
            delay_q6,
            gain_ll_fp16: sanitize_fp16_bits(gain_ll_fp16),
            gain_lr_fp16: sanitize_fp16_bits(gain_lr_fp16),
            gain_rl_fp16: sanitize_fp16_bits(gain_rl_fp16),
            gain_rr_fp16: sanitize_fp16_bits(gain_rr_fp16),
        }
    }
}

/// Fixed-capacity `ErSparseBank` (`N = 8` Lite = `80 B`, `N = 16` Full–Ultra = `160 B`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ErSparseBankHot<const N: usize> {
    pub taps: [ErSparseTapHot; N],
}

const _: () = assert!(core::mem::size_of::<ErSparseBankHot<8>>() == 80);
const _: () = assert!(core::mem::align_of::<ErSparseBankHot<8>>() == 2);
const _: () = assert!(core::mem::size_of::<ErSparseBankHot<16>>() == 160);
const _: () = assert!(core::mem::align_of::<ErSparseBankHot<16>>() == 2);

impl<const N: usize> Default for ErSparseBankHot<N> {
    #[inline(always)]
    fn default() -> Self {
        Self::zero()
    }
}

impl<const N: usize> ErSparseBankHot<N> {
    /// Constructs a zero-initialized identity/silent sparse early-reflection bank.
    #[inline(always)]
    #[must_use]
    pub const fn zero() -> Self {
        Self {
            taps: [ErSparseTapHot {
                delay_q6: 0,
                gain_ll_fp16: 0,
                gain_lr_fp16: 0,
                gain_rl_fp16: 0,
                gain_rr_fp16: 0,
            }; N],
        }
    }
}

#[inline(always)]
const fn sanitize_fp16_bits(bits: u16) -> u16 {
    if ((bits as u32) & IEEE754_FP16_EXP_MASK) == (IEEE754_FP16_EXP_ALL_ONES << 10) {
        0
    } else {
        bits
    }
}

#[inline(always)]
fn fp16_finite_or_zero(bits: u16) -> f32 {
    fp16_to_f32(sanitize_fp16_bits(bits))
}

/// Evaluates an `N`-tap `2x2` MIMO sparse early-reflection bank at host sample index `write_pos`
/// (where `ring_{l,r}[write_pos & 1_023]` holds current frame `x[n]`) using branchless sub-sample
/// linear interpolation (`0 FDIV`, `0 FSQRT`, `0 libm`, `ref[dsp.op-m.kautz.er-sparse-bank]`).
#[inline(always)]
#[must_use]
pub fn step_er_sparse_bank<const N: usize>(
    bank: &ErSparseBankHot<N>,
    ring_l: &[f32; ER_SPARSE_RING_CAP],
    ring_r: &[f32; ER_SPARSE_RING_CAP],
    write_pos: usize,
) -> (f32, f32) {
    let mut acc_l = 0.0_f32;
    let mut acc_r = 0.0_f32;
    for tap in &bank.taps {
        if ((tap.gain_ll_fp16 | tap.gain_lr_fp16 | tap.gain_rl_fp16 | tap.gain_rr_fp16) & 0x7FFF)
            == 0
        {
            continue;
        }
        let q6 = tap.delay_q6.min(ER_SPARSE_MAX_DELAY_Q6);
        let idx_int = (q6 >> ER_SPARSE_DELAY_FRAC_BITS) as usize;
        let frac = ((q6 & ER_SPARSE_DELAY_FRAC_MASK) as f32) * ER_SPARSE_DELAY_FRAC_INV_F32;
        let p0 = write_pos.wrapping_sub(idx_int) & ER_SPARSE_RING_MASK;
        let p1 = p0.wrapping_sub(1) & ER_SPARSE_RING_MASK;
        let s_l0 = ring_l[p0];
        let s_l1 = ring_l[p1];
        let s_r0 = ring_r[p0];
        let s_r1 = ring_r[p1];
        let x_l = s_l0 + frac * (s_l1 - s_l0);
        let x_r = s_r0 + frac * (s_r1 - s_r0);
        let g_ll = fp16_finite_or_zero(tap.gain_ll_fp16);
        let g_lr = fp16_finite_or_zero(tap.gain_lr_fp16);
        let g_rl = fp16_finite_or_zero(tap.gain_rl_fp16);
        let g_rr = fp16_finite_or_zero(tap.gain_rr_fp16);
        acc_l += g_ll * x_l + g_lr * x_r;
        acc_r += g_rl * x_l + g_rr * x_r;
    }
    (
        canonicalize_zero_f32_bits(acc_l),
        canonicalize_zero_f32_bits(acc_r),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simd::f32_to_fp16;
    use proptest::prelude::*;

    /// verify[dsp.op-m.kautz.er-sparse-bank]
    #[test]
    fn test_er_sparse_bank_layout_subsample_interp_and_zero_dc() {
        assert_eq!(core::mem::size_of::<ErSparseTapHot>(), 10);
        assert_eq!(core::mem::size_of::<ErSparseBankHot<8>>(), 80);
        assert_eq!(core::mem::size_of::<ErSparseBankHot<16>>(), 160);

        let mut bank = ErSparseBankHot::<8>::zero();
        let half_fp16 = f32_to_fp16(0.5);
        let qtr_fp16 = f32_to_fp16(-0.25);
        // Tap 0 at fractional delay 1.5 samples -> average of x[n-1] and x[n-2]
        bank.taps[0] =
            ErSparseTapHot::from_host_delay_and_fp16(1.5, half_fp16, qtr_fp16, 0, half_fp16);
        // Tap 1 at long delay 800.0 samples -> x[n-800]
        bank.taps[1] = ErSparseTapHot::from_host_delay_and_fp16(800.0, half_fp16, 0, 0, 0);

        let mut ring_l = [0.0_f32; ER_SPARSE_RING_CAP];
        let mut ring_r = [0.0_f32; ER_SPARSE_RING_CAP];
        // Write 900 samples so write_pos wraps and lag 800 is populated cleanly.
        let mut wp = 0_usize;
        for n in 0..900 {
            let idx = n & ER_SPARSE_RING_MASK;
            ring_l[idx] = (n as f32) * 0.01;
            ring_r[idx] = -((n as f32) * 0.005);
            wp = n;
        }
        let x_l_15 =
            0.5 * (ring_l[(wp - 1) & ER_SPARSE_RING_MASK] + ring_l[(wp - 2) & ER_SPARSE_RING_MASK]);
        let x_r_15 =
            0.5 * (ring_r[(wp - 1) & ER_SPARSE_RING_MASK] + ring_r[(wp - 2) & ER_SPARSE_RING_MASK]);
        let x_l_800 = ring_l[(wp - 800) & ER_SPARSE_RING_MASK];
        let expected_l = 0.5 * x_l_15 - 0.25 * x_r_15 + 0.5 * x_l_800;
        let expected_r = 0.5 * x_r_15;
        let (out_l, out_r) = step_er_sparse_bank(&bank, &ring_l, &ring_r, wp);
        assert!((out_l - expected_l).abs() < 1.0e-5);
        assert!((out_r - expected_r).abs() < 1.0e-5);

        // Zero ring with active gains yields exact +0.0 bits.
        let zero_ring = [0.0_f32; ER_SPARSE_RING_CAP];
        let neg_zero_ring = [-0.0_f32; ER_SPARSE_RING_CAP];
        let (zl, zr) = step_er_sparse_bank(&bank, &zero_ring, &neg_zero_ring, 0);
        assert_eq!(zl.to_bits(), 0);
        assert_eq!(zr.to_bits(), 0);

        // NaN / out-of-range inputs clamp safely without panics or non-finite values.
        let nan_tap = ErSparseTapHot::from_host_delay_and_fp16(f32::NAN, 0x7E00, 0xFC00, 0, 0);
        assert_eq!(nan_tap.delay_q6, 0);
        assert_eq!(nan_tap.gain_ll_fp16, 0);
        let mut bank16 = ErSparseBankHot::<16>::zero();
        bank16.taps[15] = ErSparseTapHot::from_host_delay_and_fp16(5000.0, half_fp16, 0, 0, 0);
        let (cl, cr) = step_er_sparse_bank(&bank16, &ring_l, &ring_r, wp);
        assert!(cl.is_finite() && cr.is_finite());
    }

    proptest! {
        #[test]
        fn prop_er_sparse_bank_rate_rescaled_delay_remains_finite(
            delay_48k in 0_u16..=1_020_u16,
            fs_vm in 44_100.0_f32..192_000.0_f32,
            g_val in -2.0_f32..2.0_f32,
        ) {
            let inv_rho = fs_vm / 48_000.0;
            let g_fp16 = f32_to_fp16(g_val);
            let mut bank = ErSparseBankHot::<8>::zero();
            bank.taps[0] = ErSparseTapHot::from_host_delay_and_fp16(
                f32::from(delay_48k) * inv_rho,
                g_fp16,
                g_fp16,
                g_fp16,
                g_fp16,
            );
            let ring_l = [0.25_f32; ER_SPARSE_RING_CAP];
            let ring_r = [-0.125_f32; ER_SPARSE_RING_CAP];
            let (yl, yr) = step_er_sparse_bank(&bank, &ring_l, &ring_r, 512);
            prop_assert!(yl.is_finite() && yr.is_finite());
        }
    }
}
