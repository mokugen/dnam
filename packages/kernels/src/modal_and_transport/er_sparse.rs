//! Sparse early-reflection (`T_sparse_er`) ring and `Q10.6` fractional delay layout constants
//! (`1,024`-sample power-of-2 stereo ring buffer, `ref[dsp.op-m.kautz.er-sparse-bank]`).
//!
//! All definitions are `#![no_std]`, `#![forbid(unsafe_code)]`, strictly 32-bit, zero-`FDIV`,
//! zero-`FSQRT`, and zero-`libm`.

/// `T_sparse_er` tap count in `Lite` tier (`8`).
pub const ER_SPARSE_LITE_TAPS: usize = 8;

/// `T_sparse_er` cumulative tap count in `Full`..`Ultra` tiers (`16`).
pub const ER_SPARSE_FULL_TAPS: usize = 16;

/// `1,024`-sample power-of-2 stereo delay ring capacity for `T_dense` and `T_sparse_er`.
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

#[cfg(test)]
mod tests {
    use super::*;

    /// verify[dsp.op-m.kautz.er-sparse-bank]
    #[test]
    fn test_er_sparse_ring_and_q6_constants() {
        assert_eq!(ER_SPARSE_RING_CAP, 1_024);
        assert_eq!(ER_SPARSE_RING_MASK, 1_023);
        assert_eq!(ER_SPARSE_MAX_DELAY_INT, 1_022);
        assert_eq!(ER_SPARSE_DELAY_FRAC_MASK, 63);
        assert_eq!(
            ER_SPARSE_DELAY_FRAC_SCALE_F32 * ER_SPARSE_DELAY_FRAC_INV_F32,
            1.0
        );
        assert_eq!(ER_SPARSE_MAX_DELAY_Q6, 65_471);
    }
}
