//! Unified `SONA v5.0` `T_dense` monic (`k >= 1`) Early FIR (`32 / 48 / 96 / 128` taps at `48 kHz`,
//! plus Kaiser-polyphase high-SR extension up to `384 kHz` / `<= 1,024` cold taps) reading directly
//! from the single shared `1x` `s_core` ring (`ADR-0030`, `ref[dsp.cabinet.fir-kautz-bank]`).
//!
//! Strictly `#![no_std]`, `!alloc`, `#![forbid(unsafe_code)]`, zero `FDIV`/`FSQRT`/`IDIV`/`libm`.

#![forbid(unsafe_code)]

pub mod high_sr;

pub use high_sr::{
    ConvolverHighSrFirExt, ConvolverHighSrMode, ER_SPARSE_RING_CAP, ER_SPARSE_RING_MASK,
    EXT_FIR_STORAGE_F32_LEN,
};

use dnam_kernels::canonicalize_zero_f32_bits;

use crate::math::fp16_to_f32;

/// Power-of-two capacity (`128` frames) for the shared `1x` `s_core` history ring serving
/// native `48 kHz` `T_dense` (`k in 1..=128` monic taps -> `0` duplicate `conv_ring`).
pub const T_DENSE_RING_CAP: usize = 128;
pub const T_DENSE_RING_MASK: usize = T_DENSE_RING_CAP - 1;

/// Cumulative `T_dense` tap counts at `48 kHz`: `Lite = 32`, `Full = 48`, `Pro = 96`, `Ultra = 128`.
pub const T_DENSE_LITE_TAPS: usize = 32;
pub const T_DENSE_FULL_DELTA_TAPS: usize = 16;
pub const T_DENSE_PRO_DELTA_TAPS: usize = 48;
pub const T_DENSE_ULTRA_DELTA_TAPS: usize = 32;
pub const T_DENSE_MAX_TAPS: usize =
    T_DENSE_LITE_TAPS + T_DENSE_FULL_DELTA_TAPS + T_DENSE_PRO_DELTA_TAPS + T_DENSE_ULTRA_DELTA_TAPS;

const _: () = assert!(T_DENSE_RING_CAP.is_power_of_two() && T_DENSE_MAX_TAPS == 128);

/// Evaluates one contiguous slice of `T_dense` `fp16` taps `[start_k..start_k + w_l.len()]`
/// (`k >= 1` monic lag offset, or `k >= 0` when `start_k == 0`) over the shared `128`-frame
/// stereo `s_core` ring at `write_idx` (`0 FDIV`, branchless bitmask wrap).
#[inline(always)]
#[must_use]
pub fn eval_t_dense_slice_stereo(
    w_l_fp16: &[u16],
    w_r_fp16: &[u16],
    ring_l: &[f32; T_DENSE_RING_CAP],
    ring_r: &[f32; T_DENSE_RING_CAP],
    write_idx: usize,
    start_lag: usize,
) -> [f32; 2] {
    let mut acc_l = 0.0_f32;
    let mut acc_r = 0.0_f32;
    let len = w_l_fp16.len().min(w_r_fp16.len());
    let mut i = 0_usize;
    while i < len {
        let idx = write_idx.wrapping_sub(start_lag + i) & T_DENSE_RING_MASK;
        acc_l += fp16_to_f32(w_l_fp16[i]) * ring_l[idx];
        acc_r += fp16_to_f32(w_r_fp16[i]) * ring_r[idx];
        i += 1;
    }
    [
        canonicalize_zero_f32_bits(acc_l),
        canonicalize_zero_f32_bits(acc_r),
    ]
}

/// Evaluates one contiguous slice of `T_dense` Left `fp16` taps (`0-ULP` parity with Left half of
/// [`eval_t_dense_slice_stereo`] for `1 -> 1` mono execution).
#[inline(always)]
#[must_use]
pub fn eval_t_dense_slice_mono(
    w_l_fp16: &[u16],
    ring_l: &[f32; T_DENSE_RING_CAP],
    write_idx: usize,
    start_lag: usize,
) -> f32 {
    let mut acc = 0.0_f32;
    let mut i = 0_usize;
    while i < w_l_fp16.len() {
        let idx = write_idx.wrapping_sub(start_lag + i) & T_DENSE_RING_MASK;
        acc += fp16_to_f32(w_l_fp16[i]) * ring_l[idx];
        i += 1;
    }
    canonicalize_zero_f32_bits(acc)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::f32_to_fp16;

    /// verify[dsp.cabinet.fir-kautz-bank]
    #[test]
    fn test_t_dense_slice_stereo_and_mono_0ulp_parity() {
        let mut ring_l = [0.0_f32; T_DENSE_RING_CAP];
        let mut ring_r = [0.0_f32; T_DENSE_RING_CAP];
        ring_l[10] = 1.0;
        ring_r[10] = 1.0;
        let mut wl = [0_u16; 32];
        wl[3] = f32_to_fp16(0.5);
        // write_idx = 14, start_lag = 1 => lag 1+3 = 4 => idx = 14 - 4 = 10.
        let st = eval_t_dense_slice_stereo(&wl, &wl, &ring_l, &ring_r, 14, 1);
        let mo = eval_t_dense_slice_mono(&wl, &ring_l, 14, 1);
        assert_eq!(st[0].to_bits(), 0.5_f32.to_bits());
        assert_eq!(st[1].to_bits(), 0.5_f32.to_bits());
        assert_eq!(mo.to_bits(), st[0].to_bits());
    }
}
