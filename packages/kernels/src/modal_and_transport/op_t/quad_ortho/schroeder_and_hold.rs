//! Partitioned Schroeder all-pass diffusion steps, `WE` hold lag counters, host write-lock
//! ring writes, and passive unitary `H_4(1)` `freeze_ortho_mix` hold recirculation
//! (`ref[dsp.op-t.diffuser.recurrence]`, `ref[dsp.op-t.ring.declaration]`,
//! `ref[dsp.op-t.loop.convex-shimmer-freeze]`).
//!
//! Strictly 32-bit, `#![no_std]`, zero `FDIV`/`FSQRT`/`IDIV`/`libm`.

use super::super::interp_and_window::valid_pow2_ring_len;
use crate::simd::{KernelVec4, flush_subnormal_f32_bits, scrub_and_flush_f32_bits};

/// Transport tank (`Op-T`) quad flag bit `1`: quad uses cold external delay storage rather than
/// inline ring (`bit 0` is reserved `0`; `bits 3..7` are reserved `0`).
pub const QUAD_FLAG_HAS_EXT: u8 = 0x02;

/// Transport tank (`Op-T`) quad flag bit `2`: host-owned lock bit freezing feedback & writes
/// cleanly (`bit 0` is reserved `0`; `bits 3..7` are reserved `0`).
pub const QUAD_FLAG_HOST_WRITE_LOCK: u8 = 0x04;

/// Maximum bounded Schroeder all-pass feedback magnitude (`|g| <= 0.75`).
const SCHROEDER_MAX_ABS_GAIN: f32 = 0.75;

const _: () = assert!((QUAD_FLAG_HAS_EXT | QUAD_FLAG_HOST_WRITE_LOCK) == 0x06);
const _: () = assert!(SCHROEDER_MAX_ABS_GAIN == 0.75);

#[inline(always)]
fn clamp_finite_unit(x: f32) -> f32 {
    if x >= 0.0 {
        if x <= 1.0 { x } else { 1.0 }
    } else {
        0.0
    }
}

#[inline(always)]
fn clamp_finite_schroeder_g(g: f32) -> f32 {
    if g >= -SCHROEDER_MAX_ABS_GAIN {
        if g <= SCHROEDER_MAX_ABS_GAIN {
            g
        } else {
            SCHROEDER_MAX_ABS_GAIN
        }
    } else if g < -SCHROEDER_MAX_ABS_GAIN {
        -SCHROEDER_MAX_ABS_GAIN
    } else {
        0.0
    }
}

/// Steps a single scalar partitioned Schroeder all-pass diffuser line (`|g| <= 0.75`).
#[inline(always)]
pub fn step_schroeder_allpass(
    x: f32,
    ring: &mut [f32],
    mask: usize,
    write_idx: usize,
    delay: usize,
    g: f32,
) -> f32 {
    if !valid_pow2_ring_len(ring.len(), mask) {
        return scrub_and_flush_f32_bits(x);
    }
    let a = clamp_finite_schroeder_g(g);
    let x_clean = if x.is_finite() { x } else { 0.0 };
    let r_idx = write_idx.wrapping_sub(delay) & mask;
    let w_idx = write_idx & mask;
    let delayed = ring[r_idx];
    let v = flush_subnormal_f32_bits(x_clean - a * delayed);
    let y = flush_subnormal_f32_bits(a * v + delayed);
    ring[w_idx] = v;
    y
}

/// Steps 4 parallel Schroeder all-pass diffuser lanes simultaneously in [`KernelVec4`].
#[inline(always)]
#[must_use]
pub fn step_schroeder_quad_vec4<V: KernelVec4>(x: V, delayed: V, g: V) -> (V, V) {
    let max_g = V::splat(SCHROEDER_MAX_ABS_GAIN);
    let min_g = V::splat(-SCHROEDER_MAX_ABS_GAIN);
    let a = g.clamp(min_g, max_g);
    let ring_write = x.fms(a, delayed).flush_subnormal();
    let y = delayed.fma(a, ring_write).flush_subnormal();
    (y, ring_write)
}

/// Advances one 32-bit `WE` hold offset counter branchlessly and returns `lag_k` in `[1, D_k]`:
/// `lag = select(o < D, D - o, D)`, `o' = select(o + 1 >= D, 0, o + 1)`.
#[inline(always)]
pub fn step_we_hold_lag(offset: &mut u32, delay_rounded: u32) -> u32 {
    let d = if delay_rounded > 0 { delay_rounded } else { 1 };
    let o = *offset;
    let lag = if o < d { d - o } else { d };
    *offset = if o.saturating_add(1) >= d { 0 } else { o + 1 };
    lag
}

/// Compact 16-bit inline-ring variant of [`step_we_hold_lag`].
#[inline(always)]
pub fn step_we_hold_lag_u16(offset: &mut u16, delay_rounded: u32) -> u32 {
    let mut wide = u32::from(*offset);
    let lag = step_we_hold_lag(&mut wide, delay_rounded);
    *offset = wide as u16;
    lag
}

/// Writes `val` to a power-of-two `f32` delay ring only when `(flags & QUAD_FLAG_HOST_WRITE_LOCK) == 0`,
/// guaranteeing exact `0-ULP` ring hold whenever host write lock is active (`ref[dsp.op-t.ring.declaration]`).
#[inline(always)]
pub fn write_ring_with_we_f32(
    ring: &mut [f32],
    mask: usize,
    write_idx: usize,
    val: f32,
    flags: u8,
) {
    if (flags & QUAD_FLAG_HOST_WRITE_LOCK) == 0 && valid_pow2_ring_len(ring.len(), mask) {
        ring[write_idx & mask] = flush_subnormal_f32_bits(val);
    }
}

/// Boolean-freeze wrapper delegating to [`write_ring_with_we_f32`].
#[inline(always)]
pub fn write_ring_with_freeze_f32(
    ring: &mut [f32],
    mask: usize,
    write_idx: usize,
    val: f32,
    freeze: bool,
) {
    let flags = if freeze { QUAD_FLAG_HOST_WRITE_LOCK } else { 0 };
    write_ring_with_we_f32(ring, mask, write_idx, val, flags);
}

/// Computes passive unitary freeze hold recirculation `r_hold = (1 - m) * r_win + m * H_4(1)(r_win)`
/// where `m = clamp(freeze_ortho_mix, 0.0, 1.0)` and `||H_4(1)||_2 == 1.0`
/// (`ref[dsp.op-t.loop.convex-shimmer-freeze]`).
#[inline(always)]
#[must_use]
pub fn compute_freeze_r_hold_vec4<V: KernelVec4>(r_win: V, freeze_ortho_mix: f32) -> V {
    let m = clamp_finite_unit(freeze_ortho_mix);
    if m <= 0.0 {
        return r_win;
    }
    let half_sum = 0.5 * r_win.horizontal_sum();
    let h4 = r_win.sub(V::splat(half_sum));
    if m >= 1.0 {
        h4
    } else {
        r_win.mul(V::splat(1.0 - m)).fma(V::splat(m), h4)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simd::GpuVec4;
    use proptest::prelude::*;

    #[test]
    fn test_schroeder_hold_write_lock_and_freeze_r_hold() {
        let mut ap_ring = [0.0_f32; 16];
        let (mut energy_in, mut energy_out) = (0.0_f64, 0.0_f64);
        for n in 0..512 {
            let x = if n == 0 { 1.0_f32 } else { 0.0_f32 };
            let y = step_schroeder_allpass(x, &mut ap_ring, 15, n, 5, 1.25);
            energy_in += f64::from(x) * f64::from(x);
            energy_out += f64::from(y) * f64::from(y);
        }
        assert!((energy_out - energy_in).abs() < 1.0e-4);
        assert!(step_schroeder_allpass(f32::NAN, &mut ap_ring, 15, 0, 1, f32::NAN).abs() <= 1.0);
        assert_eq!(step_schroeder_allpass(0.25, &mut [], 0, 0, 1, 0.5), 0.25);
        assert_eq!(step_schroeder_allpass(f32::NAN, &mut [], 0, 0, 1, 0.5), 0.0);

        let (yq, wq) = step_schroeder_quad_vec4(
            GpuVec4::from_array([1.0, -1.0, 0.5, 0.0]),
            GpuVec4::from_array([0.2, -0.4, 0.1, 0.8]),
            GpuVec4::from_array([0.5, -0.5, 2.0, -2.0]),
        );
        assert!((wq.to_array()[2] - (0.5 - 0.75 * 0.1)).abs() < 1.0e-6);
        assert!((yq.to_array()[3] - (0.8 - 0.75 * (0.0 + 0.75 * 0.8))).abs() < 1.0e-6);

        let mut freeze_ring = [1.25_f32; 8];
        let before = freeze_ring;
        write_ring_with_freeze_f32(&mut freeze_ring, 7, 3, -99.0, true);
        assert_eq!(freeze_ring.map(f32::to_bits), before.map(f32::to_bits));
        write_ring_with_freeze_f32(&mut freeze_ring, 7, 3, -2.5, false);
        assert_eq!(freeze_ring[3], -2.5);

        let mut off16: u16 = 0;
        let lags: [u32; 6] = core::array::from_fn(|_| step_we_hold_lag_u16(&mut off16, 5));
        assert_eq!(lags, [5, 4, 3, 2, 1, 5]);
        let mut stale_off = 9_u32;
        assert_eq!(step_we_hold_lag(&mut stale_off, 5), 5);
        assert_eq!(stale_off, 0);

        let r = GpuVec4::from_array([1.0, -0.5, 0.25, -0.75]);
        assert_eq!(
            compute_freeze_r_hold_vec4(r, 0.0)
                .to_array()
                .map(f32::to_bits),
            r.to_array().map(f32::to_bits)
        );
        assert_eq!(
            compute_freeze_r_hold_vec4(r, f32::NAN)
                .to_array()
                .map(f32::to_bits),
            r.to_array().map(f32::to_bits)
        );
        let r_unitary = compute_freeze_r_hold_vec4(r, 1.0).to_array();
        let norm_in: f64 = r
            .to_array()
            .iter()
            .map(|&v| f64::from(v) * f64::from(v))
            .sum();
        let norm_out: f64 = r_unitary.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
        assert!((norm_out - norm_in).abs() < 1.0e-6);
    }

    proptest! {
        #[test]
        fn prop_freeze_r_hold_is_nonexpansive_and_unitary_at_one(
            r in prop::array::uniform4(-16.0_f32..16.0_f32),
            m in 0.0_f32..=1.0_f32,
        ) {
            let v = GpuVec4::from_array(r);
            let h = compute_freeze_r_hold_vec4(v, m).to_array();
            let norm_in: f64 = r.iter().map(|&x| f64::from(x) * f64::from(x)).sum();
            let norm_out: f64 = h.iter().map(|&x| f64::from(x) * f64::from(x)).sum();
            prop_assert!(norm_out <= norm_in + 1.0e-4);
            let h1 = compute_freeze_r_hold_vec4(v, 1.0).to_array();
            let norm_1: f64 = h1.iter().map(|&x| f64::from(x) * f64::from(x)).sum();
            prop_assert!((norm_1 - norm_in).abs() <= 1.0e-4 * norm_in.max(1.0));
        }
    }
}
