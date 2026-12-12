//! Cascaded `Node 2` static early-reflection bank (`SparseErBank8Hot`, `128 B` = `2 CL` per
//! tier, `8 / 16 / 24 / 32` taps across `Lite..Ultra`; `ADR-0030`,
//! `ref[dsp.cabinet.fir-kautz-bank]`).
//!
//! Strictly `#![no_std]`, `!alloc`, `#![forbid(unsafe_code)]`, zero `FDIV`/`FSQRT`/`IDIV`/`libm`.

#![forbid(unsafe_code)]

use core::mem::{align_of, size_of};

use dnam_kernels::{
    ER_SPARSE_DELAY_FRAC_INV_F32, ER_SPARSE_DELAY_FRAC_MASK, ER_SPARSE_DELAY_FRAC_SCALE_F32,
    ER_SPARSE_MAX_DELAY_Q6, canonicalize_zero_f32_bits, f32_to_fp16, fp16_to_f32,
};

use crate::bin::SparseErBank8Wire;
use crate::math::{clamp_finite_f32, const_exp2_f64, exp_f64, rcp_nr6_f64, round_half_away_f64};

/// Exact hot L1D footprint of one 8-tap `T_sparse_ER` bank (`128 B` = `2 CL`).
pub const SPARSE_ER_BANK8_HOT_BYTES: usize = 128;

const INV_48K_F64: f64 = 1.0 / 48_000.0;
const MAX_ER_GAIN: f32 = 16.0;
const MAX_ER_DAMP_POLE: f32 = 0.999;

/// Exact `128 B` (`align(4)`) `8`-tap `Node 2` cascaded static early-reflection bank
/// (`delay_q6` in 10.6 fixed-point host samples, `fp16` L/R gains & damping poles, and full `f32`
/// recursive 1-pole damping state for `0-ULP` Zero-DC stability across `44.1..384 kHz`).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct SparseErBank8Hot {
    /// Rate-hydrated 10.6 fixed-point lag in `1x` host samples (`0` = inactive tap; `16 B`).
    pub delay_q6: [u16; 8],
    /// Left tap gain encoded in IEEE-754 `fp16` (`16 B`).
    pub gain_l_fp16: [u16; 8],
    /// Right tap gain encoded in IEEE-754 `fp16` (`16 B`).
    pub gain_r_fp16: [u16; 8],
    /// Rate-hydrated 1-pole low-pass damping pole `p in [0.0, 0.999]` (`0.0` = unfiltered; `16 B`).
    pub damp_pole_fp16: [u16; 8],
    /// Left channel 1-pole damping recursive state (`32 B`, `f32` for exact Zero-DC).
    pub damp_state_l: [f32; 8],
    /// Right channel 1-pole damping recursive state (`32 B`, `f32` for exact Zero-DC).
    pub damp_state_r: [f32; 8],
}

const _: () = assert!(size_of::<SparseErBank8Hot>() == SPARSE_ER_BANK8_HOT_BYTES);
const _: () = assert!(align_of::<SparseErBank8Hot>() == 4);

impl Default for SparseErBank8Hot {
    #[inline]
    fn default() -> Self {
        Self::zero()
    }
}

impl SparseErBank8Hot {
    /// Creates an idle zero-initialized [`SparseErBank8Hot`] at canonical `+0.0` equilibrium.
    #[inline]
    #[must_use]
    pub const fn zero() -> Self {
        Self {
            delay_q6: [0; 8],
            gain_l_fp16: [0; 8],
            gain_r_fp16: [0; 8],
            damp_pole_fp16: [0; 8],
            damp_state_l: [0.0; 8],
            damp_state_r: [0.0; 8],
        }
    }

    /// Resets all 1-pole damping states to canonical `+0.0`.
    #[inline]
    pub fn reset_state(&mut self) {
        self.damp_state_l = [0.0; 8];
        self.damp_state_r = [0.0; 8];
    }

    /// Hydrates `SparseErBank8Hot` from continuous-time [`SparseErBank8Wire`] for host rate
    /// `f_s_vm_hz` across `44.1..384 kHz` (`0 FDIV` via `rcp_nr6_f64`), preserving damping state.
    pub fn hydrate_from_wire(&mut self, wire: &SparseErBank8Wire, f_s_vm_hz: f64) {
        let fs = if f_s_vm_hz.is_finite() && f_s_vm_hz > 0.0 {
            f_s_vm_hz
        } else {
            48_000.0
        };
        let scale_48k = fs * INV_48K_F64;
        let inv_fs = rcp_nr6_f64(fs);
        for i in 0..8 {
            let d48 = clamp_finite_f32(wire.delay_samples_48k[i].get(), 0.0, 1020.0, 0.0);
            let gl = clamp_finite_f32(wire.gain_l_f32[i].get(), -MAX_ER_GAIN, MAX_ER_GAIN, 0.0);
            let gr = clamp_finite_f32(wire.gain_r_f32[i].get(), -MAX_ER_GAIN, MAX_ER_GAIN, 0.0);
            let active = d48 > 0.0 && (gl != 0.0 || gr != 0.0);
            if !active {
                self.delay_q6[i] = 0;
                self.gain_l_fp16[i] = 0;
                self.gain_r_fp16[i] = 0;
                self.damp_pole_fp16[i] = 0;
                continue;
            }
            let d_host = f64::from(d48) * scale_48k;
            let q6 = round_half_away_f64(d_host * f64::from(ER_SPARSE_DELAY_FRAC_SCALE_F32))
                .clamp(64.0, f64::from(ER_SPARSE_MAX_DELAY_Q6)) as u16;
            self.delay_q6[i] = q6;
            self.gain_l_fp16[i] = f32_to_fp16(gl);
            self.gain_r_fp16[i] = f32_to_fp16(gr);

            let log2_fc = wire.damp_log2_fc_hz[i].get();
            let pole = if log2_fc.is_finite() && log2_fc > 0.0 {
                let fc = const_exp2_f64(f64::from(log2_fc).clamp(3.0, 16.0));
                (exp_f64(-(core::f64::consts::TAU * fc * inv_fs).clamp(0.0, 40.0)) as f32)
                    .clamp(0.0, MAX_ER_DAMP_POLE)
            } else {
                0.0
            };
            self.damp_pole_fp16[i] = f32_to_fp16(pole);
        }
    }

    /// Evaluates all 8 stereo taps against the power-of-two `s_cab` history rings (`ring_l`,
    /// `ring_r`) at `write_idx` (`mask = cap - 1`, `0 FDIV`, branchless wrap).
    #[inline]
    pub fn step_stereo(
        &mut self,
        ring_l: &[f32],
        ring_r: &[f32],
        write_idx: usize,
        mask: usize,
    ) -> [f32; 2] {
        let mut acc_l = 0.0_f32;
        let mut acc_r = 0.0_f32;
        let mut i = 0_usize;
        while i < 8 {
            let q6 = self.delay_q6[i];
            if q6 != 0 {
                let d_int = (q6 >> 6) as usize;
                let frac = (q6 & ER_SPARSE_DELAY_FRAC_MASK) as f32 * ER_SPARSE_DELAY_FRAC_INV_F32;
                let idx0 = write_idx.wrapping_sub(d_int) & mask;
                let idx1 = write_idx.wrapping_sub(d_int + 1) & mask;
                let xl0 = ring_l[idx0];
                let xr0 = ring_r[idx0];
                let raw_l = xl0 + frac * (ring_l[idx1] - xl0);
                let raw_r = xr0 + frac * (ring_r[idx1] - xr0);
                let p = fp16_to_f32(self.damp_pole_fp16[i]);
                let (yl, yr) = if p > 0.0 {
                    let one_m_p = 1.0 - p;
                    let sl = canonicalize_zero_f32_bits(one_m_p * raw_l + p * self.damp_state_l[i]);
                    let sr = canonicalize_zero_f32_bits(one_m_p * raw_r + p * self.damp_state_r[i]);
                    self.damp_state_l[i] = sl;
                    self.damp_state_r[i] = sr;
                    (sl, sr)
                } else {
                    (raw_l, raw_r)
                };
                acc_l += fp16_to_f32(self.gain_l_fp16[i]) * yl;
                acc_r += fp16_to_f32(self.gain_r_fp16[i]) * yr;
            }
            i += 1;
        }
        [
            canonicalize_zero_f32_bits(acc_l),
            canonicalize_zero_f32_bits(acc_r),
        ]
    }

    /// Evaluates all 8 mono taps on `ring_l` (`0-ULP` bit-identical to `step_stereo` Left half).
    #[inline]
    pub fn step_mono(&mut self, ring_l: &[f32], write_idx: usize, mask: usize) -> f32 {
        let mut acc_l = 0.0_f32;
        let mut i = 0_usize;
        while i < 8 {
            let q6 = self.delay_q6[i];
            if q6 != 0 {
                let d_int = (q6 >> 6) as usize;
                let frac = (q6 & ER_SPARSE_DELAY_FRAC_MASK) as f32 * ER_SPARSE_DELAY_FRAC_INV_F32;
                let idx0 = write_idx.wrapping_sub(d_int) & mask;
                let idx1 = write_idx.wrapping_sub(d_int + 1) & mask;
                let xl0 = ring_l[idx0];
                let raw_l = xl0 + frac * (ring_l[idx1] - xl0);
                let p = fp16_to_f32(self.damp_pole_fp16[i]);
                let yl = if p > 0.0 {
                    let one_m_p = 1.0 - p;
                    let sl = canonicalize_zero_f32_bits(one_m_p * raw_l + p * self.damp_state_l[i]);
                    self.damp_state_l[i] = sl;
                    sl
                } else {
                    raw_l
                };
                acc_l += fp16_to_f32(self.gain_l_fp16[i]) * yl;
            }
            i += 1;
        }
        canonicalize_zero_f32_bits(acc_l)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use zerocopy::FromZeros;
    use zerocopy::byteorder::little_endian::F32;

    #[test]
    fn test_sparse_er_bank8_hot_hydration_rates_damping_and_mono_0ulp_parity() {
        assert_eq!(size_of::<SparseErBank8Hot>(), 128);
        let mut wire = SparseErBank8Wire::new_zeroed();
        wire.delay_samples_48k[0] = F32::new(10.0);
        wire.gain_l_f32[0] = F32::new(0.5);
        wire.gain_r_f32[0] = F32::new(0.5);
        wire.damp_log2_fc_hz[0] = F32::new(11.0); // 2048 Hz

        let mut st_48 = SparseErBank8Hot::zero();
        let mut mo_48 = SparseErBank8Hot::zero();
        st_48.hydrate_from_wire(&wire, 48_000.0);
        mo_48.hydrate_from_wire(&wire, 48_000.0);
        assert_eq!(st_48.delay_q6[0], 10 * 64);
        assert!(fp16_to_f32(st_48.damp_pole_fp16[0]) > 0.5);

        let mut st_384 = SparseErBank8Hot::zero();
        st_384.hydrate_from_wire(&wire, 384_000.0);
        assert_eq!(st_384.delay_q6[0], 80 * 64);

        let mut ring = [0.0_f32; 128];
        for n in 0..32 {
            ring[n & 127] = if n == 0 { 1.0 } else { 0.0 };
            let y_st = st_48.step_stereo(&ring, &ring, n, 127);
            let y_mo = mo_48.step_mono(&ring, n, 127);
            assert_eq!(y_st[0].to_bits(), y_st[1].to_bits());
            assert_eq!(y_st[0].to_bits(), y_mo.to_bits());
        }
        st_48.reset_state();
        assert_eq!(st_48.damp_state_l, [0.0; 8]);
    }
}
