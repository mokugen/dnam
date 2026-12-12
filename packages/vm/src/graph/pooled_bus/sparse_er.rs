//! `SONA v5.0` cascaded `8`-tap early-reflection bank (`SparseErBank8Hot` `64 B` hot cache line +
//! `SparseErDampState` `64 B` full `f32` damping state) hydrated from continuous-time
//! `SparseErBank8Wire` across `44.1..384 kHz` (`ADR-0030`, `ref[dsp.op-m.kautz.er-sparse-bank]`).
//!
//! Strictly `#![no_std]`, `!alloc`, `#![forbid(unsafe_code)]`, zero `FDIV`/`FSQRT`/`IDIV`/`libm`.

#![forbid(unsafe_code)]

use core::mem::{align_of, size_of};

use dnam_kernels::{
    ER_SPARSE_DELAY_FRAC_INV_F32, ER_SPARSE_DELAY_FRAC_MASK, ER_SPARSE_MAX_DELAY_INT,
    MAX_PARALRU_R_F32, canonicalize_zero_f32_bits,
};

use crate::bin::SparseErBank8Wire;
use crate::math::{
    MathBackend, clamp_finite_f32, exp_f64, f32_to_fp16, fp16_to_f32, powf_f64, rcp_nr6_f64,
    round_half_away_f64,
};

/// Exact hot L1D footprint of [`SparseErBank8Hot`] (`64 B == 1 CL`).
pub const SPARSE_ER_BANK8_HOT_BYTES: usize = 64;

/// Exact full-`f32` damping state footprint of [`SparseErDampState`] (`64 B`).
pub const SPARSE_ER_DAMP_STATE_BYTES: usize = 64;

const REF_RATE_48K_F64: f64 = 48_000.0;
const INV_48K_F64: f64 = 1.0 / REF_RATE_48K_F64;
const ER_SPARSE_MAX_GAIN: f32 = 8.0;

/// Exact `64 B` (`1 CL`, `align(2)`) hot early-reflection bank (`8` cascaded taps per tier,
/// `[8, 16, 24, 32]` cumulative across `Lite..Ultra`), reading the shared `1x` `s_cab` history
/// ring (`ref[dsp.op-m.kautz.er-sparse-bank]`).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct SparseErBank8Hot {
    /// Fixed-point `Q10.6` fractional lag in host `1x` samples (`0` = inactive tap, `16 B`).
    pub delay_q6: [u16; 8],
    /// Left tap gains encoded as `fp16` (`16 B`).
    pub gain_l_fp16: [u16; 8],
    /// Right tap gains encoded as `fp16` (`16 B`).
    pub gain_r_fp16: [u16; 8],
    /// One-pole lowpass damping poles `p in [0.0, MAX_PARALRU_R_F32]` (`0` = full-band, `16 B`).
    pub damp_pole_fp16: [u16; 8],
}

const _: () = assert!(size_of::<SparseErBank8Hot>() == SPARSE_ER_BANK8_HOT_BYTES);
const _: () = assert!(align_of::<SparseErBank8Hot>() == 2);

/// Full-`f32` (`64 B`) one-pole damping state paired with [`SparseErBank8Hot`] (stored in
/// `SonaColdTail`, touched strictly when `damp_pole_fp16[i] != 0` — zero `fp16` quantization).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct SparseErDampState {
    /// Left one-pole damping filter states across 8 taps (`32 B`).
    pub state_l: [f32; 8],
    /// Right one-pole damping filter states across 8 taps (`32 B`).
    pub state_r: [f32; 8],
}

const _: () = assert!(size_of::<SparseErDampState>() == SPARSE_ER_DAMP_STATE_BYTES);
const _: () = assert!(align_of::<SparseErDampState>() == 4);

impl SparseErDampState {
    /// Zero-initialized damping state at canonical `+0.0` equilibrium.
    #[inline]
    #[must_use]
    pub const fn zero() -> Self {
        Self {
            state_l: [0.0; 8],
            state_r: [0.0; 8],
        }
    }

    /// Resets Left and Right damping states to canonical `+0.0`.
    #[inline]
    pub fn reset(&mut self) {
        self.state_l = [0.0; 8];
        self.state_r = [0.0; 8];
    }
}

impl SparseErBank8Hot {
    /// Creates an idle zero-initialized [`SparseErBank8Hot`] (`0` active taps).
    #[inline]
    #[must_use]
    pub const fn zero() -> Self {
        Self {
            delay_q6: [0; 8],
            gain_l_fp16: [0; 8],
            gain_r_fp16: [0; 8],
            damp_pole_fp16: [0; 8],
        }
    }

    /// Hydrates a [`SparseErBank8Hot`] from a continuous-time [`SparseErBank8Wire`] at host `1x`
    /// rate `host_rate_hz` (`44.1..384 kHz`, `0 FDIV`, `!libm`).
    #[must_use]
    pub fn from_wire(wire: &SparseErBank8Wire, host_rate_hz: f64) -> Self {
        let fs = if host_rate_hz.is_finite() && host_rate_hz >= 44_100.0 {
            host_rate_hz
        } else {
            REF_RATE_48K_F64
        };
        let scale = fs * INV_48K_F64;
        let inv_fs = rcp_nr6_f64(fs);
        let max_q6 = ((ER_SPARSE_MAX_DELAY_INT - 2) << 6) as f64;
        let mut out = Self::zero();
        for i in 0..8 {
            let d48 = clamp_finite_f32(wire.delay_samples_48k[i].get(), 0.0, 2_048.0, 0.0);
            let gl = clamp_finite_f32(
                wire.gain_l_f32[i].get(),
                -ER_SPARSE_MAX_GAIN,
                ER_SPARSE_MAX_GAIN,
                0.0,
            );
            let gr = clamp_finite_f32(
                wire.gain_r_f32[i].get(),
                -ER_SPARSE_MAX_GAIN,
                ER_SPARSE_MAX_GAIN,
                0.0,
            );
            if d48 <= 0.0 || (gl == 0.0 && gr == 0.0) {
                continue;
            }
            let d_host_q6 = round_half_away_f64(f64::from(d48) * scale * 64.0).clamp(64.0, max_q6);
            out.delay_q6[i] = d_host_q6 as u16;
            out.gain_l_fp16[i] = f32_to_fp16(gl);
            out.gain_r_fp16[i] = f32_to_fp16(gr);

            let log2_fc = wire.damp_log2_fc_hz[i].get();
            if log2_fc.is_finite() && log2_fc > 0.0 {
                let fc = powf_f64(
                    2.0,
                    f64::from(log2_fc.clamp(core::f32::consts::LOG2_10, 18.0)),
                );
                let p = exp_f64(-core::f64::consts::TAU * fc * inv_fs) as f32;
                out.damp_pole_fp16[i] =
                    f32_to_fp16(clamp_finite_f32(p, 0.0, MAX_PARALRU_R_F32, 0.0));
            }
        }
        out
    }

    /// Evaluates all 8 stereo taps against a power-of-two `1x` history ring (`ring_l`, `ring_r`)
    /// at `write_idx` (`mask = cap - 1`, `0 FDIV`, branchless wrap).
    #[inline]
    pub fn step_stereo(
        &self,
        damp: &mut SparseErDampState,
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
                let p_bits = self.damp_pole_fp16[i];
                let (yl, yr) = if p_bits != 0 {
                    let p = fp16_to_f32(p_bits);
                    let one_m_p = 1.0 - p;
                    let sl = canonicalize_zero_f32_bits(one_m_p * raw_l + p * damp.state_l[i]);
                    let sr = canonicalize_zero_f32_bits(one_m_p * raw_r + p * damp.state_r[i]);
                    damp.state_l[i] = sl;
                    damp.state_r[i] = sr;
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
    pub fn step_mono(
        &self,
        damp: &mut SparseErDampState,
        ring_l: &[f32],
        write_idx: usize,
        mask: usize,
    ) -> f32 {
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
                let p_bits = self.damp_pole_fp16[i];
                let yl = if p_bits != 0 {
                    let p = fp16_to_f32(p_bits);
                    let one_m_p = 1.0 - p;
                    let sl = canonicalize_zero_f32_bits(one_m_p * raw_l + p * damp.state_l[i]);
                    damp.state_l[i] = sl;
                    damp.state_r[i] = sl;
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
    /// Hardware-SIMD `fp16`-decoded stereo step (`0-ULP` bit-identical to [`Self::step_stereo`]).
    #[inline]
    pub(crate) fn step_stereo_backend<B: MathBackend>(
        &self,
        damp: &mut SparseErDampState,
        ring_l: &[f32],
        ring_r: &[f32],
        write_idx: usize,
        mask: usize,
    ) -> [f32; 2] {
        if self.delay_q6 == [0; 8] {
            return [0.0, 0.0];
        }
        let gl0 = B::fp16x4_to_f32x4(&[
            self.gain_l_fp16[0],
            self.gain_l_fp16[1],
            self.gain_l_fp16[2],
            self.gain_l_fp16[3],
        ]);
        let gl1 = B::fp16x4_to_f32x4(&[
            self.gain_l_fp16[4],
            self.gain_l_fp16[5],
            self.gain_l_fp16[6],
            self.gain_l_fp16[7],
        ]);
        let gr0 = B::fp16x4_to_f32x4(&[
            self.gain_r_fp16[0],
            self.gain_r_fp16[1],
            self.gain_r_fp16[2],
            self.gain_r_fp16[3],
        ]);
        let gr1 = B::fp16x4_to_f32x4(&[
            self.gain_r_fp16[4],
            self.gain_r_fp16[5],
            self.gain_r_fp16[6],
            self.gain_r_fp16[7],
        ]);
        let p0 = B::fp16x4_to_f32x4(&[
            self.damp_pole_fp16[0],
            self.damp_pole_fp16[1],
            self.damp_pole_fp16[2],
            self.damp_pole_fp16[3],
        ]);
        let p1 = B::fp16x4_to_f32x4(&[
            self.damp_pole_fp16[4],
            self.damp_pole_fp16[5],
            self.damp_pole_fp16[6],
            self.damp_pole_fp16[7],
        ]);
        let gl = [
            gl0[0], gl0[1], gl0[2], gl0[3], gl1[0], gl1[1], gl1[2], gl1[3],
        ];
        let gr = [
            gr0[0], gr0[1], gr0[2], gr0[3], gr1[0], gr1[1], gr1[2], gr1[3],
        ];
        let poles = [p0[0], p0[1], p0[2], p0[3], p1[0], p1[1], p1[2], p1[3]];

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
                let (yl, yr) = if self.damp_pole_fp16[i] != 0 {
                    let p = poles[i];
                    let one_m_p = 1.0 - p;
                    let sl = canonicalize_zero_f32_bits(one_m_p * raw_l + p * damp.state_l[i]);
                    let sr = canonicalize_zero_f32_bits(one_m_p * raw_r + p * damp.state_r[i]);
                    damp.state_l[i] = sl;
                    damp.state_r[i] = sr;
                    (sl, sr)
                } else {
                    (raw_l, raw_r)
                };
                acc_l += gl[i] * yl;
                acc_r += gr[i] * yr;
            }
            i += 1;
        }
        [
            canonicalize_zero_f32_bits(acc_l),
            canonicalize_zero_f32_bits(acc_r),
        ]
    }

    /// Hardware-SIMD `fp16`-decoded mono step (`0-ULP` bit-identical to [`Self::step_mono`]).
    #[inline]
    pub(crate) fn step_mono_backend<B: MathBackend>(
        &self,
        damp: &mut SparseErDampState,
        ring_l: &[f32],
        write_idx: usize,
        mask: usize,
    ) -> f32 {
        if self.delay_q6 == [0; 8] {
            return 0.0;
        }
        let gl0 = B::fp16x4_to_f32x4(&[
            self.gain_l_fp16[0],
            self.gain_l_fp16[1],
            self.gain_l_fp16[2],
            self.gain_l_fp16[3],
        ]);
        let gl1 = B::fp16x4_to_f32x4(&[
            self.gain_l_fp16[4],
            self.gain_l_fp16[5],
            self.gain_l_fp16[6],
            self.gain_l_fp16[7],
        ]);
        let p0 = B::fp16x4_to_f32x4(&[
            self.damp_pole_fp16[0],
            self.damp_pole_fp16[1],
            self.damp_pole_fp16[2],
            self.damp_pole_fp16[3],
        ]);
        let p1 = B::fp16x4_to_f32x4(&[
            self.damp_pole_fp16[4],
            self.damp_pole_fp16[5],
            self.damp_pole_fp16[6],
            self.damp_pole_fp16[7],
        ]);
        let gl = [
            gl0[0], gl0[1], gl0[2], gl0[3], gl1[0], gl1[1], gl1[2], gl1[3],
        ];
        let poles = [p0[0], p0[1], p0[2], p0[3], p1[0], p1[1], p1[2], p1[3]];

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
                let yl = if self.damp_pole_fp16[i] != 0 {
                    let p = poles[i];
                    let one_m_p = 1.0 - p;
                    let sl = canonicalize_zero_f32_bits(one_m_p * raw_l + p * damp.state_l[i]);
                    damp.state_l[i] = sl;
                    damp.state_r[i] = sl;
                    sl
                } else {
                    raw_l
                };
                acc_l += gl[i] * yl;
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
        assert_eq!(size_of::<SparseErBank8Hot>(), 64);
        assert_eq!(size_of::<SparseErDampState>(), 64);
        let mut wire = SparseErBank8Wire::new_zeroed();
        wire.delay_samples_48k[0] = F32::new(4.5);
        wire.gain_l_f32[0] = F32::new(0.5);
        wire.gain_r_f32[0] = F32::new(0.5);
        wire.damp_log2_fc_hz[0] = F32::new(11.0); // 2048 Hz

        let bank_48 = SparseErBank8Hot::from_wire(&wire, 48_000.0);
        let bank_96 = SparseErBank8Hot::from_wire(&wire, 96_000.0);
        let bank_384 = SparseErBank8Hot::from_wire(&wire, 384_000.0);
        assert_eq!(bank_48.delay_q6[0], 288); // 4.5 * 64
        assert_eq!(bank_96.delay_q6[0], 576); // 9.0 * 64
        assert_eq!(bank_384.delay_q6[0], 2304); // 36.0 * 64
        assert!(fp16_to_f32(bank_384.damp_pole_fp16[0]) > fp16_to_f32(bank_48.damp_pole_fp16[0]));

        let mut ring = [0.0_f32; 64];
        ring[0] = 1.0;
        let mut damp_st = SparseErDampState::zero();
        let mut damp_mo = SparseErDampState::zero();
        let y_st = bank_48.step_stereo(&mut damp_st, &ring, &ring, 5, 63);
        let y_mo = bank_48.step_mono(&mut damp_mo, &ring, 5, 63);
        assert_eq!(y_st[0].to_bits(), y_st[1].to_bits());
        assert_eq!(y_st[0].to_bits(), y_mo.to_bits());
        assert!(y_st[0] > 0.0);

        let mut damp_stb = SparseErDampState::zero();
        let mut damp_mob = SparseErDampState::zero();
        let y_stb = bank_48.step_stereo_backend::<crate::math::DefaultMathBackend>(
            &mut damp_stb,
            &ring,
            &ring,
            5,
            63,
        );
        let y_mob = bank_48.step_mono_backend::<crate::math::DefaultMathBackend>(
            &mut damp_mob,
            &ring,
            5,
            63,
        );
        assert_eq!(y_stb[0].to_bits(), y_st[0].to_bits());
        assert_eq!(y_stb[1].to_bits(), y_st[1].to_bits());
        assert_eq!(y_mob.to_bits(), y_mo.to_bits());

        let mut undamped = bank_48;
        undamped.damp_pole_fp16[0] = 0;
        let y_ust = undamped.step_stereo_backend::<crate::math::DefaultMathBackend>(
            &mut damp_stb,
            &ring,
            &ring,
            5,
            63,
        );
        let y_umo = undamped.step_mono_backend::<crate::math::DefaultMathBackend>(
            &mut damp_mob,
            &ring,
            5,
            63,
        );
        assert_eq!(y_ust[0].to_bits(), y_umo.to_bits());
        assert_eq!(
            SparseErBank8Hot::zero().step_stereo_backend::<crate::math::DefaultMathBackend>(
                &mut damp_stb,
                &ring,
                &ring,
                5,
                63
            ),
            [0.0, 0.0]
        );
        assert_eq!(
            SparseErBank8Hot::zero().step_mono_backend::<crate::math::DefaultMathBackend>(
                &mut damp_mob,
                &ring,
                5,
                63
            ),
            0.0
        );

        damp_st.reset();
        assert_eq!(damp_st.state_l[0], 0.0);
    }
}
