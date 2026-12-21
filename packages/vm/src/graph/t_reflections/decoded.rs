//! Pre-decoded cold `f32` runtime coefficients and `4`-frame SIMD Catmull-Rom gather runners
//! (`step_stereo_chunk4`, `step_mono_chunk4`) for [`TransportReflBank16Hot`] (`#![no_std]`,
//! `!alloc`, `#![forbid(unsafe_code)]`, `0 FDIV`/`0 FSQRT`/`0 IDIV`, `0-ULP` chunk parity).

#![forbid(unsafe_code)]

use dnam_kernels::{
    KernelVec4, ReflectionLagCoeffs, canonicalize_zero_f32_bits,
    gather_reflection_catmull_rom_chunk4_vec4, gather_reflection_catmull_rom_f32,
};

use crate::math::MathBackend;

use super::{T_REFL_BANK_TAPS, TransportReflBank16Hot, TransportReflDampState};

/// Pre-decoded cold `f32` runtime coefficients for [`TransportReflBank16Hot`], stored in
/// `SonaColdTail` (`+0 B` in `4,160 B` `SonaLiteHotPrefixV5`) so `48 kHz` stepping performs zero
/// per-sample `fp16` unpacking, zero `floor_f32`, and zero idle-tap scanning (`0-ULP` parity).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct TransportReflDecodedCold {
    pub lags: [ReflectionLagCoeffs; T_REFL_BANK_TAPS],
    pub gl: [f32; T_REFL_BANK_TAPS],
    pub gr: [f32; T_REFL_BANK_TAPS],
    pub poles: [f32; T_REFL_BANK_TAPS],
    pub one_m_poles: [f32; T_REFL_BANK_TAPS],
    pub active_indices: [u8; T_REFL_BANK_TAPS],
    pub max_d_int: usize,
    pub damp_mask: u16,
    pub active_count: u8,
    pub mono_symmetric: bool,
}

impl Default for TransportReflDecodedCold {
    #[inline]
    fn default() -> Self {
        Self::zero()
    }
}

impl TransportReflDecodedCold {
    /// Zero-initialized idle reflection decoder cache (`active_count == 0`).
    #[inline]
    #[must_use]
    pub const fn zero() -> Self {
        Self {
            lags: [ReflectionLagCoeffs {
                d_int: 1,
                mu: 0.0,
                one_m_mu: 1.0,
                half_mu_omm: 0.0,
            }; T_REFL_BANK_TAPS],
            gl: [0.0; T_REFL_BANK_TAPS],
            gr: [0.0; T_REFL_BANK_TAPS],
            poles: [0.0; T_REFL_BANK_TAPS],
            one_m_poles: [1.0; T_REFL_BANK_TAPS],
            active_indices: [0; T_REFL_BANK_TAPS],
            max_d_int: 0,
            damp_mask: 0,
            active_count: 0,
            mono_symmetric: true,
        }
    }

    /// Pre-decodes static `fp16` gains, damping poles, and fractional Catmull-Rom interpolation
    /// factors from `hot` once at cold load or sample-rate retime (`0-ULP` bit-identical to
    /// [`TransportReflBank16Hot::step_stereo_backend`]).
    #[inline]
    #[must_use]
    pub fn from_hot<B: MathBackend>(hot: &TransportReflBank16Hot) -> Self {
        let mut out = Self::zero();
        out.mono_symmetric = hot.is_mono_symmetric();
        let mut q = 0_usize;
        while q < 4 {
            let b = q * 4;
            let gl4 = B::fp16x4_to_f32x4(&[
                hot.gain_l_fp16[b],
                hot.gain_l_fp16[b + 1],
                hot.gain_l_fp16[b + 2],
                hot.gain_l_fp16[b + 3],
            ]);
            let gr4 = B::fp16x4_to_f32x4(&[
                hot.gain_r_fp16[b],
                hot.gain_r_fp16[b + 1],
                hot.gain_r_fp16[b + 2],
                hot.gain_r_fp16[b + 3],
            ]);
            let p4 = B::fp16x4_to_f32x4(&[
                hot.damp_pole_fp16[b],
                hot.damp_pole_fp16[b + 1],
                hot.damp_pole_fp16[b + 2],
                hot.damp_pole_fp16[b + 3],
            ]);
            out.gl[b..b + 4].copy_from_slice(&gl4);
            out.gr[b..b + 4].copy_from_slice(&gr4);
            out.poles[b..b + 4].copy_from_slice(&p4);
            q += 1;
        }
        let mut count = 0_usize;
        let mut max_d_int = 0_usize;
        let mut i = 0_usize;
        while i < T_REFL_BANK_TAPS {
            let tau = hot.delay_samples_host[i];
            if tau >= 1.0 {
                let lag = ReflectionLagCoeffs::from_delay_samples(tau);
                if lag.d_int > max_d_int {
                    max_d_int = lag.d_int;
                }
                out.lags[i] = lag;
                out.one_m_poles[i] = 1.0 - out.poles[i];
                if hot.damp_pole_fp16[i] != 0 {
                    out.damp_mask |= 1 << i;
                }
                out.active_indices[count] = i as u8;
                count += 1;
            }
            i += 1;
        }
        out.max_d_int = max_d_int;
        out.active_count = count as u8;
        out
    }

    /// Evaluates active stereo reflection taps (`0-ULP` bit-identical to
    /// [`TransportReflBank16Hot::step_stereo_backend`], `0` cycles when `active_count == 0`).
    #[inline(always)]
    pub fn step_stereo(
        &self,
        damp: &mut TransportReflDampState,
        ring_l: &[f32],
        ring_r: &[f32],
        write_idx: usize,
        mask: usize,
    ) -> [f32; 2] {
        let n = self.active_count as usize;
        if n == 0 {
            return [0.0, 0.0];
        }
        let mut acc_l = 0.0_f32;
        let mut acc_r = 0.0_f32;
        let mut k = 0_usize;
        while k < n {
            let i = self.active_indices[k] as usize;
            let lag = self.lags[i];
            let raw_l = gather_reflection_catmull_rom_f32(ring_l, mask, write_idx, lag);
            let raw_r = gather_reflection_catmull_rom_f32(ring_r, mask, write_idx, lag);
            let (yl, yr) = if (self.damp_mask & (1 << i)) != 0 {
                let p = self.poles[i];
                let omp = self.one_m_poles[i];
                let sl = canonicalize_zero_f32_bits(omp * raw_l + p * damp.state_l[i]);
                let sr = canonicalize_zero_f32_bits(omp * raw_r + p * damp.state_r[i]);
                damp.state_l[i] = sl;
                damp.state_r[i] = sr;
                (sl, sr)
            } else {
                (raw_l, raw_r)
            };
            acc_l += self.gl[i] * yl;
            acc_r += self.gr[i] * yr;
            k += 1;
        }
        [
            canonicalize_zero_f32_bits(acc_l),
            canonicalize_zero_f32_bits(acc_r),
        ]
    }

    /// Evaluates active mono reflection taps (`0-ULP` bit-identical to
    /// [`TransportReflBank16Hot::step_mono_backend`], `0` cycles when `active_count == 0`).
    #[inline(always)]
    pub fn step_mono(
        &self,
        damp: &mut TransportReflDampState,
        ring_l: &[f32],
        write_idx: usize,
        mask: usize,
    ) -> f32 {
        let n = self.active_count as usize;
        if n == 0 {
            return 0.0;
        }
        let mut acc_l = 0.0_f32;
        let mut k = 0_usize;
        while k < n {
            let i = self.active_indices[k] as usize;
            let raw_l = gather_reflection_catmull_rom_f32(ring_l, mask, write_idx, self.lags[i]);
            let yl = if (self.damp_mask & (1 << i)) != 0 {
                let p = self.poles[i];
                let omp = self.one_m_poles[i];
                let sl = canonicalize_zero_f32_bits(omp * raw_l + p * damp.state_l[i]);
                damp.state_l[i] = sl;
                damp.state_r[i] = sl;
                sl
            } else {
                raw_l
            };
            acc_l += self.gl[i] * yl;
            k += 1;
        }
        canonicalize_zero_f32_bits(acc_l)
    }

    /// Evaluates `4` consecutive stereo frames (`write_idx_0 + 0..4`) using `KernelVec4`
    /// Catmull-Rom gather (`0-ULP` bit-identical to `4` sequential [`Self::step_stereo`] calls;
    /// caller ensures `max_d_int <= (mask + 1) - 7` so upfront 4-frame writes cannot alias).
    #[inline]
    pub fn step_stereo_chunk4<B: MathBackend>(
        &self,
        damp: &mut TransportReflDampState,
        ring_l: &[f32],
        ring_r: &[f32],
        write_idx_0: usize,
        mask: usize,
    ) -> [[f32; 2]; 4] {
        let n = self.active_count as usize;
        if n == 0 {
            return [[0.0, 0.0]; 4];
        }
        let mut acc_l = [0.0_f32; 4];
        let mut acc_r = [0.0_f32; 4];
        let mut k = 0_usize;
        while k < n {
            let i = self.active_indices[k] as usize;
            let lag = self.lags[i];
            let raw_l = gather_reflection_catmull_rom_chunk4_vec4::<B::Vec4>(
                ring_l,
                mask,
                write_idx_0,
                lag,
            )
            .to_array();
            let raw_r = gather_reflection_catmull_rom_chunk4_vec4::<B::Vec4>(
                ring_r,
                mask,
                write_idx_0,
                lag,
            )
            .to_array();
            let gli = self.gl[i];
            let gri = self.gr[i];
            if (self.damp_mask & (1 << i)) != 0 {
                let p = self.poles[i];
                let omp = self.one_m_poles[i];
                let mut sl = damp.state_l[i];
                let mut sr = damp.state_r[i];
                let mut f = 0_usize;
                while f < 4 {
                    sl = canonicalize_zero_f32_bits(omp * raw_l[f] + p * sl);
                    sr = canonicalize_zero_f32_bits(omp * raw_r[f] + p * sr);
                    acc_l[f] += gli * sl;
                    acc_r[f] += gri * sr;
                    f += 1;
                }
                damp.state_l[i] = sl;
                damp.state_r[i] = sr;
            } else {
                let mut f = 0_usize;
                while f < 4 {
                    acc_l[f] += gli * raw_l[f];
                    acc_r[f] += gri * raw_r[f];
                    f += 1;
                }
            }
            k += 1;
        }
        [
            [
                canonicalize_zero_f32_bits(acc_l[0]),
                canonicalize_zero_f32_bits(acc_r[0]),
            ],
            [
                canonicalize_zero_f32_bits(acc_l[1]),
                canonicalize_zero_f32_bits(acc_r[1]),
            ],
            [
                canonicalize_zero_f32_bits(acc_l[2]),
                canonicalize_zero_f32_bits(acc_r[2]),
            ],
            [
                canonicalize_zero_f32_bits(acc_l[3]),
                canonicalize_zero_f32_bits(acc_r[3]),
            ],
        ]
    }

    /// Evaluates `4` consecutive mono frames (`write_idx_0 + 0..4`) using `KernelVec4`
    /// Catmull-Rom gather (`0-ULP` bit-identical to `4` sequential [`Self::step_mono`] calls).
    #[inline]
    pub fn step_mono_chunk4<B: MathBackend>(
        &self,
        damp: &mut TransportReflDampState,
        ring_l: &[f32],
        write_idx_0: usize,
        mask: usize,
    ) -> [f32; 4] {
        let n = self.active_count as usize;
        if n == 0 {
            return [0.0; 4];
        }
        let mut acc_l = [0.0_f32; 4];
        let mut k = 0_usize;
        while k < n {
            let i = self.active_indices[k] as usize;
            let raw_l = gather_reflection_catmull_rom_chunk4_vec4::<B::Vec4>(
                ring_l,
                mask,
                write_idx_0,
                self.lags[i],
            )
            .to_array();
            let gli = self.gl[i];
            if (self.damp_mask & (1 << i)) != 0 {
                let p = self.poles[i];
                let omp = self.one_m_poles[i];
                let mut sl = damp.state_l[i];
                let mut f = 0_usize;
                while f < 4 {
                    sl = canonicalize_zero_f32_bits(omp * raw_l[f] + p * sl);
                    acc_l[f] += gli * sl;
                    f += 1;
                }
                damp.state_l[i] = sl;
                damp.state_r[i] = sl;
            } else {
                let mut f = 0_usize;
                while f < 4 {
                    acc_l[f] += gli * raw_l[f];
                    f += 1;
                }
            }
            k += 1;
        }
        [
            canonicalize_zero_f32_bits(acc_l[0]),
            canonicalize_zero_f32_bits(acc_l[1]),
            canonicalize_zero_f32_bits(acc_l[2]),
            canonicalize_zero_f32_bits(acc_l[3]),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::t_reflections::T_REFL_INLINE_RING_CAP;
    use crate::math::{DefaultMathBackend, ScalarBackend};

    #[test]
    fn test_refl_decoded_chunk4_zero_ulp_parity_with_scalar_step() {
        let mut delays = [0.0_f32; T_REFL_BANK_TAPS];
        let mut damps = [0.0_f32; T_REFL_BANK_TAPS];
        let mut gl = [0.0_f32; T_REFL_BANK_TAPS];
        let mut gr = [0.0_f32; T_REFL_BANK_TAPS];
        delays[0] = 1.0;
        gl[0] = 0.5;
        gr[0] = 0.5;
        delays[1] = 1.375;
        damps[1] = 11.0;
        gl[1] = -0.35;
        gr[1] = -0.35;
        delays[2] = 9.625;
        damps[2] = 9.5;
        gl[2] = 0.25;
        gr[2] = 0.25;

        let hot = TransportReflBank16Hot::from_params(
            &delays,
            &damps,
            &gl,
            &gr,
            48_000.0,
            T_REFL_INLINE_RING_CAP,
        );
        let dec = TransportReflDecodedCold::from_hot::<DefaultMathBackend>(&hot);
        assert_eq!(dec.active_count, 3);
        assert_eq!(dec.max_d_int, 9);

        let mut ring_seq_l = [0.0_f32; 64];
        let mut ring_seq_r = [0.0_f32; 64];
        let mut ring_c4_l = [0.0_f32; 64];
        let mut ring_c4_r = [0.0_f32; 64];
        let mut d_seq_s = TransportReflDampState::zero();
        let mut d_c4_s = TransportReflDampState::zero();
        let mut d_seq_m = TransportReflDampState::zero();
        let mut d_c4_m = TransportReflDampState::zero();

        for blk in 0..24_usize {
            let pos0 = (blk * 4) & 63;
            let mut y_seq_s = [[0.0_f32; 2]; 4];
            let mut y_seq_m = [0.0_f32; 4];
            for f in 0..4 {
                let n = blk * 4 + f;
                let xl = 0.45 * ((n as f32) * 0.27).sin();
                let xr = -0.35 * ((n as f32) * 0.19).cos();
                let p = (pos0 + f) & 63;
                ring_seq_l[p] = xl;
                ring_seq_r[p] = xr;
                ring_c4_l[p] = xl;
                ring_c4_r[p] = xr;
                y_seq_s[f] = dec.step_stereo(&mut d_seq_s, &ring_seq_l, &ring_seq_r, p, 63);
                y_seq_m[f] = dec.step_mono(&mut d_seq_m, &ring_seq_l, p, 63);
            }
            let y_c4_s = dec.step_stereo_chunk4::<DefaultMathBackend>(
                &mut d_c4_s,
                &ring_c4_l,
                &ring_c4_r,
                pos0,
                63,
            );
            let y_c4_m = dec.step_mono_chunk4::<ScalarBackend>(&mut d_c4_m, &ring_c4_l, pos0, 63);
            for f in 0..4 {
                assert_eq!(y_c4_s[f][0].to_bits(), y_seq_s[f][0].to_bits());
                assert_eq!(y_c4_s[f][1].to_bits(), y_seq_s[f][1].to_bits());
                assert_eq!(y_c4_m[f].to_bits(), y_seq_m[f].to_bits());
            }
        }
        assert_eq!(d_c4_s, d_seq_s);
        assert_eq!(d_c4_m, d_seq_m);

        let idle = TransportReflDecodedCold::zero();
        assert_eq!(
            idle.step_stereo_chunk4::<DefaultMathBackend>(
                &mut d_c4_s,
                &ring_c4_l,
                &ring_c4_r,
                0,
                63
            ),
            [[0.0, 0.0]; 4]
        );
        assert_eq!(
            idle.step_mono_chunk4::<DefaultMathBackend>(&mut d_c4_m, &ring_c4_l, 0, 63),
            [0.0; 4]
        );
    }
}
