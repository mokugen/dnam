//! Unified `1x` `T` continuous-lag damped reflection bank (`TransportReflBank16Hot` `160 B` per
//! tier = `[16, 32, 48, 64]` taps across `Lite..Ultra`, `tau >= 1.0` host frame = `0.02..85 ms`,
//! constant `O(K)` MACs across `44.1..384 kHz`, `#![no_std]`, `!alloc`, `#![forbid(unsafe_code)]`,
//! `0 FDIV`, `0 FSQRT`, `0 IDIV`, `ADR-0030`, `ref[dsp.cabinet.fir-kautz-bank]`,
//! `ref[dsp.cabinet.mirrored-fir-simd]`, `ref[dsp.op-m.kautz.er-sparse-bank]`).

#![forbid(unsafe_code)]

use core::mem::{align_of, size_of};

use dnam_kernels::{MAX_PARALRU_R_F32, canonicalize_zero_f32_bits};

use crate::bin::TransportReflectionBank16Wire;
use crate::math::{
    MathBackend, clamp_finite_f32, exp_f64, f32_to_fp16, floor_f32, fp16_to_f32, powf_f64,
    rcp_nr6_f64,
};

/// Number of continuous-lag damped reflection taps per tier slice (`16` -> `[16, 32, 48, 64]` cum.).
pub const T_REFL_BANK_TAPS: usize = 16;

/// Exact hot L1D footprint of [`TransportReflBank16Hot`] (`160 B` = `2.5 CL`, `align(4)`).
pub const TRANSPORT_REFL_BANK16_HOT_BYTES: usize = 160;

/// Exact full-`f32` damping state footprint of [`TransportReflDampState`] (`128 B`).
pub const TRANSPORT_REFL_DAMP_STATE_BYTES: usize = 128;

/// Default inline cold `1x` `y_strips` reflection ring capacity (`4,096` frames/ch = `85.3 ms` @ `48 kHz`).
pub const T_REFL_INLINE_RING_CAP: usize = 4_096;
pub const T_REFL_INLINE_RING_MASK: usize = T_REFL_INLINE_RING_CAP - 1;

/// High-sample-rate (`> 4,093` host frames, up to `85.3 ms` @ `384 kHz`) cold external ring capacity (`32,768` frames/ch).
pub const T_REFL_EXT_RING_CAP: usize = 32_768;
pub const T_REFL_EXT_RING_MASK: usize = T_REFL_EXT_RING_CAP - 1;

/// Stereo `f32` length (`ring_l || ring_r`) required in `SonaSlabBacking::refl_ext_ring` when any
/// active reflection tap scales above `T_REFL_INLINE_RING_CAP - 3` host samples (`65,536` floats).
pub const T_REFL_EXT_STORAGE_F32_LEN: usize = T_REFL_EXT_RING_CAP * 2;

/// Maximum `48 kHz`-normalized reflection lag (`4,096.0` samples = `85.33 ms`).
pub const T_REFL_MAX_DELAY_48K: f32 = 4_096.0;

const REF_RATE_48K_F64: f64 = 48_000.0;
const INV_48K_F64: f64 = 1.0 / REF_RATE_48K_F64;
const T_REFL_MAX_GAIN: f32 = 8.0;

const _: () = assert!(T_REFL_INLINE_RING_CAP.is_power_of_two());
const _: () = assert!(T_REFL_EXT_RING_CAP.is_power_of_two());

/// Exact `160 B` (`align(4)`) hot reflection descriptor block (`16` continuous-lag damped taps per
/// tier, `[16, 32, 48, 64]` cumulative across `Lite..Ultra`), reading the shared contiguous `1x`
/// `y_strips` history ring (`ref[dsp.cabinet.mirrored-fir-simd]`).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct TransportReflBank16Hot {
    /// Continuous fractional lag in `1x` host samples (`0.0` = inactive tap; active `>= 1.0`, `64 B`).
    pub delay_samples_host: [f32; T_REFL_BANK_TAPS],
    /// Left tap gains encoded as `fp16` (`32 B`).
    pub gain_l_fp16: [u16; T_REFL_BANK_TAPS],
    /// Right tap gains encoded as `fp16` (`32 B`).
    pub gain_r_fp16: [u16; T_REFL_BANK_TAPS],
    /// One-pole lowpass damping poles `p in [0.0, MAX_PARALRU_R_F32]` (`0` = full-band, `32 B`).
    pub damp_pole_fp16: [u16; T_REFL_BANK_TAPS],
}

impl Default for TransportReflBank16Hot {
    #[inline]
    fn default() -> Self {
        Self::zero()
    }
}

const _: () = assert!(size_of::<TransportReflBank16Hot>() == TRANSPORT_REFL_BANK16_HOT_BYTES);
const _: () = assert!(align_of::<TransportReflBank16Hot>() == 4);

/// Pre-decoded cold `f32` runtime coefficients for [`TransportReflBank16Hot`], stored in
/// `SonaColdTail` (`+0 B` in `4,032 B` `SonaLiteHotPrefixV5`) so `48 kHz` stepping performs zero
/// per-sample `fp16` unpacking, zero `floor_f32`, and zero idle-tap scanning (`0-ULP` parity).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct TransportReflDecodedCold {
    pub d_int: [usize; T_REFL_BANK_TAPS],
    pub mu: [f32; T_REFL_BANK_TAPS],
    pub one_m_mu: [f32; T_REFL_BANK_TAPS],
    pub half_mu_omm: [f32; T_REFL_BANK_TAPS],
    pub gl: [f32; T_REFL_BANK_TAPS],
    pub gr: [f32; T_REFL_BANK_TAPS],
    pub poles: [f32; T_REFL_BANK_TAPS],
    pub one_m_poles: [f32; T_REFL_BANK_TAPS],
    pub active_indices: [u8; T_REFL_BANK_TAPS],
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
            d_int: [1; T_REFL_BANK_TAPS],
            mu: [0.0; T_REFL_BANK_TAPS],
            one_m_mu: [1.0; T_REFL_BANK_TAPS],
            half_mu_omm: [0.0; T_REFL_BANK_TAPS],
            gl: [0.0; T_REFL_BANK_TAPS],
            gr: [0.0; T_REFL_BANK_TAPS],
            poles: [0.0; T_REFL_BANK_TAPS],
            one_m_poles: [1.0; T_REFL_BANK_TAPS],
            active_indices: [0; T_REFL_BANK_TAPS],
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
        let mut i = 0_usize;
        while i < T_REFL_BANK_TAPS {
            let tau = hot.delay_samples_host[i];
            if tau >= 1.0 {
                let d_floor = floor_f32(tau);
                let d_int = (d_floor as usize).max(1);
                let mu = (tau - d_floor).clamp(0.0, 1.0);
                let omm = 1.0 - mu;
                out.d_int[i] = d_int;
                out.mu[i] = mu;
                out.one_m_mu[i] = omm;
                out.half_mu_omm[i] = (0.5 * mu) * omm;
                out.one_m_poles[i] = 1.0 - out.poles[i];
                if hot.damp_pole_fp16[i] != 0 {
                    out.damp_mask |= 1 << i;
                }
                out.active_indices[count] = i as u8;
                count += 1;
            }
            i += 1;
        }
        out.active_count = count as u8;
        out
    }

    #[inline(always)]
    fn read_lag(&self, ring: &[f32], write_idx: usize, mask: usize, i: usize) -> f32 {
        let d_int = self.d_int[i];
        let s_0 = ring[write_idx.wrapping_sub(d_int) & mask];
        let mu = self.mu[i];
        if mu == 0.0 {
            return s_0;
        }
        let s_m1 = ring[write_idx.wrapping_sub(d_int - 1) & mask];
        let s_1 = ring[write_idx.wrapping_sub(d_int + 1) & mask];
        let s_2 = ring[write_idx.wrapping_sub(d_int + 2) & mask];
        let omm = self.one_m_mu[i];
        let y_lin = omm * s_0 + mu * s_1;
        let y_curv = omm * (2.0 * s_0 - s_m1 - s_1) + mu * (2.0 * s_1 - s_0 - s_2);
        y_lin + self.half_mu_omm[i] * y_curv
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
            let raw_l = self.read_lag(ring_l, write_idx, mask, i);
            let raw_r = self.read_lag(ring_r, write_idx, mask, i);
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
            let raw_l = self.read_lag(ring_l, write_idx, mask, i);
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
}

/// Full-`f32` (`128 B`) one-pole damping filter state paired with [`TransportReflBank16Hot`] inside
/// `SonaColdTail` (touched strictly when `damp_pole_fp16[i] != 0`, zero `fp16` state quantization).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct TransportReflDampState {
    pub state_l: [f32; T_REFL_BANK_TAPS],
    pub state_r: [f32; T_REFL_BANK_TAPS],
}

impl Default for TransportReflDampState {
    #[inline]
    fn default() -> Self {
        Self::zero()
    }
}

const _: () = assert!(size_of::<TransportReflDampState>() == TRANSPORT_REFL_DAMP_STATE_BYTES);
const _: () = assert!(align_of::<TransportReflDampState>() == 4);

impl TransportReflDampState {
    /// Returns zero-initialized damping state at canonical `+0.0` equilibrium.
    #[inline]
    #[must_use]
    pub const fn zero() -> Self {
        Self {
            state_l: [0.0; T_REFL_BANK_TAPS],
            state_r: [0.0; T_REFL_BANK_TAPS],
        }
    }

    /// Resets Left and Right damping states to canonical `+0.0`.
    #[inline]
    pub fn reset(&mut self) {
        self.state_l = [0.0; T_REFL_BANK_TAPS];
        self.state_r = [0.0; T_REFL_BANK_TAPS];
    }
}

#[inline(always)]
fn eval_catmull_rom_lag(ring: &[f32], write_idx: usize, mask: usize, tau_host: f32) -> f32 {
    let d_floor = floor_f32(tau_host);
    let d_int = (d_floor as usize).max(1);
    let mu = (tau_host - d_floor).clamp(0.0, 1.0);
    let idx_m1 = write_idx.wrapping_sub(d_int - 1) & mask;
    let idx_0 = write_idx.wrapping_sub(d_int) & mask;
    let idx_1 = write_idx.wrapping_sub(d_int + 1) & mask;
    let idx_2 = write_idx.wrapping_sub(d_int + 2) & mask;
    let s_m1 = ring[idx_m1];
    let s_0 = ring[idx_0];
    let s_1 = ring[idx_1];
    let s_2 = ring[idx_2];
    if mu == 0.0 {
        return s_0;
    }
    let one_m_mu = 1.0 - mu;
    let y_lin = one_m_mu * s_0 + mu * s_1;
    let y_curv = one_m_mu * (2.0 * s_0 - s_m1 - s_1) + mu * (2.0 * s_1 - s_0 - s_2);
    y_lin + 0.5 * mu * one_m_mu * y_curv
}

impl TransportReflBank16Hot {
    /// Creates an idle zero-initialized [`TransportReflBank16Hot`] (`0` active taps).
    #[inline]
    #[must_use]
    pub const fn zero() -> Self {
        Self {
            delay_samples_host: [0.0; T_REFL_BANK_TAPS],
            gain_l_fp16: [0; T_REFL_BANK_TAPS],
            gain_r_fp16: [0; T_REFL_BANK_TAPS],
            damp_pole_fp16: [0; T_REFL_BANK_TAPS],
        }
    }

    /// Returns `true` iff all 16 taps in this bank are inactive (`delay == 0.0`).
    #[inline(always)]
    #[must_use]
    pub fn is_idle(&self) -> bool {
        let mut i = 0_usize;
        while i < T_REFL_BANK_TAPS {
            if self.delay_samples_host[i] != 0.0 {
                return false;
            }
            i += 1;
        }
        true
    }

    /// Returns the maximum hydrated host-sample lag across all 16 taps (`0.0` when idle).
    #[inline]
    #[must_use]
    pub fn max_delay_host(&self) -> f32 {
        let mut mx = 0.0_f32;
        for &d in &self.delay_samples_host {
            if d > mx {
                mx = d;
            }
        }
        mx
    }

    /// Hydrates a [`TransportReflBank16Hot`] directly from a [`TransportReflectionBank16Wire`]
    /// at host `1x` rate `host_rate_hz` (`44.1..384 kHz`, `0 FDIV`, `!libm`).
    #[must_use]
    pub fn from_wire(
        wire: &TransportReflectionBank16Wire,
        host_rate_hz: f64,
        max_ring_cap: usize,
    ) -> Self {
        let delays = wire.delay_samples_48k.map(|v| v.get());
        let damps = wire.damp_log2_fc_hz.map(|v| v.get());
        let gl = wire.gain_l_f32.map(|v| v.get());
        let gr = wire.gain_r_f32.map(|v| v.get());
        Self::from_params(&delays, &damps, &gl, &gr, host_rate_hz, max_ring_cap)
    }

    /// Returns `true` iff Left and Right reflection gains are bit-identical across all 16 taps.
    #[inline(always)]
    #[must_use]
    pub fn is_mono_symmetric(&self) -> bool {
        self.gain_l_fp16 == self.gain_r_fp16
    }

    /// Returns `true` iff replacing the `4,096`-frame inline ring requires the `32,768`-frame
    /// high-sample-rate cold ring for `wire` at `host_rate_hz`.
    #[must_use]
    pub fn wire_needs_ext_ring(wire: &TransportReflectionBank16Wire, host_rate_hz: f64) -> bool {
        let fs = if host_rate_hz.is_finite() && host_rate_hz >= 44_100.0 {
            host_rate_hz
        } else {
            REF_RATE_48K_F64
        };
        let scale = fs * INV_48K_F64;
        let inline_max = (T_REFL_INLINE_RING_CAP - 3) as f64;
        for i in 0..T_REFL_BANK_TAPS {
            let d48 = clamp_finite_f32(
                wire.delay_samples_48k[i].get(),
                0.0,
                T_REFL_MAX_DELAY_48K,
                0.0,
            );
            let gl = wire.gain_l_f32[i].get();
            let gr = wire.gain_r_f32[i].get();
            if d48 > 0.0 && (gl != 0.0 || gr != 0.0) && (f64::from(d48) * scale) > inline_max {
                return true;
            }
        }
        false
    }

    /// Hydrates a [`TransportReflBank16Hot`] from continuous-time `48 kHz`-normalized reflection
    /// arrays at host `1x` rate `host_rate_hz` (`44.1..384 kHz`, `max_ring_cap in {4096, 32768}`,
    /// `0 FDIV`, `!libm`).
    #[must_use]
    pub fn from_params(
        delay_samples_48k: &[f32; T_REFL_BANK_TAPS],
        damp_log2_fc_hz: &[f32; T_REFL_BANK_TAPS],
        gain_l: &[f32; T_REFL_BANK_TAPS],
        gain_r: &[f32; T_REFL_BANK_TAPS],
        host_rate_hz: f64,
        max_ring_cap: usize,
    ) -> Self {
        let fs = if host_rate_hz.is_finite() && host_rate_hz >= 44_100.0 {
            host_rate_hz
        } else {
            REF_RATE_48K_F64
        };
        let scale = fs * INV_48K_F64;
        let inv_fs = rcp_nr6_f64(fs);
        let max_tau = (max_ring_cap.max(8) - 3) as f64;
        let mut out = Self::zero();
        for i in 0..T_REFL_BANK_TAPS {
            let d48 = clamp_finite_f32(delay_samples_48k[i], 0.0, T_REFL_MAX_DELAY_48K, 0.0);
            let gl = clamp_finite_f32(gain_l[i], -T_REFL_MAX_GAIN, T_REFL_MAX_GAIN, 0.0);
            let gr = clamp_finite_f32(gain_r[i], -T_REFL_MAX_GAIN, T_REFL_MAX_GAIN, 0.0);
            if d48 <= 0.0 || (gl == 0.0 && gr == 0.0) {
                continue;
            }
            let d_host = (f64::from(d48) * scale).clamp(1.0, max_tau) as f32;
            out.delay_samples_host[i] = d_host;
            out.gain_l_fp16[i] = f32_to_fp16(gl);
            out.gain_r_fp16[i] = f32_to_fp16(gr);

            let log2_fc = damp_log2_fc_hz[i];
            if log2_fc.is_finite() && log2_fc > 0.0 {
                let fc = powf_f64(
                    2.0,
                    f64::from(log2_fc.clamp(core::f32::consts::LOG2_10, 18.5)),
                );
                let p = exp_f64(-core::f64::consts::TAU * fc * inv_fs) as f32;
                out.damp_pole_fp16[i] =
                    f32_to_fp16(clamp_finite_f32(p, 0.0, MAX_PARALRU_R_F32, 0.0));
            }
        }
        out
    }

    /// Evaluates all 16 stereo taps against a power-of-two `1x` `y_strips` ring (`ring_l`,
    /// `ring_r`) after `y_strips[n]` has been written at `write_idx` (`mask = cap - 1`, `0 FDIV`).
    #[inline]
    pub fn step_stereo(
        &self,
        damp: &mut TransportReflDampState,
        ring_l: &[f32],
        ring_r: &[f32],
        write_idx: usize,
        mask: usize,
    ) -> [f32; 2] {
        let mut acc_l = 0.0_f32;
        let mut acc_r = 0.0_f32;
        let mut i = 0_usize;
        while i < T_REFL_BANK_TAPS {
            let tau = self.delay_samples_host[i];
            if tau >= 1.0 {
                let raw_l = eval_catmull_rom_lag(ring_l, write_idx, mask, tau);
                let raw_r = eval_catmull_rom_lag(ring_r, write_idx, mask, tau);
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

    /// Evaluates all 16 mono taps on `ring_l` (`0-ULP` bit-identical to `step_stereo` Left half).
    #[inline]
    pub fn step_mono(
        &self,
        damp: &mut TransportReflDampState,
        ring_l: &[f32],
        write_idx: usize,
        mask: usize,
    ) -> f32 {
        let mut acc_l = 0.0_f32;
        let mut i = 0_usize;
        while i < T_REFL_BANK_TAPS {
            let tau = self.delay_samples_host[i];
            if tau >= 1.0 {
                let raw_l = eval_catmull_rom_lag(ring_l, write_idx, mask, tau);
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
    pub fn step_stereo_backend<B: MathBackend>(
        &self,
        damp: &mut TransportReflDampState,
        ring_l: &[f32],
        ring_r: &[f32],
        write_idx: usize,
        mask: usize,
    ) -> [f32; 2] {
        if self.is_idle() {
            return [0.0, 0.0];
        }
        let mut gl = [0.0_f32; T_REFL_BANK_TAPS];
        let mut gr = [0.0_f32; T_REFL_BANK_TAPS];
        let mut poles = [0.0_f32; T_REFL_BANK_TAPS];
        let mut q = 0_usize;
        while q < 4 {
            let b = q * 4;
            let gl4 = B::fp16x4_to_f32x4(&[
                self.gain_l_fp16[b],
                self.gain_l_fp16[b + 1],
                self.gain_l_fp16[b + 2],
                self.gain_l_fp16[b + 3],
            ]);
            let gr4 = B::fp16x4_to_f32x4(&[
                self.gain_r_fp16[b],
                self.gain_r_fp16[b + 1],
                self.gain_r_fp16[b + 2],
                self.gain_r_fp16[b + 3],
            ]);
            let p4 = B::fp16x4_to_f32x4(&[
                self.damp_pole_fp16[b],
                self.damp_pole_fp16[b + 1],
                self.damp_pole_fp16[b + 2],
                self.damp_pole_fp16[b + 3],
            ]);
            gl[b..b + 4].copy_from_slice(&gl4);
            gr[b..b + 4].copy_from_slice(&gr4);
            poles[b..b + 4].copy_from_slice(&p4);
            q += 1;
        }

        let mut acc_l = 0.0_f32;
        let mut acc_r = 0.0_f32;
        let mut i = 0_usize;
        while i < T_REFL_BANK_TAPS {
            let tau = self.delay_samples_host[i];
            if tau >= 1.0 {
                let raw_l = eval_catmull_rom_lag(ring_l, write_idx, mask, tau);
                let raw_r = eval_catmull_rom_lag(ring_r, write_idx, mask, tau);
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
    pub fn step_mono_backend<B: MathBackend>(
        &self,
        damp: &mut TransportReflDampState,
        ring_l: &[f32],
        write_idx: usize,
        mask: usize,
    ) -> f32 {
        if self.is_idle() {
            return 0.0;
        }
        let mut gl = [0.0_f32; T_REFL_BANK_TAPS];
        let mut poles = [0.0_f32; T_REFL_BANK_TAPS];
        let mut q = 0_usize;
        while q < 4 {
            let b = q * 4;
            let gl4 = B::fp16x4_to_f32x4(&[
                self.gain_l_fp16[b],
                self.gain_l_fp16[b + 1],
                self.gain_l_fp16[b + 2],
                self.gain_l_fp16[b + 3],
            ]);
            let p4 = B::fp16x4_to_f32x4(&[
                self.damp_pole_fp16[b],
                self.damp_pole_fp16[b + 1],
                self.damp_pole_fp16[b + 2],
                self.damp_pole_fp16[b + 3],
            ]);
            gl[b..b + 4].copy_from_slice(&gl4);
            poles[b..b + 4].copy_from_slice(&p4);
            q += 1;
        }

        let mut acc_l = 0.0_f32;
        let mut i = 0_usize;
        while i < T_REFL_BANK_TAPS {
            let tau = self.delay_samples_host[i];
            if tau >= 1.0 {
                let raw_l = eval_catmull_rom_lag(ring_l, write_idx, mask, tau);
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
    use crate::math::DefaultMathBackend;

    /// verify[dsp.cabinet.fir-kautz-bank]
    /// verify[dsp.cabinet.mirrored-fir-simd]
    /// verify[dsp.op-m.kautz.er-sparse-bank]
    #[test]
    fn test_transport_refl_bank16_hot_continuous_lag_rates_and_0ulp_parity() {
        assert_eq!(size_of::<TransportReflBank16Hot>(), 160);
        assert_eq!(size_of::<TransportReflDampState>(), 128);

        let mut delays = [0.0_f32; 16];
        let mut damps = [0.0_f32; 16];
        let mut gl = [0.0_f32; 16];
        let mut gr = [0.0_f32; 16];
        delays[0] = 1.0;
        gl[0] = 0.5;
        gr[0] = 0.5;
        delays[1] = 7.375;
        damps[1] = 11.0; // 2048 Hz
        gl[1] = -0.25;
        gr[1] = -0.25;

        let b44 = TransportReflBank16Hot::from_params(
            &delays,
            &damps,
            &gl,
            &gr,
            44_100.0,
            T_REFL_INLINE_RING_CAP,
        );
        let b48 = TransportReflBank16Hot::from_params(
            &delays,
            &damps,
            &gl,
            &gr,
            48_000.0,
            T_REFL_INLINE_RING_CAP,
        );
        let b384 = TransportReflBank16Hot::from_params(
            &delays,
            &damps,
            &gl,
            &gr,
            384_000.0,
            T_REFL_EXT_RING_CAP,
        );
        // tau >= 1.0 host frame floor enforced even at 44.1 kHz!
        assert_eq!(b44.delay_samples_host[0], 1.0);
        assert_eq!(b48.delay_samples_host[0], 1.0);
        assert_eq!(b384.delay_samples_host[0], 8.0);
        assert!((b384.delay_samples_host[1] - 59.0).abs() < 1.0e-5);
        assert!(fp16_to_f32(b384.damp_pole_fp16[1]) > fp16_to_f32(b48.damp_pole_fp16[1]));

        // Causal tau = 1.0 check: impulse written at write_idx=0 has 0.0 feedthrough at frame 0,
        // and exact 0.5 response at frame 1 (`write_idx = 1`).
        let mut ring = [0.0_f32; 64];
        let mut damp_st = TransportReflDampState::zero();
        let mut damp_mo = TransportReflDampState::zero();
        ring[0] = 1.0;
        let y0 = b48.step_stereo(&mut damp_st, &ring, &ring, 0, 63);
        let m0 = b48.step_mono(&mut damp_mo, &ring, 0, 63);
        assert_eq!(y0, [0.0, 0.0]);
        assert_eq!(m0, 0.0);

        let y1 = b48.step_stereo(&mut damp_st, &ring, &ring, 1, 63);
        let m1 = b48.step_mono(&mut damp_mo, &ring, 1, 63);
        assert_eq!(y1[0].to_bits(), 0.5_f32.to_bits());
        assert_eq!(y1[1].to_bits(), 0.5_f32.to_bits());
        assert_eq!(m1.to_bits(), y1[0].to_bits());

        // Backend SIMD fp16 decode 0-ULP parity across 32 frames.
        damp_st.reset();
        damp_mo.reset();
        let mut damp_stb = TransportReflDampState::zero();
        let mut damp_mob = TransportReflDampState::zero();
        let mut damp_stc = TransportReflDampState::zero();
        let mut damp_moc = TransportReflDampState::zero();
        let decoded = TransportReflDecodedCold::from_hot::<DefaultMathBackend>(&b48);
        assert_eq!(decoded.active_count, 2);
        assert!(decoded.mono_symmetric);
        let mut ring_a = [0.0_f32; 64];
        for n in 0..32_usize {
            ring_a[n & 63] = 0.4 * ((n as f32) * 0.23).sin();
            let ys = b48.step_stereo(&mut damp_st, &ring_a, &ring_a, n, 63);
            let ym = b48.step_mono(&mut damp_mo, &ring_a, n, 63);
            let ysb = b48.step_stereo_backend::<DefaultMathBackend>(
                &mut damp_stb,
                &ring_a,
                &ring_a,
                n,
                63,
            );
            let ymb = b48.step_mono_backend::<DefaultMathBackend>(&mut damp_mob, &ring_a, n, 63);
            let ysc = decoded.step_stereo(&mut damp_stc, &ring_a, &ring_a, n, 63);
            let ymc = decoded.step_mono(&mut damp_moc, &ring_a, n, 63);
            assert_eq!(ys[0].to_bits(), ys[1].to_bits());
            assert_eq!(ym.to_bits(), ys[0].to_bits());
            assert_eq!(ysb[0].to_bits(), ys[0].to_bits());
            assert_eq!(ysb[1].to_bits(), ys[1].to_bits());
            assert_eq!(ymb.to_bits(), ym.to_bits());
            assert_eq!(ysc[0].to_bits(), ys[0].to_bits());
            assert_eq!(ysc[1].to_bits(), ys[1].to_bits());
            assert_eq!(ymc.to_bits(), ym.to_bits());
        }

        let idle = TransportReflBank16Hot::zero();
        assert!(idle.is_idle());
        assert_eq!(idle.max_delay_host(), 0.0);
        let idle_dec = TransportReflDecodedCold::default();
        assert_eq!(idle_dec.active_count, 0);
        assert_eq!(
            idle_dec.step_stereo(&mut damp_stc, &ring_a, &ring_a, 0, 63),
            [0.0, 0.0]
        );
        assert_eq!(idle_dec.step_mono(&mut damp_moc, &ring_a, 0, 63), 0.0);
        assert_eq!(
            idle.step_stereo_backend::<DefaultMathBackend>(&mut damp_stb, &ring_a, &ring_a, 0, 63),
            [0.0, 0.0]
        );
        assert_eq!(
            idle.step_mono_backend::<DefaultMathBackend>(&mut damp_mob, &ring_a, 0, 63),
            0.0
        );
    }
}
