//! `SONA v5.0` Atom `S` — Pure static waveshaper (`AlgADAA1(4096, NR3)`, optional $C^2$ cubed-envelope
//! wavefolder with `0 B` state & `0` extra cycles when `wf_mix == 0`, zero-DC `g_even`, delay-matched
//! linear residual `lin_mix in [0, 1]`, and strict `b_0 == 0` zero static bias; `ADR-0030`,
//! `ref[dsp.op-n.polyadaa.linear-residual]`, `ref[dsp.op-n.wavefolder.cubic-c2]`,
//! `ref[dsp.op-n.commuted.dc-equilibrium]`).
//!
//! Group-delay alignment guarantee across `lin_mix in [0.0, 1.0]`:
//! - `m_core in {1, 2}` (`Box2` off): `AlgADAA1` has `+0.5`-tick group delay; `d_aligned = 0.5 * (d[m] + d[m-1])`
//!   has `+0.5`-tick group delay -> `0.000 deg` phase skew across `lin_mix`.
//! - `m_core == 4` (`Master 4x`, `Box2` on): `Box2(AlgADAA1)` has `+1.0`-tick linear-phase group delay;
//!   `d_aligned = d[m-1]` has `+1.0`-tick group delay -> `0.000 deg` phase skew across `lin_mix`.
//!
//! Strictly `#![no_std]`, `#![forbid(unsafe_code)]`, zero `FDIV`/`FSQRT`/`IDIV`/`libm`, and
//! `spirv-unknown-naga-wgsl`-clean.

use crate::simd::{
    GpuVec4, InterleavedStereo8, KernelVec4, StereoVec8, canonicalize_zero_f32_bits, const_abs_f32,
    scalar_rcp_pos_nr3_f32,
};
use crate::sona_core::poly_adaa::{
    MAX_ALG_R, TINY_CROSSING_EPS, eval_alg_adaa1_backward_f32, eval_alg_adaa1_f32,
    eval_alg_adaa1_with_wavefolder_stereo8, eval_alg_adaa1_with_wavefolder_vec4,
    scrub_clamped_alg_endpoint_f32,
};

/// Upper bound on Atom `S` pre-drive (`32.0`).
pub const MAX_SHAPE_S_DRIVE: f32 = 32.0;
/// Upper magnitude bound on zero-DC even-harmonic weight `g_even in [-1.0, 1.0]`.
pub const MAX_SHAPE_S_G_EVEN: f32 = 1.0;
/// Finite safety rail on Atom `S` linear residual path (`1.0e6`, preserving `+-100` headroom).
pub const SHAPE_S_SAFETY_RAIL: f32 = 1.0e6;

const _: () = assert!(MAX_SHAPE_S_DRIVE == 32.0);
const _: () = assert!(MAX_SHAPE_S_G_EVEN > 0.0 && MAX_SHAPE_S_G_EVEN <= 1.0);
const _: () = assert!(SHAPE_S_SAFETY_RAIL >= 100.0);

/// 4-lane hoisted parameters for Atom `S` (`drive`, `g_even`, `wf_mix`, `lin_mix`).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ShapeSParams4<V: KernelVec4> {
    /// Pre-activation drive in `[0.0, MAX_SHAPE_S_DRIVE]` (`1.0` nominal).
    pub drive: V,
    /// Zero-DC even-harmonic weight in `[-1.0, 1.0]` (`0.0` at symmetric odd clipping).
    pub g_even: V,
    /// Odd-channel $C^2$ cubed-envelope wavefolder blend in `[0.0, 1.0]` (`0` extra work when `0.0`).
    pub wf_mix: V,
    /// Delay-matched linear residual blend in `[0.0, 1.0]` (`1.0` = exact delay-matched linear bypass).
    pub lin_mix: V,
}

impl<V: KernelVec4> ShapeSParams4<V> {
    /// Delay-matched pure linear bypass (`drive = 1.0`, `g_even = 0.0`, `wf_mix = 0.0`, `lin_mix = 1.0`).
    #[inline]
    #[must_use]
    pub fn identity_bypass() -> Self {
        Self {
            drive: V::splat(1.0),
            g_even: V::zero(),
            wf_mix: V::zero(),
            lin_mix: V::splat(1.0),
        }
    }

    /// Clamps all Atom `S` parameters to their canonical BIBO/passivity domains.
    #[inline(always)]
    #[must_use]
    pub fn clamped(&self) -> Self {
        let zero = V::zero();
        let one = V::splat(1.0);
        Self {
            drive: self
                .drive
                .flush_recursive_state()
                .clamp(zero, V::splat(MAX_SHAPE_S_DRIVE)),
            g_even: self
                .g_even
                .flush_recursive_state()
                .clamp(V::splat(-MAX_SHAPE_S_G_EVEN), V::splat(MAX_SHAPE_S_G_EVEN)),
            wf_mix: self.wf_mix.flush_recursive_state().clamp(zero, one),
            lin_mix: self.lin_mix.flush_recursive_state().clamp(zero, one),
        }
    }
}

/// 8-lane stereo recursive state for one Atom `S` stage (`64 B` exact for `InterleavedStereo8<GpuVec4>`).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ShapeSStateStereo8<S: StereoVec8> {
    /// Previous scrubbed/clamped pre-activation endpoint `r[m - 1] in [-MAX_ALG_R, MAX_ALG_R]`.
    pub adaa_prev: S,
    /// Previous scrubbed input sample `d[m - 1]` for delay-matched `lin_mix`.
    pub d_prev: S,
}

impl<S: StereoVec8> ShapeSStateStereo8<S> {
    /// Zero resting equilibrium (`+0.0f32`, `0 ULP`).
    #[inline]
    #[must_use]
    pub fn zero() -> Self {
        Self {
            adaa_prev: S::zero(),
            d_prev: S::zero(),
        }
    }
}

/// 4-lane mono recursive state for one Atom `S` stage (`32 B` exact for `GpuVec4`).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ShapeSStateMono4<V: KernelVec4> {
    /// Previous scrubbed/clamped pre-activation endpoint `r[m - 1]`.
    pub adaa_prev: V,
    /// Previous scrubbed input sample `d[m - 1]` for delay-matched `lin_mix`.
    pub d_prev: V,
}

impl<V: KernelVec4> ShapeSStateMono4<V> {
    /// Zero resting equilibrium (`+0.0f32`, `0 ULP`).
    #[inline]
    #[must_use]
    pub fn zero() -> Self {
        Self {
            adaa_prev: V::zero(),
            d_prev: V::zero(),
        }
    }
}

/// Cold `Master 4x` `Box2` quadrature state for one stereo Atom `S` stage (`64 B`, zero L1D cost in `Live 2x`).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ShapeSMasterBox2StateStereo8<S: StereoVec8> {
    /// Previous pre-`Box2` nonlinear output `A[m - 1]`.
    pub nonlin_prev: S,
    /// Two-step-ago scrubbed input `d[m - 2]` for binomial `[1, 2, 1] / 4` `d_aligned`.
    pub d_prev2: S,
}

impl<S: StereoVec8> ShapeSMasterBox2StateStereo8<S> {
    /// Zero resting equilibrium (`+0.0f32`).
    #[inline]
    #[must_use]
    pub fn zero() -> Self {
        Self {
            nonlin_prev: S::zero(),
            d_prev2: S::zero(),
        }
    }
}

/// Cold `Master 4x` `Box2` quadrature state for one mono Atom `S` stage (`32 B`).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ShapeSMasterBox2StateMono4<V: KernelVec4> {
    /// Previous pre-`Box2` nonlinear output `A[m - 1]`.
    pub nonlin_prev: V,
    /// Two-step-ago scrubbed input `d[m - 2]` for binomial `[1, 2, 1] / 4` `d_aligned`.
    pub d_prev2: V,
}

impl<V: KernelVec4> ShapeSMasterBox2StateMono4<V> {
    /// Zero resting equilibrium (`+0.0f32`).
    #[inline]
    #[must_use]
    pub fn zero() -> Self {
        Self {
            nonlin_prev: V::zero(),
            d_prev2: V::zero(),
        }
    }
}

const _: () =
    assert!(core::mem::size_of::<ShapeSStateStereo8<InterleavedStereo8<GpuVec4>>>() == 64);
const _: () = assert!(core::mem::size_of::<ShapeSStateMono4<GpuVec4>>() == 32);
const _: () = assert!(
    core::mem::size_of::<ShapeSMasterBox2StateStereo8<InterleavedStereo8<GpuVec4>>>() == 64
);
const _: () = assert!(core::mem::size_of::<ShapeSMasterBox2StateMono4<GpuVec4>>() == 32);

/// Steps 4-lane mono Atom `S` at `1x` or `Live 2x` (`Box2` off):
/// `d_aligned = 0.5 * (d[m] + d[m - 1])` matches the `+0.5`-tick `AlgADAA1` group delay to `0.000 deg`
/// across `lin_mix in [0, 1]`, with strict `b_0 == 0` (`output(+0.0) == +0.0` `0 ULP`).
#[inline(always)]
#[must_use]
pub fn step_shape_s_vec4<V: KernelVec4>(
    d_curr: V,
    state: &mut ShapeSStateMono4<V>,
    params: &ShapeSParams4<V>,
) -> V {
    let p = params.clamped();
    let one = V::splat(1.0);
    let half = V::splat(0.5);
    let rail = V::splat(SHAPE_S_SAFETY_RAIL);
    let neg_rail = V::splat(-SHAPE_S_SAFETY_RAIL);

    let d_c = d_curr.flush_recursive_state().clamp(neg_rail, rail);
    let d_prev = state.d_prev.flush_recursive_state().clamp(neg_rail, rail);
    let d_aligned = d_c.add(d_prev).mul(half);
    let r_curr = d_c.mul(p.drive);

    let (odd_wf, alg_even, r_curr_safe) =
        eval_alg_adaa1_with_wavefolder_vec4(state.adaa_prev, r_curr, p.wf_mix);
    state.adaa_prev = r_curr_safe;
    state.d_prev = d_c;

    let nonlin = odd_wf.fma(p.g_even, alg_even);
    let one_m_lin = one.sub(p.lin_mix);
    one_m_lin
        .mul(nonlin)
        .fma(p.lin_mix, d_aligned)
        .flush_recursive_state()
}

/// Steps 8-lane stereo Atom `S` at `1x` or `Live 2x` (`Box2` off, `0-ULP` parity with [`step_shape_s_vec4`]).
#[inline(always)]
#[must_use]
pub fn step_shape_s_stereo8<S: StereoVec8>(
    d_curr: S,
    state: &mut ShapeSStateStereo8<S>,
    params: &ShapeSParams4<S::Half>,
) -> S {
    let p = params.clamped();
    let one = S::splat(1.0);
    let half = S::splat(0.5);
    let rail = S::splat(SHAPE_S_SAFETY_RAIL);
    let neg_rail = S::splat(-SHAPE_S_SAFETY_RAIL);

    let d_c = d_curr.flush_recursive_state().clamp(neg_rail, rail);
    let d_prev = state.d_prev.flush_recursive_state().clamp(neg_rail, rail);
    let d_aligned = d_c.add(d_prev).mul(half);

    let drive_s = S::broadcast_half(p.drive);
    let g_even_s = S::broadcast_half(p.g_even);
    let lin_mix_s = S::broadcast_half(p.lin_mix);
    let r_curr = d_c.mul(drive_s);

    let (odd_wf, alg_even, r_curr_safe) =
        eval_alg_adaa1_with_wavefolder_stereo8(state.adaa_prev, r_curr, p.wf_mix);
    state.adaa_prev = r_curr_safe;
    state.d_prev = d_c;

    let nonlin = odd_wf.fma(g_even_s, alg_even);
    let one_m_lin = one.sub(lin_mix_s);
    one_m_lin
        .mul(nonlin)
        .fma(lin_mix_s, d_aligned)
        .flush_recursive_state()
}

/// Steps 4-lane mono Atom `S` at `Master 4x` (`Box2` on):
/// `Box2(nonlin) = 0.5 * (nonlin[m] + nonlin[m - 1])` has small-signal transfer function
/// `cos^2(pi * f / f_{s,4x}) * e^{-j 2 pi f / f_{s,4x}}`, paired with binomial
/// `d_aligned = 0.25 * (d[m] + 2 * d[m - 1] + d[m - 2])` for exact `0.000 dB` and `0.000 deg`
/// invariance across `lin_mix in [0, 1]`.
#[inline(always)]
#[must_use]
pub fn step_shape_s_master4x_vec4<V: KernelVec4>(
    d_curr: V,
    state: &mut ShapeSStateMono4<V>,
    box2: &mut ShapeSMasterBox2StateMono4<V>,
    params: &ShapeSParams4<V>,
) -> V {
    let p = params.clamped();
    let one = V::splat(1.0);
    let half = V::splat(0.5);
    let quarter = V::splat(0.25);
    let rail = V::splat(SHAPE_S_SAFETY_RAIL);
    let neg_rail = V::splat(-SHAPE_S_SAFETY_RAIL);

    let d_c = d_curr.flush_recursive_state().clamp(neg_rail, rail);
    let d_prev = state.d_prev.flush_recursive_state().clamp(neg_rail, rail);
    let d_prev2 = box2.d_prev2.flush_recursive_state().clamp(neg_rail, rail);
    let d_aligned = d_c.add(d_prev2).add(d_prev.add(d_prev)).mul(quarter);
    let r_curr = d_c.mul(p.drive);

    let (odd_wf, alg_even, r_curr_safe) =
        eval_alg_adaa1_with_wavefolder_vec4(state.adaa_prev, r_curr, p.wf_mix);
    state.adaa_prev = r_curr_safe;
    box2.d_prev2 = d_prev;
    state.d_prev = d_c;

    let nonlin_curr = odd_wf.fma(p.g_even, alg_even);
    let nonlin_box2 = nonlin_curr
        .add(box2.nonlin_prev.flush_recursive_state())
        .mul(half);
    box2.nonlin_prev = nonlin_curr.flush_recursive_state();

    let one_m_lin = one.sub(p.lin_mix);
    one_m_lin
        .mul(nonlin_box2)
        .fma(p.lin_mix, d_aligned)
        .flush_recursive_state()
}

/// Steps 8-lane stereo Atom `S` at `Master 4x` (`Box2` on, `0-ULP` parity with [`step_shape_s_master4x_vec4`]).
#[inline(always)]
#[must_use]
pub fn step_shape_s_master4x_stereo8<S: StereoVec8>(
    d_curr: S,
    state: &mut ShapeSStateStereo8<S>,
    box2: &mut ShapeSMasterBox2StateStereo8<S>,
    params: &ShapeSParams4<S::Half>,
) -> S {
    let p = params.clamped();
    let one = S::splat(1.0);
    let half = S::splat(0.5);
    let quarter = S::splat(0.25);
    let rail = S::splat(SHAPE_S_SAFETY_RAIL);
    let neg_rail = S::splat(-SHAPE_S_SAFETY_RAIL);

    let d_c = d_curr.flush_recursive_state().clamp(neg_rail, rail);
    let d_prev = state.d_prev.flush_recursive_state().clamp(neg_rail, rail);
    let d_prev2 = box2.d_prev2.flush_recursive_state().clamp(neg_rail, rail);
    let d_aligned = d_c.add(d_prev2).add(d_prev.add(d_prev)).mul(quarter);

    let drive_s = S::broadcast_half(p.drive);
    let g_even_s = S::broadcast_half(p.g_even);
    let lin_mix_s = S::broadcast_half(p.lin_mix);
    let r_curr = d_c.mul(drive_s);

    let (odd_wf, alg_even, r_curr_safe) =
        eval_alg_adaa1_with_wavefolder_stereo8(state.adaa_prev, r_curr, p.wf_mix);
    state.adaa_prev = r_curr_safe;
    box2.d_prev2 = d_prev;
    state.d_prev = d_c;

    let nonlin_curr = odd_wf.fma(g_even_s, alg_even);
    let nonlin_box2 = nonlin_curr
        .add(box2.nonlin_prev.flush_recursive_state())
        .mul(half);
    box2.nonlin_prev = nonlin_curr.flush_recursive_state();

    let one_m_lin = one.sub(lin_mix_s);
    one_m_lin
        .mul(nonlin_box2)
        .fma(lin_mix_s, d_aligned)
        .flush_recursive_state()
}

/// Scalar Atom `S` step parameters for reverse-mode differentiation.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ShapeSScalarParams {
    pub drive: f32,
    pub g_even: f32,
    pub wf_mix: f32,
    pub lin_mix: f32,
}

/// Scalar Atom `S` reverse-mode pullback for one `1x`/`2x` subsample step (`Box2` off).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ShapeSStepAdjoint {
    pub adj_r_prev: f32,
    pub adj_d_prev: f32,
    pub adj_d_curr: f32,
    pub adj_drive: f32,
    pub adj_g_even: f32,
    pub adj_wf_mix: f32,
    pub adj_lin_mix: f32,
}

/// Evaluates scalar $C^2$ wavefolder odd ADAA1 `(wf_odd, dwf_dr_prev, dwf_dr_curr)` with zero `FDIV`
/// and exact cancellation-free interior differentiation.
#[inline]
#[must_use]
pub fn eval_c2_wf_odd_val_and_deriv_f32(r_prev: f32, r_curr: f32) -> (f32, f32, f32) {
    let rp = scrub_clamped_alg_endpoint_f32(r_prev);
    let rn = scrub_clamped_alg_endpoint_f32(r_curr);
    let max_abs = const_abs_f32(rp).max(const_abs_f32(rn));
    if max_abs <= 0.0 {
        return (0.0, 0.0, 0.0);
    }

    let lower = rp.min(rn);
    let upper = rp.max(rn);
    let cl_lo = lower.clamp(-1.0, 1.0);
    let cl_hi = upper.clamp(-1.0, 1.0);
    let inside = (cl_hi - cl_lo).max(0.0);
    let m = 0.5 * (cl_hi + cl_lo);
    let d = 0.5 * (cl_hi - cl_lo);
    let m2 = m * m;
    let d2 = d * d;
    let s = m2 + d2;
    let om = 1.0 - s;
    let q = om * om + 4.0 * m2 * d2;
    let wf_int = m * om * q;

    if max_abs <= 1.0 {
        // Cancellation-free polynomial derivatives on interior [-1, 1]^2.
        let dq_dm = 4.0 * m * (2.0 * d2 - om);
        let dq_dd = 4.0 * d * (2.0 * m2 - om);
        let dwf_dm = (om - 2.0 * m2) * q + m * om * dq_dm;
        let dwf_dd = m * (-2.0 * d * q + om * dq_dd);
        let sign = if rn >= rp { 1.0 } else { -1.0 };
        let dwf_drn = 0.5 * (dwf_dm + sign * dwf_dd);
        let dwf_drp = 0.5 * (dwf_dm - sign * dwf_dd);
        return (canonicalize_zero_f32_bits(wf_int), dwf_drp, dwf_drn);
    }

    // Rail-crossing or outside [-1, 1]: exact F_odd(r) = -(1/8)(1 - r^2)^4 on [-1, 1], 0 outside.
    let dist = upper - lower;
    if inside <= 0.0 || dist <= TINY_CROSSING_EPS {
        return (0.0, 0.0, 0.0);
    }
    let inv_dist = scalar_rcp_pos_nr3_f32(dist);
    let wf_val = wf_int * (inside * inv_dist);
    let w_odd_pt = |r: f32| -> f32 {
        if const_abs_f32(r) >= 1.0 {
            0.0
        } else {
            let t = 1.0 - r * r;
            r * t * t * t
        }
    };
    let diff = rn - rp;
    let inv_signed = if diff >= 0.0 { inv_dist } else { -inv_dist };
    let dwf_drn = (w_odd_pt(rn) - wf_val) * inv_signed;
    let dwf_drp = (wf_val - w_odd_pt(rp)) * inv_signed;
    (canonicalize_zero_f32_bits(wf_val), dwf_drp, dwf_drn)
}

/// Exact reverse-mode pullback for one scalar `1x`/`2x` Atom `S` step (`ref[arch.operators.differentiability]`).
///
/// Propagates `adj_y` into `(adj_r_prev, adj_d_prev, adj_d_curr, adj_drive, adj_g_even, adj_wf_mix, adj_lin_mix)`
/// plus optional upstream `adj_r_curr_out` carried back from the next subsample's `r_prev`.
#[inline]
#[must_use]
pub fn eval_shape_s_step_adjoint(
    r_prev: f32,
    d_prev: f32,
    d_curr: f32,
    params: &ShapeSScalarParams,
    adj_y: f32,
    adj_r_curr_out: f32,
) -> ShapeSStepAdjoint {
    let drive = params.drive.clamp(0.0, MAX_SHAPE_S_DRIVE);
    let g_even = params.g_even.clamp(-MAX_SHAPE_S_G_EVEN, MAX_SHAPE_S_G_EVEN);
    let wf_mix = params.wf_mix.clamp(0.0, 1.0);
    let lin_mix = params.lin_mix.clamp(0.0, 1.0);

    let d_c = canonicalize_zero_f32_bits(d_curr).clamp(-SHAPE_S_SAFETY_RAIL, SHAPE_S_SAFETY_RAIL);
    let d_p = canonicalize_zero_f32_bits(d_prev).clamp(-SHAPE_S_SAFETY_RAIL, SHAPE_S_SAFETY_RAIL);
    let d_aligned = 0.5 * (d_c + d_p);
    let r_raw = d_c * drive;
    let r_open = const_abs_f32(r_raw) < MAX_ALG_R;
    let r_curr = scrub_clamped_alg_endpoint_f32(r_raw);
    let r_p = scrub_clamped_alg_endpoint_f32(r_prev);

    let (alg_odd, alg_even, _) = eval_alg_adaa1_f32(r_p, r_curr);
    let alg_bwd = eval_alg_adaa1_backward_f32(r_p, r_curr);
    let (wf_odd, dwf_drp, dwf_drn) = if wf_mix > 0.0 {
        eval_c2_wf_odd_val_and_deriv_f32(r_p, r_curr)
    } else {
        (0.0, 0.0, 0.0)
    };

    let odd_wf = (1.0 - wf_mix) * alg_odd + wf_mix * wf_odd;
    let nonlin = odd_wf + g_even * alg_even;
    let one_m_lin = 1.0 - lin_mix;

    let adj_nonlin = adj_y * one_m_lin;
    let adj_d_aligned = adj_y * lin_mix;
    let adj_lin_mix = adj_y * (d_aligned - nonlin);
    let adj_g_even = adj_nonlin * alg_even;
    let adj_odd_wf = adj_nonlin;
    let adj_wf_mix = if wf_mix > 0.0 {
        adj_odd_wf * (wf_odd - alg_odd)
    } else {
        let (wf0, _, _) = eval_c2_wf_odd_val_and_deriv_f32(r_p, r_curr);
        adj_odd_wf * (wf0 - alg_odd)
    };

    let adj_alg_odd = adj_odd_wf * (1.0 - wf_mix);
    let adj_wf_odd = adj_odd_wf * wf_mix;
    let adj_alg_even = adj_nonlin * g_even;

    let adj_r_prev = adj_alg_odd * alg_bwd.d_odd_dr_prev
        + adj_alg_even * alg_bwd.d_even_dr_prev
        + adj_wf_odd * dwf_drp;
    let adj_r_curr = adj_r_curr_out
        + adj_alg_odd * alg_bwd.d_odd_dr_curr
        + adj_alg_even * alg_bwd.d_even_dr_curr
        + adj_wf_odd * dwf_drn;

    let adj_r_raw = if r_open { adj_r_curr } else { 0.0 };
    let adj_d_curr = 0.5 * adj_d_aligned + adj_r_raw * drive;
    let adj_d_prev = 0.5 * adj_d_aligned;
    let adj_drive = adj_r_raw * d_c;

    ShapeSStepAdjoint {
        adj_r_prev,
        adj_d_prev,
        adj_d_curr,
        adj_drive,
        adj_g_even,
        adj_wf_mix,
        adj_lin_mix,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simd::{GpuVec4, InterleavedStereo8};
    use proptest::prelude::*;

    fn alg_adaa1_f64(rp: f64, rn: f64) -> (f64, f64) {
        let sp = (1.0 + rp * rp).sqrt();
        let sn = (1.0 + rn * rn).sqrt();
        let odd = (rn + rp) / (sn + sp) * (1.0 + 0.5 / (sn * sp));
        let tp = rp * rp / (sp + 1.0);
        let tn = rn * rn / (sn + 1.0);
        let ts = tp + tn;
        let even = (2.0 * ts + ts * ts + tp * tn * (1.0 + ts) + rn * rp) / ((sn + sp) * sn * sp);
        (odd, even)
    }

    fn wf_odd_adaa1_f64(rp: f64, rn: f64) -> f64 {
        let f_anti = |r: f64| -> f64 {
            if r.abs() >= 1.0 {
                0.0
            } else {
                -0.125 * (1.0 - r * r).powi(4)
            }
        };
        if (rn - rp).abs() < 1.0e-12 {
            let m = 0.5 * (rp + rn);
            if m.abs() >= 1.0 {
                0.0
            } else {
                m * (1.0 - m * m).powi(3)
            }
        } else {
            (f_anti(rn) - f_anti(rp)) / (rn - rp)
        }
    }

    fn shape_s_step_f64(
        rp: f64,
        dp: f64,
        dc: f64,
        drive: f64,
        g_even: f64,
        wf_mix: f64,
        lin_mix: f64,
    ) -> f64 {
        let rn = dc * drive;
        let (ao, ae) = alg_adaa1_f64(rp, rn);
        let wo = wf_odd_adaa1_f64(rp, rn);
        let odd_wf = (1.0 - wf_mix) * ao + wf_mix * wo;
        let nonlin = odd_wf + g_even * ae;
        (1.0 - lin_mix) * nonlin + lin_mix * 0.5 * (dc + dp)
    }

    /// verify[dsp.op-n.polyadaa.linear-residual]
    /// verify[dsp.op-n.commuted.dc-equilibrium]
    /// verify[arch.operators.differentiability]
    #[test]
    fn test_shape_s_zero_bias_group_delay_0deg_and_fd_under_1e6() {
        // 1. Strict zero static bias: output(+0.0) == +0.0 (0 ULP) across modes.
        let p = ShapeSParams4 {
            drive: GpuVec4::splat(4.5),
            g_even: GpuVec4::splat(0.65),
            wf_mix: GpuVec4::splat(0.4),
            lin_mix: GpuVec4::splat(0.35),
        };
        let mut st_m = ShapeSStateMono4::<GpuVec4>::zero();
        let mut st_s = ShapeSStateStereo8::<InterleavedStereo8<GpuVec4>>::zero();
        let mut bx_m = ShapeSMasterBox2StateMono4::<GpuVec4>::zero();
        let mut bx_s = ShapeSMasterBox2StateStereo8::<InterleavedStereo8<GpuVec4>>::zero();
        assert_eq!(
            step_shape_s_vec4(GpuVec4::zero(), &mut st_m, &p)
                .to_array()
                .map(f32::to_bits),
            [0; 4]
        );
        assert_eq!(
            step_shape_s_stereo8(InterleavedStereo8::zero(), &mut st_s, &p)
                .into_lr()
                .0
                .to_array()
                .map(f32::to_bits),
            [0; 4]
        );
        assert_eq!(
            step_shape_s_master4x_vec4(GpuVec4::zero(), &mut st_m, &mut bx_m, &p)
                .to_array()
                .map(f32::to_bits),
            [0; 4]
        );
        assert_eq!(
            step_shape_s_master4x_stereo8(InterleavedStereo8::zero(), &mut st_s, &mut bx_s, &p)
                .into_lr()
                .1
                .to_array()
                .map(f32::to_bits),
            [0; 4]
        );

        // 2. Exact 0.000 deg group-delay skew across lin_mix in {0.0, 0.5, 1.0} at 1x/2x and 4x.
        let n = 64_usize;
        let omega = 2.0 * core::f64::consts::PI * 5.0 / (n as f64);
        let amp = 1.0e-3_f32;
        for &is_master4x in &[false, true] {
            let mut phases = [0.0_f64; 3];
            for (k, &lin_mix) in [0.0_f32, 0.5, 1.0].iter().enumerate() {
                let ps = ShapeSParams4 {
                    drive: GpuVec4::splat(1.0),
                    g_even: GpuVec4::zero(),
                    wf_mix: GpuVec4::zero(),
                    lin_mix: GpuVec4::splat(lin_mix),
                };
                let mut st = ShapeSStateMono4::<GpuVec4>::zero();
                let mut bx = ShapeSMasterBox2StateMono4::<GpuVec4>::zero();
                let mut re = 0.0_f64;
                let mut im = 0.0_f64;
                for m in 0..(2 * n) {
                    let x = amp * (omega * (m as f64)).cos() as f32;
                    let y = if is_master4x {
                        step_shape_s_master4x_vec4(GpuVec4::splat(x), &mut st, &mut bx, &ps)
                    } else {
                        step_shape_s_vec4(GpuVec4::splat(x), &mut st, &ps)
                    }
                    .to_array()[0];
                    if m >= n {
                        let ang = omega * (m as f64);
                        re += f64::from(y) * ang.cos();
                        im -= f64::from(y) * ang.sin();
                    }
                }
                phases[k] = im.atan2(re);
            }
            let expected = if is_master4x { -omega } else { -0.5 * omega };
            for (k, ph) in phases.iter().enumerate() {
                let err_deg = (*ph - expected).abs().to_degrees();
                assert!(
                    err_deg < 1.0e-3,
                    "group-delay skew mode4x={is_master4x} k={k}: err_deg={err_deg}"
                );
            }
        }

        // 3. Central-FD gradient accuracy < 1e-6 across interior, rail-crossing, and wf_mix == 0.
        let cases = [
            // (r_prev, d_prev, d_curr, drive, g_even, wf_mix, lin_mix)
            (
                0.25_f32, -0.15_f32, 0.32_f32, 1.8_f32, 0.4_f32, 0.35_f32, 0.3_f32,
            ),
            (
                -0.6_f32, 0.4_f32, 0.85_f32, 2.5_f32, -0.55_f32, 0.5_f32, 0.25_f32,
            ),
            (
                0.45_f32, 0.2_f32, -0.5_f32, 3.2_f32, 0.3_f32, 0.0_f32, 0.4_f32,
            ),
        ];
        let eps = 1.0e-6_f64;
        for (rp, dp, dc, drive, ge, wf, lm) in cases {
            let sp = ShapeSScalarParams {
                drive,
                g_even: ge,
                wf_mix: wf,
                lin_mix: lm,
            };
            let g = eval_shape_s_step_adjoint(rp, dp, dc, &sp, 1.0, 0.0);
            let rp64 = f64::from(rp);
            let dp64 = f64::from(dp);
            let dc64 = f64::from(dc);
            let dr64 = f64::from(drive);
            let ge64 = f64::from(ge);
            let wf64 = f64::from(wf);
            let lm64 = f64::from(lm);
            let fds = [
                (
                    "r_prev",
                    g.adj_r_prev,
                    (shape_s_step_f64(rp64 + eps, dp64, dc64, dr64, ge64, wf64, lm64)
                        - shape_s_step_f64(rp64 - eps, dp64, dc64, dr64, ge64, wf64, lm64))
                        / (2.0 * eps),
                ),
                (
                    "d_prev",
                    g.adj_d_prev,
                    (shape_s_step_f64(rp64, dp64 + eps, dc64, dr64, ge64, wf64, lm64)
                        - shape_s_step_f64(rp64, dp64 - eps, dc64, dr64, ge64, wf64, lm64))
                        / (2.0 * eps),
                ),
                (
                    "d_curr",
                    g.adj_d_curr,
                    (shape_s_step_f64(rp64, dp64, dc64 + eps, dr64, ge64, wf64, lm64)
                        - shape_s_step_f64(rp64, dp64, dc64 - eps, dr64, ge64, wf64, lm64))
                        / (2.0 * eps),
                ),
                (
                    "drive",
                    g.adj_drive,
                    (shape_s_step_f64(rp64, dp64, dc64, dr64 + eps, ge64, wf64, lm64)
                        - shape_s_step_f64(rp64, dp64, dc64, dr64 - eps, ge64, wf64, lm64))
                        / (2.0 * eps),
                ),
                (
                    "g_even",
                    g.adj_g_even,
                    (shape_s_step_f64(rp64, dp64, dc64, dr64, ge64 + eps, wf64, lm64)
                        - shape_s_step_f64(rp64, dp64, dc64, dr64, ge64 - eps, wf64, lm64))
                        / (2.0 * eps),
                ),
                (
                    "wf_mix",
                    g.adj_wf_mix,
                    (shape_s_step_f64(rp64, dp64, dc64, dr64, ge64, wf64 + eps, lm64)
                        - shape_s_step_f64(rp64, dp64, dc64, dr64, ge64, wf64 - eps, lm64))
                        / (2.0 * eps),
                ),
                (
                    "lin_mix",
                    g.adj_lin_mix,
                    (shape_s_step_f64(rp64, dp64, dc64, dr64, ge64, wf64, lm64 + eps)
                        - shape_s_step_f64(rp64, dp64, dc64, dr64, ge64, wf64, lm64 - eps))
                        / (2.0 * eps),
                ),
            ];
            for (name, val, fd) in fds {
                let rel = (f64::from(val) - fd).abs() / fd.abs().max(1.0);
                assert!(
                    rel < 1.0e-6,
                    "ShapeS FD mismatch {name} (wf={wf}): analytic={val}, fd={fd}, rel={rel}"
                );
            }
        }
    }

    proptest! {
        #[test]
        fn prop_shape_s_0ulp_mono_stereo_parity_and_extreme_rails(
            d_arr in prop::array::uniform4(-1.0e9_f32..1.0e9_f32),
            lin_mix in 0.0_f32..=1.0_f32,
            wf_mix in 0.0_f32..=1.0_f32,
        ) {
            let p = ShapeSParams4 {
                drive: GpuVec4::from_array([0.5, 2.0, 6.0, 12.0]),
                g_even: GpuVec4::from_array([-0.5, 0.0, 0.35, 0.8]),
                wf_mix: GpuVec4::splat(wf_mix),
                lin_mix: GpuVec4::splat(lin_mix),
            };
            let d4 = GpuVec4::from_array(d_arr);
            let mut sm = ShapeSStateMono4::<GpuVec4>::zero();
            let mut ss = ShapeSStateStereo8::<InterleavedStereo8<GpuVec4>>::zero();
            let mut bm = ShapeSMasterBox2StateMono4::<GpuVec4>::zero();
            let mut bs = ShapeSMasterBox2StateStereo8::<InterleavedStereo8<GpuVec4>>::zero();

            let ym = step_shape_s_vec4(d4, &mut sm, &p);
            let ys = step_shape_s_stereo8(InterleavedStereo8::from_lr(d4, d4), &mut ss, &p);
            prop_assert_eq!(ym.to_array().map(f32::to_bits), ys.left.to_array().map(f32::to_bits));
            prop_assert_eq!(ym.to_array().map(f32::to_bits), ys.right.to_array().map(f32::to_bits));
            for v in ym.to_array() {
                prop_assert!(v.is_finite());
            }

            let ym4 = step_shape_s_master4x_vec4(d4, &mut sm, &mut bm, &p);
            let ys4 = step_shape_s_master4x_stereo8(InterleavedStereo8::from_lr(d4, d4), &mut ss, &mut bs, &p);
            prop_assert_eq!(ym4.to_array().map(f32::to_bits), ys4.left.to_array().map(f32::to_bits));
            prop_assert_eq!(ym4.to_array().map(f32::to_bits), ys4.right.to_array().map(f32::to_bits));
            for v in ym4.to_array() {
                prop_assert!(v.is_finite());
            }
        }
    }
}
