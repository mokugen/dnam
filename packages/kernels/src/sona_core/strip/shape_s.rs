//! `SONA v5.0` Atom `S` — Rate-independent demagnetized `Play-ADAA1` hysteresis + static
//! waveshaper (`AlgADAA1(4096, NR3)`, optional $C^2$ cubed-envelope wavefolder with `0 B` state
//! & `0` extra cycles when `wf_mix == 0`, zero-DC `g_even`, delay-matched linear residual
//! `lin_mix in [0, 1]`, and strict `b_0 == 0` zero static bias; `ADR-0030`,
//! `ref[dsp.op-n.hysteresis.quadrature]`, `ref[dsp.op-n.polyadaa.linear-residual]`,
//! `ref[dsp.op-n.wavefolder.cubic-c2]`, `ref[dsp.op-n.commuted.dc-equilibrium]`).
//!
//! Group-delay alignment guarantee across `lin_mix in [0.0, 1.0]`:
//! - `m_core in {1, 2}` (`Box2` off): `AlgADAA1` has `+0.5`-tick group delay; `d_aligned = 0.5 * (d[m] + d[m-1])`
//!   has `+0.5`-tick group delay -> `0.000 deg` phase skew across `lin_mix`.
//! - `m_core == 4` (`Master 4x`, `Box2` on): `Box2(AlgADAA1)` has `+1.0`-tick linear-phase group delay;
//!   `d_aligned = 0.25 * (d[m] + 2 * d[m - 1] + d[m - 2])` has `+1.0`-tick group delay -> `0.000 deg`
//!   phase skew across `lin_mix`.
//!
//! Strictly `#![no_std]`, `#![forbid(unsafe_code)]`, zero `FDIV`/`FSQRT`/`IDIV`/`libm`, and
//! `spirv-unknown-naga-wgsl`-clean.

mod adjoint;

pub use adjoint::{
    ShapeSOutAdjoint, ShapeSScalarParams, ShapeSStepAdjoint, ShapeSStepIn,
    eval_c2_wf_odd_val_and_deriv_f32, eval_shape_s_step_adjoint,
};

use crate::simd::{GpuVec4, InterleavedStereo8, KernelVec4, MAX_PARALRU_R_F32, StereoVec8};
use crate::sona_core::poly_adaa::{
    eval_alg_adaa1_with_wavefolder_stereo8, eval_alg_adaa1_with_wavefolder_vec4,
    scrub_clamped_alg_endpoint_stereo8, scrub_clamped_alg_endpoint_vec4,
};

/// Upper bound on Atom `S` pre-drive (`32.0`).
pub const MAX_SHAPE_S_DRIVE: f32 = 32.0;
/// Upper magnitude bound on zero-DC even-harmonic weight `g_even in [-1.0, 1.0]`.
pub const MAX_SHAPE_S_G_EVEN: f32 = 1.0;
/// Upper bound on `Play-ADAA1` coercive deadzone half-width `hyst_rho in {0} U [0.02, 4.0]`.
pub const MAX_SHAPE_S_HYST_RHO: f32 = 4.0;
/// Minimum non-zero active coercive width floor for wire-encoded `hyst_rho` (`0.02`).
pub const MIN_SHAPE_S_ACTIVE_HYST_RHO: f32 = 0.02;
/// Upper bound on `Play-ADAA1` hysteresis blend `hyst_eta in [0.0, 0.85]` preserving `(1 - eta) >= 0.15`.
pub const MAX_SHAPE_S_HYST_ETA: f32 = 0.85;
/// Minimum direct linear pre-drive gradient floor `(1 - MAX_SHAPE_S_HYST_ETA == 0.15)`.
pub const MIN_SHAPE_S_LINEAR_HYST_FRAC: f32 = 1.0 - MAX_SHAPE_S_HYST_ETA;
/// AC-bias demagnetization time constant (`25 ms`) ensuring `[STAB-ZERO-DC]` decay at silence.
pub const SHAPE_S_DEMAG_TAU_SEC: f32 = 0.025;
/// Finite safety rail on Atom `S` linear residual path (`1.0e6`, preserving `+-100` headroom).
pub const SHAPE_S_SAFETY_RAIL: f32 = 1.0e6;

const _: () = assert!(MAX_SHAPE_S_DRIVE == 32.0);
const _: () = assert!(MAX_SHAPE_S_G_EVEN > 0.0 && MAX_SHAPE_S_G_EVEN <= 1.0);
const _: () = assert!(
    MIN_SHAPE_S_ACTIVE_HYST_RHO > 0.0 && MIN_SHAPE_S_ACTIVE_HYST_RHO < MAX_SHAPE_S_HYST_RHO
);
const _: () = assert!(MAX_SHAPE_S_HYST_RHO == 4.0 && MAX_SHAPE_S_HYST_ETA == 0.85);
const _: () =
    assert!(MIN_SHAPE_S_LINEAR_HYST_FRAC >= 0.1499 && MIN_SHAPE_S_LINEAR_HYST_FRAC <= 0.1501);
const _: () = assert!(SHAPE_S_DEMAG_TAU_SEC == 0.025);
const _: () = assert!(SHAPE_S_SAFETY_RAIL >= 100.0);

/// 4-lane hoisted parameters for Atom `S` (`drive`, `g_even`, `wf_mix`, `lin_mix`, `Play-ADAA1`).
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
    /// Demagnetized `Play-ADAA1` coercive deadzone half-width `rho in [0.0, 4.0]` (`0.0` = `0-ULP` bypass).
    pub hyst_rho: V,
    /// Demagnetized `Play-ADAA1` hysteresis blend `eta in [0.0, 0.85]` (`0.0` = `0-ULP` bypass).
    pub hyst_eta: V,
    /// Rate-invariant `25 ms` AC-bias demagnetization pole `exp(-1 / (0.025 * f_{s,core}))`.
    pub alpha_demag: f32,
}

impl<V: KernelVec4> ShapeSParams4<V> {
    /// Delay-matched pure linear bypass (`drive = 1.0`, `g_even = 0.0`, `wf_mix = 0.0`,
    /// `lin_mix = 1.0`, hysteresis off).
    #[inline]
    #[must_use]
    pub fn identity_bypass() -> Self {
        Self {
            drive: V::splat(1.0),
            g_even: V::zero(),
            wf_mix: V::zero(),
            lin_mix: V::splat(1.0),
            hyst_rho: V::zero(),
            hyst_eta: V::zero(),
            alpha_demag: 0.0,
        }
    }

    /// Clamps all Atom `S` parameters to their canonical BIBO/passivity domains.
    #[inline(always)]
    #[must_use]
    pub fn clamped(&self) -> Self {
        let zero = V::zero();
        let one = V::splat(1.0);
        let alpha_demag = if self.alpha_demag.is_finite() {
            self.alpha_demag.clamp(0.0, MAX_PARALRU_R_F32)
        } else {
            0.0
        };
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
            hyst_rho: self
                .hyst_rho
                .flush_recursive_state()
                .clamp(zero, V::splat(MAX_SHAPE_S_HYST_RHO)),
            hyst_eta: self
                .hyst_eta
                .flush_recursive_state()
                .clamp(zero, V::splat(MAX_SHAPE_S_HYST_ETA)),
            alpha_demag,
        }
    }
}

/// 8-lane stereo recursive state for one Atom `S` stage (`96 B` exact for `InterleavedStereo8<GpuVec4>`).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ShapeSStateStereo8<S: StereoVec8> {
    /// Previous scrubbed/clamped pre-activation endpoint `r_eff[m - 1] in [-MAX_ALG_R, MAX_ALG_R]`.
    pub adaa_prev: S,
    /// Previous scrubbed input sample `d[m - 1]` for delay-matched `lin_mix`.
    pub d_prev: S,
    /// Previous demagnetized `Play-ADAA1` magnetic play state `p[m - 1] in [-MAX_ALG_R, MAX_ALG_R]`.
    pub play_prev: S,
}

impl<S: StereoVec8> ShapeSStateStereo8<S> {
    /// Zero resting equilibrium (`+0.0f32`, `0 ULP`).
    #[inline]
    #[must_use]
    pub fn zero() -> Self {
        Self {
            adaa_prev: S::zero(),
            d_prev: S::zero(),
            play_prev: S::zero(),
        }
    }
}

/// 4-lane mono recursive state for one Atom `S` stage (`48 B` exact for `GpuVec4`).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ShapeSStateMono4<V: KernelVec4> {
    /// Previous scrubbed/clamped pre-activation endpoint `r_eff[m - 1]`.
    pub adaa_prev: V,
    /// Previous scrubbed input sample `d[m - 1]` for delay-matched `lin_mix`.
    pub d_prev: V,
    /// Previous demagnetized `Play-ADAA1` magnetic play state `p[m - 1]`.
    pub play_prev: V,
}

impl<V: KernelVec4> ShapeSStateMono4<V> {
    /// Zero resting equilibrium (`+0.0f32`, `0 ULP`).
    #[inline]
    #[must_use]
    pub fn zero() -> Self {
        Self {
            adaa_prev: V::zero(),
            d_prev: V::zero(),
            play_prev: V::zero(),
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
    assert!(core::mem::size_of::<ShapeSStateStereo8<InterleavedStereo8<GpuVec4>>>() == 96);
const _: () = assert!(core::mem::size_of::<ShapeSStateMono4<GpuVec4>>() == 48);
const _: () = assert!(
    core::mem::size_of::<ShapeSMasterBox2StateStereo8<InterleavedStereo8<GpuVec4>>>() == 64
);
const _: () = assert!(core::mem::size_of::<ShapeSMasterBox2StateMono4<GpuVec4>>() == 32);

/// Steps 4-lane demagnetized `Play-ADAA1` hysteresis on scrubbed `r_safe in [-MAX_ALG_R, MAX_ALG_R]`:
/// `p = r - clamp(r - alpha_demag * p_prev, -rho, +rho)`, `r_eff = fma(eta, p - r, r)` (`0 FDIV`).
#[inline(always)]
#[must_use]
pub(crate) fn step_play_hyst_vec4<V: KernelVec4>(
    r_safe: V,
    play_prev: &mut V,
    hyst_rho: V,
    hyst_eta: V,
    alpha_demag: f32,
) -> V {
    let p_prev = scrub_clamped_alg_endpoint_vec4(*play_prev);
    let p_dec = p_prev.mul(V::splat(alpha_demag));
    let clamped_diff = r_safe.sub(p_dec).clamp(hyst_rho.neg(), hyst_rho);
    let p_new = r_safe.sub(clamped_diff).flush_recursive_state();
    *play_prev = p_new;
    r_safe.fma(hyst_eta, p_new.sub(r_safe))
}

/// Steps 8-lane stereo demagnetized `Play-ADAA1` hysteresis (`0-ULP` parity with [`step_play_hyst_vec4`]).
#[inline(always)]
#[must_use]
pub(crate) fn step_play_hyst_stereo8<S: StereoVec8>(
    r_safe: S,
    play_prev: &mut S,
    hyst_rho: S::Half,
    hyst_eta: S::Half,
    alpha_demag: f32,
) -> S {
    let p_prev = scrub_clamped_alg_endpoint_stereo8(*play_prev);
    let p_dec = p_prev.mul(S::splat(alpha_demag));
    let clamped_diff = r_safe.sub(p_dec).clamp_half(hyst_rho.neg(), hyst_rho);
    let p_new = r_safe.sub(clamped_diff).flush_recursive_state();
    *play_prev = p_new;
    r_safe.fma_half(hyst_eta, p_new.sub(r_safe))
}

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
    let zero = V::zero();
    let one = V::splat(1.0);
    let half = V::splat(0.5);
    let rail = V::splat(SHAPE_S_SAFETY_RAIL);
    let neg_rail = V::splat(-SHAPE_S_SAFETY_RAIL);

    let d_c = d_curr.flush_recursive_state().clamp(neg_rail, rail);
    let d_prev = state.d_prev.flush_recursive_state().clamp(neg_rail, rail);
    let d_aligned = d_c.add(d_prev).mul(half);
    let r_raw = d_c.mul(p.drive);
    let hyst_zero = p.hyst_rho.mul(p.hyst_eta).all_le(zero);
    let r_eff = if hyst_zero {
        r_raw
    } else {
        let r_safe = scrub_clamped_alg_endpoint_vec4(r_raw);
        step_play_hyst_vec4(
            r_safe,
            &mut state.play_prev,
            p.hyst_rho,
            p.hyst_eta,
            p.alpha_demag,
        )
    };

    let (odd_wf, alg_even, r_curr_safe) =
        eval_alg_adaa1_with_wavefolder_vec4(state.adaa_prev, r_eff, p.wf_mix);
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
    let zero_h = S::Half::zero();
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
    let r_raw = d_c.mul(drive_s);
    let hyst_zero = p.hyst_rho.mul(p.hyst_eta).all_le(zero_h);
    let r_eff = if hyst_zero {
        r_raw
    } else {
        let r_safe = scrub_clamped_alg_endpoint_stereo8(r_raw);
        step_play_hyst_stereo8(
            r_safe,
            &mut state.play_prev,
            p.hyst_rho,
            p.hyst_eta,
            p.alpha_demag,
        )
    };

    let (odd_wf, alg_even, r_curr_safe) =
        eval_alg_adaa1_with_wavefolder_stereo8(state.adaa_prev, r_eff, p.wf_mix);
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
    let zero = V::zero();
    let one = V::splat(1.0);
    let half = V::splat(0.5);
    let quarter = V::splat(0.25);
    let rail = V::splat(SHAPE_S_SAFETY_RAIL);
    let neg_rail = V::splat(-SHAPE_S_SAFETY_RAIL);

    let d_c = d_curr.flush_recursive_state().clamp(neg_rail, rail);
    let d_prev = state.d_prev.flush_recursive_state().clamp(neg_rail, rail);
    let d_prev2 = box2.d_prev2.flush_recursive_state().clamp(neg_rail, rail);
    let d_aligned = d_c.add(d_prev2).add(d_prev.add(d_prev)).mul(quarter);
    let r_raw = d_c.mul(p.drive);
    let hyst_zero = p.hyst_rho.mul(p.hyst_eta).all_le(zero);
    let r_eff = if hyst_zero {
        r_raw
    } else {
        let r_safe = scrub_clamped_alg_endpoint_vec4(r_raw);
        step_play_hyst_vec4(
            r_safe,
            &mut state.play_prev,
            p.hyst_rho,
            p.hyst_eta,
            p.alpha_demag,
        )
    };

    let (odd_wf, alg_even, r_curr_safe) =
        eval_alg_adaa1_with_wavefolder_vec4(state.adaa_prev, r_eff, p.wf_mix);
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
    let zero_h = S::Half::zero();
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
    let r_raw = d_c.mul(drive_s);
    let hyst_zero = p.hyst_rho.mul(p.hyst_eta).all_le(zero_h);
    let r_eff = if hyst_zero {
        r_raw
    } else {
        let r_safe = scrub_clamped_alg_endpoint_stereo8(r_raw);
        step_play_hyst_stereo8(
            r_safe,
            &mut state.play_prev,
            p.hyst_rho,
            p.hyst_eta,
            p.alpha_demag,
        )
    };

    let (odd_wf, alg_even, r_curr_safe) =
        eval_alg_adaa1_with_wavefolder_stereo8(state.adaa_prev, r_eff, p.wf_mix);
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simd::{GpuVec4, InterleavedStereo8};
    use proptest::prelude::*;

    /// verify[dsp.op-n.polyadaa.linear-residual]
    /// verify[dsp.op-n.commuted.dc-equilibrium]
    /// verify[dsp.op-n.hysteresis.quadrature]
    #[test]
    fn test_shape_s_zero_bias_group_delay_0deg_and_play_hysteresis_invariants() {
        // 1. Strict zero static bias: output(+0.0) == +0.0 (0 ULP) across modes.
        let p = ShapeSParams4 {
            drive: GpuVec4::splat(4.5),
            g_even: GpuVec4::splat(0.65),
            wf_mix: GpuVec4::splat(0.4),
            lin_mix: GpuVec4::splat(0.35),
            hyst_rho: GpuVec4::splat(0.4),
            hyst_eta: GpuVec4::splat(0.6),
            alpha_demag: (-1.0_f64 / (0.025 * 96_000.0)).exp() as f32,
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
                    hyst_rho: GpuVec4::zero(),
                    hyst_eta: GpuVec4::zero(),
                    alpha_demag: 0.0,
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

        // 3. Exact 0-ULP bypass when rho == 0 or eta == 0 (both all-lane and per-lane mixed).
        let p_zero_ref = ShapeSParams4 {
            drive: GpuVec4::splat(2.5),
            g_even: GpuVec4::splat(0.25),
            wf_mix: GpuVec4::splat(0.15),
            lin_mix: GpuVec4::splat(0.2),
            hyst_rho: GpuVec4::zero(),
            hyst_eta: GpuVec4::zero(),
            alpha_demag: 0.999,
        };
        let p_mixed = ShapeSParams4 {
            hyst_rho: GpuVec4::from_array([0.0, 0.5, 0.0, 0.5]),
            hyst_eta: GpuVec4::from_array([0.6, 0.0, 0.0, 0.6]),
            ..p_zero_ref
        };
        let mut st_ref = ShapeSStateMono4::<GpuVec4>::zero();
        let mut st_mix = ShapeSStateMono4::<GpuVec4>::zero();
        for m in 0..32 {
            let x = GpuVec4::splat(0.9 * ((m as f32) * 0.37).sin());
            let yr = step_shape_s_vec4(x, &mut st_ref, &p_zero_ref).to_array();
            let ym = step_shape_s_vec4(x, &mut st_mix, &p_mixed).to_array();
            // Lanes 0 (rho=0), 1 (eta=0), 2 (both 0) must match 0-ULP; lane 3 diverges.
            for lane in 0..3 {
                assert_eq!(ym[lane].to_bits(), yr[lane].to_bits());
            }
        }

        // 4. [STAB-ZERO-DC]: magnetized play state decays smoothly to canonical +0.0 under silence.
        let mut st_dc = ShapeSStateMono4::<GpuVec4>::zero();
        let p_dc = ShapeSParams4 {
            drive: GpuVec4::splat(2.0),
            g_even: GpuVec4::zero(),
            wf_mix: GpuVec4::zero(),
            lin_mix: GpuVec4::zero(),
            hyst_rho: GpuVec4::splat(0.3),
            hyst_eta: GpuVec4::splat(0.75),
            alpha_demag: (-1.0_f64 / (0.025 * 48_000.0)).exp() as f32,
        };
        for _ in 0..32 {
            let _ = step_shape_s_vec4(GpuVec4::splat(1.5), &mut st_dc, &p_dc);
        }
        assert!(st_dc.play_prev.to_array()[0] > 2.0);
        // 25 ms * 10 = 250 ms = 12,000 samples -> decays by e^-10 (< 5e-5); run to full zero flush.
        for _ in 0..160_000 {
            let _ = step_shape_s_vec4(GpuVec4::zero(), &mut st_dc, &p_dc);
        }
        assert_eq!(st_dc.play_prev.to_array()[0].to_bits(), 0);
        assert_eq!(
            step_shape_s_vec4(GpuVec4::zero(), &mut st_dc, &p_dc).to_array()[0].to_bits(),
            0
        );

        // 5. Rate-independent B-H loop area parity across 96 kHz (2x) and 384 kHz (1x) at 200 Hz
        // and exact 0-ULP odd lane sign-flip symmetry.
        let measure_bh_area = |fs_core: f64| -> f64 {
            let freq = 200.0_f64;
            let period = (fs_core / freq).round() as usize;
            let ps = ShapeSParams4 {
                drive: GpuVec4::splat(2.0),
                g_even: GpuVec4::zero(),
                wf_mix: GpuVec4::zero(),
                lin_mix: GpuVec4::zero(),
                hyst_rho: GpuVec4::splat(0.45),
                hyst_eta: GpuVec4::splat(0.70),
                alpha_demag: (-1.0_f64 / (0.025 * fs_core)).exp() as f32,
            };
            let mut st_pos = ShapeSStateMono4::<GpuVec4>::zero();
            let mut st_neg = ShapeSStateMono4::<GpuVec4>::zero();
            let mut area = 0.0_f64;
            let mut prev_x = 0.0_f64;
            for m in 0..(3 * period) {
                let x = (core::f64::consts::TAU * (m as f64) / (period as f64)).sin() as f32;
                let yp = step_shape_s_vec4(GpuVec4::splat(x), &mut st_pos, &ps).to_array()[0];
                let yn = step_shape_s_vec4(GpuVec4::splat(-x), &mut st_neg, &ps).to_array()[0];
                assert_eq!((-yn + 0.0).to_bits(), (yp + 0.0).to_bits());
                if m >= 2 * period {
                    area += f64::from(yp) * (f64::from(x) - prev_x);
                }
                prev_x = f64::from(x);
            }
            area.abs()
        };
        let area_96k = measure_bh_area(96_000.0);
        let area_384k = measure_bh_area(384_000.0);
        assert!(
            area_96k > 0.25,
            "non-degenerate B-H loop expected: {area_96k}"
        );
        let rel_area_diff = (area_96k - area_384k).abs() / area_96k;
        assert!(
            rel_area_diff < 1.5e-2,
            "rate-independent B-H loop diverged: 96k={area_96k}, 384k={area_384k}, rel={rel_area_diff}"
        );
    }

    proptest! {
        #[test]
        fn prop_shape_s_0ulp_mono_stereo_parity_and_extreme_rails(
            d_arr in prop::array::uniform4(-1.0e9_f32..1.0e9_f32),
            lin_mix in 0.0_f32..=1.0_f32,
            wf_mix in 0.0_f32..=1.0_f32,
            hyst_rho in 0.0_f32..=MAX_SHAPE_S_HYST_RHO,
            hyst_eta in 0.0_f32..=MAX_SHAPE_S_HYST_ETA,
        ) {
            let p = ShapeSParams4 {
                drive: GpuVec4::from_array([0.5, 2.0, 6.0, 12.0]),
                g_even: GpuVec4::from_array([-0.5, 0.0, 0.35, 0.8]),
                wf_mix: GpuVec4::splat(wf_mix),
                lin_mix: GpuVec4::splat(lin_mix),
                hyst_rho: GpuVec4::splat(hyst_rho),
                hyst_eta: GpuVec4::splat(hyst_eta),
                alpha_demag: 0.999,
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
            prop_assert_eq!(sm.play_prev.to_array().map(f32::to_bits), ss.play_prev.left.to_array().map(f32::to_bits));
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
