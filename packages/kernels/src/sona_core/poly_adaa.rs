//! Pure-`f32`, division-free divided-difference `AlgADAA1`, shared segment geometry, and $C^2$
//! cubed-envelope wavefolder kernels (`ref[dsp.op-n.polyadaa.clamp]`,
//! `ref[dsp.op-n.polyadaa.midpoint]`, `ref[dsp.op-n.polyadaa.rail-crossing]`,
//! `ref[dsp.op-n.polyadaa.stereo-and-rail-guard]`, `ref[dsp.op-n.wavefolder.cubic-c2]`).

pub mod alg_adaa;
pub mod wavefolder;

use crate::simd::{KernelVec4, StereoVec8};

pub use alg_adaa::{
    AlgAdaa1BackwardOut, AlgAdaa1EndpointStereo8, MAX_ALG_R, eval_alg_adaa1_backward_f32,
    eval_alg_adaa1_f32, eval_alg_adaa1_stereo8, eval_alg_adaa1_vec4,
    eval_alg_adaa1_with_wavefolder_cached_stereo8, eval_alg_adaa1_with_wavefolder_stereo8,
    eval_alg_adaa1_with_wavefolder_vec4, prepare_alg_adaa1_endpoint_stereo8,
    scrub_clamped_alg_endpoint_f32, scrub_clamped_alg_endpoint_stereo8,
    scrub_clamped_alg_endpoint_vec4,
};
pub(crate) use alg_adaa::{
    eval_alg_adaa1_with_wavefolder_cached_vec4, eval_alg_adaa1_with_wavefolder_from_eps_stereo8,
    eval_alg_adaa1_with_wavefolder_pair_from_eps_stereo8, prepare_alg_adaa1_endpoint_pair_stereo8,
    prepare_alg_adaa1_endpoint_vec4,
};
pub use wavefolder::{
    QuadratureHysteresis2D, eval_c2_wavefolder_adaa_stereo8, eval_c2_wavefolder_adaa_vec4,
};

pub(super) const ONE_THIRD: f32 = 1.0 / 3.0;
pub(super) const ONE_FIFTH: f32 = 1.0 / 5.0;
pub const TINY_CROSSING_EPS: f32 = 1.0e-6;
/// Pre-clamp endpoint bound ensuring `upper - lower <= 2 * MAX_ADAA_ENDPOINT` never overflows to `+Inf`.
pub const MAX_ADAA_ENDPOINT: f32 = 1.0e18;

const _: () = assert!(TINY_CROSSING_EPS > 0.0);
const _: () = assert!(MAX_ADAA_ENDPOINT > 1.0 && (2.0 * MAX_ADAA_ENDPOINT).is_finite());

/// Scrubs non-finite lanes (`NaN`/`±Inf` -> `+0.0`), clamps finite extremes to `[-1e18, 1e18]`,
/// and canonicalizes `-0.0` to `+0.0` across 4 SIMD lanes.
#[inline(always)]
fn scrub_endpoint_vec4<V: KernelVec4>(u: V) -> V {
    let zero = V::zero();
    let max_abs_finite = V::splat(f32::MAX);
    let max_ep = V::splat(MAX_ADAA_ENDPOINT);
    let neg_max_ep = V::splat(-MAX_ADAA_ENDPOINT);
    let clamped = V::select_le(u.abs(), max_abs_finite, u, zero).clamp(neg_max_ep, max_ep);
    V::select_le(clamped.abs(), zero, zero, clamped)
}

/// Scrubs non-finite lanes (`NaN`/`±Inf` -> `+0.0`), clamps finite extremes to `[-1e18, 1e18]`,
/// and canonicalizes `-0.0` to `+0.0` across an 8-lane stereo register.
#[inline(always)]
fn scrub_endpoint_stereo8<S: StereoVec8>(u: S) -> S {
    let zero = S::zero();
    let max_abs_finite = S::splat(f32::MAX);
    let max_ep = S::splat(MAX_ADAA_ENDPOINT);
    let neg_max_ep = S::splat(-MAX_ADAA_ENDPOINT);
    let clamped = S::select_le(u.abs(), max_abs_finite, u, zero).clamp(neg_max_ep, max_ep);
    S::select_le(clamped.abs(), zero, zero, clamped)
}

#[derive(Copy, Clone, Debug)]
pub(super) struct SegmentGeom4<V: KernelVec4> {
    pub(super) lower: V,
    pub(super) upper: V,
    pub(super) m: V,
    pub(super) m2: V,
    pub(super) d2: V,
    pub(super) inside: V,
    pub(super) distance: V,
    pub(super) max_abs: V,
}

impl<V: KernelVec4> SegmentGeom4<V> {
    #[inline(always)]
    pub(super) fn from_scrubbed_endpoints(u0: V, u1: V) -> Self {
        let neg_one = V::splat(-1.0);
        let one = V::splat(1.0);
        let half = V::splat(0.5);
        let zero = V::zero();

        let lower = u0.min(u1);
        let upper = u0.max(u1);
        let clamped_lower = lower.clamp(neg_one, one);
        let clamped_upper = upper.clamp(neg_one, one);
        let m = half.mul(clamped_upper.add(clamped_lower));
        let d = half.mul(clamped_upper.sub(clamped_lower));
        let m2 = m.mul(m);
        let d2 = d.mul(d);
        let inside = clamped_upper.sub(clamped_lower).max(zero);
        let distance = upper.sub(lower);
        let max_abs = u0.abs().max(u1.abs());

        Self {
            lower,
            upper,
            m,
            m2,
            d2,
            inside,
            distance,
            max_abs,
        }
    }

    #[inline(always)]
    pub(super) fn from_endpoints(u_prev: V, u_curr: V) -> Self {
        let u0 = scrub_endpoint_vec4(u_prev);
        let u1 = scrub_endpoint_vec4(u_curr);
        Self::from_scrubbed_endpoints(u0, u1)
    }
}

#[derive(Copy, Clone, Debug)]
pub(super) struct SegmentGeom8<S: StereoVec8> {
    pub(super) lower: S,
    pub(super) upper: S,
    pub(super) m: S,
    pub(super) m2: S,
    pub(super) d2: S,
    pub(super) inside: S,
    pub(super) distance: S,
    pub(super) max_abs: S,
}

impl<S: StereoVec8> SegmentGeom8<S> {
    /// Builds segment geometry from already-scrubbed finite endpoints `u0, u1 in [-MAX_ALG_R, MAX_ALG_R]`
    /// with canonical `+0.0` (`0-ULP` identical to [`Self::from_endpoints`] without redundant scrubbing).
    #[inline(always)]
    pub(super) fn from_scrubbed_endpoints(u0: S, u1: S) -> Self {
        let neg_one = S::splat(-1.0);
        let one = S::splat(1.0);
        let half = S::splat(0.5);
        let zero = S::zero();

        let lower = u0.min(u1);
        let upper = u0.max(u1);
        let clamped_lower = lower.clamp(neg_one, one);
        let clamped_upper = upper.clamp(neg_one, one);
        let m = half.mul(clamped_upper.add(clamped_lower));
        let d = half.mul(clamped_upper.sub(clamped_lower));
        let m2 = m.mul(m);
        let d2 = d.mul(d);
        let inside = clamped_upper.sub(clamped_lower).max(zero);
        let distance = upper.sub(lower);
        let max_abs = u0.abs().max(u1.abs());

        Self {
            lower,
            upper,
            m,
            m2,
            d2,
            inside,
            distance,
            max_abs,
        }
    }

    #[inline(always)]
    pub(super) fn from_endpoints(u_prev: S, u_curr: S) -> Self {
        let u0 = scrub_endpoint_stereo8(u_prev);
        let u1 = scrub_endpoint_stereo8(u_curr);
        Self::from_scrubbed_endpoints(u0, u1)
    }
}

#[inline(always)]
pub(super) fn all_lanes_le_one_vec4<V: KernelVec4>(max_abs: V) -> bool {
    max_abs.all_le(V::splat(1.0))
}

#[inline(always)]
pub(super) fn all_lanes_le_one_stereo8<S: StereoVec8>(max_abs: S) -> bool {
    max_abs.all_le(S::splat(1.0))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simd::{GpuVec4, InterleavedStereo8};

    #[test]
    fn test_segment_geom_scrubbing_and_bounds() {
        for z in [0.0_f32, -0.0_f32] {
            let g4 = SegmentGeom4::from_endpoints(GpuVec4::splat(z), GpuVec4::splat(z));
            assert_eq!(g4.lower.to_array().map(f32::to_bits), [0; 4]);
            assert_eq!(g4.max_abs.to_array().map(f32::to_bits), [0; 4]);
            assert!(all_lanes_le_one_vec4(g4.max_abs));

            let s = InterleavedStereo8::<GpuVec4>::splat(z);
            let g8 = SegmentGeom8::from_endpoints(s, s);
            let (gl, gr) = g8.lower.into_lr();
            assert_eq!(gl.to_array().map(f32::to_bits), [0; 4]);
            assert_eq!(gr.to_array().map(f32::to_bits), [0; 4]);
            assert!(all_lanes_le_one_stereo8(g8.max_abs));
        }

        let prev4 = GpuVec4::from_array([f32::NAN, f32::INFINITY, -2.0e20, -2.0]);
        let curr4 = GpuVec4::from_array([f32::NEG_INFINITY, -0.5, 2.0e20, 3.0]);
        let g4 = SegmentGeom4::from_endpoints(prev4, curr4);
        assert_eq!(g4.lower.to_array()[0].to_bits(), 0);
        assert_eq!(g4.lower.to_array()[1], -0.5);
        assert_eq!(g4.upper.to_array()[2], MAX_ADAA_ENDPOINT);
        assert_eq!(g4.lower.to_array()[3], -2.0);
        assert_eq!(g4.upper.to_array()[3], 3.0);
        assert_eq!(g4.inside.to_array()[3], 2.0);
        assert!(!all_lanes_le_one_vec4(g4.max_abs));

        let g8 = SegmentGeom8::from_endpoints(
            InterleavedStereo8::from_lr(prev4, GpuVec4::splat(-0.25)),
            InterleavedStereo8::from_lr(curr4, GpuVec4::splat(0.75)),
        );
        assert!(!all_lanes_le_one_stereo8(g8.max_abs));
        assert_eq!(g8.inside.into_lr().0.to_array()[3], 2.0);
        assert_eq!(g8.distance.into_lr().1.to_array(), [1.0; 4]);
    }
}
