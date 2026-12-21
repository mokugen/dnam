//! Safe, `32 B`-aligned 4-lane `f64` SIMD vector primitive (`SimdF64x4`) driving LLVM
//! auto-vectorization (AVX2 `ymm` / NEON dual `v` pairs) across `SONA v5.0` Strip-Highway
//! forward and reverse-mode BPTT evaluation (`#![forbid(unsafe_code)]`, `ADR-0030`,
//! `ref[train.pipeline.isomorphism-parity]`).

#![forbid(unsafe_code)]

use core::ops::{Add, Mul, Neg, Sub};

use dnam_kernels::SOFT_RECT_EPS;

/// `32 B`-aligned 4-lane double-precision vector for strip lane-parallel arithmetic (`f64x4`).
#[repr(C, align(32))]
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct SimdF64x4(pub [f64; 4]);

const _: () = assert!(core::mem::size_of::<SimdF64x4>() == 32);
const _: () = assert!(core::mem::align_of::<SimdF64x4>() == 32);

impl SimdF64x4 {
    /// All-zero 4-lane vector.
    pub const ZERO: Self = Self([0.0; 4]);

    /// Constructs a vector from a 4-lane `[f64; 4]` array.
    #[inline(always)]
    #[must_use]
    pub const fn from_array(lanes: [f64; 4]) -> Self {
        Self(lanes)
    }

    /// Extracts the underlying `[f64; 4]` lane array.
    #[inline(always)]
    #[must_use]
    pub const fn to_array(self) -> [f64; 4] {
        self.0
    }

    /// Broadcasts one scalar `v` across all four lanes.
    #[inline(always)]
    #[must_use]
    pub const fn splat(v: f64) -> Self {
        Self([v, v, v, v])
    }

    /// Lane-wise multiply-add (`self * a + b`).
    #[inline(always)]
    #[must_use]
    pub fn mul_add(self, a: Self, b: Self) -> Self {
        Self([
            self.0[0] * a.0[0] + b.0[0],
            self.0[1] * a.0[1] + b.0[1],
            self.0[2] * a.0[2] + b.0[2],
            self.0[3] * a.0[3] + b.0[3],
        ])
    }

    /// Lane-wise scalar scaling (`self * s`).
    #[inline(always)]
    #[must_use]
    pub fn scale(self, s: f64) -> Self {
        Self([self.0[0] * s, self.0[1] * s, self.0[2] * s, self.0[3] * s])
    }

    /// Lane-wise clamp to `[lo, hi]`.
    #[inline(always)]
    #[must_use]
    pub fn clamp(self, lo: Self, hi: Self) -> Self {
        Self([
            self.0[0].clamp(lo.0[0], hi.0[0]),
            self.0[1].clamp(lo.0[1], hi.0[1]),
            self.0[2].clamp(lo.0[2], hi.0[2]),
            self.0[3].clamp(lo.0[3], hi.0[3]),
        ])
    }

    /// Horizontal 4-lane sum `(((v[0] + v[1]) + v[2]) + v[3])`.
    #[inline(always)]
    #[must_use]
    pub fn hsum(self) -> f64 {
        ((self.0[0] + self.0[1]) + self.0[2]) + self.0[3]
    }

    /// Horizontal 4-lane dot product (`sum_l self[l] * rhs[l]`).
    #[inline(always)]
    #[must_use]
    pub fn dot(self, rhs: Self) -> f64 {
        (self * rhs).hsum()
    }

    /// Column-major `4x4` matrix-vector product `sum_{col=0..4} cols[col] * x[col]`.
    #[inline(always)]
    #[must_use]
    pub fn matvec4(cols: &[[f64; 4]; 4], x: Self) -> Self {
        let c0 = Self(cols[0]).scale(x.0[0]);
        let c1 = Self(cols[1]).scale(x.0[1]);
        let c2 = Self(cols[2]).scale(x.0[2]);
        let c3 = Self(cols[3]).scale(x.0[3]);
        ((c0 + c1) + c2) + c3
    }

    /// Transposed column-major `4x4` matrix-vector product `[dot(cols[c], y) for c in 0..4]`.
    #[inline(always)]
    #[must_use]
    pub fn matvec4_transpose(cols: &[[f64; 4]; 4], y: Self) -> Self {
        Self([
            Self(cols[0]).dot(y),
            Self(cols[1]).dot(y),
            Self(cols[2]).dot(y),
            Self(cols[3]).dot(y),
        ])
    }

    /// Evaluates the $C^2$ quartic soft-rectifier `(phi, dphi)` on `[0, 2*eps]` across all four
    /// lanes, matching `dnam_kernels::soft_rect_quartic_vec4` in `f64` (`phi(x <= 0) == 0.0`,
    /// `dphi(x <= 0) == 0.0`, `[STAB-ZERO-DC]`).
    #[inline(always)]
    #[must_use]
    pub fn soft_rect_quartic(self) -> (Self, Self) {
        let eps = f64::from(SOFT_RECT_EPS);
        let two_eps = 2.0 * eps;
        let mut phi = [0.0_f64; 4];
        let mut dphi = [0.0_f64; 4];
        for l in 0..4 {
            let x = self.0[l];
            if x <= 0.0 || !x.is_finite() {
                phi[l] = 0.0;
                dphi[l] = 0.0;
            } else if x >= two_eps {
                phi[l] = x - eps;
                dphi[l] = 1.0;
            } else {
                let t = x / two_eps;
                let t2 = t * t;
                phi[l] = eps * (t2 * t) * (2.0 - t);
                dphi[l] = t2 * (3.0 - 2.0 * t);
            }
        }
        (Self(phi), Self(dphi))
    }

    /// Evaluates the even-symmetric $C^2$ full-wave soft rectifier `(r, dr/du)` across all 4 lanes.
    #[inline(always)]
    #[must_use]
    pub fn smooth_full_wave(self) -> (Self, Self) {
        let (p, dp) = self.soft_rect_quartic();
        let (n, dn) = (-self).soft_rect_quartic();
        (p + n, dp - dn)
    }
}

impl Add for SimdF64x4 {
    type Output = Self;

    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        Self([
            self.0[0] + rhs.0[0],
            self.0[1] + rhs.0[1],
            self.0[2] + rhs.0[2],
            self.0[3] + rhs.0[3],
        ])
    }
}

impl Sub for SimdF64x4 {
    type Output = Self;

    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        Self([
            self.0[0] - rhs.0[0],
            self.0[1] - rhs.0[1],
            self.0[2] - rhs.0[2],
            self.0[3] - rhs.0[3],
        ])
    }
}

impl Mul for SimdF64x4 {
    type Output = Self;

    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        Self([
            self.0[0] * rhs.0[0],
            self.0[1] * rhs.0[1],
            self.0[2] * rhs.0[2],
            self.0[3] * rhs.0[3],
        ])
    }
}

impl Neg for SimdF64x4 {
    type Output = Self;

    #[inline(always)]
    fn neg(self) -> Self {
        Self([-self.0[0], -self.0[1], -self.0[2], -self.0[3]])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_simd_f64x4_ops_matvec_and_quartic_fd() {
        let a = SimdF64x4::from_array([1.0, -2.0, 3.0, -4.0]);
        let b = SimdF64x4::from_array([0.5, 1.5, -0.25, 2.0]);
        assert_eq!((a + b).to_array(), [1.5, -0.5, 2.75, -2.0]);
        assert_eq!((a - b).to_array(), [0.5, -3.5, 3.25, -6.0]);
        assert_eq!((a * b).to_array(), [0.5, -3.0, -0.75, -8.0]);
        assert_eq!(
            a.mul_add(b, SimdF64x4::splat(1.0)).to_array(),
            [1.5, -2.0, 0.25, -7.0]
        );
        assert_eq!(a.dot(b), 0.5 - 3.0 - 0.75 - 8.0);
        assert_eq!(
            a.clamp(SimdF64x4::splat(-1.5), SimdF64x4::splat(2.0))
                .to_array(),
            [1.0, -1.5, 2.0, -1.5]
        );

        let cols = [
            [0.8, 0.1, -0.05, 0.02],
            [-0.08, 0.75, 0.06, -0.03],
            [0.04, -0.07, 0.82, 0.05],
            [-0.02, 0.03, -0.04, 0.9],
        ];
        let y = SimdF64x4::matvec4(&cols, a);
        let xt = SimdF64x4::matvec4_transpose(&cols, b);
        assert!((y.dot(b) - a.dot(xt)).abs() < 1.0e-14);

        // Exact [STAB-ZERO-DC] silence identity and non-finite scrubbing.
        let z0 = SimdF64x4::from_array([0.0, -0.0, -0.001, f64::NAN]);
        let (p0, dp0) = z0.soft_rect_quartic();
        assert_eq!(p0.to_array(), [0.0, 0.0, 0.0, 0.0]);
        assert_eq!(dp0.to_array(), [0.0, 0.0, 0.0, 0.0]);
        let (fw0, dfw0) = SimdF64x4::ZERO.smooth_full_wave();
        assert_eq!(fw0.to_array(), [0.0, 0.0, 0.0, 0.0]);
        assert_eq!(dfw0.to_array(), [0.0, 0.0, 0.0, 0.0]);

        // Probe negative, (0, 2*eps) interior points, and > 2*eps linear region against both
        // central FD and canonical dnam_kernels::soft_rect_quartic_f32 (< 1e-7).
        for sample in [
            [-0.05_f64, 0.0004, 0.0013, 0.08],
            [-0.0007_f64, 0.0001, 0.0019, 0.0025],
        ] {
            let x = SimdF64x4::from_array(sample);
            let (phi, dphi) = x.soft_rect_quartic();
            let (fw, dfw) = x.smooth_full_wave();
            let h = 1.0e-7;
            let (pp, _) = (x + SimdF64x4::splat(h)).soft_rect_quartic();
            let (pm, _) = (x - SimdF64x4::splat(h)).soft_rect_quartic();
            let (fp, _) = (x + SimdF64x4::splat(h)).smooth_full_wave();
            let (fm, _) = (x - SimdF64x4::splat(h)).smooth_full_wave();
            for l in 0..4 {
                assert!(phi.0[l] >= 0.0 && fw.0[l] >= 0.0);
                let fd_p = (pp.0[l] - pm.0[l]) / (2.0 * h);
                let fd_f = (fp.0[l] - fm.0[l]) / (2.0 * h);
                assert!((dphi.0[l] - fd_p).abs() < 1.0e-8);
                assert!((dfw.0[l] - fd_f).abs() < 1.0e-8);
                let (k_phi, k_dphi) = dnam_kernels::soft_rect_quartic_f32(sample[l] as f32);
                assert!(
                    (phi.0[l] - f64::from(k_phi)).abs() < 1.0e-7,
                    "x={} phi={} k_phi={}",
                    sample[l],
                    phi.0[l],
                    k_phi
                );
                assert!(
                    (dphi.0[l] - f64::from(k_dphi)).abs() < 1.0e-7,
                    "x={} dphi={} k_dphi={}",
                    sample[l],
                    dphi.0[l],
                    k_dphi
                );
            }
        }
    }
}
