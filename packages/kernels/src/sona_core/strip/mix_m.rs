//! `SONA v5.0` Atom `M`: stateless `4x4` intra-channel contractive cross-lane mixer
//! (`M = I + dM`, `||M||_2 <= 1`) plus `1`-scalar voltage-normalized Mid/Side stereo coupling
//! `ms_couple` (`0.5 * (L + R)` for `0.00 dB` `REQ-7.4` centered mono parity, `0 B` state;
//! `ADR-0030`, `ref[arch.operators.tri-kernel]`, `ref[dsp.router.mid-side-input]`).
//!
//! Strictly `#![no_std]`, `#![forbid(unsafe_code)]`, zero `FDIV`/`FSQRT`/`IDIV`/`libm`, and
//! `spirv-unknown-naga-wgsl`-clean.

use crate::simd::{
    KernelVec4, StereoVec8, canonicalize_zero_f32_bits, const_abs_f32, scalar_rsqrt_pos_nr3_f32,
};

/// Upper bound on passive voltage-normalized Mid/Side coupling (`0.0` = identity, `1.0` = mono
/// `0.5 * (L + R)`, `2.0` = unitary `L <-> R` swap; spectral norm `||M_ms||_2 == 1.0`).
pub const MAX_MIX_M_MS_COUPLE: f32 = 2.0;

const _: () = assert!(MAX_MIX_M_MS_COUPLE == 2.0);

/// Stateless Atom `M` parameters (`0 B` recursive state): column-major `4x4` contractive lane
/// matrix `cols` (`||M||_2 <= 1`) and scalar voltage-normalized stereo coupling `ms_couple`.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct MixMParams {
    /// Column-major `4x4` intra-channel lane matrix (`cols[col][row]`, `||M||_2 <= 1`).
    pub cols: [[f32; 4]; 4],
    /// Passive Mid/Side stereo coupling scalar in `[0.0, 2.0]` (`0.0` = bypass, `1.0` = Mid).
    pub ms_couple: f32,
}

const _: () = assert!(core::mem::size_of::<MixMParams>() == 68);
const _: () = assert!(core::mem::align_of::<MixMParams>() == 4);

impl Default for MixMParams {
    #[inline(always)]
    fn default() -> Self {
        Self::identity()
    }
}

impl MixMParams {
    /// Returns exact `0-ULP` continuous identity `M = I`, `ms_couple = 0.0`.
    #[inline(always)]
    #[must_use]
    pub const fn identity() -> Self {
        Self {
            cols: [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            ms_couple: 0.0,
        }
    }

    /// Forms `M = I + dm` and projects onto `||M||_2 <= 1` using the division-free Holder bound
    /// `||M||_2 <= sqrt(||M||_1 * ||M||_inf)` via `scalar_rsqrt_pos_nr3_f32` (preserving `M = I`
    /// bit-for-bit when `dm == 0`).
    #[inline]
    #[must_use]
    pub fn from_delta_contractive(dm: [[f32; 4]; 4], ms_couple: f32) -> Self {
        let mut cols = [[0.0_f32; 4]; 4];
        let mut c = 0_usize;
        while c < 4 {
            let mut r = 0_usize;
            while r < 4 {
                let d = canonicalize_zero_f32_bits(dm[c][r]);
                let diag = if r == c { 1.0 } else { 0.0 };
                cols[c][r] = diag + d;
                r += 1;
            }
            c += 1;
        }
        Self::from_cols_contractive(cols, ms_couple)
    }

    /// Projects an arbitrary `4x4` column-major matrix onto `||M||_2 <= 1` (`0 FDIV`, `0 FSQRT`)
    /// and clamps `ms_couple` into `[0.0, MAX_MIX_M_MS_COUPLE]`.
    #[inline]
    #[must_use]
    pub fn from_cols_contractive(mut cols: [[f32; 4]; 4], ms_couple: f32) -> Self {
        let mut norm_1 = 0.0_f32;
        let mut row_sums = [0.0_f32; 4];
        let mut c = 0_usize;
        while c < 4 {
            let mut col_sum = 0.0_f32;
            let mut r = 0_usize;
            while r < 4 {
                let v = canonicalize_zero_f32_bits(cols[c][r]);
                cols[c][r] = v;
                let a = const_abs_f32(v);
                col_sum += a;
                row_sums[r] += a;
                r += 1;
            }
            if col_sum > norm_1 {
                norm_1 = col_sum;
            }
            c += 1;
        }
        let mut norm_inf = row_sums[0];
        if row_sums[1] > norm_inf {
            norm_inf = row_sums[1];
        }
        if row_sums[2] > norm_inf {
            norm_inf = row_sums[2];
        }
        if row_sums[3] > norm_inf {
            norm_inf = row_sums[3];
        }
        let bound_sq = norm_1 * norm_inf;
        if bound_sq > 1.0 {
            let scale = scalar_rsqrt_pos_nr3_f32(bound_sq);
            let mut cj = 0_usize;
            while cj < 4 {
                let mut rj = 0_usize;
                while rj < 4 {
                    cols[cj][rj] = canonicalize_zero_f32_bits(cols[cj][rj] * scale);
                    rj += 1;
                }
                cj += 1;
            }
        }
        let ms_c = if ms_couple.is_nan() {
            0.0
        } else {
            canonicalize_zero_f32_bits(ms_couple.clamp(0.0, MAX_MIX_M_MS_COUPLE))
        };
        Self {
            cols,
            ms_couple: ms_c,
        }
    }
}

/// Evaluates stateless `4x4` Atom `M` lane mix `y = M * x` on a 4-lane `KernelVec4` mono register
/// (`0-ULP` parity with [`step_mix_m_stereo8`] when `ms_couple == 0.0` and `x_L == x_R`).
#[inline(always)]
#[must_use]
pub fn step_mix_m_vec4<V: KernelVec4>(x: V, cols: &[[f32; 4]; 4]) -> V {
    let x_c = x.flush_recursive_state();
    let c0 = V::load(&cols[0]);
    let c1 = V::load(&cols[1]);
    let c2 = V::load(&cols[2]);
    let c3 = V::load(&cols[3]);
    let p01 = c0.mul_lane::<0>(x_c).fma_lane::<1>(c1, x_c);
    let p23 = c2.mul_lane::<2>(x_c).fma_lane::<3>(c3, x_c);
    p01.add(p23).flush_recursive_state()
}

/// Evaluates stateless `4x4` Atom `M` lane mix + voltage-normalized `ms_couple` stereo coupling
/// across `StereoVec8` (`4L + 4R`, `0 B` state, `0.00 dB` centered mono parity, `0-ULP` parity
/// with [`step_mix_m_vec4`] when `ms_couple == 0.0`; `ref[arch.operators.tri-kernel]`).
#[inline(always)]
#[must_use]
pub fn step_mix_m_stereo8<S: StereoVec8>(x: S, params: &MixMParams) -> S {
    let (x_l, x_r) = x.into_lr();
    let y_l = step_mix_m_vec4(x_l, &params.cols);
    let y_r = step_mix_m_vec4(x_r, &params.cols);
    let c = if params.ms_couple.is_nan() {
        0.0
    } else {
        params.ms_couple.clamp(0.0, MAX_MIX_M_MS_COUPLE)
    };
    if c <= 0.0 {
        return S::from_lr(y_l, y_r);
    }
    let half = S::Half::splat(0.5);
    let cv = S::Half::splat(c);
    let mid = y_l.add(y_r).mul(half);
    let out_l = y_l.fma(cv, mid.sub(y_l)).flush_recursive_state();
    let out_r = y_r.fma(cv, mid.sub(y_r)).flush_recursive_state();
    S::from_lr(out_l, out_r)
}

/// Reverse-mode adjoint sensitivities for one Atom `M` stereo step
/// (`ref[arch.operators.differentiability]`).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct MixMStepAdjoint {
    pub adj_x_l: [f32; 4],
    pub adj_x_r: [f32; 4],
    pub adj_cols: [[f32; 4]; 4],
    pub adj_ms_couple: f32,
}

/// Evaluates exact zero-`FDIV` reverse-mode gradients of [`step_mix_m_stereo8`] w.r.t.
/// `(x_l, x_r, cols, ms_couple)` (`ref[arch.operators.differentiability]`).
#[inline]
#[must_use]
pub fn eval_mix_m_adjoint_stereo8(
    x_l: [f32; 4],
    x_r: [f32; 4],
    adj_out_l: [f32; 4],
    adj_out_r: [f32; 4],
    params: &MixMParams,
) -> MixMStepAdjoint {
    let c_raw = if params.ms_couple.is_nan() {
        0.0
    } else {
        params.ms_couple
    };
    let c_open = (0.0..=MAX_MIX_M_MS_COUPLE).contains(&c_raw);
    let c = c_raw.clamp(0.0, MAX_MIX_M_MS_COUPLE);

    let mut y_l = [0.0_f32; 4];
    let mut y_r = [0.0_f32; 4];
    let mut col = 0_usize;
    while col < 4 {
        let mut row = 0_usize;
        while row < 4 {
            y_l[row] += params.cols[col][row] * x_l[col];
            y_r[row] += params.cols[col][row] * x_r[col];
            row += 1;
        }
        col += 1;
    }

    // out_l = (1 - 0.5*c) * y_l + 0.5*c * y_r
    // out_r = 0.5*c * y_l + (1 - 0.5*c) * y_r
    let half_c = 0.5 * c;
    let diag_c = 1.0 - half_c;
    let mut adj_y_l = [0.0_f32; 4];
    let mut adj_y_r = [0.0_f32; 4];
    let mut adj_ms_couple = 0.0_f32;
    let mut r = 0_usize;
    while r < 4 {
        let mid = 0.5 * (y_l[r] + y_r[r]);
        if c_open {
            adj_ms_couple += adj_out_l[r] * (mid - y_l[r]) + adj_out_r[r] * (mid - y_r[r]);
        }
        adj_y_l[r] = diag_c * adj_out_l[r] + half_c * adj_out_r[r];
        adj_y_r[r] = half_c * adj_out_l[r] + diag_c * adj_out_r[r];
        r += 1;
    }

    let mut adj_x_l = [0.0_f32; 4];
    let mut adj_x_r = [0.0_f32; 4];
    let mut adj_cols = [[0.0_f32; 4]; 4];
    let mut cj = 0_usize;
    while cj < 4 {
        let mut s_l = 0.0_f32;
        let mut s_r = 0.0_f32;
        let mut rj = 0_usize;
        while rj < 4 {
            let m_rc = params.cols[cj][rj];
            s_l += m_rc * adj_y_l[rj];
            s_r += m_rc * adj_y_r[rj];
            adj_cols[cj][rj] = adj_y_l[rj] * x_l[cj] + adj_y_r[rj] * x_r[cj];
            rj += 1;
        }
        adj_x_l[cj] = s_l;
        adj_x_r[cj] = s_r;
        cj += 1;
    }

    MixMStepAdjoint {
        adj_x_l,
        adj_x_r,
        adj_cols,
        adj_ms_couple,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simd::{GpuVec4, InterleavedStereo8};
    use proptest::prelude::*;

    fn mix_m_loss_f64(
        x_l: [f64; 4],
        x_r: [f64; 4],
        cols: [[f64; 4]; 4],
        ms_couple: f64,
        w_l: [f64; 4],
        w_r: [f64; 4],
    ) -> f64 {
        let mut y_l = [0.0_f64; 4];
        let mut y_r = [0.0_f64; 4];
        for c in 0..4 {
            for r in 0..4 {
                y_l[r] += cols[c][r] * x_l[c];
                y_r[r] += cols[c][r] * x_r[c];
            }
        }
        let mut loss = 0.0_f64;
        for r in 0..4 {
            let mid = 0.5 * (y_l[r] + y_r[r]);
            let ol = y_l[r] + ms_couple * (mid - y_l[r]);
            let or = y_r[r] + ms_couple * (mid - y_r[r]);
            loss += w_l[r] * ol + w_r[r] * or;
        }
        loss
    }

    /// verify[arch.operators.tri-kernel]
    /// verify[dsp.router.mid-side-input]
    /// verify[arch.operators.differentiability]
    #[test]
    fn test_mix_m_identity_contractivity_centered_mono_parity_and_fd() {
        let id = MixMParams::default();
        assert_eq!(id, MixMParams::identity());

        // 1. Exact Zero-DC +0.0 and 0-ULP identity.
        let z = step_mix_m_stereo8(InterleavedStereo8::<GpuVec4>::splat(-0.0), &id);
        assert_eq!(z.into_lr().0.to_array().map(f32::to_bits), [0; 4]);
        assert_eq!(z.into_lr().1.to_array().map(f32::to_bits), [0; 4]);

        // 2. Contractive projection guarantees ||M * x||_2 <= ||x||_2.
        let dm = [
            [2.0, -1.5, 0.8, 0.4],
            [1.2, 1.8, -0.9, 0.6],
            [-0.7, 1.1, 2.5, -1.0],
            [0.5, -0.8, 1.3, 1.9],
        ];
        let m_c = MixMParams::from_delta_contractive(dm, 0.65);
        let x_st = InterleavedStereo8::<GpuVec4>::load_lr(
            &[1.5, -2.0, 0.75, -0.5],
            &[-0.8, 1.2, -1.7, 0.9],
        );
        let y_st = step_mix_m_stereo8(x_st, &m_c);
        let norm2_in: f64 = x_st
            .left
            .to_array()
            .iter()
            .chain(x_st.right.to_array().iter())
            .map(|&v| f64::from(v).powi(2))
            .sum();
        let norm2_out: f64 = y_st
            .left
            .to_array()
            .iter()
            .chain(y_st.right.to_array().iter())
            .map(|&v| f64::from(v).powi(2))
            .sum();
        assert!(norm2_out <= norm2_in + 1.0e-5, "{norm2_out} > {norm2_in}");

        // 3. Voltage-normalized centered mono parity (0.00 dB) for any ms_couple,
        //    and 0-ULP mono/stereo parity when ms_couple == 0.0.
        let m_mono_0 = MixMParams::from_delta_contractive(dm, 0.0);
        let x_c = GpuVec4::from_array([0.8, -0.4, 1.2, -0.6]);
        let y_mono = step_mix_m_vec4(x_c, &m_mono_0.cols);
        let y_st0 = step_mix_m_stereo8(InterleavedStereo8::from_lr(x_c, x_c), &m_mono_0);
        assert_eq!(
            y_st0.left.to_array().map(f32::to_bits),
            y_mono.to_array().map(f32::to_bits)
        );
        assert_eq!(
            y_st0.right.to_array().map(f32::to_bits),
            y_mono.to_array().map(f32::to_bits)
        );
        let y_st_coupled = step_mix_m_stereo8(InterleavedStereo8::from_lr(x_c, x_c), &m_c);
        for lane in 0..4 {
            assert!((y_st_coupled.left.to_array()[lane] - y_mono.to_array()[lane]).abs() < 1.0e-6);
            assert!((y_st_coupled.right.to_array()[lane] - y_mono.to_array()[lane]).abs() < 1.0e-6);
        }

        // 4. Central-FD gradient accuracy < 1e-6 across x_l, x_r, cols, and ms_couple.
        let x_l = [0.6_f32, -0.9, 1.1, -0.3];
        let x_r = [-0.4_f32, 0.8, -0.7, 1.2];
        let w_l = [0.5_f32, -0.3, 0.8, -0.2];
        let w_r = [-0.6_f32, 0.4, -0.1, 0.9];
        let adj = eval_mix_m_adjoint_stereo8(x_l, x_r, w_l, w_r, &m_c);
        let eps = 1.0e-6_f64;
        let xl64 = x_l.map(f64::from);
        let xr64 = x_r.map(f64::from);
        let wl64 = w_l.map(f64::from);
        let wr64 = w_r.map(f64::from);
        let cols64 = m_c.cols.map(|col| col.map(f64::from));
        let c64 = f64::from(m_c.ms_couple);

        for i in 0..4 {
            let mut hi = xl64;
            hi[i] += eps;
            let mut lo = xl64;
            lo[i] -= eps;
            let fd = (mix_m_loss_f64(hi, xr64, cols64, c64, wl64, wr64)
                - mix_m_loss_f64(lo, xr64, cols64, c64, wl64, wr64))
                / (2.0 * eps);
            let rel = (f64::from(adj.adj_x_l[i]) - fd).abs() / fd.abs().max(1.0);
            assert!(rel < 1.0e-6, "adj_x_l[{i}] rel={rel}");

            let mut hir = xr64;
            hir[i] += eps;
            let mut lor = xr64;
            lor[i] -= eps;
            let fd_r = (mix_m_loss_f64(xl64, hir, cols64, c64, wl64, wr64)
                - mix_m_loss_f64(xl64, lor, cols64, c64, wl64, wr64))
                / (2.0 * eps);
            let rel_r = (f64::from(adj.adj_x_r[i]) - fd_r).abs() / fd_r.abs().max(1.0);
            assert!(rel_r < 1.0e-6, "adj_x_r[{i}] rel={rel_r}");
        }
        for col in 0..4 {
            for row in 0..4 {
                let mut hi = cols64;
                hi[col][row] += eps;
                let mut lo = cols64;
                lo[col][row] -= eps;
                let fd = (mix_m_loss_f64(xl64, xr64, hi, c64, wl64, wr64)
                    - mix_m_loss_f64(xl64, xr64, lo, c64, wl64, wr64))
                    / (2.0 * eps);
                let rel = (f64::from(adj.adj_cols[col][row]) - fd).abs() / fd.abs().max(1.0);
                assert!(rel < 1.0e-6, "adj_cols[{col}][{row}] rel={rel}");
            }
        }
        let fd_ms = (mix_m_loss_f64(xl64, xr64, cols64, c64 + eps, wl64, wr64)
            - mix_m_loss_f64(xl64, xr64, cols64, c64 - eps, wl64, wr64))
            / (2.0 * eps);
        let rel_ms = (f64::from(adj.adj_ms_couple) - fd_ms).abs() / fd_ms.abs().max(1.0);
        assert!(rel_ms < 1.0e-6, "adj_ms_couple rel={rel_ms}");
    }

    proptest! {
        #[test]
        fn prop_mix_m_contractive_and_finite_on_extremes(
            x_l in prop::array::uniform4(-100.0_f32..100.0_f32),
            x_r in prop::array::uniform4(-100.0_f32..100.0_f32),
            ms_couple in 0.0_f32..=2.0_f32,
        ) {
            let m = MixMParams::from_delta_contractive(
                [
                    [0.3, -0.4, 0.2, 0.1],
                    [0.2, 0.1, -0.3, 0.4],
                    [-0.1, 0.3, 0.2, -0.2],
                    [0.4, -0.1, 0.3, 0.0],
                ],
                ms_couple,
            );
            let out = step_mix_m_stereo8(InterleavedStereo8::<GpuVec4>::load_lr(&x_l, &x_r), &m);
            let n_in: f64 = x_l.iter().chain(x_r.iter()).map(|&v| f64::from(v).powi(2)).sum();
            let n_out: f64 = out.left.to_array().iter().chain(out.right.to_array().iter())
                .map(|&v| f64::from(v).powi(2)).sum();
            prop_assert!(n_out <= n_in + 1.0e-3 * n_in.max(1.0));
        }
    }
}
