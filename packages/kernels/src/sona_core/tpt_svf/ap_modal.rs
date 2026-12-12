//! All-Pass-Chained ZDF `TPT-SVF` orthonormal modal basis (`L_modal`) realizing the exact
//! bilinear continuous-time Kautz basis via unitary all-pass chaining
//! `u_{j+1} = u_j - 2 * k_j * v_{BP,j}` (`ADR-0030`, `ref[dsp.op-m.kautz.tier-allocation]`,
//! `ref[dsp.op-m.kautz.coupled-form]`, `ref[dsp.op-m.recurrence.stereo-simd]`).
//!
//! Strictly `#![no_std]`, `#![forbid(unsafe_code)]`, zero `FDIV`/`FSQRT`/`IDIV`/`libm`, and
//! `spirv-unknown-naga-wgsl`-clean.

use crate::simd::{
    KernelVec4, StereoVec8, canonicalize_zero_f32_bits, f32_to_fp16, fp16_to_f32,
    scalar_rcp_ge1_nr2_f32,
};

use super::{MIN_TPT_G, TptSvfCoeffs4};

/// Minimum passive damping floor for `L_modal` biquads (`0.01`, `ref[dsp.op-m.kautz.radial-gate]`).
pub const L_MODAL_MIN_K: f32 = 0.01;

/// Maximum passive damping ceiling for `L_modal` biquads (`8.0`, `ref[dsp.op-m.kautz.radial-gate]`).
pub const L_MODAL_MAX_K: f32 = 8.0;

/// Number of All-Pass-Chained biquads in one [`ApModalBank8`] (`8` biquads = `320 B` hot L1D).
pub const AP_MODAL_BANK_BIQUADS: usize = 8;

const _: () = assert!(AP_MODAL_BANK_BIQUADS == 8);
const _: () = assert!(L_MODAL_MIN_K > 0.0 && L_MODAL_MAX_K == 8.0);

/// Chains 4 ZDF `TPT-SVF` biquads sequentially via unitary all-pass output
/// `u_{j+1} = u_j - two_k_j * v_{BP,j}` (`1` FMA per biquad), updating `(s1, s2)` and emitting
/// orthogonal `(v_lp, v_bp)` pairs alongside the final all-pass residual `u_out`
/// (`ref[dsp.op-m.kautz.tier-allocation]`).
#[inline(always)]
pub fn step_tpt_svf_ap_chain_vec4<V: KernelVec4>(
    u_in: f32,
    s1: &mut V,
    s2: &mut V,
    coeffs: &TptSvfCoeffs4<V>,
) -> (V, V, f32) {
    let mut s1_a = s1.to_array();
    let mut s2_a = s2.to_array();
    let a1_a = coeffs.a1.to_array();
    let a2_a = coeffs.a2.to_array();
    let a3_a = coeffs.a3.to_array();
    let two_k_a = coeffs.two_k.to_array();

    let mut lp = [0.0_f32; 4];
    let mut bp = [0.0_f32; 4];
    let mut u = canonicalize_zero_f32_bits(u_in);

    let mut j = 0_usize;
    while j < 4 {
        let v3 = u - s2_a[j];
        let v1 = a1_a[j] * s1_a[j] + a2_a[j] * v3;
        let v2 = s2_a[j] + a2_a[j] * s1_a[j] + a3_a[j] * v3;
        s1_a[j] = canonicalize_zero_f32_bits((v1 + v1) - s1_a[j]);
        s2_a[j] = canonicalize_zero_f32_bits((v2 + v2) - s2_a[j]);
        lp[j] = canonicalize_zero_f32_bits(v2);
        bp[j] = canonicalize_zero_f32_bits(v1);
        u = canonicalize_zero_f32_bits(u - two_k_a[j] * v1);
        j += 1;
    }

    *s1 = V::from_array(s1_a);
    *s2 = V::from_array(s2_a);
    (V::from_array(lp), V::from_array(bp), u)
}

/// Chains 4 stereo (`L + R`) ZDF `TPT-SVF` biquads via unitary all-pass output
/// `u_{j+1} = u_j - two_k_j * v_{BP,j}` using shared `coeffs`, guaranteeing `0-ULP` parity
/// against [`step_tpt_svf_ap_chain_vec4`] (`ref[dsp.op-m.recurrence.stereo-simd]`).
#[inline(always)]
pub fn step_tpt_svf_ap_chain_stereo8<S: StereoVec8>(
    u_in: [f32; 2],
    s1: &mut S,
    s2: &mut S,
    coeffs: &TptSvfCoeffs4<S::Half>,
) -> (S, S, [f32; 2]) {
    let (mut s1_l, mut s1_r) = s1.into_lr();
    let (mut s2_l, mut s2_r) = s2.into_lr();
    let (lp_l, bp_l, u_out_l) = step_tpt_svf_ap_chain_vec4(u_in[0], &mut s1_l, &mut s2_l, coeffs);
    let (lp_r, bp_r, u_out_r) = step_tpt_svf_ap_chain_vec4(u_in[1], &mut s1_r, &mut s2_r, coeffs);
    *s1 = S::from_lr(s1_l, s1_r);
    *s2 = S::from_lr(s2_l, s2_r);
    (
        S::from_lr(lp_l, lp_r),
        S::from_lr(bp_l, bp_r),
        [u_out_l, u_out_r],
    )
}

/// Zero-allocation `320 B` (`align(4)`) `8`-biquad stereo All-Pass-Chained `L_modal` bank
/// (`128 B` stereo state + `128 B` precomputed coefficients + `64 B` `fp16` L/R `(LP, BP)`
/// readout weights; `ref[dsp.op-m.kautz.tier-allocation]`, `ref[arch.tiers.state-ram]`).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ApModalBank8 {
    /// Left integrator `s1` state across 8 chained biquads (`32 B`).
    pub s1_l: [f32; AP_MODAL_BANK_BIQUADS],
    /// Left integrator `s2` state across 8 chained biquads (`32 B`).
    pub s2_l: [f32; AP_MODAL_BANK_BIQUADS],
    /// Right integrator `s1` state across 8 chained biquads (`32 B`).
    pub s1_r: [f32; AP_MODAL_BANK_BIQUADS],
    /// Right integrator `s2` state across 8 chained biquads (`32 B`).
    pub s2_r: [f32; AP_MODAL_BANK_BIQUADS],
    /// Precomputed `a1 = 1 / (1 + g * (g + k))` (`32 B`).
    pub a1: [f32; AP_MODAL_BANK_BIQUADS],
    /// Precomputed `a2 = g * a1` (`32 B`).
    pub a2: [f32; AP_MODAL_BANK_BIQUADS],
    /// Precomputed `a3 = g * a2` (`32 B`).
    pub a3: [f32; AP_MODAL_BANK_BIQUADS],
    /// Precomputed `2 * k` for unitary all-pass chaining (`32 B`).
    pub two_k: [f32; AP_MODAL_BANK_BIQUADS],
    /// Left `LP` tap readout weights encoded as IEEE-754 `fp16` (`16 B`).
    pub w_lp_l_fp16: [u16; AP_MODAL_BANK_BIQUADS],
    /// Left `BP` tap readout weights encoded as IEEE-754 `fp16` (`16 B`).
    pub w_bp_l_fp16: [u16; AP_MODAL_BANK_BIQUADS],
    /// Right `LP` tap readout weights encoded as IEEE-754 `fp16` (`16 B`).
    pub w_lp_r_fp16: [u16; AP_MODAL_BANK_BIQUADS],
    /// Right `BP` tap readout weights encoded as IEEE-754 `fp16` (`16 B`).
    pub w_bp_r_fp16: [u16; AP_MODAL_BANK_BIQUADS],
}

const _: () = assert!(core::mem::size_of::<ApModalBank8>() == 320);
const _: () = assert!(core::mem::align_of::<ApModalBank8>() == 4);

impl Default for ApModalBank8 {
    #[inline(always)]
    fn default() -> Self {
        Self::new()
    }
}

impl ApModalBank8 {
    /// Creates an idle zero-initialized [`ApModalBank8`] at canonical `+0.0` equilibrium.
    #[inline(always)]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            s1_l: [0.0; AP_MODAL_BANK_BIQUADS],
            s2_l: [0.0; AP_MODAL_BANK_BIQUADS],
            s1_r: [0.0; AP_MODAL_BANK_BIQUADS],
            s2_r: [0.0; AP_MODAL_BANK_BIQUADS],
            a1: [1.0; AP_MODAL_BANK_BIQUADS],
            a2: [0.0; AP_MODAL_BANK_BIQUADS],
            a3: [0.0; AP_MODAL_BANK_BIQUADS],
            two_k: [0.0; AP_MODAL_BANK_BIQUADS],
            w_lp_l_fp16: [0; AP_MODAL_BANK_BIQUADS],
            w_bp_l_fp16: [0; AP_MODAL_BANK_BIQUADS],
            w_lp_r_fp16: [0; AP_MODAL_BANK_BIQUADS],
            w_bp_r_fp16: [0; AP_MODAL_BANK_BIQUADS],
        }
    }

    /// Resets recursive stereo integrator states `(s1, s2)` to canonical `+0.0`.
    #[inline(always)]
    pub fn reset_state(&mut self) {
        self.s1_l = [0.0; AP_MODAL_BANK_BIQUADS];
        self.s2_l = [0.0; AP_MODAL_BANK_BIQUADS];
        self.s1_r = [0.0; AP_MODAL_BANK_BIQUADS];
        self.s2_r = [0.0; AP_MODAL_BANK_BIQUADS];
    }

    /// Hydrates precomputed `0-FDIV` `TPT-SVF` coefficients from `(g[8], k[8])` and encodes
    /// stereo `(LP, BP)` readout weights into `fp16`.
    #[inline]
    pub fn set_params(
        &mut self,
        g: [f32; AP_MODAL_BANK_BIQUADS],
        k: [f32; AP_MODAL_BANK_BIQUADS],
        w_lp_l: [f32; AP_MODAL_BANK_BIQUADS],
        w_bp_l: [f32; AP_MODAL_BANK_BIQUADS],
        w_lp_r: [f32; AP_MODAL_BANK_BIQUADS],
        w_bp_r: [f32; AP_MODAL_BANK_BIQUADS],
    ) {
        let mut j = 0_usize;
        while j < AP_MODAL_BANK_BIQUADS {
            let g_c = if g[j].is_nan() {
                MIN_TPT_G
            } else {
                g[j].clamp(MIN_TPT_G, 64.0)
            };
            let k_c = if k[j].is_nan() {
                L_MODAL_MIN_K
            } else {
                k[j].clamp(L_MODAL_MIN_K, L_MODAL_MAX_K)
            };
            let a1 = scalar_rcp_ge1_nr2_f32(1.0 + g_c * (g_c + k_c));
            let a2 = g_c * a1;
            let a3 = g_c * a2;
            self.a1[j] = a1;
            self.a2[j] = a2;
            self.a3[j] = a3;
            self.two_k[j] = k_c + k_c;
            self.w_lp_l_fp16[j] = f32_to_fp16(w_lp_l[j]);
            self.w_bp_l_fp16[j] = f32_to_fp16(w_bp_l[j]);
            self.w_lp_r_fp16[j] = f32_to_fp16(w_lp_r[j]);
            self.w_bp_r_fp16[j] = f32_to_fp16(w_bp_r[j]);
            j += 1;
        }
    }

    /// Steps all 8 chained biquads on stereo `[u_L, u_R]` and accumulates weighted `(LP, BP)`
    /// modal outputs `[y_L, y_R]` alongside the final unitary all-pass output `[ap_L, ap_R]`.
    #[inline]
    pub fn step_stereo(&mut self, u_in: [f32; 2]) -> ([f32; 2], [f32; 2]) {
        let mut u_l = canonicalize_zero_f32_bits(u_in[0]);
        let mut u_r = canonicalize_zero_f32_bits(u_in[1]);
        let mut acc_l = 0.0_f32;
        let mut acc_r = 0.0_f32;
        let mut j = 0_usize;
        while j < AP_MODAL_BANK_BIQUADS {
            let a1 = self.a1[j];
            let a2 = self.a2[j];
            let a3 = self.a3[j];
            let two_k = self.two_k[j];

            let v3_l = u_l - self.s2_l[j];
            let v1_l = a1 * self.s1_l[j] + a2 * v3_l;
            let v2_l = self.s2_l[j] + a2 * self.s1_l[j] + a3 * v3_l;
            self.s1_l[j] = canonicalize_zero_f32_bits((v1_l + v1_l) - self.s1_l[j]);
            self.s2_l[j] = canonicalize_zero_f32_bits((v2_l + v2_l) - self.s2_l[j]);
            u_l = canonicalize_zero_f32_bits(u_l - two_k * v1_l);
            acc_l +=
                fp16_to_f32(self.w_lp_l_fp16[j]) * v2_l + fp16_to_f32(self.w_bp_l_fp16[j]) * v1_l;

            let v3_r = u_r - self.s2_r[j];
            let v1_r = a1 * self.s1_r[j] + a2 * v3_r;
            let v2_r = self.s2_r[j] + a2 * self.s1_r[j] + a3 * v3_r;
            self.s1_r[j] = canonicalize_zero_f32_bits((v1_r + v1_r) - self.s1_r[j]);
            self.s2_r[j] = canonicalize_zero_f32_bits((v2_r + v2_r) - self.s2_r[j]);
            u_r = canonicalize_zero_f32_bits(u_r - two_k * v1_r);
            acc_r +=
                fp16_to_f32(self.w_lp_r_fp16[j]) * v2_r + fp16_to_f32(self.w_bp_r_fp16[j]) * v1_r;
            j += 1;
        }
        (
            [
                canonicalize_zero_f32_bits(acc_l),
                canonicalize_zero_f32_bits(acc_r),
            ],
            [u_l, u_r],
        )
    }

    /// Steps the Left channel of all 8 chained biquads (`0-ULP` bit-identical to `step_stereo`
    /// Left half for `1 -> 1` mono execution).
    #[inline]
    pub fn step_mono(&mut self, u_in: f32) -> (f32, f32) {
        let mut u = canonicalize_zero_f32_bits(u_in);
        let mut acc = 0.0_f32;
        let mut j = 0_usize;
        while j < AP_MODAL_BANK_BIQUADS {
            let a1 = self.a1[j];
            let a2 = self.a2[j];
            let a3 = self.a3[j];
            let two_k = self.two_k[j];

            let v3 = u - self.s2_l[j];
            let v1 = a1 * self.s1_l[j] + a2 * v3;
            let v2 = self.s2_l[j] + a2 * self.s1_l[j] + a3 * v3;
            self.s1_l[j] = canonicalize_zero_f32_bits((v1 + v1) - self.s1_l[j]);
            self.s2_l[j] = canonicalize_zero_f32_bits((v2 + v2) - self.s2_l[j]);
            u = canonicalize_zero_f32_bits(u - two_k * v1);
            acc += fp16_to_f32(self.w_lp_l_fp16[j]) * v2 + fp16_to_f32(self.w_bp_l_fp16[j]) * v1;
            j += 1;
        }
        (canonicalize_zero_f32_bits(acc), u)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simd::{GpuVec4, InterleavedStereo8};
    use crate::sona_core::tpt_svf::prewarp_tan_pi_f_over_fs_f32;
    use proptest::prelude::*;

    fn jacobi_eigenvalues_16(mut a: [[f64; 16]; 16]) -> [f64; 16] {
        for _ in 0..256 {
            let mut p = 0;
            let mut q = 1;
            let mut max_off = 0.0_f64;
            for (i, row) in a.iter().enumerate() {
                for (j, &val) in row.iter().enumerate().skip(i + 1) {
                    if val.abs() > max_off {
                        max_off = val.abs();
                        p = i;
                        q = j;
                    }
                }
            }
            if max_off < 1.0e-12 {
                break;
            }
            let theta = if (a[p][p] - a[q][q]).abs() < 1.0e-15 {
                core::f64::consts::FRAC_PI_4
            } else {
                0.5 * (2.0 * a[p][q]).atan2(a[q][q] - a[p][p])
            };
            let (s, c) = theta.sin_cos();
            for i in 0..16 {
                if i != p && i != q {
                    let aip = a[i][p];
                    let aiq = a[i][q];
                    a[i][p] = c * aip - s * aiq;
                    a[p][i] = a[i][p];
                    a[i][q] = s * aip + c * aiq;
                    a[q][i] = a[i][q];
                }
            }
            let app = a[p][p];
            let aqq = a[q][q];
            let apq = a[p][q];
            a[p][p] = c * c * app - 2.0 * s * c * apq + s * s * aqq;
            a[q][q] = s * s * app + 2.0 * s * c * apq + c * c * aqq;
            a[p][q] = 0.0;
            a[q][p] = 0.0;
        }
        let mut eigs = [0.0_f64; 16];
        for i in 0..16 {
            eigs[i] = a[i][i];
        }
        eigs.sort_by(f64::total_cmp);
        eigs
    }

    /// verify[dsp.op-m.kautz.tier-allocation]
    /// verify[dsp.op-m.kautz.coupled-form]
    /// verify[dsp.op-m.kautz.radial-gate]
    /// verify[dsp.op-m.kautz.dual-state]
    /// verify[dsp.op-m.kautz.sweep-contraction]
    #[test]
    fn test_ap_chained_l_modal_orthogonality_gram_conditioning_44k1_to_384k() {
        let rates_hz = [44_100.0_f64, 48_000.0, 96_000.0, 192_000.0, 384_000.0];
        let k_vals = [0.25_f32, 0.40, 0.55, 0.25, 0.40, 0.55, 0.25, 0.40];

        for &fs in &rates_hz {
            let f_lo = 80.0_f64;
            let f_hi = 12_000.0_f64.min(0.42 * fs);
            let mut g_all = [0.0_f32; 8];
            for (j, dst) in g_all.iter_mut().enumerate() {
                let fc = f_lo * (f_hi / f_lo).powf((j as f64) / 7.0);
                *dst = prewarp_tan_pi_f_over_fs_f32((fc / fs) as f32);
            }
            let c0 = TptSvfCoeffs4::from_gk(
                GpuVec4::from_array([g_all[0], g_all[1], g_all[2], g_all[3]]),
                GpuVec4::from_array([k_vals[0], k_vals[1], k_vals[2], k_vals[3]]),
            );
            let c1 = TptSvfCoeffs4::from_gk(
                GpuVec4::from_array([g_all[4], g_all[5], g_all[6], g_all[7]]),
                GpuVec4::from_array([k_vals[4], k_vals[5], k_vals[6], k_vals[7]]),
            );

            let mut s1_0 = GpuVec4::zero();
            let mut s2_0 = GpuVec4::zero();
            let mut s1_1 = GpuVec4::zero();
            let mut s2_1 = GpuVec4::zero();

            // 160 ms impulse captures full decay across 44.1..384 kHz.
            let n_samp = (0.16 * fs) as usize;
            let mut gram = [[0.0_f64; 16]; 16];
            let mut ap_energy = 0.0_f64;
            for n in 0..n_samp {
                let u0 = if n == 0 { 1.0_f32 } else { 0.0_f32 };
                let (lp0, bp0, u1) = step_tpt_svf_ap_chain_vec4(u0, &mut s1_0, &mut s2_0, &c0);
                let (lp1, bp1, u2) = step_tpt_svf_ap_chain_vec4(u1, &mut s1_1, &mut s2_1, &c1);
                ap_energy += f64::from(u2) * f64::from(u2);

                let lp0_a = lp0.to_array();
                let bp0_a = bp0.to_array();
                let lp1_a = lp1.to_array();
                let bp1_a = bp1.to_array();
                let mut phi = [0.0_f64; 16];
                for j in 0..4 {
                    phi[2 * j] = f64::from(lp0_a[j]);
                    phi[2 * j + 1] = f64::from(bp0_a[j]);
                    phi[8 + 2 * j] = f64::from(lp1_a[j]);
                    phi[8 + 2 * j + 1] = f64::from(bp1_a[j]);
                }
                for r in 0..16 {
                    let pr = phi[r];
                    for c in r..16 {
                        gram[r][c] += pr * phi[c];
                    }
                }
            }
            // Unitary all-pass chain preserves unit impulse energy.
            assert!(
                (ap_energy - 1.0).abs() < 2.0e-3,
                "AP chain energy={ap_energy} at fs={fs}"
            );

            // Column-normalized Gram matrix & same-biquad LP/BP orthogonality.
            let mut diag_inv = [0.0_f64; 16];
            for i in 0..16 {
                assert!(gram[i][i] > 0.0);
                diag_inv[i] = 1.0 / gram[i][i].sqrt();
            }
            let mut norm_g = [[0.0_f64; 16]; 16];
            for r in 0..16 {
                for c in r..16 {
                    let val = gram[r][c] * diag_inv[r] * diag_inv[c];
                    norm_g[r][c] = val;
                    norm_g[c][r] = val;
                }
            }
            for j in 0..8 {
                assert!(
                    norm_g[2 * j][2 * j + 1].abs() < 5.0e-5,
                    "LP/BP non-orthogonal biquad={j} fs={fs}: {}",
                    norm_g[2 * j][2 * j + 1]
                );
            }
            let eigs = jacobi_eigenvalues_16(norm_g);
            let cond = eigs[15] / eigs[0];
            assert!(
                eigs[0] > 0.5 && cond < 2.5,
                "ill-conditioned L_modal Gram at fs={fs}: min_eig={}, max_eig={}, cond={cond}",
                eigs[0],
                eigs[15]
            );
        }
    }

    /// verify[dsp.op-m.recurrence.stereo-simd]
    /// verify[arch.tiers.state-ram]
    #[test]
    fn test_ap_modal_bank8_size_zero_dc_and_0ulp_parity() {
        assert_eq!(core::mem::size_of::<ApModalBank8>(), 320);

        let mut bank_st = ApModalBank8::default();
        let mut bank_mo = ApModalBank8::new();
        let g = [0.02, 0.05, 0.1, 0.2, 0.35, 0.6, 1.0, 1.8];
        let k = [0.3, 0.4, 0.5, 0.35, 0.45, 0.55, 0.4, 0.6];
        let w_lp = [0.25, -0.15, 0.2, -0.1, 0.15, -0.05, 0.1, -0.08];
        let w_bp = [-0.1, 0.2, -0.15, 0.25, -0.08, 0.12, -0.05, 0.1];
        bank_st.set_params(g, k, w_lp, w_bp, w_lp, w_bp);
        bank_mo.set_params(g, k, w_lp, w_bp, w_lp, w_bp);

        // Zero-DC canonical +0.0 across -0.0 and non-finite inputs.
        for &dirty in &[-0.0_f32, f32::NAN, f32::INFINITY] {
            let (y_st, ap_st) = bank_st.step_stereo([dirty, dirty]);
            assert_eq!(y_st.map(f32::to_bits), [0, 0]);
            assert_eq!(ap_st.map(f32::to_bits), [0, 0]);
        }
        bank_st.reset_state();
        bank_mo.reset_state();

        for n in 0..32 {
            let x = if n == 0 {
                1.0
            } else {
                0.25 * ((n as f32) * 0.4).sin()
            };
            let (y_st, ap_st) = bank_st.step_stereo([x, x]);
            let (y_mo, ap_mo) = bank_mo.step_mono(x);
            assert_eq!(y_st[0].to_bits(), y_st[1].to_bits());
            assert_eq!(y_st[0].to_bits(), y_mo.to_bits());
            assert_eq!(ap_st[0].to_bits(), ap_mo.to_bits());
        }
    }

    proptest! {
        #[test]
        fn prop_ap_chain_stereo8_matches_vec4_0ulp(
            u_l in -100.0_f32..100.0_f32,
            u_r in -100.0_f32..100.0_f32,
        ) {
            let coeffs = TptSvfCoeffs4::from_gk(
                GpuVec4::from_array([0.05, 0.2, 0.6, 1.4]),
                GpuVec4::from_array([0.2, 0.5, 0.8, 1.2]),
            );
            let mut s1_l = GpuVec4::zero();
            let mut s2_l = GpuVec4::zero();
            let mut s1_r = GpuVec4::zero();
            let mut s2_r = GpuVec4::zero();
            let mut s1_st = InterleavedStereo8::<GpuVec4>::zero();
            let mut s2_st = InterleavedStereo8::<GpuVec4>::zero();
            for step in 0..8 {
                let scale = if step == 0 { 1.0 } else { 0.5 };
                let (lp_l, bp_l, out_l) =
                    step_tpt_svf_ap_chain_vec4(u_l * scale, &mut s1_l, &mut s2_l, &coeffs);
                let (lp_r, bp_r, out_r) =
                    step_tpt_svf_ap_chain_vec4(u_r * scale, &mut s1_r, &mut s2_r, &coeffs);
                let (lp_st, bp_st, out_st) = step_tpt_svf_ap_chain_stereo8(
                    [u_l * scale, u_r * scale],
                    &mut s1_st,
                    &mut s2_st,
                    &coeffs,
                );
                prop_assert_eq!(lp_st.into_lr().0.to_array().map(f32::to_bits), lp_l.to_array().map(f32::to_bits));
                prop_assert_eq!(lp_st.into_lr().1.to_array().map(f32::to_bits), lp_r.to_array().map(f32::to_bits));
                prop_assert_eq!(bp_st.into_lr().0.to_array().map(f32::to_bits), bp_l.to_array().map(f32::to_bits));
                prop_assert_eq!(bp_st.into_lr().1.to_array().map(f32::to_bits), bp_r.to_array().map(f32::to_bits));
                prop_assert_eq!(out_st[0].to_bits(), out_l.to_bits());
                prop_assert_eq!(out_st[1].to_bits(), out_r.to_bits());
            }
        }
    }
}
