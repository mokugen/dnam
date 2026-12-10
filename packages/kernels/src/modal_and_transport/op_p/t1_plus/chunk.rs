//! Dual-stream 4-wide SIMD 8-subsample batch stepping for [`T1PlusKernel`] (`0-ULP` bit-identical
//! to 8 sequential [`T1PlusKernel::step_stereo_preclamped`] calls, `#![no_std]`,
//! `#![forbid(unsafe_code)]`, `0 FDIV`/`0 FSQRT`/`0 libm`).

use crate::simd::{
    KernelVec4, canonicalize_zero_f32_bits, const_abs_f32, scrub_and_flush_f32_bits,
};

use super::super::dc_and_tracker::tracker_crosses_branch_cut_f32;
use super::{
    T1_PLUS_HALF_ANGLE_EPS, T1_PLUS_SILENCE_R2, T1PlusKernel, T1PlusParams,
    eval_t1_plus_soft_square_f32,
};

/// Dual-stream 4-wide strictly unfused 3-step Newton `rsqrt` (`1.5 - half_d * (y * y)`) matching
/// `rsqrt_pos_nr3_f32` at `0-ULP` across every SIMD backend (never uses fused `fms`).
#[inline(always)]
fn rsqrt_pos_unfused_pair_nr3<V: KernelVec4>(a: V, b: V) -> (V, V) {
    let eps = V::splat(T1_PLUS_HALF_ANGLE_EPS);
    let half = V::splat(0.5);
    let three_halves = V::splat(1.5);
    let da = a.max(eps);
    let db = b.max(eps);
    let ha = da.mul(half);
    let hb = db.mul(half);
    let mut ya = da.rsqrt_pos_seed_bits();
    let mut yb = db.rsqrt_pos_seed_bits();
    ya = ya.mul(three_halves.sub(ha.mul(ya.mul(ya))));
    yb = yb.mul(three_halves.sub(hb.mul(yb.mul(yb))));
    ya = ya.mul(three_halves.sub(ha.mul(ya.mul(ya))));
    yb = yb.mul(three_halves.sub(hb.mul(yb.mul(yb))));
    (
        ya.mul(three_halves.sub(ha.mul(ya.mul(ya)))),
        yb.mul(three_halves.sub(hb.mul(yb.mul(yb)))),
    )
}

impl T1PlusKernel {
    /// Executes `8` consecutive `2x` subsamples using dual-stream 4-wide SIMD for all three
    /// sheet-independent `rsqrt` stages (`inv_r`, `rho_half1`, `rho_half2`), preserving `0-ULP`
    /// bit-exactness with 8 sequential calls to [`Self::step_stereo_preclamped`].
    #[inline(always)]
    pub fn step_chunk_sub8<V: KernelVec4>(
        &mut self,
        iq_8: &[[f32; 4]; 8],
        params: &T1PlusParams,
    ) -> [[f32; 8]; 8] {
        let p_trk = params.pole_trk;
        let p_env = params.pole_env_dc;
        let p_sub = params.pole_sub;
        let alpha_oct = params.alpha_oct;
        let beta_oc2 = params.beta_oc2;
        let stereo_mix = params.stereo_mix;
        let sub_band_mix = params.sub_band_mix;
        let g_trk = 1.0 - p_trk;
        let g_sub = 1.0 - p_sub;
        let g_env = 1.0 - p_env;

        let mut ti = [0.0_f32; 8];
        let mut tq = [0.0_f32; 8];
        let mut octavia = [0.0_f32; 8];
        let mut feat7 = [0.0_f32; 8];
        let mut r2_arr = [0.0_f32; 8];
        let mut valid = [false; 8];
        let mut any_valid = false;

        // Pass 1: exact scalar 1-pole LPF recurrences.
        for s in 0..8 {
            let il = scrub_and_flush_f32_bits(iq_8[s][0]);
            let ql = scrub_and_flush_f32_bits(iq_8[s][1]);
            let ir = scrub_and_flush_f32_bits(iq_8[s][2]);
            let qr = scrub_and_flush_f32_bits(iq_8[s][3]);

            let i_mid = 0.5 * (il + ir);
            let q_mid = 0.5 * (ql + qr);
            let i_diff = 0.5 * (il - ir);

            self.trk_lpf_i = canonicalize_zero_f32_bits(p_trk * self.trk_lpf_i + g_trk * i_mid);
            self.trk_lpf_q = canonicalize_zero_f32_bits(p_trk * self.trk_lpf_q + g_trk * q_mid);
            self.stereo_diff_lpf =
                canonicalize_zero_f32_bits(p_trk * self.stereo_diff_lpf + g_trk * i_diff);

            self.sub_lpf_i = canonicalize_zero_f32_bits(p_sub * self.sub_lpf_i + g_sub * i_mid);
            self.sub_lpf_q = canonicalize_zero_f32_bits(p_sub * self.sub_lpf_q + g_sub * q_mid);

            let abs_x_trk = const_abs_f32(self.trk_lpf_i);
            self.env_dc = canonicalize_zero_f32_bits(p_env * self.env_dc + g_env * abs_x_trk);
            let abs_x_sub = const_abs_f32(self.sub_lpf_i);
            self.sub_env_dc =
                canonicalize_zero_f32_bits(p_env * self.sub_env_dc + g_env * abs_x_sub);

            octavia[s] = alpha_oct * (abs_x_trk - self.env_dc);
            feat7[s] = canonicalize_zero_f32_bits(
                stereo_mix * self.stereo_diff_lpf + sub_band_mix * (abs_x_sub - self.sub_env_dc),
            );
            ti[s] = self.trk_lpf_i;
            tq[s] = self.trk_lpf_q;
            let r2 = self.trk_lpf_i * self.trk_lpf_i + self.trk_lpf_q * self.trk_lpf_q;
            r2_arr[s] = r2;
            let is_valid = r2.is_finite() && r2 >= T1_PLUS_SILENCE_R2;
            valid[s] = is_valid;
            any_valid |= is_valid;
        }

        let mut out = [[0.0_f32; 8]; 8];
        if !any_valid {
            self.prev_valid = 0;
            for s in 0..8 {
                out[s][6] = canonicalize_zero_f32_bits(octavia[s]);
                out[s][7] = feat7[s];
            }
            return out;
        }

        // Pass 2: dual-stream 4-wide SIMD for all sheet-independent `rsqrt` & half-angle math.
        let r2_safe: [f32; 8] = core::array::from_fn(|s| if valid[s] { r2_arr[s] } else { 1.0 });
        let zero = V::zero();
        let one = V::splat(1.0);
        let neg_one = V::splat(-1.0);
        let half = V::splat(0.5);
        let two = V::splat(2.0);
        let eps = V::splat(T1_PLUS_HALF_ANGLE_EPS);

        let r2_lo = V::load(&[r2_safe[0], r2_safe[1], r2_safe[2], r2_safe[3]]);
        let r2_hi = V::load(&[r2_safe[4], r2_safe[5], r2_safe[6], r2_safe[7]]);
        let ti_lo = V::load(&[ti[0], ti[1], ti[2], ti[3]]);
        let ti_hi = V::load(&[ti[4], ti[5], ti[6], ti[7]]);
        let tq_lo = V::load(&[tq[0], tq[1], tq[2], tq[3]]);
        let tq_hi = V::load(&[tq[4], tq[5], tq[6], tq[7]]);

        let (inv_r_lo, inv_r_hi) = rsqrt_pos_unfused_pair_nr3(r2_lo, r2_hi);
        let u_re_lo = ti_lo.mul(inv_r_lo).clamp(neg_one, one);
        let u_re_hi = ti_hi.mul(inv_r_hi).clamp(neg_one, one);
        let u_im_lo = tq_lo.mul(inv_r_lo).clamp(neg_one, one);
        let u_im_hi = tq_hi.mul(inv_r_hi).clamp(neg_one, one);
        let env_lo = r2_lo.mul(inv_r_lo).flush_subnormal();
        let env_hi = r2_hi.mul(inv_r_hi).flush_subnormal();

        let h1_lo = half.mul(one.add(u_re_lo.abs())).max(eps);
        let h1_hi = half.mul(one.add(u_re_hi.abs())).max(eps);
        let (rho1_lo, rho1_hi) = rsqrt_pos_unfused_pair_nr3(h1_lo, h1_hi);
        let vmaj1_lo = h1_lo.mul(rho1_lo).clamp(zero, one);
        let vmaj1_hi = h1_hi.mul(rho1_hi).clamp(zero, one);
        let vmin1_lo = u_im_lo.abs().mul(half.mul(rho1_lo)).clamp(zero, one);
        let vmin1_hi = u_im_hi.abs().mul(half.mul(rho1_hi)).clamp(zero, one);

        let c1_lo = V::select_le(zero, u_re_lo, vmaj1_lo, vmin1_lo);
        let c1_hi = V::select_le(zero, u_re_hi, vmaj1_hi, vmin1_hi);
        let abs_s1_lo = V::select_le(zero, u_re_lo, vmin1_lo, vmaj1_lo);
        let abs_s1_hi = V::select_le(zero, u_re_hi, vmin1_hi, vmaj1_hi);
        let s1_lo = V::select_le(zero, u_im_lo, one, neg_one).mul(abs_s1_lo);
        let s1_hi = V::select_le(zero, u_im_hi, one, neg_one).mul(abs_s1_hi);

        let h2_lo = half.mul(one.add(c1_lo.abs())).max(eps);
        let h2_hi = half.mul(one.add(c1_hi.abs())).max(eps);
        let (rho2_lo, rho2_hi) = rsqrt_pos_unfused_pair_nr3(h2_lo, h2_hi);
        let vmaj2_lo = h2_lo.mul(rho2_lo).clamp(zero, one);
        let vmaj2_hi = h2_hi.mul(rho2_hi).clamp(zero, one);
        let vmin2_lo = s1_lo.abs().mul(half.mul(rho2_lo)).clamp(zero, one);
        let vmin2_hi = s1_hi.abs().mul(half.mul(rho2_hi)).clamp(zero, one);

        let d_re_lo = u_re_lo.mul(u_re_lo).sub(u_im_lo.mul(u_im_lo));
        let d_re_hi = u_re_hi.mul(u_re_hi).sub(u_im_hi.mul(u_im_hi));
        let d_im_lo = two.mul(u_re_lo).mul(u_im_lo);
        let d_im_hi = two.mul(u_re_hi).mul(u_im_hi);

        let u_re = [u_re_lo.to_array(), u_re_hi.to_array()];
        let u_im = [u_im_lo.to_array(), u_im_hi.to_array()];
        let env = [env_lo.to_array(), env_hi.to_array()];
        let c1 = [c1_lo.to_array(), c1_hi.to_array()];
        let s1 = [s1_lo.to_array(), s1_hi.to_array()];
        let vmaj2 = [vmaj2_lo.to_array(), vmaj2_hi.to_array()];
        let vmin2 = [vmin2_lo.to_array(), vmin2_hi.to_array()];
        let d_re = [d_re_lo.to_array(), d_re_hi.to_array()];
        let d_im = [d_im_lo.to_array(), d_im_hi.to_array()];

        // Pass 3: sequential branch-cut sheet toggle & output packing.
        for s in 0..8 {
            if !valid[s] {
                self.prev_valid = 0;
                out[s][6] = canonicalize_zero_f32_bits(octavia[s]);
                out[s][7] = feat7[s];
                continue;
            }
            let (blk, lane) = (s >> 2, s & 3);
            let ur = u_re[blk][lane];
            let ui = u_im[blk][lane];
            let eg = env[blk][lane];

            if self.prev_valid != 0
                && tracker_crosses_branch_cut_f32(self.prev_u_re, self.prev_u_im, ur, ui)
            {
                self.sheet = -self.sheet;
            }
            let sub1_cos = self.sheet * c1[blk][lane];
            let sub1_sin = self.sheet * s1[blk][lane];

            if self.prev_valid != 0
                && tracker_crosses_branch_cut_f32(
                    self.prev_w1_re,
                    self.prev_w1_im,
                    sub1_cos,
                    sub1_sin,
                )
            {
                self.sheet2 = -self.sheet2;
            }
            let (c2, abs_s2) = if sub1_cos >= 0.0 {
                (vmaj2[blk][lane], vmin2[blk][lane])
            } else {
                (vmin2[blk][lane], vmaj2[blk][lane])
            };
            let sigma2 = if sub1_sin >= 0.0 { 1.0_f32 } else { -1.0_f32 };
            let sub2_cos = self.sheet2 * c2;
            let sub2_sin = self.sheet2 * (sigma2 * abs_s2);

            self.prev_u_re = ur;
            self.prev_u_im = ui;
            self.prev_w1_re = sub1_cos;
            self.prev_w1_im = sub1_sin;
            self.prev_valid = 1;

            let soft_sq = eg * eval_t1_plus_soft_square_f32(sub1_sin);
            out[s] = [
                canonicalize_zero_f32_bits(sub1_cos * eg),
                canonicalize_zero_f32_bits(sub1_sin * eg),
                canonicalize_zero_f32_bits(sub2_cos * eg),
                canonicalize_zero_f32_bits(sub2_sin * eg),
                canonicalize_zero_f32_bits(eg * d_re[blk][lane]),
                canonicalize_zero_f32_bits(eg * d_im[blk][lane]),
                canonicalize_zero_f32_bits(octavia[s] + beta_oc2 * soft_sq),
                feat7[s],
            ];
        }

        out
    }
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;
    use crate::simd::GpuVec4;

    fn assert_t1_chunk_0ulp(iq_8: &[[f32; 4]; 8], params: &T1PlusParams, init: T1PlusKernel) {
        let clamped = params.clamped();
        let mut k_seq = init;
        let mut seq_out = [[0.0_f32; 8]; 8];
        for s in 0..8 {
            seq_out[s] = k_seq
                .step_stereo_preclamped(iq_8[s][0], iq_8[s][1], iq_8[s][2], iq_8[s][3], &clamped);
        }
        let mut k_simd = init;
        let simd_out = k_simd.step_chunk_sub8::<GpuVec4>(iq_8, &clamped);
        assert_eq!(k_simd, k_seq);
        for s in 0..8 {
            assert_eq!(
                simd_out[s].map(f32::to_bits),
                seq_out[s].map(f32::to_bits),
                "feature mismatch at subsample {s}"
            );
        }
    }

    #[test]
    fn test_step_chunk_sub8_0ulp_silent_mixed_extremes_and_branch_cuts() {
        let params = T1PlusParams {
            pole_trk: 0.5,
            pole_env_dc: 0.9,
            pole_sub: 0.7,
            alpha_oct: 0.8,
            beta_oc2: 0.6,
            stereo_mix: 0.4,
            sub_band_mix: 0.3,
        };
        // All-silent fast path
        let silent = [[0.0_f32; 4]; 8];
        assert_t1_chunk_0ulp(&silent, &params, T1PlusKernel::new());

        // Mixed silent / non-finite / -0.0 / extreme / rapid branch-cut flips
        let mixed = [
            [-0.0, 0.0, -0.0, 0.0],
            [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1.0e-42],
            [-0.8, 0.2, -0.8, 0.2],
            [-0.8, -0.3, -0.8, -0.3],
            [0.9, -0.4, 0.9, -0.4],
            [-1.0, 0.5, -1.0, 0.5],
            [-1.0, -0.6, -1.0, -0.6],
            [1.0e9, -1.0e9, 1.0e9, -1.0e9],
        ];
        assert_t1_chunk_0ulp(&mixed, &params, T1PlusKernel::new());

        // Multi-chunk continuity across silence and active quadrants
        let mut k_a = T1PlusKernel::new();
        let mut k_b = T1PlusKernel::new();
        let clamped = params.clamped();
        for chunk_idx in 0..4 {
            let block: [[f32; 4]; 8] = core::array::from_fn(|s| {
                if chunk_idx == 2 && s < 3 {
                    [0.0; 4]
                } else {
                    let ang = ((chunk_idx * 8 + s) as f32) * 1.3;
                    let c = ang.cos();
                    let si = ang.sin();
                    [c, si, c * 0.9, si * 0.9]
                }
            });
            let got = k_a.step_chunk_sub8::<GpuVec4>(&block, &clamped);
            for s in 0..8 {
                let exp = k_b.step_stereo_preclamped(
                    block[s][0],
                    block[s][1],
                    block[s][2],
                    block[s][3],
                    &clamped,
                );
                assert_eq!(got[s].map(f32::to_bits), exp.map(f32::to_bits));
            }
            assert_eq!(k_a, k_b);
        }
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(48))]

        #[test]
        fn prop_step_chunk_sub8_0ulp_parity(seed in 1_u64..1_000_000_u64) {
            let mut st = seed;
            let mut next_f = || {
                st = st
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                let u = ((st >> 40) as f32) / ((1_u32 << 24) as f32);
                (u * 2.0 - 1.0) * 4.0
            };
            let params = T1PlusParams {
                pole_trk: 0.4 + 0.5 * (next_f().abs() * 0.25).min(1.0),
                pole_env_dc: 0.92,
                pole_sub: 0.75,
                alpha_oct: 1.0,
                beta_oc2: 0.5,
                stereo_mix: 0.7,
                sub_band_mix: 0.3,
            };
            let mut k_seq = T1PlusKernel::new();
            let mut k_simd = T1PlusKernel::new();
            let clamped = params.clamped();
            for _ in 0..3 {
                let iq_8: [[f32; 4]; 8] =
                    core::array::from_fn(|_| [next_f(), next_f(), next_f(), next_f()]);
                let got = k_simd.step_chunk_sub8::<GpuVec4>(&iq_8, &clamped);
                for s in 0..8 {
                    let exp = k_seq.step_stereo_preclamped(
                        iq_8[s][0], iq_8[s][1], iq_8[s][2], iq_8[s][3], &clamped,
                    );
                    assert_eq!(got[s].map(f32::to_bits), exp.map(f32::to_bits));
                }
                assert_eq!(k_simd, k_seq);
            }
        }
    }
}
