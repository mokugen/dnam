//! Fissioned, pair-pipelined chunk-level SONA v4.0 `CoreQuad` front-stage execution helpers
//! (`TPT-SVF` / Block-0 `PHS` -> decoupled `rcp_ge1_pair_nr2` `ParaLRU` gate -> tight `ParaLRU`
//! recurrence + stereo link, `0-ULP` bit-identical to per-subsample [`super::hoisted`] kernels).

use crate::simd::{KernelVec4, MAX_DUHEM_FLUX_ABS, StereoVec8};
use crate::sona_core::SonaBlockStateStereo8;
use crate::sona_core::paralru::soft_rect::soft_rect_quartic_stereo8;
use crate::sona_core::paralru::{ONE_THIRD_F32, apply_stereo_link_stereo8};
use crate::sona_core::tpt_svf::phs::SVF_PHS_E_MAX;
use crate::sona_core::tpt_svf::tone_folded::step_tpt_svf_folded3_hoisted_stereo8;

use super::CoreQuadV4Block0StateStereo8;
use super::hoisted::CoreQuadV4FrontHoistedStereo8;

#[inline(always)]
fn eval_paralru_duhem_chunk_stereo8<S: StereoVec8, const SUB: usize>(
    tone_in: &[S; SUB],
    bp: &[S; SUB],
    lru_v: &mut S,
    h: &CoreQuadV4FrontHoistedStereo8<S>,
    v_eff_out: &mut [S; SUB],
) {
    let zero_h = S::Half::zero();
    let zero = S::zero();
    let one = S::splat(1.0);
    let neg_one = S::splat(-1.0);
    let one_third = S::splat(ONE_THIRD_F32);
    let flux_max = S::splat(MAX_DUHEM_FLUX_ABS);

    // Sub-pass F3: precompute `rho[0..SUB]` via pair-pipelined `rcp_ge1_pair_nr2` (zero recurrence).
    let mut rho = [zero; SUB];
    let mut s = 0;
    while s + 1 < SUB {
        let fa0 = bp[s]
            .mul_half(h.two_svf_g)
            .flush_recursive_state()
            .abs()
            .min(flux_max);
        let fa1 = bp[s + 1]
            .mul_half(h.two_svf_g)
            .flush_recursive_state()
            .abs()
            .min(flux_max);
        let dm0 = S::select_le_half(h.lru.gam, zero_h, zero, fa0.mul_half(h.lru.gam));
        let dm1 = S::select_le_half(h.lru.gam, zero_h, zero, fa1.mul_half(h.lru.gam));
        let (rcp0, rcp1) = S::rcp_ge1_pair_nr2(one.add(dm0), one.add(dm1));
        let inv0 = S::select_le(dm0, zero, one, rcp0);
        let inv1 = S::select_le(dm1, zero, one, rcp1);
        rho[s] = one.fms_half(h.lru.a_atk, inv0).clamp(zero, one);
        rho[s + 1] = one.fms_half(h.lru.a_atk, inv1).clamp(zero, one);
        s += 2;
    }
    if s < SUB {
        let fa = bp[s]
            .mul_half(h.two_svf_g)
            .flush_recursive_state()
            .abs()
            .min(flux_max);
        let dm = S::select_le_half(h.lru.gam, zero_h, zero, fa.mul_half(h.lru.gam));
        let inv = S::select_le(dm, zero, one, one.add(dm).rcp_ge1_nr2());
        rho[s] = one.fms_half(h.lru.a_atk, inv).clamp(zero, one);
    }

    // Sub-pass F4: tight register-resident `ParaLRU` recurrence (zero reciprocals inside loop).
    let mut v_state = *lru_v;
    for s in 0..SUB {
        let rect_in = tone_in[s].mul_half(h.rect_sign);
        let d = v_state.mul_half(h.lru.a_rel);
        let z = rect_in.fms_half(h.lru.kap_one_minus_eta, d);
        let z_bar = z.clamp(neg_one, one);
        let z_bar2 = z_bar.mul(z_bar);
        let psi_1 = z_bar.mul(one.fms(one_third, z_bar2));
        let (phi_rect, _) = soft_rect_quartic_stereo8(z);
        let phi_eta = S::select_le_half(
            h.lru.eta,
            zero_h,
            phi_rect,
            phi_rect
                .mul_half(h.lru.one_minus_eta)
                .fma_half(h.lru.eta, psi_1),
        );
        let keep = one.fms_half(h.lru.eta, rho[s]);
        v_state = keep
            .mul(d)
            .fma(rho[s], phi_eta)
            .flush_recursive_state()
            .add(zero);
        v_eff_out[s] = apply_stereo_link_stereo8(v_state, h.lru_stereo_link);
    }
    *lru_v = v_state;
}

/// Evaluates `SUB` Blocks `1..3` front-stage substeps (`TPT-SVF` -> decoupled `ParaLRU` + stereo
/// link) with `0-ULP` parity against `SUB` calls to
/// [`super::hoisted::step_core_quad_v4_front_hoisted_stereo8`].
#[inline(always)]
pub fn eval_core_quad_v4_front_chunk_stereo8<S: StereoVec8, const SUB: usize>(
    u_q: &[S; SUB],
    state: &mut SonaBlockStateStereo8<S>,
    h: &CoreQuadV4FrontHoistedStereo8<S>,
    tone_out: &mut [S; SUB],
    v_eff_out: &mut [S; SUB],
) {
    let tone3 = h.tone.raw_folded3();
    let mut svf_s1 = state.svf_s1;
    let mut svf_s2 = state.svf_s2;
    let mut bp = [S::zero(); SUB];
    for s in 0..SUB {
        let u_safe = u_q[s].flush_recursive_state();
        let (tone_in, bp_s) =
            step_tpt_svf_folded3_hoisted_stereo8(u_safe, &mut svf_s1, &mut svf_s2, &h.svf, &tone3);
        tone_out[s] = tone_in;
        bp[s] = bp_s;
    }
    state.svf_s1 = svf_s1;
    state.svf_s2 = svf_s2;

    eval_paralru_duhem_chunk_stereo8(tone_out, &bp, &mut state.lru_v, h, v_eff_out);
}

/// Evaluates `SUB` Block `0` Predictor-Corrector `PHS` front-stage substeps (decoupled Pass A
/// predictor -> pair-pipelined `rcp_ge1_pair_nr2` Pass B coefficients -> Pass B corrector ->
/// decoupled `ParaLRU` + stereo link) with `0-ULP` parity against `SUB` calls to
/// [`super::hoisted::step_core_quad_v4_phs_front_hoisted_stereo8`].
#[inline(always)]
pub fn eval_core_quad_v4_phs_front_chunk_stereo8<S: StereoVec8, const SUB: usize>(
    u_q: &[S; SUB],
    state: &mut CoreQuadV4Block0StateStereo8<S>,
    h: &CoreQuadV4FrontHoistedStereo8<S>,
    tone_out: &mut [S; SUB],
    v_eff_out: &mut [S; SUB],
) {
    let zero = S::zero();
    let one = S::splat(1.0);
    let e_max = S::splat(SVF_PHS_E_MAX);
    let k_safe_s = S::broadcast_half(h.phs.k_safe);
    let c_bp_s = S::broadcast_half(h.tone.c_bp);

    // Sub-pass F0: tight Pass A linear predictor loop (zero reciprocals).
    let mut u_safe = [zero; SUB];
    let mut v1_lin = [zero; SUB];
    let mut s1_a = state.svf_lin_s1;
    let mut s2_a = state.svf_lin_s2;
    for s in 0..SUB {
        let us = u_q[s].flush_recursive_state();
        u_safe[s] = us;
        let v3_a = us.sub(s2_a);
        let v1_a = s1_a.mul_half(h.phs.lin.a1).fma_half(h.phs.lin.a2, v3_a);
        let v2_a = s2_a
            .fma_half(h.phs.lin.a2, s1_a)
            .fma_half(h.phs.lin.a3, v3_a);
        s1_a = v1_a.add(v1_a).sub(s1_a).flush_recursive_state();
        s2_a = v2_a.add(v2_a).sub(s2_a).flush_recursive_state();
        v1_lin[s] = v1_a;
    }
    state.svf_lin_s1 = s1_a;
    state.svf_lin_s2 = s2_a;

    // Sub-pass F1: pair-pipelined Pass B nonlinear damping and `a1 = rcp_ge1_pair_nr2(denom)`.
    let mut k_eff = [zero; SUB];
    let mut a1_arr = [zero; SUB];
    let mut s = 0;
    while s + 1 < SUB {
        let e0 = v1_lin[s].mul(v1_lin[s]).min(e_max);
        let e1 = v1_lin[s + 1].mul(v1_lin[s + 1]).min(e_max);
        let ke0 = k_safe_s.fma_half(h.phs.k_nl_safe, e0);
        let ke1 = k_safe_s.fma_half(h.phs.k_nl_safe, e1);
        k_eff[s] = ke0;
        k_eff[s + 1] = ke1;
        let d0 = one.fma_half(h.phs.g_safe, ke0.add_half(h.phs.g_safe));
        let d1 = one.fma_half(h.phs.g_safe, ke1.add_half(h.phs.g_safe));
        let (a1_0, a1_1) = S::rcp_ge1_pair_nr2(d0, d1);
        a1_arr[s] = a1_0;
        a1_arr[s + 1] = a1_1;
        s += 2;
    }
    if s < SUB {
        let e = v1_lin[s].mul(v1_lin[s]).min(e_max);
        let ke = k_safe_s.fma_half(h.phs.k_nl_safe, e);
        k_eff[s] = ke;
        let d = one.fma_half(h.phs.g_safe, ke.add_half(h.phs.g_safe));
        a1_arr[s] = d.rcp_ge1_nr2();
    }

    // Sub-pass F2: tight Pass B passive LTV corrector loop (zero reciprocals).
    let mut bp = [zero; SUB];
    let mut s1_b = state.block.svf_s1;
    let mut s2_b = state.block.svf_s2;
    for s in 0..SUB {
        let a1 = a1_arr[s];
        let a2 = a1.mul_half(h.phs.g_safe);
        let a3 = a2.mul_half(h.phs.g_safe);
        let us = u_safe[s];
        let v3_b = us.sub(s2_b);
        let v1 = a1.mul(s1_b).fma(a2, v3_b);
        let v2 = s2_b.fma(a2, s1_b).fma(a3, v3_b);
        s1_b = v1.add(v1).sub(s1_b).flush_recursive_state();
        s2_b = v2.add(v2).sub(s2_b).flush_recursive_state();
        let eff_bp = c_bp_s.fma_half(h.tone.c_kbp, k_eff[s]);
        tone_out[s] = v2
            .mul_half(h.tone.c_lp)
            .fma(v1, eff_bp)
            .fma_half(h.tone.c_u, us);
        bp[s] = v1;
    }
    state.block.svf_s1 = s1_b;
    state.block.svf_s2 = s2_b;

    eval_paralru_duhem_chunk_stereo8(tone_out, &bp, &mut state.block.lru_v, h, v_eff_out);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simd::{GpuVec4, InterleavedStereo8, KernelVec4};
    use crate::sona_core::core_quad::v4::hoisted::{
        CoreQuadV4ChunkHoistedStereo8, step_core_quad_v4_front_hoisted_stereo8,
        step_core_quad_v4_phs_front_hoisted_stereo8,
    };
    use crate::sona_core::core_quad::v4::tests::sample_v4_params;
    use crate::sona_core::tpt_svf::prewarp_tan_pi_f_over_fs_f32;
    use proptest::prelude::*;

    fn s8_bits(s: InterleavedStereo8<GpuVec4>) -> ([u32; 4], [u32; 4]) {
        let (l, r) = s.into_lr();
        (
            l.to_array().map(f32::to_bits),
            r.to_array().map(f32::to_bits),
        )
    }

    fn verify_front_0ulp<const SUB: usize>(
        k_nl: [f32; 4],
        u_q: &[InterleavedStereo8<GpuVec4>; SUB],
    ) {
        let mut params = sample_v4_params(prewarp_tan_pi_f_over_fs_f32(0.11));
        params.svf_k_nl = GpuVec4::from_array(k_nl);

        let h_lin =
            CoreQuadV4ChunkHoistedStereo8::<InterleavedStereo8<GpuVec4>>::from_params(&params);
        let mut st_ref = SonaBlockStateStereo8::zero();
        let mut ref_t = [InterleavedStereo8::zero(); SUB];
        let mut ref_v = [InterleavedStereo8::zero(); SUB];
        for s in 0..SUB {
            let (t, v) = step_core_quad_v4_front_hoisted_stereo8(u_q[s], &mut st_ref, &h_lin.front);
            ref_t[s] = t;
            ref_v[s] = v;
        }
        let mut st_got = SonaBlockStateStereo8::zero();
        let mut got_t = [InterleavedStereo8::zero(); SUB];
        let mut got_v = [InterleavedStereo8::zero(); SUB];
        eval_core_quad_v4_front_chunk_stereo8(
            u_q,
            &mut st_got,
            &h_lin.front,
            &mut got_t,
            &mut got_v,
        );
        assert_eq!(s8_bits(st_got.svf_s1), s8_bits(st_ref.svf_s1));
        assert_eq!(s8_bits(st_got.svf_s2), s8_bits(st_ref.svf_s2));
        assert_eq!(s8_bits(st_got.lru_v), s8_bits(st_ref.lru_v));
        for s in 0..SUB {
            assert_eq!(
                s8_bits(got_t[s]),
                s8_bits(ref_t[s]),
                "lin tone mismatch at s={s}"
            );
            assert_eq!(
                s8_bits(got_v[s]),
                s8_bits(ref_v[s]),
                "lin v_eff mismatch at s={s}"
            );
        }

        let h_phs =
            CoreQuadV4ChunkHoistedStereo8::<InterleavedStereo8<GpuVec4>>::from_params_phs(&params);
        let mut phs_ref = CoreQuadV4Block0StateStereo8::zero();
        let mut phs_ref_t = [InterleavedStereo8::zero(); SUB];
        let mut phs_ref_v = [InterleavedStereo8::zero(); SUB];
        for s in 0..SUB {
            let (t, v) =
                step_core_quad_v4_phs_front_hoisted_stereo8(u_q[s], &mut phs_ref, &h_phs.front);
            phs_ref_t[s] = t;
            phs_ref_v[s] = v;
        }
        let mut phs_got = CoreQuadV4Block0StateStereo8::zero();
        let mut phs_got_t = [InterleavedStereo8::zero(); SUB];
        let mut phs_got_v = [InterleavedStereo8::zero(); SUB];
        eval_core_quad_v4_phs_front_chunk_stereo8(
            u_q,
            &mut phs_got,
            &h_phs.front,
            &mut phs_got_t,
            &mut phs_got_v,
        );
        assert_eq!(s8_bits(phs_got.svf_lin_s1), s8_bits(phs_ref.svf_lin_s1));
        assert_eq!(s8_bits(phs_got.svf_lin_s2), s8_bits(phs_ref.svf_lin_s2));
        assert_eq!(s8_bits(phs_got.block.svf_s1), s8_bits(phs_ref.block.svf_s1));
        assert_eq!(s8_bits(phs_got.block.svf_s2), s8_bits(phs_ref.block.svf_s2));
        assert_eq!(s8_bits(phs_got.block.lru_v), s8_bits(phs_ref.block.lru_v));
        for s in 0..SUB {
            assert_eq!(
                s8_bits(phs_got_t[s]),
                s8_bits(phs_ref_t[s]),
                "phs tone mismatch at s={s}"
            );
            assert_eq!(
                s8_bits(phs_got_v[s]),
                s8_bits(phs_ref_v[s]),
                "phs v_eff mismatch at s={s}"
            );
        }
    }

    #[test]
    fn test_front_chunk_lin_and_phs_0ulp_extremes_and_odd_sub() {
        let u8_ext: [InterleavedStereo8<GpuVec4>; 8] = [
            InterleavedStereo8::splat(0.0),
            InterleavedStereo8::splat(-0.0),
            InterleavedStereo8::from_lr(
                GpuVec4::from_array([-1.0e9, 1.0e9, f32::NAN, f32::INFINITY]),
                GpuVec4::from_array([f32::NEG_INFINITY, -0.5, 2.5, -3.5]),
            ),
            InterleavedStereo8::splat(1.25),
            InterleavedStereo8::splat(-2.5),
            InterleavedStereo8::splat(0.1),
            InterleavedStereo8::splat(1.0e-40),
            InterleavedStereo8::splat(-0.75),
        ];
        verify_front_0ulp([1.25, 0.0, 4.5, 16.0], &u8_ext);
        let u3_ext = [u8_ext[0], u8_ext[2], u8_ext[4]];
        verify_front_0ulp([0.5, 2.0, 8.0, 0.0], &u3_ext);
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(32))]

        #[test]
        fn prop_front_chunk_8_and_16_0ulp_parity(seed in 1_u64..1_000_000_u64) {
            let mut st = seed;
            let mut next_f = || {
                st = st.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
                let u = ((st >> 40) as f32) / ((1_u32 << 24) as f32);
                (u * 2.0 - 1.0) * 5.0
            };
            let u8_in: [InterleavedStereo8<GpuVec4>; 8] = core::array::from_fn(|_| {
                InterleavedStereo8::from_lr(
                    GpuVec4::from_array([next_f(), next_f(), next_f(), next_f()]),
                    GpuVec4::from_array([next_f(), next_f(), next_f(), next_f()]),
                )
            });
            verify_front_0ulp([1.2, 0.8, 3.5, 0.0], &u8_in);

            let u16_in: [InterleavedStereo8<GpuVec4>; 16] = core::array::from_fn(|_| {
                InterleavedStereo8::from_lr(
                    GpuVec4::from_array([next_f(), next_f(), next_f(), next_f()]),
                    GpuVec4::from_array([next_f(), next_f(), next_f(), next_f()]),
                )
            });
            verify_front_0ulp([0.0, 2.5, 6.0, 12.0], &u16_in);
        }
    }
}
