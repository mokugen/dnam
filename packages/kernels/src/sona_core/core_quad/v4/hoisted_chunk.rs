//! Fissioned, pair-pipelined chunk-level SONA v4.0 `CoreQuad` execution helpers (`0-ULP`
//! bit-identical to per-subsample [`super::hoisted`] kernels, eliminating register spilling and
//! exposing 4-way SIMD ILP across independent subsamples).

use crate::simd::{G_PRE_E_MAX, SE_BUS_ABS_MAX, StereoVec8};
use crate::sona_core::poly_adaa::{
    AlgAdaa1EndpointStereo8, eval_alg_adaa1_with_wavefolder_from_eps_stereo8,
    eval_alg_adaa1_with_wavefolder_pair_from_eps_stereo8, prepare_alg_adaa1_endpoint_pair_stereo8,
    prepare_alg_adaa1_endpoint_stereo8,
};

use super::super::dynamics::{
    G_PRE_V_ABS_MAX, MAX_NONNEG_MOD_SCALE, eval_bounded_glu_hoisted_stereo8,
};
use super::hoisted::CoreQuadV4BackHoistedStereo8;

/// Computes `v_abs`, `g_pre`, `r_curr`, `eps`, and `g_se` across `SUB` subsamples in three
/// register-resident pair-pipelined passes (`0-ULP` bit-identical to per-sample evaluation).
#[inline(always)]
fn eval_back_prep_passes<S: StereoVec8, const SUB: usize>(
    tone_in: &[S; SUB],
    v_eff: &[S; SUB],
    adaa_prev_init: S,
    h: &CoreQuadV4BackHoistedStereo8<S>,
) -> (
    [S; SUB],
    AlgAdaa1EndpointStereo8<S>,
    [AlgAdaa1EndpointStereo8<S>; SUB],
    [S; SUB],
) {
    let zero = S::zero();
    let one = S::splat(1.0);
    let v_max = S::splat(G_PRE_V_ABS_MAX);
    let e_max = S::splat(G_PRE_E_MAX);
    let mod_max = S::splat(MAX_NONNEG_MOD_SCALE);
    let se_max = S::splat(SE_BUS_ABS_MAX);
    let g0_s = S::broadcast_half(h.g0_c);

    let mut v_abs = [zero; SUB];
    let mut g_pre = [zero; SUB];
    let mut r_curr = [zero; SUB];

    // Sub-pass B1: scrub `v_eff` once, pair-pipeline `g_pre` (`rcp_ge1_pair_nr2`), form `r_curr`.
    let mut s = 0;
    while s + 1 < SUB {
        let va0 = v_eff[s].flush_recursive_state().abs();
        let va1 = v_eff[s + 1].flush_recursive_state().abs();
        v_abs[s] = va0;
        v_abs[s + 1] = va1;

        let vg0 = va0.min(v_max);
        let vg1 = va1.min(v_max);
        let e0 = vg0.mul(vg0).min(e_max);
        let e1 = vg1.mul(vg1).min(e_max);
        let de0 = e0.mul_half(h.d_pre_c).min(mod_max);
        let de1 = e1.mul_half(h.d_pre_c).min(mod_max);
        let num0 = g0_s.fma_half(h.g_inf_c, de0);
        let num1 = g0_s.fma_half(h.g_inf_c, de1);
        let (inv0, inv1) = S::rcp_ge1_pair_nr2(one.add(de0), one.add(de1));
        let gp0 =
            S::select_le(de0, zero, g0_s, num0.mul(inv0).clamp_half(h.g_lo, h.g_hi)).add(zero);
        let gp1 =
            S::select_le(de1, zero, g0_s, num1.mul(inv1).clamp_half(h.g_lo, h.g_hi)).add(zero);
        g_pre[s] = gp0;
        g_pre[s + 1] = gp1;
        r_curr[s] = gp0
            .mul_half(h.adaa_drive_c)
            .mul(tone_in[s])
            .fma_half(h.lru_bias_c, v_eff[s]);
        r_curr[s + 1] = gp1
            .mul_half(h.adaa_drive_c)
            .mul(tone_in[s + 1])
            .fma_half(h.lru_bias_c, v_eff[s + 1]);
        s += 2;
    }
    if s < SUB {
        let va = v_eff[s].flush_recursive_state().abs();
        v_abs[s] = va;
        let vg = va.min(v_max);
        let e = vg.mul(vg).min(e_max);
        let de = e.mul_half(h.d_pre_c).min(mod_max);
        let num = g0_s.fma_half(h.g_inf_c, de);
        let inv = one.add(de).rcp_ge1_nr2();
        let gp = S::select_le(de, zero, g0_s, num.mul(inv).clamp_half(h.g_lo, h.g_hi)).add(zero);
        g_pre[s] = gp;
        r_curr[s] = gp
            .mul_half(h.adaa_drive_c)
            .mul(tone_in[s])
            .fma_half(h.lru_bias_c, v_eff[s]);
    }

    // Sub-pass B2: pair-pipelined `AlgADAA1` endpoint preparation (`rsqrt_pos_pair_nr3` + `rcp_ge1_pair_nr3`).
    let ep_init = prepare_alg_adaa1_endpoint_stereo8(adaa_prev_init);
    let mut eps = [ep_init; SUB];
    let mut s = 0;
    while s + 1 < SUB {
        let (ep0, ep1) = prepare_alg_adaa1_endpoint_pair_stereo8(r_curr[s], r_curr[s + 1]);
        eps[s] = ep0;
        eps[s + 1] = ep1;
        s += 2;
    }
    if s < SUB {
        eps[s] = prepare_alg_adaa1_endpoint_stereo8(r_curr[s]);
    }

    // Sub-pass B3: pair-pipelined `SE-Bus` gain reusing scrubbed `v_abs` (`rcp_ge1_pair_nr2`).
    let mut g_se = [one; SUB];
    let mut s = 0;
    while s + 1 < SUB {
        let (p0l, p0r) = v_abs[s]
            .min(se_max)
            .mul_half(h.se_w_sq_c)
            .horizontal_sum_lr();
        let (p1l, p1r) = v_abs[s + 1]
            .min(se_max)
            .mul_half(h.se_w_sq_c)
            .horizontal_sum_lr();
        let bt0 = S::splat_lr(p0l, p0r).mul_half(h.se_d_bus_c).min(mod_max);
        let bt1 = S::splat_lr(p1l, p1r).mul_half(h.se_d_bus_c).min(mod_max);
        let (inv0, inv1) = S::rcp_ge1_pair_nr2(one.add(bt0), one.add(bt1));
        g_se[s] = S::select_le(bt0, zero, one, inv0.clamp(zero, one)).add(zero);
        g_se[s + 1] = S::select_le(bt1, zero, one, inv1.clamp(zero, one)).add(zero);
        s += 2;
    }
    if s < SUB {
        let (pl, pr) = v_abs[s]
            .min(se_max)
            .mul_half(h.se_w_sq_c)
            .horizontal_sum_lr();
        let bt = S::splat_lr(pl, pr).mul_half(h.se_d_bus_c).min(mod_max);
        let inv = one.add(bt).rcp_ge1_nr2();
        g_se[s] = S::select_le(bt, zero, one, inv.clamp(zero, one)).add(zero);
    }

    (g_pre, ep_init, eps, g_se)
}

/// Evaluates `SUB` Live-mode back-stage substeps (`g_pre` -> `AlgADAA1` + $C^2$ wavefolder ->
/// `SE-Bus` -> `lin_mix` -> `GLU` -> `out_gain`) in register-resident pair-pipelined passes,
/// returning the final scrubbed `adaa_prev` state (`0-ULP` bit-identical to `SUB` calls to
/// [`super::hoisted::step_core_quad_v4_back_hoisted_stereo8`]).
#[inline(always)]
#[must_use]
pub fn eval_core_quad_v4_back_chunk_live_stereo8<S: StereoVec8, const SUB: usize>(
    tone_in: &[S; SUB],
    v_eff: &[S; SUB],
    adaa_prev_init: S,
    h: &CoreQuadV4BackHoistedStereo8<S>,
    out_odd: &mut [S; SUB],
    out_even: &mut [S; SUB],
) -> S {
    let (g_pre, ep_init, eps, g_se) = eval_back_prep_passes(tone_in, v_eff, adaa_prev_init, h);

    // Sub-pass B4: pair-pipelined `AlgADAA1` + optional wavefolder + `lin_mix` + `GLU`.
    let mut s = 0;
    while s + 1 < SUB {
        let ep_prev = if s == 0 { ep_init } else { eps[s - 1] };
        let ((a_odd0, a_even0), (a_odd1, a_even1)) =
            eval_alg_adaa1_with_wavefolder_pair_from_eps_stereo8(
                ep_prev,
                eps[s],
                eps[s + 1],
                h.wf_mix_s,
                h.one_minus_wf_s,
                h.wf_zero,
            );
        let o_pre0 = a_odd0
            .mul_half(h.one_minus_lin)
            .fma_half(h.lin_c, g_pre[s].mul(tone_in[s]));
        let o_pre1 = a_odd1
            .mul_half(h.one_minus_lin)
            .fma_half(h.lin_c, g_pre[s + 1].mul(tone_in[s + 1]));
        out_odd[s] = g_se[s]
            .mul_half(h.out_c)
            .mul(o_pre0)
            .flush_recursive_state();
        out_odd[s + 1] = g_se[s + 1]
            .mul_half(h.out_c)
            .mul(o_pre1)
            .flush_recursive_state();
        out_even[s] =
            eval_bounded_glu_hoisted_stereo8(a_odd0, a_even0, g_se[s], h.glu_c, h.glu_scale_out);
        out_even[s + 1] = eval_bounded_glu_hoisted_stereo8(
            a_odd1,
            a_even1,
            g_se[s + 1],
            h.glu_c,
            h.glu_scale_out,
        );
        s += 2;
    }
    if s < SUB {
        let ep_prev = if s == 0 { ep_init } else { eps[s - 1] };
        let (a_odd, a_even) = eval_alg_adaa1_with_wavefolder_from_eps_stereo8(
            ep_prev,
            eps[s],
            h.wf_mix_s,
            h.one_minus_wf_s,
            h.wf_zero,
        );
        let o_pre = a_odd
            .mul_half(h.one_minus_lin)
            .fma_half(h.lin_c, g_pre[s].mul(tone_in[s]));
        out_odd[s] = g_se[s].mul_half(h.out_c).mul(o_pre).flush_recursive_state();
        out_even[s] =
            eval_bounded_glu_hoisted_stereo8(a_odd, a_even, g_se[s], h.glu_c, h.glu_scale_out);
    }

    if SUB > 0 { eps[SUB - 1].r } else { ep_init.r }
}

/// Evaluates `SUB` Master-mode back-stage substeps with separated nonlinear/linear odd channels
/// for `Box2` quadrature, returning the final scrubbed `adaa_prev` state (`0-ULP` bit-identical
/// to `SUB` calls to [`super::hoisted::step_core_quad_v4_back_master_hoisted_stereo8`]).
#[inline(always)]
#[must_use]
pub fn eval_core_quad_v4_back_chunk_master_stereo8<S: StereoVec8, const SUB: usize>(
    tone_in: &[S; SUB],
    v_eff: &[S; SUB],
    adaa_prev_init: S,
    h: &CoreQuadV4BackHoistedStereo8<S>,
    out_nonlin: &mut [S; SUB],
    out_lin: &mut [S; SUB],
    out_even: &mut [S; SUB],
) -> S {
    let (g_pre, ep_init, eps, g_se) = eval_back_prep_passes(tone_in, v_eff, adaa_prev_init, h);

    let mut s = 0;
    while s + 1 < SUB {
        let ep_prev = if s == 0 { ep_init } else { eps[s - 1] };
        let ((a_odd0, a_even0), (a_odd1, a_even1)) =
            eval_alg_adaa1_with_wavefolder_pair_from_eps_stereo8(
                ep_prev,
                eps[s],
                eps[s + 1],
                h.wf_mix_s,
                h.one_minus_wf_s,
                h.wf_zero,
            );
        let g_out_se0 = g_se[s].mul_half(h.out_c);
        let g_out_se1 = g_se[s + 1].mul_half(h.out_c);
        out_nonlin[s] = g_out_se0
            .mul(a_odd0.mul_half(h.one_minus_lin))
            .flush_recursive_state();
        out_nonlin[s + 1] = g_out_se1
            .mul(a_odd1.mul_half(h.one_minus_lin))
            .flush_recursive_state();
        out_lin[s] = g_out_se0
            .mul(g_pre[s].mul(tone_in[s]).mul_half(h.lin_c))
            .flush_recursive_state();
        out_lin[s + 1] = g_out_se1
            .mul(g_pre[s + 1].mul(tone_in[s + 1]).mul_half(h.lin_c))
            .flush_recursive_state();
        out_even[s] =
            eval_bounded_glu_hoisted_stereo8(a_odd0, a_even0, g_se[s], h.glu_c, h.glu_scale_out);
        out_even[s + 1] = eval_bounded_glu_hoisted_stereo8(
            a_odd1,
            a_even1,
            g_se[s + 1],
            h.glu_c,
            h.glu_scale_out,
        );
        s += 2;
    }
    if s < SUB {
        let ep_prev = if s == 0 { ep_init } else { eps[s - 1] };
        let (a_odd, a_even) = eval_alg_adaa1_with_wavefolder_from_eps_stereo8(
            ep_prev,
            eps[s],
            h.wf_mix_s,
            h.one_minus_wf_s,
            h.wf_zero,
        );
        let g_out_se = g_se[s].mul_half(h.out_c);
        out_nonlin[s] = g_out_se
            .mul(a_odd.mul_half(h.one_minus_lin))
            .flush_recursive_state();
        out_lin[s] = g_out_se
            .mul(g_pre[s].mul(tone_in[s]).mul_half(h.lin_c))
            .flush_recursive_state();
        out_even[s] =
            eval_bounded_glu_hoisted_stereo8(a_odd, a_even, g_se[s], h.glu_c, h.glu_scale_out);
    }

    if SUB > 0 { eps[SUB - 1].r } else { ep_init.r }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simd::{GpuVec4, InterleavedStereo8, KernelVec4};
    use crate::sona_core::core_quad::v4::hoisted::{
        CoreQuadV4ChunkHoistedStereo8, step_core_quad_v4_back_hoisted_stereo8,
        step_core_quad_v4_back_master_hoisted_stereo8,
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

    fn verify_back_live_0ulp<const SUB: usize>(
        wf_mix: [f32; 4],
        tone_in: &[InterleavedStereo8<GpuVec4>; SUB],
        v_eff: &[InterleavedStereo8<GpuVec4>; SUB],
        adaa_prev_init: InterleavedStereo8<GpuVec4>,
    ) {
        let mut params = sample_v4_params(prewarp_tan_pi_f_over_fs_f32(0.08));
        params.wavefolder_mix = GpuVec4::from_array(wf_mix);
        let hoisted =
            CoreQuadV4ChunkHoistedStereo8::<InterleavedStereo8<GpuVec4>>::from_params(&params);

        let mut ep_ref = prepare_alg_adaa1_endpoint_stereo8(adaa_prev_init);
        let mut ref_odd = [InterleavedStereo8::zero(); SUB];
        let mut ref_even = [InterleavedStereo8::zero(); SUB];
        for s in 0..SUB {
            let out = step_core_quad_v4_back_hoisted_stereo8(
                tone_in[s],
                v_eff[s],
                &mut ep_ref,
                &hoisted.back,
            );
            ref_odd[s] = out.o_tilde;
            ref_even[s] = out.e_tilde;
        }

        let mut got_odd = [InterleavedStereo8::zero(); SUB];
        let mut got_even = [InterleavedStereo8::zero(); SUB];
        let got_prev = eval_core_quad_v4_back_chunk_live_stereo8(
            tone_in,
            v_eff,
            adaa_prev_init,
            &hoisted.back,
            &mut got_odd,
            &mut got_even,
        );

        assert_eq!(s8_bits(got_prev), s8_bits(ep_ref.r));
        for s in 0..SUB {
            assert_eq!(
                s8_bits(got_odd[s]),
                s8_bits(ref_odd[s]),
                "odd mismatch at s={s}"
            );
            assert_eq!(
                s8_bits(got_even[s]),
                s8_bits(ref_even[s]),
                "even mismatch at s={s}"
            );
        }
    }

    fn verify_back_master_0ulp<const SUB: usize>(
        wf_mix: [f32; 4],
        tone_in: &[InterleavedStereo8<GpuVec4>; SUB],
        v_eff: &[InterleavedStereo8<GpuVec4>; SUB],
        adaa_prev_init: InterleavedStereo8<GpuVec4>,
    ) {
        let mut params = sample_v4_params(prewarp_tan_pi_f_over_fs_f32(0.08));
        params.wavefolder_mix = GpuVec4::from_array(wf_mix);
        let hoisted =
            CoreQuadV4ChunkHoistedStereo8::<InterleavedStereo8<GpuVec4>>::from_params(&params);

        let mut ep_ref = prepare_alg_adaa1_endpoint_stereo8(adaa_prev_init);
        let mut ref_nl = [InterleavedStereo8::zero(); SUB];
        let mut ref_lin = [InterleavedStereo8::zero(); SUB];
        let mut ref_even = [InterleavedStereo8::zero(); SUB];
        for s in 0..SUB {
            let out = step_core_quad_v4_back_master_hoisted_stereo8(
                tone_in[s],
                v_eff[s],
                &mut ep_ref,
                &hoisted.back,
            );
            ref_nl[s] = out.o_nonlin;
            ref_lin[s] = out.o_lin;
            ref_even[s] = out.e_tilde;
        }

        let mut got_nl = [InterleavedStereo8::zero(); SUB];
        let mut got_lin = [InterleavedStereo8::zero(); SUB];
        let mut got_even = [InterleavedStereo8::zero(); SUB];
        let got_prev = eval_core_quad_v4_back_chunk_master_stereo8(
            tone_in,
            v_eff,
            adaa_prev_init,
            &hoisted.back,
            &mut got_nl,
            &mut got_lin,
            &mut got_even,
        );

        assert_eq!(s8_bits(got_prev), s8_bits(ep_ref.r));
        for s in 0..SUB {
            assert_eq!(
                s8_bits(got_nl[s]),
                s8_bits(ref_nl[s]),
                "nonlin mismatch at s={s}"
            );
            assert_eq!(
                s8_bits(got_lin[s]),
                s8_bits(ref_lin[s]),
                "lin mismatch at s={s}"
            );
            assert_eq!(
                s8_bits(got_even[s]),
                s8_bits(ref_even[s]),
                "even mismatch at s={s}"
            );
        }
    }

    #[test]
    fn test_back_chunk_live_and_master_0ulp_extremes_and_odd_sub() {
        let extremes_tone: [InterleavedStereo8<GpuVec4>; 8] = [
            InterleavedStereo8::splat(0.0),
            InterleavedStereo8::splat(-0.0),
            InterleavedStereo8::from_lr(
                GpuVec4::from_array([-1.0e9, 1.0e9, f32::NAN, f32::INFINITY]),
                GpuVec4::from_array([f32::NEG_INFINITY, -0.5, 2.5, -3.5]),
            ),
            InterleavedStereo8::from_lr(
                GpuVec4::from_array([0.2, -0.4, 5.0, -8.0]),
                GpuVec4::from_array([0.0, -0.0, 100.0, -100.0]),
            ),
            InterleavedStereo8::splat(0.75),
            InterleavedStereo8::splat(-1.25),
            InterleavedStereo8::splat(1.0e-40),
            InterleavedStereo8::splat(-1.0e-40),
        ];
        let extremes_v: [InterleavedStereo8<GpuVec4>; 8] = [
            InterleavedStereo8::splat(-0.0),
            InterleavedStereo8::splat(0.0),
            InterleavedStereo8::from_lr(
                GpuVec4::from_array([1.0e9, -1.0e9, f32::INFINITY, f32::NAN]),
                GpuVec4::from_array([0.1, 0.5, 2.0, 50.0]),
            ),
            InterleavedStereo8::splat(0.25),
            InterleavedStereo8::splat(-0.5),
            InterleavedStereo8::splat(10.0),
            InterleavedStereo8::splat(f32::NEG_INFINITY),
            InterleavedStereo8::splat(0.0),
        ];
        for wf in [[0.0; 4], [0.0, 0.25, 0.75, 1.0]] {
            verify_back_live_0ulp(
                wf,
                &extremes_tone,
                &extremes_v,
                InterleavedStereo8::splat(-0.0),
            );
            verify_back_master_0ulp(
                wf,
                &extremes_tone,
                &extremes_v,
                InterleavedStereo8::splat(2.5),
            );
        }

        // Exercise odd SUB remainder path (`SUB = 3`).
        let odd_t = [extremes_tone[0], extremes_tone[2], extremes_tone[5]];
        let odd_v = [extremes_v[1], extremes_v[2], extremes_v[5]];
        verify_back_live_0ulp(
            [0.0, 0.3, 0.6, 0.9],
            &odd_t,
            &odd_v,
            InterleavedStereo8::splat(0.5),
        );
        verify_back_master_0ulp([0.0; 4], &odd_t, &odd_v, InterleavedStereo8::splat(-1.5));
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(32))]

        #[test]
        fn prop_back_chunk_live8_and_master16_0ulp_parity(
            seed in 1_u64..1_000_000_u64,
            wf_on in any::<bool>(),
        ) {
            let mut st = seed;
            let mut next_f = || {
                st = st.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
                let u = ((st >> 40) as f32) / ((1_u32 << 24) as f32);
                (u * 2.0 - 1.0) * 6.0
            };
            let wf = if wf_on { [0.0, 0.2, 0.5, 0.9] } else { [0.0; 4] };
            let init = InterleavedStereo8::from_lr(
                GpuVec4::from_array([next_f(), next_f(), next_f(), next_f()]),
                GpuVec4::from_array([next_f(), next_f(), next_f(), next_f()]),
            );
            let tone8: [InterleavedStereo8<GpuVec4>; 8] = core::array::from_fn(|_| {
                InterleavedStereo8::from_lr(
                    GpuVec4::from_array([next_f(), next_f(), next_f(), next_f()]),
                    GpuVec4::from_array([next_f(), next_f(), next_f(), next_f()]),
                )
            });
            let v8: [InterleavedStereo8<GpuVec4>; 8] = core::array::from_fn(|_| {
                InterleavedStereo8::from_lr(
                    GpuVec4::from_array([next_f(), next_f(), next_f(), next_f()]),
                    GpuVec4::from_array([next_f(), next_f(), next_f(), next_f()]),
                )
            });
            verify_back_live_0ulp(wf, &tone8, &v8, init);

            let tone16: [InterleavedStereo8<GpuVec4>; 16] = core::array::from_fn(|_| {
                InterleavedStereo8::from_lr(
                    GpuVec4::from_array([next_f(), next_f(), next_f(), next_f()]),
                    GpuVec4::from_array([next_f(), next_f(), next_f(), next_f()]),
                )
            });
            let v16: [InterleavedStereo8<GpuVec4>; 16] = core::array::from_fn(|_| {
                InterleavedStereo8::from_lr(
                    GpuVec4::from_array([next_f(), next_f(), next_f(), next_f()]),
                    GpuVec4::from_array([next_f(), next_f(), next_f(), next_f()]),
                )
            });
            verify_back_master_0ulp(wf, &tone16, &v16, init);
        }
    }
}
