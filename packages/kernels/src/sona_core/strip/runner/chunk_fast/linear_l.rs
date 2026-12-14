//! Stage-Major Atom `L_0..L_5` (`TPT-SVF` LTI-hoisted + LTV) and preloaded `28`-feature `W_ro`
//! readout helpers for [`super::run_strip_v5_chunk_stereo8_inner`] (`0-ULP` parity with
//! `step_strip_v5_stereo8`, `#![no_std]`, `#![forbid(unsafe_code)]`, `spirv-unknown-naga-wgsl`-clean).

use crate::simd::{
    KernelVec4, SONA_V5_FEATURES_PER_STRIP, SONA_V5_L5_READOUT_OFFSET, StereoVec8,
    canonicalize_zero_f32_bits,
};
use crate::sona_core::tpt_svf::ltv::eval_tpt_svf_ltv_coeffs_preclamped_vec4;
use crate::sona_core::tpt_svf::{SonaToneFolded3, TptSvfCoeffs4, TptSvfLtvParams4};

use super::super::types::{
    StripCoreMode, StripHotStateStereo8, StripMasterBox2StateStereo8, StripParamsV5,
};

#[inline(always)]
fn dot8_stereo_preloaded<V: KernelVec4>(
    taps_l: [V; 2],
    taps_r: [V; 2],
    w_l: [V; 2],
    w_r: [V; 2],
) -> [f32; 2] {
    let acc_l = taps_l[0].mul(w_l[0]).fma(taps_l[1], w_l[1]);
    let acc_r = taps_r[0].mul(w_r[0]).fma(taps_r[1], w_r[1]);
    let (l, r) = acc_l.horizontal_sum_pair(acc_r);
    [l, r]
}

#[inline(always)]
fn dot12_stereo_preloaded<V: KernelVec4>(
    taps_l: [V; 3],
    taps_r: [V; 3],
    w_l: [V; 3],
    w_r: [V; 3],
) -> [f32; 2] {
    let acc_l = taps_l[0]
        .mul(w_l[0])
        .fma(taps_l[1], w_l[1])
        .fma(taps_l[2], w_l[2]);
    let acc_r = taps_r[0]
        .mul(w_r[0])
        .fma(taps_r[1], w_r[1])
        .fma(taps_r[2], w_r[2]);
    let (l, r) = acc_l.horizontal_sum_pair(acc_r);
    [l, r]
}

#[inline(always)]
fn load_w_ro_pair8<V: KernelVec4>(
    w_ro: &[[f32; SONA_V5_FEATURES_PER_STRIP]; 2],
    base: usize,
) -> ([V; 2], [V; 2]) {
    let wl = [
        V::from_array([
            w_ro[0][base],
            w_ro[0][base + 1],
            w_ro[0][base + 2],
            w_ro[0][base + 3],
        ]),
        V::from_array([
            w_ro[0][base + 4],
            w_ro[0][base + 5],
            w_ro[0][base + 6],
            w_ro[0][base + 7],
        ]),
    ];
    let wr = [
        V::from_array([
            w_ro[1][base],
            w_ro[1][base + 1],
            w_ro[1][base + 2],
            w_ro[1][base + 3],
        ]),
        V::from_array([
            w_ro[1][base + 4],
            w_ro[1][base + 5],
            w_ro[1][base + 6],
            w_ro[1][base + 7],
        ]),
    ];
    (wl, wr)
}

#[inline(always)]
fn load_w_ro_pair12<V: KernelVec4>(
    w_ro: &[[f32; SONA_V5_FEATURES_PER_STRIP]; 2],
    base: usize,
) -> ([V; 3], [V; 3]) {
    let wl = [
        V::from_array([
            w_ro[0][base],
            w_ro[0][base + 1],
            w_ro[0][base + 2],
            w_ro[0][base + 3],
        ]),
        V::from_array([
            w_ro[0][base + 4],
            w_ro[0][base + 5],
            w_ro[0][base + 6],
            w_ro[0][base + 7],
        ]),
        V::from_array([
            w_ro[0][base + 8],
            w_ro[0][base + 9],
            w_ro[0][base + 10],
            w_ro[0][base + 11],
        ]),
    ];
    let wr = [
        V::from_array([
            w_ro[1][base],
            w_ro[1][base + 1],
            w_ro[1][base + 2],
            w_ro[1][base + 3],
        ]),
        V::from_array([
            w_ro[1][base + 4],
            w_ro[1][base + 5],
            w_ro[1][base + 6],
            w_ro[1][base + 7],
        ]),
        V::from_array([
            w_ro[1][base + 8],
            w_ro[1][base + 9],
            w_ro[1][base + 10],
            w_ro[1][base + 11],
        ]),
    ];
    (wl, wr)
}

/// Evaluates one folded `L` stage (`L_0..L_4`) across `M` subsamples, optionally contracting
/// `8` `[LP, BP]` taps at `RO_OFFSET` (`0` for `L_2`, `8` for `L_4`).
#[inline(always)]
pub(super) fn run_folded_l_stage_stereo8<
    S: StereoVec8,
    const M: usize,
    const STAGE: usize,
    const CAPTURE_LP_BP: bool,
    const RO_OFFSET: usize,
>(
    x_buf: &mut [S; M],
    e_prev: &[S; M],
    p_carrier: &[S; M],
    (l_params, tone): (&TptSvfLtvParams4<S::Half>, &SonaToneFolded3<S::Half>),
    state: &mut StripHotStateStereo8<S>,
    w_ro: &[[f32; SONA_V5_FEATURES_PER_STRIP]; 2],
    ro_out: &mut [[f32; 2]; M],
) {
    let p_l = l_params.clamped();
    let zero_env = STAGE == 0;
    let zero_h = S::Half::zero();
    let is_lti = (zero_env || (p_l.w_g.abs().all_le(zero_h) && p_l.w_k.abs().all_le(zero_h)))
        && p_l.w_p.abs().all_le(zero_h);

    let (w_l, w_r) = if CAPTURE_LP_BP {
        load_w_ro_pair8::<S::Half>(w_ro, RO_OFFSET)
    } else {
        ([zero_h; 2], [zero_h; 2])
    };

    let c_lp = S::broadcast_half(tone.c_lp);
    let c_bp = S::broadcast_half(tone.c_bp);
    let c_u = S::broadcast_half(tone.c_u);

    if is_lti {
        let coeffs = TptSvfCoeffs4::from_gk(p_l.g_base, p_l.k_base);
        let a1 = S::broadcast_half(coeffs.a1);
        let a2 = S::broadcast_half(coeffs.a2);
        let a3 = S::broadcast_half(coeffs.a3);
        let mut s1 = state.l_s1[STAGE];
        let mut s2 = state.l_s2[STAGE];
        let mut m = 0_usize;
        while m < M {
            let u_c = x_buf[m].flush_recursive_state();
            let v3 = u_c.sub(s2);
            let v1 = a1.mul(s1).fma(a2, v3);
            let v2 = s2.fma(a2, s1).fma(a3, v3);
            s1 = v1.add(v1).sub(s1).flush_recursive_state();
            s2 = v2.add(v2).sub(s2).flush_recursive_state();
            if CAPTURE_LP_BP {
                let (lp_l, lp_r) = v2.into_lr();
                let (bp_l, bp_r) = v1.into_lr();
                ro_out[m] = dot8_stereo_preloaded([lp_l, bp_l], [lp_r, bp_r], w_l, w_r);
            }
            x_buf[m] = c_u
                .mul(u_c)
                .fma(c_lp, v2)
                .fma(c_bp, v1)
                .flush_recursive_state();
            m += 1;
        }
        state.l_s1[STAGE] = s1;
        state.l_s2[STAGE] = s2;
    } else {
        let (mut s1_l, mut s1_r) = state.l_s1[STAGE].into_lr();
        let (mut s2_l, mut s2_r) = state.l_s2[STAGE].into_lr();
        let mut m = 0_usize;
        while m < M {
            let (u_l_raw, u_r_raw) = x_buf[m].into_lr();
            let u_l = u_l_raw.flush_recursive_state();
            let u_r = u_r_raw.flush_recursive_state();
            let (e_l, e_r) = if zero_env {
                (zero_h, zero_h)
            } else {
                e_prev[m].into_lr()
            };
            let (p_l_car, p_r_car) = p_carrier[m].into_lr();

            let cl = eval_tpt_svf_ltv_coeffs_preclamped_vec4(&p_l, e_l, p_l_car);
            let cr = eval_tpt_svf_ltv_coeffs_preclamped_vec4(&p_l, e_r, p_r_car);

            let v3_l = u_l.sub(s2_l);
            let v1_l = cl.a1.mul(s1_l).fma(cl.a2, v3_l);
            let v2_l = s2_l.fma(cl.a2, s1_l).fma(cl.a3, v3_l);
            s1_l = v1_l.add(v1_l).sub(s1_l).flush_recursive_state();
            s2_l = v2_l.add(v2_l).sub(s2_l).flush_recursive_state();

            let v3_r = u_r.sub(s2_r);
            let v1_r = cr.a1.mul(s1_r).fma(cr.a2, v3_r);
            let v2_r = s2_r.fma(cr.a2, s1_r).fma(cr.a3, v3_r);
            s1_r = v1_r.add(v1_r).sub(s1_r).flush_recursive_state();
            s2_r = v2_r.add(v2_r).sub(s2_r).flush_recursive_state();

            if CAPTURE_LP_BP {
                ro_out[m] = dot8_stereo_preloaded([v2_l, v1_l], [v2_r, v1_r], w_l, w_r);
            }
            let y_l = tone
                .c_u
                .mul(u_l)
                .fma(tone.c_lp, v2_l)
                .fma(tone.c_bp, v1_l)
                .flush_recursive_state();
            let y_r = tone
                .c_u
                .mul(u_r)
                .fma(tone.c_lp, v2_r)
                .fma(tone.c_bp, v1_r)
                .flush_recursive_state();
            x_buf[m] = S::from_lr(y_l, y_r);
            m += 1;
        }
        state.l_s1[STAGE] = S::from_lr(s1_l, s1_r);
        state.l_s2[STAGE] = S::from_lr(s2_l, s2_r);
    }
}

pub(super) struct L5ReadoutInputs<'a, S: StereoVec8, const M: usize> {
    pub(super) x_buf: &'a [S; M],
    pub(super) e_prev: &'a [S; M],
    pub(super) p_carrier: &'a [S; M],
    pub(super) l2_ro: &'a [[f32; 2]; M],
    pub(super) l4_ro: &'a [[f32; 2]; M],
}

#[inline(always)]
pub(super) fn run_l5_readout_stereo8<S: StereoVec8, const M: usize>(
    inputs: &L5ReadoutInputs<'_, S, M>,
    mode: StripCoreMode,
    state: &mut StripHotStateStereo8<S>,
    master_box2: Option<&mut StripMasterBox2StateStereo8<S>>,
    params: &StripParamsV5<S::Half>,
) -> [[f32; 2]; M] {
    let x_buf = inputs.x_buf;
    let e_prev = inputs.e_prev;
    let p_carrier = inputs.p_carrier;
    let l2_ro = inputs.l2_ro;
    let l4_ro = inputs.l4_ro;
    let p_l5 = params.l5.clamped();
    let zero_h = S::Half::zero();
    let is_lti = p_l5.w_g.abs().all_le(zero_h)
        && p_l5.w_p.abs().all_le(zero_h)
        && p_l5.w_k.abs().all_le(zero_h);
    let (w_l, w_r) = load_w_ro_pair12::<S::Half>(&params.w_ro, SONA_V5_L5_READOUT_OFFSET);
    let g = canonicalize_zero_f32_bits(params.g_strip);
    let is_master4x = matches!(mode, StripCoreMode::Master4x) && master_box2.is_some();
    let mut l2_d0 = state.l2_ro_delay[0];
    let mut l2_d1 = state.l2_ro_delay[1];
    let (mut l2_d2, mut l2_d3) = if let Some(b2) = master_box2.as_deref() {
        (b2.l2_ro_delay_ext[0], b2.l2_ro_delay_ext[1])
    } else {
        ([0.0_f32; 2], [0.0_f32; 2])
    };
    let mut out = [[0.0_f32; 2]; M];

    if is_lti {
        let coeffs = TptSvfCoeffs4::from_gk(p_l5.g_base, p_l5.k_base);
        let a1 = S::broadcast_half(coeffs.a1);
        let a2 = S::broadcast_half(coeffs.a2);
        let a3 = S::broadcast_half(coeffs.a3);
        let k = S::broadcast_half(coeffs.k);
        let mut s1 = state.l_s1[5];
        let mut s2 = state.l_s2[5];
        let mut m = 0_usize;
        while m < M {
            let u_c = x_buf[m].flush_recursive_state();
            let v3 = u_c.sub(s2);
            let v1 = a1.mul(s1).fma(a2, v3);
            let v2 = s2.fma(a2, s1).fma(a3, v3);
            s1 = v1.add(v1).sub(s1).flush_recursive_state();
            s2 = v2.add(v2).sub(s2).flush_recursive_state();
            let hp = u_c.fms(k, v1).sub(v2);
            let (lp_l, lp_r) = v2.into_lr();
            let (bp_l, bp_r) = v1.into_lr();
            let (hp_l, hp_r) = hp.into_lr();
            let l5_ro = dot12_stereo_preloaded([lp_l, bp_l, hp_l], [lp_r, bp_r, hp_r], w_l, w_r);
            let l2_curr = l2_ro[m];
            let l4_curr = l4_ro[m];
            let l2_aligned = if is_master4x {
                let y = [
                    0.0625
                        * ((l2_curr[0] + l2_d3[0]) + 4.0 * (l2_d0[0] + l2_d2[0]) + 6.0 * l2_d1[0]),
                    0.0625
                        * ((l2_curr[1] + l2_d3[1]) + 4.0 * (l2_d0[1] + l2_d2[1]) + 6.0 * l2_d1[1]),
                ];
                l2_d3 = l2_d2;
                l2_d2 = l2_d1;
                y
            } else {
                [
                    0.25 * ((l2_curr[0] + l2_d1[0]) + 2.0 * l2_d0[0]),
                    0.25 * ((l2_curr[1] + l2_d1[1]) + 2.0 * l2_d0[1]),
                ]
            };
            l2_d1 = l2_d0;
            l2_d0 = l2_curr;
            out[m] = [
                canonicalize_zero_f32_bits(g * ((l2_aligned[0] + l4_curr[0]) + l5_ro[0])),
                canonicalize_zero_f32_bits(g * ((l2_aligned[1] + l4_curr[1]) + l5_ro[1])),
            ];
            m += 1;
        }
        state.l_s1[5] = s1;
        state.l_s2[5] = s2;
    } else {
        let (mut s1_l, mut s1_r) = state.l_s1[5].into_lr();
        let (mut s2_l, mut s2_r) = state.l_s2[5].into_lr();
        let mut m = 0_usize;
        while m < M {
            let (u_l_raw, u_r_raw) = x_buf[m].into_lr();
            let u_l = u_l_raw.flush_recursive_state();
            let u_r = u_r_raw.flush_recursive_state();
            let (e_l, e_r) = e_prev[m].into_lr();
            let (p_l_car, p_r_car) = p_carrier[m].into_lr();
            let cl = eval_tpt_svf_ltv_coeffs_preclamped_vec4(&p_l5, e_l, p_l_car);
            let cr = eval_tpt_svf_ltv_coeffs_preclamped_vec4(&p_l5, e_r, p_r_car);

            let v3_l = u_l.sub(s2_l);
            let v1_l = cl.a1.mul(s1_l).fma(cl.a2, v3_l);
            let v2_l = s2_l.fma(cl.a2, s1_l).fma(cl.a3, v3_l);
            s1_l = v1_l.add(v1_l).sub(s1_l).flush_recursive_state();
            s2_l = v2_l.add(v2_l).sub(s2_l).flush_recursive_state();
            let hp_l = u_l.fms(cl.k, v1_l).sub(v2_l);

            let v3_r = u_r.sub(s2_r);
            let v1_r = cr.a1.mul(s1_r).fma(cr.a2, v3_r);
            let v2_r = s2_r.fma(cr.a2, s1_r).fma(cr.a3, v3_r);
            s1_r = v1_r.add(v1_r).sub(s1_r).flush_recursive_state();
            s2_r = v2_r.add(v2_r).sub(s2_r).flush_recursive_state();
            let hp_r = u_r.fms(cr.k, v1_r).sub(v2_r);

            let l5_ro = dot12_stereo_preloaded([v2_l, v1_l, hp_l], [v2_r, v1_r, hp_r], w_l, w_r);
            let l2_curr = l2_ro[m];
            let l4_curr = l4_ro[m];
            let l2_aligned = if is_master4x {
                let y = [
                    0.0625
                        * ((l2_curr[0] + l2_d3[0]) + 4.0 * (l2_d0[0] + l2_d2[0]) + 6.0 * l2_d1[0]),
                    0.0625
                        * ((l2_curr[1] + l2_d3[1]) + 4.0 * (l2_d0[1] + l2_d2[1]) + 6.0 * l2_d1[1]),
                ];
                l2_d3 = l2_d2;
                l2_d2 = l2_d1;
                y
            } else {
                [
                    0.25 * ((l2_curr[0] + l2_d1[0]) + 2.0 * l2_d0[0]),
                    0.25 * ((l2_curr[1] + l2_d1[1]) + 2.0 * l2_d0[1]),
                ]
            };
            l2_d1 = l2_d0;
            l2_d0 = l2_curr;
            out[m] = [
                canonicalize_zero_f32_bits(g * ((l2_aligned[0] + l4_curr[0]) + l5_ro[0])),
                canonicalize_zero_f32_bits(g * ((l2_aligned[1] + l4_curr[1]) + l5_ro[1])),
            ];
            m += 1;
        }
        state.l_s1[5] = S::from_lr(s1_l, s1_r);
        state.l_s2[5] = S::from_lr(s2_l, s2_r);
    }

    state.l2_ro_delay = [l2_d0, l2_d1];
    if let Some(b2) = master_box2
        && is_master4x
    {
        b2.l2_ro_delay_ext = [l2_d2, l2_d3];
    }
    out
}
