//! Single-subsample `SONA v5.0` strip step kernels (`StereoVec8` 8-lane stereo and
//! `KernelVec4` 4-lane mono `1 -> 1` fast path; `ADR-0030`, `ref[dsp.op-n.core.interblock-tiles]`,
//! `ref[dsp.op-n.core.stereo-simd]`).
//!
//! Strictly `#![no_std]`, `#![forbid(unsafe_code)]`, zero `FDIV`/`FSQRT`/`IDIV`/`libm`, and
//! `spirv-unknown-naga-wgsl`-clean.

use crate::simd::{KernelVec4, StereoVec8, canonicalize_zero_f32_bits};
use crate::sona_core::strip::dyn_d::{dyn_d_stereo_sym_env, step_dyn_d_stereo8, step_dyn_d_vec4};
use crate::sona_core::strip::mix_m::{step_mix_m_stereo8, step_mix_m_vec4};
use crate::sona_core::strip::shape_s::{
    ShapeSStateMono4, ShapeSStateStereo8, step_shape_s_master4x_stereo8,
    step_shape_s_master4x_vec4, step_shape_s_stereo8, step_shape_s_vec4,
};
use crate::sona_core::tpt_svf::{
    step_tpt_svf_ltv_folded_stereo8, step_tpt_svf_ltv_folded_vec4, step_tpt_svf_ltv_stereo8,
    step_tpt_svf_ltv_vec4,
};

use super::types::{
    StripCoreMode, StripHotStateMono4, StripHotStateStereo8, StripMasterBox2StateMono4,
    StripMasterBox2StateStereo8, StripParamsV5, StripStepOutMono4, StripStepOutStereo8,
    project_mono_strip_input_vec4, project_ms_strip_input_stereo8,
};

#[inline(always)]
pub(super) fn dot12_fixed_tree<V: KernelVec4>(
    lp: V,
    bp: V,
    hp: V,
    w: &[f32; 24],
    base: usize,
) -> f32 {
    let w_lp = V::from_array([w[base], w[base + 1], w[base + 2], w[base + 3]]);
    let w_bp = V::from_array([w[base + 4], w[base + 5], w[base + 6], w[base + 7]]);
    let w_hp = V::from_array([w[base + 8], w[base + 9], w[base + 10], w[base + 11]]);
    let acc = lp.mul(w_lp).fma(bp, w_bp).fma(hp, w_hp).to_array();
    // Fixed balanced pair reduction tree for 0-ULP determinism across targets.
    (acc[0] + acc[1]) + (acc[2] + acc[3])
}

/// Steps one stereo `SONA v5.0` `[L -> M -> D -> S] x 4 + L_4` strip by one core subsample
/// (`ref[dsp.op-n.core.interblock-tiles]`).
#[inline(always)]
#[must_use]
pub fn step_strip_v5_stereo8<S: StereoVec8>(
    u_lr: [f32; 2],
    p_carrier: S,
    node1_inject: S,
    mode: StripCoreMode,
    state: &mut StripHotStateStereo8<S>,
    mut master_box2: Option<&mut StripMasterBox2StateStereo8<S>>,
    params: &StripParamsV5<S::Half>,
) -> StripStepOutStereo8<S> {
    let mut x = project_ms_strip_input_stereo8::<S>(u_lr, params.w_in_mid, params.w_in_side);
    let mut e_prev = S::zero();
    let mut s1_out = S::zero();
    let mut d0_sym_env = S::Half::zero();
    let mut l2_ro_curr = [0.0_f32; 2];

    let mut c = 0_usize;
    while c < 4 {
        if c == 2 {
            x = x.add(node1_inject);
        }
        let cell = &params.cells[c];
        let (y_l, l_out) = step_tpt_svf_ltv_folded_stereo8(
            x,
            e_prev,
            p_carrier,
            &mut state.l_s1[c],
            &mut state.l_s2[c],
            &cell.l,
            &cell.l_tone,
        );
        if c == 2 {
            let (lp_l, lp_r) = l_out.lp.into_lr();
            let (bp_l, bp_r) = l_out.bp.into_lr();
            let (hp_l, hp_r) = l_out.hp.into_lr();
            l2_ro_curr[0] = dot12_fixed_tree(lp_l, bp_l, hp_l, &params.w_ro[0], 0);
            l2_ro_curr[1] = dot12_fixed_tree(lp_r, bp_r, hp_r, &params.w_ro[1], 0);
        }
        let y_m = step_mix_m_stereo8(y_l, &cell.m);
        let (y_d, e_c) = step_dyn_d_stereo8(y_m, p_carrier, &mut state.d_env[c], &cell.d);
        if c == 0 {
            d0_sym_env = dyn_d_stereo_sym_env(e_c);
        }
        let mut s_st = ShapeSStateStereo8 {
            adaa_prev: state.s_adaa_prev[c],
            d_prev: state.s_d_prev[c],
        };
        let y_s = match (mode, master_box2.as_deref_mut()) {
            (StripCoreMode::Master4x, Some(b2)) => {
                step_shape_s_master4x_stereo8(y_d, &mut s_st, &mut b2.s_box2[c], &cell.s)
            }
            _ => step_shape_s_stereo8(y_d, &mut s_st, &cell.s),
        };
        state.s_adaa_prev[c] = s_st.adaa_prev;
        state.s_d_prev[c] = s_st.d_prev;
        if c == 1 {
            s1_out = y_s;
        }
        x = y_s;
        e_prev = e_c;
        c += 1;
    }

    let l4_out = step_tpt_svf_ltv_stereo8(
        x,
        e_prev,
        p_carrier,
        &mut state.l_s1[4],
        &mut state.l_s2[4],
        &params.l4,
    );
    let (lp4_l, lp4_r) = l4_out.lp.into_lr();
    let (bp4_l, bp4_r) = l4_out.bp.into_lr();
    let (hp4_l, hp4_r) = l4_out.hp.into_lr();
    let l4_ro_l = dot12_fixed_tree(lp4_l, bp4_l, hp4_l, &params.w_ro[0], 12);
    let l4_ro_r = dot12_fixed_tree(lp4_r, bp4_r, hp4_r, &params.w_ro[1], 12);

    // Binomial sinc-matched alignment on L_2 readout:
    // - 1x / Live 2x: 0.25 * (l2[m] + 2 * l2[m - 1] + l2[m - 2]) matches cos^2 droop of S_2, S_3.
    // - Master 4x:    [1, 4, 6, 4, 1] / 16 matches cos^4 droop of Box2(S_2), Box2(S_3).
    let d0 = state.l2_ro_delay[0];
    let d1 = state.l2_ro_delay[1];
    let l2_aligned = match (mode, master_box2) {
        (StripCoreMode::Master4x, Some(b2)) => {
            let d2 = b2.l2_ro_delay_ext[0];
            let d3 = b2.l2_ro_delay_ext[1];
            b2.l2_ro_delay_ext[1] = d2;
            b2.l2_ro_delay_ext[0] = d1;
            [
                0.0625 * ((l2_ro_curr[0] + d3[0]) + 4.0 * (d0[0] + d2[0]) + 6.0 * d1[0]),
                0.0625 * ((l2_ro_curr[1] + d3[1]) + 4.0 * (d0[1] + d2[1]) + 6.0 * d1[1]),
            ]
        }
        _ => [
            0.25 * ((l2_ro_curr[0] + d1[0]) + 2.0 * d0[0]),
            0.25 * ((l2_ro_curr[1] + d1[1]) + 2.0 * d0[1]),
        ],
    };
    state.l2_ro_delay[1] = d0;
    state.l2_ro_delay[0] = l2_ro_curr;

    let g = canonicalize_zero_f32_bits(params.g_strip);
    let out = [
        canonicalize_zero_f32_bits(g * (l2_aligned[0] + l4_ro_l)),
        canonicalize_zero_f32_bits(g * (l2_aligned[1] + l4_ro_r)),
    ];
    StripStepOutStereo8 {
        out,
        s1_out,
        d0_sym_env,
    }
}

/// Steps one 4-lane mono `1 -> 1` `SONA v5.0` strip by one core subsample (`0-ULP` parity with
/// [`step_strip_v5_stereo8`] when `u_side == 0`, `ms_couple == 0`, and `w_ro[0] == w_ro[1]`, `REQ-7.4`).
#[inline(always)]
#[must_use]
pub fn step_strip_v5_mono4<V: KernelVec4>(
    u: f32,
    p_carrier: V,
    node1_inject: V,
    mode: StripCoreMode,
    state: &mut StripHotStateMono4<V>,
    mut master_box2: Option<&mut StripMasterBox2StateMono4<V>>,
    params: &StripParamsV5<V>,
) -> StripStepOutMono4<V> {
    let mut x = project_mono_strip_input_vec4(u, params.w_in_mid);
    let mut e_prev = V::zero();
    let mut s1_out = V::zero();
    let mut d0_env = V::zero();
    let mut l2_ro_curr = 0.0_f32;

    let mut c = 0_usize;
    while c < 4 {
        if c == 2 {
            x = x.add(node1_inject);
        }
        let cell = &params.cells[c];
        let (y_l, l_out) = step_tpt_svf_ltv_folded_vec4(
            x,
            e_prev,
            p_carrier,
            &mut state.l_s1[c],
            &mut state.l_s2[c],
            &cell.l,
            &cell.l_tone,
        );
        if c == 2 {
            l2_ro_curr = dot12_fixed_tree(l_out.lp, l_out.bp, l_out.hp, &params.w_ro[0], 0);
        }
        let y_m = step_mix_m_vec4(y_l, &cell.m.cols);
        let (y_d, e_c) = step_dyn_d_vec4(y_m, p_carrier, &mut state.d_env[c], &cell.d);
        if c == 0 {
            d0_env = e_c;
        }
        let mut s_st = ShapeSStateMono4 {
            adaa_prev: state.s_adaa_prev[c],
            d_prev: state.s_d_prev[c],
        };
        let y_s = match (mode, master_box2.as_deref_mut()) {
            (StripCoreMode::Master4x, Some(b2)) => {
                step_shape_s_master4x_vec4(y_d, &mut s_st, &mut b2.s_box2[c], &cell.s)
            }
            _ => step_shape_s_vec4(y_d, &mut s_st, &cell.s),
        };
        state.s_adaa_prev[c] = s_st.adaa_prev;
        state.s_d_prev[c] = s_st.d_prev;
        if c == 1 {
            s1_out = y_s;
        }
        x = y_s;
        e_prev = e_c;
        c += 1;
    }

    let l4_out = step_tpt_svf_ltv_vec4(
        x,
        e_prev,
        p_carrier,
        &mut state.l_s1[4],
        &mut state.l_s2[4],
        &params.l4,
    );
    let l4_ro = dot12_fixed_tree(l4_out.lp, l4_out.bp, l4_out.hp, &params.w_ro[0], 12);

    let d0 = state.l2_ro_delay[0];
    let d1 = state.l2_ro_delay[1];
    let l2_aligned = match (mode, master_box2) {
        (StripCoreMode::Master4x, Some(b2)) => {
            let d2 = b2.l2_ro_delay_ext[0];
            let d3 = b2.l2_ro_delay_ext[1];
            b2.l2_ro_delay_ext[1] = d2;
            b2.l2_ro_delay_ext[0] = d1;
            0.0625 * ((l2_ro_curr + d3) + 4.0 * (d0 + d2) + 6.0 * d1)
        }
        _ => 0.25 * ((l2_ro_curr + d1) + 2.0 * d0),
    };
    state.l2_ro_delay[1] = d0;
    state.l2_ro_delay[0] = l2_ro_curr;

    let g = canonicalize_zero_f32_bits(params.g_strip);
    StripStepOutMono4 {
        out: canonicalize_zero_f32_bits(g * (l2_aligned + l4_ro)),
        s1_out,
        d0_env,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simd::{GpuVec4, InterleavedStereo8};

    #[test]
    fn test_step_strip_v5_mono_stereo_identity_0ulp() {
        let p = StripParamsV5::<GpuVec4>::identity_bypass();
        let mut stm = StripHotStateMono4::<GpuVec4>::zero();
        let mut sts = StripHotStateStereo8::<InterleavedStereo8<GpuVec4>>::zero();
        for &u in &[0.0_f32, -0.0, 0.35, -0.42, 0.18] {
            let om = step_strip_v5_mono4(
                u,
                GpuVec4::zero(),
                GpuVec4::zero(),
                StripCoreMode::Live2x,
                &mut stm,
                None,
                &p,
            );
            let os = step_strip_v5_stereo8(
                [u, u],
                InterleavedStereo8::zero(),
                InterleavedStereo8::zero(),
                StripCoreMode::Live2x,
                &mut sts,
                None,
                &p,
            );
            assert_eq!(om.out.to_bits(), os.out[0].to_bits());
            assert_eq!(om.out.to_bits(), os.out[1].to_bits());
        }
    }
}
