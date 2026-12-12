//! `SONA v5.0` homogeneous `[L -> M -> D -> S] x 4 + L_4` strip single-subsample step and
//! Strip-Major 4-frame micro-chunk runners (`StereoVec8` 8-lane stereo + `KernelVec4` 4-lane
//! mono `1 -> 1` fast path; `ADR-0030`, `ref[dsp.op-n.core.matryoshka-blocks]`,
//! `ref[dsp.op-n.core.interblock-tiles]`, `ref[dsp.op-n.core.stereo-simd]`,
//! `ref[arch.topology.io-router]`).
//!
//! Strictly `#![no_std]`, `#![forbid(unsafe_code)]`, zero `FDIV`/`FSQRT`/`IDIV`/`libm`, and
//! `spirv-unknown-naga-wgsl`-clean.

mod chunk_fast;
mod chunk_fast_mono;
pub mod types;

pub use types::{
    SONA_V5_STRIP_HOT_STATE_BYTES, SONA_V5_STRIP_W_RO_BYTES, StripCellParams4, StripCoreMode,
    StripHotStateMono4, StripHotStateStereo8, StripMasterBox2StateMono4,
    StripMasterBox2StateStereo8, StripParamsV5, StripStepOutMono4, StripStepOutStereo8,
    project_mono_strip_input_vec4, project_ms_strip_input_stereo8,
};

use crate::simd::{KernelVec4, StereoVec8, canonicalize_zero_f32_bits};
use crate::sona_core::tpt_svf::{
    step_tpt_svf_ltv_folded_stereo8, step_tpt_svf_ltv_folded_vec4, step_tpt_svf_ltv_stereo8,
    step_tpt_svf_ltv_vec4,
};

use super::dyn_d::{dyn_d_stereo_sym_env, step_dyn_d_stereo8, step_dyn_d_vec4};
use super::mix_m::{step_mix_m_stereo8, step_mix_m_vec4};
use super::shape_s::{
    ShapeSStateMono4, ShapeSStateStereo8, step_shape_s_master4x_stereo8,
    step_shape_s_master4x_vec4, step_shape_s_stereo8, step_shape_s_vec4,
};

#[inline(always)]
fn dot12_fixed_tree<V: KernelVec4>(lp: V, bp: V, hp: V, w: &[f32; 24], base: usize) -> f32 {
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

/// Strip-Major register-pinned micro-chunk runner across `M` core subsamples (`M = 4` @ `1x`,
/// `M = 8` @ `Live 2x`, `M = 16` @ `Master 4x`), pinning each stage's state in local registers
/// across all `M` subsamples and writing back once (`ref[dsp.op-n.core.stereo-simd]`).
#[inline]
#[must_use]
pub fn run_strip_v5_chunk_stereo8<S: StereoVec8, const M: usize>(
    u_lr: &[[f32; 2]; M],
    p_carrier: &[S; M],
    node1_inject: &[S; M],
    mode: StripCoreMode,
    state: &mut StripHotStateStereo8<S>,
    master_box2: Option<&mut StripMasterBox2StateStereo8<S>>,
    params: &StripParamsV5<S::Half>,
) -> ([[f32; 2]; M], S::Half) {
    let (out, last_d0, _) = chunk_fast::run_strip_v5_chunk_stereo8_inner(
        u_lr,
        p_carrier,
        node1_inject,
        mode,
        state,
        master_box2,
        params,
    );
    (out, last_d0)
}

/// Stage-Major register-pinned stereo micro-chunk runner returning `(out, sum_d0_sym_env)` for
/// `Strip 0` CIC envelope accumulation (`0-ULP` parity with `M` sequential [`step_strip_v5_stereo8`]).
#[inline]
#[must_use]
pub fn run_strip_v5_chunk_stereo8_d0_sum<S: StereoVec8, const M: usize>(
    u_lr: &[[f32; 2]; M],
    p_carrier: &[S; M],
    node1_inject: &[S; M],
    mode: StripCoreMode,
    state: &mut StripHotStateStereo8<S>,
    master_box2: Option<&mut StripMasterBox2StateStereo8<S>>,
    params: &StripParamsV5<S::Half>,
) -> ([[f32; 2]; M], S::Half) {
    let (out, _, sum_d0) = chunk_fast::run_strip_v5_chunk_stereo8_inner(
        u_lr,
        p_carrier,
        node1_inject,
        mode,
        state,
        master_box2,
        params,
    );
    (out, sum_d0)
}

/// Strip-Major register-pinned 4-lane mono `1 -> 1` micro-chunk runner (`0-ULP` parity with
/// [`run_strip_v5_chunk_stereo8`] when `u_side == 0 && ms_couple == 0`, `REQ-7.4`).
#[inline]
#[must_use]
pub fn run_strip_v5_chunk_mono4<V: KernelVec4, const M: usize>(
    u: &[f32; M],
    p_carrier: &[V; M],
    node1_inject: &[V; M],
    mode: StripCoreMode,
    state: &mut StripHotStateMono4<V>,
    master_box2: Option<&mut StripMasterBox2StateMono4<V>>,
    params: &StripParamsV5<V>,
) -> ([f32; M], V) {
    let (out, last_d0, _) = chunk_fast_mono::run_strip_v5_chunk_mono4_inner(
        u,
        p_carrier,
        node1_inject,
        mode,
        state,
        master_box2,
        params,
    );
    (out, last_d0)
}

/// Stage-Major register-pinned mono micro-chunk runner returning `(out, sum_d0_env)` for
/// `Strip 0` CIC envelope accumulation (`0-ULP` parity with `M` sequential [`step_strip_v5_mono4`]).
#[inline]
#[must_use]
pub fn run_strip_v5_chunk_mono4_d0_sum<V: KernelVec4, const M: usize>(
    u: &[f32; M],
    p_carrier: &[V; M],
    node1_inject: &[V; M],
    mode: StripCoreMode,
    state: &mut StripHotStateMono4<V>,
    master_box2: Option<&mut StripMasterBox2StateMono4<V>>,
    params: &StripParamsV5<V>,
) -> ([f32; M], V) {
    let (out, _, sum_d0) = chunk_fast_mono::run_strip_v5_chunk_mono4_inner(
        u,
        p_carrier,
        node1_inject,
        mode,
        state,
        master_box2,
        params,
    );
    (out, sum_d0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simd::{
        DECIM47_TABLE_COUNT, decim47_live_table_index, decim63_master_table_index,
        os_rate_bracket_from_sr_hz, sharp3_table_index,
    };
    use crate::simd::{GpuVec4, InterleavedStereo8, UnifiedLogKneeVcaParams};
    use crate::sona_core::os2x_hbfir::{
        Decim47Downsampler2Ch, Decim63Downsampler2Ch, HbFir23Downsampler2Ch,
        HbFir23UpsamplerStereo, HbFir31UpsamplerStereo, HbFir63UpsamplerStereo, Sharpener3Stereo,
    };
    use crate::sona_core::strip::dyn_d::{DynDParams4, UnifiedLogKneeVcaParamsVec4};
    use crate::sona_core::strip::mix_m::MixMParams;
    use crate::sona_core::strip::shape_s::ShapeSParams4;
    use proptest::prelude::*;

    fn measure_group_delay_phase_err_deg(mode: StripCoreMode, lin_mix: f32, use_l2: bool) -> f64 {
        let mut params = StripParamsV5::<GpuVec4>::identity_bypass();
        for c in 0..4 {
            params.cells[c].s = ShapeSParams4 {
                drive: GpuVec4::splat(1.0),
                g_even: GpuVec4::zero(),
                wf_mix: GpuVec4::zero(),
                lin_mix: GpuVec4::splat(lin_mix),
            };
        }
        if use_l2 {
            params.w_ro[0][0] = 0.5;
            params.w_ro[0][4] = 1.0;
            params.w_ro[0][8] = 0.5;
            params.w_ro[0][12] = 0.5;
            params.w_ro[0][16] = 1.0;
            params.w_ro[0][20] = 0.5;
            params.w_ro[1] = params.w_ro[0];
        }

        let n = 128_usize;
        let omega = 2.0 * core::f64::consts::PI * 3.0 / (n as f64);
        let amp = 1.0e-3_f32;

        let mut st = StripHotStateStereo8::<InterleavedStereo8<GpuVec4>>::zero();
        let mut b2 = StripMasterBox2StateStereo8::<InterleavedStereo8<GpuVec4>>::zero();
        let mut up31 = HbFir31UpsamplerStereo::new();
        let mut dn47 = Decim47Downsampler2Ch::new();
        let mut up63 = HbFir63UpsamplerStereo::new();
        let mut up23 = HbFir23UpsamplerStereo::new();
        let mut dn23 = HbFir23Downsampler2Ch::new();
        let mut dn63 = Decim63Downsampler2Ch::new();
        let mut sharp3 = Sharpener3Stereo::new();
        let mut z1_2x = [0.0_f32; 2];

        let mut re = 0.0_f64;
        let mut im = 0.0_f64;
        for m in 0..(3 * n) {
            let x = amp * (omega * (m as f64)).cos() as f32;
            let y_lr = match mode {
                StripCoreMode::Bypass1x => {
                    let y = step_strip_v5_stereo8(
                        [x, x],
                        InterleavedStereo8::zero(),
                        InterleavedStereo8::zero(),
                        mode,
                        &mut st,
                        None,
                        &params,
                    )
                    .out;
                    sharp3.step_with_table(y, 1)
                }
                StripCoreMode::Live2x => {
                    let subs = up31.step([x, x]);
                    let o0 = step_strip_v5_stereo8(
                        subs[0],
                        InterleavedStereo8::zero(),
                        InterleavedStereo8::zero(),
                        mode,
                        &mut st,
                        None,
                        &params,
                    )
                    .out;
                    let o1 = step_strip_v5_stereo8(
                        subs[1],
                        InterleavedStereo8::zero(),
                        InterleavedStereo8::zero(),
                        mode,
                        &mut st,
                        None,
                        &params,
                    )
                    .out;
                    dn47.step_with_table(o0, o1, 1)
                }
                StripCoreMode::Master4x => {
                    let s2 = up63.step([x, x]);
                    let d2_0 = z1_2x;
                    let d2_1 = s2[0];
                    z1_2x = s2[1];
                    let s4_a = up23.step(d2_0);
                    let s4_b = up23.step(d2_1);
                    let mut step4 = |sub: [f32; 2]| {
                        step_strip_v5_stereo8(
                            sub,
                            InterleavedStereo8::zero(),
                            InterleavedStereo8::zero(),
                            mode,
                            &mut st,
                            Some(&mut b2),
                            &params,
                        )
                        .out
                    };
                    let o0 = step4(s4_a[0]);
                    let o1 = step4(s4_a[1]);
                    let o2 = step4(s4_b[0]);
                    let o3 = step4(s4_b[1]);
                    let d2_out0 = dn23.step(o0, o1);
                    let d2_out1 = dn23.step(o2, o3);
                    dn63.step_with_table(d2_out0, d2_out1, 1)
                }
            };
            if m >= 2 * n {
                let ang = omega * (m as f64);
                re += f64::from(y_lr[0]) * ang.cos();
                im -= f64::from(y_lr[0]) * ang.sin();
            }
        }
        let measured = im.atan2(re);
        let expected = -(mode.core_pdc_1x() as f64) * omega;
        let diff = (measured - expected + core::f64::consts::PI)
            .rem_euclid(2.0 * core::f64::consts::PI)
            - core::f64::consts::PI;
        diff.abs().to_degrees()
    }

    /// verify[dsp.op-n.polyadaa.linear-residual]
    /// verify[dsp.op-n.core.interblock-tiles]
    /// verify[dsp.op-n.commuted.causality]
    #[test]
    fn test_strip_v5_0deg_group_delay_across_lin_mix_1x_live2x_master4x() {
        for mode in [
            StripCoreMode::Bypass1x,
            StripCoreMode::Live2x,
            StripCoreMode::Master4x,
        ] {
            for &use_l2 in &[false, true] {
                for &lin_mix in &[0.0_f32, 0.5, 1.0] {
                    let err_deg = measure_group_delay_phase_err_deg(mode, lin_mix, use_l2);
                    assert!(
                        err_deg < 1.0e-3,
                        "Strip group-delay skew mode={mode:?} use_l2={use_l2} lin_mix={lin_mix}: err_deg={err_deg}"
                    );
                }
            }
        }
    }

    fn measure_strip_tone_gain_db(
        is_master: bool,
        host_sr_hz: f32,
        freq_hz: f32,
        lin_mix: f32,
        use_l2: bool,
    ) -> f64 {
        let mut params = StripParamsV5::<GpuVec4>::identity_bypass();
        // AlgADAA1 small-signal slope is 1.5 * drive; drive = 2/3 gives exact 0 dB unity slope
        // so L_2, L_4, and all lin_mix in [0, 1] share identical 0.000 dB small-signal gain.
        for c in 0..4 {
            params.cells[c].s.drive = GpuVec4::splat(2.0 / 3.0);
            params.cells[c].s.lin_mix = GpuVec4::splat(lin_mix);
        }
        if use_l2 {
            params.w_ro = [[0.0; 24]; 2];
            params.w_ro[0][0] = 1.0;
            params.w_ro[0][4] = 2.0;
            params.w_ro[0][8] = 1.0;
            params.w_ro[1] = params.w_ro[0];
        }
        let bracket = os_rate_bracket_from_sr_hz(host_sr_hz);
        let live_tbl = decim47_live_table_index(bracket).min(DECIM47_TABLE_COUNT - 1);
        let master_tbl = decim63_master_table_index(bracket);
        let sharp_tbl = sharp3_table_index(bracket);

        let mut st = StripHotStateStereo8::<InterleavedStereo8<GpuVec4>>::zero();
        let mut b2 = StripMasterBox2StateStereo8::<InterleavedStereo8<GpuVec4>>::zero();
        let mut up31 = HbFir31UpsamplerStereo::new();
        let mut dn47 = Decim47Downsampler2Ch::new();
        let mut up63 = HbFir63UpsamplerStereo::new();
        let mut up23 = HbFir23UpsamplerStereo::new();
        let mut dn23 = HbFir23Downsampler2Ch::new();
        let mut dn63 = Decim63Downsampler2Ch::new();
        let mut sharp3 = Sharpener3Stereo::new();
        let mut z1_2x = [0.0_f32; 2];

        let warmup = 192_usize;
        let meas = 1024_usize;
        let k_bin = (f64::from(freq_hz) * (meas as f64) / f64::from(host_sr_hz))
            .floor()
            .max(1.0);
        let omega = 2.0 * core::f64::consts::PI * k_bin / (meas as f64);
        let amp = 1.0e-3_f32;
        let mut re = 0.0_f64;
        let mut im = 0.0_f64;
        for m in 0..(warmup + meas) {
            let x = amp * (omega * (m as f64)).cos() as f32;
            let y_lr = if host_sr_hz >= 300_000.0 {
                let y = step_strip_v5_stereo8(
                    [x, x],
                    InterleavedStereo8::zero(),
                    InterleavedStereo8::zero(),
                    StripCoreMode::Bypass1x,
                    &mut st,
                    None,
                    &params,
                )
                .out;
                sharp3.step_with_table(y, sharp_tbl)
            } else if !is_master {
                let subs = up31.step([x, x]);
                let o0 = step_strip_v5_stereo8(
                    subs[0],
                    InterleavedStereo8::zero(),
                    InterleavedStereo8::zero(),
                    StripCoreMode::Live2x,
                    &mut st,
                    None,
                    &params,
                )
                .out;
                let o1 = step_strip_v5_stereo8(
                    subs[1],
                    InterleavedStereo8::zero(),
                    InterleavedStereo8::zero(),
                    StripCoreMode::Live2x,
                    &mut st,
                    None,
                    &params,
                )
                .out;
                dn47.step_with_table(o0, o1, live_tbl)
            } else if host_sr_hz <= 100_000.0 {
                let s2 = up63.step([x, x]);
                let d2_0 = z1_2x;
                let d2_1 = s2[0];
                z1_2x = s2[1];
                let s4_a = up23.step(d2_0);
                let s4_b = up23.step(d2_1);
                let mut step4 = |sub: [f32; 2]| {
                    step_strip_v5_stereo8(
                        sub,
                        InterleavedStereo8::zero(),
                        InterleavedStereo8::zero(),
                        StripCoreMode::Master4x,
                        &mut st,
                        Some(&mut b2),
                        &params,
                    )
                    .out
                };
                let o0 = step4(s4_a[0]);
                let o1 = step4(s4_a[1]);
                let o2 = step4(s4_b[0]);
                let o3 = step4(s4_b[1]);
                dn63.step_with_table(dn23.step(o0, o1), dn23.step(o2, o3), master_tbl)
            } else {
                let s2 = up63.step([x, x]);
                let o0 = step_strip_v5_stereo8(
                    s2[0],
                    InterleavedStereo8::zero(),
                    InterleavedStereo8::zero(),
                    StripCoreMode::Live2x,
                    &mut st,
                    None,
                    &params,
                )
                .out;
                let o1 = step_strip_v5_stereo8(
                    s2[1],
                    InterleavedStereo8::zero(),
                    InterleavedStereo8::zero(),
                    StripCoreMode::Live2x,
                    &mut st,
                    None,
                    &params,
                )
                .out;
                dn63.step_with_table(o0, o1, master_tbl)
            };
            if m >= warmup {
                let ang = omega * (m as f64);
                re += f64::from(y_lr[0]) * ang.cos();
                im -= f64::from(y_lr[0]) * ang.sin();
            }
        }
        let mag = (2.0 * re.hypot(im)) / ((meas as f64) * f64::from(amp));
        20.0 * mag.log10()
    }

    /// verify[arch.bounce.oversampling]
    /// verify[dsp.op-n.polyadaa.linear-residual]
    #[test]
    fn test_active_strip_single_weight_multirate_passband_parity_under_0_06_db() {
        let rates = [
            44_100.0_f32,
            48_000.0,
            88_200.0,
            96_000.0,
            176_400.0,
            192_000.0,
            352_800.0,
            384_000.0,
        ];
        let freqs = [1_000.0_f32, 8_000.0, 14_000.0, 18_000.0, 19_500.0, 20_000.0];
        for &freq in &freqs {
            let mut min_db = f64::INFINITY;
            let mut max_db = f64::NEG_INFINITY;
            for &sr in &rates {
                for &is_master in &[false, true] {
                    let g_l4_lin0 = measure_strip_tone_gain_db(is_master, sr, freq, 0.0, false);
                    let g_l4_lin05 = measure_strip_tone_gain_db(is_master, sr, freq, 0.5, false);
                    let g_l4_lin1 = measure_strip_tone_gain_db(is_master, sr, freq, 1.0, false);
                    let g_l2_lin0 = measure_strip_tone_gain_db(is_master, sr, freq, 0.0, true);
                    let g_l2_lin1 = measure_strip_tone_gain_db(is_master, sr, freq, 1.0, true);
                    assert!(
                        (g_l4_lin0 - g_l4_lin1).abs() < 0.005
                            && (g_l4_lin0 - g_l4_lin05).abs() < 0.005,
                        "lin_mix mismatch sr={sr} master={is_master} f={freq}: {g_l4_lin0:.4} vs {g_l4_lin05:.4} vs {g_l4_lin1:.4}"
                    );
                    assert!(
                        (g_l4_lin0 - g_l2_lin0).abs() < 0.005
                            && (g_l4_lin1 - g_l2_lin1).abs() < 0.005,
                        "L2 vs L4 mismatch sr={sr} master={is_master} f={freq}: L4={g_l4_lin0:.4} L2={g_l2_lin0:.4}"
                    );
                    for g in [g_l4_lin0, g_l4_lin05, g_l4_lin1, g_l2_lin0, g_l2_lin1] {
                        assert!(
                            g.abs() < 0.035,
                            "passband flatness exceeded 0.035 dB sr={sr} master={is_master} f={freq}: {g:.4} dB"
                        );
                        min_db = min_db.min(g);
                        max_db = max_db.max(g);
                    }
                }
            }
            assert!(
                (max_db - min_db) < 0.055,
                "pairwise multirate delta at {freq} Hz exceeded 0.055 dB: {:.5} dB",
                max_db - min_db
            );
        }
    }

    /// verify[arch.topology.io-router]
    /// verify[dsp.router.stereo-link-detector]
    /// verify[dsp.op-n.commuted.dc-equilibrium]
    #[test]
    fn test_strip_v5_ms_projection_stereo_link_aux_key_ducking_and_zero_dc() {
        let mut p = StripParamsV5::<GpuVec4>::identity_bypass();
        p.cells[0].s.drive = GpuVec4::splat(3.5);
        p.cells[0].s.g_even = GpuVec4::splat(0.5);
        p.cells[0].s.lin_mix = GpuVec4::splat(0.2);
        let mut st = StripHotStateStereo8::<InterleavedStereo8<GpuVec4>>::zero();
        let step0 = step_strip_v5_stereo8(
            [0.0, 0.0],
            InterleavedStereo8::zero(),
            InterleavedStereo8::zero(),
            StripCoreMode::Live2x,
            &mut st,
            None,
            &p,
        );
        assert_eq!(step0.out[0].to_bits(), 0);
        assert_eq!(step0.out[1].to_bits(), 0);

        // Pure Mid (w_in_side == 0) vs Pure Side (w_in_mid == 0).
        let x_m = project_ms_strip_input_stereo8::<InterleavedStereo8<GpuVec4>>(
            [0.8, -0.8],
            GpuVec4::from_array([1.0, 0.0, 0.0, 0.0]),
            GpuVec4::zero(),
        );
        assert_eq!(x_m.left.to_array(), [0.0; 4]);
        assert_eq!(x_m.right.to_array(), [0.0; 4]);
        let x_s = project_ms_strip_input_stereo8::<InterleavedStereo8<GpuVec4>>(
            [0.6, 0.6],
            GpuVec4::zero(),
            GpuVec4::from_array([1.0, 0.0, 0.0, 0.0]),
        );
        assert_eq!(x_s.left.to_array(), [0.0; 4]);
        assert_eq!(x_s.right.to_array(), [0.0; 4]);

        // Stereo-link (w_in_side == w_in_mid, stereo_link == 1.0): L-only input -> 0 ULP R output.
        let mut p_link = StripParamsV5::<GpuVec4>::identity_bypass();
        p_link.cells[0].d = DynDParams4 {
            alpha: GpuVec4::splat(0.5),
            beta_signed: GpuVec4::zero(),
            beta_rect: GpuVec4::splat(1.0),
            stereo_link: GpuVec4::splat(1.0),
            vca: UnifiedLogKneeVcaParamsVec4::from_scalar(&UnifiedLogKneeVcaParams {
                theta_lin: 0.01,
                c_knee: 0.01,
                l_scale: -4.0,
                slope: 1.5,
                b_makeup: 0.0,
            }),
            w_p: GpuVec4::zero(),
            b_dyn: GpuVec4::zero(),
        };
        let mut st_link = StripHotStateStereo8::<InterleavedStereo8<GpuVec4>>::zero();
        for _ in 0..16 {
            let out = step_strip_v5_stereo8(
                [0.9, 0.0],
                InterleavedStereo8::zero(),
                InterleavedStereo8::zero(),
                StripCoreMode::Live2x,
                &mut st_link,
                None,
                &p_link,
            );
            assert_eq!(out.out[1].to_bits(), 0, "0-ULP L->R crosstalk required");
        }

        // R -> L Aux-Key sidechain ducking via w_in_side == -w_in_mid + stereo_link == 1.0.
        let mut p_aux = p_link;
        p_aux.w_in_mid = GpuVec4::from_array([1.0, 0.0, 0.0, 0.0]);
        p_aux.w_in_side = GpuVec4::from_array([-1.0, 0.0, 0.0, 0.0]);
        let mut st_quiet = StripHotStateStereo8::<InterleavedStereo8<GpuVec4>>::zero();
        let mut st_keyed = StripHotStateStereo8::<InterleavedStereo8<GpuVec4>>::zero();
        let mut y_quiet = 0.0_f32;
        let mut y_keyed = 0.0_f32;
        for _ in 0..32 {
            y_quiet = step_strip_v5_stereo8(
                [0.2, 0.0],
                InterleavedStereo8::zero(),
                InterleavedStereo8::zero(),
                StripCoreMode::Bypass1x,
                &mut st_quiet,
                None,
                &p_aux,
            )
            .out[1];
            y_keyed = step_strip_v5_stereo8(
                [0.2, 2.0],
                InterleavedStereo8::zero(),
                InterleavedStereo8::zero(),
                StripCoreMode::Bypass1x,
                &mut st_keyed,
                None,
                &p_aux,
            )
            .out[1];
        }
        assert!(
            y_keyed.abs() < 0.5 * y_quiet.abs(),
            "R->L Aux-Key ducking must attenuate program: quiet={y_quiet}, keyed={y_keyed}"
        );
    }

    proptest! {
        #[test]
        fn prop_strip_v5_chunk_0ulp_mono_stereo_parity_and_extreme_rails(
            u_chunk in prop::array::uniform8(-1.0e9_f32..1.0e9_f32),
            link in 0.0_f32..=1.0_f32,
        ) {
            let mut p = StripParamsV5::<GpuVec4>::identity_bypass();
            p.w_in_mid = GpuVec4::from_array([0.8, -0.4, 0.6, 0.3]);
            p.w_in_side = GpuVec4::from_array([0.5, 0.2, -0.7, 0.4]);
            for c in 0..4 {
                p.cells[c].m = MixMParams::from_delta_contractive(
                    [
                        [0.05, -0.02, 0.01, 0.0],
                        [0.02, 0.04, -0.01, 0.02],
                        [-0.01, 0.02, 0.03, -0.02],
                        [0.0, -0.02, 0.02, 0.04],
                    ],
                    0.0,
                );
                p.cells[c].d.stereo_link = GpuVec4::splat(link);
                p.cells[c].d.alpha = GpuVec4::splat(0.75);
                p.cells[c].d.beta_rect = GpuVec4::splat(0.5);
                p.cells[c].s.drive = GpuVec4::splat(2.0);
                p.cells[c].s.g_even = GpuVec4::splat(0.25);
                p.cells[c].s.lin_mix = GpuVec4::splat(0.35);
            }
            p.g_strip = 0.85;

            let u_st = u_chunk.map(|v| [v, v]);
            let p_m = [GpuVec4::splat(0.1); 8];
            let p_s = [InterleavedStereo8::<GpuVec4>::splat(0.1); 8];
            let n1_m = [GpuVec4::zero(); 8];
            let n1_s = [InterleavedStereo8::<GpuVec4>::zero(); 8];

            let mut stm = StripHotStateMono4::<GpuVec4>::zero();
            let mut sts = StripHotStateStereo8::<InterleavedStereo8<GpuVec4>>::zero();
            let (out_m, d0_m) = run_strip_v5_chunk_mono4(
                &u_chunk,
                &p_m,
                &n1_m,
                StripCoreMode::Live2x,
                &mut stm,
                None,
                &p,
            );
            let (out_s, d0_s) = run_strip_v5_chunk_stereo8(
                &u_st,
                &p_s,
                &n1_s,
                StripCoreMode::Live2x,
                &mut sts,
                None,
                &p,
            );
            for i in 0..8 {
                prop_assert!(out_m[i].is_finite());
                prop_assert_eq!(out_m[i].to_bits(), out_s[i][0].to_bits());
                prop_assert_eq!(out_m[i].to_bits(), out_s[i][1].to_bits());
            }
            prop_assert_eq!(d0_m.to_array().map(f32::to_bits), d0_s.to_array().map(f32::to_bits));
        }
    }
}
