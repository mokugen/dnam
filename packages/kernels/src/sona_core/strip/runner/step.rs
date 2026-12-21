//! Single-subsample `SONA v5.0` `[L -> M -> D -> S] x 4 + [L_4 -> M_4 -> L_5]` strip step kernels
//! (`StereoVec8` 8-lane stereo and `KernelVec4` 4-lane mono `1 -> 1` fast path; `ADR-0030`,
//! `ref[dsp.op-n.core.interblock-tiles]`, `ref[dsp.op-n.core.stereo-simd]`,
//! `ref[dsp.op-m.kautz.coupled-form]`).
//!
//! Strictly `#![no_std]`, `#![forbid(unsafe_code)]`, zero `FDIV`/`FSQRT`/`IDIV`/`libm`, and
//! `spirv-unknown-naga-wgsl`-clean.

use crate::simd::{
    KernelVec4, SONA_V5_CELLS_PER_STRIP, SONA_V5_FEATURES_PER_STRIP, SONA_V5_L2_READOUT_OFFSET,
    SONA_V5_L4_READOUT_OFFSET, SONA_V5_L5_READOUT_OFFSET, StereoVec8, canonicalize_zero_f32_bits,
};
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
    StripCoreMode, StripHighwayInMono, StripHighwayInStereo, StripHotStateMono4,
    StripHotStateStereo8, StripMasterBox2StateMono4, StripMasterBox2StateStereo8, StripParamsV5,
    StripStepOutMono4, StripStepOutStereo8, project_mono_strip_highway_vec4,
    project_ms_strip_highway_stereo8,
};

#[inline(always)]
pub(super) fn dot8_fixed_tree<V: KernelVec4>(
    lp: V,
    bp: V,
    w: &[f32; SONA_V5_FEATURES_PER_STRIP],
    base: usize,
) -> f32 {
    let w_lp = V::from_array([w[base], w[base + 1], w[base + 2], w[base + 3]]);
    let w_bp = V::from_array([w[base + 4], w[base + 5], w[base + 6], w[base + 7]]);
    let acc = lp.mul(w_lp).fma(bp, w_bp).to_array();
    // Fixed balanced pair reduction tree for 0-ULP determinism across targets.
    (acc[0] + acc[1]) + (acc[2] + acc[3])
}

#[inline(always)]
pub(super) fn dot12_fixed_tree<V: KernelVec4>(
    lp: V,
    bp: V,
    hp: V,
    w: &[f32; SONA_V5_FEATURES_PER_STRIP],
    base: usize,
) -> f32 {
    let w_lp = V::from_array([w[base], w[base + 1], w[base + 2], w[base + 3]]);
    let w_bp = V::from_array([w[base + 4], w[base + 5], w[base + 6], w[base + 7]]);
    let w_hp = V::from_array([w[base + 8], w[base + 9], w[base + 10], w[base + 11]]);
    let acc = lp.mul(w_lp).fma(bp, w_bp).fma(hp, w_hp).to_array();
    // Fixed balanced pair reduction tree for 0-ULP determinism across targets.
    (acc[0] + acc[1]) + (acc[2] + acc[3])
}

/// Steps one stereo `SONA v5.0` `[L -> M -> D -> S] x 4 + [L_4 -> M_4 -> L_5]` strip by one core
/// subsample (`28` readout features, causal 3-source M/S Strip-Highway ingress `(u_in, s_core_<t, v_T)`;
/// `ref[dsp.op-n.core.interblock-tiles]`, `ref[dsp.op-m.kautz.coupled-form]`).
#[inline(always)]
#[must_use]
pub fn step_strip_v5_stereo8<S: StereoVec8>(
    highway: StripHighwayInStereo,
    p_carrier: S,
    mode: StripCoreMode,
    state: &mut StripHotStateStereo8<S>,
    mut master_box2: Option<&mut StripMasterBox2StateStereo8<S>>,
    params: &StripParamsV5<S::Half>,
) -> StripStepOutStereo8<S::Half> {
    let hwy_w = params.highway_weights();
    let mut x = project_ms_strip_highway_stereo8::<S>(highway, &hwy_w);
    let mut e_prev = S::zero();
    let mut d0_sym_env = S::Half::zero();
    let mut l2_ro_curr = [0.0_f32; 2];

    let mut c = 0_usize;
    while c < SONA_V5_CELLS_PER_STRIP {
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
            l2_ro_curr[0] = dot8_fixed_tree(lp_l, bp_l, &params.w_ro[0], SONA_V5_L2_READOUT_OFFSET);
            l2_ro_curr[1] = dot8_fixed_tree(lp_r, bp_r, &params.w_ro[1], SONA_V5_L2_READOUT_OFFSET);
        }
        let y_m = step_mix_m_stereo8(y_l, &cell.m);
        let (y_d, e_c) = step_dyn_d_stereo8(y_m, p_carrier, &mut state.d_env[c], &cell.d);
        if c == 0 {
            d0_sym_env = dyn_d_stereo_sym_env(e_c);
        }
        let mut s_st = ShapeSStateStereo8 {
            adaa_prev: state.s_adaa_prev[c],
            d_prev: state.s_d_prev[c],
            play_prev: state.s_play_prev[c],
        };
        let y_s = match (mode, master_box2.as_deref_mut()) {
            (StripCoreMode::Master4x, Some(b2)) => {
                step_shape_s_master4x_stereo8(y_d, &mut s_st, &mut b2.s_box2[c], &cell.s)
            }
            _ => step_shape_s_stereo8(y_d, &mut s_st, &cell.s),
        };
        state.s_adaa_prev[c] = s_st.adaa_prev;
        state.s_d_prev[c] = s_st.d_prev;
        state.s_play_prev[c] = s_st.play_prev;
        x = y_s;
        e_prev = e_c;
        c += 1;
    }

    // Coupled post-S_3 zero-delay modal tail: L_4 -> M_4 -> L_5.
    let (y_l4, l4_out) = step_tpt_svf_ltv_folded_stereo8(
        x,
        e_prev,
        p_carrier,
        &mut state.l_s1[4],
        &mut state.l_s2[4],
        &params.l4,
        &params.l4_tone,
    );
    let (lp4_l, lp4_r) = l4_out.lp.into_lr();
    let (bp4_l, bp4_r) = l4_out.bp.into_lr();
    let l4_ro_l = dot8_fixed_tree(lp4_l, bp4_l, &params.w_ro[0], SONA_V5_L4_READOUT_OFFSET);
    let l4_ro_r = dot8_fixed_tree(lp4_r, bp4_r, &params.w_ro[1], SONA_V5_L4_READOUT_OFFSET);

    let u_l5 = step_mix_m_stereo8(y_l4, &params.m4);
    let l5_out = step_tpt_svf_ltv_stereo8(
        u_l5,
        e_prev,
        p_carrier,
        &mut state.l_s1[5],
        &mut state.l_s2[5],
        &params.l5,
    );
    let (lp5_l, lp5_r) = l5_out.lp.into_lr();
    let (bp5_l, bp5_r) = l5_out.bp.into_lr();
    let (hp5_l, hp5_r) = l5_out.hp.into_lr();
    let l5_ro_l = dot12_fixed_tree(
        lp5_l,
        bp5_l,
        hp5_l,
        &params.w_ro[0],
        SONA_V5_L5_READOUT_OFFSET,
    );
    let l5_ro_r = dot12_fixed_tree(
        lp5_r,
        bp5_r,
        hp5_r,
        &params.w_ro[1],
        SONA_V5_L5_READOUT_OFFSET,
    );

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
    let s_core_out = [
        canonicalize_zero_f32_bits(g * ((l2_aligned[0] + l4_ro_l) + l5_ro_l)),
        canonicalize_zero_f32_bits(g * ((l2_aligned[1] + l4_ro_r) + l5_ro_r)),
    ];
    StripStepOutStereo8 {
        s_core_out,
        d0_sym_env,
    }
}

/// Steps one 4-lane mono `1 -> 1` `SONA v5.0` strip by one core subsample (`0-ULP` parity with
/// [`step_strip_v5_stereo8`] when all 3 highway inputs are centered, `ms_couple == 0`, and
/// `w_ro[0] == w_ro[1]`, `REQ-7.4`).
#[inline(always)]
#[must_use]
pub fn step_strip_v5_mono4<V: KernelVec4>(
    highway: StripHighwayInMono,
    p_carrier: V,
    mode: StripCoreMode,
    state: &mut StripHotStateMono4<V>,
    mut master_box2: Option<&mut StripMasterBox2StateMono4<V>>,
    params: &StripParamsV5<V>,
) -> StripStepOutMono4<V> {
    let hwy_w = params.highway_weights();
    let mut x = project_mono_strip_highway_vec4(highway, &hwy_w);
    let mut e_prev = V::zero();
    let mut d0_env = V::zero();
    let mut l2_ro_curr = 0.0_f32;

    let mut c = 0_usize;
    while c < SONA_V5_CELLS_PER_STRIP {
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
            l2_ro_curr = dot8_fixed_tree(
                l_out.lp,
                l_out.bp,
                &params.w_ro[0],
                SONA_V5_L2_READOUT_OFFSET,
            );
        }
        let y_m = step_mix_m_vec4(y_l, &cell.m.cols);
        let (y_d, e_c) = step_dyn_d_vec4(y_m, p_carrier, &mut state.d_env[c], &cell.d);
        if c == 0 {
            d0_env = e_c;
        }
        let mut s_st = ShapeSStateMono4 {
            adaa_prev: state.s_adaa_prev[c],
            d_prev: state.s_d_prev[c],
            play_prev: state.s_play_prev[c],
        };
        let y_s = match (mode, master_box2.as_deref_mut()) {
            (StripCoreMode::Master4x, Some(b2)) => {
                step_shape_s_master4x_vec4(y_d, &mut s_st, &mut b2.s_box2[c], &cell.s)
            }
            _ => step_shape_s_vec4(y_d, &mut s_st, &cell.s),
        };
        state.s_adaa_prev[c] = s_st.adaa_prev;
        state.s_d_prev[c] = s_st.d_prev;
        state.s_play_prev[c] = s_st.play_prev;
        x = y_s;
        e_prev = e_c;
        c += 1;
    }

    let (y_l4, l4_out) = step_tpt_svf_ltv_folded_vec4(
        x,
        e_prev,
        p_carrier,
        &mut state.l_s1[4],
        &mut state.l_s2[4],
        &params.l4,
        &params.l4_tone,
    );
    let l4_ro = dot8_fixed_tree(
        l4_out.lp,
        l4_out.bp,
        &params.w_ro[0],
        SONA_V5_L4_READOUT_OFFSET,
    );

    let u_l5 = step_mix_m_vec4(y_l4, &params.m4.cols);
    let l5_out = step_tpt_svf_ltv_vec4(
        u_l5,
        e_prev,
        p_carrier,
        &mut state.l_s1[5],
        &mut state.l_s2[5],
        &params.l5,
    );
    let l5_ro = dot12_fixed_tree(
        l5_out.lp,
        l5_out.bp,
        l5_out.hp,
        &params.w_ro[0],
        SONA_V5_L5_READOUT_OFFSET,
    );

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
        s_core_out: canonicalize_zero_f32_bits(g * ((l2_aligned + l4_ro) + l5_ro)),
        d0_env,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simd::{
        FULL_V5_SPEC, GpuVec4, InterleavedStereo8, LITE_V5_SPEC, PRO_V5_SPEC, ULTRA_V5_SPEC,
    };
    use crate::sona_core::strip::mix_m::MixMParams;
    use crate::sona_core::tpt_svf::{
        SonaToneFolded3, TptSvfLtvParams4, prewarp_tan_pi_f_over_fs_f32,
    };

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
    /// verify[dsp.op-m.recurrence.stereo-simd]
    /// verify[arch.tiers.state-ram]
    #[test]
    fn test_coupled_l4_m4_l5_modal_tail_gram_orthogonality_and_z_stage_sweep_passivity() {
        assert_eq!(LITE_V5_SPEC.post_s3_modal_biquads_per_ch(), 8);
        assert_eq!(FULL_V5_SPEC.post_s3_modal_biquads_per_ch(), 16);
        assert_eq!(PRO_V5_SPEC.post_s3_modal_biquads_per_ch(), 32);
        assert_eq!(ULTRA_V5_SPEC.post_s3_modal_biquads_per_ch(), 64);

        let rates_hz = [44_100.0_f64, 48_000.0, 96_000.0, 192_000.0, 384_000.0];
        let k4 = GpuVec4::from_array([0.28, 0.42, 0.55, 0.36]);
        let k5 = GpuVec4::from_array([0.32, 0.48, 0.60, 0.40]);

        for &fs in &rates_hz {
            let f_lo = 90.0_f64;
            let f_hi = 11_000.0_f64.min(0.42 * fs);
            let mut g_all = [0.0_f32; 8];
            for (j, dst) in g_all.iter_mut().enumerate() {
                let fc = f_lo * (f_hi / f_lo).powf((j as f64) / 7.0);
                *dst = prewarp_tan_pi_f_over_fs_f32((fc / fs) as f32);
            }
            let l4 = TptSvfLtvParams4::lti(
                GpuVec4::from_array([g_all[0], g_all[2], g_all[4], g_all[6]]),
                k4,
            );
            let l4_tone = SonaToneFolded3::allpass_from_k(k4);
            let m4 = MixMParams {
                cols: [
                    [0.5, -0.5, 0.5, -0.5],
                    [0.5, 0.5, -0.5, -0.5],
                    [0.5, -0.5, -0.5, 0.5],
                    [0.5, 0.5, 0.5, 0.5],
                ],
                ms_couple: 0.0,
            };
            let l5 = TptSvfLtvParams4::lti(
                GpuVec4::from_array([g_all[1], g_all[3], g_all[5], g_all[7]]),
                k5,
            );

            let n_samp = (0.16 * fs) as usize;
            let mut gram = [[0.0_f64; 16]; 16];
            let mut y_l4_energy = 0.0_f64;
            let mut u_l5_energy = 0.0_f64;

            // Evaluate the 4-lane MIMO controllability Gramian across canonical basis impulses e_0..e_3
            // with full Hadamard M_4 mixing: by Cauchy's Residue Theorem, all 16 [LP_4, BP_4, LP_5, BP_5]
            // coupled modal basis functions are mutually orthogonal (normalized Gram == I_16, cond ~ 1.00).
            for q_basis in 0..4 {
                let mut s1_4 = InterleavedStereo8::<GpuVec4>::zero();
                let mut s2_4 = InterleavedStereo8::<GpuVec4>::zero();
                let mut s1_5 = InterleavedStereo8::<GpuVec4>::zero();
                let mut s2_5 = InterleavedStereo8::<GpuVec4>::zero();
                let mut s1_4_m = GpuVec4::zero();
                let mut s2_4_m = GpuVec4::zero();
                let mut s1_5_m = GpuVec4::zero();
                let mut s2_5_m = GpuVec4::zero();

                for n in 0..n_samp {
                    let mut imp_arr = [0.0_f32; 4];
                    if n == 0 {
                        imp_arr[q_basis] = 1.0;
                    }
                    let imp_v = GpuVec4::from_array(imp_arr);
                    let x_st = InterleavedStereo8::from_lr(imp_v, imp_v);
                    let (y4_st, out4_st) = step_tpt_svf_ltv_folded_stereo8(
                        x_st,
                        InterleavedStereo8::zero(),
                        InterleavedStereo8::zero(),
                        &mut s1_4,
                        &mut s2_4,
                        &l4,
                        &l4_tone,
                    );
                    let u5_st = step_mix_m_stereo8(y4_st, &m4);
                    let out5_st = step_tpt_svf_ltv_stereo8(
                        u5_st,
                        InterleavedStereo8::zero(),
                        InterleavedStereo8::zero(),
                        &mut s1_5,
                        &mut s2_5,
                        &l5,
                    );

                    if q_basis == 0 && n < 32 {
                        let (y4_m, out4_m) = step_tpt_svf_ltv_folded_vec4(
                            imp_v,
                            GpuVec4::zero(),
                            GpuVec4::zero(),
                            &mut s1_4_m,
                            &mut s2_4_m,
                            &l4,
                            &l4_tone,
                        );
                        let u5_m = step_mix_m_vec4(y4_m, &m4.cols);
                        let out5_m = step_tpt_svf_ltv_vec4(
                            u5_m,
                            GpuVec4::zero(),
                            GpuVec4::zero(),
                            &mut s1_5_m,
                            &mut s2_5_m,
                            &l5,
                        );
                        assert_eq!(
                            out4_st.lp.left.to_array().map(f32::to_bits),
                            out4_m.lp.to_array().map(f32::to_bits)
                        );
                        assert_eq!(
                            out5_st.hp.right.to_array().map(f32::to_bits),
                            out5_m.hp.to_array().map(f32::to_bits)
                        );
                    }

                    for lane in 0..4 {
                        let y4v = f64::from(y4_st.left.to_array()[lane]);
                        let u5v = f64::from(u5_st.left.to_array()[lane]);
                        y_l4_energy += y4v * y4v;
                        u_l5_energy += u5v * u5v;
                    }

                    let lp4 = out4_st.lp.left.to_array();
                    let bp4 = out4_st.bp.left.to_array();
                    let lp5 = out5_st.lp.left.to_array();
                    let bp5 = out5_st.bp.left.to_array();
                    let mut phi = [0.0_f64; 16];
                    for j in 0..4 {
                        phi[2 * j] = f64::from(lp4[j]);
                        phi[2 * j + 1] = f64::from(bp4[j]);
                        phi[8 + 2 * j] = f64::from(lp5[j]);
                        phi[8 + 2 * j + 1] = f64::from(bp5[j]);
                    }
                    for r in 0..16 {
                        for c in r..16 {
                            gram[r][c] += phi[r] * phi[c];
                        }
                    }
                }
            }

            // Unitary all-pass L_4 + orthogonal Hadamard M_4 preserves 4-basis impulse energy (== 4.0).
            assert!(
                (y_l4_energy - 4.0).abs() < 8.0e-3,
                "fs={fs} y_l4_energy={y_l4_energy}"
            );
            assert!(
                (u_l5_energy - 4.0).abs() < 8.0e-3,
                "fs={fs} u_l5_energy={u_l5_energy}"
            );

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
                eigs[0] > 0.80 && cond < 1.5,
                "ill-conditioned [L_4 -> M_4 -> L_5] Kautz Gram at fs={fs}: min_eig={}, max_eig={}, cond={cond}",
                eigs[0],
                eigs[15]
            );
        }

        // Uninputted 3 kHz z_stage frequency sweep across L_4 and L_5 strictly contracts state energy.
        let mut s1 = GpuVec4::from_array([0.8, -0.6, 0.5, -0.7]);
        let mut s2 = GpuVec4::from_array([-0.4, 0.7, -0.9, 0.3]);
        let energy_vec4 = |a: GpuVec4, b: GpuVec4| -> f64 {
            a.to_array()
                .iter()
                .zip(b.to_array().iter())
                .map(|(&x, &y)| f64::from(x) * f64::from(x) + f64::from(y) * f64::from(y))
                .sum()
        };
        let mut prev_e = energy_vec4(s1, s2);
        let mut base_p = StripParamsV5::<GpuVec4>::identity_bypass();
        base_p.l5 = TptSvfLtvParams4::lti(
            GpuVec4::from_array([0.05, 0.15, 0.35, 0.75]),
            GpuVec4::splat(0.05),
        );
        for tick in 0..32 {
            let mut p_tick = base_p;
            let oct = 1.5 * ((tick as f32) * 0.35).sin();
            p_tick.apply_l_z_stage_octaves(&[
                GpuVec4::zero(),
                GpuVec4::zero(),
                GpuVec4::zero(),
                GpuVec4::zero(),
                GpuVec4::splat(oct),
                GpuVec4::splat(-oct),
            ]);
            let _ = step_tpt_svf_ltv_vec4(
                GpuVec4::zero(),
                GpuVec4::zero(),
                GpuVec4::zero(),
                &mut s1,
                &mut s2,
                &p_tick.l5,
            );
            let next_e = energy_vec4(s1, s2);
            assert!(
                next_e <= prev_e + 1.0e-7,
                "z_stage sweep non-contractive at tick={tick}: {next_e} > {prev_e}"
            );
            prev_e = next_e;
        }
    }

    #[test]
    fn test_step_strip_v5_3source_highway_mono_stereo_0ulp() {
        let mut p = StripParamsV5::<GpuVec4>::identity_bypass();
        p.w_in_mid = GpuVec4::from_array([0.75, -0.35, 0.45, 0.25]);
        p.w_in_side = GpuVec4::from_array([-0.55, 0.4, -0.3, 0.6]);
        p.w_hwy_mid = GpuVec4::from_array([0.4, 0.3, -0.5, 0.2]);
        p.w_hwy_side = GpuVec4::from_array([-0.25, 0.35, 0.45, -0.2]);
        p.w_vt_mid = GpuVec4::from_array([-0.3, 0.5, 0.2, -0.4]);
        p.w_vt_side = GpuVec4::from_array([0.45, -0.3, 0.25, 0.35]);
        p.l4_tone = SonaToneFolded3::allpass_from_k(p.l4.k_base);
        p.m4 = MixMParams::from_delta_contractive(
            [
                [-0.1, 0.05, -0.03, 0.02],
                [0.04, -0.12, 0.02, -0.01],
                [-0.02, 0.03, -0.08, 0.04],
                [0.01, -0.02, 0.03, -0.1],
            ],
            0.0,
        );
        for f in 0..SONA_V5_FEATURES_PER_STRIP {
            let v = 0.05 * ((f % 7) as f32 - 3.0);
            p.w_ro[0][f] = v;
            p.w_ro[1][f] = v;
        }

        let mut stm = StripHotStateMono4::<GpuVec4>::zero();
        let mut sts = StripHotStateStereo8::<InterleavedStereo8<GpuVec4>>::zero();
        for &(u, s_lt, vt) in &[
            (0.0_f32, 0.0_f32, 0.0_f32),
            (-0.0, -0.0, -0.0),
            (0.35, -0.22, 0.14),
            (-0.42, 0.31, -0.19),
            (0.18, 0.09, 0.27),
        ] {
            let om = step_strip_v5_mono4(
                StripHighwayInMono {
                    u_in: u,
                    s_core_lt: s_lt,
                    v_t: vt,
                },
                GpuVec4::splat(0.1),
                StripCoreMode::Live2x,
                &mut stm,
                None,
                &p,
            );
            let os = step_strip_v5_stereo8(
                StripHighwayInStereo {
                    u_in: [u, u],
                    s_core_lt: [s_lt, s_lt],
                    v_t: [vt, vt],
                },
                InterleavedStereo8::splat(0.1),
                StripCoreMode::Live2x,
                &mut sts,
                None,
                &p,
            );
            assert_eq!(om.s_core_out.to_bits(), os.s_core_out[0].to_bits());
            assert_eq!(om.s_core_out.to_bits(), os.s_core_out[1].to_bits());
        }
    }
}
