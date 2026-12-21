//! Stage-Major register-pinned 4-lane mono (`KernelVec4`) `SONA v5.0` strip micro-chunk runner
//! (`0-ULP` bit-identical to `M` sequential [`super::step_strip_v5_mono4`] calls and to
//! [`super::chunk_fast::run_strip_v5_chunk_stereo8_inner`] on centered mono inputs; `ADR-0030`,
//! `REQ-7.4`).
//!
//! Strictly `#![no_std]`, `#![forbid(unsafe_code)]`, zero `FDIV`/`FSQRT`/`IDIV`/`libm`, and
//! `spirv-unknown-naga-wgsl`-clean.

mod linear_l;

use crate::simd::{KernelVec4, SONA_V5_L2_READOUT_OFFSET, SONA_V5_L4_READOUT_OFFSET};
use crate::sona_core::paralru::soft_rect_quartic_vec4;
use crate::sona_core::poly_adaa::{
    eval_alg_adaa1_with_wavefolder_cached_vec4, prepare_alg_adaa1_endpoint_vec4,
    scrub_clamped_alg_endpoint_vec4,
};
use crate::sona_core::strip::dyn_d::{
    DYN_D_SAFETY_RAIL, DynDParams4, MAX_DYN_D_CARRIER,
    eval_unified_log_knee_vca_lanes_preclamped_vec4, smooth_full_wave_rect_vec4,
};
use crate::sona_core::strip::shape_s::{
    SHAPE_S_SAFETY_RAIL, ShapeSMasterBox2StateMono4, ShapeSParams4, step_play_hyst_vec4,
};

use super::types::{
    StripCoreMode, StripHighwayChunkMono, StripHighwayInMono, StripHotStateMono4,
    StripMasterBox2StateMono4, StripParamsV5, project_mono_strip_highway_vec4,
};
use linear_l::{L5ReadoutInputsMono, run_folded_l_stage_mono4, run_l5_readout_mono4};

#[inline(always)]
fn run_cell_m_mono4<V: KernelVec4, const M: usize>(x_buf: &mut [V; M], cols: &[[f32; 4]; 4]) {
    let c0 = V::load(&cols[0]);
    let c1 = V::load(&cols[1]);
    let c2 = V::load(&cols[2]);
    let c3 = V::load(&cols[3]);
    let mut m = 0_usize;
    while m < M {
        let x_c = x_buf[m].flush_recursive_state();
        x_buf[m] = c0
            .mul_lane::<0>(x_c)
            .fma_lane::<1>(c1, x_c)
            .add(c2.mul_lane::<2>(x_c).fma_lane::<3>(c3, x_c))
            .flush_recursive_state();
        m += 1;
    }
}

#[inline(always)]
fn run_cell_d_mono4<V: KernelVec4, const M: usize, const ACCUM_D0: bool>(
    x_buf: &mut [V; M],
    e_buf: &mut [V; M],
    p_carrier: &[V; M],
    e_state: &mut V,
    params: &DynDParams4<V>,
) -> (V, V) {
    let p = params.clamped();
    let zero = V::zero();
    let one = V::splat(1.0);
    let rail = V::splat(DYN_D_SAFETY_RAIL);
    let neg_rail = V::splat(-DYN_D_SAFETY_RAIL);
    let max_car = V::splat(MAX_DYN_D_CARRIER);
    let neg_max_car = V::splat(-MAX_DYN_D_CARRIER);
    let one_m_alpha = one.sub(p.alpha);

    let vca_idle = p.vca.slope.abs().all_le(zero) && p.vca.b_makeup.abs().all_le(zero);
    let w_p_zero = p.w_p.abs().all_le(zero);
    let b_dyn_zero = p.b_dyn.abs().all_le(zero);
    let delta_zero = p.delta_alpha.all_le(zero);

    let mut e = e_state.flush_recursive_state();
    let mut d0_last = zero;
    let mut d0_sum = zero;

    let mut m = 0_usize;
    while m < M {
        let u_c = x_buf[m].flush_recursive_state().clamp(neg_rail, rail);
        x_buf[m] = u_c;
        let r_rect = smooth_full_wave_rect_vec4(u_c);
        let drive = p.beta_signed.mul(u_c).fma(p.beta_rect, r_rect);
        let e_lin = p.alpha.mul(e).fma(one_m_alpha, drive);
        e = if delta_zero {
            e_lin.clamp(neg_rail, rail).flush_recursive_state()
        } else {
            let (phi, _) = soft_rect_quartic_vec4(drive.sub(e));
            e_lin
                .fma(p.delta_alpha, phi)
                .clamp(neg_rail, rail)
                .flush_recursive_state()
        };
        e_buf[m] = e;
        if ACCUM_D0 {
            d0_sum = d0_sum.add(e);
            d0_last = e;
        }
        m += 1;
    }
    *e_state = e;

    if vca_idle && w_p_zero && b_dyn_zero {
        return (d0_last, d0_sum);
    }

    let mut m2 = 0_usize;
    while m2 < M {
        let u_c = x_buf[m2];
        let en = e_buf[m2];
        let g = if vca_idle {
            one
        } else {
            eval_unified_log_knee_vca_lanes_preclamped_vec4(en, &p.vca)
        };
        let scaled = if w_p_zero {
            if vca_idle { u_c } else { g.mul(u_c) }
        } else {
            let p_c = p_carrier[m2]
                .flush_recursive_state()
                .clamp(neg_max_car, max_car);
            let am = one.fma(p.w_p, p_c);
            g.mul(am).mul(u_c)
        };
        x_buf[m2] = if b_dyn_zero {
            scaled.clamp(neg_rail, rail).flush_recursive_state()
        } else {
            scaled
                .fma(p.b_dyn, en)
                .clamp(neg_rail, rail)
                .flush_recursive_state()
        };
        m2 += 1;
    }

    (d0_last, d0_sum)
}

#[inline(always)]
fn run_cell_s_mono4<V: KernelVec4, const M: usize>(
    x_buf: &mut [V; M],
    mode: StripCoreMode,
    state_slots: (&mut V, &mut V, &mut V),
    box2_slot: Option<&mut ShapeSMasterBox2StateMono4<V>>,
    params: &ShapeSParams4<V>,
) {
    let (adaa_prev_slot, d_prev_slot, play_prev_slot) = state_slots;
    let p = params.clamped();
    let zero = V::zero();
    let one = V::splat(1.0);
    let half = V::splat(0.5);
    let quarter = V::splat(0.25);
    let rail = V::splat(SHAPE_S_SAFETY_RAIL);
    let neg_rail = V::splat(-SHAPE_S_SAFETY_RAIL);

    let one_m_lin = one.sub(p.lin_mix);
    let wf_zero = p.wf_mix.all_le(zero);
    let one_m_wf = one.sub(p.wf_mix);
    let hyst_zero = p.hyst_rho.mul(p.hyst_eta).all_le(zero);
    let is_master4x = matches!(mode, StripCoreMode::Master4x) && box2_slot.is_some();

    let mut d_prev = d_prev_slot.flush_recursive_state().clamp(neg_rail, rail);

    if !is_master4x && one_m_lin.all_le(zero) && hyst_zero {
        let mut m = 0_usize;
        while m < M {
            let d_c = x_buf[m].flush_recursive_state().clamp(neg_rail, rail);
            x_buf[m] = d_c.add(d_prev).mul(half).flush_recursive_state();
            d_prev = d_c;
            m += 1;
        }
        if M > 0 {
            *adaa_prev_slot = scrub_clamped_alg_endpoint_vec4(d_prev.mul(p.drive));
            *d_prev_slot = d_prev;
        }
        return;
    }

    let mut prev_ep = prepare_alg_adaa1_endpoint_vec4(*adaa_prev_slot);
    let mut play_prev = *play_prev_slot;
    let (mut nonlin_prev, mut d_prev2) = if let Some(b2) = box2_slot.as_deref() {
        (
            b2.nonlin_prev.flush_recursive_state(),
            b2.d_prev2.flush_recursive_state().clamp(neg_rail, rail),
        )
    } else {
        (zero, zero)
    };

    let mut m = 0_usize;
    while m < M {
        let d_c = x_buf[m].flush_recursive_state().clamp(neg_rail, rail);
        let r_raw = d_c.mul(p.drive);
        let r_eff = if hyst_zero {
            r_raw
        } else {
            step_play_hyst_vec4(
                scrub_clamped_alg_endpoint_vec4(r_raw),
                &mut play_prev,
                p.hyst_rho,
                p.hyst_eta,
                p.alpha_demag,
            )
        };
        let (odd, even, curr_ep) =
            eval_alg_adaa1_with_wavefolder_cached_vec4(prev_ep, r_eff, p.wf_mix, one_m_wf, wf_zero);
        let nonlin = odd.fma(p.g_even, even);
        if is_master4x {
            let box2 = nonlin.add(nonlin_prev).mul(half);
            nonlin_prev = nonlin.flush_recursive_state();
            let d_al = d_c.add(d_prev2).add(d_prev.add(d_prev)).mul(quarter);
            x_buf[m] = one_m_lin
                .mul(box2)
                .fma(p.lin_mix, d_al)
                .flush_recursive_state();
        } else {
            let d_al = d_c.add(d_prev).mul(half);
            x_buf[m] = one_m_lin
                .mul(nonlin)
                .fma(p.lin_mix, d_al)
                .flush_recursive_state();
        }
        prev_ep = curr_ep;
        d_prev2 = d_prev;
        d_prev = d_c;
        m += 1;
    }

    *adaa_prev_slot = prev_ep.r;
    *d_prev_slot = d_prev;
    *play_prev_slot = play_prev;
    if let Some(b2) = box2_slot
        && is_master4x
    {
        b2.nonlin_prev = nonlin_prev;
        b2.d_prev2 = d_prev2;
    }
}

/// Stage-Major register-pinned mono strip chunk runner returning `(s_core_out, last_d0, sum_d0)`
/// with exact `0-ULP` bit-identity against `M` sequential calls to [`super::step_strip_v5_mono4`].
#[inline]
#[must_use]
pub(super) fn run_strip_v5_chunk_mono4_inner<V: KernelVec4, const M: usize>(
    highway: StripHighwayChunkMono<'_, M>,
    p_carrier: &[V; M],
    mode: StripCoreMode,
    state: &mut StripHotStateMono4<V>,
    mut master_box2: Option<&mut StripMasterBox2StateMono4<V>>,
    params: &StripParamsV5<V>,
) -> ([f32; M], V, V) {
    let mut x_buf = [V::zero(); M];
    let mut e_buf = [V::zero(); M];
    let mut l2_ro = [0.0_f32; M];
    let mut l4_ro = [0.0_f32; M];
    let hwy_w = params.highway_weights();

    let mut m = 0_usize;
    while m < M {
        x_buf[m] = project_mono_strip_highway_vec4(
            StripHighwayInMono {
                u_in: highway.u_in[m],
                s_core_lt: highway.s_core_lt[m],
                v_t: highway.v_t[m],
            },
            &hwy_w,
        );
        m += 1;
    }

    let (d0_last, d0_sum);
    {
        let cell = &params.cells[0];
        run_folded_l_stage_mono4::<V, M, 0, false, 0>(
            &mut x_buf,
            &e_buf,
            p_carrier,
            (&cell.l, &cell.l_tone),
            state,
            &params.w_ro[0],
            &mut l2_ro,
        );
        run_cell_m_mono4(&mut x_buf, &cell.m.cols);
        (d0_last, d0_sum) = run_cell_d_mono4::<V, M, true>(
            &mut x_buf,
            &mut e_buf,
            p_carrier,
            &mut state.d_env[0],
            &cell.d,
        );
        run_cell_s_mono4(
            &mut x_buf,
            mode,
            (
                &mut state.s_adaa_prev[0],
                &mut state.s_d_prev[0],
                &mut state.s_play_prev[0],
            ),
            master_box2.as_deref_mut().map(|b| &mut b.s_box2[0]),
            &cell.s,
        );
    }

    {
        let cell = &params.cells[1];
        run_folded_l_stage_mono4::<V, M, 1, false, 0>(
            &mut x_buf,
            &e_buf,
            p_carrier,
            (&cell.l, &cell.l_tone),
            state,
            &params.w_ro[0],
            &mut l2_ro,
        );
        run_cell_m_mono4(&mut x_buf, &cell.m.cols);
        let _ = run_cell_d_mono4::<V, M, false>(
            &mut x_buf,
            &mut e_buf,
            p_carrier,
            &mut state.d_env[1],
            &cell.d,
        );
        run_cell_s_mono4(
            &mut x_buf,
            mode,
            (
                &mut state.s_adaa_prev[1],
                &mut state.s_d_prev[1],
                &mut state.s_play_prev[1],
            ),
            master_box2.as_deref_mut().map(|b| &mut b.s_box2[1]),
            &cell.s,
        );
    }

    {
        let cell = &params.cells[2];
        run_folded_l_stage_mono4::<V, M, 2, true, SONA_V5_L2_READOUT_OFFSET>(
            &mut x_buf,
            &e_buf,
            p_carrier,
            (&cell.l, &cell.l_tone),
            state,
            &params.w_ro[0],
            &mut l2_ro,
        );
        run_cell_m_mono4(&mut x_buf, &cell.m.cols);
        let _ = run_cell_d_mono4::<V, M, false>(
            &mut x_buf,
            &mut e_buf,
            p_carrier,
            &mut state.d_env[2],
            &cell.d,
        );
        run_cell_s_mono4(
            &mut x_buf,
            mode,
            (
                &mut state.s_adaa_prev[2],
                &mut state.s_d_prev[2],
                &mut state.s_play_prev[2],
            ),
            master_box2.as_deref_mut().map(|b| &mut b.s_box2[2]),
            &cell.s,
        );
    }

    {
        let cell = &params.cells[3];
        run_folded_l_stage_mono4::<V, M, 3, false, 0>(
            &mut x_buf,
            &e_buf,
            p_carrier,
            (&cell.l, &cell.l_tone),
            state,
            &params.w_ro[0],
            &mut l2_ro,
        );
        run_cell_m_mono4(&mut x_buf, &cell.m.cols);
        let _ = run_cell_d_mono4::<V, M, false>(
            &mut x_buf,
            &mut e_buf,
            p_carrier,
            &mut state.d_env[3],
            &cell.d,
        );
        run_cell_s_mono4(
            &mut x_buf,
            mode,
            (
                &mut state.s_adaa_prev[3],
                &mut state.s_d_prev[3],
                &mut state.s_play_prev[3],
            ),
            master_box2.as_deref_mut().map(|b| &mut b.s_box2[3]),
            &cell.s,
        );
    }

    // Coupled post-S_3 modal tail: L_4 -> M_4 -> L_5.
    run_folded_l_stage_mono4::<V, M, 4, true, SONA_V5_L4_READOUT_OFFSET>(
        &mut x_buf,
        &e_buf,
        p_carrier,
        (&params.l4, &params.l4_tone),
        state,
        &params.w_ro[0],
        &mut l4_ro,
    );
    run_cell_m_mono4(&mut x_buf, &params.m4.cols);

    let out = run_l5_readout_mono4(
        &L5ReadoutInputsMono {
            x_buf: &x_buf,
            e_prev: &e_buf,
            p_carrier,
            l2_ro: &l2_ro,
            l4_ro: &l4_ro,
        },
        mode,
        state,
        master_box2,
        params,
    );
    (out, d0_last, d0_sum)
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;
    use crate::simd::{GpuVec4, SONA_V5_FEATURES_PER_STRIP, UnifiedLogKneeVcaParams};
    use crate::sona_core::strip::dyn_d::UnifiedLogKneeVcaParamsVec4;
    use crate::sona_core::strip::mix_m::MixMParams;
    use crate::sona_core::strip::runner::step_strip_v5_mono4;
    use crate::sona_core::tpt_svf::SonaToneFolded3;

    fn make_mono_params(ltv: bool, vca: bool, wf_mix: f32, lin_mix: f32) -> StripParamsV5<GpuVec4> {
        let mut p = StripParamsV5::<GpuVec4>::identity_bypass();
        p.w_in_mid = GpuVec4::from_array([0.85, -0.35, 0.55, 0.25]);
        p.w_hwy_mid = GpuVec4::from_array([0.35, 0.25, -0.45, 0.15]);
        p.w_vt_mid = GpuVec4::from_array([-0.25, 0.45, 0.20, -0.35]);
        for c in 0..4 {
            p.cells[c].l.g_base = GpuVec4::from_array([0.08, 0.16, 0.32, 0.64]);
            p.cells[c].l.k_base = GpuVec4::from_array([0.4, 0.7, 1.1, 1.5]);
            if ltv {
                p.cells[c].l.w_g = GpuVec4::from_array([0.5, -0.3, 0.2, 0.4]);
                p.cells[c].l.w_p = GpuVec4::from_array([0.25, 0.1, -0.2, 0.15]);
                p.cells[c].l.w_k = GpuVec4::from_array([0.3, 0.0, 0.5, 0.2]);
            }
            p.cells[c].l_tone = SonaToneFolded3 {
                c_lp: GpuVec4::splat(0.25),
                c_bp: GpuVec4::splat(0.15),
                c_u: GpuVec4::splat(0.60),
            };
            p.cells[c].m = MixMParams::from_delta_contractive(
                [
                    [-0.20, 0.06, -0.04, 0.02],
                    [0.05, -0.15, 0.03, -0.02],
                    [-0.03, 0.04, -0.18, 0.05],
                    [0.02, -0.03, 0.04, -0.12],
                ],
                0.0,
            );
            p.cells[c].d.alpha = GpuVec4::from_array([0.85, 0.90, 0.75, 0.95]);
            p.cells[c].d.delta_alpha = if vca {
                GpuVec4::from_array([0.35, 0.25, 0.0, 0.45])
            } else {
                GpuVec4::zero()
            };
            p.cells[c].d.beta_signed = GpuVec4::from_array([0.25, -0.15, 0.10, 0.20]);
            p.cells[c].d.beta_rect = GpuVec4::from_array([0.45, 0.35, 0.50, 0.40]);
            p.cells[c].d.w_p = if ltv {
                GpuVec4::splat(0.15)
            } else {
                GpuVec4::zero()
            };
            p.cells[c].d.b_dyn = if vca {
                GpuVec4::splat(0.03)
            } else {
                GpuVec4::zero()
            };
            if vca {
                p.cells[c].d.vca =
                    UnifiedLogKneeVcaParamsVec4::from_scalar(&UnifiedLogKneeVcaParams {
                        theta_lin: 0.02,
                        c_knee: 0.05,
                        l_scale: -3.5,
                        slope: 0.35,
                        b_makeup: 0.15,
                    });
            }
            p.cells[c].s = ShapeSParams4 {
                drive: GpuVec4::from_array([0.85, 1.4, 2.2, 0.6]),
                g_even: GpuVec4::from_array([0.12, -0.18, 0.25, 0.0]),
                wf_mix: GpuVec4::splat(wf_mix),
                lin_mix: GpuVec4::splat(lin_mix),
                hyst_rho: if ltv {
                    GpuVec4::from_array([0.2, 0.0, 0.45, 0.3])
                } else {
                    GpuVec4::zero()
                },
                hyst_eta: if ltv {
                    GpuVec4::from_array([0.55, 0.4, 0.0, 0.7])
                } else {
                    GpuVec4::zero()
                },
                alpha_demag: 0.999,
            };
        }
        p.l4.g_base = GpuVec4::from_array([0.12, 0.28, 0.52, 0.88]);
        p.l4.k_base = GpuVec4::from_array([0.35, 0.65, 0.95, 1.25]);
        p.l4_tone = SonaToneFolded3::allpass_from_k(p.l4.k_base);
        p.m4 = MixMParams::from_delta_contractive(
            [
                [-0.15, 0.05, -0.03, 0.02],
                [0.04, -0.12, 0.02, -0.01],
                [-0.02, 0.03, -0.14, 0.04],
                [0.01, -0.02, 0.03, -0.10],
            ],
            0.0,
        );
        p.l5.g_base = GpuVec4::from_array([0.18, 0.36, 0.68, 1.1]);
        p.l5.k_base = GpuVec4::from_array([0.45, 0.75, 1.05, 1.35]);
        if ltv {
            p.l4.w_g = GpuVec4::splat(0.3);
            p.l4.w_p = GpuVec4::splat(-0.2);
            p.l4.w_k = GpuVec4::splat(0.4);
            p.l5.w_g = GpuVec4::splat(-0.25);
            p.l5.w_p = GpuVec4::splat(0.15);
            p.l5.w_k = GpuVec4::splat(0.35);
        }
        for f in 0..SONA_V5_FEATURES_PER_STRIP {
            let v = 0.04 * ((f % 5) as f32 - 1.5);
            p.w_ro[0][f] = v;
            p.w_ro[1][f] = v;
        }
        p.g_strip = 0.92;
        p
    }

    #[test]
    fn test_stage_major_mono4_0ulp_parity_all_regimes() {
        let u8: [f32; 8] = core::array::from_fn(|i| 0.45 * ((i as f32) * 0.7 - 1.2));
        let s8: [f32; 8] = core::array::from_fn(|i| -0.22 * ((i as f32) * 0.4 - 0.8));
        let v8: [f32; 8] = core::array::from_fn(|i| 0.14 * ((i as f32) * 0.3 - 0.5));
        let p8: [GpuVec4; 8] = core::array::from_fn(|i| GpuVec4::splat(0.2 * (i as f32 - 3.5)));
        let hwy8 = StripHighwayChunkMono {
            u_in: &u8,
            s_core_lt: &s8,
            v_t: &v8,
        };

        for &mode in &[
            StripCoreMode::Bypass1x,
            StripCoreMode::Live2x,
            StripCoreMode::Master4x,
        ] {
            for &ltv in &[false, true] {
                for &vca in &[false, true] {
                    for &wf_mix in &[0.0_f32, 0.15] {
                        for &lin_mix in &[0.0_f32, 0.25, 1.0] {
                            let p = make_mono_params(ltv, vca, wf_mix, lin_mix);
                            let mut st_ref = StripHotStateMono4::<GpuVec4>::zero();
                            let mut b2_ref = StripMasterBox2StateMono4::<GpuVec4>::zero();
                            let mut out_ref = [0.0_f32; 8];
                            let mut d0_last_ref = GpuVec4::zero();
                            let mut d0_sum_ref = GpuVec4::zero();
                            for m in 0..8 {
                                let step = step_strip_v5_mono4(
                                    StripHighwayInMono {
                                        u_in: u8[m],
                                        s_core_lt: s8[m],
                                        v_t: v8[m],
                                    },
                                    p8[m],
                                    mode,
                                    &mut st_ref,
                                    if matches!(mode, StripCoreMode::Master4x) {
                                        Some(&mut b2_ref)
                                    } else {
                                        None
                                    },
                                    &p,
                                );
                                out_ref[m] = step.s_core_out;
                                d0_last_ref = step.d0_env;
                                d0_sum_ref = d0_sum_ref.add(step.d0_env);
                            }

                            let mut st_fast = StripHotStateMono4::<GpuVec4>::zero();
                            let mut b2_fast = StripMasterBox2StateMono4::<GpuVec4>::zero();
                            let (out_fast, d0_last_fast, d0_sum_fast) =
                                run_strip_v5_chunk_mono4_inner(
                                    hwy8,
                                    &p8,
                                    mode,
                                    &mut st_fast,
                                    if matches!(mode, StripCoreMode::Master4x) {
                                        Some(&mut b2_fast)
                                    } else {
                                        None
                                    },
                                    &p,
                                );
                            for m in 0..8 {
                                assert_eq!(out_fast[m].to_bits(), out_ref[m].to_bits());
                            }
                            assert_eq!(
                                d0_last_fast.to_array().map(f32::to_bits),
                                d0_last_ref.to_array().map(f32::to_bits)
                            );
                            assert_eq!(
                                d0_sum_fast.to_array().map(f32::to_bits),
                                d0_sum_ref.to_array().map(f32::to_bits)
                            );
                            assert_eq!(st_fast, st_ref);
                            assert_eq!(b2_fast, b2_ref);
                        }
                    }
                }
            }
        }
    }

    proptest! {
        #[test]
        fn prop_stage_major_mono4_0ulp_extreme_rails(
            u in prop::array::uniform8(-1.0e9_f32..1.0e9_f32),
            s in prop::array::uniform8(-1.0e9_f32..1.0e9_f32),
            v in prop::array::uniform8(-1.0e9_f32..1.0e9_f32),
            ltv in any::<bool>(),
            vca in any::<bool>(),
            wf_mix in 0.0_f32..=1.0_f32,
            lin_mix in 0.0_f32..=1.0_f32,
        ) {
            let p = make_mono_params(ltv, vca, wf_mix, lin_mix);
            let pc = [GpuVec4::splat(0.12); 8];
            let mut st_ref = StripHotStateMono4::<GpuVec4>::zero();
            let mut out_ref = [0.0_f32; 8];
            for m in 0..8 {
                out_ref[m] = step_strip_v5_mono4(
                    StripHighwayInMono {
                        u_in: u[m],
                        s_core_lt: s[m],
                        v_t: v[m],
                    },
                    pc[m],
                    StripCoreMode::Live2x,
                    &mut st_ref,
                    None,
                    &p,
                )
                .s_core_out;
            }
            let mut st_fast = StripHotStateMono4::<GpuVec4>::zero();
            let hwy = StripHighwayChunkMono {
                u_in: &u,
                s_core_lt: &s,
                v_t: &v,
            };
            let (out_fast, _, _) =
                run_strip_v5_chunk_mono4_inner(hwy, &pc, StripCoreMode::Live2x, &mut st_fast, None, &p);
            for m in 0..8 {
                prop_assert_eq!(out_fast[m].to_bits(), out_ref[m].to_bits());
            }
            prop_assert_eq!(st_fast, st_ref);
        }
    }
}
