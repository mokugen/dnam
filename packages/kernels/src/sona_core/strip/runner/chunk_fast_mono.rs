//! Stage-Major register-pinned 4-lane mono (`KernelVec4`) `SONA v5.0` strip micro-chunk runner
//! (`0-ULP` bit-identical to `M` sequential [`super::step_strip_v5_mono4`] calls and to
//! [`super::chunk_fast::run_strip_v5_chunk_stereo8_inner`] on centered mono inputs; `ADR-0030`,
//! `REQ-7.4`).
//!
//! Strictly `#![no_std]`, `#![forbid(unsafe_code)]`, zero `FDIV`/`FSQRT`/`IDIV`/`libm`, and
//! `spirv-unknown-naga-wgsl`-clean.

use crate::simd::{KernelVec4, canonicalize_zero_f32_bits};
use crate::sona_core::poly_adaa::{
    eval_alg_adaa1_with_wavefolder_cached_vec4, prepare_alg_adaa1_endpoint_vec4,
    scrub_clamped_alg_endpoint_vec4,
};
use crate::sona_core::strip::dyn_d::{
    DYN_D_SAFETY_RAIL, DynDParams4, MAX_DYN_D_CARRIER,
    eval_unified_log_knee_vca_lanes_preclamped_vec4, smooth_full_wave_rect_vec4,
};
use crate::sona_core::strip::shape_s::{
    SHAPE_S_SAFETY_RAIL, ShapeSMasterBox2StateMono4, ShapeSParams4,
};
use crate::sona_core::tpt_svf::TptSvfCoeffs4;
use crate::sona_core::tpt_svf::ltv::eval_tpt_svf_ltv_coeffs_preclamped_vec4;

use super::types::{
    StripCoreMode, StripHotStateMono4, StripMasterBox2StateMono4, StripParamsV5,
    project_mono_strip_input_vec4,
};

#[inline(always)]
fn load_w_ro_mono<V: KernelVec4>(w_ro: &[f32; 24], base: usize) -> [V; 3] {
    [
        V::from_array([w_ro[base], w_ro[base + 1], w_ro[base + 2], w_ro[base + 3]]),
        V::from_array([
            w_ro[base + 4],
            w_ro[base + 5],
            w_ro[base + 6],
            w_ro[base + 7],
        ]),
        V::from_array([
            w_ro[base + 8],
            w_ro[base + 9],
            w_ro[base + 10],
            w_ro[base + 11],
        ]),
    ]
}

#[inline(always)]
fn dot12_mono_preloaded<V: KernelVec4>(lp: V, bp: V, hp: V, w: [V; 3]) -> f32 {
    lp.mul(w[0]).fma(bp, w[1]).fma(hp, w[2]).horizontal_sum()
}

#[inline(always)]
fn run_cell_l_folded_mono4<
    V: KernelVec4,
    const M: usize,
    const CELL: usize,
    const CAPTURE_L2: bool,
>(
    x_buf: &mut [V; M],
    e_prev: &[V; M],
    p_carrier: &[V; M],
    state: &mut StripHotStateMono4<V>,
    params: &StripParamsV5<V>,
    l2_ro: &mut [f32; M],
) {
    let cell = &params.cells[CELL];
    let p_l = cell.l.clamped();
    let tone = &cell.l_tone;
    let zero_env = CELL == 0;
    let zero = V::zero();
    let is_lti = (zero_env || (p_l.w_g.abs().all_le(zero) && p_l.w_k.abs().all_le(zero)))
        && p_l.w_p.abs().all_le(zero);
    let w_l = if CAPTURE_L2 {
        load_w_ro_mono::<V>(&params.w_ro[0], 0)
    } else {
        [zero; 3]
    };

    let mut s1 = state.l_s1[CELL];
    let mut s2 = state.l_s2[CELL];

    if is_lti {
        let coeffs = TptSvfCoeffs4::from_gk(p_l.g_base, p_l.k_base);
        let mut m = 0_usize;
        while m < M {
            let u_c = x_buf[m].flush_recursive_state();
            let v3 = u_c.sub(s2);
            let v1 = coeffs.a1.mul(s1).fma(coeffs.a2, v3);
            let v2 = s2.fma(coeffs.a2, s1).fma(coeffs.a3, v3);
            s1 = v1.add(v1).sub(s1).flush_recursive_state();
            s2 = v2.add(v2).sub(s2).flush_recursive_state();
            if CAPTURE_L2 {
                let hp = u_c.fms(coeffs.k, v1).sub(v2);
                l2_ro[m] = dot12_mono_preloaded(v2, v1, hp, w_l);
            }
            x_buf[m] = tone
                .c_u
                .mul(u_c)
                .fma(tone.c_lp, v2)
                .fma(tone.c_bp, v1)
                .flush_recursive_state();
            m += 1;
        }
    } else {
        let mut m = 0_usize;
        while m < M {
            let u_c = x_buf[m].flush_recursive_state();
            let e_c = if zero_env { zero } else { e_prev[m] };
            let coeffs = eval_tpt_svf_ltv_coeffs_preclamped_vec4(&p_l, e_c, p_carrier[m]);
            let v3 = u_c.sub(s2);
            let v1 = coeffs.a1.mul(s1).fma(coeffs.a2, v3);
            let v2 = s2.fma(coeffs.a2, s1).fma(coeffs.a3, v3);
            s1 = v1.add(v1).sub(s1).flush_recursive_state();
            s2 = v2.add(v2).sub(s2).flush_recursive_state();
            if CAPTURE_L2 {
                let hp = u_c.fms(coeffs.k, v1).sub(v2);
                l2_ro[m] = dot12_mono_preloaded(v2, v1, hp, w_l);
            }
            x_buf[m] = tone
                .c_u
                .mul(u_c)
                .fma(tone.c_lp, v2)
                .fma(tone.c_bp, v1)
                .flush_recursive_state();
            m += 1;
        }
    }

    state.l_s1[CELL] = s1;
    state.l_s2[CELL] = s2;
}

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

    let mut e = e_state.flush_recursive_state();
    let mut d0_last = zero;
    let mut d0_sum = zero;

    let mut m = 0_usize;
    while m < M {
        let u_c = x_buf[m].flush_recursive_state().clamp(neg_rail, rail);
        x_buf[m] = u_c;
        let r_rect = smooth_full_wave_rect_vec4(u_c);
        let drive = p.beta_signed.mul(u_c).fma(p.beta_rect, r_rect);
        e = p
            .alpha
            .mul(e)
            .fma(one_m_alpha, drive)
            .clamp(neg_rail, rail)
            .flush_recursive_state();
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
    adaa_prev_slot: &mut V,
    d_prev_slot: &mut V,
    box2_slot: Option<&mut ShapeSMasterBox2StateMono4<V>>,
    params: &ShapeSParams4<V>,
) {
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
    let is_master4x = matches!(mode, StripCoreMode::Master4x) && box2_slot.is_some();

    let mut d_prev = d_prev_slot.flush_recursive_state().clamp(neg_rail, rail);

    if !is_master4x && one_m_lin.all_le(zero) {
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
        let (odd, even, curr_ep) = eval_alg_adaa1_with_wavefolder_cached_vec4(
            prev_ep,
            d_c.mul(p.drive),
            p.wf_mix,
            one_m_wf,
            wf_zero,
        );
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
    if let Some(b2) = box2_slot
        && is_master4x
    {
        b2.nonlin_prev = nonlin_prev;
        b2.d_prev2 = d_prev2;
    }
}

/// Stage-Major register-pinned mono strip chunk runner returning `(out, last_d0, sum_d0)` with
/// exact `0-ULP` bit-identity against `M` sequential calls to [`super::step_strip_v5_mono4`].
#[inline]
#[must_use]
pub(super) fn run_strip_v5_chunk_mono4_inner<V: KernelVec4, const M: usize>(
    u: &[f32; M],
    p_carrier: &[V; M],
    node1_inject: &[V; M],
    mode: StripCoreMode,
    state: &mut StripHotStateMono4<V>,
    mut master_box2: Option<&mut StripMasterBox2StateMono4<V>>,
    params: &StripParamsV5<V>,
) -> ([f32; M], V, V) {
    let mut x_buf = [V::zero(); M];
    let mut e_buf = [V::zero(); M];
    let mut l2_ro = [0.0_f32; M];

    let mut m = 0_usize;
    while m < M {
        x_buf[m] = project_mono_strip_input_vec4(u[m], params.w_in_mid);
        m += 1;
    }

    let (d0_last, d0_sum);
    {
        run_cell_l_folded_mono4::<V, M, 0, false>(
            &mut x_buf, &e_buf, p_carrier, state, params, &mut l2_ro,
        );
        let cell = &params.cells[0];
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
            &mut state.s_adaa_prev[0],
            &mut state.s_d_prev[0],
            master_box2.as_deref_mut().map(|b| &mut b.s_box2[0]),
            &cell.s,
        );
    }

    {
        run_cell_l_folded_mono4::<V, M, 1, false>(
            &mut x_buf, &e_buf, p_carrier, state, params, &mut l2_ro,
        );
        let cell = &params.cells[1];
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
            &mut state.s_adaa_prev[1],
            &mut state.s_d_prev[1],
            master_box2.as_deref_mut().map(|b| &mut b.s_box2[1]),
            &cell.s,
        );
    }

    {
        let mut k = 0_usize;
        while k < M {
            x_buf[k] = x_buf[k].add(node1_inject[k]);
            k += 1;
        }
        run_cell_l_folded_mono4::<V, M, 2, true>(
            &mut x_buf, &e_buf, p_carrier, state, params, &mut l2_ro,
        );
        let cell = &params.cells[2];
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
            &mut state.s_adaa_prev[2],
            &mut state.s_d_prev[2],
            master_box2.as_deref_mut().map(|b| &mut b.s_box2[2]),
            &cell.s,
        );
    }

    {
        run_cell_l_folded_mono4::<V, M, 3, false>(
            &mut x_buf, &e_buf, p_carrier, state, params, &mut l2_ro,
        );
        let cell = &params.cells[3];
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
            &mut state.s_adaa_prev[3],
            &mut state.s_d_prev[3],
            master_box2.as_deref_mut().map(|b| &mut b.s_box2[3]),
            &cell.s,
        );
    }

    // Terminal L_4 + readout.
    let p_l4 = params.l4.clamped();
    let zero = V::zero();
    let is_lti =
        p_l4.w_g.abs().all_le(zero) && p_l4.w_p.abs().all_le(zero) && p_l4.w_k.abs().all_le(zero);
    let w_l4 = load_w_ro_mono::<V>(&params.w_ro[0], 12);
    let g = canonicalize_zero_f32_bits(params.g_strip);
    let is_master4x = matches!(mode, StripCoreMode::Master4x) && master_box2.is_some();
    let mut s1 = state.l_s1[4];
    let mut s2 = state.l_s2[4];
    let mut l2_d0 = state.l2_ro_delay[0];
    let mut l2_d1 = state.l2_ro_delay[1];
    let (mut l2_d2, mut l2_d3) = if let Some(b2) = master_box2.as_deref() {
        (b2.l2_ro_delay_ext[0], b2.l2_ro_delay_ext[1])
    } else {
        (0.0_f32, 0.0_f32)
    };
    let mut out = [0.0_f32; M];

    if is_lti {
        let coeffs = TptSvfCoeffs4::from_gk(p_l4.g_base, p_l4.k_base);
        let mut i = 0_usize;
        while i < M {
            let u_c = x_buf[i].flush_recursive_state();
            let v3 = u_c.sub(s2);
            let v1 = coeffs.a1.mul(s1).fma(coeffs.a2, v3);
            let v2 = s2.fma(coeffs.a2, s1).fma(coeffs.a3, v3);
            s1 = v1.add(v1).sub(s1).flush_recursive_state();
            s2 = v2.add(v2).sub(s2).flush_recursive_state();
            let hp = u_c.fms(coeffs.k, v1).sub(v2);
            let l4_ro = dot12_mono_preloaded(v2, v1, hp, w_l4);
            let l2_curr = l2_ro[i];
            let l2_aligned = if is_master4x {
                let y = 0.0625 * ((l2_curr + l2_d3) + 4.0 * (l2_d0 + l2_d2) + 6.0 * l2_d1);
                l2_d3 = l2_d2;
                l2_d2 = l2_d1;
                y
            } else {
                0.25 * ((l2_curr + l2_d1) + 2.0 * l2_d0)
            };
            l2_d1 = l2_d0;
            l2_d0 = l2_curr;
            out[i] = canonicalize_zero_f32_bits(g * (l2_aligned + l4_ro));
            i += 1;
        }
    } else {
        let mut i = 0_usize;
        while i < M {
            let u_c = x_buf[i].flush_recursive_state();
            let coeffs = eval_tpt_svf_ltv_coeffs_preclamped_vec4(&p_l4, e_buf[i], p_carrier[i]);
            let v3 = u_c.sub(s2);
            let v1 = coeffs.a1.mul(s1).fma(coeffs.a2, v3);
            let v2 = s2.fma(coeffs.a2, s1).fma(coeffs.a3, v3);
            s1 = v1.add(v1).sub(s1).flush_recursive_state();
            s2 = v2.add(v2).sub(s2).flush_recursive_state();
            let hp = u_c.fms(coeffs.k, v1).sub(v2);
            let l4_ro = dot12_mono_preloaded(v2, v1, hp, w_l4);
            let l2_curr = l2_ro[i];
            let l2_aligned = if is_master4x {
                let y = 0.0625 * ((l2_curr + l2_d3) + 4.0 * (l2_d0 + l2_d2) + 6.0 * l2_d1);
                l2_d3 = l2_d2;
                l2_d2 = l2_d1;
                y
            } else {
                0.25 * ((l2_curr + l2_d1) + 2.0 * l2_d0)
            };
            l2_d1 = l2_d0;
            l2_d0 = l2_curr;
            out[i] = canonicalize_zero_f32_bits(g * (l2_aligned + l4_ro));
            i += 1;
        }
    }

    state.l_s1[4] = s1;
    state.l_s2[4] = s2;
    state.l2_ro_delay = [l2_d0, l2_d1];
    if let Some(b2) = master_box2
        && is_master4x
    {
        b2.l2_ro_delay_ext = [l2_d2, l2_d3];
    }
    (out, d0_last, d0_sum)
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;
    use crate::simd::{GpuVec4, UnifiedLogKneeVcaParams};
    use crate::sona_core::strip::dyn_d::UnifiedLogKneeVcaParamsVec4;
    use crate::sona_core::strip::mix_m::MixMParams;
    use crate::sona_core::strip::runner::step_strip_v5_mono4;
    use crate::sona_core::tpt_svf::SonaToneFolded3;

    fn make_mono_params(ltv: bool, vca: bool, wf_mix: f32, lin_mix: f32) -> StripParamsV5<GpuVec4> {
        let mut p = StripParamsV5::<GpuVec4>::identity_bypass();
        p.w_in_mid = GpuVec4::from_array([0.85, -0.35, 0.55, 0.25]);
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
            };
        }
        if ltv {
            p.l4.w_g = GpuVec4::splat(0.3);
            p.l4.w_p = GpuVec4::splat(-0.2);
            p.l4.w_k = GpuVec4::splat(0.4);
        }
        for f in 0..24 {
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
        let p8: [GpuVec4; 8] = core::array::from_fn(|i| GpuVec4::splat(0.2 * (i as f32 - 3.5)));
        let n8 = [GpuVec4::splat(0.03); 8];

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
                                    u8[m],
                                    p8[m],
                                    n8[m],
                                    mode,
                                    &mut st_ref,
                                    if matches!(mode, StripCoreMode::Master4x) {
                                        Some(&mut b2_ref)
                                    } else {
                                        None
                                    },
                                    &p,
                                );
                                out_ref[m] = step.out;
                                d0_last_ref = step.d0_env;
                                d0_sum_ref = d0_sum_ref.add(step.d0_env);
                            }

                            let mut st_fast = StripHotStateMono4::<GpuVec4>::zero();
                            let mut b2_fast = StripMasterBox2StateMono4::<GpuVec4>::zero();
                            let (out_fast, d0_last_fast, d0_sum_fast) =
                                run_strip_v5_chunk_mono4_inner(
                                    &u8,
                                    &p8,
                                    &n8,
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
            ltv in any::<bool>(),
            vca in any::<bool>(),
            wf_mix in 0.0_f32..=1.0_f32,
            lin_mix in 0.0_f32..=1.0_f32,
        ) {
            let p = make_mono_params(ltv, vca, wf_mix, lin_mix);
            let pc = [GpuVec4::splat(0.12); 8];
            let n1 = [GpuVec4::zero(); 8];
            let mut st_ref = StripHotStateMono4::<GpuVec4>::zero();
            let mut out_ref = [0.0_f32; 8];
            for m in 0..8 {
                out_ref[m] = step_strip_v5_mono4(u[m], pc[m], n1[m], StripCoreMode::Live2x, &mut st_ref, None, &p).out;
            }
            let mut st_fast = StripHotStateMono4::<GpuVec4>::zero();
            let (out_fast, _, _) = run_strip_v5_chunk_mono4_inner(&u, &pc, &n1, StripCoreMode::Live2x, &mut st_fast, None, &p);
            for m in 0..8 {
                prop_assert_eq!(out_fast[m].to_bits(), out_ref[m].to_bits());
            }
            prop_assert_eq!(st_fast, st_ref);
        }
    }
}
