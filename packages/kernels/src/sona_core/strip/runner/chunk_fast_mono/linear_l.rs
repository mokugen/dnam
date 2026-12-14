//! Stage-Major Atom `L_0..L_4` (`TPT-SVF` LTI-hoisted + LTV) and preloaded `W_ro` readout
//! helpers for [`super::run_strip_v5_chunk_mono4_inner`] (`0-ULP` parity with
//! `step_strip_v5_mono4`, `#![no_std]`, `#![forbid(unsafe_code)]`, `spirv-unknown-naga-wgsl`-clean).

use crate::simd::{KernelVec4, canonicalize_zero_f32_bits};
use crate::sona_core::tpt_svf::TptSvfCoeffs4;
use crate::sona_core::tpt_svf::ltv::eval_tpt_svf_ltv_coeffs_preclamped_vec4;

use super::super::types::{
    StripCoreMode, StripHotStateMono4, StripMasterBox2StateMono4, StripParamsV5,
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
pub(super) fn run_cell_l_folded_mono4<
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

pub(super) struct L4ReadoutInputsMono<'a, V: KernelVec4, const M: usize> {
    pub(super) x_buf: &'a [V; M],
    pub(super) e_prev: &'a [V; M],
    pub(super) p_carrier: &'a [V; M],
    pub(super) l2_ro: &'a [f32; M],
}

#[inline(always)]
pub(super) fn run_l4_readout_mono4<V: KernelVec4, const M: usize>(
    inputs: &L4ReadoutInputsMono<'_, V, M>,
    mode: StripCoreMode,
    state: &mut StripHotStateMono4<V>,
    master_box2: Option<&mut StripMasterBox2StateMono4<V>>,
    params: &StripParamsV5<V>,
) -> [f32; M] {
    let x_buf = inputs.x_buf;
    let e_buf = inputs.e_prev;
    let p_carrier = inputs.p_carrier;
    let l2_ro = inputs.l2_ro;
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
    out
}
