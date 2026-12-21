//! Stage-Major Atom `D` (asymmetric `ParaLRU` + `UnifiedLogKneeVca`) and Atom `S` (demagnetized
//! `Play-ADAA1` + pair-pipelined `AlgADAA1(4096, NR3)`) stereo micro-chunk kernels (`0-ULP`
//! parity with [`super::super::step_strip_v5_stereo8`]; `ADR-0030`,
//! `ref[dsp.op-n.core.stereo-simd]`, `ref[dsp.op-n.hysteresis.quadrature]`).
//!
//! Strictly `#![no_std]`, `#![forbid(unsafe_code)]`, zero `FDIV`/`FSQRT`/`IDIV`/`libm`, and
//! `spirv-unknown-naga-wgsl`-clean.

use crate::simd::{KernelVec4, StereoVec8};
use crate::sona_core::paralru::soft_rect_quartic_vec4;
use crate::sona_core::poly_adaa::{
    eval_alg_adaa1_with_wavefolder_from_eps_stereo8,
    eval_alg_adaa1_with_wavefolder_pair_from_eps_stereo8, prepare_alg_adaa1_endpoint_pair_stereo8,
    prepare_alg_adaa1_endpoint_stereo8, scrub_clamped_alg_endpoint_stereo8,
};
use crate::sona_core::strip::dyn_d::{
    DYN_D_SAFETY_RAIL, DynDParams4, MAX_DYN_D_CARRIER, dyn_d_stereo_sym_env,
    eval_unified_log_knee_vca_lanes_preclamped_vec4, smooth_full_wave_rect_vec4,
};
use crate::sona_core::strip::shape_s::{
    SHAPE_S_SAFETY_RAIL, ShapeSMasterBox2StateStereo8, ShapeSParams4, step_play_hyst_stereo8,
};

use super::super::types::StripCoreMode;

#[inline(always)]
pub(super) fn run_cell_d_stereo8<S: StereoVec8, const M: usize, const ACCUM_D0: bool>(
    x_buf: &mut [S; M],
    e_buf: &mut [S; M],
    p_carrier: &[S; M],
    e_state: &mut S,
    params: &DynDParams4<S::Half>,
) -> (S::Half, S::Half) {
    let p = params.clamped();
    let zero = S::Half::zero();
    let one = S::Half::splat(1.0);
    let half = S::Half::splat(0.5);
    let rail = S::Half::splat(DYN_D_SAFETY_RAIL);
    let neg_rail = S::Half::splat(-DYN_D_SAFETY_RAIL);
    let max_car = S::Half::splat(MAX_DYN_D_CARRIER);
    let neg_max_car = S::Half::splat(-MAX_DYN_D_CARRIER);
    let one_m_alpha = one.sub(p.alpha);

    let vca_idle = p.vca.slope.abs().all_le(zero) && p.vca.b_makeup.abs().all_le(zero);
    let w_p_zero = p.w_p.abs().all_le(zero);
    let b_dyn_zero = p.b_dyn.abs().all_le(zero);
    let link_zero = p.stereo_link.all_le(zero);
    let link_one = one.all_le(p.stereo_link);
    let delta_zero = p.delta_alpha.all_le(zero);

    let (mut e_l, mut e_r) = e_state.into_lr();
    e_l = e_l.flush_recursive_state();
    e_r = e_r.flush_recursive_state();

    let mut d0_last = zero;
    let mut d0_sum = zero;

    // Phase D1: envelope recurrence over 0..M (only 2 state registers live).
    let mut m = 0_usize;
    while m < M {
        let (u_l_raw, u_r_raw) = x_buf[m].into_lr();
        let u_l = u_l_raw.flush_recursive_state().clamp(neg_rail, rail);
        let u_r = u_r_raw.flush_recursive_state().clamp(neg_rail, rail);
        x_buf[m] = S::from_lr(u_l, u_r);

        let r_l = smooth_full_wave_rect_vec4(u_l);
        let r_r = smooth_full_wave_rect_vec4(u_r);

        let (r_link_l, r_link_r) = if link_zero {
            (r_l, r_r)
        } else if link_one {
            let r_mid = r_l.add(r_r).mul(half);
            (r_mid, r_mid)
        } else {
            let r_mid = r_l.add(r_r).mul(half);
            (
                S::Half::select_le(
                    one,
                    p.stereo_link,
                    r_mid,
                    r_l.fma(p.stereo_link, r_mid.sub(r_l)),
                ),
                S::Half::select_le(
                    one,
                    p.stereo_link,
                    r_mid,
                    r_r.fma(p.stereo_link, r_mid.sub(r_r)),
                ),
            )
        };

        let drive_l = p.beta_signed.mul(u_l).fma(p.beta_rect, r_link_l);
        let drive_r = p.beta_signed.mul(u_r).fma(p.beta_rect, r_link_r);

        let e_lin_l = p.alpha.mul(e_l).fma(one_m_alpha, drive_l);
        let e_lin_r = p.alpha.mul(e_r).fma(one_m_alpha, drive_r);
        if delta_zero {
            e_l = e_lin_l.clamp(neg_rail, rail).flush_recursive_state();
            e_r = e_lin_r.clamp(neg_rail, rail).flush_recursive_state();
        } else {
            let (phi_l, _) = soft_rect_quartic_vec4(drive_l.sub(e_l));
            let (phi_r, _) = soft_rect_quartic_vec4(drive_r.sub(e_r));
            e_l = e_lin_l
                .fma(p.delta_alpha, phi_l)
                .clamp(neg_rail, rail)
                .flush_recursive_state();
            e_r = e_lin_r
                .fma(p.delta_alpha, phi_r)
                .clamp(neg_rail, rail)
                .flush_recursive_state();
        }

        let e_new = S::from_lr(e_l, e_r);
        e_buf[m] = e_new;
        if ACCUM_D0 {
            let sym = dyn_d_stereo_sym_env(e_new);
            d0_sum = d0_sum.add(sym);
            d0_last = sym;
        }
        m += 1;
    }
    *e_state = S::from_lr(e_l, e_r);

    // Phase D2: stateless VCA + AM + dynamic bias over 0..M (zero loop-carried dependency).
    if vca_idle && w_p_zero && b_dyn_zero {
        return (d0_last, d0_sum);
    }

    let mut m2 = 0_usize;
    while m2 < M {
        let (u_l, u_r) = x_buf[m2].into_lr();
        let (en_l, en_r) = e_buf[m2].into_lr();

        let (g_l, g_r) = if vca_idle {
            (one, one)
        } else {
            (
                eval_unified_log_knee_vca_lanes_preclamped_vec4(en_l, &p.vca),
                eval_unified_log_knee_vca_lanes_preclamped_vec4(en_r, &p.vca),
            )
        };

        let (scaled_l, scaled_r) = if w_p_zero {
            if vca_idle {
                (u_l, u_r)
            } else {
                (g_l.mul(u_l), g_r.mul(u_r))
            }
        } else {
            let (p_l_raw, p_r_raw) = p_carrier[m2].into_lr();
            let p_l = p_l_raw.flush_recursive_state().clamp(neg_max_car, max_car);
            let p_r = p_r_raw.flush_recursive_state().clamp(neg_max_car, max_car);
            let am_l = one.fma(p.w_p, p_l);
            let am_r = one.fma(p.w_p, p_r);
            (g_l.mul(am_l).mul(u_l), g_r.mul(am_r).mul(u_r))
        };

        let d_l = if b_dyn_zero {
            scaled_l.clamp(neg_rail, rail).flush_recursive_state()
        } else {
            scaled_l
                .fma(p.b_dyn, en_l)
                .clamp(neg_rail, rail)
                .flush_recursive_state()
        };
        let d_r = if b_dyn_zero {
            scaled_r.clamp(neg_rail, rail).flush_recursive_state()
        } else {
            scaled_r
                .fma(p.b_dyn, en_r)
                .clamp(neg_rail, rail)
                .flush_recursive_state()
        };
        x_buf[m2] = S::from_lr(d_l, d_r);
        m2 += 1;
    }

    (d0_last, d0_sum)
}

#[inline(always)]
pub(super) fn run_cell_s_stereo8<S: StereoVec8, const M: usize>(
    x_buf: &mut [S; M],
    mode: StripCoreMode,
    state_slots: (&mut S, &mut S, &mut S),
    box2_slot: Option<&mut ShapeSMasterBox2StateStereo8<S>>,
    params: &ShapeSParams4<S::Half>,
) {
    let (adaa_prev_slot, d_prev_slot, play_prev_slot) = state_slots;
    let p = params.clamped();
    let zero_h = S::Half::zero();
    let one_h = S::Half::splat(1.0);
    let half = S::splat(0.5);
    let quarter = S::splat(0.25);
    let rail = S::splat(SHAPE_S_SAFETY_RAIL);
    let neg_rail = S::splat(-SHAPE_S_SAFETY_RAIL);

    let one_m_lin_h = one_h.sub(p.lin_mix);
    let wf_zero = p.wf_mix.all_le(zero_h);
    let one_m_wf_h = one_h.sub(p.wf_mix);
    let hyst_zero = p.hyst_rho.mul(p.hyst_eta).all_le(zero_h);
    let is_master4x = matches!(mode, StripCoreMode::Master4x) && box2_slot.is_some();

    let mut d_prev = d_prev_slot.flush_recursive_state().clamp(neg_rail, rail);

    // Exact 0-ULP linear bypass (1x / Live 2x) when lin_mix == 1.0 and hysteresis is off.
    if !is_master4x && one_m_lin_h.all_le(zero_h) && hyst_zero {
        let mut m = 0_usize;
        while m < M {
            let d_c = x_buf[m].flush_recursive_state().clamp(neg_rail, rail);
            x_buf[m] = d_c.add(d_prev).mul(half).flush_recursive_state();
            d_prev = d_c;
            m += 1;
        }
        if M > 0 {
            *adaa_prev_slot = scrub_clamped_alg_endpoint_stereo8(d_prev.mul_half(p.drive));
            *d_prev_slot = d_prev;
        }
        return;
    }

    let mut prev_ep = prepare_alg_adaa1_endpoint_stereo8(*adaa_prev_slot);
    let mut play_prev = *play_prev_slot;
    let (mut nonlin_prev, mut d_prev2) = if let Some(b2) = box2_slot.as_deref() {
        (
            b2.nonlin_prev.flush_recursive_state(),
            b2.d_prev2.flush_recursive_state().clamp(neg_rail, rail),
        )
    } else {
        (S::zero(), S::zero())
    };

    let mut m = 0_usize;
    while m + 1 < M {
        let d_c0 = x_buf[m].flush_recursive_state().clamp(neg_rail, rail);
        let d_c1 = x_buf[m + 1].flush_recursive_state().clamp(neg_rail, rail);
        let r0_raw = d_c0.mul_half(p.drive);
        let r1_raw = d_c1.mul_half(p.drive);
        let (r0, r1) = if hyst_zero {
            (r0_raw, r1_raw)
        } else {
            let re0 = step_play_hyst_stereo8(
                scrub_clamped_alg_endpoint_stereo8(r0_raw),
                &mut play_prev,
                p.hyst_rho,
                p.hyst_eta,
                p.alpha_demag,
            );
            let re1 = step_play_hyst_stereo8(
                scrub_clamped_alg_endpoint_stereo8(r1_raw),
                &mut play_prev,
                p.hyst_rho,
                p.hyst_eta,
                p.alpha_demag,
            );
            (re0, re1)
        };

        let (ep0, ep1) = prepare_alg_adaa1_endpoint_pair_stereo8(r0, r1);
        let ((odd0, even0), (odd1, even1)) = eval_alg_adaa1_with_wavefolder_pair_from_eps_stereo8(
            prev_ep, ep0, ep1, p.wf_mix, one_m_wf_h, wf_zero,
        );

        let nonlin0 = odd0.fma_half(p.g_even, even0);
        let nonlin1 = odd1.fma_half(p.g_even, even1);

        if is_master4x {
            let box2_0 = nonlin0.add(nonlin_prev).mul(half);
            let nl0_flushed = nonlin0.flush_recursive_state();
            let box2_1 = nonlin1.add(nl0_flushed).mul(half);
            nonlin_prev = nonlin1.flush_recursive_state();

            let d_al0 = d_c0.add(d_prev2).add(d_prev.add(d_prev)).mul(quarter);
            let d_al1 = d_c1.add(d_prev).add(d_c0.add(d_c0)).mul(quarter);
            x_buf[m] = box2_0
                .mul_half(one_m_lin_h)
                .fma_half(p.lin_mix, d_al0)
                .flush_recursive_state();
            x_buf[m + 1] = box2_1
                .mul_half(one_m_lin_h)
                .fma_half(p.lin_mix, d_al1)
                .flush_recursive_state();
        } else {
            let d_al0 = d_c0.add(d_prev).mul(half);
            let d_al1 = d_c1.add(d_c0).mul(half);
            x_buf[m] = nonlin0
                .mul_half(one_m_lin_h)
                .fma_half(p.lin_mix, d_al0)
                .flush_recursive_state();
            x_buf[m + 1] = nonlin1
                .mul_half(one_m_lin_h)
                .fma_half(p.lin_mix, d_al1)
                .flush_recursive_state();
        }
        prev_ep = ep1;
        d_prev2 = d_c0;
        d_prev = d_c1;
        m += 2;
    }

    if m < M {
        let d_c = x_buf[m].flush_recursive_state().clamp(neg_rail, rail);
        let r_raw = d_c.mul_half(p.drive);
        let r_eff = if hyst_zero {
            r_raw
        } else {
            step_play_hyst_stereo8(
                scrub_clamped_alg_endpoint_stereo8(r_raw),
                &mut play_prev,
                p.hyst_rho,
                p.hyst_eta,
                p.alpha_demag,
            )
        };
        let curr_ep = prepare_alg_adaa1_endpoint_stereo8(r_eff);
        let (odd, even) = eval_alg_adaa1_with_wavefolder_from_eps_stereo8(
            prev_ep, curr_ep, p.wf_mix, one_m_wf_h, wf_zero,
        );
        let nonlin = odd.fma_half(p.g_even, even);
        if is_master4x {
            let box2 = nonlin.add(nonlin_prev).mul(half);
            nonlin_prev = nonlin.flush_recursive_state();
            let d_al = d_c.add(d_prev2).add(d_prev.add(d_prev)).mul(quarter);
            x_buf[m] = box2
                .mul_half(one_m_lin_h)
                .fma_half(p.lin_mix, d_al)
                .flush_recursive_state();
        } else {
            let d_al = d_c.add(d_prev).mul(half);
            x_buf[m] = nonlin
                .mul_half(one_m_lin_h)
                .fma_half(p.lin_mix, d_al)
                .flush_recursive_state();
        }
        prev_ep = curr_ep;
        d_prev2 = d_prev;
        d_prev = d_c;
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
