//! Stage-Major register-pinned `StereoVec8` (`4L + 4R`) `SONA v5.0` strip micro-chunk runner
//! (`0-ULP` bit-identical to `M` sequential [`super::step_strip_v5_stereo8`] calls; `ADR-0030`,
//! `ref[dsp.op-n.core.stereo-simd]`, `ref[dsp.op-n.core.interblock-tiles]`,
//! `ref[dsp.op-m.kautz.coupled-form]`).
//!
//! Because `[L_0 -> M_0 -> D_0 -> S_0] -> ... -> [L_3 -> M_3 -> D_3 -> S_3] -> [L_4 -> M_4 -> L_5]`
//! has zero inter-cell feedback across `M` subsamples, executing each atom stage-major across `0..M`:
//! - pins each stage's state and hoisted parameters in vector registers without stack spilling,
//! - pre-clamps cell parameters once per chunk and hoists LTI `TPT-SVF` coefficients `(a1, a2, a3)`,
//! - skips idle `UnifiedLogKneeVca` (`slope == 0 && b_makeup == 0`) and linear-bypass `AlgADAA1`,
//! - reuses cached `AlgADAA1` endpoints in pair-pipelined `rsqrt_pos_pair_nr3` / `rcp_ge1_pair_nr3`.
//!
//! Strictly `#![no_std]`, `#![forbid(unsafe_code)]`, zero `FDIV`/`FSQRT`/`IDIV`/`libm`, and
//! `spirv-unknown-naga-wgsl`-clean.

mod linear_l;

use crate::simd::{KernelVec4, SONA_V5_L2_READOUT_OFFSET, SONA_V5_L4_READOUT_OFFSET, StereoVec8};
use crate::sona_core::poly_adaa::{
    eval_alg_adaa1_with_wavefolder_from_eps_stereo8,
    eval_alg_adaa1_with_wavefolder_pair_from_eps_stereo8, prepare_alg_adaa1_endpoint_pair_stereo8,
    prepare_alg_adaa1_endpoint_stereo8, scrub_clamped_alg_endpoint_stereo8,
};
use crate::sona_core::strip::dyn_d::{
    DYN_D_SAFETY_RAIL, DynDParams4, MAX_DYN_D_CARRIER, dyn_d_stereo_sym_env,
    eval_unified_log_knee_vca_lanes_preclamped_vec4, smooth_full_wave_rect_vec4,
};
use crate::sona_core::strip::mix_m::{MAX_MIX_M_MS_COUPLE, MixMParams};
use crate::sona_core::strip::shape_s::{
    SHAPE_S_SAFETY_RAIL, ShapeSMasterBox2StateStereo8, ShapeSParams4,
};

use super::types::{
    StripCoreMode, StripHighwayChunkStereo, StripHighwayInStereo, StripHotStateStereo8,
    StripMasterBox2StateStereo8, StripParamsV5, project_ms_strip_highway_stereo8,
};
use linear_l::{L5ReadoutInputs, run_folded_l_stage_stereo8, run_l5_readout_stereo8};

#[inline(always)]
fn run_cell_m_stereo8<S: StereoVec8, const M: usize>(x_buf: &mut [S; M], params: &MixMParams) {
    let c0 = S::Half::load(&params.cols[0]);
    let c1 = S::Half::load(&params.cols[1]);
    let c2 = S::Half::load(&params.cols[2]);
    let c3 = S::Half::load(&params.cols[3]);
    let c_ms = if params.ms_couple.is_nan() {
        0.0
    } else {
        params.ms_couple.clamp(0.0, MAX_MIX_M_MS_COUPLE)
    };
    if c_ms <= 0.0 {
        let mut m = 0_usize;
        while m < M {
            let (x_l, x_r) = x_buf[m].into_lr();
            let xl_c = x_l.flush_recursive_state();
            let xr_c = x_r.flush_recursive_state();
            let y_l = c0
                .mul_lane::<0>(xl_c)
                .fma_lane::<1>(c1, xl_c)
                .add(c2.mul_lane::<2>(xl_c).fma_lane::<3>(c3, xl_c))
                .flush_recursive_state();
            let y_r = c0
                .mul_lane::<0>(xr_c)
                .fma_lane::<1>(c1, xr_c)
                .add(c2.mul_lane::<2>(xr_c).fma_lane::<3>(c3, xr_c))
                .flush_recursive_state();
            x_buf[m] = S::from_lr(y_l, y_r);
            m += 1;
        }
    } else {
        let half = S::Half::splat(0.5);
        let cv = S::Half::splat(c_ms);
        let mut m = 0_usize;
        while m < M {
            let (x_l, x_r) = x_buf[m].into_lr();
            let xl_c = x_l.flush_recursive_state();
            let xr_c = x_r.flush_recursive_state();
            let y_l = c0
                .mul_lane::<0>(xl_c)
                .fma_lane::<1>(c1, xl_c)
                .add(c2.mul_lane::<2>(xl_c).fma_lane::<3>(c3, xl_c))
                .flush_recursive_state();
            let y_r = c0
                .mul_lane::<0>(xr_c)
                .fma_lane::<1>(c1, xr_c)
                .add(c2.mul_lane::<2>(xr_c).fma_lane::<3>(c3, xr_c))
                .flush_recursive_state();
            let mid = y_l.add(y_r).mul(half);
            let out_l = y_l.fma(cv, mid.sub(y_l)).flush_recursive_state();
            let out_r = y_r.fma(cv, mid.sub(y_r)).flush_recursive_state();
            x_buf[m] = S::from_lr(out_l, out_r);
            m += 1;
        }
    }
}

#[inline(always)]
fn run_cell_d_stereo8<S: StereoVec8, const M: usize, const ACCUM_D0: bool>(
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

        e_l = p
            .alpha
            .mul(e_l)
            .fma(one_m_alpha, drive_l)
            .clamp(neg_rail, rail)
            .flush_recursive_state();
        e_r = p
            .alpha
            .mul(e_r)
            .fma(one_m_alpha, drive_r)
            .clamp(neg_rail, rail)
            .flush_recursive_state();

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
        // u_c is already flushed & clamped to [-rail, rail]; g_vca == 1, am == 1, b_dyn == 0.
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
fn run_cell_s_stereo8<S: StereoVec8, const M: usize>(
    x_buf: &mut [S; M],
    mode: StripCoreMode,
    adaa_prev_slot: &mut S,
    d_prev_slot: &mut S,
    box2_slot: Option<&mut ShapeSMasterBox2StateStereo8<S>>,
    params: &ShapeSParams4<S::Half>,
) {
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
    let is_master4x = matches!(mode, StripCoreMode::Master4x) && box2_slot.is_some();

    let mut d_prev = d_prev_slot.flush_recursive_state().clamp(neg_rail, rail);

    // Exact 0-ULP linear bypass (1x / Live 2x) when lin_mix == 1.0 on all 4 lanes.
    if !is_master4x && one_m_lin_h.all_le(zero_h) {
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
        let r0 = d_c0.mul_half(p.drive);
        let r1 = d_c1.mul_half(p.drive);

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
        let curr_ep = prepare_alg_adaa1_endpoint_stereo8(d_c.mul_half(p.drive));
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
    if let Some(b2) = box2_slot
        && is_master4x
    {
        b2.nonlin_prev = nonlin_prev;
        b2.d_prev2 = d_prev2;
    }
}

/// Stage-Major register-pinned stereo strip chunk runner returning `(s_core_out, last_d0, sum_d0)`
/// with exact `0-ULP` bit-identity against `M` sequential calls to [`super::step_strip_v5_stereo8`].
#[inline]
#[must_use]
pub(super) fn run_strip_v5_chunk_stereo8_inner<S: StereoVec8, const M: usize>(
    highway: StripHighwayChunkStereo<'_, M>,
    p_carrier: &[S; M],
    mode: StripCoreMode,
    state: &mut StripHotStateStereo8<S>,
    mut master_box2: Option<&mut StripMasterBox2StateStereo8<S>>,
    params: &StripParamsV5<S::Half>,
) -> ([[f32; 2]; M], S::Half, S::Half) {
    let mut x_buf = [S::zero(); M];
    let mut e_buf = [S::zero(); M];
    let mut l2_ro = [[0.0_f32; 2]; M];
    let mut l4_ro = [[0.0_f32; 2]; M];
    let hwy_w = params.highway_weights();

    let mut m = 0_usize;
    while m < M {
        x_buf[m] = project_ms_strip_highway_stereo8::<S>(
            StripHighwayInStereo {
                u_in: highway.u_in[m],
                s_core_lt: highway.s_core_lt[m],
                v_t: highway.v_t[m],
            },
            &hwy_w,
        );
        m += 1;
    }

    let (d0_last, d0_sum);

    // Cell 0
    {
        let cell = &params.cells[0];
        run_folded_l_stage_stereo8::<S, M, 0, false, 0>(
            &mut x_buf,
            &e_buf,
            p_carrier,
            (&cell.l, &cell.l_tone),
            state,
            &params.w_ro,
            &mut l2_ro,
        );
        run_cell_m_stereo8(&mut x_buf, &cell.m);
        (d0_last, d0_sum) = run_cell_d_stereo8::<S, M, true>(
            &mut x_buf,
            &mut e_buf,
            p_carrier,
            &mut state.d_env[0],
            &cell.d,
        );
        run_cell_s_stereo8(
            &mut x_buf,
            mode,
            &mut state.s_adaa_prev[0],
            &mut state.s_d_prev[0],
            master_box2.as_deref_mut().map(|b| &mut b.s_box2[0]),
            &cell.s,
        );
    }

    // Cell 1
    {
        let cell = &params.cells[1];
        run_folded_l_stage_stereo8::<S, M, 1, false, 0>(
            &mut x_buf,
            &e_buf,
            p_carrier,
            (&cell.l, &cell.l_tone),
            state,
            &params.w_ro,
            &mut l2_ro,
        );
        run_cell_m_stereo8(&mut x_buf, &cell.m);
        let _ = run_cell_d_stereo8::<S, M, false>(
            &mut x_buf,
            &mut e_buf,
            p_carrier,
            &mut state.d_env[1],
            &cell.d,
        );
        run_cell_s_stereo8(
            &mut x_buf,
            mode,
            &mut state.s_adaa_prev[1],
            &mut state.s_d_prev[1],
            master_box2.as_deref_mut().map(|b| &mut b.s_box2[1]),
            &cell.s,
        );
    }

    // Cell 2 (with 8-tap L_2 [LP, BP] readout capture)
    {
        let cell = &params.cells[2];
        run_folded_l_stage_stereo8::<S, M, 2, true, SONA_V5_L2_READOUT_OFFSET>(
            &mut x_buf,
            &e_buf,
            p_carrier,
            (&cell.l, &cell.l_tone),
            state,
            &params.w_ro,
            &mut l2_ro,
        );
        run_cell_m_stereo8(&mut x_buf, &cell.m);
        let _ = run_cell_d_stereo8::<S, M, false>(
            &mut x_buf,
            &mut e_buf,
            p_carrier,
            &mut state.d_env[2],
            &cell.d,
        );
        run_cell_s_stereo8(
            &mut x_buf,
            mode,
            &mut state.s_adaa_prev[2],
            &mut state.s_d_prev[2],
            master_box2.as_deref_mut().map(|b| &mut b.s_box2[2]),
            &cell.s,
        );
    }

    // Cell 3
    {
        let cell = &params.cells[3];
        run_folded_l_stage_stereo8::<S, M, 3, false, 0>(
            &mut x_buf,
            &e_buf,
            p_carrier,
            (&cell.l, &cell.l_tone),
            state,
            &params.w_ro,
            &mut l2_ro,
        );
        run_cell_m_stereo8(&mut x_buf, &cell.m);
        let _ = run_cell_d_stereo8::<S, M, false>(
            &mut x_buf,
            &mut e_buf,
            p_carrier,
            &mut state.d_env[3],
            &cell.d,
        );
        run_cell_s_stereo8(
            &mut x_buf,
            mode,
            &mut state.s_adaa_prev[3],
            &mut state.s_d_prev[3],
            master_box2.as_deref_mut().map(|b| &mut b.s_box2[3]),
            &cell.s,
        );
    }

    // Coupled post-S_3 modal tail: L_4 -> M_4 -> L_5.
    run_folded_l_stage_stereo8::<S, M, 4, true, SONA_V5_L4_READOUT_OFFSET>(
        &mut x_buf,
        &e_buf,
        p_carrier,
        (&params.l4, &params.l4_tone),
        state,
        &params.w_ro,
        &mut l4_ro,
    );
    run_cell_m_stereo8(&mut x_buf, &params.m4);

    let out = run_l5_readout_stereo8(
        &L5ReadoutInputs {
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
    use crate::simd::{
        GpuVec4, InterleavedStereo8, SONA_V5_FEATURES_PER_STRIP, UnifiedLogKneeVcaParams,
    };
    use crate::sona_core::strip::dyn_d::UnifiedLogKneeVcaParamsVec4;
    use crate::sona_core::strip::runner::step_strip_v5_stereo8;
    use crate::sona_core::tpt_svf::SonaToneFolded3;

    fn make_active_params(
        ltv: bool,
        vca: bool,
        wf_mix: f32,
        lin_mix: f32,
        ms_couple: f32,
        stereo_link: f32,
    ) -> StripParamsV5<GpuVec4> {
        let mut p = StripParamsV5::<GpuVec4>::identity_bypass();
        p.w_in_mid = GpuVec4::from_array([0.85, -0.35, 0.55, 0.25]);
        p.w_in_side = GpuVec4::from_array([0.45, 0.25, -0.60, 0.30]);
        p.w_hwy_mid = GpuVec4::from_array([0.35, 0.25, -0.45, 0.15]);
        p.w_hwy_side = GpuVec4::from_array([-0.20, 0.40, 0.30, -0.25]);
        p.w_vt_mid = GpuVec4::from_array([-0.25, 0.45, 0.20, -0.35]);
        p.w_vt_side = GpuVec4::from_array([0.30, -0.20, 0.35, 0.25]);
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
                ms_couple,
            );
            p.cells[c].d.alpha = GpuVec4::from_array([0.85, 0.90, 0.75, 0.95]);
            p.cells[c].d.beta_signed = GpuVec4::from_array([0.25, -0.15, 0.10, 0.20]);
            p.cells[c].d.beta_rect = GpuVec4::from_array([0.45, 0.35, 0.50, 0.40]);
            p.cells[c].d.stereo_link = GpuVec4::splat(stereo_link);
            p.cells[c].d.w_p = if ltv {
                GpuVec4::from_array([0.2, -0.1, 0.15, 0.0])
            } else {
                GpuVec4::zero()
            };
            p.cells[c].d.b_dyn = if vca {
                GpuVec4::from_array([0.04, -0.03, 0.02, 0.0])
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
            ms_couple,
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
        for ch in 0..2 {
            for f in 0..SONA_V5_FEATURES_PER_STRIP {
                p.w_ro[ch][f] = 0.04 * (((f + ch) % 5) as f32 - 1.5);
            }
        }
        p.g_strip = 0.92;
        p
    }

    fn assert_chunk_matches_step_0ulp<const M: usize>(
        mode: StripCoreMode,
        p: &StripParamsV5<GpuVec4>,
        hwy: StripHighwayChunkStereo<'_, M>,
        pc: &[InterleavedStereo8<GpuVec4>; M],
    ) {
        let mut st_ref = StripHotStateStereo8::<InterleavedStereo8<GpuVec4>>::zero();
        let mut b2_ref = StripMasterBox2StateStereo8::<InterleavedStereo8<GpuVec4>>::zero();
        let mut out_ref = [[0.0_f32; 2]; M];
        let mut d0_last_ref = GpuVec4::zero();
        let mut d0_sum_ref = GpuVec4::zero();
        for m in 0..M {
            let step = step_strip_v5_stereo8(
                StripHighwayInStereo {
                    u_in: hwy.u_in[m],
                    s_core_lt: hwy.s_core_lt[m],
                    v_t: hwy.v_t[m],
                },
                pc[m],
                mode,
                &mut st_ref,
                if matches!(mode, StripCoreMode::Master4x) {
                    Some(&mut b2_ref)
                } else {
                    None
                },
                p,
            );
            out_ref[m] = step.s_core_out;
            d0_last_ref = step.d0_sym_env;
            d0_sum_ref = d0_sum_ref.add(step.d0_sym_env);
        }

        let mut st_fast = StripHotStateStereo8::<InterleavedStereo8<GpuVec4>>::zero();
        let mut b2_fast = StripMasterBox2StateStereo8::<InterleavedStereo8<GpuVec4>>::zero();
        let (out_fast, d0_last_fast, d0_sum_fast) = run_strip_v5_chunk_stereo8_inner(
            hwy,
            pc,
            mode,
            &mut st_fast,
            if matches!(mode, StripCoreMode::Master4x) {
                Some(&mut b2_fast)
            } else {
                None
            },
            p,
        );

        for m in 0..M {
            assert_eq!(out_fast[m][0].to_bits(), out_ref[m][0].to_bits());
            assert_eq!(out_fast[m][1].to_bits(), out_ref[m][1].to_bits());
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

    #[test]
    fn test_stage_major_stereo8_0ulp_parity_all_regimes() {
        let u8: [[f32; 2]; 8] = core::array::from_fn(|i| {
            let t = i as f32;
            [0.45 * (t * 0.7 - 1.2), -0.38 * (t * 0.5 - 0.9)]
        });
        let s8: [[f32; 2]; 8] = core::array::from_fn(|i| {
            let t = i as f32;
            [-0.22 * (t * 0.4 - 0.8), 0.19 * (t * 0.6 - 1.1)]
        });
        let v8: [[f32; 2]; 8] = core::array::from_fn(|i| {
            let t = i as f32;
            [0.14 * (t * 0.3 - 0.5), -0.11 * (t * 0.8 - 1.4)]
        });
        let p8: [InterleavedStereo8<GpuVec4>; 8] = core::array::from_fn(|i| {
            let v = 0.2 * (i as f32 - 3.5);
            InterleavedStereo8::from_lr(GpuVec4::splat(v), GpuVec4::splat(-v * 0.7))
        });
        let hwy8 = StripHighwayChunkStereo {
            u_in: &u8,
            s_core_lt: &s8,
            v_t: &v8,
        };
        let u1 = [u8[0]];
        let s1 = [s8[0]];
        let v1 = [v8[0]];
        let hwy1 = StripHighwayChunkStereo {
            u_in: &u1,
            s_core_lt: &s1,
            v_t: &v1,
        };

        for &ltv in &[false, true] {
            for &vca in &[false, true] {
                for &wf_mix in &[0.0_f32, 0.15] {
                    for &lin_mix in &[0.0_f32, 0.25, 1.0] {
                        for &ms_couple in &[0.0_f32, 0.2] {
                            for &stereo_link in &[0.0_f32, 0.35, 1.0] {
                                let p = make_active_params(
                                    ltv,
                                    vca,
                                    wf_mix,
                                    lin_mix,
                                    ms_couple,
                                    stereo_link,
                                );
                                assert_chunk_matches_step_0ulp::<8>(
                                    StripCoreMode::Live2x,
                                    &p,
                                    hwy8,
                                    &p8,
                                );
                                assert_chunk_matches_step_0ulp::<1>(
                                    StripCoreMode::Bypass1x,
                                    &p,
                                    hwy1,
                                    &[p8[0]],
                                );
                                assert_chunk_matches_step_0ulp::<8>(
                                    StripCoreMode::Master4x,
                                    &p,
                                    hwy8,
                                    &p8,
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    proptest! {
        #[test]
        fn prop_stage_major_stereo8_0ulp_extreme_rails(
            u_l in prop::array::uniform8(-1.0e9_f32..1.0e9_f32),
            u_r in prop::array::uniform8(-1.0e9_f32..1.0e9_f32),
            s_l in prop::array::uniform8(-1.0e9_f32..1.0e9_f32),
            v_r in prop::array::uniform8(-1.0e9_f32..1.0e9_f32),
            ltv in any::<bool>(),
            vca in any::<bool>(),
            wf_mix in 0.0_f32..=1.0_f32,
            lin_mix in 0.0_f32..=1.0_f32,
            stereo_link in 0.0_f32..=1.0_f32,
        ) {
            let p = make_active_params(ltv, vca, wf_mix, lin_mix, 0.15, stereo_link);
            let u: [[f32; 2]; 8] = core::array::from_fn(|i| [u_l[i], u_r[i]]);
            let s: [[f32; 2]; 8] = core::array::from_fn(|i| [s_l[i], -s_l[i]]);
            let v: [[f32; 2]; 8] = core::array::from_fn(|i| [v_r[i], v_r[i]]);
            let pc = [InterleavedStereo8::splat(0.12); 8];
            let hwy = StripHighwayChunkStereo {
                u_in: &u,
                s_core_lt: &s,
                v_t: &v,
            };
            assert_chunk_matches_step_0ulp::<8>(StripCoreMode::Live2x, &p, hwy, &pc);
        }
    }
}
