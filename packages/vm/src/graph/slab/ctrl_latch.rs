//! `SONA v5.0` `3 kHz` / `4`-frame control latching, per-`(cell, lane)` `z_stage[16]` +
//! `W_ro_eff[28]` hoisting, `slots 10..=11` Strip-Highway scaling, `slot 22` reflection gain,
//! `slot 30` front `D_0` VCA bias, `DNPR` `modal_poles_q8[16]` refresh, and `Transport` slew
//! stepping (`#![no_std]`, `!alloc`, `#![forbid(unsafe_code)]`, `ADR-0030`).

#![forbid(unsafe_code)]

use core::f32::consts::PI;

use dnam_kernels::{OpNPreV4Hoisted, algebraic_unit_rotor_f32};

use crate::control::bus::laws::{
    eval_d0_front_vca_log_bias_slot30, eval_op_n_pre_modulated, eval_op_t_refl_gain_mod,
    eval_phasor_inc_core_multirate_q32, eval_phasor_inc_vm_q32, eval_transport_target_psi,
};
use crate::graph::GraphBackend;
use crate::graph::transport::{
    QuadCtrlRoute, TRANSPORT_MAX_QUADS, TransportModSlots, latch_bound_lfo_lanes_3khz,
    latch_quad_nonslew_targets,
};
use crate::math::{clamp_finite_f32, f32_to_fp16, fp16_to_f32, rcp_nr6_f64};

use super::layout::SonaHotSlab;
use super::strip_hot::{StripLatchDirtyMask, apply_strip_ctrl_latch_cached};

const PSI_SLEW_MAX_RAD: f32 = 0.25;

/// Computes `OpNPreV4Hoisted` for Pooled `Q` from continuous-time `zoh_rate_hz` and modulated
/// `(gamma_bc, zoh_hold_depth, beta_q)` (`0 FDIV`).
#[inline]
#[must_use]
pub fn compute_pooled_q_hoisted(
    gamma_bc: f32,
    zoh_rate_hz: f32,
    beta_q: f32,
    kappa_h: f32,
    f_s_vm_hz: f64,
    rho_vm: f32,
) -> OpNPreV4Hoisted {
    let rate = clamp_finite_f32(zoh_rate_hz, 0.0, 384_000.0, 0.0);
    let zoh_hold = if rate <= 0.0 {
        0.0
    } else {
        let ratio = (f64::from(rate) * rcp_nr6_f64(f_s_vm_hz.max(44_100.0))) as f32;
        (1.0 - ratio.clamp(0.0, 1.0)).clamp(0.0, 1.0)
    };
    OpNPreV4Hoisted::from_params(gamma_bc, zoh_hold, 0.0, beta_q, 0.5, kappa_h, rho_vm)
}

/// Delta-gated `4`-frame / `3 kHz` hoisting of all `81` `ControlBus` targets (`stage_targets[32]`,
/// `slot31_lr`, `z_stage[16]`, `z_head[8]`, `g_strip[8]`, `op_t_q[16]`) into hot `SonaHotSlab`
/// strip parameters, `D0FrontHot`, `Pooled Q`, `PhasorQ32Bank4`, and `TransportQuad` non-slew
/// registers (`0 FDIV`).
#[inline(always)]
pub(crate) fn hoist_core_quads_and_readouts_inline<B: GraphBackend>(slab: &mut SonaHotSlab<'_, B>) {
    let (
        t,
        z_stage,
        z_head,
        g_strip,
        op_t_q,
        slot31_lr,
        force_all,
        prev_t,
        prev_zs,
        prev_zh,
        prev_gs,
        prev_otq,
        prev_s31,
    ) = {
        let cold = slab.cold();
        (
            cold.latched_stage_params,
            cold.latched_z_stage,
            cold.latched_z_head,
            cold.latched_g_strip,
            cold.latched_op_t_q,
            cold.latched_slot31_lr,
            !cold.hoisted_initialized,
            cold.hoisted_stage_bits,
            cold.hoisted_z_stage_bits,
            cold.hoisted_z_head_bits,
            cold.hoisted_g_strip_bits,
            cold.hoisted_op_t_q_bits,
            cold.hoisted_slot31_bits,
        )
    };

    let t_bits = t.map(f32::to_bits);
    let zs_bits = z_stage.map(f32::to_bits);
    let zh_bits = z_head.map(f32::to_bits);
    let gs_bits = g_strip.map(f32::to_bits);
    let otq_bits = op_t_q.map(f32::to_bits);
    let s31_bits = slot31_lr.map(f32::to_bits);

    let zs_changed = zs_bits != prev_zs;
    let l_g_dirty = force_all || t_bits[0] != prev_t[0] || zs_changed;
    let l_k_dirty = force_all || t_bits[1] != prev_t[1] || zs_changed;
    let sd_dirty = force_all || t_bits[2..=9] != prev_t[2..=9] || zs_changed;
    let hwy_vt_dirty = force_all || t_bits[10..=11] != prev_t[10..=11];
    let ro_dirty = force_all || zh_bits != prev_zh;
    let gs_any_dirty = force_all || gs_bits != prev_gs;
    let strips_dirty =
        l_g_dirty || l_k_dirty || sd_dirty || hwy_vt_dirty || ro_dirty || gs_any_dirty;
    let poles_dirty = l_g_dirty || l_k_dirty || ro_dirty || gs_any_dirty;
    let q_dirty = force_all || t_bits[26..=28] != prev_t[26..=28];
    let refl_gain_dirty = force_all || t_bits[22] != prev_t[22];
    let d0_front_dirty = force_all || t_bits[30] != prev_t[30];
    let slot31_dirty = force_all || s31_bits != prev_s31;
    let phasor_dirty = force_all || t_bits[29] != prev_t[29];
    let transport_dirty = force_all || t_bits[12..=25] != prev_t[12..=25] || otq_bits != prev_otq;

    if strips_dirty {
        let [p0, p1] = &mut slab.pro_delta.strips_pro_params;
        let [u0, u1, u2, u3] = &mut slab.ultra_delta.strips_ultra_params;
        let hots = [
            &mut slab.lite.strip0_params,
            &mut slab.full_delta.strip1_params,
            p0,
            p1,
            u0,
            u1,
            u2,
            u3,
        ];
        let cold = &mut slab.cold.as_mut_slice()[0];
        let active_strips = cold.active_strips;
        let f_s_core = cold.zoh.f_s_core;
        for s in 0..active_strips {
            let mask = StripLatchDirtyMask {
                l_g_dirty,
                l_k_dirty,
                sd_dirty,
                ro_dirty,
                hwy_vt_dirty,
                gs_dirty: force_all || gs_bits[s] != prev_gs[s],
            };
            apply_strip_ctrl_latch_cached::<B>(
                &mut *hots[s],
                &mut cold.decoded_strip_params[s],
                &cold.strip_meta[s],
                &t,
                &z_stage,
                &z_head,
                g_strip[s],
                f_s_core,
                mask,
            );
        }
        if poles_dirty {
            cold.modal_poles_dirty = true;
        }
    }

    if q_dirty {
        let (wq, f_s_vm, rho_vm) = (
            slab.cold().wire_quantizer,
            slab.cold().zoh.f_s_vm,
            slab.cold().zoh.rho_vm as f32,
        );
        let base_gamma = clamp_finite_f32(wq.gamma_bc.get(), 0.0, 1.0, 0.0);
        let base_beta = clamp_finite_f32(fp16_to_f32(wq.beta_q_fp16.get()), 0.0, 16.0, 0.0);
        let base_kappa = clamp_finite_f32(fp16_to_f32(wq.kappa_h_fp16.get()), 0.0, 1.0, 0.0);
        let (gamma_bc, _zoh_mod, beta_q) = eval_op_n_pre_modulated(base_gamma, 0.0, base_beta, &t);
        let hoisted = compute_pooled_q_hoisted(
            gamma_bc,
            wq.zoh_rate_hz.get(),
            beta_q,
            base_kappa,
            f_s_vm,
            rho_vm,
        );
        slab.cold_mut().op_n_pre_hoisted = hoisted;
        slab.lite.pooled_q.state.apply_hoisted(&hoisted);
        slab.cold_mut().pooled_q_post.state.apply_hoisted(&hoisted);
    }

    if refl_gain_dirty {
        let refl_gain = eval_op_t_refl_gain_mod(t[22]);
        slab.lite.t_refl_gain_eff_fp16 = f32_to_fp16(refl_gain);
    }

    if d0_front_dirty {
        let bias = eval_d0_front_vca_log_bias_slot30(t[30]);
        slab.lite.d0_front.latch_slot30_bias_oct(bias);
    }

    if slot31_dirty {
        slab.lite.slot31_lr_gain_fp16 = [
            f32_to_fp16(clamp_finite_f32(slot31_lr[0], 0.0625, 16.0, 1.0)),
            f32_to_fp16(clamp_finite_f32(slot31_lr[1], 0.0625, 16.0, 1.0)),
        ];
    }

    if phasor_dirty {
        let (fs_vm, inv_fs_vm, base_f, m_core) = (
            slab.cold().zoh.f_s_vm as f32,
            slab.cold().zoh.inv_f_s_vm(),
            slab.cold().base_phasor_freq_hz,
            slab.cold().zoh.m_core,
        );
        let mut inc_core = [0_u32; 4];
        for (l, dst) in inc_core.iter_mut().enumerate() {
            let inc_vm = eval_phasor_inc_vm_q32(base_f[l], t[29], fs_vm, inv_fs_vm);
            *dst = eval_phasor_inc_core_multirate_q32(inc_vm, m_core) as u32;
        }
        slab.lite.phasors.inc = inc_core;
    }

    if transport_dirty {
        let slots = TransportModSlots::from_targets_32(&t);
        let active_q = slab.cold().active_transport_quads.min(TRANSPORT_MAX_QUADS);
        for q in 0..active_q {
            let mut quad = *slab.transport_quad_hot(q);
            {
                let base = q * 4;
                let route = QuadCtrlRoute::from_op_t_q4([
                    op_t_q[base],
                    op_t_q[base + 1],
                    op_t_q[base + 2],
                    op_t_q[base + 3],
                ]);
                let cold = slab.cold_mut();
                let (ext, sch, meta, eff, rt) = (
                    cold.transport_ext.get_mut(q),
                    cold.transport_schroeder.get_mut(q),
                    &cold.transport_quad_meta[q],
                    &mut cold.transport_quad_eff[q],
                    &mut cold.transport_quad_runtime[q],
                );
                latch_quad_nonslew_targets(&mut quad, meta, &slots, &route, (ext, sch), eff, rt);
            }
            *slab.transport_quad_hot_mut(q) = quad;
        }
    }

    let cold = slab.cold_mut();
    cold.hoisted_initialized = true;
    cold.hoisted_stage_bits = t_bits;
    cold.hoisted_z_stage_bits = zs_bits;
    cold.hoisted_z_head_bits = zh_bits;
    cold.hoisted_g_strip_bits = gs_bits;
    cold.hoisted_op_t_q_bits = otq_bits;
    cold.hoisted_slot31_bits = s31_bits;
}

/// Hoists latched `ControlBus` targets into hot strip, front `D_0`, pooled `Q`, `Phasor`, and
/// `Transport` registers (`#[inline(never)]`).
#[inline(never)]
pub fn hoist_core_quads_and_readouts<B: GraphBackend>(slab: &mut SonaHotSlab<'_, B>) {
    hoist_core_quads_and_readouts_inline(slab);
}

#[inline(always)]
fn step_control_tick_3khz_inner<B: GraphBackend>(
    slab: &mut SonaHotSlab<'_, B>,
    immediate_snap: bool,
) {
    let t = slab.cold().latched_stage_params;
    let tank_psi_delta = clamp_finite_f32(t[14], -PI, PI, 0.0);

    let active_q = slab.cold().active_transport_quads.min(TRANSPORT_MAX_QUADS);
    let (bus_lfo_phase, bus_lfo_inc, bus_lfo_skew) =
        if let Some(bus) = slab.cold().ctrl_bus.as_ref() {
            (bus.lfo_phase_q32, bus.lfo_inc_vm_q32, bus.lfo_skew)
        } else {
            ([0; 4], [0; 4], [0.0; 4])
        };
    for q in 0..active_q {
        let mut quad = *slab.transport_quad_hot(q);
        {
            let cold = slab.cold_mut();
            let meta = &cold.transport_quad_meta[q];
            let eff = &mut cold.transport_quad_eff[q];
            let rt = &mut cold.transport_quad_runtime[q];
            let target_psi = eval_transport_target_psi(meta.base_psi, tank_psi_delta);
            let next_psi = if immediate_snap {
                target_psi
            } else {
                let delta =
                    (target_psi - quad.current_psi).clamp(-PSI_SLEW_MAX_RAD, PSI_SLEW_MAX_RAD);
                (quad.current_psi + delta).clamp(-PI, PI)
            };
            if next_psi.to_bits() != quad.current_psi.to_bits() {
                quad.current_psi = next_psi;
                let (c, s) = algebraic_unit_rotor_f32(next_psi);
                quad.cos_psi = c;
                quad.sin_psi = s;
                eff.cos_psi = c;
                eff.sin_psi = s;
            }
            latch_bound_lfo_lanes_3khz(
                &quad,
                meta,
                &bus_lfo_phase,
                &bus_lfo_inc,
                &bus_lfo_skew,
                rt,
            );
        }
        *slab.transport_quad_hot_mut(q) = quad;
    }

    hoist_core_quads_and_readouts(slab);
}

#[inline(always)]
pub(crate) fn step_control_tick_3khz_inline<B: GraphBackend>(slab: &mut SonaHotSlab<'_, B>) {
    step_control_tick_3khz_inner(slab, false);
}

/// Executes one `3 kHz` control boundary tick (`Transport` slew, strip hoist, `modal_poles_q8`).
#[inline(never)]
pub fn step_control_tick_3khz<B: GraphBackend>(slab: &mut SonaHotSlab<'_, B>) {
    step_control_tick_3khz_inner(slab, false);
}

/// Evaluates `ControlBus` at initialization, `reset`, or `switch_tier` and snaps all targets
/// immediately (`0` slew lag).
pub fn latch_immediate_at_init_or_reset<B: GraphBackend>(slab: &mut SonaHotSlab<'_, B>) {
    {
        let cold = slab.cold_mut();
        if let Some(bus) = cold.ctrl_bus.as_mut() {
            bus.eval_static_and_snap_if_dirty();
            cold.latched_stage_params = *bus.current_stage_params();
            cold.latched_z_stage = bus.current_z_stage_16();
            cold.latched_z_head = bus.z_head_full();
            cold.latched_g_strip = bus.g_strip_eff();
            cold.latched_op_t_q = bus.op_t_q();
            cold.latched_slot31_lr = bus.slot31_lr_gains();
        }
        cold.hoisted_initialized = false;
        cold.ctrl_latch_pending = false;
    }
    step_control_tick_3khz_inner(slab, true);
}
