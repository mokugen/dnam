//! `SONA v5.0` runtime tier switching (`48`-frame click-free crossfade, preserving Strip 0 &
//! phasors), host sample-rate re-timing (`44.1..384 kHz`), `Live`/`Master` bounce switching,
//! deterministic zero-DC reset, and dual-latch `Op-T` host write locking
//! (`#![no_std]`, `!alloc`, `#![forbid(unsafe_code)]`, `ADR-0030`).

#![forbid(unsafe_code)]

use dnam_kernels::{
    QUAD_FLAG_HAS_EXT, QUAD_FLAG_HOST_WRITE_LOCK, SONA_V5_MAX_STRIPS, SONA_V5_TIER_COUNT,
    compute_t1_dc_blocker_coeffs_clamped, interpolate_hilbert_h1_alphas_f64,
    os_rate_bracket_from_sr_hz,
};

use crate::bin::TRANSPORT_FLAG_EXT_F32;
use crate::control::bus::laws::{
    eval_op_t_freeze_mix_eff, eval_phasor_inc_core_multirate_q32, eval_phasor_inc_vm_q32,
};
use crate::graph::GraphBackend;
use crate::graph::oversample::RenderMode;
use crate::graph::t_reflections::{
    T_REFL_EXT_RING_CAP, T_REFL_EXT_STORAGE_F32_LEN, T_REFL_INLINE_RING_CAP, TransportReflBank16Hot,
};
use crate::graph::transport::{
    QuadEffectiveTargets, QuadHydrateConfig, TRANSPORT_MAX_QUADS, TransportQuadHotCompact,
    compute_quad_ext_requirements, compute_schroeder_requirements, latch_quad_nonslew_targets,
};
use crate::graph::zoh::ZohRateContext;
use crate::types::{Tier, VmError};

use super::super::ctrl_latch::{hoist_core_quads_and_readouts, latch_immediate_at_init_or_reset};
use super::super::hot_tiers::MAX_T_REFL_BANKS;
use super::super::layout::{
    FLAG_OS2X, FLAG_REFL_EXT_RING, FLAG_XFADE_ACTIVE, SonaHotSlab, TIER_SWITCH_XFADE_SAMPLES,
    TIER_UPSHIFT_RAMP_FRAMES,
};
use super::super::strip_hot::{AtomicStripStateHot, retime_strip_core_rate};
use super::{
    banks_for_tier, hydrate_d0_front_from_wire, refl_wires_need_ext_ring, strips_for_tier,
};

pub(super) fn setup_phasor_increments_with_mod<B: GraphBackend>(
    slab: &mut SonaHotSlab<'_, B>,
    zoh: &ZohRateContext,
    slot29: f32,
) {
    let inv_fs = zoh.inv_f_s_vm();
    let fs_vm_f32 = zoh.f_s_vm as f32;
    let m_core = zoh.m_core;
    let base_freqs = slab.cold().base_phasor_freq_hz;
    let mut inc_core = [0_u32; 4];
    for (i, dst) in inc_core.iter_mut().enumerate() {
        let inc_vm = eval_phasor_inc_vm_q32(base_freqs[i], slot29, fs_vm_f32, inv_fs);
        *dst = eval_phasor_inc_core_multirate_q32(inc_vm, m_core) as u32;
    }
    slab.lite.phasors.inc = inc_core;
}

pub(super) fn setup_phasor_increments<B: GraphBackend>(
    slab: &mut SonaHotSlab<'_, B>,
    zoh: &ZohRateContext,
) {
    setup_phasor_increments_with_mod(slab, zoh, 0.0);
}

fn reset_tier_highway_oversamplers<B: GraphBackend>(
    slab: &mut SonaHotSlab<'_, B>,
    tier_idx: usize,
) {
    let cold = slab.cold_mut();
    cold.tier_live_os_2ch[tier_idx].reset();
    cold.tier_live_os_1ch[tier_idx].reset();
    cold.tier_master_os_2ch[tier_idx].reset();
    cold.tier_master_os_1ch[tier_idx].reset();
    cold.tier_sharpener_2ch[tier_idx].reset();
    cold.tier_sharpener_1ch[tier_idx].reset();
}

fn zero_newly_activated_tier_states<B: GraphBackend>(
    slab: &mut SonaHotSlab<'_, B>,
    from_tier: Tier,
    to_tier: Tier,
) {
    let from_s = strips_for_tier(from_tier);
    let to_s = strips_for_tier(to_tier);
    if to_s > from_s {
        for s in from_s..to_s {
            *slab.strip_state_mut(s) = AtomicStripStateHot::zero();
        }
    }
    let from_b = banks_for_tier(from_tier);
    let to_b = banks_for_tier(to_tier);
    if to_b > from_b {
        for b in from_b..to_b {
            slab.cold_mut().refl_damp[b].reset();
            reset_tier_highway_oversamplers(slab, b);
            let mut hot = *slab.transport_quad_hot(b);
            {
                let cold = slab.cold_mut();
                let ext_opt = Some(&mut cold.transport_ext[b]);
                let sch_opt = Some(&mut cold.transport_schroeder[b]);
                hot.reset(ext_opt, None, sch_opt);
                cold.transport_quad_runtime[b].reset_preserving_inc(&hot);
            }
            *slab.transport_quad_hot_mut(b) = hot;
        }
    }
}

/// Switches active tier in-place (`0` RT allocs, `0` Strip 0 reset, preserving `phasors.phase`
/// and starting the deterministic `48`-frame output crossfade; `REQ-5.4`).
pub fn switch_tier<B: GraphBackend>(
    slab: &mut SonaHotSlab<'_, B>,
    to_tier: Tier,
) -> Result<(), VmError> {
    if to_tier.index() > slab.cold().retained_tier.index() {
        return Err(VmError::InvalidTier);
    }
    let from_tier = slab.lite.tier;
    if from_tier == to_tier {
        return Ok(());
    }
    let prev_zoh = slab.cold().zoh;
    let zoh = ZohRateContext::compute(
        prev_zoh.reference_rate_hz,
        prev_zoh.host_rate_hz,
        prev_zoh.render_mode,
    )?;

    zero_newly_activated_tier_states(slab, from_tier, to_tier);

    let new_strips = strips_for_tier(to_tier);
    let new_banks = banks_for_tier(to_tier);
    slab.set_flag(FLAG_OS2X, zoh.m_core >= 2);
    slab.lite.tier = to_tier;
    {
        let cold = slab.cold_mut();
        cold.zoh = zoh;
        cold.active_strips = new_strips;
        cold.active_refl_banks = new_banks;
        cold.active_transport_quads = new_banks;
        cold.hoisted_initialized = false;
        if let Some(bus) = cold.ctrl_bus.as_mut() {
            bus.mark_dirty_for_tier_switch(to_tier);
        }
    }

    setup_phasor_increments(slab, &zoh);
    sync_transport_crossbar_latency_masks(slab, to_tier, &zoh);
    if to_tier.index() > from_tier.index() {
        let cold = slab.cold_mut();
        cold.xfade_rem = 0;
        cold.tier_ramp_rem = TIER_UPSHIFT_RAMP_FRAMES;
        cold.tier_ramp_from_strips = strips_for_tier(from_tier) as u8;
        cold.tier_ramp_from_banks = banks_for_tier(from_tier) as u8;
        slab.set_flag(FLAG_XFADE_ACTIVE, false);
    } else {
        let cold = slab.cold_mut();
        cold.tier_ramp_rem = 0;
        cold.tier_ramp_from_strips = 0;
        cold.tier_ramp_from_banks = 0;
        cold.xfade_rem = TIER_SWITCH_XFADE_SAMPLES;
        slab.set_flag(FLAG_XFADE_ACTIVE, true);
    }
    latch_immediate_at_init_or_reset(slab);
    slab.refresh_modal_poles_q8();
    Ok(())
}

fn retime_with_mode<B: GraphBackend>(
    slab: &mut SonaHotSlab<'_, B>,
    new_host_rate_hz: f32,
    new_mode: RenderMode,
) -> Result<(), VmError> {
    let tier = slab.lite.tier;
    let ref_hz = slab.cold().zoh.reference_rate_hz;
    let zoh = ZohRateContext::compute(ref_hz, new_host_rate_hz, new_mode)?;

    let refl_wires = slab.cold().wire_refl_banks;
    let retained_q = banks_for_tier(slab.cold().retained_tier).min(TRANSPORT_MAX_QUADS);
    let need_refl_ext = refl_wires_need_ext_ring(&refl_wires, retained_q, zoh.f_s_vm);
    if need_refl_ext && slab.cold().refl_ext_ring.len() < T_REFL_EXT_STORAGE_F32_LEN {
        return Err(VmError::InsufficientBackingCapacity);
    }

    let wires = slab.cold().wire_transport_quads;
    let (decl_max, pow2, dc5) = (
        slab.cold().declared_max_delay_48k,
        slab.cold().ext_ring_pow2_frames,
        slab.cold().dc_blocker_pole_5hz,
    );
    {
        let cold = slab.cold();
        for (q, wire) in wires.iter().enumerate().take(retained_q) {
            let (has_ext, cap) = compute_quad_ext_requirements(wire, q, zoh.rho_vm, decl_max, pow2);
            let want_f32 = (wire.flags & TRANSPORT_FLAG_EXT_F32) != 0;
            if has_ext && cold.transport_ext[q].backing_frame_capacity_for(want_f32) < cap {
                return Err(VmError::InsufficientBackingCapacity);
            }
            let (_, _, _, sch_req) = compute_schroeder_requirements(wire, zoh.rho_vm);
            if sch_req > 0 && cold.transport_schroeder[q].backing_f32_capacity() < sch_req {
                return Err(VmError::InsufficientBackingCapacity);
            }
        }
    }

    let mode_changed = slab.cold().render_mode != new_mode;
    if mode_changed {
        {
            let cold = slab.cold_mut();
            cold.render_mode = new_mode;
            cold.master_os.reset();
            cold.live_os_mono.reset();
            cold.sharpener_1x_mono.reset();
        }
        for t in 0..SONA_V5_TIER_COUNT {
            reset_tier_highway_oversamplers(slab, t);
        }
        slab.lite.live_os.reset();
        slab.lite.sharpener_1x.reset();
    }

    let prev_refl_ext = slab.refl_ext_ring_active();
    slab.set_flag(FLAG_OS2X, zoh.m_core >= 2);
    slab.set_flag(FLAG_REFL_EXT_RING, need_refl_ext);
    if need_refl_ext != prev_refl_ext {
        let cold = slab.cold_mut();
        cold.y_strips_ring_l.fill(0.0);
        cold.y_strips_ring_r.fill(0.0);
        cold.y_strips_ring_pos = 0;
        cold.refl_ext_ring.as_mut_slice().fill(0.0);
    }
    slab.lite.os_rate_idx = os_rate_bracket_from_sr_hz(zoh.host_rate_hz);

    // Retime Pooled P (`H1` + `T1` DC) and front `1x` `D_0`.
    let (ai, aq) = interpolate_hilbert_h1_alphas_f64(zoh.f_s_core);
    let rem_hist = slab.cold().rem_hist;
    slab.lite
        .pooled_p
        .hilbert
        .remap_section_states_from_outputs(ai, aq, &rem_hist);
    let (dc_pole, _) = compute_t1_dc_blocker_coeffs_clamped(zoh.f_s_core);
    slab.lite.pooled_p.t1_dc.set_pole(dc_pole);
    let tr = slab.cold().wire_temporal_route;
    let prev_d0_env = slab.lite.d0_front.env_state;
    slab.lite.d0_front = hydrate_d0_front_from_wire(&tr, zoh.f_s_vm);
    slab.lite.d0_front.env_state = prev_d0_env;

    // Retime all strips (`L_0..L_5` prewarped tan + `D_0..D_3` ZOH pole).
    let retained_strips = strips_for_tier(slab.cold().retained_tier);
    for s in 0..retained_strips {
        let mut meta = slab.cold().strip_meta[s];
        retime_strip_core_rate(slab.strip_params_mut(s), &mut meta, zoh.f_s_core);
        slab.cold_mut().strip_meta[s] = meta;
    }

    // Retime `[16, 32, 48, 64]` `1x` `T` reflection banks.
    let refl_cap = if need_refl_ext {
        T_REFL_EXT_RING_CAP
    } else {
        T_REFL_INLINE_RING_CAP
    };
    for (b, rw) in refl_wires
        .iter()
        .enumerate()
        .take(retained_q.min(MAX_T_REFL_BANKS))
    {
        let bank_hot = TransportReflBank16Hot::from_wire(rw, zoh.f_s_vm, refl_cap);
        *slab.t_refl_bank_mut(b) = bank_hot;
        slab.cold_mut().base_refl_damp_pole_fp16[b] = bank_hot.damp_pole_fp16;
    }

    // Retime `ControlBus`.
    {
        let cold = slab.cold_mut();
        cold.zoh = zoh;
        if let Some(bus) = cold.ctrl_bus.as_mut() {
            bus.retime_sample_rate(zoh.f_s_vm as f32);
        }
    }

    // Retime `Transport` quads & Schroeder banks (preserving host write-lock bit).
    for (q, wire) in wires.iter().enumerate().take(retained_q) {
        let prev_lock = slab.transport_quad_hot(q).flags & QUAD_FLAG_HOST_WRITE_LOCK;
        let cfg = QuadHydrateConfig {
            quad_idx: q,
            fs_vm: zoh.f_s_vm,
            rho_vm: zoh.rho_vm,
            declared_max_delay_48k: decl_max,
            ext_ring_pow2_frames: pow2,
            dc_blocker_pole_5hz: dc5,
        };
        let (mut hot_q, meta_q) = TransportQuadHotCompact::from_wire(wire, &cfg)?;
        hot_q.flags |= prev_lock;
        let (has_ext, cap) = compute_quad_ext_requirements(wire, q, zoh.rho_vm, decl_max, pow2);
        let want_f32 = (wire.flags & TRANSPORT_FLAG_EXT_F32) != 0;
        {
            let cold = slab.cold_mut();
            cold.transport_ext[q].reconfigure_for_reload(has_ext, want_f32, cap)?;
            if has_ext {
                hot_q.flags |= QUAD_FLAG_HAS_EXT;
            } else {
                hot_q.flags &= !QUAD_FLAG_HAS_EXT;
            }
            cold.transport_schroeder[q].reconfigure_sample_rate(wire, zoh.rho_vm)?;
            cold.transport_quad_meta[q] = meta_q;
            cold.transport_quad_eff[q] = QuadEffectiveTargets::from_quad_and_meta(&hot_q, &meta_q);
            cold.transport_quad_runtime[q].init_from_quad_and_meta(&hot_q, &meta_q);
        }
        *slab.transport_quad_hot_mut(q) = hot_q;
    }

    let phasor_oct = slab.cold().latched_phasor_rate_oct;
    setup_phasor_increments_with_mod(slab, &zoh, phasor_oct);
    sync_transport_crossbar_latency_masks(slab, tier, &zoh);
    slab.cold_mut().hoisted_initialized = false;
    latch_immediate_at_init_or_reset(slab);
    slab.refresh_modal_poles_q8();
    Ok(())
}

/// Re-times all continuous-time operators across `44.1..384 kHz` with zero heap allocations.
pub fn retime_sample_rate<B: GraphBackend>(
    slab: &mut SonaHotSlab<'_, B>,
    new_host_rate_hz: f32,
) -> Result<(), VmError> {
    let mode = slab.cold().render_mode;
    retime_with_mode(slab, new_host_rate_hz, mode)
}

/// Selects [`RenderMode::Live`] (`false`) or [`RenderMode::Master`] (`true`).
pub fn set_offline_bounce<B: GraphBackend>(
    slab: &mut SonaHotSlab<'_, B>,
    offline: bool,
) -> Result<(), VmError> {
    set_render_mode(
        slab,
        if offline {
            RenderMode::Master
        } else {
            RenderMode::Live
        },
    )
}

/// Explicitly switches Core oversampling [`RenderMode`] between `Live` (`HB31_LIVE` `2x`) and
/// `Master` (`HB63 + z^-1 + HB23 + Box2` `4x`/`2x`) with zero heap allocations, updating only
/// Core-rate coefficients and `Op-T` crossbar `d_os_tap` while preserving `1x` host-rate perimeter
/// audio/control states (`ref[arch.bounce.oversampling]`).
pub fn set_render_mode<B: GraphBackend>(
    slab: &mut SonaHotSlab<'_, B>,
    mode: RenderMode,
) -> Result<(), VmError> {
    if slab.cold().render_mode == mode {
        return Ok(());
    }
    let tier = slab.lite.tier;
    let prev_zoh = slab.cold().zoh;
    let zoh = ZohRateContext::compute(prev_zoh.reference_rate_hz, prev_zoh.host_rate_hz, mode)?;

    slab.set_flag(FLAG_OS2X, zoh.m_core >= 2);
    slab.lite.live_os.reset();
    slab.lite.sharpener_1x.reset();
    for t in 0..SONA_V5_TIER_COUNT {
        reset_tier_highway_oversamplers(slab, t);
    }
    let (ai, aq) = interpolate_hilbert_h1_alphas_f64(zoh.f_s_core);
    let rem_hist = slab.cold().rem_hist;
    slab.lite
        .pooled_p
        .hilbert
        .remap_section_states_from_outputs(ai, aq, &rem_hist);
    let (dc_pole, _) = compute_t1_dc_blocker_coeffs_clamped(zoh.f_s_core);
    slab.lite.pooled_p.t1_dc.set_pole(dc_pole);

    let retained_strips = strips_for_tier(slab.cold().retained_tier).min(SONA_V5_MAX_STRIPS);
    for s in 0..retained_strips {
        let mut meta = slab.cold().strip_meta[s];
        retime_strip_core_rate(slab.strip_params_mut(s), &mut meta, zoh.f_s_core);
        slab.cold_mut().strip_meta[s] = meta;
    }

    let phasor_oct = {
        let cold = slab.cold_mut();
        cold.zoh = zoh;
        cold.render_mode = mode;
        cold.live_os_mono.reset();
        cold.master_os.reset();
        cold.sharpener_1x_mono.reset();
        cold.hoisted_initialized = false;
        cold.latched_phasor_rate_oct
    };

    setup_phasor_increments_with_mod(slab, &zoh, phasor_oct);
    sync_transport_crossbar_latency_masks(slab, tier, &zoh);
    hoist_core_quads_and_readouts(slab);
    slab.refresh_modal_poles_q8();
    Ok(())
}

/// Synchronizes per-quad `v_T` crossbar tap masks, tier-causal `quad_vt_causal_mask` (gated on
/// active `v_T -> Strip` readers in `q..active_q` and propagated backward across `M_series` and
/// `alpha_sum_fb`), `vt_tier_active_mask` (`0` cycles upsampling `v_T` when `w_vt == 0`), and
/// `D_os` latency subtraction (`ref[dsp.crossbar.top-of-frame]`, `ref[dsp.op-t.routing.per-quad-and-series]`).
pub(super) fn sync_transport_crossbar_latency_masks<B: GraphBackend>(
    slab: &mut SonaHotSlab<'_, B>,
    tier: Tier,
    zoh: &ZohRateContext,
) {
    let active_q = banks_for_tier(tier).min(TRANSPORT_MAX_QUADS);
    let d_os = zoh.os_latency_samples as f32;
    let op_t_nonzero = (slab.lite.op_t_gain_fp16 & 0x7FFF) != 0;

    let mut tier_reads_vt = [false; TRANSPORT_MAX_QUADS];
    for (t, dst) in tier_reads_vt.iter_mut().enumerate().take(active_q) {
        let tier_strip_range = match t {
            0 => 0..1,
            1 => 1..2,
            2 => 2..4,
            _ => 4..8,
        };
        *dst = tier_strip_range
            .into_iter()
            .any(|s| slab.strip_params(s).vt_active != 0);
    }

    let mut cb_masks = [0_u8; TRANSPORT_MAX_QUADS];
    let mut has_wet_taps = [false; TRANSPORT_MAX_QUADS];
    let mut direct_vt_export_mask = 0_u8;

    for q in 0..active_q {
        let mut raw_mask = 0_u8;
        for k in 0..4 {
            let [wl, wr] = slab.opt_to_lr_fp16(q * 4 + k);
            if (wl & 0x7FFF) != 0 || (wr & 0x7FFF) != 0 {
                raw_mask |= 1 << k;
            }
        }
        let has_vt_reader = tier_reads_vt[q..active_q].iter().any(|&r| r);
        let active_cb_mask = if op_t_nonzero && raw_mask != 0 && has_vt_reader {
            raw_mask
        } else {
            0
        };
        cb_masks[q] = active_cb_mask;
        if active_cb_mask != 0 {
            direct_vt_export_mask |= 1 << q;
        }
        let q_hot = slab.transport_quad_hot(q);
        has_wet_taps[q] = q_hot.wet_tap_l_fp16.iter().any(|&w| (w & 0x7FFF) != 0)
            || q_hot.wet_tap_r_fp16.iter().any(|&w| (w & 0x7FFF) != 0);
    }

    let mut vt_tier_active_mask = 0_u8;
    for (t, &reads_vt) in tier_reads_vt.iter().enumerate().take(active_q) {
        let prefix_quads_export = (direct_vt_export_mask & ((1_u8 << (t + 1)) - 1)) != 0;
        if reads_vt && prefix_quads_export {
            vt_tier_active_mask |= 1 << t;
        }
    }

    let mut quad_vt_causal_mask = direct_vt_export_mask;
    {
        let cold = slab.cold();
        for q in (1..active_q).rev() {
            if (quad_vt_causal_mask & (1 << q)) != 0 {
                let meta_q = &cold.transport_quad_meta[q];
                let uses_prefix_sum = meta_q.alpha_sum_fb.abs() > 0.0;
                for src in 0..q {
                    if uses_prefix_sum || meta_q.m_series_row[src].abs() > 0.0 {
                        quad_vt_causal_mask |= 1 << src;
                    }
                }
            }
        }
    }

    slab.lite.quad_vt_causal_mask = quad_vt_causal_mask;
    slab.lite.vt_tier_active_mask = vt_tier_active_mask;

    let cold = slab.cold_mut();
    for q in 0..active_q {
        let mut series_out = false;
        for dst in (q + 1)..active_q {
            if cold.transport_quad_meta[dst].m_series_row[q].abs() > 0.0 {
                series_out = true;
            }
        }
        let has_wet_or_series =
            has_wet_taps[q] || series_out || cold.transport_quad_meta[q].alpha_sum_fb.abs() > 0.0;
        let mask = cb_masks[q];
        let mut d_os_tap = [0.0_f32; 4];
        for (k, dst_d) in d_os_tap.iter_mut().enumerate() {
            if (mask & (1 << k)) != 0 {
                *dst_d = d_os;
            }
        }
        cold.transport_quad_meta[q].cb_tap_mask = mask;
        cold.transport_quad_meta[q].d_os = d_os;
        cold.transport_quad_meta[q].d_os_tap = d_os_tap;
        cold.transport_quad_meta[q].has_wet_or_series_out = has_wet_or_series;

        cold.transport_quad_eff[q].cb_tap_mask = mask;
        cold.transport_quad_eff[q].d_os = d_os;
        cold.transport_quad_eff[q].d_os_tap = d_os_tap;
        cold.transport_quad_eff[q].has_wet_or_series_out = has_wet_or_series;
    }
}

/// Restores deterministic resting zero equilibrium across every strip, `1x` `T` reflections and
/// quads, `D_0` front sensory detector, `Pooled P/Q`, oversamplers, and `ControlBus`, preserving
/// `HOST_WRITE_LOCK` (bit 2).
pub fn reset_to_dc_equilibrium<B: GraphBackend>(slab: &mut SonaHotSlab<'_, B>) {
    for s in 0..SONA_V5_MAX_STRIPS {
        *slab.strip_state_mut(s) = AtomicStripStateHot::zero();
    }
    for b in 0..MAX_T_REFL_BANKS {
        slab.cold_mut().refl_damp[b].reset();
    }
    for t in 0..SONA_V5_TIER_COUNT {
        reset_tier_highway_oversamplers(slab, t);
    }
    slab.lite.live_os.reset();
    slab.lite.sharpener_1x.reset();
    slab.lite.pooled_p.reset_state();
    slab.lite.d0_front.reset();
    slab.lite.pooled_q.reset();
    slab.lite.phasors.phase = slab.cold().base_phasor_init_phase_q32;
    slab.lite.transport0_ring = [[0; 4]; crate::graph::transport::TRANSPORT_INLINE_QUAD0_CAP];
    slab.lite.sample_tick = 0;
    slab.set_flag(FLAG_XFADE_ACTIVE, false);

    for q in 0..TRANSPORT_MAX_QUADS {
        let mut hot = *slab.transport_quad_hot(q);
        {
            let cold = slab.cold_mut();
            let ext_opt = Some(&mut cold.transport_ext[q]);
            let sch_opt = Some(&mut cold.transport_schroeder[q]);
            hot.reset(ext_opt, None, sch_opt);
            cold.transport_quad_runtime[q].reset_preserving_inc(&hot);
        }
        *slab.transport_quad_hot_mut(q) = hot;
    }

    let cold = slab.cold_mut();
    cold.master_os.reset();
    cold.live_os_mono.reset();
    cold.sharpener_1x_mono.reset();
    cold.pooled_q_post.reset();
    cold.u_1x_ring_l.fill(0.0);
    cold.u_1x_ring_r.fill(0.0);
    cold.u_1x_ring_pos = 0;
    cold.y_strips_ring_l.fill(0.0);
    cold.y_strips_ring_r.fill(0.0);
    cold.y_strips_ring_pos = 0;
    cold.refl_ext_ring.as_mut_slice().fill(0.0);
    cold.d0_env_accum = [0.0; 4];
    cold.d0_env_sub_count = 0;
    cold.last_d0_q_env = [0.0; 4];
    cold.rem_hist = dnam_kernels::HilbertH1RemapHistory::default();
    cold.xfade_rem = 0;
    cold.xfade_prev_out = [0.0; 2];
    cold.tier_ramp_rem = 0;
    cold.tier_ramp_from_strips = 0;
    cold.tier_ramp_from_banks = 0;
    cold.saturation_flags = 0;
    cold.hoisted_initialized = false;
    if let Some(bus) = cold.ctrl_bus.as_mut() {
        bus.reset();
    }
    latch_immediate_at_init_or_reset(slab);
}

/// Sets or clears `QUAD_FLAG_HOST_WRITE_LOCK` (bit 2) across all retained `TransportQuad`s and
/// refreshes effective `freeze_mix` (`0` allocs, `0 FDIV`).
pub fn set_quad_write_enable<B: GraphBackend>(slab: &mut SonaHotSlab<'_, B>, locked: bool) {
    let (retained_q, quad_slots, quad_routes) = {
        let cold = slab.cold();
        (
            banks_for_tier(cold.retained_tier).min(TRANSPORT_MAX_QUADS),
            cold.latched_quad_slots,
            cold.latched_quad_routes,
        )
    };
    for q in 0..retained_q {
        let mut quad = *slab.transport_quad_hot(q);
        let slots = &quad_slots[q];
        let route = &quad_routes[q];
        {
            let cold = slab.cold_mut();
            let meta = &cold.transport_quad_meta[q];
            let mu_eff =
                eval_op_t_freeze_mix_eff(meta.base_freeze_mix, slots.op_t_freeze_mix_delta, locked);
            quad.set_host_write_lock(locked, cold.transport_ext.get_mut(q), mu_eff);
            let (ext, sch, eff, rt) = (
                cold.transport_ext.get_mut(q),
                cold.transport_schroeder.get_mut(q),
                &mut cold.transport_quad_eff[q],
                &mut cold.transport_quad_runtime[q],
            );
            latch_quad_nonslew_targets(&mut quad, meta, slots, route, (ext, sch), eff, rt);
        }
        *slab.transport_quad_hot_mut(q) = quad;
    }
}

/// Alias matching [`SonaHotSlab`] naming (`set_op_t_write_enable`).
#[inline]
pub fn set_op_t_write_enable<B: GraphBackend>(slab: &mut SonaHotSlab<'_, B>, locked: bool) {
    set_quad_write_enable(slab, locked);
}

#[cfg(all(test, feature = "alloc"))]
mod tests {
    use zerocopy::byteorder::little_endian::{F32, U16};

    use super::*;
    use crate::bin::arena_wire::{
        Arena0LiteWire, Arena1FullDeltaWire, Arena2ProDeltaWire, Arena3UltraDeltaWire,
        SonaV5AtomicStripWire,
    };
    use crate::bin::{DNBN_FLAG_STEREO_OUT, DnamBinBuildInput, DnamBinView, encode_dnam_bin};
    use crate::graph::slab::hydrate::hydrate_slab_owned;
    use crate::graph::slab::microchunk::{process_block_sona, step_frame_sona};
    use crate::math::{DefaultMathBackend, f32_to_fp16};

    fn make_active_strip(gain: f32) -> SonaV5AtomicStripWire {
        let mut s = SonaV5AtomicStripWire::identity();
        s.w_in_mid_fp16 = [U16::new(f32_to_fp16(0.5)); 4];
        s.stages_l[5].k_fp16 = [U16::new(f32_to_fp16(1.0)); 4];
        s.stages_d[0].tau_atk_inv_hz = [F32::new(100.0); 4];
        s.stages_d[0].tau_rel_inv_hz = [F32::new(2.0); 4];
        s.stages_d[0].beta_rect_fp16 = [U16::new(f32_to_fp16(0.8)); 4];
        s.stages_s[0].drive_fp16 = [U16::new(f32_to_fp16(1.4)); 4];
        s.stages_s[0].lin_mix_fp16 = [U16::new(f32_to_fp16(0.25)); 4];
        s.hyst_rho_fp16[0] = [U16::new(f32_to_fp16(0.15)); 4];
        s.hyst_eta_fp16[0] = [U16::new(f32_to_fp16(0.4)); 4];
        s.w_ro_lr_f32[0][16] = F32::new(gain);
        s.w_ro_lr_f32[1][16] = F32::new(gain);
        s
    }

    fn build_ultra_test_bin(
        s1_active: bool,
        s2_active: bool,
        s4_active: bool,
    ) -> alloc::vec::Vec<u8> {
        let mut a0 = Arena0LiteWire::default_v5();
        a0.meta_and_pooled_pq.cell_desc.tier_flags = U16::new(0x000F);
        a0.strip_0 = make_active_strip(0.6);
        let mut a1 = Arena1FullDeltaWire::default_v5();
        if s1_active {
            a1.strip_1 = make_active_strip(0.35);
            a1.reflections_full.delay_samples_48k[0] = F32::new(12.5);
            a1.reflections_full.gain_l_f32[0] = F32::new(0.25);
            a1.reflections_full.gain_r_f32[0] = F32::new(0.25);
        }
        let mut a2 = Arena2ProDeltaWire::default_v5();
        if s2_active {
            a2.strips_pro[0] = make_active_strip(0.25);
        }
        let mut a3 = Arena3UltraDeltaWire::default_v5();
        if s4_active {
            a3.strips_ultra[0] = make_active_strip(0.2);
        }
        encode_dnam_bin(&DnamBinBuildInput {
            reference_sample_rate_hz: 48_000,
            header_flags: DNBN_FLAG_STEREO_OUT,
            ext_ring_pow2_frames: 0,
            ext_ring_lines: 0,
            ext_ring_format: 0,
            declared_max_delay_48k: 128,
            dc_blocker_pole_5hz: crate::math::TANK_DC_BLOCKER_48K_F32,
            tail_time_ms: 100.0,
            switch_xfade_samples: 64,
            content_hash_prefix: [1; 8],
            controls: &[],
            tsyn: &[],
            arena0: &a0,
            arena1: Some(&a1),
            arena2: Some(&a2),
            arena3: Some(&a3),
        })
        .unwrap()
    }

    #[test]
    fn test_dormant_strip_exec_mask_zero_ulp_skip_and_upshift_64_frame_ramp_chunk_parity() {
        // 1. Dormant upper strips (s1..s7 silent) have exec_mask == 0b0000_0001 and 0-ULP parity
        //    against Lite AND forced full-mask execution.
        let dormant_bin = build_ultra_test_bin(false, false, false);
        let view = DnamBinView::parse(&dormant_bin).unwrap();
        let mut lite =
            hydrate_slab_owned::<DefaultMathBackend>(&view, Tier::Lite, 48_000.0, false).unwrap();
        let mut ultra_skip =
            hydrate_slab_owned::<DefaultMathBackend>(&view, Tier::Ultra, 48_000.0, false).unwrap();
        assert_eq!(ultra_skip.cold().active_strip_exec_mask, 0b0000_0001);

        let in_l: [f32; 96] = core::array::from_fn(|i| 0.4 * ((i as f32) * 0.19).sin());
        let in_r: [f32; 96] = core::array::from_fn(|i| -0.35 * ((i as f32) * 0.13).cos());
        let (mut ll, mut lr) = ([0.0_f32; 96], [0.0_f32; 96]);
        let (mut ul, mut ur) = ([0.0_f32; 96], [0.0_f32; 96]);
        process_block_sona(&mut lite, &in_l, &in_r, &mut ll, &mut lr).unwrap();
        process_block_sona(&mut ultra_skip, &in_l, &in_r, &mut ul, &mut ur).unwrap();
        for i in 0..96 {
            assert_eq!(ul[i].to_bits(), ll[i].to_bits(), "dormant skip L@{i}");
            assert_eq!(ur[i].to_bits(), lr[i].to_bits(), "dormant skip R@{i}");
        }

        // 2. Upward switch (Lite -> Ultra) with dormant upper strips leaves lower-tier audio 0-ULP
        //    un-muffled across every single frame (no 48-frame output IIR crossfade on upshift!).
        let mut up_dormant =
            hydrate_slab_owned::<DefaultMathBackend>(&view, Tier::Lite, 48_000.0, false).unwrap();
        let mut ref_lite =
            hydrate_slab_owned::<DefaultMathBackend>(&view, Tier::Lite, 48_000.0, false).unwrap();
        let (mut a_l, mut a_r) = ([0.0_f32; 96], [0.0_f32; 96]);
        let (mut b_l, mut b_r) = ([0.0_f32; 96], [0.0_f32; 96]);
        process_block_sona(
            &mut up_dormant,
            &in_l[..32],
            &in_r[..32],
            &mut a_l[..32],
            &mut a_r[..32],
        )
        .unwrap();
        process_block_sona(
            &mut ref_lite,
            &in_l[..32],
            &in_r[..32],
            &mut b_l[..32],
            &mut b_r[..32],
        )
        .unwrap();
        switch_tier(&mut up_dormant, Tier::Ultra).unwrap();
        assert_eq!(up_dormant.cold().tier_ramp_rem, TIER_UPSHIFT_RAMP_FRAMES);
        assert_eq!(up_dormant.cold().xfade_rem, 0);
        process_block_sona(
            &mut up_dormant,
            &in_l[32..],
            &in_r[32..],
            &mut a_l[32..],
            &mut a_r[32..],
        )
        .unwrap();
        process_block_sona(
            &mut ref_lite,
            &in_l[32..],
            &in_r[32..],
            &mut b_l[32..],
            &mut b_r[32..],
        )
        .unwrap();
        assert_eq!(up_dormant.cold().tier_ramp_rem, 0);
        for i in 0..96 {
            assert_eq!(
                a_l[i].to_bits(),
                b_l[i].to_bits(),
                "upshift lower-tier un-muffled L@{i}"
            );
            assert_eq!(
                a_r[i].to_bits(),
                b_r[i].to_bits(),
                "upshift lower-tier un-muffled R@{i}"
            );
        }

        // 3. Active upper strips + reflections: upward switch (Lite -> Ultra) and downward switch
        //    (Ultra -> Lite) preserve 0-ULP process(1) == process(16) chunk-split parity!
        let active_bin = build_ultra_test_bin(true, true, true);
        let active_view = DnamBinView::parse(&active_bin).unwrap();
        let mut blk =
            hydrate_slab_owned::<DefaultMathBackend>(&active_view, Tier::Lite, 48_000.0, false)
                .unwrap();
        let mut stp =
            hydrate_slab_owned::<DefaultMathBackend>(&active_view, Tier::Lite, 48_000.0, false)
                .unwrap();

        let (mut bl, mut br) = ([0.0_f32; 96], [0.0_f32; 96]);
        let (mut sl, mut sr) = ([0.0_f32; 96], [0.0_f32; 96]);
        process_block_sona(
            &mut blk,
            &in_l[..16],
            &in_r[..16],
            &mut bl[..16],
            &mut br[..16],
        )
        .unwrap();
        for i in 0..16 {
            (sl[i], sr[i]) = step_frame_sona(&mut stp, in_l[i], in_r[i]).unwrap();
        }
        switch_tier(&mut blk, Tier::Ultra).unwrap();
        switch_tier(&mut stp, Tier::Ultra).unwrap();
        assert_eq!(blk.cold().active_strip_exec_mask, 0b0001_0111);
        for c in (16..96).step_by(16) {
            process_block_sona(
                &mut blk,
                &in_l[c..c + 16],
                &in_r[c..c + 16],
                &mut bl[c..c + 16],
                &mut br[c..c + 16],
            )
            .unwrap();
        }
        for i in 16..96 {
            (sl[i], sr[i]) = step_frame_sona(&mut stp, in_l[i], in_r[i]).unwrap();
        }
        for i in 0..96 {
            assert_eq!(
                bl[i].to_bits(),
                sl[i].to_bits(),
                "upshift chunk parity L@{i}"
            );
            assert_eq!(
                br[i].to_bits(),
                sr[i].to_bits(),
                "upshift chunk parity R@{i}"
            );
        }

        // Downward switch: frozen-output 48-frame crossfade preserves 0-ULP chunk-split parity.
        switch_tier(&mut blk, Tier::Lite).unwrap();
        switch_tier(&mut stp, Tier::Lite).unwrap();
        assert_eq!(blk.cold().tier_ramp_rem, 0);
        assert_eq!(blk.cold().xfade_rem, TIER_SWITCH_XFADE_SAMPLES);
        let frozen_before = blk.cold().xfade_prev_out;
        let _ = step_frame_sona(&mut blk, in_l[0], in_r[0]).unwrap();
        let _ = step_frame_sona(&mut stp, in_l[0], in_r[0]).unwrap();
        assert_eq!(blk.cold().xfade_prev_out, frozen_before);
        let (mut dl, mut dr) = ([0.0_f32; 64], [0.0_f32; 64]);
        for c in (0..64).step_by(16) {
            process_block_sona(
                &mut blk,
                &in_l[c..c + 16],
                &in_r[c..c + 16],
                &mut dl[c..c + 16],
                &mut dr[c..c + 16],
            )
            .unwrap();
        }
        for i in 0..64 {
            let (fl, fr) = step_frame_sona(&mut stp, in_l[i], in_r[i]).unwrap();
            assert_eq!(
                dl[i].to_bits(),
                fl.to_bits(),
                "downshift chunk parity L@{i}"
            );
            assert_eq!(
                dr[i].to_bits(),
                fr.to_bits(),
                "downshift chunk parity R@{i}"
            );
        }
    }
}
