//! Cold `.dnam-bin` v5.0 hydration (`!alloc` [`hydrate_slab_from_dnam_bin`], owned
//! [`hydrate_slab_owned`], and zero-alloc in-place [`reload_slab_from_dnam_bin_in_place`])
//! (`#![no_std]`, `!alloc`, `#![forbid(unsafe_code)]`, `ADR-0030`).

#![forbid(unsafe_code)]

pub mod lifecycle;

#[cfg(feature = "alloc")]
use alloc::vec;
#[cfg(feature = "alloc")]
use core::marker::PhantomData;

use zerocopy::FromZeros;

#[cfg(feature = "alloc")]
use dnam_kernels::QUAD_FLAG_HAS_EXT;
use dnam_kernels::{
    SONA_V5_MAX_STRIPS, T1PlusParams, algebraic_unit_rotor_f32,
    compute_t1_dc_blocker_coeffs_clamped, interpolate_hilbert_h1_alphas_f64,
    os_rate_bracket_from_sr_hz,
};

use crate::bin::{
    DNBN_FLAG_SINGLE_INPUT, DNBN_FLAG_STEREO_OUT, DNBN_FLAG_WET_POLARITY_INV, DnamBinView,
    SONA_META_TRANSPORT_LFO, SONA_META_TRANSPORT_TAP_GAINS, SonaV5AtomicStripWire,
    TRANSPORT_FLAG_EXT_F32, TransportQuadWire, TransportReflectionBank16Wire,
    UnifiedTemporalRouteWire,
};
use crate::control::ControlBus;
use crate::graph::GraphBackend;
use crate::graph::d0_front::D0FrontHot;
use crate::graph::oversample::RenderMode;
use crate::graph::pooled_bus::{PooledBusPHot, PooledBusQHot};
use crate::graph::t_reflections::{
    T_REFL_EXT_RING_CAP, T_REFL_EXT_STORAGE_F32_LEN, T_REFL_INLINE_RING_CAP, TransportReflBank16Hot,
};
#[cfg(feature = "alloc")]
use crate::graph::transport::ring::ExtRingAllocSpec;
use crate::graph::transport::{
    PartitionedSchroederBank, QuadEffectiveTargets, QuadHydrateConfig, TRANSPORT_INLINE_QUAD0_CAP,
    TRANSPORT_MAX_QUADS, TransportExtRing, TransportQuadHotCompact, compute_quad_ext_requirements,
    compute_schroeder_requirements,
};
use crate::graph::zoh::ZohRateContext;
use crate::math::{clamp_finite_f32, exp_f64, f32_to_fp16, fp16_to_f32, powf_f64, rcp_nr6_f64};
use crate::types::{ColdBuf, Tier, VmError};

use super::ctrl_latch::latch_immediate_at_init_or_reset;
use super::hot_tiers::MAX_T_REFL_BANKS;
use super::layout::{
    FLAG_CROSSBAR_ACTIVE, FLAG_MONO_OUT, FLAG_OS2X, FLAG_REFL_EXT_RING, FLAG_SINGLE_INPUT,
    FLAG_WET_POLARITY_INV, SonaColdTail, SonaFullHotDelta, SonaHotSlab, SonaLiteHotPrefix,
    SonaProHotDelta, SonaSlabBacking, SonaUltraHotDelta,
};
use super::strip_hot::{AtomicStripStateHot, hydrate_strip_from_wire};

pub use lifecycle::{
    reset_to_dc_equilibrium, retime_sample_rate, set_offline_bounce, set_op_t_write_enable,
    set_quad_write_enable, set_render_mode, switch_tier,
};

/// Pre-allocated capacity headroom for zero-allocation in-place model reload
/// (`hydrate_slab_owned_with_headroom`, `SonaVm::open_dnam_bin_with_headroom_owned`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VmReloadHeadroom {
    pub min_controls: usize,
    pub min_cp1_contributors: usize,
    pub min_tsyn_entries: usize,
    pub ext_ring_fp16_frames_per_quad: usize,
    pub ext_ring_f32_frames_per_quad: usize,
    pub schroeder_f32_per_quad: usize,
}

impl VmReloadHeadroom {
    #[inline]
    #[must_use]
    pub const fn zero() -> Self {
        Self {
            min_controls: 0,
            min_cp1_contributors: 0,
            min_tsyn_entries: 0,
            ext_ring_fp16_frames_per_quad: 0,
            ext_ring_f32_frames_per_quad: 0,
            schroeder_f32_per_quad: 0,
        }
    }

    #[inline]
    #[must_use]
    pub const fn for_live_engine() -> Self {
        Self {
            min_controls: 255,
            min_cp1_contributors: 64,
            min_tsyn_entries: 32,
            ext_ring_fp16_frames_per_quad: 0,
            ext_ring_f32_frames_per_quad: 0,
            schroeder_f32_per_quad: 0,
        }
    }

    #[inline]
    #[must_use]
    pub const fn with_transport_headroom(
        mut self,
        ext_ring_fp16_frames_per_quad: usize,
        ext_ring_f32_frames_per_quad: usize,
        schroeder_f32_per_quad: usize,
    ) -> Self {
        self.ext_ring_fp16_frames_per_quad = ext_ring_fp16_frames_per_quad;
        self.ext_ring_f32_frames_per_quad = ext_ring_f32_frames_per_quad;
        self.schroeder_f32_per_quad = schroeder_f32_per_quad;
        self
    }
}

#[inline]
pub(super) fn strips_for_tier(tier: Tier) -> usize {
    match tier {
        Tier::Lite => 1,
        Tier::Full => 2,
        Tier::Pro => 4,
        Tier::Ultra => 8,
    }
}

#[inline]
pub(super) fn banks_for_tier(tier: Tier) -> usize {
    tier.index() + 1
}

fn wire_transport_quads_from_view(
    view: &DnamBinView<'_>,
) -> [TransportQuadWire; TRANSPORT_MAX_QUADS] {
    let mut quads = [view.arena0.transport_lite; TRANSPORT_MAX_QUADS];
    if let Some(a1) = view.arena1 {
        quads[1] = a1.transport_full;
    }
    if let Some(a2) = view.arena2 {
        quads[2] = a2.transport_pro;
    }
    if let Some(a3) = view.arena3 {
        quads[3] = a3.transport_ultra;
    }
    quads
}

fn wire_refl_banks_from_view(
    view: &DnamBinView<'_>,
) -> [TransportReflectionBank16Wire; MAX_T_REFL_BANKS] {
    let mut banks = [view.arena0.reflections_lite; MAX_T_REFL_BANKS];
    if let Some(a1) = view.arena1 {
        banks[1] = a1.reflections_full;
    }
    if let Some(a2) = view.arena2 {
        banks[2] = a2.reflections_pro;
    }
    if let Some(a3) = view.arena3 {
        banks[3] = a3.reflections_ultra;
    }
    banks
}

pub(super) fn refl_wires_need_ext_ring(
    banks: &[TransportReflectionBank16Wire; MAX_T_REFL_BANKS],
    retained_banks: usize,
    host_rate_hz: f64,
) -> bool {
    banks
        .iter()
        .take(retained_banks.min(MAX_T_REFL_BANKS))
        .any(|w| TransportReflBank16Hot::wire_needs_ext_ring(w, host_rate_hz))
}

fn wire_strip_ref<'a>(view: &'a DnamBinView<'a>, idx: usize) -> Option<&'a SonaV5AtomicStripWire> {
    match idx {
        0 => Some(&view.arena0.strip_0),
        1 => view.arena1.map(|a1| &a1.strip_1),
        2 => view.arena2.map(|a2| &a2.strips_pro[0]),
        3 => view.arena2.map(|a2| &a2.strips_pro[1]),
        4 => view.arena3.map(|a3| &a3.strips_ultra[0]),
        5 => view.arena3.map(|a3| &a3.strips_ultra[1]),
        6 => view.arena3.map(|a3| &a3.strips_ultra[2]),
        7 => view.arena3.map(|a3| &a3.strips_ultra[3]),
        _ => None,
    }
}

pub(super) fn hydrate_d0_front_from_wire(
    tr: &UnifiedTemporalRouteWire,
    f_s_vm_hz: f64,
) -> D0FrontHot {
    D0FrontHot::from_raw_fp16(
        tr.sense_in_l_fp16.map(|v| v.get()),
        tr.sense_in_r_fp16.map(|v| v.get()),
        tr.sense_vca_params_fp16.map(|v| v.get()),
        f_s_vm_hz,
    )
}

fn populate_v5_arenas_into_slab<B: GraphBackend>(
    view: &DnamBinView<'_>,
    slab: &mut SonaHotSlab<'_, B>,
    active_tier: Tier,
    zoh: &ZohRateContext,
) -> Result<(), VmError> {
    let meta = &view.arena0.meta_and_pooled_pq;
    let hdr_flags = view.header.flags.get();
    let meta_flags = meta.sona_meta_flags.get();

    // 1. Metadata, G_di, tier_gain_trim, and flags.
    slab.lite.g_di_lr = [
        clamp_finite_f32(meta.g_di_lr[0].get(), -16.0, 16.0, 0.0),
        clamp_finite_f32(meta.g_di_lr[1].get(), -16.0, 16.0, 0.0),
    ];
    let mut trims = [1.0_f32; 4];
    for (t, dst) in trims.iter_mut().enumerate() {
        let v = meta.tier_gain_trim[t].get();
        *dst = if v.is_finite() && v > 0.0 {
            v.clamp(0.0625, 16.0)
        } else {
            1.0
        };
    }

    // 2. Pooled P (`H1` + `T1` DC + `T1+` + `4x Q0.32` phasors + basis weights).
    let (ai, aq) = interpolate_hilbert_h1_alphas_f64(zoh.f_s_core);
    let (dc_pole, _) = compute_t1_dc_blocker_coeffs_clamped(zoh.f_s_core);
    slab.lite.pooled_p = PooledBusPHot::for_core_rate(zoh.f_s_core);
    slab.lite.pooled_p.hilbert.alpha_i = ai;
    slab.lite.pooled_p.hilbert.alpha_q = aq;
    slab.lite.pooled_p.t1_dc.set_pole(dc_pole);

    let inv_f_core = rcp_nr6_f64(zoh.f_s_core);
    let log2_trk = clamp_finite_f32(
        meta.op_p_fc_trk_log2_hz.get(),
        core::f32::consts::LOG2_10,
        14.0,
        7.643_856,
    );
    let fc_trk = powf_f64(2.0, f64::from(log2_trk));
    let pole_trk = exp_f64(-core::f64::consts::TAU * fc_trk * inv_f_core) as f32;
    let pole_sub = exp_f64(-core::f64::consts::TAU * 200.0 * inv_f_core) as f32;
    let t1_params = T1PlusParams {
        pole_trk: clamp_finite_f32(pole_trk, 0.0, dnam_kernels::MAX_PARALRU_R_F32, 0.99),
        pole_env_dc: dc_pole,
        pole_sub: clamp_finite_f32(pole_sub, 0.0, dnam_kernels::MAX_PARALRU_R_F32, 0.98),
        alpha_oct: clamp_finite_f32(fp16_to_f32(meta.op_p_alpha_oct_fp16.get()), 0.0, 2.0, 0.0),
        beta_oc2: clamp_finite_f32(fp16_to_f32(meta.op_p_beta_oc2_fp16.get()), 0.0, 2.0, 0.0),
        stereo_mix: clamp_finite_f32(fp16_to_f32(meta.op_p_stereo_mix_fp16.get()), 0.0, 2.0, 0.0),
        sub_band_mix: clamp_finite_f32(
            fp16_to_f32(meta.op_p_sub_band_mix_fp16.get()),
            0.0,
            2.0,
            0.0,
        ),
    }
    .clamped();

    let mut base_freqs = [0.0_f32; 4];
    let mut base_phases = [0_u32; 4];
    for j in 0..4 {
        base_freqs[j] = clamp_finite_f32(
            meta.phasor_freq_hz[j].get(),
            -0.49 * (zoh.f_s_vm as f32),
            0.49 * (zoh.f_s_vm as f32),
            0.0,
        );
        base_phases[j] = meta.phasor_init_phase_q32[j].get();
        let st_rad = clamp_finite_f32(
            fp16_to_f32(meta.phasor_stereo_phase_fp16[j].get()),
            -core::f32::consts::PI,
            core::f32::consts::PI,
            0.0,
        );
        let (c, s) = algebraic_unit_rotor_f32(st_rad);
        slab.lite.phasor_st_cos_fp16[j] = f32_to_fp16(c);
        slab.lite.phasor_st_sin_fp16[j] = f32_to_fp16(s);
    }
    for row in 0..3 {
        for j in 0..4 {
            slab.lite.carrier_basis_w_fp16[row][j] = meta.carrier_basis_w_fp16[row][j].get();
        }
    }
    let op_p_gain = clamp_finite_f32(
        fp16_to_f32(meta.crossbar_op_gains_fp16[0].get()),
        0.0,
        4.0,
        0.0,
    );
    let op_t_gain = clamp_finite_f32(
        fp16_to_f32(meta.crossbar_op_gains_fp16[1].get()),
        0.0,
        4.0,
        0.0,
    );
    slab.lite.op_p_gain_fp16 = f32_to_fp16(op_p_gain);
    slab.lite.op_t_gain_fp16 = f32_to_fp16(op_t_gain);

    // 3. Pooled Q (`pre_mix` / `post_mix`), `D0FrontHot`, and `UnifiedTemporalRouteWire`.
    let q_wire = meta.quantizer;
    slab.lite.q_pre_mix_fp16 = f32_to_fp16(clamp_finite_f32(
        fp16_to_f32(q_wire.pre_mix_fp16.get()),
        0.0,
        1.0,
        0.0,
    ));
    slab.lite.q_post_mix_fp16 = f32_to_fp16(clamp_finite_f32(
        fp16_to_f32(q_wire.post_mix_fp16.get()),
        0.0,
        1.0,
        0.0,
    ));
    slab.lite.pooled_q = PooledBusQHot::zero();

    let tr = meta.temporal_route;
    slab.lite.d0_front = hydrate_d0_front_from_wire(&tr, zoh.f_s_vm);
    slab.lite.quad_uin_send_fp16 = f32_to_fp16(clamp_finite_f32(
        fp16_to_f32(tr.quad_uin_send_fp16.get()),
        -2.0,
        2.0,
        0.0,
    ));
    for idx in 0..16 {
        slab.set_opt_to_lr_fp16(
            idx,
            [
                tr.opt_to_lr_fp16[idx][0].get(),
                tr.opt_to_lr_fp16[idx][1].get(),
            ],
        );
    }

    // 4. Hydrate strips `0..retained_strips`.
    let retained_strips = strips_for_tier(view.retained_tier);
    for s in 0..SONA_V5_MAX_STRIPS {
        *slab.strip_state_mut(s) = AtomicStripStateHot::zero();
        if s < retained_strips
            && let Some(sw) = wire_strip_ref(view, s)
        {
            let (hot_p, cold_m) = hydrate_strip_from_wire(sw, zoh.f_s_core);
            *slab.strip_params_mut(s) = hot_p;
            slab.cold_mut().strip_meta[s] = cold_m;
        }
    }

    // 5. Hydrate `[16, 32, 48, 64]` continuous-lag damped `1x` `T` reflection banks.
    let refl_wires = wire_refl_banks_from_view(view);
    let retained_banks = banks_for_tier(view.retained_tier);
    let need_refl_ext = refl_wires_need_ext_ring(&refl_wires, retained_banks, zoh.f_s_vm);
    if need_refl_ext && slab.cold().refl_ext_ring.len() < T_REFL_EXT_STORAGE_F32_LEN {
        return Err(VmError::InsufficientBackingCapacity);
    }
    let refl_cap = if need_refl_ext {
        T_REFL_EXT_RING_CAP
    } else {
        T_REFL_INLINE_RING_CAP
    };
    slab.cold_mut().wire_refl_banks = refl_wires;
    for (b, rw) in refl_wires.iter().enumerate().take(retained_banks) {
        *slab.t_refl_bank_mut(b) = TransportReflBank16Hot::from_wire(rw, zoh.f_s_vm, refl_cap);
    }

    let active_banks = banks_for_tier(active_tier);
    {
        let cold = slab.cold_mut();
        cold.tier_gain_trim = trims;
        cold.meta_flags = meta_flags;
        cold.t1_plus_params = t1_params;
        cold.base_phasor_freq_hz = base_freqs;
        cold.base_phasor_init_phase_q32 = base_phases;
        cold.base_op_p_gain = op_p_gain;
        cold.base_op_t_gain = op_t_gain;
        cold.wire_quantizer = q_wire;
        cold.wire_temporal_route = tr;
        cold.pooled_q_post = PooledBusQHot::zero();
        cold.active_strips = strips_for_tier(active_tier);
        cold.active_refl_banks = active_banks;
        cold.active_transport_quads = active_banks;
    }

    let crossbar_on = op_p_gain != 0.0
        || op_t_gain != 0.0
        || (meta_flags & (SONA_META_TRANSPORT_TAP_GAINS | SONA_META_TRANSPORT_LFO)) != 0;
    slab.set_flag(FLAG_REFL_EXT_RING, need_refl_ext);
    slab.set_flag(FLAG_OS2X, zoh.m_core >= 2);
    slab.set_flag(FLAG_SINGLE_INPUT, (hdr_flags & DNBN_FLAG_SINGLE_INPUT) != 0);
    slab.set_flag(FLAG_MONO_OUT, (hdr_flags & DNBN_FLAG_STEREO_OUT) == 0);
    slab.set_flag(
        FLAG_WET_POLARITY_INV,
        (hdr_flags & DNBN_FLAG_WET_POLARITY_INV) != 0,
    );
    slab.set_flag(FLAG_CROSSBAR_ACTIVE, crossbar_on);
    slab.lite.tier = active_tier;
    slab.lite.os_rate_idx = os_rate_bracket_from_sr_hz(zoh.host_rate_hz);
    slab.lite.phasors.phase = base_phases;
    slab.lite.t_refl_gain_eff_fp16 = f32_to_fp16(1.0);
    lifecycle::setup_phasor_increments(slab, zoh);
    slab.refresh_modal_poles_q8();

    Ok(())
}

/// Synchronizes per-quad `v_T` crossbar tap masks, `quad_vt_causal_mask`, `vt_tier_active_mask`
/// (`0` cycles upsampling `v_T` when `w_vt == 0`), and `D_os` latency subtraction.
pub(super) fn sync_transport_crossbar_latency_masks<B: GraphBackend>(
    slab: &mut SonaHotSlab<'_, B>,
    tier: Tier,
    zoh: &ZohRateContext,
) {
    let active_q = banks_for_tier(tier).min(TRANSPORT_MAX_QUADS);
    let d_os = zoh.os_latency_samples as f32;
    let op_t_nonzero = (slab.lite.op_t_gain_fp16 & 0x7FFF) != 0;
    let mut cb_masks = [0_u8; TRANSPORT_MAX_QUADS];
    let mut has_wet_taps = [false; TRANSPORT_MAX_QUADS];
    let mut quad_vt_causal_mask = 0_u8;

    for q in 0..active_q {
        let mut mask = 0_u8;
        for k in 0..4 {
            let [wl, wr] = slab.opt_to_lr_fp16(q * 4 + k);
            if (wl & 0x7FFF) != 0 || (wr & 0x7FFF) != 0 {
                mask |= 1 << k;
            }
        }
        cb_masks[q] = mask;
        if op_t_nonzero && mask != 0 {
            quad_vt_causal_mask |= 1 << q;
        }
        let q_hot = slab.transport_quad_hot(q);
        has_wet_taps[q] = q_hot.wet_tap_l_fp16.iter().any(|&w| (w & 0x7FFF) != 0)
            || q_hot.wet_tap_r_fp16.iter().any(|&w| (w & 0x7FFF) != 0);
    }

    let mut vt_tier_active_mask = 0_u8;
    for t in 0..active_q {
        let tier_strip_range = match t {
            0 => 0..1,
            1 => 1..2,
            2 => 2..4,
            _ => 4..8,
        };
        let tier_reads_vt = tier_strip_range
            .into_iter()
            .any(|s| slab.strip_params(s).vt_active != 0);
        let prefix_quads_export = (quad_vt_causal_mask & ((1_u8 << (t + 1)) - 1)) != 0;
        if tier_reads_vt && prefix_quads_export {
            vt_tier_active_mask |= 1 << t;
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

fn validate_and_hydrate_transport_quads<B: GraphBackend>(
    view: &DnamBinView<'_>,
    slab: &mut SonaHotSlab<'_, B>,
    zoh: &ZohRateContext,
) -> Result<(), VmError> {
    let quads = wire_transport_quads_from_view(view);
    let decl_max = view.runtime_meta.declared_max_delay_48k.get();
    let pow2 = view.runtime_meta.ext_ring_pow2_frames;
    let dc5 = view.runtime_meta.dc_blocker_pole_5hz.get();
    let retained_q = banks_for_tier(view.retained_tier).min(TRANSPORT_MAX_QUADS);
    {
        let cold = slab.cold_mut();
        cold.wire_transport_quads = quads;
        cold.declared_max_delay_48k = decl_max;
        cold.ext_ring_pow2_frames = pow2;
        cold.dc_blocker_pole_5hz = dc5;
    }

    for (q, wire) in quads.iter().enumerate().take(retained_q) {
        let cfg = QuadHydrateConfig {
            quad_idx: q,
            fs_vm: zoh.f_s_vm,
            rho_vm: zoh.rho_vm,
            declared_max_delay_48k: decl_max,
            ext_ring_pow2_frames: pow2,
            dc_blocker_pole_5hz: dc5,
        };
        let (hot_q, meta_q) = TransportQuadHotCompact::from_wire(wire, &cfg)?;
        let (has_ext, cap) = compute_quad_ext_requirements(wire, q, zoh.rho_vm, decl_max, pow2);
        let want_f32 = (wire.flags & TRANSPORT_FLAG_EXT_F32) != 0;
        {
            let cold = slab.cold_mut();
            cold.transport_ext[q].reconfigure_for_reload(has_ext, want_f32, cap)?;
            cold.transport_schroeder[q].reconfigure_sample_rate(wire, zoh.rho_vm)?;
            cold.transport_quad_meta[q] = meta_q;
            cold.transport_quad_eff[q] = QuadEffectiveTargets::from_quad_and_meta(&hot_q, &meta_q);
            cold.transport_quad_runtime[q].init_from_quad_and_meta(&hot_q, &meta_q);
        }
        *slab.transport_quad_hot_mut(q) = hot_q;
    }
    let tier = slab.lite.tier;
    sync_transport_crossbar_latency_masks(slab, tier, zoh);
    Ok(())
}

/// Validates and hydrates a `!alloc` [`SonaHotSlab`] directly from a validated `.dnam-bin` v5.0 view.
pub fn hydrate_slab_from_dnam_bin<'a, B: GraphBackend>(
    view: &DnamBinView<'_>,
    active_tier: Tier,
    host_rate_hz: f32,
    offline_bounce: bool,
    backing: SonaSlabBacking<'a, B>,
) -> Result<SonaHotSlab<'a, B>, VmError> {
    if active_tier.index() > view.retained_tier.index() {
        return Err(VmError::InvalidTier);
    }
    let render_mode = if offline_bounce {
        RenderMode::Master
    } else {
        RenderMode::Live
    };
    let ref_hz = view.header.reference_sample_rate_hz.get() as f32;
    let zoh = ZohRateContext::compute(ref_hz, host_rate_hz, render_mode)?;

    let ctrl_bus =
        ControlBus::<B>::from_dnam_bin(view, active_tier, zoh.f_s_vm as f32, backing.control_bus)?;

    let quads = wire_transport_quads_from_view(view);
    let decl_max = view.runtime_meta.declared_max_delay_48k.get();
    let pow2 = view.runtime_meta.ext_ring_pow2_frames;
    let retained_q = banks_for_tier(view.retained_tier).min(TRANSPORT_MAX_QUADS);
    let [fp0, fp1, fp2, fp3] = backing.transport_ext_fp16;
    let [f32_0, f32_1, f32_2, f32_3] = backing.transport_ext_f32;
    let [sch0, sch1, sch2, sch3] = backing.transport_schroeder;
    let mut fp_arr = [Some(fp0), Some(fp1), Some(fp2), Some(fp3)];
    let mut f32_arr = [Some(f32_0), Some(f32_1), Some(f32_2), Some(f32_3)];
    let mut sch_arr = [Some(sch0), Some(sch1), Some(sch2), Some(sch3)];

    let mut ext_rings = [
        TransportExtRing::none(),
        TransportExtRing::none(),
        TransportExtRing::none(),
        TransportExtRing::none(),
    ];
    let mut sch_banks = [
        PartitionedSchroederBank::disabled(),
        PartitionedSchroederBank::disabled(),
        PartitionedSchroederBank::disabled(),
        PartitionedSchroederBank::disabled(),
    ];
    for q in 0..TRANSPORT_MAX_QUADS {
        let wire = &quads[q];
        let (has_ext, cap) = if q < retained_q {
            compute_quad_ext_requirements(wire, q, zoh.rho_vm, decl_max, pow2)
        } else {
            (false, 0)
        };
        let want_f32 = (wire.flags & TRANSPORT_FLAG_EXT_F32) != 0;
        let fp_slice = fp_arr[q].take().unwrap();
        let f32_slice = f32_arr[q].take().unwrap();
        ext_rings[q] =
            TransportExtRing::from_borrowed_parts(fp_slice, f32_slice, has_ext, want_f32, cap)?;

        let sch_slice = sch_arr[q].take().unwrap();
        let (_, _, _, sch_req) = if q < retained_q {
            compute_schroeder_requirements(wire, zoh.rho_vm)
        } else {
            ([0; 4], [0.0; 4], 0, 0)
        };
        sch_banks[q] = if sch_req > 0 {
            PartitionedSchroederBank::from_slice(sch_slice, wire, zoh.rho_vm)?
        } else if !sch_slice.is_empty() {
            let zero_q = TransportQuadWire::new_zeroed();
            PartitionedSchroederBank::from_slice(sch_slice, &zero_q, zoh.rho_vm)?
        } else {
            PartitionedSchroederBank::disabled()
        };
    }

    let cold_init = &mut backing.cold_tail[0];
    *cold_init = SonaColdTail::empty();
    cold_init.ctrl_bus = Some(ctrl_bus);
    cold_init.refl_ext_ring = ColdBuf::Borrowed(backing.refl_ext_ring);
    cold_init.transport_ext = ext_rings;
    cold_init.transport_schroeder = sch_banks;
    cold_init.max_present_tier = Tier::from_u8(view.header.max_present_tier);
    cold_init.retained_tier = view.retained_tier;
    cold_init.zoh = zoh;
    cold_init.render_mode = render_mode;

    let mut slab = SonaHotSlab {
        lite: SonaLiteHotPrefix::empty(),
        full_delta: SonaFullHotDelta::empty(),
        pro_delta: SonaProHotDelta::empty(),
        ultra_delta: SonaUltraHotDelta::empty(),
        cold: ColdBuf::Borrowed(backing.cold_tail),
    };

    populate_v5_arenas_into_slab(view, &mut slab, active_tier, &zoh)?;
    validate_and_hydrate_transport_quads(view, &mut slab, &zoh)?;
    reset_to_dc_equilibrium(&mut slab);
    latch_immediate_at_init_or_reset(&mut slab);
    Ok(slab)
}

/// Validates all backing capacities required to reload `view` in-place without mutating `slab`.
pub fn check_reload_slab_capacity<B: GraphBackend>(
    slab: &SonaHotSlab<'_, B>,
    view: &DnamBinView<'_>,
    active_tier: Tier,
    host_rate_hz: f32,
    offline_bounce: bool,
) -> Result<(), VmError> {
    if active_tier.index() > view.retained_tier.index() {
        return Err(VmError::InvalidTier);
    }
    let render_mode = if offline_bounce {
        RenderMode::Master
    } else {
        RenderMode::Live
    };
    let ref_hz = view.header.reference_sample_rate_hz.get() as f32;
    let zoh = ZohRateContext::compute(ref_hz, host_rate_hz, render_mode)?;
    let cold = slab.cold();
    let bus = cold
        .ctrl_bus
        .as_ref()
        .ok_or(VmError::InsufficientBackingCapacity)?;
    bus.check_reload_capacity(view)?;

    let refl_wires = wire_refl_banks_from_view(view);
    let retained_q = banks_for_tier(view.retained_tier).min(TRANSPORT_MAX_QUADS);
    if refl_wires_need_ext_ring(&refl_wires, retained_q, zoh.f_s_vm)
        && cold.refl_ext_ring.len() < T_REFL_EXT_STORAGE_F32_LEN
    {
        return Err(VmError::InsufficientBackingCapacity);
    }

    let quads = wire_transport_quads_from_view(view);
    let decl_max = view.runtime_meta.declared_max_delay_48k.get();
    let pow2 = view.runtime_meta.ext_ring_pow2_frames;
    let dc5 = view.runtime_meta.dc_blocker_pole_5hz.get();
    for (q, wire) in quads.iter().enumerate().take(retained_q) {
        let cfg = QuadHydrateConfig {
            quad_idx: q,
            fs_vm: zoh.f_s_vm,
            rho_vm: zoh.rho_vm,
            declared_max_delay_48k: decl_max,
            ext_ring_pow2_frames: pow2,
            dc_blocker_pole_5hz: dc5,
        };
        let _ = TransportQuadHotCompact::from_wire(wire, &cfg)?;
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
    Ok(())
}

/// Reloads a validated `.dnam-bin` v5.0 model into `slab` in place with zero heap allocations.
pub fn reload_slab_from_dnam_bin_in_place<B: GraphBackend>(
    slab: &mut SonaHotSlab<'_, B>,
    view: &DnamBinView<'_>,
    active_tier: Tier,
    host_rate_hz: f32,
    offline_bounce: bool,
) -> Result<(), VmError> {
    check_reload_slab_capacity(slab, view, active_tier, host_rate_hz, offline_bounce)?;
    let render_mode = if offline_bounce {
        RenderMode::Master
    } else {
        RenderMode::Live
    };
    let ref_hz = view.header.reference_sample_rate_hz.get() as f32;
    let zoh = ZohRateContext::compute(ref_hz, host_rate_hz, render_mode)?;
    {
        let cold = slab.cold_mut();
        let bus = cold
            .ctrl_bus
            .as_mut()
            .ok_or(VmError::InsufficientBackingCapacity)?;
        bus.reload_from_dnam_bin_in_place(view, active_tier, zoh.f_s_vm as f32)?;
        cold.max_present_tier = Tier::from_u8(view.header.max_present_tier);
        cold.retained_tier = view.retained_tier;
        cold.zoh = zoh;
        cold.render_mode = render_mode;
        cold.saturation_flags = 0;
        cold.xfade_rem = 0;
        cold.hoisted_initialized = false;
    }
    slab.lite.sample_tick = 0;
    slab.lite.transport0_ring = [[0; 4]; TRANSPORT_INLINE_QUAD0_CAP];
    populate_v5_arenas_into_slab(view, slab, active_tier, &zoh)?;
    validate_and_hydrate_transport_quads(view, slab, &zoh)?;
    reset_to_dc_equilibrium(slab);
    latch_immediate_at_init_or_reset(slab);
    Ok(())
}

/// Marker type for owned heap-backed [`SonaHotSlab<'static, B>`] allocations (`feature = "alloc"`).
#[cfg(feature = "alloc")]
#[derive(Debug)]
pub struct SonaSlabOwnedBacking<B: GraphBackend> {
    _marker: PhantomData<B>,
}

/// Heap-hydrates a self-contained [`SonaHotSlab<'static, B>`] (`feature = "alloc"`).
#[cfg(feature = "alloc")]
pub fn hydrate_slab_owned<B: GraphBackend>(
    view: &DnamBinView<'_>,
    active_tier: Tier,
    host_rate_hz: f32,
    offline_bounce: bool,
) -> Result<SonaHotSlab<'static, B>, VmError> {
    hydrate_slab_owned_with_headroom(
        view,
        active_tier,
        host_rate_hz,
        offline_bounce,
        VmReloadHeadroom::zero(),
    )
}

/// Heap-hydrates a self-contained [`SonaHotSlab<'static, B>`] with pre-allocated reload capacity
/// headroom (`feature = "alloc"`).
#[cfg(feature = "alloc")]
pub fn hydrate_slab_owned_with_headroom<B: GraphBackend>(
    view: &DnamBinView<'_>,
    active_tier: Tier,
    host_rate_hz: f32,
    offline_bounce: bool,
    headroom: VmReloadHeadroom,
) -> Result<SonaHotSlab<'static, B>, VmError> {
    if active_tier.index() > view.retained_tier.index() {
        return Err(VmError::InvalidTier);
    }
    let render_mode = if offline_bounce {
        RenderMode::Master
    } else {
        RenderMode::Live
    };
    let ref_hz = view.header.reference_sample_rate_hz.get() as f32;
    let zoh = ZohRateContext::compute(ref_hz, host_rate_hz, render_mode)?;

    let ctrl_cap = view
        .control_descriptors
        .len()
        .max(headroom.min_controls)
        .max(1);
    let tsyn_cap = view.tsyn_entries.len().max(headroom.min_tsyn_entries);
    let ctrl_bus = ControlBus::<B>::from_dnam_bin_owned_with_headroom(
        view,
        active_tier,
        zoh.f_s_vm as f32,
        ctrl_cap,
        tsyn_cap,
    )?;

    let quads = wire_transport_quads_from_view(view);
    let decl_max = view.runtime_meta.declared_max_delay_48k.get();
    let pow2 = view.runtime_meta.ext_ring_pow2_frames;
    let retained_q = banks_for_tier(view.retained_tier).min(TRANSPORT_MAX_QUADS);
    let mut ext_rings = [
        TransportExtRing::none(),
        TransportExtRing::none(),
        TransportExtRing::none(),
        TransportExtRing::none(),
    ];
    let mut sch_banks = [
        PartitionedSchroederBank::disabled(),
        PartitionedSchroederBank::disabled(),
        PartitionedSchroederBank::disabled(),
        PartitionedSchroederBank::disabled(),
    ];
    let zero_quad = TransportQuadWire::new_zeroed();
    for q in 0..TRANSPORT_MAX_QUADS {
        let wire = if q < retained_q {
            &quads[q]
        } else {
            &zero_quad
        };
        let spec = ExtRingAllocSpec {
            quad_idx: q,
            rho_vm: zoh.rho_vm,
            declared_max_delay_48k: decl_max,
            ext_ring_pow2_frames: pow2,
            active_cap: None,
            min_fp16_frames: headroom.ext_ring_fp16_frames_per_quad,
            min_f32_frames: headroom.ext_ring_f32_frames_per_quad,
        };
        ext_rings[q] = TransportExtRing::new_owned_with_headroom(wire, &spec)?;
        sch_banks[q] = PartitionedSchroederBank::new_owned_with_capacity(
            headroom.schroeder_f32_per_quad,
            wire,
            zoh.rho_vm,
        )?;
    }

    let refl_wires = wire_refl_banks_from_view(view);
    let need_refl_ext = refl_wires_need_ext_ring(&refl_wires, retained_q, 384_000.0)
        || headroom.min_controls > 0
        || headroom.ext_ring_fp16_frames_per_quad > 0
        || headroom.ext_ring_f32_frames_per_quad > 0;
    let refl_ext_buf = if need_refl_ext {
        ColdBuf::Owned(vec![0.0_f32; T_REFL_EXT_STORAGE_F32_LEN])
    } else {
        ColdBuf::Owned(vec![])
    };

    let mut cold_val = SonaColdTail::<B>::empty();
    cold_val.ctrl_bus = Some(ctrl_bus);
    cold_val.refl_ext_ring = refl_ext_buf;
    cold_val.transport_ext = ext_rings;
    cold_val.transport_schroeder = sch_banks;
    cold_val.max_present_tier = Tier::from_u8(view.header.max_present_tier);
    cold_val.retained_tier = view.retained_tier;
    cold_val.zoh = zoh;
    cold_val.render_mode = render_mode;

    let mut slab = SonaHotSlab {
        lite: SonaLiteHotPrefix::empty(),
        full_delta: SonaFullHotDelta::empty(),
        pro_delta: SonaProHotDelta::empty(),
        ultra_delta: SonaUltraHotDelta::empty(),
        cold: ColdBuf::Owned(vec![cold_val]),
    };

    populate_v5_arenas_into_slab(view, &mut slab, active_tier, &zoh)?;
    validate_and_hydrate_transport_quads(view, &mut slab, &zoh)?;
    for q in 0..retained_q {
        if slab.cold().transport_ext[q].is_external() {
            slab.transport_quad_hot_mut(q).flags |= QUAD_FLAG_HAS_EXT;
        }
    }
    reset_to_dc_equilibrium(&mut slab);
    latch_immediate_at_init_or_reset(&mut slab);
    Ok(slab)
}
