//! `SONA v5.0` `3 kHz` / `4`-frame delta-gated `AFARS` control latching across all unaliased
//! `AfarsTargetId` targets (`L_0..L_5`, `S_0..S_3`, `D_0..D_3`, `log2_g_strip`, Strip-Highway,
//! `1x` `T` reflections, `Op-T` quads, `G_di`, `slot31`, `D_0` front VCA, `Pooled Q/P`) +
//! dense `SO(8)`-closed `z_head[0..8]`, `DNPR` `modal_poles_q8[16]` invalidation, and `Transport`
//! Givens `psi` slewing (`#![no_std]`, `!alloc`, `#![forbid(unsafe_code)]`, `ADR-0030`).

#![forbid(unsafe_code)]

mod apply;

use core::f32::consts::PI;

use dnam_kernels::{OpNPreV4Hoisted, SONA_V5_MAX_STRIPS, algebraic_unit_rotor_f32};

use crate::bin::{AFARS_MAX_TARGETS, AFARS_Z_HEAD_DIM, AfarsTargetKind, OpTQuadParam, StripDParam};
use crate::control::bus::laws::eval_transport_target_psi;
use crate::graph::GraphBackend;
use crate::graph::transport::{TRANSPORT_MAX_QUADS, latch_bound_lfo_lanes_3khz};
use crate::math::{clamp_finite_f32, rcp_nr6_f64};

use super::hot_tiers::MAX_T_REFL_BANKS;
use super::layout::SonaHotSlab;
use super::strip_hot::{
    apply_strip_d_target_cached, apply_strip_l_target_cached, apply_strip_s_target_cached,
    apply_strip_z_head_cached,
};

use apply::{
    apply_dirty_global_buses, apply_dirty_refl_banks, apply_dirty_strip_taus_and_gains,
    apply_dirty_transport_quads, refresh_latched_quad_psi, restore_all_hot_params_to_bases,
};

const PSI_SLEW_MAX_RAD: f32 = 0.25;

/// Computes `OpNPreV4Hoisted` for Pooled `Q` from continuous-time `zoh_rate_hz` and modulated
/// `(gamma_bc, beta_q, kappa_h)` (`0 FDIV`).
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

/// Delta-gated `4`-frame / `3 kHz` hoisting of all active `AFARS` targets (`0..n_active`) and
/// dense `SO(8)`-closed `z_head[0..8]` into hot `SonaHotSlab` registers (`0 FDIV`, `0 libm`).
#[inline(always)]
pub(crate) fn hoist_core_quads_and_readouts_inline<B: GraphBackend>(slab: &mut SonaHotSlab<'_, B>) {
    let (n_active, force_all, active_strips, active_refl, active_q, f_s_core, inv_f_s_core) = {
        let cold = slab.cold();
        (
            cold.latched_target_count.min(AFARS_MAX_TARGETS),
            !cold.hoisted_initialized,
            cold.active_strips.min(SONA_V5_MAX_STRIPS),
            cold.active_refl_banks.min(MAX_T_REFL_BANKS),
            cold.active_transport_quads.min(TRANSPORT_MAX_QUADS),
            cold.zoh.f_s_core,
            cold.zoh.inv_f_s_core(),
        )
    };

    let z_head_dirty = if force_all {
        true
    } else {
        let cold = slab.cold();
        (0..AFARS_Z_HEAD_DIM)
            .any(|k| cold.latched_z_head[k].to_bits() != cold.hoisted_z_head_bits[k])
    };
    let any_target_changed = if force_all {
        true
    } else {
        let cold = slab.cold();
        (0..n_active)
            .any(|i| cold.latched_target_deltas[i].to_bits() != cold.hoisted_target_bits[i])
    };
    if !force_all && !z_head_dirty && !any_target_changed {
        return;
    }

    if force_all {
        restore_all_hot_params_to_bases(slab, f_s_core, inv_f_s_core);
    }

    let all_strips_mask = ((1_u16 << active_strips) - 1) as u8;
    let mut tau_dirty_strips = 0_u8;
    let mut gain_hwy_dirty_strips = 0_u8;
    let mut refl_dirty_banks = 0_u8;
    let mut global_refl_dirty = false;
    let mut d0_bias_dirty = false;
    let mut gdi_dirty = 0_u8;
    let mut slot31_dirty = false;
    let mut q_dirty = force_all;
    let mut phasor_dirty = force_all;
    let mut quad_dirty = if force_all {
        ((1_u16 << active_q) - 1) as u8
    } else {
        0_u8
    };
    let mut poles_dirty = force_all || z_head_dirty;

    // Direct per-slot strip parameter updates (`StripL`, `StripS`, non-tau `StripD`) + group masks.
    {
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
        for slot in 0..n_active {
            let d = cold.latched_target_deltas[slot];
            let d_bits = d.to_bits();
            if !force_all && d_bits == cold.hoisted_target_bits[slot] {
                continue;
            }
            cold.hoisted_target_bits[slot] = d_bits;
            let Some(kind) = cold.latched_target_kinds[slot] else {
                continue;
            };
            match kind {
                AfarsTargetKind::StripL {
                    strip,
                    stage,
                    lane,
                    param,
                } => {
                    let s = usize::from(strip);
                    if s < active_strips {
                        poles_dirty |= apply_strip_l_target_cached::<B>(
                            &mut *hots[s],
                            &mut cold.decoded_strip_params[s],
                            &mut cold.strip_meta[s],
                            usize::from(stage),
                            usize::from(lane),
                            param,
                            d,
                            f_s_core,
                            inv_f_s_core,
                        );
                    }
                }
                AfarsTargetKind::StripS {
                    strip,
                    cell,
                    lane,
                    param,
                } => {
                    let s = usize::from(strip);
                    if s < active_strips {
                        apply_strip_s_target_cached::<B>(
                            &mut *hots[s],
                            &mut cold.decoded_strip_params[s],
                            &cold.strip_meta[s],
                            usize::from(cell),
                            usize::from(lane),
                            param,
                            d,
                        );
                    }
                }
                AfarsTargetKind::StripD {
                    strip,
                    cell,
                    lane,
                    param,
                } => {
                    let s = usize::from(strip);
                    if s < active_strips {
                        match param {
                            StripDParam::Log2TauAtk | StripDParam::Log2TauRel => {
                                tau_dirty_strips |= 1_u8 << s;
                            }
                            _ => apply_strip_d_target_cached::<B>(
                                &mut *hots[s],
                                &mut cold.decoded_strip_params[s],
                                &mut cold.strip_meta[s],
                                usize::from(cell),
                                usize::from(lane),
                                param,
                                d,
                            ),
                        }
                    }
                }
                AfarsTargetKind::StripLog2Gain { strip } => {
                    let s = usize::from(strip);
                    if s < active_strips {
                        gain_hwy_dirty_strips |= 1_u8 << s;
                        poles_dirty = true;
                    }
                }
                AfarsTargetKind::StripHighwayIntertier { strip }
                | AfarsTargetKind::StripHighwayVtReturn { strip } => {
                    let s = usize::from(strip);
                    if s < active_strips {
                        gain_hwy_dirty_strips |= 1_u8 << s;
                    }
                }
                AfarsTargetKind::GlobalHighwayIntertier
                | AfarsTargetKind::GlobalHighwayVtReturn => {
                    gain_hwy_dirty_strips |= all_strips_mask;
                }
                AfarsTargetKind::ReflTap { bank, .. } | AfarsTargetKind::ReflBankGain { bank } => {
                    let b = usize::from(bank);
                    if b < active_refl {
                        refl_dirty_banks |= 1_u8 << b;
                    }
                }
                AfarsTargetKind::GlobalReflGainMod => global_refl_dirty = true,
                AfarsTargetKind::OpTQuad { quad, param } => {
                    let q = usize::from(quad);
                    if q < active_q {
                        if param == OpTQuadParam::FbPsi {
                            cold.latched_quad_psi[q] = clamp_finite_f32(d, -PI, PI, 0.0);
                        } else {
                            quad_dirty |= 1_u8 << q;
                        }
                    }
                }
                AfarsTargetKind::GDi { ch } if ch < 2 => gdi_dirty |= 1_u8 << ch,
                AfarsTargetKind::Slot31 { .. } => slot31_dirty = true,
                AfarsTargetKind::D0SenseVcaLogBias => d0_bias_dirty = true,
                AfarsTargetKind::PooledQ { .. } => q_dirty = true,
                AfarsTargetKind::PooledPPhasorRateOct => phasor_dirty = true,
                AfarsTargetKind::GDi { .. }
                | AfarsTargetKind::LfoRateDelta { .. }
                | AfarsTargetKind::LfoSkewDelta { .. }
                | AfarsTargetKind::DynGateCh { .. } => {}
            }
        }
        if z_head_dirty {
            let zh = cold.latched_z_head;
            for s in 0..active_strips {
                apply_strip_z_head_cached::<B>(
                    &mut *hots[s],
                    &mut cold.decoded_strip_params[s],
                    &cold.strip_meta[s],
                    &zh,
                );
            }
            cold.hoisted_z_head_bits = zh.map(f32::to_bits);
        }
        if poles_dirty {
            cold.modal_poles_dirty = true;
        }
    }

    if tau_dirty_strips != 0 || gain_hwy_dirty_strips != 0 {
        apply_dirty_strip_taus_and_gains(
            slab,
            n_active,
            tau_dirty_strips,
            gain_hwy_dirty_strips,
            inv_f_s_core as f32,
        );
    }
    if refl_dirty_banks != 0 {
        apply_dirty_refl_banks(slab, n_active, refl_dirty_banks);
    }
    if q_dirty
        || global_refl_dirty
        || d0_bias_dirty
        || gdi_dirty != 0
        || slot31_dirty
        || phasor_dirty
    {
        apply_dirty_global_buses(
            slab,
            n_active,
            apply::DirtyGlobalBusFlags {
                q_dirty,
                global_refl_dirty,
                d0_bias_dirty,
                gdi_dirty,
                slot31_dirty,
                phasor_dirty,
            },
        );
    }
    if quad_dirty != 0 {
        apply_dirty_transport_quads(slab, n_active, quad_dirty);
    }
    if force_all || z_head_dirty || gain_hwy_dirty_strips != 0 {
        slab.recompute_active_strip_exec_mask();
    }

    slab.cold_mut().hoisted_initialized = true;
}

/// Hoists latched `AFARS` `ControlBus` targets into hot strip, reflection, front `D_0`, pooled
/// `Q`, `Phasor`, and `Transport` registers (`#[inline(never)]`).
#[inline(never)]
pub fn hoist_core_quads_and_readouts<B: GraphBackend>(slab: &mut SonaHotSlab<'_, B>) {
    hoist_core_quads_and_readouts_inline(slab);
}

#[inline(always)]
fn step_control_tick_3khz_inner<B: GraphBackend>(
    slab: &mut SonaHotSlab<'_, B>,
    immediate_snap: bool,
) {
    refresh_latched_quad_psi(slab);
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
            let target_psi = eval_transport_target_psi(meta.base_psi, cold.latched_quad_psi[q]);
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

/// Evaluates `ControlBus` at initialization, `reset`, or `switch_tier` and snaps all `AFARS`
/// targets immediately (`0` slew lag).
pub fn latch_immediate_at_init_or_reset<B: GraphBackend>(slab: &mut SonaHotSlab<'_, B>) {
    {
        let cold = slab.cold_mut();
        if let Some(bus) = cold.ctrl_bus.as_mut() {
            bus.eval_static_and_snap_if_dirty();
            let n_active = bus.active_target_count();
            cold.latched_target_count = n_active;
            cold.latched_target_kinds[..n_active].copy_from_slice(bus.decoded_targets());
            if n_active < AFARS_MAX_TARGETS {
                cold.latched_target_kinds[n_active..].fill(None);
                cold.latched_target_deltas[n_active..].fill(0.0);
            }
            cold.latched_target_deltas[..n_active]
                .copy_from_slice(&bus.current_targets()[..n_active]);
            cold.latched_z_head = bus.z_head_full();
        }
        cold.hoisted_initialized = false;
        cold.ctrl_latch_pending = false;
    }
    step_control_tick_3khz_inner(slab, true);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::ScalarBackend;

    #[test]
    fn test_compute_pooled_q_hoisted_zero_and_positive_rate() {
        let h_zero = compute_pooled_q_hoisted(0.5, 0.0, 2.0, 0.5, 48_000.0, 1.0);
        let h_pos = compute_pooled_q_hoisted(0.5, 12_000.0, 2.0, 0.5, 48_000.0, 1.0);
        assert_eq!(h_zero.zoh_hold_depth_eff, 0.0);
        assert!((h_pos.zoh_hold_depth_eff - 0.75).abs() < 1.0e-4);
    }

    #[cfg(feature = "alloc")]
    #[test]
    fn test_hoist_all_afars_target_families_and_3khz_tick() {
        use zerocopy::byteorder::little_endian::{F32, U16};

        use crate::bin::arena_wire::{
            Arena0LiteWire, Arena1FullDeltaWire, Arena2ProDeltaWire, Arena3UltraDeltaWire,
            SonaV5AtomicStripWire,
        };
        use crate::bin::{
            AfarsTargetId, DnamBinBuildInput, DnamBinView, PooledQParam, ReflTapParam, StripLParam,
            StripSParam, encode_dnam_bin,
        };
        use crate::graph::slab::hydrate::hydrate_slab_owned;
        use crate::math::f32_to_fp16;
        use crate::types::Tier;

        let mut a0 = Arena0LiteWire::default_v5();
        a0.meta_and_pooled_pq.cell_desc.tier_flags = U16::new(0x000F);
        a0.strip_0 = SonaV5AtomicStripWire::identity();
        a0.strip_0.stages_d[0].tau_rel_inv_hz = [F32::new(50.0); 4];
        a0.reflections_lite.delay_samples_48k[0] = F32::new(96.0);
        a0.reflections_lite.gain_l_f32[0] = F32::new(0.2);
        a0.reflections_lite.gain_r_f32[0] = F32::new(0.2);
        a0.reflections_lite.damp_log2_fc_hz[0] = F32::new(12.0);
        a0.reflections_lite.delay_samples_48k[1] = F32::new(144.0);
        a0.reflections_lite.gain_l_f32[1] = F32::new(0.1);
        a0.reflections_lite.gain_r_f32[1] = F32::new(0.1);
        a0.meta_and_pooled_pq.quantizer.gamma_bc = F32::new(0.2);
        a0.meta_and_pooled_pq.quantizer.zoh_rate_hz = F32::new(16_000.0);
        a0.meta_and_pooled_pq.quantizer.beta_q_fp16 = U16::new(f32_to_fp16(1.0));
        a0.transport_lite.delay_samples = [F32::new(128.0); 4];
        a0.transport_lite.g_loop = F32::new(0.25);
        a0.control_bus = crate::bin::ControlBusAfarsV5Wire::active_empty();

        let a1 = Arena1FullDeltaWire::default_v5();
        let a2 = Arena2ProDeltaWire::default_v5();
        let a3 = Arena3UltraDeltaWire::default_v5();
        let dbin = encode_dnam_bin(&DnamBinBuildInput {
            reference_sample_rate_hz: 48_000,
            header_flags: 0,
            ext_ring_pow2_frames: 0,
            ext_ring_lines: 0,
            ext_ring_format: 0,
            declared_max_delay_48k: 128,
            dc_blocker_pole_5hz: crate::math::TANK_DC_BLOCKER_48K_F32,
            tail_time_ms: 500.0,
            switch_xfade_samples: 64,
            content_hash_prefix: [7; 8],
            controls: &[],
            tsyn: &[],
            arena0: &a0,
            arena1: Some(&a1),
            arena2: Some(&a2),
            arena3: Some(&a3),
        })
        .unwrap();
        let view = DnamBinView::parse(&dbin).unwrap();
        let mut slab =
            hydrate_slab_owned::<ScalarBackend>(&view, Tier::Ultra, 48_000.0, false).unwrap();

        // Populate every AfarsTargetKind family directly into latched cold slots.
        let kinds = [
            AfarsTargetKind::StripL {
                strip: 0,
                stage: 0,
                lane: 0,
                param: StripLParam::Log2Fc,
            },
            AfarsTargetKind::StripS {
                strip: 0,
                cell: 0,
                lane: 0,
                param: StripSParam::Log2Drive,
            },
            AfarsTargetKind::StripD {
                strip: 0,
                cell: 0,
                lane: 0,
                param: StripDParam::BDyn,
            },
            AfarsTargetKind::StripD {
                strip: 0,
                cell: 0,
                lane: 0,
                param: StripDParam::Log2TauAtk,
            },
            AfarsTargetKind::StripD {
                strip: 0,
                cell: 0,
                lane: 0,
                param: StripDParam::Log2TauRel,
            },
            AfarsTargetKind::StripLog2Gain { strip: 0 },
            AfarsTargetKind::StripHighwayIntertier { strip: 0 },
            AfarsTargetKind::StripHighwayVtReturn { strip: 0 },
            AfarsTargetKind::GlobalHighwayIntertier,
            AfarsTargetKind::GlobalHighwayVtReturn,
            AfarsTargetKind::ReflTap {
                bank: 0,
                tap: 0,
                param: ReflTapParam::GainL,
            },
            AfarsTargetKind::ReflTap {
                bank: 0,
                tap: 0,
                param: ReflTapParam::GainR,
            },
            AfarsTargetKind::ReflTap {
                bank: 0,
                tap: 0,
                param: ReflTapParam::DampLog2Fc,
            },
            AfarsTargetKind::ReflTap {
                bank: 0,
                tap: 1,
                param: ReflTapParam::DampLog2Fc,
            },
            AfarsTargetKind::ReflBankGain { bank: 0 },
            AfarsTargetKind::GlobalReflGainMod,
            AfarsTargetKind::OpTQuad {
                quad: 0,
                param: OpTQuadParam::DelayOct,
            },
            AfarsTargetKind::OpTQuad {
                quad: 0,
                param: OpTQuadParam::DelaySamp,
            },
            AfarsTargetKind::OpTQuad {
                quad: 0,
                param: OpTQuadParam::GLoop,
            },
            AfarsTargetKind::OpTQuad {
                quad: 0,
                param: OpTQuadParam::FbPsi,
            },
            AfarsTargetKind::OpTQuad {
                quad: 0,
                param: OpTQuadParam::WetScale,
            },
            AfarsTargetKind::OpTQuad {
                quad: 0,
                param: OpTQuadParam::FreezeMix,
            },
            AfarsTargetKind::OpTQuad {
                quad: 0,
                param: OpTQuadParam::RampRateHz,
            },
            AfarsTargetKind::OpTQuad {
                quad: 0,
                param: OpTQuadParam::LfoRateHz,
            },
            AfarsTargetKind::OpTQuad {
                quad: 0,
                param: OpTQuadParam::LfoDepthOct,
            },
            AfarsTargetKind::OpTQuad {
                quad: 0,
                param: OpTQuadParam::DampPole,
            },
            AfarsTargetKind::OpTQuad {
                quad: 0,
                param: OpTQuadParam::InputGainOct,
            },
            AfarsTargetKind::OpTQuad {
                quad: 0,
                param: OpTQuadParam::WindowDepth,
            },
            AfarsTargetKind::OpTQuad {
                quad: 0,
                param: OpTQuadParam::AllpassG,
            },
            AfarsTargetKind::OpTQuad {
                quad: 0,
                param: OpTQuadParam::RampSpanOct,
            },
            AfarsTargetKind::OpTQuad {
                quad: 0,
                param: OpTQuadParam::MTap(0),
            },
            AfarsTargetKind::GDi { ch: 0 },
            AfarsTargetKind::GDi { ch: 1 },
            AfarsTargetKind::Slot31 { ch: 0 },
            AfarsTargetKind::Slot31 { ch: 1 },
            AfarsTargetKind::D0SenseVcaLogBias,
            AfarsTargetKind::PooledQ {
                param: PooledQParam::GammaBc,
            },
            AfarsTargetKind::PooledQ {
                param: PooledQParam::ZohHoldDepth,
            },
            AfarsTargetKind::PooledQ {
                param: PooledQParam::BetaQ,
            },
            AfarsTargetKind::PooledPPhasorRateOct,
            AfarsTargetKind::LfoRateDelta { lfo: 0 },
            AfarsTargetKind::LfoSkewDelta { lfo: 0 },
            AfarsTargetKind::DynGateCh { ch: 0 },
        ];
        {
            let cold = slab.cold_mut();
            cold.latched_target_count = kinds.len();
            for (i, &k) in kinds.iter().enumerate() {
                assert!(AfarsTargetId::encode(k).is_some());
                cold.latched_target_kinds[i] = Some(k);
                cold.latched_target_deltas[i] = 0.2;
            }
            cold.latched_z_head[0] = 0.25;
            cold.hoisted_initialized = false;
        }
        hoist_core_quads_and_readouts(&mut slab);
        // Second call with identical deltas hits early-return fast path.
        hoist_core_quads_and_readouts(&mut slab);

        // Incremental delta update + 3 kHz slew tick covering FbPsi rotor update.
        slab.cold_mut().latched_target_deltas[19] = 0.6; // FbPsi
        slab.cold_mut().latched_target_deltas[0] = 0.4; // StripL::Log2Fc
        step_control_tick_3khz(&mut slab);
        assert!(slab.transport_quad_hot(0).current_psi > 0.0);
        assert!(slab.lite.g_di_lr[0] > 0.0);
        assert_ne!(slab.lite.slot31_lr_gain_fp16[0], 0);
        assert!(slab.cold().modal_poles_dirty);

        // Verify zero-zoh_rate branch in apply_dirty_global_buses.
        slab.cold_mut().wire_quantizer.zoh_rate_hz = F32::new(0.0);
        slab.cold_mut().latched_target_deltas[36] = 0.3;
        hoist_core_quads_and_readouts(&mut slab);
    }
}
