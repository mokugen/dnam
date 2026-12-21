//! Causal `SONA v5.0` `4`-frame micro-chunking, `1`-frame peel, Strip-Highway `(u_in, s_core_<t,
//! v_T <= t)`, unified `1x` `T` delay bus, `1 -> 1` mono fast path, and `0-ULP` chunk-split
//! invariant block execution (`#![no_std]`, `!alloc`, `#![forbid(unsafe_code)]`, `ADR-0030`).

#![forbid(unsafe_code)]

pub(super) mod core_runner;
mod inline_hot;
pub(super) mod telemetry;
pub(super) mod temporal_bus;

use crate::graph::GraphBackend;
use crate::graph::slab::ctrl_latch::{
    hoist_core_quads_and_readouts, hoist_core_quads_and_readouts_inline, step_control_tick_3khz,
    step_control_tick_3khz_inline,
};
use crate::graph::transport::{QuadTopRead, TRANSPORT_MAX_QUADS, resolve_quad_ring};
use crate::math::{CERTIFIED_INPUT_ENVELOPE_MIN_F32, fp16_to_f32, sanitize_input_sample};
use crate::types::VmError;

use super::layout::SonaHotSlab;
use core_runner::{capture_tsyn_relock, run_core_chunk4, run_core_single_frame};
use telemetry::{BlockTelemetry, finalize_frame_output_with_telem};
use temporal_bus::{
    eval_tier_causal_vt_1x, eval_tier_causal_vt_1x_chunk4, step_reflections_chunk4,
    step_unified_1x_t_and_sum,
};

#[cfg(target_arch = "x86_64")]
pub(crate) use inline_hot::{
    process_block_sona_inline, process_tick16_const_inline, step_frame_sona_inline,
};

#[inline(always)]
fn step_transport_top_via_slab<B: GraphBackend>(
    slab: &mut SonaHotSlab<'_, B>,
) -> Result<[QuadTopRead; TRANSPORT_MAX_QUADS], VmError> {
    let cold = &mut slab.cold.as_mut_slice()[0];
    let active_q = cold.active_transport_quads.min(TRANSPORT_MAX_QUADS);
    let quad_refs = [
        &mut slab.lite.transport_quad0,
        &mut slab.full_delta.transport_quad1,
        &mut slab.pro_delta.transport_quad2,
        &mut slab.ultra_delta.transport_quad3,
    ];
    let mut reads = [QuadTopRead::default(); TRANSPORT_MAX_QUADS];
    for q in 0..active_q {
        let ring = resolve_quad_ring(
            q,
            quad_refs[q].flags,
            &mut slab.lite.transport0_ring,
            &mut cold.transport_ext,
        )?;
        reads[q] = quad_refs[q].read_top_of_frame_v_read::<B>(
            ring,
            cold.transport_schroeder.get_mut(q),
            &cold.transport_quad_eff[q],
            &mut cold.transport_quad_runtime[q],
        );
    }
    Ok(reads)
}

#[inline(always)]
fn step_transport_top_chunk4_via_slab<B: GraphBackend>(
    slab: &mut SonaHotSlab<'_, B>,
    reads_4: &mut [[QuadTopRead; TRANSPORT_MAX_QUADS]; 4],
) -> Result<(), VmError> {
    let cold = &mut slab.cold.as_mut_slice()[0];
    let active_q = cold.active_transport_quads.min(TRANSPORT_MAX_QUADS);
    let quad_refs = [
        &mut slab.lite.transport_quad0,
        &mut slab.full_delta.transport_quad1,
        &mut slab.pro_delta.transport_quad2,
        &mut slab.ultra_delta.transport_quad3,
    ];
    for q in 0..active_q {
        let ring = resolve_quad_ring(
            q,
            quad_refs[q].flags,
            &mut slab.lite.transport0_ring,
            &mut cold.transport_ext,
        )?;
        let q_reads = quad_refs[q].read_top_of_frame_chunk4::<B>(
            ring,
            cold.transport_schroeder.get_mut(q),
            &cold.transport_quad_eff[q],
            &mut cold.transport_quad_runtime[q],
        );
        for f in 0..4 {
            reads_4[f][q] = q_reads[f];
        }
    }
    Ok(())
}

/// Evaluates `ControlBus` at the start of a host frame, draining stereo-symmetric `D_0` CIC
/// envelope feedback (`Strip 0` `D_0` + optional `1x` `D0FrontHot`) on `3 kHz` boundaries and
/// latching strictly on `4`-frame microchunk boundaries (`0-ULP` `process(1) == process(16)`).
#[inline(always)]
fn control_step_frame_inner<B: GraphBackend, const INLINE_HOT: bool>(
    slab: &mut SonaHotSlab<'_, B>,
) {
    let (should_tick, latch_pending, was_zero) = match slab.cold().ctrl_bus.as_ref() {
        Some(bus) => {
            let ticking = bus.should_tick();
            (
                ticking,
                slab.cold().ctrl_latch_pending,
                ticking && bus.ctrl_sub_counter == 0,
            )
        }
        None => return,
    };
    if !should_tick && !latch_pending {
        return;
    }

    let tick_mod4 = (slab.lite.sample_tick & 3) == 0;
    let env_opt = if was_zero {
        let cold = slab.cold_mut();
        let inv = cold.zoh.inv_k_ctrl_m_core_f32;
        let q_env = [
            (cold.d0_env_accum[0] * inv).clamp(0.0, 1.0),
            (cold.d0_env_accum[1] * inv).clamp(0.0, 1.0),
            (cold.d0_env_accum[2] * inv).clamp(0.0, 1.0),
            (cold.d0_env_accum[3] * inv).clamp(0.0, 1.0),
        ];
        cold.d0_env_accum = [0.0; 4];
        cold.d0_env_sub_count = 0;
        cold.last_d0_q_env = q_env;
        Some(q_env)
    } else {
        None
    };

    let cold = &mut slab.cold.as_mut_slice()[0];
    let mut need_hoist = false;
    if let Some(bus) = cold.ctrl_bus.as_mut() {
        if should_tick {
            let sub_before = bus.ctrl_sub_counter;
            if INLINE_HOT {
                bus.step_frame_inline(env_opt);
            } else {
                bus.step_frame(env_opt);
            }
            if (sub_before & 3) == 0 && !(tick_mod4 || was_zero) {
                cold.ctrl_latch_pending = true;
            }
        }
        if tick_mod4 || was_zero {
            cold.ctrl_latch_pending = false;
            let n_active = bus.active_target_count();
            let new_zh = bus.z_head_full();
            let count_changed = n_active != cold.latched_target_count;
            let changed = count_changed
                || (0..n_active).any(|i| {
                    bus.current_targets[i].to_bits() != cold.latched_target_deltas[i].to_bits()
                })
                || (0..8).any(|i| new_zh[i].to_bits() != cold.latched_z_head[i].to_bits());
            if changed {
                if count_changed {
                    cold.latched_target_count = n_active;
                    cold.latched_target_kinds[..n_active].copy_from_slice(bus.decoded_targets());
                    if n_active < crate::bin::AFARS_MAX_TARGETS {
                        cold.latched_target_kinds[n_active..].fill(None);
                        cold.latched_target_deltas[n_active..].fill(0.0);
                    }
                    cold.hoisted_initialized = false;
                }
                cold.latched_target_deltas[..n_active]
                    .copy_from_slice(&bus.current_targets[..n_active]);
                cold.latched_z_head = new_zh;
                need_hoist = true;
            }
        }
    }

    if was_zero {
        if INLINE_HOT {
            step_control_tick_3khz_inline(slab);
        } else {
            step_control_tick_3khz(slab);
        }
    } else if need_hoist {
        if INLINE_HOT {
            hoist_core_quads_and_readouts_inline(slab);
        } else {
            hoist_core_quads_and_readouts(slab);
        }
    }
}

#[inline(always)]
fn apply_front_d0_and_pre_q<B: GraphBackend>(
    slab: &mut SonaHotSlab<'_, B>,
    u_lr: [f32; 2],
) -> [f32; 2] {
    let m_core_weight = slab.cold().zoh.m_core as f32;
    let (d0_l, d0_r) = {
        let cold = &mut slab.cold.as_mut_slice()[0];
        slab.lite
            .d0_front
            .step_frame(u_lr[0], u_lr[1], m_core_weight, &mut cold.d0_env_accum)
    };
    let u_d0 = [d0_l, d0_r];
    let mix = fp16_to_f32(slab.lite.q_pre_mix_fp16);
    if mix <= 0.0 {
        return u_d0;
    }
    let hoisted = slab.cold().op_n_pre_hoisted;
    slab.lite
        .pooled_q
        .step_blended_stereo(u_d0[0], u_d0[1], mix, &hoisted)
}

#[inline]
fn step_frame_with_telem<B: GraphBackend, const INLINE_HOT: bool>(
    slab: &mut SonaHotSlab<'_, B>,
    in_l: f32,
    in_r: f32,
    tel: &mut BlockTelemetry,
) -> Result<(f32, f32), VmError> {
    control_step_frame_inner::<B, INLINE_HOT>(slab);
    let tsyn_relock = capture_tsyn_relock(slab);
    let in_r = if slab.single_input() { in_l } else { in_r };
    let clean_l = sanitize_input_sample(in_l, CERTIFIED_INPUT_ENVELOPE_MIN_F32, &mut tel.sat_flags);
    let clean_r = sanitize_input_sample(in_r, CERTIFIED_INPUT_ENVELOPE_MIN_F32, &mut tel.sat_flags);
    let mono_fast = slab.can_use_mono_fast_path();

    let reads = step_transport_top_via_slab(slab)?;
    let vt_1x = eval_tier_causal_vt_1x(slab, &reads);
    let u_front = apply_front_d0_and_pre_q(slab, [clean_l, clean_r]);
    let core_out = run_core_single_frame(slab, u_front, &vt_1x, mono_fast, tsyn_relock);
    let (raw_l, raw_r) = step_unified_1x_t_and_sum(
        slab,
        &reads,
        &core_out,
        [clean_l, clean_r],
        u_front,
        mono_fast,
        None,
        tel,
    )?;
    let out = finalize_frame_output_with_telem(raw_l, raw_r, tel);
    if slab.cold().tier_ramp_rem > 0 {
        slab.cold_mut().tier_ramp_rem -= 1;
    }
    slab.lite.sample_tick = slab.lite.sample_tick.wrapping_add(1);
    Ok(out)
}

#[inline]
fn process_microchunk_4_inner<B: GraphBackend, const INLINE_HOT: bool>(
    slab: &mut SonaHotSlab<'_, B>,
    in_l: &[f32],
    in_r: &[f32],
    out_l: &mut [f32],
    out_r: &mut [f32],
    tel: &mut BlockTelemetry,
) -> Result<(), VmError> {
    // Advance ControlBus across all 4 frames upfront: frame 0 latches on sample_tick & 3 == 0;
    // frames 1..3 advance counters without latching (0-ULP parity with 4x step_frame).
    let mut tsyn_relock_4 = [None; 4];
    for slot in &mut tsyn_relock_4 {
        control_step_frame_inner::<B, INLINE_HOT>(slab);
        *slot = capture_tsyn_relock(slab);
        slab.lite.sample_tick = slab.lite.sample_tick.wrapping_add(1);
    }
    slab.lite.sample_tick = slab.lite.sample_tick.wrapping_sub(4);

    let single = slab.single_input();
    let mono_fast = slab.can_use_mono_fast_path();
    let mut clean_4 = [[0.0_f32; 2]; 4];
    for f in 0..4 {
        let ir = if single { in_l[f] } else { in_r[f] };
        clean_4[f][0] = sanitize_input_sample(
            in_l[f],
            CERTIFIED_INPUT_ENVELOPE_MIN_F32,
            &mut tel.sat_flags,
        );
        clean_4[f][1] =
            sanitize_input_sample(ir, CERTIFIED_INPUT_ENVELOPE_MIN_F32, &mut tel.sat_flags);
    }

    let mut reads_4 = [[QuadTopRead::default(); TRANSPORT_MAX_QUADS]; 4];
    step_transport_top_chunk4_via_slab(slab, &mut reads_4)?;

    let vt_1x_4 = eval_tier_causal_vt_1x_chunk4(slab, &reads_4);
    let mut u_front_4 = [[0.0_f32; 2]; 4];
    for f in 0..4 {
        u_front_4[f] = apply_front_d0_and_pre_q(slab, clean_4[f]);
    }

    let core_4 = run_core_chunk4(slab, &u_front_4, &vt_1x_4, mono_fast, &tsyn_relock_4);
    let pre_refl_4 = step_reflections_chunk4(slab, &core_4, mono_fast);

    for f in 0..4 {
        let (raw_l, raw_r) = step_unified_1x_t_and_sum(
            slab,
            &reads_4[f],
            &core_4[f],
            clean_4[f],
            u_front_4[f],
            mono_fast,
            pre_refl_4.map(|arr| arr[f]),
            tel,
        )?;
        let (ol, or) = finalize_frame_output_with_telem(raw_l, raw_r, tel);
        out_l[f] = ol;
        out_r[f] = or;
    }
    slab.lite.sample_tick = slab.lite.sample_tick.wrapping_add(4);
    Ok(())
}

#[inline]
pub(super) fn process_block_impl<B: GraphBackend, const INLINE_HOT: bool>(
    slab: &mut SonaHotSlab<'_, B>,
    in_l: &[f32],
    in_r: &[f32],
    out_l: &mut [f32],
    out_r: &mut [f32],
) -> Result<(), VmError> {
    let n = in_l.len();
    if in_r.len() != n || out_l.len() != n || out_r.len() != n {
        return Err(VmError::InsufficientBackingCapacity);
    }
    if n == 0 {
        return Ok(());
    }
    let mut tel = BlockTelemetry::begin_block(slab);
    let mut i = 0_usize;
    while i < n {
        let rem = n - i;
        let can_chunk4 =
            rem >= 4 && (slab.lite.sample_tick & 3) == 0 && slab.cold().tier_ramp_rem == 0 && {
                match slab.cold().ctrl_bus.as_ref() {
                    None => true,
                    Some(bus) => !bus.should_tick() || (bus.ctrl_sub_counter & 3) == 0,
                }
            };
        if can_chunk4 {
            if INLINE_HOT {
                process_microchunk_4_inner::<B, true>(
                    slab,
                    &in_l[i..i + 4],
                    &in_r[i..i + 4],
                    &mut out_l[i..i + 4],
                    &mut out_r[i..i + 4],
                    &mut tel,
                )?;
            } else {
                process_microchunk_4::<B>(
                    slab,
                    &in_l[i..i + 4],
                    &in_r[i..i + 4],
                    &mut out_l[i..i + 4],
                    &mut out_r[i..i + 4],
                    &mut tel,
                )?;
            }
            i += 4;
        } else {
            let (ol, or) =
                step_frame_with_telem::<B, INLINE_HOT>(slab, in_l[i], in_r[i], &mut tel)?;
            out_l[i] = ol;
            out_r[i] = or;
            i += 1;
        }
    }
    tel.flush_into(slab);
    Ok(())
}

/// Executes one `4`-frame aligned `SONA v5.0` micro-chunk (`0-ULP` parity with `4 x step_frame`).
#[inline(never)]
fn process_microchunk_4<B: GraphBackend>(
    slab: &mut SonaHotSlab<'_, B>,
    in_l: &[f32],
    in_r: &[f32],
    out_l: &mut [f32],
    out_r: &mut [f32],
    tel: &mut BlockTelemetry,
) -> Result<(), VmError> {
    process_microchunk_4_inner::<B, false>(slab, in_l, in_r, out_l, out_r, tel)
}

/// Steps one host sample (`0-ULP` chunk-split identical to `process_block_sona` of length `1`).
#[inline(never)]
pub fn step_frame_sona<B: GraphBackend>(
    slab: &mut SonaHotSlab<'_, B>,
    in_l: f32,
    in_r: f32,
) -> Result<(f32, f32), VmError> {
    let mut tel = BlockTelemetry::begin_block(slab);
    let out = step_frame_with_telem::<B, false>(slab, in_l, in_r, &mut tel)?;
    tel.flush_into(slab);
    Ok(out)
}

/// Processes a fixed `16`-frame (`3 kHz` tick at `48 kHz`) slice (`0-ULP` vs `16 x step_frame`).
#[inline(never)]
pub fn process_tick16_const<B: GraphBackend>(
    slab: &mut SonaHotSlab<'_, B>,
    in_l: &[f32; 16],
    in_r: &[f32; 16],
    out_l: &mut [f32; 16],
    out_r: &mut [f32; 16],
) -> Result<(), VmError> {
    process_block_impl::<B, false>(slab, in_l, in_r, out_l, out_r)
}

/// Processes an arbitrary-length stereo block with strict `4`-frame micro-chunk gating (`0-ULP`
/// chunk-split invariance across every block schedule).
#[inline(never)]
pub fn process_block_sona<B: GraphBackend>(
    slab: &mut SonaHotSlab<'_, B>,
    in_l: &[f32],
    in_r: &[f32],
    out_l: &mut [f32],
    out_r: &mut [f32],
) -> Result<(), VmError> {
    process_block_impl::<B, false>(slab, in_l, in_r, out_l, out_r)
}
