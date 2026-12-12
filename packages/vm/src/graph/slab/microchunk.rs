//! Causal `SONA v5.0` `4`-frame micro-chunking, `1`-frame peel, `Node 0/1/2` pooled `{T, P, Q}`,
//! `1 -> 1` mono fast path, and `0-ULP` chunk-split invariant block execution
//! (`#![no_std]`, `!alloc`, `#![forbid(unsafe_code)]`, `ADR-0030`).

#![forbid(unsafe_code)]

pub(super) mod core_runner;
mod inline_hot;
pub(super) mod node2;
pub(super) mod telemetry;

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
use node2::{step_node2_post_and_transport_end, step_node2_s_cab, step_node2_s_cab_chunk4};
use telemetry::{BlockTelemetry, finalize_frame_output_with_telem};

#[cfg(target_arch = "x86_64")]
pub(crate) use inline_hot::{
    process_block_sona_inline, process_tick16_const_inline, step_frame_sona_inline,
};

#[inline(always)]
fn eval_node0_temporal_taps_chunk4<B: GraphBackend>(
    slab: &SonaHotSlab<'_, B>,
    reads_4: &[[QuadTopRead; TRANSPORT_MAX_QUADS]; 4],
) -> [[f32; 2]; 4] {
    let op_t_gain = fp16_to_f32(slab.lite.op_t_gain_fp16);
    let ret_l = fp16_to_f32(slab.lite.node0_t_route_fp16[2]);
    let ret_r = fp16_to_f32(slab.lite.node0_t_route_fp16[3]);
    if op_t_gain == 0.0 && ret_l == 0.0 && ret_r == 0.0 {
        return [[0.0, 0.0]; 4];
    }
    let active_q = slab.cold().active_transport_quads.min(TRANSPORT_MAX_QUADS);
    let mut wl = [[0.0_f32; 4]; TRANSPORT_MAX_QUADS];
    let mut wr = [[0.0_f32; 4]; TRANSPORT_MAX_QUADS];
    for q in 0..active_q {
        let base = q * 4;
        let p0 = slab.opt_to_lr_fp16(base);
        let p1 = slab.opt_to_lr_fp16(base + 1);
        let p2 = slab.opt_to_lr_fp16(base + 2);
        let p3 = slab.opt_to_lr_fp16(base + 3);
        wl[q] = B::fp16x4_to_f32x4(&[p0[0], p1[0], p2[0], p3[0]]);
        wr[q] = B::fp16x4_to_f32x4(&[p0[1], p1[1], p2[1], p3[1]]);
    }
    let scale_l = op_t_gain + ret_l;
    let scale_r = op_t_gain + ret_r;
    let mut out = [[0.0_f32; 2]; 4];
    for f in 0..4 {
        let mut acc_l = 0.0_f32;
        let mut acc_r = 0.0_f32;
        for q in 0..active_q {
            let v = &reads_4[f][q].cb_v_read;
            for l in 0..4 {
                acc_l += v[l] * wl[q][l];
                acc_r += v[l] * wr[q][l];
            }
        }
        out[f] = [scale_l * acc_l, scale_r * acc_r];
    }
    out
}

#[inline(always)]
fn eval_node0_temporal_taps<B: GraphBackend>(
    slab: &SonaHotSlab<'_, B>,
    reads: &[QuadTopRead; TRANSPORT_MAX_QUADS],
) -> [f32; 2] {
    let op_t_gain = fp16_to_f32(slab.lite.op_t_gain_fp16);
    let ret_l = fp16_to_f32(slab.lite.node0_t_route_fp16[2]);
    let ret_r = fp16_to_f32(slab.lite.node0_t_route_fp16[3]);
    if op_t_gain == 0.0 && ret_l == 0.0 && ret_r == 0.0 {
        return [0.0, 0.0];
    }
    let active_lines = slab.cold().active_transport_quads.min(TRANSPORT_MAX_QUADS) * 4;
    let mut acc_l = 0.0_f32;
    let mut acc_r = 0.0_f32;
    for idx in 0..active_lines {
        let v = reads[idx >> 2].cb_v_read[idx & 3];
        let [wl, wr] = slab.opt_to_lr_fp16(idx);
        acc_l += v * fp16_to_f32(wl);
        acc_r += v * fp16_to_f32(wr);
    }
    let scale_l = op_t_gain + ret_l;
    let scale_r = op_t_gain + ret_r;
    [scale_l * acc_l, scale_r * acc_r]
}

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
/// envelope feedback (`0.5 * (|e_{0,L}| + |e_{0,R}|) / (K_ctrl * m_core)`) on `3 kHz` boundaries
/// and latching strictly on `4`-frame microchunk boundaries (`0-ULP` `process(1) == process(16)`).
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
            let new_zs = bus.current_z_stage_16();
            let new_zh = bus.z_head_full();
            let new_gs = bus.g_strip_eff();
            let new_otq = bus.op_t_q();
            let new_s31 = bus.slot31_lr_gains();
            let changed = (0..32).any(|i| {
                bus.current_stage_params[i].to_bits() != cold.latched_stage_params[i].to_bits()
            }) || (0..16)
                .any(|i| new_zs[i].to_bits() != cold.latched_z_stage[i].to_bits())
                || (0..8).any(|i| new_zh[i].to_bits() != cold.latched_z_head[i].to_bits())
                || (0..8).any(|i| new_gs[i].to_bits() != cold.latched_g_strip[i].to_bits())
                || (0..16).any(|i| new_otq[i].to_bits() != cold.latched_op_t_q[i].to_bits())
                || (0..2).any(|i| new_s31[i].to_bits() != cold.latched_slot31_lr[i].to_bits());
            if changed {
                cold.latched_stage_params = bus.current_stage_params;
                cold.latched_z_stage = new_zs;
                cold.latched_z_head = new_zh;
                cold.latched_g_strip = new_gs;
                cold.latched_op_t_q = new_otq;
                cold.latched_slot31_lr = new_s31;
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
fn apply_node0_q<B: GraphBackend>(slab: &mut SonaHotSlab<'_, B>, u_lr: [f32; 2]) -> [f32; 2] {
    let mix = fp16_to_f32(slab.lite.q_node0_mix_fp16);
    if mix <= 0.0 {
        return u_lr;
    }
    let hoisted = slab.cold().op_n_pre_hoisted;
    slab.lite
        .pooled_q
        .step_blended_stereo(u_lr[0], u_lr[1], mix, &hoisted)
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
    let cb_t = eval_node0_temporal_taps(slab, &reads);
    let u_node0 = apply_node0_q(slab, [clean_l + cb_t[0], clean_r + cb_t[1]]);
    let s_core = run_core_single_frame(slab, u_node0, mono_fast, tsyn_relock);
    let s_cab = step_node2_s_cab(slab, s_core, [clean_l, clean_r], mono_fast);
    let post = step_node2_post_and_transport_end(slab, &reads, s_cab, mono_fast, tel)?;
    let out = finalize_frame_output_with_telem(
        post.tank_lr.0,
        post.tank_lr.1,
        post.core_lr,
        post.wet_lr,
        tel,
    );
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

    let cb_t_4 = eval_node0_temporal_taps_chunk4(slab, &reads_4);
    let mut u_node0_4 = [[0.0_f32; 2]; 4];
    for f in 0..4 {
        u_node0_4[f] = apply_node0_q(
            slab,
            [clean_4[f][0] + cb_t_4[f][0], clean_4[f][1] + cb_t_4[f][1]],
        );
    }

    let s_core_4 = run_core_chunk4(slab, &u_node0_4, mono_fast, &tsyn_relock_4);
    let s_cab_4 = step_node2_s_cab_chunk4(slab, &s_core_4, &clean_4, mono_fast);

    for f in 0..4 {
        let post =
            step_node2_post_and_transport_end(slab, &reads_4[f], s_cab_4[f], mono_fast, tel)?;
        let (ol, or) = finalize_frame_output_with_telem(
            post.tank_lr.0,
            post.tank_lr.1,
            post.core_lr,
            post.wet_lr,
            tel,
        );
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
        let can_chunk4 = rem >= 4 && (slab.lite.sample_tick & 3) == 0 && {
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
