//! Shared `const INLINE_HOT: bool` microchunk/block/frame execution helpers for standard and
//! `#[target_feature]` dispatch (`#![no_std]`, `#![forbid(unsafe_code)]`, `0-ULP` parity).

#![forbid(unsafe_code)]

use dnam_kernels::KernelVec4;

use crate::graph::GraphBackend;
use crate::graph::sensory::{CONTROL_BUS_ENV_MAX, SensoryChunkRegs, canonicalize_unit_env};
use crate::graph::slab::ctrl_latch::{
    hoist_core_quads_and_readouts, hoist_core_quads_and_readouts_inline, step_control_tick_3khz,
    step_control_tick_3khz_inline,
};
use crate::graph::slab::layout::{SonaHotSlab, refresh_sensory_regs_cache};
use crate::graph::transport::{QuadTopRead, TRANSPORT_MAX_QUADS};
use crate::math::{CERTIFIED_INPUT_ENVELOPE_MIN_F32, clamp_finite_f32, sanitize_input_sample};
use crate::types::VmError;

use super::convolver_chunk::step_convolver_chunk4;
use super::quad_major::{
    PreparedMicrochunkInputs, eval_core_quads_quad_major, finish_transport_and_output_chunk4,
    prepare_microchunk_crossbar_and_u_sub,
};
use super::telemetry::BlockTelemetry;
use super::{process_microchunk_4, step_post_sensory, step_transport_top_chunk4_via_slab};

#[cfg_attr(feature = "profile-stages", inline(never))]
#[cfg_attr(not(feature = "profile-stages"), inline(always))]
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
    let inv_k_ctrl = slab.cold().zoh.inv_k_ctrl_f32;
    let env_opt = if was_zero {
        Some(slab.lite.sensory_quad.flush_and_take_cic_q3(inv_k_ctrl))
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
            let new_z = bus.current_z_stage();
            let new_zh = bus.z_head_full();
            let new_ge = bus.g_edge_eff();
            let new_otq = bus.op_t_q();
            let new_s31 = bus.slot31_lr_gains();
            let stage_changed = (0..32).any(|i| {
                bus.current_stage_params[i].to_bits() != cold.latched_stage_params[i].to_bits()
            }) || (0..8)
                .any(|i| new_z[i].to_bits() != cold.latched_z_stage[i].to_bits())
                || (0..8).any(|i| new_zh[i].to_bits() != cold.latched_z_head[i].to_bits())
                || (0..6).any(|i| new_ge[i].to_bits() != cold.g_edge_eff[i].to_bits())
                || (0..16).any(|i| new_otq[i].to_bits() != cold.latched_op_t_q[i].to_bits())
                || (0..2).any(|i| new_s31[i].to_bits() != cold.latched_slot31_lr[i].to_bits());
            if stage_changed {
                cold.latched_stage_params = bus.current_stage_params;
                cold.latched_z_stage = new_z;
                cold.latched_z_head = new_zh;
                cold.g_edge_eff = new_ge;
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
fn step_frame_sona_with_telem<B: GraphBackend, const INLINE_HOT: bool>(
    slab: &mut SonaHotSlab<'_, B>,
    in_l: f32,
    in_r: f32,
    tel: &mut BlockTelemetry,
) -> Result<(f32, f32), VmError> {
    let in_r = if slab.single_input() { in_l } else { in_r };
    let clean_l = sanitize_input_sample(in_l, CERTIFIED_INPUT_ENVELOPE_MIN_F32, &mut tel.sat_flags);
    let clean_r = sanitize_input_sample(in_r, CERTIFIED_INPUT_ENVELOPE_MIN_F32, &mut tel.sat_flags);
    control_step_frame_inner::<B, INLINE_HOT>(slab);
    if !slab.cold().core_cache.sensory_valid {
        refresh_sensory_regs_cache(slab);
    }
    let mut regs = SensoryChunkRegs::<B::Vec4>::from_static_and_hot(
        &slab.cold().core_cache.sensory_regs,
        &slab.lite.sensory_quad,
    );
    let e_proj = regs.step_sensing_lane_only(clean_l, clean_r);
    regs.store(&mut slab.lite.sensory_quad);
    let g_in = regs.eval_block_vca_gain4([e_proj, 0.0, 0.0, 0.0])[0];
    let (u_l, u_r) = if g_in == 1.0 {
        (clean_l, clean_r)
    } else {
        (g_in * clean_l, g_in * clean_r)
    };
    step_post_sensory(slab, u_l, u_r, tel)
}

#[cfg_attr(not(target_arch = "x86_64"), inline(never))]
fn step_frame_sona_peel<B: GraphBackend, const INLINE_HOT: bool>(
    slab: &mut SonaHotSlab<'_, B>,
    in_l: f32,
    in_r: f32,
    tel: &mut BlockTelemetry,
) -> Result<(f32, f32), VmError> {
    step_frame_sona_with_telem::<B, INLINE_HOT>(slab, in_l, in_r, tel)
}

#[inline(always)]
pub(super) fn step_frame_sona_inner<B: GraphBackend, const INLINE_HOT: bool>(
    slab: &mut SonaHotSlab<'_, B>,
    in_l: f32,
    in_r: f32,
) -> Result<(f32, f32), VmError> {
    let mut tel = BlockTelemetry::begin_block(slab);
    let res = step_frame_sona_with_telem::<B, INLINE_HOT>(slab, in_l, in_r, &mut tel);
    tel.flush_into(slab);
    res
}

#[inline(never)]
pub(super) fn process_microchunk_4_inner<B: GraphBackend, const INLINE_HOT: bool>(
    slab: &mut SonaHotSlab<'_, B>,
    in_l: &[f32],
    in_r: &[f32],
    out_l: &mut [f32],
    out_r: &mut [f32],
    tel: &mut BlockTelemetry,
) -> Result<(), VmError> {
    assert!(in_l.len() >= 4 && in_r.len() >= 4 && out_l.len() >= 4 && out_r.len() >= 4);
    let single_in = slab.single_input();
    let mut u_sense_lr = [[0.0_f32; 2]; 4];
    let cl0 = sanitize_input_sample(
        in_l[0],
        CERTIFIED_INPUT_ENVELOPE_MIN_F32,
        &mut tel.sat_flags,
    );
    let cr0 = sanitize_input_sample(
        if single_in { in_l[0] } else { in_r[0] },
        CERTIFIED_INPUT_ENVELOPE_MIN_F32,
        &mut tel.sat_flags,
    );
    control_step_frame_inner::<B, INLINE_HOT>(slab);

    if !slab.cold().core_cache.sensory_valid {
        refresh_sensory_regs_cache(slab);
    }
    let inv_k_ctrl = slab.cold().zoh.inv_k_ctrl_f32;
    let mut sense = SensoryChunkRegs::<B::Vec4>::from_static_and_hot(
        &slab.cold().core_cache.sensory_regs,
        &slab.lite.sensory_quad,
    );
    let mut clean_lr = [[0.0_f32; 2]; 4];
    let mut e_proj = [0.0_f32; 4];
    clean_lr[0] = [cl0, cr0];
    e_proj[0] = sense.step_sensing_lane_only(cl0, cr0);

    let bus_active = slab
        .cold()
        .ctrl_bus
        .as_ref()
        .is_some_and(crate::control::ControlBus::should_tick);
    for f in 1..4 {
        let clf = sanitize_input_sample(
            in_l[f],
            CERTIFIED_INPUT_ENVELOPE_MIN_F32,
            &mut tel.sat_flags,
        );
        let crf = sanitize_input_sample(
            if single_in { in_l[f] } else { in_r[f] },
            CERTIFIED_INPUT_ENVELOPE_MIN_F32,
            &mut tel.sat_flags,
        );
        clean_lr[f] = [clf, crf];
        if bus_active
            && let Some(bus) = slab.cold.as_mut_slice()[0].ctrl_bus.as_mut()
            && bus.should_tick()
        {
            let sub_before = bus.ctrl_sub_counter;
            let env_opt = if sub_before == 0 {
                let acc = sense.cic_acc.to_array();
                sense.cic_acc = B::Vec4::zero();
                let inv_k = clamp_finite_f32(inv_k_ctrl, 0.0, 1.0, 0.0);
                Some([
                    canonicalize_unit_env(clamp_finite_f32(
                        acc[0] * inv_k,
                        0.0,
                        CONTROL_BUS_ENV_MAX,
                        0.0,
                    )),
                    canonicalize_unit_env(clamp_finite_f32(
                        acc[1] * inv_k,
                        0.0,
                        CONTROL_BUS_ENV_MAX,
                        0.0,
                    )),
                    canonicalize_unit_env(clamp_finite_f32(
                        acc[2] * inv_k,
                        0.0,
                        CONTROL_BUS_ENV_MAX,
                        0.0,
                    )),
                    canonicalize_unit_env(clamp_finite_f32(
                        acc[3] * inv_k,
                        0.0,
                        CONTROL_BUS_ENV_MAX,
                        0.0,
                    )),
                ])
            } else {
                None
            };
            if INLINE_HOT {
                bus.step_frame_inline(env_opt);
            } else {
                bus.step_frame(env_opt);
            }
            if (sub_before & 3) == 0 {
                slab.cold.as_mut_slice()[0].ctrl_latch_pending = true;
            }
        }
        e_proj[f] = sense.step_sensing_lane_only(clf, crf);
    }
    sense.store(&mut slab.lite.sensory_quad);
    let g_vca = sense.eval_block_vca_gain4(e_proj);
    for f in 0..4 {
        let g = g_vca[f];
        u_sense_lr[f] = if g == 1.0 {
            clean_lr[f]
        } else {
            [g * clean_lr[f][0], g * clean_lr[f][1]]
        };
    }

    let mut reads_4 = [[QuadTopRead::default(); TRANSPORT_MAX_QUADS]; 4];
    step_transport_top_chunk4_via_slab(slab, &mut reads_4)?;
    let mut inputs = PreparedMicrochunkInputs::<B::Vec4>::empty();
    prepare_microchunk_crossbar_and_u_sub(slab, &reads_4, &u_sense_lr, &mut inputs, tel);
    let (pre_lr, dir_lr) = eval_core_quads_quad_major(slab, &inputs, tel);
    let conv_lr = step_convolver_chunk4(slab, pre_lr);
    finish_transport_and_output_chunk4(slab, &reads_4, &dir_lr, &conv_lr, out_l, out_r, tel)
}

#[inline(always)]
pub(super) fn process_block_sona_inner<B: GraphBackend, const INLINE_HOT: bool>(
    slab: &mut SonaHotSlab<'_, B>,
    in_l: &[f32],
    in_r: &[f32],
    out_l: &mut [f32],
    out_r: &mut [f32],
) -> Result<(), VmError> {
    let n = in_l.len().min(in_r.len()).min(out_l.len()).min(out_r.len());
    if n == 0 {
        return Ok(());
    }
    let mut tel = BlockTelemetry::begin_block(slab);

    let mut idx = 0_usize;
    let bus_active = slab
        .cold()
        .ctrl_bus
        .as_ref()
        .is_some_and(crate::control::ControlBus::should_tick);
    if !bus_active {
        while idx < n && (slab.lite.sample_tick & 3) != 0 {
            match step_frame_sona_peel::<B, INLINE_HOT>(slab, in_l[idx], in_r[idx], &mut tel) {
                Ok((yl, yr)) => {
                    out_l[idx] = yl;
                    out_r[idx] = yr;
                    idx += 1;
                }
                Err(e) => {
                    tel.flush_into(slab);
                    return Err(e);
                }
            }
        }
        while n - idx >= 4 {
            let res = if INLINE_HOT {
                process_microchunk_4_inner::<B, true>(
                    slab,
                    &in_l[idx..idx + 4],
                    &in_r[idx..idx + 4],
                    &mut out_l[idx..idx + 4],
                    &mut out_r[idx..idx + 4],
                    &mut tel,
                )
            } else {
                process_microchunk_4(
                    slab,
                    &in_l[idx..idx + 4],
                    &in_r[idx..idx + 4],
                    &mut out_l[idx..idx + 4],
                    &mut out_r[idx..idx + 4],
                    &mut tel,
                )
            };
            if let Err(e) = res {
                tel.flush_into(slab);
                return Err(e);
            }
            idx += 4;
        }
        while idx < n {
            match step_frame_sona_peel::<B, INLINE_HOT>(slab, in_l[idx], in_r[idx], &mut tel) {
                Ok((yl, yr)) => {
                    out_l[idx] = yl;
                    out_r[idx] = yr;
                    idx += 1;
                }
                Err(e) => {
                    tel.flush_into(slab);
                    return Err(e);
                }
            }
        }
        tel.flush_into(slab);
        return Ok(());
    }
    while idx < n {
        let rem_frames = n - idx;
        let rem_tick = match slab.cold().ctrl_bus.as_ref() {
            Some(bus) if bus.should_tick() => {
                (bus.ctrl_stride.saturating_sub(bus.ctrl_sub_counter) as usize).max(1)
            }
            _ => usize::MAX,
        };
        if (slab.lite.sample_tick & 3) == 0 && rem_frames >= 4 && rem_tick >= 4 {
            let res = if INLINE_HOT {
                process_microchunk_4_inner::<B, true>(
                    slab,
                    &in_l[idx..idx + 4],
                    &in_r[idx..idx + 4],
                    &mut out_l[idx..idx + 4],
                    &mut out_r[idx..idx + 4],
                    &mut tel,
                )
            } else {
                process_microchunk_4(
                    slab,
                    &in_l[idx..idx + 4],
                    &in_r[idx..idx + 4],
                    &mut out_l[idx..idx + 4],
                    &mut out_r[idx..idx + 4],
                    &mut tel,
                )
            };
            if let Err(e) = res {
                tel.flush_into(slab);
                return Err(e);
            }
            idx += 4;
        } else {
            match step_frame_sona_peel::<B, INLINE_HOT>(slab, in_l[idx], in_r[idx], &mut tel) {
                Ok((yl, yr)) => {
                    out_l[idx] = yl;
                    out_r[idx] = yr;
                    idx += 1;
                }
                Err(e) => {
                    tel.flush_into(slab);
                    return Err(e);
                }
            }
        }
    }
    tel.flush_into(slab);
    Ok(())
}

/// Always-inlined single-frame execution for `#[target_feature]` dispatchers (`0-ULP`).
#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub(crate) fn step_frame_sona_inline<B: GraphBackend>(
    slab: &mut SonaHotSlab<'_, B>,
    in_l: f32,
    in_r: f32,
) -> Result<(f32, f32), VmError> {
    step_frame_sona_inner::<B, true>(slab, in_l, in_r)
}

/// Always-inlined block execution for `#[target_feature]` dispatchers (`0-ULP`).
#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub(crate) fn process_block_sona_inline<B: GraphBackend>(
    slab: &mut SonaHotSlab<'_, B>,
    in_l: &[f32],
    in_r: &[f32],
    out_l: &mut [f32],
    out_r: &mut [f32],
) -> Result<(), VmError> {
    process_block_sona_inner::<B, true>(slab, in_l, in_r, out_l, out_r)
}

/// Always-inlined `16`-frame execution for `#[target_feature]` dispatchers (`0-ULP`).
#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub(crate) fn process_tick16_const_inline<B: GraphBackend>(
    slab: &mut SonaHotSlab<'_, B>,
    in_l: &[f32; 16],
    in_r: &[f32; 16],
    out_l: &mut [f32; 16],
    out_r: &mut [f32; 16],
) -> Result<(), VmError> {
    process_block_sona_inner::<B, true>(slab, in_l, in_r, out_l, out_r)
}

#[cfg(test)]
mod tests {
    use super::{CONTROL_BUS_ENV_MAX, canonicalize_unit_env};
    use crate::graph::sensory::SensoryQuadHot;
    use crate::math::clamp_finite_f32;

    #[test]
    fn test_microchunk_q3_clamp_matches_flush_cic_0ulp_under_extremes() {
        let cases = [
            [0.0_f32, -0.0, 16.0, 32.0],
            [100.0, -100.0, 1.0e9, -1.0e9],
            [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 8.0],
        ];
        let inv_k_ctrl = 0.0625_f32;
        for raw in cases {
            let mut hot = SensoryQuadHot::zero();
            hot.cic_acc = raw;
            let flush_q3 = hot.flush_and_take_cic_q3(inv_k_ctrl);
            let inv_k = clamp_finite_f32(inv_k_ctrl, 0.0, 1.0, 0.0);
            let microchunk_q3 = [
                canonicalize_unit_env(clamp_finite_f32(
                    raw[0] * inv_k,
                    0.0,
                    CONTROL_BUS_ENV_MAX,
                    0.0,
                )),
                canonicalize_unit_env(clamp_finite_f32(
                    raw[1] * inv_k,
                    0.0,
                    CONTROL_BUS_ENV_MAX,
                    0.0,
                )),
                canonicalize_unit_env(clamp_finite_f32(
                    raw[2] * inv_k,
                    0.0,
                    CONTROL_BUS_ENV_MAX,
                    0.0,
                )),
                canonicalize_unit_env(clamp_finite_f32(
                    raw[3] * inv_k,
                    0.0,
                    CONTROL_BUS_ENV_MAX,
                    0.0,
                )),
            ];
            assert_eq!(flush_q3.map(f32::to_bits), microchunk_q3.map(f32::to_bits));
            for v in microchunk_q3 {
                assert!((0.0..=1.0).contains(&v));
                assert_ne!(v.to_bits(), (-0.0_f32).to_bits());
            }
        }
    }
}
