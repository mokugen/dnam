//! Always-inlined unified Arena 0 `AFARS` `ControlBus` boundary evaluation & `4`-frame micro-ramp
//! (`16..64`-frame switch toggle continuation, `#![no_std]`, `!alloc`, `#![forbid(unsafe_code)]`,
//! `ADR-0030`, `0`-MAC idle skip, `0-ULP` parity with [`crate::control::ControlBus::step_frame`]).

#![forbid(unsafe_code)]

use crate::bin::arena_wire::afars::{AFARS_MAX_TARGETS, AFARS_Z_HEAD_DIM};
use crate::control::afars::eval_afars_dynamic_into;
use crate::control::tempo::{
    CANONICAL_SUBDIV_HZ_PER_BPM_F64, smooth_relock_q32_tick, subdivision_phase_q32,
};
use crate::math::{MathBackend, Q0_192Phase, q32_phase_to_phasor, rcp_nr6_f64, round_f64};

use super::dispatch::micro_ramp_alpha_for_chunks;
use super::state::{AFARS_RAMP_OFF_Z_HEAD, ControlBus};
use super::tick::{step_lfos_quad_bank, update_env_states};

#[inline(always)]
fn advance_tempo_lock_boundary(bus: &mut ControlBus<'_, impl MathBackend>) {
    let lock = &mut bus.tempo_lock;
    if !lock.active || lock.lock_mask == 0 {
        return;
    }
    let beats_per_sec = f64::from(lock.bpm) * rcp_nr6_f64(60.0);
    let beats_per_sec_q32 = round_f64(beats_per_sec * 4_294_967_296.0) as u64;
    let beat_inc_per_frame_q32 =
        ((u128::from(lock.frame_inc_q64) * u128::from(beats_per_sec_q32)) >> 32) as u64;
    let beat_inc_tick_q32 = beat_inc_per_frame_q32.saturating_mul(u64::from(bus.ctrl_stride));

    let cur_total_beats = (u64::from(lock.beat_mod12) << 32) | u64::from(lock.within_beat_q32);
    let next_total = cur_total_beats.wrapping_add(beat_inc_tick_q32);
    let beat_hi = next_total >> 32;
    lock.beat_mod12 = (beat_hi % 12) as u8;
    lock.within_beat_q32 = next_total as u32;

    let inv_fs_q32 = bus.inv_fs_vm_q32;
    let bpm_f64 = f64::from(lock.bpm);
    for j in 0..4 {
        if (lock.lock_mask & (1 << j)) == 0 {
            continue;
        }
        let sub_idx = lock.subdiv_idx[j].min(11);
        let target_q32 = subdivision_phase_q32(
            lock.beat_mod12,
            lock.within_beat_q32,
            sub_idx,
            lock.phase_offset_q32[j],
        );
        let prev_subdiv_q32 = lock.locked_phase_q32[j];
        let adv_subdiv_q32 = target_q32.wrapping_sub(prev_subdiv_q32);
        lock.target_phase_q32[j] = target_q32;
        lock.locked_phase_q32[j] = smooth_relock_q32_tick(
            prev_subdiv_q32,
            adv_subdiv_q32,
            target_q32,
            lock.max_relock_corr_q32,
        );
        let (c, s) = q32_phase_to_phasor(lock.locked_phase_q32[j]);
        bus.lfo_phasors[j] = [c, s];
        bus.lfo_phases_q192[j] = Q0_192Phase {
            words: [0, 0, u64::from(lock.locked_phase_q32[j]) << 32],
        };
        bus.lfo_phase_q32[j] = lock.locked_phase_q32[j];
        let hz = bpm_f64 * CANONICAL_SUBDIV_HZ_PER_BPM_F64[usize::from(sub_idx)];
        bus.lfo_inc_vm_q32[j] = (hz * inv_fs_q32 + 0.5) as u32;
    }
}

#[inline(always)]
pub(super) fn eval_dispatch_into_ramp_targets<B: MathBackend>(
    bus: &mut ControlBus<'_, B>,
    q2_01: &[f32; 4],
    q2_23: &[f32; 4],
) {
    if bus.afars.is_active() {
        eval_afars_dynamic_into::<B>(
            &bus.afars,
            &bus.afars_lookup,
            bus.tier.index(),
            &bus.afars_cache,
            *q2_01,
            *q2_23,
            bus.env_states,
            &mut bus.target_deltas,
            &mut bus.z_head_target,
        );
        let active_n = bus.active_target_count();
        bus.ramp_bank.target[..active_n].copy_from_slice(&bus.target_deltas[..active_n]);
        if active_n < AFARS_MAX_TARGETS {
            bus.ramp_bank.target[active_n..AFARS_MAX_TARGETS].fill(0.0);
        }
        bus.ramp_bank.target[AFARS_RAMP_OFF_Z_HEAD..AFARS_RAMP_OFF_Z_HEAD + AFARS_Z_HEAD_DIM]
            .copy_from_slice(&bus.z_head_target);
        return;
    }

    bus.target_deltas = [0.0; AFARS_MAX_TARGETS];
    bus.z_head_target = [0.0; AFARS_Z_HEAD_DIM];
    bus.ramp_bank.target.fill(0.0);
}

impl<B: MathBackend> ControlBus<'_, B> {
    /// Always-inlined control-boundary update for `#[target_feature]` loops (`0-ULP` parity).
    ///
    /// When `!self.is_dirty`, `AFARS` static Levels 1–3 are skipped (`0` static MACs).
    /// Discrete switch toggles extend micro-ramping smoothly over `switch_ramp_frames` (`16..=64`
    /// host frames) via compile-time reciprocal lookup (`0 FDIV`).
    #[inline(always)]
    pub(crate) fn tick_control_boundary_inline(&mut self, sensory_env: Option<[f32; 4]>) {
        self.clamp_and_eval_static_if_dirty();
        advance_tempo_lock_boundary(self);

        let (q2_01, q2_23) = step_lfos_quad_bank(self);
        update_env_states(&mut self.env_states, sensory_env);

        eval_dispatch_into_ramp_targets(self, &q2_01, &q2_23);

        let normal_chunks = (self.ctrl_stride >> 2).clamp(1, 64) as u8;
        let switch_chunks = ((u32::from(self.switch_ramp_frames) + 3) >> 2).clamp(4, 16) as u8;
        let total_chunks = if self.switch_toggled_pending {
            self.switch_toggled_pending = false;
            normal_chunks.max(switch_chunks)
        } else if self.ramp_bank.chunks_remaining > normal_chunks {
            self.ramp_bank.chunks_remaining
        } else {
            normal_chunks
        };
        let alpha_chunk = micro_ramp_alpha_for_chunks(total_chunks);
        self.alpha_ramp = alpha_chunk;
        self.ramp_bank
            .start_window_and_step_chunk0::<B>(alpha_chunk, total_chunks);
        let active_n = self.active_target_count();
        self.current_targets[..active_n].copy_from_slice(&self.ramp_bank.current[..active_n]);
        self.prev_target_deltas[..active_n].copy_from_slice(&self.ramp_bank.prev[..active_n]);
        self.target_ramp_deltas[..active_n].copy_from_slice(&self.ramp_bank.delta[..active_n]);
    }

    /// Always-inlined frame step for `#[target_feature]` loops (`0-ULP` parity, `0`-MAC idle).
    #[inline(always)]
    pub(crate) fn step_frame_inline(
        &mut self,
        sensory_env: Option<[f32; 4]>,
    ) -> Option<&[f32; AFARS_MAX_TARGETS]> {
        if !self.should_tick() {
            self.ctrl_sub_counter = 0;
            return None;
        }
        if self.ctrl_sub_counter == 0 {
            self.tick_control_boundary_inline(sensory_env);
        } else if (self.ctrl_sub_counter & 3) == 0 {
            self.ramp_bank.advance_chunk::<B>();
            let active_n = self.active_target_count();
            self.current_targets[..active_n].copy_from_slice(&self.ramp_bank.current[..active_n]);
        }
        self.ctrl_sub_counter += 1;
        if self.ctrl_sub_counter >= self.ctrl_stride {
            self.ctrl_sub_counter = 0;
        }
        if !self.should_tick() {
            self.ctrl_sub_counter = 0;
        }
        Some(&self.current_targets)
    }
}
