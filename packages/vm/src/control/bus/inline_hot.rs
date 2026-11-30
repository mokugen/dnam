//! Always-inlined `ControlBus` boundary evaluation & `4`-frame micro-ramp frame stepping
//! (`#![no_std]`, `!alloc`, `#![forbid(unsafe_code)]`, deterministic `GRA`, `0`-MAC idle skip,
//! `0-ULP` parity with [`crate::control::ControlBus::step_frame`]).

#![forbid(unsafe_code)]

use crate::control::gra::{eval_gra_dynamic_stage, eval_gra_dynamic_stage_12ch};
use crate::control::tempo::{
    CANONICAL_SUBDIV_HZ_PER_BPM_F64, smooth_relock_q32_tick, subdivision_phase_q32,
};
use crate::math::{MathBackend, Q0_192Phase, q32_phase_to_phasor, rcp_nr6_f64, round_f64};

use super::dispatch::{LegacyDispatchInputs, eval_legacy_w_ctrl_32_inline, micro_ramp_alpha_chunk};
use super::state::{
    ControlBus, RAMP_OFF_G_EDGE, RAMP_OFF_OP_T_Q, RAMP_OFF_SLOT31_R, RAMP_OFF_Z_HEAD,
    RAMP_OFF_Z_STAGE,
};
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
    let use_ultra_gra =
        matches!(bus.tier, crate::types::Tier::Ultra) && bus.gra_has_ultra && bus.gra_ultra.active;
    if use_ultra_gra || bus.gra_base.active {
        let out = if bus.quad_lfo_mode {
            if use_ultra_gra {
                eval_gra_dynamic_stage_12ch::<B, 16>(
                    &bus.gra_ultra.dyn_gate,
                    &bus.gra_cache,
                    *q2_01,
                    *q2_23,
                    bus.env_states,
                    bus.gra_lfo_rate_state,
                )
            } else {
                eval_gra_dynamic_stage_12ch::<B, 8>(
                    &bus.gra_base.dyn_gate,
                    &bus.gra_cache,
                    *q2_01,
                    *q2_23,
                    bus.env_states,
                    bus.gra_lfo_rate_state,
                )
            }
        } else if use_ultra_gra {
            eval_gra_dynamic_stage::<B, 16>(
                &bus.gra_ultra.dyn_gate,
                &bus.gra_cache,
                *q2_01,
                bus.env_states,
                bus.gra_lfo_rate_state,
            )
        } else {
            eval_gra_dynamic_stage::<B, 8>(
                &bus.gra_base.dyn_gate,
                &bus.gra_cache,
                *q2_01,
                bus.env_states,
                bus.gra_lfo_rate_state,
            )
        };
        bus.gra_lfo_rate_state = if bus.quad_lfo_mode {
            bus.lfo_rate_delta_state[0]
        } else {
            out.lfo_rate_next
        };
        bus.stage_targets = out.stage_targets;
        bus.ctrl_basis_4.copy_from_slice(&out.z_stage[0..4]);
        bus.z_stage_ultra.copy_from_slice(&out.z_stage[4..8]);
        bus.z_head_ultra = out.z_head_4_8;

        bus.ramp_bank.target[0..32].copy_from_slice(&out.stage_targets);
        bus.ramp_bank.target[RAMP_OFF_SLOT31_R] = out.slot31_lr[1];
        bus.ramp_bank.target[RAMP_OFF_Z_STAGE..RAMP_OFF_Z_STAGE + 8].copy_from_slice(&out.z_stage);
        bus.ramp_bank.target[RAMP_OFF_Z_HEAD..RAMP_OFF_Z_HEAD + 4].copy_from_slice(&bus.z_head);
        bus.ramp_bank.target[RAMP_OFF_Z_HEAD + 4..RAMP_OFF_Z_HEAD + 8]
            .copy_from_slice(&out.z_head_4_8);
        bus.ramp_bank.target[RAMP_OFF_G_EDGE..RAMP_OFF_G_EDGE + 6].copy_from_slice(&out.g_edge);
        bus.ramp_bank.target[RAMP_OFF_OP_T_Q..RAMP_OFF_OP_T_Q + 16].copy_from_slice(&out.op_t_q);
        return;
    }

    eval_legacy_w_ctrl_32_inline::<B>(
        LegacyDispatchInputs {
            q16_head: &bus.z_head,
            q16_basis: &bus.ctrl_basis_4,
            q16_lfo: q2_01,
            q16_env: &bus.env_states,
            qu: &bus.z_stage_ultra,
            is_ultra: matches!(bus.tier, crate::types::Tier::Ultra),
        },
        &bus.w_ctrl,
        &bus.w_ctrl_ultra,
        &mut bus.stage_targets,
    );
    bus.ramp_bank.target[0..32].copy_from_slice(&bus.stage_targets);
    bus.ramp_bank.target[RAMP_OFF_SLOT31_R] = 0.0;
    bus.ramp_bank.target[RAMP_OFF_Z_STAGE..RAMP_OFF_Z_STAGE + 4].copy_from_slice(&bus.ctrl_basis_4);
    bus.ramp_bank.target[RAMP_OFF_Z_STAGE + 4..RAMP_OFF_Z_STAGE + 8]
        .copy_from_slice(&bus.z_stage_ultra);
    bus.ramp_bank.target[RAMP_OFF_Z_HEAD..RAMP_OFF_Z_HEAD + 4].copy_from_slice(&bus.z_head);
    bus.ramp_bank.target[RAMP_OFF_Z_HEAD + 4..RAMP_OFF_Z_HEAD + 8]
        .copy_from_slice(&bus.z_head_ultra);
    bus.ramp_bank.target[RAMP_OFF_G_EDGE..RAMP_OFF_G_EDGE + 6].fill(0.0);
    bus.ramp_bank.target[RAMP_OFF_OP_T_Q..RAMP_OFF_OP_T_Q + 16].fill(0.0);
}

impl<B: MathBackend> ControlBus<'_, B> {
    /// Always-inlined control-boundary update for `#[target_feature]` loops (`0-ULP` parity).
    ///
    /// When `!self.is_dirty`, static `CP1` and `GRA` Stages 1–3 are skipped (`0` static MACs).
    #[inline(always)]
    pub(crate) fn tick_control_boundary_inline(&mut self, sensory_env: Option<[f32; 4]>) {
        self.clamp_and_eval_static_if_dirty();
        advance_tempo_lock_boundary(self);

        let (q2_01, q2_23) = step_lfos_quad_bank(self);
        update_env_states(&mut self.env_states, sensory_env);

        eval_dispatch_into_ramp_targets(self, &q2_01, &q2_23);

        let alpha_chunk = micro_ramp_alpha_chunk(self.ctrl_stride);
        let total_chunks = (self.ctrl_stride >> 2).clamp(1, 64) as u8;
        self.alpha_ramp = alpha_chunk;
        self.ramp_bank
            .start_window_and_step_chunk0::<B>(alpha_chunk, total_chunks);
        self.current_stage_params
            .copy_from_slice(&self.ramp_bank.current[0..32]);
        self.prev_stage_targets
            .copy_from_slice(&self.ramp_bank.prev[0..32]);
        self.stage_ramp_deltas
            .copy_from_slice(&self.ramp_bank.delta[0..32]);
    }

    /// Always-inlined frame step for `#[target_feature]` loops (`0-ULP` parity, `0`-MAC idle).
    #[inline(always)]
    pub(crate) fn step_frame_inline(
        &mut self,
        sensory_env: Option<[f32; 4]>,
    ) -> Option<&[f32; super::STAGE_TARGET_SLOTS]> {
        if !self.should_tick() {
            self.ctrl_sub_counter = 0;
            return None;
        }
        if self.ctrl_sub_counter == 0 {
            self.tick_control_boundary_inline(sensory_env);
        } else if (self.ctrl_sub_counter & 3) == 0 {
            self.ramp_bank.advance_chunk::<B>();
            self.current_stage_params
                .copy_from_slice(&self.ramp_bank.current[0..32]);
        }
        self.ctrl_sub_counter += 1;
        if self.ctrl_sub_counter >= self.ctrl_stride {
            self.ctrl_sub_counter = 0;
        }
        if !self.should_tick() {
            self.ctrl_sub_counter = 0;
        }
        Some(&self.current_stage_params)
    }
}
