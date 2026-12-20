//! Deterministic `3 kHz` unified Arena 0 `ControlBus` (`AFARS`, `128` tier-sorted unaliased
//! physical targets + `8`-D `SO(8)`-closed `z_head`, `Quad-LFO` `Q0.192` + Log-`u8` inertia,
//! `16..64`-frame switch micro-ramps, `TSYN` `Q64`/`Q32` phase locking, and `0`-MAC idle execution;
//! `#![no_std]`, `!alloc`, `#![forbid(unsafe_code)]`, `ADR-0030`).

#![forbid(unsafe_code)]

pub mod dispatch;
pub mod inline_hot;
pub mod laws;
pub mod load;
pub mod state;
pub mod tick;

use zerocopy::byteorder::little_endian::U16;

use crate::bin::arena_wire::afars::{
    AFARS_FLAG_LOG_INERTIA, AFARS_FLAG_QUAD_LFO, AFARS_MAX_TARGETS, AFARS_Z_HEAD_DIM,
    AfarsTargetKind,
};
use crate::control::afars::eval_afars_static_into;
use crate::control::tempo::{
    CANONICAL_SUBDIV_HZ_PER_BPM_F64, TransportJumpPolicy, TsynValueBuffers,
    apply_tsyn_table_with_subdiv, beat_pos_to_mod12_q32, subdivision_phase_q32,
};
use crate::math::{
    DefaultMathBackend, LOG_INERTIA_ALPHA_3K_LUT, MathBackend, Q0_192Phase, Q32_SCALE_F64,
    clamp_finite_f32, exp2_signed_oct_f32, fp16_to_f32, hydrate_inertia_alpha_from_3k_f64,
    q32_phase_to_phasor, rcp_nr6_f64, round_f64,
};
use crate::types::{Tier, VmError};

use dispatch::{control_stride_for_rate, micro_ramp_alpha_chunk};
use inline_hot::eval_dispatch_into_ramp_targets;
pub use state::{
    AFARS_RAMP_OFF_TARGETS, AFARS_RAMP_OFF_Z_HEAD, AFARS_RAMP_VEC_LEN, AfarsRampBank, ControlBus,
    ControlBusBacking, ControlTsynBacking, HostTempoPhaseLock,
};
use tick::{compute_has_internal_modulators, eval_skewed_lfo_q2_quad};

/// Alias for the compile-time best [`ControlBus`] backend on the target ISA.
pub type DefaultControlBus<'a> = ControlBus<'a, DefaultMathBackend>;

impl<'a, B: MathBackend> ControlBus<'a, B> {
    /// Returns the number of active tier-sorted `AFARS` target slots (`0..=128`) for the active
    /// tier (`REQ-5.6` `0-ULP` prefix isolation).
    #[inline]
    #[must_use]
    pub fn active_target_count(&self) -> usize {
        if !self.afars.is_active() {
            return 0;
        }
        usize::from(self.afars.hdr.tier_target_end[self.tier.index()]).min(AFARS_MAX_TARGETS)
    }

    /// Returns raw packed `AfarsTargetId` entries active in the current tier.
    #[inline]
    #[must_use]
    pub fn active_target_ids(&self) -> &[U16] {
        &self.afars.target_ids[..self.active_target_count()]
    }

    /// Returns pre-decoded [`AfarsTargetKind`] descriptors active in the current tier.
    #[inline]
    #[must_use]
    pub fn decoded_targets(&self) -> &[Option<AfarsTargetKind>] {
        &self.afars_lookup.decoded_targets[..self.active_target_count()]
    }

    pub(crate) fn refresh_internal_modulators(&mut self) {
        let dyn_active = self
            .afars_lookup
            .has_dynamic_activity_for_tier(&self.afars, self.tier.index());
        self.has_internal_modulators = compute_has_internal_modulators(
            self.lfo_active_mask,
            &self.lfo_base_hz,
            dyn_active,
            self.tempo_lock.active,
        );
    }

    /// Synchronizes Quad-LFO / Log-`u8` configuration from the unified Arena 0 `AFARS` header
    /// without disturbing running `lfo_phases_q192` or `lfo_rate_delta_state` (`REQ-5.4`).
    pub(crate) fn sync_active_afars_lfo_config(&mut self) {
        let h = &self.afars.hdr;
        if (h.flags & AFARS_FLAG_LOG_INERTIA) != 0 {
            for j in 0..4 {
                self.lfo_alpha_up_3k[j] =
                    LOG_INERTIA_ALPHA_3K_LUT[usize::from(h.lfo_alpha_up_q8[j])];
                self.lfo_alpha_dn_3k[j] =
                    LOG_INERTIA_ALPHA_3K_LUT[usize::from(h.lfo_alpha_dn_q8[j])];
            }
        } else {
            self.lfo_alpha_up_3k = [0.5; 4];
            self.lfo_alpha_dn_3k = [0.25; 4];
        }
        if (h.flags & AFARS_FLAG_QUAD_LFO) != 0 {
            self.lfo_active_mask = h.lfo_active_mask & 0x0F;
            self.lfo_rate_oct_mask = h.lfo_rate_oct_mask & 0x0F;
            for k in 0..6 {
                self.w_lfo_fm_lt[k] =
                    clamp_finite_f32(fp16_to_f32(h.lfo_fm_lt_fp16[k].get()), -4.0, 4.0, 0.0);
            }
        } else if h.lfo_active_mask != 0 {
            self.lfo_active_mask = h.lfo_active_mask & 0x0F;
            self.lfo_rate_oct_mask = h.lfo_rate_oct_mask & 0x0F;
            self.w_lfo_fm_lt = [0.0; 6];
        } else {
            self.lfo_active_mask = 0x03;
            self.lfo_rate_oct_mask = 0;
            self.w_lfo_fm_lt = [0.0; 6];
        }
        self.hydrate_lfo_rates_and_alphas_cold();
    }

    pub(crate) fn hydrate_lfo_rates_and_alphas_cold(&mut self) {
        let fs = if self.host_sample_rate_hz.is_finite() && self.host_sample_rate_hz > 1.0 {
            f64::from(self.host_sample_rate_hz)
        } else {
            48_000.0
        };
        let stride = self.ctrl_stride.max(4);
        let inv_fs = rcp_nr6_f64(fs);
        let f_ctrl_hz = (fs * rcp_nr6_f64(f64::from(stride))) as f32;
        self.inv_fs_vm_q32 = Q32_SCALE_F64 * inv_fs;
        self.ctrl_dt_2pi_f64 = core::f64::consts::TAU * f64::from(stride) * inv_fs;

        for j in 0..4 {
            self.lfo_alpha_up_eff[j] =
                hydrate_inertia_alpha_from_3k_f64(self.lfo_alpha_up_3k[j], f_ctrl_hz);
            self.lfo_alpha_dn_eff[j] =
                hydrate_inertia_alpha_from_3k_f64(self.lfo_alpha_dn_3k[j], f_ctrl_hz);
        }

        let bpm_f64 = f64::from(self.tempo_lock.bpm);
        for j in 0..4 {
            if self.tempo_lock.active && (self.tempo_lock.lock_mask & (1 << j)) != 0 {
                let sub = usize::from(self.tempo_lock.subdiv_idx[j].min(11));
                let hz = bpm_f64 * CANONICAL_SUBDIV_HZ_PER_BPM_F64[sub];
                self.lfo_inc_vm_q32[j] = (hz * self.inv_fs_vm_q32 + 0.5) as u32;
            } else if (self.lfo_active_mask & (1 << j)) == 0 {
                self.lfo_inc_vm_q32[j] = 0;
            } else {
                let s = self.lfo_rate_delta_state[j];
                let f_curr = if (self.lfo_rate_oct_mask & (1 << j)) == 0 {
                    (self.lfo_base_hz[j] + s).clamp(0.0, 16.0)
                } else {
                    (self.lfo_base_hz[j] * exp2_signed_oct_f32(s.clamp(-4.0, 4.0))).clamp(0.0, 16.0)
                };
                self.lfo_inc_vm_q32[j] = if f_curr > 0.0 {
                    (f64::from(f_curr) * self.inv_fs_vm_q32 + 0.5) as u32
                } else {
                    0
                };
            }
        }
    }

    pub(crate) fn configure_sample_rate(&mut self, sample_rate_hz: f32) {
        self.host_sample_rate_hz = sample_rate_hz;
        let stride = control_stride_for_rate(sample_rate_hz);
        self.ctrl_stride = stride;
        let fs_u32 = (round_f64(f64::from(sample_rate_hz)) as i64).clamp(1, 768_000) as u32;
        self.tempo_lock.set_sample_rate(fs_u32);
        self.hydrate_lfo_rates_and_alphas_cold();
        self.refresh_internal_modulators();
        self.alpha_ramp = micro_ramp_alpha_chunk(stride);
    }

    /// Re-times an in-flight control window cleanly upon an admissible host sample-rate change
    /// (`44.1..384 kHz`, `ref[dsp.ctrl.op-m.rate-retime]`).
    pub fn retime_sample_rate(&mut self, new_sample_rate_hz: f32) {
        if !new_sample_rate_hz.is_finite() || new_sample_rate_hz <= 0.0 {
            return;
        }
        let k_old = self.ctrl_stride;
        let consumed = self.ctrl_sub_counter.min(k_old.saturating_sub(1));
        self.configure_sample_rate(new_sample_rate_hz);
        let k_new = self.ctrl_stride;
        let rem_new = round_f64(
            f64::from(k_old - consumed) * f64::from(k_new) * rcp_nr6_f64(f64::from(k_old)),
        ) as u32;
        let clamped_rem = rem_new.min(k_new);
        self.ctrl_sub_counter = k_new.saturating_sub(clamped_rem);
    }

    /// Updates active tier while preserving unified Arena 0 `AFARS` control state (`REQ-5.4`).
    #[inline]
    pub fn mark_dirty_for_tier_switch(&mut self, to_tier: Tier) {
        self.tier = to_tier;
        let active_n = self.active_target_count();
        self.ramp_bank.set_active_target_count(active_n);
        self.ramp_bank.unramped_psi_slots = self.afars_lookup.psi_slots;
        if active_n < AFARS_MAX_TARGETS {
            self.target_deltas[active_n..].fill(0.0);
            self.prev_target_deltas[active_n..].fill(0.0);
            self.current_targets[active_n..].fill(0.0);
            self.target_ramp_deltas[active_n..].fill(0.0);
            self.ramp_bank.target[active_n..AFARS_MAX_TARGETS].fill(0.0);
            self.ramp_bank.current[active_n..AFARS_MAX_TARGETS].fill(0.0);
            self.ramp_bank.prev[active_n..AFARS_MAX_TARGETS].fill(0.0);
            self.ramp_bank.delta[active_n..AFARS_MAX_TARGETS].fill(0.0);
        }
        self.sync_active_afars_lfo_config();
        self.refresh_internal_modulators();
        self.afars_cache.invalidate();
        self.is_dirty = true;
    }

    /// Resets dynamic modulators, LFO phases, and ramp bank, snapping controls to defaults at
    /// resting zero equilibrium (`ref[dsp.ctrl.modulators.dynamic]`).
    pub fn reset(&mut self) {
        let p = self.num_controls;
        for i in 0..p {
            self.backing.raw_values[i] = self.backing.descriptors[i].default_val;
        }
        self.lfo_phases_q192 = [Q0_192Phase::ZERO; 4];
        self.lfo_phasors = [[1.0, 0.0]; 4];
        self.lfo_phase_q32 = [0; 4];
        self.lfo_rate_delta_state = [0.0; 4];
        self.lfo_skew = self.lfo_skew_base;
        self.env_states = [0.0; 4];
        self.prev_switch_opts = [0; 16];
        self.switch_toggled_pending = false;
        self.tempo_lock.active = false;
        self.tempo_lock.lock_mask = 0;
        self.tempo_lock.beat_mod12 = 0;
        self.tempo_lock.within_beat_q32 = 0;
        self.tempo_lock.locked_phase_q32 = [0; 4];
        self.tempo_lock.target_phase_q32 = [0; 4];
        self.hydrate_lfo_rates_and_alphas_cold();
        self.afars_cache.reset();
        self.ctrl_sub_counter = 0;
        self.is_dirty = true;

        self.clamp_and_eval_static_if_dirty();
        self.switch_toggled_pending = false;
        let (q2_01, q2_23) =
            eval_skewed_lfo_q2_quad(&self.lfo_phasors, &self.lfo_skew, self.lfo_active_mask);
        eval_dispatch_into_ramp_targets(self, &q2_01, &q2_23);
        self.ramp_bank.snap_to_target();
        self.current_targets
            .copy_from_slice(&self.ramp_bank.current[..AFARS_MAX_TARGETS]);
        self.prev_target_deltas = self.current_targets;
        self.target_ramp_deltas = [0.0; AFARS_MAX_TARGETS];
    }

    /// Updates physical control `ctrl_idx` and marks the bus dirty for the next `K_ctrl` boundary.
    pub fn set_control_physical(&mut self, ctrl_idx: usize, val: f32) -> Result<(), VmError> {
        if ctrl_idx >= self.num_controls {
            return Err(VmError::InvalidControlDescriptor);
        }
        self.backing.raw_values[ctrl_idx] = val;
        self.afars_cache.invalidate();
        self.is_dirty = true;
        Ok(())
    }

    /// Updates a batch of `(ctrl_idx, physical_value)` pairs atomically before marking dirty.
    pub fn set_controls_batch(&mut self, updates: &[(usize, f32)]) -> Result<(), VmError> {
        for &(ctrl_idx, _) in updates {
            if ctrl_idx >= self.num_controls {
                return Err(VmError::InvalidControlDescriptor);
            }
        }
        for &(ctrl_idx, val) in updates {
            self.backing.raw_values[ctrl_idx] = val;
        }
        if !updates.is_empty() {
            self.afars_cache.invalidate();
            self.is_dirty = true;
        }
        Ok(())
    }

    /// Applies matching `"TSYN"` table rows at `bpm`, marking the bus dirty when controls change.
    pub fn apply_tempo_bpm(&mut self, bpm: f32) -> usize {
        self.apply_tempo_bpm_with_subdiv(bpm, None)
    }

    /// Applies matching `"TSYN"` table rows at `bpm` with an optional canonical `subdivision_override`.
    pub fn apply_tempo_bpm_with_subdiv(
        &mut self,
        bpm: f32,
        subdivision_override: Option<u8>,
    ) -> usize {
        self.apply_tempo_bpm_with_subdivs(bpm, [subdivision_override, None, None, None])
    }

    /// Applies matching `"TSYN"` table rows at `bpm` with per-oscillator polyrhythmic subdivisions.
    pub fn apply_tempo_bpm_with_subdivs(&mut self, bpm: f32, subdivs: [Option<u8>; 4]) -> usize {
        self.tempo_lock.bpm = clamp_finite_f32(bpm, 20.0, 400.0, 120.0);
        let mut any_sub = false;
        for (slot, maybe_sub) in self.tempo_lock.subdiv_idx.iter_mut().zip(subdivs.iter()) {
            if let Some(sub) = maybe_sub {
                *slot = (*sub).min(11);
                any_sub = true;
            }
        }
        let n_tsyn = self.tsyn_count;
        if n_tsyn == 0 {
            if any_sub {
                self.afars_cache.invalidate();
                self.is_dirty = true;
            }
            return 0;
        }
        let p = self.num_controls;
        let entries = &self.backing.tsyn_entries.as_slice()[..n_tsyn];
        let mut out_bufs = TsynValueBuffers {
            raw_values: &mut self.backing.raw_values[..p],
            clamped_values: &mut self.backing.clamped_values[..p],
            normalized_values: &mut self.backing.normalized_values[..p],
        };
        let updated = apply_tsyn_table_with_subdiv(
            entries,
            &self.backing.descriptors[..p],
            &self.backing.active_switch_options[..p],
            bpm,
            subdivs[0],
            &mut out_bufs,
        );
        if updated > 0 || any_sub {
            self.afars_cache.invalidate();
            self.is_dirty = true;
        }
        updated
    }

    /// Synchronizes live `TSYN` `Q64`/`Q32` phase locking on LFO `0`.
    pub fn sync_transport_beat_phase(
        &mut self,
        beat_pos: f64,
        bpm: f32,
        subdivision_override: Option<u8>,
        phase_offset_q32: u32,
        jump_policy: TransportJumpPolicy,
    ) -> u32 {
        let mask = self.tempo_lock.lock_mask | 0x01;
        let mut offsets = self.tempo_lock.phase_offset_q32;
        offsets[0] = phase_offset_q32;
        let locked = self.sync_transport_beat_phases_poly(
            beat_pos,
            bpm,
            [subdivision_override, None, None, None],
            mask,
            offsets,
            jump_policy,
        );
        locked[0]
    }

    /// Synchronizes live polyrhythmic `TSYN` `Q64`/`Q32` phase locking across up to `4` oscillators.
    pub fn sync_transport_beat_phases_poly(
        &mut self,
        beat_pos: f64,
        bpm: f32,
        subdivs: [Option<u8>; 4],
        lock_mask: u8,
        phase_offsets_q32: [u32; 4],
        jump_policy: TransportJumpPolicy,
    ) -> [u32; 4] {
        self.tempo_lock.pulse_counter = self.tempo_lock.pulse_counter.wrapping_add(1);
        let pulse_ts = self.tempo_lock.pulse_counter;
        let _ = self.tempo_lock.clock_tracker.pulse(pulse_ts);

        let (beat_mod12, within_beat_q32) = beat_pos_to_mod12_q32(beat_pos);
        let clamped_mask = lock_mask & 0x0F;
        self.tempo_lock.active = clamped_mask != 0;
        self.tempo_lock.lock_mask = clamped_mask;
        self.tempo_lock.beat_mod12 = beat_mod12;
        self.tempo_lock.within_beat_q32 = within_beat_q32;
        self.tempo_lock.jump_policy = jump_policy;

        let clamped_bpm = clamp_finite_f32(bpm, 20.0, 400.0, 120.0);
        let inv_fs_q32 = self.inv_fs_vm_q32;
        for j in 0..4 {
            if (clamped_mask & (1 << j)) == 0 {
                continue;
            }
            let subdiv_idx = subdivs[j].map_or(self.tempo_lock.subdiv_idx[j], |s| s.min(11));
            let phase_off = phase_offsets_q32[j];
            let target_q32 =
                subdivision_phase_q32(beat_mod12, within_beat_q32, subdiv_idx, phase_off);
            self.tempo_lock.subdiv_idx[j] = subdiv_idx;
            self.tempo_lock.phase_offset_q32[j] = phase_off;
            self.tempo_lock.target_phase_q32[j] = target_q32;
            self.tempo_lock.locked_phase_q32[j] = match jump_policy {
                TransportJumpPolicy::ImmediatePhaseLock => target_q32,
                TransportJumpPolicy::SmoothRelock => crate::control::tempo::smooth_relock_q32_tick(
                    self.tempo_lock.locked_phase_q32[j],
                    0,
                    target_q32,
                    self.tempo_lock.max_relock_corr_q32,
                ),
            };
            let locked_q32 = self.tempo_lock.locked_phase_q32[j];
            let (c, s) = q32_phase_to_phasor(locked_q32);
            self.lfo_phasors[j] = [c, s];
            self.lfo_phases_q192[j] = Q0_192Phase {
                words: [0, 0, u64::from(locked_q32) << 32],
            };
            self.lfo_phase_q32[j] = locked_q32;
            let hz =
                f64::from(clamped_bpm) * CANONICAL_SUBDIV_HZ_PER_BPM_F64[usize::from(subdiv_idx)];
            self.lfo_inc_vm_q32[j] = (hz * inv_fs_q32 + 0.5) as u32;
        }

        let _ = self.apply_tempo_bpm_with_subdivs(bpm, subdivs);
        self.refresh_internal_modulators();
        self.is_dirty = true;
        self.tempo_lock.locked_phase_q32
    }

    /// Returns the active micro-ramped `8`-D readout head coordinates (`z_head[0..8]`).
    #[inline]
    #[must_use]
    pub fn z_head_full(&self) -> [f32; AFARS_Z_HEAD_DIM] {
        self.ramp_bank.current_z_head()
    }

    /// Returns read-only view of the live `HostTempoPhaseLock` state.
    #[inline]
    #[must_use]
    pub const fn tempo_lock(&self) -> &HostTempoPhaseLock {
        &self.tempo_lock
    }

    /// Returns target boundary `AFARS` target deltas (`0..128`).
    #[inline]
    #[must_use]
    pub const fn target_deltas(&self) -> &[f32; AFARS_MAX_TARGETS] {
        &self.target_deltas
    }

    /// Returns active micro-ramped `AFARS` target deltas (`0..128`).
    #[inline]
    #[must_use]
    pub const fn current_targets(&self) -> &[f32; AFARS_MAX_TARGETS] {
        &self.current_targets
    }

    /// Returns `true` iff any control update, active micro-ramp, or internal modulator requires stepping.
    #[inline]
    #[must_use]
    pub const fn should_tick(&self) -> bool {
        self.is_dirty || self.ramp_bank.chunks_remaining > 0 || self.has_internal_modulators
    }

    /// Executes 3-Phase Clamping + static `AFARS` Levels 1–3 strictly when dirty
    /// (`0` static MACs when `!self.is_dirty`).
    pub fn clamp_and_eval_static_if_dirty(&mut self) {
        if !self.is_dirty {
            return;
        }
        let p = self.num_controls.min(16);
        let mut u_norm = [0.0_f32; 16];
        let mut sw_opts = [0_u8; 16];
        if p > 0 {
            crate::control::ControlClampDescriptor::clamp_and_normalize_all(
                &self.backing.descriptors[..p],
                p,
                &self.backing.raw_values[..p],
                &mut self.backing.clamped_values[..p],
                &mut self.backing.normalized_values[..p],
                &mut self.backing.active_switch_options[..p],
            );
            for i in 0..p {
                u_norm[i] = self.backing.normalized_values[i];
                let opt = self.backing.active_switch_options[i];
                sw_opts[i] = opt;
                if self.backing.descriptors[i].ctrl_kind == 1 && opt != self.prev_switch_opts[i] {
                    self.switch_toggled_pending = true;
                    self.prev_switch_opts[i] = opt;
                }
            }
        }
        if self.afars.is_active() {
            eval_afars_static_into::<B>(
                &self.afars,
                &self.afars_lookup,
                self.tier.index(),
                &sw_opts,
                &u_norm,
                &mut self.afars_cache,
            );
            for j in 0..4 {
                self.lfo_skew[j] = clamp_finite_f32(
                    self.lfo_skew_base[j] + self.afars_cache.lfo_skew_delta[j],
                    -1.0,
                    1.0,
                    0.0,
                );
            }
        } else {
            self.afars_cache.reset();
            self.lfo_skew = self.lfo_skew_base;
        }
        self.is_dirty = false;
    }

    /// Clamps and evaluates static dispatch with current modulator state and snaps all micro-ramp
    /// targets immediately (used after initialization/reset/reload).
    pub fn eval_static_and_snap_if_dirty(&mut self) {
        self.clamp_and_eval_static_if_dirty();
        self.switch_toggled_pending = false;
        let (q2_01, q2_23) =
            eval_skewed_lfo_q2_quad(&self.lfo_phasors, &self.lfo_skew, self.lfo_active_mask);
        eval_dispatch_into_ramp_targets(self, &q2_01, &q2_23);
        self.ramp_bank.snap_to_target();
        self.current_targets
            .copy_from_slice(&self.ramp_bank.current[..AFARS_MAX_TARGETS]);
        self.prev_target_deltas = self.current_targets;
        self.target_ramp_deltas = [0.0; AFARS_MAX_TARGETS];
    }

    /// Executes one full `K_ctrl` control-boundary update (for tests & explicit boundary calls).
    #[inline(never)]
    pub fn tick_control_boundary(&mut self, sensory_env: Option<[f32; 4]>) {
        self.tick_control_boundary_inline(sensory_env);
    }

    /// Advances one host sample frame (`0`-MAC fast exit when idle; `4`-frame micro-ramp stepping).
    #[inline(never)]
    pub fn step_frame(
        &mut self,
        sensory_env: Option<[f32; 4]>,
    ) -> Option<&[f32; AFARS_MAX_TARGETS]> {
        self.step_frame_inline(sensory_env)
    }
}

/// Concrete `#[inline(never)]` real-time disassembly audit root for one `3 kHz` control boundary
/// (`ref[sdk.rust.realtime-disassembly-audit]`).
#[inline(never)]
pub fn step_control_tick_3khz_default(
    bus: &mut DefaultControlBus<'_>,
    sensory_env: Option<[f32; 4]>,
) {
    bus.tick_control_boundary(sensory_env);
}

/// Concrete `#[inline(never)]` real-time disassembly audit root for per-frame control stepping
/// (`ref[sdk.rust.realtime-disassembly-audit]`).
#[inline(never)]
pub fn step_control_frame_default<'a>(
    bus: &'a mut DefaultControlBus<'_>,
    sensory_env: Option<[f32; 4]>,
) -> Option<&'a [f32; AFARS_MAX_TARGETS]> {
    bus.step_frame(sensory_env)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bin::{
        ARENA0_LITE_BYTES, AfarsTargetId, ControlBusAfarsV5Wire, DnamBinBuildInput, DnamBinView,
        OpTQuadParam, StripLParam, encode_dnam_bin_into,
    };
    use crate::control::ControlClampDescriptor;
    use crate::math::{ScalarBackend, f32_to_fp16};

    #[test]
    fn test_afars_zero_mac_idle_switch_micro_ramp_and_tsyn_q64_q32_lock() {
        let mut a0 = DnamBinBuildInput::default_arena0_lite();
        let desc_knob =
            ControlClampDescriptor::range(-1.0, 1.0, 0.0, 3, [0.0, -0.5, 0.5]).to_wire();
        let desc_sw = ControlClampDescriptor::switch(2, 0b11, 0).to_wire();
        let controls = [desc_knob, desc_sw];

        let mut afars = ControlBusAfarsV5Wire::active_empty();
        afars.hdr.switch_ctrl_mask = U16::new(1 << 1);
        afars.hdr.default_switch_opts[1] = 0;
        afars.hdr.switch_ramp_frames = 32; // 8 microchunks at 48 kHz!
        afars.hdr.num_targets = 4;
        afars.target_ids[0] = U16::new(
            AfarsTargetId::encode(AfarsTargetKind::StripL {
                strip: 0,
                stage: 0,
                lane: 0,
                param: StripLParam::Log2Fc,
            })
            .unwrap()
            .0,
        );
        afars.target_ids[1] = U16::new(
            AfarsTargetId::encode(AfarsTargetKind::StripLog2Gain { strip: 0 })
                .unwrap()
                .0,
        );
        afars.target_ids[2] = U16::new(
            AfarsTargetId::encode(AfarsTargetKind::OpTQuad {
                quad: 0,
                param: OpTQuadParam::DelayOct,
            })
            .unwrap()
            .0,
        );
        afars.target_ids[3] = U16::new(
            AfarsTargetId::encode(AfarsTargetKind::Slot31 { ch: 0 })
                .unwrap()
                .0,
        );
        afars.recompute_tier_target_ends().unwrap();

        afars.hdr.num_sw_rows = 1;
        afars.sw_rows[0].match_mask = U16::new(1 << 1);
        afars.sw_rows[0].match_opts[1] = 1;
        afars.sw_rows[0].deltas_fp16[0] = U16::new(f32_to_fp16(0.8));

        afars.hdr.num_curves_1d = 1;
        afars.hdr.num_terms_1d = 3;
        afars.curves_1d[0] = ControlBusAfarsV5Wire::build_curve_1d_header(
            0,
            &[-1.0, 0.0, 1.0],
            1,
            &[1.0, 1.0],
            None,
            0,
            3,
        )
        .unwrap();
        for (idx, (slot, y_hi)) in [(1_u8, 0.5_f32), (2_u8, -0.6_f32), (3_u8, 0.4_f32)]
            .into_iter()
            .enumerate()
        {
            afars.terms_1d[idx].target_slot = slot;
            afars.terms_1d[idx].curve_idx = 0;
            afars.terms_1d[idx].y_knots_fp16[2] = U16::new(f32_to_fp16(y_hi));
        }
        a0.control_bus = afars;

        let input = DnamBinBuildInput {
            reference_sample_rate_hz: 48_000,
            header_flags: 0,
            ext_ring_pow2_frames: 0,
            ext_ring_lines: 0,
            ext_ring_format: 0,
            declared_max_delay_48k: 4_096,
            dc_blocker_pole_5hz: crate::math::TANK_DC_BLOCKER_48K_F32,
            tail_time_ms: 0.0,
            switch_xfade_samples: 0,
            content_hash_prefix: [0; 8],
            controls: &controls,
            tsyn: &[],
            arena0: &a0,
            arena1: None,
            arena2: None,
            arena3: None,
        };
        let mut bin = [0_u8; 128 + 256 + ARENA0_LITE_BYTES];
        let len = encode_dnam_bin_into(&input, &mut bin).unwrap();
        let view = DnamBinView::parse(&bin[..len]).unwrap();

        let mut descs = [ControlClampDescriptor::empty(); 2];
        let (mut raw, mut clamped, mut norm, mut sw) = ([0.0; 2], [0.0; 2], [0.0; 2], [0_u8; 2]);
        let backing = ControlBusBacking::from_slices(
            &mut descs,
            &mut raw,
            &mut clamped,
            &mut norm,
            &mut sw,
            &[],
        )
        .unwrap();
        let mut bus =
            ControlBus::<ScalarBackend>::from_dnam_bin(&view, Tier::Lite, 48_000.0, backing)
                .unwrap();
        assert_eq!(bus.ctrl_stride, 16);
        assert!(!bus.should_tick());
        assert!(bus.step_frame(None).is_none());

        // Move knob -> ticks 4 chunks (finishes chunk 3 at frame 12), then returns to 0-MAC idle.
        bus.set_control_physical(0, 1.0).unwrap();
        assert!(bus.should_tick());
        for frame in 0..=12 {
            assert!(bus.step_frame(None).is_some(), "frame {frame} should step");
        }
        assert!(!bus.should_tick());
        assert_eq!(bus.ctrl_sub_counter, 0);
        assert!(bus.step_frame(None).is_none());
        assert!((bus.current_targets()[1] - 0.5).abs() < 1e-3);
        assert!((bus.current_targets()[2] + 0.6).abs() < 1e-3);
        assert!((bus.current_targets()[3] - 0.4).abs() < 1e-3);

        // Toggle switch -> spans `switch_ramp_frames = 32` (`8` microchunks across 2 boundaries).
        bus.set_control_physical(1, 1.0).unwrap();
        let _ = bus.step_frame(None).unwrap();
        assert_eq!(bus.ramp_bank.chunks_remaining, 7);
        assert!((bus.current_targets()[0] - 0.1).abs() < 1e-2);
        for _ in 1..28 {
            assert!(bus.step_frame(None).is_some());
        }
        // Frame 28 finishes chunk 7 -> snaps cleanly to 0.8 and returns to 0-MAC idle.
        assert!(bus.step_frame(None).is_some());
        assert!((bus.current_targets()[0] - 0.8).abs() < 1e-3);
        assert!(!bus.should_tick());

        // Engage host beat phase lock -> wakes bus deterministically and locks phase to Q0.32.
        let locked = bus.sync_transport_beat_phase(
            0.5,
            120.0,
            Some(4),
            0,
            TransportJumpPolicy::ImmediatePhaseLock,
        );
        assert_eq!(locked, 0x8000_0000);
        assert!(bus.should_tick());
        assert!(bus.step_frame(None).is_some());
    }
}
