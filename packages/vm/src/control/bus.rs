//! Deterministic `3 kHz` `ControlBus v4 (GRA)` state machine, `TSYN` `Q64`/`Q32` phase locking,
//! `4`-frame micro-ramp bank, and `0`-MAC idle execution (`#![no_std]`, `!alloc`,
//! `#![forbid(unsafe_code)]`, deterministic `GRA`, zero `CEXT`).

#![forbid(unsafe_code)]

pub mod dispatch;
pub mod inline_hot;
pub mod laws;
pub mod load;
pub mod state;
pub mod tick;

use crate::control::gra::eval_gra_static_stages;
use crate::control::tempo::{
    CANONICAL_SUBDIV_HZ_PER_BPM_F64, TransportJumpPolicy, TsynValueBuffers,
    apply_tsyn_table_with_subdiv, beat_pos_to_mod12_q32, subdivision_phase_q32,
};
use crate::math::{
    DefaultMathBackend, IEEE754_F32_ABS_MASK, MAX_ROTOR_ANGLE_F32_BITS, MathBackend, Q0_192Phase,
    Q32_SCALE_F64, clamp_finite_f32, exp2_signed_oct_f32, hydrate_inertia_alpha_from_3k_f64,
    q32_phase_to_phasor, rcp_nr6_f64, round_f64,
};
use crate::types::{Tier, VmError};

use dispatch::{
    STAGE_TARGET_SLOTS, control_stride_for_rate, control_tick_ratio, micro_ramp_alpha_chunk,
};
use inline_hot::eval_dispatch_into_ramp_targets;
pub(crate) use load::required_cp1_contributors;
pub use state::{
    ControlBus, ControlBusBacking, ControlTsynBacking, GraRampBank, HostTempoPhaseLock,
};
use tick::{
    StaticEvalInputs, StaticEvalOutputs, compute_has_internal_modulators_quad, eval_skewed_lfo_q2,
    eval_skewed_lfo_q2_quad, evaluate_static_cp1_latents, fill_unrotated_xi_basis,
};

/// Alias for the compile-time best [`ControlBus`] backend on the target ISA.
pub type DefaultControlBus<'a> = ControlBus<'a, DefaultMathBackend>;

#[inline]
pub(crate) fn any_gra_dyn_weights<
    const D_CAP: usize,
    const H_CAP: usize,
    const M_CAP: usize,
    const R_CAP: usize,
>(
    w: &crate::control::gra::GraWeights<D_CAP, H_CAP, M_CAP, R_CAP>,
) -> bool {
    if !w.active {
        return false;
    }
    let dg = &w.dyn_gate;
    let quad_ext = dg.quad_lfo_active
        && (dg.w_lfo_base_ext.iter().any(|&v| v != 0.0)
            || dg
                .w_knob_lfo_ext
                .iter()
                .any(|r| r.iter().any(|&v| v != 0.0))
            || dg
                .lfo_rate_knobs_ext
                .iter()
                .any(|r| r.iter().any(|&v| v != 0.0))
            || dg.lfo_fm_lt.iter().any(|&v| v != 0.0)
            || dg
                .dyn_to_out_lfo_ext
                .iter()
                .any(|r| r.iter().any(|&v| v != 0.0)));
    quad_ext
        || dg.w_lfo_base.iter().any(|&v| v != 0.0)
        || dg.w_env_base.iter().any(|&v| v != 0.0)
        || dg.w_knob_lfo.iter().any(|r| r.iter().any(|&v| v != 0.0))
        || dg.w_knob_env.iter().any(|r| r.iter().any(|&v| v != 0.0))
        || dg.lfo_rate_knob.iter().any(|&v| v != 0.0)
        || dg.dyn_to_out.iter().any(|r| r.iter().any(|&v| v != 0.0))
}

impl<'a, B: MathBackend> ControlBus<'a, B> {
    pub(crate) fn refresh_internal_modulators(&mut self) {
        let gra_dyn_active = any_gra_dyn_weights(&self.gra_base)
            || (self.gra_has_ultra && any_gra_dyn_weights(&self.gra_ultra));
        self.has_internal_modulators = compute_has_internal_modulators_quad(
            self.quad_lfo_mode,
            self.lfo_active_mask,
            &self.lfo_base_hz,
            &self.lfo_dphi_host_bits,
            &self.w_ctrl,
            gra_dyn_active,
            self.tempo_lock.active,
        );
    }

    /// Synchronizes Quad-LFO / Log-`u8` configuration from the currently active `GRA` profile
    /// without disturbing running `lfo_phases_q192` or `lfo_rate_delta_state` (`REQ-5.4`).
    pub(crate) fn sync_active_gra_lfo_config(&mut self) {
        let use_ultra =
            matches!(self.tier, Tier::Ultra) && self.gra_has_ultra && self.gra_ultra.active;
        let (quad_active, ext_dphi, ext_skew, up_3k, dn_3k, active_mask, oct_mask, fm_lt) =
            if use_ultra {
                let dg = &self.gra_ultra.dyn_gate;
                (
                    dg.quad_lfo_active,
                    dg.lfo_dphi_train_ext,
                    dg.lfo_skew_ext,
                    dg.lfo_alpha_up_3k,
                    dg.lfo_alpha_dn_3k,
                    dg.lfo_active_mask,
                    dg.lfo_rate_oct_mask,
                    dg.lfo_fm_lt,
                )
            } else if self.gra_base.active {
                let dg = &self.gra_base.dyn_gate;
                (
                    dg.quad_lfo_active,
                    dg.lfo_dphi_train_ext,
                    dg.lfo_skew_ext,
                    dg.lfo_alpha_up_3k,
                    dg.lfo_alpha_dn_3k,
                    dg.lfo_active_mask,
                    dg.lfo_rate_oct_mask,
                    dg.lfo_fm_lt,
                )
            } else {
                (
                    false, [0.0; 2], [0.0; 2], [0.5; 4], [0.25; 4], 0x03, 0, [0.0; 6],
                )
            };

        self.quad_lfo_mode = quad_active;
        self.lfo_alpha_up_3k = up_3k;
        self.lfo_alpha_dn_3k = dn_3k;
        if quad_active {
            self.lfo_skew[2] = ext_skew[0];
            self.lfo_skew[3] = ext_skew[1];
            self.lfo_active_mask = active_mask & 0x0F;
            self.lfo_rate_oct_mask = oct_mask & 0x0F;
            self.w_lfo_fm_lt = fm_lt;

            let fs_ref = if self.ref_sample_rate_hz.is_finite() && self.ref_sample_rate_hz > 1.0 {
                f64::from(self.ref_sample_rate_hz)
            } else {
                48_000.0
            };
            let k_ref = f64::from(control_stride_for_rate(fs_ref as f32));
            let rad_to_hz = fs_ref * rcp_nr6_f64(core::f64::consts::TAU * k_ref);
            let trains = [
                self.lfo_dphi_train[0],
                self.lfo_dphi_train[1],
                ext_dphi[0],
                ext_dphi[1],
            ];
            for j in 0..4 {
                self.lfo_base_hz[j] = if trains[j].is_finite() && trains[j] > 0.0 {
                    (f64::from(trains[j]) * rad_to_hz).clamp(0.0, 16.0) as f32
                } else {
                    0.0
                };
            }
        } else {
            self.lfo_skew[2] = 0.0;
            self.lfo_skew[3] = 0.0;
            self.lfo_active_mask = 0x03;
            self.lfo_rate_oct_mask = 0;
            self.w_lfo_fm_lt = [0.0; 6];
            self.lfo_base_hz = [0.0; 4];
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

        let dphi_to_q32 = Q32_SCALE_F64 * rcp_nr6_f64(core::f64::consts::TAU * f64::from(stride));
        for j in 0..2 {
            let dphi = f32::from_bits(self.lfo_dphi_host_bits[j]);
            let q = round_f64(f64::from(dphi) * dphi_to_q32) as i64;
            self.legacy_lfo_inc_vm_q32[j] = (q as i32) as u32;
        }

        let bpm_f64 = f64::from(self.tempo_lock.bpm);
        for j in 0..4 {
            if self.tempo_lock.active && (self.tempo_lock.lock_mask & (1 << j)) != 0 {
                let sub = usize::from(self.tempo_lock.subdiv_idx[j].min(11));
                let hz = bpm_f64 * CANONICAL_SUBDIV_HZ_PER_BPM_F64[sub];
                self.lfo_inc_vm_q32[j] = (hz * self.inv_fs_vm_q32 + 0.5) as u32;
            } else if self.quad_lfo_mode {
                if (self.lfo_active_mask & (1 << j)) == 0 {
                    self.lfo_inc_vm_q32[j] = 0;
                } else {
                    let s = self.lfo_rate_delta_state[j];
                    let f_curr = if (self.lfo_rate_oct_mask & (1 << j)) == 0 {
                        (self.lfo_base_hz[j] + s).clamp(0.0, 16.0)
                    } else {
                        (self.lfo_base_hz[j] * exp2_signed_oct_f32(s.clamp(-4.0, 4.0)))
                            .clamp(0.0, 16.0)
                    };
                    self.lfo_inc_vm_q32[j] = if f_curr > 0.0 {
                        (f64::from(f_curr) * self.inv_fs_vm_q32 + 0.5) as u32
                    } else {
                        0
                    };
                }
            } else if j < 2 {
                self.lfo_inc_vm_q32[j] = self.legacy_lfo_inc_vm_q32[j];
            } else {
                self.lfo_inc_vm_q32[j] = 0;
            }
        }
    }

    pub(crate) fn configure_sample_rate(&mut self, sample_rate_hz: f32) {
        self.host_sample_rate_hz = sample_rate_hz;
        let stride = control_stride_for_rate(sample_rate_hz);
        self.ctrl_stride = stride;
        let fs_u32 = (round_f64(f64::from(sample_rate_hz)) as i64).clamp(1, 768_000) as u32;
        self.tempo_lock.set_sample_rate(fs_u32);

        let rho_ctrl = control_tick_ratio(sample_rate_hz, self.ref_sample_rate_hz);
        for i in 0..2 {
            let train = self.lfo_dphi_train[i];
            if (train.to_bits() & IEEE754_F32_ABS_MASK) == 0 {
                self.lfo_dphi_host_bits[i] = 0;
            } else {
                let scaled = (f64::from(train) * rho_ctrl) as f32;
                let max_ang = f32::from_bits(MAX_ROTOR_ANGLE_F32_BITS);
                self.lfo_dphi_host_bits[i] = scaled.clamp(-max_ang, max_ang).to_bits();
            }
        }
        self.hydrate_lfo_rates_and_alphas_cold();
        self.refresh_internal_modulators();
        self.alpha_ramp = micro_ramp_alpha_chunk(stride);
    }

    /// Re-times an in-flight control window cleanly upon an admissible host sample-rate change
    /// (`ref[dsp.ctrl.op-m.rate-retime]`).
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

    /// Invalidates static `GRA` cache upon external control or tier changes.
    #[inline]
    pub fn mark_dirty_for_tier_switch(&mut self, to_tier: Tier) {
        self.tier = to_tier;
        self.sync_active_gra_lfo_config();
        self.refresh_internal_modulators();
        self.gra_cache.invalidate();
        self.is_dirty = true;
    }

    /// Resets dynamic modulators, LFO phases, ramp bank, and exact accumulators, snapping
    /// controls to defaults at resting zero equilibrium (`ref[dsp.ctrl.modulators.dynamic]`).
    pub fn reset(&mut self) {
        let p = self.num_controls;
        for i in 0..p {
            self.backing.raw_values[i] = self.backing.descriptors[i].default_val;
        }
        for acc in &mut self.exact_fm_base {
            acc.reset();
        }
        for acc in &mut self.exact_fm_ultra {
            acc.reset();
        }
        self.lfo_phases_q192 = [Q0_192Phase::ZERO; 4];
        self.lfo_phasors = [[1.0, 0.0]; 4];
        self.lfo_phase_q32 = [0; 4];
        self.gra_lfo_rate_state = 0.0;
        self.lfo_rate_delta_state = [0.0; 4];
        self.env_states = [0.0; 4];
        self.tempo_lock.active = false;
        self.tempo_lock.lock_mask = 0;
        self.tempo_lock.beat_mod12 = 0;
        self.tempo_lock.within_beat_q32 = 0;
        self.tempo_lock.locked_phase_q32 = [0; 4];
        self.tempo_lock.target_phase_q32 = [0; 4];
        self.hydrate_lfo_rates_and_alphas_cold();
        self.gra_cache.invalidate();
        self.ctrl_sub_counter = 0;
        self.is_dirty = true;

        self.clamp_and_eval_static_if_dirty();
        let (q2_01, q2_23) = if self.quad_lfo_mode {
            eval_skewed_lfo_q2_quad(&self.lfo_phasors, &self.lfo_skew, self.lfo_active_mask)
        } else {
            (
                eval_skewed_lfo_q2(
                    &[self.lfo_phasors[0], self.lfo_phasors[1]],
                    &[self.lfo_skew[0], self.lfo_skew[1]],
                ),
                [0.0; 4],
            )
        };
        eval_dispatch_into_ramp_targets(self, &q2_01, &q2_23);
        self.ramp_bank.snap_to_target();
        self.current_stage_params
            .copy_from_slice(&self.ramp_bank.current[0..32]);
        self.prev_stage_targets = self.current_stage_params;
        self.stage_ramp_deltas = [0.0; STAGE_TARGET_SLOTS];
    }

    /// Updates physical control `ctrl_idx` and marks the bus dirty for the next `K_ctrl` boundary.
    pub fn set_control_physical(&mut self, ctrl_idx: usize, val: f32) -> Result<(), VmError> {
        if ctrl_idx >= self.num_controls {
            return Err(VmError::InvalidControlDescriptor);
        }
        self.backing.raw_values[ctrl_idx] = val;
        self.gra_cache.invalidate();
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
            self.gra_cache.invalidate();
            self.is_dirty = true;
        }
        Ok(())
    }

    /// Applies matching `"TSYN"` table rows at `bpm`, marking the bus dirty when controls change.
    pub fn apply_tempo_bpm(&mut self, bpm: f32) -> usize {
        self.apply_tempo_bpm_with_subdiv(bpm, None)
    }

    /// Applies matching `"TSYN"` table rows at `bpm` with an optional canonical `subdivision_override`
    /// (`0..=11`, `0 FDIV`, `ref[dsp.tempo.subdivisions]`).
    pub fn apply_tempo_bpm_with_subdiv(
        &mut self,
        bpm: f32,
        subdivision_override: Option<u8>,
    ) -> usize {
        self.apply_tempo_bpm_with_subdivs(bpm, [subdivision_override, None, None, None])
    }

    /// Applies matching `"TSYN"` table rows at `bpm` with per-oscillator polyrhythmic
    /// subdivision overrides (`subdivs[0..4]`, `0..=11`, `ref[dsp.tempo.polyrhythmic-lock]`).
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
                self.gra_cache.invalidate();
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
            self.gra_cache.invalidate();
            self.is_dirty = true;
        }
        updated
    }

    /// Synchronizes live `TSYN` `Q64`/`Q32` phase locking on LFO `0` from host beat position,
    /// tempo BPM, optional canonical subdivision (`0..=11`), phase offset, and jump policy
    /// (`ref[dsp.tempo.q64-q32-phase]`, `ref[dsp.tempo.transport-jump]`).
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

    /// Synchronizes live polyrhythmic `TSYN` `Q64`/`Q32` phase locking independently across up to
    /// `4` oscillators selected by `lock_mask` (`bits 0..4`, `ref[dsp.tempo.polyrhythmic-lock]`).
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

    /// Returns the target `8`-D stage sensitivity vector `z_stage[0..8]` at the current boundary
    /// (`[+0.0; 8]` at `StarCenter`).
    #[inline]
    #[must_use]
    pub const fn z_stage(&self) -> [f32; 8] {
        [
            self.ctrl_basis_4[0],
            self.ctrl_basis_4[1],
            self.ctrl_basis_4[2],
            self.ctrl_basis_4[3],
            self.z_stage_ultra[0],
            self.z_stage_ultra[1],
            self.z_stage_ultra[2],
            self.z_stage_ultra[3],
        ]
    }

    /// Returns the active `4`-frame micro-ramped `8`-D stage sensitivity vector `z_stage[0..8]`.
    #[inline]
    #[must_use]
    pub fn current_z_stage(&self) -> [f32; 8] {
        self.ramp_bank.current_z_stage()
    }

    /// Returns the active micro-ramped `8`-D readout head coordinates (`[0..4]` `SO(4)` rotated,
    /// `[4..8]` unrotated `GRA`).
    #[inline]
    #[must_use]
    pub fn z_head_full(&self) -> [f32; 8] {
        self.ramp_bank.current_z_head()
    }

    /// Returns active `slot 31 L/R` stereo differential quadrature AM linear gains.
    #[inline]
    #[must_use]
    pub fn slot31_lr_gains(&self) -> [f32; 2] {
        self.ramp_bank.current_slot31_lr_gains()
    }

    /// Returns active micro-ramped `6`-edge routing gate gains `g_edge_eff[0..6]`.
    #[inline]
    #[must_use]
    pub fn g_edge_eff(&self) -> [f32; 6] {
        self.ramp_bank.current_g_edge_eff()
    }

    /// Returns active micro-ramped `op_t_q[0..16]` per-quad `Op-T` modulation deltas.
    #[inline]
    #[must_use]
    pub fn op_t_q(&self) -> [f32; 16] {
        self.ramp_bank.current_op_t_q()
    }

    /// Returns the learned base `Op-T` tank dry mix (`[-2.0, 2.0]`).
    #[inline]
    #[must_use]
    pub const fn base_tank_dry_mix(&self) -> f32 {
        self.base_tank_dry_mix
    }

    /// Returns read-only view of the live `HostTempoPhaseLock` state.
    #[inline]
    #[must_use]
    pub const fn tempo_lock(&self) -> &HostTempoPhaseLock {
        &self.tempo_lock
    }

    /// Returns target boundary `stage_targets` (`0..32`).
    #[inline]
    #[must_use]
    pub const fn stage_targets(&self) -> &[f32; STAGE_TARGET_SLOTS] {
        &self.stage_targets
    }

    /// Returns current micro-ramped `stage_targets` (`0..32`).
    #[inline]
    #[must_use]
    pub const fn current_stage_params(&self) -> &[f32; STAGE_TARGET_SLOTS] {
        &self.current_stage_params
    }

    /// Returns `true` iff any control update, active micro-ramp, or internal modulator requires stepping.
    #[inline]
    #[must_use]
    pub const fn should_tick(&self) -> bool {
        self.is_dirty || self.ramp_bank.chunks_remaining > 0 || self.has_internal_modulators
    }

    /// Executes 3-Phase Clamping + `SO(4)` `CP1` + unrotated `GRA` Stages 1–3 only when dirty
    /// (`0` static MACs when `!self.is_dirty`).
    pub fn clamp_and_eval_static_if_dirty(&mut self) {
        if !self.is_dirty {
            return;
        }
        let p = self.num_controls;
        let is_ultra = self.tier == Tier::Ultra;
        let mut xi = [0.0_f32; 32];
        if p > 0 {
            crate::control::ControlClampDescriptor::clamp_and_normalize_all(
                &self.backing.descriptors[..p],
                p,
                &self.backing.raw_values[..p],
                &mut self.backing.clamped_values[..p],
                &mut self.backing.normalized_values[..p],
                &mut self.backing.active_switch_options[..p],
            );
            evaluate_static_cp1_latents(
                StaticEvalInputs {
                    descriptors: &self.backing.descriptors[..p],
                    norm_vals: &self.backing.normalized_values[..p],
                    active_switches: &self.backing.active_switch_options[..p],
                    contributors: &self.backing.contributors[..self.num_contributors],
                    distinct_controls: self.distinct_contributor_controls,
                    is_ultra,
                    trust_radius_mh: self.trust_radius_mh,
                    u_int_base: &self.u_int_base,
                    u_int_ultra: &self.u_int_ultra,
                },
                StaticEvalOutputs {
                    exact_fm_base: &mut self.exact_fm_base,
                    exact_fm_ultra: &mut self.exact_fm_ultra,
                    z_head: &mut self.z_head,
                    ctrl_basis_4: &mut self.ctrl_basis_4,
                    z_head_ultra: &mut self.z_head_ultra,
                    z_stage_ultra: &mut self.z_stage_ultra,
                },
            );
            let _ = fill_unrotated_xi_basis(
                &self.backing.descriptors[..p],
                &self.backing.normalized_values[..p],
                &self.backing.active_switch_options[..p],
                &mut xi,
            );
        } else {
            self.z_head = [0.0; 4];
            self.ctrl_basis_4 = [0.0; 4];
            self.z_head_ultra = [0.0; 4];
            self.z_stage_ultra = [0.0; 4];
        }
        let use_ultra_gra = is_ultra && self.gra_has_ultra && self.gra_ultra.active;
        if use_ultra_gra || self.gra_base.active {
            if use_ultra_gra {
                eval_gra_static_stages::<B, 16, 16, 16, 8>(
                    &self.gra_ultra,
                    &xi,
                    &mut self.gra_cache,
                );
            } else {
                eval_gra_static_stages::<B, 8, 8, 8, 4>(&self.gra_base, &xi, &mut self.gra_cache);
            }
        }
        self.is_dirty = false;
    }

    /// Clamps and evaluates static dispatch with `q3 = 0` and snaps all micro-ramp targets
    /// immediately (used after initialization/reset/reload).
    pub fn eval_static_and_snap_if_dirty(&mut self) {
        self.clamp_and_eval_static_if_dirty();
        let (q2_01, q2_23) = if self.quad_lfo_mode {
            eval_skewed_lfo_q2_quad(&self.lfo_phasors, &self.lfo_skew, self.lfo_active_mask)
        } else {
            (
                eval_skewed_lfo_q2(
                    &[self.lfo_phasors[0], self.lfo_phasors[1]],
                    &[self.lfo_skew[0], self.lfo_skew[1]],
                ),
                [0.0; 4],
            )
        };
        eval_dispatch_into_ramp_targets(self, &q2_01, &q2_23);
        self.ramp_bank.snap_to_target();
        self.current_stage_params
            .copy_from_slice(&self.ramp_bank.current[0..32]);
        self.prev_stage_targets = self.current_stage_params;
        self.stage_ramp_deltas = [0.0; STAGE_TARGET_SLOTS];
    }

    /// Executes one full `K_ctrl` control-boundary update (for tests & explicit boundary calls).
    #[inline(never)]
    pub fn tick_control_boundary(&mut self, sensory_env: Option<[f32; 4]>) {
        self.tick_control_boundary_inline(sensory_env);
    }

    /// Advances the control bus by one VM audio frame (`4`-frame aligned micro-ramp, `0`-MAC idle).
    #[inline(never)]
    pub fn step_frame(
        &mut self,
        sensory_env: Option<[f32; 4]>,
    ) -> Option<&[f32; STAGE_TARGET_SLOTS]> {
        self.step_frame_inline(sensory_env)
    }
}

/// Non-inlined default ISA wrapper for [`ControlBus::step_frame`] (`realtime_disassembly_audit`).
#[inline(never)]
pub fn step_control_frame_default(bus: &mut DefaultControlBus<'_>, sensory_env: Option<[f32; 4]>) {
    let _ = bus.step_frame(sensory_env);
}

/// Non-inlined default ISA wrapper for [`ControlBus::tick_control_boundary`].
#[inline(never)]
pub fn step_control_tick_3khz_default(
    bus: &mut DefaultControlBus<'_>,
    sensory_env: Option<[f32; 4]>,
) {
    bus.tick_control_boundary(sensory_env);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bin::{DnamBinBuildInput, DnamBinView, encode_dnam_bin_into};
    use crate::control::bus::load::wire_gra::encode_overflow_gra_stream_into;
    use crate::control::gra::{GraBaseWeights, GraTierProfile};
    use crate::control::{ControlClampDescriptor, Cp1ContributorSlot};
    use crate::math::ScalarBackend;

    #[test]
    fn test_gra_zero_mac_idle_tsyn_q64_q32_lock_and_deterministic_identity() {
        let mut a0 = DnamBinBuildInput::default_arena0_lite();
        a0.control_bus_lite.lfo_dphi_train =
            [0.0, 0.0].map(zerocopy::byteorder::little_endian::F32::new);
        let desc = ControlClampDescriptor::range(-1.0, 1.0, 0.0, 1, [0.0; 3]).to_wire();
        let controls = [desc];

        let mut base_gra = GraBaseWeights::zeros(GraTierProfile::Lite);
        base_gra.active = true;
        base_gra.xi_dim = 1;
        base_gra.w_in[0][0] = 0.75;
        base_gra.w_num[1][0] = 1.2;
        base_gra.v_proto[1][0] = 0.5;
        base_gra.v_proto[1][31] = 0.25;
        base_gra.v_proto[1][32] = -0.25;
        base_gra.v_proto[1][45] = 0.4;
        base_gra.v_proto[1][51] = -0.6;
        base_gra.enforce_anchor_invariant();

        let mut gra_stream = [0_u8; 4_096];
        let gra_len =
            encode_overflow_gra_stream_into(Some(&base_gra), None, &mut gra_stream).unwrap();

        let input = DnamBinBuildInput {
            reference_sample_rate_hz: 48_000,
            header_flags: 0,
            ext_ring_pow2_frames: 0,
            ext_ring_lines: 0,
            ext_ring_format: 0,
            declared_max_delay_48k: 4_096,
            dc_blocker_pole_5hz: crate::math::TANK_DC_BLOCKER_48K_F32,
            tail_time_ms: 0.0,
            ro_pole_48k: 0.99,
            switch_xfade_samples: 0,
            content_hash_prefix: [0; 8],
            controls: &controls,
            cp1_overflow: &gra_stream[..gra_len],
            tsyn: &[],
            cext: None,
            arena0: &a0,
            arena1: None,
            arena2: None,
            arena3: None,
        };
        let mut bin = [0_u8; 16_384];
        let len = encode_dnam_bin_into(&input, &mut bin).unwrap();
        let view = DnamBinView::parse(&bin[..len]).unwrap();

        let mut descs = [ControlClampDescriptor::empty(); 1];
        let (mut raw, mut clamped, mut norm, mut sw) = ([0.0; 1], [0.0; 1], [0.0; 1], [0_u8; 1]);
        let mut slots = [Cp1ContributorSlot::zero(); 8];
        let backing = ControlBusBacking::from_slices(
            &mut descs,
            &mut raw,
            &mut clamped,
            &mut norm,
            &mut sw,
            &mut slots,
            &[],
        )
        .unwrap();
        let mut bus =
            ControlBus::<ScalarBackend>::from_dnam_bin(&view, Tier::Lite, 44_100.0, backing)
                .unwrap();
        assert_eq!(bus.ctrl_stride, 16);
        assert!(!bus.should_tick());
        assert!(bus.step_frame(None).is_none());
        assert_eq!(bus.slot31_lr_gains(), [1.0, 1.0]);

        // Set non-zero control -> ticks 4 chunks (finishes chunk 3 at frame 12), then returns to 0-MAC idle.
        bus.set_control_physical(0, 1.0).unwrap();
        assert!(bus.should_tick());
        for frame in 0..=12 {
            assert!(bus.step_frame(None).is_some(), "frame {frame} should step");
        }
        assert!(!bus.should_tick());
        assert_eq!(bus.ctrl_sub_counter, 0);
        assert!(bus.step_frame(None).is_none());
        assert!(bus.g_edge_eff()[0] > 1.0);
        assert!(bus.op_t_q()[0] < 0.0);
        let lr = bus.slot31_lr_gains();
        assert!(lr[0] > 1.0 && lr[1] < 1.0);

        // Live `TSYN` `Q64`/`Q32` phase locking.
        let q32_phase = bus.sync_transport_beat_phase(
            0.5,
            120.0,
            Some(crate::control::tempo::CANONICAL_SUBDIV_QUARTER_IDX),
            0,
            TransportJumpPolicy::ImmediatePhaseLock,
        );
        assert_eq!(q32_phase, 0x8000_0000);
        assert!(bus.tempo_lock().active);
    }
}
