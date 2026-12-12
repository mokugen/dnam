//! Runtime control, `3 kHz` cadence, lifecycle, and telemetry methods on [`DynamicSonaVm`]
//! (`#![forbid(unsafe_code)]`, `#[inline(never)]` RT audit roots).

#![forbid(unsafe_code)]

use crate::bin::DnamBinView;
use crate::graph::oversample::RenderMode;
use crate::types::{Tier, VmError};

use super::super::SonaTelemetrySnapshot;
use super::DynamicSonaVm;

impl DynamicSonaVm {
    /// Executes one `3 kHz` boundary control tick (`Kautz`, `Transport`, and core hoisting).
    #[inline(never)]
    pub fn step_control_tick_3khz(&mut self) {
        match self {
            Self::Scalar(vm) => vm.step_control_tick_3khz(),
            #[cfg(target_arch = "aarch64")]
            Self::ArmNeon(vm) => vm.step_control_tick_3khz(),
            #[cfg(target_arch = "aarch64")]
            Self::ArmSve2(vm) => vm.step_control_tick_3khz(),
            #[cfg(target_arch = "aarch64")]
            Self::ArmSme(vm) => vm.step_control_tick_3khz(),
            #[cfg(target_arch = "x86_64")]
            Self::X86Sse2(vm) => vm.step_control_tick_3khz(),
            #[cfg(target_arch = "x86_64")]
            Self::X86Sse42(vm) => vm.step_control_tick_3khz(),
            #[cfg(target_arch = "x86_64")]
            Self::X86Avx2Fma(vm) => vm.step_control_tick_3khz(),
            #[cfg(target_arch = "wasm32")]
            Self::WasmSimd128(vm) => vm.step_control_tick_3khz(),
        }
    }

    /// Updates a single physical control value.
    #[inline(never)]
    pub fn set_control_physical(&mut self, ctrl_idx: usize, val: f32) -> Result<(), VmError> {
        match self {
            Self::Scalar(vm) => vm.set_control_physical(ctrl_idx, val),
            #[cfg(target_arch = "aarch64")]
            Self::ArmNeon(vm) => vm.set_control_physical(ctrl_idx, val),
            #[cfg(target_arch = "aarch64")]
            Self::ArmSve2(vm) => vm.set_control_physical(ctrl_idx, val),
            #[cfg(target_arch = "aarch64")]
            Self::ArmSme(vm) => vm.set_control_physical(ctrl_idx, val),
            #[cfg(target_arch = "x86_64")]
            Self::X86Sse2(vm) => vm.set_control_physical(ctrl_idx, val),
            #[cfg(target_arch = "x86_64")]
            Self::X86Sse42(vm) => vm.set_control_physical(ctrl_idx, val),
            #[cfg(target_arch = "x86_64")]
            Self::X86Avx2Fma(vm) => vm.set_control_physical(ctrl_idx, val),
            #[cfg(target_arch = "wasm32")]
            Self::WasmSimd128(vm) => vm.set_control_physical(ctrl_idx, val),
        }
    }

    /// Atomically updates a batch of `(ctrl_idx, physical_val)` controls.
    #[inline(never)]
    pub fn set_controls_batch(&mut self, updates: &[(usize, f32)]) -> Result<(), VmError> {
        match self {
            Self::Scalar(vm) => vm.set_controls_batch(updates),
            #[cfg(target_arch = "aarch64")]
            Self::ArmNeon(vm) => vm.set_controls_batch(updates),
            #[cfg(target_arch = "aarch64")]
            Self::ArmSve2(vm) => vm.set_controls_batch(updates),
            #[cfg(target_arch = "aarch64")]
            Self::ArmSme(vm) => vm.set_controls_batch(updates),
            #[cfg(target_arch = "x86_64")]
            Self::X86Sse2(vm) => vm.set_controls_batch(updates),
            #[cfg(target_arch = "x86_64")]
            Self::X86Sse42(vm) => vm.set_controls_batch(updates),
            #[cfg(target_arch = "x86_64")]
            Self::X86Avx2Fma(vm) => vm.set_controls_batch(updates),
            #[cfg(target_arch = "wasm32")]
            Self::WasmSimd128(vm) => vm.set_controls_batch(updates),
        }
    }

    /// Applies `"TSYN"` tempo sync rows at `bpm`.
    #[inline(never)]
    pub fn apply_tempo_bpm(&mut self, bpm: f32) -> usize {
        self.apply_tempo_bpm_with_subdiv(bpm, None)
    }

    /// Applies `"TSYN"` tempo sync rows at `bpm` with optional canonical `subdivision_override`.
    #[inline(never)]
    pub fn apply_tempo_bpm_with_subdiv(
        &mut self,
        bpm: f32,
        subdivision_override: Option<u8>,
    ) -> usize {
        match self {
            Self::Scalar(vm) => vm.apply_tempo_bpm_with_subdiv(bpm, subdivision_override),
            #[cfg(target_arch = "aarch64")]
            Self::ArmNeon(vm) => vm.apply_tempo_bpm_with_subdiv(bpm, subdivision_override),
            #[cfg(target_arch = "aarch64")]
            Self::ArmSve2(vm) => vm.apply_tempo_bpm_with_subdiv(bpm, subdivision_override),
            #[cfg(target_arch = "aarch64")]
            Self::ArmSme(vm) => vm.apply_tempo_bpm_with_subdiv(bpm, subdivision_override),
            #[cfg(target_arch = "x86_64")]
            Self::X86Sse2(vm) => vm.apply_tempo_bpm_with_subdiv(bpm, subdivision_override),
            #[cfg(target_arch = "x86_64")]
            Self::X86Sse42(vm) => vm.apply_tempo_bpm_with_subdiv(bpm, subdivision_override),
            #[cfg(target_arch = "x86_64")]
            Self::X86Avx2Fma(vm) => vm.apply_tempo_bpm_with_subdiv(bpm, subdivision_override),
            #[cfg(target_arch = "wasm32")]
            Self::WasmSimd128(vm) => vm.apply_tempo_bpm_with_subdiv(bpm, subdivision_override),
        }
    }

    /// Applies `"TSYN"` tempo sync rows at `bpm` with per-oscillator polyrhythmic subdivisions.
    #[inline(never)]
    pub fn apply_tempo_bpm_with_subdivs(&mut self, bpm: f32, subdivs: [Option<u8>; 4]) -> usize {
        match self {
            Self::Scalar(vm) => vm.apply_tempo_bpm_with_subdivs(bpm, subdivs),
            #[cfg(target_arch = "aarch64")]
            Self::ArmNeon(vm) => vm.apply_tempo_bpm_with_subdivs(bpm, subdivs),
            #[cfg(target_arch = "aarch64")]
            Self::ArmSve2(vm) => vm.apply_tempo_bpm_with_subdivs(bpm, subdivs),
            #[cfg(target_arch = "aarch64")]
            Self::ArmSme(vm) => vm.apply_tempo_bpm_with_subdivs(bpm, subdivs),
            #[cfg(target_arch = "x86_64")]
            Self::X86Sse2(vm) => vm.apply_tempo_bpm_with_subdivs(bpm, subdivs),
            #[cfg(target_arch = "x86_64")]
            Self::X86Sse42(vm) => vm.apply_tempo_bpm_with_subdivs(bpm, subdivs),
            #[cfg(target_arch = "x86_64")]
            Self::X86Avx2Fma(vm) => vm.apply_tempo_bpm_with_subdivs(bpm, subdivs),
            #[cfg(target_arch = "wasm32")]
            Self::WasmSimd128(vm) => vm.apply_tempo_bpm_with_subdivs(bpm, subdivs),
        }
    }

    /// Synchronizes live `TSYN` `Q64`/`Q32` phase locking from host beat position and BPM.
    #[inline(never)]
    pub fn sync_transport_beat_phase(
        &mut self,
        beat_pos: f64,
        bpm: f32,
        subdivision_override: Option<u8>,
        phase_offset_q32: u32,
        jump_policy: crate::control::TransportJumpPolicy,
    ) -> u32 {
        match self {
            Self::Scalar(vm) => vm.sync_transport_beat_phase(
                beat_pos,
                bpm,
                subdivision_override,
                phase_offset_q32,
                jump_policy,
            ),
            #[cfg(target_arch = "aarch64")]
            Self::ArmNeon(vm) => vm.sync_transport_beat_phase(
                beat_pos,
                bpm,
                subdivision_override,
                phase_offset_q32,
                jump_policy,
            ),
            #[cfg(target_arch = "aarch64")]
            Self::ArmSve2(vm) => vm.sync_transport_beat_phase(
                beat_pos,
                bpm,
                subdivision_override,
                phase_offset_q32,
                jump_policy,
            ),
            #[cfg(target_arch = "aarch64")]
            Self::ArmSme(vm) => vm.sync_transport_beat_phase(
                beat_pos,
                bpm,
                subdivision_override,
                phase_offset_q32,
                jump_policy,
            ),
            #[cfg(target_arch = "x86_64")]
            Self::X86Sse2(vm) => vm.sync_transport_beat_phase(
                beat_pos,
                bpm,
                subdivision_override,
                phase_offset_q32,
                jump_policy,
            ),
            #[cfg(target_arch = "x86_64")]
            Self::X86Sse42(vm) => vm.sync_transport_beat_phase(
                beat_pos,
                bpm,
                subdivision_override,
                phase_offset_q32,
                jump_policy,
            ),
            #[cfg(target_arch = "x86_64")]
            Self::X86Avx2Fma(vm) => vm.sync_transport_beat_phase(
                beat_pos,
                bpm,
                subdivision_override,
                phase_offset_q32,
                jump_policy,
            ),
            #[cfg(target_arch = "wasm32")]
            Self::WasmSimd128(vm) => vm.sync_transport_beat_phase(
                beat_pos,
                bpm,
                subdivision_override,
                phase_offset_q32,
                jump_policy,
            ),
        }
    }

    /// Synchronizes live polyrhythmic `TSYN` `Q64`/`Q32` phase locking across all `4`
    /// `ControlBus` oscillators (`lock_mask` bits `0..4`).
    #[inline(never)]
    pub fn sync_transport_beat_phases_poly(
        &mut self,
        beat_pos: f64,
        bpm: f32,
        subdivs: [Option<u8>; 4],
        lock_mask: u8,
        phase_offsets_q32: [u32; 4],
        jump_policy: crate::control::TransportJumpPolicy,
    ) -> [u32; 4] {
        match self {
            Self::Scalar(vm) => vm.sync_transport_beat_phases_poly(
                beat_pos,
                bpm,
                subdivs,
                lock_mask,
                phase_offsets_q32,
                jump_policy,
            ),
            #[cfg(target_arch = "aarch64")]
            Self::ArmNeon(vm) => vm.sync_transport_beat_phases_poly(
                beat_pos,
                bpm,
                subdivs,
                lock_mask,
                phase_offsets_q32,
                jump_policy,
            ),
            #[cfg(target_arch = "aarch64")]
            Self::ArmSve2(vm) => vm.sync_transport_beat_phases_poly(
                beat_pos,
                bpm,
                subdivs,
                lock_mask,
                phase_offsets_q32,
                jump_policy,
            ),
            #[cfg(target_arch = "aarch64")]
            Self::ArmSme(vm) => vm.sync_transport_beat_phases_poly(
                beat_pos,
                bpm,
                subdivs,
                lock_mask,
                phase_offsets_q32,
                jump_policy,
            ),
            #[cfg(target_arch = "x86_64")]
            Self::X86Sse2(vm) => vm.sync_transport_beat_phases_poly(
                beat_pos,
                bpm,
                subdivs,
                lock_mask,
                phase_offsets_q32,
                jump_policy,
            ),
            #[cfg(target_arch = "x86_64")]
            Self::X86Sse42(vm) => vm.sync_transport_beat_phases_poly(
                beat_pos,
                bpm,
                subdivs,
                lock_mask,
                phase_offsets_q32,
                jump_policy,
            ),
            #[cfg(target_arch = "x86_64")]
            Self::X86Avx2Fma(vm) => vm.sync_transport_beat_phases_poly(
                beat_pos,
                bpm,
                subdivs,
                lock_mask,
                phase_offsets_q32,
                jump_policy,
            ),
            #[cfg(target_arch = "wasm32")]
            Self::WasmSimd128(vm) => vm.sync_transport_beat_phases_poly(
                beat_pos,
                bpm,
                subdivs,
                lock_mask,
                phase_offsets_q32,
                jump_policy,
            ),
        }
    }

    /// Sets or clears bit 2 (`QUAD_FLAG_HOST_WRITE_LOCK`) across retained transport quads.
    #[inline(never)]
    pub fn set_quad_write_enable(&mut self, locked: bool) {
        self.set_op_t_write_enable(locked);
    }

    /// Alias matching [`super::super::SonaVm::set_op_t_write_enable`].
    #[inline(never)]
    pub fn set_op_t_write_enable(&mut self, locked: bool) {
        match self {
            Self::Scalar(vm) => vm.set_op_t_write_enable(locked),
            #[cfg(target_arch = "aarch64")]
            Self::ArmNeon(vm) => vm.set_op_t_write_enable(locked),
            #[cfg(target_arch = "aarch64")]
            Self::ArmSve2(vm) => vm.set_op_t_write_enable(locked),
            #[cfg(target_arch = "aarch64")]
            Self::ArmSme(vm) => vm.set_op_t_write_enable(locked),
            #[cfg(target_arch = "x86_64")]
            Self::X86Sse2(vm) => vm.set_op_t_write_enable(locked),
            #[cfg(target_arch = "x86_64")]
            Self::X86Sse42(vm) => vm.set_op_t_write_enable(locked),
            #[cfg(target_arch = "x86_64")]
            Self::X86Avx2Fma(vm) => vm.set_op_t_write_enable(locked),
            #[cfg(target_arch = "wasm32")]
            Self::WasmSimd128(vm) => vm.set_op_t_write_enable(locked),
        }
    }

    /// Reloads a new validated `.dnam-bin` model in-place with zero heap allocations and zero drops.
    #[inline(never)]
    pub fn reload_from_view_in_place(
        &mut self,
        view: &DnamBinView<'_>,
        active_tier: Tier,
        host_rate_hz: f32,
        offline_bounce: bool,
    ) -> Result<(), VmError> {
        match self {
            Self::Scalar(vm) => {
                vm.reload_from_view_in_place(view, active_tier, host_rate_hz, offline_bounce)
            }
            #[cfg(target_arch = "aarch64")]
            Self::ArmNeon(vm) => {
                vm.reload_from_view_in_place(view, active_tier, host_rate_hz, offline_bounce)
            }
            #[cfg(target_arch = "aarch64")]
            Self::ArmSve2(vm) => {
                vm.reload_from_view_in_place(view, active_tier, host_rate_hz, offline_bounce)
            }
            #[cfg(target_arch = "aarch64")]
            Self::ArmSme(vm) => {
                vm.reload_from_view_in_place(view, active_tier, host_rate_hz, offline_bounce)
            }
            #[cfg(target_arch = "x86_64")]
            Self::X86Sse2(vm) => {
                vm.reload_from_view_in_place(view, active_tier, host_rate_hz, offline_bounce)
            }
            #[cfg(target_arch = "x86_64")]
            Self::X86Sse42(vm) => {
                vm.reload_from_view_in_place(view, active_tier, host_rate_hz, offline_bounce)
            }
            #[cfg(target_arch = "x86_64")]
            Self::X86Avx2Fma(vm) => {
                vm.reload_from_view_in_place(view, active_tier, host_rate_hz, offline_bounce)
            }
            #[cfg(target_arch = "wasm32")]
            Self::WasmSimd128(vm) => {
                vm.reload_from_view_in_place(view, active_tier, host_rate_hz, offline_bounce)
            }
        }
    }

    /// Switches active tier (`0` RT allocs, `48`-frame output crossfade).
    #[inline(never)]
    pub fn switch_tier(&mut self, to_tier: Tier) -> Result<(), VmError> {
        match self {
            Self::Scalar(vm) => vm.switch_tier(to_tier),
            #[cfg(target_arch = "aarch64")]
            Self::ArmNeon(vm) => vm.switch_tier(to_tier),
            #[cfg(target_arch = "aarch64")]
            Self::ArmSve2(vm) => vm.switch_tier(to_tier),
            #[cfg(target_arch = "aarch64")]
            Self::ArmSme(vm) => vm.switch_tier(to_tier),
            #[cfg(target_arch = "x86_64")]
            Self::X86Sse2(vm) => vm.switch_tier(to_tier),
            #[cfg(target_arch = "x86_64")]
            Self::X86Sse42(vm) => vm.switch_tier(to_tier),
            #[cfg(target_arch = "x86_64")]
            Self::X86Avx2Fma(vm) => vm.switch_tier(to_tier),
            #[cfg(target_arch = "wasm32")]
            Self::WasmSimd128(vm) => vm.switch_tier(to_tier),
        }
    }

    /// Re-times all internal ZOH modules to a new host sample rate.
    #[inline(never)]
    pub fn retime_sample_rate(&mut self, new_host_rate_hz: f32) -> Result<(), VmError> {
        match self {
            Self::Scalar(vm) => vm.retime_sample_rate(new_host_rate_hz),
            #[cfg(target_arch = "aarch64")]
            Self::ArmNeon(vm) => vm.retime_sample_rate(new_host_rate_hz),
            #[cfg(target_arch = "aarch64")]
            Self::ArmSve2(vm) => vm.retime_sample_rate(new_host_rate_hz),
            #[cfg(target_arch = "aarch64")]
            Self::ArmSme(vm) => vm.retime_sample_rate(new_host_rate_hz),
            #[cfg(target_arch = "x86_64")]
            Self::X86Sse2(vm) => vm.retime_sample_rate(new_host_rate_hz),
            #[cfg(target_arch = "x86_64")]
            Self::X86Sse42(vm) => vm.retime_sample_rate(new_host_rate_hz),
            #[cfg(target_arch = "x86_64")]
            Self::X86Avx2Fma(vm) => vm.retime_sample_rate(new_host_rate_hz),
            #[cfg(target_arch = "wasm32")]
            Self::WasmSimd128(vm) => vm.retime_sample_rate(new_host_rate_hz),
        }
    }

    /// Selects [`RenderMode::Live`] (`false`) or [`RenderMode::Master`] (`true`).
    #[inline(never)]
    pub fn set_offline_bounce(&mut self, offline: bool) -> Result<(), VmError> {
        match self {
            Self::Scalar(vm) => vm.set_offline_bounce(offline),
            #[cfg(target_arch = "aarch64")]
            Self::ArmNeon(vm) => vm.set_offline_bounce(offline),
            #[cfg(target_arch = "aarch64")]
            Self::ArmSve2(vm) => vm.set_offline_bounce(offline),
            #[cfg(target_arch = "aarch64")]
            Self::ArmSme(vm) => vm.set_offline_bounce(offline),
            #[cfg(target_arch = "x86_64")]
            Self::X86Sse2(vm) => vm.set_offline_bounce(offline),
            #[cfg(target_arch = "x86_64")]
            Self::X86Sse42(vm) => vm.set_offline_bounce(offline),
            #[cfg(target_arch = "x86_64")]
            Self::X86Avx2Fma(vm) => vm.set_offline_bounce(offline),
            #[cfg(target_arch = "wasm32")]
            Self::WasmSimd128(vm) => vm.set_offline_bounce(offline),
        }
    }

    /// Explicitly switches between [`RenderMode::Live`] and [`RenderMode::Master`].
    #[inline(never)]
    pub fn set_render_mode(&mut self, mode: RenderMode) -> Result<(), VmError> {
        match self {
            Self::Scalar(vm) => vm.set_render_mode(mode),
            #[cfg(target_arch = "aarch64")]
            Self::ArmNeon(vm) => vm.set_render_mode(mode),
            #[cfg(target_arch = "aarch64")]
            Self::ArmSve2(vm) => vm.set_render_mode(mode),
            #[cfg(target_arch = "aarch64")]
            Self::ArmSme(vm) => vm.set_render_mode(mode),
            #[cfg(target_arch = "x86_64")]
            Self::X86Sse2(vm) => vm.set_render_mode(mode),
            #[cfg(target_arch = "x86_64")]
            Self::X86Sse42(vm) => vm.set_render_mode(mode),
            #[cfg(target_arch = "x86_64")]
            Self::X86Avx2Fma(vm) => vm.set_render_mode(mode),
            #[cfg(target_arch = "wasm32")]
            Self::WasmSimd128(vm) => vm.set_render_mode(mode),
        }
    }

    /// Restores deterministic resting zero equilibrium while preserving `HOST_WRITE_LOCK`.
    #[inline(never)]
    pub fn reset(&mut self) {
        match self {
            Self::Scalar(vm) => vm.reset(),
            #[cfg(target_arch = "aarch64")]
            Self::ArmNeon(vm) => vm.reset(),
            #[cfg(target_arch = "aarch64")]
            Self::ArmSve2(vm) => vm.reset(),
            #[cfg(target_arch = "aarch64")]
            Self::ArmSme(vm) => vm.reset(),
            #[cfg(target_arch = "x86_64")]
            Self::X86Sse2(vm) => vm.reset(),
            #[cfg(target_arch = "x86_64")]
            Self::X86Sse42(vm) => vm.reset(),
            #[cfg(target_arch = "x86_64")]
            Self::X86Avx2Fma(vm) => vm.reset(),
            #[cfg(target_arch = "wasm32")]
            Self::WasmSimd128(vm) => vm.reset(),
        }
    }

    /// Returns processing latency in host samples (`7`/`0` live, `37`/`31`/`0` in `4x` Master).
    #[inline(never)]
    #[must_use]
    pub fn get_latency_samples(&self) -> usize {
        match self {
            Self::Scalar(vm) => vm.get_latency_samples(),
            #[cfg(target_arch = "aarch64")]
            Self::ArmNeon(vm) => vm.get_latency_samples(),
            #[cfg(target_arch = "aarch64")]
            Self::ArmSve2(vm) => vm.get_latency_samples(),
            #[cfg(target_arch = "aarch64")]
            Self::ArmSme(vm) => vm.get_latency_samples(),
            #[cfg(target_arch = "x86_64")]
            Self::X86Sse2(vm) => vm.get_latency_samples(),
            #[cfg(target_arch = "x86_64")]
            Self::X86Sse42(vm) => vm.get_latency_samples(),
            #[cfg(target_arch = "x86_64")]
            Self::X86Avx2Fma(vm) => vm.get_latency_samples(),
            #[cfg(target_arch = "wasm32")]
            Self::WasmSimd128(vm) => vm.get_latency_samples(),
        }
    }

    /// Returns accumulated saturation/non-finite telemetry flags (`crate::math::saturation_flags`).
    #[inline(never)]
    #[must_use]
    pub fn saturation_flags(&self) -> u32 {
        match self {
            Self::Scalar(vm) => vm.saturation_flags(),
            #[cfg(target_arch = "aarch64")]
            Self::ArmNeon(vm) => vm.saturation_flags(),
            #[cfg(target_arch = "aarch64")]
            Self::ArmSve2(vm) => vm.saturation_flags(),
            #[cfg(target_arch = "aarch64")]
            Self::ArmSme(vm) => vm.saturation_flags(),
            #[cfg(target_arch = "x86_64")]
            Self::X86Sse2(vm) => vm.saturation_flags(),
            #[cfg(target_arch = "x86_64")]
            Self::X86Sse42(vm) => vm.saturation_flags(),
            #[cfg(target_arch = "x86_64")]
            Self::X86Avx2Fma(vm) => vm.saturation_flags(),
            #[cfg(target_arch = "wasm32")]
            Self::WasmSimd128(vm) => vm.saturation_flags(),
        }
    }

    /// Clears accumulated saturation/non-finite telemetry flags.
    #[inline(never)]
    pub fn clear_saturation_flags(&mut self) {
        match self {
            Self::Scalar(vm) => vm.clear_saturation_flags(),
            #[cfg(target_arch = "aarch64")]
            Self::ArmNeon(vm) => vm.clear_saturation_flags(),
            #[cfg(target_arch = "aarch64")]
            Self::ArmSve2(vm) => vm.clear_saturation_flags(),
            #[cfg(target_arch = "aarch64")]
            Self::ArmSme(vm) => vm.clear_saturation_flags(),
            #[cfg(target_arch = "x86_64")]
            Self::X86Sse2(vm) => vm.clear_saturation_flags(),
            #[cfg(target_arch = "x86_64")]
            Self::X86Sse42(vm) => vm.clear_saturation_flags(),
            #[cfg(target_arch = "x86_64")]
            Self::X86Avx2Fma(vm) => vm.clear_saturation_flags(),
            #[cfg(target_arch = "wasm32")]
            Self::WasmSimd128(vm) => vm.clear_saturation_flags(),
        }
    }

    /// Returns the latest frame's pre-spatial core `(L, R)` vs transport wet `(L, R)` partition.
    #[inline(never)]
    #[must_use]
    pub fn last_wdw_partition(&self) -> ([f32; 2], [f32; 2]) {
        match self {
            Self::Scalar(vm) => vm.last_wdw_partition(),
            #[cfg(target_arch = "aarch64")]
            Self::ArmNeon(vm) => vm.last_wdw_partition(),
            #[cfg(target_arch = "aarch64")]
            Self::ArmSve2(vm) => vm.last_wdw_partition(),
            #[cfg(target_arch = "aarch64")]
            Self::ArmSme(vm) => vm.last_wdw_partition(),
            #[cfg(target_arch = "x86_64")]
            Self::X86Sse2(vm) => vm.last_wdw_partition(),
            #[cfg(target_arch = "x86_64")]
            Self::X86Sse42(vm) => vm.last_wdw_partition(),
            #[cfg(target_arch = "x86_64")]
            Self::X86Avx2Fma(vm) => vm.last_wdw_partition(),
            #[cfg(target_arch = "wasm32")]
            Self::WasmSimd128(vm) => vm.last_wdw_partition(),
        }
    }

    /// Returns Top-16 quantized `(r_u8, f_u8)` `L_modal` biquad poles for `DNPR` telemetry.
    #[inline(never)]
    #[must_use]
    pub fn modal_poles_q8(&self) -> [(u8, u8); 16] {
        match self {
            Self::Scalar(vm) => vm.modal_poles_q8(),
            #[cfg(target_arch = "aarch64")]
            Self::ArmNeon(vm) => vm.modal_poles_q8(),
            #[cfg(target_arch = "aarch64")]
            Self::ArmSve2(vm) => vm.modal_poles_q8(),
            #[cfg(target_arch = "aarch64")]
            Self::ArmSme(vm) => vm.modal_poles_q8(),
            #[cfg(target_arch = "x86_64")]
            Self::X86Sse2(vm) => vm.modal_poles_q8(),
            #[cfg(target_arch = "x86_64")]
            Self::X86Sse42(vm) => vm.modal_poles_q8(),
            #[cfg(target_arch = "x86_64")]
            Self::X86Avx2Fma(vm) => vm.modal_poles_q8(),
            #[cfg(target_arch = "wasm32")]
            Self::WasmSimd128(vm) => vm.modal_poles_q8(),
        }
    }

    /// Returns a snapshot of active tier, OS mode, lock bits, latency, and telemetry flags.
    #[inline(never)]
    #[must_use]
    pub fn telemetry(&self) -> SonaTelemetrySnapshot {
        match self {
            Self::Scalar(vm) => vm.telemetry(),
            #[cfg(target_arch = "aarch64")]
            Self::ArmNeon(vm) => vm.telemetry(),
            #[cfg(target_arch = "aarch64")]
            Self::ArmSve2(vm) => vm.telemetry(),
            #[cfg(target_arch = "aarch64")]
            Self::ArmSme(vm) => vm.telemetry(),
            #[cfg(target_arch = "x86_64")]
            Self::X86Sse2(vm) => vm.telemetry(),
            #[cfg(target_arch = "x86_64")]
            Self::X86Sse42(vm) => vm.telemetry(),
            #[cfg(target_arch = "x86_64")]
            Self::X86Avx2Fma(vm) => vm.telemetry(),
            #[cfg(target_arch = "wasm32")]
            Self::WasmSimd128(vm) => vm.telemetry(),
        }
    }
}
