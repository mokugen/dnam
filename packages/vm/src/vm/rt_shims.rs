//! Concrete `DefaultMathBackend` real-time disassembly audit roots for [`SonaVm`]
//! (`#![no_std]`, `!alloc`, `#![forbid(unsafe_code)]`).

#![forbid(unsafe_code)]

use crate::math::DefaultMathBackend;
use crate::types::VmError;

use super::SonaVm;

/// Concrete RT disassembly audit root: `DefaultMathBackend` block execution.
#[inline(never)]
pub fn sona_vm_process_block_default(
    vm: &mut SonaVm<'_, DefaultMathBackend>,
    in_l: &[f32],
    in_r: &[f32],
    out_l: &mut [f32],
    out_r: &mut [f32],
) -> Result<(), VmError> {
    vm.process_block(in_l, in_r, out_l, out_r)
}

/// Concrete RT disassembly audit root: `DefaultMathBackend` `16`-frame tick execution.
#[inline(never)]
pub fn sona_vm_process_tick16_default(
    vm: &mut SonaVm<'_, DefaultMathBackend>,
    in_l: &[f32; 16],
    in_r: &[f32; 16],
    out_l: &mut [f32; 16],
    out_r: &mut [f32; 16],
) -> Result<(), VmError> {
    vm.process_tick16_const(in_l, in_r, out_l, out_r)
}

/// Concrete RT disassembly audit root: `DefaultMathBackend` single-frame step.
#[inline(never)]
pub fn sona_vm_step_frame_default(
    vm: &mut SonaVm<'_, DefaultMathBackend>,
    in_l: f32,
    in_r: f32,
) -> Result<(f32, f32), VmError> {
    vm.step_frame(in_l, in_r)
}

/// Concrete RT disassembly audit root: `DefaultMathBackend` `3 kHz` control boundary step.
#[inline(never)]
pub fn sona_vm_step_control_tick_default(vm: &mut SonaVm<'_, DefaultMathBackend>) {
    vm.step_control_tick_3khz();
}

/// Concrete RT disassembly audit root: `DefaultMathBackend` `TSYN` subdivision tempo apply.
#[inline(never)]
pub fn sona_vm_apply_tempo_bpm_with_subdiv_default(
    vm: &mut SonaVm<'_, DefaultMathBackend>,
    bpm: f32,
    subdivision_override: Option<u8>,
) -> usize {
    vm.apply_tempo_bpm_with_subdiv(bpm, subdivision_override)
}

/// Concrete RT disassembly audit root: `DefaultMathBackend` `TSYN` `Q64`/`Q32` phase lock.
#[inline(never)]
pub fn sona_vm_sync_transport_beat_phase_default(
    vm: &mut SonaVm<'_, DefaultMathBackend>,
    beat_pos: f64,
    bpm: f32,
    subdivision_override: Option<u8>,
    phase_offset_q32: u32,
    jump_policy: crate::control::TransportJumpPolicy,
) -> u32 {
    vm.sync_transport_beat_phase(
        beat_pos,
        bpm,
        subdivision_override,
        phase_offset_q32,
        jump_policy,
    )
}

/// Concrete RT disassembly audit root: `DefaultMathBackend` telemetry saturation flag clear.
#[inline(never)]
pub fn sona_vm_clear_saturation_flags_default(vm: &mut SonaVm<'_, DefaultMathBackend>) {
    vm.clear_saturation_flags();
}
