//! Unified Arena 0 `AFARS` `ControlBus` backing storage, `16`-byte aligned `136`-lane (`34 x Vec4`:
//! `128` active targets + `8` dense `z_head`) `4`-frame micro-ramp bank, `TSYN` `Q64`/`Q32` host
//! tempo phase lock state, and `ControlBus` struct definition (`#![no_std]`, `!alloc`,
//! `#![forbid(unsafe_code)]`, `ADR-0030`).

#![forbid(unsafe_code)]

use core::marker::PhantomData;

#[cfg(feature = "alloc")]
use alloc::vec;
#[cfg(feature = "alloc")]
use zerocopy::FromZeros;

use crate::bin::TempoSyncEntryWire;
use crate::bin::arena_wire::afars::{
    AFARS_MAX_TARGETS, AFARS_RAMP_ALIGNED_LEN, AFARS_Z_HEAD_DIM, ControlBusAfarsV5Wire,
};
use crate::control::ControlClampDescriptor;
use crate::control::afars::{AFARS_SLOT_ABSENT, AfarsStaticCache, AfarsTargetLookup};
use crate::control::tempo::{
    CANONICAL_SUBDIV_QUARTER_IDX, OrderedClockPulseTracker, TransportJumpPolicy,
    host_frame_q64_increment,
};
use crate::math::{MathBackend, Q0_192Phase, SimdVec4};
use crate::types::{ColdBuf, Tier, VmError};

/// Offset of active `AFARS` targets (`0..128`) inside [`AfarsRampBank`].
pub const AFARS_RAMP_OFF_TARGETS: usize = 0;
/// Offset of dense `SO(8)`-closed `z_head[0..8]` (`128..136`) inside [`AfarsRampBank`].
pub const AFARS_RAMP_OFF_Z_HEAD: usize = AFARS_MAX_TARGETS;
/// Number of 4-lane SIMD vectors covering `AFARS_RAMP_ALIGNED_LEN` (`136 / 4 = 34`).
pub const AFARS_RAMP_VEC_LEN: usize = AFARS_RAMP_ALIGNED_LEN / 4;

const _: () = assert!(AFARS_RAMP_ALIGNED_LEN == 136);
const _: () = assert!(AFARS_RAMP_OFF_Z_HEAD == 128);
const _: () = assert!(AFARS_RAMP_OFF_Z_HEAD.is_multiple_of(4));
const _: () = assert!(AFARS_RAMP_ALIGNED_LEN.is_multiple_of(4));

/// Pure-binary `"TSYN"` table backing (`ReadOnly` zero-alloc slice or mutable scratch storage).
#[derive(Debug)]
pub enum ControlTsynBacking<'a> {
    ReadOnly(&'a [TempoSyncEntryWire]),
    Mutable(ColdBuf<'a, TempoSyncEntryWire>),
}

impl<'a> ControlTsynBacking<'a> {
    /// Returns immutable slice view of stored `"TSYN"` rows.
    #[inline]
    #[must_use]
    pub fn as_slice(&self) -> &[TempoSyncEntryWire] {
        match self {
            Self::ReadOnly(s) => s,
            Self::Mutable(b) => b.as_slice(),
        }
    }

    /// Returns writable `"TSYN"` capacity (`0` when [`Self::ReadOnly`]).
    #[inline]
    #[must_use]
    pub fn writable_capacity(&self) -> usize {
        match self {
            Self::ReadOnly(_) => 0,
            Self::Mutable(b) => b.len(),
        }
    }
}

/// Caller-borrowed or owned cold backing storage for `ControlBus` (`!alloc` compatible).
#[derive(Debug)]
pub struct ControlBusBacking<'a> {
    pub descriptors: ColdBuf<'a, ControlClampDescriptor>,
    pub raw_values: ColdBuf<'a, f32>,
    pub clamped_values: ColdBuf<'a, f32>,
    pub normalized_values: ColdBuf<'a, f32>,
    pub active_switch_options: ColdBuf<'a, u8>,
    pub tsyn_entries: ControlTsynBacking<'a>,
}

impl<'a> ControlBusBacking<'a> {
    /// Wraps caller-supplied mutable slices with zero heap allocation (`--no-default-features`).
    pub fn from_slices(
        descriptors: &'a mut [ControlClampDescriptor],
        raw_values: &'a mut [f32],
        clamped_values: &'a mut [f32],
        normalized_values: &'a mut [f32],
        active_switch_options: &'a mut [u8],
        tsyn_entries: &'a [TempoSyncEntryWire],
    ) -> Result<Self, VmError> {
        Ok(Self {
            descriptors: ColdBuf::borrowed(descriptors),
            raw_values: ColdBuf::borrowed(raw_values),
            clamped_values: ColdBuf::borrowed(clamped_values),
            normalized_values: ColdBuf::borrowed(normalized_values),
            active_switch_options: ColdBuf::borrowed(active_switch_options),
            tsyn_entries: ControlTsynBacking::ReadOnly(tsyn_entries),
        })
    }

    /// Wraps caller-supplied mutable slices including mutable `TSYN` scratch storage (`!alloc` reload).
    pub fn from_mut_slices(
        descriptors: &'a mut [ControlClampDescriptor],
        raw_values: &'a mut [f32],
        clamped_values: &'a mut [f32],
        normalized_values: &'a mut [f32],
        active_switch_options: &'a mut [u8],
        tsyn_entries: &'a mut [TempoSyncEntryWire],
    ) -> Result<Self, VmError> {
        Ok(Self {
            descriptors: ColdBuf::borrowed(descriptors),
            raw_values: ColdBuf::borrowed(raw_values),
            clamped_values: ColdBuf::borrowed(clamped_values),
            normalized_values: ColdBuf::borrowed(normalized_values),
            active_switch_options: ColdBuf::borrowed(active_switch_options),
            tsyn_entries: ControlTsynBacking::Mutable(ColdBuf::borrowed(tsyn_entries)),
        })
    }

    /// Returns `(descriptors_ptr, raw_values_ptr, tsyn_ptr)` for zero-reallocation pointer stability assertions.
    #[inline]
    #[must_use]
    pub fn backing_storage_addrs(&self) -> (usize, usize, usize) {
        (
            self.descriptors.as_slice().as_ptr() as usize,
            self.raw_values.as_slice().as_ptr() as usize,
            self.tsyn_entries.as_slice().as_ptr() as usize,
        )
    }

    /// Returns `(max_controls, writable_tsyn_capacity)` across backing slices.
    #[inline]
    #[must_use]
    pub fn capacity_limits(&self) -> (usize, usize) {
        let ctrl_cap = self
            .descriptors
            .len()
            .min(self.raw_values.len())
            .min(self.clamped_values.len())
            .min(self.normalized_values.len())
            .min(self.active_switch_options.len());
        (ctrl_cap, self.tsyn_entries.writable_capacity())
    }

    /// Allocates owned backing storage sized for at least `(min_controls, min_tsyn_entries)`.
    #[cfg(feature = "alloc")]
    #[must_use]
    pub fn new_owned_with_capacity(
        min_controls: usize,
        min_tsyn_entries: usize,
        tsyn_init: &[TempoSyncEntryWire],
    ) -> Self {
        let cap = min_controls.max(1);
        let t_cap = min_tsyn_entries.max(tsyn_init.len());
        let mut tsyn_vec = vec![TempoSyncEntryWire::new_zeroed(); t_cap];
        if !tsyn_init.is_empty() {
            tsyn_vec[..tsyn_init.len()].copy_from_slice(tsyn_init);
        }
        Self {
            descriptors: ColdBuf::Owned(vec![ControlClampDescriptor::empty(); cap]),
            raw_values: ColdBuf::Owned(vec![0.0; cap]),
            clamped_values: ColdBuf::Owned(vec![0.0; cap]),
            normalized_values: ColdBuf::Owned(vec![0.0; cap]),
            active_switch_options: ColdBuf::Owned(vec![0; cap]),
            tsyn_entries: ControlTsynBacking::Mutable(ColdBuf::Owned(tsyn_vec)),
        }
    }
}

/// `16`-byte aligned `136`-float (`34 x Vec4`) `4`-frame micro-ramp bank covering up to `128`
/// tier-sorted `AFARS` physical targets (`0..128`) plus `8` dense `z_head` modes (`128..136`).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AfarsRampBank {
    pub target: [f32; AFARS_RAMP_ALIGNED_LEN],
    pub current: [f32; AFARS_RAMP_ALIGNED_LEN],
    pub delta: [f32; AFARS_RAMP_ALIGNED_LEN],
    pub prev: [f32; AFARS_RAMP_ALIGNED_LEN],
    /// Number of active 4-lane SIMD quads in `target[0..128]` (`(tier_end + 3) >> 2 <= 32`).
    pub active_target_quads: u8,
    /// Optional un-ramped Givens `FbPsi` target slots (`0xFF` = absent, slewed at `3 kHz` tick).
    pub unramped_psi_slots: [u8; 4],
    /// Remaining 4-frame microchunks until `current` snaps cleanly to `target`.
    pub chunks_remaining: u8,
}

impl Default for AfarsRampBank {
    fn default() -> Self {
        Self::zeroed()
    }
}

impl AfarsRampBank {
    /// Returns a zero-initialized `136`-lane micro-ramp bank (`DefaultOrigin` `+0.0`).
    #[must_use]
    pub const fn zeroed() -> Self {
        Self {
            target: [0.0; AFARS_RAMP_ALIGNED_LEN],
            current: [0.0; AFARS_RAMP_ALIGNED_LEN],
            delta: [0.0; AFARS_RAMP_ALIGNED_LEN],
            prev: [0.0; AFARS_RAMP_ALIGNED_LEN],
            active_target_quads: 0,
            unramped_psi_slots: [AFARS_SLOT_ABSENT; 4],
            chunks_remaining: 0,
        }
    }

    /// Configures active 4-lane SIMD target quad count from `tier_target_end[active_tier]`.
    #[inline]
    pub fn set_active_target_count(&mut self, active_targets: usize) {
        let clamped = active_targets.min(AFARS_MAX_TARGETS);
        self.active_target_quads = ((clamped + 3) >> 2) as u8;
    }

    /// Resets all vectors and pending ramp count to exact `+0.0`.
    pub fn reset(&mut self) {
        self.target = [0.0; AFARS_RAMP_ALIGNED_LEN];
        self.current = [0.0; AFARS_RAMP_ALIGNED_LEN];
        self.delta = [0.0; AFARS_RAMP_ALIGNED_LEN];
        self.prev = [0.0; AFARS_RAMP_ALIGNED_LEN];
        self.chunks_remaining = 0;
    }

    /// Snaps `current = target` across all active lanes and clears `delta` and `chunks_remaining`.
    pub fn snap_to_target(&mut self) {
        self.current = self.target;
        self.prev = self.target;
        self.delta = [0.0; AFARS_RAMP_ALIGNED_LEN];
        self.chunks_remaining = 0;
    }

    /// Prepares per-4-frame-chunk linear micro-ramp deltas (`delta = (target - current) * alpha`),
    /// snaps un-ramped Givens `FbPsi` slots immediately, and applies chunk 0 (`0 FDIV`).
    #[inline(always)]
    pub fn start_window_and_step_chunk0<B: MathBackend>(
        &mut self,
        alpha_chunk: f32,
        total_chunks: u8,
    ) {
        let q_cnt = usize::from(self.active_target_quads).min(32);
        let t_len = q_cnt * 4;
        self.prev[..t_len].copy_from_slice(&self.current[..t_len]);
        self.prev[AFARS_RAMP_OFF_Z_HEAD..AFARS_RAMP_ALIGNED_LEN]
            .copy_from_slice(&self.current[AFARS_RAMP_OFF_Z_HEAD..AFARS_RAMP_ALIGNED_LEN]);

        let alpha_vec = B::Vec4::splat(alpha_chunk);
        let (cur_quads, _) = self.current.as_chunks::<4>();
        let (tgt_quads, _) = self.target.as_chunks::<4>();
        let (delta_quads, _) = self.delta.as_chunks_mut::<4>();
        for q in 0..q_cnt {
            let cur = B::Vec4::load(&cur_quads[q]);
            let tgt = B::Vec4::load(&tgt_quads[q]);
            tgt.sub(cur).mul(alpha_vec).store(&mut delta_quads[q]);
        }
        // Dense `z_head[0..8]` sits at quads `32..34`.
        for q in 32..34 {
            let cur = B::Vec4::load(&cur_quads[q]);
            let tgt = B::Vec4::load(&tgt_quads[q]);
            tgt.sub(cur).mul(alpha_vec).store(&mut delta_quads[q]);
        }
        for &psi_slot in &self.unramped_psi_slots {
            let idx = usize::from(psi_slot);
            if idx < t_len {
                self.delta[idx] = 0.0;
                self.current[idx] = self.target[idx];
            }
        }
        self.chunks_remaining = total_chunks.max(1);
        self.advance_chunk::<B>();
    }

    /// Advances all active ramped targets and `z_head[0..8]` by one `4`-frame microchunk (`0 FDIV`).
    #[inline(always)]
    pub fn advance_chunk<B: MathBackend>(&mut self) {
        if self.chunks_remaining == 0 {
            return;
        }
        self.chunks_remaining -= 1;
        let q_cnt = usize::from(self.active_target_quads).min(32);
        if self.chunks_remaining == 0 {
            let t_len = q_cnt * 4;
            self.current[..t_len].copy_from_slice(&self.target[..t_len]);
            self.current[AFARS_RAMP_OFF_Z_HEAD..AFARS_RAMP_ALIGNED_LEN]
                .copy_from_slice(&self.target[AFARS_RAMP_OFF_Z_HEAD..AFARS_RAMP_ALIGNED_LEN]);
            return;
        }
        let (cur_quads, _) = self.current.as_chunks_mut::<4>();
        let (delta_quads, _) = self.delta.as_chunks::<4>();
        for q in 0..q_cnt {
            let cur = B::Vec4::load(&cur_quads[q]);
            let d = B::Vec4::load(&delta_quads[q]);
            cur.add(d).store(&mut cur_quads[q]);
        }
        for q in 32..34 {
            let cur = B::Vec4::load(&cur_quads[q]);
            let d = B::Vec4::load(&delta_quads[q]);
            cur.add(d).store(&mut cur_quads[q]);
        }
    }

    /// Returns current ramped `z_head[0..8]` (`SO(8)`-closed readout coordinates).
    #[inline]
    #[must_use]
    pub fn current_z_head(&self) -> [f32; AFARS_Z_HEAD_DIM] {
        let mut out = [0.0_f32; AFARS_Z_HEAD_DIM];
        out.copy_from_slice(
            &self.current[AFARS_RAMP_OFF_Z_HEAD..AFARS_RAMP_OFF_Z_HEAD + AFARS_Z_HEAD_DIM],
        );
        out
    }
}

/// Live polyrhythmic `TSYN` `Q64`/`Q32` host transport phase-locking state across all `4`
/// `ControlBus` oscillators (`ref[dsp.tempo.q64-q32-phase]`, `ref[dsp.tempo.polyrhythmic-lock]`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HostTempoPhaseLock {
    pub active: bool,
    pub sample_rate_hz: u32,
    pub frame_inc_q64: u64,
    pub clock_tracker: OrderedClockPulseTracker,
    pub pulse_counter: u64,
    pub bpm: f32,
    pub beat_mod12: u8,
    pub within_beat_q32: u32,
    /// Bitmask of oscillators (`bits 0..4`) locked to host beat subdivisions.
    pub lock_mask: u8,
    /// Per-oscillator canonical subdivision index (`0..=11`).
    pub subdiv_idx: [u8; 4],
    /// Per-oscillator `Q0.32` beat phase offset.
    pub phase_offset_q32: [u32; 4],
    /// Per-oscillator smoothed/locked `Q0.32` host phase.
    pub locked_phase_q32: [u32; 4],
    /// Per-oscillator target `Q0.32` host phase.
    pub target_phase_q32: [u32; 4],
    pub jump_policy: TransportJumpPolicy,
    pub max_relock_corr_q32: u32,
}

impl Default for HostTempoPhaseLock {
    fn default() -> Self {
        Self::new(48_000)
    }
}

impl HostTempoPhaseLock {
    /// Constructs a reset `HostTempoPhaseLock` for `sample_rate_hz` (`1/4` note, `120 BPM`).
    #[must_use]
    pub fn new(sample_rate_hz: u32) -> Self {
        let fs = sample_rate_hz.max(1);
        Self {
            active: false,
            sample_rate_hz: fs,
            frame_inc_q64: host_frame_q64_increment(fs),
            clock_tracker: OrderedClockPulseTracker::new(),
            pulse_counter: 0,
            bpm: 120.0,
            beat_mod12: 0,
            within_beat_q32: 0,
            lock_mask: 0,
            subdiv_idx: [CANONICAL_SUBDIV_QUARTER_IDX; 4],
            phase_offset_q32: [0; 4],
            locked_phase_q32: [0; 4],
            target_phase_q32: [0; 4],
            jump_policy: TransportJumpPolicy::SmoothRelock,
            max_relock_corr_q32: 0x0800_0000,
        }
    }

    /// Updates sample-rate-dependent `Q64` timebase increment cleanly (`0` FDIV, `0` `__udivti3`).
    pub fn set_sample_rate(&mut self, sample_rate_hz: u32) {
        let fs = sample_rate_hz.max(1);
        if self.sample_rate_hz != fs {
            self.sample_rate_hz = fs;
            self.frame_inc_q64 = host_frame_q64_increment(fs);
        }
    }
}

/// Real-time `3 kHz` unified Arena 0 `ControlBus` (`AFARS`, `128` tier-sorted unaliased physical
/// targets + `8`-D `SO(8)`-closed `z_head`, `Quad-LFO` `Q0.192` + Log-`u8` inertia, `16..64`-frame
/// switch micro-ramps) evaluator (`#![no_std]`, `!alloc`, `#![forbid(unsafe_code)]`, `ADR-0030`).
pub struct ControlBus<'a, B: MathBackend> {
    /// Latest boundary physical target deltas (`0..128`, active prefix `0..tier_target_end[tier]`).
    pub target_deltas: [f32; AFARS_MAX_TARGETS],
    /// Previous boundary target deltas before micro-ramp interpolation.
    pub prev_target_deltas: [f32; AFARS_MAX_TARGETS],
    /// Active `4`-frame micro-ramped target deltas (`0..128`).
    pub current_targets: [f32; AFARS_MAX_TARGETS],
    /// Per-4-frame-chunk linear micro-ramp step delta for `target_deltas[0..128]`.
    pub target_ramp_deltas: [f32; AFARS_MAX_TARGETS],
    /// Aligned `136`-lane (`34 x Vec4`) `4`-frame micro-ramp bank (`targets[0..128] + z_head[0..8]`).
    pub ramp_bank: AfarsRampBank,
    /// Latest boundary `8`-D readout head coordinates `z_head[0..8]`.
    pub z_head_target: [f32; AFARS_Z_HEAD_DIM],
    /// Four `Q0.192` fixed-point LFO phase accumulators (`ref[dsp.ctrl.lfo.quad-bank]`).
    pub lfo_phases_q192: [Q0_192Phase; 4],
    /// Unit phasor state `[[cos, sin]; 4]`.
    pub lfo_phasors: [[f32; 2]; 4],
    /// Base wire Chebyshev-2 LFO skew parameters `[-1.0, 1.0]` across oscillators `0..3`.
    pub lfo_skew_base: [f32; 4],
    /// Effective modulated Chebyshev-2 LFO skew (`clamp(base + LFO_SKEW_DELTA, -1.0, 1.0)`).
    pub lfo_skew: [f32; 4],
    /// Continuous-time Quad-LFO base oscillator rates in Hz (`[0.0, 16.0]`) across `0..3`.
    pub lfo_base_hz: [f32; 4],
    /// Active oscillator bitmask (`bits 0..4`, `0`-ns idle skip for disabled bits).
    pub lfo_active_mask: u8,
    /// Per-LFO modulation mode bitmask (`0 = linear-Hz/0.0 Hz Brake`, `1 = octave`).
    pub lfo_rate_oct_mask: u8,
    /// Strictly lower-triangular `4x4` causal LFO-FM weights `[w10, w20, w21, w30, w31, w32]`.
    pub w_lfo_fm_lt: [f32; 6],
    /// Nominal `3 kHz` inertia attack coefficients cached across sample-rate changes.
    pub lfo_alpha_up_3k: [f32; 4],
    /// Nominal `3 kHz` inertia release coefficients cached across sample-rate changes.
    pub lfo_alpha_dn_3k: [f32; 4],
    /// Sample-rate-invariant attack coefficients hydrated from `lfo_alpha_up_3k`.
    pub lfo_alpha_up_eff: [f32; 4],
    /// Sample-rate-invariant release coefficients hydrated from `lfo_alpha_dn_3k`.
    pub lfo_alpha_dn_eff: [f32; 4],
    /// Asymmetric inertia rate modulation state (`0.0` at `reset()` for `0-ULP` startup).
    pub lfo_rate_delta_state: [f32; 4],
    /// Exported `Q0.32` host-rate phases for `Op-T` host-rate lane coherence (`0..3`).
    pub lfo_phase_q32: [u32; 4],
    /// Exported `Q0.32` per-host-sample increments for `Op-T` bound lanes (`0..3`).
    pub lfo_inc_vm_q32: [u32; 4],
    /// Precomputed `2 * pi * ctrl_stride / host_sample_rate_hz` in `f64` (`0 FDIV` in RT tick).
    pub ctrl_dt_2pi_f64: f64,
    /// Precomputed `2^32 / host_sample_rate_hz` in `f64` (`0 FDIV` in RT tick).
    pub inv_fs_vm_q32: f64,
    /// Latched 4-band envelope vector `[e_0, e_1, e_2, e_3]` (`q3`).
    pub env_states: [f32; 4],
    /// Previous latched switch options (`0..16`) for detecting discrete switch toggles.
    pub prev_switch_opts: [u8; 16],
    /// Switch toggle micro-ramp duration in host frames (`16..=64`, default `16`).
    pub switch_ramp_frames: u8,
    /// `true` when any discrete switch control toggled since the last control boundary.
    pub switch_toggled_pending: bool,
    /// Wire anti-zipper pole scalar (`(0.0, 1.0]`).
    pub anti_zipper_scale: f32,
    /// Host `4`-frame micro-ramp alpha (`clamp(4.0 / K_ctrl, 0.0, 1.0)`).
    pub alpha_ramp: f32,
    /// Active tier.
    pub tier: Tier,
    /// Reference model sample rate in Hz (`44_100..=384_000`).
    pub ref_sample_rate_hz: f32,
    /// Current host VM sample rate in Hz (`44_100..=384_000`).
    pub host_sample_rate_hz: f32,
    /// Decimation stride $K_{\text{ctrl}}(f_{s,\text{vm}}) = 4 \cdot \max(2, \mathrm{round}(f_s / 12000))$.
    pub ctrl_stride: u32,
    /// Sub-window frame counter `0..ctrl_stride`.
    pub ctrl_sub_counter: u32,
    /// Active physical control count `P <= 16`.
    pub num_controls: usize,
    /// Active `TSYN` row count.
    pub tsyn_count: usize,
    /// Whether LFOs, envelopes, `TSYN` phase lock, or dynamic terms are active.
    pub has_internal_modulators: bool,
    /// Whether static control state changed since last boundary.
    pub is_dirty: bool,
    /// Unified Arena 0 `AFARS` control table (`11,968 B`, zero static MACs when idle).
    pub afars: ControlBusAfarsV5Wire,
    /// Cold-load pre-decoded target lookup and dynamic activity summary.
    pub afars_lookup: AfarsTargetLookup,
    /// Cached Levels 1–3 static output allowing `0`-MAC static skip when `!is_dirty`.
    pub afars_cache: AfarsStaticCache,
    /// Live `TSYN` `Q64`/`Q32` host phase lock & subdivision override state.
    pub tempo_lock: HostTempoPhaseLock,
    /// Mutable/borrowed storage backing.
    pub backing: ControlBusBacking<'a>,
    pub(crate) _backend: PhantomData<B>,
}

impl<B: MathBackend> core::fmt::Debug for ControlBus<'_, B> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("ControlBus")
            .field("backend", &B::NAME)
            .field("tier", &self.tier)
            .field("num_controls", &self.num_controls)
            .field("ctrl_stride", &self.ctrl_stride)
            .field("afars_active", &self.afars.is_active())
            .finish()
    }
}
