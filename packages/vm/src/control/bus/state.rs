//! `ControlBus v4` backing storage, `16`-byte aligned `71`-target `4`-frame micro-ramp bank,
//! `TSYN` `Q64`/`Q32` host tempo phase lock state, and `ControlBus` struct definition
//! (`#![no_std]`, `!alloc`, `#![forbid(unsafe_code)]`, deterministic `GRA` / zero `CEXT`).

#![forbid(unsafe_code)]

use core::marker::PhantomData;

#[cfg(feature = "alloc")]
use alloc::vec;
#[cfg(feature = "alloc")]
use zerocopy::FromZeros;

use crate::bin::TempoSyncEntryWire;
use crate::control::ControlClampDescriptor;
use crate::control::cp1::Cp1ContributorSlot;
use crate::control::exact_int::ExactIntFactorAccumulator;
use crate::control::gra::{
    GRA_NUM_EDGES, GRA_NUM_OP_T_MODS, GRA_NUM_STRIPS, GRA_RAMP_ALIGNED_LEN, GRA_Z_HEAD_DIM,
    GRA_Z_STAGE_DIM, GraBaseWeights, GraStaticCache, GraUltraWeights, eval_slot31_stereo_am_gains,
};
use crate::control::tempo::{
    CANONICAL_SUBDIV_QUARTER_IDX, OrderedClockPulseTracker, TransportJumpPolicy,
    host_frame_q64_increment,
};
use crate::math::{MathBackend, Q0_192Phase, SimdVec4, clamp_finite_f32};
use crate::types::{ColdBuf, Tier, VmError};

use super::dispatch::STAGE_TARGET_SLOTS;

/// Packed SIMD-aligned slice layout for the `81`-target (`84`-float = `21 x Vec4`)
/// `4`-frame micro-ramp vector inside [`GraRampBank`]:
/// `stage_targets[0..32]`, `slot31_r` (`32`) + `3` zero pad floats (`33..36`),
/// `z_stage[0..16]` (`36..52`), `z_head[0..8]` (`52..60`), `g_strip[0..8]` (`60..68`),
/// and `op_t_q[0..16]` (`68..84`).
pub const RAMP_OFF_STAGE_TARGETS: usize = 0;
pub const RAMP_OFF_SLOT31_R: usize = 32;
pub const RAMP_OFF_SLOT31_PAD: usize = 33;
pub const RAMP_OFF_Z_STAGE: usize = 36;
pub const RAMP_OFF_Z_HEAD: usize = 52;
pub const RAMP_OFF_G_STRIP: usize = 60;
/// Transition alias for [`RAMP_OFF_G_STRIP`].
pub const RAMP_OFF_G_EDGE: usize = RAMP_OFF_G_STRIP;
pub const RAMP_OFF_OP_T_Q: usize = 68;

const _: () = assert!(RAMP_OFF_Z_STAGE.is_multiple_of(4));
const _: () = assert!(RAMP_OFF_Z_HEAD == RAMP_OFF_Z_STAGE + GRA_Z_STAGE_DIM);
const _: () = assert!(RAMP_OFF_G_STRIP == RAMP_OFF_Z_HEAD + GRA_Z_HEAD_DIM);
const _: () = assert!(RAMP_OFF_OP_T_Q == RAMP_OFF_G_STRIP + GRA_NUM_STRIPS);
const _: () = assert!(RAMP_OFF_OP_T_Q + GRA_NUM_OP_T_MODS == GRA_RAMP_ALIGNED_LEN);
const _: () = assert!(GRA_RAMP_ALIGNED_LEN == 84);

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
    pub contributors: ColdBuf<'a, Cp1ContributorSlot>,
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
        contributors: &'a mut [Cp1ContributorSlot],
        tsyn_entries: &'a [TempoSyncEntryWire],
    ) -> Result<Self, VmError> {
        Ok(Self {
            descriptors: ColdBuf::borrowed(descriptors),
            raw_values: ColdBuf::borrowed(raw_values),
            clamped_values: ColdBuf::borrowed(clamped_values),
            normalized_values: ColdBuf::borrowed(normalized_values),
            active_switch_options: ColdBuf::borrowed(active_switch_options),
            contributors: ColdBuf::borrowed(contributors),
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
        contributors: &'a mut [Cp1ContributorSlot],
        tsyn_entries: &'a mut [TempoSyncEntryWire],
    ) -> Result<Self, VmError> {
        Ok(Self {
            descriptors: ColdBuf::borrowed(descriptors),
            raw_values: ColdBuf::borrowed(raw_values),
            clamped_values: ColdBuf::borrowed(clamped_values),
            normalized_values: ColdBuf::borrowed(normalized_values),
            active_switch_options: ColdBuf::borrowed(active_switch_options),
            contributors: ColdBuf::borrowed(contributors),
            tsyn_entries: ControlTsynBacking::Mutable(ColdBuf::borrowed(tsyn_entries)),
        })
    }

    /// Returns `(descriptors_ptr, cp1_ptr, tsyn_ptr)` for zero-reallocation pointer stability assertions.
    #[inline]
    #[must_use]
    pub fn backing_storage_addrs(&self) -> (usize, usize, usize) {
        (
            self.descriptors.as_slice().as_ptr() as usize,
            self.contributors.as_slice().as_ptr() as usize,
            self.tsyn_entries.as_slice().as_ptr() as usize,
        )
    }

    /// Returns `(max_controls, max_contributors, writable_tsyn_capacity)` across backing slices.
    #[inline]
    #[must_use]
    pub fn capacity_limits(&self) -> (usize, usize, usize) {
        let ctrl_cap = self
            .descriptors
            .len()
            .min(self.raw_values.len())
            .min(self.clamped_values.len())
            .min(self.normalized_values.len())
            .min(self.active_switch_options.len());
        (
            ctrl_cap,
            self.contributors.len(),
            self.tsyn_entries.writable_capacity(),
        )
    }

    /// Allocates owned backing storage sized for at least `(min_controls, min_contributors, min_tsyn_entries)`.
    #[cfg(feature = "alloc")]
    #[must_use]
    pub fn new_owned_with_capacity(
        min_controls: usize,
        min_contributors: usize,
        min_tsyn_entries: usize,
        tsyn_init: &[TempoSyncEntryWire],
    ) -> Self {
        let cap = min_controls.max(1);
        let c_cap = min_contributors.max(8);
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
            contributors: ColdBuf::Owned(vec![Cp1ContributorSlot::zero(); c_cap]),
            tsyn_entries: ControlTsynBacking::Mutable(ColdBuf::Owned(tsyn_vec)),
        }
    }
}

/// `16`-byte aligned `72`-float micro-ramp bank covering all `71` `GRA` targets:
/// `[stage_targets(32), slot31_r(1), z_stage(8), z_head(8), g_edge(6), op_t_q(16)]`.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GraRampBank {
    pub target: [f32; GRA_RAMP_ALIGNED_LEN],
    pub current: [f32; GRA_RAMP_ALIGNED_LEN],
    pub delta: [f32; GRA_RAMP_ALIGNED_LEN],
    pub prev: [f32; GRA_RAMP_ALIGNED_LEN],
    pub chunks_remaining: u8,
}

impl Default for GraRampBank {
    fn default() -> Self {
        Self::zeroed()
    }
}

impl GraRampBank {
    /// Returns a zero-initialized `72`-lane micro-ramp bank (`StarCenter` `+0.0`).
    #[must_use]
    pub const fn zeroed() -> Self {
        Self {
            target: [0.0; GRA_RAMP_ALIGNED_LEN],
            current: [0.0; GRA_RAMP_ALIGNED_LEN],
            delta: [0.0; GRA_RAMP_ALIGNED_LEN],
            prev: [0.0; GRA_RAMP_ALIGNED_LEN],
            chunks_remaining: 0,
        }
    }

    /// Resets all vectors and pending ramp count to exact `+0.0`.
    pub fn reset(&mut self) {
        self.target = [0.0; GRA_RAMP_ALIGNED_LEN];
        self.current = [0.0; GRA_RAMP_ALIGNED_LEN];
        self.delta = [0.0; GRA_RAMP_ALIGNED_LEN];
        self.prev = [0.0; GRA_RAMP_ALIGNED_LEN];
        self.chunks_remaining = 0;
    }

    /// Snaps `current = target` across all `71` targets and clears `delta` and `chunks_remaining`.
    pub fn snap_to_target(&mut self) {
        self.current = self.target;
        self.prev = self.target;
        self.delta = [0.0; GRA_RAMP_ALIGNED_LEN];
        self.chunks_remaining = 0;
    }

    /// Prepares per-4-frame-chunk linear micro-ramp deltas (`delta = (target - current) * alpha_chunk`),
    /// snaps un-ramped Kautz/Psi slots `{10, 11, 14}` immediately, and applies chunk 0!
    pub fn start_window_and_step_chunk0<B: MathBackend>(
        &mut self,
        alpha_chunk: f32,
        total_chunks: u8,
    ) {
        self.prev = self.current;
        let alpha_vec = B::Vec4::splat(alpha_chunk);
        let (cur_quads, _) = self.current.as_chunks::<4>();
        let (tgt_quads, _) = self.target.as_chunks::<4>();
        let (delta_quads, _) = self.delta.as_chunks_mut::<4>();
        for ((cur_q, tgt_q), delta_q) in cur_quads
            .iter()
            .zip(tgt_quads.iter())
            .zip(delta_quads.iter_mut())
        {
            let cur = B::Vec4::load(cur_q);
            let tgt = B::Vec4::load(tgt_q);
            tgt.sub(cur).mul(alpha_vec).store(delta_q);
        }
        for slot in [10_usize, 11, 14] {
            self.delta[slot] = 0.0;
            self.current[slot] = self.target[slot];
        }
        for pad in RAMP_OFF_SLOT31_PAD..RAMP_OFF_Z_STAGE {
            self.target[pad] = 0.0;
            self.current[pad] = 0.0;
            self.delta[pad] = 0.0;
        }

        self.chunks_remaining = total_chunks.max(1);
        self.advance_chunk::<B>();
    }

    /// Advances all ramped targets by one `4`-frame microchunk (`0` FDIV, `0` branch per lane).
    pub fn advance_chunk<B: MathBackend>(&mut self) {
        if self.chunks_remaining == 0 {
            return;
        }
        self.chunks_remaining -= 1;
        if self.chunks_remaining == 0 {
            self.current = self.target;
            self.current[RAMP_OFF_SLOT31_PAD..RAMP_OFF_Z_STAGE].fill(0.0);
            return;
        }
        let (cur_quads, _) = self.current.as_chunks_mut::<4>();
        let (delta_quads, _) = self.delta.as_chunks::<4>();
        for (cur_q, delta_q) in cur_quads.iter_mut().zip(delta_quads.iter()) {
            let cur = B::Vec4::load(cur_q);
            let d = B::Vec4::load(delta_q);
            cur.add(d).store(cur_q);
        }
        self.current[RAMP_OFF_SLOT31_PAD..RAMP_OFF_Z_STAGE].fill(0.0);
    }

    /// Returns current ramped `z_stage[0..16]` (`[f32; 16]`).
    #[inline]
    #[must_use]
    pub fn current_z_stage(&self) -> [f32; GRA_Z_STAGE_DIM] {
        let mut out = [0.0_f32; GRA_Z_STAGE_DIM];
        out.copy_from_slice(&self.current[RAMP_OFF_Z_STAGE..RAMP_OFF_Z_STAGE + GRA_Z_STAGE_DIM]);
        out
    }

    /// Returns current ramped `z_head[0..8]` (unrotated `GRA` readout coordinates).
    #[inline]
    #[must_use]
    pub fn current_z_head(&self) -> [f32; GRA_Z_HEAD_DIM] {
        let mut out = [0.0_f32; GRA_Z_HEAD_DIM];
        out.copy_from_slice(&self.current[RAMP_OFF_Z_HEAD..RAMP_OFF_Z_HEAD + GRA_Z_HEAD_DIM]);
        out
    }

    /// Returns current ramped effective `g_strip[0..8]` (`clamp(1.0 + delta, 0.0, 2.0)`).
    #[inline]
    #[must_use]
    pub fn current_g_strip_eff(&self) -> [f32; GRA_NUM_STRIPS] {
        let mut out = [1.0_f32; GRA_NUM_STRIPS];
        for (i, dst) in out.iter_mut().enumerate() {
            *dst = clamp_finite_f32(1.0_f32 + self.current[RAMP_OFF_G_STRIP + i], 0.0, 2.0, 1.0);
        }
        out
    }

    /// Returns the first `6` entries of `g_strip_eff` for transition callers.
    #[inline]
    #[must_use]
    pub fn current_g_edge_eff(&self) -> [f32; GRA_NUM_EDGES] {
        let strips = self.current_g_strip_eff();
        [
            strips[0], strips[1], strips[2], strips[3], strips[4], strips[5],
        ]
    }

    /// Returns current ramped `op_t_q[0..16]`.
    #[inline]
    #[must_use]
    pub fn current_op_t_q(&self) -> [f32; GRA_NUM_OP_T_MODS] {
        let mut out = [0.0_f32; GRA_NUM_OP_T_MODS];
        out.copy_from_slice(&self.current[RAMP_OFF_OP_T_Q..RAMP_OFF_OP_T_Q + GRA_NUM_OP_T_MODS]);
        out
    }

    /// Returns active `slot 31 L/R` differential stereo quadrature AM linear gains (`[1.0, 1.0]`
    /// at `+0.0` `StarCenter`).
    #[inline]
    #[must_use]
    pub fn current_slot31_lr_gains(&self) -> [f32; 2] {
        eval_slot31_stereo_am_gains([self.current[31], self.current[RAMP_OFF_SLOT31_R]])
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

/// Real-time `3 kHz` `ControlBus v4 (GRA)` evaluator (`#![no_std]`, `!alloc`, `#![forbid(unsafe_code)]`).
pub struct ControlBus<'a, B: MathBackend> {
    /// Latest boundary `stage_targets` (`0..32`, `slot 31` holds Left AM delta).
    pub stage_targets: [f32; STAGE_TARGET_SLOTS],
    /// Previous boundary `stage_targets` before micro-ramp interpolation.
    pub prev_stage_targets: [f32; STAGE_TARGET_SLOTS],
    /// Active micro-ramped output `stage_targets` (`0..32`).
    pub current_stage_params: [f32; STAGE_TARGET_SLOTS],
    /// Per-4-frame-chunk linear micro-ramp step delta for `stage_targets[0..32]`.
    pub stage_ramp_deltas: [f32; STAGE_TARGET_SLOTS],
    /// Aligned `71`-target `4`-frame micro-ramp bank (`stage_targets`, `slot31_r`, `z_stage`, `z_head`, `g_edge`, `op_t_q`).
    pub ramp_bank: GraRampBank,
    /// Base `SO(4)` gauge-covariant head coordinates `[0..4]`.
    pub z_head: [f32; 4],
    /// Base unrotated stage sensitivity coordinates `[0..4]`.
    pub ctrl_basis_4: [f32; 4],
    /// Ultra gauge-covariant head coordinates `[0..4]`.
    pub z_head_ultra: [f32; 4],
    /// Ultra unrotated stage sensitivity coordinates `[4..8]`.
    pub z_stage_ultra: [f32; 4],
    /// Four `Q0.192` fixed-point LFO phase accumulators (`ref[dsp.ctrl.lfo.quad-bank]`).
    pub lfo_phases_q192: [Q0_192Phase; 4],
    /// Wire reference `3 kHz` LFO increments `[f32; 2]` for oscillators `0..2`.
    pub lfo_dphi_train: [f32; 2],
    /// Unit phasor state `[[cos, sin]; 4]`.
    pub lfo_phasors: [[f32; 2]; 4],
    /// Chebyshev-2 LFO skew parameters `[-1.0, 1.0]` across oscillators `0..3`.
    pub lfo_skew: [f32; 4],
    /// Quad-LFO base oscillator rates in Hz (`[0.0, 16.0]`) across oscillators `0..3`.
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
    /// Exported `Q0.32` host-rate phases for `Op-T` `48 kHz` lane coherence (`0..3`).
    pub lfo_phase_q32: [u32; 4],
    /// Exported `Q0.32` per-host-sample increments for `Op-T` `48 kHz` bound lanes (`0..3`).
    pub lfo_inc_vm_q32: [u32; 4],
    /// Precomputed `2 * pi * ctrl_stride / host_sample_rate_hz` in `f64` (`0 FDIV` in RT tick).
    pub ctrl_dt_2pi_f64: f64,
    /// Precomputed `2^32 / host_sample_rate_hz` in `f64` (`0 FDIV` in RT tick).
    pub inv_fs_vm_q32: f64,
    /// Asymmetric inertia LFO rate slew state carried between `K_ctrl` ticks.
    pub gra_lfo_rate_state: f32,
    /// Latched 4-band `SensoryQuad` envelope vector `[e_0, e_1, e_2, e_3]` (`q3`).
    pub env_states: [f32; 4],
    /// Learned base `Op-T` tank dry mix (`[-2.0, 2.0]`).
    pub base_tank_dry_mix: f32,
    /// 4-D trust-region radius (`[0.01, 16.0]`, default `2.5`).
    pub trust_radius_mh: f32,
    /// Wire `48 kHz` anti-zipper pole scalar (`(0.0, 1.0]`).
    pub anti_zipper_scale: f32,
    /// Host `4`-frame micro-ramp alpha (`clamp(4.0 / K_ctrl, 0.0, 1.0)`).
    pub alpha_ramp: f32,
    /// Active tier.
    pub tier: Tier,
    /// Reference model sample rate in Hz (`44_100..=192_000`).
    pub ref_sample_rate_hz: f32,
    /// Current host VM sample rate in Hz.
    pub host_sample_rate_hz: f32,
    /// Decimation stride $K_{\text{ctrl}}(f_{s,\text{vm}}) = 4 \cdot \max(2, \mathrm{round}(f_s / 12000))$.
    pub ctrl_stride: u32,
    /// Sub-window frame counter `0..ctrl_stride`.
    pub ctrl_sub_counter: u32,
    /// Active physical control count `P`.
    pub num_controls: usize,
    /// Active `CP1` contributor count.
    pub num_contributors: usize,
    /// Distinct physical controls referenced by `CP1`.
    pub distinct_contributor_controls: usize,
    /// Active `TSYN` row count.
    pub tsyn_count: usize,
    /// Whether LFOs, envelopes, `TSYN` phase lock, or dynamic gates are non-zero.
    pub has_internal_modulators: bool,
    /// Whether static control state changed since last boundary.
    pub is_dirty: bool,
    /// Base `U_int[4][8]` interaction matrix.
    pub u_int_base: [[f32; 8]; 4],
    /// Ultra delta `3 × U_int[4][8]`.
    pub u_int_ultra: [[[f32; 8]; 4]; 3],
    /// Base `ControlBus v4 (GRA)` model (`Lite..Pro`: `D=8, H=8, M=8, R=4`).
    pub gra_base: GraBaseWeights,
    /// Ultra `ControlBus v4 (GRA)` model (`Ultra`: `D=16, H=16, M=16, R=8`).
    pub gra_ultra: GraUltraWeights,
    /// `true` iff `gra_ultra` was loaded from the binary container.
    pub gra_has_ultra: bool,
    /// Cached Stages 1–3 output allowing `0`-MAC static skip when `!is_dirty`.
    pub gra_cache: GraStaticCache,
    /// Live `TSYN` `Q64`/`Q32` host phase lock & subdivision override state.
    pub tempo_lock: HostTempoPhaseLock,
    /// Base rank-4 FM exact-integer accumulators.
    pub(crate) exact_fm_base: [ExactIntFactorAccumulator; 4],
    /// Ultra rank-4 FM exact-integer accumulators.
    pub(crate) exact_fm_ultra: [ExactIntFactorAccumulator; 4],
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
            .field("num_contributors", &self.num_contributors)
            .field("ctrl_stride", &self.ctrl_stride)
            .field("gra_active", &self.gra_base.active)
            .field("gra_has_ultra", &self.gra_has_ultra)
            .finish()
    }
}
