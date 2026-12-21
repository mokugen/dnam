//! Declarative `zerocopy 0.8` unified all-tier Arena 0 [`ControlBusAfarsV5Wire`]
//! (`11,968 B == 187 x 64 B`, `align(1)`, `0` holes, `"AFV5"`, `128` tier-sorted unaliased targets,
//! `9` ANOVA switch rows, `20` Möbius-warped `Padé-[1/1]` cubic Hermite 1D curves, `4`
//! vanishing-boundary 2D/3D cliques, `80` dynamic 12-ch edges, and fixed-offset `3,408 B`
//! `SO(8)`-closed & Tardos Role-B dense `z_head[0..8]` sub-block; `#![no_std]`, `!alloc`,
//! `#![forbid(unsafe_code)]`, `ADR-0030`, `ref[container.dnam.afars-profile]`).

#![forbid(unsafe_code)]

pub mod target_id;
mod validate;

use core::mem::{align_of, offset_of, size_of};

use zerocopy::byteorder::little_endian::{F32, U16};
use zerocopy::{FromBytes, FromZeros, Immutable, IntoBytes, KnownLayout, Unaligned};

use crate::math::{LOG_INERTIA_ALPHA_3K_LUT, f32_to_fp16, fp16_to_f32};
use crate::types::VmError;

pub use target_id::{
    AFARS_TARGET_NONE_RAW, AfarsTargetId, AfarsTargetKind, OpTQuadParam, PooledQParam,
    ReflTapParam, StripDParam, StripLParam, StripSParam, strip_owner_tier,
};

/// Canonical Arena 0 `AFARS` active magic bytes (`"AFV5"`).
pub const CONTROL_BUS_AFARS_MAGIC: [u8; 4] = *b"AFV5";
/// Fixed Arena 0 `AFARS` wire byte size (`11,968 B == 187 x 64 B`, invariant across `SONA v5.0`).
pub const CONTROL_BUS_AFARS_WIRE_BYTES: usize = 11_968;

/// `AfarsHeader128BWire::flags` bit 0: `AFARS` control table active (`0` => resting zero).
pub const AFARS_FLAG_ACTIVE: u8 = 1 << 0;
/// `AfarsHeader128BWire::flags` bit 1: `4`-oscillator `12`-channel Quad-LFO bank active.
pub const AFARS_FLAG_QUAD_LFO: u8 = 1 << 1;
/// `AfarsHeader128BWire::flags` bit 2: `LOG_INERTIA_ALPHA_3K_LUT` Log-`u8` inertia decoding active.
pub const AFARS_FLAG_LOG_INERTIA: u8 = 1 << 2;
/// Combined supported `AfarsHeader128BWire::flags` mask.
pub const AFARS_ALL_FLAGS: u8 = AFARS_FLAG_ACTIVE | AFARS_FLAG_QUAD_LFO | AFARS_FLAG_LOG_INERTIA;

/// Maximum tier-sorted unaliased physical targets (`128`).
pub const AFARS_MAX_TARGETS: usize = 128;
/// Maximum ANOVA switch inclusion-exclusion rows (`9`).
pub const AFARS_MAX_SW_ROWS: usize = 9;
/// Maximum Möbius-warped `Padé-[1/1]` cubic Hermite 1D curves (`20`).
pub const AFARS_MAX_CURVES_1D: usize = 20;
/// Number of leading 1D curves coupled to the fixed-offset dense `curve1d_z_head_fp16` block (`16`).
pub const AFARS_CURVE1D_Z_HEAD_COUNT: usize = 16;
/// Maximum knots per 1D curve (`5`, yielding up to `4` cubic segments).
pub const AFARS_MAX_KNOTS: usize = 5;
/// Maximum cubic Hermite segments per 1D curve (`4`).
pub const AFARS_MAX_SEGS: usize = AFARS_MAX_KNOTS - 1;
/// Maximum sparse 1D spline target terms across all 20 curves (`128`).
pub const AFARS_MAX_TERMS_1D: usize = 128;
/// Maximum vanishing-boundary 2D/3D coupled cliques (`4`).
pub const AFARS_MAX_CLIQUES: usize = 4;
/// Maximum sparse clique target terms across all 4 cliques (`32`).
pub const AFARS_MAX_CLIQUE_TERMS: usize = 32;
/// Maximum sparse dynamic 12-channel routing edges (`80`).
pub const AFARS_MAX_DYN_TERMS: usize = 80;
/// Dynamic modulator basis width (`4 x [cos_skew, sin]` Quad-LFO + `4` `D_0` CIC-16 Padé envelopes).
pub const AFARS_DYN_CHANNELS: usize = 12;
/// Dense `SO(8)`-closed readout head basis width (`8`).
pub const AFARS_Z_HEAD_DIM: usize = 8;
/// Total SIMD-aligned `AfarsRampBank` lane length (`128` targets + `8` dense `z_head` = `34 x Vec4`).
pub const AFARS_RAMP_ALIGNED_LEN: usize = AFARS_MAX_TARGETS + AFARS_Z_HEAD_DIM;
/// Default and allowed bounds for discrete switch toggle micro-ramp duration in host frames.
pub const AFARS_SWITCH_RAMP_DEFAULT_FRAMES: u8 = 16;
pub const AFARS_SWITCH_RAMP_MIN_FRAMES: u8 = 16;
pub const AFARS_SWITCH_RAMP_MAX_FRAMES: u8 = 64;
/// Sentinel `cond_sw_ctrl` value denoting an unconditional 1D curve or clique.
pub const AFARS_COND_SW_UNCONDITIONAL: u8 = 0xFF;

/// Fast bitwise IEEE-754 binary16 finiteness predicate (`exp != 0x1F`, zero float decode).
#[inline(always)]
#[must_use]
pub const fn fp16_bits_is_finite(bits: u16) -> bool {
    (bits & 0x7C00) != 0x7C00
}

/// Returns `true` iff IEEE-754 binary16 `bits` encode exact `+0.0` or `-0.0`.
#[inline(always)]
#[must_use]
pub const fn fp16_bits_is_zero(bits: u16) -> bool {
    (bits & 0x7FFF) == 0
}

/// `128 B` (`2 x 64 B`) Arena 0 `AFARS` control-table header (`ControlBusAfarsV5Wire[0..128]`).
#[repr(C)]
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, FromBytes, IntoBytes, KnownLayout, Immutable, Unaligned,
)]
pub struct AfarsHeader128BWire {
    // --- CL 0 (bytes 0..64) ---
    /// Exact `"AFV5"` when active, or `[0; 4]` when inactive resting identity.
    pub magic: [u8; 4],
    /// Feature flags (`AFARS_FLAG_*`); bits `3..=7` strictly `0`.
    pub flags: u8,
    /// Number of active unaliased target slots (`0..=128`).
    pub num_targets: u8,
    /// Number of active ANOVA switch inclusion-exclusion rows (`0..=9`).
    pub num_sw_rows: u8,
    /// Number of active Möbius 1D curve headers (`0..=20`).
    pub num_curves_1d: u8,
    /// Number of active sparse 1D spline terms (`0..=128`).
    pub num_terms_1d: u8,
    /// Number of active 2D/3D vanishing-boundary cliques (`0..=4`).
    pub num_cliques: u8,
    /// Number of active sparse clique terms (`0..=32`).
    pub num_clique_terms: u8,
    /// Number of active sparse dynamic 12-channel edges (`0..=80`).
    pub num_dyn_terms: u8,
    /// Monotonic tier prefix target limits (`Lite..Ultra <= num_targets <= 128`, `REQ-5.6`).
    pub tier_target_end: [u8; 4],
    /// Active Quad-LFO oscillator bitmask (`bits 0..4`; upper nibble strictly `0`).
    pub lfo_active_mask: u8,
    /// Per-LFO rate modulation mode (`0 = linear-Hz/Brake`, `1 = octave`; upper nibble `0`).
    pub lfo_rate_oct_mask: u8,
    /// Switch toggle micro-ramp duration in host frames (`0 => 16`, or `16..=64`).
    pub switch_ramp_frames: u8,
    /// Reserved alignment byte (strictly `0`).
    pub reserved_hdr0: u8,
    /// Per-LFO Log-`u8` attack inertia indices (`0..=255` -> `[2^-16, 1.0]` @ `3 kHz`).
    pub lfo_alpha_up_q8: [u8; 4],
    /// Per-LFO Log-`u8` release inertia indices (`0..=255` -> `[2^-16, 1.0]` @ `3 kHz`).
    pub lfo_alpha_dn_q8: [u8; 4],
    /// Continuous-time Quad-LFO base oscillator rates in Hz (`[0.0, 16.0]`, SR-invariant).
    pub lfo_base_hz: [F32; 4],
    /// Chebyshev-2 waveform skew per oscillator (`[-1.0, 1.0]`, `fp16`).
    pub lfo_skew_fp16: [U16; 4],
    /// Strictly lower-triangular causal LFO-FM weights `[w10, w20, w21, w30, w31, w32]` (`fp16`).
    pub lfo_fm_lt_fp16: [U16; 6],
    // --- CL 1 (bytes 64..128) ---
    /// Non-negative `D_0` CIC-16 Padé-[1/1] saturation denominators `d_env[0..4]` (`fp16`, `>= 0.0`).
    pub env_pade_den_fp16: [U16; 4],
    /// Bitmask of discrete switch control indices (`bit p == 1` => control `p` is a switch).
    pub switch_ctrl_mask: U16,
    /// Default option index (`0..=15`) at `DefaultOrigin` (`default_pose` `(s_0, u_0)`) per control `0..16` (`0` for non-switches).
    pub default_switch_opts: [u8; 16],
    /// Base bilinear dynamic gate weights `w_dyn_base[0..12]` (`8` LFO + `4` Env, `fp16`).
    pub dyn_gate_base_fp16: [U16; AFARS_DYN_CHANNELS],
    /// Reserved header tail padding (`14 B`, strictly `0`).
    pub reserved_hdr_tail: [u8; 14],
}

/// `288 B` ANOVA switch inclusion-exclusion row (`32 B` match header + `128 x fp16` target deltas).
#[repr(C)]
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, FromBytes, IntoBytes, KnownLayout, Immutable, Unaligned,
)]
pub struct AfarsSwitchRowWire {
    /// Bitmask of discrete switch controls checked by this row (`0` => inactive).
    pub match_mask: U16,
    /// Reserved match-header padding (`14 B`, strictly `0`).
    pub reserved_sw: [u8; 14],
    /// Required option index (`0..=15`) for each set bit in `match_mask` (`0` for unset bits).
    pub match_opts: [u8; 16],
    /// Additive physical target deltas across slots `0..128` (`fp16`).
    pub deltas_fp16: [U16; AFARS_MAX_TARGETS],
}

/// `64 B` Möbius-warped `Padé-[1/1]` cubic Hermite 1D curve header (`curves_1d[0..20]`).
#[repr(C)]
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, FromBytes, IntoBytes, KnownLayout, Immutable, Unaligned,
)]
pub struct AfarsSpline1DHeaderWire {
    /// Continuous knob control index (`0..=15`).
    pub ctrl_idx: u8,
    /// Active knot count (`0` = inactive, or `2..=5`).
    pub num_knots: u8,
    /// Zero-anchored `DefaultOrigin` knot index (`< num_knots`; `y_knots[anchor_idx] === 0.0`).
    pub anchor_idx: u8,
    /// Optional conditioning switch control index (`0xFF` = unconditional, else `0..=15`).
    pub cond_sw_ctrl: u8,
    /// Active option bitmask on `cond_sw_ctrl` enabling this curve (`0` when unconditional).
    pub cond_sw_opt_mask: U16,
    /// Starting index inside `terms_1d[0..128]`.
    pub term_start: u8,
    /// Number of contiguous terms inside `terms_1d` belonging to this curve.
    pub term_count: u8,
    /// Strictly ascending normalized knot coordinates `kappa[0..num_knots]` in `[-1.0, +1.0]`.
    pub knots_norm: [F32; AFARS_MAX_KNOTS],
    /// Precomputed reciprocal segment widths `1 / (kappa[j+1] - kappa[j])` (`0` runtime FDIV).
    pub inv_seg_h: [F32; AFARS_MAX_SEGS],
    /// Shared positive Möbius `Padé-[1/1]` warp weights `w_j > 0.0` (`fp16`).
    pub pade_w_fp16: [U16; AFARS_MAX_SEGS],
    /// Precomputed positive `h_j / w_j` tangent scale factors (`fp16`, `0` runtime FDIV).
    pub h_div_w_fp16: [U16; AFARS_MAX_SEGS],
    /// Reserved alignment padding (`4 B`, strictly `0`).
    pub reserved: [u8; 4],
}

/// `24 B` sparse 1D spline term binding one `AfarsTargetId` slot to one 1D curve (`terms_1d[0..128]`).
#[repr(C)]
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, FromBytes, IntoBytes, KnownLayout, Immutable, Unaligned,
)]
pub struct AfarsSpline1DTermWire {
    /// Target slot index inside `target_ids[0..num_targets]`.
    pub target_slot: u8,
    /// Owning curve index inside `curves_1d[0..num_curves_1d]`.
    pub curve_idx: u8,
    /// Reserved term flags (strictly `0`).
    pub flags: u8,
    /// Reserved alignment byte (strictly `0`).
    pub reserved: u8,
    /// Knot values `y[0..num_knots]` (`fp16`, with `y[anchor_idx] === 0.0`).
    pub y_knots_fp16: [U16; AFARS_MAX_KNOTS],
    /// Knot physical slopes `s[0..num_knots]` (`fp16`, `C^1` across segments).
    pub s_knots_fp16: [U16; AFARS_MAX_KNOTS],
}

/// `64 B` vanishing-boundary 2D/3D coupled clique header (`cliques[0..4]`).
#[repr(C)]
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, FromBytes, IntoBytes, KnownLayout, Immutable, Unaligned,
)]
pub struct AfarsCliqueHeaderWire {
    /// Clique arity (`0` = inactive, `2` = 2D quadrant, `3` = 3D octant).
    pub arity: u8,
    /// Distinct continuous knob control indices (`0..=15`) for axes `0..arity`.
    pub ctrl_indices: [u8; 3],
    /// Optional conditioning switch control index (`0xFF` = unconditional, else `0..=15`).
    pub cond_sw_ctrl: u8,
    /// Reserved alignment byte (strictly `0`).
    pub reserved0: u8,
    /// Active option bitmask on `cond_sw_ctrl` enabling this clique (`0` when unconditional).
    pub cond_sw_opt_mask: U16,
    /// Starting index inside `clique_terms[0..32]`.
    pub term_start: u8,
    /// Number of contiguous terms inside `clique_terms` belonging to this clique.
    pub term_count: u8,
    /// Reserved alignment bytes (strictly `0`).
    pub reserved1: [u8; 2],
    /// Declared `DefaultOrigin` (`default_pose`) anchor coordinates `u_{p,0}` per axis (`[-1.0, +1.0]`).
    pub anchors: [F32; 3],
    /// Precomputed reciprocal negative half-spans `1 / (anchor - u_min)` (`>= 0.0`, `0` FDIV).
    pub inv_span_neg: [F32; 3],
    /// Precomputed reciprocal positive half-spans `1 / (u_max - anchor)` (`>= 0.0`, `0` FDIV).
    pub inv_span_pos: [F32; 3],
    /// Positive Möbius warp weights on negative half-axes (`fp16`, `> 0.0`).
    pub pade_w_neg_fp16: [U16; 3],
    /// Positive Möbius warp weights on positive half-axes (`fp16`, `> 0.0`).
    pub pade_w_pos_fp16: [U16; 3],
    /// Reserved alignment padding (`4 B`, strictly `0`).
    pub reserved2: [u8; 4],
}

/// `20 B` sparse 2D/3D clique term binding one `AfarsTargetId` slot to 4/8 octant weights.
#[repr(C)]
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, FromBytes, IntoBytes, KnownLayout, Immutable, Unaligned,
)]
pub struct AfarsCliqueTermWire {
    /// Target slot index inside `target_ids[0..num_targets]`.
    pub target_slot: u8,
    /// Owning clique index inside `cliques[0..num_cliques]`.
    pub clique_idx: u8,
    /// Reserved term flags (strictly `0`).
    pub flags: u8,
    /// Reserved alignment byte (strictly `0`).
    pub reserved: u8,
    /// Mutually-exclusive signed-octant coefficients (`0..4` for 2D, `0..8` for 3D, `fp16`).
    pub coeffs_fp16: [U16; 8],
}

/// `4 B` sparse dynamic 12-channel routing edge (`dyn_terms[0..80]`).
#[repr(C)]
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, FromBytes, IntoBytes, KnownLayout, Immutable, Unaligned,
)]
pub struct AfarsDynTermWire {
    /// Target slot index inside `target_ids[0..num_targets]` (non-dynamic-control target).
    pub target_slot: u8,
    /// Dynamic modulator channel (`0..8` = Quad-LFO `[c, s]`, `8..12` = `D_0` CIC-16 Padé Env).
    pub dyn_ch: u8,
    /// Additive coupling weight (`fp16`).
    pub weight_fp16: U16,
}

/// Fixed `11,968 B` (`187 x 64 B`, `align(1)`) unified all-tier Arena 0 `AFARS` control table
/// (`ref[dsp.ctrl.accum.afars-scaling]`, `ref[container.dnam.afars-profile]`).
#[repr(C)]
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, FromBytes, IntoBytes, KnownLayout, Immutable, Unaligned,
)]
pub struct ControlBusAfarsV5Wire {
    /// `128 B` header (`0..128`).
    pub hdr: AfarsHeader128BWire,
    /// `256 B` tier-sorted unaliased physical target directory (`128..384`).
    pub target_ids: [U16; AFARS_MAX_TARGETS],
    /// `2,592 B` ANOVA switch inclusion-exclusion rows (`384..2,976`).
    pub sw_rows: [AfarsSwitchRowWire; AFARS_MAX_SW_ROWS],
    /// `1,280 B` Möbius-warped `Padé-[1/1]` cubic Hermite 1D curve headers (`2,976..4,256`).
    pub curves_1d: [AfarsSpline1DHeaderWire; AFARS_MAX_CURVES_1D],
    /// `3,072 B` sparse 1D spline target terms (`4,256..7,328`).
    pub terms_1d: [AfarsSpline1DTermWire; AFARS_MAX_TERMS_1D],
    /// `256 B` vanishing-boundary 2D/3D coupled clique headers (`7,328..7,584`).
    pub cliques: [AfarsCliqueHeaderWire; AFARS_MAX_CLIQUES],
    /// `640 B` sparse clique target terms (`7,584..8,224`).
    pub clique_terms: [AfarsCliqueTermWire; AFARS_MAX_CLIQUE_TERMS],
    /// `320 B` sparse dynamic 12-channel routing edges (`8,224..8,544`).
    pub dyn_terms: [AfarsDynTermWire; AFARS_MAX_DYN_TERMS],
    // --- Fixed-offset 3,408 B SO(8)-closed & Tardos Role-B dense `z_head[0..8]` sub-block ---
    /// `144 B` switch dense `z_head[0..8]` rows (`8,544..8,688`).
    pub sw_z_head_fp16: [[U16; AFARS_Z_HEAD_DIM]; AFARS_MAX_SW_ROWS],
    /// `2,560 B` 1D curve dense `z_head[0..8]` `[curve 0..16][0..5=y, 5..10=s][mode 0..8]` (`8,688..11,248`).
    pub curve1d_z_head_fp16:
        [[[U16; AFARS_Z_HEAD_DIM]; AFARS_MAX_KNOTS * 2]; AFARS_CURVE1D_Z_HEAD_COUNT],
    /// `512 B` clique dense `z_head[0..8]` `[clique 0..4][octant 0..8][mode 0..8]` (`11,248..11,760`).
    pub clique_z_head_fp16: [[[U16; AFARS_Z_HEAD_DIM]; 8]; AFARS_MAX_CLIQUES],
    /// `192 B` dynamic 12-ch dense `z_head[0..8]` `[ch 0..12][mode 0..8]` (`11,760..11,952`).
    pub dyn_z_head_fp16: [[U16; AFARS_Z_HEAD_DIM]; AFARS_DYN_CHANNELS],
    /// `16 B` zero tail alignment padding (`11,952..11,968`).
    pub _pad_64: [u8; 16],
}

/// Derived byte offsets inside [`ControlBusAfarsV5Wire`] for `SO(8)` / Tardos Role-B addressing.
pub const AFARS_OFF_TARGET_IDS: usize = offset_of!(ControlBusAfarsV5Wire, target_ids);
pub const AFARS_OFF_SW_ROWS: usize = offset_of!(ControlBusAfarsV5Wire, sw_rows);
pub const AFARS_OFF_CURVES_1D: usize = offset_of!(ControlBusAfarsV5Wire, curves_1d);
pub const AFARS_OFF_TERMS_1D: usize = offset_of!(ControlBusAfarsV5Wire, terms_1d);
pub const AFARS_OFF_CLIQUES: usize = offset_of!(ControlBusAfarsV5Wire, cliques);
pub const AFARS_OFF_CLIQUE_TERMS: usize = offset_of!(ControlBusAfarsV5Wire, clique_terms);
pub const AFARS_OFF_DYN_TERMS: usize = offset_of!(ControlBusAfarsV5Wire, dyn_terms);
pub const AFARS_OFF_SW_Z_HEAD: usize = offset_of!(ControlBusAfarsV5Wire, sw_z_head_fp16);
pub const AFARS_OFF_CURVE1D_Z_HEAD: usize = offset_of!(ControlBusAfarsV5Wire, curve1d_z_head_fp16);
pub const AFARS_OFF_CLIQUE_Z_HEAD: usize = offset_of!(ControlBusAfarsV5Wire, clique_z_head_fp16);
pub const AFARS_OFF_DYN_Z_HEAD: usize = offset_of!(ControlBusAfarsV5Wire, dyn_z_head_fp16);

const _: () = assert!(size_of::<AfarsHeader128BWire>() == 128);
const _: () = assert!(offset_of!(AfarsHeader128BWire, env_pade_den_fp16) == 64);
const _: () = assert!(size_of::<AfarsSwitchRowWire>() == 288);
const _: () = assert!(size_of::<AfarsSpline1DHeaderWire>() == 64);
const _: () = assert!(size_of::<AfarsSpline1DTermWire>() == 24);
const _: () = assert!(size_of::<AfarsCliqueHeaderWire>() == 64);
const _: () = assert!(size_of::<AfarsCliqueTermWire>() == 20);
const _: () = assert!(size_of::<AfarsDynTermWire>() == 4);
const _: () = assert!(size_of::<ControlBusAfarsV5Wire>() == CONTROL_BUS_AFARS_WIRE_BYTES);
const _: () = assert!(align_of::<ControlBusAfarsV5Wire>() == 1);
const _: () = assert!(CONTROL_BUS_AFARS_WIRE_BYTES == 187 * 64);
const _: () = assert!(AFARS_OFF_TARGET_IDS == 128);
const _: () = assert!(AFARS_OFF_SW_ROWS == 384);
const _: () = assert!(AFARS_OFF_CURVES_1D == 2_976);
const _: () = assert!(AFARS_OFF_TERMS_1D == 4_256);
const _: () = assert!(AFARS_OFF_CLIQUES == 7_328);
const _: () = assert!(AFARS_OFF_CLIQUE_TERMS == 7_584);
const _: () = assert!(AFARS_OFF_DYN_TERMS == 8_224);
const _: () = assert!(AFARS_OFF_SW_Z_HEAD == 8_544);
const _: () = assert!(AFARS_OFF_CURVE1D_Z_HEAD == 8_688);
const _: () = assert!(AFARS_OFF_CLIQUE_Z_HEAD == 11_248);
const _: () = assert!(AFARS_OFF_DYN_Z_HEAD == 11_760);
const _: () = assert!(offset_of!(ControlBusAfarsV5Wire, _pad_64) == 11_952);

impl ControlBusAfarsV5Wire {
    /// Returns a clean inactive resting-identity `ControlBusAfarsV5Wire` (`0` static MACs).
    #[must_use]
    pub fn inactive_default() -> Self {
        let mut wire = Self::new_zeroed();
        wire.hdr.switch_ramp_frames = AFARS_SWITCH_RAMP_DEFAULT_FRAMES;
        wire.hdr.lfo_alpha_up_q8 = [239; 4];
        wire.hdr.lfo_alpha_dn_q8 = [223; 4];
        wire
    }

    /// Returns a clean active empty `ControlBusAfarsV5Wire` (`"AFV5"` magic + active flag).
    #[must_use]
    pub fn active_empty() -> Self {
        let mut wire = Self::inactive_default();
        wire.hdr.magic = CONTROL_BUS_AFARS_MAGIC;
        wire.hdr.flags = AFARS_FLAG_ACTIVE | AFARS_FLAG_LOG_INERTIA;
        wire
    }

    /// Returns `true` iff the `AFARS` control table active flag is set.
    #[inline]
    #[must_use]
    pub const fn is_active(&self) -> bool {
        (self.hdr.flags & AFARS_FLAG_ACTIVE) != 0
    }

    /// Returns the effective switch toggle micro-ramp duration in host frames (`16..=64`).
    #[inline]
    #[must_use]
    pub const fn effective_switch_ramp_frames(&self) -> u8 {
        if self.hdr.switch_ramp_frames == 0 {
            AFARS_SWITCH_RAMP_DEFAULT_FRAMES
        } else {
            self.hdr.switch_ramp_frames
        }
    }

    /// Recomputes `hdr.tier_target_end[0..4]` from `target_ids[0..num_targets]` when targets are
    /// already ordered monotonically by `owner_tier`.
    pub fn recompute_tier_target_ends(&mut self) -> Result<(), VmError> {
        let n = usize::from(self.hdr.num_targets);
        if n > AFARS_MAX_TARGETS {
            return Err(VmError::InvalidArenaHeader);
        }
        let mut ends = [0_u8; 4];
        let mut prev_tier = 0_u8;
        for slot in 0..n {
            let id = AfarsTargetId(self.target_ids[slot].get());
            if !id.is_valid() {
                return Err(VmError::InvalidControlDescriptor);
            }
            let tier = id.owner_tier();
            if tier < prev_tier {
                return Err(VmError::InvalidControlDescriptor);
            }
            prev_tier = tier;
            for t in usize::from(tier)..4 {
                ends[t] = (slot + 1) as u8;
            }
        }
        self.hdr.tier_target_end = ends;
        Ok(())
    }

    /// Helper constructing a validated [`AfarsSpline1DHeaderWire`] from knot coordinates and
    /// positive Möbius weights (`0` FDIV via `rcp_nr6_f64` during cold construction).
    pub fn build_curve_1d_header(
        ctrl_idx: u8,
        knots: &[f32],
        anchor_idx: u8,
        pade_w: &[f32],
        cond_sw: Option<(u8, u16)>,
        term_start: u8,
        term_count: u8,
    ) -> Result<AfarsSpline1DHeaderWire, VmError> {
        let k_cnt = knots.len();
        if ctrl_idx >= 16
            || !(2..=AFARS_MAX_KNOTS).contains(&k_cnt)
            || usize::from(anchor_idx) >= k_cnt
            || pade_w.len() != k_cnt - 1
        {
            return Err(VmError::InvalidControlDescriptor);
        }
        let mut hdr = AfarsSpline1DHeaderWire::new_zeroed();
        hdr.ctrl_idx = ctrl_idx;
        hdr.num_knots = k_cnt as u8;
        hdr.anchor_idx = anchor_idx;
        if let Some((sw_ctrl, opt_mask)) = cond_sw {
            if sw_ctrl >= 16 || opt_mask == 0 {
                return Err(VmError::InvalidControlDescriptor);
            }
            hdr.cond_sw_ctrl = sw_ctrl;
            hdr.cond_sw_opt_mask = U16::new(opt_mask);
        } else {
            hdr.cond_sw_ctrl = AFARS_COND_SW_UNCONDITIONAL;
            hdr.cond_sw_opt_mask = U16::new(0);
        }
        hdr.term_start = term_start;
        hdr.term_count = term_count;
        for (i, &u) in knots.iter().enumerate() {
            if !u.is_finite() || !(-1.0..=1.0).contains(&u) {
                return Err(VmError::InvalidControlDescriptor);
            }
            if i > 0 && u <= knots[i - 1] {
                return Err(VmError::InvalidControlDescriptor);
            }
            hdr.knots_norm[i] = F32::new(u);
        }
        for j in 0..(k_cnt - 1) {
            let h = f64::from(knots[j + 1]) - f64::from(knots[j]);
            let inv_h = crate::math::rcp_nr6_f64(h) as f32;
            let w_raw = pade_w[j];
            if !w_raw.is_finite() || w_raw <= 0.0 {
                return Err(VmError::InvalidControlDescriptor);
            }
            let w_bits = f32_to_fp16(w_raw);
            let w_q = fp16_to_f32(w_bits);
            if !w_q.is_finite() || w_q <= 0.0 {
                return Err(VmError::InvalidControlDescriptor);
            }
            let h_div_w_bits = f32_to_fp16((h * crate::math::rcp_nr6_f64(f64::from(w_q))) as f32);
            if !fp16_bits_is_finite(h_div_w_bits) || fp16_to_f32(h_div_w_bits) <= 0.0 {
                return Err(VmError::InvalidControlDescriptor);
            }
            hdr.inv_seg_h[j] = F32::new(inv_h);
            hdr.pade_w_fp16[j] = U16::new(w_bits);
            hdr.h_div_w_fp16[j] = U16::new(h_div_w_bits);
        }
        Ok(hdr)
    }

    /// Helper constructing a validated [`AfarsCliqueHeaderWire`] (`arity` in `{2, 3}`).
    pub fn build_clique_header(
        ctrl_indices: &[u8],
        anchors: &[f32],
        pade_w_neg: &[f32],
        pade_w_pos: &[f32],
        cond_sw: Option<(u8, u16)>,
        term_start: u8,
        term_count: u8,
    ) -> Result<AfarsCliqueHeaderWire, VmError> {
        let arity = ctrl_indices.len();
        if (arity != 2 && arity != 3)
            || anchors.len() != arity
            || pade_w_neg.len() != arity
            || pade_w_pos.len() != arity
        {
            return Err(VmError::InvalidControlDescriptor);
        }
        let mut hdr = AfarsCliqueHeaderWire::new_zeroed();
        hdr.arity = arity as u8;
        if let Some((sw_ctrl, opt_mask)) = cond_sw {
            if sw_ctrl >= 16 || opt_mask == 0 {
                return Err(VmError::InvalidControlDescriptor);
            }
            hdr.cond_sw_ctrl = sw_ctrl;
            hdr.cond_sw_opt_mask = U16::new(opt_mask);
        } else {
            hdr.cond_sw_ctrl = AFARS_COND_SW_UNCONDITIONAL;
            hdr.cond_sw_opt_mask = U16::new(0);
        }
        hdr.term_start = term_start;
        hdr.term_count = term_count;
        for a in 0..arity {
            let ci = ctrl_indices[a];
            let anc = anchors[a];
            if ci >= 16 || !anc.is_finite() || !(-1.0..=1.0).contains(&anc) {
                return Err(VmError::InvalidControlDescriptor);
            }
            hdr.ctrl_indices[a] = ci;
            hdr.anchors[a] = F32::new(anc);
            let span_neg = f64::from(anc) - (-1.0_f64);
            let span_pos = 1.0_f64 - f64::from(anc);
            hdr.inv_span_neg[a] = F32::new(if span_neg > 1.0e-9 {
                crate::math::rcp_nr6_f64(span_neg) as f32
            } else {
                0.0
            });
            hdr.inv_span_pos[a] = F32::new(if span_pos > 1.0e-9 {
                crate::math::rcp_nr6_f64(span_pos) as f32
            } else {
                0.0
            });
            let wn = f32_to_fp16(pade_w_neg[a]);
            let wp = f32_to_fp16(pade_w_pos[a]);
            if !fp16_bits_is_finite(wn)
                || fp16_to_f32(wn) <= 0.0
                || !fp16_bits_is_finite(wp)
                || fp16_to_f32(wp) <= 0.0
            {
                return Err(VmError::InvalidControlDescriptor);
            }
            hdr.pade_w_neg_fp16[a] = U16::new(wn);
            hdr.pade_w_pos_fp16[a] = U16::new(wp);
        }
        Ok(hdr)
    }
}

/// Quantizes a `3 kHz` inertia coefficient `alpha_3k` to the nearest `LOG_INERTIA_ALPHA_3K_LUT` index.
#[must_use]
pub fn quantize_log_inertia_v5_q8(alpha_3k: f32) -> u8 {
    if !alpha_3k.is_finite() || alpha_3k <= LOG_INERTIA_ALPHA_3K_LUT[0] {
        return 0;
    }
    if alpha_3k >= 1.0 {
        return 255;
    }
    let mut best_q = 0_u8;
    let mut best_err = f32::MAX;
    for (q, &cand) in LOG_INERTIA_ALPHA_3K_LUT.iter().enumerate() {
        let err = (cand - alpha_3k).abs();
        if err < best_err {
            best_err = err;
            best_q = q as u8;
        }
    }
    best_q
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_afars_builders_and_effective_switch_ramp_defaults() {
        let mut wire = ControlBusAfarsV5Wire::inactive_default();
        assert_eq!(wire.effective_switch_ramp_frames(), 16);
        wire.hdr.switch_ramp_frames = 0;
        assert_eq!(wire.effective_switch_ramp_frames(), 16);
        wire.hdr.switch_ramp_frames = 48;
        assert_eq!(wire.effective_switch_ramp_frames(), 48);

        let curve = ControlBusAfarsV5Wire::build_curve_1d_header(
            2,
            &[-1.0, 0.0, 1.0],
            1,
            &[0.5, 2.0],
            Some((0, 0b10)),
            0,
            2,
        )
        .unwrap();
        assert_eq!(curve.cond_sw_ctrl, 0);
        assert_eq!(curve.cond_sw_opt_mask.get(), 0b10);
        assert!(
            ControlBusAfarsV5Wire::build_curve_1d_header(2, &[0.0, 0.0], 0, &[1.0], None, 0, 0)
                .is_err()
        );

        let cl3 = ControlBusAfarsV5Wire::build_clique_header(
            &[1, 2, 3],
            &[-1.0, 0.0, 1.0],
            &[1.0, 1.0, 1.0],
            &[1.0, 1.0, 1.0],
            Some((0, 0b01)),
            0,
            1,
        )
        .unwrap();
        assert_eq!(cl3.arity, 3);
        assert_eq!(cl3.inv_span_neg[0].get(), 0.0);
        assert_eq!(cl3.inv_span_pos[2].get(), 0.0);

        // Fail-closed error paths on builders, recompute_tier_target_ends, and quantize_log_inertia_v5_q8.
        assert!(
            ControlBusAfarsV5Wire::build_curve_1d_header(16, &[-1.0, 1.0], 0, &[1.0], None, 0, 0)
                .is_err()
        );
        assert!(
            ControlBusAfarsV5Wire::build_curve_1d_header(0, &[-1.0, 1.0], 2, &[1.0], None, 0, 0)
                .is_err()
        );
        assert!(
            ControlBusAfarsV5Wire::build_curve_1d_header(
                0,
                &[-1.0, 1.0],
                0,
                &[1.0],
                Some((16, 1)),
                0,
                0
            )
            .is_err()
        );
        assert!(
            ControlBusAfarsV5Wire::build_curve_1d_header(0, &[-1.0, 1.0], 0, &[0.0], None, 0, 0)
                .is_err()
        );
        assert!(
            ControlBusAfarsV5Wire::build_curve_1d_header(0, &[-2.0, 1.0], 0, &[1.0], None, 0, 0)
                .is_err()
        );
        assert!(
            ControlBusAfarsV5Wire::build_clique_header(&[0], &[0.0], &[1.0], &[1.0], None, 0, 0)
                .is_err()
        );
        assert!(
            ControlBusAfarsV5Wire::build_clique_header(
                &[0, 1],
                &[0.0, 0.0],
                &[1.0, 1.0],
                &[1.0, 1.0],
                Some((0, 0)),
                0,
                0
            )
            .is_err()
        );
        assert!(
            ControlBusAfarsV5Wire::build_clique_header(
                &[0, 16],
                &[0.0, 0.0],
                &[1.0, 1.0],
                &[1.0, 1.0],
                None,
                0,
                0
            )
            .is_err()
        );
        assert!(
            ControlBusAfarsV5Wire::build_clique_header(
                &[0, 1],
                &[0.0, 0.0],
                &[-1.0, 1.0],
                &[1.0, 1.0],
                None,
                0,
                0
            )
            .is_err()
        );
        let mut bad_te = ControlBusAfarsV5Wire::active_empty();
        bad_te.hdr.num_targets = 200;
        assert!(bad_te.recompute_tier_target_ends().is_err());
        bad_te.hdr.num_targets = 1;
        bad_te.target_ids[0] = U16::new(0);
        assert!(bad_te.recompute_tier_target_ends().is_err());

        assert_eq!(quantize_log_inertia_v5_q8(f32::NAN), 0);
        assert_eq!(quantize_log_inertia_v5_q8(0.0), 0);
        assert_eq!(quantize_log_inertia_v5_q8(1.0), 255);
        assert!(quantize_log_inertia_v5_q8(0.5) > 0 && quantize_log_inertia_v5_q8(0.5) < 255);
    }
}
