//! Declarative `zerocopy 0.8` continuous-time wire structs for pooled `P`, `Q`, `T` node routing,
//! All-Pass-Chained `L_modal` biquad quads, and cascaded `T_sparse_ER` reflection banks
//! (`#![no_std]`, `!alloc`, `#![forbid(unsafe_code)]`, `ADR-0030`, `ref[container.dnam.tensor-directory]`).

#![forbid(unsafe_code)]

use core::mem::{align_of, offset_of, size_of};

use zerocopy::byteorder::little_endian::{F32, U16, U32};
use zerocopy::{FromBytes, FromZeros, Immutable, IntoBytes, KnownLayout, Unaligned};

use super::blocks::SonaCellDescWire;
use crate::bin::header::SONA_CELL_MAGIC;
use crate::math::f32_to_fp16;

/// Canonical `SONA v5.0` cell descriptor major/minor versions.
pub const SONA_V5_CELL_VERSION_MAJOR: u16 = 5;
pub const SONA_V5_CELL_VERSION_MINOR: u16 = 0;

/// Canonical `SONA v5.0` pipeline feature flag (`pipeline_flags`).
pub const PIPE_CANONICAL_V5_SONA: u32 = 1 << 0;

/// Minimum admissible `Node 1` mid-strip feedback delay in `48 kHz` samples (`tau_fb >= 64`).
pub const NODE1_MIN_TAU_FB_48K: f32 = 64.0;

/// `32 B` pooled `Q` (4-FMA `C^1` Hermite staircase quantizer + `Q0.32` clocked ZOH) wire block
/// with `Node 0` / `Node 2` routing (`2 x fp16`, `ref[container.dnam.tensor-directory]`).
#[repr(C)]
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, FromBytes, IntoBytes, KnownLayout, Immutable, Unaligned,
)]
pub struct PooledQuantizerRouteWire {
    /// Bit-depth crush depth `gamma_bc` (`[0.0, 1.0]`).
    pub gamma_bc: F32,
    /// Continuous-time clocked ZOH sample rate in Hz (`0.0` = bypass, else `[10.0, 384_000.0]`).
    pub zoh_rate_hz: F32,
    /// Staircase quantizer wet blend `beta_q` (`[0.0, 1.0]`, `fp16`).
    pub beta_q_fp16: U16,
    /// Hermite smoothing curvature `kappa_h` (`[0.0, 1.0]`, `fp16`).
    pub kappa_h_fp16: U16,
    /// `Node 0` pre-core quantizer send/blend weight (`[0.0, 1.0]`, `fp16`).
    pub node0_mix_fp16: U16,
    /// `Node 2` post-core quantizer send/blend weight (`[0.0, 1.0]`, `fp16`).
    pub node2_mix_fp16: U16,
    /// Explicit zero padding aligning `PooledQuantizerRouteWire` to `32 B`.
    pub reserved: [u8; 16],
}

/// `96 B` stage-addressable pooled `T` temporal routing block (`Node 0` pre-core, `Node 1`
/// mid-strip `tau_fb >= 64` gated 2Ch HB crossing, `Node 2` post-core wet + `opt_to_lr`).
#[repr(C)]
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, FromBytes, IntoBytes, KnownLayout, Immutable, Unaligned,
)]
pub struct StageTemporalNodeRouteWire {
    /// `Node 0` pre-core temporal send gain `[L, R]` (`fp16`).
    pub node0_send_lr_fp16: [U16; 2],
    /// `Node 0` pre-core temporal return gain `[L, R]` (`fp16`).
    pub node0_ret_lr_fp16: [U16; 2],
    /// `Node 1` mid-strip feedback send gain `[L, R]` (`fp16`).
    pub node1_send_lr_fp16: [U16; 2],
    /// `Node 1` mid-strip feedback return gain `[L, R]` (`fp16`).
    pub node1_ret_lr_fp16: [U16; 2],
    /// `Node 1` continuous-time `48 kHz`-normalized feedback lag (`0.0` = inactive, or `>= 64.0`).
    pub node1_tau_fb_48k: F32,
    /// `Node 1` feedback loop gain (`[-0.999, 0.999]`, `fp16`).
    pub node1_fb_gain_fp16: U16,
    /// `Node 2` wet tank output scale (`[-4.0, 4.0]`, `fp16`).
    pub node2_wet_scale_fp16: U16,
    /// `16` transport line-to-output `[L, R]` routing weights (`64 B`, `fp16`).
    pub opt_to_lr_fp16: [[U16; 2]; 16],
    /// Explicit zero padding aligning `StageTemporalNodeRouteWire` to `96 B`.
    pub reserved: [u8; 8],
}

/// `512 B` (`8 x 64 B`) Arena 0 leading metadata, dry `G_di`, pooled `P`, pooled `Q`, and
/// stage-addressable `T` node routing block (`Arena 0 [0..512]`, `ref[container.dnam.tensor-directory]`).
#[repr(C)]
#[derive(
    Clone, Copy, Debug, PartialEq, FromBytes, IntoBytes, KnownLayout, Immutable, Unaligned,
)]
pub struct SonaV5MetaAndPooledPQWire {
    /// `16 B` `SONA v5.0` cell descriptor (`"SONA"`, `version_major = 5`, `version_minor = 0`).
    pub cell_desc: SonaCellDescWire,
    /// Active pipeline feature bitmask (`PIPE_CANONICAL_V5_SONA`).
    pub pipeline_flags: U32,
    /// Active metadata flags (`SONA_META_*`).
    pub sona_meta_flags: U32,
    /// Per-tier output loudness trim `[Lite, Full, Pro, Ultra]` (`[0.0625, 16.0]`, fallback `1.0`).
    pub tier_gain_trim: [F32; 4],
    /// Direct dry bypass gains `G_di[L, R]` (`[-16.0, 16.0]`, fallback `0.0`).
    pub g_di_lr: [F32; 2],
    /// Reserved header alignment bytes (`16 B`, strictly `0` -> CL 1 starts at byte `64`).
    pub reserved_hdr: [u8; 16],
    // --- CL 1..2: Pooled `P` continuous-time carrier & sub-octave bus (`128 B`) ---
    /// Pooled `P` pitch-tracker LPF cutoff `log2(fc_trk_hz)` (prewarped at cold load).
    pub op_p_fc_trk_log2_hz: F32,
    /// Pooled `P` `-1` octave sub-harmonic blend (`fp16`).
    pub op_p_alpha_oct_fp16: U16,
    /// Pooled `P` `-2` octave sub-harmonic blend (`fp16`).
    pub op_p_beta_oc2_fp16: U16,
    /// Pooled `P` stereo carrier blend (`fp16`).
    pub op_p_stereo_mix_fp16: U16,
    /// Pooled `P` sub-band mix (`fp16`).
    pub op_p_sub_band_mix_fp16: U16,
    /// Four `Q0.32` pooled carrier oscillator base frequencies in Hz (`[-0.49 * f_s, +0.49 * f_s]`).
    pub phasor_freq_hz: [F32; 4],
    /// Four `Q0.32` pooled carrier initial phase offsets.
    pub phasor_init_phase_q32: [U32; 4],
    /// Four stereo phase offsets for the pooled carrier oscillators (`fp16`).
    pub phasor_stereo_phase_fp16: [U16; 4],
    /// `3 x 4` pooled `P` carrier basis weights (`24 B`, `fp16`).
    pub carrier_basis_w_fp16: [[U16; 4]; 3],
    /// Pooled `P` / `T` crossbar operator gains (`4 B`, `fp16`).
    pub crossbar_op_gains_fp16: [U16; 2],
    /// Control plane anti-zipper ramp scale (`(0.0, 1.0]`).
    pub anti_zipper_ramp_scale: F32,
    /// Reserved zero bytes inside pooled `P` block (`44 B`, strictly `0`).
    pub reserved_p: [u8; 44],
    // --- CL 3..4: Pooled `Q` (`32 B`) + `T` stage node routing (`96 B`) ---
    /// Pooled `Q` quantizer + clocked ZOH parameters and `Node 0` / `Node 2` routing (`32 B`).
    pub quantizer: PooledQuantizerRouteWire,
    /// Stage-addressable pooled `T` `Node 0` / `Node 1` / `Node 2` routing block (`96 B`).
    pub temporal_route: StageTemporalNodeRouteWire,
    // --- CL 5..7: Reserved zero tail aligning `meta_and_pooled_pq` to exact `512 B` ---
    /// Explicit zero padding (`192 B`, strictly `0`).
    pub reserved_tail: [u8; 192],
}

/// `128 B` (`2 x 64 B`) continuous-time All-Pass-Chained ZDF `TPT-SVF` modal biquad quad
/// (`L_modal`; `2` quads = `8` biquads per tier, `[8, 16, 24, 32]` cumulative across `Lite..Ultra`).
#[repr(C)]
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, FromBytes, IntoBytes, KnownLayout, Immutable, Unaligned,
)]
pub struct LModalSvfQuadWire {
    /// Continuous-time modal resonance cutoff `log2(fc_hz)` across 4 biquads (prewarped at load).
    pub log2_fc_hz: [F32; 4],
    /// Passive linear `TPT-SVF` damping `k` across 4 biquads (`[0.01, 8.0]`, `fp16`).
    pub k_fp16: [U16; 4],
    /// `48 kHz`-normalized onset delay per biquad in samples.
    pub onset_delay_samp_48k: [U16; 4],
    /// Stereo cross-coupling weight `c_cross` (`[-1.0, 1.0]`, `fp16`).
    pub c_cross_fp16: [U16; 4],
    /// Input excitation scale `b_gamma` (`binary32`, reciprocal gauge-covariant with readouts).
    pub b_gamma: [F32; 4],
    /// Binary32 lowpass Left readout weights (live Role B Tardos carrier).
    pub w_lp_l: [F32; 4],
    /// Binary32 lowpass Right readout weights.
    pub w_lp_r: [F32; 4],
    /// Binary32 bandpass Left readout weights.
    pub w_bp_l: [F32; 4],
    /// Binary32 bandpass Right readout weights.
    pub w_bp_r: [F32; 4],
    /// Explicit zero padding aligning `LModalSvfQuadWire` to `128 B` (`2 x 64 B`).
    pub _pad_64: [u8; 8],
}

/// `128 B` (`2 x 64 B`) cascaded early-reflection bank (`T_sparse_ER`: `8` taps per tier,
/// `[8, 16, 24, 32]` cumulative across `Lite..Ultra`).
#[repr(C)]
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, FromBytes, IntoBytes, KnownLayout, Immutable, Unaligned,
)]
pub struct SparseErBank8Wire {
    /// Continuous-time `48 kHz`-normalized fractional reflection lags (`>= 0.0`, `0.0` = inactive).
    pub delay_samples_48k: [F32; 8],
    /// Left channel reflection tap gains (`binary32`).
    pub gain_l_f32: [F32; 8],
    /// Right channel reflection tap gains (`binary32`).
    pub gain_r_f32: [F32; 8],
    /// Continuous-time one-pole damping cutoff `log2(fc_hz)` per tap (`0.0` = full-band).
    pub damp_log2_fc_hz: [F32; 8],
}

pub const POOLED_QUANTIZER_ROUTE_BYTES: usize = 32;
pub const STAGE_TEMPORAL_NODE_ROUTE_BYTES: usize = 96;
pub const SONA_V5_META_AND_POOLED_PQ_BYTES: usize = 512;
pub const L_MODAL_SVF_QUAD_WIRE_BYTES: usize = 128;
pub const SPARSE_ER_BANK8_WIRE_BYTES: usize = 128;

const _: () = assert!(size_of::<PooledQuantizerRouteWire>() == POOLED_QUANTIZER_ROUTE_BYTES);
const _: () = assert!(size_of::<StageTemporalNodeRouteWire>() == STAGE_TEMPORAL_NODE_ROUTE_BYTES);
const _: () = assert!(size_of::<SonaV5MetaAndPooledPQWire>() == SONA_V5_META_AND_POOLED_PQ_BYTES);
const _: () = assert!(size_of::<LModalSvfQuadWire>() == L_MODAL_SVF_QUAD_WIRE_BYTES);
const _: () = assert!(size_of::<SparseErBank8Wire>() == SPARSE_ER_BANK8_WIRE_BYTES);
const _: () = assert!(align_of::<SonaV5MetaAndPooledPQWire>() == 1);
const _: () = assert!(align_of::<LModalSvfQuadWire>() == 1);
const _: () = assert!(align_of::<SparseErBank8Wire>() == 1);
const _: () = assert!(SONA_V5_META_AND_POOLED_PQ_BYTES.is_multiple_of(64));
const _: () = assert!(L_MODAL_SVF_QUAD_WIRE_BYTES.is_multiple_of(64));
const _: () = assert!(SPARSE_ER_BANK8_WIRE_BYTES.is_multiple_of(64));
const _: () = assert!(offset_of!(SonaV5MetaAndPooledPQWire, op_p_fc_trk_log2_hz) == 64);
const _: () = assert!(offset_of!(SonaV5MetaAndPooledPQWire, quantizer) == 192);
const _: () = assert!(offset_of!(SonaV5MetaAndPooledPQWire, temporal_route) == 224);
const _: () = assert!(offset_of!(SonaV5MetaAndPooledPQWire, reserved_tail) == 320);

impl SonaV5MetaAndPooledPQWire {
    /// Constructs a valid default `SONA v5.0` metadata and pooled `{P, Q, T}` block.
    #[must_use]
    pub fn default_v5() -> Self {
        let mut meta = Self::new_zeroed();
        meta.cell_desc.magic = SONA_CELL_MAGIC;
        meta.cell_desc.version_major = U16::new(SONA_V5_CELL_VERSION_MAJOR);
        meta.cell_desc.version_minor = U16::new(SONA_V5_CELL_VERSION_MINOR);
        meta.cell_desc.tier_flags = U16::new(1);
        meta.cell_desc.oversample_factor = U16::new(2);
        meta.pipeline_flags = U32::new(PIPE_CANONICAL_V5_SONA);
        meta.tier_gain_trim = [F32::new(1.0); 4];
        meta.op_p_fc_trk_log2_hz = F32::new(7.643_856); // log2(200 Hz)
        meta.anti_zipper_ramp_scale = F32::new(0.0625);
        meta.temporal_route.node2_wet_scale_fp16 = U16::new(f32_to_fp16(1.0));
        meta
    }
}

impl LModalSvfQuadWire {
    /// Returns a zero-output, stable-pole default `L_modal` quad (`fc = 1 kHz`, `k = 1/sqrt(2)`).
    #[must_use]
    pub fn neutral() -> Self {
        let mut q = Self::new_zeroed();
        q.log2_fc_hz = [F32::new(9.965_784_f32); 4];
        q.k_fp16 = [U16::new(f32_to_fp16(core::f32::consts::FRAC_1_SQRT_2)); 4];
        q
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_v5_meta_lmodal_and_sparse_er_wire_roundtrip() {
        let meta = SonaV5MetaAndPooledPQWire::default_v5();
        let dec_meta = SonaV5MetaAndPooledPQWire::ref_from_bytes(meta.as_bytes()).unwrap();
        assert_eq!(dec_meta, &meta);
        assert_eq!(dec_meta.cell_desc.version_major.get(), 5);
        assert_eq!(dec_meta.reserved_p, [0; 44]);
        assert_eq!(dec_meta.reserved_tail, [0; 192]);

        let modal = LModalSvfQuadWire::neutral();
        let dec_modal = LModalSvfQuadWire::ref_from_bytes(modal.as_bytes()).unwrap();
        assert_eq!(dec_modal, &modal);
        assert_eq!(dec_modal._pad_64, [0; 8]);

        let er = SparseErBank8Wire::new_zeroed();
        let dec_er = SparseErBank8Wire::ref_from_bytes(er.as_bytes()).unwrap();
        assert_eq!(dec_er, &er);
    }
}
