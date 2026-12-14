//! Declarative `zerocopy 0.8` continuous-time wire structs for pooled `P`, `Q`, unified `1x` `T`
//! temporal/sensory routing, and `[16, 32, 48, 64]` continuous-lag damped reflection banks
//! (`#![no_std]`, `!alloc`, `#![forbid(unsafe_code)]`, `ADR-0030`,
//! `ref[container.dnam.tensor-directory]`, `ref[dsp.op-t.routing.per-quad-and-series]`).

#![forbid(unsafe_code)]

use core::mem::{align_of, offset_of, size_of};

use zerocopy::byteorder::little_endian::{F32, U16, U32};
use zerocopy::{FromBytes, FromZeros, Immutable, IntoBytes, KnownLayout, Unaligned};

use super::blocks::SonaCellDescWire;
use crate::bin::header::SONA_CELL_MAGIC;

/// Canonical `SONA v5.0` cell descriptor major/minor versions.
pub const SONA_V5_CELL_VERSION_MAJOR: u16 = 5;
pub const SONA_V5_CELL_VERSION_MINOR: u16 = 0;

/// Canonical `SONA v5.0` pipeline feature flag (`pipeline_flags`).
pub const PIPE_CANONICAL_V5_SONA: u32 = 1 << 0;

/// Number of continuous-lag damped `1x` `T` reflection taps per tier bank (`16`; `[16, 32, 48, 64]` cum.).
pub const T_REFL_BANK_TAPS: usize = 16;

/// `32 B` pooled `Q` (`4`-FMA `C^1` Hermite staircase quantizer + `Q0.32` clocked ZOH) wire block
/// with pre-core / post-sum routing (`2 x fp16`, `ref[container.dnam.tensor-directory]`).
#[repr(C)]
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, FromBytes, IntoBytes, KnownLayout, Immutable, Unaligned,
)]
pub struct PooledQuantizerRouteWire {
    /// Bit-depth crush depth `gamma_bc` (`[0.0, 1.0]`).
    pub gamma_bc: F32,
    /// Continuous-time clocked ZOH sample rate in Hz (`0.0` = bypass, else `[10.0, 384_000.0]`).
    pub zoh_rate_hz: F32,
    /// Staircase quantizer wet blend `beta_q` (`[0.0, 16.0]`, `fp16`).
    pub beta_q_fp16: U16,
    /// Hermite smoothing curvature `kappa_h` (`[0.0, 1.0]`, `fp16`).
    pub kappa_h_fp16: U16,
    /// Pre-core `1x` quantizer blend weight (`[0.0, 1.0]`, `fp16`).
    pub pre_mix_fp16: U16,
    /// Post-sum `1x` quantizer blend weight (`[0.0, 1.0]`, `fp16`).
    pub post_mix_fp16: U16,
    /// Explicit zero padding aligning `PooledQuantizerRouteWire` to `32 B`.
    pub reserved: [u8; 16],
}

/// `96 B` unified `1x` `T` `v_T -> Strip` top-of-frame tap projection, `1x` `D_0` front sensory
/// detector/VCA configuration, and optional direct `u_in -> TransportQuad` injection block
/// (`ref[dsp.crossbar.top-of-frame]`, `ref[dsp.router.ballistic-envelope-bank]`).
#[repr(C)]
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, FromBytes, IntoBytes, KnownLayout, Immutable, Unaligned,
)]
pub struct UnifiedTemporalRouteWire {
    /// `16` transport line-to-`v_T` `[L, R]` top-of-frame routing weights (`64 B`, `fp16`).
    pub opt_to_lr_fp16: [[U16; 2]; 16],
    /// `4`-lane `1x` `D_0` front sensory detector Left input mix weights (`8 B`, `fp16`).
    pub sense_in_l_fp16: [U16; 4],
    /// `4`-lane `1x` `D_0` front sensory detector Right input mix weights (`8 B`, `fp16`).
    pub sense_in_r_fp16: [U16; 4],
    /// `1x` `D_0` front sensory VCA parameters `[alpha_48k, theta_lin, c_knee, l_scale, slope, b_makeup]`
    /// (`12 B`, `fp16`; `0-ULP` `1.0` pass-through when `slope == 0 && b_makeup == 0`).
    pub sense_vca_params_fp16: [U16; 6],
    /// Optional direct `1x` `u_in -> TransportQuad` injection weight (`[-2.0, 2.0]`, `fp16`,
    /// enabling pre-drive chorus/flanger/rotary modulated `v_T -> Strip` ingress).
    pub quad_uin_send_fp16: U16,
    /// Reserved alignment field (strictly `0`).
    pub reserved: U16,
}

/// `512 B` (`8 x 64 B`) Arena 0 leading metadata, dry `G_di`, pooled `P`, pooled `Q`, and
/// unified `1x` `T` / `D_0` routing block (`Arena 0 [0..512]`, `ref[container.dnam.tensor-directory]`).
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
    // --- CL 3..4: Pooled `Q` (`32 B`) + unified `1x` `T` / `D_0` routing (`96 B`) ---
    /// Pooled `Q` quantizer + clocked ZOH parameters and pre/post routing (`32 B`).
    pub quantizer: PooledQuantizerRouteWire,
    /// Unified `1x` `T` `v_T` tap routing and `1x` `D_0` front sensory block (`96 B`).
    pub temporal_route: UnifiedTemporalRouteWire,
    // --- CL 5..7: Reserved zero tail aligning `meta_and_pooled_pq` to exact `512 B` ---
    /// Explicit zero padding (`192 B`, strictly `0`).
    pub reserved_tail: [u8; 192],
}

/// `16 B` single continuous-lag damped `1x` `T` reflection tap descriptor (`AoS` helper).
#[repr(C)]
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, FromBytes, IntoBytes, KnownLayout, Immutable, Unaligned,
)]
pub struct TransportReflectionTapWire {
    /// Continuous-time `48 kHz`-normalized fractional reflection lag (`0.0` = inactive, or `>= 1.0`).
    pub delay_samples_48k: F32,
    /// Continuous-time one-pole damping cutoff `log2(fc_hz)` (`<= 0.0` = full-band bypass).
    pub damp_log2_fc_hz: F32,
    /// Left channel reflection tap gain (`binary32`, live Tardos carrier).
    pub gain_l_f32: F32,
    /// Right channel reflection tap gain (`binary32`, live Tardos carrier).
    pub gain_r_f32: F32,
}

/// `256 B` (`4 x 64 B`) SIMD-aligned Structure-of-Arrays continuous-lag damped `1x` `T` reflection
/// bank (`16` taps per tier, `[16, 32, 48, 64]` cumulative across `Lite..Ultra`,
/// `tau >= 1.0` host frame, `ref[container.dnam.tensor-directory]`, `ref[dsp.op-t.routing.per-quad-and-series]`).
#[repr(C)]
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, FromBytes, IntoBytes, KnownLayout, Immutable, Unaligned,
)]
pub struct TransportReflectionBank16Wire {
    /// Continuous-time `48 kHz`-normalized fractional reflection lags (`0.0` = inactive, else `>= 1.0`).
    pub delay_samples_48k: [F32; T_REFL_BANK_TAPS],
    /// Continuous-time one-pole damping cutoff `log2(fc_hz)` per tap (`<= 0.0` = full-band bypass).
    pub damp_log2_fc_hz: [F32; T_REFL_BANK_TAPS],
    /// Left channel reflection tap gains (`binary32`, offset `128..192`, live Tardos carrier).
    pub gain_l_f32: [F32; T_REFL_BANK_TAPS],
    /// Right channel reflection tap gains (`binary32`, offset `192..256`, live Tardos carrier).
    pub gain_r_f32: [F32; T_REFL_BANK_TAPS],
}

pub const POOLED_QUANTIZER_ROUTE_BYTES: usize = 32;
pub const UNIFIED_TEMPORAL_ROUTE_BYTES: usize = 96;
pub const SONA_V5_META_AND_POOLED_PQ_BYTES: usize = 512;
pub const TRANSPORT_REFLECTION_TAP_WIRE_BYTES: usize = 16;
pub const TRANSPORT_REFLECTION_BANK16_WIRE_BYTES: usize = 256;

const _: () = assert!(size_of::<PooledQuantizerRouteWire>() == POOLED_QUANTIZER_ROUTE_BYTES);
const _: () = assert!(size_of::<UnifiedTemporalRouteWire>() == UNIFIED_TEMPORAL_ROUTE_BYTES);
const _: () = assert!(size_of::<SonaV5MetaAndPooledPQWire>() == SONA_V5_META_AND_POOLED_PQ_BYTES);
const _: () =
    assert!(size_of::<TransportReflectionTapWire>() == TRANSPORT_REFLECTION_TAP_WIRE_BYTES);
const _: () =
    assert!(size_of::<TransportReflectionBank16Wire>() == TRANSPORT_REFLECTION_BANK16_WIRE_BYTES);
const _: () = assert!(align_of::<SonaV5MetaAndPooledPQWire>() == 1);
const _: () = assert!(align_of::<TransportReflectionBank16Wire>() == 1);
const _: () = assert!(SONA_V5_META_AND_POOLED_PQ_BYTES.is_multiple_of(64));
const _: () = assert!(TRANSPORT_REFLECTION_BANK16_WIRE_BYTES.is_multiple_of(64));
const _: () = assert!(offset_of!(SonaV5MetaAndPooledPQWire, op_p_fc_trk_log2_hz) == 64);
const _: () = assert!(offset_of!(SonaV5MetaAndPooledPQWire, quantizer) == 192);
const _: () = assert!(offset_of!(SonaV5MetaAndPooledPQWire, temporal_route) == 224);
const _: () = assert!(offset_of!(SonaV5MetaAndPooledPQWire, reserved_tail) == 320);
const _: () = assert!(offset_of!(TransportReflectionBank16Wire, gain_l_f32) == 128);
const _: () = assert!(offset_of!(TransportReflectionBank16Wire, gain_r_f32) == 192);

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
        meta.anti_zipper_ramp_scale = F32::new(0.25);
        meta
    }
}

impl TransportReflectionBank16Wire {
    /// Reads tap `idx in 0..16` as a [`TransportReflectionTapWire`].
    #[inline]
    #[must_use]
    pub const fn tap(&self, idx: usize) -> TransportReflectionTapWire {
        TransportReflectionTapWire {
            delay_samples_48k: self.delay_samples_48k[idx],
            damp_log2_fc_hz: self.damp_log2_fc_hz[idx],
            gain_l_f32: self.gain_l_f32[idx],
            gain_r_f32: self.gain_r_f32[idx],
        }
    }

    /// Writes `tap` into index `idx in 0..16`.
    #[inline]
    pub fn set_tap(&mut self, idx: usize, tap: TransportReflectionTapWire) {
        self.delay_samples_48k[idx] = tap.delay_samples_48k;
        self.damp_log2_fc_hz[idx] = tap.damp_log2_fc_hz;
        self.gain_l_f32[idx] = tap.gain_l_f32;
        self.gain_r_f32[idx] = tap.gain_r_f32;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_v5_meta_and_transport_reflection_bank16_wire_roundtrip() {
        let meta = SonaV5MetaAndPooledPQWire::default_v5();
        let dec_meta = SonaV5MetaAndPooledPQWire::ref_from_bytes(meta.as_bytes()).unwrap();
        assert_eq!(dec_meta, &meta);
        assert_eq!(dec_meta.cell_desc.version_major.get(), 5);
        assert_eq!(dec_meta.reserved_p, [0; 44]);
        assert_eq!(dec_meta.reserved_tail, [0; 192]);
        assert_eq!(dec_meta.temporal_route.reserved.get(), 0);

        let mut refl = TransportReflectionBank16Wire::new_zeroed();
        refl.set_tap(
            3,
            TransportReflectionTapWire {
                delay_samples_48k: F32::new(12.5),
                damp_log2_fc_hz: F32::new(12.0),
                gain_l_f32: F32::new(0.25),
                gain_r_f32: F32::new(-0.125),
            },
        );
        let dec_refl = TransportReflectionBank16Wire::ref_from_bytes(refl.as_bytes()).unwrap();
        assert_eq!(dec_refl, &refl);
        assert_eq!(dec_refl.tap(3).delay_samples_48k.get(), 12.5);
        assert_eq!(dec_refl.tap(3).gain_l_f32.get(), 0.25);
    }
}
