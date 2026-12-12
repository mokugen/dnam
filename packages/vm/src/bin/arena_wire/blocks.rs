//! Shared `zerocopy 0.8` `SONA v5.0` cell descriptor, `T_dense` early FIR, and `TransportQuad`
//! wire structs (`#![no_std]`, `!alloc`, `#![forbid(unsafe_code)]`, `ADR-0030`,
//! `ref[container.dnam.tensor-directory]`).

#![forbid(unsafe_code)]

use core::mem::{align_of, offset_of, size_of};

use zerocopy::byteorder::little_endian::{F32, U16, U32};
use zerocopy::{FromBytes, FromZeros, Immutable, IntoBytes, KnownLayout, Unaligned};

/// `16 B` `SONA v5.0` cell descriptor (`"SONA"`, `version_major = 5`, `version_minor = 0`,
/// `ref[container.dnam.load-validation]`).
#[repr(C)]
#[derive(
    Copy, Clone, Debug, Default, PartialEq, FromBytes, IntoBytes, KnownLayout, Immutable, Unaligned,
)]
pub struct SonaCellDescWire {
    /// Magic `"SONA"` (`*b"SONA"`).
    pub magic: [u8; 4],
    /// Format major (`5`).
    pub version_major: U16,
    /// Format minor (`0`).
    pub version_minor: U16,
    /// Cumulative present-tier bitmask (`0x01=Lite`, `0x03=Full`, `0x07=Pro`, `0x0F=Ultra`).
    pub tier_flags: U16,
    /// Canonical core oversampling base factor (`2` live `HB31_LIVE`; Master upgrades to `4`).
    pub oversample_factor: U16,
    /// Mirror of `SonaV5MetaAndPooledPQWire::sona_meta_flags`.
    pub cell_flags: U32,
}

const _: () = assert!(size_of::<SonaCellDescWire>() == 16);
const _: () = assert!(align_of::<SonaCellDescWire>() == 1);

/// `128 B` (`2 CL`) 16-tap stereo monic early FIR block (`T_dense` Full delta, `k >= 1`).
#[repr(C)]
#[derive(
    Copy, Clone, Debug, Default, PartialEq, FromBytes, IntoBytes, KnownLayout, Immutable, Unaligned,
)]
pub struct ConvolverFir16Wire {
    pub fir_l: [F32; 16],
    pub fir_r: [F32; 16],
}

const _: () = assert!(size_of::<ConvolverFir16Wire>() == 128);
const _: () = assert!(align_of::<ConvolverFir16Wire>() == 1);

/// `256 B` (`4 CL`) 32-tap stereo monic early FIR block (`T_dense` Lite & Ultra delta, `k >= 1`).
#[repr(C)]
#[derive(
    Copy, Clone, Debug, Default, PartialEq, FromBytes, IntoBytes, KnownLayout, Immutable, Unaligned,
)]
pub struct ConvolverFir32Wire {
    pub fir_l: [F32; 32],
    pub fir_r: [F32; 32],
}

const _: () = assert!(size_of::<ConvolverFir32Wire>() == 256);
const _: () = assert!(align_of::<ConvolverFir32Wire>() == 1);

/// `384 B` (`6 CL`) 48-tap stereo monic early FIR block (`T_dense` Pro delta, `k >= 1`).
#[repr(C)]
#[derive(
    Copy, Clone, Debug, PartialEq, FromBytes, IntoBytes, KnownLayout, Immutable, Unaligned,
)]
pub struct ConvolverFir48Wire {
    pub fir_l: [F32; 48],
    pub fir_r: [F32; 48],
}

impl Default for ConvolverFir48Wire {
    fn default() -> Self {
        Self::new_zeroed()
    }
}

const _: () = assert!(size_of::<ConvolverFir48Wire>() == 384);
const _: () = assert!(align_of::<ConvolverFir48Wire>() == 1);

/// `192 B` (`3 CL`) continuous-time `48 kHz`-normalized pooled `T_sparse_Mod` (`TransportQuad`)
/// wire block (`1` quad per tier = `[1, 2, 3, 4]` quads across `Lite..Ultra`).
#[repr(C)]
#[derive(
    Copy, Clone, Debug, Default, PartialEq, FromBytes, IntoBytes, KnownLayout, Immutable, Unaligned,
)]
pub struct TransportQuadWire {
    /// Base `48 kHz`-normalized fractional loop delays (`[4.0, max_tau]`).
    pub delay_samples: [F32; 4],
    /// Fractional grain ramp span lengths in `48 kHz` samples.
    pub ramp_spans_samples: [F32; 4],
    /// Bipolar loop feedback gain (`[-0.9990, +0.9990]`).
    pub g_loop: F32,
    /// Tank DC blocker pole (`[0.95, 0.999995]`).
    pub r_dc: F32,
    /// Tank HF damping pole (`[0.0, 0.9995]`).
    pub damp_pole: F32,
    /// LFO rate in Hz (`[0.0, 16.0]`).
    pub lfo_rate_hz: F32,
    /// Pitch/ramp frequency in Hz (`[-64.0, +64.0]`).
    pub ramp_rate_hz: F32,
    /// Reserved scalar slot (`0.0`, bytes `52..56`).
    pub reserved_52_56: F32,
    /// LFO delay-modulation depths (`fp16`).
    pub lfo_depths_fp16: [U16; 4],
    /// `Q0.16` initial LFO phase offsets.
    pub lfo_phase_off_q16: [U16; 4],
    /// `Q0.16` initial grain ramp phase offsets.
    pub ramp_phase_off_q16: [U16; 4],
    /// Per-lane tank input injection gains (`fp16`).
    pub input_gains_fp16: [U16; 4],
    /// Left wet tap gains (`fp16`).
    pub wet_tap_l_fp16: [U16; 4],
    /// Right wet tap gains (`fp16`).
    pub wet_tap_r_fp16: [U16; 4],
    /// Schroeder allpass coefficients (`[-0.75, 0.75]`, `fp16`).
    pub allpass_g_fp16: [U16; 4],
    /// Feedback scattering Givens angle `psi` (`fp16`).
    pub fb_psi_fp16: U16,
    /// Unified loop saturation ceiling `sigma_knee` (`[1e-3, 4.0]`, max `0x4400`, `fp16`).
    pub sigma_knee_fp16: U16,
    /// Continuous unitary freeze mix (`[0.0, 1.0]`, `fp16`).
    pub freeze_mix_fp16: U16,
    /// Grain crossfade window depth (`fp16`).
    pub window_depth_fp16: U16,
    /// Input/output scattering angle `psi` (`fp16`).
    pub scat_psi_fp16: U16,
    /// Integer Schroeder allpass delays at `48 kHz` (`u8[4]`).
    pub allpass_delays: [u8; 4],
    /// Flags (`bit 1 = ext_f32`).
    pub flags: u8,
    /// Reserved byte (`0`).
    pub reserved: u8,
    /// Extension (`128..136`): per-lane LFO rate multipliers (`fp16[4]`).
    pub lfo_rate_ratio_fp16: [U16; 4],
    /// Extension (`136..148`): causal lower-triangular series matrix `M_series` (`6 * fp16`).
    pub m_series_fp16: [U16; 6],
    /// Extension (`148..156`): per-lane tap feedback/crossfeed modulation (`fp16[4]`).
    pub m_tap_fp16: [U16; 4],
    /// Extension (`156..158`): passive feedback rotation parameter `alpha` (`fp16`).
    pub m_fb_alpha_fp16: U16,
    /// Extension (`158..160`): passive feedback parameter `beta` (`fp16`).
    pub m_fb_beta_fp16: U16,
    /// Extension (`160..162`): loop amplitude modulation depth (`fp16`).
    pub am_depth_fp16: U16,
    /// Extension (`162..164`): asymmetric even-harmonic saturation blend (`fp16`).
    pub eta_even_fp16: U16,
    /// Extension (`164..166`): sum-bus feedback coupling `alpha_sum_fb` (`fp16`).
    pub alpha_sum_fb_fp16: U16,
    /// Extension (`166..168`): orthonormal freeze crossmix `freeze_ortho_mix` (`fp16`).
    pub freeze_ortho_mix_fp16: U16,
    /// Extension (`168..170`): packed 4-bit per-lane `Op-T` LFO source selectors (`0 = local`,
    /// `1..=4 = ControlBus LFO 0..3`, `> 4` rejected; `ref[dsp.op-t.lfo.lane-binding]`).
    pub lfo_lane_src_packed: U16,
    /// Extension (`170..192`): reserved zero tail.
    pub reserved_v4_ext: [U16; 11],
}

const _: () = assert!(size_of::<TransportQuadWire>() == 192);
const _: () = assert!(align_of::<TransportQuadWire>() == 1);
const _: () = assert!(offset_of!(TransportQuadWire, lfo_rate_ratio_fp16) == 128);
const _: () = assert!(offset_of!(TransportQuadWire, m_series_fp16) == 136);
const _: () = assert!(offset_of!(TransportQuadWire, lfo_lane_src_packed) == 168);
const _: () = assert!(offset_of!(TransportQuadWire, reserved_v4_ext) == 170);
