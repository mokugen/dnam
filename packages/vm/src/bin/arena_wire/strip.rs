//! Declarative `zerocopy 0.8` wire structs for homogeneous `SONA v5.0`
//! `[L -> M -> D -> S] x 4 + [L_4 -> M_4 -> L_5]` atomic strips (`SonaV5AtomicStripWire`,
//! `2,624 B` = `41 x 64 B`, continuous-time SR-invariant `44.1..384 kHz`, `#![no_std]`, `!alloc`,
//! `#![forbid(unsafe_code)]`, `ADR-0030`, `ref[container.dnam.tensor-directory]`).

#![forbid(unsafe_code)]

use core::mem::{align_of, offset_of, size_of};

use dnam_kernels::{
    SONA_V5_CELLS_PER_STRIP, SONA_V5_FEATURES_PER_STRIP, SONA_V5_STAGES_L, SONA_V5_STAGES_M,
};
use zerocopy::byteorder::little_endian::{F32, U16};
use zerocopy::{FromBytes, FromZeros, Immutable, IntoBytes, KnownLayout, Unaligned};

use super::afars::AFARS_Z_HEAD_DIM;
use crate::math::f32_to_fp16;

/// Valid low-4-bit rectifier sign mask (`bits 0..=3`); upper bits `4..=15` must be zero.
pub const STRIP_RECT_SIGN_MASK_VALID: u16 = 0x000F;

/// Number of post-`S_3` modal biquads per channel in `[L_4 -> M_4 -> L_5]` (`4 + 4 = 8`).
pub const STRIP_POST_S3_MODAL_BIQUADS: usize = 8;

/// `72 B` continuous-time `L` (`TPT-SVF` + folded tone + causal `e_{c-1} -> L_c` + `P -> L`)
/// wire block for one strip stage (`L_0..L_5`, `ref[container.dnam.load-validation]`).
#[repr(C)]
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, FromBytes, IntoBytes, KnownLayout, Immutable, Unaligned,
)]
pub struct StripLStageWire {
    /// Continuous-time cutoff `log2(fc_hz)` across 4 lanes (`fc_hz` in `[10.0, 0.48 * f_{s,core}]`).
    pub log2_fc_hz: [F32; 4],
    /// Passive linear `TPT-SVF` damping `k` across 4 lanes (`[0.01, 8.0]`, `fp16`).
    pub k_fp16: [U16; 4],
    /// Folded 3-tap tone lowpass weight `c_lp` (`[-16.0, 16.0]`, unused on `L_5`, `fp16`).
    pub c_lp_fp16: [U16; 4],
    /// Folded 3-tap tone bandpass weight `c_bp` (`[-16.0, 16.0]`, unused on `L_5`, `fp16`).
    pub c_bp_fp16: [U16; 4],
    /// Folded 3-tap tone direct weight `c_u` (`[-16.0, 16.0]`, unused on `L_5`, `fp16`).
    pub c_u_fp16: [U16; 4],
    /// Causal `e_{c-1} -> L_c` cutoff octave modulation weight (`0` on `L_0`, `e_3` on `L_4..L_5`, `fp16`).
    pub env_w_g_fp16: [U16; 4],
    /// Causal `e_{c-1} -> L_c` passive damping modulation weight (`>= 0`, `0` on `L_0`, `fp16`).
    pub env_w_k_fp16: [U16; 4],
    /// Pooled `P -> L` carrier cutoff modulation depth (`fp16`).
    pub p_w_g_fp16: [U16; 4],
}

/// `36 B` stateless contractive `M` (`4x4` lane mixer + `ms_couple` stereo cross-feed) wire block
/// (`M_0..M_4`, including post-`S_3` modal coupling `M_4`).
#[repr(C)]
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, FromBytes, IntoBytes, KnownLayout, Immutable, Unaligned,
)]
pub struct StripMStageWire {
    /// Column-major contractive `4x4` lane matrix `cols_fp16[src][dst]` (`||M_c||_2 <= 1.0`, `fp16`).
    pub cols_fp16: [[U16; 4]; 4],
    /// Stereo M/S cross-feed coupling `ms_couple` (`[-1.0, 1.0]`, `0.0` enables 4-lane mono path, `fp16`).
    pub ms_couple_fp16: U16,
    /// Reserved alignment field (strictly `0`).
    pub reserved: U16,
}

/// `112 B` continuous-time `D` (bidirectional ballistic/signed-flux + `UnifiedLogKneeVca` +
/// `stereo_link` + `P -> D` + `b_dyn`) wire block (`D_0..D_3`).
#[repr(C)]
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, FromBytes, IntoBytes, KnownLayout, Immutable, Unaligned,
)]
pub struct StripDStageWire {
    /// Continuous-time attack decay rate `tau_atk_inv_hz >= 0.0` (`s^-1`, ZOH hydrated at cold load).
    pub tau_atk_inv_hz: [F32; 4],
    /// Continuous-time release decay rate `tau_rel_inv_hz >= 0.0` (`s^-1`, ZOH hydrated at cold load).
    pub tau_rel_inv_hz: [F32; 4],
    /// Signed-flux detector weight `beta_signed` (`fp16`).
    pub beta_signed_fp16: [U16; 4],
    /// Rectified envelope detector weight `beta_rect` (`fp16`).
    pub beta_rect_fp16: [U16; 4],
    /// Inter-channel stereo link blend (`[0.0, 1.0]`, `fp16`).
    pub stereo_link_fp16: [U16; 4],
    /// `UnifiedLogKneeVca` linear threshold `theta_lin` (`fp16`).
    pub vca_theta_lin_fp16: [U16; 4],
    /// `UnifiedLogKneeVca` soft-knee width `c_knee` (`fp16`).
    pub vca_c_knee_fp16: [U16; 4],
    /// `UnifiedLogKneeVca` log-domain scale `l_scale` (`fp16`).
    pub vca_l_scale_fp16: [U16; 4],
    /// `UnifiedLogKneeVca` bidirectional slope (`[-4.0, 4.0]`; `> 0` compression, `< 0` gating, `fp16`).
    pub vca_slope_fp16: [U16; 4],
    /// `UnifiedLogKneeVca` makeup gain `b_makeup` (`fp16`).
    pub vca_b_makeup_fp16: [U16; 4],
    /// Pooled `P -> D` AM/ring-mod depth (`fp16`).
    pub w_p_fp16: [U16; 4],
    /// Zero-at-silence dynamic bias weight `b_dyn` (`b_dyn * e`, `fp16`).
    pub b_dyn_fp16: [U16; 4],
}

/// `34 B` `S` (clamped `AlgADAA1(4096, NR3)` + `g_even` + `C^2` wavefolder + `lin_mix` + explicit
/// `u16` `rect_sign_mask`) wire block (`S_0..S_3`).
#[repr(C)]
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, FromBytes, IntoBytes, KnownLayout, Immutable, Unaligned,
)]
pub struct StripSStageWire {
    /// Pre-activation linear drive (`[-32.0, 32.0]`, `fp16`).
    pub drive_fp16: [U16; 4],
    /// Zero-DC even harmonic mix `g_even` (`b_0 == 0`, `fp16`).
    pub g_even_fp16: [U16; 4],
    /// Unsigned `C^2` wavefolder blend ratio `wf_mix` (`[0.0, 1.0]`, `fp16`).
    pub wf_mix_fp16: [U16; 4],
    /// Delay-matched linear bypass mix `lin_mix` (`[0.0, 1.0]`, `fp16`).
    pub lin_mix_fp16: [U16; 4],
    /// Explicit per-lane rectifier sign bitmask (`bits 0..=3`: `1 => -1.0`, `0 => +1.0`; upper bits `0`).
    pub rect_sign_mask: U16,
}

/// `2,624 B` (`41 x 64 B`) homogeneous `SONA v5.0` `[L -> M -> D -> S] x 4 + [L_4 -> M_4 -> L_5]`
/// atomic strip with causal 3-source Mid/Side Strip-Highway ingress `(u_in, s_core_<t, v_T)`,
/// reciprocal post-`S_3` modal gauge scale `post_s3_b_modal_f32[8]`, binary32 `W_ro_L/R[28]`
/// (`224 B`), per-`(stage, lane)` `z_stage` weights, and cold `fp16` `W_ro_head[8][2][28]`
/// (`896 B`, `ref[container.dnam.tensor-directory]`, `ref[sec.watermark.reciprocal-gauge]`).
#[repr(C)]
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, FromBytes, IntoBytes, KnownLayout, Immutable, Unaligned,
)]
pub struct SonaV5AtomicStripWire {
    /// Direct Mid input projection weights for `u_in` (`0.5 * (L + R)`, `8 B` `fp16`).
    pub w_in_mid_fp16: [U16; 4],
    /// Direct Side input projection weights for `u_in` (`0.5 * (L - R)`, `8 B` `fp16`).
    pub w_in_side_fp16: [U16; 4],
    /// Causal lower-tier Strip-Highway Mid projection weights for `s_core_<t` (`8 B` `fp16`).
    pub w_hwy_mid_fp16: [U16; 4],
    /// Causal lower-tier Strip-Highway Side projection weights for `s_core_<t` (`8 B` `fp16`).
    pub w_hwy_side_fp16: [U16; 4],
    /// Tier-causal `1x` `T` return Mid projection weights for `v_T` (`tau >= 4`, `8 B` `fp16`).
    pub w_vt_mid_fp16: [U16; 4],
    /// Tier-causal `1x` `T` return Side projection weights for `v_T` (`tau >= 4`, `8 B` `fp16`).
    pub w_vt_side_fp16: [U16; 4],
    /// Six `L` linear filter stages (`L_0..L_5`, `6 x 72 = 432 B`).
    pub stages_l: [StripLStageWire; SONA_V5_STAGES_L],
    /// Five `M` cross-lane mixing stages (`M_0..M_4`, `5 x 36 = 180 B`).
    pub stages_m: [StripMStageWire; SONA_V5_STAGES_M],
    /// Four `D` bidirectional dynamics/VCA stages (`D_0..D_3`, `4 x 112 = 448 B`).
    pub stages_d: [StripDStageWire; SONA_V5_CELLS_PER_STRIP],
    /// Four `S` static waveshaper stages (`S_0..S_3`, `4 x 34 = 136 B`).
    pub stages_s: [StripSStageWire; SONA_V5_CELLS_PER_STRIP],
    /// Reciprocal post-`S_3` `[L_4(0..4), L_5(0..4)]` modal excitation gauge factors
    /// (`32 B` `f32`, default `1.0`, `0.0` interpreted as `1.0`; `ref[sec.watermark.reciprocal-gauge]`).
    pub post_s3_b_modal_f32: [F32; STRIP_POST_S3_MODAL_BIQUADS],
    /// Binary32 base linear readout `[ch 0=L / 1=R][28 features]` (`224 B`, zero `fp16` cancellation).
    pub w_ro_lr_f32: [[F32; SONA_V5_FEATURES_PER_STRIP]; 2],
    /// Cold `fp16` per-`(stage, lane)` `z_stage` cutoff octave modulation weights (`48 B`).
    pub z_stage_l_g_fp16: [[U16; 4]; SONA_V5_STAGES_L],
    /// Cold `fp16` per-`(stage, lane)` `z_stage` damping modulation weights (`48 B`).
    pub z_stage_l_k_fp16: [[U16; 4]; SONA_V5_STAGES_L],
    /// Cold `fp16` per-`(cell, lane)` `z_stage` drive modulation weights (`32 B`).
    pub z_stage_s_drive_fp16: [[U16; 4]; SONA_V5_CELLS_PER_STRIP],
    /// Cold `fp16` per-`(cell, lane)` `z_stage` bias modulation weights (`32 B`).
    pub z_stage_d_bias_fp16: [[U16; 4]; SONA_V5_CELLS_PER_STRIP],
    /// Single unified cold `fp16` head readout basis `[mode 0..8][ch 0..2][feat 0..28]` (`896 B`).
    pub w_ro_head_fp16: [[[U16; SONA_V5_FEATURES_PER_STRIP]; 2]; AFARS_Z_HEAD_DIM],
    /// Rate-independent demagnetized `Play-ADAA1` coercive half-width `rho` (`{0} U [0.02, 4.0]`, `32 B` `fp16`).
    pub hyst_rho_fp16: [[U16; 4]; SONA_V5_CELLS_PER_STRIP],
    /// Rate-independent demagnetized `Play-ADAA1` hysteresis blend `eta` (`[0.0, 0.85]`, `32 B` `fp16`).
    pub hyst_eta_fp16: [[U16; 4]; SONA_V5_CELLS_PER_STRIP],
    /// Explicit zero padding aligning `SonaV5AtomicStripWire` to `2,624 B` (`41 x 64 B`).
    pub _pad_64: [u8; 4],
}

pub const STRIP_HIGHWAY_INGRESS_BYTES: usize = 48;
pub const STRIP_L_STAGE_BYTES: usize = 72;
pub const STRIP_M_STAGE_BYTES: usize = 36;
pub const STRIP_D_STAGE_BYTES: usize = 112;
pub const STRIP_S_STAGE_BYTES: usize = 34;
pub const STRIP_POST_S3_B_MODAL_BYTES: usize = STRIP_POST_S3_MODAL_BIQUADS * 4;
pub const SONA_V5_STRIP_WIRE_BYTES: usize = 2_624;

const _: () = assert!(size_of::<StripLStageWire>() == STRIP_L_STAGE_BYTES);
const _: () = assert!(size_of::<StripMStageWire>() == STRIP_M_STAGE_BYTES);
const _: () = assert!(size_of::<StripDStageWire>() == STRIP_D_STAGE_BYTES);
const _: () = assert!(size_of::<StripSStageWire>() == STRIP_S_STAGE_BYTES);
const _: () = assert!(size_of::<SonaV5AtomicStripWire>() == SONA_V5_STRIP_WIRE_BYTES);
const _: () = assert!(align_of::<SonaV5AtomicStripWire>() == 1);
const _: () = assert!(SONA_V5_STRIP_WIRE_BYTES.is_multiple_of(64));
const _: () = assert!(offset_of!(SonaV5AtomicStripWire, stages_l) == STRIP_HIGHWAY_INGRESS_BYTES);
const _: () = assert!(
    offset_of!(SonaV5AtomicStripWire, stages_m)
        == STRIP_HIGHWAY_INGRESS_BYTES + SONA_V5_STAGES_L * STRIP_L_STAGE_BYTES
);
const _: () = assert!(
    offset_of!(SonaV5AtomicStripWire, post_s3_b_modal_f32)
        == STRIP_HIGHWAY_INGRESS_BYTES
            + SONA_V5_STAGES_L * STRIP_L_STAGE_BYTES
            + SONA_V5_STAGES_M * STRIP_M_STAGE_BYTES
            + SONA_V5_CELLS_PER_STRIP * (STRIP_D_STAGE_BYTES + STRIP_S_STAGE_BYTES)
);
const _: () = assert!(offset_of!(SonaV5AtomicStripWire, post_s3_b_modal_f32) == 1_244);
const _: () = assert!(offset_of!(SonaV5AtomicStripWire, w_ro_lr_f32) == 1_276);
const _: () = assert!(offset_of!(SonaV5AtomicStripWire, z_stage_l_g_fp16) == 1_500);
const _: () = assert!(offset_of!(SonaV5AtomicStripWire, w_ro_head_fp16) == 1_660);
const _: () = assert!(offset_of!(SonaV5AtomicStripWire, hyst_rho_fp16) == 2_556);
const _: () = assert!(offset_of!(SonaV5AtomicStripWire, hyst_eta_fp16) == 2_588);
const _: () = assert!(offset_of!(SonaV5AtomicStripWire, _pad_64) == 2_620);

impl StripLStageWire {
    /// Returns a clean pass-through identity `L` stage (`fc = 1 kHz`, `k = 1/sqrt(2)`, `c_u = 1.0`).
    #[must_use]
    pub fn identity() -> Self {
        let mut s = Self::new_zeroed();
        // log2(1000.0) ~= 9.965784
        s.log2_fc_hz = [F32::new(9.965_784_f32); 4];
        s.k_fp16 = [U16::new(f32_to_fp16(core::f32::consts::FRAC_1_SQRT_2)); 4];
        s.c_u_fp16 = [U16::new(f32_to_fp16(1.0)); 4];
        s
    }
}

impl StripMStageWire {
    /// Returns an identity `4x4` mixing stage (`M = I_4`, `ms_couple = 0.0`).
    #[must_use]
    pub fn identity() -> Self {
        let mut s = Self::new_zeroed();
        let one = U16::new(f32_to_fp16(1.0));
        for i in 0..4 {
            s.cols_fp16[i][i] = one;
        }
        s
    }
}

impl StripDStageWire {
    /// Returns a neutral unity-gain `D` stage (`tau_inv = 0`, `slope = 0`, `b_makeup = 0`).
    #[must_use]
    pub fn identity() -> Self {
        let mut s = Self::new_zeroed();
        s.vca_theta_lin_fp16 = [U16::new(f32_to_fp16(1.0)); 4];
        s.vca_c_knee_fp16 = [U16::new(f32_to_fp16(1.0)); 4];
        s.vca_l_scale_fp16 = [U16::new(f32_to_fp16(1.0)); 4];
        s
    }
}

impl StripSStageWire {
    /// Returns a linear delay-matched `S` bypass stage (`drive = 0`, `lin_mix = 1.0`).
    #[must_use]
    pub fn identity() -> Self {
        let mut s = Self::new_zeroed();
        s.lin_mix_fp16 = [U16::new(f32_to_fp16(1.0)); 4];
        s
    }
}

impl SonaV5AtomicStripWire {
    /// Constructs a valid resting-identity `SonaV5AtomicStripWire` (`L = I, M = I, D = I, S = bypass`).
    #[must_use]
    pub fn identity() -> Self {
        let mut strip = Self::new_zeroed();
        strip.stages_l = [StripLStageWire::identity(); SONA_V5_STAGES_L];
        strip.stages_m = [StripMStageWire::identity(); SONA_V5_STAGES_M];
        strip.stages_d = [StripDStageWire::identity(); SONA_V5_CELLS_PER_STRIP];
        strip.stages_s = [StripSStageWire::identity(); SONA_V5_CELLS_PER_STRIP];
        strip.post_s3_b_modal_f32 = [F32::new(1.0); STRIP_POST_S3_MODAL_BIQUADS];
        strip
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sona_v5_atomic_strip_wire_layout_and_identity_roundtrip() {
        let strip = SonaV5AtomicStripWire::identity();
        let bytes = strip.as_bytes();
        assert_eq!(bytes.len(), SONA_V5_STRIP_WIRE_BYTES);
        assert_eq!(bytes.len() % 64, 0);
        let decoded = SonaV5AtomicStripWire::ref_from_bytes(bytes).unwrap();
        assert_eq!(decoded, &strip);
        assert_eq!(decoded._pad_64, [0; 4]);
        assert_eq!(decoded.hyst_rho_fp16, [[U16::new(0); 4]; 4]);
        assert_eq!(decoded.hyst_eta_fp16, [[U16::new(0); 4]; 4]);
        assert_eq!(decoded.stages_l.len(), 6);
        assert_eq!(decoded.stages_m.len(), 5);
        assert_eq!(decoded.w_ro_lr_f32[0].len(), 28);
        assert_eq!(decoded.post_s3_b_modal_f32[0].get(), 1.0);
        for m in &decoded.stages_m {
            assert_eq!(m.reserved.get(), 0);
            assert_eq!(m.cols_fp16[0][0].get(), f32_to_fp16(1.0));
            assert_eq!(m.cols_fp16[0][1].get(), 0);
        }
        for s in &decoded.stages_s {
            assert_eq!(s.rect_sign_mask.get() & !STRIP_RECT_SIGN_MASK_VALID, 0);
            assert_eq!(s.lin_mix_fp16[0].get(), f32_to_fp16(1.0));
        }
    }
}
