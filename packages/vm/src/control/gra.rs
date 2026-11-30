//! Deterministic `ControlBus v4 (GRA)` (`Gated Rational Attention`) runtime operators,
//! compile-time `1.5-Entmax` lookup tables, and `O(P + M)` convex-hull BIBO verifier
//! (`#![no_std]`, `!alloc`, `#![forbid(unsafe_code)]`, zero `FDIV`/`FSQRT`/`IDIV`/`libm`).

#![forbid(unsafe_code)]

pub mod bibo;
pub mod entmax;
pub mod eval;

use crate::math::{clamp_finite_f32, exp2_signed_oct_f32};
use crate::types::Tier;

pub use bibo::{
    GraBiboReportF32, GraStageTargetBoundsF32, audit_gra_bibo_hull_12ch_f32,
    audit_gra_bibo_hull_f32, quad_lfo_q2_bounds,
};
pub use entmax::{
    GRA_MAX_M, INV_K_F32, SORT_NET_8, SORT_NET_16, canonicalize_zero_f32, entmax15_forward_f32,
};
pub use eval::{
    GraDynGateWeights, GraOutputsF32, GraStaticCache, GraWeights, eval_gra_dynamic_stage,
    eval_gra_dynamic_stage_12ch, eval_gra_forward_cached, eval_gra_static_stages, sigma_poly_f32,
};

/// `32` base `stage_targets` slots (`slot 31` carries Left differential stereo AM delta).
pub const STAGE_TARGET_SLOTS_COUNT: usize = 32;
/// Maximum `GRA` latent dimension (`Ultra` uses `D = 16`, `Lite..Pro` use `D = 8`).
pub const GRA_MAX_D: usize = 16;
/// Maximum `GRA` SwiGLU hidden width (`Ultra` uses `H = 16`, `Lite..Pro` use `H = 8`).
pub const GRA_MAX_H: usize = 16;
/// Maximum `GRA` Padé denominator group count (`Ultra` uses `R = 8`, `Lite..Pro` use `R = 4`).
pub const GRA_MAX_R_PADE: usize = 8;
/// Maximum unrotated `CP1` basis width fed into `GRA` (`<= 32`).
pub const GRA_MAX_XI: usize = 32;
/// Stage latent vector dimension (`z_stage[0..8]`).
pub const GRA_Z_STAGE_DIM: usize = 8;
/// Unrotated readout head coordinates (`z_head[4..8]`; `[0..4]` stay `SO(4)` gauge-covariant).
pub const GRA_Z_HEAD_UNROTATED_DIM: usize = 4;
/// Number of lower-triangular `g_edge[0..6]` inter-block routing gates.
pub const GRA_NUM_EDGES: usize = 6;
/// Number of `op_t_q[0..16]` per-quad `Op-T` modulation slots.
pub const GRA_NUM_OP_T_MODS: usize = 16;
/// Flat `GRA` output vector length: `32 + 1 (slot31_r) + 8 (z_stage) + 4 (z_head[4..8]) + 6 (g_edge) + 16 (op_t_q) = 67`.
pub const GRA_OUT_DELTA_DIM: usize = STAGE_TARGET_SLOTS_COUNT
    + 1
    + GRA_Z_STAGE_DIM
    + GRA_Z_HEAD_UNROTATED_DIM
    + GRA_NUM_EDGES
    + GRA_NUM_OP_T_MODS;
/// Legacy Stage 4 dynamic target row count (`stage_targets[0..32] + slot31_r + z_stage[0..8] = 41`).
pub const GRA_LEGACY_DYN_WIRE_SLOTS: usize = STAGE_TARGET_SLOTS_COUNT + 1 + GRA_Z_STAGE_DIM;
/// Wire-active Stage 4 dynamic target row count across the full `67`-delta vector
/// (`stage_targets[0..32] + slot31_r + z_stage[0..8] + z_head[4..8] + g_edge[0..6] + op_t_q[0..16] = 67`).
pub const GRA_DYN_WIRE_SLOTS: usize = GRA_OUT_DELTA_DIM;
/// Full micro-ramp target vector length (`67` GRA deltas + `4` `SO(4)` `z_head[0..4]` = `71`).
pub const GRA_RAMP_VEC_LEN: usize = GRA_OUT_DELTA_DIM + 4;
/// `16`-byte aligned micro-ramp storage lane count (`72` floats = `18 x 4` SIMD lanes).
pub const GRA_RAMP_ALIGNED_LEN: usize = 72;

pub const PADE_DEN_MIN: f32 = -0.75;
pub const PADE_DEN_MAX: f32 = 7.0;
pub const TRUST_RAD_MIN: f32 = 0.01;
pub const TRUST_RAD_MAX: f32 = 16.0;
pub const ANCHOR_MARGIN_MIN: f32 = 1.0;
pub const ANCHOR_MARGIN_MAX: f32 = 16.0;

const _: () = assert!(GRA_OUT_DELTA_DIM == 67);
const _: () = assert!(GRA_LEGACY_DYN_WIRE_SLOTS == 41);
const _: () = assert!(GRA_DYN_WIRE_SLOTS == 67);
const _: () = assert!(GRA_RAMP_VEC_LEN == 71);
const _: () = assert!(GRA_RAMP_ALIGNED_LEN == 72 && GRA_RAMP_ALIGNED_LEN.is_multiple_of(4));
const _: () = assert!(1.0_f32 + PADE_DEN_MIN >= 0.25_f32);

/// Tier-matched `ControlBus v4 (GRA)` capacity profile.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GraTierProfile {
    Lite = 0,
    Full = 1,
    Pro = 2,
    Ultra = 3,
}

impl GraTierProfile {
    /// Converts runtime [`Tier`] to [`GraTierProfile`].
    #[inline]
    #[must_use]
    pub const fn from_tier(tier: Tier) -> Self {
        match tier {
            Tier::Lite => Self::Lite,
            Tier::Full => Self::Full,
            Tier::Pro => Self::Pro,
            Tier::Ultra => Self::Ultra,
        }
    }

    /// Parses wire profile code (`0..=3`), returning `None` on invalid codes.
    #[inline]
    #[must_use]
    pub const fn from_u8(code: u8) -> Option<Self> {
        match code {
            0 => Some(Self::Lite),
            1 => Some(Self::Full),
            2 => Some(Self::Pro),
            3 => Some(Self::Ultra),
            _ => None,
        }
    }

    /// Returns `(D, H, M, R_pade)` for the profile (`Lite..Pro => (8,8,8,4)`, `Ultra => (16,16,16,8)`).
    #[inline]
    #[must_use]
    pub const fn dims(self) -> (usize, usize, usize, usize) {
        match self {
            Self::Lite | Self::Full | Self::Pro => (8, 8, 8, 4),
            Self::Ultra => (16, 16, 16, 8),
        }
    }

    /// Maps prototype index `m` to shared `Padé-[1/1]` denominator group `r(m) = m % R_pade`
    /// using zero-`IDIV` bitmasking (`R_pade in {4, 8}`).
    #[inline]
    #[must_use]
    pub const fn pade_group(self, m_idx: usize) -> usize {
        let (_, _, _, r_pade) = self.dims();
        m_idx & (r_pade - 1)
    }
}

/// Base `GRA` parameter storage for `Lite | Full | Pro` tiers (`D=8, H=8, M=8, R=4`).
pub type GraBaseWeights = GraWeights<8, 8, 8, 4>;
/// Ultra `GRA` parameter storage for `Tier::Ultra` (`D=16, H=16, M=16, R=8`).
pub type GraUltraWeights = GraWeights<16, 16, 16, 8>;

/// Converts `slot 31 L/R` stereo differential AM octave deltas (`[-4.0, +4.0]`) into positive
/// linear gains (`[0.0625, 16.0]`, exact `1.0` at `+0.0` `StarCenter`).
#[inline(always)]
#[must_use]
pub fn eval_slot31_stereo_am_gains(slot31_lr: [f32; 2]) -> [f32; 2] {
    [
        exp2_signed_oct_f32(clamp_finite_f32(slot31_lr[0], -4.0, 4.0, 0.0)),
        exp2_signed_oct_f32(clamp_finite_f32(slot31_lr[1], -4.0, 4.0, 0.0)),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_gra_profile_dims_and_slot31_identity_gains() {
        assert_eq!(GraTierProfile::Lite.dims(), (8, 8, 8, 4));
        assert_eq!(GraTierProfile::Full.dims(), (8, 8, 8, 4));
        assert_eq!(GraTierProfile::Pro.dims(), (8, 8, 8, 4));
        assert_eq!(GraTierProfile::Ultra.dims(), (16, 16, 16, 8));
        for m in 0..8 {
            assert_eq!(GraTierProfile::Lite.pade_group(m), m % 4);
            assert_eq!(GraTierProfile::Full.pade_group(m), m % 4);
            assert_eq!(GraTierProfile::Pro.pade_group(m), m % 4);
        }
        for m in 0..16 {
            assert_eq!(GraTierProfile::Ultra.pade_group(m), m % 8);
        }
        assert_eq!(eval_slot31_stereo_am_gains([0.0, 0.0]), [1.0, 1.0]);
        assert_eq!(eval_slot31_stereo_am_gains([1.0, -1.0]), [2.0, 0.5]);
        assert_eq!(eval_slot31_stereo_am_gains([99.0, -99.0]), [16.0, 0.0625]);
    }
}
