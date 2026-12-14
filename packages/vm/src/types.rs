//! Core execution types (`Tier`, `SonaTier`, `CacheLine64`, `ColdBuf`, `ColdSlice`, `VmError`,
//! and `FtzDazGuard`).

#[forbid(unsafe_code)]
pub mod cold_buf;
#[forbid(unsafe_code)]
pub mod error;
#[allow(unsafe_code)]
mod fp_env;

pub use cold_buf::{ColdBuf, ColdSlice};
pub use error::VmError;
pub use fp_env::FtzDazGuard;

use core::mem::{align_of, size_of};

use dnam_kernels::{
    FULL_SPEC, FULL_V5_SPEC, LITE_SPEC, LITE_V5_SPEC, PRO_SPEC, PRO_V5_SPEC, SonaTierSpec,
    SonaV5TierSpec, ULTRA_SPEC, ULTRA_V5_SPEC,
};
use zerocopy::{FromBytes, Immutable, IntoBytes, KnownLayout};

/// Slimmable `SONA v5.0` execution tier (`Lite`, `Full`, `Pro`, or `Ultra`).
#[forbid(unsafe_code)]
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Tier {
    /// `Lite`: `1` atomic strip, `16` `1x` `T` reflections, `4` tank lines, `15,552 B` (`243` CL).
    Lite = 0,
    /// `Full`: `2` atomic strips, `32` `1x` `T` reflections, `8` tank lines, `18,624 B` (`291` CL).
    Full = 1,
    /// `Pro`: `4` atomic strips, `48` `1x` `T` reflections, `12` tank lines, `24,320 B` (`380` CL).
    Pro = 2,
    /// `Ultra`: `8` atomic strips, `64` `1x` `T` reflections, `16` tank lines, `35,264 B` (`551` CL).
    Ultra = 3,
}

/// Canonical `SONA` tier alias exported at the VM root.
pub type SonaTier = Tier;

#[forbid(unsafe_code)]
impl Tier {
    /// All four tiers ordered monotonically from `Lite` (`0`) to `Ultra` (`3`).
    pub const ALL: [Self; 4] = [Self::Lite, Self::Full, Self::Pro, Self::Ultra];

    /// Converts a raw `u8` (`0..=3`) into [`Tier`], clamping values `>= 3` to [`Tier::Ultra`].
    #[inline]
    pub const fn from_u8(val: u8) -> Self {
        match val {
            0 => Self::Lite,
            1 => Self::Full,
            2 => Self::Pro,
            _ => Self::Ultra,
        }
    }

    /// Strictly decodes a raw `u8` (`0..=3`) into `Some(Tier)`, rejecting values `>= 4`.
    #[inline]
    pub const fn try_from_u8(val: u8) -> Option<Self> {
        match val {
            0 => Some(Self::Lite),
            1 => Some(Self::Full),
            2 => Some(Self::Pro),
            3 => Some(Self::Ultra),
            _ => None,
        }
    }

    /// Returns the zero-based tier index (`0..=3`).
    #[inline]
    pub const fn index(self) -> usize {
        self as usize
    }

    /// Returns the canonical lowercase string identifier (`"lite"`, `"full"`, `"pro"`, `"ultra"`).
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Lite => "lite",
            Self::Full => "full",
            Self::Pro => "pro",
            Self::Ultra => "ultra",
        }
    }

    /// Parses a tier name (case-insensitive `"lite"`, `"full"`, `"pro"`, `"ultra"`).
    #[inline]
    pub fn from_str_name(s: &str) -> Option<Self> {
        if s.eq_ignore_ascii_case("lite") {
            Some(Self::Lite)
        } else if s.eq_ignore_ascii_case("full") {
            Some(Self::Full)
        } else if s.eq_ignore_ascii_case("pro") {
            Some(Self::Pro)
        } else if s.eq_ignore_ascii_case("ultra") {
            Some(Self::Ultra)
        } else {
            None
        }
    }

    /// Returns the compile-time [`SonaTierSpec`] from `dnam-kernels`.
    #[inline]
    pub const fn spec(self) -> SonaTierSpec {
        match self {
            Self::Lite => LITE_SPEC,
            Self::Full => FULL_SPEC,
            Self::Pro => PRO_SPEC,
            Self::Ultra => ULTRA_SPEC,
        }
    }

    /// Returns the number of core lane descriptors (`16`, `24`, `32`, or `40`).
    #[inline]
    pub const fn channels(self) -> usize {
        self.spec().lanes()
    }

    /// Alias for [`Self::channels`].
    #[inline]
    pub const fn active_channels(self) -> usize {
        self.channels()
    }

    /// Returns the number of 4-channel SIMD tier groups (`4`, `6`, `8`, or `10`).
    #[inline]
    pub const fn simd_groups(self) -> usize {
        self.channels() / 4
    }

    /// Returns the number of unified `1x` `T` modulated delay quads (`1`, `2`, `3`, or `4`).
    #[inline]
    pub const fn tank_groups(self) -> usize {
        self.v5_spec().t_mod_quads
    }

    /// Returns the number of active unified `1x` `T` delay lines (`4`, `8`, `12`, or `16`).
    #[inline]
    pub const fn tank_lines(self) -> usize {
        self.tank_groups() * 4
    }

    /// Returns the canonical compile-time `SONA v5.0` [`SonaV5TierSpec`] from `dnam-kernels`.
    #[inline]
    pub const fn v5_spec(self) -> SonaV5TierSpec {
        match self {
            Self::Lite => LITE_V5_SPEC,
            Self::Full => FULL_V5_SPEC,
            Self::Pro => PRO_V5_SPEC,
            Self::Ultra => ULTRA_V5_SPEC,
        }
    }

    /// Returns the cumulative `SONA v5.0` homogeneous strip count (`1`, `2`, `4`, or `8`).
    #[inline]
    pub const fn strips(self) -> usize {
        self.v5_spec().strips
    }

    /// Returns the cumulative `1x` `T` continuous-lag damped reflection tap count (`16`, `32`, `48`, or `64`).
    #[inline]
    pub const fn t_reflection_taps(self) -> usize {
        self.v5_spec().t_reflection_taps
    }

    /// Returns the cumulative `1x` `T` modulated delay quad count (`1`, `2`, `3`, or `4`).
    #[inline]
    pub const fn t_mod_quads(self) -> usize {
        self.v5_spec().t_mod_quads
    }

    /// Returns the cumulative post-`S_3` coupled `[L_4 -> M_4 -> L_5]` modal biquads per channel (`8`, `16`, `32`, or `64`).
    #[inline]
    pub const fn post_s3_modal_biquads_per_ch(self) -> usize {
        self.v5_spec().post_s3_modal_biquads_per_ch()
    }

    /// Returns total coupled `L` (`TPT-SVF`) biquads per channel across all active strips (`24`, `48`, `96`, or `192`).
    #[inline]
    pub const fn coupled_biquads_per_ch(self) -> usize {
        self.v5_spec().svf_modes()
    }

    /// Returns the convex `VarPro`/`STAT` readout column count (`30`, `58`, `114`, or `226`).
    #[inline]
    pub const fn varpro_columns(self) -> usize {
        self.v5_spec().varpro_columns()
    }

    /// Returns the active readout head latent rank (`8` across all `SONA v5.0` tiers).
    #[inline]
    pub const fn svd_control_modes(self) -> usize {
        8
    }

    /// Returns the unified Arena 0 `ControlBus` stage-latent coordinate dimension (`16` across all tiers).
    #[inline]
    pub const fn stage_latent_dim(self) -> usize {
        16
    }

    /// Returns the unified Arena 0 `ControlBus` latent rank (`16` across all tiers).
    #[inline]
    pub const fn fm_interaction_rank(self) -> usize {
        16
    }

    /// Returns the cumulative `SONA v5.0` arena byte footprint (`15,552`, `18,624`, `24,320`, or `35,264`).
    #[inline]
    pub const fn expected_arena_bytes(self) -> usize {
        crate::bin::ARENA_TIER_BYTES[self.index()]
    }

    /// Alias for [`Self::expected_arena_bytes`].
    #[inline]
    pub const fn arena_bytes(self) -> usize {
        self.expected_arena_bytes()
    }

    /// Returns the cumulative number of `64 B` cache lines (`243`, `291`, `380`, or `551`).
    #[inline]
    pub const fn expected_cache_lines(self) -> usize {
        self.expected_arena_bytes() / 64
    }
}

/// Fixed `64 B` cache-line-aligned backing unit for `#![no_std]` / `!alloc` arena storage.
#[forbid(unsafe_code)]
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug, PartialEq, Eq, FromBytes, IntoBytes, KnownLayout, Immutable)]
pub struct CacheLine64(pub [u8; 64]);

const _: () = assert!(size_of::<CacheLine64>() == 64);
const _: () = assert!(align_of::<CacheLine64>() == 64);

impl Default for CacheLine64 {
    #[inline]
    fn default() -> Self {
        Self([0; 64])
    }
}

#[forbid(unsafe_code)]
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tier_conversions_and_cache_line_layout() {
        assert_eq!(Tier::from_u8(0), Tier::Lite);
        assert_eq!(Tier::from_u8(1), Tier::Full);
        assert_eq!(Tier::from_u8(2), Tier::Pro);
        assert_eq!(Tier::from_u8(3), Tier::Ultra);
        assert_eq!(Tier::from_u8(99), Tier::Ultra);
        assert_eq!(Tier::try_from_u8(2), Some(Tier::Pro));
        assert_eq!(Tier::try_from_u8(4), None);

        assert_eq!(Tier::Lite.index(), 0);
        assert_eq!(Tier::Ultra.index(), 3);
        assert_eq!(Tier::Lite.as_str(), "lite");
        assert_eq!(Tier::Full.as_str(), "full");
        assert_eq!(Tier::Pro.as_str(), "pro");
        assert_eq!(Tier::Ultra.as_str(), "ultra");

        assert_eq!(Tier::from_str_name("LITE"), Some(Tier::Lite));
        assert_eq!(Tier::from_str_name("Full"), Some(Tier::Full));
        assert_eq!(Tier::from_str_name("pro"), Some(Tier::Pro));
        assert_eq!(Tier::from_str_name("ultra"), Some(Tier::Ultra));
        assert_eq!(Tier::from_str_name("invalid"), None);

        assert_eq!(Tier::Lite.channels(), 16);
        assert_eq!(Tier::Full.channels(), 24);
        assert_eq!(Tier::Pro.channels(), 32);
        assert_eq!(Tier::Ultra.active_channels(), 40);
        assert_eq!(Tier::Pro.simd_groups(), 8);
        assert_eq!(Tier::Lite.tank_lines(), 4);
        assert_eq!(Tier::Full.tank_lines(), 8);
        assert_eq!(Tier::Pro.tank_lines(), 12);
        assert_eq!(Tier::Ultra.tank_lines(), 16);

        assert_eq!(Tier::Lite.strips(), 1);
        assert_eq!(Tier::Full.strips(), 2);
        assert_eq!(Tier::Pro.strips(), 4);
        assert_eq!(Tier::Ultra.strips(), 8);
        assert_eq!(Tier::Lite.t_reflection_taps(), 16);
        assert_eq!(Tier::Full.t_reflection_taps(), 32);
        assert_eq!(Tier::Pro.t_reflection_taps(), 48);
        assert_eq!(Tier::Ultra.t_reflection_taps(), 64);
        assert_eq!(Tier::Lite.t_mod_quads(), 1);
        assert_eq!(Tier::Ultra.t_mod_quads(), 4);
        assert_eq!(Tier::Lite.post_s3_modal_biquads_per_ch(), 8);
        assert_eq!(Tier::Ultra.post_s3_modal_biquads_per_ch(), 64);
        assert_eq!(Tier::Lite.coupled_biquads_per_ch(), 24);
        assert_eq!(Tier::Ultra.coupled_biquads_per_ch(), 192);
        assert_eq!(Tier::Lite.varpro_columns(), 30);
        assert_eq!(Tier::Full.varpro_columns(), 58);
        assert_eq!(Tier::Pro.varpro_columns(), 114);
        assert_eq!(Tier::Ultra.varpro_columns(), 226);
        for tier in Tier::ALL {
            assert_eq!(tier.stage_latent_dim(), 16);
            assert_eq!(tier.svd_control_modes(), 8);
            assert_eq!(tier.fm_interaction_rank(), 16);
        }

        assert_eq!(Tier::Lite.arena_bytes(), 15_552);
        assert_eq!(Tier::Full.arena_bytes(), 18_624);
        assert_eq!(Tier::Pro.arena_bytes(), 24_320);
        assert_eq!(Tier::Ultra.arena_bytes(), 35_264);
        assert_eq!(Tier::Lite.expected_cache_lines(), 243);
        assert_eq!(Tier::Full.expected_cache_lines(), 291);
        assert_eq!(Tier::Pro.expected_cache_lines(), 380);
        assert_eq!(Tier::Ultra.expected_cache_lines(), 551);

        let cl = CacheLine64::default();
        assert_eq!(cl.0, [0u8; 64]);
        let guard = FtzDazGuard::default();
        drop(guard);
    }
}
