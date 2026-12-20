//! Declarative `zerocopy 0.8` append-only, prefix-immutable `SONA v5.0` tier arenas
//! (`Arena0LiteWire..Arena3UltraDeltaWire`, `64 B`-aligned, `[15_552, 18_624, 24_320, 35_264] B`
//! cumulative across `Lite..Ultra`, `28`-feature Strip-Highway + `[16, 32, 48, 64]` `1x` `T`
//! reflections, `#![no_std]`, `!alloc`,
//! `#![forbid(unsafe_code)]`, `ADR-0030`, `ref[container.dnam.tier-prefix]`).

#![forbid(unsafe_code)]

use core::mem::{align_of, offset_of, size_of};

use zerocopy::{FromBytes, FromZeros, Immutable, IntoBytes, KnownLayout, Unaligned};

use super::afars::{CONTROL_BUS_AFARS_WIRE_BYTES, ControlBusAfarsV5Wire};
use super::blocks::TransportQuadWire;
use super::strip::{SONA_V5_STRIP_WIRE_BYTES, SonaV5AtomicStripWire};
use super::v5_blocks::{
    SONA_V5_META_AND_POOLED_PQ_BYTES, SonaV5MetaAndPooledPQWire,
    TRANSPORT_REFLECTION_BANK16_WIRE_BYTES, TransportReflectionBank16Wire,
};

/// Additive homogeneous strip counts per tier (`[1, 1, 2, 4]`, cumulative `[1, 2, 4, 8]`).
pub const STRIPS_PER_TIER_DELTA: [usize; 4] = [1, 1, 2, 4];

/// Additive post-`S_3` `[L_4, L_5]` 4-biquad stage blocks per tier (`[2, 2, 4, 8]`,
/// cumulative `[8, 16, 32, 64]` post-`S_3` modal biquads per channel).
pub const POST_S3_MODAL_QUADS_PER_TIER_DELTA: [usize; 4] = [2, 2, 4, 8];

/// Self-contained `Lite` Arena 0 (`15,552 B` = `243 x 64 B`):
/// `meta_and_pooled_pq` (`512 B`), `strip_0` (`2,624 B`), `reflections_lite` (`16` continuous-lag
/// damped `1x` `T` taps, `256 B`), `transport_lite` (`T` Quad 0, `192 B`), and unified all-tier
/// `AFARS` [`ControlBusAfarsV5Wire`] (`11,968 B`).
#[repr(C)]
#[derive(
    Clone, Copy, Debug, PartialEq, FromBytes, IntoBytes, KnownLayout, Immutable, Unaligned,
)]
pub struct Arena0LiteWire {
    pub meta_and_pooled_pq: SonaV5MetaAndPooledPQWire,
    pub strip_0: SonaV5AtomicStripWire,
    pub reflections_lite: TransportReflectionBank16Wire,
    pub transport_lite: TransportQuadWire,
    pub control_bus: ControlBusAfarsV5Wire,
}

/// Strictly additive `Full` Arena 1 delta (`3,072 B` = `48 x 64 B`, cumulative `18,624 B` = `291 CL`):
/// `+1` strip (`Strip 1` reading `s_core_<1`), `+16` `1x` `T` reflections (`32` cum.),
/// and `T` Quad 1 (`2` quads cum. + `8` Schroeder stages).
#[repr(C)]
#[derive(
    Clone, Copy, Debug, PartialEq, FromBytes, IntoBytes, KnownLayout, Immutable, Unaligned,
)]
pub struct Arena1FullDeltaWire {
    pub strip_1: SonaV5AtomicStripWire,
    pub reflections_full: TransportReflectionBank16Wire,
    pub transport_full: TransportQuadWire,
}

/// Strictly additive `Pro` Arena 2 delta (`5,696 B` = `89 x 64 B`, cumulative `24,320 B` = `380 CL`):
/// `+2` strips (`Strips 2..3` reading `s_core_<2`), `+16` `1x` `T` reflections (`48` cum.),
/// and `T` Quad 2 (`3` quads cum. + `12` Schroeder stages).
#[repr(C)]
#[derive(
    Clone, Copy, Debug, PartialEq, FromBytes, IntoBytes, KnownLayout, Immutable, Unaligned,
)]
pub struct Arena2ProDeltaWire {
    pub strips_pro: [SonaV5AtomicStripWire; 2],
    pub reflections_pro: TransportReflectionBank16Wire,
    pub transport_pro: TransportQuadWire,
}

/// Strictly additive `Ultra` Arena 3 delta (`10,944 B` = `171 x 64 B`, cumulative `35,264 B` = `551 CL`):
/// `+4` strips (`Strips 4..7` reading `s_core_<3`), `+16` `1x` `T` reflections (`64` cum.),
/// and `T` Quad 3 (`4` quads cum. + `16` Schroeder stages).
#[repr(C)]
#[derive(
    Clone, Copy, Debug, PartialEq, FromBytes, IntoBytes, KnownLayout, Immutable, Unaligned,
)]
pub struct Arena3UltraDeltaWire {
    pub strips_ultra: [SonaV5AtomicStripWire; 4],
    pub reflections_ultra: TransportReflectionBank16Wire,
    pub transport_ultra: TransportQuadWire,
}

pub const ARENA0_LITE_BYTES: usize = SONA_V5_META_AND_POOLED_PQ_BYTES
    + SONA_V5_STRIP_WIRE_BYTES
    + TRANSPORT_REFLECTION_BANK16_WIRE_BYTES
    + size_of::<TransportQuadWire>()
    + CONTROL_BUS_AFARS_WIRE_BYTES;
pub const ARENA1_FULL_DELTA_BYTES: usize = SONA_V5_STRIP_WIRE_BYTES
    + TRANSPORT_REFLECTION_BANK16_WIRE_BYTES
    + size_of::<TransportQuadWire>();
pub const ARENA2_PRO_DELTA_BYTES: usize = 2 * SONA_V5_STRIP_WIRE_BYTES
    + TRANSPORT_REFLECTION_BANK16_WIRE_BYTES
    + size_of::<TransportQuadWire>();
pub const ARENA3_ULTRA_DELTA_BYTES: usize = 4 * SONA_V5_STRIP_WIRE_BYTES
    + TRANSPORT_REFLECTION_BANK16_WIRE_BYTES
    + size_of::<TransportQuadWire>();

pub const ARENA1_FULL_CUMULATIVE_BYTES: usize = ARENA0_LITE_BYTES + ARENA1_FULL_DELTA_BYTES;
pub const ARENA2_PRO_CUMULATIVE_BYTES: usize =
    ARENA1_FULL_CUMULATIVE_BYTES + ARENA2_PRO_DELTA_BYTES;
pub const ARENA3_ULTRA_CUMULATIVE_BYTES: usize =
    ARENA2_PRO_CUMULATIVE_BYTES + ARENA3_ULTRA_DELTA_BYTES;

/// Relative `64 B`-aligned strip base offsets inside `Arena 0..3` from `arena0_offset`.
pub const STRIP_BASES: [usize; 4] = [
    offset_of!(Arena0LiteWire, strip_0),
    ARENA0_LITE_BYTES + offset_of!(Arena1FullDeltaWire, strip_1),
    ARENA1_FULL_CUMULATIVE_BYTES + offset_of!(Arena2ProDeltaWire, strips_pro),
    ARENA2_PRO_CUMULATIVE_BYTES + offset_of!(Arena3UltraDeltaWire, strips_ultra),
];

/// Relative `64 B`-aligned `1x` `T` reflection bank base offsets inside `Arena 0..3` from `arena0_offset`.
pub const T_REFL_BASES: [usize; 4] = [
    offset_of!(Arena0LiteWire, reflections_lite),
    ARENA0_LITE_BYTES + offset_of!(Arena1FullDeltaWire, reflections_full),
    ARENA1_FULL_CUMULATIVE_BYTES + offset_of!(Arena2ProDeltaWire, reflections_pro),
    ARENA2_PRO_CUMULATIVE_BYTES + offset_of!(Arena3UltraDeltaWire, reflections_ultra),
];

/// Relative `64 B`-aligned `1x` `T` `TransportQuadWire` base offsets inside `Arena 0..3` from `arena0_offset`.
pub const TRANSPORT_DELAY_BASES: [usize; 4] = [
    offset_of!(Arena0LiteWire, transport_lite),
    ARENA0_LITE_BYTES + offset_of!(Arena1FullDeltaWire, transport_full),
    ARENA1_FULL_CUMULATIVE_BYTES + offset_of!(Arena2ProDeltaWire, transport_pro),
    ARENA2_PRO_CUMULATIVE_BYTES + offset_of!(Arena3UltraDeltaWire, transport_ultra),
];

/// Relative `64 B`-aligned Arena 0 [`ControlBusAfarsV5Wire`] base offset from `arena0_offset`.
pub const CONTROL_BUS_V5_BASE: usize = offset_of!(Arena0LiteWire, control_bus);

const _: () = assert!(size_of::<Arena0LiteWire>() == ARENA0_LITE_BYTES);
const _: () = assert!(size_of::<Arena1FullDeltaWire>() == ARENA1_FULL_DELTA_BYTES);
const _: () = assert!(size_of::<Arena2ProDeltaWire>() == ARENA2_PRO_DELTA_BYTES);
const _: () = assert!(size_of::<Arena3UltraDeltaWire>() == ARENA3_ULTRA_DELTA_BYTES);
const _: () = assert!(align_of::<Arena0LiteWire>() == 1);
const _: () = assert!(align_of::<Arena1FullDeltaWire>() == 1);
const _: () = assert!(align_of::<Arena2ProDeltaWire>() == 1);
const _: () = assert!(align_of::<Arena3UltraDeltaWire>() == 1);
const _: () = assert!(ARENA0_LITE_BYTES == 15_552);
const _: () = assert!(ARENA1_FULL_DELTA_BYTES == 3_072);
const _: () = assert!(ARENA2_PRO_DELTA_BYTES == 5_696);
const _: () = assert!(ARENA3_ULTRA_DELTA_BYTES == 10_944);
const _: () = assert!(ARENA1_FULL_CUMULATIVE_BYTES == 18_624);
const _: () = assert!(ARENA2_PRO_CUMULATIVE_BYTES == 24_320);
const _: () = assert!(ARENA3_ULTRA_CUMULATIVE_BYTES == 35_264);
const _: () = assert!(ARENA0_LITE_BYTES.is_multiple_of(64));
const _: () = assert!(ARENA1_FULL_CUMULATIVE_BYTES.is_multiple_of(64));
const _: () = assert!(ARENA2_PRO_CUMULATIVE_BYTES.is_multiple_of(64));
const _: () = assert!(ARENA3_ULTRA_CUMULATIVE_BYTES.is_multiple_of(64));
const _: () = assert!(offset_of!(Arena0LiteWire, meta_and_pooled_pq) == 0);
const _: () = assert!(offset_of!(Arena0LiteWire, strip_0) == 512);
const _: () = assert!(CONTROL_BUS_V5_BASE == 3_584 && CONTROL_BUS_V5_BASE.is_multiple_of(64));
const _: () = assert!(
    STRIP_BASES[0] < STRIP_BASES[1]
        && STRIP_BASES[1] < STRIP_BASES[2]
        && STRIP_BASES[2] < STRIP_BASES[3]
);
const _: () = assert!(
    STRIP_BASES[0].is_multiple_of(64)
        && STRIP_BASES[1].is_multiple_of(64)
        && STRIP_BASES[2].is_multiple_of(64)
        && STRIP_BASES[3].is_multiple_of(64)
);
const _: () = assert!(
    T_REFL_BASES[0].is_multiple_of(64)
        && T_REFL_BASES[1].is_multiple_of(64)
        && T_REFL_BASES[2].is_multiple_of(64)
        && T_REFL_BASES[3].is_multiple_of(64)
);
const _: () = assert!(
    TRANSPORT_DELAY_BASES[0].is_multiple_of(64)
        && TRANSPORT_DELAY_BASES[1].is_multiple_of(64)
        && TRANSPORT_DELAY_BASES[2].is_multiple_of(64)
        && TRANSPORT_DELAY_BASES[3].is_multiple_of(64)
);

impl Arena0LiteWire {
    /// Constructs a valid default `SONA v5.0` Lite arena (`Strip 0` identity, inactive `ControlBus`).
    #[must_use]
    pub fn default_v5() -> Self {
        Self {
            meta_and_pooled_pq: SonaV5MetaAndPooledPQWire::default_v5(),
            strip_0: SonaV5AtomicStripWire::identity(),
            reflections_lite: TransportReflectionBank16Wire::new_zeroed(),
            transport_lite: TransportQuadWire::new_zeroed(),
            control_bus: ControlBusAfarsV5Wire::inactive_default(),
        }
    }
}

impl Arena1FullDeltaWire {
    /// Constructs a valid default `SONA v5.0` Full additive delta arena.
    #[must_use]
    pub fn default_v5() -> Self {
        Self {
            strip_1: SonaV5AtomicStripWire::identity(),
            reflections_full: TransportReflectionBank16Wire::new_zeroed(),
            transport_full: TransportQuadWire::new_zeroed(),
        }
    }
}

impl Arena2ProDeltaWire {
    /// Constructs a valid default `SONA v5.0` Pro additive delta arena.
    #[must_use]
    pub fn default_v5() -> Self {
        Self {
            strips_pro: [SonaV5AtomicStripWire::identity(); 2],
            reflections_pro: TransportReflectionBank16Wire::new_zeroed(),
            transport_pro: TransportQuadWire::new_zeroed(),
        }
    }
}

impl Arena3UltraDeltaWire {
    /// Constructs a valid default `SONA v5.0` Ultra additive delta arena.
    #[must_use]
    pub fn default_v5() -> Self {
        Self {
            strips_ultra: [SonaV5AtomicStripWire::identity(); 4],
            reflections_ultra: TransportReflectionBank16Wire::new_zeroed(),
            transport_ultra: TransportQuadWire::new_zeroed(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sona_v5_arenas_64b_aligned_and_roundtrip() {
        let a0 = Arena0LiteWire::default_v5();
        let a1 = Arena1FullDeltaWire::default_v5();
        let a2 = Arena2ProDeltaWire::default_v5();
        let a3 = Arena3UltraDeltaWire::default_v5();
        assert_eq!(Arena0LiteWire::ref_from_bytes(a0.as_bytes()).unwrap(), &a0);
        assert_eq!(
            Arena1FullDeltaWire::ref_from_bytes(a1.as_bytes()).unwrap(),
            &a1
        );
        assert_eq!(
            Arena2ProDeltaWire::ref_from_bytes(a2.as_bytes()).unwrap(),
            &a2
        );
        assert_eq!(
            Arena3UltraDeltaWire::ref_from_bytes(a3.as_bytes()).unwrap(),
            &a3
        );
        assert_eq!(
            a0.as_bytes().len() + a1.as_bytes().len() + a2.as_bytes().len() + a3.as_bytes().len(),
            ARENA3_ULTRA_CUMULATIVE_BYTES
        );
    }
}
