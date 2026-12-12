//! Declarative `zerocopy 0.8` append-only, prefix-immutable `SONA v5.0` tier arenas
//! (`Arena0LiteV5Wire..Arena3UltraDeltaV5Wire`, `64 B`-aligned, zero `PrefixOverride`,
//! zero `Arena3ControlBusWire`, zero `reserve_core`, `#![no_std]`, `!alloc`,
//! `#![forbid(unsafe_code)]`, `ADR-0030`, `ref[container.dnam.tier-prefix]`).

#![forbid(unsafe_code)]

use core::mem::{align_of, offset_of, size_of};

use zerocopy::{FromBytes, FromZeros, Immutable, IntoBytes, KnownLayout, Unaligned};

use super::blocks::{
    ConvolverFir16Wire, ConvolverFir32Wire, ConvolverFir48Wire, TransportQuadWire,
};
use super::control_bus::{CONTROL_BUS_V5_WIRE_BYTES, ControlBusV5Wire};
use super::strip::{SONA_V5_STRIP_WIRE_BYTES, SonaV5AtomicStripWire};
use super::v5_blocks::{
    L_MODAL_SVF_QUAD_WIRE_BYTES, LModalSvfQuadWire, SONA_V5_META_AND_POOLED_PQ_BYTES,
    SPARSE_ER_BANK8_WIRE_BYTES, SonaV5MetaAndPooledPQWire, SparseErBank8Wire,
};

/// Number of `LModalSvfQuadWire` quads per tier (`2` quads = `8` biquads per tier; `8/16/24/32` cum.).
pub const L_MODAL_QUADS_PER_TIER: [usize; 4] = [2, 2, 2, 2];
/// Additive homogeneous strip counts per tier (`[1, 1, 2, 4]`, cumulative `[1, 2, 4, 8]`).
pub const STRIPS_PER_TIER_DELTA: [usize; 4] = [1, 1, 2, 4];

/// Self-contained `Lite` Arena 0 (`15,552 B` = `243 x 64 B`):
/// `meta_and_pooled_pq`, `strip_0`, `32`-tap `T_dense`, `8` `L_modal` biquads,
/// `8` `T_sparse_ER`, `T` Quad 0, and unified all-tier `D = 16` `ControlBusV5Wire`.
#[repr(C)]
#[derive(
    Clone, Copy, Debug, PartialEq, FromBytes, IntoBytes, KnownLayout, Immutable, Unaligned,
)]
pub struct Arena0LiteV5Wire {
    pub meta_and_pooled_pq: SonaV5MetaAndPooledPQWire,
    pub strip_0: SonaV5AtomicStripWire,
    pub t_dense_lite: ConvolverFir32Wire,
    pub l_modal_lite: [LModalSvfQuadWire; 2],
    pub t_sparse_er_lite: SparseErBank8Wire,
    pub transport_lite: TransportQuadWire,
    pub control_bus: ControlBusV5Wire,
}

/// Strictly additive `Full` Arena 1 delta (`2,944 B` = `46 x 64 B`):
/// `+1` strip (`Strip 1`), `+16` `T_dense` (`48` cum.), `+8` `L_modal` (`16` cum.),
/// `+8` `T_sparse_ER` (`16` cum.), and `T` Quad 1 (`2` quads cum.).
#[repr(C)]
#[derive(
    Clone, Copy, Debug, PartialEq, FromBytes, IntoBytes, KnownLayout, Immutable, Unaligned,
)]
pub struct Arena1FullDeltaV5Wire {
    pub strip_1: SonaV5AtomicStripWire,
    pub t_dense_full: ConvolverFir16Wire,
    pub l_modal_full: [LModalSvfQuadWire; 2],
    pub t_sparse_er_full: SparseErBank8Wire,
    pub transport_full: TransportQuadWire,
}

/// Strictly additive `Pro` Arena 2 delta (`5,440 B` = `85 x 64 B`):
/// `+2` strips (`Strips 2..3`), `+48` `T_dense` (`96` cum.), `+8` `L_modal` (`24` cum.),
/// `+8` `T_sparse_ER` (`24` cum.), and `T` Quad 2 (`3` quads cum.).
#[repr(C)]
#[derive(
    Clone, Copy, Debug, PartialEq, FromBytes, IntoBytes, KnownLayout, Immutable, Unaligned,
)]
pub struct Arena2ProDeltaV5Wire {
    pub strips_pro: [SonaV5AtomicStripWire; 2],
    pub t_dense_pro: ConvolverFir48Wire,
    pub l_modal_pro: [LModalSvfQuadWire; 2],
    pub t_sparse_er_pro: SparseErBank8Wire,
    pub transport_pro: TransportQuadWire,
}

/// Strictly additive `Ultra` Arena 3 delta (`9,792 B` = `153 x 64 B`):
/// `+4` strips (`Strips 4..7`), `+32` `T_dense` (`128` cum.), `+8` `L_modal` (`32` cum.),
/// `+8` `T_sparse_ER` (`32` cum.), and `T` Quad 3 (`4` quads cum.).
#[repr(C)]
#[derive(
    Clone, Copy, Debug, PartialEq, FromBytes, IntoBytes, KnownLayout, Immutable, Unaligned,
)]
pub struct Arena3UltraDeltaV5Wire {
    pub strips_ultra: [SonaV5AtomicStripWire; 4],
    pub t_dense_ultra: ConvolverFir32Wire,
    pub l_modal_ultra: [LModalSvfQuadWire; 2],
    pub t_sparse_er_ultra: SparseErBank8Wire,
    pub transport_ultra: TransportQuadWire,
}

pub const ARENA0_LITE_V5_BYTES: usize = SONA_V5_META_AND_POOLED_PQ_BYTES
    + SONA_V5_STRIP_WIRE_BYTES
    + size_of::<ConvolverFir32Wire>()
    + 2 * L_MODAL_SVF_QUAD_WIRE_BYTES
    + SPARSE_ER_BANK8_WIRE_BYTES
    + size_of::<TransportQuadWire>()
    + CONTROL_BUS_V5_WIRE_BYTES;
pub const ARENA1_FULL_DELTA_V5_BYTES: usize = SONA_V5_STRIP_WIRE_BYTES
    + size_of::<ConvolverFir16Wire>()
    + 2 * L_MODAL_SVF_QUAD_WIRE_BYTES
    + SPARSE_ER_BANK8_WIRE_BYTES
    + size_of::<TransportQuadWire>();
pub const ARENA2_PRO_DELTA_V5_BYTES: usize = 2 * SONA_V5_STRIP_WIRE_BYTES
    + size_of::<ConvolverFir48Wire>()
    + 2 * L_MODAL_SVF_QUAD_WIRE_BYTES
    + SPARSE_ER_BANK8_WIRE_BYTES
    + size_of::<TransportQuadWire>();
pub const ARENA3_ULTRA_DELTA_V5_BYTES: usize = 4 * SONA_V5_STRIP_WIRE_BYTES
    + size_of::<ConvolverFir32Wire>()
    + 2 * L_MODAL_SVF_QUAD_WIRE_BYTES
    + SPARSE_ER_BANK8_WIRE_BYTES
    + size_of::<TransportQuadWire>();

/// Cumulative `64 B`-aligned `SONA v5.0` tier byte footprints `[Lite, Full, Pro, Ultra]`.
pub const ARENA_TIER_V5_BYTES: [usize; 4] = [
    ARENA0_LITE_V5_BYTES,
    ARENA0_LITE_V5_BYTES + ARENA1_FULL_DELTA_V5_BYTES,
    ARENA0_LITE_V5_BYTES + ARENA1_FULL_DELTA_V5_BYTES + ARENA2_PRO_DELTA_V5_BYTES,
    ARENA0_LITE_V5_BYTES
        + ARENA1_FULL_DELTA_V5_BYTES
        + ARENA2_PRO_DELTA_V5_BYTES
        + ARENA3_ULTRA_DELTA_V5_BYTES,
];

const _: () = assert!(size_of::<Arena0LiteV5Wire>() == ARENA0_LITE_V5_BYTES);
const _: () = assert!(size_of::<Arena1FullDeltaV5Wire>() == ARENA1_FULL_DELTA_V5_BYTES);
const _: () = assert!(size_of::<Arena2ProDeltaV5Wire>() == ARENA2_PRO_DELTA_V5_BYTES);
const _: () = assert!(size_of::<Arena3UltraDeltaV5Wire>() == ARENA3_ULTRA_DELTA_V5_BYTES);
const _: () = assert!(align_of::<Arena0LiteV5Wire>() == 1);
const _: () = assert!(align_of::<Arena1FullDeltaV5Wire>() == 1);
const _: () = assert!(align_of::<Arena2ProDeltaV5Wire>() == 1);
const _: () = assert!(align_of::<Arena3UltraDeltaV5Wire>() == 1);
const _: () = assert!(ARENA0_LITE_V5_BYTES == 15_552);
const _: () = assert!(ARENA1_FULL_DELTA_V5_BYTES == 2_944);
const _: () = assert!(ARENA2_PRO_DELTA_V5_BYTES == 5_440);
const _: () = assert!(ARENA3_ULTRA_DELTA_V5_BYTES == 9_792);
const _: () = assert!(ARENA_TIER_V5_BYTES[0] == 15_552);
const _: () = assert!(ARENA_TIER_V5_BYTES[1] == 18_496);
const _: () = assert!(ARENA_TIER_V5_BYTES[2] == 23_936);
const _: () = assert!(ARENA_TIER_V5_BYTES[3] == 33_728);
const _: () = assert!(ARENA_TIER_V5_BYTES[0].is_multiple_of(64));
const _: () = assert!(ARENA_TIER_V5_BYTES[1].is_multiple_of(64));
const _: () = assert!(ARENA_TIER_V5_BYTES[2].is_multiple_of(64));
const _: () = assert!(ARENA_TIER_V5_BYTES[3].is_multiple_of(64));
// Verify every slice inside every arena is strictly 64 B aligned and monotonic.
const _: () = assert!(offset_of!(Arena0LiteV5Wire, meta_and_pooled_pq) == 0);
const _: () = assert!(offset_of!(Arena0LiteV5Wire, strip_0) == 512);
const _: () = assert!(offset_of!(Arena0LiteV5Wire, t_dense_lite).is_multiple_of(64));
const _: () = assert!(offset_of!(Arena0LiteV5Wire, l_modal_lite).is_multiple_of(64));
const _: () = assert!(offset_of!(Arena0LiteV5Wire, t_sparse_er_lite).is_multiple_of(64));
const _: () = assert!(offset_of!(Arena0LiteV5Wire, transport_lite).is_multiple_of(64));
const _: () = assert!(offset_of!(Arena0LiteV5Wire, control_bus).is_multiple_of(64));
const _: () = assert!(offset_of!(Arena1FullDeltaV5Wire, t_dense_full).is_multiple_of(64));
const _: () = assert!(offset_of!(Arena1FullDeltaV5Wire, l_modal_full).is_multiple_of(64));
const _: () = assert!(offset_of!(Arena1FullDeltaV5Wire, t_sparse_er_full).is_multiple_of(64));
const _: () = assert!(offset_of!(Arena1FullDeltaV5Wire, transport_full).is_multiple_of(64));
const _: () = assert!(offset_of!(Arena2ProDeltaV5Wire, t_dense_pro).is_multiple_of(64));
const _: () = assert!(offset_of!(Arena2ProDeltaV5Wire, l_modal_pro).is_multiple_of(64));
const _: () = assert!(offset_of!(Arena2ProDeltaV5Wire, t_sparse_er_pro).is_multiple_of(64));
const _: () = assert!(offset_of!(Arena2ProDeltaV5Wire, transport_pro).is_multiple_of(64));
const _: () = assert!(offset_of!(Arena3UltraDeltaV5Wire, t_dense_ultra).is_multiple_of(64));
const _: () = assert!(offset_of!(Arena3UltraDeltaV5Wire, l_modal_ultra).is_multiple_of(64));
const _: () = assert!(offset_of!(Arena3UltraDeltaV5Wire, t_sparse_er_ultra).is_multiple_of(64));
const _: () = assert!(offset_of!(Arena3UltraDeltaV5Wire, transport_ultra).is_multiple_of(64));

impl Arena0LiteV5Wire {
    /// Constructs a valid default `SONA v5.0` Lite arena (`Strip 0` identity, inactive `ControlBus`).
    #[must_use]
    pub fn default_v5() -> Self {
        Self {
            meta_and_pooled_pq: SonaV5MetaAndPooledPQWire::default_v5(),
            strip_0: SonaV5AtomicStripWire::identity(),
            t_dense_lite: ConvolverFir32Wire::new_zeroed(),
            l_modal_lite: [LModalSvfQuadWire::neutral(); 2],
            t_sparse_er_lite: SparseErBank8Wire::new_zeroed(),
            transport_lite: TransportQuadWire::new_zeroed(),
            control_bus: ControlBusV5Wire::inactive_default(),
        }
    }
}

impl Arena1FullDeltaV5Wire {
    /// Constructs a valid default `SONA v5.0` Full additive delta arena.
    #[must_use]
    pub fn default_v5() -> Self {
        Self {
            strip_1: SonaV5AtomicStripWire::identity(),
            t_dense_full: ConvolverFir16Wire::new_zeroed(),
            l_modal_full: [LModalSvfQuadWire::neutral(); 2],
            t_sparse_er_full: SparseErBank8Wire::new_zeroed(),
            transport_full: TransportQuadWire::new_zeroed(),
        }
    }
}

impl Arena2ProDeltaV5Wire {
    /// Constructs a valid default `SONA v5.0` Pro additive delta arena.
    #[must_use]
    pub fn default_v5() -> Self {
        Self {
            strips_pro: [SonaV5AtomicStripWire::identity(); 2],
            t_dense_pro: ConvolverFir48Wire::new_zeroed(),
            l_modal_pro: [LModalSvfQuadWire::neutral(); 2],
            t_sparse_er_pro: SparseErBank8Wire::new_zeroed(),
            transport_pro: TransportQuadWire::new_zeroed(),
        }
    }
}

impl Arena3UltraDeltaV5Wire {
    /// Constructs a valid default `SONA v5.0` Ultra additive delta arena.
    #[must_use]
    pub fn default_v5() -> Self {
        Self {
            strips_ultra: [SonaV5AtomicStripWire::identity(); 4],
            t_dense_ultra: ConvolverFir32Wire::new_zeroed(),
            l_modal_ultra: [LModalSvfQuadWire::neutral(); 2],
            t_sparse_er_ultra: SparseErBank8Wire::new_zeroed(),
            transport_ultra: TransportQuadWire::new_zeroed(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sona_v5_arenas_64b_aligned_and_roundtrip() {
        let a0 = Arena0LiteV5Wire::default_v5();
        let a1 = Arena1FullDeltaV5Wire::default_v5();
        let a2 = Arena2ProDeltaV5Wire::default_v5();
        let a3 = Arena3UltraDeltaV5Wire::default_v5();
        assert_eq!(
            Arena0LiteV5Wire::ref_from_bytes(a0.as_bytes()).unwrap(),
            &a0
        );
        assert_eq!(
            Arena1FullDeltaV5Wire::ref_from_bytes(a1.as_bytes()).unwrap(),
            &a1
        );
        assert_eq!(
            Arena2ProDeltaV5Wire::ref_from_bytes(a2.as_bytes()).unwrap(),
            &a2
        );
        assert_eq!(
            Arena3UltraDeltaV5Wire::ref_from_bytes(a3.as_bytes()).unwrap(),
            &a3
        );
        assert_eq!(
            a0.as_bytes().len() + a1.as_bytes().len() + a2.as_bytes().len() + a3.as_bytes().len(),
            ARENA_TIER_V5_BYTES[3]
        );
    }
}
