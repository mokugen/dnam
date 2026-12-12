//! Declarative `zerocopy 0.8` append-only, prefix-immutable `SONA v5.0` tier arenas
//! (`Arena0LiteWire..Arena3UltraDeltaWire`, `64 B`-aligned, zero `PrefixOverride`,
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
/// Legacy Kautz-equivalent quad counts per tier (`[2, 2, 2, 2]` -> `8/16/24/32` cumulative biquads).
pub const CONVOLVER_KAUTZ_BLOCKS_PER_TIER: [usize; 4] = L_MODAL_QUADS_PER_TIER;
/// Additive homogeneous strip counts per tier (`[1, 1, 2, 4]`, cumulative `[1, 2, 4, 8]`).
pub const STRIPS_PER_TIER_DELTA: [usize; 4] = [1, 1, 2, 4];

/// Self-contained `Lite` Arena 0 (`15,552 B` = `243 x 64 B`):
/// `meta_and_pooled_pq`, `strip_0`, `32`-tap `T_dense`, `8` `L_modal` biquads,
/// `8` `T_sparse_ER`, `T` Quad 0, and unified all-tier `D = 16` `ControlBusV5Wire`.
#[repr(C)]
#[derive(
    Clone, Copy, Debug, PartialEq, FromBytes, IntoBytes, KnownLayout, Immutable, Unaligned,
)]
pub struct Arena0LiteWire {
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
pub struct Arena1FullDeltaWire {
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
pub struct Arena2ProDeltaWire {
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
pub struct Arena3UltraDeltaWire {
    pub strips_ultra: [SonaV5AtomicStripWire; 4],
    pub t_dense_ultra: ConvolverFir32Wire,
    pub l_modal_ultra: [LModalSvfQuadWire; 2],
    pub t_sparse_er_ultra: SparseErBank8Wire,
    pub transport_ultra: TransportQuadWire,
}

pub const ARENA0_LITE_BYTES: usize = SONA_V5_META_AND_POOLED_PQ_BYTES
    + SONA_V5_STRIP_WIRE_BYTES
    + size_of::<ConvolverFir32Wire>()
    + 2 * L_MODAL_SVF_QUAD_WIRE_BYTES
    + SPARSE_ER_BANK8_WIRE_BYTES
    + size_of::<TransportQuadWire>()
    + CONTROL_BUS_V5_WIRE_BYTES;
pub const ARENA1_FULL_DELTA_BYTES: usize = SONA_V5_STRIP_WIRE_BYTES
    + size_of::<ConvolverFir16Wire>()
    + 2 * L_MODAL_SVF_QUAD_WIRE_BYTES
    + SPARSE_ER_BANK8_WIRE_BYTES
    + size_of::<TransportQuadWire>();
pub const ARENA2_PRO_DELTA_BYTES: usize = 2 * SONA_V5_STRIP_WIRE_BYTES
    + size_of::<ConvolverFir48Wire>()
    + 2 * L_MODAL_SVF_QUAD_WIRE_BYTES
    + SPARSE_ER_BANK8_WIRE_BYTES
    + size_of::<TransportQuadWire>();
pub const ARENA3_ULTRA_DELTA_BYTES: usize = 4 * SONA_V5_STRIP_WIRE_BYTES
    + size_of::<ConvolverFir32Wire>()
    + 2 * L_MODAL_SVF_QUAD_WIRE_BYTES
    + SPARSE_ER_BANK8_WIRE_BYTES
    + size_of::<TransportQuadWire>();

pub const ARENA1_FULL_CUMULATIVE_BYTES: usize = ARENA0_LITE_BYTES + ARENA1_FULL_DELTA_BYTES;
pub const ARENA2_PRO_CUMULATIVE_BYTES: usize =
    ARENA1_FULL_CUMULATIVE_BYTES + ARENA2_PRO_DELTA_BYTES;
pub const ARENA3_ULTRA_CUMULATIVE_BYTES: usize =
    ARENA2_PRO_CUMULATIVE_BYTES + ARENA3_ULTRA_DELTA_BYTES;

/// Relative `64 B`-aligned slice base offsets inside `Arena 0..3` from `arena0_offset`.
pub const STRIP_BASES: [usize; 4] = [
    offset_of!(Arena0LiteWire, strip_0),
    ARENA0_LITE_BYTES + offset_of!(Arena1FullDeltaWire, strip_1),
    ARENA1_FULL_CUMULATIVE_BYTES + offset_of!(Arena2ProDeltaWire, strips_pro),
    ARENA2_PRO_CUMULATIVE_BYTES + offset_of!(Arena3UltraDeltaWire, strips_ultra),
];
pub const T_DENSE_BASES: [usize; 4] = [
    offset_of!(Arena0LiteWire, t_dense_lite),
    ARENA0_LITE_BYTES + offset_of!(Arena1FullDeltaWire, t_dense_full),
    ARENA1_FULL_CUMULATIVE_BYTES + offset_of!(Arena2ProDeltaWire, t_dense_pro),
    ARENA2_PRO_CUMULATIVE_BYTES + offset_of!(Arena3UltraDeltaWire, t_dense_ultra),
];
/// Alias for [`T_DENSE_BASES`].
pub const CONVOLVER_EARLY_FIR_BASES: [usize; 4] = T_DENSE_BASES;
pub const L_MODAL_BASES: [usize; 4] = [
    offset_of!(Arena0LiteWire, l_modal_lite),
    ARENA0_LITE_BYTES + offset_of!(Arena1FullDeltaWire, l_modal_full),
    ARENA1_FULL_CUMULATIVE_BYTES + offset_of!(Arena2ProDeltaWire, l_modal_pro),
    ARENA2_PRO_CUMULATIVE_BYTES + offset_of!(Arena3UltraDeltaWire, l_modal_ultra),
];
pub const T_SPARSE_ER_BASES: [usize; 4] = [
    offset_of!(Arena0LiteWire, t_sparse_er_lite),
    ARENA0_LITE_BYTES + offset_of!(Arena1FullDeltaWire, t_sparse_er_full),
    ARENA1_FULL_CUMULATIVE_BYTES + offset_of!(Arena2ProDeltaWire, t_sparse_er_pro),
    ARENA2_PRO_CUMULATIVE_BYTES + offset_of!(Arena3UltraDeltaWire, t_sparse_er_ultra),
];
pub const TRANSPORT_DELAY_BASES: [usize; 4] = [
    offset_of!(Arena0LiteWire, transport_lite),
    ARENA0_LITE_BYTES + offset_of!(Arena1FullDeltaWire, transport_full),
    ARENA1_FULL_CUMULATIVE_BYTES + offset_of!(Arena2ProDeltaWire, transport_pro),
    ARENA2_PRO_CUMULATIVE_BYTES + offset_of!(Arena3UltraDeltaWire, transport_ultra),
];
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
const _: () = assert!(ARENA1_FULL_DELTA_BYTES == 2_944);
const _: () = assert!(ARENA2_PRO_DELTA_BYTES == 5_440);
const _: () = assert!(ARENA3_ULTRA_DELTA_BYTES == 9_792);
const _: () = assert!(ARENA1_FULL_CUMULATIVE_BYTES == 18_496);
const _: () = assert!(ARENA2_PRO_CUMULATIVE_BYTES == 23_936);
const _: () = assert!(ARENA3_ULTRA_CUMULATIVE_BYTES == 33_728);
const _: () = assert!(ARENA0_LITE_BYTES.is_multiple_of(64));
const _: () = assert!(ARENA1_FULL_CUMULATIVE_BYTES.is_multiple_of(64));
const _: () = assert!(ARENA2_PRO_CUMULATIVE_BYTES.is_multiple_of(64));
const _: () = assert!(ARENA3_ULTRA_CUMULATIVE_BYTES.is_multiple_of(64));
const _: () = assert!(offset_of!(Arena0LiteWire, meta_and_pooled_pq) == 0);
const _: () = assert!(offset_of!(Arena0LiteWire, strip_0) == 512);
const _: () = assert!(CONTROL_BUS_V5_BASE.is_multiple_of(64));
const _: () = assert!(
    STRIP_BASES[0] < STRIP_BASES[1]
        && STRIP_BASES[1] < STRIP_BASES[2]
        && STRIP_BASES[2] < STRIP_BASES[3]
);
const _: () = assert!(
    T_DENSE_BASES[0].is_multiple_of(64)
        && T_DENSE_BASES[1].is_multiple_of(64)
        && T_DENSE_BASES[2].is_multiple_of(64)
        && T_DENSE_BASES[3].is_multiple_of(64)
);
const _: () = assert!(
    L_MODAL_BASES[0].is_multiple_of(64)
        && L_MODAL_BASES[1].is_multiple_of(64)
        && L_MODAL_BASES[2].is_multiple_of(64)
        && L_MODAL_BASES[3].is_multiple_of(64)
);
const _: () = assert!(
    T_SPARSE_ER_BASES[0].is_multiple_of(64)
        && T_SPARSE_ER_BASES[1].is_multiple_of(64)
        && T_SPARSE_ER_BASES[2].is_multiple_of(64)
        && T_SPARSE_ER_BASES[3].is_multiple_of(64)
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
            t_dense_lite: ConvolverFir32Wire::new_zeroed(),
            l_modal_lite: [LModalSvfQuadWire::neutral(); 2],
            t_sparse_er_lite: SparseErBank8Wire::new_zeroed(),
            transport_lite: TransportQuadWire::new_zeroed(),
            control_bus: ControlBusV5Wire::inactive_default(),
        }
    }
}

impl Arena1FullDeltaWire {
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

impl Arena2ProDeltaWire {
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

impl Arena3UltraDeltaWire {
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
