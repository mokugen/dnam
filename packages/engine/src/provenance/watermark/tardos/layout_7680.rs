//! Canonical `0..7,680` Disjoint Live-Carrier Coordinate Partition (`64` Role A, `768` Role B `F32`,
//! and `3,568` Role B `fp16` = `4,400` active + `3,280` zero tail) derived strictly from
//! `dnam_vm::bin` `#[repr(C)]` SONA v5.0 wire offsets via `core::mem::offset_of!`
//! (`ref[sec.watermark.tardos-code]`, `ref[repo.code.constant-eval-and-derivations]`).

use core::mem::{offset_of, size_of};

use crate::provenance::TARDOS_CASCADE_WEIGHTS;
use dnam_vm::bin::{
    ARENA_TIER_BYTES, Arena0LiteWire, Arena1FullDeltaWire, Arena2ProDeltaWire,
    Arena3UltraDeltaWire, CONTROL_BUS_V5_WIRE_BYTES, ControlBusV5Wire, LModalSvfQuadWire,
    SONA_V5_STRIP_WIRE_BYTES, STRIP_BASES, SonaV5AtomicStripWire,
};
use dnam_vm::control::gra::{
    GRA_MAX_M, GRA_NUM_STRIPS, GRA_OFF_OP_T_Q, GRA_OFF_Z_HEAD, GRA_OUT_DELTA_DIM, GRA_Z_HEAD_DIM,
};

const ARENA_LITE_BYTES: usize = ARENA_TIER_BYTES[0];
const ARENA_FULL_BYTES: usize = ARENA_TIER_BYTES[1];
const ARENA_PRO_BYTES: usize = ARENA_TIER_BYTES[2];
const ARENA_ULTRA_BYTES: usize = ARENA_TIER_BYTES[3];

const STRIP_W_RO_OFF: usize = offset_of!(SonaV5AtomicStripWire, w_ro_lr_f32);
const STRIP_W_RO_HEAD_OFF: usize = offset_of!(SonaV5AtomicStripWire, w_ro_head_fp16);
const L_MODAL_READOUT_OFF: usize = offset_of!(LModalSvfQuadWire, w_lp_l);
const L_MODAL_QUAD_BYTES: usize = size_of::<LModalSvfQuadWire>();

const A0_STRIP0: usize = offset_of!(Arena0LiteWire, strip_0);
const A0_TDENSE: usize = offset_of!(Arena0LiteWire, t_dense_lite);
const A0_LMODAL: usize = offset_of!(Arena0LiteWire, l_modal_lite);
const A0_CTRL: usize = offset_of!(Arena0LiteWire, control_bus);
const A0_GRA_V_PROTO: usize = A0_CTRL + offset_of!(ControlBusV5Wire, v_proto_fp16);
const A0_GRA_W_RAT_DIRECT: usize = A0_CTRL + offset_of!(ControlBusV5Wire, w_rat_direct_fp16);

/// Purely linear `GRA` readout rows per prototype (`z_head[0..8]` + `g_strip[0..8]` = `16` rows,
/// excluding nonlinear/pole/delay/bitcrusher `stage_targets[0..32]`, `slot31_r`, `z_stage[0..16]`,
/// and `op_t_q[0..16]`).
pub const TARDOS_GRA_LINEAR_ROWS: usize = GRA_Z_HEAD_DIM + GRA_NUM_STRIPS;

const _: () = assert!(TARDOS_GRA_LINEAR_ROWS == 16);
const _: () = assert!(GRA_OFF_Z_HEAD + TARDOS_GRA_LINEAR_ROWS == GRA_OFF_OP_T_Q);

const fn v_proto_linear_span(proto_idx: usize) -> TardosSpan {
    let start_idx = 544 + proto_idx * TARDOS_GRA_LINEAR_ROWS;
    TardosSpan {
        tier: 0,
        start_idx,
        end_idx: start_idx + TARDOS_GRA_LINEAR_ROWS,
        byte_base: A0_GRA_V_PROTO + (proto_idx * GRA_OUT_DELTA_DIM + GRA_OFF_Z_HEAD) * 2,
        is_z_head_coupled: true,
    }
}

const A1_STRIP1: usize = ARENA_LITE_BYTES + offset_of!(Arena1FullDeltaWire, strip_1);
const A1_TDENSE: usize = ARENA_LITE_BYTES + offset_of!(Arena1FullDeltaWire, t_dense_full);
const A1_LMODAL: usize = ARENA_LITE_BYTES + offset_of!(Arena1FullDeltaWire, l_modal_full);

const A2_STRIPS: usize = ARENA_FULL_BYTES + offset_of!(Arena2ProDeltaWire, strips_pro);
const A2_TDENSE: usize = ARENA_FULL_BYTES + offset_of!(Arena2ProDeltaWire, t_dense_pro);
const A2_LMODAL: usize = ARENA_FULL_BYTES + offset_of!(Arena2ProDeltaWire, l_modal_pro);

const A3_STRIPS: usize = ARENA_PRO_BYTES + offset_of!(Arena3UltraDeltaWire, strips_ultra);
const A3_TDENSE: usize = ARENA_PRO_BYTES + offset_of!(Arena3UltraDeltaWire, t_dense_ultra);
const A3_LMODAL: usize = ARENA_PRO_BYTES + offset_of!(Arena3UltraDeltaWire, l_modal_ultra);

/// Descriptor for one contiguous live-carrier span in the `0..7,680` Tardos partition.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TardosSpan {
    pub(crate) tier: u8,
    pub(crate) start_idx: usize,
    pub(crate) end_idx: usize,
    pub(crate) byte_base: usize,
    pub(crate) is_z_head_coupled: bool,
}

impl TardosSpan {
    #[inline]
    pub(crate) const fn len(&self) -> usize {
        self.end_idx - self.start_idx
    }
}

/// Cumulative `[start, end, role_a_protected_base)` tier headers (`Role A` `16` zeroed coords lead each tier).
/// `role_a_protected_base` points to the tier's first strip's excluded nonlinear header atoms (`64 B`).
pub const TARDOS_CASCADE_RANGES: [(usize, usize, usize); 4] = [
    (0, 160, STRIP_BASES[0]),
    (1_040, 1_168, STRIP_BASES[1]),
    (1_552, 1_792, STRIP_BASES[2]),
    (2_560, 2_864, STRIP_BASES[3]),
];

/// Contiguous `fp16` (`U16`) Role B span bounds per tier `[start, end, byte_base)`.
pub const TARDOS_W_READOUT_FP16_RANGES: [(usize, usize, usize); 4] = [
    (160, 1_040, A0_STRIP0 + STRIP_W_RO_HEAD_OFF),
    (1_168, 1_552, A1_STRIP1 + STRIP_W_RO_HEAD_OFF),
    (1_792, 2_560, A2_STRIPS + STRIP_W_RO_HEAD_OFF),
    (2_864, 4_400, A3_STRIPS + STRIP_W_RO_HEAD_OFF),
];

/// Total active Tardos coordinate count across `Arena 0..3` (`64` Role A + `768` F32 + `3,568` fp16).
pub const TARDOS_ACTIVE_COORDS: usize = 4_400;

/// Exact per-tier coordinate bounds `(tier_start_idx, tier_end_idx)` across `0..4,400`
/// (`[1_040, 512, 1_008, 1_840]`).
pub(crate) const TARDOS_TIER_INDEX_BOUNDS: [(usize, usize); 4] =
    [(0, 1_040), (1_040, 1_552), (1_552, 2_560), (2_560, 4_400)];

/// Complete disjoint Role B live `F32` carrier spans across `Arena 0..3` (`768` binary32 weights).
pub(crate) const TARDOS_F32_SPANS: &[TardosSpan] = &[
    // Tier 0 (Arena 0): 16..160 (144 live F32)
    TardosSpan {
        tier: 0,
        start_idx: 16,
        end_idx: 64,
        byte_base: A0_STRIP0 + STRIP_W_RO_OFF,
        is_z_head_coupled: false,
    },
    TardosSpan {
        tier: 0,
        start_idx: 64,
        end_idx: 128,
        byte_base: A0_TDENSE,
        is_z_head_coupled: false,
    },
    TardosSpan {
        tier: 0,
        start_idx: 128,
        end_idx: 144,
        byte_base: A0_LMODAL + L_MODAL_READOUT_OFF,
        is_z_head_coupled: false,
    },
    TardosSpan {
        tier: 0,
        start_idx: 144,
        end_idx: 160,
        byte_base: A0_LMODAL + L_MODAL_QUAD_BYTES + L_MODAL_READOUT_OFF,
        is_z_head_coupled: false,
    },
    // Tier 1 (Arena 1): 1_056..1_168 (112 live F32)
    TardosSpan {
        tier: 1,
        start_idx: 1_056,
        end_idx: 1_104,
        byte_base: A1_STRIP1 + STRIP_W_RO_OFF,
        is_z_head_coupled: false,
    },
    TardosSpan {
        tier: 1,
        start_idx: 1_104,
        end_idx: 1_136,
        byte_base: A1_TDENSE,
        is_z_head_coupled: false,
    },
    TardosSpan {
        tier: 1,
        start_idx: 1_136,
        end_idx: 1_152,
        byte_base: A1_LMODAL + L_MODAL_READOUT_OFF,
        is_z_head_coupled: false,
    },
    TardosSpan {
        tier: 1,
        start_idx: 1_152,
        end_idx: 1_168,
        byte_base: A1_LMODAL + L_MODAL_QUAD_BYTES + L_MODAL_READOUT_OFF,
        is_z_head_coupled: false,
    },
    // Tier 2 (Arena 2): 1_568..1_792 (224 live F32)
    TardosSpan {
        tier: 2,
        start_idx: 1_568,
        end_idx: 1_616,
        byte_base: A2_STRIPS + STRIP_W_RO_OFF,
        is_z_head_coupled: false,
    },
    TardosSpan {
        tier: 2,
        start_idx: 1_616,
        end_idx: 1_664,
        byte_base: A2_STRIPS + SONA_V5_STRIP_WIRE_BYTES + STRIP_W_RO_OFF,
        is_z_head_coupled: false,
    },
    TardosSpan {
        tier: 2,
        start_idx: 1_664,
        end_idx: 1_760,
        byte_base: A2_TDENSE,
        is_z_head_coupled: false,
    },
    TardosSpan {
        tier: 2,
        start_idx: 1_760,
        end_idx: 1_776,
        byte_base: A2_LMODAL + L_MODAL_READOUT_OFF,
        is_z_head_coupled: false,
    },
    TardosSpan {
        tier: 2,
        start_idx: 1_776,
        end_idx: 1_792,
        byte_base: A2_LMODAL + L_MODAL_QUAD_BYTES + L_MODAL_READOUT_OFF,
        is_z_head_coupled: false,
    },
    // Tier 3 (Arena 3): 2_576..2_864 (288 live F32)
    TardosSpan {
        tier: 3,
        start_idx: 2_576,
        end_idx: 2_624,
        byte_base: A3_STRIPS + STRIP_W_RO_OFF,
        is_z_head_coupled: false,
    },
    TardosSpan {
        tier: 3,
        start_idx: 2_624,
        end_idx: 2_672,
        byte_base: A3_STRIPS + SONA_V5_STRIP_WIRE_BYTES + STRIP_W_RO_OFF,
        is_z_head_coupled: false,
    },
    TardosSpan {
        tier: 3,
        start_idx: 2_672,
        end_idx: 2_720,
        byte_base: A3_STRIPS + 2 * SONA_V5_STRIP_WIRE_BYTES + STRIP_W_RO_OFF,
        is_z_head_coupled: false,
    },
    TardosSpan {
        tier: 3,
        start_idx: 2_720,
        end_idx: 2_768,
        byte_base: A3_STRIPS + 3 * SONA_V5_STRIP_WIRE_BYTES + STRIP_W_RO_OFF,
        is_z_head_coupled: false,
    },
    TardosSpan {
        tier: 3,
        start_idx: 2_768,
        end_idx: 2_832,
        byte_base: A3_TDENSE,
        is_z_head_coupled: false,
    },
    TardosSpan {
        tier: 3,
        start_idx: 2_832,
        end_idx: 2_848,
        byte_base: A3_LMODAL + L_MODAL_READOUT_OFF,
        is_z_head_coupled: false,
    },
    TardosSpan {
        tier: 3,
        start_idx: 2_848,
        end_idx: 2_864,
        byte_base: A3_LMODAL + L_MODAL_QUAD_BYTES + L_MODAL_READOUT_OFF,
        is_z_head_coupled: false,
    },
];

/// Complete disjoint Role B live `fp16` (`U16`) carrier spans across `Arena 0..3`
/// (`3,568` binary16 weights: `W_ro_head[8][2][24]` across strips `0..8` + Arena 0 `GRA` linear
/// readout rows `49..65` (`z_head[0..8]` + `g_strip[0..8]`) of `v_proto_fp16` and `w_rat_direct_fp16`).
pub(crate) const TARDOS_FP16_SPANS: &[TardosSpan] = &[
    // Tier 0 (Arena 0): 160..1_040 (880 live fp16: 384 W_ro_head + 240 v_proto[49..65] + 256 w_rat_direct[49..65])
    TardosSpan {
        tier: 0,
        start_idx: 160,
        end_idx: 544,
        byte_base: A0_STRIP0 + STRIP_W_RO_HEAD_OFF,
        is_z_head_coupled: true,
    },
    v_proto_linear_span(0),
    v_proto_linear_span(1),
    v_proto_linear_span(2),
    v_proto_linear_span(3),
    v_proto_linear_span(4),
    v_proto_linear_span(5),
    v_proto_linear_span(6),
    v_proto_linear_span(7),
    v_proto_linear_span(8),
    v_proto_linear_span(9),
    v_proto_linear_span(10),
    v_proto_linear_span(11),
    v_proto_linear_span(12),
    v_proto_linear_span(13),
    v_proto_linear_span(14),
    TardosSpan {
        tier: 0,
        start_idx: 784,
        end_idx: 1_040,
        byte_base: A0_GRA_W_RAT_DIRECT + (GRA_OFF_Z_HEAD * GRA_MAX_M) * 2,
        is_z_head_coupled: true,
    },
    // Tier 1 (Arena 1): 1_168..1_552 (384 live fp16)
    TardosSpan {
        tier: 1,
        start_idx: 1_168,
        end_idx: 1_552,
        byte_base: A1_STRIP1 + STRIP_W_RO_HEAD_OFF,
        is_z_head_coupled: true,
    },
    // Tier 2 (Arena 2): 1_792..2_560 (768 live fp16)
    TardosSpan {
        tier: 2,
        start_idx: 1_792,
        end_idx: 2_176,
        byte_base: A2_STRIPS + STRIP_W_RO_HEAD_OFF,
        is_z_head_coupled: true,
    },
    TardosSpan {
        tier: 2,
        start_idx: 2_176,
        end_idx: 2_560,
        byte_base: A2_STRIPS + SONA_V5_STRIP_WIRE_BYTES + STRIP_W_RO_HEAD_OFF,
        is_z_head_coupled: true,
    },
    // Tier 3 (Arena 3): 2_864..4_400 (1_536 live fp16)
    TardosSpan {
        tier: 3,
        start_idx: 2_864,
        end_idx: 3_248,
        byte_base: A3_STRIPS + STRIP_W_RO_HEAD_OFF,
        is_z_head_coupled: true,
    },
    TardosSpan {
        tier: 3,
        start_idx: 3_248,
        end_idx: 3_632,
        byte_base: A3_STRIPS + SONA_V5_STRIP_WIRE_BYTES + STRIP_W_RO_HEAD_OFF,
        is_z_head_coupled: true,
    },
    TardosSpan {
        tier: 3,
        start_idx: 3_632,
        end_idx: 4_016,
        byte_base: A3_STRIPS + 2 * SONA_V5_STRIP_WIRE_BYTES + STRIP_W_RO_HEAD_OFF,
        is_z_head_coupled: true,
    },
    TardosSpan {
        tier: 3,
        start_idx: 4_016,
        end_idx: 4_400,
        byte_base: A3_STRIPS + 3 * SONA_V5_STRIP_WIRE_BYTES + STRIP_W_RO_HEAD_OFF,
        is_z_head_coupled: true,
    },
];

const fn sum_span_counts(spans: &[TardosSpan]) -> usize {
    let mut sum = 0;
    let mut i = 0;
    while i < spans.len() {
        sum += spans[i].len();
        i += 1;
    }
    sum
}

const fn tier_byte_range(tier: u8) -> (usize, usize) {
    match tier {
        0 => (0, ARENA_LITE_BYTES),
        1 => (ARENA_LITE_BYTES, ARENA_FULL_BYTES),
        2 => (ARENA_FULL_BYTES, ARENA_PRO_BYTES),
        _ => (ARENA_PRO_BYTES, ARENA_ULTRA_BYTES),
    }
}

const fn ranges_disjoint(a: (usize, usize), b: (usize, usize)) -> bool {
    a.1 <= b.0 || b.1 <= a.0
}

const fn span_byte_range(span: TardosSpan, elem_bytes: usize) -> (usize, usize) {
    (span.byte_base, span.byte_base + span.len() * elem_bytes)
}

const fn verify_all_spans_disjoint_and_in_bounds() -> bool {
    let mut i = 0;
    while i < TARDOS_F32_SPANS.len() {
        let a = TARDOS_F32_SPANS[i];
        let r_a = span_byte_range(a, 4);
        let t_a = tier_byte_range(a.tier);
        if a.end_idx <= a.start_idx || r_a.0 < t_a.0 || r_a.1 > t_a.1 {
            return false;
        }
        let mut j = i + 1;
        while j < TARDOS_F32_SPANS.len() {
            let b = TARDOS_F32_SPANS[j];
            if !ranges_disjoint((a.start_idx, a.end_idx), (b.start_idx, b.end_idx))
                || !ranges_disjoint(r_a, span_byte_range(b, 4))
            {
                return false;
            }
            j += 1;
        }
        let mut k = 0;
        while k < TARDOS_FP16_SPANS.len() {
            let c = TARDOS_FP16_SPANS[k];
            if !ranges_disjoint((a.start_idx, a.end_idx), (c.start_idx, c.end_idx))
                || !ranges_disjoint(r_a, span_byte_range(c, 2))
            {
                return false;
            }
            k += 1;
        }
        i += 1;
    }
    let mut p = 0;
    while p < TARDOS_FP16_SPANS.len() {
        let a = TARDOS_FP16_SPANS[p];
        let r_a = span_byte_range(a, 2);
        let t_a = tier_byte_range(a.tier);
        if a.end_idx <= a.start_idx || r_a.0 < t_a.0 || r_a.1 > t_a.1 {
            return false;
        }
        let mut q = p + 1;
        while q < TARDOS_FP16_SPANS.len() {
            let b = TARDOS_FP16_SPANS[q];
            if !ranges_disjoint((a.start_idx, a.end_idx), (b.start_idx, b.end_idx))
                || !ranges_disjoint(r_a, span_byte_range(b, 2))
            {
                return false;
            }
            q += 1;
        }
        p += 1;
    }
    true
}

const fn verify_excluded_regions_untouched() -> bool {
    let excluded: [(usize, usize); 16] = [
        // Arena 0 meta + pooled P/Q/T node routing
        (
            offset_of!(Arena0LiteWire, meta_and_pooled_pq),
            offset_of!(Arena0LiteWire, strip_0),
        ),
        // Nonlinear strip 0..3 atoms (w_in..stages_s)
        (A0_STRIP0, A0_STRIP0 + STRIP_W_RO_OFF),
        (A1_STRIP1, A1_STRIP1 + STRIP_W_RO_OFF),
        (A2_STRIPS, A2_STRIPS + STRIP_W_RO_OFF),
        (A3_STRIPS, A3_STRIPS + STRIP_W_RO_OFF),
        // Strip 0 z_stage weights & trailing padding
        (
            A0_STRIP0 + offset_of!(SonaV5AtomicStripWire, z_stage_l_g_fp16),
            A0_STRIP0 + STRIP_W_RO_HEAD_OFF,
        ),
        (
            A0_STRIP0 + offset_of!(SonaV5AtomicStripWire, _pad_64),
            A0_STRIP0 + SONA_V5_STRIP_WIRE_BYTES,
        ),
        // L_modal poles (log2_fc_hz, k, onset, c_cross, b_gamma) in Arena 0
        (A0_LMODAL, A0_LMODAL + L_MODAL_READOUT_OFF),
        // T_sparse_ER & TransportQuadWire across Arena 0..3
        (
            offset_of!(Arena0LiteWire, t_sparse_er_lite),
            offset_of!(Arena0LiteWire, control_bus),
        ),
        (
            ARENA_LITE_BYTES + offset_of!(Arena1FullDeltaWire, t_sparse_er_full),
            ARENA_FULL_BYTES,
        ),
        (
            ARENA_FULL_BYTES + offset_of!(Arena2ProDeltaWire, t_sparse_er_pro),
            ARENA_PRO_BYTES,
        ),
        (
            ARENA_PRO_BYTES + offset_of!(Arena3UltraDeltaWire, t_sparse_er_ultra),
            ARENA_ULTRA_BYTES,
        ),
        // ControlBusV5Wire header + SwiGLU/Padé + Stage 4 LFO/env dynamic weights + _pad_64
        (
            A0_CTRL,
            A0_CTRL + offset_of!(ControlBusV5Wire, v_proto_fp16),
        ),
        (
            A0_CTRL + offset_of!(ControlBusV5Wire, lfo_rate_knob_fp16),
            A0_CTRL + CONTROL_BUS_V5_WIRE_BYTES,
        ),
        // ControlBusV5Wire nonlinear/pole/delay/bitcrusher w_rat_direct_fp16 rows 0..49 & 65..81
        (
            A0_GRA_W_RAT_DIRECT,
            A0_GRA_W_RAT_DIRECT + (GRA_OFF_Z_HEAD * GRA_MAX_M) * 2,
        ),
        (
            A0_GRA_W_RAT_DIRECT + (GRA_OFF_OP_T_Q * GRA_MAX_M) * 2,
            A0_GRA_W_RAT_DIRECT + (GRA_OUT_DELTA_DIM * GRA_MAX_M) * 2,
        ),
    ];

    // Also verify every prototype row k in 0..15 excludes v_proto_fp16[k][0..49] and [65..81].
    let mut k = 0;
    while k < 15 {
        let base = A0_GRA_V_PROTO + k * GRA_OUT_DELTA_DIM * 2;
        let pre = (base, base + GRA_OFF_Z_HEAD * 2);
        let post = (base + GRA_OFF_OP_T_Q * 2, base + GRA_OUT_DELTA_DIM * 2);
        let mut j = 0;
        while j < TARDOS_FP16_SPANS.len() {
            let r = span_byte_range(TARDOS_FP16_SPANS[j], 2);
            if !ranges_disjoint(pre, r) || !ranges_disjoint(post, r) {
                return false;
            }
            j += 1;
        }
        k += 1;
    }

    let mut e = 0;
    while e < excluded.len() {
        let ex = excluded[e];
        let mut i = 0;
        while i < TARDOS_F32_SPANS.len() {
            if !ranges_disjoint(ex, span_byte_range(TARDOS_F32_SPANS[i], 4)) {
                return false;
            }
            i += 1;
        }
        let mut j = 0;
        while j < TARDOS_FP16_SPANS.len() {
            if !ranges_disjoint(ex, span_byte_range(TARDOS_FP16_SPANS[j], 2)) {
                return false;
            }
            j += 1;
        }
        e += 1;
    }
    true
}

const _: () = assert!(sum_span_counts(TARDOS_F32_SPANS) == 768);
const _: () = assert!(sum_span_counts(TARDOS_FP16_SPANS) == 3_568);
const _: () = assert!(
    64 + sum_span_counts(TARDOS_F32_SPANS) + sum_span_counts(TARDOS_FP16_SPANS)
        == TARDOS_ACTIVE_COORDS
);
const _: () = assert!(TARDOS_ACTIVE_COORDS <= TARDOS_CASCADE_WEIGHTS);
const _: () = assert!(verify_all_spans_disjoint_and_in_bounds());
const _: () = assert!(verify_excluded_regions_untouched());

#[cfg(test)]
mod tests {
    use super::*;

    /// verify[sec.watermark.tardos-code]
    #[test]
    fn test_tardos_live_carrier_layout_disjoint_and_excludes_all_nonlinear_and_pole_regions() {
        assert_eq!(sum_span_counts(TARDOS_F32_SPANS), 768);
        assert_eq!(sum_span_counts(TARDOS_FP16_SPANS), 3_568);
        assert!(verify_all_spans_disjoint_and_in_bounds());
        assert!(verify_excluded_regions_untouched());

        // Verify all 8 strips' nonlinear atoms, z_stage weights, and padding are strictly untouched.
        for &strip_base in &crate::provenance::watermark::STRIP_WIRE_OFFSETS_8 {
            let nl_range = (strip_base, strip_base + STRIP_W_RO_OFF);
            let z_stage_range = (
                strip_base + offset_of!(SonaV5AtomicStripWire, z_stage_l_g_fp16),
                strip_base + STRIP_W_RO_HEAD_OFF,
            );
            let pad_range = (
                strip_base + offset_of!(SonaV5AtomicStripWire, _pad_64),
                strip_base + SONA_V5_STRIP_WIRE_BYTES,
            );
            for span in TARDOS_F32_SPANS {
                let r = span_byte_range(*span, 4);
                assert!(ranges_disjoint(r, nl_range));
                assert!(ranges_disjoint(r, z_stage_range));
                assert!(ranges_disjoint(r, pad_range));
            }
            for span in TARDOS_FP16_SPANS {
                let r = span_byte_range(*span, 2);
                assert!(ranges_disjoint(r, nl_range));
                assert!(ranges_disjoint(r, z_stage_range));
                assert!(ranges_disjoint(r, pad_range));
            }
        }
    }
}
