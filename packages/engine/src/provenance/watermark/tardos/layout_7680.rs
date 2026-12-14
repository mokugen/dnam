//! Canonical `0..7,680` Disjoint Live-Carrier Coordinate Partition (`64` Role A, `576` Role B
//! `F32`, and `4,080` Role B `fp16` = `4,720` active + `2,960` zero tail) derived strictly from
//! `dnam_vm::bin` `#[repr(C)]` `SONA v5.0` wire offsets via `core::mem::offset_of!`
//! (`ref[sec.watermark.tardos-code]`, `ref[repo.code.constant-eval-and-derivations]`).

use core::mem::offset_of;

use crate::provenance::TARDOS_CASCADE_WEIGHTS;
use dnam_kernels::SONA_V5_FEATURES_PER_STRIP;
use dnam_vm::bin::{
    ARENA_TIER_BYTES, Arena0LiteWire, Arena1FullDeltaWire, Arena2ProDeltaWire,
    Arena3UltraDeltaWire, CONTROL_BUS_V5_WIRE_BYTES, ControlBusV5Wire, SONA_V5_STRIP_WIRE_BYTES,
    STRIP_BASES, SonaV5AtomicStripWire, T_REFL_BANK_TAPS as TRANSPORT_REFL_TAPS_PER_TIER,
    TransportReflectionBank16Wire,
};
use dnam_vm::control::gra::{
    GRA_MAX_M, GRA_NUM_STRIPS, GRA_OFF_OP_T_Q, GRA_OFF_Z_HEAD, GRA_OUT_DELTA_DIM, GRA_Z_HEAD_DIM,
};

const ARENA_LITE_BYTES: usize = ARENA_TIER_BYTES[0];
const ARENA_FULL_BYTES: usize = ARENA_TIER_BYTES[1];
const ARENA_PRO_BYTES: usize = ARENA_TIER_BYTES[2];
const ARENA_ULTRA_BYTES: usize = ARENA_TIER_BYTES[3];

const ROLE_A_PER_TIER: usize = 16;
const STRIP_W_RO_F32_COORDS: usize = 2 * SONA_V5_FEATURES_PER_STRIP; // 56
const STRIP_W_RO_HEAD_FP16_COORDS: usize = GRA_Z_HEAD_DIM * 2 * SONA_V5_FEATURES_PER_STRIP; // 448
const REFL_GAINS_F32_COORDS: usize = 2 * TRANSPORT_REFL_TAPS_PER_TIER; // 32

const STRIP_W_RO_OFF: usize = offset_of!(SonaV5AtomicStripWire, w_ro_lr_f32);
const STRIP_W_RO_HEAD_OFF: usize = offset_of!(SonaV5AtomicStripWire, w_ro_head_fp16);
const REFL_GAIN_L_OFF: usize = offset_of!(TransportReflectionBank16Wire, gain_l_f32);

const A0_STRIP0: usize = offset_of!(Arena0LiteWire, strip_0);
const A0_REFL: usize = offset_of!(Arena0LiteWire, reflections_lite);
const A0_CTRL: usize = offset_of!(Arena0LiteWire, control_bus);
const A0_GRA_V_PROTO: usize = A0_CTRL + offset_of!(ControlBusV5Wire, v_proto_fp16);
const A0_GRA_W_RAT_DIRECT: usize = A0_CTRL + offset_of!(ControlBusV5Wire, w_rat_direct_fp16);

/// Purely linear `GRA` readout rows per prototype (`z_head[0..8]` + `g_strip[0..8]` = `16` rows,
/// excluding nonlinear/pole/delay/bitcrusher `stage_targets[0..32]`, `slot31_r`, `z_stage[0..16]`,
/// and `op_t_q[0..16]`).
pub const TARDOS_GRA_LINEAR_ROWS: usize = GRA_Z_HEAD_DIM + GRA_NUM_STRIPS;

const GRA_V_PROTO_LINEAR_PROTOS: usize = GRA_MAX_M - 1; // 15
const GRA_V_PROTO_FP16_COORDS: usize = GRA_V_PROTO_LINEAR_PROTOS * TARDOS_GRA_LINEAR_ROWS; // 240
const GRA_W_RAT_DIRECT_FP16_COORDS: usize = TARDOS_GRA_LINEAR_ROWS * GRA_MAX_M; // 256

const _: () = assert!(TARDOS_GRA_LINEAR_ROWS == 16);
const _: () = assert!(GRA_OFF_Z_HEAD + TARDOS_GRA_LINEAR_ROWS == GRA_OFF_OP_T_Q);
const _: () = assert!(
    offset_of!(TransportReflectionBank16Wire, gain_r_f32)
        == REFL_GAIN_L_OFF + TRANSPORT_REFL_TAPS_PER_TIER * 4
);

const T0_START: usize = 0;
const T0_F32_START: usize = T0_START + ROLE_A_PER_TIER; // 16
const T0_REFL_START: usize = T0_F32_START + STRIP_W_RO_F32_COORDS; // 72
const T0_FP16_START: usize = T0_REFL_START + REFL_GAINS_F32_COORDS; // 104
pub(crate) const T0_GRA_V_PROTO_START: usize = T0_FP16_START + STRIP_W_RO_HEAD_FP16_COORDS; // 552
pub(crate) const T0_GRA_V_PROTO_END: usize = T0_GRA_V_PROTO_START + GRA_V_PROTO_FP16_COORDS; // 792
pub(crate) const T0_GRA_W_RAT_START: usize = T0_GRA_V_PROTO_END; // 792
pub(crate) const T0_END: usize = T0_GRA_W_RAT_START + GRA_W_RAT_DIRECT_FP16_COORDS; // 1_048

const T1_START: usize = T0_END; // 1_048
const T1_F32_START: usize = T1_START + ROLE_A_PER_TIER; // 1_064
const T1_REFL_START: usize = T1_F32_START + STRIP_W_RO_F32_COORDS; // 1_120
const T1_FP16_START: usize = T1_REFL_START + REFL_GAINS_F32_COORDS; // 1_152
const T1_END: usize = T1_FP16_START + STRIP_W_RO_HEAD_FP16_COORDS; // 1_600

const T2_START: usize = T1_END; // 1_600
const T2_F32_START: usize = T2_START + ROLE_A_PER_TIER; // 1_616
const T2_REFL_START: usize = T2_F32_START + 2 * STRIP_W_RO_F32_COORDS; // 1_728
const T2_FP16_START: usize = T2_REFL_START + REFL_GAINS_F32_COORDS; // 1_760
const T2_END: usize = T2_FP16_START + 2 * STRIP_W_RO_HEAD_FP16_COORDS; // 2_656

const T3_START: usize = T2_END; // 2_656
const T3_F32_START: usize = T3_START + ROLE_A_PER_TIER; // 2_672
const T3_REFL_START: usize = T3_F32_START + 4 * STRIP_W_RO_F32_COORDS; // 2_896
const T3_FP16_START: usize = T3_REFL_START + REFL_GAINS_F32_COORDS; // 2_928
const T3_END: usize = T3_FP16_START + 4 * STRIP_W_RO_HEAD_FP16_COORDS; // 4_720

const fn v_proto_linear_span(proto_idx: usize) -> TardosSpan {
    let start_idx = T0_GRA_V_PROTO_START + proto_idx * TARDOS_GRA_LINEAR_ROWS;
    TardosSpan {
        tier: 0,
        start_idx,
        end_idx: start_idx + TARDOS_GRA_LINEAR_ROWS,
        byte_base: A0_GRA_V_PROTO + (proto_idx * GRA_OUT_DELTA_DIM + GRA_OFF_Z_HEAD) * 2,
        is_z_head_coupled: true,
    }
}

const A1_STRIP1: usize = ARENA_LITE_BYTES + offset_of!(Arena1FullDeltaWire, strip_1);
const A1_REFL: usize = ARENA_LITE_BYTES + offset_of!(Arena1FullDeltaWire, reflections_full);

const A2_STRIPS: usize = ARENA_FULL_BYTES + offset_of!(Arena2ProDeltaWire, strips_pro);
const A2_REFL: usize = ARENA_FULL_BYTES + offset_of!(Arena2ProDeltaWire, reflections_pro);

const A3_STRIPS: usize = ARENA_PRO_BYTES + offset_of!(Arena3UltraDeltaWire, strips_ultra);
const A3_REFL: usize = ARENA_PRO_BYTES + offset_of!(Arena3UltraDeltaWire, reflections_ultra);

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
    (T0_START, T0_FP16_START, STRIP_BASES[0]),
    (T1_START, T1_FP16_START, STRIP_BASES[1]),
    (T2_START, T2_FP16_START, STRIP_BASES[2]),
    (T3_START, T3_FP16_START, STRIP_BASES[3]),
];

/// Contiguous `fp16` (`U16`) Role B span bounds per tier `[start, end, byte_base)`.
pub const TARDOS_W_READOUT_FP16_RANGES: [(usize, usize, usize); 4] = [
    (T0_FP16_START, T0_END, A0_STRIP0 + STRIP_W_RO_HEAD_OFF),
    (T1_FP16_START, T1_END, A1_STRIP1 + STRIP_W_RO_HEAD_OFF),
    (T2_FP16_START, T2_END, A2_STRIPS + STRIP_W_RO_HEAD_OFF),
    (T3_FP16_START, T3_END, A3_STRIPS + STRIP_W_RO_HEAD_OFF),
];

/// Total active Tardos coordinate count across `Arena 0..3` (`64` Role A + `576` F32 + `4,080` fp16).
pub const TARDOS_ACTIVE_COORDS: usize = T3_END;

/// Exact per-tier coordinate bounds `(tier_start_idx, tier_end_idx)` across `0..4,720`
/// (`[1_048, 552, 1_056, 2_064]`).
pub(crate) const TARDOS_TIER_INDEX_BOUNDS: [(usize, usize); 4] = [
    (T0_START, T0_END),
    (T1_START, T1_END),
    (T2_START, T2_END),
    (T3_START, T3_END),
];

/// Complete disjoint Role B live `F32` carrier spans across `Arena 0..3` (`576` binary32 weights:
/// `8 * 56 = 448` strip `w_ro_lr_f32[2][28]` + `4 * 32 = 128` `1x` `T` reflection `gain_l/r_f32`).
pub(crate) const TARDOS_F32_SPANS: &[TardosSpan] = &[
    // Tier 0 (Arena 0): 16..104 (88 live F32)
    TardosSpan {
        tier: 0,
        start_idx: T0_F32_START,
        end_idx: T0_REFL_START,
        byte_base: A0_STRIP0 + STRIP_W_RO_OFF,
        is_z_head_coupled: false,
    },
    TardosSpan {
        tier: 0,
        start_idx: T0_REFL_START,
        end_idx: T0_FP16_START,
        byte_base: A0_REFL + REFL_GAIN_L_OFF,
        is_z_head_coupled: false,
    },
    // Tier 1 (Arena 1): 1_064..1_152 (88 live F32)
    TardosSpan {
        tier: 1,
        start_idx: T1_F32_START,
        end_idx: T1_REFL_START,
        byte_base: A1_STRIP1 + STRIP_W_RO_OFF,
        is_z_head_coupled: false,
    },
    TardosSpan {
        tier: 1,
        start_idx: T1_REFL_START,
        end_idx: T1_FP16_START,
        byte_base: A1_REFL + REFL_GAIN_L_OFF,
        is_z_head_coupled: false,
    },
    // Tier 2 (Arena 2): 1_616..1_760 (144 live F32)
    TardosSpan {
        tier: 2,
        start_idx: T2_F32_START,
        end_idx: T2_F32_START + STRIP_W_RO_F32_COORDS,
        byte_base: A2_STRIPS + STRIP_W_RO_OFF,
        is_z_head_coupled: false,
    },
    TardosSpan {
        tier: 2,
        start_idx: T2_F32_START + STRIP_W_RO_F32_COORDS,
        end_idx: T2_REFL_START,
        byte_base: A2_STRIPS + SONA_V5_STRIP_WIRE_BYTES + STRIP_W_RO_OFF,
        is_z_head_coupled: false,
    },
    TardosSpan {
        tier: 2,
        start_idx: T2_REFL_START,
        end_idx: T2_FP16_START,
        byte_base: A2_REFL + REFL_GAIN_L_OFF,
        is_z_head_coupled: false,
    },
    // Tier 3 (Arena 3): 2_672..2_928 (256 live F32)
    TardosSpan {
        tier: 3,
        start_idx: T3_F32_START,
        end_idx: T3_F32_START + STRIP_W_RO_F32_COORDS,
        byte_base: A3_STRIPS + STRIP_W_RO_OFF,
        is_z_head_coupled: false,
    },
    TardosSpan {
        tier: 3,
        start_idx: T3_F32_START + STRIP_W_RO_F32_COORDS,
        end_idx: T3_F32_START + 2 * STRIP_W_RO_F32_COORDS,
        byte_base: A3_STRIPS + SONA_V5_STRIP_WIRE_BYTES + STRIP_W_RO_OFF,
        is_z_head_coupled: false,
    },
    TardosSpan {
        tier: 3,
        start_idx: T3_F32_START + 2 * STRIP_W_RO_F32_COORDS,
        end_idx: T3_F32_START + 3 * STRIP_W_RO_F32_COORDS,
        byte_base: A3_STRIPS + 2 * SONA_V5_STRIP_WIRE_BYTES + STRIP_W_RO_OFF,
        is_z_head_coupled: false,
    },
    TardosSpan {
        tier: 3,
        start_idx: T3_F32_START + 3 * STRIP_W_RO_F32_COORDS,
        end_idx: T3_REFL_START,
        byte_base: A3_STRIPS + 3 * SONA_V5_STRIP_WIRE_BYTES + STRIP_W_RO_OFF,
        is_z_head_coupled: false,
    },
    TardosSpan {
        tier: 3,
        start_idx: T3_REFL_START,
        end_idx: T3_FP16_START,
        byte_base: A3_REFL + REFL_GAIN_L_OFF,
        is_z_head_coupled: false,
    },
];

/// Complete disjoint Role B live `fp16` (`U16`) carrier spans across `Arena 0..3`
/// (`4,080` binary16 weights: `W_ro_head[8][2][28]` across strips `0..8` + Arena 0 `GRA` linear
/// readout rows `49..65` (`z_head[0..8]` + `g_strip[0..8]`) of `v_proto_fp16` and `w_rat_direct_fp16`).
pub(crate) const TARDOS_FP16_SPANS: &[TardosSpan] = &[
    // Tier 0 (Arena 0): 104..1_048 (944 live fp16: 448 W_ro_head + 240 v_proto[49..65] + 256 w_rat_direct[49..65])
    TardosSpan {
        tier: 0,
        start_idx: T0_FP16_START,
        end_idx: T0_GRA_V_PROTO_START,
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
        start_idx: T0_GRA_W_RAT_START,
        end_idx: T0_END,
        byte_base: A0_GRA_W_RAT_DIRECT + (GRA_OFF_Z_HEAD * GRA_MAX_M) * 2,
        is_z_head_coupled: true,
    },
    // Tier 1 (Arena 1): 1_152..1_600 (448 live fp16)
    TardosSpan {
        tier: 1,
        start_idx: T1_FP16_START,
        end_idx: T1_END,
        byte_base: A1_STRIP1 + STRIP_W_RO_HEAD_OFF,
        is_z_head_coupled: true,
    },
    // Tier 2 (Arena 2): 1_760..2_656 (896 live fp16)
    TardosSpan {
        tier: 2,
        start_idx: T2_FP16_START,
        end_idx: T2_FP16_START + STRIP_W_RO_HEAD_FP16_COORDS,
        byte_base: A2_STRIPS + STRIP_W_RO_HEAD_OFF,
        is_z_head_coupled: true,
    },
    TardosSpan {
        tier: 2,
        start_idx: T2_FP16_START + STRIP_W_RO_HEAD_FP16_COORDS,
        end_idx: T2_END,
        byte_base: A2_STRIPS + SONA_V5_STRIP_WIRE_BYTES + STRIP_W_RO_HEAD_OFF,
        is_z_head_coupled: true,
    },
    // Tier 3 (Arena 3): 2_928..4_720 (1_792 live fp16)
    TardosSpan {
        tier: 3,
        start_idx: T3_FP16_START,
        end_idx: T3_FP16_START + STRIP_W_RO_HEAD_FP16_COORDS,
        byte_base: A3_STRIPS + STRIP_W_RO_HEAD_OFF,
        is_z_head_coupled: true,
    },
    TardosSpan {
        tier: 3,
        start_idx: T3_FP16_START + STRIP_W_RO_HEAD_FP16_COORDS,
        end_idx: T3_FP16_START + 2 * STRIP_W_RO_HEAD_FP16_COORDS,
        byte_base: A3_STRIPS + SONA_V5_STRIP_WIRE_BYTES + STRIP_W_RO_HEAD_OFF,
        is_z_head_coupled: true,
    },
    TardosSpan {
        tier: 3,
        start_idx: T3_FP16_START + 2 * STRIP_W_RO_HEAD_FP16_COORDS,
        end_idx: T3_FP16_START + 3 * STRIP_W_RO_HEAD_FP16_COORDS,
        byte_base: A3_STRIPS + 2 * SONA_V5_STRIP_WIRE_BYTES + STRIP_W_RO_HEAD_OFF,
        is_z_head_coupled: true,
    },
    TardosSpan {
        tier: 3,
        start_idx: T3_FP16_START + 3 * STRIP_W_RO_HEAD_FP16_COORDS,
        end_idx: T3_END,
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
    let excluded: [(usize, usize); 19] = [
        // Arena 0 meta + pooled P/Q/D_0 front-end sensing & temporal route
        (
            offset_of!(Arena0LiteWire, meta_and_pooled_pq),
            offset_of!(Arena0LiteWire, strip_0),
        ),
        // Nonlinear strip 0..3 atoms (w_in, w_hwy, w_vt, stages_l[0..6], stages_m[0..5], stages_d, stages_s, post_s3_b_modal)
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
        // Continuous reflection lags & damping poles (bytes 0..128 of TransportReflectionBank16Wire across Arena 0..3)
        (A0_REFL, A0_REFL + REFL_GAIN_L_OFF),
        (A1_REFL, A1_REFL + REFL_GAIN_L_OFF),
        (A2_REFL, A2_REFL + REFL_GAIN_L_OFF),
        (A3_REFL, A3_REFL + REFL_GAIN_L_OFF),
        // TransportQuadWire blocks across Arena 0..3
        (
            offset_of!(Arena0LiteWire, transport_lite),
            offset_of!(Arena0LiteWire, control_bus),
        ),
        (
            ARENA_LITE_BYTES + offset_of!(Arena1FullDeltaWire, transport_full),
            ARENA_FULL_BYTES,
        ),
        (
            ARENA_FULL_BYTES + offset_of!(Arena2ProDeltaWire, transport_pro),
            ARENA_PRO_BYTES,
        ),
        (
            ARENA_PRO_BYTES + offset_of!(Arena3UltraDeltaWire, transport_ultra),
            ARENA_ULTRA_BYTES,
        ),
        // ControlBusV5Wire header + SwiGLU/Padé + dynamic LFO/env weights + _pad_64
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

    // Verify every prototype row k in 0..15 excludes v_proto_fp16[k][0..49] and [65..81].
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

const _: () = assert!(sum_span_counts(TARDOS_F32_SPANS) == 576);
const _: () = assert!(sum_span_counts(TARDOS_FP16_SPANS) == 4_080);
const _: () = assert!(
    64 + sum_span_counts(TARDOS_F32_SPANS) + sum_span_counts(TARDOS_FP16_SPANS)
        == TARDOS_ACTIVE_COORDS
);
const _: () = assert!(TARDOS_ACTIVE_COORDS == 4_720);
const _: () = assert!(TARDOS_ACTIVE_COORDS <= TARDOS_CASCADE_WEIGHTS);
const _: () = assert!(verify_all_spans_disjoint_and_in_bounds());
const _: () = assert!(verify_excluded_regions_untouched());

#[cfg(test)]
mod tests {
    use super::*;

    /// verify[sec.watermark.tardos-code]
    #[test]
    fn test_tardos_live_carrier_layout_disjoint_and_excludes_all_nonlinear_and_pole_regions() {
        assert_eq!(sum_span_counts(TARDOS_F32_SPANS), 576);
        assert_eq!(sum_span_counts(TARDOS_FP16_SPANS), 4_080);
        assert_eq!(TARDOS_ACTIVE_COORDS, 4_720);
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
