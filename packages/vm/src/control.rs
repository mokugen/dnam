//! Parametric `3 kHz` `ControlBus` (`#[forbid(unsafe_code)]`, `--no-default-features` `!alloc`-capable),
//! conditional clamping, unified Arena 0 `AFARS` (`128` tier-sorted targets + `8`-D `SO(8)`-closed
//! `z_head`, `< 1.5 us` Bernstein convex-box BIBO verifier), `TSYN` tempo sync, and division-free
//! micro-ramped (`16..64`-frame switch toggle) dispatch (`ADR-0030`,
//! `ref[dsp.ctrl.op-m.ballistic-lfo]`, `ref[dsp.ctrl.dispatch.modulation-laws]`,
//! `ref[dsp.tempo.subdivisions]`).

pub mod afars;
pub mod bus;
pub mod descriptor;
pub mod tempo;

pub use afars::{
    AFARS_ENV_MAX_F32, AFARS_SLOT_ABSENT, AfarsBiboReportF32, AfarsCurve1DEvalBasis,
    AfarsPhysicalBasesF32, AfarsStaticCache, AfarsTargetLookup, afars_canonicalize_zero_f32,
    afars_hermite_basis_f32, afars_mobius_warp_f32, audit_afars_bibo_f32,
    audit_afars_bibo_with_bases_f32, eval_afars_dynamic_into, eval_afars_static_into,
    eval_afars_wire_point_f32, eval_clique_octant, eval_curve_1d_basis,
};
pub use bus::dispatch::{
    ANTI_ZIPPER_SNAP_EPS, DEFAULT_ANTI_ZIPPER_POLE, INV_RAMP_CHUNKS_F32, MICRO_RAMP_FRAMES,
    control_stride_for_rate, control_tick_ratio, micro_ramp_alpha_chunk,
    micro_ramp_alpha_for_chunks,
};
pub use bus::laws::eval_slot31_stereo_am_gains;
pub use bus::{
    AFARS_RAMP_OFF_TARGETS, AFARS_RAMP_OFF_Z_HEAD, AFARS_RAMP_VEC_LEN, AfarsRampBank, ControlBus,
    ControlBusBacking, ControlTsynBacking, DefaultControlBus, HostTempoPhaseLock,
    step_control_frame_default, step_control_tick_3khz_default,
};
pub use descriptor::{ConditionalClampRule, ControlClampDescriptor};
pub use tempo::{
    CANONICAL_SUBDIV_FREQ_RATIO_F64, CANONICAL_SUBDIV_PERIOD_BEATS_F64,
    CANONICAL_SUBDIV_QUARTER_IDX, CANONICAL_SUBDIVISION_RATIOS, ClockTrackerState,
    OrderedClockPulseTracker, TempoSyncEvalResult, TempoSyncMode, TransportJumpPolicy,
    TsynValueBuffers, apply_tsyn_table, apply_tsyn_table_with_subdiv, eval_3node_calibration_f64,
    eval_event_rate_aware_step, eval_tsyn_row_physical, eval_tsyn_row_physical_with_subdiv,
    eval_tsyn_target_value, eval_tsyn_target_value_with_subdiv, host_frame_q64_increment,
    invert_tsyn_lobatto_anchors, smooth_relock_q32_tick, subdivision_phase_q32,
};

pub use crate::math::trust_clip_outward_4d;

#[cfg(test)]
mod tests {
    use super::*;

    /// verify[dsp.zoh.ctrl-stride]
    #[test]
    fn test_control_stride_values_match_canonical_rates() {
        assert_eq!(control_stride_for_rate(44_100.0), 16);
        assert_eq!(control_stride_for_rate(48_000.0), 16);
        assert_eq!(control_stride_for_rate(88_200.0), 28);
        assert_eq!(control_stride_for_rate(96_000.0), 32);
        assert_eq!(control_stride_for_rate(176_400.0), 60);
        assert_eq!(control_stride_for_rate(192_000.0), 64);
        assert_eq!(control_stride_for_rate(352_800.0), 116);
        assert_eq!(control_stride_for_rate(384_000.0), 128);
        assert_eq!(micro_ramp_alpha_chunk(128), 0.03125);
        assert_eq!(micro_ramp_alpha_for_chunks(8), 0.125);
    }
}
