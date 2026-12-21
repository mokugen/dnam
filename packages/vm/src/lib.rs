//! Pure Rust `#![no_std]` + `!alloc`-capable zero-JSON `SONA v5.0` Virtual Machine (`dnam-vm`).
//!
//! Depends strictly on [`dnam_kernels`] and [`zerocopy`], isolating Layer 0 `.dnam-bin` (`"DNBN"` /
//! `"DBRM"` v5.0) loading, zero-mutation `REQ-5.6` tier truncation, multi-ISA `32-bit` SIMD
//! execution ([`math::MathBackend`]), cache-locked `4,032 B` `Lite` [`graph::SonaHotSlab`], and
//! unified Arena 0 `3 kHz` [`control::ControlBus`] + `40 B` `"TSYN"` tempo sync (`ADR-0030`,
//! `ref[sdk.rust.safe-rust-and-boundaries]`, `ref[container.dnam.vm-binary]`).

#![cfg_attr(not(any(feature = "std", test)), no_std)]
#![deny(unsafe_code)]
#![warn(unreachable_pub)]

#[cfg(feature = "alloc")]
extern crate alloc;

#[forbid(unsafe_code)]
pub mod bin;
#[forbid(unsafe_code)]
pub mod control;
#[forbid(unsafe_code)]
pub mod graph;
pub mod math;
pub mod types;
#[forbid(unsafe_code)]
pub mod vm;

pub use bin::{
    AFARS_ALL_FLAGS, AFARS_COND_SW_UNCONDITIONAL, AFARS_CURVE1D_Z_HEAD_COUNT, AFARS_DYN_CHANNELS,
    AFARS_FLAG_ACTIVE, AFARS_FLAG_LOG_INERTIA, AFARS_FLAG_QUAD_LFO, AFARS_MAX_CLIQUE_TERMS,
    AFARS_MAX_CLIQUES, AFARS_MAX_CURVES_1D, AFARS_MAX_DYN_TERMS, AFARS_MAX_KNOTS, AFARS_MAX_SEGS,
    AFARS_MAX_SW_ROWS, AFARS_MAX_TARGETS, AFARS_MAX_TERMS_1D, AFARS_OFF_CLIQUE_TERMS,
    AFARS_OFF_CLIQUE_Z_HEAD, AFARS_OFF_CLIQUES, AFARS_OFF_CURVE1D_Z_HEAD, AFARS_OFF_CURVES_1D,
    AFARS_OFF_DYN_TERMS, AFARS_OFF_DYN_Z_HEAD, AFARS_OFF_SW_ROWS, AFARS_OFF_SW_Z_HEAD,
    AFARS_OFF_TARGET_IDS, AFARS_OFF_TERMS_1D, AFARS_RAMP_ALIGNED_LEN,
    AFARS_SWITCH_RAMP_DEFAULT_FRAMES, AFARS_SWITCH_RAMP_MAX_FRAMES, AFARS_SWITCH_RAMP_MIN_FRAMES,
    AFARS_TARGET_NONE_RAW, AFARS_Z_HEAD_DIM, ARENA_TIER_BYTES, ARENA0_LITE_BYTES,
    ARENA1_FULL_CUMULATIVE_BYTES, ARENA1_FULL_DELTA_BYTES, ARENA2_PRO_CUMULATIVE_BYTES,
    ARENA2_PRO_DELTA_BYTES, ARENA3_ULTRA_CUMULATIVE_BYTES, ARENA3_ULTRA_DELTA_BYTES,
    AfarsCliqueHeaderWire, AfarsCliqueTermWire, AfarsDynTermWire, AfarsHeader128BWire,
    AfarsSpline1DHeaderWire, AfarsSpline1DTermWire, AfarsSwitchRowWire, AfarsTargetId,
    AfarsTargetKind, Arena0LiteWire, Arena1FullDeltaWire, Arena2ProDeltaWire, Arena3UltraDeltaWire,
    CONTROL_BUS_AFARS_MAGIC, CONTROL_BUS_AFARS_WIRE_BYTES, CONTROL_BUS_V5_BASE,
    ConditionalClampRuleWire, ControlBusAfarsV5Wire, ControlClampDescriptorWire, DnamBinBuildInput,
    DnamBinHeaderWire, DnamBinRuntimeMetaWire, DnamBinView, MAX_NUM_CONTROLS, OpTQuadParam,
    PIPE_CANONICAL_V5_SONA, POOLED_QUANTIZER_ROUTE_BYTES, POST_S3_MODAL_QUADS_PER_TIER_DELTA,
    PooledQParam, PooledQuantizerRouteWire, ReflTapParam, SONA_META_AFARS_CONTROL_BUS,
    SONA_META_GRA_CONTROL_BUS, SONA_V5_CELL_VERSION_MAJOR, SONA_V5_CELL_VERSION_MINOR,
    SONA_V5_META_AND_POOLED_PQ_BYTES, SONA_V5_STRIP_WIRE_BYTES, STRIP_BASES, STRIP_D_STAGE_BYTES,
    STRIP_HIGHWAY_INGRESS_BYTES, STRIP_L_STAGE_BYTES, STRIP_M_STAGE_BYTES,
    STRIP_POST_S3_B_MODAL_BYTES, STRIP_POST_S3_MODAL_BIQUADS, STRIP_RECT_SIGN_MASK_VALID,
    STRIP_S_STAGE_BYTES, STRIPS_PER_TIER_DELTA, SonaCellDescWire, SonaV5AtomicStripWire,
    SonaV5MetaAndPooledPQWire, StripDParam, StripDStageWire, StripLParam, StripLStageWire,
    StripMStageWire, StripSParam, StripSStageWire, T_REFL_BASES, TRANSPORT_DELAY_BASES,
    TRANSPORT_REFLECTION_BANK16_WIRE_BYTES, TRANSPORT_REFLECTION_TAP_WIRE_BYTES,
    TempoSyncEntryWire, TransportQuadWire, TransportReflectionBank16Wire,
    TransportReflectionTapWire, UNIFIED_TEMPORAL_ROUTE_BYTES, UnifiedTemporalRouteWire,
    bind_dnam_bin_prevalidated, computed_dnam_bin_byte_len, encode_dnam_bin_into,
    fp16_bits_is_finite, fp16_bits_is_zero, quantize_log_inertia_v5_q8, strip_dnam_bin_to_tier,
    strip_owner_tier,
};
#[cfg(feature = "alloc")]
pub use bin::{DnamBinBuildOwnedError, encode_dnam_bin};
pub use control::{
    AFARS_ENV_MAX_F32, AFARS_RAMP_OFF_TARGETS, AFARS_RAMP_OFF_Z_HEAD, AFARS_RAMP_VEC_LEN,
    AFARS_SLOT_ABSENT, ANTI_ZIPPER_SNAP_EPS, AfarsBiboReportF32, AfarsCurve1DEvalBasis,
    AfarsPhysicalBasesF32, AfarsRampBank, AfarsStaticCache, AfarsTargetLookup,
    CANONICAL_SUBDIV_FREQ_RATIO_F64, CANONICAL_SUBDIV_PERIOD_BEATS_F64,
    CANONICAL_SUBDIV_QUARTER_IDX, CANONICAL_SUBDIVISION_RATIOS, ClockTrackerState,
    ConditionalClampRule, ControlBus, ControlBusBacking, ControlClampDescriptor,
    ControlTsynBacking, DEFAULT_ANTI_ZIPPER_POLE, DefaultControlBus, HostTempoPhaseLock,
    INV_RAMP_CHUNKS_F32, MICRO_RAMP_FRAMES, OrderedClockPulseTracker, TempoSyncEvalResult,
    TempoSyncMode, TransportJumpPolicy, TsynValueBuffers, afars_canonicalize_zero_f32,
    afars_hermite_basis_f32, afars_mobius_warp_f32, apply_tsyn_table, apply_tsyn_table_with_subdiv,
    audit_afars_bibo_f32, audit_afars_bibo_with_bases_f32, control_stride_for_rate,
    control_tick_ratio, eval_3node_calibration_f64, eval_afars_dynamic_into,
    eval_afars_static_into, eval_afars_wire_point_f32, eval_clique_octant, eval_curve_1d_basis,
    eval_event_rate_aware_step, eval_slot31_stereo_am_gains, eval_tsyn_row_physical,
    eval_tsyn_row_physical_with_subdiv, eval_tsyn_target_value, eval_tsyn_target_value_with_subdiv,
    host_frame_q64_increment, invert_tsyn_lobatto_anchors, micro_ramp_alpha_chunk,
    micro_ramp_alpha_for_chunks, smooth_relock_q32_tick, step_control_frame_default,
    step_control_tick_3khz_default, subdivision_phase_q32, trust_clip_outward_4d,
};
pub use graph::{
    AtomicStripParamsHot, AtomicStripStateHot, CoreOversampler, CoreOversamplerLiveHot,
    CoreOversamplerLiveHotV5, CoreOversamplerLiveMono1Ch, CoreOversamplerMasterCold,
    CoreOversamplerMasterV5Cold, D0_FRONT_HOT_BYTES, D0FrontHot, FLAG_CROSSBAR_ACTIVE,
    FLAG_MONO_OUT, FLAG_OS2X, FLAG_REFL_EXT_RING, FLAG_SINGLE_INPUT, FLAG_WET_POLARITY_INV,
    FLAG_XFADE_ACTIVE, GAIN_BOUNDED_FIRST_TAP_64_BITS, GraphBackend, KAISER_BETA_F64,
    KAISER_HALF_WIDTH_F64, MASTER_CTRL_DELAY_MICROCHUNKS, MASTER_V5_CTRL_DELAY_2X_CHUNKS,
    MASTER_V5_CTRL_DELAY_4X_CHUNKS, MASTER_V5_FIR_2CH_BYTES, MAX_STRIP_MODAL_BIQUADS,
    MAX_T_REFL_BANKS, MasterCtrlDelayRingCold, MasterCtrlDelayRingV5Cold, MasterCtrlSnapshotCold,
    MasterCtrlSnapshotV5Cold, MasterFir1ChBank, MasterFir2ChBank, POOLED_BUS_P_HOT_BYTES,
    POOLED_BUS_Q_HOT_BYTES, PartitionedSchroederBank, PooledBusPHot, PooledBusQHot,
    PooledPStepParams, QuadColdMeta, QuadColdRuntime, QuadCtrlRoute, QuadEffectiveTargets,
    QuadHydrateConfig, QuadRingMut, QuadStepResult, QuadTopRead, RenderMode,
    SONA_FULL_HOT_DELTA_BYTES, SONA_LITE_HOT_BYTES, SONA_PRO_HOT_DELTA_BYTES,
    SONA_ULTRA_HOT_DELTA_BYTES, SONA_V5_STRIP_HOT_PARAMS_BYTES, SONA_V5_STRIP_TOTAL_HOT_BYTES,
    SonaColdTail, SonaFullHotDelta, SonaHotSlab, SonaLiteHotPrefix, SonaProHotDelta,
    SonaSlabBacking, SonaUltraHotDelta, StripColdMeta, T_REFL_BANK_TAPS, T_REFL_EXT_RING_CAP,
    T_REFL_EXT_RING_MASK, T_REFL_EXT_STORAGE_F32_LEN, T_REFL_INLINE_RING_CAP,
    T_REFL_INLINE_RING_MASK, T_REFL_MAX_DELAY_48K, TIER_SWITCH_XFADE_SAMPLES,
    TIER_UPSHIFT_RAMP_FRAMES, TRANSPORT_ALLPASS_G_MAX, TRANSPORT_INLINE_QUAD0_CAP,
    TRANSPORT_MAX_EXT_CAP, TRANSPORT_MAX_QUADS, TRANSPORT_MIN_EXT_CAP,
    TRANSPORT_REFL_BANK16_HOT_BYTES, TRANSPORT_REFL_DAMP_STATE_BYTES,
    TRANSPORT_SCHROEDER_MAX_DELAY, TransportColdStorageSummary, TransportExtRing,
    TransportExtStorage, TransportModSlots, TransportQuadHotCompact, TransportReflBank16Hot,
    TransportReflDampState, TransportStageState, TransportTopOfFrameResult, U1X_PDC_RING_CAP,
    U1X_PDC_RING_MASK, VmReloadHeadroom, ZohRateContext, apply_strip_ctrl_latch,
    apply_transport_mod_slots, ballistic_alpha_f32, build_sub48k_first_tap_diff,
    check_reload_slab_capacity, compute_phasor_inc_1x_and_core, compute_pooled_q_hoisted,
    compute_quad_ext_requirements, compute_schroeder_requirements, compute_strip_modal_poles_q8,
    compute_transport_storage_requirements, f32_to_fp16_rtz_with_sat,
    hoist_core_quads_and_readouts, hydrate_slab_from_dnam_bin, hydrate_strip_from_wire,
    kaiser_i0_f64, kaiser_window_f64, latch_immediate_at_init_or_reset, latch_quad_nonslew_targets,
    process_block_sona, process_tick16_const, reload_slab_from_dnam_bin_in_place,
    required_ext_elements, resample_catmull_rom_dc_norm, rescale_paralru_lane,
    reset_to_dc_equilibrium, reset_transport, resolve_v5_m_core_and_pdc, retime_sample_rate,
    retime_strip_core_rate, round_sample_count_zoh, set_offline_bounce, set_op_t_write_enable,
    set_quad_write_enable, set_render_mode, sinc_f64, sona_graph_d0_front_step_default,
    sona_graph_dispatch_transport_3khz_default, sona_graph_op_n_pre_step_default,
    sona_graph_pooled_p_step_default, sona_graph_step_strip_v5_default,
    sona_graph_t_refl_step_default, sona_graph_t1_plus_step_default,
    sona_graph_transport_end_default, sona_graph_transport_top_default, step_control_tick_3khz,
    step_frame_sona, step_pooled_p_subsample, step_pooled_p_subsample_mono4,
    step_transport_end_of_frame, step_transport_end_of_frame_with_output,
    step_transport_top_of_frame, step_transport_top_of_frame_reads, strip_core_mode_for,
    switch_tier, synthesize_kaiser_polyphase_dc_norm, tick_quad_3khz, tick_transport_3khz,
};
#[cfg(feature = "alloc")]
pub use graph::{
    ExtRingAllocSpec, SonaSlabOwnedBacking, hydrate_slab_owned, hydrate_slab_owned_with_headroom,
};
pub use math::{
    BackendKind, CpuSimdFeatures, CpuSimdLevel, Crc32cBackend, DefaultMathBackend, MathBackend,
    ScalarBackend, ScalarVec4, SimdVec4, crc32c, crc32c_slice, crc32c_software_slice,
    detect_cpu_simd, detect_cpu_simd_features, warm_simd_feature_caches,
};
pub use types::{CacheLine64, ColdBuf, ColdSlice, FtzDazGuard, SonaTier, Tier, VmError};
#[cfg(feature = "alloc")]
pub use vm::{DynamicSonaVm, SonaInstance};
pub use vm::{
    SonaTelemetrySnapshot, SonaVm, SonaVmBacking, sona_vm_apply_tempo_bpm_with_subdiv_default,
    sona_vm_clear_saturation_flags_default, sona_vm_process_block_default,
    sona_vm_process_tick16_default, sona_vm_step_control_tick_default, sona_vm_step_frame_default,
    sona_vm_sync_transport_beat_phase_default,
};
