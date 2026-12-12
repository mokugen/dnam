//! Pure Rust `#![no_std]` + `!alloc`-capable zero-JSON `SONA v5.0` Virtual Machine (`dnam-vm`).
//!
//! Depends strictly on [`dnam_kernels`] and [`zerocopy`], isolating Layer 0 `.dnam-bin` (`"DNBN"` /
//! `"DBRM"` v5.0) loading, zero-mutation `REQ-5.6` tier truncation, multi-ISA `32-bit` SIMD
//! execution ([`math::MathBackend`]), cache-locked `3,904 B` `Lite` [`graph::SonaHotSlab`], and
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
    ARENA_TIER_BYTES, ARENA0_LITE_BYTES, ARENA1_FULL_CUMULATIVE_BYTES, ARENA1_FULL_DELTA_BYTES,
    ARENA2_PRO_CUMULATIVE_BYTES, ARENA2_PRO_DELTA_BYTES, ARENA3_ULTRA_CUMULATIVE_BYTES,
    ARENA3_ULTRA_DELTA_BYTES, Arena0LiteWire, Arena1FullDeltaWire, Arena2ProDeltaWire,
    Arena3UltraDeltaWire, CONTROL_BUS_V5_BASE, CONTROL_BUS_V5_MAGIC, CONTROL_BUS_V5_WIRE_BYTES,
    CONVOLVER_EARLY_FIR_BASES, CONVOLVER_KAUTZ_BLOCKS_PER_TIER, ConditionalClampRuleWire,
    ControlBusV5Wire, ControlClampDescriptorWire, ConvolverFir16Wire, ConvolverFir32Wire,
    ConvolverFir48Wire, DecodedControlBusV5Meta, DnamBinBuildInput, DnamBinHeaderWire,
    DnamBinRuntimeMetaWire, DnamBinView, L_MODAL_BASES, L_MODAL_QUADS_PER_TIER,
    L_MODAL_SVF_QUAD_WIRE_BYTES, LModalSvfQuadWire, MAX_NUM_CONTROLS, NODE1_MIN_TAU_FB_48K,
    PIPE_CANONICAL_V5_SONA, POOLED_QUANTIZER_ROUTE_BYTES, PooledQuantizerRouteWire,
    SONA_V5_CELL_VERSION_MAJOR, SONA_V5_CELL_VERSION_MINOR, SONA_V5_META_AND_POOLED_PQ_BYTES,
    SONA_V5_STRIP_WIRE_BYTES, SPARSE_ER_BANK8_WIRE_BYTES, STAGE_TEMPORAL_NODE_ROUTE_BYTES,
    STRIP_BASES, STRIP_D_STAGE_BYTES, STRIP_L_STAGE_BYTES, STRIP_M_STAGE_BYTES,
    STRIP_RECT_SIGN_MASK_VALID, STRIP_S_STAGE_BYTES, STRIPS_PER_TIER_DELTA, SonaCellDescWire,
    SonaV5AtomicStripWire, SonaV5MetaAndPooledPQWire, SparseErBank8Wire,
    StageTemporalNodeRouteWire, StripDStageWire, StripLStageWire, StripMStageWire, StripSStageWire,
    T_DENSE_BASES, T_SPARSE_ER_BASES, TRANSPORT_DELAY_BASES, TempoSyncEntryWire, TransportQuadWire,
    bind_dnam_bin_prevalidated, computed_dnam_bin_byte_len, encode_dnam_bin_into,
    quantize_log_inertia_v5_q8, strip_dnam_bin_to_tier,
};
#[cfg(feature = "alloc")]
pub use bin::{DnamBinBuildOwnedError, encode_dnam_bin};
pub use control::{
    ANTI_ZIPPER_SNAP_EPS, CANONICAL_SUBDIV_FREQ_RATIO_F64, CANONICAL_SUBDIV_PERIOD_BEATS_F64,
    CANONICAL_SUBDIV_QUARTER_IDX, CANONICAL_SUBDIVISION_RATIOS, ClockTrackerState,
    ConditionalClampRule, ControlBus, ControlBusBacking, ControlClampDescriptor,
    ControlTsynBacking, DEFAULT_ANTI_ZIPPER_POLE, DefaultControlBus, GRA_MAX_XI, GRA_OUT_DELTA_DIM,
    GRA_RAMP_ALIGNED_LEN, GRA_RAMP_VEC_LEN, GraBaseWeights, GraBiboReportF32, GraRampBank,
    GraStageTargetBoundsF32, GraTierProfile, HostTempoPhaseLock, MICRO_RAMP_FRAMES,
    OrderedClockPulseTracker, STAGE_TARGET_SLOTS, TempoSyncEvalResult, TempoSyncMode,
    TransportJumpPolicy, TsynValueBuffers, apply_tsyn_table, apply_tsyn_table_with_subdiv,
    audit_gra_bibo_hull_f32, control_stride_for_rate, control_tick_ratio,
    eval_3node_calibration_f64, eval_event_rate_aware_step, eval_slot31_stereo_am_gains,
    eval_tsyn_row_physical, eval_tsyn_row_physical_with_subdiv, eval_tsyn_target_value,
    eval_tsyn_target_value_with_subdiv, host_frame_q64_increment, invert_tsyn_lobatto_anchors,
    is_unramped_kautz_or_psi_slot, micro_ramp_alpha_chunk, smooth_relock_q32_tick,
    step_control_frame_default, step_control_tick_3khz_default, subdivision_phase_q32,
    trust_clip_outward_4d,
};
pub use graph::{
    AtomicStripParamsHot, AtomicStripStateHot, ConvolverHighSrFirExt, ConvolverHighSrMode,
    CoreOversampler, CoreOversamplerLiveHot, CoreOversamplerLiveHotV5, CoreOversamplerLiveMono1Ch,
    CoreOversamplerMasterCold, CoreOversamplerMasterV5Cold, ER_SPARSE_RING_CAP,
    ER_SPARSE_RING_MASK, EXT_FIR_STORAGE_F32_LEN, FLAG_COLD_FIR_EXT, FLAG_CROSSBAR_ACTIVE,
    FLAG_MONO_OUT, FLAG_OS2X, FLAG_SINGLE_INPUT, FLAG_WET_POLARITY_INV, FLAG_XFADE_ACTIVE,
    GraphBackend, LModalColdMeta, MASTER_CTRL_DELAY_MICROCHUNKS, MASTER_V5_CTRL_DELAY_2X_CHUNKS,
    MASTER_V5_CTRL_DELAY_4X_CHUNKS, MASTER_V5_FIR_2CH_BYTES, MAX_L_MODAL_BANKS,
    MAX_L_MODAL_BIQUADS, MasterCtrlDelayRingCold, MasterCtrlDelayRingV5Cold,
    MasterCtrlSnapshotCold, MasterCtrlSnapshotV5Cold, MasterFir1ChBank, MasterFir2ChBank,
    NODE1_BRIDGE_DELAY_2X, NODE1_BRIDGE_DELAY_4X, NODE1_MAX_FB_GAIN, NODE1_MIN_TAU_RING,
    NODE1_RING_CAP, NODE1_RING_MASK, Node1MidStripBridgeCold, POOLED_BUS_P_HOT_BYTES,
    POOLED_BUS_Q_HOT_BYTES, PartitionedSchroederBank, PooledBusPHot, PooledBusQHot,
    PooledPStepParams, QuadColdMeta, QuadColdRuntime, QuadCtrlRoute, QuadEffectiveTargets,
    QuadHydrateConfig, QuadRingMut, QuadStepResult, QuadTopRead, RenderMode,
    SONA_FULL_HOT_DELTA_BYTES, SONA_LITE_HOT_BYTES, SONA_PRO_HOT_DELTA_BYTES,
    SONA_ULTRA_HOT_DELTA_BYTES, SONA_V5_STRIP_HOT_PARAMS_BYTES, SONA_V5_STRIP_TOTAL_HOT_BYTES,
    SPARSE_ER_BANK8_HOT_BYTES, SPARSE_ER_DAMP_STATE_BYTES, SonaColdTail, SonaFullHotDelta,
    SonaHotSlab, SonaLiteHotPrefix, SonaProHotDelta, SonaSlabBacking, SonaUltraHotDelta,
    SparseErBank8Hot, SparseErDampState, StripColdMeta, T_DENSE_FULL_DELTA_TAPS, T_DENSE_LITE_TAPS,
    T_DENSE_MAX_TAPS, T_DENSE_PRO_DELTA_TAPS, T_DENSE_RING_CAP, T_DENSE_RING_MASK,
    T_DENSE_ULTRA_DELTA_TAPS, TIER_SWITCH_XFADE_SAMPLES, TRANSPORT_ALLPASS_G_MAX,
    TRANSPORT_INLINE_QUAD0_CAP, TRANSPORT_MAX_EXT_CAP, TRANSPORT_MAX_QUADS, TRANSPORT_MIN_EXT_CAP,
    TRANSPORT_SCHROEDER_MAX_DELAY, TransportColdStorageSummary, TransportExtRing,
    TransportExtStorage, TransportModSlots, TransportQuadHotCompact, TransportStageState,
    TransportTopOfFrameResult, U1X_PDC_RING_CAP, U1X_PDC_RING_MASK, VmReloadHeadroom,
    ZohRateContext, apply_strip_ctrl_latch, apply_transport_mod_slots, ballistic_alpha_f32,
    check_reload_slab_capacity, compute_node1_tau_ring, compute_phasor_inc_1x_and_core,
    compute_pooled_q_hoisted, compute_quad_ext_requirements, compute_schroeder_requirements,
    compute_transport_storage_requirements, eval_t_dense_slice_mono, eval_t_dense_slice_stereo,
    f32_to_fp16_rtz_with_sat, hoist_core_quads_and_readouts, hydrate_slab_from_dnam_bin,
    hydrate_strip_from_wire, latch_immediate_at_init_or_reset, latch_quad_nonslew_targets,
    node1_bridge_delay_samples, process_block_sona, process_tick16_const,
    reload_slab_from_dnam_bin_in_place, required_ext_elements, rescale_paralru_lane,
    reset_to_dc_equilibrium, reset_transport, resolve_v5_m_core_and_pdc, retime_sample_rate,
    retime_strip_core_rate, round_sample_count_zoh, set_offline_bounce, set_op_t_write_enable,
    set_quad_write_enable, set_render_mode, sona_graph_dispatch_transport_3khz_default,
    sona_graph_l_modal_step_default, sona_graph_op_n_pre_step_default,
    sona_graph_pooled_p_step_default, sona_graph_sparse_er_step_default,
    sona_graph_step_strip_v5_default, sona_graph_t1_plus_step_default,
    sona_graph_transport_end_default, sona_graph_transport_top_default, step_control_tick_3khz,
    step_frame_sona, step_pooled_p_subsample, step_pooled_p_subsample_mono4,
    step_transport_end_of_frame, step_transport_end_of_frame_with_output,
    step_transport_top_of_frame, step_transport_top_of_frame_reads, strip_core_mode_for,
    switch_tier, tick_quad_3khz, tick_transport_3khz,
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
