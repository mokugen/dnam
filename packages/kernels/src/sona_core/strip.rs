//! `SONA v5.0` homogeneous seven-atom `[L -> M -> D -> S] x 4 + L_4` strip stream-cell atoms
//! and `4`-frame micro-chunk runners (`ADR-0030`, `ref[dsp.op-n.core.matryoshka-blocks]`,
//! `ref[dsp.op-n.core.interblock-tiles]`, `ref[dsp.op-n.core.stereo-simd]`).
//!
//! Strictly `#![no_std]`, `#![forbid(unsafe_code)]`, zero `FDIV`/`FSQRT`/`IDIV`/`libm`, and
//! `spirv-unknown-naga-wgsl`-clean.

pub mod dyn_d;
pub mod dyn_d_adjoint;
pub mod mix_m;
pub mod runner;
pub mod shape_s;
pub mod strip_adjoint;

pub use dyn_d::{
    DYN_D_SAFETY_RAIL, DynDParams4, MAX_DYN_D_B_DYN, MAX_DYN_D_BETA, MAX_DYN_D_CARRIER,
    MAX_DYN_D_W_P, UnifiedLogKneeVcaParamsVec4, dyn_d_stereo_sym_env,
    eval_unified_log_knee_vca_lanes_stereo8, eval_unified_log_knee_vca_lanes_vec4,
    smooth_full_wave_rect_vec4, step_dyn_d_stereo8, step_dyn_d_vec4,
};
pub use dyn_d_adjoint::{
    DynDAdjointTileInput, DynDScalarParams, DynDTileGrads, run_dyn_d_adjoint_scan_tile,
    run_dyn_d_forward_scan_tile,
};
pub use mix_m::{
    MAX_MIX_M_MS_COUPLE, MixMParams, MixMStepAdjoint, eval_mix_m_adjoint_stereo8,
    step_mix_m_stereo8, step_mix_m_vec4,
};
pub use runner::{
    SONA_V5_STRIP_HOT_STATE_BYTES, SONA_V5_STRIP_HOT_STATE_MONO_BYTES, SONA_V5_STRIP_W_RO_BYTES,
    StripCellParams4, StripCoreMode, StripHighwayChunkMono, StripHighwayChunkStereo,
    StripHighwayInMono, StripHighwayInStereo, StripHighwayWeights, StripHotStateMono4,
    StripHotStateStereo8, StripMasterBox2StateMono4, StripMasterBox2StateStereo8, StripParamsV5,
    StripStepOutMono4, StripStepOutStereo8, project_mono_strip_highway_vec4,
    project_mono_strip_input_vec4, project_ms_strip_highway_stereo8,
    project_ms_strip_input_stereo8, run_strip_v5_chunk_mono4, run_strip_v5_chunk_mono4_d0_sum,
    run_strip_v5_chunk_stereo8, run_strip_v5_chunk_stereo8_d0_sum, step_strip_v5_mono4,
    step_strip_v5_stereo8,
};
pub use shape_s::{
    MAX_SHAPE_S_DRIVE, MAX_SHAPE_S_G_EVEN, MAX_SHAPE_S_HYST_ETA, MAX_SHAPE_S_HYST_RHO,
    MIN_SHAPE_S_ACTIVE_HYST_RHO, MIN_SHAPE_S_LINEAR_HYST_FRAC, SHAPE_S_DEMAG_TAU_SEC,
    SHAPE_S_SAFETY_RAIL, ShapeSMasterBox2StateMono4, ShapeSMasterBox2StateStereo8,
    ShapeSOutAdjoint, ShapeSParams4, ShapeSScalarParams, ShapeSStateMono4, ShapeSStateStereo8,
    ShapeSStepAdjoint, ShapeSStepIn, eval_c2_wf_odd_val_and_deriv_f32, eval_shape_s_step_adjoint,
    step_shape_s_master4x_stereo8, step_shape_s_master4x_vec4, step_shape_s_stereo8,
    step_shape_s_vec4,
};
pub use strip_adjoint::{
    StripV5StepGrads, StripV5StepGradsMono, eval_strip_v5_step_adjoint_mono4,
    eval_strip_v5_step_adjoint_stereo8,
};
