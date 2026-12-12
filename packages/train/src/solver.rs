//! Universal black-box `SONA v5.0` training model containers, pooled node adjoints,
//! physics seeders, and `DNPR` live telemetry (`ref[train.pipeline.webgpu-scans-and-ozaki]`).

pub mod model;
pub mod pooled;
pub mod progress;
pub mod seeders;

pub use model::{NUM_TRANSPORT_QUADS_ULTRA, StereoTrainingPairs, TransportQuadF64};
pub use pooled::{
    CbLfoBindingCandidate, OP_T_CB_LFO_MATCH_TOL_HZ, OpNPreGrads, OpNPreParams, OpTBankEvalSpec,
    OpTCbLfoContext, OpTQuadAdjointGrads, OpTQuadAdjointSlices, eval_op_n_pre_and_adjoint,
    eval_op_n_pre_with_kappa_and_adjoint, eval_op_t_bank_stereo_and_adjoint,
    eval_op_t_bank_stereo_with_cb_lfo_and_adjoint, eval_op_t_quad_stereo_and_adjoint,
    eval_op_t_quad_stereo_with_cb_lfo_and_adjoint, has_wet_op_t_output, is_op_t_quad_active,
    match_op_t_lfo_lanes_to_control_bus,
};
pub use progress::{
    AtomicDnprProgress, DNPR_MAGIC, DnprProgressWire, PROGRESS_MAGIC_DNPR, ProgressMetrics,
    TrainingPhase, TrainingStatus, quantize_kautz_pole_q8,
};
pub use seeders::{
    GCC_LS_EVAL_CAP, GCC_MAX_FFT_LEN, GCC_MAX_LAG_48K, GccPeakStats,
    detect_gcc_phat_cepstrum_peaks, scaled_gcc_max_lag,
};
