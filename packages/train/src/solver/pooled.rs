//! Pooled `Node 0..2` differentiable evaluators & BPTT adjoints for `Op-N[Pre]` (`Q`) and
//! `Op-T` (`T`) transport quads (`ref[dsp.op-n.bitcrusher.quantizer]`,
//! `ref[dsp.op-t.ring.declaration]`).

pub mod op_n_pre;
pub mod op_t_quad;
pub mod refine;

pub use op_n_pre::{
    OpNPreGrads, OpNPreParams, eval_op_n_pre_and_adjoint, eval_op_n_pre_with_kappa_and_adjoint,
};
pub use op_t_quad::{
    CbLfoBindingCandidate, OP_T_CB_LFO_MATCH_TOL_HZ, OpTBankEvalSpec, OpTCbLfoContext,
    OpTQuadAdjointGrads, OpTQuadAdjointSlices, eval_op_t_bank_stereo_and_adjoint,
    eval_op_t_bank_stereo_with_cb_lfo_and_adjoint, eval_op_t_quad_single_channel_forward,
    eval_op_t_quad_stereo_and_adjoint, eval_op_t_quad_stereo_with_cb_lfo_and_adjoint,
    has_wet_op_t_output, is_op_t_quad_active, match_op_t_lfo_lanes_to_control_bus,
};
pub use refine::{
    PooledRefineConfig, PooledRefineResult, PooledTpqMask, SpectralOtPrelockResult, TpqCoordKind,
    detect_bulk_io_lag, is_spectral_ot_gated_on, pack_pooled_tpq_grads, pack_pooled_tpq_params,
    refine_pooled_tpq_coordinates, refine_pooled_tpq_spectral_ot_prelock, unpack_pooled_tpq_params,
};
