//! Universal black-box `SONA v5.0` training model containers, pooled node adjoints,
//! physics seeders, and `DNPR` live telemetry (`ref[train.pipeline.webgpu-scans-and-ozaki]`).

pub mod booster;
pub mod eval;
pub mod gra;
pub mod matryoshka;
pub mod model;
pub mod pooled;
pub mod progress;
pub mod seeders;
pub mod stat;
pub mod varpro;
pub mod vector_fit;

pub use booster::{
    ConstructiveBoosterConfig, ConstructiveBoosterResult, EmpiricalFisherLbfgs,
    KREIN_CAYLEY_M4_DIM, MAX_LOCKED_PHI0_CACHE_BYTES, SEEDED_M_INTERIOR_DIAG,
    STAGGERED_D_DEFAULT_KNEE, STAGGERED_D_DEFAULT_L_SCALE, STAGGERED_D_DEFAULT_THETA_LIN,
    STAGGERED_D_TAU_INV_HZ, STAGGERED_D_TAU_SECONDS, TierParamMask, decode_contractive_m4,
    encode_contractive_m4, enforce_lower_tier_lock, find_top_erb_residual_peaks, pack_tier_grads,
    pack_tier_params, prepare_unfrozen_additive_t_reflections, pullback_contractive_m4,
    run_constructive_strip_booster, seed_staggered_dynamic_stage, seed_strip_staggered_m_and_d,
    set_strip_unity_passthrough, set_strip_unity_passthrough_with_gain, snap_tier_to_exact_wire,
    spectral_norm_4x4, tier_new_er_range, tier_new_strip_range, tier_new_t_refl_range,
    tier_new_transport_quad_range, unpack_tier_params, zero_init_additive_tier,
};
pub use eval::{
    CORE_PDC_BYPASS_1X, CORE_PDC_LIVE_2X, D0FrontGradsF64, D0FrontParamsF64, D0FrontStateF64,
    Hb31DownStateF64, Hb31UpStateF64, LowerTierStripCache, PooledPGradsF64, PooledPParamsF64,
    PooledPStateF64, SONA_V5_CHUNK_BPTT_FRAMES, SONA_V5_CHUNK_BPTT_FRAMES_WASM, Sharp3StateF64,
    SonaV5BpttOutput, SonaV5EvalConfig, SonaV5EvalGrads, SonaV5EvalState, SonaV5ForwardOutput,
    SonaV5ParallelStemResult, SonaV5StripGradsF64, SparseErTapGradsF64, StereoAdjointStem,
    StripFwdStepOutF64, StripHighwayInF64, StripRevStepOutF64, StripStateF64, StripStepTapeF64,
    TReflStateF64, TransportReflectionTapGradsF64, eval_v5_model_chunked_bptt,
    eval_v5_model_chunked_bptt_cached, eval_v5_model_forward, eval_v5_model_forward_and_bptt,
    eval_v5_model_forward_cached, eval_v5_model_uatt_trajectory, eval_v5_stems_parallel_0ulp,
    extract_v5_basis_matrix_1x_cached, step_strip_forward_f64, step_strip_reverse_f64,
};

pub use gra::{
    ANCHOR_CO_TRAIN_MAX_K, ANCHOR_CO_TRAIN_MIN_K, AnchorCoTrainConfig, AnchorCoTrainResult,
    GRAS_CHUNK_MAGIC, GRAS_FLAG_ENABLED, GRAS_FLAG_MODE_A_SWEEP, GRAS_FLAG_STAR_CENTER,
    GRAS_HEADER_BYTES, GRAS_HESS_UPLO_BYTES, GRAS_KNOWN_FLAGS_MASK, GRAS_PAD64_BYTES,
    GRAS_UPLO_U_81_LEN, GRAS_VEC81_F64_BYTES, GRAS_WIRE_BYTES, GRAS_WIRE_VERSION, GRAS_XI_BYTES,
    Gra3kTrajectoryOutput, GraControlStem, GraDynGateParamsF64, GraDynamicTapeF64, GraGradsF64,
    GraParamsF64, GraParamsStorageF64, GraRowPartitionMask, GraStaticTapeF64, GraStationaryOutput,
    GraTrainConfig, GraTrainResult, GrasResolveConfig, GrasResolveResult, GrasVaultSummaryWire,
    LowerTierTrajectoryCache, STEM_DIV_WEIGHT_BASE, STEM_DIV_WEIGHT_KAPPA, StripCtrlGradsF64,
    apply_gra_81_ctrl_latch_into, build_3khz_microchunk_schedule_81, build_panama_rows_from_gra_81,
    build_stationary_lower_tier_strip_cache, capture_gras_vault_summary_for_stem,
    compute_audio_only_stem_uatt_weights, decode_sweep_knots_to_3khz_ticks,
    eval_gra_dynamic_forward_f64, eval_gra_dynamic_reverse_f64, eval_gra_static_forward_f64,
    eval_gra_static_reverse_f64, eval_v5_gra_3khz_trajectory_forward,
    eval_v5_gra_3khz_trajectory_forward_cached, eval_v5_gra_3khz_trajectory_uatt_and_grads,
    eval_v5_gra_3khz_trajectory_uatt_and_grads_cached, eval_v5_gra_stationary_uatt_and_grads,
    eval_v5_gra_stationary_uatt_and_grads_cached, fill_xi_from_controls_f64,
    preserve_full_rank_strip0_latent_basis, pullback_gra_81_ctrl_latch,
    resolve_gra_from_vault_gras_zero_wav, run_anchor_co_training, seed_strip_ctrl_modulation_basis,
    select_max_divergence_anchor_stems, train_gra_hypernetwork_end_to_end,
};
pub use matryoshka::{
    DEFAULT_MAX_MACRO_WINDOW_FRAMES, DEFAULT_MIN_MACRO_WINDOW_FRAMES, DEFAULT_MINIBATCH_STEMS,
    DEFAULT_TRANSIENT_TILE_FRAMES, MatryoshkaSolverConfig, MatryoshkaSolverResult,
    MultiScaleWindowConfig, run_matryoshka_strip_highway_solver,
    select_crest_stratified_transient_range,
};
pub use model::{
    DEFAULT_LOG2_FC_1KHZ, MAX_LOG2_FC_HZ, MIN_LOG2_FC_HZ, NUM_SPARSE_ER_TAPS_ULTRA,
    NUM_T_REFL_TAPS_ULTRA, NUM_TRANSPORT_QUADS_ULTRA, PooledBusPF64, PooledQuantizerF64,
    SONA_V5_MODEL_MAX_STACK_BYTES, SONA_V5_STRIPS_ULTRA, SPARSE_ER_TAPS_PER_TIER, SonaV5ModelF64,
    SonaV5StripF64, SonaV5WireArenas, SparseErTapF64, StereoTrainingPairs, StripDStageF64,
    StripLStageF64, StripMStageF64, StripSStageF64, T_REFL_TAPS_PER_TIER, TRANSPORT_QUADS_PER_TIER,
    TransportQuadF64, TransportReflectionTapF64, UnifiedTemporalRouteF64,
    decode_dnam_bin_to_v5_model, encode_v5_model_to_arenas, encode_v5_model_to_dnam_bin,
};
pub use pooled::{
    CbLfoBindingCandidate, OP_T_CB_LFO_MATCH_TOL_HZ, OpNPreGrads, OpNPreParams, OpTBankEvalSpec,
    OpTCbLfoContext, OpTQuadAdjointGrads, OpTQuadAdjointSlices, PooledRefineConfig,
    PooledRefineResult, PooledTpqMask, TpqCoordKind, detect_bulk_io_lag, eval_op_n_pre_and_adjoint,
    eval_op_n_pre_with_kappa_and_adjoint, eval_op_t_bank_stereo_and_adjoint,
    eval_op_t_bank_stereo_with_cb_lfo_and_adjoint, eval_op_t_quad_single_channel_forward,
    eval_op_t_quad_stereo_and_adjoint, eval_op_t_quad_stereo_with_cb_lfo_and_adjoint,
    has_wet_op_t_output, is_op_t_quad_active, match_op_t_lfo_lanes_to_control_bus,
    pack_pooled_tpq_grads, pack_pooled_tpq_params, refine_pooled_tpq_coordinates,
    unpack_pooled_tpq_params,
};
pub use progress::{
    AtomicDnprProgress, DNPR_MAGIC, DnprProgressWire, PROGRESS_MAGIC_DNPR, ProgressMetrics,
    TrainingPhase, TrainingStatus, quantize_kautz_pole_q8,
};
pub use seeders::{
    GCC_LS_EVAL_CAP, GCC_MAX_FFT_LEN, GCC_MAX_LAG_48K, GccPeakStats, OpPProbeSummary,
    SSM_LFO_MAX_HZ, SSM_QUAD_LFO_COUNT, SSM_SHIMMER_MAX_HZ, SsmLfoSeed,
    detect_gcc_phat_cepstrum_peaks, run_cpu_op_p_probe, scaled_gcc_max_lag,
    seed_sparse_er_from_gcc_phat, seed_ssm_lfo_and_shimmer,
};
pub use stat::{
    BlockTriangularStatPayload, STAT_MAX_DIM, STAT_SONA_V5_BLOCK_DIMS, StatStemSufficientStats,
    apply_block_triangular_stat_to_model, contract_v5_stat_from_basis, merge_stat_stems_and_solve,
    solve_block_triangular_stat_1ch, stat_block_dims_for_tier,
};
pub use varpro::{
    DryGuideZoneWeights, Erb36WhiteningFilter, PreweightedVarProContext, ProjectedVarProEval,
    SONA_V5_AUX_COL, SONA_V5_G_DI_COL, SONA_V5_TIER_BLOCK_DIMS, SONA_V5_TIER_CUMULATIVE_DIMS,
    SonaV5BasisMatrix, VARPRO_COHERENCE_GATE, VARPRO_ERB_NOTCH_FLOOR_RATIO, VARPRO_MAX_ZONE_WEIGHT,
    VARPRO_MIN_ZONE_WEIGHT, VarProConfig, VarProReadoutSolution, apply_zone_and_erb_weighting,
    extract_v5_basis_matrix_1x, extract_v5_basis_matrix_master4x, filter_basis_by_t_reflections,
    pack_model_readout_weights, solve_alternating_monic_varpro, solve_preweighted_varpro_uplo_u,
    strip_basis_col_offset, tier_basis_dim, unpack_readout_weights_into_model,
};
pub use vector_fit::{
    BlaStimulusFraming, CoupledModalBiquadF64, ERB_VF_MAX_HZ, ERB_VF_MIN_HZ, ErbSpectrum2048,
    ErbVectorFitConfig, ErbVectorFitResult, NUM_ERB_VF_BINS, RelocatedModalPole,
    T_REFL_VF_MAX_DELAY_48K, WienerHammersteinSplitInput, WienerHammersteinSplitResult,
    build_erb_frequency_grid, estimate_erb_bla_spectrum, estimate_erb_bla_spectrum_with_framing,
    eval_coupled_modal_at_freqs, eval_post_modal_and_refl_at_bins, eval_sparse_er_at_freqs,
    extract_sparse_er_candidates, factorize_wiener_hammerstein_spectra,
    fit_acoustic_erb_vector_fit, hz_to_erb, project_coupled_modal_into_strip_l45,
    real_matrix_eigenvalues, relocate_poles_vector_fitting, seed_strip_l0_from_pre_spectrum,
    seed_strip_two_stage_pre_cascade, seed_v5_acoustic_and_temporal_from_audio,
};
