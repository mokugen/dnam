#![deny(unsafe_code)]
//! `dnam-train` — High-precision double (`f64`), integer-exact Ozaki, 2-D memory planner,
//! and WebGPU/CPU compute primitives for SONA v5.0 system identification.

#![warn(missing_docs)]
#![warn(unreachable_pub)]

#[forbid(unsafe_code)]
pub mod control;
#[forbid(unsafe_code)]
pub mod cpu;
#[forbid(unsafe_code)]
pub mod error;
#[forbid(unsafe_code)]
pub mod gpu;
#[forbid(unsafe_code)]
pub mod linalg;
#[forbid(unsafe_code)]
pub mod losses;
pub mod math;
#[forbid(unsafe_code)]
pub mod perceptual;
#[forbid(unsafe_code)]
pub mod planner;
#[forbid(unsafe_code)]
pub mod runner;
#[forbid(unsafe_code)]
pub mod solver;
#[forbid(unsafe_code)]
pub mod wide_gram;

pub use control::{
    ControlKindSpec, ControlSpec, DYNAMIC_ALLPASS_G_MAX, DYNAMIC_DAMP_POLE_MAX, DYNAMIC_G_LOOP_MAX,
    DynamicCornerAuditReport, DynamicCornerViolation, ExtremeCornerDcReport,
    GRA_BIBO_DEFAULT_MAX_Q3, GRA_BIBO_FP16_SAFETY_MARGIN, GraBiboProjectionBounds,
    GraBiboProjectionReport, MAX_GAIN_6DB_LIN, MAX_GAIN_IDEMPOTENT, MIN_DELAY_CROSSBAR_SAMP,
    MIN_DELAY_STANDALONE_SAMP, PANAMA_COND_BOUND_TOL, PANAMA_DELTA_TOL, PANAMA_ENSEMBLE_SIZE,
    PANAMA_EXCLUSION_DINF, PANAMA_FULL_GRID_MAX_PVAR, PANAMA_GAMMA_LEV, PANAMA_LAMBDA_CP1,
    PANAMA_LAMBDA_MULTS, PANAMA_MAX_PROTOTYPE_SEEDS, PANAMA_MAX_RECOMMENDATIONS, PANAMA_MIN_SIGMA2,
    PANAMA_TARGET_DIM, PANAMA_TOP_TRIPLES_COUNT, PanamaControlDesc, PanamaControlKind,
    PanamaCornerScore, PanamaInput, PanamaOutput, PanamaPrototypeSeed, PanamaSampleRow,
    Phase1ClampOutput, Phase3AuditInput, Phase3AuditReport, RAIL_BURST_FRAMES, RailBurstReport,
    SAT_OCCUPANCY_LIMIT, SonaCoreStabilityParams, StageStabilityConstraint, ZERO_DC_CORNER_FRAMES,
    ZERO_DC_CORNER_MAX_ABS, apply_3phase_unobserved_xi_clamp, audit_phase1_controls,
    audit_phase3_dynamic_and_head_gain, build_active_xi_mask, check_corner_dynamic_stability,
    check_preact_occupancy, compute_dynamic_excursion_bounds_32,
    compute_dynamic_excursion_bounds_32_for_tier, enforce_arena0_stability_invariants,
    eval_static_control_bus_targets, evaluate_readout_spectral_magnitudes,
    project_control_bus_v5_wire_bibo, project_gra_weights_bibo_hull_81, recommend_panama_corners,
    run_phase2_rail_burst, run_phase2_rail_burst_reuse, verify_extreme_corners_zero_dc_256,
};
pub use cpu::CpuRunner;
pub use error::TrainError;
pub use gpu::{
    KernelId, MANIFEST_JSON, ShaderVariant, abi, embedded_wgsl, prepare_for_browser_webgpu,
    verify_embedded_shader_digests, verify_manifest_digests,
};
#[cfg(feature = "gpu-wgpu")]
pub use gpu::{WgpuContext, WgpuRunner};
pub use linalg::{
    AdamWConfig, AdamWState, EmrMmConfig, EmrMmResult, EmrSpectralProblem, LbfgsConfig,
    LbfgsResult, LtasKktConfig, LtasKktResult, MIN_CHOLESKY_RIDGE, NestedTierPrefixResult,
    OptResult, ParamBoundSpec, ScaledCoordSpace, SsBroydenConfig, SsBroydenState, TwoLoopLbfgs,
    WhitenedLbfgs, assemble_ozaki_normal_equations, checked_uplo_u_packed_len,
    cosine_lr_with_warmup, diag_precond_f32_from_jac, entmax15_forward_into, entmax15_vjp_into,
    factorize_uplo_u_cholesky, log_softmax_into, log_softmax_vjp_into, logsumexp,
    solve_emr_mm_cholesky, solve_factorized_uplo_u, solve_factorized_uplo_u_2ch,
    solve_ltas_newton_kkt, solve_nested_tier_prefix_schur, solve_uplo_adaptive_ridge,
    solve_uplo_norm_bounded, solve_uplo_u_cholesky, solve_uplo_u_cholesky_2ch,
    step_runner_inner_opt, step_runner_inner_opt_precond, symv_uplo_u,
};
pub use losses::{
    DrySilentGapMask, EXCESS_TAU_FRAC, EXCESS_TAU_MIN, LtasInterval, ONE_DB_POWER_FACTOR,
    Radix2FftPlan, SNR_EPS, StereoCertTargetCache, TierCertSignals, TierCertificationReport,
    build_hann_window, canonical_ltas_33_centers_hz, canonical_ltas_33_intervals_hz,
    certify_tier_audio, certify_tier_audio_with_cache, certify_tier_audio_with_gaps,
    check_adjacent_tier_monotone, compute_welch_seg_starts, has_dry_silent_gap_violation,
    is_tier_pair_monotone, smooth_excess_sq, snr_weight,
};
pub use math::{
    BackendKind, CpuSimdFeatures, CpuSimdLevel, DefaultMathBackend, DynamicTrainer, MathBackend,
    ScalarBackend, ScalarF64Vec2, SimdF64Vec2, SimdVec4, TrainerMathBackend, TrainerTask,
    detect_best_backend, detect_cpu_simd, detect_cpu_simd_features, dispatch_trainer,
    warm_simd_feature_caches,
};
pub use perceptual::{
    ACTIVE_FLOOR_REL_SQ, AdaptiveDualWeights, EPS_UATT, ETA_DUAL, ErbletStereoGrads,
    ErbletStereoOutputs, ErbletWorkspace, MAX_ULTRA_UATT_SCORE_REGRESSION_DB, MinPhaseErbletBank,
    N_DUAL_DOMAINS, N_ERB_BANDS, N_REGISTERS, N_ZONES, PHASE_COHERENCE_COHERENT_MIN,
    PHI_EX_EPS_FRAC, PI_MAX, PI_MIN, PLUS_ONE_DB_SAFETY_LINEAR, RBA_CELLS, RbaConfig, RbaWorkspace,
    RegisterBank, RegisterWorkspace, RepeatabilityDomainFloors, SharedUattLossEvaluator,
    TfSinkhornConfig, TfSinkhornPlan, TierFidelityProfile, ULTRA_DOMAIN_NON_REGRESSION_RATIO_CAP,
    ULTRA_PHI_EX_EPS_SQ, ULTRA_TAU_SQ, UattDomainMetrics, UattDomainRawLoss, UattDualDomain,
    UattEvaluator, UattLossBreakdown, UattLossConfig, UattLossEvaluator, UattLossWeights,
    UattThresholds, UattTierSummary, build_dry_guide_signal, check_uatt_adjacent_monotone,
    compute_rba_weights, dnpr_erb_bin_index, domain_ratios, env_ot_band_loss_and_vjp,
    is_phase_coherent, is_phase_coherent_f32, is_uatt_pair_monotone, phi_ex, phi_ex_and_deriv,
    project_36erb_to_dnpr_q20_i8, project_capped_simplex, rba_loss_and_vjp, tier_budget_variances,
    uatt_max_ratio, uatt_score_db,
};
pub use planner::{
    BROWSER_WEBGPU_BUDGET_BYTES, CPU_WASM_BUDGET_BYTES, DESKTOP_CAPSULE_BUDGET_BYTES,
    ExecutionMode, MAX_WEBGPU_BINDING_BYTES, MemoryBudgetProfile, STREAMED_CKPT_EXTRA_TILES,
    STREAMING_HOST_DEFAULT_BUDGET_BYTES, STREAMING_HOST_MAX_TENSOR_BYTES,
    StripScanBindingFootprints, StripScanPlan, StripScanWorkload, WAVE_STREAMING_MAX_FRAMES,
    plan_strip_scan_execution,
};
pub use runner::{
    ActiveComputeBackend, InnerOptInput, InnerOptOutput, OzakiGramInput, OzakiGramOutput,
    OzakiSplit64Output, ParallelRunnerConfig, ReadoutDownsampleInput, ReadoutDownsampleOutput,
    ShardRange, StripDsAdjInput, StripDsAdjOutput, StripDsFwdInput, StripDsFwdOutput,
    StripLmAdjInput, StripLmAdjOutput, StripLmFwdInput, StripLmFwdOutput, TrainRunner,
    deterministic_map_ordered, deterministic_map_reduce, execute_indexed_slice,
    partition_canonical_shards, reduce_f64_grads_canonical, reduce_indexed_slices_canonical,
    reduce_tile_param_grads, reduce_wide192_slices_canonical,
};
pub use solver::{
    ANCHOR_CO_TRAIN_MAX_K, ANCHOR_CO_TRAIN_MIN_K, AnchorCoTrainConfig, AnchorCoTrainResult,
    AtomicDnprProgress, BlaStimulusFraming, BlockTriangularStatPayload, CORE_PDC_BYPASS_1X,
    CORE_PDC_LIVE_2X, CbLfoBindingCandidate, ConstructiveBoosterConfig, ConstructiveBoosterResult,
    CoupledModalBiquadF64, D0FrontGradsF64, D0FrontParamsF64, D0FrontStateF64,
    DEFAULT_LOG2_FC_1KHZ, DEFAULT_MAX_MACRO_WINDOW_FRAMES, DEFAULT_MIN_MACRO_WINDOW_FRAMES,
    DEFAULT_MINIBATCH_STEMS, DEFAULT_TRANSIENT_TILE_FRAMES, DNPR_MAGIC, DnprProgressWire,
    DryGuideZoneWeights, ERB_VF_MAX_HZ, ERB_VF_MIN_HZ, EmpiricalFisherLbfgs, Erb36WhiteningFilter,
    ErbSpectrum2048, ErbVectorFitConfig, ErbVectorFitResult, GCC_LS_EVAL_CAP, GCC_MAX_FFT_LEN,
    GCC_MAX_LAG_48K, GRAS_CHUNK_MAGIC, GRAS_FLAG_ENABLED, GRAS_FLAG_MODE_A_SWEEP,
    GRAS_FLAG_STAR_CENTER, GRAS_HEADER_BYTES, GRAS_HESS_UPLO_BYTES, GRAS_KNOWN_FLAGS_MASK,
    GRAS_PAD64_BYTES, GRAS_UPLO_U_81_LEN, GRAS_VEC81_F64_BYTES, GRAS_WIRE_BYTES, GRAS_WIRE_VERSION,
    GRAS_XI_BYTES, GccPeakStats, Gra3kTrajectoryOutput, GraControlStem, GraDynGateParamsF64,
    GraDynamicTapeF64, GraGradsF64, GraParamsF64, GraParamsStorageF64, GraRowPartitionMask,
    GraStaticTapeF64, GraStationaryOutput, GraTrainConfig, GraTrainResult, GrasResolveConfig,
    GrasResolveResult, GrasVaultSummaryWire, Hb31DownStateF64, Hb31UpStateF64, KREIN_CAYLEY_M4_DIM,
    LowerTierStripCache, LowerTierTrajectoryCache, MAX_LOCKED_PHI0_CACHE_BYTES, MAX_LOG2_FC_HZ,
    MIN_LOG2_FC_HZ, MatryoshkaSolverConfig, MatryoshkaSolverResult, MultiScaleWindowConfig,
    NUM_ERB_VF_BINS, NUM_SPARSE_ER_TAPS_ULTRA, NUM_T_REFL_TAPS_ULTRA, NUM_TRANSPORT_QUADS_ULTRA,
    OP_T_CB_LFO_MATCH_TOL_HZ, OpNPreGrads, OpNPreParams, OpPProbeSummary, OpTBankEvalSpec,
    OpTCbLfoContext, OpTQuadAdjointGrads, OpTQuadAdjointSlices, PROGRESS_MAGIC_DNPR, PooledBusPF64,
    PooledPGradsF64, PooledPParamsF64, PooledPStateF64, PooledQuantizerF64, PooledRefineConfig,
    PooledRefineResult, PooledTpqMask, PreweightedVarProContext, ProgressMetrics,
    ProjectedVarProEval, RelocatedModalPole, SEEDED_M_INTERIOR_DIAG, SONA_V5_AUX_COL,
    SONA_V5_CHUNK_BPTT_FRAMES, SONA_V5_CHUNK_BPTT_FRAMES_WASM, SONA_V5_G_DI_COL,
    SONA_V5_MODEL_MAX_STACK_BYTES, SONA_V5_STRIPS_ULTRA, SONA_V5_TIER_BLOCK_DIMS,
    SONA_V5_TIER_CUMULATIVE_DIMS, SPARSE_ER_TAPS_PER_TIER, SSM_LFO_MAX_HZ, SSM_QUAD_LFO_COUNT,
    SSM_SHIMMER_MAX_HZ, STAGGERED_D_DEFAULT_KNEE, STAGGERED_D_DEFAULT_L_SCALE,
    STAGGERED_D_DEFAULT_THETA_LIN, STAGGERED_D_TAU_INV_HZ, STAGGERED_D_TAU_SECONDS, STAT_MAX_DIM,
    STAT_SONA_V5_BLOCK_DIMS, STEM_DIV_WEIGHT_BASE, STEM_DIV_WEIGHT_KAPPA, Sharp3StateF64,
    SonaV5BasisMatrix, SonaV5BpttOutput, SonaV5EvalConfig, SonaV5EvalGrads, SonaV5EvalState,
    SonaV5ForwardOutput, SonaV5ModelF64, SonaV5ParallelStemResult, SonaV5StripF64,
    SonaV5StripGradsF64, SonaV5WireArenas, SparseErTapF64, SparseErTapGradsF64, SsmLfoSeed,
    StatStemSufficientStats, StereoAdjointStem, StereoTrainingPairs, StripCtrlGradsF64,
    StripDStageF64, StripFwdStepOutF64, StripHighwayInF64, StripLStageF64, StripMStageF64,
    StripRevStepOutF64, StripSStageF64, StripStateF64, StripStepTapeF64, T_REFL_TAPS_PER_TIER,
    T_REFL_VF_MAX_DELAY_48K, TRANSPORT_QUADS_PER_TIER, TReflStateF64, TierParamMask, TpqCoordKind,
    TrainingPhase, TrainingStatus, TransportQuadF64, TransportReflectionTapF64,
    TransportReflectionTapGradsF64, UnifiedTemporalRouteF64, VARPRO_COHERENCE_GATE,
    VARPRO_ERB_NOTCH_FLOOR_RATIO, VARPRO_MAX_ZONE_WEIGHT, VARPRO_MIN_ZONE_WEIGHT, VarProConfig,
    VarProReadoutSolution, WienerHammersteinSplitInput, WienerHammersteinSplitResult,
    apply_block_triangular_stat_to_model, apply_gra_81_ctrl_latch_into,
    apply_zone_and_erb_weighting, build_3khz_microchunk_schedule_81, build_erb_frequency_grid,
    build_panama_rows_from_gra_81, build_stationary_lower_tier_strip_cache,
    capture_gras_vault_summary_for_stem, compute_audio_only_stem_uatt_weights,
    contract_v5_stat_from_basis, decode_contractive_m4, decode_dnam_bin_to_v5_model,
    decode_sweep_knots_to_3khz_ticks, detect_bulk_io_lag, detect_gcc_phat_cepstrum_peaks,
    encode_contractive_m4, encode_v5_model_to_arenas, encode_v5_model_to_dnam_bin,
    enforce_lower_tier_lock, estimate_erb_bla_spectrum, estimate_erb_bla_spectrum_with_framing,
    eval_coupled_modal_at_freqs, eval_gra_dynamic_forward_f64, eval_gra_dynamic_reverse_f64,
    eval_gra_static_forward_f64, eval_gra_static_reverse_f64, eval_op_n_pre_and_adjoint,
    eval_op_n_pre_with_kappa_and_adjoint, eval_op_t_bank_stereo_and_adjoint,
    eval_op_t_bank_stereo_with_cb_lfo_and_adjoint, eval_op_t_quad_single_channel_forward,
    eval_op_t_quad_stereo_and_adjoint, eval_op_t_quad_stereo_with_cb_lfo_and_adjoint,
    eval_post_modal_and_refl_at_bins, eval_sparse_er_at_freqs, eval_v5_gra_3khz_trajectory_forward,
    eval_v5_gra_3khz_trajectory_forward_cached, eval_v5_gra_3khz_trajectory_uatt_and_grads,
    eval_v5_gra_3khz_trajectory_uatt_and_grads_cached, eval_v5_gra_stationary_uatt_and_grads,
    eval_v5_gra_stationary_uatt_and_grads_cached, eval_v5_model_chunked_bptt,
    eval_v5_model_chunked_bptt_cached, eval_v5_model_forward, eval_v5_model_forward_and_bptt,
    eval_v5_model_forward_cached, eval_v5_model_uatt_trajectory, eval_v5_stems_parallel_0ulp,
    extract_sparse_er_candidates, extract_v5_basis_matrix_1x, extract_v5_basis_matrix_1x_cached,
    extract_v5_basis_matrix_master4x, factorize_wiener_hammerstein_spectra,
    fill_xi_from_controls_f64, filter_basis_by_t_reflections, find_top_erb_residual_peaks,
    fit_acoustic_erb_vector_fit, has_wet_op_t_output, hz_to_erb, is_op_t_quad_active,
    match_op_t_lfo_lanes_to_control_bus, merge_stat_stems_and_solve, pack_model_readout_weights,
    pack_pooled_tpq_grads, pack_pooled_tpq_params, pack_tier_grads, pack_tier_params,
    prepare_unfrozen_additive_t_reflections, preserve_full_rank_strip0_latent_basis,
    project_coupled_modal_into_strip_l45, pullback_contractive_m4, pullback_gra_81_ctrl_latch,
    quantize_kautz_pole_q8, real_matrix_eigenvalues, refine_pooled_tpq_coordinates,
    relocate_poles_vector_fitting, resolve_gra_from_vault_gras_zero_wav, run_anchor_co_training,
    run_constructive_strip_booster, run_cpu_op_p_probe, run_matryoshka_strip_highway_solver,
    scaled_gcc_max_lag, seed_sparse_er_from_gcc_phat, seed_ssm_lfo_and_shimmer,
    seed_staggered_dynamic_stage, seed_strip_ctrl_modulation_basis,
    seed_strip_l0_from_pre_spectrum, seed_strip_staggered_m_and_d,
    seed_strip_two_stage_pre_cascade, seed_v5_acoustic_and_temporal_from_audio,
    select_crest_stratified_transient_range, select_max_divergence_anchor_stems,
    set_strip_unity_passthrough, set_strip_unity_passthrough_with_gain, snap_tier_to_exact_wire,
    solve_alternating_monic_varpro, solve_block_triangular_stat_1ch,
    solve_preweighted_varpro_uplo_u, spectral_norm_4x4, stat_block_dims_for_tier,
    step_strip_forward_f64, step_strip_reverse_f64, strip_basis_col_offset, tier_basis_dim,
    tier_new_er_range, tier_new_strip_range, tier_new_t_refl_range, tier_new_transport_quad_range,
    train_gra_hypernetwork_end_to_end, unpack_pooled_tpq_params, unpack_readout_weights_into_model,
    unpack_tier_params, zero_init_additive_tier,
};
pub use wide_gram::{
    WIDE_GRAM_BATCH_FRAMES, Wide192Accum, accumulate_uplo_u_wide192,
    contract_256d_gram_tiled_wide192, contract_dim_cross_only_wide192,
    contract_dim_gram_tiled_wide192, contract_dim_gram_tiled_wide192_with_backend,
    hash_gram_input_v3, hash_gram_input_v3_f32, uplo_u_index, uplo_u_packed_len,
};
