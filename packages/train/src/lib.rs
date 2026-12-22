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
    AFARS_BIBO_FP16_SAFETY_MARGIN, AFARS_MAX_Z_HEAD_ABS_F32, AfarsBiboProjectionReport,
    AfarsLatchedTargets, ControlKindSpec, ControlSpec, DYNAMIC_ALLPASS_G_MAX,
    DYNAMIC_DAMP_POLE_MAX, DYNAMIC_G_LOOP_MAX, DynamicCornerAuditReport, DynamicCornerViolation,
    ExtremeCornerDcReport, MAX_GAIN_6DB_LIN, MAX_GAIN_IDEMPOTENT, MIN_DELAY_CROSSBAR_SAMP,
    MIN_DELAY_STANDALONE_SAMP, PAFA_COND_BOUND_TOL, PAFA_CUSP_FLOOR_SQ, PAFA_CUSP_L0,
    PAFA_DELTA_TOL, PAFA_ETA_3, PAFA_ETA_GN, PAFA_ETA_NL, PAFA_EXCLUSION_DINF,
    PAFA_FULL_GRID_MAX_CARTESIAN, PAFA_FULL_GRID_MAX_PVAR, PAFA_GAMMA_INFO_MIN,
    PAFA_KERNEL_GAMMA_S, PAFA_KERNEL_LU, PAFA_MAX_PRIMARY_DIM, PAFA_MAX_RECOMMENDATIONS,
    PAFA_MIN_UATT_JND, PAFA_NONLINEAR_SUBUNITS, PAFA_PRIM_RIDGE, PAFA_RAIL_MATCH_DIST,
    PAFA_RAIL_MUTE_RATIO, PAFA_SIGMA_OBS_FLOOR_SQ, PAFA_SMOOTH_MU, PAFA_TAU_FLOOR_SQ,
    PAFA_TOP_TRIPLES_COUNT, PafaConfig, PafaControlDesc, PafaControlKind, PafaInput,
    PafaObservationPose, PafaOutput, PafaProbeScore, Phase1ClampOutput, Phase3AuditInput,
    Phase3AuditReport, RAIL_BURST_FRAMES, RailBurstReport, SAT_OCCUPANCY_LIMIT,
    SonaCoreStabilityParams, StageStabilityConstraint, ZERO_DC_CORNER_FRAMES,
    ZERO_DC_CORNER_MAX_ABS, audit_phase1_controls, audit_phase3_dynamic_and_head_gain,
    build_afars_physical_bases_from_model, build_afars_physical_bases_from_view,
    check_corner_dynamic_stability, check_preact_occupancy, compute_dynamic_excursion_bounds_afars,
    compute_dynamic_excursion_bounds_afars_for_tier, enforce_arena0_stability_invariants,
    enforce_fritsch_carlson_slopes_f32, eval_static_control_bus_targets,
    evaluate_readout_spectral_magnitudes, project_afars_wire_bibo_in_place, recommend_pafa_probes,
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
    ARMIJO_BACKTRACK_FALLBACK_RATIO, ARMIJO_BACKTRACK_MAX_RATIO, ARMIJO_BACKTRACK_MIN_RATIO,
    AfarsAssemblyConfig, AfarsAssemblyResult, AfarsControlMeta, AfarsControlStem,
    AfarsCtlcBuildInput, AfarsCtlcCapsuleWire, AfarsHomotopyConfig, AfarsRoutingPlan,
    AfarsTierBoostConfig, AfarsTierBoostDecision, AfarsTierBoostReport, AfarsTierSliceResult,
    AppliedAfarsModelF64, AtomicDnprProgress, BLA_ATTENTION_TAU, BlaStemInput, BlaStimulusFraming,
    BlockTriangularStatPayload, CORE_PDC_BYPASS_1X, CORE_PDC_LIVE_2X, CTLC_CHUNK_MAGIC,
    CTLC_FLAG_ENABLED, CTLC_FLAG_MODE_A_SWEEP, CTLC_FLAG_REFERENCE_PIVOT, CTLC_FLAG_SWITCH_FLIP,
    CTLC_HEADER_BYTES, CTLC_HESS_DIAG_BYTES, CTLC_KNOWN_FLAGS_MASK, CTLC_MAX_CONTROLS,
    CTLC_MAX_COORDS, CTLC_MAX_RANK, CTLC_PULLBACK_B_BYTES, CTLC_SCHEMA_KIND_AFARS,
    CTLC_TARGET_IDS_BYTES, CTLC_THETA_BYTES, CTLC_WIRE_BYTES, CTLC_WIRE_VERSION, CTLC_Z_HEAD_BYTES,
    CbLfoBindingCandidate, CircuitUnionBoardConfig, CircuitUnionBoardResult,
    ConstructiveBoosterConfig, ConstructiveBoosterResult, ControlEffectMask, CoupledModalBiquadF64,
    D0FrontGradsF64, D0FrontParamsF64, D0FrontStateF64, DEFAULT_LOG2_FC_1KHZ,
    DELAY_WAKE_CLUSTER_TOL_OCT, DELAY_WAKE_MIN_STRENGTH, DNPR_MAGIC,
    DYNAMIC_VARPRO_SERIES_TAU_ATK_S, DYNAMIC_VARPRO_SERIES_TAU_REL_S, DelayClusterWake,
    DelayWakeObservation, DnprProgressWire, DryGuideZoneWeights, ERB_VF_MAX_HZ, ERB_VF_MIN_HZ,
    EmpiricalFisherLbfgs, Erb36WhiteningFilter, ErbSpectrum2048, ErbVectorFitConfig,
    ErbVectorFitResult, GCC_LS_EVAL_CAP, GCC_MAX_FFT_LEN, GCC_MAX_LAG_48K, GNVPRO_MAX_JE_BYTES,
    GNVPRO_MAX_STEPS, GNVPRO_SYMMETRY_BREAK_GAMMA_MAX, GccPeakStats, GnVproConfig, GnVproResult,
    H_DIFF_DEFAULT_REL_WEIGHT, H_DIFF_NUM_BINS, HARMONIC_VARPRO_HYST_MAX_SSE_RATIO,
    HARMONIC_VARPRO_HYST_MIN_ETA, HOMOTOPY_ATTENTION_TAU, Hb31DownStateF64, Hb31UpStateF64,
    KAUFMAN_BAND_EDGES_HZ, KAUFMAN_SKETCH_BANDS, KREIN_CAYLEY_M4_DIM, KaufmanSketch4,
    KroneckerZHeadPolishConfig, KroneckerZHeadPolishReport, LEVERAGE_ATTENTION_MAX_DIM,
    LFO_WAKE_ATTENTION_TAU, LTV_RIDGE_FFT_LEN, LTV_RIDGE_MAX_FRAMES, LTV_RIDGE_MIN_EXCURSION_OCT,
    LTV_RIDGE_MIN_R2, LTV_RIDGE_MIN_SPREAD_EXCURSION_OCT, LTV_RIDGE_MIN_SPREAD_R2,
    LeverageAttentionCandidate, LfoWakeObservation, LfoWakePooled, LowerTierStripCache,
    LtvCentroidRidgeConfig, LtvCentroidRidgeResult, MAX_LOCKED_PHI0_CACHE_BYTES, MAX_LOG2_FC_HZ,
    MAX_MODULATED_OBSERVATIONS, MAX_MULTI_RHS_AUX_STEMS, METRIC_GRAM_REL_RIDGE,
    MIN_LANE_CUTOFF_GAP_OCT, MIN_LOG2_FC_HZ, MODE_A_SWEEP_SETTLED_TAIL_FRAC,
    MULTI_RHS_AUX_TOTAL_WEIGHT, MULTI_RHS_PIVOT_WEIGHT, MatryoshkaSolverConfig,
    MatryoshkaSolverResult, MatryoshkaTierDecision, MultiRhsAuxStem, MultiRhsProjectedEval,
    MultiRhsVarProContext, NUM_ERB_VF_BINS, NUM_SPARSE_ER_TAPS_ULTRA, NUM_T_REFL_TAPS_ULTRA,
    NUM_TRANSPORT_QUADS_ULTRA, OP_T_CB_LFO_MATCH_TOL_HZ, ORIGIN_SHIFT_MIN_POSITIVE_DELAY_48K,
    ORIGIN_SHIFT_MIN_POSITIVE_DRIVE, ORIGIN_SHIFT_MIN_POSITIVE_TAU_INV_HZ, OpNPreGrads,
    OpNPreParams, OpPProbeSummary, OpTBankEvalSpec, OpTCbLfoContext, OpTQuadAdjointGrads,
    OpTQuadAdjointSlices, OriginShiftResult, PISSA_DORA_MAX_HEAD_ABS, POINCARE_H2_MAX_K,
    POINCARE_H2_MIN_K, PROGRESS_MAGIC_DNPR, PerSettingSolveResult, PooledBusPF64, PooledPGradsF64,
    PooledPParamsF64, PooledPStateF64, PooledQuantizerF64, PooledRefineConfig, PooledRefineResult,
    PooledTpqMask, PreweightedVarProContext, ProgressMetrics, ProjectedVarProEval,
    RADIAL_GATE_LOCK_DB, RADIAL_GATE_UNLOCK_DB, RESIDUAL_PEAK_MIN_SEP_OCT,
    RESIDUAL_PEAK_PIVOT_FLOOR, ReducedManifoldOptStats, RelocatedModalPole, RoHeadSvdSeedReport,
    S3_HOMOTOPY_MAX_G_DI_ENERGY_FRAC, S3_HOMOTOPY_MIN_HF_ROLLOFF_DB, S3_HOMOTOPY_PLATEAU_BETAS,
    S3_WIENER_MIN_REL_FLOOR, S3HomotopyContext, S3HomotopyEval, S3HomotopyGate,
    SEEDED_M_INTERIOR_DIAG, SONA_V5_AUX_COL, SONA_V5_CHUNK_BPTT_FRAMES,
    SONA_V5_CHUNK_BPTT_FRAMES_WASM, SONA_V5_G_DI_COL, SONA_V5_MODEL_MAX_STACK_BYTES,
    SONA_V5_STRIPS_ULTRA, SONA_V5_TIER_BLOCK_DIMS, SONA_V5_TIER_CUMULATIVE_DIMS,
    SPARSE_ER_TAPS_PER_TIER, SSM_LFO_MAX_HZ, SSM_QUAD_LFO_COUNT, SSM_SHIMMER_MAX_HZ,
    STAGGERED_D_DEFAULT_KNEE, STAGGERED_D_DEFAULT_L_SCALE, STAGGERED_D_DEFAULT_THETA_LIN,
    STAGGERED_D_TAU_ATK_INV_HZ, STAGGERED_D_TAU_ATK_SECONDS, STAGGERED_D_TAU_INV_HZ,
    STAGGERED_D_TAU_REL_INV_HZ, STAGGERED_D_TAU_REL_SECONDS, STAGGERED_D_TAU_SECONDS, STAT_MAX_DIM,
    STAT_SONA_V5_BLOCK_DIMS, STEM_DIV_WEIGHT_BASE, STEM_DIV_WEIGHT_KAPPA, SVD_MIN_EXPLAINED_R2,
    SVD_NOVELTY_EPS, SVD_NOVELTY_TAU, SVF_K_MAX, SeriesBoardConstraints, Sharp3StateF64,
    SonaV5BasisMatrix, SonaV5BpttOutput, SonaV5CarryState, SonaV5EvalConfig, SonaV5EvalGrads,
    SonaV5EvalState, SonaV5ForwardOutput, SonaV5ModelF64, SonaV5ParallelStemResult, SonaV5StripF64,
    SonaV5StripGradsF64, SonaV5WireArenas, SparseErTapF64, SparseErTapGradsF64,
    SpinQuantGaugeConfig, SpinQuantGaugeReport, SsmLfoSeed, StatStemSufficientStats,
    StemPhysicsProfile, StereoAdjointStem, StereoTrainingPairs, StripDStageF64, StripFwdStepOutF64,
    StripHighwayInF64, StripLStageF64, StripMStageF64, StripRevStepOutF64, StripSStageF64,
    StripStateF64, StripStepTapeF64, SubspaceNoveltyCandidate, SweepDynamicSummary, SweepKnotSpec,
    SweepRolloutOutput, SweepWindowSlice, T_REFL_TAPS_PER_TIER, T_REFL_VF_MAX_DELAY_48K,
    TRANSPORT_QUADS_PER_TIER, TReflStateF64, TierParamMask, TpqCoordKind, TrainingPhase,
    TrainingStatus, TransportQuadF64, TransportReflectionTapF64, TransportReflectionTapGradsF64,
    TwoWaveHomotopyResult, UnifiedTemporalRouteF64, VARPRO_COHERENCE_GATE,
    VARPRO_ERB_NOTCH_FLOOR_RATIO, VARPRO_FLUX_BOOST_GAIN, VARPRO_FLUX_FAST_TAU_SEC,
    VARPRO_FLUX_SILENCE_FLOOR_RATIO, VARPRO_FLUX_SLOW_TAU_SEC, VARPRO_MAX_ZONE_WEIGHT,
    VARPRO_MIN_ZONE_WEIGHT, VarProConfig, VarProReadoutSolution, WASSERSTEIN_MIN_COHERENCE,
    WASSERSTEIN_MIN_SHIFT_OCT, WassersteinTransport1D, WienerHammersteinSplitInput,
    WienerHammersteinSplitResult, afars_target_trust_bounds,
    allocate_non_collinear_upper_strip_peaks, analyze_stem_physics_profile,
    analyze_vfold_sweep_pole_transport, anisotropic_pose_dist_sq, apply_afars_targets_to_model_f64,
    apply_block_triangular_stat_to_model, apply_so7_spinquant_gauge_and_dual_babai,
    apply_zone_and_erb_weighting, assemble_afars_from_solved_settings,
    assemble_afars_tier_slice_preserving_prefix, babai_nearest_plane_uplo_u_f32,
    babai_nearest_plane_uplo_u_fp16, babai_nearest_plane_uplo_u_fp16_pinned,
    boost_afars_upper_tiers_monotone, build_analytical_h_diff_gram_uplo_u,
    build_erb_frequency_grid, build_shape_s_hysteretic_basis_columns,
    build_simo_circuit_union_board, build_uatt_dual_active_mask,
    canonical_tap_mode_head_pattern_28, compute_audio_only_stem_uatt_weights, compute_board_digest,
    compute_control_salience_weights, compute_cross_stem_residual_salience,
    compute_fritsch_carlson_slopes, compute_strip0_regularized_metric_gram,
    compute_wasserstein_transport_1d, contract_v5_stat_from_basis, decode_contractive_m4,
    decode_dnam_bin_to_v5_model, decode_sweep_knots_to_3khz_ticks, detect_bulk_io_lag,
    detect_coherence_drop_freeze_mix, detect_gcc_phat_cepstrum_peaks, encode_contractive_m4,
    encode_v5_model_to_arenas, encode_v5_model_to_dnam_bin, enforce_lower_tier_lock,
    enforce_strict_lane_cutoff_ordering, estimate_erb_bla_spectrum,
    estimate_erb_bla_spectrum_with_framing, estimate_ltv_centroid_ridge,
    estimate_rotary_inertia_hilbert, eval_coupled_modal_at_freqs, eval_monge_quantile_transport_1d,
    eval_op_n_pre_and_adjoint, eval_op_n_pre_with_kappa_and_adjoint,
    eval_op_t_bank_stereo_and_adjoint, eval_op_t_bank_stereo_with_cb_lfo_and_adjoint,
    eval_op_t_quad_single_channel_forward, eval_op_t_quad_stereo_and_adjoint,
    eval_op_t_quad_stereo_with_cb_lfo_and_adjoint, eval_post_modal_and_refl_at_bins,
    eval_sparse_er_at_freqs, eval_v5_afars_3khz_trajectory_forward,
    eval_v5_afars_stationary_forward, eval_v5_model_chunked_bptt,
    eval_v5_model_chunked_bptt_cached, eval_v5_model_chunked_bptt_carrying_state,
    eval_v5_model_forward, eval_v5_model_forward_and_bptt, eval_v5_model_forward_cached,
    eval_v5_model_forward_carrying_state, eval_v5_model_uatt_trajectory,
    eval_v5_stems_parallel_0ulp, extend_routing_plan_for_tier, extract_sparse_er_candidates,
    extract_subspace_novelty_heads, extract_v5_basis_matrix_1x, extract_v5_basis_matrix_1x_cached,
    extract_v5_basis_matrix_master4x, factorize_wiener_hammerstein_spectra,
    filter_basis_by_t_reflections, find_top_erb_residual_peaks, fit_acoustic_erb_vector_fit,
    gram_quantization_loss_uplo_u, has_wet_op_t_output, hz_to_erb,
    interpolate_wasserstein_geodesic_1d, is_op_t_quad_active, match_op_t_lfo_lanes_to_control_bus,
    merge_stat_stems_and_solve, optimize_single_tier_reduced_manifold_with_stats,
    pack_model_readout_weights, pack_pooled_tpq_grads, pack_pooled_tpq_params, pack_tier_grads,
    pack_tier_params, pack_tier_poincare_h0_scales, partition_4band_kaufman_adjoints,
    poincare_h0_scale_for_k, polish_afars_z_head_kronecker_from_stems,
    pool_delay_clusters_attention, pool_lfo_wake_attention, pool_simo_bla_entmax_phasor,
    predict_anisotropic_entmax_warm_start, prepare_unfrozen_additive_t_reflections,
    probe_series_board_constraints, project_coupled_modal_into_strip_l45,
    project_readout_perceptual_gn_vpro, project_z_head_varpro_closed_form,
    project_z_head_varpro_with_radial_gate, pullback_afars_targets_f64, pullback_contractive_m4,
    quantize_kautz_pole_q8, quantize_strip_w_ro_head_babai_fp16, quantize_tau_sec_to_inertia_q8,
    quantize_wire_f32, quantize_wire_fp16, real_matrix_eigenvalues, refine_pooled_tpq_coordinates,
    relocate_poles_vector_fitting, resolve_afars_from_vault_ctlc_zero_wav,
    route_controls_from_audio_observables, run_constructive_strip_booster, run_cpu_op_p_probe,
    run_unified_matryoshka_circuit_board_solver, s3_homotopy_beta_for_step,
    safeguarded_quadratic_armijo_step, scaled_gcc_max_lag, seed_sparse_er_from_gcc_phat,
    seed_ssm_lfo_and_shimmer, seed_staggered_dynamic_stage, seed_strip_l0_from_pre_spectrum,
    seed_strip_ltv_centroid_ridge, seed_strip_staggered_m_and_d, seed_strip_two_stage_pre_cascade,
    seed_strip_w_ro_head_orthogonal_fallback, seed_strip0_w_ro_head_from_off_center_svd,
    seed_upper_tier_strips_from_attended_residuals, seed_v5_acoustic_and_temporal_from_audio,
    select_z_head_leverage_observations, set_strip_unity_passthrough,
    set_strip_unity_passthrough_with_gain, shift_board_origin_to_default_pose,
    snap_tier_to_exact_wire, snap_tier_to_exact_wire_babai, solve_alternating_monic_varpro,
    solve_block_triangular_stat_1ch, solve_h_diff_regularized_varpro_readout,
    solve_mode_a_sweep_stem_warm_state, solve_preweighted_varpro_uplo_u,
    solve_single_setting_with_carry, solve_stems_two_wave_homotopy, spectral_norm_4x4,
    stat_block_dims_for_tier, step_strip_forward_f64, step_strip_reverse_f64,
    strip_basis_col_offset, tier_basis_dim, tier_new_er_range, tier_new_strip_range,
    tier_new_t_refl_range, tier_new_transport_quad_range, unpack_pooled_tpq_params,
    unpack_readout_weights_into_model, unpack_tier_params, upper_strip_stagger_params,
    writeback_afars_z_head_to_settings, zero_init_additive_tier,
};
pub use wide_gram::{
    WIDE_GRAM_BATCH_FRAMES, Wide192Accum, accumulate_uplo_u_wide192,
    contract_256d_gram_tiled_wide192, contract_dim_cross_only_wide192,
    contract_dim_gram_tiled_wide192, contract_dim_gram_tiled_wide192_with_backend,
    hash_gram_input_v3, hash_gram_input_v3_f32, uplo_u_index, uplo_u_packed_len,
};
