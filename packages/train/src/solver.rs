//! Universal black-box `SONA v5.0` training model containers, pooled node adjoints,
//! physics seeders, and `DNPR` live telemetry (`ref[train.pipeline.webgpu-scans-and-ozaki]`).

pub mod afars;
pub mod booster;
pub mod eval;
pub mod matryoshka;
pub mod model;
pub mod pooled;
pub mod progress;
pub mod seeders;
pub mod stat;
pub mod varpro;
pub mod vector_fit;

pub use booster::seeding::{
    DYNAMIC_VARPRO_SERIES_TAU_ATK_S, DYNAMIC_VARPRO_SERIES_TAU_REL_S,
    HARMONIC_VARPRO_HYST_MAX_SSE_RATIO, HARMONIC_VARPRO_HYST_MIN_ETA, LTV_RIDGE_FFT_LEN,
    LTV_RIDGE_MAX_FRAMES, LTV_RIDGE_MIN_EXCURSION_OCT, LTV_RIDGE_MIN_R2,
    LTV_RIDGE_MIN_SPREAD_EXCURSION_OCT, LTV_RIDGE_MIN_SPREAD_R2, LtvCentroidRidgeConfig,
    LtvCentroidRidgeResult, STAGGERED_D_TAU_ATK_INV_HZ, STAGGERED_D_TAU_ATK_SECONDS,
    STAGGERED_D_TAU_REL_INV_HZ, STAGGERED_D_TAU_REL_SECONDS,
    build_shape_s_hysteretic_basis_columns, estimate_ltv_centroid_ridge,
    seed_strip_ltv_centroid_ridge,
};
pub use booster::{
    ARMIJO_BACKTRACK_FALLBACK_RATIO, ARMIJO_BACKTRACK_MAX_RATIO, ARMIJO_BACKTRACK_MIN_RATIO,
    ConstructiveBoosterConfig, ConstructiveBoosterResult, EmpiricalFisherLbfgs,
    H_DIFF_DEFAULT_REL_WEIGHT, H_DIFF_NUM_BINS, KAUFMAN_BAND_EDGES_HZ, KAUFMAN_SKETCH_BANDS,
    KREIN_CAYLEY_M4_DIM, KaufmanSketch4, MAX_LOCKED_PHI0_CACHE_BYTES, POINCARE_H2_MAX_K,
    POINCARE_H2_MIN_K, ReducedManifoldOptStats, S3_HOMOTOPY_MAX_G_DI_ENERGY_FRAC,
    S3_HOMOTOPY_MIN_HF_ROLLOFF_DB, S3_HOMOTOPY_PLATEAU_BETAS, S3_WIENER_MIN_REL_FLOOR,
    S3HomotopyContext, S3HomotopyEval, S3HomotopyGate, SEEDED_M_INTERIOR_DIAG,
    STAGGERED_D_DEFAULT_KNEE, STAGGERED_D_DEFAULT_L_SCALE, STAGGERED_D_DEFAULT_THETA_LIN,
    STAGGERED_D_TAU_INV_HZ, STAGGERED_D_TAU_SECONDS, SVF_K_MAX, TierParamMask,
    build_analytical_h_diff_gram_uplo_u, build_uatt_dual_active_mask, decode_contractive_m4,
    encode_contractive_m4, enforce_lower_tier_lock, find_top_erb_residual_peaks,
    optimize_single_tier_reduced_manifold_with_stats, pack_tier_grads, pack_tier_params,
    pack_tier_poincare_h0_scales, partition_4band_kaufman_adjoints, poincare_h0_scale_for_k,
    prepare_unfrozen_additive_t_reflections, pullback_contractive_m4,
    run_constructive_strip_booster, s3_homotopy_beta_for_step, safeguarded_quadratic_armijo_step,
    seed_staggered_dynamic_stage, seed_strip_staggered_m_and_d, set_strip_unity_passthrough,
    set_strip_unity_passthrough_with_gain, snap_tier_to_exact_wire, snap_tier_to_exact_wire_babai,
    solve_h_diff_regularized_varpro_readout, spectral_norm_4x4, tier_new_er_range,
    tier_new_strip_range, tier_new_t_refl_range, tier_new_transport_quad_range, unpack_tier_params,
    zero_init_additive_tier,
};
pub use eval::{
    CORE_PDC_BYPASS_1X, CORE_PDC_LIVE_2X, D0FrontGradsF64, D0FrontParamsF64, D0FrontStateF64,
    Hb31DownStateF64, Hb31UpStateF64, LowerTierStripCache, PSS_MIN_PERIOD_FRAMES, PooledPGradsF64,
    PooledPParamsF64, PooledPStateF64, PssEligibility, PssFallbackReason, PssScalarFixedPoint,
    SONA_V5_CHUNK_BPTT_FRAMES, SONA_V5_CHUNK_BPTT_FRAMES_WASM, Sharp3StateF64, SonaV5BpttOutput,
    SonaV5CarryState, SonaV5EvalConfig, SonaV5EvalGrads, SonaV5EvalState, SonaV5ForwardOutput,
    SonaV5ParallelStemResult, SonaV5StripGradsF64, SparseErTapGradsF64, StereoAdjointStem,
    StripFwdStepOutF64, StripHighwayInF64, StripPssForwardOutput, StripPssTape, StripRevStepOutF64,
    StripStateF64, StripStepTapeF64, TReflStateF64, TransportReflectionTapGradsF64,
    check_pss_periodicity_guard, compute_v5_model_pss_initial_state, eval_strip_pss_bptt_f64,
    eval_strip_pss_forward_f64, eval_v5_model_chunked_bptt, eval_v5_model_chunked_bptt_cached,
    eval_v5_model_chunked_bptt_carrying_state, eval_v5_model_forward,
    eval_v5_model_forward_and_bptt, eval_v5_model_forward_cached,
    eval_v5_model_forward_carrying_state, eval_v5_model_pss_bptt, eval_v5_model_pss_forward,
    eval_v5_model_uatt_trajectory, eval_v5_stems_parallel_0ulp, extract_v5_basis_matrix_1x_cached,
    mat2_mul, mat2_pow, solve_asym_paralru_pss_orbit, solve_linear_1pole_ift_wrap,
    solve_linear_1pole_pss, solve_linear_2x2_ift_wrap, solve_linear_2x2_pss,
    solve_play_adaa1_pss_orbit, step_strip_forward_f64, step_strip_reverse_f64,
};

pub use afars::{
    AfarsAssemblyConfig, AfarsAssemblyResult, AfarsControlMeta, AfarsControlStem,
    AfarsCtlcBuildInput, AfarsCtlcCapsuleWire, AfarsHomotopyConfig, AfarsRoutingPlan,
    AfarsTierBoostConfig, AfarsTierBoostDecision, AfarsTierBoostReport, AfarsTierSliceResult,
    AppliedAfarsModelF64, BLA_ATTENTION_TAU, BlaStemInput, CTLC_CHUNK_MAGIC, CTLC_FLAG_ENABLED,
    CTLC_FLAG_MODE_A_SWEEP, CTLC_FLAG_REFERENCE_PIVOT, CTLC_FLAG_SWITCH_FLIP, CTLC_HEADER_BYTES,
    CTLC_HESS_DIAG_BYTES, CTLC_KNOWN_FLAGS_MASK, CTLC_MAX_CONTROLS, CTLC_MAX_COORDS, CTLC_MAX_RANK,
    CTLC_PULLBACK_B_BYTES, CTLC_SCHEMA_KIND_AFARS, CTLC_TARGET_IDS_BYTES, CTLC_THETA_BYTES,
    CTLC_WIRE_BYTES, CTLC_WIRE_VERSION, CTLC_Z_HEAD_BYTES, CircuitUnionBoardConfig,
    CircuitUnionBoardResult, ControlEffectMask, DELAY_WAKE_CLUSTER_TOL_OCT,
    DELAY_WAKE_MIN_STRENGTH, DelayClusterWake, DelayWakeObservation, HOMOTOPY_ATTENTION_TAU,
    KroneckerZHeadPolishConfig, KroneckerZHeadPolishReport, LEVERAGE_ATTENTION_MAX_DIM,
    LFO_WAKE_ATTENTION_TAU, LeverageAttentionCandidate, LfoWakeObservation, LfoWakePooled,
    MAX_MODULATED_OBSERVATIONS, METRIC_GRAM_REL_RIDGE, MIN_LANE_CUTOFF_GAP_OCT,
    MODE_A_SWEEP_SETTLED_TAIL_FRAC, ORIGIN_SHIFT_MIN_POSITIVE_DELAY_48K,
    ORIGIN_SHIFT_MIN_POSITIVE_DRIVE, ORIGIN_SHIFT_MIN_POSITIVE_TAU_INV_HZ, OriginShiftResult,
    PISSA_DORA_MAX_HEAD_ABS, PerSettingSolveResult, RADIAL_GATE_LOCK_DB, RADIAL_GATE_UNLOCK_DB,
    RESIDUAL_PEAK_MIN_SEP_OCT, RESIDUAL_PEAK_PIVOT_FLOOR, RoHeadSvdSeedReport,
    STEM_DIV_WEIGHT_BASE, STEM_DIV_WEIGHT_KAPPA, SVD_MIN_EXPLAINED_R2, SVD_NOVELTY_EPS,
    SVD_NOVELTY_TAU, SeriesBoardConstraints, SpinQuantGaugeConfig, SpinQuantGaugeReport,
    StemPhysicsProfile, SubspaceNoveltyCandidate, SweepDynamicSummary, SweepKnotSpec,
    SweepRolloutOutput, SweepWindowSlice, TwoWaveHomotopyResult, WASSERSTEIN_MIN_COHERENCE,
    WASSERSTEIN_MIN_SHIFT_OCT, WassersteinTransport1D, afars_target_trust_bounds,
    allocate_non_collinear_upper_strip_peaks, analyze_stem_physics_profile,
    analyze_vfold_sweep_pole_transport, anisotropic_pose_dist_sq, apply_afars_targets_to_model_f64,
    apply_so7_spinquant_gauge_and_dual_babai, assemble_afars_from_solved_settings,
    assemble_afars_tier_slice_preserving_prefix, boost_afars_upper_tiers_monotone,
    build_simo_circuit_union_board, canonical_tap_mode_head_pattern_28,
    compute_audio_only_stem_uatt_weights, compute_board_digest, compute_control_salience_weights,
    compute_cross_stem_residual_salience, compute_fritsch_carlson_slopes,
    compute_strip0_regularized_metric_gram, compute_wasserstein_transport_1d,
    decode_sweep_knots_to_3khz_ticks, detect_coherence_drop_freeze_mix,
    enforce_strict_lane_cutoff_ordering, estimate_rotary_inertia_hilbert,
    eval_monge_quantile_transport_1d, eval_v5_afars_3khz_trajectory_forward,
    eval_v5_afars_stationary_forward, extend_routing_plan_for_tier, extract_subspace_novelty_heads,
    interpolate_wasserstein_geodesic_1d, polish_afars_z_head_kronecker_from_stems,
    pool_delay_clusters_attention, pool_lfo_wake_attention, pool_simo_bla_entmax_phasor,
    predict_anisotropic_entmax_warm_start, probe_series_board_constraints,
    project_z_head_varpro_closed_form, project_z_head_varpro_with_radial_gate,
    pullback_afars_targets_f64, quantize_strip_w_ro_head_babai_fp16,
    quantize_tau_sec_to_inertia_q8, resolve_afars_from_vault_ctlc_zero_wav,
    route_controls_from_audio_observables, seed_strip_w_ro_head_orthogonal_fallback,
    seed_strip0_w_ro_head_from_off_center_svd, seed_upper_tier_strips_from_attended_residuals,
    select_z_head_leverage_observations, shift_board_origin_to_default_pose,
    solve_mode_a_sweep_stem_warm_state, solve_single_setting_with_carry,
    solve_stems_two_wave_homotopy, upper_strip_stagger_params, writeback_afars_z_head_to_settings,
};
pub use matryoshka::{
    MatryoshkaSolverConfig, MatryoshkaSolverResult, MatryoshkaTierDecision,
    run_unified_matryoshka_circuit_board_solver,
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
    DryGuideZoneWeights, Erb36WhiteningFilter, GNVPRO_MAX_JE_BYTES, GNVPRO_MAX_STEPS,
    GNVPRO_SYMMETRY_BREAK_GAMMA_MAX, GnVproConfig, GnVproResult, MAX_MULTI_RHS_AUX_STEMS,
    MULTI_RHS_AUX_TOTAL_WEIGHT, MULTI_RHS_PIVOT_WEIGHT, MultiRhsAuxStem, MultiRhsProjectedEval,
    MultiRhsVarProContext, PreweightedVarProContext, ProjectedVarProEval, SONA_V5_AUX_COL,
    SONA_V5_G_DI_COL, SONA_V5_TIER_BLOCK_DIMS, SONA_V5_TIER_CUMULATIVE_DIMS, SonaV5BasisMatrix,
    VARPRO_COHERENCE_GATE, VARPRO_ERB_NOTCH_FLOOR_RATIO, VARPRO_FLUX_BOOST_GAIN,
    VARPRO_FLUX_FAST_TAU_SEC, VARPRO_FLUX_SILENCE_FLOOR_RATIO, VARPRO_FLUX_SLOW_TAU_SEC,
    VARPRO_MAX_ZONE_WEIGHT, VARPRO_MIN_ZONE_WEIGHT, VarProConfig, VarProReadoutSolution,
    apply_zone_and_erb_weighting, babai_nearest_plane_uplo_u_f32, babai_nearest_plane_uplo_u_fp16,
    babai_nearest_plane_uplo_u_fp16_pinned, extract_v5_basis_matrix_1x,
    extract_v5_basis_matrix_master4x, filter_basis_by_t_reflections, gram_quantization_loss_uplo_u,
    pack_model_readout_weights, project_readout_perceptual_gn_vpro, quantize_wire_f32,
    quantize_wire_fp16, solve_alternating_monic_varpro, solve_preweighted_varpro_uplo_u,
    strip_basis_col_offset, tier_basis_dim, unpack_readout_weights_into_model,
};
pub use vector_fit::wh_split::{
    FARADAY_DIFF_CORNER_HZ, FARADAY_LP_CORNER_HZ, FARADAY_SEED_HYST_ETA, FARADAY_SEED_HYST_RHO,
    FaradayIronDetection, PARAFAC_ERB_BANDS, PARAFAC_ERB_MAX_HZ, PARAFAC_ERB_MIN_HZ,
    PARAFAC_MAX_RANK, ParafacBranchSpectrum, ParafacCoreSolution, ParafacGfrfResult,
    RegressedGfrfTensor24, build_parafac_erb_grid, detect_faraday_iron_flux,
    factorize_gfrf_parafac_from_multisine, factorize_gfrf_tensor_24,
    regress_gfrf_tensor_24_from_multisine, seed_strip_faraday_iron, seed_strip_parafac_multibranch,
    solve_jennrich_parafac_24x24x24,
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
