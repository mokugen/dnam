//! `AFARS` (Additive Factored Adaptive Rational Splines) solver, SIMO Circuit-Union board
//! estimation, per-setting ray-homotopy natural-coordinate solver, closed-form pullback-metric
//! assembly, and `7,104 B` `"CTLC"` pullback sufficiency capsule (`ADR-0030`,
//! `docs/specs/training/webgpu_and_varpro_solver.md`).

pub mod assemble;
pub mod attention;
pub mod board;
pub mod ctlc_capsule;
pub mod ctrl_latch;
pub mod homotopy;
pub mod ro_head_svd;
pub mod router;
pub mod stem;
pub mod sweep_decode;
pub mod tier_boost;

pub use assemble::origin_shift::{
    ORIGIN_SHIFT_MIN_POSITIVE_DELAY_48K, ORIGIN_SHIFT_MIN_POSITIVE_DRIVE,
    ORIGIN_SHIFT_MIN_POSITIVE_TAU_INV_HZ, OriginShiftResult, shift_board_origin_to_default_pose,
};
pub use assemble::spline_1d::compute_fritsch_carlson_slopes;
pub use assemble::{
    AfarsAssemblyConfig, AfarsAssemblyResult, AfarsTierSliceResult, BGS_MAX_PULLBACK_RANK,
    BGS_SWEEP_COUNT, DEFAULT_KRONECKER_PCG_SWEEPS, KRONECKER_SWEEP_BLOCK_FRAMES,
    KroneckerAudioBlock, KroneckerZHeadPolishConfig, KroneckerZHeadPolishReport,
    MAX_KRONECKER_BLOCK_STORAGE_BYTES, MAX_KRONECKER_BLOCKS, PADE_WARP_GRID_EXTENDED,
    PADE_WARP_MAX, PADE_WARP_MIN, assemble_afars_from_solved_settings,
    assemble_afars_tier_slice_preserving_prefix, enforce_warped_fritsch_carlson_slopes_f32,
    estimate_ray_curvature_density, eval_clamped_cubic_bspline_and_deriv,
    eval_hermite_segment_warped_f32, eval_wire_z_head_block_loss, extract_kronecker_audio_blocks,
    fit_de_boor_cubic_bspline_to_hermite, inherit_clique_axis_pade_warps,
    polish_afars_z_head_kronecker_from_blocks, polish_afars_z_head_kronecker_from_stems,
    resolve_afars_from_vault_ctlc_zero_wav, select_de_boor_free_knots,
    writeback_afars_z_head_to_settings,
};
pub use attention::{
    BLA_ATTENTION_TAU, BlaStemInput, DELAY_WAKE_CLUSTER_TOL_OCT, DELAY_WAKE_MIN_STRENGTH,
    DelayClusterWake, DelayWakeObservation, LEVERAGE_ATTENTION_MAX_DIM, LFO_WAKE_ATTENTION_TAU,
    LeverageAttentionCandidate, LfoWakeObservation, LfoWakePooled, MAX_MODULATED_OBSERVATIONS,
    RESIDUAL_PEAK_MIN_SEP_OCT, RESIDUAL_PEAK_PIVOT_FLOOR, SVD_NOVELTY_EPS, SVD_NOVELTY_TAU,
    SubspaceNoveltyCandidate, allocate_non_collinear_upper_strip_peaks,
    compute_cross_stem_residual_salience, extract_subspace_novelty_heads,
    pool_delay_clusters_attention, pool_lfo_wake_attention, pool_simo_bla_entmax_phasor,
    select_z_head_leverage_observations, upper_strip_stagger_params,
};
pub use board::{
    CircuitUnionBoardConfig, CircuitUnionBoardResult, MIN_LANE_CUTOFF_GAP_OCT,
    SeriesBoardConstraints, StemPhysicsProfile, analyze_stem_physics_profile,
    build_simo_circuit_union_board, enforce_strict_lane_cutoff_ordering,
    probe_series_board_constraints,
};
pub use ctlc_capsule::{
    AfarsCtlcBuildInput, AfarsCtlcCapsuleWire, CTLC_CHUNK_MAGIC, CTLC_FLAG_ENABLED,
    CTLC_FLAG_MODE_A_SWEEP, CTLC_FLAG_REFERENCE_PIVOT, CTLC_FLAG_SWITCH_FLIP, CTLC_HEADER_BYTES,
    CTLC_HESS_DIAG_BYTES, CTLC_KNOWN_FLAGS_MASK, CTLC_MAX_CONTROLS, CTLC_MAX_COORDS, CTLC_MAX_RANK,
    CTLC_PULLBACK_B_BYTES, CTLC_SCHEMA_KIND_AFARS, CTLC_TARGET_IDS_BYTES, CTLC_THETA_BYTES,
    CTLC_WIRE_BYTES, CTLC_WIRE_VERSION, CTLC_Z_HEAD_BYTES,
};
pub use ctrl_latch::{
    AppliedAfarsModelF64, apply_afars_targets_to_model_f64, eval_v5_afars_3khz_trajectory_forward,
    eval_v5_afars_stationary_forward, pullback_afars_targets_f64,
};
pub use homotopy::sweep_rollout::{
    MODE_A_SWEEP_SETTLED_TAIL_FRAC, SweepDynamicSummary, SweepRolloutOutput,
    detect_coherence_drop_freeze_mix, estimate_rotary_inertia_hilbert,
    quantize_tau_sec_to_inertia_q8, solve_mode_a_sweep_stem_warm_state,
};
pub use homotopy::{
    AfarsHomotopyConfig, DEFAULT_ANOVA_NULLSPACE_LAMBDA, HOMOTOPY_ATTENTION_TAU,
    MACRO_POLISH_MAX_FRAMES, MACRO_POLISH_MIN_FRAMES, MACRO_POLISH_STEPS,
    MULTIPLE_SHOOTING_NUM_SHOTS, MULTIPLE_SHOOTING_TOTAL_FRAMES, MultipleShootingPlan,
    ObservableSubspaceBasis, PerSettingSolveResult, ProvisionalHelmertAnova, RADIAL_GATE_LOCK_DB,
    RADIAL_GATE_UNLOCK_DB, SHOT_LEN_R1, SHOT_LEN_R2, SHOT_LEN_R3, SHOT_LEN_R4,
    SUBSPACE_LM_GROUP_COUNT, SUBSPACE_LM_MAX_RANK, SUBSPACE_LM_MIN_RANK, ShootingWindow,
    SubspaceLmSolveOptions, TwoWaveHomotopyResult, Wave1BarrierRecord, afars_target_trust_bounds,
    anisotropic_pose_dist_sq, assemble_provisional_wave1_anova, build_four_regime_shooting_plan,
    collect_canonical_wave1_records, compute_control_salience_weights, group_weights_active,
    latch_multiple_shooting_carries, latch_prefix_carry, observable_subspace_rank_cap,
    predict_anisotropic_entmax_warm_start, project_z_head_varpro_closed_form,
    project_z_head_varpro_with_radial_gate, requires_macro_horizon_polish,
    solve_single_setting_with_carry, solve_single_setting_with_options,
    solve_stems_two_wave_homotopy, split_uatt_four_domain_groups, uatt_four_group_root_residuals,
};
pub use ro_head_svd::{
    DEFAULT_SPINQUANT_CAYLEY_ITERS, METRIC_GRAM_REL_RIDGE, PISSA_DORA_MAX_HEAD_ABS,
    RoHeadSvdSeedReport, SPINQUANT_CAYLEY_PARAMS, SPINQUANT_SO7_DIM, SVD_MIN_EXPLAINED_R2,
    SpinQuantGaugeConfig, SpinQuantGaugeReport, SpinQuantRotationResult,
    apply_so7_spinquant_gauge_and_dual_babai, build_so7_hadamard_init,
    canonical_tap_mode_head_pattern_28, cayley_so7_from_params, cayley_so7_from_skew,
    compute_strip0_regularized_metric_gram, eval_directional_readout_product_snr_db,
    optimize_so7_spinquant_rotation, quantize_strip_w_ro_head_babai_fp16,
    seed_strip_w_ro_head_orthogonal_fallback, seed_strip0_w_ro_head_from_off_center_svd,
    so7_determinant, so7_identity, so7_orthogonality_error,
};
pub use router::{
    AfarsRoutingPlan, ControlEffectMask, WASSERSTEIN_MIN_COHERENCE, WASSERSTEIN_MIN_SHIFT_OCT,
    WassersteinTransport1D, analyze_vfold_sweep_pole_transport, compute_wasserstein_transport_1d,
    eval_monge_quantile_transport_1d, extend_routing_plan_for_tier,
    interpolate_wasserstein_geodesic_1d, route_controls_from_audio_observables,
};
pub use stem::{AfarsControlMeta, AfarsControlStem, SweepWindowSlice, compute_board_digest};
pub use sweep_decode::{
    STEM_DIV_WEIGHT_BASE, STEM_DIV_WEIGHT_KAPPA, SweepKnotSpec,
    compute_audio_only_stem_uatt_weights, decode_sweep_knots_to_3khz_ticks,
};
pub use tier_boost::{
    AfarsTierBoostConfig, AfarsTierBoostDecision, AfarsTierBoostReport,
    boost_afars_upper_tiers_monotone, seed_upper_tier_strips_from_attended_residuals,
};
