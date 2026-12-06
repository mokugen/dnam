//! SONA v4.0 Unified Auditory Target Fidelity (`8-Domain UATT`), Shared Paired Real-FFT
//! Minimum-Phase 36-Band ERBlet Tight Frame, `5-View` Multi-Register Asymmetry, `#1 2D-RBA`,
//! `#3 EnvOT` / `TF-Sinkhorn`, and `R = 3` Repeatability Baselines
//! (`ref[qual.uatt.erblet-frame]`, `ref[qual.uatt.repeatability]`, `ref[qual.uatt.eight-domains]`).

pub mod contrastive_film;
pub mod env_ot;
pub mod erblet;
pub mod loss;
pub mod rba;
pub mod registers;
pub mod uatt;

pub use env_ot::{
    TF_SINKHORN_CELLS, TF_SINKHORN_F, TF_SINKHORN_T, TfSinkhornConfig, TfSinkhornPlan,
    downsample_erblet_to_tf64x32, env_ot_band_loss_and_vjp, pullback_tf64x32_to_erblet,
};
pub use erblet::{
    ErbletBand, ErbletStereoGrads, ErbletStereoOutputs, ErbletWorkspace, MinPhaseErbletBank,
    N_ERB_BANDS, SUPPORTED_SAMPLE_RATES_HZ, dnpr_erb_bin_index, erb_to_hz, frame_fft_len,
    is_supported_sample_rate, min_guard_samples,
};
pub use loss::{
    AdaptiveDualWeights, EPS_UATT, ETA_DUAL, MAX_ULTRA_UATT_SCORE_REGRESSION_DB, N_DUAL_DOMAINS,
    PHI_EX_EPS_FRAC, PI_MAX, PI_MIN, RepeatabilityDomainFloors, SharedUattLossEvaluator,
    ULTRA_DOMAIN_NON_REGRESSION_RATIO_CAP, ULTRA_PHI_EX_EPS_SQ, ULTRA_TAU_SQ, UattDomainRawLoss,
    UattDualDomain, UattLossBreakdown, UattLossConfig, UattLossEvaluator, UattLossWeights,
    build_dry_guide_signal, domain_ratios, phi_ex, phi_ex_and_deriv, project_capped_simplex,
    tier_budget_variances, uatt_max_ratio, uatt_score_db,
};
pub use rba::{
    N_ZONES, RBA_CELLS, RBA_GLOBAL_FLOOR_RATIO, RbaConfig, RbaWorkspace, compute_rba_weights,
    rba_loss_and_vjp,
};
pub use registers::{
    N_LOG_REGISTERS, N_REGISTERS, REGISTER_SKIRT_FRAC, RegisterBank, RegisterWorkspace,
    SKEW_VAR_EPS, compute_5view_skews, eval_5view_skew_loss_and_vjp, view_skew_loss_and_vjp,
};
pub use uatt::{
    ACTIVE_FLOOR_REL_SQ, PHASE_COHERENCE_COHERENT_MIN, PLUS_ONE_DB_SAFETY_LINEAR,
    TierArtifactsFidelity, TierDynamicsFidelity, TierFidelityProfile, TierModulationAmFidelity,
    TierPitchMotionFidelity, TierRepeatabilityFidelity, TierStereoFidelity, TierToneFidelity,
    TierWaveshapeFidelity, UattCertTargetCache, UattDomainMetrics, UattDryGuide, UattEvalWorkspace,
    UattEvaluator, UattFastCertMetrics, UattRepeatabilityBaseline, UattThresholds, UattTierSummary,
    check_uatt_adjacent_monotone, is_phase_coherent, is_phase_coherent_f32, is_uatt_pair_monotone,
    project_36erb_to_dnpr_q20_i8,
};
