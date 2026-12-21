//! Deterministic offline cross-stem `1.5-Entmax` and Key-Query leverage attention primitives
//! for Stage 1 `SIMO` Circuit-Union pooling, Stage 1 `PiSSA-DoRA` subspace-novelty head seeding,
//! and progressive upper-tier boosting (`ADR-0030`, `ref[train.pipeline.offline-attention]`).
//!
//! All operators run strictly inside the offline identification solver with `+0 B` container wire
//! delta, `0` runtime audio-thread or `3 kHz` cycles, and `0` WGSL edits.

mod bla;
mod subspace;
mod upper_tier;
mod wake;

pub use bla::{
    BLA_ATTENTION_TAU, BLA_CURVATURE_HALF_SPAN, BLA_MIN_ACTIVE_COHERENCE, BLA_MIN_ACTIVE_RMS_DB,
    BlaStemInput, pool_simo_bla_entmax_phasor,
};
pub use subspace::{
    SVD_NOVELTY_EPS, SVD_NOVELTY_TAU, SubspaceNoveltyCandidate, extract_subspace_novelty_heads,
    symmetric_jacobi_eigen_sorted,
};
pub use upper_tier::{
    LEVERAGE_ATTENTION_MAX_DIM, LeverageAttentionCandidate, MAX_MODULATED_OBSERVATIONS,
    RESIDUAL_PEAK_EXCESS_SHARE, RESIDUAL_PEAK_MIN_SEP_OCT, RESIDUAL_PEAK_PIVOT_FLOOR,
    RESIDUAL_PEAK_TAU, UPPER_STRIP_DRIVE_BASE, UPPER_STRIP_DRIVE_RATIO, UPPER_STRIP_PRE_OCT_STEP,
    allocate_non_collinear_upper_strip_peaks, compute_cross_stem_residual_salience,
    select_z_head_leverage_observations, upper_strip_stagger_params,
};
pub use wake::{
    DELAY_WAKE_CLUSTER_TOL_OCT, DELAY_WAKE_MAX_CLUSTERS, DELAY_WAKE_MAX_SAMPLES_48K,
    DELAY_WAKE_MIN_SAMPLES_48K, DELAY_WAKE_MIN_STRENGTH, DELAY_WAKE_TAU, DelayClusterWake,
    DelayWakeObservation, LFO_WAKE_ATTENTION_TAU, LFO_WAKE_MIN_DEPTH, LFO_WAKE_MIN_RATE_HZ,
    LfoWakeObservation, LfoWakePooled, pool_delay_clusters_attention, pool_lfo_wake_attention,
};
