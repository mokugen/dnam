//! `AFARS` (Additive Factored Adaptive Rational Splines) solver, SIMO Circuit-Union board
//! estimation, per-setting ray-homotopy natural-coordinate solver, closed-form pullback-metric
//! assembly, and `7,104 B` `"GRAS"` pullback sufficiency capsule (`ADR-0030`,
//! `docs/specs/training/webgpu_and_varpro_solver.md`).

pub mod ctrl_latch;
pub mod gras_capsule;
pub mod sweep_decode;

pub use ctrl_latch::{
    AppliedAfarsModelF64, apply_afars_targets_to_model_f64, eval_v5_afars_3khz_trajectory_forward,
    eval_v5_afars_stationary_forward, pullback_afars_targets_f64,
};
pub use gras_capsule::{
    AfarsGrasBuildInput, AfarsGrasCapsuleWire, GRAS_CHUNK_MAGIC, GRAS_FLAG_ENABLED,
    GRAS_FLAG_MODE_A_SWEEP, GRAS_FLAG_STAR_CENTER, GRAS_FLAG_SWITCH_FLIP, GRAS_HEADER_BYTES,
    GRAS_HESS_DIAG_BYTES, GRAS_KNOWN_FLAGS_MASK, GRAS_MAX_CONTROLS, GRAS_MAX_COORDS, GRAS_MAX_RANK,
    GRAS_PULLBACK_B_BYTES, GRAS_SCHEMA_KIND_AFARS, GRAS_TARGET_IDS_BYTES, GRAS_THETA_BYTES,
    GRAS_WIRE_BYTES, GRAS_WIRE_VERSION, GRAS_Z_HEAD_BYTES,
};
pub use sweep_decode::{
    STEM_DIV_WEIGHT_BASE, STEM_DIV_WEIGHT_KAPPA, SweepKnotSpec,
    compute_audio_only_stem_uatt_weights, decode_sweep_knots_to_3khz_ticks,
};
