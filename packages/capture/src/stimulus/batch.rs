#![forbid(unsafe_code)]
//! Mode 2 (1-or-2-Pass Sans-IO Batch Distillation): `generate_stimulus_batch`,
//! `generate_refinement_stimulus_batch`, and `solve_from_responses` (`stimulus::batch`).
//!
//! Canonical References:
//! - `docs/specs/training/capture_and_alignment.md`
//!   (`ref[train.capture.excitation.codesigned]`, `ref[train.capture.planner.freeze-transition]`,
//!   `ref[train.capture.invariants]`)
//! - `docs/specs/training/iterative_resume_and_caching.md` (`ref[train.cache.proj-vault]`)

mod generate;
mod lfo_probe;
mod solve;

pub use generate::{
    BatchStimulusOptions, generate_refinement_stimulus_batch, generate_stimulus_batch,
};
#[cfg(test)]
pub(super) use lfo_probe::synthesize_sustained_4band_lfo_probe_48k;
pub use solve::{
    BatchSolveReport, solve_from_responses, solve_from_responses_with_options,
    solve_from_responses_with_options_and_progress, solve_from_responses_with_progress,
};

pub(crate) use super::sealing::{
    build_controls_meta_map, control_declared_bounds, default_control_vector,
    resample_48k_channels_to_sr, seal_coresets_to_inpc_and_vault_with_override,
};
pub use super::sealing::{recapture_clipped_stem, recapture_clipped_stem_with_options};
