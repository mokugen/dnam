#![forbid(unsafe_code)]
//! Unified 1-Capture-Per-Chain SONA v5.0 Symmetric 6-Level (`L1`–`L6`) Universal Black-Box
//! Qualification Suite (`ADR-0030`, `psychoacoustic_quality_and_tiers.md` §4).

#[path = "qualification_suite/adapter.rs"]
pub(crate) mod adapter;
#[path = "qualification_suite/canary_and_pyramid.rs"]
mod canary_and_pyramid;
#[path = "qualification_suite/excitations.rs"]
pub(crate) mod excitations;
#[path = "qualification_suite/harness.rs"]
pub(crate) mod harness;
#[path = "qualification_suite/multirate_parity.rs"]
mod multirate_parity;
#[path = "qualification_suite/oracle.rs"]
pub(crate) mod oracle;
#[path = "qualification_suite/self_tests.rs"]
mod self_tests;
#[path = "qualification_suite/shard_a_drives_and_lti.rs"]
mod shard_a_drives_and_lti;
#[path = "qualification_suite/shard_b_amps_and_dynamics.rs"]
mod shard_b_amps_and_dynamics;
#[path = "qualification_suite/shard_c_modulation_and_rigs.rs"]
mod shard_c_modulation_and_rigs;
#[path = "qualification_suite/wgpu_parity.rs"]
mod wgpu_parity;
