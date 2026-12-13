#![forbid(unsafe_code)]
//! Unified 1-Capture-Per-Chain SONA v5.0 3-Level (`L1` / `L2` / `L3`) Universal Black-Box
//! Qualification Suite (`ADR-0030`, `psychoacoustic_quality_and_tiers.md` §4).

#[path = "qualification_suite/adapter.rs"]
pub(crate) mod adapter;
#[path = "qualification_suite/canary_and_pyramid.rs"]
mod canary_and_pyramid;
#[path = "qualification_suite/excitations.rs"]
pub(crate) mod excitations;
#[path = "qualification_suite/harness.rs"]
pub(crate) mod harness;
#[path = "qualification_suite/oracle.rs"]
pub(crate) mod oracle;
#[path = "qualification_suite/phase_a.rs"]
mod phase_a;
#[path = "qualification_suite/phase_b.rs"]
mod phase_b;
#[path = "qualification_suite/self_tests.rs"]
mod self_tests;
