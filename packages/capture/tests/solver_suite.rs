#![forbid(unsafe_code)]
//! Integration suites for `VarPro` solver oracles, topologies, Stage C divergence, and audits.

#[path = "solver_suite/adversaries_and_topologies.rs"]
mod adversaries_and_topologies;
#[path = "solver_suite/dead_default_gated_controls.rs"]
mod dead_default_gated_controls;
#[path = "solver_suite/oracles.rs"]
mod oracles;
#[path = "solver_suite/pillar5_stage_c_divergence.rs"]
mod pillar5_stage_c_divergence;
#[path = "solver_suite/routing_topologies.rs"]
mod routing_topologies;
#[path = "solver_suite/step2_3_correctness_audit.rs"]
mod step2_3_correctness_audit;
#[path = "solver_suite/step2_3_regressions.rs"]
mod step2_3_regressions;
