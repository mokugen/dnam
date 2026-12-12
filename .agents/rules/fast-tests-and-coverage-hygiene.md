---
trigger: always_on
---

# Fast Iteration Loops, Test Scoping, Cache Reuse & Coverage Hygiene

These rules are mandatory across all Rust, TypeScript, React, and Playwright test, probe, and coverage workflows in DNAM to keep inner-loop iteration fast (`< 30 s`), deterministic, and high-signal:

1. **Separate Fast Functional & Coverage Suites from Long Full-Convergence E2E & Qualification Runs:**
   - Keep default `moon run <pkg>:test` and `moon run <pkg>:coverage` suites fast and responsive (target single-digit minutes per package; investigate immediately if any single default test runs beyond `~15–30 s` or any package test/coverage suite exceeds `~5 min`).
   - Gate multi-minute full-convergence solver captures, multi-fixture qualification sweeps, exhaustive stress runs, and heavy browser E2E flows behind explicit opt-in lanes—`#[ignore]` (`moon run <pkg>:qualify` / `cargo test -- --ignored`) for Rust, or dedicated `tests/e2e/` / `tests/profile/` tasks for TypeScript and Playwright—rather than executing them in every default unit or coverage run.
   - Keep opt-in heavy E2E and qualification suites actively maintained and executed in their designated pre-commit qualification or release gates; separating lanes accelerates development without weakening verification rigor.

2. **Right-Size Test Scope, Submodule Matrix Isolation & Analytical Bounds:**
   - **Call Direct Submodule Entrypoints Across Verification Matrices:** When verifying or sweeping a multi-entry matrix for one stage or extractor (such as `extract_star_physics_from_input`, alignment, probe classification, control clamps, container serialization, or spectral metrics), call that **direct submodule entrypoint** across the matrix (`~5–10 s` total). Never launch full multi-stage or GPU solvers (`solve_from_responses*`, full `wgpu` optimization, or vault persistence) across dozens or hundreds of matrix entries when the invariant under test lives inside one component; pair the direct component matrix with only **3–5 bounded end-to-end plumbing tests** (e.g., `SolverOptions::fast_threshold_stop()`) to verify serialization and schema propagation.
   - **Prefer Deterministic & Analytical Bounds Over Brute-Force Random Seed Expansion:** Never treat wave-over-wave random seed proliferation (`10–20+` seeds per fixture chasing a `1–2%` stochastic false-positive tail) as a fix—treat expanding Monte Carlo seed counts as a `.agents/rules/engineering-thinking-and-process.md` Rule #4 Zoom-Out signal, and replace stochastic noise sources with deterministic excitation or analytical bounds.
   - **Cover Edge Branches Directly:** Meet `>= 95%` coverage through fast, deterministic co-located Tier 1 unit/property tests and focused Tier 2/3 contract tests (`.agents/rules/modular-decomposition.md`), rather than relying on multi-minute end-to-end training runs to accidentally cover edge branches.

3. **Preserve Build & Task Caches — Zero Ad-Hoc Cold `mktemp` Probe Rebuilds or Habitual `--force`:**
   - Run inner-loop checks, adversarial matrices, and diagnostics via workspace test targets (`cargo test -p <pkg> --lib ...` / `tests/*.rs`) or a **shared persistent `CARGO_TARGET_DIR`** so incremental Rust, shader, and WASM build artifacts remain warm. Never scaffold throwaway isolated `mktemp -d` Cargo probe projects per agent or per wave that recompile heavy workspace crates (`dnam-capture`, `wgpu`, `dnam-fixtures`) from cold scratch.
   - Never pass `--force` to `moon check` or `moon run <pkg>:coverage` during normal inner-loop iterations or across unchanged handoffs; reserve `--force` strictly for debugging moon task definitions, suspected cache staleness, or final clean release verification.

4. **Instrument Only the Measured Package During Coverage & Schedule Heavy Jobs First:**
   - When running per-package coverage (`moon run <pkg>:coverage`), apply `-C instrument-coverage` strictly to the target package's own library, binary, and test targets—never to unmeasured workspace or compute dependencies (`dnam-kernels`, `dnam-vm`, `dnam-engine`, `dnam-train`, `dnam-fixtures`, etc.) whose counters are discarded by `--sources <pkg>/src`. Keep unmeasured compute dependencies uninstrumented at full optimization (`opt-level = 3`).
   - Shard parallel coverage and test pools in Longest-Processing-Time-first order so the slowest jobs launch immediately rather than stranding idle CPU cores behind single-threaded tail stragglers.

5. **Require Mechanical Pre-Flight Before Review Spawns & Deduplicate Heavy Gates:**
   - Keep inner iteration loops across every role (`Explorer` diagnostics, `Worker` fix→test cycles, intermediate regressions) strictly on `< 30 s` `T0`/`T1` unit and fast direct-submodule suites.
   - **Pass Mechanical Pre-Flight First (Subject to 2-Strike & Scope Tripwires):** Before spawning `Reviewer`, `Challenger`, or `Auditor`, the finishing `Worker` (or a single pre-flight pass) must pass and log raw output for `fmt`, `clippy`, static guardrails, `moon check <touched-pkgs>`, and single-pass `moon run <touched-pkgs>:coverage` (`>= 95%`, closing any coverage gap itself and pruning `target/llvm-cov-target` + `target/profiling` per `.agents/rules/disk-space-and-cache-hygiene.md`). **Circuit-breaker yield:** `.agents/rules/engineering-thinking-and-process.md` Rule #6 (`2-strike stop`, upstream-crate scope boundary, and zero threshold/domain narrowing) strictly overrides pre-flight completion—escalate `[blocked]` immediately rather than grinding inside pre-flight or patching upstream crates out of scope.
   - **Zero Redundant Re-Runs & Scoped Delta Re-Verification:** Partition heavy `--ignored` E2E/qualification and `--profile profiling` WCET/disassembly gates so heavy checks run **once** across the wave; verifiers consume the logged pre-flight coverage rather than re-running unchanged crates, and narrow single-crate fixes re-verify only the invalidated scope.
   - Never launch slow E2E, coverage, or review waves on an implementation whose lower-tier `T0`/`T1` checks, direct submodule matrix, or known structural blockers already fail—stop, fix, or escalate immediately.

6. **Treat Sudden Slowdowns & Multi-Minute Harnesses as Real Defects:**
   - Never normalize or silently wait out multi-hour or multi-minute inner-loop test, probe, or coverage runs. Whenever a default suite, custom probe binary, or coverage run slows sharply (`>= 2×`) or runs past budget without profiling justification, inspect live execution (`lldb` attach/sample, `samply`, or `hotpath` per `.agents/rules/profiling-and-performance.md`) to isolate full-solver invocations, cold rebuilds, algorithmic regressions, or over-broad coverage instrumentation immediately.
