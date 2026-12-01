---
trigger: always_on
---

# Fast Functional & Coverage Test Separation & Runtime Hygiene

These rules are mandatory across all Rust, TypeScript, React, and Playwright test and coverage suites in DNAM to keep inner-loop testing and coverage fast, deterministic, and high-signal:

1. **Separate Fast Functional & Coverage Suites from Long Full-Convergence E2E & Qualification Runs:**
   - Keep default `moon run <pkg>:test` and `moon run <pkg>:coverage` suites fast and responsive (target single-digit minutes per package; investigate immediately if any single default test runs beyond `~15–30 s` or any package test/coverage suite exceeds `~5 min`).
   - Gate multi-minute full-convergence solver captures, multi-fixture qualification sweeps, exhaustive stress runs, and heavy browser E2E flows behind explicit opt-in lanes—`#[ignore]` (`moon run <pkg>:qualify` / `cargo test -- --ignored`) for Rust, or dedicated `tests/e2e/` / `tests/profile/` tasks for TypeScript and Playwright—rather than executing them in every default unit or coverage run.
   - Keep opt-in heavy E2E and qualification suites actively maintained and executed in their designated qualification or release verification gates; separating lanes accelerates development and coverage without weakening verification rigor.

2. **Right-Size Test Scope & Solver Budgets to the Invariant Under Test:**
   - Verify metadata plumbing, container serialization, alignment heuristics, probe classification, control clamps, and error paths through direct unit entrypoints, minimal synthetic fixtures, or explicitly bounded fast-iteration budgets—never by launching a full multi-tier, multi-stem, multi-second optimization merely to assert a manifest field, chunk tag, or single branch condition.
   - Meet `>= 95%` coverage primarily through fast, deterministic co-located Tier 1 unit/property tests and focused Tier 2/3 contract tests (`.agents/rules/modular-decomposition.md`), rather than relying on multi-minute end-to-end training runs to accidentally cover edge branches.

3. **Instrument Only the Measured Package During Coverage & Schedule Heavy Jobs First:**
   - When running per-package coverage (`moon run <pkg>:coverage`), apply `-C instrument-coverage` strictly to the target package's own library, binary, and test targets—never to unmeasured workspace or compute dependencies (`dnam-kernels`, `dnam-vm`, `dnam-engine`, `dnam-train`, `dnam-fixtures`, etc.) whose counters are discarded by `--sources <pkg>/src`. Keep unmeasured compute dependencies uninstrumented at full optimization (`opt-level = 3`).
   - Shard parallel coverage and test pools in Longest-Processing-Time-first order so the slowest jobs launch immediately rather than stranding idle CPU cores behind single-threaded tail stragglers.

4. **Treat Sudden Test or Coverage Slowdowns as Real Regressions:**
   - Never normalize or silently wait out multi-hour test or coverage runs. Whenever default test or coverage runtime jumps sharply (`>= 2×` or breaches multi-minute budgets), inspect the live slow binary (`sample`, `samply`, or `hotpath` per `.agents/rules/profiling-and-performance.md`) to isolate genuine algorithmic regressions from mis-scoped E2E tests or over-broad coverage instrumentation.
