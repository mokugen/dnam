---
trigger: always_on
---

# Engineering Thinking, Problem-Solving Strategy & Execution Discipline

These cognitive and process standards are mandatory for every research, design, debugging, implementation, and qualification task in DNAM:

## Part I — How to Think (First-Principles & Adversarial Engineering)

1. **Derive Before Coding & Isolate the Lowest Broken Layer:**
   - Before editing code or tuning parameters, derive the mathematical, physical, or hardware constraints first (expressiveness ceiling, rank/nullspace, delay-bandwidth product, stability bounds, precision floor, cache/SRAM footprint).
   - Always diagnose failures bottom-up across five ordered layers and **never patch layer `N` to hide a defect in layer `< N`**:
     1. *Data / Signal / Alignment* (lag, polarity, subsample shift, clock drift, warmup, noise floor)
     2. *Objective / Gradient / Adjoint* (finite-difference accuracy, sign errors, loss-term conflicts)
     3. *Optimizer / Conditioning* (parameter transforms, Hessian curvature, dead zones, initialization)
     4. *Model / Operator Expressiveness* (representation limits, static vs. modulated paths, topology depth)
     5. *Numerical Precision & Hardware* (`f32`/`fp16` cancellation or overflow, L1D spills, SIMD/GPU occupancy, SRAM)

2. **Falsify Cheaply Before Investing Heavily (`< 30 s` Micro-Experiments):**
   - Never test an unproven mathematical idea for the first time by refactoring multiple crates and running a multi-minute build or capture.
   - Prototype and stress-test new formulas, error bounds, or solver ideas in a `< 30 s` isolated workspace unit test or short numerical script (reusing existing build caches or a persistent `CARGO_TARGET_DIR` rather than cold `mktemp` probe crates) using the **exact target arithmetic** (`f32`, NR2/NR3 approximations, `fp16` quantization) rather than idealized `f64` math.
   - Invert your own hypothesis first: ask *"What is the fastest experiment that would prove my hypothesis **wrong**?"* and run that check before building on top of it.

3. **Adversarially Red-Team Your Own Design Before Implementing:**
   - Before committing to any operator, wire layout, or algorithm, actively try to break it across five axes:
     - *Extremes & Degeneracies:* `0`, `-0.0`, `±100` (`REQ-7.1`), `±1e9` (`REQ-7.2`), subnormals/`NaN`, equal endpoints (`r_n == r_p`), silent segments, and zeroed weights at `StarCenter`.
     - *Physics, Sign & Causality:* Gain/sag polarity, group delay and phase dispersion, stage ordering, and sample-rate invariance (`44.1..384 kHz`).
     - *Cross-Cutting Invariants:* Determinism, live tier switching (`REQ-5.4`), `4×` offline bounce parity (`REQ-5.5`), `f32 → fp16` watermark survival (`REQ-8.5`), `64 KiB` L1D (`REQ-6.1`), `15.5 KiB` GPU SRAM (`REQ-4.2`), and `0 FDIV/FSQRT/IDIV/libm` (`REQ-6.2`).
     - *Optimization Geometry:* Check gradient conditioning, transform saturation, Hessian nullspaces, and hard-clamp dead zones—an operator that works forward but poisons gradients is broken.
     - *Honest Cost Accounting:* Measure actual hot-loop bytes, cold-RAM spills, instructions, allocations, GPU barriers, and `--profile profiling` CPU profiles (`samply`, `hotpath` / `hotpath-samply`, `moon run js:profile` per `.agents/rules/profiling-and-performance.md`); never guess bottlenecks from source reading alone, ignore spills, or move goalposts.

4. **Zoom Out When Complexity Accretes (Challenge Both Local Abstractions & Overall Architecture):**
   - **Concrete Accretion Triggers:** Immediately stop local patching and zoom out whenever fixing a failure requires adding special-case branches, guard flags, compensating penalties, magic threshold tweaks (e.g., nudging tolerances or adding exclusion windows), expanding brute-force random seed sweeps wave-over-wave (`40 → 100 → 190+`) to mask a stochastic tail, awkward cross-module workarounds, or whenever fixing one perturbation regresses a previously passing sibling condition.
   - **Challenge the Architecture, Design & Task Premise First:** Do not stop at local algorithmic tweaks—explicitly ask *"Is the actual architecture, stage boundary, data contract, or design itself flawed?"* and *"Is the real solution a fundamentally different architecture or problem decomposition?"* Never treat an existing ADR, spec section, plan, or task prompt as immutable when first-principles derivation or empirical evidence shows the design is fighting the problem.
   - **Re-Evaluate & Escalate With a Better Architecture/Design:** It is explicitly expected—not disobedience—to re-evaluate what is being asked. Whenever a cleaner architecture, responsibility split, or contract would eliminate an entire class of failures, **pause implementation**, present (1) the measured evidence or derivation showing why the current design is flawed, (2) a concrete alternative architecture/design and its trade-offs, and (3) what spec/ADR or scope change it requires, and escalate/propose pivoting (updating ADRs/specs first per Rule #7) rather than grinding inside a broken design.
   - **Replace Broken Local Formulations & Verify System Role:** Within a sound architecture, replace wrong estimators or sequential approximations with unifying algebraic/physical formulations rather than tuning thresholds, and verify the contract downstream consumers actually need (e.g., a Pass-1 initializer feeding a joint differentiable optimizer vs. a final certification oracle) before sinking cycles into isolated submodule edge cases. Prefer deleting dead code/bytes and archiving failing branches cleanly over sunk-cost patch stacking.

5. **Epistemic Rigor & Zero Rationalization:**
   - Strictly distinguish **measured facts** (direct command/test output) from **analytical derivations** and **untested assumptions**. Never present an unmeasured estimate as verified.
   - Never shrug off a small unexpected numerical discrepancy ("probably rounding" or "close enough"): in DSP and adjoint code, unexpected residuals almost always expose a real sign, phase, index, cancellation, or parity bug.

## Part II — How to Execute (Anti-Loop, Spec-First, Atomic Commits & Tiered Gates)

6. **Oracle Ceiling First, Frozen Spec-Grounded Gates & Max-2-Attempt Circuit Breaker:**
   - Prove via a standalone oracle or synthetic self-distillation that the VM clears the target gate by `>= 6 dB` before tuning any optimizer or loss weight.
   - Log `(Hypothesis | < 60 s Diagnostic | Predicted Quantitative Delta)` before every non-trivial fix.
   - **Hard 2-Strike Stop & Mechanical Multi-Agent Tripwires (Single-Agent & Multi-Agent Waves):** If **2 consecutive fix attempts, inner-loop `fix(...)` cycles, or fix→verify waves** on a defect cluster fail to achieve the predicted delta (or regress a sibling case), **STOP editing and STOP dispatching another fix wave immediately**—this circuit breaker strictly overrides pre-flight completion. In scoped multi-agent / swarm tasks, **three objective tripwires** additionally require an immediate `[blocked]` escalation rather than unilateral patching: (1) needing to edit an upstream package outside the worker's assigned crate scope (`dnam-kernels`, `dnam-vm`, `dnam-engine`, `dnam-train`), (2) accumulating `> 2` `fix(...)` commits during pre-flight stabilization, or (3) coordinator `git -C <worktree> log <base>..HEAD --oneline --stat` inspection (mandatory on every stall or `> 20 min` worker turn) showing `>= 3` `fix(...)` commits or unapproved cross-crate diffs. Run a written 5-layer root-cause + architectural zoom-out audit (Rule #4)—explicitly evaluating whether the underlying architecture, design, or requested contract is itself flawed—and escalate with a concrete redesign or alternative proposal instead of looping.
   - **Frozen Spec-Grounded Verification (No Moving Goalposts & No Weakened Self-Tests):** Lock verification criteria to documented spec contracts, real pipeline invariants, and representative perturbation regimes *before* implementation, and share **one exact frozen matrix** across implementers and independent verifiers upfront—never expand out-of-spec synthetic torture matrices or random seed counts wave-over-wave to fabricate new rejections (record newly discovered spec gaps as separate follow-up issues or ADRs instead), and never run full multi-stage/GPU solvers across a large matrix to test a single component contract. Conversely, workers' inner-loop self-tests must mirror the actual repository fixtures and physical regimes under test rather than simplified surrogates that hide real failure modes.
   - **Banned Smells:** Zero fixture/control-name heuristics (`REQ-1.6`/`1.9`), zero penalty-stacking over broken gradients, zero temporary `println!`/`eprintln!`/`dbg!`/`console.log` printf debugging or multi-minute qualification captures used to trace state (use real debuggers—`lldb`/`lldb-mcp`/`rust-lldb`, `node inspect`/`--inspect-brk`, and Playwright Inspector/MCP/`playwright-cli`—per `.agents/rules/debugger-first-diagnostics.md`), and zero silent loosening of spec thresholds **or narrowing of measured test domains/stimuli** (e.g., restricting a `0..20 kHz` active-path check to a bypass branch or band-limited low-frequency tones; if a spec threshold, contract, or architecture itself is wrong, escalate and amend it explicitly via ADR/spec per Rule #4 & Rule #7 rather than quietly weakening checks).

7. **Spec-First ADRs, Self-Descriptive Naming & Canonical Documentation Hygiene (`docs/CONTRIBUTING.md`):**
   - Update `docs/adr/` (`docs/templates/adr_template.md`, sequential `ADR-NNNN`, self-descriptive architectural names per `.agents/rules/descriptive-naming.md` restricting any contextual comparison shorthand strictly to immediately adjacent `docs/adr/` trade-off blocks, `git mv NNNN-superseded-*.md` or terse `## Amendment Appendix`) and SSOT `docs/specs/` **before** changing contracts.
   - Run `moon check tests` after every doc or `AGENTS.md` edit (clean-room separation in the 16 domain specs, zero raw `$` in Markdown tables, GitHub MathJax escapes, strict inline code pill ban in `docs/specs/`, prose `<= 650` chars / list `<= 240` chars, standalone `r[...]` / `verify[...]` rules, single root `AGENTS.md` `< 5,000 B` budget with zero nested `AGENTS.md` files, and required `<pkg>/CONTRIBUTING.md` guides).

8. **Small Atomic Commits & Persistent Task Ledger (`.agents/rules/atomic-commits-and-git-hygiene.md`):**
   - **Decouple commits from planned stages and PRs:** Keep each commit to **1 cohesive concern/layer** (`~50–400` net prod LOC target across `1–8` files, `<= 600` soft ceiling excluding generated `.wgsl` or pure mechanical renames; every file `< 900` LOC per `.agents/rules/modular-decomposition.md`, without imposing arbitrary fixed multi-file module LOC or file-count caps). Strictly separate refactors, performance optimizations, bug fixes, features, docs/rules, and test-harness work, and never bundle an unresolved high-risk algorithmic submodule with unrelated completed changes across multiple crates—land verified independent units cleanly so one hard problem cannot hold the work hostage.
   - Run `moon check <touched-pkgs>`, `moon check tests` (when docs/rules/structure change), and `>= 95%` coverage on touched crates, stage explicitly by path/hunk (never blind `git add -A`), and commit **immediately** with `git commit -s`. Never accumulate sprawling cross-crate dirty trees.
   - Maintain a persistent `task_ledger.md` artifact on multi-step campaigns (locked decisions, atomic commit queue + SHAs, exact numeric metric ledger, 2-strike attempt log, and failed-hypothesis graveyard).
   - Enforce disk-space and cache hygiene at commit boundaries per `.agents/rules/disk-space-and-cache-hygiene.md` (prune `target/llvm-cov-target` and `target/profiling` after checks, remove retired git worktrees immediately, and keep `>= 50 GiB` free).

9. **Fail-Fast Tiered Verification (`T0 → T1 → T2 → T3 → T4`), Mechanical Pre-Flight & Single-Pass Sign-Off:**
   - Climb from cheapest to most expensive verification (`T0`/`T1` and direct submodule sweeps for every inner iteration loop `< 30 s`, without cold `mktemp` rebuilds or `--force` cache busting), pass mechanical pre-flight (`fmt`, `clippy`, `moon check <touched>`, and single-pass `moon run <touched>:coverage >= 95%`) **before** dispatching review waves (`Reviewer`/`Challenger`/`Auditor`), re-verify only the invalidated scope on narrow single-crate fixes, and execute heavy `--ignored` E2E (`T3`/`T4`) and `--profile profiling` WCET/disassembly gates **once** at pre-commit sign-off per `.agents/rules/fast-tests-and-coverage-hygiene.md`; never jump to slow all-tier captures until lower tiers pass:
     - **`T0` (`< 5 s`):** Unit + `proptest!` micro-oracles, central FD (`rel_err < 1e-6`), `CPU ↔ WebGPU` parity, `REQ-7.2 ±1e9` fuzz, `0 FDIV/FSQRT/IDIV/libm` disassembly.
     - **`T1` (`< 30 s`):** Single-tier `Lite` `L1` fast-loop canary (`QualifyConfig::fast_self_test`).
     - **`T2`:** Nested `Lite ⊂ Full ⊂ Pro ⊂ Ultra` `L1 → L2` monotonicity, `STAT uplo='U'`, live tier switching (`REQ-5.4`), `4×` bounce parity (`REQ-5.5`), L1D & WCET budgets (`REQ-6.1`, verified via `--profile profiling` `samply`/`hotpath` profiles + `realtime_wcet` per `.agents/rules/profiling-and-performance.md`).
     - **`T3`:** Stratified fixture waves running `L1` first (`DNAM_DIAG_STOP_AFTER_L2`) → `L2` → `L3`, committing cleanly every 1–2 certified fixtures.
     - **`T4`:** Full `CPU ↔ wgpu`, multi-SR (`44.1..384 kHz`), `REQ-8.5` watermark survival, `>= 95%` coverage, `moon check --all`, and Dual Clean-Room Critic sign-off.
