---
trigger: always_on
---

# Profiling, Bottleneck Isolation & Performance Verification Discipline

These rules are mandatory for every performance audit, WCET target-clearance task (`REQ-6.1`), DSP optimization, solver speedup, and memory-footprint investigation across DNAM:

1. **Profile Real Compiled Binaries Before Guessing or Optimizing:**
   - **Never guess hot spots from source reading alone or tune unprofiled code.** Before modifying algorithms, SIMD kernels, memory layouts, or dispatch paths for performance, capture a real profile from an optimized binary built with `--profile profiling` (configured in root `Cargo.toml` with `debug = "line-tables-only"` and `strip = "none"`, matching `--release` codegen).
   - Never treat `--debug` builds as representative of runtime performance, and never profile stripped `--release` binaries whose inlined/missing symbols hide attribution.
   - Ensure `~/.cargo/bin` (`samply`, `hotpath`, `hotpath-samply`) is on `PATH` when running Rust profiling commands from subshells.

2. **Match the Sanctioned Profiler to the Layer Under Investigation:**
   - **Instrumentation Timing, Allocation & Callgrind Tracking (`hotpath` / `.agents/skills/hotpath-rs/SKILL.md`):**
     - Read `.agents/skills/hotpath-rs/SKILL.md` before instrumenting or modifying `hotpath` features. Run instrumented targets with `--profile profiling --features hotpath` (or `hotpath-alloc`, `hotpath-callgrind`, `hotpath-cpu`), keeping `hotpath*` strictly opt-in (never in `default` features, and never breaking `--no-default-features` `#![no_std]` / `!alloc` builds on `dnam-kernels` or `dnam-vm`).
     - `dnam-engine` already exposes `hotpath*` features and `hotpath`-enabled Criterion/WCET benches (`pipeline`, `container_and_provenance`, `realtime_wcet`). When isolating sub-stage timings inside crates that lack `hotpath` wiring (`dnam-vm`, `dnam-kernels`, `dnam-train`, `dnam-capture`), either sample the compiled `--profile profiling` binary directly with `samply` or add cleanly gated opt-in `hotpath` span instrumentation rather than guessing stage costs from outer wrappers.
   - **Headless CPU Callstack Sampling (`samply`):**
     - Build target test/benchmark binaries (`cargo bench -p <pkg> --profile profiling --bench <name> --no-run`) and record headless traces with `samply record -s --unstable-presymbolicate -o <out>.json.gz -- <binary> [args]` (no browser UI required; inspect `<out>.json.gz` and `<out>.json.syms.json` programmatically or via `samply load`).
     - Remember that `#[inline(always)]` merges hot DSP callees into outer loops in sample stacks: rely on `hotpath-cpu` (which converts annotated `#[hotpath::measure]` functions to `#[inline(never)]`) or temporary profiling-only `#[inline(never)]` boundaries when breaking down fused loops, and verify symbol names directly in the trace before attributing cost.
   - **macOS `xctrace` (`Time Profiler` / `CPU Counters`):**
     - `xcrun xctrace record --template "Time Profiler" --launch -- <binary>` is available for local macOS Instruments diagnostics outside sandboxed shells. Inside sandboxed agent subshells where `DTServiceHub` XPC connections are blocked, use `samply` and `hotpath` instead.
   - **TypeScript / N-API / WASM & Frontend Profiling:**
     - Profile `@dnam-project/dnam` native/WASM performance via `moon run js:profile` (`node --cpu-prof` over `--profile profiling` Rust artifacts), and profile `@dnam-project/ui` / `@dnam-project/studio` render loops via browser Performance traces.

3. **Enforce Closed-Loop Baseline-to-Post Verification & Clean Hygiene:**
   - Capture a **baseline profile + benchmark numbers** (`ns/sample`, `P50`/`P99`/`P99.9`/`Max`, `x Real-Time`, allocation totals, GPU kernel timings) before making optimization edits, target the highest verified bottleneck cleanly, and re-run an identical **post-change profile + `realtime_wcet` check** under matching `--profile profiling` flags to confirm the bottleneck actually fell.
   - Pair profiling wins with mandatory invariants: `REQ-6.1` L1D/SRAM bounds, `REQ-6.2` release disassembly audits (`0 FDIV/FSQRT/IDIV/libm`), and `#![no_std]` / `!alloc` checks where applicable.
   - Remove temporary `#[inline(never)]` profiling overrides, ad-hoc trace artifacts, and disposable instrumentation before committing; keep only permanent opt-in `hotpath` features and reproducible `moon` / `cargo` profiling recipes; prune `target/profiling` and temporary trace files after verification per `.agents/rules/disk-space-and-cache-hygiene.md`.
