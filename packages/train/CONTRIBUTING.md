# Contributing to `dnam-train` (`packages/train/`)

This guide defines the safety, crate-boundary, `wgpu`, testing, and coverage rules for **`dnam-train`** ([`README.md`](README.md)). All contributions must also comply with the root [`CONTRIBUTING.md`](../../CONTRIBUTING.md) and [`CLA.md`](../../CLA.md) (`git commit -s`).

---

## 1. Crate Architecture & Dependency Isolation

Consult the [root `AGENTS.md`](../../AGENTS.md) for the workspace discovery map:

- **`src/lib.rs`:** Enforces `#![deny(unsafe_code)]`, `#![warn(missing_docs)]`, and `#![warn(unreachable_pub)]`.
- **Approved `unsafe` Scope (`ref[sdk.rust.safe-rust-and-boundaries]`):** `#[allow(unsafe_code)]` is restricted exclusively to hardware SIMD intrinsics inside `src/math/{aarch64,x86}/**` (with module-level `#[allow(unsafe_code)]` in `src/math.rs`). All other modules (`linalg`, `losses`, `control`, `solver`, `wide_gram`, `planner`, `runner`, `cpu`, `gpu`, `error`, `math/trainer`, `math/wasm`, and `tests/`) enforce `#[forbid(unsafe_code)]`.
- **Forbidden Dependencies (`ref[sdk.rust.safe-rust-and-boundaries]`):** Never depend on `dnam-engine`, `dnam-capture`, `dnam-fixtures` (even in `[dev-dependencies]`), `sona-shaders` crate directly (excluded build tool pulling `cargo-gpu`/`naga`), `serde`, `ndarray`, `nalgebra`, `rustfft`, `realfft`, `clap`, or `cpal`.
- **Universal Black-Box Discipline (`ref[repo.code.universal-black-box]`):** Never embed fixture names, brand/circuit templates, control-name heuristics, or threshold-based early exits (`BestUntilDiminishingReturns` `|ΔPhaseLock| < 0.01 dB/epoch` only).

---

## 2. Numerical, `wgpu`, Wire & Structural Invariants

1. **Zero-ULP IEEE-754 & `Wide192Accum` Determinism:** Hardware `TrainerMathBackend` tile contractions use strict non-FMA arithmetic for bit-exact parity against `ScalarBackend`. Canonical SHA-256 input-gram hashing (`DNAM-GRAM-INPUT-V3`), GPU ABI buffers, Arena 0 `ControlBusAfarsV5Wire` (`11,968 B`), packed `W_s × 7,104 B` (`111 × 64 B` per record) `"GRAS"` pullback sufficiency capsules feeding `< 1.5 ms` `PAFA` (`uatt_jnd`) acquisition, and `DNPR` snapshots use declarative `#[repr(C)]` `zerocopy 0.8` wire structs.
2. **Checked-In AOT `.wgsl` Consumption & Startup Probes (`ref[train.pipeline.webgpu-scans-and-ozaki]`):** Embed all fourteen SONA v5.0 `.wgsl` artifacts and `manifest.json` from `../../tools/sona-shaders/wgsl/` via `include_str!`. Verify SHA-256 digests, workgroup SRAM limits (15,872 B), and the sub-millisecond `ozaki_gram_rhs_i32` startup probe before dispatching GPU kernels, falling back cleanly to `CpuRunner`.
3. **2-D VRAM Planning, Stack Safety & Chunked-BPTT:** Keep GPU storage bindings within `min(128 MiB, device_max_storage_binding_size)` with automatic `Streamed` fallback. Keep `SonaV5ModelF64` stack-safe (within 16,384 B via boxed storage), stream 16,384-frame chunked-BPTT with cached lower-tier `(y_strips_<t, s_core_<t)` replay, and preserve bit-exact 1-thread vs N-thread parity across `std::thread::scope` and `wasm32` slices.
4. **Modularity & Coverage (`ref[sdk.rust.modular-layout-and-proptest]`):** Zero `mod.rs` files, zero `coverage(off)`, zero `macro_rules!` in `src/math/**`, every `.rs` file below 900 lines (targeting 250–650), zero nested `AGENTS.md` files, and inline `#[cfg(test)] mod tests` with `proptest!` suites co-located at the bottom of source files.

---

## 3. Quality Gates

```bash
moon check train
cargo check -p dnam-train --no-default-features
cargo check -p dnam-train --no-default-features --target wasm32-unknown-unknown
cargo clippy -p dnam-train --no-default-features --all-targets -- -D warnings
moon run train:coverage
moon run train:qualify
moon check tests
```

- [ ] `moon check train` (`format-check`, `lint`, `typecheck`, `build`, `test`) and `--no-default-features` / `wasm32` builds pass cleanly.
- [ ] `moon run train:coverage` achieves at least 95% line coverage across `packages/train/src/`.
- [ ] `moon run train:qualify` passes the opt-in `#[ignore]`d multi-epoch / end-to-end solver qualification tests at pre-commit sign-off.
- [ ] `moon check tests` passes all boundary, `unsafe`, `zerocopy`, and hygiene guardrails.
