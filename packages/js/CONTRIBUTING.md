# Contributing to `@dnam-project/dnam` (`packages/js/`)

This guide covers engineering, dual-target Rust compilation (Node.js 26 LTS `N-API v10` + WebAssembly `SIMD128`), strict Biome linting, TypeScript 7.0 typing, WebAudio `AudioWorklet` runtime boundary rules, testing, coverage, and profiling/benchmarking standards for **`@dnam-project/dnam`** ([`README.md`](README.md), specified in [`docs/specs/sdks/typescript_sdk.md`](../../docs/specs/sdks/typescript_sdk.md) and [`ADR-0013`](../../docs/adr/0013-typescript-sdk-architecture-and-dual-target-runtime.md)).

All contributions must also comply with the root [`CONTRIBUTING.md`](../../CONTRIBUTING.md) and [`CLA.md`](../../CLA.md) (`git commit -s`).

---

## 1. Unified Dual-Target Architecture & Zero-Duplication Rule

Consult the [root `AGENTS.md`](../../AGENTS.md) for the workspace discovery map:

1. **Zero Duplicated Engine Logic (`ref[sdk.ts.runtime.dual-target-drivers]`):**
   - Never reimplement DSP, ZOH sample-rate rescaling, 3-Phase control clamping, Lobatto calibration inversion, `v5.0` `"sona"` `zerocopy` container validation (`ref[sdk.rust.zerocopy-wire-structs]`), JSON schema validation, RFC 8785 JCS canonicalization, or suite-agile post-quantum provenance signature/receipt construction (`ADR-0031`) in TypeScript or in `packages/js/rust/`.
   - Delegate 100% of domain logic to `dnam-engine` and `dnam-capture` via [`rust/core/`](rust/core.rs). Keep `src/` strictly focused on idiomatic TypeScript ergonomics (`Model`, `GramMatrix`, `Engine`, `Parameter`, `DnamAudioNode`, async off-main-thread `TrainerSession` / `TrainerWorkerPool` with `0-ULP` `1`-vs-`N` canonical shard reduction inside `<= 512 MiB` WASM linear memory per `REQ-4.3`, plus browser `navigator.gpu` `.wgsl` submission with `0 KB` added to `dnam.wasm` and `<= 128 MiB` storage bindings), snake_case $\leftrightarrow$ camelCase key translation (`src/schema/case-codec.ts`), and native handle/buffer management (`0` runtime npm dependencies).
2. **Unified Dual-Target Rust Crate (`rust/` -> `dnam-js`):**
   - Uses the modern Rust 2024 `foo.rs` + `foo/bar.rs` module layout (zero `mod.rs` files, `ref[sdk.rust.modular-layout-and-proptest]`), enforces `#![deny(unsafe_code)]` at the crate root (`rust/lib.rs`, for `#[napi]` proc-macro expansion and Rust 2024 `#[unsafe(no_mangle)]` C-ABI symbol exports), and enforces `#[forbid(unsafe_code)]` on `core`, `error`, and `wasm::abi` (`ref[sdk.ts.runtime.zero-unsafe]`, `ref[repo.code.type-safety-and-imports]`, `ref[sdk.rust.safe-rust-and-boundaries]`). Never use `unsafe { ... }` blocks, `unsafe impl Send`, or raw pointer slice aliases anywhere in `rust/`; use `&mut [f32]` / `&mut [f64]` N-API slice parameters and owned `Vec<f32>` snapshots for background `AsyncTask` workers.
   - [`rust/core.rs`](rust/core.rs) + `rust/core/{engine,container,control,provenance,operators}.rs` implement the target-agnostic safe Rust core (`#[forbid(unsafe_code)]`).
   - **Host Target (`#[cfg(not(target_arch = "wasm32"))]` in [`rust/napi.rs`](rust/napi.rs)):** Compiles via `napi` (`napi10`) into `dist/native/{release,debug,profiling}/dnam.<platform>-<arch>.node` with zero-copy `Float32Array`, `Float64Array`, and `Uint8Array` borrows plus libuv worker-pool `AsyncTask` support (`processAsync`).
   - **WASM Target (`#[cfg(target_arch = "wasm32")]` in [`rust/wasm.rs`](rust/wasm.rs)):** Compiles for `wasm32-unknown-unknown` (`dnam.wasm` runtime `--no-default-features` and `dnam_capture_worker.wasm` trainer `--features worker-trainer`) with `.cargo/config.toml` `+simd128` flags, strictly instantiated asynchronously off the browser main thread via `WebAssembly.compileStreaming` / `WebAssembly.instantiate` inside dedicated Web Workers or `AudioWorkletGlobalScope` (`0` main-thread sync `new WebAssembly.Instance(...)`, `<= 512 MiB` trainer worker memory ceiling per `REQ-4.3`, zero-alloc audio thread per `REQ-6.3`). `scripts/build_wasm.mjs` builds `--debug`, `--release` (`wasm-opt -O1 --strip-dwarf --strip-producers`), and `--profiling` (`wasm-opt -O1 --debuginfo`), and `package.json` `"files"` excludes `dist/native/{debug,profiling}` and `dist/wasm/{debug,profiling}` so only `release` artifacts are published.
3. **Feature-Oriented TypeScript 7, Hierarchical Submodules & WebAudio `AudioWorklet` SDK (`src/`, `ref[repo.code.modular-decomposition-and-tests]`):**
   - Conditional `exports` in [`package.json`](package.json) route Node.js 26 LTS (`"node"` -> [`src/node.ts`](src/node.ts)) to `NapiDriver` ([`src/internal/native/napi.ts`](src/internal/native/napi.ts)) and Browser/Bundler imports (`"browser"` -> [`src/browser.ts`](src/browser.ts)) to `WasmDriver` ([`src/internal/native/wasm.ts`](src/internal/native/wasm.ts)).
   - Feature directories: `src/model/`, `src/engine/`, `src/parameters/`, `src/tempo/`, `src/schema/`, `src/provenance/`, `src/dsp/`, `src/trainer/`, `src/web-audio/`, and private `src/internal/`. Route all intra-package imports directly to concrete leaf modules with zero non-exported internal `index.ts` barrels (`model/`, `engine/`, `trainer/`, `internal/native/{napi,wasm}/`), restrict explicit named re-exports strictly to declared `package.json` `"exports"` entrypoints, and decompose large drivers (`napi.ts` + `napi/*.ts`, `wasm.ts` + `wasm/**/*.ts`) and domain modules into focused child modules (`< 900` LOC ceiling, zero `\n\` code-golfing or JSDoc stripping).

---

## 2. Build, Profiling & Development Commands

Run all commands via **`moon`**:

```bash
# 1. Compile both the native Node.js 26 N-API v10 addon (.node) and WASM SIMD128 binary (.wasm)
moon run js:build-rust

# 2. Full build (Rust N-API + WASM + TypeScript ESM bundles + web-audio-processor.js + .d.ts)
moon run js:build

# 3. Build symbolicated profiling WASM (--profile profiling), run tests/profile/**/*.test.ts, and capture V8 --cpu-prof profiles
moon run js:profile
```

---

## 3. Strict Biome & Runtime Boundary Rules (`ref[sdk.ts.layout.dependency-direction]`)

Root [`biome.json`](../../biome.json) and [`tsconfig.json`](tsconfig.json) enforce strict typing and runtime isolation:

1. **Browser, Schema & Worklet Isolation:** `src/browser.ts`, `src/internal/native/wasm.ts`, `src/internal/native/wasm/**/*.ts`, `src/schema/**/*.ts`, and `src/web-audio/**/*.ts` must never import `node:*` built-in modules (`noRestrictedImports` in `biome.json`).
2. **Zero-Dependency Package & `AudioWorkletGlobalScope`:** `@dnam-project/dnam` has zero runtime npm dependencies (`"dependencies"` is omitted), and `src/web-audio/processor.ts` bundles into a standalone `dist/web-audio-processor.js` module.
3. **Strict TypeScript 7 (`tsc --noEmit`):** Maintain `strict: true`, `noUncheckedIndexedAccess: true`, `exactOptionalPropertyTypes: true`, and `verbatimModuleSyntax: true` with zero `any` or non-null assertions (`!`).
4. **Zero Internal Barrels & Wildcard Re-Exports (`noBarrelFile` & `noReExportAll`):** Forbid `export *` everywhere and forbid barrel files outside declared `package.json` `"exports"` entrypoints.

---

## 4. 4-Tier Testing, Coverage (≥ 95%) & Benchmarks (`vitest` v5 + `@vitest/browser-playwright` + `fast-check`)

Follow the 4-tier testing hierarchy (`ref[repo.code.modular-decomposition-and-tests]`): co-locate leaf/domain **`fast-check`** (`fc.assert(fc.property(...))`) unit tests (`src/**/*.test.ts`) and headless Chromium WebAudio & Web Worker pool tests (`src/**/*.browser.test.ts` via `@vitest/browser-playwright` with COOP/COEP `crossOriginIsolated` headers) directly beside the modules they test (never create `src/**/__tests__/`, generic `test(s).ts`, `src/**/*.spec.ts`, or `*coverage*.test.ts` grab-bags), and keep cross-domain / N-API $\leftrightarrow$ WASM parity / profiling suites under `tests/integration/` and `tests/profile/`. Default `js:test` and `js:coverage` run `node` + `chromium` suites under `DNAM_BUILD_PROFILE="debug"` (excluding `tests/profile/**`), while `moon run js:profile` runs `tests/profile/**/*.test.ts` alongside `scripts/profile_sdk.mjs` under `DNAM_BUILD_PROFILE="profiling"`. Verify snake_case $\leftrightarrow$ camelCase codec roundtrips, container header/arena integrity (`[1, 2, 4, 8]` strips), 3-Phase parameter clamping, ZOH sample-rate rescaling, `Live` (`20 / 20 / 3`) vs. `Master` (`38 / 32 / 3`) `PDC` and N-API $\leftrightarrow$ WASM parity across `44.1..384 kHz`, suite-agile PQC (`MLDSA87-ECDSA-P384-SHA384`, `SLH-DSA-SHAKE-192s`, `ML-KEM-1024 + P-384` HPKE) provenance and sealing, `0-ULP` `1`-worker vs. `N`-worker sharded solver parity, and WebAudio `OfflineAudioContext` + `AudioWorkletNode` shared-ring state transitions.

```bash
# 1. Run all js quality gates (format-check, lint, typecheck, build, test; excludes tests/profile/**)
moon check js

# 2. Run unit, fast-check property, and differential N-API vs WASM tests with >= 95% v8 coverage
moon run js:coverage

# 3. Run statistical Vitest 5 benchmarks
moon run js:bench
```
