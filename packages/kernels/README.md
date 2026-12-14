# `dnam-kernels` — Shared `#![no_std]` 32-bit SONA v5.0 DSP & Ozaki Kernel Crate

**`dnam-kernels`** (`packages/kernels/`) is the single-source `#![no_std]`, `#![forbid(unsafe_code)]`, zero-dependency 32-bit arithmetic core for **Dynamic Neural Audio Modeler (DNAM)** SONA v5.0. Every mathematical primitive in this crate compiles identically for multi-ISA CPU SIMD execution inside [`dnam-vm`](../vm/README.md) / [`dnam-engine`](../engine/README.md) (Rust 1.100.0) and offline AOT `cargo-gpu` `spirv-unknown-naga-wgsl` `.wgsl` compute shader emission (`tools/sona-shaders`, [`ADR-0022`](../../docs/adr/0022-sona-state-space-operator-and-webgpu-architecture.md), [`ADR-0030`](../../docs/adr/0030-sona-v5-seven-atom-interleaved-architecture.md)).

---

## Core Design Invariants

- **`#![no_std]`, `#![forbid(unsafe_code)]`, Zero External Crates:** Depends on zero external runtime crates (`proptest` is `[dev-dependencies]` only) and contains zero `unsafe` blocks or overrides.
- **Strictly 32-bit SPIR-V / WGSL-Clean Runtime Arithmetic:** Non-test code uses only `f32`, `i32`, `u32`, `u16`, `u8`, `bool`, `usize`, fixed arrays, and slices—zero `f64`, `i64`/`u64`/`i128`/`u128`, `alloc`, `Vec`, FDIV, FSQRT, IDIV/UDIV, `libm`, `rem_euclid`, `coverage(off)`, or `macro_rules!` boilerplate.
- **Compile-Time Constant Derivations:** Seeds, polynomial coefficients, filter poles, half-band FIR taps, and IEEE-754 boundary bit masks are derived via `const fn` evaluators and checked with compile-time `const _: () = assert!(...)` invariants ([`src/simd/const_eval.rs`](src/simd/const_eval.rs)).

---

## Module Architecture

| Module | Scope & Key Primitives |
| :--- | :--- |
| **[`src/lib.rs`](src/lib.rs)** | Crate root enforcing `#![cfg_attr(not(test), no_std)]` and `#![forbid(unsafe_code)]`. |
| **[`src/simd.rs`](src/simd.rs)** | Core SIMD & conversion traits/helpers: `KernelVec4`, `StereoVec8`, `InterleavedStereo8<V>`, IEEE-754 `f32` to/from fp16 (`u16` / `u32` / packed fp16x2), `flush_subnormal_f32_bits` / `scrub_and_flush_f32_bits`, `UnifiedLogKneeVca` (`log_vca.rs`), and submodules [`const_eval.rs`](src/simd/const_eval.rs) (`v5_tiers.rs`, `hbfir.rs`, `decim.rs`), [`op_constants.rs`](src/simd/op_constants.rs), [`fp16.rs`](src/simd/fp16.rs), [`gpu_vec4.rs`](src/simd/gpu_vec4.rs) (`GpuVec4`), and [`stereo8.rs`](src/simd/stereo8.rs). |
| **[`src/ozaki_i32.rs`](src/ozaki_i32.rs)** | Fast-math-immune 3 × 8-bit integer mantissa Ozaki slicing (`pow2_ceil_fp32`, `i32` dot contractions) for WebGPU Gram/RHS accumulation. |
| **[`src/sona_core.rs`](src/sona_core.rs)** | Homogeneous SONA v5.0 `[L -> M -> D -> S] × 4 + [L_4 -> M_4 -> L_5]` 28-feature strip core, causal 3-source M/S Strip-Highway ingress, & oversampling primitives: [`strip.rs`](src/sona_core/strip.rs) ([`mix_m.rs`](src/sona_core/strip/mix_m.rs), [`dyn_d.rs`](src/sona_core/strip/dyn_d.rs), [`dyn_d_adjoint.rs`](src/sona_core/strip/dyn_d_adjoint.rs), [`shape_s.rs`](src/sona_core/strip/shape_s.rs), [`runner.rs`](src/sona_core/strip/runner.rs), [`strip_adjoint.rs`](src/sona_core/strip/strip_adjoint.rs)), [`tpt_svf.rs`](src/sona_core/tpt_svf.rs) ([`ltv.rs`](src/sona_core/tpt_svf/ltv.rs) Atom `L`, [`tone_folded.rs`](src/sona_core/tpt_svf/tone_folded.rs), [`scans.rs`](src/sona_core/tpt_svf/scans.rs)), [`os2x_hbfir.rs`](src/sona_core/os2x_hbfir.rs) (`HB31_LIVE` [`live31.rs`](src/sona_core/os2x_hbfir/live31.rs), [`down2ch.rs`](src/sona_core/os2x_hbfir/down2ch.rs), `Master 4x` [`master.rs`](src/sona_core/os2x_hbfir/master.rs), sinc-equalized `DECIM47_LIVE` / `DECIM63_MASTER` / `SHARP3` [`decim.rs`](src/sona_core/os2x_hbfir/decim.rs)), [`paralru.rs`](src/sona_core/paralru.rs), [`op_n_pre.rs`](src/sona_core/op_n_pre.rs) (Pooled Atom `Q` Hermite quantizer + ZOH), and [`poly_adaa.rs`](src/sona_core/poly_adaa.rs) (`AlgADAA1(4096, NR3)` + C² wavefolder). |
| **[`src/modal_and_transport.rs`](src/modal_and_transport.rs)** | Crossbar, Convolver & Transport primitives: [`kautz/rotor_and_phasor.rs`](src/modal_and_transport/kautz/rotor_and_phasor.rs) (pure-`f32` contractive unit rotor, `PhasorQ32Bank4`), [`er_sparse.rs`](src/modal_and_transport/er_sparse.rs) (reflection tap ring & `Q10.6` layout constants), [`op_t.rs`](src/modal_and_transport/op_t.rs) ([`interp_and_window.rs`](src/modal_and_transport/op_t/interp_and_window.rs), [`quad_ortho.rs`](src/modal_and_transport/op_t/quad_ortho.rs) with unified `sigma_sat` cubic limiter & continuous `freeze_mix`), and [`op_p.rs`](src/modal_and_transport/op_p.rs) ([`hilbert_stereo.rs`](src/modal_and_transport/op_p/hilbert_stereo.rs), [`anchors.rs`](src/modal_and_transport/op_p/hilbert_stereo/anchors.rs), [`dc_and_tracker.rs`](src/modal_and_transport/op_p/dc_and_tracker.rs), [`t1_plus.rs`](src/modal_and_transport/op_p/t1_plus.rs), [`carrier_3basis.rs`](src/modal_and_transport/op_p/carrier_3basis.rs)). |
| **[`tests/sona_kernel_scans_and_parity.rs`](tests/sona_kernel_scans_and_parity.rs)** | Cross-module associative scan, Ozaki exactness, stereo parity, and `proptest!` verification suites. |

---

## Quickstart & Quality Gates

Run all tasks from the monorepo root via `moon`:

```bash
# Format check, clippy (-D warnings), typecheck, release build, and unit/proptest/integration tests
moon check kernels

# Individual tasks
moon run kernels:format-check
moon run kernels:lint
moon run kernels:typecheck
moon run kernels:build
moon run kernels:test
moon run kernels:coverage      # >= 95% instrumented line coverage
```

---

## License

Licensed under the [DNAM Source-Available & Branding License 1.0.0 (`../../LICENSE`)](../../LICENSE).
