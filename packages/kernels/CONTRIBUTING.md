# Contributing to `dnam-kernels` (`packages/kernels/`)

This guide defines the safety, numerical, `#![no_std]` / `SPIR-V`, testing, and coverage requirements for **`dnam-kernels`** ([`README.md`](README.md)). All contributions must also comply with the root [`CONTRIBUTING.md`](../../CONTRIBUTING.md) and [`CLA.md`](../../CLA.md) (`git commit -s`).

---

## 1. Crate Architecture & Module Routing

Consult the [root `AGENTS.md`](../../AGENTS.md) for the workspace discovery map and the module layout below:

- **`src/lib.rs`:** Crate root enforcing `#![cfg_attr(not(test), no_std)]` and `#![forbid(unsafe_code)]`.
- **`src/simd.rs` & `src/simd/{const_eval/{v5_tiers,hbfir,decim},fp16,gpu_vec4,log_vca,stereo8}.rs`:** `KernelVec4`, `GpuVec4`, `StereoVec8`, `InterleavedStereo8<V>`, compile-time `SONA v5.0` tier specs (`[1, 2, 4, 8]` strips) and rate-bracketed `HB31_LIVE` / `DECIM47_LIVE` / `HB63` / `DECIM63_MASTER` / `HB23` / `SHARP3` taps, `0-FDIV` bidirectional `UnifiedLogKneeVca`, branchless `fp16` codecs, and subnormal/NaN bit flushing.
- **`src/ozaki_i32.rs`:** `pow2_ceil_fp32` and fast-math-immune `(2^8, 2^16, 2^24)` `3 × 8-bit` `i32` Ozaki slicing primitives.
- **`src/sona_core.rs` & `src/sona_core/{tpt_svf/{ltv,tone_folded,scans},os2x_hbfir/{live31,down2ch,master,decim},strip/{mix_m,dyn_d,dyn_d_adjoint,shape_s,runner,strip_adjoint},paralru,poly_adaa}.rs`:** Unified LTV `2×2` ZDF `TPT-SVF` (Atom `L`), `HB31_LIVE` + sinc-equalized `DECIM47_LIVE` / `DECIM63_MASTER` / `SHARP3` `2Ch`/`1Ch` oversamplers, stateless `4×4` contractive mixer (Atom `M`), ballistic/signed-flux `stereo_link` dynamic cell and `O(log2 N)` suffix-scan adjoint (Atom `D`), binomial-aligned `AlgADAA1(4096, NR3)` + $C^2$ wavefolder waveshaper (Atom `S`), and Strip-Major `[L -> M -> D -> S] × 4 + [L_4 -> M_4 -> L_5]` stereo/mono 4-frame micro-chunk forward/adjoint runners with causal 3-source M/S Strip-Highway ingress `(u_in, s_core_<t, v_T)`, `28`-feature (`8` binomial `L_2` + `8` `L_4` + `12` `L_5`) readout, and core-rate `s_core_out` emission.
- **`src/modal_and_transport.rs` & `src/modal_and_transport/{kautz/rotor_and_phasor,op_t,op_p}.rs`:** Contractive `f32` rotor, `4`-lane `Q0.32` quadrature phasor bank, Catmull-Rom `f32`/`fp16` delay readers, `clamp_transport_delay_f32`, `M=2`/`M=3` pitch/barberpole windowing, partitioned Schroeder diffusers, `0-ULP` freeze ring writes, coercive loop limiter, and `5 Hz` upstream DC blocker + `H1` Hilbert + `T1+` `Op-P` kernels.
- **`tests/sona_kernel_scans_and_parity.rs`:** Cross-module associative scan, Ozaki, and stereo parity integration tests.

---

## 2. Mandatory Engineering & `SPIR-V` / Real-Time Invariants

1. **Zero `unsafe` & Zero External Dependencies (`ref[repo.code.type-safety-and-imports]`, `ref[sdk.rust.safe-rust-and-boundaries]`):**
   - `dnam-kernels` must compile with `#![cfg_attr(not(test), no_std)]`, `#![forbid(unsafe_code)]`, zero external dependencies, and zero `alloc` / `Vec` usage in production code.
2. **Strictly `32-bit` Non-Test Arithmetic (`ref[sdk.rust.shared-nostd-kernels]`):**
   - Non-test code (`src/**/*.rs` outside `#[cfg(test)]`) may use **only** `f32`, `i32`, `u32`, `u16`, `u8`, `bool`, `usize`, and fixed arrays/slices—never `f64`, `i64`, `u64`, `i128`, or `u128`.
   - Zero runtime `FDIV` (`/`), `FSQRT`, `IDIV`/`UDIV`/`SDIV`, `libm` calls (`.sin()`, `.cos()`, `.tan()`, `.sqrt()`, `.exp()`, `.ln()`, `.powf()`), or `.rem_euclid()` in non-test code; use `KernelVec4`/`GpuVec4` `NR2`/`NR3` reciprocals and `rsqrt_pos_nr3()`, reciprocal multiplication, and power-of-two `& mask` wrapping.
3. **Explicit Implementations, `Debug` & File Ceilings (`ref[sdk.rust.explicit-simd-and-coverage]`, `ref[repo.code.modular-decomposition-and-tests]`):**
   - Zero `macro_rules!`, zero `#[cfg_attr(coverage, coverage(off))]`, and `#[derive(Debug)]` on every `pub struct` and `pub enum`.
   - Keep every `.rs` source file strictly `< 900` lines (`~250–650` lines), with zero `mod.rs` files and zero `\`-newline code golf.
4. **Universal Black-Box & Compile-Time Constant Rules (`ref[repo.code.universal-black-box]`, `ref[repo.code.constant-eval-and-derivations]`):**
   - Implement general mathematical basis operators only (zero device/brand circuit heuristics or bypass flags); derive polynomial/filter constants at compile time or document their derivation in `docs/specs/`.

---

## 3. Co-Located Tests (`proptest!`), Coverage (≥ 95%) & Quality Gates

- **4-Tier Testing Discipline:** Co-locate leaf unit tests and `proptest!` suites inside inline `#[cfg(test)] mod tests { ... }` at the bottom of each submodule (with `verify[...]` citations matching canonical rules in `docs/specs/`), keep facade inter-unit tests in parent modules, and keep cross-module parity/scan suites in `tests/sona_kernel_scans_and_parity.rs` (`never` read `docs/` files in Rust tests).

```bash
moon check kernels
moon run kernels:coverage
moon check tests
```

---

## 4. Pre-Commit Checklist

- [ ] Every modified `.rs` module passes `moon check kernels` (`fmt`, `clippy -D warnings`, `check`, `build --release`, `test`) with zero `f64`/`i64`/`u64`/`FDIV`/`FSQRT`/`libm` in non-test code.
- [ ] `moon run kernels:coverage` achieves `>= 95%` instrumented line coverage across `packages/kernels/src/`.
- [ ] `moon check tests` passes the root `AGENTS.md` byte budget (`< 5,000 B`, zero nested `AGENTS.md` files), `verify[...]` / `ref[...]` checks, and Markdown link integrity checks.
