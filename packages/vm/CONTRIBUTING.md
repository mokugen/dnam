# Contributing to `dnam-vm` (`packages/vm/`)

This guide defines the safety, `#![no_std]` / `!alloc`, `zerocopy`, testing, and coverage requirements for **`dnam-vm`** ([`README.md`](README.md)). All contributions must also comply with the root [`CONTRIBUTING.md`](../../CONTRIBUTING.md) and [`CLA.md`](../../CLA.md) (`git commit -s`).

---

## 1. Crate Architecture & Dependency Isolation

Consult the [root `AGENTS.md`](../../AGENTS.md) for the workspace discovery map:

- **`src/lib.rs`:** Crate root enforcing `#![cfg_attr(not(any(feature = "std", test)), no_std)]`, `#![deny(unsafe_code)]`, and `#![warn(unreachable_pub)]`.
- **`Cargo.toml` Dependencies:** Strictly limited to [`dnam-kernels`](../kernels/CONTRIBUTING.md) and `zerocopy` (`proptest` in `[dev-dependencies]` only). Zero `serde`, JSON parsers, filesystem/network crates, `crypto`, `wgpu`, or `64-bit` trainer traits.
- **Approved `unsafe` Scope (`ref[sdk.rust.safe-rust-and-boundaries]`):** `#[allow(unsafe_code)]` is restricted solely to hardware SIMD intrinsics under `src/math/{aarch64,x86}/**` and `FtzDazGuard` CSR registers in `src/types/fp_env.rs`. All of `src/bin/**`, `src/control/**`, `src/graph/**`, and `src/vm/**` enforce `#[forbid(unsafe_code)]`.

---

## 2. Real-Time, `!alloc`, & `zerocopy` Invariants

1. **`--no-default-features` (`!std` & `!alloc`):** Every public VM container parser (`DnamBinView::parse`, `strip_dnam_bin_to_tier`), `ControlBus::from_dnam_bin` + `ControlBusBacking::from_slices`, and `hydrate_slab_from_dnam_bin` / `SonaVm::open_dnam_bin` + `SonaVmBacking` must compile cleanly under `cargo check -p dnam-vm --no-default-features` and `wasm32-unknown-unknown` with zero heap allocation or `Drop` glue in real-time loops.
2. **Zero Stalls & Zero Transcendentals (`REQ-6.2`):** Non-test `src/**/*.rs` must emit zero hardware `FDIV`, `FSQRT`, `IDIV`/`UDIV`, `libm` relocations, or float `.rem_euclid()` calls.
3. **Declarative `zerocopy` Wire Structs (`ref[sdk.rust.zerocopy-wire-structs]`):** All `.dnam-bin` v5.0 (`"DNBN"`/`"DBRM"`/`"TSYN"`) and nested `Arena 0..3` structs derive `FromBytes`, `IntoBytes`, `KnownLayout`, `Immutable` (and `Unaligned` when cast from unaligned slices), verified with `const _: () = assert!(...)` layout assertions and zero manual `from_le_bytes`/`to_le_bytes` slicing.
4. **L1D Hot Slab & Multirate Budgets (`ref[arch.tiers.state-ram]`):** `SonaHotSlab` enforces exact compile-time `Live 2x` hot footprints (`Lite = 4,032 B <= 4,608 B`, `Full = 6,528 B <= 8,192 B`, `Pro = 11,520 B <= 16,384 B`, `Ultra = 20,480 B <= 32,768 B`), `HB31_LIVE` / `DECIM47_LIVE` + `SHARP3` (`PDC = 20 / 20 / 3`) + `Master` `DECIM63_MASTER` (`PDC = 38 / 32 / 3`), causal lower-triangular Strip-Highway (`s_core_<t`, tier-causal `v_T <= t(s)`), unified 1× `T` `[16, 32, 48, 64]` damped reflections, and `0-ULP` `1 -> 1` mono fast-path parity (`REQ-7.4`).
5. **Explicit SIMD & LOC Ceilings (`ref[sdk.rust.explicit-simd-and-coverage]`):** Zero `macro_rules!` SIMD wrappers, zero `#[cfg_attr(coverage, coverage(off))]`, zero `mod.rs` files, `< 700` lines target per `.rs` file (`< 900` guardrail ceiling), and inline `#[cfg(test)] mod tests` strictly at the bottom of source files.

---

## 3. Quality Gates & Pre-Commit Checklist

```bash
moon check vm
cargo check -p dnam-vm --no-default-features
cargo check -p dnam-vm --no-default-features --features alloc
cargo check -p dnam-vm --no-default-features --target wasm32-unknown-unknown
moon run vm:coverage
moon run vm:disasm
moon run vm:bench
moon run vm:profile
moon check tests
```

- [ ] Every modified file passes `moon check vm` (`fmt`, `clippy -D warnings`, `check`, `build --release`, `test`) and bare `--no-default-features` checks.
- [ ] `moon run vm:coverage` achieves `>= 95%` instrumented line coverage across `packages/vm/src/`.
- [ ] `moon run vm:disasm` passes `tests/realtime_disassembly_audit.rs` (shared `target/release-audit`) at pre-commit sign-off.
- [ ] `moon run vm:bench` (`cargo bench -p dnam-vm --bench realtime_wcet`) certifies `>= 14x / 8x / 4x / 2x` real-time margins across `Lite..Ultra` (`48 kHz`), `< 50 ns` `DnamBinView::bind_prevalidated` median latency, and `< 1.5 µs` `audit_afars_bibo_f32` Bernstein BIBO verification latency.
- [ ] `moon check tests` passes the root `AGENTS.md` budget, `zerocopy`, `#![no_std]`, and clean-label guardrails.
