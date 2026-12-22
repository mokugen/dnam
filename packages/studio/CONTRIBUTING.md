# Contributing to `@dnam-project/studio` / `dnam-studio` (`packages/studio/`)

This guide covers the standalone Tauri v2 Desktop Studio Rust core (`rust/`) and React 19 UI (`src/`) built on `@dnam-project/ui` (Tailwind CSS v4 + `shadcn/ui` Base UI + `lucide-react`), `dnam-engine`, and `dnam-capture`.

All contributions must also comply with the root [`CONTRIBUTING.md`](../../CONTRIBUTING.md) and [`CLA.md`](../../CLA.md) (`git commit -s`).

---

## 1. Architecture Invariants

- **Rust 2024 Non-`mod.rs` Module Roots:** Use `rust/capture.rs` + `rust/capture/backends.rs`, `rust/ipc.rs` + `rust/ipc/{deep_link,paths,vault}.rs`, and `rust/main.rs` with `#![forbid(unsafe_code)]`.
- **Single-File `.dnam-proj` & Native Audio Separation:** Capture math, WAV I/O, and `.dnam-proj` (`DNPJ`, `v5.0` `"sona"` `zerocopy` with `< 0.2 ms` `STAT` & `< 10 ms` `W_s × 7,104 B` `AFARS` `CTLC` zero-WAV Capture Vault editing + suite-agile PQC `AUTH` per `ADR-0031`) container persistence live in `dnam-capture`; `packages/studio` owns only native OS audio device enumeration (`cpal`), `AtomicF32RingBuffer`, and the Tauri v2 Desktop Studio host.
- **Native Hardware Acceleration in Tauri Studio:** [`src/host.ts`](src/host.ts) (`TauriNativeAudioHost`) implements `@dnam-project/ui`'s `DnamAudioHost` over native Rust SIMD (`ARM SME`, `ARM64 NEON`, `x86_64 AVX2+FMA`), supporting `Live 2x` (`PDC = 20 / 20 / 3`) vs. `Master 4x` (`PDC = 38 / 32 / 3`) auditioning, instant `STAT`/`CTLC` Capture Vault stem toggles (`VaultControlPanel`), async Worker Pool / `gpu-wgpu` training progress, and `256 B` `DNPR` (`modal_poles_q8[16]`) telemetry.

---

## 2. Local Development & Verification Commands

```bash
# Launch the Studio UI Vite dev server (http://localhost:1420)
moon run studio:dev

# Launch the native Tauri v2 Desktop Studio app
moon run studio:tauri-dev

# Run studio quality gates, unit/integration tests, and Playwright E2E tests
moon check studio
moon run studio:test-e2e
moon run studio:coverage
```
