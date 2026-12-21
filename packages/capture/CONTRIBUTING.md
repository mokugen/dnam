# Contributing to `dnam-capture` (`packages/capture/`)

This guide covers engineering, numerical accuracy, safety, testing, and coverage standards for **`dnam-capture`** ([`README.md`](README.md)), the pure-IO capture, `.dnam-proj` (`DNPJ`) container, and `SONA v5.0` (`dnam-train` WebGPU/CPU Constructive Strip-Highway Booster, `[30, 58, 114, 226]` Block-Triangular / Multi-RHS VarPro / `STAT`, 8-site offline attention, Observable `PiSSA` `Subspace-LM` over 4-Regime Warm-Carry Multiple-Shooting, and Helmert `AFARS` + `< 1.5 ms` `PAFA` control solver) orchestration crate for **DNAM**.

All contributions must also comply with the root [`CONTRIBUTING.md`](../../CONTRIBUTING.md) and [`CLA.md`](../../CLA.md) (`git commit -s`).

---

## 1. Crate Architecture & Directory Layout

Consult the [root `AGENTS.md`](../../AGENTS.md) for the workspace discovery map and the module layout below:

- **`src/lib.rs`:** Crate root (`#![forbid(unsafe_code)]`, pure IO buffers, zero CLI/OS audio), `DNAM-GRAM-INPUT-V3` SHA-256 fingerprint (`compute_gram_input_fingerprint`), and IEEE-754 RNE `fp16` coreset quantization (`f32_to_fp16_bits`, `fp16_bits_to_f32`).
- **`src/align.rs`, `src/align/{wav_wire,regimes,calibration}.rs`, `src/targets.rs`, `src/resampler.rs` & `src/audit{,.rs,/manifest.rs}`:** 5-bit-depth (`Int12`/`Int16`/`Int24`/`Int32`/`Float32`) `zerocopy` in-memory WAV PCM codec, `<f4` SHA-256 provenance digest, Phase-0 `CALB` loopback deconvolution, 4-regime Kaiser-sinc sub-sample alignment (within 0.02 samples), sub-0.05 dB acoustic null homing, 0.15 dB thermal recovery gate, 400 ms mic-pad probe ratio, `DistillationTarget`, zero-phase Kaiser-sinc 8..192 kHz <-> 48 kHz resampling, and Non-Stop 3-Phase Control-Space Audit helpers (`AFARS` sub-1.5 us cubic-Bernstein convex-box BIBO projection and < 1.5 ms `PAFA` `uatt_jnd` active probe prescriptions).
- **`src/stimulus.rs` & `src/stimulus/{fft,waveforms,safeguards,laws,physics_probe,pipeline,null_test,sealing,batch}.rs`:** Sub-1.5 ms closed-loop `AdaptiveStimulusController`, `A1..A6` excitation primitives, `Laws 0.A–0.F` hardware safeguards (`Law 0.F` sub-0 dBFS mic-capsule/preamp clip & `recapture_clipped_stem`), `Laws 1–3` & `Theorem 4.5–4.8` active learning, level-invariant `SSM-LFO` Quad-Bus extraction, Mode-1 streaming (`train_adaptive_target` + 1.0 s `run_live_null_test_and_autopatch`), and Mode-2 sans-IO batch (`generate_stimulus_batch`, `generate_refinement_stimulus_batch`, `solve_from_responses`, `solve_from_responses_with_options`).
- **`src/proj.rs` & `src/proj/{schema,directory,capsules,bundle,vault}.rs`:** Single-file cloud-ready `.dnam-proj` (`DNPJ`, `"sona"` `zerocopy`, fail-closed pre-v5 rejection) container (`parse_proj_manifest_range`, `DnamProjView`, `build_dnam_proj_container`, `compact_to_capsules`, sub-0.2 ms `export_runtime_dnam`), `CALB`/`SPCM`/`INPC`/`STMC`/`STAT`/`GRAS`/`WGHT` chunks plus 64 B-padded suite-agile PQC `AUTH` (`ProjAuthHeaderWire` + RFC 10073 `MLDSA87-ECDSA-P384-SHA384` over `"DNPJ-PROJECT-MANIFEST-V5"`, `ADR-0031`), `uplo='U'` Block-Triangular `STAT` (`[30, 58, 114, 226] <= 256`) and 64 B-aligned packed `W_s × 7,104 B` per-stem `GRAS` `AFARS` pullback sufficiency capsules, and Two-Path Capture Vault (`add_capture`, `remove_capture`, `replace_capture`, `set_capture_enabled`) with sub-0.2 ms zero-WAV `STAT` stem-toggle re-solve and sub-2 ms zero-WAV `GRAS` incremental resume.
- **`src/metrics.rs` & `src/metrics/{advisory,certification,repeatability}.rs`:** Unified `8-Domain UATT` perceptual certification suite, coherence-gated `UattScore`, `R = 3` repeatability profiling, non-blocking plain-English creator `FidelityAdvisoryReport`, and psychoacoustic-JND 4-tier non-regression verification (`check_uatt_adjacent_monotone`).
- **`src/whitebox.rs` & `src/whitebox/{wire,runners,faust,ipc,session}.rs`:** 64 B `DnwbHeader64BWire` `zerocopy` & `postcard` pipe IPC framing, `FaustRunner`, `SpiceRunner` (`PCHIP` $4f_s$ + 309-tap Kaiser-sinc $4\times \to 1\times$ decimation), and persistent `DnwbWorkerSession`.
- **`src/solver.rs` & `src/solver/{progress,stage_a_probe,stage_b_backbone,stage_c_knobs,stage_d_audit,stages}.rs`:** Delegates mathematical system identification to `dnam-train`: data-driven Stage-A `{T, P, Q}` physics probing (`stage_a_probe/{pooled_q,tpq_seed}`), `ReferencePivot` SIMO Circuit-Union board (`Theta_board`) with 8-site offline attention (`1.5-Entmax` principal-phasor BLA, LFO/delay wake, `G_0`-whitened `PiSSA-DoRA` `w_ro_head[0..8]`), Multi-RHS VarPro + Envelope-Theorem `L-BFGS` Constructive Strip-Highway Booster (`uplo='U'` `STAT`, non-collinear upper-strip poles & `9×9` Woodbury `w_ro_head[1..7]`), full-coreset Stratified 4-Regime Warm-Carry Multiple-Shooting (`16,384` fr + `>= 32,768`-fr macro polish) Observable `PiSSA` `Subspace-LM` + sub-2 ms Helmert `AFARS` assembly + packed `W_s × 7,104 B` `GRAS` + `< 1.5 ms` `PAFA` (`uatt_jnd`), mode-matched `RenderMode::Live` / `RenderMode::Master` certification (`REQ-5.5`), `DNPR` 256 B seqlock telemetry (`modal_poles_q8[16]`), sub-0.1 ms `.dnam-prev`, and live-carrier Tardos + `SO(4)`/`SO(8)` buyer watermarking.
- **`tests/*.rs`:** Integration, adversarial boundary, fast canary quartet, `proptest!` suites (`verify[...]`), and the unified 1-capture SONA v5.0 symmetric 6-level (`L1`–`L6`) qualification suite (`qualification_suite`: standalone sub-30 s `prove_vm_tier_expressiveness_oracle` enforcing `ref[qual.tiers.stratification]`, sub-20 ms structural container checks, 3 parallel `Chain-01..18` certification shards `shard_a_drives_and_lti` / `shard_b_amps_and_dynamics` / `shard_c_modulation_and_rigs`, `multirate_parity`, and 4 bounded `CPU <-> wgpu` E2E parity tests).
- **`benches/bench_capture.rs`:** Criterion throughput benchmarks for `uplo='U'` Block-Triangular `STAT` solves, `GRAS` zero-WAV resume, `compact_to_capsules`, and `export_runtime_dnam`.

---

## 2. Core Invariants

1. **100% Safe Rust (`#![forbid(unsafe_code)]`), `zerocopy` Wire Structs, Pure IO Buffers & File Hygiene:**
   - `dnam-capture` enforces `#![forbid(unsafe_code)]` across all library, test, and benchmark targets (`ref[repo.code.type-safety-and-imports]`, `ref[sdk.rust.safe-rust-and-boundaries]`), zero `mod.rs` files (`ref[sdk.rust.modular-layout-and-proptest]`), zero `clap` or `cpal` dependencies, under 900 lines per `.rs` file, and declarative `zerocopy` wire structs (`ref[sdk.rust.zerocopy-wire-structs]`, `.agents/rules/zerocopy-wire-structs.md`) with `postcard` IPC (`ADR-0023`).
2. **Exact Engine-Capture Isomorphism & Black-Box Solver Purity (`ref[arch.isomorphism.two-sweep]`, `ref[arch.isomorphism.audit-wiring]`):**
   - Never duplicate DSP operator math, 3 kHz `ControlBus` `AFARS` recurrences, or `.dnam` binary framing; depend directly on [`dnam-engine`](../engine/README.md) and [`dnam-train`](../train/README.md), and keep `src/` 100% data-driven with zero fixture or circuit-template heuristics (`.agents/rules/universal-black-box.md`).
3. **`f64` Sufficient Statistics, `uplo='U'` Block-Triangular `STAT` & `7,104 B` `GRAS` Capsules (`ref[container.proj.stat-uplo-u]`, `ref[train.gram.accuracy-contract]`):**
   - Accumulate and factor all Gram matrices $\mathbf{G}$ and cross-correlations $\mathbf{C}$ in IEEE-754 `f64` column-major upper-triangular order (`uplo='U'`), and persist 64 B-aligned `7,104 B` per-stem `GRAS` `AFARS` pullback sufficiency capsules for zero-WAV vault edits without mutating locked lower-tier strip states.
4. **Non-Stop 3-Phase Control-Space Audit (`ref[train.audit.phase1.clamp-stability]`):**
   - Never block unattended capture or vault editing on interactive prompts; clamp unobserved control ranges, switches, and stability bounds automatically.

---

## 3. Quality Gates & Verification Commands

Run all checks from the workspace root via `moon`:

```bash
moon check capture
moon run capture:coverage
moon run capture:qualify
moon run capture:bench
```
