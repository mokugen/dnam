# `dnam-capture` — Pure-IO Capture, `.dnam-proj` (`DNPJ` v5.0) Vault & `SONA v5.0` Orchestrator

**`dnam-capture`** (`packages/capture/`) is the 100% safe-Rust (`#![forbid(unsafe_code)]`, `wasm32`-safe) pure IO-buffer capture, single-file `.dnam-proj` (`DNPJ`, `"sona"` `zerocopy`) project container, and `SONA v5.0` orchestration crate for **Dynamic Neural Audio Modeler (DNAM)**.

By linking [`dnam-engine`](../engine/README.md), [`dnam-train`](../train/README.md), `dnam-vm`, and `dnam-kernels` directly, `dnam-capture` executes the `#![no_std]` + `alloc` seven-atom interleaved Strip-Highway DSP architecture (`[L -> M -> D -> S] x 4 + [L_4 -> M_4 -> L_5]` homogeneous 28-feature strips with causal `(u_in, s_core_<t, v_T)` ingress, unified 1x `[16, 32, 48, 64]` continuous-lag `T` reflections and `[1, 2, 3, 4]` `TransportQuad`s, `{P, Q}` pooled operators, and 3 kHz `11,968 B` `AFARS` Parametric Control Bus), Constructive Wire-Snapped `[1, 2, 4, 8]` Strip Booster, `[30, 58, 114, 226]` Block-Triangular VarPro / `uplo='U'` `STAT`, and `.dnam` / `.dnam-seal` / `.dnam-prev` framing across native hosts (`wgpu` / CPU SIMD), Node.js `N-API`, Browser `WebWorker`s, and Cloudflare Workers (`ref[arch.isomorphism.two-sweep]`, [`sona_architecture.md`](../../docs/specs/architecture/sona_architecture.md), [`ADR-0020`](../../docs/adr/0020-modular-monorepo-and-dnam-proj-container.md), [`ADR-0030`](../../docs/adr/0030-sona-v5-seven-atom-interleaved-architecture.md)).

---

## Key Capabilities

- **Single-File Cloud-Ready `.dnam-proj` (`DNPJ` `zerocopy`) Container & Two-Path Capture Vault ([`src/proj.rs`](src/proj.rs)):**
  - Front-loaded 64 B Preamble + 64 B Chunk Directory (`CALB`, `SPCM`, `INPC`, `STMC`, `STAT`, `GRAS`, `WGHT`, suite-agile PQC `AUTH` via RFC 10073 `MLDSA87-ECDSA-P384-SHA384` with `crc32c` + `sha256`) + 64 B-aligned RFC 8785 JCS `DnamProjManifest` inspectable via a single HTTP Range `bytes=0-65535` read (`parse_proj_manifest_range`, [`project_container_format.md`](../../docs/specs/containers/project_container_format.md)).
  - Compositional Capture Vault (`add_capture`, `remove_capture`, `replace_capture`, `set_capture_enabled`), sub-0.2 ms zero-WAV `[30, 58, 114, 226]` Block-Triangular `STAT` stem-toggle re-solve, sub-2 ms zero-WAV `7,104 B` `GRAS` `AFARS` pullback sufficiency incremental resume, sub-1 ms raw `SPCM` stripping (`compact_to_capsules`), and sub-0.2 ms runtime `.dnam` emission (`export_runtime_dnam`).
- **Closed-Loop `AdaptiveStimulusController` & Unified Dual-Mode API ([`src/stimulus.rs`](src/stimulus.rs)):**
  - Sub-1.5 ms per 96 ms cyclic frame `A1..A6` synthesis, `Laws 0.A–0.F` hardware safeguards (`Law 0.F` sub-0 dBFS microphone capsule / external preamp clip protection & `recapture_clipped_stem`), level-invariant `SSM-LFO` Quad-Bus extraction, Mode-1 streaming (`train_adaptive_target` + 1.0 s `run_live_null_test_and_autopatch`), and Mode-2 sans-IO batch (`generate_stimulus_batch`, `generate_refinement_stimulus_batch`, `solve_from_responses`, `solve_from_responses_with_options`).
- **5-Bit-Depth In-Memory WAV Codec & 4-Regime Sub-Sample Alignment ([`src/align.rs`](src/align.rs), [`src/align/regimes.rs`](src/align/regimes.rs)):**
  - Buffer-in/buffer-out `Int12`/`Int16`/`Int24`/`Int32`/`Float32` WAV PCM encoding/decoding, `<f4` SHA-256 provenance hashing, Phase-0 0.5 s `CALB` deconvolution, and sub-0.02-sample 4-regime Kaiser-sinc alignment (`CleanLinear`, `PolarityInverted`, `DispersiveAllPass`, `NonlinearEnvelopeFallback`, [`capture_and_alignment.md`](../../docs/specs/training/capture_and_alignment.md)).
- **Constructive Strip-Highway Booster, Stage-A `{T, P, Q}` Seeding, Circuit-Union `AFARS` & Mode-Matched Certification ([`src/solver.rs`](src/solver.rs)):**
  - Orchestrates data-driven Stage-A `{T, P, Q}` physics probing (`PooledBusQ` ZOH/staircase, `PooledBusP` sub-octave & quadrature carrier LFO, `TransportQuad` chorus/echo/FDN), sub-5 ms 2,048-bin ERB Vector Fitting + Wiener–Hammerstein `H_post` / `H_BLA` modal splitting + 524,288-pt GCC-PHAT delay dictionary, SIMO Circuit-Union board estimation (`Theta_board`) + `R_s^2`-weighted SVD `w_ro_head[0..8]` seeding, Constructive Wire-Snapped `[1, 2, 4, 8]` Strip Booster + Block-Triangular `uplo='U'` `STAT`, Multi-Stem / `MODE_A_SWEEP` 2-batch ray-homotopy `P = 0` solver + sub-10 ms closed-form `AFARS` assembly with sub-1.5 us cubic-Bernstein convex-box BIBO projection, `DNPR` 256 B seqlock telemetry (`modal_poles_q8[16]`), mode-matched `RenderMode::Live` (`HB31_LIVE` + `DECIM47_LIVE`, `PDC = 20/20/3`) / `RenderMode::Master` (`DECIM63_MASTER`, `PDC = 38/32/3`) certification with `REQ-5.5` sub-0.06 dB passband parity, sub-0.1 ms `.dnam-prev` synthesis, and live-carrier Tardos + `SO(4)`/`SO(8)` buyer watermarking ([`webgpu_and_varpro_solver.md`](../../docs/specs/training/webgpu_and_varpro_solver.md)).
- **8-Domain `UATT` Perceptual Certification, Non-Blocking Advisory, Resampler & `DNWB` White-Box Distillation ([`src/metrics.rs`](src/metrics.rs), [`src/resampler.rs`](src/resampler.rs), [`src/whitebox.rs`](src/whitebox.rs)):**
  - Evaluates the unified 8-Domain `UATT` suite on the shared Paired Real-FFT and Minimum-Phase 36-band `ERBlet` Tight Frame with coherence-gated `UattScore`, `check_uatt_adjacent_monotone`, `R = 3` repeatability baselines, and non-blocking `FidelityAdvisoryReport` (`ADR-0027`), plus zero-phase Kaiser-sinc 8..192 kHz $\leftrightarrow$ 48 kHz resampling and 64 B `DNWB` (`FaustRunner`, `SpiceRunner`) pipe execution ([`ADR-0018`](../../docs/adr/0018-signal-chain-fixtures-crate-and-whitebox-distillation.md)).

---

## Package Structure

```text
packages/capture/
├── Cargo.toml                  # dnam-capture pure library manifest (zero CLI / OS audio)
├── moon.yml                    # Rust quality, test, coverage (>= 95%), qualify & bench tasks
├── src/
│   ├── lib.rs                  # Crate root (#![forbid(unsafe_code)]), Gram hash & fp16 helpers
│   ├── align.rs                # 5-bit-depth WAV PCM codec, <f4 SHA-256 & sub-sample alignment
│   ├── align/                  # CALB deconvolution, 4-regime Kaiser-sinc align & null/thermal/pad gates
│   ├── stimulus.rs             # AdaptiveStimulusController (<1.5ms/96ms frame) & capsule sealing
│   ├── stimulus/               # FFT, A1..A6 waveforms, safeguards, laws, physics_probe, pipeline, null_test, batch
│   ├── targets.rs              # DistillationTarget, CaptureBitDepth & stem batch types
│   ├── resampler.rs            # Zero-phase Kaiser-sinc 8..192 kHz <-> 48 kHz resampler
│   ├── audit.rs                # 3-Phase Control-Space Audit, AFARS Bernstein BIBO & 54-D NW-PANAMA helpers
│   ├── proj.rs                 # .dnam-proj (DNPJ v5.0) constants, uplo='U' & fp16 helpers
│   ├── proj/                   # schema, directory, capsules (CALB/INPC/STMC/STAT/GRAS), bundle & vault
│   ├── metrics.rs              # 8-Domain UATT certification, repeatability & advisory exports
│   ├── whitebox.rs             # 64B DnwbHeader64BWire binary request/response wire framing
│   ├── whitebox/               # SpiceRunner, FaustRunner, DNWB pipe IPC & DnwbWorkerSession
│   ├── solver.rs               # Four-stage solver orchestration, STAT/GRAS persistence & progress telemetry
│   └── solver/                 # stage_a_probe, stage_b_backbone, stage_c_knobs, stage_d_audit, progress, stages
├── tests/
│   ├── proj_suite.rs                # .dnam-proj v5.0 Range, STAT/GRAS vault & PQC AUTH/DAU2 security suites
│   ├── stimulus_and_align_suite.rs  # Stimulus, alignment, bit-depth & spec suites
│   ├── solver_suite.rs              # VarPro oracles, LFO plumbing, topologies & audit suites
│   └── qualification_suite.rs       # Unified 1-capture L1-L6 harness, VM oracle, 3 shards & 4 wgpu parity gates
└── benches/
    └── bench_capture.rs        # Criterion STAT/GRAS vault, compact_to_capsules & export_runtime_dnam benches
```

---

## Quickstart

```bash
# Run all capture quality gates (format-check, clippy, typecheck, build, test)
moon check capture

# Enforce >= 95% line coverage
moon run capture:coverage

# Run LPT-sharded SONA v5.0 L1-L6 qualification & CPU <-> wgpu parity suite
moon run capture:qualify
```
