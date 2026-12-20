---
id: spec.train.resume
title: "Capture Vault Editing, Capsule Persistence & Cloud Sync Protocol"
status: canonical
version: "5.0.0"
domain: training
rule_prefixes:
  - "r[train.resume."
  - "r[train.cache."
  - "r[train.cloud."
requirements:
  - REQ-3.1
  - REQ-3.2
  - REQ-3.3
  - REQ-4.3
  - REQ-5.3
adrs:
  - ADR-0020
  - ADR-0022
  - ADR-0026
  - ADR-0030
---

# Capture Vault Editing, Capsule Persistence & Cloud Sync Protocol

This specification defines non-destructive v5.0 `.dnam-proj` (`DNPJ`) Capture Vault stem editing (adding, removing, replacing, and toggling enablement of capture stems) and Two-Path compositional re-solving.

It specifies < 0.2 ms Block-Triangular `STAT` readout updates, < 2 ms Path 1 Vault edits over 7,104 B `"GRAS"` pullback sufficiency capsules, raw-audio-free Path 2 GPU or CPU re-pooling, 2.0–2.5 s fp32 `INPC`/`STMC` capsule persistence, and HTTP Range cloud synchronization. These mechanisms satisfy [REQ-3.1–REQ-3.3, REQ-4.3, REQ-5.3](../../requirements/system_goals_and_requirements.md), [sona_architecture.md](../architecture/sona_architecture.md), [ADR-0020](../../adr/0020-modular-monorepo-and-dnam-proj-container.md), [ADR-0022](../../adr/0022-sona-state-space-operator-and-webgpu-architecture.md), [ADR-0026](../../adr/0026-core-only-multirate-offline-and-crossbar-latency-invariance.md), and [ADR-0030](../../adr/0030-sona-v5-seven-atom-interleaved-architecture.md).

---

## 1. Single-Project Capture Vault Editing & Compositional Re-Solve

```mermaid
flowchart TD
    Edit["Vault Mutation on v5.0 .dnam-proj:<br/>Add / Remove / Replace / Enable-Disable Stem"] --> Gate{"Did StarCenter (s = 0) or<br/>Pass 1/2 SONA Core Change?"}
    Gate -- "No (Non-Reference Knob/Switch Edit)" --> Fast["Path 1 (< 2 ms AFARS Assembly, < 0.2 ms STAT):<br/>Freeze Shared Board Theta_board & Block-Triangular STAT<br/>Re-Assemble Arena 0 AFARS via 7,104 B GRAS + 54-D NW-PANAMA"]
    Gate -- "Yes (Shared Board Invalidated or Basis Drift)" --> Full["Path 2 (Raw-Audio-Free Full Re-Pool):<br/>Replay SPCM or 2.0-2.5s fp32 Capsules<br/>Re-Run Circuit-Union + Parallel P=0 Solves + AFARS via WebGPU / Worker Pool"]
    Fast --> Audit["Recompute < 1.5 us Bernstein Convex-Box BIBO<br/>+ Emit v5.0 .dnam-bin inside WGHT ([STAB-ZERO-DC])"]
    Full --> Audit
```

### 1.1 Factored-Kronecker Sufficient-Statistic Reassembly

#### Closed-Form Multi-Tier Kronecker Reassembly

`r[train.resume.kronecker-reassembly]`

Singleton Block-Triangular `STAT` (`chunk_id = 0`) stores the cached `StarCenter` (`s = 0`) `uplo = 'U'` Gram and cross-correlation statistics $(\mathbf{G}_0, \mathbf{C}_0)$ determining static base readout `W_ro_head` in < 0.2 ms ([project_container_format.md §2](../containers/project_container_format.md#2-capture-capsules--compositional-sufficient-statistics)).

Non-center stems retain compact fp32 `STMC` capsules paired with a 7,104 B (111 × 64 B) `"GRAS"` pullback sufficiency capsule storing `(u_norm, switch_opts, target_ids[128], theta_hat_delta[128], z_head_hat/prec, hess_diag[128], pullback_b_factors[8][128])`.

Closed-form pullback-metric reassembly refits the unified 11,968 B Arena 0 AFARS table (switch rows, Möbius 1D splines with Fritsch–Carlson slope bounds, vanishing-boundary 2D/3D cliques, and dense `z_head[0..8]`) and runs under-1.5 µs Bernstein BIBO in under 2 ms without touching WAV audio.

Because all four tiers nest inside one fixed 30, 58, 114, and 226-column Block-Triangular `STAT` layout (<= 256) and `target_ids[0..128]` is monotonically sorted by `owner_tier` via `tier_target_end[4]`, editing stems updates Lite through Ultra in one pass without resizing (`REQ-3.1`, `REQ-5.3`).

#### Stationary Control-Setting Stem Records

`r[train.resume.constant-factor-records]`

Stationary stems at fixed coordinates $(\mathbf{u}_s, \boldsymbol{\sigma}_s)$ retain 2.0–2.5 s fp32 `STMC` capsules (`spectral_summary_4096` and `band_psd_summary_88`) and their 7,104 B `"GRAS"` pullback sufficiency capsules, without storing full per-stem Gram arrays in `.dnam-proj`.

They re-combine algebraically in host binary64 `uplo = 'U'` pullback-metric spline and clique solves whenever observed knots or switch strata expand inside the unified 11,968 B Arena 0 AFARS table.

#### Time-Varying Trajectory & Transition Stems

`r[train.resume.time-varying-records]`

Dynamic sweep, commutator, and sustain-hold transition stems evaluate warm-state causal trajectories at the 3 kHz control stride over 2.0–2.5 s fp32 `INPC`/`STMC` capsules (`>= 32,768`-frame macro-windows preserved for `#3` EnvOT/TF-Sinkhorn) and `R <= 36` packed 16-byte trajectory window records (`ref[container.proj.stmc-capsule]`) without retaining raw WAV files. Sustain-hold transitions update micro-ramped `op_t_freeze_mix` and `freeze_ortho_mix` AFARS targets alongside time-varying operator trajectories.

### 1.2 Two-Path Vault Editing & Dependency Digests

#### Two-Path Compositional Vault Execution

`r[train.resume.two-tier-execution]`

Vault mutations execute through either an incremental host fast-path or a full capsule re-pool depending on whether the upstream basis remains valid:

| Execution Path | Trigger Condition | Execution Scope & Guarantees |
| :--- | :--- | :--- |
| Path 1 — Incremental Fast-Path (< 2 ms `GRAS`, < 0.2 ms `STAT`) | Shared board `board_digest` and `extracted_physics` remain valid across stem addition, removal, replacement, or enablement changes (including corners added from 54-D `NW-PANAMA` prescriptions) | Freezes shared board `Theta_board` (`[L -> M -> D -> S] × 4 + [L_4 -> M_4 -> L_5]` 28-feature strips and unified 1× `T`) and `[30..226]` Block-Triangular `STAT` (0-ULP invariance, REQ-4.2); re-assembles the 11,968 B Arena 0 `AFARS` table (switch rows, Möbius 1D splines, 2D/3D cliques, dense `z_head[0..8]`), 40 B `"TSYN"`, and `lfo_skew_fp16` in host binary64 from 7,104 B `"GRAS"` pullback capsules while holding static `W_ro` untouched; runs < 1.5 µs Bernstein convex-box BIBO and updates `WGHT` |
| Path 2 — Full Re-Pool (Zero Raw Audio) | Shared board is invalidated or a new capture alters the upstream physics union | Re-runs Stage 1 SIMO Multi-Port Circuit-Union board synthesis, Stage 2 parallel 2-pass star-ray `P = 0` solves, Stage 3 < 10 ms closed-form `AFARS` assembly, and mode-matched `Live 2×` / `Master 4×` progressive cached strip boosting over embedded `SPCM` stems or compacted 2.5 s (120,000-frame, 2.0–2.5 s contract) 4-regime `INPC` + enabled `STMC` capsules (< 20 MB, REQ-3.3) via 4,096 B `L+M` / 2,064 B `D+S` WebGPU or deterministic per-setting WASM Worker Pool without external WAVs, emitting updated `STAT`, 7,104 B `"GRAS"`, 54-D `NW-PANAMA` prescriptions, and `WGHT` |

#### Cryptographic Provenance & Dependency Invalidation

`r[train.resume.dependency-digests]`

Every registered stem entry binds dry/wet PCM SHA-256 digests, sample rate, bit depth, sub-sample lag, converter gain, and the `DNAM-GRAM-INPUT-V3` SHA-256 fingerprint (`ref[container.proj.jcs-manifest]`, REQ-3.2). Statistics reuse is permitted if and only if upstream basis parameters, filter versions, and dependency digests match identically; any mismatch triggers capsule replay rather than combining stale statistics.

#### Unchanged-Stem Non-Regression Guarantee

`r[train.resume.old-stem-nonregression]`

Expanding a `.dnam-proj` vault with additional knob settings or discrete switch positions (with StarCenter anchored at Mode-0) preserves StarCenter to 0 ULP under Path 1 and maintains previously captured stem UATT fidelity within tier certification tolerances without tone drift (REQ-3.1).

### 1.3 Bounded Windowed & 2-D Streamed Statistics Refresh

`r[train.resume.windowed-refresh]`

When target weighting (ERBlet tone or repeatability tolerances) or upstream coefficients change during full re-pooling or raw `SPCM` replay, the 2-D `RESIDENT_BATCHED` / `STREAMED` planner (`ref[train.pipeline.webgpu-scans-and-ozaki]`) tiles execution across <= 128 MiB GPU storage bindings.

Desktop worker memory stays at <= 1.5 GiB inside the 1–2 GiB WebGPU worker ceiling, <= 512 MiB for WASM/portable CPU SIMD fallback, and within a configurable 4–8 GiB raw host ceiling (REQ-4.3), verifying the replayed `DNAM-GRAM-INPUT-V3` digest before committing updated `STAT` and `WGHT` chunks.

---

## 2. Compact Capsule Vault Persistence

`r[train.cache.proj-vault]`

All reusable calibration (`CALB`), 2.0–2.5 s binary32 condensed 4-regime excitation (`INPC`), and per-stem response (`STMC`) capsules reside inside a single < 20 MB v5.0 `.dnam-proj` vault (`ref[container.proj.lifecycle-states]`, REQ-3.3), while active uncompacted StarCenter captures may temporarily retain full 8.0–12.0 s `SPCM` audio ahead of < 1 ms compaction.

The same DNPJ vault retains Block-Triangular STAT trajectories, 7,104 B `"GRAS"` pullback sufficiency capsules, runtime WGHT weights, and deterministic 54-D NW-PANAMA corner prescriptions (N_int >= 2 LOOCV) inside `audit_report.prescriptions`, packing the compiled Layer-0 `.dnam-bin` payload cleanly inside WGHT (`dbin_offset`, `cext_len == 0`, `crc_dbin_prefix`).

Compacted projects preserve non-destructive stem addition, removal, replacement, and toggle editing across interactive 54-D NW-PANAMA corner captures alongside < 0.2 ms runtime `.dnam` export or `.dnam-bin` slicing, stripping training-only chunks (CALB, INPC, STMC, STAT, GRAS) from exported models (`ref[container.proj.wght-and-export]`, `ref[container.dnam.vm-binary]`).

---

## 3. Cloud Object-Storage Sync & Remote Job Protocol

`r[train.cloud.job-protocol]`

Because v5.0 `.dnam-proj` front-loads its little-endian 64 B Preamble, `64 B * N` Chunk Directory (carrying per-chunk SHA-256 and CRC-32C digests), and RFC 8785 JCS Manifest at byte 0 (`ref[container.proj.preamble-and-directory]`), cloud services (Cloudflare Workers, Durable Objects, R2, and TiDB) operate directly on content-addressed chunks without unpacking multi-file archives.

To inspect a remote project, clients and edge workers issue a single HTTP Range request (`bytes=0-65535`) to read project metadata, control schemas, `audit_report`, and the complete 64-byte Chunk Directory Entry SHA-256 table in one round-trip.

When syncing a vault edit or dispatching heavy `DNWB` white-box simulation distillation jobs to remote workers, peers transfer only chunks whose `sha256` digest is absent remotely (`STMC`, `STAT`, `GRAS`, `WGHT`, `AUTH`) via HTTP Range or multipart object puts. Commit reassembles a verified 64 B-aligned v5.0 `.dnam-proj` container.
