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

It specifies < 0.2 ms Block-Triangular `STAT` readout updates, < 2 ms 0-ULP reversible Path 1 Vault edits over origin-centered packed multi-record `W_s × 7,104 B` `"GRAS"` pullback sufficiency capsules, raw-audio-free Path 2 GPU or CPU re-pooling, adaptive 2.0–2.5 s fp32 `INPC`/`STMC` capsule persistence, and HTTP Range cloud synchronization. These mechanisms satisfy [REQ-3.1–REQ-3.3, REQ-4.3, REQ-5.3](../../requirements/system_goals_and_requirements.md), [sona_architecture.md](../architecture/sona_architecture.md), [ADR-0020](../../adr/0020-modular-monorepo-and-dnam-proj-container.md), [ADR-0022](../../adr/0022-sona-state-space-operator-and-webgpu-architecture.md), [ADR-0026](../../adr/0026-core-only-multirate-offline-and-crossbar-latency-invariance.md), and [ADR-0030](../../adr/0030-sona-v5-seven-atom-interleaved-architecture.md).

---

## 1. Single-Project Capture Vault Editing & Compositional Re-Solve

```mermaid
flowchart TD
    Edit["Vault Mutation on v5.0 .dnam-proj:<br/>Add / Remove / Replace / Enable-Disable Stem"] --> Gate{"Did Reference Pivot w* or<br/>Shared Board Theta_base Change?"}
    Gate -- "No (Non-Pivot Stem Toggle / Edit)" --> Fast["Path 1 (< 2 ms Helmert ANOVA, < 0.2 ms STAT):<br/>Freeze Theta_base & Block-Triangular STAT<br/>0-ULP Reversible Re-Solve via W_s x 7,104 B GRAS + < 1.5 ms PAFA"]
    Gate -- "Yes (Shared Board Invalidated or Basis Drift)" --> Full["Path 2 (Raw-Audio-Free Full Re-Pool):<br/>Replay SPCM or 2.0-2.5s fp32 Capsules<br/>Re-Run w* Circuit-Union + MST Homotopy + Helmert ANOVA via WebGPU / Worker Pool"]
    Fast --> Audit["Recompute < 1.5 us Bernstein Convex-Box BIBO<br/>+ Emit v5.0 .dnam-bin inside WGHT ([STAB-ZERO-DC])"]
    Full --> Audit
```

### 1.1 Factored-Kronecker Sufficient-Statistic Reassembly

#### Closed-Form Multi-Tier Kronecker Reassembly

`r[train.resume.kronecker-reassembly]`

Singleton Block-Triangular `STAT` (`chunk_id = 0`) stores the cached active `ReferencePivot` $w^\star$ (`STMC_FLAG_REFERENCE_PIVOT`) `uplo = 'U'` Gram and cross-correlation statistics $(\mathbf{G}_0, \mathbf{C}_0)$ determining static base readout in < 0.2 ms ([project_container_format.md §2](../containers/project_container_format.md#2-capture-capsules--compositional-sufficient-statistics)).

Active control stems retain compact fp32 `STMC` capsules paired with a 64 B-aligned multi-record packed `W_s × 7,104 B` `"GRAS"` chunk (`W_s = 1` stationary, `W_s = 5` merged knots per 9-knot symmetric V-fold sweep) storing origin-centered `(u_norm, switch_opts, target_ids[128], theta_hat_delta[128], z_head_hat/prec, hess_diag[128], pullback_b_factors[8][128])` relative to post-shift `Theta_base` (`board_digest = digest(Theta_base)`).

Path 1 reassembly freezes `Theta_base` (`base_w_ro_lr`, `dyn_gate_base_fp16`, and `w_ro_head[1..7]`) and `STAT` at 0 ULP, solves Helmert sum-to-zero Joint Sparse Functional-ANOVA directly anchored at `c_0 = 0` in the frozen `Theta_base` frame (zero origin re-shifting), and certifies under-1.5 µs Bernstein BIBO in under 2 ms without touching WAV audio, guaranteeing 0-ULP reversibility across repeated Studio stem toggles.

Because all four tiers nest inside one fixed 30, 58, 114, and 226-column Block-Triangular `STAT` layout (<= 256) and `target_ids[0..128]` is monotonically sorted by `owner_tier` via `tier_target_end[4]`, editing stems updates Lite through Ultra in one pass without resizing (`REQ-3.1`, `REQ-5.3`).

#### Stationary Control-Setting Stem Records

`r[train.resume.constant-factor-records]`

Stationary stems at fixed coordinates $(\mathbf{u}_s, \boldsymbol{\sigma}_s)$ retain adaptive 2.0–2.5 s fp32 `STMC` capsules (`spectral_summary_4096` and `band_psd_summary_88`) and a single 7,104 B (`W_s = 1`) origin-centered `"GRAS"` pullback sufficiency record, without storing full per-stem Gram arrays in `.dnam-proj`.

They re-combine algebraically in host binary64 `uplo = 'U'` Helmert-gauge Joint Sparse Functional-ANOVA solves whenever observed knots or switch strata change inside the unified 11,968 B Arena 0 AFARS table.

#### Time-Varying Trajectory & Transition Stems

`r[train.resume.time-varying-records]`

Antithetic 9-knot symmetric V-fold `MODE_A_SWEEP`, commutator, and sustain-hold transition stems evaluate warm-state causal trajectories at the 3 kHz control stride over adaptive 2.0–2.5 s fp32 `INPC`/`STMC` capsules (`>= 32,768`-frame macro-windows preserved for `#3` EnvOT/TF-Sinkhorn) and `R <= 36` packed 16-byte trajectory window records (`ref[container.proj.stmc-capsule]`) without retaining raw WAV files.

Each 9-knot V-fold sweep folds forward and return legs into `W_s = 5` packed 7,104 B (35,520 B) origin-centered `"GRAS"` knot records so Path 1 Studio edits re-solve full 1D splines and coupled cliques in under 2 ms without collapsing sweeps to a single point, while sustain-hold transitions update micro-ramped `op_t_freeze_mix` and `freeze_ortho_mix` AFARS targets.

### 1.2 Two-Path Vault Editing & Dependency Digests

#### Two-Path Compositional Vault Execution

`r[train.resume.two-tier-execution]`

Vault mutations execute through either an incremental host fast-path or a full capsule re-pool depending on whether the upstream basis remains valid:

| Execution Path | Trigger Condition | Execution Scope & Guarantees |
| :--- | :--- | :--- |
| Path 1 — Incremental Fast-Path (< 2 ms `GRAS`, < 0.2 ms `STAT`) | Post-shift `board_digest == digest(Theta_base)` and `extracted_physics` remain valid across stem addition, removal, replacement, or enablement toggles (including `PAFA` active interior probes) | Freezes `Theta_base` (`[L -> M -> D -> S] × 4 + [L_4 -> M_4 -> L_5]` strips, `base_w_ro_lr`, `dyn_gate_base_fp16`, `w_ro_head[1..7]`, unified 1× `T`) and `[30..226]` `ReferencePivot` `STAT` at 0 ULP (REQ-4.2); solves Helmert-gauge Joint Sparse Functional-ANOVA directly anchored at `c_0 = 0` in the frozen `Theta_base` frame (no re-shifting), 40 B `"TSYN"`, and `lfo_skew_fp16` in host binary64 from packed `W_s × 7,104 B` `"GRAS"` records with 0-ULP toggle reversibility; runs < 1.5 µs Bernstein BIBO, updates < 1.5 ms `PAFA` (`uatt_jnd`) prescriptions, and updates `WGHT` |
| Path 2 — Full Re-Pool (Zero Raw Audio) | Shared board is invalidated, `ReferencePivot` `w⋆` is disabled (promoting the next highest-observability enabled stem), or a new capture alters the active `w⋆` physics union | Re-runs Stage 1 `w⋆`-anchored SIMO Circuit-Union board synthesis, Stage 2 dual harmonic-scaling router + MST-rooted Observable `PiSSA` `Subspace-LM` solves over 4-Regime Warm-Carry Multiple-Shooting, Stage 3 < 2 ms Helmert Joint Functional-ANOVA + `z_head` linear-mute origin shift + `DynGateCh` header absorption + 9×9 Woodbury `w_ro_head[1..7]` projection, and mode-matched Live 2× / Master 4× non-collinear progressive cached strip boosting over `SPCM` or adaptive 2.0–2.5 s (96,000–120,000-frame) `INPC`/`STMC` capsules (< 20 MB, REQ-3.3) via WebGPU or WASM Worker Pool without external WAVs, emitting updated `STAT`, origin-centered `W_s × 7,104 B` `"GRAS"`, < 1.5 ms `PAFA` (`uatt_jnd`) prescriptions, and `WGHT` |

#### Cryptographic Provenance & Dependency Invalidation

`r[train.resume.dependency-digests]`

Every registered stem entry binds dry/wet PCM SHA-256 digests, sample rate, bit depth, sub-sample lag, converter gain, and the `DNAM-GRAM-INPUT-V3` SHA-256 fingerprint (`ref[container.proj.jcs-manifest]`, REQ-3.2). Statistics reuse is permitted if and only if upstream basis parameters, filter versions, and dependency digests match identically; any mismatch triggers capsule replay rather than combining stale statistics.

#### Unchanged-Stem Non-Regression Guarantee

`r[train.resume.old-stem-nonregression]`

Expanding or toggling a `.dnam-proj` vault with additional knob settings or switch strata preserves Reference Pivot `STAT` and declared origin $(s_0, \mathbf{u}_0)$ invariance to 0 ULP under Path 1, guarantees 0-ULP bit-exact toggle reversibility over origin-centered `"GRAS"` records, and maintains previously captured stem UATT fidelity within tier certification tolerances without tone drift (REQ-3.1).

### 1.3 Bounded Windowed & 2-D Streamed Statistics Refresh

`r[train.resume.windowed-refresh]`

When target weighting (ERBlet tone or repeatability tolerances) or upstream coefficients change during full re-pooling or raw `SPCM` replay, the 2-D `RESIDENT_BATCHED` / `STREAMED` planner (`ref[train.pipeline.webgpu-scans-and-ozaki]`) tiles execution across <= 128 MiB GPU storage bindings.

Desktop worker memory stays at <= 1.5 GiB inside the 1–2 GiB WebGPU worker ceiling, <= 512 MiB for WASM/portable CPU SIMD fallback, and within a configurable 4–8 GiB raw host ceiling (REQ-4.3), verifying the replayed `DNAM-GRAM-INPUT-V3` digest before committing updated `STAT` and `WGHT` chunks.

---

## 2. Compact Capsule Vault Persistence

`r[train.cache.proj-vault]`

All reusable calibration (`CALB`), adaptive 2.0–2.5 s binary32 condensed 4-regime excitation (`INPC`), and per-stem response (`STMC`) capsules reside inside a single < 20 MB v5.0 `.dnam-proj` vault (`ref[container.proj.lifecycle-states]`, REQ-3.3), while active uncompacted Reference Pivot $w^\star$ captures may temporarily retain full 8.0–12.0 s `SPCM` audio ahead of < 1 ms compaction.

The same DNPJ vault retains Block-Triangular ReferencePivot STAT trajectories, origin-centered packed `W_s × 7,104 B` `"GRAS"` pullback sufficiency capsules, runtime WGHT weights, and deterministic sub-1.5 ms PAFA (`uatt_jnd`) probe prescriptions inside `audit_report.prescriptions`, packing the compiled Layer-0 `.dnam-bin` payload cleanly inside WGHT (`dbin_offset`, `cext_len == 0`, `crc_dbin_prefix`).

Compacted projects preserve non-destructive stem addition, removal, replacement, and toggle editing across interactive `PAFA` probe captures alongside < 0.2 ms runtime `.dnam` export or `.dnam-bin` slicing, stripping training-only chunks (CALB, INPC, STMC, STAT, GRAS) from exported models (`ref[container.proj.wght-and-export]`, `ref[container.dnam.vm-binary]`).

---

## 3. Cloud Object-Storage Sync & Remote Job Protocol

`r[train.cloud.job-protocol]`

Because v5.0 `.dnam-proj` front-loads its little-endian 64 B Preamble, `64 B * N` Chunk Directory (carrying per-chunk SHA-256 and CRC-32C digests), and RFC 8785 JCS Manifest at byte 0 (`ref[container.proj.preamble-and-directory]`), cloud services (Cloudflare Workers, Durable Objects, R2, and TiDB) operate directly on content-addressed chunks without unpacking multi-file archives.

To inspect a remote project, clients and edge workers issue a single HTTP Range request (`bytes=0-65535`) to read project metadata, control schemas, `audit_report`, and the complete 64-byte Chunk Directory Entry SHA-256 table in one round-trip.

When syncing a vault edit or dispatching heavy `DNWB` white-box simulation distillation jobs to remote workers, peers transfer only chunks whose `sha256` digest is absent remotely (`STMC`, `STAT`, `GRAS`, `WGHT`, `AUTH`) via HTTP Range or multipart object puts. Commit reassembles a verified 64 B-aligned v5.0 `.dnam-proj` container.
