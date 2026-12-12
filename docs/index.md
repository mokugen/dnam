# Dynamic Neural Audio Modeler (DNAM) — Specification Manual

Welcome to the canonical Single-Source-of-Truth (SSOT) specification manual for **Dynamic Neural Audio Modeler (DNAM)**.

The manual is organized into **three distinct engineering layers (`requirements/`, `specs/`, `adr/`)** plus canonical authoring templates (`templates/`):
- **Requirements (`docs/requirements/`):** Implementation-agnostic system goals and functional requirements (`REQ-1.1`–`REQ-8.8`, **"the what"**).
- **Normative Specifications (`docs/specs/`):** Concrete architectural, mathematical, DSP, training, container, security, and repository quality contracts (**"the how"**), with every normative rule carrying a unique Rust Reference-style `r[<domain>.<subdomain>.<rule>]` identifier so implementation code (`ref[...]`) and tests (`verify[...]`) can cite every specification.
- **Architectural Decision Records (`docs/adr/`):** Atomic MADR decision records (`NNNN-kebab-case.md`) documenting design rationales, counterexamples, and rejected R&D alternatives (**"the why"**).

Before authoring or editing any document in `docs/`, read the [**Specification Authoring & Documentation Guide (`docs/CONTRIBUTING.md`)**](CONTRIBUTING.md), the [**Repository, Code & Documentation Quality Specification (`docs/specs/architecture/project_and_documentation_quality.md`)**](specs/architecture/project_and_documentation_quality.md), and use the templates in [`docs/templates/`](templates/spec_template.md).

---

## 1. Specification Architecture & Reading Order

```mermaid
flowchart TD
    subgraph Req ["Layer 1: System Goals & Requirements — The 'What' (docs/requirements/)"]
        G1["REQ-1.1..REQ-8.8: Implementation-Agnostic System Goals & Hardware Budgets<br/>(requirements/system_goals_and_requirements.md)"]
    end

    subgraph SpecsArch ["Layer 2A: Architecture, Perceptual Quality & Repo Quality Specs (docs/specs/architecture/)"]
        G2["r[qual.*]: Psychoacoustic Quality Standard (8-Domain UATT & Min-Phase ERBlet) & 4-Tier Benchmarks<br/>(specs/architecture/psychoacoustic_quality_and_tiers.md)"]
        G3["r[arch.*]: SONA v5.0 Seven-Atom System Architecture, Crossbar & Slimmable Hierarchy<br/>(specs/architecture/sona_architecture.md)"]
        G4["r[repo.*]: Repository Code Boundaries, Modular Decomposition & Docs Quality Spec<br/>(specs/architecture/project_and_documentation_quality.md)"]
        G2 --> G3 --> G4
    end

    subgraph SpecsDSP ["Layer 2B: Real-Time SONA DSP & Control Specs (docs/specs/dsp/)"]
        D1["r[dsp.op-t.*]: Pooled Op-T Transport, Windowing & Schroeder Diffusion (specs/dsp/op_t_transport.md)"]
        D2["r[dsp.op-m.*]: Op-P / Op-M 3-Tap SVF/PHS, Hilbert, T1, T_sparse_ER & L_modal (specs/dsp/op_m_modal_kautz.md)"]
        D3["r[dsp.op-n.*]: Op-N ParaLRU, AlgADAA1, SE-Bus, soft_rect & Pooled Q (specs/dsp/op_n_paralru_and_polyadaa.md)"]
        D4["r[dsp.router/crossbar/core/cabinet/tank.*]: Pure 2x2 VM (D_0, Strips, T_dense/L_modal, Op-T) & Host Patchbay (specs/dsp/router_and_crossbar_topology.md)"]
        D5["r[dsp.ctrl.*]: Unified Arena 0 3 kHz GRA Control & Tempo Bus (specs/dsp/parametric_control_bus.md)"]
    end

    subgraph SpecsTrain ["Layer 2C: Capture, 32-Bit WebGPU + 64-Bit Host VarPro, Vault & Clamps (docs/specs/training/)"]
        T1["r[train.capture.*]: Hardware Capture, Excitation & Alignment (specs/training/capture_and_alignment.md)"]
        T2["r[train.pipeline.*]: Constructive Strip Booster, ERB VF, WebGPU + Host VarPro Solver (specs/training/webgpu_and_varpro_solver.md)"]
        T3["r[train.resume.*]: .dnam-proj v5.0 Vault, Block-Triangular STAT, 81-D GRAS & Cloud Sync (specs/training/iterative_resume_and_caching.md)"]
        T4["r[train.audit.*]: Non-Stop O(P+M) Convex-Hull Control Audit & 54-D NW-PANAMA (specs/training/control_space_audit.md)"]
        T1 --> T2 --> T3 --> T4
    end

    subgraph SpecsCont ["Layer 2D: v5.0 Containers, Security & SDK Specs (docs/specs/containers/, security/, sdks/)"]
        C1["r[container.dnam.*]: v5.0 'sona' .dnam & Layer 0 .dnam-bin VM Format (specs/containers/dnam_binary_format.md)"]
        C2["r[container.proj.*]: v5.0 .dnam-proj (DNPJ) Capture Vault Container (specs/containers/project_container_format.md)"]
        S1["r[sec.jcs/sig/drm.*]: Ed25519 Provenance, dbin_prefix & .dnam-seal DRM (specs/security/provenance_and_enclave_drm.md)"]
        S2["r[sec.watermark/anticlone/preview.*]: Watermarking & Storefront (specs/security/watermarking_and_marketplace.md)"]
        K1["r[sdk.rust.*]: 5-Crate Diamond, SonaVm v5.0 & Safe-Rust SDK (specs/sdks/rust_sdk.md)"]
        K2["r[sdk.ts.*]: TypeScript 7 SDK, .dnam-bin/.dnam v5.0 & WebGPU (specs/sdks/typescript_sdk.md)"]
        C1 --> C2 --> S1 --> S2 --> K1 --> K2
    end

    subgraph ADRs ["Layer 3: Architectural Decision Records — The 'Why' (docs/adr/)"]
        A1["ADR-0001..ADR-0030: MADR Design Decisions & Counterexamples (adr/0001..0030-*.md)"]
    end

    G1 --> G2
    G3 --> D1 & D2 & D3 & D4 & D5
    D1 & D2 & D3 & D4 & D5 --> T1
    T4 --> C1
    A1 -.->|"Justifies ('Why')"| G2 & G3 & G4 & SpecsDSP & SpecsTrain & SpecsCont
```

---

## 2. Canonical Specification Directory

### Layer 1 — System Goals & Functional Requirements ("The What", `docs/requirements/`)

| Document | Rule / ID Prefix | Authoritative Scope |
| :--- | :---: | :--- |
| **[`requirements/system_goals_and_requirements.md`](requirements/system_goals_and_requirements.md)** | `REQ-1.1`–`REQ-8.8` | **Implementation-Agnostic System Goals, Hardware Budgets & Security Requirements (41 Formal Requirements):** Universal nonlinear/LTI/state-space/delay, full-rig coverage & universal trainable/data-programmable black-box runtime (`REQ-1.1`–`REQ-1.9`), 8-domain perceptual quality, non-blocking creator advisory, non-stop clamping & 12-subdivision tempo sync (`REQ-2.1`–`REQ-2.5`), progressive single-project capture vault refinement & capsule persistence (`REQ-3.1`–`REQ-3.3`), portable 32-bit WebGPU acceleration, split-precision 64-bit host solver accuracy & desktop browser worker / 2-D streamed memory ceilings (`REQ-4.1`–`REQ-4.3`), single-run slimmable multi-tier training & dynamic tier scaling (`REQ-5.1`–`REQ-5.6`), embedded real-time budgets & loop constraints (`REQ-6.1`–`REQ-6.3`), unclipped 32-bit float I/O & 1→1 / 2→1 / 1→2 / 2→2 topologies (`REQ-7.1`–`REQ-7.4`), and provenance, hardware DRM, watermarking & marketplace security (`REQ-8.1`–`REQ-8.8`). |

### Layer 2A — System Architecture & Psychoacoustic Quality Specifications (`docs/specs/architecture/`)

| Specification | Rule Prefix | Authoritative Scope |
| :--- | :---: | :--- |
| **[`specs/architecture/psychoacoustic_quality_and_tiers.md`](specs/architecture/psychoacoustic_quality_and_tiers.md)** | `r[qual.*]` | **Psychoacoustic Quality Standard (8-Domain UATT & Min-Phase ERBlet) & 4-Tier Benchmarks:** Shared Paired Real-FFT (`L + jR`) + Minimum-Phase 36-band ERBlet Tight Frame (`2.44e-14` Parseval, -72..-77 dB pre-ringing), `R = 3` +1.0 dB repeatability baseline (nominal + quiet -24..-36 dBFS probes), 8 orthogonal perceptual domains (incl. 5-View `Skew_amp`/`Skew_slope` & Diagonal Bispectrum), strictly non-blocking creator advisory (`TierFidelityProfile`), standalone-oracle-backed internal CI `min_certified_tier` stratification, and Lite / Full / Pro / Ultra qualification floors (`ref[qual.tiers.floors-not-stopping-criteria]`, never stopping criteria). |
| **[`specs/architecture/sona_architecture.md`](specs/architecture/sona_architecture.md)** | `r[arch.*]` | **Modular SONA v5.0 Seven-Atom System Architecture, Crossbar Signal Flow & Slimmable Hierarchy:** Pure 2×2 VM boundary at `f_{s,vm} == f_{s,host}` with Core-Only 2-mode HB-FIR (`Live` 2× 31-tap `HB31_LIVE` PDC 16/16/2 / `Master` 4× 63/23-tap PDC 38/32/2), causal `tau_eff >= 42.0` crossbar, `D_0` sensing, pooled `Node 0/1/2` `{T, P, Q}`, `[1, 2, 4, 8]` seven-atom `[L -> M -> D -> S] × 4 + L_4` strips, `T_dense` + `L_modal` (`[8, 16, 24, 32]` biquads) + cascaded `T_sparse_ER`, `LinearReadout` (`W_ro_head`, `ro_pole_48k`), unified Arena 0 `D = 16` `ControlBus` GRA, outer Host-Shell Patchbay via VM latency, and 3,904 B Lite hot L1D (61 CL, 16× = 61.0 KiB <= 64 KiB) (`ref[arch.tiers.maximize-quality-within-budget]`). |
| **[`specs/architecture/project_and_documentation_quality.md`](specs/architecture/project_and_documentation_quality.md)** | `r[repo.*]` | **Repository, Code & Documentation Quality Specification:** Language-agnostic strict static type safety and acyclic module import boundaries, hierarchical modular decomposition and 4-tier test separation (`ref[repo.code.modular-decomposition-and-tests]`), compile-time constant evaluation and algebraic/layout assertions (`ref[repo.code.constant-eval-and-derivations]`), universal black-box engine/solver purity (`ref[repo.code.universal-black-box]`), single-root AGENTS.md budget, one-way clean-room separation, `r[...]` / `ref[...]` traceability, and GitHub CommonMark + MathJax / Mermaid rendering contracts. |

### Layer 2B — Real-Time SONA DSP & Control Subsystems (`docs/specs/dsp/`)

| Specification | Rule Prefix | Authoritative Scope |
| :--- | :---: | :--- |
| **[`specs/dsp/op_t_transport.md`](specs/dsp/op_t_transport.md)** | `r[dsp.op-t.*]` | **Pooled Op-T Transport & Elastic Buffer Kernel:** 64-frame Quad 0 inline ring and 64-byte-aligned cold delay histories up to 5.0 s / 240,000 samples @ 48 kHz and 2^20 (1,048,576 frames) cap (branchless bitwise power-of-two masking), per-lane 48 kHz `lfo_lane_src_packed` binding, stateless Catmull-Rom delay reader (τ ≥ 5.0 crossbar/transport / τ ≥ 4 standalone), unified `sigma_knee` cubic limiter, continuous 4-lane crossfading, centered Hermite-Hann pitch windowing (±64 Hz), continuous passive `freeze_mix` + `freeze_ortho_mix` + host `WE` write lock, weight-driven `||M_fb||_2 <= 1` fused SO(4) scattering + `M_series` + 44.1..384 kHz Schroeder diffusers, and bipolar `g_loop` in [-0.9990, +0.9990]. |
| **[`specs/dsp/op_m_modal_kautz.md`](specs/dsp/op_m_modal_kautz.md)** | `r[dsp.op-m.*]` | **Op-P / Op-M Modal, 3-Tap TPT-SVF, `T_sparse_ER` & `L_modal` Kernel:** Passive 2×2 3-tap folded ZDF TPT-SVF & Stage 0 Pred-Corr PHS (‖A_tpt‖₂ ≤ 1, analytical g = tan(π f_c / f_s) bilinear ZOH), 4-lane signed Q0.32 quadrature phasors (`[-0.49 f_s, +0.49 f_s]`), precomputable input-only Op-P (6-section H1 Hilbert lattice + 2-stage cancellation-free `rsqrt_pos_nr3` T1 rotor), All-Pass-Chained `L_modal` biquad bank (`[8, 16, 24, 32]` biquads) + cascaded `T_sparse_ER` (8/16/24/32 taps), and Quad-LFO skewed `Q0.192` + `D_0` Op-M control estimator. |
| **[`specs/dsp/op_n_paralru_and_polyadaa.md`](specs/dsp/op_n_paralru_and_polyadaa.md)** | `r[dsp.op-n.*]` | **Op-N `D_c` / `S_c`, 1D ParaLRU, `AlgADAA1(4096, NR3)`, `SE-Bus`, `soft_rect`, GLU & Pooled `Q`:** Seven-atom `[L -> M -> D -> S] × 4 + L_4` strips (`[1, 2, 4, 8]`), Selective-Duhem 1D scalar ParaLRU with audio-rate stereo link, `g_pre(v²)` + `AlgADAA1(4096, NR3)` + post-ADAA `SE-Bus`, analytical Zero-DC equilibrium, C² `soft_rect` wavefolder (explicit u16 `rect_sign_mask`), bounded GLU, pooled `Q` front-end quantizer/ZOH, and Op-N control estimator. |
| **[`specs/dsp/router_and_crossbar_topology.md`](specs/dsp/router_and_crossbar_topology.md)** | `r[dsp.router.*]`, `r[dsp.crossbar.*]`, `r[dsp.core.*]`, `r[dsp.cabinet.*]`, `r[dsp.tank.*]`, `r[dsp.head.*]`, `r[dsp.zoh.*]` | **Pure 2×2 VM Boundary, `D_0` Sensing & Host-Shell 8-Port Patchbay:** Unconditional `f_{s,vm} == f_{s,host}` perimeter (`D_0` Log-Knee VCA + ParaLRU sensing, causal `tau_eff >= 42.0` crossbar, pooled `Q`), 2-mode core HB-FIR (`HB31_LIVE` Live 2× PDC 16/16/2 / Master 4× 63/23-tap PDC 38/32/2), outer Host-Shell 8-Port Patchbay (`WDW` `s_cab` partition), `[1, 2, 4, 8]` seven-atom strips, `T_dense` (<= 384 kHz) + `T_sparse_ER` + `L_modal`, `LinearReadout` `W_ro_head` + `ro_pole_48k`, symmetric `Op-T` with `||M_fb||_2 <= 1`, and analytical bilinear ZOH. |
| **[`specs/dsp/parametric_control_bus.md`](specs/dsp/parametric_control_bus.md)** | `r[dsp.ctrl.*]`, `r[dsp.tempo.*]` | **Unified Arena 0 3 kHz `GRA` Parametric & Autonomous Control Bus:** Unified Arena 0 `ControlBus` v5 (`D = H = M = 16, R = 8`, cubic Lobatto `deg <= 3`, `GRA_MAX_XI = 64`, 81 targets padded to 84 SIMD floats, zero `"CEXT"`), Quad-LFO Bank (4 `Q0.192` oscillators, 256-entry Log-`u8` inertia LUT, linear-Hz 0 Hz Brake + octave bit, causal LFO-FM, per-stage `z_stage[0..16]`, 81-row `dyn_to_out`), retained half-precision `W_ro_head` inside Arena 0 (`REQ-5.6`, `REQ-8.5`), exact-integer accumulation, `O(P+M)` global convex-hull BIBO clamping (< 5 µs), 4-frame micro-ramping (K_ctrl = 16 at 44.1/48 kHz), and polyrhythmic 20–400 BPM tempo sync with bare `.dnam-bin` `subdivision_override` (`REQ-2.5`). |

### Layer 2C — Hardware Capture, 32-Bit WebGPU + 64-Bit Host VarPro Solver, Vault & Clamping (`docs/specs/training/`)

| Specification | Rule Prefix | Authoritative Scope |
| :--- | :---: | :--- |
| **[`specs/training/capture_and_alignment.md`](specs/training/capture_and_alignment.md)** | `r[train.capture.*]` | **Hardware Capture, 4-Regime Excitation, Hybrid Alignment & Physics Seeding:** Capture-first calibration and pad staging, Star + commutator schedule with null homing and data-driven sustain-hold lowering, Two-Tier Schoukens–Pintelon 4-regime excitation (>= 32,768-fr macro-windows, global RMS norm for `SSM-LFO`) + closed-loop 96 ms disjoint-comb safeguards + `DNWB`, causal onset alignment guard (aware of `HB31_LIVE` PDC 16/16/2 and Master 38/32/2), zero-pretraining seeding (`GCC-PHAT`, `54-D NW-PANAMA`, `SSM-LFO`, blind OOD), and T0..T4 pyramid mapping. |
| **[`specs/training/webgpu_and_varpro_solver.md`](specs/training/webgpu_and_varpro_solver.md)** | `r[train.pipeline.*]`, `r[train.gram.*]` | **SONA v5.0 Constructive Strip Booster, ERB VF, 32-Bit WebGPU + Host VarPro Solver:** Four-pillar constructive wire-snapped `[1, 2, 4, 8]` strip booster, < 5 ms ERB Vector Fitting (`[T_dense, L_modal, T_sparse_ER]`), Zone/ERB VarPro (`W_ro * Phi` pre-downsample contraction), 4,096 B `L+M` / 2,064 B `D+S` WebGPU SRAM scans + deterministic multi-core / async WASM Worker Pool (`REQ-4.3`), Block-Triangular `uplo='U'` `STAT`, end-to-end `GRA(u)` co-training + 81-D `GRAS` + 54-D `NW-PANAMA`, and T0..T4 pyramid. |
| **[`specs/training/iterative_resume_and_caching.md`](specs/training/iterative_resume_and_caching.md)** | `r[train.resume.*]`, `r[train.cache.*]`, `r[train.cloud.*]` | **`.dnam-proj` v5.0 Capture Vault Editing, Capsule Persistence & Cloud Sync:** Non-destructive stem editing plus iterative 54-D `NW-PANAMA` corner capture, < 0.2 ms Block-Triangular `STAT` and < 10 ms 81-D `GRAS` zero-WAV Path 1 edits vs raw-audio-free Path 2 capsule re-pool, SHA-256 digests, condensed 2.5 s 4-regime capsules (< 20 MB), and HTTP Range sync. |
| **[`specs/training/control_space_audit.md`](specs/training/control_space_audit.md)** | `r[train.audit.*]` | **Non-Stop O(P+M) Convex-Hull Control-Space Audit, Clamping & 54-D `NW-PANAMA` Corner Recommender:** 0-ULP StarCenter pre-flight, barrier, and export audits over unified Arena 0 `D = 16` `ControlBus` v5 `GRA` (81 target rows, `deg <= 3`, `GRA_MAX_XI = 64`), paired with deterministic 54-D `NW-PANAMA` (N_int >= 2 LOOCV) corner prescriptions and 18-archetype audit coverage. |

### Layer 2D — v5.0 Binary Containers, Security & SDK Specifications (`docs/specs/containers/`, `docs/specs/security/` & `docs/specs/sdks/`)

| Specification | Rule Prefix | Authoritative Scope |
| :--- | :---: | :--- |
| **[`specs/containers/dnam_binary_format.md`](specs/containers/dnam_binary_format.md)** | `r[container.dnam.*]` | **3-Layer Binary Stack — v5.0 `.dnam-bin` (`DNBN`/`DBRM`/`TSYN`/`GRA`) & `.dnam` (`"sona"`) Hybrid Containers:** 64-byte-aligned Layer 0 `.dnam-bin` (`version_major = 5, version_minor = 0`, `cext_offset == 0, cext_len == 0`) embedded verbatim as `dbin_prefix` inside Layer 1 `.dnam`, `[1, 2, 4, 8]` seven-atom strips (strictly additive, zero prefix override blocks), 3,904 B Lite hot L1D (61 CL), `HB31_LIVE` (`PDC = 16/16/2` Live, `38/32/2` Master), `T_dense` + `L_modal` + cascaded `T_sparse_ER`, unified Arena 0 `D = 16` `GRA` (81 targets / 84 SIMD), `tau_eff >= 42.0` crossbar taps, split `W_ro_head`, explicit u16 `rect_sign_mask`, retained `fp16` (`REQ-8.5`), and bare `.dnam-bin` `subdivision_override`. |
| **[`specs/containers/project_container_format.md`](specs/containers/project_container_format.md)** | `r[container.proj.*]` | **`.dnam-proj` v5.0 (`DNPJ`) Project & Capture Vault Container:** Front-loaded 64-byte preamble (`version_major = 5`) + SHA-256 chunk directory + RFC 8785 JCS manifest (`audit_report.prescriptions` carrying 54-D `NW-PANAMA` corners), CALB v5, active 8–12 s `SPCM`, compacted condensed 2.5 s 4-regime INPC/STMC capsules, Block-Triangular `STAT` `uplo='U'`, 81-D `GRAS` Gauss-Newton summary chunk, `DNPR` `modal_poles_q8[16]`, < 0.2 ms WGHT `.dnam` + `.dnam-bin` export, and AUTH provenance. |
| **[`specs/security/provenance_and_enclave_drm.md`](specs/security/provenance_and_enclave_drm.md)** | `r[sec.taxonomy.*]`, `r[sec.jcs.*]`, `r[sec.policy.*]`, `r[sec.sig.*]`, `r[sec.drm.*]` | **Cryptographic Provenance (Ed25519), `OemDeviceCertificate` Attestation & Canonical AEAD `.dnam-seal` (`DNSL`) DRM:** Preset-safe RFC 8785 JCS `immutable_header_sha256` (v5.0 `"5.0.0"`), `DAU1` authentication binding verbatim `.dnam-bin` `dbin_prefix`, `DCRC` 32..36 `crc_dbin_prefix` integrity (Region 4 = 0 B), creator-signed `DistributionPolicy`, 2-certificate Ed25519 delegation chain, RFC 9180 HPKE (0x0020/0x0001/0x0003) + ChaCha20-Poly1305 AEAD `.dnam-seal` (`DNSL` v5 & `DNPL` v5 payload carrying `dbin_prefix`), DAW host `.dnam-prev` containment, and 3 Protection Profiles. |
| **[`specs/security/watermarking_and_marketplace.md`](specs/security/watermarking_and_marketplace.md)** | `r[sec.watermark.*]`, `r[sec.anticlone.*]`, `r[sec.preview.*]`, `r[sec.edge.*]` | **Forensic Traitor Tracing, Anti-Cloning Gate & Marketplace Cloud Infrastructure:** Live-carrier Tardos watermarking on `f32` `W_ro`/`T_dense`/`L_modal` and `fp16` `W_ro_head`/`GRA` (`>= 2 * fp16_ulp`, `REQ-8.5`), 0-ULP signed-permutation strip gauges and continuous `SO(4)`/`SO(8)` buyer gauges on `z_head`/`z_stage` (`<= -110 dB` null), 224-D / 15*M_tier structural fingerprinting, < 0.1 ms stage-fused `.dnam-prev` auditioning, and edge fulfillment. |
| **[`specs/sdks/rust_sdk.md`](specs/sdks/rust_sdk.md)** | `r[sdk.rust.*]` | **5-Crate Diamond (`dnam-kernels`, `dnam-vm`, `dnam-engine`, `dnam-train`, `dnam-capture`), `#![no_std]` VM & Safe-Rust C-ABI:** Acyclic 5-crate diamond + planned offline `packages/train-warmstart`, `#![forbid(unsafe_code)]`, Rust 2018+ submodule trees & `proptest!`, single-source `KernelVec4` (incl. `1 -> 1` mono fast path)/`GpuVec4`/`StereoVec8` + 6 AOT WGSL shaders (4,096 B `L+M` / 2,064 B `D+S` SRAM), declarative `zerocopy 0.8` v5.0 wire structs (`ControlBusV5Wire`, `GrasChunkWire`), strip-major `process_microchunk_4` (3,904 B Lite hot L1D), `T0..T4` + `realtime_wcet` + disassembly gate, and `sona_gauge.rs`. |
| **[`specs/sdks/typescript_sdk.md`](specs/sdks/typescript_sdk.md)** | `r[sdk.ts.*]` | **TypeScript 7 SDK (`@dnam-project/dnam`), N-API v10 / WASM SIMD128 & Desktop/Worker WebGPU:** Zero-barrel concrete subpath imports, `AudioParam`-aligned `Parameter` API, camelCase Layer 0 `.dnam-bin` (`inspectDnamBin`, `stripDnamBinToTier`) & v5.0 "sona" codec (`[1, 2, 4, 8]` strips, `latencySamples` 16/16/2 Live & 38/32/2 Master), zero-copy `Float32Array` & `processAsync`, WebAudio `DnamAudioNode`, async off-main-thread WASM Worker Pool + `navigator.gpu` `.wgsl` trainer, and SONA reference kernels. |

### Layer 3 — Architectural Decision Records ("The Why", `docs/adr/`) & Authoring Templates (`docs/templates/`)

| ADR / Template | Status / Type | Scope |
| :--- | :---: | :--- |
| **[`adr/0001-superseded-tri-physics-prototype.md`](adr/0001-superseded-tri-physics-prototype.md)** | Superseded by ADR-0022 | Early three-pillar R&D prototype (Core 1, Core 2, q_8 control bus) and the 5 prototype findings archived prior to TORA/SONA. |
| **[`adr/0002-superseded-tri-operator-recurrent-architecture.md`](adr/0002-superseded-tri-operator-recurrent-architecture.md)** | Superseded by ADR-0022 | Historical TORA 3-operator + 4-stage architecture and grey-box Multi-FX comparison, superseded by SONA v3.0 (ADR-0022). |
| **[`adr/0003-superseded-band-balanced-besr-and-noise-qualification.md`](adr/0003-superseded-band-balanced-besr-and-noise-qualification.md)** | Superseded by ADR-0027 | Historical band-balanced bESR, MR-IIR, 33-band LTAS, and SegESR qualification superseded by 8-Domain UATT and Min-Phase ERBlet (ADR-0027). |
| **[`adr/0004-superseded-division-free-polyadaa-and-c2-wavefolder.md`](adr/0004-superseded-division-free-polyadaa-and-c2-wavefolder.md)** | Superseded by ADR-0022 | Historical 6-step `f64` PolyADAA rail crossing, plus carried-forward C² cubic-envelope wavefolder and fixed-hertz ZOH bitcrusher formulations. |
| **[`adr/0005-contractive-rotor-hilbert-and-t1-tracker.md`](adr/0005-contractive-rotor-hilbert-and-t1-tracker.md)** | Accepted | Op-M quadrant-reduced contractive rotor, skewed Q0.192 LFO phase, H1 ties-to-even interpolation, 2-stage T1 rotor, and Kautz ZOH modal oscillators. |
| **[`adr/0006-model-declared-delays-and-tank-feedback-guard.md`](adr/0006-model-declared-delays-and-tank-feedback-guard.md)** | Accepted | Op-T model-declared delay capacities, Q0.32 delay pointers, centered granular pitch windowing, `TransportQuad` max-tree guard, and continuous `freeze_mix` + host `WE` lock amendment. |
| **[`adr/0007-exact-integer-control-bus-and-tempo-inversion.md`](adr/0007-exact-integer-control-bus-and-tempo-inversion.md)** | Accepted | Why naive conditioning and P ≤ 16 buses fail; CP1 arbitrary-P control projections, 2 Hadamard diagonals, 4-D trust clip, and tempo inversion. |
| **[`adr/0008-superseded-per-stem-kronecker-statistics-and-wide-gram.md`](adr/0008-superseded-per-stem-kronecker-statistics-and-wide-gram.md)** | Superseded by ADR-0022 | Historical v2 256-D STAT + fp16 coreset format; superseded by v3 2.0–2.5 s fp32 capsules (`uplo='U'` Gram & wide-accumulator precision carried forward). |
| **[`adr/0009-jcs-prefix-signing-hpke-and-preview-containment.md`](adr/0009-jcs-prefix-signing-hpke-and-preview-containment.md)** | Accepted | RFC 8785 JCS header digest, DMU1/DME1 mutable suffix, RFC 9180 HPKE low-order key rejection, offline auth, and `.dnam-prev`. |
| **[`adr/0010-rust-reference-spec-rules-and-madr-decisions.md`](adr/0010-rust-reference-spec-rules-and-madr-decisions.md)** | Accepted | Three-layer requirements/specs/adr hierarchy, Rust Reference `r[...]` / `ref[...]` / `verify[...]` rules, MADR conventions, and documentation guardrails. |
| **[`adr/0011-superseded-end-to-end-stage-wiring-and-arena-slice-topology.md`](adr/0011-superseded-end-to-end-stage-wiring-and-arena-slice-topology.md)** | Superseded by ADR-0022 | Historical v2 256-D feature bus slot map and Role A/B slice schema; stage modulation bounds and preset/bypass contracts carried forward. |
| **[`adr/0012-superseded-python-sdk-architecture-and-idiomatic-api.md`](adr/0012-superseded-python-sdk-architecture-and-idiomatic-api.md)** | Superseded by ADR-0018 | Historical `dnam` Python SDK architecture superseded by the pure-Rust + TypeScript monorepo. |
| **[`adr/0013-typescript-sdk-architecture-and-dual-target-runtime.md`](adr/0013-typescript-sdk-architecture-and-dual-target-runtime.md)** | Accepted | Idiomatic `@dnam-project/dnam` TypeScript 7 SDK architecture, dual-target N-API v10 + raw WASM SIMD128 runtime, `AudioParam`-aligned parameters, and camelCase/JCS schema parity. |
| **[`adr/0014-superseded-python-3-15-free-threading-and-stable-abi-abi3t.md`](adr/0014-superseded-python-3-15-free-threading-and-stable-abi-abi3t.md)** | Superseded by ADR-0018 | Historical Python 3.15 (3.15t) and PyO3 abi3t toolchain superseded by the pure-Rust capture crate and TypeScript SDK. |
| **[`adr/0015-realtime-host-concurrency-spsc-and-telemetry-seqlock.md`](adr/0015-realtime-host-concurrency-spsc-and-telemetry-seqlock.md)** | Accepted | `dnam_engine::host` 3-Lane SPSC control ingress (`SpscControlRing`), `AcceptedStateShadow`, wait-free `AtomicU64` `TelemetryCell` seqlock, and safe ping-pong `RealtimeEngineSwap`. |
| **[`adr/0016-codesigned-disjoint-comb-stimulus-and-null-homing-capture.md`](adr/0016-codesigned-disjoint-comb-stimulus-and-null-homing-capture.md)** | Accepted | Closed-loop feedback-adaptive disjoint-comb excitation (Laws 0.A–0.F, Laws 1–3), sub-sample null-homing alignment, Mode A/B control capture with < 0.05 dB null homing, and 1.0 s live null-test auto-patch. |
| **[`adr/0017-superseded-pure-rust-analytical-varpro-solver-and-planar-decoupling.md`](adr/0017-superseded-pure-rust-analytical-varpro-solver-and-planar-decoupling.md)** | Superseded by ADR-0022 | Historical v2 5-pass analytical VarPro + fp16 coreset architecture superseded by SONA 32-bit WebGPU + host-`f64` VarPro (ADR-0022). |
| **[`adr/0018-signal-chain-fixtures-crate-and-whitebox-distillation.md`](adr/0018-signal-chain-fixtures-crate-and-whitebox-distillation.md)** | Accepted | Pure-Rust black-box signal-chain fixtures crate (`dnam-fixtures`: `BlackBoxModel`, `FixtureDeviceMetadata`, Archetypes & Fault Decorators), `dnam_capture` dual-mode `DistillationTarget` / DNWB white-box runners / `8-Domain UATT` metrics, and Python retirement. |
| **[`adr/0019-simd-kernel-architecture-and-realtime-execution-optimizations.md`](adr/0019-simd-kernel-architecture-and-realtime-execution-optimizations.md)** | Accepted | Two-level SIMD trait hierarchy (`SimdVec4` / `MathBackend` + domain traits), single-library multi-ISA dispatch (NEON/SVE2/SME, SSE2/SSE4.2/AVX2, WASM SIMD128), stereo/pre-collapsed DSP kernels, and release disassembly CI gate. |
| **[`adr/0020-modular-monorepo-and-dnam-proj-container.md`](adr/0020-modular-monorepo-and-dnam-proj-container.md)** | Accepted | 13-Package Pure-IO monorepo DAG (5-crate Rust diamond + TypeScript/UI/host packages), 3-layer `.dnam-bin` / `.dnam` / `.dnam-proj` container stack, HTTP Range sync, INPC/STMC capsules, and < 0.2 ms `.dnam` export. |
| **[`adr/0021-superseded-unified-matryoshka-gru-and-direct-register-stages.md`](adr/0021-superseded-unified-matryoshka-gru-and-direct-register-stages.md)** | Superseded by ADR-0022 | Historical TORA v3 Zero-DC Matryoshka GRU and sequential CPU L-BFGS solver, superseded by SONA v3.0 (ADR-0022). |
| **[`adr/0022-sona-state-space-operator-and-webgpu-architecture.md`](adr/0022-sona-state-space-operator-and-webgpu-architecture.md)** | Accepted | SONA v3.0 Top-of-Frame Causal Operator Crossbar, passive 2×2 TPT-SVF, contractive 1D ParaLRU, pure-`f32` PolyADAA1 + `rcp_pos_quad_nr2`, compile-time `const SonaTierSpec` locking, shared `#![no_std]` `packages/kernels/` + offline AOT WGSL + 32-bit WebGPU + host-`f64` VarPro, `process_tick16_const`/`StereoVec8`/`SonaHotSlab`, and clean v3.0 `"sona"` `zerocopy` containers. |
| **[`adr/0023-tiered-serialization-and-ipc-formats.md`](adr/0023-tiered-serialization-and-ipc-formats.md)** | Accepted | Four-tier serialization policy separating fixed `zerocopy 0.8` wire/arena structs, RFC 8785 JCS manifests/presets, `buffa` Protobuf Editions RPCs, and compact `#![no_std]` `postcard` Rust↔Rust ephemeral IPC. |
| **[`adr/0024-superseded-sona-v4-kernel-hb-fir-perimeter-and-control-bus-gra.md`](adr/0024-superseded-sona-v4-kernel-hb-fir-perimeter-and-control-bus-gra.md)** | Superseded by ADR-0030 | Historical SONA v4.0 kernel math, 15-tap HB-FIR, perimeter operators, and `ControlBus` v4 GRA, superseded by SONA v5.0 (ADR-0030). |
| **[`adr/0025-superseded-unified-runtime-and-non-causal-trainer-attention.md`](adr/0025-superseded-unified-runtime-and-non-causal-trainer-attention.md)** | Superseded by ADR-0030 | Historical SONA v4.0 runtime and offline trainer attention (`#1–#7`), superseded by SONA v5.0 (ADR-0030). |
| **[`adr/0026-core-only-multirate-offline-and-crossbar-latency-invariance.md`](adr/0026-core-only-multirate-offline-and-crossbar-latency-invariance.md)** | Accepted | Core-Only 2-mode multirate (`Live` 2× vs `Master` 4× under `f_{s,vm} == f_{s,host}`), latency-invariant crossbar `tau_eff >= 42.0`, and unified host-shell alignment via VM latency (extended by ADR-0030 with `HB31_LIVE` PDC 16/16/2 Live and 38/32/2 Master). |
| **[`adr/0027-min-phase-erblet-uatt-metrics-and-advisory-fidelity.md`](adr/0027-min-phase-erblet-uatt-metrics-and-advisory-fidelity.md)** | Accepted | Shared Paired Real-FFT + Minimum-Phase 36-band ERBlet Tight Frame (`2.44e-14` Parseval, -72..-77 dB pre-ringing), `R = 3` +1.0 dB repeatability baseline (nominal + quiet probes), 8-Domain `UATT` unified loss & internal CI (`5-View` `Skew_amp`/`Skew_slope` + Diagonal Bispectrum + `min_certified_tier` stratification), and strictly non-blocking creator advisory (`TierProfile.fidelity_profile`, plain-English domain callouts). |
| **[`adr/0028-superseded-unified-quad-lfo-control-bus-and-op-t-binding.md`](adr/0028-superseded-unified-quad-lfo-control-bus-and-op-t-binding.md)** | Superseded by ADR-0030 | Historical SONA v4.0 Quad-LFO ControlBus and 5 s Op-T binding, superseded by SONA v5.0 unified Arena 0 `D = 16` ControlBus and pooled Op-T (ADR-0030). |
| **[`adr/0029-superseded-uatt-native-trainer-architecture.md`](adr/0029-superseded-uatt-native-trainer-architecture.md)** | Superseded by ADR-0030 | Historical SONA v4.0 UATT-native two-scale trainer, superseded by the SONA v5.0 constructive wire-snapped strip booster and end-to-end `GRA(u)` trainer (ADR-0030). |
| **[`adr/0030-sona-v5-seven-atom-interleaved-architecture.md`](adr/0030-sona-v5-seven-atom-interleaved-architecture.md)** | Accepted | SONA v5.0 Seven-Atom Interleaved Architecture: homogeneous `[L -> M -> D -> S] × 4 + L_4` strips at `[1, 2, 4, 8]` + pooled `{T, P, Q}`, AP-chained ZDF `TPT-SVF` `L_modal` + cascaded `T_sparse_ER`, 3,904 B Lite hot L1D + `HB31_LIVE` (`PDC = 16/16/2` Live, `38/32/2` Master), unified Arena 0 `D = 16` `ControlBus` (81 targets, `deg ≤ 3`, `GRA_MAX_XI = 64`), continuous-time 44.1..384 kHz wire, live-carrier Tardos + `SO(4)`/`SO(8)` buyer gauge + < 0.1 ms `.dnam-prev`, 4-pillar constructive residual-boosting + end-to-end `GRA(u)` trainer, and coherence-gated JND `UattScore` monotonicity. |
| **[`templates/requirement_template.md`](templates/requirement_template.md)** · **[`spec_template.md`](templates/spec_template.md)** · **[`adr_template.md`](templates/adr_template.md)** | Templates | Canonical authoring templates for `REQ-X.Y` requirements, `r[...]` normative specifications, and MADR `NNNN-*.md` records. |

---

## 3. Monorepo Package & Developer Guides

For package-level module routing, build/test workflows, and public API references, consult the package guides below. Shared `#![no_std]` kernels live in `packages/kernels/`, `tools/sona-shaders/` emits checked-in AOT WGSL compute shaders, and [rust_sdk.md](specs/sdks/rust_sdk.md) defines the 5-crate diamond including `dnam-vm` and `dnam-train`:

| Scope / Package | Discovery Router | Contributing & Architecture Guide | Package API & CLI Reference |
| :--- | :--- | :--- | :--- |
| **Monorepo Root** | [`AGENTS.md`](../AGENTS.md) | [`CONTRIBUTING.md`](../CONTRIBUTING.md) | [`README.md`](../README.md) |
| **Specification Manual (`docs/`)** | [`docs/index.md`](index.md) | [`docs/CONTRIBUTING.md`](CONTRIBUTING.md) | [`requirements/system_goals_and_requirements.md`](requirements/system_goals_and_requirements.md) |
| **Shared DSP Kernels (`packages/kernels/`)** | [`AGENTS.md`](../AGENTS.md) | [`packages/kernels/CONTRIBUTING.md`](../packages/kernels/CONTRIBUTING.md) | [`packages/kernels/README.md`](../packages/kernels/README.md) |
| **Pure 2×2 DSP VM (`packages/vm/`)** | [`AGENTS.md`](../AGENTS.md) | [`packages/vm/CONTRIBUTING.md`](../packages/vm/CONTRIBUTING.md) | [`packages/vm/README.md`](../packages/vm/README.md) |
| **Rust SIMD Engine (`packages/engine/`)** | [`AGENTS.md`](../AGENTS.md) | [`packages/engine/CONTRIBUTING.md`](../packages/engine/CONTRIBUTING.md) | [`packages/engine/README.md`](../packages/engine/README.md) |
| **Training Solver & WebGPU (`packages/train/`)** | [`AGENTS.md`](../AGENTS.md) | [`packages/train/CONTRIBUTING.md`](../packages/train/CONTRIBUTING.md) | [`packages/train/README.md`](../packages/train/README.md) |
| **JS / WebAudio SDK (`packages/js/`)** | [`AGENTS.md`](../AGENTS.md) | [`packages/js/CONTRIBUTING.md`](../packages/js/CONTRIBUTING.md) | [`packages/js/README.md`](../packages/js/README.md) |
| **Design System & Visualizers (`packages/ui/`)** | [`AGENTS.md`](../AGENTS.md) | [`packages/ui/CONTRIBUTING.md`](../packages/ui/CONTRIBUTING.md) | [`packages/ui/README.md`](../packages/ui/README.md) |
| **Desktop Studio (`packages/studio/`)** | [`AGENTS.md`](../AGENTS.md) | [`packages/studio/CONTRIBUTING.md`](../packages/studio/CONTRIBUTING.md) | [`packages/studio/README.md`](../packages/studio/README.md) |
| **Capture, Solver & `.dnam-proj` (`packages/capture/`)** | [`AGENTS.md`](../AGENTS.md) | [`packages/capture/CONTRIBUTING.md`](../packages/capture/CONTRIBUTING.md) | [`packages/capture/README.md`](../packages/capture/README.md) |
| **Black-Box Audio Fixtures (`packages/fixtures/`)** | [`AGENTS.md`](../AGENTS.md) | [`packages/fixtures/CONTRIBUTING.md`](../packages/fixtures/CONTRIBUTING.md) | [`packages/fixtures/README.md`](../packages/fixtures/README.md) |
| **Project Guardrails (`tests/`)** | [`AGENTS.md`](../AGENTS.md) | [`docs/CONTRIBUTING.md`](CONTRIBUTING.md) | [`tests/docs_registry_guardrails.test.ts`](../tests/docs_registry_guardrails.test.ts) |
