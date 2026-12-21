---
id: spec.sdks.rust
title: "Rust Implementation, 5-Crate Diamond, Deterministic dnam-vm, Shared no_std Kernels & C-ABI Specification"
status: canonical
version: "5.0.0"
domain: sdks
rule_prefixes:
  - "r[sdk.rust."
requirements:
  - REQ-1.6
  - REQ-1.9
  - REQ-4.1
  - REQ-4.2
  - REQ-4.3
  - REQ-5.1
  - REQ-5.2
  - REQ-5.3
  - REQ-5.4
  - REQ-5.5
  - REQ-5.6
  - REQ-6.1
  - REQ-6.2
  - REQ-6.3
  - REQ-7.1
  - REQ-7.2
  - REQ-8.5
  - REQ-8.8
adrs:
  - ADR-0010
  - ADR-0015
  - ADR-0018
  - ADR-0019
  - ADR-0020
  - ADR-0022
  - ADR-0026
  - ADR-0027
  - ADR-0030
  - ADR-0031
---

# Rust Implementation, 5-Crate Diamond, Deterministic `dnam-vm`, Shared `no_std` Kernels & C-ABI Specification

This specification defines the normative Rust implementation contracts for **Dynamic Neural Audio Modeler (DNAM)** across the 5-crate workspace diamond (`dnam-kernels`, `dnam-vm`, `dnam-engine`, `dnam-train`, and `dnam-capture`), offline AOT shader generation (`tools/sona-shaders/`), and the planned offline warm-start companion crate (`packages/train-warmstart`, decoupled from the 5-crate core).

It concretizes the implementation-agnostic [SONA architecture](../architecture/sona_architecture.md), [repository quality rules](../architecture/project_and_documentation_quality.md), and container formats under [system requirements](../../requirements/system_goals_and_requirements.md) (REQ-1.6, REQ-1.9, REQ-4.1–REQ-4.3, REQ-5.1–REQ-5.6, REQ-6.1–REQ-6.3, REQ-7.1, REQ-7.2, REQ-8.5, REQ-8.8) and [ADR-0015](../../adr/0015-realtime-host-concurrency-spsc-and-telemetry-seqlock.md), [ADR-0018..0020](../../adr/0020-modular-monorepo-and-dnam-proj-container.md), [ADR-0022](../../adr/0022-sona-state-space-operator-and-webgpu-architecture.md), [ADR-0026](../../adr/0026-core-only-multirate-offline-and-crossbar-latency-invariance.md), [ADR-0027](../../adr/0027-min-phase-erblet-uatt-metrics-and-advisory-fidelity.md), [ADR-0030](../../adr/0030-sona-v5-seven-atom-interleaved-architecture.md), and [ADR-0031](../../adr/0031-suite-agile-post-quantum-container-security.md).

---

## 1. 5-Crate Diamond DAG, `#![no_std]` / `!alloc` & Safe-Rust Boundaries

`r[sdk.rust.safe-rust-and-boundaries]`

Workspace Rust crates enforce a strict acyclic 5-crate diamond where `dnam-kernels` feeds `dnam-vm`, which splits into sibling `dnam-engine` and `dnam-train`, which rejoin in `dnam-capture`. The planned offline `packages/train-warmstart` crate operates strictly above the offline trainer boundary with zero edges into core runtime crates.

Pure-Rust `dnam-kernels`, `dnam-fixtures`, `dnam-capture`, and `dnam-studio` enforce `#![forbid(unsafe_code)]` across every library and binary target.

```mermaid
flowchart LR
    Kernels["packages/kernels (dnam-kernels)<br/>#![no_std] #![forbid(unsafe_code)] 0 external deps"] --> VM["packages/vm (dnam-vm v5.0)<br/>#![no_std] (!alloc option), deps: kernels + zerocopy"]
    Kernels --> Shaders["tools/sona-shaders/<br/>Offline AOT cargo-gpu -> checked-in .wgsl (4,096 B L+M / <= 3,136 B Quasi-ELK D+S)"]
    Kernels --> Train["packages/train (dnam-train)<br/>f64 TrainerMathBackend + wgpu + Strip Booster + .dnam-bin emitter"]
    VM --> Engine["packages/engine (dnam-engine)<br/>Shell, SPSC Host, DRM, Tardos, .dnam-prev Guard"]
    VM --> Train
    Shaders -->|".wgsl"| Train
    Engine --> Capture["packages/capture (dnam-capture)<br/>#![forbid(unsafe_code)] Pure I/O Vault & Recipes"]
    Train --> Capture
    Fixtures["packages/fixtures (dnam-fixtures)<br/>#![forbid(unsafe_code)] BlackBoxModel"] -. "dev-dependencies only" .-> Capture
    Engine --> Studio["packages/studio (dnam-studio)<br/>#![forbid(unsafe_code)]"]
    Capture --> Studio
```

The VM crate (`dnam-vm`) compiles cleanly as `#![no_std]` with optional std and alloc feature gates, depending strictly on `dnam-kernels` and `zerocopy`. Under `--no-default-features`, `dnam-vm` drops all heap imports by borrowing caller-owned storage:

| Borrowed `#![no_std]` / `!alloc` Surface | Stack / Caller-Owned Representation in `dnam-vm` |
| :--- | :--- |
| **Unified 1× `Op-T` Reflections & Delay Tails** | `ColdBuf<'a, T>` on continuous-lag 1× `T` reflection history rings (16/32/48/64 taps), `TransportExtStorage::Borrowed*`, and `&'a mut [f32]` `PartitionedSchroederBank` |
| **Unified Arena 0 `ControlBus` v5 `AFARS` & Rules** | Inlined `ControlBusAfarsV5Wire` (11,968 B == 187 × 64 B, magic `"AFV5"`, `AfarsHeader128BWire`, `target_ids: [U16; 128]` sorted by `owner_tier`, 9 `AfarsSwitchRowWire`, 20 `AfarsSpline1DHeaderWire` + 128 `AfarsSpline1DTermWire`, 4 `AfarsCliqueHeaderWire` + 32 `AfarsCliqueTermWire`, 80 `AfarsDynTermWire`, fixed-offset 3,408 B `SO(8)`-closed dense `z_head[0..8]` block + 16 B `_pad_64`, plus 40 B `"TSYN"` `subdivision_override` rows) inside `SonaColdTail<'a>` plus `ControlBusBacking<'a>` over caller-owned descriptor slices |
| **Arena Slab Backing** | `ArenaStorage::Borrowed` slice bindings paired with fixed 64 B-aligned strip-major active-hot slabs (`SonaLiteHotPrefixV5` = 4,160 B == 65 CL <= 4,608 B; `SONA_V5_HOT_L1D_BYTES` = 4,160 / 6,784 / 12,032 / 21,504 B) |

The `dnam-vm` crate enforces zero JSON parsing, zero cryptography, and zero 64-bit trainer math, operating strictly as a pure 2-in / 2-out v5.0 DSP register machine at `f_{s,vm} == f_{s,host}` via `SonaVm::set_render_mode` and `SonaVm::latency_samples` (with 4-lane `KernelVec4` mono fast path on `1 -> 1` containers).

It evaluates CoreOversampler (Live 2× `HB31_LIVE` + `DECIM47_LIVE` PDC 20/20/3; Master 4× `HB63+23` + `DECIM63_MASTER` PDC 38/32/3; 352.8..384 kHz 1× `SHARP3`), D_0 sensing, pre/post PooledBusQ, [1, 2, 4, 8] seven-atom `[L -> M -> D -> S] × 4 + [L_4 -> M_4 -> L_5]` 28-feature strips with causal $(u_{\mathrm{in}}, s_{\mathrm{core}, <t}, v_T)$ Strip-Highway ingress, `W_ro_head`, unified 1× pooled Op-T ([16, 32, 48, 64] continuous-lag damped reflections, [1, 2, 3, 4] quads with $\tau \ge 4$ tier-causal $v_T$ returns, and [0, 8, 12, 16] Schroeder FDN stages), and unified Arena 0 `ControlBusAfarsV5Wire` (AFARS).

`SonaVm::open_dnam_bin` opens bare `.dnam-bin` (`"DNBN"`, `version_major = 5, version_minor = 0`) images in under 50 ns via zero-copy `zerocopy` borrows and exposes bare `.dnam-bin` `subdivision_override` for TSYN tempo sync without requiring Layer-1 `.dnam` metadata.

The dnam-engine crate wraps SonaVm over `extract_dnam_bin(bytes)` as the outer `HostShellPatchbay` (Mono, Stereo, DualAmp, 4CM, and DirectDry WDW outside the pure 2×2 VM, S_router, `ReturnAligner` + `ParallelAlignLine` driven by `vm.latency_samples()` at 1× host rate, post-VM `ms_width`, and `render_offline_bounce` parity).

It also provides the v5.0 .dnam / .dnam-seal / .dnam-prev shell, SPSC host, `sona_gauge.rs` watermarker (REQ-8.5), and C-ABI boundary, enforcing `#![forbid(unsafe_code)]` across its suite-agile PQC `CryptoProvider`.

That provider wires the pure-Rust RustCrypto suite (`ml-kem`, `ml-dsa`, `slh-dsa`, `p384`, `sha3`, `sha2`, and `chacha20poly1305`) under no_std + alloc + zeroize, staying wasm32-clean with zero C/OpenSSL FFI and zero 256-bit ECC crates.

It forbids dependencies on `dnam-train`, `dnam-capture`, `dnam-fixtures`, or trainer math backends, exposing zero clean-path crossovers, host freeze methods, or string heuristics.

`dnam-train` sits as an independent sibling to `dnam-engine`, depending on dnam-kernels, dnam-vm, and optional `wgpu`. It owns `TrainerMathBackend`, persistent desktop `GpuTrainArena` pooling (<= 1.5 GiB WebGPU ceiling, <= 128 MiB storage binding, deterministic multi-core / async WASM Worker Pool; REQ-4.3), checked-in `.wgsl` forward/adjoint runners (4,096 B L+M / <= 3,136 B 2-step `Quasi-ELK` D+S), and v5.0 `.dnam-bin` emission without depending on dnam-engine or dnam-fixtures.

Training solves execute the four-stage deterministic Circuit-Union + AFARS pipeline with 8-site offline attention: `ReferencePivot` SIMO Circuit-Union synthesis (principal-phasor BLA, octave LFO / multi-cluster delay wake, `G_0`-whitened `PiSSA-DoRA` `w_ro_head[0..8]`, Multi-RHS VarPro `M_0..M_4` co-training), dual harmonic-scaling routing, anisotropic MST warm-starts, Envelope-Theorem `L-BFGS` persistence, and Observable Rank-r `PiSSA` `Subspace-LM` over Stratified 4-Regime Warm-Carry Multiple-Shooting horizons.

Assembly runs sub-2 ms Helmert-gauge Joint Functional-ANOVA AFARS fitting (packed 7,104 B `AfarsGrasCapsuleWire` `"GRAS"`), mode-matched Live 2× / Master 4× non-collinear progressive Strip-Highway boosting with 9×9 Woodbury `w_ro_head[1..7]` and Block-Triangular STAT (`uplo = 'U'`), sub-1.5 ms PAFA (`uatt_jnd`) probe acquisition, and under-1.5 µs `#![no_std]` `!alloc` Bernstein convex-box BIBO clamping.

Sibling `dnam-capture` executes solely over pure in-memory audio and container buffers without Python, PyTorch, CUDA, clap, cpal, or external linear-algebra dependencies (`REQ-1.6`, `REQ-1.9`, [ADR-0020](../../adr/0020-modular-monorepo-and-dnam-proj-container.md)), passing full-coreset `Pass1ProbeResult` physics once across passes without duplicate probing.

Ground-truth fixtures (`dnam-fixtures`) remain confined to `[dev-dependencies]` and never appear in `dnam-kernels`, `dnam-vm`, `dnam-engine`, `dnam-train`, or non-test capture sources (`ref[repo.code.universal-black-box]`).

`dnam-vm`, `dnam-engine`, and `dnam-train` set `#![deny(unsafe_code)]` at crate root while pinning `#![forbid(unsafe_code)]` across `.dnam-bin` `zerocopy` parsing, `SonaVm`, containers, operators, graph, host concurrency, provenance, and schemas:

| Permitted `#[allow(unsafe_code)]` Scope | Normative Boundary & Proof Requirement |
| :--- | :--- |
| **`f32` SIMD Intrinsics (`dnam-vm::math`)** | Bounded 32-bit hardware intrinsics (`aarch64`, `x86_64`, `wasm32`) implementing `SimdVec4`, `StereoVec8`, and `MathBackend` with `target_os = "linux"` gated `mrs` and safe `!std` fallbacks. |
| **Hardware FP CSR (`dnam-vm::types`)** | `FtzDazGuard` inline assembly saving and restoring `FPCR` on `aarch64` or `MXCSR` on `x86_64` at audio block entry and exit. |
| **`f64` Trainer SIMD (`dnam-train::math`)** | Bounded 64-bit vector intrinsics implementing `TrainerMathBackend` (`aarch64` NEON/SVE2/SME, `x86_64` AVX2+FMA, `wasm32` f64) isolated out of `dnam-vm` and `dnam-engine`. |
| **HW SHA-256 & C-ABI (`dnam-engine`)** | `dnam_engine::provenance::sha256_hw` SHA intrinsics plus `#[unsafe(no_mangle)] extern "C"` entrypoints in `dnam_engine::ffi` with null, length, and aliasing checks plus `// SAFETY:` proofs. |

---

## 2. Hierarchical Rust Layout, `const_eval` & Property Testing

`r[sdk.rust.modular-layout-and-proptest]`

All Rust crates follow the Rust 2018+ nested module tree (`src/<module>.rs` to `src/<module>/<sub_aspect>.rs` to `src/<module>/<sub_aspect>/<leaf>.rs`) with zero `mod.rs` files anywhere under `packages/` (`ref[repo.code.modular-decomposition-and-tests]`). Every `.rs` source and test file stays strictly below 900 lines, targeting 250–650 lines per cohesive submodule.

Compile-time constant evaluators (`pub const fn`) live in `dnam_kernels::simd::const_eval` and `dnam_vm::math::const_eval`. Derived trigonometric poles, IEEE-754 seeds, `DECIM47_LIVE`/`DECIM63_MASTER`/sharpener filter tables, Tardos carrier offsets (`core::mem::offset_of!`), and 64 B wire offsets are verified with `const _: () = assert!(...)` assertions (`ref[repo.code.constant-eval-and-derivations]`).

Leaf unit tests and `proptest!` suites live inside inline `#[cfg(test)] mod tests { ... }` blocks at the bottom of each production module, with zero production code following test blocks inside `packages/kernels/src/` and `packages/vm/src/`.

Standalone unit-test files, external test module declarations inside crate sources, and grab-bag `*_coverage.rs` integration files are prohibited. Shared helper utilities belong strictly in `test_support.rs`, `test_utils.rs`, or `testing.rs`.

---

## 3. Single-Source `#![no_std]` Shared Kernels & Checked-In AOT WGSL Pipeline

`r[sdk.rust.shared-nostd-kernels]`

All shared 32-bit SONA v5.0 operator math lives in `dnam-kernels` under `packages/kernels/` with `#![no_std]`, `#![forbid(unsafe_code)]`, and zero external crate dependencies (REQ-4.1, REQ-4.2, [ADR-0022](../../adr/0022-sona-state-space-operator-and-webgpu-architecture.md), [ADR-0030](../../adr/0030-sona-v5-seven-atom-interleaved-architecture.md)). Non-test kernel code forbids 64-bit floats (`f64`) and 64/128-bit integer scalar types outside host-only non-SPIR-V items.

| Shared `dnam-kernels` Module | Normative 32-Bit Primitives & Traits | Target Compilation & Parity |
| :--- | :--- | :--- |
| **SIMD, Constants & Codecs (`simd`)** | `KernelVec4` (including `1 -> 1` mono fast path), `GpuVec4`, `StereoVec8`, `const_eval` (`SonaTierSpec`, `LITE_SPEC`..`ULTRA_SPEC` for `[1, 2, 4, 8]` strips), `CoreOversampler` (`HB31_LIVE` + `DECIM47_LIVE`, `HB63+23` + `DECIM63_MASTER`, 3-tap sharpener) helpers, software `fp16` codecs, and subnormal flushing | Identical LLVM CPU vector and `spirv-unknown-naga-wgsl` lowering; zero `f64`/`u64` runtime ops |
| **SONA Core & Scans (`sona_core`)** | `D_0` dynamic atom (bidirectional 0-FDIV `UnifiedLogKneeVca` `[-5.0, +4.0]` octaves), seven-atom `[L -> M -> D -> S] × 4 + [L_4 -> M_4 -> L_5]` 28-feature strip kernels (ZDF `TPT-SVF` `L_0..L_5`, contractive 4×4 `M_0..M_4`, branchless C² asymmetric `ParaLRU` `D_0..D_3`, `C^2` `soft_rect`, demagnetized Stop/Play-ADAA1 hysteresis + `AlgADAA1(4096, NR3)` + `C^2` wavefolder `S_0..S_3`, explicit `u16` `rect_sign_mask`, chunk `lin_mix == 1.0` bypass via `quad_lin_bypass_mask`), pre/post `PooledBusQ`, and `KernelVec4::rcp_pos_quad_nr2` | Exact 0-ULP same-FMA-class CPU `ParaLRU` forward parity; <= 1.5 ULP/step FMA vs non-FMA CPU/WGSL parity |
| **Transport & Peripherals (`modal_and_transport`)** | Unified 1× continuous-lag `T` damped reflections (`SONA_V5_T_REFLECTION_TAPS = [16, 32, 48, 64]`, tau >= 1 host frame), `PhasorQ32Bank4`, pooled 1× `Op-T` quads (`SONA_V5_T_MOD_QUADS = [1, 2, 3, 4]`, tau >= 4 host frames on tier-causal `v_T -> Strip` returns, `||M_fb||_2 <= 1`, bipolar `g_loop` in `[-0.9990, +0.9990]`, `M_series`, ±64 Hz, continuous `freeze_mix` + `freeze_ortho_mix`, unified `sigma_knee` <= 4.0 / `V_ceil = 4.0`), stereo 6-pair `HilbertH1StereoKernel`, `T1DcBlockerStereo`, and 2-stage `rsqrt_pos_nr3` `T1SubHarmonicKernel` | Shared CPU and GPU physics evaluation (<= 1e-4 * max(1.0, peak) on 256-wide linear scans; 0-ULP `process_microchunk_4` parity) |
| **Ozaki Integer Slices (`ozaki_i32`)** | `pow2_ceil_fp32`, `round_ties_even_f32`, `slice_f32_mantissa_i8x3`, `accum_ozaki_chunk_i32`, and host `reconstruct_ozaki_dot_f64` | Exact 0-ULP 32-bit `i32` Ozaki contraction parity across WebGPU drivers (REQ-4.2) |

Under the Shared no_std Kernels and Checked-In AOT WGSL pipeline, `tools/sona-shaders/` compiles `dnam-kernels` offline via `cargo-gpu` targeting `spirv-unknown-naga-wgsl` (4,096 B L+M and <= 3,136 B 2-step `Quasi-ELK` D+S SRAM) and checks in validated `.wgsl` artifacts for `dnam-train`.

The AOT WGSL shader suite defines seven compute kernels across 1, 2, 4, or 8 strips (30, 58, 114, or 226 Block-Triangular `uplo = 'U'` STAT columns <= 256): `strip_lm_fwd_256` and `strip_lm_adj_256` (4,096 B SRAM, single-encoder 262,144-subsample hierarchical Blelloch scans), alongside `strip_ds_fwd_256` and `strip_ds_adj_256` (<= 3,136 B SRAM, sequential 2-step `Quasi-ELK` over asymmetric ParaLRU and `Play-ADAA1` + Gauss–Legendre AlgADAA1 pullback).

Completing the seven-kernel suite, `readout_downsample_256` (2,560 B SRAM) performs 28-feature pre-downsample contraction and `DECIM47_LIVE` / `DECIM63_MASTER` decimation, `ozaki_gram_rhs_i32` (4,096 B SRAM) accumulates integer-sliced Gram matrices, and `inner_opt_step` (2,560 B SRAM) steps diagonal L-SSBroyden or AdamW updates.

Workgroup SRAM (`var<workgroup>`) is capped at <= 4,096 B per entrypoint (3.75× below the 15,360 B `REQ-4.2` ceiling inside 16,384 B adapters, <= 8 storage bindings), with `LM_PARAMS_VEC4_STRIDE = 20`, `DS_PARAMS_VEC4_STRIDE = 20`, `DS_CKPT_VEC4_STRIDE = 12`, and `READOUT_PARAMS_VEC4_STRIDE = 16`.

Persistent `GpuTrainArena` pooling runs 16,384-frame streamed 2× time-blocks via double-buffered `exit_adj_boundary` (<= 128 MiB binding, <= 1.5 GiB inside 1–2 GiB desktop WebGPU ceiling, <= 512 MiB WASM CPU fallback; REQ-4.3). It pairs this streaming pool with `inner_opt_step` (`m <= 32`) and 2D split-64 Ozaki reductions (<= 1.2 MiB Ultra readback, 0 KB shader bloat in `dnam.wasm`).

---

## 4. Tiered Serialization & Declarative `zerocopy` Wire / Arena Structs

`r[sdk.rust.zerocopy-wire-structs]`

DNAM partitions persistence, canonical manifests, cross-language RPCs, and internal Rust IPC across four normative serialization mechanisms ([ADR-0023](../../adr/0023-tiered-serialization-and-ipc-formats.md), [ADR-0022](../../adr/0022-sona-state-space-operator-and-webgpu-architecture.md)):

| Use Case in DNAM | Canonical Format / Crate | Normative Boundary Scope |
| :--- | :--- | :--- |
| **Fixed binary headers, descriptors, arenas & seqlocks** | **`zerocopy 0.8`** (`FromBytes` / `IntoBytes` + `little_endian::*`) | Fixed-layout v5.0 `.dnam-bin`, `.dnam`, `.dnam-seal`, `.dnam-prev`, `.dnam-proj`, `Arena0..3`, `DNPR` lock-free telemetry packets, `DnwbHeader64BWire` sample frame preambles, and WAV headers (`#![forbid(unsafe_code)]`, `!alloc` compatible). |
| **Container manifests & presets** | **`serde_json` + RFC 8785 JCS** | `.dnam` immutable JSON header (`version_major = 5`), `DMU1`/`DME1` mutable presets and catalog metadata, and `.dnam-proj` RFC 8785 JCS project manifests for deterministic cryptographic hashing. |
| **Binary RPC / APIs** | **`buffa` (Protobuf Editions)** | Schema-evolving binary service RPCs and cross-language structured protocol messages requiring forward/backward field evolution. |
| **Closed, ephemeral `#![no_std]` Rust ↔ Rust IPC** | **`postcard`** (or **`zerocopy 0.8`** on latency/throughput hot paths) | Compact variable-length local control messages exchanged exclusively between coupled Rust endpoints built from the same workspace revision (e.g., `DNWB` white-box subprocess control handshakes); fixed `zerocopy 0.8` wire structs remain permitted whenever `postcard` cannot meet latency or throughput requirements (e.g., lock-free `DNPR` seqlocks, streaming `DnwbHeader64BWire` audio frames, or hot-path IPC buffers). |

Every fixed-size binary preamble, directory, `.dnam-bin` header, tier arena, descriptor, project vault chunk, fixed IPC/seqlock frame header, and audio file header uses declarative `#[repr(C)]` `zerocopy` little-endian structs under `#![forbid(unsafe_code)]` (REQ-8.8, [ADR-0022](../../adr/0022-sona-state-space-operator-and-webgpu-architecture.md), [ADR-0023](../../adr/0023-tiered-serialization-and-ipc-formats.md)). Wire fields must use `zerocopy::byteorder::little_endian` scalar types or fixed `[u8; N]` arrays rather than untyped slices.

Every fixed wire struct derives `FromBytes`, `IntoBytes`, `KnownLayout`, and `Immutable`, adding `Unaligned` wherever cast from arbitrary byte slices. Compile-time `size_of`, `align_of`, and `offset_of!` assertions (including layout_7680 cross-platform ABI verification) verify every struct's exact footprint and alignment.

All parsing and serialization of fixed binary wire structs execute exclusively via safe `zerocopy` operations (`ref_from_bytes`, `read_from_prefix`, `write_to_prefix`, and `as_bytes`). Manual `from_le_bytes` or `to_le_bytes` byte-offset slicing is prohibited across wire, container, and arena modules.

| Container / Protocol Domain | Canonical `zerocopy` v5.0 Wire Structs | Normative Layout Specification |
| :--- | :--- | :--- |
| **Layer 0 `.dnam-bin` (`dnam-vm`)** | `DnamBinHeaderWire` (64 B `[0..64)` `"DNBN"`, `Unaligned`, `version_major = 5, version_minor = 0`, `max_present_tier`, `flags`, `num_controls`, `tsyn_count`, `reference_sample_rate_hz`, `prefix_crc32c`, `arena0_offset`, `tier_end_offsets[4]`, `tier_arena_crc32c[4]`), `DnamBinRuntimeMetaWire` (64 B `[64..128)` `"DBRM"`, `Unaligned`, `shared_controls_{offset,len}`, `tsyn_{offset,len}`, `reserved_ext_offset == 0, reserved_ext_len == 0`, `ext_ring_pow2_frames` `0 \| 7..=20`, `ext_ring_{lines,format}`, `declared_max_delay_48k <= 240_000`, `reserved_ro_f32 == 0.0` at bytes 44..48, `content_hash_prefix: [u8; 8]`), `TempoSyncEntryWire` (40 B, `Unaligned`, `subdivision_override` + `PeriodMs`/`FrequencyHz` + Lobatto anchors) | [dnam_binary_format.md §1](../containers/dnam_binary_format.md#1-hybrid-binary-container-wire-framing---50-ns-zero-json-hardware-fast-path) |
| **Layer 1 `.dnam` & Descriptors** | `DnamPreambleWire` (`version_major = 5`), `DnamDirectoryWire` (`dbin_offset`, `dbin_prefix_bytes`, `shared_binary_length == 0` when `dbin_prefix_bytes > 0`), `Dmu1HeaderWire`, `Dme1HeaderWire`, `DmueFooterWire`, `DcrcAuthRecordWire` (`[32..36)` `crc_dbin_prefix`), `Dau2CreatorPreambleWire`, `Dau2BuyerHeaderWire`, `ControlClampDescriptorWire`, `ConditionalClampRuleWire` | [dnam_binary_format.md §1](../containers/dnam_binary_format.md#1-hybrid-binary-container-wire-framing---50-ns-zero-json-hardware-fast-path) |
| **SONA v5.0 Nested Arenas (0..3)** | `SonaCellDescWire` (16 B), `SonaV5MetaAndPooledPQWire` (512 B: `D_0` Log-Knee VCA + pooled `P` + pre/post `PooledBusQ`), `SonaV5AtomicStripWire` (2,624 B: `[1, 2, 4, 8]` seven-atom `[L -> M -> D -> S] × 4 + [L_4 -> M_4 -> L_5]` strips, 3-source M/S `(u_in, s_core_<t, v_T)` Strip-Highway ingress, 34 B `StripSStageWire` with explicit `u16` `rect_sign_mask`, `f32` `W_ro[28]`, cold `fp16` `W_ro_head[8][2][28]`, 32 B `hyst_rho_fp16`, 32 B `hyst_eta_fp16`, and 4 B `_pad_64`), `TransportReflectionBank16Wire` (256 B = 16 × 16 B `TransportReflectionTapWire`, `[16, 32, 48, 64]` continuous-lag damped 1× `T` reflections, tau >= 1 host frame), `TransportQuadWire` (192 B: unified 1× `Op-T` `[1, 2, 3, 4]` quads, `||M_fb||_2 <= 1`, `delay_samples` `[4.0, 240_000.0]`, tau >= 4 host frames on tier-causal `v_T -> Strip` returns, `>= 5.0` self-FB, `lfo_lane_src_packed`, bipolar `g_loop`, `M_series`, ±64 Hz, `freeze_mix_fp16`, `sigma_knee_fp16 <= 0x4400`), `ControlBusAfarsV5Wire` (11,968 B == 187 × 64 B: `AfarsHeader128BWire` magic `"AFV5"` + `tier_target_end[4]`, `target_ids: [U16; 128]`, 9 `AfarsSwitchRowWire`, 20 `AfarsSpline1DHeaderWire` + 128 `AfarsSpline1DTermWire`, 4 `AfarsCliqueHeaderWire` + 32 `AfarsCliqueTermWire`, 80 `AfarsDynTermWire`, and 3,424 B fixed-offset `SO(8)`-closed dense `z_head[0..8]` block + 16 B `_pad_64`), and `Arena0LiteWire`..`Arena3UltraDeltaWire` (`ARENA_TIER_BYTES` = 15,552 / 18,624 / 24,320 / 35,264 B cumulative; 3,072 / 5,696 / 10,944 B additive deltas, zero prefix override blocks) | [dnam_binary_format.md §2](../containers/dnam_binary_format.md#2-tier-prefix-hardware-loading) |
| **`.dnam-seal` (`DNSL`) DRM** | `DnslPreambleWire` (`version_major = 5`), `DnslDirectoryWire`, `DnplPreambleWire`, `InnerDirectoryWire`, `Dsa2ManifestHeaderWire`, `Dau2CreatorPreambleWire` (`DAI2`), `Dau2BuyerHeaderWire`, `HpkeSlotHeaderWire`, `RecordDirEntryWire` | [provenance_and_enclave_drm.md §3](../security/provenance_and_enclave_drm.md#3-pillar-2-hardware-enclave--oem-drm-oemdevicecertificate-attestation--dnam-seal-dnsl-wrapper) |
| **Layer 2 `.dnam-proj`, `DNWB` & WAV** | `DnamProjPreambleWire` (`version_major = 5`), `ProjChunkDirEntryWire`, `CalbChunkWire`, `InpcCapsuleHeaderWire`, `StmcCapsuleHeaderWire`, `StmcTrajectoryWindowWire`, `AfarsGrasCapsuleWire` (7,104 B == 111 × 64 B `"GRAS"` pullback sufficiency capsule: 192 B header + `target_ids[128]` + `theta_hat_delta[128]` + `z_head_hat/prec` + `hess_diag[128]` + rank-8 `pullback_b_factors[8][128]`), `ProjAuthHeaderWire` (64 B-padded suite-agile `AUTH` header over `"DNPJ-PROJECT-MANIFEST-V5"`), `DnwbHeader64BWire`, `DnprProgressWire` (256 B seqlock telemetry with `modal_poles_q8[16]`), and WAV `RIFF`/`fmt `/`data` headers | [project_container_format.md §1–§3](../containers/project_container_format.md#1-front-loaded-cloud-ready-wire-framing--chunk-directory) |

In `.dnam-bin`, `shared_controls` at `shared_controls_offset` packs `ControlClampDescriptorWire` entries (each carrying up to 3 inline `ConditionalClampRuleWire` slots, failing closed above 3 rules) padded to 64 B.

Bare `TempoSyncEntryWire` entries (with `subdivision_override`) follow `shared_controls` directly ahead of `arena0_offset` (`128 <= shared_controls <= TSYN <= arena0_offset`, `cext_offset == 0, cext_len == 0`), while unified `ControlBusAfarsV5Wire` tables reside entirely inside Arena 0.

Zero-mutation `REQ-5.6` prefix truncation matches `bytes.len() == tier_end_offsets[t]` (`t <= max_present_tier`), checks `prefix_crc32c`, and validates `tier_arena_crc32c[t]` without mutating headers.

---

## 5. Explicit Two-Level SIMD Traits, Strip-Major `SonaVm`, `ControlBus` v5 & Core-Only Multirate Slab

`r[sdk.rust.explicit-simd-and-coverage]`

CPU vector backends implement a two-level trait hierarchy across `dnam-kernels`, `dnam-vm`, `dnam-train`, and `dnam-engine` (REQ-6.1, [ADR-0019](../../adr/0019-simd-kernel-architecture-and-realtime-execution-optimizations.md), [ADR-0030](../../adr/0030-sona-v5-seven-atom-interleaved-architecture.md)).

Level 1 in `dnam-vm` defines 32-bit `SimdVec4`, `StereoVec8`, `MathBackend`, and `Crc32cBackend` with cross-lane `rsqrt_nr2_pair_f32` parity and startup capability probing (`detect_cpu_simd_features`, `warm_simd_feature_caches`).

Sibling `dnam-train` owns the offline 64-bit training traits (`TrainerMathBackend` and `Wide192Accum`), isolated out of runtime crates.

Level 2 domain traits extend those primitives without upward dependencies via `GraphBackend` under `dnam-vm::graph`, plus `EngineBackend` in `dnam-engine`.

All eight ISA implementations compile into one single library per target architecture with lock-free cached runtime dispatch, gating `aarch64` `mrs` probing under `target_os = "linux"`, using `cpuid` plus `XGETBV` on x86_64, and falling back to compile-time `target_feature` on bare-metal `!std` targets.

Wrapper `macro_rules!` SIMD generators and `coverage(off)` attributes are forbidden under the 95% coverage gate, with cross-ISA parity verified across NEON, SVE2/SME (`engine:test-sve2` and `dnam-vm`), and `x86_64` (`engine:test-x86` Rosetta 2 emulation).

| ISA Backend Implementation | Target Architecture & Verification Gate | Dispatch & Register Model |
| :--- | :--- | :--- |
| `NeonBackend`, `ArmSve2Backend`, `ArmSmeBackend` | `aarch64` (`dnam-vm` + `engine:test-sve2`) | NEON 4-lane, SVE2 8-lane `StereoVec8`, SME vector-pair dispatch via `AtomicU8` cache |
| `X86Sse2Backend`, `X86Sse42Backend`, `X86Avx2FmaBackend` | `x86_64` (`dnam-vm` + `engine:test-x86`) | SSE2/SSE4.2 4-lane and AVX2+FMA 256-bit `StereoVec8` via `cpuid` + `XGETBV` cache |
| `WasmSimd128Backend`, `ScalarBackend` | `wasm32` (`simd128`) & portable scalar fallback | Interleaved 4-lane SIMD128 pairs and scalar reference with 0-ULP `rsqrt_nr2_pair_f32` parity |

To keep working sets inside the 64 KiB L1D limit across 16×/8×/4×/2× concurrent instances under Core-Only Multirate (`CoreOversampler` via `RenderMode::Live` / `RenderMode::Master`, with `ZohRateContext` separating host perimeter from core rate), `dnam-vm` packs strip-major hot audio state into `SonaHotSlab` prefixes and steps 4-frame micro-chunks (`process_microchunk_4`).

| `SonaVm` v5.0 Active-Hot Struct | Verified Footprint & Alignment | Contained Hot State & Strip-Major Micro-Chunk Invariant |
| :--- | :---: | :--- |
| `SonaLiteHotPrefixV5` (Live 2× / Master 4×) | 4,160 B == 65 CL <= 4,608 B (14 × 4,160 = 58,240 B = 56.88 KiB <= 64 KiB; 448 B headroom) | 2-mode `CoreOversampler` (`HB31_LIVE` + `DECIM47_LIVE` Live `PDC = 20/20/3`, Master `HB63+23` + `DECIM63_MASTER` `PDC = 38/32/3`, 1× 3-tap sharpener), `D_0` sensing, `HilbertH1StereoKernel`, `T1DcBlockerStereo`, `T1SubHarmonicKernel`, pre/post `PooledBusQ`, 1 seven-atom `[L -> M -> D -> S] × 4 + [L_4 -> M_4 -> L_5]` 28-feature strip (912 B state incl. 128 B `s_play_prev`, 1,264 B params, `quad_lin_bypass_mask`, `f32` `W_ro[28]`), 16 continuous-lag damped 1× `T` reflections, and 64-frame Quad 0 inline ring |
| `SonaFullHotDeltaV5` | +2,624 B (41 CL) -> 6,784 B cumulative <= 8,192 B (2 strips, 48 coupled biquads/ch) | Strip 1 (reading frozen `s_core_<1` at `f_{s,core}`) + 16 added 1× `T` reflections (32 total) + `quad1` + 8 Schroeder FDN stages |
| `SonaProHotDeltaV5` | +5,248 B (82 CL) -> 12,032 B cumulative <= 16,384 B (4 strips, 96 coupled biquads/ch) | Strips 2..3 (reading frozen `s_core_<2` at `f_{s,core}`) + 16 added 1× `T` reflections (48 total) + `quad2` + 4 added Schroeder FDN stages (12 total) |
| `SonaUltraHotDeltaV5` | +9,472 B (148 CL) -> 21,504 B cumulative <= 32,768 B (8 strips, 192 coupled biquads/ch) | Strips 4..7 (reading frozen `s_core_<3` at `f_{s,core}`) + 16 added 1× `T` reflections (64 total) + `quad3` + 4 added Schroeder FDN stages (16 total) |
| `TransportQuadHotCompact` | `#[repr(C, align(8))]` (216 B) | DF-I/damp/wet DC states, `delay_samples` (`[5.0, 240_000.0]`) / `ramp_spans_samples` (`<= 48_000.0`), `lfo_lane_src_packed` at `_pad16` (paired with `QuadColdRuntime::lfo_lane_skew: [f32; 4]`), `g_loop` in `[-0.9990, +0.9990]`, `||M_fb||_2 <= 1`, ±64 Hz, `freeze_mix_fp16`, `freeze_ortho_mix`, `sigma_knee_fp16 <= 0x4400`, and `flags: u8` (`bit 2 = QUAD_FLAG_HOST_WRITE_LOCK`) paired with cold `PartitionedSchroederBank::step_chunk4` |

In `dnam-vm`, unified Arena 0 `ControlBusAfarsV5Wire` (11,968 B == 187 × 64 B, `#[repr(C)]` unaligned `zerocopy` layout) evaluates up to 128 tier-sorted unaliased `AfarsTargetId` targets (clamped to `0..tier_target_end[active_tier]`) plus the fixed-offset 3,408 B SO(8)-closed dense `z_head[0..8]` sub-block (0 B `SonaHotSlab` growth, zero CEXT chunk).

The bus runs four Q0.192 skewed LFOs with `LOG_INERTIA_ALPHA_3K_LUT` (`const_eval`), 0.0 Hz brake, `rate_delta_state`, 3 kHz zero-FDIV/zero-libm ZOH ballistics hoisting (`exp2_signed_oct_f32`), and `HostTempoPhaseLock` (`subdiv_idx`, `lock_mask` in bus state and tempo helpers).

| `AfarsTargetId` Domain | Hydrated VM Register / Field | Signal & Control Meaning (4-Frame Micro-Ramp) |
| :--- | :--- | :--- |
| Strip `L_0..L_5` (Pre-Clip vs. Post-`S_3` Modal) | `l_g_host[6][4]`, `l_k_fp16[6][4]`, `l_env_w_g/k_fp16[1..6][4]`, `l_p_w_g_fp16[6][4]` | Independent per-strip, per-stage, per-lane `log2_fc`, `k`, `L_1..L_5.{env_w_g, env_w_k}`, and `L_0..L_5.p_w_g` (zero cross-stage aliasing) |
| Strip `S_0..S_3` & `D_0..D_3` | `s_drive/g_even/wf_mix/lin_mix_fp16`, `d_alpha`, `d_b_dyn_fp16`, `d0_vca_inline_fp16` | Independent drive, single-lane odd-parity `g_even`/`b_dyn`/`beta_signed`, VCA slope/threshold/bias, and 3 kHz zero-FDIV ZOH `log2_tau_atk`/`log2_tau_rel` (refreshing `vca_active_mask`/`lin_bypass_mask`/`mono_eligible`) |
| Readout, `G_di`, `Slot 31` & Highway | `g_strip`, `g_di_lr`, `slot31_lr_gain_fp16`, `w_ro_eff[2][28]` | Exponential `log2_g_strip[0..8]`, modulatable dry blend `G_di[0..2]`, differential `slot31_lr`, Strip-Highway ingress gains, and dense `SO(8)`-closed `z_head[0..8]` |
| Unified 1× `T` & Pooled `Q`/`P` | `t_refl_gain_eff_fp16`, `op_t_q[0..16]`, `PooledBusQ`, `PooledBusP` | Per-tap 1× `T` reflection gains/damping, quad delay/feedback/wet/ramp/LFO/damp/Schroeder/`mu_freeze` (pinned 1.0 by `QUAD_FLAG_HOST_WRITE_LOCK`), and `Q`/`P` controls |
| Dynamic Control Modulators | `LFO_RATE_DELTA[0..4]`, `LFO_SKEW_DELTA[0..4]`, `DYN_GATE_CH[0..12]` | First-class static modulation of Quad-LFO rate/brake/skew and 12-channel bilinear `knob/switch × modulator` gate depths (`dyn_terms[0..80]` + `dyn_z_head_fp16`) |

`ControlBusAfarsV5Wire` updates execute deterministically on every `K_ctrl` tick (16 samples at both 44.1 kHz and 48 kHz) with 4-frame micro-ramp smoothing (`switch_ramp_frames` in 16..64 frames on switch toggle) whenever controls, `subdivision_override` tempo entries, modulators, or dirty state are active, and `Master` mode routes `delta_D_up` through a cold microchunk delay ring.

Unitary freeze micro-ramps uniformly into `mu_freeze = clamp(base_freeze_mix + delta, 0.0, 1.0)`, while `set_quad_write_enable` / `set_op_t_write_enable` updates only bit 2 (`QUAD_FLAG_HOST_WRITE_LOCK`), forcing unity freeze and locking delay writes at 0 ULP without a 3 kHz overwrite race.

Hot sub-block, Quad-Major micro-chunk, and control-tick entrypoints carry `#[inline(never)]` markers inside `dnam-vm` to keep instruction caches compact (`process_tick16_const`, `process_microchunk_4`, `step_frame_sona`, `step_frame_2x_sona`, `step_control_tick_3khz`).

Meanwhile, `dnam-engine` owns `HostShellPatchbay` routing (`ReturnAligner`, `ParallelAlignLine`), post-VM `ms_width`, and `render_offline_bounce` parity.

Meanwhile `dnam-engine` isolates JSON header parsing (`DnamJsonHeader::from_json_slice`, `to_json_vec`) out of `dnam-vm`, adding optional `fidelity_profile` (`Option<TierFidelityProfile>`) and non-blocking `FidelityAdvisoryReport` (ADR-0027) alongside `MinPhaseErbletBank` / UattLossEvaluator in the trainer and capture crates.

---

## 6. Release Binary Disassembly Audit, WCET Gates & Qualification Diagnostics

`r[sdk.rust.realtime-disassembly-audit]`

Every pre-commit and release sign-off executes the opt-in release-binary disassembly gate via `vm:disasm` and `engine:disasm` (`realtime_disassembly_audit.rs`, REQ-6.2, REQ-6.3, [ADR-0019](../../adr/0019-simd-kernel-architecture-and-realtime-execution-optimizations.md)), paired with `realtime_wcet` (16×/8×/4×/2× concurrent instance microbenchmark) and the Five-Tier Fail-Fast Qualification Pyramid (gated by `DNAM_DIAG_STOP_AFTER_L2`). It compiles libdnam_vm.rlib and libdnam_engine.rlib into one shared release-audit target directory (`--release`), runs demangled `objdump -dr`, computes the transitive call-graph closure across v5.0 roots, and fails on prohibited instructions.

Source-level guardrails additionally forbid float `rem_euclid` and direct float transcendental method calls inside non-test `packages/kernels/src/`, `packages/vm/src/`, and `packages/engine/src/` Rust sources:

| Audited / Prohibited Domain | Tracked v5.0 Roots, Disallowed Instructions & Relocations |
| :--- | :--- |
| **Audited RT Closure Roots** | `SonaVm` (`process_tick16_const`, `process_microchunk_4`, `SonaHotSlab`, `ControlBus`, `set_render_mode`, `latency_samples`, `set_quad_write_enable`, `set_op_t_write_enable`, `subdivision_override`), `SonaInstance`, `DnamEngine`, `DynamicDnamEngine`, `DnamHostHandle`, hot graph/operator entrypoints, and real-time `dnam_engine_*` C-ABI symbols (zero dedicated host freeze exports). |
| **Floating-Point Div / Sqrt** | Hardware `fdiv`, `vdiv*`, `divss`, `divps`, `divsd`, `divpd`, `fsqrt`, `vsqrt*`, `sqrtss`, `sqrtps`, `sqrtsd`, `sqrtpd`. |
| **Integer Div / Remainder** | Hardware `udiv`, `sdiv`, `div`, `divl`, `divq`, `idiv`, `idivl`, `idivq`, and 128-bit helpers `__udivti3`, `__divti3`, `__umodti3`, `__modti3`. |
| **RT Alloc / Uncached Syscall** | Heap symbols `__rust_alloc`, `__rust_dealloc`, `__rust_realloc`, `__rust_alloc_zeroed`, and uncached probes `sysctlbyname`, `getauxval`. |
| **External `libm` Relocation** | Crate-wide relocations to `fmodf`, `fmod`, `sin*`, `cos*`, `tan*`, `exp*`, `log*`, `pow*`, `sqrt*`, `cbrt*`, `hypot*`, `atan*`, `asin*`, `acos*`, `sinh*`, `cosh*`, `tanh*`. |

---

## 7. Real-Time Host Handle, SPSC Ingress, Telemetry Seqlock & C-ABI

`r[sdk.rust.c-abi-and-host-handle]`

Host concurrency primitives under `dnam_engine::host` wrap `SonaVm` over `extract_dnam_bin(bytes)` to decouple real-time audio rendering from UI, MIDI, DAW plugin, and TypeScript worker threads in `#![forbid(unsafe_code)]` Rust (REQ-6.3, [ADR-0015](../../adr/0015-realtime-host-concurrency-spsc-and-telemetry-seqlock.md)).

`dnam_engine::ffi` exposes a null-checked C-ABI surface over `DnamEngineHandle` and `DnamTelemetrySnapshot`. Hardware sustain and infinite-hold controls bind strictly through calibrated AFARS targets (`op_t_freeze_mix`, `freeze_ortho_mix`, and `slot31_lr`) alongside bare `.dnam-bin` `subdivision_override` without dedicated host freeze functions.

Under `REQ-8.5` and [ADR-0030](../../adr/0030-sona-v5-seven-atom-interleaved-architecture.md), `sona_gauge.rs` applies 4,720-coordinate live-carrier Tardos watermarking across binary32 `W_ro[28]` / 1× T reflection gains and binary16 `W_ro_head[8][2][28]` / fixed-offset AFARS dense `z_head` (496 Tier-0 Role B slots with `anchor_knot_idx` masked, `>= 2 * fp16_ulp`).

It pairs Tardos with 0 ULP sign-odd single-lane negation (`b_dyn`, `beta_signed`, `g_even`) and intra-tier strip swaps (`unit_idx` in `target_ids`), continuous SO(4)/SO(8) buyer gauge rotations on dense `z_head` / `W_ro_head` (<= -110 dB null across all control states, < 0.1 ms `.dnam-prev`), and a 224-D / 15 * M_tier structural fingerprint.

| Host / C-ABI Component | Concrete v5.0 Rust Contract & Real-Time Invariant |
| :--- | :--- |
| **Shell Wrapping, `AFARS` & Preview Guard** | `DnamEngine` and `DnamHostHandle` validate v5.0 `.dnam` / `.dnam-seal` / `.dnam-prev` (`DCRC` `crc_dbin_prefix`, `DAU2`/`DAI2`/`DSA2`, `DNSL` `logical_prefix` via `dnam_engine::provenance::CryptoProvider`), enforce `sona_gauge.rs` invariants, load `shared_controls` + `"TSYN"` (`subdivision_override`) (`cext_offset == 0, cext_len == 0`) from `dbin_prefix` ahead of `arena0_offset`, and bind unified Arena 0 `ControlBusAfarsV5Wire` tables during both boot and live `reload_model_in_place` (`Region 4 == 0 B`). |
| **3-Lane SPSC Ingress (`SpscControlRing`)** | `ControlProducer`, `ControlConsumer`, and `AcceptedStateShadow` drain Lane 1 atomic control slots, Lane 2 64-entry discrete ring, and Lane 3 coalescing seqlock latch at sub-block entry (`DEFAULT_HOST_SUBBLOCK_FRAMES = 512`). |
| **29-Word Telemetry Seqlock (`TelemetryReader`)** | 64-byte-aligned `TelemetryCell` (`seq` + 29 `AtomicU64` words) written release/relaxed by `TelemetryWriter` and read wait-free via `TelemetryReader::read_snapshot()` without locking the audio thread. |
| **Ping-Pong Engine Swap (`RealtimeEngineSwap`)** | Pre-warms `Mutex` internals off-RT, polls `try_lock()` on the audio handle without allocating or dropping, and moves displaced engines into an 8-slot retirement array reclaimed non-RT via `reclaim_retired`. |
| **Block FP Environment (`FtzDazGuard`)** | Sets RNE, non-trapping exceptions, and `FPCR.FZ` / conditional `FIZ` (`aarch64`) or `MXCSR` FTZ/DAZ (`x86_64`), restoring prior CSR state on drop, paired with unconditional bitwise/SIMD `NaN`/`±Inf` and subnormal scrubbing on recursive writebacks across all targets. |
| **C/C++ FFI (`dnam_engine_*`)** | Exports `dnam_engine_create_from_bytes`, `dnam_engine_create_with_max_tier`, `dnam_engine_destroy`, `dnam_engine_set_tier`, `dnam_engine_set_max_supported_tier`, `dnam_engine_set_render_mode`, `dnam_engine_set_offline_bounce`, `dnam_engine_set_maximize_tier_on_bounce`, `dnam_engine_get_latency_samples`, `dnam_engine_set_sample_rate`, `dnam_engine_set_control_value`, `dnam_engine_set_control_immediate`, `dnam_engine_reset`, `dnam_engine_process_block`, `dnam_engine_process_mono`, and `dnam_engine_get_telemetry` handling null, empty, in-place, and crossed-channel aliasing safely. |
