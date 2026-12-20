# `dnam-vm` — Zero-JSON `#![no_std]` SONA Real-Time Virtual Machine

**`dnam-vm`** (`packages/vm/`) is the zero-JSON, `#![no_std]` + `!alloc`-capable Layer 0 execution VM for **Dynamic Neural Audio Modeler (DNAM)** SONA models. It depends strictly on [`dnam-kernels`](../kernels/README.md) and `zerocopy`, cleanly separating deterministic real-time DSP execution from outer container wrappers (`dnam-engine`), JSON parsing, and offline training (`dnam-train`).

---

## Core Design Guarantees

- **Zero-Allocation `#![no_std]` Operation:** Compiles cleanly with `--no-default-features` on embedded targets, `wasm32-unknown-unknown`, `aarch64`, and `x86_64`, while optional `alloc` and `std` features enable convenient owned builders.
- **Sub-50 ns Zero-Copy `.dnam-bin` (`DNBN` / `DBRM`) Loading:** Validates declarative `#[repr(C)]` `zerocopy` headers, cache-line-aligned tier boundaries, Castagnoli `CRC-32C` digests, pipeline/meta flags, control descriptors, and `TSYN` tempo entries directly from immutable byte slices, and supports zero-mutation prefix truncation down to lower tiers (`REQ-5.6`).
- **Multi-ISA SIMD Execution (`MathBackend`):** Dispatches eight 32-bit float hardware backends (`ScalarBackend`, `NeonBackend`, `ArmSve2Backend`, `ArmSmeBackend`, `X86Sse2Backend`, `X86Sse42Backend`, `X86Avx2FmaBackend`, and `WasmSimd128Backend`) with lock-free cached probing and hardware `CRC-32C` acceleration.
- **Deterministic Parametric Control Bus (`ControlBus`):** Evaluates up to 16 physical controls (`AFARS` `11,968 B` Arena 0 `ControlBusAfarsV5Wire`: `128` tier-sorted unaliased physical targets + `8`-D `SO(8)`-closed `z_head`, `9` ANOVA switch rows with `16..64`-frame toggle micro-ramps, `20` Möbius-warped `Padé-[1/1]` cubic Hermite 1D splines + `128` terms, `4` vanishing-boundary `2D/3D` octant cliques + `32` terms, `80` dynamic terms over `12` channels), 3-slot switch-conditional range clamps, `< 1.5 µs` cubic-Bernstein convex-box BIBO verifier, `Q0.192` skewed Chebyshev LFOs (`lfo_skew` in `[-1.0, 1.0]`) with Log-`u8` inertia across 44.1 to 384 kHz, 4-frame micro-ramped `136`-float (`34 × Vec4` `AfarsRampBank`) dispatch (`K_ctrl = 16..128`), `slot 31 L/R` stereo AM, and 12-subdivision `TSYN` `Q64`/`Q32` phase locking with `0` static MACs at idle and zero `FDIV`, `FSQRT`, or `libm` calls.
- **Cache-Locked L1D `SonaHotSlab` & `SonaVm` / `DynamicSonaVm` Real-Time Execution:** Executes prefix-ordered `SonaHotSlab` v5.0 arenas (4,032 / 6,528 / 11,520 / 20,480 bytes active hot footprint from Lite through Ultra) via strip-major 4-frame micro-chunks (zero-ULP chunk-split invariance across 1-frame, 4-frame, and 16-frame schedules), `StereoVec8` stereo and `1 -> 1` `KernelVec4` + 1Ch mono fast-path parity (`REQ-7.4`), unified 2-mode `CoreOversampler` (rate-bracketed `HB31_LIVE` up / `DECIM47_LIVE` down 2× 2Ch/1Ch and `SHARP3` 1× sharpener with 20/20/3 host-sample PDC; `Master` `HB63 + z^-1 + HB23` up / `HB23 + DECIM63_MASTER` down + binomial `Box2` 2Ch/1Ch with 38/32/3 host-sample PDC), causal lower-triangular 28-feature `[L_0..S_3 -> L_4 -> M_4 -> L_5]` Strip-Highway (`(u_in, s_core_<t, v_T <= t(s))` with 0-cycle `v_T` upsampling skip when `w_vt == 0`), front-end `D0FrontHot` Log-Knee VCA, pooled `{P, Q}` bus (`H1` + `T1+` + `Q0.32` phasors + pre/post `Op-N[Pre]`), unified 1× `T` delay bus (`[16, 32, 48, 64]` continuous-lag damped reflections + `[1, 2, 3, 4]` modulated quads + `[0, 8, 12, 16]` Schroeder FDN), `DNPR` `modal_poles_q8()` export from highest-`Q` active strip `L_0..L_5` stages, and stereo-symmetric `D_0` CIC `ControlBus` feedback with zero FDIV, FSQRT, IDIV, or libm calls.

---

## Module Architecture

| Module | Scope & Key Primitives |
| :--- | :--- |
| **[`src/lib.rs`](src/lib.rs)** | Crate root enforcing `#![cfg_attr(not(any(feature = "std", test)), no_std)]` and `#![deny(unsafe_code)]`. |
| **[`src/types.rs`](src/types.rs)** | Core execution primitives: `Tier` (`SonaTier`), `CacheLine64`, [`ColdBuf`](src/types/cold_buf.rs), [`VmError`](src/types/error.rs), and [`FtzDazGuard`](src/types/fp_env.rs) CSR guard. |
| **[`src/math.rs`](src/math.rs)** | Single-precision `SimdVec4`, `MathBackend`, `Crc32cBackend`, [`kernels.rs`](src/math/kernels.rs), [`const_eval.rs`](src/math/const_eval.rs), [`fp16.rs`](src/math/fp16.rs), [`init_math.rs`](src/math/init_math.rs) (`!libm` ZOH math), [`spec_math.rs`](src/math/spec_math.rs), [`svf_math.rs`](src/math/svf_math.rs), [`detect.rs`](src/math/detect.rs), and ISA modules [`aarch64.rs`](src/math/aarch64.rs), [`x86.rs`](src/math/x86.rs), [`wasm.rs`](src/math/wasm.rs). |
| **[`src/bin.rs`](src/bin.rs)** | Declarative `#[repr(C)]` `zerocopy` v5.0 wire structures (`DnamBinHeaderWire`, `DnamBinRuntimeMetaWire`, `ControlClampDescriptorWire`, `TempoSyncEntryWire`, `SonaV5MetaAndPooledPQWire`, `PooledQuantizerRouteWire`, `UnifiedTemporalRouteWire`, `SonaV5AtomicStripWire`, `TransportReflectionBank16Wire`, `TransportQuadWire`, `ControlBusAfarsV5Wire`, `AfarsTargetId`, and 64-byte-aligned `Arena0LiteWire..Arena3UltraDeltaWire` at 15,552 / 18,624 / 24,320 / 35,264 B), [`view.rs`](src/bin/view.rs) parser & [`validate.rs`](src/bin/view/validate.rs) / [`arena.rs`](src/bin/view/validate/arena.rs) zero-mutation tier stripper, and [`builder.rs`](src/bin/builder.rs). |
| **[`src/control.rs`](src/control.rs)** | Parametric control plane under `#[forbid(unsafe_code)]`: [`descriptor.rs`](src/control/descriptor.rs), [`afars.rs`](src/control/afars.rs) (`< 1.5 µs` cubic-Bernstein BIBO verifier [`bibo.rs`](src/control/afars/bibo.rs), `0-FDIV` static/dynamic evaluator [`eval.rs`](src/control/afars/eval.rs)), [`tempo.rs`](src/control/tempo.rs), and [`bus.rs`](src/control/bus.rs) (`ControlBusBacking`, `AfarsRampBank`, [`load.rs`](src/control/bus/load.rs), [`tick.rs`](src/control/bus/tick.rs), [`dispatch.rs`](src/control/bus/dispatch.rs), [`laws.rs`](src/control/bus/laws.rs), [`transport_and_sensory.rs`](src/control/bus/laws/transport_and_sensory.rs)). |
| **[`src/graph.rs`](src/graph.rs)** | Zero-alloc L1D SONA v5.0 DSP graph under `#[forbid(unsafe_code)]`: [`zoh.rs`](src/graph/zoh.rs), [`oversample.rs`](src/graph/oversample.rs) (`HB31_LIVE` / `DECIM47_LIVE` + `Master` `DECIM63_MASTER` 2Ch/1Ch), [`d0_front.rs`](src/graph/d0_front.rs) (`D0FrontHot`), [`pooled_bus.rs`](src/graph/pooled_bus.rs) (`PooledBusPHot`, `PooledBusQHot`), [`t_reflections.rs`](src/graph/t_reflections.rs) (`TransportReflBank16Hot` `[16, 32, 48, 64]` damped 1× `T` reflections), [`ir_resample.rs`](src/graph/ir_resample.rs), [`transport.rs`](src/graph/transport.rs), [`slab.rs`](src/graph/slab.rs) (4,032 B Lite `SonaHotSlab`, `Sharpener3Stereo`, causal Strip-Highway microchunk runner), and [`GraphBackend`](src/graph.rs). |
| **[`src/vm.rs`](src/vm.rs)** | Public [`SonaVm`](src/vm.rs) & [`DynamicSonaVm`](src/vm/dynamic.rs) runtime dispatchers, [`SonaVmBacking`](src/vm.rs), [`SonaTelemetrySnapshot`](src/vm.rs), `modal_poles_q8()`, pure 2×2 + `1 -> 1` mono fast-path and offline-bounce stepping, 48-sample tier crossfade, and real-time disassembly roots. |
| **[`tests/dnam_bin_and_control_bus.rs`](tests/dnam_bin_and_control_bus.rs)** | End-to-end zero-copy `.dnam-bin` v5.0 parsing/truncation latency, multi-tier `REQ-5.6` invariance, `!alloc` `ControlBus`, unified Arena 0 `AFARS`, `SO(4)`/`SO(8)` `z_head` rotation, and `TSYN` calibration verification. |
| **[`tests/sona_vm_pipeline_and_parity.rs`](tests/sona_vm_pipeline_and_parity.rs)** ([`m9_contracts.rs`](tests/sona_vm_pipeline_and_parity/m9_contracts.rs)), **[`tests/realtime_disassembly_audit.rs`](tests/realtime_disassembly_audit.rs)** & **[`benches/realtime_wcet.rs`](benches/realtime_wcet.rs)** | Zero-ULP chunk-split invariance, Matryoshka tier equivalence, `SO(4)` `Q_buyer` gauge invariance, dual `WE` latches, cross-ISA parity, opt-in release `objdump` RT disassembly gate (`moon run vm:disasm`), and non-Criterion WCET + sub-50 ns bind latency harness. |

---

## Quickstart & Quality Gates

```bash
moon check vm
cargo check -p dnam-vm --no-default-features
cargo check -p dnam-vm --no-default-features --features alloc
cargo check -p dnam-vm --no-default-features --target wasm32-unknown-unknown
moon run vm:coverage
moon run vm:disasm
moon run vm:bench
moon run vm:profile
```

---

## License

Licensed under the [DNAM Source-Available & Branding License 1.0.0 (`../../LICENSE`)](../../LICENSE).
