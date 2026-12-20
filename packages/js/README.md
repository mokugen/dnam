# `@dnam-project/dnam` — Idiomatic TypeScript 7, Node.js 26 N-API v10 & WebAudio SDK

**`@dnam-project/dnam`** is the official TypeScript 7.0, Node.js 26 LTS (`N-API v10`), and Browser WebAssembly `SIMD128` / WebAudio `AudioWorklet` SDK for the **Dynamic Neural Audio Modeler (DNAM / `SONA` `v5.0`)** architecture ([`docs/specs/sdks/typescript_sdk.md`](../../docs/specs/sdks/typescript_sdk.md), [`docs/specs/architecture/sona_architecture.md`](../../docs/specs/architecture/sona_architecture.md), [`ADR-0013`](../../docs/adr/0013-typescript-sdk-architecture-and-dual-target-runtime.md), [`ADR-0022`](../../docs/adr/0022-sona-state-space-operator-and-webgpu-architecture.md), [`ADR-0031`](../../docs/adr/0031-suite-agile-post-quantum-container-security.md)):

1. **Zero Runtime Dependencies (`0 KB` JS validator overhead):** 100% of DSP (`[1, 2, 4, 8]` strips across `Lite..Ultra`), ZOH sample-rate rescaling, `Live` (`20 / 20 / 3`) vs. `Master` (`38 / 32 / 3`) multirate `PDC` across `44.1..384 kHz`, 3-Phase control clamping, Lobatto calibration inversion, `v5.0` `"sona"` `zerocopy` `.dnam`/`.dnam-proj` schema validation, RFC 8785 JCS canonicalization, `uplo='U'` Gram packing, and suite-agile post-quantum provenance (`MLDSA87-ECDSA-P384-SHA384`, `SLH-DSA-SHAKE-192s`, `ML-KEM-1024 + P-384` HPKE + `ChaCha20-Poly1305`) delegates directly to compiled Rust (`dnam-engine` and `dnam-capture`).
2. **Unified Dual-Target Rust Core (`dnam-js`) + Async WASM Worker Pool & Browser `WebGPU`:**
   - **Node.js 26 LTS (`N-API v10`):** Zero-copy `Float32Array`, `Float64Array`, and `Uint8Array` slices backed by hardware `ARM64 NEON` / `x86_64 AVX2+FMA` SIMD plus libuv worker-pool `processAsync(...)`.
   - **Browser / Edge (`wasm32-unknown-unknown` `+simd128` + Web Workers + `navigator.gpu`):** Strictly async off-main-thread `WebAssembly.compileStreaming` / `WebAssembly.instantiate` (`initWasm`) with persistent pre-allocated linear-memory scratch rings (`0` audio-thread allocations, `REQ-6.3`), deterministic `0-ULP` `1`-vs-`N` `SharedArrayBuffer` / structured-clone Web Worker training pool (`dnam_capture_worker.wasm`, `<= 512 MiB` budget per `REQ-4.3`), and optional browser `navigator.gpu` (`32-bit WebGPU`) training submitting checked-in `.wgsl` kernels (`0 KB` added to `dnam.wasm`).
3. **Idiomatic TypeScript-First Ergonomics:**
   - Deeply frozen `camelCase` plain objects (`model.header.ioConfig.outputMode`, `model.presets`) paired with explicit `Disposable` (`using` / `.dispose()` + `FinalizationRegistry`) native handles (`Model`, `Engine`, `ControlSpace`, `DnamAudioNode`).
   - WebAudio `AudioParam`-style `Parameter` controllers (`engine.parameters.get("gain")`) and `TempoController` (`engine.tempo.sync({ bpm: 120, subdivision: "1/8." })`).
   - Compile-time typed parameter maps via `defineModelTypes(...)`.
4. **Real-Time WebAudio `AudioWorklet` (`@dnam-project/dnam/web-audio`):**
   - `DnamAudioNode<TParams>` and standalone `dist/web-audio-processor.js` using a lock-free `SharedArrayBuffer` (`Atomics`) parameter & seqlock telemetry ring when `crossOriginIsolated === true` and automatic `MessagePort` fallback otherwise.

---

## 1. Quick Start

### Node.js / Server-Side Real-Time & Offline Rendering

```typescript
import { defineModelTypes, Model } from "@dnam-project/dnam";

const RigSchema = defineModelTypes([
  { id: "gain", type: "range" },
  { id: "boost", type: "switch", declaredOptions: ["off", "on", "ultra"] },
  { id: "delay_ms", type: "range" },
] as const);

using model = Model.reference<typeof RigSchema.$infer>();
using engine = model.createEngine({ sampleRate: 48_000, tier: "full" });

// AudioParam-style parameter updates with automatic 3-Phase clamping
const gain = engine.parameters.get("gain");
gain.setValue(7.5, { immediate: true });
engine.tempo.sync({ bpm: 120, subdivision: "1/8." });

// Zero-allocation 128-frame stereo processing
const leftIn = new Float32Array(128).fill(0.25);
const rightIn = new Float32Array(128).fill(-0.25);
const leftOut = new Float32Array(128);
const rightOut = new Float32Array(128);
engine.process([leftIn, rightIn], { output: [leftOut, rightOut] });

// Scoped bypass with spillover trails (`using` restores state on scope exit)
{
  using _bypass = engine.bypass({ trails: true });
  engine.process([leftIn, rightIn], { output: [leftOut, rightOut] });
}

// Asynchronous libuv worker-pool processing & 4x oversampled studio bounce
const [asyncL, asyncR] = await engine.processAsync([leftIn, rightIn]);
const [bounceL, bounceR] = engine.bounce([leftIn, rightIn], { maxTier: true });
```

### Browser WebAudio `AudioWorklet`

```typescript
import { initWasm, Model } from "@dnam-project/dnam";
import { DnamAudioNode } from "@dnam-project/dnam/web-audio";

await initWasm(); // Optional pre-initialization in browsers
const model = await Model.load("/models/studio_rig.dnam");

const audioCtx = new AudioContext({ sampleRate: 48_000 });
using dnamNode = await DnamAudioNode.create(audioCtx, model, { tier: "full" });

dnamNode.connect(audioCtx.destination);
dnamNode.parameters.get("gain").setValue(6.5);
dnamNode.tempo.set({ bpm: 128, subdivision: "1/8" });
```

---

## 2. Subpath Exports

| Subpath | Environment | Description |
| :--- | :--- | :--- |
| `@dnam-project/dnam` | Node.js & Browser | `Model`, `GramMatrix`, `uploUPackedLength`, `Engine`, `Parameter`, `ParameterMap`, `ControlSpace`, `clampParameters`, `defineModelTypes`, `TempoController`, `decodeHeader`/`encodeHeader`/`headerToJcs`, `DnamError`, `initWasm` |
| `@dnam-project/dnam/parameters` | Universal | `Parameter`, `ParameterMap`, `ControlSpace`, `clampParameters`, `defineModelTypes` |
| `@dnam-project/dnam/tempo` | Universal | `TempoController`, `subdivisions`, `computeZoh`, `controlStride`, `controlTickRatio`, `subdivisionPhase`, `evalCalibration3Node`, `invertTempoCalibration` |
| `@dnam-project/dnam/schema` | Universal | `ModelHeader`, `decodeHeader`, `encodeHeader`, `headerToJcs`, `canonicalJson`, `parseSchemaVersion`, and stage/parameter TypeScript interfaces |
| `@dnam-project/dnam/provenance` | Universal | `verify`, `enforcePolicy`, `signCreatorHeader`, `signMarketplaceReceipt`, `seal`, `unseal`, `encodeDau2`/`decodeDau2`, `deriveCreatorKeypair`, `deriveOemRootKeypair`, `deriveRecipientKeypair`, `applyGaugeWatermark`, `applyTardosWatermark`, `scoreTardosWatermark` |
| `@dnam-project/dnam/dsp` | Universal | Reference `SONA` DSP kernels (`catmullRomHermiteSlice`, `tankSlice`, `modalSlice`, `unitRotorSlice`, `polyAdaaSlice`, `lobattoBasisSlice`, `rank4FmSlice`, `chebyshevLfoSlice`, `trustRegionSoftclipSlice`, `givensHouseholder8chSlice`, `givensHouseholder16chSlice`) |
| `@dnam-project/dnam/trainer/session` | Browser / Worker | Async off-main-thread `TrainerSession`, `createTrainerSession`, sharded `runBoosterShardStep` & `runAfarsSettingShards` (`0-ULP` `1`-vs-`N` parity) |
| `@dnam-project/dnam/trainer/sharded-solver` | Universal | Canonical index-order `f64` reducers, `16,384`-frame Booster chunker, and Web Crypto SHA-256 helpers |
| `@dnam-project/dnam/web-audio` | Browser / Universal | `DnamAudioNode`, `DnamAudioWorkletProcessor`, `WorkletSharedState`, `registerDnamProcessor`, `isSharedMemorySupported` |
| `@dnam-project/dnam/web-audio/processor` | `AudioWorkletGlobalScope` | Standalone zero-dependency worklet processor bundle (`dist/web-audio-processor.js`) |
| `@dnam-project/dnam/dnam.wasm` | Universal | Compiled `wasm32-unknown-unknown` `+simd128` runtime release binary (`dist/wasm/release/dnam.wasm`) |
| `@dnam-project/dnam/dnam_capture_worker.wasm` | Web Worker | Compiled `wasm32-unknown-unknown` `+simd128` worker trainer release binary (`dist/wasm/release/dnam_capture_worker.wasm`) |

---

## 3. `SONA` `v5.0` Target Real-Time, Multirate `PDC` & Browser Memory Envelope

`SONA` `v5.0` delivers `[1, 2, 4, 8]` strips (`Lite..Ultra`), exact `PDC = 20 / 20 / 3` (`Live` `HB31_LIVE + DECIM47_LIVE`) and `PDC = 38 / 32 / 3` (`Master` `HB63+23+Box2 + DECIM63_MASTER`) across `44.1..96k / 176.4..192k / 352.8..384 kHz`, and `v5.0` `zerocopy` containers:

| Runtime Path | Scope | Target Budget / Memory Ceiling |
| :--- | :--- | :--- |
| **Node.js 26 `N-API v10`** | Zero-copy `Float32Array` inference (`Lite..Ultra`) | Well inside `2,666.7 us` `128`-frame block budget (`REQ-6.1`; hardware bench target) |
| **Browser `WASM SIMD128` (`AudioWorklet`)** | Real-time `AudioWorkletProcessor` (`+simd128`, async worker/worklet instantiation) | Real-time `128`-frame block processing (`0` audio-thread heap allocations, `REQ-6.3`) |
| **Browser WASM Worker Pool + `navigator.gpu`** | Sharded `dnam_capture_worker.wasm` (`SharedArrayBuffer` / structured clone) + optional WebGPU | `0-ULP` `1`-vs-`N` weights & SHA-256 parity, `<= 512 MiB` WASM budget (`REQ-4.3`), `<= 128 MiB` WebGPU storage bindings |

---

## 4. Development, Profiling & Verification

See [`CONTRIBUTING.md`](CONTRIBUTING.md) and [`examples/`](examples/) for full build, test, coverage, and profiling instructions:

```bash
moon check js           # format-check, lint, typecheck, build, test
moon run js:coverage    # >= 95% v8 coverage (unit + fast-check + N-API/WASM parity)
moon run js:bench       # Vitest benchmarks across tiers and drivers
moon run js:profile     # Symbolicated WASM (--profile profiling) + V8 --cpu-prof
```

