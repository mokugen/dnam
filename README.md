# Dynamic Neural Audio Modeler (DNAM)

**Dynamic Neural Audio Modeler (DNAM)** is an open, real-time audio modeling platform for capturing and playing amplifiers, pedals, speaker cabinets, studio processors, time-based effects, and complete multi-unit rigs.

Most neural amp modelers capture a single static snapshot of a dry preamp or drive pedal with its knobs glued in place. DNAM is built for how musicians, producers, and sound designers actually use their gear:

- **Turn the knobs and flip the switches:** Capture a single setting for a quick snapshot, or capture multiple settings so you can adjust gain, EQ, filter sweep, mix, and mode switches smoothly in real time.
- **Model time, space, and modulation—not just distortion:** Capture chorus, flangers, phasers, envelope filters, tape and BBD delays, spring and hall reverbs, pitch shimmer, octave synths, and hardware infinite sustain/hold in true stereo.
- **Capture real hardware or distill offline circuit simulations:** Profile physical amps, pedals, and studio racks—or distill heavy offline SPICE/WDF circuit solvers and multi-plugin DAW chains into a single constant-time `.dnam` model.
- **Sync to your song's tempo:** Lock modeled LFOs and delay repeats to host BPM or MIDI Clock (`20–400 BPM` across 12 rhythmic subdivisions), complete with natural delay and reverb spillover trails when bypassed.
- **One file, four quality tiers:** Every `.dnam` file contains four nested quality levels (`Lite` ⊂ `Full` ⊂ `Pro` ⊂ `Ultra`) trained in a single run—so the exact same model file can run `14+` simultaneous serial instances on a single hardware pedalboard core, track at zero latency in a DAW, and render at maximum `4×` oversampled quality when bouncing a mix.

---

## 1. What You Can Capture & Play

DNAM models individual pieces of gear, offline circuit simulations, or an entire signal chain as a single `.dnam` file:

| Gear Category | Examples | What DNAM Preserves |
| :--- | :--- | :--- |
| **Preamps, Amplifiers, Drives & Compressors** | Tube amp heads, overdrive and distortion pedals, octave and wavefolder fuzzes, optical/FET compressors, analog tape | Touch-sensitive breakup, guitar volume-knob cleanup, power-amp sag, asymmetric clipping, and natural compression dynamics |
| **Speaker Cabinets, EQs & Studio Rooms** | Ported bass cabs (`1x15`), guitar stacks (`4x12`), multi-mic setups, studio EQs, chambers, plates, and live rooms | Deep cabinet thump, speaker cone breakup, multi-mic phase interaction, and full room decay at zero sample latency |
| **Sweeping Filters, Pitch & Synth Effects** | Wah and envelope filters, resonant synth filters, phasers, Uni-Vibe, harmonic tremolo, octave dividers, ring mods, and pitch shifters | Smooth frequency and envelope sweeps that keep their vocal resonance peak (`Q`), sub-octave tracking, and pitch clarity across the sweep |
| **Delays, Reverbs, Shimmer & Hold** | Through-zero flangers, stereo chorus, rotary speakers, tape/BBD echoes, spring/hall reverbs, granular pitch shimmer, and sustain/hold pedals | Click-free delay time changes, stereo diffusion, natural bypass trails, tempo sync, and captured hardware infinite sustain/hold |
| **Complete End-to-End Rigs & Offline Distillations** | Multi-pedal boards into amp + cab + stereo rack effects, parallel wet/dry or frequency-split bass rigs, `4CM`/`WDW` setups, and offline SPICE/DAW chains | The full cross-stage interaction between every unit in your chain—captured as a quick **knobless snapshot** (`0` controls) or with **live knobs and switches** across the rig |

---

## 2. How DNAM Compares

| Feature | Factory Multi-FX Blocks (Line 6 Helix, Quad Cortex, Fractal, Darkglass) | Static Snapshot Profilers (`NAM A2`, Kemper, QC Capture, IRs) | `GuitarML Proteus` / `NAM ParametricOD` | **DNAM** |
| :--- | :--- | :--- | :--- | :--- |
| **How Effects Are Created** | Hand-coded C/C++ by vendor engineers (users cannot capture their own modulation, pitch, delay, or reverb gear) | User-capturable, but limited to static mono amps/drives or linear cab IRs | User-capturable, but limited to mono amps and overdrive pedals | **User-capturable from any physical gear OR distilled from offline SPICE/WDF solvers and studio plugin chains** |
| **What It Models** | Vendor-selected factory effects | Amps, drives, or static IRs (no modulation, delay, or reverb tails) | Amps and drives (short memory; no long delays or reverbs) | **Amps, drives, zero-latency cabs, sweeping filters, pitch/synths, stereo chorus/delay/reverb/shimmer/hold, and full rigs** |
| **Circuit Coupling Accuracy** | Manually decoupled stages (`1D`/`2D` lookup tables & `1`-step oversampled approximations) | Captures static single-setting nonlinearities only | Captures short-memory drive nonlinearities only | **Jointly captures multi-stage loading, 2D hysteresis, power-amp sag, speaker modes, and spatial tails across the full rig** |
| **Knobs & Switches** | Vendor-defined parameters per block | None (1 static snapshot per file) | 1–3 continuous knobs (`Proteus` / `ParametricOD`) | **Any number of continuous knobs and discrete switches (`0` controls for a snapshot, or full panel controls)** |
| **CPU Cost of Stationary Knobs** | Low (control-rate biquad/SVF updates) | None | Extra per-sample `48 kHz` CPU cost for every knob | **Zero extra audio-rate CPU cost when knobs are not moving (`3 kHz` dual-rate control bus)** |
| **Tempo Sync, Trails & Sustain** | Yes (on factory time/mod blocks only) | No | No | **Host BPM & MIDI Clock sync (`20–400 BPM`, 12 subdivisions), bypass spillover trails, and captured infinite sustain/hold on any model** |
| **Adding Knob Settings Later** | Requires vendor firmware update | Capture a separate file | Retrain from scratch | **Single-file Capture Vault (`.dnam-proj`)—add, toggle, replace, or remove knob/switch captures in milliseconds without altering existing tones** |
| **Uncaptured Knob Range Safety** | Hand-tuned per factory block | N/A | Manual `[0, 1]` UI limits; can become unstable | **Automatic 3-Phase safety clamping keeps uncaptured knob ranges, switches, and extreme multi-knob corners stable** |
| **Quality Scaling** | Fixed per block (or separate "Legacy/Eco" blocks) | Separate model files per size (`Lite` vs. `Standard`) | Single fixed size per export | **4 nested tiers (`Lite ⊂ Full ⊂ Pro ⊂ Ultra`) in one `.dnam` file, plus automatic `4×` oversampled `Ultra` DAW bounce** |
| **Est. Max LV2 Instances at Equivalent Quality (`1× RK3582 Cortex-A76` @ 80% Cap, incl. LV2 Overhead)** | Scales as `O(N blocks)`: `4–7×` chained blocks per rig (`~3–6×` full stereo rigs per core) | **Studio (`Standard`):** `3–5×` mono LV2s (`1–2×` stereo pairs / full rigs)<br/>**Live (`Lite`):** `8–12×` mono LV2s (`4–6×` stereo pairs) | **`Proteus` (`LSTM-40`):** `4–6×` mono LV2s (`2–3×` stereo pairs / full rigs)<br/>**`ParametricOD`:** `3–4×` mono LV2s (`1–2×` stereo pairs) | **Studio (`Full`):** **`≥ 8×` true-stereo LV2s / full rigs** (`≥ 16×` on `2× A76`)<br/>**Live (`Lite`):** **`≥ 14×` true-stereo LV2s / full rigs** (`≥ 28×` on `2× A76`) |
| **Sample Rates & Routing** | Fixed internal rate; per-block mono/stereo | Fixed training sample rate; mono | Fixed training sample rate; mono | **Automatic `44.1–192 kHz` host rates (`M_os * f_{s,host} <= 384 kHz` internal core rate; `2×` RT & `4×` bounce up to `96 kHz`); Mono (`1→1`, `2→1`), True Stereo (`1→2`, `2→2`), `4CM`, and `WDW`** |
| **Shipping New Effects & Attribution** | Requires compiling & shipping new firmware / native `.so` code | Large text JSON `.nam` or `.wav` | Text JSON `.json` or Python `.pt` | **Pure data `.dnam-bin` / `.dnam` (`< 50 ns` VM open, zero executable code), cryptographic creator signatures, `.dnam-prev` previews, and buyer watermarking** |

### 2.1 Beyond Factory "Grey-Box" Multi-FX & Static Neural Snapshots

Commercial digital multi-effects pedals cannot run full white-box circuit simulators (like SPICE) in real time because iterative differential-algebraic equation solvers are too slow and non-deterministic for live audio. Instead, factory pedals rely on **hand-crafted "grey-box" approximations**—manually slicing schematics into isolated stages, baking local diode/tube loops into `1D`/`2D` lookup tables, and running `1`-step Newton–Raphson approximations at `2×–8×` oversampling—while limiting user captures to static mono amp snapshots.

DNAM bridges both worlds through its [State-Space Operator Neural Architecture (`SONA`)](docs/specs/architecture/sona_architecture.md) (`SONA v5.0`) and its 3-layer container stack:
- **Unified 7-Atom Strip-Highway & Causal Delay Basis:** Instead of generic black-box neural layers or per-pedal C++ code, `SONA v5.0` models analog and digital audio gear through front-end **`D_0`** dynamics sensing and bidirectional Log-Knee VCA, pooled **`P`** (`H1` Hilbert + `T1+` sub-octave tracker + `4`-lane `Q0.32` quadrature carriers covering `0.05 Hz–20 kHz`) and **`Q`** (Hermite staircase quantizer + ZOH), feeding a causal `[1, 2, 4, 8]` **7-Atom Strip-Highway** (`[L -> M -> D -> S] × 4 + [L_4 -> M_4 -> L_5]` pairing passive `2×2` ZDF `TPT-SVF`, contractive `4×4` mixers, `1D` `ParaLRU` ballistics, clamped `AlgADAA1(4096)` + `C²` wavefolder, and coupled zero-delay post-`S_3` speaker/cabinet modal tails), a unified **`1×` Temporal Delay Bus `T`** (`[16, 32, 48, 64]` continuous-lag damped reflections + `[1, 2, 3, 4]` modulated/feedback quads + Schroeder FDN + unitary freeze with $\tau \ge 4.0$ causal return), and a unified Arena 0 **`3 kHz` `ControlBus`** (`AFARS`).
- **Distill Heavy Offline SPICE & Studio Chains into Constant-Time VM Programs:** Tone creators and OEM engineers can run an uncompromised offline SPICE/WDF circuit solver or a `10`-plugin DAW mastering/effect chain against DNAM's test signal and distill the entire system—knobs, switches, sustain pedals, and cross-stage loading included—into a pure-data Layer 0 `.dnam-bin` (`15,552–35,264 B`) executable inside a suite-agile post-quantum signed `.dnam` (`v5.0`) container executing in deterministic `O(1)` runtime cost on the fixed `#![no_std]` `SonaVm` within `REQ-6.1` embedded ceilings (`≤ 1,190–8,333 ns` per stereo frame on `1× RK3582 Cortex-A76` @ `80%` cap, `4,032–20,480 B` hot working set inside `64 KiB` L1D) and **zero firmware code changes**.

For the complete technical breakdown—including per-plugin LV2 dispatch, `2×` mono-to-stereo duplication, `4–6×` multi-plugin full-rig chaining, `64 KiB` L1D residency on the Rockchip RK3582, 7-kernel `32-bit WebGPU` + Host-`f64` `[30, 58, 114, 226]` Block-Triangular `VarPro` training, and suite-agile post-quantum provenance—see [ADR-0030](docs/adr/0030-sona-v5-seven-atom-interleaved-architecture.md), [ADR-0031](docs/adr/0031-suite-agile-post-quantum-container-security.md), [ADR-0022](docs/adr/0022-sona-state-space-operator-and-webgpu-architecture.md), the [SONA Architecture Overview](docs/specs/architecture/sona_architecture.md#22-hardware--dsp-benchmark-summary), and [System Goals & Requirements](docs/requirements/system_goals_and_requirements.md).

---

## 3. One File, Four Quality Tiers (`Lite` ⊂ `Full` ⊂ `Pro` ⊂ `Ultra`)

Instead of forcing tone creators to train and distribute separate "feather", "lite", and "standard" files, DNAM trains all four `SONA v5.0` tiers together in a single run and packs them into one `v5.0` `.dnam` file:

| Tier | Where It Shines | Perceptual Quality Standard (`8-Domain UATT`) | `REQ-6.1` Embedded Budget (`1× RK3582 Cortex-A76` + LV2 @ 80% RT Cap) | `SONA` `v5.0` Target Tier Envelope (`48 kHz` Stereo, Compile-Time `const`) |
| :--- | :--- | :--- | :--- | :--- |
| **`Lite`** | High-density live pedalboards & instant web browser previews | `8-Domain UATT` live & web preview profile (`30`-col `VarPro`) | **`≥ 14×` serial/core** (`≥ 28×` on `2× A76`, `≤ 1,190 ns`/sample) | `1` 7-atom strip (`8` stereo lanes, `24` biquads/ch) @ `2×` Live OS; `16` `1×` `T` reflections + `1` `T` quad; `4,032 B` (`≤ 4,608 B`) hot L1D / `15,552 B` arena (target `≤ 1,000 ns` A76) |
| **`Full`** | Default stage performance & zero-latency DAW tracking | `8-Domain UATT` stage & zero-latency tracking profile (`58`-col `VarPro`) | **`≥ 8×` serial/core** (`≥ 16×` on `2× A76`, `≤ 2,083 ns`/sample) | `2` 7-atom strips (`16` stereo lanes, `48` biquads/ch) @ `2×` Live OS; `32` `1×` `T` reflections + `2` `T` quads + `8` Schroeder; `6,528 B` (`≤ 8,192 B`) hot L1D / `18,624 B` arena (target `≤ 1,800 ns` A76) |
| **`Pro`** | Critical studio mixing, solo stems & reference monitoring | `8-Domain UATT` studio mixing & reference profile (`114`-col `VarPro`) | **`≥ 4×` serial/core** (`≥ 8×` on `2× A76`, `≤ 4,166 ns`/sample) | `4` 7-atom strips (`32` stereo lanes, `96` biquads/ch) @ `2×` Live / `4×` Master OS; `48` `1×` `T` reflections + `3` `T` quads + `12` Schroeder; `11,520 B` (`≤ 16,384 B`) hot L1D / `24,320 B` arena (target `≤ 3,600 ns` A76) |
| **`Ultra`** | Archival studio reference & automatic `4×` oversampled DAW offline bounce | `8-Domain UATT` archival & `4×` master bounce profile (`226`-col `VarPro`) | **`≥ 2×` serial/core** (`≥ 4×` on `2× A76`, `≤ 8,333 ns`/sample) | `8` 7-atom strips (`64` stereo lanes, `192` biquads/ch) @ `2×` Live / `4×` Master OS; `64` `1×` `T` reflections + `4` `T` quads + `16` Schroeder; `20,480 B` (`≤ 32,768 B`) hot L1D / `35,264 B` arena (target `≤ 7,200 ns` A76) |

- **Embedded Pedalboard Sizing (`Rockchip RK3582 / Cortex-A76`):** Embedded `REQ-6.1` budgets above account for LV2 plugin host dispatch, atom/tempo port parsing, multi-instance L1D $\to$ L2 cache pressure across `64–128` sample buffers, and a `20%` real-time OS/interrupt safety reserve (`80%` audio utilization cap). Compile-time `const` tier shapes (`4,032 / 6,528 / 11,520 / 20,480 B` hot working sets) lock `16 × Lite = 63.0 KiB ≤ 64 KiB` L1D so every saved cycle is reinvested into perceptual fidelity. See [Hardware & DSP Benchmark Summary](docs/specs/architecture/sona_architecture.md#22-hardware--dsp-benchmark-summary) for the full estimation model.
- **Perceptual Quality Certification (`8-Domain UATT`):** Every model is evaluated across eight psychoacoustic domains—minimum-phase ERBlet tone, 5-view waveshape/skew, envelope dynamics, AM/bispectral modulation, pitch motion, stereo coherence, repeatability-gated phase lock, and Zwicker aliasing/masking bounds—against your audio interface's measured repeatability and noise floor so upper-harmonic detail and quiet decay tails are never masked by low-end energy, training past tier floors to diminishing returns. See the [Psychoacoustic Quality Standard](docs/specs/architecture/psychoacoustic_quality_and_tiers.md).
- **Consistent Volume & Phase:** Models are automatically calibrated to unity gain at their default knob positions, maintain `0.00 dB` loudness matching when switching between `Lite`, `Full`, `Pro`, and `Ultra`, and automatically correct phase-inverting hardware circuits when blending wet/dry signals in parallel.

---

## 4. How Capturing, Training & Playing Works

> [!NOTE]
> **Project Status:** DNAM implements **`SONA v5.0`** (`[1, 2, 4, 8]` 7-Atom Strip-Highway, unified `1×` delay bus `T`, `8-Domain UATT` perceptual certification, suite-agile post-quantum provenance, and the 3-Layer `v5.0` `.dnam-bin` / `.dnam` / `.dnam-proj` container stack) across `dnam-kernels`, `dnam-vm`, `dnam-engine`, `dnam-train`, `dnam-capture`, `@dnam-project/dnam`, `@dnam-project/ui`, and `@dnam-project/studio`. **DAW Plugins**, **Web Studio**, and the **Creator Marketplace** are in active development.

```mermaid
flowchart LR
    Step1["1. Calibrate Interface<br/>Loopback latency, jitter<br/>& reference level check"]
    Step2["2. Capture Gear<br/>Co-designed test signal<br/>or your own dry/wet audio"]
    Step3["3. Train & Expand<br/>Single-run 4-tier fit<br/>+ .dnam-proj Capture Vault"]
    Step4["4. Play & Share<br/>Hardware pedals, DAWs,<br/>web players & storefronts"]

    Step1 --> Step2 --> Step3 --> Step4
```

1. **Calibrate Your Audio Interface:** A guided two-step check measures your interface's loopback latency (down to sub-sample accuracy), noise floor, and analog reference level so your captured model responds to input levels just like the real hardware.
2. **Capture One Setting or a Full Panel:** Send DNAM's co-designed excitation signal through your pedal, amp, or full rig (recording automatically extends if a long reverb or delay tail is still ringing out), or bring your own custom dry/wet recordings. DNAM does not rely on knob-name guesswork, so unmarked gear and black-box full rigs work out of the box.
3. **Train Once, Edit Your Capture Vault Anytime:** Training produces a portable `.dnam-proj` Capture Vault alongside a signed `.dnam` model (with an embedded `.dnam-bin` executable spanning all four tiers). If you decide later to capture a `Bright` switch or add more `Gain` positions, you can add, toggle, or replace captures directly inside `.dnam-proj` in milliseconds—locally or in the cloud—without retraining from scratch or shifting your already-captured tones.
4. **Play, Audition & Publish:** Load `.dnam` models into compatible hardware pedalboards, desktop apps, or browser players. Tone creators can sign their models for verifiable attribution, generate lightweight `.dnam-prev` audition files for web storefronts, and optionally enable buyer watermarking and hardware device authorization.

---

## 5. Ecosystem, SDKs & Hardware Integration

DNAM is designed to run anywhere audio lives—from bare-metal embedded DSP boards to desktop DAWs, studio tools, and web browsers:

| Component | Package | What It Provides | Documentation |
| :--- | :--- | :--- | :--- |
| **Shared `#![no_std]` `32-bit` DSP Kernels** | `dnam-kernels` (Rust) | Single-source `#![no_std]`, `#![forbid(unsafe_code)]` `32-bit` `SONA v5.0` primitives (`TPT-SVF`, contractive `4×4 M`, `1D ParaLRU` + `UnifiedLogKneeVca`, `AlgADAA1(4096)`, `1× T` reflections & quads, `Op-P` `H1`/`T1+`, `PooledBusQ`, `i32` Ozaki, `StereoVec8`, `const_eval`) shared across CPU SIMD and AOT `WGSL` shaders. | [`packages/kernels/README.md`](packages/kernels/README.md) |
| **Pure `2×2` `#![no_std]` Audio DSP VM** | `dnam-vm` (Rust) | Zero-allocation `#![no_std]` real-time `SonaVm` executing Layer 0 `.dnam-bin` (`DNBN` `v5.0`, `15,552–35,264 B`) programs in `64 KiB` L1D resident footprints (`4,032–20,480 B`) across `ARM64 NEON`, `ARM SVE2`, `ARM SME`, `x86_64 SSE2/SSE4.2/AVX2`, and `WASM SIMD128` (`REQ-6.1` `14×/8×/4×/2×` Cortex-A76; zero `FDIV`/`FSQRT`/`libm`). | [`packages/vm/README.md`](packages/vm/README.md) |
| **Embedded & Native Engine Shell** | `dnam-engine` (Rust / C ABI) | Outer `.dnam` / `.dnam-seal` / `.dnam-prev` (`v5.0`) shell, 8-Port Patchbay (`4CM`, `DirectDry` `WDW`), suite-agile post-quantum DRM (SLH-DSA, RFC 10073 ML-DSA-87 + P-384, ML-KEM-1024 + P-384 HPKE + ChaCha20-Poly1305), Tardos + `SO(4)`/`SO(8)` watermarking, lock-free SPSC control ring, `DNPR` telemetry seqlock, and C-ABI host wrapper over `SonaVm`. | [`packages/engine/README.md`](packages/engine/README.md) |
| **`SONA` GPU + `VarPro` Trainer Core** | `dnam-train` (Rust) | Pure-Rust 7-kernel `32-bit WebGPU` (`≤ 4,096 B` SRAM, `i32` Ozaki reductions) + Host-`f64` `[30, 58, 114, 226]` Block-Triangular `VarPro` / `8-Domain UATT` solver, shared `SonaVm` CPU exactness pass, `.dnam-bin` emitter, and 3-Phase control-space auditing. | [`packages/train/README.md`](packages/train/README.md) |
| **WebAudio & Node.js SDK** | `@dnam-project/dnam` | TypeScript SDK providing a real-time browser `AudioWorklet` (`WASM SIMD128`), optional `navigator.gpu` (`32-bit WebGPU`) training driver, and native Node.js `N-API` runtime for `v5.0` `.dnam-bin` / `.dnam` models, previews, and desktop apps. | [`packages/js/README.md`](packages/js/README.md) |
| **Capture Workflow & `.dnam-proj` Vault** | `dnam-capture` | Hardware calibration, sub-sample alignment, 5-bit-depth WAV I/O, non-destructive `.dnam-proj` (`v5.0` `DNPJ`) Capture Vault editing with `2.0–2.5 s` `fp32` capsules, and orchestration over `dnam-engine` + `dnam-train`. | [`packages/capture/README.md`](packages/capture/README.md) |
| **Desktop Studio** | `@dnam-project/studio` | Native Tauri v2 Desktop Studio for hardware calibration, `.dnam-proj` Capture Vault workflows, container auditing, offline bounce rendering, and live playing. | [`packages/studio/README.md`](packages/studio/README.md) |
| **Audio UI Design System** | `@dnam-project/ui` | Shared React 19 component library featuring rotary knobs, switches, and real-time spectrum, transfer-curve, modal-resonance, and `8-Domain UATT` visualizers. | [`packages/ui/README.md`](packages/ui/README.md) |
| **Specifications & Architecture** | `docs/` | Complete system requirements, `8-Domain UATT` psychoacoustic quality standards, `SONA v5.0` 7-atom DSP specifications (`ADR-0030`), 3-layer `.dnam-bin` / `.dnam` / `.dnam-proj` `zerocopy` container formats, and suite-agile post-quantum security (`ADR-0031`). | [`docs/index.md`](docs/index.md) |

---

## 6. Contributing & License

Interested in building DNAM from source or contributing to the engine, capture engine, SDKs, or Studio?
- **Developer Setup & Tooling (`mise` + `moon`):** See [`CONTRIBUTING.md`](CONTRIBUTING.md) for toolchain installation, Studio dev server commands, and test/benchmark workflows.
- **Specification & Documentation Guide:** See [`docs/index.md`](docs/index.md) and [`docs/CONTRIBUTING.md`](docs/CONTRIBUTING.md).
- **Contributor License Agreement:** All commits must be signed off (`git commit -s`) under [`CLA.md`](CLA.md).

Licensed under the [DNAM Source-Available & Branding License 1.0.0 (`LICENSE`)](LICENSE):
- **Free for Musicians & Tone Creators:** Capture, train, play, and share `.dnam` models freely. Creators retain full ownership of the `.dnam` models they train and may freely publish or sell their own first-party models directly (for example via their own website, Gumroad, Shopify, Bandcamp, or Patreon, or bundled with compliant hardware/plugins).
- **Hardware & Closed-Source Plugin Linking Allowed:** Hardware manufacturers and plugin developers may link `dnam-engine` (`packages/engine`, `packages/js`) into commercial hardware firmware and closed-source audio plugins without open-sourcing their own host or plugin code.
- **Mandatory DNAM Branding, Format & Provenance Integrity:** Products linking `dnam-engine` or loading `.dnam` models must retain user-facing **"DNAM"** ("Dynamic Neural Audio Modeler" / **"Powered by DNAM"**) branding, unmodified `.dnam` container compatibility, and intact cryptographic signatures, device authorization, and buyer watermarks (no white-labeling or DRM/watermark circumvention).
- **No Unlicensed Marketplaces, Hosted Cloud Training, or Bulk Distillation:** Repackaging the standalone Desktop Studio (`packages/studio`), UI library (`packages/ui`), or capture/training engine (`packages/capture`), offering third-party hosted cloud training-as-a-service, operating an unlicensed multi-vendor `.dnam` model marketplace or aggregation hub, or bulk-distilling third-party `.dnam` models into competing formats is prohibited without a commercial license.

For bespoke OEM, marketplace, cloud-training, or commercial licensing inquiries, contact **Peter Nguyen** (<peter@phn.dev>).

