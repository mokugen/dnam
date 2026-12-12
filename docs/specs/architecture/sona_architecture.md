---
id: spec.arch.sona
title: "State-Space Operator Neural Architecture (SONA) System Overview"
status: canonical
version: "5.0.0"
domain: architecture
rule_prefixes:
  - "r[arch."
requirements:
  - REQ-1.1
  - REQ-1.2
  - REQ-1.3
  - REQ-1.4
  - REQ-1.5
  - REQ-1.9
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
  - REQ-7.4
  - REQ-8.5
adrs:
  - ADR-0015
  - ADR-0019
  - ADR-0020
  - ADR-0022
  - ADR-0026
  - ADR-0027
  - ADR-0030
---

# State-Space Operator Neural Architecture (SONA) System Overview

This specification defines the State-Space Operator Neural Architecture (SONA v5.0) for **Dynamic Neural Audio Modeler (DNAM)** across its portable 32-bit operator library, deterministic zero-allocation DSP virtual machine, compiled GPU compute shaders, unified client runtime, and constructive residual-boosting plus differentiable hypernetwork solver.

SONA v5.0 unifies analog, digital, and acoustic hardware inside a pure 2-in / 2-out DSP virtual machine running unconditionally at host rate `f_{s,vm} == f_{s,host}` across 44.1–384 kHz. Its complete seven-atom physical basis pairs four homogeneous per-cell stream atoms (L, M, D, S) executed in fixed `[L -> M -> D -> S] × 4 + L_4` order over 8-lane stereo strips (4 left plus 4 right lanes per strip, scaled by pure 2× doubling at 1, 2, 4, or 8 strips) with three shared stage-addressable pooled bus atoms (T, P, Q).

Downstream acoustic modeling unifies early reflection FIR (`T_dense`, 32..128 monic taps for `k >= 1`), All-Pass-Chained zero-delay-feedback TPT-SVF orthonormal modal resonators (`L_modal`, 8..32 biquads), and cascaded early reflections plus spatial modulation (`T_sparse`, 8..32 early reflections plus 1..4 modulated delay quads and up to 16 Schroeder stages) inside one pooled temporal bus T across Node 0, Node 1, and Node 2, driven by a unified Arena 0 D = 16 ControlBus GRA (81 targets).

A unified runtime spans web, desktop, and DAW plugin hosts alongside asynchronous off-main-thread Web Workers and deterministic multi-core CPU/WebGPU training workers (`REQ-4.3`), cleanly decoupled from the lean 4,032 B Lite hot L1D real-time audio-thread VM (`REQ-6.1`).

For implementation-agnostic requirements, see [system_goals_and_requirements.md](../../requirements/system_goals_and_requirements.md). For psychoacoustic quality tiers, see [psychoacoustic_quality_and_tiers.md](psychoacoustic_quality_and_tiers.md). For architectural rationales and trade-offs, see [ADR-0030](../../adr/0030-sona-v5-seven-atom-interleaved-architecture.md), [ADR-0026](../../adr/0026-core-only-multirate-offline-and-crossbar-latency-invariance.md), [ADR-0027](../../adr/0027-min-phase-erblet-uatt-metrics-and-advisory-fidelity.md), [ADR-0022](../../adr/0022-sona-state-space-operator-and-webgpu-architecture.md), [ADR-0015](../../adr/0015-realtime-host-concurrency-spsc-and-telemetry-seqlock.md), [ADR-0019](../../adr/0019-simd-kernel-architecture-and-realtime-execution-optimizations.md), and [ADR-0020](../../adr/0020-modular-monorepo-and-dnam-proj-container.md).

---

## 1. Executive Summary & Core Architectural Pillars

### 1.1 Four Foundational Pillars of SONA

SONA v5.0 establishes four foundational pillars across seven-atom real-time audio execution, unified Arena 0 `ControlBus` (`GRA`) modulation, continuous-time 64-byte-aligned v5.0 binary containers, and four-pillar constructive residual-boosting plus end-to-end differentiable `GRA(u)` training.

#### 1.1.1 Pillar 1: Dual-Space Factored Control Architecture

`r[arch.pillars.dual-space-control]`

SONA factors unified Arena 0 ControlBus GRA latent trajectories (`z_stage[0..16]`, unrotated `z_head[0..8]`, `g_strip[0..8]`, `op_t_q[0..16]`, and 7-atom `stage_targets[0..32]` plus `slot31_r`) and single cold half-precision `W_ro_head[8][2][24]` subspace coordinates from shared StarCenter trajectories to enable < 0.2 ms STAT and < 10 ms GRAS non-destructive Capture Vault stem editing per [iterative_resume_and_caching.md §1.2](../training/iterative_resume_and_caching.md#12-two-path-vault-editing--dependency-digests).

#### 1.1.2 Pillar 2: Unified Self-Similar Dual-Rate Control Plane (`ControlBus` `GRA`)

`r[arch.pillars.dual-rate-plane]`

ControlBus GRA executes at 4-frame aligned cadence `K_ctrl(f_{s,vm}) = 4 * max(2, round(f_{s,vm} / 12_000.0))` across 44.1–384 kHz (`K_ctrl = 16` at 44.1/48 kHz, `K_ctrl = 128` at 352.8/384 kHz, `gcd(K_ctrl, 4) = 4`), ramping 81 targets (packed as 84 floats = 21 × 4-lane vectors) via 4-frame micro-ramps (`alpha_chunk = 4.0 / K_ctrl`) while skipping with zero static MACs when idle.

Across sample rates and render modes, the VM locks the perimeter (Node 0, Node 2, T, Q, and ControlBus) unconditionally to host rate $f_{s,\mathrm{vm}} = f_{s,\mathrm{host}}$ (44.1–384 kHz) with $\rho_{\mathrm{vm}} = 48000 / f_{s,\mathrm{vm}}$, while only pooled bus P and the homogeneous `[L -> M -> D -> S] × 4 + L_4` strips switch between Live and Master core oversampling.

All four tiers (Lite, Full, Pro, Ultra) evaluate `CoreOversampler` with $M_{\mathrm{core}} = \min(M_{\mathrm{target}}, \lfloor 384000.0 / f_{s,\mathrm{host}} \rfloor)$ (`M_target = 2` in Live, `M_target = 4` in Master), giving $f_{s,\mathrm{core}} = M_{\mathrm{core}} f_{s,\mathrm{vm}} \le 384{,}000.0$ and $\rho_{\mathrm{core}} = 48000 / f_{s,\mathrm{core}}$.

Cold load hydrates continuous-time wire parameters once for the active host rate: L and `L_modal` cutoff tangents $g_{\mathrm{host}} = \tan(\pi f_c / f_{s,\mathrm{core}})$ and damping $k$, D decay poles $1 - e^{-1/(\tau f_{s,\mathrm{core}})}$, `T_sparse` fractional lags and Schroeder delays across 44.1–384 kHz, cold Kaiser polyphase `T_dense` taps through 8× (352.8–384 kHz, up to 1,024 cold taps), and P/Q phase increments.

Each `K_ctrl` tick updates the unified Arena 0 D = 16 ControlBus GRA (`deg <= 3` cubic Lobatto + fail-closed `GRA_MAX_XI = 64`), Log-u8 inertia slew, 4× Q0.192 skewed LFOs with live TSYN lock, stereo-symmetric D0 envelope feedback `q_env[0..4]`, and 4-frame micro-ramp targets ([router_and_crossbar_topology.md](../dsp/router_and_crossbar_topology.md)), with Master delaying core snapshots through a rate-aware 3- or 2-microchunk cold delay ring.

#### 1.1.3 Pillar 3: Unified All-Tier Arena 0 `D = 16` `ControlBus`

`r[arch.pillars.cp1-projections]`

SONA v5.0 supports $P \in [0, 16]$ physical controls with cubic Lobatto basis (`deg = min(lobatto_degree, 3)`, `GRA_MAX_XI = 64` fail-closed), unified D = 16, H = 16, M = 16, R = 8 ControlBus weights, TSYN tempo tables, and binary32 base `W_ro` (192 B per strip) stored inside Layer 0 Arena 0 per [dnam_binary_format.md](../containers/dnam_binary_format.md).

Because the entire D = 16 ControlBus resides in Arena 0 across all four tiers (Lite, Full, Pro, Ultra), lossless prefix truncation to Lite (`REQ-5.6`) preserves 100% of 16-knob control rank with zero overflow streams. At every 3 kHz microchunk hoist, `z_stage[0..16]` projects per `(cell, lane)` directly into strip registers at 0 B extra 48 kHz hot state, while `O(P + M)` convex-hull BIBO certification (< 5 µs) bounds all 81 emitted targets ([parametric_control_bus.md §2.3](../dsp/parametric_control_bus.md#23-unified-arena-0-controlbus-v5-latent-scaling)).

#### 1.1.4 Pillar 4: Universal Trainable & Data-Programmable Black-Box Runtime (`REQ-1.9`)

`r[arch.pillars.universal-black-box]`

Every SONA v5.0 tier executes a fixed, unconditional 2-in / 2-out mathematical basis parameterized strictly by learned weights, with zero white-box sub-circuits, zero hardcoded crossover frequencies, and zero conditional stage-bypass flags.

Signal flow passes through Node 0 (pre-core pooled T and Q tap/inject), `CoreOversampler` (Live 2× `HB31_LIVE` up + `DECIM47_LIVE` down, Master 4× `HB63+z^-1+HB23` up + `DECIM63_MASTER` down, or 1× 3-tap sharpener at 352.8..384 kHz), pooled bus P clocked post-upsampler at `f_{s,core}`, and 1, 2, 4, or 8 homogeneous `[L -> M -> D -> S] × 4 + L_4` strips with symmetrical mid-strip Node 1 T crossing (`tau_fb >= 64`) between Cells 1 and 2.

Each strip enters via voltage-normalized Mid/Side projection `x_{0,L/R} = w_{in,mid}[4] * u_mid ± w_{in,side}[4] * u_side` (0.000000 ULP 1→1, 1→2, and centered 2→2 parity per `REQ-7.4`), emits 24 orthogonal `[LP, BP, HP]` features through binary32 `W_ro_L/R[24]` and `g_strip[0..8]` into 2Ch/1Ch downsampling, and drives Node 2 cabinet and room synthesis: `s_cab = (I + T_dense + L_modal) * s_core + G_di * u_1x[n - PDC]` followed by `y_out = s_cab + (T_sparse_ER + T_sparse_Mod + Q_post_delta) * s_cab`.

### 1.2 The SONA Architectural Breakthrough

```mermaid
flowchart LR
    In["Host 2x2 L/R (or 1x1 Mono Fast Path)"] --> Node0["Node 0: Pre-Core Pooled T & Q (36 B ZOH/Crush) Tap/Inject"]
    Node0 --> Up["CoreOversampler Up (Live 2x HB31_LIVE / Master 4x HB63+z^-1+HB23 / 1x Bypass)"]
    Up --> BusP["Pooled Atom P (328 B Hilbert/T1Plus/Phasor @ f_s,core, 0-Samp Skew)"]

    subgraph Core ["Homogeneous [L -> M -> D -> S] x 4 + L_4 Strips ([1, 2, 4, 8] Pure 2x Doubling, 0-ULP Lower-Tier Invariance)"]
        C0["Cell 0: L0 -> M0 -> D0 (LogKneeVCA/Gate + P->D AM + Stereo q_env) -> S0 (+0.25)"]
        C1["Cell 1: L1 (e0 & P->L LTV) -> M1 -> D1 -> S1 (+0.50)"]
        Node1["Node 1: Symmetrical Mid-Strip Pooled Bus T (tau_fb >= 64, Gated 2Ch HB m_core<->1x)"]
        C2["Cell 2: L2 (12 Orth Taps -> Binomial [1,2,1]/4 or [1,4,6,4,1]/16) -> M2 -> D2 -> S2 (+0.75)"]
        C3["Cell 3: L3 (e2 & P->L LTV) -> M3 -> D3 -> S3 (+1.00; z^-1@4x + Box2) -> L4 (12 Orth Taps, 0 Completion)"]
        C0 --> C1 --> Node1 --> C2 --> C3
    end

    BusP --> Core
    BusP -. "Shared P Carrier Mod (P -> L, P -> D, sub0 -> T) + Arena 0 D=16 ControlBus (Per-Lane z_stage[16], 81 Targets)" .-> Core
    Core --> Wro["f32 W_ro_L[24] / W_ro_R[24] + g_strip[0..8] -> DECIM47/DECIM63/Sharp3 (PDC: 20/20/3 Live, 38/32/3 Master)"]
    Wro --> Cab["Node 2 Cabinet & Dry Center (WDW PreSpatialCore): s_cab = (I + T_dense[32..128] + L_modal[8..32 AP-SVF]) * s_core + G_di * u_1x[n - PDC]"]
    Cab --> TermTL["Node 2 Room & Spatial Wet Stage: s_cab + (T_sparse_ER[8..32] + T_sparse_Mod[1..4] + Q_post_delta) * s_cab"]
    TermTL --> Out["Zero-DC & 1e9 Safety Out -> Host 2x2"]
```

Four serial S_c stages sum naturally to +1.000000 exact integer host sample at m_core in {2, 4} (+2.000000 at m_core == 1), aligning L_4's 12 taps directly on an integer sample boundary while aligning L_2's 12 taps via binomial `[1, 2, 1]/4` in 1×/2× (+0 B hot strip state) and `[1, 4, 6, 4, 1]/16` in Master 4× (cold state) to match L_4's exact sinc droop.

Rate-bracketed sinc-equalized decimation pairs `HB31_LIVE` up + 47-tap `DECIM47_LIVE` down (488 B 2Ch hot state + 16 B 1× sharpener) with Master `HB63+z^-1+HB23+Box2` + 63-tap `DECIM63_MASTER` and a 3-tap 352.8..384 kHz sharpener, locking exact integer PDC = 20 / 20 / 3 (Live) and 38 / 32 / 3 (Master) with <= 0.04 dB < 0.06 dB single-weight active-strip 0..20 kHz passband parity across all 8 standard sample rates (44.1..384 kHz, `REQ-5.5`).

Pooled bus P (328 B shared once) clocks post-upsampler at `f_{s,core}` via exact bit-shift `inc_core = inc_1x >> log2(m_core)` with `sub == 0` TSYN beat-phase relock synchronized to 1× T and ControlBus `q2`, delivering 0-ULP Live ↔ Master ↔ 384 kHz LFO phase parity.

Meanwhile, the single-source 32-bit portable operator library compiles identically to CPU vector targets and ahead-of-time GPU compute shaders requiring strictly <= 4,096 B workgroup shared memory (4,096 B fused L+M 2×2 Blelloch scan and 2,064 B fused D+S 1-D scan + pointwise epilogue, 3.75× below the 15,360 B `REQ-4.2` ceiling).

#### Dual-Rate (48 kHz Audio vs. 3 kHz Control) SONA Execution Lifecycle

`r[arch.lifecycle.dual-rate]`

Host parameter updates apply at the control boundary in timestamp order, with DAW automation taking precedence over live Studio or MIDI events on exact-timestamp ties per [parametric_control_bus.md](../dsp/parametric_control_bus.md):

```mermaid
sequenceDiagram
    autonumber
    participant Host as Host Engine Shell (8-Port 4CM/WDW Patchbay)
    participant CtrlM as ControlBus Modulators (D0 q_env[0..4] & 4x Q0.192 LFOs)
    participant CtrlN as Arena 0 D=16 ControlBus GRA (81 Targets)
    participant Audio as Pure 2x2 VM (Node 0, HB31/Master, Strips, Pooled T/P/Q)

    Host->>CtrlM: Latch stereo-symmetric D0 q_env[0..4] at K_ctrl (16 @ 44.1/48k)
    CtrlM->>CtrlM: Advance 4x Q0.192 LFOs (Log-u8 inertia + TSYN lock) & q2
    CtrlM->>CtrlN: Assemble cubic Lobatto basis (deg <= 3, GRA_MAX_XI = 64)
    alt Controls dirty, TSYN active, or modulators active
        CtrlN->>CtrlN: Evaluate SwiGLU + Pade-[1/1] + anchored 1.5-Entmax + O(P+M) BIBO
        CtrlN->>Audio: Emit stage_targets(32), slot31_r, z_stage(16), z_head(8), g_strip(8), op_t_q(16)
    end
    loop Per 4-frame microchunk at f_s,vm == f_s,host (1-frame peel on remainder)
        Audio->>Audio: Step 4-frame micro-ramp & hoist per-(cell, lane) z_stage[16] into strip registers
        Host->>Audio: Node 0 (T & Q) -> CoreOversampler Up (2Ch/1Ch) -> Pooled P @ f_s,core
        Audio->>Audio: Strip-Major [L -> M -> D -> S] x 4 + L_4 (Node 1 T @ tau_fb >= 64) -> f32 W_ro -> Down
        Audio->>Audio: Node 2 s_cab = (I + T_dense + L_modal)*s_core + G_di*u_1x[n-PDC] -> T_sparse + Q_post -> Out
    end
```

Cold init and `reset()` zero dynamic modulators and `env_states`, set `lfo_phasors` to unit identity, evaluate `GRA` with skewed identity `q2` and zeroed `q_env[0..4]`, pre-fill the rate-aware `Master` cold control delay ring (3 microchunks at 4×, 2 microchunks at 2×), and snap `current_targets = target_values` ahead of frame 0:

```text
lfo_phases_q192 = [[0; 3]; 4],  lfo_phasors = [[1.0, 0.0]; 4],  rate_delta_state = [0.0; 4],  q_env = [0.0; 4]
ctrl_sub_counter = 0,  sample_tick = 0,  current_targets = target_values,  deltas = [0.0; 84]
```

At frame 0 and every `ctrl_sub_counter == 0` (`K_ctrl = 4 * max(2, round(f_{s,vm} / 12_000.0))` giving 16 at 44.1/48 kHz and 128 at 352.8/384 kHz), Arena 0 `ControlBus` runs `GRA` deterministically when active (zero static MACs when idle), feeding 4-frame micro-ramps (`alpha_chunk = 4.0 / K_ctrl`).

Callbacks enter 4-frame micro-chunks strictly when `(sample_tick & 3) == 0 && rem_frames >= 4 && rem_tick >= 4`, executing strip-major register-pinned loops across all `4 * m_core` subsamples (8 in Live 2×, 16 in Master 4×) for 0-ULP split invariance (`process(1) == process(16)`). For `1 -> 1` mono containers (`ms_couple == 0`), the runtime dispatches the 4-lane mono vector path plus 1Ch oversampler with 0-ULP stereo equivalence (`REQ-7.4`).

#### Floating-Point Environment at the Audio Callback

`r[arch.fp.callback-env]`

All block-processing entry points enforce round-to-nearest, ties-to-even (RNE) with non-trapping floating-point exceptions and subnormal protection via a hardware flush-to-zero / denormals-are-zero guard:

| Target Architecture | Hardware & Target Floating-Point Control Policy |
| :--- | :--- |
| `aarch64` | Save `FPCR`, clear rounding-mode bits 23:22 and trap-enable bits 8:12 and 15, set `FZ` bit 24, and set `FIZ` bit 0 when `FEAT_AFP` `AH` bit 1 is set, eliding redundant `FPCR` restoration writes when unchanged. Persistent recursive-state writebacks additionally execute branchless IEEE-754 scrubbing (non-finite `exp == 255 -> +0.0`, subnormals `exp == 0 -> ±0.0`). |
| `x86_64` | Save `MXCSR`, clear rounding-control bits 14:13 and sticky flags 0:5, set `FTZ` bit 15, `DAZ` bit 6, and exception masks 7:12, and restore `MXCSR` on exit. Persistent recursive-state writebacks additionally execute branchless IEEE-754 scrubbing (non-finite `exp == 255 -> +0.0`, subnormals `exp == 0 -> ±0.0`). |
| **WebAssembly / Portable** | Standard WebAssembly enforces RNE with gradual underflow; apply unconditional branchless 4-lane vector IEEE-754 scrubbing (non-finite `exp == 255 -> +0.0`, subnormals `exp == 0 -> ±0.0`) on persistent recursive writebacks while preserving signs and normal values. |

#### Finite-Precision Range and Saturation Policy

`r[arch.fp.range-saturation]`

Every certified model guarantees an unclipped operating envelope of at least ±100.0 (+40 dBFS peak) simultaneously on all active audio inputs (REQ-7.1), and finite output/state safety for all finite 32-bit float inputs via the ±1e9 (`S = 1,000,000,000.0`) and binary16 (±65,504.0) safety guards (REQ-7.2):

| Bit | Event Flag (`overflow_or_saturation_flags`) | Condition |
| :---: | :--- | :--- |
| 0 | `INPUT_SATURATED` | A processed audio input exceeded the ±1e9 safety ceiling. |
| 1 | `FP16_SATURATED` | A finite delay write exceeded ±65,504.0 (`0x7BFF` / `0xFBFF`). |
| 2 | `INTERNAL_SATURATED` | An intermediate or recursive-state safety guard clamped a value to ±1e9. |
| 3 | `OUTPUT_SATURATED` | The processed output guard clamped a value to ±1e9. |
| 4 | `OUTSIDE_CERTIFIED_INPUT` | An input exceeded the model's certified input envelope (> ±100.0). |
| 5 | `INVALID_NONFINITE` | A non-finite external sample, control, or parameter was detected and rejected. |

#### Wait-Free Telemetry Seqlock & Real-Time Host Concurrency

`r[arch.telemetry.seqlock-publication]`

Real-time host wrappers ([ADR-0015](../../adr/0015-realtime-host-concurrency-spsc-and-telemetry-seqlock.md)) decouple audio rendering callbacks from concurrent UI, MIDI, Studio, and host control and telemetry threads using lock-free, allocation-free concurrency primitives.

The telemetry writer packs the telemetry snapshot into a 64-byte-aligned array of 29 atomic 64-bit words guarded by a monotonic sequence counter, setting the counter odd before relaxed stores and publishing the even increment with release ordering on completion.

Lock-free telemetry readers acquire the leading sequence word, copy the 29 words, issue an acquire fence, and verify unchanged sequence counters with bounded retry and last-good fallback without locking the audio engine.

The host engine wrapper drains the triple-lane lock-free ring buffer (`ref[dsp.ctrl.op-m.spsc-ingress]`) at the start of each host sub-block (default 512 frames ≈ 10.67 ms at 48 kHz) using pre-warmed non-blocking locks and publishes telemetry at sub-block exit.

Lock-free sequence-locked engine hot-swap stages replacement engines in a non-real-time pending slot, polls non-blockingly on the audio thread without blocking or allocating, and moves displaced engine working sets into an 8-slot retirement array reclaimed off the audio thread.

### 1.3 Universal Zero-FDIV Seven-Atom Operator Basis

`r[arch.operators.tri-kernel]`

Every analog, digital, and acoustic circuit in the audio production domain is spanned by SONA v5.0's seven orthogonal 32-bit portable atoms—four homogeneous stream atoms (`L`, `M`, `D`, `S`) plus three shared pooled bus atoms (`T`, `P`, `Q`)—compiled identically across CPU SIMD and GPU compute shaders:

| Atom | Kind | Single Mathematical Responsibility | Hot State | Fractional Delay | GPU Scan / Cost |
| :--- | :---: | :--- | :---: | :---: | :--- |
| **`L`** | Stream | Linear Frequency & Phase Shaping: passive 2×2 ZDF `TPT-SVF` (`L_0..L_4` per strip + `[8, 16, 24, 32]` All-Pass-Chained `L_modal` biquads realizing exact bilinear Kautz orthonormal basis) | 64 B / cell | 0.000 samp | `O(log₂ N)` 2×2 Blelloch (4,096 B fused `L+M`) |
| **`M`** | Stream | Spatial / Band Cross-Lane Mixing: stateless contractive 4×4 lane mixer `M_c` + `ms_couple` stereo cross-feed | 0 B | 0.000 samp | Register epilogue of `L` (0 B extra SRAM) |
| **`D`** | Stream | Bidirectional Envelope, Flux & Bias Dynamics: 1-pole ballistic/signed-flux `e_c`, `stereo_link ∈ [0, 1]`, 0-FDIV `UnifiedLogKneeVca` (compression `slope > 0` & gating `slope < 0`), `P -> D` AM/ring-mod, zero-at-silence `b_dyn * e`, causal `e_c -> L_{c+1}` `(g_oct, k_damp)`, `D_0 -> q_env[0..4]` | 32 B / cell | 0.000 samp | `O(log₂ N)` 1-D scan (2,064 B fused `D+S`) |
| **`S`** | Stream | Complete Static Anti-Aliased Waveshaper: clamped `AlgADAA1(4096, NR3)` + `C²` wavefolder (`wf_mix`, 0 cycles when 0) + zero-DC `g_even` + delay-matched `lin_mix` (`b_0 == 0` `[STAB-ZERO-DC]`) | 64 B / cell | +0.25 @ 2×/4× (+0.50 @ 1×) | Pointwise epilogue of `D` (0 barriers) |
| **`T`** | Pooled Bus | Stage-Addressable Pooled Temporal Bus: shared 1×/inline ring arena serving Node 0 pre-core, Node 1 mid-strip (`tau_fb >= 64` gated 2Ch HB crossing), and Node 2 (`T_dense[32..128]` monic FIR + cascaded `T_sparse_ER[8..32]` + `T_sparse_Mod[1..4]` + `[0, 8, 12, 16]` Schroeder FDN + unitary freeze) | 960 B Lite | `k >= 1` / `tau >= 4` | Wavefront / 1× block scan |
| **`P`** | Pooled Bus | Pooled Phase, Oscillator & Sub-Octave Bus: post-upsampler `H1` Hilbert lattice + `g_trk` LPF + `T1+` sub-octaves + 4× `Q0.32` phasors (`inc_core = inc_1x >> log2(m_core)`, `sub == 0` `TSYN` lock) | 328 B | 0.000 samp | Precomputed 1-D carrier buffer |
| **`Q`** | Pooled Bus | Pooled Clocked ZOH Track-and-Hold & Staircase Quantizer: 4-FMA `C¹` Hermite quantizer + `Q0.32` phase-wrap ZOH routable across Node 0 / Node 2 | 36 B | 0.000 samp | Pointwise / 1-D affine scan |

Each stream atom has an exact continuous identity (`L = I`, `M = I`, `D = I`, `S = +0.25`-sample wire), allowing arbitrary effective signal orders (such as clip before post-EQ and sag, or 24 dB/oct `LR4` crossovers across adjacent cells) to emerge continuously through learned weights without branching.

### 1.4 Self-Similar Dual-Rate Kernel Architecture

`r[arch.operators.self-similar]`

| Operator Group | Audio-Rate Execution (`f_{s,vm}` / `f_{s,core}`) | Control-Plane Execution (`f_{s,vm} / K_ctrl`, 4-Frame Micro-Ramp) | Shared SIMD / GPU Compute Mechanism |
| :--- | :--- | :--- | :--- |
| **Stream Atoms `{L, M, D, S}`** | Homogeneous `[L -> M -> D -> S] × 4 + L_4` strips over 8-lane stereo (or 4-lane mono fast path) at `f_{s,core}`, strip-major register-pinned across `4 * m_core` subsamples | Per-`(cell, lane)` `z_stage[0..16]` hoist at 3 kHz, `g_strip[0..8]`, `stage_targets` (`D` VCA/gate bias, `L` octave/damping) | Fused `L+M` 4,096 B 2×2 Blelloch scan + fused `D+S` 2,064 B 1-D scan + pointwise `AlgADAA1(4096, NR3)` |
| **Pooled Acoustic & Temporal `{T, L_modal}`** | Node 0 / Node 1 (`tau_fb >= 64`) / Node 2 `s_cab = (I + T_dense + L_modal) * s_core + G_di * u_1x[n - PDC]` -> `T_sparse_ER` + `T_sparse_Mod` + Schroeder FDN + unitary freeze at 1× | `op_t_q[0..16]`, `L_modal` 0-FDIV octave/damping shifts, Node 0/1/2 wet + `G_di` dry blend, `slot31_r`, 4× `Q0.192` LFOs + `TSYN` | All-pass-chained ZDF `TPT-SVF` (`u_{j+1} = u_j - 2 k_j v_{BP,j}`), branchless ring masking, Catmull-Rom Horner FMA |
| **Pooled Carrier & Quantizer `{P, Q}`** | `P` (`H1` + `g_trk` + `T1+` + 4× `Q0.32` phasors) post-upsampler at `f_{s,core}`; `Q` (4-FMA Hermite quantizer + `Q0.32` ZOH) at Node 0 / Node 2 | `P` -1/-2 Oct mix, `P -> L` / `P -> D` carrier depth, phasor rate (`sub == 0` `TSYN` lock), `Q` rate & crush bits | Bit-shift `inc_core = inc_1x >> log2(m_core)`, `rsqrt_pos_nr3`, 4-FMA Hermite quantizer |

### 1.5 SIMD Architecture, Lane Packing & Zero-Stall Dispatch

#### 1.5.1 SIMD Lane Packing (AVX2, ARM NEON & WebAssembly SIMD128)

`r[arch.simd.lane-packing]`

SONA v5.0 scales core capacity by pure 2× geometric doubling at 1, 2, 4, or 8 homogeneous strips across Lite, Full, Pro, and Ultra. Each strip executes 8 stereo lanes (4 Left + 4 Right), achieving 100% vector fill on 256-bit `AVX2+FMA` / `SVE2` / `SME` and dual-pipe 128-bit Cortex-A76 NEON / WebAssembly SIMD128, while `1 -> 1` mono containers (`ms_couple == 0`) dispatch the 4-lane mono fast path with 0-ULP stereo parity (`REQ-7.4`):

```text
SONA v5.0 Pure 2x Geometric Strip Hierarchy (Homogeneous [L -> M -> D -> S] x 4 + L_4 Per Strip):
+----------+--------+--------------+------------------+-----------------+----------------------------+
| Tier     | Strips | Stereo Lanes | Convex VarPro D  | Unified [T, L]  | Live 2x Hot L1D vs Ceiling |
+----------+--------+--------------+------------------+-----------------+----------------------------+
| Lite     |   1    |  8 (4L + 4R) |  24 + 2 =  26    | 32 FIR,  8 Mod,  8 ER |  4,032 B <=  4,608 B |
| Full     |   2    | 16 (8L + 8R) |  48 + 2 =  50    | 48 FIR, 16 Mod, 16 ER |  6,528 B <=  8,192 B |
| Pro      |   4    | 32 (16L+16R) |  96 + 2 =  98    | 96 FIR, 24 Mod, 24 ER | 11,136 B <= 16,384 B |
| Ultra    |   8    | 64 (32L+32R) | 192 + 2 = 194    |128 FIR, 32 Mod, 32 ER | 19,136 B <= 32,768 B |
+----------+--------+--------------+------------------+-----------------+----------------------------+
```

Every strip emits 24 orthogonal `[LP, BP, HP]` readout features (12 from `L_2` delayed by exact integer shift registers + 12 from `L_4` at 0 completion delay) plus 2 `G_di` dry columns, giving 26 / 50 / 98 / 194 <= 256 convex VarPro/STAT columns across Lite..Ultra.

Base `W_ro` remains binary32 (192 B/strip = `[[f32; 24]; 2]`) to avoid collinear binary16 readout cancellation, while ControlBus `W_ro_head` packs as a single cold half-precision delta table `[8][2][24]`.

#### 1.5.2 Portable SIMD Abstraction & Shared Kernel Layering

`r[arch.simd.two-level-traits]`

Portable single-precision mathematical primitives are cleanly separated from graph orchestration so both CPU SIMD execution targets and compiled GPU compute shaders execute identical operator equations:

| Layer | Responsibility & Shared Capabilities |
| :--- | :--- |
| **Vector & Constants Layer** | 4-lane mono vector arithmetic, paired 8-lane stereo operations, compile-time derived `HB31_LIVE` / `DECIM47_LIVE` / `HB63` / `DECIM63_MASTER` / `HB23` / `SHARP3` / `AlgADAA1` constants, software IEEE-754 half-precision codecs, and fixed-point Ozaki slice helpers |
| **Operator Kernel Layer** | Homogeneous `[L -> M -> D -> S] × 4 + L_4` strip cells (`TPT-SVF` + `4×4 M` + `D` `UnifiedLogKneeVca` + `S` `AlgADAA1(4096, NR3)`/`C²` wavefolder), All-Pass-Chained `L_modal` biquads, pooled `{T, P, Q}` readers/oscillators/quantizer, and `HB31_LIVE`/`DECIM47_LIVE`, `HB63+23`/`DECIM63_MASTER`, and `SHARP3` oversamplers |
| **Backend Primitives** | Target-neutral vector abstractions, fused 4×4 matrix-vector multiply-add, branchless Newton-Raphson reciprocals, CRC32C checksumming, and subnormal flushing |

Above the mathematical primitives, the runtime graph engine composes execution-ordered cache-locked state slabs, executing strip-major register-hoisted micro-chunks while enforcing a strict acyclic layered dependency hierarchy ([ADR-0019](../../adr/0019-simd-kernel-architecture-and-realtime-execution-optimizations.md), [ADR-0022](../../adr/0022-sona-state-space-operator-and-webgpu-architecture.md), [ADR-0030](../../adr/0030-sona-v5-seven-atom-interleaved-architecture.md)).

#### 1.5.3 Single-Library Per-Architecture Runtime SIMD Dispatch & 0.000000 ULP Parity

`r[arch.simd.single-library-dispatch]`

Each target architecture compiles all supported ISA backends into a single distributable binary (`aarch64` NEON/SVE2/SME, x86 SSE2/SSE4.2/AVX2+FMA, WebAssembly SIMD128, and portable scalar fallback) using lock-free cached startup capability probing ([ADR-0019](../../adr/0019-simd-kernel-architecture-and-realtime-execution-optimizations.md)).

Both 8-lane stereo vectors and interleaved 4-lane pairs execute identical fixed vector-pair reduction trees and `.fms` vector Newton-Raphson inverse square roots (`rsqrt_pos_nr2`, `rsqrt_pos_nr3`), while standalone `rsqrt_nr2_pair_f32` uses unfused `FP_CONTRACT OFF` steps.

This guarantees 0.000000 ULP bit parity across same-FMA-class CPU backends (and between `1 -> 1` mono 4-lane and 8-lane stereo execution when `ms_couple == 0`), `<= 1.5` ULP/step between hardware-FMA and non-FMA CPU or GPU targets on `.fma` chains, `<= 1e-4 * max(1.0, peak)` on 256-wide linear scans, and 0-ULP on 32-bit Ozaki slice reductions.

#### 1.5.4 Division-Free & Math-Library-Free Real-Time Lowering Rules

`r[arch.simd.zero-stall-lowering]`

Real-time 48 kHz and 3 kHz paths execute zero hardware divisions, square roots, external math-library calls, or unbounded loops per `REQ-6.2`, `REQ-6.3`, and [ADR-0019](../../adr/0019-simd-kernel-architecture-and-realtime-execution-optimizations.md):

| Real-Time Operation | Division-Free & External-Math-Free Mechanism |
| :--- | :--- |
| **Prohibited Machine Lowering** | Zero `FDIV`, `FSQRT`, `IDIV`, `UDIV`, `SDIV`, and external math-library transcendental or remainder calls. |
| **Phase & Ring Wrapping** | Angle reductions via branchless periodic folding; pooled `P` phase increments via exact bit-shift `inc_core = inc_1x >> log2(m_core)`; power-of-two delay lines wrap via bitmask. |
| **Reciprocals & Prewarping** | Clamped `AlgADAA1(4096)` evaluates `NR3` reciprocals and inverse square roots; bilinear `tan(pi * f_c / f_{s,core})` and `D` ZOH `1 - exp(-1/(tau * f_{s,core}))` hydrate strictly on the cold load boundary, while audio-rate and 3 kHz updates scale `g_host` via `exp2_clamped5`. |

### 1.6 Differentiability and Gradient Dynamics

`r[arch.operators.differentiability]`

| Operator | Forward & Backward Parallel / Analytical Formulation |
| :--- | :--- |
| **1. Fused `L + M` (2×2 LTV `TPT-SVF` + 4×4 `M`)** | 256-thread Blelloch/Hillis-Steele 2×2 forward and reverse-adjoint suffix scan (4,096 B workgroup SRAM) supporting causal audio-rate cutoff `g[m] = g_base * exp2_clamped5(w_g * e_{c-1}[m] + w_p * p_carrier[m])` and passive damping `k_eff[m] = k + w_k * max(e_{c-1}[m], 0)`, with `4×4 M_c` + `ms_couple` in the per-thread register epilogue (0 B extra SRAM). |
| **2. Fused `D + S` (1-D Envelope/Flux + `AlgADAA1`/Wavefolder)** | 256-thread 1-D associative scan (2,064 B workgroup SRAM) over `D_c` (`UnifiedLogKneeVca`, `stereo_link`, `P -> D` AM, `b_dyn * e`) followed by pointwise cancellation-free Gauss-Legendre / Möbius backward of clamped `AlgADAA1(4096, NR3)` (`<= 8.68e-6` error across `[-4096, 4096]²`) + `C²` wavefolder (`wf_mix`) + delay-matched `lin_mix`. |
| **3. Pooled `T` & `L_modal`** | Frequency-domain 2,048-bin ERB Vector Fitting for `[T_dense, L_modal, T_sparse_ER]` paired with Horner Catmull-Rom derivative `∂d(τ)/∂μ` and wavefront scans across Node 1 (`tau_fb >= 64`) and Node 2 rings. |
| **4. Pooled `P` & `Q`** | Precomputed 1-D `P` carrier buffers (0 B extra scan SRAM) and analytic 4-FMA `C¹` Hermite quantizer -> `Q0.32` ZOH 1-D affine scan (`Q`, zero STE). |

$$(a_{\text{second}}, \tilde{b}_{\text{second}}) \circ (a_{\text{first}}, \tilde{b}_{\text{first}}) = (a_{\text{second}} a_{\text{first}}, a_{\text{second}} \tilde{b}_{\text{first}} + \tilde{b}_{\text{second}}), \qquad J_i[n] \in \big[(1 - \rho_i[n])\alpha_{\text{rel},i},\ \alpha_{\text{rel},i}\big] \subset [0, 1)$$

---

## 2. 4-Tier Slimmable SIMD Hierarchy (Lite / Full / Pro / Ultra)

### 2.1 Lower-Block-Triangular Arena Hierarchy

`r[arch.tiers.arena-hierarchy]`

Weights use a four-tier causally nested delta layout across Arena 0..3 stored in fixed-capacity 64-byte-aligned continuous-time binary arenas (`version_major = 5, version_minor = 0`, `"sona"` FourCC).

All four tiers use compile-time fixed capacities tuned inside the 64 KiB ARM Cortex-A76 L1D cache budget (`REQ-5.1`, `REQ-5.2`). Arena 0 is self-contained for Lite (1 strip = 8 stereo lanes, 32-tap `T_dense`, 8 `L_modal` biquads, 8 `T_sparse_ER`, `T_sparse_Mod` Quad 0, pooled P and Q, binary32 `W_ro_0`, and the complete all-tier D = 16 ControlBus GRA + TSYN).

Stripping a container to Lite (`REQ-5.6`) truncates directly at `tier_end_offsets[0]` with zero byte mutation while preserving 100% of 16-knob ControlBus rank, 0.000000 ULP Strip 0 invariance across Lite..Ultra, and full live-carrier Tardos + `SO(4)`/`SO(8)` buyer watermarking (`REQ-8.5`).

Arena 1..3 hold strictly additive deltas for Full (+1 strip), Pro (+2 strips), and Ultra (+4 strips), together with incremental `T_dense`, `L_modal`, `T_sparse_ER`, and `T_sparse_Mod` expansions. Only cold T extended delay rings (1× host rate) and declared 3 kHz control count $P \in [0, 16]$ vary per capture.

| Parameter | Lite (Arena 0) | Full (Arena 0..1) | Pro (Arena 0..2) | Ultra (Arena 0..3) |
| :--- | :---: | :---: | :---: | :---: |
| **Active Hot Working Set vs L1D Ceiling** | 4,032 B <= 4,608 B (63 CL, 16× = 63.0 KiB <= 64 KiB) | 6,528 B <= 8,192 B ceiling | 11,136 B <= 16,384 B ceiling | 19,136 B <= 32,768 B ceiling |
| **Homogeneous Strips & Stereo Lanes** | 1 strip (8 lanes: 4L + 4R) | 2 strips (16 lanes: 8L + 8R) | 4 strips (32 lanes: 16L + 16R) | 8 strips (64 lanes: 32L + 32R) |
| **Convex VarPro / STAT Columns** | 26 (24 + 2 `G_di`) | 50 (48 + 2 `G_di`) | 98 (96 + 2 `G_di`) | 194 (192 + 2 `G_di` <= 256) |
| **Unified `[T_dense, L_modal, T_sparse_ER]`** | 32 FIR + 8 AP-SVF + 8 ER | 48 FIR + 16 AP-SVF + 16 ER | 96 FIR + 24 AP-SVF + 24 ER | 128 FIR + 32 AP-SVF + 32 ER |
| **Pooled `T_sparse_Mod` & Schroeder FDN** | 1 quad (64-fr inline + opt. ext) | 2 quads + 8 Schroeder | 3 quads + shimmer + 12 Schroeder | 4 quads + 16 Schroeder (44.1..384 kHz) + unitary freeze |
| **Unified `ControlBus` (`GRA`)** | Arena 0 `D = 16` (81 targets, `deg <= 3`, `XI <= 64`) | Shared Arena 0 `D = 16` | Shared Arena 0 `D = 16` | Shared Arena 0 `D = 16` |

### 2.2 Hardware & DSP Benchmark Summary

`r[arch.tiers.hardware-budget]`

Reference embedded serial pedalboard budgets target one ARM Cortex-A76 core (Rockchip RK3582 @ 2.4 GHz, 20,833.33 ns/sample raw period at 48 kHz, or 16,667 ns/sample usable budget under the 80% real-time scheduling cap including LV2 dispatch and multi-instance cache spill), executing all topological atoms unconditionally on every stereo frame per [system goals and requirements §7](../../requirements/system_goals_and_requirements.md#7-goal-6--real-time-commodity-hardware-budget--execution-constraints).

On Rockchip RK3582 (2× Cortex-A76 @ 2.4 GHz with 64 KB L1D / 512 KB L2 per core), per-instance frame latency $t_{\text{A76+LV2}}(t, B)$, core utilization $u_{\text{core}}(t, B)$, and safe serial instance count $N_{\text{safe}}(t, B)$ for block size $B \in [64, 128]$ obey:

$$t_{\text{A76+LV2}}(t, B) = \kappa_{\text{cache}} \left(\alpha_{\text{uarch}}(t) \cdot t_{\text{bench}}(t) + \frac{T_{\text{LV2-block}}}{B}\right), \qquad u_{\text{core}}(t, B) = \frac{t_{\text{A76+LV2}}(t, B)}{T_{\text{sample}}}, \qquad N_{\text{safe}}(t, B) = \left\lfloor \frac{\eta_{\text{RT}}}{u_{\text{core}}(t, B)} \right\rfloor$$

| Tier Profile | Target 1× A76 Budget (85–90% Utilization) | Active Hot Working Set vs 64 KiB L1D | Normative Serial Core Budget (1× A76 @ 80% RT Cap) | Safe Serial (2× A76 Cores) | Real-Time Instruction Invariant |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Lite** (1 strip, 8 lanes, 32 FIR, 8 `L_modal`, 8 ER, 1 `T` quad @ `HB31_LIVE`/`DECIM47_LIVE` 2×) | <= 1,000 ns/sample (~772 ns stereo / ~434 ns mono) | 16 × 4,032 B = 64,512 B (63.0 KiB <= 64 KiB) | **>= 14×** (<= 1,190 ns/sample) | **>= 28×** | Zero FDIV, FSQRT, IDIV/UDIV/SDIV, math-lib, allocs, locks, or syscalls (`REQ-6.2`, `REQ-6.3`) |
| **Full** (2 strips, 16 lanes, 48 FIR, 16 `L_modal`, 16 ER, 2 `T` quads) | <= 1,800 ns/sample (~1,258 ns stereo) | 6,528 B <= 8,192 B ceiling | **>= 8×** (<= 2,083 ns/sample) | **>= 16×** | Core-Only `HB31_LIVE`/`DECIM47_LIVE` 2× (`<= 0.023 dB <= 20 kHz`) & `Master` 4× (`HB63+23`/`DECIM63_MASTER` + `Box2`) |
| **Pro** (4 strips, 32 lanes, 96 FIR, 24 `L_modal`, 24 ER, 3 `T` quads) | <= 3,600 ns/sample (~2,208 ns stereo) | 11,136 B <= 16,384 B ceiling | **>= 4×** (<= 4,166 ns/sample) | **>= 8×** | Mastering reference capacity (24 AP-SVF modal biquads, 24 ER, 12 delay lines + shimmer) |
| **Ultra** (8 strips, 64 lanes, 128 FIR, 32 `L_modal`, 32 ER, 4 `T` quads) | <= 7,200 ns/sample (~3,818 ns stereo) | 19,136 B <= 32,768 B ceiling | **>= 2×** (<= 8,333 ns/sample) + Master | **>= 4×** | Dual-rig workstation max + `Master` 4× + 16 Schroeder stages (44.1..384 kHz) + unitary freeze |

For prior-art LV2 instance comparisons and architectural trade-offs, see [ADR-0022](../../adr/0022-sona-state-space-operator-and-webgpu-architecture.md) and [ADR-0030](../../adr/0030-sona-v5-seven-atom-interleaved-architecture.md).

#### 2.2.1 Compile-Time Fixed Tier Locking & Fixed-Shape Quality Maximization

`r[arch.tiers.maximize-quality-within-budget]`

Compiled inference runtimes eliminate register spills and hot-loop bottlenecks via strip-major `4 * m_core`-subsample register pinning over 4-frame causal micro-chunks, paired 8-lane stereo (or 4-lane mono) vector dispatch, `AlgADAA1(4096)` + 3-step `NR3` reciprocals, and contiguous cache-locked working-set packing.

Satisfying `REQ-5.1` and `REQ-6.1` while verified via timing percentiles and machine disassembly audits, compile-time tier dimensions stay inside each tier's Cortex-A76 WCET budget (<= 1,000 / 1,800 / 3,600 / 7,200 ns/sample vs. 1,190 / 2,083 / 4,166 / 8,333 ns/sample ceilings) and 64 KiB L1D limit.

Operator shapes stay compile-time fixed across all captured models with zero dynamic loop counters or runtime operator scaling. Fixing shapes preserves full compiler loop unrolling and SIMD register pinning, fits 16× serial Lite instances inside 63.0 KiB L1D, locks tier offsets, and keeps GPU compute workgroups branch-free (`<= 4,096 B` SRAM).

Solver capacity invests solely into perceptual fidelity (`|ΔUATT| < 0.01 dB/epoch`) via constructive wire-snapped strip boosting (`W_ro,t = 0` step-0 monotonicity), Empirical-Fisher L-BFGS / damped Gauss-Newton polish, < 5 ms ERB Vector Fitting, Zone+ERB monic VarPro, and end-to-end differentiable `GRA(u)` co-training, never stopping early at §4 floors (`ref[qual.tiers.floors-not-stopping-criteria]`).

### 2.3 State RAM Audit: Lite Budget

`r[arch.tiers.state-ram]`

The strip-major hot working-set slab packs hot weights and recursive states contiguously in strict execution order (`0..ActiveHot`, 64-byte-aligned, zero transient heap scratch) strictly ahead of cold `GRA` control tables, `Master` oversampler state, and extended `T` delay rings:

```text
+---------------------------------------------------------------------------------------------------+
| Execution-Ordered 64 B-Aligned Working Set ([0..ActiveHot) + Cold Tail)                           |
+---------------------------------------------------------------------------------------------------+
| HOT REGION [0..ActiveHot) — Strictly Cache-Aligned:                                               |
|   1. Hot Header & Scalars + Pooled P (328 B) + Pooled Q (36 B) + Live OS + 1x Sharp3 (504 B)      |
|   2. Strip 0 Hot State (720 B) + Strip 0 Hot Params (1,072 B, incl. f32 W_ro_L/R[24] = 192 B)     |
|   3. Node 2 Lite: T_dense (32 taps) + ApModalBank8 (320 B) + T_sparse_ER (8) + T Quad 0 (728 B)   |
|   --- End of Lite 2x Prefix: 4,032 B (63 CL, 16x = 63.0 KiB <= 64 KiB L1D, -576 B headroom) ------|
|   4. Higher-Tier Hot Extensions (6,528 / 11,136 / 19,136 B cum. <= 8,192 / 16,384 / 32,768 B):    |
|      - Full Delta:  Strip 1, T_dense[32..48], L_modal[8..16], T_sparse_ER[8..16], T Quad 1        |
|      - Pro Delta:   Strips 2..4, T_dense[48..96], L_modal[16..24], T_sparse_ER[16..24], T Quad 2  |
|      - Ultra Delta: Strips 4..8, T_dense[96..128], L_modal[24..32], T_sparse_ER[24..32], T Quad 3 |
+---------------------------------------------------------------------------------------------------+
| COLD TAIL [ActiveHot..) — Zero L1D Footprint on Hot 48 kHz Audio Loops:                           |
|   - Master Cold Oversampler (HB63+z^-1+HB23 + DECIM63_MASTER + Box2/L2 regs) + 3/2-Chunk Ctrl Ring|
|   - Node 1 Gated Cold 2Ch HB-FIR m_core<->1x Crossing + Unified Arena 0 D=16 ControlBus GRA + TSYN |
|   - Cold fp16 W_ro_head[8][2][24] + Per-Quad Partitioned Schroeder Banks (44.1..384 kHz)          |
|   - Cold T_dense Kaiser Polyphase High-SR Taps (<= 1,024 taps / 4 KiB @ 384 kHz, +0 B @ 48 kHz)   |
|   - Cold T Extended Ring (1x f_host RAM, up to 5.0 s / 2^20 frames) & Lock-Free Ping-Pong Swap    |
+---------------------------------------------------------------------------------------------------+
```

| Lite 2× True-Hot State Component | Byte Allocation | Architectural Role |
| :--- | :---: | :--- |
| **Hot Header, Scalars, Phasors & Align Pad** | 132 B | Eliminates per-frame cold spills across `Node 0..2`, `g_strip`, `os_rate_idx`, and 64 B pad |
| **Strip 0 Hot State (`[L -> M -> D -> S] × 4 + L_4`)** | 720 B | 8-lane stereo integrators, `D` envelopes, `S` `AlgADAA1` previous samples, `L_2` binomial delay |
| **Strip 0 Hot Params (incl. `f32` `W_ro_L/R[24]`)** | 1,072 B | Hoisted 4-cell `{L, M, D, S}` params, `w_in_mid/side` (16 B), `L_4`, and 192 B `f32` `W_ro` |
| **Pooled Atom `P` (`H1` + `g_trk` + `T1+`)** | 328 B | Post-upsampler `f_{s,core}` Hilbert and sub-octave bus shared across all strips |
| **Pooled Atom `Q` (ZOH + Staircase Quantizer)** | 36 B | Shared `Node 0` / `Node 2` 4-FMA Hermite quantizer and `Q0.32` phase-wrap ZOH |
| **Live 2× Oversampler (`HB31_LIVE` + `DECIM47_LIVE`) + 1× `SHARP3`** | 504 B | 120 B `HB31_LIVE` up + 368 B `DECIM47_LIVE` down + 16 B 3-tap sharpener (252 B in 1Ch mono) |
| **`Node 2` `T_dense` (32 taps) & `T_sparse_ER` (8 taps)** | 192 B | Contiguous `fp16` monic early FIR slice (`k >= 1`, 128 B) and 8 early-reflection taps (64 B) |
| **`Node 2` `ApModalBank8` (8 AP-Chained `L_modal` Biquads)** | 320 B | Exact bilinear continuous-time Kautz orthonormal modal bank (`u_{j+1} = u_j - 2 k_j v_{BP,j}`) |
| **Pooled `T` Quad 0 & 64-Frame Inline Ring** | 728 B | 512 B 64-frame binary16 inline ring + 216 B Quad 0 routing/limiter/B-spline/AM registers |
| **Total Lite 2× Active-Hot Working Set** | **4,032 B** | **63 CL, 16× serial = 64,512 B = 63.0 KiB <= 64 KiB L1D (-576 B headroom vs 4,608 B)** |

### 2.4 Computational Efficiency & Verification

`r[arch.tiers.efficiency]`

Every active SONA tier executes all topological atoms unconditionally on every 4-frame causal micro-chunk (`4 * M_core` subsamples under `CoreOversampler`: 8 in `Live` 2×, 16 in `Master` 4×, 4 at 352.8–384 kHz 1×) with zero operator-bypass flags, zero dynamic resizing, and zero heap allocations or locks.

Hot loops execute via 8-lane stereo (or 4-lane mono `1 -> 1` fast path when `ms_couple == 0`, ~434 ns/sample at Lite) vector math, strip-major register pinning across all `4 * M_core` subsamples, clamped `AlgADAA1(4096)` with 3-step `NR3` reciprocals, and zero-spill cache-locked working sets. All inline and cold extended delay memory is admitted against the host memory ceiling before activation.

---

## 3. Canonical Signal Flow & Crossbar Topology Overview

### 3.1 Detailed Signal Flow & Operator Boundaries

`r[arch.topology.signal-flow]`

SONA separates multi-port physical studio routing (8-Port Patchbay and post-VM M/S width in the outer host shell) from its pure 2-in / 2-out DSP virtual machine executing Node 0 pooled T/Q, `CoreOversampler` (`HB31_LIVE` or Master 4×), pooled P, 1, 2, 4, or 8 homogeneous `[L -> M -> D -> S] × 4 + L_4` strips (with Node 1 T crossing at `tau_fb >= 64`), and Node 2 cabinet-then-room cascade (`s_cab` followed by `T_sparse_ER + T_sparse_Mod + Q_post_delta`):

```mermaid
flowchart TD
    subgraph ControlBusGroup ["Unified Arena 0 D=16 ControlBus GRA (K_ctrl = 16 @ 44.1/48k, 81 Targets)"]
        CtrlSrc["Cubic Lobatto (deg <= 3, XI <= 64) + 4x Q0.192 LFOs + D0 q_env[0..4]"] --> OpN["GRA: SwiGLU + Pade-[1/1] + Anchored 1.5-Entmax<br/>+ O(P+M) Convex-Hull BIBO + Log-u8 Inertia + TSYN"]
        OpN --> CtrlDispatch["4-Frame Micro-Ramp (84 SIMD Floats)<br/>stage_targets(32), slot31_r, z_stage(16), z_head(8), g_strip(8), op_t_q(16)"]
    end

    In0["Port In 0: Inst In L"] & In1["Port In 1: Inst In R"] --> PreRouter["Host-Shell Patchbay: Send & Normaling<br/>(Outside Pure 2x2 VM; Chained Instances)"]
    In2["Port In 2: FX Return L"] & In3["Port In 3: FX Return R / Aux Key"] --> DownRouter["Host-Shell Patchbay: Return & Align<br/>(Parallel Alignment & 4CM/WDW Routing)"]
    PreRouter --> Out0["Port Out 0: Send L"]
    PreRouter -->|"Modes with second send"| Out1["Port Out 1: Send R / WDW dry"]
    DryTap["WDW Dry Selector (PreSpatialCore s_cab / DirectDry)"] -->|"WDW"| Out1

    PreRouter & DownRouter -->|"2x2 Stereo L/R"| Node0["Node 0: Pre-Core Pooled T & Q (36 B ZOH/Crush) -> CoreOversampler Up"]
    Node0 --> BusP["Pooled Atom P (328 B H1 + g_trk + T1+ + 4x Q0.32 @ f_s,core)"]
    BusP --> Strips["[1, 2, 4, 8] Homogeneous [L -> M -> D -> S] x 4 + L_4 Strips<br/>• Mid/Side Entry w_in_mid/side + Node 1 T (tau_fb >= 64)<br/>• f32 W_ro_L/R[24] + g_strip -> 2Ch/1Ch Down"]
    Strips -.->|"Stereo D0 q_env[0..4]"| OpN
    Strips --> Cab["Node 2 Cabinet & Dry Center (WDW PreSpatialCore)<br/>s_cab = (I + T_dense[32..128] + L_modal[8..32]) * s_core + G_di * u_1x[n - PDC]"]
    Cab --> Wet["Node 2 Room & Spatial Wet (||G_loop|| < 1)<br/>s_cab + (T_sparse_ER[8..32] + T_sparse_Mod[1..4] + Q_post_delta) * s_cab"]
    Wet -. "Node 0 / Node 1 Causal Feedback" .-> Node0
    Wet --> MixOut["Trim, 48-fr Crossfade & 1e9 Safety -> Host Patchbay M/S Width & Port Out 2/3"]

    CtrlDispatch --> Node0 & BusP & Strips & Cab & Wet
```

### 3.2 Pure Stereo VM Boundary & Host-Shell 8-Port Patchbay

`r[arch.topology.io-router]`

The DSP virtual machine operates across a clean 2-in / 2-out stereo boundary supporting 1 → 1, 2 → 1, 1 → 2, and 2 → 2 channel topologies (REQ-7.4). Each strip projects its input via voltage-normalized Mid/Side weights `x_{0,L/R} = w_{in,mid}[4] * u_mid ± w_{in,side}[4] * u_side`, where `u_mid = 0.5 * (L + R)` and `u_side = 0.5 * (L - R)`.

When `u_side == 0`, this yields 0.000000 ULP drive and threshold parity across `1 -> 1`, `1 -> 2`, and centered `2 -> 2` inputs while enabling single-strip Mid/Side mastering and `R -> L` Aux-Key sidechain ducking inside `D_c` with zero fixed crossovers.

Multi-port studio topologies sit cleanly in the outer host engine shell via the 8-Port Patchbay (`4CM`/`7CM`/`WDW`, 1× host-rate parallel latency alignment tracking reported VM latency `PDC`, zero $\mathbf{S}_{\text{ret}\to\text{send}}$ return-to-send isolation, and post-VM M/S width), composing split-point rigs by chaining separate pure 2×2 VM instances:

- **Port In 0..1:** Instrument In Left / Right.
- **Port In 2..3:** FX Loop Return Left / Right (or Aux Key).
- **Port Out 0:** FX Loop Send Left or optional mono WDW send.
- **Port Out 1:** FX Loop Send Right, or center dry in WDW.
- **Port Out 2..3:** Main Out Left / Right; wet-only L/R in WDW ([router_and_crossbar_topology.md](../dsp/router_and_crossbar_topology.md), `ref[dsp.router.ports]`).

In WDW mode (`PreSpatialCore` or `DirectDry`), Port Out 1 carries the center dry tap (`s_cab` for `PreSpatialCore`) while Ports Out 2/3 carry the stereo wet delta (`y_out - s_cab`) and Port Out 0 provides an optional mono send.

### 3.3 Gated RMS Auto-Unity Leveling & Per-Tier Loudness Parity

`r[arch.topology.auto-unity-leveling]`

Auto-unity leveling anchors at declared default control settings (`leveling` shell metadata). Pre-stored linear tier gain trims (`tier_gain_trim_lin`) maintain calibrated per-tier loudness parity across Lite, Full, Pro, and Ultra without runtime division or transcendental calls.

#### On-Demand Tier Transition Contract

`r[arch.tiers.transition-contract]`

Runtime tier changes resolve effective tier `t_eff = min(t_req, t_ceiling, t_avail)` and switch weights in-place on the single active execution slab paired with a 48-frame frozen-output linear crossfade ([router_and_crossbar_topology.md §8.1](../dsp/router_and_crossbar_topology.md#81-canonical-midside-output-head-factorization)), avoiding parallel dual-graph stepping while full-container model reloads run through lock-free ping-pong swaps in the host shell.

```mermaid
stateDiagram-v2
    [*] --> Active: Tier T_old Running
    Active --> Admitted: Request T_eff != T_old with Pre-Allocated Cold Storage & WCET Margin
    Active --> Rejected: Insufficient Pre-Allocated Cold Storage or WCET Margin
    Admitted --> Crossfading: In-Place Prefix/Weight Update (Live/Master CoreOversampler Unchanged, Zero Tail Clear), xfade_rem = 48
    Crossfading --> Active: 48 Frames Elapsed (xfade_rem == 0) -> Commit T_new & Unfreeze prev Latch
    Rejected --> Active: Retain T_old & Report Reason
```

| Transition Phase | Normative Execution Requirement |
| :--- | :--- |
| **1. Request & Admission** | Resolve effective tier `min(t_req, t_ceiling, t_avail)` against hardware ceiling and pre-allocated cold storage capacity (`REQ-5.4`). Reject non-destructively without allocation if cold ring capacity or WCET margin is unavailable. |
| **2. In-Place Weight & State Transfer** | Update strip, `L_modal`, `T_dense`, and `T_sparse` parameters in-place with zero heap allocations, preserve retained `Strip 0..` state, `P`, `Q`, `ControlBus`, `TSYN`, and `CoreOversampler` delay history seamlessly (0-ULP lower-tier invariance), and zero-fill newly unlocked strips and modal slots. Render mode toggles (`Live` ↔ `Master`) execute in-place without heap allocation by re-hydrating only `f_{s,core}` poles and `P` phase increments. |
| **3. Active Tail & Lock Preservation** | Keep retained `T`, `L_modal`, control, continuous `freeze_mix` (`slot 16`), and host write-lock (`bit 2`) state intact across admitted transitions with zero silent buffer wipes. |
| **4. 48-Frame Frozen-`prev` Linear Crossfade** | Latch `xfade_rem = 48` on transition and freeze the last rendered output `prev` across all 48 frames (`a = f32(xfade_rem) * (1.0 / 48.0)` in unfused `binary32`), guaranteeing 0-ULP split invariance across arbitrary host block sizes. |

### 3.4 Spillover Trails State Machine

`r[arch.topology.spillover-trails]`

When bypassing an active rig with trails enabled, active pooled `T` feedback and diffuser delay lines continue ringing out their tail while fresh input injection into the feedback loop is muted:

```mermaid
stateDiagram-v2
    [*] --> Active: Engine Initialized (bypass inactive)
    Active --> HardBypass: Bypass Requested (trails disabled)
    Active --> SpilloverTrails: Bypass Requested (trails enabled, active T feedback)
    Active --> HardBypass: Bypass Requested (trails enabled, no active T feedback)

    SpilloverTrails --> Active: Bypass Cleared
    HardBypass --> Active: Bypass Cleared

    state Active {
        [*] --> FullDSP: Process Node 0, Strips, L_modal & Pooled T/P/Q
    }
    state SpilloverTrails {
        [*] --> RingingOut: Dry Input Passthrough + Mute Loop Injection + Decay Pooled T State
    }
    state HardBypass {
        [*] --> PassThrough: Zero-Copy Input -> Output (0 DSP MACs)
    }
```

### 3.5 Core-Only Multirate Offline Rendering (Live and Master)

`r[arch.bounce.oversampling]`

When a host renders live or bounces offline (`REQ-5.5`), the VM perimeter (Node 0, Node 2, T, Q, ControlBus GRA, and host-shell alignment) remains unconditionally at $f_{s,\mathrm{vm}} = f_{s,\mathrm{host}}$. Only pooled bus P and the homogeneous `[L -> M -> D -> S] × 4 + L_4` strips switch between Live and Master modes via `CoreOversampler` with $M_{\mathrm{core}} = \min(M_{\mathrm{target}}, \lfloor 384{,}000.0 / f_{s,\mathrm{host}} \rfloor)$ and $f_{s,\mathrm{core}} = M_{\mathrm{core}} \cdot f_{s,\mathrm{vm}}$, while offline bounce promotes to $t_{\text{bounce}} = \min(t_{\text{avail}}, t_{\text{max-sup}})$.

| Render Mode | Core Factor & Rate (44.1..384 kHz) | Symmetric Oversampler & Sinc-Equalizer Cascade | Exact Integer `PDC` (`D_total`) | Residence, Cold State & Fidelity |
| :--- | :--- | :--- | :---: | :--- |
| **Live** | 2× (44.1..192 kHz), 1× + `SHARP3` (352.8–384 kHz) | `HB31_LIVE` up + rate-bracketed 47-tap `DECIM47_LIVE` down (3 tables), or 3-tap `SHARP3` at 1× | 20 (44.1..96k), 20 (176.4..192k), 3 (352.8–384k) | Hot L1D (504 B 2Ch / 252 B 1Ch), <= 0.023 dB <= 20 kHz, <= -51.7 dB stopband, 0.000° dispersion |
| **Master** | 4× (44.1..96 kHz), 2× (176.4–192 kHz), 1× + `SHARP3` (352.8–384 kHz) | `HB63` + `z^-1@2x` + `HB23` up, `HB23` + rate-bracketed 63-tap `DECIM63_MASTER` down (4 tables), or 3-tap `SHARP3` at 1× | 38 (44.1..96k), 32 (176.4..192k), 3 (352.8–384k) | Cold Slab (`HB63+23` + `DECIM63_MASTER` + `Box2`/binomial `L_2` + ctrl ring), <= 0.018 dB <= 20 kHz, <= -53.8 dB stopband (-81.7 dB @ 48k) |

Four serial `S_c` stages sum to +1.000000 exact integer host sample at `m_core in {2, 4}` (+2.000000 at `m_core == 1`). At small signal, each `S_c` cell exhibits exact sinc droop $\cos(\pi f / f_{s,\mathrm{core}})$ when Box2 is off (1×/2×) and $\cos^2(\pi f / f_{s,4\times})$ under Master 4× Box2:

$$
H_{\mathrm{core}}^{(1\times/2\times)}(f) = \cos^4\left(\frac{\pi f}{f_{s,\mathrm{core}}}\right) e^{-j 4\pi f / f_{s,\mathrm{core}}}, \qquad H_{\mathrm{core}}^{(4\times)}(f) = \cos^8\left(\frac{\pi f}{f_{s,4\times}}\right) e^{-j 8\pi f / f_{s,4\times}}
$$

Inside S_c, `d_aligned` applies `0.5 * (d[m] + d[m - 1])` at 1×/2× and `0.25 * (d[m] + 2 * d[m - 1] + d[m - 2])` in Master 4×, while L_2 readout applies binomial `[1, 2, 1] / 4` at 1×/2× (+0 B hot strip state) and `[1, 4, 6, 4, 1] / 16` in Master 4× (cold state), guaranteeing 0.000 dB and 0.000° invariance across `lin_mix` in [0, 1] and between L_2 and L_4.

Offline IRLS minimax optimization derives the rate-bracketed Type-I symmetric FIR taps (`ref[repo.code.constant-eval-and-derivations]`) inverting `H_up(f) * H_core(f)` across 0..20 kHz with exact unity DC (`h_0 = 1 - 2 * sum h_k`), unweighted raw stopband attenuation <= -50 dB, and `f_sb = 0.25` at >= 88.2 kHz (eliminating ultrasonic transition peaking):

- **`DECIM47_LIVE` (3 tables, 23 pairs):** 44.1 kHz (<= 0.023 dB, -51.7 dB sb), 48 kHz (<= 0.013 dB, -57.4 dB sb), and 88.2..192 kHz (<= 0.001 dB, -98.7 dB sb), selected at 46,050 and 68,100 Hz with zero divisions.
- **`DECIM63_MASTER` (4 tables, 31 pairs):** 4× 44.1 kHz (<= 0.018 dB, -53.8 dB sb), 4× 48 kHz (<= 0.001 dB, -81.7 dB sb), 4× 88.2..96 kHz (<= 0.001 dB, -130.0 dB sb), and 2× 176.4..192 kHz (<= 0.001 dB, -126.8 dB sb).
- **`SHARP3` (352.8..384 kHz 1×):** symmetric 3-tap post-core filter `[-a, 1 + 2a, -a]` (a = 0.52020 at 352.8 kHz, a = 0.51700 at 384 kHz, +1 sample delay -> PDC = 3), equalizing cos^4 droop to <= 0.0046 dB across 0..20 kHz.

Across all 16 `(RenderMode, SampleRate)` configurations (44.1..384 kHz, Live and Master, L_2 and L_4, `lin_mix` in [0, 1]), single-weight linear/small-signal active-strip passband parity stays within <= 0.04 dB < 0.06 dB (`REQ-5.5`), while driven nonlinear harmonic foldback improves monotonically in Master 4× without disturbing linear passband parity.

Outer host-shell alignment (`HostShellPatchbay`) always runs at 1× $f_{s,\mathrm{host}}$ using reported VM causal latency `PDC` ([router_and_crossbar_topology.md](../dsp/router_and_crossbar_topology.md), `ref[dsp.router.parallel-alignment]`). Both streaming DAW bounce and standalone offline bounce execute the identical causal kernel (0-ULP streaming-to-file identity after `PDC` lead-in strip and trailing zero pad).

---

## 4. Coverage of the 7 Goal 1 Hardware Families

`r[arch.families.coverage]`

```mermaid
flowchart TD
    subgraph HostShell ["Host-Shell 8-Port Patchbay (Outside Pure 2x2 VM, Always 1x f_host)"]
        F7["Family 7: Multi-Input Sidechain / 4CM / 7CM / WDW<br/>• Chained 2x2 VM instances, return isolation & WDW s_cab tap<br/>• 1x alignment tracking PDC (20/20/3 Live, 38/32/3 Master)"]
    end

    subgraph PooledBuses ["Stage-Addressable Pooled Bus Atoms {T, P, Q}"]
        F1["Family 1: Bistables & PLL Synths<br/>• Pooled P (328 B @ f_s,core): g_trk LPF + 8-Feat T1+<br/>• Smooth Half & Quarter-Angle Sub-Octaves via rsqrt_pos_nr3"]
        F2["Family 2: Carrier Mod & Stereo Hilbert SSB<br/>• Pooled P H1 Lattice + 4x Q0.32 Phasors (0-ULP TSYN Lock)<br/>• P -> D AM/Ring-Mod, P -> L Sweeps & Slot 31 L/R Stereo AM"]
        F3["Family 3: Pitch Shifters & Shimmer<br/>• Pooled T (Node 0/1/2, tau_fb >= 64, 5.0 s / 2^20 Cap)<br/>• Convex M_fb, Bipolar g_loop, ±64 Hz Ramp, Shimmer & Freeze"]
    end

    subgraph CoreAndAcoustic ["Homogeneous [L -> M -> D -> S] x 4 + L_4 Strips & Node 2 Acoustic Cascade"]
        F4["Family 4: Hysteretic Dynamics & Ducking<br/>• Per-Cell D_c: Bidirectional UnifiedLogKneeVca (Comp & Gate)<br/>• stereo_link, R->L Aux-Key Ducking, Causal e_c -> L_{c+1}"]
        F5["Family 5: Bitcrusher & Nonlinear Clip<br/>• Pooled Q (36 B Node 0/2): 4-FMA Hermite Quantizer + Q0.32 ZOH<br/>• S_c AlgADAA1(4096, NR3) + C2 Wavefolder + Cross-Lane M_c"]
        F6["Family 6: Phasers, Vocoders & Acoustic Rooms<br/>• 5-Stage L_0..L_4 (24 dB/oct LR4) + AP-Chained L_modal (8..32)<br/>• Monic T_dense (32..128) + Cascaded T_sparse_ER (8..32)"]
    end

    HostShell --> PooledBuses --> CoreAndAcoustic
```

| Family | Hardware Archetypes | SONA v5.0 Seven-Atom Mapping | Core Zero-FDIV Audio-Rate Formulation | Differentiable GPU/CPU Surrogate | Acceptance Criterion |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Family 1: Bistables & PLL Synths** | Boss OC-2, Mu-Tron Octave Divider, Schumann PLL | Pooled `P` (`g_trk` LPF + 8-feat `T1+` @ `f_{s,core}`) → `Node 0` / Strips | Stereo-mid 5 Hz DC blocker, 50 Hz `g_trk` LPF, 32-bit branch-cut guard, `rsqrt_pos_nr3` `T1+` features | Precomputed 1-D `P` carrier buffer with smooth phase-difference tracking | Sub-octave frequency/amplitude tracking and zero DC offset |
| **Family 2: Carrier Mod & Hilbert SSB** | Moog MF-102 Ring Mod, Bode 735 Frequency Shifter | Pooled `P` (`H1` + 4× `Q0.32` phasors) + `P -> D` / `P -> L` + `M_c -> S_c` | Post-upsampler `H1` (`<= 0.128°`), `P -> D` AM/ring-mod, diode-bridge `(a+b)² - (a-b)² = 4ab` via `M_0 -> S_0`, `slot31_r` | 8-Domain UATT + coherence-gated PhaseLock + exact `Q0.32` carrier | SSB rejection >= 42.0 dB across 100 Hz–10 kHz, clean audio-rate Ring Mod |
| **Family 3: Polyphonic & Scale Pitch Shifters** | Eventide H3000, DigiTech Whammy, EHX POG | Pooled `T` (`Node 0/1/2`, 64-fr Quad 0 + ext up to 5.0 s) | Convex `M_fb`, causal `M_series`, ±64 Hz ramp, 3-phase B-spline, quadrature AM, `eta_even` shimmer, unitary freeze | Continuous Softmax Diatonic Scale Quantizer + Catmull-Rom `∂d/∂μ` | Pitched chord THD+N <= -68 dB and click-free sweep transitions |
| **Family 4: Hysteretic Dynamics & Ducking** | Boss NS-2, SG-1 Slow Gear, UREI 1176LN, SPL Transient, TC 2290 | Per-cell `D_c` (`UnifiedLogKneeVca` comp/gate + `stereo_link` + `b_dyn * e`) | Bidirectional 0-FDIV `UnifiedLogKneeVca` (`slope > 0` comp, `slope < 0` gate), 2-timescale `D_0 -> S_0 -> L_1 -> D_1`, `e_c -> L_{c+1}` | Fused `D+S` 1-D associative scan (2,064 B SRAM, zero BPTT truncation) | Silence noise floor reduction >= 72 dB; zero gate chatter |
| **Family 5: Bitcrushers & ZOH Reducers** | E-mu SP-1200, WMD Geiger Counter | Pooled `Q` (36 B, Node 0 / Node 2) + `S_c` (`AlgADAA1` + `C²` wavefolder) | 4-FMA `C¹` Hermite quantizer -> `Q0.32` phase-wrap ZOH + `AlgADAA1(4096, NR3)` + `wf_mix` `C²` wavefolder | Analytic `Q` 1-D affine scan & `AlgADAA1` GL/Möbius gradients (zero STE) | Smooth frequency-aliased folddown and full-rate/fractional latch parity |
| **Family 6: Vocoders, Formants & Acoustic Rooms** | EMS Vocoder 2000, EHX Talking Pedal, Maestro Stage Phaser, Cabinets | 5-stage `L_0..L_4` + `M_c` + Node 2 `(I + T_dense + L_modal)` -> `T_sparse_ER` | Passive 2×2 `TPT-SVF` (`L_0..L_4`), AP-chained `L_modal` (`u_{j+1} = u_j - 2 k_j v_{BP,j}`), monic `T_dense`, cascaded `T_sparse_ER` | < 5 ms 2,048-bin ERB Vector Fitting + fused `L+M` 4,096 B Blelloch scan | Vowel formant peaks (`F₁, F₂, F₃`) within ±0.4 dB |
| **Family 7: Multi-Input Sidechain / 4CM / 7CM / WDW** | Dual-amp 4CM/7CM loops, keyed gates/ducks, WDW rigs | Outer Host-Shell 8-Port Patchbay + Mid/Side strip entry (`w_in_mid/side`) + `WDW` `s_cab` | Return-to-send isolation, 1× alignment tracking `PDC`, `PreSpatialCore` `s_cab` tap, `R -> L` Aux-Key sidechain in `D_c` | Decoupled dual-target multi-task loss `L_4CM = λ_pre L_pre + λ_post L_post` | Sidechain split stability and isolated send paths |

### 4.1 Family 1: Bistables & PLL Guitar Synthesizers

`r[arch.families.f1-bistables]`

Analog archetypes include the Boss OC-2, Mu-Tron Octave Divider, and Schumann PLL, which use CMOS 4013 dual D-flip-flops and 4046 VCO PLLs to derive $f_0/2$ and $f_0/4$ sub-octaves. SONA realizes this family via pooled bus `P` (`T1+`: 1-pole 50 Hz pre-`T1` LPF `g_trk`, 5 Hz stereo DC blocker, 32-bit branch-cut guards, `rsqrt_pos_nr3`, and 8 continuous sub-harmonic features clocked at `f_{s,core}` per [op_m_modal_kautz.md §3](../dsp/op_m_modal_kautz.md#3-family-1-sub-harmonic-synthesizers-bistable-dividers--pll-tracking)).

### 4.2 Family 2: Audio-Rate Carrier Modulation & Hilbert SSB

`r[arch.families.f2-hilbert-ssb]`

Analog archetypes include the Moog MF-102 Ring Modulator and Bode 735 Frequency Shifter built around 4-quadrant multipliers and dual 90° dome networks. SONA pairs pooled bus `P` stereo `H1` (<= 0.128° phase error across 20 Hz..Nyquist at `f_{s,core}`) and 4-lane `Q0.32` quadrature phasors (`P -> D` AM/ring-mod, `P -> L` sweeps, `M_c -> S_c` diode-bridge cross-products, and `slot31_r` stereo AM per [op_m_modal_kautz.md §2](../dsp/op_m_modal_kautz.md#2-family-2-hilbert-ssb-lattice--carrier-modulation)).

### 4.3 Family 3: Polyphonic Phase-Locked & Intelligent Scale Pitch Shifters

`r[arch.families.f3-pitch]`

Analog and digital archetypes include the Eventide H3000, DigiTech Whammy, and EHX POG. SONA realizes polyphonic pitch shifting and shimmer via pooled bus `T` using centered Hermite-Hann windows, ±64 Hz delay ramps, 3-phase B-spline modulation, quadrature AM, passive convex `M_fb`, causal `M_series`, `eta_even` shimmer (`V_ceil = 4.0`), bipolar `g_loop`, and unitary freeze ([op_t_transport.md](../dsp/op_t_transport.md)).

### 4.4 Family 4: Hysteretic Dynamics, Noise Gates, Limiters & Ducking

`r[arch.families.f4-dynamics]`

Hardware archetypes span the Boss NS-2, Boss SG-1 Slow Gear, UREI 1176LN, SPL Transient Designer, and TC 2290. SONA models these behaviors cleanly with zero white-box gate or VCA special cases using per-cell `D_c` (`stereo_link ∈ [0, 1]`, bidirectional 0-FDIV `UnifiedLogKneeVca` spanning compression `slope > 0` and downward expansion/gating `slope < 0`, zero-at-silence `b_dyn * e`, causal `e_c -> L_{c+1}` modulation, and continuous `freeze_mix`).

### 4.5 Family 5: Sample-Rate Reducers, Bitcrushers & Non-Smooth Digital Quantizers

`r[arch.families.f5-bitcrusher]`

Hardware archetypes include the E-mu SP-1200 and WMD Geiger Counter. SONA evaluates pooled bus Q (36 B, routable across Node 0 and Node 2) in `quantize -> ZOH` order (4-FMA $C^1$ Hermite staircase quantizer -> wet blend -> `Q0.32` phase-wrap ZOH), paired with `S_c` (`AlgADAA1(4096, NR3)`, `wf_mix` $C^2$ wavefolding, and cross-lane `M_c` mixing per [op_n_paralru_and_polyadaa.md §2.3](../dsp/op_n_paralru_and_polyadaa.md#23-family-5-precomputed-reciprocal-zoh-sample-rate-reducer--bitcrusher)).

### 4.6 Family 6: Multi-Band Vocoders, Formant Vowels & Barberpole Tank

`r[arch.families.f6-formants]`

Analog archetypes include the EMS Vocoder 2000, EHX Talking Pedal, and Maestro Stage Phaser. SONA pairs 5-stage `L_0..L_4` passive ZDF `TPT-SVF` plus cross-lane `M_c` with `Node 2`'s two-step acoustic cascade (`T_dense` 32..128 monic taps + All-Pass-Chained `L_modal` 8..32 biquads + cascaded `T_sparse_ER` 8..32 room reflections; [op_m_modal_kautz.md](../dsp/op_m_modal_kautz.md)) and pooled `T` Schroeder diffusers across 44.1..384 kHz.

### 4.7 Family 7: Multi-Input Sidechain / 4CM / 7CM / WDW Units

`r[arch.families.f7-multi-input]`

Rig topologies include external 4CM/7CM dual-amp loops, auxiliary key sidechain compression and gating, and Wet-Dry-Wet (WDW) rigs. The outer host engine shell wraps an 8-Port Patchbay strictly at 1× host rate enforcing return-to-send isolation, `PreSpatialCore` (`s_cab`) or `DirectDry` WDW tapping (`ref[dsp.router.wdw-contract]`), and 64-tap / 16-tap / 4-tap parallel alignment tracking reported VM latency `PDC` (`ref[dsp.router.parallel-alignment]`) around pure 2-in / 2-out VM instances.

Inside each 2-in / 2-out VM instance, per-strip voltage-normalized Mid/Side entry (`w_in_mid`, `w_in_side`) and per-cell `D_c` (`stereo_link`, `R -> L` Aux-Key sidechain sensing, and `M_c` `ms_couple`) realize arbitrary sidechain keying and Mid/Side mastering with zero white-box routing flags.

---

## 5. End-to-End Trainer–Engine Isomorphism & Requirement Traceability

### 5.1 End-to-End Isomorphism Scope

`r[arch.isomorphism.guarantees]`

SONA establishes end-to-end capture–engine isomorphism across the shared portable 32-bit operator library, the deterministic zero-allocation 2-in / 2-out DSP virtual machine (`.dnam-bin` v5.0), the unified host/runtime/DRM shell (`.dnam`), compiled GPU compute shaders, and the four-pillar constructive residual-boosting + differentiable `GRA(u)` solver per [ADR-0022](../../adr/0022-sona-state-space-operator-and-webgpu-architecture.md) and [ADR-0030](../../adr/0030-sona-v5-seven-atom-interleaved-architecture.md).

### 5.2 Single-Source SONA Serialization & CPU/GPU Parity

`r[arch.isomorphism.sona-serialization]`

SONA v5.0 serializes continuous-time sample-rate-invariant parameters across 1, 2, 4, or 8 homogeneous `[L -> M -> D -> S] × 4 + L_4` strips (`w_in_mid/side`, five L stages, four M matrices + `ms_couple`, four D stages, four S stages with `wf_mix` and `rect_sign_mask`, and binary32 base `W_ro_L/R[24]`).

Acoustic and pooled buses serialize `T_dense` (32..128 monic taps), All-Pass-Chained `L_modal` (8..32 biquads), cascaded `T_sparse_ER` (8..32), `T_sparse_Mod` (1..4 quads, `tau_fb >= 64` on Node 1, up to 5.0 s / 2^20 frames, 16 Schroeder stages across 44.1..384 kHz), pooled P (328 B), pooled Q (36 B), and the unified Arena 0 D = 16 ControlBus GRA (`deg <= 3`, `GRA_MAX_XI = 64`, 81 targets, single cold half-precision `W_ro_head[8][2][24]`; [webgpu_and_varpro_solver.md §4.1](../training/webgpu_and_varpro_solver.md#41-zero-ulp-engine-capture-isomorphism-parity)).

### 5.3 Four-Pillar Constructive Residual-Boosting & Differentiable `GRA(u)` Pipeline

`r[arch.isomorphism.two-sweep]`

The SONA v5.0 Split-Precision 32-Bit WebGPU and 64-Bit Host VarPro Pipeline ([webgpu_and_varpro_solver.md](../training/webgpu_and_varpro_solver.md), [ADR-0030](../../adr/0030-sona-v5-seven-atom-interleaved-architecture.md)) executes four coordinated pillars:

| Solver Pillar | Mechanism & Bounded Complexity |
| :--- | :--- |
| **1. Analytical Acoustic & Modulation Seeding** | < 5 ms 2,048-bin ERB complex frequency-domain Vector Fitting for `[T_dense, L_modal, T_sparse_ER]`, 524,288-pt GCC-PHAT delay seeding, dual-peak `SSM-LFO` (<= 16 Hz + ±64 Hz), empirical `R = 3` repeatability baselines, and `DryGuide` Zone-0..3 + 36-ERB (`2D-RBA`) monic binary64 `uplo='U'` Cholesky VarPro. |
| **2. Sequential Wire-Snapped Constructive Strip Boosting** | Lock and snap Tier t - 1 to binary16 wire precision, cache lower-tier features, seed Tier t `L_0` at top-4 ERB residual peaks (`K <= 4` candidates), initialize `W_ro,t = 0` (0.000 dB step-0 monotonicity + quantization error cancellation), and solve 160..320 single-tier params via Empirical-Fisher L-BFGS / damped GN with pre-downsample `W_ro * Phi` contraction and 16,384-frame streamed BPTT (<= 4,096 B GPU SRAM). |
| **3. Block-Triangular Residual STAT** | Contract 256 × 256 (26 / 50 / 98 / 194 active columns) `uplo='U'` Gram matrices via 3 × 8-bit `i32` Ozaki (GPU) or `Wide192` (CPU) and solve `G_tt * w_t* = c_t - sum_{j<t} G_tj * w_j*` in < 0.2 ms with zero lower-tier mutation. |
| **4. End-to-End Differentiable `GRA(u)` Co-Training** | Co-train Strip 0 + Arena 0 `GRA(u)` on `{StarCenter} ∪ K_anchor` (6..8 max-divergence stems, `GRA(0) == 0` exact), train GRA end-to-end against 8-Domain UATT across all 30..90 stems and `MODE_A_SWEEP`, project onto < 5 µs `O(P + M)` BIBO bounds, emit < 10 ms 81-D `"GRAS"` vault summaries, and certify mode-matched Live/Master parity. |

### 5.4 Non-Stop 3-Phase Audit Wiring

`r[arch.isomorphism.audit-wiring]`

The solver pipeline combines startup variance gates, non-stop 3-phase clamping (`[CLAMP-RANGE]`, `[CLAMP-SWITCH]`, `[CLAMP-STABILITY]`, `[CLAMP-RAIL]`, `[CLAMP-DYNAMIC]`), and `[STAB-ZERO-DC]` / `O(P + M)` convex-hull BIBO certification across all 81 ControlBus targets inside the compile-time fixed tier profiles per [control_space_audit.md](../training/control_space_audit.md).

### 5.5 True-Stereo Input Preservation & 2-In / 2-Out / 8-Port Shell Routing

`r[arch.isomorphism.stereo-preservation]`

Stem extraction preserves 2-channel audio arrays $\mathbf{X} \in \mathbb{R}^{N \times 2}$ (Left/Right or Main/Aux) for pure 2-in / 2-out VM identification (Mid/Side strip entry, `M_c` `ms_couple`, `D_c` `stereo_link`, `L_modal`, and pooled T), while `1 -> 1` mono captures dispatch the 4-lane mono fast path (2× speedup, 0-ULP stereo parity) and the outer host shell enforces 8-Port Patchbay routing and post-VM M/S width.

### 5.6 Nested 4-Tier Fixed-Shape Extraction (Lite ⊂ Full ⊂ Pro ⊂ Ultra)

`r[arch.isomorphism.nested-bus]`

SONA builds a fixed-shape nested 4-tier hierarchy matching `REQ-5` across Lite, Full, Pro, and Ultra profiles (`[1, 2, 4, 8]` strips = 8 / 16 / 32 / 64 stereo lanes).

Captured models persist v5.0 `"sona"` runtime weights (`WGHT`), cached StarCenter trajectories, Block-Triangular `uplo='U'` sufficient statistics (`STAT`), and per-stem 81-D Gauss-Newton GRA summaries (`GRAS`) inside `.dnam-proj` per [project_container_format.md §2.3](../containers/project_container_format.md#23-block-triangular-stat-uplo--u--per-stem-81-d-gras-summaries).

### 5.7 Cross-Cutting Structural Invariants

`r[arch.refinements.summary]`

Seven orthogonal atoms (homogeneous `[L -> M -> D -> S] × 4 + L_4` strips plus pooled T, P, and Q) execute unconditionally across Node 0, Node 1 (`tau_fb >= 64`), and Node 2 (`s_cab` cabinet-then-room cascade) under Core-Only 2-mode multirate (`HB31_LIVE`/`DECIM47_LIVE` PDC = 20/20/3 vs Master `HB63+23`/`DECIM63_MASTER` + `Box2` PDC = 38/32/3) across 44.1..384 kHz.

Continuous-time sample-rate-invariant wire units hydrate once at load (including cold 8× `T_dense` Kaiser polyphase <= 1,024 taps and Schroeder scaling through 384 kHz), while strip-major 4-frame micro-chunk register pinning guarantees 0-ULP `process(1) == process(16)`, 0-ULP lower-tier invariance across Lite..Ultra, and 0-ULP `1 -> 1` mono-to-stereo equivalence.

Compiled GPU compute shaders execute fused L+M (4,096 B SRAM) and D+S (2,064 B SRAM) scans, pre-downsample `W_ro * Phi` contraction, and 32-bit Ozaki reductions inside <= 15.0 KiB SRAM and <= 1.5 GiB WebGPU / <= 512 MiB async WASM Worker Pool budgets (`REQ-4.2`, `REQ-4.3`).

Execution-ordered cache-locked working sets (4,032 B Lite 2× = 63 CL, 16× = 63.0 KiB <= 64 KiB, and 6,528 / 11,136 / 19,136 B inside 8,192 / 16,384 / 32,768 B ceilings) and 64-byte-aligned v5.0 arenas keep `.dnam-bin` Arena 0 control-complete (D = 16, `REQ-5.6`) with live-carrier Tardos + `SO(4)`/`SO(8)` buyer watermarking (`REQ-8.5`).

### 5.8 Canonical SONA Requirement Realization Matrix (`REQ-1`–`REQ-8.8`)

`r[arch.verification.matrix]`

| Goal ID | Requirement Domain | SONA v5.0 Architectural Realization | Canonical Specifications |
| :--- | :--- | :--- | :--- |
| **`REQ-1`** | **Model Classes & Accuracy** | Homogeneous `[L -> M -> D -> S] × 4 + L_4` strips (`[1, 2, 4, 8]`) + pooled `{T, P, Q}` (Node 0/1/2, AP-chained `L_modal`, monic `T_dense`, cascaded `T_sparse_ER`) across 44.1..384 kHz. | [op_t_transport.md](../dsp/op_t_transport.md), [op_m_modal_kautz.md](../dsp/op_m_modal_kautz.md), [op_n_paralru_and_polyadaa.md](../dsp/op_n_paralru_and_polyadaa.md) |
| **`REQ-1.5`** | **Full-Rig Multi-Control Modeling** | Unified Arena 0 D = 16 ControlBus GRA (`deg <= 3`, `GRA_MAX_XI = 64`, 81 targets, per-lane `z_stage[16]` hoist, `slot31_r`) + 4-frame micro-ramp (`K_ctrl = 16..128`). | [parametric_control_bus.md](../dsp/parametric_control_bus.md), [webgpu_and_varpro_solver.md](../training/webgpu_and_varpro_solver.md) |
| **`REQ-1.9`** | **Universal Black-Box Runtime & Solver** | Fixed unconditional 7-atom tier basis parameterized strictly by learned weights (`ref[arch.pillars.universal-black-box]`, `ref[repo.code.universal-black-box]`), zero white-box sub-circuits, zero bypass flags, and data-driven ID. | [sona_architecture.md §1.1](#11-four-foundational-pillars-of-sona), [project_and_documentation_quality.md §1](project_and_documentation_quality.md#1-static-type-safety--package-import-boundaries) |
| **`REQ-2`** | **Quality, Control Bus & Tempo Sync** | 8-Domain UATT (`MinPhaseErbletBank`, coherence-gated `UattScore` + JND monotonicity, non-blocking advisories), Quad-LFO ControlBus, and < 5 µs `O(P+M)` convex-hull BIBO clamping. | [psychoacoustic_quality_and_tiers.md](psychoacoustic_quality_and_tiers.md), [control_space_audit.md](../training/control_space_audit.md) |
| **`REQ-2.5`** | **MIDI / Host Tempo Sync** | 20–400 BPM `Q64`/`Q32` physical `PeriodMs`/`FrequencyHz` tempo tracking (`TSYN` rows + `sub == 0` `P`/`T`/`q2` beat-phase relock + 3 Lobatto anchors, 0-ULP Live↔Master↔384k parity). | [parametric_control_bus.md §7](../dsp/parametric_control_bus.md#7-host-midi-and-tap-tempo-synchronization-req-25) |
| **`REQ-3`** | **Capture Vault Editing & Capsule Persistence** | Single-file `.dnam-proj` v5.0 (`DNPJ`), 2.0–2.5 s 32-bit float `INPC`/`STMC` capsules, Block-Triangular `STAT` (< 0.2 ms) + 81-D `GRAS` (< 10 ms), HTTP Range sync, and Two-Path Vault editing. | [iterative_resume_and_caching.md](../training/iterative_resume_and_caching.md), [project_container_format.md](../containers/project_container_format.md) |
| **`REQ-4`** | **Portable 32-Bit WebGPU + 64-Bit Host Training** | Single-source portable kernels + compiled GPU shaders (4,096 B `L+M` / 2,064 B `D+S` SRAM), async WASM Worker Pool + multi-core CPU pool (`REQ-4.3`), and Ozaki + Zone/ERB VarPro. | [webgpu_and_varpro_solver.md §3](../training/webgpu_and_varpro_solver.md#3-wide-significand-gram-contraction--cross-platform-accuracy) |
| **`REQ-5`** | **Multi-Tier Slimmable Scaling** | Compile-time nested `[1, 2, 4, 8]` strips (8 / 16 / 32 / 64 lanes), constructive wire-snapped boosting, zero-mutation `.dnam-bin` truncation, 48-fr crossfade, and Arena 0 D = 16 Lite rank preservation. | [sona_architecture.md §2–§3](#2-4-tier-slimmable-simd-hierarchy-lite--full--pro--ultra), [dnam_binary_format.md](../containers/dnam_binary_format.md) |
| **`REQ-6`** | **Embedded Real-Time Execution** | `>= 16×` Lite 2× (4,032 B = 63.0 KiB L1D) and 6,528 / 11,136 / 19,136 B inside 8,192 / 16,384 / 32,768 B ceilings @ 48 kHz on Cortex-A76, 4-frame micro-chunks (0-ULP `1 == 16`), zero FDIV/FSQRT/IDIV/allocs. | [sona_architecture.md §1–§2](#1-executive-summary--core-architectural-pillars) |
| **`REQ-7`** | **Unclipped 32-Bit Signal Chain, Topologies & Stability** | ±100.0 (+40 dBFS) certified unclipped envelope, ±1e9 all-finite safety guards, 1→1 (4-lane fast path)/2→1/1→2/2→2 topologies (0-ULP Mid/Side parity), and 3-phase control clamping. | [router_and_crossbar_topology.md](../dsp/router_and_crossbar_topology.md), [control_space_audit.md](../training/control_space_audit.md) |
| **`REQ-8.1`–`REQ-8.8`** | **Provenance, Enclave DRM, Watermarking & Compact Containers** | RFC 8785 JCS header digest, suite-agile `DAU2`/`DAI2`/`DSA2` RFC 10073 signatures, SLH-DSA-SHAKE-192s OEM roots, ML-KEM-1024 + P-384 HPKE, live-carrier Tardos + `SO(4)`/`SO(8)` buyer gauge (`<= -110 dB` null), < 0.1 ms `.dnam-prev`, and v5.0 containers. | [provenance_and_enclave_drm.md](../security/provenance_and_enclave_drm.md), [watermarking_and_marketplace.md](../security/watermarking_and_marketplace.md), [dnam_binary_format.md](../containers/dnam_binary_format.md) |

---

## 6. Subsystem Specification Index

`r[arch.index.subsystems]`

The tables below index every canonical specification and active architectural decision record across the DNAM architecture.

| Domain | Specification | Scope & Primary Subsystems |
| :--- | :--- | :--- |
| **Architecture** | [psychoacoustic_quality_and_tiers.md](psychoacoustic_quality_and_tiers.md) | 8-Domain UATT (`MinPhaseErbletBank`, `5-View Skew`, Diagonal Bispectrum, non-blocking creator advisories), mode-matched qualification, coherence-gated `UattScore` & JND monotonicity (`ref[qual.tiers.floors-not-stopping-criteria]`). |
| **Architecture** | [project_and_documentation_quality.md](project_and_documentation_quality.md) | Repository 5-layer diamond code boundaries, strict typing, modular decomposition, constant evaluation, black-box purity, and documentation guardrails (`r[repo.*]`). |
| **Real-Time DSP** | [op_t_transport.md](../dsp/op_t_transport.md) | Pooled Temporal Bus `T` (Node 0/1/2, `tau_fb >= 64` mid-strip, `T_dense` 32..128 monic FIR, cascaded `T_sparse_ER` 8..32, `T_sparse_Mod` 1..4 quads up to 5.0 s, Schroeder 44.1..384 kHz, unitary freeze). |
| **Real-Time DSP** | [op_m_modal_kautz.md](../dsp/op_m_modal_kautz.md) | Passive 2×2 `TPT-SVF` (`L_0..L_4`), All-Pass-Chained `L_modal` (8..32 biquads realizing bilinear Kautz basis), and pooled bus `P` (328 B `H1`, `g_trk`, `T1+`, 4× `Q0.32` phasors @ `f_{s,core}`). |
| **Real-Time DSP** | [op_n_paralru_and_polyadaa.md](../dsp/op_n_paralru_and_polyadaa.md) | Per-cell dynamic atom `D_c` (`UnifiedLogKneeVca`, `stereo_link`, `P -> D` AM, `b_dyn * e`, `e_c -> L_{c+1}`), waveshaper `S_c` (`AlgADAA1(4096, NR3)`, `C²` wavefolder, delay-matched `lin_mix`, `[STAB-ZERO-DC]`), and pooled `Q` (36 B). |
| **Real-Time DSP** | [router_and_crossbar_topology.md](../dsp/router_and_crossbar_topology.md) | Pure 2×2 VM at `f_{s,vm} == f_{s,host}` (Node 0/1/2, `HB31_LIVE` / Master 4×, `[1, 2, 4, 8]` strips, `WDW` `s_cab` partition), 1× host 8-Port Patchbay via PDC, and continuous-time ZOH hydration. |
| **Real-Time DSP** | [parametric_control_bus.md](../dsp/parametric_control_bus.md) | Unified Arena 0 D = 16 ControlBus GRA (`deg <= 3`, `GRA_MAX_XI = 64`, 81 targets, per-lane `z_stage[16]`, `O(P+M)` BIBO hull), `K_ctrl = 16..128`, 4-frame micro-ramp, `slot31_r`, and `TSYN` lock. |
| **Training & Audit** | [webgpu_and_varpro_solver.md](../training/webgpu_and_varpro_solver.md) | Four-pillar SONA v5.0 solver (< 5 ms ERB Vector Fitting, Zone/ERB VarPro, Block-Triangular `STAT`, constructive wire-snapped strip booster, end-to-end `GRA(u)` hypernetwork, 4,096 B / 2,064 B GPU scans). |
| **Training & Audit** | [iterative_resume_and_caching.md](../training/iterative_resume_and_caching.md) | Dual-space factored control stem resume, < 0.2 ms `STAT` / < 10 ms `GRAS` zero-WAV Vault editing, and capsule compaction. |
| **Training & Audit** | [control_space_audit.md](../training/control_space_audit.md) | Non-stop 3-phase control-space audit, < 5 µs `O(P+M)` 81-row BIBO certification, and 54-D `NW-PANAMA` corner recommendation. |
| **Training & Audit** | [capture_and_alignment.md](../training/capture_and_alignment.md) | Hardware excitation, multi-mic calibration, 524,288-pt GCC-PHAT delay seeding, and PDC-aware alignment. |
| **Containers** | [dnam_binary_format.md](../containers/dnam_binary_format.md) | 64-byte-aligned v5.0 `"sona"` binary format stack (continuous-time `.dnam-bin` `DNBN` and `.dnam` shell container). |
| **Containers** | [project_container_format.md](../containers/project_container_format.md) | Single-file cloud-ready `.dnam-proj` v5.0 (`DNPJ`) Capture Vault container (`STAT`, `GRAS`, `DNPR` `modal_poles_q8[16]`). |
| **Security** | [provenance_and_enclave_drm.md](../security/provenance_and_enclave_drm.md) | Suite-agile PQC signatures, SLH-DSA OEM roots, ML-KEM-1024 + P-384 HPKE enclave DRM, and protection profiles. |
| **Security** | [watermarking_and_marketplace.md](../security/watermarking_and_marketplace.md) | Live-carrier Tardos watermarking, 0-ULP signed-permutation + `SO(4)`/`SO(8)` buyer gauge, structural fingerprint, and < 0.1 ms `.dnam-prev` synthesis. |

| Active ADR | Decision Topic |
| :--- | :--- |
| [ADR-0005](../../adr/0005-contractive-rotor-hilbert-and-t1-tracker.md) | Contractive rotor, Hilbert H1 lattice, and T1 tracker |
| [ADR-0006](../../adr/0006-model-declared-delays-and-tank-feedback-guard.md) | Model-declared delays and tank feedback guard |
| [ADR-0007](../../adr/0007-exact-integer-control-bus-and-tempo-inversion.md) | Exact-integer control bus and tempo inversion |
| [ADR-0009](../../adr/0009-jcs-prefix-signing-hpke-and-preview-containment.md) | JCS prefix signing, HPKE sealing, and preview containment |
| [ADR-0010](../../adr/0010-rust-reference-spec-rules-and-madr-decisions.md) | Architectural specification rules and MADR decisions |
| [ADR-0013](../../adr/0013-typescript-sdk-architecture-and-dual-target-runtime.md) | Managed host SDK architecture and dual-target runtime |
| [ADR-0015](../../adr/0015-realtime-host-concurrency-spsc-and-telemetry-seqlock.md) | Real-time host concurrency, SPSC, and telemetry seqlock |
| [ADR-0016](../../adr/0016-codesigned-disjoint-comb-stimulus-and-null-homing-capture.md) | Co-designed disjoint-comb stimulus and null-homing capture |
| [ADR-0018](../../adr/0018-signal-chain-fixtures-crate-and-whitebox-distillation.md) | Signal-chain verification fixtures and white-box distillation |
| [ADR-0019](../../adr/0019-simd-kernel-architecture-and-realtime-execution-optimizations.md) | SIMD kernel architecture and real-time execution optimizations |
| [ADR-0020](../../adr/0020-modular-monorepo-and-dnam-proj-container.md) | Modular monorepo and `.dnam-proj` container |
| [ADR-0022](../../adr/0022-sona-state-space-operator-and-webgpu-architecture.md) | SONA state-space operator and WebGPU architecture |
| [ADR-0026](../../adr/0026-core-only-multirate-offline-and-crossbar-latency-invariance.md) | Core-Only 2-mode multirate (`Live`/`Master` + `Box2`) and host-rate perimeter invariance |
| [ADR-0027](../../adr/0027-min-phase-erblet-uatt-metrics-and-advisory-fidelity.md) | Minimum-phase 36-ERB ERBlet, 8-Domain UATT perceptual metrics, non-blocking creator advisories, and `min_certified_tier` stratification |
| [ADR-0030](../../adr/0030-sona-v5-seven-atom-interleaved-architecture.md) | SONA v5.0 seven-atom interleaved architecture (`{L, M, D, S}` strips + `{T, P, Q}` pooled buses), `HB31_LIVE`, unified Arena 0 `D = 16` `ControlBus`, continuous-time wire, live-carrier watermarking, constructive boosting, and JND monotonicity |
| [ADR-0031](../../adr/0031-suite-agile-post-quantum-container-security.md) | Suite-agile post-quantum container security (SLH-DSA-SHAKE-192s OEM roots, RFC 10073 `MLDSA87-ECDSA-P384-SHA384` `DAU2`/`DAI2`/`DSA2` & `.dnam-proj` `AUTH`, and `draft-ietf-hpke-pq` ML-KEM-1024 + P-384 HPKE) |
