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

This specification defines the State-Space Operator Neural Architecture (SONA v5.0) for **Dynamic Neural Audio Modeler (DNAM)** across its portable 32-bit operator library, deterministic zero-allocation DSP virtual machine, compiled GPU compute shaders, unified client runtime, and Circuit-Union plus Anchored Functional-ANOVA Rational-Simplicial (AFARS) solver.

SONA v5.0 unifies analog, digital, and acoustic hardware inside a pure 2-in / 2-out DSP virtual machine running unconditionally at host rate `f_{s,vm} == f_{s,host}` across 44.1–384 kHz. Its complete seven-atom physical basis pairs four homogeneous per-cell stream atoms (L, M, D, S) executed in fixed `[L -> M -> D -> S] × 4 + [L_4 -> M_4 -> L_5]` order over 8-lane stereo strips (4 left plus 4 right lanes per strip, scaled by pure 2× doubling at 1, 2, 4, or 8 strips) with three shared pooled bus atoms (T, P, Q).

Every resonant and modal pole—spanning pre-EQ, tone stacks, wah sweeps, speaker cone breakup, Helmholtz port resonance, output transformer iron, and cabinet voicing switches—executes inside the coupled SIMD/GPU strip `[L -> M]` stages (6 L stages and 5 M mixers per strip = 24, 48, 96, or 192 total coupled biquads per channel, including 8, 16, 32, or 64 post-`S_3` coupled modal biquads independently addressed by `AFARS`).

A single unified 1× pooled temporal delay bus T pairs 16, 32, 48, or 64 continuous-lag damped reflection taps with 1 to 4 modulated/feedback quads and 0, 8, 12, or 16 Schroeder FDN stages driven by the unified Arena 0 AFARS ControlBus (11,968 B, up to 128 tier-sorted unaliased targets plus dense `z_head[0..8]`).

A unified runtime spans web, desktop, and DAW plugin hosts alongside asynchronous off-main-thread Web Workers and deterministic multi-core CPU/WebGPU training workers (`REQ-4.3`), cleanly decoupled from the lean 4,160 B Lite hot L1D real-time audio-thread VM (`SONA_V5_HOT_L1D_BYTES` = 4,160 / 6,784 / 12,032 / 21,504 B across Lite..Ultra, `REQ-6.1`).

For implementation-agnostic requirements, see [system_goals_and_requirements.md](../../requirements/system_goals_and_requirements.md). For psychoacoustic quality tiers, see [psychoacoustic_quality_and_tiers.md](psychoacoustic_quality_and_tiers.md). For architectural rationales and trade-offs, see [ADR-0030](../../adr/0030-sona-v5-seven-atom-interleaved-architecture.md), [ADR-0026](../../adr/0026-core-only-multirate-offline-and-crossbar-latency-invariance.md), [ADR-0027](../../adr/0027-min-phase-erblet-uatt-metrics-and-advisory-fidelity.md), [ADR-0022](../../adr/0022-sona-state-space-operator-and-webgpu-architecture.md), [ADR-0015](../../adr/0015-realtime-host-concurrency-spsc-and-telemetry-seqlock.md), [ADR-0019](../../adr/0019-simd-kernel-architecture-and-realtime-execution-optimizations.md), and [ADR-0020](../../adr/0020-modular-monorepo-and-dnam-proj-container.md).

---

## 1. Executive Summary & Core Architectural Pillars

### 1.1 Four Foundational Pillars of SONA

SONA v5.0 establishes four foundational pillars across seven-atom real-time audio execution, unified Arena 0 `ControlBus` (`AFARS`) modulation, continuous-time 64-byte-aligned v5.0 binary containers, and deterministic Circuit-Union plus closed-form `AFARS` assembly and mode-matched constructive strip boosting.

#### 1.1.1 Pillar 1: Dual-Space Factored Control Architecture

`r[arch.pillars.dual-space-control]`

SONA factors unified Arena 0 AFARS natural-coordinate trajectories—up to 128 tier-sorted unaliased targets plus fixed-offset SO(8)-closed dense `z_head[0..8]`—and per-strip cold half-precision `W_ro_head[8][2][28]` subspace coordinates from the gauge-fixed shared board $\Theta_{\text{board}}$ to enable < 0.2 ms `STAT` and < 2 ms `"GRAS"` pullback-capsule zero-WAV Capture Vault stem editing per [iterative_resume_and_caching.md §1.2](../training/iterative_resume_and_caching.md#12-two-path-vault-editing--dependency-digests).

#### 1.1.2 Pillar 2: Unified Self-Similar Dual-Rate Control Plane (`ControlBus` `AFARS`)

`r[arch.pillars.dual-rate-plane]`

ControlBus `AFARS` executes at 4-frame aligned cadence `K_ctrl(f_{s,vm}) = 4 * max(2, round(f_{s,vm} / 12_000.0))` across 44.1–384 kHz (`K_ctrl = 16` at 44.1/48 kHz, `K_ctrl = 128` at 352.8/384 kHz, `gcd(K_ctrl, 4) = 4`), ramping active tier-sorted targets (`0..tier_target_end[active_tier]`) and dense `z_head[0..8]` via 4-frame micro-ramps (`alpha_chunk = 4.0 / K_ctrl`, 16..64 frames on switch toggle) while skipping with zero static MACs when idle.

Across sample rates and render modes, the VM locks the perimeter (`D_0` sensing, unified 1× temporal bus T, pooled Q, and ControlBus) unconditionally to host rate $f_{s,\mathrm{vm}} = f_{s,\mathrm{host}}$ (44.1–384 kHz) with $\rho_{\mathrm{vm}} = 48000 / f_{s,\mathrm{vm}}$, while only pooled bus P and the homogeneous `[L -> M -> D -> S] × 4 + [L_4 -> M_4 -> L_5]` strips switch between Live and Master core oversampling.

All four tiers (Lite, Full, Pro, Ultra) evaluate `CoreOversampler` with $M_{\mathrm{core}} = \min(M_{\mathrm{target}}, \lfloor 384000.0 / f_{s,\mathrm{host}} \rfloor)$ (`M_target = 2` in Live, `M_target = 4` in Master), giving $f_{s,\mathrm{core}} = M_{\mathrm{core}} f_{s,\mathrm{vm}} \le 384{,}000.0$ and $\rho_{\mathrm{core}} = 48000 / f_{s,\mathrm{core}}$.

Cold load hydrates continuous-time wire parameters once for the active host rate: strip `L_0..L_5` cutoff tangents $g_{\mathrm{host}} = \tan(\pi f_c / f_{s,\mathrm{core}})$ and damping $k$, D decay poles $1 - e^{-1/(\tau f_{s,\mathrm{core}})}$, unified 1× T continuous-lag damped reflection delays across 16, 32, 48, or 64 taps in constant `O(K)` MACs plus modulated quad lags and Schroeder delays across 44.1–384 kHz, and P/Q phase increments.

Each `K_ctrl` tick updates the unified Arena 0 AFARS control table (11,968 B Functional-ANOVA switch, Möbius 1D spline, and 2D/3D clique tables), Log-u8 inertia slew, 4× Q0.192 skewed LFOs with 0.0 Hz brake and live TSYN lock, stereo-symmetric D_0 Padé-saturated envelope feedback `q_env[0..4]`, and 4-frame micro-ramp targets ([router_and_crossbar_topology.md](../dsp/router_and_crossbar_topology.md)), with Master delaying core snapshots through a rate-aware 3- or 2-microchunk cold delay ring.

#### 1.1.3 Pillar 3: Unified All-Tier Arena 0 `AFARS` `ControlBus`

`r[arch.pillars.cp1-projections]`

SONA v5.0 supports $P \in [0, 16]$ physical controls via the fixed 11,968 B Arena 0 AFARS control table—9 switch rows, 20 Möbius Padé-[1/1] 1D curves with 128 terms, 4 2D/3D cliques with 32 terms, 80 dynamic 12-ch edges, and fixed-offset SO(8)-closed dense `z_head[0..8]`—alongside TSYN tempo tables and binary32 base `W_ro` (224 B per strip) stored inside Layer 0 Arena 0 per [dnam_binary_format.md](../containers/dnam_binary_format.md).

Because `target_ids[0..128]` is monotonically sorted by `owner_tier` via `tier_target_end[4]` inside Arena 0, lossless prefix truncation to Lite (`REQ-5.6`) preserves 100% of Lite parametric control rank at 0 ULP with zero overflow streams and unchanged `ARENA_TIER_BYTES`. At every 3 kHz microchunk hoist, unaliased `AFARS` targets hydrate strip and bus registers at 0 B extra 48 kHz hot state, while under-1.5 µs Bernstein convex-box BIBO certification bounds every target ([parametric_control_bus.md §2.3](../dsp/parametric_control_bus.md#23-unified-arena-0-controlbus-v5-latent-scaling)).

#### 1.1.4 Pillar 4: Universal Trainable & Data-Programmable Black-Box Runtime (`REQ-1.9`)

`r[arch.pillars.universal-black-box]`

Every SONA v5.0 tier executes a fixed, unconditional 2-in / 2-out mathematical basis parameterized strictly by learned weights, with zero white-box sub-circuits, zero hardcoded crossover frequencies, and zero conditional stage-bypass flags.

Signal flow passes through `D_0` front-end sensing, optional pre-core pooled Q blend, `CoreOversampler` (Live 2× `HB31_LIVE` up + `DECIM47_LIVE` down, Master 4× `HB63+z^-1+HB23` up + `DECIM63_MASTER` down, or 1× 3-tap sharpener at 352.8..384 kHz), pooled bus P clocked post-upsampler at `f_{s,core}`, and 1, 2, 4, or 8 homogeneous `[L -> M -> D -> S] × 4 + [L_4 -> M_4 -> L_5]` strips coupled to a single unified 1× pooled temporal delay bus T.

Each strip enters `L_0` via causal lower-triangular 3-source voltage-normalized Mid/Side Strip-Highway projection `(u_in, s_core_<t, v_T)` (0.000000 ULP 1→1, 1→2, and centered 2→2 parity per `REQ-7.4`), summing host input `u_in` with frozen lower-tier core output `s_core_<t` at $f_{s,\mathrm{core}}$ for tiers $t \ge 1$ (chaining up to 4 tiers = 16 serial nonlinear stages with 0 extra oversampler crossings).

Top-of-frame 1× temporal return $v_T$ supplies the third causal ingress source with lag $\tau \ge 4$ host frames constrained to tiers $\le t(s)$, gating $v_T$ upsampling to 0 cycles when `w_in_t == 0`.

Each strip emits 28 orthogonal readout features (8 binomially delay-matched LP/BP taps from `L_2`, 8 LP/BP taps from `L_4`, and 12 LP/BP/HP taps from `L_5`) through binary32 `W_ro_L/R[28]` and `g_strip[0..8]` into 2Ch/1Ch downsampling (`y_strips`).

The unified 1× delay bus T evaluates 16, 32, 48, or 64 continuous-lag damped reflection taps alongside 1 to 4 modulated/feedback quads and 0, 8, 12, or 16 Schroeder FDN stages to form `y = y_strips + y_T + G_di * u_pdc` (with optional post-core pooled Q delta).

### 1.2 The SONA Architectural Breakthrough

```mermaid
flowchart LR
    In["Host 2x2 L/R (or 1x1 Mono Fast Path)"] --> SenseQ["D_0 Sensing + Opt. Pre-Core Pooled Q (36 B ZOH/Crush)"]
    SenseQ --> Up["CoreOversampler Up (Live 2x HB31_LIVE / Master 4x HB63+z^-1+HB23 / 1x Bypass)"]
    Up --> BusP["Pooled Atom P (328 B Hilbert/T1Plus/Phasor @ f_s,core, 0-Samp Skew)"]

    subgraph Core ["Homogeneous [L -> M -> D -> S] x 4 + [L_4 -> M_4 -> L_5] Strip-Highway ([1, 2, 4, 8] Strips, 0-ULP Lower-Tier Invariance)"]
        Hwy["3-Source Causal M/S Ingress: (u_in, s_core_<t @ f_s,core, v_T @ tau >= 4)"]
        C0["Cells 0..1: L0 -> M0 -> D0 (LogKneeVCA/Gate + P->D AM + Stereo q_env) -> S0 -> L1 -> M1 -> D1 -> S1 (+0.50)"]
        C2["Cells 2..3: L2 (8 [LP,BP] Taps via Binomial) -> M2 -> D2 -> S2 -> L3 -> M3 -> D3 -> S3 (+1.00; z^-1@4x + Box2)"]
        Tail["Post-S3 0.000-Delay Coupled Modal Tail: L4 (8 [LP,BP] Taps) -> M4 -> L5 (12 [LP,BP,HP] Taps)"]
        Hwy --> C0 --> C2 --> Tail
    end

    BusP --> Core
    BusP -. "Shared P Carrier Mod (P -> L, P -> D, sub0 -> T) + Arena 0 AFARS ControlBus (128 Unaliased Targets + Dense z_head)" .-> Core
    Core --> Wro["f32 W_ro_L/R[28] + g_strip[0..8] -> DECIM47/DECIM63/Sharp3 (PDC: 20/20/3 Live, 38/32/3 Master) -> y_strips"]
    Wro --> BusT["Unified 1x Pooled Temporal Bus T: [16,32,48,64] Damped Reflections (tau >= 1) + [1..4] Quads + [0,8,12,16] Schroeder FDN -> y_T"]
    BusT -. "v_T (tau >= 4, Gated 0 Cycles if w_in_t == 0)" .-> Core
    Wro & BusT --> Out["y = y_strips + y_T + G_di * u_pdc (+ Opt. Post-Core Q) -> Zero-DC & 1e9 Safety Out"]
```

Four serial `S_c` stages sum naturally to +1.000000 exact integer host sample when $M_{\mathrm{core}}$ is 2 or 4 (+2.000000 when $M_{\mathrm{core}} = 1$ at 352.8–384 kHz), aligning the coupled post-`S_3` `[L_4 -> M_4 -> L_5]` modal tail (8 `[LP, BP]` taps from `L_4` plus 12 `[LP, BP, HP]` taps from `L_5`) directly on an integer sample boundary at 0 completion delay.

To match `L_4` and `L_5`'s exact sinc droop, `L_2`'s 8 `[LP, BP]` taps apply binomial `[1, 2, 1]/4` smoothing in 1×/2× (+0 B hot strip state) and `[1, 4, 6, 4, 1]/16` smoothing in Master 4× (cold state).

Rate-bracketed sinc-equalized decimation pairs `HB31_LIVE` up + 47-tap `DECIM47_LIVE` down (488 B 2Ch hot state + 16 B 1× sharpener) with Master `HB63+z^-1+HB23+Box2` + 63-tap `DECIM63_MASTER` and a 3-tap 352.8..384 kHz sharpener, locking exact integer PDC = 20 / 20 / 3 (Live) and 38 / 32 / 3 (Master) with <= 0.04 dB < 0.06 dB single-weight active-strip 0..20 kHz passband parity across all 8 standard sample rates (44.1..384 kHz, `REQ-5.5`).

Pooled bus P (328 B shared once) clocks post-upsampler at `f_{s,core}` via exact bit-shift `inc_core = inc_1x >> log2(m_core)` with `sub == 0` TSYN beat-phase relock synchronized to 1× T and ControlBus `q2`, delivering 0-ULP Live ↔ Master ↔ 384 kHz LFO phase parity.

Meanwhile, the single-source 32-bit portable operator library compiles identically to CPU vector targets and ahead-of-time GPU compute shaders requiring strictly <= 4,096 B workgroup shared memory (4,096 B fused L+M 2×2 Blelloch scan and <= 3,136 B fused D+S 2-step `Quasi-ELK` scan + pointwise epilogue, 3.75× below the 15,360 B `REQ-4.2` ceiling).

#### Dual-Rate (48 kHz Audio vs. 3 kHz Control) SONA Execution Lifecycle

`r[arch.lifecycle.dual-rate]`

Host parameter updates apply at the control boundary in timestamp order, with DAW automation taking precedence over live Studio or MIDI events on exact-timestamp ties per [parametric_control_bus.md](../dsp/parametric_control_bus.md):

```mermaid
sequenceDiagram
    autonumber
    participant Host as Host Engine Shell (8-Port 4CM/DirectDry WDW Patchbay)
    participant CtrlM as ControlBus Modulators (D0 q_env[0..4] & 4x Q0.192 LFOs)
    participant CtrlN as Arena 0 AFARS ControlBus (11,968 B)
    participant Audio as Pure 2x2 VM (Strip-Highway, HB31/Master, Unified 1x T & Pooled P/Q)

    Host->>CtrlM: Latch stereo-symmetric D0 q_env[0..4] at K_ctrl (16 @ 44.1/48k)
    CtrlM->>CtrlM: Advance 4x Q0.192 LFOs (Log-u8 inertia + 0.0 Hz brake + TSYN lock) & q2
    CtrlM->>CtrlN: Latch switch_opts, normalized knobs u, q2 & Padé-saturated q_env
    alt Controls dirty, TSYN active, switch ramping, or modulators active
        CtrlN->>CtrlN: Evaluate ANOVA Switches + Möbius 1D Splines + 2D/3D Cliques + 12-Ch Edges
        CtrlN->>Audio: Emit tier-sorted targets[0..tier_target_end[t]] & SO(8)-closed z_head[0..8]
    end
    loop Per 4-frame microchunk at f_s,vm == f_s,host (1-frame peel on remainder)
        Audio->>Audio: Step 4-frame micro-ramp & hydrate unaliased strip/bus registers (0 FDIV)
        Host->>Audio: D_0 Sensing + Opt. Pre-Core Q -> CoreOversampler Up (2Ch/1Ch) -> Pooled P @ f_s,core
        Audio->>Audio: Strip-Major [L -> M -> D -> S] x 4 + [L_4 -> M_4 -> L_5] over (u_in, s_core_<t, v_T) -> f32 W_ro[28] -> Down
        Audio->>Audio: Unified 1x T ([16..64] reflections + [1..4] quads/FDN) -> y = y_strips + y_T + G_di*u_pdc (+ Opt. Post Q) -> Out
    end
```

Cold init and `reset()` zero dynamic modulators and `env_states`, set `lfo_phasors` to unit identity, evaluate `AFARS` with skewed identity `q2` and zeroed `q_env[0..4]`, pre-fill the rate-aware `Master` cold control delay ring (3 microchunks at 4×, 2 microchunks at 2×), and snap `current_targets = target_values` ahead of frame 0:

```text
lfo_phases_q192 = [[0; 3]; 4],  lfo_phasors = [[1.0, 0.0]; 4],  rate_delta_state = [0.0; 4],  q_env = [0.0; 4]
ctrl_sub_counter = 0,  sample_tick = 0,  current_targets = target_values,  z_head = z_head_target
```

At frame 0 and every `ctrl_sub_counter == 0` (`K_ctrl = 4 * max(2, round(f_{s,vm} / 12_000.0))` giving 16 at 44.1/48 kHz and 128 at 352.8/384 kHz), Arena 0 `ControlBus` runs `AFARS` deterministically when active (zero static MACs when idle), feeding 4-frame micro-ramps (`alpha_chunk = 4.0 / K_ctrl`, 16..64 frames on switch toggle).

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
| **`L`** | Stream | Linear Frequency, Modal & Phase Shaping: passive 2×2 ZDF `TPT-SVF` (`L_0..L_5` = 6 stages per strip; 24, 48, 96, or 192 coupled biquads/ch, including 8, 16, 32, or 64 post-`S_3` coupled modal biquads independently addressed by `AFARS`) | 64 B / stage | 0.000 samp | `O(log₂ N)` 2×2 Blelloch (<= 4,096 B fused `L+M`) |
| **`M`** | Stream | Spatial / Band Cross-Lane Mixing: stateless contractive 4×4 lane mixer `M_c` (`M_0..M_4` = 5 stages per strip coupling `L_4` into `L_5`) + `ms_couple` stereo cross-feed | 0 B | 0.000 samp | Register epilogue of `L` (0 B extra SRAM) |
| **`D`** | Stream | Bidirectional Asymmetric Envelope, Flux & Bias Dynamics: branchless C² asymmetric `ParaLRU` (`tau_atk_inv_hz`, `tau_rel_inv_hz`), `stereo_link ∈ [0, 1]`, 0-FDIV `UnifiedLogKneeVca` (compression `slope > 0` & gating `slope < 0`), `P -> D` AM/ring-mod, zero-at-silence `b_dyn * e`, causal `e_c -> L_{c+1}` `(g_oct, k_damp)`, `D_0 -> q_env[0..4]` | 32 B / cell | 0.000 samp | `O(log₂ N)` 2-step `Quasi-ELK` (<= 3,136 B fused `D+S`) |
| **`S`** | Stream | Complete Hysteretic & Anti-Aliased Waveshaper: rate-independent demagnetized Stop/Play-ADAA1 hysteresis (`hyst_rho_fp16`, `hyst_eta_fp16`, 0 cycles when 0) + clamped `AlgADAA1(4096, NR3)` + `C²` wavefolder (`wf_mix`, 0 cycles when 0) + zero-DC `g_even` + delay-matched `lin_mix` (`b_0 == 0` `[STAB-ZERO-DC]`) | 96 B / cell | +0.25 @ 2×/4× (+0.50 @ 1×) | 2-step `Quasi-ELK` + pointwise epilogue of `D` (<= 3,136 B) |
| **`T`** | Pooled Bus | Single Unified 1× Pooled Temporal Delay Bus: 16, 32, 48, or 64 continuous-lag damped reflection taps (`tau >= 1` host frame = 0.02..85 ms, O(K) constant MACs across 44.1..384 kHz) + 1 to 4 modulated/feedback quads (`tau >= 4` on `v_T -> Strip` feedback) + `[0, 8, 12, 16]` Schroeder FDN + unitary freeze | <= 856 B Lite | `tau >= 1` out / `tau >= 4` fb | Wavefront / 1× block scan |
| **`P`** | Pooled Bus | Pooled Phase, Oscillator & Sub-Octave Bus: post-upsampler `H1` Hilbert lattice + `g_trk` LPF + `T1+` sub-octaves + 4× `Q0.32` phasors (`inc_core = inc_1x >> log2(m_core)`, `sub == 0` `TSYN` lock) | 328 B | 0.000 samp | Precomputed 1-D carrier buffer |
| **`Q`** | Pooled Bus | Pooled Clocked ZOH Track-and-Hold & Staircase Quantizer: 4-FMA `C¹` Hermite quantizer + `Q0.32` phase-wrap ZOH with pre-core blend and post-core delta | 36 B | 0.000 samp | Pointwise / 1-D affine scan |

Each stream atom has an exact continuous identity (`L = I`, `M = I`, `D = I`, `S = +0.25`-sample wire), allowing arbitrary effective signal orders (such as clip before post-EQ and sag, or 24 dB/oct `LR4` crossovers across adjacent cells) to emerge continuously through learned weights without branching.

### 1.4 Self-Similar Dual-Rate Kernel Architecture

`r[arch.operators.self-similar]`

| Operator Group | Audio-Rate Execution (`f_{s,vm}` / `f_{s,core}`) | Control-Plane Execution (`f_{s,vm} / K_ctrl`, 4-Frame Micro-Ramp) | Shared SIMD / GPU Compute Mechanism |
| :--- | :--- | :--- | :--- |
| **Stream Atoms `{L, M, D, S}`** | Homogeneous `[L -> M -> D -> S] × 4 + [L_4 -> M_4 -> L_5]` strips over 8-lane stereo (or 4-lane mono fast path) at `f_{s,core}` with causal 3-source `(u_in, s_core_<t, v_T)` ingress, asymmetric `ParaLRU` (`D_c`), demagnetized `Play-ADAA1` (`S_c`), and cold dormant-strip short-circuiting | Unaliased 3 kHz `AFARS` hydration across `L_0..L_5` (incl. `L_1..L_5.{env_w_g, env_w_k}` and `L_0..L_5.p_w_g`), `S_0..S_3`, `D_0..D_3` (incl. independent 0-FDIV ZOH `log2_tau_atk`/`log2_tau_rel`), exponential `log2_g_strip[0..8]`, and `G_di[0..2]` | Fused `L+M` <= 4,096 B 2×2 hierarchical Blelloch scan + fused `D+S` <= 3,136 B 2-step `Quasi-ELK` scan + pointwise `AlgADAA1(4096, NR3)` |
| **Unified 1× Temporal Bus `T`** | `[16, 32, 48, 64]` continuous-lag damped reflection taps (`tau >= 1`, O(K) MACs) + `[1, 2, 3, 4]` modulated/feedback quads (`tau >= 4` on `v_T -> Strip`) + `[0, 8, 12, 16]` Schroeder FDN + unitary freeze at 1× (`y = y_strips + y_T + G_di * u_pdc`) | `op_t_q[0..16]`, temporal reflection/wet & `v_T` return gains, `slot31_lr`, 4× `Q0.192` LFOs + `TSYN` | Branchless power-of-two ring masking, continuous-lag damped Catmull-Rom Horner FMA, `SO(4)` Schroeder butterflies |
| **Pooled Carrier & Quantizer `{P, Q}`** | `P` (`H1` + `g_trk` + `T1+` + 4× `Q0.32` phasors) post-upsampler at `f_{s,core}`; `Q` (4-FMA Hermite quantizer + `Q0.32` ZOH) at pre-core blend and post-core delta | `P` -1/-2 Oct mix, `P -> L` / `P -> D` carrier depth, phasor rate (`sub == 0` `TSYN` lock), `Q` rate & crush bits | Bit-shift `inc_core = inc_1x >> log2(m_core)`, `rsqrt_pos_nr3`, 4-FMA Hermite quantizer |

### 1.5 SIMD Architecture, Lane Packing & Zero-Stall Dispatch

#### 1.5.1 SIMD Lane Packing (AVX2, ARM NEON & WebAssembly SIMD128)

`r[arch.simd.lane-packing]`

SONA v5.0 scales core capacity by pure 2× geometric doubling at 1, 2, 4, or 8 homogeneous strips across Lite, Full, Pro, and Ultra. Each strip executes 8 stereo lanes (4 Left + 4 Right), achieving 100% vector fill on 256-bit `AVX2+FMA` / `SVE2` / `SME` and dual-pipe 128-bit Cortex-A76 NEON / WebAssembly SIMD128, while `1 -> 1` mono containers (`ms_couple == 0`) dispatch the 4-lane mono fast path with 0-ULP stereo parity (`REQ-7.4`):

```text
SONA v5.0 Pure 2x Geometric Strip-Highway Hierarchy ([L -> M -> D -> S] x 4 + [L_4 -> M_4 -> L_5]):
+----------+--------+--------------+------------------+-----------------------+----------------------------+-----------------+
| Tier     | Strips | Stereo Lanes | Convex VarPro D  | Strip Biquads & 1x T  | Hot L1D vs Ceiling         | .dnam-bin Arena |
+----------+--------+--------------+------------------+-----------------------+----------------------------+-----------------+
| Lite     |   1    |  8 (4L + 4R) |  28 + 2 =  30    |  24 Biq, 16 Ref, 1 Qd |  4,160 B <=  4,608 B ( 65) |    15,552 B     |
| Full     |   2    | 16 (8L + 8R) |  56 + 2 =  58    |  48 Biq, 32 Ref, 2 Qd |  6,784 B <=  8,192 B (106) |    18,624 B     |
| Pro      |   4    | 32 (16L+16R) | 112 + 2 = 114    |  96 Biq, 48 Ref, 3 Qd | 12,032 B <= 16,384 B (188) |    24,320 B     |
| Ultra    |   8    | 64 (32L+32R) | 224 + 2 = 226    | 192 Biq, 64 Ref, 4 Qd | 21,504 B <= 32,768 B (336) |    35,264 B     |
+----------+--------+--------------+------------------+-----------------------+----------------------------+-----------------+
```

Every strip emits 28 orthogonal readout features (8 binomially delay-matched `[LP, BP]` taps from `L_2` + 8 `[LP, BP]` taps from `L_4` at 0 completion delay + 12 `[LP, BP, HP]` taps from `L_5` at 0 completion delay) plus 2 `G_di` dry columns, giving 30 / 58 / 114 / 226 <= 256 convex VarPro/STAT columns across Lite..Ultra.

Base `W_ro` remains binary32 (224 B/strip = `[[f32; 28]; 2]`) to avoid collinear binary16 readout cancellation, while ControlBus `W_ro_head` packs as a single cold half-precision delta table `[8][2][28]`.

#### 1.5.2 Portable SIMD Abstraction & Shared Kernel Layering

`r[arch.simd.two-level-traits]`

Portable single-precision mathematical primitives are cleanly separated from graph orchestration so both CPU SIMD execution targets and compiled GPU compute shaders execute identical operator equations:

| Layer | Responsibility & Shared Capabilities |
| :--- | :--- |
| **Vector & Constants Layer** | 4-lane mono vector arithmetic, paired 8-lane stereo operations, compile-time derived `HB31_LIVE` / `DECIM47_LIVE` / `HB63` / `DECIM63_MASTER` / `HB23` / `SHARP3` / `AlgADAA1` constants, software IEEE-754 half-precision codecs, and fixed-point Ozaki slice helpers |
| **Operator Kernel Layer** | Homogeneous `[L -> M -> D -> S] × 4 + [L_4 -> M_4 -> L_5]` strip cells (6 `TPT-SVF` `L` stages + 5 contractive `4×4 M` mixers + `D` `UnifiedLogKneeVca` + `S` `AlgADAA1(4096, NR3)`/`C²` wavefolder + 3-source M/S highway ingress), unified 1× `T` continuous-lag damped reflection & modulated quad readers, pooled `{P, Q}` oscillators/quantizer, and `HB31_LIVE`/`DECIM47_LIVE`, `HB63+23`/`DECIM63_MASTER`, and `SHARP3` oversamplers |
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
| **1. Fused `L + M` (2×2 LTV `TPT-SVF` + 4×4 `M`)** | 256-thread Blelloch/Hillis-Steele 2×2 forward and reverse-adjoint suffix scan (<= 4,096 B workgroup SRAM across 6 `L` stages and 5 `M` mixers, plus 3-source M/S highway ingress `(u_in, s_core_<t, v_T)`) supporting causal audio-rate cutoff `g[m] = g_base * exp2_clamped5(w_g * e_{c-1}[m] + w_p * p_carrier[m])` and passive damping `k_eff[m] = k + w_k * max(e_{c-1}[m], 0)`, with `4×4 M_c` + `ms_couple` in the per-thread register epilogue (0 B extra SRAM). |
| **2. Fused `D + S` (Asymmetric `ParaLRU` + `Play-ADAA1`)** | Single-encoder 256 × 1,024 = 262,144-subsample hierarchical scan with sequential 2-step `Quasi-ELK` parallel scans (<= 3,136 B <= 4,096 B workgroup SRAM, <= 8 bindings) over asymmetric `D_c` (`UnifiedLogKneeVca`, `stereo_link`, `P -> D` AM, `b_dyn * e`) and demagnetized `Play-ADAA1` (`S_c`), followed by Gauss-Legendre / Möbius backward of clamped `AlgADAA1(4096, NR3)` (`<= 8.68e-6` error) + `C²` wavefolder (`wf_mix`) + delay-matched `lin_mix`. |
| **3. Unified 1× Pooled Temporal Bus `T`** | Frequency-domain 2,048-bin ERB Vector Fitting seeding post-clip `[L_4 -> M_4 -> L_5]` and `[16, 32, 48, 64]` continuous-lag damped reflection taps, paired with Horner Catmull-Rom derivative `∂d(τ)/∂μ` and wavefront scans across `[1, 2, 3, 4]` modulated/feedback quads (`tau >= 4` on tier-causal `v_T -> Strip` feedback) and `[0, 8, 12, 16]` Schroeder FDN rings. |
| **4. Pooled `P` & `Q`** | Precomputed 1-D `P` carrier buffers (0 B extra scan SRAM) and analytic 4-FMA `C¹` Hermite quantizer -> `Q0.32` ZOH 1-D affine scan (`Q`, zero STE). |

$$(a_{\text{second}}, \tilde{b}_{\text{second}}) \circ (a_{\text{first}}, \tilde{b}_{\text{first}}) = (a_{\text{second}} a_{\text{first}}, a_{\text{second}} \tilde{b}_{\text{first}} + \tilde{b}_{\text{second}}), \qquad J_i[n] \in \big[(1 - \rho_i[n])\alpha_{\text{rel},i},\ \alpha_{\text{rel},i}\big] \subset [0, 1)$$

---

## 2. 4-Tier Slimmable SIMD Hierarchy (Lite / Full / Pro / Ultra)

### 2.1 Lower-Block-Triangular Arena Hierarchy

`r[arch.tiers.arena-hierarchy]`

Weights use a four-tier causally nested delta layout across Arena 0..3 stored in fixed-capacity 64-byte-aligned continuous-time binary arenas (`version_major = 5, version_minor = 0`, `"sona"` FourCC).

All four tiers use compile-time fixed capacities (`SONA_V5_HOT_L1D_BYTES` = 4,160 / 6,784 / 12,032 / 21,504 B hot L1D; `ARENA_TIER_BYTES` = 15,552 / 18,624 / 24,320 / 35,264 B cumulative wire arenas) tuned inside the 64 KiB ARM Cortex-A76 L1D cache budget (`REQ-5.1`, `REQ-5.2`).

Arena 0 (15,552 B = 243 CL) is self-contained for Lite: 512 B metadata and pooled P/Q, 2,624 B Strip 0 (8 stereo lanes, 24 coupled biquads/ch including 8 post-S_3 modal biquads in `[L_4 -> M_4 -> L_5]`, binary32 `W_ro_0` over 28 features), 256 B for 16 continuous-lag damped T reflection taps, 192 B T Quad 0, and 11,968 B unified all-tier AFARS ControlBus.

Stripping a container to Lite (`REQ-5.6`) truncates directly at `tier_end_offsets[0]` with zero byte mutation while preserving 100% of 16-knob ControlBus rank, 0.000000 ULP Strip 0 and Quad 0 invariance across Lite..Ultra, and full live-carrier Tardos + `SO(4)`/`SO(8)` buyer watermarking (`REQ-8.5`).

Arena 1..3 hold strictly additive deltas for Full (+1 strip reading frozen `s_core_<1` at `f_{s,core}`), Pro (+2 strips reading `s_core_<2`), and Ultra (+4 strips reading `s_core_<3`), scaling serial nonlinear depth up to 4 chained tiers (16 nonlinear `S_c` stages with 0 extra oversampler crossings) alongside incremental T damped reflection taps (+16 per tier -> 16, 32, 48, 64) and T modulated quads (+1 per tier -> 1, 2, 3, 4). Only cold T extended delay rings (1× host rate) and declared 3 kHz control count $P \in [0, 16]$ vary per capture.

| Parameter | Lite (Arena 0) | Full (Arena 0..1) | Pro (Arena 0..2) | Ultra (Arena 0..3) |
| :--- | :---: | :---: | :---: | :---: |
| **Active Hot Working Set (`SONA_V5_HOT_L1D_BYTES`)** | 4,160 B <= 4,608 B (65 CL, 14× = 56.88 KiB <= 64 KiB) | 6,784 B <= 8,192 B (106 CL) | 12,032 B <= 16,384 B (188 CL) | 21,504 B <= 32,768 B (336 CL) |
| **Cumulative `.dnam-bin` Arena (`ARENA_TIER_BYTES`)** | 15,552 B (243 CL) | 18,624 B (+3,072 B, 291 CL) | 24,320 B (+5,696 B, 380 CL) | 35,264 B (+10,944 B, 551 CL) |
| **Homogeneous Strips & Stereo Lanes** | 1 strip (8 lanes: 4L + 4R) | 2 strips (16 lanes, reads tiers < 1) | 4 strips (32 lanes, reads tiers < 2) | 8 strips (64 lanes, reads tiers < 3) |
| **Coupled Strip `L` Biquads / Post-`S_3` Modal** | 24 biquads/ch (8 post-`S_3`) | 48 biquads/ch (16 post-`S_3`) | 96 biquads/ch (32 post-`S_3`) | 192 biquads/ch (64 post-`S_3`) |
| **Convex VarPro / STAT Columns** | 30 (28 + 2 `G_di`) | 58 (56 + 2 `G_di`) | 114 (112 + 2 `G_di`) | 226 (224 + 2 `G_di` <= 256) |
| **Unified 1× `T` Damped Reflections (`tau >= 1`)** | 16 taps (0.02..85 ms, O(K)) | 32 taps (0.02..85 ms, O(K)) | 48 taps (0.02..85 ms, O(K)) | 64 taps (0.02..85 ms, O(K)) |
| **Unified 1× `T` Modulated Quads & Schroeder** | 1 quad (64-fr inline + opt. ext, 0 FDN) | 2 quads + 8 Schroeder | 3 quads + shimmer + 12 Schroeder | 4 quads + 16 Schroeder (44.1..384 kHz) + unitary freeze |
| **Unified `ControlBus` (`AFARS`)** | Arena 0 11,968 B (`0..tier_target_end[0]`) | Shared Arena 0 (`0..tier_target_end[1]`) | Shared Arena 0 (`0..tier_target_end[2]`) | Shared Arena 0 (`0..tier_target_end[3]`, `<= 128` targets) |

### 2.2 Hardware & DSP Benchmark Summary

`r[arch.tiers.hardware-budget]`

Reference embedded serial pedalboard budgets target one ARM Cortex-A76 core (Rockchip RK3582 @ 2.4 GHz, 20,833.33 ns/sample raw period at 48 kHz, or 16,667 ns/sample usable budget under the 80% real-time scheduling cap including LV2 dispatch and multi-instance cache spill), executing all topological atoms unconditionally on every stereo frame per [system goals and requirements §7](../../requirements/system_goals_and_requirements.md#7-goal-6--real-time-commodity-hardware-budget--execution-constraints).

On Rockchip RK3582 (2× Cortex-A76 @ 2.4 GHz with 64 KB L1D / 512 KB L2 per core), per-instance frame latency $t_{\text{A76+LV2}}(t, B)$, core utilization $u_{\text{core}}(t, B)$, and safe serial instance count $N_{\text{safe}}(t, B)$ for block size $B \in [64, 128]$ obey:

$$t_{\text{A76+LV2}}(t, B) = \kappa_{\text{cache}} \left(\alpha_{\text{uarch}}(t) \cdot t_{\text{bench}}(t) + \frac{T_{\text{LV2-block}}}{B}\right), \qquad u_{\text{core}}(t, B) = \frac{t_{\text{A76+LV2}}(t, B)}{T_{\text{sample}}}, \qquad N_{\text{safe}}(t, B) = \left\lfloor \frac{\eta_{\text{RT}}}{u_{\text{core}}(t, B)} \right\rfloor$$

| Tier Profile | Target 1× A76 Budget (85–90% Utilization) | Active Hot Working Set vs 64 KiB L1D | Normative Serial Core Budget (1× A76 @ 80% RT Cap) | Safe Serial (2× A76 Cores) | Real-Time Instruction Invariant |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Lite** (1 strip, 24 biquads/ch, 28 features, 16 `T` reflections, 1 `T` quad @ `HB31_LIVE`/`DECIM47_LIVE` 2×) | <= 1,000 ns/sample (~772 ns stereo / ~434 ns mono) | 4,160 B <= 4,608 B (14× = 58,240 B = 56.88 KiB <= 64 KiB; 448 B headroom) | **>= 14×** (<= 1,190 ns/sample) | **>= 28×** | Zero FDIV, FSQRT, IDIV/UDIV/SDIV, math-lib, allocs, locks, or syscalls (`REQ-6.2`, `REQ-6.3`) |
| **Full** (2 strips, 48 biquads/ch, 56 features, 32 `T` reflections, 2 `T` quads) | <= 1,800 ns/sample (~1,258 ns stereo) | 6,784 B <= 8,192 B ceiling (106 CL) | **>= 8×** (<= 2,083 ns/sample) | **>= 16×** | Core-Only `HB31_LIVE`/`DECIM47_LIVE` 2× (`<= 0.023 dB <= 20 kHz`) & `Master` 4× (`HB63+23`/`DECIM63_MASTER` + `Box2`) |
| **Pro** (4 strips, 96 biquads/ch, 112 features, 48 `T` reflections, 3 `T` quads) | <= 3,600 ns/sample (~2,208 ns stereo) | 12,032 B <= 16,384 B ceiling (188 CL) | **>= 4×** (<= 4,166 ns/sample) | **>= 8×** | Mastering reference capacity (32 post-`S_3` coupled modal biquads/ch, 48 `T` reflections, 12 delay lines + shimmer) |
| **Ultra** (8 strips, 192 biquads/ch, 224 features, 64 `T` reflections, 4 `T` quads) | <= 7,200 ns/sample (~3,818 ns stereo) | 21,504 B <= 32,768 B ceiling (336 CL) | **>= 2×** (<= 8,333 ns/sample) + Master | **>= 4×** | Dual-rig workstation max (up to 16 serial nonlinear stages) + `Master` 4× + 16 Schroeder stages (44.1..384 kHz) + unitary freeze |

For prior-art LV2 instance comparisons and architectural trade-offs, see [ADR-0022](../../adr/0022-sona-state-space-operator-and-webgpu-architecture.md) and [ADR-0030](../../adr/0030-sona-v5-seven-atom-interleaved-architecture.md).

#### 2.2.1 Compile-Time Fixed Tier Locking & Fixed-Shape Quality Maximization

`r[arch.tiers.maximize-quality-within-budget]`

Compiled inference runtimes eliminate register spills and hot-loop bottlenecks via strip-major `4 * m_core`-subsample register pinning over 4-frame causal micro-chunks, paired 8-lane stereo (or 4-lane mono) vector dispatch, `AlgADAA1(4096)` + 3-step `NR3` reciprocals, and contiguous cache-locked working-set packing.

Satisfying `REQ-5.1` and `REQ-6.1` while verified via timing percentiles and machine disassembly audits, compile-time tier dimensions stay inside each tier's Cortex-A76 WCET budget (<= 1,000 / 1,800 / 3,600 / 7,200 ns/sample vs. 1,190 / 2,083 / 4,166 / 8,333 ns/sample ceilings) and 64 KiB L1D limit.

Operator shapes stay compile-time fixed across all captured models with zero dynamic loop counters or runtime operator scaling. Fixing shapes preserves full compiler loop unrolling and SIMD register pinning, fits 14× serial Lite instances inside 56.88 KiB L1D (4,160 B <= 4,608 B), locks tier offsets, and keeps GPU compute workgroups branch-free (`<= 4,096 B` SRAM).

Solver capacity invests solely into perceptual fidelity (`|ΔUATT| < 0.01 dB/epoch`) via center-free SIMO Circuit-Union seeding, parallel per-setting `P = 0` homotopy solves, closed-form pullback-metric `AFARS` assembly, and mode-matched constructive wire-snapped strip boosting (`W_ro,t = 0` step-0 monotonicity), never stopping early at §4 floors (`ref[qual.tiers.floors-not-stopping-criteria]`).

### 2.3 State RAM Audit: Lite Budget

`r[arch.tiers.state-ram]`

The strip-major hot working-set slab packs hot weights and recursive states contiguously in strict execution order (`0..ActiveHot`, 64-byte-aligned, zero transient heap scratch) strictly ahead of cold `AFARS` control tables, `Master` oversampler state, and extended `T` delay rings:

```text
+---------------------------------------------------------------------------------------------------+
| Execution-Ordered 64 B-Aligned Working Set ([0..ActiveHot) + Cold Tail)                           |
+---------------------------------------------------------------------------------------------------+
| HOT REGION [0..ActiveHot) — Strictly Cache-Aligned:                                               |
|   1. Hot Header & Scalars + D_0 Sensing + Pooled P (328 B) + Pooled Q (36 B) + Live OS (504 B)    |
|   2. Strip 0 Hot State & Params ([L -> M -> D -> S] x 4 + [L_4 -> M_4 -> L_5], f32 W_ro[28]=224B) |
|   3. Unified 1x T Lite: 16 Continuous-Lag Damped Reflections + T Quad 0 (64-fr Inline, 728 B)     |
|   --- End of Lite 2x Prefix: 4,160 B == 65 CL (14x = 56.88 KiB <= 64 KiB L1D, <= 4,608 B) --------|
|   4. Higher-Tier Hot Extensions (6,784 / 12,032 / 21,504 B <= 8,192 / 16,384 / 32,768 B Ceilings): |
|      - Full Delta (+2,624 B = 6,784 B):   Strip 1 (reads s_core_<1), T Reflections[16..32], Quad 1 |
|      - Pro Delta  (+5,248 B = 12,032 B):  Strips 2..3 (read s_core_<2), T Reflections[32..48], Q2  |
|      - Ultra Delta (+9,472 B = 21,504 B): Strips 4..7 (read s_core_<3), T Reflections[48..64], Q3  |
+---------------------------------------------------------------------------------------------------+
| COLD TAIL [ActiveHot..) — Zero L1D Footprint on Hot 48 kHz Audio Loops:                           |
|   - Master Cold Oversampler (HB63+z^-1+HB23 + DECIM63_MASTER + Box2/L2 regs) + 3/2-Chunk Ctrl Ring|
|   - Cold Strip Metadata (d_delta_alpha, hyst_rho/eta, alpha_demag) & active_strip_exec_mask: u8   |
|   - Gated v_T 1x->f_s,core Upsampler (0 Cycles if w_in_t == 0) + Arena 0 AFARS ControlBus/TSYN    |
|   - Cold fp16 W_ro_head[8][2][28] + Per-Quad Partitioned Schroeder Banks ([0,8,12,16], 44.1..384k)|
|   - Cold T Reflection & Extended Ring (1x f_host RAM, up to 5.0 s / 2^20 frames) & Ping-Pong Swap |
+---------------------------------------------------------------------------------------------------+
```

| Lite 2× True-Hot State Component | Byte Allocation | Architectural Role |
| :--- | :---: | :--- |
| **Hot Header, `D_0` Sensing, `4× Q0.32` Phasors, Scalars & Pad** | 228 B | 48 B `D_0` sensing, 32 B phasors, highway/temporal gains, `G_di`, and 59 B tail pad |
| **Strip 0 Hot State (`[L -> M -> D -> S] × 4 + [L_4 -> M_4 -> L_5]`)** | 912 B | 8-lane stereo integrators across 6 `L` stages, `D` envelopes, `S` `AlgADAA1` prev samples, 128 B `s_play_prev` hysteresis state, and `L_2` delay |
| **Strip 0 Hot Params (incl. `f32` `W_ro_L/R[28]`)** | 1,264 B | Hoisted 6-`L` / 5-`M` / 4-`D` / 4-`S` params, 3-source M/S ingress weights, and 224 B `f32` `W_ro` (`d_delta_alpha`, `hyst_rho`/`eta`, `alpha_demag` hoisted in cold tail at +0 B hot params) |
| **Pooled Atom `P` (`H1` + `g_trk` + `T1+`)** | 328 B | Post-upsampler `f_{s,core}` Hilbert and sub-octave bus shared across all strips |
| **Pooled Atom `Q` (ZOH + Staircase Quantizer)** | 36 B | Shared pre-core blend and post-core delta 4-FMA Hermite quantizer and `Q0.32` phase-wrap ZOH |
| **Live 2× Oversampler (`HB31_LIVE` + `DECIM47_LIVE`) + 1× `SHARP3`** | 504 B | 120 B `HB31_LIVE` up + 368 B `DECIM47_LIVE` down + 16 B 3-tap sharpener (252 B in 1Ch mono) |
| **Unified 1× `T` Damped Reflection Bank (16 taps)** | 160 B | Continuous-lag damped reflection descriptors and 1-pole damping states (`tau >= 1` host frame, O(K)) |
| **Unified 1× `T` Quad 0 & 64-Frame Inline Ring** | 728 B | 512 B 64-frame binary16 inline ring + 216 B Quad 0 routing/limiter/B-spline/AM registers |
| **Total Lite 2× Active-Hot Working Set** | **4,160 B** | **65 CL exact (`SONA_V5_HOT_L1D_BYTES` = 4,160 / 6,784 / 12,032 / 21,504 B <= 4,608 / 8,192 / 16,384 / 32,768 B; 448 B Lite headroom)** |

### 2.4 Computational Efficiency & Verification

`r[arch.tiers.efficiency]`

Every active SONA tier executes its fixed topological basis across 4-frame causal micro-chunks (`4 * M_core` subsamples under `CoreOversampler`: 8 in Live 2×, 16 in Master 4×, 4 at 352.8–384 kHz 1×) with zero dynamic resizing, zero heap allocations, and zero locks.

A cold-maintained 8-bit `active_strip_exec_mask` bitmask (0 B hot L1D overhead, refreshed strictly at cold load and 3 kHz control hydration) short-circuits upper strips whose effective readout is identically zero and that feed no active downstream Strip-Highway reader (`w_ro_eff == 0` and no downstream `hwy_active` consumer), cutting average Ultra CPU load 2×–4× at exact 0 ULP mathematical parity with unconditional stepping.

Hot loops pair 8-lane stereo (or 4-lane mono `1 -> 1` fast path when `ms_couple == 0`) vector math, strip-major register pinning across all `4 * M_core` subsamples, 4-frame SIMD reflection gathering across active 1× T taps, clamped `AlgADAA1(4096)` with 3-step `NR3` reciprocals, and zero-spill cache-locked working sets. All inline and cold extended delay memory is admitted against the host memory ceiling before activation.

---

## 3. Canonical Signal Flow & Crossbar Topology Overview

### 3.1 Detailed Signal Flow & Operator Boundaries

`r[arch.topology.signal-flow]`

SONA separates multi-port physical studio routing (8-Port Patchbay and post-VM M/S width in the outer host shell) from its pure 2-in / 2-out DSP virtual machine executing 1× `D_0` sensing, optional pre-core pooled Q, `CoreOversampler` (`HB31_LIVE` or Master 4×), pooled P, 1, 2, 4, or 8 homogeneous `[L -> M -> D -> S] × 4 + [L_4 -> M_4 -> L_5]` strips fed by causal `(u_in, s_core_<t, v_T)` Strip-Highway ingress, and unified 1× pooled temporal bus T (`y = y_strips + y_T + G_di * u_pdc`, plus optional post-core pooled Q delta):

```mermaid
flowchart TD
    subgraph ControlBusGroup ["Unified Arena 0 AFARS ControlBus (11,968 B, K_ctrl = 16 @ 44.1/48k)"]
        CtrlSrc["9 Switch Rows + 20 Möbius Padé-[1/1] 1D Curves + 4 2D/3D Cliques"] --> OpN["AFARS: 1 recip_nr3/knob + < 1.5 us Bernstein BIBO<br/>+ 4x Q0.192 LFOs (Log-u8 Inertia/Brake/TSYN) + D0 Padé q_env"]
        OpN --> CtrlDispatch["4-Frame Micro-Ramp (16..64-Frame Switch Ramp)<br/>128 Tier-Sorted Unaliased Targets + SO(8)-Closed Dense z_head[0..8]"]
    end

    In0["Port In 0: Inst In L"] & In1["Port In 1: Inst In R"] --> PreRouter["Host-Shell Patchbay: Send & Normaling<br/>(Outside Pure 2x2 VM; Chained Instances)"]
    In2["Port In 2: FX Return L"] & In3["Port In 3: FX Return R / Aux Key"] --> DownRouter["Host-Shell Patchbay: Return & Align<br/>(Parallel Alignment & 4CM/WDW Routing)"]
    PreRouter --> Out0["Port Out 0: Send L"]
    PreRouter -->|"Modes with second send"| Out1["Port Out 1: Send R / WDW dry"]
    DryTap["Outer WDW Dry Tap (DirectDry Aligned to PDC)"] -->|"WDW"| Out1

    PreRouter & DownRouter -->|"2x2 Stereo L/R"| PreCore["1x Input D0 Sensing & Optional Pre-Core Pooled Q (36 B) -> CoreOversampler Up"]
    PreCore --> BusP["Pooled Atom P (328 B H1 + g_trk + T1+ + 4x Q0.32 @ f_s,core)"]
    BusP --> Strips["[1, 2, 4, 8] Homogeneous [L -> M -> D -> S] x 4 + [L_4 -> M_4 -> L_5] Strips<br/>• Causal (u_in, s_core_<t @ f_s,core, v_T @ tau >= 4) Highway Ingress<br/>• f32 W_ro_L/R[28] + g_strip -> s_core & 2Ch/1Ch Down (y_strips)"]
    Strips -.->|"Stereo D0 q_env[0..4]"| OpN
    Strips -.->|"Frozen Lower-Tier s_core_<t @ f_s,core"| Strips
    Strips -->|"y_strips"| BusT["Unified 1x Pooled Temporal Bus T (||G_loop|| < 1)<br/>• [16, 32, 48, 64] Continuous-Lag Damped Reflections (tau >= 1)<br/>• [1, 2, 3, 4] Modulated Quads (5.0 s / 2^20) & [0, 8, 12, 16] Schroeder FDN"]
    BusT -. "Top-of-Frame v_T (tau >= 4, Tier-Causal Quad q <= t(s))" .-> Strips
    Strips & BusT --> MixOut["1x Output Sum y = y_strips + y_T + G_di * u_pdc (+ Optional Post-Core Q)<br/>Trim, 48-fr Crossfade & 1e9 Safety -> Host Patchbay M/S Width & Port Out 2/3"]

    CtrlDispatch --> PreCore & BusP & Strips & BusT
```

### 3.2 Pure Stereo VM Boundary & Host-Shell 8-Port Patchbay

`r[arch.topology.io-router]`

The DSP virtual machine operates across a clean 2-in / 2-out stereo boundary supporting 1 → 1, 2 → 1, 1 → 2, and 2 → 2 channel topologies (REQ-7.4). Each strip projects its causal 3-source Strip-Highway input `(u_in, s_core_<t, v_T)` via voltage-normalized Mid/Side weights (`x_{0,L/R} = w_{in,mid}[4] * u_mid ± w_{in,side}[4] * u_side` for host input $u_{\mathrm{mid}} = 0.5(L + R)$, $u_{\mathrm{side}} = 0.5(L - R)$, summed with frozen lower-tier `s_core_<t` at $f_{s,\mathrm{core}}$ for tiers $t \ge 1$ and top-of-frame $v_T$ at $\tau \ge 4$ host frames).

When `u_side == 0`, this yields 0.000000 ULP drive and threshold parity across `1 -> 1`, `1 -> 2`, and centered `2 -> 2` inputs while enabling single-strip Mid/Side mastering and `R -> L` Aux-Key sidechain ducking inside `D_c` with zero fixed crossovers.

Multi-port studio topologies sit cleanly in the outer host engine shell via the 8-Port Patchbay (`4CM`/`7CM`/`WDW`, 1× host-rate parallel latency alignment tracking reported VM latency `PDC`, zero $\mathbf{S}_{\text{ret}\to\text{send}}$ return-to-send isolation, and post-VM M/S width), composing split-point rigs by chaining separate pure 2×2 VM instances:

- **Port In 0..1:** Instrument In Left / Right.
- **Port In 2..3:** FX Loop Return Left / Right (or Aux Key).
- **Port Out 0:** FX Loop Send Left or optional mono WDW send.
- **Port Out 1:** FX Loop Send Right, or center dry in WDW.
- **Port Out 2..3:** Main Out Left / Right; wet-only L/R in WDW ([router_and_crossbar_topology.md](../dsp/router_and_crossbar_topology.md), `ref[dsp.router.ports]`).

In `DirectDry` WDW mode, Port Out 1 carries the `PDC`-aligned outer direct dry center tap while Ports Out 2/3 carry the pure 2×2 VM wet stereo output (`y_out`) and Port Out 0 provides an optional mono send, keeping zero WDW partition state inside the VM.

### 3.3 Gated RMS Auto-Unity Leveling & Per-Tier Loudness Parity

`r[arch.topology.auto-unity-leveling]`

Auto-unity leveling anchors at declared default control settings (`leveling` shell metadata). Pre-stored linear tier gain trims (`tier_gain_trim_lin`) maintain calibrated per-tier loudness parity across Lite, Full, Pro, and Ultra without runtime division or transcendental calls.

#### On-Demand Tier Transition Contract

`r[arch.tiers.transition-contract]`

Runtime tier changes resolve effective tier `t_eff = min(t_req, t_ceiling, t_avail)` and switch weights in-place on the single active execution slab without parallel dual-graph stepping (`REQ-5.4`). On upward tier transitions (`from_tier -> to_tier`), only newly activated upper-tier deltas ramp linearly from 0.0 to 1.0 over 64 host frames (`INV_64 = 0.015625`, zero division) so retained lower-tier audio passes through at 0 ULP without muffling, while full-container model reloads run through lock-free ping-pong swaps in the host shell.

```mermaid
stateDiagram-v2
    [*] --> Active: Tier T_old Running
    Active --> Admitted: Request T_eff != T_old with Pre-Allocated Cold Storage & WCET Margin
    Active --> Rejected: Insufficient Pre-Allocated Cold Storage or WCET Margin
    Admitted --> Ramping: In-Place Prefix/Weight Update (Live/Master CoreOversampler Unchanged, Zero Tail Clear), 64-fr Upper-Delta Ramp on Upshift
    Ramping --> Active: Ramp Elapsed -> Commit T_new & Clear Ramp Counter
    Rejected --> Active: Retain T_old & Report Reason
```

| Transition Phase | Normative Execution Requirement |
| :--- | :--- |
| **1. Request & Admission** | Resolve effective tier `min(t_req, t_ceiling, t_avail)` against hardware ceiling and pre-allocated cold storage capacity (`REQ-5.4`). Reject non-destructively without allocation if cold ring capacity or WCET margin is unavailable. |
| **2. In-Place Weight & State Transfer** | Update strip (`L_0..L_5`, `M_0..M_4`, `D_0..D_3`, `S_0..S_3`, `W_ro[28]`) and unified 1× temporal bus `T` parameters in-place with zero heap allocations, preserve retained `Strip 0..` state, `P`, `Q`, `ControlBus`, `TSYN`, and `CoreOversampler` delay history seamlessly (0-ULP lower-tier invariance), refresh `active_strip_exec_mask`, and zero-fill newly unlocked strips, reflection taps, and temporal quads. Render mode toggles (`Live` ↔ `Master`) execute in-place without heap allocation by re-hydrating only `f_{s,core}` poles and `P` phase increments. |
| **3. Active Tail & Lock Preservation** | Keep retained `T`, coupled `[L_4 -> M_4 -> L_5]` strip tail, control, continuous `freeze_mix` (`op_t_freeze_mix_delta`), and host write-lock (`bit 2`) state intact across admitted transitions with zero silent buffer wipes. |
| **4. 64-Frame (`0-FDIV`) Upper-Delta Live Upshift Ramp** | On upward `switch_tier` (`from_tier -> to_tier`), ramp strictly the newly activated delta (`Strips from_s..to_s` and `T` reflection banks `from_b..to_b`) linearly from 0.0 to 1.0 over 64 host frames (`INV_64 = 0.015625`, exact IEEE-754 power-of-two reciprocal, zero hardware division), leaving lower-tier `0..from_s` audio 0 ULP un-muffled while preserving 0 ULP `process(1) == process(16)` block-split invariance via deterministic per-frame counter advancement. Downward switches retain bounded frozen-output crossfade without lower-tier IIR feedback. |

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
        [*] --> FullDSP: Process Strips [L->M->D->S]x4 + [L_4->M_4->L_5] & Pooled T/P/Q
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

When a host renders live or bounces offline (`REQ-5.5`), the VM perimeter (unified 1× T, pre/post Q, ControlBus `AFARS`, `G_di * u_pdc`, and host-shell alignment) remains unconditionally at $f_{s,\mathrm{vm}} = f_{s,\mathrm{host}}$.

Only pooled bus P and the homogeneous `[L -> M -> D -> S] × 4 + [L_4 -> M_4 -> L_5]` strips (including frozen lower-tier `s_core_<t` Strip-Highway feeds) switch between Live and Master modes via `CoreOversampler` with $M_{\mathrm{core}} = \min(M_{\mathrm{target}}, \lfloor 384{,}000.0 / f_{s,\mathrm{host}} \rfloor)$ and $f_{s,\mathrm{core}} = M_{\mathrm{core}} \cdot f_{s,\mathrm{vm}}$, while offline bounce promotes to $t_{\text{bounce}} = \min(t_{\text{avail}}, t_{\text{max-sup}})$.

| Render Mode | Core Factor & Rate (44.1..384 kHz) | Symmetric Oversampler & Sinc-Equalizer Cascade | Exact Integer `PDC` (`D_total`) | Residence, Cold State & Fidelity |
| :--- | :--- | :--- | :---: | :--- |
| **Live** | 2× (44.1..192 kHz), 1× + `SHARP3` (352.8–384 kHz) | `HB31_LIVE` up + rate-bracketed 47-tap `DECIM47_LIVE` down (3 tables), or 3-tap `SHARP3` at 1× | 20 (44.1..96k), 20 (176.4..192k), 3 (352.8–384k) | Hot L1D (504 B 2Ch / 252 B 1Ch), <= 0.023 dB <= 20 kHz, <= -51.7 dB stopband, 0.000° dispersion |
| **Master** | 4× (44.1..96 kHz), 2× (176.4–192 kHz), 1× + `SHARP3` (352.8–384 kHz) | `HB63` + `z^-1@2x` + `HB23` up, `HB23` + rate-bracketed 63-tap `DECIM63_MASTER` down (4 tables), or 3-tap `SHARP3` at 1× | 38 (44.1..96k), 32 (176.4..192k), 3 (352.8–384k) | Cold Slab (`HB63+23` + `DECIM63_MASTER` + `Box2`/binomial `L_2` + ctrl ring), <= 0.018 dB <= 20 kHz, <= -53.8 dB stopband (-81.7 dB @ 48k) |

Four serial `S_c` stages sum to +1.000000 exact integer host sample at `m_core in {2, 4}` (+2.000000 at `m_core == 1`). At small signal, each `S_c` cell exhibits exact sinc droop $\cos(\pi f / f_{s,\mathrm{core}})$ when Box2 is off (1×/2×) and $\cos^2(\pi f / f_{s,4\times})$ under Master 4× Box2:

$$
H_{\mathrm{core}}^{(1\times/2\times)}(f) = \cos^4\left(\frac{\pi f}{f_{s,\mathrm{core}}}\right) e^{-j 4\pi f / f_{s,\mathrm{core}}}, \qquad H_{\mathrm{core}}^{(4\times)}(f) = \cos^8\left(\frac{\pi f}{f_{s,4\times}}\right) e^{-j 8\pi f / f_{s,4\times}}
$$

Inside S_c, `d_aligned` applies `0.5 * (d[m] + d[m - 1])` at 1×/2× and `0.25 * (d[m] + 2 * d[m - 1] + d[m - 2])` in Master 4×, while L_2 readout applies binomial `[1, 2, 1] / 4` at 1×/2× (+0 B hot strip state) and `[1, 4, 6, 4, 1] / 16` in Master 4× (cold state), guaranteeing 0.000 dB and 0.000° invariance across `lin_mix` in [0, 1] and between L_2 and zero-completion-delay `L_4` / `L_5` taps.

Offline IRLS minimax optimization derives the rate-bracketed Type-I symmetric FIR taps (`ref[repo.code.constant-eval-and-derivations]`) inverting `H_up(f) * H_core(f)` across 0..20 kHz with exact unity DC (`h_0 = 1 - 2 * sum h_k`), unweighted raw stopband attenuation <= -50 dB, and `f_sb = 0.25` at >= 88.2 kHz (eliminating ultrasonic transition peaking):

- **`DECIM47_LIVE` (3 tables, 23 pairs):** 44.1 kHz (<= 0.023 dB, -51.7 dB sb), 48 kHz (<= 0.013 dB, -57.4 dB sb), and 88.2..192 kHz (<= 0.001 dB, -98.7 dB sb), selected at 46,050 and 68,100 Hz with zero divisions.
- **`DECIM63_MASTER` (4 tables, 31 pairs):** 4× 44.1 kHz (<= 0.018 dB, -53.8 dB sb), 4× 48 kHz (<= 0.001 dB, -81.7 dB sb), 4× 88.2..96 kHz (<= 0.001 dB, -130.0 dB sb), and 2× 176.4..192 kHz (<= 0.001 dB, -126.8 dB sb).
- **`SHARP3` (352.8..384 kHz 1×):** symmetric 3-tap post-core filter `[-a, 1 + 2a, -a]` (a = 0.52020 at 352.8 kHz, a = 0.51700 at 384 kHz, +1 sample delay -> PDC = 3), equalizing cos^4 droop to <= 0.0046 dB across 0..20 kHz.

Across all 16 `(RenderMode, SampleRate)` configurations (44.1..384 kHz, Live and Master, L_2 and `L_4..L_5`, `lin_mix` in [0, 1]), single-weight linear/small-signal active-strip passband parity stays within <= 0.04 dB < 0.06 dB (`REQ-5.5`), while driven nonlinear harmonic foldback improves monotonically in Master 4× without disturbing linear passband parity.

Outer host-shell alignment (`HostShellPatchbay`) always runs at 1× $f_{s,\mathrm{host}}$ using reported VM causal latency `PDC` ([router_and_crossbar_topology.md](../dsp/router_and_crossbar_topology.md), `ref[dsp.router.parallel-alignment]`). Both streaming DAW bounce and standalone offline bounce execute the identical causal kernel (0-ULP streaming-to-file identity after `PDC` lead-in strip and trailing zero pad).

---

## 4. Coverage of the 7 Goal 1 Hardware Families

`r[arch.families.coverage]`

```mermaid
flowchart TD
    subgraph HostShell ["Host-Shell 8-Port Patchbay (Outside Pure 2x2 VM, Always 1x f_host)"]
        F7["Family 7: Multi-Input Sidechain / 4CM / 7CM / WDW<br/>• Chained 2x2 VM instances, return isolation & outer DirectDry WDW tap<br/>• 1x alignment tracking PDC (20/20/3 Live, 38/32/3 Master)"]
    end

    subgraph PooledBuses ["Stage-Addressable Pooled Bus Atoms {T, P, Q}"]
        F1["Family 1: Bistables & PLL Synths<br/>• Pooled P (328 B @ f_s,core): g_trk LPF + 8-Feat T1+<br/>• Smooth Half & Quarter-Angle Sub-Octaves via rsqrt_pos_nr3"]
        F2["Family 2: Carrier Mod & Stereo Hilbert SSB<br/>• Pooled P H1 Lattice + 4x Q0.32 Phasors (0-ULP TSYN Lock)<br/>• P -> D AM/Ring-Mod, P -> L Sweeps & Slot 31 L/R Stereo AM"]
        F3["Family 3: Pitch Shifters & Shimmer<br/>• Unified 1x Pooled T ([1, 2, 3, 4] Quads, tau >= 4 Highway Return, 5.0 s / 2^20 Cap)<br/>• Convex M_fb, Bipolar g_loop, ±64 Hz Ramp, Shimmer & Freeze"]
    end

    subgraph CoreAndAcoustic ["Homogeneous [L -> M -> D -> S] x 4 + [L_4 -> M_4 -> L_5] Strips & Unified 1x T"]
        F4["Family 4: Hysteretic Dynamics & Ducking<br/>• Per-Cell D_c: Bidirectional UnifiedLogKneeVca (Comp & Gate)<br/>• stereo_link, R->L Aux-Key Ducking, Causal e_c -> L_{c+1}"]
        F5["Family 5: Bitcrusher & Nonlinear Clip<br/>• Pooled Q (36 B Pre/Post-Core): 4-FMA Hermite Quantizer + Q0.32 ZOH<br/>• S_c AlgADAA1(4096, NR3) + C2 Wavefolder + Cross-Lane M_c"]
        F6["Family 6: Phasers, Vocoders, Cabinets & Acoustic Rooms<br/>• 6-Stage L_0..L_5 + 5-Stage M_0..M_4 ([24..192] Coupled Biquads/Ch)<br/>• Unified 1x T [16..64] Damped Reflections & [0..16] Schroeder FDN"]
    end

    HostShell --> PooledBuses --> CoreAndAcoustic
```

| Family | Hardware Archetypes | SONA v5.0 Seven-Atom Mapping | Core Zero-FDIV Audio-Rate Formulation | Differentiable GPU/CPU Surrogate | Acceptance Criterion |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Family 1: Bistables & PLL Synths** | Boss OC-2, Mu-Tron Octave Divider, Schumann PLL | Pooled `P` (`g_trk` LPF + 8-feat `T1+` @ `f_{s,core}`) → Strips | Stereo-mid 5 Hz DC blocker, 50 Hz `g_trk` LPF, 32-bit branch-cut guard, `rsqrt_pos_nr3` `T1+` features | Precomputed 1-D `P` carrier buffer with smooth phase-difference tracking | Sub-octave frequency/amplitude tracking and zero DC offset |
| **Family 2: Carrier Mod & Hilbert SSB** | Moog MF-102 Ring Mod, Bode 735 Frequency Shifter | Pooled `P` (`H1` + 4× `Q0.32` phasors) + `P -> D` / `P -> L` + `M_c -> S_c` | Post-upsampler `H1` (`<= 0.128°`), `P -> D` AM/ring-mod, diode-bridge `(a+b)² - (a-b)² = 4ab` via `M_0 -> S_0`, `slot31_lr` | 8-Domain UATT + coherence-gated PhaseLock + exact `Q0.32` carrier | SSB rejection >= 42.0 dB across 100 Hz–10 kHz, clean audio-rate Ring Mod |
| **Family 3: Polyphonic & Scale Pitch Shifters** | Eventide H3000, DigiTech Whammy, EHX POG | Unified 1× Pooled `T` (`[1, 2, 3, 4]` quads, `tau >= 4` return, ext up to 5.0 s) | Convex `M_fb`, causal `M_series`, ±64 Hz ramp, 3-phase B-spline, quadrature AM, `eta_even` shimmer, unitary freeze | Continuous Softmax Diatonic Scale Quantizer + Catmull-Rom `∂d/∂μ` | Pitched chord THD+N <= -68 dB and click-free sweep transitions |
| **Family 4: Hysteretic Dynamics & Ducking** | Boss NS-2, SG-1 Slow Gear, UREI 1176LN, SPL Transient, TC 2290 | Per-cell asymmetric `D_c` (`ParaLRU` + `UnifiedLogKneeVca` + `stereo_link` + `b_dyn * e`) & `S_c` `Play-ADAA1` | Branchless C² asymmetric `ParaLRU` (`tau_atk != tau_rel`), 0-FDIV `UnifiedLogKneeVca`, demagnetized `Play-ADAA1` hysteresis, `e_c -> L_{c+1}` | Fused `D+S` 2-step `Quasi-ELK` scan (<= 3,136 B SRAM, zero BPTT truncation) | Silence noise floor reduction >= 72 dB; zero gate chatter |
| **Family 5: Bitcrushers & ZOH Reducers** | E-mu SP-1200, WMD Geiger Counter | Pooled `Q` (36 B, pre/post-core) + `S_c` (`AlgADAA1` + `C²` wavefolder) | 4-FMA `C¹` Hermite quantizer -> `Q0.32` phase-wrap ZOH + `AlgADAA1(4096, NR3)` + `wf_mix` `C²` wavefolder | Analytic `Q` 1-D affine scan & `AlgADAA1` GL/Möbius gradients (zero STE) | Smooth frequency-aliased folddown and full-rate/fractional latch parity |
| **Family 6: Vocoders, Formants, Cabinets & Rooms** | EMS Vocoder 2000, EHX Talking Pedal, Maestro Stage Phaser, Cabinets | 6-stage `L_0..L_5` + 5-stage `M_0..M_4` (`[L_4 -> M_4 -> L_5]`) + 1× `T` (`[16..64]` reflections) | Passive 2×2 `TPT-SVF` (`L_0..L_5`), coupled modal `[L_4 -> M_4 -> L_5]` (`[8..64]` post-`S_3` biquads), continuous-lag `T` reflections | < 5 ms Schoukens `H_post` Vector Fitting + fused `L+M` 4,096 B Blelloch scan | Vowel formant peaks (`F₁, F₂, F₃`) within ±0.4 dB |
| **Family 7: Multi-Input Sidechain / 4CM / 7CM / WDW** | Dual-amp 4CM/7CM loops, keyed gates/ducks, WDW rigs | Outer Host-Shell 8-Port Patchbay + Mid/Side strip entry (`w_in_mid/side`) + `DirectDry` WDW | Return-to-send isolation, 1× alignment tracking `PDC`, outer `DirectDry` WDW tap, `R -> L` Aux-Key sidechain in `D_c` | Decoupled dual-target multi-task loss `L_4CM = λ_pre L_pre + λ_post L_post` | Sidechain split stability and isolated send paths |

### 4.1 Family 1: Bistables & PLL Guitar Synthesizers

`r[arch.families.f1-bistables]`

Analog archetypes include the Boss OC-2, Mu-Tron Octave Divider, and Schumann PLL, which use CMOS 4013 dual D-flip-flops and 4046 VCO PLLs to derive $f_0/2$ and $f_0/4$ sub-octaves. SONA realizes this family via pooled bus `P` (`T1+`: 1-pole 50 Hz pre-`T1` LPF `g_trk`, 5 Hz stereo DC blocker, 32-bit branch-cut guards, `rsqrt_pos_nr3`, and 8 continuous sub-harmonic features clocked at `f_{s,core}` per [op_m_modal_kautz.md §3](../dsp/op_m_modal_kautz.md#3-family-1-sub-harmonic-synthesizers-bistable-dividers--pll-tracking)).

### 4.2 Family 2: Audio-Rate Carrier Modulation & Hilbert SSB

`r[arch.families.f2-hilbert-ssb]`

Analog archetypes include the Moog MF-102 Ring Modulator and Bode 735 Frequency Shifter built around 4-quadrant multipliers and dual 90° dome networks. SONA pairs pooled bus `P` stereo `H1` (<= 0.128° phase error across 20 Hz..Nyquist at `f_{s,core}`) and 4-lane `Q0.32` quadrature phasors (`P -> D` AM/ring-mod, `P -> L` sweeps, `M_c -> S_c` diode-bridge cross-products, and `slot31_lr` stereo AM per [op_m_modal_kautz.md §2](../dsp/op_m_modal_kautz.md#2-family-2-hilbert-ssb-lattice--carrier-modulation)).

### 4.3 Family 3: Polyphonic Phase-Locked & Intelligent Scale Pitch Shifters

`r[arch.families.f3-pitch]`

Analog and digital archetypes include the Eventide H3000, DigiTech Whammy, and EHX POG. SONA realizes polyphonic pitch shifting and shimmer via pooled bus `T` using centered Hermite-Hann windows, ±64 Hz delay ramps, 3-phase B-spline modulation, quadrature AM, passive convex `M_fb`, causal `M_series`, `eta_even` shimmer (`V_ceil = 4.0`), bipolar `g_loop`, and unitary freeze ([op_t_transport.md](../dsp/op_t_transport.md)).

### 4.4 Family 4: Hysteretic Dynamics, Noise Gates, Limiters & Ducking

`r[arch.families.f4-dynamics]`

Hardware archetypes span the Boss NS-2, Boss SG-1 Slow Gear, UREI 1176LN, SPL Transient Designer, and TC 2290. SONA models these behaviors cleanly with zero white-box gate or VCA special cases using per-cell dynamic atoms D_c (branchless $C^2$ asymmetric ParaLRU with independent `tau_atk_inv_hz` and `tau_rel_inv_hz`, stereo link in [0, 1], bidirectional 0-FDIV `UnifiedLogKneeVca`, zero-at-silence `b_dyn * e`, and causal `e_c -> L_{c+1}` modulation) paired with demagnetized Stop/Play-ADAA1 hysteresis in S_c and continuous `freeze_mix`.

### 4.5 Family 5: Sample-Rate Reducers, Bitcrushers & Non-Smooth Digital Quantizers

`r[arch.families.f5-bitcrusher]`

Hardware archetypes include the E-mu SP-1200 and WMD Geiger Counter. SONA evaluates pooled bus Q (36 B, routable pre-core and post-core at 1× host rate) in `quantize -> ZOH` order (4-FMA $C^1$ Hermite staircase quantizer -> wet blend -> `Q0.32` phase-wrap ZOH), paired with `S_c` (`AlgADAA1(4096, NR3)`, `wf_mix` $C^2$ wavefolding, and cross-lane `M_c` mixing per [op_n_paralru_and_polyadaa.md §2.3](../dsp/op_n_paralru_and_polyadaa.md#23-family-5-precomputed-reciprocal-zoh-sample-rate-reducer--bitcrusher)).

### 4.6 Family 6: Multi-Band Vocoders, Formant Vowels & Barberpole Tank

`r[arch.families.f6-formants]`

Analog and acoustic archetypes include the EMS Vocoder 2000, EHX Talking Pedal, Maestro Stage Phaser, speaker cabinets, and acoustic rooms. SONA pairs 6-stage `L_0..L_5` passive ZDF `TPT-SVF` and 5-stage `M_0..M_4` cross-lane mixing (24, 48, 96, or 192 total coupled biquads/ch, including the zero-delay post-`S_3` `[L_4 -> M_4 -> L_5]` modal/formant tail addressed independently via `AFARS`; [op_m_modal_kautz.md](../dsp/op_m_modal_kautz.md)) with unified 1× pooled T continuous-lag damped reflections (16, 32, 48, or 64 taps in `O(K)` MACs) and 0, 8, 12, or 16 Schroeder diffusers across 44.1..384 kHz.

### 4.7 Family 7: Multi-Input Sidechain / 4CM / 7CM / WDW Units

`r[arch.families.f7-multi-input]`

Rig topologies include external 4CM/7CM dual-amp loops, auxiliary key sidechain compression and gating, and Wet-Dry-Wet (WDW) rigs. The outer host engine shell wraps an 8-Port Patchbay strictly at 1× host rate enforcing return-to-send isolation, outer `DirectDry` WDW tapping (`ref[dsp.router.wdw-contract]`), and 64-tap / 16-tap / 4-tap parallel alignment tracking reported VM latency `PDC` (`ref[dsp.router.parallel-alignment]`) around pure 2-in / 2-out VM instances.

Inside each 2-in / 2-out VM instance, per-strip voltage-normalized Mid/Side entry (`w_in_mid`, `w_in_side`) and per-cell `D_c` (`stereo_link`, `R -> L` Aux-Key sidechain sensing, and `M_c` `ms_couple`) realize arbitrary sidechain keying and Mid/Side mastering with zero white-box routing flags.

---

## 5. End-to-End Trainer–Engine Isomorphism & Requirement Traceability

### 5.1 End-to-End Isomorphism Scope

`r[arch.isomorphism.guarantees]`

SONA establishes end-to-end capture–engine isomorphism across the shared portable 32-bit operator library, the deterministic zero-allocation 2-in / 2-out DSP virtual machine (`.dnam-bin` v5.0), the unified host/runtime/DRM shell (`.dnam`), compiled GPU compute shaders, and the four-stage deterministic Circuit-Union + `AFARS` solver per [ADR-0022](../../adr/0022-sona-state-space-operator-and-webgpu-architecture.md) and [ADR-0030](../../adr/0030-sona-v5-seven-atom-interleaved-architecture.md).

### 5.2 Single-Source SONA Serialization & CPU/GPU Parity

`r[arch.isomorphism.sona-serialization]`

SONA v5.0 serializes continuous-time sample-rate-invariant parameters across 1, 2, 4, or 8 homogeneous `[L -> M -> D -> S] × 4 + [L_4 -> M_4 -> L_5]` strips (3-source Mid/Side `(u_in, s_core_<t, v_T)` Strip-Highway ingress weights, six L stages, five M matrices + `ms_couple`, four D stages, four S stages with `wf_mix` and `rect_sign_mask`, and binary32 base `W_ro_L/R[28]`).

Pooled buses serialize unified 1× temporal bus T (16, 32, 48, or 64 continuous-lag damped reflections at $\tau \ge 1$, 1 to 4 modulated quads with $\tau \ge 4$ on tier-causal `v_T -> Strip` returns and up to 5.0 s / $2^{20}$ frames, and 0, 8, 12, or 16 Schroeder stages across 44.1..384 kHz), pooled P (328 B), pre/post pooled Q (36 B), and the unified Arena 0 AFARS control table (11,968 B, up to 128 tier-sorted targets, fixed-offset dense `z_head[0..8]`, and per-strip cold half-precision `W_ro_head[8][2][28]`; [webgpu_and_varpro_solver.md §4.1](../training/webgpu_and_varpro_solver.md#41-zero-ulp-engine-capture-isomorphism-parity)).

### 5.3 Four-Stage Circuit-Union, `AFARS` Assembly & Constructive Strip Boosting

`r[arch.isomorphism.two-sweep]`

The SONA v5.0 Split-Precision 32-Bit WebGPU and 64-Bit Host VarPro Pipeline ([webgpu_and_varpro_solver.md](../training/webgpu_and_varpro_solver.md), [ADR-0030](../../adr/0030-sona-v5-seven-atom-interleaved-architecture.md)) executes four deterministic stages:

| Solver Stage | Mechanism & Bounded Complexity |
| :--- | :--- |
| **1. `ReferencePivot` SIMO Circuit-Union Board** | Pool excited BLA spectra (principal-phasor salience pooling), unexcited distortion bins, multi-cluster GCC-PHAT delays (dual-rate 1..=6 short-lag 1× ER priority), octave-pooled LFOs, and dynamic quantiles across all stems via SIMO Multi-Port Vector Fitting to freeze one canonical board `Theta_board` (ordered `L_0..L_5` lanes, `G_0`-whitened `PiSSA-DoRA` subspace-novelty `w_ro_head[0..8]` with -12 dB radial gate, Multi-RHS VarPro `M_0..M_4` co-training across `K_rep <= 4` stems). |
| **2. Dual Harmonic Router & Observable `Subspace-LM`** | Route controls without name heuristics (`REQ-1.6`) via dual within-stem + adaptive ridge multivariate harmonic scaling; run anisotropic multi-parent MST-rooted Observable Rank-`r <= 24` `PiSSA` `Subspace-LM` solves over full-coreset Stratified 4-Regime Warm-Carry Multiple-Shooting (16,384 active frames + >= 32,768-fr macro polish) with `iter = 0` Ultra `AdaptiveDualWeights`, warm-state causal `MODE_A_SWEEP`, Hilbert rotary inertia, GCC-PHAT BBD Doppler, and `WE` `freeze_mix` extraction, exporting converged `(theta_hat^(w), B_w)`. |
| **3. Helmert `AFARS` Assembly & Progressive Boost** | Fit joint orthonormal Helmert sum-to-zero switch strata, Möbius `Padé-[1/1]` 1D splines with Fritsch–Carlson slope limits under pullback metric `B_w`, and vanishing-boundary 2D/3D cliques in < 2 ms; persist origin-centered packed `W_s × 7,104 B` `"GRAS"` capsules (< 2 ms zero-WAV Studio edits); run mode-matched Live 2× (Lite/Full) and Master 4× (Pro/Ultra) non-collinear progressive strip boosting (Envelope-Theorem `L-BFGS` persistence, 9×9 Woodbury `w_ro_head[1..7]`, `[30..226]` Block-Triangular `STAT`), `DefaultOrigin` linear-mute origin shift (0 idle MACs), and < 1.5 ms `PAFA` (`uatt_jnd`) probes. |
| **4. Deterministic Per-Setting Worker Sharding** | Shard independent per-setting `P = 0` solves deterministically across WASM Workers and native threads (`REQ-4.3`) inside <= 4,096 B `L+M` / 2,064 B `D+S` GPU SRAM and certify mode-matched Live/Master parity + < 1.5 µs Bernstein BIBO. |

### 5.4 Non-Stop 3-Phase Audit Wiring

`r[arch.isomorphism.audit-wiring]`

The solver pipeline combines startup variance gates, non-stop 3-phase clamping (`[CLAMP-RANGE]`, `[CLAMP-SWITCH]`, `[CLAMP-STABILITY]`, `[CLAMP-RAIL]`, `[CLAMP-DYNAMIC]`), and `[STAB-ZERO-DC]` / under-1.5 µs Bernstein convex-box BIBO certification across all active `AFARS` targets inside the compile-time fixed tier profiles per [control_space_audit.md](../training/control_space_audit.md).

### 5.5 True-Stereo Input Preservation & 2-In / 2-Out / 8-Port Shell Routing

`r[arch.isomorphism.stereo-preservation]`

Stem extraction preserves 2-channel audio arrays $\mathbf{X} \in \mathbb{R}^{N \times 2}$ (Left/Right or Main/Aux) for pure 2-in / 2-out VM identification (Mid/Side strip entry, `M_c` `ms_couple`, `D_c` `stereo_link`, coupled `[L_4 -> M_4 -> L_5]`, and unified 1× pooled T), while `1 -> 1` mono captures dispatch the 4-lane mono fast path (2× speedup, 0-ULP stereo parity) and the outer host shell enforces 8-Port Patchbay routing and post-VM M/S width.

### 5.6 Nested 4-Tier Fixed-Shape Extraction (Lite ⊂ Full ⊂ Pro ⊂ Ultra)

`r[arch.isomorphism.nested-bus]`

SONA builds a fixed-shape nested 4-tier hierarchy matching `REQ-5` across Lite, Full, Pro, and Ultra profiles (`[1, 2, 4, 8]` strips = 8 / 16 / 32 / 64 stereo lanes).

Captured models persist v5.0 `"sona"` runtime weights (`WGHT`), cached trajectories, Block-Triangular `uplo='U'` sufficient statistics (`STAT`), and packed `W_s × 7,104 B` `"GRAS"` pullback sufficiency capsules inside `.dnam-proj` per [project_container_format.md §2.3](../containers/project_container_format.md#23-block-triangular-stat-uplo--u--per-stem-pullback-gras-capsules).

### 5.7 Cross-Cutting Structural Invariants

`r[arch.refinements.summary]`

Seven orthogonal atoms (homogeneous `[L -> M -> D -> S] × 4 + [L_4 -> M_4 -> L_5]` 28-feature strips plus pooled 1× T, core-rate P, and 1× pre/post Q) execute unconditionally across the pure 2×2 Causal Strip-Highway (`(u_in, s_core_<t, v_T)`) and unified 1× temporal bus (`y = y_strips + y_T + G_di * u_pdc`) under Core-Only 2-mode multirate (`HB31_LIVE`/`DECIM47_LIVE` PDC = 20/20/3 vs Master `HB63+23`/`DECIM63_MASTER` + `Box2` PDC = 38/32/3) across 44.1..384 kHz.

Continuous-time sample-rate-invariant wire units hydrate once at load (including continuous-lag `[16, 32, 48, 64]` 1× T reflections in `O(K)` MACs and Schroeder scaling through 384 kHz), while strip-major 4-frame micro-chunk register pinning (`tau >= 4` on `v_T -> Strip` returns) guarantees 0-ULP `process(1) == process(4) == process(16)`, 0-ULP lower-tier invariance across Lite..Ultra, and 0-ULP `1 -> 1` mono-to-stereo equivalence.

Compiled GPU compute shaders execute single-encoder 256 × 1,024 = 262,144-subsample hierarchical L+M (4,096 B SRAM) and 2-step `Quasi-ELK` D+S (<= 3,136 B SRAM) scans, pre-downsample `W_ro * Phi` contraction, and 32-bit Ozaki reductions inside <= 15.0 KiB SRAM and <= 1.5 GiB WebGPU / <= 512 MiB async WASM Worker Pool budgets (`REQ-4.2`, `REQ-4.3`).

Execution-ordered cache-locked working sets (`SONA_V5_HOT_L1D_BYTES` = 4,160 / 6,784 / 12,032 / 21,504 B inside 4,608 / 8,192 / 16,384 / 32,768 B ceilings) and 64-byte-aligned v5.0 arenas (`ARENA_TIER_BYTES` = 15,552 / 18,624 / 24,320 / 35,264 B, 2,624 B/strip) keep `.dnam-bin` Arena 0 control-complete (D = 16, `REQ-5.6`) with live-carrier Tardos + intra-tier `SO(k)` + `SO(4)`/`SO(8)` buyer watermarking (`REQ-8.5`).

### 5.8 Canonical SONA Requirement Realization Matrix (`REQ-1`–`REQ-8.8`)

`r[arch.verification.matrix]`

| Goal ID | Requirement Domain | SONA v5.0 Architectural Realization | Canonical Specifications |
| :--- | :--- | :--- | :--- |
| **`REQ-1`** | **Model Classes & Accuracy** | Homogeneous `[L -> M -> D -> S] × 4 + [L_4 -> M_4 -> L_5]` 28-feature strips (`[1, 2, 4, 8]`, `(u_in, s_core_<t, v_T)` Strip-Highway) + pooled `{T, P, Q}` (`[16..64]` 1× reflections, `[1..4]` quads, `[0..16]` Schroeder) across 44.1..384 kHz. | [op_t_transport.md](../dsp/op_t_transport.md), [op_m_modal_kautz.md](../dsp/op_m_modal_kautz.md), [op_n_paralru_and_polyadaa.md](../dsp/op_n_paralru_and_polyadaa.md) |
| **`REQ-1.5`** | **Full-Rig Multi-Control Modeling** | Unified Arena 0 `AFARS` ControlBus (11,968 B, up to 128 tier-sorted unaliased targets + dense `z_head[0..8]`, `slot31_lr`) + 4-frame micro-ramp (`K_ctrl = 16..128`, 16..64-frame switch ramp). | [parametric_control_bus.md](../dsp/parametric_control_bus.md), [webgpu_and_varpro_solver.md](../training/webgpu_and_varpro_solver.md) |
| **`REQ-1.9`** | **Universal Black-Box Runtime & Solver** | Fixed unconditional 7-atom tier basis parameterized strictly by learned weights (`ref[arch.pillars.universal-black-box]`, `ref[repo.code.universal-black-box]`), zero white-box sub-circuits, zero bypass flags, and data-driven ID. | [sona_architecture.md §1.1](#11-four-foundational-pillars-of-sona), [project_and_documentation_quality.md §1](project_and_documentation_quality.md#1-static-type-safety--package-import-boundaries) |
| **`REQ-2`** | **Quality, Control Bus & Tempo Sync** | 8-Domain UATT (`MinPhaseErbletBank`, coherence-gated `UattScore` + JND monotonicity, non-blocking advisories), Quad-LFO `AFARS` ControlBus, and < 1.5 µs Bernstein convex-box BIBO clamping. | [psychoacoustic_quality_and_tiers.md](psychoacoustic_quality_and_tiers.md), [control_space_audit.md](../training/control_space_audit.md) |
| **`REQ-2.5`** | **MIDI / Host Tempo Sync** | 20–400 BPM `Q64`/`Q32` physical `PeriodMs`/`FrequencyHz` tempo tracking (`TSYN` rows + `sub == 0` `P`/`T`/`q2` beat-phase relock + 3 anchors, 0-ULP Live↔Master↔384k parity). | [parametric_control_bus.md §7](../dsp/parametric_control_bus.md#7-host-midi-and-tap-tempo-synchronization-req-25) |
| **`REQ-3`** | **Capture Vault Editing & Capsule Persistence** | Single-file `.dnam-proj` v5.0 (`DNPJ`), 2.0–2.5 s 32-bit float `INPC`/`STMC` capsules, Block-Triangular `[30..226]` `STAT` (< 0.2 ms) + packed `W_s × 7,104 B` `"GRAS"` pullback capsules (< 2 ms Studio re-assembly), HTTP Range sync, and Two-Path Vault editing. | [iterative_resume_and_caching.md](../training/iterative_resume_and_caching.md), [project_container_format.md](../containers/project_container_format.md) |
| **`REQ-4`** | **Portable 32-Bit WebGPU + 64-Bit Host Training** | Single-source portable kernels + compiled GPU shaders (4,096 B `L+M` / <= 3,136 B `D+S` 2-step `Quasi-ELK` SRAM, 262,144-subsample hierarchical scans), async WASM Worker Pool + multi-core CPU pool (`REQ-4.3`), and Ozaki + Zone/ERB VarPro. | [webgpu_and_varpro_solver.md §3](../training/webgpu_and_varpro_solver.md#3-wide-significand-gram-contraction--cross-platform-accuracy) |
| **`REQ-5`** | **Multi-Tier Slimmable Scaling** | Compile-time nested `[1, 2, 4, 8]` strips (8 / 16 / 32 / 64 lanes), unified progressive `t = 0..3` multi-stem Matryoshka boosting, zero-mutation `.dnam-bin` truncation, 64-frame upper-delta upshift ramp, and Arena 0 `AFARS` `tier_target_end` Lite rank preservation. | [sona_architecture.md §2–§3](#2-4-tier-slimmable-simd-hierarchy-lite--full--pro--ultra), [dnam_binary_format.md](../containers/dnam_binary_format.md) |
| **`REQ-6`** | **Embedded Real-Time Execution** | `>= 14×` Lite 2× (4,160 / 6,784 / 12,032 / 21,504 B hot L1D inside 4,608 / 8,192 / 16,384 / 32,768 B ceilings; cold `active_strip_exec_mask`) @ 48 kHz on Cortex-A76, 4-frame micro-chunks (0-ULP `1 == 4 == 16`), zero FDIV/FSQRT/IDIV/allocs. | [sona_architecture.md §1–§2](#1-executive-summary--core-architectural-pillars) |
| **`REQ-7`** | **Unclipped 32-Bit Signal Chain, Topologies & Stability** | ±100.0 (+40 dBFS) certified unclipped envelope, ±1e9 all-finite safety guards, 1→1 (4-lane fast path)/2→1/1→2/2→2 topologies (0-ULP Mid/Side parity), and 3-phase control clamping. | [router_and_crossbar_topology.md](../dsp/router_and_crossbar_topology.md), [control_space_audit.md](../training/control_space_audit.md) |
| **`REQ-8.1`–`REQ-8.8`** | **Provenance, Enclave DRM, Watermarking & Compact Containers** | RFC 8785 JCS header digest, suite-agile `DAU2`/`DAI2`/`DSA2` RFC 10073 signatures, SLH-DSA-SHAKE-192s OEM roots, ML-KEM-1024 + P-384 HPKE, live-carrier Tardos + intra-tier `SO(k)` + `SO(4)`/`SO(8)` buyer gauge (`<= -110 dB` null), < 0.1 ms `.dnam-prev`, and v5.0 containers. | [provenance_and_enclave_drm.md](../security/provenance_and_enclave_drm.md), [watermarking_and_marketplace.md](../security/watermarking_and_marketplace.md), [dnam_binary_format.md](../containers/dnam_binary_format.md) |

---

## 6. Subsystem Specification Index

`r[arch.index.subsystems]`

The tables below index every canonical specification and active architectural decision record across the DNAM architecture.

| Domain | Specification | Scope & Primary Subsystems |
| :--- | :--- | :--- |
| **Architecture** | [psychoacoustic_quality_and_tiers.md](psychoacoustic_quality_and_tiers.md) | 8-Domain UATT (`MinPhaseErbletBank`, `5-View Skew`, Diagonal Bispectrum, non-blocking creator advisories), mode-matched qualification, coherence-gated `UattScore` & JND monotonicity (`ref[qual.tiers.floors-not-stopping-criteria]`). |
| **Architecture** | [project_and_documentation_quality.md](project_and_documentation_quality.md) | Repository 5-layer diamond code boundaries, strict typing, modular decomposition, constant evaluation, black-box purity, and documentation guardrails (`r[repo.*]`). |
| **Real-Time DSP** | [op_t_transport.md](../dsp/op_t_transport.md) | Unified 1× Pooled Temporal Bus `T` (`[16, 32, 48, 64]` continuous-lag damped reflections at `tau >= 1`, `[1, 2, 3, 4]` modulated quads up to 5.0 s with `tau >= 4` tier-causal `v_T -> Strip` returns, `[0, 8, 12, 16]` Schroeder FDN across 44.1..384 kHz, unitary freeze). |
| **Real-Time DSP** | [op_m_modal_kautz.md](../dsp/op_m_modal_kautz.md) | Passive 2×2 `TPT-SVF` (`L_0..L_5`), coupled zero-delay post-`S_3` modal/Kautz tail `[L_4 -> M_4 -> L_5]` (`[24, 48, 96, 192]` total coupled biquads/ch addressed independently via `AFARS`), and pooled bus `P` (328 B `H1`, `g_trk`, `T1+`, 4× `Q0.32` phasors @ `f_{s,core}`). |
| **Real-Time DSP** | [op_n_paralru_and_polyadaa.md](../dsp/op_n_paralru_and_polyadaa.md) | Per-cell asymmetric `D_c` (`ParaLRU`, `UnifiedLogKneeVca`, `stereo_link`, `P -> D` AM, `b_dyn * e`, `e_c -> L_{c+1}`), waveshaper `S_c` (demagnetized `Play-ADAA1` hysteresis, `AlgADAA1(4096, NR3)`, `C²` wavefolder, delay-matched `lin_mix`, `[STAB-ZERO-DC]`), and pooled `Q` (36 B). |
| **Real-Time DSP** | [router_and_crossbar_topology.md](../dsp/router_and_crossbar_topology.md) | Pure 2×2 Strip-Highway VM at `f_{s,vm} == f_{s,host}` (`(u_in, s_core_<t, v_T)` causal ingress, `HB31_LIVE` / Master 4×, `[1, 2, 4, 8]` 28-feature strips, `y = y_strips + y_T + G_di * u_pdc`), outer 1× host 8-Port Patchbay (`DirectDry` WDW via PDC), and continuous-time ZOH hydration. |
| **Real-Time DSP** | [parametric_control_bus.md](../dsp/parametric_control_bus.md) | Unified Arena 0 `AFARS` ControlBus (11,968 B, up to 128 tier-sorted unaliased targets, 9 ANOVA switch rows, 20 Möbius `Padé-[1/1]` 1D curves, 4 2D/3D cliques, 80 dynamic edges, `SO(8)`-closed dense `z_head[0..8]`, < 1.5 µs Bernstein BIBO), `K_ctrl = 16..128`, 4-frame micro-ramp, `slot31_lr`, and `TSYN` lock. |
| **Training & Audit** | [webgpu_and_varpro_solver.md](../training/webgpu_and_varpro_solver.md) | Four-stage deterministic Circuit-Union + `AFARS` solver (`ReferencePivot` SIMO board, 8-site offline attention, `PiSSA-DoRA` + Multi-RHS VarPro co-training, dual harmonic-scaling router + Observable Rank-`r <= 24` `PiSSA` `Subspace-LM` over 4-Regime Warm-Carry Multiple-Shooting, < 2 ms Helmert `AFARS` assembly, non-collinear progressive strip boosting + 9×9 Woodbury `w_ro_head[1..7]`, `[30..226]` `STAT`, 4,096 B / 2,064 B GPU scans). |
| **Training & Audit** | [iterative_resume_and_caching.md](../training/iterative_resume_and_caching.md) | Dual-space factored control stem resume, < 0.2 ms `STAT` / < 2 ms packed `W_s × 7,104 B` `"GRAS"` zero-WAV Vault editing, and capsule compaction. |
| **Training & Audit** | [control_space_audit.md](../training/control_space_audit.md) | Non-stop 3-phase control-space audit, < 1.5 µs Bernstein convex-box BIBO certification, and < 1.5 ms `PAFA` (`uatt_jnd`) probe recommendation. |
| **Training & Audit** | [capture_and_alignment.md](../training/capture_and_alignment.md) | Hardware excitation, multi-mic calibration, 524,288-pt GCC-PHAT delay seeding, and PDC-aware alignment. |
| **Containers** | [dnam_binary_format.md](../containers/dnam_binary_format.md) | 64-byte-aligned v5.0 `"sona"` binary format stack (continuous-time `.dnam-bin` `DNBN` and `.dnam` shell container). |
| **Containers** | [project_container_format.md](../containers/project_container_format.md) | Single-file cloud-ready `.dnam-proj` v5.0 (`DNPJ`) Capture Vault container (`[30..226]` `STAT`, `GRAS`, `DNPR` `modal_poles_q8[16]` from highest-Q strip `L` stages). |
| **Security** | [provenance_and_enclave_drm.md](../security/provenance_and_enclave_drm.md) | Suite-agile PQC signatures, SLH-DSA OEM roots, ML-KEM-1024 + P-384 HPKE enclave DRM, and protection profiles. |
| **Security** | [watermarking_and_marketplace.md](../security/watermarking_and_marketplace.md) | Live-carrier Tardos watermarking, 0-ULP signed-permutation + intra-tier `SO(k)` + `SO(4)`/`SO(8)` buyer gauge, structural fingerprint, and < 0.1 ms `.dnam-prev` synthesis. |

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
| [ADR-0030](../../adr/0030-sona-v5-seven-atom-interleaved-architecture.md) | SONA v5.0 seven-atom interleaved architecture (Pure 2×2 Causal Strip-Highway `[L -> M -> D -> S] × 4 + [L_4 -> M_4 -> L_5]` 28-feature strips + unified 1× temporal bus `T` + `{P, Q}`), `HB31_LIVE`, unified Arena 0 `D = 16` `ControlBus`, continuous-time wire, live-carrier watermarking, progressive cached `VM_t` boosting, and JND monotonicity |
| [ADR-0031](../../adr/0031-suite-agile-post-quantum-container-security.md) | Suite-agile post-quantum container security (SLH-DSA-SHAKE-192s OEM roots, RFC 10073 `MLDSA87-ECDSA-P384-SHA384` `DAU2`/`DAI2`/`DSA2` & `.dnam-proj` `AUTH`, and `draft-ietf-hpke-pq` ML-KEM-1024 + P-384 HPKE) |
