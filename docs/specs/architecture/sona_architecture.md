---
id: spec.arch.sona
title: "State-Space Operator Neural Architecture (SONA) System Overview"
status: canonical
version: "4.0.0"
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
  - ADR-0024
  - ADR-0025
  - ADR-0026
  - ADR-0027
  - ADR-0028
---

# State-Space Operator Neural Architecture (SONA) System Overview

This specification defines the State-Space Operator Neural Architecture (SONA v4.0) for **Dynamic Neural Audio Modeler (DNAM)** across its portable 32-bit operator library, deterministic zero-allocation DSP virtual machine, compiled GPU compute shaders, unified client runtime, and non-causal trainer attention / split-precision solver.

SONA v4.0 unifies analog, digital, and acoustic hardware inside a pure 2-in / 2-out DSP virtual machine running unconditionally at host rate `f_{s,vm} == f_{s,host}`. Its Top-of-Frame Crossbar combines SensoryQuad v4 Log-Knee VCA, Op-N[Pre] v4 (`quantize -> ZOH`), Core-Only 2-mode HB-FIR (`Live` 2× / `Master` up to 4×), native Op-P v4 with decoupled gates, and `tau_eff >= 42.0` Op-T reads.

That crossbar drives a Block-0 Matched Front SVF Pre-Bank (`[1, 2, 2, 3]` ahead of `q0/q4/q8`) and Quad-Major 8-subsample 4-Block Matryoshka Core (3-tap SVF, Pred-Corr PHS, smooth ParaLRU, `AlgADAA1(4096)`, `Box2` in Master, chunk `lin_mix == 1.0` bypass, SE-Bus, GLU, `g_edge[0..6]`, and split `W_ro_head`).

Downstream stages comprise ModalConvolver v4 (early FIR, 2-basis `fp16` morph, `ErSparseBank`, Kaiser polyphase high-SR FIR up to 192 kHz, and per-bank onset Kautz), LinearReadout (`ro_pole_48k` + split `W_ro_head`), and Op-T v4 (`M_fb`, bipolar `g_loop`, `M_series`, quadrature AM, shimmer, unitary freeze, and slot 31 L/R) driven by deterministic ControlBus v4 GRA (+24 B reclaimed), while host multi-port 4CM/WDW routing wraps outside the VM.

A unified runtime spans web, desktop, and DAW plugin hosts alongside offline desktop training workers (1–2 GiB WebGPU compute or 512 MiB WASM CPU fallback running 8M–16M non-causal `Perceiver IO` teacher/OOD generalization; `REQ-4.3`), cleanly decoupled from the lean real-time audio-thread VM (`REQ-6.1`, 6,336 B + 24 B reclaimed non-Tardos/non-`SO(4)` container footprint).

For implementation-agnostic requirements, see [system_goals_and_requirements.md](../../requirements/system_goals_and_requirements.md). For psychoacoustic quality tiers, see [psychoacoustic_quality_and_tiers.md](psychoacoustic_quality_and_tiers.md). For architectural rationales and trade-offs, see [ADR-0024](../../adr/0024-sona-v4-kernel-hb-fir-perimeter-and-control-bus-gra.md), [ADR-0025](../../adr/0025-unified-runtime-and-non-causal-trainer-attention.md), [ADR-0026](../../adr/0026-core-only-multirate-offline-and-crossbar-latency-invariance.md), [ADR-0022](../../adr/0022-sona-state-space-operator-and-webgpu-architecture.md), [ADR-0015](../../adr/0015-realtime-host-concurrency-spsc-and-telemetry-seqlock.md), [ADR-0019](../../adr/0019-simd-kernel-architecture-and-realtime-execution-optimizations.md), and [ADR-0020](../../adr/0020-modular-monorepo-and-dnam-proj-container.md).

---

## 1. Executive Summary & Core Architectural Pillars

### 1.1 Four Foundational Pillars of SONA

SONA v4.0 establishes four foundational pillars across real-time audio execution, `ControlBus` v4 (`GRA`) modulation, v4.0 cache-aligned binary containers (6,336 B non-Tardos/non-`SO(4)` byte reclamation), and non-causal teacher-student WebGPU/VarPro identification.

#### 1.1.1 Pillar 1: Dual-Space Factored Control Architecture

`r[arch.pillars.dual-space-control]`

SONA factors `ControlBus` v4 (`GRA`) latent trajectories (`z_stage[0..8]`, `z_head[0..8]`, `g_edge[0..6]`, `op_t_q[0..16]`) and split `W_ro_head` subspace coordinates from shared `StarCenter` trajectories to enable non-destructive Capture Vault stem editing as specified in [iterative_resume_and_caching.md §1.2](../training/iterative_resume_and_caching.md#12-two-path-vault-editing--dependency-digests).

#### 1.1.2 Pillar 2: Unified Self-Similar Dual-Rate Control Plane (`ControlBus` v4 `GRA`)

`r[arch.pillars.dual-rate-plane]`

`ControlBus` v4 (`GRA`) executes at 4-frame aligned cadence `K_ctrl(f_{s,vm}) = 4 * max(2, round(f_{s,vm} / 12_000.0))` (`K_ctrl = 16` at both 44.1 kHz and 48 kHz, `gcd(K_ctrl, 4) = 4`), ramping `[stage_targets(32), z_stage(8), z_head(8), g_edge(6), op_t_q(16)]` via 4-frame micro-ramps (`alpha_chunk = 0.25`) while skipping with zero static MACs when idle.

Across sample rates and render modes, the VM locks the perimeter unconditionally to host rate $f_{s,\mathrm{vm}} = f_{s,\mathrm{host}}$ (44.1–384 kHz) with $\rho_{\mathrm{vm}} = 48000 / f_{s,\mathrm{vm}}$, while only Op-P v4 plus the 4-block CoreQuad stack switch between Live and Master core oversampling.

All four tiers (Lite, Full, Pro, Ultra) evaluate `CoreOversampler` with $M_{\mathrm{core}} = \min(M_{\mathrm{target}}, \lfloor 384000.0 / f_{s,\mathrm{host}} \rfloor)$ (`M_target = 2` in `Live`, `M_target = 4` in `Master`), giving $f_{s,\mathrm{core}} = M_{\mathrm{core}} f_{s,\mathrm{vm}} \le 384{,}000.0$ and $\rho_{\mathrm{core}} = 48000 / f_{s,\mathrm{core}}$.

Cold load precomputes base Front SVF Pre-Bank and core `TPT-SVF` poles $g_{\mathrm{host}} = \tan(\pi f_c / f_{s,\mathrm{core}})$, `k_base = 1/Q`, `SensoryQuad` v4 SVF/ParaLRU ZOH scaling, continuous-time `ComplementLog` decay rates, Kaiser polyphase high-SR FIR taps (scoped to host rates `<= 192 kHz`), and `ro_pole_48k` readout decay (`hp_lp_pole`).

Each `K_ctrl` tick updates deterministic ControlBus GRA (SwiGLU + Padé-[1/1] + anchored 1.5-Entmax), Log-u8 inertia slew, 4× Q0.192 skewed LFOs (`lfo_lane_src_packed` to Op-T), live TSYN lock, CIC-16 SensoryQuad `q3`, native Op-P Q0.32 phasors, and 4-frame micro-ramp targets ([router_and_crossbar_topology.md](../dsp/router_and_crossbar_topology.md)), with Master delaying core snapshots through a cold 4-slot microchunk ring (`delta_D_up = 16`).

#### 1.1.3 Pillar 3: Self-Contained 2,048 B `GRA` Control Arena & Tier-Local Projections

`r[arch.pillars.cp1-projections]`

SONA v4.0 supports $P \ge 0$ physical controls with clamp descriptors, `GRA` 2,048 B arena weights, `TSYN` tempo tables, compact `fp16` `W_ro,0` (`REQ-8.5`), and split `W_ro_head` stored inside the Layer 0 container per [dnam_binary_format.md](../containers/dnam_binary_format.md), reclaiming 6,336 B of redundant v3 control/routing slabs plus 24 B from retired drift scalars without altering Tardos or `SO(4)` watermark bounds.

All tiers use the unified 24-D GRA input (`[z_ctl(4), q1(4), q2(8), q3(4), c_user(4)]` with 4 Q0.192 LFOs, 12-channel `[q_lfo(8), q_env(4)]` dynamic basis, and `O(P + M)` convex-hull BIBO certification) emitting `z_stage`, `z_head`, `g_edge[0..6]`, `op_t_q[0..16]`, `stage_targets[0..32]`, and slot 31 L/R stereo AM modulation ([parametric_control_bus.md §2.3](../dsp/parametric_control_bus.md#23-o1-additive-latent-sufficient-statistic-control-scaling)).

#### 1.1.4 Pillar 4: Universal Trainable & Data-Programmable Black-Box Runtime (REQ-1.9)

`r[arch.pillars.universal-black-box]`

Every SONA v4.0 tier executes a fixed, unconditional 2-in / 2-out mathematical basis parameterized strictly by learned weights. The Crossbar combines SensoryQuad v4 (Log-Knee VCA, CIC-16 `q3`, `block_vca_gain[0..4]`), Op-N[Pre] v4 (quantize -> ZOH), CoreOversampler (Live 2× 15-tap / Master 4× 63/23-tap + Box2), native Op-P v4 (H1, `g_trk` LPF, T1+, decoupled crossbar gates), and Op-T reads (`tau_eff >= 42.0` yielding `tau_ring_cb >= 5.0` on crossbar taps, `tau_min = 5.0` on self-feedback).

Downstream, signal flow enters the Block-0 Matched Front SVF Pre-Bank (`[1, 2, 2, 3]` = 4 / 8 / 8 / 12 linear folded 3-tap SVF lanes paired 1:1 with Block-0 quads via `FLAG_FRONT_SVF_ACTIVE`, lifting series filter depth from 4 to 5 layers with zero 4×4 front mixing matrix).

It then passes unconditionally through the Quad-Major 8-subsample 4-Block Matryoshka Core (`[1,1,1,1]..[3,3,2,2]` with 5/13/24/37 tiles, 3-tap folded SVF, Pred-Corr PHS, smooth ParaLRU, `g_pre(v²)`, `AlgADAA1(4096)`, chunk `lin_mix == 1.0` bypass via `quad_lin_bypass_mask`, SE-Bus, GLU, `g_edge[0..6]`, and split `W_ro_head`), ModalConvolver v4 (FIR, 2-basis morph, cold `ErSparseBank`, onset Kautz), and LinearReadout.

Output conditioning runs through `Op-T` v4 (per-quad routing, passive convex `M_fb`, bipolar `g_loop`, causal `M_series`, quadrature AM, ±64 Hz ramp, 3-phase B-spline, shimmer, unitary freeze, and `slot 31 L/R` stereo gain) driven by `ControlBus` v4—with zero white-box sub-circuits, zero runtime crossovers, and zero conditional bypass flags.

### 1.2 The SONA Architectural Breakthrough

```mermaid
flowchart LR
    HostPatch["Outer Host Shell (Outside 2x2 VM)<br/>(8-Port 4CM/WDW Patchbay, Parallel Align, M/S Width)"]

    subgraph TopCrossbar ["1. Top-of-Frame Crossbar & CoreOversampler (Live 2x / Master 4x)"]
        Sense["SensoryQuad v4 (Modulated TPT-SVF + Peak/RMS + CIC-16)<br/>(Log-Knee VCA g_vca & block_vca_gain[0..4])"]
        PreN["Op-N[Pre] v4 & CoreOversampler (Live 15-Tap / Master 63/23-Tap)<br/>(4-FMA Hermite Q -> Q0.32 ZOH; Integer PDC D_os: 7 / 37 / 31 / 0)"]
        OpP["Native Op-P v4 & 4x Q0.32 Phasors @ f_s,core<br/>(H1 128B + g_trk LPF + 8-Feat T1+; Decoupled Gates)"]
        OpTRead["Causal Op-T Ring Reads (tau_ring_cb = tau_eff - D_os >= 5.0)<br/>(64-Frame Inline Quad 0 / Ext, 4-Frame Micro-Chunks)"]
    end

    subgraph SonaCore ["2. Front SVF Pre-Bank & Quad-Major 4-Block Core (5 / 13 / 24 / 37 Tiles, g_edge[0..6])"]
        Front["Block-0 Matched Front SVF Pre-Bank ([1,2,2,3] = 4/8/8/12 Linear SVFs -> q0/q4/q8)<br/>5th Filter Depth Layer, FLAG_FRONT_SVF_ACTIVE Gated"]
        SVF["3-Tap Folded TPT-SVF & Predictor-Corrector PHS<br/>(2-Block LR4 in Block 0->1, k_nl in 0..16, ||A_tpt||_2 <= 1)"]
        LRU["Smooth ParaLRU + C2 soft_rect + Stereo Link<br/>(Exact Fwd / GL-Mobius O(log2 N) Bwd <= 8.68e-6)"]
        ADAA["g_pre(v^2) + AlgADAA1(4096) + Box2(Master) + lin_mix==1.0 Bypass + SE-Bus + GLU + Split W_ro_head<br/>(Quad-Major 8-Subsample Fusion & 4-Frame Micro-Ramp)"]
        Front --> SVF --> LRU --> ADAA
    end

    subgraph ReadoutLoop ["3. ModalConvolver v4, ControlBus GRA & Op-T v4"]
        Conv["ModalConvolver v4 (FIR + 2-Basis Morph + Cold ErSparseBank)<br/>+ Kaiser Polyphase High-SR (<= 192k) + Per-Bank Onset Kautz"]
        Ctrl["ControlBus v4 GRA (Deterministic, +24 B Reclaimed, SwiGLU + Pade + 1.5-Entmax)<br/>(K_ctrl = 16 @ 44.1/48k, 4-Frame Micro-Ramp, Master delta_D_up Ring)"]
        LoopFB["Op-T v4 (Convex M_fb, Bipolar g_loop, Causal M_series)<br/>+ ±64 Hz Ramp, Quad AM, Shimmer & Unitary Freeze"]
        Out["Zero-DC Trim & 1e9 Safety Out<br/>(+/- 100.0 Envelope -> Host Shell)"]
    end

    HostPatch -->|"2x2 L/R"| Sense
    Sense -.->|"CIC-16 q3"| Ctrl
    Sense -->|"g_vca * x"| PreN
    OpTRead --> PreN
    PreN -->|"CoreOversampler Up"| OpP & SonaCore
    OpP --> SonaCore
    SonaCore -->|"pre_conv"| Conv
    SonaCore -->|"direct_s2"| LoopFB
    Conv -->|"conv_out"| LoopFB
    Ctrl -->|"4-Frame Mod & W_ro_head"| Sense & PreN & OpP & SonaCore & Conv & LoopFB
    LoopFB -. "z^-tau (Self-FB tau_min = 5.0)" .-> OpTRead
    LoopFB --> Out -->|"2x2 L/R"| HostPatch
```

Positioning Op-T crossbar reads at `tau_eff >= 42.0` (`tau_ring_cb = tau_eff - D_os >= 5.0`, self-feedback `tau_min = 5.0`) above Op-N[Pre], 2-mode `CoreOversampler`, native Op-P v4, and the Quad-Major SONA core yields 0-ULP block-size invariance across 1-frame and 16-frame buffers.

It enforces exact integer `D_os` latency (7 Live, 37 or 31 Master, 0 bypass at 352.8–384 kHz), achieving -74.8 dB alias rejection and -37.6 dB high-gain / -42.6 dB clean / -27.2 dB 24-tone `Live↔Master` parity.

Native `f_{s,core}` Op-P v4 steps H1 (128 B hot state, <= 0.128° phase error across 20 Hz..Nyquist without rate-bridge workarounds or midpoint interpolation), 1-pole pre-T1 LPF (`g_trk`), and 8-feature T1+ (56 B) directly at $f_{s,\mathrm{core}}$ with `op_p_to_core` and `phasor_to_core` decoupled from `Op-T` `wet_scale`.

Blending `Op-T` v4 feedback through passive convex cross-quad mixing `M_fb`, bipolar `g_loop in [-0.9990, +0.9990]`, causal `M_series`, `eta_even` shimmer, quadrature AM, and unitary `H_4(1)` `freeze_mix` (0.25 slew) delivers rich spatial modulation inside 64-frame inline Quad 0 + external rings with zero audible hold drift.

Meanwhile, the single-source 32-bit portable operator library compiles identically to CPU vector targets and ahead-of-time GPU compute shaders (`<= 15.0 KiB` workgroup shared memory via `pass0` binary-tree reductions), dispatching pre-Wave-0 Front SVF Pre-Bank quads via `BLOCK_IDX_DIRECT_LINEAR` (`blocks[0]` in `{1, 2, 2, 3}`, +0 B SRAM), Blelloch/GL scans, 256× checkpointing, 3 × 8-bit integer Ozaki reductions, non-causal `Perceiver IO` teacher training, and host VarPro.

#### Dual-Rate (48 kHz Audio vs. 3 kHz Control) SONA Execution Lifecycle

`r[arch.lifecycle.dual-rate]`

Host parameter updates apply at the control boundary in timestamp order, with DAW automation taking precedence over live Studio or MIDI events on exact-timestamp ties per [parametric_control_bus.md](../dsp/parametric_control_bus.md):

```mermaid
sequenceDiagram
    autonumber
    participant Host as Host Engine Shell (8-Port 4CM/WDW Patchbay)
    participant CtrlM as Op-M[Ctrl] (CIC-16 q3 & 4x Q0.192 LFOs)
    participant CtrlN as ControlBus v4 GRA (2,048 B Arena)
    participant Audio as Pure 2x2 VM (Crossbar, HB-FIR, Core, Modal, Op-T)

    Host->>CtrlM: Latch SensoryQuad v4 CIC-16 e[0..4] at K_ctrl (16 @ 44.1/48k)
    CtrlM->>CtrlM: Advance 4x Q0.192 LFOs (Log-u8 inertia + TSYN lock) & q3
    CtrlM->>CtrlN: Emit z_in = [z_ctl, q1, q2, q3, c_user] (24-D)
    alt Controls dirty, TSYN active, or modulators active
        CtrlN->>CtrlN: Evaluate SwiGLU + Pade-[1/1] + anchored 1.5-Entmax + inertia
        CtrlN->>Audio: Emit stage_targets(32), z_stage(8), z_head(8), g_edge(6), op_t_q(16)
    end
    loop Per 4-frame microchunk at f_s,vm == f_s,host (1-frame peel on remainder)
        Audio->>Audio: Step 4-frame micro-ramp (alpha_chunk = 0.25, Master 4-slot ctrl delay ring delta_D_up)
        Host->>Audio: SensoryQuad v4 (Log-Knee VCA) + Op-T Read + Op-N[Pre] v4 -> u_1x
        Audio->>Audio: CoreOversampler Up (Live 2x / Master 4x) -> Op-P v4 + Front SVF Pre-Bank + CoreQuads (+ Box2 in Master, lin_mix==1.0 Bypass) -> Down
        Audio->>Audio: ModalConvolver v4 (FIR + ErSparseBank + Kautz) -> Op-T v4 (M_fb/M_series/Slot 31 L/R) -> Out
    end
```

Cold init and `reset()` zero dynamic modulators and `env_states`, set `lfo_phasors` to unit identity, evaluate `GRA` with skewed identity `q2` and zeroed `q3`, pre-fill any Master 4-slot cold control delay ring (`delta_D_up = 16`), and snap `current_stage_params = stage_targets` ahead of frame 0:

```text
lfo_phases_q192 = [[0; 3]; 4],  lfo_phasors = [[1.0, 0.0]; 4],  rate_delta_state = [0.0; 4],  env_states = [0.0; 4]
ctrl_sub_counter = 0,  sample_tick = 0,  current_stage_params = stage_targets,  deltas = [0.0; 32]
```

At frame 0 and every `ctrl_sub_counter == 0` (`K_ctrl = 4 * max(2, round(f_{s,vm} / 12_000.0))` giving 16 at 44.1/48 kHz), `ControlBus` v4 runs `GRA` deterministically when active (zero static MACs when idle), updating recursive slews (`prev_oct`, `current_psi`) and feeding 4-frame micro-ramps (`alpha_chunk = 4.0 / K_ctrl = 0.25`, delayed through the cold 4-slot ring in `Master` mode).

Callbacks enter 4-frame micro-chunks strictly when `(sample_tick & 3) == 0 && rem_frames >= 4 && rem_tick >= 4`, executing Quad-Major 8-subsample `CoreQuad` blocks under `CoreOversampler` (`g_edge[0..6]` and split `W_ro_head` scaled per 4-frame boundary with zero per-frame tile rewrites) for exact 0-ULP split invariance.

Per VM frame, SensoryQuad v4 feeds Log-Knee VCA (`g_vca`) and 4-frame `block_vca_gain[0..4]`, while Op-T crossbar reads (`tau_ring_cb = tau_eff - D_os >= 5.0`) combine into `(s0_L, s0_R)` for Op-N[Pre] v4 (`quantize -> ZOH`).

Next, CoreOversampler (Live 2× 15-tap / Master 4× 63/23-tap + `z^-1@2x`) feeds native Op-P v4 (H1, `g_trk` LPF, T1+) alongside `[1, 2, 2, 3]` Front SVF Pre-Bank quads (1:1 cutoff lockstep via `eval_svf_g_oct`, Box2-bypassed in Master) and Quad-Major CoreQuad blocks (`Box2` + midpoint `lin_mix` in Master; chunk `lin_mix == 1.0` fast bypass).

Downstream, `CoreOversampler` downsamples `(pre_conv, direct_s2)` back to `f_{s,vm} == f_{s,host}`, ModalConvolver v4 adds early FIR + ErSparseBank + Kautz, and Op-T v4 applies `M_fb`, `M_series`, slot 31 L/R stereo AM, `mono_out`, 48-fr crossfade, `eff_trim`, and ±1.0e9 safety clamp.

All `stage_latent_*` and `GRA` `z_stage` projections index the unrotated operator latent slice rather than `z_head` (which modulates split `W_ro_head` additive deltas), keeping buyer `SO(4)` gauge `Q_buyer` invariant with 0-ULP compatibility.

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

Lock-free sequence-locked engine hot-swap stages replacement engines in a non-real-time pending slot, polls non-blockingly on the audio thread without blocking or allocating, and moves displaced engine working sets into an 8-slot retirement array reclaimed off the audio thread. Lock-free progress telemetry reports GPU compute capabilities, 2-D planner mode, and convergence progress during training.

### 1.3 Universal Zero-FDIV State-Space & Operator Kernels

`r[arch.operators.tri-kernel]`

Every analog, digital, and acoustic circuit in the audio production domain is spanned by SONA's three single-source 32-bit portable operator families shared across CPU SIMD and GPU compute execution:

```mermaid
flowchart LR
    subgraph OpT ["Op-T v4: Per-Quad Transport, Convex M_fb, M_series & Freeze"]
        direction TB
        T1["• 64-Frame Inline Quad 0 (512 B) + Ext Rings (tau_min = 5.0)<br/>• QuadCtrlRoute (op_t_q[0..16]), ±64 Hz Ramp & 3-Phase B-Spline<br/>• Convex M_fb, Bipolar g_loop, Causal M_series, Quad AM & Shimmer<br/>• SoA Schroeder SO(4) & Unitary H_4(1) freeze_mix + Slot 31 L/R"]
    end

    subgraph OpM ["Op-P v4 & Op-M: Analytic Core Basis, SensoryQuad, TPT-SVF & Kautz"]
        direction TB
        M1["• Block-0 Matched Front SVF Pre-Bank ([1,2,2,3], FLAG_FRONT_SVF_ACTIVE, 0-ULP Pass-Through)<br/>• 3-Tap Folded TPT-SVF + Pred-Corr PHS (2-Block LR4 in Block 0->1)<br/>• SensoryQuad v4 (sense_svf_g_oct, Peak/RMS, CIC-16, Log-Knee VCA)<br/>• Native f_s,core Op-P v4: 128 B H1 + g_trk LPF + 8-Feat T1+ (Decoupled Gates)<br/>• ModalConvolver v4: FIR + 2-Basis Morph + Cold ErSparseBank + Onset Kautz"]
    end

    subgraph OpN ["Op-N v4: Quantize->ZOH, Smooth ParaLRU, AlgADAA1 & SE-Bus/GLU"]
        direction TB
        N1["• Op-N[Pre] v4: 4-FMA Hermite Q -> Wet Blend -> Q0.32 Phase-Wrap ZOH<br/>• C2 soft_rect Smooth ParaLRU (GL/Mobius Bwd <= 8.68e-6) + Stereo Link<br/>• g_pre(v^2) + AlgADAA1(4096, NR3) + SE-Bus Slot 8 + Bounded GLU<br/>• Zero-DC Equilibrium (+0.0) & Explicit u16 rect_sign_mask Watermark"]
    end

    T1 <--> M1
    M1 <--> N1
```

Each Core TPT-SVF mode (and paired `[1, 2, 2, 3]` Block-0 Matched Front SVF Pre-Bank quad, gated at 0-ULP when `FLAG_FRONT_SVF_ACTIVE` is clear and `eval_svf_g_oct` lockstep-coupled with Block-0 quads) steps via 3-tap folded evaluation with Block 0 Predictor-Corrector PHS (`k_eff[n] = k[n] + k_nl * min(v_{1,lin}[n]^2, 64.0)` using Pass A linear `v_{1,lin}[n]`, zero nonlinear damping on Front SVF) and `a_1 = rcp_nr2(1 + g^2 + g * k_eff)`, guaranteeing contraction across 44.1–384 kHz (LP, BP, HP, AllPass).

In the smooth `ParaLRU` block, each lane $i$ replaces sharp `abs`/`ReLU` hinges with $C^2$ quartic `soft_rect`, keeps selective gate `gamma_i` and `kappa_i in [0, 1]`, executes exact linear-time forward recursion + Gauss-Legendre / Möbius scan backward (`<= 8.68e-6` error across 4,096 samples), and runs in-register stereo linking in 8-thread split mode (`kappa_i * (1 - eta_i) == 0`).

Downstream Op-N v4 nonlinearities apply amplitude scaling `g_pre(v^2)`, shared `AlgADAA1(4096, NR3)` table lookup (`A_even` normalized on `[0.0, 1.0]`), C² wavefolding, SE-Bus Slot 8 pooling across Blocks 0..3, and cross-lane GLU (`adaa_even_i + glu_mix_i * (g_se_i * adaa_odd_i) * (g_se_{(i+1)%4} * adaa_odd_{(i+1)%4})`) with positive-zero DC equilibrium and explicit `u16` `rect_sign_mask` sign-flip watermarking (`s_i in {-1, +1}`).

### 1.4 Self-Similar Dual-Rate Kernel Architecture

`r[arch.operators.self-similar]`

| Universal Operator Family | Audio-Rate Execution (`f_{s,vm}` / `f_{s,core}`) | Control-Plane Execution (`f_{s,vm} / K_ctrl`, 4-Frame Micro-Ramp) | Shared SIMD / GPU Compute Mechanism |
| :--- | :--- | :--- | :--- |
| **Op-T v4 (Transport)** | 64-frame inline Quad 0 + ext rings (`tau_min = 5.0`), per-quad `M_fb` + `M_series`, bipolar `g_loop`, ±64 Hz ramp, 3-phase B-spline, quad AM, shimmer, unitary `H_4(1)` freeze | `ControlBus` v4 `op_t_q[0..16]`, `stage_targets[16..25]`, `slot 31 L/R` stereo AM, 4× `Q0.32` phasors | Branchless power-of-two ring wrap masking, 32-bit GPU-safe triangle fold, Catmull-Rom Horner FMA |
| **Op-P / Op-M (SVF, Analytic & Modal)** | `SensoryQuad` v4 (`TPT-SVF` + CIC-16 + Log-Knee VCA), `[1, 2, 2, 3]` Front SVF Pre-Bank + 3-tap folded `CoreQuad` SVF + Pred-Corr PHS (`f_{s,core}`), native `f_{s,core}` `Op-P` v4 (`H1` + `g_trk` + `T1+`), `ModalConvolver` v4 (`f_{s,vm}`) | `TPT-SVF` `g_host * exp2_clamped5` (1:1 `eval_svf_g_oct` lockstep on Front SVF), `sense_svf_g_oct[0..4]`, Kautz ZOH (`rho_vm`), Kaiser polyphase high-SR FIR, `Q0.192` LFOs, `TSYN` lock | Energy-preserving 2×2 ZDF / Pred-Corr PHS step, 4-lane / paired stereo FMA, batched 4-frame FIR shift |
| **Op-N v4 (Pre, ParaLRU & Nonlinear)** | `Op-N[Pre]` v4 `quantize -> ZOH` (`f_{s,vm}`), 2-mode `CoreOversampler` (`Live` 2× 15-tap / `Master` 4× 63/23-tap + `Box2`), smooth `C²` `soft_rect` `ParaLRU` + `SE-Bus` + `AlgADAA1(4096)` + `GLU` | ControlBus v4 GRA (2,048 B, SwiGLU + Padé-[1/1] + anchored 1.5-Entmax), `g_edge[0..6]`, split `W_ro_head`, `O(P+M)` BIBO hull | 4-FMA Hermite quantizer, GL/Möbius scan bwd, 4-FMA `HB-FIR`, `NR3` / FMA (CPU == GPU) |

### 1.5 SIMD Architecture, Lane Packing & Zero-Stall Dispatch

#### 1.5.1 SIMD Lane Packing (AVX2, ARM NEON & WebAssembly SIMD128)

`r[arch.simd.lane-packing]`

SONA organizes all 4-block Matryoshka state-space lanes (16 / 24 / 32 / 40 lanes across 4 / 6 / 8 / 10 `CoreQuad` groups), TPT-SVF quads (4+1 / 6+2 / 8+2 / 10+3 quads), inter-block tiles (5 / 13 / 24 / 37 lower-triangular 4×4 triples, max 7 outgoing/quad), `ModalConvolver` FIR/Kautz banks, 16-bit half-precision delay conversions, and `TransportQuad` banks inside 4-lane vector primitives.

These 4-lane primitives pair natively into 8-lane stereo vectors on 256-bit SIMD architectures (x86 AVX2+FMA, ARM SVE2, ARM SME), or execute as interleaved 4-lane left/right pairs on 128-bit SIMD targets (ARM NEON, WebAssembly SIMD128):

```text
SONA v4.0 4-Block Matryoshka 4-Lane SIMD Hierarchy (Compile-Time Fixed-Capacity Tier Profiles):
+--------------------+--------------------+--------------------+--------------------+
| Block 0 (4-Lane B) | Block 1 (4-Lane B) | Block 2 (4-Lane B) | Block 3 (4-Lane B) | -> Tier / Mode
+--------------------+--------------------+--------------------+--------------------+
| 1 x Vec4 (4 lanes) | 1 x Vec4 (4 lanes) | 1 x Vec4 (4 lanes) | 1 x Vec4 (4 lanes) | -> Lite  [1,1,1,1] (16 lanes @ 2x Live / 4x Master)
| 2 x Vec4 (8 lanes) | 2 x Vec4 (8 lanes) | 1 x Vec4 (4 lanes) | 1 x Vec4 (4 lanes) | -> Full  [2,2,1,1] (24 lanes @ 2x Live / 4x Master)
| 2 x Vec4 (8 lanes) | 2 x Vec4 (8 lanes) | 2 x Vec4 (8 lanes) | 2 x Vec4 (8 lanes) | -> Pro   [2,2,2,2] (32 lanes @ 2x Live / 4x Master)
| 3 x Vec4 (12 lanes)| 3 x Vec4 (12 lanes)| 2 x Vec4 (8 lanes) | 2 x Vec4 (8 lanes) | -> Ultra [3,3,2,2] (40 lanes @ 2x Live / 4x Master)
+--------------------+--------------------+--------------------+--------------------+
```

| Tier | CoreQuad Block Profile & Lanes | TPT-SVF Quads & Tiles | Oversample Factor | ModalConvolver (FIR + ErSparse + Kautz) | TransportQuads (Op-T v4) | Active-Hot L1D Working Set vs Ceiling |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Lite** (Tier 0) | `[1, 1, 1, 1]` (4 CoreQuads = 16 lanes) | 4+1 quads (4 Front SVF lanes -> q0), 5 tiles (0..5) | 2× Live / 4× Master (Core-Only HB-FIR + `AlgADAA1(4096)`) | 32 FIR/ch + 8 ErSparse (cold) + 8 Kautz (2 blks = 16 poles) | 1 quad (4 lanes, 64-frame / 512 B inline `fp16` Quad 0 + opt. ext) | 4,608 B (4,600 B active + 8 B pad, 72 CL, 14× = 63.00 KiB <= 64 KiB) |
| **Full** (Tier 1) | `[2, 2, 1, 1]` (6 CoreQuads = 24 lanes) | 6+2 quads (8 Front SVF lanes -> q0/q4), 13 tiles (0..13) | 2× Live / 4× Master (Core-Only HB-FIR + `AlgADAA1(4096)`) | 48 FIR/ch + 16 ErSparse (cold) + 12 Kautz (3 blks = 24 poles) | 2 quads (8 lanes + `M_fb`/`M_series` + 8 Schroeder; Quad 0 64-frame inline + Quad 1) | 7,040 B <= 8,192 B active-hot ceiling |
| **Pro** (Tier 2) | `[2, 2, 2, 2]` (8 CoreQuads = 32 lanes) | 8+2 quads (8 Front SVF lanes -> q0/q4), 24 tiles (0..24) | 2× Live / 4× Master (Core-Only HB-FIR + `AlgADAA1(4096)`) | 96 FIR/ch + 16 ErSparse (cold) + 24 Kautz (6 blks = 48 poles) | 3 quads (12 lanes + `M_fb`/`M_series` + shimmer + 12 Schroeder; opt. `fp16`/`f32` cold ext) | 10,304 B <= 16,384 B active-hot ceiling |
| **Ultra** (Tier 3) | `[3, 3, 2, 2]` (10 CoreQuads = 40 lanes) | 10+3 quads (12 Front SVF lanes -> q0/q4/q8), 37 tiles (0..37, max 7 out/quad) | 2× Live / 4× Master (63/23-tap + `Box2`, 37/31/0 PDC) | 128 FIR/ch + 16 ErSparse (cold) + 32 Kautz (8 blks = 64 poles) | 4 quads (16 lanes + 16 partitioned Schroeder stages across Quads 0..3 up to 4,096 samples at <= 192 kHz, `abs(a_diff) <= 0.75`, unitary freeze) | 13,568 B <= 32,768 B active-hot ceiling |

**Exact Matryoshka Block/Group Indexing & 37-Tile Lower-Triangular Edge Topology (`MAX_OUTGOING_PER_QUAD = 7`):**

```text
Group -> (Block, Local Slot) Mapping (10 Groups total = 40 lanes, Quad-Major [0, 4, 8, 1, 5, 9, 2, 6, 3, 7]):
  Groups 0..4 (Lite  [1,1,1,1]): (0, 0), (1, 0), (2, 0), (3, 0)
  Groups 4..6 (Full  [2,2,1,1]): (0, 1), (1, 1)
  Groups 6..8 (Pro   [2,2,2,2]): (2, 1), (3, 1)
  Groups 8..10 (Ultra[3,3,2,2]): (0, 2), (1, 2)

Block -> Active Group Indices:
  Block 0 (3 groups = 12 lanes): [0, 4, 8]
  Block 1 (3 groups = 12 lanes): [1, 5, 9]
  Block 2 (2 groups =  8 lanes): [2, 6]
  Block 3 (2 groups =  8 lanes): [3, 7]

All 37 Lower-Triangular (src_group, dst_group) Tiles Ordered Strictly by Tier Introduction:
  0..5   (Lite,  +5): (0,1), (1,2), (2,3), (0,2), (1,3)
  5..13  (Full,  +8): (0,3), (0,5), (4,1), (4,5), (4,2), (4,3), (5,2), (5,3)
  13..24 (Pro,  +11): (0,6), (4,6), (0,7), (4,7), (1,6), (5,6), (1,7), (5,7), (2,7), (6,3), (6,7)
  24..37 (Ultra,+13): (0,9), (4,9), (8,1), (8,5), (8,9), (8,2), (8,6), (8,3), (8,7), (9,2), (9,6), (9,3), (9,7)
```

Arena 1 through Arena 3 each carry a 256-byte full-replacement crossbar coupling block (`op_p_to_core`, `phasor_to_core`, `opt_to_lr`, and `phasor_stereo_phase`), enabling per-tier crossbar conditioning while Lite fixes `phasor_stereo_phase` at 0.0.

Across all four tiers, ModalConvolver uses 32 / 48 / 96 / 128 lag-ordered early FIR taps per channel; base, prefix, and delta FIR/Kautz poles remain binary32 on wire whereas Full..Ultra PrefixOverride intermediate FIR bands (taps 16..32, 32..48, 48..96) and Kautz `b_gamma` / `c` override bands pack as IEEE-754 binary16.

#### 1.5.2 Portable SIMD Abstraction & Shared Kernel Layering

`r[arch.simd.two-level-traits]`

Portable single-precision mathematical primitives are cleanly separated from graph orchestration so both CPU SIMD execution targets and compiled GPU compute shaders execute identical operator equations:

| Layer | Responsibility & Shared Capabilities |
| :--- | :--- |
| **Vector & Constants Layer** | 4-lane vector arithmetic, paired 8-lane stereo operations, compile-time derived filter/table constants, software IEEE-754 half-precision codecs, and fixed-point Ozaki slice helpers |
| **Operator Kernel Layer** | `SensoryQuad` v4 sensing, 2×2 ZDF TPT-SVF step/compose + Pred-Corr PHS, Selective-Duhem 1-D `ParaLRU` (`C² soft_rect`), `AlgADAA1(4096)` (plus 1× `PolyADAA1` refs), wavefolder, `SE-Bus`, bounded `GLU`, `ErSparseBank` + Kautz modal banks, `Op-T` v4 readers, native `f_{s,core}` `H1` Hilbert lattice, and 8-feature `T1+` rotor |
| **Backend Primitives** | Target-neutral vector abstractions, fused 4×4 matrix-vector multiply-add, branchless Newton-Raphson reciprocals, CRC32C checksumming, and subnormal flushing |

Above the mathematical primitives, the runtime graph engine composes execution-ordered cache-locked state slabs, executing register-hoisted stereo sub-blocks while enforcing a strict acyclic layered dependency hierarchy (from outer host runtime through execution topology, operator evaluation, vector algebra, and portable 32-bit primitives; see [ADR-0019](../../adr/0019-simd-kernel-architecture-and-realtime-execution-optimizations.md), [ADR-0022](../../adr/0022-sona-state-space-operator-and-webgpu-architecture.md)).

#### 1.5.3 Single-Library Per-Architecture Runtime SIMD Dispatch & 0.000000 ULP Parity

`r[arch.simd.single-library-dispatch]`

Each target architecture compiles all supported ISA backends into a single distributable binary (`aarch64` NEON/SVE2/SME, x86 SSE2/SSE4.2/AVX2+FMA, WebAssembly SIMD128, and portable scalar fallback) using lock-free cached startup capability probing ([ADR-0019](../../adr/0019-simd-kernel-architecture-and-realtime-execution-optimizations.md)).

Both 8-lane stereo vectors and interleaved 4-lane pairs execute identical fixed vector-pair reduction trees and `.fms` vector Newton-Raphson inverse square roots (`rsqrt_pos_nr2`, `rsqrt_pos_nr3`), while standalone `rsqrt_nr2_pair_f32` uses unfused `FP_CONTRACT OFF` steps.

This guarantees 0.000000 ULP bit parity across same-FMA-class CPU backends (and across all CPU backends on explicitly unfused `FP_CONTRACT OFF` paths), `<= 1.5` ULP/step between hardware-FMA and non-FMA CPU or GPU targets on `.fma` chains, `<= 1e-4 * max(1.0, peak)` on 256-wide linear scans, and 0-ULP on 32-bit Ozaki slice reductions.

#### 1.5.4 Division-Free & Math-Library-Free Real-Time Lowering Rules

`r[arch.simd.zero-stall-lowering]`

Real-time 48 kHz and 3 kHz paths execute zero hardware divisions, square roots, external math-library calls, or unbounded loops per `REQ-6.2`, `REQ-6.3`, and [ADR-0019](../../adr/0019-simd-kernel-architecture-and-realtime-execution-optimizations.md):

| Real-Time Operation | Division-Free & External-Math-Free Mechanism |
| :--- | :--- |
| **Prohibited Machine Lowering** | Zero `FDIV`, `FSQRT`, `IDIV`, `UDIV`, `SDIV`, and external math-library transcendental or remainder calls. |
| **Phase & Ring Wrapping** | Angle reductions via branchless periodic folding; power-of-two extended delay lines wrap via bitmask or single-step branchless wrap. |
| **Reciprocals & Prewarping** | Clamped `AlgADAA1(4096)` evaluates `NR3` reciprocals and inverse square roots (while 1× `PolyADAA1` reference rail crossings use batched `NR2`); bilinear `tan(pi * f_c / f_{s,core})` or ZOH `tan(rho_core * atan(g_ref))` prewarping stays strictly on the cold boundary, while 3 kHz and 4-frame updates scale `g_host` via `exp2_clamped5(g_oct_lane)`. |

### 1.6 Differentiability and Gradient Dynamics

`r[arch.operators.differentiability]`

| Operator | Forward & Backward Parallel / Analytical Formulation |
| :--- | :--- |
| **1. Op-T v4 (Continuous Delay & Crossbar)** | Horner Catmull-Rom derivative `∂d(τ)/∂μ = 3 c_3' μ² + 2 c_2' μ + c_1'` with coarse-to-fine Gaussian envelope surrogate gradient and fractional delay/LFO polish. |
| **2. TPT-SVF (Front Pre-Bank, Block 0 PHS & Blocks 1..3 Scan)** | Pre-Wave-0 `[1, 2, 2, 3]` Front SVF Pre-Bank (`BLOCK_IDX_DIRECT_LINEAR` over `blocks[0]` = 1/2/2/3, +0 B SRAM) + Block 0 1-step Predictor-Corrector Passive PHS (`k_eff[n] = k + k_nl * min(v_{1,lin}[n]², 64.0)`, `‖M_n‖₂ <= 1`, `O(log₂ N)` 256-thread GPU parallel) plus Blocks 1..3 constant-M register-squaring stereo scan (`4,096 B <= 6,144 B` SRAM) and `pass0` binary-tree reductions (`<= 15.0 KiB` fused workgroup SRAM). |
| **3. ParaLRU (8-Thread Split Fwd + GL/Möbius Adjoint)** | Decoupled Selective-Duhem 1-D `C²` quartic `soft_rect` recurrence with `J_i[n] ∈ [(1 - rho_i[n]) alpha_rel,i, alpha_rel,i] ⊂ [0, 1)` evaluated via 8-thread `L/R × 4-lane` split (`O(log₂ N)` fast-path whenever `kappa*(1 - eta) == 0`) + 2-level `O(log₂ N)` cross-tile linear reverse-adjoint scan inside `<= 15.0 KiB` SRAM (zero BPTT truncation). |
| **4. Op-N (AlgADAA1, SE-Bus, GLU & Op-N[Pre] v4)** | Cancellation-free Gauss-Legendre / Möbius backward of clamped `AlgADAA1(4096, NR3)` (`<= 8.68e-6` error across `[-4096, 4096]²`) + `g_pre(v²)` + `SE-Bus` (`Slot 8` pullback, +0 B SRAM) + bounded `GLU` plus `Op-N[Pre]` v4 (`4-FMA C¹ Hermite staircase quantizer -> decoupled hard-capable Q0.32 phase-wrap ZOH`, 1-D affine scan, zero STE; [Op-N §2.3](../dsp/op_n_paralru_and_polyadaa.md#23-family-5-precomputed-reciprocal-zoh-sample-rate-reducer--bitcrusher)). |

$$(a_{\text{second}}, \tilde{b}_{\text{second}}) \circ (a_{\text{first}}, \tilde{b}_{\text{first}}) = (a_{\text{second}} a_{\text{first}}, a_{\text{second}} \tilde{b}_{\text{first}} + \tilde{b}_{\text{second}}), \qquad J_i[n] \in \big[(1 - \rho_i[n])\alpha_{\text{rel},i},\ \alpha_{\text{rel},i}\big] \subset [0, 1)$$

---

## 2. 4-Tier Slimmable SIMD Hierarchy (Lite / Full / Pro / Ultra)

### 2.1 Lower-Block-Triangular Arena Hierarchy

`r[arch.tiers.arena-hierarchy]`

Weights use a four-tier causally nested lower-block-triangular delta layout across Arena 0..3, stored in fixed-capacity 64-byte-aligned binary arenas.

All four tiers use fixed compile-time capacities tuned to stay inside the 64 KiB ARM Cortex-A76 L1D cache budget (`REQ-5.1`, `REQ-5.2`).

Arena 0 (4,608 B / 72 CL hot prefix, self-contained 2,048 B GRA arena, and compact `fp16` `W_ro,0`) carries Lite base weights calibrated at 2× Live HB-FIR CoreOversampler (with Master 4× `Box2` parity), Front 0 SVF pre-bank (+48 B wire + 16 B pad), SensoryQuad v4, native `f_{s,core}` Op-P v4, `Op-N[Pre]` v4, 32 FIR + cold 80 B `ErSparseBank` + 8 Kautz pairs, and Quad 0 Op-T v4, saving 6,336 B across redundant v3 slabs plus 24 B from retired drift scalars.

Stripping a container to Lite reads Arena 0 directly without touching Arena 1..3 (`REQ-5.6`), while ControlBus v4 drives 4-frame micro-ramped `stage_targets[0..32]`, `g_edge[0..6]`, `op_t_q[0..16]`, `z_stage`, `z_head`, and `slot 31 L/R`, keeping buyer SO(4) gauge invariance on `z_head`.

Arena 1..3 hold incremental deltas for Full, Pro, and Ultra, with analytical continuous-time ZOH across 44.1–384 kHz host rates (`REQ-8.5`) and Kaiser polyphase high-SR FIR scoped up to 192 kHz. All 48 kHz operator dimensions remain compile-time fixed; only cold `Op-T` extended rings (`REQ-6.3`, allocated strictly at 1× host rate) and declared 3 kHz control count $P$ (zero static MACs when idle per `REQ-6.1`) vary per capture.

| Parameter | Lite (Arena 0) | Full (Arena 0..1) | Pro (Arena 0..2) | Ultra (Arena 0..3) |
| :--- | :---: | :---: | :---: | :---: |
| **Active Hot Working Set vs L1D Ceiling** | 4,608 B (4,600 B active + 8 B pad, 72 CL, 14× = 63.00 KiB <= 64 KiB) | 7,040 B <= 8,192 B ceiling | 10,304 B <= 16,384 B ceiling | 13,568 B <= 32,768 B ceiling |
| **4-Block Matryoshka Core + Front SVF** | `[1, 1, 1, 1]` + 1 Front SVF (4+1 quads, 5 tiles) @ 2× Live / 4× Master | `[2, 2, 1, 1]` + 2 Front SVF (6+2 quads, 13 tiles) @ 2× Live / 4× Master | `[2, 2, 2, 2]` + 2 Front SVF (8+2 quads, 24 tiles) @ 2× Live / 4× Master | `[3, 3, 2, 2]` + 3 Front SVF (10+3 quads, 37 tiles) @ 2× Live / 4× Master |
| **`ModalConvolver` v4 (FIR + `ErSparse` + Kautz)** | 32 FIR + 8 ErSparse (cold) + 8 Kautz pairs | 48 FIR + 16 ErSparse (cold) + 12 Kautz pairs | 96 FIR + 16 ErSparse (cold) + 24 Kautz pairs | 128 FIR + 16 ErSparse (cold) + 32 Kautz pairs |
| **`Op-T` v4 (`TransportQuad`) & Diffusion** | 1 quad (64-frame / 512 B inline Quad 0 + opt. ext) | 2 quads + `M_fb`/`M_series` + 8 Schroeder | 3 quads + `M_fb`/`M_series` + shimmer + 12 Schroeder | 4 quads + `M_fb`/`M_series` + 16 Schroeder (<= 192 kHz) + unitary freeze |
| **Control Bus Architecture (`GRA`)** | Deterministic 2,048 B `GRA` (`24-D -> [32, 8, 8, 6, 16]`, 12-ch `[q_lfo(8), q_env(4)]`) | Unified `GRA` + Tier Deltas | Unified `GRA` + Tier Deltas | Unified `GRA` + Tier Deltas (+24 B reclaimed, `W_ro` `fp16` `REQ-8.5`) |

### 2.2 Hardware & DSP Benchmark Summary

`r[arch.tiers.hardware-budget]`

Reference embedded serial pedalboard budgets target one ARM Cortex-A76 core (Rockchip RK3582 @ 2.4 GHz, 20,833.33 ns/sample raw period at 48 kHz, or 16,667 ns/sample usable budget under the 80% real-time scheduling cap including LV2 dispatch and multi-instance cache spill), executing all topological blocks unconditionally on every stereo frame per [system goals and requirements §7](../../requirements/system_goals_and_requirements.md#7-goal-6--real-time-commodity-hardware-budget--execution-constraints).

On Rockchip RK3582 (2× Cortex-A76 @ 2.4 GHz with 64 KB L1D / 512 KB L2 per core), per-instance frame latency $t_{\text{A76+LV2}}(t, B)$, core utilization $u_{\text{core}}(t, B)$, and safe serial instance count $N_{\text{safe}}(t, B)$ for block size $B \in [64, 128]$ obey:

$$t_{\text{A76+LV2}}(t, B) = \kappa_{\text{cache}} \left(\alpha_{\text{uarch}}(t) \cdot t_{\text{bench}}(t) + \frac{T_{\text{LV2-block}}}{B}\right), \qquad u_{\text{core}}(t, B) = \frac{t_{\text{A76+LV2}}(t, B)}{T_{\text{sample}}}, \qquad N_{\text{safe}}(t, B) = \left\lfloor \frac{\eta_{\text{RT}}}{u_{\text{core}}(t, B)} \right\rfloor$$

| Tier Profile | Target 1× A76 Budget (85–90% Utilization) | Active Hot Working Set vs 64 KiB L1D | Normative Serial Core Budget (1× A76 @ 80% RT Cap) | Safe Serial (2× A76 Cores) | Real-Time Instruction Invariant |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Lite** (`[1,1,1,1]` + 1 Front SVF @ 2× HB-FIR, 4+1 quads, 5 tiles, 32 FIR, cold 8 ErSparse, 8 Kautz, 1 quad) | <= 1,000 ns/sample | 14 × 4,608 B = 64,512 B (63.00 KiB <= 64 KiB) | **>= 14×** (<= 1,190 ns/sample) | **>= 28×** | Zero FDIV, FSQRT, IDIV/UDIV/SDIV, math-lib, allocs, locks, or syscalls (`REQ-6.2`, `REQ-6.3`) |
| **Full** (`[2,2,1,1]` + 2 Front SVF @ 2×/4× HB-FIR, 6+2 quads, 13 tiles, 48 FIR, cold 16 ErSparse, 12 Kautz, 2 quads) | <= 1,800 ns/sample | 7,040 B <= 8,192 B active-hot ceiling | **>= 8×** (<= 2,083 ns/sample) | **>= 16×** | Core-Only `Live` 2× 15-tap HB-FIR (0.000° dispersion) & `Master` 4× (-74.8 dB alias floor) inside Studio budget |
| **Pro** (`[2,2,2,2]` + 2 Front SVF @ 2×/4× HB-FIR, 8+2 quads, 24 tiles, 96 FIR, cold 16 ErSparse, 24 Kautz, 3 quads) | <= 3,600 ns/sample | 10,304 B <= 16,384 B active-hot ceiling | **>= 4×** (<= 4,166 ns/sample) | **>= 8×** | Mastering reference capacity (`ErSparseBank` + 48 Kautz poles + 12 delay lines + shimmer) |
| **Ultra** (`[3,3,2,2]` + 3 Front SVF @ 2×/4× HB-FIR, 10+3 quads, 37 tiles, 128 FIR, cold 16 ErSparse, 32 Kautz, 4 quads) | <= 7,200 ns/sample | 13,568 B <= 32,768 B active-hot ceiling | **>= 2×** (<= 8,333 ns/sample) + Master | **>= 4×** | Dual-rig workstation max + `Master` 4× (63/23-tap + `Box2`) + 16 Schroeder stages (`<= 192 kHz`) + unitary freeze |

For prior-art LV2 instance comparisons against grey-box Multi-FX, NAM A2, GuitarML Proteus, and NAM ParametricOD, see [ADR-0022](../../adr/0022-sona-state-space-operator-and-webgpu-architecture.md) and [ADR-0024](../../adr/0024-sona-v4-kernel-hb-fir-perimeter-and-control-bus-gra.md).

#### 2.2.1 Compile-Time Fixed Tier Locking & Fixed-Shape Quality Maximization

`r[arch.tiers.maximize-quality-within-budget]`

Compiled inference runtimes eliminate register spills and hot-loop bottlenecks via Quad-Major 8-subsample execution over 4-frame causal micro-chunks, paired stereo vector dispatch, `AlgADAA1(4096)` + 3-step NR3 reciprocals, and contiguous cache-locked working-set packing.

Satisfying `REQ-5.1` and `REQ-6.1` while verified via timing percentiles and machine disassembly audits, compile-time tier dimensions target 85–90% of each tier's Cortex-A76 WCET budget (<= 1,000 / 1,800 / 3,600 / 7,200 ns/sample vs. 1,190 / 2,083 / 4,166 / 8,333 ns/sample ceilings, reserving 10–15% for P99.9 margin) inside the 64 KiB L1D limit.

Operator shapes stay compile-time fixed across all captured models with zero dynamic loop counters or runtime operator scaling. Fixing shapes preserves full compiler loop unrolling and SIMD register pinning, keeps 14× serial Lite instances inside 63.00 KiB L1D, locks tier offsets, and keeps GPU compute workgroups branch-free.

Solver capacity (`<= 15.0 KiB` SRAM `pass0` binary-tree fusion, GL/Möbius `ParaLRU` scans, 32-bit Ozaki reductions, offline 8M–16M non-causal Perceiver IO teacher workers using 1–2 GiB WebGPU or 512 MiB WASM CPU fallback per `REQ-4.3`, and Kautz/Op-T polish) invests solely into quality (`|ΔUATT| < 0.01 dB/epoch`), never stopping at §4 floors (`ref[qual.tiers.floors-not-stopping-criteria]`).

### 2.3 State RAM Audit: Lite Budget

`r[arch.tiers.state-ram]`

The Quad-Major hot working-set slab packs hot weights and recursive states contiguously in strict execution order (`0..ActiveHot`, 64-byte-aligned, zero transient heap scratch and zero `cold.hoisted_core`) strictly ahead of cold `GRA` control tables and extended `Op-T` delay rings:

```text
+---------------------------------------------------------------------------------------------------+
| Execution-Ordered 64 B-Aligned Working Set ([0..ActiveHot) + Cold Tail)                           |
+---------------------------------------------------------------------------------------------------+
| HOT REGION [0..ActiveHot) — Zero cold.hoisted_core, Strictly Cache-Aligned:                        |
|   1. Hot Scalars (92 B) + Sensory (64 B) + Op-P/N[Pre]/Crossbar (492 B) + Live HB-FIR (232 B)     |
|   2. Lite Core: Front 0 SVF (112 B) + PHS (64 B) + CoreQuads (512 B State + 704 B Params)         |
|   3. RO (384 B) + 5 Tiles (480 B) + FIR (384 B) + Kautz (352 B) + Op-T Q0 (728 B) + Pad (8 B)     |
|   --- End of Lite 2x Prefix: 4,608 B (4,600 B active + 8 B pad, 72 CL, 14x = 63.00 KiB <= 64 KiB)-|
|   4. Higher-Tier Hot Extensions (7,040 / 10,304 / 13,568 B cum. <= 8,192 / 16,384 / 32,768 B):     |
|      - Full Delta:  Front 1 SVF (112 B), CoreQuads[4..6], tiles[5..13], FIR[32..48], Kautz 12, Q1 |
|      - Pro Delta:   CoreQuads[6..8], tiles[13..24], FIR[48..96], Kautz 24, Quad 2                  |
|      - Ultra Delta: Front 2 SVF (112 B), CoreQuads[8..10], tiles[24..37], FIR[96..128], Kautz 32, Q3|
+---------------------------------------------------------------------------------------------------+
| COLD TAIL [ActiveHot..) — Zero L1D Footprint on Hot 48 kHz Audio Loops:                             |
|   - ErSparse[8] (80 B Lite) + ErSparse[8] (80 B Full) beside conv_ring (1,024-sample FIR ring)    |
|   - Master Cold Oversampler (63/23-Tap HB-FIR ~1.8 KiB) + 4-Slot Microchunk Ctrl Delay Ring (~1.2 KiB)|
|   - Deterministic ControlBus v4 GRA (2,048 B Arena, +24 B Reclaimed) + Descriptors[P] + TSYN       |
|   - Per-Quad Partitioned Schroeder Banks (16 stages <= 192 kHz) & Kaiser High-SR FIR (<= 192 kHz)   |
|   - Cold fp16 LinearReadout Base W_ro,0 (REQ-8.5) & Lock-Free Epoch-Retired Ping-Pong Swap         |
|   - Cold Op-T Extended Ring (1x f_host RAM, 0 B dry .. multi-second power-of-two DRAM, a in {2, 4})|
+---------------------------------------------------------------------------------------------------+
```

| Lite 2× True-Hot State Component | Byte Allocation | Architectural Role |
| :--- | :---: | :--- |
| **Hot Header & Base Scalars** (16 B readout gains, 24 B carrier basis, 12 B HP/LP, 4 B tick, 16 B sensory VCA, 12 B edge gains, 8 B dry mix/masks/tier/flags) | 92 B | Eliminates per-frame cold scalar spills across crossbar and VCA controls |
| **Block-0 Front SVF Pre-Bank** (64 B stereo state + 16 B cutoff gain + 8 B damping + 24 B 3-tap folded weights) | 112 B | Paired Front 0 pre-filter upstream of Block-0 Quad 0 (funded by moving 80 B sparse ER bank to cold tail + reclaiming 40 B tail padding) |
| **Block-0 PHS Stereo State** (2 × 32 B stereo integrator vectors) | 64 B | Predictor-corrector stereo state for nonlinear Block-0 PHS damping |
| **Core Quad States** (4 × 128 B stereo lane vectors) | 512 B | Active-hot SVF integrators, `ParaLRU` state, and `AlgADAA1` previous samples |
| **Core Quad Parameters** (4 × 176 B cutoff/pole vectors and binary16 core weights) | 704 B | Hoisted 3-tap SVF, PHS damping, `ParaLRU`, `g_pre`, linear bypass mask, SE-Bus, GLU |
| **Linear Readout Slices** (4 × 96 B, incl. split readout head) | 384 B | Compact readout slice + odd/even/LRU Tardos floor deltas (`REQ-8.5`) |
| **Inter-Block Tiles** (5 × 96 B causal Lite 4×4 coupling matrices) | 480 B | 5 causal Lite tiles decoded once per 8 subsamples with 6 scalar edge gates |
| **Sensory Quad Hot State** (4-lane `TPT-SVF` + `ParaLRU` + CIC-16 recursive state) | 64 B | Hot sensing state only; sensing parameters reside in cold storage |
| **Op-P, Op-N[Pre] & Crossbar** (248 B H1 + 56 B T1+ + 24 B T1 DC + 32 B Q0.32 phasors + 36 B Op-N[Pre] + 96 B Crossbar) | 492 B | Native `f_{s,core}` Op-P v4, Op-N[Pre] v4, and decoupled crossbar coupling |
| **Early FIR Slice** (128 B L/R binary16 weights + 256 B L/R 32-tap history) | 384 B | Contiguous Lite early FIR slice; 80 B sparse ER bank reads from cold ring tail |
| **Shared-Pole Kautz Banks** (2 × 176 B stereo banks) | 352 B | 2 shared-pole stereo Kautz banks (8 pairs, per-bank onset delay and cross-feed) |
| **Op-T Quad 0 & Inline Ring** (216 B Quad 0 hot state + 512 B 64-frame binary16 inline ring) | 728 B | 512 B 64-frame binary16 ring + Quad 0 hot routing/limiter/B-spline/AM registers |
| **Live 2× HB-FIR Oversampler** (56 B 15-tap stereo upsampler + 176 B 2-path downsampler history) | 232 B | Linear-phase 15-tap stereo upsample and `(pre_conv, direct_s2)` downsample histories |
| **Tail Alignment Pad** (8 B explicit tail padding) | 8 B | Aligns 4,600 B active prefix to 64 B cache-line boundary ahead of Full delta |
| **Total Lite 2× Active-Hot Working Set** | **4,608 B** | **72 CL, 14× serial = 64,512 B = 63.00 KiB <= 64 KiB L1D** |

Within the hot layout, ModalConvolver v4 stores one contiguous FIR history ring (no double-mirroring), updating FIR taps, 2-basis `fp16` morphing, cold `ErSparseBank` (8/16 MIMO taps reading from the cold `conv_ring` tail), and per-bank `onset_delay_samp[4]` via batched 4-frame shifts while keeping all active operators cache-locked inside 4,608 B at Lite (63.00 KiB for 14× serial instances).

### 2.4 Computational Efficiency & Verification

`r[arch.tiers.efficiency]`

Every active SONA tier executes all topological operators unconditionally on every 4-frame causal micro-chunk (`4 * M_core` subsamples under `CoreOversampler`: 8 in Live 2×, 16 in Master 4×) with zero operator-bypass flags, zero dynamic resizing, and zero heap allocations or locks.

Hot loops execute via 8-lane stereo or interleaved 4-lane vector math, Quad-Major 8-subsample register pinning, clamped `AlgADAA1(4096)` with 3-step `NR3` reciprocals and inverse square roots, and zero-spill cache-locked working sets. Mono (`1 → 1`, `2 → 1`) topologies emit the phase-coherent Mid readout while advancing dual-channel histories, and all inline and cold extended delay memory is admitted against the host memory ceiling before activation.

---

## 3. Canonical Signal Flow & Crossbar Topology Overview

### 3.1 Detailed Signal Flow & Operator Boundaries

`r[arch.topology.signal-flow]`

SONA separates multi-port physical studio routing (8-Port Patchbay and post-VM M/S width in the outer host shell) from its pure 2-in / 2-out DSP virtual machine executing a Top-of-Frame Causal Operator Crossbar (SensoryQuad, input-only Op-P, smooth Op-N[Pre], 4× Q0.32 phasors, Op-T reads) feeding CoreQuads, `ModalConvolver` (`modal_convolver`), half-precision `LinearReadout` (`ro_pole_48k`), and symmetric coercive Op-T Transport (`transport`, `||G_loop|| < 1`):

```mermaid
flowchart TD
    subgraph ControlBusGroup ["ControlBus v4 GRA (2,048 B Arena, K_ctrl = 16 @ 44.1/48k)"]
        CtrlSrc["z_ctl(4) + q1(4) + q2(8) + q3(4) + c_user(4) -> 24-D Input"] --> OpN["GRA: SwiGLU + Pade-[1/1] + Anchored 1.5-Entmax<br/>+ O(P+M) Convex-Hull BIBO + Inertia + TSYN"]
        OpN --> CtrlDispatch["4-Frame Micro-Ramp Outputs (alpha_chunk = 0.25)<br/>stage_targets(32), z_stage(8), z_head(8), g_edge(6), op_t_q(16), Slot 31 L/R"]
    end

    In0["Port In 0: Inst In L"] & In1["Port In 1: Inst In R"] --> PreRouter["Host-Shell Patchbay: Send & Normaling<br/>(Outside Pure 2x2 VM; Chained Instances)"]
    In2["Port In 2: FX Return L"] & In3["Port In 3: FX Return R / Aux Key"] --> DownRouter["Host-Shell Patchbay: Return & Align<br/>(Parallel Alignment & 4CM/WDW Routing)"]
    PreRouter --> Out0["Port Out 0: Send L"]
    PreRouter -->|"Modes with second send"| Out1["Port Out 1: Send R / WDW dry"]
    DryTap["WDW Dry Selector (PreSpatialCore / DirectDry)"] -->|"WDW"| Out1

    PreRouter & DownRouter -->|"2x2 Stereo L/R"| Sense["SensoryQuad v4 (Modulated TPT-SVF + Peak/RMS + CIC-16)<br/>• Unified Log-Knee VCA g_vca & block_vca_gain[0..4]"]
    Sense -.-> OpN
    Sense -->|"g_vca * (x_L, x_R)"| Crossbar["Top-of-Frame Crossbar & 2-Mode CoreOversampler<br/>• Op-N[Pre] v4 quantize->ZOH -> CoreOversampler Up (Live 15-tap / Master 63/23-tap)<br/>• Native Op-P v4 (128B H1 + g_trk + T1+) & Op-T Reads (tau_eff - D_os >= 5.0)"]

    Crossbar --> SonaCore["Front SVF Pre-Bank ([1,2,2,3] -> q0/q4/q8) + Quad-Major Core (5/13/24/37 Tiles), Box2 (Master) & lin_mix==1.0 Bypass<br/>3-Tap SVF / Pred-Corr PHS -> Smooth ParaLRU -> AlgADAA1 + SE-Bus + GLU + Split W_ro_head -> Down"]
    SonaCore -->|"pre_conv"| Conv["ModalConvolver v4<br/>32..128 FIR (<= 192k) + 2-Basis Morph + Cold ErSparse (8/16) + Onset Kautz"]
    SonaCore -->|"direct_s2"| LoopFB["Op-T v4 (transport, ||G_loop|| < 1)<br/>• 64-fr Inline Quad 0, Convex M_fb, Bipolar g_loop, Causal M_series<br/>• ±64 Hz Ramp, Quad AM, Shimmer, Unitary Freeze & Slot 31 L/R"]
    Conv -->|"conv_out"| LoopFB
    LoopFB -. "z^-tau (Self-FB tau_min = 5.0)" .-> Crossbar
    LoopFB --> MixOut["Trim, Crossfade & 1e9 Safety -> Host Patchbay M/S Width & Port Out 2/3"]

    CtrlDispatch --> Sense & Crossbar & SonaCore & Conv & LoopFB
```

### 3.2 Pure Stereo VM Boundary, SensoryQuad & Host-Shell 8-Port Patchbay

`r[arch.topology.io-router]`

The DSP virtual machine operates across a clean 2-in / 2-out stereo boundary supporting 1 → 1, 2 → 1, 1 → 2, and 2 → 2 channel topologies (REQ-7.4), using voltage-normalized Mid/Side, where `x_mid = 0.5 * (L + R)` and `x_side = 0.5 * (L - R)`, for unity-gain stereo reconstruction. At input, SensoryQuad v4 runs modulated TPT-SVF (`sense_svf_g_oct`), Peak/RMS + ParaLRU + CIC-16 `q3`, Log-Knee VCA `g_vca`, and 4-frame `block_vca_gain[0..4]` with 0° stereo shift and zero fixed crossovers.

Multi-port studio topologies sit cleanly in the outer host engine shell via the 8-Port Patchbay (`4CM`/`7CM`/`WDW`, 1× host-rate parallel latency alignment tracking reported VM latency $D_{\mathrm{os}}$, zero $\mathbf{S}_{\text{ret}\to\text{send}}$ return-to-send isolation, and post-VM M/S width), composing split-point rigs by chaining separate pure 2×2 VM instances:

- **Port In 0..1:** Instrument In Left / Right.
- **Port In 2..3:** FX Loop Return Left / Right (or Aux Key).
- **Port Out 0:** FX Loop Send Left or optional mono WDW send.
- **Port Out 1:** FX Loop Send Right, or center dry in WDW.
- **Port Out 2..3:** Main Out Left / Right; wet-only L/R in WDW ([router_and_crossbar_topology.md](../dsp/router_and_crossbar_topology.md), `ref[dsp.router.ports]`).

In WDW mode (pre-spatial core or direct dry), Port Out 1 carries the center dry tap while Ports Out 2/3 carry the stereo wet output and Port Out 0 provides an optional mono send.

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
| **2. In-Place Weight & State Transfer** | Update `CoreQuad`, tile, `LinearReadout`, and `TransportQuad` parameters in-place with zero heap allocations, preserve phase/recursive/control/tempo and `CoreOversampler` delay history seamlessly (zero `warm_seed` transients), zero-fill newly unlocked FIR/modal slots, and snap Kautz `prev_oct`. Render mode toggles (`Live` ↔ `Master`) execute in-place without heap allocation by remapping only `CoreQuad` ZOH and `Op-P` `H1` poles. |
| **3. Active Tail & Lock Preservation** | Keep retained `TransportQuad`, modal, control, continuous `freeze_mix` (`slot 16`), and host write-lock (`bit 2`) state intact across admitted transitions with zero silent buffer wipes. |
| **4. 48-Frame Frozen-`prev` Linear Crossfade** | Latch `xfade_rem = 48` on transition and freeze the last rendered output `prev` across all 48 frames (`a = f32(xfade_rem) * (1.0 / 48.0)` in unfused `binary32`), guaranteeing 0-ULP split invariance across arbitrary host block sizes. |

### 3.4 Spillover Trails State Machine

`r[arch.topology.spillover-trails]`

When bypassing an active rig with trails enabled, active Op-T feedback and diffuser delay lines continue ringing out their tail while fresh input injection into the feedback loop is muted:

```mermaid
stateDiagram-v2
    [*] --> Active: Engine Initialized (bypass inactive)
    Active --> HardBypass: Bypass Requested (trails disabled)
    Active --> SpilloverTrails: Bypass Requested (trails enabled, active Op-T feedback)
    Active --> HardBypass: Bypass Requested (trails enabled, no active Op-T feedback)

    SpilloverTrails --> Active: Bypass Cleared
    HardBypass --> Active: Bypass Cleared

    state Active {
        [*] --> FullDSP: Process Crossbar, CoreQuads, ModalConvolver & Transport
    }
    state SpilloverTrails {
        [*] --> RingingOut: Dry Input Passthrough + Mute Loop Injection + Decay Op-T Transport State
    }
    state HardBypass {
        [*] --> PassThrough: Zero-Copy Input -> Output (0 DSP MACs)
    }
```

### 3.5 Core-Only Multirate Offline Rendering (Live and Master)

`r[arch.bounce.oversampling]`

When a host renders live or bounces offline (`REQ-5.5`), the VM perimeter (SensoryQuad, Op-N[Pre], ModalConvolver, Op-T, `ControlBus` GRA, and host-shell alignment) remains unconditionally at $f_{s,\mathrm{vm}} = f_{s,\mathrm{host}}$. Only Op-P v4 and the 4-block `CoreQuad` stack switch between Live and Master modes via `CoreOversampler` with $M_{\mathrm{core}} = \min(M_{\mathrm{target}}, \lfloor 384{,}000.0 / f_{s,\mathrm{host}} \rfloor)$ and $f_{s,\mathrm{core}} = M_{\mathrm{core}} \cdot f_{s,\mathrm{vm}}$, while offline bounce promotes to $t_{\text{bounce}} = \min(t_{\text{avail}}, t_{\text{max-sup}})$.

| Render Mode | Core Factor & Rate (44.1..384 kHz) | Symmetric `HB-FIR` Cascade | Exact Integer `PDC` (`D_os`) | Residence, Cold State & Fidelity |
| :--- | :--- | :--- | :---: | :--- |
| **Live** | 2× (44.1..192 kHz), 1× bypass (352.8–384 kHz) | 15-tap Kaiser `β=5.6` (4 odd pairs) | 7 (44.1..192k), 0 (352.8–384k) | Hot L1D (192 B), 0.126 dB <= 18 kHz, -31.9 dB >= 30 kHz, 0.000° dispersion |
| **Master** | 4× (44.1..96 kHz), 2× (176.4–192 kHz), 1× bypass (352.8–384 kHz) | 63-tap Kaiser `β=10.2` primary `1×↔2×` + 23-tap Minimax `f_p=24k` secondary `2×↔4×` + `z⁻¹@2×` | 37 (44.1..96k), 31 (176.4–192k), 0 (352.8–384k) | Cold Slab (~1.8 KiB FIR + ~1.2 KiB 4-slot ctrl ring `ΔD_up = 16`), <= 0.025 dB <= 20 kHz, -101.0 dB >= 30 kHz / -98.7 dB >= 72 kHz |

In Master mode at 4× core rate, CoreQuad nonlinearities evaluate 2-subpanel composite quadrature `Box2` over adjacent `(adaa_odd, adaa_even)` pairs (`0.5 * (A[m] + A[m-1])`, bypassed on `lin_mix = 1` lanes and on the linear Block-0 Matched Front SVF Pre-Bank, which rescales via `rescale_tpt_svf_g_zoh`) paired with midpoint `lin_mix` alignment `0.5 * (r_n + r_{n-1})`. For normalized frequency $\omega$, where $\omega = 1$ at $1\times$ Nyquist and $\mathrm{sinc}(x) = \sin(\pi x)/(\pi x)$, this yields -74.8 dB 6.23 kHz alias rejection and -37.6 dB high-gain / -42.6 dB clean / -27.2 dB 24-tone `Live↔Master` parity:

$$
\bar{y}[m] = 0.5\big(\mathcal{A}[m] + \mathcal{A}[m - 1]\big), \qquad H_{\mathrm{ADAA1}}^{(4)}(\omega)\cdot \frac{1 + e^{-j\pi\omega/4}}{2} = \mathrm{sinc}\left(\frac{\omega}{8}\right)\cos\left(\frac{\pi\omega}{8}\right) e^{-j\pi\omega/4} \equiv \mathrm{sinc}\left(\frac{\omega}{4}\right) e^{-j\pi\omega/4} = H_{\mathrm{ADAA1}}^{(2)}(\omega)
$$

Crossbar Op-T taps (`opt_to_lr != 0`) serialize effective loop delay `tau_eff >= 42.0` (`>= 0.875 ms` at 48 kHz) so VM rings read `tau_ring_cb = tau_eff - D_os >= 5.0` identically across Live and Master while self-feedback keeps `tau_min = 5.0`. In Master mode, a cold 4-slot microchunk delay ring delays core-bound `ControlBus` snapshots by `ΔD_up = 16` host samples.

Outer host-shell alignment (`HostShellPatchbay`) always runs at 1× $f_{s,\mathrm{host}}$ using reported VM causal latency `D_os` ([router_and_crossbar_topology.md](../dsp/router_and_crossbar_topology.md), `ref[dsp.router.parallel-alignment]`). Both streaming DAW bounce and standalone offline bounce execute the identical causal kernel (0-ULP streaming-to-file identity after `D_os` lead-in strip and trailing zero pad).

---

## 4. Coverage of the 7 Goal 1 Hardware Families

`r[arch.families.coverage]`

```mermaid
flowchart TD
    subgraph HostShell ["Host-Shell 8-Port Patchbay (Outside Pure 2x2 VM, Always 1x f_host)"]
        F7["Family 7: Multi-Input Sidechain / 4CM / 7CM / WDW<br/>• Chained 2x2 VM instances & return isolation<br/>• 1x 64-tap/16-tap/4-tap alignment tracking D_os & WDW tap"]
    end

    subgraph Crossbar ["Top-of-Frame Crossbar & 2-Mode CoreOversampler"]
        F1["Family 1: Bistables & PLL Synths<br/>• Native Op-P v4: g_trk LPF + 8-Feat T1+ (56 B)<br/>• Smooth Half & Quarter-Angle Sub-Octaves via rsqrt_pos_nr3"]
        F2["Family 2: Carrier Mod & Stereo Hilbert SSB<br/>• Native H1 (128 B, <= 0.128 deg) + 3-Basis (Decoupled)<br/>• 4x Q0.32 Quadrature Phasors (Slot 31 L/R Stereo AM)"]
        F3["Family 3: Pitch Shifters & Shimmer<br/>• Op-T v4: 64-fr Quad 0 + M_fb + M_series + ±64 Hz Ramp<br/>• Bipolar g_loop, Quad AM, Shimmer & Unitary Freeze"]
    end

    subgraph CoreAndConv ["Quad-Major 4-Block Core & ModalConvolver v4"]
        F4["Family 4: Hysteretic Dynamics & Ducking<br/>• SensoryQuad v4 (Log-Knee VCA + CIC-16 + block_vca_gain)<br/>• Smooth C2 soft_rect ParaLRU & GL/Mobius Bwd"]
        F5["Family 5: Bitcrusher & Nonlinear Clip<br/>• Op-N[Pre] v4 quantize->ZOH (4-FMA Hermite + Q0.32 Wrap)<br/>• g_pre + AlgADAA1(4096) + SE-Bus + GLU + Split W_ro_head"]
        F6["Family 6: Phasers, Vocoders & Barberpole<br/>• 3-Tap Folded TPT-SVF + Pred-Corr PHS + 2-Block LR4<br/>• FIR + 2-Basis Morph + ErSparse (8/16) + Onset Kautz"]
    end

    HostShell --> Crossbar --> CoreAndConv
```

| Family | Hardware Archetypes | SONA v4.0 Operator & Crossbar Mapping | Core Zero-FDIV Audio-Rate Formulation | Differentiable GPU/CPU Surrogate | Acceptance Criterion |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Family 1: Bistables & PLL Synths** | Boss OC-2, Mu-Tron Octave Divider, Schumann PLL | Native `f_{s,core}` `Op-P` v4 (`g_trk` LPF + 8-feat `T1+` 56 B) → `CoreQuad`s | Stereo-mid 5 Hz DC blocker, 50 Hz `g_trk` LPF, 32-bit branch-cut guard, `rsqrt_pos_nr3` `T1+` features with decoupled `op_p_to_core` | Native 2× `Op-P` pass with `T1+` smooth phase-difference tracking | Sub-octave frequency/amplitude tracking and zero DC offset |
| **Family 2: Carrier Mod & Hilbert SSB** | Moog MF-102 Ring Mod, Bode 735 Frequency Shifter | Native `f_{s,core}` `Op-P` v4 (`128 B H1`, 3-basis) + 4× `Q0.32` + `slot 31 L/R` | Native `f_{s,core}` `H1` (`<= 0.128°` across 20 Hz..Nyquist) + decoupled `phasor_to_core` + `slot 31 L/R` stereo AM | Phase-insensitive MR-IIR / 33-band Gabor / SpecOT / IF+GD loss + analytical `Q0.32` carrier | SSB rejection >= 42.0 dB across 100 Hz–10 kHz, clean audio-rate Ring Mod |
| **Family 3: Polyphonic & Scale Pitch Shifters** | Eventide H3000, DigiTech Whammy, EHX POG | `Op-T` v4 (64-fr Quad 0 + ext, `tau_min = 5.0`, `QuadCtrlRoute`) | Convex `M_fb`, causal `M_series`, ±64 Hz ramp, 3-phase B-spline, quadrature AM, `eta_even` shimmer (`V_ceil = 4.0`), unitary freeze | Continuous Softmax Diatonic Scale Quantizer + Catmull-Rom `∂d/∂μ` | Pitched chord THD+N <= -68 dB and click-free sweep transitions |
| **Family 4: Hysteretic Dynamics & Ducking** | Boss NS-2, SG-1 Slow Gear, UREI 1176LN, SPL Transient, TC 2290 | `SensoryQuad` v4 (`Log-Knee VCA` + CIC-16) + smooth `ParaLRU` + freeze | Modulated `sense_svf_g_oct`, 0-FDIV Log-Knee VCA `-30..+24 dB`, 4-fr `block_vca_gain`, `C²` `soft_rect` smooth `ParaLRU`, unitary freeze | GL/Möbius scan backward (`<= 8.68e-6` error across 4,096 samples, zero BPTT truncation) | Silence noise floor reduction >= 72 dB; zero gate chatter |
| **Family 5: Bitcrushers & ZOH Reducers** | E-mu SP-1200, WMD Geiger Counter | `Op-N[Pre]` v4 (`quantize -> ZOH`) + `CoreQuad`s (`AlgADAA1`, `SE-Bus`, `GLU`) | 4-FMA C¹ Hermite quantizer -> decoupled hard-capable `Q0.32` wrap ZOH + `g_pre(v²)` + `AlgADAA1(4096, NR3)` + `SE-Bus` + `GLU` | Analytic `quantize -> ZOH` & `AlgADAA1` gradients (zero STE) | Smooth frequency-aliased folddown and full-rate/fractional latch parity |
| **Family 6: Vocoders, Formants & Barberpole** | EMS Vocoder 2000, EHX Talking Pedal, Maestro Stage Phaser | 3-tap folded `TPT-SVF` + Pred-Corr PHS + `ModalConvolver` v4 + `Op-T` v4 | Pred-Corr PHS + passive `ZDF TPT-SVF` (2-block `LR4` in Block 0->1), FIR + 2-basis morph + `ErSparseBank` (8/16) + onset Kautz + `ro_pole_48k` | `pass0` binary-tree SRAM (`<= 15.0 KiB`) + Kaiser polyphase high-SR FIR | Vowel formant peaks (`F₁, F₂, F₃`) within ±0.4 dB |
| **Family 7: Multi-Input Sidechain / 4CM / 7CM / WDW** | Dual-amp 4CM/7CM loops, keyed gates/ducks, WDW rigs | Outer Host-Shell 8-Port Patchbay + `SensoryQuad` v4 & `CoreQuad` M/S | Return-to-send isolation, 64-tap align & WDW tap in host shell; arbitrary `SensoryQuad` sidechain keying & `M/S` inside VM | Decoupled dual-target multi-task loss `L_4CM = λ_pre L_pre + λ_post L_post` | Sidechain split stability and isolated send paths |

### 4.1 Family 1: Bistables & PLL Guitar Synthesizers

`r[arch.families.f1-bistables]`

Analog archetypes include the Boss OC-2, Mu-Tron Octave Divider, and Schumann PLL, which use CMOS 4013 dual D-flip-flops and 4046 VCO PLLs to derive $f_0/2$ and $f_0/4$ sub-octaves. SONA realizes this family via native `f_{s,core}` `Op-P` v4 (`T1+`: 1-pole 50 Hz pre-`T1` LPF `g_trk`, 5 Hz stereo DC blocker, 32-bit branch-cut guards, `rsqrt_pos_nr3`, and 8 continuous sub-harmonic features in 56 B with decoupled `op_p_to_core` gating per [op_m_modal_kautz.md §3](../dsp/op_m_modal_kautz.md#3-family-1-sub-harmonic-synthesizers-bistable-dividers--pll-tracking)).

### 4.2 Family 2: Audio-Rate Carrier Modulation & Hilbert SSB

`r[arch.families.f2-hilbert-ssb]`

Analog archetypes include the Moog MF-102 Ring Modulator and Bode 735 Frequency Shifter built around 4-quadrant multipliers and dual 90° dome networks. SONA pairs native `f_{s,core}` stereo `H1` (128 B hot state, <= 0.128° phase error across 20 Hz..Nyquist without rate-bridge workarounds) and a decoupled 3-basis carrier with 4-lane `Q0.32` quadrature phasors and `slot 31 L/R` stereo differential AM per [op_m_modal_kautz.md §2](../dsp/op_m_modal_kautz.md#2-family-2-hilbert-ssb-lattice--carrier-modulation).

### 4.3 Family 3: Polyphonic Phase-Locked & Intelligent Scale Pitch Shifters

`r[arch.families.f3-pitch]`

Analog and digital archetypes include the Eventide H3000, DigiTech Whammy, and EHX POG. SONA realizes polyphonic pitch shifting and shimmer via Op-T v4 `TransportQuad`s using centered Hermite-Hann windows, ±64 Hz delay ramps, wired 3-phase B-spline modulation, quadrature AM, passive convex `M_fb`, causal `M_series`, `eta_even` shimmer (`V_ceil = 4.0`), bipolar `g_loop`, and unitary freeze ([op_t_transport.md](../dsp/op_t_transport.md)).

### 4.4 Family 4: Hysteretic Dynamics, Noise Gates, Limiters & Ducking

`r[arch.families.f4-dynamics]`

Hardware archetypes span the Boss NS-2, Boss SG-1 Slow Gear, UREI 1176LN, SPL Transient Designer, and TC 2290. SONA models these behaviors cleanly with zero white-box gate or VCA special cases using SensoryQuad v4 (`sense_svf_g_oct`, Peak/RMS + ParaLRU + CIC-16, Log-Knee VCA `-30..+24 dB`, `block_vca_gain[0..4]`), smooth $C^2$ `soft_rect` ParaLRU, and continuous `freeze_mix`.

### 4.5 Family 5: Sample-Rate Reducers, Bitcrushers & Non-Smooth Digital Quantizers

`r[arch.families.f5-bitcrusher]`

Hardware archetypes include the E-mu SP-1200 and WMD Geiger Counter. SONA evaluates `Op-N[Pre]` v4 in `quantize -> ZOH` order (4-FMA $C^1$ Hermite staircase quantizer -> wet blend -> decoupled hard-capable `Q0.32` phase-wrap ZOH), followed by `g_pre(v²)`, `AlgADAA1(4096, NR3)`, $C^2$ wavefolding, SE-Bus Slot 8 pooling, and bounded GLU ([op_n_paralru_and_polyadaa.md §2.3](../dsp/op_n_paralru_and_polyadaa.md#23-family-5-precomputed-reciprocal-zoh-sample-rate-reducer--bitcrusher)).

### 4.6 Family 6: Multi-Band Vocoders, Formant Vowels & Barberpole Tank

`r[arch.families.f6-formants]`

Analog archetypes include the EMS Vocoder 2000, EHX Talking Pedal, and Maestro Stage Phaser. SONA pairs `[1, 2, 2, 3]` Block-0 Matched Front SVF Pre-Bank (`q0/q4/q8`), 3-tap folded TPT-SVF, and Block 0 Predictor-Corrector PHS (2-block partial-fraction LR4 in Block 0->1) with ModalConvolver v4 (32..128 FIR + 2-basis `fp16` morph + cold `ErSparseBank` + Kaiser high-SR FIR + per-bank `onset_delay_samp[4]` Kautz; [op_m_modal_kautz.md](../dsp/op_m_modal_kautz.md)), `ro_pole_48k`, and Op-T v4 diffusers.

### 4.7 Family 7: Multi-Input Sidechain / 4CM / 7CM / WDW Units

`r[arch.families.f7-multi-input]`

Rig topologies include external 4CM/7CM dual-amp loops, auxiliary key sidechain compression and gating, and Wet-Dry-Wet (WDW) rigs. The outer host engine shell wraps an 8-Port Patchbay strictly at 1× host rate enforcing return-to-send isolation, pre-spatial-core or direct-dry WDW tapping (`ref[dsp.router.wdw-contract]`), and 64-tap full-band, 16-tap low-latency, or 4-tap minimal-latency parallel alignment tracking reported VM latency $D_{\mathrm{os}}$ (`ref[dsp.router.parallel-alignment]`) around pure 2-in / 2-out VM instances.

Inside each 2-in / 2-out VM instance, `SensoryQuad` v4 runs four modulated `TPT-SVF` + Peak/RMS + `ParaLRU` + CIC-16 sensing lanes feeding Unified Log-Knee VCA and 4-frame `block_vca_gain[0..4]` alongside per-`CoreQuad` Mid/Side coupling.

---

## 5. End-to-End Trainer–Engine Isomorphism & Requirement Traceability

### 5.1 End-to-End Isomorphism Scope

`r[arch.isomorphism.guarantees]`

SONA establishes end-to-end capture–engine isomorphism across the shared portable operator library, the deterministic zero-allocation 2-in / 2-out DSP virtual machine (`.dnam-bin`), the unified host/runtime/DRM shell (`.dnam`, [ADR-0025](../../adr/0025-unified-runtime-and-non-causal-trainer-attention.md)), compiled GPU compute shaders, and the capture/identification solver per [ADR-0022](../../adr/0022-sona-state-space-operator-and-webgpu-architecture.md) and [ADR-0024](../../adr/0024-sona-v4-kernel-hb-fir-perimeter-and-control-bus-gra.md).

### 5.2 Single-Source SONA Serialization & CPU/GPU Parity

`r[arch.isomorphism.sona-serialization]`

SONA v4.0 serializes SensoryQuad v4 (`sense_svf_g_oct`, Peak/RMS, Log-Knee VCA), `[1, 2, 2, 3]` Block-0 Matched Front SVF Pre-Bank (+48 B wire + 16 B pad per Front quad in Arenas 0/1/3), 3-tap folded TPT-SVF + Block 0 Pred-Corr PHS, smooth `soft_rect` ParaLRU, `g_pre`, `AlgADAA1(4096)`, and C² wavefolder (`rect_sign_mask`).

Core output structures additionally serialize SE-Bus, GLU, 5/13/24/37 tiles (`g_edge[0..6]`), ModalConvolver v4 (FIR, 2-basis morph, `ErSparseBank`, onset Kautz), compact `fp16` `W_ro,0` (`REQ-8.5`), and split `W_ro_head`.

It additionally serializes Op-T v4 (`tau_eff >= 42.0` crossbar / `tau_min = 5.0` self-FB, 64-frame Quad 0, `M_fb`, bipolar `g_loop`, `M_series`, quadrature AM, ±64 Hz ramp, 3-phase B-spline, shimmer, unitary freeze), `Op-N[Pre]` v4 (`quantize -> ZOH`), native Op-P v4 (H1, `g_trk` LPF, T1+, decoupled crossbar gates), and the deterministic 2,048 B ControlBus v4 GRA arena (6,336 B + 24 B reclaimed; [webgpu_and_varpro_solver.md §4.1](../training/webgpu_and_varpro_solver.md#41-zero-ulp-engine-capture-isomorphism-parity)).

### 5.3 Split-Precision 32-Bit WebGPU & 64-Bit Host VarPro Pipeline

`r[arch.isomorphism.two-sweep]`

The Split-Precision 32-Bit WebGPU and 64-Bit Host VarPro Pipeline ([webgpu_and_varpro_solver.md](../training/webgpu_and_varpro_solver.md)) executes five passes: Pass 1 runs once over the full active coreset (or 8.0–12.0 s StarCenter `SPCM`) via O(N log N) Toeplitz FIR, 0.9992-seeded Kautz OMP, and soft GCC-PHAT/cepstrum Op-T seeding alongside native 2× Op-P precomputation.

Pass 2 optimizes the full nonlinear subspace via Phase 2A Sobol Top-K, Phase 2B chunked TBPTT AdamW under a cosine `UattLossEvaluator` homotopy (Minimum-Phase 36-ERB ERBlet complex/mag, `#1 2D-RBA 36×4`, `#3 EnvOT` / `64×32 TF-Sinkhorn`, `5-View Skew`, Diagonal Bispectrum, ERB 1D `SpecOT`, and Subsonic/Ultrasonic/Zwicker; co-trained with 8M–16M non-causal Perceiver IO teacher/OOD generalization using 1–2 GiB WebGPU or 512 MiB WASM CPU fallback per `REQ-4.3` & [ADR-0025](../../adr/0025-unified-runtime-and-non-causal-trainer-attention.md)), Phase 2C 16,384-frame streamed L-SSBroyden, and Phase 2D QAT.

Execution runs inside persistent `GpuTrainArena` allocations using `pass0` binary-tree reductions (`<= 15.0 KiB` SRAM), 8-thread split smooth `ParaLRU` (`kappa*(1 - eta) == 0`) with GL/Möbius scan backward (`<= 8.68e-6` error across 4,096 samples), `tile_mix_fwd_adj`, and 2D split-64 Ozaki reductions.

Passes 3–5 then run binary64 Nested VarPro/Schur with binary16 readout coordinate rounding, ControlBus v4 GRA subspace identification (`O(P + M)` convex-hull BIBO) paired with deterministic < 10 ms PANAMA corner recommendation, and a ~25 ms deterministic CPU reference pass for exact 0-ULP export (`REQ-1.5`, `REQ-4.1`–`REQ-4.3`).

### 5.4 Non-Stop 3-Phase Audit Wiring

`r[arch.isomorphism.audit-wiring]`

The solver pipeline combines startup variance gates, non-stop 3-phase clamping (`[CLAMP-RANGE]`, `[CLAMP-SWITCH]`, `[CLAMP-STABILITY]`, `[CLAMP-RAIL]`, `[CLAMP-DYNAMIC]`), and `[STAB-ZERO-DC]` / `O(P + M)` convex-hull BIBO certification inside the compile-time fixed tier profiles per [control_space_audit.md](../training/control_space_audit.md).

### 5.5 True-Stereo Input Preservation & 2-In / 2-Out / 8-Port Shell Routing

`r[arch.isomorphism.stereo-preservation]`

Stem extraction preserves 2-channel audio arrays $\mathbf{X} \in \mathbb{R}^{N \times 2}$ (Left/Right or Main/Aux) for pure 2-in / 2-out VM identification (`SensoryQuad` v4, `CoreQuad` M/S coupling, `ModalConvolver` v4, `Op-T` v4), while the outer host shell enforces physical 8-Port Patchbay assignments, causal parallel alignment, and post-VM M/S width control.

### 5.6 Nested 4-Tier Fixed-Shape Extraction (Lite ⊂ Full ⊂ Pro ⊂ Ultra)

`r[arch.isomorphism.nested-bus]`

SONA builds a fixed-shape nested 4-tier hierarchy matching `REQ-5` across Lite, Full, Pro, and Ultra profiles (`[1,1,1,1]`, `[2,2,1,1]`, `[2,2,2,2]`, `[3,3,2,2]` with 5/13/24/37 tiles).

Captured models persist v4.0 `"sona"` runtime weights (`WGHT`), cached `StarCenter` trajectories, and tier-ordered `uplo='U'` sufficient statistics (`STAT`) inside `.dnam-proj` per [project_container_format.md §2.3](../containers/project_container_format.md#23-tier-ordered-upper-triangular-starcenter-statistics-stat).

### 5.7 Cross-Cutting Structural Invariants

`r[arch.refinements.summary]`

Causal `tau_eff >= 42.0` Op-T crossbar reads (`tau_ring_cb = tau_eff - D_os >= 5.0`; self-FB `tau_min = 5.0`) sit ahead of Op-N[Pre] v4 (`quantize -> ZOH`), 2-mode `CoreOversampler` (Live 2× 15-tap / Master 4× 63/23-tap + `Box2`), and native Op-P v4 (128 B H1 + `g_trk` + T1+ with decoupled gates).

Meanwhile, Op-T v4 enforces convex `M_fb`, bipolar `g_loop`, causal `M_series`, `eta_even` shimmer, quadrature AM, and unitary `freeze_mix` at 1× host rate (<= 192 kHz Schroeder/FIR cap).

Pre-core SensoryQuad v4 (CIC-16 q3, Log-Knee VCA, `block_vca_gain[0..4]`) and the [1, 2, 2, 3] Front SVF Pre-Bank (`FLAG_FRONT_SVF_ACTIVE`) feed Quad-Major CoreQuads—combining `lin_mix == 1.0` bypass via `quad_lin_bypass_mask`, 3-tap SVF + Pred-Corr PHS, smooth ParaLRU, `g_pre(v²)` + `AlgADAA1(4096)` + Box2 in Master + SE-Bus + GLU, `rect_sign_mask`, g_edge, and split `W_ro_head`.

These operators compose identically across CPU SIMD execution (4-frame causal micro-chunks synced to `K_ctrl(44.1k) = 16`, target-ISA 256-bit SIMD dispatch) and compiled GPU compute shaders using `pass0` binary-tree reductions (`<= 15.0 KiB` SRAM), `GL/Möbius` backward scans, and signed 32-bit Ozaki reductions.

Execution-ordered cache-locked working sets (4,608 B Lite 2× = 4,600 B active + 8 B pad, 72 CL, 14× = 63.00 KiB <= 64 KiB and 7,040 / 10,304 / 13,568 B inside 8,192 / 16,384 / 32,768 B ceilings, zero `cold.hoisted_core`) and 64-byte-aligned binary arenas (5,440 / 8,896 / 17,216 / 30,464 B wire, reclaiming 6,336 B + 24 B across non-Tardos and non-`SO(4)` slabs) keep `.dnam-bin` Arena 0 control-complete (`REQ-5.6`).

### 5.8 Canonical SONA Requirement Realization Matrix (`REQ-1`–`REQ-8.8`)

`r[arch.verification.matrix]`

| Goal ID | Requirement Domain | SONA v4.0 Architectural Realization | Canonical Specifications |
| :--- | :--- | :--- | :--- |
| **`REQ-1`** | **Model Classes & Accuracy** | Top-of-Frame Crossbar (`SensoryQuad` v4, `Op-N[Pre]` v4, 2-mode `CoreOversampler`, native `Op-P` v4, `Op-T` `tau_eff >= 42.0` / self-FB `tau_min = 5.0`) + Quad-Major `CoreQuad`s + `ModalConvolver` v4 (`<= 192 kHz`) + `Op-T` v4. | [op_t_transport.md](../dsp/op_t_transport.md), [op_m_modal_kautz.md](../dsp/op_m_modal_kautz.md), [op_n_paralru_and_polyadaa.md](../dsp/op_n_paralru_and_polyadaa.md) |
| **`REQ-1.5`** | **Full-Rig Multi-Control Modeling** | Self-contained 2,048 B `ControlBus` v4 `GRA` (`[stage_targets(32), z_stage(8), z_head(8), g_edge(6), op_t_q(16)]`, `slot 31 L/R` stereo AM) + 4-frame micro-ramp (`K_ctrl = 16` @ 44.1/48 kHz). | [parametric_control_bus.md](../dsp/parametric_control_bus.md), [webgpu_and_varpro_solver.md](../training/webgpu_and_varpro_solver.md) |
| **`REQ-1.9`** | **Universal Black-Box Runtime & Solver** | Fixed unconditional tier basis parameterized strictly by learned weights (`ref[arch.pillars.universal-black-box]`, `ref[repo.code.universal-black-box]`), zero white-box sub-circuits, zero bypass flags, and data-driven ID. | [sona_architecture.md §1.1](#11-four-foundational-pillars-of-sona), [project_and_documentation_quality.md §1](project_and_documentation_quality.md#1-static-type-safety--package-import-boundaries) |
| **`REQ-2`** | **Quality, Control Bus & Tempo Sync** | 8-Domain UATT perceptual metrics (`MinPhaseErbletBank` + non-blocking `FidelityAdvisoryReport`, §4 floors surpassed to `\|ΔUATT\| < 0.01 dB/epoch` per `ref[qual.tiers.floors-not-stopping-criteria]`), Quad-LFO ControlBus, and `O(P+M)` convex-hull BIBO clamping. | [psychoacoustic_quality_and_tiers.md](psychoacoustic_quality_and_tiers.md), [control_space_audit.md](../training/control_space_audit.md) |
| **`REQ-2.5`** | **MIDI / Host Tempo Sync** | 20–400 BPM `Q64`/`Q32` physical `PeriodMs`/`FrequencyHz` tempo tracking (`TSYN` rows + live tempo lock + 3 Lobatto anchors, unconditional `K_ctrl` cadence). | [parametric_control_bus.md §7](../dsp/parametric_control_bus.md#7-host-midi-and-tap-tempo-synchronization-req-25) |
| **`REQ-3`** | **Capture Vault Editing & Capsule Persistence** | Single-file `.dnam-proj` (`DNPJ`), 2.0–2.5 s 32-bit float `INPC`/`STMC` capsules, `STAT` `uplo='U'` slices + cached trajectories, HTTP Range sync, and Two-Path Vault editing. | [iterative_resume_and_caching.md](../training/iterative_resume_and_caching.md), [project_container_format.md](../containers/project_container_format.md) |
| **`REQ-4`** | **Portable 32-Bit WebGPU + 64-Bit Host Training** | Single-source portable kernels + compiled GPU shaders, `<= 15.0 KiB` SRAM (`pass0` binary-tree), GL/Möbius backward (`<= 8.68e-6`), desktop 8M–16M non-causal `Perceiver IO` teacher (1–2 GiB GPU / 512 MiB WASM per `REQ-4.3`), and Ozaki + VarPro. | [webgpu_and_varpro_solver.md §3](../training/webgpu_and_varpro_solver.md#3-wide-significand-gram-contraction--cross-platform-accuracy) |
| **`REQ-5`** | **Multi-Tier Slimmable Scaling** | Compile-time nested `[1,1,1,1]` / `[2,2,1,1]` / `[2,2,2,2]` / `[3,3,2,2]` (5/13/24/37 tiles), zero-mutation `.dnam-bin` truncation, 48-fr crossfade, and Arena 0-complete Lite stripping. | [sona_architecture.md §2–§3](#2-4-tier-slimmable-simd-hierarchy-lite--full--pro--ultra), [dnam_binary_format.md](../containers/dnam_binary_format.md) |
| **`REQ-6`** | **Embedded Real-Time Execution** | `>= 14×` Lite 2× (4,608 B = 63.00 KiB L1D) and 7,040 / 10,304 / 13,568 B inside 8,192 / 16,384 / 32,768 B ceilings @ 48 kHz on Cortex-A76, 4-frame micro-chunks (0-ULP `1 == 16`), zero FDIV/FSQRT/IDIV/allocs. | [sona_architecture.md §1–§2](#1-executive-summary--core-architectural-pillars) |
| **`REQ-7`** | **Unclipped 32-Bit Signal Chain, Topologies & Stability** | ±100.0 (+40 dBFS) certified unclipped envelope, ±1e9 all-finite safety guards, 1→1/2→1/1→2/2→2 topologies, structural ParaLRU + TPT-SVF stability, and 3-phase control clamping. | [router_and_crossbar_topology.md](../dsp/router_and_crossbar_topology.md), [control_space_audit.md](../training/control_space_audit.md) |
| **`REQ-8.1`–`REQ-8.8`** | **Provenance, Enclave DRM, Watermarking & Compact Containers** | RFC 8785 JCS header digest, `DAU1`/`DAI1`/`DSA1` Ed25519 signatures, RFC 9180 HPKE, Tardos + `rect_sign_mask` watermarks, compact `fp16` `W_ro` (`REQ-8.5`), and 6,336 B reclaimed v4.0 containers. | [provenance_and_enclave_drm.md](../security/provenance_and_enclave_drm.md), [watermarking_and_marketplace.md](../security/watermarking_and_marketplace.md), [dnam_binary_format.md](../containers/dnam_binary_format.md) |

---

## 6. Subsystem Specification Index

`r[arch.index.subsystems]`

The tables below index every canonical specification and active architectural decision record across the DNAM architecture.

| Domain | Specification | Scope & Primary Subsystems |
| :--- | :--- | :--- |
| **Architecture** | [psychoacoustic_quality_and_tiers.md](psychoacoustic_quality_and_tiers.md) | 8-Domain UATT perceptual metrics (`MinPhaseErbletBank`, `5-View Skew`, Diagonal Bispectrum, non-blocking creator advisories), `min_certified_tier` stratification (`ref[qual.tiers.floors-not-stopping-criteria]`). |
| **Architecture** | [project_and_documentation_quality.md](project_and_documentation_quality.md) | Repository 5-layer diamond code boundaries, strict typing, modular decomposition, constant evaluation, black-box purity, and documentation guardrails (`r[repo.*]`). |
| **Real-Time DSP** | [op_t_transport.md](../dsp/op_t_transport.md) | `Op-T` v4 (`tau_eff >= 42.0` crossbar / `tau_min = 5.0` self-FB, 64-fr Quad 0 + ext `1× f_host`, per-quad routing, convex `M_fb`, bipolar `g_loop`, causal `M_series`, ±64 Hz ramp, 3-phase B-spline, quad AM, shimmer, unitary freeze). |
| **Real-Time DSP** | [op_m_modal_kautz.md](../dsp/op_m_modal_kautz.md) | Modulated `TPT-SVF`, native `Op-P` v4 (`128 B H1`, `g_trk` LPF, 8-feat `T1+`, decoupled gates), `ModalConvolver` v4 (FIR, 2-basis morph, `ErSparseBank`, Kaiser high-SR `<= 192 kHz`, onset Kautz). |
| **Real-Time DSP** | [op_n_paralru_and_polyadaa.md](../dsp/op_n_paralru_and_polyadaa.md) | 3-tap folded `TPT-SVF` + Pred-Corr `PHS` (`LR4`), `Op-N[Pre]` v4 (`quantize -> ZOH`), `C²` `soft_rect` smooth `ParaLRU` (GL/Möbius bwd), `g_pre(v²)` + `AlgADAA1(4096)` + `Box2` + `SE-Bus` + `GLU`, `rect_sign_mask`. |
| **Real-Time DSP** | [router_and_crossbar_topology.md](../dsp/router_and_crossbar_topology.md) | Pure 2×2 VM at `f_{s,vm} == f_{s,host}` (`SensoryQuad` v4 Log-Knee VCA, `tau_eff >= 42.0` crossbar, 2-mode `CoreOversampler` `Live`/`Master`, Quad-Major `CoreQuad`s, `ModalConvolver` v4, split `W_ro_head`, `Op-T` v4), 1× host 8-Port Patchbay via `D_os`, and ZOH. |
| **Real-Time DSP** | [parametric_control_bus.md](../dsp/parametric_control_bus.md) | Deterministic 2,048 B `ControlBus` v4 `GRA` (+24 B reclaimed, `SwiGLU` + `Padé-[1/1]` + anchored 1.5-Entmax, `O(P+M)` BIBO hull), `K_ctrl(44.1k)=16`, 4-frame micro-ramp, `Master` 4-slot cold ctrl delay ring, `slot 31 L/R`, and live `TSYN` lock. |
| **Training & Audit** | [webgpu_and_varpro_solver.md](../training/webgpu_and_varpro_solver.md) | SONA split-precision 32-bit WebGPU (`<= 15.0 KiB` SRAM, non-causal `Perceiver IO` teacher per `REQ-4.3`) and 64-bit host VarPro solver pipeline. |
| **Training & Audit** | [iterative_resume_and_caching.md](../training/iterative_resume_and_caching.md) | Dual-space factored control stem resume and Two-Path Vault editing. |
| **Training & Audit** | [control_space_audit.md](../training/control_space_audit.md) | Non-stop 3-phase control-space audit and automatic clamping. |
| **Training & Audit** | [capture_and_alignment.md](../training/capture_and_alignment.md) | Hardware excitation, multi-mic calibration, and router latency alignment. |
| **Containers** | [dnam_binary_format.md](../containers/dnam_binary_format.md) | 64-byte-aligned `"sona"` binary format stack (`.dnam-bin` VM container `DNBN` and `.dnam` shell container). |
| **Containers** | [project_container_format.md](../containers/project_container_format.md) | Single-file cloud-ready project and Capture Vault container (`.dnam-proj` / `DNPJ`). |
| **Security** | [provenance_and_enclave_drm.md](../security/provenance_and_enclave_drm.md) | Ed25519 signatures, hardware enclave DRM, and protection profiles. |
| **Security** | [watermarking_and_marketplace.md](../security/watermarking_and_marketplace.md) | Buyer watermarking (`rect_sign_mask`, Kautz, Tardos), structural fingerprint, and storefront previews. |

| Active ADR | Decision Topic |
| :--- | :--- |
| [ADR-0003](../../adr/0003-band-balanced-besr-and-noise-qualification.md) | Historical noise-floor qualification superseded into 8-Domain UATT & ERBlet (`ADR-0027`) |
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
| [ADR-0024](../../adr/0024-sona-v4-kernel-hb-fir-perimeter-and-control-bus-gra.md) | SONA v4.0 kernel refinements, 15-tap HB-FIR, perimeter v4, and ControlBus GRA |
| [ADR-0025](../../adr/0025-unified-runtime-and-non-causal-trainer-attention.md) | Unified runtime and non-causal Perceiver IO trainer attention |
| [ADR-0026](../../adr/0026-core-only-multirate-offline-and-crossbar-latency-invariance.md) | Core-Only 2-mode multirate (`Live`/`Master` + `Box2`), latency-invariant `tau_eff >= 42.0` crossbar, and deterministic ControlBus GRA |
| [ADR-0027](../../adr/0027-min-phase-erblet-uatt-metrics-and-advisory-fidelity.md) | Minimum-phase 36-ERB ERBlet, 8-Domain UATT perceptual metrics, non-blocking creator advisories, and `min_certified_tier` stratification |
| [ADR-0028](../../adr/0028-unified-quad-lfo-control-bus-and-op-t-binding.md) | Unified Quad-LFO `ControlBus` (4× Q0.192, Log-`u8` inertia, polyrhythmic `TSYN` lock), 48 kHz `Op-T` binding, and 5.0 s / 240,000-sample `Op-T` range |
