---
id: ADR-0028
title: "Unified Quad-LFO Control Bus, Per-Block Modal/Control Coupling, and 5-Second Op-T Transport Binding"
status: superseded
version: "4.0.0"
date: "2026-11-29"
supersedes: []
superseded_by: ADR-0030
specs:
  - ../specs/dsp/parametric_control_bus.md
  - ../specs/dsp/op_t_transport.md
  - ../specs/dsp/op_m_modal_kautz.md
  - ../specs/dsp/router_and_crossbar_topology.md
  - ../specs/architecture/sona_architecture.md
  - ../specs/containers/dnam_binary_format.md
  - ../specs/training/webgpu_and_varpro_solver.md
  - ../specs/training/capture_and_alignment.md
  - ../specs/training/control_space_audit.md
  - ../specs/sdks/rust_sdk.md
  - ../specs/sdks/typescript_sdk.md
requirements:
  - REQ-1.3
  - REQ-1.4
  - REQ-1.5
  - REQ-1.6
  - REQ-1.9
  - REQ-2.2
  - REQ-2.3
  - REQ-2.4
  - REQ-2.5
  - REQ-5.4
  - REQ-6.1
  - REQ-6.2
  - REQ-7.2
---

# ADR-0028: Unified Quad-LFO Control Bus, Per-Block Modal/Control Coupling, and 5-Second Op-T Transport Binding

This architectural decision record formalizes the **Unified Quad-LFO ControlBus + Per-Lane `Op-T` Binding** rework and the **`§3.5` `5.0 s` (`240,000`-sample @ `48 kHz`) `Op-T` base delay & `2^20` extended ring ceiling** across [parametric_control_bus.md](../specs/dsp/parametric_control_bus.md), [op_t_transport.md](../specs/dsp/op_t_transport.md), [op_m_modal_kautz.md](../specs/dsp/op_m_modal_kautz.md), [control_space_audit.md](../specs/training/control_space_audit.md), [dnam_binary_format.md](../specs/containers/dnam_binary_format.md), [webgpu_and_varpro_solver.md](../specs/training/webgpu_and_varpro_solver.md), [capture_and_alignment.md](../specs/training/capture_and_alignment.md), and [rust_sdk.md](../specs/sdks/rust_sdk.md), fulfilling [REQ-1.3–REQ-7.2](../requirements/system_goals_and_requirements.md).

---

## 1. Context & Problem Statement

Code audits and `f32`/`f64` numerical oracles uncovered seven coupled structural bottlenecks in the prior dual-LFO control plane and `1.0 s` `Op-T` base delay cap:

| Defect Location & Mechanism | Failure Mechanism | Audible or Numerical Consequence |
| :--- | :--- | :--- |
| **Dead `gra_lfo_rate_state` & Linear `u8` Inertia Quantization (`wire_gra.rs:219`)** | `GRA` stored `gra_lfo_rate_state` without wiring it to LFOs, while linear `max(1, q)/255` caps `3 kHz` inertia at `tau_max = 85 ms`. | Zero inertia slew in `ControlBus`/`Op-T`, and `47×` too fast for `Chain-07` Horn (`4.0 s` -> `-2.85 dB`) and `Leslie 122` Drum (`5.0 s` -> `-0.88 dB`). |
| **Scalar LFO Rate/Inertia & Coupled `TransportQuad` Lanes (`dispatch.rs:236`)** | `GRA` exposed 1 `lfo_rate_knob` and 1 `(alpha_up, alpha_dn)`; `dispatch.rs` scaled all 4 lanes of a `TransportQuad` identically. | Accelerating Horn `8×` on `Lite` (`1` quad) speeds fixed `2.0/3.0 Hz` Chorus lanes to `16/24 Hz`; dual-rotor devices cannot slew Horn and Drum independently. |
| **Broadcast `z_stage` SVF & `GRA_DYN_WIRE_SLOTS = 41` Cap (`ctrl_latch.rs:135`, `gra.rs:41`)** | `lane_g_scale.fill(...)` broadcast 1 scalar to all 4 blocks; `dyn_to_out` truncated `g_edge[0..6]` and `op_t_q[0..16]`. | `Mu-Tron Bi-Phase` stalls at `-4.88 dB` (`-200.0 dB` per-block); `Harmonic Tremolo` stalls at `-7.47 dB` (`-68.39 dB` w/ dynamic `g_edge`). |
| **Mono `stage_targets[12]` Broadcast & `12 kHz` Stepped Delay (`step.rs:124`)** | Driving delay pointers from `12 kHz` stepped `ControlBus` produces Doppler staircase distortion and mono R-channel loss. | Right channel of `Chain-07` stalls at `-3.59 dB`; `12 kHz` stepped delay degrades a `4 kHz` carrier to `-24.34 / -13.92 / -6.28 dB`. |
| **Single-LFO `HostTempoPhaseLock` (`bus/state.rs:333`, `tempo.rs`)** | `HostTempoPhaseLock` tracked scalar `subdiv_idx` for LFO `0` only, ignoring LFO `1..3` and `Op-T` lanes. | Polyrhythmic tempo-synced multi-LFO rigs cannot phase-lock cleanly across independent oscillators. |
| **Trainer Blind Spots (`pass2_opt/op_t_quad`, `#5`, `|FFT(env)|`)** | Pass 2 omitted `lfo_rate_ratio_fp16[4]` and never stepped `ControlBus` LFOs; magnitude-only envelope FFT is blind to `±beta` skew sign. | Quad lanes collapsed to 1 rate during training; `±beta` LFO skew signs flipped blindly under unknown hardware phase. |
| **`1.0 s` (`48,000`-Sample) `Op-T` Base Delay & `2^19` Ring Cap (`ring.rs:28`)** | Capping `MAX_WIRE_DELAY_48K = 48,000.0` (`2^19 = 524,288` frames) prevents `2–5 s` ambient delays and slow `TSYN` subdivisions (`1/2.` @ `60 BPM` = `3.0 s`). | Truncates multi-second hardware echoes and limits `#2` GCC-PHAT lag discovery to `48,000` samples. |

---

## 2. Decision & Counterexample Matrix

| Mechanism & Spec Rule | Canonical `SONA v4.0` Selection (`ADR-0028`) | Counterexample to Naive Formulation |
| :--- | :--- | :--- |
| **Cold `ControlBus` Quad-LFO Bank + Compile-Time `256`-Entry Log-`u8` Inertia LUT** (`ref[dsp.ctrl.lfo.quad-bank]`) | Step 4 independent `Q0.192` oscillators (`lfo_active_mask` `0`-ns idle gate, `0 B` hot L1D growth), compile-time `LOG_INERTIA_ALPHA_3K_LUT` (`alpha_3k(q) = 2^(-16*(255-q)/255)`, `0.33 ms..21.85 s`, `2.2%` max error, cold `f64` SR invariance `44.1..192 kHz`), per-LFO `rate_delta_state[4]` (`0.0` reset for `0-ULP` `StarCenter`), linear-Hz default w/ `0.0 Hz` Brake + `lfo_rate_oct_mask`, strictly lower-tri causal LFO-FM (`6` `fp16` weights), and `Q0.32` phase+inc export. | Linear `u8` inertia caps at `85 ms` (`-2.85 dB` Horn, `-0.88 dB` Drum); Log-`u8` achieves `-48.85 dB` Horn (`+46.0 dB`) and `-48.28 dB` Drum (`+47.4 dB`) at `0 B` hot L1D cost; `0.0 Hz` linear-Hz brake stops rotation cleanly unlike multiplicative octave scaling. |
| **Per-Block `z_stage` SVF Coupling, `GRA_DYN_WIRE_SLOTS = 67` & `36 B` `QuadLfoExtWire`** (`ref[dsp.ctrl.dispatch.per-block-svf-and-slots]`, `ref[container.dnam.afars-profile]`, `ref[sdk.rust.zerocopy-wire-structs]`) | Evaluate per-block `g_scale[b]` (`z_stage[0..4]`) and `k_delta[b]` (`z_stage[4..8]`, Block `0` synced to `FrontSvfPreBank`), unlock `GRA_DYN_WIRE_SLOTS = 67` (`g_edge[0..6]` rows `45..51`, `op_t_q[0..16]` rows `51..67`) over `12` dynamic channels (`8` skewed LFO + `4` env), gate with `GRA_PROFILE_FLAG_LOG_INERTIA` (`1<<2`) + `GRA_PROFILE_FLAG_QUAD_LFO` (`1<<3`), and encode the **`36 B` `QuadLfoExtWire`** block inside `"GRA0"`/`"GRA\0"` (`Arena0ControlBusWire` `2,048 B` and `layout_7680` untouched), certified by `O(P + M)` convex-hull BIBO (`ref[dsp.ctrl.afars.bibo-convex-hull]`). | Broadcast `z_stage` stalls `Bi-Phase` at `-4.88 dB` (`-200.00 dB` per-block); `41`-slot `dyn_to_out` stalls `Harmonic Tremolo` at `-7.47 dB` (`-68.39 dB` at `67` slots). Note: `QuadLfoExtWire` exact packed field sum is **`36 B`** (`8+4+4+4+1+1+12+2`), correcting an earlier prose typo. |
| **Polyrhythmic `HostTempoPhaseLock` (`bus/state.rs:333`, `tempo.rs`)** (`ref[dsp.tempo.polyrhythmic-lock]`) | Extend `HostTempoPhaseLock` from scalar `subdiv_idx` to `subdiv_idx: [u8; 4]` + `lock_mask: u8` (`locked_phase_q32` / `target_phase_q32` per LFO `0..4`), propagating exact `Q0.32` beat phase automatically to all bound `Op-T` lanes. | Scalar lock syncs only LFO `0`, leaving LFO `1..3` and bound delay/Doppler lanes unsynchronized on polyrhythmic presets. |
| **Per-Lane `Op-T` `48 kHz` LFO Source Binding (`0 B` Wire & L1D Growth)** (`ref[dsp.op-t.lfo.lane-binding]`) | Claim `TransportQuadWire::reserved_v4_ext[0]` (`168..170` in `192 B` wire) and `TransportQuadHotCompact::_pad16` (`214..216` in `216 B` hot) as `lfo_lane_src_packed: U16/u16`, plus `QuadColdRuntime::lfo_lane_skew: [f32; 4]`. Each 4-bit nibble `src` selects local free-running `48 kHz` (`0`, default) or `ControlBus` LFO `j = src - 1` (`1..=4`, fail-closed `> 4`), latching `Q0.32` phase+inc at `3 kHz` (`0`-sample phase coherence when `ratio == 1.0`) and stepping at `48 kHz` with Chebyshev-2 skew. | `12 kHz` stepped delay degrades a `4 kHz` tone to `-24.34..-6.28 dB`, and shared quad scaling shifts fixed chorus lanes during rotary speedup; `48 kHz` bound phase eliminates step error (`-56.33/-56.39 dB` stereo `Chain-07`) while keeping `Lite` `<= 4,608 B`. |
| **`§3.5` `5.0 s` (`240,000`-Sample) `Op-T` Base Delay & `2^20` Ring Cap (Decoupled Ramp Span)** (`ref[dsp.op-t.ring.declaration]`, `ref[dsp.op-t.ring.capacity]`) | Raise `MAX_WIRE_DELAY_48K` and `DnamBinRuntimeMetaWire::declared_max_delay_48k` to `240,000` (`5.0 s @ 48 kHz`), raise `TRANSPORT_MAX_EXT_CAP` to `1_048_576` (`MAX_EXT_POW2_SHIFT = 20`, `7..=20` in `validate.rs`), and raise `gra/bibo.rs` slot 12 bounds to `240,000.0` while **decoupling `MAX_WIRE_RAMP_SPAN_48K` at `48,000.0` (`1.0 s`)** (`+0 B` wire/hot/short-model cold RAM). | Coupling `ramp_spans_samples` to `MAX_WIRE_DELAY_48K` (`ring.rs:109`) would inflate pitch-grain window limits to `5.0 s`; keeping `ramp_spans_samples <= 48,000.0` while raising base delay to `240,000.0` supports `5.0 s` delays through `192 kHz` (`960,000 <= 1,048,576`). |
| **Capture `#5`/`#2` & Pass 2 Multi-LFO + Diagonal Bispectrum** (`ref[train.capture.attention-and-qualification]`, `ref[train.pipeline.offline-attention]`) | `#5`: `4`-pole `25 Hz` Butterworth AA LPF + 4 observables (`Δlog E`, 4-band spectral contrast, signed `ILD`, signed lag-1 `ITD`) up to `4` peaks w/ `2f` cosine-similarity harmonic filter + Pass 4 inertia fitter `(tau_up, tau_dn)` -> Log-`u8`. `#2`: `240,000`-lag `524,288`-pt FFT GCC-PHAT. Pass 2: gauge-free `f_lane[0..4]`, differentiable Quad-LFO w/ tapered group-`L1`, automatic `lfo_lane_src` binding, and `UATT` Domain 4 Diagonal Bispectrum `Re(A[k]^2 * conj(A[2k])) / M^3`. | Single-channel RMS/rectified `|L-R|` doubles `1f` and aliases chord beats; `#5` achieves `6/6` exact (`<= 0.0103 Hz`, `0` false positives), and Diagonal Bispectrum (`8.43e-10` FD) recovers exact-sign `beta = [+0.636, -0.450]` blindly. |

---

## 3. Consequences & Evaluated R&D Alternatives

1. **Positive Consequences:**
   - **Zero Hot L1D / Wire / Watermark Growth (`REQ-6.1`, `REQ-8.5`):** `SonaLiteHotPrefix` (`4,608 B`), `TransportQuadHotCompact` (`216 B`), `TransportQuadWire` (`192 B`), `Arena0ControlBusWire` (`2,048 B`), and `layout_7680` Tardos offsets remain 100% invariant while adding `4` Log-`u8` inertia LFOs, per-block `SVF`, `67` dynamic slots, `Op-T` `48 kHz` lane binding, and `5.0 s` delays.
   - **Exact Multi-LFO & Polyrhythmic Parity (`REQ-1.3`, `REQ-1.4`, `REQ-2.5`, `REQ-5.4`):** Shared `ControlBus` phase/inertia state preserves `Lite..Ultra` live tier-switching continuity, `0`-sample SVF↔AM↔Doppler coherence, `44.1..192 kHz` inertia invariance, and `0-ns` idle skip when `lfo_active_mask == 0`.
2. **Evaluated & Rejected R&D Alternatives:**
   - **Dual-LFO Fixed-Pairwise Bus with `1.0 s` Transport Cap:** Rejected due to `85 ms` linear-`u8` ceiling, coupled quad-lane speedups, `12 kHz` Doppler staircase noise, and missed multi-second ambient echoes.
   - **Driving `Op-T` Delay Lines Directly at `3 kHz` / `12 kHz` Microchunks Without `48 kHz` Binding:** Rejected because `12 kHz` stepping introduces `-24.34..-6.28 dB` Doppler staircase distortion on `4 kHz` tones.
   - **Magnitude-Only Envelope FFT Without Phase-Invariant Diagonal Bispectrum:** Rejected because `|FFT(env)|` is invariant to waveform time-reversal and flipped both `±beta` skew signs (`[-0.633, +0.326]` vs `[+0.650, -0.350]`).

---

## Amendment Appendix

### 2026-12-03 — Single 4.0 s Periodic Multisine LFO Probe, Synchronous P-Averaging & Harmonic-Manifold GLRT/BIC

- **Why the stimulus and tracker were simplified:** Decoupling an aperiodic 4.0 s noise+tone prefix from a trailing 1.667 s periodic suffix added capture time and still required ~25 coupled heuristic thresholds (`mc`, tiered SNR gates, retroactive eviction) across modulated delay combs and static TI boundaries.
- **Periodic broadband multisine (`P = 1,024`, `46.875 Hz`):** Replaced the split prefix+suffix probe with a single 4.0 s (`192,000`-sample at `48 kHz`, resampled `44.1..192 kHz`) `P = 1,024`-periodic band-balanced spread-phase multisine (`93.75..10,968.75 Hz`, `A_k = k^-0.45`, `CF <= 1.6`, `128`-sample Hann fade-in/out) preserving `LFO_PROBE_START_48K = 78_336` and `INPC` byte layout (`384,640` / `768,640 B`). All static LTI and nonlinear intermodulation products fall strictly on `k * 46.875 Hz`, turning the settled interior into its own exact static-TI proof.
- **Synchronous `P`-averaging, incoherent stereo `O2`, mains & Haas guards:** Added `P = 1,024` boxcar averaging ahead of the 4-pole `25 Hz` Butterworth AA LPF (`-136..-208 dB` static nulling) plus aperiodic fallback, `0.5 * (E_L,b + E_R,b)` stereo band power (preventing `wl * wr` comb cross-terms), `76,800`-sample (`1.60 s` LCM of `46.875`, `50`, and `60 Hz`) orthogonal mains projection (`50..300 Hz`), and aperiodic `coreset` L-R lag handoff (`|lag| <= 480` standalone fallback) preventing `mod 1,024` Haas wrap-around.
- **Unified Harmonic-Manifold GLRT + BIC/MDL (`alpha <= 1e-5`):** Replaced ad-hoc pruning ladders with joint harmonic+intermodulation GLRT + BIC/MDL model selection scoped strictly to `ADR-0028` Pass-1 initialization, leaving Pass-2 `f_lane[0..4]` + tapered group-L1 to refine or prune lanes.
