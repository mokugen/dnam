---
id: spec.dsp.control-bus
title: "Self-Similar 3 kHz Dual-Rate Control Plane & Parametric Control Bus"
status: canonical
version: "5.0.0"
domain: dsp
rule_prefixes:
  - "r[dsp.ctrl."
  - "r[dsp.tempo."
requirements:
  - REQ-2.4
  - REQ-2.5
  - REQ-6.2
adrs:
  - ADR-0007
  - ADR-0015
  - ADR-0019
  - ADR-0022
  - ADR-0026
  - ADR-0030
---

# Self-Similar 3 kHz Dual-Rate Control Plane & Parametric Control Bus

This specification defines the SONA v5.0 nominal 3 kHz Dual-Rate Control Plane (`ControlBus` v5 `AFARS` — Anchored Functional-ANOVA Rational-Simplicial) operating at host rate (`f_{s,vm} == f_{s,host}`) on a 4-frame-aligned stride (`K_ctrl(44.1 kHz) = K_ctrl(48 kHz) = 16`, `gcd(16, 4) = 4`) inside a fixed 11,968 B (187 × 64 B) Arena 0 control table (zero static MACs) ([sona_architecture.md](../architecture/sona_architecture.md), [REQ-2.4, REQ-2.5, REQ-6.2](../../requirements/system_goals_and_requirements.md)).

Keeping base descriptors, tier-sorted unaliased natural-coordinate target tables (`target_ids[0..128]`), exact inclusion-exclusion switch rows, Möbius-warped `Padé-[1/1]` cubic Hermite 1D curves, vanishing-boundary 2D/3D coupled cliques, dynamic 12-channel bilinear edges, and the fixed-offset SO(8)-closed dense `z_head[0..8]` readout block inside Arena 0 lets Lite tier stripping retain full parametric conditioning (`REQ-5.6`) at 0 ULP lower-tier invariance with 0 B hot L1D growth and exact under-1.5 µs Bernstein convex-box BIBO stability.

The specification also defines unaliased 4-frame micro-ramped dispatch over up to 128 tier-sorted natural-coordinate physical targets: independent pre-clip L_0..L_3 vs post-S_3 modal L_4..L_5 (including `L_1..L_5.{env_w_g, env_w_k}` and `L_0..L_5.p_w_g`), S_0..S_3, and D_0..D_3 with 3 kHz zero-FDIV ZOH ballistics.

Additional target families cover exponential `log2_g_strip[0..8]`, `G_di[0..2]`, `slot31_lr`, 1× T reflections, `op_t_q[0..16]`, pooled Q/P, `LFO_RATE_DELTA[0..4]`, `LFO_SKEW_DELTA[0..4]`, and `DYN_GATE_CH[0..12]`, paired with 16..64-frame switch toggle micro-ramps and cold Master `delta_D_up` alignment.

It further defines the cold Quad-LFO Bank with Log-u8 inertia LUT and 0.0 Hz brake, bilinear dynamic/inertia gates, and polyrhythmic TSYN Q32/Q64 locking across 20–400 BPM ([ADR-0007](../../adr/0007-exact-integer-control-bus-and-tempo-inversion.md), [ADR-0015](../../adr/0015-realtime-host-concurrency-spsc-and-telemetry-seqlock.md), [ADR-0019](../../adr/0019-simd-kernel-architecture-and-realtime-execution-optimizations.md), [ADR-0022](../../adr/0022-sona-state-space-operator-and-webgpu-architecture.md), [ADR-0026](../../adr/0026-core-only-multirate-offline-and-crossbar-latency-invariance.md), [ADR-0030](../../adr/0030-sona-v5-seven-atom-interleaved-architecture.md)).

---

## 1. Dual-Rate Execution & Self-Similar Kernel Architecture

```mermaid
flowchart LR
    subgraph Ingress ["1. Bounded Per-Producer Ingress & Cutoff"]
        DAW["DAW Automation Curves<br/>(VST3 / CLAP Timestamps)"] --> Cut["Atomic (Generation, Sequence) Cutoff<br/>• Timestamp Order, DAW > Live Tie<br/>• Whole-Batch Conditional Safety"]
        Live["Live Studio / MIDI Controls<br/>(Timestamped or Logical Cutoff Time)"] --> Cut
    end

    subgraph CtrlTick ["2. 3 kHz / 4-Frame Control Boundary (K_ctrl = 16 @ 44.1/48 kHz)"]
        direction TB
        OpM["Op-M[Ctrl]: Dynamic & Inertia Gate<br/>• CIC-16 Anti-Aliased D_0 Detector q3 + Padé Saturation<br/>• Quad-LFO (4x Q0.192) + Log-u8 Inertia + 0.0 Hz Brake + TSYN<br/>• Bilinear Knob x Modulator Gate (12-Ch -> 80 Edges + Dense z_head)"]
        OpN["Op-N[Ctrl]: Arena 0 AFARS Control Table (11,968 B == 187x64 B, 0 Static MACs)<br/>• Level 1: 9 ANOVA Switch Inclusion-Exclusion Rows (0-ULP Observed Strata)<br/>• Level 2: 20 Möbius-Warped Padé-[1/1] Cubic Hermite 1D Curves (128 Terms, 0 FDIV)<br/>• Level 3: 4 Vanishing-Boundary 2D/3D Cliques (32 Terms) + < 1.5 us Bernstein BIBO"]
    end

    subgraph Dispatch ["3. 4-Frame Aligned Micro-Ramp (16..64-Frame Switch Ramp, 0 Tile Rewrites)"]
        Bus["4-Frame Micro-Ramp (alpha_chunk = 4 / K_ctrl = 0.25)<br/>• Up to 128 Tier-Sorted Unaliased Natural-Coordinate Targets (tier_target_end[4])<br/>• Fixed-Offset SO(8)-Closed Dense z_head[0..8] -> Cold fp16 W_ro_head[8][2][28]"]
    end

    Cut --> OpN
    OpM & OpN --> Bus
```

### 1.1 `Op-M[Ctrl]`: 3 kHz 4-Lane Symplectic Complex & Ballistic Engine

`r[dsp.ctrl.op-m.ballistic-lfo]`

At each control boundary with 4-frame aligned stride $K_{\text{ctrl}}(f_{s,\mathrm{vm}}) = 4 \cdot \max(2, \mathrm{round}(f_{s,\mathrm{vm}} / 12{,}000.0))$ (`K_ctrl(44,100) = 16`, `gcd(16, 4) = 4`, 2,756.25 Hz, eliminating 196 Hz beat jitter and discarded ramp steps) and tick ratio $\rho_{\text{ctrl}} = \frac{48000 \cdot K_{\text{ctrl}}(f_{s,\mathrm{vm}})}{16 \cdot f_{s,\mathrm{vm}}}$, the 3 kHz control tick runs whenever any dynamic or dirty source is active.

Across each control window at `f_{s,vm} == f_{s,host}`, ControlBus v5 micro-ramps all active unaliased targets (`0..tier_target_end[active_tier]`) and dense `z_head[0..8]` **once per 4-frame microchunk** (`alpha_chunk = 4 / K_ctrl = 0.25`; switch toggles use `switch_ramp_frames` in 16..64 frames; Master mode delays core-bound snapshots through a cold microchunk delay ring `delta_D_up`), while recursive slews update strictly when `ctrl_sub_counter == 0`. Under 4-frame aligned `K_ctrl`, execution runs in 4-frame microchunk latches with zero 1-frame peeling, preserving 0 ULP equivalence across 44.1–384 kHz.

Ticking is gated strictly on `is_dirty || ramp_chunks_remaining > 0 || has_internal_modulators`, yielding 100% deterministic execution with zero static CPU control MACs when idle and preserving 0-ULP `DefaultOrigin` pass-through identity across Live and Master render modes.

At every `K_ctrl` boundary, a full-graph VM latches the **16-sample CIC-boxcar anti-aliased** `D_0` front-end detector outputs `[e_0, e_1, e_2, e_3]` ([router_and_crossbar_topology.md §2.6](router_and_crossbar_topology.md#26-d_0-front-end-dynamics-sensing--input-vca)) into ControlBus `env_states[0..4]` (`q3`).

Simultaneously, the four `Q0.192` LFO accumulators step with Log-u8 asymmetric inertia slew (`alpha_up` vs `alpha_dn`), lower-triangular causal LFO-FM, and polyrhythmic `TSYN` Q32/Q64 phase locking, projecting skewed quadrature `q_lfo` via `algebraic_unit_rotor_f32` and exporting `lfo_phase_q32` plus `lfo_inc_vm_q32` to bound Op-T lanes ([op_m_modal_kautz.md §1.2.4](op_m_modal_kautz.md#124-q0192-control-lfo--4-lane-q032-crossbar-phasors)).

#### 1.1.1 Single-Rate-Change Window Retiming

`r[dsp.ctrl.op-m.rate-retime]`

On an effective sample-rate transition from $(f_o, K_o)$ to $(f_n, K_n)$ after $c \in \lbrace 0, \dots, K_o - 1 \rbrace$ old-rate samples, the engine preserves partial peaks, LFO phase, and envelope states, closing the mixed window after $d = \mathrm{round}((K_o - c)K_n / K_o)$ new-rate samples with total span $\Delta t = c/f_o + d/f_n$.

#### 1.1.2 Host Automation Timing

`r[dsp.ctrl.op-m.timing]`

Host parameter events follow strict sample-accurate ordering rules across DAW automation, live Studio updates, and MIDI queues:

1. Boundary eligibility: updates timestamped at $n = k K_{\text{ctrl}}$ apply at boundary $k$, while updates in $(k K_{\text{ctrl}}, (k+1)K_{\text{ctrl}}]$ apply at boundary $k+1$ (at most 0.3125 ms latency at 48 kHz).
2. Continuous curves: piecewise-linear host curves (`VST3 IParamValueQueue`) reconstruct in normalized `[0.0, 1.0]` space before mapping to physical ranges.
3. Timestamp precedence: at identical timestamps on one control, DAW automation overrides live Studio/MIDI requests, while ties between live sources favor the most recently accepted request.
4. Late, stale, and untimestamped arrivals: late requests check `(timestamp, source_priority, receipt_order, sub_ordinal)` to skip superseded values; stale presets reject atomically; untimestamped requests lock the next boundary timestamp.

#### 1.1.3 Bounded Per-Producer Ingress & 3-Lane SPSC Control Queue

`r[dsp.ctrl.op-m.spsc-ingress]`

Preallocated single-producer single-consumer queues linearize acceptance via one sequentially consistent `u64` atomic combining a 48-bit generation tag and 16-bit sequence index (< 65,536 slots). In the 64-byte-aligned lock-free SPSC queue ([ADR-0015](../../adr/0015-realtime-host-concurrency-spsc-and-telemetry-seqlock.md)), the producer endpoint validates bounds in an accepted-state shadow table before publishing across three atomic lanes drained by the audio-thread consumer at sub-block entry in deterministic epoch order (`Lane 3` fallback latch -> `Lane 2` 64-slot command ring -> `Lane 1` 32-slot coalescing mailbox).

#### 1.1.4 Unified Quad-LFO Bank, Log-`u8` Asymmetric Inertia LUT & Causal LFO-FM

`r[dsp.ctrl.lfo.quad-bank]`

The cold 3 kHz control plane hosts four independent `Q0.192` oscillators gated by `lfo_active_mask` (zero extra CPU cycles for inactive bits) with zero growth in hot L1D working memory ([ADR-0030](../../adr/0030-sona-v5-seven-atom-interleaved-architecture.md)). Each active oscillator emits skewed cosine `q_lfo[2j] = c_j + beta_j * (2 c_j^2 - 1)` and sine `q_lfo[2j + 1] = s_j` for skew in [-1.0, 1.0], combining with `q_env` into a 12-channel dynamic basis.

Runtime ControlBus execution runs solely through this unified 4-oscillator Q0.192 Quad-LFO bank. Containers with two active oscillators set `lfo_active_mask = 0x03` with zero-cycle inactive skip on oscillators 2 and 3.

Asymmetric acceleration and deceleration time constants (0.33 ms..21.85 s at 3 kHz, `<= 2.2%` quantization error) derive at compile time from a 256-entry logarithmic lookup table (`q = 255` -> 1.0 instantaneous, `q = 0` -> 2^-16), rescaled once on cold setup in IEEE-754 binary64 (44.1..192 kHz) so ramp times stay invariant across host rates (0 divisions, 0 math libraries):

$$\alpha_{3\text{k}}(q) = 2^{-16 (255 - q) / 255}, \qquad \alpha_{\text{eff}}(q) = 1 - \big(1 - \alpha_{3\text{k}}(q)\big)^{3000.0 / f_{\text{ctrl}}}$$

Per-LFO rate modulation sums static `LFO_RATE_DELTA[j]` (+0.0 at $\mathbf{u}_0$ ) with strictly lower-triangular causal LFO-FM (6 half-precision weights `w_lfo_fm_lt` for i < j), slews `rate_delta_state[j]` (zeroed on `reset()` for 0 ULP startup) toward that target, and evaluates linear-Hz mode when per-LFO bit `j == 0` (`(lfo_rate_oct_mask & (1 << j)) == 0`, supporting 0.0 Hz Brake that freezes the rotor angle) or octave mode when bit `j == 1`:

$$\Delta f_{\mathrm{target},j} = \mathrm{clamp}\left(\Delta\vartheta^{\mathrm{stat}}_{\mathrm{rate},j}(\mathbf{s}, \mathbf{u}) + \sum_{i < j} w_{\mathrm{fm},j,i} q_{\mathrm{lfo}}[2i], -16.0, +16.0\right), \qquad f_{\mathrm{curr}}[j] = \mathrm{clamp}\big(f_{\mathrm{base}}[j] + \Delta f_{\mathrm{state},j}, 0.0, 16.0\big) \quad (\text{bit } j = 0)$$

Per-LFO skew modulation similarly adds static `LFO_SKEW_DELTA[j]` to `lfo_skew_fp16[j]` clamped inside `[-1.0, +1.0]`. When per-LFO bit `j == 1`, octave mode evaluates `f_curr[j] = clamp(f_base[j] * exp2_signed_oct_f32(clamp(rate_delta_state[j], -4.0, 4.0)), 0.0, 16.0)`.

At each `K_ctrl` tick, active oscillators step `Q0.192` phase by `f_curr[j] * two_pi_ctrl_dt` and export exact `Q0.32` host-rate `lfo_phase_q32[j]` and `lfo_inc_vm_q32[j]` so bound Op-T lanes maintain zero-sample phase coherence across slow-fast inertia ramps, live tier switches (`REQ-5.4`), and TSYN locks.

---

### 1.2 `Op-N[Ctrl]`: 3 kHz Anchored Functional-ANOVA Rational-Simplicial Engine

`r[dsp.ctrl.op-n.engine]`

At every active control boundary, `Op-N[Ctrl]` evaluates the Anchored Functional-ANOVA Rational-Simplicial (`AFARS`) decomposition over the hybrid control manifold $\mathcal{U} = \mathcal{S}_{\text{switches}} \times [-1, +1]^{P_{\text{knobs}}}$ anchored at the declared default pose $\mathbf{u}_0$ (`0` static MACs when idle), while `Op-M[Ctrl]` evaluates skewed quadrature LFO waveshaping (`lfo_skew_fp16`) and `D_0` CIC-16 Padé envelope saturation:

$$\boldsymbol{\vartheta}(\mathbf{s}, \mathbf{u}) = \boldsymbol{\vartheta}_{\text{board}} + \Delta\boldsymbol{\vartheta}_{\text{sw}}(\mathbf{s}) + \sum_{p=1}^{P} \Delta\boldsymbol{\vartheta}_p(u_p \mid \mathbf{s}) + \sum_{C \in \mathcal{E}_{\text{coupled}}} \Delta\boldsymbol{\vartheta}_C(\mathbf{u}_C \mid \mathbf{s})$$

#### 1.2.1 Outward-Checked Trust-Region Clip

`r[dsp.ctrl.op-n.trust-clip]`

Inside AFARS, the dense `z_head[0..8]` readout vector executes strictly linearly without nonlinear norm clipping so continuous SO(4)/SO(8) buyer-watermark gauge rotations stay algebraically closed across every $(\mathbf{s}, \mathbf{u}, t)$ point (`ref[sec.watermark.reciprocal-gauge]`). For bounded finite-precision vector narrowing and auxiliary 4-D norm certification (`trust_clip_outward_4d`), runtime preserves exact FTZ-immune binary32/binary64 conversion and outward-rounded norm verification using smallest positive normal binary32 regularization constant $\epsilon = 2^{-126}$ (`0x0080_0000`):

$$\rho^2 = \Vert\mathbf{z}\Vert_2^2, \qquad \mathbf{z} \leftarrow \mathbf{z} \cdot \min\left(1.0,\ \frac{\rho_{\max}}{\sqrt{\rho^2 + \epsilon}}\right)$$

FTZ-immune bit conversion widens subnormal `f32` inputs (`exp32 == 0`, `frac != 0`) into exact `f64` bit patterns via `leading = 31 - clz32(frac)`, `exponent64 = leading + 874`, and `fraction64 = (frac - (1 << leading)) << (52 - leading)`.

The inverse narrowing path handles subnormal targets (`exponent < -126`) by forming `mantissa = (1 << 52) | fraction64` and right-shifting by `shift = -exponent - 97` with ties-to-even rounding (flushing to signed zero when `shift > 53`) instead of relying on host DAZ/FTZ state.

Outward-rounded verification (`nextup` via bit increment on positive `f64`) forms upper energy bound $S = \mathrm{add}\text{-}\mathrm{up}(\epsilon, \sum_i x_i^2)$ with $\epsilon = 2^{-126}$ and target squared radius $R^2 = \rho_{\max}^2$. A scale $t \in [0, 1]$ with rounded outputs $v_i = \mathrm{RN}_{32}(x_i t)$ passes only when both $\mathrm{mul}\text{-}\mathrm{up}(\mathrm{mul}\text{-}\mathrm{up}(t, t), S) \le R^2$ and $\sum_i v_i^2 \le R^2$.

Six `f64` Newton steps seeded from $y_0 = 2^{-\lfloor (E_s + 2)/2 \rfloor}$, where $E_s = \lfloor \log_2 S \rfloor$ is the unbiased IEEE-754 binary64 exponent of $S$, yield fast candidate $t_{\text{fast}} = \min(1 - 2^{-20}, \rho_{\max} y_6 (1 - 2^{-20}))$, falling back to 32 bisection steps on boundary cases (`rel_err < 1.185e-6 * rho_max`).

#### 1.2.2 Static-Control Basis Skip, 0-ULP `DefaultOrigin` & Idle Zero-MAC Fast Exit

`r[dsp.ctrl.op-n.static-and-interior-fastpath]`

Control-bus ticking gates strictly on `is_dirty || ramp_chunks_remaining > 0 || has_internal_modulators`, yielding zero static control MACs when controls and modulators are idle (`REQ-6.1`, [ADR-0019](../../adr/0019-simd-kernel-architecture-and-realtime-execution-optimizations.md), [ADR-0030](../../adr/0030-sona-v5-seven-atom-interleaved-architecture.md)).

When `is_dirty == false`, `Op-N[Ctrl]` skips static `AFARS` evaluation and retains cached static target deltas and `z_head[0..8]` intact, stepping only active dynamic gates when modulators or ramp chunks remain active.

At the declared `DefaultOrigin` pose $(s_0, \mathbf{u}_0)$ , every switch matches `default_switch_opts` so zero switch rows fire, every 1D curve sits on `anchor_idx` where `y_knots_fp16[anchor_idx] === 0.0` at 0 ULP, and every vanishing-boundary 2D/3D clique vanishes identically, yielding exact `+0.0` across all active targets and `z_head[0..8]` with 0 ULP equivalence across tiers and after Lite stripping.

---

## 2. User-Definable Parametric Controls (`Range` & `Switch`)

### 2.1 Fixed Declared-Range Coordinate System & Safe-Interval Clamping

`r[dsp.ctrl.range.normalize-clamp]`

Ordered control clamping evaluates switches (`ctrl_kind == 1`) before dependent continuous controls (`ctrl_kind == 0`). For `ctrl_kind == 1`, loaders validate `lobatto_degree <= 15`, `active_options_mask != 0`, and `(u32(active_options_mask) >> (u32(lobatto_degree) + 1)) == 0`.

Switch clamping validates active option bitmasks (`lobatto_degree <= 15`, `active_options_mask != 0`, and upper mask bits zero) before resolving incoming raw switch values against the fallback chain below:

```text
if is_finite(raw) && floor(max(raw, 0.0) + 0.5) < 16 && (mask & (1 << u8(floor(max(raw, 0.0) + 0.5)))) != 0:
    opt = floor(max(raw, 0.0) + 0.5); return (opt, opt, false)
def_opt = is_finite(default_val) ? min(floor(max(default_val, 0.0) + 0.5), 15) : 0
safe_opt = ((mask & (1 << def_opt)) != 0) ? def_opt : (mask != 0 ? min(tzcnt(mask), 15) : 0)
return (f32(safe_opt), f32(safe_opt), true)
```

Dependent `ctrl_kind == 0` controls sanitize non-finite inputs via `clamp(default_val, eff_min, eff_max)` before normalizing against $x_{\min,p} < x_{\max,p}$:

$$u_p = \mathrm{clamp}\left(2.0 \frac{x_p - x_{\min,p}}{x_{\max,p} - x_{\min,p}} - 1.0,\ -1.0,\ +1.0\right)$$

To avoid subtraction cancellation on narrow intervals such as $2^{30}$ to $2^{30} + 128$, cold setup computes $d = x_{\max,p} - x_{\min,p}$ and $r = 1/d$ in `binary64` and stores `binary32` `(scale_norm, offset_norm)` in the Control Clamp Descriptor. Runtime then evaluates `clamp((x_clamped * scale_norm) + offset_norm, -1.0, +1.0)` directly in unfused IEEE-754 `binary32` (`FP_CONTRACT OFF`, error < 2^-24, zero runtime `binary64`), setting `was_clamped` on non-finite input or diffs > 1e-6.

#### 2.1.1 Binary32 Physical-Coordinate Bounds

`r[dsp.ctrl.range.f32-rank-bounds]`

Cold preparation intersects signed `f64` bounds onto the admissible ordered `f32` physical knob rank space (4,278,190,079 values with gradual underflow or 4,261,412,865 under FTZ/DAZ, mapping signed zeros to +0.0) using at most 32 binary-search comparisons on `[L, U - 1]` and snapping out-of-range finite requests inward toward zero.

---

### 2.2 Cardinality-Bounded Node-Anchored Newton/Lobatto Basis

`r[dsp.ctrl.basis.lobatto]`

For each continuous control $p$ with $K_p \in \lbrace 2, \dots, 5 \rbrace$ ordered normalized knot coordinates $\kappa_{p,0} < \dots < \kappa_{p,K_p-1}$ (`knots_norm[0..5]`) containing the algebraically shifted origin `anchor_idx` where $\kappa_{p,\text{anchor}} = u_{p,0}$, segment $j$ maps $t = (u_p - \kappa_{p,j}) h_{p,j}^{-1} \in [0, 1]$ through a shared Möbius Padé-[1/1] warp weight $w_{p,j} > 0$ (`pade_w_fp16[j]`) using one `recip_nr3_pos_f32` call per active knob:

$$\tilde{t}_{\text{lo}}(t) = (w_{p,j} t) \cdot \mathrm{recip}(1 - t + w_{p,j} t) \quad (0 < t \le 1/2), \qquad \tilde{t}_{\text{hi}}(t) = 1 - (1 - t) \cdot \mathrm{recip}(1 - t + w_{p,j} t) \quad (1/2 < t < 1)$$

With exact endpoint pins $\tilde{t}(t \le 0) = 0$ and $\tilde{t}(t \ge 1) = 1$, evaluating cubic Hermite polynomials $H_{00}(\tilde{t}), H_{10}(\tilde{t}), H_{01}(\tilde{t}), H_{11}(\tilde{t})$ with rescaled segment tangents $\tilde{m}_{j,0} = (h_j / w_{p,j}) s_j$ and $\tilde{m}_{j,1} = (h_j w_{p,j}) s_{j+1}$ reproduces exact MNA Sherman–Morrison `R_1 / (R_1 + R_2(u_p))` potentiometer dividers, guarantees 0 ULP exactness at both endpoints $t \in \lbrace 0, 1 \rbrace$ and anchor $\mathbf{u}_0$, preserves $C^1$ physical continuity across knots, and leaves $K_p = 1$ unmoved controls inactive at zero cost.

---

### 2.3 Unified Arena 0 `ControlBus` v5 Latent Scaling

`r[dsp.ctrl.accum.afars-scaling]`

All base control descriptors, the fixed 11,968 B (187 × 64 B) Arena 0 AFARS control table (magic `"AFV5"`), static base binary32 `W_ro[28]`, and per-strip cold binary16 `W_ro_head[8][2][28]` readout basis reside inside the exact SONA v5.0 tier arenas (`ARENA_TIER_BYTES = [15_552, 18_624, 24_320, 35_264] B`, 0 B hot L1D growth).

Sorting `target_ids[0..128]` monotonically by `owner_tier` (0 = Lite, 1 = Full, 2 = Pro, 3 = Ultra) via `tier_target_end[4]` lets AFARS evaluate switch, spline, clique, Quad-LFO Q0.192, and 1× D_0 CIC-16 bases purely from Tier-0 state. Clamping target dispatch to `slot < tier_target_end[active_tier]` guarantees 0 ULP lower-tier invariance under Ultra to Lite prefix stripping (`REQ-5.6`) without re-signing or altering `ARENA_TIER_BYTES`.

Each upper strip 1..7 carries its own `w_ro_head_fp16[8][2][28]` (896 B) inside Arenas 1..3 coupled to Arena 0's fixed-offset SO(8)-closed dense `z_head[0..8]` sub-block (3,408 B data + 16 B tail pad). Buyer watermarking applies exact continuous SO(4)/SO(8) gauge rotations across all tiers while preserving 4,720 live Tardos carriers (496 Role-B `z_head` slots with `anchor_idx` masked; [dnam_binary_format.md](../containers/dnam_binary_format.md)).

```text
+---------------------------------------------------------------------------------------------------+
| UNIFIED ARENA 0 CONTROLBUS v5 AFARS BINARY LAYOUT (11,968 B == 187 x 64 B, 1-Byte Aligned)        |
+---------------------------------------------------------------------------------------------------+
|  Byte Range      | Size    | Field & Exact Layout                                                 |
|  0..128          |   128 B | AFARS 128 B Header ("AFV5", flags, tier_target_end[4], counts,       |
|                  |         |   Quad-LFO Q0.192/Log-u8/brake, env_pade_den_fp16[4], switch mask &  |
|                  |         |   default_switch_opts[16], switch_ramp_frames, dyn_gate_base_fp16)   |
|  128..384        |   256 B | target_ids: [u16le; 128] (owner_tier:u2 | unit:u3 | param_lane:u11)  |
|  384..2,976      | 2,592 B | sw_rows: 9 switch records (9 x (32 B match + 128 fp16 deltas))       |
|  2,976..4,256    | 1,280 B | curves_1d: 20 Möbius 1D curve headers (20 x 64 B)                    |
|  4,256..7,328    | 3,072 B | terms_1d: 128 1D spline term records (128 x 24 B y/s fp16 knots)     |
|  7,328..7,584    |   256 B | cliques: 4 vanishing-boundary 2D/3D clique headers (4 x 64 B)        |
|  7,584..8,224    |   640 B | clique_terms: 32 clique term records (32 x 20 B 8-octant coeffs)     |
|  8,224..8,544    |   320 B | dyn_terms: 80 dynamic 12-ch routing edges (80 x 4 B)                 |
|  8,544..8,688    |   144 B | sw_z_head_fp16: [[u16le; 8]; 9]      (Fixed-Offset SO(8)-Closed &   |
|  8,688..11,248   | 2,560 B | curve1d_z_head_fp16: [[[u16le;8];10];16]  Tardos Role-B Dense        |
|  11,248..11,760  |   512 B | clique_z_head_fp16: [[[u16le;8];8];4]     z_head[0..8] Sub-Block:    |
|  11,760..11,952  |   192 B | dyn_z_head_fp16: [[u16le; 8]; 12]         3,408 B + 16 B _pad_64)    |
|  11,952..11,968  |    16 B | _pad_64: [u8; 16] (zeroed; exact 187 x 64 B alignment, 0 holes)      |
+---------------------------------------------------------------------------------------------------+
```

| Tier Slice | Active `AFARS` Target Prefix | `SO(4)`/`SO(8)` Buyer Gauge | Arena Location |
| :--- | :---: | :--- | :--- |
| Lite / Full / Pro / Ultra | `0..tier_target_end[t]` (`<= 128`) | Exact continuous orthogonal rotation on dense `z_head[0..8]` and per-strip `W_ro_head` | Unified Arena 0 (11,968 B, identical prefix across all tiers) |

---

### 2.4 Multi-Option Switch Contributors & Deterministic Basis Realization

#### 2.4.1 Multi-Option Switch Inclusion-Exclusion Rows & Inline Conditional Slots

`r[dsp.ctrl.switch.option-contributors]`

Discrete switches evaluate directly through up to 9 fixed AFARS switch inclusion-exclusion rows (32 B `match_mask`/`match_opts[16]` + 128 binary16 target deltas = 288 B/row) plus matching `sw_z_head_fp16[0..9]` rows, with zero smooth simplex competition ([unified Arena 0 ControlBus profile](../containers/dnam_binary_format.md#unified-arena-0-controlbus-profile)).

Each 64-byte Control Clamp Descriptor directly embeds up to 3 inline 8-byte conditional clamp slots (24 B inline at descriptor bytes 40..64: `switch_ctrl_idx`, `switch_opt_idx`, `rule_op`, `bound_val`), with zero external conditional-clamp rule tables, failing closed at container compilation if a control requires more than 3 rules.

Single-switch marginal rows (`popcount(match_mask) == 1`) store exact single-switch shifts $\Delta_{\text{sw},p}(s_p)$, while multi-switch rows (`popcount(match_mask) >= 2`) store vanishing-boundary interaction residuals $\Delta_{\text{sw},\lbrace p,q \rbrace}(s_p, s_q)$ that vanish when either switch returns to its default. One branchless bitmask loop sums every matching row:

```text
for row in sw_rows[0..num_sw_rows]:
    if row.match_mask != 0 && all_bits_match(active_switch_opts, row.match_mask, row.match_opts):
        for slot in 0..tier_target_end[active_tier]:
            delta_stat[slot] += fp16_to_f32(row.deltas_fp16[slot])
        for mode in 0..8:
            z_head_stat[mode] += fp16_to_f32(sw_z_head_fp16[row_idx][mode])
```

Observed switch tuples reproduce exact solved states at 0 ULP; unobserved multi-switch combinations fall back smoothly to the additive marginal sum $\Delta_{\text{sw},1}(s_1) + \Delta_{\text{sw},2}(s_2)$ guarded by `ConditionalClampRule` and optional 2-switch safety-clamping residual rows that pull strictly the unobserved combination inside $[L_m, U_m]$ while leaving observed single switches unchanged at 0 ULP.

All `P` 64-byte Control Clamp Descriptors reside in binary container `shared_controls` (`num_controls * 64` bytes with zeroed `shared_extent` in Region 4 when `dbin_prefix_bytes > 0`, or inside Region 4 otherwise), while stripped Lite containers retain the full Arena 0 `AFARS` tables and `W_ro_head`.

#### 2.4.2 Conditional Batch Safety

`r[dsp.ctrl.switch.conditional-batch]`

Preset and batch updates validate all affected controls atomically to keep delay crossfades and disjoint switch ranges stable:

1. Whole-candidate evaluation: partial presets restore signed defaults for omitted controls, apply new assignments, update `[CLAMP-SWITCH]` masks, and intersect active conditional rules ([conditional control rules](../containers/dnam_binary_format.md#conditional-control-rules)).
2. Fade-endpoint protection: defer or reject batches whose new safety bounds invalidate an active delay crossfade endpoint.
3. Disjoint-interval two-path blend: when a switch moves a dependent control between disjoint safe intervals, crossfade isolated old and new paths linearly without cross-feeding states.
4. Click-free switch micro-ramp: discrete switch toggles ramp affected targets smoothly over `switch_ramp_frames` (16..64 host frames) instead of single-sample steps.

#### 2.4.3 Functional-ANOVA 2D/3D Coupled Cliques & Dense `z_head[0..8]` Readout Coupling

`r[dsp.ctrl.accum.anova-fm]`

$$\Delta\boldsymbol{\vartheta}_C(\mathbf{u}_C \mid \mathbf{s}) = \sum_{\sigma \in \lbrace -, + \rbrace^{|C|}} \mathbf{w}_{C,\sigma} \prod_{p \in C} \tilde{u}_{p}^{\sigma_p}, \qquad \tilde{u}_p^{\pm} \in [0, 1]$$

Up to 4 vanishing-boundary 2D/3D coupled cliques (`cliques[0..4]`, `clique_terms[0..32]`, and `clique_z_head_fp16[0..4]`) model verified multi-knob circuit loading (such as passive RC tone-stack interaction or filter sensitivity-by-resonance coupling) using anchored Möbius-warped half-axis basis functions $\tilde{u}_p^{\pm}$ that vanish identically whenever any $u_p \in C$ equals its anchor.

Because the signed-quadrant/octant products are mutually exclusive across octants and vanish on every coordinate axis, fitting 2D/3D coupled cliques preserves the anchor state and every 1D knob sweep at 0 ULP. Dense `z_head[0..8]` contracts identically across all four `AFARS` levels (`sw_z_head_fp16`, `curve1d_z_head_fp16`, `clique_z_head_fp16`, and `dyn_z_head_fp16`) against per-strip cold `fp16` `W_ro_head[8][2][28]`.

#### 2.4.4 Exact Zero-Anchored Origin Invariance (0-ULP `DefaultOrigin`)

`r[dsp.ctrl.accum.exact-int]`

Algebraic origin centering shifts every active `AFARS` table to the declared `DefaultOrigin` pose $(s_0, \mathbf{u}_0)$ so closed sweeps back to $(s_0, \mathbf{u}_0)$ accumulate zero floating-point drift:

- At $\mathbf{u}_0$, every switch matches `default_switch_opts` so zero `sw_rows` trigger, every 1D curve lands on `anchor_idx` with `y_knots_fp16[anchor_idx] === 0.0` at 0 ULP, and every clique half-axis coordinate equals `+0.0`.
- Evaluating all static `AFARS` levels in unfused binary32 (`FP_CONTRACT OFF`) yields exact `+0.0` deltas at $\mathbf{u}_0$ and exits with zero static MACs whenever controls are idle.

---

## 3. Autonomous Signal-Driven Modulators & Bilinear Dynamic Gate

`r[dsp.ctrl.modulators.dynamic]`

Every 3 kHz control boundary combines `Op-M[Ctrl]` and `Op-N[Ctrl]` into the 12-channel dynamic basis $\mathbf{m}(t) = [q_{\text{lfo}}[0..8], \tilde{e}[0..4]]^\top$: four skewed Quad-LFO quadrature pairs `q_lfo` plus four 16-sample CIC-boxcar `D_0` detector envelopes saturated without division via $\tilde{e}_b = e_b \cdot \mathrm{recip}(1.0 + d_{\text{env},b} e_b)$ (`recip_nr3_pos_f32` with `env_pade_den_fp16[0..4]`).

First-class `AFARS` targets `LFO_RATE_DELTA[0..4]`, `LFO_SKEW_DELTA[0..4]`, and `DYN_GATE_CH[0..12]` form bilinear `knob/switch × modulator` amplitudes $a_c(t) = (w_{\text{dyn,base},c} + \Delta\vartheta^{\text{stat}}_{\text{gate},c}(\mathbf{s}, \mathbf{u})) \cdot m_c(t)$ projected through up to 80 sparse `dyn_terms` edges plus the 12 × 8 `dyn_z_head_fp16` block into the active targets and `z_head[0..8]`.

Cold init and reset zero `lfo_phases_q192`, `rate_delta_state[0..4]`, and `env_states`, set `lfo_phasors` to unity cosine identity, evaluate static `AFARS` dispatch with `q_env` zeroed, snap current targets, and pre-fill any Master 4-slot cold control delay ring with the snapped core snapshot for 100% deterministic execution across `Live` and `Master` render modes.

### 3.1 Operator Parameter Dispatch Matrix & Sensitivity Laws

`r[dsp.ctrl.dispatch.matrix]`

Every tier evaluates the unified Arena 0 AFARS control table (11,968 B) over its tier-sorted target directory (`target_ids[0..tier_target_end[active_tier]]`) and fixed-offset dense `z_head[0..8]` block to emit unaliased 4-frame micro-ramped natural-coordinate physical deltas across every strip, pooled bus, and modulator degree of freedom.

Each 16-bit `AfarsTargetId` packs `(owner_tier: u2 | unit: u3 | param_lane: u11)` and directly addresses one physical parameter without stage/lane collisions. Containers with zero active `AFARS` entries emit `+0.0` across all targets and `z_head[0..8]`, keeping deterministic 0 ULP `DefaultOrigin` pass-through ([dnam_binary_format.md](../containers/dnam_binary_format.md)).

Non-recursive send safety is enforced structurally by $S_{\text{ret}\to\text{send}} = 0$ in the host-shell patchbay, while all active `AFARS` targets and `z_head[0..8]` update once per 4-frame microchunk (`alpha_chunk = 4 / K_ctrl = 0.25`, [§3.2](#32-division-free-linear-micro-ramping)).

| `AfarsTargetId` Family | Target Operator | Unaliased Physical Modulation Parameter & Domain |
| :--- | :--- | :--- |
| Pre-Clip `L_0..L_3` & Post-`S_3` Modal `L_4..L_5` | Per-Strip, Per-Stage, Per-Lane `TPT-SVF` | Independent `log2_fc` (`[-4.0, +4.0]` oct), `k` (`[0.01, 8.0]`), `L_1..L_5.{env_w_g, env_w_k}`, and `L_0..L_5.p_w_g` (pre-clip `L_0..L_3` strictly decoupled from post-`S_3` modal `L_4, L_5`) |
| Nonlinear `S_0..S_3` | Per-Strip, Per-Cell Waveshaper | Independent `log2_drive` (`[-3.0, +3.0]` oct), single-lane odd-parity `g_even`, `wf_mix` (`[0.0, 1.0]`), and delay-matched `lin_mix` (`[0.0, 1.0]`) |
| Ballistic `D_0..D_3` | Front `D_0` & Per-Strip Dynamic Cells | Independent `vca_slope`, `vca_threshold`, single-lane odd-parity `b_dyn` & `beta_signed`, `sense_vca_log_bias_delta` (`[-5.0, +4.0]` oct), plus `log2_tau_atk` / `log2_tau_rel` hoisted at 3 kHz with 0 FDIV and 0 math libraries |
| Readout, Strip Gains & Dry Blend | `g_strip[0..8]`, `G_di[0..2]`, `slot31_lr`, `z_head[0..8]` | Exponential `log2_g_strip[0..8]` (`2^delta` multiplicative composition), modulatable `G_di[0..2]` dry/clean blend, differential `slot31_lr` stereo quadrature AM, and dense `SO(8)`-closed `z_head[0..8]` |
| Strip-Highway Ingress | Causal Inter-Tier & `v_T` Return | `highway_intertier_gain_mod` and `highway_vt_return_mod` in `[-1.5, +1.5]` octaves (`exp2_signed_oct_f32`) |
| Unified 1× `T` Reflections | `[16, 32, 48, 64]` Continuous-Lag Taps | Per-tap short-lag reflection gains and reflection damping (`op_t_refl_gain_mod` + individual early-reflection weights) |
| Pooled `Op-T` Quads (`op_t_q[0..16]`) | `[1, 2, 3, 4]` Modulated/Feedback Quads | `delay_oct` (`[-3.0, +3.0]` oct, `tau >= floor`), bipolar `g_loop` (`[-0.9990, +0.9990]`), `fb_psi` (`[-pi, +pi]`), `wet_scale`, `freeze_mix` (`[0.0, 1.0]`), `ramp_rate_hz` (`[-64.0, +64.0]`), `lfo_rate_hz` (`[0.0, 16.0]`), `lfo_depth_oct` (`[-4.0, +4.0]`), `damp_pole` (`[0.0, 0.99995]`), `input_gain_oct`, `window_depth`, and `allpass_g` (`[-0.75, +0.75]`) |
| Pooled `Q` & `P` Buses | Bitcrusher/ZOH & Crossbar Phasors | `gamma_bc` (`[0.0, 1.0]`), `zoh_hold_depth` (`[0.0, 0.9999]`), `beta_q` (`[0.0, 16.0]`), and `op_p_phasor_rate_oct` (`[-4.0, +4.0]` oct) |
| Dynamic Control Bus | Quad-LFO & 12-Ch Bilinear Gate | `LFO_RATE_DELTA[0..4]`, `LFO_SKEW_DELTA[0..4]`, and `DYN_GATE_CH[0..12]` (`knob/switch × modulator` depth gates) |

#### 3.1.1 Unaliased Natural-Coordinate Hydration & `SO(8)`-Closed `W_ro_head` Readout Laws

`r[dsp.ctrl.dispatch.modulation-laws]`

At every 4-frame control tick, the Arena 0 AFARS table hydrates each active `AfarsTargetId` (`0..tier_target_end[active_tier]`) directly into the immutable-base hot strip and bus registers with zero FDIV, zero FSQRT, zero math libraries, and 0 B extra 48 kHz hot L1D state while preserving exact SO(4)/SO(8) buyer-watermark closure on `z_head[0..8]` and `W_ro_head[8][2][28]`.

Each strip stores static base binary32 `W_ro[28]` coupled with cold binary16 `W_ro_head[8][2][28]` unpacked into stereo accumulators. For sign-odd single-lane strip parameters (`D_c.b_dyn`, `D_c.beta_signed`, `S_c.g_even`), `AfarsTargetId` enforces single-lane addressing so 0 ULP signed-permutation lane flips toggle the sign bit of the corresponding AFARS coefficients (`0x8000`) with exact 0 ULP parity ([op_n_paralru_and_polyadaa.md §4](op_n_paralru_and_polyadaa.md#4-seven-atom-interleaved-strip-stack-tpt-svf-contractive-m-ballistic-d--static-s)).

| Hydration Law | Exact Zero-FDIV 3 kHz Combining Equation (`FP_CONTRACT OFF`) |
| :--- | :--- |
| Strip `L_0..L_5` Cutoff, `k` & LTV | `fc_eff = fc_base * exp2_signed_oct_f32(clamp(log2_fc_delta, -4.0, 4.0))` followed by zero-FDIV/zero-libm bilinear prewarp `g_eff = prewarp_fc_at_core_rate(fc_eff, f_s_core_hz, inv_fs)`; `k_eff = clamp(k_base + k_delta, 0.01, 8.0)`; independent `L_1..L_5.{env_w_g, env_w_k}` and `L_0..L_5.p_w_g` additive updates (`L_0` holds `env_w_g == 0`, `env_w_k == 0`) |
| Strip `D_0..D_3` ZOH Ballistics & VCA | Retime modulated `log2_tau_atk` / `log2_tau_rel` via `alpha = exp2_signed_oct_f32((-LOG2_E * base_tau_inv_hz * inv_fs_core * exp2_signed_oct_f32(-tau_oct)).clamp(-24.0, 0.0))` (0 FDIV, 0 math libraries) and refresh `vca_active_mask`, `lin_bypass_mask`, and `mono_eligible` |
| Strip `S_0..S_3` & Exponential `log2_g_strip` | `drive_eff = drive_base * exp2_signed_oct_f32(clamp(log2_drive, -3.0, 3.0))`; multiplicative strip gain `g_strip_eff[s] = g_strip_base[s] * exp2_signed_oct_f32(clamp(log2_g_strip[s], -6.0, +4.0))` so serial cascades compose as exact addition `2^(a + b)` |
| `G_di[0..2]`, `slot31_lr` & 1× `T` Reflections | Direct clamped additive updates to `g_di_lr`, `slot31_lr_gain_fp16`, and per-tap `t_refl_gain_eff_fp16` / damping without interfering with `Op-P` or `phasor` paths |
| `Op-T` Quads (`op_t_q[0..16]`) | Per-quad `q`: `delay_samples[q][l] * exp2_clamped5(clamp(delay_oct[q], -3.0, 3.0)) + lfo + ramp` clamped to `[tau_floor, max_tau]`; `g_loop = clamp(base_g[q] + g_loop_delta[q], -0.9990, +0.9990)`; `mu_freeze = clamp(base_freeze[q] + freeze_delta[q], 0.0, 1.0)` |
| Dense `z_head[0..8]` & `W_ro_head` | Linear `z_head[0..8]` (no nonlinear norm clip) contracts against each retained strip's `w_ro_head_fp16[8][2][28]`, satisfying `(Q z_head)^T (Q W_ro_head) === z_head^T W_ro_head` across all `(s, u, t)` for any `Q` in `SO(8)` |

#### 3.1.2 `ControlBus` v5 Anchored Functional-ANOVA Rational-Simplicial (`AFARS`) Pipeline

`r[dsp.ctrl.afars.rational-and-cliques]`

Inside the fixed 11,968 B (187 × 64 B) Arena 0 AFARS payload, `ControlBus` v5 evaluates five deterministic steps on active control ticks with zero static MACs when idle:

- **Level 1 (Exact ANOVA Switch Strata):** Branchless bitmask accumulation over up to 9 `sw_rows` and `sw_z_head_fp16` (1-switch marginals plus multi-switch interaction/safety residuals), reproducing observed switch tuples at 0 ULP.
- **Level 2 (Disjoint 1D Möbius Padé-[1/1] Splines):** Evaluates up to 20 curves (`curves_1d`, `terms_1d`, `curve1d_z_head_fp16`) via one `recip_nr3_pos_f32` per active knob (0 FDIV), shared `w_j > 0`, and 4-wide SIMD dots.
- **Level 3 (Vanishing-Boundary 2D/3D Cliques):** Evaluates up to 4 verified coupled cliques (`cliques`, `clique_terms[0..32]`, and `clique_z_head_fp16[0..4]`) whose anchored half-axis products vanish on every coordinate axis.
- **Level 4 (Bilinear Dynamic Gate, Quad-LFO & TSYN):** Steps 4 oscillators with inertia, brake, LFO-FM, and TSYN, saturates D_0 CIC-16 via `recip_nr3_pos_f32`, and accumulates up to 80 `dyn_terms` plus 12 × 8 `dyn_z_head_fp16`.
- **Level 5 (4-Frame Micro-Ramp & Zero-Cost Idle):** Clamps active targets (`0..tier_target_end[active_tier]`), micro-ramps at `alpha_chunk = 0.25` (16..64 frames on switch toggle), and skips at 0 MACs when idle.

For each active 1D curve $p$ on segment $j$ with local coordinate $t = (u_p - \kappa_j) h_j^{-1} \in [0, 1]$, shared weight $w_j > 0$, warped coordinate $\tilde{t} \in [0, 1]$, and cubic Hermite basis $H_{00}, H_{10}, H_{01}, H_{11}$ evaluated at $\tilde{t}$, every target term and dense `z_head` mode evaluates identically:

$$y_m(t) = H_{00}(\tilde{t}) y_{m,j} + H_{10}(\tilde{t}) \Big(\frac{h_j}{w_j} s_{m,j}\Big) + H_{01}(\tilde{t}) y_{m,j+1} + H_{11}(\tilde{t}) \big(h_j w_j s_{m,j+1}\big)$$

Because every target and every `z_head[0..8]` coordinate shares the exact segment warp $w_j$ (`pade_w_fp16[j]`) and `h_div_w_fp16[j]`, rotating `y_knots` and `s_knots` by $Q \in SO(8)$ preserves $\frac{d}{du}(Q\mathbf{z}) = Q\mathbf{z}'$ algebraically everywhere on $[-1, +1]^P$.

#### 3.1.3 Global Bernstein Convex-Box BIBO Stability

`r[dsp.ctrl.afars.bibo-convex-hull]`

To certify global BIBO, Lyapunov, $\mathcal{H}_2$, and Zero-DC stability across $\mathcal{S} \times [-1, +1]^P$ in under 1.5 µs without exponential corner sampling, heap allocation, `FDIV`, or `FSQRT`, the Arena 0 AFARS verifier converts each Möbius-warped 1D cubic Hermite segment into its four exact cubic Bernstein control points over $\tilde{t} \in [0, 1]$ in 4 scalar operations:

$$b_0 = y_j, \qquad b_1 = y_j + \frac{1}{3}\Big(\frac{h_j}{w_j}\Big) s_j, \qquad b_2 = y_{j+1} - \frac{1}{3}(h_j w_j) s_{j+1}, \qquad b_3 = y_{j+1}$$

Because cubic Bernstein polynomials form a non-negative partition of unity with $B_{k,3}(\tilde{t}) \ge 0$ and $\sum_{k=0}^3 B_{k,3}(\tilde{t}) \equiv 1$ for all $\tilde{t} \in [0, 1]$, every segment obeys $y(t) \in [\min_k b_k, \max_k b_k]$ unconditionally across all $t \in [0, 1]$.

Each vanishing-boundary 2D/3D clique has mutually exclusive octant products in $[0, 1]$, giving exact $O(1)$ global bounds $[\min(0, \min_\sigma w_\sigma), \max(0, \max_\sigma w_\sigma)]$. Combining switch tuple bounds (under `ConditionalClampRule` effective bounds), 1D Bernstein envelopes, clique envelopes, and `L1` 12-channel dynamic excursion bounds certifies every target against its physical interval $[L_m, U_m]$ in under 1.5 µs (`REQ-7.2`).

#### 3.1.4 Tier-Sorted Unaliased Addressing & Sparse Dynamic Routing

`r[dsp.ctrl.dispatch.per-block-svf-and-slots]`

All AFARS target slots (`0..num_targets <= 128`) are strictly unaliased and sorted monotonically by `owner_tier` (0..3), with `tier_target_end[4]` bounding the active prefix per tier (Lite executes `0..tier_target_end[0]`, Full `0..tier_target_end[1]`, Pro `0..tier_target_end[2]`, and Ultra `0..tier_target_end[3]`).

Pre-clip stages `L_0..L_3` and post-`S_3` modal stages `L_4, L_5` carry distinct `AfarsTargetId` addresses per strip, stage, and lane, eliminating cross-stage parameter collisions across all 8 strips ([ADR-0030](../../adr/0030-sona-v5-seven-atom-interleaved-architecture.md)).

Dynamic modulation routes through up to 80 sparse `(target_slot, dyn_ch, weight_fp16)` edges (`dyn_terms`) plus the 12 × 8 `dyn_z_head_fp16` block, skipping any edge with `target_slot >= tier_target_end[active_tier]` or inactive modulator bits so Lite stripping preserves exact 0 ULP lower-tier invariance (`REQ-5.6`).

---

### 3.2 Division-Free Linear Micro-Ramping

`r[dsp.ctrl.dispatch.micro-ramp]`

Across all sample rates, `ControlBus` v5 aligns its control decimation stride to 4-frame microchunk boundaries via $K_{\text{ctrl}}(f_{s,\text{vm}}) = 4 \cdot \max(2, \mathrm{round}(f_{s,\text{vm}} / 12{,}000.0))$ (`K_ctrl(44.1 kHz) = K_ctrl(48 kHz) = 16`, `gcd(16, 4) = 4`, zero discarded steps, zero scalar peeling, and zero 196 Hz beat jitter). Cold setup computes $\alpha_{\text{chunk}}(f_{s,\text{vm}}) = \mathrm{clamp}(4.0 / K_{\text{ctrl}}(f_{s,\text{vm}}), 0.0, 1.0)$ (0.25 at 44.1/48 kHz):

$$\Delta\boldsymbol{\theta}_{\text{chunk}}[k] = \big(\boldsymbol{\theta}_{\text{target}}[k+1] - \boldsymbol{\theta}_{\text{curr}}[k]\big) \cdot \alpha_{\text{chunk}}, \qquad \boldsymbol{\theta}_{\text{curr}}[c+1] = \boldsymbol{\theta}_{\text{curr}}[c] + \Delta\boldsymbol{\theta}_{\text{chunk}}[k]$$

Once per 4-frame microchunk (`(sample_tick & 3) == 0`), `ControlBus` advances all active ramped targets (`0..tier_target_end[active_tier]`) and dense `z_head[0..8]` and snaps when `ctrl_sub_counter + 4 >= K_ctrl` (extending switch-toggle ramps across `switch_ramp_frames` in 16..64 frames). Recursive slews update at control boundaries, while exponential `log2_g_strip` and `slot31_lr` scale directly without rewriting inter-stage tiles.

#### 3.2.1 Sparse Fast-Path, 4-Frame Micro-Ramp & Master Snapshot Delay

`r[dsp.ctrl.dispatch.sparse-and-active-ramps]`

When `is_dirty == false && ramp_chunks_remaining == 0 && !has_internal_modulators`, control evaluation exits immediately with zero static MACs.

Active ticks accumulate only active `AFARS` terms (`0..tier_target_end[active_tier]`) and `z_head[0..8]` deterministically in 4-lane SIMD vectors ([ADR-0019](../../adr/0019-simd-kernel-architecture-and-realtime-execution-optimizations.md)), yielding identical trajectories in streaming and offline render.

In Master mode (4× core oversampling at 44.1–96 kHz), a cold microchunk delay ring delays core-bound snapshots (`L_0..L_5` cutoff updates) by `delta_D_up` host samples to align with the Master `HB63+z^-1+HB23` upsampler group delay (`PDC = 38/32/3` Master vs `20/20/3` Live, 0 slots in Live mode or 352.8–384 kHz bypass, pre-filled at cold init/reset without audio-thread allocations).

---

## 4. Control-Space Calibration: Order-Statistic Optimal Transport & Physical Variance Gating

`r[dsp.ctrl.calib.variance-gating]`

Before multi-setting control solves, optimal-transport sorting aligns delay times $\tau_{0,m}$ and canonical intra-stage lane cutoffs (`log2_fc[s][0] < ... < log2_fc[s][3]`) on the shared board $\Theta_{\text{board}}$ to prevent double-echo crossfading or lane permutation, while physical variance gating zeroes delay-shift targets whenever their population variance falls below 0.2 samples² across solved knots. Calibration remains 100% heuristic-free without inspecting English control names (`REQ-1.6`, `REQ-1.9`), allowing sustained hardware actuators to calibrate directly onto `op_t_freeze_mix` targets without special freeze control roles:

| Calibration Role (`role`) | Control Type | Physical & Audit Behavior |
| :--- | :---: | :--- |
| `"delay_time_ms"` | `range` | Maps `[v_min, v_mid, v_max]` delay anchors in ms for 12-subdivision Tempo Sync |
| `"lfo_rate_hz"` | `range` | Maps modulation oscillator rate in Hz for Tempo Sync |
| `"feedback"` / `"mix"` / `"crossover_hz"` | `range` | Loop feedback, dry/wet blend, or crossover cutoff |
| `"stereo_mode"` / `"stereo_width"` | `switch` / `range` | Stereo routing selector or width calibration |
| `"grain_size_ms"` / `"grain_pitch_semitones"` / `"grain_spray"` | `range` | Granular duration, ±24 st pitch shift, and spray jitter |

---

## 5. Strict Zero-`FDIV`, Zero-`FSQRT` & Zero Standard-Math-Library Verification

### 5.1 Pitch-Ratio and Time-Warp Profile

`r[dsp.ctrl.math.pitch-profile]`

For finite `f32` semitone shift $p \in [-24, 24]$, widen $p$ to `f64`, multiply by `0x3FAD9303FEA2F7EA` equal to $\ln(2)/12$, and evaluate degree-14 Horner Taylor series $d = x \sum_{j=1}^{14} x^{j-1}/j!$ in `RNE` `f64`:

$$R = \mathrm{RNE}_{f32}(1 + d), \qquad \nu = \mathrm{RNE}_{f32}(-d)$$

Computing $\nu$ directly from $-d$ rather than $1 - R$ preserves tiny warps (`ratio_err < 6.2e-8`, `warp_err < 1.2e-7`, exact at -24, -12, 0, +12, +24 st).

### 5.2 Monotone `f32` Log-Envelope Lookup Profile

`r[dsp.ctrl.math.log2-lut]`

The 129-entry read-only `f32` lookup table $T_j = \mathrm{RNE}_{f32}(\log_2(1 + j/128))$ (516 B, SHA-256 `4d0d7c0ec194dd9d761bfe2982ca4847001f333c58a3f12f423ed2053de3a5f1`) decomposes positive finite $x = 2^E(1 + m/2^{23})$ with subnormal normalization into $j = m \gg 16$ and $a = \mathrm{f32}(m \mathbin{\mathrm{and}} \text{0xFFFF}) \cdot 2^{-16}$ (`error < 1.9e-5`):

$$d = \mathrm{RNE}_{f32}(T_{j+1} - T_j), \qquad p = \min\Big(T_{j+1},\ \mathrm{RNE}_{f32}\big(T_j + \mathrm{RNE}_{f32}(a d)\big)\Big), \qquad \widehat{\log_2(x)} = \mathrm{RNE}_{f32}(E + p)$$

---

## 6. Architectural Memory & Compute Ledgers

`r[dsp.ctrl.ledger.memory-compute]`

```text
+---------------------------------------------------------------------------------------------------+
| UNIFIED ARENA 0 CONTROLBUS v5 (AFARS), TSYN & PULLBACK CAPSULE LEDGER (11,968 B == 187 x 64 B)    |
+---------------------------------------------------------------------------------------------------+
|  .dnam-bin Prefix (64 B-Aligned Ahead of Arena 0; Embedded Verbatim at dbin_offset when in .dnam): |
|    • shared_controls (P * 64 B Descriptors w/ 3x8 B Inline Cond Rules)                            |
|    • "TSYN" Pure-Binary Tempo Array (40 B x tsyn_count)                                           |
|  Buyer Gauge & Readout Coupling (Arena 0 Fixed-Offset Dense z_head Sub-Block, 3,408 B + 16 B Pad):|
|    • sw_z_head_fp16 (144 B) + curve1d_z_head_fp16 (2,560 B) + clique_z_head_fp16 (512 B)          |
|      + dyn_z_head_fp16 (192 B) -> per-strip cold fp16 W_ro_head[8][2][28] (exact SO(8) closure)   |
|  Unified Arena 0 AFARS Tables (8,544 B Functional-ANOVA Core, 0 Static MACs When Idle):           |
|    • AFARS 128 B Header ("AFV5", 128 B) + target_ids[128] (256 B, sorted by owner_tier)           |
|    • 9 ANOVA Switch Rows (2,592 B) + 20 Möbius 1D Curves & 128 Terms (4,352 B, 1 recip_nr3/knob)  |
|    • 4 Vanishing-Boundary 2D/3D Cliques & 32 Terms (896 B) + 80 Dynamic 12-Ch Edges (320 B)       |
+---------------------------------------------------------------------------------------------------+
```

---

## 7. Host, MIDI, and Tap Tempo Synchronization (`REQ-2.5`)

`r[dsp.tempo.subdivisions]`

Tempo sync locks Op-T delay taps, granular windows, and Op-M LFOs (including Top-of-Frame 4-lane `Q0.32` carriers) across 20–400 BPM (144,000 down to 7,200 samples per quarter note at 48 kHz; 9 s dotted-half to 25 ms 1/16T) for DAW host transport, 24 PPQN MIDI clock (`0xF8`), and tap tempo over all 12 subdivisions.

Pure-binary virtual machine initialization reads tempo mappings strictly from the 64-byte-aligned `"TSYN"` table inside `.dnam-bin` (40 B × `tsyn_count` at `tsyn_offset` with `tsyn_len == tsyn_count * 40`), supporting multi-row switch-conditional physical anchors with zero JSON or string parsing:

| `"TSYN"` Offset | Bytes | LE Type | Field Name | Binary Validation & Runtime Invariant |
| :---: | :---: | :--- | :--- | :--- |
| 0..2 | 2 | `u16le` | `ctrl_idx` | Target control index `< num_controls` |
| 2..4 | 2 | `u16le` | `switch_ctrl_idx` | Conditioning switch control index when `has_switch_cond == 1` |
| 4..5 | 1 | `u8` | `switch_opt_idx` | Conditioning switch option index |
| 5..6 | 1 | `u8` | `has_switch_cond` | 0 = unconditional row, 1 = multi-row switch-conditional entry |
| 6..7 | 1 | `u8` | `mode` | Physical unit mode: 0 = `PeriodMs`, 1 = `FrequencyHz` (> 1 rejected) |
| 7..8 | 1 | `u8` | `default_subdiv` | Default rhythmic subdivision index (0..11) |
| 8..12 | 4 | `u32le` | `flags` | Bit 0: 0 = `OCTAVE_FOLD`, 1 = `CLAMP_ONLY` (`tempo_clamp_inward`); bits 1..31 strictly 0 |
| 12..16 | 4 | `f32le` | `div_ratio` | Precomputed rational subdivision ratio (finite > 0.0; fails closed otherwise) |
| 16..20 | 4 | `f32le` | `bpm_factor` | Finite unit scaling factor (finite > 0.0; fails closed otherwise) |
| 20..32 | 12 | `f32le[3]` | `lobatto_anchors` | Physical anchor values `[v_min, v_mid, v_max]` for binary inversion (all three finite; fails closed otherwise) |
| 32..36 | 4 | `f32le` | `declared_min` | Finite lower bound (`declared_min <= declared_max`; fails closed otherwise) |
| 36..40 | 4 | `f32le` | `declared_max` | Finite upper bound (`declared_min <= declared_max`; fails closed otherwise) |

Before binary inversion (§7.3), each active `"TSYN"` row converts host BPM (`bpm_safe = clamp(BPM, 20.0, 400.0)`) into raw target `t_raw` for `PeriodMs` (mode 0) or `FrequencyHz` (mode 1) via `rcp_nr6_f64` ([router_and_crossbar_topology.md §9.1](router_and_crossbar_topology.md#91-causal-crossbar-strip-tpt-svf--coupled-modal-conversion)), then bounds onto validated declared limits without `FDIV` or math libraries:

```text
// Zero-FDIV / Zero-libm TSYN Rate & Octave-Fold Evaluation (validated is_finite(declared_min, declared_max) && declared_min <= declared_max)
if mode == 0: t_raw = f32((60_000.0 * rcp_nr6_f64(f64(bpm_safe) * f64(bpm_factor))) * f64(div_ratio))
else:         t_raw = f32((f64(bpm_safe) * f64(bpm_factor)) * rcp_nr6_f64(60.0 * f64(div_ratio)))

if !is_finite(t_raw):
    t = declared_min;
else if (flags & 1) == 1 || !(t_raw > 1.0e-6 && declared_min > 1.0e-6 && declared_max > declared_min) { // CLAMP_ONLY or non-positive octave guard
    t = clamp(t_raw, declared_min, declared_max);
} else { // OCTAVE_FOLD (bit 0 == 0, bounded <= 16 octaves, 0 FDIV, 0 libm)
    t_fold = f64(t_raw);
    for _ in 0..16 {
        if t_fold > f64(declared_max)      { t_fold *= 0.5; }
        else if t_fold < f64(declared_min) { t_fold *= 2.0; }
        else                               { break; }
    }
    if !(f64(declared_min) <= t_fold && t_fold <= f64(declared_max)) {
        t_fold = f64(t_raw);
    }
    t = clamp(f32(t_fold), declared_min, declared_max);
}
```

| Subdivision Index | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Musical Subdivision | 1/2. | 1/2 | 1/2T | 1/4. | 1/4 | 1/4T | 1/8. | 1/8 | 1/8T | 1/16. | 1/16 | 1/16T |
| Period Ratio `r_sub` | 3/1 | 2/1 | 4/3 | 3/2 | 1/1 | 2/3 | 3/4 | 1/2 | 1/3 | 3/8 | 1/4 | 1/6 |
| Rate Ratio `r_sub^-1` | 1/3 | 1/2 | 3/4 | 2/3 | 1/1 | 3/2 | 4/3 | 2/1 | 3/1 | 8/3 | 4/1 | 6/1 |

### 7.1 Division-Free `Q32` Subdivision Target & `Q64` Beat Accumulator

`r[dsp.tempo.q64-q32-phase]`

A `u64` fractional beat, `u64` increment, and modulo-12 beat counter $N \bmod 12$ (`beat_mod12`) keep 24-hour drift under 4 ps at 120 BPM. For subdivision period ratio $(a_s, b_s)$ from `CANONICAL_SUBDIVISION_RATIOS` (`r_sub = a_s / b_s`), $Q = 2^{32}$, within-beat fraction $F = \lfloor f Q \rfloor$ (`within_beat_q32`), and phase offset $O = \lfloor \mathrm{frac}(\phi_0) Q \rfloor$:

$$q = \left(\left\lfloor \frac{b_s((N \bmod a_s)Q + F)}{a_s} \right\rfloor + O\right) \bmod Q$$

With `u64` product $P_{\text{u64}} = b_s ((N \bmod a_s) Q + F)$, low word $\ell = P_{\text{u64}} \mathbin{\mathrm{and}} \mathrm{0xFFFFFFFF}$, and remainder $r = (P_{\text{u64}} \gg 32) \bmod 3$ (`REM3_TABLE_24`), factors $a_s = 3$ avoid division via $p = r \cdot \mathtt{0x55555555} + (((\ell + r) \cdot \mathtt{0xAAAAAAAB}) \gg 33)$. Splitting quadrant `j = q >> 30` and residual `n = q & 0x3FFFFFFF` multiplies by `0x30C9_0FDB` for pure-32-bit `algebraic_unit_rotor_f32` ([op_m_modal_kautz.md §1.2.4](op_m_modal_kautz.md#124-q0192-control-lfo--4-lane-q032-crossbar-phasors), `err < 4e-7` rad).

Live `Q32`/`Q64` beat-phase locking propagates synchronously from this accumulator to `ControlBus` LFOs, `Op-T` LFOs and granular ramps, and `Op-P` `Q0.32` crossbar phasors, honoring `subdivision_override` cleanly even on bare `.dnam-bin` virtual machine loads.

### 7.2 Rate-Independent `Q64` Host-Frame Timebase & Event-Rate-Aware Tracker

`r[dsp.tempo.event-tracker]`

MIDI clock and tap arrivals carry timestamps from the monotonic `Q64` seconds counter with per-frame increment $\Delta_h = \mathrm{round}_{\text{even}}(2^{64}/f_h)$ and subframe steps $\mathrm{round}_{\text{even}}(j\Delta_h/4)$, tracking event period $P_p$ and event time $\hat t_p$ via rate-aware gain $g_p = 1 - e^{-P_{p-1}/\tau}$:

$$P_p = P_{p-1} + g_p\big((t_p - t_{p-1}) - P_{p-1}\big), \qquad \hat t_p = \hat t_{p-1} + P_{p-1} + g_p\big(t_p - \hat t_{p-1} - P_{p-1}\big)$$

### 7.3 Reachable Physical `f32` Calibration Inversion & Multi-Range Selection

`r[dsp.tempo.physical-inversion]`

Given target $t$ prepared via the deterministic `flags` rule (§7) and `[v_min, v_mid, v_max]` from `"TSYN"` `lobatto_anchors` on $u \in [-1, +1]$, inversion solves for normalized `u` using math-library-free `rcp_nr6_f64` and `sqrt_f64` ([router_and_crossbar_topology.md §9.1](router_and_crossbar_topology.md#91-causal-crossbar-strip-tpt-svf--coupled-modal-conversion)):

```text
lo = min(v_min, v_max); hi = max(v_min, v_max); ascending = (v_max >= v_min)
if t <= lo: u = ascending ? -1.0 : +1.0
else if t >= hi: u = ascending ? +1.0 : -1.0
else:
  c1 = 0.5 * (v_max - v_min); c2 = 0.5 * (v_max + v_min) - v_mid
  if |c2| <= 1e-7 * max(|c1|, 1.0):
    if |c1| <= 1e-12: u = 0.0
    else:
      inv_c1 = (c1 >= 0.0 ? 1.0 : -1.0) * rcp_nr6_f64(|c1|)
      u = clamp(f32((t - v_mid) * inv_c1), -1.0, +1.0)
  else:
    disc = max(0.0, c1 * c1 - 4.0 * c2 * (v_mid - t)); root = sqrt_f64(disc)
    inv_2c2 = (c2 >= 0.0 ? 1.0 : -1.0) * rcp_nr6_f64(|2.0 * c2|)
    r1 = (-c1 + root) * inv_2c2; r2 = (-c1 - root) * inv_2c2
    in1 = (-1.0001 <= r1 && r1 <= +1.0001); in2 = (-1.0001 <= r2 && r2 <= +1.0001)
    u = clamp(f32((in1 && !in2) ? r1 : ((in2 && !in1) ? r2 : (c1 >= 0.0 ? r1 : r2))), -1.0, +1.0)
```

Normalized `u` on `[-1.0, +1.0]` then maps deterministically to physical control input `x_phys = declared_min + 0.5 * (u + 1.0) * (declared_max - declared_min)` in unfused `binary32` (`FP_CONTRACT OFF`), which passes through the active conditional `ControlClampDescriptor` clamp (§2.1).

### 7.4 Co-Prime FDN Modal Ratios (`alpha_m = P_m / P_ref`)

`r[dsp.tempo.coprime-fdn]`

All 144 `(idx_L, idx_R)` stereo subdivision pairs retain distinct coprime delay ratios (`Theorem 7.3`).

### 7.5 Transport Start and In-Play Jump Policy

`r[dsp.tempo.transport-jump]`

| Transport Event | Required Phase & Delay Behavior |
| :--- | :--- |
| Start from Stop / Bounce Start | Initialize synchronized generators to `psi_s(P_0)` before frame 0 |
| `SmoothRelock` (Default Jump) | Apply shortest-arc phase slew (negative half-cycle tie) while keeping Op-T delay histories continuous |
| `ImmediatePhaseLock` | Snap generator phase to `psi_s(P_0)` at control boundary and micro-ramp via [§3.2](#32-division-free-linear-micro-ramping) |

### 7.6 Polyrhythmic Per-LFO Beat-Phase Locking

`r[dsp.tempo.polyrhythmic-lock]`

The host tempo lock state supports independent per-LFO rhythmic subdivisions `subdiv_idx[0..4]` gated by a 4-bit `lock_mask` (`bits 0..4`) across all four `ControlBus` oscillators ([ADR-0030](../../adr/0030-sona-v5-seven-atom-interleaved-architecture.md)).

At each `K_ctrl` control boundary, every oscillator with its `lock_mask` bit set locks its `lfo_phases_q192`, `lfo_phasors`, `lfo_phase_q32`, and `lfo_inc_vm_q32` directly from the host Q64 -> Q32 beat timebase at `subdiv_idx[j]`, propagating sample-accurate polyrhythmic phase automatically to every bound Op-T lane (`ref[dsp.op-t.lfo.lane-binding]`).
