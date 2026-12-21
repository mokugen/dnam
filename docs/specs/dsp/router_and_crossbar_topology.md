---
id: spec.dsp.router
title: "Pure 2×2 VM Boundary, Causal Crossbar, SONA Signal Graph & ZOH Rate Adaptation"
status: canonical
version: "5.0.0"
domain: dsp
rule_prefixes:
  - "r[dsp.router."
  - "r[dsp.crossbar."
  - "r[dsp.core."
  - "r[dsp.cabinet."
  - "r[dsp.tank."
  - "r[dsp.head."
  - "r[dsp.zoh."
requirements:
  - REQ-1.5
  - REQ-7.4
adrs:
  - ADR-0006
  - ADR-0019
  - ADR-0022
  - ADR-0026
  - ADR-0030
---

# Pure 2×2 VM Boundary, Causal Crossbar, SONA Signal Graph & ZOH Rate Adaptation

This specification defines the clean boundary between the outer Host-Shell 8-Port Patchbay (4CM, DirectDry WDW, host-rate parallel latency alignment tracking reported VM causal latency `PDC`, and M/S output width) and the SONA v5.0 pure 2-in / 2-out DSP virtual machine running unconditionally at host rate `f_{s,vm} == f_{s,host}`. Inside the VM, `D_0` front-end sensing (Unified Log-Knee VCA, Peak/RMS, 16-sample CIC, 4-frame block VCA) and optional pre-core pooled Q feed the Pure 2×2 Causal Strip-Highway (`Op-P` native `f_{s,core}` H1 + T1+ with decoupled gates, Q0.32 phasors, and top-of-frame `tau >= 4` `v_T` reads).

`CoreOversampler` (Live 2× `HB31_LIVE` + `DECIM47_LIVE` with PDC = 20/20/3, Master 4× `HB63+23` + `DECIM63_MASTER` + `Box2` with PDC = 38/32/3, plus 1× `SHARP3` at 352.8..384 kHz) wraps pooled P and the seven-atom interleaved `[L -> M -> D -> S] × 4 + [L_4 -> M_4 -> L_5]` strip stack (1, 2, 4, or 8 strips = 24, 48, 96, or 192 coupled biquads/ch and 28 readout features/strip across Lite, Full, Pro, and Ultra) inside a cache-compact active-hot working set (4,160 B <= 4,608 B Lite hot L1D, 65 CL, 14× = 56.88 KiB <= 64 KiB, zero cold spills).

It also specifies causal lower-triangular 3-source Strip-Highway ingress `(u_in, s_core_<t, v_T)` and the single unified 1× pooled temporal delay bus T: 16, 32, 48, or 64 continuous-lag damped reflection taps in `O(K)` MACs across 44.1..384 kHz, 1 to 4 modulated/feedback quads (convex `M_fb`, bipolar `g_loop`, `M_series`, ±64 Hz ramp, 3-phase B-spline, quadrature AM, unitary freeze), and 0, 8, 12, or 16 Schroeder FDN stages.

Rounding out the VM are `W_ro_head[8][2][28]` readout, the unified Arena 0 AFARS ControlBus v5 table (11,968 B, up to 128 tier-sorted unaliased targets + dense `z_head[0..8]`), and continuous-time Zero-Order Hold (ZOH) rate adaptation across 44.1–384 kHz.

For architectural background and derivations, see [sona_architecture.md](../architecture/sona_architecture.md), [REQ-7.4](../../requirements/system_goals_and_requirements.md), [ADR-0006](../../adr/0006-model-declared-delays-and-tank-feedback-guard.md), [ADR-0019](../../adr/0019-simd-kernel-architecture-and-realtime-execution-optimizations.md), [ADR-0022](../../adr/0022-sona-state-space-operator-and-webgpu-architecture.md), [ADR-0026](../../adr/0026-core-only-multirate-offline-and-crossbar-latency-invariance.md), and [ADR-0030](../../adr/0030-sona-v5-seven-atom-interleaved-architecture.md).

---

## 1. Signal Graph Overview

`r[dsp.router.signal-flow]`

```mermaid
flowchart TD
    subgraph ControlPlaneGroup ["3 kHz / 4-Frame Unified Arena 0 ControlBus v5 (AFARS, 11,968 B, 0 Static MACs)"]
        CtrlSrc["9 ANOVA Switch Rows + 20 Möbius Padé-[1/1] 1D Curves (128 Terms)"] --> OpN["4 Vanishing-Boundary 2D/3D Cliques (32 Terms) + < 1.5 us Bernstein BIBO"]
        EnvLfo["CIC-16 D_0 Detector q3 + Inertia/Brake/TSYN Quad-LFO q2 + 80 Bilinear Edges"] --> CtrlDispatch["4-Frame Micro-Ramp (K_ctrl = 16 @ 44.1/48 kHz, 16..64-Frame Switch Ramp)<br/>128 Tier-Sorted Unaliased Targets (tier_target_end[4]) + SO(8)-Closed Dense z_head[0..8]"]
        OpN --> CtrlDispatch
    end

    In0["Port In 0: Inst In L"] & In1["Port In 1: Inst In R"] --> PreRouter["Host-Shell Patchbay: Send & Normaling<br/>(Outside Pure 2x2 VM; Chained VM Instances)"]
    In2["Port In 2: FX Return L"] & In3["Port In 3: FX Return R / Aux Key"] --> DownRouter["Host-Shell Patchbay: Return & Align<br/>(Parallel Alignment & 4CM/WDW Routing)"]

    PreRouter --> Out0["Port Out 0: Send L<br/>(External Amp 1)"]
    PreRouter -->|"Dual-Amp Modes"| Out1["Port Out 1: Send R / WDW Dry"]
    DryTap["Outer WDW Dry Tap<br/>(DirectDry Aligned via PDC, 0 Internal VM State)"] -->|"WDW"| Out1

    PreRouter & DownRouter -->|"2x2 Stereo L/R"| Sense["D_0 Front-End Dynamic Atom & Optional Pre-Core Q @ f_s,vm<br/>• 1-Pole Ballistic/Signed-Flux Detector + Stereo Link + CIC-16 -> q3<br/>• Bidirectional 0-FDIV Log-Knee VCA + Optional 4-FMA Q Quantize/ZOH -> u_in"]
    Sense -.-> EnvLfo
    Sense -->|"CoreOversampler Up (Live 2x HB31_LIVE / Master 4x HB63+z^-1+HB23)"| Core["Pure 2x2 Causal Strip-Highway ([1,2,4,8] Strips: [L->M->D->S]x4 + [L_4->M_4->L_5])<br/>+ Native Op-P (H1 + T1+ + 4x Q0.32) @ f_s,core<br/>• 3-Source M/S Ingress: (u_in, frozen s_core_<t @ f_s,core, top-of-frame v_T @ tau >= 4)<br/>• 6 ZDF TPT-SVF L_0..L_5 + 5 Contractive M_0..M_4 + 4 Ballistic D + 4 AlgADAA1 S<br/>• 28 Features/Strip (8 L_2 + 8 L_4 + 12 L_5) -> f32 W_ro[28] + W_ro_head[8][2][28]"]
    Core -.->|"Frozen Lower-Tier s_core_<t @ f_s,core"| Core
    Core -->|"CoreOversampler Down (DECIM47_LIVE / DECIM63_MASTER / SHARP3, PDC: 20/20/3 or 38/32/3) -> y_strips"| Tank["Unified 1x Pooled Temporal Bus T @ f_s,vm<br/>• [16, 32, 48, 64] Continuous-Lag Damped Reflections (tau >= 1, O(K) MACs)<br/>• [1, 2, 3, 4] Modulated Quads (Convex M_fb, Bipolar g_loop, M_series, ±64 Hz Ramp, Freeze)<br/>• [0, 8, 12, 16] Schroeder FDN Stages -> y_T"]

    CtrlDispatch --> Sense & Core & Tank

    Core & Tank --> DirectOut["1x Output y = y_strips + y_T + G_di * u_pdc (+ Opt. Post-Core Q)<br/>• Slot 31 L/R, 64-fr Upper-Delta Upshift Ramp, eff_trim & ±1e9 Clamp -> Host-Shell Patchbay"]
    Tank -. "Top-of-Frame v_T (tau >= 4, Tier-Causal Quad q <= t(s), 0 Cycles if w_in_t == 0)" .-> Core
    DirectOut --> Out2["Port Out 2: Main L / WDW Wet L"]
    DirectOut --> Out3["Port Out 3: Main R / WDW Wet R"]
```

SONA v5.0 executes a two-rate pure 2-in / 2-out virtual machine loop locking perimeter stages unconditionally at host rate `f_{s,vm} == f_{s,host}` across all live and offline rendering modes (44.1–384 kHz, with continuous-lag 1× `T` reflections and Schroeder diffusers scaling smoothly through 384 kHz), wrapped externally by the 1× host-shell patchbay.

Rate ratios follow `rho_vm = 48_000.0 / f_{s,vm}` and 4-frame aligned `K_ctrl(f_{s,vm}) = 4 * max(2, round(f_{s,vm} / 12_000.0))` (16 at 44.1/48 kHz, gcd 4). All four tiers run `CoreOversampler` with `M_core = min(M_target, floor(384_000.0 / f_{s,host}))` (`M_target = 2` in Live, 4 in Master), setting `f_{s,core} = M_core * f_{s,vm}` and `rho_core = 48_000.0 / f_{s,core}`. Every VM frame executes strictly in the order below:

| Step | Stage & Rate | Exact Per-VM-Frame Operation |
| :---: | :--- | :--- |
| 1 | `ControlBus` v5 (`f_{s,vm}`) | Run deterministic unified Arena 0 `AFARS` tick when active (`K_ctrl = 16` at 44.1/48 kHz, zero static MACs when idle), latching CIC-16 `q3` and inertia/brake/TSYN `q2`, advance active tier-sorted targets (`0..tier_target_end[active_tier]`) and dense `z_head[0..8]` per 4-frame microchunk (`alpha_chunk = 0.25`, 16..64-frame switch ramp), and delay core snapshots via cold microchunk ring (`delta_D_up`) in `Master` mode |
| 2 | `D_0` Front-End (`f_{s,vm}`) | Step the unified 1-pole ballistic/signed-flux dynamic atom (`stereo_link` in `[0, 1]`, zero fractional delay, `P -> D` AM/ring-mod), integrate stereo-symmetric CIC-16 `0.5*(|e_{0,L}| + |e_{0,R}|)/(K_ctrl * m_core) -> q_env[0..4]`, and apply bidirectional 0-FDIV Log-Knee VCA (-30..+24 dB, compression + gating) |
| 3 | Top-of-Frame `v_T` Read (`f_{s,vm}`) | Read causal 1× temporal return `v_T` from tier-causal `TransportQuad` rings (`Quad q <= t(s)`, `tau >= 4` host frames so 4-frame microchunking preserves 0-ULP `process(1) == process(4)`) |
| 4 | Optional Pre-Core `Q` (`f_{s,vm}`) | Step `quantize -> ZOH`: 4-FMA C¹ Hermite staircase quantizer -> wet blend -> decoupled hard-capable `Q0.32` phase-wrap ZOH (`log2_rho_zoh`, `kappa_h`) -> host-rate `u_in` |
| 5 | `CoreOversampler` Up (`f_{s,vm} -> f_{s,core}`) | Upsample `u_in` (and `v_T`, gated to 0 cycles whenever strip `w_in_t == 0`) via `Live` 2× 31-tap `HB31_LIVE` or `Master` 4× `HB63+z^-1+HB23`, or pass through when `M_core == 1` |
| 6 | `Op-P` & Strip-Highway (`f_{s,core}`) | Step native `Op-P` (`H1`, `g_trk` LPF, 8-feat `T1+`, `Q0.32` phasors); run `[1, 2, 4, 8]` homogeneous `[L -> M -> D -> S] × 4 + [L_4 -> M_4 -> L_5]` strips fed by 3-source M/S `(u_in, s_core_<t @ f_{s,core}, v_T)`, accumulating frozen lower-tier `s_core_<t` at `f_{s,core}` (`0` extra oversampler crossings) and 28 readout features/strip via `f32 W_ro[28]` + `W_ro_head[8][2][28]` + `g_strip[0..8]` |
| 7 | `CoreOversampler` Down (`f_{s,core} -> f_{s,vm}`) | Decimate summed strip output back to `f_{s,vm} == f_{s,host}` (`y_strips`) via rate-bracketed `DECIM47_LIVE` (`PDC = 20/20/3` Live), `HB23 + DECIM63_MASTER` (`PDC = 38/32/3` Master), or 3-tap `SHARP3` when `M_core == 1` |
| 8 | Unified 1× `T` Reflections (`f_{s,vm}`) | Evaluate `[16, 32, 48, 64]` continuous-lag damped reflection taps (`tau >= 1` host frame = 0.02..85 ms, `O(K)` constant MACs across 44.1..384 kHz) over `y_strips` |
| 9 | Unified 1× `T` Quads & FDN (`f_{s,vm}`) | Step `[1, 2, 3, 4]` modulated/feedback `TransportQuad` blocks (`M_fb`, bipolar `g_loop`, `M_series`, `alpha_sum_fb`, ±64 Hz ramp, 3-phase B-spline, quad AM, shimmer, unitary freeze) and `[0, 8, 12, 16]` Schroeder FDN stages -> `y_T` |
| 10 | 1× Output Sum (`f_{s,vm}`) | Form `y = y_strips + y_T + G_di * u_pdc` (plus optional post-core `Q` delta), apply `slot 31 L/R` stereo diff gain, `mono_out`, 64-frame upper-delta live upshift ramp (bounded downward switch crossfade), `eff_trim`, and ±1.0e9 clamp |

---

## 2. Outer Host-Shell 8-Port Patchbay, `D_0` Sensing & Pure 2×2 VM Coupling

Multi-port hardware routing (4CM/7CM send/return matrices, `ParallelAlignLine`, outer `DirectDry` WDW tapping aligned via `PDC`, and post-VM M/S output width) resides cleanly in the outer host engine shell composing pure 2-in / 2-out VM instances, while per-instance dynamics sensing and stereo coupling run unconditionally inside the VM via `D_0` sensing and strip Mid/Side projection.

### 2.1 Port Allocation & Physical Signal Roles

`r[dsp.router.ports]`

| Port Identifier | Signal Variable | Physical & Logical Host-Shell Role |
| :--- | :--- | :--- |
| Port In 0 (Inst In L) | `x_inst,L[n]` | Primary mono or Left instrument input into the outer patchbay |
| Port In 1 (Inst In R) | `x_inst,R[n]` | Secondary Right input; normaled to Port In 0 when unplugged |
| Port In 2 (FX Return L) | `x_ret,L[n]` | External amplifier effects return for Amp 1 / Left channel |
| Port In 3 (FX Return R / Aux Key) | `x_ret,R[n]` or `x_aux[n]` | External return for Amp 2 / Right or host sidechain key; normaled to Port In 2 |
| Port Out 0 (Send L) | `y_send,L[n]` | Pre-loop preamp send driving Amp 1 or optional mono WDW send |
| Port Out 1 (Send R / WDW Dry) | `y_send,R[n]` or `y_dry[n]` | Right send in dual-amp rigs or outer `DirectDry` center dry feed in WDW |
| Port Out 2 (Main Out L) | `y_out,L[n]` or `y_wet,L[n]` | Main Left output, or wet-only Left in WDW mode |
| Port Out 3 (Main Out R) | `y_out,R[n]` or `y_wet,R[n]` | Main Right output, or wet-only Right in WDW mode |

### 2.2 Host-Shell 4×4 Scattering Matrix & Return-to-Send Isolation

`r[dsp.router.return-to-send-isolation]`

```text
                  [ S_00  S_01 |   0     0   ]   [ S_{inst->send}    0_{2x2}    ]
S_router =        [ S_10  S_11 |   0     0   ] = [                              ]
                  [------------+-------------]   [                              ]
                  [ S_20  S_21 | S_22  S_23  ]   [ S_{inst->down}  S_ret->down  ]
                  [ S_30  S_31 | S_32  S_33  ]
```

$$\mathbf{y}_{\mathrm{send}}[n] = \mathbf{S}_{\mathrm{inst} \to \mathrm{send}} \mathbf{x}_{\mathrm{inst}}[n], \qquad \mathbf{u}_{\mathrm{down}}[n] = \mathbf{S}_{\mathrm{inst} \to \mathrm{down}} \mathbf{x}_{\mathrm{inst}}[n] + \mathbf{S}_{\mathrm{ret} \to \mathrm{down}} \mathbf{x}_{\mathrm{ret, aligned}}[n]$$

Zeroing $\mathbf{S}_{\mathrm{ret} \to \mathrm{send}} \equiv \mathbf{0}_{2 \times 2}$ in the host-shell patchbay guarantees open-loop return ratio $\mathbf{T}_{\mathrm{loop}}(z) = \mathbf{S}_{\mathrm{ret} \to \mathrm{send}} \mathbf{H}_{\mathrm{amp}}(z) \equiv \mathbf{0}_{2 \times 2}$ and $\det(\mathbf{I} - \mathbf{T}_{\mathrm{loop}}(z)) \equiv 1$, eliminating external feedback loops through hardware effects loops while each wrapped VM receives clean stereo `(in_L, in_R)` (unaliased Arena 0 `AFARS` targets `0..tier_target_end[active_tier]` and dense `z_head[0..8]`; [parametric_control_bus.md §3.1](parametric_control_bus.md#31-operator-parameter-dispatch-matrix--sensitivity-laws)).

### 2.3 Drive-Invariant Voltage-Normalized Mid/Side Coupling (`REQ-7.4`)

`r[dsp.router.mid-side-input]`

To maintain exact 0.00 dB drive-threshold parity between mono (1 → 2) and centered stereo (2 → 2) routing where $x_L = x_R = x$ (`REQ-7.4`), SONA uses voltage-normalized Mid/Side decomposition (`x_mid = 0.5*(L + R)`, `x_side = 0.5*(L - R)`) both at strip input coupling and in post-VM host stereo width:

$$u_{\mathrm{mid}}[n] = \frac{1}{2}\big(u_L[n] + u_R[n]\big), \qquad u_{\mathrm{side}}[n] = \frac{1}{2}\big(u_L[n] - u_R[n]\big), \qquad u_L[n] = u_{\mathrm{mid}}[n] + u_{\mathrm{side}}[n], \qquad u_R[n] = u_{\mathrm{mid}}[n] - u_{\mathrm{side}}[n]$$

Each strip projects `(u_mid, u_side)` across dual 4-lane weights (`in_mid_weight_fp16`, `in_side_weight_fp16`), guaranteeing exact 0.00 dB parity when `u_side == 0.0` while recovering independent L/R when `w_side == w_mid` or learning full elliptical M/S filtering and M/S saturation directly from data.

### 2.4 Topology-Adaptive Even/Odd SIMD Lane Partitioning

`r[dsp.router.topology-dispatch]`

| Feature | Mono (1 → 1) | Stereo-to-Mono (2 → 1) | Mono-to-Stereo (1 → 2) | True Stereo (2 → 2) |
| :--- | :---: | :---: | :---: | :---: |
| Channel Topology | `1 -> 1` | `2 -> 1` | `1 -> 2` | `2 -> 2` |
| `D_0`, Crossbar & Strips | Mono 4-lane fast path (`1 -> 1`) or normaled L/R | Full stereo L/R paths, `w_in_l/r` keying & M/S coupling | Normaled L/R paths & 4×4 coupling retained | Full stereo L/R paths & M/S coupling |
| Unified 1× `T` Reflections & Quads | Single-channel or L/R histories advance | Both L/R histories & reflections advance | Both L/R histories & reflections advance | Both L/R histories & reflections advance |
| Output Finalization | Mono fold `0.5*(y_L + y_R)` inside VM | Mono fold `0.5*(y_L + y_R)` inside VM | Stereo output (host-shell M/S width `(y_L, y_R)`) | Stereo output (host-shell M/S width `(y_L, y_R)`) |

### 2.5 Stereo-Linked Dynamics Imaging (`D_0` VCA & `ParaLRU` Link)

`r[dsp.router.stereo-link-detector]`

To prevent stereo image drift (REQ-7.4), both the learned `D_0` pre-core input VCA `g_in[n]` (shared scalar gain applied uniformly to `(x_L, x_R)`) and audio-rate strip `ParaLRU` stereo linking, where $\lambda_i \in [0, 1]$ mixes channel state toward `v_mid = 0.5*(v_L + v_R)` inside `sag_gain` and `lru_bias_drive`, eliminate unlinked dual-mono pan shifts without fixed peak-detector constants:

$$e_{\mathrm{link}}[n] = \max\big(|x_L[n]|, |x_R[n]|\big), \qquad e_{\mathrm{key}}[n] = |x_{\mathrm{aux}}[n]|, \qquad v_{\mathrm{eff},c,i}[n] = v_{c,i}[n] + \lambda_i\big(v_{\mathrm{mid},i}[n] - v_{c,i}[n]\big)$$

With shared positive gain $G[n] > 0$ (`g_in[n]` on normal binary32 inputs with roundoff $u = 2^{-24}$ ), stereo image angle drift obeys:

$$\Vert\widehat{\mathbf{y}} - G\mathbf{x}\Vert_2 \le u\Vert G\mathbf{x}\Vert_2, \qquad |\sin(\Delta\theta)| \le \frac{u}{1 - u}, \qquad |\Delta\theta| < 0.00000342^\circ$$

### 2.6 `D_0` Front-End Dynamics Sensing & Input VCA

`r[dsp.router.ballistic-envelope-bank]`

At input, the unified `D_0` dynamic atom runs four 1-pole ballistic/signed-flux dynamic lanes at $f_{s,\mathrm{vm}}$ (`stereo_link` in [0, 1], zero fractional delay, P -> D AM/ring-mod, zero-at-silence `b_dyn * e`, causal `e_c -> L_{c+1}` modulation, and stereo-symmetric CIC-16 accumulation into `q_env[0..4]`), feeding the bidirectional 0-FDIV Log-Knee VCA across compression (slope > 0) and gating (slope < 0):

| Step | `D_0` Dynamic Atom Operation (`k` in 0..4 @ `f_{s,vm}`) | Clamped Wire Domain & ZOH Law |
| :--- | :--- | :--- |
| 1. Stereo Key Mix | `u_sense,k = w_in_L,k * x_L + w_in_R,k * x_R` | `sense_in_l_fp16`, `sense_in_r_fp16` in `[-4.0, 4.0]` (0.0 default; expresses Mid, Side, or R-channel aux key with zero mode bits) |
| 2. Ballistic / Signed-Flux Detector | 1-pole contractive envelope/flux recurrence with `stereo_link` in `[0, 1]` and `P -> D` AM/ring-mod | `sense_lru_alpha_rel` (`^rho_vm`), `sense_lru_alpha_atk`, `sense_lru_kappa`, zero fractional delay |
| 3. Stereo-Symmetric CIC-16 | Integrate `0.5*(|e_{0,L}| + |e_{0,R}|)/(K_ctrl * m_core)` into `q_env[0..4]` | Normalized via bit-shift/reciprocal at `K_ctrl` tick into `ControlBus` v5 `q3` |
| 4. Bidirectional Log-Knee VCA | `g_vca(e) = exp2(clamp(b_makeup - s * max(fast_log2(max(e - theta_lin, 0) + c_knee) - l_scale, 0), -5.0, +4.0))` | Unified 0-FDIV law spanning compression (`s > 0`), optical hyperbolic (`s=1, c_knee=1/k`), and gating (`s < 0`) across `[-30 dB, +24 dB]` (`0-ULP 1.0` when idle) |

$$g_{\mathrm{vca}}(e) = \exp_2\Big(\mathrm{clamp}\big(b_{\mathrm{makeup}} - s \cdot \max(\mathrm{fastLog2}(\max(e - \theta_{\mathrm{lin}},\ 0) + c_{\mathrm{knee}}) - \ell_{\mathrm{scale}},\ 0),\ -5.0,\ +4.0\big)\Big)$$

All `D_0` sensing wire fields decode unconditionally even when zeroed, because zero weights yield `e_k == 0.0`, `g_vca == 1.0`, `block_vca_gain == 1.0`, and exact 0-ULP identity pass-through. Standalone `ControlBus` invocations initialize `env_states = [0.0; 4]` deterministically.

### 2.7 Tier-Aware Static & Dynamic Modulation Routing

`r[dsp.router.modulation-bus]`

$$\mathbf{z}_{\mathrm{in}}[k] = \big[\mathbf{z}_{\mathrm{ctl}}^\top,\ \mathbf{q}_1^\top,\ \mathbf{q}_2^\top,\ \mathbf{q}_3^\top,\ \mathbf{c}_{\mathrm{user}}^\top\big]^\top \in \mathbb{R}^{20}$$

In SONA v5.0, the unified Arena 0 AFARS ControlBus v5 table (11,968 B) evaluates exact ANOVA switch inclusion-exclusion rows, Möbius-warped Padé-[1/1] cubic Hermite 1D curves, vanishing-boundary 2D/3D cliques, and 12-channel bilinear dynamic edges, emitting up to 128 tier-sorted unaliased physical targets (`0..tier_target_end[active_tier]`) plus fixed-offset SO(8)-closed dense `z_head[0..8]` ([parametric_control_bus.md §3.1](parametric_control_bus.md#31-operator-parameter-dispatch-matrix--sensitivity-laws)).

Deterministic `ControlBus` v5 routes slot-31 L/R differential AM modulation (`slot 31 L/R`), 8 strip-highway gates `g_strip[0..8]`, and 16 per-quad Op-T slots `op_t_q[0..16]` alongside core targets 0..31 at 4-frame micro-ramp boundaries (zero `Live↔Master` divergence).

Autonomous modulators supply learned 2nd-harmonic skewed quadrature oscillators `q_lfo[0..8]` paired with CIC-16 `D_0` envelopes `env_states[0..4]` in `q3`.

---

## 3. Host-Shell Parallel Alignment, WDW & Smooth Crossbar Entry

### 3.1 Host-Shell WDW Dry-Tap and Wet-Output Contract

`r[dsp.router.wdw-contract]`

| WDW Dry-Tap Mode | Center Dry on Port Out 1 | Wet-Only L/R on Ports Out 2/3 | Host-Shell Applicability |
| :--- | :--- | :--- | :--- |
| `DirectDry` | `PDC`-aligned voltage-normalized Mid `0.5*(x_L + x_R)` input or aligned return | Pure 2×2 VM stereo wet output `(y_wet,L, y_wet,R)` with host-shell M/S width `alpha` | All WDW rigs and chained preamp-into-wet VM instances (0 internal VM WDW partition state) |

Routing `DirectDry` cleanly in the outer `HostShellPatchbay` aligns the direct or preamp-return center dry tap to reported VM causal latency `PDC` while the pure 2×2 VM emits stereo wet output $(y_L, y_R)$ scaled by post-VM stereo width $\alpha$:

$$y_{\mathrm{mid}} = \frac{1}{2}(y_L + y_R), \qquad y_{\mathrm{side}} = \frac{1}{2}(y_L - y_R)$$
$$y_{\text{dry}} = u_{\text{mid}}[n - D_{\mathrm{os}}], \qquad y_{\text{wet},L} = y_{\mathrm{mid}} + \alpha y_{\mathrm{side}}, \qquad y_{\text{wet},R} = y_{\mathrm{mid}} - \alpha y_{\mathrm{side}}$$

### 3.2 Host-Shell Parallel-Path Sub-Sample Alignment

`r[dsp.router.parallel-alignment]`

| Alignment Mode | Interpolation Kernel | Host Center Offset (G) | Selection & Host-Shell Rule |
| :--- | :--- | :---: | :--- |
| `FullBand64Tap` | 64-tap Kaiser windowed sinc (beta = 8.6) | 31 samples (0.65 ms at 48 kHz) | Default for full-band 4CM/WDW in host shell and training |
| `LowLatency16Tap` | 16-tap Kaiser windowed sinc (beta = 6.5) | 7 samples (0.15 ms at 48 kHz) | Selectable low-latency live monitoring |
| `MinLatency4Tap` | Centered 4-tap Catmull-Rom cubic Hermite | 1 sample (0.021 ms at 48 kHz) | Low-band alignment or minimum-latency monitoring |

For $K \in \lbrace 16, 64 \rbrace$ with $G = (K - 2)/2$, $R = K/2$, and $s_k = k - G - \mu$, cold setup normalizes zero-ended Kaiser sinc weights:

$$w_{\beta}(s) = \frac{I_0\big(\beta\sqrt{1 - (s/R)^2}\big) - 1}{I_0(\beta) - 1} \quad (|s| \le R), \qquad h_k(\mu) = \frac{\mathrm{sinc}(s_k) w_{\beta}(s_k)}{\sum_{j=0}^{K-1}\mathrm{sinc}(s_j) w_{\beta}(s_j)}$$

Because `f_{s,vm} == f_{s,host}` unconditionally, host-shell alignment (`ReturnAligner`, `ParallelAlignLine`) always executes strictly at `1× f_{s,host}` (`M = 1, B = 0`) with zero duplicate 4× aligner instance. Given arrivals $a_i$, $A = \max_i a_i$, reported VM causal latency $D_{\mathrm{os}} \in \lbrace 20, 3, 38, 32 \rbrace$ (`PDC = 20/20/3` Live, `38/32/3` Master), and optional common pad $p \ge 0$, setting $\Delta_i = A - a_i + p$, $J_i = \lfloor \Delta_i \rfloor$, and $\mu_i = \Delta_i - J_i$ aligns channels via:

$$y_i[n] = \sum_{k=0}^{K-1} h_k(\mu_i) x_i[n - J_i - k], \qquad d_{\mathrm{eff},i} = G + \Delta_i$$

Under `FullBand64Tap` (`G = 31`), combined dry/wet alignment latency equals `D_os + G` (51 host samples in Live, 69 or 63 in Master, 34 at 352.8..384 kHz). Because `CoreOversampler` imposes exact integer group delay `D_os` with 0.000° phase dispersion across DC..Nyquist, parallel VM dry/wet summation exhibits 0.00 dB comb-filtering error, while `MinLatency4Tap` with $G = 1$ yields 0.00 dB DC sum $\sum_{k=-1}^2 c_k(\mu) \equiv 1.0$:

$$c_{-1}(\mu) = -0.5\mu(1 - \mu)^2, \quad c_0(\mu) = 1 - 0.5\mu^2(5 - 3\mu), \quad c_1(\mu) = 0.5\mu(1 + 4\mu - 3\mu^2), \quad c_2(\mu) = 0.5\mu^2(\mu - 1)$$

### 3.3 Continuous Pre-Core Input VCA & Zero-Crossover Boundary

`r[dsp.router.lr4-crossover]`

SONA v5.0 contains no fixed runtime crossover or discrete hysteretic noise gate inside the pure 2×2 VM. `D_0` front-end sensing (§2.6) computes `(g_vca * x_L, g_vca * x_R)` via the Unified 0-FDIV Log-Knee VCA (-30..+24 dB) and feeds 4-frame `block_vca_gain[0..4]` into the seven-atom strip cascade (`[L -> M -> D -> S] × 4 + [L_4 -> M_4 -> L_5]`), providing six learned `TPT-SVF` filter layers per strip without hardcoded crossovers.

Crossbar `anti_zipper_ramp_scale` defaults to 0.25 (exact 4-frame microchunk step `4 / K_ctrl = 0.25` when `K_ctrl = 16` at 44.1/48 kHz) whenever non-finite or at most `1.0e-7`.

Multi-band compression, gating, ducking, and sidechain keying are learned directly from continuous weights across `sense_in_l_fp16`, `sense_in_r_fp16`, `D_0` `vca_params_fp16` (`UnifiedLogKneeVca`), and strip `L_0..L_5` / `D_0..D_3` couplings, with zero hardcoded frequency constants.

---

## 4. Top-of-Frame Causal Operator Crossbar

`r[dsp.crossbar.top-of-frame]`

| Crossbar Kernel | State Allocation | Operational Modes & Physical Roles |
| :--- | :--- | :--- |
| `D_0` Front-End Dynamic Atom | 1-pole ballistic/signed-flux state | Stereo-linked `D_0` detector (`stereo_link` in `[0, 1]`, `P -> D` AM/ring-mod, CIC-16 `q_env[0..4]`) + bidirectional Log-Knee VCA `g_vca` |
| `Op-T` (`tau >= 4` Highway Return / `tau_min = 5.0` FB) | Inline `fp16` Quad 0 (512 B, 64 frames) + hot state + cold ext buffers | Unified 1× pooled temporal bus: `[16, 32, 48, 64]` damped reflections + `[1, 2, 3, 4]` quads (`M_fb`, bipolar `g_loop`, `M_series`, ±64 Hz ramp, 3-phase B-spline, quad AM, shimmer, unitary freeze) + `[0, 8, 12, 16]` Schroeder FDN |
| `Op-P` (`H1` + `T1+` @ `f_{s,core}`) | Native `f_{s,core}` stereo `H1` (128 B) + stereo 5 Hz `T1` DC (24 B) + `T1+` (56 B) + 3-basis (24 B) | <= 0.128° Hilbert quadrature across 20 Hz..Nyquist at native `f_{s,core}`, 1-pole pre-`T1` LPF (`g_trk`), 8-feature `T1+`, decoupled crossbar gates |
| 4× `Q0.32` Quadrature Phasors | 4-lane `u32` phase + Hermite-5 sin/cos (`[-0.49 * fs, +0.49 * fs]`) | Chorus/rotary LFOs, live `TSYN` tempo lock (`REQ-2.5`), AM/ring-mod carriers (stepped natively at `f_{s,core}`; decoupled `phasor_to_core`) |
| `Q` (`Op-N[Pre]`, Front-End) | 28 B hot state (`quantize -> ZOH`, zero 64-bit RT ints) | 4-FMA C¹ Hermite staircase quantizer -> wet blend -> decoupled hard-capable `Q0.32` phase-wrap ZOH (`log2_rho_zoh`, `kappa_h`) at `f_{s,vm}` |

On every VM frame at $f_{s,\mathrm{vm}} = f_{s,\mathrm{host}}$, the Top-of-Frame Crossbar and Causal Strip-Highway ingress execute sequentially before `CoreOversampler` and the seven-atom strip stack. First `D_0` sensing steps on `(x_L, x_R)` to compute `e[0..4]`, `g_vca`, and `block_vca_gain[0..4]`, followed by optional pre-core Q (`quantize -> ZOH`) yielding host-rate `u_in`.

Next, unified 1× `Op-T` reads causal top-of-frame temporal return $v_T$ at $\tau \ge 4.0$ host frames (keeping self-feedback at $\tau \ge 5.0$ host frames), constrained strictly to tier-causal quads $q \le t(s)$ so 4-frame microchunking preserves 0-ULP `process(1) == process(4)` parity and 0-ULP lower-tier truncation (`REQ-5.6`).

Top-of-frame return vector $v_T$ applies memoryless `SO(4)` scattering `Q(theta_eff)` ahead of the stateful per-quad Schroeder all-pass ring, preserving identical dispersion across pure-return, mixed feedback/wet/freeze, and 384 kHz configurations.

Upsampling $v_T$ into $f_{s,\mathrm{core}}$ is gated to 0 cycles whenever a strip's `w_in_t == 0`, while `CoreOversampler` upsamples `u_in` into $f_{s,\mathrm{core}}$ and native `Op-P` steps directly at $f_{s,\mathrm{core}}$ with `op_p_to_core` and `phasor_to_core` decoupled from `Op-T` `wet_scale`.

Cold initialization sets the `Op-P` T1+ tracker to `prev_w1_re = 1.0`, `prev_w1_im = 0.0`, `sheet = +1`, `sheet2 = +1`, `prev_valid = false`, and `(prev_re, prev_im) = (1.0, 0.0)`, with D_0 sensing, g_trk LPF, 5 Hz DC blocker, and H1 states zeroed. At control ticks, AFARS target `op_p_phasor_rate_oct` scales each phasor:

$$f_{\mathrm{eff}} = \mathrm{clamp}\big(f_{\mathrm{base}} \cdot 2^{\mathrm{clamp}(t_{29},\ -4.0,\ +4.0)},\ -0.49 f_{s,\mathrm{core}},\ +0.49 f_{s,\mathrm{core}}\big)$$

Converting $f_{\mathrm{eff}}$ to signed `Q0.32` integer increment `inc_core = round_half_away((f_eff * 2^32) / f_{s,core})` using symmetric `round_half_away(x)` supports negative and positive carrier frequencies without +0.5 floor bias across `Live` (`M_core in {1, 2}`) and `Master` (`M_core in {1, 2, 4}`) core rates capped at 384 kHz.

Each `PhasorQ32Bank4` step executes in evaluate-then-advance order (`eval(phase)` first, then `phase = wrapping_add(phase, inc as u32)`), stepping directly via `inc_core` computed at $f_{s,\mathrm{core}} = M_{\mathrm{core}} f_{s,\mathrm{vm}}$.

In Crossbar Coupling Block bytes 224..240, `phasor_stereo_phase_fp16[0..4]` encodes right-minus-left relative stereo phase offsets in radians clamped to $[-\pi, +\pi]$ (Lite defaults `[0.0; 4]`), while slots 4..8 at 232..240 are reserved `0x0000`.

Pure-32-bit `algebraic_unit_rotor_f32` ([op_m_modal_kautz.md §1.2.4](op_m_modal_kautz.md#124-q0192-control-lfo--4-lane-q032-crossbar-phasors)) converts `phasor_stereo_phase_fp16[0..4]` (radians) into `(c_st, s_st)`, rotating Right rotor state from Left via `cos_R = cos_L * c_st - sin_L * s_st` and `sin_R = sin_L * c_st + cos_L * s_st`. `carrier_basis_w_fp16` `[w0[4], w1[4], w2[4]]` drives stereo projection for $c \in \lbrace L, R \rbrace$:

$$\mathrm{car}_c[p] = w_0[p] I_c \cos_c[p] + w_1[p] Q_c \sin_c[p] + w_2[p] \sin_c[p]$$

Crucially, `op_p_gain`, `op_p_to_core`, and `phasor_to_core` are completely decoupled from Op-T `wet_scale` (AFARS per-quad wet-scale targets scale only `op_t_gain` and the Op-T tank wet sum). Per-lane injection adds `w_opP[g][l]` and `w_ph[g][l]` into strip g:

$$u_{g,c}[l] \mathrel{+}= w_{\mathrm{opP}}[g][l] \cdot \big(g_{\mathrm{opP}} \cdot T_1[l]\big) + w_{\mathrm{ph}}[g][l] \cdot \mathrm{car}_c[l], \qquad c \in \lbrace L, R \rbrace, \quad l \in \lbrace 0, 1, 2, 3 \rbrace$$

Each strip $s$ in tier $t \in \lbrace 0, 1, 2, 3 \rbrace$ enters `L_0` via causal lower-triangular 3-source M/S Strip-Highway ingress combining oversampled host input `u_in` with frozen lower-tier core output `s_core_<t` directly at $f_{s,\mathrm{core}}$ for $t \ge 1$ (Full Strip 1 reads tiers < 1, Pro Strips 2..3 read tiers < 2, and Ultra Strips 4..7 read tiers < 3, chaining up to 16 serial nonlinear stages with 0 extra oversampler crossings).

Top-of-frame upsampled temporal return $v_T$ supplies the third causal ingress source at lag $\tau \ge 4$ host frames from tier-causal `Quad q <= t(s)`, with highway inter-tier and return gains modulated by `highway_intertier_gain_mod` and `highway_vt_return_mod`.

---

## 5. Seven-Atom Interleaved SONA Core (`[L -> M -> D -> S] × 4 + [L_4 -> M_4 -> L_5]`)

`r[dsp.core.matryoshka-cascade]`

The SONA v5.0 core executes strictly nested `[1, 2, 4, 8]` seven-atom `[L -> M -> D -> S] × 4 + [L_4 -> M_4 -> L_5]` strips (Lite ⊂ Full ⊂ Pro ⊂ Ultra), connecting six `TPT-SVF` layers (`L_0..L_5`) and five 4×4 contractive mixers (`M_0..M_4`) with four interleaved D (`ParaLRU` dynamics) and S (`PolyADAA1` saturator) stages per strip ([op_n_paralru_and_polyadaa.md §3–§4](op_n_paralru_and_polyadaa.md#3-exact-lti-basis-commutativity-theorem-theorem-1)).

Runtime strip-major execution advances each active strip across all `4 * M_core` subsamples of a 4-frame micro-chunk (8 in Live 2×, 16 in Master 4×; skipping linear stages via `quad_lin_bypass_mask` on `lin_mix == 1.0`) while holding strip state, frozen lower-tier `s_core_<t` accumulators, and `W_ro_head` readout accumulators in registers:

| Tier Profile | Active Strips (`[L -> M -> D -> S] × 4 + [L_4 -> M_4 -> L_5]`) | Coupled `L` Stages (`TPT-SVF`) | Core Rate | Active-Hot L1D / Ceiling |
| :--- | :---: | :---: | :---: | :---: |
| Lite | 1 strip (8 stereo / 4 mono lanes, 28 features) | 6 stages (24 biquads/ch, 8 post-`S_3`) | Live 2× / Master 4× | 4,160 B <= 4,608 B (65 CL, 14× = 56.88 KiB <= 64 KiB) |
| Full | 2 strips (16 stereo lanes, reads tiers < 1, 56 features) | 12 stages (48 biquads/ch, 16 post-`S_3`) | Live 2× / Master 4× | 6,784 B <= 8,192 B (106 CL, Core-only multirate to 384 kHz) |
| Pro | 4 strips (32 stereo lanes, reads tiers < 2, 112 features) | 24 stages (96 biquads/ch, 32 post-`S_3`) | Live 2× / Master 4× | 12,032 B <= 16,384 B (188 CL, Core-only multirate to 384 kHz) |
| Ultra | 8 strips (64 stereo lanes, reads tiers < 3, 224 features) | 48 stages (192 biquads/ch, 64 post-`S_3`) | Live 2× / Master 4× | 21,504 B <= 32,768 B (336 CL, Core-only multirate to 384 kHz) |

Cold init and reset clear deterministic dynamic modulator state (`lfo_phases_q192`, `rate_delta_state`, `env_states`) and any active Master `delta_D_up` ring with skewed unity cosine `q2`, evaluate static `AFARS` dispatch ahead of frame 0, and snap active targets directly to their initial values:

```text
Init/Reset: lfo_phases_q192 = [[0; 3]; 4], lfo_phasors = [[1.0, 0.0]; 4], rate_delta_state = [0.0; 4], env_states = [0.0; 4], delta_D_up_ring = [0.0; 4]
Dispatch:   q2 = [1.0 + beta_0, 0.0, ..., 1.0 + beta_3, 0.0] (8-D q_lfo), q3 = [0.0; 4] -> AFARS -> targets[0..tier_target_end[t]] + z_head[0..8]
Activity:   has_internal_modulators = any_{j in 0..4} ((lfo_active_mask & (1 << j)) != 0 && (((lfo_angle_bits[j] & 0x7FFF_FFFF) != 0) || (rate_delta_state[j] != 0.0))) || any_nonzero_afars_dyn_path
```

At frame 0 and every `K_ctrl` (`4 * max(2, round(f_{s,vm} / 12_000.0))`, giving 16 at 44.1/48 kHz) VM frames (`ctrl_sub_counter == 0`), `ControlBus` v5 runs unified Arena 0 `AFARS` when active (skipping with 0 static MACs when idle). Because `gcd(K_ctrl, 4) == 4` at every sample rate, 4-frame microchunk boundaries synchronize cleanly.

Every 4-frame micro-ramp steps `current_stage_params` via `param += (target - param) * alpha_chunk` (`alpha_chunk = 4.0 / K_ctrl = 0.25` at 44.1/48 kHz), scaling strip readout and highway routing directly with scalar `g_strip[0..8]` and updating split `W_ro_head` gains cleanly without tile rewrites. Recursive slew states (`prev_oct` and `current_psi` capped at 0.25 rad/tick) update strictly at `ctrl_sub_counter == 0`.

All strip, crossbar, `Q`, and `Op-T` hot registers latch `current_stage_params` strictly when `(sample_tick & 3) == 0 || ctrl_sub_counter == 0`, skipped when unchanged. The callback enters a 4-frame micro-chunk strictly when `(sample_tick & 3) == 0 && rem_frames >= 4 && rem_tick >= 4`, executing strip-major `4 * M_core`-subsample blocks under `CoreOversampler` (`M_core * K_ctrl` sub-frames per control tick across Live 2× / Master 4× / 1× bypass).

Because every active `Op-T` tap enforces $\tau_{\min} = 5.0$ (`i_m1 = write_idx + 1 - delay_int <= write_idx - 4`), every Catmull-Rom read stays strictly older than all 4 VM frames in the micro-chunk. Output therefore depends exclusively on monotonic `sample_tick`, guaranteeing 0-ULP `process(1) x N == process(4) x (N/4) == process(16) x (N/16)` across arbitrary caller buffer splits.

Non-finite samples set `INVALID_NONFINITE` and flush to 0.0, while finite inputs exceeding `max(certified_limit, CERTIFIED_INPUT_ENVELOPE_MIN_F32)` (±100.0 / +40 dBFS) set `OUTSIDE_CERTIFIED_INPUT` telemetry and pass unclipped; only magnitudes exceeding `SAFETY_CEILING_F32` (±1.0e9) clamp to `[-SAFETY_CEILING_F32, SAFETY_CEILING_F32]` with `INPUT_SATURATED`, `INTERNAL_SATURATED`, or `OUTPUT_SATURATED`.

Across all four tiers, `CoreOversampler` runs under fixed `f_{s,vm} == f_{s,host}` using two pure-integer-delay linear-phase modes (Live and Master) paired with rate-bracketed sinc-equalized decimation and a 1× 3-tap post-core sharpener:

- **Live Mode:** 2× up to 192 kHz (PDC = 20) via 31-tap `HB31_LIVE` up + 47-tap `DECIM47_LIVE` down (<= 0.023 dB flatness, <= -51.7 dB sb), and 1× + `SHARP3` (PDC = 3) at 352.8–384 kHz (20/20/3).
- **Master Mode:** 4× up to 96 kHz (PDC = 38) via `HB63+z^-1+HB23` up + `HB23+DECIM63_MASTER` down (<= 0.018 dB flatness, <= -53.8 dB sb); 2× (PDC = 32) at 176.4–192 kHz; 1× + `SHARP3` (PDC = 3) above (38/32/3).

$$H_{\mathrm{decim}}(z) = h_0 z^{-R} + \sum_{k = 1}^{R} h_k \big(z^{-(R-k)} + z^{-(R+k)}\big), \qquad h_0 + 2\sum_{k = 1}^{R} h_k = 1, \qquad R \in \lbrace 23, 31 \rbrace$$

Because perimeter blocks (D_0, pre/post Q, unified 1× Op-T reflections/quads/FDN, `G_di * u_pdc`, and ControlBus) run unconditionally at `f_{s,vm} == f_{s,host}`, top-of-frame `v_T -> Strip` returns maintain $\tau \ge 4$ host frames (with $\tau_{\min} = 5.0$ on self-feedback loops), yielding <= 0.04 dB < 0.06 dB linear active-strip parity across all 8 rates (44.1..384 kHz) and `tier_gain_trim` in `[0.0625, 16.0]`.

Across all tiers, passive `TPT-SVF` (`L_0..L_5`) with $\Vert\mathbf{A}_{\text{tpt}}\Vert_2 \le 1$, contractive `ParaLRU` satisfying $J_i \in [0, r_{\max}]$, and `PolyADAA1` maintain analytical 0.000000 DC equilibrium (`h_eq == +0.0`), while strip `y_strips` and temporal `y_T` readouts carry ±100.0 (+40 dBFS) unclipped range (`REQ-7.1`).

---

## 6. Unified 1× Continuous-Lag Reflections & Coupled Post-`S_3` Modal Tail

`r[dsp.cabinet.fir-kautz-bank]`

Every resonant and modal pole—spanning pre-EQ, tone stacks, wah sweeps, speaker cone breakup, Helmholtz port resonance, output transformer iron, and cabinet voicing switches—executes inside the coupled SIMD/GPU strip `[L -> M]` stages, concluding each strip with the zero-completion-delay post-`S_3` `[L_4 -> M_4 -> L_5]` modal tail (8, 16, 32, or 64 post-`S_3` coupled modal biquads independently addressed by `AFARS` targets; [op_m_modal_kautz.md §4](op_m_modal_kautz.md#4-coupled-post-s_3-zdf-tpt-svf-orthonormal-modal-tail-l_4---m_4---l_5)).

Downstream of `CoreOversampler` decimation (`y_strips`), the single unified 1× pooled temporal bus `T` evaluates 16, 32, 48, or 64 continuous-lag damped reflection taps (`tau >= 1` host frame = 0.02..85 ms across Lite, Full, Pro, and Ultra) alongside 1 to 4 modulated/feedback quads and 0, 8, 12, or 16 Schroeder FDN stages to emit `y_T` in `y = y_strips + y_T + G_di * u_pdc`.

### 6.1 Contiguous 1× Temporal Reflection Ring & Constant-`O(K)` High-SR Scaling

`r[dsp.cabinet.mirrored-fir-simd]`

Each channel of the unified 1× temporal bus `T` reads its 16, 32, 48, or 64 continuous-lag damped reflection taps directly from a contiguous power-of-two 1× history ring (`y_strips[n - tau_k]`, $\tau_k \ge 1$ host frame) with 1-pole damped reflection filtering and batched 4-frame cursor updates ([ADR-0030](../../adr/0030-sona-v5-seven-atom-interleaved-architecture.md)).

Because reflection delays serialize in continuous time (48 kHz reference samples rescaled by $1 / \rho_{\mathrm{vm}} = f_{s,\mathrm{vm}} / 48{,}000$ on load), runtime evaluation across 44.1–384 kHz requires strictly constant `O(K)` MACs per host frame (`K` in `{16, 32, 48, 64}`) with zero polyphase tap expansion and zero high-sample-rate hot-cache growth.

---

## 7. Coercive `Op-T` Symmetric `Transport` Stage

`r[dsp.tank.feedback-loop]`

| Transport Stage Component (`transport`) | Architectural & Mathematical Specification |
| :--- | :--- |
| Inline Ring & Per-Quad Routing | `M = 4 * P_Q` lines (`P_Q` in `{1..4}`) inside unified 1× temporal bus `T`, read at Top-of-Frame (`tau >= 4` host frames on tier-causal `v_T -> Strip` returns `Quad q <= t(s)`, self-FB `tau_min = 5.0`, 4-frame micro-chunks) and written at frame end using 64-frame (512 B) `fp16` inline Quad 0 (`has_ext[0]` if `delay > 56.0` or `req_frames[0] > 64`) plus `QuadCtrlRoute` (`op_t_q[0..16]`) and per-tap Hermite-5 / ±64 Hz ramp attention ([op_t_transport.md §1.1](op_t_transport.md#11-exact-sized-delay-histories-and-branchless-wrap)) |
| Partitioned Schroeder Diffusers | `4 quads × 4 lanes = 16` Schroeder all-pass stages inside passive `SO(4)` `Q(scat_psi)` (`abs(a_diff) <= 0.75`), stepped before tap weight and loop write with `(1 - mu_freeze)` tapering of `allpass_g` and `scat_psi` ([op_t_transport.md §3.1](op_t_transport.md#31-memory-partitioning--rate-aware-capacity)) |
| Convex `M_fb`, `M_series` & Shimmer | Passive norm-contractive cross-quad feedback matrix `M_fb(alpha, beta)` (`‖M_fb‖₂ <= 1`, convex hull of orthogonal `H_4(1)` and `cos(beta) I_4 + sin(beta) J_{2×2}`), causal `M_series`, `alpha_sum_fb`, quadrature stereo AM (`lfo_rate_ratio_fp16[4]` plus `lfo_lane_src_packed` 48 kHz `ControlBus` LFO binding), and `eta_even` octave shimmer with `V_ceil = 4.0` |
| Bipolar Loop Limiter & Unitary Freeze | Bipolar feedback slope `g_loop` in `[-0.9990, +0.9990]`, unified `sigma_sat` cubic limiter (`||G_loop|| < 1`), wired 3-phase B-spline modulation, and passive unitary `H_4(1)` `freeze_mix` hold with 0.25 delay slew |

On each quadrant $u \in [0, 1]$, $P(u) = c_1 u - c_3 u^3 + c_5 u^5$ satisfies $c_1 = \pi/2$, $c_3 = \pi - 5/2$, $c_5 = \pi/2 - 3/2$. Cold external Quad 0 allocation activates iff `q > 0 || (quad_wire_flags[0] & 0x02) != 0 || max_k(wire_delay_48k[0][k] * scale) > 56.0 || ceil(max_k((delay + 0.5 * abs(ramp_span) + lfo_depth) * scale)) + 6 > 64 || ext_ring_pow2_frames >= 7` ([op_t_transport.md §1.1.1](op_t_transport.md#111-ring-declaration-unified-4-lane-quad-wire--active-hot-state)), keeping audio paths purely branchless bitmasks (`& (cap - 1)`).

### 7.1 Continuous Passive `freeze_mix` & Host Write Lock

`r[dsp.tank.captured-freeze]`

Sustained hold transitions captured in training stems ([capture_and_alignment.md §1.3](../training/capture_and_alignment.md#sustain-hold-and-write-enable-transition-capture)) calibrate naturally onto uniformly micro-ramped `AFARS` `op_t_freeze_mix_delta` / per-quad `freeze_mix` targets, while unobserved actuator ranges or options clamp via non-stop 3-phase auditing ([control_space_audit.md](../training/control_space_audit.md)) with zero dedicated container freeze flags and zero host freeze APIs.

Each quad forms effective recirculation ratio `mu_freeze = clamp(base_freeze_mix[q] + freeze_mix_delta[q], 0.0, 1.0)` (forced to 1.0 whenever host `QUAD_FLAG_HOST_WRITE_LOCK` bit 2 is set), tapers half_alpha_cubic, lfo_depths, ramp_spans, Schroeder allpass_g, and scat_psi by 1 - mu_freeze, and writes passive blend w_ring = (1 - mu_freeze) * y_dc + mu_freeze * r_win into both fp16 and f32 rings. At mu_freeze >= 1.0 - 1.0e-6, `we_hold_off` holds ring addresses bit-for-bit at 0 ULP with zero re-quantization hiss while strips, 1× T reflections, `G_di * u_pdc`, and non-recirculating readouts continue processing live audio.

### 7.2 `Transport` Passband-Normalized DC Blocker

`r[dsp.tank.dc-blocker]`

For pole $0 \le R_{\text{dc}} < 1$, the passband-normalized DC blocker protects both loop feedback injection and non-recirculating stereo readouts:

$$H_{\text{dc}}(z) = \frac{\alpha_{\text{dc}}(1 - z^{-1})}{1 - R_{\text{dc}}z^{-1}}, \qquad \alpha_{\text{dc}} = \frac{1 + R_{\text{dc}}}{2}, \qquad R_{\text{dc,ref}}(48\text{ kHz}) = \frac{\cos(2\pi \cdot 5 / 48000)}{1 + \sin(2\pi \cdot 5 / 48000)} \approx \mathtt{0x3F7FD51F}$$

Off-48 kHz sample rates compute $R_{\text{dc}}(f_{s,\text{vm}}) = R_{\text{dc,ref}}^{\rho_{\text{vm}}}$ on the cold path (§9).

### 7.3 Unified `sigma_sat` Cubic Loop Saturator

`r[dsp.tank.loop-saturator]`

With ceiling $\sigma_{\text{sat}} = \mathrm{clamp}(\sigma_{\text{knee}}, 10^{-3}, 4.0)$ (`TANK_MAX_SIGMA_SAT_FP16 = 0x4400`, non-finite defaulting to 4.0, lifted to preserve passive shimmer headroom), `V_ceil = 4.0` (`TANK_MAX_V_CEIL_BITS = 0x4080_0000`), slope $|g_{\text{lin}}| \le 0.9990$ (`TANK_MAX_G_LIN_BITS = 0x3F7F_BE76`), and cold-precomputed `inv_sigma_23` equal to $2 / (3 \sigma_{\text{sat}})$, each `TransportQuad` evaluates one memoryless unity-slope cubic saturator with zero feedback-loop division or reciprocal steps:

$$v = \mathrm{clamp}\big(u \cdot \mathrm{inv-sigma-23}, -1, 1\big), \qquad S(u) = \mathrm{clamp}\Big(g_{\text{lin}} \sigma_{\text{sat}} v(1.5 - 0.5 v^2), -V_{\text{ceil}}, V_{\text{ceil}}\Big)$$

The outer $\pm V_{\text{ceil}}$ clamp ensures intermediate rounding preserves passive contraction $\Vert G_{\text{loop}} \Vert < 1$ with unity small-signal gain $g_{\text{lin}}$.

### 7.4 Generalized Quiet-Feedback Knee Law

`r[dsp.tank.quiet-feedback-knee]`

Standalone operators and analytical audits additionally support the parameterized rational feedback knee with slope $0 \le g_{\text{lin}} \le 0.9990$ (`TANK_MAX_G_LIN_BITS = 0x3F7F_BE76`), blend $\alpha \in [0, 1]$, and knee scale $\sigma \in [10^{-3}, 8.0]$:

$$K(u) = g_{\text{lin}} u \left((1 - \alpha) + \frac{\alpha}{1 + (u/\sigma)^2}\right), \qquad K'(0) = g_{\text{lin}}, \qquad |K(u)| \le g_{\text{lin}}|u|$$

In compact `TransportQuad` instances, feedback normalization sets $\alpha = 0$ (linear small-signal slope $g_{\text{lin}}$ into the unified $\sigma_{\text{sat}}$ cubic limiter of §7.3 with zero feedback `NR2` reciprocal), whereas standalone kernels support arbitrary $\alpha \in [0, 1]$ using a 2-step Newton reciprocal of `1 + (u * inv_sigma)^2` (or 6-step `f64` Newton reciprocals with `rel_err < 2^-40` on single-line paths).

### 7.5 4-Lane SIMD Loop Conditioning, Saturation & Orthogonal Mixing

`r[dsp.tank.simd-loop]`

Inside 4-lane 32-bit float SIMD registers ([ADR-0019](../../adr/0019-simd-kernel-architecture-and-realtime-execution-optimizations.md)), each `TransportQuad` updates 4-lane loop DC blockers with recursive subnormal flushing and evaluates the unified $\sigma_{\text{sat}}$ cubic saturator using cold-precomputed `inv_sigma_23` (`TANK_MAX_SIGMA_SAT_FP16 = 0x4400`, `V_ceil = 4.0`, zero loop reciprocal).

Whenever the slewed Givens angle stays stationary (`abs(target_psi - current_psi) <= 1e-7`), the quad reuses cached `(cos_psi, sin_psi)` (otherwise recomputed via pure-32-bit `algebraic_unit_rotor_f32`), rotates pairwise via lane swap-and-negate, and applies 4×4 Householder reflection via horizontal lane reduction and fused multiply-add.

---

## 8. Direct-Register `LinearReadout`

`r[dsp.head.direct-register-readout]`

SONA v5.0 accumulates 28 strip readout features per strip directly in SIMD registers ([ADR-0030](../../adr/0030-sona-v5-seven-atom-interleaved-architecture.md)) via `f32` base `W_ro[28]` (224 B/strip) and `W_ro_head[8][2][28]` inside a strip-major active-hot L1D working set (4,160 B <= 4,608 B Lite hot L1D, 65 CL, 14× = 56.88 KiB <= 64 KiB, zero cold spills):

| Tier Profile | SONA Core (`[L -> M -> D -> S] × 4 + [L_4 -> M_4 -> L_5]`) | Unified 1× `T` Damped Reflections | Unified 1× `TransportQuad` (`Op-T`) | Active-Hot L1D / Ceiling |
| :--- | :---: | :---: | :---: | :---: |
| Lite | 1 strip (6 `L` stages / 24 biquads/ch, 28 features) | 16 continuous-lag taps (`O(K)`) | 1 quad (512 B inline, 0 Schroeder) | 4,160 B <= 4,608 B (65 CL, 14× = 56.88 KiB <= 64 KiB) |
| Full | 2 strips (12 `L` stages / 48 biquads/ch, 56 features) | 32 continuous-lag taps (`O(K)`) | 2 quads + `M_fb`/`M_series` + 8 Schroeder | 6,784 B <= 8,192 B (106 CL, Core-only Live/Master) |
| Pro | 4 strips (24 `L` stages / 96 biquads/ch, 112 features) | 48 continuous-lag taps (`O(K)`) | 3 quads + `M_fb`/`M_series` + shimmer + 12 Schroeder | 12,032 B <= 16,384 B (188 CL, Core-only Live/Master) |
| Ultra | 8 strips (48 `L` stages / 192 biquads/ch, 224 features) | 64 continuous-lag taps (`O(K)`) | 4 quads (16 Schroeder stages + freeze) | 21,504 B <= 32,768 B (336 CL, Core-only Live/Master) |

### 8.1 Canonical Mid/Side Output Head Factorization

`r[dsp.head.mid-side-factorization]`

At load and tier switch, each strip LinearReadout retains exact f32 base readout weights `W_ro` (28 × 2 = 56 floats = 224 B per strip, preserving collinear readout cancellation precision) paired with cold fp16 `W_ro_head[8][2][28]` modulated by ControlBus v5 `z_head[0..8]` across 4-frame micro-ramps (`alpha_chunk = 0.25`, zero tile rewrites), with SO(4)/SO(8) buyer gauge rotations applied across `z_head` and `W_ro_head`.

All output spectral tilt, speaker cone breakup, Helmholtz port resonance, and phase shaping runs directly through the coupled zero-delay `[L_4 -> M_4 -> L_5]` ZDF `TPT-SVF` tail of every `[L -> M -> D -> S] × 4 + [L_4 -> M_4 -> L_5]` strip (8 LP/BP taps from L_2, 8 LP/BP taps from L_4, and 12 LP/BP/HP taps from L_5) without separate post-core cabinet state, emitting `s_core` at $f_{s,\mathrm{core}}$ and feeding CoreOversampler decimation (`y_strips`).

Following horizontal reduction across active strips in unfused IEEE-754 `binary32` (`FP_CONTRACT OFF`), `CoreOversampler` decimates `s_core` back to $f_{s,\mathrm{vm}}$ (`y_strips`).

At $f_{s,\mathrm{vm}}$, the unified 1× temporal bus T combines 16, 32, 48, or 64 continuous-lag damped reflection outputs $y_{\mathrm{refl},c}$ with per-quad wet outputs $y_{\mathrm{wet},q,c}$ scaled by temporal gain modulation (`op_t_refl_gain_mod` and `wet_scale`) into $y_{T,c}$, sums `y = y_strips + y_T + G_di * u_pdc` (plus optional post-core pooled Q delta), and applies `slot31_lr` L/R differential AM gain (`g_stereo,c`):

$$g_{\mathrm{refl,eff}} = \mathrm{clamp}\big(1.0 + \Delta_{\mathrm{refl}}, 0.0, 2.0\big), \qquad y_{T,c} = g_{\mathrm{refl,eff}} y_{\mathrm{refl},c} + w_{\mathrm{scale}} \sum_{q=0}^{P_Q - 1} y_{\mathrm{wet},q,c}$$
$$y_{\mathrm{vm},c}[n] = g_{\mathrm{stereo},c}\Big(y_{\mathrm{strips},c}[n] + y_{T,c}[n] + \big(\mathbf{G}_{\mathrm{di}}\mathbf{u}_{\mathrm{pdc}}[n]\big)_c + \Delta y_{Q,\mathrm{post},c}[n]\Big)$$

```text
Live Tier Transition (unfused binary32 FP_CONTRACT OFF; 0 FDIV; 0-ULP process(1) == process(16)):
  Upward switch_tier (from_tier -> to_tier, REQ-5.4):
    Ramp ONLY newly activated delta (Strips from_s..to_s + T banks from_b..to_b) linearly 0.0 -> 1.0
    over 64 host frames (INV_64 = 0.015625, exact IEEE-754 power-of-2 reciprocal; lower-tier 0..from_s
    audio passes through 0-ULP un-muffled):
      g_delta = f32(64 - upshift_rem) * 0.015625;  upshift_rem -= 1
  Downward switch_tier (to_tier < from_tier):
    Bounded frozen-output linear crossfade over the last rendered frame prev (never overwriting prev
    while downshift_rem > 0 so lower-tier audio is never IIR-muffled):
      a = f32(downshift_rem) * INV_DOWNSHIFT;  out_c = prev_c * a + out_c * (1.0 - a);  downshift_rem -= 1
    Update prev = (out_L, out_R) strictly when downshift_rem == 0.
```

Right after `mono_out` and tier crossfade, the pure 2×2 VM multiplies by polarity-signed trim `eff_trim = (wet_polarity_inv ? -1.0 : +1.0) * clamp(tier_gain_trim[tier], 0.0625, 16.0)` controlled by `WET_POLARITY_INV` and applies ±1.0e9 safety clamping on `(y_L[n], y_R[n])`. Outer host-shell post-VM M/S width adjusts stereo spread on `(y_L[n], y_R[n])` after VM exit:

$$y_{\mathrm{mid}}[n] = \frac{1}{2}\big(y_L[n] + y_R[n]\big), \qquad y_{\mathrm{side}}[n] = \frac{1}{2}\big(y_L[n] - y_R[n]\big)$$
$$y_L'[n] = y_{\mathrm{mid}}[n] + \alpha_{\mathrm{width}}[n] y_{\mathrm{side}}[n], \qquad y_R'[n] = y_{\mathrm{mid}}[n] - \alpha_{\mathrm{width}}[n] y_{\mathrm{side}}[n]$$

Mono graphs (1 → 1 and 2 → 1) fold `0.5 * (y_L + y_R)` inside the VM while keeping internal dual-mic and ping-pong state active and bounding Mid error by $|m - \hat{m}| \le 2\mathrm{ulp}(M) + 2F_{\min}$ for $M = \max(|y_{\mathrm{mid}}|, |\alpha_{\mathrm{width}} y_{\mathrm{side}}|)$.

### 8.2 Effective-Tier Equivalence

`r[dsp.head.tier-equivalence]`

For identical external inputs, controls, initial tier state, and execution target, a container stripped to tier `T` produces bit-identical SONA core states, L/R FIR histories, and readout outputs to the full container executed at tier `T` with higher-tier weights gated off and Arena 0 controls preserved.

### 8.3 Block-Diagonal Lower-Triangular Staging

`r[dsp.head.lower-triangular]`

```text
W_head = [ W_lite           0             0             0           ]
         [ W_full,lite     W_full,delta  0             0           ]
         [ W_pro,lite      W_pro,full    W_pro,delta   0           ]
         [ W_ultra,lite    W_ultra,full  W_ultra,pro   W_ultra,delta ]
```

### 8.4 Contiguous Hot Working Set, Strip-Major Fusion & 4-Frame Micro-Ramp

`r[dsp.head.precollapse-and-zerocopy]`

Hot weights and audio states pack contiguously inside the 64-byte-aligned active-hot working set (4,160 B <= 4,608 B Lite hot L1D, 65 CL, with 1× T reflection descriptors, control definitions, the unified Arena 0 AFARS control table, `"TSYN"`, cold `active_strip_exec_mask`, and compact `fp16` `W_ro_head[8][2][28]` at the cold tail; 0 B transient heap allocation and zero cold spills; [ADR-0030](../../adr/0030-sona-v5-seven-atom-interleaved-architecture.md)).

Strip-major subsample fusion advances each active `[L -> M -> D -> S] × 4 + [L_4 -> M_4 -> L_5]` strip (skipping linear stages via `quad_lin_bypass_mask` when `lin_mix == 1.0`) across all `4 * M_core` subsamples of a 4-frame micro-chunk while holding strip state, frozen lower-tier `s_core_<t`, `g_strip[0..8]`, and W_ro_head gains strictly in registers. Across 4-frame micro-ramps (0.25 step at 44.1/48 kHz), only `g_strip[0..8]` and W_ro_head scale, eliminating per-frame matrix tile rewrites.

At every `K_ctrl` control boundary when active (`num_controls > 0`, `tsyn_count > 0`, active modulators, or dirty controls), `ControlBus` v5 evaluates deterministic unified Arena 0 `AFARS` to update active tier-sorted targets (`0..tier_target_end[active_tier]`) and dense `z_head[0..8]` with zero static MACs when idle.

---

## 9. Continuous-Time ZOH Rate Adaptation

Containers anchor parameters at $f_{s,\mathrm{train}} = 48{,}000$ Hz. For host sample rate $f_{s,\mathrm{host}} \in [44{,}100, 384{,}000]$ Hz, VM perimeter blocks step strictly at `f_{s,vm} == f_{s,host}` across both Live and Master modes, giving `rho_vm = 48_000.0 / f_{s,vm}`.

`CoreOversampler` wraps `Op-P` (H1, T1+, Q0.32 phasors) and the seven-atom strip core across all four tiers (Live 2× `HB31_LIVE`/`DECIM47_LIVE` at <= 192 kHz or 1× + `SHARP3` above; Master 4× at <= 96 kHz, 2× at 176.4–192 kHz, or 1× + `SHARP3` above), giving `rho_core = 48_000.0 / f_{s,core}`.

### 9.1 Causal Crossbar, Strip `TPT-SVF` & Coupled Modal Conversion

`r[dsp.zoh.op-m-poles]`

$$g_{\text{core}} = \tan\left(\frac{\pi f_c}{f_{s,\text{core}}}\right), \qquad r_c(f_{s,\text{vm}}) = \big(r_{\text{ref},c}\big)^{\rho_{\text{vm}}} \in \big[0.25^{\rho_{\text{vm}}},\ 0.9995^{\rho_{\text{vm}}}\big], \qquad \theta_c(f_{s,\text{vm}}) = \mathrm{clamp}\Big(\rho_{\text{vm}} \theta_c(f_{s,\text{train}}),\ 10^{-4},\ \pi - 10^{-4}\Big)$$

Native $f_{s,\mathrm{core}}$ `Op-P` (H1, pre-T1 `g_trk` LPF, T1+, Q0.32 phasors) and strip `L_0..L_5` TPT-SVF stages (including the coupled post-S_3 `[L_4 -> M_4 -> L_5]` modal tail) prewarp at $f_{s,\mathrm{core}}$, whereas `D_0` sensing (§2.6), pre/post Q (`inc_q32` scaled by $48000 / f_{s,\mathrm{vm}}$ + `log2_rho_zoh`), and unified 1× T reflection damping poles adapt at $f_{s,\mathrm{vm}}$. At 48 kHz 1×, stored parameters run directly; at `K_ctrl` ticks, all blocks retune dynamically with 0-FDIV / 0-libm arithmetic.

All cold setup and ZOH rate conversions across host alignment, D_0 sensing, strip TPT-SVF, ParaLRU, Q, unified 1× Op-T, and ControlBus execute deterministic math-library-free 64-bit and 32-bit routines without FDIV or FSQRT:

```text
// Cold-Boundary Math-Library-Free Transcendental Reference (FP_CONTRACT OFF, 0 FDIV, 0 FSQRT)
rcp_nr6_f64(d > 0):
  inv = f64_from_bits((bits(d) & (1<<63)) | (u64(clamp(1022 - (i32((bits(d)>>52) & 0x7FF) - 1023), 1, 2046)) << 52))
  repeat 6 times: inv = inv * (2.0 - d * inv)
  rcp_signed_f64(x) = (x >= 0.0) ? rcp_nr6_f64(max(x, 1.0e-15)) : -rcp_nr6_f64(max(-x, 1.0e-15))

sqrt_f64(x):
  if x.is_nan(): return NaN; if x <= 0.0: return 0.0; if x == +inf: return +inf
  (sx, s_out) = (x < f64_from_bits(0x0010_0000_0000_0000)) ? (x * 2^54, 2^-27) : (x, 1.0)
  z = f64_from_bits(0x5FE6_EB50_C7B5_37A9 - (bits(sx) >> 1))
  repeat 6 times: z = z * (1.5 - 0.5 * sx * z * z)
  y = sx * z; return (y + 0.5 * (sx - y * y) * z) * s_out

ln_f64(x > 0):
  k = i64((bits(x) >> 52) & 0x7FF) - 1023
  m = f64_from_bits((bits(x) & 0x000F_FFFF_FFFF_FFFF) | (1023 << 52))
  if m > SQRT_2 (0x3FF6_A09E_667F_3BCD): m *= 0.5; k += 1
  u = (m - 1.0) * rcp_nr6_f64(m + 1.0); u2 = u * u; term = u; sum = u
  for n in [3, 5, 7, 9, 11, 13, 15, 17, 19, 21]: term *= u2; sum += term * (1.0 / f64(n))
  return 2.0 * sum + f64(k) * LN_2 (0x3FE6_2E42_FEFA_39EF)

exp_f64(x):
  if x < -708.0: return 0.0; if x > 709.0: return +inf
  k = i64(round_half_away(x * LOG2_E (0x3FF7_1547_652B_82FE))); r = x - f64(k) * LN_2
  term = 1.0; sum = 1.0
  for i in 1..=14: term *= r * (1.0 / f64(i)); sum += term
  return sum * f64_from_bits(u64(k + 1023) << 52)

powf_f64(b, e):
  if b <= 0.0: return 0.0
  if |e - 1.0| < 1.0e-15: return b
  if |e| < 1.0e-15: return 1.0
  return exp_f64(e * ln_f64(b))
  // ZOH real poles clamp input/output to [1e-4, 0.999995] (or operator bounds) via f32(powf_f64(f64(p), rho))
  // ParaLRU ratios evaluate (1 - a_atk^rho) / (1 - a_atk) in f64 via powf_f64 + rcp_nr6_f64 (returning f32(rho) if |1 - a_atk| <= 1e-12)

cold_atan_pos_f64(g > 0):
  quad_sin_cos(x): k = i64(round_half_away(x * 2/pi)); r = x - f64(k) * (pi/2)
    s_loc = sum_{j=0..10} (-1)^j r^(2j+1)/(2j+1)! ; c_loc = sum_{j=0..10} (-1)^j r^(2j)/(2j)!
    rotate by (k & 3) mod 4 -> (s, c)
  [lo, hi] = [0.0, pi/2 - 1e-7]
  repeat 52 times: mid = 0.5 * (lo + hi); (s, c) = quad_sin_cos(mid); if s < g * c: lo = mid else: hi = mid
  return 0.5 * (lo + hi)

prewarp_tan_pi_f_over_fs_f32(r):
  rc = clamp(r, 1e-5, 0.495); t = (rc <= 0.25) ? rc : (0.5 - rc); x = PI_F32 * t; x2 = x * x
  s = x * (1 + x2 * (-1/6 + x2 * (1/120 + x2 * (-1/5040 + x2 * (1/362880 - x2 * (1/39916800))))))
  c = 1 + x2 * (-0.5 + x2 * (1/24 + x2 * (-1/720 + x2 * (1/40320 - x2 * (1/3628800)))))
  rcp_nr3(d) = seed(0x7EEF_FFFF - bits(d)) then 3x inv = inv * (2.0 - d * inv)
  return (rc <= 0.25) ? (s * rcp_nr3(c)) : (c * rcp_nr3(s))

rescale_tpt_svf_g_zoh(g_ref, rho_sr):
  g_pos = is_finite(g_ref) ? clamp(g_ref, 1e-5, 64.0) : 0.1
  if |rho_sr - 1.0| <= 1e-9: return g_pos
  r_eff = f32(clamp(cold_atan_pos_f64(f64(g_pos)) * (1/pi) * rho_sr, 1e-5, 0.495))   // tan(0.495*pi) = 63.6567 <= 64.0; avoids > pi/2 wrap at 44.1 kHz
  return prewarp_tan_pi_f_over_fs_f32(r_eff)

kaiser_sinc (all 1/k! and INV_M_SQ[m] = 1/(m*m) are compile-time f64 constants for host alignment, 0 runtime FDIV):
  Kaiser I0(z): h2 = 0.25 * z * z; term = 1.0; sum = 1.0; for m in 1..=28: term *= h2 * INV_M_SQ[m]; sum += term
  Sinc(x): if |x| < 1e-12: return 1.0
           k = i64(round_half_away(x)); u = pi * (x - f64(k)); u2 = u * u
           sin_u = u * (1.0 - u2 * (1/6 - u2 * (1/120 - u2 * (1/5040 - u2 * (1/362880 - u2 * (1/39916800))))))
           return ((-1)^k * sin_u) * rcp_signed_f64(pi * x)
```

### 9.2 Host-Shell Alignment Latency, CIC-16 & `D_0` Poles

`r[dsp.zoh.router-detector]`

$$\delta_{\text{align},ch}^{\text{samples}}(f_{s,\text{vm}}) = \frac{\delta_{\text{align},ch}^{\text{samples}}(f_{s,\text{train}})}{\rho_{\text{vm}}}, \qquad \alpha_{\text{rel},k}' = \mathrm{clamp}\Big(1 - e^{-\tau_{\mathrm{rel,inv},k} / f_{s,\mathrm{vm}}},\ 0,\ r_{\max}\Big)$$

D_0 front-end sensing additionally averages stereo-symmetric `0.5 * (|e_{0,L}| + |e_{0,R}|)` through a `K_ctrl`-sample CIC integrator before latching AFARS dynamic envelope channels `m[8..12]` at every control boundary (stride 16 at 44.1/48 kHz) and modulates Log-Knee VCA makeup bias via `sense_vca_log_bias_delta` inside `[-5.0, +4.0]` octaves.

### 9.3 Seven-Atom Core `TPT-SVF`, `Op-P` & `ParaLRU` ZOH Adaptation

`r[dsp.zoh.core-paralru]`

For each `ParaLRU` lane at $f_{s,\mathrm{core}}$ with $\beta = 1 - \alpha_{\text{atk}}$, $a_{\text{atk}} = \alpha_{\text{rel}}(1 - \kappa\beta)$, and continuous-time `ComplementLog` decay $\lambda_{\mathrm{ct}}$ (`lambda' = rho_core * lambda_ct`):

$$\alpha_{\text{rel}}' = \mathrm{clamp}\big(\alpha_{\text{rel}}^{\rho_{\text{core}}}, 0, r_{\max}\big), \qquad \beta' = \mathrm{clamp}\left(\beta \frac{1 - a_{\text{atk}}^{\rho_{\text{core}}}}{1 - a_{\text{atk}}}, 0, 1\right), \qquad \alpha_{\text{atk}}' = 1 - \beta'$$
$$\kappa' = \mathrm{clamp}\left(\frac{1 - (1 - \kappa\beta)^{\rho_{\text{core}}}}{\beta'}, 0, 1\right) \ (\beta' > 10^{-12}, \text{ else } \kappa), \qquad R_{\text{ac}}(f_{s,\text{core}}) = \big(R_{\text{ac}}(f_{s,\text{train}})\big)^{\rho_{\text{core}}}$$

Strip `L_0..L_5` TPT-SVF stages rescale via tangent prewarping `prewarp_tan_pi_f_over_fs_f32` with $g_{\mathrm{core}} = \tan(\pi f_c / f_{s,\mathrm{core}})$ across all 28 strip readout features (`W_ro[28]` and `W_ro_head[8][2][28]`). Native core-rate Op-P adapts its upstream 5 Hz DC blocker and 50 Hz pre-T1 `g_trk` LPF (`1 - exp(-2*pi*50 / f_{s,core})`) directly at $f_{s,\mathrm{core}}$, while T1+ phase-difference features run rate-invariantly across 44.1–384 kHz.

### 9.4 `Op-T` Delays, All-Pass Diffusers, Crossfades & DC Blocker

`r[dsp.zoh.op-t-delays]`

$$\tau_{0,m}^{\text{samples}}(f_{s,\text{vm}}) = \max\left(\tau_{\min},\ \frac{\tau_{0,m}^{\text{samples}}(f_{s,\text{train}})}{\rho_{\text{vm}}}\right), \qquad D_{\text{ap},m}(f_{s,\text{vm}}) = \max\left(1,\ \mathrm{round}\left(\frac{D_{\text{ap},m}(f_{s,\text{train}})}{\rho_{\text{vm}}}\right)\right)$$
$$L_{\text{xfade}}(f_{s,\text{vm}}) = \max\left(16,\ \mathrm{round}\left(\frac{L_{\text{xfade}}(f_{s,\text{train}})}{\rho_{\text{vm}}}\right)\right), \qquad R_{\text{dc}}(f_{s,\text{vm}}) = \big(R_{\text{dc}}(f_{s,\text{train}})\big)^{\rho_{\text{vm}}}$$

Here $\tau \ge 4.0$ host frames governs Top-of-Frame `v_T -> Strip` returns (with $\tau_{\min} = 5.0$ on self-feedback Transport micro-chunks, or 4.0 standalone), and continuous-lag 1× T reflections enforce $\tau \ge 1.0$ host frame. Fields `ramp_spans_samples`, `lfo_depths_fp16`, and `tank_delay_mod` rescale by `1 / rho_vm` into VM frames, while 48 kHz Schroeder `allpass_delays[4]` scale smoothly across 44.1–384 kHz.

### 9.5 Control-Bus Decimation Stride, 4-Frame Micro-Ramp & `TSYN`

`r[dsp.zoh.ctrl-stride]`

$$K_{\mathrm{ctrl}}(f_{s,\mathrm{vm}}) = 4 \max\left(2,\ \mathrm{round}\left(\frac{f_{s,\mathrm{vm}}}{12{,}000.0}\right)\right), \qquad \rho_{\mathrm{ctrl}} = \frac{f_{s,\mathrm{train}} \cdot K_{\mathrm{ctrl}}(f_{s,\mathrm{vm}})}{f_{s,\mathrm{vm}} \cdot K_{\mathrm{ctrl}}(f_{s,\mathrm{train}})}$$
$$\alpha_{\mathrm{chunk}}(f_{s,\mathrm{vm}}) = \frac{4.0}{K_{\mathrm{ctrl}}(f_{s,\mathrm{vm}})}, \qquad \Delta\phi_{\mathrm{lfo},j}(f_{s,\text{vm}}) = \rho_{\mathrm{ctrl}} \Delta\phi_{\mathrm{lfo},j}(f_{s,\mathrm{train}})$$

Because $K_{\mathrm{ctrl}}$ is a strict multiple of 4 (`K_ctrl = 16` at both 44.1 kHz and 48 kHz), 4-frame microchunk boundaries synchronize cleanly (`gcd(K_ctrl, 4) = 4`), stepping `alpha_chunk = 0.25` at 44.1/48 kHz ([parametric_control_bus.md §3.2](parametric_control_bus.md#32-division-free-linear-micro-ramping)).

During full-graph VM execution, `ControlBus` v5 (`AFARS`) samples `D_0` CIC-16 envelopes `[e_0..e_3]` (§2.6) directly at each `K_ctrl` tick with inertia slew, 0.0 Hz brake, and optional live `TSYN` lock (`inc_q32` when unlocked; exact phase reset/scale when locked), executing with zero static MACs when idle.

### 9.6 Continuous-Lag 1× Temporal Reflection & Standalone Impulse Conversion

`r[dsp.zoh.cabinet-fir-onset]`

Unified 1× `T` continuous-lag damped reflections (`[16, 32, 48, 64]` taps) and standalone impulse-response resampling utilities convert reference 48 kHz lags and taps at `f_{s,vm}` across three priority rate domains without high-rate zero-stuffing:

| Case | Rate Domain (`f_{s,vm}`) | 1× Continuous-Lag Reflection & Standalone Impulse Rule |
| :--- | :--- | :--- |
| Native 48 kHz | `f_{s,vm} == 48,000 Hz` | Native continuous reflection lags `tau_48k >= 1.0`, ZOH damping poles, and native standalone taps ([op_m_modal_kautz.md §4.1](op_m_modal_kautz.md#41-coupled-modal-tail-architecture--tier-allocation)) |
| Sub-48 kHz Live | `44,100 <= f_{s,vm} < 48,000 Hz` | Interpolated reflection lags `tau_48k / rho_vm` (`O(K)` MACs); standalone impulse utilities apply 64-tap bounded difference `y_{tap1}[n]` + Catmull-Rom tail |
| High-SR Host | `48,000 < f_{s,vm} <= 384,000 Hz` | Interpolated reflection lags `tau_48k / rho_vm` (`O(K)` MACs) + `damp_pole^rho_vm`; standalone impulse utilities apply Kaiser-windowed polyphase sinc (`beta = 8.6`) |

At 44.1–<48 kHz live rates, standalone first-tap bounded-difference conversion computes $\lambda = (48{,}000 - f_{s,\mathrm{vm}}) / 3{,}900$ and prefix sums $p_0 = t_0$, $p_j = (\sum_{i=0}^j t_i) - 1.0$ over $j = 1 \dots 62$ from `GAIN_BOUNDED_FIRST_TAP_64_BITS[0..64]` (`b_0 * x[n] + b_1 * y_{tap1}[n] + sum_k b_out[k] * x[n-k]`, tap-1 complex error < 0.0177 through 20 kHz), while `[0.0, 0.0, b_2..b_{N-1}, 0.0]` resamples via DC-normalized Catmull-Rom.

```text
GAIN_BOUNDED_FIRST_TAP_64_BITS[0..64] = [
  0x3d6c9268, 0x3f83725f, 0xbdf0a4f1, 0x3dadb502, 0xbd9da17d, 0x3d95380c, 0xbd949c5f, 0x3d91792e,
  0xbd91ce40, 0x3d8dd068, 0xbd8beae0, 0x3d853dac, 0xbd80189f, 0x3d6c7fa0, 0xbd5ba083, 0x3d4231cb,
  0xbd2bf99b, 0x3d0e88f9, 0xbcea4a93, 0x3cac58c1, 0xbc714876, 0x3bf4c5f0, 0xbae22743, 0xbb962d07,
  0x3c1634d0, 0xbc65add4, 0x3c8b7e54, 0xbca4d3dc, 0x3caf0e76, 0xbcb982b1, 0x3cb5d3c2, 0xbcb2e27a,
  0x3ca3932b, 0xbc963f77, 0x3c7dc51e, 0xbc565369, 0x3c1fd21c, 0xbbe7f768, 0x3b775394, 0xbaa98a21,
  0xbacf4513, 0x3b66e3c0, 0xbbbaaf04, 0x3be253a0, 0xbc0770ed, 0x3c0ea839, 0xbc181cd3, 0x3c14420d,
  0xbc133bf5, 0x3c074843, 0xbbfe526f, 0x3bdd6c26, 0xbbc62d29, 0x3ba31dc4, 0xbb8b1039, 0x3b568017,
  0xbb2d823b, 0x3af63e3f, 0xbabad495, 0x3a6ae4c8, 0xba231f37, 0x39a60fed, 0xb943301a, 0x386dc990
]
```

All 64 little-endian words in `GAIN_BOUNDED_FIRST_TAP_64_BITS[0..64]` (ending with `0x386dc990` at index 63) have SHA-256 `befa94d57b6450d5533034cb06c7b4d1b7c96fd738eca0cc6ab35586845250d5` and `f32` accumulator sum `0x3f80_0002`. Difference-coefficient synthesis consumes prefixes 0..63 over indices 0..62, whose leading 63 `u32le` words have SHA-256 `44744b3b9f80f8bc9ff88a98e298485916368b0370ab7153d8d0fda0c4cca4e4`.

In standalone high-SR impulse utilities where $48{,}000 < f_{s,\mathrm{vm}} \le 384{,}000$ Hz (`f_{s,vm} == f_{s,host}`), cold preparation synthesizes native-rate taps via Kaiser-windowed polyphase sinc interpolation with $\beta = 8.6$ over native 48 kHz impulse taps `b[0..N_48k]` up to 1,024 history slots:

$$b_{\mathrm{out}}[n] = m_{\mathrm{dc}} \cdot \rho_{\mathrm{vm}} \sum_{m=0}^{N_{48\mathrm{k}}-1} b_{48\mathrm{k}}[m] \mathrm{sinc}(n \rho_{\mathrm{vm}} - m) w_{\beta}(n \rho_{\mathrm{vm}} - m)$$

Continuous-lag 1× `T` reflection taps (`[16, 32, 48, 64]`) scale smoothly via $\tau_{\mathrm{eff}} = \max(1.0, \tau_{48\mathrm{k}} / \rho_{\mathrm{vm}})$ in constant `O(K)` runtime MACs across 44.1..384 kHz, while non-48 kHz standalone Catmull-Rom rescaling keeps exact DC sum preservation (`|S_out| > 1e-9`) and bounds 44.1–<48 kHz tap-1 error under 0.0177 across 20 Hz..20 kHz.
