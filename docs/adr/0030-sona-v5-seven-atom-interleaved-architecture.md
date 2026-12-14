---
id: ADR-0030
title: "SONA v5.0 Seven-Atom Interleaved Audio Modeling Architecture"
status: accepted
supersedes:
  - ADR-0024
  - ADR-0025
  - ADR-0028
  - ADR-0029
superseded_by: null
specs:
  - docs/specs/architecture/sona_architecture.md
  - docs/specs/architecture/psychoacoustic_quality_and_tiers.md
  - docs/specs/containers/dnam_binary_format.md
  - docs/specs/containers/project_container_format.md
  - docs/specs/dsp/op_n_paralru_and_polyadaa.md
  - docs/specs/dsp/op_m_modal_kautz.md
  - docs/specs/dsp/op_t_transport.md
  - docs/specs/dsp/parametric_control_bus.md
  - docs/specs/dsp/router_and_crossbar_topology.md
  - docs/specs/training/webgpu_and_varpro_solver.md
  - docs/specs/training/capture_and_alignment.md
  - docs/specs/training/control_space_audit.md
  - docs/specs/training/iterative_resume_and_caching.md
  - docs/specs/security/watermarking_and_marketplace.md
  - docs/specs/sdks/rust_sdk.md
  - docs/specs/sdks/typescript_sdk.md
requirements:
  - REQ-1.1
  - REQ-1.2
  - REQ-1.3
  - REQ-1.4
  - REQ-1.5
  - REQ-1.6
  - REQ-1.7
  - REQ-1.8
  - REQ-1.9
  - REQ-2.1
  - REQ-2.2
  - REQ-2.3
  - REQ-2.4
  - REQ-2.5
  - REQ-3.1
  - REQ-3.2
  - REQ-3.3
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
  - REQ-7.3
  - REQ-7.4
  - REQ-8.5
  - REQ-8.7
  - REQ-8.8
---

# ADR-0030: `SONA v5.0 Seven-Atom Interleaved Audio Modeling Architecture`

> [!NOTE]
> This MADR documents **why** DNAM adopts the SONA v5.0 seven-atom interleaved architecture (`{L, M, D, S}` homogeneous stream cells paired with `{T, P, Q}` pooled stage-addressable buses), continuous-time sample-rate-invariant `.dnam-bin` v5.0 wire arenas, unified `Arena 0` `D = 16` `ControlBus`, `HB31_LIVE` 2× oversampling, constructive wire-snapped strip boosting, and end-to-end differentiable `GRA(u)` hypernetwork co-training. Normative **"how"** contracts live in [`docs/specs/`](../index.md).

---

## 1. Context & Cross-Generational Post-Mortem

Four prior DNAM architectural generations solved individual hardware or mathematical constraints while hitting structural expressiveness, cache, or optimization ceilings. Because no third-party `.dnam` containers exist in the wild, SONA v5.0 performs a clean container version cut (`version_major = 5, version_minor = 0`, retaining the `"sona"` FourCC) that synthesizes every verified strength while eliminating legacy mega-nodes, separate convolver silos, and redundant trainer scaffolding.

| Prior Generation | Core Mechanism | Verified Strengths Preserved | Root Failure Mode or Ceiling |
| :--- | :--- | :--- | :--- |
| **Tri-Physics (`ADR-0001`)** | 12-layer dilated TCN + fixed bank | Physical operator decomposition | `229 KiB` hot state exceeded Cortex-A76 `64 KiB` L1D (`REQ-6.1`). |
| **TORA Commuted-Volterra (`ADR-0002`, `ADR-0017`)** | Fixed-drive Hammerstein + analytical `VarPro` | Convex `f64` `uplo = 'U'` `VarPro` & `STAT` | Single static stage could not cascade multiple nonlinear gain/EQ stages. |
| **TORA Matryoshka-GRU (`ADR-0021`)** | Coupled 3-block GRU in registers | Register-pinned Matryoshka prefixes | Coupled GRU recurrence serialized WebGPU scans (`O(N)` vs `O(log₂ L)`). |
| **SONA v3.0 / v4.0 (`ADR-0022`, `ADR-0024`–`0029`)** | `[FrontSVF] -> CoreQuad -> ModalConvolver + ErSparse -> Transport` | Passive ZDF `TPT-SVF`, `AlgADAA1`, `O(log₂ L)` scans, `8-Domain UATT`, `3 kHz` `ControlBus` | (1) `N`-last core lacked post-clip `L_4` tone and mid-strip cross-lane `M`; (2) `SensoryQuad`, `ModalConvolver`/`Kautz`, and `ErSparse` duplicated `L`/`D`/`T` physics; (3) `Live 2×` `HB15` rolled off `-2.251 dB @ 20 kHz` with `-18.3 dB` stopband; (4) split `Arena 0`/`Arena 3` `ControlBus` truncated `P = 16` rigs on `Lite` and left `1,984 B` unexecuted `w_ctrl` watermark placeholders; (5) joint 4-tier `PCGrad`/QAT + two-step `point_gn` suffered gauge jumps and `~158.5k` LOC trainer complexity. |

---

## 2. Decision & Counterexample Matrix

SONA v5.0 replaces ad-hoc silos with a **complete seven-atom physical basis**: four homogeneous per-cell stream atoms (`L`, `M`, `D`, `S`) executed in fixed `[L -> M -> D -> S] × 4 + L_4` order over `StereoVec8` (`4L + 4R = 8` SIMD lanes per strip), coupled to three shared stage-addressable pooled bus atoms (`T`, `P`, `Q`) and a unified all-tier `Arena 0` `D = 16` `ControlBus`.

| Architectural Decision & Spec Rules | Canonical SONA v5.0 Selection | Counterexample to Rejected / Legacy Formulation |
| :--- | :--- | :--- |
| **Seven-Atom Basis & Pure 2× Geometric Strip Scaling (`ref[arch.operators.tri-kernel]`, `ref[arch.tiers.arena-hierarchy]`)** | Homogeneous `[L -> M -> D -> S] × 4 + L_4` strips over `StereoVec8` (`4L + 4R = 8` lanes/strip) scaled at `[1, 2, 4, 8]` strips (`8 / 16 / 32 / 64` active stereo lanes; `26 / 50 / 98 / 194 ≤ 256` convex `VarPro`/`STAT` columns; `3,904 / 6,400 / 11,008 / 19,008 B` Live 2× hot L1D inside `4,608 / 8,192 / 16,384 / 32,768 B` ceilings; `4,096 B` `L+M` and `2,064 B` `D+S` WebGPU SRAM). | Coupled fat `4L–3N` mega-nodes without cross-lane `M` cannot synthesize bi-amp split-and-recombine or diode-bridge cross-products (`(a+b)² - (a-b)² = 4ab`, where 1 strip via `M_0 -> S_0` drops ESR from `0.00` to `-24.84 dB`) and inflate WebGPU SRAM `3×` (`12,288 B` vs `4,096 B`). Narrow `W = 1..2` strips waste `50–75%` of `AVX2` and dual-pipe Cortex-A76 NEON lanes. |
| **Homogeneous Fixed `[L -> M -> D -> S]` Cell Order & Mid/Side Entry (`ref[dsp.core.matryoshka-cascade]`)** | Every cell executes identical `[L -> M -> D -> S]` order with exact continuous identity (`L = I`, `M = I`, `D = I`, `S = +0.25`-sample wire), entered via voltage-normalized Mid/Side projection `x_{0,L/R} = w_{in,mid}[4] * u_mid ± w_{in,side}[4] * u_side` (`16 B` `fp16`/strip, `0.000000 ULP` `REQ-7.4` `1→1` / `1→2` / centered `2→2` parity). | Runtime-permuted or alternating heterogeneous cell orders break fused `L+M` (`4,096 B`) and `D+S` (`2,064 B`) WebGPU workgroup passes and branch-mispredict inside `48 kHz` SIMD loops. |
| **Unified Orthogonal `{L, M, D, S}` Stream Atoms (`ref[dsp.op-n.commuted.dc-equilibrium]`, `ref[dsp.op-m.recurrence.symplectic]`)** | Stateless `4×4` contractive mixer `M_c` (`0 B` state); 1-pole ballistic/signed-flux dynamic atom `D_c` (`0` fractional delay, `stereo_link ∈ [0, 1]`, bidirectional `0-FDIV` `UnifiedLogKneeVca` spanning compression `slope > 0` and gating `slope < 0`, `P -> D` AM/ring-mod, zero-at-silence `b_dyn * e`, causal `e_c -> L_{c+1}` `(g_oct, k_damp)` modulation, stereo-symmetric `0.5*(|e_{0,L}| + |e_{0,R}|)/(K_ctrl * m_core) -> q_env[0..4]`); pure static waveshaper `S_c` (`AlgADAA1` + `C²` wavefolder `wf_mix` at `0` cycles when `0`, `drive`, zero-DC `g_even`, delay-matched `lin_mix`, `b_0 = 0` `[STAB-ZERO-DC]`). | SONA v4's `SE-Rail`, `SensoryQuad`, `g_pre(v²)`, Block-0 `PHS`, and `hp_lp_pole` duplicated envelope dynamics across four incompatible sites; unifying into `D_c` achieves `-146.67 dB` ESR on 2-timescale `2 ms` grid-bias + `105 ms` B+ sag cascades (vs `-12.82 dB` without `D_0 -> S_0 -> L_1 -> D_1 -> S_1`) while eliminating `SensoryQuad` L1D overhead. |
| **Unification of Modal Convolver into `[T, L]` & Cascaded Early Reflections (`ref[dsp.op-m.kautz.coupled-form]`, `ref[dsp.cabinet.fir-kautz-bank]`)** | Retire standalone `ModalConvolver`, bespoke `KautzStereoBank4`, and `ErSparse`. Realize the exact bilinear continuous-time Kautz orthonormal basis via `[8, 16, 24, 32]` All-Pass-Chained ZDF `TPT-SVF` `L_modal` (`u_{j+1} = u_j - 2 k_j v_{BP,j}`), absorb `[32, 48, 96, 128]`-tap monic early FIR (`k ≥ 1`) as `T_dense`, and cascade `[8, 16, 24, 32]` static `T_sparse` early reflections after `(I + T_dense + L_modal)` inside the single stage-addressable pooled Temporal Bus `T` (`Node 0 / 1 / 2`, `tau_fb ≥ 64` on `Node 1` with gated cold `2Ch` half-band `m_core× <-> 1×` crossing and load-time `D_node1` lag compensation). | Parallel `ErSparse` alongside the speaker cabinet could not apply cabinet modal ringing to `2.7..85 ms` room bounces without `400+` dense FIR taps; cascading `T_sparse_ER` after `s_cab = (I + T_dense + L_modal) * s_core + G_di * u_{1x}[n - PDC]` delivers `-58.20 dB` `PhaseLock` and `0.008 dB` `LTAS` on full cab-plus-room chains while also defining the exact `WDW` `PreSpatialCore` dry/wet boundary. |
| **Pooled `P` & `Q` Buses (`ref[dsp.op-m.hilbert.lattice]`, `ref[dsp.op-n.bitcrusher.quantizer]`)** | Share one `328 B` Phase/Oscillator/Sub-Octave bus `P` clocked post-upsampler at `f_{s,core}` via bit-shift `inc_core = inc_1x >> log2(m_core)` (`0` `IDIV`) with `sub == 0` `"TSYN"` beat-phase lock to `1×` `T`/`q2` (`0-ULP` `Live <-> Master` LFO phase parity), and one `36 B` ZOH Track-and-Hold & Staircase Quantizer bus `Q` routable across `Node 0` / `Node 2`. | Duplicating `P` oscillators or `Q` ZOH clocks `24×` inside every stream cell wastes `> 8 KiB` of L1D state and breaks phase coherence across parallel strips. |
| **Natural 4-`S` Exact Integer Core Delay & `HB31_LIVE` 2× Oversampling (`ref[arch.bounce.oversampling]`, `ref[dsp.crossbar.top-of-frame]`)** | Four `S_c` stages sum to `+1.000000` host sample at `m_core ∈ {2, 4}` (`+2.000000` at `m_core == 1`), aligning `L_4`'s 12 taps on an exact integer boundary (`0 B` completion state, `0.000 dB` `20 kHz` loss) and `L_2`'s 12 taps via exact integer registers (`z^-1@1x` / `z^-1@2x` / `z^-2@4x`) with delay-matched `lin_mix` (midpoint at `1×`/`2×`, exact `z^-1@4x` paired with `Box2(AlgADAA1)` at `4×`). `31`-tap equiripple Chebyshev `HB31_LIVE` (`304 B` `2Ch`, `±0.060 dB ≤ 20 kHz`, `-49.2 dB ≥ 28 kHz`) + `2Ch`/`1Ch` downsamplers + rate-aware `3`/`2`-microchunk `MasterCtrlDelayRingCold` lock `PDC = 16 / 16 / 2` (`Live`) and `38 / 32 / 2` (`Master`) across `44.1..96k / 176.4..192k / 352.8..384 kHz`. | 3-stage `ADAA1` half-sample completion filters suffered `-2.01 dB @ 20 kHz` droop; `> 4` serial `S` stages altered per-tier `PDC` breaking zero-latency tier switching (`REQ-5.4`); `HB15` rolled off `-2.251 dB @ 20 kHz` (`-18.3 dB @ 28 kHz`) forcing target-filter workarounds during training. `HB31_LIVE` matches `Master` `HB63` (`0.045 dB`) within `< 0.06 dB` (`REQ-5.5`). |
| **Unified All-Tier `Arena 0` `D = 16` `ControlBus` & Continuous-Time Wire (`ref[dsp.ctrl.gra.rational-and-entmax]`, `ref[container.dnam.vm-binary]`)** | Unify `D = 16, H = 16, M = 16, R = 8` `ControlBus` in `Arena 0` across all 4 tiers (`REQ-5.6`), restoring cubic Lobatto `deg ≤ 3` + fail-closed `GRA_MAX_XI = 64` and emitting `81` micro-ramped targets (`84` SIMD floats: `stage_targets[32]`, `slot31_r`, `z_stage[16]` hoisted per `(cell, lane)` at `3 kHz`, unrotated `z_head[8]` + single cold `fp16` `W_ro_head[8][2][24]`, `g_strip[8]`, `op_t_q[16]`). Store physical continuous-time wire units hydrated once at load (`44.1..384 kHz`, cold `8×` `T_dense` Kaiser polyphase `≤ 1,024` taps & Schroeder scaling). Retain `f32` base `W_ro` (`192 B`/strip). Purge `CP1`/`ExactInt`/`"CEXT"`/`reserve_core`/`crossbar` overrides/`Arena3ControlBusWire`/dead `1,984 B` `w_ctrl`. | Truncating Lobatto to `deg ≤ 2` and `GRA_MAX_XI = 32` silently dropped controls `13..16` on 16-knob rigs; splitting `ControlBus` into `Arena 3` stripped control rank on `Lite` (`REQ-5.6`); `fp16`/Block-FP base `W_ro` lost `-4.13 dB` from collinear readout cancellation. |
| **Live-Carrier Watermarks, `SO(4)`/`SO(8)` Buyer Gauge & `< 0.1 ms` `.dnam-prev` (`ref[sec.watermark.tardos-code]`, `ref[sec.preview.containment]`)** | Move Role B Tardos strictly onto live executed `W_ro`/`W_ro_head`/`GRA` weights (`≥ 2 × fp16_ulp`), pairing `0-ULP` signed-permutation strip-lane gauges with continuous `SO(4)`/`SO(8)` buyer gauge rotations across `z_head`/`W_ro_head` and `z_stage` (`≤ -110 dB` audio null, `REQ-8.5`). Synthesize `.dnam-prev` in `< 0.1 ms` via `Arena 0` `SO(4)` gauge + flat-magnitude `[1, -k, 1]` all-pass perturbation on `L_0..L_3` (`REQ-8.7`). | Unexecuted `w_ctrl` watermark placeholders in v4 allowed an attacker to zero `1,984 B` at `0.00 dB` audio cost, defeating forensic tracing. |
| **4-Pillar Constructive Residual-Boosting + End-to-End `GRA(u)` Trainer (`ref[train.pipeline.backbone-trajectory-opt]`, `ref[train.pipeline.control-projection-fit]`)** | (1) Sequential Wire-Snapped Constructive Strip Boosting (`Lite -> Full -> Pro -> Ultra`, locking `Tier t - 1` at `fp16` so `Tier t` starts at `W_ro,t = 0` on wire residual `r_t = y - y_hat_{t-1,wire}` and cancels `fp16` quantization error via Empirical-Fisher `L-BFGS`/damped GN over `160..320` params); (2) `< 5 ms` `2,048`-bin ERB Vector Fitting + `DryGuide` Zone-0..3 & `36`-ERB (`2D-RBA`) monic `VarPro` + `< 0.2 ms` Block-Triangular Residual `STAT` (`0` `PrefixOverride`); (3) Direct End-to-End Differentiable `GRA(u)` Co-Training (`{StarCenter} ∪ K_anchor` anchor stage + full multi-stem/`MODE_A_SWEEP` `8-Domain UATT` stage + `< 5 µs` `O(P+M)` BIBO + `< 10 ms` `"GRAS"` `81-D` GN vault summaries); (4) `1→1` mono `KernelVec4` + `1Ch` oversampler (`2×` speedup), pre-downsample `W_ro * Phi` contraction (`3×–5×`), and async off-main-thread WASM Workers + native multi-core pool. | Joint 4-tier `PCGrad`/QAT, `64–128` Sobol `#6 Perceiver IO` lotteries, `5,675`-LOC `varpro_sync` vetoes, and two-step `point_gn` + `#7 Contrastive FiLM` + `spectral_bus` caused gauge jumps across stems, `~158.5k` LOC maintenance burden, and slow convergence. |
| **Mode-Matched Qualification, Coherence-Gated `UattScore` & Perceptual-JND Monotonicity (`ref[qual.uatt.eight-domains]`, `ref[qual.tiers.benchmark-matrix]`)** | Certify `Lite`/`Full` in `Live 2×` (`HB31_LIVE`) and `Pro`/`Ultra` in `Master 4×` (`HB63+23+Box2`) plus `REQ-5.5` `Live <-> Master` parity (`< 0.06 dB`). Gate `PhaseLock_dB` monotonicity strictly on phase coherence (`gamma_phase² > 0.15`), require non-regressing composite `UattScore` with no new ceiling breach, and guard per-domain regressions with psychoacoustic JND floors (`0.05 dB` LTAS/DynEnv/Crest, `0.10 dB` ZMax, `0.25 dB` coherent PhaseLock/Subsonic/Alias/Ultrasonic, `0.03` Harm/Skew/Spin). | Unconditional `1e-4 dB` 7-axis Pareto monotonicity rejected higher-tier models that improved `PhaseLock` by `+2.29 dB` and `Tone_ZMax` by `-0.45 dB` when `LTAS` shifted by `+0.023 dB` (`~1/20` human JND), and rejected phase-incoherent chorus/reverb rigs on `+0.0002 dB` waveform phase jitter. |

---

## 3. Canonical Mathematical Identities

The core nonlinear-dynamic recursion for strip cell $c \in \lbrace 0, 1, 2, 3 \rbrace$ separates 1-D envelope and flux memory $D_c$ from memoryless anti-aliased waveshaping $S_c$ :

$$e_{c,i}[m] = \alpha_{c,i}[m] e_{c,i}[m-1] + \big(1 - \alpha_{c,i}[m]\big)\big(\beta_{\text{signed},c,i} u_{c,i}[m] + \beta_{\text{rect},c,i} \tilde{r}_{\text{link},c,i}[m]\big)$$

$$d_{c,i}[m] = g_{\text{vca}}(e_{c,i}[m])\big(1 + w_{P,c,i} p_{\text{carrier}}[m]\big) u_{c,i}[m] + b_{\text{dyn},c,i} e_{c,i}[m]$$

$$y_{S_c,i}[m] = (1 - \lambda_{\text{lin},c,i}) \mathrm{odd}_{\text{wf},i}[m] + g_{\text{even},c,i} \mathrm{even}_i[m] + \lambda_{\text{lin},c,i} d_{\text{aligned},c,i}[m]$$

The all-pass-chained ZDF `TPT-SVF` modal basis $L_{\text{modal}}$ realizes the exact bilinear continuous-time Kautz orthonormal basis with $u_{j+1} = u_j - 2 k_j v_{\text{BP},j}$ , feeding the two-step `Node 2` cabinet-and-room cascade:

$$\Psi_m(s) = \frac{\sqrt{2 k_m \omega_m} (s \text{ or } \omega_m)}{s^2 + k_m \omega_m s + \omega_m^2} \prod_{j < m} \frac{s^2 - k_j \omega_j s + \omega_j^2}{s^2 + k_j \omega_j s + \omega_j^2}$$

$$\mathbf{s}_{\text{cab}}[n] = \big(\mathbf{I} + \mathbf{T}_{\text{dense}, k \ge 1}(z) + \mathbf{L}_{\text{modal}}(z)\big)\mathbf{s}_{\text{core}}[n] + \mathbf{G}_{\text{di}} \mathbf{u}_{1\times}[n - D_{\text{total}}]$$

$$\mathbf{y}_{\text{post}}[n] = \mathbf{s}_{\text{cab}}[n] + \big(\mathbf{T}_{\text{sparse,ER}}(z) + \mathbf{T}_{\text{sparse,mod}}(z) + \mathbf{Q}_{\text{post}}(z)\big)\mathbf{s}_{\text{cab}}[n]$$

Block-Triangular Residual `STAT` solves each Matryoshka tier readout block sequentially against locked lower-tier weights with zero lower-tier mutation:

$$\mathbf{G}_{tt}\mathbf{w}_t^* = \mathbf{c}_t - \sum_{j < t} \mathbf{G}_{tj}\mathbf{w}_j^*$$

---

## 4. Consequences & Rejected R&D Alternatives

1. **Positive Consequences:**
   - **Hardware & Memory Headroom (`REQ-4.2`, `REQ-6.1`):** `Lite` hot L1D drops to `3,904 B` (`61` cache lines, `16× = 61.0 KiB ≤ 64 KiB` Cortex-A76 L1D, `-704 B` headroom below the `4,608 B` ceiling), `1→1` mono fast path reaches `~434 ns/sample` (`≥ 38×` mono instances on `1×` Cortex-A76), and peak WebGPU workgroup SRAM drops `3×` to `4,096 B` (`L+M`) / `2,064 B` (`D+S`), `3.75×` below the `15,360 B` ceiling.
   - **Expressiveness & Monotonicity (`REQ-1.1`–`REQ-1.9`, `REQ-5.1`–`REQ-5.6`):** Homogeneous `[L -> M -> D -> S] × 4 + L_4` plus pooled `{T, P, Q}` covers every analog, digital, and acoustic signal chain through learned weights alone, while wire-snapped constructive boosting guarantees non-collapsing Matryoshka progression and cancels `fp16` quantization error across tiers.
   - **Trainer & Codebase Simplification:** Retiring `#6 Perceiver IO`, `#7 Contrastive FiLM`, `PCGrad`, `Pass 2D` joint QAT, `varpro_sync`, `spectral_bus`, `point_gn`, `CP1`/`ExactInt`, and bespoke `Kautz`/`ErSparse` cuts trainer/capture code from `~158.5k` LOC to `~35–40k` LOC and speeds convergence `3×–6×`.
2. **Evaluated & Rejected Alternatives:**
   - **Coupled Fat `4L–3N` Mega-Nodes Without Cross-Lane `M`:** Rejected because `12,288 B` coupled scans consume `3×` GPU SRAM and cannot synthesize cross-lane ring modulation or split-band recombine into shared output stages.
   - **Runtime-Permuted or Heterogeneous Cell Orders:** Rejected because per-cell order branches destroy fused `L+M`/`D+S` WebGPU passes and SIMD loop regularity.
   - **Per-Cell Duplicated `P` Oscillators or `Q` ZOH Clocks (`24×`):** Rejected due to `> 8 KiB` redundant L1D state and cross-strip phase drift.
   - **3-Stage `ADAA1` Half-Sample Completion Filter or `> 4` Serial `S` Stages:** Rejected because 3-stage completion drops `-2.01 dB @ 20 kHz` while `> 4` serial `S` stages vary `PDC` across tiers.
   - **Scalar/Narrow `W = 1..2` Strips & `fp16`/Block-FP Base `W_ro`:** Rejected because narrow strips under-utilize `AVX2`/dual-pipe NEON and `fp16` base `W_ro` suffers `-4.13 dB` collinear cancellation noise.
   - **Synchronous `≤ 8 MiB` Main-Thread WASM Instantiation:** Rejected in favor of asynchronous off-main-thread Web Workers and deterministic WASM Worker Pools (`REQ-4.3`).

---

## Amendment Appendix

- **2026-12-12T20:10:00Z:** Extended by [`ADR-0031`](0031-suite-agile-post-quantum-container-security.md) to pair the SONA v5.0 clean container wire cut (`version_major = 5`, `version_minor = 0`) with suite-agile post-quantum cryptography across `.dnam` (`DAU2`), `.dnam-seal` (`DNSL`/`DNPL`/`DAI2`/`DSA2`/`DME1`), `OemDeviceCertificate` (`"DNAM-OEM-DEVICE-CERT-V3"`), and `.dnam-proj` (`AUTH` over `"DNPJ-PROJECT-MANIFEST-V5"`).
- **2026-12-12T23:15:00Z:** Reconciled the four-cell Atom `S_c` `AlgADAA1`/`lin_mix` small-signal sinc droop (`cos^4(pi f / f_{s,core})` in `1×`/`2×` vs `cos^8(pi f / f_{s,4x})` in `Master 4×`) to guarantee `< 0.06 dB` (`<= 0.04 dB` measured) single-weight active-strip `0..20 kHz` passband parity across `Live 2×`, `Master 4×`, and all 8 standard sample rates (`44.1..384 kHz`, `REQ-5.5`). Matched `Master 4×` `S_c` `d_aligned` to `0.25 * (d[m] + 2*d[m-1] + d[m-2])` (`+1` cold `f32`/lane) and matched `L_2` strip readout to `L_4`'s exact droop via binomial `[1, 2, 1]/4` in `1×`/`2×` (`+0 B` hot strip state) and `[1, 4, 6, 4, 1]/16` in `Master 4×` (`+16 B` cold stereo), giving `0.000 dB` / `0.000°` invariance across `lin_mix in [0, 1]` and `L_2`/`L_4`. Replaced pure half-band decimation with rate-bracketed offline IRLS minimax equalizers `DECIM47_LIVE` (47 taps, 3 rate tables, `<= 0.023 dB` flatness, `<= -51.7 dB` stopband), `DECIM63_MASTER` (63 taps, 4 rate/mode tables, `<= 0.018 dB` flatness, `<= -53.8 dB` stopband), and a symmetric 3-tap post-core sharpener `[-a, 1 + 2a, -a]` at `352.8..384 kHz` (`<= 0.0046 dB` flatness), establishing exact integer `PDC = 20 / 20 / 3` (`Live`) and `38 / 32 / 3` (`Master`) with `Lite` hot L1D at `4,032 B` (`63 CL`, `16× = 63.00 KiB <= 64 KiB`, `Full/Pro/Ultra` `6,528 / 11,136 / 19,136 B`).
- **2026-12-13T17:31:00Z — Unified Bi-Level Stop-Gradient Matryoshka 7-Atom Variable-Projection Solver:** Replaced rigid sequential phase freeze walls and v3/v4 partial-atom masks—which suffered from (1) frozen `M_0..M_3`, dynamic `D_0..D_3`, and `L_1..L_3` LTV couplings plus `48` collinear `W_ro` floats/strip dragged through first-order `L-BFGS`, (2) upfront `Node 2` freezing from linear `BLA` $H_{\text{pre}}(\omega) H_{\text{post}}(\omega)$ that trapped fixed pre-clip filters (e.g., fixed `720 Hz` pre-clip bass cuts or cathode HPFs) inside post-clip `Node 2` while dropping `StageAPhysicsSeed` (`{T_mod, P, Q}`), (3) blind `StarCenter`-only `Arena 0` locking and separate post-hoc QAT that left off-center `Drive = 0` / `Mix = 0` / switch branches unobservable, and (4) `4,096`-sample (`85 ms`) multi-stem backbone truncation and full-batch `L-BFGS` mismatch that blinded training to `0.5 Hz` LFOs (`2,000 ms`), `500–2,000 ms` optical release, `105 ms` B+ sag, and `350 ms+` echoes/FDNs—with four unified bi-level mechanisms:
  1. **Unfrozen Wiener–Hammerstein Pre- vs. Post-Clip Split via Unexcited Distortion Bins & Full `{T_mod, P, Q}` Seed Handoff (`ref[train.pipeline.physics-probe]`, `ref[train.capture.attention-and-qualification]`):** Combine the Schoukens odd-random multisine's unexcited distortion bins $\lvert Y(\omega_{\text{unexc}}) \rvert$ —where broadband intermodulation generated inside $S_c$ traverses only post-clip $H_{\text{post}}(\omega)$ —with cross-stem common transfer invariance (`P >= 1`, degenerating to `{StarCenter}` when `P == 0`) to **warm-start** post-clip `Node 2` `[T_dense, L_modal]` with $H_{\text{post}}$ and pre-clip `Strip 0` `L_0` with $H_{\text{BLA}}(\omega_{\text{exc}}) / H_{\text{post}}$. Keep `Node 2_t` (`[T_dense_t, L_modal_t, T_sparse_ER_t]`) **unfrozen during active tier `t` optimization** so nonlinear harmonic gradients freely refine the pre- vs. post-clip factorization (locking `Node 2_t` strictly when tier `t` itself wire-snaps and locks), while handing off `StageAPhysicsSeed` (`PooledBusP`, `SSM-LFO`, `Node 0/1/2` `Op-T`, and 100% audio-driven `PooledBusQ` clocked ZOH rate and staircase quantization bit-depth, `REQ-1.6`, `REQ-1.9`) directly into initial `SonaV5ModelF64`.
  2. **7-Atom Reduced-Manifold Variable Projection (`VarPro`) (`ref[train.pipeline.backbone-trajectory-opt]`, `ref[train.pipeline.nested-varpro-schur]`):** Eliminate `[W_ro, G_di, linear ER]` analytically in `< 1 ms` via closed-form Zone+ERB Block-Triangular `f64` `uplo = 'U'` Cholesky (`VarPro`); unlock smooth contractive `4×4` intra-channel `M_0..M_3` (`||M_c||_2 <= 1`, identity at `0` via smooth Cayley orthogonal factor + bounded singular contractions in `[-1, 1]` without hard-clamp dead zones, plus `ms_couple_c`); stagger-initialize (`~1.5, 12, 60, 250 ms`) and unlock full dynamic `D_0..D_3` (`log tau_att, log tau_rel, beta_rect, beta_signed, stereo_link, vca_threshold, vca_slope, vca_knee, b_dyn, w_p` across compression `slope > 0` and downward gating/expansion `slope < 0`); unlock causal `L_1..L_3` LTV couplings (`env_w_g, env_w_k, p_w_g` with `L_0` `env_w_* == 0.0`); and continuously refine active `{T_mod, P, Q}` coordinates.
  3. **Causal Stop-Gradient (`sg`) + `STE` Wire-Snapped Unified Matryoshka Graph (`ref[train.pipeline.joint-qat-monotone-and-stat]`):** Formulate nested tiers via causal stop-gradient residual composition:

$$\hat{y}_t = \mathrm{sg}(\hat{y}_{t-1}) + \Delta f_t\big(u, c; \mathrm{sg}(\Theta_{<t}^{\text{wire}}), \mathrm{STE}(\Theta_t)\big), \qquad \mathbf{W}_{\text{ro},t}^{(0)} = \mathbf{0}$$

  giving `Arena 0` (`Strip 0` full `{L, M, D, S}` + live unfrozen `Node 2_Lite` + `{T, P, Q}` + `Arena 0` `ControlBusV5Wire` `GRA(u)` with `0-ULP` `GRA(0) === 0`) 100% pure `Lite` gradients (`0` `PCGrad`) while co-adapting `Strip 0`, `Node 2_Lite`, and `GRA(u)` together, and letting progressively unlocked upper tiers (`Full` `+Strip 1`, `Pro` `+Strips 2..3`, `Ultra` `+Strips 4..7` + `Node 2_t` deltas) cancel lower-tier `fp16` wire quantization error live against $\mathrm{sg}(\hat{y}_{t-1})$ with zero separate post-hoc QAT phase.
  4. **Bi-Level Outer Optimizer Matched to `P == 0` vs. `P >= 1` & Multi-Scale Time Horizons (`0` `85 ms` Truncation) (`ref[train.pipeline.backbone-trajectory-opt]`, `ref[train.pipeline.control-projection-fit]`):** Above inner `< 1 ms` closed-form Block-Triangular `VarPro` Cholesky, run full-window Reduced-Manifold Preconditioned `L-BFGS` / Gauss–Newton on `P == 0` single snapshots, and on `P >= 1` multi-stem + `MODE_A_SWEEP` datasets run Multi-Scale Minibatch Preconditioned `AdamW` / Diagonal-Fisher on the WebGPU / Multi-Core Runner sampling across *all* stationary stems and full-span causal `MODE_A_SWEEP` trajectories (pairing `4,096`-frame transient tiles with `32,768+`-frame causal macro windows so `0.5 Hz` LFOs, `500–2,000 ms` optical release, `105 ms` B+ sag, and `350 ms+` echoes/FDNs remain fully observable), interleaved with periodic closed-form Block-Triangular `VarPro` projections (`"STAT"` / `"GRAS"`) and `< 5 µs` `O(P+M)` BIBO projections.
- **2026-12-14T06:00:00Z — Pure `2×2` Causal Strip-Highway & Single Unified `1×` Pooled Temporal Delay Bus `T`:** Retired the guitar-cabinet-specialized `Node 2` (`s_cab = (I + T_dense + L_modal) * s_core -> T_sparse`), `Node 0`, `Node 1` (`node1_bridge` / `StageTemporalNodeRouteWire`), standalone `L_modal` (`ApModalBank8`), `T_dense` (`ConvolverFir*Wire` & `ConvolverHighSrFirExt` `1,024`-tap `384 kHz` polyphase FIR), and unsupervised `WdwDryTapMode::PreSpatialCore` (`last_wdw_partition`)—which duplicated linear/modal physics outside the SIMD/WebGPU strip scan, prevented per-stage `z_stage` cabinet/voicing modulation, limited parallel strips to `4` nonlinear stages without inter-tier serial composition, inflated `384 kHz` FIR tables `8×`, and coupled bilinear `W_ro` readouts through a separate post-core convolver—unifying SONA v5.0 onto four orthogonal invariants:
  1. **Re-Sized Homogeneous `[L -> M -> D -> S] × 4 + [L_4 -> M_4 -> L_5]` Strips & `28` Readout Features (`ref[arch.operators.tri-kernel]`, `ref[dsp.core.matryoshka-cascade]`, `ref[dsp.op-m.kautz.tier-allocation]`):** Preserve `SONA_V5_CELLS_PER_STRIP = 4` (`S_0..S_3`, `D_0..D_3`, exact `+1.000000` host-sample core delay, `DECIM47_LIVE` / `DECIM63_MASTER` / `SHARP3`, and `PDC = 20 / 20 / 3` `Live` & `38 / 32 / 3` `Master` unchanged) while expanding the post-`S_3` `0.000`-delay tail to coupled `[L_4 -> M_4 -> L_5]` (`SONA_V5_STAGES_L = 6`, `SONA_V5_STAGES_M = 5`; `[24, 48, 96, 192]` total coupled biquads/ch and `[8, 16, 32, 64]` post-`S_3` coupled modal biquads modulated by `16`-knob `GRA` `z_stage`, exporting `DNPR` `modal_poles_q8[16]` directly from the highest-`Q` active strip `L` stages). Grow readout taps to `SONA_V5_FEATURES_PER_STRIP = 28` (`8` binomially delay-matched `[LP, BP]` taps from `L_2` + `8` `[LP, BP]` taps from `L_4` + `12` `[LP, BP, HP]` taps from `L_5`, plus `2` `G_di` columns = `[30, 58, 114, 226] <= 256` `VarPro`/`STAT` `uplo = 'U'` columns) inside `Lite` hot L1D `<= 4,032 B <= 4,608 B` (`Full <= 8,192 B`, `Pro <= 16,384 B`, `Ultra <= 32,768 B`), WebGPU workgroup SRAM `<= 4,096 B <= 15,360 B`, and Cortex-A76 WCET `<= 1,000 / 1,800 / 3,600 / 7,200 ns/sample`.
  2. **Causal Lower-Triangular Strip-Highway Ingress `(u_in, s_core_<t, v_T)` & Tier-Causal `v_T -> Strip` Routing (`ref[dsp.crossbar.top-of-frame]`, `ref[dsp.head.lower-triangular]`):** Enter every strip `s` via per-lane voltage-normalized Mid/Side projections from (a) host input `u_in` (after `D_0` sensing and optional pre-core `PooledBusQ` blend), (b) frozen lower-tier core output `s_core_<t` at `f_{s,core}` for tiers `t >= 1` (`Full: Strip 1` reads `< 1`; `Pro: Strips 2..3` read `< 2`; `Ultra: Strips 4..7` read `< 3` — scaling serial depth up to `4` chained tiers = `16` nonlinear stages with `0` extra oversampler crossings, `0-ULP` lower-tier prefix truncation `REQ-5.6`, and `0-ULP` intra-tier `SO(k)` / signed-permutation watermarking `REQ-8.5`), and (c) causal top-of-frame `1×` temporal return `v_T` (`tau >= 4` host frames on `v_T -> Strip s` feedback taps so `4`-frame microchunking preserves `0-ULP` `process(1) == process(4)` parity, gating `v_T` upsampling to `0` cycles when `w_in_t == 0`). Constrain `v_T -> Strip s` feedback ingress strictly to tiers `<= t(s)` (`Quad q <= t(s)`, where any `Quad q` feeding active `v_T -> Strip` ingress is driven by tier-causal `(u_in, y_strips_<=q)` while post-strip `Quad q` with zero `v_T -> Strip` readers receives cumulative `y_strips_<=t`), preserving `0-ULP` lower-strip caches `(y_strips_<t, s_core_<t)` and `0-ULP` `REQ-5.6` tier prefix truncation while allowing upper-strip refinements to flow through post-strip `Quad 0` echo repeats.
  3. **Single Unified `1×` Pooled Temporal Delay Bus `T` & `+0 B` Row-Partitioned `ControlBusV5Wire` (`ref[dsp.op-t.ring.declaration]`, `ref[dsp.ctrl.dispatch.matrix]`):** Consolidate post-core and feedback delays into one `1×` pooled temporal bus `T` carrying `SONA_V5_T_REFLECTION_TAPS = [16, 32, 48, 64]` continuous-lag damped reflection taps (`tau >= 1` host frame = `0.02..85 ms` fed by cumulative `y_strips_<=t`, `O(K)` constant MACs across `44.1..384 kHz`), `SONA_V5_T_MOD_QUADS = [1, 2, 3, 4]` modulated/feedback quads, and `[0, 8, 12, 16]` Schroeder FDN stages:

$$\mathbf{y}[n] = \mathbf{y}_{\text{strips}}[n] + \mathbf{y}_T[n] + \mathbf{G}_{\text{di}} \mathbf{u}_{\text{pdc}}[n] + \Delta\mathbf{y}_{Q,\text{post}}[n]$$

  Reassign freed `L_modal` / `tank_dry_mix` slots inside the `81`-target (`84`-float) `Arena 0` `ControlBusV5Wire` `GRA` vector to highway and temporal gains at `+0 B` wire growth. Preserve full-rank orthogonal `z_stage[0..16]` and `z_head[0..8]` control directions across unused channels during `t = 0`, lock the `GRA` trunk and `Lite`-read output rows with `Arena 0`, and unlock/fit each upper tier `t`'s tier-exclusive `ControlBusV5Wire` linear readout rows (`g_strip` for tier-`t` strips and `op_t_q[4t..4t+4]` for `Quad t` under `< 5 µs` `O(P+M)` BIBO) during tier `t` with `0-ULP` lower-tier invariance.
  4. **Progressive Cached `t = 0 -> 1 -> 2 -> 3` Strip-Highway Matryoshka Solver & True `\mathrm{VM}_t` Parameter-Level `\mathrm{sg}` (`ref[train.pipeline.physics-probe]`, `ref[train.pipeline.backbone-trajectory-opt]`, `ref[train.pipeline.joint-qat-monotone-and-stat]`):** Repurpose Pass-1 Schoukens unexcited distortion-bin $H_{\text{post}}$ Vector Fitting to warm-start `Strip 0` post-clip `[L_4 -> M_4 -> L_5]` while seeding pre-clip `L_0..L_1` with $H_{\text{BLA}} / H_{\text{post}}$. Converge and wire-snap tiers progressively (`t = 0 -> 1 -> 2 -> 3`, never stepping `Strips 1..7` simultaneously against a moving `s_core_<t`), caching frozen lower-tier trajectories `(y_strips_<t, s_core_<t)` once each tier locks (`~4×` strip evaluation speedup and a stationary optimization landscape), and formulate tier `t` via true parameter-level stop-gradient:

$$\hat{y}_t = \mathrm{VM}_t\big(u, c; \mathrm{sg}(\Theta_{<t}^{\text{wire}}), \mathrm{STE}(\Theta_t)\big), \qquad \mathbf{W}_{\text{ro},t}^{(0)} = \mathbf{0}$$

  feeding cumulative `y_strips_<=t` into post-strip `T` reflections and post-strip `TransportQuad` blocks (`0-ULP` step-0 parity at $\mathbf{W}_{\text{ro},t} = \mathbf{0}$ ) while eliminating `[W_ro, G_di, linear T reflections]` analytically in `< 1 ms` via `[30, 58, 114, 226]` Block-Triangular `VarPro` Cholesky.
  5. **Pure `2×2` VM Boundary (`HostShellPatchbay`) (`ref[arch.topology.io-router]`, `ref[dsp.router.wdw-contract]`):** Keep `0` internal WDW dry/wet partition state inside the pure `2×2` VM while outer `HostShellPatchbay` routes `DirectDry` WDW, `4CM`, `DualAmp`, `Mono`, and `Stereo` cleanly at `1×` host rate tracking reported VM `PDC`.
