---
id: spec.arch.quality
title: "Psychoacoustic Quality Standard (8-Domain UATT & Min-Phase ERBlet) & 4-Tier Benchmarks"
status: canonical
version: "5.0.0"
domain: architecture
rule_prefixes:
  - "r[qual."
requirements:
  - REQ-1.9
  - REQ-2.1
  - REQ-2.2
  - REQ-2.3
  - REQ-2.5
  - REQ-5.1
  - REQ-5.2
  - REQ-5.3
  - REQ-5.4
  - REQ-5.5
  - REQ-5.6
  - REQ-6.1
adrs:
  - ADR-0016
  - ADR-0022
  - ADR-0026
  - ADR-0027
  - ADR-0030
---

# Psychoacoustic Quality Standard (8-Domain UATT & Min-Phase ERBlet) & 4-Tier Benchmarks

This specification defines the **8-Domain Unified Auditory Target Fidelity (`UATT`)** evaluation framework built on a shared Paired Real-FFT and Minimum-Phase 36-band ERBlet Tight Frame, label-free repeatability baselines (`R = 3`), the governance boundary separating mandatory safety gates from strictly non-blocking creator advisories, and internal SONA v5.0 4-tier (Lite, Full, Pro, and Ultra) qualification ceilings under Core-Only 2-mode multirate rendering (`Live` and `Master`) for **Dynamic Neural Audio Modeler (DNAM)**.

For overarching system goals and hardware budgets, see the [system goals and requirements](../../requirements/system_goals_and_requirements.md). For perceptual design rationales and seven-atom architecture decisions, see [ADR-0027](../../adr/0027-min-phase-erblet-uatt-metrics-and-advisory-fidelity.md) and [ADR-0030](../../adr/0030-sona-v5-seven-atom-interleaved-architecture.md); for SONA v5.0 tier sizing, 2-mode core oversampling, and optimization budgets, see [sona_architecture.md §2.2](sona_architecture.md#22-hardware--dsp-benchmark-summary) and [ADR-0026](../../adr/0026-core-only-multirate-offline-and-crossbar-latency-invariance.md).

---

## 1. Shared Min-Phase ERBlet Tight Frame & 8-Domain UATT

```mermaid
flowchart LR
    In["Aligned Stereo Output y_hat[n], y[n]<br/>(+ >= 120 ms Zero-Pad Guard)"] --> FFT["Single Paired Real-FFT (L + jR)<br/>One-Sided Spectra (X_L[k], X_R[k])"]
    FFT --> Global["Global FFT Observables:<br/>Harm_Fine, 5-View Skew, PhaseLock, Sub/Alias/Ult"]
    FFT --> ERB["36-Band Cepstral Min-Phase ERBlet Tight Frame<br/>Analytic Subbands z_b,L[m], z_b,R[m]"]
    ERB --> Domains["8 Orthogonal Perceptual Domains (R = 3 +1.0 dB Guard):<br/>Tone×Level, Waveshape, Dyn, AM+Bisp, FM+Spin, Stereo, Phase, Artifacts"]
    Domains --> CI["Internal CI Ceilings &<br/>min_certified_tier"]
    Domains --> Adv["Creator Advisory:<br/>TierFidelityProfile (0 B .dnam-bin, Never Blocks)"]
```

### 1.1 Paired Real-FFT and Minimum-Phase 36-Band ERBlet Tight Frame

`r[qual.uatt.erblet-frame]`

Both offline perceptual qualification and unified differentiable training share one auditory front-end constructed from a 120 ms zero-padded Paired Real-FFT `L + jR` of size $N_{\mathrm{fft}} = 2^{\lceil \log_2(N + \lceil 0.120 f_s \rceil) \rceil}$, producing one-sided stereo spectra $(X_L[k], X_R[k])$ over $[0, f_s/2]$ alongside Subsonic (< 20 Hz), narrowband harmonics, Zwicker aliasing, Ultrasonic (> 20 kHz), and phase spectra.

Over $[20\text{ Hz}, \min(20{,}000\text{ Hz}, 0.48 f_s)]$, $B = 36$ centers sit uniformly along Glasberg–Moore ERB-rate $E(f) = 21.4 \log_{10}(0.00437 f + 1)$ with $C^1$ raised-cosine windows $W_b(k)$ spanning $[E_b - 1.5\Delta E, E_b + 1.5\Delta E]$ and tight-frame normalization achieving Parseval conservation error $2.44 \times 10^{-14}$:

$$|G_b[k]| = \frac{W_b(k)}{\sqrt{\sum_{b'=0}^{35} W_{b'}(k)^2}}, \qquad \phi_b[i] = -\mathcal{H}\lbrace \ln \max(|G_b[i]|, 10^{-4}) \rbrace, \qquad G_{b,\min}[i] = |G_b[i]| e^{j\phi_b[i]}$$

Cepstral minimum-phase spectral factorization reduces causal impulse pre-ringing to -76.7 / -74.0 / -72.5 dB at 183 Hz / 1.4 kHz / 8.2 kHz (> 65 dB cleaner than 3-scale Hann STFT) before 36 critically decimated analytic IFFTs of length $M_b = \mathrm{clamp}(\mathrm{nextPow2}(2 k_{\mathrm{len}}), 64, N_{\mathrm{fft}})$ yield cochlear subbands $(z_{b,L}[m], z_{b,R}[m])$ across native rates ~188 Hz to 12 kHz with physical span $M_{b,\mathrm{phys}} = \lfloor M_b N / N_{\mathrm{fft}} \rfloor$.

### 1.2 Label-Free `R = 3` Repeatability Baseline & Active Perceptual Floor

`r[qual.uatt.repeatability]`

Target hardware variability is measured label-free from `R = 3` post-burn-in identical probe bursts (preceded by 2 burn-in bursts) across both nominal (~-12 dBFS) and quiet (-24..-36 dBFS) input levels without inspecting device labels (`REQ-1.6`, `REQ-1.9`).

For every scalar or vector perceptual feature $d$, its empirical pairwise-max hardware self-distance $d_{\mathrm{rep}} = \max_{(i,j) \in \lbrace(0,1),(0,2),(1,2)\rbrace} d(y_i, y_j)$ is scaled by DNAM's canonical +1.0 dB chi-squared sampling guard $\chi_{\mathrm{guard}} = 10^{0.1} \approx 1.2589$, reporting strictly non-negative excess $(d(\hat{y}, y) - \chi_{\mathrm{guard}} d_{\mathrm{rep}})_+$.

All floor-regularized log-envelopes anchor to one active perceptual floor $\epsilon_{\mathrm{floor}}^2 = \max(10^{-8} \mathrm{RMS}_{\mathrm{act}}^2, \sigma_{\mathrm{noise}}^2)$ (-80 dB relative to active target RMS), eliminating ad-hoc silence-gap masking rules. Deterministic devices yield $d_{\mathrm{rep}} = 0$ and $\gamma_{\mathrm{phase}}^2 = 1.0$, whereas chaotic fuzzes and free-running modulators relax phase lock automatically while enforcing full tonal, waveshape, dynamic, modulation, and stereo fidelity.

For Domain 3 envelope dynamics, each ERBlet frame anchors to a simultaneous broadband masking floor combining the static floor with -45 dB relative to the instantaneous 20 ms stereo target broadband mean-square power $P_{\mathrm{bb,tgt}}[m]$ sampled on the 4 ms frame grid:

$$\epsilon_{\mathrm{dyn}}(b, m) = \max\left(\epsilon_{\mathrm{floor}}^2, 10^{-4.5} P_{\mathrm{bb,tgt}}[m]\right) \cdot \frac{N_{\mathrm{fft}}}{M_b}$$

Silent target passages retain the exact -80 dB static floor for gate and ringing leak detection, while loud narrowband sweeps avoid double-counting sub-threshold chirp aliases already governed by Domain 8.

### 1.3 Eight Orthogonal Perceptual Domains

`r[qual.uatt.eight-domains]`

Every applicable output channel $c$ is evaluated independently across eight orthogonal perceptual domains computed from the shared Paired Real-FFT and Minimum-Phase 36-band ERBlet pass where excited-band gates require $P_{t,b} > 10^{-4} P_{t,\mathrm{peak}}$:

| Domain | Sub-Metrics | Mathematical Definition & Physical Coverage |
| :--- | :--- | :--- |
| **1. Spectral Balance × Level** | `LTAS_max`, `Tone_Zone[0..4]` (dB) | Global 36-ERB max deviation (`LTAS_max`) plus ERB RMS deviations segmented by dry 20 ms RMS into Zone 0 (< -30 dB Gate/Tail), Zone 1 (-30..-18 dB Quiet/Breakup), Zone 2 (-18..-6 dB Nominal), and Zone 3 (> -6 dB Peaks). |
| **2. Harmonics & Waveshape Integrity** | `Harm_Fine` (dB), 5-View `Skew_amp` & `Skew_slope` | Narrowband RMS error on strongly excited harmonic groups (> -30 dB rel peak) plus active-sample (`Zone >= 1`) signed amplitude skewness `S_amp(v) = mu_3(v)/sigma(v)^3` and sample-difference slope skewness `S_slope(v) = mu_3(Delta v)/sigma(Delta v)^3` across fullband plus 4 uniform ~3.3-oct `C¹` log-registers (`[20-250, 120-1500, 600-6000, 2400-min(20_000, 0.48 fs)] Hz` via 2 paired IFFTs). |
| **3. Dynamics & Transient Punch** | `Dyn_env`, `Crest_err` (dB) | Native ERBlet log-envelope RMS excess over repeat and simultaneous broadband masking floor (`Dyn_env`) plus Zone-3 99.9%-ile-to-RMS peak crest factor error (`Crest_err`, detecting limiter rounding and equal-magnitude allpass dispersion). |
| **4. AM & Fuzz Texture** | `AM_Slow`, `AM_Rough` (dB), `AM_SkewBisp` | Input-referenced transfer envelope `G_b[m]` across 12 half-octave bands (edges `[0.75, 1.5, 2.5, 4, 5.5, 8, 11.5, 16, 24, 36, 54, 85, 150] Hz` up to `min(150 Hz, 0.45 f_{s,b})`; 0.75..16 Hz `AM_Slow`, 16..150 Hz `AM_Rough`) via 1D FFT `A[k]` (`0.5 * RMS + 0.5 * max_band`), paired on macro windows (>= 16,384 frames) with Phase-Invariant Diagonal Bispectrum `Re(A[k]^2 * conj(A[2k])) / M^3`. |
| **5. Pitch, Tuning & Sweep Motion** | `FM_Detune`, `FM_Vib` (cents), `Spin ±` (dB-eq) | Energy-weighted instantaneous frequency deviation `1200 * log2(f_inst / fc)` cents across excited bands (120 Hz..6 kHz, `FM_Detune`), 1..16 Hz FM modulation spectrum (`FM_Vib`), and signed antisymmetric temporal cross-flux `sgn(F) * sqrt(\|F\|)` across adjacent ERB pairs and lags 12 / 28 / 60 ms (`Spin ±`). |
| **6. Stereo Spatial Field** | `IC`, `Tail_IC`, `IPD/ITD`, `ILD`, `ILD_mod` | 25 ms smoothed `\|C_LR\|/sqrt(P_L P_R)` globally (`IC`) and inside Zone 0 (`Tail_IC`), normalized complex cross-coherence `(C_LR_re, C_LR_im) / sqrt(P_L P_R)` (`IPD/ITD`), active mean `ILD`, and 0.75..32 Hz instantaneous `ILD_mod`. |
| **7. Coherence-Gated Phase Lock** | `PhaseLock_dB` | Summed over 3 macro regions ([20–250, 250–2500, 2500–20000] Hz) with `coh_r > 0.15` before clamping (-120.0 dB when all regions have `coh_r <= 0.15`); catches polarity flips (+6.0 dB) and micro-lags when coherent. |
| **8. Out-of-Band & Aliasing Artifacts** | `Subsonic`, `Alias_Zwicker`, `Ultrasonic` (dB) | Excess above `P_sub,t + 1e-6 * P_aud,t` (< 20 Hz, -60 dB floor), `2 * P_ult,t + 1e-6 * P_aud,t` (> 20 kHz), and `P_tgt[g] + chi_guard * P_rep[g] + M_Zwicker[g]` across 12 Hz groups (-27 / -10 dB/ERB downward/upward spreading, -18 dB tone offset, -75 dB abs floor). |

For Domain 7 (`PhaseLock_dB`), macro-region coherence and repeatability-guarded phase error sum region energies strictly before log conversion to avoid Jensen bias:

$$\mathrm{coh}_r = \mathrm{clamp}\left(1 - \frac{0.5 E_{\mathrm{rep},r}}{S_{\mathrm{rep},r}}, 0, 1\right), \qquad \text{PhaseLock}_{\text{dB}} = 10\log_{10}\left(\frac{\sum_{r: \mathrm{coh}_r > 0.15} \mathrm{coh}_r \frac{\max(0, E_r - \chi_{\mathrm{guard}} E_{\mathrm{rep},r})}{S_r + \chi_{\mathrm{guard}} E_{\mathrm{rep},r}}}{\sum_{r: \mathrm{coh}_r > 0.15} \mathrm{coh}_r}\right)$$

---

## 2. Device-Agnostic Quality Evaluation (Zero Subjective Carve-Outs)

DNAM applies one single, objective, signal-measured standard per tier across all hardware device classes, from clean preamps and LTI cabinets to high-gain tube heads, self-oscillating resonant filters, stereo modulation rigs, and extreme comparator fuzzes.

### 2.1 Sub-Sample Clock Jitter Floor (8 kHz)

`r[qual.eval.jitter-floor]`

At $f_s = 48\text{ kHz}$, an uncompensated converter clock drift or USB stream startup jitter of 0.05 samples (1 µs) introduces a phase error $\Delta\phi = 2\pi \frac{8000}{48000}(0.05) = 0.052\text{ rad}$ (3°) at 8 kHz. This phase error imposes a mathematical time-domain subtraction ceiling of $20 \log_{10}(0.052) = -25.6\text{ dB}$ unless sub-sample jitter is aligned during calibration as specified in [capture_and_alignment.md §1.5](../training/capture_and_alignment.md#15-multi-regime-sub-sample-hardware-latency-alignment).

### 2.2 Signal-Measured Thermal Hiss Floor (Noise-Floor Limited Criterion)

`r[qual.eval.thermal-hiss]`

Deterministic models must not memorize random analog thermal noise. Whenever measured target-to-floor SNR lies below a tier's requirement and the residual stays within +1.0 dB of the measured repeatability floor, qualifying bands satisfy their acceptance gate without distorting raw reported domain telemetry.

During Pass 2A–2C differentiable optimization ([webgpu_and_varpro_solver.md §2.2](../training/webgpu_and_varpro_solver.md#22-pass-2a2c--constructive-wire-snapped-strip-booster--macro-capsule-polish)), empirical macro-region coherence $\gamma_r^2$ gates phase lock via smooth $C^1$ ramp $g_{\mathrm{coh}}(\gamma_r^2)$ over $[0.15, 0.25]$, while per-domain residuals $e_d$ above repeatability floor $f_d$ apply smooth $C^1$ excess $\phi_{\mathrm{ex}}$ with deterministic fallback $\gamma_r^2 = 1.0, d_{\mathrm{rep}} = 0.0$ when `R = 1`:

$$g_{\mathrm{coh}}(\gamma_r^2) = \frac{1}{2}\left(1 - \cos\left(\pi \mathrm{clamp}\left(\frac{\gamma_r^2 - 0.15}{0.10}, 0, 1\right)\right)\right)$$

$$\phi_{\mathrm{ex}}(e_d; f_d, \epsilon_s) = e_d \quad (f_d \le 0), \qquad \phi_{\mathrm{ex}}(e_d; f_d, \epsilon_s) = \frac{1}{2}\left((e_d - f_d) + \sqrt{(e_d - f_d)^2 + \epsilon_s^2}\right) - \frac{1}{2}\left(-f_d + \sqrt{f_d^2 + \epsilon_s^2}\right) \quad (f_d > 0)$$

Whenever $f_d \le 0$ (including deterministic `R = 1` targets), $\phi_{\mathrm{ex}}$ returns $e_d$ identically with zero gradient attenuation. For linear metrics, $f_d = \chi_{\mathrm{guard}} d_{\mathrm{rep},d}$ and $\epsilon_s = 0.05 \tau_{\mathrm{Ultra},d}$; when gating squared domain residuals $\mathcal{L}_{t,d}^{\mathrm{raw}}$ at variance scale $\tau_{t,d}^2$, both $f_{d,\mathrm{sq}}$ (converted from linear `RepeatabilityBaseline` distances into the matching squared residual units) and $\epsilon_{s,\mathrm{sq}} = 0.05 \tau_{\mathrm{Ultra},d}^2$ MUST match the squared units of $\mathcal{L}_{t,d}^{\mathrm{raw}}$.

### 2.3 Universal Label-Free Quality Scope

`r[qual.eval.metric-scope]`

All targets share one universal evaluation contract with zero archetype or device-family carve-outs (`REQ-1.9`). Every target is scored jointly across the eight UATT domains (`ref[qual.uatt.eight-domains]`) and LUFS loudness parity (`ref[arch.topology.auto-unity-leveling]`), parameterized solely by its empirical target repeatability profile measured strictly from target $(x, y)$ pairs (`ref[qual.uatt.repeatability]`).

Phase-lock error ratios and spectral balance limits remain distinct criteria: for a noiseless sinusoid with constant gain error, -20, -26, and -30 dB error ratios permit roughly 0.92, 0.45, and 0.28 dB of attenuation versus 0.35, 0.15, and 0.10 dB tier LTAS limits.

### 2.4 Quiet Signal, Autonomous Output & Muted Outputs

`r[qual.eval.quiet-vs-muted]`

An output whose active signal exceeds its measured broadband noise floor by more than 6.0 dB—even when quiet in absolute dBFS, such as a minimum-volume stem that attenuates without muting—is classified as active and evaluated under active-output rules. An independently confirmed nonzero signal in the evaluated selection is also active even below that threshold, and sustained tails or autonomous oscillators can remain active even when external inputs are silent.

Only an output within 6.0 dB of its measured noise floor and corroborated by valid target-side and noise evidence can be classified as genuinely muted, in which case its residual must stay at or below that measured floor. Being below 6.0 dB alone never establishes a mute, and another output channel's level never establishes mute status.

Noise-floor evidence must account for all relevant input channels, returns, control settings, and output histories. For an independently established exact zero floor and exact-silent target, evaluate the muted-output rule in the linear domain: zero residual passes and nonzero residual fails.

---

## 3. Hard Safety Gates vs. Non-Blocking Creator Advisory

`r[qual.advisory.non-blocking]`

DNAM cleanly partitions mandatory physical/container safety enforcement from non-blocking perceptual fidelity diagnostics (`REQ-2.2`, [ADR-0027](../../adr/0027-min-phase-erblet-uatt-metrics-and-advisory-fidelity.md)):

| Governance Boundary | Enforced Surface & Creator Contract |
| :--- | :--- |
| **Mandatory Safety Gates (Blocking)** | Three-phase Control-Space Audit bounds (`BIBO`, Lyapunov, `H2`, `[STAB-ZERO-DC]`), `REQ-7.2 ±1e9` finite rail safety, 64 B wire framing / CRC-32C / suite-agile PQC signatures, and auto inter-tier loudness trim (`<= 0.05 LU`, `REQ-5.4`) enforce fail-closed rejection. |
| **Creator Advisory (0 B `.dnam-bin`)** | Layer 0 `.dnam-bin` carries zero perceptual score payload (0 B overhead); Layer 1 `.dnam` `TierProfile` carries optional `fidelity_profile` (`schema_version = 1`) with 8-domain telemetry and `meets_reference_profile` per the canonical JCS schema ([dnam_binary_format.md §5](../containers/dnam_binary_format.md#5-canonical-dnam-json-header-schema), [project_container_format.md §1.2](../containers/project_container_format.md#12-rfc-8785-jcs-project-manifest)). |
| **Progressive Plain-English UX** | Host tools emit `FidelityAdvisoryReport` plain-English callouts strictly for diverged domains alongside an expandable 8-domain breakdown, Target vs. Model A/B auditioning, and Export / Publish Anyway, never blocking signing or publishing. |

---

## 4. Canonical 4-Tier Quality Benchmark Matrix

`r[qual.tiers.benchmark-matrix]`

Each compile-time fixed-capacity tier (Lite, Full, Pro, Ultra; 1, 2, 4, or 8 homogeneous `[L -> M -> D -> S] × 4 + [L_4 -> M_4 -> L_5]` strips carrying 8, 16, 32, or 64 stereo lanes and 28 readout features/strip; see [sona_architecture.md §2.1](sona_architecture.md#21-lower-block-triangular-arena-hierarchy)) executes natively in Live mode (2× 31-tap `HB31_LIVE` upsampler + 47-tap sinc-equalized `DECIM47_LIVE` downsampler, `<= 0.023 dB` at <= 20 kHz, `<= -51.7 dB` stopband, PDC = 20 / 20 / 3 across 44.1..96 / 176.4..192 / 352.8..384 kHz) and Master mode (4× 63/23-tap + `Box2` + 63-tap `DECIM63_MASTER`, PDC = 38 / 32 / 3) under host-rate perimeter parity (`f_{s,vm} == f_{s,host}`).

Qualification is mode-matched: Lite and Full certify in Live 2× mode, Pro and Ultra certify in Master 4× mode, and single-weight Live ↔ Master ↔ 384 kHz linear/small-signal active-strip passband parity stays within < 0.06 dB across 0..20 kHz (`REQ-5.5`), keeping Lite hot L1D at 4,032 B (63 CL, 16× = 63.0 KiB ≤ 64 KiB, `REQ-6.1`) with zero-latency tier switching (`REQ-5.4`).

Universal internal CI qualification trains a single canonical `.dnam-proj` container per archetype, parametric when $P > 0$ and fixed when $P = 0$, certifying all four runtime capacity tiers (Lite, Full, Pro, and Ultra) across an 18-archetype black-box matrix and multi-rate parity (44.1..384 kHz in Live 2× and Master 4×) with zero pretraining and zero archetype carve-outs (REQ-1.9, REQ-2.2, REQ-2.5, REQ-5.2, REQ-5.5, REQ-5.6).

Because Reference Pivot $w^\star$ anchors the active core while algebraic origin shift centers the runtime control plane at declared default $(s_0, \mathbf{u}_0)$ with 0 idle static MACs and exact mute support, one trained `.dnam-proj` capture simultaneously certifies a symmetric six-level generalization ladder (L1 through L6) partitioned by control arity (fixed active pivot and declared default, 1-axis variation, or multi-control variation) crossed with stimulus regime (in-sample stored capsules versus out-of-sample unseen holdouts).

Every fidelity evaluation keeps each control strictly inside its captured bounds and audited `[CLAMP-RANGE]`, `[CLAMP-SWITCH]`, and `[CLAMP-CORNER]` `conditional_bounds`, while out-of-box clamped boundary coordinates undergo three-phase Bernstein BIBO and ±100 / ±1e9 finite rail verification:

| Level | Control Arity & Coordinate Domain | Audio Stimulus | Primary Invariant Isolated & 4-Tier Gate (`t >= min_certified_tier`) |
| :--- | :--- | :--- | :--- |
| **`L1` — Fixed Pivot & Default, In-Sample** | Active `ReferencePivot` `w⋆` (`STMC_FLAG_REFERENCE_PIVOT`) plus declared `DefaultOrigin` `(s₀, u₀)` idle/mute check | Stored `w⋆` and `(s₀, u₀)` `INPC` / `STMC` stems | Active SONA core expressiveness, constructive booster fit, and idle origin exactness: 1.0× 8-Domain UATT ceilings (`is_holdout = false`), coherence-gated `UattScore` + JND monotonicity, <= 0.05 LU loudness parity (REQ-5.4), `[STAB-ZERO-DC]`, exact +0.0 `AFARS(s₀, u₀)`, and `ref[qual.eval.quiet-vs-muted]` mute compliance. |
| **`L2` — Fixed Pivot & Default, Out-of-Sample** | Active Reference Pivot `w⋆` plus declared default `(s₀, u₀)` (all archetypes) | Unseen 48 kHz holdout + -24..-36 dBFS quiet probe | Audio generalization, quiet noise/gate floor, and muted-default silence: 1.5× holdout UATT ceilings (`is_holdout = true`), `ref[qual.eval.quiet-vs-muted]` verification on `w⋆` and `(s₀, u₀)`, and JND monotonicity. |
| **`L3` — 1 Axis, In-Sample** | Stored single-axis 9-knot symmetric V-fold `MODE_A_SWEEP` stems and single-switch stems (`P >= 1`) | Stored 1-axis V-fold / single-switch `INPC` / `STMC` stems | Möbius `Padé-[1/1]` 1D spline and Helmert ANOVA switch fit across interior-anchored sweeps: 1.0× ceilings on >= 25 s stems (1.5× on sparse stems), JND monotonicity, and active `UattScore` improvement over frozen `w⋆`. |
| **`L4` — 1 Axis, Out-of-Sample** | Pivot-anchored unseen 1-axis perturbations around active `w⋆` (corners, off-knot interior, and 1-D `MODE_A_SWEEP`, `P >= 1`) | Unseen 48 kHz holdout audio | Single-axis audio generalization and pot-taper interpolation within captured bounds: 0 ULP `AFARS(s₀, u₀) == 0` origin invariance, 1.5× holdout ceilings, JND monotonicity, and active control response on Ultra and REQ-5.6 Lite-stripped `.dnam`. |
| **`L5` — >= 2 Controls, In-Sample** | Stored Pullback Fisher (D-Optimal) 2D/3D interior probes and Strength-2 OA multi-switch stems (`P >= 2`, when present) | Stored multi-control `INPC` / `STMC` stems | Vanishing-boundary 2D/3D `AFARS` coupled-clique and switch-conditioned interaction fit (omitted when `P <= 1` or additive residuals stay within noise): 1.0× ceilings on >= 25 s stems (1.5× on sparse stems), JND monotonicity, and active response. |
| **`L6` — >= 2 Controls, Out-of-Sample** | Unseen multi-control holdout poses (multi-knob corners, active interior, switch+range, and multi-axis `MODE_A_SWEEP`, `P >= 2`) | Unseen 48 kHz holdout audio | Non-additive cross-control physical coupling within captured + `conditional_bounds`: 1.5× holdout ceilings, JND monotonicity, Ultra + Lite-stripped active response, and < 1.5 µs Bernstein `AFARS` BIBO + out-of-box `[CLAMP-CORNER]` safety. |

Per-tier 8-Domain UATT ceilings across the generalization ladder are:

| Domain / Sub-Metric (Internal CI Ceilings) | Lite (1 Strip / 8 Lanes) | Full (2 Strips / 16 Lanes) | Pro (4 Strips / 32 Lanes) | Ultra (8 Strips / 64 Lanes) | Holdout / Topology Scope |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **1a. Global ERB `LTAS_max` (dB)** | `<= 0.75` | `<= 0.35` | `<= 0.15` | `<= 0.10` | 1.5× on sparse holdouts |
| **1b. Worst `L_in` Zone RMS (dB)** | `<= 1.50` | `<= 0.90` | `<= 0.50` | `<= 0.30` | Zones 0..3 (< -30 to > -6 dB) |
| **2a. Narrowband `Harm_Fine` (dB)** | `<= 3.0` | `<= 2.0` | `<= 1.2` | `<= 0.8` | Harmonic groups > -30 dB rel peak |
| **2b. 5-View Signed `Skew_amp / Skew_slope`** | 0.35 / 0.80 | 0.22 / 0.50 | 0.12 / 0.25 | 0.08 / 0.15 | Fullband + 4 log-registers (`R = 3` guarded) |
| **3. `Dyn_env / Crest_err` (dB)** | 2.00 / 1.50 | 1.20 / 0.90 | 0.75 / 0.50 | 0.45 / 0.30 | Repeat-guarded env + Zone-3 crest |
| **4. `AM_Slow / AM_Rough` (dB)** | `<= 1.20` | `<= 0.75` | `<= 0.45` | `<= 0.30` | 0.75..150 Hz transfer modulation |
| **5. `FM (Vib/Det) / Spin ±` (c / dB)** | `15c / 0.80` | `10c / 0.50` | `6c / 0.30` | `4c / 0.15` | Vibrato, detune, & Barberpole flux |
| **6. Stereo `IC / IPD / ILD dB`** | 0.10 / 0.25 / 1.5 | 0.06 / 0.15 / 0.9 | 0.03 / 0.08 / 0.5 | 0.02 / 0.05 / 0.3 | Stereo I/O (`1→2`, `2→2`), incl. `Tail_IC` |
| **7. Coherence-Gated `PhaseLock` (dB)** | `<= -18.0` | `<= -23.0` | `<= -30.0` | `<= -34.0` | Active iff `coh_r > 0.15` (-16..-32 dB holdouts) |
| **8. `Subsonic / Alias_Zwicker / Ultrasonic` (dB)** | `<= 9.0` | `<= 6.0` | `<= 3.0` | `<= 1.5` | Excess above OOB / Zwicker masking |

### 4.1 Internal CI Stratification, Coherence-Gated `UattScore` & JND Monotonicity

`r[qual.tiers.stratification]`

When an idealized standalone VM oracle proves that a complex rig's irreducible mathematical DOF ceiling exceeds a lower tier's global CI floor (for instance, > 5 simultaneous crossover bands or dense FDN tails exceeding Lite's 4,032 B hot footprint), internal CI stratifies acceptance via a fixture-level `min_certified_tier` rather than loosening global Lite ceilings (`REQ-1.9`, `REQ-5.2`).

Waiving a lower tier purely from a failed blind capture run without a standalone oracle proof is prohibited. On every adjacent tier pair (`lo -> hi`), CI enforces three conjunctive monotonicity invariants over a ceiling-normalized, fail-closed composite `UattScore` (`NaN -> +inf`):

1. **No New Ceiling Breach:** Every domain satisfying `lo`'s tier ceiling remains within `hi`'s ceiling, and certified tiers satisfy `meets_reference_profile`.
2. **Composite Non-Regression:** `UattScore(hi) <= UattScore(lo) + 1e-4`, paired with `<= 0.05 LU` loudness parity (`REQ-5.4`) and Zero-DC stability.
3. **Per-Domain JND Guard (`hi_d <= lo_d + eps_JND,d`):** Bounds regressions to 0.05 dB (LTAS/DynEnv/Crest), 0.10 dB (ZMax), 0.25 dB (coherent PhaseLock when `coh_r > 0.15`, Subsonic/Alias/Ultrasonic), and 0.03 (Harm/Skew/Spin).

### 4.2 Qualification Floors Are Not Solver Stopping Criteria

`r[qual.tiers.floors-not-stopping-criteria]`

The 8-Domain UATT ceilings above (`PhaseLock` <= -18 / -23 / -30 / -34 dB, `LTAS_max` <= 0.75 / 0.35 / 0.15 / 0.10 dB, and Domains 1b–8 bounds) are minimum internal CI qualification floors, never solver stopping criteria or early-exit threshold stops (`REQ-2.1`, `REQ-5.2`).

SONA maximizes per-tier perceptual fidelity inside the fixed compile-time hardware and 64 KiB L1D budgets (`ref[arch.tiers.maximize-quality-within-budget]`, [sona_architecture.md §2.2](sona_architecture.md#22-hardware--dsp-benchmark-summary)) via Reference Pivot $w^\star$ SIMO Circuit-Union seeding, MST-rooted per-window P = 0 homotopy solves, and Helmert-gauge Joint Sparse Functional-ANOVA AFARS assembly.

Upper tiers boost progressively in mode-matched Live 2× (Lite/Full) and Master 4× (Pro/Ultra) graphs by locking lower tiers at binary16 wire precision with cached `(y_strips_<t, s_core_<t)` and `W_ro,t = 0` inside stop-gradient `VM_t`, paired with Empirical-Fisher L-BFGS and damped Gauss-Newton polish (`ADR-0030`).
