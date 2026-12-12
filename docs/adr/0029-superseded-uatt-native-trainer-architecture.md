---
id: ADR-0029
title: "UATT-Native Two-Scale Trainer, Repeatability-Budget Dual Optimization, Joint 4-Tier STE-QAT & Stereo Divergence Control Fit"
status: superseded
version: "4.0.0"
date: "2026-12-06"
supersedes: []
superseded_by: ADR-0030
specs:
  - ../specs/training/webgpu_and_varpro_solver.md
  - ../specs/architecture/psychoacoustic_quality_and_tiers.md
  - ../specs/architecture/sona_architecture.md
  - ../specs/training/capture_and_alignment.md
  - ../specs/training/control_space_audit.md
  - ../specs/training/iterative_resume_and_caching.md
  - ../specs/containers/project_container_format.md
  - ../specs/sdks/rust_sdk.md
  - ../specs/sdks/typescript_sdk.md
requirements:
  - REQ-1.5
  - REQ-1.6
  - REQ-1.9
  - REQ-2.1
  - REQ-2.2
  - REQ-4.1
  - REQ-4.2
  - REQ-4.3
  - REQ-5.1
  - REQ-5.2
  - REQ-5.3
  - REQ-5.4
  - REQ-8.5
---

# ADR-0029: UATT-Native Two-Scale Trainer, Repeatability-Budget Dual Optimization, Joint 4-Tier STE-QAT & Stereo Divergence Control Fit

This architectural decision record formalizes the **SONA v4.0 UATT-Native Trainer Architecture** across [webgpu_and_varpro_solver.md](../specs/training/webgpu_and_varpro_solver.md), [psychoacoustic_quality_and_tiers.md](../specs/architecture/psychoacoustic_quality_and_tiers.md), [sona_architecture.md](../specs/architecture/sona_architecture.md), [capture_and_alignment.md](../specs/training/capture_and_alignment.md), [control_space_audit.md](../specs/training/control_space_audit.md), [iterative_resume_and_caching.md](../specs/training/iterative_resume_and_caching.md), [project_container_format.md](../specs/containers/project_container_format.md), [rust_sdk.md](../specs/sdks/rust_sdk.md), and [typescript_sdk.md](../specs/sdks/typescript_sdk.md), fulfilling [REQ-1.5, REQ-1.6, REQ-1.9, REQ-2.1, REQ-2.2, REQ-4.1–REQ-4.3, REQ-5.1–REQ-5.4, REQ-8.5](../requirements/system_goals_and_requirements.md).

It extends [`ADR-0027`](0027-min-phase-erblet-uatt-metrics-and-advisory-fidelity.md) and [`ADR-0025`](0025-superseded-unified-runtime-and-non-causal-trainer-attention.md) without superseding their perceptual or attention definitions, adds **`0 B`** to `.dnam-bin` / `.dnam` wire formats, adds **`0`** branches or cycles in `dnam-kernels` / `dnam-vm` (`REQ-6.1`, `REQ-6.2`), preserves unified `Live 2×` / `Master 4×` `Box2` parity (`ADR-0026`), and preserves exact unwhitened `256 × 256` `uplo='U'` `STAT` sufficient statistics (`REQ-5.3`). All line anchors below reflect the baseline SONA v4.0 tree (`HEAD = 875f766`, where `MAX_ULTRA_PHASE_LOCK_REGRESSION_DB` is already renamed and Pass 5 monotone repair is retired by Pillar 4).

---

## 1. Context & Problem Statement

While [`ADR-0027`](0027-min-phase-erblet-uatt-metrics-and-advisory-fidelity.md) replaced the legacy 8-loss / 4-metric filterbank stack with the Minimum-Phase 36-band `ERBlet` Tight Frame (`UattLossEvaluator` + `UattEvaluator`), auditing the outer solver loop across `dnam-train` and `dnam-capture` revealed six coupled structural defects inherited from the legacy scalar-`bESR` pipeline:

| Naive Formulation | Failure Mechanism | Audible or Numerical Consequence |
| :--- | :--- | :--- |
| **Wet-Target Envelope `DryGuide` Proxy** | `SharedUattLossEvaluator::new_with_noise_pair` (`config.rs:236-272`) fabricates `dry_guide = 0.5 * (target_l + target_r)` from wet outputs across `hybrid.rs:555-564` and `windows.rs:105-114`, while `#7` FiLM (`contrastive_film.rs:130-135`) passes only `st.in_l`. | Reverb tails, compression, and limiting shift `DryGuide` Zones `0..3` relative to certification and blind `#7` FiLM to stereo right-channel stimuli. |
| **Single-Take 3-Bin FFT Coherence Heuristic** | `UattLossCache::build` (`cache.rs:157-194`) ignores Stage A's `R = 3` `RepeatabilityBaseline` (`stage_b_backbone.rs:491-535`) and forces `glob_coh[k] = raw_c.max(0.5)` above `4 ×` noise. | Any single take of a free-running LFO, chorus, or rotary is locally smooth over 3 bins, causing `w_phase_lock` (`0.20 -> 1.00`) to crush modulation depth. |
| **Static Homotopy Weights, Weighted Breakdown Bias & Scalar `PhaseLock` Vetoes** | Static homotopy weights ignore per-tier `UattThresholds`; `UattLossBreakdown` (`loss.rs:255-284`) stores weighted terms (biasing `10 log10(bd.phase_lock)` by `10 log10(w_phase_lock)`); `MAX_ULTRA_PHASE_LOCK_REGRESSION_DB` (`0.75 dB`, `windows.rs:229`) vetoes spectral/dynamic wins; Phase 2C stops on `|Δphase_lock|` (`hybrid.rs:495-502`). | Distorts diagnostic PhaseLock readouts by `-6.99 dB`, blocks genuine multi-domain Pareto improvements, and halts early before non-phase domains converge. |
| **Short `21–85 ms` Windows & Destructive Post-Pass-2 VarPro Overwrites** | `hybrid.rs:359` caps training blocks at `<= 4,096` frames (`21–85 ms` @ `48 kHz`), while `stage_b_backbone.rs:491-535` runs Pass 2 `STE-QAT` (`qat_polish.rs:32-165`) *before* Pass 3 `G_ERB` quadratic WLS (`pass3_varpro.rs:89-160`). | Captures `< 1/15` of a `0.75 Hz` LFO cycle, truncates `200–1,000 ms` tails/sag, starves `DryGuide` zones, and lets `G_ERB` overwrite `w_ro` blind to 6 of 8 UATT domains. |
| **Post-Hoc Zero-Gradient Alpha-Blending Monotone Cascade** | `qat_polish.rs:32-165` optimizes `Ultra` only (`matryoshka.rs:142-266` has no monotone penalty); Pass 5 (`pass5_emit.rs:138-171`, `monotone.rs:242`, `uatt_check.rs`) scans discrete `alpha ∈ [0.98..0.0]` scales on `Arena 1..3` deltas post-hoc. | Zero-gradient blending collapses `alpha -> 0` on hard rigs, making `Full`/`Pro`/`Ultra` collapse onto `Lite` and discarding `-46.5 dB` upper-tier models. |
| **Decoupled `Stage B` / Brittle `spectral_bus` Cutoffs & Partial-Domain Mono `Stage C`** | `backend.rs:67` hardcodes `is_stereo: false`; `point_gn/{passes,scoring}.rs` zero `harm_fine`, `skew_5view`, `mod_am`, `bispectrum`, `fm_spin`, `stereo`, `env_ot`, and `oob`; `spectral_bus.rs:94-112` rejects `-44.15 dB` candidates over `+0.24 dB` cutoffs; `Stage B` drops control lanes on `StarCenter`. | Blinds `Stage C` to stereo spatial motion, waveshape, modulation, and aliasing; leaves `Arena 0` control lanes unpopulated; discards huge spectral-bus gains. |

---

## 2. Decision & Counterexample Matrix

```mermaid
flowchart TD
    subgraph P1["Pass 1: Physics Probe and R=3 Repeatability"]
        A1["Aligned Stereo Dry/Wet + R=3 Repeatability Bursts"] --> A2["Modal/Delay/LFO Seed + RepeatabilityBaseline (coh_r, d_rep, floor)"]
    end

    subgraph P2AB["Pass 2A and 2B: Fast-Scale Multi-Zone Basin Discovery"]
        B1["Dry-Input DryGuide Stratified Windows (Zones 1-3 Guaranteed)"] --> B2["Pass 2A Screening + Multi-Domain Linear Gate"]
        B2 --> B3["Pass 2B Multi-Stem Contrastive FiLM AdamW (Stereo DryGuide + Control Anchor)"]
    end

    subgraph P2C["Pass 2C: Macro-Capsule Adaptive-Dual Polish"]
        C1["Streaming 16,384-Frame BPTT -> Full-Capsule MinPhaseErbletBank"] --> C2["Outer-Boundary Repeatability-Budget Dual Ascent (Fixed in Line Search)"]
        C2 --> C3["Nested 4-Tier L-SSBroyden (Stopping on |dUATT| < 0.01 dB/epoch)"]
    end

    subgraph P3["Pass 3: Mid-Stage Analytical G_ERB VarPro Warm-Start"]
        D1["Coherence-Gated G_ERB WLS Readout Warm-Start (Skipped when coh <= 0.15)"] --> D2["Composite 8-Domain UATT Acceptance Gate (Zero Blind Overwrite)"]
    end

    subgraph P2D["Pass 2D: Joint 4-Tier Macro STE-QAT and Frozen STAT"]
        E1["Wire-Snapped fp16/f32 Forward + Shadow-Weight AdamW on Macro Capsule"] --> E2["Stop-Gradient Adjacent-Tier Monotone Hinge + Arena-Scoped PCGrad"]
        E2 --> E3["Frozen-Feature Unwhitened 256x256 uplo='U' STAT Contraction"]
    end

    subgraph P4["Pass 4: Unified Stereo 8-Domain Control-Bus Fit and GRA"]
        F1["Per-Stem STMC vs StarCenter UATT Divergence -> Active 8-Domain Weights"] --> F2["Stereo-Aware 31-Slot Adjoint Solve (is_stereo = !mono_out)"]
        F2 --> F3["8-Domain Sensitivity Norms -> GRA RowSensitivityWeights + Convex-Hull BIBO"]
    end

    subgraph P5["Pass 5: Pure Host Parity, LUFS Calibration, Safety and Export"]
        G1["Deterministic SonaVm 4-Tier Render + <= 0.05 LU Trim + Bounded Zero-Fallback"] --> G2["Hard Safety Gates ([STAB-ZERO-DC], Rail Burst) + Repeatability-Aware 8-Domain UATT"]
    end

    A2 --> B1
    B3 --> C1
    C3 --> D1
    D2 --> E1
    E3 --> F1
    F3 --> G1
```

### 2.1 Pillars 1–5 & Frozen Fast-Lane Decisions

| Mechanism & Spec Rule | Canonical `SONA v4.0` Selection (`ADR-0029`) | Counterexample to Naive Formulation |
| :--- | :--- | :--- |
| **Pillar 1 — Dry-Input `DryGuide` & Empirical `R = 3` Coherence / Deadbands** (`ref[train.pipeline.physics-probe]`, `ref[qual.uatt.repeatability]`, `ref[qual.eval.thermal-hiss]`) | Derive `DryGuide = 0.5 * (in_l + in_r)` (or `in_l` when single-input) identically across Pass 2, `#7` FiLM, `Stage C`, and Pass 5 via `build_dry_guide_signal`; plumb `Option<&RepeatabilityBaseline>` (`deterministic(...)` fallback for `R = 1`) into `UattLossCache` using macro-region coherence `gamma_r^2`, smooth `C¹` ramp `g_coh` over `[0.15, 0.25]`, empirical `skew_gate = max(1 - mean_gamma_phase, 0.05)`, and `C¹` repeat excess `phi_ex(e_d; f_d, eps_s)` returning `e_d` identically when `f_d <= 0` and matching squared residual units (`f_{d,sq}`, `eps_{s,sq} = 0.05 * tau_{Ultra,d}^2`) for `L_{t,d}^raw`. | Wet-target `DryGuide` shifts Zones `0..3` on compressors and reverbs, while single-take 3-bin coherence forces `glob_coh >= 0.5` on unsynced LFOs and a discontinuous `0.15` step breaks `L-SSBroyden`; smooth `g_coh` and exact-identity-at-zero `phi_ex` preserve `< 1e-6` central-FD accuracy without attenuating deterministic gradients. |
| **Pillar 2 — Unweighted `UattDomainRawLoss`, Outer-Boundary Dual Ascent & `|ΔUATT|` Governance** (`ref[train.pipeline.backbone-trajectory-opt]`, `ref[qual.tiers.floors-not-stopping-criteria]`) | Store exact unweighted scalar residuals in `UattLossBreakdown.raw` (`PhaseLock_dB = 10 log10(max(raw.phase_lock, 1e-12))`); normalize active domains by unit-matched `UattThresholds` variance `tau_{t,d}^2` (`am_mod_db(t)^2` in dB^2 for `mod_am`); project dual shares `pi_{t,d}^(k)` via bounded entropic mirror ascent (`eta_dual = 0.25`) onto the capped simplex (`sum = 1`, `[0.015, 0.45]`) and set `w_{t,d} = pi_{t,d} / tau_{t,d}^2` **strictly at outer block boundaries** followed by `SsBroydenState::reset_history()`; accept candidates by unweighted `UATT_Score` (`<= 0.25 dB` Ultra regression, no passing Ultra domain `> 1.25`), stop on `|ΔUATT_Score_3| < 0.01 dB/epoch`, and gate Phase 2A `linear_only` across all active domains. | Weighted `bd.phase_lock` reports `-6.99 dB` bias when `w_phase_lock = 0.20`; spurious `(ln 10 / 10)^2` scaling mis-sizes decibel domains; mid-line-search weight drift violates Strong Wolfe conditions (`s^T y <= 0`); `0.75 dB` `PhaseLock` vetoes block `-44 dB` multi-domain wins; scalar `|Δphase_lock|` halts before `Mod_AM`/`LTAS`/`Stereo` converge. |
| **Pillar 3 — Two-Scale Sample-Rate-Invariant Macro BPTT & Reordered `Pass 3` `G_ERB` Warm-Start** (`ref[train.pipeline.backbone-trajectory-opt]`, `ref[train.pipeline.nested-varpro-schur]`) | Scale 1 (`Pass 2A/2B`) runs `K_win = 3` dry-`DryGuide`-stratified `85.33 ms` windows (`N_fast = clamp(round(0.08533 * fs), 2048, 16384)`, masking `< 24 Hz` slow terms); Scale 2 (`Pass 2C/2D`) runs `N_macro = min(N_active, round(2.0 * fs))` (`65,536..120,000` @ `48 kHz`, `<= 24,000` in fast threshold-stop mode) via streaming `16,384`-frame chunked BPTT (`~64 KiB`/chunk boundary state, `O(C_chunk)` RAM) + one full-capsule `MinPhaseErbletBank` pass (`<= 15.0 KiB` SRAM); Pass 3 `G_ERB` runs **before Pass 2D** (skipping when incoherent, committing only on composite `UATT_Score`). | Fixed `4,096`-frame (`85 ms`) windows miss `0.75 Hz` LFO cycles (`< 1/15` cycle) and halve duration at `96 kHz`, whereas streaming `16,384`-frame BPTT matches monolithic BPTT to `< 1e-12` within `512 MiB` WASM / `1.5 GiB` WebGPU budgets and prevents post-QAT `Pass 3` from overwriting nonlinear UATT domains. |
| **Pillar 4 — `Pass 2D` Joint 4-Tier Macro `STE-QAT`, Stop-Gradient Monotone Hinge & Frozen `STAT`** (`ref[train.pipeline.joint-qat-monotone-and-stat]`, `ref[train.pipeline.host-parity-and-export]`, `ref[container.proj.stat-uplo-u]`) | Optimize all nested tiers `0..=max_tier` jointly on wire-snapped `binary16` models over the macro capsule using common-scale residuals `m_tilde_{t,d} = raw_{t,d} / tau_{3,d}^2` and a stop-gradient monotone hinge (`mu_mono = 2.0`, `delta_margin = 0.02`) folded analytically into domain weights ahead of one ERBlet backward pass + `Arena-Scoped PCGrad`, selecting by `(monotone_violation_count, composite_matryoshka_uatt_score)`; contract `256 × 256` `uplo='U'` `STAT` once on frozen post-Pass 2D wire features; simplify Pass 5 to pure parity, `<= 0.05 LU` trim, safety gates, and single-pass `alpha = 0.0` zero-fallback fail-safe. | Differentiating without `sg(m_tilde_{t-1,d})` actively degrades `Lite` (`Arena 0`) to make `Full` appear monotone; post-hoc Pass 5 alpha-blending collapses `Arena 1..3` deltas to `alpha -> 0`; single-tier `STE-QAT` misses `fp16` rounding regressions between adjacent tiers. |
| **Pillar 5 — Stereo 8-Domain Divergence `Stage C`, `#7` FiLM & `GRA` `RowSensitivityWeights`** (`ref[train.pipeline.control-projection-fit]`, `ref[train.pipeline.offline-attention]`, `ref[repo.code.universal-black-box]`) | Propagate actual `is_stereo = !mono_out`, shared `RepeatabilityBaseline`, and dry `DryGuide` across `Stage C` and `#7` FiLM; derive per-stem 8-domain divergence weights `w_{s,d}^StageC` strictly from audio-only `UATT(y_s, y_star)` (`pi_base = 0.02`, `kappa_div = 0.35`, clamped `[0, 8]`, zero control-name/fixture heuristics per `REQ-1.6`/`REQ-1.9`); retain `#7` FiLM active control-lane leverage anchors through Pass 2C/2D (`\|\|dy/dc\|\|_2 > 0`); gate `spectral_bus` strictly on composite `UATT_Score`; feed 8-domain Jacobian sensitivity norms into `GRA` `RowSensitivityWeights`. | Hardcoding `is_stereo: false` and zeroing 8 of 12 loss terms blinds `Stage C` to stereo motion, waveshape, modulation, and aliasing; brittle `+0.24 dB` cutoffs reject `-44.15 dB / LTAS 0.029 dB` candidates in favor of `-16.86 dB / LTAS 3.194 dB` baselines. |
| **Frozen Fast-Lane Verification Boundary (Pillars 1–5)** (`ref[train.pipeline.qualification-pyramid]`) | Keep inner-loop trainer verification inside `< 30 s` `T0`/`T1` unit, central-FD (`rel_err < 1e-6`), chunked-BPTT (`< 1e-12`), multi-SR, and synthetic adversarial micro-oracles plus single-pass `>= 95%` workspace coverage; execute heavy `--ignored` `T3`/`T4` multi-chain qualification sweeps once in the full qualification gate after all five pillars land. | Running full 18-chain `--ignored` qualification suites per pillar commit wastes hours before all five UATT-native trainer pillars land together. |

### 2.2 Canonical Mathematical Formulations

**Empirical Macro-Region Coherence Ramp & Smooth Repeatability Excess (Pillar 1):**

$$\gamma_r^2 = \mathrm{clamp}\left(1 - \frac{0.5 E_{\mathrm{rep},r}}{\max(S_{\mathrm{rep},r}, \epsilon_{\mathrm{floor}})}, 0, 1\right), \qquad g_{\mathrm{coh}}(\gamma_r^2) = \frac{1}{2}\left(1 - \cos\left(\pi \mathrm{clamp}\left(\frac{\gamma_r^2 - 0.15}{0.10}, 0, 1\right)\right)\right)$$

$$\phi_{\mathrm{ex}}(e_d; f_d, \epsilon_s) = e_d \quad (f_d \le 0), \qquad \phi_{\mathrm{ex}}(e_d; f_d, \epsilon_s) = \frac{1}{2}\left((e_d - f_d) + \sqrt{(e_d - f_d)^2 + \epsilon_s^2}\right) - \frac{1}{2}\left(-f_d + \sqrt{f_d^2 + \epsilon_s^2}\right) \quad (f_d > 0)$$

where $f_d \le 0$ (including deterministic `R = 1` targets) returns $e_d$ identically with zero gradient attenuation. For linear metrics, $f_d = \chi_{\mathrm{guard}} d_{\mathrm{rep},d}$ and $\epsilon_s = 0.05 \tau_{\mathrm{Ultra},d}$; when $\phi_{\mathrm{ex}}$ gates squared domain residuals $\mathcal{L}_{t,d}^{\mathrm{raw}}$ at variance scale $\tau_{t,d}^2$, both the guard floor $f_{d,\mathrm{sq}}$ (converted from linear `RepeatabilityBaseline` distances into the matching squared residual units) and $\epsilon_{s,\mathrm{sq}} = 0.05 \tau_{\mathrm{Ultra},d}^2$ MUST match the squared units of $\mathcal{L}_{t,d}^{\mathrm{raw}}$.

**Outer-Boundary Repeatability-Budget Dual Ascent & Composite `UATT` Score (Pillar 2):**

$$r_{t,d}(\theta) = \frac{\mathcal{L}_{t,d}^{\mathrm{raw}}(\theta)}{\tau_{t,d}^2}, \qquad \mathrm{UattScore}_t(\theta) = 10 \log_{10}\left(\frac{1}{\lvert \mathcal{D}_{\mathrm{active}} \rvert} \sum_{d \in \mathcal{D}_{\mathrm{active}}} r_{t,d}(\theta) + 10^{-12}\right)$$

$$\tilde{\pi}_{t,d}^{(k+1)} = a_d \pi_{t,d}^{(k)} \exp\left(\eta_{\mathrm{dual}} \mathrm{clamp}\left(\ln \max(r_{t,d}^{(k)}, 10^{-3}), -2.0, 2.0\right)\right), \qquad \boldsymbol{\pi}_t^{(k+1)} = \Pi_{\Delta_{\mathrm{cap}}}\left(\tilde{\boldsymbol{\pi}}_t^{(k+1)}; \mathcal{D}_{\mathrm{active}}, \pi_{\min}, \pi_{\max}\right), \qquad w_{t,d}^{(k+1)} = \frac{\pi_{t,d}^{(k+1)}}{\tau_{t,d}^2}$$

where every domain budget variance $\tau_{t,d}^2$ is computed in the **exact physical unit** of $\mathcal{L}_{t,d}^{\mathrm{raw}}$ (for example, `am_mod_db(t)^2` in $\mathrm{dB}^2$ for `mod_am`, without applying a spurious $(\ln 10 / 10)^2$ factor to already-decibel residuals). The projection $\Pi_{\Delta_{\mathrm{cap}}}$ maps onto the bounded capped simplex satisfying $\sum_{d \in \mathcal{D}_{\mathrm{active}}} \pi_{t,d}^{(k+1)} = 1$ with $\pi_{t,d}^{(k+1)} \in [\pi_{\min}, \pi_{\max}]$ whenever $\lvert \mathcal{D}_{\mathrm{active}} \rvert \pi_{\max} \ge 1$, and $\pi_{t,d}^{(k+1)} = 0$ for inactive $a_d = 0$. Compile-time verified constants $\eta_{\mathrm{dual}} = 0.25$, $\pi_{\min} = 0.015$, and $\pi_{\max} = 0.45$ update $\mathbf{w}_t^{(k+1)}$ strictly between outer optimization blocks with immediate `SsBroydenState` history reset.

**Joint 4-Tier Wire-Precision Objective & Stop-Gradient Monotone Hinge (Pillar 4):**

$$\tilde{m}_{t,d} = \frac{\mathcal{L}_{t,d}^{\mathrm{raw}}(\hat{\theta}_{\mathrm{wire}})}{\tau_{3,d}^2}, \qquad \mathcal{J}_{\mathrm{P2D}}(\hat{\theta}_{\mathrm{wire}}) = \sum_{t=0}^{3} w_t \ln\left(\sum_{d \in \mathcal{D}_{\mathrm{active}}} w_{t,d}^{(k)} \mathcal{L}_{t,d}^{\mathrm{raw}}(\hat{\theta}_{\mathrm{wire}}) + \epsilon_{\log}\right) + \mu_{\mathrm{mono}} \sum_{t=1}^{3} \sum_{d \in \mathcal{D}_{\mathrm{active}}} \left[\max\left(0, \tilde{m}_{t,d} - \mathrm{sg}(\tilde{m}_{t-1,d}) + \delta_{\mathrm{margin}}\right)\right]^2$$

**Audio-Only Per-Stem Divergence Weights in `Stage C` & `#7` FiLM (Pillar 5):**

$$\rho_{s,d} = \frac{\Delta u_{s,d}}{\tau_{\mathrm{Ultra},d}}, \qquad w_{s,d}^{\mathrm{StageC}} = \frac{\pi_{d,\mathrm{base}} + \kappa_{\mathrm{div}} \mathrm{clamp}(\rho_{s,d}, 0.0, 8.0)}{\tau_{\mathrm{Ultra},d}^2 Z_s}, \qquad \pi_{d,\mathrm{base}} = 0.02, \quad \kappa_{\mathrm{div}} = 0.35$$

---

## 3. Consequences & Evaluated R&D Candidates

1. **Positive Consequences:**
   - **Zero Wire, L1D, or WebGPU SRAM Growth (`REQ-6.1`, `REQ-6.2`, `REQ-4.2`):** Zero files change in `packages/kernels/` or `packages/vm/`; `.dnam-bin` and `.dnam` wire formats add `0 B`; WebGPU workgroups stay `<= 15.0 KiB` SRAM; `Live 2×` (`D_os = 7`, `<= 192 kHz`) / `Master 4×` `Box2` parity and `256 × 256` `uplo='U'` `STAT` remain exact (`REQ-5.3`).
   - **Sample-Rate-Invariant & Memory-Bounded (`REQ-4.3`, `REQ-2.5`):** Physical durations (`85.33 ms` fast, `2.0–2.5 s` macro) scale linearly with `sample_rate_hz` across `44.1..192 kHz`, while `16,384`-frame chunked BPTT holds peak activation memory constant in `O(C_chunk)` (`~64 KiB`/chunk boundary state, `<= 512 MiB` WASM / `<= 1.5 GiB` WebGPU).
   - **100% Data-Driven Specialization (`REQ-1.6`, `REQ-1.9`):** Both `Stage B` `#7` FiLM and `Stage C` specialize automatically to gain, tone, tremolo, chorus/rotary, or reverb knobs purely from empirical `RepeatabilityBaseline` and audio-only `UATT(y_s, y_star)` divergence.
2. **Evaluated R&D Alternatives:**
   - **Wet-Target `DryGuide` & Single-Take 3-Bin Coherence Proxy:** Rejected because wet compression/reverb misclassifies `DryGuide` Zones `0..3` and single-take 3-bin spectral smoothness falsely locks phase on unsynced LFOs and chaotic fuzzes.
   - **Static Homotopy Weights, Weighted Breakdown Reporting & Post-Hoc Alpha-Blending Monotone Cascade:** Rejected because static multipliers ignore per-tier `UattThresholds`, weighted breakdowns distort `PhaseLock_dB` by `-6.99 dB`, and post-hoc alpha-blending collapses upper tiers to `Lite`.
   - **Post-QAT Destructive `G_ERB` VarPro Overwrite:** Rejected because running quadratic phase-locked WLS after nonlinear `STE-QAT` degrades Domains `2, 3, 4, 5, 6, 8` and forces fragile heuristic rollback gates.
   - **Hardcoded Mono Partial-Domain `Stage C` & Scalar `+0.24 dB` `spectral_bus` Cutoffs:** Rejected because `is_stereo: false` and zeroed `mod_am`/`fm_spin`/`skew_5view`/`stereo`/`oob` weights blind `Stage C` on stereo and nonlinear rigs, while scalar cutoffs discard massive composite UATT improvements.
