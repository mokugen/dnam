---
id: ADR-0027
title: "Min-Phase ERBlet Tight-Frame Metrics, 8-Domain UATT, and Non-Blocking Advisory Fidelity"
status: accepted
version: "4.0.0"
date: "2026-11-29"
supersedes:
  - ADR-0003
superseded_by: null
specs:
  - ../specs/architecture/psychoacoustic_quality_and_tiers.md
  - ../specs/training/capture_and_alignment.md
  - ../specs/training/webgpu_and_varpro_solver.md
  - ../specs/containers/dnam_binary_format.md
  - ../specs/containers/project_container_format.md
  - ../specs/sdks/rust_sdk.md
  - ../specs/sdks/typescript_sdk.md
requirements:
  - REQ-2.1
  - REQ-2.2
  - REQ-2.3
  - REQ-4.3
  - REQ-5.1
  - REQ-5.2
  - REQ-5.4
---

# ADR-0027: Min-Phase ERBlet Tight-Frame Metrics, 8-Domain UATT, and Non-Blocking Advisory Fidelity

This architectural decision record formalizes the clean-sheet perceptual evaluation, unified training objective, internal CI stratification, and non-blocking creator advisory framework for SONA v4.0 across [psychoacoustic_quality_and_tiers.md](../specs/architecture/psychoacoustic_quality_and_tiers.md), [webgpu_and_varpro_solver.md](../specs/training/webgpu_and_varpro_solver.md), [capture_and_alignment.md](../specs/training/capture_and_alignment.md), [dnam_binary_format.md](../specs/containers/dnam_binary_format.md), [project_container_format.md](../specs/containers/project_container_format.md), [rust_sdk.md](../specs/sdks/rust_sdk.md), and [typescript_sdk.md](../specs/sdks/typescript_sdk.md), fulfilling [REQ-2.1–REQ-2.3, REQ-4.3, REQ-5.1, REQ-5.2, REQ-5.4](../requirements/system_goals_and_requirements.md).

---

## 1. Context & Problem Statement

Practical training and qualification across the 18 black-box signal chains revealed five coupled architectural defects in the legacy 8-loss training stack (`bESR`, `MR-IIR`, 33-band Gabor, `SpecOT`, `IF+GD`, 20 ms `SegESR`, Welch LTAS, `UltrasonicHinge`) and duplicated capture metrics:

| Rejected Formulation | Failure Mechanism | Audible or Numerical Consequence |
| :--- | :--- | :--- |
| **Five Redundant Spectral Filterbanks** | Degree-7 Bézout crossover (`+9.33 dB` branch overshoot), `160` sequential IIR resonators (`MR-IIR`), `33` variable-length Gabor FIRs, separate `256`-FFT `SpecOT`/`IF+GD`, and `32k`-FFT LTAS duplicate transforms across `dnam-train` and `dnam-capture`. | Wastes training compute, diverges between trainer and evaluator, and requires maintaining duplicated `bezout.rs`, `companion.rs`, and `scope.rs` metric modules. |
| **Three-Scale Hann STFT (`256 / 1024 / 4096`)** | Fixed rectangular tiling suffers LF bin starvation (`187.5 / 46.9 Hz`), HF temporal smearing (`5.33 ms` vs `~0.57 ms` auditory resolution at 16 kHz), and symmetric Hann pre-ringing (`-6.0..-11.4 dB`). | Bleeds transients backward into silence (`3.96 dB` Quiet-Zone bleed at 0.4 ms lag) and misses bass fundamental discrimination without extra transform passes. |
| **Causal 4th-Order Gammatone IIR Bank (`36` ERB)** | Non-tight IIR bank exhibits `±1.5 dB` sum ripple, nonlinear phase dispersion, undecimated `36×` state footprint (`3,456k` @ `96k`), and lacks a free narrowband global spectrum. | Requires separate FFT passes for aliasing and harmonics and demands state checkpointing for reverse-mode adjoints. |
| **Zero Stereo, Input-Level, Modulation, or Skew Blind Spots** | Legacy per-channel mono scoring omits `IC`/`IPD`/`ILD`, input-level `L_in` stratification, `0.75–150 Hz` AM roughness, FM vibrato, Barberpole chirp direction, and equal-magnitude `±bias` / `±ramp` asymmetry; meanwhile `w_besr -> 1.00` + `w_ifgd -> 0.15` forces phase homing on free-running LFOs. | Crushes unsynced rotary depth (`0.094` vs true `0.420`), misses `L↔R` ITD swaps, fails to detect `-y(t)` or multiband polarity inversion under incoherence, and passes chaotic targets on LTAS alone. |
| **Blocking Quality Gates on Creator Exports** | Surfacing opaque `-80 dB` `validation_esr_db` scalars or red `"FAIL"` blockers prevents creators from auditioning and shipping hardware captures that differ intentionally or exceed lower-tier DOF ceilings. | Forces creators into guesswork without actionable domain diagnostics while conflating physical safety invariants with subjective quality judgment. |

---

## 2. Decision & Counterexample Matrix

### 2.1 Governance Boundary: Hard Safety Gates vs. Non-Blocking Creator Advisory

DNAM strictly separates mandatory runtime/binary safety invariants (which block unsafe or corrupt containers) from perceptual fidelity diagnostics (`8-Domain UATT`), which guide training and internal CI without ever blocking creator export or publishing (`ref[qual.advisory.non-blocking]`):

| Governance Boundary | Enforced Scope | Blocks Export / Publish? | Authoritative Role |
| :--- | :--- | :---: | :--- |
| **Hard Safety & Integrity Gates** | 3-Phase Control-Space Audit (`BIBO`, Lyapunov, `H2`, `[STAB-ZERO-DC]`), `REQ-7.2 ±1e9` finite rail safety, `64 B` wire framing / `CRC-32C` / `Ed25519`, auto inter-tier loudness trim (`<= 0.05 LU`, `REQ-5.4`). | **YES (Mandatory)** | Protects host DAWs, speakers, signatures, and tier-switching level parity. |
| **8-Domain `UATT` Perceptual Fidelity** | Shared Paired Real-FFT + Minimum-Phase 36-band ERBlet Tight Frame (`Tone × L_in`, `Harm_Fine + 5-View Skew`, `Dyn + Crest`, `AM + Diagonal Bispectrum`, `FM + Spin ±`, `Stereo IC/Tail_IC/IPD/ILD`, `gamma^2`-gated `PhaseLock`, `Subsonic/Alias_Zwicker/Ultrasonic`). | **NO (Advisory for Creators)** | Unified `dnam_train::perceptual` training loss, strict internal CI fixture ceilings (`min_certified_tier`), and progressive plain-English creator advisory + A/B audition. |

### 2.2 Front-End & Domain Counterexamples

| Mechanism & Spec Rule | Canonical `SONA v4.0` Selection (`ADR-0027`) | Counterexample to Naive Formulation |
| :--- | :--- | :--- |
| **Paired Real-FFT (`L + jR`) + Minimum-Phase 36-Band ERBlet Tight Frame** (`ref[qual.uatt.erblet-frame]`) | Pad `>= 120 ms` (`next_pow2`), run one Paired Real-FFT (`fft.rs`) yielding exact one-sided `(X_L, X_R)` across `[0 .. fs/2]`, apply 36 Glasberg–Moore `C¹` raised-cosine ERB windows normalized to `sum_b |G_b[k]|^2 == 1`, factor cepstral minimum phase `phi_b = -H{ln max(|G_b|, 1e-4)}`, and run 36 critically decimated analytic IFFTs (`0.321 ms` Fwd+Bwd for `2,048` frames). | 3-Scale Hann STFT bleeds `-6.0..-11.4 dB` acausal pre-ringing (`3.96 dB` Quiet-Zone error vs `0.35 dB` ERBlet) and collapses LF bass bins; Causal Gammatone IIR breaks Parseval conservation (`±1.5 dB` ripple) and needs a separate FFT for narrowband aliasing (`2.44e-14` Parseval and `-76.7 / -74.0 / -72.5 dB` pre-ringing in ERBlet). |
| **Label-Free `R = 3` `+1.0 dB` Repeatability Baseline & Quiet Probes** (`ref[qual.uatt.repeatability]`) | Measure pairwise-max hardware self-distance `d_rep` across `R = 3` post-burn-in repeats at both nominal (`~-12 dBFS`) and quiet (`-24..-36 dBFS`) probe tiers multiplied by `chi_guard = 10^0.1` (`+1.0 dB`), reporting excess `max(0, d(y_hat, y) - chi_guard * d_rep)` anchored to active perceptual floor `max(1e-8 * RMS_act^2, sigma_noise^2)`. | Deterministic targets keep `d_rep = 0, coh_r = 1.0` (zero relaxation), whereas valid chaotic fuzz and unsynced rotary repeats converge to `0.00` excess while missing sputter, wrong LFO rate, or mono collapse trigger large positive residuals (`5.6..7.1 dB`). |
| **8 Orthogonal Perceptual Domains + 5-View Skewness + Diagonal Bispectrum** (`ref[qual.uatt.eight-domains]`) | Organize ~20 measurements from the shared transform into 8 domains: (1) `LTAS_max` & `Tone_Zone[0..4]`, (2) `Harm_Fine` & 5-View (`fullband + 4` ~3.3-oct log-registers) `Skew_amp` / `Skew_slope`, (3) `Dyn_env` & Zone-3 `Crest_err`, (4) `AM_Slow`/`AM_Rough` (`0.75–150 Hz`) & Phase-Invariant Diagonal Bispectrum, (5) `FM_Detune`/`FM_Vib`/`Spin ±`, (6) `IC`/`Tail_IC`/`IPD`/`ILD`/`ILD_mod`, (7) `coh_r > 0.15`-gated `PhaseLock_dB`, (8) `Subsonic`/`Alias_Zwicker`/`Ultrasonic`. | Fullband-only skewness drops to `0.047 / 0.014` on multiband asymmetric fuzz masked by clean bass (`200 Hz` / `1 kHz` crossovers), whereas 4 uniform log-registers catch flipped upper polarity at `2.848 / 1.413` while keeping valid repeats at `0.000`; `|FFT(env)|` without Diagonal Bispectrum flips both `±beta` skew signs (`ADR-0028`). |
| **Unified Differentiable `UattLossEvaluator` + `9/9` FD Adjoints** (`ref[train.pipeline.backbone-trajectory-opt]`, `ref[train.pipeline.nested-varpro-schur]`) | Single `MinPhaseErbletBank` forward + backward adjoint drives Phase 2B/2C (`#1 2D-RBA 36×4`, `#3 EnvOT / 64×32 TF-Sinkhorn`, 5-View skewness, Diagonal Bispectrum, ERB 1D `SpecOT`, Zwicker/OOB) and gates Pass 3 VarPro least-squares via `gamma_phase^2 > 0.15`. | Legacy phase-locked `w_besr -> 1.00, w_ifgd -> 0.15` crushed unsynced rotary depth (`0.094` vs `0.420`, `+122°` offset); `UattLossEvaluator` recovers `drive = 2.42, depth = 0.440, |stereo_ph| = 1.43 rad` and passes `9/9` central-FD adjoint checks (`<= 2.07e-7`, `5-view 3.88e-9`, `Bispectrum 8.43e-10`). |
| **Non-Blocking `TierFidelityProfile` (`schema_version = 1`), `DNPR` Remapping & CI `min_certified_tier` Stratification** (`ref[qual.advisory.non-blocking]`, `ref[qual.tiers.stratification]`) | Add optional `fidelity_profile` (`Option<TierFidelityProfile>`) on `TierProfile` (`0 B` `.dnam-bin` impact), remap `256 B` `DNPR` seqlock slots (`WORD_TIER_BESR`, `WORD_TIER_LTAS`, `WORD_LTAS_ERR[0..32]` ERB `0.05 dB` steps), surface progressive plain-English advisories + A/B audition, and stratify internal CI with standalone-oracle-proven `min_certified_tier` plus 4 mandatory lower-tier structural contracts. | Waiving a tier from a blind capture miss hides optimizer bugs (e.g., `Chain-14` looked capped at `-5.00 dB` until `FrontSvfPreBank` moved the oracle to `-72.57 dB`); proving oracle limits first and enforcing monotonicity, `<= 0.05 LU`, coarse LTAS, and `oracle_floor_db + margin` prevents regressions without weakening Lite floors. |

### 2.3 Canonical Minimum-Phase ERBlet Formulation

Given stereo signals $(y_L, y_R)$ zero-padded by `>= 120 ms` to $N_{\text{fft}} = 2^{\lceil \log_2(N + \lceil 0.120 f_s \rceil) \rceil}$, one Paired Real-FFT $(L + jR)$ yields one-sided spectra $(X_L[k], X_R[k])$. Placing $B = 36$ centers uniformly on Glasberg–Moore ERB-rate $E(f) = 21.4 \log_{10}(0.00437 f + 1)$ over $[20\text{ Hz}, \min(20{,}000\text{ Hz}, 0.48 f_s)]$ with $C^1$ raised-cosine windows $W_b(k)$ and normalizing yields exact energy partition and minimum-phase cepstral factorization:

$$|G_b[k]| = \frac{W_b(k)}{\sqrt{\sum_{b'=0}^{35} W_{b'}(k)^2}}, \qquad \phi_b[i] = -\mathcal{H}\lbrace \ln \max(|G_b[i]|, 10^{-4}) \rbrace, \qquad G_{b,\min}[i] = |G_b[i]| e^{j\phi_b[i]}$$

For each band $b$ with critically decimated grid $M_b = \mathrm{clamp}(\mathrm{nextPow2}(2 k_{\mathrm{len}}), 64, N_{\mathrm{fft}})$, inverse FFTs of $X_c[k] G_{b,\min}[i] \sqrt{2 M_b / N_{\text{fft}}}$ produce complex analytic subbands $(z_{b,L}[m], z_{b,R}[m])$, while global FFT bins directly evaluate Subsonic (< 20 Hz), narrowband `Harm_Fine`, Zwicker simultaneous masking, Ultrasonic (> 20 kHz), and coherence-gated `PhaseLock_dB`:

$$\mathrm{coh}_r = \mathrm{clamp}\left(1 - \frac{0.5 E_{\mathrm{rep},r}}{S_{\mathrm{rep},r}}, 0, 1\right), \qquad \text{PhaseLock}_{\text{dB}} = 10\log_{10}\left(\frac{\sum_{r: \mathrm{coh}_r > 0.15} \mathrm{coh}_r \frac{\max(0, E_r - \chi_{\mathrm{guard}} E_{\mathrm{rep},r})}{S_r + \chi_{\mathrm{guard}} E_{\mathrm{rep},r}}}{\sum_{r: \mathrm{coh}_r > 0.15} \mathrm{coh}_r}\right)$$

---

## 3. Consequences & Evaluated R&D Alternatives

1. **Positive Consequences:**
   - **Single Canonical SSOT (`dnam_train::perceptual`):** Eliminates five redundant filterbanks in `packages/train/src/losses/` and duplicated metric code in `packages/capture/src/metrics/` (`bezout.rs`, `companion.rs`, `scope.rs`), while preserving `0 B` wire overhead in `.dnam-bin` and replacing retired `validation_esr_db` with optional `fidelity_profile` in `.dnam` JCS (zero v4 backwards-compatibility shims).
   - **Complete Psychoacoustic Coverage (`REQ-2.1`, `REQ-2.2`):** Closes blind spots across input-level breakup (`Zone 0..3`), multiband waveform polarity (`5-View Skew_amp / Skew_slope`), crest dispersion, `0.75–150 Hz` AM/fuzz sputter, Diagonal Bispectrum LFO skew sign, `FM_Vib`/`FM_Detune`/`Spin ±`, stereo `IC`/`Tail_IC`/`IPD`/`ILD`, coherence-gated phase, and Zwicker-masked aliasing, verified across 22 adversarial scenarios and multi-rate `44.1..192 kHz` invariance.
   - **Creator Empowerment & Honest CI:** Creators always decide via plain-English domain callouts and A/B auditioning, while internal CI enforces strict per-tier ceilings and standalone-oracle-verified `min_certified_tier` stratification.
2. **Evaluated & Rejected R&D Alternatives:**
   - **Legacy Five-Filterbank Stack (`Bézout-7 + MR-IIR + 33-Band Gabor + 256-FFT SpecOT/IF+GD + 32k-FFT LTAS`):** Rejected due to `+9.33 dB` Bézout branch overshoot, `160`-IIR redundancy, forced phase homing on unsynced modulation, and missing stereo/level/modulation/skew domains.
   - **Three-Scale Hann STFT (`256 / 1024 / 4096`) & Causal 4th-Order Gammatone IIR:** Rejected because STFT leaks `-6..-11.4 dB` acausal pre-ringing and collapses LF resolution, while Gammatone IIR lacks Parseval conservation and requires separate global FFT passes.
   - **Blocking Creator Export on Perceptual Thresholds:** Rejected because perceptual judgment belongs to the creator once hard safety, stability, wire-integrity, and loudness-trim gates pass.
   - **Fullband-Only Waveform Skewness:** Rejected because loud clean bass masks asymmetric upper-band fuzz (`0.047 / 0.014` fullband vs `2.848 / 1.413` across `4` uniform `~3.3`-oct logarithmic registers).

---

## Amendment Appendix

- **2026-12-03T22:55:00Z:** Superseded [`ADR-0003`](0003-superseded-band-balanced-besr-and-noise-qualification.md) cleanly, retired all 13 transitional `qual.besr.*` and `qual.companion.*` rules (`psychoacoustic_quality_and_tiers.md §5`), and removed `validation_esr_db` / `validationEsrDb` from `.dnam` `TierProfile` with zero v4 backwards-compatibility shims, leaving `fidelity_profile` as the sole perceptual fidelity field.
- **2026-12-06T02:40:00Z:** Extended by [`ADR-0029`](0029-superseded-uatt-native-trainer-architecture.md) (without superseding `ADR-0027` perceptual definitions): restructured the outer trainer into a UATT-native pipeline with dry-input `DryGuide`, empirical `R = 3` coherence ramp $g_{\mathrm{coh}}$ and repeat excess $\phi_{\mathrm{ex}}$, unweighted `UattDomainRawLoss` + outer-boundary dual ascent, two-scale `16,384`-frame macro BPTT, reordered `Pass 3` `G_ERB` warm-start ahead of joint 4-tier `Pass 2D` `STE-QAT` with stop-gradient monotone hinge, and divergence-driven stereo `Stage C`.
- **2026-12-10T17:20:00Z:** Added a -45 dB instantaneous 20 ms target broadband simultaneous masking floor to Domain 3 `Dyn_env` while retaining the exact -80 dB static floor during silent target passages.
- **2026-12-12T09:00:00Z:** Extended by [`ADR-0030`](0030-sona-v5-seven-atom-interleaved-architecture.md) (retaining `ADR-0027` perceptual definitions): adds mode-matched qualification (`Lite`/`Full` in `Live 2×` `HB31_LIVE`, `Pro`/`Ultra` in `Master 4×` `HB63+23+Box2`), coherence-gated `PhaseLock_dB` monotonicity (`gamma_phase² > 0.15`), composite `UattScore` non-regression, and per-domain psychoacoustic JND non-regression guards.
