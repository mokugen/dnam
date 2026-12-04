---
id: ADR-0003
title: "Floor-Regularized Band-Balanced bESR & Rectangular Noise Qualification"
status: superseded
supersedes: []
superseded_by: ADR-0027
specs:
  - docs/specs/architecture/psychoacoustic_quality_and_tiers.md
requirements:
  - REQ-2.1
  - REQ-2.2
  - REQ-2.3
---

# ADR-0003: Floor-Regularized Band-Balanced `bESR` & Rectangular Noise Qualification

> [!NOTE]
> **Superseded by [`ADR-0027`](0027-min-phase-erblet-uatt-metrics-and-advisory-fidelity.md)** (`8-Domain UATT` & Minimum-Phase 36-band `ERBlet` Tight Frame; transitional `qual.besr.*` and `qual.companion.*` rules retired in `C4.2b`).

This record justifies the historical band-balanced perceptual quality evaluation framework in [`../specs/architecture/psychoacoustic_quality_and_tiers.md`](../specs/architecture/psychoacoustic_quality_and_tiers.md) fulfilling [`REQ-2.1`–`REQ-2.3`](../requirements/system_goals_and_requirements.md#3-goal-2--perceptual-studio-quality-parametric-control--quiet-stem-handling).

## 1. Context: Why Plain Broadband `ESR` and Fixed High-Pass Pre-Emphasis Fail

Evaluating neural audio models with plain broadband Error-to-Signal Ratio (`ESR = ||ŷ - y||₂² / ||y||₂²`) or fixed first-order high-pass pre-emphasis (`H_pre(z) = 1 - 0.95 z⁻¹`) fails across universal instruments for five physical reasons:

| Failure Mode | Physical Cause | Audible Consequence |
| :--- | :--- | :--- |
| **1. Broadband `ESR` Low-Frequency Dominance** | Musical instruments roll off at `-6` to `-12 dB/oct` above `400 Hz` (`1/f²` spectrum), concentrating `95–99%` of total energy below `1 kHz` while upper harmonics (`2.5–18 kHz`) carry `< 0.5%` of total energy. | A model that drops `> 2.5 kHz` harmonics by `-6 dB` or blankets pick attack still reports a deceptive `-25 dB` broadband `ESR`. |
| **2. Time-Domain MSE Phase-Mismatch Bias & Loud-Passage Masking** | Unweighted time-domain MSE penalizes high-frequency phase error and integrates energy over full files, so loud passages can mask quiet-passage errors. For an equal-amplitude sinusoid, an absolute wrapped phase error greater than `60°` has more error energy than omitting it; a smaller phase error does not. | Phase mismatch can favor attenuating a partial; full-file averaging can hide crossover or decay distortion during quiet tails. |
| **3. Fixed Pre-Emphasis Sub-Bass Starvation** | A fixed `+6 dB/oct` high-pass filter (`1 - 0.95 z⁻¹`) attenuates `40 Hz` by `-24 dB` relative to `4 kHz`. | Sacrifices sub-bass fundamental weight and phase coherence on bass amplifiers, `808`s, and sub-synths (`30–120 Hz`). |
| **4. Bright-Source Midrange Starvation** | Cymbals, drums, and bright synth leads already contain high `5–16 kHz` energy. | Fixed high-pass pre-emphasis over-weights HF and starves midrange body (`150–800 Hz`). |
| **5. Analog Thermal Hiss Amplification** | Clean or low-passed analog sources (e.g., bass cabs, warm Rhodes, steep low-pass filter sweeps) have no signal above `2.5 kHz` other than `-60` to `-75 dBFS` thermal hiss. | Blindly boosting HF forces the model to fit uncorrelated random Johnson-Nyquist thermal noise. |

Similarly, a 1st-order (`-6 dB/oct`) high-pass filter at `2.5 kHz` attenuates `800 Hz` by only `-10.3 dB` and `110 Hz` by `-27 dB`, allowing strong low/mid instrument fundamentals to leak into the `HF` band (`74%` of `tgt_hf` energy on `1/f²` guitar and bass signals).

## 2. Decision & Counterexamples to Naive Formulations

| Mechanism | Canonical Selection | Counterexample to Naive Formulation |
| :--- | :--- | :--- |
| **Repeatability-Floored `bESR`, `MR-IIR`, `LTAS` & 3-Band Envelope `SegESR` (historical; replaced by `ref[qual.uatt.repeatability]`, `ref[qual.uatt.eight-domains]`)** | Per-output evaluation (`γ_hiss = 1.0`, sum denominator against label-free `TargetRepeatabilityProfile` floor `F_{b,c} = F^{noise}_{b,c} + F^{inc}_{b,c}` measured strictly from target `(x, y)` probes), 5-scale 32-probe unity-peak bandpass resonator bank `MR-IIR` (`M ∈ {256..4096}`), 33-band base-10 1/3-octave `LTAS` (`20 Hz–20 kHz` preserving `2–18 kHz` HF), duration-weighted `20 ms` 3-band Bézout RMS energy-envelope `SegESR`, and rectangular joint energy-interval qualification bounds. | Pooled stereo `bESR` or manual archetype carve-outs hide weak channels or distort cross-device comparability; arithmetic dB averaging turns one `-180 dB` frame + one `0 dB` frame into `-90 dB`; target-only endpoint checks miss interior qualification jumps when `Y g` crosses `F`. |

## 3. Statistical Noise-Floor & Calibration Profiles

For uniform quantizer step $\Delta = R_{\text{FS}} / 2^{B-1}$, quantizer variance is $\sigma_q^2 = \Delta^2 / 12$; finite-sample variance intervals use Gaussian, Hoeffding, or Empirical-Bernstein concentration bounds.

---

## Amendment Appendix

- **2026-11-29T23:00:00Z:** Amended by [`ADR-0027`](0027-min-phase-erblet-uatt-metrics-and-advisory-fidelity.md) to replace the legacy 4-metric / 8-loss evaluation role (`bESR`, `MR-IIR`, 33-band `LTAS`, `SegESR`) with the shared Paired Real-FFT + Minimum-Phase 36-band ERBlet Tight Frame (`8-Domain UATT` unified training loss, internal CI ceilings, and strictly non-blocking creator advisory `TierFidelityProfile`), while carrying forward per-output evaluation, label-free `R = 3` `+1.0 dB` empirical repeatability calibration, and `1.0 dB` chi-squared floor guards.
- **2026-12-03T22:55:00Z:** Marked `superseded` by [`ADR-0027`](0027-min-phase-erblet-uatt-metrics-and-advisory-fidelity.md) (`C4.2b`) upon deleting the transitional `qual.besr.*` / `qual.companion.*` rules and legacy `validation_esr_db` container field, leaving zero v4 backwards-compatibility shims.
