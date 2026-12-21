---
id: spec.train.pipeline
title: "Split-Precision WebGPU & Analytical VarPro Identification Solver"
status: canonical
version: "5.0.0"
domain: training
rule_prefixes:
  - "r[train.pipeline."
  - "r[train.gram."
requirements:
  - REQ-1.5
  - REQ-1.6
  - REQ-1.8
  - REQ-1.9
  - REQ-2.1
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
  - REQ-7.1
  - REQ-7.2
adrs:
  - ADR-0018
  - ADR-0020
  - ADR-0022
  - ADR-0026
  - ADR-0027
  - ADR-0030
---

# Split-Precision WebGPU & Analytical VarPro Identification Solver

This specification defines the Unified Progressive Matryoshka Multi-Stem Circuit-Board and Anchored Functional-ANOVA Rational-Simplicial (AFARS) Identification Solver (SONA v5.0). A static snapshot (`P = 0`) executes as the `M = 1` stem case of one outer `t = 0..3` progressive tier loop anchored on `ReferencePivot` $w^\star$.

Stage 1 builds the shared board $\Theta_{\text{board}}$ via prominence-peak Relaxed Vector Fitting, Jennrich 24×24×24 3rd-order GFRF `CP/PARAFAC` plus $1/f$ Faraday iron factorization, $O(N \log N)$ Cubic-IM Allpass Phase Tomography, off-the-grid Sliding Frank-Wolfe deconvolution, `1.5-Entmax` BLA/Chirp-Z LFO pooling, and `PiSSA-DoRA` `w_ro_head[0..8]` seeding.

It pairs analytical Periodic Steady-State (`PSS`) boundary jumps and IFT wrap-around BPTT on periodic Regime-1 slices with intra-cell 5×5 `Hysteretic-VarPro` (Atom S), 6×6 asymmetric `Dynamic-VarPro` (Atom D), LTV centroid ridge, under-20 µs 1-D Wasserstein CDF pole geodesics, Wiener-deconvolved S_3 virtual-wave homotopy, matrix-free perceptual `GNvpro`, Poincaré upper-half-plane SVF preconditioning, 64-bin `H_diff` dual-rate regularization, `SO(7)` SpinQuant rotation, and Babai/`GPTQ` wire rounding.

Across tiers `t = 0..3`, each tier unlocks its exclusive `AFARS` physical targets (`tier_target_end[t-1..t]`) over the full multi-regime coreset using nullspace-projected ANOVA-consensus `Subspace-LM`, De Boor / warped-clique Helmert Functional-ANOVA assembly, sub-1 ms Block-Kronecker `z_head` audio polish with `"GRAS"` writeback, and single-encoder 256 × 1,024 = 262,144-subsample hierarchical GPU scans interleaved with 2-step `Quasi-ELK` parallel scans.

Together these mechanisms satisfy [REQ-1.5, REQ-1.6, REQ-1.8, REQ-1.9, REQ-2.1, REQ-4.1–REQ-4.3, REQ-5.1–REQ-5.6, REQ-6.1, REQ-6.2, REQ-7.1, REQ-7.2](../../requirements/system_goals_and_requirements.md), [sona_architecture.md](../architecture/sona_architecture.md), [ADR-0018](../../adr/0018-signal-chain-fixtures-crate-and-whitebox-distillation.md), [ADR-0020](../../adr/0020-modular-monorepo-and-dnam-proj-container.md), [ADR-0022](../../adr/0022-sona-state-space-operator-and-webgpu-architecture.md), [ADR-0026](../../adr/0026-core-only-multirate-offline-and-crossbar-latency-invariance.md), [ADR-0027](../../adr/0027-min-phase-erblet-uatt-metrics-and-advisory-fidelity.md), and [ADR-0030](../../adr/0030-sona-v5-seven-atom-interleaved-architecture.md).

---

## 1. Solver Overview & Dataflow Topology

`r[train.pipeline.topology]`

```mermaid
flowchart LR
    Stems["Aligned Stereo Dry/Wet + V-Fold Sweeps, OA Strata & PAFA Probes"] --> P1["Stage 1: ReferencePivot w* SIMO Circuit-Union Board Theta_board<br/>Peak-Seeded R-VF, Jennrich 24^3 GFRF PARAFAC + Faraday, Cubic-IM Allpass, SFW & PiSSA-DoRA"]
    P1 --> P2["Unified Progressive t = 0..3 Matryoshka Multi-Stem Loop (P = 0 Is M = 1)<br/>PSS Wrap-Around BPTT + 5x5 Hysteretic & 6x6 Asymmetric VarPro + Wasserstein Pole Geodesics<br/>Multi-Stem GNvpro + Tier-Sliced AFARS (tier_target_end) + 262k Hierarchical Quasi-ELK GPU Scans"]
    P2 --> P4["Helmert Functional-ANOVA, Block-Kronecker z_head & SO(7) SpinQuant Lock<br/>De Boor Mobius Splines + Warped 2D/3D Cliques + < 1 ms Block-Kronecker z_head -> Packed GRAS<br/>SO(7) SpinQuant (Heads 1..7, Head 0 Pinned) + Babai/GPTQ Wire-Snap & Lock Arena t"]
    P4 --> P5["Export & Qualification: Deterministic WASM/CPU Sharding, < 1.5 us Bernstein BIBO,<br/>Host Parity, LUFS, < 1.5 ms PAFA & L1..L6 Qualification"]
```

The solver operates as a 100% black-box, fixed-shape asymptotic identifier (`REQ-1.6`, `REQ-1.9`, `ref[repo.code.universal-black-box]`) with zero external pretraining, zero circuit-specific seed templates, zero hardcoded crossover frequencies, and zero capture-time tier resizing (`ref[arch.tiers.maximize-quality-within-budget]`).

Every optimization and emission stage consumes one unified ground-truth stereo `(dry_l, dry_r, target_l, target_r)` signal contract and one shared empirical `RepeatabilityBaseline` ([ADR-0030](../../adr/0030-sona-v5-seven-atom-interleaved-architecture.md)). Progressive training is mode-matched (Live 2× `HB31_LIVE`/`DECIM47_LIVE`, PDC 20/20/3, on Lite/Full; Master 4× `DECIM63_MASTER`, PDC 38/32/3, on Pro/Ultra) over full-coreset 16,384-frame Stratified 4-Regime Warm-Carry Multiple-Shooting horizons plus >= 32,768-frame macro polish windows (`REQ-4.1`, `REQ-5.1`, `REQ-5.2`).

| Solver Property | Lite / Full / Pro / Ultra Nesting (Lite ⊂ Full ⊂ Pro ⊂ Ultra) |
| :--- | :--- |
| Seven-Atom Interleaved Strips | 1 / 2 / 4 / 8 homogeneous `[L -> M -> D -> S] × 4 + [L_4 -> M_4 -> L_5]` strips (8..64 stereo lanes; 4..32 mono fast-path lanes; 24 / 48 / 96 / 192 coupled biquads/ch; 28 readout features/strip) with < 1 ms `[30, 58, 114, 226] <= 256` Block-Triangular VarPro, unlocked contractive `M_0..M_4`, staggered dynamic `D_0..D_3`, and causal `L_1..L_5` couplings |
| Progressive Cached `VM_t` Bi-Level Graph | Unified outer progressive loop `t = 0 -> 1 -> 2 -> 3` (`P = 0` as `M = 1`; Live 2× on Lite/Full, Master 4× on Pro/Ultra) locking `Arena t` once across all stems from cached frozen `(y_strips_<t, s_core_<t)` (~4× speedup) inside `y_hat_t = VM_t(u, c; sg(Theta_<t^wire), STE(Theta_t))` from `W_ro,t^(0) = 0`, unlocking tier-sliced `AFARS` targets (`tier_target_end[t-1..t]`) over full multi-regime coresets |
| Post-`S_3` `[L_4 -> M_4 -> L_5]` & 1× `T` Reflections | Reference Pivot `w⋆` SIMO Multi-Port Circuit-Union `H_post` (with dual-rate `1..=6` short-lag 1× ER priority) and Jennrich `24×24×24` 3rd-order GFRF `CP/PARAFAC` + Faraday factorization warm-start `Strip 0` (`L_0..L_1`, Hadamard `M_0`, `[L_4 -> M_4 -> L_5]`) and `[16, 32, 48, 64]` continuous-lag damped 1× `T` reflections (`tau >= 1` host frame, `O(K)` MACs) |
| Unified 1× `Op-T` Quads & `D_0` Sensing | 1 / 2 / 3 / 4 quads = 4 / 8 / 12 / 16 delay lines (`tau >= 4` tier-causal `Quad q <= t(s)` `v_T -> Strip` returns, `||M_fb||_2 <= 1`, `M_series`, ±64 Hz shimmer/Doppler, `V_ceil = 4.0`, `[0, 8, 12, 16]` Schroeder FDN) and `D_0` Log-Knee VCA (`[-5.0, +4.0]` octaves) |
| Desktop Worker Memory & Qualification | <= 1.5 GiB desktop WebGPU (single-encoder 262,144-subsample hierarchical 4,096 B `L+M` / <= 3,136 B `D+S` 2-step `Quasi-ELK` SRAM, <= 8 bindings, <= 128 MiB storage binding, deterministic per-window `P = 0` WASM / multi-core Worker Pool, `REQ-4.3`); `[30..226]` Block-Triangular `STAT` + packed `W_s × 7,104 B` `"GRAS"` pullback capsules + < 1.5 µs Bernstein BIBO and T0..T4 pyramid |

Speed gained from ahead-of-time shader compilation, single-encoder 262,144-subsample hierarchical 4,096 B `L+M` and <= 3,136 B `D+S` 2-step `Quasi-ELK` GPU scans, pre-downsample `W_ro * Phi` contraction, 4-lane binary64 CPU/WASM SIMD, persistent desktop GPU arenas, and deterministic multi-core / async WASM Worker Pools is reinvested directly into finding higher-fidelity weights inside those locked fixed shapes (`ref[arch.tiers.maximize-quality-within-budget]`).

---

## 2. Four-Stage Circuit-Union, `AFARS` Assembly & Constructive Strip Booster

The identification solver unifies Stage 1 `ReferencePivot` $w^\star$ SIMO Multi-Port Circuit-Union board synthesis (§2.1), Stage 2 dual harmonic-scaling routing and MST-rooted Observable `PiSSA` `Subspace-LM` solves over 4-Regime Warm-Carry Multiple-Shooting (§2.2–§2.3), and mode-matched `ReferencePivot` $w^\star$ progressive cached `VM_t` strip boosting with `[30, 58, 114, 226]` Block-Triangular `STAT` (§2.4).

Stage 3 completes sub-2 ms Helmert-gauge Joint Sparse Functional-ANOVA AFARS assembly with `z_head` linear-mute origin shift and packed multi-record `W_s × 7,104 B` `"GRAS"` persistence (§2.5), followed by deterministic host parity export (§2.6) and offline attention and physics seeders (§2.7).

### 2.1 Stage 1 — Reference Pivot SIMO Circuit-Union Board, ERB Vector Fitting & Repeatability Baseline

`r[train.pipeline.physics-probe]`

Stage 1 anchors shared physics synthesis on the highest-observability `ReferencePivot` $w^\star$ (`STMC_FLAG_REFERENCE_PIVOT`) while pooling excited BLA spectra, unexcited distortion bins, GCC-PHAT delays, and dynamic compression quantiles across all active captured stems and V-fold sweep knots (excluding muted windows below -70 dBFS from spectral ratios and degenerating to the single snapshot when P = 0) with zero device names, control-name matching, or circuit templates (`REQ-1.6`, `REQ-1.9`). It extracts `BLA`, even/odd nonlinear distortion products, `R = 3` empirical repeatability variance, and Schroeder energy-decay curves.

Pass 1 persists both `extracted_physics` summaries and the empirical R = 3 `RepeatabilityBaseline` (`reg_rep_diff_e`, `reg_rep_sig_e`, per-domain repeat distances `d_rep`, or deterministic `gamma_r^2 = 1.0, d_rep = 0.0` when R = 1) for identical consumption across all downstream stages without recomputation or truncation.

It applies hybrid multi-regime alignment with causal onset verification (`ref[train.capture.alignment.multi-regime]`) and precomputes the input-only pooled P sub-octave, Hilbert quadrature, and carrier phasor basis once on host CPU in < 0.5 ms prior to GPU upload across 2× `CoreOversampler` training.

Next, Stage 1 executes prominence-peak seeded Gustavsen Relaxed Vector Fitting (`R-VF`) across 2,048 ERB-spaced bins combining unexcited distortion bins $\lvert Y(\omega_{\text{unexc}}) \rvert$ and cross-stem common transfer invariance with dual-rate 1..=6 short-lag 1× ER priority to construct one gauge-fixed shared board $\Theta_{\text{board}}$.

`R-VF` seeds initial poles at prominence-ranked spectral peaks (`AAA`-style) and appends one free scaling column $\tilde{d}_0$ alongside a real-sum nontriviality row scaled by $\Vert \mathbf{y}_W \Vert_2 / \sqrt{N_{\text{sub}}}$ (falling back to monic $\tilde{d}_0 = 1$ whenever $\lvert \tilde{d}_0 \rvert < 10^{-3}$ ), preserving right-half-plane pole reflection and minimum damping $k \ge 0.01$.

To resolve non-minimum-phase pre-clip allpass dispersion such as flat-magnitude `LR4` crossovers (`Chain-11`, `Chain-14`) and pre-drive phasers (`Chain-12`, `Chain-17`), Stage 1 runs $O(N \log N)$ Cubic-IM Allpass Phase Tomography gated on odd unexcited-bin SNR > 10.0 dB with ridge $10^{-3}$ on unconstrained poles $\boldsymbol{\eta}$ :

$$A(e^{j\omega}; \boldsymbol{\eta}) = \prod_{m=1}^{M_{\text{ap}}} \frac{e^{-j\omega} - a_m}{1 - a_m e^{-j\omega}}, \qquad a_m = \tanh \eta_m \in (-0.98, 0.98), \qquad M_{\text{ap}} \le 4$$

$$x_{\text{ap}} = \mathcal{F}^{-1}\lbrace X_0 A \rbrace, \qquad Z_3 = \mathcal{F}\lbrace x_{\text{ap}}^3 \rbrace, \qquad \frac{\partial Z_3}{\partial \eta_m} = \mathcal{F}\left\lbrace 3 x_{\text{ap}}^2 \frac{\partial x_{\text{ap}}}{\partial \eta_m} \right\rbrace$$

After dividing out the minimum-phase post-clip spectrum $\hat{H}_{\text{post,mp}}(k)$, each Gauss–Newton step eliminates scalar cubic gain $c_3$ in closed form using at most 5 FFT pairs (< 0.8 ms across 4 steps, zero $O(M^3)$ triplet summation) and maps recovered second-order allpass sections onto `L_0..L_1` (`c_u = 1`, `c_lp = 0`, `c_bp = -2 * k`).

**Jennrich Closed-Form 24 × 24 × 24 3rd-Order GFRF `CP/PARAFAC` & $1/f$ Faraday Iron Factorization (< 1.5 ms):** Stage 1 regresses the 3rd-order multisine intermodulation tensor on a 24-band ERB grid and solves Jennrich's generalized eigendecomposition in a single 24×24 SVD/eigensolve with zero iterative local minima:

$$\mathcal{T}_{ijk} = \frac{H_3(\omega_i, \omega_j, -\omega_k)}{\hat{H}_{\text{post}}(\omega_i + \omega_j - \omega_k)} \approx \sum_{r=1}^{R} c_r F_r(\omega_i) F_r(\omega_j) F_r^*(\omega_k), \qquad R \le 4$$

This single algebraic factorization recovers up to 4 distinct pre-filter branches $F_1(\omega) \dots F_4(\omega)$ (seeding L_0 lanes 0..3 plus Hadamard M_0 for LR4 crossovers `Chain-11` and tri-band `Chain-14`), isolates clean parallel bypass via $H_{\text{BLA}} - \sum_r F_r$ (`Chain-03`), detects $1/f$ Faraday transformer-iron flux integration (25 Hz lowpass into S_c `Play-ADAA1` followed by a +6 dB/oct differentiator readout for `Chain-11` and `Chain-15`), and collapses cleanly to rank-1 single-branch Wiener–Hammerstein (`Chain-01`, `Chain-04`).

For continuous-lag 1× `T` reflections, Stage 1 executes off-the-grid Sliding Frank-Wolfe (`SFW`) deconvolution in under 0.8 ms over 3 damping-template linear residual dual certificates paired with continuous fractional-lag Gauss–Newton sliding (zero rahmonic ghosts). `SFW` clamps continuous lag $\tau \in [1.0, \tau_{\max}]$, enforces anti-coalescence $\lvert \tau_i - \tau_j \rvert \ge 0.75$ samples, locks placements to the active tier's reflection range, and prunes taps below $10^{-4}$ peak magnitude.

Per-bin spectral-salience `1.5-Entmax` attention with temperature $\tau_{\text{bla}} = 0.5$ weights non-muted stems clearing -60 dBFS and broadband coherence $\gamma_s \ge 0.05$ by gain-invariant log-magnitude excess and ERB curvature. Pooling log-magnitudes and hemisphere-continuous principal phasors anchored at the dominant stem $s^\star(k)$ prevents opposite-polarity resonance cancellation while keeping single-stem spectra invariant.

Salience-gated `1.5-Entmax` pooling also drives modulator and delay wake strictly offline without slice-order bias: active LFO observations (`rate_hz > 0.05`, `depth_score > 0.01`) pool in octave space under $\tau_{\text{lfo}} = 0.15$ (weighting $\log_2 f_m$ and inertia indices by depth salience), while active `Op-T` delay observations (`delay_strength > 6.5`, `peak_delay_48k >= 8.0`) cluster within ±5% (0.07 octaves) under `1.5-Entmax` mass to populate `transport_quads[0].delay_samples[0..4]` from the top 1 to 4 attended delay clusters.

This circuit-union factorization warm-starts Strip 0 post-clip `[L_4 -> M_4 -> L_5]` and 16..64 continuous-lag damped 1× T reflections with $H_{\text{post}}$, and seeds pre-clip `L_0..L_1` with $H_{\text{BLA}}(\omega_{\text{exc}}) / H_{\text{post}}$. It freezes canonical `M_0..M_4`, `w_in`, `rect_sign_mask`, and strict intra-stage lane cutoff ordering (`log2_fc[s][0] + delta_ord <= ... <= log2_fc[s][3]`) so parallel Stage 2 solves remain in one gauge basin.

To construct `w_ro_head[0..8]` without loudness cross-talk or stem-cluster bias, Stage 1 builds regularized audio-Gram whitening $\tilde{\mathbf{G}}_c = \mathbf{G}_{0, c} + 10^{-2} \max_i G_{0, c, ii} \mathbf{I}_{28}$ factored as $\mathbf{L}_{G, c}\mathbf{L}_{G, c}^\top = \tilde{\mathbf{G}}_c$ with bounded condition number $\kappa(\mathbf{L}_{G, c}) \le 10$ for `PiSSA-DoRA` magnitude–direction decoupling:

$$\Delta\tilde{\mathbf{w}}_{w, \perp} = \big(\mathbf{I}_{56} - \tilde{\mathbf{u}}_0 \tilde{\mathbf{u}}_0^\top\big)\mathbf{L}_G^\top \Delta\mathbf{w}_w, \qquad \nu_w^{(m)} = r_w^2 a_w \big\Vert \hat{\mathbf{u}}_w - \mathbf{U}_m \mathbf{U}_m^\top \hat{\mathbf{u}}_w \big\Vert_2^2, \qquad \mathbf{b}_k = \sigma_{\text{head}}(\mathbf{L}_G^\top)^{-1}\tilde{\mathbf{u}}_k$$

Head 0 aligns directly along $\mathbf{w}_{\text{base}}$ , preserving 0-ULP linear-mute cancellation at `z_head[0] = -1.0` and continuous SO(8) gauge closure. Heads 1..7 extract up to 4 $\tilde{\mathbf{G}}_0$ orthonormal directional modes orthogonal to $\mathbf{w}_{\text{base}}$ via sequential subspace-novelty `1.5-Entmax` with $\tau_{\text{svd}} = 0.25$ over stationary stems plus settled outer V-fold sweep windows satisfying $\Vert \mathbf{u}_{\text{win}} - \mathbf{u}_{\text{pivot}} \Vert_\infty \ge 0.45$ , completed via $\tilde{\mathbf{G}}_0$ Gram–Schmidt and back-substituted with $\max \lvert \mathbf{b}_k \rvert \le 4.0$.

Alongside `H_pre / H_post` factorization, Pass 1 detects audio-driven pooled Q clocked ZOH track-and-hold sample-rate reduction (`zoh_rate_hz, zoh_hold_depth, kappa_h`) and staircase quantization bit-depth (`beta_q, gamma_bc`, routable pre-core and post-core at 1× host rate) together with initial `D_0` sensing parameters (`[-5.0, +4.0]`-octave Log-Knee VCA and Op-T loop saturator `V_ceil = 4.0`) strictly from aligned dry/wet plateau dwell, spectral foldback, and residual-step telemetry (`REQ-1.6`, `REQ-1.9`).

Pass 1 also seeds causal unified 1× `Op-T` echo and comb delays via Two-Stage Cross-Spectral Delay Dictionary Seeding (524,288-point FFT GCC-PHAT over 5..240,000 samples / 5.0 s at 48 kHz, subtracting active `CoreOversampler` latency `D_os = 20` in Live 2× `HB31_LIVE`/`DECIM47_LIVE` at 44.1..192 kHz or `3` at 352.8..384 kHz, and enforcing $\tau \ge 4$ host frames on tier-causal `v_T -> Strip` returns) across 1, 2, 3, or 4 `TransportQuad` blocks (4..16 lines).

Whenever no dynamic modulation is active (`!mod_detected`), Pass 1 runs post-modal Welch cross-spectral Wiener deconvolution $S_{R\hat{B}} / (S_{\hat{B}\hat{B}} + \lambda)$ against the raw Lite-horizon modal prediction $\hat{b}$ on lags at least 32, solves passive per-channel least-squares wet taps on feed-forward Quad 0 (`g_loop == 0.0`), applies causal $(I + \text{Op-T}_0)^{-1}$ series inversion before refitting `[L_4 -> M_4 -> L_5]` and 1× T reflection taps, and commits passive Quad 0 whenever it beats both Lite (< 0.80) and Ultra (< 0.90) baselines when `Op-T` was inactive, or beats both by < 0.50 when superseding a static feedback seed.

In parallel, Pass 1 executes level-invariant `SSM-LFO` seeding (4-pole 25 Hz anti-aliasing filter over 4 normalized observables, extracting up to 4 modulation peaks <= 16 Hz and bipolar ±64 Hz shimmer/Doppler sign preserving +1.5 Hz) refined via Hann-corrected Jacobsen and 16-point Chirp-Z complex analytic super-resolution (±0.002 Hz frequency accuracy), initializing `ramp_rate_hz, lfo_base_hz, freeze_mix`, complementary grain phases, `sigma_sat` ceiling (`V_ceil = 4.0`), and 4-lane Q0.32 phasor frequencies across signed [-0.49 * fs, +0.49 * fs] (`ref[train.audit.phase1.clamp-stability]`).

Pass 1 hands this complete precomputed physics seed—unexcited-bin warm-started `Strip 0` (`L_0..L_1` and `[L_4 -> M_4 -> L_5]`), unified 1× `Op-T` (continuous-lag damped reflections and modulated quads), pooled P, `SSM-LFO` rates, and audio-driven pooled Q—directly into the bi-level Matryoshka solver's initial continuous 64-bit model without blank-model resets.

### 2.2 Pass 2A–2C — Constructive Wire-Snapped Strip Booster & Macro-Capsule Polish

`r[train.pipeline.backbone-trajectory-opt]`

Pass 2A–2C executes the unified bi-level 7-atom reduced-manifold variable-projection solver inside the pure 2×2 VM topology across all active capture stems and `MODE_A_SWEEP` trajectories—reducing to a single snapshot when $P = 0$ —initialized directly from Pass 1's `{T_mod, P, Q}` and Wiener–Hammerstein `H_pre / H_post` seed. Every loss evaluation constructs its `DryGuide` strictly from the aligned dry stimulus (`0.5 * (in_l + in_r)` for dual-input stereo, `in_l` for single-input, never wet target signals).

It consumes Pass 1's empirical `RepeatabilityBaseline` ([ADR-0030](../../adr/0030-sona-v5-seven-atom-interleaved-architecture.md), defaulting deterministically to `gamma_r^2 = 1.0`, `d_rep = 0.0` when `R = 1`). Continuous optimization partitions parameters into reduced-manifold nonlinear/pole/mixer/dynamic/acoustic coordinates $\boldsymbol{\theta} \in \mathbb{R}^{D_\theta}$ and analytically eliminated linear readout weights $\boldsymbol{\alpha} \in \mathbb{R}^{D_\alpha}$.

Inactive trailing `TransportQuad` blocks remain muted (`active_opt_quad_count`). Any quad seeded purely as passive LTI feed-forward unlocks only its active delay, input gain, and wet taps while locking feedback, modulation, scattering, allpass diffusion, and `v_T -> Strip` return weights at zero.

**7-Atom Reduced-Manifold Variable Projection (< 1 ms Block-Triangular Cholesky):** Instead of packing each strip's 56 collinear `W_ro` floats (2 × 28 pre-downsample taps: 8 L_2 LP/BP, 8 L_4 LP/BP, 12 L_5 LP/BP/HP), direct dry gains `G_di` (30, 58, 114, or 226 `STAT` columns <= 256), and linear 1× T reflection gains into first-order coordinates, the inner loop eliminates $\boldsymbol{\alpha} = [\mathbf{W}_{\mathrm{ro}}, \mathbf{G}_{\mathrm{di}}, \mathbf{g}_{\mathrm{refl}}]$ analytically in < 1 ms via closed-form Zone+ERB Block-Triangular host binary64 `uplo = 'U'` Cholesky projection:

$$\boldsymbol{\alpha}^*(\boldsymbol{\theta}) = \arg\min_{\boldsymbol{\alpha}} \left\Vert \mathbf{W}_{\mathrm{ERB}}\big(\boldsymbol{\Phi}(\boldsymbol{\theta})\boldsymbol{\alpha} - \mathbf{r}_t\big) \right\Vert_2^2 + \boldsymbol{\alpha}^\top \boldsymbol{\Lambda}_{\alpha} \boldsymbol{\alpha} = \left(\boldsymbol{\Phi}_W(\boldsymbol{\theta})^\top \boldsymbol{\Phi}_W(\boldsymbol{\theta}) + \boldsymbol{\Lambda}_{\alpha}\right)^{-1} \boldsymbol{\Phi}_W(\boldsymbol{\theta})^\top \mathbf{r}_{t,W}$$

Eliminating `[W_ro, G_di]` and active linear 1× T reflection gains concentrates outer curvature and momentum strictly on nonlinear, pole, contractive-mixer, dynamic, Strip-Highway ingress, and modulated temporal manifold coordinates.

Because active `Op-T` feedback loops contain the nonlinear `sigma_sat` cubic limiter while `s_core_<t` and `v_T` enter nonlinear strips, feedback-coupled and highway ingress weights (`w_in_hwy`, `w_in_t`, and quad wet taps) remain in $\boldsymbol{\theta}$ or update via alternating block solves.

**Unlocked Contractive `M_0..M_4`, Staggered Dynamic `D_0..D_3` & Causal LTV `L_1..L_5`:** Every active strip optimizes all homogeneous atom families without frozen identity locks. Stateless 4×4 intra-channel mixers `M_0..M_4` (including `M_4` coupling `L_4` into `L_5` at 0 delay) use a smooth contractive parameterization $\mathbf{M}_c = \mathbf{I}_4 + \Delta\mathbf{M}_c$ inside $\Vert \mathbf{M}_c \Vert_2 \le 1$ with resting identity at zero (skew-symmetric Cayley orthogonal factor composed with bounded singular contractions in $[-1, 1]$ and zero hard-clamp dead zones) plus `ms_couple_c`.

Unlocking contractive `M_0..M_4` synthesizes parallel clean blends (`Chain-03`), $(a + b)^2 - (a - b)^2 = 4ab$ diode-bridge cross-products (`Chain-10`), multi-band split-and-recombine stages feeding shared saturators (`Chain-11`, `Chain-14`), and coupled post-clip speaker/cabinet modal networks (`Chain-04`, `Chain-05`).

Each dynamic cell D_0..D_3 stagger-initializes its 4 lanes across asymmetric logarithmic ballistic timescales (1.5/40 ms, 5/150 ms, 12/400 ms, and 30/1500 ms attack/release) for non-collinear step-0 envelopes and unlocks `(log tau_atk, log tau_rel, beta_rect, beta_signed, stereo_link, vca_threshold, vca_slope, vca_knee, b_dyn, w_p)` across compression (`slope > 0`) and downward gating (`slope < 0`).

**Analytical Periodic Steady-State (`PSS`) Boundary Jump & Implicit Wrap-Around Adjoint (< 0.05 ms):** On exact integer-period settled Regime-1 odd-random multisine slices with $N = k N_p$ and $N_p = 16{,}384$ whenever no incommensurate free-running pooled P LFO breaks period $N_p$ periodicity, forward evaluation replaces zero-state warmup transients with exact periodic fixed-point initialization paired with Implicit-Function-Theorem wrap-around BPTT:

$$\mathbf{x}_{\text{PSS}}[0] = (\mathbf{I} - \mathbf{A}^{N_p})^{-1}\mathbf{x}_0[N_p], \qquad \bar{\mathbf{x}}_{\text{wrap}} = (\mathbf{I} - \Phi'^\top)^{-1}\bar{\mathbf{x}}[0]$$

Linear `TPT-SVF` states solve in closed form, while nonlinear scalar asymmetric `ParaLRU` and demagnetized `Play-ADAA1` periodic orbits $e_0 = \Phi(e_0)$ converge in two Newton–Steffensen steps (< 1e-13 fixed-point error even at 10 s release on `Chain-09` and 30 s tanks on `Chain-08`). Aperiodic burst and sweep regimes (`R2..R4`) retain full-coreset warm-carry boundary latches.

**Intra-Cell 5×5 `Hysteretic-VarPro` (Atom S), 6×6 Asymmetric `Dynamic-VarPro` (Atom D), LTV Centroid Ridge & 1-D Wasserstein Pole Geodesics:** Before step 0 of outer strip optimization, four closed-form intra-cell projections wake waveshaper, hysteresis, asymmetric dynamic, and LTV pole gradients analytically while staying bit-identical to runtime strip atoms. Atom S 5×5 `Hysteretic-VarPro` (< 35 µs) executes strictly before Atom D using the delay-matched `ShapeS` affine law augmented with the Stop/Play quadrature loop column to seed `(hyst_rho_fp16, hyst_eta_fp16)` alongside `(lin_mix, wf_mix, g_even)`:

$$y_S = \lambda_{\text{lin}} d_{\text{al}} + (1 - \lambda_{\text{lin}})\Big((1 - \lambda_{\text{wf}}) a_{\text{odd}} + \lambda_{\text{wf}} w_{\text{odd}} + g_{\text{even}} a_{\text{even}}\Big)$$

Column 0 uses exact delay-matched $d_{\text{al}}$ (midpoint $0.5(d[m] + d[m-1])$ at 1×/2× and binomial $[0.25, 0.5, 0.25]$ at 4×, never raw $u_l[m]$ ). All basis columns and target residuals are mean-centered and 20 Hz high-passed before forming the 5×5 Gram so unipolar $a_{\text{even}}(r) \ge 0$ DC never biases AC-coupled targets, dropping collinear hysteresis or $w_{\text{odd}}$ columns cleanly when energy falls below $10^{-4} \Vert \mathbf{a}_{\text{odd}} \Vert_2^2$.

Series 6×6 Asymmetric `Dynamic-VarPro` (< 50 µs) breaks the `vca_slope = 0` multiplicative saddle point across cells `D_0 -> D_1 -> D_2 -> D_3` using staggered asymmetric $(\tau_{\text{atk}}, \tau_{\text{rel}})$ envelopes (`[1.5/40, 5/150, 12/400, 30/1500]` ms with 0.80, 0.95, 1.05, and 1.25 intra-cell lane stagger, or per-lane `L_0` subband solves when $\max f_c / \min f_c > 2.0$ ):

$$\log_2 \prod_{c=0}^{3} G_c(t) = \sum_{c=0}^{3} \mathrm{clamp}\big(b_c - s_c \psi_c(t), -5.0, +4.0\big), \qquad \psi_c(t) = \max\Big(\log_2\big(\max(e_c(t) - \theta_c, 0) + c_{\text{knee}}\big) - l_{\text{scale},c}, 0\Big)$$

`Dynamic-VarPro` initializes independent `tau_atk_inv_hz` and `tau_rel_inv_hz` under the four-point stationary guard (strictly after `Hysteretic-VarPro`, active dynamics, settled duration, and confirmed >= 1.0 dB R2 gain shift or attack/release hysteresis). It regresses $\Delta g_{\text{emp}}$ over 10 ms windowed RMS (2 ms hop) with quantiles at 15%, 30%, 45%, and 60%, active-quantile guard $l_{\text{scale},c} \le \log_2(e_{c,p90} - \theta_c + c_{\text{knee}}) - 0.05$, and downward-gate clamp $b_c \le 0.25 + s_c \psi_{95}$ when $s_c < 0$ , committing strictly on Lite `UattScore` gain while retaining a ±0.05 `vca_slope` saddle-breaker.

In addition, under-0.3 ms short-time log-centroid ridge regression against $(e_0, p_{\text{car}})$ seeds L_1..L_3 causal LTV couplings `(env_w_g, env_w_k, p_w_g)`, while under-20 µs 1-D Wasserstein CDF geodesic routing computes empirical spectral quantile transport $T_{k \to k+1}(\nu) = P_{k+1}^{-1}(P_k(\nu))$ across adjacent V-fold sweep knots to route coherent frequency translations directly into strip `log2_fc` targets so unseen multi-knob poses never split into bimodal ghost peaks.

**Wiener-Deconvolved Virtual-Internal-Wave Homotopy (`S_3` Seam Block-Splitting):** To prevent dark post-clip cabinets (`[L_4 -> M_4 -> L_5]` attenuating above 5 kHz) from muffling pre-clip `S_0..S_3` harmonic gradients on Lite, Pass 2 precomputes a per-stereo-channel coherence-regularized virtual internal target after subtracting parallel direct-dry blend $\hat{G}_{\text{di}, c} U_{\text{pdc}, c}$ :

$$\tilde{V}_{\text{virt}, c}(\omega) = \frac{\hat{H}_{\text{post}, c}^*(\omega)}{\lvert \hat{H}_{\text{post}, c}(\omega) \rvert^2 + \lambda_{\text{W}, c}(\omega)}\big(Y_c(\omega) - \hat{G}_{\text{di}, c} U_{\text{pdc}, c}(\omega)\big), \qquad M_{\text{W}, c}(\omega) = \frac{\lvert \hat{H}_{\text{post}, c}(\omega) \rvert^2}{\lvert \hat{H}_{\text{post}, c}(\omega) \rvert^2 + \lambda_{\text{W}, c}(\omega)}$$

Here $\hat{H}_{\text{post}, c} = \hat{H}_{\text{cab}, c}(1 + \hat{H}_{T_{\text{refl}}, c})$ and $\lambda_{\text{W}, c}(\omega) \ge 0.05^2 \max_\nu \lvert \hat{H}_{\text{post}, c}(\nu) \rvert^2 + P_{\text{noise}, c}(\omega)$. The virtual homotopy activates strictly on Lite when nonlinearity is active, post-clip high-frequency rolloff exceeds 6.0 dB, direct-dry energy fraction is below 0.25, and no `Op-T` quad feedback loop is active.

The 4×4 Cholesky-projected virtual `S_3` lane sum $\sum_{l=0}^3 g_{S_3, c, l} v_{S_3, c, l}$ passes through the exact active decimation or sharpening filter (`DECIM47_LIVE` at 2× or `SHARP3` at 1×), delivering 0.000-sample alignment with `Y_c` across 44.1..384 kHz, zero aliasing, and exact adjoint parity. Homotopy weight $\beta$ steps strictly across piecewise-constant plateaus $\beta = 0.25 \to 0.08 \to 0.0$ , resetting persistent `L-BFGS` secant history at each plateau boundary and locking $\beta \equiv 0.0$ before `STE` wire-snap for zero surrogate bias at convergence.

Filter stages `L_1..L_5` unlock causal couplings `(env_w_g, env_w_k)` and `L_0..L_5` unlock `p_w_g` (independently addressable via AFARS while preserving `L_0` `env_w_g == 0.0` and `env_w_k == 0.0`), paired with continuous refinement over active seeded `{T, P, Q}` coordinates so harmonic gradients refine the pre/post-clip factorization until tier $t$ wire-snaps and locks.

**Progressive Cached `t = 0 -> 1 -> 2 -> 3` Parameter-Level Stop-Gradient `VM_t` Graph:** Tiers converge and wire-snap progressively (`t = 0 -> 1 -> 2 -> 3` across Lite -> Full -> Pro -> Ultra, never stepping `Strips 1..7` simultaneously against a moving `s_core_<t`), caching frozen lower-tier strip trajectories `(y_strips_<t, s_core_<t)` across the coreset/minibatch once each tier locks (~4× strip evaluation speedup and a stationary landscape for upper tiers).

Because frozen `s_core_<t` feeds `Strips >= t` nonlinearly at $f_{s,\mathrm{core}}$ and cumulative `y_strips_<=t` feeds post-strip 1× T reflections and post-strip `TransportQuad` blocks, tier $t$ optimizes through the full parameter-level stop-gradient VM graph with zero separate post-hoc quantization-aware phase:

$$\hat{y}_t = \mathrm{VM}_t\big(u, c; \mathrm{sg}(\Theta_{<t}^{\text{wire}}), \mathrm{STE}(\Theta_t)\big), \qquad \mathbf{W}_{\text{ro},t}^{(0)} = \mathbf{0}$$

Concurrently, `v_T -> Strip` feedback ingress with lag $\tau \ge 4$ host frames is constrained strictly to tiers $\le t(s)$ (`Quad q <= t(s)`), where any quad feeding active strip-return ingress is driven by tier-causal `(u_in, y_strips_<=q)` while post-strip quads with zero strip-return readers receive cumulative `y_strips_<=t`.

This tier-causal split keeps lower-strip caches `(y_strips_<t, s_core_<t)` and `REQ-5.6` prefix truncation 0-ULP exact, gives Arena 0 (Strip 0 + Lite 1× T + `{P, Q}` + AFARS under 0 ULP `u_0` centering) 100% pure Lite gradients, and guarantees 0-ULP step-0 parity at $\mathbf{W}_{\text{ro},t}^{(0)} = \mathbf{0}$.

| Subspace Domain | Nested Tier Structure (Lite / Full / Pro / Ultra) | Wire Precision & Structural Invariants |
| :--- | :--- | :--- |
| Seven-Atom Strips (`[L -> M -> D -> S] × 4 + [L_4 -> M_4 -> L_5]`) | 1 / 2 / 4 / 8 homogeneous strips (8..64 stereo lanes; 4..32 mono fast-path lanes; 24 / 48 / 96 / 192 biquads/ch) | ZDF `TPT-SVF` `L_0..L_5` (`log2_fc_hz`, `k`, `c_{lp,bp,u}`, causal `L_1..L_5` couplings, `L_0` `env_w_* == 0`), 3-source M/S `(u_in, s_core_<t, v_T)` ingress, contractive 4×4 `M_0..M_4` (`‖M_c‖₂ ≤ 1` + `ms_couple_c`), asymmetric `ParaLRU` `D_0..D_3` (`tau_atk_inv_hz`, `tau_rel_inv_hz`), and hysteretic `S_0..S_3` (`hyst_rho_fp16`, `hyst_eta_fp16`, `AlgADAA1(4096)`, `C^2` wavefolder, `lin_mix`, zero-DC `g_even`); explicit `u16` `rect_sign_mask` excluded from continuous steps |
| Analytic VarPro Readout (`[W_ro, G_di]`) | Pre-downsample `W_ro * Phi` contraction (28 features/strip = 56 floats/strip stereo) + `G_di[L, R]` = `[30, 58, 114, 226] <= 256` columns + `g_strip[0..8]` | Eliminated analytically in < 1 ms via Block-Triangular Zone+ERB `f64` `uplo='U'` Cholesky inside live `STE(Theta_t)` `VM_t` graph; binary32 `W_ro[28]` base (224 B/strip) + retained binary16 `W_ro_head[8][2][28]` deltas |
| `D_0` Front-End Sensing (Arena 0) | 4 sensing lanes (shared across Lite..Ultra) with Log-Knee VCA (`[-5.0, +4.0]` octaves; `sense_vca_w` in `[-512.0, 512.0]`) | Mixed binary32 poles/log-knee fields + retained binary16 sensing and VCA weights |
| Pooled `Op-P` & Phasor Crossbar | Seeded from Pass 1 + continuous coordinate refinement (`op_p_fc_trk_log2_hz`, `op_p_alpha_oct`, `op_p_beta_oc2`, `phasor_freq_hz`, `carrier_basis_w`, `crossbar_op_gains`) | 4 binary32 (`phasor_freq_hz`) + retained binary16 crossbar tables; discrete `phasor_init_phase_q32` fixed; 4 `phasor_stereo_phase` at Full..Ultra |
| Pooled `Q` ZOH & Staircase Bus | Audio-seeded + continuous coordinate refinement (`gamma_bc`, `zoh_rate_hz` / `zoh_hold_depth`, `beta_q`, `kappa_h`, pre-core & post-core 1× mixes) | Binary32 `gamma_bc`/`zoh_rate_hz` + binary16 `beta_q`/`kappa_h`/mixes with smooth `C^1` Hermite staircase & phase-wrap ZOH evaluation |
| Unified 1× `T` Continuous-Lag Reflections | Seeded from Pass 1 `H_post` / delay dictionary + active-tier refinement (locked on tier `t` wire-snap): 16 / 32 / 48 / 64 damped taps | Continuous-time lags `tau >= 1` host frame (0.02..85 ms, `O(K)` MACs across 44.1..384 kHz), ZOH damping poles, and binary32/binary16 reflection tap gains |
| Unified 1× `Op-T` Quads & Schroeder FDN | Seeded from Pass 1 + coordinate refinement across 1 / 2 / 3 / 4 quads (4..16 lines) and 0 / 8 / 12 / 16 Schroeder stages (`||M_fb||_2 <= 1`, `M_series`, `V_ceil = 4.0`) | Binary32 `delay_samples` `[5, 240000]` (`tau >= 4` on tier-causal `Quad q <= t(s)` `v_T -> Strip` returns, `ramp_spans_samples <= 48000.0`), bipolar `g_loop` in `[-0.9990, +0.9990]`, `r_dc`, `damp_pole`, `lfo_rate_hz` + `lfo_lane_src_packed`, ±64 Hz `ramp_rate_hz`; `freeze_mix` in `[0, 0.999]` |

**Discrete Polarity & Phase Seeding & Quad-LFO Binding:** Pass 1 and Phase 2A initialize each strip's `rect_sign_mask`, `phasor_init_phase_q32`, `lfo_phase_off_q16`, `ramp_phase_off_q16`, 1× `T` continuous reflection lags, and `allpass_delays`.

During Stage 2, differentiable ControlBus Quad-LFO parameters (`lfo_base_hz`, `lfo_skew`, `dyn_gate_base_fp16`, `dyn_terms`, `dyn_z_head_fp16`, `w_lfo_fm_lt` with tapered group-L1) jointly train alongside gauge-free Op-T lane frequencies; any lane within |f_lane - f_cb| <= 0.08 Hz binds automatically into `lfo_lane_src_packed` ([ADR-0030](../../adr/0030-sona-v5-seven-atom-interleaved-architecture.md)).

**Conditioned Unconstrained Optimization Coordinates:** To remove multi-decade curvature disparities during optimization, continuous parameters optimize in unconstrained coordinates $u \in \mathbb{R}$ via smooth analytic bijections with exact analytical chain-rule Jacobians $\partial v / \partial u$:

| Coordinate Transform | Parameter Families & Canonical Domain Bounds | Forward Bijection `u -> v` & Derivative Property |
| :--- | :--- | :--- |
| **`ComplementLog`** | Low edge 0.0 (pack snap 0.0 below 1e-7): `lru_alpha_rel`, `lru_alpha_atk`, `sense_lru_alpha_rel`, `refl_damp_pole` (0.9995), `damp_pole` (0.9995); low edge > 0.0: `r_dc` in `[0.95, 0.999995]` | Given `c_min = 1 - r_max`, `c_max = 1 - r_min`, and `s = sigmoid(u)`: strictly increasing `r_cl = 1 - c_max * (c_min / c_max)^s` with positive derivative |
| **`LogBox`** | Strictly positive ratios (`v_min > 0`): strip `L_0..L_5` `svf_g` and damping `svf_k` in `[0.05, 4.0]` (log damping `eta = ln(k)`), `refl_delay_samples` `[1.0, 4096.0]`, `delay_samples` `[4.0, max_tau]` (`>= 5.0` self-FB), `sigma_knee` `[1e-3, 4.0]` (`0x4400`, `V_ceil = 4.0`) | Exponential scaling `v = v_min * (v_max / v_min)^sigmoid(u)` with strictly positive Jacobian `v * ln(v_max / v_min) * s * (1 - s)` |
| **`AsinhBox`** | Signed `[-V, +V]`: `g_loop` (bipolar `[-0.9990, +0.9990]`), `ramp_rate_hz` (±64 Hz), `adaa_drive` (s=1, V=32), `lru_bias_drive`, `c_lp`, `c_bp`, `c_u`, `w_in_hwy`, `w_in_t`, `out_gain` (`[-4.0, +4.0]`), `op_p_to_core`, `phasor_to_core`, `carrier_basis_w`, `sense_in_l/r`, `crossbar_op_gains`, `input_gains`, `wet_tap_l/r`, `refl_gains`, `sense_vca_w` (`[-512.0, 512.0]` for Log-Knee VCA `[-5.0, +4.0]` octaves), `phasor_freq_hz`; non-neg `[0, V]`: `beta_q`, `lfo_rate_hz`, `lru_duhem_gamma`, `lfo_depths`, `ramp_spans_samples` | Symmetric `v = s * sinh(c * (2 * sigmoid(u) - 1))` or non-negative `v = s * sinh(c * sigmoid(u))`, where `c = asinh(V / s)` |
| **Bounded `Box`** | Clamped angles `[-pi, +pi]` (`scat_psi`, `fb_psi`, `phasor_stereo_phase`), `allpass_g` `[-0.75, 0.75]`, `g0`, `g_inf` `[0.0, 2.5]`, `hyst_rho` `[0.02, 4.0]` (zero-snap inactive), `hyst_eta` `[0.0, 0.85]`, unit `[0, 1]` (`lin_mix`, `lru_kappa`, `sense_lru_kappa`, `lru_stereo_link`, `lru_signed_mix`, `gamma_bc`, `wavefolder_mix`, `window_depth`), `zoh_hold_depth` `[0.0, 0.9999]`, `freeze_mix` `[0, 0.999]` | Linear logit `v = v_min + (v_max - v_min) * sigmoid(u)`; clamped angles never wrap modulo `2 * pi` so `(1 - mu_freeze) * scat_psi` stays continuous |

$$c_{\min} = 1 - r_{\max}, \qquad c_{\max} = 1 - r_{\min}, \qquad r_{\mathrm{cl}}(u) = 1 - c_{\max}\left(\frac{c_{\min}}{c_{\max}}\right)^{\sigma(u)}, \qquad \frac{\partial r_{\mathrm{cl}}}{\partial u} = (1 - r_{\mathrm{cl}})\ln\left(\frac{c_{\max}}{c_{\min}}\right)\sigma(u)(1 - \sigma(u)) > 0$$

$$v_{\mathrm{asinh}}(u) = s\sinh\big(c(2\sigma(u) - 1)\big), \qquad t = \tanh(u / 2) = 2\sigma(u) - 1, \qquad \frac{\partial v_{\mathrm{asinh}}}{\partial u} = \frac{s c}{2}\cosh(c t)(1 - t^2)$$

**Poincaré Upper-Half-Plane SVF Preconditioning, Sketched Kaufman `TR-LM` & 1-D `Spectral-OT`:** With `svf_k` in `[0.05, 4.0]` parameterized in `LogBox` via $\eta = \ln k$ , the Amari Poincaré $\mathbb{H}^2$ natural-gradient metric factor $\mathrm{clamp}(k, 0.05, 2.0)^2$ on `log2_fc_hz` applies strictly inside the outer optimizer's diagonal initial preconditioner $\mathbf{H}_0$ —never inside raw gradient packing—preserving < 1e-6 central FD parity and symmetric `L-BFGS` secant pairs across $Q \in [0.25, 20]$, paired with 4-band sketched Kaufman `TR-LM` damping on stiff valleys.

When modulation or clocked ZOH quantization is active (`mod_detected || zoh_detected`), pooled `{T_mod, P, Q}` refinement optimizes carrier frequencies, LFO rates, and ZOH clocks under 1-D Wasserstein-1 Spectral Optimal Transport (`Spectral-OT`) over the noise-floored log-frequency spectrum, reusing the 1-D optimal transport VJP operator to provide cycle-skipping-free frequency lock gradients.

**Multi-RHS VarPro Shared-Backbone Co-Training & Envelope-Theorem `L-BFGS` Curvature Persistence:** When $P \ge 1$ and $K_{\text{rep}} \le 4$ diverse shared-`INPC` stems (`ReferencePivot` $k = 0$ plus up to 3 stems maximizing nonlinearity, crest, and spectral divergence) are present during Lite backbone boosting, one strip forward pass extracts the 28-column basis $\mathbf{\Phi}(\mathbf{u}_{\text{dry}}; \Theta_{\text{shared}})$ and one 28×28 Cholesky solves all $K_{\text{rep}}$ per-stem readouts in under 0.2 ms.

The outer loop pulls back the weighted Envelope-Theorem gradient $0.55 \mathcal{L}_{\text{VP}, 0} + \frac{0.45}{K_{\text{rep}}-1}\sum_{k=1}^{K_{\text{rep}}-1} \mathcal{L}_{\text{VP}, k}$ into shared `M_0..M_4` and `L/D/S` coordinates while committing stem 0's `w_ro_lr` at wire-snap for 0-ULP `ReferencePivot` readout exactness.

Across inner 4-step pure VarPro readout refreshes that leave domain weights and `STE` mode unchanged, the outer optimizer preserves its `m = 7` `L-BFGS` secant history (`s_hist`, `y_hist`, `rho_hist`), re-evaluating the gradient at the projected readout and resetting history strictly on descent failure or at 12-step macro-epoch `AdaptiveDualWeights` / `STE` boundary transitions. Line search uses safeguarded quadratic Armijo interpolation $\alpha_{\text{next}} = \mathrm{clamp}(-g_0 \alpha^2 / (2(f(\alpha) - f_0 - \alpha g_0)),\ 0.15\alpha,\ 0.65\alpha)$ to reach local valleys in 1 to 2 evaluations.

**Bi-Level Regime-Matched Outer Optimizer, Observable `Subspace-LM` & 4-Regime Warm-Carry Multiple-Shooting:** Above inner < 1 ms closed-form Block-Triangular VarPro Cholesky, the outer optimizer and window schedule match the capture regime inside compact 4,096 B `L+M` and 2,064 B `D+S` workgroup SRAM ([ADR-0030](../../adr/0030-sona-v5-seven-atom-interleaved-architecture.md)), decoding full 96,000–120,000-frame coresets for all enabled stationary stems without 4,096-frame (85 ms) off-pivot truncation.

For single-snapshot captures where $P = 0$, the outer loop runs deterministic full-window (`N_macro = min(N_active, round(2.0 * fs))`, partitioned into 16,384-frame streaming chunks) Reduced-Manifold Preconditioned `L-BFGS` / `L-SSBroyden` and Gauss–Newton with exact inner Block-Triangular VarPro projection.

For parametric datasets where $P \ge 1$ , Stage 2 runs the Dual Within-Stem and Adaptive Ridge Multivariate Harmonic-Scaling Stage Router. It extracts 10-D per-window acoustic invariants (excluding muted windows below -70 dBFS from spectral ratios) and combines exact within-stem partial differences on single-axis V-fold sweeps (classifying pure output gain when spectral ratio variation satisfies $\rho_{\text{gain}} < 0.03$ ) with rank-safe linear-plus-hinge adaptive ridge multivariate regression over scattered and switch stems plus a fail-open active-knob floor (`REQ-1.6`).

Using those stage masks on frozen $\Theta_{\text{board}}$ , Stage 2 connects all captured windows and settings $\lbrace \mathbf{u}_w \rbrace_{w=1}^W$ through a Euclidean control-space Minimum Spanning Tree (`MST`) rooted at `ReferencePivot` $w^\star$ .

Whenever exact 1D ray-secant coverage is absent, Stage 2 predicts warm-starts $(\boldsymbol{\theta}_{\text{pred}}, \mathbf{z}_{\text{pred}})$ via anisotropic `1.5-Entmax` multi-parent cross-attention with temperature $\tau_{\text{hom}} = 0.50$, audio-derived control weights $w_c^{\text{ctrl}} = 0.25 + \lvert \text{slots}_c \rvert / 16$, and switch metric scale 2.25, plus inclusion-exclusion switch addition from solved single-switch ancestors, dispatching parallel tree-depth waves across deterministic WASM and multi-core workers (`REQ-4.3`).

At the deterministic single-control and single-switch synchronization barrier (after single-knob stationary stems, single-switch stems, and 1D V-fold sweeps finish in canonical ascending order), Stage 2 assembles a sub-1 ms provisional Level-1/2 Helmert Functional-ANOVA main-effect predictor $\bar{\boldsymbol{\theta}}_{\text{ANOVA}}(\mathbf{s}, \mathbf{u})$ to warm-start multi-control interior, Halton, and corner solves with 0-ULP 1-vs-N worker determinism.

To eliminate cross-stem internal strip nullspace drift across $D \le 128$ unlocked targets without biasing genuine 2D/3D nonlinear interactions toward additive 1D predictions, each multi-control `Subspace-LM` solve projects its proximal consensus trust penalty $\boldsymbol{\Lambda}_{\text{ANOVA}}$ strictly into the unobservable nullspace $(\mathbf{I} - \mathbf{U}_r \mathbf{U}_r^\top)$ while optimizing inside the Observable Rank $r$ `PiSSA` Subspace basis $\mathbf{U}_r \in \mathbb{R}^{D \times r}$ with $r = \min(D, \max(12, 2P + 6)) \le 24$ via under-3 µs $r \times r$ `uplo = 'U'` Cholesky:

$$\big(\mathbf{J}_r^\top \mathbf{J}_r + \lambda_{\text{LM}} \mathbf{D}_r\big)\Delta\boldsymbol{\xi} = -\mathbf{U}_r^\top \mathbf{g}_\theta, \qquad \boldsymbol{\vartheta} = \mathrm{clamp}\big(\boldsymbol{\theta}_{\text{anchor}} + \mathbf{U}_r \boldsymbol{\xi},\ \mathbf{lo},\ \mathbf{hi}\big)$$

The basis $\mathbf{U}_r$ spans solved 1D sweep tangents, nonzero warm-start displacement, initial 4-group root-loss UATT Jacobian rows $\mathbf{B}^{(0)}$ (`Spectral`, `Nonlinear`, `Dynamic/Temporal`, `Mod/Spatial`), and top-sensitivity coordinates via modified Gram–Schmidt.

Each `Subspace-LM` solve initializes one `iter = 0` Ultra-tier `AdaptiveDualWeights` update from warm-start residual breakdown held strictly constant through convergence and GRAS export. It refreshes directional `z_head[1..8]` via radial-gated VarPro—locking `z_head[0]` on unmuted stems within 12 dB of ReferencePivot when scalar gain targets are routed and unlocking below -12 dB for exact linear mute—and exports converged Jacobian rows directly into `"GRAS"` `pullback_b_factors`.

Off-pivot stationary solves evaluate Stratified 4-Regime Warm-Carry Multiple-Shooting across 16,384 active BPTT frames partitioned via `coreset_regime_offsets` into four settled shots (4,096 frames in R1 multisine, 6,144 in R2 staircase/decay, 3,072 in R3 chirp/IMD, and 3,072 in R4 stereo contrast) seeded from a linear-time full-coreset sweep latching exact causal carry states (`Op-T` rings, `ParaLRU` envelopes, `Q0.192` LFO phases) at each shot entry. Whenever moved controls activate temporal, dynamic, or carrier-LFO targets, four final polish steps run over a continuous >= 32,768-frame window spanning the R1 -> R2 boundary.

On 9-knot symmetric V-fold `MODE_A_SWEEP` stems, Stage 2 folds mirrored forward and return legs onto the five canonical knots $\lbrace -1, -0.5, 0, +0.5, +1 \rbrace$ to cancel first-order $-\dot{u}\tau$ ballistic slew bias, exporting $(\hat{\boldsymbol{\vartheta}}^{(w)}, \mathbf{B}_w, \mathbf{d}_w)$ for sub-2 ms Helmert-gauge Joint Sparse Functional-ANOVA assembly.

| Regime / Stage | Outer Optimizer & Horizon Budget | Normative Bi-Level Optimization Contract |
| :--- | :--- | :--- |
| **Phase 2A Screening** | Fast `DryGuide` Strip Screening & `P == 0` Linear Gate | Scores physics-seeded candidates (< 30 ms VarPro projection); locks `linear_only = true` strictly when `P == 0` and `phase_lock_db <= -22.0` (coherent), `dyn_env_db <= 0.25`, `skew_amp_err <= 0.05`, `am_mod_db <= 0.25`, and `fm_cents <= 3.0` hold simultaneously |
| **`P == 0` Single Setting / Backbone Boost** | Streamed Reduced-Manifold `L-BFGS` (`m = 7` Persistence) + Poincaré `H^2` / Kaufman `TR-LM` + Multi-RHS `GNvpro` | Executes as `M = 1` inside the unified `t = 0..3` loop: `PSS` wrap-around BPTT on periodic R1, `5×5` `Hysteretic-VarPro` -> `6×6` asymmetric `Dynamic-VarPro`, `S_3` piecewise-plateau homotopy (Lite), full `N_macro` over 16,384-fr chunks with Poincaré `H_0` preconditioning, macro-block-frozen equivariant ridge, matrix-free `GNvpro`, `H_diff`, and Babai/`GPTQ` wire rounding |
| **`P >= 1` MST `Subspace-LM` (Root `w⋆`)** | Rank-`r <= 24` `PiSSA` `Subspace-LM` + Nullspace ANOVA Consensus + 4-Regime Warm-Carry Multiple-Shooting | Dual harmonic-scaling + 1-D Wasserstein CDF pole router, anisotropic `1.5-Entmax` MST + canonical `(stem_index, window_idx)` sub-1 ms Helmert-ANOVA multi-control warm-starts with `(I - U_r U_r^T)` nullspace penalty, `iter = 0` Ultra `AdaptiveDualWeights`, -12 dB radial-gated `z_head[1..8]` VarPro, 16,384-fr warm-carry shots + >= 32,768-fr macro polish, exporting `(\hat{\theta}^{(w)}, B_w, d_w)` to `"GRAS"` |
| **Unified Progressive `t = 0..3` `VM_t` Loop (`§2.4`)** | Mode-Matched `Live 2×` (Lite/Full) & `Master 4×` (Pro/Ultra) Multi-Stem `VM_t` Graph | Converges tiers once (`t = 0 -> 1 -> 2 -> 3`) across all `M` stems (`K_rep <= 4` `1.5-Entmax` salience + `ReferencePivot`) with topological candidate diversity, unlocks tier-sliced `AFARS` targets (`tier_target_end[t-1..t]`) over full multi-regime coresets, caches frozen `(y_strips_<t, s_core_<t)` (~4× speedup), applies `SO(7)` SpinQuant (`t = 0`) + Babai wire-snap, and projects `w_ro_head[1..7]` via 9×9 Woodbury `z_head`-leverage cross-attention |

Under the non-quadratic composite perceptual objective $\mathcal{L}_{\mathrm{comp}}(\boldsymbol{\theta}, \boldsymbol{\alpha})$, $\partial_{\boldsymbol{\alpha}} \mathcal{L}_{\mathrm{comp}} \ne \mathbf{0}$ even at the Zone+ERB L2 VarPro optimum $\boldsymbol{\alpha}^*(\boldsymbol{\theta})$. Consequently, the bi-level loop pairs inner < 1 ms closed-form Block-Triangular Zone+ERB `f64` Cholesky VarPro refreshes of `[W_ro, G_di, linear 1x T reflections]` with live `STE` wire-rounded outer steps over $(\boldsymbol{\theta}, \boldsymbol{\alpha})$ before locking each completed tier's strips and 1× T slice.

All perceptual loss breakdowns expose exact unweighted scalar terms in `raw` (`UattDomainRawLoss`) alongside multiplier weights, so diagnostic `PhaseLock_dB` always equals `10 * log10(max(raw_phase_lock, 1e-12))` (or -120.0 when inactive) independent of `w_phase_lock`.

Phase 2A–2C and §2.4 use empirical macro-region coherence $\gamma_r^2$, smooth $C^1$ ramp $g_{\mathrm{coh}}$ over $[0.15, 0.25]$, empirical `skew_gate = max(1.0 - mean_gamma_phase, 0.05)`, and per-domain smooth $C^1$ repeatability excess $\phi_{\mathrm{ex}}$ ([ADR-0030](../../adr/0030-sona-v5-seven-atom-interleaved-architecture.md)):

$$\gamma_r^2 = \mathrm{clamp}\left(1 - \frac{0.5 E_{\mathrm{rep},r}}{\max(S_{\mathrm{rep},r}, \epsilon_{\mathrm{floor}})}, 0, 1\right), \qquad g_{\mathrm{coh}}(\gamma_r^2) = \frac{1}{2}\left(1 - \cos\left(\pi \mathrm{clamp}\left(\frac{\gamma_r^2 - 0.15}{0.10}, 0, 1\right)\right)\right)$$

$$\phi_{\mathrm{ex}}(e_d; f_d, \epsilon_s) = e_d \quad (f_d \le 0), \qquad \phi_{\mathrm{ex}}(e_d; f_d, \epsilon_s) = \frac{1}{2}\left((e_d - f_d) + \sqrt{(e_d - f_d)^2 + \epsilon_s^2}\right) - \frac{1}{2}\left(-f_d + \sqrt{f_d^2 + \epsilon_s^2}\right) \quad (f_d > 0)$$

$$\mathcal{L}_{t,\mathrm{uatt}} = \sum_{d \in \mathcal{D}_{\mathrm{active}}} w_{t,d}^{(k)} \phi_{\mathrm{ex}}\left(\mathcal{L}_{t,d}^{\mathrm{raw}}; f_{d,\mathrm{sq}}, \epsilon_{s,\mathrm{sq}}\right)$$

Whenever $f_d \le 0$ (matching deterministic or `R = 1` targets), $\phi_{\mathrm{ex}}$ evaluates as the exact identity $e_d$ with zero attenuation of deterministic gradients. For linear metrics, $f_d = \chi_{\mathrm{guard}} d_{\mathrm{rep},d}$ and $\epsilon_s = 0.05 \tau_{\mathrm{Ultra},d}$.

When $\phi_{\mathrm{ex}}$ gates squared domain residuals $\mathcal{L}_{t,d}^{\mathrm{raw}}$ at variance scale $\tau_{t,d}^2$, both the guard floor $f_{d,\mathrm{sq}}$ (converted from linear `RepeatabilityBaseline` distances into the matching squared residual units) and $\epsilon_{s,\mathrm{sq}} = 0.05 \tau_{\mathrm{Ultra},d}^2$ MUST match the squared units of $\mathcal{L}_{t,d}^{\mathrm{raw}}$.

Active domains normalize via $r_{t,d} = \mathcal{L}_{t,d}^{\mathrm{raw}} / \tau_{t,d}^2$, where every domain budget variance $\tau_{t,d}^2$ is computed in the **exact physical unit** of $\mathcal{L}_{t,d}^{\mathrm{raw}}$ (for example, `am_mod_db(t)^2` in $\mathrm{dB}^2$ for `mod_am`, without applying a spurious $(\ln 10 / 10)^2$ factor to already-decibel residuals).

Multiplicative dual shares update via bounded entropic mirror ascent with $\eta_{\mathrm{dual}} = 0.25$ and active-mask projection $\Pi_{\Delta_{\mathrm{cap}}}$ onto the bounded capped simplex satisfying $\sum_{d \in \mathcal{D}_{\mathrm{active}}} \pi_{t,d}^{(k+1)} = 1$ with $\pi_{t,d}^{(k+1)} \in [\pi_{\min}, \pi_{\max}] = [0.015, 0.45]$ whenever $\lvert \mathcal{D}_{\mathrm{active}} \rvert \pi_{\max} \ge 1$, and $\pi_{t,d}^{(k+1)} = 0$ for inactive $a_d = 0$, **strictly at outer block boundaries** followed by `L-SSBroyden` history reset, while weights remain frozen inside every Strong Wolfe line search:

$$\mathrm{UattScore}_t(\theta) = 10 \log_{10}\left(\frac{1}{\lvert \mathcal{D}_{\mathrm{active}} \rvert} \sum_{d \in \mathcal{D}_{\mathrm{active}}} r_{t,d}(\theta) + 10^{-12}\right), \qquad \tilde{\pi}_{t,d}^{(k+1)} = a_d \pi_{t,d}^{(k)} \exp\left(\eta_{\mathrm{dual}} \mathrm{clamp}\left(\ln\max(r_{t,d}^{(k)}, 10^{-3}), -2.0, 2.0\right)\right)$$

$$\boldsymbol{\pi}_t^{(k+1)} = \Pi_{\Delta_{\mathrm{cap}}}\left(\tilde{\boldsymbol{\pi}}_t^{(k+1)}; \mathcal{D}_{\mathrm{active}}, \pi_{\min}, \pi_{\max}\right), \qquad w_{t,d}^{(k+1)} = \frac{\pi_{t,d}^{(k+1)}}{\tau_{t,d}^2}$$

| Composite Loss Term | Canonical Mathematical Formulation (Evaluated Post-Warmup) |
| :--- | :--- |
| **`MinPhaseErbletBank` Phase & Zone M/S (`#1 2D-RBA`)** | Paired real-FFT analytic bank (`L + jR`) with 36 raised-cosine cepstral min-phase ERB bands across `[20 Hz, min(20_000 Hz, 0.48 f_s)]` (zero group-delay ripple), `(gamma^2)`-gated `L_phase`, and Zone-segmented ERB `Mid + Side` log-envelope weighted via `#1 2D-RBA 36×4` (`N_floor` floor) |
| **`L_Mod(AM+IF+ILD+Spin)` & Diagonal Bispectrum** | ERBlet AM (0.75..150 Hz) + `IF_mod` FM (1..16 Hz) + `ILD_mod` + `Spin ±` flux, paired on macro windows (`>= 16,384` frames) with Phase-Invariant Diagonal Bispectrum `Re(A[k]^2 * conj(A[2k])) / M^3` for exact `±beta` LFO skew sign recovery ([ADR-0030](../../adr/0030-sona-v5-seven-atom-interleaved-architecture.md)) |
| **Stereo Signed `C_LR` (`IPD/ITD/IC`)** | Normalized complex cross-coherence `(C_LR_re, C_LR_im) / sqrt(P_L P_R)` and Zone-0 `Tail_IC` capturing `L↔R` swaps, dual-mic ITD inversions, and stereo decay tail width (`ref[qual.uatt.eight-domains]`) |
| **`#3 EnvOT`, `64×32 TF-Sinkhorn` & ERB 1D `SpecOT`** | Embedded 1D Wasserstein-1 spectral transport over the 36 ERB bands (`20 Hz..min(20_000 Hz, 0.48 f_s)`) plus macro `EnvOT` and 64×32 `TF-Sinkhorn` (`>= 32,768` frames) matching long reverb tails and optical release curves |
| **`5-View Skew` (`Skew_amp`, `Skew_slope`)** | `(1 - gamma^2)`-gated `Zone >= 1` signed amplitude skewness `S_amp(v) = mu_3(v)/sigma(v)^3` and time-domain sample-difference slope skewness `S_slope(v) = mu_3(Delta v)/sigma(Delta v)^3` across fullband plus 4 uniform overlapping ~3.3-octave C¹ raised-cosine log-registers (`[20-250, 120-1500, 600-6000, 2400-min(20_000, 0.48 fs)] Hz` via 2 paired real-IFFTs/FFTs, `ref[qual.uatt.eight-domains]`) |
| **Subsonic, Ultrasonic & Zwicker** | Subsonic < 20 Hz DC drift bound, Ultrasonic > 20 kHz stopband excess penalty (`[20 kHz, f_s/2]` when `f_s > 40 kHz`), and Zwicker specific-loudness masking bounds (-27 / -10 dB/ERB spreading, -18 dB tone offset, -75 dB floor, `ref[qual.eval.thermal-hiss]`) |

Live `STE(Theta_t)` forward rounding across the progressive parameter-level sg + STE `VM_t` Matryoshka graph (§2.2, §2.4) applies IEEE-754 binary16 RNE strictly to parameters quantized on binary16 wire or hydrated storage (`REQ-8.5`). Retained binary16 targets cover strip binary16 lanes (excluding `rect_sign_mask`), Strip-Highway ingress and contractive `M_0..M_4` mixing weights, pooled Q binary16 fields (`beta_q, kappa_h`, pre/post-core mixes), and `Op-T` binary16 fields (reflection gains, wet taps, `M_series`, and loop mixes).

They also cover D_0 sensing and Crossbar binary16 tables and readout weights (`W_ro_head[8][2][28]` + 8 scalar `g_strip` gains). Every non-hydrated binary32 field—spanning strip L_0..L_5 `log2_fc_hz` cutoffs, `W_ro[28]`, pooled Q `gamma_bc` and `zoh_rate_hz`, TransportQuad delays/rates/poles, 1× T reflection continuous lags and damping cutoffs, and strip D_0..D_3 `tau_inv_hz` decay rates—stays unquantized.

**Workgroup SRAM Execution & Parameter-Level Stop-Gradient `VM_t` Composition:** Across single-encoder 256 × 1,024 = 262,144-subsample hierarchical scans (4,096 B `L+M` and <= 3,136 B `D+S` 2-step `Quasi-ELK` workgroup SRAM inside 16,384 B adapters, <= 8 storage bindings), forward and adjoint passes step each strip across full stems with zero CPU inter-tile sync barriers (§3.2). Multi-tier optimization executes strictly inside the unified progressive cached parameter-level stop-gradient `VM_t` graph:

| Multi-Tier Strategy | Normative Initialization, Loss Scaling & Nesting Rules |
| :--- | :--- |
| **Progressive Cached `VM_t` Stop-Gradient Graph (`[1, 2, 4, 8]` Strips)** | Converges `t = 0 -> 1 -> 2 -> 3` (`Live 2×` on Lite/Full, `Master 4×` on Pro/Ultra), caches frozen `(y_strips_<t, s_core_<t)` (~4× speedup), and evaluates `y_hat_t = VM_t(u, c; sg(Theta_<t^wire), STE(Theta_t))` from `W_ro,t^(0) = 0` with tier-causal `v_T -> Strip` returns (`Quad q <= t(s)`); gives Arena 0 (`Strip 0` + Lite 1× T + `{P, Q}` + origin-centered `AFARS`) 100% pure Lite gradients while upper tiers cancel lower-tier `fp16` wire error live without prefix override blocks |
| **Zero-Fallback Structural Monotonicity** | Starting each unlocked tier `t` at exact `W_ro,t^(0) = 0`, zero tier-`t` reflection/quad wet deltas, and zero upper-strip `W_ro_head` delta feeds `y_strips_<=t == y_strips_<t` into post-strip T at step 0 across every stem and trajectory, guaranteeing 0-ULP step-0 parity, non-regressive adjacent-tier `UattScore`, and psychoacoustic JND monotonicity by construction |

Candidate acceptance uses unweighted composite `UattScore` across nested tiers (<= 0.25 dB Ultra regression and zero already-passing Ultra domain exceeding ratio 1.25). Outer bi-level macro optimization terminates on `|ΔUATT_Score_3| < 0.01` dB/epoch across outer macro blocks (`ref[qual.tiers.floors-not-stopping-criteria]`), locking `STE` wire-snapped tiers alongside inner Block-Triangular VarPro (§2.3–§2.4) and archiving 2.0–2.5 s `INPC`/`STMC` capsules (`ref[container.proj.inpc-capsule]`, `ref[container.proj.stmc-capsule]`).

### 2.3 Pass 3 — Zone/ERB Nested 4-Tier `G_ERB` VarPro Warm-Start & Schur Re-Balancing

`r[train.pipeline.nested-varpro-schur]`

Pass 3 defines the inner < 1 ms closed-form Zone+ERB Block-Triangular Variable-Projection (`G_ERB`) and Schur re-balancing operator invoked during reduced-manifold bi-level optimization (§2.2) and periodic sufficient-statistic refreshes (§2.4–§2.5), contracting `W_ro * Phi` pre-downsample without separate post-hoc QAT passes ([ADR-0030](../../adr/0030-sona-v5-seven-atom-interleaved-architecture.md)).

It solves the eliminated linear readout subspace (`[W_ro, G_di]` across 30, 58, 114, or 226 `STAT` columns <= 256, plus active linear 1× T reflection tap gains) across nested strips (`REQ-5.1`, `REQ-5.2`). To unlock scale-equivariant Phase-1 `1× T` reflection co-optimization without violating Envelope-Theorem finite differences, the ridge diagonal uses column-energy weights $s_c = \Vert \boldsymbol{\psi}_{W, c}(\boldsymbol{\theta}_{\text{block}}) \Vert_2^2 + \varepsilon_0$ frozen strictly at each `L-BFGS` macro-block boundary (preserving < 1e-7 central FD parity inside every macro block).

For single-solve dual-rate `REQ-5.5` parity, Pass 3 forms a ~15 µs 64-bin analytical discrepancy Gram $\mathbf{H}_{\text{diff}}$ across tap families (`L_2` columns `0..8` bypassing `S_2..S_3`, `L_4`/`L_5` columns `8..28` plus TPT-SVF $\tan(\pi f / f_{s,\text{core}})$ warping, and exact zero on `G_di`) to regularize 28×28 readout Cholesky and supply analytical $\Delta\log_2 f_c$ pre-warp during Master 4× polish, while retaining full Master 4× basis extraction for end-of-tier nonlinear Pro/Ultra locking (< 0.06 dB).

Accumulated tier-prefix normal equations $\mathbf{G}_{1:D_T, 1:D_T} + \boldsymbol{\Lambda}_{D_T} + \lambda_{\text{diff}} \mathbf{H}_{\text{diff}}$ are solved via IEEE-754 float64 Cholesky factorization and Schur-complement prefix re-balancing so Lite, Full, Pro, and Ultra each achieve balanced analytical readout warm-starts without separate per-tier jobs.

**Matrix-Free Perceptual `GNvpro` (< 0.8 ms, <= 260 KiB, Zero Strip Passes):** To solve linear readouts directly under the non-quadratic perceptual objective $\mathcal{L}_{\text{UATT}}(\mathbf{y}_{<t} + \boldsymbol{\Psi}_{\text{free}}\boldsymbol{\alpha})$ across coherent and incoherent targets (including $\gamma_{\text{phase}}^2 \le 0.15$ ), Pass 3 runs 2 damped Generalized Gauss–Newton (`GNvpro`) steps reusing `Erb36WhiteningFilter` column FFTs $\hat{\boldsymbol{\psi}}_j$ :

$$\Big(w_{\text{phase}}(\gamma_{\text{phase}}^2)\mathbf{G}_{\text{ERB}} + \mathbf{J}_E^\top \mathbf{W}_{\text{RBA}} \mathbf{J}_E + \lambda_{\text{TR}} \mathrm{diag}(\mathbf{G}_{\text{ERB}} + \varepsilon_0 \mathbf{I})\Big)\Delta\boldsymbol{\alpha} = -\boldsymbol{\Psi}_{\text{free}}^\top \nabla_{\hat{\mathbf{y}}} \mathcal{L}_{\text{UATT}}$$

Each step executes one `MinPhaseErbletBank` forward pass on $\mathbf{y}^{(k)}$, transforms the 144 masked zone-band signals, multiplies by $G_b^*(k)$, and dots strictly over the active support bins of band $b$ to form the compact matrix-free Jacobian $\mathbf{J}_E \in \mathbb{R}^{144 \times D_{\text{free}}}$ (<= 260 KiB, avoiding dense per-band-zone matrices). Steps commit strictly on composite `UattScore` improvement.

Whenever $\gamma_{\text{phase}}^2 \le 0.15$ and $\boldsymbol{\alpha}^{(0)} = \mathbf{0}$ on Lite, `GNvpro` breaks symmetry deterministically by seeding the maximum band-correlation column $j^\star$ scaled to $\sqrt{E_{\text{tgt}} / E(\psi_{j^\star})}$ ; on Full..Ultra, nonzero lower-tier output $\mathbf{y}_{<t}$ breaks symmetry automatically.

**Curvature-Ordered Babai / `GPTQ` Cholesky Lattice Wire Rounding (< 30 µs):** At wire-snap, Pass 3 performs backward Cholesky error-feedback rounding over upper-triangular factor $\mathbf{R}$ across active unlocked columns $i = D - 1 \dots \text{unlock-from-col}$ while leaving locked lower-tier Arena 0..t-1 untouched at 0-ULP.

Binary64-to-binary32 backward Babai quantizes `w_ro_lr`, `g_di_lr`, and `t_reflections` gains, while binary64-to-binary16 backward Babai quantizes `w_ro_head[1..8]` (pinning Head 0 at 0-ULP for exact `z_head[0] = -1.0` linear mute) and AFARS `*_z_head` entries (pinning `y_knots[anchor_idx] === 0.0` at 0-ULP).

Inside `DryGuideZoneWeights`, every frame weight pairs the 1.5 ms fast squared envelope $e_{\text{fast}}[n]$ with a 25 ms slow squared envelope $e_{\text{slow}}[n]$ gated above -48 dB relative to peak squared energy with floor $e_{\text{floor}} = 1.6 \times 10^{-5} e_{\text{peak}}$ via a zero-math-library rational envelope-flux contrast re-normalized to unit mean over active frames:

$$\delta_{\text{flux}}[n] = \frac{\lvert e_{\text{fast}}[n] - e_{\text{slow}}[n] \rvert}{e_{\text{fast}}[n] + e_{\text{slow}}[n] + e_{\text{floor}}} \in [0, 1), \qquad w_{\text{frame}}[n] \propto w_{\text{zone}}[z[n]] \cdot \big(1.0 + 1.5 \delta_{\text{flux}}[n]\big)$$

This rational temporal attention boosts 5 to 25 ms attack and compressor-knee transients up to 2.5× relative to flat sustain plateaus while remaining unity on stationary multisines and suppressing boost on digital silence.

When empirical phase coherence exceeds $\gamma_{\text{phase}}^2 > 0.15$ (`m >= 256`), Pass 3 constructs a zero-phase 36-band ERB whitening response $W(f)$ normalized to preserve target energy, $\Vert y_W \Vert_2 = \Vert y \Vert_2$, over the target power spectrum $P_{t,k}$ and noise floor $P_{n,k}$, clamped by a 0.05 peak notch floor $\varepsilon_{\text{band}} = 0.05^2 P_{\max} + 10^{-18}$ and macro-region coherence mask $g_k \in \lbrace 0, 1 \rbrace$:

$$W_0(f) = \sqrt{\sum_{k=0}^{35} \frac{g_k}{\max(P_{t,k} + P_{n,k},\ \varepsilon_{\text{band}})} \lvert F_k(f) \rvert^2 + \alpha_{\text{oob,lf}}\lvert F_{<20\text{Hz}}(f) \rvert^2 + \alpha_{\text{oob,hf}}\lvert F_{>f_{\mathrm{hi}}}(f) \rvert^2}, \qquad \mathbf{G}_{\text{ERB}} = \mathbf{F}_W^\top \mathbf{F}_W, \qquad \text{rhs}_{\text{ERB}} = \mathbf{F}_W^\top \mathbf{y}_W$$

Paired real-FFT filtering projects both columns and target into $(\mathbf{F}_W, \mathbf{y}_W)$ for `uplo='U'` Block-Triangular Cholesky readout solving and pole sweeps. When `mean_gamma_phase <= 0.15` or the repeatability profile is incoherent, `GNvpro` reduces $w_{\text{phase}}(\gamma_{\text{phase}}^2)$ smoothly to zero and updates readouts strictly through the PSD perceptual band-zone Jacobian term $\mathbf{J}_E^\top \mathbf{W}_{\text{RBA}} \mathbf{J}_E$ without sample-aligned waveform overwrite or readout freezing.

When coherent, inner VarPro projection evaluates the analytical candidate on the active macro window against the current bi-level outer iterate using unweighted 8-Domain `UattScore` (never bare MSE). It commits projected readouts strictly when composite `UattScore` improves or remains within 0.10 dB while reducing readout condition number, otherwise retaining the incumbent outer iterate inside §2.2 and §2.4.

Host ERBlet KKT polish evaluates paired real-FFT 36-ERB projections (`ref[qual.uatt.erblet-frame]`), excludes Schoukens-Pintelon Law 0.C notch gaps below 5% peak basis amplitude, short-circuits immediately when `G_ERB` meets [0.20, 0.05, 0.03, 0.02] dB across Lite..Ultra, and otherwise refines spectral tilt without regressing dynamics or coherent phase lock (`ref[qual.tiers.floors-not-stopping-criteria]`).

### 2.4 Unified Progressive `t = 0..3` Multi-Stem Matryoshka Loop & Block-Triangular `STAT`

`r[train.pipeline.joint-qat-monotone-and-stat]`

Static snapshots (`P = 0`, executed as `M = 1`) and parametric captures (`P >= 1`) converge inside one unified outer progressive Matryoshka tier loop `t = 0 -> 1 -> 2 -> 3` (Lite -> Full -> Pro -> Ultra), permanently locking each Arena `t` once across all $M$ stems inside the parameter-level stop-gradient + straight-through-estimator `VM_t` graph (§2.2, `REQ-8.5`):

$$\hat{y}_t = \mathrm{VM}_t\big(u, c; \mathrm{sg}(\Theta_{<t}^{\text{wire}}), \mathrm{STE}(\Theta_t)\big), \qquad \mathbf{W}_{\text{ro},t}^{(0)} = \mathbf{0}$$

At each tier `t` in `0..=3`, the loop executes four ordered steps across the full multi-regime coreset without truncated 4,096-frame linear wipeouts:

| Tier-`t` Loop Step | Unified Multi-Stem Progressive Contract (`t = 0..=3`, `P = 0` as `M = 1`) |
| :--- | :--- |
| **1. Multi-Stem Residual & Highway Cache** | At `t = 0`, targets are wet stems `y_m`; at `t >= 1`, targets are wire-snapped residuals `r_m^(t) = y_m - y_hat_m^(t-1)` using cached frozen lower-tier trajectories `(y_hat_m^(<t), s_core_m^(<t))` across all `M` stems for 0 ULP `REQ-5.6` prefix invariance |
| **2. Multi-Stem Tier-`t` Strip Backbone** | Select up to `K_rep <= 4` highest-residual diverse stems via `1.5-Entmax` salience (anchored by `ReferencePivot`) and optimize tier-`t` strip(s) (`Strip 0`, `Strip 1` in Live 2×, `Strips 2..3` and `Strips 4..7` in Master 4×) via bi-level `GNvpro`, Poincaré `H^2`, `H_diff`, and topological candidate diversity (parallel ERB residual, serial `w_hwy` cascade, Hadamard `M_0`, and gated `v_T` feedback) |
| **3. Tier-Sliced `AFARS` Unlocking** | When `P >= 1`, unlock and solve tier-`t`'s exclusive `AFARS` physical targets (`tier_target_end[t-1]..tier_target_end[t]`) via `Subspace-LM`, deterministic canonical `(stem_index, window_idx)` nullspace ANOVA consensus (0 ULP 1-vs-4 WASM worker `"GRAS"` SHA-256 parity), sub-1 ms Block-Kronecker `z_head` VarPro (`t = 0`), and upper-strip `w_ro_head[s]` over the full multi-regime coreset |
| **4. Gauge-Optimal Wire-Snap & Lock** | Apply `SO(7)` SpinQuant incoherence rotation (`t = 0`) and curvature-ordered Babai/`GPTQ` rounding, permanently freeze `Arena t`, and emit `STAT` and `"GRAS"` capsules once from the final locked Ultra board |

Before optimizing newly added strips, cross-stem `1.5-Entmax` residual-peak attention scores all non-muted stems by their excess above the target-tier `PhaseLock` and `LTAS_max` profile with a 0.30 `ReferencePivot` anchor floor and accumulates the attended residual PSD across the top <= 4 stems.

It extracts $4 \times \lvert \text{new-strips} \rvert$ distinct ERB peaks separated by at least 0.25 octaves (4 for Full, 8 for Pro, 16 for Ultra) and assigns each new strip a disjoint interleaved peak quartet on `L_4..L_5` plus staggered pre-clip octave offsets (±0.18 per strip) and drive scales (`0.75 * 1.35^s_local`), preventing multi-strip collinearity across Pro and Ultra.

Upper-strip `w_ro_head[1..7]` projections solve via Key-Query 9×9 Woodbury `z_head`-leverage × residual cross-attention directly in Arenas 1..3 without mutating Arena 0, preserving 0-ULP lower-tier truncation (`REQ-5.6`).

Candidate rows span all enabled stationary shared-dry stems plus causal-settled V-fold sweep windows of at least 1,024 frames evaluated with full causal `STMC` trajectory history. Pinning `ReferencePivot` $w^\star$ and any muted `DefaultOrigin` first, greedy selection maximizes $(r_w + \varepsilon_r)\sqrt{\mathbf{k}_w^\top \mathbf{\Sigma}_z \mathbf{k}_w}$ with rank-1 Woodbury updates up to `MAX_MODULATED_OBSERVATIONS = 16`, guaranteeing full-rank conditioning independent of stem registry order.

Each unlocked tier initializes at exact $\mathbf{W}_{\text{ro},t}^{(0)} = \mathbf{0}$ with tier-causal `v_T -> Strip` returns (`Quad q <= t(s)`), feeding cumulative `y_strips_<=t` into post-strip T reflections and post-strip quads while canceling lower-tier binary16 wire quantization error live. Analytical 64-bin `H_diff` pre-warps `log2_fc_hz` and regularizes readouts alongside full Master 4× basis extraction for end-of-tier Pro/Ultra locking (`REQ-5.5` < 0.06 dB), and curvature-ordered Babai/`GPTQ` Cholesky rounding snaps unlocked columns while leaving Arena 0..t-1 and Head 0 linear mute exact at 0-ULP.

Because step 0 matches tier $t - 1$ at 0 ULP across every stem and `STE` wire-snapped acceptance enforces non-regressive coherence-gated `UattScore` with zero new per-domain psychoacoustic JND breaches, adjacent-tier monotonicity `Ultra <= Pro <= Full <= Lite` and 0 ULP lower-tier truncation invariance (`REQ-5.6`) hold structurally by construction without prefix override blocks.

Periodic inner refreshes and tier completion contract wire-snapped Reference Pivot $w^\star$ features across 30, 58, 114, and 226 active columns (`28 * strips + 2` `G_di` <= 256) to emit the exact unwhitened Block-Triangular `uplo='U'` `STAT` sufficient-statistic payload (< 0.2 ms Path 1 readout updates) and `DNAM-GRAM-INPUT-V3` digest (`REQ-5.3`, `ref[container.proj.stat-uplo-u]`).

### 2.5 Stage 3 — Helmert Joint Functional-ANOVA `AFARS` Assembly, Packed `GRAS` & `PAFA`

`r[train.pipeline.control-projection-fit]`

For parametric captures where $P \ge 1$ , Stage 3 assembles the fixed 11,968 B Arena 0 AFARS control table in under 2 ms directly from Stage 2's arbitrary scattered stationary and merged V-fold window records $(\mathbf{s}_w, \mathbf{u}_w, \hat{\boldsymbol{\vartheta}}^{(w)}, \mathbf{B}_w, \mathbf{d}_w)$ using Helmert sum-to-zero Joint Sparse Functional-ANOVA normal equations in host binary64 `uplo = 'U'` Cholesky without running a multi-stem audio-BPTT outer loop (`REQ-4.3`):

| `AFARS` Assembly Level | Closed-Form Helmert-Gauge Joint Functional-ANOVA Operation (< 2 ms) |
| :--- | :--- |
| **Joint Helmert Sum-to-Zero Base & Switches** | Solves global intercept, up to 9 inclusion-exclusion `sw_rows` (`popcount == 1` marginals + `popcount >= 2` interaction/safety residuals), and `sw_z_head_fp16` jointly in orthonormal Helmert sum-to-zero gauge alongside main-effect spline knots over all scattered rows |
| **De Boor Möbius `Padé-[1/1]` 1D Splines & `cond_sw`** | Fits up to 20 offline De Boor curvature-equidistributed cubic B-splines analytically converted to wire Hermite `(y_knots, s_knots)` (`y_knots[anchor_idx] === 0.0` + Fritsch–Carlson) plus BIC-screened `cond_sw` curves under pullback metric with 2-sweep coupled rank-4 `B_w` Block-Gauss-Seidel polish |
| **Hardware-Warped 2D/3D Cliques** | Allocates up to 4 vanishing-boundary cliques (`cliques`, `clique_terms`, `clique_z_head_fp16`) via BIC residual screening inheriting per-axis `pade_w` into `pade_w_{neg,pos}` (`[0.125, 8.0]`), leaving 1D trajectories unchanged at 0 ULP |
| **Factored < 1 ms Block-Kronecker `z_head`, Origin Shift & `"GRAS"`** | Sorts `target_ids[0..128]` by `owner_tier` (`tier_target_end[4]`), shifts origin to `(s₀, u₀)` via `z_head[0]` mute + `DynGateCh` absorption, runs post-assembly 8×8 block-Kronecker `z_head` audio polish (`curve_idx < 16`, PCG + binary16 Babai), writes `z_head` + `diag(A_w)` back prior to `W_s × 7,104 B` `"GRAS"` serialization, and certifies < 1.5 µs Bernstein BIBO |

To represent true negative-infinity dBFS muted defaults at $(s_0, \mathbf{u}_0)$ without multiplicative `0 * 2^delta == 0` mute traps or upper-strip pivot leakage, origin shift embeds the active board readout `w_ro_board[s]` inside `w_ro_head[s][0]` so linear `z_head[0]` cancels `base_w_ro_lr[s]` at mute (`z_hat_0[0] = -1`) and wakes linearly as controls increase while preserving continuous SO(8) buyer-gauge closure.

Static `DynGateCh` offsets at $(s_0, \mathbf{u}_0)$ absorb directly into `dyn_gate_base_fp16[12]` so gated modulators stay identically zero at idle.

**Factored < 1 ms Block-Kronecker `z_head` Audio Polish & Zero-WAV `"GRAS"` Writeback:** After `theta` and `origin_shift` lock, Stage 3 exploits the exact joint audio linearity in the global `z_head` table $\mathbf{C}_z \in \mathbb{R}^{8 \times M_\beta}$ across all stationary stems and continuous time-varying `MODE_A_SWEEP` waveforms:

$$\hat{\mathbf{y}}_w(t) = \mathbf{y}_{\text{base}, w}(t) + \sum_{k=0}^{7} \sum_{m=1}^{M_{\beta}} C_{z, k, m} \boldsymbol{\xi}_{w, k}(t) \beta_{\text{AFARS}, m}\big(\mathbf{s}_w(t), \mathbf{u}_w(t)\big)$$

Masked strictly to `curve_idx < 16` (`AFARS_CURVE1D_Z_HEAD_COUNT = 16`), the polish solves non-anchor value knots $k \ne \text{anchor-idx}$ (locking $y_{p,\text{anchor}} \equiv 0.0$ at 0-ULP and applying the -12 dB radial gate to Head 0) by accumulating 8×8 per-block (3 kHz / 64-sample sweep block) audio Grams $\mathbf{A}_b$ (< 180 KiB) followed by 3 to 5 Block-Diagonal Cholesky-PCG sweeps (< 0.6 ms, never materializing a dense 680×680 matrix).

It derives `s_knots` via Fritsch–Carlson limiting and applies the sub-0.15 ms `SO(7)` SpinQuant Cayley-Hadamard incoherence rotation $\mathbf{Q}^\star \in \mathrm{SO}(7)$ strictly across Heads 1..7, pinning Head 0 at 1.0 (0 ULP) to preserve the -12 dB radial mute gate and Tardos linear-mute extraction.

Rotating both `z_head[1..8]` (across `sw_rows`, `curves_1d`, `cliques`, and `dyn_terms`) and `W_ro_head[1..8]` equalizes per-head dynamic range for +2.5–5.0 dB readout SNR ahead of binary16 backward Babai rounding (`y_knots[anchor_idx] === 0.0` at 0 ULP) while remaining composable with SO(8) buyer watermarking (`REQ-8.5`).

Acceptance gates on composite `UattScore` plus under-1.5 µs Bernstein BIBO, writing evaluated `SO(7)`-rotated wire `z_head` and diagonal precision `diag(A_w)` back into per-setting records **before** `"GRAS"` capsule serialization so sub-2 ms zero-WAV Studio edits preserve the de-blurred continuous-sweep table at +0 B wire delta.

In parallel, Stage 3 updates active probe recommendations via < 1.5 ms `PAFA` (`uatt_jnd`) directly over packed 7,104 B `"GRAS"` capsules across all unaliased targets $D \le 128$ plus `z_head[0..8]` (`ref[train.audit.report.prescription]`), prioritizing mutually orthogonal unmeasured or aliased probes above 0.15 `uatt_jnd` without redundant grids.

Stage 3 propagates actual stereo capture status (`is_stereo = !mono_out`, never hardcoded mono), Pass 1's shared `RepeatabilityBaseline`, and dry `DryGuide`, fitting Quad-LFO inertia (`tau_up`, `tau_dn` in `LOG_INERTIA_ALPHA_3K_LUT`) and `HostTempoPhaseLock` ([ADR-0030](../../adr/0030-sona-v5-seven-atom-interleaved-architecture.md)).

Across captured stems `s`, Stage 2 and Stage 3 weight all 8 UATT domains strictly from audio-only `UATT(y_s, y_pivot)` divergence relative to active Reference Pivot $w^\star$ (`REQ-1.6`, `REQ-1.9`, zero control-name heuristics):

$$\rho_{s,d} = \frac{\Delta u_{s,d}}{\tau_{\mathrm{Ultra},d}}, \qquad w_{s,d} = \frac{\pi_{d,\mathrm{base}} + \kappa_{\mathrm{div}} \mathrm{clamp}(\rho_{s,d}, 0.0, 8.0)}{\tau_{\mathrm{Ultra},d}^2 Z_s}, \qquad \pi_{d,\mathrm{base}} = 0.02, \quad \kappa_{\mathrm{div}} = 0.35$$

For continuous dynamic sweeps (`MODE_A_SWEEP`, `bit 1<<2` in `STMC`, `ref[container.proj.stmc-capsule]`), Stage 2 executes warm-state causal prefix rollouts across consecutive sweep windows without resetting VM state (scoring each window with a raised-cosine settle mask over its final 65% to preserve 105..1,500 ms sag/optical and 350 ms+ echo memory).

Rotary inertia (`Chain-07`) tracks instantaneous sideband frequency $\hat{f}_{\text{LFO}}(t)$ via Hilbert demodulation to regress $(\tau_{\text{up}}, \tau_{\text{dn}})$; BBD Doppler (`Chain-08`, `Chain-12`) tracks delay trajectory $\hat{\tau}(t_w)$ via sliding GCC-PHAT peaks mapped into `delay_oct(u)` with 2–3 slewed 3 kHz trajectory steps; and `WE` sustain-hold (`Chain-08`) detects input-output coherence drop where $\gamma_{uy}^2 \to 0$ with sustained output energy to identify `freeze_mix` cleanly.

Across all per-setting and trajectory solves, optimization uses coherence-gated 8-domain UATT adjoints with `w_mse = 0.0` (`MseOnly` and nonzero `w_mse` are forbidden), disabling Domain 7 waveform phase lock automatically whenever empirical repeatability falls below the coherence ramp without time-domain Wiener waveform re-blending.

### 2.6 Pass 5 — Deterministic Host Parity Pass, Certification & Container Emission

`r[train.pipeline.host-parity-and-export]`

Before emission, Pass 5 runs a ~25 ms deterministic host CPU pass using the reference CPU engine and 3-limb compensated binary64 summation over the certification timeline (`REQ-4.2`), locking 0-ULP parity between GPU-accelerated and CPU-only solves while verifying the Block-Triangular `uplo='U'` `STAT` payload and packed multi-record `W_s × 7,104 B` `"GRAS"` pullback capsules (`§2.5`).

Because §2.4 composes all four tiers progressively inside the parameter-level `sg` + `STE` `VM_t` graph from `W_ro,t^(0) = 0`, Pass 5 runs a single-pass bounded zero-fallback fail-safe (testing exact `alpha = 0.0` copy of `t - 1` only if deterministic parity detects an out-of-tolerance adjacent-tier regression, leaving lower tiers untouched).

Pass 5 verifies intrinsic stability: $\Vert \mathbf{A}_{\text{tpt}} \Vert_2 \le 1$, contractive 4×4 `M_0..M_4`, ParaLRU $J_i \in (0, r_{\max}]$, causal `Op-T` $\tau \ge 4.0$ on tier-causal `v_T -> Strip` returns (with $\tau_{\min} = 5.0$ self-feedback and $\tau \ge 1.0$ 1× T reflections), $\Vert \mathbf{M}_{\mathrm{fb}} \Vert_2 \le 1$, $g_{\mathrm{loop}} \in [-0.9990, +0.9990]$, under-1.5 µs Bernstein convex-box AFARS BIBO, and `scat_psi` in $[-\pi, +\pi]$.

Pass 5 further verifies `Q` `zoh_hold_depth` inside `[0.0, 0.9999]` (`kappa_h` inside `[0.0, 1.0]`) and zero-DC `[STAB-ZERO-DC]` $b_{\text{head}} = 0.0$.

It calibrates <= 0.05 LU inter-tier `tier_gain_trim_lin` (`REQ-5.4`) and applies optional 4,720-coordinate live-carrier Tardos watermarking on binary32 `W_ro` / 1× T reflections and binary16 `W_ro_head` / AFARS dense `z_head` (at least 2 binary16 ULPs, `anchor_knot_idx` masked).

Watermarking pairs with 0-ULP sign-odd single-lane and intra-tier strip-swap gauges plus continuous SO(4)/SO(8) buyer gauges on `z_head` and `W_ro_head` (<= -110 dB null, `ref[sec.watermark.reciprocal-gauge]`).

Finally, Pass 5 runs the Five-Tier Qualification Pyramid (T0..T4, §4.4), evaluates 8-Domain UATT perceptual metrics and non-blocking `FidelityAdvisoryReport` (`ref[qual.advisory.non-blocking]`) using the identical dry-input `DryGuide` and Pass 1 `RepeatabilityBaseline`, and compiles the pure-binary Layer-0 `.dnam-bin` image (zero-CEXT 64 B-aligned prefix "DNBN", "DBRM", `shared_controls`, "TSYN" followed by unified Arena 0 AFARS and strictly additive Arena 1..3 strip deltas).

Pass 5 embeds `dbin_prefix` at `[dbin_offset..tier_start)` ahead of `[tier_start..retained_tier_end]` inside 64 B-aligned v5.0 `.dnam` containers (version 5.0, zero CEXT length/offset, Region 4 == 0 B) and stores the resulting `.dnam` container inside the `WGHT` chunk of `.dnam-proj` (`ref[container.dnam.vm-binary]`).

### 2.7 Deterministic Offline Attention Pooling, Physics Seeders & Residual Weighting

`r[train.pipeline.offline-attention]`

To maximize model quality inside locked v5.0 runtime shapes (`REQ-1.9`, `REQ-5.3`, [ADR-0030](../../adr/0030-sona-v5-seven-atom-interleaved-architecture.md)), the offline identification solver integrates eight deterministic cross-stem, perceptual-dual, homotopy, and temporal attention mechanisms alongside its offline physics seeders. Every mechanism executes strictly inside the offline trainer, incurs zero external pretraining (`REQ-1.9`), and adds zero bytes, branches, or cycles to exported `.dnam`/`.dnam-bin` runtime containers (runtime 48 kHz and 3 kHz neural attention and mid-`L-BFGS` weight mutation are strictly forbidden):

| Offline Attention / Seeding Module | Offline Trainer Execution Point | Exact Role & Clean-Room Guarantee |
| :--- | :--- | :--- |
| **1. Per-Bin `1.5-Entmax` + Principal-Phasor BLA** | Stage 1 (§2.1) SIMO BLA pooling | Coherence-gated gain-invariant `1.5-Entmax` (`tau = 0.5`) over ERB magnitude + curvature paired with hemisphere-aligned principal phasors (zero 180° cancellation, exact `S = 1` identity) |
| **2. Salience-Gated `1.5-Entmax` LFO & Delay Wake** | Stage 1 (§2.1) modulator & `Op-T` wake | Octave-space `1.5-Entmax` (`tau = 0.15`) LFO rate/inertia pooling plus ±5% (0.07 oct) multi-cluster `1.5-Entmax` delay clustering across top 1..4 `Op-T` taps |
| **3. Subspace-Novelty `1.5-Entmax` `PiSSA-DoRA` Heads** | Stage 1 (§2.1) Strip 0 `w_ro_head[0..8]` | `G_0`-whitened (`kappa(L_G) <= 10`) Head 0 along `w_base` (-12 dB radial gate) + sequential subspace-novelty `1.5-Entmax` (`tau = 0.25`) Heads 1..7 over stationary + outer V-fold windows |
| **4. Cross-Stem `1.5-Entmax` Upper-Strip Pole Split** | §2.4 Full / Pro / Ultra strip init | Scores residual excess with 0.30 `ReferencePivot` floor and partitions `4 * \|new_strips\|` distinct ERB peaks (>= 0.25 oct) disjointly across Pro/Ultra strips to prevent collinearity |
| **5. Key-Query 9×9 Woodbury `z_head` Cross-Attention** | §2.4 Strips 1..7 `w_ro_head[1..7]` | Greedy salience × unexplained `z_head` leverage (<= 16 stationary + causal V-fold windows, `O(d_z^2)` Woodbury downdate) invariant to stem registry order with 0-ULP Arena 0 lock |
| **6. Outer-Boundary Primal-Dual `AdaptiveDualWeights`** | §2.2 12-step macro epochs & `iter = 0` `Subspace-LM` | Capped-simplex `[0.015, 0.45]` entropic mirror ascent stepped strictly at `L-BFGS` reset / macro-epoch / `iter = 0` boundaries (zero mid-secant weight mutation) |
| **7. Anisotropic `1.5-Entmax` Homotopy Warm-Starts** | Stage 2 (§2.2) MST warm-start prediction | Audio-derived `w_c = 0.25 + \|slots_c\|/16` metric (2.25 switch scale) sparse `1.5-Entmax` (`tau = 0.50`) multi-parent attention + inclusion-exclusion switch addition |
| **8. Rational Envelope-Flux Temporal Attention** | §2.3 `DryGuideZoneWeights` | Zero-math-library 1.5 ms / 25 ms rational flux contrast (-48 dB silence gate, up to 2.5× transient boost, unit-mean re-normalized, 1.0× on stationary multisines) |
| **Residual-Band Weighting (`RBA`)** | §2.2 Bi-Level Outer Loop (`P == 0` & `P >= 1`) | Noise-floored 2D weighting over 36 ERB bands × 4 time regimes (`N_floor` noise-gated) directing capacity toward residual-heavy cells without chasing converter noise |
| **Two-Stage Delay Dictionary & `SSM-LFO`** | Pass 1 `Op-T` & Quad-LFO init | 524,288-pt FFT GCC-PHAT over 1..240,000 samples (subtracting active `D_os`, `tau >= 4` on `v_T -> Strip`) plus 4-pole 25 Hz anti-aliased LFO seeder (<= 16 Hz, ±64 Hz shimmer) |
| **Macro `EnvOT` & `TF-Sinkhorn`** | §2.2 Multi-Scale Macro Windows (>= 32,768 fr) | Multi-scale Envelope Optimal Transport and 64×32 TF-Sinkhorn alignment locking slow reverbs, echoes, B+ sag, and optical release curves |
| **Peak-Seeded `R-VF`, Jennrich `24^3` `PARAFAC`, Allpass & `SFW`** | Stage 1 (§2.1) pre/post & reflection init | Prominence-peak `R-VF` (free `d_0`), < 1.5 ms Jennrich `24×24×24` 3rd-order GFRF `CP/PARAFAC` + 1/f Faraday iron factorization (`R <= 4`), < 0.8 ms Cubic-IM allpass tomography (`M_ap <= 4`), and < 0.8 ms off-the-grid `SFW` reflections |
| **`PSS`, `Hysteretic/Asymmetric-VarPro`, LTV Ridge & Geodesics** | §2.2 step-0 wakeup & periodic/sweep routing | < 0.05 ms `PSS` fixed-point jump + IFT wrap-around BPTT (guarded to periodic R1), 5×5 `Hysteretic-VarPro` -> 6×6 asymmetric `Dynamic-VarPro`, < 0.3 ms LTV centroid ridge, < 20 µs 1-D Wasserstein CDF pole geodesics, and `S_3` Wiener homotopy |
| **Matrix-Free `GNvpro`, Poincaré `H^2`, `H_diff`, `SO(7)` & Babai** | §2.2–§2.5 inner readout & wire-snap | Macro-block-frozen equivariant ridge, < 0.8 ms `144 × D_free` `GNvpro`, `LogBox` `k` + Poincaré `H_0` + Kaufman `TR-LM`, 64-bin `H_diff`, < 0.15 ms `SO(7)` SpinQuant gauge (`Heads 1..7`), and curvature-ordered Babai/`GPTQ` wire rounding |
| **Chirp-Z LFO, 1-D `Spectral-OT` & Nullspace ANOVA** | §2.1–§2.2 oscillatory & multi-knob solves | ±0.002 Hz Hann Jacobsen/Chirp-Z LFO, `Spectral-OT` pooled `{T_mod, P, Q}` refinement (`mod_detected \|\| zoh_detected`), and `(I - U_r U_r^T)` nullspace-projected ANOVA consensus warm-starts |
| **De Boor / Warped Cliques & Kronecker `z_head` Polish** | Stage 3 (§2.5, §4.2) `AFARS` & `"GRAS"` | De Boor -> wire Hermite splines, `pade_w`-warped 2D/3D cliques, 2-sweep rank-4 `B_w` polish, and < 1 ms 8×8 block-Kronecker `z_head` PCG polish (`curve_idx < 16`) with pre-`"GRAS"` writeback |
| **Sub-1.5 ms `PAFA` (`uatt_jnd`) Selector** | Stage 3 (§2.5) active probe recommender | Consumes packed 7,104 B `"GRAS"` capsules across all `D <= 128` targets + `z_head[0..8]` with DuMouchel–Jones alias decomposition and sequential Schur downdating to pick orthogonal probes above 0.15 `uatt_jnd` |

---

## 3. Wide-Significand Gram Contraction & Cross-Platform Accuracy

### 3.1 Host IEEE-754 `float64` & Wide-Significand Contraction Contract

#### IEEE-754 `float64` & Deterministic Contraction Contract

`r[train.gram.accuracy-contract]`

Every `uplo = 'U'` Gram matrix $\mathbf{G} = \sum_{n=0}^{N-1} w_n \boldsymbol{\phi}[n]\boldsymbol{\phi}[n]^\top$ and target cross-correlation $\mathbf{C} = \sum_{n=0}^{N-1} w_n \boldsymbol{\phi}[n]\mathbf{y}[n]^\top$ solved on the host satisfies entrywise error bound $\lvert \hat{g}_{ij} - g_{ij} \rvert \le \gamma_N \sum_{n=0}^{N-1} w_n \lvert \phi_i[n] \phi_j[n] \rvert$ in IEEE-754 `float64`.

Execution uses fixed-order deterministic `[4 × 4]` and `[8 × 4]` register-tiled 256-frame micro-batch reduction (`MICRO_BATCH_FRAMES = 256`, `0..n_pairs`) across ARM64, x86_64, and 128-bit portable SIMD targets (REQ-4.2). Input provenance binds via input-gram fingerprinting, computing SHA-256 over the little-endian byte transcript below where `canon(x)` maps -0.0 to +0.0:

```text
"DNAM-GRAM-INPUT-V3\0"
|| u32le(feature_dim)
|| [u8(2), u8(2)]  (feature_type = 2 for f64, weight_type = 2 for f64)
|| for frame_idx in 0..N:
     (u8(1) || u64le(frame_idx) || f64le(canon(weight)) || f64le(canon(row[0..feature_dim])))
|| u8(0)
|| u64le(N)
```

#### Compensated / Wide-Significand 3-Limb Accumulation

`r[train.gram.wide192]`

For high-dynamic-range stems spanning > 53 bits of exponent cancellation (such as `[1, 2^-30, -1]`), the 3-limb compensated accumulator ([ADR-0022](../../adr/0022-sona-state-space-operator-and-webgpu-architecture.md)) maintains 3 × `f64` (~159-bit significand) non-overlapping Priest/Dekker expansion limbs.

It splits mantissas using `DEKKER_SPLIT_F64 = 134_217_729.0` (with zero hardware FMA dependence) across `[DEKKER_SAFE_MIN = 2^-450 = 0x23D0_0000_0000_0000, DEKKER_SAFE_MAX = 2^+450 = 0x5C10_0000_0000_0000]`, falling back to exponent-normalizing `ldexp` outside that range. Final collapse applies Boldo–Melquiond round-to-odd on `limbs[1] + limbs[2]` and canonicalizes zero to +0.0 for bit-identical ARM64, x86_64, and 128-bit portable SIMD parity.

### 3.2 Portable 32-Bit WebGPU Scans, Ozaki Accumulator & 2-D Memory Planner

`r[train.pipeline.webgpu-scans-and-ozaki]`

```mermaid
flowchart LR
    Kernels["Single-Source 32-Bit DSP Operators<br/>AOT SPIR-V-to-Shader, Ozaki (2^8,2^16,2^24), D_0 Sensing,<br/>[1,2,4,8] Seven-Atom Strips ([L->M->D->S]x4+[L_4->M_4->L_5]), AlgADAA1"] --> Shaders["7-Kernel 32-Bit GPU Compute Suite (<= 4,096 B SRAM)<br/>strip_lm_fwd_256, strip_lm_adj_256, strip_ds_fwd_256,<br/>strip_ds_adj_256, readout_downsample_256, ozaki_gram_rhs_i32, inner_opt_step"]
    Shaders --> Probe["< 1 ms Startup GPU Probes<br/>(i32 Ozaki Dot, Binary32 Ceil, >= 16 KiB Adapter Limit)"]
    Probe -->|"Pass"| GPU["Persistent GpuTrainArena Execution<br/>Single-Encoder 262,144-Subsample 4,096 B L+M / <= 3,136 B Quasi-ELK D+S + Ozaki"]
    Probe -->|"No Adapter / Fail"| CPU["Deterministic Multi-Core / Async WASM Worker Pool<br/>(4-Lane Binary64 SIMD + NEON/SVE2/SME/AVX2/128-bit SIMD, Mono 4-Lane Fast Path)"]
    GPU -->|"<= 1.2 MiB Readback"| Host["Host f64 Block-Triangular uplo='U' Solver ([30, 58, 114, 226] <= 256 STAT)"]
    CPU --> Host
```

**Single-Source 32-Bit Kernels & < 1 ms Startup Probes (REQ-4.1, REQ-4.2):** Both the real-time audio engine and the 32-bit GPU/CPU training solver share identical single-source fixed-precision arithmetic primitives across all SONA v5.0 operators, compiled to portable compute shaders via ahead-of-time SPIR-V-to-shader compilation. Seven 32-bit GPU compute kernels execute across desktop and browser compute backends inside a persistent `GpuTrainArena` buffer pool without per-step host readbacks or single-encoder staging churn.

Before dispatching workgroups, GPU backends run < 1 ms startup probes verifying exact `i32` Ozaki dot products (`sum == exact`), binary32 power-of-two ceiling bit-masking (`((bits + 0x007FFFFF) & 0x7F800000)`), and adapter limits—requiring `maxComputeWorkgroupStorageSize` >= 16,384 B (all seven kernels stay at or below 4,096 B SRAM, 3.75× below the 15,360 B `REQ-4.2` ceiling), `maxStorageBuffersPerShaderStage` >= 8, 128 MiB storage binding size, and optional hardware subgroup support with automatic subgroup-free fallback. On probe failure, execution falls back transparently to the deterministic multi-core / async WASM Worker Pool.

**Homogeneous Strip-Highway Workgroup-SRAM Scans & `[30, 58, 114, 226]` Block-Triangular `STAT` (REQ-4.3):** Inside 16,384 B adapters, SONA v5.0 dispatches active strips `0..num_strips` (1, 2, 4, or 8 strips across Lite, Full, Pro, and Ultra) directly over 256-frame tiles without inter-quad scatter kernels.

Each strip emits 28 orthogonal pre-downsample readout features (8 binomially delay-matched L_2 LP/BP taps + 8 zero-delay L_4 LP/BP taps + 12 zero-delay L_5 LP/BP/HP taps) plus 2 `G_di` direct-dry columns, forming the nested `[30, 58, 114, 226]` Block-Triangular `uplo = 'U'` STAT layout (all <= 256):

| SONA v5.0 Tier | Cumulative Strips (`[L -> M -> D -> S] × 4 + [L_4 -> M_4 -> L_5]`) | Strip Readout Columns (`28 × strips`) | `G_di` Dry Columns | Block-Triangular `uplo = 'U'` `STAT` Columns (`<= 256`) | Ozaki Split-64 Upper-Tri + 2Ch RHS Pairs |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Lite (Arena 0) | 1 strip (8 stereo / 4 mono lanes, 24 biquads/ch) | 28 | 2 | 30 | 465 + 60 = 525 (8,400 B) |
| Full (Arena 0..1) | 2 strips (16 stereo / 8 mono lanes, 48 biquads/ch) | 56 | 2 | 58 | 1,711 + 116 = 1,827 (29,232 B) |
| Pro (Arena 0..2) | 4 strips (32 stereo / 16 mono lanes, 96 biquads/ch) | 112 | 2 | 114 | 6,555 + 228 = 6,783 (108,528 B) |
| Ultra (Arena 0..3) | 8 strips (64 stereo / 32 mono lanes, 192 biquads/ch) | 224 | 2 | 226 | 25,651 + 452 = 26,103 (417,648 B <= 1.2 MiB) |

Persistent `(num_strips, num_tiles, num_stems)` workgroups execute a single-encoder 3-pass 2-level 256 × 1,024 = 262,144-subsample hierarchical scan (tile summaries -> single-workgroup spine scan -> tile propagation, zero CPU inter-tile sync barriers) inside <= 8 storage bindings.

Each strip steps sequentially through six L + M stages (`strip_lm_fwd_256`, 4,096 B SRAM, `LM_PARAMS_VEC4_STRIDE = 20`) interleaved with four D + S cells (`strip_ds_fwd_256`, <= 3,136 B SRAM, `DS_PARAMS_VEC4_STRIDE = 20`, `DS_CKPT_VEC4_STRIDE = 12`), followed by fused `readout_downsample_256` (2,560 B SRAM, `READOUT_PARAMS_VEC4_STRIDE = 16`):

| Strip Kernel Family & Stride | Packed Vector Parameters (Binary32 `f32[4]`) | Stage Scope & Workgroup SRAM (`<= 4,096 B`, `<= 8` Bindings) |
| :--- | :--- | :--- |
| `strip_lm` (`20 × f32[4]` = 320 B) | `g_base`, `k_base`, `w_g`, `w_p`, `w_k`, `c_lp`, `c_bp`, `c_u`, `M_col0..3` (`‖M_c‖₂ <= 1`), `ms_couple`, `w_in_mid/side`, `w_hwy_mid/side`, `w_vt_mid/side` | `stage_mode = 0` (`L_0` 3-source M/S highway ingress), `1` (`L_1..L_4` + `M_0..M_4`), `2` (`L_5` terminal 12-tap modal readout); 3-pass 262,144-subsample hierarchical Blelloch scan in 4,096 B SRAM |
| `strip_ds` (`20 × f32[4]` = 320 B) | `alpha_rel`, `delta_alpha`, `beta_signed`, `beta_rect`, `stereo_link`, `vca_theta_lin`, `vca_c_knee`, `vca_l_scale`, `vca_slope`, `vca_b_makeup`, `w_p`, `b_dyn`, `s_drive`, `s_g_even`, `s_wf_mix`, `s_lin_mix`, `hyst_rho`, `hyst_eta`, `alpha_demag` | Sequential 2-step `Quasi-ELK` (`(J_m, b_m)` diagonal trust-region Kalman affine scans) over asymmetric `ParaLRU` `e[m]` then demagnetized `Play-ADAA1` `p[m]` + `UnifiedLogKneeVca` + `AlgADAA1(4096, NR3)` + `C^2` wavefolder; <= 3,136 B SRAM (`DS_CKPT_VEC4_STRIDE = 12`) |
| `readout_downsample` (`16 × f32[4]` = 256 B) | `w_ro_L[0..28]` (7 vecs), `w_ro_R[0..28]` (7 vecs), `g_strip` + `G_di` metadata | Mode 0 assembles `[30, 58, 114, 226]` `Phi` columns; Mode 1 contracts `W_ro * Phi`, exports `s_core`, and runs `DECIM47_LIVE` / `DECIM63_MASTER`; Mode 2 pulls adjoints back; 2,560 B SRAM |

When audio-rate modulation weights `(w_g, w_k, w_p)` vanish on a strip stage (`L_0` or unmodulated upper stages), `strip_lm_fwd_256` runs constant-`M` register-squaring stereo scans (`M^(2^k)` in 4 registers across L and R simultaneously inside 4,096 B SRAM), whereas modulated `L_1..L_5` stages execute 2-way-contracted 256-frame `2×2` LTV associative scans inside the same 4,096 B scratch buffer.

In `strip_ds_fwd_256`, 256 threads stage `y_M` and optional P carrier inputs, evaluate sequential 2-step `Quasi-ELK` parallel scans for asymmetric ParaLRU `e[m]` and demagnetized `Play-ADAA1` `p[m]` inside <= 3,136 B <= 4,096 B SRAM, and evaluate pointwise `UnifiedLogKneeVca`, clamped `AlgADAA1(4096, NR3)`, and C² wavefolder outputs. On CPU/WASM fallback paths, strip evaluation vectorizes across 4-lane binary64 SIMD vectors (~3× speedup).

To obey the 128 MiB per-binding limit and `REQ-4.3` desktop worker budgets (<= 1.5 GiB inside the 1–2 GiB WebGPU desktop ceiling, <= 512 MiB WASM CPU fallback), the single-encoder 3-pass hierarchical scanner spans full 262,144-subsample stems without per-tile CPU sync stalls while caching frozen lower-tier `(y_strips_<t, s_core_<t)` trajectories across `t = 0 -> 1 -> 2 -> 3`.

Backward `strip_lm_adj_256` (4,096 B SRAM) and `strip_ds_adj_256` (<= 3,136 B SRAM) launch `(num_strips, num_tiles, num_stems)` workgroups in `pass_mode` 0, 1, and 2 inside the same fused command encoder, using binary-tree `pass0` tile reductions, Gauss–Legendre / Möbius `AlgADAA1` and `Play-ADAA1` seam pullbacks, and 8-step Hillis-Steele reverse suffix scans across every `[L -> M -> D -> S] × 4 + [L_4 -> M_4 -> L_5]` strip with zero floating-point atomics:

| Adjoint Pass / Boundary Header | Element & Execution Contract (`<= 4,096 B` SRAM, Zero Truncation) |
| :--- | :--- |
| Wave Boundary Header (`in_exit` / `out_entry`) | Leading `num_stems * num_strips * 8` (`strip_lm`, 128 B) or `* 12` (`strip_ds`, 192 B) vectors of `@binding(8)` (`tile_adj_boundaries`) carry exact tile-seam TPT, ballistic `D`, and `AlgADAA1` boundary adjoints between streamed 16,384-frame chunks |
| `pass_mode = 0` | Recomputes per-lane trajectories from `tile_checkpoints` and writes per-tile reverse-scan summaries (`16 × f32[4]` in `strip_lm`, `10 × f32[4]` in `strip_ds`) into `@binding(8)` |
| `pass_mode = 1` (< 0.05 ms) | Resolves cross-tile reverse suffix scans over per-tile summaries in `@binding(8)` and exports `out_entry` chunk boundaries |
| `pass_mode = 2` | Consumes resolved tile boundaries from `@binding(8)` and runs 256-thread Hillis-Steele reverse suffix scans + 4-way workgroup reductions into `@binding(7)` (`param_grads`, zero `f32` atomics) |

**Fast-Math-Immune 32-Bit Ozaki Accumulator & Split-64 Cross-Chunk Reduction (REQ-4.2, REQ-4.3):** Exact integer-sliced Ozaki accumulation uses dynamic power-of-two block scaling, returning `(1.0, 1.0)` on non-positive chunk `max_abs`. Otherwise it sets `ceil_bits = (bits + 0x007F_FFFF) & 0x7F80_0000` and exponent `e = clamp(ceil_bits >> 23, 1, 253)` to construct `scale` (`e << 23`) and `inv_scale` (`(254 - e) << 23`).

For magnitudes <= 2^126, 3-slice mantissa decomposition normalizes `v = clamp(clamp(val, -2^126, 2^126) * inv_scale, -1, 1)` and extracts signed slices (`s0` in `[-256, 256]`, `s1`, `s2` in `[-128, 128]`) via 1.5 * 2^23 biased RNE residuals $s_0 = \mathrm{RNE}(2^8 v)$, $s_1 = \mathrm{RNE}(2^{16}(v - 2^{-8} s_0))$, and $s_2 = \mathrm{RNE}(2^{24}(v - 2^{-8} s_0 - 2^{-16} s_1))$, summing 5 diagonals in chunks of up to 1,024 frames (`|d2| <= 83,886,080`, immune to FMA contraction).

To lift the 1D 65,535-pair limit and avoid summing multi-chunk 29-bit buckets inside overflowing 32-bit integers, `ozaki_gram_rhs_i32` indexes 2D pairs `pair_idx = wg_id.y * pair_tile_rows + wg_id.x` (tile row width 256, decoded via division-free binary search over upper-triangle and RHS pairs) across two passes: `reduce_pass` = 0 emits chunk buckets, and `reduce_pass` = 1 emits split-64 carry pairs (`hi64_lo`, `hi64_hi`, `lo64_lo`, `lo64_hi` in 16 B/pair).

Here $\mathrm{hi64} = \sum_c (2^{16} d_{0,c} + 2^8 d_{1,c} + d_{2,c})$ and $\mathrm{lo64} = \sum_c (2^8 d_{3,c} + d_{4,c})$ stay bounded inside signed 64-bit integers (`< 2^50` and `< 2^41` at 240,000 frames). Host reconstruction evaluates `(f64(hi64) * 2^-32 + f64(lo64) * 2^-48) * f64(scale_x) * f64(scale_y)` (0-ULP equivalent to exact 5-diagonal summation), capping Ultra host readbacks below 1.2 MiB.

**Canonical 32-Bit GPU Compute Kernel ABI:** All seven compute kernels execute over 256-thread workgroups (`(256, 1, 1)`), 32-bit storage buffers, and 16 B-aligned packed 32-byte uniform blocks in `Slot 0` (zero 64-bit shader types, <= 4,096 B workgroup shared memory per kernel <= 15,360 B `REQ-4.2` ceiling).

In `inner_opt_step`, one strided `(1, num_candidates, 1)` workgroup per candidate iterates across all parameters in <= 2,560 B SRAM with diagonal preconditioner `diag_p` scaling (`L-SSBroyden`) and zero cross-workgroup sync, operating on unconstrained `u` and gradients `dL/du` (stride `num_params` across Slots 1 and 2):

| Optimizer `Slot` / Field | Layout & Clean-Room Equation Definition |
| :--- | :--- |
| Uniform `mode_flags` | Bit 0 selects AdamW (0) or diagonal `L-SSBroyden` (1); bit 1 enables `ste_fp16`; bit 2 runs `line_search_trial`; bit 3 resets state; bit 4 enables `diag_precond` (`Slot 6`) |
| `Slot 3` (`param_bounds_and_ste_mask`) | `f32[4]` per param: `(lo, hi, scale_s, packed_meta)` (`scale_s` = `AsinhBox` scale or 1.0; bits 0..4 encode `transform_id` 0..5 for `Free`, `Box`, `LogBox`, `ComplementLog`, `AsinhBoxSym`, `AsinhBoxNonNeg`; bit 8 enables `ste_fp16`, others 0) |
| `Slot 4` (`adamw_m_v_or_lbfgs`) | AdamW stride `num_params` `f32[4]` (`(m, v, qat_anchor, grad_prev)` with `step_idx` bias correction `beta1=0.9, beta2=0.999, eps=1e-8`); `L-SSBroyden` stride `(history_m + 1) * num_params` `f32[4]` (`0..history_m` circular `(s_k, y_k, 0, 0)` up to 32; slot `history_m` holds `(u_ref, g_ref, hist_flag, 0)`, while `diag_precond` resides in `Slot 6`) |
| `Slot 5` (`search_dir`) | `f32` vector computed via self-scaled diagonally preconditioned two-loop recursion (`phi_k = 0`) with `H_0 = tau_k * diag_p * I`, `tau_k = clamp(dot(s, y) / (dot(y, y) + damping_lambda), 1e-3, 1e3)` gated by `dot(s, y) > 1e-10 * ||s|| ||y||` |

| Compute Kernel | 256-Thread Workgroup Grid | Slot 0: 32-Byte Packed Uniforms | Storage Buffer Slots (`1..N`) |
| :--- | :--- | :--- | :--- |
| `strip_lm_fwd_256` | `(num_strips, num_independent_windows, num_stems)` (`stage_mode` in `0..=2`, 4,096 B SRAM) | `StripLmUniforms { num_frames, num_tiles, num_strips, num_stems, tile_start, pass_mode, stage_mode, mode_flags }` | `Slot 1 (RO)`: `inputs`; `Slot 2 (RO)`: `mod_inputs`; `Slot 3 (RO)`: `stage_params` (`20 × f32[4]`); `Slot 4 (RW)`: `tile_checkpoints`; `Slot 5 (RW)`: `outputs`; `Slot 6 (RW)`: `aux_outputs` |
| `strip_lm_adj_256` | `(num_strips, num_tiles or 1, num_stems)` (`pass_mode` in `0..=2`, `stage_mode` in `0..=2`, 4,096 B SRAM) | `StripLmUniforms { num_frames, num_tiles, num_strips, num_stems, tile_start, pass_mode, stage_mode, mode_flags }` | `Slot 1..3 (RO)`: `inputs`, `mod_inputs`, `stage_params`; `Slot 4 (RO)`: `tile_checkpoints`; `Slot 5 (RO)`: `upstream_adjs`; `Slot 6 (RW)`: `downstream_adjs`; `Slot 7 (RW)`: `param_grads`; `Slot 8 (RW)`: `tile_adj_boundaries` |
| `strip_ds_fwd_256` | `(num_strips, num_tiles, num_stems)` (<= 3,136 B SRAM, 3-pass 262,144-subsample hierarchical `Quasi-ELK`) | `StripDsUniforms { num_frames, num_tiles, num_strips, num_stems, tile_start, pass_mode, mode_flags, _pad0 }` | `Slot 1 (RO)`: `inputs`; `Slot 2 (RO)`: `p_carrier`; `Slot 3 (RO)`: `cell_params` (`20 × f32[4]`); `Slot 4 (RW)`: `tile_checkpoints` (stride `12`); `Slot 5 (RW)`: `y_s_outputs`; `Slot 6 (RW)`: `e_outputs` |
| `strip_ds_adj_256` | `(num_strips, num_tiles or 1, num_stems)` (`pass_mode` in `0..=2`, <= 3,136 B SRAM) | `StripDsUniforms { num_frames, num_tiles, num_strips, num_stems, tile_start, pass_mode, mode_flags, _pad0 }` | `Slot 1..3 (RO)`: `inputs`, `p_carrier`, `cell_params` (`20 × f32[4]`); `Slot 4 (RO)`: `tile_checkpoints` (stride `12`); `Slot 5 (RO)`: `upstream_adjs`; `Slot 6 (RW)`: `downstream_adjs`; `Slot 7 (RW)`: `param_grads`; `Slot 8 (RW)`: `tile_adj_boundaries` |
| `readout_downsample_256` | `(num_strips or 1, num_out_tiles, num_stems)` (`dir_mode` in `0..=2`, 2,560 B SRAM) | `ReadoutDownsampleUniforms { num_core_frames, num_out_frames, num_strips, num_stems, dir_mode, filter_mode, mode_flags, feature_dim }` | `Slot 1..3 (RO)`: `l2_taps`, `l4_taps`, `l5_taps`; `Slot 4 (RO)`: `readout_params` (`16 × f32[4]`); `Slot 5 (RO)`: `dry_or_upstream_adj`; `Slot 6 (RW)`: `primary_out`; `Slot 7 (RW)`: `s_core_or_l5_adj_out`; `Slot 8 (RW)`: `weight_grads` |
| `ozaki_gram_rhs_i32` | `pass 0: (tile_x, tile_y, ceil(N / 1024))`; `pass 1: (tile_x, tile_y, 1)` (4,096 B SRAM) | `OzakiGramUniforms { num_frames, feature_dim, target_channels, chunk_len, num_chunks, pair_tile_rows, reduce_pass, _pad }` | `Slot 1 (RO)`: `features` (`[30, 58, 114, 226] <= 256` cols); `Slot 2 (RO)`: `targets`; `Slot 3 (RO)`: `col_scales`; `Slot 4 (RW)`: `ozaki_buckets` |
| `inner_opt_step` | `(1, num_candidates, 1)` (strided 256-thread WG per candidate, 2,560 B SRAM) | `InnerOptUniforms { num_params, history_m, step_idx, mode_flags, step_size, damping_lambda, min_bound_eps, grad_clip_norm }` | `Slot 1 (RW)`: `theta_candidates`; `Slot 2 (RO)`: `grad_candidates`; `Slot 3 (RO)`: `param_bounds_and_ste_mask`; `Slot 4 (RW)`: `adamw_m_v_or_lbfgs`; `Slot 5 (RW)`: `search_dir`; `Slot 6 (RO)`: `diag_precond` |

---

## 4. Engine-Capture Isomorphism, Control Dispatch & Fixture Certification

### 4.1 Zero-ULP Engine-Capture Isomorphism Parity

`r[train.pipeline.isomorphism-parity]`

Because the identification solver and runtime audio engine execute identical fixed-precision DSP operator formulations (D_0 dynamic atom, Live 2× 31-tap `HB31_LIVE` CoreOversampler + Master 4× parity, [1, 2, 4, 8] seven-atom `[L -> M -> D -> S] × 4 + [L_4 -> M_4 -> L_5]` 28-feature strips, causal `(u_in, s_core_<t, v_T)` Strip-Highway ingress, ZDF TPT-SVF, contractive M_0..M_4, ballistic D_0..D_3, `AlgADAA1(4096, NR3)`, C^2 wavefolder, smooth Q, and unified 1× pooled Op-T reflections/quads/FDN), GPU and host solves agree across all modules.

Every GPU-accelerated solve concludes with a deterministic host CPU reference pass and 3-limb compensated binary64 summation, so exporting `WGHT` (wrapping `.dnam-bin`) from `.dnam-proj` reproduces the solver's predicted waveform to 0 ULP (`Oracle-01..03`, `PhaseLock_dB` <= -60 dB).

| Parity Domain | Verified Numerical Bound |
| :--- | :--- |
| CPU ParaLRU Forward Tile & `i32` Ozaki Reduction | 0-ULP CPU/GPU identity (matches 3-limb binary64 summation to ~2^-24, and 0-ULP when inputs lie in `[0.5 * scale, scale]`) |
| 32-Bit GPU FMA Contraction | <= 1.5 ULP/step on ParaLRU, 3-tap TPT-SVF, `AlgADAA1(4096)`, and Kautz quad per-step updates |
| 256-Wide Binary32 Linear Tree Scans | <= 1.0e-4 * max(1.0, `trajectory_peak`) reassociation parity across TPT-SVF, Kautz, and ParaLRU reverse adjoint |
| Optional Damped-DEER / Passive-Picard Scans | <= 1.0e-6 max pointwise deviation vs exact 0-ULP sequential execution (reverted automatically to sequential on exceedance; Pass 5 locks 0-ULP runtime parity) |

### 4.2 Closed-Form Pullback-Metric `AFARS` Assembly Equations

`r[train.pipeline.dispatch-solve]`

Because SONA v5.0 stores per-window optima and rank-8 UATT pullback factors $(\hat{\boldsymbol{\vartheta}}^{(w)}, \mathbf{B}_w, \mathbf{d}_w)$ inside origin-centered packed `W_s × 7,104 B` `"GRAS"` chunks (`W_s = 1` stationary, `W_s = 5` merged V-fold sweep knots), closed-form Helmert-gauge Joint Sparse Functional-ANOVA solves the unified Arena 0 AFARS switch rows, Möbius 1D splines, BIC-screened `cond_sw` curves, vanishing-boundary 2D/3D cliques, and dense `z_head` tables in host binary64 in under 2 ms without re-streaming audio frames (`ref[train.resume.kronecker-reassembly]`):

$$\mathbf{H}_{\text{pull}} = \sum_{w \in \mathcal{W}_{\text{enabled}}} \alpha_w \big(\mathrm{diag}(\mathbf{d}_w) + \mathbf{B}_w^\top \mathbf{B}_w\big), \qquad \min_{\mathbf{c}} \sum_{w \in \mathcal{W}_{\text{enabled}}} \alpha_w \big\Vert \mathbf{B}_w\big(\boldsymbol{\vartheta}_{\text{AFARS}}(\mathbf{s}_w, \mathbf{u}_w; \mathbf{c}) - \hat{\boldsymbol{\vartheta}}^{(w)}\big) \big\Vert_2^2 + \mu \mathcal{R}_{\text{ANOVA}}(\mathbf{c})$$

Host binary64 `uplo = 'U'` Cholesky factorization solves the joint normal equations in orthonormal Helmert sum-to-zero gauge across enabled window rows `(stem_id, window_idx)` sorted ascending, converts offline De Boor curvature-equidistributed cubic B-splines analytically to wire Hermite `(y_knots, s_knots)` with Fritsch–Carlson slope limiting, inherits per-axis `pade_w` into `pade_w_{neg,pos}` (`[0.125, 8.0]`) on 2D/3D cliques, and runs 2-sweep coupled rank-4 `B_w` Block-Gauss-Seidel polish.

Full Stage 3 assembly shifts the algebraic origin once to $(s_0, \mathbf{u}_0)$ via `z_head` linear-mute cancellation and `DynGateCh` absorption, then runs the sub-1 ms Factored Block-Kronecker `z_head` audio polish (`curve_idx < 16`, 8×8 per-block audio Grams, 3 to 5 Block-Diagonal Cholesky-PCG sweeps, and binary16 Babai rounding pinning `y_knots[anchor_idx] === 0.0` at 0-ULP).

Before `"GRAS"` serialization, Stage 3 writes the evaluated wire `z_head` and diagonal precision `diag(A_w)` back into per-setting records. Path 1 re-assembly over `Theta_base`-centered `"GRAS"` solves directly anchored at `c_0 = 0` with zero re-shifting for 0-ULP toggle reversibility and < 2 ms zero-WAV Studio parity.

Stationary enabled stems contribute 1 packed `"GRAS"` record (`W_s = 1`, `controls_meta`). Enabled 9-knot symmetric V-fold `MODE_A_SWEEP` stems (`bit 1<<2`) fold forward and return legs into `W_s = 5` canonical knot records (-1, -0.5, 0, +0.5, +1).

General `MODE_A_SWEEP` trajectories decode positive-weight records per control (`M_c` records, taking `M_max`) at synchronous frames `t_k = floor(window_idx * (N_active - 1) / (M_max - 1))` (or 0 when M_max == 1).

Each decoded window pairs full P-dimensional `u_k = u(t_k)` (`ref[container.proj.stmc-capsule]`) with warm-state solved natural-coordinate target vectors in the `Theta_base` frame (`board_digest = digest(Theta_base)`), zeroing delay-shift targets whenever their population variance falls below 0.2 samples² (`ref[dsp.ctrl.calib.variance-gating]`).

The solve outputs the 11,968 B Arena 0 AFARS table (`target_ids[128]` sorted by `owner_tier`, 9 switch rows, 20 Möbius 1D curves, 4 cliques, 80 dynamic edges, fixed-offset dense `z_head[0..8]`), 40 B `"TSYN"` tempo rows (`K_ctrl = 16` + 4-frame micro-ramp), and prefix-safe per-strip cold fp16 `W_ro_head[8][2][28]` with zero CEXT chunks (`cext_offset == 0, cext_len == 0`).

### 4.3 Four-Tier Signal-Chain Fixture Matrix & White-Box Runners

`r[train.pipeline.fixtures-matrix]`

The verification suite defines a four-tier benchmark matrix against synthetic reference signal chains ([ADR-0018](../../adr/0018-signal-chain-fixtures-crate-and-whitebox-distillation.md)) targeting 0-ULP runtime parity between deterministic CPU SIMD and 32-bit GPU backends across all unrecorded-control and multi-rate cases:

| Verification Tier | Target Coverage Scope | Key Fixtures & Gate Scenarios |
| :--- | :--- | :--- |
| Tier 1 (3 Structural Oracles) | `Oracle-01..03` | Schur + sign-flip/modal/`AFARS` gauge recovery, arbitrary P (`P = 6`, `P = 16`, up to 128 unaliased targets), and zero-WAV `.dnam-proj` packed `W_s × 7,104 B` `"GRAS"` vault editing |
| Tier 2 (18 Canonical Archetypes + Optional Rig) | `Chain-01..18` (all 18 universal archetypes across 4 tiers, analytical, and unrecorded-control matrices + optional `Chain-12` 4CM/WDW rig) | Symmetric OD (`Chain-01`), gated fuzz (`Chain-02`), parallel clean-blend drive (`Chain-03`), tube amp + FMV 4×12 (`Chain-04`), zero-control LTI cab & room (`Chain-05`), envelope SVF/wah (`Chain-06`), multi-LFO/inertia stereo chorus/rotary (`Chain-07`), BBD echo & 30 s shimmer/sustain-hold (`Chain-08`), LA-2A optical comp (`Chain-09`), OC-2 octave & ring-mod (`Chain-10`), bi-amp bass & output iron (`Chain-11`), tri-band VCA comp (`Chain-13`), tri-band comp + distortion (`Chain-14`), tube head DI (`Chain-15`), granular pitch/shimmer (`Chain-16`), endless barberpole sweep (`Chain-17`), and ZOH-quantizer/bitcrusher (`Chain-18`) |
| Tier 3 (14 Fault Decorators) | `Cases #1..#26` | ADC clipping/pads, converter loopback lag, human knob trajectories, thermal hysteresis, pot tapers, polarity inversion/DC offset, mains hum/hiss, noise gates, spring chirp, digital bit-crush quirks, scratchy pots, idle squeal, and microphone capsule clipping |
| Tier 4 (`DNWB` White-Box & Multi-Rate) | External circuit and DSP simulator subprocesses over little-endian `DNWB` binary streams (64-byte header + IEEE-754 float32 payload) | 32 / 44.1 / 48 / 88.2 / 96 / 192 kHz × Int12 / Int16 / Int24 / Int32 / Float32 8-Domain UATT certification |

**Phased 3-Level Fixture Qualification Protocol:** Fixture qualification runs across two sequential isolation phases and three progressively gated generalization levels per fixture evaluated under the 8-Domain UATT perceptual suite (`ADR-0027`, stratified by standalone-oracle-backed `min_certified_tier` with lower-tier structural contracts covering `Ultra <= Pro <= Full <= Lite`, `<= 0.05 LU` loudness trim, coarse ERB LTAS, and pinned `oracle_floor_db + margin`):

| Qualification Level | Execution Sequence & Verification Scope |
| :--- | :--- |
| **Phase A — Component-Isolating Fixtures** | Isolates each trained operator subsystem before coupled chains: `Chain-05` (`P = 0`), `Chain-01`, `Chain-03`, `Chain-09`, `Chain-02`, `Chain-06`, `Chain-18`, `Chain-10`, `Chain-07`, `Chain-08`, `Chain-16`, and `Chain-17` |
| **Phase B — Cross-Component Excitation Fixtures** | Qualifies coupled multi-stage nonlinear, envelope, multi-band, and spatial chains across both CPU SIMD and 32-bit WebGPU backends plus analytical and unrecorded-control matrices: `Chain-15`, `Chain-04`, `Chain-13`, `Chain-14`, `Chain-11`, and optional `Chain-12` |
| **Level 1 — In-Sample Fixed Setting** | Trains against aligned dry/wet audio at the active Reference Pivot `w⋆` (plus declared default `(s₀, u₀)` idle/mute verification) and certifies accurate reproduction across all 8 UATT perceptual domains |
| **Level 2 — Out-of-Sample Generalization (Fixed Setting)** | Evaluates the fixed-setting model against held-out untrained dry/wet stimuli at active `w⋆` and declared `(s₀, u₀)` to certify waveform, spectral, skew, mute, and bispectral generalization across all 8 UATT domains |
| **Level 3 — Out-of-Sample Parametric Interpolation** | Trains across hub-free V-fold sweep, Strength-2 OA, and `PAFA` (`uatt_jnd`) active interior probe schedules and certifies accurate reproduction of untrained dry/wet waveforms across unseen intermediate knob and switch control points; N/A for `P = 0` fixtures such as `Chain-05` |

### 4.4 Five-Tier Fail-Fast Qualification Pyramid (T0–T4)

`r[train.pipeline.qualification-pyramid]`

Every trainer or runtime modification must ascend the five-tier fail-fast qualification pyramid (`T0..T4`, [ADR-0030](../../adr/0030-sona-v5-seven-atom-interleaved-architecture.md)) strictly in order, gating promotion on hard pass/fail metrics before expensive multi-tier sweeps execute:

| Pyramid Tier | Scope & Budget | Blocking Pass Criteria |
| :--- | :--- | :--- |
| **`T0` Operator Micro-Oracles** | Individual kernel & module suites (< 5 s) | Exact binary64/decimal oracle parity, central FD `rel_err < 1e-6` (incl. `g_coh`, `phi_ex`, stop-gradient monotone hinge with zero Lite degradation, and stereo Domain 6 adjoints), chunked vs monolithic BPTT `< 1e-12`, unweighted `UattDomainRawLoss` invariance, outer-boundary dual invariants, CPU/GPU parity, ±1e9 finite safety (`REQ-7.2`), disassembly/SRAM/layout assertions, and AFARS Bernstein BIBO (< 1.5 µs) |
| **`T1` Fast Canary Quartet & Synthetic Micro-Oracles** | Lite L1 `fast_self_test` + adversarial micro-oracles + `>= 95%` coverage (< 30 s fast lane) | Isolates aligner, causal `sg` + `STE` Matryoshka solver, and v5.0 wire; verifies free-running stereo rotary, dry-`DryGuide` Zone 0..3 invariance, wire-snapped 4-tier monotonicity, multi-SR `1/T` duration scaling, and Block-Triangular `STAT`; clears `Chain-05` < -38 dB and `Chain-01`/02/18 < -22..-26 dB |
| **`T2` Nested Matryoshka Gate** | Lite ⊂ Full ⊂ Pro ⊂ Ultra (L1 -> L2) + WCET | 8-Domain UATT adjacent-tier monotonicity & `min_certified_tier` stratification (`ref[qual.tiers.stratification]`, `REQ-5.1–5.2`), `[30, 58, 114, 226]` Block-Triangular `STAT` `uplo='U'` parity (`REQ-5.3`), 64-frame upper-delta click-free Lite–Ultra upshift (`REQ-5.4`), Master 4× / Live 2× parity (`REQ-5.5`), 4,160 / 6,784 / 12,032 / 21,504 B hot L1D inside 4,608 / 8,192 / 16,384 / 32,768 B ceilings (65 CL Lite, 14× = 56.88 KiB <= 64 KiB, 448 B headroom), 14×/8×/4×/2× WCET, and 0-ULP `(s₀, u₀)` origin invariance |
| **`T3` Stratified 5-Wave (`L1 -> L2 -> L3`, `--ignored` Qual Lane)** | `Chain-01..18` Waves 1–5 + `Cases #1..#26` + `DNWB` | Deferred from incremental trainer commits to dedicated qualification runs; executes sequential L1 -> L2 -> L3 via `DNAM_DIAG_STOP_AFTER_L2` across Waves 1–5 with zero external pretraining (`REQ-1.9`) |
| **`T4` Full Production Certification (`--ignored` Qual Lane)** | Full 18-chain CPU<->GPU, 44.1..384 kHz SR, Blind OOD | Deferred to full qualification runs: 18/18 chains pass CPU<->GPU parity, 44.1/48/96/192/384 kHz SR invariance (`REQ-2.5`), `REQ-8.5` live-carrier Tardos + `SO(4)`/`SO(8)` buyer gauge (`<= -110 dB` null), `Op-T`/Quad-LFO `TSYN` phase-lock, >= 95% coverage, and blind desktop OOD gate (`REQ-4.3`) |
