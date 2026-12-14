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

This specification defines the Unified Bi-Level Stop-Gradient Matryoshka 7-Atom Variable-Projection Identification Solver (SONA v5.0). It combines unexcited-bin Wiener–Hammerstein `H_pre / H_post` warm-starting of Strip 0 (`[L_4 -> M_4 -> L_5]` and `L_0..L_1`), unified 1× temporal bus T (16, 32, 48, or 64 continuous-lag damped reflections plus 1 to 4 modulated quads), and `{P, Q}` seed handoff.

It pairs that physics seed with inner < 1 ms Block-Triangular VarPro `[W_ro, G_di]` elimination across 30, 58, 114, and 226 columns, progressive cached `t = 0 -> 1 -> 2 -> 3` parameter-level stop-gradient `VM_t` composition, row-partitioned `GRA(u)` co-training, and periodic `STAT`, 81-D `GRAS`, and BIBO projections.

Together these mechanisms satisfy [REQ-1.5, REQ-1.6, REQ-1.8, REQ-1.9, REQ-2.1, REQ-4.1–REQ-4.3, REQ-5.1–REQ-5.6, REQ-6.1, REQ-6.2, REQ-7.1, REQ-7.2](../../requirements/system_goals_and_requirements.md), [sona_architecture.md](../architecture/sona_architecture.md), [ADR-0018](../../adr/0018-signal-chain-fixtures-crate-and-whitebox-distillation.md), [ADR-0020](../../adr/0020-modular-monorepo-and-dnam-proj-container.md), [ADR-0022](../../adr/0022-sona-state-space-operator-and-webgpu-architecture.md), [ADR-0026](../../adr/0026-core-only-multirate-offline-and-crossbar-latency-invariance.md), [ADR-0027](../../adr/0027-min-phase-erblet-uatt-metrics-and-advisory-fidelity.md), and [ADR-0030](../../adr/0030-sona-v5-seven-atom-interleaved-architecture.md).

---

## 1. Solver Overview & Dataflow Topology

`r[train.pipeline.topology]`

```mermaid
flowchart LR
    Stems["Aligned Stereo Dry/Wet + All Stems & MODE_A_SWEEP + R=3 Repeatability"] --> P1["Pass 1: Unexcited-Bin H_pre / H_post Split & {T, P, Q} Seed<br/>< 5 ms ERB VF -> Strip 0 [L_4->M_4->L_5] & L_0..L_1, 524,288-pt GCC-PHAT, SSM-LFO, Pooled Q"]
    P1 --> P2["Progressive Cached t = 0 -> 1 -> 2 -> 3 Bi-Level Outer Optimizer<br/>Cache Frozen (y_strips_<t, s_core_<t) (~4x Speedup)<br/>P == 0: Streamed L-BFGS / GN; P >= 1: Multi-Scale AdamW / Diag-Fisher (4,096 + >= 32,768 fr)"]
    P2 --> P2S["Inner < 1 ms [30, 58, 114, 226] VarPro + Parameter-Level VM_t(sg(Theta_<t^wire), STE(Theta_t))<br/>Analytic [W_ro(28), G_di, 1x T Refl] Cholesky, Contractive M_0..M_4, Staggered D_0..D_3,<br/>Tier-Causal v_T (Quad q <= t(s)) + Row-Partitioned Arena 0 GRA(u) (GRA(0) == 0)"]
    P2S --> P4["Periodic & Full-Coreset STAT / 81-D GRAS / < 5 us O(P+M) BIBO<br/>All Stems + Full-Span Causal MODE_A_SWEEP + 54-D NW-PANAMA"]
    P4 --> P5["Pass 5: Host Parity, LUFS, Safety & Export<br/>Deterministic Reference + Zero-Fallback + T0..T4"]
```

The solver operates as a 100% black-box, fixed-shape asymptotic identifier (`REQ-1.6`, `REQ-1.9`, `ref[repo.code.universal-black-box]`) with zero external pretraining, zero circuit-specific seed templates, zero hardcoded crossover frequencies, and zero capture-time tier resizing (`ref[arch.tiers.maximize-quality-within-budget]`).

Every optimization and emission stage consumes one unified ground-truth stereo `(dry_l, dry_r, target_l, target_r)` signal contract and one shared empirical `RepeatabilityBaseline` ([ADR-0030](../../adr/0030-sona-v5-seven-atom-interleaved-architecture.md)). All four causally nested SONA v5.0 fixed-shape tiers train at 2× oversampling (Live 2× `HB31_LIVE`/`DECIM47_LIVE` with PDC 20/20/3, deploying identically to Master 4× `DECIM63_MASTER` with PDC 38/32/3) over multi-scale time horizons pairing 4,096-frame transient tiles with >= 32,768-frame causal macro windows (`REQ-4.1`, `REQ-5.1`, `REQ-5.2`).

| Solver Property | Lite / Full / Pro / Ultra Nesting (Lite ⊂ Full ⊂ Pro ⊂ Ultra) |
| :--- | :--- |
| Seven-Atom Interleaved Strips | 1 / 2 / 4 / 8 homogeneous `[L -> M -> D -> S] × 4 + [L_4 -> M_4 -> L_5]` strips (8..64 stereo lanes; 4..32 mono fast-path lanes; 24 / 48 / 96 / 192 coupled biquads/ch; 28 readout features/strip) with < 1 ms `[30, 58, 114, 226] <= 256` Block-Triangular VarPro, unlocked contractive `M_0..M_4`, staggered dynamic `D_0..D_3`, and causal `L_1..L_5` couplings |
| Progressive Cached `VM_t` Bi-Level Graph | Converges tiers progressively (`t = 0 -> 1 -> 2 -> 3`), caching frozen `(y_strips_<t, s_core_<t)` (~4× speedup) inside `y_hat_t = VM_t(u, c; sg(Theta_<t^wire), STE(Theta_t))` from `W_ro,t^(0) = 0`; `P == 0` full-window `L-BFGS` / GN; `P >= 1` Multi-Scale `AdamW` / Diagonal-Fisher (4,096 + >= 32,768 fr) |
| Post-`S_3` `[L_4 -> M_4 -> L_5]` & 1× `T` Reflections | Schoukens unexcited-bin `H_post` warm-starts `Strip 0` post-clip `[L_4 -> M_4 -> L_5]` (8 / 16 / 32 / 64 post-`S_3` biquads/ch across tiers) and `H_BLA / H_post` seeds `L_0..L_1`, paired with `[16, 32, 48, 64]` continuous-lag damped 1× `T` reflections (`tau >= 1` host frame, `O(K)` MACs) |
| Unified 1× `Op-T` Quads & `D_0` Sensing | 1 / 2 / 3 / 4 quads = 4 / 8 / 12 / 16 delay lines (`tau >= 4` tier-causal `Quad q <= t(s)` `v_T -> Strip` returns, `||M_fb||_2 <= 1`, `M_series`, ±64 Hz shimmer/Doppler, `V_ceil = 4.0`, `[0, 8, 12, 16]` Schroeder FDN) and `D_0` Log-Knee VCA (`[-5.0, +4.0]` octaves) |
| Desktop Worker Memory & Qualification | <= 1.5 GiB desktop WebGPU (4,096 B `L+M` / 2,064 B `D+S` SRAM, <= 128 MiB storage binding, deterministic multi-core / async WASM Worker Pool, `REQ-4.3`); periodic `[30..226]` Block-Triangular `STAT` + row-partitioned 81-D `GRAS` + < 5 µs `O(P+M)` BIBO projections and T0..T4 pyramid |

Speed gained from ahead-of-time shader compilation, compact 4,096 B `L+M` and 2,064 B `D+S` WebGPU SRAM scans, pre-downsample `W_ro * Phi` contraction, mono 4-lane fast paths, persistent desktop GPU arenas, and deterministic multi-core / async WASM Worker Pools is reinvested directly into finding higher-fidelity weights inside those locked fixed shapes (`ref[arch.tiers.maximize-quality-within-budget]`).

---

## 2. UATT-Native Analytical Variable-Projection & Constructive Strip Booster

The identification solver unifies physics seeding (§2.1), bi-level reduced-manifold Variable-Projection optimization (§2.2–§2.3), progressive cached parameter-level stop-gradient `VM_t` Matryoshka composition and `[30, 58, 114, 226]` Block-Triangular `STAT` (§2.4), row-partitioned full-coreset and trajectory `GRA(u)` + 81-D `GRAS` projection (§2.5), and deterministic host parity export (§2.6), augmented by offline physics seeders (§2.7) without 85 ms multi-stem truncation.

### 2.1 Pass 1 — Physics Probe, < 5 ms ERB Vector Fitting & Repeatability Baseline

`r[train.pipeline.physics-probe]`

Across the aligned StarCenter reference stem (`s = 0`) and, whenever $P \ge 1$, the multi-stem anchor coreset $\lbrace \text{StarCenter} \rbrace \cup \mathcal{K}_{\text{anchor}}$, Pass 1 performs 100% data-driven physical identification with zero device names, control-name matching, or circuit templates (`REQ-1.6`, `REQ-1.9`). It executes once ahead of compaction over full 8.0–12.0 s StarCenter recordings when present to extract `BLA`, even/odd nonlinear distortion products, `R = 3` empirical repeatability variance, and Schroeder energy-decay curves.

Pass 1 persists both `extracted_physics` summaries and the empirical R = 3 `RepeatabilityBaseline` (`reg_rep_diff_e`, `reg_rep_sig_e`, per-domain repeat distances `d_rep`, or deterministic `gamma_r^2 = 1.0, d_rep = 0.0` when R = 1) for identical consumption across Passes 2A–2C, 3, §2.4, 4, and 5 without recomputation or truncation.

It applies hybrid multi-regime alignment with causal onset verification (`ref[train.capture.alignment.multi-regime]`) and precomputes the input-only pooled P sub-octave, Hilbert quadrature, and carrier phasor basis once on host CPU in < 0.5 ms prior to GPU upload across 2× `CoreOversampler` training.

Next, Pass 1 separates pre-clip and post-clip Wiener–Hammerstein filtering directly onto `Strip 0`'s pre-clip `L_0..L_1` and coupled post-`S_3` `[L_4 -> M_4 -> L_5]` stages. Because excited-bin linear `BLA` measures the product $H_{\text{pre}}(\omega) H_{\text{post}}(\omega)$, seeding post-clip resonances directly from full `BLA` would misplace pre-clip input filters—such as a 720 Hz pre-clip bass cut or input cathode high-pass filter—into post-clip stages.

Pass 1 therefore combines the Schoukens odd-random multisine's **unexcited distortion bins** $\lvert Y(\omega_{\text{unexc}}) \rvert$ —where broadband intermodulation generated inside saturators $S_c$ traverses strictly post-clip $H_{\text{post}}(\omega)$ —with cross-stem common transfer invariance for $P \ge 1$ —degenerating to $\lbrace \text{StarCenter} \rbrace$ when $P = 0$ —across 2,048 ERB-spaced complex frequency bins via < 5 ms Vector Fitting (`ref[dsp.op-m.kautz.pole-extraction]`).

This unexcited-bin factorization warm-starts `Strip 0` post-clip `[L_4 -> M_4 -> L_5]` (plus initial 16, 32, 48, or 64 continuous-lag damped 1× T reflections at $\tau \ge 1$ host frame) with $H_{\text{post}}$ and pre-clip Strip 0 `L_0..L_1` with $H_{\text{BLA}}(\omega_{\text{exc}}) / H_{\text{post}}$, while keeping all six `L_0..L_5` stages and five contractive `M_0..M_4` mixers unlocked during tier-0 optimization so nonlinear harmonic gradients and 16-knob `z_stage` modulation freely refine the pre/post-clip split until Arena 0 wire-snaps and locks.

Alongside `H_pre / H_post` factorization, Pass 1 detects audio-driven pooled Q clocked ZOH track-and-hold sample-rate reduction (`zoh_rate_hz, zoh_hold_depth, kappa_h`) and staircase quantization bit-depth (`beta_q, gamma_bc`, routable pre-core and post-core at 1× host rate) together with initial `D_0` sensing parameters (`[-5.0, +4.0]`-octave Log-Knee VCA and Op-T loop saturator `V_ceil = 4.0`) strictly from aligned dry/wet plateau dwell, spectral foldback, and residual-step telemetry (`REQ-1.6`, `REQ-1.9`).

Pass 1 also seeds causal unified 1× `Op-T` echo and comb delays via Two-Stage Cross-Spectral Delay Dictionary Seeding (524,288-point FFT GCC-PHAT over 5..240,000 samples / 5.0 s at 48 kHz, subtracting active `CoreOversampler` latency `D_os = 20` in Live 2× `HB31_LIVE`/`DECIM47_LIVE` at 44.1..192 kHz or `3` at 352.8..384 kHz, and enforcing $\tau \ge 4$ host frames on tier-causal `v_T -> Strip` returns) across 1, 2, 3, or 4 `TransportQuad` blocks (4..16 lines).

Whenever no dynamic modulation is active (`!mod_detected`), Pass 1 runs post-modal Welch cross-spectral Wiener deconvolution $S_{R\hat{B}} / (S_{\hat{B}\hat{B}} + \lambda)$ against the raw Lite-horizon modal prediction $\hat{b}$ on lags at least 32, solves passive per-channel least-squares wet taps on feed-forward Quad 0 (`g_loop == 0.0`), applies causal $(I + \text{Op-T}_0)^{-1}$ series inversion before refitting `[L_4 -> M_4 -> L_5]` and 1× T reflection taps, and commits passive Quad 0 whenever it beats both Lite (< 0.80) and Ultra (< 0.90) baselines when `Op-T` was inactive, or beats both by < 0.50 when superseding a static feedback seed.

In parallel, Pass 1 executes level-invariant `SSM-LFO` seeding (4-pole 25 Hz anti-aliasing filter over 4 normalized observables, extracting up to 4 modulation peaks <= 16 Hz and bipolar ±64 Hz shimmer/Doppler sign preserving +1.5 Hz), initializing `ramp_rate_hz, lfo_base_hz, freeze_mix`, complementary grain phases, `sigma_sat` ceiling (`V_ceil = 4.0`), and 4-lane Q0.32 phasor frequencies across signed [-0.49 * fs, +0.49 * fs] (`ref[train.audit.phase1.clamp-stability]`).

Pass 1 hands this complete precomputed physics seed—unexcited-bin warm-started `Strip 0` (`L_0..L_1` and `[L_4 -> M_4 -> L_5]`), unified 1× `Op-T` (continuous-lag damped reflections and modulated quads), pooled P, `SSM-LFO` rates, and audio-driven pooled Q—directly into the bi-level Matryoshka solver's initial continuous 64-bit model without blank-model resets.

### 2.2 Pass 2A–2C — Constructive Wire-Snapped Strip Booster & Macro-Capsule Polish

`r[train.pipeline.backbone-trajectory-opt]`

Pass 2A–2C executes the unified bi-level 7-atom reduced-manifold variable-projection solver inside the pure 2×2 VM topology across all active capture stems and `MODE_A_SWEEP` trajectories—reducing to single-snapshot StarCenter when $P = 0$ —initialized directly from Pass 1's `{T_mod, P, Q}` and Wiener–Hammerstein `H_pre / H_post` seed. Every loss evaluation constructs its `DryGuide` strictly from the aligned dry stimulus (`0.5 * (in_l + in_r)` for dual-input stereo, `in_l` for single-input, never wet target signals).

It consumes Pass 1's empirical `RepeatabilityBaseline` ([ADR-0030](../../adr/0030-sona-v5-seven-atom-interleaved-architecture.md), defaulting deterministically to `gamma_r^2 = 1.0`, `d_rep = 0.0` when `R = 1`). Continuous optimization partitions parameters into reduced-manifold nonlinear/pole/mixer/dynamic/acoustic coordinates $\boldsymbol{\theta} \in \mathbb{R}^{D_\theta}$ and analytically eliminated linear readout weights $\boldsymbol{\alpha} \in \mathbb{R}^{D_\alpha}$.

Inactive trailing `TransportQuad` blocks remain muted (`active_opt_quad_count`). Any quad seeded purely as passive LTI feed-forward unlocks only its active delay, input gain, and wet taps while locking feedback, modulation, scattering, allpass diffusion, and `v_T -> Strip` return weights at zero.

**7-Atom Reduced-Manifold Variable Projection (< 1 ms Block-Triangular Cholesky):** Instead of packing each strip's 56 collinear `W_ro` floats (2 × 28 pre-downsample taps: 8 L_2 LP/BP, 8 L_4 LP/BP, 12 L_5 LP/BP/HP), direct dry gains `G_di` (30, 58, 114, or 226 `STAT` columns <= 256), and linear 1× T reflection gains into first-order coordinates, the inner loop eliminates $\boldsymbol{\alpha} = [\mathbf{W}_{\mathrm{ro}}, \mathbf{G}_{\mathrm{di}}, \mathbf{g}_{\mathrm{refl}}]$ analytically in < 1 ms via closed-form Zone+ERB Block-Triangular host binary64 `uplo = 'U'` Cholesky projection:

$$\boldsymbol{\alpha}^*(\boldsymbol{\theta}) = \arg\min_{\boldsymbol{\alpha}} \left\Vert \mathbf{W}_{\mathrm{ERB}}\big(\boldsymbol{\Phi}(\boldsymbol{\theta})\boldsymbol{\alpha} - \mathbf{r}_t\big) \right\Vert_2^2 + \boldsymbol{\alpha}^\top \boldsymbol{\Lambda}_{\alpha} \boldsymbol{\alpha} = \left(\boldsymbol{\Phi}_W(\boldsymbol{\theta})^\top \boldsymbol{\Phi}_W(\boldsymbol{\theta}) + \boldsymbol{\Lambda}_{\alpha}\right)^{-1} \boldsymbol{\Phi}_W(\boldsymbol{\theta})^\top \mathbf{r}_{t,W}$$

Eliminating `[W_ro, G_di]` and active linear 1× T reflection gains concentrates outer curvature and momentum strictly on nonlinear, pole, contractive-mixer, dynamic, Strip-Highway ingress, and modulated temporal manifold coordinates.

Because active `Op-T` feedback loops contain the nonlinear `sigma_sat` cubic limiter while `s_core_<t` and `v_T` enter nonlinear strips, feedback-coupled and highway ingress weights (`w_in_hwy`, `w_in_t`, `ro_pole_48k`, and quad wet taps) remain in $\boldsymbol{\theta}$ or update via alternating block solves.

**Unlocked Contractive `M_0..M_4`, Staggered Dynamic `D_0..D_3` & Causal LTV `L_1..L_5`:** Every active strip optimizes all homogeneous atom families without frozen identity locks. Stateless 4×4 intra-channel mixers `M_0..M_4` (including `M_4` coupling `L_4` into `L_5` at 0 delay) use a smooth contractive parameterization $\mathbf{M}_c = \mathbf{I}_4 + \Delta\mathbf{M}_c$ inside $\Vert \mathbf{M}_c \Vert_2 \le 1$ with resting identity at zero (skew-symmetric Cayley orthogonal factor composed with bounded singular contractions in $[-1, 1]$ and zero hard-clamp dead zones) plus `ms_couple_c`.

Unlocking contractive `M_0..M_4` synthesizes parallel clean blends (`Chain-03`), $(a + b)^2 - (a - b)^2 = 4ab$ diode-bridge cross-products (`Chain-10`), multi-band split-and-recombine stages feeding shared saturators (`Chain-11`, `Chain-14`), and coupled post-clip speaker/cabinet modal networks (`Chain-04`, `Chain-05`).

Each dynamic cell `D_0..D_3` stagger-initializes its 4 lanes across logarithmic ballistic timescales (~1.5 ms, 12 ms, 60 ms, and 250 ms) for non-collinear step-0 envelopes and unlocks `(log tau_att, log tau_rel, beta_rect, beta_signed, stereo_link, vca_threshold, vca_slope, vca_knee, b_dyn, w_p)` across compression (`slope > 0`) and downward noise-gating/expansion (`slope < 0`).

Filter stages `L_1..L_5` unlock causal couplings `(env_w_g, env_w_k, p_w_g)` (with `L_4..L_5` modulated by 16-knob `z_stage`) while preserving `L_0` `env_w_g == 0.0` and `env_w_k == 0.0`, paired with continuous refinement over active seeded `{T, P, Q}` coordinates so harmonic gradients continually refine the pre/post-clip Wiener–Hammerstein factorization until tier $t$ wire-snaps and locks.

**Progressive Cached `t = 0 -> 1 -> 2 -> 3` Parameter-Level Stop-Gradient `VM_t` Graph:** Tiers converge and wire-snap progressively (`t = 0 -> 1 -> 2 -> 3` across Lite -> Full -> Pro -> Ultra, never stepping `Strips 1..7` simultaneously against a moving `s_core_<t`), caching frozen lower-tier strip trajectories `(y_strips_<t, s_core_<t)` across the coreset/minibatch once each tier locks (~4× strip evaluation speedup and a stationary landscape for upper tiers).

Because frozen `s_core_<t` feeds `Strips >= t` nonlinearly at $f_{s,\mathrm{core}}$ and cumulative `y_strips_<=t` feeds post-strip 1× T reflections and post-strip `TransportQuad` blocks, tier $t$ optimizes through the full parameter-level stop-gradient VM graph with zero separate post-hoc quantization-aware phase:

$$\hat{y}_t = \mathrm{VM}_t\big(u, c; \mathrm{sg}(\Theta_{<t}^{\text{wire}}), \mathrm{STE}(\Theta_t)\big), \qquad \mathbf{W}_{\text{ro},t}^{(0)} = \mathbf{0}$$

Concurrently, `v_T -> Strip` feedback ingress with lag $\tau \ge 4$ host frames is constrained strictly to tiers $\le t(s)$ (`Quad q <= t(s)`), where any quad feeding active strip-return ingress is driven by tier-causal `(u_in, y_strips_<=q)` while post-strip quads with zero strip-return readers receive cumulative `y_strips_<=t`.

This tier-causal split keeps lower-strip caches `(y_strips_<t, s_core_<t)` and `REQ-5.6` prefix truncation 0-ULP exact, gives Arena 0 (Strip 0 + Lite 1× T + `{P, Q}` + `GRA(u)` under 0-ULP `GRA(0) == 0`) 100% pure Lite gradients, and guarantees 0-ULP step-0 parity at $\mathbf{W}_{\text{ro},t}^{(0)} = \mathbf{0}$.

| Subspace Domain | Nested Tier Structure (Lite / Full / Pro / Ultra) | Wire Precision & Structural Invariants |
| :--- | :--- | :--- |
| Seven-Atom Strips (`[L -> M -> D -> S] × 4 + [L_4 -> M_4 -> L_5]`) | 1 / 2 / 4 / 8 homogeneous strips (8..64 stereo lanes; 4..32 mono fast-path lanes; 24 / 48 / 96 / 192 biquads/ch) | ZDF `TPT-SVF` `L_0..L_5` (`log2_fc_hz`, `k`, `c_{lp,bp,u}`, causal `L_1..L_5` couplings, `L_0` `env_w_* == 0`), 3-source M/S `(u_in, s_core_<t, v_T)` ingress, contractive 4×4 `M_0..M_4` (`‖M_c‖₂ ≤ 1` + `ms_couple_c`), staggered `D_0..D_3`, and static `S_0..S_3` (`AlgADAA1(4096)`, `C^2` wavefolder, `lin_mix`, zero-DC `g_even`); explicit `u16` `rect_sign_mask` excluded from continuous steps |
| Analytic VarPro Readout (`[W_ro, G_di]`) | Pre-downsample `W_ro * Phi` contraction (28 features/strip = 56 floats/strip stereo) + `G_di[L, R]` = `[30, 58, 114, 226] <= 256` columns + `g_strip[0..8]` | Eliminated analytically in < 1 ms via Block-Triangular Zone+ERB `f64` `uplo='U'` Cholesky inside live `STE(Theta_t)` `VM_t` graph; binary32 `W_ro[28]` base (224 B/strip) + retained binary16 `W_ro_head[8][2][28]` deltas |
| `D_0` Front-End Sensing (Arena 0) | 4 sensing lanes (shared across Lite..Ultra) with Log-Knee VCA (`[-5.0, +4.0]` octaves; `sense_vca_w` in `[-512.0, 512.0]`) | Mixed binary32 poles/log-knee fields + retained binary16 sensing and VCA weights |
| Pooled `Op-P` & Phasor Crossbar | Seeded from Pass 1 + continuous coordinate refinement (`op_p_fc_trk_log2_hz`, `op_p_alpha_oct`, `op_p_beta_oc2`, `phasor_freq_hz`, `carrier_basis_w`, `crossbar_op_gains`) | 4 binary32 (`phasor_freq_hz`) + retained binary16 crossbar tables; discrete `phasor_init_phase_q32` fixed; 4 `phasor_stereo_phase` at Full..Ultra |
| Pooled `Q` ZOH & Staircase Bus | Audio-seeded + continuous coordinate refinement (`gamma_bc`, `zoh_rate_hz` / `zoh_hold_depth`, `beta_q`, `kappa_h`, pre-core & post-core 1× mixes) | Binary32 `gamma_bc`/`zoh_rate_hz` + binary16 `beta_q`/`kappa_h`/mixes with smooth `C^1` Hermite staircase & phase-wrap ZOH evaluation |
| Unified 1× `T` Continuous-Lag Reflections | Seeded from Pass 1 `H_post` / delay dictionary + active-tier refinement (locked on tier `t` wire-snap): 16 / 32 / 48 / 64 damped taps | Continuous-time lags `tau >= 1` host frame (0.02..85 ms, `O(K)` MACs across 44.1..384 kHz), ZOH damping poles, `ro_pole_48k <= 0x3F7F_FFAC`, and binary32/binary16 reflection tap gains |
| Unified 1× `Op-T` Quads & Schroeder FDN | Seeded from Pass 1 + coordinate refinement across 1 / 2 / 3 / 4 quads (4..16 lines) and 0 / 8 / 12 / 16 Schroeder stages (`||M_fb||_2 <= 1`, `M_series`, `V_ceil = 4.0`) | Binary32 `delay_samples` `[5, 240000]` (`tau >= 4` on tier-causal `Quad q <= t(s)` `v_T -> Strip` returns, `ramp_spans_samples <= 48000.0`), bipolar `g_loop` in `[-0.9990, +0.9990]`, `r_dc`, `damp_pole`, `lfo_rate_hz` + `lfo_lane_src_packed`, ±64 Hz `ramp_rate_hz`; `freeze_mix` in `[0, 0.999]` |

**Discrete Polarity & Phase Seeding & Quad-LFO Binding:** Pass 1 and Phase 2A initialize each strip's `rect_sign_mask`, `phasor_init_phase_q32`, `lfo_phase_off_q16`, `ramp_phase_off_q16`, `onset_delay_samp`, and `allpass_delays`.

During Phase 2, differentiable ControlBus Quad-LFO parameters (`lfo_base_hz`, `lfo_skew`, `w_lfo_base`, `dyn_to_out`, `w_lfo_fm_lt` with tapered group-L1) jointly train alongside gauge-free `Op-T` lane frequencies `f_lane`; any lane within |f_lane - f_cb| <= 0.08 Hz binds automatically into `lfo_lane_src_packed` ([ADR-0030](../../adr/0030-sona-v5-seven-atom-interleaved-architecture.md)).

**Conditioned Unconstrained Optimization Coordinates:** To remove multi-decade curvature disparities during optimization, continuous parameters optimize in unconstrained coordinates $u \in \mathbb{R}$ via smooth analytic bijections with exact analytical chain-rule Jacobians $\partial v / \partial u$:

| Coordinate Transform | Parameter Families & Canonical Domain Bounds | Forward Bijection `u -> v` & Derivative Property |
| :--- | :--- | :--- |
| **`ComplementLog`** | Low edge 0.0 (pack snap 0.0 below 1e-7): `lru_alpha_rel`, `lru_alpha_atk`, `sense_lru_alpha_rel`, `sense_lru_alpha_atk`, `damp_pole` (0.9995), `ro_pole_48k` (`0x3F7F_FFAC`); low edge > 0.0: active `kautz.r_low` in `[0.25, 0.9995]` (`r_base <= 0.0` inactive sentinel), `r_dc` in `[0.95, 0.999995]` | Given `c_min = 1 - r_max`, `c_max = 1 - r_min`, and `s = sigmoid(u)`: strictly increasing `r_cl = 1 - c_max * (c_min / c_max)^s` with positive derivative |
| **`LogBox`** | Strictly positive ratios (`v_min > 0`): `front_svf_g`, `front_svf_k`, `svf_g`, `svf_k`, `sense_svf_g`, `sense_svf_k`, `delay_samples` `[5.0, max_tau]`, `kautz.theta` `[1e-4, pi - 1e-4]`, `sigma_knee` `[1e-3, 4.0]` (`0x4400`, `V_ceil = 4.0`), positive `kautz.b_gamma` `[1e-4, 8.0]` | Exponential scaling `v = v_min * (v_max / v_min)^sigmoid(u)` with strictly positive Jacobian `v * ln(v_max / v_min) * s * (1 - s)` |
| **`AsinhBox`** | Signed `[-V, +V]`: `g_loop` (bipolar `[-0.9990, +0.9990]`), `ramp_rate_hz` (±64 Hz), `adaa_drive` (s=1, V=32), `lru_bias_drive`, `front_c_{lp,bp,u}`, `c_lp`, `c_bp`, `c_kbp`, `c_u`, `w_in_hwy`, `w_in_t`, `out_gain` (`[-4.0, +4.0]`), `op_p_to_core`, `phasor_to_core`, `carrier_basis_w`, `sense_in_l/r`, `crossbar_op_gains`, `input_gains`, `wet_tap_l/r`, `refl_gains`, `sense_vca_w` (`[-512.0, 512.0]` for Log-Knee VCA `[-5.0, +4.0]` octaves), `phasor_freq_hz`; non-neg `[0, V]`: `beta_q`, `lfo_rate_hz`, `lru_duhem_gamma`, `lfo_depths`, `ramp_spans_samples` | Symmetric `v = s * sinh(c * (2 * sigmoid(u) - 1))` or non-negative `v = s * sinh(c * sigmoid(u))`, where `c = asinh(V / s)` |
| **Bounded `Box`** | Clamped angles `[-pi, +pi]` (`scat_psi`, `fb_psi`, `phasor_stereo_phase`), `allpass_g` `[-0.75, 0.75]`, `g0`, `g_inf` `[0.0, 2.5]`, unit `[0, 1]` (`lin_mix`, `lru_kappa`, `sense_lru_kappa`, `lru_stereo_link`, `lru_signed_mix`, `gamma_bc`, `wavefolder_mix`, `window_depth`), `zoh_hold_depth` `[0.0, 0.9999]`, `freeze_mix` `[0, 0.999]` | Linear logit `v = v_min + (v_max - v_min) * sigmoid(u)`; clamped angles never wrap modulo `2 * pi` so `(1 - mu_freeze) * scat_psi` stays continuous |

$$c_{\min} = 1 - r_{\max}, \qquad c_{\max} = 1 - r_{\min}, \qquad r_{\mathrm{cl}}(u) = 1 - c_{\max}\left(\frac{c_{\min}}{c_{\max}}\right)^{\sigma(u)}, \qquad \frac{\partial r_{\mathrm{cl}}}{\partial u} = (1 - r_{\mathrm{cl}})\ln\left(\frac{c_{\max}}{c_{\min}}\right)\sigma(u)(1 - \sigma(u)) > 0$$

$$v_{\mathrm{asinh}}(u) = s\sinh\big(c(2\sigma(u) - 1)\big), \qquad t = \tanh(u / 2) = 2\sigma(u) - 1, \qquad \frac{\partial v_{\mathrm{asinh}}}{\partial u} = \frac{s c}{2}\cosh(c t)(1 - t^2)$$

**Bi-Level Regime-Matched Outer Optimizer & Multi-Scale Horizons (Zero 85 ms Backbone Truncation):** Above inner < 1 ms closed-form Block-Triangular VarPro Cholesky, the outer optimizer and window schedule match the capture regime inside compact 4,096 B `L+M` and 2,064 B `D+S` workgroup SRAM ([ADR-0030](../../adr/0030-sona-v5-seven-atom-interleaved-architecture.md)), never capping multi-stem backbone windows to 4,096 samples (85.33 ms) and never running full-batch quasi-Newton updates across stochastic multi-stem minibatches.

For single-snapshot captures where $P = 0$, the outer loop runs deterministic full-window (`N_macro = min(N_active, round(2.0 * fs))`, partitioned into 16,384-frame streaming chunks) Reduced-Manifold Preconditioned `L-BFGS` / `L-SSBroyden` and Gauss–Newton with exact inner Block-Triangular VarPro projection.

For parametric datasets where $P \ge 1$, the outer loop runs Multi-Scale Minibatch Preconditioned `AdamW` / Diagonal-Fisher on WebGPU and the Multi-Core / async WASM Worker Pool Runner sampling across **all** stationary stems and full-span causal `MODE_A_SWEEP` trajectories—pairing 4,096-frame dry-stratified transient tiles (`N_fast`) with >= 32,768-frame causal macro windows (`N_macro`) so 0.5 Hz LFOs (2,000 ms), 500–2,000 ms optical release curves, 105 ms B+ sag, and 350 ms+ echoes/FDNs remain fully observable—interleaved with periodic closed-form Block-Triangular VarPro (`STAT` / 81-D `GRAS`) and < 5 µs `O(P+M)` BIBO projections.

| Regime / Stage | Outer Optimizer & Horizon Budget | Normative Bi-Level Optimization Contract |
| :--- | :--- | :--- |
| **Phase 2A Screening** | Fast `DryGuide` Strip Screening & `P == 0` Linear Gate | Scores physics-seeded candidates (< 30 ms VarPro projection); locks `linear_only = true` strictly when `P == 0` and `phase_lock_db <= -22.0` (coherent), `dyn_env_db <= 0.25`, `skew_amp_err <= 0.05`, `am_mod_db <= 0.25`, and `fm_cents <= 3.0` hold simultaneously |
| **`P == 0` Single Snapshot** | Full-Window Streamed Reduced-Manifold `L-BFGS` / `L-SSBroyden` + GN | Optimizes full `N_macro` over 16,384-frame streamed chunks (`<= 1.5 MiB` history), Strong Wolfe (`c1 = 1e-4`, `c2 = 0.9`), live `STE(Theta_t)` wire rounding, cached `(y_strips_<t, s_core_<t)`, and exact < 1 ms `[30, 58, 114, 226]` inner Block-Triangular VarPro Cholesky |
| **`P >= 1` Multi-Stem + `MODE_A_SWEEP`** | Multi-Scale Minibatch Preconditioned `AdamW` / Diagonal-Fisher | Samples across all stationary stems and full-span causal `MODE_A_SWEEP` trajectories pairing 4,096-frame transient tiles with >= 32,768-frame causal macro windows (`beta1 = 0.9`, `beta2 = 0.999`, `u`-norm clip 10.0), interleaved with periodic `[30..226]` Block-Triangular `STAT` / row-partitioned 81-D `GRAS` VarPro and < 5 µs `O(P+M)` BIBO projections |
| **Progressive Cached `VM_t` Matryoshka (`§2.4`)** | Progressive `t = 0 -> 1 -> 2 -> 3` Parameter-Level Stop-Gradient Graph & `STAT` | Converges tiers sequentially, caches frozen `(y_strips_<t, s_core_<t)` (~4× speedup), and evaluates `y_hat_t = VM_t(u, c; sg(Theta_<t^wire), STE(Theta_t))` from `W_ro,t^(0) = 0` with tier-causal `v_T -> Strip` returns (`Quad q <= t(s)`) and row-partitioned `GRA(u)` (`GRA(0) == 0`) |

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

They also cover D_0 sensing and Crossbar binary16 tables and readout weights (`W_ro_head[8][2][28]` + 8 scalar `g_strip` gains). Every non-hydrated binary32 field (strip `L_0..L_5` poles, `W_ro[28]`, pooled Q `gamma_bc, zoh_rate_hz`, `TransportQuad` delays/rates/poles, 1× T reflection continuous lags, D_0 poles, and `ro_pole_48k`) stays unquantized.

**Workgroup SRAM Execution & Parameter-Level Stop-Gradient `VM_t` Composition:** Across persistent 256-thread tiles (4,096 B `L+M` and 2,064 B `D+S` workgroup SRAM inside 16,384 B adapters), forward `fused_core_scan_256` steps each strip tile using 8-thread ParaLRU + `κ(1-η)==0` fast path, constant-`M` register-squaring stereo scans, and binary-tree `pass0` adjoints (§3.2). Multi-tier optimization executes strictly inside the progressive cached parameter-level stop-gradient `VM_t` graph:

| Multi-Tier Strategy | Normative Initialization, Loss Scaling & Nesting Rules |
| :--- | :--- |
| **Progressive Cached `VM_t` Stop-Gradient Graph (`[1, 2, 4, 8]` Strips)** | Converges `t = 0 -> 1 -> 2 -> 3`, caches frozen `(y_strips_<t, s_core_<t)` (~4× speedup), and evaluates `y_hat_t = VM_t(u, c; sg(Theta_<t^wire), STE(Theta_t))` from `W_ro,t^(0) = 0` with tier-causal `v_T -> Strip` returns (`Quad q <= t(s)`); gives Arena 0 (`Strip 0` + Lite 1× T + `{P, Q}` + `GRA(u)` with 0 ULP `GRA(0) == 0`) 100% pure Lite gradients while upper tiers cancel lower-tier `fp16` wire error live without prefix override blocks |
| **Zero-Fallback Structural Monotonicity** | Starting each unlocked tier `t` at exact `W_ro,t^(0) = 0`, zero tier-`t` reflection/quad wet deltas, and zero upper-strip `W_ro_head` delta feeds `y_strips_<=t == y_strips_<t` into post-strip T at step 0 across every stem and trajectory, guaranteeing 0-ULP step-0 parity, non-regressive adjacent-tier `UattScore`, and psychoacoustic JND monotonicity by construction |

Candidate acceptance uses unweighted composite `UattScore` across nested tiers (<= 0.25 dB Ultra regression and zero already-passing Ultra domain exceeding ratio 1.25). Outer bi-level macro optimization terminates on `|ΔUATT_Score_3| < 0.01` dB/epoch across outer macro blocks (`ref[qual.tiers.floors-not-stopping-criteria]`), locking `STE` wire-snapped tiers alongside inner Block-Triangular VarPro (§2.3–§2.4) and archiving 2.0–2.5 s `INPC`/`STMC` capsules (`ref[container.proj.inpc-capsule]`, `ref[container.proj.stmc-capsule]`).

### 2.3 Pass 3 — Zone/ERB Nested 4-Tier `G_ERB` VarPro Warm-Start & Schur Re-Balancing

`r[train.pipeline.nested-varpro-schur]`

Pass 3 defines the inner < 1 ms closed-form Zone+ERB Block-Triangular Variable-Projection (`G_ERB`) and Schur re-balancing operator invoked during reduced-manifold bi-level optimization (§2.2) and periodic sufficient-statistic refreshes (§2.4–§2.5), contracting `W_ro * Phi` pre-downsample without separate post-hoc QAT passes ([ADR-0030](../../adr/0030-sona-v5-seven-atom-interleaved-architecture.md)).

It solves the eliminated linear readout subspace (`[W_ro, G_di]` across 30, 58, 114, or 226 `STAT` columns <= 256, plus active linear 1× T reflection tap gains) alongside `ro_pole_48k` tilt/shelf conditioning (`REQ-5.1`, `REQ-5.2`). After host float64 `uplo = 'U'` Block-Triangular Cholesky/Schur and LTAS KKT solves yield post-KKT optimum $\mathbf{w}_{\mathrm{cont}}$, two cyclic Gauss–Seidel sweeps over $(\mathbf{G} + \boldsymbol{\Lambda})$ maintain residual $\mathbf{r} = (\mathbf{G} + \boldsymbol{\Lambda})(\mathbf{w} - \mathbf{w}_{\mathrm{cont}})$ inside the live `STE` wire-rounded `VM_t` graph.

Accumulated tier-prefix normal equations $\mathbf{G}_{1:D_T, 1:D_T} + \boldsymbol{\Lambda}_{D_T}$ are solved via IEEE-754 float64 Cholesky factorization and Schur-complement prefix re-balancing so Lite, Full, Pro, and Ultra each achieve balanced analytical readout warm-starts without separate per-tier jobs.

When empirical phase coherence exceeds $\gamma_{\text{phase}}^2 > 0.15$ (`m >= 256`), Pass 3 constructs a zero-phase 36-band ERB whitening response $W(f)$ normalized to preserve target energy, $\Vert y_W \Vert_2 = \Vert y \Vert_2$, over the target power spectrum $P_{t,k}$ and noise floor $P_{n,k}$, clamped by a 0.05 peak notch floor $\varepsilon_{\text{band}} = 0.05^2 P_{\max} + 10^{-18}$ and macro-region coherence mask $g_k \in \lbrace 0, 1 \rbrace$:

$$W_0(f) = \sqrt{\sum_{k=0}^{35} \frac{g_k}{\max(P_{t,k} + P_{n,k},\ \varepsilon_{\text{band}})} \lvert F_k(f) \rvert^2 + \alpha_{\text{oob,lf}}\lvert F_{<20\text{Hz}}(f) \rvert^2 + \alpha_{\text{oob,hf}}\lvert F_{>f_{\mathrm{hi}}}(f) \rvert^2}, \qquad \mathbf{G}_{\text{ERB}} = \mathbf{F}_W^\top \mathbf{F}_W, \qquad \text{rhs}_{\text{ERB}} = \mathbf{F}_W^\top \mathbf{y}_W$$

Paired real-FFT filtering projects both columns and target into $(\mathbf{F}_W, \mathbf{y}_W)$ for `uplo='U'` Block-Triangular Cholesky readout solving and pole sweeps. When `mean_gamma_phase <= 0.15` or the repeatability profile is incoherent, `G_ERB` whitening falls back cleanly to unwhitened coherence-safe UATT readouts (`w_ro, ro_pole_48k`, direct bypass, FIR, and Kautz) without sample-aligned waveform overwrite.

When coherent, inner VarPro projection evaluates the analytical candidate on the active macro window against the current bi-level outer iterate using unweighted 8-Domain `UattScore` (never bare MSE). It commits projected readouts strictly when composite `UattScore` improves or remains within 0.10 dB while reducing readout condition number, otherwise retaining the incumbent outer iterate inside §2.2 and §2.4.

Host ERBlet KKT polish evaluates paired real-FFT 36-ERB projections (`ref[qual.uatt.erblet-frame]`), excludes Schoukens-Pintelon Law 0.C notch gaps below 5% peak basis amplitude, short-circuits immediately when `G_ERB` meets [0.20, 0.05, 0.03, 0.02] dB across Lite..Ultra, and otherwise refines spectral tilt without regressing dynamics or coherent phase lock (`ref[qual.tiers.floors-not-stopping-criteria]`).

### 2.4 Sequential Wire-Snapped Constructive Strip Boosting & Block-Triangular `STAT`

`r[train.pipeline.joint-qat-monotone-and-stat]`

Nested Matryoshka tiers (`Lite -> Full -> Pro -> Ultra`) converge and wire-snap progressively (`t = 0 -> 1 -> 2 -> 3`, never optimizing `Strips 1..7` simultaneously against a moving `s_core_<t`) inside the parameter-level stop-gradient (`sg`) + straight-through-estimator (`STE`) `VM_t` graph across all active stems and multi-scale macro horizons, matching the exact binary16 vs binary32 wire partition (§2.2, `REQ-8.5`):

$$\hat{y}_t = \mathrm{VM}_t\big(u, c; \mathrm{sg}(\Theta_{<t}^{\text{wire}}), \mathrm{STE}(\Theta_t)\big), \qquad \mathbf{W}_{\text{ro},t}^{(0)} = \mathbf{0}$$

Stop-gradient isolation gives Arena 0 (Strip 0 full `[L -> M -> D -> S] × 4 + [L_4 -> M_4 -> L_5]`, Lite 1× T with 16 reflections and Quad 0, `{P, Q}`, and unified Arena 0 ControlBus `GRA(u)` with exact 0 ULP `GRA(0) == 0`) 100% pure Lite gradients while co-adapting Strip 0, Lite 1× T, and `GRA(u)` jointly across off-center stems and trajectories, caching frozen `(y_strips_<1, s_core_<1)` immediately when Arena 0 wire-snaps and locks.

Progressively unlocked upper tiers—Full (+Strip 1 reading `s_core_<1`), Pro (+Strips 2..3 reading `s_core_<2`), and Ultra (+Strips 4..7 reading `s_core_<3`) alongside each tier's +16 continuous-lag 1× T reflections and +1 quad—reuse cached `(y_strips_<t, s_core_<t)` (~4× strip evaluation speedup).

Each unlocked tier initializes at exact $\mathbf{W}_{\text{ro},t}^{(0)} = \mathbf{0}$ with tier-causal `v_T -> Strip` returns (`Quad q <= t(s)`), feeding cumulative `y_strips_<=t` into post-strip T reflections and post-strip quads while canceling lower-tier binary16 wire quantization error live.

Because step 0 matches tier $t - 1$ at 0 ULP across every stem and `STE` wire-snapped acceptance enforces non-regressive coherence-gated `UattScore` with zero new per-domain psychoacoustic JND breaches, adjacent-tier monotonicity `Ultra <= Pro <= Full <= Lite` and 0 ULP lower-tier truncation invariance (`REQ-5.6`) hold structurally by construction without prefix override blocks.

Periodic inner refreshes and tier completion contract wire-snapped features across 30, 58, 114, and 226 active columns (`28 * strips + 2` `G_di` <= 256) to emit the exact unwhitened Block-Triangular `uplo='U'` `STAT` sufficient-statistic payload (< 0.2 ms Path 1 readout updates) and `DNAM-GRAM-INPUT-V3` digest (`REQ-5.3`, `ref[container.proj.stat-uplo-u]`).

### 2.5 Pass 4 — End-to-End `GRA(u)` Co-Training, 81-D `GRAS` & `NW-PANAMA`

`r[train.pipeline.control-projection-fit]`

For parametric captures where $P \ge 1$, unified Arena 0 3 kHz ControlBus v5 `GRA(u)` (`D = 16, H = 16, M = 16, R = 8`, `GRA_MAX_XI = 64`) co-adapts live alongside `Strip 0` and Lite 1× T during $t = 0$ inside the multi-scale minibatch bi-level loop (§2.2, §2.4), preserving full-rank orthogonal `z_stage[0..16]` and `z_head[0..8]` control directions across unused channels before locking the shared `GRA` trunk (`W_in`, SwiGLU, Padé-[1/1], Entmax scores, LFOs) and all Lite-read output rows with Arena 0.

During upper tiers $t \in \lbrace 1, 2, 3 \rbrace$, Pass 4 unlocks and fits only the active tier's tier-exclusive linear readout rows (`g_strip` for tier-t strips and `op_t_q[4t..4t+4]` for Quad $t$ rows) across all stationary stems (30..90 stems) and the full causal span of dynamic `MODE_A_SWEEP` trajectories (0-ULP Lite invariance, < 10 ms Path 1 Vault edits via 81-D `GRAS`, strictly inside desktop `REQ-4.3` budgets: <= 1.5 GiB WebGPU worker, <= 128 MiB storage binding, deterministic multi-core / async WASM Worker Pool).

These fits optimize the zero-anchored basis projection `W_in` (`GRA_MAX_XI = 64`, `deg <= 3`), unified Arena 0 `GRA` tables over all 81 target rows padded to 84 SIMD floats (stage_targets, slot31_r, z_stage, z_head, g_strip, op_t_q), and cold fp16 `W_ro_head[8][2][28]` with `K_ctrl(44.1k) = 16` and 4-frame micro-ramps.

`GRA` projects normalized `(u_ctrl, z_head, ctrl_basis_4, env, lfo)` features through sparse rational attention gates (`1.5-entmax` normalized convex routing) bounded on the convex hull so zero out-of-range control extrapolation can destabilize `ParaLRU`, `TPT-SVF`, `Op-T`, or `AlgADAA1(4096)` (`ref[train.audit.phase1.clamp-stability]`).

Every active dispatch weight targeting core/highway/transport slots (excluding watermark-invariant odd-symmetric gauge coordinates) routes strictly through bounded `GRA` convex weights (slots 10..11 Strip-Highway inter-tier / `v_T` return gains, slot 14 `fb_psi`, slot 16 `op_t_freeze_mix_delta`, slot 22 `op_t_refl_gain_mod`, slot 30 `sense_vca_gain_delta`, and slot 31 L/R readout gain mod) with zero CEXT chunks (`cext_offset == 0`, `cext_len == 0`).

In parallel, Pass 4 updates the active corner recommender via 54-D `NW-PANAMA` (38-D base telemetry + 16-D harmonic/spectral/modulation features under `N_int >= 2` LOOCV validation) to prioritize maximally informative physical corner captures without redundant grids.

When off-center `STMC` stems exhibit at least 0.75 dB inter-stem 36-band Glasberg–Moore ERBlet spectral spread (`MIN_SPECTRAL_SHAPE_SPREAD_DB`), Pass 4 configures a data-driven Arena 0 partition-of-unity `TPT-SVF` plus `tone_dir` directional spectral shaping bounded inside 300..6,500 Hz, evaluating candidates strictly by composite repeatability-budget `UattScore` across Lite and Ultra (`ref[qual.tiers.floors-not-stopping-criteria]`).

Pass 4 propagates actual stereo capture status (`is_stereo = !mono_out`, never hardcoded mono), Pass 1's shared `RepeatabilityBaseline`, and dry `DryGuide`. It fits Quad-LFO inertia (`tau_up`, `tau_dn` in `LOG_INERTIA_ALPHA_3K_LUT`) and `HostTempoPhaseLock` ([ADR-0030](../../adr/0030-sona-v5-seven-atom-interleaved-architecture.md)).

Across off-center stems `s`, Pass 4 weights all 8 UATT domains strictly from audio-only `UATT(y_s, y_star)` divergence relative to StarCenter (`REQ-1.6`, `REQ-1.9`, zero control-name heuristics):

$$\rho_{s,d} = \frac{\Delta u_{s,d}}{\tau_{\mathrm{Ultra},d}}, \qquad w_{s,d} = \frac{\pi_{d,\mathrm{base}} + \kappa_{\mathrm{div}} \mathrm{clamp}(\rho_{s,d}, 0.0, 8.0)}{\tau_{\mathrm{Ultra},d}^2 Z_s}, \qquad \pi_{d,\mathrm{base}} = 0.02, \quad \kappa_{\mathrm{div}} = 0.35$$

Joint 81-row `GRA` fitting accumulates full-coreset stationary and active-excursion trajectory 8-domain Jacobian sensitivity norms directly into `RowSensitivityWeights` and persists the trajectory-aware 81-D `GRAS` Gauss-Newton summary chunk ahead of < 5 µs `O(P+M)` convex-hull BIBO-FISTA projection, minimizing $\sum_{s,r} w_{s,r}(\hat{y}_{s,r} - y_{s,r})^2$ so sensitive tonal, harmonic, modulation, and spatial slots preserve `binary16` accuracy while zero-weight nullspace rows stay exact zero and `StarCenter` holds 0 ULP `GRA(0) == 0` invariance.

For continuous dynamic sweeps (`MODE_A_SWEEP`, `bit 1<<2` in `STMC`, `ref[container.proj.stmc-capsule]`), Pass 4 executes primary batched end-to-end continuous 3 kHz trajectory optimization across the full causal sweep span over the decoded $u(t)$ knot schedule (`R <= 36` uniform knot grid linear interpolation onto every 16-sample tick) paired with sampled stationary coreset stems under StarCenter Mode-0 lock and `O(P+M)` convex-hull BIBO clamping (`ref[train.audit.phase1.clamp-stability]`).

Across all multi-stem anchor and Pass 4 full-coreset projections, optimization uses coherence-gated 8-domain UATT adjoints with `w_mse = 0.0` (`MseOnly` and nonzero `w_mse` are forbidden), disabling Domain 7 waveform phase lock automatically whenever empirical repeatability falls below the coherence ramp without time-domain Wiener waveform re-blending.

### 2.6 Pass 5 — Deterministic Host Parity Pass, Certification & Container Emission

`r[train.pipeline.host-parity-and-export]`

Before emission, Pass 5 runs a ~25 ms deterministic host CPU pass using the reference CPU engine and 3-limb compensated binary64 summation over the certification timeline (`REQ-4.2`), locking 0-ULP parity between GPU-accelerated and CPU-only solves while verifying the Block-Triangular `uplo='U'` `STAT` payload already contracted on frozen §2.4 wire-snapped features and the 81-D `GRAS` summary (`§2.5`).

Because §2.4 composes all four tiers progressively inside the parameter-level `sg` + `STE` `VM_t` graph from `W_ro,t^(0) = 0`, Pass 5 runs a single-pass bounded zero-fallback fail-safe (testing exact `alpha = 0.0` copy of `t - 1` only if deterministic parity detects an out-of-tolerance adjacent-tier regression, leaving lower tiers untouched).

Pass 5 verifies intrinsic stability: $\Vert \mathbf{A}_{\text{tpt}} \Vert_2 \le 1$, contractive 4×4 `M_0..M_4`, ParaLRU $J_i \in (0, r_{\max}]$, causal `Op-T` $\tau \ge 4.0$ on tier-causal `v_T -> Strip` returns (with $\tau_{\min} = 5.0$ self-feedback and $\tau \ge 1.0$ 1× T reflections), $\Vert \mathbf{M}_{\mathrm{fb}} \Vert_2 \le 1$, $g_{\mathrm{loop}} \in [-0.9990, +0.9990]$, `O(P+M)` convex-hull `GRA` BIBO (< 5 µs), and `scat_psi` in $[-\pi, +\pi]$.

Pass 5 further verifies `Q` `zoh_hold_depth` inside [0.0, 0.9999], `ro_pole_48k` inside `[0.0, 0x3F7F_FFAC]`, and zero-DC `[STAB-ZERO-DC]` $b_{\text{head}} = 0.0$.

It calibrates <= 0.05 LU inter-tier `tier_gain_trim_lin` (`REQ-5.4`) and applies optional live-carrier Tardos watermarking on binary32 `W_ro` / 1× T reflections and binary16 `W_ro_head` / GRA (`>= 2 * fp16_ulp`) paired with 0-ULP signed-permutation, intra-tier $SO(k)$, and continuous SO(4)/SO(8) buyer gauges on z_head/z_stage (<= -110 dB external audio null, `ref[sec.watermark.reciprocal-gauge]`).

Finally, Pass 5 runs the Five-Tier Qualification Pyramid (T0..T4, §4.4), evaluates 8-Domain UATT perceptual metrics and non-blocking `FidelityAdvisoryReport` (`ref[qual.advisory.non-blocking]`) using the identical dry-input `DryGuide` and Pass 1 `RepeatabilityBaseline`, and compiles the pure-binary Layer-0 `.dnam-bin` image (zero-CEXT 64 B-aligned prefix "DNBN", "DBRM", `shared_controls`, "TSYN" followed by unified Arena 0 `GRA` and strictly additive Arena 1..3 strip deltas).

Pass 5 embeds `dbin_prefix` at `[dbin_offset..tier_start)` ahead of `[tier_start..retained_tier_end]` inside 64 B-aligned v5.0 `.dnam` containers (version 5.0, zero CEXT length/offset, Region 4 == 0 B) and stores the resulting `.dnam` container inside the `WGHT` chunk of `.dnam-proj` (`ref[container.dnam.vm-binary]`).

### 2.7 Deterministic Offline Physics Seeders & Residual Weighting

`r[train.pipeline.offline-attention]`

To maximize model quality inside locked v5.0 runtime shapes (`REQ-1.9`, `REQ-5.3`, [ADR-0030](../../adr/0030-sona-v5-seven-atom-interleaved-architecture.md)), the offline identification solver integrates five deterministic, session-isolated spectral and statistical modules. Every module executes strictly inside the trainer, incurs zero external pretraining (`REQ-1.9`), and adds zero bytes, branches, or cycles to exported `.dnam`/`.dnam-bin` runtime containers:

| Offline Seeder / Weighting Module | Offline Trainer Execution Point | Exact Role & Clean-Room Guarantee |
| :--- | :--- | :--- |
| **Residual-Band Weighting (`RBA`)** | §2.2 Bi-Level Outer Loop (`P == 0` & `P >= 1`) | Noise-floored 2D weighting over 36 ERB bands × 4 time regimes (`N_floor` noise-gated) directing capacity toward residual-heavy cells without chasing converter noise |
| **Two-Stage Delay Dictionary** | Pass 1 `Op-T` delay seeding | Coarse correlation + 524,288-pt FFT GCC-PHAT dictionary over 1..240,000 samples (5.0 s at 48 kHz) subtracting active `D_os` (20 in Live 2× `HB31_LIVE`/`DECIM47_LIVE` at 44.1..192 kHz, 3 at 352.8..384 kHz) and enforcing `tau >= 4` on `v_T -> Strip` returns |
| **Macro `EnvOT` & `TF-Sinkhorn`** | §2.2 Bi-Level Macro Windows (`>= 32,768` frames) | Multi-scale macro-window Envelope Optimal Transport and 64×32 TF-Sinkhorn alignment locking slow reverbs, echoes, B+ sag, and optical release curves |
| **54-D `NW-PANAMA` Selector** | Pass 4 active corner recommender | Expands telemetry to 54 physical/modulation descriptors under `N_int >= 2` LOOCV validation to pick minimum-uncertainty control corners |
| **Quad-Bus `SSM-LFO` Seeder** | Pass 1 modulation/shimmer init | 4-pole 25 Hz anti-aliased LFO state-space seeder over 4 normalized observables (up to 4 peaks <= 16 Hz) plus ±64 Hz Doppler/shimmer rates (+1.5 Hz preserved) |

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
    Kernels["Single-Source 32-Bit DSP Operators<br/>AOT SPIR-V-to-Shader, Ozaki (2^8,2^16,2^24), D_0 Sensing,<br/>Seven-Atom [L->M->D->S]x4+[L_4->M_4->L_5] Strips, 8-Thd ParaLRU, AlgADAA1"] --> Shaders["32-Bit GPU Compute Kernels<br/>prescreen_population, fused_core_scan_256 (4,096 B L+M / 2,064 B D+S),<br/>adjoint_scan_256, tile_mix_fwd_adj, ozaki_gram_rhs_i32, inner_opt_step"]
    Shaders --> Probe["< 1 ms Startup GPU Probes<br/>(i32 Ozaki Dot, Binary32 Ceil, >= 16 KiB Adapter Limit)"]
    Probe -->|"Pass"| GPU["Persistent GpuTrainArena Execution<br/>4,096 B L+M / 2,064 B D+S Scans + Streamed BPTT + 64-Bit Ozaki"]
    Probe -->|"No Adapter / Fail"| CPU["Deterministic Multi-Core / Async WASM Worker Pool<br/>(NEON/SVE2/SME/AVX2/128-bit SIMD, Mono 4-Lane Fast Path)"]
    GPU -->|"<= 1.2 MiB Readback"| Host["Host f64 Dense Solver (VarPro / MM-Cholesky / LTAS KKT)"]
    CPU --> Host
```

**Single-Source 32-Bit Kernels & < 1 ms Startup Probes (REQ-4.1, REQ-4.2):** Both the real-time audio engine and the 32-bit GPU/CPU training solver share identical single-source fixed-precision arithmetic primitives across all SONA v5.0 operators, compiled to portable compute shaders via ahead-of-time SPIR-V-to-shader compilation. Six 32-bit GPU compute kernels execute across desktop and browser compute backends inside a persistent `GpuTrainArena` buffer pool without per-step host readbacks or single-encoder staging churn.

Before dispatching workgroups, GPU backends run < 1 ms startup probes verifying exact `i32` Ozaki dot products (`sum == exact`), binary32 power-of-two ceiling bit-masking (`((bits + 0x007FFFFF) & 0x7F800000)`), and adapter limits—requiring `maxComputeWorkgroupStorageSize` >= 16,384 B (compact 4,096 B `L+M` and 2,064 B `D+S` SRAM kernels fit comfortably inside 16 KiB adapters), `maxStorageBuffersPerShaderStage` >= 8, 128 MiB storage binding size, and optional hardware subgroup support with automatic subgroup-free fallback. On probe failure, execution falls back transparently to the deterministic multi-core / async WASM Worker Pool.

**Compact Workgroup-SRAM Scans (4,096 B `L+M` / 2,064 B `D+S`) & Persistent Arena Streaming (REQ-4.3):** Inside 16,384 B adapters, forward `fused_core_scan_256` runs split `L+M` (4,096 B SRAM) and `D+S` (2,064 B SRAM) scans across 256-frame tiles, while diagonal L-SSBroyden (`inner_opt_step`) and `adjoint_scan_256` remain well below 15.0 KiB.

Persistent workgroups map `q_local = wg_id.x` (0..quads_in_block) to `quad_idx = BLOCK_QUAD_SLOTS[block_idx][q_local]` (< num_quads over canonical Block 0 {0, 4, 8}, Block 1 {1, 5, 9}, Block 2 {2, 6}, Block 3 {3, 7}) and tier-global `q_tier = wg_id.z * num_quads + quad_idx`, reading Slot 2 (`quad_params`) at `QUAD_PARAMS_VEC4_STRIDE` (<= 28 vectors of `f32[4]` per quad):

Ahead of Wave 0, `fused_core_scan_256` and `adjoint_scan_256` dispatch linear ZDF TPT-SVF pre-bank stages (`block_idx = BLOCK_IDX_DIRECT_LINEAR`, `0xFFFF_FFFF`), resolving `quad_idx = q_local` directly (`lin_mix = 1.0`, zero nonlinear saturation) inside the 4,096 B L+M and 2,064 B D+S SRAM kernels at +0 B GPU workgroup SRAM.

| `quad_params` Stride Region | Mapped Vector Parameters (Binary32 `f32[4]`) | Block Scope |
| :--- | :--- | :--- |
| Linear Filter & Shaper | `svf_a1`, `svf_a2`, `svf_a3`, `svf_k`, `svf_two_k`, `svf_g`, `two_svf_g`, `svf_k_nl` | Block 0 `svf_k_nl` in `[0, 16]`; Blocks 1..3 and Front SVF = 0.0 |
| Tone & Gain Coupling | `c_lp`, `c_bp`, `c_kbp`, `c_u` (ZDF `TPT-SVF` `L_0..L_5`), contractive 4×4 `M_0..M_4`, `UnifiedLogKneeVca`, `lin_mix`, `wf_mix`, `b_dyn` | All seven-atom strips (`[L -> M -> D -> S] × 4 + [L_4 -> M_4 -> L_5]`; post-`S_3` modal stages `lin_mix = 1.0`) |
| `ParaLRU` & Hysteresis | `lru_alpha_rel`, `lru_alpha_atk`, `lru_kappa`, `lru_gamma_duhem`, `lru_signed_mix`, `lru_stereo_link`, `lru_bias_drive` | All blocks (`κ(1-η)==0` fast path; 8-thread scan) |
| Saturation & Polarity | `rect_sign` (derived from `u16` `rect_sign_mask`), `adaa_drive`, `wavefolder_mix`, `svf_g_floor` | All blocks (`C^2` `soft_rect` + `AlgADAA1(4096)`) |

Controlled strictly by uniform `block_idx == 0`, Block 0 stages each 128-frame sub-tile and executes its linearly-implicit Pred-Corr `PHS` `TPT-SVF` + 3-tap folded SVF bank, whereas Blocks 1..3 and pre-Wave-0 `BLOCK_IDX_DIRECT_LINEAR` Front SVF quads run 256-thread Hillis-Steele associative TPT scans paired with constant-`M` register-squaring stereo state propagation into `lane_buf` while preserving midpoint states in `aux_scratch`.

Workgroup threads 0..8 (two stereo channels across 4 lanes) then read `lane_buf` and execute joint L/R ballistic D_c (ParaLRU with `κ(1 - η) == 0` fast path and bidirectional `UnifiedLogKneeVca`), writing effective trajectories into `scan_scratch` ahead of parallel static S_c (`AlgADAA1(4096, NR3)` + C^2 wavefolder) evaluation.

Inter-block coupling across all 5 / 13 / 24 / 37 lower-triangular tiles (`MAX_OUTGOING_PER_QUAD = 7`) executes natively in `tile_mix_fwd_adj` (<= 2,048 B SRAM) without floating-point atomics; uniform `block_wave` (0..4, or `0xFFFF_FFFF`) indexes Block 0 {0, 4, 8}, Block 1 {1, 5, 9}, Block 2 {2, 6}, Block 3 {3, 7}, whereas modes 2 and 3 index `tile = wg_id.x` up to 37 tiles:

| `tile_mix_fwd_adj` Buffer / Mode | Layout, Grid & Conflict-Free Execution Contract |
| :--- | :--- |
| `Slot 2` (`tile_descriptors`) | `13 × f32[4]` (208 B) per active tile: vec 0 bitcasts `(src_quad, dst_quad, src_block, dst_block)`; vecs 1..5, 5..9, and 9..13 store column-major `w_odd_4x4`, `w_even_4x4`, and `w_lru_4x4` (`[src_lane][dst_lane]`) |
| `Slot 4` (`tile_weight_grads`) | Leading `num_active_tiles * 48` floats hold cross-stem reduced final grads (`tile * 48`, with `num_frame_tiles = TileMixUniforms.num_tiles = ceil(num_frames / 256)`); tail holds conflict-free `(wg_id.z, tile, wg_id.y)` partials |
| `Slot 5` (`d_loss_d_features`) | Writable upstream gradient buffer (`dir_mode = 1`, RW): `6 × f32[4]` per frame across `src_quad` lanes, formatted identically to `adjoint_scan_256` `Slot 4` |
| `dir_mode = 0..3` | Mode 0 accumulates incoming tile projections into `Slot 1`; Mode 1 pulls `d_loss_d_inputs` backward into `Slot 5`; Mode 2 computes 48-float tile weight partials; Mode 3 deterministically tree-reduces partials into leading `Slot 4` |

Where higher GPU occupancy is enabled inside the 15.0 KiB SRAM cap, optional fixed-point forward scans run up to 6 iterations (<= 1e-6 error vs sequential fallback) over `scan_scratch`: backtracking-damped 1D DEER (`ParaLRU`, `{1.0, 0.5, 0.25}` step) and passive Picard (`Block 0 PHS`, `||A(k_eff)||_2 <= 1` or Frobenius-clamped `||J_scan||_F <= 1`). Both 2D Kalman smoothers and unguarded PHS Newton scans are forbidden.

To obey the 128 MiB per-binding limit and `REQ-4.3` desktop worker budgets (<= 1.5 GiB inside the 1–2 GiB WebGPU desktop ceiling, <= 512 MiB WASM CPU fallback) during 2× oversampled macro-window bi-level refinement, the `RESIDENT_BATCHED` / `STREAMED` 2-D planner tiles BPTT at `stem_group = 1` into 16,384-frame 2× time-blocks (<= 15.0 MiB max binding across 10 quads, <= 40.5 MiB active scan arena).

Backward `adjoint_scan_256` (4,096 B `L+M` / 2,064 B `D+S` SRAM) launches `(strips, num_tiles, num_stems)` workgroups in `pass_mode` 0, 1, and 2, using a binary-tree `pass0` reduction (~220 workgroup barriers), Gauss–Legendre / Möbius `AlgADAA1` pullback, and 8-step Hillis-Steele associative scans across every `[L -> M -> D -> S] × 4 + [L_4 -> M_4 -> L_5]` strip.

To stay within `maxStorageBuffersPerShaderStage` = 8 (Slots 1..8), the cross-block double-buffered wave boundary header `exit_adj_boundary` occupies the leading `tile_base = num_stems * strips * 16` vectors of Slot 7 (`tile_adj_boundaries`), keeping each `(stem, strip)` slice at 256 B followed by Slot 8 (`feature_outputs`) AlgADAA1 seam reads:

| Slot 7 / Adjoint Role | Element & Execution Contract (<= 15.0 KiB SRAM, Zero Truncation) |
| :--- | :--- |
| Boundary Header (`in_exit` / `out_entry`) | 16 × `f32[4]` (256 B) per `(stem, strip)` carrying TPT, 8-thread `ParaLRU`, and Gauss–Legendre `AlgADAA1` boundary adjoints between block waves via host-queued `<= 1,280 B` copy |
| `pass_mode = 0` | Recomputes per-lane trajectories from `tile_checkpoints`, pulls `AlgADAA1` seams via Slot 8, and runs binary-tree reduction (~220 barriers) into slot + 0..6 summaries |
| `pass_mode = 1` (< 0.05 ms) | Resolves 8-thread ParaLRU suffix scan (`κ(1-η)==0` fast path), injects `k_vs * adj_v_out`, resolves level-2 TPT suffix scan, and exports `out_entry` vectors 8..16 |
| `pass_mode = 2` | Consumes resolved boundaries and Gauss–Legendre `AlgADAA1` adjacent-sample seams from `Slot 8`; runs 256-thread Hillis-Steele suffix scans into `param_grads` (zero `f32` atomics) |

**Fast-Math-Immune 32-Bit Ozaki Accumulator & Split-64 Cross-Chunk Reduction (REQ-4.2, REQ-4.3):** Exact integer-sliced Ozaki accumulation uses dynamic power-of-two block scaling, returning `(1.0, 1.0)` on non-positive chunk `max_abs`. Otherwise it sets `ceil_bits = (bits + 0x007F_FFFF) & 0x7F80_0000` and exponent `e = clamp(ceil_bits >> 23, 1, 253)` to construct `scale` (`e << 23`) and `inv_scale` (`(254 - e) << 23`).

For magnitudes <= 2^126, 3-slice mantissa decomposition normalizes `v = clamp(clamp(val, -2^126, 2^126) * inv_scale, -1, 1)` and extracts signed slices (`s0` in `[-256, 256]`, `s1`, `s2` in `[-128, 128]`) via 1.5 * 2^23 biased RNE residuals $s_0 = \mathrm{RNE}(2^8 v)$, $s_1 = \mathrm{RNE}(2^{16}(v - 2^{-8} s_0))$, and $s_2 = \mathrm{RNE}(2^{24}(v - 2^{-8} s_0 - 2^{-16} s_1))$, summing 5 diagonals in chunks of up to 1,024 frames (`|d2| <= 83,886,080`, immune to FMA contraction).

To lift the 1D 65,535-pair limit and avoid summing multi-chunk 29-bit buckets inside overflowing 32-bit integers, `ozaki_gram_rhs_i32` indexes 2D pairs `pair_idx = wg_id.y * pair_tile_rows + wg_id.x` (tile row width 256, decoded via division-free binary search over upper-triangle and RHS pairs) across two passes: `reduce_pass` = 0 emits chunk buckets, and `reduce_pass` = 1 emits split-64 carry pairs (`hi64_lo`, `hi64_hi`, `lo64_lo`, `lo64_hi` in 16 B/pair).

Here $\mathrm{hi64} = \sum_c (2^{16} d_{0,c} + 2^8 d_{1,c} + d_{2,c})$ and $\mathrm{lo64} = \sum_c (2^8 d_{3,c} + d_{4,c})$ stay bounded inside signed 64-bit integers (`< 2^50` and `< 2^41` at 240,000 frames). Host reconstruction evaluates `(f64(hi64) * 2^-32 + f64(lo64) * 2^-48) * f64(scale_x) * f64(scale_y)` (0-ULP equivalent to exact 5-diagonal summation), capping Ultra host readbacks below 1.2 MiB.

**Canonical 32-Bit GPU Compute Kernel ABI:** All six compute kernels execute over 256-thread workgroups (`(256, 1, 1)`), 32-bit storage buffers, and 16 B-aligned packed 32-byte uniform blocks in `Slot 0` (zero 64-bit shader types, <= 15.0 KiB workgroup shared memory).

In `inner_opt_step`, one strided `(1, num_candidates, 1)` workgroup per candidate iterates across all parameters in <= 2,560 B SRAM with diagonal preconditioner `diag_p` scaling (`L-SSBroyden`) and zero cross-workgroup sync, operating on unconstrained `u` and gradients `dL/du` (stride `num_params` across Slots 1 and 2):

| Optimizer `Slot` / Field | Layout & Clean-Room Equation Definition |
| :--- | :--- |
| Uniform `mode_flags` | Bit 0 selects AdamW (0) or diagonal `L-SSBroyden` (1); bit 1 enables `ste_fp16`; bit 2 runs `line_search_trial`; bit 3 resets state; bit 4 enables `diag_precond` (`Slot 6`) |
| `Slot 3` (`param_bounds_and_ste_mask`) | `f32[4]` per param: `(lo, hi, scale_s, packed_meta)` (`scale_s` = `AsinhBox` scale or 1.0; bits 0..4 encode `transform_id` 0..5 for `Free`, `Box`, `LogBox`, `ComplementLog`, `AsinhBoxSym`, `AsinhBoxNonNeg`; bit 8 enables `ste_fp16`, others 0) |
| `Slot 4` (`adamw_m_v_or_lbfgs`) | AdamW stride `num_params` `f32[4]` (`(m, v, qat_anchor, grad_prev)` with `step_idx` bias correction `beta1=0.9, beta2=0.999, eps=1e-8`); `L-SSBroyden` stride `(history_m + 1) * num_params` `f32[4]` (`0..history_m` circular `(s_k, y_k, 0, 0)` up to 32; slot `history_m` holds `(u_ref, g_ref, hist_flag, 0)`, while `diag_precond` resides in `Slot 6`) |
| `Slot 5` (`search_dir`) | `f32` vector computed via self-scaled diagonally preconditioned two-loop recursion (`phi_k = 0`) with `H_0 = tau_k * diag_p * I`, `tau_k = clamp(dot(s, y) / (dot(y, y) + damping_lambda), 1e-3, 1e3)` gated by `dot(s, y) > 1e-10 * ||s|| ||y||` |

| Compute Kernel | 256-Thread Workgroup Grid | Slot 0: 32-Byte Packed Uniforms | Storage Buffer Slots (`1..N`) |
| :--- | :--- | :--- | :--- |
| `prescreen_population` | `(num_seeds, num_tiles, num_stems)` | `PrescreenUniforms { num_seeds, num_frames, num_quads, num_stems, sample_rate_hz, eps_floor, _pad0, _pad1 }` | `Slot 1 (RO)`: `input_audio`; `Slot 2 (RO)`: `target_audio`; `Slot 3 (RO)`: `seed_params`; `Slot 4 (RW)`: `seed_losses` |
| `fused_core_scan_256` | `(quads_in_block, num_independent_windows, num_stems)` (`block_idx` in 0..4 or `BLOCK_IDX_DIRECT_LINEAR` `0xFFFF_FFFF` for `[1,2,2,3]` Front SVF Pre-Bank, +0 B SRAM) | `FusedScanUniforms { num_frames, num_tiles, num_quads, num_stems, tile_start, soft_rect_eps, tiny_crossing_eps, block_idx }` | `Slot 1 (RO)`: `core_inputs: f32[4][]`; `Slot 2 (RO)`: `quad_params` (`<= 28 × f32[4]`/quad); `Slot 3 (RW)`: `tile_checkpoints`; `Slot 4 (RW)`: `feature_outputs` |
| `adjoint_scan_256` | `(quads_in_block, num_tiles or 1, num_stems)` (`pass_mode` in 0, 1, 2; `block_idx` in 0..4 or `BLOCK_IDX_DIRECT_LINEAR` for Front SVF Pre-Bank, +0 B SRAM) | `AdjointScanUniforms { num_frames, num_tiles, num_quads, num_stems, pass_mode, soft_rect_eps, tiny_crossing_eps, block_idx }` | `Slot 1 (RO)`: `core_inputs`; `Slot 2 (RO)`: `quad_params`; `Slot 3 (RW)`: `tile_checkpoints`; `Slot 4 (RO)`: `d_loss_d_features`; `Slot 5 (RW)`: `d_loss_d_inputs`; `Slot 6 (RW)`: `param_grads`; `Slot 7 (RW)`: `tile_adj_boundaries`; `Slot 8 (RO)`: `feature_outputs` |
| `tile_mix_fwd_adj` | `modes 0,1: (quads_in_wave_or_num_quads, num_tiles, num_stems); mode 2: (num_active_tiles, num_tiles, num_stems); mode 3: (num_active_tiles, 1, 1)` | `TileMixUniforms { num_frames, num_tiles, num_active_tiles, dir_mode, num_stems, block_wave, num_quads, _pad1 }` | `Slot 1 (RW)`: `block_inputs_or_d_loss_d_inputs`; `Slot 2 (RO)`: `tile_descriptors`; `Slot 3 (RO)`: `feature_outputs`; `Slot 4 (RW)`: `tile_weight_grads`; `Slot 5 (RW)`: `d_loss_d_features` (mode 1) |
| `ozaki_gram_rhs_i32` | `pass 0: (tile_x, tile_y, ceil(N / 1024))`; `pass 1: (tile_x, tile_y, 1)` | `OzakiGramUniforms { num_frames, feature_dim, target_channels, chunk_len, num_chunks, pair_tile_rows, reduce_pass, _pad }` | `Slot 1 (RO)`: `features`; `Slot 2 (RO)`: `targets`; `Slot 3 (RO)`: `col_scales`; `Slot 4 (RW)`: `ozaki_buckets` |
| `inner_opt_step` | `(1, num_candidates, 1)` (strided 256-thread WG per candidate) | `InnerOptUniforms { num_params, history_m, step_idx, mode_flags, step_size, damping_lambda, min_bound_eps, grad_clip_norm }` | `Slot 1 (RW)`: `theta_candidates`; `Slot 2 (RO)`: `grad_candidates`; `Slot 3 (RO)`: `param_bounds_and_ste_mask`; `Slot 4 (RW)`: `adamw_m_v_or_lbfgs`; `Slot 5 (RW)`: `search_dir`; `Slot 6 (RO)`: `diag_precond` |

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

### 4.2 Closed-Form Control-Dispatch Normal Equations

`r[train.pipeline.dispatch-solve]`

Because SONA v5.0 anchors static readout `W_ro` at StarCenter, non-reference stem and window identification solves unified Arena 0 `ControlBus` v5 `GRA` (`W_in`, SwiGLU, Padé-[1/1], 1.5-Entmax, `W_ro_head`) over `uplo = 'U'` control-subspace normal systems and 81-D `GRAS` summaries without re-streaming audio frames (`ref[train.resume.kronecker-reassembly]`):

$$\mathbf{G}_{\psi} = \sum_{s \in \mathcal{S}_{\text{enabled}}} w_s \boldsymbol{\psi}_s \boldsymbol{\psi}_s^\top + \boldsymbol{\Lambda}_{\psi}, \qquad \mathbf{R}_{\psi} = \sum_{s \in \mathcal{S}_{\text{enabled}}} w_s \boldsymbol{\psi}_s \mathbf{z}_{s,\text{target}}^\top$$

Host binary64 `uplo = 'U'` Cholesky factorization solves $\mathbf{G}_{\psi}$ with baseline ridge $\boldsymbol{\Lambda}_{\psi} = \lambda_{\mathrm{cp1}}\mathbf{I}$ (`lambda_cp1 = 1e-3`, adaptive Cholesky floor 1e-9) and unit weights `w_s = 1.0` over enabled Pass-4 rows `(stem_id, window_idx)` sorted ascending, pinning `StarCenter` at $\boldsymbol{\psi}_0 = \mathbf{0}$ so static `W_ro_head` stays invariant at 0 ULP.

Stationary enabled stems contribute 1 row at window 0 (`controls_meta`). Enabled `MODE_A_SWEEP` stems (`bit 1<<2`) filter positive-weight records per control (`M_c` records, holding single-record controls static), take maximum count `M_max`, and sample synchronous windows 0..`M_max` at frame index t_k = 0 (when M_max == 1) else `floor(window_idx * (N_active - 1) / (M_max - 1))`.

Each synchronous frame decodes full P-dimensional `u_k = u(t_k)` (`ref[container.proj.stmc-capsule]`) paired with StarCenter-centered 81-row targets from Pass 4's fitted static unified Arena 0 `ControlBus` v5 `GRA` (`q2 = 0, q3 = 0`) after §2.5 control-projection trajectory fits, zeroing strictly slot 12 (`tank_delay_mod`) across all rows whenever its population variance falls below 0.2 samples² (`ref[dsp.ctrl.calib.variance-gating]`).

The solve outputs zero-anchored basis projection `W_in` (`GRA_MAX_XI = 64`, `deg <= 3`), 40 B `"TSYN"` tempo rows (`K_ctrl = 16` + 4-frame micro-ramp), cold fp16 `W_ro_head[8][2][28]`, and unified Arena 0 GRA tables (D = 16, H = 16, M = 16, R = 8, 81 rows padded to 84 SIMD floats) with zero CEXT chunks (`cext_offset == 0, cext_len == 0`).

### 4.3 Four-Tier Signal-Chain Fixture Matrix & White-Box Runners

`r[train.pipeline.fixtures-matrix]`

The verification suite defines a four-tier benchmark matrix against synthetic reference signal chains ([ADR-0018](../../adr/0018-signal-chain-fixtures-crate-and-whitebox-distillation.md)) targeting 0-ULP runtime parity between deterministic CPU SIMD and 32-bit GPU backends across all unrecorded-control and multi-rate cases:

| Verification Tier | Target Coverage Scope | Key Fixtures & Gate Scenarios |
| :--- | :--- | :--- |
| Tier 1 (3 Structural Oracles) | `Oracle-01..03` | Schur + sign-flip/modal/`GRA` gauge recovery, arbitrary P (`P = 6`, `P = 16`, `GRA_MAX_XI = 64`), and zero-WAV `.dnam-proj` capsule vault editing |
| Tier 2 (18 Canonical Archetypes + Optional Rig) | `Chain-01..18` (all 18 universal archetypes across 4 tiers, analytical, and unrecorded-control matrices + optional `Chain-12` 4CM/WDW rig) | Symmetric OD (`Chain-01`), gated fuzz (`Chain-02`), parallel clean-blend drive (`Chain-03`), tube amp + FMV 4×12 (`Chain-04`), zero-control LTI cab & room (`Chain-05`), envelope SVF/wah (`Chain-06`), multi-LFO/inertia stereo chorus/rotary (`Chain-07`), BBD echo & 30 s shimmer/sustain-hold (`Chain-08`), LA-2A optical comp (`Chain-09`), OC-2 octave & ring-mod (`Chain-10`), bi-amp bass & output iron (`Chain-11`), tri-band VCA comp (`Chain-13`), tri-band comp + distortion (`Chain-14`), tube head DI (`Chain-15`), granular pitch/shimmer (`Chain-16`), endless barberpole sweep (`Chain-17`), and ZOH-quantizer/bitcrusher (`Chain-18`) |
| Tier 3 (14 Fault Decorators) | `Cases #1..#26` | ADC clipping/pads, converter loopback lag, human knob trajectories, thermal hysteresis, pot tapers, polarity inversion/DC offset, mains hum/hiss, noise gates, spring chirp, digital bit-crush quirks, scratchy pots, idle squeal, and microphone capsule clipping |
| Tier 4 (`DNWB` White-Box & Multi-Rate) | External circuit and DSP simulator subprocesses over little-endian `DNWB` binary streams (64-byte header + IEEE-754 float32 payload) | 32 / 44.1 / 48 / 88.2 / 96 / 192 kHz × Int12 / Int16 / Int24 / Int32 / Float32 8-Domain UATT certification |

**Phased 3-Level Fixture Qualification Protocol:** Fixture qualification runs across two sequential isolation phases and three progressively gated generalization levels per fixture evaluated under the 8-Domain UATT perceptual suite (`ADR-0027`, stratified by standalone-oracle-backed `min_certified_tier` with lower-tier structural contracts covering `Ultra <= Pro <= Full <= Lite`, `<= 0.05 LU` loudness trim, coarse ERB LTAS, and pinned `oracle_floor_db + margin`):

| Qualification Level | Execution Sequence & Verification Scope |
| :--- | :--- |
| **Phase A — Component-Isolating Fixtures** | Isolates each trained operator subsystem before coupled chains: `Chain-05` (`P = 0`), `Chain-01`, `Chain-03`, `Chain-09`, `Chain-02`, `Chain-06`, `Chain-18`, `Chain-10`, `Chain-07`, `Chain-08`, `Chain-16`, and `Chain-17` |
| **Phase B — Cross-Component Excitation Fixtures** | Qualifies coupled multi-stage nonlinear, envelope, multi-band, and spatial chains across both CPU SIMD and 32-bit WebGPU backends plus analytical and unrecorded-control matrices: `Chain-15`, `Chain-04`, `Chain-13`, `Chain-14`, `Chain-11`, and optional `Chain-12` |
| **Level 1 — In-Sample Fixed Setting** | Trains against aligned dry/wet audio at a fixed control setting (StarCenter) and certifies accurate reproduction across all 8 UATT perceptual domains |
| **Level 2 — Out-of-Sample Generalization (Fixed Setting)** | Evaluates the fixed-setting model against held-out untrained dry/wet stimuli to certify waveform, spectral, skew, and bispectral generalization across all 8 UATT domains |
| **Level 3 — Out-of-Sample Parametric Interpolation** | Trains across multi-stem control schedules and certifies accurate reproduction of untrained dry/wet waveforms across unseen intermediate knob and switch control points; N/A for `P = 0` fixtures such as `Chain-05` |

### 4.4 Five-Tier Fail-Fast Qualification Pyramid (T0–T4)

`r[train.pipeline.qualification-pyramid]`

Every trainer or runtime modification must ascend the five-tier fail-fast qualification pyramid (`T0..T4`, [ADR-0030](../../adr/0030-sona-v5-seven-atom-interleaved-architecture.md)) strictly in order, gating promotion on hard pass/fail metrics before expensive multi-tier sweeps execute:

| Pyramid Tier | Scope & Budget | Blocking Pass Criteria |
| :--- | :--- | :--- |
| **`T0` Operator Micro-Oracles** | Individual kernel & module suites (< 5 s) | Exact binary64/decimal oracle parity, central FD `rel_err < 1e-6` (incl. `g_coh`, `phi_ex`, stop-gradient monotone hinge with zero Lite degradation, and stereo Domain 6 adjoints), chunked vs monolithic BPTT `< 1e-12`, unweighted `UattDomainRawLoss` invariance, outer-boundary dual invariants, CPU/GPU parity, ±1e9 finite safety (`REQ-7.2`), disassembly/SRAM/layout assertions, and GRA BIBO (< 5 µs) |
| **`T1` Fast Canary Quartet & Synthetic Micro-Oracles** | Lite L1 `fast_self_test` + adversarial micro-oracles + `>= 95%` coverage (< 30 s fast lane) | Isolates aligner, causal `sg` + `STE` Matryoshka solver, and v5.0 wire; verifies free-running stereo rotary, dry-`DryGuide` Zone 0..3 invariance, wire-snapped 4-tier monotonicity, multi-SR `1/T` duration scaling, and Block-Triangular `STAT`; clears `Chain-05` < -38 dB and `Chain-01`/02/18 < -22..-26 dB |
| **`T2` Nested Matryoshka Gate** | Lite ⊂ Full ⊂ Pro ⊂ Ultra (L1 -> L2) + WCET | 8-Domain UATT adjacent-tier monotonicity & `min_certified_tier` stratification (`ref[qual.tiers.stratification]`, `REQ-5.1–5.2`), `[30, 58, 114, 226]` Block-Triangular `STAT` `uplo='U'` parity (`REQ-5.3`), click-free Lite–Ultra switch (`REQ-5.4`), Master 4× / Live 2× parity (`REQ-5.5`), <= 4,032 B <= 4,608 B Lite hot L1D (<= 63 CL, 16× <= 63.00 KiB <= 64 KiB), 16×/8×/4×/2× WCET, and 0-ULP `StarCenter` invariance |
| **`T3` Stratified 5-Wave (`L1 -> L2 -> L3`, `--ignored` Qual Lane)** | `Chain-01..18` Waves 1–5 + `Cases #1..#26` + `DNWB` | Deferred from incremental trainer commits to dedicated qualification runs; executes sequential L1 -> L2 -> L3 via `DNAM_DIAG_STOP_AFTER_L2` across Waves 1–5 with zero external pretraining (`REQ-1.9`) |
| **`T4` Full Production Certification (`--ignored` Qual Lane)** | Full 18-chain CPU<->GPU, 44.1..384 kHz SR, Blind OOD | Deferred to full qualification runs: 18/18 chains pass CPU<->GPU parity, 44.1/48/96/192/384 kHz SR invariance (`REQ-2.5`), `REQ-8.5` live-carrier Tardos + `SO(4)`/`SO(8)` buyer gauge (`<= -110 dB` null), `Op-T`/Quad-LFO `TSYN` phase-lock, >= 95% coverage, and blind desktop OOD gate (`REQ-4.3`) |
