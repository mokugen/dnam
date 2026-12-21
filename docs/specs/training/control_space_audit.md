---
id: spec.train.audit
title: "Non-Stop 3-Phase Control-Space Audit & Automatic Clamping"
status: canonical
version: "5.0.0"
domain: training
rule_prefixes:
  - "r[train.audit."
requirements:
  - REQ-1.9
  - REQ-2.4
  - REQ-7.1
  - REQ-7.2
adrs:
  - ADR-0006
  - ADR-0007
  - ADR-0020
  - ADR-0022
  - ADR-0026
  - ADR-0030
---

# Non-Stop 3-Phase Control-Space Audit & Automatic Clamping

Because neural audio training runs unattended across multi-stem captures, DNAM never blocks or pauses training on user confirmation prompts ([REQ-1.9, REQ-2.4, REQ-7.1, REQ-7.2](../../requirements/system_goals_and_requirements.md)). The Non-Stop 3-Phase Control-Space Audit & Automatic Clamping Pipeline enforces all control-range, intrinsic contraction, and numeric bounds across model identification and runtime execution automatically ([ADR-0022](../../adr/0022-sona-state-space-operator-and-webgpu-architecture.md), [ADR-0026](../../adr/0026-core-only-multirate-offline-and-crossbar-latency-invariance.md), [ADR-0030](../../adr/0030-sona-v5-seven-atom-interleaved-architecture.md)).

Specifically, the audit certifies the unified Arena 0 AFARS control table (11,968 B, up to 128 tier-sorted unaliased targets + dense `z_head[0..8]`) via analytical under-1.5 µs cubic-Bernstein, octant, switch, `ConditionalClampRule`, and L1 dynamic convex-box BIBO, Lyapunov, $\mathcal{H}_2$, and Zero-DC verification (0 FDIV, 0 FSQRT, 0 heap allocation).

It also verifies $\Vert \mathbf{A}_{\text{tpt}} \Vert_2 \le 1$, smooth ParaLRU contraction $J_i \in [(1 - \rho_i)\alpha_{\text{rel},i}, \alpha_{\text{rel},i}]$, and passive Op-T loop bounds $\Vert \mathbf{M}_{\text{fb}} \Vert_2 \le 1$ and $|g_{\text{loop}}| \le 0.9990$ across the 18-archetype universal black-box suite (`REQ-1.9`).

```mermaid
flowchart TD
    subgraph P1 ["Phase 1: Pre-Flight Control-Space Audit (< 200 ms)"]
        direction TB
        S0["Load controls_schema + Stem Metadata + Active Bounds"] --> CRange["1. [CLAMP-RANGE]: Clamp range to observed [u_obs_min, u_obs_max]<br/>Mark K_p = 1 unmoved controls inactive (0 MACs)"]
        CRange --> CSwitch["2. [CLAMP-SWITCH]: Restrict physical active_options to observed stem options<br/>Emit safety-clamping switch residual or ConditionalClampRule for unobserved pairs"]
        CSwitch --> CStab["3. [CLAMP-STABILITY]: < 1.5 us Bernstein Convex-Box BIBO across<br/>128 Tier-Sorted Targets + Dense z_head[0..8] + 12-Ch Dynamic L1 Envelope"]
        CStab --> Warn["Emit Non-Blocking Warning Banner & Proceed Immediately to Solve"]
    end

    subgraph P2 ["Phase 2: Per-Setting Homotopy Barrier & Intrinsic SONA Boundedness Audit"]
        direction TB
        Step["Every Per-Setting & Assembly Step (< 0.05 ms, Zero Audio Rendering):<br/>Bernstein Convex-Box Barrier & Fritsch-Carlson Monotone Slope Limiting"] --> Rail["Corner State & Contraction Check ([CLAMP-RAIL]):<br/>Run 2,048-sample burst across extreme corners —<br/>verify D_0 Log-Knee VCA, TPT-SVF, ParaLRU, Op-T & Q"]
    end

    subgraph P3 ["Phase 3: Post-Assembly Export Certification (At .dnam Export)"]
        direction TB
        CDyn["1. [CLAMP-DYNAMIC]: Audit Bernstein + Octant + Switch + 12-Ch L1 excursions<br/>Bound ||M_fb||_2 <= 1, |g_loop| <= 0.9990, ±64 Hz ramp, V_ceil = 4.0 & tau >= floor"] --> CHead["2. [CLAMP-HEAD-GAIN] & [NUMERIC-ENVELOPE]:<br/>Certify W_ro,0 + W_ro_head + Slot 31 L/R <= +6 dB & +-100.0 unclipped envelope"]
        CHead --> Out["Serialize Unified Arena 0 AFARS Table (<= 3 Cond Rules)<br/>& Print Consolidated Audit & < 1.5 ms PAFA Report"]
    end

    P1 --> P2 --> P3
```

---

## 1. The Non-Stop 3-Phase Control-Space Audit Lifecycle

### 1.1 Phase 1 — Calibration Prepass Audit (< 200 ms Before Epoch 1)

#### `[CLAMP-RANGE]` — Unobserved Range Extrapolation Clamp

`r[train.audit.phase1.clamp-range]`

For each continuous `range` control $p$ with `declared_range` $[u_{p,\text{decl-min}}, u_{p,\text{decl-max}}]$ and observed stem span $[u_{p,\text{obs-min}}, u_{p,\text{obs-max}}]$ (`ref[dsp.ctrl.range.normalize-clamp]`):
$$u_{p,\text{safe-min}} = \max\big(u_{p,\text{decl-min}},\ u_{p,\text{obs-min}}\big), \qquad u_{p,\text{safe-max}} = \min\big(u_{p,\text{decl-max}},\ u_{p,\text{obs-max}}\big)$$
If $U_p = 1$ (control never moved across stems), Phase 1 locks the polynomial degree to $K_p = 0$ (`ref[dsp.ctrl.basis.lobatto]`).

#### `[CLAMP-SWITCH]` — Unobserved Switch Option Masking

`r[train.audit.phase1.clamp-switch]`

Phase 1 restricts `active_options` of each discrete `switch` control $q$ to the observed option subset $\mathcal{O}_{q,\text{obs}}$ seen on at least one valid recorded frame. Unobserved switch masking applies uniformly across every discrete switch control regardless of control name, label, or role—such as `stereo_mode` or any other selector—keeping unobserved options masked while `default_switch_opts` anchors the inclusion-exclusion `AFARS` switch table (`ref[dsp.ctrl.switch.option-contributors]`).

When multiple observed switches can be toggled concurrently into an unobserved multi-switch combination whose additive marginal sum would exceed any target interval $[L_m, U_m]$ or +6 dB `[CLAMP-HEAD-GAIN]`, the audit emits either an inline `ConditionalClampRule` or a 2-switch safety-clamping residual row $\Delta_{12}^{\text{safe}}(a, b)$ in `sw_rows` that pulls strictly the unobserved pair inside $[L_m, U_m]$ while preserving observed single switches at 0 ULP.

Phase-1 conditional range-under-switch clamping (`[CLAMP-CORNER]`, emitting `ControlDescriptorJson.conditional_bounds`) applies strictly when a continuous range control exhibits a genuine multi-point narrowed sub-interval within a switch stratum satisfying `unique_vals >= 2` and `c_hi - c_lo > 1e-4` strictly inside its global observed range. Constant single-point companion poses held fixed under a switch stratum (`unique_vals == 1` or `c_hi - c_lo <= 1e-4`, such as interior active companion knobs during Orthogonal Array switch anchors or 1-knob V-fold sweeps) never trigger `[CLAMP-CORNER]` locks.

#### `[CLAMP-STABILITY]` — Bernstein Convex-Box BIBO & Multi-Knob Corner Audit

`r[train.audit.phase1.clamp-stability]`

Rather than exponential corner enumeration over $3^{P_{\text{range}}} \times \prod_q |\mathcal{O}_{q,\text{obs}}|$, Phase 1 certifies the unified Arena 0 AFARS control table in under 1.5 µs without heap allocation, `FDIV`, or `FSQRT` across $\mathcal{S} \times [-1, +1]^P$ (`ref[dsp.ctrl.afars.bibo-convex-hull]`, `ref[dsp.ctrl.afars.rational-and-cliques]`) covering all active tier-sorted targets (0..128) and dense `z_head[0..8]`:

1. **0-ULP Origin Anchor:** At $\mathbf{u}_0$, zero `sw_rows` trigger, every 1D curve lands on `anchor_idx` (`y_knots_fp16[anchor_idx] === 0.0`), and all cliques vanish to exact `+0.0`.
2. **Cubic-Bernstein 1D Envelope:** Each Möbius segment maps in 4 ops to $[b_0, b_1, b_2, b_3]$ over $\tilde{t} \in [0, 1]$, certifying $y(t) \in [\min_k b_k, \max_k b_k]$ unconditionally.
3. **Clique, Switch & Dynamic Box:** Mutually-exclusive octant bounds sum with active switch bounds under `ConditionalClampRule` (at most 3 inline slots) and L1 dynamic excursion bounds.

| Operator Domain (`AfarsTargetId`) | Enforced Corner Stability Bound | Canonical Reference |
| :--- | :--- | :--- |
| `TPT-SVF` `L_0..L_5` & Contractive `M_0..M_4` | Passive contraction `\|\|A_tpt[n]\|\|_2 <= 1` and `k >= 0.01` independently across pre-clip `L_0..L_3` and post-`S_3` modal `L_4..L_5` (incl. `L_1..L_5.{env_w_g, env_w_k}` and `L_0..L_5.p_w_g`), contractive 4×4 `M_0..M_4` (`\|\|M_c\|\|_2 <= 1`), `log2_fc` in [-4.0, +4.0], `k` in [0.01, 8.0] | [op_n_paralru_and_polyadaa.md](../dsp/op_n_paralru_and_polyadaa.md) |
| Static Waveshaper `S_0..S_3` (`AlgADAA1(4096)` & Wavefolder) | `\|r_curr\| <= 4096.0`, `C²` wavefolder (`wf_mix` in `[0.0, 1.0]`), single-lane odd-parity `g_even`, delay-matched `lin_mix`, `b_0 = 0` `[STAB-ZERO-DC]`, `log2_drive` in [-3.0, +3.0], explicit `u16` `rect_sign_mask` | [op_n_paralru_and_polyadaa.md](../dsp/op_n_paralru_and_polyadaa.md) |
| Smooth `ParaLRU` Core (`D_0..D_3`) | C^2 quartic spline `soft_rect`, smooth `rho = 1 - alpha_atk * rcp_ge1_nr2(1 + gamma_duhem * |2*g*BP|)`, scalar contraction `J_i[n] in [(1 - rho_i[n]) * alpha_rel,i, alpha_rel,i] ⊂ [0, r_max]`, single-lane odd-parity `b_dyn` & `beta_signed`, 3 kHz zero-FDIV ZOH `log2_tau_atk`/`log2_tau_rel`, `lru_stereo_link` & `eta` in [0.0, 1.0], `gamma_duhem` in [0.0, 64.0] | [op_n_paralru_and_polyadaa.md](../dsp/op_n_paralru_and_polyadaa.md) |
| Strip-Highway Ingress, `log2_g_strip`, `G_di` & 1× `T` Reflections | `highway_intertier_gain_mod` & `highway_vt_return_mod` in `[-1.5, +1.5]` octaves; exponential `log2_g_strip[0..8]` in `[-6.0, +4.0]` oct; `G_di[0..2]` dry blend; 1× `T` reflections (`[16, 32, 48, 64]` taps at `tau >= 1.0` host frame) with per-tap gain and damping bounds | `ref[dsp.op-m.recurrence.symplectic]` |
| Crossbar Wet & `Op-P` Isolation | `crossbar_wet_mod` clamped in [-1.0, +1.0], forming `wet_scale = clamp(1.0 + mod, 0.0, 2.0)` strictly decoupled from `op_p_to_core` & `phasor_to_core` | [parametric_control_bus.md](../dsp/parametric_control_bus.md#31-operator-parameter-dispatch-matrix--sensitivity-laws) |
| Passive `Op-T` Quads (`op_t_q[0..16]`) | `\|\|M_fb\|\|_2 <= 1`, **bipolar `g_loop` in `[-0.9990, +0.9990]`** (`±0x3F7F_BE76`), causal lower-tri `M_series`, `|alpha_sum_fb| <= 0.5`, **`ramp_rate_hz` in `[-64.0, +64.0]` Hz**, **`sigma_knee` in `[1.0e-3, 4.0]` (`0x4400`, `V_ceil = 4.0`)**, `delay_oct` in [-3.0, +3.0], `lfo_rate_hz` in [0.0, 16.0], `damp_pole` in [0.0, 0.99995], `allpass_g` in [-0.75, +0.75], 0.25 samp/samp delay slew, `tau_m >= delay_floor` (`tau >= 4.0` on tier-causal `v_T -> Strip` returns, 5.0 self-feedback, 4.0 standalone) | `ref[dsp.op-t.reader.catmull-rom]`, `ref[dsp.op-t.window.partition-of-unity]`, `ref[dsp.op-t.diffuser.recurrence]`, `ref[dsp.tank.loop-saturator]` |
| Unitary Freeze (`op_t_freeze_mix`) | Effective `mu_freeze = clamp(base_freeze_mix[q] + delta, 0.0, 1.0)` with unitary `H_4(1)` `freeze_ortho_mix` (forced 1.0 under host lock) | `ref[dsp.tank.captured-freeze]` |
| `Q` (`Op-N[Pre]`) | `quantize -> ZOH`, `kappa_h` in `[0.0, 1.0]`, `gamma_bc` in `[0.0, 1.0]`, `zoh_hold_depth` in `[0.0, 0.9999]`, `beta_q` in `[0.0, 16.0]` | [op_n_paralru_and_polyadaa.md](../dsp/op_n_paralru_and_polyadaa.md) |
| `D_0` Sensing, `Slot 31 L/R` & `LFO`/`DYN_GATE` | `op_p_phasor_rate_oct` in `[-4.0, +4.0]`; `D_0` Log-Knee VCA bias in `[-5.0, +4.0]` octaves (`[-30 dB, +24 dB]`), `slot31_lr` differential stereo quadrature AM, and bounded `LFO_RATE_DELTA[0..4]`, `LFO_SKEW_DELTA[0..4]`, `DYN_GATE_CH[0..12]` | [router_and_crossbar_topology.md](../dsp/router_and_crossbar_topology.md) |

### 1.2 Phase 2 — During-Training Stop-Gradient Corner Barrier & Periodic Rail-Lockup Check

#### Stop-Gradient Corner Barrier Loss

`r[train.audit.phase2.corner-barrier]`

During per-setting optimization and `AFARS` spline assembly, the solver enforces corner stability via the Bernstein convex-box envelope across all active tier-sorted targets (`0..128`), dense `z_head[0..8]`, and every active strip lane: $r_{\text{worst}} \in [0.0, 0.9995]$, $|g_{\text{loop}}| \in [0.0, 0.9990]$, $|a_{\text{diff}}| \le 0.75$, and causal delay floor $\tau_{\min} \ge \tau_{\text{floor}}$ (4.0 on `v_T -> Strip` returns, 5.0 self-feedback, 1.0 on 1× T reflections), certifying universal compliance across the 18-archetype suite (`REQ-1.9`).

The barrier concurrently enforces Fritsch–Carlson monotone slope limits on 1D Hermite knots (eliminating inter-knot Runge overshoot) and boundary window clamping when active, keeping ramp rate in [-64.0, +64.0] Hz, `sigma_knee` <= 4.0 (0x4400, ceiling 4.0), spectral loop feedback norm <= 1, pitch-down loop gain <= 0x3F7F_BE76, `Q` hold depth in [0.0, 0.9999] with `kappa_h` in [0.0, 1.0], phasor octave rate in [-4.0, +4.0], and `D_0` Log-Knee VCA bounds in [-5.0, +4.0] octaves.

Non-finite values incur penalty $10^6$ and infeasible regions add quadratic penalty $10^4 + 10^5 \sum (\text{violation})^2$, paired with smooth logarithmic barrier margins using a 1e-7 floor:

$$\mathcal{L}_{\text{barrier}} = \lambda_{\text{bar}} \sum_{(\mathbf{u}_c, \mathbf{s}_c) \in \mathcal{V}_{\text{corners}}} \mathrm{relu}\Big(\mathrm{sg}\big(\boldsymbol{\theta}_{\text{main}}(\mathbf{u}_c, \mathbf{s}_c)\big) + \Delta\boldsymbol{\theta}_{\text{clique}}(\mathbf{u}_c, \mathbf{s}_c) - \boldsymbol{\theta}_{\text{safe}}\Big)^2$$
$$\mathcal{L}_{\text{phys}} = -10^{-4}\left[\ln\left(\min\Big(1, \frac{\max(0.9995 - r_w, 10^{-7})}{0.01}\Big)\right) + \ln\left(\min\Big(1, \frac{\max(0.9990 - |g_{\text{loop}}|, 10^{-7})}{0.01}\Big)\right) + \ln\left(\min\Big(1, \frac{\max(0.75 - |a_{\text{diff}}|, 10^{-7})}{0.05}\Big)\right) + \ln\left(\min\Big(1, \max(\tau_{\min} - \tau_{\text{floor}}, 10^{-7})\Big)\right)\right]$$

#### `[CLAMP-RAIL]` — Periodic Dynamic State & Rail Audit

`r[train.audit.phase2.clamp-rail]`

Periodically during training, `[CLAMP-RAIL]` feeds the differential stereo stimulus `[+x[n], -x[n]]` over 2,048 samples without gradient tracking using `eff_drive = clamp(d_corner, 0.1, 64.0)` and $x[n] = 0.85 \cdot \mathrm{clamp}(d_{\text{corner}}, 0.1, 64.0) \cdot (\sin(0.06544985 n) + 0.35\cos(0.21991149 n))$ across active `AFARS` targets (`slot31_lr`, `log2_g_strip`, `op_t_q`, and strip cells), verifying three runtime safety invariants:

Each sample `n` increments `sat_hits` whenever any active core pre-activation satisfies `|u_nl| >= 8.0` or stereo output magnitude satisfies `|y_c[n]| >= 25.0`. The rail check flags saturation and emits `safe_scale = clamp(2.0 / max(eff_drive, 2.0), 0.05, 1.0)` whenever `sat_hits / 2048 > 0.95` (`SAT_OCCUPANCY_LIMIT`), any sample is non-finite, or `max_n |y_c[n]| > 100.0`.

| Dynamic Rail Check | Verified Contraction & Saturation Invariant |
| :--- | :--- |
| Seven-Atom Strip Core (`[L -> M -> D -> S] × 4 + [L_4 -> M_4 -> L_5]`) | Passive ZDF `TPT-SVF` (`\|\|A_tpt\|\|_2 <= 1`, `k >= 0.01`, zero overflow), contractive 4×4 `M_0..M_4`, smooth `C²` `soft_rect` `ParaLRU` contraction (`J_i in [(1 - rho_i) * alpha_rel, alpha_rel] ⊂ [0, r_max]`), bidirectional 0-FDIV `UnifiedLogKneeVca`, `AlgADAA1(4096, NR3)`, `C²` wavefolder, and `b_0 = 0` `[STAB-ZERO-DC]` |
| Unified 1× `Op-T` Quads, Reflections & FDN | Passive `Op-T` feedback (`\|\|M_fb\|\|_2 <= 1`, `|g_loop| <= 0.9990`, causal lower-tri `M_series`, ±64 Hz ramp, unified `sigma_knee <= 4.0` `0x4400`, `V_ceil = 4.0`), boundary window clamp `mu_win_k`, continuous unitary `mu_freeze in [0, 1]`, `[16, 32, 48, 64]` damped 1× reflections (`tau >= 1.0`), and finite envelopes <= 100.0 |
| `D_0`, `Q` & Saturation | Bounded `zoh_hold_depth in [0.0, 0.9999]` & `kappa_h in [0.0, 1.0]`, `op_p_phasor_rate_oct in [-4.0, +4.0]`, `D_0` Log-Knee VCA (`[-5.0, +4.0]` octaves), `slot31_lr` quadrature AM, and occupancy check (`\|u_nl\| >= 8.0` or `\|y_c[n]\| >= 25.0` -> `sat_hits / 2048 > 0.95` emits `safe_scale` per `ref[dsp.op-n.polyadaa.clamp]`) |

### 1.3 Phase 3 — Post-Training & Post-Assembly Export Certification Audit

#### `[CLAMP-DYNAMIC]` — Combined Knob + Learned LFO/Envelope Excursion Clamp

`r[train.audit.phase3.clamp-dynamic]`

Phase 3 bounds worst-case joint switch, 1D spline, clique, and 12-channel dynamic excursions across all active tier-sorted `AFARS` targets (`0..tier_target_end[active_tier]`) and dense `z_head[0..8]` in under 1.5 µs so strip modal poles stay passive (`k >= 0.01`, `||A_tpt||_2 <= 1`), reflection damping poles stay contractive (`<= 0.9995`), and causal delays stay at least $\tau_{\text{floor}}$ samples (4.0 on `v_T -> Strip` returns, 5.0 self-feedback, 1.0 on 1× T reflections):

Over the highest compiled tier, Phase 3 evaluates exact static AFARS Bernstein + octant + switch envelopes $[L_m^{\text{stat}}, U_m^{\text{stat}}]$ (enumerating active switch tuples under `ConditionalClampRule` effective bounds when $|\mathcal{S}| \le 36$ ) plus the L1 dynamic excursion envelope $\delta_m = \sum_{e:\text{slot}(e)=m} |w_e| (|w_{\text{dyn-base},c(e)}| + U_{\text{gate},c(e)}^{\text{stat}}) m_{\max,c(e)}$:

Here `w_e` spans all active sparse `dyn_terms` edges onto physical targets (including delay shifts up to ±240,000.0 samples at 48 kHz) and `dyn_z_head_fp16`, with $\mathbf{m}_{\max} = [1 + |\beta_0|, 1, 1 + |\beta_1|, 1, 1 + |\beta_2|, 1, 1 + |\beta_3|, 1, \tilde{e}_{\max,0}, \tilde{e}_{\max,1}, \tilde{e}_{\max,2}, \tilde{e}_{\max,3}]^\top$, where each $\beta_j$ includes its worst-case static `LFO_SKEW_DELTA[j]` bound and each `D_0` Padé envelope channel satisfies $\tilde{e}_{\max,b} = 4.0 \cdot \mathrm{recip}(1.0 + 4.0 d_{\text{env},b})$ for $d_{\text{env},b} \ge 0$ and $e_b \in [0, 4.0]$ (`CONTROL_BUS_ENV_MAX = 4.0`).

With static-plus-dynamic worst-case target intervals $[\Delta_m^{\min}, \Delta_m^{\max}] = [L_m^{\text{stat}} - \delta_m, U_m^{\text{stat}} + \delta_m]$, every strip filter, quad delay, feedback loop, and diffuser must satisfy:

$$k_{\mathrm{base},s} + \Delta_{k,s}^{\min} \ge 0.01, \qquad d_{\mathrm{base},q} + \Delta_{\mathrm{damp},q}^{\max} \le 0.99995, \qquad \max\big(|g_{\mathrm{base},q} + \Delta_{g,q}^{\min}|,\ |g_{\mathrm{base},q} + \Delta_{g,q}^{\max}|\big) \le 0.9990$$
$$\tau_{q,l,\min} = D_{q,l} \cdot 2^{\mathrm{oct}_{q}^{\min}} + \Delta_{\mathrm{delay},q}^{\min} - |d_{\mathrm{lfo},q,l}| \cdot 2^{s_{\mathrm{lfo},q}^{\max}} - 0.5 |S_{\mathrm{span},q,l}^{\max}| \ge \tau_{\mathrm{floor}}, \qquad \max\big(|a_{\mathrm{base},q,k} + \Delta_{a,q}^{\min}|,\ |a_{\mathrm{base},q,k} + \Delta_{a,q}^{\max}|\big) \le 0.75$$

Here $d_{\mathrm{base},q}$, $g_{\mathrm{base},q}$, $D_{q,l}$, $d_{\mathrm{lfo},q,l}$, $S_{\mathrm{span},q,l}^{\max}$, and $a_{\mathrm{base},q,k}$ denote `base_damp_pole`, `base_tank_g_loop`, `delay_samples` (up to 240,000.0 samples = 5.0 s at 48 kHz), `fp16_to_f32(lfo_depths_fp16)`, modulatable `ramp_spans_samples` (clamped at 48,000.0 samples via `ramp_span_scale[q]`), and `fp16_to_f32(allpass_g_fp16)`.

Phase 3 also verifies `||M_fb||_2 <= 1`, causal lower-triangular `M_series`, boundary window clamping $\mu_{\text{win},k}$ with `ramp_rate_hz` in [-64.0, +64.0] Hz, pitch-down loop gain <= `0x3F7F_BE76`, `sigma_knee` <= 4.0 (0x4400, ceiling 4.0), and `mu_freeze` in [0.0, 1.0].

It simultaneously verifies Q `zoh_hold_depth` in [0.0, 0.9999] (`rho_zoh` in [1e-4, 1.0]) and `kappa_h` in [0.0, 1.0], `op_p_phasor_rate_oct` in [-4.0, +4.0], and D_0 Log-Knee VCA bounds ([-5.0, +4.0] octaves). Coupled strip `L_0..L_5` biquad poles (including `[L_4 -> M_4 -> L_5]`) remain unconditionally passive (`k >= 0.01`, `ref[dsp.op-m.kautz.radial-gate]`, [op_m_modal_kautz.md](../dsp/op_m_modal_kautz.md)).

#### `[CLAMP-HEAD-GAIN]` — Post-Assembly Direct-Register Mid/Side Spectral Gain Clamp

`r[train.audit.phase3.clamp-head-gain]`

Phase 3 evaluates the active tier's rendered L/R frequency response, binary32 `W_ro[28]` + `W_ro_head[8][2][28]`, exponential `log2_g_strip`, dry blend G_di, and `slot31_lr` stereo AM gain over permitted head-control domains (`ref[dsp.head.mid-side-factorization]`). Whenever gain exceeds +6.0 dB (`MAX_GAIN_6DB_LIN = 1.9952623`), it scales readout using idempotent target `MAX_GAIN_IDEMPOTENT = 1.9952583` (~33 ULPs inside +6.0 dB) while preserving Arena 0 descriptors (`ref[dsp.ctrl.op-n.trust-clip]`).

#### `[NUMERIC-ENVELOPE]` — Finite-Precision Operating Range Certification

`r[train.audit.phase3.numeric-envelope]`

Phase 3 certifies an unclipped ±100.0 (+40 dBFS peak) operating envelope simultaneously across all active audio inputs and `LinearReadout` outputs (REQ-7.1, `ref[arch.fp.range-saturation]`), evaluating 256 zero-input settling frames per extreme valid knob corner against `[STAB-ZERO-DC]` (`<= 1e-5`, `ref[container.proj.wght-and-export]`) and contracting offending bias excursions along `[CLAMP-STABILITY]` (failing closed if unrecoverable).

Passive `TPT-SVF` and smooth `ParaLRU` states stay strictly bounded, while `Op-T` half-precision delay writes remain within ±65,504.0 (or bounded finite binary32 in optional cold `ext_lines`) with zero representational saturation ([sona_architecture.md](../architecture/sona_architecture.md#finite-precision-range-and-saturation-policy)).

Serializing descriptors strictly satisfies the 3-slot inline `cond_rules` ceiling (`reserved_cond_zero == 0`), emitting the unified Arena 0 AFARS control table inside Layer-0 `.dnam-bin` and `.dnam` containers (`cext_len == 0`).

---

## 2. Consolidated Post-Training Audit, `PAFA` (`uatt_jnd`) & Stem Prescription Report

`r[train.audit.report.prescription]`

To identify high-uncertainty unobserved 1D intervals, switch strata, and multi-knob interactions without rendering audio, the deterministic PRNG-free host binary64 Pullback Alias-Aware Functional-ANOVA Acquisition (`PAFA`) engine executes in under 1.5 ms at P = 16 whenever varying controls satisfy `P_var >= 1` (`REQ-1.6`).

`PAFA` consumes packed 7,104 B `"GRAS"` pullback capsules directly across all active unaliased targets $D \le 128$ plus dense `z_head[0..8]` without coordinate aliasing. Because each row of `pullback_b_factors` encodes the root UATT gradient scaled by inverse Ultra-tier JND tolerances, its quadratic form evaluates natively in perceptual Ultra-tier `uatt_jnd` units where 1.00 equals one Ultra JND threshold.

For each enabled `"GRAS"` record $w \in \lbrace 1, \dots, W \rbrace$ at pose $x_w = (\mathbf{s}_w, \mathbf{u}_w)$ , `PAFA` forms the unaliased sensitivity vector $\mathbf{m}_w \in \mathbb{R}_{\ge 0}^{D+8}$ and evaluates Gaussian-Hamming Nadaraya–Watson audibility $\hat{\mathbf{m}}(x)$ with kernel scales $\ell_u = 0.55$ and $\gamma_s = 1.0$ alongside the operator non-commutativity heredity prior $\tau_{pq}^2$ :

$$m_{w, i} = \max\left(d_{w, i}, \sum_{r=0}^{\text{rank}_w - 1} B_{w, r, i}^2\right), \qquad m_{w, D+h} = \sum_{s=0}^{S_{\text{tier}}-1} p_{z, w, s, h}, \qquad \hat{\mathbf{m}}(x) = \frac{\sum_{w=1}^W w_{\text{stem}, w} K(x, x_w) \mathbf{m}_w}{\sum_{w=1}^W w_{\text{stem}, w} K(x, x_w)}$$

$$\tau_{pq}^2 = \eta_{\text{nl}} \sum_{u \in \mathcal{U}_{\text{nl}}} \sqrt{E_{p, u} E_{q, u}} + \eta_{\text{gn}} \frac{1}{W} \sum_{w=1}^W \lvert \mathbf{g}_{p, w}^\top \mathbf{g}_{q, w} \rvert + \tau_{\text{floor}}^2, \qquad \tau_{pqr}^2 = \eta_3 (\tau_{pq}^2 \tau_{qr}^2 \tau_{pr}^2)^{1/3}$$

`PAFA` decomposes predicted perceptual uncertainty $\hat{\varepsilon}_{\text{UATT}}(x)$ in `uatt_jnd` into three orthogonal terms combining primary Helmert-ANOVA epistemic variance, DuMouchel–Jones alias-orthogonalized potential-interaction uncertainty accelerated via precomputed $M_{\text{prim}} \times M_{\text{prim}}$ $\mathbf{Q}_{\text{alias}} = \sum_c w_c \mathbf{a}_c \mathbf{a}_c^\top$ with alias weights $w_c = \tau_c^2 / (1 + \gamma_{\text{info}} \tilde{I}_c)$ , and empirical local `"GRAS"` underfit cusp energy:

$$\hat{\varepsilon}_{\text{UATT}}(x) = \sqrt{\varepsilon_{\text{prim}}^2(x) + \varepsilon_{\text{pot}}^2(x) + \varepsilon_{\text{cusp}}^2(x)}, \qquad \varepsilon_{\text{prim}}^2(x) = \sigma_{\text{base}}^2(x) \Vert \mathbf{L}_{\text{prim}}^{-1} \boldsymbol{\psi}_{\text{prim}}(x) \Vert_2^2$$

$$\mathbf{a}_c = (\mathbf{L}_{\text{prim}}^\top)^{-1} \mathbf{L}_{\text{prim}}^{-1} (\mathbf{\Psi}_{\text{prim}}^\top \mathbf{W}_\pi \boldsymbol{\phi}_c), \qquad \varepsilon_{\text{pot}}^2(x) = s_{\text{aud}}(x) \sum_{c \in \mathcal{C}_{\text{pot}}} \frac{\tau_c^2}{1 + \gamma_{\text{info}} \tilde{I}_c} \big(\phi_c(x) - \boldsymbol{\psi}_{\text{prim}}(x)^\top \mathbf{a}_c\big)^2$$

$$\varepsilon_{\text{cusp}}^2(x) = \frac{d_\infty(x)^2}{d_\infty(x)^2 + \ell_0^2} \frac{\sum_{w=1}^W K(x, x_w) e_{\text{fit}, w}^2}{\sum_{w=1}^W K(x, x_w)}, \qquad e_{\text{fit}, w}^2 = \max\Big(0, 2 E_{\text{UATT}, w}\big(\boldsymbol{\vartheta}_{\text{AFARS}}(x_w) - \hat{\boldsymbol{\vartheta}}_w\big) - \varepsilon_{\text{floor}}^2\Big)$$

| `PAFA` Specification Rule | Deterministic Clean-Room Definition |
| :--- | :--- |
| **Varying Controls (`P_var >= 1`)** | Ordered `0..P_var` strictly ascending by `ControlDescriptorJson.id` (`control_id`); includes `"range"` controls with `safe_max - safe_min > 1e-6` and `"switch"` controls with `K_c >= 2` active options |
| **Riemannian Audibility `m_hat(x)`** | Interpolates per-record unaliased sensitivities across all `D <= 128` targets + `z_head[0..8]` via Gaussian-Hamming kernel (`l_u = 0.55`, `gamma_s = 1.0`); normalized audibility `s_aud(x)` collapses toward 0 on muted or dry-bypassed boundaries so silent rails never receive probes |
| **Operator Non-Commutativity Heredity Prior** | Partitions active targets into nonlinear causal subunits (`Strip 0..7` core `{L_0..3, M_0..3, D_0..3, S_0..3}`, modal `{L_4..5, M_4}`, `Op-T` Quads, pooled `Q`/`P`) vs post-core linear scaling (`G_di`, linear readout, 1× `T` reflections); derives `tau_pq^2` and top-6 `tau_pqr^2` from excursion energy `E_{p,u}` and rank-`r` pullback actions `g_{p,w} = B_w Delta_theta_p` with zero control-name inspection (`REQ-1.6`) |
| **Alias-Aware DuMouchel–Jones Term (`Q_alias`)** | Projects candidate 2D quadrant, top-6 3D octant, and `cond_sw` bases `phi_c` off the orthonormal Helmert primary matrix `Psi_prim` (`M_prim <= 85`, `uplo = 'U'` binary64 Cholesky `L_prim`) to form Box–Draper alias vectors `a_c`, orthogonal information `I_tilde_c`, and precomputed `M_prim × M_prim` `Q_alias = sum_c w_c a_c a_c^T` for sub-1.5 ms evaluation at `P = 16`; unmeasured octants and confounded diagonal sweeps yield `I_tilde_c ~ 0` and trigger off-axis probes |
| **Open-Loop Isotropic Prior Mode** | When invoked before audio solve inside the hub-free capture planner without `"GRAS"` capsules, evaluates the identical primary + alias-orthogonalized equations under unit isotropic audibility `s_aud = 1.0`, uniform heredity priors, and `e_cusp = 0.0` |
| **Candidate Set, Pivot Anchoring & Exclusions** | Evaluates interior octants `{-0.75, +0.75}` alongside `{safe_min, u_pivot, safe_max}` across active switch strata (`P_var == 1` bisection, `P_var <= 4` full/pair+triple grid, `P_var > 4` union of 1D midpoints, all 2D pairs, and top-6 `tau_pqr^2` triples) with uninvolved companion controls anchored at active `ReferencePivot` `(s⋆, u⋆)` clamped to `conditional_bounds`. Excludes candidates violating (a) `d_inf <= 1e-3` to any captured or selected row, (b) `ControlDescriptorJson.conditional_bounds`, or (c) static Arena 0 `AFARS` physical intervals (§1.1) and `[CLAMP-DYNAMIC]` 48 kHz bounds (§1.3) |
| **Sequential Schur Downdate & JND Stop Gate** | Selects up to `K <= 3` vault prescriptions (or `K <= 2` active planner probes) greedily, halting immediately when `max_x eps_UATT(x) < 0.15` `uatt_jnd`. After each pick `x^(k)`, applies a rank-1 Schur/Woodbury update to `G_prim`, increments `I_tilde_c` by `pi_bar * phi_tilde_c(x^(k))^2`, and appends `x^(k)` to the exclusion set for mutually orthogonal batch picks |
| **Total Order & `audit_report.prescriptions`** | Surviving candidates (`uatt_jnd >= 0.15`) sort descending by `round(uatt_jnd * 1e6)` with symmetric half-away-from-zero rounding and ascending lexicographic tie-break on quantized tuples (`round(v * 1e4)` or `active_opt * 10,000`). Appends exact strings `"[AFARS-PROBE] Probe (<id>=<val>, ...) (uatt_jnd=<x.xxxx>)"` listing every control departing from `DefaultOrigin` `(s₀, u₀)` (`Delta_default > 1e-6`) in ascending `ControlDescriptorJson.id` order (4-decimal IEEE-754 binary64 RNE, `-0.0000 -> 0.0000`, single-quoted switch options, `", "` separators) |

```text
================================================================================
DNAM v5.0 (SONA) TRAINING COMPLETE — EXPORTED: model.dnam | project.dnam-proj
================================================================================
Active Control Clamps Applied (4):
  1. [CLAMP-RANGE]     'gain': Clamped declared [0.0, 10.0] -> safe [2.0, 8.0]
                       -> Prescription: Add stems at gain=0.0 and gain=10.0
  2. [CLAMP-SWITCH]    'boost': Disabled unobserved option ['ultra'] (active: ['off', 'on'])
                       -> Prescription: Add >= 1 stem with boost='ultra'
  3. [CLAMP-STABILITY] 'feedback': Clamped <= 9.37 when boost='on' (||M_fb||_2 <= 1, |g_loop| <= 0.9990)
                       -> Prescription: Add corner stem (feedback=10.0, boost='on')
  4. [CLAMP-DYNAMIC]   'delay_ms': Tightened min 0.00 -> 0.88 (v_T -> Strip tau >= 4.0, self-FB tau_min = 5.0 samp)

PAFA Probe Recommendations (1):
  1. [AFARS-PROBE] Probe (feedback=8.5000, gain=8.0000, tone=1.0000) (uatt_jnd=0.4120)

Refine non-destructively in the Capture Vault by adding these stems to project.dnam-proj.
================================================================================
```
