---
id: spec.dsp.op-n
title: "Op-N: Contractive ParaLRU, Divided-Difference PolyADAA1, Wavefolder & Bitcrusher"
status: canonical
version: "5.0.0"
domain: dsp
rule_prefixes:
  - "r[dsp.op-n."
requirements:
  - REQ-1.1
  - REQ-1.9
  - REQ-6.2
  - REQ-7.1
  - REQ-7.2
  - REQ-8.5
adrs:
  - ADR-0019
  - ADR-0022
  - ADR-0026
  - ADR-0030
---

# Op-N: Dynamic Atom `D_c`, Waveshaper `S_c`, `AlgADAA1(4096)` & Pooled `Q`

This specification defines the nonlinear and dynamic stream atoms (`D_c` and `S_c`) together with pooled quantizer bus Q and ControlBus algebraic primitives for Dynamic Neural Audio Modeler (DNAM) SONA v5.0 ([sona_architecture.md](../architecture/sona_architecture.md), [REQ-1.1, REQ-6.2](../../requirements/system_goals_and_requirements.md), [ADR-0019](../../adr/0019-simd-kernel-architecture-and-realtime-execution-optimizations.md), [ADR-0022](../../adr/0022-sona-state-space-operator-and-webgpu-architecture.md), [ADR-0026](../../adr/0026-core-only-multirate-offline-and-crossbar-latency-invariance.md), [ADR-0030](../../adr/0030-sona-v5-seven-atom-interleaved-architecture.md)), covering four interlocking primitives:

1. CoreOversampler (`HB31_LIVE`/`DECIM47_LIVE` 2×, Master 4× `DECIM63_MASTER` + Box2, 1× `SHARP3`) and homogeneous `[L -> M -> D -> S] × 4 + [L_4 -> M_4 -> L_5]` strips at 1, 2, 4, or 8 strips (28 features/strip).
2. Per-cell dynamic atom D_c: branchless C² asymmetric ParaLRU (`tau_atk_inv_hz`, `tau_rel_inv_hz`), `stereo_link`, 0-FDIV `UnifiedLogKneeVca`, P -> D AM, `b_dyn * e`, causal e_c -> L_{c+1}, and stereo D_0 -> q_env.
3. Waveshaper S_c: demagnetized Stop/Play-ADAA1 hysteresis (`hyst_rho_fp16`, `hyst_eta_fp16`), clamped `AlgADAA1(4096, NR3)` with GL/Möbius adjoints, C² wavefolder (`wf_mix`), zero-DC g_even, delay-matched `lin_mix`, and rect_sign_mask.
4. Pooled bus Q (36 B shared once pre-core and post-core at 1× host rate: 4-FMA Hermite quantizer + `Q0.32` wrap ZOH) and unified Arena 0 AFARS control table (11,968 B) algebraic basis.

---

## 1. Pure-`f32` Divided-Difference `PolyADAA1` & Antialiased Activations

### 1.1 Pre-Activation Clamping, Core Sag Scaling & Standalone Reference

`r[dsp.op-n.polyadaa.clamp]`

Inside every SONA v5.0 strip cell, linear signal paths clamp only at the ±1e9 safety boundary (`REQ-7.1`, `REQ-7.2`). Saturator S_c clamps `r_curr = clamp(drive * d_c, -4096.0, +4096.0)` (`MAX_ALG_R = 4096.0`, where 4096³ = 6.87e10 << 3.40e38), applies optional demagnetized Stop/Play-ADAA1 hysteresis (`hyst_rho_fp16`, `hyst_eta_fp16`) to form `r_eff`, and stores `adaa_prev` after clamping to prevent binary32 overflow under ±1e9 inputs.

Per-cell dynamic atom `D_c` provides bidirectional 0-FDIV `UnifiedLogKneeVca` gain control (compression `slope > 0` and downward expansion/gating `slope < 0`), `P -> D` carrier AM/ring-mod, and zero-at-silence dynamic bias `b_dyn * e_c` ahead of `S_c`.

Lane polarity uses explicit `u16` `rect_sign_mask` (+1.0 / -1.0, never -0.0 in `f32`), emitting canonical +0.0 (`0x0000_0000`) whenever $\max(|r_{n-1}|, |r_n|) \le 0.0$.

| Evaluation Context | Pre-Activation Drive Formula | Parameter Domains & Scaling Semantics |
| :--- | :--- | :--- |
| SONA Strip `S_c` (`Play-ADAA1` + `AlgADAA1(0.5)`) | `r_n = clamp(drive * d_c, -4096.0, +4096.0)`, `r_eff = fma(eta, p - r_n, r_n)` | `drive` in `[-32.0, 32.0]`, `rho` in `{0} U [0.02, 4.0]`, `eta` in `[0.0, 0.85]`, zero static bias `b_0 == 0` (`[STAB-ZERO-DC]`) |
| Standalone Reference (`PolyADAA1`) | Pre-clamp endpoints `bar_r = clamp(r_n, -1.0, +1.0)` | Drive `(2 / 3) * d` pre-multiplied upstream; standalone 1× kernels evaluate piecewise polynomial ADAA1 directly |

### 1.2 Pure-`f32` Division-Free Primitives & Midpoint Factorization

`r[dsp.op-n.polyadaa.midpoint]`

To guarantee 0.000000 ULP parity across same-FMA-class CPU backends (and across all CPU backends on explicitly unfused `FP_CONTRACT OFF` paths) plus `<= 1.5` ULP/step agreement between hardware-FMA and non-FMA CPU or 32-bit GPU targets ([sona_architecture.md §1.5.3](../architecture/sona_architecture.md#153-single-library-per-architecture-runtime-simd-dispatch--0000000-ulp-parity)), all nonlinear and transcendental helpers execute in pure IEEE-754 `binary32` without `FDIV`, `FSQRT`, or external math libraries.

At every recursive state write across `TPT-SVF`, `ParaLRU`, `Op-P` filters, Kautz banks, and `Op-T` diffusers, recursive state subnormal flushing clears IEEE-754 subnormals (`(bits & 0x7F80_0000) == 0`) via `bits & 0x8000_0000`, while zero-equilibrium nonlinear outputs emit canonical +0.0 (`0x0000_0000`).

For division-free Newton-Raphson reciprocals (`rcp_pos_nr2`, 3-step, >= 1.0 fast path `rcp_ge1_nr2`, and batched 4-pair evaluation), inputs clamp at $d_{\text{safe}} = \max(d, 10^{-6})$ except when $d \ge 1.0$ holds structurally under `rcp_ge1_nr2`.

Letting `bits(x)` denote the 32-bit unsigned IEEE-754 bit pattern of `x`, seeding `y_0` from `0x7EF3_11C3 - bits(d_safe)` (`IEEE754_F32_RCP_SEED`) and running two FMA steps yields relative error below $3.5 \times 10^{-6}$, while three steps yield sub-1-ULP accuracy:

$$y_{k+1} = y_k + y_k (1 - d_{\text{safe}} y_k) = \mathrm{fma}\big(y_k, \mathrm{fma}(-d_{\text{safe}}, y_k, 1.0), y_k\big)$$

Inverse square roots (2-step and 3-step Newton-Raphson) clamp inputs at $d_{\text{safe}} = \max(d, 10^{-12})$, form $h = 0.5 d_{\text{safe}}$, seed `y_0` from `0x5F37_59DF - (bits(d_safe) >> 1)` (`IEEE754_F32_RSQRT_SEED`, or `0x5FE6_EB50_C7B5_37A9` offline in `f64`), and run two or three refinement steps:

$$y_{k+1} = y_k \cdot \big(1.5 - h \cdot y_k^2\big)$$

Vector SIMD `rsqrt_pos_nr2` / `rsqrt_pos_nr3` steps evaluate `y = y * (1.5).fms(h, y * y)` (`acc.fms(a, b) = fma(-a, b, acc)`), whereas host standalone `rsqrt_nr2_pair_f32` evaluates unfused `y * (1.5 - h * (y * y))` under `FP_CONTRACT OFF`.

Clamped base-2 exponential scaling uses one canonical degree-5 minimax Horner decomposition across both octave/filter modulations (`exp2_clamped5` on `[-5.0, +5.0]`) and wide quantizer scaling (`exp2_clamped16` on `[-16.0, +16.0]`):

| Kernel Operation | Input Clamp | Exponent Split & Bit Injection | Degree-5 Minimax Horner Coefficients (`f32` Hex) |
| :--- | :--- | :--- | :--- |
| `exp2_clamped5` (Octave / Filter) | `[-5.0, +5.0]` | Nearest int `k = round_ties_even(clamp(x, -5.0, +5.0))` via `BIASED_INT_MAGIC_F32 = 0x4B40_0000`, `f = x - k` in `[-0.5, +0.5]`, scale `(k + 127) << 23` | 1.0 (`0x3F80_0000`), `LN_2 = 0.6931471824645996` (`0x3F31_7218`), `EXP2_C2 = 0.24022109` (`0x3E75_FC84`), `EXP2_C3 = 0.05550411` (`0x3D63_5847`), `EXP2_C4 = 0.009675892` (`0x3C1E_87A2`), `EXP2_C5 = 0.0013333558` (`0x3AAE_C3FF`) |
| `exp2_clamped16` (`Op-N[Pre]` Scale / Step) | `[-16.0, +16.0]` | Same nearest-int split `k = round_ties_even(clamp(x, -16.0, +16.0))` via `BIASED_INT_MAGIC_F32 = 0x4B40_0000`, `f = x - k` in `[-0.5, +0.5]`, scale `(k + 127) << 23` | Exact same 6 degree-5 minimax Horner `f32` coefficients above (`0x3F80_0000` through `0x3AAE_C3FF`) |
| `fast_log2_f32` (Log-Knee VCA) | Positive finite `f32` (`x > 0`) | Exponent `E` + normalized mantissa `m in [1, 2)` split (`log2(1 + f)` via degree-4 minimax polynomial) | 0.0079 oct (0.047 dB) max error across full dynamic range; zero `FDIV`, `FSQRT`, or `libm` |

Software `fp16` serialization extracts sign `(bits >> 16) & 0x8000`, exponent `(bits >> 23) & 0xFF`, and mantissa `bits & 0x007F_FFFF` strictly via `u32` bit manipulation without clamping infinity or NaN prior to classification (`new_exp = exp - 112`):

| IEEE-754 Class | Encode Condition (`f32` -> `u16`) | Encoded `u16` Bit Pattern | Decode (`fp16` -> `f32`) |
| :--- | :--- | :--- | :--- |
| 1. Infinity | `exp == 0xFF && mant == 0` | `sign \| 0x7C00` | `(sign << 16) \| 0x7F80_0000` |
| 2. Payload `NaN` | `exp == 0xFF && mant != 0` | `sign \| 0x7C00 \| max(mant >> 13, 1)` | `(sign << 16) \| 0x7F80_0000 \| (mant16 << 13)` |
| 3. Overflow | `new_exp >= 31` or RNE carry into exponent 31 | Saturate to `sign \| 0x7BFF` (±65,504.0) | Normal exponent 30 decode (±65,504.0) |
| 4. Zero / Tiny | `new_exp < -10` (magnitude below 2^-25) | `sign` (signed ±0.0) | `sign << 16` |
| 5. Subnormal | `-10 <= new_exp <= 0` | Shift `0x0080_0000 \| mant` right by `14 - new_exp` with ties-to-even | Normalize leading `mant16` bit into `binary32` |
| 6. Normal | `1 <= new_exp <= 30` | `(new_exp << 10) \| rounded(mant >> 13)`; overflow saturates to `sign \| 0x7BFF` | `(sign << 16) \| ((exp16 + 112) << 23) \| (mant16 << 13)` |

Inside strip saturators S_c, clamped `AlgADAA1(0.5)` evaluates $f(r) = r / \sqrt{1 + r^2}$ over clamped endpoints $r_p, r_n \in [-4096.0, +4096.0]$ using 3-step Newton-Raphson NR3 primitives (`rsqrt_pos_nr3` and `rcp_ge1_nr3`). Precomputation forms `q_k = 1 + r_k^2`, `inv_s_k = rsqrt_pos_nr3(q_k)`, `s_k = q_k * inv_s_k`, `t_k = r_k^2 * rcp_ge1_nr3(s_k + 1)`, and `inv_sum = rcp_ge1_nr3(s_n + s_p)`.

`AlgADAA1(0.5)` `A_even` natively spans [0.0, 1.0] directly without a runtime 4.0× scale factor, yielding 16× tighter `w_even` conditioning (max odd err <= 7.59e-8, max even err <= 1.79e-7 across [-1e9, +1e9]), while standalone reference `PolyADAA1` `A_even` spans [0.0, 0.25] with 4.0× normalization:

$$\mathcal{A}_{\text{odd}}^{\text{alg}}(r_p, r_n) = (r_n + r_p) \mathrm{invsum} \cdot \big(1.0 + 0.5 \mathrm{invs}_n \mathrm{invs}_p\big)$$
$$\mathcal{A}_{\text{even}}^{\text{alg}}(r_p, r_n) = \mathrm{clamp}\Big(\big(2(t_n + t_p) + (t_n + t_p)^2 + t_n t_p (1 + t_n + t_p) + r_n r_p\big) \mathrm{invsum} \mathrm{invs}_n \mathrm{invs}_p, 0.0, 1.0\Big)$$

For standalone 1× reference kernels, `PolyADAA1` evaluates four interior FMAs (five including rail-crossing) over pre-clamped endpoints $u_n, u_{n-1} \in [-1, 1]$ using midpoint $m_n = \frac{1}{2}(u_n + u_{n-1})$ and half-difference $d_n = \frac{1}{2}(u_n - u_{n-1})$:

$$\mathcal{A}_{\text{odd}}[n] = m_n \Big(1.5 - 0.5\big(m_n^2 + d_n^2\big)\Big), \qquad \mathcal{A}_{\text{even}}[n] = \left(m_n^2 + \frac{1}{3}d_n^2\right) - \left(m_n^4 + 2 m_n^2 d_n^2 + \frac{1}{5}d_n^4\right)$$

```text
// Exact PolyADAA1 Interior & Rail-Crossing SIMD Evaluation (acc.fma(a,b) = fma(a,b,acc), acc.fms(a,b) = fma(-a,b,acc))
m2 = m * m; d2 = d * d; m4 = m2 * m2; d4 = d2 * d2
raw_odd    = m * (1.5).fms(0.5, m2 + d2)                   // canonical +0.0 when max(|u_prev|, |u_curr|) <= 0.0
lin_even   = m2.fma(1.0 / 3.0, d2)                         // 1/3 = 0x3EAA_AAAB
quar_even  = (m4.fma(2.0 * m2, d2)).fma(1.0 / 5.0, d4)     // 1/5 = 0x3E4C_CCCD
raw_even   = lin_even - quar_even                          // canonical +0.0 when max(|u_prev|, |u_curr|) <= 0.0
```

When $r_n = r_{n-1} = u \in [-1, 1]$, $d_n = 0$ and these collapse to $g_{\mathrm{odd}}(u) = 1.5u - 0.5u^3$ and $g_{\mathrm{even}}(u) = u^2 - u^4$ with zero derivative at the rails, $g_{\mathrm{odd}}'(\pm 1) = 0$. Offline Padé-[5/4] reference constants $(n_1, n_2, d_1, d_2) = (61/600, 11/19200, 87/200, 47/3840)$ solve $d_1 - n_1 = 1/3$, $d_2 - n_2 - d_1/3 = -2/15$, $P_5(R) = Q_4(R)$, and $(P_5/Q_4)'(R) = 0$ at $R = 4$.

### 1.3 Cancellation-Free `AlgADAA1` Backward & Saturated-Curve Rail Crossing

`r[dsp.op-n.polyadaa.rail-crossing]`

For `AlgADAA1(0.5)` backward sensitivity inside GPU adjoint scans, direct finite differences suffer 253× cancellation at `r = 100` and sign flips at `r = 1e4`. Evaluating strictly positive $P(r_p, r_n) = 1 + s_n s_p - r_n r_p$ for $r_n r_p \le 0$ or $1 + (1 + r_n^2 + r_p^2)/(s_n s_p + r_n r_p)$ for $r_n r_p > 0$ gives exact `deven` with relative error $\le 4.08 \times 10^{-7}$, while `dodd` branches on `prod = r_n * r_p`, `lo = min(|r_p|, |r_n|)`, and `hi = max(|r_p|, |r_n|)`:

1. When `prod >= 0 && lo > 2.0 && |r_n - r_p| <= 0.15 * hi`: 4-point linear Gauss-Legendre on $[0, 1]$ of $1.5 t (1 + (r_p + t(r_n - r_p))^2)^{-5/2}$.
2. When `prod >= 0 && lo > 2.0 && |r_n - r_p| > 0.15 * hi`: 5-point Rational-Möbius Gauss-Legendre using $r(u) = \frac{(lo+1)(hi+1)}{hi+1 - u(hi-lo)} - 1$ (zero `FDIV`, zero `exp`/`log`).
3. Otherwise (`prod <= 0 || lo <= 2.0`): exact algebraic form (<= 8.68e-6 max relative error across 578 exhaustive pairs in `[-4096, 4096]²`, zero sign flips).

For standalone 1× `PolyADAA1` reference kernels when consecutive inputs $a = \min(r_{n-1}, r_n) < b = \max(r_{n-1}, r_n)$ cross $\pm 1$, the span $b - a$ partitions into interior length $\ell_0 = \max(0, \min(b, 1) - \max(a, -1))$ and plateau lengths $\ell_- = \max(0, \min(b, -1) - a)$ and $\ell_+ = \max(0, b - \max(a, 1))$, evaluating $\mathcal{A}_{\text{odd}}, \mathcal{A}_{\text{even}}$ on $[\max(a, -1), \min(b, 1)]$:

$$A_{\text{odd,sat}} = \big(\ell_0 \mathcal{A}_{\text{odd}} + \ell_+ - \ell_-\big) \cdot y, \qquad A_{\text{even,sat}} = \big(\ell_0 \mathcal{A}_{\text{even}}\big) \cdot y$$

```text
odd_cross  = ((above - below).fma(inside, odd_int)) * inv  // inv = 2-step NR reciprocal of max(distance, 1.0e-6)
even_cross = (inside * even_int) * inv
```

Whenever $|r_n - r_{n-1}| \le 10^{-6}$ (`TINY_CROSSING_EPS = 1.0e-6`), the kernel returns the algebraic midpoint result directly to avoid zero-span division. Otherwise, the ADAA kernel computes $y \approx (b - a)^{-1}$ in pure 32-bit float via a 2-step Newton reciprocal of $\max(b - a, \varepsilon_{\text{span}})$ with floor $\varepsilon_{\text{span}} = 10^{-6}$ (`RAIL_CROSSING_MIN_SPAN`). Because $g_{\mathrm{odd}}'(\pm 1) = 0$, crossing differences remain $C^1$ smooth with bounded condition number in `binary32`, reserving 6-step `f64` Newton reciprocals solely for offline test oracles.

### 1.4 Amortized Fast-Path `AlgADAA1` & `PolyADAA1` + Wavefolder Execution

`r[dsp.op-n.polyadaa.stereo-and-rail-guard]`

Inside strip saturators `S_c`, fused `AlgADAA1 + Wavefolder` evaluates `all_lanes_le_one` fast-path checks (`|r_{n-1}| <= 1.0` and `|r_n| <= 1.0`) directly across 4-lane and 8-lane stereo SIMD registers, dropping dead `_wf_even` evaluation because `wavefolder_mix` blends only the odd channel.

For standalone `PolyADAA1` kernels, whenever all lanes satisfy $|r_{n-1}| \le 1.0$ and $|r_n| \le 1.0$, the interior fast path evaluates branchlessly with zero reciprocal calls, otherwise evaluating batched 2-step Newton reciprocals across the 8-lane stereo vector or dual 4-lane vector pairs without register spills ([ADR-0019](../../adr/0019-simd-kernel-architecture-and-realtime-execution-optimizations.md), [ADR-0022](../../adr/0022-sona-state-space-operator-and-webgpu-architecture.md)).

### 1.5 Un-Delayed Linear Separation & `lin_mix`

`r[dsp.op-n.polyadaa.linear-residual]`

Inside S_c, bounded linear blend weight $\lambda_{\mathrm{lin}} \in [0, 1]$ (`lin_mix`) mixes odd_wf with delay-matched dry input `d_aligned` (`y_{S,i} = (1 - lin_mix) * odd_wf + g_even * even + lin_mix * d_aligned`). When Box2 is off (m_core in 1 or 2), `d_aligned = 0.5 * (d[m] + d[m - 1])` matches AlgADAA1's small-signal response $\cos(\pi f / f_{s,\mathrm{core}}) e^{-j\pi f / f_{s,\mathrm{core}}}$; at 4× with Box2, `d_aligned = 0.25 * (d[m] + 2 * d[m - 1] + d[m - 2])` matches Box2's $\cos^2(\pi f / f_{s,4\times}) e^{-j2\pi f / f_{s,4\times}}$ with 0.000 dB and 0.000° invariance across `lin_mix`.

Four serial S_c stages sum naturally to +1.000000 exact integer host sample at m_core in {2, 4} (+2.000000 at m_core == 1). Readout taps from L_2 apply binomial `[1, 2, 1] / 4` in 1×/2× (reusing the 2-slot delay register at +0 B hot state) and 5-tap `[1, 4, 6, 4, 1] / 16` in Master 4× (`StripMasterBox2State`), matching the zero-completion-delay post-`S_3` `[L_4 -> M_4 -> L_5]` taps' exact $\cos^4$ / $\cos^8$ droop and +1.0-sample alignment ahead of `DECIM47_LIVE`, `DECIM63_MASTER`, or `SHARP3`.

---

## 2. Wavefolder, 2D Hysteresis & ZOH Bitcrusher

### 2.1 Wavefolder Rail Regularity and Candidates

`r[dsp.op-n.wavefolder.cubic-c2]`

To preserve $C^2$ continuity at $\pm 1$ with vanishing value, slope, and curvature at $\bar u = \pm 1$, `Op-N` pairs `PolyADAA1` with cubed-envelope odd and even wavefolders evaluated by one branchless single-precision kernel running identically across CPU SIMD targets and 32-bit GPU training shaders.

Inside every 4-block SONA core group, `wavefolder_mix` with $\mu_{\text{wf}} \in [0, 1]$ convexly blends **only the odd harmonic channel** via $\mathcal{A}_{\text{odd}} \leftarrow (1 - \mu_{\text{wf}})\mathcal{A}_{\text{odd}} + \mu_{\text{wf}} w_{\text{odd,ADAA}}$ (with lane sign polarity stored in explicit `u16` `rect_sign_mask` rather than bit 15 of `wavefolder_mix_fp16`) while passing `AlgADAA1`'s $\mathcal{A}_{\text{even}}$ unmodified, whereas standalone wavefolder kernels emit both $(A_{\text{odd},3}, A_{\text{even},3})$ using pre-clamped inputs $\bar u = \mathrm{clamp}(u, -1, 1)$:

$$w_{\text{odd},3}(u) = \bar u\big(1 - \bar u^2\big)^3, \qquad w_{\text{even},3}(u) = \bar u^2\big(1 - \bar u^2\big)^3$$

For consecutive clamped endpoints $\bar{u}_{n-1}, \bar{u}_n \in [-1, 1]$ with $m = (\bar{u}_{n-1} + \bar{u}_n)/2$, $d = (\bar{u}_n - \bar{u}_{n-1})/2$, $s = m^2 + d^2$, and $\omega = 1 - s$, division-free evaluation emits +0.0 (`0x0000_0000`) when $\max(|u_{n-1}|, |u_n|) \le 0.0$ and otherwise computes:

$$A_{\text{odd},3} = m \cdot \omega \cdot \big(\omega^2 + 4 m^2 d^2\big), \qquad A_{\text{even},3} = (Q_2 - Q_8) - 3(Q_4 - Q_6)$$
$$Q_2 = m^2 + \frac{1}{3}d^2, \qquad Q_4 = m^4 + 2 m^2 d^2 + \frac{1}{5}d^4, \qquad Q_6 = m^6 + 5 m^4 d^2 + 3 m^2 d^4 + \frac{1}{7}d^6$$
$$Q_8 = m^8 + \frac{28}{3} m^6 d^2 + 14 m^4 d^4 + 4 m^2 d^6 + \frac{1}{9}d^8$$

When $\max(|u_{n-1}|, |u_n|) > 1.0$, rail-crossing integration multiplies interior span $\ell_0 = \max(0, \min(\max(u_{n-1}, u_n), 1) - \max(\min(u_{n-1}, u_n), -1))$ by $A_{\text{odd/even},3}$ and scales by a 2-step Newton reciprocal of $\max(\mathrm{distance}, \varepsilon_{\text{span}})$ (`RAIL_CROSSING_MIN_SPAN`), taking the interior midpoint whenever `distance <= TINY_CROSSING_EPS` (`1.0e-6`) and emitting 0.0 outside `[-1, 1]`.

---

### 2.2 Rate-Independent Demagnetized Stop/Play-ADAA1 & 2D Quadrature Hysteresis

`r[dsp.op-n.hysteresis.quadrature]`

Inside every strip saturator `S_c`, rate-independent demagnetized Stop/Play-ADAA1 hysteresis shapes magnetic core, transformer-iron, and tape B-H loops ahead of `AlgADAA1(4096, NR3)`. Per-cell half-precision `hyst_rho_fp16` (32 B) and `hyst_eta_fp16` (32 B) pack inside the fixed 2,624 B strip wire layout at zero arena growth, paired with 128 B per-strip stereo state `s_play_prev`:

$$p_l[m] = r_l[m] - \mathrm{clamp}\big(r_l[m] - \alpha_{\text{demag}} p_l[m-1],\ -\rho_l,\ +\rho_l\big), \qquad r_{\text{eff},l}[m] = \mathrm{fma}\big(\eta_l,\ p_l[m] - r_l[m],\ r_l[m]\big)$$

$$\alpha_{\text{demag}} = \exp\left(\frac{-1}{0.025 f_{s,\text{core}}}\right), \qquad \rho_l \in \lbrace 0 \rbrace \cup [0.02, 4.0], \qquad \eta_l \in [0, 0.85]$$

Evaluating `r_eff = fma(eta_l, p_l - r_l, r_l)` guarantees exact 0 ULP identity `r_eff == r_l` whenever either `hyst_eta_fp16 == 0x0000` or `hyst_rho_fp16 == 0x0000` (spending zero extra runtime cycles when `hyst_active_mask == 0`), while $1 - \eta_l \ge 0.15$ preserves non-vanishing drive gradients.

Inside the active coercive floor $\lvert r_l \rvert < \rho_l$, the clamped play operator yields $r_{\text{eff}} = (1 - \eta_l) r_l$ independent of sample rate and frequency across 44.1–384 kHz and Live 2× / Master 4× (`REQ-5.5` < 0.06 dB parity), while AC-bias demagnetization $\alpha_{\text{demag}}$ decays residual magnetization smoothly to canonical +0.0 DC equilibrium under silence (`[STAB-ZERO-DC]`).

Because symmetric clamping commutes with lane sign negation $s_{c,l} \in \lbrace -1, +1 \rbrace$ to 0 ULP in IEEE-754 binary32, `hyst_rho_fp16` and `hyst_eta_fp16` are sign-even under Mechanism A2 lane flips and permute under `(0, 1) <-> (2, 3)` lane-pair swaps for exact buyer watermark closure (`REQ-8.5`).

Standalone 2D quadrature phase-space hysteresis evolves over coordinates $(s_{\text{re}}[n], s_{\text{im}}[n])$:

$$h_{\text{hyst}}[n] = s_{\text{re}}[n] \cdot \big(s_{\text{re}}[n] - s_{\text{re}}[n-1]\big) + \kappa_{\text{quad}} \cdot s_{\text{re}}[n] s_{\text{im}}[n]$$

---

### 2.3 Family 5: Precomputed-Reciprocal ZOH Sample-Rate Reducer & Bitcrusher

#### 2.3.1 Continuous `Op-N[Pre]` Front-End, Zero-Init Safety & Uniform Nearest-Step Quantizer

`r[dsp.op-n.bitcrusher.quantizer]`

Pre-core and post-core at 1× host rate, pooled bus Q (36 B shared once) executes strictly in **`quantize -> ZOH`** order using the **4-FMA $C^1$ Hermite deadzone staircase quantizer** followed by a `Q0.32` phase-wrap ZOH track-and-hold, configured by continuous-time wire parameters (`gamma_bc`, `zoh_rate_hz`, `beta_q`, `kappa_h`) with zero 64-bit runtime integers:

| Region / Offset | Bytes | Fields & Types | Clamped Domain, Zero-Init & Control-Bus Invariant |
| :--- | :---: | :--- | :--- |
| Crossbar Wire 180..192 | 12 | `gamma_bc: f32le`, `zoh_hold_depth: f32le`, `beta_q: u16le`, `kappa_h: u16le` | Base wire `[0.0, 1.0]`, `[0.0, 0.9999]` / `log2_rho_zoh`, `[0.0, 16.0]` `fp16` (0 = bypass), and hold sharpness `kappa_h` in `[0.0, 1.0]` `fp16`; slots 26..28 |
| Active-Hot State 0..16 | 16 | `held: f32[2]`, `phase_q32: u32`, `inc_q32: u32` | `OpNPreHotState` prefix: unclipped L/R ZOH latch states plus 32-bit `Q0.32` ZOH accumulator and increment |
| Active-Hot State 16..28+ | 12+ | `gamma_bc: f32`, `beta_q: f32`, `zoh_hold_depth_eff: f32`, `s_q`, `kappa_h` | Effective wet blend `[0.0, 1.0]`, hoisted log2 scale `[0.0, 16.0]`, ZOH hold depth `[0.0, 0.9999]`, quantizer sharpness `s_q`, and hold sharpness `kappa_h` |

Encoding `zoh_hold_depth = 1.0 - rho_zoh` in `[0.0, 0.9999]` and `log2_rho_zoh` enforces zero-init pass-through (`g_clk == 1.0`) while keeping clock scaling rate-invariant across 44.1–384 kHz. Pooled bus Q evaluates the **4-FMA $C^1$ Hermite deadzone staircase quantizer** (zero FDIV, smooth derivative) ahead of the `Q0.32` phase-wrap ZOH latch.

For sharpness $s_q \in [0, 1]$, deadzone width $w = \max(1 - s_q, 2^{-12})$, pre-multiplied inverse width $w_{\text{inv}} = \mathrm{rcp}(w)$, and step $\Delta_q = 2^{-\mathrm{clamp}(\beta_q, -16, 16)}$ over $x_{\text{clip}} = \mathrm{clamp}(x_c, -100.0, +100.0)$:

$$n = \mathrm{round}(x_{\text{clip}} D_q), \qquad r = x_{\text{clip}} D_q - n \in [-0.5, 0.5], \qquad t = \mathrm{clamp}\big((|r| - (0.5 - 0.5 w)) w_{\text{inv}}, 0, 1\big)$$
$$Q(x_c) = \Delta_q \Big(n + \mathrm{sgn}(r) \cdot 0.5 t^2(3 - 2t)\Big)$$

#### 2.3.2 Hard-Capable `Q0.32` Phase-Wrap ZOH & Quantize-First Latch

`r[dsp.op-n.bitcrusher.zoh-phase]`

Executing once per VM frame at $f_{s,\text{vm}}$ ahead of `CoreOversampler`, `Q` (`Op-N[Pre]`) applies `Q(x_c)` first (`q_c = clamp(x_c, -100.0, 100.0)` when `beta_q <= 1e-6`, else 4-FMA $C^1$ Hermite staircase), blends wet quantized signal `q_wet = x_c + gamma_bc * (q_c - x_c)`, and feeds the **decoupled hard-capable `Q0.32` phase-wrap ZOH** using strictly 32-bit runtime integers:

- **Log-Frequency Clock:** `rho_eff = exp2_clamped16(log2_rho_zoh) * rho_vm` maps across 44.1–192 kHz into `inc_q32 = (rho_eff >= 1.0 - 1.0e-7 || z_h_eff <= 0.0) ? 0 : max(1, round(rho_eff * 2^32))`.
- **Phase-Wrap Hold Latch:** Wrapping `phase_q32` sets `wrap = (new_phase < phase_q32) ? 1.0 : 0.0` alongside soft raised-cosine edge `w(phi) = 0.25 * (1 + cos(2*pi*phi))^2`.
- **Independent Hold Sharpness:** Blending `kappa_h` in `[0, 1]` yields `g_clk = (inc_q32 == 0) ? 1.0 : ((1 - z_h_eff) + z_h_eff * ((1 - kappa_h) * w(phi) + kappa_h * wrap))` (0-ULP bypass when `gamma_bc <= 0.0 && z_h_eff <= 0.0`).

$$g_{\mathrm{clk}}[n] = (1 - z_{h,\mathrm{eff}}) + z_{h,\mathrm{eff}} \big((1 - \kappa_h) w(\phi[n]) + \kappa_h \cdot \mathbf{1}_{\mathrm{wrap}}[n]\big), \qquad h_c[n] = (1 - g_{\mathrm{clk}}[n]) h_c[n-1] + g_{\mathrm{clk}}[n] q_{\mathrm{wet},c}[n]$$

When `inc_q32 == 0`, `g_clk == 1.0` tracks every sample cleanly with exact Zero-DC (`0.0 -> 0.0`) and unconditional BIBO contractivity (`0 <= 1 - g_clk < 1`). Standalone fixed-Hertz exact-rate tracking retains $F = 2^{32}$ units per Hz with $D = \mathrm{round}_{\text{even}}(F f_s)$ and $I = \mathrm{round}_{\text{even}}(F f_{\text{target}})$.

#### 2.3.3 Division-Free `Q0.32` & Log-Frequency Effective-Rate Phase Transfer

`r[dsp.op-n.bitcrusher.rate-transfer]`

Across host sample rates from 44.1 kHz through 192 kHz in both Live and Master render modes, Op-N[Pre] always executes at `f_{s,vm} == f_{s,host}` ahead of `CoreOversampler` upsampling. Normalized 32-bit `phase_q32` transfers unchanged across sample rates, while `log2_rho_zoh` maps via `exp2_clamped16(log2_rho_zoh) * rho_vm` directly to `inc_q32` so ZOH cutoff frequencies remain invariant across 44.1–192 kHz with zero 64-bit integers in the audio callback.

For standalone fixed-Hertz exact-rate tracking, precomputing `u64` reciprocal $R = \lfloor 2^{104} / D_{\text{old}} \rfloor$ on the cold path lets sample-rate transitions form $N = P_{\text{old}} D_{\text{new}} < 2^{102}$ in 128-bit unsigned integer arithmetic, evaluate quotient $q_0 = \lfloor N R / 2^{104} \rfloor$ via bit shifts, refine remainder $r_0 = N - q_0 D_{\text{old}}$, round ties-to-even, and clamp to $D_{\text{new}} - 1$ so imminent carries stay imminent:

$$P_{\text{new}} = \min\left(\mathrm{round}_{\text{even}}\left(\frac{P_{\text{old}}D_{\text{new}}}{D_{\text{old}}}\right), D_{\text{new}}-1\right), \qquad q_0 = (h \ll 24) \mathbin{\mathrm{or}} \big((m \mathbin{\mathrm{and}} M) \gg 40\big)$$

Here $N = N_{\text{hi}}2^{64} + N_{\text{lo}}$, $a = N_{\text{lo}}R$, $c = N_{\text{hi}}R$, $M = 2^{64} - 1$, $m = (a \gg 64) + (c \mathbin{\mathrm{and}} M)$, and $h = (c \gg 64) + (m \gg 64)$, keeping frequency error $|f_s(I/D) - f_{\text{target}}| \le 2^{-32}$ Hz.

#### 2.3.4 Exact $C^1$ Hermite & Phase-Wrap ZOH Training Gradients

`r[dsp.op-n.bitcrusher.surrogate]`

Because the 4-FMA $C^1$ Hermite deadzone quantizer is $C^1$ differentiable in $(x, \beta_q, s_q)$ and the phase-wrap ZOH is a 1-D scalar affine recurrence with $0 \le 1 - g_{\text{clk}}[n] < 1$, WebGPU training evaluates exact forward and reverse adjoint passes using the shared 1-D affine `LinearScanElem` scan across $(x, z_h, \kappa_h, \log_2\rho_{\text{zoh}}, \beta_q, s_q, \gamma_{\text{bc}})$ with zero straight-through estimators (`STE`), achieving -30.6..-55.3 dB at smooth `(0.98, 1.0)` and -325+ dB at exact `(1.0, 1.0)`.

---

## 3. Exact LTI Basis Commutativity Theorem (Theorem 1)

### 3.1 Formal Theorem Statement & Proof

`r[dsp.op-n.commuted.theorem1]`

SONA v5.0 applies Theorem 1 to fold `LinearReadout` (`W_ro,0` + additive `W_ro_head` deltas) directly inside SIMD registers across the seven-atom strip core with zero intermediate scratch gather buffers.

**Theorem 1 (Exact LTI Basis Commutativity).** Let $\mathbf{u}[n] \in \mathbb{R}^P$ be bounded per-channel block activations satisfying $\sup_{n, p} |u_p[n]| \le U_{\max} < \infty$, let $\lbrace \mathcal{L}_k \rbrace_{k=0}^{K-1}$ be causal, stable LTI filters with impulse responses $h_k \in \ell_1(\mathbb{Z})$, and let $\lbrace \mathbf{W}_k \rbrace_{k=0}^{K-1} \subset \mathbb{R}^{P \times C}$ be constant projection matrices. Then for every output channel $c \in [0, C-1]$ and sample $n \in \mathbb{Z}$:

$$\sum_{k=0}^{K-1} \Big(\mathcal{L}_k\big(\mathbf{u}\big)[n]\Big) \mathbf{W}_k \equiv \sum_{k=0}^{K-1} \mathcal{L}_k\Big(\mathbf{u} \mathbf{W}_k\Big)[n]$$

*Proof.* Absolute convergence follows from $h_k \in \ell_1(\mathbb{Z})$ and boundedness of $\mathbf{u}$, allowing summation interchange by Fubini's theorem so $\mathbf{u}\mathbf{W}_k$ filters directly across $C$ SIMD lanes. $\blacksquare$

---

### 3.2 Causality Audit & Elimination of Acausal Lookahead

`r[dsp.op-n.commuted.causality]`

All Top-of-Frame `v_T -> Strip` returns with lag $\tau \ge 4$ host frames on tier-causal quads `Quad q <= t(s)`, self-feedback TransportQuad reads with $\tau_{\min} = 5.0$, standalone rings with $\tau \ge 4.0$, 1× T continuous-lag reflections with $\tau \ge 1.0$, TPT-SVF/ParaLRU/AlgADAA1 updates, and the 2-mode CoreOversampler (Live `HB31_LIVE`/`DECIM47_LIVE` PDC 20/20/3; Master `HB63+23`/`DECIM63_MASTER` PDC 38/32/3) are strictly causal with $d \ge 0$, maintaining sample-accurate phase alignment across Live and Master paths.

---

### 3.3 Commutator Perturbation Under 3 kHz Control-Rate Modulation

`r[dsp.op-n.commuted.project-then-filter]`

Under 3 kHz control modulation of core filters, drive nonlinearities, routing gates, and readout deltas, ControlBus v5 uses 4-frame aligned stride $K_{\text{ctrl}}(f_{s,\text{vm}}) = 4 \cdot \max(2, \mathrm{round}(f_{s,\text{vm}} / 12{,}000.0))$ (`K_ctrl(44.1 kHz) = 16`, `gcd(16, 4) = 4`, eliminating 196 Hz beat jitter and scalar peeling). It micro-ramps all active tier-sorted `AFARS` targets (`0..tier_target_end[active_tier]`) and dense `z_head[0..8]` once per 4-frame micro-chunk (`alpha_chunk = 0.25`, 16..64 frames on switch toggle), while recursive slews (Op-T `current_psi`) update strictly when `ctrl_sub_counter == 0`.

Hot strip, crossbar, `Q`, and `Op-T` registers latch strictly at 4-frame chunk boundaries (`(sample_tick & 3) == 0 || ctrl_sub_counter == 0`), guaranteeing 0-ULP equivalence `process(1) * N == process(4) * (N/4) == process(16) * (N/16)` across every sample rate including 44.1 kHz (`K_ctrl = 16`) with zero tile rewrites:

$$\Delta_{\text{comm}}[n] \le \frac{B_u \nu_{\text{ctrl}}}{f_s} \cdot \frac{r_k}{1 - r_k}$$

---

### 3.4 Boundary Conditions, Resting DC Equilibrium & Pop-Free Startup

`r[dsp.op-n.commuted.dc-equilibrium]`

With decoupled 1-D `ParaLRU` recurrence using the $C^2$ quartic spline `soft_rect` satisfying $\phi_{\text{rect}}(0) = +0.0$, analytical zero-DC resting bias centering at `DefaultOrigin` $(s_0, \mathbf{u}_0)$ where $u_{\text{eq}} = +0.0$, `AlgADAA1(0.5)` zero equilibrium satisfying $\mathcal{A}_{\mathrm{odd}}^{\mathrm{alg}}(+0.0, +0.0) = \mathcal{A}_{\mathrm{even}}^{\mathrm{alg}}(+0.0, +0.0) = +0.0$, and zero-initialized integrators, all recursive state settles at exact 0.000000 DC equilibrium (`h_eq == +0.0`, `b_head == 0.0`):

1. Core `ParaLRU` lanes initialize at $v_{\text{init}} = +0.0$ across 16, 24, 32, or 40 lanes per channel from Lite through Ultra.
2. `TPT-SVF` and AC coupling filters initialize states $s_1 = s_2 = +0.0$ at idle equilibrium.

---

## 4. Seven-Atom Interleaved Strip Stack (`TPT-SVF`, Contractive `M`, Ballistic `D` & Static `S`)

`r[dsp.op-n.core.matryoshka-blocks]`

SONA v5.0 models nonlinear preamps, resonant diode filters, speaker cone breakup, Helmholtz port resonances, magnetic hysteresis, stereo-linked bus compression, crossovers, and sweeps via strictly nested `[1, 2, 4, 8]` homogeneous seven-atom `[L -> M -> D -> S] × 4 + [L_4 -> M_4 -> L_5]` strips (Lite ⊂ Full ⊂ Pro ⊂ Ultra).

Each strip chains linear ZDF TPT-SVF (L_0..L_5), stateless 4×4 contractive mixers (M_0..M_4, 0 B state), branchless $C^2$ asymmetric ballistic/signed-flux dynamic atoms (D_0..D_3 with independent `tau_atk_inv_hz` and `tau_rel_inv_hz`, stereo link in [0, 1], bidirectional 0-FDIV `UnifiedLogKneeVca`, P -> D AM/ring-mod, zero-at-silence `b_dyn * e`, causal $e_c \to L_{c+1}$ modulation), and waveshapers S_0..S_3, concluding with the coupled zero-delay post-S_3 `[L_4 -> M_4 -> L_5]` modal tail.

Each saturator S_c evaluates optional demagnetized Stop/Play-ADAA1 hysteresis (`hyst_rho_fp16`, `hyst_eta_fp16`), clamped `AlgADAA1(4096, NR3)`, C² wavefolder (`wf_mix`, 0 cycles when 0, explicit `rect_sign_mask`), drive, zero-DC g_even, delay-matched `lin_mix` (chunk bypass via `quad_lin_bypass_mask`), and zero static bias (`[STAB-ZERO-DC]`):

| Tier Profile | Active Strips (`[L -> M -> D -> S] × 4 + [L_4 -> M_4 -> L_5]`) | Core Rate | `TPT-SVF` Stages / Biquads | Unified 1× `T` Reflections | `TransportQuad`s (`Lines`) | Hot L1D Working Set |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Lite | 1 strip (8 stereo / 4 mono lanes, 28 features) | Live 2× / Master 4× | 6 stages (24 biquads/ch, 8 post-`S_3`) | 16 damped taps (`O(K)`) | 1 quad (4 lines, 64-fr inline) | 4,160 B <= 4,608 B (65 CL, 14× = 56.88 KiB <= 64 KiB) |
| Full | 2 strips (16 stereo lanes, reads tiers < 1, 56 features) | Live 2× / Master 4× | 12 stages (48 biquads/ch, 16 post-`S_3`) | 32 damped taps (`O(K)`) | 2 quads (8 lines + 8 FDN) | 6,784 B <= 8,192 B (106 CL) |
| Pro | 4 strips (32 stereo lanes, reads tiers < 2, 112 features) | Live 2× / Master 4× | 24 stages (96 biquads/ch, 32 post-`S_3`) | 48 damped taps (`O(K)`) | 3 quads (12 lines + 12 FDN) | 12,032 B <= 16,384 B (188 CL) |
| Ultra | 8 strips (64 stereo lanes, reads tiers < 3, 224 features) | Live 2× / Master 4× | 48 stages (192 biquads/ch, 64 post-`S_3`) | 64 damped taps (`O(K)`) | 4 quads (16 lines + 16 FDN) | 21,504 B <= 32,768 B (336 CL) |

The **C² quartic spline `soft_rect`** rectifier (12–14 NEON ops, zero `rsqrt` or `rcp`, zero negative leak, $C^2$ continuous curvature for `L-SSBroyden`) sets $t = \mathrm{clamp}(z / (2\epsilon), 0, 1)$ with `SOFT_RECT_EPS` $\varepsilon = 10^{-3}$:

$$\phi_{\text{rect}}(z) = \epsilon t^3(2 - t) + \max(z - 2\epsilon, 0), \qquad \phi_{\text{rect}}'(z) = t^2(3 - 2t) \in [0, 1]$$

Inside strip dynamic cells `D_0..D_3`, **branchless $C^2$ asymmetric `ParaLRU`** activates independent continuous-time attack and release rates $(\tau_{\text{atk}}^{-1}, \tau_{\text{rel}}^{-1})$ with zero hardware divisions or square roots, hydrating $\alpha_{\text{rel}} = e^{-\tau_{\text{rel}}^{-1}/f_{s,\text{core}}}$, $\alpha_{\text{atk}} = \min(\alpha_{\text{rel}}, e^{-\tau_{\text{atk}}^{-1}/f_{s,\text{core}}})$, and $\delta_\alpha = \max(\alpha_{\text{rel}} - \alpha_{\text{atk}}, 0)$:

$$e_{\text{lin}}[m] = \alpha_{\text{rel}} e[m-1] + (1 - \alpha_{\text{rel}}) u_d[m], \qquad e[m] = \mathrm{fma}\Big(\delta_\alpha,\ \phi_{\text{rect}}\big(u_d[m] - e[m-1]\big),\ e_{\text{lin}}[m]\Big)$$

$$\frac{\partial e[m]}{\partial e[m-1]} = \alpha_{\text{rel}} - \delta_\alpha \phi_{\text{rect}}'\big(u_d[m] - e[m-1]\big) \in [\alpha_{\text{atk}}, \alpha_{\text{rel}}] \subset [0, 1)$$

Whenever $\tau_{\text{atk}}^{-1} = \tau_{\text{rel}}^{-1}$ or $\tau_{\text{atk}}^{-1} = 0$ (and when `tau_rel_inv_hz == 0.0 && tau_atk_inv_hz > 0.0`, which hydrates `alpha_rel = zoh(tau_atk)` and `delta_alpha = 0.0`), $\delta_\alpha = 0$ and the recurrence collapses bit-identically at 0 ULP to a symmetric linear 1-pole.

On rising transients where $u_d[m] > e[m-1]$, $\phi_{\text{rect}}$ engages fast attack pole $\alpha_{\text{atk}}$; on decaying tails where $u_d[m] \le e[m-1]$, $\phi_{\text{rect}} \equiv +0.0$ releases strictly at $\alpha_{\text{rel}}$. The state Jacobian stays unconditionally contractive inside $[\alpha_{\text{atk}}, \alpha_{\text{rel}}] \subset [0, 1)$, remains 0 ULP sign-even under lane sign flips, and supports independent 3 kHz `AFARS` retiming of `log2_tau_atk` and `log2_tau_rel` via `exp2_clamped24_f32` without divisions or math libraries.

Every `ParaLRU` lane clamps $\alpha_{\text{rel}} \in [0.0, r_{\max}]$ (`MAX_PARALRU_R_F32 = 0x3F7F_FFAC`), $\alpha_{\text{atk}} \in [0.0, 1.0]$ in continuous-time log coordinates where ZOH scaling is exact scalar $\lambda \mapsto \rho\lambda$, $\kappa \in [0.0, 1.0]$, stereo link $\lambda \in [0.0, 1.0]$, Duhem gate $\gamma_{\text{duhem}} \in [0.0, 64.0]$, and signed blend $\eta \in [0.0, 1.0]$. The **smooth non-saturating `ParaLRU` ODE** guarantees non-vanishing gradients:

$$\rho_i[n] = 1.0 - \alpha_{\text{atk},i}\cdot\mathrm{rcp-ge1-nr2}\big(1.0 + \gamma_{\text{duhem},i} \lvert 2 g_i \cdot \mathrm{BP}_i[n] \rvert\big)$$
$$d_i[n] = \alpha_{\text{rel},i} v_i[n-1], \qquad z_i[n] = s_i u_{\text{tone},i}[n] - \kappa_i (1 - \eta_i) d_i[n]$$
$$\bar{z}_i[n] = \mathrm{clamp}\big(z_i[n], -1.0, 1.0\big), \qquad \psi_1\big(z_i[n]\big) = \bar{z}_i[n]\left(1.0 - \frac{1}{3}\bar{z}_i[n]^2\right)$$
$$\phi_{\eta,i}\big(z_i[n]\big) = (1 - \eta_i)\phi_{\text{rect}}\big(z_i[n]\big) + \eta_i\psi_1\big(z_i[n]\big)$$
$$v_i[n] = \mathrm{flush}\Big(\big(1 - \eta_i \rho_i[n]\big) d_i[n] + \rho_i[n] \phi_{\eta,i}\big(z_i[n]\big)\Big)$$
$$J_i[n] = \frac{\partial v_i[n]}{\partial v_i[n-1]} = \alpha_{\text{rel},i}\Big((1 - \eta_i \rho_i[n]) - \rho_i[n] \kappa_i (1 - \eta_i)\phi_{\eta,i}'(z_i[n])\Big) \in \big[(1 - \rho_i[n])\alpha_{\text{rel},i}, \alpha_{\text{rel},i}\big] \subset [0, 1)$$

Because $J_i[n] \in [(1 - \rho_i[n])\alpha_{\text{rel},i}, \alpha_{\text{rel},i}] \subset [0, 1)$, Selective-Duhem `ParaLRU` is unconditionally contractive without post-hoc ISS clamping. At $\gamma_{\text{duhem}} = 0, \eta = 0$, it reduces bit-for-bit to the scalar diode-RC rectifier, while $\eta = 1, \alpha_{\text{atk}} = 1, \gamma_{\text{duhem}} > 0$ holds coercive magnetic remanence across extrema as $\Delta s_2 \to 0$.

WebGPU training executes an **8-thread L/R × 4-lane `ParaLRU` split** in SRAM (<= 15.0 KiB, eliminating 97%–99.6% thread starvation) with an exact $O(\log_2 N)$ associative scan fast path whenever $\kappa(1 - \eta) == 0$ (feedforward and pure-Duhem lanes).

Audio-rate stereo linking $v_{\mathrm{eff},c,i} = v_{c,i} + \lambda_i(v_{\mathrm{mid},i} - v_{c,i})$ drives the bidirectional 0-FDIV `UnifiedLogKneeVca` and zero-at-silence bias `b_dyn * e` ahead of clamped `AlgADAA1(0.5)` (`r_curr = clamp(g_vca * d_adaa_eff * tone_in + b_lru_eff, -4096.0, +4096.0)`), where $s_{\mathrm{rect}}$ denotes explicit `u16` `rect_sign_mask` so `f32` never carries -0.0:

$$b_{\mathrm{lru,eff}} = \mathrm{clamp}\big(b_{\mathrm{lru,base}} + s_{\mathrm{rect}} \cdot \theta_{\mathrm{lru}}, -16.0, +16.0\big)$$

Mechanism A2 signed-permutation strip-lane gauges flip `in_mid_weight`, `in_side_weight`, `b_lru_base`, `rect_sign_mask`, and odd readout weights cleanly by lane sign $s_l \in \lbrace -1, +1 \rbrace$ while keeping $|2 g \cdot \mathrm{BP}_l|$, $\rho_l$, and `UnifiedLogKneeVca` envelopes strictly even-symmetric (0-ULP A2 invariant). For backward gradients, `adj_rho -> adj_BP` propagates smoothly through $\partial\rho_i / \partial |\mathrm{BP}_i|$ with zero hard clipping mask `1_{rho in (0, 1)}`.

```text
// Inclusive Reverse-Time Adjoint Suffix Scan Kernel (N + 1 Slots per Lane, Joint 4-Thread L/R Workgroup)
1. Recompute v_L,traj[0..N] & v_R,traj[0..N] in workgroup SRAM from saved tile-start checkpoints v_init.
2. Propagate downstream GLU/wavefolder adjoints through stereo-link transpose -> adj_v[c][i].
3. Form local reverse-scan elements for i in 0..N: e[i] = { a: J[i], b: J[i] * adj_v[i] }.
4. Run O(log2 N) inclusive reverse Blelloch suffix scan over N + 1 slots with compose(suffix[i+1], e[i]):
      suffix[N] = { a: 1.0, b: 0.0 }
      suffix[i].a = e[i].a * suffix[i+1].a
      suffix[i].b = e[i].a * suffix[i+1].b + e[i].b
5. Propagate incoming boundary adjoint adj_v_out from tile + 1 and backpropagate Selective-Duhem adj_rho -> adj_BP:
      lambda[i] = adj_v[i] + suffix[i+1].a * adj_v_out + suffix[i+1].b
      adj_v_init = suffix[0].a * adj_v_out + suffix[0].b   // passed backward as adj_v_out of tile - 1
```

For ZOH sample-rate transfer at $\rho_{\text{sr}} = f_{s,\text{ref}} / f_{s,\text{eff}}$, cold helpers `rescale_tpt_svf_g_zoh` and `powf_f64` ([router_and_crossbar_topology.md §9.1](router_and_crossbar_topology.md#91-causal-crossbar-strip-tpt-svf--coupled-modal-conversion)) clamp $g_{\text{ref}} \in [10^{-5}, 64.0]$ for `TPT-SVF` while `ParaLRU` rescales $(\alpha_{\text{rel}}', \alpha_{\text{atk}}', \kappa')$ with $\beta = 1 - \alpha_{\text{atk}}$ and $a_{\text{atk}} = \alpha_{\text{rel}}(1 - \kappa\beta)$:

$$g_{\text{host}} = \mathrm{clamp}\Big(\tan\big(\mathrm{clamp}(\rho_{\text{sr}} \arctan(g_{\text{ref}}),\ 10^{-5}\pi,\ 0.495\pi)\big),\ 10^{-5},\ 64.0\Big)$$
$$\alpha_{\text{rel}}' = \mathrm{clamp}\big(\alpha_{\text{rel}}^{\rho_{\text{sr}}}, 0.0, r_{\max}\big), \qquad \beta' = \mathrm{clamp}\left(\beta \frac{1 - a_{\text{atk}}^{\rho_{\text{sr}}}}{1 - a_{\text{atk}}}, 0.0, 1.0\right), \qquad \alpha_{\text{atk}}' = 1 - \beta'$$

The ratio $(1 - a_{\text{atk}}^{\rho_{\text{sr}}}) / (1 - a_{\text{atk}})$ approaches $\rho_{\text{sr}}$ continuously as $a_{\text{atk}} \to 1$, and $\kappa' = \mathrm{clamp}((1 - (1 - \kappa\beta)^{\rho_{\text{sr}}}) / \beta', 0.0, 1.0)$ when $\beta' > 10^{-12}$ (retaining $\kappa$ otherwise). Every lane stays unconditionally BIBO-stable (`REQ-7.2`), while direct `LinearReadout` sums (`pre_conv` and `direct`) carry unclipped ±100.0 (+40 dBFS) headroom (`REQ-7.1`).

---

### 4.1 3-Tap Folded `TPT-SVF` Tone, Causal LTV Modulation & Multi-Stage `LR4`

`r[dsp.op-n.core.tpt-tone-basis]`

Each 2×2 ZDF TPT-SVF mode across all six strip filter stages (`L_0..L_5`) clamps $g \in [10^{-5}, 64.0]$, optimized in $\log_2(f_c)$ and $\log k$, with cutoff relation $f_c = (f_s/\pi)\arctan(g)$ and effective passive damping $k \in [0.01, 8.0]$. Stages L_0..L_4 fold their nodal combination into three orthogonal tone coefficients (`c_lp, c_bp, c_u`), while terminal L_5 directly feeds 12 LP/BP/HP taps into the 28-feature strip readout alongside 8 binomially delay-matched LP/BP taps from L_2 and 8 zero-delay LP/BP taps from L_4.

On downstream stages `L_1..L_5`, causal envelope and pooled-carrier couplings modulate cutoff `g[n] = g_base * exp2_clamped5(w_g * e_{c-1}[n] + w_p * p_car[n])` and passive damping $k_{\mathrm{eff}}[n] = k + w_k \max(e_{c-1}[n], 0)$ with $w_k \ge 0$ (`L_0` holds `env_w_g == 0` and `env_w_k == 0`, while `L_1..L_5.{env_w_g, env_w_k}` and `L_0..L_5.p_w_g` are independently addressable via `AFARS` at 3 kHz), guaranteeing $\Vert \mathbf{A}_{\mathrm{tpt}}[n] \Vert_2 \le 1$ and $O(\log_2 N)$ 256-thread GPU parallelism.

Because $H_{\text{LR4-Mid}}(s) = [H_{\text{HP2}}(s/\omega_{\text{lo}})\cdot H_{\text{LP2}}(s/\omega_{\text{hi}})]^2$ factors into two distinct complex-conjugate pole pairs, partial-fraction decomposition realizes $H_{\text{HP2}} \cdot H_{\text{LP2}}$ as a 2-lane parallel TPT-SVF sum in `L_0` squared in `L_1` (-285.69 dB exactness), leaving `L_2..L_3` for interleaved drive/shaping and coupled `[L_4 -> M_4 -> L_5]` for speaker/cabinet modal resonance across `[1, 2, 4, 8]` nested strips (`REQ-1.9`, `REQ-5.1`–`REQ-5.3`).

When audio-rate modulation weights `(w_g, w_k, w_p)` are zero on a strip stage, GPU `strip_lm_fwd_256` executes constant-`M` register-squaring stereo scans (`M^(2^k)` in 4 registers, scanning both L and R simultaneously inside 4,096 B workgroup SRAM), while LTV-modulated stages run 2-way-contracted 256-frame `2×2` associative scans inside the exact same 4,096 B SRAM budget (`<= 15,360 B` ceiling).

---

### 4.2 Stereo M/S Input, Strip Inter-Cell Routing & Readout `W_ro`/`W_ro_head`

`r[dsp.op-n.core.interblock-tiles]`

Inter-lane mixing across the `[1, 2, 4, 8]` seven-atom strip stack visits active strips in strictly additive tier prefix order with chunk `lin_mix == 1.0` bypass (`quad_lin_bypass_mask`) and 8 scalar routing gates `g_strip[0..8]`:

```text
u_mid = 0.5 * (u_L + u_R);  u_side = 0.5 * (u_L - u_R)
// Homogeneous Strip Execution [L_c -> M_c -> D_c -> S_c] for c in 0..4, followed by coupled [L_4 -> M_4 -> L_5]:
u_entry   = w_in_mid * u_mid ± w_in_side * u_side + w_in_hwy * s_core_<t + w_in_t * v_T + op_p_to_core * T1_feat + phasor_to_core * car_L/R
y_L       = step_tpt_svf_zdf(u_entry, g_eff(e_{c-1}), k_eff(e_{c-1}))
y_M       = M_c * y_L                                         // stateless 4x4 contractive mixer (0 B state)
(y_D,e_c) = step_dynamic_atom_vca(y_M, stereo_link, P_am)     // C2 asymmetric ParaLRU D_c + 0-FDIV Log-Knee VCA
y_S       = step_shape_s_play_adaa1(y_D, hyst_rho, hyst_eta)  // Demag Play-ADAA1 + AlgADAA1 + C2 WF + lin_mix
// Post-S_3 Zero-Delay Coupled Modal Tail: L_4 (8 LP/BP taps) -> M_4 -> L_5 (12 LP/BP/HP taps)
```

For each strip cell c in 0..4, `[L_c -> M_c -> D_c -> S_c]` executes in fixed homogeneous order across 1, 2, 4, or 8 strips (8..64 stereo lanes), followed immediately by the coupled zero-completion-delay post-S_3 modal tail `[L_4 -> M_4 -> L_5]`. Per-cell D_c updates its branchless C² asymmetric ParaLRU envelope $e_c$ with `stereo_link`, applies bidirectional 0-FDIV `UnifiedLogKneeVca`, P -> D AM/ring-mod, and `b_dyn * e_c`, and feeds $e_c$ causally into $L_{c+1}$ while D_0 exports stereo `q_env[0..4]` to Arena 0 ControlBus.

Waveshaper S_c evaluates rate-independent demagnetized Stop/Play-ADAA1 hysteresis (`hyst_rho_fp16`, `hyst_eta_fp16`, 0 cycles when 0), clamped `AlgADAA1(4096, NR3)`, optional C² wavefolder (`wf_mix`, 0 cycles when 0), zero-DC g_even, and delay-matched `lin_mix` (zero static bias, `[STAB-ZERO-DC]`).

Each strip emits 28 orthogonal readout features (8 LP/BP taps from L_2 via binomial `[1, 2, 1]/4` in 1×/2× or `[1, 4, 6, 4, 1]/16` in Master 4×, 8 LP/BP taps from L_4 at 0 completion delay, and 12 LP/BP/HP taps from L_5 at 0 completion delay) through binary32 `W_ro_L/R[28]` and `g_strip[0..8]` into frozen inter-tier `s_core_<t` and CoreOversampler sinc-equalized decimation (`y_strips`).

---

### 4.3 Strip-Major Register-Resident Execution & Wide-ISA SIMD

`r[dsp.op-n.core.stereo-simd]`

Inside each 4-frame micro-chunk (`4 * m_core` subsamples: 8 in Live 2×, 16 in Master 4×), SONA executes strip-major in topological order: pin each strip's hot state (912 B including `s_play_prev`) and hoisted parameters (1,264 B) in 256-bit 8-lane stereo SIMD registers (or interleaved 4-lane 128-bit vector pairs, and 4-lane mono vectors on `1 -> 1` containers when `ms_couple == 0`), fitting Lite inside 4,160 B <= 4,608 B hot L1D while stepping all `4 * m_core` subsamples with 3-op subnormal scrubbing and storing state once.

Fixed 4-lane pair reduction trees guarantee 0-ULP parity across same-FMA-class targets (`<= 1.5` ULP/step across FMA vs non-FMA targets per [sona_architecture.md §1.5.3](../architecture/sona_architecture.md#153-single-library-per-architecture-runtime-simd-dispatch--0000000-ulp-parity), [ADR-0019](../../adr/0019-simd-kernel-architecture-and-realtime-execution-optimizations.md), [ADR-0030](../../adr/0030-sona-v5-seven-atom-interleaved-architecture.md)).

---

### 4.4 4-Frame Unaliased `AFARS` Hydration & `SO(8)`-Closed `W_ro_head`

`r[dsp.op-n.core.control-sensitivity]`

At every 3 kHz microchunk hoist, unaliased AFARS targets (`0..tier_target_end[active_tier]`) hydrate independent pre-clip L_0..L_3, post-S_3 modal L_4..L_5, S_0..S_3, and D_0..D_3 registers at 0 B extra 48 kHz hot state, while fixed-offset dense `z_head[0..8]` modulates each retained strip's cold half-precision `W_ro_head[8][2][28]` basis and exponential `log2_g_strip[0..8]` scales strip outputs.

Continuous SO(4)/SO(8) buyer gauge rotations rotate `z_head`/`W_ro_head` algebraically across all (s, u, t), paired with 0 ULP intra-tier SO(k) strip swaps and single-lane signed-permutation gauges (`b_dyn`, `beta_signed`, `g_even`, `rect_sign_mask`, `w_in_mid/side`) at <= -110 dB external audio null ([parametric_control_bus.md §3.1](parametric_control_bus.md#31-operator-parameter-dispatch-matrix--sensitivity-laws), [dnam_binary_format.md](../containers/dnam_binary_format.md)).

---

## 5. `Op-N[Ctrl]`: 3 kHz Unified Arena 0 `ControlBus` (`AFARS`) Algebraic Engine

### 5.1 Incremental Sufficient-Statistic Update

`r[dsp.op-n.ctrl.incremental-update]`

When control $p \in \mathcal{I}_{\text{moved}}$ moves from $u_{p,\text{old}}$ to $u_{p,\text{new}}$, Op-N[Ctrl] re-evaluates only active AFARS terms attached to moved controls (`sw_rows`, `curves_1d`, `cliques`) inside unified Arena 0 (11,968 B) across all four tiers per [parametric_control_bus.md §2.3](parametric_control_bus.md#23-unified-arena-0-controlbus-v5-latent-scaling):

$$\Delta\boldsymbol{\vartheta}_{\text{stat}} = \Delta\boldsymbol{\vartheta}_p(u_{p, \text{new}} \mid \mathbf{s}) - \Delta\boldsymbol{\vartheta}_p(u_{p, \text{old}} \mid \mathbf{s})$$

### 5.2 Möbius-Warped `Padé-[1/1]` Cubic Hermite 1D Basis

`r[dsp.op-n.ctrl.lobatto-basis]`

Each active 1D knob curve evaluates a single `recip_nr3_pos_f32` Möbius warp $\tilde{t}(t; w_j)$ shared across all target terms and dense `z_head[0..8]` rows, interpolating persisted knot values and slopes at 0 ULP on both segment endpoints and the origin anchor $\mathbf{u}_0$ (`y_knots_fp16[anchor_idx] === 0.0`, zero static MACs when idle) per [parametric_control_bus.md §2.2](parametric_control_bus.md#22-cardinality-bounded-node-anchored-newtonlobatto-basis) and [§3.1.2](parametric_control_bus.md#312-controlbus-v5-anchored-functional-anova-rational-simplicial-afars-pipeline).

### 5.3 Skewed Quadrature LFO Waveshaping (Second-Harmonic Chebyshev)

`r[dsp.op-n.ctrl.chebyshev-lfo]`

Quadrature LFO states evaluate `(c_j, s_j)` per oscillator with asymmetric Log-u8 inertia slew, 0.0 Hz brake, and live `TSYN` lock, applying learned second-degree Chebyshev harmonic skew `T_2(x) = 2x^2 - 1` weighted by `beta_j = clamp(lfo_skew_fp16[j] + LFO_SKEW_DELTA[j], -1.0, 1.0)` into control vector `q2`, while higher-order Chebyshev terms $T_3(x)$ and $T_4(x)$ remain available in standalone control kernels.

### 5.4 Vanishing-Boundary Coupled Cliques & Bilinear Dynamic Modulation

`r[dsp.op-n.ctrl.fm-interaction]`

Up to 4 vanishing-boundary 2D/3D coupled cliques (`cliques`, `clique_terms`, `clique_z_head_fp16`) capture multi-knob circuit loading without perturbing 1D knob trajectories, while 12-channel bilinear dynamic gates (`DYN_GATE_CH[0..12]` × `[q_lfo[0..8], e_tilde[0..4]]`) drive up to 80 sparse `dyn_terms` and `dyn_z_head_fp16` inside Arena 0 ([parametric_control_bus.md §3.1.2](parametric_control_bus.md#312-controlbus-v5-anchored-functional-anova-rational-simplicial-afars-pipeline)).

### 5.5 Bernstein Convex-Box Envelopes & Outward-Checked Narrowing

`r[dsp.op-n.ctrl.trust-clip]`

Converting each Möbius-warped 1D segment to four cubic Bernstein control points over $\tilde{t} \in [0, 1]$ combines with mutually-exclusive clique octant envelopes, switch envelopes under `ConditionalClampRule`, and `L1` dynamic bounds to certify global BIBO, Lyapunov, $\mathcal{H}_2$, and Zero-DC stability in under 1.5 µs, while FTZ-immune outward-checked narrowing preserves exact finite bounds per [parametric_control_bus.md §1.2.1](parametric_control_bus.md#121-outward-checked-trust-region-clip) and [§3.1.3](parametric_control_bus.md#313-global-bernstein-convex-box-bibo-stability).
