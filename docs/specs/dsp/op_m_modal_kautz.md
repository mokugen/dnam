---
id: spec.dsp.op-m
title: "Op-M: Universal TPT-SVF Scan, Symplectic Modal, Op-P Hilbert/Tracker & Kautz Operator"
status: canonical
version: "5.0.0"
domain: dsp
rule_prefixes:
  - "r[dsp.op-m."
requirements:
  - REQ-1.2
  - REQ-1.3
  - REQ-2.5
  - REQ-6.2
adrs:
  - ADR-0005
  - ADR-0019
  - ADR-0022
  - ADR-0026
  - ADR-0030
---

# Op-M & Pooled Bus `P`: `TPT-SVF`, Coupled `[L_4 -> M_4 -> L_5]` Modal Tail, Hilbert `H1` & `T1+`

This specification defines linear modal atom L (strip `TPT-SVF` stages `L_0..L_5`, including the coupled zero-delay post-`S_3` `[L_4 -> M_4 -> L_5]` modal/Kautz tail) along with pooled phase, oscillator, and sub-octave bus P for Dynamic Neural Audio Modeler (DNAM) SONA v5.0. It governs four coupled subsystems across real-time execution and GPU training:

1. Unconditionally passive 2×2 ZDF TPT-SVF associative scans inside the Core-Only Multirate (`HB31_LIVE` 2× / Master 4×) homogeneous `[L -> M -> D -> S] × 4 + [L_4 -> M_4 -> L_5]` strips across 44.1–384 kHz.
2. Signed `Q0.32` quadrature phasors (`[-0.49 f_s, +0.49 f_s]`) and `Q0.192` contractive control rotors (`Op-M[Ctrl]`).
3. Pooled bus P (328 B shared once, clocked post-upsampler at `f_{s,core}` via `inc_core = inc_1x >> log2(m_core)` with `sub == 0` TSYN lock: 6-section H1 Hilbert lattice, `g_trk` LPF, and 8-feature T1+ sub-octaves).
4. Coupled post-S_3 ZDF TPT-SVF `[L_4 -> M_4 -> L_5]` modal banks (8..64 post-S_3 biquads/ch out of 24..192 total strip biquads/ch addressed via AFARS, plus 16..64 unified 1× T reflections across 44.1..384 kHz).

For requirements and architectural context, see [sona_architecture.md](../architecture/sona_architecture.md) and [REQ-1.2, REQ-1.3, REQ-2.5, REQ-6.2](../../requirements/system_goals_and_requirements.md). For mathematical derivations and counterexamples, see [ADR-0005](../../adr/0005-contractive-rotor-hilbert-and-t1-tracker.md), [ADR-0022](../../adr/0022-sona-state-space-operator-and-webgpu-architecture.md), [ADR-0026](../../adr/0026-core-only-multirate-offline-and-crossbar-latency-invariance.md), and [ADR-0030](../../adr/0030-sona-v5-seven-atom-interleaved-architecture.md).

---

## 1. 4-Lane SIMD Symplectic Complex Recurrence & Algebraic Rotor

### 1.1 Complex State Recurrence & Passive 2x2 ZDF `TPT-SVF` Associative Scan

#### 1.1.1 Symplectic Complex Recurrence & Unconditional `TPT-SVF` Passivity

`r[dsp.op-m.recurrence.symplectic]`

Inside the CoreOversampler (Live 2× 31-tap `HB31_LIVE` / Master 4× 63/23-tap symmetric linear-phase HB-FIR, 1× bypass at 352.8–384 kHz) seven-atom interleaved strip core, resonant, crossover, and cabinet modal TPT-SVF filters occupy 6 stages per strip (`L_0..L_5` across 1, 2, 4, or 8 strips = 24, 48, 96, or 192 scalar TPT-SVF biquads per channel across Lite..Ultra).

Downstream stages `L_1..L_5` support causal envelope and carrier modulation (`g[n] = g_base * exp2_clamped5(w_g * e_{c-1}[n] + w_p * p_carrier[n])` and `k_eff[n] = k + w_k * max(e_{c-1}[n], 0)`), while all six stages run passive 2×2 ZDF trapezoidal state-variable filters with zero `FDIV`, `log`, or `exp` instructions in the audio loop.

For a mode with cutoff frequency $f_c[n]$, prewarped ZOH tangent gain $g[n] = \tan(\pi f_c[n] / f_{s,\text{eff}}) > 0$, damping $k[n] = 1/Q[n] \ge 0$, $a_1 = 1 / (1 + g(g + k))$, $a_2 = g a_1$, and $a_3 = g a_2$, the nodal update and state transition follow:

$$v_3[n] = u[n] - s_2[n-1], \qquad v_1[n] = a_1 s_1[n-1] + a_2 v_3[n], \qquad v_2[n] = s_2[n-1] + a_2 s_1[n-1] + a_3 v_3[n]$$
$$\mathbf{s}[n] = \mathbf{A}_{\text{tpt}}[n]\mathbf{s}[n-1] + \mathbf{b}_{\text{tpt}}[n]u[n], \qquad A_{11} = 2a_1 - 1, \quad A_{12} = -2a_2, \quad A_{21} = 2a_2, \quad A_{22} = 1 - 2a_3, \quad \mathbf{b}_{\text{tpt}}[n] = [2a_2, 2a_3]^\top$$
$$s_1[n] = (2a_1 - 1)s_1[n-1] - 2a_2 s_2[n-1] + 2a_2 u[n], \qquad s_2[n] = 2a_2 s_1[n-1] + (1 - 2a_3)s_2[n-1] + 2a_3 u[n]$$
$$\mathrm{LP}[n] = v_2[n], \qquad \mathrm{BP}[n] = v_1[n], \qquad \mathrm{HP}[n] = u[n] - k v_1[n] - v_2[n], \qquad \mathrm{AP}[n] = u[n] - 2 k v_1[n]$$

Because $\Vert \mathbf{A}_{\text{tpt}}[n] \Vert_2 \le 1$, the discrete energy identity $(s_1'[n])^2 + (s_2'[n])^2 = s_1[n-1]^2 + s_2[n-1]^2 - 4 g[n] k[n] v_1[n]^2 \le s_1[n-1]^2 + s_2[n-1]^2$ holds for zero input $u[n] = 0$. Consequently, every matrix prefix product in a $2 \times 2$ Blelloch $O(\log_2 L)$ associative prefix scan (eight `f32` values per mode inside 16 KiB GPU workgroup shared SRAM) stays bounded in 32-bit float under arbitrary audio-rate modulation (`Q = 12` sweeps).

Sample-rate adaptation prepares $g_{\text{host}} = \tan(\pi f_c / f_{s,\text{core}})$ or ZOH $\tan(\rho_{\text{core}}\arctan(g_{\text{ref}}))$ strictly via the math-library-free cold helpers of [router_and_crossbar_topology.md §9.1](router_and_crossbar_topology.md#91-causal-crossbar-strip-tpt-svf--coupled-modal-conversion), while 3 kHz and micro-chunk modulation scales $g_{\text{host}}$ via `exp2_clamped5(g_oct_lane)` without transcendental math or `FDIV`. Simultaneous `(LP, BP, HP, AP)` taps allow optimizer weights to express Linkwitz-Riley crossovers, interactive tone stacks, speaker/cabinet resonances, and multi-pole phasers without device-specific sub-circuits (`REQ-1.9`).

Dedicated 4-lane symplectic complex modal blocks update $z_c[n] = z_{\mathrm{re},c}[n] + i z_{\mathrm{im},c}[n] \in \mathbb{C}$ for lane $c \in \lbrace 0, 1, 2, 3 \rbrace$ using Cartesian products of radius and contractive unit rotation:

$$z_c[n] = a_c[n] z_c[n-1] + \tilde{b}_c[n] x_c[n], \qquad a_c[n] = r_c[n] \cdot u_{\mathrm{rot}, c}[k], \qquad |r_{c,\mathrm{ref}}[n]| \le 0.9995, \quad |u_{\mathrm{rot}, c}| \le 1.000000000000$$

Expanded in real arithmetic, $z_{\mathrm{re},c}[n] = \alpha_{\mathrm{re},c}[n] z_{\mathrm{re},c}[n-1] - \alpha_{\mathrm{im},c}[n] z_{\mathrm{im},c}[n-1] + b_{\mathrm{re},c} x_c[n]$ and $z_{\mathrm{im},c}[n] = \alpha_{\mathrm{im},c}[n] z_{\mathrm{re},c}[n-1] + \alpha_{\mathrm{re},c}[n] z_{\mathrm{im},c}[n-1] + b_{\mathrm{im},c} x_c[n]$, matching 64-bit associative scans within $10^{-13}$.

#### 1.1.2 4-Lane Stereo `TPT-SVF`, Symplectic & Kautz SIMD Recurrence

`r[dsp.op-m.recurrence.stereo-simd]`

All six 4-mode `TPT-SVF` strip stages (`L_0..L_5`, including the coupled post-`S_3` `[L_4 -> M_4 -> L_5]` modal tail across Lite..Ultra) step Left and Right channel states together in 4-lane mono or 8-lane stereo 32-bit SIMD registers. Inside the core, strip-major register-resident execution pins each strip across all `4 * m_core` subsamples with 0-ULP parity ([ADR-0019](../../adr/0019-simd-kernel-architecture-and-realtime-execution-optimizations.md), [ADR-0030](../../adr/0030-sona-v5-seven-atom-interleaved-architecture.md)).

---

### 1.2 Contractive Finite-Precision Rotor

`r[dsp.op-m.rotor.contractive]`

To guarantee $|u_{\mathrm{rot}, c}| \le 1.0$ in IEEE-754 `f32` without standard math library calls, `FDIV`, or `FSQRT`, control angles in $(-\pi, \pi)$ are evaluated via quadrant-reduced Taylor polynomials and adaptive ULP contraction, while Top-of-Frame quadrature carriers use 4-lane signed `Q0.32` accumulators across `[-0.49 f_s, +0.49 f_s]` (typical audible magnitudes 0.05 Hz–20 kHz).

```text
+---------------------------------------------------------------------------------------------------+
| QUADRANT-REDUCED CONTRACTIVE ROTOR, 4-LANE Q0.32 AUDIO PHASORS & Q0.192 CTRL LFO                  |
+---------------------------------------------------------------------------------------------------+
|  1. Zero-Increment Hold: If theta == ±0.0 -> return (1.0, 0.0) & hold oscillator state           |
|  2. VM/3kHz/Load Rotor:  Pure-32-bit Cody-Waite pi/2 + f32 deg-13/14 Horner (algebraic_unit_rotor)|
|  3. Host f64 Rotor:      Widen |theta| to f64 -> fold pi/2 & pi/4 for host trainer/ZOH utilities  |
|  4. Adaptive ULP Guard:  If c^2 + s^2 >= 1.0 -> decrement larger |c|,|s| by 1..2 f32 ULP & flush |
|  5. Crossbar Phasors:    4-lane u32 Q0.32 evaluate-then-advance + degree-5 Hermite quadrature     |
+---------------------------------------------------------------------------------------------------+
```

#### 1.2.1 Exact Zero-Increment Hold

`r[dsp.op-m.rotor.zero-hold]`

When $\theta = \pm 0.0$, the rotor immediately returns `(1.0, 0.0)` and bypasses LFO state rotation or stabilization so zero-frequency oscillators hold state bit-for-bit.

#### 1.2.2 Quadrant Reduction to `[0, pi/4]`

`r[dsp.op-m.rotor.quadrant-horner]`

All VM runtime, 3 kHz, and cold-load paths (including Kautz 3 kHz retuning, `Op-T` Givens `psi`, and crossbar `phasor_stereo_phase_fp16`) invoke pure-32-bit Cody-Waite/Horner `algebraic_unit_rotor_f32` (§1.2.4).

The widened `f64` rotor path, reserved strictly for host `f64` trainer and ZOH utilities, uses constants `pi64 = 0x400921FB54442D18`, `half_pi64 = 0x3FF921FB54442D18`, and `quarter_pi64 = 0x3FE921FB54442D18` to fold $|\theta|$ across $\pi/2$ (negating cosine) and $\pi/4$ (swapping sine and cosine) into $x \in [0, \pi/4]$. With $z = \mathrm{RNE}_{f64}(x \cdot x)$, descending Horner evaluation computes:

$$S(x) = x \sum_{j=0}^{6} \frac{(-1)^j z^j}{(2j+1)!}, \qquad C(x) = \sum_{j=0}^{7} \frac{(-1)^j z^j}{(2j)!}$$

#### 1.2.3 Adaptive 1–2 ULP Norm Guard

`r[dsp.op-m.rotor.ulp-guard]`

In the host `f64` rotor utility, after rounding outputs to `f32` $(c, s)$, the rotor checks $q = \mathrm{RNE}_{f64}(c^2 + s^2)$. Whenever $q \ge 1.0$, it decrements the `f32` magnitude bits of $\max(|c|, |s|)$ (choosing $c$ on ties) by 1 ULP, and by a second ULP if the recomputed $q$ remains $\ge 1.0$, guaranteeing $|u_{\mathrm{rot}}|_2 < 1$ with component error under $1.6 \times 10^{-7}$ and angular error under $2.3 \times 10^{-7}$ radians.

#### 1.2.4 `Q0.192` Control LFO & 4-Lane `Q0.32` Crossbar Phasors

`r[dsp.op-m.rotor.q0-192-lfo]`

| Rotor Kernel | Phase Representation | Frequency Range & Precision |
| :--- | :--- | :--- |
| `Op-M[Ctrl]` `Q0.192` LFO | Modulo 2^192 signed accumulator via `3 × u64` limbs | Prevents rounding stalls down to 2^-30 rad/tick |
| 4-Lane `Q0.32` Crossbar Phasors | 4 wrapping `u32` phase accumulators (`i32` crossbar increments) | Signed `[-0.49 f_s, +0.49 f_s]` (typical 0.05 Hz–20 kHz) carriers with `c^2 + s^2` = 1 ± 1e-4 |
| Pure-32-Bit Algebraic Unit Rotor | 3-part Cody-Waite `pi/2` reduction within 65,536 rad (`algebraic_unit_rotor_f32`) | Pure `f32` degree-13/14 Taylor + 2-ULP guard for VM runtime, 3 kHz & cold-load paths |

Cold setup converts finite `lfo_dphi_train[j]` in `[-pi, +pi]` (zeroing non-finite values) in `binary64`, computing `dphi_host` clamped to magnitude `0x4049_0FDA` (largest binary32 value below pi):

$$K = \left\lfloor \frac{2^{256}}{2\pi} \right\rfloor = \text{0x28be60db9391054a7f09d5f47d4d377036d8a5664f10e4107f9458eaf7aef158}, \qquad \Delta P = \mathrm{round}_{\text{even}}\left(\frac{m K}{2^{64 - e}}\right)$$

The increment step decomposes `bits(dphi_host)` into `negative` sign and significand $|d_{\phi}| = m \cdot 2^e$, producing zero increment when the magnitude bits vanish:

```text
Cold/Rate Setup:
  dphi_host = clamp(f64(lfo_dphi_train[j]) * rho_ctrl, -f64(0x4049_0FDA), +f64(0x4049_0FDA)) as f32
  theta_bits = bits(dphi_host); mag_bits = theta_bits & 0x7FFF_FFFF; negative = (theta_bits >> 31) != 0
  if mag_bits == 0: mag = [0, 0, 0]; else mag = round_even((m * K) >> (64 - e))  // 5 x u64 product -> [u64; 3]

Cold Init & reset():
  for j in 0..4:
    lfo_phases_q192[j] = [0, 0, 0]; lfo_phasors[j] = [1.0, 0.0]   // q2[0..8] via lfo_skew_fp16[0..2] + lfo_skew_ext_fp16[0..2]

Per K_ctrl Tick (Pure-32-Bit Rotor, Zero f64 VM Math):
  if mag_bits == 0: hold lfo_phases_q192[j]; (c, s) = lfo_phasors[j]
  else:
    advance lfo_phases_q192[j] modulo 2^192 by (-1 if negative else +1) * mag
    q32 = (lfo_phases_q192[j][2] >> 32) as u32; quad = q32 >> 30
    angle = f32(q32 & 0x3FFF_FFFF) * (f32(pi / 2) * 2^-30)  // 0x30C9_0FDB in f32
    (c0, s0) = algebraic_unit_rotor_f32(angle)
    (c, s) = quad_rotate(quad, c0, s0); lfo_phasors[j] = flush([c, s])
  q2[2*j] = c + beta_j * (2.0 * c * c - 1.0); q2[2*j + 1] = s   // beta_j = lfo_skew_fp16[j] in [-1.0, 1.0]
```

At audio rate inside the Top-of-Frame crossbar, each `Q0.32` carrier evaluates `inc_core = round_half_away((f_eff * 2^32) / f_{s,core})` directly at `f_{s,core} = M_core * f_{s,vm}` across `CoreOversampler` (Live 2×, Master 4×, or 1× bypass at 352.8–384 kHz). This signed formulation supports negative frequencies without +0.5 floor bias ([router_and_crossbar_topology.md §4](router_and_crossbar_topology.md#4-top-of-frame-causal-operator-crossbar)).

By contrast, the unsigned `[0.0, 0.49999994]` (`0x3EFF_FFFE`) bound with `inc_q32 = u32(clamp(cycles * 2^32 + 0.5, 0.0, 2^31))` applies solely to positive-only `u32` `PhasorQ32Bank4` APIs.

On every audio step, `PhasorQ32Bank4` executes **evaluate-then-advance**: it computes quadrature `(cos, sin)` at the current `phase` via `eval(phase)`, then advances `phase = wrapping_add(phase, inc as u32)`.

Both paths extract quadrant `phase >> 30` and quarter-turn residual $u = (\mathrm{phase} \mathbin{\mathrm{and}} \mathrm{0x3FFFFFFF}) \cdot 2^{-30}$, evaluating degree-5 Hermite quadrature (`HERMITE5_C1 = pi/2`, `HERMITE5_C3 = pi - 2.5`, `HERMITE5_C5 = pi/2 - 1.5`):

$$\sin_{\text{q}}(u) = u\big(c_1 + u^2(-c_3 + c_5 u^2)\big), \qquad \cos_{\text{q}}(u) = \sin_{\text{q}}(1 - u)$$

which rotates by quadrant $q \in \lbrace 0, 1, 2, 3 \rbrace$ into $(c, s) \in \lbrace (\cos_q, \sin_q), (-\sin_q, \cos_q), (-\cos_q, -\sin_q), (\sin_q, -\cos_q) \rbrace$.

All VM runtime, 3 kHz, and cold-load rotor evaluations — including Kautz 3 kHz retuning, `Op-T` Givens `psi`, and crossbar `phasor_stereo_phase_fp16` — invoke pure-32-bit `algebraic_unit_rotor_f32` rather than widened `f64` math.

Inside `algebraic_unit_rotor_f32`, pure-32-bit evaluation returns `(1.0, 0.0)` early when `!is_finite(theta) || theta == 0.0 || |theta| > 65536.0`, derives Taylor inverse-factorial coefficients in pure `f32` via `(-1)^m * (1.0_f32 / fact_f32(n))`, and steps through Cody-Waite reduction, degree-13/14 Horner evaluation, quadrant mapping, and a contractive ULP guard:

```text
Early Exit 1: if !is_finite(theta) || theta == 0.0 || |theta| > 65536.0 -> return (1.0, 0.0)
Taylor Coeffs (pure f32 as (-1)^m * (1.0_f32 / fact_f32(n))):
  SIN_C{3,5,7,9,11,13} = [-1/3!, +1/5!, -1/7!, +1/9!, -1/11!, +1/13!]
  COS_C{2,4,6,8,10,12,14} = [-1/2!, +1/4!, -1/6!, +1/8!, -1/10!, +1/12!, -1/14!]
Cody-Waite Reduction (PIO2_1 = 0x3FC9_0000, PIO2_2 = 0x39FD_A000, PIO2_3 = 0x33A2_2169):
  q_f = round_ties_even(theta * (1.0 / (pi / 2))) via BIASED_INT_MAGIC_F32 = 0x4B40_0000
  r   = ((theta - q_f * PIO2_1) - q_f * PIO2_2) - q_f * PIO2_3
Early Exit 2: if !is_finite(r) || |r| > 0.85 -> return (1.0, 0.0)
Horner Grouping (r2 = r * r; unfused IEEE-754 binary32 FP_CONTRACT OFF, zero FMA across all targets):
  sin_r = r + (r * r2) * (SIN_C3 + r2 * (SIN_C5 + r2 * (SIN_C7 + r2 * (SIN_C9 + r2 * (SIN_C11 + r2 * SIN_C13)))))
  cos_r = 1.0 + r2 * (COS_C2 + r2 * (COS_C4 + r2 * (COS_C6 + r2 * (COS_C8 + r2 * (COS_C10 + r2 * (COS_C12 + r2 * COS_C14))))))
Quadrant ((q_f as i32) & 3):
  0 -> (cos_r, sin_r), 1 -> (-sin_r, cos_r), 2 -> (-cos_r, -sin_r), 3 -> (sin_r, -cos_r)
Contractive ULP Guard (<= 2 iterations, unfused binary32 norm2 = (cos_out * cos_out) + (sin_out * sin_out)) & Flush:
  on_axis = ((c_bits & 0x7FFF_FFFF) == 0) || ((s_bits & 0x7FFF_FFFF) == 0)
  while norm2 > 1.0 || (!on_axis && norm2 == 1.0):
    decrement c_bits by 1 if (c_bits & 0x7FFF_FFFF) >= (s_bits & 0x7FFF_FFFF) else decrement s_bits by 1
  return (flush_subnormal_f32(cos_out), flush_subnormal_f32(sin_out))
```

#### 1.2.5 Division-Free Floor Angle Wrapping & Incremental 3 kHz 4-Lane Pole Rotation

`r[dsp.op-m.rotor.angle-wrap-and-retune]`

Arbitrary `f32` angles wrap into $[-\pi, \pi)$ via `k = floor((theta_rad + PI) * INV_TAU)` followed by `theta_rad - k * TAU` with zero `FDIV`, standard math library remainder calls, or loops.

During 3 kHz strip modal modulation, retuning follows §4.3: immediate snaps set `last_oct` and `last_damp` before running the update, while regular ticks skip work when neither parameter changes.

Fast restore checks `|oct| <= 1e-7 && |damp| <= 1e-7 && |oct - prev_oct_used| <= 1e-7` so step jumps contract for one tick before restoring cached poles via `algebraic_unit_rotor_f32`.

Active ticks set `th_new = 0.0` when `th_host <= 1e-6` or clamp `th_host * freq_scale` inside `[1e-4, pi - 1e-4]`, contract `r_eff = min(r_damped, max(0.9950 - 0.15 * dtheta, 0.25))` when `dtheta > 1e-6`, and rescale orthonormal gains via §4.3 ([ADR-0019](../../adr/0019-simd-kernel-architecture-and-realtime-execution-optimizations.md)).

---

### 1.3 Log-Octave Initialization & H2-Norm Input Scaling

`r[dsp.op-m.init.log-octave-h2]`

Both `TPT-SVF` and Kautz modal poles are initialized logarithmically across 25 Hz–16 kHz, with cold-path $\mathcal{H}_2$ input normalization $\gamma_m = \sqrt{1 - r_{\mathrm{high},m}^2}$ (§4.1).

---

## 2. Family 2: Hilbert SSB Lattice & Carrier Modulation

`r[dsp.op-m.hilbert.lattice]`

Shared across CPU execution and GPU training precomputation as part of pooled bus P (328 B total hot state clocked post-upsampler at `f_{s,core}`), analytic signal generation cascades six real-coefficient second-order transposed direct-form II all-pass sections per branch (`HILBERT_ALPHA_I_BITS` and `HILBERT_ALPHA_Q_BITS`), paired with `g_trk` LPF, `T1+` sub-octaves, and 4× `Q0.32` phasors (`inc_core = inc_1x >> log2(m_core)`, `sub == 0` TSYN lock).

$$H_I(z) = \prod_{k=0}^{5} \frac{\alpha_{I,k} - z^{-2}}{1 - \alpha_{I,k} z^{-2}}, \qquad H_Q(z) = z^{-1} \prod_{k=0}^{5} \frac{\alpha_{Q,k} - z^{-2}}{1 - \alpha_{Q,k} z^{-2}}$$

Across 20 Hz–20 kHz, this 12-pole lattice achieves 0.0976 deg (< 0.10 deg) quadrature phase error at 48 kHz, <= 0.19 deg across all 15 table anchors, and <= 0.34 deg across interpolated rates in `[44.1, 96]` and `[176.4, 384]` kHz. Inside the bridged `(96, 176.4)` kHz transition band, error stays <= 0.34 deg for `f >= 30 Hz` and <= 0.67 deg worst-case at 20 Hz near 136.2 kHz.

Each section runs transposed direct-form II updates with zero `FDIV` and subnormal flush per section boundary, applying the 1-sample delay (`q_out = q_prev; q_prev = q_next`) at the **output** of section 5 of $H_Q$:

$$y_k = \mathrm{flush}\big(\alpha_k v_k + s_{1,k}\big), \qquad s_{1,k} \leftarrow s_{0,k}, \qquad s_{0,k} \leftarrow \mathrm{flush}\big(\alpha_k y_k - v_k\big), \qquad v_{k+1} = y_k$$

When $f_s \ne 48$ kHz, the `H1` Hilbert lattice sets L and R coefficients symmetrically via 15-rate `HILBERT-H1-ANCHORS` 128-bit integer ties-to-even rational linear interpolation (§2.1.1) spanning `[44,100 ..= 384,000]` Hz, bridging `[96,000, 176,400]` Hz for intermediate 2× host rates such as 128,000 Hz and clamping out-of-range rates to endpoint rows, while upstream 5 Hz `T1` DC blocking uses ZOH $R_{\mathrm{trk,eff}} = R_{\mathrm{trk,ref}}^{\rho_{\text{sr}}}$.

Inside the Top-of-Frame Crossbar, true-stereo `H1` analytic pairs $(I_L, Q_L, I_R, Q_R)$ combine with the 4-lane `Q0.32` quadrature carriers $(c[n], s[n])$ through the 24 B half-precision 3-basis carrier readout `carrier_basis_w_fp16` (Arena 0 Crossbar bytes 156..180), forming projections `[hi * p_cos, hq * p_sin, p_sin]` for SSB shifting $I c \mp Q s$, ring modulation, and quadrature stereo modulation.

During oversampled core execution (Live 2× up to 192 kHz, or Master 4× up to 96 kHz and 2× at 176.4–192 kHz), Op-P (H1, pre-T1 tracking LPF, T1+, and 4× `Q0.32` carrier phasors) executes natively at `f_{s,core}` using the 15-rate `HILBERT-H1-ANCHORS` table (44.1–384 kHz). Native `f_{s,core}` H1 execution eliminates midpoint interpolation imaging without storing 1× midpoint history buffers.

In the Top-of-Frame Crossbar, Op-P and Q0.32 phasor crossbar injection gains (`op_p_to_core` and `phasor_to_core`) operate as dedicated crossbar gates decoupled from Op-T `wet_scale` (`stage_targets[15]`), while Q0.32 phasors step at `inc_core` under active `CoreOversampler` scaling after optional octave modulation via slot 29 `op_p_phasor_rate_oct`. Because Op-P depends solely on dry input $x[n]$, training pipelines precompute native `f_{s,core}` tracks on CPU in under 0.5 ms before GPU upload.

### 2.1 Hilbert Coefficient Profile `H1`

`r[dsp.op-m.hilbert.h1-anchors]`

The 48,000 Hz row below provides the canonical runtime `HILBERT_ALPHA_I_BITS` and `HILBERT_ALPHA_Q_BITS` anchor coefficients, while off-48 kHz rates interpolate across consecutive rows of the 15-rate table (§2.1.1). The complete reference table stores IEEE-754 `f32` bit patterns (six I-branch then six Q-branch coefficients; 780 B little-endian payload, SHA-256 `bd236421110a57438536f20286ada3d2d16de8709f418f7322136d80c639c352`) spanning 44,100–384,000 Hz across 1× host bypass, Live 2×, and Master 4× core bands:

```text
HILBERT-H1-ANCHORS
 44100 | 3D8EC459 3EE935E1 3F47659D 3F6CCEAA 3F7A0188 3F7E7297 | 3E7B1AD6 3F243369 3F5E97F2 3F752D7D 3F7CCA31 3F7F8A32
 48000 | 3D91BEE6 3EECB8E1 3F48DE0D 3F6D91C9 3F7A5939 3F7E8E9D | 3E80025F 3F25F6B0 3F5FADA1 3F75B332 3F7CFFA1 3F7F92D2
 64000 | 3DA2AF27 3EFE4625 3F4FBDA5 3F70B815 3F7B8289 3F7EE2C7 | 3E8C7CF3 3F2E9DD3 3F647F75 3F77A752 3F7DA785 3F7FAC3E
 80000 | 3DA88500 3F0212AF 3F523110 3F72069B 3F7C1032 3F7F0F58 | 3E90CC38 3F318514 3F665AC6 3F788657 3F7DFC4C 3F7FBA14
 96000 | 3DB073C5 3F05A9C4 3F54E508 3F7343B2 3F7C852B 3F7F30C7 | 3E963AF7 3F34F3ED 3F683FD9 3F794AFF 3F7E3E99 3F7FC438
176400 | 3E0D917D 3F216E28 3F624034 3F77D413 3F7DE528 3F7F8887 | 3ECDF9DC 3F49A494 3F703BD8 3F7BD39E 3F7EF730 3F7FDDFB
192000 | 3E1A79AD 3F2691E2 3F64674D 3F787EBC 3F7E12E1 3F7F9298 | 3ED99328 3F4D2EB7 3F717613 3F7C2D21 3F7F0DA9 3F7FE0D4
208000 | 3E2646E1 3F2A6E87 3F65C7A3 3F78E266 3F7E2EFD 3F7F99AA | 3EE33E4A 3F4F9D5A 3F723264 3F7C621C 3F7F1C5F 3F7FE2ED
224000 | 3E34BA6C 3F2F8A17 3F67DE51 3F798480 3F7E584A 3F7FA231 | 3EEF3412 3F53121B 3F736170 3F7CB521 3F7F3010 3F7FE547
240000 | 3E4151D9 3F33437E 3F693973 3F79E8DF 3F7E72F8 3F7FA845 | 3EF8BC96 3F556DD1 3F741F05 3F7CE93F 3F7F3D5F 3F7FE706
256000 | 3E4CBD88 3F363B81 3F6A3C44 3F7A3322 3F7E877C 3F7FAD32 | 3F006617 3F573C54 3F74AA8C 3F7D1079 3F7F47DE 3F7FE876
288000 | 3E64086E 3F3BDB10 3F6C20CB 3F7ABA23 3F7EABAF 3F7FB5AD | 3F083609 3F5AA15E 3F75ACD3 3F7D5697 3F7F5A2A 3F7FEAEB
320000 | 3E7D6662 3F41DCD7 3F6E3EDD 3F7B5343 3F7ED216 3F7FBDBA | 3F1068CD 3F5E589B 3F76D2C7 3F7DA41A 3F7F6C8B 3F7FED2A
352000 | 3E88E622 3F45A7EB 3F6F6903 3F7BA4C3 3F7EE847 3F7FC310 | 3F163553 3F6082FF 3F776EE6 3F7DCEB5 3F7F77E5 3F7FEEB9
384000 | 3E942913 3F49F3A3 3F70D45F 3F7C094D 3F7F0173 3F7FC869 | 3F1C84D4 3F631031 3F783122 3F7E017B 3F7F8401 3F7FF039
```

#### 2.1.1 Exact Rational Ties-to-Even Interpolation

`r[dsp.op-m.hilbert.ties-to-even]`

Each anchor coefficient equals $A/2^{27}$ with $2^{23} \le A < 2^{27}$, and any finite positive `binary64` effective rate clamps into 44,100..=384,000 Hz as $f = R/2^k$ with $0 \le k \le 37$. Interpolation spans consecutive rows $\ell \le f \le h$ across `[44,100 ..= 384,000]` Hz, bridging `[96,000, 176,400]` Hz so intermediate 2× rates such as 128,000 Hz stay well-defined while out-of-range rates clamp to endpoint rows.

With integer anchors $A, B$, cold setup forms 128-bit unsigned integers $N < D < 2^{80}$, reaching an 80-bit maximum $D = 80{,}400 \cdot 2^{63}$ on `[96_000, 176_400]` Hz and remaining exact in `u128`:

$$N = (h 2^k - R)A + (R - \ell 2^k)B, \qquad D = (h - \ell)2^{k+27}, \qquad \alpha_j(f) = \mathrm{round}_{32,\text{ties-even}}\left(\frac{N}{D}\right)$$

#### 2.1.2 History-Consistent Rate Transitions

`r[dsp.op-m.hilbert.rate-remap]`

For a transposed second-order all-pass section $y[n] = \alpha v[n] + s[n-2]$ with $s[n] = \alpha y[n] - v[n]$, switching coefficient $\alpha \to \beta$ at sample $n$ remaps the two state cells from retained prior outputs $y[n-1], y[n-2]$ (96 B raw per 12-section pair) instead of copying $s$ unmodified:

$$s'[n-i] = s[n-i] + (\beta - \alpha)y[n-i], \qquad i \in \lbrace 1, 2 \rbrace$$

---

## 3. Family 1: Sub-Harmonic Synthesizers, Bistable Dividers & PLL Tracking

### 3.1 Tracker Input Conditioning (`T1`)

`r[dsp.op-m.tracker.t1-dc-blocker]`

```mermaid
flowchart LR
    X["Gated Input (g_in * x_L, g_in * x_R) @ f_s,core"] --> DC["Stereo 5 Hz DC Blocker (24 B)"] --> H1["Native f_s,core True Stereo H1 Lattice (128 B hot)"] --> Mid["Mid Analytic Pair 0.5*(i_L+i_R, q_L+q_R)"] --> LPF["1-Pole Pre-T1 LPF (g_trk)"] --> Tracker["8-Feature T1+ Rotor (56 B, rsqrt_pos_nr3):<br/>feat[0..4] Sub + feat[4..6] 2theta + feat[6] Octavia + feat[7] Stereo"]
    H1 -->|"carrier_basis_w_fp16 (24 B) * Q0.32"| Crossbar["Top-of-Frame Crossbar (Decoupled from Op-T wet_scale)"]
    X --> Crossbar --> Core["Seven-Atom Interleaved Strip Cascade"]
    Tracker -->|"op_p_to_core_fp16"| Crossbar
```

The input-only `Op-P` pipeline executes one identical stereo-input analytic chain natively at `f_{s,core}` across real-time audio execution and CPU training precomputation, separating the 24 B stereo 5 Hz `T1` DC blocker, true-stereo `H1` lattice, learned 1-pole pre-`T1` tracking LPF (`g_trk`), 24 B 3-basis carrier readout, and 56 B 8-feature `T1+` sub-harmonic and octave tracker:

| Pipeline Component | Placement, Footprint & Constants | Runtime & ZOH Rate Law |
| :--- | :--- | :--- |
| Stereo `T1` 5 Hz DC Blocker | 24 B stereo 5 Hz 1-pole blocker (`0x3F7F_D51F`, `0x3F7F_EA90`) conditioning L/R before `H1` | Scales `R_trk,eff` cleanly with `f_{s,core}` (`rho_core`); zero duplicate post-`H1` blockers |
| Native `f_{s,core}` True Stereo `H1` Lattice | `H1` state (128 B compact hot layout, shared `alpha_i`/`alpha_q` + L/R TDF-II `z^-2` and `q_prev`) | 15-rate `HILBERT-H1-ANCHORS` 128-bit ties-to-even interpolation at `f_{s,core}` over `[44,100 ..= 384,000]` Hz, endpoint-clamped; 0.0976 deg (< 0.10 deg) @ 48 kHz, <= 0.19 deg all 15 anchors, <= 0.34 deg across `[44.1, 96]` & `[176.4, 384]` kHz |
| 3-Basis Carrier & Phasor Block | 24 B `carrier_basis_w_fp16` (`[hi*p_cos, hq*p_sin, p_sin]`); 48 B 4× `Q0.32` phasors | Native `f_{s,core}` evaluation (`inc_core = round_half_away((f_eff * 2^32) / f_{s,core})` under `CoreOversampler`), zero midpoint interpolation lag or aliasing |
| Pre-`T1` LPF & 8-Feature `T1+` Rotor | 56 B hot state (`g_trk` LPF, `prev_w1_re`, `prev_w1_im`, `sheet2`, `env_dc`, stereo/2-band state) | Emits `feat[0..8]` (4 sub-harmonic + `2theta` doubler + Octavia/OC-2 + stereo/2-band) via decoupled `op_p_to_core` |

The upstream 5 Hz DC blocker state update and ZOH rate law compute:

$$d[n] = \alpha_{\mathrm{trk}}\big(x[n]-x[n-1]\big)+R_{\mathrm{trk}}d[n-1], \qquad R_{\mathrm{trk,eff}} = \mathrm{clamp}\big(R_{\mathrm{trk,ref}}^{\rho_{\text{sr}}},\ 0.0,\ r_{\max}\big), \qquad \alpha_{\mathrm{trk,eff}} = \frac{1 + R_{\mathrm{trk,eff}}}{2}$$

Reference 5 Hz 160-bit midpoint anchors (`T1-COEFFICIENT-VECTORS` and `T1-MIDPOINT-SEARCH`) specify the normative cold-load selection law across both standalone DSP kernel and virtual-machine runtime initializers over continuous $44{,}100.0 \le f_{s,\mathrm{vm}} \le 384{,}000.0$ Hz. This single monotone search spans the full `[44,100..384,000]` Hz band using unified bracket `(first, last) = (0x00FF_D000, 0x00FF_FBFF)`, resolving intermediate rates in `(96,000, 176,400)` Hz such as 128 kHz directly.

Adjacent `f64` rates `0x40E77045FD955545` and `0x40E77045FD955546` double-round to `0x3F7FD520` under naive 64-bit power calls, whereas outward 160-bit bounds on $S(x) = -\frac{1}{2}\log(x) = \sum_{j=0}^{\infty} z^{2j+1}/(2j+1)$ with $z = (1-x)/(1+x)$ select the exact ties-to-even `f32` pole.

```text
T1-COEFFICIENT-VECTORS (5 Hz Reference Table)
 44100 | 3F7FD155 | 3F7FE8AA
 48000 | 3F7FD51F | 3F7FEA90
 48001 | 3F7FD51F | 3F7FEA90
 88200 | 3F7FE8A9 | 3F7FF454
 96000 | 3F7FEA8F | 3F7FF548
176400 | 3F7FF454 | 3F7FFA2A
192000 | 3F7FF547 | 3F7FFAA4
384000 | 3F7FFAA3 | 3F7FFD52

T1-MIDPOINT-SEARCH
Effective rate (Hz) | First midpoint m | Last midpoint m | Maximum comparisons
  44100.0..384000.0 | 00FFD000         | 00FFFBFF        | 14
```

Initializing `lower = first + 1` and `upper = last` over `(0x00FF_D000, 0x00FF_FBFF)` against discrete 48 kHz reference pole `0x3F7F_D51F` (`mantissa24 = 0x00FF_D51F`), exact bit synthesis decomposes `rate_hz = rate_num / rate_den` from its IEEE-754 significand and runs an 8-term integer `atanh` series in 2^160 fixed point:

```text
atanh_bounds_160bit(num, den):
  z_num = den - num; z_den = den + num
  cur = ((1 << 160) * z_num) / z_den; z2_num = z_num * z_num; z2_den = z_den * z_den
  for idx in 0..8:
    lower += cur / (2 * idx + 1)
    cur = (cur * z2_num) / z2_den
  return (lower, lower + 16)
ref_bounds = atanh_bounds_160bit(0x00FF_D51F, 1 << 24)
while lower < upper:
  candidate = (lower + upper) >> 1
  mid_bounds = atanh_bounds_160bit(2 * candidate + 1, 1 << 25)
  if mid_bounds.lower * rate_num > ref_bounds.upper * (48_000 * rate_den): lower = candidate + 1 else: upper = candidate
num_gain = (1 << 24) + lower; q = num_gain >> 1; rem = num_gain & 1
rounded_gain = q + (rem == 1 && (q & 1) != 0)
pole_bits = 0x3F00_0000 + lower - (1 << 23); gain_bits = 0x3F00_0000 + rounded_gain - (1 << 23)
```

---

### 3.2 Bounded Analytic Envelope, 3-Regime Gate & Normalization

#### 3.2.1 Three-Regime Gate & Mandatory `NR3` Magnitude

`r[dsp.op-m.tracker.envelope-norm]`

After flushing subnormals and sanitizing non-finite inputs, the `T1` sub-harmonic rotor evaluates $r^2 = I_{\text{clean}}^2 + Q_{\text{clean}}^2$ directly in normal 32-bit `f32` with zero exponent-split pre-scaling and selects one of three regimes using **mandatory 3-step `rsqrt_pos_nr3`** normalization across `r2`, half-angle `h1`, and quarter-angle `h2`:

| Regime | Entry Condition | State & Output Behavior |
| :--- | :--- | :--- |
| 1. `SILENCE` | Non-finite `r2` or `r2 < 1.0e-12` (`T1_SILENCE_SQUELCH_R2`) | Set `prev_valid = false`, hold `(sheet, sheet2, prev_w1_re, prev_w1_im)`, emit `[0.0, 0.0, 0.0, 0.0]` |
| 2. `VALID` | `r2 >= 1.0e-12` | Compute `inv_r = rsqrt_pos_nr3(r2)`, unit phasor `u_re = clamp(i_clean * inv_r, -1.0, 1.0)`, `u_im = clamp(q_clean * inv_r, -1.0, 1.0)`, `env_gate = flush(r2 * inv_r)` |
| 3. `HYSTERESIS` | `prev_valid`, `dot = p · u < 0`, `abs(det) <= 2^-18` (`BRANCH_CUT_CHORD_TOL`) | Suppress `sheet`/`sheet2` toggling across near-origin antipodal crossings while updating unit phasors and envelope |

#### 3.2.2 True Stereo `H1` Lattice, Mid `T1` Batching & Pure-`f32` Branch-Cut Guard

`r[dsp.op-m.tracker.stereo-batching]`

True-stereo `H1` lattice stepping updates independent Left and Right quadrature delay histories across all 6 cascaded sections natively at `f_{s,core}`, passing $(i_{\mathrm{mid}}, q_{\mathrm{mid}}) = 0.5(i_L + i_R, q_L + q_R)$ through the learned 1-pole pre-`T1` tracking LPF (`g_trk`) into the 56 B `T1+` rotor without storing 1× midpoint history buffers.

Paired downstream, the `T1` sub-harmonic rotor evaluates its pure 32-bit `f32` branch-cut guard and 3-step `rsqrt_pos_nr3` inverse square root normalization across both stages with zero `f64` instructions across both mono and stereo L/R pairs ([ADR-0019](../../adr/0019-simd-kernel-architecture-and-realtime-execution-optimizations.md), [ADR-0022](../../adr/0022-sona-state-space-operator-and-webgpu-architecture.md), [ADR-0030](../../adr/0030-sona-v5-seven-atom-interleaved-architecture.md)).

---

### 3.3 2-Stage Algebraic Half/Quarter-Angle Rotor (`cos(theta/2)..sin(theta/4)`)

`r[dsp.op-m.tracker.toggle-sheet]`

The 56 B T1+ sub-harmonic and octave rotor extends the base sub-harmonic core (`prev_w1_re`, `prev_w1_im`, `sheet`/`sheet2`) with the 1-pole pre-T1 `g_trk` LPF, 2theta frequency doubler, Octavia `env_dc`, and stereo/2-band tracking state, cascading two cancellation-free algebraic square-root stages $z \mapsto w_1 = z^{1/2}$ followed by $w_1 \mapsto w_2 = w_1^{1/2} = z^{1/4}$:

**Half-Angle Root** evaluates $w_1 = (\cos(\theta/2), \sin(\theta/2))$. When `!prev_valid`, it initializes `prev_u = u` and skips half-angle branch-cut toggling; otherwise it toggles `sheet` iff `tracker_crosses_branch_cut_f32(prev_u, u)` holds (`dot >= 0 || |D| > 2^-18` with cross-axis crossing), computes `h1 = (1 + |u_re|)/2` and `rho1 = rsqrt_pos_nr3(max(h1, 1e-12))`, and forms cancellation-free `(sub1_cos, sub1_sin) = sheet * half_angle(u)`.

**Quarter-Angle Root** evaluates $w_2 = (\cos(\theta/4), \sin(\theta/4))$. When `!prev_valid`, it initializes `(prev_w1_re, prev_w1_im) = (sub1_cos, sub1_sin)` directly without toggling sheet2; otherwise it toggles sheet2 iff `tracker_crosses_branch_cut_f32(prev_w1, w1)` holds, computes `h2 = (1 + |sub1_cos|)/2` and `rho2 = rsqrt_pos_nr3(max(h2, 1e-12))`, forms `(sub2_cos, sub2_sin) = sheet2 * half_angle(w1)`, and updates `prev_w1 = w1`.

**Smooth Quadrature Output** guarantees zero step aliasing by multiplying all four continuous quadrature channels by `env_gate = flush(r2 * inv_r)` (zero in `SILENCE`):

$$\mathbf{feat}[0..4] = \mathrm{env-gate} \cdot \big[\cos(\theta/2), \sin(\theta/2), \cos(\theta/4), \sin(\theta/4)\big]$$

This quadrature basis feeds the `ControlBus` v5 `AFARS` crossbar routing gates (`op_p_to_core` and `phasor_to_core` across active quads, 0-ULP sign-flip compatible across lanes and decoupled from `Op-T` `wet_scale`), stepping unconditionally every sample even when crossbar gains are zero ([router_and_crossbar_topology.md §4](router_and_crossbar_topology.md#4-top-of-frame-causal-operator-crossbar)).

---

### 3.4 Forward-Faithful Training

`r[dsp.op-m.tracker.training]`

Because `Op-P` depends strictly on dry input $x[n]$, training pipelines precompute exact native `f_{s,core}` `H1`, pre-`T1` `g_trk` LPF, and 8-feature `T1+` trajectories on CPU in under 0.5 ms while propagating exact `T1+` adjoint sensitivities with respect to `g_trk`, Octavia/OC-2 blend, and decoupled crossbar gates.

### 3.5 Expanded 8-Feature `T1+` Analytic Basis & Pre-`T1` LPF

`r[dsp.op-m.tracker.t1-plus]`

To model analog octave dividers, upper-octave rectifiers, and ring-modulated tracking cleanly inside the 56 B `T1+` hot state with zero `FDIV` or `FSQRT`, `Op-P` inserts a learned 1-pole pre-`T1` tracking LPF (`pole_trk`, ZOH-rescaled across sample rates at cold load via `pole_trk^rho_core`) ahead of `T1+` normalization and provides an 8-feature vector:

| Feature Slice | Mathematical Formulation (Zero `FDIV`, Zero `FSQRT`) | Physical & Spectral Role |
| :--- | :--- | :--- |
| `feat[0..4]` | `env_gate * [cos(theta/2), sin(theta/2), cos(theta/4), sin(theta/4)]` | Smooth half-angle and quarter-angle sub-harmonic quadrature basis |
| `feat[4..6]` | `env_gate * [u_re² - u_im², 2 * u_re * u_im]` (3 FMAs) | Exact 2θ frequency doubler from normalized unit analytic phasor `(u_re, u_im)` |
| `feat[6]` | `alpha_oct * (|x_trk| - env_dc) + beta_oc2 * soft_square(w_1)` | DC-cancelled full-wave Octavia rectifier blended smoothly with soft-square sub-octave shaping |
| `feat[7]` | `feat_stereo_2band` (differential L/R + filtered sub-band tracking) | Captures stereo tracking asymmetry and dual-band octave envelope weighting |

All `Op-P` and `Q0.32` phasor crossbar injection gains (`op_p_to_core` and `phasor_to_core`) apply as dedicated crossbar gates decoupled from `Op-T` `wet_scale` (`stage_targets[15]`), preventing spatial mix automation from muting octave and carrier paths.

---

## 4. Coupled Post-`S_3` ZDF `TPT-SVF` Orthonormal Modal Tail (`[L_4 -> M_4 -> L_5]`)

### 4.1 Coupled Modal Tail Architecture & Tier Allocation

`r[dsp.op-m.kautz.tier-allocation]`

The coupled zero-completion-delay post-`S_3` strip tail `[L_4 -> M_4 -> L_5]` realizes bilinear continuous-time Kautz and coupled modal subspaces directly inside each strip using 8, 16, 32, or 64 post-`S_3` passive 2×2 ZDF `TPT-SVF` biquads per channel (out of 24, 48, 96, or 192 total strip biquads per channel across Lite, Full, Pro, and Ultra; `REQ-1.2`), paired with 16, 32, 48, or 64 unified 1× `T` continuous-lag damped reflection taps:

$$\Psi_m(s) = \frac{\sqrt{2 k_m \omega_m} (s \text{ or } \omega_m)}{s^2 + k_m \omega_m s + \omega_m^2} \prod_{j < m} \frac{s^2 - k_j \omega_j s + \omega_j^2}{s^2 + k_j \omega_j s + \omega_j^2}, \qquad \mathbf{u}_{L_5} = \mathbf{M}_4 \mathbf{y}_{L_4}$$

Because contractive 4×4 mixer `M_4` couples `L_4`'s four stereo lanes (including all-pass `u_j - 2 k_j v_{BP,j}` combinations) into `L_5` at zero sample delay on the exact +1.000000 integer host-sample boundary after `S_3`, each strip exposes 20 post-S_3 readout features (8 LP/BP taps from `L_4` plus 12 LP/BP/HP taps from `L_5`) alongside 8 binomially delay-matched LP/BP taps from `L_2` (28 readout features/strip total).

Each biquad stores continuous-time `log2(fc_hz)` and damping `k` on wire, hydrating $g = \tan(\pi f_c / f_{s,\mathrm{core}})$ once at cold load across 44.1–384 kHz and exporting the top-16 highest-Q (lowest `k`) active strip L poles into `DNPR` `modal_poles_q8[16]` UI telemetry.

```text
+---------------------------------------------------------------------------------------------------+
| UNIFIED COUPLED STRIP [L_4 -> M_4 -> L_5] & 1x T REFLECTION TIER ALLOCATION (SONA v5.0)           |
+---------------------------------------------------------------------------------------------------+
|  Tier          | Total Strip L Biquads/Ch  | Post-S_3 [L_4, L_5] Modal  | Unified 1x T Reflections|
|  Lite (Arena 0)|  24 biquads/ch (1 strip)  |  8 biquads/ch (20 taps)    | 16 damped taps (O(K))   |
|  Full (Arena 1)|  48 biquads/ch (2 strips) | 16 biquads/ch (40 taps)    | 32 damped taps (O(K))   |
|  Pro  (Arena 2)|  96 biquads/ch (4 strips) | 32 biquads/ch (80 taps)    | 48 damped taps (O(K))   |
|  Ultra(Arena 3)| 192 biquads/ch (8 strips) | 64 biquads/ch (160 taps)   | 64 damped taps (O(K))   |
+---------------------------------------------------------------------------------------------------+
```

---

### 4.2 Dual-Channel State & Strictly Additive Tier Expansion

`r[dsp.op-m.kautz.dual-state]`

Both L/R strip `[L_4 -> M_4 -> L_5]` states and L/R unified 1× `T` reflection histories step on every sample across stereo topologies (with the 4-lane mono fast path stepping single-channel equivalence on `1 -> 1` when `ms_couple == 0`). Because higher tiers append new strips (`s_core_<t` lower-triangular ingress) and new 1× `T` reflection taps strictly additively over locked lower-tier wire weights, zero prefix override blocks are stored or decoded on load.

---

### 4.3 Continuous-Time Passivity, 3 kHz Modal Retuning & H2 Normalizer

`r[dsp.op-m.kautz.radial-gate]`

At cold load, continuous-time `(log2(fc_hz), k)` hydrates $g_{\mathrm{host}} = \tan(\pi f_c / f_{s,\mathrm{core}})$ and passive damping $k \in [0.01, 8.0]$ across 44.1–384 kHz. At 3 kHz microchunk hoists, 0-FDIV unaliased per-stage and per-lane AFARS targets scale `g_eff = g_host * exp2_signed_oct_f32(log2_fc_delta)` and `k_eff = clamp(k_host + k_delta, 0.01, 8.0)` independently across pre-clip L_0..L_3 and post-S_3 modal `[L_4 -> M_4 -> L_5]` (including `L_1..L_5.{env_w_g, env_w_k}` and `L_0..L_5.p_w_g`) under passive 2×2 ZDF TPT-SVF (`||A_tpt||_2 <= 1`) with deterministic skip-when-idle guards:

```text
Immediate Snap (init / reset / tier switch):
  last_oct = oct;  last_damp = damp;  recompute g_eff, k_eff, a1 = rcp_ge1_nr2(1 + g_eff*(g_eff + k_eff))
Regular 3 kHz Tick Skip Guard:
  if |oct - last_oct| <= 1e-7 && |damp - last_damp| <= 1e-7 -> return (0 work)
```

---

### 4.4 Effective-Rate Strip Modal & Continuous-Lag Reflection Conversion (44.1..384 kHz)

`r[dsp.op-m.kautz.rate-convert]`

Across 44.1–384 kHz host rates (`f_{s,vm} == f_{s,host}`), strip `L_0..L_5` stages prewarp $\tan(\pi f_c / f_{s,\mathrm{core}})$ directly from continuous-time wire units across Live and Master core rates. Simultaneously, the unified 1× temporal bus `T` rescales its `[16, 32, 48, 64]` continuous-lag damped reflection delays via $\tau_{\mathrm{eff}} = \max(1.0, \tau_{48\mathrm{k}} / \rho_{\mathrm{vm}})$ and damping poles via $p_{\mathrm{damp}}^{\rho_{\mathrm{vm}}}$, preserving constant `O(K)` runtime MACs and 0 B extra hot L1D through 384 kHz.

---

### 4.5 Passive State-Space Contraction & Coupled-Form Equivalence

`r[dsp.op-m.kautz.coupled-form]`

Each coupled `[L_4 -> M_4 -> L_5]` ZDF `TPT-SVF` stage and contractive mixer `M_4` (`||M_4||_2 <= 1`) satisfies strict passivity $\Vert \mathbf{A}_{\mathrm{tpt}} \Vert_2 \le 1$ for every $g > 0$ and $k > 0$, bounding modal energy unconditionally under arbitrary 3 kHz frequency and damping sweeps on both CPU SIMD and fused 4,096 B `L+M` GPU Blelloch scans without per-sample square roots or trigonometric evaluations.

---

### 4.6 Dynamic Sweep Contraction Rule

`r[dsp.op-m.kautz.sweep-contraction]`

During rapid formant sweeps with angular step $|\Delta\theta_m|$ per control tick, standalone polar contraction enforces $r_{\text{eff}, m} = \min(r_{\mathrm{damped},m}, \max(0.25, r_{\mathrm{ceil}} - 0.15 |\Delta\theta_m|))$ while runtime strip `L_0..L_5` ZDF `TPT-SVF` preserves unconditional passivity via $k_{\mathrm{eff}} \ge 0.01$.

---

### 4.7 Fast ERB Frequency-Domain Vector Fitting

`r[dsp.op-m.kautz.pole-extraction]`

Pass-1 modal identification extracts post-clip linear shaping $H_{\mathrm{post}}(e^{j\omega})$ from unexcited nonlinear distortion bins (Schoukens method) across 2,048 ERB-spaced complex frequency bins via Sanathanan-Koerner / Vector Fitting in < 5 ms to warm-start Strip 0 post-S_3 `[L_4 -> M_4 -> L_5]`, while seeding pre-clip `L_0..L_1` from $H_{\mathrm{BLA}} / H_{\mathrm{post}}$ and seeding 16, 32, 48, or 64 1× T reflections, followed by closed-form binary64 `uplo='U'` Cholesky VarPro over 30, 58, 114, or 226 columns (`[W_ro, G_di]` and linear T reflections).

---

### 4.8 Unified 1× Continuous-Lag Damped Reflections (`[16, 32, 48, 64]` Taps)

`r[dsp.op-m.kautz.er-sparse-bank]`

Downstream of `CoreOversampler` decimation (`y_strips`), the unified 1× pooled temporal bus T evaluates 16, 32, 48, or 64 continuous-lag damped reflection taps with lag $\tau \ge 1$ host frame (0.02..85 ms across Lite..Ultra) strictly after the strips' coupled `[L_4 -> M_4 -> L_5]` modal tails (`y = y_strips + y_T + G_di * u_pdc`). Feeding `y_strips` into T ensures early cabinet/room reflections and FDN tails inherit the nonlinear and modal coloration of all active strips while keeping WDW DirectDry routing cleanly outside the pure 2×2 VM.

---

## 5. `Op-M[Ctrl]`: 3 kHz 4-Lane Symplectic Complex & Ballistic Engine

`r[dsp.op-m.ctrl.engine]`

At every 4-frame-aligned `K_ctrl` control boundary (`K_ctrl = 16` at 44.1/48 kHz, `128` at 352.8/384 kHz), Op-M[Ctrl] steps the four Q0.192 control LFO accumulators with Log-u8 asymmetric inertia slew and polyrhythmic TSYN beat-phase locking (`sub == 0` locked with pooled P and T), emitting skewed quadrature `q2`. At the same boundary it latches stereo-symmetric `D_0` envelope feedback `q_env[0..4] = 0.5 * (|e_{0,L}| + |e_{0,R}|) / (K_ctrl * m_core)`.

Inside the unified Arena 0 AFARS control table (11,968 B), inclusion-exclusion switch rows, Möbius-warped Padé-[1/1] 1D cubic Hermite curves, vanishing-boundary 2D/3D cliques, `q2`, and Padé-saturated D_0 `q_env` emit up to 128 tier-sorted unaliased micro-ramped targets plus fixed-offset dense `z_head[0..8]` ([parametric_control_bus.md §1.1](parametric_control_bus.md#11-op-mctrl-3-khz-4-lane-symplectic-complex--ballistic-engine)).
