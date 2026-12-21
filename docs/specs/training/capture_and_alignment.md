---
id: spec.train.capture
title: "Hardware Excitation, Multi-Mic Calibration & Router Alignment"
status: canonical
version: "5.0.0"
domain: training
rule_prefixes:
  - "r[train.capture."
requirements:
  - REQ-1.5
  - REQ-1.6
  - REQ-1.7
  - REQ-1.8
  - REQ-1.9
  - REQ-4.3
  - REQ-7.2
  - REQ-7.3
adrs:
  - ADR-0016
  - ADR-0018
  - ADR-0020
  - ADR-0022
  - ADR-0026
  - ADR-0027
  - ADR-0030
---

# Hardware Excitation, Multi-Mic Calibration & Router Alignment

This specification defines universal hardware excitation, two-step converter calibration, multi-regime alignment, capture-side seeding, and white-box or grey-box distillation for SONA v5.0. It fulfills [REQ-1.5–REQ-1.9, REQ-4.3, REQ-7.2, REQ-7.3](../../requirements/system_goals_and_requirements.md), [sona_architecture.md](../architecture/sona_architecture.md), [ADR-0016](../../adr/0016-codesigned-disjoint-comb-stimulus-and-null-homing-capture.md), [ADR-0018](../../adr/0018-signal-chain-fixtures-crate-and-whitebox-distillation.md), [ADR-0020](../../adr/0020-modular-monorepo-and-dnam-proj-container.md), [ADR-0022](../../adr/0022-sona-state-space-operator-and-webgpu-architecture.md), [ADR-0026](../../adr/0026-core-only-multirate-offline-and-crossbar-latency-invariance.md), [ADR-0027](../../adr/0027-min-phase-erblet-uatt-metrics-and-advisory-fidelity.md), and [ADR-0030](../../adr/0030-sona-v5-seven-atom-interleaved-architecture.md).

---

## 1. Universal Hardware Capture, Calibration & Alignment

```mermaid
flowchart LR
    Calib["1.2 Two-Step Calibration<br/>Loopback CALB (64 B Aligned)<br/>+ Clean Float32/Int Pad"] --> Plan["1.3 Hub-Free Space-Filling Planner<br/>ReferencePivot w* + 9-Knot V-Fold Sweeps<br/>+ OA Switches & PAFA Probes"]
    Plan --> Excite["1.4 Co-Designed Excitation<br/>Disjoint-Comb + >= 32,768 Macro Tail<br/>+ Live Tail / DNWB White-Box"]
    Excite --> Align["1.5 Active Alignment Cascade<br/>Interior Active Probe + HB-FIR Aware<br/>Parabolic Sub-Sample Lag"]
```

### 1.1 Fundamental Capture Invariants

`r[train.capture.invariants]`

All physical hardware captures, capture-side offline attention extractors, and programmatic distillations enforce four device-agnostic invariants (REQ-1.5–REQ-1.7, REQ-1.9):

| Invariant | Normative Requirement |
| :--- | :--- |
| Zero Control-Name or Topology Heuristics (REQ-1.6, REQ-1.9) | Excitation synthesis, lag alignment, corner selection, and solver passes never inspect control labels (`"Gain"`, `"Mix"`, `"Drive"`), calibration role heuristics, UI hints, circuit templates, or device category tags; fixed 0-control snapshots and multi-pedal + amp + cab + stereo rack rigs run identically |
| Zero External Pretraining & Strict Session Isolation (REQ-1.9) | Every offline capture/trainer seeding module (including < 1.5 ms `PAFA`, 524,288-pt GCC-PHAT, and `SSM-LFO`) initializes purely from the active device's calibrated session telemetry without cross-device weights, cloud priors, or fixture lookups |
| Multi-Rate & 5-Bit-Depth Lossless Staging (REQ-1.7, REQ-7.3) | Capture I/O decodes Int12 (left-justified in 16-bit containers), Int16, Int24, Int32, and unclipped IEEE-754 Float32 (`WAVE_FORMAT_IEEE_FLOAT`) via validated little-endian WAV headers, resampling 8..384 kHz captures onto the 48 kHz canonical grid via zero-phase polyphase Kaiser-sinc filtering ahead of universal 2× `HB-FIR` runtime execution |
| True-Stereo & Multi-Port Channel Preservation (REQ-7.2, REQ-7.4) | Mono (`1->1`), mono-to-stereo (`1->2`), stereo-to-mono (`2->1`), true-stereo (`2->2`), `4CM`, and `WDW` channel assignments remain intact without mono downmixing ahead of Host-Shell Patchbay / VM routing |

### 1.2 Two-Step Hardware Calibration & Clean 32-Bit Float Pad Staging

#### Direct Converter Loopback (`CALB`)

`r[train.capture.calib.loopback]`

Converter calibration measures round-trip DAC-to-ADC loopback latency $\hat{\tau}_{\text{loop}}$ over the canonical 0.5 s loopback log-chirp probe (`CALB_STIMULUS_SAMPLES_48K = 24,000` at 48 kHz) to sub-sample precision. It solves linear converter gain $g_{\text{conv}}$ and per-band quiescent noise-floor energy $\epsilon_{\text{floor},b,c}^2$, persisting the 64-byte `CALB` v5.0 chunk inside `.dnam-proj` (`ref[container.proj.preamble-and-directory]`).

In addition, converter calibration fits a complex loopback inverse filter $H_{\mathrm{CALB}}^{-1}(e^{j\omega})$ directly to the 0.5 s `CALB` chirp—comprising 4 minimum-phase biquads (`R-VF`) and 2 allpass biquads stabilized by a -24 dB Wiener regularization floor, stored optionally in the project manifest calibration record with zero new container FourCCs—and deconvolves captured wet stems during sealing so 5–18 Hz AC-coupling phase shift and 16–20 kHz converter anti-aliasing droop never contaminate the device under test.

#### Clean Reference Level, 400 ms Differential Mic-Pad Probe & Unclipped `Float32` Pad Staging

`r[train.capture.calib.clean-pad]`

Before and after toggling hardware pad switches, capture records a 400 ms (`MIC_PAD_PROBE_SAMPLES_48K = 19,200` at 48 kHz, −18 dBFS) differential probe, solving $\hat{G}_{\text{pad}} \in (0, 2.0]$, relative lag compensation, and $\gamma^2$. It tracks `input_reference_dbfs` relative to 1 dBu (0.869 Vrms, default -20.5 dBFS), warns on converter clipping (>= −0.1 dBFS, 0.988553 full scale), and stages aligned signals in unclipped 32-bit IEEE-754 float buffers (±100.0 = +40 dBFS linear headroom, REQ-7.3).

### 1.3 Hub-Free Space-Filling & `PAFA` Schedule & Null-Homing Verification

#### Hub-Free Space-Filling, V-Fold Sweeps & `PAFA` Probe Schedule

`r[train.capture.planner.schedule]`

The capture planner operates without hub dependence on the declared `DefaultOrigin` pose $(s_0, \mathbf{u}_0)$ so conditionally gated controls remain observable even when $(s_0, \mathbf{u}_0)$ sits at a muted, dry-bypassed, or gated boundary ([ADR-0016](../../adr/0016-codesigned-disjoint-comb-stimulus-and-null-homing-capture.md), [ADR-0030](../../adr/0030-sona-v5-seven-atom-interleaved-architecture.md)). It designates the highest-observability active operating window $w^\star$ (maximizing broadband energy, nonlinear harmonic rank, and modulation excitation) as the `ReferencePivot` marked with `STMC_FLAG_REFERENCE_PIVOT`.

For each continuous range control $p$, the planner records an antithetic Halton interior-anchored 9-knot symmetric V-fold 1-knob sweep over `[-1, -0.5, 0, +0.5, +1, +0.5, 0, -0.5, -1]` while companion controls remain active inside $[-0.60, +0.60]^{P-1}$ . Folding forward and return legs onto the five canonical knots cancels first-order ballistic slew $-\dot{u}\tau$ , covers all five knots inside broadband and staircase Regimes 1–2, and maintains well-conditioned Functional-ANOVA normal equations.

Discrete switch combinations execute exhaustively when $|\mathcal{S}| \le 8$ under declared conditional bounds, or step a deterministic Strength-2 Orthogonal Array covering every single option and pairwise switch combination uniformly across folded sweep strata and stationary OA anchors.

Active probe follow-up uses the unified < 1.5 ms `PAFA` (`uatt_jnd`) acquisition engine (`ref[train.audit.report.prescription]`): in automated sessions (MIDI, CV, plugin, or `DNWB` white-box) and guided Studio sessions, sub-1.5 ms `PAFA` executes mid-session immediately after single-axis V-fold sweeps complete using measured empirical ERB and gain chord curvatures to place 2 to 4 follow-up probes directly onto audio-taper potentiometer cliffs and non-additive 2D/3D interaction ridges with zero extra total stems.

In open-loop planning without empirical sweeps it runs in isotropic prior mode, and post-solve it consumes packed 7,104 B CTLC Control Capsules directly to place mutually orthogonal active interior 2D/3D probes around ±0.75 until residual uncertainty drops below 0.15 `uatt_jnd`.

Whenever the declared default pose departs from the active pivot by $\Vert \mathbf{u}_0 - \mathbf{u}_{\text{pivot}} \Vert_\infty > 0.75$ , the planner records a dedicated default-boundary supervision stem at $(s_0, \mathbf{u}_0)$ to anchor idle and muted behavior directly. On manual physical-pot rigs, each switch stratum starts with a 400 ms active-signal pre-check selecting an audible interior pose whenever default is silent or dry, followed by a Gray-code minimum-pot-turn walk keeping active companion knobs open across sweeps:

| Planner Mechanism | Normative Hub-Free Sampling & Studio Rule |
| :--- | :--- |
| **Max-Observability `ReferencePivot` `w⋆`** | Selects the highest-observability active window across broadband, nonlinear, and modulation rank; marks that stem with `STMC_FLAG_REFERENCE_PIVOT` to anchor `STAT`, homotopy rooting, and `PAFA` companions |
| **9-Knot Symmetric V-Fold 1-Knob Sweeps** | Sweeps each range across `[-1, -0.5, 0, +0.5, +1, +0.5, 0, -0.5, -1]` with antithetic Halton companion controls in `[-0.60, +0.60]^(P-1)`, canceling `-u_dot * tau` slew while covering all 5 knots inside Regimes 1–2 |
| **Strength-2 OA Switch Stratum Folding** | Exhaustive switch strata for `\|S\| <= 8` or Strength-2 Orthogonal Array for `\|S\| > 8`, folded across V-fold sweep strata and stationary OA anchors with zero privileged default switch |
| **`PAFA` (`uatt_jnd`) Closed-Loop Active Probes** | Runs sub-1.5 ms `PAFA` mid-session right after single-axis V-fold sweeps using empirical ERB/gain chord curvatures to place 2–4 probes on log-taper cliffs & 2D/3D ridges (plus open-loop isotropic prior or post-solve CTLC downdating until < 0.15 `uatt_jnd`) |
| **Default-Boundary Supervision** | Appends a dedicated stationary supervision stem at `(s₀, u₀)` whenever `‖u₀ - u_pivot‖∞ > 0.75` so muted, dry, or extreme default boundaries are directly constrained |
| **Manual Studio Pre-Check & Gray Walk** | Runs a 400 ms per-stratum active-signal pre-check (verifying wet energy and modulation variance) and orders 1-knob sweeps and 2-knob probes along a Gray-code minimum-pot-turn walk |

#### Hardware Null-Homing & Thermal Recovery Gates

`r[train.capture.planner.null-homing]`

On physical hardware captures, the planner verifies mechanical return repeatability using one repeated start-and-end check-pose per stratum against the Reference Pivot residual envelope (`ACOUSTIC_NULL_HOMING_MAX_DB = 0.05` dB pot-backlash and `THERMAL_RECOVERY_MAX_DB <= 0.15` dB thermal or sag drift). This gate isolates potentiometer backlash and thermal drift from parametric control variation without forcing redundant hub resets between consecutive sweeps (REQ-1.7).

For high-memory optical or thermal hardware whose recovery time exceeds 300 ms, capture prepends a 250 ms pre-soak conditioning burst ahead of stationary stems, and interleaves a 150 ms `ReferencePivot` thermal pilot pulse every 8 physical stems to detrend slow tube and transistor thermal drift ahead of Functional-ANOVA assembly.

#### Sustain-Hold and Write-Enable Transition Capture

`r[train.capture.planner.freeze-transition]`

Sustain-hold state transitions are captured with zero control-name, string-matching, or calibration-role heuristics (REQ-1.6). Whenever physical hardware or a white-box `DNWB` simulator (`HAS_FREEZE_WINDOW` bit `1<<2` or any general sustained-hold control axis across control trajectories) exhibits a write-enable (`WE`) hold transition, the planner records active-sustain entry while harmonic energy is present, held steady-state sustain under live play-over phrases, and release recovery.

The identification solver lowers that write-hold trajectory purely from input/output signal telemetry via coherence-drop detection where $\gamma_{uy}^2 \to 0$ with sustained output energy directly into 4-frame micro-ramped AFARS `op_t_freeze_mix` targets, sweeping continuous passive `freeze_mix` and orthogonal loop freeze mixing (`freeze_ortho_mix`) for 0 ULP hold at unity (`ref[dsp.tank.captured-freeze]`). This keeps `TransportQuad` states bit-clean across 30 s tails without quantization hiss while play-over continues through the core—requiring zero dedicated host freeze APIs.

### 1.4 Co-Designed Disjoint-Comb Excitation, Live Tail Extension & White-Box Distillation

#### Co-Designed Disjoint-Comb + Full-Bandwidth Stimulus

`r[train.capture.excitation.codesigned]`

Hardware capture pairs an open-loop Two-Tier Schoukens–Pintelon 4-regime fullband excitation with the closed-loop 96 ms (4,608-sample) feedback-adaptive disjoint-comb safeguard loop (`Laws 0.A–0.F` and `Laws 1–3`, [ADR-0016](../../adr/0016-codesigned-disjoint-comb-stimulus-and-null-homing-capture.md), REQ-1.6).

During active `ReferencePivot` $w^\star$ capture (`STMC_FLAG_REFERENCE_PIVOT`), capture streams a full 8.0–12.0 s (384,000–576,000 frames at 48 kHz) 4-regime waveform into transient `SPCM` storage to identify the Best Linear Approximation (`BLA`), separate even/odd nonlinear distortions (`bla_mag_33_db`, `even_dist_ratio_db`, `odd_dist_ratio_db`), and apply global RMS normalization for `SSM-LFO` modulation extraction ([ADR-0030](../../adr/0030-sona-v5-seven-atom-interleaved-architecture.md)).

Nominal and quiet (-24 to -36 dBFS) repeatability probe bursts repeat `R = 3` identical passes to establish the device <= 1.0 dB repeatability guard (`ref[qual.uatt.repeatability]`), while incoherent pivot homing verifies magnitude-spectral LTAS and envelope repeatability without penalizing free-running LFO phase (`ADR-0027`).

It simultaneously preserves at least 32,768-frame macro-windows for `#3` macro `EnvOT` / `TF-Sinkhorn` decay alignment while estimating Law 0.A-gated noise variance and Energy Decay Curve reverberation times, persisting `noise_var_33_lin`, `edc_t60_s`, and `law0a_ltv_flag` inside manifest `extracted_physics` (`ref[container.proj.jcs-manifest]`).

Upon capsule compaction (`ref[container.proj.inpc-capsule]`), raw `SPCM` is stripped and `INPC`/`STMC` retain a 2.0–2.5 s (96,000–120,000-frame) Condensed 4-Regime Coreset indexed by five-entry `extracted_physics.coreset_regime_offsets` (`[0, r2_start, r3_start, r4_start, total_frames]`) verified against dry envelope onset.

Standard stem counts store 120,000 frames (2.5 s: 32,768 + 40,800 + 26,400 + 20,032), whereas multi-control stereo projects adaptively select the 96,000-frame (2.0 s: 16,384 + 36,000 + 24,000 + 19,616) stereo coreset so high-control stereo `.dnam-proj` vaults up to P = 16 remain strictly under 20 MB (REQ-3.3):

| Excitation Regime | Active 8–12 s `SPCM` & 2.0–2.5 s Coreset Structure | Physical Identification & Hardware Safeguard Rules |
| :--- | :--- | :--- |
| **Regime 1: Odd-Random Multisine** | `P >= 3` identical periods of 16,384 or 32,768 samples in `SPCM` (`CF <= 1.8`, Period 0 dropped); condensed packs 1 × 32,768 or 2 × 16,384 settled samples (1 × 16,384 at 2.0 s) | Extracts `BLA`, even/odd distortion at unexcited bins, and `Law 0.A`-gated variance; comparing Period 1 response energy `E_y1` against one-period `CALB` quiescent energy `E_calb = N_per * 10^(noise_floor_dbfs / 10)` (`N_per` = 16,384 or 32,768), falls back to `CALB` quiescent floor + unexcited guard bins (`law0a_ltv_flag = true`) when maximum normalized period mismatch across settled periods `p >= 2` vs Period 1 exceeds `max(0.01, 8 * E_calb / max(E_y1, 1e-12))` or period coherence < 0.90, excluding `Law 0.C` mains & squeal bins |
| **Regime 2: Dynamic Staircase + Decay Gaps** | Multi-level bursts (-42 / -24 / -12 / -1.5 dBFS) plus two 150 ms knee-straddling bursts around initial level-probe peak `A* ± 2.0 dB` interleaved with 250–350 ms silent decay gaps (40,800 samples at 2.5 s; 36,000 at 2.0 s) | Peak level capped at -1.5 dBFS (0.841 FS) by `Law 0.D` ADC peak governor and `0.80 * A_rail` `Law 0.F` capsule governor; concentrates Fisher information on gate/fuzz knees and measures `EDC` decay tails and `Op-N` compression/gate ballistics |
| **Regime 3: Monophonic Chirp + IMD Sweep** | Gapless monophonic logarithmic chirp (`Law 0.E`) paired with chromatic/dissonant multi-tone IMD sweeps (26,400 samples at 2.5 s; 24,000 at 2.0 s) | Separates broadband phase dispersion and intermodulation while monophonic chirp satisfies `Law 0.E` sub-harmonic divider chatter immunity |
| **Regime 4: Topology-Branched Contrast** | 20,032 samples at 2.5 s (19,616 at 2.0 s); branched across all `REQ-7.4` topologies (`1->1`, `1->2`, `2->2`, `2->1`, and `4CM`/`WDW`) | `1->1` excites mono dynamic/transient bursts; `1->2` drives mono bursts probing L/R panning & decorrelation; `2->2` (`TrueStereo2To2`) excites L-only, R-only, Mid, Side & Hard-Pan + Witness; `2->1` (`DualInToMono2To1`) excites Key-Silent/Loud/Burst vs Audio-Mid/Steady; `4CM`/`WDW` branches per routed VM port pair |

When recording or probing live hardware stems dynamically, the deterministic 96 ms disjoint-comb loop preserves odd-bin harmonic separation (`k_p = 8`, `dk >= 34`), sub-millisecond crest-factor lookahead, and the 500 ms Musical Transient Coreset alongside `INPC` PRNG seeds.

#### Automatic Live Decay-Tail Extension

`r[train.capture.excitation.live-tail]`

Post-stimulus return energy is monitored against the calibrated `CALB` noise floor in real time. Capture automatically extends recording until reverb, delay, or feedback tails decay within +1.0 dB of $\epsilon_{\text{floor}}^2$, bounded by the configured maximum tail ceiling.

#### Unified White-Box Distillation & Out-of-Process `DNWB` Runners

`r[train.capture.whitebox.distillation]`

Programmatic white-box targets expose batch stem rendering (`RenderStem`) and closed-loop per-frame adaptive probing (`RenderFrame`) commands.

External circuit or DSP simulator processes connected over a little-endian binary `DNWB` stream (64-byte header + IEEE-754 float32 payload, `DNWB` version 1) run in isolated subprocesses, using variable-timestep PCHIP plus 309-tap Kaiser-sinc decimation for circuit solvers ([ADR-0018](../../adr/0018-signal-chain-fixtures-crate-and-whitebox-distillation.md), REQ-1.8).

### 1.5 Multi-Regime Sub-Sample Hardware Latency Alignment

`r[train.capture.alignment.multi-regime]`

Before aligning individual stems, the Active Alignment Probe Cascade probes a deterministic sequence of interior control poses and locks shared session fractional lag, clock drift, and wet polarity on the first active candidate clearing wet RMS at or above -60 dBFS and broadband coherence at or above 0.20. This cascade ensures reliable lag and polarity lock even when the declared default pose $(s_0, \mathbf{u}_0)$ is muted to negative infinity dBFS or gated silent, propagating the locked alignment cleanly across all stems including silent default-boundary stems.

Given dry excitation $x[n]$ and recorded wet return $y[n]$ after subtracting loopback offset $\hat{\tau}_{\text{loop}}$ , hybrid multi-regime alignment executes a strict three-step causal-preserving refinement solving integer/polarity onset, signed sub-sample lag correction $\Delta\tau \in [-1.5, +1.5]$ , clock drift in ppm, and linear converter gain $\hat{g}$ :

| Alignment Regime | Activation Condition | Peak Selection & Estimator |
| :--- | :--- | :--- |
| `CleanLinear` | Broadband linear coherence `gamma_lin >= 0.35`, positive peak | Normalized waveform cross-correlation peak |
| `PolarityInverted` | Broadband linear coherence `gamma_lin >= 0.35`, negative peak | Signed normalized cross-correlation peak (`\|R[k*]\|`, sign restored on `g_hat`) |
| `DispersiveAllPass` | Broadband linear coherence `gamma_lin >= 0.35`, dispersed phase | Coarse causal wavefront lock bounded ahead of signed parabolic sub-sample refinement |
| `NonlinearEnvelopeFallback` | Hard clipping or octave division pushes `gamma_lin < 0.35` | Stereo 6-pair Jacobi elliptic H1 Hilbert envelope cross-correlation |

First, the coarse causal wavefront probe determines earliest envelope/wavefront onset $\tau_{\text{coarse}}$ and polarity, then applies a strict causal onset alignment verification guard ensuring $\tau_{\text{coarse}}$ tracks actual wet causal impulse arrival rather than pre-response sidelobes or active `Live` 2× `HB31_LIVE`/`DECIM47_LIVE` (`PDC = 20/20/3`) and `Master` `DECIM63_MASTER` (`PDC = 38/32/3`) oversampler group-delay artifacts, preventing dispersive all-pass group delay from pulling alignment past causal arrival.

Next, 3-point parabolic vertex interpolation around magnitude peak $k^\star$ solves $\delta \in [-0.5, +0.5]$ inside $\Delta\tau = \mathrm{clamp}(k^\star + \delta - \tau_{\text{coarse}}, -1.5, +1.5)$ (setting $\delta = 0.0$ on flat plateaus where the denominator magnitude <= 1e-12), yielding aligned lag $\hat{\tau} = \max(0.0, \tau_{\text{coarse}} + \Delta\tau)$ :
$$\delta = \frac{\lvert R[k^\star - 1] \rvert - \lvert R[k^\star + 1] \rvert}{2\big(\lvert R[k^\star - 1] \rvert - 2 \lvert R[k^\star] \rvert + \lvert R[k^\star + 1] \rvert\big)} \in [-0.5, +0.5], \qquad \hat{\tau} = \max\big(0.0, \tau_{\text{coarse}} + \mathrm{clamp}(k^\star + \delta - \tau_{\text{coarse}}, -1.5, +1.5)\big)$$

Finally, 64-tap (`RADIUS = 32`) partition-of-unity Kaiser-sinc resampling with Kaiser shape parameter $\beta = 8.6$ and 512-phase linear interpolation aligns fractional delay onto the zero-phase `INPC` grid.

Dynamic ppm clock-drift compensation estimates leading and trailing fractional lags (`l_early`, `l_late`) over `[0..N/4)` and `[3N/4..N)` for N >= 24,000 samples using energy-weighted centroids (`c_early`, `c_late`), computing `ppm = 1e6 * (l_late - l_early) / max(c_late - c_early, 1000.0)`.

Polyphase drift resampling runs strictly when Law 0.A confirms `TimeInvariant` (`law0a_ltv_flag == false`), activating down to a 0.15 ppm deadband floor (`0.15 < |ppm| <= 250.0`) whenever both leading and trailing quarter coherences reach at least 0.95 (and retaining the 1.0 ppm floor for quarter coherences in `[0.75, 0.95)`), achieving < 0.02-sample accuracy at 48 kHz (`ref[qual.eval.jitter-floor]`).

---

## 2. Capture-Side Seeding & Five-Tier Qualification Integration

`r[train.capture.attention-and-qualification]`

Capture pipelines directly feed deterministic offline physics seeders without cross-device pretraining (`REQ-1.9`, [ADR-0030](../../adr/0030-sona-v5-seven-atom-interleaved-architecture.md)), bridging calibrated physical stems into the unified bi-level stop-gradient Matryoshka 7-atom variable-projection solver and the Five-Tier Fail-Fast Qualification Pyramid (`T0..T4`, `ref[train.pipeline.qualification-pyramid]`).

Because excited-bin linear `BLA` measures the cascade product $H_{\text{pre}}(\omega) H_{\text{post}}(\omega)$, capture preserves Regime 1's Schoukens odd-random multisine unexcited distortion bins $\lvert Y(\omega_{\text{unexc}}) \rvert$ —where broadband intermodulation generated inside strip saturators $S_c$ traverses strictly post-clip $H_{\text{post}}(\omega)$.

Combining $\lvert Y(\omega_{\text{unexc}}) \rvert$ with cross-stem common transfer invariance anchored on active Reference Pivot $w^\star$ for $P \ge 1$ —degenerating to the single snapshot when $P = 0$ —warm-starts Strip 0 post-clip `[L_4 -> M_4 -> L_5]` (and initial 16..64 1× T continuous-lag damped reflections) with $H_{\text{post}}$ and pre-clip Strip 0 `L_0..L_1` with $H_{\text{BLA}}(\omega_{\text{exc}}) / H_{\text{post}}$ , leaving all strip stages unlocked until each tier wire-snaps and locks (`ref[train.pipeline.physics-probe]`).

In parallel, capture-side physics probing detects pooled Q clocked ZOH track-and-hold sample-rate reduction (`zoh_rate_hz, zoh_hold_depth, kappa_h`) and staircase quantization bit-depth (`beta_q, gamma_bc`, routable pre-core and post-core at 1× host rate) strictly from aligned dry/wet plateau dwell statistics, high-frequency ZOH alias foldback images, and residual amplitude step spacing (`REQ-1.6`, `REQ-1.9`), handing the complete `{T, P, Q}` physics seed directly into the initial 64-bit model without blank-model resets:

| Capture / Seeding Interface | Normative Telemetry & Qualification Contract |
| :--- | :--- |
| **Unexcited-Bin Wiener–Hammerstein `H_pre / H_post` Split** | Combines Regime 1 odd-random multisine unexcited distortion bins `\|Y(w_unexc)\|` with cross-stem common transfer invariance anchored at Reference Pivot `w⋆` (`P >= 1`, or single snapshot when `P == 0`) to warm-start Strip 0 post-clip `[L_4 -> M_4 -> L_5]` (and 1× `T` reflections) with `H_post` and pre-clip Strip 0 `L_0..L_1` with `H_BLA(w_exc) / H_post` |
| **Audio-Driven Pooled `Q` ZOH / Staircase & `{T, P, Q}` Seed** | Detects clocked ZOH sample-rate reduction (`zoh_rate_hz`, `kappa_h`) and staircase quantization bit-depth (`beta_q`, `gamma_bc`) strictly from audio plateau, foldback, and residual-step telemetry (zero control-name or fixture heuristics), handing `{T, P, Q}` directly into initial 64-bit optimization |
| **Causal Delay Seeding & `HB31_LIVE` / `DECIM47_LIVE` Compensation** | Provides aligned causal onset telemetry via the Active Alignment Probe Cascade, subtracts active Live `D_os` (`20` at 44.1–192 kHz, `3` at 352.8–384 kHz) before two-phase 524,288-point FFT GCC-PHAT delay dictionary lookup across 1..240,000 samples (5.0 s at 48 kHz), and enforces `tau >= 4` on tier-causal `v_T -> Strip` returns |
| **Full-Coreset 4-Regime Warm-Carry Horizons (16,384 + >= 32,768 fr)** | Retains and decodes full 2.0–2.5 s (96,000–120,000-frame) `INPC`/`STMC` coresets across all enabled stationary stems for Stratified 4-Regime Warm-Carry Multiple-Shooting (16,384 active frames across R1..R4 with exact causal carry states) plus >= 32,768-frame continuous macro polish on temporal, dynamic, and LFO controls |
| **Sub-1.5 ms `PAFA` (`uatt_jnd`) Probe Acquisition** | Runs mid-session immediately after single-axis V-fold sweeps using empirical ERB/gain chord curvatures to place 2–4 follow-up probes on log-taper cliffs and 2D/3D ridges, and post-solve over packed 7,104 B CTLC Control Capsules (`D <= 128` + `z_head[0..8]`) with DuMouchel–Jones alias decomposition and sequential Schur downdating above 0.15 `uatt_jnd` inside <= 100-stem budgets |
| **Level-Invariant `SSM-LFO` Quad-Bus Extraction** | Excites a single 4.0 s (192,000 samples at 48 kHz, scaled 44.1..192 kHz) P = 1,024 periodic (46.875 Hz fundamental, 93.75..10,968.75 Hz) band-balanced spread-phase multisine whose settled interior certifies static time invariance directly while keeping `INPC` framing unchanged; applies synchronous P-sample boxcar averaging, 4-pole 25 Hz anti-aliasing filtering, mains-orthogonal 50/60 Hz harmonic projection, coreset stereo lag handoff (capped at 480 samples standalone), and global RMS normalization across 4 observables (Δlog E, incoherent-stereo 4-band contrast, signed ILD, signed lag-1 ITD) with aperiodic fallback, Harmonic-Manifold GLRT + BIC/MDL selection (α ≤ 1e-5), monotonic decay / brake gating, Pass 4 Log-`u8` inertia fitting (`tau_up`, `tau_dn`), and ±64 Hz shimmer detection |
| **Hub-Free V-Fold `MODE_A_SWEEP`, OA & `PAFA` Capsules** | Supplies stationary `INPC`/`STMC` stems, Strength-2 OA strata, `PAFA` (`uatt_jnd`) active interior probes, and antithetic 9-knot symmetric V-fold `MODE_A_SWEEP` trajectories directly to `w⋆`-anchored SIMO Circuit-Union seeding, MST-rooted Observable `PiSSA` `Subspace-LM` solves (4-Regime Warm-Carry Multiple-Shooting), and Helmert-gauge Joint Sparse Functional-ANOVA `AFARS` assembly (`STAT` + packed `W_s × 7,104 B` CTLC Control Capsules), reserving blind `OOD` holdouts strictly for `T4` qualification |
| **Creator Advisory UX (`FidelityAdvisoryReport`)** | Surfaces progressive, plain-English capture guidance (e.g., quiet noise-floor, analog harmonic spread, extreme delay tail, or phase repeatability advisories) without blocking export or signing (`ADR-0027`) |
| **Five-Tier Pyramid (`T0..T4`) Mapping** | Capture invariants, `CALB` pad math, and causal onset alignment gate `T0`/`T1`; single-effect and coupled/multi-rate synthetic fixtures (32..384 kHz, `DNWB`) gate `T2`/`T3`; physical blind `OOD` hardware captures gate `T4` |
