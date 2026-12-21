---
id: spec.sec.watermark-marketplace
title: "Forensic Watermarking, 3-Gate Anti-Cloning Pipeline & Marketplace Edge Infrastructure"
status: canonical
version: "5.0.0"
domain: security
rule_prefixes:
  - "r[sec.watermark."
  - "r[sec.anticlone."
  - "r[sec.preview."
  - "r[sec.edge."
requirements:
  - REQ-8.5
  - REQ-8.6
  - REQ-8.7
adrs:
  - ADR-0009
  - ADR-0022
  - ADR-0026
  - ADR-0030
  - ADR-0031
---

# Forensic Watermarking, 3-Gate Anti-Cloning Pipeline & Marketplace Edge Infrastructure

Complementing Cryptographic Provenance and Hardware Enclave DRM ([provenance and enclave DRM](provenance_and_enclave_drm.md), [`ADR-0009`](../../adr/0009-jcs-prefix-signing-hpke-and-preview-containment.md), [`ADR-0022`](../../adr/0022-sona-state-space-operator-and-webgpu-architecture.md), [`ADR-0026`](../../adr/0026-core-only-multirate-offline-and-crossbar-latency-invariance.md), [`ADR-0030`](../../adr/0030-sona-v5-seven-atom-interleaved-architecture.md), [`ADR-0031`](../../adr/0031-suite-agile-post-quantum-container-security.md)), this specification defines Pillar 3 (Dual-Mechanism Buyer Watermarking for SONA v5.0), Pillar 4 (the 3-Gate Anti-Cloning Pipeline), the Commercial Storefront Platform (`.dnam-prev`), and the Cloudflare and TiDB Edge Infrastructure. Together, these subsystems fulfill [`REQ-8.5`–`REQ-8.7`](../../requirements/system_goals_and_requirements.md#9-goal-8--model-provenance-hardware-drm-forensic-watermarking--marketplace-security).

---

## 1. Pillar 3: Forensic Traitor Tracing (< 0.2 ms Dual-Mechanism Buyer Watermarking)

### 1.1 Mechanism A — 0-ULP Signed-Permutation Strip Gauge & Continuous `SO(4)`/`SO(8)` Buyer Gauge

#### Mechanism A1 (Intra-Tier `SO(k)` & Reciprocal Modal Gauge) & Mechanism A2 (0-ULP Signed-Permutation Strip Gauge)

`r[sec.watermark.reciprocal-gauge]`

Mechanism A1 applies a buyer-specific intra-tier orthogonal/reciprocal gauge across each tier's homogeneous strip group (with $k \in \lbrace 1, 1, 2, 4 \rbrace$ added strips across Lite, Full, Pro, and Ultra, preserving lower-triangular `s_core_<t` highway sums and `REQ-5.6` prefix truncation at 0 ULP) and coupled post-S_3 `[L_4 -> M_4 -> L_5]` modal readout stages. Each post-S_3 modal readout channel applies a buyer multiplier $\eta_m = \kappa_m \in [0.5, 2.0]$ so stage coupling and stereo readout columns cancel identically:

$$b_{\gamma,m}^{(\text{buyer})} = \kappa_m b_{\gamma,m}^{(\text{master})}, \qquad c_{m,a}^{(\text{buyer})} = \frac{c_{m,a}^{(\text{master})}}{\kappa_m}, \qquad a \in \lbrace (\text{LP},L), (\text{BP},L), (\text{LP},R), (\text{BP},R) \rbrace$$

Because SONA v5.0 tiers append new `[L -> M -> D -> S] × 4 + [L_4 -> M_4 -> L_5]` strips and unified 1× T reflection taps strictly additively with zero prefix override blocks, inherited binary32 strip and reflection weights preserve gauge invariance within 1e-5 without prefix override transforms.

Mechanism A2 derives a prefix-independent signed-permutation lane vector $s \in \lbrace -1, +1 \rbrace$ across cumulative `[1, 2, 4, 8]` seven-atom strip lane ranges using SHA-256 over the buyer seed and owning tier index:

```text
For each tier t in 0..4 owning range [start_t .. end_t):
  digest_t = SHA-256("DNAM-WM-SONA-SIGN-V1:" || buyer_seed[32] || u8(t))  // 54 B input
  for bit_idx in 0 .. (end_t - start_t):
    s[start_t + bit_idx] = +1.0 if ((digest_t[bit_idx >> 3] >> (bit_idx & 7)) & 1) == 1 else -1.0
```

Encoders propagate signs across strip wire regions via IEEE-754 sign-bit XOR (`0x8000` on nonzero `fp16` magnitudes and negation on nonzero `f32`, leaving +0.0 untouched), paired with toggling the explicit `u16` `rect_sign_mask` bit for lane `l` whenever `s[lane] < 0.0`.

Because clamped AlgADAA1(4096) odd/even channels and demagnetized Stop/Play-ADAA1 hysteresis (`hyst_rho_fp16`, `hyst_eta_fp16`) preserve sign parity, asymmetric ParaLRU D_c envelopes (`tau_atk_inv_hz`, `tau_rel_inv_hz`) and `UnifiedLogKneeVca` are strictly even, C² `soft_rect` commutes with `rect_sign_mask`, and linear ZDF TPT-SVF stages are sign-equivariant, forward audio parity stays 0.000000 ULP across Arena 0..3 and commutes losslessly with tier stripping:

| SONA Wire Target | Per-Arena Strip Span | Sign-Flip Transformation |
| :--- | :--- | :--- |
| Seven-Atom Strip (`[L -> M -> D -> S] × 4 + [L_4 -> M_4 -> L_5]`) | 1 / 1 / 2 / 4 added strips in Arena 0..3 (1 / 2 / 4 / 8 cum.) | Multiply `w_in_mid/side`, `w_in_hwy`, `w_in_t`, and `lru_bias_drive_fp16[l]` by `s[lane]` (nonzero sign-bit XOR); toggle bit `l` of explicit `u16` `rect_sign_mask` whenever `s[lane] < 0.0`; multiply contractive `M_0..M_4` entries by `s_dst * s_src`; XOR `0x8000` on sign-odd single-lane `AFARS` target rows (`D_c.b_dyn`, `D_c.beta_signed`, `S_c.g_even`, both `y_knots` and `s_knots`); leave sign-even `hyst_rho_fp16` and `hyst_eta_fp16` unflipped under lane negation while swapping lane pairs `(0, 1) <-> (2, 3)` on `hyst_rho_fp16`, `hyst_eta_fp16`, `tau_atk_inv_hz`, and `tau_rel_inv_hz` under `SO(k)` lane-pair swaps; swap `unit_idx` in `target_ids` on intra-tier strip swaps (`2 <-> 3`, `4..7`); leave `lin_mix` and `log2_g_strip[0..8]` untouched |
| Strip-Highway & Crossbar Coupling | Arena 0..3 strip coupling matrices | Multiply odd inter-stage weights by `s_dst * s_src` and even/LRU weights by `s_dst`; leave scalar `g_strip[0..8]` gates untouched |
| `LinearReadout` Odd Linear Readout & `W_ro_head` | 28 features per strip in Arena 0..3 | Multiply odd `W_ro[28]` / `W_ro_head[8][2][28]` columns by `s[lane]`; leave even/LRU columns untouched (activating `DefaultOrigin`-muted lanes cleanly via `0 + delta != 0`) |

#### Control Plane Continuous `SO(4)`/`SO(8)` Rotation & Layer 2 Spectral Pole-Angle Phase Coding

`r[sec.watermark.orthogonal-gauge]`

The continuous buyer gauge applies orthogonal rotations $\mathbf{Q}_{\text{head}} \in SO(4)/SO(8)$ simultaneously across the fixed-offset Arena 0 AFARS dense `z_head[0..8]` sub-block (`sw_z_head_fp16`, `curve1d_z_head_fp16` knot values and slopes, `clique_z_head_fp16`, `dyn_z_head_fp16`) and every retained strip's `W_ro_head[8][2][28]`, achieving <= -110 dB external audio null across all control states while keeping `dbin_prefix` byte-identical:

| `SO(4)`/`SO(8)` Rotation Target | Arena Location / Indexing | Rotated Columns & Algebraic Closure Invariant |
| :--- | :--- | :--- |
| Arena 0 `AFARS` Dense `z_head[0..8]` | `sw_z_head_fp16`, `curve1d_z_head_fp16` (`y_knots` & `s_knots`), `clique_z_head_fp16`, `dyn_z_head_fp16` + per-strip `W_ro_head[8][2][28]` | Pair orthogonal `Q_head` in `SO(4)`/`SO(8)` on dense `z_head` rows with `Q_head^T` on every retained strip's `W_ro_head`; shared segment `w_j` and absence of nonlinear head clipping preserve `(Q z_head)^T (Q W_ro_head) === z_head^T W_ro_head` across all `(s, u, t)` (`<= -110 dB` post-fp16, < 0.1 ms `.dnam-prev`) |

Because every 1D segment shares its Möbius warp weight `w_j` across all 8 `z_head` modes and `z_head` evaluates strictly linearly, rotating `y_knots` and `s_knots` by `Q_head` preserves derivative linearity and isometric invariance (`<= -110 dB` external audio null) across the entire control manifold while Mechanism A2 signed-permutation strip gauges retain exact 0 ULP invariance.

Layer 2 post-S_3 `[L_4 -> M_4 -> L_5]` modal pole-angle phase coding perturbs hydrated modal angles within quantized 0.01 rad cells using a `[0.2, 0.8]` guard-band snap so quantized structural hashes remain 100% invariant:

| Step | Formula / Wire Mapping | Guard-Band & Extraction Invariant |
| :--- | :--- | :--- |
| **1. Carrier Bit Derivation** | `digest = SHA-256("DNAM-WM-PHASE-V1:" \|\| buyer_seed[32] \|\| u8(tier))` | Across `tier in 0..max_tiers`, `blk in 0..POST_S3_MODAL_BLOCKS_PER_TIER[tier]` (`[2, 2, 4, 8]` 4-lane post-`S_3` `[L_4, L_5]` blocks across `[1, 1, 2, 4]` added strips = `[8, 8, 16, 32]` added / `[8, 16, 32, 64]` cumulative modal biquads), and `lane in 0..4`: `chip_idx = blk * 4 + lane`, bit `(digest[(chip_idx / 8) & 31] >> (chip_idx & 7)) & 1` maps 1 to +1.0 and 0 to -1.0. |
| **2. Guard-Band Snap (`[0.2, 0.8]`)** | `cell = theta / 0.01`, `base = floor(cell)`, `frac = cell - base` | Before perturbing hydrated post-`S_3` modal pole angle `theta` (at block `(tier, blk, lane)` inside `[1e-3, pi - 1e-3]`), snap `frac < 0.2` up to `(base + 0.2) * 0.01` and `frac > 0.8` down to `(base + 0.8) * 0.01`, clamped inside `[1e-3, pi - 1e-3]`. |
| **3. Phase Perturbation** | `theta' = carrier_m + sign_bit * step_rad` (`0 <= step_rad <= 8.726646e-4 rad`, <= 0.05 deg) | Because `step_rad / 0.01 <= 0.0873 < 0.11`, marked angles stay in `[0.11, 0.89]` within the same 0.01 rad cell so `floor_1e2` stays 100% invariant with 0.00 dB pole-radius change. |
| **4. Forensic Extraction** | `carrier_m = guard-band-snapped theta_m`, `diff = theta_s - carrier_m` | During arena and black-box phase-coding extraction, skip unmodified masters where `\|theta_s - theta_m\| <= 1e-6` (`y = 0`, keeping `score == 0.0`); else emit `y = sign(diff)` if `\|diff\| > 1e-6`, otherwise 0. |

### 1.2 Mechanism B — Live-Carrier Two-Seed Arcsine Tardos Codebook & `fp16` ULP Survival Floor

`r[sec.watermark.tardos-code]`

Mechanism B embeds a live-carrier Two-Seed Arcsine Tardos codeword strictly across 4,720 live binary32 (`W_ro[28]` and 1× T reflection tap gains) and binary16 (`W_ro_head[8][2][28]` and the fixed-offset Arena 0 AFARS dense `z_head` sub-block) linear coordinates partitioned by cumulative tier bounds, deriving per-tier shared and buyer seeds via HMAC-SHA256 for each owning tier (`owning_tier = tier` encoded as a single `u8` byte).

Every Role A and Role B carrier byte offset across Arena 0..3 is derived at compile time from the canonical 64 B-aligned tier arena field offsets and statically verified for pairwise disjointness, arena bounds, and exclusion compliance so SONA v5.0 arena layouts never introduce hardcoded byte drift.

For threshold calibration, let $c_{\text{eff}} = \max(c_{\max}, 1)$, cutoff $\tau = \mathrm{clamp}(1 / (300 c_{\text{eff}}^2), 10^{-6}, 0.25)$, $\tau' = \arcsin(\sqrt{\tau})$ evaluated via the 4-term small-angle series `x * (1 + x^2*(1/6 + x^2*(3/40 + 5/112 * x^2)))`, and $\text{span} = \pi/2 - 2\tau'$.

Inside each tier `(start, end)`, encoders initialize two independent RFC 8439 `ChaCha20` streams (12-byte zero nonce and 32-bit block counter starting at 0) from `shared_seed` and `buyer_seed`, drawing consecutive 32-bit little-endian words normalized onto `(0, 1)` via $u_i, v_{ji} = (\mathrm{u32le} + 0.5) \cdot 2^{-32}$.

For every Role A prefix coordinate, encoders set `chips[idx] = 0.0`, set `accusation_weights[idx] = 0.0`, and do not advance either `ChaCha20` stream.

For every live Role B coordinate, encoders draw `(u_i, v_ji)`, compute $p_i = \mathrm{clamp}(\sin^2(\tau' + \text{span} \cdot u_i), \tau, 1 - \tau)$, and emit `chips[idx] = +1.0` with symmetric Škorić accusation weight $A_{ji} = +\sqrt{(1 - p_i) / p_i}$ when $v_{ji} < p_i$, or `chips[idx] = -1.0` with $A_{ji} = -\sqrt{p_i / (1 - p_i)}$ otherwise, leaving nonlinear strip trajectories and control descriptors unperturbed.

| Tier / Byte Arena | Element Type | Live-Carrier Arena Target (`tier_start + field_offset`) | Security Role & Strict Exclusions |
| :--- | :---: | :--- | :--- |
| Tier 0 (Arena 0) | `f32le` | `Strip 0` `W_ro[28]` base (224 B) and 1× `T` reflection tap gains (16 taps) | Live Role B binary32 carriers (excludes reflection lags and strip `L_0..L_5` poles) |
| Tier 0 (Arena 0) | `fp16` | `W_ro_head[8][2][28]` and fixed-offset Arena 0 `AFARS` dense `z_head` sub-block (`496` slots: `sw_z_head_fp16[0..8]` 64 + `curve1d_z_head_fp16[0..9][y_0..4]` 360 + `clique_z_head_fp16[0..2][0..4]` 64 + `dyn_z_head_fp16[0]` 8) | Live Role B binary16 carriers (`>= 2 * fp16_ulp`; masks `anchor_knot_idx` and inactive curves/switches) |
| Tier 1..3 (Arena 1..3) | `f32le` / `fp16` | Incremental strip `W_ro[28]` and incremental 1× `T` reflection tap gains (+16/tier) | Strictly additive Role B carriers per tier (zero prefix override blocks) |

All nonlinear strip trajectories, crossbar weights, control basis descriptors, and recursive poles remain strictly excluded from Tardos Role B perturbation:

| Excluded Subsystem | Protected Wire Fields & Byte Ranges |
| :--- | :--- |
| **Crossbar, `Q` & `D_0` Sensing** | Crossbar & `D_0` Sensing Block (`Q` quantizer/ZOH, `sense_*` / Log-Knee VCA / `Op-P` `T1+` fields) and crossbar coupling matrices |
| **Nonlinear Strip Core & `TransportQuad`** | All seven-atom strip nonlinear atoms (`L_0..L_5`, `M_0..M_4`, `D_0..D_3`, `S_0..S_3`, `hyst_rho_fp16`, `hyst_eta_fp16`, `rect_sign_mask`, `lin_mix`, `wf_mix`, `b_dyn`) and active `TransportQuad` blocks (`TRANSPORT_DELAY_BASES[0..4]`) |
| **Control Descriptors, Reflection Lags & Modal Poles** | Control clamp descriptors, `AFARS` header/knot grids/`pade_w_fp16`/target directories, Strip-Highway ingress weights, 1× `T` reflection continuous lags (`[16, 32, 48, 64]`), and strip `L_0..L_5` pole fields (`log2_fc`, `k`) |
| **`.dnam-bin` Prefix (`dbin_prefix`) & Framing** | Region 4 (0 B when `dbin_prefix_bytes > 0`), Region 5 `auth_extent`, and embedded `dbin_prefix` (`[dbin_offset..tier_start)`: `"DNBN"`, `"DBRM"` with `cext_len == 0`, `shared_controls`, `"TSYN"`) |

When a container embeds a Layer 0 prefix (`dbin_prefix_bytes > 0`), Region 4 (`shared_extent`) MUST equal zero bytes (0 B) while `dbin_prefix` precedes `tier_start` (Arena 0..3).

Tardos watermark embedding and extraction operate strictly on live Role B coordinates inside Arena 0..3, leaving `"DBRM"`, `shared_controls`, `"TSYN"`, reflection lags, crossbar, `D_0`, and `Q` untouched.

When issuing a watermarked buyer container with `dbin_prefix_bytes > 0` (`auth_kind == 1` or `.dnam-seal`), buyer issuance MUST recompute layer-0 `tier_arena_crc32c` and `prefix_crc32c` digests over the buyer arenas.

Outer DCRC `crc_dbin_prefix` and `crc_tiers`, along with buyer prefix commitments (`L_buyer`, `DAI2/DSA2`), then commit to the updated `dbin_prefix` while preserving creator `L_master` and `creator_signature` verbatim.

Retaining IEEE-754 binary16 storage for `W_ro_head` and the Arena 0 AFARS dense `z_head` sub-block preserves Tardos survival (`REQ-8.5`): because 10-bit half-precision mantissas erase sub-0.5 ULP shifts, every binary16 Role B coordinate $i$ with master weight $w_i$ enforces a minimum `2 * fp16_ulp(w_i)` amplitude floor (`rn_16` = round-to-nearest-even) paired with finite magnitude bounds (`|w_i| <= 65,504 - delta_i` and optional `delta_max` guard):

$$\Delta_i = \max\big(\epsilon_i, 2 \cdot \text{ulp}_{16}(w_i)\big), \qquad W_{\text{ro},i}^{(\text{buyer})} = \text{rn}_{16}\left(w_i + \Delta_i c_i^{(\text{buyer})}\right)$$

Buyer issuance always masks `k == anchor_knot_idx` on every 1D curve inside `curve1d_z_head_fp16` plus inactive curves and switches (setting `c_i = 0.0` and `A_{ji} = 0.0`) so Tardos never perturbs `y_knots[anchor] === 0.0` or breaks zero-MAC idle execution at $\mathbf{u}_0$.

The remaining active linear readout and zero-tail Role B carriers across the 4,720-coordinate codebook absorb Tardos perturbation so the `2 * ulp_16(w_i)` floor never alters default knobs or injects audible off-center drift.

This preserves non-erasure under binary32-to-binary16 rounding and matched-filter collusion scores giving $Z \gg 8.5$ across 4..16-buyer linear averaging and container tier stripping down to Lite. For `f32` coordinates, encoders apply $W_i^{(\text{buyer})} = W_i^{(\text{master})} + \epsilon_i c_i^{(\text{buyer})}$ with Role A coordinates strictly zeroed at $c_i = 0$.

For scalar uniform embedding, $\epsilon_i = \epsilon$. For EMR-masked perceptual envelopes, encoders map each Role B coordinate `idx` inside tier `(start, end)` via `role_b_word = (idx - start) - 16`, `vec4_idx = role_b_word / 4`, and `lane = role_b_word % 4`.

From that lane tuple, encoders compute `slot_32 = vec4_idx % 32`, `group_16 = slot_32 % 16`, and `feat_idx = tier * 64 + group_16 * 4 + lane` across 0..256, set $g_{\text{diag},i}$ to `gram_diag_256[feat_idx]`, and clamp $\epsilon_i$ to 0.0 on Role A and the 4,720..7,680 inactive tail:

$$\epsilon_i = \mathrm{clamp}\left(\frac{\max(\min(\epsilon_{\text{mask},L}, \epsilon_{\text{mask},R}), 0)}{\sqrt{\max(g_{\text{diag},i}, 10^{-12})}}, 5 \times 10^{-5}, 2 \times 10^{-4}\right)$$

### 1.3 License-Scoped Seed Derivation

`r[sec.watermark.seed-derivation]`

Using the length-framed `F(label, value)` encoding defined in [the cryptographic delegation specification](provenance_and_enclave_drm.md#23-two-certificate-suite-agile-delegation-chain--4-tier-cumulative-arena-digests) and a 32-byte secret key `K_wm`, encoders derive tier-scoped shared codebook and buyer-specific seeds via HMAC-SHA256. Here `owning_tier` in 0..3 identifies the tier slice that owns the embedded symbols so stripping higher tiers never alters retained-tier seeds:

```text
Shared Codebook Seed ("DNAM-WM-SHARED-SEED-V2"):
  F("domain", ASCII("DNAM-WM-SHARED-SEED-V2"))
  || F("sig_suite_id", u16le(sig_suite_id))
  || F("marketplace_pubkey", marketplace_public_key[2689])
  || F("watermark_key_id", watermark_key_id[16])
  || F("creator_signed_manifest_sha256", creator_signed_manifest_sha256[32])
  || F("model_id", model_id[16])
  || F("watermark_profile_sha256", watermark_profile_sha256[32])
  || F("owning_tier", u8(tier))

Buyer Seed ("DNAM-WM-BUYER-SEED-V2"):
  [Shared Codebook Seed fields with domain = "DNAM-WM-BUYER-SEED-V2"]
  || F("license_id", license_id[16])
  || F("buyer_id", buyer_id[16])

Watermark Profile Digest ("DNAM-WM-PROFILE-V1"):
  watermark_profile_sha256 = SHA256(
    F("domain", ASCII("DNAM-WM-PROFILE-V1")) || F("profile", profile_bytes))
```

In this transcript, `profile_bytes` (`exact_profile_bytes`) are canonical watermark-policy TLV or UTF-8 bytes passed identically by the license issuer and verifier without omission or ambiguity. The resulting digest binds directly into `watermark_profile_sha256` during seed derivation.

---

## 2. Pillar 4: 3-Gate Anti-Cloning Pipeline (< 50 ms Clone & Re-Capture Prevention)

`r[sec.anticlone.three-gate-pipeline]`

Every marketplace upload passes through a sequential three-gate screening pipeline before admission, combining sub-millisecond signature verification, gauge-invariant structural fingerprinting, and a synthetic probe check:

```mermaid
flowchart TD
    Upload["Uploaded v5.0 .dnam Model"] --> Gate1["Gate 1 (< 2 ms): Cryptographic Provenance<br/>Verify RFC 10073 Signatures & Dataset SHA-256"]
    Gate1 --> Gate2["Gate 2: Structural Fingerprint<br/>Compare Retained Tier-Local Components"]
    Gate2 --> Match{"Fingerprint Match?"}
    Match -- "Yes" --> Trace["Pillar 3 Forensic Extractor: Decode Buyer Watermark"]
    Trace --> Evid{"Independent Device-Source Evidence?"}
    Evid -- "Yes" --> Revoke["Revoke Identified Source Device from Future Licensing"]
    Evid -- "No" --> Hold["Flag License & Retain Evidence for Review (No Blind Device Revocation)"]
    Match -- "No" --> Gate3["Gate 3 (< 5 ms): Synthetic Transfer-Function Probe<br/>Compare Transfer Function & Ultrasonic Phase in Host SIMD"]
    Gate3 --> Clone{"Clone Detected?"}
    Clone -- "Yes" --> Block["Block Re-Captured Upload"]
    Clone -- "No" --> Pass["Admit Upload"]
```

| Ingestion Gate | Latency Budget | Verification & Revocation Policy |
| :--- | :---: | :--- |
| **Gate 1: Cryptographic Provenance** | < 2 ms | Verifies RFC 10073 `creator_signature`, `marketplace_receipt`, and `dataset_manifest_sha256`. |
| **Gate 2: Structural Fingerprint** | < 1 ms | Compares retained-tier structural fingerprints and extracts buyer watermarks. A device is revoked from future licensing only when independent evidence identifies that device as the leak source (`REQ-8.6`); a watermark or transferred file alone never triggers blind hardware revocation. |
| **Gate 3: Synthetic Probe** | < 5 ms | Renders a 2-second synthetic chirp probe in host SIMD to detect black-box re-captured clones. |

### 2.1 Tier-Local Coupled Modal & 1× Temporal Reflection Fingerprint Component

`r[sec.anticlone.cabinet-fingerprint]`

All structural parameter hashing and extraction MUST decode little-endian binary fields directly from their fixed byte offsets with strict bounds validation rather than assuming host endianness or unaligned pointer casts.

For each retained tier, tier-local fingerprint extraction collects the incremental 1× T reflection and post-S_3 `[L_4 -> M_4 -> L_5]` modal component of 15 * M_tier dimensions from incremental L/R reflection taps and 7 binary64 values per added post-S_3 modal biquad ([acoustic slice layout](../containers/dnam_binary_format.md#24-tier-local-projection--acoustic-slice-layout)). It canonicalizes -0.0 to +0.0 and fails closed on non-finite values:

| Tier | Incremental 1× `T` Reflections | Added Post-`S_3` Modal Slots (`M_tier`) | Component Dim (`15 * M_tier`) | Cumulative Dim |
| :--- | :---: | :---: | :---: | :---: |
| Lite | 16 damped taps | 8 | 120 `f64` | 120 |
| Full | +16 damped taps (32 cum.) | 8 (16 cum.) | 120 `f64` | 240 |
| Pro | +16 damped taps (48 cum.) | 16 (32 cum.) | 120 `f64` (top-8 invariants) | 360 |
| Ultra | +16 damped taps (64 cum.) | 32 (64 cum.) | 120 `f64` (top-8 invariants) | 480 |

```text
[(tau_refl_48k, refl_damp_pole, refl_gain_L, refl_gain_R) x 16, (r_pole, k_damp, floor_1e2(theta), b_modal*c_lp_l, b_modal*c_bp_l, b_modal*c_lp_r, b_modal*c_bp_r) x 8]
```

Here `floor_1e2(theta) = floor(theta * 100.0) * 0.01`, yielding `16 * 4 + 8 * 7 = 120` binary64 invariants per tier (`480` cumulative across Lite..Ultra).

The 224-D structural hash extractor emits a fixed 224-D (`56 * 4`) vector across tier slices `[56 * t .. 56 * (t + 1)]` for `t` in 0..4, zero-filling 0.0 for stripped tiers above `maximum_tier` and reading the top-16 Q-ranked populated post-S_3 `[L_4, L_5]` modal biquad slots per tier (`[8, 8, 16, 32]` added across Lite, Full, Pro, and Ultra, zero-padded to 16 on Lite and Full):

| Slice Range (`56 * t + ...`) | Width | Extracted Formula & Wire Invariant |
| :--- | :---: | :--- |
| `[0..16]` | 16 | `r_pole_{t,m} + 0.1 * floor_1e2(theta_{0,t,m})` across tier `t` hydrated post-`S_3` `[L_4, L_5]` modal poles, zero-padded to 16 (`r_pole` in `(0.0, 1.0)` from passive `svf_g`/`svf_k`) |
| `[16..32]` | 16 | `b_modal_{t,m} * (c_lp_L_{t,m} + c_lp_R_{t,m})` across tier `t` post-`S_3` modal readout channels, zero-padded to 16 |
| `[32..48]` | 16 | `b_modal_{t,m} * (c_bp_L_{t,m} + c_bp_R_{t,m})` across tier `t` post-`S_3` modal readout channels, zero-padded to 16 |
| `[48..52]` | 4 | `TransportQuad` `delay_samples[0..4]` invariants (bytes 0..16 of each quad header at `TRANSPORT_DELAY_BASES[t]`), read as finite IEEE-754 binary32 `f32le` floats widened to binary64 (0.0 if non-finite) |
| `[52..56]` | 4 | Incremental strip binary32 `W_ro[28]` segment squared norms (`sum(v^2)` over 4 equal segments of `[14, 14, 28, 56]` `f32le` weights spanning the `[56, 56, 112, 224]` stereo `W_ro` entries added in tier `t`) |

Because `b_modal * c_lp` and `b_modal * c_bp` cancel the Mechanism A1 multiplier $\kappa_m$ in exact arithmetic—and the 224-D structural hash quantizes each post-S_3 modal pole angle $\theta_m$ onto a $10^{-2}\text{ rad}$ grid via `floor_1e2` inside the `[0.2, 0.8]` guard band—this 224-D vector stays invariant under intra-tier `SO(k)` and reciprocal gauges, signed-permutation strip-lane flips, `SO(4)`/`SO(8)` rotations, Layer 2 phase coding, and black-box re-capture solver jitter.

---

## 3. Commercial Storefront Platform: Auditioning, Royalty Splits & Storefront Metadata

### 3.1 Storefront Auditioning & Preview Containment (`.dnam-prev`)

`r[sec.preview.containment]`

Commercial storefronts synthesize ephemeral Lite-only `.dnam-prev` containers directly at the edge from the master's Arena 0 prefix so prospective buyers can audition presets in a browser audio runtime without exposing Full, Pro, or Ultra weights or unrestricted parameter sweeps:

```mermaid
flowchart TD
    subgraph EdgeWorker ["Cloudflare Edge Worker (< 0.1 ms Stage-Fused On-Demand Synthesis)"]
        Vault["Private Master Vault (v5.0 .dnam Master)"] --> Strip["1. Physically Omit Full, Pro & Ultra Arenas<br/>(Retain Arena 0 Unified 2x Lite Controls)"]
        Strip --> Bound["2. Apply Preset-Anchored Control Bounds / Rank-r Subspace"]
        Bound --> Disp["3. Apply Stage-Fused Static Phase Dispersion & Session Watermark"]
        Disp --> Emit["Emit Ephemeral v5.0 .dnam-prev (container_kind: 'preview')"]
    end

    subgraph Browser ["Client Browser Sandbox Audio Runtime"]
        Emit --> Check{"container_kind == 'preview'?"}
        Check -- "DAW / Hardware Host (Load & Hot-Swap)" --> Reject["Fail-Fast: PreviewContainerRejected"]
        Check -- "Browser Audition Node" --> Play["Execute 48 kHz / 3 kHz Browser Audio Thread + Input Probe Guard"]
    end
```

| Protection Layer | Structural & Mathematical Specification (`REQ-8.7`) |
| :--- | :--- |
| **1. Dedicated Preview Type & High-Tier Omission** | Sets `container_kind: "preview"` (`"architecture": "sona"`, v5.0) and physically omits Full, Pro, and Ultra arenas while retaining unified Arena 0 2× Lite controls. Non-browser DAW and hardware hosts MUST reject preview containers (`PreviewContainerRejected`) on both initial load and live model hot-swap. |
| **2. Bounded Preview Controls & Fixed-Anchor Rank-r Containment** | Single control (`P = 1`): exposes a bounded continuous window `v in [v_0 - delta, v_0 + delta]` intersected with `[0, 1]` (`0 < delta <= 0.15`), or at most one additional observed safe switch option. Multiple controls (`P >= 2`): fixes a master-scoped anchor `a` and rank-r (`r < D_cont`) matrix `B`, permitting only `a + B t` across published previews while locking discrete switches. |
| **3. Stateless Stage-Fused Generation (< 0.1 ms)** | Synthesizes `.dnam-prev` payloads at the CDN edge directly from the master's Arena 0 Lite prefix and Lite `.dnam-bin` prefix (`tier_end_offsets[0]`, Region 4 = 0 B) via keyless tier stripping with zero per-session storage multiplication. |
| **4. Stage-Fused Static Phase Dispersion** | Perturbs post-`S_3` `[L_4 -> M_4 -> L_5]` / `Transport` phase response (`|20 log10 |H_disp(e^{jw})|| <= 0.05 dB`, `tau_g^(demo)(w) != tau_g^(master)(w)`) while preserving stability bounds. |
| **5. Dynamic Synthetic-Sweep & Impulse Input Guard** | Monitors 3 kHz crest factor and zero-crossing regularity (0 `FDIV`, 0 `FSQRT`), smoothly engaging phase flutter on synthetic probe stimuli while preserving natural musical playing. |
| **6. Black-Box Acoustic Watermarking & Session Binding** | Embeds HMAC-keyed sparse micro-echoes (`y_wm[n] = y[n] + sum beta_i y[n - d_i]`, `|beta_i| <= 10^(-42/20)`, `d_i in [120, 800]` samples) alongside session lease metadata. |

The dynamic probe guard and acoustic micro-echo watermark obey the following recurrence equations:

$$\gamma_{\text{crest}}[k] = \frac{\max_{n \in [0..15]} |x[16k + n]|}{p_{\text{rms}}[k] + \epsilon}, \qquad \sigma_{\text{zcr}}^2[k] = \frac{1}{M_z} \sum_{i=1}^{M_z} (z_i - \bar{z})^2$$

$$g_{\text{poison}}[k] = g_{\text{poison}}[k-1] + \alpha_{\text{engage}} \big(1.0 - g_{\text{poison}}[k-1]\big), \qquad \Delta\tau_{\text{flutter}}[n] = g_{\text{poison}}[k] \cdot A_{\text{flutter}} \sin(\omega_{\text{flutter}} n + \phi_k)$$

$$y_{\text{wm}}[n] = y[n] + \sum_{i=1}^{K_{\text{wm}}} \beta_i y[n - d_i], \qquad |H_{\text{clone}}(e^{j\omega})|^2 \approx |H_{\text{true}}(e^{j\omega})|^2 \left(1 + 2 \sum_{i=1}^{K_{\text{wm}}} \beta_i \cos(\omega d_i)\right)$$

### 3.2 Standardized `license_tier` Values & Automated Split Royalties (`royalty_splits`)

`r[sec.preview.royalty-splits]`

Inside the signed marketplace receipt, `license_tier` takes one of `"free"`, `"personal"`, `"commercial_studio"`, or `"oem_bundle"`. Multi-creator payouts populate `royalty_splits` as an array of `{ "recipient_id": string, "role": string, "share_bps": u16 }` entries whose `share_bps` values sum strictly to 10000 basis points (100%).

### 3.3 Clean Storefront Taxonomy Isolation via `user_metadata`

`r[sec.preview.storefront-metadata]`

Storefront catalog discovery fields reside exclusively inside `user_metadata["dnam.store"]` within the growable `DMU1` / `DME1` suffix so catalog edits never perturb `immutable_header_sha256`.

Standardized discovery keys include `product_slug`, `category`, `gear_modeled`, `tags`, `artwork_url`, and `demo_audio_urls`.

---

## 4. Cloud Edge Infrastructure, Logical Data Model & Stateless OEM Sealing Service

`r[sec.edge.data-model]`

The Cloudflare Workers and TiDB edge layer maintains one canonical master artifact per published model in R2 and synthesizes watermarked `.dnam` or `.dnam-seal` (`DNSL`) buyer deliverables statelessly at license issuance time. The logical relational schema tracks users, models, manifests, attested OEM vendors, registered hardware devices, licenses, and training credit jobs:

```mermaid
erDiagram
    USERS ||--o{ MODELS : "creates"
    USERS ||--o{ LICENSES : "purchases"
    USERS ||--o{ HARDWARE_DEVICES : "registers (N <= 5)"
    OEM_VENDORS ||--o{ HARDWARE_DEVICES : "attests via V3 SLH-DSA OemDeviceCertificate"
    MODELS ||--|| MODEL_MANIFESTS : "1:1 manifest & fingerprint index"
    MODELS ||--o{ LICENSES : "licensed via"
    LICENSES }o--o{ HARDWARE_DEVICES : "seals v5.0 .dnam-seal (DNSL) for"
```

| Logical Entity | Primary Key & Indexing Strategy | Core Attributes & Cryptographic Invariants |
| :--- | :--- | :--- |
| `users` | `id` (`BINARY(16)` UUIDv7), unique `handle` | `handle`, `display_name`, `creator_pubkey` (2,689 B RFC 10073 composite key), `sig_suite_id`, `is_verified` |
| `models` | `id` (`BINARY(16)`), cursor indices | `slug`, `format_kind`, `category_kind`, `allowed_profiles_mask`, `license_tier`, `price_cents` |
| `model_manifests` | `model_id` (`BINARY(16)`) | `r2_master_key`, `immutable_header_sha256`, `dataset_manifest_sha256`, `creator_signature`, `structural_fingerprint`, `allowed_oem_vendors_json` |
| `oem_vendors` | `id` (`VARCHAR(32)`, e.g. `'darkglass'`) | `display_name`, `oem_root_pubkey_slh_dsa_192s` (48 B pinned FIPS 205 root key), `api_key_sha256`, `max_devices_per_user` |
| `hardware_devices` | `device_id_hash` (`BINARY(16)`) | `oem_vendor`, `model_code`, `owner_user_id`, `recipient_pubkey_mlkem1024_p384` (1,665 B), `oem_sig_slh_dsa` (16,224 B), `assurance`, `status` |
| `licenses` | `id` (`BINARY(16)` UUIDv7) | `model_id`, `buyer_id`, `license_tier`, `protection_profile`, `watermark_key_id`, `watermark_profile_sha256` |
| `credit_wallets` & `training_jobs` | `user_id` / `id` (`BINARY(16)` UUIDv7) | `balance_credits`, `reserved_credits`, `parent_job_id`, `job_kind`, per-tier UATT advisory, `audit_report_json` |
