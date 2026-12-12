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
---

# Forensic Watermarking, 3-Gate Anti-Cloning Pipeline & Marketplace Edge Infrastructure

Complementing Cryptographic Provenance and Hardware Enclave DRM ([provenance and enclave DRM](provenance_and_enclave_drm.md), [`ADR-0009`](../../adr/0009-jcs-prefix-signing-hpke-and-preview-containment.md), [`ADR-0022`](../../adr/0022-sona-state-space-operator-and-webgpu-architecture.md), [`ADR-0026`](../../adr/0026-core-only-multirate-offline-and-crossbar-latency-invariance.md), [`ADR-0030`](../../adr/0030-sona-v5-seven-atom-interleaved-architecture.md)), this specification defines Pillar 3 (Dual-Mechanism Buyer Watermarking for SONA v5.0), Pillar 4 (the 3-Gate Anti-Cloning Pipeline), the Commercial Storefront Platform (`.dnam-prev`), and the Cloudflare and TiDB Edge Infrastructure. Together, these subsystems fulfill [`REQ-8.5`–`REQ-8.7`](../../requirements/system_goals_and_requirements.md#9-goal-8--model-provenance-hardware-drm-forensic-watermarking--marketplace-security).

---

## 1. Pillar 3: Forensic Traitor Tracing (< 0.2 ms Dual-Mechanism Buyer Watermarking)

### 1.1 Mechanism A — 0-ULP Signed-Permutation Strip Gauge & Continuous `SO(4)`/`SO(8)` Buyer Gauge

#### Mechanism A1 (Reciprocal `L_modal` Gauge) & Mechanism A2 (0-ULP Signed-Permutation Strip Gauge)

`r[sec.watermark.reciprocal-gauge]`

Mechanism A1 applies a buyer-specific reciprocal scaling gauge across all active All-Pass-Chained `L_modal` biquad banks (`[8, 16, 24, 32]` biquads across Lite, Full, Pro, and Ultra). Each biquad applies a buyer multiplier $\eta_m = \kappa_m \in [0.5, 2.0]$ so input gain and stereo residues cancel identically while leaving cascaded `T_sparse_ER` (8/16/24/32 taps), `onset_delay_samp`, and `c_cross_fp16` untouched:

$$b_{\gamma,m}^{(\text{buyer})} = \kappa_m b_{\gamma,m}^{(\text{master})}, \qquad c_{m,a}^{(\text{buyer})} = \frac{c_{m,a}^{(\text{master})}}{\kappa_m}, \qquad a \in \lbrace (\text{re},L), (\text{im},L), (\text{re},R), (\text{im},R) \rbrace$$

Because SONA v5.0 tiers append new `T_dense` taps, `L_modal` biquad banks, and `T_sparse_ER` taps strictly additively with zero prefix override blocks, inherited binary32 acoustic weights preserve reciprocal gauge invariance within 1e-5 without prefix override transforms.

Mechanism A2 derives a prefix-independent signed-permutation lane vector $s \in \lbrace -1, +1 \rbrace$ across cumulative `[1, 2, 4, 8]` seven-atom strip lane ranges using SHA-256 over the buyer seed and owning tier index:

```text
For each tier t in 0..4 owning range [start_t .. end_t):
  digest_t = SHA-256("DNAM-WM-SONA-SIGN-V1:" || buyer_seed[32] || u8(t))  // 54 B input
  for bit_idx in 0 .. (end_t - start_t):
    s[start_t + bit_idx] = +1.0 if ((digest_t[bit_idx >> 3] >> (bit_idx & 7)) & 1) == 1 else -1.0
```

Encoders propagate signs across strip wire regions via IEEE-754 sign-bit XOR (`0x8000` on nonzero `fp16` magnitudes and negation on nonzero `f32`, leaving +0.0 untouched), paired with toggling the explicit `u16` `rect_sign_mask` bit for lane `l` whenever `s[lane] < 0.0`.

Because clamped AlgADAA1(4096) odd/even channels preserve parity, `g_pre` and `SE-Bus` are strictly even, cyclic GLU cancels pair signs, ParaLRU `rho_i` and `C^2` `soft_rect` commute with `rect_sign_mask`, and Predictor-Corrector PHS `k_eff` is strictly even, forward audio parity stays 0.000000 ULP across Arena 0..3 and commutes losslessly with tier stripping:

| SONA Wire Target | Per-Arena Strip Span | Sign-Flip Transformation |
| :--- | :--- | :--- |
| Seven-Atom Strip (`[L -> M -> D -> S] × 4 + L_4`) | 1 / 1 / 2 / 4 added strips in Arena 0..3 (1 / 2 / 4 / 8 cum.) | Multiply `in_mid_weight_fp16[l]`, `in_side_weight_fp16[l]`, and `lru_bias_drive_fp16[l]` by `s[lane]` (nonzero sign-bit XOR); toggle bit `l` of explicit `u16` `rect_sign_mask` whenever `s[lane] < 0.0`; multiply `glu_mix_fp16[l]` by `s[lane] * s[rotl1(lane)]`; leave `svf_k_nl_fp16[l]`, `g0`, `g_inf`, `d_pre`, `se_*`, `lin_mix`, and `out_gain` untouched |
| Inter-Stage & Crossbar Coupling | Arena 0..3 strip coupling matrices | Multiply odd inter-stage weights by `s_dst * s_src` and even/LRU weights by `s_dst`; leave scalar `g_edge[0..8]` gates untouched |
| `LinearReadout` Odd Linear Readout & Split `W_ro_head` | 24 features per strip in Arena 0..3 | Multiply odd `W_ro` / `W_ro_head_odd` columns by `s[lane]`; leave `W_ro_head_even_lru` untouched (activating `StarCenter`-muted lanes cleanly via `0 + delta != 0`) |

#### Control Plane Continuous `SO(4)`/`SO(8)` Rotation & Layer 2 Spectral Pole-Angle Phase Coding

`r[sec.watermark.orthogonal-gauge]`

The continuous buyer gauge applies orthogonal rotations $\mathbf{Q}_{\text{head}} \in SO(4)/SO(8)$ on `z_head`/`W_ro_head` and optional $\mathbf{Q}_{\text{stage}} \in SO(8)$ on `z_stage`, achieving `<= -110 dB` external audio null across all control settings while keeping `dbin_prefix` byte-identical:

| `SO(4)`/`SO(8)` Rotation Target | Arena Location / Indexing | Rotated Columns & Strict Exclusions |
| :--- | :--- | :--- |
| Arena 0 `cp1_base.main_base[l][0..4]` | `ExactIntMainAccumulator` `CP1` contributors (inline or `"CP1\0"` overflow) | Rotate 4-float prefix `main_base[l][0..4]` across each `CP1` contributor; pair with `Q_head` on `W_ro_head` |
| Arena 0 `u_int_base[r][0..4]` | `ExactIntMainAccumulator` `U_int^base[:,0..4]` for row `r` in 0..4 | Rotate strictly elements 0..4 (16 B) of each row feeding `z_head[0..4]` |
| Unified Arena 0 `GRA` `z_head`/`z_stage` | `z_head[0..8]` and `z_stage[0..16]` readout/projection pairs | Pair orthogonal `Q_head`/`Q_stage` rotations with inverse transpose on `W_ro_head` and stage sensitivity matrices (`<= -110 dB` null) |

The rotation excludes `v_base` to preserve FM $0.5 \cdot ((\sum v_p z_p)^2 - \sum v_p^2 z_p^2)$ invariance. Because `Q_head` and `Q_stage` rotate binary32 inner products across `z_head`/`z_stage` and split `W_ro_head`, isometric invariance achieves `<= -110 dB` external audio null while Mechanism A2 signed-permutation strip gauges retain exact 0-ULP invariance.

Layer 2 `L_modal` pole-angle phase coding perturbs pole angles within quantized 0.01 rad cells using a `[0.2, 0.8]` guard-band snap (leaving `onset_delay_samp` and `c_cross_fp16` untouched) so quantized structural hashes remain 100% invariant:

| Step | Formula / Wire Mapping | Guard-Band & Extraction Invariant |
| :--- | :--- | :--- |
| **1. Carrier Bit Derivation** | `digest = SHA-256("DNAM-WM-PHASE-V1:" \|\| buyer_seed[32] \|\| u8(tier))` | Across `tier in 0..max_tiers`, `blk in 0..CONVOLVER_KAUTZ_BLOCKS_PER_TIER[tier]` (`[2, 1, 3, 2]`), and `lane in 0..4`: `chip_idx = blk * 4 + lane`, bit `(digest[(chip_idx / 8) & 31] >> (chip_idx & 7)) & 1` maps 1 to +1.0 and 0 to -1.0. |
| **2. Guard-Band Snap (`[0.2, 0.8]`)** | `cell = theta / 0.01`, `base = floor(cell)`, `frac = cell - base` | Before perturbing `theta` (at `Kautz block offset(tier, blk) + (8 + lane) * 4` in `[1e-3, pi - 1e-3]`), snap `frac < 0.2` up to `(base + 0.2) * 0.01` and `frac > 0.8` down to `(base + 0.8) * 0.01`, clamped inside `[1e-3, pi - 1e-3]`. |
| **3. Phase Perturbation** | `theta' = carrier_m + sign_bit * step_rad` (`0 <= step_rad <= 8.726646e-4 rad`, <= 0.05 deg) | Because `step_rad / 0.01 <= 0.0873 < 0.11`, marked angles stay in `[0.11, 0.89]` within the same 0.01 rad cell so `floor_1e2` stays 100% invariant with 0.00 dB pole-radius change. |
| **4. Forensic Extraction** | `carrier_m = guard-band-snapped theta_m`, `diff = theta_s - carrier_m` | During arena and black-box phase-coding extraction, skip unmodified masters where `\|theta_s - theta_m\| <= 1e-6` (`y = 0`, keeping `score == 0.0`); else emit `y = sign(diff)` if `\|diff\| > 1e-6`, otherwise 0. |

### 1.2 Mechanism B — Live-Carrier Two-Seed Arcsine Tardos Codebook & `fp16` ULP Survival Floor

`r[sec.watermark.tardos-code]`

Mechanism B embeds a live-carrier Two-Seed Arcsine Tardos codeword strictly across live binary32 (`W_ro`, `T_dense`, `L_modal`) and binary16 (`W_ro_head`, `GRA`) linear coordinates partitioned by cumulative tier bounds, deriving per-tier shared and buyer seeds via HMAC-SHA256 for each owning tier (`owning_tier = tier` encoded as a single `u8` byte).

Every Role A and Role B carrier byte offset across Arena 0..3 is derived at compile time from the canonical 64 B-aligned tier arena field offsets and statically verified for pairwise disjointness, arena bounds, and exclusion compliance so SONA v5.0 arena layouts never introduce hardcoded byte drift.

For threshold calibration, let $c_{\text{eff}} = \max(c_{\max}, 1)$, cutoff $\tau = \mathrm{clamp}(1 / (300 c_{\text{eff}}^2), 10^{-6}, 0.25)$, $\tau' = \arcsin(\sqrt{\tau})$ evaluated via the 4-term small-angle series `x * (1 + x^2*(1/6 + x^2*(3/40 + 5/112 * x^2)))`, and $\text{span} = \pi/2 - 2\tau'$.

Inside each tier `(start, end)`, encoders initialize two independent RFC 8439 `ChaCha20` streams (12-byte zero nonce and 32-bit block counter starting at 0) from `shared_seed` and `buyer_seed`, drawing consecutive 32-bit little-endian words normalized onto `(0, 1)` via $u_i, v_{ji} = (\mathrm{u32le} + 0.5) \cdot 2^{-32}$.

For every Role A prefix coordinate, encoders set `chips[idx] = 0.0`, set `accusation_weights[idx] = 0.0`, and do not advance either `ChaCha20` stream.

For every live Role B coordinate, encoders draw `(u_i, v_ji)`, compute $p_i = \mathrm{clamp}(\sin^2(\tau' + \text{span} \cdot u_i), \tau, 1 - \tau)$, and emit `chips[idx] = +1.0` with symmetric Škorić accusation weight $A_{ji} = +\sqrt{(1 - p_i) / p_i}$ when $v_{ji} < p_i$, or `chips[idx] = -1.0` with $A_{ji} = -\sqrt{p_i / (1 - p_i)}$ otherwise, leaving nonlinear strip trajectories and control descriptors unperturbed.

| Tier / Byte Arena | Element Type | Live-Carrier Arena Target (`tier_start + field_offset`) | Security Role & Strict Exclusions |
| :--- | :---: | :--- | :--- |
| Tier 0 (Arena 0) | `f32le` | `T_dense` early FIR taps (32/ch), `L_modal` biquad readouts (8 biquads), `W_ro` base | Live Role B binary32 carriers (excludes `T_sparse_ER[8]` and `L_modal` poles) |
| Tier 0 (Arena 0) | `fp16` | `W_ro_head` and unified Arena 0 `GRA` live linear weights | Live Role B binary16 carriers (`>= 2 * fp16_ulp`; masks `default_knobs`) |
| Tier 1..3 (Arena 1..3) | `f32le` / `fp16` | Incremental `T_dense`, `L_modal` readouts, and strip `W_ro`/`W_ro_head` | Strictly additive Role B carriers per tier (zero prefix override blocks) |

All nonlinear strip trajectories, crossbar weights, control basis descriptors, and recursive poles remain strictly excluded from Tardos Role B perturbation:

| Excluded Subsystem | Protected Wire Fields & Byte Ranges |
| :--- | :--- |
| **Crossbar, `Q` & `D_0` Sensing** | Crossbar & `D_0` Sensing Block (`Q` quantizer/ZOH, `sense_*` / Log-Knee VCA / `Op-P` `T1+` fields) and crossbar coupling matrices |
| **Nonlinear Strip Core & `TransportQuad`** | All seven-atom strip nonlinear atoms (`L`, `M`, `D`, `S`, `rect_sign_mask`, `g_pre`, `SE-Bus`, `lin_mix`, `out_gain`) and active `TransportQuad` blocks (`TRANSPORT_DELAY_BASES[0..4]`) |
| **Control Descriptors, `T_sparse_ER` & `L_modal` Poles** | `U_int`, `CP1`, `trust_radius_mh`, `opt_to_lr`, cascaded `T_sparse_ER` (8/16/24/32), 2-basis FIR morph, `onset_delay_samp[4]`, `c_cross_fp16[4]`, and `L_modal` pole fields (`log2_fc`, `k`) |
| **`.dnam-bin` Prefix (`dbin_prefix`) & Framing** | Region 4 (0 B when `dbin_prefix_bytes > 0`), Region 5 `auth_extent`, and embedded `dbin_prefix` (`[dbin_offset..tier_start)`: `"DNBN"`, `"DBRM"` with `cext_len == 0`, `shared_controls`, `"TSYN"`) |

When a container embeds a Layer 0 prefix (`dbin_prefix_bytes > 0`), Region 4 (`shared_extent`) MUST equal zero bytes (0 B) while `dbin_prefix` precedes `tier_start` (Arena 0..3).

Tardos watermark embedding and extraction operate strictly on live Role B coordinates inside Arena 0..3, leaving `"DBRM"`, `shared_controls`, `"TSYN"`, `T_sparse_ER`, crossbar, `D_0`, and `Q` untouched.

When issuing a watermarked buyer container with `dbin_prefix_bytes > 0` (`auth_kind == 1` or `.dnam-seal`), buyer issuance MUST recompute layer-0 `tier_arena_crc32c` and `prefix_crc32c` digests over the buyer arenas.

Outer DCRC `crc_dbin_prefix` and `crc_tiers`, along with buyer prefix commitments (`L_buyer`, `DAI1/DSA1`), then commit to the updated `dbin_prefix` while preserving creator `L_master` and `creator_signature` verbatim.

Retaining IEEE-754 binary16 storage for `W_ro_head` and `GRA` preserves Tardos survival (REQ-8.5): because 10-bit half-precision mantissas erase sub-0.5 ULP shifts, every binary16 Role B coordinate $i$ with master weight $w_i$ enforces a minimum `2 * fp16_ulp(w_i)` amplitude floor (`rn_16` = round-to-nearest-even) paired with finite magnitude bounds (`|w_i| <= 65,504 - delta_i` and optional `delta_max` guard):

$$\Delta_i = \max\big(\epsilon_i, 2 \cdot \text{ulp}_{16}(w_i)\big), \qquad W_{\text{ro},i}^{(\text{buyer})} = \text{rn}_{16}\left(w_i + \Delta_i c_i^{(\text{buyer})}\right)$$

Buyer issuance always masks `stage_latent_mods_fp16[0..8]` (`default_knobs`, Tardos coordinates 383..391, setting `c_i = 0.0` and `A_{ji} = 0.0`) and likewise masks coordinates carrying active nonzero master weights (`|w_i| >= 1e-4`) inside `stage_latent_mods_fp16[48..80]` (431..463) or `stage_latent_ctrl_ultra_fp16[0..160]` (5,619..5,779).

The remaining > 2,200 linear readout and zero-tail Role B carriers absorb Tardos perturbation so the `2 * ulp_16(w_i)` floor never alters default knobs or injects audible off-center drift.

This preserves non-erasure under binary32-to-binary16 rounding and matched-filter collusion scores giving $Z \gg 8.5$ across 4..16-buyer linear averaging and container tier stripping down to Lite. For `f32` coordinates, encoders apply $W_i^{(\text{buyer})} = W_i^{(\text{master})} + \epsilon_i c_i^{(\text{buyer})}$ with Role A coordinates strictly zeroed at $c_i = 0$.

For scalar uniform embedding, $\epsilon_i = \epsilon$. For EMR-masked perceptual envelopes, encoders map each Role B coordinate `idx` inside tier `(start, end)` via `role_b_word = (idx - start) - 16`, `vec4_idx = role_b_word / 4`, and `lane = role_b_word % 4`.

From that lane tuple, encoders compute `slot_32 = vec4_idx % 32`, `group_16 = slot_32 % 16`, and `feat_idx = tier * 64 + group_16 * 4 + lane` across 0..256, set $g_{\text{diag},i}$ to `gram_diag_256[feat_idx]`, and clamp $\epsilon_i$ to 0.0 on Role A and the 5,871..7,680 tail:

$$\epsilon_i = \mathrm{clamp}\left(\frac{\max(\min(\epsilon_{\text{mask},L}, \epsilon_{\text{mask},R}), 0)}{\sqrt{\max(g_{\text{diag},i}, 10^{-12})}}, 5 \times 10^{-5}, 2 \times 10^{-4}\right)$$

### 1.3 License-Scoped Seed Derivation

`r[sec.watermark.seed-derivation]`

Using the length-framed `F(label, value)` encoding defined in [the cryptographic delegation specification](provenance_and_enclave_drm.md#23-two-certificate-ed25519-delegation-chain--4-tier-cumulative-arena-digests) and a 32-byte secret key `K_wm`, encoders derive tier-scoped shared codebook (356 B message) and buyer-specific (429 B message) seeds via HMAC-SHA256. Here `owning_tier` in 0..3 identifies the tier slice that owns the embedded symbols so stripping higher tiers never alters retained-tier seeds:

```text
Shared Codebook Seed ("DNAM-WM-SHARED-SEED-V1"):
  F("domain", ASCII("DNAM-WM-SHARED-SEED-V1"))
  || F("marketplace_pubkey_ed25519", marketplace_public_key[32])
  || F("watermark_key_id", watermark_key_id[16])
  || F("creator_signed_manifest_sha256", creator_signed_manifest_sha256[32])
  || F("model_id", model_id[16])
  || F("watermark_profile_sha256", watermark_profile_sha256[32])
  || F("owning_tier", u8(tier))

Buyer Seed ("DNAM-WM-BUYER-SEED-V1"):
  [Shared Codebook Seed fields with domain = "DNAM-WM-BUYER-SEED-V1"]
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
    Upload["Uploaded v5.0 .dnam Model"] --> Gate1["Gate 1 (< 0.1 ms): Cryptographic Provenance<br/>Verify Ed25519 Signatures & Dataset SHA-256"]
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
| **Gate 1: Cryptographic Provenance** | < 0.1 ms | Verifies `creator_signature`, `marketplace_receipt`, and `dataset_manifest_sha256`. |
| **Gate 2: Structural Fingerprint** | < 1 ms | Compares retained-tier structural fingerprints and extracts buyer watermarks. A device is revoked from future licensing only when independent evidence identifies that device as the leak source (`REQ-8.6`); a watermark or transferred file alone never triggers blind hardware revocation. |
| **Gate 3: Synthetic Probe** | < 5 ms | Renders a 2-second synthetic chirp probe in host SIMD to detect black-box re-captured clones. |

### 2.1 Tier-Local `T_dense` & `L_modal` Fingerprint Component

`r[sec.anticlone.cabinet-fingerprint]`

All structural parameter hashing and extraction MUST decode little-endian binary fields directly from their fixed byte offsets with strict bounds validation rather than assuming host endianness or unaligned pointer casts.

For each retained tier, tier-local fingerprint extraction collects the incremental `T_dense` and `L_modal` component of 15 * M_tier dimensions from incremental L/R early FIR taps and 7 binary64 values per added `L_modal` biquad ([acoustic slice layout](../containers/dnam_binary_format.md#24-tier-local-projection--acoustic-slice-layout)). It canonicalizes -0.0 to +0.0 and fails closed on non-finite values, decoding `onset_delay_samp` strictly as `u16le` widened to `f64`:

| Tier | Incremental `K_fir` (L/R Taps) | Added `L_modal` Biquads (`M_tier`) | Component Dim (`15 * M_tier`) | Cumulative Dim |
| :--- | :---: | :---: | :---: | :---: |
| Lite | 32 (64 taps) | 8 | 120 `f64` | 120 |
| Full | 16 (32 taps) | 8 | 120 `f64` | 240 |
| Pro | 48 (96 taps) | 8 | 120 `f64` | 360 |
| Ultra | 32 (64 taps) | 8 | 120 `f64` | 480 |

```text
[b_early_L[0..K_fir-1], b_early_R[0..K_fir-1], (r_low, f64(onset_delay_samp_u16), floor_1e2(theta), b_gamma*c_re_l, b_gamma*c_im_l, b_gamma*c_re_r, b_gamma*c_im_r) x M_tier]
```

Here `floor_1e2(theta) = floor(theta * 100.0) * 0.01`.

The 224-D structural hash extractor emits a fixed 224-D (`56 * 4`) vector across tier slices `[56 * t .. 56 * (t + 1)]` for `t` in 0..4, zero-filling 0.0 for stripped tiers above `maximum_tier` and reading only the populated `[8, 4, 12, 8]` Kautz slots per tier:

| Slice Range (`56 * t + ...`) | Width | Extracted Formula & Wire Invariant |
| :--- | :---: | :--- |
| `[0..16]` | 16 | `r_low_{t,m} + 0.1 * floor_1e2(theta_{0,t,m})` across tier `t` Kautz pairs, zero-padded to 16 (retiring `+ 0.5 * dr_{t,m}` since `r_base_48k[m] = clamp(r_low[m], 0.0, 0.9995)` and bytes 16..32 store `onset_delay_samp` + `c_cross_fp16`) |
| `[16..32]` | 16 | `b_gamma_{t,m} * (c_re_L_{t,m} + c_re_R_{t,m})` across tier `t` Kautz pairs, zero-padded to 16 |
| `[32..48]` | 16 | `b_gamma_{t,m} * (c_im_L_{t,m} + c_im_R_{t,m})` across tier `t` Kautz pairs, zero-padded to 16 |
| `[48..52]` | 4 | `TransportQuad` `delay_samples[0..4]` invariants (bytes 0..16 of each quad header at `TRANSPORT_DELAY_BASES[t]`), read as finite IEEE-754 binary32 `f32le` floats widened to binary64 (0.0 if non-finite) |
| `[52..56]` | 4 | `LinearReadout` `fp16` `W_readout` segment squared norms (`sum(v^2)` over 4 equal segments of `[48, 72, 96, 120]` `u16` weights spanning `[192, 288, 384, 480]` `W_ro,0` entries of tier `t`) |

Because `b_gamma * c_re` and `b_gamma * c_im` cancel the Mechanism A1 multiplier $\kappa_m$ in exact arithmetic—and the 224-D structural hash quantizes each Kautz pole angle $\theta_m$ onto a $10^{-2}\text{ rad}$ grid via `floor_1e2` inside the `[0.2, 0.8]` guard band while dropping `dr`—this 224-D vector stays invariant under reciprocal gauge watermarking, 40-lane sign flips, `SO(4)` rotations, Layer 2 phase coding, and black-box re-capture solver jitter.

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
| **4. Stage-Fused Static Phase Dispersion** | Perturbs `L_modal` / `Transport` phase response (`|20 log10 |H_disp(e^{jw})|| <= 0.05 dB`, `tau_g^(demo)(w) != tau_g^(master)(w)`) while preserving stability bounds. |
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
    OEM_VENDORS ||--o{ HARDWARE_DEVICES : "attests via V2 OemDeviceCertificate"
    MODELS ||--|| MODEL_MANIFESTS : "1:1 manifest & fingerprint index"
    MODELS ||--o{ LICENSES : "licensed via"
    LICENSES }o--o{ HARDWARE_DEVICES : "seals v5.0 .dnam-seal (DNSL) for"
```

| Logical Entity | Primary Key & Indexing Strategy | Core Attributes & Cryptographic Invariants |
| :--- | :--- | :--- |
| `users` | `id` (`BINARY(16)` UUIDv7), unique `handle` | `handle`, `display_name`, `creator_pubkey` (32 B Ed25519), `is_verified` |
| `models` | `id` (`BINARY(16)`), cursor indices | `slug`, `format_kind`, `category_kind`, `allowed_profiles_mask`, `license_tier`, `price_cents` |
| `model_manifests` | `model_id` (`BINARY(16)`) | `r2_master_key`, `immutable_header_sha256`, `dataset_manifest_sha256`, `creator_signature`, `structural_fingerprint`, `allowed_oem_vendors_json` |
| `oem_vendors` | `id` (`VARCHAR(32)`, e.g. `'darkglass'`) | `display_name`, `oem_pubkey_ed25519` (32 B pinned root key), `api_key_sha256`, `max_devices_per_user` |
| `hardware_devices` | `device_id_hash` (`BINARY(16)`) | `oem_vendor`, `model_code`, `owner_user_id`, `pubkey_x25519`, `oem_sig_ed25519`, `assurance`, `status` |
| `licenses` | `id` (`BINARY(16)` UUIDv7) | `model_id`, `buyer_id`, `license_tier`, `protection_profile`, `watermark_key_id`, `watermark_profile_sha256` |
| `credit_wallets` & `training_jobs` | `user_id` / `id` (`BINARY(16)` UUIDv7) | `balance_credits`, `reserved_credits`, `parent_job_id`, `job_kind`, per-tier UATT advisory, `audit_report_json` |
