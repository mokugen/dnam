---
id: spec.container.dnam
title: ".dnam Hybrid Binary Container & < 50 ns Zero-Copy Hardware Loader"
status: canonical
version: "5.0.0"
domain: containers
rule_prefixes:
  - "r[container.dnam."
requirements:
  - REQ-2.5
  - REQ-5.1
  - REQ-5.6
  - REQ-6.1
  - REQ-8.1
  - REQ-8.5
  - REQ-8.8
adrs:
  - ADR-0007
  - ADR-0009
  - ADR-0020
  - ADR-0022
  - ADR-0026
  - ADR-0027
  - ADR-0030
  - ADR-0031
---

# `.dnam` Hybrid Binary Container & < 50 ns Zero-Copy Hardware Loader

DNAM defines five companion 64 B cache-line and SIMD-aligned v5.0 (`"architecture": "sona"`) binary container formats across a three-layer stack using declarative little-endian binary records. Together these containers satisfy [REQ-2.5](../../requirements/system_goals_and_requirements.md), [REQ-5.1, REQ-5.6](../../requirements/system_goals_and_requirements.md#6-goal-5--single-run-slimmable-multi-tier-architecture-lite--full--pro--ultra), [REQ-6.1](../../requirements/system_goals_and_requirements.md#7-goal-6--real-time-commodity-hardware-budget--execution-constraints), [REQ-8.1, REQ-8.5, REQ-8.8](../../requirements/system_goals_and_requirements.md#9-goal-8--model-provenance-hardware-drm-forensic-watermarking--marketplace-security), [ADR-0007](../../adr/0007-exact-integer-control-bus-and-tempo-inversion.md), [ADR-0009](../../adr/0009-jcs-prefix-signing-hpke-and-preview-containment.md), [ADR-0020](../../adr/0020-modular-monorepo-and-dnam-proj-container.md), [ADR-0022](../../adr/0022-sona-state-space-operator-and-webgpu-architecture.md), [ADR-0026](../../adr/0026-core-only-multirate-offline-and-crossbar-latency-invariance.md), [ADR-0027](../../adr/0027-min-phase-erblet-uatt-metrics-and-advisory-fidelity.md), [ADR-0030](../../adr/0030-sona-v5-seven-atom-interleaved-architecture.md), and [ADR-0031](../../adr/0031-suite-agile-post-quantum-container-security.md).

---

## 1. Hybrid Binary Container Wire Framing & < 50 ns Zero-JSON Hardware Fast-Path

`r[container.dnam.wire-framing]`

Every v5.0 container enforces declarative little-endian framing, strict 64 B alignment at every binary region boundary, and fail-closed validation prior to audio rendering. Real-time virtual machines load bare `.dnam-bin` images (`"DNBN"`) or zero-copy embedded slices inside `.dnam` wrappers into L1D-resident memory in < 50 ns without executing a JSON parser on the audio thread.

### 1.1 Companion v5.0 Container Formats

`r[container.dnam.formats]`

All five companion v5.0 formats use packed little-endian binary record layouts with fixed 64 B region alignment and explicit byte offsets across the three-layer architecture (Layer 0 `.dnam-bin`, Layer 1 `.dnam` / `.dnam-seal` / `.dnam-prev`, and Layer 2 `.dnam-proj`).

Loaders validate header fields fail-closed and reject any container with `version_major != 5`, `version_minor != 0`, or a non-`"sona"` architecture using `UnsupportedVersion`.

| Container Format | Magic / Kind | Version & Architecture | Primary Role & Payload Summary | Canonical Cross-Reference |
| :--- | :--- | :--- | :--- | :--- |
| `.dnam-bin` | `"DNBN"` | v5.0, `"sona"` | Layer 0 zero-JSON VM binary carrying 64 B `"DNBN"` header, 64 B `"DBRM"` runtime metadata, `shared_controls`, `"TSYN"` tempo array, and nested continuous-time Arena 0..3 payloads (`§1.4`) | This specification (`§1.4`) |
| `.dnam` | `"DNAM"` | v5.0, `"sona"` | Layer 1 runtime shell wrapping verbatim embedded `.dnam-bin` (at `dbin_offset`, Region 4 == 0 B) alongside 64 B preamble, 128 B directory, RFC 8785 JCS header, Region 5 `auth_extent`, and `DMU1` + `DMUE` suffix | This specification (`§1.2–§1.3`) |
| `.dnam-proj` | `"DNPJ"` | v5.0, `"sona"` | Layer 2 cloud-ready Capture Vault front-loading a 64 B preamble, SHA-256 chunk directory, and JCS manifest alongside `CALB`, `SPCM`, `INPC`/`STMC` 2.0–2.5 s fp32 capsules, `STAT`, `GRAS`, `WGHT`, and `AUTH` | [project_container_format.md](project_container_format.md) |
| `.dnam-seal` | `"DNSL"` | v5.0 | Opaque 64 B-aligned OEM hardware-enclave wrapper using `EnclaveSealed`, `DSA2` manifest, optional verbatim `dbin_prefix` inside `logical_prefix` (`DAI2`-signed), and `DME1` + `DMUE` suffix | [provenance_and_enclave_drm.md §3](../security/provenance_and_enclave_drm.md#3-pillar-2-hardware-enclave--oem-drm-oemdevicecertificate-attestation--dnam-seal-dnsl-wrapper) |
| `.dnam-prev` | `container_kind: "preview"` | v5.0, `"sona"` | Lite-only storefront auditioning container synthesized in < 0.1 ms from Arena 0 (`Strip 0` `SO(4)` gauge + flat-magnitude `[1, -k, 1]` all-pass perturbation on `L_0..L_3`), physically omitting Full, Pro, and Ultra payloads | [watermarking_and_marketplace.md §3](../security/watermarking_and_marketplace.md#3-commercial-storefront-platform-auditioning-royalty-splits--storefront-metadata) |

When a `.dnam` wrapper embeds an aligned `.dnam-bin` prefix (`dbin_prefix_bytes > 0` after Region 5), Region 4 (`shared_extent`) has zero length so control descriptors reside once inside `dbin_prefix`. When absent, Region 4 stores the `P` × 64 B control descriptor table.

Region 5 (`auth_extent`) holds a 64-byte DCRC Authentication Record (`"DCRC"`) storing `crc_dbin_prefix` at bytes 32..36 when an embedded Layer 0 prefix is active. Authentication flags track creator signatures (`FLAG_HAS_SIGNATURES`) and ChaCha20 encryption over `[tier_start..retained_end]` (`FLAG_ENCRYPTED_ARENA`); Open containers may instead use suite-agile `DAU2`.

All four nested fixed-shape tier payloads obey Lite ⊂ Full ⊂ Pro ⊂ Ultra (1, 2, 4, or 8 homogeneous `[L -> M -> D -> S] × 4 + [L_4 -> M_4 -> L_5]` strips carrying 8 / 16 / 32 / 64 stereo lanes and 28 readout features/strip) across Core-Only 2-mode multirate (`HB31_LIVE` + `DECIM47_LIVE` 2× / Master 4× `HB63+z^-1+HB23+Box2` + `DECIM63_MASTER` under unconditional `f_{s,vm} == f_{s,host}`).

Active-hot L1D working sets compile to exact `SONA_V5_HOT_L1D_BYTES` footprints of 4,160 / 6,784 / 12,032 / 21,504 B (65 / 106 / 188 / 336 CL, strictly inside 4,608 / 8,192 / 16,384 / 32,768 B L1D ceilings; 14× Lite = 56.88 KiB <= 64 KiB, 448 B Lite headroom), while `.dnam-bin` cumulative tier payloads compile to exact `ARENA_TIER_BYTES` footprints of 15,552 / 18,624 / 24,320 / 35,264 B across Lite, Full, Pro, and Ultra. Arena 0 (15,552 B) contains the unified all-tier 11,968 B AFARS ControlBus table (magic `"AFV5"`, up to 128 tier-sorted unaliased targets + dense `z_head[0..8]`) and binary32 base `W_ro[28]` (224 B/strip).

```mermaid
flowchart LR
    subgraph Header ["1. Fixed Preamble, Directory, Signed Header & Auth (Little-Endian v5.0)"]
        direction TB
        P["Region 1 (0..63, 64 B): Container Preamble<br/>Magic DNAM, Version 5.0, Profile, AuthKind, MaxTier, Train SR"]
        D["Region 2 (64..191, 128 B): Chunk Directory<br/>u64le Offsets, dbin_offset/dbin_prefix_bytes & 4 Original Tier Ends"]
        H["Region 3 (192..): RFC 8785 JCS Header + Opt. Region 4 (0 B w/ dbin)<br/>+ Region 5 auth_extent (DCRC w/ crc_dbin_prefix or Open DAU2)"]
        P --> D --> H
    end

    subgraph DbinPrefix ["2. Optional Embedded Layer 0 VM Prefix (dbin_offset..tier_start)"]
        DB["64 B DNBN Header + 64 B DBRM Metadata<br/>+ shared_controls (P x 64 B) + 40 B x N TSYN Array (subdivision_override OK)"]
    end

    subgraph Arenas ["3. Contiguous 64B-Aligned Constant-Size SONA v5.0 Tier Payloads (tier_start..tier_end)"]
        direction TB
        A0["Arena 0 (Lite, 15,552 B Wire / 4,160 B Hot L1D):<br/>512 B Meta & Pooled P/Q + 2,624 B Strip 0 (f32 W_ro[28] + Play-ADAA1) + 256 B 16 1x T Reflections + 192 B T Quad 0 + 11,968 B Unified AFARS ControlBus & Dense z_head[0..8]"]
        A1["Arena 1 (Full Delta +3,072 B = 18,624 B / 6,784 B Hot L1D):<br/>+2,624 B Strip 1 (reads s_core_<1, 2 strips) + 256 B 16 1x T Reflections (32) + 192 B T Quad 1 + 8 Schroeder"]
        A2["Arena 2 (Pro Delta +5,696 B = 24,320 B / 12,032 B Hot L1D):<br/>+5,248 B Strips 2..3 (read s_core_<2, 4 strips) + 256 B 16 1x T Reflections (48) + 192 B T Quad 2 + 12 Schroeder"]
        A3["Arena 3 (Ultra Delta +10,944 B = 35,264 B / 21,504 B Hot L1D):<br/>+10,496 B Strips 4..7 (read s_core_<3, 8 strips) + 256 B 16 1x T Reflections (64) + 192 B T Quad 3 + 16 Schroeder"]
        A0 --> A1 --> A2 --> A3
    end

    subgraph Suffix ["4. Growable Mutable Suffix"]
        M["DMU1 Frame + 16 B Mutable Footer (DMUE)<br/>Presets & Open user_metadata (.dnam-seal uses DME1)"]
    end

    Header --> DbinPrefix --> Arenas --> Suffix
```

```text
+-----------------------------------------------------------------------+ 0x0000 (Byte 0, 64B-aligned)
| 1. Container Preamble (64 B, 64-byte aligned, little-endian)          |
|    • 0..4:   magic = "DNAM" (.dnam-seal uses DNSL Outer Preamble)     |
|    • 4..8:   version_major = 5 (u16le), version_minor = 0 (u16le)     |
|    • 8..12:  protection_profile(u8), auth_kind(u8), maximum_tier(u8)  |
|    • 12..16: sample_rate_train_hz = 48000 (u32le) | 16..64: zero(48B) |
+-----------------------------------------------------------------------+ 0x0040 (Byte 64, 64B-aligned)
| 2. Chunk Directory (128 B, 1-byte aligned, little-endian u64 offsets) |
|    • 0..16:  immutable_header_offset = 192, immutable_header_length   |
|    • 16..32: shared_binary_offset, shared_binary_length (0 w/ dbin)   |
|    • 32..48: authentication_envelope_offset, auth_envelope_length     |
|    • 48..64: dbin_offset (u64le), dbin_prefix_bytes (u64le, % 64==0)  |
|    • 64..104: tier_start (u64le) + original_tier_ends[4] (Lite..Ultra)|
+-----------------------------------------------------------------------+ 0x00C0 (Byte 192, 64B-aligned)
| 3. Canonical RFC 8785 JCS Immutable JSON Header ("sona") + Zero Pad   |
+-----------------------------------------------------------------------+ shared_binary_offset (64B-aligned)
| 4. Shared Binary Descriptors (0 B when dbin_prefix_bytes > 0; else    |
|    P * 64 B Control Descriptors) + Zero Pad to 64 B                   |
+-----------------------------------------------------------------------+ authentication_envelope_offset (64B)
| 5. Region 5 auth_extent (64 B DCRC or Open DAU2) + Zero Pad to 64 B   |
+-----------------------------------------------------------------------+ dbin_offset (optional, 64B-aligned)
| 5B. Opt. Verbatim Layer 0 .dnam-bin Prefix [dbin_offset..tier_start)  |
|     ("DNBN" + "DBRM" + shared_controls + "TSYN")                      |
|     -> Zero-copy slice [dbin_offset..retained_tier_end] is .dnam-bin! |
+=======================================================================+ tier_start (64B-aligned)
| 6A. Arena 0: Lite Payload [tier_start .. original_tier_ends[0]]       | <- Lite strip boundary
|     (Strip 0, Pooled P/Q, Unified 1x T Lite, Arena 0 AFARS)           |
+-----------------------------------------------------------------------+ original_tier_ends[0] (64B-aligned)
| 6B. Arena 1: Full Delta Payload [ends[0] .. original_tier_ends[1]]    | <- Full strip boundary
+-----------------------------------------------------------------------+ original_tier_ends[1] (64B-aligned)
| 6C. Arena 2: Pro Delta Payload [ends[1] .. original_tier_ends[2]]     | <- Pro strip boundary
+-----------------------------------------------------------------------+ original_tier_ends[2] (64B-aligned)
| 6D. Arena 3: Ultra Delta Payload [ends[2] .. original_tier_ends[3]]   | <- Ultra strip boundary
+=======================================================================+ retained_tier_end (64B-aligned)
| 7. Growable DMU1 Mutable Frame (.dnam-seal uses DME1 HPKE) + 16-Byte  |
|    Mutable Footer (magic "DMUE" + u64le frame_len + u32le reserved=0) |
+-----------------------------------------------------------------------+ EOF
```

### 1.2 Preamble & Directory Invariants

`r[container.dnam.preamble-directory]`

All multi-byte integer and IEEE-754 floating-point wire fields are encoded strictly in little-endian byte order (`u16le`, `u32le`, `u64le`, `f32le`, `f64le`) inside packed binary records.

Loaders MUST verify exact record sizes, field monotonicities, and 64 B region alignments fail-closed before exposing runtime views, without unaligned-trap assumptions or unvalidated pointer aliasing.

Every region offset (`shared_binary_offset`, `authentication_envelope_offset`, `dbin_offset`, `tier_start`, and each issued `original_tier_ends` entry) is 64 B-aligned, strictly ordered, and checked against 64-bit unsigned overflow before allocation using zero-allocation bounds validation.

When `dbin_prefix_bytes > 0`, `shared_binary_length` equals 0 and `[dbin_offset .. tier_start)` carries the verbatim `.dnam-bin` prefix immediately after `auth_extent`, allowing zero-copy extraction of `[dbin_offset .. retained_tier_end]`.

When absent (`dbin_prefix_bytes == 0`), Region 4 (`shared_extent`) packs the `P` × 64 B Control Clamp Descriptor table. Header offsets in `slimmable_tiers` and `tensor_directory` remain relative to `tier_start` so lower-tier issuances retain the creator-signed header verbatim.

**1. Container Preamble (64 B, 64-byte aligned, file offset 0..64):**

| Offset | Bytes | LE Wire Type | Field Name | Clean-Room Validation Invariant |
| :---: | :---: | :--- | :--- | :--- |
| 0..4 | 4 | `u8[4]` | `magic` | Exact `"DNAM"` (`.dnam-seal` uses the `DNSL` Outer Preamble defined in [provenance_and_enclave_drm.md §3](../security/provenance_and_enclave_drm.md#3-pillar-2-hardware-enclave--oem-drm-oemdevicecertificate-attestation--dnam-seal-dnsl-wrapper)) |
| 4..6 | 2 | `u16le` | `version_major` | Must equal 5 |
| 6..8 | 2 | `u16le` | `version_minor` | Must equal 0 |
| 8..9 | 1 | `u8` | `protection_profile` | 0 = Open, 1 = DeviceAllowlisted, 2 = EnclaveSealed; > 2 rejected |
| 9..10 | 1 | `u8` | `auth_kind` | 0 = CreatorOnly, 1 = CreatorAndMarketplace; > 1 rejected |
| 10..11 | 1 | `u8` | `maximum_tier` | 0 = Lite, 1 = Full, 2 = Pro, 3 = Ultra; > 3 rejected |
| 11..12 | 1 | `u8` | `reserved_flag` | Must equal 0 |
| 12..16 | 4 | `u32le` | `sample_rate_train_hz` | Must equal 48,000 |
| 16..64 | 48 | `u8[48]` | `reserved_pad` | All 48 bytes must equal `0x00` |

**2. Chunk Directory (128 B, 1-byte aligned, file offset 64..192):**

| Offset | Bytes | LE Wire Type | Field Name | Clean-Room Validation Invariant |
| :---: | :---: | :--- | :--- | :--- |
| 0..8 | 8 | `u64le` | `immutable_header_offset` | Must equal 192 (64 + 128) |
| 8..16 | 8 | `u64le` | `immutable_header_length` | Unpadded UTF-8 RFC 8785 JCS JSON byte length (> 0) |
| 16..24 | 8 | `u64le` | `shared_binary_offset` | 64 B-aligned, `>= align64(immutable_header_offset + immutable_header_length)` |
| 24..32 | 8 | `u64le` | `shared_binary_length` | Equals 0 when `dbin_prefix_bytes > 0`; else unpadded byte span of `P` × 64 B descriptors |
| 32..40 | 8 | `u64le` | `authentication_envelope_offset` | 64 B-aligned, `>= align64(shared_binary_offset + shared_binary_length)` |
| 40..48 | 8 | `u64le` | `authentication_envelope_length` | Byte span of Region 5 `auth_extent`: 64 B `DCRC` Authentication Record (`magic = "DCRC"`), or exclusively for Open (`protection_profile == 0`) a suite-agile binary `DAU2` envelope |
| 48..56 | 8 | `u64le` | `dbin_offset` | Equals 0 when absent; else 64 B-aligned offset immediately after `auth_extent` (`>= align64(auth_offset + auth_len)`) |
| 56..64 | 8 | `u64le` | `dbin_prefix_bytes` | Equals 0 when absent; else > 0 and 64 B-aligned (`dbin_prefix_bytes % 64 == 0`), matching the byte span `[dbin_offset .. tier_start)` |
| 64..72 | 8 | `u64le` | `tier_start` | 64 B-aligned start of Arena 0 (`>= align64(auth_offset + auth_len)` when `dbin_prefix_bytes == 0`, else `== align64(dbin_offset + dbin_prefix_bytes)`) |
| 72..104 | 32 | `u64le[4]` | `original_tier_ends` | `[lite_end, full_end, pro_end, ultra_end]`, 64 B-aligned (`end[t] - tier_start == ARENA_TIER_BYTES[t]` = 15,552 / 18,624 / 24,320 / 35,264 B through `maximum_tier`, monotone `end[t] <= end[t+1]`) |
| 104..128 | 24 | `u8[24]` | `reserved_tail` | All 24 bytes must equal `0x00` |

**3. 64-byte `DCRC` Authentication Record (64 B, 1-byte aligned, Region 5 `auth_extent`) & In-Memory `FLAG_*` Bitmask:**

Region 5 (`auth_extent`) holds a 64-byte `DCRC` Authentication Record (`"DCRC"`) for Open and DeviceAllowlisted containers, tracking `FLAG_HAS_SIGNATURES` when signed and `FLAG_ENCRYPTED_ARENA` when `[tier_start..retained_end]` is ChaCha20-encrypted. Exclusively for Open containers, Region 5 may instead hold a suite-agile binary `DAU2` envelope binding any non-empty `dbin_prefix`.

| Offset | Bytes | LE Wire Type | Field Name | Clean-Room Validation Invariant |
| :---: | :---: | :--- | :--- | :--- |
| 0..4 | 4 | `u8[4]` | `magic` | Exact `"DCRC"` |
| 4..8 | 4 | `u32le` | `crc_prefix` | Castagnoli CRC-32C over container bytes `[0..authentication_envelope_offset]` |
| 8..24 | 16 | `u32le[4]` | `crc_tiers` | Cumulative CRC-32C over `[tier_start..original_tier_ends[t]]`; unretained tiers above `retained_tier` repeat `last_crc` (`slimmable_tiers.*.prefix_crc32c`) |
| 24..26 | 2 | `u16le` | `num_controls` | Total control count `P` (length of `controls_schema`, `0..=16`) |
| 26..28 | 2 | `u16le` | `flags_hint` | Runtime `FLAG_*` bitmask (`1<<0` `LITE`, `1<<1` `FULL_DELTA`, `1<<2` `PRO_DELTA`, `1<<3` `ULTRA_DELTA`, `1<<9` `STEREO_OUT`, `1<<10` `HAS_SIGNATURES`, `1<<11` `ENCRYPTED_ARENA`) |
| 28..32 | 4 | `u32le` | `tail_time_ms_bits` | IEEE-754 binary32 bit representation of `io_config.tail_time_ms` |
| 32..36 | 4 | `u32le` | `crc_dbin_prefix` | Castagnoli CRC-32C over `[dbin_offset..tier_start)` when `dbin_prefix_bytes > 0` (0 when absent); verified fail-closed on load and tier strip |
| 36..64 | 28 | `u8[28]` | `reserved_pad` | All 28 bytes must equal `0x00` |

**4. Control Clamp Descriptor (64 B, 1-byte aligned, repeated `P` times in `shared_extent`) & Conditional Clamp Rule (8 B):**

| Offset | Bytes | LE Wire Type | Field Name | Clean-Room Validation Invariant |
| :---: | :---: | :--- | :--- | :--- |
| 0..1 | 1 | `u8` | `ctrl_kind` | `0 = Range`, `1 = Switch`, `0xFF = UnusedSlot` |
| 1..2 | 1 | `u8` | `lobatto_degree` | Cubic Lobatto degree `k` in `0..=3` (`Range`), or `num_declared_options - 1` (`Switch`) |
| 2..4 | 2 | `u16le` | `active_options_mask` | Observed/active switch option bitmask; for `ctrl_kind == 1`, loaders validate `lobatto_degree <= 15`, `active_options_mask != 0`, and `(u32(active_options_mask) >> (u32(lobatto_degree) + 1)) == 0` |
| 4..8 | 4 | `f32le` | `default_val` | Default physical value (`Range`) or option index (`Switch`) |
| 8..12 | 4 | `f32le` | `safe_min_base` | Unconditional base lower physical bound |
| 12..16 | 4 | `f32le` | `safe_max_base` | Unconditional base upper physical bound |
| 16..20 | 4 | `f32le` | `scale_norm` | Pre-inverted normalization scale `2.0 / (x_decl_max - x_decl_min)` over `declared_range` so `x_norm = clamp(x_clamped * scale_norm + offset_norm, -1.0, +1.0)` maps `[x_decl_min, x_decl_max]` linearly into `[-1.0, +1.0]` |
| 20..24 | 4 | `f32le` | `offset_norm` | Normalization offset `-(x_decl_max + x_decl_min) / (x_decl_max - x_decl_min)` pairing with `scale_norm` over `declared_range` `[x_decl_min, x_decl_max]` |
| 24..36 | 12 | `f32le[3]` | `anchor_nodes_norm` | Normalized Lobatto anchor coordinates `t` in `[-1, +1]` |
| 36..40 | 4 | `u32le` | `_reserved` | Must equal 0 |
| 40..64 | 24 | `8-byte rule[3]` | `cond_rules` | Up to 3 conditional bound slots (8 B each: +0..2 `switch_ctrl_idx: u16le`, +2 `switch_opt_idx: u8`, +3 `rule_op: u8` (`0=none, 1=max_ceil, 2=min_floor, 3=and_prefix, 5=and_max_keep, 6=and_min_end`), +4..8 `bound_val: f32le`); header compilation fails closed if `conditional_bounds` require > 3 wire slots |

Conditional clamp evaluation initializes `eff_min = safe_min_base`, `eff_max = safe_max_base`, and `conj_active = true`, then validates and scans the three `cond_rules` slots in order.

Any active slot with nonzero `rule_op` fails container load closed if `rule_op` is reserved (4 or above 6), `switch_ctrl_idx >= num_controls`, target `ctrl_kind != 1`, switch option index exceeds 15, or `bound_val` is non-finite on opcodes 1, 2, 5, or 6.

Operation 0 or reserved codes such as 4 reset `conj_active = true` with no bound update, while `3 = and_prefix` updates `conj_active = conj_active && (active_switch_options[switch_ctrl_idx] == switch_opt_idx)`.

Operations `1 = max_ceil`, `2 = min_floor`, and trailing `6 = and_min_end` tighten `eff_max = min(eff_max, bound_val)` (code 1) or `eff_min = max(eff_min, bound_val)` (codes 2 and 6) whenever `conj_active` and the switch match hold, then reset `conj_active = true`.

Operation `5 = and_max_keep` updates `eff_max` identically when active and matching while setting `conj_active = hit` (`conj_active && match`) for the trailing slot. After all three slots, clamping enforces `eff_max = eff_min` whenever `eff_max < eff_min`.

### 1.3 Open `.dnam` Structural Layout

`r[container.dnam.open-layout]`

The fixed 64 B Container Preamble (`[0..64)`) and 128 B Chunk Directory (`[64..192)`) enforce `version_major = 5`, `version_minor = 0`, `protection_profile = 0` for Open, and `auth_kind = 0` (creator-only) or 1 (creator plus buyer).

Stripping a container to tier `T` retains the original preamble, directory, immutable header, shared binary, authentication envelope, optional `dbin_prefix`, and tier payloads through `original_tier_ends[T]`. Full Arena 0 `D = 16` controls remain intact even when stripping to Lite, and the mutable frame plus 16-byte `DMUE` Footer sit immediately after `original_tier_ends[T]` without re-signing.

#### Open Mutable Frame

`r[container.dnam.mutable-frame]`

Immediately after the retained tier boundary, every Open container places a growable `DMU1` frame (16-byte `DMU1` Header) followed by a 16-byte `DMUE` Footer (packed little-endian):

| Region / Record | Offset (rel. frame) | Bytes | LE Wire Type | Field & Invariant |
| :--- | :---: | :---: | :--- | :--- |
| `DMU1` Header (16 B) | 0..4 | 4 | `u8[4]` | `magic`: ASCII `"DMU1"` |
| `DMU1` Header | 4..8 | 4 | `u32le` | `crc32c`: Castagnoli CRC-32C (`poly 0x82F63B78`, init/XOR `0xFFFFFFFF`; `"{}"` = `0xA1CCB48F`, `"123456789"` = `0xE3069283`) over `"DMU1" \|\| u64le(json_len) \|\| JSON` |
| `DMU1` Header | 8..16 | 8 | `u64le` | `json_len`: Unpadded UTF-8 RFC 8259 JSON object byte length `N` (`N >= 2`) |
| JSON Payload | 16..16+N | `N` | `u8[N]` | UTF-8 RFC 8259 JSON object (no BOM, no duplicate keys) |
| Zero Pad | 16+N..EOF-16 | `pad` | `u8[pad]` | Optional zero-filled `0x00` padding |
| `DMUE` Footer (16 B) | EOF-16..EOF-12 | 4 | `u8[4]` | `magic`: ASCII `"DMUE"` |
| `DMUE` Footer | EOF-12..EOF-4 | 8 | `u64le` | `frame_len`: Byte span of the mutable frame immediately preceding this footer |
| `DMUE` Footer | EOF-4..EOF | 4 | `u32le` | `reserved`: Must equal 0 |

Enclave-sealed containers carry the HPKE-wrapped `DME1` frame using the same 16-byte `DMUE` Footer ([provenance_and_enclave_drm.md §3.3](../security/provenance_and_enclave_drm.md#encrypted-mutable-suffix)), whereas standard `.dnam` files use `DMU1` and reject `DME1` outside sealed `DNPL` context.

#### Mutable JSON Members

`r[container.dnam.mutable-json]`

| Member | Type & Specification |
| :--- | :--- |
| `version` | Optional mutable envelope version (1 when present; omitted defaults to 1). |
| `presets` | Array of preset objects (`id`, `name`, `controls: map<string, f64 \| string>`, optional `description`, `user_metadata`). |
| `user_metadata` | Open JSON object for model-level catalog tags and host data. |
| `control_user_metadata` | Object mapping signed `control_id` strings to open metadata objects. |
| `stem_user_metadata` | Object mapping signed `stem_id` strings to open metadata objects. |

On container load, the loader validates `DMU1`/`DME1` header CRC-32C and `DMUE` footer framing via zero-copy bounds validation and overlays mutable metadata onto the immutable header view without modifying authenticated prefix bytes. Loading a partial preset restores signed defaults for omitted controls at the effective tier before overlaying preset assignments and applying whole-batch conditional clamping ([parametric_control_bus.md](../dsp/parametric_control_bus.md#242-conditional-batch-safety)).

### 1.4 Bare Deterministic VM Binary Container (`.dnam-bin` / `"DNBN"`)

`r[container.dnam.vm-binary]`

The bare `.dnam-bin` (`"DNBN"`) Layer 0 format carries a complete, strictly numeric, 64 B-aligned continuous-time VM register program with zero JSON, zero strings, zero dynamic memory allocation requirements, and zero overflow control streams. Real-time virtual machines load standalone `.dnam-bin` files or zero-copy embedded `[dbin_offset..retained_tier_end]` slices extracted from `.dnam` wrappers in < 50 ns.

Every `.dnam-bin` payload begins with a fixed 64 B **VM Binary Header** (`"DNBN"`, bytes 0..64) immediately followed by a fixed 64 B **VM Runtime Metadata Record** (`"DBRM"`, bytes 64..128), aligned `shared_controls` (`P × 64 B`), `TSYN` tempo entries, and continuous-time Arena 0..3 payloads.

Stripping `.dnam-bin` to tier `t` per `REQ-5.6` slices raw file bytes directly to `[0..tier_end_offsets[t]]` with zero mutation to any header byte.

**1. VM Binary Header (`"DNBN"`, 64 B at offset 0..64) & VM Runtime Metadata Record (`"DBRM"`, 64 B at offset 64..128):**

| Record & Offset | Bytes | LE Wire Type | Field Name | Clean-Room Validation Invariant |
| :--- | :---: | :--- | :--- | :--- |
| `DNBN` 0..4 | 4 | `u8[4]` | `magic` | Exact `"DNBN"` |
| `DNBN` 4..8 | 4 | `2 × u16le` | `version_major`, `version_minor` | Must equal 5 and 0 |
| `DNBN` 8..9 | 1 | `u8` | `max_present_tier` | Original emitted ceiling in 0..=3 (Lite..Ultra; never mutated on `REQ-5.6` strip) |
| `DNBN` 9..10 | 1 | `u8` | `reserved0` | Must equal 0 |
| `DNBN` 10..12 | 2 | `u16le` | `flags` | Bits 0..3 `HAS_LITE..HAS_ULTRA_DELTA`; bit 4 `SINGLE_INPUT`; bits 5..6 strictly 0 (reserved); bit 7 `WET_POLARITY_INV` (applies `eff_trim = -clamp(tier_gain_trim[tier], 0.0625, 16.0)` and ±1.0e9 safety clamp inside the pure 2×2 VM ahead of host-shell M/S width); bit 8 `AUTO_UNITY_ENABLED`; bit 9 `STEREO_OUT`; bits 10..15 strictly 0 |
| `DNBN` 12..14 | 2 | `u16le` | `num_controls` | Total physical controls `P` (`0..=16`; fails closed if `xi_dim > 64`) |
| `DNBN` 14..16 | 2 | `u16le` | `tsyn_count` | Count of 40 B `TSYN` rows (`tsyn_len == tsyn_count * 40`) |
| `DNBN` 16..20 | 4 | `u32le` | `reference_sample_rate_hz` | Strictly in `[44,100..=384,000]` (canonical 48,000) |
| `DNBN` 20..24 | 4 | `u32le` | `prefix_crc32c` | Castagnoli CRC-32C over `[0..20) \|\| [24..arena0_offset)` (excludes itself; covers Header + `DBRM` + `shared_controls` + `TSYN` + 64 B pad) |
| `DNBN` 24..28 | 4 | `u32le` | `arena0_offset` | Relative 64 B-aligned Arena 0 start (`>= 128`, `arena0_offset % 64 == 0`, relative to byte 0 of `.dnam-bin`) |
| `DNBN` 28..44 | 16 | `u32le[4]` | `tier_end_offsets` | `arena0_offset + ARENA_TIER_BYTES[t]` (`ARENA_TIER_BYTES` = 15,552 / 18,624 / 24,320 / 35,264 B) for `t <= max_present_tier`, else 0; immutable under `REQ-5.6` truncation |
| `DNBN` 44..60 | 16 | `u32le[4]` | `tier_arena_crc32c` | Castagnoli CRC-32C over `[arena0_offset..tier_end_offsets[t])` for `t <= max_present_tier`, else 0 |
| `DNBN` 60..62 | 2 | `u16le` | `runtime_meta_bytes` | Must equal 64 |
| `DNBN` 62..64 | 2 | `u16le` | `reserved_flags_hi` | Must equal 0 |
| `DBRM` 0..4 | 4 | `u8[4]` | `magic` | Exact `"DBRM"` (at file offset 64..68) |
| `DBRM` 4..12 | 8 | `2 × u32le` | `shared_controls_offset`, `shared_controls_len` | `offset == 0` iff `len == 0`, else `>= 128 && % 64 == 0`; `len == num_controls * 64` (zero overflow streams) |
| `DBRM` 12..20 | 8 | `2 × u32le` | `tsyn_offset`, `tsyn_len` | `offset == 0` iff `len == 0`, else `% 64 == 0 && >= max(128, align64(shared_controls_end))`; `len == tsyn_count * 40` |
| `DBRM` 20..28 | 8 | `2 × u32le` | `reserved_ext_offset`, `reserved_ext_len` | Strictly 0 and 0 in canonical v5.0 |
| `DBRM` 28..31 | 3 | `3 × u8` | `ext_ring_pow2_frames`, `ext_ring_lines`, `ext_ring_format` | `pow2`: 0 or 7..=20 (`2^k` in 128..=1,048,576 frames at 1× host rate `f_{s,vm}`); `lines`: 0..=16; `format`: `0 = fp16`, `1 = f32` (> 1 rejected) |
| `DBRM` 31..32 | 1 | `u8` | `reserved0` | Must equal 0 |
| `DBRM` 32..36 | 4 | `u32le` | `declared_max_delay_48k` | Declared 48 kHz Transport delay ceiling (`<= 240,000`, 5.0 s at 48 kHz) |
| `DBRM` 36..48 | 12 | `3 × f32le` | `dc_blocker_pole_5hz`, `tail_time_ms`, `reserved_ro_f32` | Finite 5 Hz pole (`(0.8, 1.0)` else fallback `0x3F7F_D51F`, ZOH-scaled into `wet_dc_pole`), tail (`>= 0.0`), and reserved 0.0 |
| `DBRM` 48..50 | 2 | `u16le` | `switch_xfade_samples` | Switch transition crossfade duration in samples |
| `DBRM` 50..52 | 2 | `u16le` | `reserved_cond_zero` | Must equal 0 |
| `DBRM` 52..60 | 8 | `u8[8]` | `content_hash_prefix` | First 8 B of SHA-256 of canonical JCS header when exported with `.dnam`, else SHA-256 of `"DNAM-BIN-CONTENT-V5\0" \|\| arena_0_lite` |
| `DBRM` 60..64 | 4 | `u32le` | `reserved_tail_u32` | Must equal 0 |

All `.dnam-bin` region offsets are relative to byte 0 of the `.dnam-bin` slice (identical standalone or extracted at `dbin_offset`), zero-padded to 64 B alignment, and strictly ordered `128 <= shared_controls <= TSYN <= arena0_offset`.

Retained tier `T` on load or zero-mutation `REQ-5.6` truncation is uniquely determined by matching `bytes.len() == tier_end_offsets[T]` for `T` in `0..=max_present_tier`, validating `prefix_crc32c` over the full prefix and `tier_arena_crc32c[T]` over `[arena0_offset..bytes.len())`.

**2. `TSYN` Physical Tempo-Sync Array (40 B × `tsyn_count`, `tsyn_offset % 64 == 0`, with `subdivision_override` Support):**

| Record & Offset | Bytes | LE Wire Type | Field Name | Clean-Room Validation Invariant |
| :--- | :---: | :--- | :--- | :--- |
| `TSYN` 0..4 | 4 | `2 × u16le` | `ctrl_idx`, `switch_ctrl_idx` | Target control index `< num_controls`, optional switch condition control index |
| `TSYN` 4..8 | 4 | `4 × u8` | `switch_opt_idx`, `has_switch_cond`, `mode`, `default_subdiv` | Active switch option, condition flag (`0 \| 1`), physical unit mode (`0 = PeriodMs`, `1 = FrequencyHz`), default subdivision (0..11) |
| `TSYN` 8..12 | 4 | `u32le` | `flags` | Bit 0 `tempo_clamp_inward`; bits 1..=31 strictly 0 (fail closed on nonzero) |
| `TSYN` 12..20 | 8 | `2 × f32le` | `div_ratio`, `bpm_factor` | Precomputed rational subdivision ratio and scaling factor (both finite and > 0.0; fail closed otherwise) |
| `TSYN` 20..32 | 12 | `f32le[3]` | `lobatto_anchors` | Physical anchor values `[v_min, v_mid, v_max]` for zero-JSON tempo inversion (all three finite; fails closed otherwise) |
| `TSYN` 32..40 | 8 | `2 × f32le` | `declared_min`, `declared_max` | Finite declared physical control interval (`declared_min <= declared_max`; fails closed otherwise) |

When `subdivision_override` is supplied on a tempo-sync call, runtime evaluation overrides `default_subdiv` using the canonical rational `div_ratio` alongside `lobatto_anchors`, `declared_min`, and `declared_max`, locking pooled P, T, and ControlBus `q2` beat phase on `sub == 0` for 0-ULP Live ↔ Master ↔ 384 kHz parity.

---

## 2. Tier-Prefix Hardware Loading

### 2.1 Lower-Block-Triangular Tier Payloads

`r[container.dnam.tier-prefix]`

Every tier's runtime topology is locked to fixed nested tier capacities (Lite ⊂ Full ⊂ Pro ⊂ Ultra) with zero capture-time tier resizing (`ref[arch.tiers.maximize-quality-within-budget]`).

All four tiers execute `[1, 2, 4, 8]` homogeneous `[L -> M -> D -> S] × 4 + [L_4 -> M_4 -> L_5]` strips (8 / 16 / 32 / 64 stereo lanes, 28 readout features/strip) across Live (2× `HB31_LIVE` + `DECIM47_LIVE`, PDC = 20/20/3) and Master (4× `HB63+z^-1+HB23+Box2` + `DECIM63_MASTER`, PDC = 38/32/3) render modes.

Active-hot L1D footprints equal `SONA_V5_HOT_L1D_BYTES` = 4,160 / 6,784 / 12,032 / 21,504 B (65 / 106 / 188 / 336 CL, strictly inside 4,608 / 8,192 / 16,384 / 32,768 B ceilings; 14× Lite = 56.88 KiB <= 64 KiB Cortex-A76 L1D, 448 B Lite headroom), and cumulative `.dnam-bin` arena payloads equal `ARENA_TIER_BYTES` = 15,552 / 18,624 / 24,320 / 35,264 B (243 / 291 / 380 / 551 CL).

Arena 0 (15,552 B) is 100% self-contained for Lite: it carries 512 B metadata and pooled P/Q, 2,624 B Strip 0 (including binary32 `W_ro[28]`, 224 B, and cold half-precision `W_ro_head[8][2][28]`), 256 B for 16 continuous-lag damped 1× T reflections, 192 B T Quad 0, and 11,968 B for the unified all-tier AFARS ControlBus (`tier_target_end[4]` prefix partitioning), so stripping to Lite never reads Arena 1..3 and guarantees 0 ULP Lite parametric invariance (`REQ-5.6`).

Arena 1..3 store strictly additive deltas of 3,072 B for Full (+1 strip = 2,624 B + 256 B reflections + 192 B T Quad 1, 18,624 B cum.), 5,696 B for Pro (+2 strips = 5,248 B + 256 B reflections + 192 B T Quad 2, 24,320 B cum.), and 10,944 B for Ultra (+4 strips = 10,496 B + 256 B reflections + 192 B T Quad 3, 35,264 B cum.). Higher tiers incur zero lower-tier mutation or override slabs (`REQ-5.1`, `REQ-5.2`).

### 2.2 Model-Declared Delay Histories (`delay_histories`)

`r[container.dnam.delay-histories]`

The signed immutable JSON header declares all required unified 1× pooled `T` delay and all-pass histories in `delay_histories` (`"owner": "transport"`). Each entry specifies `sample_format` (`"fp16"` for 2 B inline/cold storage on Lite and Full, or optional `"fp16"` / `"f32"` for 4 B cold `ext_lines` on Pro and Ultra):

```json
{
  "id": "transport.quad0.line0",
  "owner": "transport",
  "kind": "fractional",
  "introduced_tier": "lite",
  "sample_format": "fp16",
  "reference_samples": { "lite": "432000" }
}
```

Each `reference_samples` entry is canonical ASCII decimal text parsed as a nonzero `u64` (avoiding IEEE-754 binary64 integer precision limits) and admitted against the host memory ceiling on the cold path ([op_t_transport.md](../dsp/op_t_transport.md)).

### 2.3 Pre-Packed SIMD Data, Cell Descriptors & Load-Time Validation

`r[container.dnam.load-validation]`

Loaders validate all binary record headers, tensor offsets, 64 B alignments, shapes, finite continuous-time coefficients, and cell descriptor commitments before hydrating sample-rate-specific runtime tables. Recursive `L_0..L_5`, `D_0..D_3`, `S_0..S_3`, and unified 1× `T` states initialize to exact resting zero equilibrium ([op_n_paralru_and_polyadaa.md](../dsp/op_n_paralru_and_polyadaa.md)).

#### Constant-Size Tier Arena Slice Directory

`r[container.dnam.tensor-directory]`

Every slice declared in `tensor_directory` has a 64 B-aligned `byte_offset` relative to `tier_start` (`byte_offset % 64 == 0`) and a `byte_length` bounded by `original_tier_ends[t] - tier_start == ARENA_TIER_BYTES[t]`.

True-hot active working memory compiles to `SONA_V5_HOT_L1D_BYTES` = 4,160 / 6,784 / 12,032 / 21,504 B inside 4,608 / 8,192 / 16,384 / 32,768 B L1D ceilings, while cumulative `.dnam-bin` arenas compile to `ARENA_TIER_BYTES` = 15,552 / 18,624 / 24,320 / 35,264 B across packed continuous-time little-endian binary blocks:

| Slice Identifier | Arena & Byte Range | Wire Size & Capacity | Canonical SONA v5.0 Contents |
| :--- | :---: | :---: | :--- |
| `meta_and_pooled_pq` | Arena 0 (0..512) | 512 B (8 CL) | SONA v5.0 Cell Descriptor (`"SONA"`, `version_major = 5`), `pipeline_flags`, `tier_gain_trim[4]`, `G_di[2]`, `D_0` sensing, pooled `P` continuous-time params (`H1`, `g_trk`, `T1+`, 4× phasor rates), and pre/post-core pooled `Q` params |
| `strip_0_lite` | Arena 0 (512..3,136) | 2,624 B (1 strip, 28 taps) | Homogeneous `[L -> M -> D -> S] × 4 + [L_4 -> M_4 -> L_5]`: 48 B 3-source M/S ingress, 6×72 B `L` stages, 5×36 B `M` matrices, 4×112 B asymmetric `D` stages (`tau_atk_inv_hz`, `tau_rel_inv_hz`, `UnifiedLogKneeVca`), 4×34 B `S` stages (`drive`, `g_even`, `wf_mix`, `lin_mix`, `rect_sign_mask`), 32 B `post_s3_b_modal_f32`, 224 B binary32 `W_ro_L/R[28]`, 160 B `z_stage`, 896 B `w_ro_head_fp16`, 32 B `hyst_rho_fp16`, 32 B `hyst_eta_fp16`, and 4 B `_pad_64` |
| `reflections_lite` | Arena 0 (3,136..3,392) | 256 B (16 damped 1× `T` taps) | 16 continuous-lag damped reflection taps (`tau >= 1.0` host frame = 0.02..85 ms, `O(K)` constant MACs across 44.1..384 kHz) |
| `transport_lite` | Arena 0 (3,392..3,584) | 192 B (1 quad, 4 lanes) | Unified 1× `T` Quad 0 (`M_fb`, bipolar `g_loop`, ±64 Hz ramp, `sigma_knee <= 4.0`, `tau >= 4` `v_T -> Strip` return, 64-frame inline ring) |
| `control_bus_v5` | Arena 0 (3,584..15,552) | 11,968 B (187 × 64 B) | Complete Arena 0 `AFARS` table (`"AFV5"` 128 B header w/ `tier_target_end[4]`, 256 B `target_ids[128]`, 2,592 B 9 switch rows, 4,352 B 20 Möbius `Padé-[1/1]` 1D curves + 128 terms, 896 B 4 2D/3D cliques + 32 terms, 320 B 80 dynamic 12-ch edges, and 3,424 B fixed-offset `SO(8)`-closed dense `z_head[0..8]` block + 16 B pad) |
| `strip_1_full` .. `transport_full` | Arena 1 (15,552..18,624) | +3,072 B (18,624 B cum.) | Additive Full delta: +1 strip (2,624 B reading `s_core_<1`) + 16 1× `T` reflections (256 B) + `T` Quad 1 (192 B, +8 Schroeder stages) |
| `strips_2_3_pro` .. `transport_pro` | Arena 2 (18,624..24,320) | +5,696 B (24,320 B cum.) | Additive Pro delta: +2 strips (5,248 B reading `s_core_<2`) + 16 1× `T` reflections (256 B) + `T` Quad 2 (192 B, +12 Schroeder stages) |
| `strips_4_7_ultra` .. `transport_ultra` | Arena 3 (24,320..35,264) | +10,944 B (35,264 B cum.) | Additive Ultra delta: +4 strips (10,496 B reading `s_core_<3`) + 16 1× `T` reflections (256 B) + `T` Quad 3 (192 B, +16 Schroeder stages across 44.1..384 kHz) |

```text
+---------------------------------------------------------------------------------------------------+
| 2,624 B (41 x 64 B) PER-STRIP ATOMIC BINARY RECORD LAYOUT (ALIGN 1, ZERO IMPLICIT PADDING)        |
+---------------------------------------------------------------------------------------------------+
| 0..48     (  48 B): 3-Source M/S Highway Ingress (w_in, w_hwy, w_vt mid/side fp16[4])             |
| 48..480   ( 432 B): 6 x 72 B Strip L Stages (L_0..L_5: log2_fc_hz, k, tone, env_w_g/k, p_w_g)     |
| 480..660  ( 180 B): 5 x 36 B Strip M Stages (M_0..M_4: cols_fp16[4][4], ms_couple, reserved)      |
| 660..1108 ( 448 B): 4 x 112 B Strip D Stages (D_0..D_3: tau_atk_inv_hz, tau_rel_inv_hz, VCA)      |
| 1108..1244( 136 B): 4 x 34 B Strip S Stages (S_0..S_3: drive, g_even, wf_mix, lin_mix, sign_mask) |
| 1244..1276(  32 B): post_s3_b_modal_f32[8] (Reciprocal Post-S_3 Modal Gauge)                      |
| 1276..1500( 224 B): w_ro_lr_f32[2][28] (Binary32 Base Linear Readout)                             |
| 1500..1660( 160 B): z_stage_{l_g, l_k, s_drive, d_bias}_fp16                                      |
| 1660..2556( 896 B): w_ro_head_fp16[8][2][28] (Cold Half-Precision Readout Basis)                  |
| 2556..2588(  32 B): hyst_rho_fp16[4][4] (Demagnetized Play-ADAA1 Coercive Width, {0} U [0.02,4])  |
| 2588..2620(  32 B): hyst_eta_fp16[4][4] (Demagnetized Play-ADAA1 Hysteresis Blend, [0.0, 0.85])   |
| 2620..2624(   4 B): _pad_64[4] (Explicit Zero Alignment Pad -> Exact 2,624 B = 41 x 64 B)         |
+---------------------------------------------------------------------------------------------------+
```

All live-carrier Tardos watermark sites reside strictly on actively executed weights—binary32 `W_ro[28]` and 1× T reflection tap gains, per-strip half-precision `W_ro_head[8][2][28]`, and the fixed-offset Arena 0 AFARS dense `z_head` sub-block (4,720 total live coordinates with `anchor_knot_idx` masked)—with >= 2 × `fp16_ulp` step floors so zero unexecuted placeholder bytes exist in v5.0 containers (`REQ-8.5`).

**Cold-Load Wire Clamping & Continuous-Time Hydration Table:**

| Wire Section | Continuous-Time Field(s) | Finite Clamp Domain | Cold-Load Hydration (44.1..384 kHz) |
| :--- | :--- | :--- | :--- |
| Trim & Dry | `tier_gain_trim[0..4]`, `G_di[2]` | `trim` `[0.0625, 16.0]`; `G_di` `[-16.0, 16.0]` | Fallback `trim = 1.0`, `G_di = 0.0` |
| Strip `L_0..L_5` | `log2(fc_hz)`, `k` | `fc_hz` `[10.0, 0.48 * f_{s,core}]`; `k` `[0.01, 8.0]` | Prewarp `g = tan(pi * fc_hz / f_{s,core})` once at load (incl. `[L_4 -> M_4 -> L_5]`) |
| Strip `M_0..M_4` & Highway Ingress | `w_in_mid/side`, `w_in_hwy`, `w_in_t`, `M_c[4][4]`, `ms_couple` | `||M_c||_2 <= 1.0`; `ms_couple` `[-1.0, 1.0]` | Contractive spectral norm guard; 3-source M/S `(u_in, s_core_<t, v_T)` ingress |
| Strip `D_0..D_3` | `tau_atk_inv_hz`, `tau_rel_inv_hz`, `stereo_link`, `slope`, `b_dyn`, `w_p` | `tau_inv >= 0.0`; `stereo_link` `[0.0, 1.0]`; `slope` `[-4.0, 4.0]` | Hydrate `alpha_rel = exp(-tau_rel_inv / f_{s,core})`, `alpha_atk = min(alpha_rel, exp(-tau_atk_inv / f_{s,core}))`, `delta_alpha = max(alpha_rel - alpha_atk, 0)` (with `tau_rel == 0 && tau_atk > 0` yielding `alpha_rel = zoh(tau_atk), delta_alpha = 0`), hoisting `delta_alpha` in cold metadata (hot strip params stay 1,264 B) |
| Strip `S_0..S_3` & `W_ro` | `drive`, `g_even`, `wf_mix`, `lin_mix`, `rect_sign_mask`, `hyst_rho_fp16`, `hyst_eta_fp16`, `w_ro_lr_f32` | `drive` `[-32.0, 32.0]`; `wf_mix`, `lin_mix` `[0.0, 1.0]`; `hyst_rho` `{0} U [0.02, 4.0]`; `hyst_eta` `[0.0, 0.85]`; `b_0 == 0` | 34 B `S` records + 64 B `hyst_rho`/`hyst_eta` + 4 B `_pad_64`; hydrate `alpha_demag = exp(-1 / (0.025 * f_{s,core}))` into cold metadata (`0x0000` 0 ULP identity); binary32 `W_ro_L/R[28]` (224 B/strip) verbatim |
| Unified 1× `T` | `refl_lags_48k`, `refl_damp`, `delay_samples_48k`, `g_loop`, `sigma_knee`, `allpass_g` | `refl_lags` `>= 1.0`, `v_T -> Strip` `tau >= 4.0` (`Quad q <= t(s)`), `delay_48k` `[4.0, 240,000.0]` (`>= 5.0` self-FB), `g_loop` `[-0.9990, +0.9990]`, `sigma_knee` `[1e-3, 4.0]`, `allpass_g` `[-0.75, 0.75]` | Scale `[16, 32, 48, 64]` continuous reflection lags (`O(K)` MACs) & Schroeder delays across 44.1..384 kHz |
| Pooled `P` & `Q` | `phasor_freq_hz`, `g_trk`, `gamma_bc`, `zoh_rate_hz`, `beta_q`, `kappa_h` | `phasor_freq_hz` `[-0.49 * f_s, +0.49 * f_s]`; `gamma_bc`, `kappa_h` `[0.0, 1.0]` | `inc_core = inc_1x >> log2(m_core)`; `sub == 0` `TSYN` lock |
| Arena 0 `ControlBus` | `AFARS` (`"AFV5"`, 128 tier-sorted targets, 9 switch rows, 20 1D curves, 4 cliques, 80 dyn edges, dense `z_head[0..8]`, 4× LFOs) | `w_j > 0`, `tier_target_end[4]` monotonic, `anchor_knot_idx` zeroed | `K_ctrl = 16..128` across 44.1..384 kHz; < 1.5 µs Bernstein convex-box BIBO |

---

### 2.4 Tier-Local Projection & Acoustic Slice Layout

#### Separate 64B-Aligned Strip Modal & Unified 1× `T` Reflection Slices

`r[container.dnam.cabinet-slices]`

Each tier stores its homogeneous `[L -> M -> D -> S] × 4 + [L_4 -> M_4 -> L_5]` strips (including 8 post-S_3 coupled modal biquads/ch per strip and 28 readout features/strip), unified 1× T continuous-lag damped reflection taps, and `TransportQuad` blocks in non-overlapping 64 B-aligned additive slices ([op_m_modal_kautz.md](../dsp/op_m_modal_kautz.md), [op_t_transport.md](../dsp/op_t_transport.md)):

```text
+---------------------------------------------------------------------------------------------------+
| UNIFIED STRIP-HIGHWAY & 1x T TEMPORAL SLICE LAYOUT ACROSS ARENA 0..3 (SONA v5.0)                  |
+---------------------------------------------------------------------------------------------------+
|  Tier    | New Strips | Coupled L Biquads (Post-S_3) | 1x T Reflections   | 1x T Quads & FDN      |
|  Lite    |     1      |  24/ch ( 8 post-S_3/ch)      | +16 taps (16 cum.) | +1 quad  ( 0 FDN)     |
|  Full    |    +1 (2)  |  48/ch (16 post-S_3/ch)      | +16 taps (32 cum.) | +1 quad  ( 8 FDN)     |
|  Pro     |    +2 (4)  |  96/ch (32 post-S_3/ch)      | +16 taps (48 cum.) | +1 quad  (12 FDN)     |
|  Ultra   |    +4 (8)  | 192/ch (64 post-S_3/ch)      | +16 taps (64 cum.) | +1 quad  (16 FDN)     |
+---------------------------------------------------------------------------------------------------+
```

Because every higher tier is strictly additive over locked lower-tier wire weights, zero prefix override blocks are stored or applied on load.

#### Unified Arena 0 `ControlBus` Profile

`r[container.dnam.afars-profile]`

The unified Arena 0 AFARS ControlBus (11,968 B == 187 × 64 B, magic `"AFV5"`) stores its 128 B header (`tier_target_end[4]`, 4× Q0.192 skewed LFOs with Log-u8 inertia and 0.0 Hz brake, D_0 CIC-16 Padé denominators, switch mask/defaults, `switch_ramp_frames` in 16..64, `dyn_gate_base_fp16[12]`), 256 B tier-sorted `target_ids[128]`, 2,592 B switch rows, 4,352 B Möbius Padé-[1/1] 1D curves/terms, 896 B 2D/3D cliques/terms, 320 B dynamic 12-ch edges, and 3,424 B fixed-offset SO(8)-closed dense `z_head[0..8]` block (including 16 B tail pad).

Stripping a container to Lite (`REQ-5.6`) truncates Arena 1..3 cleanly without mutating Arena 0 or altering `ARENA_TIER_BYTES` (`[15_552, 18_624, 24_320, 35_264] B`). Clamping dispatch to `slot < tier_target_end[active_tier]` guarantees 0 ULP lower-tier invariance across all `(s, u, t)`, maintaining exact `+0.0` offset and zero static MACs at `DefaultOrigin` $(s_0, \mathbf{u}_0)$ .

#### Conditional Control Rules

`r[container.dnam.conditional-rules]`

Conditional safety bounds (`conditional_bounds`) and multi-range physical calibration (`calibration.conditional_physical_anchors`) use structured switch conjunctions (`when: [{"control_id": "...", "option_id": "..."}]`) ordered by `controls_schema` rather than delimiter-joined strings:

```json
{
  "conditional_bounds": [
    {
      "when": [
        { "control_id": "range", "option_id": "long" },
        { "control_id": "voicing", "option_id": "lead" }
      ],
      "min": 0.2,
      "max": 0.8
    }
  ],
  "calibration": {
    "conditional_physical_anchors": [
      {
        "when": [{ "control_id": "range", "option_id": "long" }],
        "anchors": [10.0, 100.0, 1000.0]
      }
    ]
  }
}
```

All matching `conditional_bounds` entries are intersected via inward `f32` rounding before ranking. For physical calibration, the matching rule with the greatest selector specificity is chosen, and any specificity tie is rejected as ambiguous.

---

## 3. Essential Metadata, Provenance, Presets, `ui_hints` & Open `user_metadata`

`r[container.dnam.metadata-ui-hints]`

Standardized `metadata` records attribution (`name`, `author`, `description`, `license`, `created_at`, `input_reference_dbfs`) alongside per-tier `slimmable_tiers` telemetry.

Per-tier telemetry tracks `loudness_lufs`, `output_trim_db`, and optional `fidelity_profile`, while content-addressed `provenance` pins `dataset_manifest_sha256`, `config_recipe_sha256`, and `epochs_trained`.

Model-level `io_config.capabilities` and `io_config.leveling` declare host parallel blend, wet polarity inversion, trails, tempo sync, and `rms_dbfs` or `k_weighted_lufs` auto-unity leveling.

Each control entry may include physical `calibration` (`role`, `lobatto_physical_anchors`, `conditional_physical_anchors`, `tempo_sync_default_subdivision`) paired with intrinsic `ui_hints` for host rendering.

When `midpoint` is present, host gesture coordinate `t` in `[0.0, 1.0]` maps to and from physical value `x` via the midpoint-anchored power-skew law:
$$\gamma_{\text{skew}} = \frac{\ln(0.5)}{\ln\left(\frac{x_{\text{mid}} - x_{\min}}{x_{\max} - x_{\min}}\right)}, \qquad x(t) = x_{\min} + (x_{\max} - x_{\min}) t^{1 / \gamma_{\text{skew}}}, \qquad t(x) = \left(\frac{x - x_{\min}}{x_{\max} - x_{\min}}\right)^{\gamma_{\text{skew}}}$$

---

## 4. Continuous-Time Sample-Rate-Invariant Wire Units & Cold Hydration

`r[container.dnam.sample-rate-anchor]`

All v5.0 `.dnam` and `.dnam-bin` containers serialize physical continuous-time parameters (`log2(fc_hz)` and `k` across strip `L_0..L_5` including `[L_4 -> M_4 -> L_5]`, decay rates $\tau^{-1}$ for D, 48 kHz-normalized continuous fractional lags for unified 1× T reflections and quads, and normalized rates for P and Q) anchored to `sample_rate_train_hz = 48000`.

Hosts operating at any native sample rate across 44.1–384 kHz (`f_{s,vm} == f_{s,host}`) hydrate discrete coefficients once at cold load or rate change: bilinear prewarping $\tan(\pi f_c / f_{s,\mathrm{core}})$ for strip `L_0..L_5`, ZOH $1 - e^{-1/(\tau f_{s,\mathrm{core}})}$ for D, and continuous delay scaling for unified 1× T continuous-lag damped reflections (constant `O(K)` MACs, 0 B extra hot L1D), modulated quads, and Schroeder FDN banks through 8× (352.8–384 kHz) per [router_and_crossbar_topology.md](../dsp/router_and_crossbar_topology.md).

---

## 5. Canonical `.dnam` JSON Header Schema

`r[container.dnam.jcs-header-schema]`

The RFC 8785 JCS immutable header locks the canonical v5.0 `"sona"` JSON schema in snake_case. Encoders must emit UTF-8 without a BOM, forbid duplicate keys, ensure all floating-point numbers are finite IEEE-754 binary64 values, and omit `null` or absent optional members prior to canonicalization so clean-room decoders across languages compute identical `immutable_header_sha256` digests.

Top-level optional `presets`, `user_metadata`, and `stem_user_metadata` — alongside `metadata.signatures`, `controls_schema[*].user_metadata`, `stems_registry[*].user_metadata`, and `slimmable_tiers.{lite,full,pro,ultra}.prefix_crc32c` — are stripped before hashing `immutable_header_sha256`.

At runtime, mutable suffix entries from `DMU1` or `DME1` (§1.3) overlay these stripped fields without altering the authenticated prefix.

**1. Top-Level JSON Header (`header`) & `ModelMetadata`:**

| Schema Object / Key | JSON Type | Default / Constraint | Normative Specification |
| :--- | :--- | :--- | :--- |
| `header.version` | `string` | Default `"5.0.0"` | Exact v5.0 container schema semver |
| `header.container_kind` | `string` | Default `"dnam"` (`"dnam" \| "preview"`) | Runtime model vs. storefront preview container |
| `header.architecture` | `string` | Default `"sona"` | Universal SONA seven-atom interleaved architecture |
| `header.sample_rate_train_hz` | `u32` | Default 48,000 | Canonical training reference sample rate in Hz |
| `header.metadata` | `ModelMetadata` | Required | Attribution, provenance, policy, and leveling metadata |
| `header.user_metadata` | `map<string, JSON value>` | Optional (default `{}`; JCS-stripped) | Open model-level metadata dictionary overlaid from `DMU1`/`DME1` |
| `header.stem_user_metadata` | `map<string, JSON value>` | Optional (omitted when empty; JCS-stripped) | Open per-stem metadata dictionary merged from `DMU1`/`DME1` |
| `header.io_config` | `IoConfig` | Required | Channel topology, PDC latency, tail decay, capabilities, leveling |
| `header.slimmable_tiers` | `SlimmableTiersConfig` | Required | Per-tier strip counts (`[1, 2, 4, 8]`), offsets, calibration, and certification metrics |
| `header.controls_schema` | `ControlDescriptorJson[]` | Optional (default `[]`; max 16) | Ordered `range`/`switch` control descriptors (`<= 5` 1D knots per range, `<= 3` inline cond rules) |
| `header.presets` | `PresetDef[]` | Optional (default `[]`; JCS-stripped) | Creator factory presets (0–64) overlaid from `DMU1`/`DME1` |
| `header.control_bus` | `ControlBusConfig` | Optional (defaults populated) | Unified Arena 0 `AFARS` capacities (`max_targets = 128`, `max_switch_rows = 9`, `max_curves_1d = 20`, `max_terms_1d = 128`, `max_cliques = 4`, `max_clique_terms = 32`, `max_dyn_terms = 80`, `z_head_modes = 8`, `K_ctrl = 16..128`) |
| `header.transport` | `TransportConfig` | Optional (defaults populated) | Unified 1× pooled `T` continuous-lag damped reflections (`[16, 32, 48, 64]`), delay quads (`[1, 2, 3, 4]`), Schroeder FDN (`[0, 8, 12, 16]`), stability ceilings, and hold-ramp invariants |
| `header.delay_histories` | `DelayHistoryEntry[]` | Optional (omitted when empty; default `[]`) | Cold/inline delay history allocations (`owner: "transport"`) |
| `header.tensor_directory` | `map<string, TensorSliceEntry>` | Optional (default `{}`) | Canonical 64 B-aligned slice directory (`§2.3`) |
| `ModelMetadata.name` / `author` / `description` / `license` / `created_at` | `string` / `string \| null` | `name` & `created_at` required | Attribution and RFC 3339 UTC timestamp |
| `ModelMetadata.input_reference_dbfs` | `f32` | Default -20.5 | Calibrated 1 dBu (0.869 Vrms) reference level in dBFS |
| `ModelMetadata.provenance` | `DatasetProvenance` | Optional (defaults empty / 0) | `{ dataset_manifest_sha256: string, config_recipe_sha256: string \| null, epochs_trained: u32 }` |
| `ModelMetadata.distribution_policy` | `DistributionPolicy` | Optional (omitted when `null`) | `{ allowed_protection_profiles: ("open" \| "device_allowlisted" \| "enclave_sealed")[], allowed_oem_vendors: string[] }` |
| `ModelMetadata.signatures` | `ModelSignatures \| null` | Optional (default `null`; JCS-stripped) | JSON signature & `DeviceAllowlisted` CEK-wrap envelope excluded from `immutable_header_sha256` |

**2. `IoConfig`, `SlimmableTiersConfig` & `TierFidelityProfile`:**

| Schema Object / Key | JSON Type | Default / Constraint | Normative Specification |
| :--- | :--- | :--- | :--- |
| `IoConfig.inputs` / `output_mode` | `u8` / `string` | Default 2 / `"stereo"` | Channel topology (`1->1` 4-lane fast path, `1->2`, `2->1`, `2->2`) |
| `IoConfig.latency_samples` | `u32` | Default 0 in container header | Runtime host PDC equals exact integer latency: 20 / 20 / 3 (Live) and 38 / 32 / 3 (Master) across 44.1..96 / 176.4..192 / 352.8..384 kHz |
| `IoConfig.tail_time_ms` | `f32` | Default 0.0 (`>= 0.0`) | Decay tail duration in milliseconds (matches 64-byte `DCRC` `tail_time_ms_bits`) |
| `IoConfig.capabilities` & `leveling` | `ModelCapabilities`, `LevelingConfig` | Defaults populated | `blend_mode`, `default_blend`, `wet_polarity_inverted`, `supports_trails`, `tempo_sync_capable`, and `auto_unity_enabled` / `calibrated_trim_db` |
| `SlimmableTiersConfig.{lite,full,pro,ultra}` | `TierProfile` | Required | `{ strips: u8 (1 \| 2 \| 4 \| 8), stereo_lanes: u8 (8 \| 16 \| 32 \| 64), varpro_cols: u16 (30 \| 58 \| 114 \| 226), oversample_factor: u8 (2 Live / 4 Master), coupled_biquads_per_ch: u8 (24 \| 48 \| 96 \| 192), t_reflection_taps: u8 (16 \| 32 \| 48 \| 64), transport_lines: u8 (4..16), loudness_lufs: f32, output_trim_db: f32, arena_end_byte_offset: u32, prefix_crc32c: u32, fidelity_profile?: TierFidelityProfile }` |
| `TierFidelityProfile` (`schema_version = 1`) | `object` | Optional (0 B `.dnam-bin` impact) | Non-blocking 8-Domain UATT perceptual metrics (`tone`, `waveshape`, `dynamics`, `modulation_am`, `pitch_motion`, `stereo`, `phase_lock_db`, `artifacts`, `repeatability`, `meets_reference_profile`) paired with `FidelityAdvisoryReport` |

---

## 6. Marketplace Security, Signatures & Hardware DRM Cross-Reference

`r[container.dnam.security-crossref]`

| Container Security Mechanism | Wire / Envelope Realization | Canonical Specification |
| :--- | :--- | :--- |
| Preset-Safe Canonical Digest | SHA-256 of the projected RFC 8785 JCS immutable header (`immutable_header_sha256`). | [provenance_and_enclave_drm.md §2.1](../security/provenance_and_enclave_drm.md#21-preset-safe-canonical-header-digest-rfc-8785-jcs) |
| Creator Exclusivity Policy | `metadata.distribution_policy` (`allowed_protection_profiles`, `allowed_oem_vendors`). | [provenance_and_enclave_drm.md §2.2](../security/provenance_and_enclave_drm.md#22-creator-signed-distributionpolicy--protection-profile-exclusivity) |
| 2-Certificate Suite-Agile Delegation & 4-Tier Stripping | Binary `DAU2` (Open `.dnam`, binding `dbin_prefix` when present) and `DAI2` (inner `DNPL` / `.dnam-seal` with `logical_prefix` `dbin_prefix`) envelopes plus Region 3 JSON `metadata.signatures` (`DCRC` `crc_dbin_prefix`) binding 4-tier prefix-digest lists + Arena 0 `AFARS` controls via RFC 10073 `MLDSA87-ECDSA-P384-SHA384`. | [provenance_and_enclave_drm.md §2.3](../security/provenance_and_enclave_drm.md#23-two-certificate-suite-agile-delegation-chain--4-tier-cumulative-arena-digests) |
| OEM Hardware Enclave & `.dnam-seal` (`"DNSL"`) | `DSA2` outer manifest + optional `dbin_prefix` after aligned JCS header + `draft-ietf-hpke-pq` ML-KEM-1024 + P-384 variable-stride HPKE recipient slots + ChaCha20-Poly1305 tier records (v5.0 little-endian binary). | [provenance_and_enclave_drm.md §3](../security/provenance_and_enclave_drm.md#3-pillar-2-hardware-enclave--oem-drm-oemdevicecertificate-attestation--dnam-seal-dnsl-wrapper) |
| Dual-Mechanism Buyer Watermarking (Arena 0..3) | Live-carrier Tardos (4,720 coords, `>= 2 × fp16_ulp` on `f32` `W_ro[28]` / 1× `T` reflections, `fp16` `W_ro_head[8][2][28]`, and Arena 0 `AFARS` dense `z_head` sub-block with `anchor_knot_idx` masked) paired with 0-ULP sign-odd single-lane / intra-tier strip-swap gauges and continuous `SO(4)`/`SO(8)` buyer gauge rotations on `z_head`/`W_ro_head` (`<= -110 dB` null). | [watermarking_and_marketplace.md §1](../security/watermarking_and_marketplace.md#1-pillar-3-forensic-traitor-tracing--02-ms-dual-mechanism-buyer-watermarking) |
| 3 Container Protection Profiles | Open, `DeviceAllowlisted`, and `EnclaveSealed`. | [provenance_and_enclave_drm.md §4](../security/provenance_and_enclave_drm.md#4-three-container-protection-profiles--loader-auto-detection) |
