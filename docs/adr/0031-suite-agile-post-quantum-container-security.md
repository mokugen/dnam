---
id: ADR-0031
title: "Suite-Agile Post-Quantum Container Security (SLH-DSA OEM Roots, RFC 10073 ML-DSA-87+P-384 & ML-KEM-1024+P-384 HPKE)"
status: accepted
supersedes: []
superseded_by: null
specs:
  - docs/specs/security/provenance_and_enclave_drm.md
  - docs/specs/security/watermarking_and_marketplace.md
  - docs/specs/containers/dnam_binary_format.md
  - docs/specs/containers/project_container_format.md
  - docs/specs/sdks/rust_sdk.md
  - docs/specs/sdks/typescript_sdk.md
requirements:
  - REQ-5.6
  - REQ-8.1
  - REQ-8.2
  - REQ-8.3
  - REQ-8.4
  - REQ-8.6
  - REQ-8.7
  - REQ-8.8
---

# ADR-0031: Suite-Agile Post-Quantum Container Security (`SLH-DSA` OEM Roots, RFC 10073 `ML-DSA-87+P-384` & `ML-KEM-1024+P-384` HPKE)

> [!NOTE]
> This MADR documents **why** SONA v5.0 purges 256-bit elliptic-curve cryptography (`Ed25519` / `X25519`) across all DNAM containers, OEM hardware certificates, marketplace receipts, and `.dnam-proj` vaults in favor of suite-agile, length-framed post-quantum cryptography with one canonical mandatory v5.0 suite per cryptographic role. Normative **"how"** wire layouts and verification contracts live in [provenance and enclave DRM](../specs/security/provenance_and_enclave_drm.md), [binary container format](../specs/containers/dnam_binary_format.md), [project container format](../specs/containers/project_container_format.md), and the [Rust](../specs/sdks/rust_sdk.md) and [TypeScript](../specs/sdks/typescript_sdk.md) SDK specifications, fulfilling [`REQ-5.6`, `REQ-8.1`–`REQ-8.4`, `REQ-8.6`–`REQ-8.8`](../requirements/system_goals_and_requirements.md).

---

## 1. Context & Threat Model

SONA v5.0 makes a clean container wire cut (`version_major = 5`, `version_minor = 0`, zero third-party containers in the wild). That zero-legacy window allows DNAM to retire fixed 32 B / 64 B / 80 B / 128 B 256-bit elliptic-curve (`Ed25519` / `X25519`) envelopes before commercial creator models, encrypted `.dnam-seal` (`DNSL`) capsules, and ROM-pinned OEM hardware roots ship.

Three concrete cryptographic developments govern the v5.0 security design:

| Threat Vector | Cryptographic & Deployment Constraint | Consequence for Fixed 256-Bit ECC Containers |
| :--- | :--- | :--- |
| **1. 256-Bit ECC Security-Margin Erosion** | December 2026 cryptanalytic erosion of 256-bit elliptic curves and advisory phase-outs below `P-384` (`PP-26-4956` and root-store 256-bit ECC deprecation schedules). | Fixed 32 B `Ed25519` / `X25519` wire fields lock newly shipped audio hardware and commercial tone catalogs onto deprecated primitives. |
| **2. Harvest-Now-Decrypt-Later (HNDL) Against `.dnam-seal`** | Commercial `.dnam-seal` (`DNSL`) payloads circulate offline for years on user storage and hardware pedalboards while protecting proprietary hardware IP (`REQ-8.3`, `REQ-8.4`). | Pure classical `X25519` HPKE ciphertexts recorded today can be decrypted retroactively once cryptographically relevant quantum computers arrive. |
| **3. Structured Cyclotomic-Lattice Risk & 10-Year ROM Roots** | November 2026 quantum cryptanalysis over structured power-of-two cyclotomic lattices demonstrates why 10-year non-updatable hardware OEM roots must avoid algebraic assumptions and why container envelopes must remain suite-agile. | Hardcoding unframed lattice-only keys into OEM ROM or fixed-offset container structs risks permanent hardware lock-in if lattice parameters weaken. |

Because DNAM targets consumer and professional audio hardware, plugins, DAWs, and web runtimes—with zero government national-security CNSA-only deployment requirement—SONA v5.0 avoids double-suite profile bloat by standardizing **one canonical mandatory v5.0 cryptographic suite per role** behind a `suite_id: U16` + length-framed `zerocopy 0.8` wire descriptor. Reserving `suite_id: U16` and explicit length fields guarantees forward agility for future non-lattice algorithms (such as code-based `HQC` KEM) without another container version break.

---

## 2. Decision & Cryptographic Suite Matrix

| Cryptographic Role & Spec Rule | Canonical v5.0 Suite ID & Algorithm | Standard & Construction | Wire Footprint & Load-Time Budget |
| :--- | :--- | :--- | :--- |
| **Pinned OEM Hardware Root CA (`ref[sec.drm.oem-certificate]`)** | `SUITE_SIG_SLH_DSA_SHAKE_192S` (`0x0001`) | NIST FIPS 205 `SLH-DSA-SHAKE-192s` (stateless hash-based signatures; zero algebraic/lattice assumptions) | 48 B ROM-pinned OEM Root CA public key; 16,224 B signature authenticating `OemDeviceCertificate` (`"DNAM-OEM-DEVICE-CERT-V3"`) |
| **Creator, Marketplace & Vault Signatures (`ref[sec.sig.prefix-delegation]`, `ref[container.proj.auth-signature]`)** | `SUITE_SIG_MLDSA87_ECDSA_P384_SHA384` (`0x0002`) | IETF RFC 10073 Composite `MLDSA87-ECDSA-P384-SHA384` (fail-closed: both `ML-DSA-87` and canonical low-`S` `ECDSA-P384` must verify) | 2,689 B composite public key (`2,592 B` `ML-DSA-87` \|\| `97 B` uncompressed SEC1 `P-384`); length-framed composite signature in `DAU2`, `DAI2`, `DSA2`, and 64 B-padded `.dnam-proj` `AUTH` |
| **`.dnam-seal` (`DNSL`/`DNPL`/`DME1`) & `DeviceAllowlisted` HPKE (`ref[sec.drm.hpke-record-encryption]`)** | `SUITE_HPKE_MLKEM1024_P384_SHAKE256_CHACHA20POLY1305` (`0x0001`) | `draft-ietf-hpke-pq` hybrid `ML-KEM-1024 + ECDH-P384` KEM + `SHAKE256` combiner/KDF + `ChaCha20-Poly1305` (256-bit AEAD) | 1,665 B recipient public key (`1,568 B` `ML-KEM-1024` \|\| `97 B` uncompressed SEC1 `P-384`); 8 B `HpkeSlotHeaderWire` + 1,665 B `enc` + 48 B wrapped CEK/tag (1,721 B/slot) |
| **Content Hashing & Symmetric AEAD (`ref[sec.jcs.immutable-header-digest]`)** | Unchanged (`SHA-256`, `HMAC-SHA256`, `ChaCha20-Poly1305`, `CRC-32C`) | RFC 8785 JCS `immutable_header_sha256`, RFC 8439 `ChaCha20-Poly1305` (256-bit key) | Already >= 128-bit post-quantum security margin; 0 byte change to Arena 0..3 or `DCRC` |

### 2.1 Load-Time Latency, Zero Real-Time Overhead & Pure-Rust Crate Selection

1. **Latency & Real-Time Isolation (`REQ-8.4`):** All signature verification (`SLH-DSA-SHAKE-192s`, RFC 10073 `MLDSA87-ECDSA-P384-SHA384`) and HPKE decapsulation (`ML-KEM-1024 + P-384`) run strictly at cold container load or sealing time (`< 2 ms` cold container load on commodity ARM64/x86-64 hosts, `0` real-time `48 kHz` / `3 kHz` DSP flops, zero `FDIV`/`FSQRT`/`IDIV`/`libm` added to real-time audio paths).
2. **`#![no_std]` + `wasm32`-Clean Pure-Rust Crate Selection (`ref[sdk.rust.safe-rust-and-boundaries]`):** DNAM wires formally verified `libcrux-ml-kem` (`ML-KEM-1024`) and `libcrux-ml-dsa` (`ML-DSA-87`) alongside RustCrypto `slh-dsa` (`SLH-DSA-SHAKE-192s`), `p384` (`ECDSA-P384` and `ECDH-P384`), and `sha3` (`SHAKE256`) with existing `sha2` (`SHA-384`/`SHA-256`) and `chacha20poly1305` behind `dnam_engine::provenance::CryptoProvider` (`default-features = false`, `alloc` + `zeroize`, `#![forbid(unsafe_code)]` at DNAM boundaries, zero C/OpenSSL FFI). `dnam-kernels` and `dnam-vm` remain 100% free of cryptographic dependencies, while workspace guardrails mechanically ban 256-bit ECC crates (`ed25519-dalek`, `x25519-dalek`, `p256`, `k256`).
3. **Desktop Studio Auto-Update Scope Boundary:** `packages/studio` continues using OS-level code signing (macOS notarization / Windows Authenticode), TLS 1.3 transport, and upstream `tauri-plugin-updater` for desktop application binary updates until Tauri ships upstream post-quantum updater support. Meanwhile, 100% of DNAM containers (`.dnam`, `.dnam-seal`, `.dnam-prev`, `.dnam-proj`), OEM certificates, and marketplace receipts purge 256-bit ECC completely.

---

## 3. Consequences & Evaluated Rejected Alternatives

### 3.1 Trade-Off Analysis of Rejected Alternatives

| Rejected Design Alternative | Technical & Security Flaw | Reason Rejected |
| :--- | :--- | :--- |
| **Retaining 256-Bit `Ed25519` / `X25519` Envelopes** | Vulnerable to HNDL decryption of `.dnam-seal` IP and subject to December 2026 256-bit ECC deprecation schedules (`PP-26-4956`) in fixed 32 B / 64 B / 80 B / 128 B wire layouts. | Wastes SONA v5.0's clean zero-legacy container cut and forces a breaking v6.0 migration after commercial hardware ships. |
| **Classical-Only `P-384` Signatures & ECDH** | Resolves 256-bit ECC margin erosion but provides zero post-quantum confidentiality against HNDL or post-quantum authenticity for long-lived `.dnam` and `.dnam-seal` assets. | Fails to protect multi-year commercial hardware IP and requires another cryptographic wire overhaul within the hardware lifecycle. |
| **Pure Lattice-Only `ML-DSA` / `ML-KEM` Without `P-384` or `SLH-DSA` OEM Roots** | Relies solely on structured power-of-two cyclotomic lattice assumptions for both ephemeral encapsulation and 10-year non-updatable OEM hardware ROM roots. | A structural lattice break would simultaneously compromise classical security and brick ROM-pinned OEM roots; hybrid `P-384` defense-in-depth and hash-based `SLH-DSA` roots eliminate this single-assumption failure mode. |
| **Dual-Profile Government CNSA Pure-Lattice + Consumer Hybrid Suites** | Doubles firmware code size, test surface, and downgrade-attack complexity in embedded audio DSPs (`Cortex-A76`, WebAssembly) despite DNAM having zero government CNSA-only deployment requirement. | Adds unnecessary firmware bloat; `suite_id: U16` length framing provides clean future agility without shipping redundant v5.0 profiles. |

### 3.2 Positive Consequences & Trade-Offs

1. **Positive Consequences:** Eliminates 256-bit ECC completely from all DNAM containers and Rust/WASM crates before v5.0 release; protects `.dnam-seal` IP against HNDL with hybrid `ML-KEM-1024 + P-384` HPKE; insulates 10-year ROM-pinned OEM roots from algebraic/lattice breakthroughs via 48 B hash-based `SLH-DSA-SHAKE-192s` keys; preserves `REQ-5.6` zero-mutation 4-tier prefix stripping and `REQ-8.4` zero real-time DSP overhead; and future-proofs wire framing via `suite_id: U16` length-prefixed `zerocopy 0.8` headers.
2. **Trade-Offs:** Container authentication and sealing metadata grows from ~0.1–0.5 KiB to ~7.5–16 KiB per signature/certificate (negligible relative to multi-megabyte audio vaults and multi-tens-of-kilobyte `.dnam` containers), and cold load-time verification rises from ~0.1 ms to `< 2 ms` while real-time `48 kHz` / `3 kHz` audio execution remains 100% unaffected.
