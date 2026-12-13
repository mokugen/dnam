/**
 * Suite-agile post-quantum key derivation, signing (RFC 10073 `MLDSA87-ECDSA-P384-SHA384`,
 * `SLH-DSA-SHAKE-192s`, hybrid `ML-KEM-1024 + P-384`), SHA-256, HMAC-SHA256, and hex conversion
 * utilities (`ADR-0031`, `ref[sdk.ts.provenance.security-and-drm]`).
 *
 * @module
 */

import { DnamError } from "../errors.js";
import { coerceBytes } from "../internal/coerce.js";
import { getActiveDriver } from "../internal/native/load.js";

/** OEM Root CA signature suite identifier (`SLH-DSA-SHAKE-192s`). */
export const SUITE_SIG_SLH_DSA_SHAKE_192S = 0x0001;

/** Creator, Marketplace, and Vault composite signature suite identifier (`MLDSA87-ECDSA-P384-SHA384`). */
export const SUITE_SIG_MLDSA87_ECDSA_P384_SHA384 = 0x0002;

/** Hybrid post-quantum HPKE KEM suite identifier (`ML-KEM-1024 + P-384 + SHAKE256 + ChaCha20-Poly1305`). */
export const SUITE_HPKE_MLKEM1024_P384_SHAKE256_CHACHA20POLY1305 = 0x0001;

/**
 * Converts a lowercase/uppercase hex string into a `Uint8Array`.
 */
export function hexToBytes(hex: string): Uint8Array {
  const clean = hex.trim();
  if (clean.length % 2 !== 0) {
    throw new DnamError("ERR_DNAM_VALIDATION", "Hex string must have an even number of characters");
  }
  const out = new Uint8Array(clean.length / 2);
  for (let i = 0; i < out.length; i++) {
    const byte = Number.parseInt(clean.slice(i * 2, i * 2 + 2), 16);
    if (Number.isNaN(byte)) {
      throw new DnamError("ERR_DNAM_VALIDATION", `Invalid hex character at index ${String(i * 2)}`);
    }
    out[i] = byte;
  }
  return out;
}

/**
 * Converts a `Uint8Array` into a lowercase hex string.
 */
export function bytesToHex(bytes: Uint8Array | ArrayBuffer | ArrayBufferView): string {
  const u8 = coerceBytes(bytes);
  let out = "";
  for (let i = 0; i < u8.length; i++) {
    out += (u8[i] ?? 0).toString(16).padStart(2, "0");
  }
  return out;
}

/**
 * Computes the lowercase hex SHA-256 digest of `data`.
 */
export function sha256Hex(data: Uint8Array | ArrayBuffer | ArrayBufferView): string {
  return getActiveDriver().sha256Hex(coerceBytes(data));
}

/**
 * Computes the lowercase hex HMAC-SHA256 digest of `message` under `key32`.
 */
export function hmacSha256Hex(
  key32: Uint8Array | string,
  message: Uint8Array | ArrayBuffer | ArrayBufferView,
): string {
  const key = typeof key32 === "string" ? hexToBytes(key32) : key32;
  return getActiveDriver().hmacSha256Hex(key, coerceBytes(message));
}

/**
 * Derives the `2,689 B` (`5,378` lowercase hex chars) RFC 10073 `MLDSA87-ECDSA-P384-SHA384`
 * composite public key from a 32-byte deterministic seed.
 */
export function compositePublicKey(seed32: Uint8Array | string): string {
  const seed = typeof seed32 === "string" ? hexToBytes(seed32) : seed32;
  return getActiveDriver().compositePubkeyHex(seed);
}

/**
 * Signs `message` using a 32-byte RFC 10073 `MLDSA87-ECDSA-P384-SHA384` seed, returning the
 * `4,723 B` (`9,446` lowercase hex chars) composite signature.
 */
export function compositeSign(
  seed32: Uint8Array | string,
  message: Uint8Array | ArrayBuffer | ArrayBufferView,
): string {
  const seed = typeof seed32 === "string" ? hexToBytes(seed32) : seed32;
  return getActiveDriver().compositeSignHex(seed, coerceBytes(message));
}

/**
 * Derives the `48 B` (`96` lowercase hex chars) `SLH-DSA-SHAKE-192s` OEM root CA public key
 * from a 32-byte deterministic seed.
 */
export function slhDsa192sPublicKey(seed32: Uint8Array | string): string {
  const seed = typeof seed32 === "string" ? hexToBytes(seed32) : seed32;
  return getActiveDriver().slhDsa192sPubkeyHex(seed);
}

/**
 * Signs `message` using a 32-byte `SLH-DSA-SHAKE-192s` seed, returning the `16,224 B`
 * (`32,448` lowercase hex chars) signature.
 */
export function slhDsa192sSign(
  seed32: Uint8Array | string,
  message: Uint8Array | ArrayBuffer | ArrayBufferView,
): string {
  const seed = typeof seed32 === "string" ? hexToBytes(seed32) : seed32;
  return getActiveDriver().slhDsa192sSignHex(seed, coerceBytes(message));
}

/**
 * Derives the `1,665 B` (`3,330` lowercase hex chars) hybrid `ML-KEM-1024 + P-384` recipient
 * public key from a 32-byte deterministic device seed.
 */
export function hybridKemPublicKey(deviceSeed32: Uint8Array | string): string {
  const sec = typeof deviceSeed32 === "string" ? hexToBytes(deviceSeed32) : deviceSeed32;
  return getActiveDriver().hybridKemPubkeyHex(sec);
}
