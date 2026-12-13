/**
 * `.dnam-seal` (`DNSL`) hardware envelope sealing (`seal`), unsealing (`unseal`), hybrid
 * `ML-KEM-1024 + P-384` HPKE CEK wrapping, and 64B cache-line `ChaCha20` arena encryption
 * (`ADR-0031`, `ref[sdk.ts.provenance.security-and-drm]`, `ref[sec.drm.dnsl-public-framing]`).
 *
 * @module
 */

import { coerceBytes } from "../internal/coerce.js";
import { deepFreeze } from "../internal/freeze.js";
import { getActiveDriver } from "../internal/native/load.js";
import { Model } from "../model/model.js";
import type { ParameterValueMap } from "../parameters/typed-model.js";
import { camelToWireObject } from "../schema/case-codec.js";
import type { OemDeviceCertificate } from "../schema/signatures.js";
import { hexToBytes } from "./keys.js";

/**
 * Options for `seal(modelOrBytes, options)`.
 */
export interface SealOptions {
  readonly recipientCertificates: readonly OemDeviceCertificate[];
  readonly trustedOemPubkeysHex: Readonly<Record<string, string>>;
  readonly marketplaceSeed: Uint8Array | string;
  readonly ephemeralSecret: Uint8Array | string;
  readonly cek: Uint8Array | string;
  readonly nonce12: Uint8Array | string;
}

/**
 * Options for `unseal(sealedBytes, options)`.
 */
export interface UnsealOptions {
  readonly deviceIdHash?: string;
  readonly deviceSecret?: Uint8Array | string;
  readonly trustedMarketplacePubkeyHex?: string;
}

/**
 * Hybrid `ML-KEM-1024 + P-384` HPKE wrapped CEK payload returned by `wrapDeviceCek`.
 */
export interface WrappedDeviceCek {
  readonly deviceHpkeEncHex: string;
  readonly wrappedCekHex: string;
}

function toBytes(val: Uint8Array | string): Uint8Array {
  return typeof val === "string" ? hexToBytes(val) : val;
}

/**
 * Seals an inner `.dnam` `Model` (or raw container bytes) into a 64-byte aligned `.dnam-seal`
 * (`b"DNSL"`) hardware-bound envelope (`ref[sec.drm.dnsl-public-framing]`).
 */
export function seal<TParams extends ParameterValueMap = Record<string, number | string>>(
  modelOrBytes: Model<TParams> | Uint8Array | ArrayBuffer | ArrayBufferView,
  options: SealOptions,
): Uint8Array {
  const innerBytes =
    modelOrBytes instanceof Model ? modelOrBytes.toBytes() : coerceBytes(modelOrBytes);
  const certsJson = JSON.stringify(camelToWireObject(options.recipientCertificates));
  const oemPksJson = JSON.stringify(options.trustedOemPubkeysHex);
  return getActiveDriver().sealContainer(
    innerBytes,
    certsJson,
    oemPksJson,
    toBytes(options.marketplaceSeed),
    toBytes(options.ephemeralSecret),
    toBytes(options.cek),
    toBytes(options.nonce12),
  );
}

/**
 * Unseals a `.dnam-seal` (`b"DNSL"`) hardware-bound envelope using the device's 32-byte
 * hybrid `ML-KEM-1024 + P-384` secret seed, returning the decrypted inner `Model`
 * (`ref[sec.drm.dnsl-public-framing]`).
 */
export function unseal(
  sealedBytes: Uint8Array | ArrayBuffer | ArrayBufferView,
  options?: UnsealOptions,
): Model {
  const devSec = options?.deviceSecret !== undefined ? toBytes(options.deviceSecret) : undefined;
  const innerBytes = getActiveDriver().unsealContainer(
    coerceBytes(sealedBytes),
    options?.deviceIdHash,
    devSec,
    options?.trustedMarketplacePubkeyHex,
  );
  return Model.from(innerBytes, {
    ...(options?.deviceIdHash !== undefined ? { deviceIdHash: options.deviceIdHash } : {}),
    ...(devSec !== undefined ? { deviceSecret: devSec } : {}),
    ...(options?.trustedMarketplacePubkeyHex !== undefined
      ? { trustedMarketplacePubkeyHex: options.trustedMarketplacePubkeyHex }
      : {}),
  });
}

/**
 * Wraps a 32-byte Content Encryption Key (`cek`) for an OEM device (`ML-KEM-1024 + P-384` HPKE +
 * `SHAKE256` + `ChaCha20-Poly1305`), returning the `1,665 B` `deviceHpkeEncHex` and `48 B`
 * `wrappedCekHex`.
 */
export function wrapDeviceCek(options: {
  readonly ephemeralSecret: Uint8Array | string;
  readonly deviceRecipientPubkey: Uint8Array | string;
  readonly deviceIdHash: string;
  readonly cek: Uint8Array | string;
}): WrappedDeviceCek {
  const jsonStr = getActiveDriver().wrapDeviceCek(
    toBytes(options.ephemeralSecret),
    toBytes(options.deviceRecipientPubkey),
    options.deviceIdHash,
    toBytes(options.cek),
  );
  return deepFreeze(JSON.parse(jsonStr) as WrappedDeviceCek);
}

/**
 * Applies RFC 8439 `ChaCha20` 64-byte cache-line XOR encryption/decryption over `arenaBytes`.
 */
export function chacha20XorArena(options: {
  readonly arenaBytes: Uint8Array | ArrayBuffer | ArrayBufferView;
  readonly key: Uint8Array | string;
  readonly nonce12: Uint8Array | string;
  readonly startBlockCounter?: number;
}): Uint8Array {
  return getActiveDriver().chacha20XorArena(
    coerceBytes(options.arenaBytes),
    toBytes(options.key),
    toBytes(options.nonce12),
    options.startBlockCounter ?? 0,
  );
}
