/**
 * Suite-agile post-quantum marketplace authentication (`DAU2`), encrypted mutable trailers
 * (`DME1`), plaintext mutable trailers (`DMU1`), hybrid `ML-KEM-1024 + P-384` HPKE recipient
 * slots, and record directories (`ADR-0031`, `ref[sdk.ts.provenance.security-and-drm]`,
 * `ref[sec.sig.suite-agile-pqc]`).
 *
 * @module
 */

import { coerceBytes } from "../internal/coerce.js";
import { deepFreeze } from "../internal/freeze.js";
import { getActiveDriver } from "../internal/native/load.js";
import {
  bytesToHex,
  SUITE_HPKE_MLKEM1024_P384_SHAKE256_CHACHA20POLY1305,
  SUITE_SIG_MLDSA87_ECDSA_P384_SHA384,
} from "./keys.js";

/**
 * Decoded or input specification for a `DAU2` authentication envelope (`ref[sec.sig.suite-agile-pqc]`).
 */
export interface Dau2EnvelopeSpec {
  readonly authKind: 0 | 1 | 2;
  readonly creatorSigSuiteId?: number;
  readonly creatorPubkeyHex: string;
  readonly creatorMaxTier: number;
  readonly masterPrefixesHex: readonly string[];
  readonly creatorSignatureHex: string;
  readonly marketplaceSigSuiteId?: number | null;
  readonly marketplacePubkeyHex?: string | null;
  readonly policyBytes?: Uint8Array | string;
  readonly buyerMaxTier?: number | null;
  readonly buyerPrefixesHex?: readonly string[];
  readonly marketplaceSignatureHex?: string | null;
}

/**
 * Decoded `DAU2` authentication envelope.
 */
export interface DecodedDau2Envelope {
  readonly authKind: 0 | 1 | 2;
  readonly creatorSigSuiteId: number;
  readonly creatorPubkeyHex: string;
  readonly creatorMaxTier: number;
  readonly masterPrefixesHex: readonly string[];
  readonly creatorSignatureHex: string;
  readonly marketplaceSigSuiteId: number | null;
  readonly marketplacePubkeyHex: string | null;
  readonly policyBytesHex: string;
  readonly buyerMaxTier: number | null;
  readonly buyerPrefixesHex: readonly string[];
  readonly marketplaceSignatureHex: string | null;
}

/**
 * Suite-agile hybrid HPKE recipient slot (`kemSuiteId`, `1,665 B` `encHex`, `48 B` `wrappedCekAndTagHex`).
 */
export interface HpkeSlotEntry {
  readonly kemSuiteId: number;
  readonly encHex: string;
  readonly wrappedCekAndTagHex: string;
}

/**
 * Serializes a `DAU2` authentication envelope into wire bytes (`ref[sec.sig.suite-agile-pqc]`).
 */
export function encodeDau2(spec: Dau2EnvelopeSpec): Uint8Array {
  const policyHex =
    spec.policyBytes === undefined
      ? ""
      : typeof spec.policyBytes === "string"
        ? spec.policyBytes
        : bytesToHex(spec.policyBytes);
  const payload = JSON.stringify({
    authKind: spec.authKind,
    creatorSigSuiteId: spec.creatorSigSuiteId ?? SUITE_SIG_MLDSA87_ECDSA_P384_SHA384,
    creatorPubkeyHex: spec.creatorPubkeyHex,
    creatorMaxTier: spec.creatorMaxTier,
    masterPrefixesHex: spec.masterPrefixesHex,
    creatorSignatureHex: spec.creatorSignatureHex,
    marketplaceSigSuiteId: spec.marketplaceSigSuiteId ?? null,
    marketplacePubkeyHex: spec.marketplacePubkeyHex ?? null,
    policyBytesHex: policyHex,
    buyerMaxTier: spec.buyerMaxTier ?? null,
    buyerPrefixesHex: spec.buyerPrefixesHex ?? [],
    marketplaceSignatureHex: spec.marketplaceSignatureHex ?? null,
  });
  return getActiveDriver().encodeDau2Envelope(payload);
}

/**
 * Parses and validates a `DAU2` authentication envelope from wire bytes.
 */
export function decodeDau2(
  wireBytes: Uint8Array | ArrayBuffer | ArrayBufferView,
): DecodedDau2Envelope {
  const jsonStr = getActiveDriver().decodeDau2Envelope(coerceBytes(wireBytes));
  return deepFreeze(JSON.parse(jsonStr) as DecodedDau2Envelope);
}

/**
 * Builds a 20-byte `DME1` encrypted mutable frame header (`ref[sec.drm.dme1-mutable-suffix]`).
 */
export function buildDme1Header(options: {
  readonly profile: number;
  readonly recipientCount: number;
  readonly ciphertextLength: number;
}): Uint8Array {
  return getActiveDriver().buildDme1Header(
    options.profile,
    options.recipientCount,
    options.ciphertextLength,
  );
}

/**
 * Validates and parses decrypted `DME1` plaintext against recipient SHA-256 key digests (hex).
 */
export function parseDme1Plaintext(
  plaintext: Uint8Array | ArrayBuffer | ArrayBufferView,
  recipientKeyDigestsHex: readonly string[],
): Record<string, unknown> {
  const jsonStr = getActiveDriver().parseDme1Plaintext(
    coerceBytes(plaintext),
    recipientKeyDigestsHex,
  );
  return deepFreeze(JSON.parse(jsonStr) as Record<string, unknown>);
}

/**
 * Builds a 64B-aligned `DMU1` mutable trailer frame from `mutableJson` and `capacity`.
 */
export function buildDmu1Frame(
  mutableJson: string | Record<string, unknown> | Uint8Array,
  capacity: number,
): Uint8Array {
  let bytes: Uint8Array;
  if (mutableJson instanceof Uint8Array) {
    bytes = mutableJson;
  } else {
    const str = typeof mutableJson === "string" ? mutableJson : JSON.stringify(mutableJson);
    bytes = new TextEncoder().encode(str);
  }
  return getActiveDriver().buildDmu1Frame(bytes, capacity);
}

/**
 * Parses and validates a 64B-aligned `DMU1` mutable trailer frame.
 */
export function parseDmu1Frame(
  frameBytes: Uint8Array | ArrayBuffer | ArrayBufferView,
): Record<string, unknown> {
  const jsonStr = getActiveDriver().parseDmu1Frame(coerceBytes(frameBytes));
  return deepFreeze(JSON.parse(jsonStr) as Record<string, unknown>);
}

/**
 * Encodes HPKE recipient key SHA-256 digests (`R = u32le(N) || digest[0..N]`).
 */
export function encodeRecipientKeyIds(keyDigestsHex: readonly string[]): Uint8Array {
  return getActiveDriver().encodeRecipientKeyIds(keyDigestsHex);
}

/**
 * Parses HPKE recipient key SHA-256 digests (`R = u32le(N) || digest[0..N]`).
 */
export function parseRecipientKeyIds(
  data: Uint8Array | ArrayBuffer | ArrayBufferView,
  maxRecipients = 16,
): readonly string[] {
  return Object.freeze(getActiveDriver().parseRecipientKeyIds(coerceBytes(data), maxRecipients));
}

/**
 * Encodes a suite-agile HPKE slot vector (`S = u32le(N) || (u16le(kem_suite_id) || u32le(enc_len) || enc || ct_and_tag[48])[0..N]`).
 */
export function encodeHpkeSlots(slots: readonly HpkeSlotEntry[]): Uint8Array {
  const tuples = slots.map((s) => [s.encHex, s.wrappedCekAndTagHex] as const);
  return getActiveDriver().encodeHpkeSlots(JSON.stringify(tuples));
}

/**
 * Parses a suite-agile HPKE slot vector into frozen `HpkeSlotEntry` records.
 */
export function parseHpkeSlots(
  data: Uint8Array | ArrayBuffer | ArrayBufferView,
  expectedCount: number,
  maxRecipients = 16,
): readonly HpkeSlotEntry[] {
  const jsonStr = getActiveDriver().parseHpkeSlots(coerceBytes(data), expectedCount, maxRecipients);
  const tuples = JSON.parse(jsonStr) as readonly (readonly [string, string])[];
  const entries: HpkeSlotEntry[] = tuples.map(([encHex, wrappedCekAndTagHex]) => ({
    kemSuiteId: SUITE_HPKE_MLKEM1024_P384_SHAKE256_CHACHA20POLY1305,
    encHex,
    wrappedCekAndTagHex,
  }));
  return deepFreeze(entries);
}

/**
 * Encodes a record directory (`D = u32le(C) || (u64le(offset) || u64le(length))[0..C]`).
 */
export function encodeRecordDirectory(
  maximumTier: number,
  records: readonly (readonly [number, number])[],
): Uint8Array {
  return getActiveDriver().encodeRecordDirectory(maximumTier, JSON.stringify(records));
}

/**
 * Parses a record directory (`D = u32le(C) || (u64le(offset) || u64le(length))[0..C]`).
 */
export function parseRecordDirectory(
  data: Uint8Array | ArrayBuffer | ArrayBufferView,
  maximumTier: number,
): readonly (readonly [number, number])[] {
  const jsonStr = getActiveDriver().parseRecordDirectory(coerceBytes(data), maximumTier);
  return deepFreeze(JSON.parse(jsonStr) as (readonly [number, number])[]);
}
