/**
 * Deterministic `0-ULP` sharded solver types, canonical index-order `f64` gradient reducers,
 * packed `7,104 B` `"GRAS"` capsule helpers, and Web Crypto SHA-256 hashing shared across
 * `WorkerTrainerWasm`, `CoordinatorWorker`, `ComputeWorker`, `TrainerWorkerPool`, and
 * `TrainerSession` (`REQ-4.3`, `ref[sdk.ts.web-audio.realtime-bridge]`). Zero `node:*` imports.
 *
 * @module
 */

/** Canonical Constructive Strip Booster chunk length (`16,384` host frames). */
export const BOOSTER_SHARD_CHUNK_FRAMES = 16_384;

/** Exact `64 B`-aligned byte length of one `AfarsGrasCapsuleWire` record (`111 x 64 B`). */
export const AFARS_GRAS_WIRE_BYTES = 7_104;

/** Byte offset of `uatt_loss: f64le` inside `AfarsGrasCapsuleWire` (`106..114`). */
export const AFARS_GRAS_UATT_LOSS_OFFSET = 106;

/** Maximum controls encoded per `AFARS` setting shard (`16`). */
export const AFARS_MAX_CONTROLS = 16;

/** Maximum tier-sorted `AFARS` natural target coordinates (`128`). */
export const AFARS_MAX_TARGETS = 128;

/** Bit 0 of `AFARS` shard flags: setting is the active Reference Pivot. */
export const AFARS_SHARD_FLAG_REFERENCE_PIVOT = 1 << 0;

/** Bit 1 of `AFARS` shard flags: setting originated from a `MODE_A_SWEEP` trajectory. */
export const AFARS_SHARD_FLAG_SWEEP = 1 << 1;

/** Bit 2 of `AFARS` shard flags: discrete switch option differs from declared default. */
export const AFARS_SHARD_FLAG_SWITCH_FLIP = 1 << 2;

/** Maximum `f64` outputs per Booster shard (`1` loss + `34` Ultra grads = `35`, rounded to `40`). */
export const MAX_SHARD_OUT_F64 = 40;

/** One stereo stem, micro-candidate, or `<= 16,384`-frame Constructive Strip Booster chunk. */
export interface BoosterShardItem {
  readonly dryL: Float32Array;
  readonly dryR: Float32Array;
  readonly wetL: Float32Array;
  readonly wetR: Float32Array;
}

/** Input specification for a sharded Constructive Strip Booster / anchor co-training step. */
export interface BoosterShardStepSpec {
  readonly dbinBytes: Uint8Array;
  readonly tier: 0 | 1 | 2 | 3;
  readonly isStereo: boolean;
  readonly chunkFrames?: number | undefined;
  readonly sampleRateHz: number;
  readonly stepSize: number;
  readonly items: readonly BoosterShardItem[];
}

/** Output of a canonically reduced sharded Constructive Strip Booster step (`0-ULP` `1`-vs-`N`). */
export interface BoosterShardStepResult {
  readonly meanLoss: number;
  readonly perItemLosses: Float64Array;
  readonly reducedGrads: Float64Array;
  readonly updatedDbinBytes: Uint8Array;
  readonly dbinSha256Hex: string;
}

/** One independent per-setting `P = 0` `AFARS` homotopy shard (`>= 128` aligned frames). */
export interface AfarsSettingShardItem {
  readonly stemIndex: number;
  readonly isReferencePivot?: boolean | undefined;
  readonly isSweep?: boolean | undefined;
  readonly isSwitchFlip?: boolean | undefined;
  readonly uNorm: Float32Array;
  readonly switchOpts?: Uint8Array | undefined;
  readonly dryL: Float32Array;
  readonly dryR: Float32Array;
  readonly wetL: Float32Array;
  readonly wetR: Float32Array;
}

/** Input specification for sharded per-setting `P = 0` `AFARS` homotopy + closed-form assembly. */
export interface AfarsSettingShardSpec {
  readonly dbinBytes: Uint8Array;
  readonly tier: 0 | 1 | 2 | 3;
  readonly isStereo: boolean;
  readonly sampleRateHz: number;
  readonly numControls?: number | undefined;
  readonly switchCtrlMask?: number | undefined;
  readonly maxIters?: number | undefined;
  readonly targetIds?: Uint16Array | undefined;
  readonly items: readonly AfarsSettingShardItem[];
}

/** Output of sharded per-setting `P = 0` `AFARS` homotopy + deterministic `"GRAS"` assembly (`0-ULP`). */
export interface AfarsSettingShardResult {
  readonly meanLoss: number;
  readonly perItemLosses: Float64Array;
  readonly grasCapsules: readonly Uint8Array[];
  readonly packedGrasBytes: Uint8Array;
  readonly updatedDbinBytes: Uint8Array;
  readonly dbinSha256Hex: string;
}

/**
 * Validates that a `"GRAS"` byte buffer holds `W_s >= 1` contiguous `7,104 B`
 * `AfarsGrasCapsuleWire` records (`W_s = 1` stationary, `W_s = 5` sweep knots).
 */
export function isValidPackedGrasBytes(bytes: Uint8Array): boolean {
  return (
    bytes.byteLength >= AFARS_GRAS_WIRE_BYTES && bytes.byteLength % AFARS_GRAS_WIRE_BYTES === 0
  );
}

/**
 * Encodes `AFARS` per-setting boolean flags into the canonical `AFARS_SHARD_FLAG_*` bitmask.
 */
export function encodeAfarsShardFlags(item: {
  readonly isReferencePivot?: boolean | undefined;
  readonly isSweep?: boolean | undefined;
  readonly isSwitchFlip?: boolean | undefined;
}): number {
  let flags = 0;
  if (item.isReferencePivot === true) {
    flags |= AFARS_SHARD_FLAG_REFERENCE_PIVOT;
  }
  if (item.isSweep === true) {
    flags |= AFARS_SHARD_FLAG_SWEEP;
  }
  if (item.isSwitchFlip === true) {
    flags |= AFARS_SHARD_FLAG_SWITCH_FLIP;
  }
  return flags;
}

/**
 * Reads `uatt_loss` (`f64le`) from record `recordIndex` inside a packed `W_s x 7,104 B` `"GRAS"`
 * buffer (`ref[container.proj.stat-uplo-u]`).
 */
export function readGrasCapsuleUattLoss(grasBytes: Uint8Array, recordIndex = 0): number {
  const base = recordIndex * AFARS_GRAS_WIRE_BYTES;
  if (base < 0 || base + AFARS_GRAS_WIRE_BYTES > grasBytes.byteLength) {
    return Number.NaN;
  }
  const view = new DataView(grasBytes.buffer, grasBytes.byteOffset + base, AFARS_GRAS_WIRE_BYTES);
  return view.getFloat64(AFARS_GRAS_UATT_LOSS_OFFSET, true);
}

/**
 * Concatenates per-setting `7,104 B` `"GRAS"` capsules strictly in canonical index order
 * `0..capsules.length - 1`, preserving `0-ULP` worker-count invariance.
 */
export function packGrasCapsulesCanonical(capsules: readonly Uint8Array[]): Uint8Array {
  const totalBytes = capsules.length * AFARS_GRAS_WIRE_BYTES;
  const out = new Uint8Array(totalBytes);
  for (let i = 0; i < capsules.length; i += 1) {
    const cap = capsules[i];
    if (cap && cap.byteLength === AFARS_GRAS_WIRE_BYTES) {
      out.set(cap, i * AFARS_GRAS_WIRE_BYTES);
    }
  }
  return out;
}

/**
 * Returns the exact booster gradient vector length (`2 + 4 * active_strips(tier)`) matching
 * `packages/js/rust/wasm/trainer/shards.rs`.
 */
export function boosterGradLengthForTier(tier: 0 | 1 | 2 | 3): number {
  const stripsPerTier = [1, 2, 4, 8] as const;
  return 2 + (stripsPerTier[tier] ?? 1) * 4;
}

/**
 * Sums per-shard `f64` vectors strictly in canonical index order `0..vectors.length - 1`
 * and divides by `vectors.length`, guaranteeing `0-ULP` bit-identical reduction regardless of
 * worker count or task completion order.
 */
export function reduceShardVectorsCanonical(
  vectors: readonly Float64Array[],
  expectedLen: number,
): Float64Array {
  const out = new Float64Array(expectedLen);
  if (vectors.length === 0 || expectedLen === 0) {
    return out;
  }
  for (let idx = 0; idx < vectors.length; idx += 1) {
    const vec = vectors[idx];
    if (!vec) {
      continue;
    }
    for (let k = 0; k < expectedLen; k += 1) {
      out[k] = (out[k] ?? 0) + (vec[k] ?? 0);
    }
  }
  const inv = 1.0 / vectors.length;
  for (let k = 0; k < expectedLen; k += 1) {
    out[k] = (out[k] ?? 0) * inv;
  }
  return out;
}

/**
 * Computes canonical mean of per-item losses in strict index order `0..losses.length - 1`.
 */
export function reduceMeanLossCanonical(losses: Float64Array): number {
  if (losses.length === 0) {
    return 0;
  }
  let sum = 0;
  for (let i = 0; i < losses.length; i += 1) {
    sum += losses[i] ?? 0;
  }
  return sum / losses.length;
}

/**
 * Splits a long stereo audio pair into `<= chunkFrames` (`16,384`-frame default) Constructive
 * Strip Booster shard items in canonical chronological order.
 */
export function chunkStereoAudioForBooster(
  dryL: Float32Array,
  dryR: Float32Array,
  wetL: Float32Array,
  wetR: Float32Array,
  chunkFrames = BOOSTER_SHARD_CHUNK_FRAMES,
): readonly BoosterShardItem[] {
  const total = Math.min(dryL.length, dryR.length, wetL.length, wetR.length);
  const step = Math.max(1, Math.min(BOOSTER_SHARD_CHUNK_FRAMES, Math.trunc(chunkFrames)));
  const items: BoosterShardItem[] = [];
  for (let offset = 0; offset < total; offset += step) {
    const end = Math.min(total, offset + step);
    items.push({
      dryL: dryL.subarray(offset, end),
      dryR: dryR.subarray(offset, end),
      wetL: wetL.subarray(offset, end),
      wetR: wetR.subarray(offset, end),
    });
  }
  return items;
}

/**
 * Computes lowercase hex SHA-256 of `bytes` using standard Web Crypto (`crypto.subtle`) so it
 * works identically in browsers, Web Workers, and Node.js 26 without `node:*` imports.
 */
export async function sha256HexAsync(bytes: Uint8Array): Promise<string> {
  const copy = new Uint8Array(bytes.byteLength);
  copy.set(bytes);
  const digest = new Uint8Array(await globalThis.crypto.subtle.digest("SHA-256", copy.buffer));
  let hex = "";
  for (let i = 0; i < digest.length; i += 1) {
    hex += (digest[i] ?? 0).toString(16).padStart(2, "0");
  }
  return hex;
}
