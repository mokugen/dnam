/**
 * Deterministic `0-ULP` sharded solver types, canonical index-order `f64` gradient/adjoint
 * reducers, and Web Crypto SHA-256 hashing shared across `WorkerTrainerWasm`,
 * `CoordinatorWorker`, `ComputeWorker`, `TrainerWorkerPool`, and `TrainerSession`
 * (`REQ-4.3`, `ref[sdk.ts.web-audio.realtime-bridge]`). Zero `node:*` imports.
 *
 * @module
 */

/** Canonical Constructive Strip Booster chunk length (`16,384` host frames). */
export const BOOSTER_SHARD_CHUNK_FRAMES = 16_384;

/** Number of `GRA(u)` stationary adjoint output channels (`GRA_OUT_DELTA_DIM = 81`). */
export const GRA_ADJ_DIM = 81;

/** Maximum `GRA(u)` basis coordinates per stem (`GRA_MAX_XI = 64`). */
export const GRA_MAX_XI = 64;

/** Maximum `f64` outputs per shard (`1` loss + `max(81, 34)` = `82`, rounded to `84`). */
export const MAX_SHARD_OUT_F64 = 84;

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

/** One control-space stem (`30..90`-stem `GRA(u)` hypernetwork stationary adjoint shard). */
export interface GraShardItem {
  readonly xi: Float64Array;
  readonly dryL: Float32Array;
  readonly dryR: Float32Array;
  readonly wetL: Float32Array;
  readonly wetR: Float32Array;
}

/** Input specification for sharded `30..90`-stem `GRA(u)` stationary adjoint evaluation. */
export interface GraShardEvalSpec {
  readonly dbinBytes: Uint8Array;
  readonly tier: 0 | 1 | 2 | 3;
  readonly isStereo: boolean;
  readonly sampleRateHz: number;
  readonly items: readonly GraShardItem[];
}

/** Output of canonically reduced sharded `GRA(u)` stationary adjoint evaluation (`0-ULP`). */
export interface GraShardEvalResult {
  readonly meanLoss: number;
  readonly perItemLosses: Float64Array;
  readonly reducedAdjGra81: Float64Array;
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
