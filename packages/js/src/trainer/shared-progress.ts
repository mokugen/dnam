/**
 * External `SharedArrayBuffer` arena, `Atomics.wait` / `Atomics.notify` pool synchronization words,
 * and `256 B` (`64`-word) `DNPR` seqlock reader/writer for background WASM trainer workers
 * (`ref[sdk.ts.web-audio.realtime-bridge]`). Zero `node:*` imports.
 *
 * @module
 */

import {
  AFARS_GRAS_WIRE_BYTES,
  AFARS_MAX_CONTROLS,
  AFARS_MAX_TARGETS,
  MAX_SHARD_OUT_F64,
} from "./sharded-solver.js";

/** Initial linear-memory pages for worker trainer WASM instances (`256` pages = `16 MiB`, accommodating the `4 MiB` shadow stack). */
export const TRAINER_WASM_INITIAL_PAGES = 256;

/** Maximum linear-memory pages for isolated worker trainer instances (`8,192` pages = `512 MiB`). */
export const TRAINER_WASM_MAXIMUM_PAGES = 8192;

/** Browser WASM CPU fallback total memory ceiling (`512 MiB`, matching `CPU_WASM_BUDGET_BYTES`). */
export const TRAINER_CPU_WASM_BUDGET_BYTES = 512 * 1024 * 1024;

/** Browser WebGPU worker memory ceiling (`1.5 GiB`, matching `BROWSER_WEBGPU_BUDGET_BYTES`). */
export const TRAINER_BROWSER_WEBGPU_BUDGET_BYTES = 1_536 * 1024 * 1024;

/** Strict WebGPU storage buffer single-binding cap (`128 MiB`, matching `MAX_WEBGPU_BINDING_BYTES`). */
export const TRAINER_MAX_WEBGPU_BINDING_BYTES = 128 * 1024 * 1024;

/** Canonical `DNPR` progress magic word (`"DNPR"`, `0x444e5052`). */
export const DNPR_MAGIC = 0x444e5052;
export const DNPR_WIRE_WORDS = 64;
export const DNPR_WIRE_BYTES = DNPR_WIRE_WORDS * 4;

export const DNPR_WORD_SEQ = 0;
export const DNPR_WORD_FLAGS = 1;
export const DNPR_WORD_STEPS = 2;
export const DNPR_WORD_STAGE_STEPS = 3;
export const DNPR_WORD_BEST_LOSS = 4;
export const DNPR_WORD_DYN_ENV = 5;
export const DNPR_WORD_VIS_META = 6;
export const DNPR_WORD_MAGIC = 15;

export type TrainerStatusCode = 0 | 1 | 2 | 3; // 0=idle, 1=running, 2=completed, 3=failed
export type TrainerPhaseCode = 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9;

export interface SimpleDnprSnapshot {
  readonly seq: number;
  readonly statusCode: TrainerStatusCode;
  readonly phaseCode: TrainerPhaseCode;
  readonly activeTierCode: number;
  readonly progressPermille: number;
  readonly step: number;
  readonly totalSteps: number;
  readonly stageStep: number;
  readonly stageTotalSteps: number;
  readonly bestLoss: number;
}

/** Control `Int32Array` indices inside the shared pool arena header (`32` x `i32` = `128 B`). */
export const POOL_CTRL_WAKE_EPOCH = 0;
export const POOL_CTRL_COMMAND = 1;
export const POOL_CTRL_NUM_TASKS = 2;
export const POOL_CTRL_TASK_CURSOR = 3;
export const POOL_CTRL_COMPLETED_TASKS = 4;
export const POOL_CTRL_FAILED_TASKS = 5;
export const POOL_CTRL_DONE_NOTIFY = 6;
export const POOL_CTRL_WORKERS_READY = 7;
export const POOL_CTRL_ABORT_FLAG = 8;
export const POOL_CTRL_SAMPLE_RATE_HZ = 9;
export const POOL_CTRL_NUM_FRAMES = 10;
export const POOL_CTRL_DBIN_STRIDE_BYTES = 11;
export const POOL_CTRL_TIER = 12;
export const POOL_CTRL_IS_STEREO = 13;
export const POOL_CTRL_CHUNK_FRAMES = 14;
export const POOL_CTRL_SHARD_OUT_STRIDE = 15;
export const POOL_CTRL_AFARS_MAX_ITERS = 16;
export const POOL_CTRL_AFARS_NUM_CONTROLS = 17;
export const POOL_CTRL_AFARS_NUM_TARGETS = 18;
export const POOL_CTRL_WORDS = 32;

export const POOL_CMD_IDLE = 0;
export const POOL_CMD_RUN_EVAL_TASKS = 1;
export const POOL_CMD_SHUTDOWN = 2;
export const POOL_CMD_RUN_BOOSTER_SHARDS = 3;
export const POOL_CMD_RUN_AFARS_SHARDS = 4;

const SCRATCH_BUF = new ArrayBuffer(4);
const SCRATCH_VIEW = new DataView(SCRATCH_BUF);

function f32ToBits(v: number): number {
  SCRATCH_VIEW.setFloat32(0, v, true);
  return SCRATCH_VIEW.getUint32(0, true);
}

function bitsToF32(bits: number): number {
  SCRATCH_VIEW.setUint32(0, bits >>> 0, true);
  return SCRATCH_VIEW.getFloat32(0, true);
}

/**
 * Returns `true` when `SharedArrayBuffer` and `Atomics` are available inside a
 * `crossOriginIsolated === true` execution environment (supporting multi-worker `Atomics.wait`).
 */
export function isSharedTrainerMemorySupported(): boolean {
  if (
    typeof SharedArrayBuffer === "undefined" ||
    typeof Atomics === "undefined" ||
    typeof Atomics.wait !== "function"
  ) {
    return false;
  }
  if (
    typeof globalThis !== "undefined" &&
    "crossOriginIsolated" in globalThis &&
    (globalThis as { crossOriginIsolated?: boolean }).crossOriginIsolated !== true
  ) {
    return false;
  }
  try {
    const sab = new SharedArrayBuffer(64);
    const view = new Int32Array(sab);
    Atomics.store(view, 0, 1);
    return Atomics.load(view, 0) === 1;
  } catch {
    return false;
  }
}

/**
 * Encodes a lightweight `DNPR` progress frame into a `256 B` (`64`-word) little-endian packet.
 */
export function encodeSimpleProgress256b(snap: SimpleDnprSnapshot): Uint8Array<ArrayBuffer> {
  const out = new Uint8Array(DNPR_WIRE_BYTES);
  const view = new DataView(out.buffer);
  const perm = Math.max(0, Math.min(1000, Math.round(snap.progressPermille)));
  const flags =
    ((snap.statusCode & 0xff) |
      ((snap.phaseCode & 0xff) << 8) |
      ((snap.activeTierCode & 0x0f) << 16) |
      (perm << 20)) >>>
    0;
  view.setUint32(DNPR_WORD_SEQ * 4, (snap.seq & ~1) >>> 0, true);
  view.setUint32(DNPR_WORD_FLAGS * 4, flags, true);
  view.setUint32(
    DNPR_WORD_STEPS * 4,
    ((snap.step & 0xffff) | ((snap.totalSteps & 0xffff) << 16)) >>> 0,
    true,
  );
  view.setUint32(
    DNPR_WORD_STAGE_STEPS * 4,
    ((snap.stageStep & 0xffff) | ((snap.stageTotalSteps & 0xffff) << 16)) >>> 0,
    true,
  );
  view.setUint32(DNPR_WORD_BEST_LOSS * 4, f32ToBits(snap.bestLoss), true);
  view.setUint32(DNPR_WORD_DYN_ENV * 4, f32ToBits(Number.NaN), true);
  view.setUint32(DNPR_WORD_VIS_META * 4, 0, true);
  for (let i = 7; i <= 14; i += 1) {
    view.setUint32(i * 4, f32ToBits(Number.NaN), true);
  }
  view.setUint32(DNPR_WORD_MAGIC * 4, DNPR_MAGIC, true);
  return out;
}

/**
 * Decodes a `256 B` `DNPR` packet if `seq` is even and magic matches.
 */
export function decodeSimpleProgress256b(bytes: Uint8Array): SimpleDnprSnapshot | null {
  if (bytes.byteLength < DNPR_WIRE_BYTES) {
    return null;
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset, DNPR_WIRE_BYTES);
  const seq = view.getUint32(DNPR_WORD_SEQ * 4, true);
  const magic = view.getUint32(DNPR_WORD_MAGIC * 4, true);
  if ((seq & 1) !== 0 || magic !== DNPR_MAGIC) {
    return null;
  }
  const flags = view.getUint32(DNPR_WORD_FLAGS * 4, true);
  const steps = view.getUint32(DNPR_WORD_STEPS * 4, true);
  const stageSteps = view.getUint32(DNPR_WORD_STAGE_STEPS * 4, true);
  return {
    seq,
    statusCode: (flags & 0xff) as TrainerStatusCode,
    phaseCode: ((flags >>> 8) & 0xff) as TrainerPhaseCode,
    activeTierCode: (flags >>> 16) & 0x0f,
    progressPermille: Math.min(1000, (flags >>> 20) & 0x0fff),
    step: steps & 0xffff,
    totalSteps: (steps >>> 16) & 0xffff,
    stageStep: stageSteps & 0xffff,
    stageTotalSteps: (stageSteps >>> 16) & 0xffff,
    bestLoss: bitsToF32(view.getUint32(DNPR_WORD_BEST_LOSS * 4, true)),
  };
}

/**
 * Publishes a `256 B` `DNPR` packet into a shared `Int32Array` seqlock slot using `Atomics.store`.
 */
export function writeTrainerProgressSeqlock(
  sharedDnprWords: Int32Array,
  packetBytes: Uint8Array,
): void {
  if (sharedDnprWords.length < DNPR_WIRE_WORDS || packetBytes.byteLength < DNPR_WIRE_BYTES) {
    return;
  }
  const cur = Atomics.load(sharedDnprWords, DNPR_WORD_SEQ) >>> 0;
  const baseEven = cur & ~1;
  const oddSeq = (baseEven + 1) | 0;
  const evenSeq = (baseEven + 2) | 0;
  Atomics.store(sharedDnprWords, DNPR_WORD_SEQ, oddSeq);

  const view = new DataView(packetBytes.buffer, packetBytes.byteOffset, DNPR_WIRE_BYTES);
  for (let i = 1; i < DNPR_WIRE_WORDS; i += 1) {
    Atomics.store(sharedDnprWords, i, view.getInt32(i * 4, true));
  }
  Atomics.store(sharedDnprWords, DNPR_WORD_SEQ, evenSeq);
}

/**
 * Reads a consistent `256 B` `DNPR` snapshot from a shared `Int32Array` seqlock slot, returning
 * `null` if torn (`seq & 1`) or uninitialized.
 */
export function readTrainerProgressSeqlock(sharedDnprWords: Int32Array): Uint8Array | null {
  if (sharedDnprWords.length < DNPR_WIRE_WORDS) {
    return null;
  }
  const seq1 = Atomics.load(sharedDnprWords, DNPR_WORD_SEQ) >>> 0;
  if ((seq1 & 1) !== 0) {
    return null;
  }
  const out = new Uint8Array(DNPR_WIRE_BYTES);
  const view = new DataView(out.buffer);
  view.setUint32(0, seq1, true);
  for (let i = 1; i < DNPR_WIRE_WORDS; i += 1) {
    view.setInt32(i * 4, Atomics.load(sharedDnprWords, i), true);
  }
  const seq2 = Atomics.load(sharedDnprWords, DNPR_WORD_SEQ) >>> 0;
  if (seq2 !== seq1 || view.getUint32(DNPR_WORD_MAGIC * 4, true) !== DNPR_MAGIC) {
    return null;
  }
  return out;
}

export interface SharedArenaLayout {
  readonly totalBytes: number;
  readonly ctrlOffset: number;
  readonly dnprOffset: number;
  readonly resultsOffset: number;
  readonly dryLOffset: number;
  readonly dryROffset: number;
  readonly wetLOffset: number;
  readonly wetROffset: number;
  readonly dbinLengthsOffset: number;
  readonly dbinPayloadsOffset: number;
  readonly shardAudioOffsetsOffset: number;
  readonly shardAudioLengthsOffset: number;
  readonly afarsTargetIdsOffset: number;
  readonly shardStemMetaOffset: number;
  readonly shardUNormOffset: number;
  readonly shardSwitchOptsOffset: number;
  readonly shardOutOffset: number;
  readonly shardGrasOutOffset: number;
}

export interface SharedArenaViews {
  readonly buffer: SharedArrayBuffer | ArrayBuffer;
  readonly layout: SharedArenaLayout;
  readonly ctrl: Int32Array;
  readonly dnpr: Int32Array;
  readonly results: Float64Array;
  readonly dryL: Float32Array;
  readonly dryR: Float32Array;
  readonly wetL: Float32Array;
  readonly wetR: Float32Array;
  readonly dbinLengths: Uint32Array;
  readonly dbinPayloads: Uint8Array;
  readonly shardAudioOffsets: Uint32Array;
  readonly shardAudioLengths: Uint32Array;
  readonly afarsTargetIds: Uint16Array;
  readonly shardStemMeta: Uint32Array;
  readonly shardUNorm: Float32Array;
  readonly shardSwitchOpts: Uint8Array;
  readonly shardOut: Float64Array;
  readonly shardGrasOut: Uint8Array;
}

function align64(n: number): number {
  return (n + 63) & ~63;
}

/**
 * Computes `64 B`-aligned offsets for the external JS `SharedArrayBuffer` arena shared between
 * the Coordinator Worker and `N` Compute Workers.
 */
export function computeSharedArenaLayout(
  numFrames: number,
  maxTasks: number,
  maxDbinStrideBytes: number,
): SharedArenaLayout {
  const safeFrames = Math.max(1, numFrames);
  const safeTasks = Math.max(1, maxTasks);
  const safeStride = align64(Math.max(64, maxDbinStrideBytes));

  const ctrlOffset = 0;
  const dnprOffset = align64(ctrlOffset + POOL_CTRL_WORDS * 4);
  const resultsOffset = align64(dnprOffset + DNPR_WIRE_BYTES);
  const dryLOffset = align64(resultsOffset + safeTasks * 8);
  const dryROffset = align64(dryLOffset + safeFrames * 4);
  const wetLOffset = align64(dryROffset + safeFrames * 4);
  const wetROffset = align64(wetLOffset + safeFrames * 4);
  const dbinLengthsOffset = align64(wetROffset + safeFrames * 4);
  const dbinPayloadsOffset = align64(dbinLengthsOffset + safeTasks * 4);
  const shardAudioOffsetsOffset = align64(dbinPayloadsOffset + safeTasks * safeStride);
  const shardAudioLengthsOffset = align64(shardAudioOffsetsOffset + safeTasks * 4);
  const afarsTargetIdsOffset = align64(shardAudioLengthsOffset + safeTasks * 4);
  const shardStemMetaOffset = align64(afarsTargetIdsOffset + AFARS_MAX_TARGETS * 2);
  const shardUNormOffset = align64(shardStemMetaOffset + safeTasks * 4);
  const shardSwitchOptsOffset = align64(shardUNormOffset + safeTasks * AFARS_MAX_CONTROLS * 4);
  const shardOutOffset = align64(shardSwitchOptsOffset + safeTasks * AFARS_MAX_CONTROLS);
  const shardGrasOutOffset = align64(shardOutOffset + safeTasks * MAX_SHARD_OUT_F64 * 8);
  const totalBytes = align64(shardGrasOutOffset + safeTasks * AFARS_GRAS_WIRE_BYTES);

  return {
    totalBytes,
    ctrlOffset,
    dnprOffset,
    resultsOffset,
    dryLOffset,
    dryROffset,
    wetLOffset,
    wetROffset,
    dbinLengthsOffset,
    dbinPayloadsOffset,
    shardAudioOffsetsOffset,
    shardAudioLengthsOffset,
    afarsTargetIdsOffset,
    shardStemMetaOffset,
    shardUNormOffset,
    shardSwitchOptsOffset,
    shardOutOffset,
    shardGrasOutOffset,
  };
}

/**
 * Allocates or binds typed views over a `SharedArrayBuffer` (or `ArrayBuffer` fallback).
 */
export function createSharedArenaViews(
  numFrames: number,
  maxTasks: number,
  maxDbinStrideBytes: number,
  existingBuffer?: SharedArrayBuffer | ArrayBuffer,
): SharedArenaViews {
  const layout = computeSharedArenaLayout(numFrames, maxTasks, maxDbinStrideBytes);
  const buffer =
    existingBuffer ??
    (isSharedTrainerMemorySupported()
      ? new SharedArrayBuffer(layout.totalBytes)
      : new ArrayBuffer(layout.totalBytes));
  const safeFrames = Math.max(1, numFrames);
  const safeTasks = Math.max(1, maxTasks);
  const safeStride = align64(Math.max(64, maxDbinStrideBytes));

  return {
    buffer,
    layout,
    ctrl: new Int32Array(buffer, layout.ctrlOffset, POOL_CTRL_WORDS),
    dnpr: new Int32Array(buffer, layout.dnprOffset, DNPR_WIRE_WORDS),
    results: new Float64Array(buffer, layout.resultsOffset, safeTasks),
    dryL: new Float32Array(buffer, layout.dryLOffset, safeFrames),
    dryR: new Float32Array(buffer, layout.dryROffset, safeFrames),
    wetL: new Float32Array(buffer, layout.wetLOffset, safeFrames),
    wetR: new Float32Array(buffer, layout.wetROffset, safeFrames),
    dbinLengths: new Uint32Array(buffer, layout.dbinLengthsOffset, safeTasks),
    dbinPayloads: new Uint8Array(buffer, layout.dbinPayloadsOffset, safeTasks * safeStride),
    shardAudioOffsets: new Uint32Array(buffer, layout.shardAudioOffsetsOffset, safeTasks),
    shardAudioLengths: new Uint32Array(buffer, layout.shardAudioLengthsOffset, safeTasks),
    afarsTargetIds: new Uint16Array(buffer, layout.afarsTargetIdsOffset, AFARS_MAX_TARGETS),
    shardStemMeta: new Uint32Array(buffer, layout.shardStemMetaOffset, safeTasks),
    shardUNorm: new Float32Array(buffer, layout.shardUNormOffset, safeTasks * AFARS_MAX_CONTROLS),
    shardSwitchOpts: new Uint8Array(
      buffer,
      layout.shardSwitchOptsOffset,
      safeTasks * AFARS_MAX_CONTROLS,
    ),
    shardOut: new Float64Array(buffer, layout.shardOutOffset, safeTasks * MAX_SHARD_OUT_F64),
    shardGrasOut: new Uint8Array(
      buffer,
      layout.shardGrasOutOffset,
      safeTasks * AFARS_GRAS_WIRE_BYTES,
    ),
  };
}
