/**
 * Dedicated Compute Worker (`WorkerGlobalScope`) for the `Atomics.wait` zero-copy shared-memory
 * trainer pool (`ref[sdk.ts.web-audio.realtime-bridge]`).
 *
 * Each Compute Worker owns an isolated private `<= 512 MiB` (`8,192`-page) `WebAssembly.Memory`
 * running `dnam_capture_worker.wasm` (`SIMD128`), claiming tasks from the external JS
 * `SharedArrayBuffer` arena via `Atomics.add` and synchronizing via `Atomics.wait` / `Atomics.notify`.
 * Zero `node:*` imports.
 *
 * @module
 */

import { instantiateWorkerTrainerWasm, type WorkerTrainerWasm } from "./cpu-fallback.js";
import {
  AFARS_GRAS_WIRE_BYTES,
  AFARS_MAX_CONTROLS,
  AFARS_MAX_TARGETS,
  encodeAfarsShardFlags,
} from "./sharded-solver.js";
import {
  createSharedArenaViews,
  POOL_CMD_RUN_AFARS_SHARDS,
  POOL_CMD_RUN_BOOSTER_SHARDS,
  POOL_CMD_RUN_EVAL_TASKS,
  POOL_CMD_SHUTDOWN,
  POOL_CTRL_ABORT_FLAG,
  POOL_CTRL_AFARS_MAX_ITERS,
  POOL_CTRL_AFARS_NUM_CONTROLS,
  POOL_CTRL_AFARS_NUM_TARGETS,
  POOL_CTRL_CHUNK_FRAMES,
  POOL_CTRL_COMMAND,
  POOL_CTRL_COMPLETED_TASKS,
  POOL_CTRL_DBIN_STRIDE_BYTES,
  POOL_CTRL_DONE_NOTIFY,
  POOL_CTRL_FAILED_TASKS,
  POOL_CTRL_IS_STEREO,
  POOL_CTRL_NUM_FRAMES,
  POOL_CTRL_NUM_TASKS,
  POOL_CTRL_SAMPLE_RATE_HZ,
  POOL_CTRL_SHARD_OUT_STRIDE,
  POOL_CTRL_TASK_CURSOR,
  POOL_CTRL_TIER,
  POOL_CTRL_WAKE_EPOCH,
  POOL_CTRL_WORKERS_READY,
  type SharedArenaViews,
} from "./shared-progress.js";

export interface ComputeWorkerInitMessage {
  readonly type: "init";
  readonly workerIndex: number;
  readonly wasmUrl?: string | undefined;
  readonly wasmBytes?: Uint8Array | undefined;
  readonly sharedBuffer?: SharedArrayBuffer | undefined;
  readonly numFrames?: number | undefined;
  readonly maxTasks?: number | undefined;
  readonly dbinStrideBytes?: number | undefined;
}

export interface ComputeWorkerEvalBatchMessage {
  readonly type: "eval-batch";
  readonly jobId: number;
  readonly sampleRateHz: number;
  readonly dryL: Float32Array;
  readonly dryR: Float32Array;
  readonly wetL: Float32Array;
  readonly wetR: Float32Array;
  readonly dbinList: readonly Uint8Array[];
}

export interface ComputeWorkerEvalBoosterShardsMessage {
  readonly type: "eval-booster-shards";
  readonly jobId: number;
  readonly dbinBytes: Uint8Array;
  readonly tier: 0 | 1 | 2 | 3;
  readonly isStereo: boolean;
  readonly chunkFrames: number;
  readonly sampleRateHz: number;
  readonly items: readonly {
    readonly dryL: Float32Array;
    readonly dryR: Float32Array;
    readonly wetL: Float32Array;
    readonly wetR: Float32Array;
  }[];
}

export interface ComputeWorkerEvalAfarsShardsMessage {
  readonly type: "eval-afars-shards";
  readonly jobId: number;
  readonly dbinBytes: Uint8Array;
  readonly tier: 0 | 1 | 2 | 3;
  readonly isStereo: boolean;
  readonly sampleRateHz: number;
  readonly numControls: number;
  readonly maxIters: number;
  readonly targetIds?: Uint16Array | undefined;
  readonly items: readonly {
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
  }[];
}

export type ComputeWorkerInboundMessage =
  | ComputeWorkerInitMessage
  | ComputeWorkerEvalBatchMessage
  | ComputeWorkerEvalBoosterShardsMessage
  | ComputeWorkerEvalAfarsShardsMessage;

export interface WorkerPortLike {
  onmessage: ((event: { readonly data: unknown }) => void) | null;
  postMessage(message: unknown, transfer?: Transferable[]): void;
}

/**
 * Executes all currently queued `POOL_CMD_RUN_EVAL_TASKS` items from `views` inside `wasm`'s
 * isolated `WebAssembly.Memory` until the atomic task cursor reaches `numTasks`.
 */
export function drainSharedEvalTasks(wasm: WorkerTrainerWasm, views: SharedArenaViews): number {
  const numTasks = Atomics.load(views.ctrl, POOL_CTRL_NUM_TASKS);
  const numFrames = Atomics.load(views.ctrl, POOL_CTRL_NUM_FRAMES);
  const sampleRateHz = Atomics.load(views.ctrl, POOL_CTRL_SAMPLE_RATE_HZ);
  const strideBytes = Atomics.load(views.ctrl, POOL_CTRL_DBIN_STRIDE_BYTES);
  if (numTasks <= 0 || numFrames <= 0 || strideBytes <= 0) {
    return 0;
  }

  const dryL = views.dryL.slice(0, numFrames);
  const dryR = views.dryR.slice(0, numFrames);
  const wetL = views.wetL.slice(0, numFrames);
  const wetR = views.wetR.slice(0, numFrames);
  let executed = 0;

  while (true) {
    if (Atomics.load(views.ctrl, POOL_CTRL_ABORT_FLAG) !== 0) {
      break;
    }
    const taskIdx = Atomics.add(views.ctrl, POOL_CTRL_TASK_CURSOR, 1);
    if (taskIdx >= numTasks) {
      break;
    }
    try {
      const len = views.dbinLengths[taskIdx] ?? 0;
      const offset = taskIdx * strideBytes;
      const dbinCopy = views.dbinPayloads.slice(offset, offset + len);
      const loss = wasm.evalDnamBinLoss(dbinCopy, dryL, dryR, wetL, wetR, sampleRateHz);
      views.results[taskIdx] = loss;
      executed += 1;
    } catch {
      views.results[taskIdx] = Number.NaN;
      Atomics.add(views.ctrl, POOL_CTRL_FAILED_TASKS, 1);
    } finally {
      const doneCount = Atomics.add(views.ctrl, POOL_CTRL_COMPLETED_TASKS, 1) + 1;
      if (doneCount >= numTasks) {
        Atomics.add(views.ctrl, POOL_CTRL_DONE_NOTIFY, 1);
        Atomics.notify(views.ctrl, POOL_CTRL_DONE_NOTIFY);
      }
    }
  }
  return executed;
}

/**
 * Executes all currently queued `POOL_CMD_RUN_BOOSTER_SHARDS` items from `views` inside `wasm`'s
 * isolated `WebAssembly.Memory`, writing `[loss, grads...]` into each task's canonical slot
 * `views.shardOut[taskIdx * outStride ..]` so the Coordinator reduces in exact index order.
 */
export function drainSharedBoosterShards(wasm: WorkerTrainerWasm, views: SharedArenaViews): number {
  const numTasks = Atomics.load(views.ctrl, POOL_CTRL_NUM_TASKS);
  const sampleRateHz = Atomics.load(views.ctrl, POOL_CTRL_SAMPLE_RATE_HZ);
  const tier = Atomics.load(views.ctrl, POOL_CTRL_TIER) as 0 | 1 | 2 | 3;
  const isStereo = Atomics.load(views.ctrl, POOL_CTRL_IS_STEREO) !== 0;
  const chunkFrames = Atomics.load(views.ctrl, POOL_CTRL_CHUNK_FRAMES);
  const outStride = Atomics.load(views.ctrl, POOL_CTRL_SHARD_OUT_STRIDE);
  const dbinLen = views.dbinLengths[0] ?? 0;
  if (numTasks <= 0 || dbinLen <= 0 || outStride <= 1) {
    return 0;
  }

  const dbinCopy = views.dbinPayloads.slice(0, dbinLen);
  let executed = 0;

  while (true) {
    if (Atomics.load(views.ctrl, POOL_CTRL_ABORT_FLAG) !== 0) {
      break;
    }
    const taskIdx = Atomics.add(views.ctrl, POOL_CTRL_TASK_CURSOR, 1);
    if (taskIdx >= numTasks) {
      break;
    }
    const outBase = taskIdx * outStride;
    try {
      const audioOff = views.shardAudioOffsets[taskIdx] ?? 0;
      const audioLen = views.shardAudioLengths[taskIdx] ?? 0;
      const dryL = views.dryL.slice(audioOff, audioOff + audioLen);
      const dryR = views.dryR.slice(audioOff, audioOff + audioLen);
      const wetL = views.wetL.slice(audioOff, audioOff + audioLen);
      const wetR = views.wetR.slice(audioOff, audioOff + audioLen);
      const res = wasm.evalBoosterShard({
        dbinBytes: dbinCopy,
        tier,
        isStereo,
        chunkFrames,
        sampleRateHz,
        dryL,
        dryR,
        wetL,
        wetR,
      });
      views.results[taskIdx] = res.loss;
      views.shardOut[outBase] = res.loss;
      views.shardOut.set(res.grads, outBase + 1);
      executed += 1;
    } catch {
      views.results[taskIdx] = Number.NaN;
      views.shardOut[outBase] = Number.NaN;
      Atomics.add(views.ctrl, POOL_CTRL_FAILED_TASKS, 1);
    } finally {
      const doneCount = Atomics.add(views.ctrl, POOL_CTRL_COMPLETED_TASKS, 1) + 1;
      if (doneCount >= numTasks) {
        Atomics.add(views.ctrl, POOL_CTRL_DONE_NOTIFY, 1);
        Atomics.notify(views.ctrl, POOL_CTRL_DONE_NOTIFY);
      }
    }
  }
  return executed;
}

/**
 * Executes all currently queued `POOL_CMD_RUN_AFARS_SHARDS` per-setting `P = 0` homotopy items
 * from `views` inside `wasm`'s isolated `WebAssembly.Memory`, writing each validated `7,104 B`
 * `AfarsGrasCapsuleWire` into its canonical slot `views.shardGrasOut[taskIdx * 7104 ..]`.
 */
export function drainSharedAfarsShards(wasm: WorkerTrainerWasm, views: SharedArenaViews): number {
  const numTasks = Atomics.load(views.ctrl, POOL_CTRL_NUM_TASKS);
  const sampleRateHz = Atomics.load(views.ctrl, POOL_CTRL_SAMPLE_RATE_HZ);
  const tier = Atomics.load(views.ctrl, POOL_CTRL_TIER) as 0 | 1 | 2 | 3;
  const isStereo = Atomics.load(views.ctrl, POOL_CTRL_IS_STEREO) !== 0;
  const maxIters = Math.max(1, Atomics.load(views.ctrl, POOL_CTRL_AFARS_MAX_ITERS));
  const numControls = Math.max(
    0,
    Math.min(AFARS_MAX_CONTROLS, Atomics.load(views.ctrl, POOL_CTRL_AFARS_NUM_CONTROLS)),
  );
  const numTargets = Math.max(
    0,
    Math.min(AFARS_MAX_TARGETS, Atomics.load(views.ctrl, POOL_CTRL_AFARS_NUM_TARGETS)),
  );
  const dbinLen = views.dbinLengths[0] ?? 0;
  if (numTasks <= 0 || dbinLen <= 0) {
    return 0;
  }

  const dbinCopy = views.dbinPayloads.slice(0, dbinLen);
  const targetIds = views.afarsTargetIds.slice(0, numTargets);
  let executed = 0;

  while (true) {
    if (Atomics.load(views.ctrl, POOL_CTRL_ABORT_FLAG) !== 0) {
      break;
    }
    const taskIdx = Atomics.add(views.ctrl, POOL_CTRL_TASK_CURSOR, 1);
    if (taskIdx >= numTasks) {
      break;
    }
    const grasBase = taskIdx * AFARS_GRAS_WIRE_BYTES;
    try {
      const audioOff = views.shardAudioOffsets[taskIdx] ?? 0;
      const audioLen = views.shardAudioLengths[taskIdx] ?? 0;
      const dryL = views.dryL.slice(audioOff, audioOff + audioLen);
      const dryR = views.dryR.slice(audioOff, audioOff + audioLen);
      const wetL = views.wetL.slice(audioOff, audioOff + audioLen);
      const wetR = views.wetR.slice(audioOff, audioOff + audioLen);
      const metaWord = views.shardStemMeta[taskIdx] ?? 0;
      const stemIndex = metaWord & 0xffff;
      const shardFlags = (metaWord >>> 16) & 0xffff;
      const ctrlBase = taskIdx * AFARS_MAX_CONTROLS;
      const uNorm = views.shardUNorm.slice(ctrlBase, ctrlBase + AFARS_MAX_CONTROLS);
      const switchOpts = views.shardSwitchOpts.slice(ctrlBase, ctrlBase + AFARS_MAX_CONTROLS);
      const res = wasm.evalAfarsSettingShard({
        dbinBytes: dbinCopy,
        tier,
        isStereo,
        sampleRateHz,
        stemIndex,
        shardFlags,
        numControls,
        maxIters,
        uNorm,
        switchOpts,
        targetIds,
        dryL,
        dryR,
        wetL,
        wetR,
      });
      views.results[taskIdx] = res.loss;
      views.shardGrasOut.set(res.grasBytes.subarray(0, AFARS_GRAS_WIRE_BYTES), grasBase);
      executed += 1;
    } catch {
      views.results[taskIdx] = Number.NaN;
      views.shardGrasOut.fill(0, grasBase, grasBase + AFARS_GRAS_WIRE_BYTES);
      Atomics.add(views.ctrl, POOL_CTRL_FAILED_TASKS, 1);
    } finally {
      const doneCount = Atomics.add(views.ctrl, POOL_CTRL_COMPLETED_TASKS, 1) + 1;
      if (doneCount >= numTasks) {
        Atomics.add(views.ctrl, POOL_CTRL_DONE_NOTIFY, 1);
        Atomics.notify(views.ctrl, POOL_CTRL_DONE_NOTIFY);
      }
    }
  }
  return executed;
}

/**
 * Blocking `Atomics.wait` worker loop run exclusively inside a dedicated Compute Worker
 * (`WorkerGlobalScope`) with zero `postMessage` per-task overhead.
 */
export function runComputeWorkerAtomicsLoop(
  wasm: WorkerTrainerWasm,
  views: SharedArenaViews,
): void {
  Atomics.add(views.ctrl, POOL_CTRL_WORKERS_READY, 1);
  Atomics.notify(views.ctrl, POOL_CTRL_WORKERS_READY);

  let observedEpoch = Atomics.load(views.ctrl, POOL_CTRL_WAKE_EPOCH);
  while (true) {
    const cmd = Atomics.load(views.ctrl, POOL_CTRL_COMMAND);
    if (cmd === POOL_CMD_SHUTDOWN) {
      break;
    }
    if (cmd === POOL_CMD_RUN_EVAL_TASKS) {
      drainSharedEvalTasks(wasm, views);
    } else if (cmd === POOL_CMD_RUN_BOOSTER_SHARDS) {
      drainSharedBoosterShards(wasm, views);
    } else if (cmd === POOL_CMD_RUN_AFARS_SHARDS) {
      drainSharedAfarsShards(wasm, views);
    }
    const waitStatus = Atomics.wait(views.ctrl, POOL_CTRL_WAKE_EPOCH, observedEpoch);
    if (waitStatus === "ok" || waitStatus === "not-equal") {
      observedEpoch = Atomics.load(views.ctrl, POOL_CTRL_WAKE_EPOCH);
    }
  }
}

async function handleComputeInit(
  msg: ComputeWorkerInitMessage,
  scope: WorkerPortLike,
): Promise<WorkerTrainerWasm> {
  const wasm = await instantiateWorkerTrainerWasm({
    ...(msg.wasmUrl !== undefined ? { url: msg.wasmUrl } : {}),
    ...(msg.wasmBytes !== undefined ? { bytes: msg.wasmBytes } : {}),
  });
  scope.postMessage({
    type: "ready",
    workerIndex: msg.workerIndex,
    abiVersion: wasm.abiVersion(),
  });
  if (
    msg.sharedBuffer !== undefined &&
    msg.numFrames !== undefined &&
    msg.maxTasks !== undefined &&
    msg.dbinStrideBytes !== undefined
  ) {
    const views = createSharedArenaViews(
      msg.numFrames,
      msg.maxTasks,
      msg.dbinStrideBytes,
      msg.sharedBuffer,
    );
    runComputeWorkerAtomicsLoop(wasm, views);
  }
  return wasm;
}

function handleComputeEvalBatch(
  wasm: WorkerTrainerWasm,
  msg: ComputeWorkerEvalBatchMessage,
  scope: WorkerPortLike,
): void {
  const losses = new Float64Array(msg.dbinList.length);
  for (let i = 0; i < msg.dbinList.length; i += 1) {
    const dbin = msg.dbinList[i];
    losses[i] = dbin
      ? wasm.evalDnamBinLoss(dbin, msg.dryL, msg.dryR, msg.wetL, msg.wetR, msg.sampleRateHz)
      : Number.NaN;
  }
  scope.postMessage({ type: "eval-batch-done", jobId: msg.jobId, losses }, [losses.buffer]);
}

function handleComputeEvalBoosterShards(
  wasm: WorkerTrainerWasm,
  msg: ComputeWorkerEvalBoosterShardsMessage,
  scope: WorkerPortLike,
): void {
  const results: { readonly loss: number; readonly grads: Float64Array }[] = [];
  for (let i = 0; i < msg.items.length; i += 1) {
    const item = msg.items[i];
    if (!item) {
      continue;
    }
    results.push(
      wasm.evalBoosterShard({
        dbinBytes: msg.dbinBytes,
        tier: msg.tier,
        isStereo: msg.isStereo,
        chunkFrames: msg.chunkFrames,
        sampleRateHz: msg.sampleRateHz,
        dryL: item.dryL,
        dryR: item.dryR,
        wetL: item.wetL,
        wetR: item.wetR,
      }),
    );
  }
  scope.postMessage({ type: "eval-booster-shards-done", jobId: msg.jobId, results });
}

function handleComputeEvalAfarsShards(
  wasm: WorkerTrainerWasm,
  msg: ComputeWorkerEvalAfarsShardsMessage,
  scope: WorkerPortLike,
): void {
  const targetIds = msg.targetIds ?? new Uint16Array(0);
  const results: { readonly loss: number; readonly grasBytes: Uint8Array }[] = [];
  for (let i = 0; i < msg.items.length; i += 1) {
    const item = msg.items[i];
    if (!item) {
      continue;
    }
    results.push(
      wasm.evalAfarsSettingShard({
        dbinBytes: msg.dbinBytes,
        tier: msg.tier,
        isStereo: msg.isStereo,
        sampleRateHz: msg.sampleRateHz,
        stemIndex: item.stemIndex,
        shardFlags: encodeAfarsShardFlags(item),
        numControls: msg.numControls,
        maxIters: msg.maxIters,
        uNorm: item.uNorm,
        switchOpts: item.switchOpts ?? new Uint8Array(0),
        targetIds,
        dryL: item.dryL,
        dryR: item.dryR,
        wetL: item.wetL,
        wetR: item.wetR,
      }),
    );
  }
  scope.postMessage({ type: "eval-afars-shards-done", jobId: msg.jobId, results });
}

function isComputeWasmPoisonedAfterError(
  wasmInstance: WorkerTrainerWasm | undefined,
  err: unknown,
): boolean {
  if (err instanceof WebAssembly.RuntimeError || wasmInstance?.isPoisoned === true) {
    return true;
  }
  if (!wasmInstance) {
    return false;
  }
  try {
    wasmInstance.resetBusy();
    return wasmInstance.isPoisoned;
  } catch {
    return true;
  }
}

function dispatchComputeJobMessage(
  wasm: WorkerTrainerWasm | undefined,
  msg:
    | ComputeWorkerEvalBatchMessage
    | ComputeWorkerEvalBoosterShardsMessage
    | ComputeWorkerEvalAfarsShardsMessage,
  scope: WorkerPortLike,
): void {
  if (!wasm) {
    throw new Error(`ComputeWorker received ${msg.type} before init`);
  }
  if (msg.type === "eval-batch") {
    handleComputeEvalBatch(wasm, msg, scope);
  } else if (msg.type === "eval-booster-shards") {
    handleComputeEvalBoosterShards(wasm, msg, scope);
  } else {
    handleComputeEvalAfarsShards(wasm, msg, scope);
  }
}

export function attachComputeWorkerHost(
  scope: WorkerPortLike,
  initialWasm?: WorkerTrainerWasm,
): void {
  let wasmInstance: WorkerTrainerWasm | undefined = initialWasm;

  scope.onmessage = async (event: { readonly data: unknown }) => {
    const msg = event.data as ComputeWorkerInboundMessage;
    try {
      if (msg.type === "init") {
        wasmInstance = await handleComputeInit(msg, scope);
        return;
      }
      dispatchComputeJobMessage(wasmInstance, msg, scope);
    } catch (err) {
      const poisoned = isComputeWasmPoisonedAfterError(wasmInstance, err);
      if (poisoned) {
        wasmInstance = undefined;
      }
      scope.postMessage({
        type: "error",
        jobId: "jobId" in msg ? msg.jobId : undefined,
        poisoned,
        message: err instanceof Error ? err.message : String(err),
      });
    }
  };
}

const workerScopeCandidate = globalThis as unknown as Partial<WorkerPortLike> & {
  importScripts?: unknown;
  DedicatedWorkerGlobalScope?: unknown;
};

if (
  typeof self !== "undefined" &&
  typeof (self as unknown as { postMessage?: unknown }).postMessage === "function" &&
  typeof workerScopeCandidate.DedicatedWorkerGlobalScope === "function" &&
  self instanceof (workerScopeCandidate.DedicatedWorkerGlobalScope as { new (): unknown })
) {
  attachComputeWorkerHost(self as unknown as WorkerPortLike);
}
