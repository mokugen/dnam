/**
 * Dedicated Coordinator Worker (`WorkerGlobalScope`) orchestrating `navigator.gpu` compute
 * + host WASM `f64` `VarPro` solves, `SharedArrayBuffer` + `Atomics.wait`/`Atomics.notify`
 * compute worker dispatch, and graceful `!crossOriginIsolated` single-worker execution
 * (`ref[sdk.ts.web-audio.realtime-bridge]`). Zero `node:*` imports.
 *
 * @module
 */

import type { WorkerPortLike } from "./compute-worker.js";
import {
  instantiateWorkerTrainerWasm,
  type StageAResult,
  type WorkerBatchSolveOutput,
  type WorkerBatchSolveSpecInput,
  type WorkerTrainerWasm,
} from "./cpu-fallback.js";
import {
  BOOSTER_SHARD_CHUNK_FRAMES,
  type BoosterShardStepResult,
  type BoosterShardStepSpec,
  boosterGradLengthForTier,
  GRA_ADJ_DIM,
  GRA_MAX_XI,
  type GraShardEvalResult,
  type GraShardEvalSpec,
  MAX_SHARD_OUT_F64,
  reduceMeanLossCanonical,
  reduceShardVectorsCanonical,
  sha256HexAsync,
} from "./sharded-solver.js";
import {
  createSharedArenaViews,
  POOL_CMD_IDLE,
  POOL_CMD_RUN_BOOSTER_SHARDS,
  POOL_CMD_RUN_EVAL_TASKS,
  POOL_CMD_RUN_GRA_SHARDS,
  POOL_CTRL_ABORT_FLAG,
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
  type SharedArenaViews,
  writeTrainerProgressSeqlock,
} from "./shared-progress.js";
import {
  probeAndInitWebGpuTrainer,
  type WebGpuProbeResult,
  type WebGpuTrainerDriver,
} from "./webgpu-driver.js";

export interface CoordinatorInitMessage {
  readonly type: "init";
  readonly wasmUrl?: string | undefined;
  readonly wasmBytes?: Uint8Array | undefined;
  readonly wgslBaseUrl?: string | undefined;
  readonly sharedBuffer?: SharedArrayBuffer | undefined;
  readonly numFrames?: number | undefined;
  readonly maxTasks?: number | undefined;
  readonly dbinStrideBytes?: number | undefined;
  readonly preferWebGpu?: boolean | undefined;
}

export interface CoordinatorRunStageAMessage {
  readonly type: "run-stage-a";
  readonly jobId: number;
  readonly sampleRateHz: number;
  readonly dryL: Float32Array;
  readonly dryR: Float32Array;
  readonly wetL: Float32Array;
  readonly wetR: Float32Array;
}

export interface CoordinatorSolveBatchMessage {
  readonly type: "solve-batch";
  readonly jobId: number;
  readonly spec: WorkerBatchSolveSpecInput;
  readonly audio: Float32Array;
}

export interface CoordinatorEvalTasksMessage {
  readonly type: "eval-tasks";
  readonly jobId: number;
  readonly sampleRateHz: number;
  readonly dryL: Float32Array;
  readonly dryR: Float32Array;
  readonly wetL: Float32Array;
  readonly wetR: Float32Array;
  readonly dbinList: readonly Uint8Array[];
}

export interface CoordinatorRunBoosterShardStepMessage {
  readonly type: "run-booster-shard-step";
  readonly jobId: number;
  readonly spec: BoosterShardStepSpec;
}

export interface CoordinatorEvalGraShardsMessage {
  readonly type: "eval-gra-shards";
  readonly jobId: number;
  readonly spec: GraShardEvalSpec;
}

export interface CoordinatorAbortMessage {
  readonly type: "abort";
}

export type CoordinatorInboundMessage =
  | CoordinatorInitMessage
  | CoordinatorRunStageAMessage
  | CoordinatorSolveBatchMessage
  | CoordinatorEvalTasksMessage
  | CoordinatorRunBoosterShardStepMessage
  | CoordinatorEvalGraShardsMessage
  | CoordinatorAbortMessage;

export interface CoordinatorState {
  wasm: WorkerTrainerWasm | undefined;
  webgpu: WebGpuTrainerDriver | null;
  probe: WebGpuProbeResult | undefined;
  sharedViews: SharedArenaViews | undefined;
}

export function publishDnprProgress(
  wasm: WorkerTrainerWasm,
  sharedViews: SharedArenaViews | undefined,
  scope?: WorkerPortLike,
): Uint8Array<ArrayBuffer> {
  const bytes = wasm.readProgress256b();
  if (sharedViews) {
    writeTrainerProgressSeqlock(sharedViews.dnpr, bytes);
  }
  scope?.postMessage({ type: "progress", dnprBytes: bytes });
  return bytes;
}

/**
 * Dispatches candidate `.dnam-bin` evaluations either via the `SharedArrayBuffer` `Atomics`
 * worker pool (with deterministic `0..numTasks` result ordering) or single-worker sequential loop,
 * guaranteeing `0-ULP` bit-exact equivalence between both paths.
 */
export function executeEvalTasksInCoordinator(
  state: CoordinatorState,
  msg: CoordinatorEvalTasksMessage,
): Float64Array {
  if (!state.wasm) {
    throw new Error("CoordinatorWorker not initialized");
  }
  const numTasks = msg.dbinList.length;
  const out = new Float64Array(numTasks);
  if (numTasks === 0) {
    return out;
  }

  const numFrames = Math.min(msg.dryL.length, msg.dryR.length, msg.wetL.length, msg.wetR.length);
  const views = state.sharedViews;
  const strideBytes = views
    ? Math.floor(views.dbinPayloads.byteLength / Math.max(1, views.dbinLengths.length))
    : 0;
  const fitsSharedArena =
    views !== undefined &&
    typeof SharedArrayBuffer !== "undefined" &&
    views.buffer instanceof SharedArrayBuffer &&
    numTasks <= views.dbinLengths.length &&
    numFrames <= views.dryL.length &&
    msg.dbinList.every((b) => b.byteLength <= strideBytes);

  if (fitsSharedArena && views) {
    views.dryL.set(msg.dryL.subarray(0, numFrames), 0);
    views.dryR.set(msg.dryR.subarray(0, numFrames), 0);
    views.wetL.set(msg.wetL.subarray(0, numFrames), 0);
    views.wetR.set(msg.wetR.subarray(0, numFrames), 0);
    for (let t = 0; t < numTasks; t += 1) {
      const bin = msg.dbinList[t];
      const len = bin?.byteLength ?? 0;
      views.dbinLengths[t] = len;
      if (bin && len > 0) {
        views.dbinPayloads.set(bin, t * strideBytes);
      }
      views.results[t] = Number.NaN;
    }

    Atomics.store(views.ctrl, POOL_CTRL_ABORT_FLAG, 0);
    Atomics.store(views.ctrl, POOL_CTRL_SAMPLE_RATE_HZ, msg.sampleRateHz | 0);
    Atomics.store(views.ctrl, POOL_CTRL_NUM_FRAMES, numFrames | 0);
    Atomics.store(views.ctrl, POOL_CTRL_DBIN_STRIDE_BYTES, strideBytes | 0);
    Atomics.store(views.ctrl, POOL_CTRL_NUM_TASKS, numTasks | 0);
    Atomics.store(views.ctrl, POOL_CTRL_TASK_CURSOR, 0);
    Atomics.store(views.ctrl, POOL_CTRL_COMPLETED_TASKS, 0);
    Atomics.store(views.ctrl, POOL_CTRL_FAILED_TASKS, 0);
    const doneSeq = Atomics.load(views.ctrl, POOL_CTRL_DONE_NOTIFY);
    Atomics.store(views.ctrl, POOL_CTRL_COMMAND, POOL_CMD_RUN_EVAL_TASKS);
    Atomics.add(views.ctrl, POOL_CTRL_WAKE_EPOCH, 1);
    Atomics.notify(views.ctrl, POOL_CTRL_WAKE_EPOCH);

    while (Atomics.load(views.ctrl, POOL_CTRL_COMPLETED_TASKS) < numTasks) {
      if (Atomics.load(views.ctrl, POOL_CTRL_ABORT_FLAG) !== 0) {
        break;
      }
      Atomics.wait(views.ctrl, POOL_CTRL_DONE_NOTIFY, doneSeq, 25);
    }
    Atomics.store(views.ctrl, POOL_CTRL_COMMAND, POOL_CMD_IDLE);
    out.set(views.results.subarray(0, numTasks));
    return out;
  }

  for (let t = 0; t < numTasks; t += 1) {
    const bin = msg.dbinList[t];
    out[t] = bin
      ? state.wasm.evalDnamBinLoss(
          bin,
          msg.dryL.subarray(0, numFrames),
          msg.dryR.subarray(0, numFrames),
          msg.wetL.subarray(0, numFrames),
          msg.wetR.subarray(0, numFrames),
          msg.sampleRateHz,
        )
      : Number.NaN;
  }
  return out;
}

function packShardAudioIntoSharedArena(
  views: SharedArenaViews,
  items: readonly {
    readonly dryL: Float32Array;
    readonly dryR: Float32Array;
    readonly wetL: Float32Array;
    readonly wetR: Float32Array;
  }[],
): number {
  let cursor = 0;
  for (let t = 0; t < items.length; t += 1) {
    const item = items[t];
    const len = item
      ? Math.min(item.dryL.length, item.dryR.length, item.wetL.length, item.wetR.length)
      : 0;
    views.shardAudioOffsets[t] = cursor;
    views.shardAudioLengths[t] = len;
    if (item && len > 0) {
      views.dryL.set(item.dryL.subarray(0, len), cursor);
      views.dryR.set(item.dryR.subarray(0, len), cursor);
      views.wetL.set(item.wetL.subarray(0, len), cursor);
      views.wetR.set(item.wetR.subarray(0, len), cursor);
      cursor += len;
    }
  }
  return cursor;
}

function dispatchSharedShardCommand(
  views: SharedArenaViews,
  command: number,
  numTasks: number,
  totalFrames: number,
  strideBytes: number,
  sampleRateHz: number,
  tier: 0 | 1 | 2 | 3,
  isStereo: boolean,
  chunkFrames: number,
  outStride: number,
): void {
  Atomics.store(views.ctrl, POOL_CTRL_ABORT_FLAG, 0);
  Atomics.store(views.ctrl, POOL_CTRL_SAMPLE_RATE_HZ, sampleRateHz | 0);
  Atomics.store(views.ctrl, POOL_CTRL_NUM_FRAMES, totalFrames | 0);
  Atomics.store(views.ctrl, POOL_CTRL_DBIN_STRIDE_BYTES, strideBytes | 0);
  Atomics.store(views.ctrl, POOL_CTRL_TIER, tier | 0);
  Atomics.store(views.ctrl, POOL_CTRL_IS_STEREO, isStereo ? 1 : 0);
  Atomics.store(views.ctrl, POOL_CTRL_CHUNK_FRAMES, chunkFrames | 0);
  Atomics.store(views.ctrl, POOL_CTRL_SHARD_OUT_STRIDE, outStride | 0);
  Atomics.store(views.ctrl, POOL_CTRL_NUM_TASKS, numTasks | 0);
  Atomics.store(views.ctrl, POOL_CTRL_TASK_CURSOR, 0);
  Atomics.store(views.ctrl, POOL_CTRL_COMPLETED_TASKS, 0);
  Atomics.store(views.ctrl, POOL_CTRL_FAILED_TASKS, 0);
  const doneSeq = Atomics.load(views.ctrl, POOL_CTRL_DONE_NOTIFY);
  Atomics.store(views.ctrl, POOL_CTRL_COMMAND, command);
  Atomics.add(views.ctrl, POOL_CTRL_WAKE_EPOCH, 1);
  Atomics.notify(views.ctrl, POOL_CTRL_WAKE_EPOCH);

  while (Atomics.load(views.ctrl, POOL_CTRL_COMPLETED_TASKS) < numTasks) {
    if (Atomics.load(views.ctrl, POOL_CTRL_ABORT_FLAG) !== 0) {
      break;
    }
    Atomics.wait(views.ctrl, POOL_CTRL_DONE_NOTIFY, doneSeq, 25);
  }
  Atomics.store(views.ctrl, POOL_CTRL_COMMAND, POOL_CMD_IDLE);
  const failed = Atomics.load(views.ctrl, POOL_CTRL_FAILED_TASKS);
  if (failed > 0) {
    throw new Error(`Shard worker pool encountered ${failed} failed task(s)`);
  }
}

function canUseSharedShardArena(
  views: SharedArenaViews | undefined,
  numTasks: number,
  totalFrames: number,
  dbinByteLength: number,
  outStride: number,
): boolean {
  if (
    views === undefined ||
    typeof SharedArrayBuffer === "undefined" ||
    !(views.buffer instanceof SharedArrayBuffer)
  ) {
    return false;
  }
  const strideBytes = Math.floor(
    views.dbinPayloads.byteLength / Math.max(1, views.dbinLengths.length),
  );
  return (
    numTasks <= views.dbinLengths.length &&
    totalFrames <= views.dryL.length &&
    dbinByteLength <= strideBytes &&
    outStride <= MAX_SHARD_OUT_F64
  );
}

/**
 * Evaluates Constructive Strip Booster / anchor / micro-candidate shards across the SAB worker pool
 * (or deterministic single-worker loop), reduces gradients strictly in canonical index order
 * `0..M-1`, applies the canonical `f64` update, and hashes the updated `.dnam-bin` via SHA-256
 * (`0-ULP` `1`-worker vs `N`-worker parity).
 */
export async function executeBoosterShardStepInCoordinator(
  state: CoordinatorState,
  spec: BoosterShardStepSpec,
): Promise<BoosterShardStepResult> {
  const wasm = state.wasm;
  if (!wasm) {
    throw new Error("CoordinatorWorker not initialized");
  }
  const numTasks = spec.items.length;
  const gradLen = boosterGradLengthForTier(spec.tier);
  const outStride = 1 + gradLen;
  const chunkFrames = spec.chunkFrames ?? BOOSTER_SHARD_CHUNK_FRAMES;
  const perItemLosses = new Float64Array(numTasks);
  const gradVectors: Float64Array[] = new Array<Float64Array>(numTasks);

  let totalFrames = 0;
  for (let t = 0; t < numTasks; t += 1) {
    const it = spec.items[t];
    if (it) {
      totalFrames += Math.min(it.dryL.length, it.dryR.length, it.wetL.length, it.wetR.length);
    }
  }

  const views = state.sharedViews;
  if (
    numTasks > 0 &&
    views &&
    canUseSharedShardArena(views, numTasks, totalFrames, spec.dbinBytes.byteLength, outStride)
  ) {
    const strideBytes = Math.floor(
      views.dbinPayloads.byteLength / Math.max(1, views.dbinLengths.length),
    );
    views.dbinLengths[0] = spec.dbinBytes.byteLength;
    views.dbinPayloads.set(spec.dbinBytes, 0);
    packShardAudioIntoSharedArena(views, spec.items);
    dispatchSharedShardCommand(
      views,
      POOL_CMD_RUN_BOOSTER_SHARDS,
      numTasks,
      totalFrames,
      strideBytes,
      spec.sampleRateHz,
      spec.tier,
      spec.isStereo,
      chunkFrames,
      outStride,
    );
    for (let t = 0; t < numTasks; t += 1) {
      const base = t * outStride;
      perItemLosses[t] = views.shardOut[base] ?? Number.NaN;
      gradVectors[t] = views.shardOut.slice(base + 1, base + 1 + gradLen);
    }
  } else {
    for (let t = 0; t < numTasks; t += 1) {
      const it = spec.items[t];
      if (!it) {
        perItemLosses[t] = Number.NaN;
        gradVectors[t] = new Float64Array(gradLen);
        continue;
      }
      const res = wasm.evalBoosterShard({
        dbinBytes: spec.dbinBytes,
        tier: spec.tier,
        isStereo: spec.isStereo,
        chunkFrames,
        sampleRateHz: spec.sampleRateHz,
        dryL: it.dryL,
        dryR: it.dryR,
        wetL: it.wetL,
        wetR: it.wetR,
      });
      perItemLosses[t] = res.loss;
      gradVectors[t] = res.grads;
    }
  }

  const meanLoss = reduceMeanLossCanonical(perItemLosses);
  const reducedGrads = reduceShardVectorsCanonical(gradVectors, gradLen);
  const updatedDbinBytes = wasm.applyCanonicalStep({
    dbinBytes: spec.dbinBytes,
    tier: spec.tier,
    isStereo: spec.isStereo,
    stepSize: spec.stepSize,
    reducedGrads,
  });
  const dbinSha256Hex = await sha256HexAsync(updatedDbinBytes);
  return { meanLoss, perItemLosses, reducedGrads, updatedDbinBytes, dbinSha256Hex };
}

/**
 * Evaluates `30..90`-stem `GRA(u)` hypernetwork stationary adjoints across the SAB worker pool
 * (or single-worker loop) and reduces the `81`-dim adjoint strictly in canonical index order.
 */
export function executeGraShardsInCoordinator(
  state: CoordinatorState,
  spec: GraShardEvalSpec,
): GraShardEvalResult {
  const wasm = state.wasm;
  if (!wasm) {
    throw new Error("CoordinatorWorker not initialized");
  }
  const numTasks = spec.items.length;
  const outStride = 1 + GRA_ADJ_DIM;
  const perItemLosses = new Float64Array(numTasks);
  const adjVectors: Float64Array[] = new Array<Float64Array>(numTasks);

  let totalFrames = 0;
  for (let t = 0; t < numTasks; t += 1) {
    const it = spec.items[t];
    if (it) {
      totalFrames += Math.min(it.dryL.length, it.dryR.length, it.wetL.length, it.wetR.length);
    }
  }

  const views = state.sharedViews;
  if (
    numTasks > 0 &&
    views &&
    canUseSharedShardArena(views, numTasks, totalFrames, spec.dbinBytes.byteLength, outStride)
  ) {
    const strideBytes = Math.floor(
      views.dbinPayloads.byteLength / Math.max(1, views.dbinLengths.length),
    );
    views.dbinLengths[0] = spec.dbinBytes.byteLength;
    views.dbinPayloads.set(spec.dbinBytes, 0);
    packShardAudioIntoSharedArena(views, spec.items);
    for (let t = 0; t < numTasks; t += 1) {
      const xi = spec.items[t]?.xi;
      const xiLen = Math.min(GRA_MAX_XI, xi?.length ?? 0);
      views.shardXiLengths[t] = xiLen;
      if (xi && xiLen > 0) {
        views.shardXiPayloads.set(xi.subarray(0, xiLen), t * GRA_MAX_XI);
      }
    }
    dispatchSharedShardCommand(
      views,
      POOL_CMD_RUN_GRA_SHARDS,
      numTasks,
      totalFrames,
      strideBytes,
      spec.sampleRateHz,
      spec.tier,
      spec.isStereo,
      0,
      outStride,
    );
    for (let t = 0; t < numTasks; t += 1) {
      const base = t * outStride;
      perItemLosses[t] = views.shardOut[base] ?? Number.NaN;
      adjVectors[t] = views.shardOut.slice(base + 1, base + 1 + GRA_ADJ_DIM);
    }
  } else {
    for (let t = 0; t < numTasks; t += 1) {
      const it = spec.items[t];
      if (!it) {
        perItemLosses[t] = Number.NaN;
        adjVectors[t] = new Float64Array(GRA_ADJ_DIM);
        continue;
      }
      const res = wasm.evalGraShard({
        dbinBytes: spec.dbinBytes,
        tier: spec.tier,
        isStereo: spec.isStereo,
        sampleRateHz: spec.sampleRateHz,
        xi: it.xi,
        dryL: it.dryL,
        dryR: it.dryR,
        wetL: it.wetL,
        wetR: it.wetR,
      });
      perItemLosses[t] = res.loss;
      adjVectors[t] = res.adjGra81;
    }
  }

  return {
    meanLoss: reduceMeanLossCanonical(perItemLosses),
    perItemLosses,
    reducedAdjGra81: reduceShardVectorsCanonical(adjVectors, GRA_ADJ_DIM),
  };
}

async function handleCoordinatorInit(
  state: CoordinatorState,
  msg: CoordinatorInitMessage,
  scope: WorkerPortLike,
): Promise<void> {
  state.wasm = await instantiateWorkerTrainerWasm({
    ...(msg.wasmUrl !== undefined ? { url: msg.wasmUrl } : {}),
    ...(msg.wasmBytes !== undefined ? { bytes: msg.wasmBytes } : {}),
  });
  if (
    msg.sharedBuffer !== undefined &&
    msg.numFrames !== undefined &&
    msg.maxTasks !== undefined &&
    msg.dbinStrideBytes !== undefined
  ) {
    state.sharedViews = createSharedArenaViews(
      msg.numFrames,
      msg.maxTasks,
      msg.dbinStrideBytes,
      msg.sharedBuffer,
    );
  }
  if (msg.preferWebGpu !== false) {
    const gpuInit = await probeAndInitWebGpuTrainer({
      ...(msg.wgslBaseUrl !== undefined ? { wgslBaseUrl: msg.wgslBaseUrl } : {}),
    });
    state.webgpu = gpuInit.driver;
    state.probe = gpuInit.probe;
  }
  scope.postMessage({
    type: "ready",
    abiVersion: state.wasm.abiVersion(),
    webgpuAvailable: state.webgpu !== null,
    probe: state.probe,
  });
}

function resetWasmBusyOrPoison(state: CoordinatorState, err?: unknown): boolean {
  if (err instanceof WebAssembly.RuntimeError || state.wasm?.isPoisoned === true) {
    state.wasm = undefined;
    return true;
  }
  if (!state.wasm) {
    return false;
  }
  try {
    state.wasm.resetBusy();
    if (state.wasm.isPoisoned) {
      state.wasm = undefined;
      return true;
    }
    return false;
  } catch {
    state.wasm = undefined;
    return true;
  }
}

function handleCoordinatorAbort(state: CoordinatorState, scope: WorkerPortLike): void {
  if (state.sharedViews) {
    Atomics.store(state.sharedViews.ctrl, POOL_CTRL_ABORT_FLAG, 1);
    Atomics.add(state.sharedViews.ctrl, POOL_CTRL_DONE_NOTIFY, 1);
    Atomics.notify(state.sharedViews.ctrl, POOL_CTRL_DONE_NOTIFY);
  }
  resetWasmBusyOrPoison(state);
  scope.postMessage({ type: "aborted" });
}

async function dispatchCoordinatorJobMessage(
  state: CoordinatorState,
  msg:
    | CoordinatorRunStageAMessage
    | CoordinatorSolveBatchMessage
    | CoordinatorEvalTasksMessage
    | CoordinatorRunBoosterShardStepMessage
    | CoordinatorEvalGraShardsMessage,
  scope: WorkerPortLike,
): Promise<void> {
  const wasm = state.wasm;
  if (!wasm) {
    throw new Error("CoordinatorWorker received job before init");
  }
  if (msg.type === "run-stage-a") {
    const result: StageAResult = wasm.runStageA(
      msg.dryL,
      msg.dryR,
      msg.wetL,
      msg.wetR,
      msg.sampleRateHz,
    );
    publishDnprProgress(wasm, state.sharedViews, scope);
    scope.postMessage({ type: "stage-a-done", jobId: msg.jobId, result });
    return;
  }
  if (msg.type === "solve-batch") {
    const output: WorkerBatchSolveOutput = wasm.solveBatch(msg.spec, msg.audio);
    publishDnprProgress(wasm, state.sharedViews, scope);
    scope.postMessage({ type: "solve-batch-done", jobId: msg.jobId, output });
    return;
  }
  if (msg.type === "run-booster-shard-step") {
    const result = await executeBoosterShardStepInCoordinator(state, msg.spec);
    scope.postMessage({ type: "booster-shard-step-done", jobId: msg.jobId, result });
    return;
  }
  if (msg.type === "eval-gra-shards") {
    const result = executeGraShardsInCoordinator(state, msg.spec);
    scope.postMessage({ type: "gra-shards-done", jobId: msg.jobId, result });
    return;
  }
  const losses = executeEvalTasksInCoordinator(state, msg);
  scope.postMessage({ type: "eval-tasks-done", jobId: msg.jobId, losses }, [losses.buffer]);
}

export function attachCoordinatorWorkerHost(
  scope: WorkerPortLike,
  initialState?: CoordinatorState,
): void {
  const state: CoordinatorState = initialState ?? {
    wasm: undefined,
    webgpu: null,
    probe: undefined,
    sharedViews: undefined,
  };

  scope.onmessage = async (event: { readonly data: unknown }) => {
    const msg = event.data as CoordinatorInboundMessage;
    try {
      if (msg.type === "abort") {
        handleCoordinatorAbort(state, scope);
      } else if (msg.type === "init") {
        await handleCoordinatorInit(state, msg, scope);
      } else {
        await dispatchCoordinatorJobMessage(state, msg, scope);
      }
    } catch (err) {
      const poisoned = resetWasmBusyOrPoison(state, err);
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
  DedicatedWorkerGlobalScope?: unknown;
};

if (
  typeof self !== "undefined" &&
  typeof (self as unknown as { postMessage?: unknown }).postMessage === "function" &&
  typeof workerScopeCandidate.DedicatedWorkerGlobalScope === "function" &&
  self instanceof (workerScopeCandidate.DedicatedWorkerGlobalScope as { new (): unknown })
) {
  attachCoordinatorWorkerHost(self as unknown as WorkerPortLike);
}
