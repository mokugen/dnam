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
  createSharedArenaViews,
  POOL_CMD_IDLE,
  POOL_CMD_RUN_EVAL_TASKS,
  POOL_CTRL_ABORT_FLAG,
  POOL_CTRL_COMMAND,
  POOL_CTRL_COMPLETED_TASKS,
  POOL_CTRL_DBIN_STRIDE_BYTES,
  POOL_CTRL_DONE_NOTIFY,
  POOL_CTRL_FAILED_TASKS,
  POOL_CTRL_NUM_FRAMES,
  POOL_CTRL_NUM_TASKS,
  POOL_CTRL_SAMPLE_RATE_HZ,
  POOL_CTRL_TASK_CURSOR,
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

export interface CoordinatorAbortMessage {
  readonly type: "abort";
}

export type CoordinatorInboundMessage =
  | CoordinatorInitMessage
  | CoordinatorRunStageAMessage
  | CoordinatorSolveBatchMessage
  | CoordinatorEvalTasksMessage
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

function dispatchCoordinatorJobMessage(
  state: CoordinatorState,
  msg: CoordinatorRunStageAMessage | CoordinatorSolveBatchMessage | CoordinatorEvalTasksMessage,
  scope: WorkerPortLike,
): void {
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
        dispatchCoordinatorJobMessage(state, msg, scope);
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
