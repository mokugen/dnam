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
  createSharedArenaViews,
  POOL_CMD_RUN_EVAL_TASKS,
  POOL_CMD_SHUTDOWN,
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

export type ComputeWorkerInboundMessage = ComputeWorkerInitMessage | ComputeWorkerEvalBatchMessage;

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
      if (msg.type === "eval-batch") {
        if (!wasmInstance) {
          throw new Error("ComputeWorker received eval-batch before init");
        }
        handleComputeEvalBatch(wasmInstance, msg, scope);
      }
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
