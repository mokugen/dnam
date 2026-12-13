/**
 * Coordinator + `N` Compute Worker pool manager supporting `crossOriginIsolated`
 * `SharedArrayBuffer` + `Atomics.wait` dispatch, graceful `!crossOriginIsolated` single-worker
 * `MessagePort` fallback, and crash recovery (`ref[sdk.ts.web-audio.realtime-bridge]`).
 * Zero `node:*` imports.
 *
 * @module
 */

import { DnamError } from "../errors.js";
import {
  instantiateWorkerTrainerWasm,
  type LoadWorkerTrainerOptions,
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
  type GraShardEvalResult,
  type GraShardEvalSpec,
  reduceMeanLossCanonical,
  reduceShardVectorsCanonical,
  sha256HexAsync,
} from "./sharded-solver.js";
import {
  createSharedArenaViews,
  isSharedTrainerMemorySupported,
  POOL_CMD_SHUTDOWN,
  POOL_CTRL_ABORT_FLAG,
  POOL_CTRL_COMMAND,
  POOL_CTRL_DONE_NOTIFY,
  POOL_CTRL_WAKE_EPOCH,
  type SharedArenaViews,
} from "./shared-progress.js";
import {
  probeAndInitWebGpuTrainer,
  type WebGpuProbeResult,
  type WebGpuTrainerDriver,
} from "./webgpu-driver.js";

export type TrainerPoolMode = "sab-atomics-pool" | "single-worker-messageport" | "async-fallback";

export interface WorkerLike {
  onmessage: ((event: { readonly data: unknown }) => void) | null;
  onerror: ((event: { readonly message?: string }) => void) | null;
  onmessageerror?: ((event: unknown) => void) | null;
  postMessage(message: unknown, transfer?: Transferable[]): void;
  terminate(): void;
}

export interface TrainerWorkerPoolOptions {
  readonly workerCount?: number | undefined;
  readonly maxFrames?: number | undefined;
  readonly maxTasks?: number | undefined;
  readonly maxDbinStrideBytes?: number | undefined;
  readonly wasmUrl?: string | undefined;
  readonly wasmBytes?: Uint8Array | undefined;
  readonly wgslBaseUrl?: string | undefined;
  readonly preferSharedMemory?: boolean | undefined;
  readonly preferWebGpu?: boolean | undefined;
  readonly forceInProcessFallback?: boolean | undefined;
  readonly createWorker?:
    | ((role: "coordinator" | "compute", index: number) => WorkerLike)
    | undefined;
  readonly wasmLoadOptions?: LoadWorkerTrainerOptions | undefined;
}

export interface TrainerPoolDiagnostics {
  readonly mode: TrainerPoolMode;
  readonly crossOriginIsolated: boolean;
  readonly sharedArrayBufferActive: boolean;
  readonly computeWorkerCount: number;
  readonly webgpuAvailable: boolean;
  readonly webgpuProbe: WebGpuProbeResult | undefined;
  readonly crashRespawnCount: number;
}

interface PendingJob {
  readonly resolve: (value: unknown) => void;
  readonly reject: (err: Error) => void;
}

function defaultWorkerFactory(role: "coordinator" | "compute"): WorkerLike {
  const url =
    role === "coordinator"
      ? new URL("./coordinator-worker.js", import.meta.url)
      : new URL("./compute-worker.js", import.meta.url);
  return new Worker(url, { type: "module" }) as unknown as WorkerLike;
}

function isCrossOriginIsolatedEnv(): boolean {
  return (
    typeof globalThis !== "undefined" &&
    "crossOriginIsolated" in globalThis &&
    (globalThis as { crossOriginIsolated?: boolean }).crossOriginIsolated === true
  );
}

/**
 * Manages the Coordinator Worker and `N` Compute Workers (or graceful fallback), handling
 * `SharedArrayBuffer` pool setup, `256 B` `DNPR` seqlock updates, abort cleanup, and worker
 * crash termination/respawn.
 */
export class TrainerWorkerPool {
  readonly #options: TrainerWorkerPoolOptions;
  readonly #progressListeners = new Set<(dnprBytes: Uint8Array) => void>();
  readonly #pendingJobs = new Map<number, PendingJob>();

  #coordinator: WorkerLike | undefined;
  #computeWorkers: WorkerLike[] = [];
  #sharedViews: SharedArenaViews | undefined;
  #inProcessWasm: WorkerTrainerWasm | undefined;
  #inProcessWebGpu: WebGpuTrainerDriver | null = null;
  #webgpuProbe: WebGpuProbeResult | undefined;
  #mode: TrainerPoolMode = "async-fallback";
  #nextJobId = 1;
  #initialized = false;
  #disposed = false;
  #crashRespawnCount = 0;
  #lastDnprBytes: Uint8Array | undefined;

  constructor(options: TrainerWorkerPoolOptions = {}) {
    this.#options = options;
  }

  get mode(): TrainerPoolMode {
    return this.#mode;
  }

  get isInitialized(): boolean {
    return this.#initialized;
  }

  get sharedDnprWords(): Int32Array | undefined {
    return this.#sharedViews && this.#mode === "sab-atomics-pool"
      ? this.#sharedViews.dnpr
      : undefined;
  }

  get lastDnprBytes(): Uint8Array | undefined {
    return this.#lastDnprBytes;
  }

  getDiagnostics(): TrainerPoolDiagnostics {
    return {
      mode: this.#mode,
      crossOriginIsolated: isCrossOriginIsolatedEnv(),
      sharedArrayBufferActive: this.#mode === "sab-atomics-pool",
      computeWorkerCount: this.#computeWorkers.length,
      webgpuAvailable: this.#webgpuProbe?.available === true,
      webgpuProbe: this.#webgpuProbe,
      crashRespawnCount: this.#crashRespawnCount,
    };
  }

  subscribeProgress(listener: (dnprBytes: Uint8Array) => void): () => void {
    this.#progressListeners.add(listener);
    return () => {
      this.#progressListeners.delete(listener);
    };
  }

  private emitProgress(bytes: Uint8Array): void {
    this.#lastDnprBytes = bytes;
    for (const listener of this.#progressListeners) {
      listener(bytes);
    }
  }

  private async initInProcessFallback(): Promise<TrainerPoolDiagnostics> {
    this.#mode = "async-fallback";
    this.#inProcessWasm = await instantiateWorkerTrainerWasm(
      this.#options.wasmLoadOptions ?? {
        ...(this.#options.wasmUrl !== undefined ? { url: this.#options.wasmUrl } : {}),
        ...(this.#options.wasmBytes !== undefined ? { bytes: this.#options.wasmBytes } : {}),
      },
    );
    if (this.#options.preferWebGpu !== false) {
      const gpu = await probeAndInitWebGpuTrainer({
        ...(this.#options.wgslBaseUrl !== undefined
          ? { wgslBaseUrl: this.#options.wgslBaseUrl }
          : {}),
      });
      this.#inProcessWebGpu = gpu.driver;
      this.#webgpuProbe = gpu.probe;
    }
    this.#initialized = true;
    return this.getDiagnostics();
  }

  async init(): Promise<TrainerPoolDiagnostics> {
    if (this.#disposed) {
      throw new DnamError("ERR_DNAM_DISPOSED", "TrainerWorkerPool has been disposed");
    }
    if (this.#initialized) {
      return this.getDiagnostics();
    }

    const canSpawnWorkers =
      !this.#options.forceInProcessFallback &&
      (typeof this.#options.createWorker === "function" || typeof Worker === "function");

    if (!canSpawnWorkers) {
      return this.initInProcessFallback();
    }

    const useShared =
      this.#options.preferSharedMemory !== false && isSharedTrainerMemorySupported();
    const numFrames = this.#options.maxFrames ?? 65_536;
    const maxTasks = this.#options.maxTasks ?? 96;
    const dbinStrideBytes = this.#options.maxDbinStrideBytes ?? 64 * 1024;
    const factory =
      this.#options.createWorker ?? ((r: "coordinator" | "compute") => defaultWorkerFactory(r));

    if (useShared) {
      this.#mode = "sab-atomics-pool";
      this.#sharedViews = createSharedArenaViews(numFrames, maxTasks, dbinStrideBytes);
      const hwThreads =
        typeof navigator !== "undefined" && typeof navigator.hardwareConcurrency === "number"
          ? navigator.hardwareConcurrency
          : 4;
      const numCompute = Math.max(
        1,
        Math.min(8, this.#options.workerCount ?? Math.max(1, hwThreads - 1)),
      );
      await this.spawnWorkerTopology(factory, numCompute, numFrames, maxTasks, dbinStrideBytes);
    } else {
      this.#mode = "single-worker-messageport";
      this.#sharedViews = undefined;
      await this.spawnWorkerTopology(factory, 0, numFrames, maxTasks, dbinStrideBytes);
    }

    this.#initialized = true;
    return this.getDiagnostics();
  }

  private routeCoordinatorMessage(
    data: Record<string, unknown>,
    onReady: () => void,
    onInitError: (err: Error) => void,
  ): void {
    const msgType = data["type"];
    if (msgType === "ready") {
      this.#webgpuProbe = data["probe"] as WebGpuProbeResult | undefined;
      onReady();
      return;
    }
    if (msgType === "progress" && data["dnprBytes"] instanceof Uint8Array) {
      this.emitProgress(data["dnprBytes"]);
      return;
    }
    const jobId = typeof data["jobId"] === "number" ? data["jobId"] : undefined;
    const pending = jobId !== undefined ? this.#pendingJobs.get(jobId) : undefined;
    if (jobId !== undefined && pending !== undefined) {
      this.#pendingJobs.delete(jobId);
    }
    if (msgType === "error") {
      const err = new DnamError(
        "ERR_DNAM_CONTAINER",
        String(data["message"] ?? "Worker trainer failure"),
      );
      if (data["poisoned"] === true) {
        this.handleWorkerCrash(err);
      }
      if (pending) {
        pending.reject(err);
      } else {
        onInitError(err);
      }
      return;
    }
    pending?.resolve(data);
  }

  private waitComputeWorkerReady(cw: WorkerLike, index: number): Promise<void> {
    return new Promise<void>((resolve, reject) => {
      cw.onmessage = (event) => {
        const data = event.data as Record<string, unknown>;
        if (data["type"] === "ready") {
          resolve();
        } else if (data["type"] === "error") {
          reject(
            new DnamError(
              "ERR_DNAM_CONTAINER",
              String(data["message"] ?? "Compute worker init error"),
            ),
          );
        }
      };
      cw.onerror = (ev) => {
        const msg = ev.message ?? `Compute worker #${index} crashed`;
        const err = new DnamError("ERR_DNAM_CONTAINER", msg);
        this.handleWorkerCrash(err);
        reject(err);
      };
    });
  }

  private async spawnWorkerTopology(
    factory: (role: "coordinator" | "compute", index: number) => WorkerLike,
    numCompute: number,
    numFrames: number,
    maxTasks: number,
    dbinStrideBytes: number,
  ): Promise<void> {
    const coord = factory("coordinator", 0);
    this.#coordinator = coord;

    const coordReady = new Promise<void>((resolve, reject) => {
      coord.onmessage = (event) => {
        this.routeCoordinatorMessage(event.data as Record<string, unknown>, resolve, reject);
      };
      coord.onerror = (ev) => {
        const msg = ev.message ?? "Coordinator worker crashed";
        const err = new DnamError("ERR_DNAM_CONTAINER", msg);
        this.handleWorkerCrash(err);
        reject(err);
      };
    });

    const sab =
      this.#sharedViews &&
      typeof SharedArrayBuffer !== "undefined" &&
      this.#sharedViews.buffer instanceof SharedArrayBuffer
        ? this.#sharedViews.buffer
        : undefined;

    coord.postMessage({
      type: "init",
      ...(this.#options.wasmUrl !== undefined ? { wasmUrl: this.#options.wasmUrl } : {}),
      ...(this.#options.wasmBytes !== undefined ? { wasmBytes: this.#options.wasmBytes } : {}),
      ...(this.#options.wgslBaseUrl !== undefined
        ? { wgslBaseUrl: this.#options.wgslBaseUrl }
        : {}),
      ...(sab !== undefined ? { sharedBuffer: sab } : {}),
      numFrames,
      maxTasks,
      dbinStrideBytes,
      ...(this.#options.preferWebGpu !== undefined
        ? { preferWebGpu: this.#options.preferWebGpu }
        : {}),
    });

    const computeReadyPromises: Promise<void>[] = [];
    this.#computeWorkers = [];
    for (let i = 0; i < numCompute; i += 1) {
      const cw = factory("compute", i);
      this.#computeWorkers.push(cw);
      computeReadyPromises.push(this.waitComputeWorkerReady(cw, i));
      cw.postMessage({
        type: "init",
        workerIndex: i,
        ...(this.#options.wasmUrl !== undefined ? { wasmUrl: this.#options.wasmUrl } : {}),
        ...(this.#options.wasmBytes !== undefined ? { wasmBytes: this.#options.wasmBytes } : {}),
        ...(sab !== undefined ? { sharedBuffer: sab } : {}),
        numFrames,
        maxTasks,
        dbinStrideBytes,
      });
    }

    await Promise.all([coordReady, ...computeReadyPromises]);
  }

  private handleWorkerCrash(err: Error): void {
    this.terminateWorkers();
    this.#initialized = false;
    this.#crashRespawnCount += 1;
    for (const [id, job] of this.#pendingJobs) {
      this.#pendingJobs.delete(id);
      job.reject(err);
    }
  }

  private terminateWorkers(): void {
    if (this.#sharedViews) {
      Atomics.store(this.#sharedViews.ctrl, POOL_CTRL_ABORT_FLAG, 1);
      Atomics.store(this.#sharedViews.ctrl, POOL_CTRL_COMMAND, POOL_CMD_SHUTDOWN);
      Atomics.add(this.#sharedViews.ctrl, POOL_CTRL_WAKE_EPOCH, 1);
      Atomics.notify(this.#sharedViews.ctrl, POOL_CTRL_WAKE_EPOCH);
      Atomics.add(this.#sharedViews.ctrl, POOL_CTRL_DONE_NOTIFY, 1);
      Atomics.notify(this.#sharedViews.ctrl, POOL_CTRL_DONE_NOTIFY);
    }
    this.#coordinator?.terminate();
    this.#coordinator = undefined;
    for (const w of this.#computeWorkers) {
      w.terminate();
    }
    this.#computeWorkers = [];
  }

  async respawn(): Promise<TrainerPoolDiagnostics> {
    this.terminateWorkers();
    this.#initialized = false;
    return this.init();
  }

  private dispatchCoordinatorJob<T>(
    message: Record<string, unknown>,
    transfer?: Transferable[],
  ): Promise<T> {
    if (!this.#coordinator) {
      return Promise.reject(new DnamError("ERR_DNAM_CONTAINER", "Coordinator worker not active"));
    }
    const jobId = this.#nextJobId++;
    return new Promise<T>((resolve, reject) => {
      this.#pendingJobs.set(jobId, {
        resolve: resolve as (v: unknown) => void,
        reject,
      });
      this.#coordinator?.postMessage({ ...message, jobId }, transfer);
    });
  }

  async runStageA(
    dryL: Float32Array,
    dryR: Float32Array,
    wetL: Float32Array,
    wetR: Float32Array,
    sampleRateHz: number,
  ): Promise<StageAResult> {
    if (!this.#initialized) {
      await this.init();
    }
    if (this.#mode === "async-fallback" && this.#inProcessWasm) {
      try {
        const res = this.#inProcessWasm.runStageA(dryL, dryR, wetL, wetR, sampleRateHz);
        this.emitProgress(this.#inProcessWasm.readProgress256b());
        return res;
      } catch (err) {
        if (this.#inProcessWasm.isPoisoned || err instanceof WebAssembly.RuntimeError) {
          this.#inProcessWasm = undefined;
          this.#initialized = false;
        }
        throw err;
      }
    }
    const resp = await this.dispatchCoordinatorJob<{ readonly result: StageAResult }>({
      type: "run-stage-a",
      sampleRateHz,
      dryL,
      dryR,
      wetL,
      wetR,
    });
    return resp.result;
  }

  async solveBatch(
    spec: WorkerBatchSolveSpecInput,
    audio: Float32Array,
  ): Promise<WorkerBatchSolveOutput> {
    if (!this.#initialized) {
      await this.init();
    }
    if (this.#mode === "async-fallback" && this.#inProcessWasm) {
      try {
        const output = this.#inProcessWasm.solveBatch(spec, audio);
        this.emitProgress(this.#inProcessWasm.readProgress256b());
        return output;
      } catch (err) {
        if (this.#inProcessWasm.isPoisoned || err instanceof WebAssembly.RuntimeError) {
          this.#inProcessWasm = undefined;
          this.#initialized = false;
        }
        throw err;
      }
    }
    const resp = await this.dispatchCoordinatorJob<{ readonly output: WorkerBatchSolveOutput }>({
      type: "solve-batch",
      spec,
      audio,
    });
    return resp.output;
  }

  async evalTasks(
    sampleRateHz: number,
    dryL: Float32Array,
    dryR: Float32Array,
    wetL: Float32Array,
    wetR: Float32Array,
    dbinList: readonly Uint8Array[],
  ): Promise<Float64Array> {
    if (!this.#initialized) {
      await this.init();
    }
    if (this.#mode === "async-fallback" && this.#inProcessWasm) {
      const losses = new Float64Array(dbinList.length);
      for (let i = 0; i < dbinList.length; i += 1) {
        const bin = dbinList[i];
        losses[i] = bin
          ? this.#inProcessWasm.evalDnamBinLoss(bin, dryL, dryR, wetL, wetR, sampleRateHz)
          : Number.NaN;
      }
      return losses;
    }
    const resp = await this.dispatchCoordinatorJob<{ readonly losses: Float64Array }>({
      type: "eval-tasks",
      sampleRateHz,
      dryL,
      dryR,
      wetL,
      wetR,
      dbinList,
    });
    return resp.losses;
  }

  async runBoosterShardStep(spec: BoosterShardStepSpec): Promise<BoosterShardStepResult> {
    if (!this.#initialized) {
      await this.init();
    }
    if (this.#mode === "async-fallback" && this.#inProcessWasm) {
      const gradLen = boosterGradLengthForTier(spec.tier);
      const chunkFrames = spec.chunkFrames ?? BOOSTER_SHARD_CHUNK_FRAMES;
      const perItemLosses = new Float64Array(spec.items.length);
      const gradVectors: Float64Array[] = [];
      for (let i = 0; i < spec.items.length; i += 1) {
        const it = spec.items[i];
        if (!it) {
          perItemLosses[i] = Number.NaN;
          gradVectors.push(new Float64Array(gradLen));
          continue;
        }
        const res = this.#inProcessWasm.evalBoosterShard({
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
        perItemLosses[i] = res.loss;
        gradVectors.push(res.grads);
      }
      const meanLoss = reduceMeanLossCanonical(perItemLosses);
      const reducedGrads = reduceShardVectorsCanonical(gradVectors, gradLen);
      const updatedDbinBytes = this.#inProcessWasm.applyCanonicalStep({
        dbinBytes: spec.dbinBytes,
        tier: spec.tier,
        isStereo: spec.isStereo,
        stepSize: spec.stepSize,
        reducedGrads,
      });
      const dbinSha256Hex = await sha256HexAsync(updatedDbinBytes);
      return { meanLoss, perItemLosses, reducedGrads, updatedDbinBytes, dbinSha256Hex };
    }
    const resp = await this.dispatchCoordinatorJob<{ readonly result: BoosterShardStepResult }>({
      type: "run-booster-shard-step",
      spec,
    });
    return resp.result;
  }

  async evalGraShards(spec: GraShardEvalSpec): Promise<GraShardEvalResult> {
    if (!this.#initialized) {
      await this.init();
    }
    if (this.#mode === "async-fallback" && this.#inProcessWasm) {
      const perItemLosses = new Float64Array(spec.items.length);
      const adjVectors: Float64Array[] = [];
      for (let i = 0; i < spec.items.length; i += 1) {
        const it = spec.items[i];
        if (!it) {
          perItemLosses[i] = Number.NaN;
          adjVectors.push(new Float64Array(GRA_ADJ_DIM));
          continue;
        }
        const res = this.#inProcessWasm.evalGraShard({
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
        perItemLosses[i] = res.loss;
        adjVectors.push(res.adjGra81);
      }
      return {
        meanLoss: reduceMeanLossCanonical(perItemLosses),
        perItemLosses,
        reducedAdjGra81: reduceShardVectorsCanonical(adjVectors, GRA_ADJ_DIM),
      };
    }
    const resp = await this.dispatchCoordinatorJob<{ readonly result: GraShardEvalResult }>({
      type: "eval-gra-shards",
      spec,
    });
    return resp.result;
  }

  abort(): void {
    if (this.#sharedViews) {
      Atomics.store(this.#sharedViews.ctrl, POOL_CTRL_ABORT_FLAG, 1);
      Atomics.add(this.#sharedViews.ctrl, POOL_CTRL_DONE_NOTIFY, 1);
      Atomics.notify(this.#sharedViews.ctrl, POOL_CTRL_DONE_NOTIFY);
    }
    this.#coordinator?.postMessage({ type: "abort" });
    if (this.#inProcessWasm) {
      try {
        this.#inProcessWasm.resetBusy();
      } catch {
        this.#inProcessWasm = undefined;
        this.#initialized = false;
      }
    }
    for (const [id, job] of this.#pendingJobs) {
      this.#pendingJobs.delete(id);
      job.reject(new DnamError("ERR_DNAM_BUSY", "Trainer job aborted"));
    }
  }

  dispose(): void {
    if (this.#disposed) {
      return;
    }
    this.#disposed = true;
    this.abort();
    this.terminateWorkers();
    this.#inProcessWebGpu?.dispose();
    this.#inProcessWebGpu = null;
    this.#inProcessWasm = undefined;
    this.#initialized = false;
  }

  [Symbol.dispose](): void {
    this.dispose();
  }
}
