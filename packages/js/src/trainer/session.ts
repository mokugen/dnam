/**
 * High-level 100% async off-main-thread `TrainerSession` facade wrapping `TrainerWorkerPool`
 * and exposing telemetry (`webgpu-worker`, `wasm-simd128-sab`, `wasm-single-worker`,
 * `async-fallback`) plus `256 B` `DNPR` seqlock progress subscription
 * (`ref[sdk.ts.web-audio.realtime-bridge]`). Zero `node:*` imports.
 *
 * @module
 */

import type {
  StageAResult,
  WorkerBatchSolveOutput,
  WorkerBatchSolveSpecInput,
} from "./cpu-fallback.js";
import type {
  AfarsSettingShardResult,
  AfarsSettingShardSpec,
  BoosterShardStepResult,
  BoosterShardStepSpec,
} from "./sharded-solver.js";
import {
  TRAINER_BROWSER_WEBGPU_BUDGET_BYTES,
  TRAINER_CPU_WASM_BUDGET_BYTES,
} from "./shared-progress.js";
import {
  type TrainerPoolDiagnostics,
  TrainerWorkerPool,
  type TrainerWorkerPoolOptions,
} from "./worker-pool.js";

export type TrainerActiveBackendLabel =
  | "Desktop WebGPU Worker"
  | "WASM SIMD128 Worker (SharedArrayBuffer)"
  | "WASM Single-Thread Fallback"
  | "WASM Async Fallback";

export interface TrainerSessionTelemetry {
  readonly activeBackend: TrainerActiveBackendLabel;
  readonly crossOriginIsolated: boolean;
  readonly sharedArrayBufferActive: boolean;
  readonly computeWorkerCount: number;
  readonly memoryBudgetBytes: number;
  readonly webgpuAvailable: boolean;
  readonly crashRespawnCount: number;
}

export function describeTrainerBackend(diag: TrainerPoolDiagnostics): TrainerActiveBackendLabel {
  if (diag.webgpuAvailable) {
    return "Desktop WebGPU Worker";
  }
  if (diag.mode === "sab-atomics-pool" && diag.sharedArrayBufferActive) {
    return "WASM SIMD128 Worker (SharedArrayBuffer)";
  }
  if (diag.mode === "single-worker-messageport") {
    return "WASM Single-Thread Fallback";
  }
  return "WASM Async Fallback";
}

/**
 * Stateful trainer session managing background WASM worker pool initialization, Stage A/batch
 * solves, abort/crash recovery, and live `DNPR` telemetry.
 */
export class TrainerSession {
  readonly #pool: TrainerWorkerPool;
  readonly #telemetryListeners = new Set<(telemetry: TrainerSessionTelemetry) => void>();

  constructor(options: TrainerWorkerPoolOptions = {}) {
    this.#pool = new TrainerWorkerPool(options);
  }

  get sharedDnprWords(): Int32Array | undefined {
    return this.#pool.sharedDnprWords;
  }

  get lastDnprBytes(): Uint8Array | undefined {
    return this.#pool.lastDnprBytes;
  }

  getTelemetry(): TrainerSessionTelemetry {
    const diag = this.#pool.getDiagnostics();
    return {
      activeBackend: describeTrainerBackend(diag),
      crossOriginIsolated: diag.crossOriginIsolated,
      sharedArrayBufferActive: diag.sharedArrayBufferActive,
      computeWorkerCount: diag.computeWorkerCount,
      memoryBudgetBytes: diag.webgpuAvailable
        ? TRAINER_BROWSER_WEBGPU_BUDGET_BYTES
        : TRAINER_CPU_WASM_BUDGET_BYTES,
      webgpuAvailable: diag.webgpuAvailable,
      crashRespawnCount: diag.crashRespawnCount,
    };
  }

  subscribeTelemetry(listener: (telemetry: TrainerSessionTelemetry) => void): () => void {
    this.#telemetryListeners.add(listener);
    return () => {
      this.#telemetryListeners.delete(listener);
    };
  }

  subscribeProgress(listener: (dnprBytes: Uint8Array) => void): () => void {
    return this.#pool.subscribeProgress(listener);
  }

  private notifyTelemetry(): void {
    const snap = this.getTelemetry();
    for (const listener of this.#telemetryListeners) {
      listener(snap);
    }
  }

  async initialize(): Promise<TrainerSessionTelemetry> {
    await this.#pool.init();
    this.notifyTelemetry();
    return this.getTelemetry();
  }

  async runStageA(
    dryL: Float32Array,
    dryR: Float32Array,
    wetL: Float32Array,
    wetR: Float32Array,
    sampleRateHz: number,
  ): Promise<StageAResult> {
    if (!this.#pool.isInitialized) {
      await this.initialize();
    }
    return this.#pool.runStageA(dryL, dryR, wetL, wetR, sampleRateHz);
  }

  async solveBatch(
    spec: WorkerBatchSolveSpecInput,
    audio: Float32Array,
  ): Promise<WorkerBatchSolveOutput> {
    if (!this.#pool.isInitialized) {
      await this.initialize();
    }
    return this.#pool.solveBatch(spec, audio);
  }

  async evalTasks(
    sampleRateHz: number,
    dryL: Float32Array,
    dryR: Float32Array,
    wetL: Float32Array,
    wetR: Float32Array,
    dbinList: readonly Uint8Array[],
  ): Promise<Float64Array> {
    if (!this.#pool.isInitialized) {
      await this.initialize();
    }
    return this.#pool.evalTasks(sampleRateHz, dryL, dryR, wetL, wetR, dbinList);
  }

  async runBoosterShardStep(spec: BoosterShardStepSpec): Promise<BoosterShardStepResult> {
    if (!this.#pool.isInitialized) {
      await this.initialize();
    }
    return this.#pool.runBoosterShardStep(spec);
  }

  async runAfarsSettingShards(spec: AfarsSettingShardSpec): Promise<AfarsSettingShardResult> {
    if (!this.#pool.isInitialized) {
      await this.initialize();
    }
    return this.#pool.runAfarsSettingShards(spec);
  }

  async respawn(): Promise<TrainerSessionTelemetry> {
    await this.#pool.respawn();
    this.notifyTelemetry();
    return this.getTelemetry();
  }

  abort(): void {
    this.#pool.abort();
    this.notifyTelemetry();
  }

  dispose(): void {
    this.#pool.dispose();
  }

  [Symbol.dispose](): void {
    this.dispose();
  }
}

export function createTrainerSession(options?: TrainerWorkerPoolOptions): TrainerSession {
  return new TrainerSession(options);
}
