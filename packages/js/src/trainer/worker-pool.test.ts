/**
 * Unit tests for `coordinator-worker.ts`, `compute-worker.ts`, `worker-pool.ts`, and `session.ts`
 * covering `SharedArrayBuffer` `Atomics` task draining, `MessagePort` fallback, `0-ULP` parity,
 * abort cleanup, and crash recovery.
 */

import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { Worker as NodeWorker } from "node:worker_threads";
import { describe, expect, it } from "vitest";
import { DnamError } from "../errors.js";
import {
  attachComputeWorkerHost,
  drainSharedEvalTasks,
  runComputeWorkerAtomicsLoop,
  type WorkerPortLike,
} from "./compute-worker.js";
import {
  attachCoordinatorWorkerHost,
  executeEvalTasksInCoordinator,
} from "./coordinator-worker.js";
import { instantiateWorkerTrainerWasm } from "./cpu-fallback.js";
import { createTrainerSession, describeTrainerBackend } from "./session.js";
import {
  createSharedArenaViews,
  POOL_CMD_IDLE,
  POOL_CMD_RUN_EVAL_TASKS,
  POOL_CMD_SHUTDOWN,
  POOL_CTRL_ABORT_FLAG,
  POOL_CTRL_COMMAND,
  POOL_CTRL_COMPLETED_TASKS,
  POOL_CTRL_DBIN_STRIDE_BYTES,
  POOL_CTRL_DONE_NOTIFY,
  POOL_CTRL_NUM_FRAMES,
  POOL_CTRL_NUM_TASKS,
  POOL_CTRL_SAMPLE_RATE_HZ,
  POOL_CTRL_TASK_CURSOR,
  POOL_CTRL_WORKERS_READY,
} from "./shared-progress.js";
import type { WorkerLike } from "./worker-pool.js";

function readWorkerTrainerWasmBytes(): Uint8Array {
  const mode = process.env["DNAM_BUILD_PROFILE"] === "release" ? "release" : "debug";
  const path = resolve(import.meta.dirname, `../../dist/wasm/${mode}/dnam_capture_worker.wasm`);
  return new Uint8Array(readFileSync(path));
}

function createMockWorkerPair(attachFn: (scope: WorkerPortLike) => void): {
  readonly client: WorkerLike;
  readonly crash: (msg: string) => void;
} {
  const workerScope: WorkerPortLike = {
    onmessage: null,
    postMessage(msg: unknown) {
      queueMicrotask(() => {
        client.onmessage?.({ data: msg });
      });
    },
  };
  attachFn(workerScope);
  const client: WorkerLike = {
    onmessage: null,
    onerror: null,
    postMessage(msg: unknown) {
      queueMicrotask(() => {
        workerScope.onmessage?.({ data: msg });
      });
    },
    terminate() {},
  };
  return {
    client,
    crash(message: string) {
      client.onerror?.({ message });
    },
  };
}

describe("trainer/worker-pool & session orchestration", () => {
  it("achieves 0-ULP deterministic equivalence between SAB Atomics draining and async fallback", async () => {
    const wasmBytes = readWorkerTrainerWasmBytes();
    const wasmA = await instantiateWorkerTrainerWasm({ bytes: wasmBytes });
    const wasmB = await instantiateWorkerTrainerWasm({ bytes: wasmBytes });

    const n = 512;
    const dry = new Float32Array(n);
    const wet = new Float32Array(n);
    for (let i = 0; i < n; i += 1) {
      dry[i] = Math.sin(i * 0.06) * 0.25;
      wet[i] = (dry[i] ?? 0) * 0.8;
    }
    const stageA = wasmA.runStageA(dry, dry, wet, wet, 48_000);
    const dbinList = [stageA.dnamBinBytes, stageA.dnamBinBytes, stageA.dnamBinBytes];

    // 1. Drain tasks via SharedArrayBuffer arena
    const stride = ((stageA.dnamBinBytes.byteLength + 63) & ~63) + 64;
    const g = globalThis as Record<string, unknown>;
    const prevCoi = g["crossOriginIsolated"];
    try {
      g["crossOriginIsolated"] = true;
      const views = createSharedArenaViews(n, 4, stride);
      expect(views.buffer).toBeInstanceOf(SharedArrayBuffer);
      views.dryL.set(dry);
      views.dryR.set(dry);
      views.wetL.set(wet);
      views.wetR.set(wet);
      dbinList.forEach((b, idx) => {
        views.dbinLengths[idx] = b.byteLength;
        views.dbinPayloads.set(b, idx * stride);
      });
      Atomics.store(views.ctrl, POOL_CTRL_ABORT_FLAG, 0);
      Atomics.store(views.ctrl, POOL_CTRL_SAMPLE_RATE_HZ, 48_000);
      Atomics.store(views.ctrl, POOL_CTRL_NUM_FRAMES, n);
      Atomics.store(views.ctrl, POOL_CTRL_DBIN_STRIDE_BYTES, stride);
      Atomics.store(views.ctrl, POOL_CTRL_NUM_TASKS, dbinList.length);
      Atomics.store(views.ctrl, POOL_CTRL_TASK_CURSOR, 0);
      Atomics.store(views.ctrl, POOL_CTRL_COMPLETED_TASKS, 0);
      Atomics.store(views.ctrl, POOL_CTRL_COMMAND, POOL_CMD_RUN_EVAL_TASKS);

      const executed = drainSharedEvalTasks(wasmB, views);
      expect(executed).toBe(3);

      // 2. Compare 0-ULP against TrainerSession async fallback
      using session = createTrainerSession({
        forceInProcessFallback: true,
        wasmLoadOptions: { bytes: wasmBytes },
        preferWebGpu: false,
      });
      const fallbackLosses = await session.evalTasks(48_000, dry, dry, wet, wet, dbinList);
      expect(fallbackLosses.length).toBe(3);
      for (let i = 0; i < 3; i += 1) {
        const sabVal = views.results[i] ?? 0;
        const fbVal = fallbackLosses[i] ?? 0;
        expect(sabVal).toBe(fbVal);
      }
    } finally {
      g["crossOriginIsolated"] = prevCoi;
    }
  });

  it("handles worker Stage A, progress subscription, abort, and crash respawn", async () => {
    const wasmBytes = readWorkerTrainerWasmBytes();
    let coordCrashFn: ((msg: string) => void) | undefined;
    const { client: computeMock } = createMockWorkerPair(attachComputeWorkerHost);

    using session = createTrainerSession({
      wasmBytes,
      preferSharedMemory: false,
      preferWebGpu: false,
      createWorker(role) {
        if (role === "coordinator") {
          const pair = createMockWorkerPair(attachCoordinatorWorkerHost);
          coordCrashFn = pair.crash;
          return pair.client;
        }
        return computeMock;
      },
    });

    const telemetryEvents: string[] = [];
    session.subscribeTelemetry((t) => telemetryEvents.push(t.activeBackend));
    const progressPackets: Uint8Array[] = [];
    session.subscribeProgress((pkt) => progressPackets.push(pkt));

    const diag = await session.initialize();
    expect(diag.activeBackend).toBe("WASM Single-Thread Fallback");
    expect(telemetryEvents).toContain("WASM Single-Thread Fallback");

    const n = 512;
    const dry = new Float32Array(n);
    const wet = new Float32Array(n);
    for (let i = 0; i < n; i += 1) {
      dry[i] = Math.sin(i * 0.04) * 0.25;
      wet[i] = (dry[i] ?? 0) * 0.75;
    }
    const stageA = await session.runStageA(dry, dry, wet, wet, 48_000);
    expect(stageA.dnamBinBytes.byteLength).toBeGreaterThan(0);
    expect(progressPackets.length).toBeGreaterThanOrEqual(1);

    const losses = await session.evalTasks(48_000, dry, dry, wet, wet, [
      stageA.dnamBinBytes,
      stageA.dnamBinBytes,
    ]);
    expect(losses.length).toBe(2);
    expect(losses[0]).toBe(losses[1]);

    // Simulate worker crash and verify automatic clean respawn
    const pending = session.runStageA(dry, dry, wet, wet, 48_000);
    coordCrashFn?.("Simulated worker OOM crash");
    await expect(pending).rejects.toThrow("Simulated worker OOM crash");
    expect(session.getTelemetry().crashRespawnCount).toBe(1);

    const recovered = await session.respawn();
    expect(recovered.activeBackend).toBe("WASM Single-Thread Fallback");
    const afterRecover = await session.runStageA(dry, dry, wet, wet, 48_000);
    expect(afterRecover.crossoverHz).toBeGreaterThan(0);

    // Compute worker direct MessagePort eval-batch path
    const computeReady = new Promise<void>((resolveReady, rejectReady) => {
      computeMock.onmessage = (ev) => {
        const d = ev.data as { type: string; message?: string };
        if (d.type === "ready") {
          resolveReady();
        } else if (d.type === "error") {
          rejectReady(new Error(d.message ?? "Compute worker init error"));
        }
      };
    });
    computeMock.postMessage({ type: "init", workerIndex: 0, wasmBytes });
    await computeReady;

    const computeDone = new Promise<Float64Array>((resolveDone, rejectDone) => {
      computeMock.onmessage = (ev) => {
        const d = ev.data as { type: string; losses?: Float64Array; message?: string };
        if (d.type === "eval-batch-done" && d.losses) {
          resolveDone(d.losses);
        } else if (d.type === "error") {
          rejectDone(new Error(d.message ?? "Compute worker eval error"));
        }
      };
    });
    computeMock.postMessage({
      type: "eval-batch",
      jobId: 99,
      sampleRateHz: 48_000,
      dryL: dry,
      dryR: dry,
      wetL: wet,
      wetR: wet,
      dbinList: [stageA.dnamBinBytes],
    });
    const batchLosses = await computeDone;
    expect(batchLosses[0]).toBe(losses[0]);

    expect(
      describeTrainerBackend({
        mode: "sab-atomics-pool",
        crossOriginIsolated: true,
        sharedArrayBufferActive: true,
        computeWorkerCount: 2,
        webgpuAvailable: true,
        webgpuProbe: undefined,
        crashRespawnCount: 0,
      }),
    ).toBe("Desktop WebGPU Worker");
    expect(
      describeTrainerBackend({
        mode: "sab-atomics-pool",
        crossOriginIsolated: true,
        sharedArrayBufferActive: true,
        computeWorkerCount: 2,
        webgpuAvailable: false,
        webgpuProbe: undefined,
        crashRespawnCount: 0,
      }),
    ).toBe("WASM SIMD128 Worker (SharedArrayBuffer)");
  });

  it("covers fallback session solveBatch/abort/dispose, coordinator SAB wait+abort, and compute shutdown", async () => {
    const wasmBytes = readWorkerTrainerWasmBytes();
    const n = 512;
    const dry = new Float32Array(n);
    const wet = new Float32Array(n);
    for (let i = 0; i < n; i += 1) {
      dry[i] = Math.sin(i * 0.04) * 0.25;
      wet[i] = (dry[i] ?? 0) * 0.8;
    }

    const session = createTrainerSession({
      forceInProcessFallback: true,
      wasmLoadOptions: { bytes: wasmBytes },
      preferWebGpu: false,
    });
    const unsubTel = session.subscribeTelemetry(() => {});
    const unsubProg = session.subscribeProgress(() => {});

    const diag = await session.initialize();
    expect(diag.activeBackend).toBe("WASM Async Fallback");
    expect(session.sharedDnprWords).toBeUndefined();

    const stageA = await session.runStageA(dry, dry, wet, wet, 48_000);
    expect(session.lastDnprBytes?.byteLength).toBe(256);

    const audio = new Float32Array(n * 2);
    audio.set(dry, 0);
    audio.set(wet, n);
    await expect(
      session.solveBatch(
        {
          sampleRateHz: 48_000,
          fastMode: true,
          maxPolishIters: 0,
          stems: [
            {
              stemId: "s0",
              numFrames: n,
              isStereo: false,
              controlValues: [],
              dryLOffset: 0,
              wetLOffset: n,
            },
          ],
        },
        audio,
      ),
    ).rejects.toThrow(DnamError);

    const uninitErrPromise = new Promise<void>((resolveErr) => {
      session.dispose();
      session.dispose();
      resolveErr();
    });
    await uninitErrPromise;
    await expect(session.initialize()).rejects.toThrow(DnamError);
    await expect(session.evalTasks(48_000, dry, dry, wet, wet, [])).rejects.toThrow(DnamError);

    // Direct Atomics shutdown path + cross-thread shared coordinator eval + abort break
    const wasm = await instantiateWorkerTrainerWasm({ bytes: wasmBytes });
    const gCoord = globalThis as Record<string, unknown>;
    const prevCoordCoi = gCoord["crossOriginIsolated"];
    let sabViews: ReturnType<typeof createSharedArenaViews>;
    try {
      gCoord["crossOriginIsolated"] = true;
      sabViews = createSharedArenaViews(n, 4, 64 * 1024);
    } finally {
      gCoord["crossOriginIsolated"] = prevCoordCoi;
    }
    Atomics.store(sabViews.ctrl, POOL_CTRL_COMMAND, POOL_CMD_SHUTDOWN);
    runComputeWorkerAtomicsLoop(wasm, sabViews);
    expect(Atomics.load(sabViews.ctrl, POOL_CTRL_WORKERS_READY)).toBe(1);

    Atomics.store(sabViews.ctrl, POOL_CTRL_COMMAND, POOL_CMD_IDLE);
    const notifierWorker = new NodeWorker(
      `const { workerData } = require("node:worker_threads");
       const ctrl = new Int32Array(workerData);
       const poll = setInterval(() => {
         if (Atomics.load(ctrl, ${POOL_CTRL_COMMAND}) === ${POOL_CMD_RUN_EVAL_TASKS}) {
           clearInterval(poll);
           Atomics.store(ctrl, ${POOL_CTRL_COMPLETED_TASKS}, 1);
           Atomics.add(ctrl, ${POOL_CTRL_DONE_NOTIFY}, 1);
           Atomics.notify(ctrl, ${POOL_CTRL_DONE_NOTIFY});
         }
       }, 2);`,
      { eval: true, workerData: sabViews.buffer },
    );
    const sabRes = executeEvalTasksInCoordinator(
      { wasm, webgpu: null, probe: undefined, sharedViews: sabViews },
      {
        type: "eval-tasks",
        jobId: 1,
        sampleRateHz: 48_000,
        dryL: dry,
        dryR: dry,
        wetL: wet,
        wetR: wet,
        dbinList: [stageA.dnamBinBytes],
      },
    );
    await notifierWorker.terminate();
    expect(sabRes.length).toBe(1);

    // Abort-flag exit path in shared coordinator eval
    Atomics.store(sabViews.ctrl, POOL_CTRL_COMMAND, POOL_CMD_IDLE);
    const abortWorker = new NodeWorker(
      `const { workerData } = require("node:worker_threads");
       const ctrl = new Int32Array(workerData);
       const poll = setInterval(() => {
         if (Atomics.load(ctrl, ${POOL_CTRL_COMMAND}) === ${POOL_CMD_RUN_EVAL_TASKS}) {
           clearInterval(poll);
           Atomics.store(ctrl, ${POOL_CTRL_ABORT_FLAG}, 1);
           Atomics.add(ctrl, ${POOL_CTRL_DONE_NOTIFY}, 1);
           Atomics.notify(ctrl, ${POOL_CTRL_DONE_NOTIFY});
         }
       }, 2);`,
      { eval: true, workerData: sabViews.buffer },
    );
    const abortedSabRes = executeEvalTasksInCoordinator(
      { wasm, webgpu: null, probe: undefined, sharedViews: sabViews },
      {
        type: "eval-tasks",
        jobId: 2,
        sampleRateHz: 48_000,
        dryL: dry,
        dryR: dry,
        wetL: wet,
        wetR: wet,
        dbinList: [stageA.dnamBinBytes],
      },
    );
    await abortWorker.terminate();
    expect(abortedSabRes.length).toBe(1);

    // Coordinator solve-batch + abort message paths and compute eval-batch-before-init error
    const { client: coordMock } = createMockWorkerPair(attachCoordinatorWorkerHost);
    const coordMessages: string[] = [];
    const coordDone = new Promise<void>((resolveDone) => {
      coordMock.onmessage = (ev) => {
        const d = ev.data as { type: string };
        coordMessages.push(d.type);
        if (d.type === "aborted") {
          resolveDone();
        }
      };
    });
    coordMock.postMessage({ type: "init", wasmBytes, preferWebGpu: false });
    await new Promise<void>((resolveReady) => {
      const prev = coordMock.onmessage;
      coordMock.onmessage = (ev) => {
        prev?.(ev);
        if ((ev.data as { type: string }).type === "ready") {
          resolveReady();
        }
      };
    });
    const coordErrPromise = new Promise<void>((resolveErr) => {
      const prev = coordMock.onmessage;
      coordMock.onmessage = (ev) => {
        prev?.(ev);
        if ((ev.data as { type: string }).type === "error") {
          resolveErr();
        }
      };
    });
    coordMock.postMessage({
      type: "solve-batch",
      jobId: 42,
      spec: {
        sampleRateHz: 48_000,
        fastMode: true,
        maxPolishIters: 0,
        stems: [
          {
            stemId: "s0",
            numFrames: n,
            isStereo: false,
            controlValues: [],
            dryLOffset: 0,
            wetLOffset: n,
          },
        ],
      },
      audio,
    });
    await coordErrPromise;
    coordMock.postMessage({ type: "abort" });
    await coordDone;
    expect(coordMessages).toContain("error");
    expect(coordMessages).toContain("aborted");

    const { client: uninitCompute } = createMockWorkerPair(attachComputeWorkerHost);
    const errPromise = new Promise<string>((resolveErr) => {
      uninitCompute.onmessage = (ev) => {
        const d = ev.data as { type: string; message?: string };
        if (d.type === "error") {
          resolveErr(d.message ?? "");
        }
      };
    });
    uninitCompute.postMessage({
      type: "eval-batch",
      jobId: 1,
      sampleRateHz: 48_000,
      dryL: dry,
      dryR: dry,
      wetL: wet,
      wetR: wet,
      dbinList: [],
    });
    expect(await errPromise).toContain("before init");

    // Compute worker sharedBuffer init (immediate shutdown) + invalid dbin drain error path
    Atomics.store(sabViews.ctrl, POOL_CTRL_COMMAND, POOL_CMD_SHUTDOWN);
    const { client: sabCompute } = createMockWorkerPair(attachComputeWorkerHost);
    const sabComputeReady = new Promise<void>((resolveReady) => {
      sabCompute.onmessage = (ev) => {
        if ((ev.data as { type: string }).type === "ready") {
          resolveReady();
        }
      };
    });
    sabCompute.postMessage({
      type: "init",
      workerIndex: 0,
      wasmBytes,
      sharedBuffer: sabViews.buffer,
      numFrames: n,
      maxTasks: 4,
      dbinStrideBytes: 64 * 1024,
    });
    await sabComputeReady;

    // Invalid dbin payload triggers catch block (NaN result + FAILED_TASKS += 1) and abortFlag break
    sabViews.dbinLengths[0] = 4;
    sabViews.dbinPayloads.set([1, 2, 3, 4], 0);
    Atomics.store(sabViews.ctrl, POOL_CTRL_ABORT_FLAG, 0);
    Atomics.store(sabViews.ctrl, POOL_CTRL_SAMPLE_RATE_HZ, 48_000);
    Atomics.store(sabViews.ctrl, POOL_CTRL_NUM_FRAMES, n);
    Atomics.store(sabViews.ctrl, POOL_CTRL_DBIN_STRIDE_BYTES, 64 * 1024);
    Atomics.store(sabViews.ctrl, POOL_CTRL_NUM_TASKS, 2);
    Atomics.store(sabViews.ctrl, POOL_CTRL_TASK_CURSOR, 0);
    Atomics.store(sabViews.ctrl, POOL_CTRL_COMPLETED_TASKS, 0);
    expect(drainSharedEvalTasks(wasm, sabViews)).toBe(0);
    expect(Number.isNaN(sabViews.results[0])).toBe(true);
    Atomics.store(sabViews.ctrl, POOL_CTRL_ABORT_FLAG, 1);
    expect(drainSharedEvalTasks(wasm, sabViews)).toBe(0);
    expect(drainSharedEvalTasks(wasm, createSharedArenaViews(0, 1, 64))).toBe(0);

    // Coordinator uninitialized job error + sharedBuffer init/abort + zero-task eval
    const { client: rawCoord } = createMockWorkerPair(attachCoordinatorWorkerHost);
    const coordUninitErr = new Promise<string>((resolveErr) => {
      rawCoord.onmessage = (ev) => {
        const d = ev.data as { type: string; message?: string };
        if (d.type === "error") {
          resolveErr(d.message ?? "");
        }
      };
    });
    rawCoord.postMessage({
      type: "run-stage-a",
      jobId: 1,
      sampleRateHz: 48_000,
      dryL: dry,
      dryR: dry,
      wetL: wet,
      wetR: wet,
    });
    expect(await coordUninitErr).toContain("before init");

    const rawCoordReady = new Promise<void>((resolveReady) => {
      rawCoord.onmessage = (ev) => {
        if ((ev.data as { type: string }).type === "ready") {
          resolveReady();
        }
      };
    });
    rawCoord.postMessage({
      type: "init",
      wasmBytes,
      sharedBuffer: sabViews.buffer,
      numFrames: n,
      maxTasks: 4,
      dbinStrideBytes: 64 * 1024,
    });
    await rawCoordReady;
    const rawCoordAborted = new Promise<void>((resolveAborted) => {
      rawCoord.onmessage = (ev) => {
        if ((ev.data as { type: string }).type === "aborted") {
          resolveAborted();
        }
      };
    });
    rawCoord.postMessage({ type: "abort" });
    await rawCoordAborted;
    expect(
      executeEvalTasksInCoordinator(
        { wasm, webgpu: null, probe: undefined, sharedViews: undefined },
        {
          type: "eval-tasks",
          jobId: 2,
          sampleRateHz: 48_000,
          dryL: dry,
          dryR: dry,
          wetL: wet,
          wetR: wet,
          dbinList: [],
        },
      ).length,
    ).toBe(0);

    // TrainerWorkerPool SAB Atomics pool lifecycle (with mock Coordinator & Compute Workers)
    const g = globalThis as Record<string, unknown>;
    const prevCoi = g["crossOriginIsolated"];
    try {
      g["crossOriginIsolated"] = true;
      let computeCrashFn: ((msg: string) => void) | undefined;
      using sabPoolSession = createTrainerSession({
        wasmBytes,
        workerCount: 2,
        maxFrames: n,
        preferWebGpu: false,
        createWorker(role) {
          if (role === "coordinator") {
            const pair: WorkerLike = {
              onmessage: null,
              onerror: null,
              postMessage(rawMsg: unknown) {
                const m = rawMsg as { type: string; jobId?: number };
                queueMicrotask(() => {
                  if (m.type === "init") {
                    pair.onmessage?.({ data: { type: "ready", webgpuAvailable: false } });
                  } else if (m.type === "solve-batch") {
                    pair.onmessage?.({
                      data: {
                        type: "solve-batch-done",
                        jobId: m.jobId,
                        output: {
                          runtimeDnamBytes: new Uint8Array([1, 2]),
                          projBytes: new Uint8Array([3, 4]),
                        },
                      },
                    });
                  }
                });
              },
              terminate() {},
            };
            return pair;
          }
          const cwPair: WorkerLike = {
            onmessage: null,
            onerror: null,
            postMessage() {
              queueMicrotask(() => {
                cwPair.onmessage?.({ data: { type: "ready" } });
              });
            },
            terminate() {},
          };
          computeCrashFn = (msg: string) => cwPair.onerror?.({ message: msg });
          return cwPair;
        },
      });
      const sabDiag = await sabPoolSession.initialize();
      expect((await sabPoolSession.initialize()).sharedArrayBufferActive).toBe(true);
      expect(sabDiag.activeBackend).toBe("WASM SIMD128 Worker (SharedArrayBuffer)");
      expect(sabDiag.computeWorkerCount).toBe(2);
      expect(sabPoolSession.sharedDnprWords).toBeDefined();

      const solvedMock = await sabPoolSession.solveBatch(
        { sampleRateHz: 48_000, fastMode: true, stems: [] },
        new Float32Array(0),
      );
      expect(solvedMock.runtimeDnamBytes).toEqual(new Uint8Array([1, 2]));
      const pendingAbort = sabPoolSession.runStageA(dry, dry, wet, wet, 48_000);
      sabPoolSession.abort();
      await expect(pendingAbort).rejects.toThrow("Trainer job aborted");
      computeCrashFn?.("Compute worker failure");
      expect(sabPoolSession.getTelemetry().crashRespawnCount).toBe(1);
    } finally {
      g["crossOriginIsolated"] = prevCoi;
    }

    // Fallback Stage A and error paths in fallback mode
    const fbSession = createTrainerSession({
      forceInProcessFallback: true,
      wasmLoadOptions: { bytes: wasmBytes },
      preferWebGpu: false,
    });
    const fbStageA = await fbSession.runStageA(dry, dry, wet, wet, 48_000);
    expect(fbStageA.crossoverHz).toBeGreaterThan(0);
    unsubTel();
    unsubProg();
    fbSession[Symbol.dispose]();
    fbSession.dispose();

    // Worker init error propagation (coordinator + compute error messages)
    const errSessionCoord = createTrainerSession({
      wasmBytes,
      preferSharedMemory: false,
      createWorker() {
        const w: WorkerLike = {
          onmessage: null,
          onerror: null,
          postMessage() {
            queueMicrotask(() => w.onmessage?.({ data: { type: "error", message: "coord fail" } }));
          },
          terminate() {},
        };
        return w;
      },
    });
    await expect(errSessionCoord.initialize()).rejects.toThrow("coord fail");
    errSessionCoord.dispose();

    const prevCoi2 = g["crossOriginIsolated"];
    try {
      g["crossOriginIsolated"] = true;
      const errSessionCompute = createTrainerSession({
        wasmBytes,
        workerCount: 1,
        createWorker(role) {
          const w: WorkerLike = {
            onmessage: null,
            onerror: null,
            postMessage() {
              queueMicrotask(() =>
                w.onmessage?.(
                  role === "coordinator"
                    ? { data: { type: "ready" } }
                    : { data: { type: "error", message: "compute fail" } },
                ),
              );
            },
            terminate() {},
          };
          return w;
        },
      });
      await expect(errSessionCompute.initialize()).rejects.toThrow("compute fail");
      errSessionCompute.dispose();
    } finally {
      g["crossOriginIsolated"] = prevCoi2;
    }
  });

  it("recovers cleanly from WebAssembly.RuntimeError traps without double-trapping in resetBusy", async () => {
    const wasmBytes = readWorkerTrainerWasmBytes();
    const fresh = await instantiateWorkerTrainerWasm({ bytes: wasmBytes });

    // Create a poisoned WorkerTrainerWasm whose solve_batch and reset_busy both trap.
    const poisonedExports = {
      ...fresh.exports,
      dnam_wasm_alloc: fresh.exports.dnam_wasm_alloc.bind(fresh.exports),
      dnam_wasm_dealloc: fresh.exports.dnam_wasm_dealloc.bind(fresh.exports),
      dnam_wasm_trainer_solve_batch(): number {
        throw new WebAssembly.RuntimeError("memory access out of bounds");
      },
      dnam_wasm_trainer_eval_dnam_bin_loss(): number {
        throw new WebAssembly.RuntimeError("unreachable executed");
      },
      dnam_wasm_trainer_reset_busy(): void {
        throw new WebAssembly.RuntimeError("reset_busy stack corrupted");
      },
    };
    const poisonedWasm = new (
      fresh.constructor as {
        new (
          exports: typeof fresh.exports,
          memory: WebAssembly.Memory,
          module: WebAssembly.Module,
        ): typeof fresh;
      }
    )(poisonedExports, fresh.memory, fresh.module);

    // 1. WorkerTrainerWasm preserves original RuntimeError (not resetBusy trap) and marks poisoned
    expect(() =>
      poisonedWasm.solveBatch(
        { sampleRateHz: 48_000, fastMode: true, stems: [] },
        new Float32Array(4),
      ),
    ).toThrow("memory access out of bounds");
    expect(poisonedWasm.isPoisoned).toBe(true);

    // 2. CoordinatorWorkerHost posts error + poisoned=true even when resetBusy() would trap,
    //    and TrainerSession drops the poisoned worker (crashRespawnCount = 1) and recovers on respawn()
    let usePoisoned = true;
    using session = createTrainerSession({
      wasmBytes,
      preferSharedMemory: false,
      preferWebGpu: false,
      createWorker(role) {
        expect(role).toBe("coordinator");
        return createMockWorkerPair((scope) => {
          if (usePoisoned) {
            attachCoordinatorWorkerHost(scope, {
              wasm: poisonedWasm,
              webgpu: null,
              probe: undefined,
              sharedViews: undefined,
            });
            const origOnMessage = scope.onmessage;
            scope.onmessage = (ev) => {
              const d = ev.data as { type?: string };
              if (d.type === "init") {
                scope.postMessage({ type: "ready", abiVersion: 1, webgpuAvailable: false });
                return;
              }
              origOnMessage?.(ev);
            };
            usePoisoned = false;
          } else {
            attachCoordinatorWorkerHost(scope);
          }
        }).client;
      },
    });

    await session.initialize();
    await expect(
      session.solveBatch({ sampleRateHz: 48_000, fastMode: true, stems: [] }, new Float32Array(4)),
    ).rejects.toThrow("memory access out of bounds");
    expect(session.getTelemetry().crashRespawnCount).toBe(1);

    const respawned = await session.respawn();
    expect(respawned.activeBackend).toBe("WASM Single-Thread Fallback");
    const dry = new Float32Array(128);
    const wet = new Float32Array(128);
    for (let i = 0; i < 128; i += 1) {
      dry[i] = Math.sin(i * 0.05) * 0.2;
      wet[i] = (dry[i] ?? 0) * 0.8;
    }
    const stageA = await session.runStageA(dry, dry, wet, wet, 48_000);
    expect(stageA.dnamBinBytes.byteLength).toBeGreaterThan(0);

    // 3. ComputeWorkerHost catches RuntimeError without double-trapping in resetBusy
    const { client: computeTrapClient } = createMockWorkerPair((scope) =>
      attachComputeWorkerHost(scope, poisonedWasm),
    );
    const computeErr = await new Promise<{ type: string; poisoned?: boolean; message?: string }>(
      (resolveErr) => {
        computeTrapClient.onmessage = (ev) => {
          resolveErr(ev.data as { type: string; poisoned?: boolean; message?: string });
        };
        computeTrapClient.postMessage({
          type: "eval-batch",
          jobId: 7,
          sampleRateHz: 48_000,
          dryL: dry,
          dryR: dry,
          wetL: wet,
          wetR: wet,
          dbinList: [stageA.dnamBinBytes],
        });
      },
    );
    expect(computeErr.type).toBe("error");
    expect(computeErr.poisoned).toBe(true);
    expect(computeErr.message).toContain("unreachable executed");
  });
});
