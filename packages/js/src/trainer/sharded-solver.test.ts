/**
 * Unit and `0-ULP` multi-worker parity tests for `sharded-solver.ts`,
 * `drainSharedBoosterShards`, `drainSharedGraShards`, `executeBoosterShardStepInCoordinator`,
 * `executeGraShardsInCoordinator`, and `TrainerSession.{runBoosterShardStep, evalGraShards}`.
 */

import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { Worker as NodeWorker } from "node:worker_threads";
import { describe, expect, it } from "vitest";
import {
  attachComputeWorkerHost,
  drainSharedBoosterShards,
  drainSharedGraShards,
  runComputeWorkerAtomicsLoop,
  type WorkerPortLike,
} from "./compute-worker.js";
import {
  attachCoordinatorWorkerHost,
  executeBoosterShardStepInCoordinator,
  executeGraShardsInCoordinator,
} from "./coordinator-worker.js";
import { instantiateWorkerTrainerWasm } from "./cpu-fallback.js";
import { createTrainerSession } from "./session.js";
import {
  BOOSTER_SHARD_CHUNK_FRAMES,
  type BoosterShardItem,
  boosterGradLengthForTier,
  chunkStereoAudioForBooster,
  GRA_ADJ_DIM,
  GRA_MAX_XI,
  type GraShardItem,
  reduceMeanLossCanonical,
  reduceShardVectorsCanonical,
  sha256HexAsync,
} from "./sharded-solver.js";
import {
  createSharedArenaViews,
  POOL_CMD_RUN_BOOSTER_SHARDS,
  POOL_CMD_RUN_GRA_SHARDS,
  POOL_CMD_SHUTDOWN,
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
} from "./shared-progress.js";
import type { WorkerLike } from "./worker-pool.js";

function readWorkerTrainerWasmBytes(): Uint8Array {
  const mode = process.env["DNAM_BUILD_PROFILE"] === "release" ? "release" : "debug";
  const path = resolve(import.meta.dirname, `../../dist/wasm/${mode}/dnam_capture_worker.wasm`);
  return new Uint8Array(readFileSync(path));
}

function makeSyntheticStem(numFrames: number, seed: number): BoosterShardItem {
  const dryL = new Float32Array(numFrames);
  const dryR = new Float32Array(numFrames);
  const wetL = new Float32Array(numFrames);
  const wetR = new Float32Array(numFrames);
  for (let i = 0; i < numFrames; i += 1) {
    const t = i / 48_000;
    const xl = 0.28 * Math.sin(2 * Math.PI * (140 + seed * 31) * t + seed * 0.2);
    const xr = 0.25 * Math.cos(2 * Math.PI * (190 + seed * 23) * t + seed * 0.15);
    dryL[i] = xl;
    dryR[i] = xr;
    wetL[i] = Math.tanh(xl * (1.2 + seed * 0.03)) * 0.88;
    wetR[i] = Math.tanh(xr * (1.15 + seed * 0.02)) * 0.85;
  }
  return { dryL, dryR, wetL, wetR };
}

function createMockWorker(attachFn: (scope: WorkerPortLike) => void): WorkerLike {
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
  return client;
}

describe("trainer/sharded-solver deterministic 0-ULP parity", () => {
  it("computes exact tier gradient lengths, 16,384-frame chunking, canonical reduction, and SHA-256", async () => {
    expect(boosterGradLengthForTier(0)).toBe(6);
    expect(boosterGradLengthForTier(1)).toBe(10);
    expect(boosterGradLengthForTier(2)).toBe(18);
    expect(boosterGradLengthForTier(3)).toBe(34);

    const longAudio = makeSyntheticStem(BOOSTER_SHARD_CHUNK_FRAMES * 2 + 512, 1);
    const chunks = chunkStereoAudioForBooster(
      longAudio.dryL,
      longAudio.dryR,
      longAudio.wetL,
      longAudio.wetR,
    );
    expect(chunks.length).toBe(3);
    expect(chunks[0]?.dryL.length).toBe(BOOSTER_SHARD_CHUNK_FRAMES);
    expect(chunks[1]?.dryL.length).toBe(BOOSTER_SHARD_CHUNK_FRAMES);
    expect(chunks[2]?.dryL.length).toBe(512);

    expect(reduceMeanLossCanonical(new Float64Array(0))).toBe(0);
    expect(reduceShardVectorsCanonical([], 6)).toEqual(new Float64Array(6));
    expect(reduceShardVectorsCanonical([new Float64Array([1, 2])], 0).length).toBe(0);

    const hashA = await sha256HexAsync(new Uint8Array([0x44, 0x4e, 0x41, 0x4d]));
    const hashB = await sha256HexAsync(new Uint8Array([0x44, 0x4e, 0x41, 0x4d]));
    expect(hashA).toBe(hashB);
    expect(hashA.length).toBe(64);
  });

  it("matches 0-ULP across SAB draining vs single-worker vs fallback for Booster chunks and 32-stem GRA(u)", async () => {
    const wasmBytes = readWorkerTrainerWasmBytes();
    const wasmA = await instantiateWorkerTrainerWasm({ bytes: wasmBytes });
    const wasmB = await instantiateWorkerTrainerWasm({ bytes: wasmBytes });

    const initStem = makeSyntheticStem(512, 0);
    const stageA = wasmA.runStageA(
      initStem.dryL,
      initStem.dryR,
      initStem.wetL,
      initStem.wetR,
      48_000,
    );
    const baseDbin = stageA.dnamBinBytes;

    // 4 anchor + booster stems
    const boosterItems: BoosterShardItem[] = [0, 1, 2, 3].map((k) => makeSyntheticStem(256, k));
    const boosterSpec = {
      dbinBytes: baseDbin,
      tier: 1 as const,
      isStereo: true,
      chunkFrames: BOOSTER_SHARD_CHUNK_FRAMES,
      sampleRateHz: 48_000,
      stepSize: 1e-4,
      items: boosterItems,
    };

    // 1. Async fallback session (in-process)
    using fbSession = createTrainerSession({
      forceInProcessFallback: true,
      wasmLoadOptions: { bytes: wasmBytes },
      preferWebGpu: false,
    });
    const fbBooster = await fbSession.runBoosterShardStep(boosterSpec);
    expect(fbBooster.reducedGrads.length).toBe(boosterGradLengthForTier(1));
    expect(fbBooster.updatedDbinBytes.byteLength).toBe(baseDbin.byteLength);
    expect(fbBooster.dbinSha256Hex.length).toBe(64);

    // 2. Single-worker MessagePort coordinator session
    using singleWorkerSession = createTrainerSession({
      wasmBytes,
      preferSharedMemory: false,
      preferWebGpu: false,
      createWorker: () => createMockWorker(attachCoordinatorWorkerHost),
    });
    const swBooster = await singleWorkerSession.runBoosterShardStep(boosterSpec);
    expect(swBooster.dbinSha256Hex).toBe(fbBooster.dbinSha256Hex);
    expect(swBooster.updatedDbinBytes).toEqual(fbBooster.updatedDbinBytes);
    expect(
      new BigUint64Array(
        swBooster.reducedGrads.buffer,
        swBooster.reducedGrads.byteOffset,
        swBooster.reducedGrads.length,
      ),
    ).toEqual(
      new BigUint64Array(
        fbBooster.reducedGrads.buffer,
        fbBooster.reducedGrads.byteOffset,
        fbBooster.reducedGrads.length,
      ),
    );

    // 3. Direct SharedArrayBuffer shard draining across two independent WASM instances
    const g = globalThis as Record<string, unknown>;
    const prevCoi = g["crossOriginIsolated"];
    try {
      g["crossOriginIsolated"] = true;
      const totalFrames = boosterItems.reduce((acc, it) => acc + it.dryL.length, 0);
      const stride = 64 * 1024;
      const views = createSharedArenaViews(totalFrames, 36, stride);
      expect(views.buffer).toBeInstanceOf(SharedArrayBuffer);

      views.dbinLengths[0] = baseDbin.byteLength;
      views.dbinPayloads.set(baseDbin, 0);
      let cursor = 0;
      for (let t = 0; t < boosterItems.length; t += 1) {
        const it = boosterItems[t];
        if (!it) {
          continue;
        }
        views.shardAudioOffsets[t] = cursor;
        views.shardAudioLengths[t] = it.dryL.length;
        views.dryL.set(it.dryL, cursor);
        views.dryR.set(it.dryR, cursor);
        views.wetL.set(it.wetL, cursor);
        views.wetR.set(it.wetR, cursor);
        cursor += it.dryL.length;
      }

      const gradLen = boosterGradLengthForTier(1);
      const outStride = 1 + gradLen;
      Atomics.store(views.ctrl, POOL_CTRL_ABORT_FLAG, 0);
      Atomics.store(views.ctrl, POOL_CTRL_SAMPLE_RATE_HZ, 48_000);
      Atomics.store(views.ctrl, POOL_CTRL_NUM_FRAMES, totalFrames);
      Atomics.store(views.ctrl, POOL_CTRL_DBIN_STRIDE_BYTES, stride);
      Atomics.store(views.ctrl, POOL_CTRL_TIER, 1);
      Atomics.store(views.ctrl, POOL_CTRL_IS_STEREO, 1);
      Atomics.store(views.ctrl, POOL_CTRL_CHUNK_FRAMES, BOOSTER_SHARD_CHUNK_FRAMES);
      Atomics.store(views.ctrl, POOL_CTRL_SHARD_OUT_STRIDE, outStride);
      Atomics.store(views.ctrl, POOL_CTRL_NUM_TASKS, boosterItems.length);
      Atomics.store(views.ctrl, POOL_CTRL_TASK_CURSOR, 0);
      Atomics.store(views.ctrl, POOL_CTRL_COMPLETED_TASKS, 0);
      Atomics.store(views.ctrl, POOL_CTRL_FAILED_TASKS, 0);
      Atomics.store(views.ctrl, POOL_CTRL_COMMAND, POOL_CMD_RUN_BOOSTER_SHARDS);

      expect(drainSharedBoosterShards(wasmB, views)).toBe(boosterItems.length);
      const sabGradVecs: Float64Array[] = [];
      for (let t = 0; t < boosterItems.length; t += 1) {
        const base = t * outStride;
        sabGradVecs.push(views.shardOut.slice(base + 1, base + 1 + gradLen));
      }
      const sabReduced = reduceShardVectorsCanonical(sabGradVecs, gradLen);
      const sabUpdated = wasmB.applyCanonicalStep({
        dbinBytes: baseDbin,
        tier: 1,
        isStereo: true,
        stepSize: 1e-4,
        reducedGrads: sabReduced,
      });
      expect(await sha256HexAsync(sabUpdated)).toBe(fbBooster.dbinSha256Hex);

      // 4. 32-stem GRA(u) stationary adjoint parity across fallback, single-worker, and SAB drain
      const graItems: GraShardItem[] = Array.from({ length: 32 }, (_, idx) => {
        const stem = makeSyntheticStem(64, idx + 10);
        const xi = new Float64Array([1.0, (idx - 16) / 16, Math.sin(idx * 0.25), 0.1 * (idx % 4)]);
        return { xi, ...stem };
      });
      const graSpec = {
        dbinBytes: baseDbin,
        tier: 1 as const,
        isStereo: true,
        sampleRateHz: 48_000,
        items: graItems,
      };
      const fbGra = await fbSession.evalGraShards(graSpec);
      const swGra = await singleWorkerSession.evalGraShards(graSpec);
      expect(fbGra.reducedAdjGra81.length).toBe(GRA_ADJ_DIM);
      expect(
        new BigUint64Array(
          swGra.reducedAdjGra81.buffer,
          swGra.reducedAdjGra81.byteOffset,
          GRA_ADJ_DIM,
        ),
      ).toEqual(
        new BigUint64Array(
          fbGra.reducedAdjGra81.buffer,
          fbGra.reducedAdjGra81.byteOffset,
          GRA_ADJ_DIM,
        ),
      );

      // Drain 32-stem GRA shards through SAB views
      const graTotalFrames = graItems.reduce((acc, it) => acc + it.dryL.length, 0);
      const graViews = createSharedArenaViews(graTotalFrames, 36, stride);
      graViews.dbinLengths[0] = baseDbin.byteLength;
      graViews.dbinPayloads.set(baseDbin, 0);
      let graCur = 0;
      for (let t = 0; t < graItems.length; t += 1) {
        const it = graItems[t];
        if (!it) {
          continue;
        }
        graViews.shardAudioOffsets[t] = graCur;
        graViews.shardAudioLengths[t] = it.dryL.length;
        graViews.dryL.set(it.dryL, graCur);
        graViews.dryR.set(it.dryR, graCur);
        graViews.wetL.set(it.wetL, graCur);
        graViews.wetR.set(it.wetR, graCur);
        graViews.shardXiLengths[t] = it.xi.length;
        graViews.shardXiPayloads.set(it.xi, t * GRA_MAX_XI);
        graCur += it.dryL.length;
      }
      const graOutStride = 1 + GRA_ADJ_DIM;
      Atomics.store(graViews.ctrl, POOL_CTRL_ABORT_FLAG, 0);
      Atomics.store(graViews.ctrl, POOL_CTRL_SAMPLE_RATE_HZ, 48_000);
      Atomics.store(graViews.ctrl, POOL_CTRL_NUM_FRAMES, graTotalFrames);
      Atomics.store(graViews.ctrl, POOL_CTRL_DBIN_STRIDE_BYTES, stride);
      Atomics.store(graViews.ctrl, POOL_CTRL_TIER, 1);
      Atomics.store(graViews.ctrl, POOL_CTRL_IS_STEREO, 1);
      Atomics.store(graViews.ctrl, POOL_CTRL_SHARD_OUT_STRIDE, graOutStride);
      Atomics.store(graViews.ctrl, POOL_CTRL_NUM_TASKS, graItems.length);
      Atomics.store(graViews.ctrl, POOL_CTRL_TASK_CURSOR, 0);
      Atomics.store(graViews.ctrl, POOL_CTRL_COMPLETED_TASKS, 0);
      Atomics.store(graViews.ctrl, POOL_CTRL_FAILED_TASKS, 0);
      Atomics.store(graViews.ctrl, POOL_CTRL_COMMAND, POOL_CMD_RUN_GRA_SHARDS);

      expect(drainSharedGraShards(wasmB, graViews)).toBe(32);
      const sabAdjVecs: Float64Array[] = [];
      for (let t = 0; t < 32; t += 1) {
        const base = t * graOutStride;
        sabAdjVecs.push(graViews.shardOut.slice(base + 1, base + 1 + GRA_ADJ_DIM));
      }
      const sabReducedGra = reduceShardVectorsCanonical(sabAdjVecs, GRA_ADJ_DIM);
      expect(new BigUint64Array(sabReducedGra.buffer, 0, GRA_ADJ_DIM)).toEqual(
        new BigUint64Array(fbGra.reducedAdjGra81.buffer, 0, GRA_ADJ_DIM),
      );
    } finally {
      g["crossOriginIsolated"] = prevCoi;
    }
  });

  it("covers structured-clone compute shard messages, error paths, and abort handling", async () => {
    const wasmBytes = readWorkerTrainerWasmBytes();
    const wasm = await instantiateWorkerTrainerWasm({ bytes: wasmBytes });
    const stem = makeSyntheticStem(128, 3);
    const stageA = wasm.runStageA(stem.dryL, stem.dryR, stem.wetL, stem.wetR, 48_000);

    // 1. Compute worker direct structured-clone eval-booster-shards & eval-gra-shards
    const compute = createMockWorker(attachComputeWorkerHost);
    const initReady = new Promise<void>((resolveReady) => {
      compute.onmessage = (ev) => {
        if ((ev.data as { type: string }).type === "ready") {
          resolveReady();
        }
      };
    });
    compute.postMessage({ type: "init", workerIndex: 0, wasmBytes });
    await initReady;

    const boosterResp = await new Promise<{ type: string; results?: readonly unknown[] }>(
      (resolveDone) => {
        compute.onmessage = (ev) =>
          resolveDone(ev.data as { type: string; results?: readonly unknown[] });
        compute.postMessage({
          type: "eval-booster-shards",
          jobId: 10,
          dbinBytes: stageA.dnamBinBytes,
          tier: 0,
          isStereo: false,
          chunkFrames: BOOSTER_SHARD_CHUNK_FRAMES,
          sampleRateHz: 48_000,
          items: [stem],
        });
      },
    );
    expect(boosterResp.type).toBe("eval-booster-shards-done");
    expect(boosterResp.results?.length).toBe(1);

    const graResp = await new Promise<{ type: string; results?: readonly unknown[] }>(
      (resolveDone) => {
        compute.onmessage = (ev) =>
          resolveDone(ev.data as { type: string; results?: readonly unknown[] });
        compute.postMessage({
          type: "eval-gra-shards",
          jobId: 11,
          dbinBytes: stageA.dnamBinBytes,
          tier: 0,
          isStereo: false,
          sampleRateHz: 48_000,
          items: [{ xi: new Float64Array([1.0, 0.25]), ...stem }],
        });
      },
    );
    expect(graResp.type).toBe("eval-gra-shards-done");
    expect(graResp.results?.length).toBe(1);

    // 2. Uninitialized compute worker shard error paths
    const uninit = createMockWorker(attachComputeWorkerHost);
    const uninitBoosterErr = await new Promise<string>((resolveErr) => {
      uninit.onmessage = (ev) => resolveErr(String((ev.data as { message?: string }).message));
      uninit.postMessage({
        type: "eval-booster-shards",
        jobId: 1,
        dbinBytes: new Uint8Array(0),
        tier: 0,
        isStereo: false,
        chunkFrames: 1024,
        sampleRateHz: 48_000,
        items: [],
      });
    });
    expect(uninitBoosterErr).toContain("before init");

    const uninitGraErr = await new Promise<string>((resolveErr) => {
      uninit.onmessage = (ev) => resolveErr(String((ev.data as { message?: string }).message));
      uninit.postMessage({
        type: "eval-gra-shards",
        jobId: 2,
        dbinBytes: new Uint8Array(0),
        tier: 0,
        isStereo: false,
        sampleRateHz: 48_000,
        items: [],
      });
    });
    expect(uninitGraErr).toContain("before init");

    // 3. Coordinator uninitialized error + drainShared invalid-payload / abort edge cases
    await expect(
      executeBoosterShardStepInCoordinator(
        { wasm: undefined, webgpu: null, probe: undefined, sharedViews: undefined },
        {
          dbinBytes: stageA.dnamBinBytes,
          tier: 0,
          isStereo: false,
          sampleRateHz: 48_000,
          stepSize: 1e-4,
          items: [],
        },
      ),
    ).rejects.toThrow("not initialized");
    expect(() =>
      executeGraShardsInCoordinator(
        { wasm: undefined, webgpu: null, probe: undefined, sharedViews: undefined },
        {
          dbinBytes: stageA.dnamBinBytes,
          tier: 0,
          isStereo: false,
          sampleRateHz: 48_000,
          items: [],
        },
      ),
    ).toThrow("not initialized");

    const badViews = createSharedArenaViews(64, 2, 64);
    expect(drainSharedBoosterShards(wasm, badViews)).toBe(0);
    expect(drainSharedGraShards(wasm, badViews)).toBe(0);
    badViews.dbinLengths[0] = 4;
    badViews.dbinPayloads.set([1, 2, 3, 4], 0);
    Atomics.store(badViews.ctrl, POOL_CTRL_NUM_TASKS, 1);
    Atomics.store(badViews.ctrl, POOL_CTRL_SHARD_OUT_STRIDE, 10);
    Atomics.store(badViews.ctrl, POOL_CTRL_TASK_CURSOR, 0);
    Atomics.store(badViews.ctrl, POOL_CTRL_COMPLETED_TASKS, 0);
    expect(drainSharedBoosterShards(wasm, badViews)).toBe(0);
    expect(Number.isNaN(badViews.shardOut[0])).toBe(true);

    Atomics.store(badViews.ctrl, POOL_CTRL_TASK_CURSOR, 0);
    Atomics.store(badViews.ctrl, POOL_CTRL_COMPLETED_TASKS, 0);
    expect(drainSharedGraShards(wasm, badViews)).toBe(0);
    expect(Number.isNaN(badViews.shardOut[0])).toBe(true);

    Atomics.store(badViews.ctrl, POOL_CTRL_ABORT_FLAG, 1);
    Atomics.store(badViews.ctrl, POOL_CTRL_TASK_CURSOR, 0);
    expect(drainSharedBoosterShards(wasm, badViews)).toBe(0);
    expect(drainSharedGraShards(wasm, badViews)).toBe(0);
  });

  it("covers Coordinator SAB shard dispatch, failed-task errors, abort break, and Compute Atomics shard loop", async () => {
    const wasmBytes = readWorkerTrainerWasmBytes();
    const wasm = await instantiateWorkerTrainerWasm({ bytes: wasmBytes });
    const stem0 = makeSyntheticStem(128, 1);
    const stem1 = makeSyntheticStem(128, 2);
    const stageA = wasm.runStageA(stem0.dryL, stem0.dryR, stem0.wetL, stem0.wetR, 48_000);
    const baseDbin = stageA.dnamBinBytes;

    const g = globalThis as Record<string, unknown>;
    const prevCoi = g["crossOriginIsolated"];
    try {
      g["crossOriginIsolated"] = true;
      const sabViews = createSharedArenaViews(512, 4, 64 * 1024);
      expect(sabViews.buffer).toBeInstanceOf(SharedArrayBuffer);

      // 1. Coordinator SAB booster dispatch completed by a background NodeWorker
      const boosterNotifier = new NodeWorker(
        `const { workerData } = require("node:worker_threads");
         const ctrl = new Int32Array(workerData);
         const poll = setInterval(() => {
           if (Atomics.load(ctrl, ${POOL_CTRL_COMMAND}) === ${POOL_CMD_RUN_BOOSTER_SHARDS}) {
             clearInterval(poll);
             Atomics.store(ctrl, ${POOL_CTRL_COMPLETED_TASKS}, 2);
             Atomics.add(ctrl, ${POOL_CTRL_DONE_NOTIFY}, 1);
             Atomics.notify(ctrl, ${POOL_CTRL_DONE_NOTIFY});
           }
         }, 2);`,
        { eval: true, workerData: sabViews.buffer },
      );
      const sabBooster = await executeBoosterShardStepInCoordinator(
        { wasm, webgpu: null, probe: undefined, sharedViews: sabViews },
        {
          dbinBytes: baseDbin,
          tier: 0,
          isStereo: true,
          sampleRateHz: 48_000,
          stepSize: 1e-4,
          items: [stem0, stem1],
        },
      );
      await boosterNotifier.terminate();
      expect(sabBooster.perItemLosses.length).toBe(2);
      expect(sabBooster.dbinSha256Hex.length).toBe(64);

      // 2. Coordinator SAB GRA dispatch completed by a background NodeWorker
      const graNotifier = new NodeWorker(
        `const { workerData } = require("node:worker_threads");
         const ctrl = new Int32Array(workerData);
         const poll = setInterval(() => {
           if (Atomics.load(ctrl, ${POOL_CTRL_COMMAND}) === ${POOL_CMD_RUN_GRA_SHARDS}) {
             clearInterval(poll);
             Atomics.store(ctrl, ${POOL_CTRL_COMPLETED_TASKS}, 2);
             Atomics.add(ctrl, ${POOL_CTRL_DONE_NOTIFY}, 1);
             Atomics.notify(ctrl, ${POOL_CTRL_DONE_NOTIFY});
           }
         }, 2);`,
        { eval: true, workerData: sabViews.buffer },
      );
      const sabGra = executeGraShardsInCoordinator(
        { wasm, webgpu: null, probe: undefined, sharedViews: sabViews },
        {
          dbinBytes: baseDbin,
          tier: 0,
          isStereo: true,
          sampleRateHz: 48_000,
          items: [
            { xi: new Float64Array([1.0, 0.25]), ...stem0 },
            { xi: new Float64Array([1.0, -0.25]), ...stem1 },
          ],
        },
      );
      await graNotifier.terminate();
      expect(sabGra.reducedAdjGra81.length).toBe(GRA_ADJ_DIM);

      // 3. Coordinator SAB abort-flag break + failed-task throw
      const failNotifier = new NodeWorker(
        `const { workerData } = require("node:worker_threads");
         const ctrl = new Int32Array(workerData);
         const poll = setInterval(() => {
           if (Atomics.load(ctrl, ${POOL_CTRL_COMMAND}) === ${POOL_CMD_RUN_GRA_SHARDS}) {
             clearInterval(poll);
             Atomics.store(ctrl, ${POOL_CTRL_FAILED_TASKS}, 1);
             Atomics.store(ctrl, ${POOL_CTRL_ABORT_FLAG}, 1);
             Atomics.add(ctrl, ${POOL_CTRL_DONE_NOTIFY}, 1);
             Atomics.notify(ctrl, ${POOL_CTRL_DONE_NOTIFY});
           }
         }, 2);`,
        { eval: true, workerData: sabViews.buffer },
      );
      expect(() =>
        executeGraShardsInCoordinator(
          { wasm, webgpu: null, probe: undefined, sharedViews: sabViews },
          {
            dbinBytes: baseDbin,
            tier: 0,
            isStereo: false,
            sampleRateHz: 48_000,
            items: [{ xi: new Float64Array([1.0]), ...stem0 }],
          },
        ),
      ).toThrow(/failed task/);
      await failNotifier.terminate();

      // 4. Compute worker Atomics loop dispatching BOOSTER -> GRA -> SHUTDOWN commands
      const loopViews = createSharedArenaViews(256, 2, 64 * 1024);
      loopViews.dbinLengths[0] = baseDbin.byteLength;
      loopViews.dbinPayloads.set(baseDbin, 0);
      loopViews.shardAudioOffsets[0] = 0;
      loopViews.shardAudioLengths[0] = stem0.dryL.length;
      loopViews.dryL.set(stem0.dryL, 0);
      loopViews.dryR.set(stem0.dryR, 0);
      loopViews.wetL.set(stem0.wetL, 0);
      loopViews.wetR.set(stem0.wetR, 0);
      loopViews.shardXiLengths[0] = 2;
      loopViews.shardXiPayloads.set([1.0, 0.2], 0);
      Atomics.store(loopViews.ctrl, POOL_CTRL_ABORT_FLAG, 0);
      Atomics.store(loopViews.ctrl, POOL_CTRL_SAMPLE_RATE_HZ, 48_000);
      Atomics.store(loopViews.ctrl, POOL_CTRL_TIER, 0);
      Atomics.store(loopViews.ctrl, POOL_CTRL_IS_STEREO, 0);
      Atomics.store(loopViews.ctrl, POOL_CTRL_CHUNK_FRAMES, BOOSTER_SHARD_CHUNK_FRAMES);
      Atomics.store(loopViews.ctrl, POOL_CTRL_SHARD_OUT_STRIDE, 1 + GRA_ADJ_DIM);
      Atomics.store(loopViews.ctrl, POOL_CTRL_NUM_TASKS, 1);
      Atomics.store(loopViews.ctrl, POOL_CTRL_TASK_CURSOR, 0);
      Atomics.store(loopViews.ctrl, POOL_CTRL_COMPLETED_TASKS, 0);
      Atomics.store(loopViews.ctrl, POOL_CTRL_COMMAND, POOL_CMD_RUN_BOOSTER_SHARDS);

      const driverWorker = new NodeWorker(
        `const { workerData } = require("node:worker_threads");
         const ctrl = new Int32Array(workerData);
         const waitDone = (nextFn) => {
           const poll = setInterval(() => {
             if (Atomics.load(ctrl, ${POOL_CTRL_COMPLETED_TASKS}) >= 1) {
               clearInterval(poll);
               nextFn();
             }
           }, 2);
         };
         waitDone(() => {
           Atomics.store(ctrl, ${POOL_CTRL_TASK_CURSOR}, 0);
           Atomics.store(ctrl, ${POOL_CTRL_COMPLETED_TASKS}, 0);
           Atomics.store(ctrl, ${POOL_CTRL_COMMAND}, ${POOL_CMD_RUN_GRA_SHARDS});
           Atomics.add(ctrl, ${POOL_CTRL_WAKE_EPOCH}, 1);
           Atomics.notify(ctrl, ${POOL_CTRL_WAKE_EPOCH});
           waitDone(() => {
             Atomics.store(ctrl, ${POOL_CTRL_COMMAND}, ${POOL_CMD_SHUTDOWN});
             Atomics.add(ctrl, ${POOL_CTRL_WAKE_EPOCH}, 1);
             Atomics.notify(ctrl, ${POOL_CTRL_WAKE_EPOCH});
           });
         });`,
        { eval: true, workerData: loopViews.buffer },
      );
      runComputeWorkerAtomicsLoop(wasm, loopViews);
      await driverWorker.terminate();
      expect(Atomics.load(loopViews.ctrl, POOL_CTRL_COMMAND)).toBe(POOL_CMD_SHUTDOWN);
    } finally {
      g["crossOriginIsolated"] = prevCoi;
    }
  });
});
