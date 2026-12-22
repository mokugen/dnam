/**
 * Unit and `0-ULP` multi-worker parity tests for `sharded-solver.ts`,
 * `drainSharedBoosterShards`, `drainSharedAfarsShards`, `executeBoosterShardStepInCoordinator`,
 * `executeAfarsSettingShardsInCoordinator`, and `TrainerSession.{runBoosterShardStep, runAfarsSettingShards}`.
 */

import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { Worker as NodeWorker } from "node:worker_threads";
import { describe, expect, it } from "vitest";
import {
  attachComputeWorkerHost,
  drainSharedAfarsShards,
  drainSharedBoosterShards,
  runComputeWorkerAtomicsLoop,
  type WorkerPortLike,
} from "./compute-worker.js";
import {
  attachCoordinatorWorkerHost,
  executeAfarsSettingShardsInCoordinator,
  executeBoosterShardStepInCoordinator,
} from "./coordinator-worker.js";
import { instantiateWorkerTrainerWasm } from "./cpu-fallback.js";
import { createTrainerSession } from "./session.js";
import {
  AFARS_CTLC_WIRE_BYTES,
  AFARS_MAX_CONTROLS,
  AFARS_SHARD_FLAG_REFERENCE_PIVOT,
  type AfarsSettingShardItem,
  BOOSTER_SHARD_CHUNK_FRAMES,
  type BoosterShardItem,
  boosterGradLengthForTier,
  chunkStereoAudioForBooster,
  encodeAfarsShardFlags,
  isValidPackedCtlcBytes,
  packCtlcCapsulesCanonical,
  readCtlcCapsuleUattLoss,
  reduceMeanLossCanonical,
  reduceShardVectorsCanonical,
  sha256HexAsync,
} from "./sharded-solver.js";
import {
  createSharedArenaViews,
  POOL_CMD_RUN_AFARS_SHARDS,
  POOL_CMD_RUN_BOOSTER_SHARDS,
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
  it("computes exact tier gradient lengths, 16,384-frame chunking, CTLC helpers, and SHA-256", async () => {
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

    // Multi-record W_s >= 1 CTLC validation (`byteLength >= 7104 && byteLength % 7104 === 0`)
    expect(isValidPackedCtlcBytes(new Uint8Array(0))).toBe(false);
    expect(isValidPackedCtlcBytes(new Uint8Array(64))).toBe(false);
    expect(isValidPackedCtlcBytes(new Uint8Array(AFARS_CTLC_WIRE_BYTES))).toBe(true);
    expect(isValidPackedCtlcBytes(new Uint8Array(AFARS_CTLC_WIRE_BYTES * 5))).toBe(true);
    expect(isValidPackedCtlcBytes(new Uint8Array(AFARS_CTLC_WIRE_BYTES + 64))).toBe(false);
    expect(Number.isNaN(readCtlcCapsuleUattLoss(new Uint8Array(64)))).toBe(true);
    expect(AFARS_SHARD_FLAG_REFERENCE_PIVOT).toBe(1);
    expect(
      encodeAfarsShardFlags({ isReferencePivot: true, isSweep: true, isSwitchFlip: true }),
    ).toBe(7);

    const hashA = await sha256HexAsync(new Uint8Array([0x44, 0x4e, 0x41, 0x4d]));
    const hashB = await sha256HexAsync(new Uint8Array([0x44, 0x4e, 0x41, 0x4d]));
    expect(hashA).toBe(hashB);
    expect(hashA.length).toBe(64);
  });

  it("matches 0-ULP across SAB draining vs single-worker vs fallback for Booster and AFARS homotopy shards", async () => {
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
      const views = createSharedArenaViews(totalFrames, 16, stride);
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

      // 4. Independent per-setting P = 0 AFARS homotopy parity across fallback, single-worker, and SAB drain
      const uGrid = [0.0, -1.0, -0.5, 0.5, 1.0, 0.25];
      const afarsItems: AfarsSettingShardItem[] = uGrid.map((uVal, idx) => ({
        stemIndex: idx,
        isReferencePivot: idx === 0,
        uNorm: new Float32Array([uVal]),
        ...makeSyntheticStem(256, idx + 10),
      }));
      const afarsSpec = {
        dbinBytes: baseDbin,
        tier: 0 as const,
        isStereo: true,
        sampleRateHz: 48_000,
        numControls: 1,
        maxIters: 2,
        items: afarsItems,
      };
      const fbAfars = await fbSession.runAfarsSettingShards(afarsSpec);
      const swAfars = await singleWorkerSession.runAfarsSettingShards(afarsSpec);
      expect(isValidPackedCtlcBytes(fbAfars.packedCtlcBytes)).toBe(true);
      expect(fbAfars.packedCtlcBytes.byteLength).toBe(afarsItems.length * AFARS_CTLC_WIRE_BYTES);
      expect(swAfars.dbinSha256Hex).toBe(fbAfars.dbinSha256Hex);
      expect(swAfars.packedCtlcBytes).toEqual(fbAfars.packedCtlcBytes);
      expect(swAfars.updatedDbinBytes).toEqual(fbAfars.updatedDbinBytes);

      // Drain per-setting AFARS homotopy shards through SAB views
      const afarsTotalFrames = afarsItems.reduce((acc, it) => acc + it.dryL.length, 0);
      const afarsViews = createSharedArenaViews(afarsTotalFrames, 12, stride);
      afarsViews.dbinLengths[0] = baseDbin.byteLength;
      afarsViews.dbinPayloads.set(baseDbin, 0);
      let afarsCur = 0;
      for (let t = 0; t < afarsItems.length; t += 1) {
        const it = afarsItems[t];
        if (!it) {
          continue;
        }
        afarsViews.shardAudioOffsets[t] = afarsCur;
        afarsViews.shardAudioLengths[t] = it.dryL.length;
        afarsViews.dryL.set(it.dryL, afarsCur);
        afarsViews.dryR.set(it.dryR, afarsCur);
        afarsViews.wetL.set(it.wetL, afarsCur);
        afarsViews.wetR.set(it.wetR, afarsCur);
        const flags = encodeAfarsShardFlags(it);
        afarsViews.shardStemMeta[t] = ((it.stemIndex & 0xffff) | ((flags & 0xffff) << 16)) >>> 0;
        afarsViews.shardUNorm.set(it.uNorm, t * AFARS_MAX_CONTROLS);
        afarsCur += it.dryL.length;
      }
      Atomics.store(afarsViews.ctrl, POOL_CTRL_ABORT_FLAG, 0);
      Atomics.store(afarsViews.ctrl, POOL_CTRL_SAMPLE_RATE_HZ, 48_000);
      Atomics.store(afarsViews.ctrl, POOL_CTRL_NUM_FRAMES, afarsTotalFrames);
      Atomics.store(afarsViews.ctrl, POOL_CTRL_DBIN_STRIDE_BYTES, stride);
      Atomics.store(afarsViews.ctrl, POOL_CTRL_TIER, 0);
      Atomics.store(afarsViews.ctrl, POOL_CTRL_IS_STEREO, 1);
      Atomics.store(afarsViews.ctrl, POOL_CTRL_AFARS_MAX_ITERS, 2);
      Atomics.store(afarsViews.ctrl, POOL_CTRL_AFARS_NUM_CONTROLS, 1);
      Atomics.store(afarsViews.ctrl, POOL_CTRL_AFARS_NUM_TARGETS, 0);
      Atomics.store(afarsViews.ctrl, POOL_CTRL_NUM_TASKS, afarsItems.length);
      Atomics.store(afarsViews.ctrl, POOL_CTRL_TASK_CURSOR, 0);
      Atomics.store(afarsViews.ctrl, POOL_CTRL_COMPLETED_TASKS, 0);
      Atomics.store(afarsViews.ctrl, POOL_CTRL_FAILED_TASKS, 0);
      Atomics.store(afarsViews.ctrl, POOL_CTRL_COMMAND, POOL_CMD_RUN_AFARS_SHARDS);

      expect(drainSharedAfarsShards(wasmB, afarsViews)).toBe(afarsItems.length);
      const sabCapsules: Uint8Array[] = [];
      for (let t = 0; t < afarsItems.length; t += 1) {
        const base = t * AFARS_CTLC_WIRE_BYTES;
        sabCapsules.push(afarsViews.shardCtlcOut.slice(base, base + AFARS_CTLC_WIRE_BYTES));
      }
      const sabPackedCtlc = packCtlcCapsulesCanonical(sabCapsules);
      expect(sabPackedCtlc).toEqual(fbAfars.packedCtlcBytes);
      const sabAssembledDbin = wasmB.assembleAfarsFromCtlc({
        dbinBytes: baseDbin,
        tier: 0,
        numControls: 1,
        switchCtrlMask: 0,
        packedCtlcBytes: sabPackedCtlc,
      });
      expect(await sha256HexAsync(sabAssembledDbin)).toBe(fbAfars.dbinSha256Hex);
    } finally {
      g["crossOriginIsolated"] = prevCoi;
    }
  });

  it("covers structured-clone compute shard messages, error paths, and abort handling", async () => {
    const wasmBytes = readWorkerTrainerWasmBytes();
    const wasm = await instantiateWorkerTrainerWasm({ bytes: wasmBytes });
    const stem = makeSyntheticStem(256, 3);
    const stageA = wasm.runStageA(stem.dryL, stem.dryR, stem.wetL, stem.wetR, 48_000);

    // 1. Compute worker direct structured-clone eval-booster-shards & eval-afars-shards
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

    const afarsResp = await new Promise<{
      type: string;
      results?: readonly { loss: number; ctlcBytes: Uint8Array }[];
    }>((resolveDone) => {
      compute.onmessage = (ev) =>
        resolveDone(
          ev.data as {
            type: string;
            results?: readonly { loss: number; ctlcBytes: Uint8Array }[];
          },
        );
      compute.postMessage({
        type: "eval-afars-shards",
        jobId: 11,
        dbinBytes: stageA.dnamBinBytes,
        tier: 0,
        isStereo: false,
        sampleRateHz: 48_000,
        numControls: 1,
        maxIters: 2,
        items: [{ stemIndex: 0, isReferencePivot: true, uNorm: new Float32Array([0.0]), ...stem }],
      });
    });
    expect(afarsResp.type).toBe("eval-afars-shards-done");
    expect(afarsResp.results?.length).toBe(1);
    expect(afarsResp.results?.[0]?.ctlcBytes.byteLength).toBe(AFARS_CTLC_WIRE_BYTES);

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

    const uninitAfarsErr = await new Promise<string>((resolveErr) => {
      uninit.onmessage = (ev) => resolveErr(String((ev.data as { message?: string }).message));
      uninit.postMessage({
        type: "eval-afars-shards",
        jobId: 2,
        dbinBytes: new Uint8Array(0),
        tier: 0,
        isStereo: false,
        sampleRateHz: 48_000,
        numControls: 1,
        maxIters: 2,
        items: [],
      });
    });
    expect(uninitAfarsErr).toContain("before init");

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
    await expect(
      executeAfarsSettingShardsInCoordinator(
        { wasm: undefined, webgpu: null, probe: undefined, sharedViews: undefined },
        {
          dbinBytes: stageA.dnamBinBytes,
          tier: 0,
          isStereo: false,
          sampleRateHz: 48_000,
          items: [],
        },
      ),
    ).rejects.toThrow("not initialized");

    const badViews = createSharedArenaViews(64, 2, 64);
    expect(drainSharedBoosterShards(wasm, badViews)).toBe(0);
    expect(drainSharedAfarsShards(wasm, badViews)).toBe(0);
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
    expect(drainSharedAfarsShards(wasm, badViews)).toBe(0);
    expect(Number.isNaN(badViews.results[0])).toBe(true);

    Atomics.store(badViews.ctrl, POOL_CTRL_ABORT_FLAG, 1);
    Atomics.store(badViews.ctrl, POOL_CTRL_TASK_CURSOR, 0);
    expect(drainSharedBoosterShards(wasm, badViews)).toBe(0);
    expect(drainSharedAfarsShards(wasm, badViews)).toBe(0);
  });

  it("covers Coordinator SAB shard dispatch, failed-task errors, abort break, and Compute Atomics shard loop", async () => {
    const wasmBytes = readWorkerTrainerWasmBytes();
    const wasm = await instantiateWorkerTrainerWasm({ bytes: wasmBytes });
    const stem0 = makeSyntheticStem(256, 1);
    const stem1 = makeSyntheticStem(256, 2);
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

      // 2. Coordinator SAB AFARS dispatch with real pre-populated CTLC capsules via NodeWorker
      const cap0 = wasm.evalAfarsSettingShard({
        dbinBytes: baseDbin,
        tier: 0,
        isStereo: true,
        sampleRateHz: 48_000,
        stemIndex: 0,
        shardFlags: encodeAfarsShardFlags({ isReferencePivot: true }),
        numControls: 1,
        maxIters: 1,
        uNorm: new Float32Array([0.0]),
        switchOpts: new Uint8Array(0),
        targetIds: new Uint16Array(0),
        ...stem0,
      });
      const cap1 = wasm.evalAfarsSettingShard({
        dbinBytes: baseDbin,
        tier: 0,
        isStereo: true,
        sampleRateHz: 48_000,
        stemIndex: 1,
        shardFlags: 0,
        numControls: 1,
        maxIters: 1,
        uNorm: new Float32Array([1.0]),
        switchOpts: new Uint8Array(0),
        targetIds: new Uint16Array(0),
        ...stem1,
      });
      sabViews.shardCtlcOut.set(cap0.ctlcBytes, 0);
      sabViews.shardCtlcOut.set(cap1.ctlcBytes, AFARS_CTLC_WIRE_BYTES);
      sabViews.results[0] = cap0.loss;
      sabViews.results[1] = cap1.loss;

      const afarsNotifier = new NodeWorker(
        `const { workerData } = require("node:worker_threads");
         const ctrl = new Int32Array(workerData);
         const poll = setInterval(() => {
           if (Atomics.load(ctrl, ${POOL_CTRL_COMMAND}) === ${POOL_CMD_RUN_AFARS_SHARDS}) {
             clearInterval(poll);
             Atomics.store(ctrl, ${POOL_CTRL_COMPLETED_TASKS}, 2);
             Atomics.add(ctrl, ${POOL_CTRL_DONE_NOTIFY}, 1);
             Atomics.notify(ctrl, ${POOL_CTRL_DONE_NOTIFY});
           }
         }, 2);`,
        { eval: true, workerData: sabViews.buffer },
      );
      const sabAfars = await executeAfarsSettingShardsInCoordinator(
        { wasm, webgpu: null, probe: undefined, sharedViews: sabViews },
        {
          dbinBytes: baseDbin,
          tier: 0,
          isStereo: true,
          sampleRateHz: 48_000,
          numControls: 1,
          maxIters: 1,
          items: [
            {
              stemIndex: 0,
              isReferencePivot: true,
              uNorm: new Float32Array([0.0]),
              switchOpts: new Uint8Array([0]),
              ...stem0,
            },
            {
              stemIndex: 1,
              uNorm: new Float32Array([1.0]),
              switchOpts: new Uint8Array([0]),
              ...stem1,
            },
          ],
        },
      );
      await afarsNotifier.terminate();
      expect(isValidPackedCtlcBytes(sabAfars.packedCtlcBytes)).toBe(true);
      expect(sabAfars.packedCtlcBytes.byteLength).toBe(2 * AFARS_CTLC_WIRE_BYTES);
      expect(sabAfars.dbinSha256Hex.length).toBe(64);

      // 3. Coordinator SAB abort-flag break + failed-task throw
      const failNotifier = new NodeWorker(
        `const { workerData } = require("node:worker_threads");
         const ctrl = new Int32Array(workerData);
         const poll = setInterval(() => {
           if (Atomics.load(ctrl, ${POOL_CTRL_COMMAND}) === ${POOL_CMD_RUN_AFARS_SHARDS}) {
             clearInterval(poll);
             Atomics.store(ctrl, ${POOL_CTRL_FAILED_TASKS}, 1);
             Atomics.store(ctrl, ${POOL_CTRL_ABORT_FLAG}, 1);
             Atomics.add(ctrl, ${POOL_CTRL_DONE_NOTIFY}, 1);
             Atomics.notify(ctrl, ${POOL_CTRL_DONE_NOTIFY});
           }
         }, 2);`,
        { eval: true, workerData: sabViews.buffer },
      );
      await expect(
        executeAfarsSettingShardsInCoordinator(
          { wasm, webgpu: null, probe: undefined, sharedViews: sabViews },
          {
            dbinBytes: baseDbin,
            tier: 0,
            isStereo: false,
            sampleRateHz: 48_000,
            numControls: 1,
            maxIters: 1,
            items: [
              { stemIndex: 0, isReferencePivot: true, uNorm: new Float32Array([0.0]), ...stem0 },
            ],
          },
        ),
      ).rejects.toThrow(/failed task/);
      await failNotifier.terminate();

      // 4. Compute worker Atomics loop dispatching BOOSTER -> AFARS -> SHUTDOWN commands
      const loopViews = createSharedArenaViews(256, 2, 64 * 1024);
      loopViews.dbinLengths[0] = baseDbin.byteLength;
      loopViews.dbinPayloads.set(baseDbin, 0);
      loopViews.shardAudioOffsets[0] = 0;
      loopViews.shardAudioLengths[0] = stem0.dryL.length;
      loopViews.dryL.set(stem0.dryL, 0);
      loopViews.dryR.set(stem0.dryR, 0);
      loopViews.wetL.set(stem0.wetL, 0);
      loopViews.wetR.set(stem0.wetR, 0);
      loopViews.shardStemMeta[0] = encodeAfarsShardFlags({ isReferencePivot: true }) << 16;
      loopViews.shardUNorm.set([0.0], 0);
      Atomics.store(loopViews.ctrl, POOL_CTRL_ABORT_FLAG, 0);
      Atomics.store(loopViews.ctrl, POOL_CTRL_SAMPLE_RATE_HZ, 48_000);
      Atomics.store(loopViews.ctrl, POOL_CTRL_TIER, 0);
      Atomics.store(loopViews.ctrl, POOL_CTRL_IS_STEREO, 0);
      Atomics.store(loopViews.ctrl, POOL_CTRL_CHUNK_FRAMES, BOOSTER_SHARD_CHUNK_FRAMES);
      Atomics.store(loopViews.ctrl, POOL_CTRL_SHARD_OUT_STRIDE, 1 + boosterGradLengthForTier(0));
      Atomics.store(loopViews.ctrl, POOL_CTRL_AFARS_MAX_ITERS, 1);
      Atomics.store(loopViews.ctrl, POOL_CTRL_AFARS_NUM_CONTROLS, 1);
      Atomics.store(loopViews.ctrl, POOL_CTRL_AFARS_NUM_TARGETS, 0);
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
           Atomics.store(ctrl, ${POOL_CTRL_COMMAND}, ${POOL_CMD_RUN_AFARS_SHARDS});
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
