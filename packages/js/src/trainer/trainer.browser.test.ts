/**
 * Real headless Chromium Playwright tests (`@vitest/browser-playwright`) for background WASM
 * trainer Web Workers:
 * 1. `crossOriginIsolated === true` Coordinator + Compute Workers (`SharedArrayBuffer` + `Atomics.wait`).
 * 2. `!crossOriginIsolated` (`preferSharedMemory: false`) single-worker `MessagePort` fallback.
 * 3. `0-ULP` deterministic equivalence across both execution modes.
 */

import { describe, expect, it } from "vitest";
import { initWasm } from "../internal/native/load.js";
import { Model } from "../model/model.js";
import { createTrainerSession } from "./session.js";
import {
  AFARS_CTLC_WIRE_BYTES,
  type AfarsSettingShardItem,
  BOOSTER_SHARD_CHUNK_FRAMES,
  type BoosterShardItem,
  chunkStereoAudioForBooster,
  isValidPackedCtlcBytes,
} from "./sharded-solver.js";
import { decodeSimpleProgress256b, readTrainerProgressSeqlock } from "./shared-progress.js";

describe("Chromium Browser WASM Worker Trainer Pool (Atomics.wait + Fallback)", () => {
  it("runs Coordinator + Compute Workers via SharedArrayBuffer Atomics.wait with 0-ULP parity vs fallback", async () => {
    expect(globalThis.crossOriginIsolated).toBe(true);

    const wasmUrl = new URL("../../dist/wasm/debug/dnam_capture_worker.wasm", import.meta.url).href;
    const n = 512;
    const dry = new Float32Array(n);
    const wet = new Float32Array(n);
    for (let i = 0; i < n; i += 1) {
      dry[i] = Math.sin(i * 0.05) * 0.3;
      wet[i] = (dry[i] ?? 0) * 0.85;
    }

    // 1. Multi-worker SharedArrayBuffer + Atomics.wait pool inside WorkerGlobalScope
    using sabSession = createTrainerSession({
      wasmUrl,
      workerCount: 2,
      maxFrames: n,
      maxTasks: 8,
      maxDbinStrideBytes: 64 * 1024,
      preferSharedMemory: true,
      preferWebGpu: false,
    });
    const sabDiag = await sabSession.initialize();
    expect(sabDiag.crossOriginIsolated).toBe(true);
    expect(sabDiag.sharedArrayBufferActive).toBe(true);
    expect(sabDiag.computeWorkerCount).toBe(2);
    expect(sabSession.sharedDnprWords).toBeInstanceOf(Int32Array);

    const sabStageA = await sabSession.runStageA(dry, dry, wet, wet, 48_000);
    expect(sabStageA.dnamBinBytes.byteLength).toBeGreaterThan(0);

    if (sabSession.sharedDnprWords) {
      const seqlockBytes = readTrainerProgressSeqlock(sabSession.sharedDnprWords);
      expect(seqlockBytes).not.toBeNull();
      if (seqlockBytes) {
        const snap = decodeSimpleProgress256b(seqlockBytes);
        expect(snap?.statusCode).toBe(2);
        expect(snap?.progressPermille).toBe(1000);
      }
    }

    const dbinTasks = [
      sabStageA.dnamBinBytes,
      sabStageA.dnamBinBytes,
      sabStageA.dnamBinBytes,
      sabStageA.dnamBinBytes,
    ];
    const sabLosses = await sabSession.evalTasks(48_000, dry, dry, wet, wet, dbinTasks);
    expect(sabLosses.length).toBe(4);

    // 2. Single-worker MessagePort fallback (!crossOriginIsolated mode)
    using fallbackSession = createTrainerSession({
      wasmUrl,
      preferSharedMemory: false,
      preferWebGpu: false,
    });
    const fbDiag = await fallbackSession.initialize();
    expect(fbDiag.sharedArrayBufferActive).toBe(false);
    expect(fbDiag.computeWorkerCount).toBe(0);
    expect(fbDiag.activeBackend).toBe("WASM Single-Thread Fallback");

    const fbStageA = await fallbackSession.runStageA(dry, dry, wet, wet, 48_000);
    const fbLosses = await fallbackSession.evalTasks(48_000, dry, dry, wet, wet, dbinTasks);
    expect(fbLosses.length).toBe(4);

    // 3. Verify exact 0-ULP bit-equivalence between SAB Atomics pool and single-worker fallback
    expect(fbStageA.dnamBinBytes).toEqual(sabStageA.dnamBinBytes);
    const sabBits = new BigUint64Array(sabLosses.buffer, sabLosses.byteOffset, sabLosses.length);
    const fbBits = new BigUint64Array(fbLosses.buffer, fbLosses.byteOffset, fbLosses.length);
    for (let i = 0; i < dbinTasks.length; i += 1) {
      expect(sabBits[i]).toBe(fbBits[i]);
    }
  });

  it("achieves 0-ULP 1-worker vs 4-worker parity for 16,384-frame Booster chunks and per-setting P = 0 AFARS homotopy shards", async () => {
    expect(globalThis.crossOriginIsolated).toBe(true);
    const wasmUrl = new URL("../../dist/wasm/debug/dnam_capture_worker.wasm", import.meta.url).href;

    // 32,768 frames split into 2 canonical 16,384-frame Constructive Strip Booster chunks + 2 anchor stems
    const totalLong = BOOSTER_SHARD_CHUNK_FRAMES * 2;
    const longDryL = new Float32Array(totalLong);
    const longDryR = new Float32Array(totalLong);
    const longWetL = new Float32Array(totalLong);
    const longWetR = new Float32Array(totalLong);
    for (let i = 0; i < totalLong; i += 1) {
      const x = 0.25 * Math.sin(i * 0.03) + 0.1 * Math.cos(i * 0.11);
      longDryL[i] = x;
      longDryR[i] = x * 0.9;
      longWetL[i] = Math.tanh(x * 1.25) * 0.85;
      longWetR[i] = Math.tanh(x * 1.15) * 0.82;
    }
    const boosterChunks = chunkStereoAudioForBooster(longDryL, longDryR, longWetL, longWetR);
    expect(boosterChunks.length).toBe(2);
    const anchorItems: BoosterShardItem[] = [
      ...boosterChunks,
      {
        dryL: longDryL.subarray(0, 512),
        dryR: longDryR.subarray(0, 512),
        wetL: longWetL.subarray(0, 512),
        wetR: longWetR.subarray(0, 512),
      },
      {
        dryL: longDryL.subarray(512, 1024),
        dryR: longDryR.subarray(512, 1024),
        wetL: longWetL.subarray(512, 1024),
        wetR: longWetR.subarray(512, 1024),
      },
    ];

    const uGrid = [0.0, -1.0, -0.5, 0.5, 1.0, -0.25, 0.25, 0.75];
    const afarsItems: AfarsSettingShardItem[] = uGrid.map((uVal, idx) => {
      const start = idx * 256;
      return {
        stemIndex: idx,
        isReferencePivot: idx === 0,
        uNorm: new Float32Array([uVal]),
        dryL: longDryL.subarray(start, start + 256),
        dryR: longDryR.subarray(start, start + 256),
        wetL: longWetL.subarray(start, start + 256),
        wetR: longWetR.subarray(start, start + 256),
      };
    });

    using oneWorker = createTrainerSession({
      wasmUrl,
      workerCount: 1,
      maxFrames: totalLong + 2048,
      maxTasks: 48,
      maxDbinStrideBytes: 64 * 1024,
      preferSharedMemory: true,
      preferWebGpu: false,
    });
    using fourWorkers = createTrainerSession({
      wasmUrl,
      workerCount: 4,
      maxFrames: totalLong + 2048,
      maxTasks: 48,
      maxDbinStrideBytes: 64 * 1024,
      preferSharedMemory: true,
      preferWebGpu: false,
    });
    const diag1 = await oneWorker.initialize();
    const diag4 = await fourWorkers.initialize();
    expect(diag1.computeWorkerCount).toBe(1);
    expect(diag4.computeWorkerCount).toBe(4);

    const stageA = await oneWorker.runStageA(
      longDryL.subarray(0, 512),
      longDryR.subarray(0, 512),
      longWetL.subarray(0, 512),
      longWetR.subarray(0, 512),
      48_000,
    );

    const boosterSpec = {
      dbinBytes: stageA.dnamBinBytes,
      tier: 1 as const,
      isStereo: true,
      chunkFrames: BOOSTER_SHARD_CHUNK_FRAMES,
      sampleRateHz: 48_000,
      stepSize: 1e-4,
      items: anchorItems,
    };
    const [b1, b4] = await Promise.all([
      oneWorker.runBoosterShardStep(boosterSpec),
      fourWorkers.runBoosterShardStep(boosterSpec),
    ]);
    expect(b1.dbinSha256Hex).toBe(b4.dbinSha256Hex);
    expect(b1.updatedDbinBytes).toEqual(b4.updatedDbinBytes);
    expect(
      new BigUint64Array(
        b1.reducedGrads.buffer,
        b1.reducedGrads.byteOffset,
        b1.reducedGrads.length,
      ),
    ).toEqual(
      new BigUint64Array(
        b4.reducedGrads.buffer,
        b4.reducedGrads.byteOffset,
        b4.reducedGrads.length,
      ),
    );

    const afarsSpec = {
      dbinBytes: b1.updatedDbinBytes,
      tier: 0 as const,
      isStereo: true,
      sampleRateHz: 48_000,
      numControls: 1,
      maxIters: 2,
      items: afarsItems,
    };
    const [a1, a4] = await Promise.all([
      oneWorker.runAfarsSettingShards(afarsSpec),
      fourWorkers.runAfarsSettingShards(afarsSpec),
    ]);
    expect(isValidPackedCtlcBytes(a1.packedCtlcBytes)).toBe(true);
    expect(a1.packedCtlcBytes.byteLength).toBe(afarsItems.length * AFARS_CTLC_WIRE_BYTES);
    expect(a1.dbinSha256Hex).toBe(a4.dbinSha256Hex);
    expect(a1.packedCtlcBytes).toEqual(a4.packedCtlcBytes);
    expect(a1.updatedDbinBytes).toEqual(a4.updatedDbinBytes);
  }, 60_000);

  it("runs solveBatch end-to-end inside WorkerGlobalScope returning valid .dnam bytes without wasm32 panic or stack overflow", async () => {
    const wasmUrl = new URL("../../dist/wasm/debug/dnam_capture_worker.wasm", import.meta.url).href;
    const dnamWasmUrl = new URL("../../dist/wasm/debug/dnam.wasm", import.meta.url).href;
    await initWasm({ url: dnamWasmUrl });

    // Minimal valid coreset capture at 48 kHz (`CORESET_A5_FRAMES_48K = 12_000` frames = 250 ms).
    const numFrames = 12_000;
    const audio = new Float32Array(numFrames * 2);
    for (let i = 0; i < numFrames; i += 1) {
      const env = Math.min(1, i / 128) * Math.exp(-i / 18_000);
      const drySample =
        0.25 * env * (Math.sin(i * 0.05) + 0.5 * Math.sin(i * 0.17) + 0.25 * Math.cos(i * 0.43));
      audio[i] = drySample;
      audio[numFrames + i] = Math.tanh(drySample * 1.1) * 0.85;
    }

    using session = createTrainerSession({
      wasmUrl,
      workerCount: 2,
      maxFrames: numFrames,
      maxTasks: 4,
      maxDbinStrideBytes: 64 * 1024,
      preferSharedMemory: true,
      preferWebGpu: false,
    });
    const diag = await session.initialize();
    expect(diag.sharedArrayBufferActive).toBe(true);

    const output = await session.solveBatch(
      {
        sampleRateHz: 48_000,
        fastMode: true,
        maxPolishIters: 1,
        targetSlackMilliDb: 500,
        stems: [
          {
            stemId: "reference_pivot",
            numFrames,
            isStereo: false,
            controlValues: [],
            dryLOffset: 0,
            wetLOffset: numFrames,
          },
        ],
      },
      audio,
    );

    expect(output.runtimeDnamBytes.byteLength).toBeGreaterThan(64);
    expect(output.projBytes.byteLength).toBeGreaterThan(64);
    expect(Array.from(output.runtimeDnamBytes.subarray(0, 4))).toEqual([0x44, 0x4e, 0x41, 0x4d]);

    using model = Model.from(output.runtimeDnamBytes);
    const layout = model.validateOpenLayout();
    expect(layout.sampleRateTrainHz).toBeGreaterThanOrEqual(48_000);

    if (session.sharedDnprWords) {
      const seqlockBytes = readTrainerProgressSeqlock(session.sharedDnprWords);
      expect(seqlockBytes).not.toBeNull();
      if (seqlockBytes) {
        const snap = decodeSimpleProgress256b(seqlockBytes);
        expect(snap?.statusCode).toBe(2);
        expect(snap?.progressPermille).toBe(1000);
      }
    }
  }, 300_000);
});
