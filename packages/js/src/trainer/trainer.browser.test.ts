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
      maxDbinStrideBytes: 32 * 1024,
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
      maxDbinStrideBytes: 32 * 1024,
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
            stemId: "star_center",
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
  }, 90_000);
});
