/**
 * Unit tests for `src/trainer/cpu-fallback.ts` (`dnam_capture_worker.wasm` isolated
 * `8,192`-page instantiation, Stage A, VarPro Cholesky, Ozaki reconstruction, and batch solve).
 */

import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
import { DnamError } from "../errors.js";
import {
  instantiateWorkerTrainerWasm,
  resolveDefaultWorkerTrainerWasmUrl,
} from "./cpu-fallback.js";
import { decodeSimpleProgress256b, TRAINER_WASM_MAXIMUM_PAGES } from "./shared-progress.js";

function readWorkerTrainerWasmBytes(): Uint8Array {
  const mode = process.env["DNAM_BUILD_PROFILE"] === "release" ? "release" : "debug";
  const path = resolve(import.meta.dirname, `../../dist/wasm/${mode}/dnam_capture_worker.wasm`);
  return new Uint8Array(readFileSync(path));
}

describe("trainer/cpu-fallback isolated worker WASM runtime", () => {
  it("resolves URLs, supports module/ArrayBuffer/fetch loading, and rejects fetch failures", async () => {
    const devUrl = resolveDefaultWorkerTrainerWasmUrl(
      "https://studio.local/src/trainer/compute-worker.ts",
    );
    expect(devUrl.href).toContain("dist/wasm/debug/dnam_capture_worker.wasm");
    const prodUrl = resolveDefaultWorkerTrainerWasmUrl(
      "https://studio.local/dist/trainer/compute-worker.js",
    );
    expect(prodUrl.href).toContain("/wasm/release/dnam_capture_worker.wasm");

    const wasmBytes = readWorkerTrainerWasmBytes();
    const copiedBuf: ArrayBuffer = wasmBytes.slice().buffer;
    const viaBuffer = await instantiateWorkerTrainerWasm({ bytes: copiedBuf });
    expect(viaBuffer.abiVersion()).toBe(1);

    const viaModule = await instantiateWorkerTrainerWasm({ module: viaBuffer.module });
    expect(viaModule.abiVersion()).toBe(1);

    const prevFetch = globalThis.fetch;
    try {
      globalThis.fetch = (async () =>
        new Response(null, { status: 404, statusText: "Not Found" })) as typeof fetch;
      await expect(instantiateWorkerTrainerWasm({ url: devUrl })).rejects.toThrow("HTTP 404");

      globalThis.fetch = (async () =>
        new Response(wasmBytes.slice(), {
          status: 200,
          headers: { "content-type": "application/wasm" },
        })) as typeof fetch;
      const viaStreaming = await instantiateWorkerTrainerWasm({ url: devUrl });
      expect(viaStreaming.abiVersion()).toBe(1);

      globalThis.fetch = (async () =>
        ({
          ok: true,
          status: 200,
          headers: new Headers({ "content-type": "application/octet-stream" }),
          async arrayBuffer() {
            return wasmBytes.buffer.slice(0);
          },
        }) as unknown as Response) as typeof fetch;
      const viaFetch = await instantiateWorkerTrainerWasm({ url: devUrl });
      expect(viaFetch.abiVersion()).toBe(1);
    } finally {
      globalThis.fetch = prevFetch;
    }
  });

  it("instantiates dnam_capture_worker.wasm with 8,192 pages and runs Stage A + VarPro + solveBatch", async () => {
    const wasmBytes = readWorkerTrainerWasmBytes();
    const wasm = await instantiateWorkerTrainerWasm({
      bytes: wasmBytes,
      maximumPages: TRAINER_WASM_MAXIMUM_PAGES,
    });
    expect(wasm.abiVersion()).toBe(1);
    expect(wasm.isBusy()).toBe(false);

    const gram = new Float64Array([4, 1, 3]);
    const rhs1 = new Float64Array([6, 5]);
    const w1 = wasm.solveVarproUploU(gram, rhs1, 2, 1, 1e-12);
    expect(w1[0]).toBeCloseTo(13 / 11, 9);
    expect(w1[1]).toBeCloseTo(14 / 11, 9);

    const rhs2 = new Float64Array([6, 5, 5, 4]);
    const w2 = wasm.solveVarproUploU(gram, rhs2, 2, 2, 1e-12);
    expect(w2.length).toBe(4);

    // Stage A physics probe + loss evaluation + 256 B DNPR packet
    const n = 512;
    const dry = new Float32Array(n);
    const wet = new Float32Array(n);
    for (let i = 0; i < n; i += 1) {
      dry[i] = Math.sin(i * 0.05) * 0.3;
      wet[i] = (dry[i] ?? 0) * 0.85;
    }
    const stageA = wasm.runStageA(dry, dry, wet, wet, 48_000);
    expect(stageA.crossoverHz).toBeGreaterThan(0);
    expect(stageA.dnamBinBytes.byteLength).toBeGreaterThan(0);
    expect(wasm.isBusy()).toBe(false);

    const loss = wasm.evalDnamBinLoss(stageA.dnamBinBytes, dry, dry, wet, wet, 48_000);
    expect(Number.isFinite(loss)).toBe(true);

    const dnprBytes = wasm.readProgress256b();
    const snap = decodeSimpleProgress256b(dnprBytes);
    expect(snap?.statusCode).toBe(2);
    expect(snap?.progressPermille).toBe(1000);

    // Real WASM solveBatch ABI validation & linear-memory / busy-guard cleanup (full end-to-end
    // `solve_from_responses` inside `wasm32` depends on upstream `dnam-train`/`dnam-capture`
    // gating `std::thread::scope` behind `#[cfg(not(target_arch = "wasm32"))]`).
    const audio = new Float32Array(n * 2);
    audio.set(dry, 0);
    audio.set(wet, n);
    expect(() =>
      wasm.solveBatch(
        {
          sampleRateHz: 48_000,
          fastMode: true,
          maxPolishIters: 0,
          stems: [
            {
              stemId: "ref",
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
    ).toThrow(DnamError);
    expect(wasm.isBusy()).toBe(false);

    // Empty-slice guard paths & error cleanup
    expect(() =>
      wasm.reconstructOzakiAndSolveVarpro(new Uint32Array(0), new Float32Array(0), 2, 1, 1e-12),
    ).toThrow(DnamError);
    expect(() =>
      wasm.solveVarproUploU(new Float64Array(0), new Float64Array(0), 2, 1, 1e-12),
    ).toThrow(DnamError);
    expect(() => wasm.evalDnamBinLoss(new Uint8Array(0), dry, dry, wet, wet, 48_000)).toThrow(
      DnamError,
    );
    expect(() =>
      wasm.runStageA(
        new Float32Array(8),
        new Float32Array(8),
        new Float32Array(8),
        new Float32Array(8),
        48_000,
      ),
    ).toThrow(DnamError);
    expect(wasm.isBusy()).toBe(false);
  });
});
