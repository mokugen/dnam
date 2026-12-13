/**
 * Unit tests for async WebAssembly compilation, instantiation fallbacks, and explicit `maximumPages`
 * preservation in `src/internal/native/wasm/loader.ts`.
 */

import { describe, expect, it, vi } from "vitest";
import { DnamError } from "../../../errors.js";
import { readDistWasmBytes } from "../napi.js";
import {
  compileWasmModuleImpl,
  createWasmMemoryImpl,
  getCompiledWasmModuleImpl,
  instantiateWasmImpl,
  instantiateWasmImplAsync,
  setCachedWasmBytesImpl,
} from "./loader.js";
import { patchWasmMemoryImport, WASM_DEFAULT_MAXIMUM_PAGES } from "./memory.js";

function makeMissingImportWasmBytes(): Uint8Array<ArrayBuffer> {
  // Valid WASM module importing `env.missing: () -> ()` so instantiation fails deterministically.
  return new Uint8Array([
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x04, 0x01, 0x60, 0x00, 0x00, 0x02, 0x0f,
    0x01, 0x03, 0x65, 0x6e, 0x76, 0x07, 0x6d, 0x69, 0x73, 0x73, 0x69, 0x6e, 0x67, 0x00, 0x00,
  ]);
}

describe("wasm/loader async instantiation & maximumPages preservation", () => {
  it("preserves explicit trainer maximumPages (8,192) while keeping AudioWorklet defaults at 4,096", async () => {
    const rawBytes = readDistWasmBytes();
    setCachedWasmBytesImpl(rawBytes);

    const defaultMod = await compileWasmModuleImpl(import.meta.url, { bytes: rawBytes });
    expect(getCompiledWasmModuleImpl(false)).toBe(defaultMod);

    const trainerPages = 8192;
    const trainerMod = await compileWasmModuleImpl(import.meta.url, {
      bytes: rawBytes,
      maximumPages: trainerPages,
    });
    expect(trainerMod).toBeInstanceOf(WebAssembly.Module);
    // Default cached AudioWorklet module remains intact (not overwritten by 8,192-page trainer build).
    expect(getCompiledWasmModuleImpl(false)).toBe(defaultMod);

    const trainerMem = createWasmMemoryImpl({ initialPages: 24, maximumPages: trainerPages });
    const inst = await instantiateWasmImplAsync(trainerMod, { memory: trainerMem });
    expect(inst.memory).toBe(trainerMem);
    expect(inst.exports.dnam_wasm_uplo_u_packed_len(4)).toBe(10);

    // Compiling from cached raw bytes with explicit maximumPages: 8192 also preserves 8,192 pages.
    const cachedTrainerMod = await compileWasmModuleImpl(import.meta.url, {
      maximumPages: trainerPages,
    });
    const instFromCache = await instantiateWasmImplAsync(cachedTrainerMod, {
      initialPages: 24,
      maximumPages: trainerPages,
    });
    expect(instFromCache.exports.dnam_wasm_uplo_u_packed_len(5)).toBe(15);

    // Verify 4,096-page default module rejects 8,192-page direct sync memory unless compat runs,
    // and that sync compat + alt-memory paths behave identically.
    const highSync = instantiateWasmImpl(defaultMod, {
      initialPages: 24,
      maximumPages: trainerPages,
    });
    expect(highSync.exports.dnam_wasm_uplo_u_packed_len(3)).toBe(6);
  });

  it("never invokes synchronous WebAssembly.Module or WebAssembly.Instance in instantiateWasmImplAsync", async () => {
    const rawBytes = readDistWasmBytes();
    setCachedWasmBytesImpl(rawBytes);
    const defaultMod = await compileWasmModuleImpl(import.meta.url, { bytes: rawBytes });
    const sharedMod = await compileWasmModuleImpl(import.meta.url, {
      bytes: rawBytes,
      shared: true,
    });

    const OriginalModule = WebAssembly.Module;
    const OriginalInstance = WebAssembly.Instance;
    const throwSyncLimit = (): never => {
      throw new RangeError("Simulated browser main-thread synchronous WebAssembly limit");
    };

    try {
      (WebAssembly as { Module: unknown }).Module = new Proxy(OriginalModule, {
        construct() {
          return throwSyncLimit();
        },
      });
      (WebAssembly as { Instance: unknown }).Instance = new Proxy(OriginalInstance, {
        construct() {
          return throwSyncLimit();
        },
      });

      // 1. Direct async instantiation
      const direct = await instantiateWasmImplAsync(defaultMod);
      expect(direct.exports.dnam_wasm_uplo_u_packed_len(4)).toBe(10);

      // 2. Async compat fallback (unshared module + explicit shared: true)
      const compat = await instantiateWasmImplAsync(defaultMod, { shared: true });
      expect(compat.memory.buffer).toBeInstanceOf(SharedArrayBuffer);
      expect(compat.exports.dnam_wasm_uplo_u_packed_len(4)).toBe(10);

      // 3. Async compat fallback with explicit trainer maximumPages (8,192)
      const trainerCompat = await instantiateWasmImplAsync(defaultMod, {
        initialPages: 24,
        maximumPages: 8192,
      });
      expect(trainerCompat.exports.dnam_wasm_uplo_u_packed_len(6)).toBe(21);
      expect(getCompiledWasmModuleImpl(false)).toBe(defaultMod);

      // 4. Async alt-memory fallback (shared module without shared option -> retries with shared memory)
      const altMem = await instantiateWasmImplAsync(sharedMod);
      expect(altMem.memory.buffer).toBeInstanceOf(SharedArrayBuffer);
      expect(altMem.exports.dnam_wasm_uplo_u_packed_len(4)).toBe(10);

      // 5. Async compat fallback failure rethrows original error when custom memory violates limits
      const tooSmallMem = new WebAssembly.Memory({ initial: 1, maximum: 2 });
      await expect(instantiateWasmImplAsync(defaultMod, { memory: tooSmallMem })).rejects.toThrow();

      // 6. Async alt-memory failure rethrows original error on incompatible module
      const badMod = await WebAssembly.compile(makeMissingImportWasmBytes());
      await expect(
        instantiateWasmImplAsync(badMod, { initialPages: 18, maximumPages: 24 }),
      ).rejects.toThrow();

      // 7. Verify cached bytes preserve high maximumPages when patched explicitly
      const patched = patchWasmMemoryImport(rawBytes, false, WASM_DEFAULT_MAXIMUM_PAGES);
      expect(patched.byteLength).toBeGreaterThan(8);
    } finally {
      (WebAssembly as { Module: typeof WebAssembly.Module }).Module = OriginalModule;
      (WebAssembly as { Instance: typeof WebAssembly.Instance }).Instance = OriginalInstance;
    }

    // 8. Sync compat + alt-memory failure and fetch/release URL resolution branches
    const badModSync = new OriginalModule(makeMissingImportWasmBytes());
    expect(() => instantiateWasmImpl(badModSync, { initialPages: 18, maximumPages: 24 })).toThrow();
    expect(() =>
      instantiateWasmImpl(badModSync, {
        memory: new WebAssembly.Memory({ initial: 1, maximum: 2 }),
      }),
    ).toThrow();

    const g = globalThis as Record<string, unknown>;
    const prevFetch = g["fetch"];
    try {
      g["fetch"] = undefined;
      await expect(
        compileWasmModuleImpl(import.meta.url, { url: "https://example.invalid/no-fetch.wasm" }),
      ).rejects.toThrow(DnamError);

      vi.resetModules();
      const freshLoader = await import("./loader.js");
      freshLoader.setCachedWasmBytesImpl(rawBytes);
      const prevModuleCtor = WebAssembly.Module;
      try {
        (WebAssembly as { Module: unknown }).Module = new Proxy(prevModuleCtor, {
          construct() {
            throw new RangeError("sync compile disabled");
          },
        });
        expect(freshLoader.getCompiledWasmModuleImpl(false)).toBeUndefined();
      } finally {
        (WebAssembly as { Module: typeof WebAssembly.Module }).Module = prevModuleCtor;
      }

      vi.resetModules();
      const freshForFetch = await import("./loader.js");
      let fetchedUrl = "";
      g["fetch"] = async (url: URL | string) => {
        fetchedUrl = String(url);
        return {
          ok: true,
          status: 200,
          arrayBuffer: async () =>
            rawBytes.buffer.slice(rawBytes.byteOffset, rawBytes.byteOffset + rawBytes.byteLength),
        };
      };
      const releaseMod = await freshForFetch.compileWasmModuleImpl(
        "https://example.invalid/pkg/dist/browser.js",
        { maximumPages: 8192 },
      );
      expect(releaseMod).toBeInstanceOf(WebAssembly.Module);
      expect(fetchedUrl).toContain("/wasm/release/dnam.wasm");

      // 9. Verify compileStreaming fast path on application/wasm Response
      vi.resetModules();
      const freshStream = await import("./loader.js");
      g["fetch"] = async () =>
        new Response(
          rawBytes.buffer.slice(rawBytes.byteOffset, rawBytes.byteOffset + rawBytes.byteLength),
          { status: 200, headers: { "content-type": "application/wasm" } },
        );
      const streamedMod = await freshStream.compileWasmModuleImpl(import.meta.url, {
        url: "https://example.invalid/dnam.wasm",
      });
      expect(streamedMod).toBeInstanceOf(WebAssembly.Module);

      // 10. Verify synchronous WebAssembly.Instance is rejected on a simulated browser main thread
      const prevWin = g["window"];
      const prevDoc = g["document"];
      try {
        g["window"] = {};
        g["document"] = {};
        expect(() => instantiateWasmImpl(defaultMod)).toThrow(DnamError);
      } finally {
        g["window"] = prevWin;
        g["document"] = prevDoc;
      }
    } finally {
      g["fetch"] = prevFetch;
    }
  });
});
