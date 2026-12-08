/**
 * Unit tests for `WasmDriver`, `instantiateWasmDriverAsync`, and `wasm.ts` memory helpers.
 */

import { describe, expect, it } from "vitest";
import { readDistWasmBytes } from "./napi.js";
import {
  compileWasmModule,
  configureWasmMemoryImport,
  createWasmMemory,
  getCompiledWasmModule,
  instantiateWasmDriver,
  instantiateWasmDriverAsync,
  isSharedWasmMemory,
  isSharedWasmMemorySupported,
  setCachedWasmBytes,
} from "./wasm.js";

describe("internal/native/wasm async and sync driver helpers", () => {
  it("instantiates WasmDriver asynchronously across unshared, shared, and 8,192-page memories", async () => {
    const rawBytes = readDistWasmBytes();
    setCachedWasmBytes(rawBytes);

    const mod = await compileWasmModule({ bytes: rawBytes });
    expect(getCompiledWasmModule(false)).toBe(mod);

    const asyncDriver = await instantiateWasmDriverAsync(mod, {
      initialPages: 24,
      maximumPages: 8192,
    });
    expect(asyncDriver.kind).toBe("wasm");
    expect(asyncDriver.isSharedMemory).toBe(false);
    expect(isSharedWasmMemory(asyncDriver.memory)).toBe(false);
    expect(asyncDriver.uploUPackedLen(6)).toBe(21);
    expect(asyncDriver.crc32c(new Uint8Array([1, 2, 3, 4]))).toBeTypeOf("number");

    if (isSharedWasmMemorySupported()) {
      const sharedMem = createWasmMemory({ initialPages: 24, maximumPages: 8192, shared: true });
      const sharedDriver = await instantiateWasmDriverAsync(mod, {
        memory: sharedMem,
        shared: true,
        maximumPages: 8192,
      });
      expect(sharedDriver.isSharedMemory).toBe(true);
      expect(isSharedWasmMemory(sharedDriver.memory)).toBe(true);
      expect(sharedDriver.memory).toBe(sharedMem);
    }

    const syncDriver = instantiateWasmDriver(mod);
    expect(syncDriver.uploUPackedLen(4)).toBe(10);

    const patched = configureWasmMemoryImport(rawBytes, false, 8192);
    expect(patched.byteLength).toBeGreaterThan(8);
  });
});
