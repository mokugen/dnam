/**
 * Unit tests for `getActiveDriver`, `setActiveDriver`, `withDriver`, and async `initWasm`.
 */

import { describe, expect, it } from "vitest";
import { DnamError } from "../../errors.js";
import { getActiveDriver, initWasm, setActiveDriver, withDriver } from "./load.js";
import { loadNodeDriverSync, readDistWasmBytes } from "./napi.js";

describe("internal/native/load driver registry and initWasm", () => {
  it("throws when uninitialized, switches active driver via initWasm, and restores in withDriver", async () => {
    expect(() => getActiveDriver()).toThrow(DnamError);

    const nodeDriver = loadNodeDriverSync();
    setActiveDriver(nodeDriver);
    expect(getActiveDriver()).toBe(nodeDriver);

    const wasmBytes = readDistWasmBytes();
    const mod = await initWasm({ bytes: wasmBytes, maximumPages: 8192 });
    expect(mod).toBeInstanceOf(WebAssembly.Module);
    const wasmDriver = getActiveDriver();
    expect(wasmDriver.kind).toBe("wasm");

    // Sync withDriver restores previous driver even on throw.
    const syncVal = withDriver(nodeDriver, () => getActiveDriver().kind);
    expect(syncVal).toBe("napi");
    expect(getActiveDriver()).toBe(wasmDriver);

    expect(() =>
      withDriver(nodeDriver, () => {
        throw new DnamError("ERR_DNAM_VALIDATION", "sync failure");
      }),
    ).toThrow(DnamError);
    expect(getActiveDriver()).toBe(wasmDriver);

    // Async withDriver restores previous driver after Promise resolves or rejects.
    const asyncVal = await withDriver(nodeDriver, async () => {
      await Promise.resolve();
      return getActiveDriver().kind;
    });
    expect(asyncVal).toBe("napi");
    expect(getActiveDriver()).toBe(wasmDriver);

    await expect(
      withDriver(nodeDriver, async () => {
        await Promise.resolve();
        throw new Error("async failure");
      }),
    ).rejects.toThrow("async failure");
    expect(getActiveDriver()).toBe(wasmDriver);

    setActiveDriver(nodeDriver);
  });
});
