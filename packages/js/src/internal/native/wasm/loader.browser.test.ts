/**
 * Chromium Playwright browser tests for async main-thread WebAssembly instantiation and
 * explicit `maximumPages` (`8,192` = `512 MiB` trainer vs `4,096` = `256 MiB` AudioWorklet).
 */

import { describe, expect, it } from "vitest";
import { initWasm, Model } from "../../../browser.js";
import { createWasmMemory, getCompiledWasmModule, instantiateWasmDriverAsync } from "../wasm.js";
import { WASM_DEFAULT_MAXIMUM_PAGES } from "./memory.js";

describe("Browser async main-thread WASM instantiation", () => {
  it("instantiates dnam.wasm asynchronously with 8,192 pages without blocking AudioWorklet defaults", async () => {
    const defaultMod = await initWasm();
    expect(defaultMod).toBeInstanceOf(WebAssembly.Module);
    expect(getCompiledWasmModule(false)).toBe(defaultMod);

    // Explicit trainer 8,192-page (512 MiB) memory allocation via async initWasm
    const trainerPages = 8192;
    const trainerMod = await initWasm({
      initialPages: 24,
      maximumPages: trainerPages,
    });
    expect(trainerMod).toBeInstanceOf(WebAssembly.Module);
    expect(getCompiledWasmModule(false)).toBe(defaultMod);

    const trainerDriver = await instantiateWasmDriverAsync(trainerMod, {
      memory: createWasmMemory({ initialPages: 24, maximumPages: trainerPages }),
    });
    expect(trainerDriver.uploUPackedLen(4)).toBe(10);

    // Async compat fallback in browser main thread (unshared module + shared: true)
    const sharedDriver = await instantiateWasmDriverAsync(defaultMod, {
      initialPages: 24,
      maximumPages: WASM_DEFAULT_MAXIMUM_PAGES,
      shared: true,
    });
    expect(sharedDriver.isSharedMemory).toBe(true);
    expect(sharedDriver.uploUPackedLen(5)).toBe(15);

    // Restore default driver and verify synchronous public SDK works seamlessly.
    await initWasm();
    using model = Model.reference();
    expect(model.parameters.length).toBeGreaterThan(0);
  });
});
