/**
 * WebAssembly memory creation, Section 2 (`Import`) patching helpers, and `WebAssembly.Module`
 * compilation/instantiation helpers (`ref[sdk.ts.api.sync-init]`).
 *
 * Zero `node:*` dependencies so it runs identically in browsers, Node.js, and
 * `AudioWorkletGlobalScope`.
 *
 * @module
 */

import { DnamError } from "../../../errors.js";
import { coerceBytes } from "../../coerce.js";
import type { InitWasmOptions, WasmMemoryOptions } from "../wasm.js";
import { isSharedBuffer } from "./arena.js";
import type { RawWasmExports } from "./exports.js";
import {
  patchWasmMemoryImport,
  WASM_DEFAULT_INITIAL_PAGES,
  WASM_DEFAULT_MAXIMUM_PAGES,
  WASM_MAX_PAGES,
  WASM_MIN_INITIAL_PAGES,
} from "./memory.js";

let cachedWasmBytes: Uint8Array<ArrayBuffer> | undefined;
let cachedWasmModule: WebAssembly.Module | undefined;
let cachedSharedWasmModule: WebAssembly.Module | undefined;

export function isSharedWasmMemorySupportedImpl(): boolean {
  if (typeof SharedArrayBuffer === "undefined" || typeof Atomics === "undefined") {
    return false;
  }
  if (
    typeof globalThis !== "undefined" &&
    "crossOriginIsolated" in globalThis &&
    (globalThis as { crossOriginIsolated?: boolean }).crossOriginIsolated === false
  ) {
    return false;
  }
  try {
    const mem = new WebAssembly.Memory({ initial: 1, maximum: 2, shared: true });
    return isSharedBuffer(mem.buffer);
  } catch {
    return false;
  }
}

export function createWasmMemoryImpl(options?: WasmMemoryOptions): WebAssembly.Memory {
  if (options?.memory instanceof WebAssembly.Memory) {
    return options.memory;
  }
  const initial = Math.min(
    WASM_MAX_PAGES,
    Math.max(
      WASM_MIN_INITIAL_PAGES,
      Math.trunc(options?.initialPages ?? WASM_DEFAULT_INITIAL_PAGES),
    ),
  );
  const maximum = Math.min(
    WASM_MAX_PAGES,
    Math.max(initial, Math.trunc(options?.maximumPages ?? WASM_DEFAULT_MAXIMUM_PAGES)),
  );
  if (options?.shared && isSharedWasmMemorySupportedImpl()) {
    try {
      return new WebAssembly.Memory({ initial, maximum, shared: true });
    } catch {
      // Fall back cleanly to non-shared WebAssembly.Memory if disallowed by runtime policy.
    }
  }
  return new WebAssembly.Memory({ initial, maximum });
}

export function setCachedWasmBytesImpl(bytes: Uint8Array): void {
  cachedWasmBytes = bytes.slice();
}

function shouldRequestSharedMemory(options?: WasmMemoryOptions): boolean {
  if (options?.memory instanceof WebAssembly.Memory) {
    return isSharedBuffer(options.memory.buffer);
  }
  return Boolean(options?.shared) && isSharedWasmMemorySupportedImpl();
}

function hasHighMaximumPages(options?: WasmMemoryOptions): boolean {
  return options?.maximumPages !== undefined && options.maximumPages > WASM_DEFAULT_MAXIMUM_PAGES;
}

function shouldUseCustomImportLimits(options?: WasmMemoryOptions): boolean {
  return options?.memory instanceof WebAssembly.Memory || hasHighMaximumPages(options);
}

function resolveImportMaxPages(options?: WasmMemoryOptions): number | null {
  if (options?.memory instanceof WebAssembly.Memory) {
    return null;
  }
  if (hasHighMaximumPages(options)) {
    const requested = Math.trunc(options?.maximumPages ?? WASM_DEFAULT_MAXIMUM_PAGES);
    return Math.min(WASM_MAX_PAGES, Math.max(WASM_DEFAULT_INITIAL_PAGES, requested));
  }
  return WASM_DEFAULT_MAXIMUM_PAGES;
}

function cacheCompiledModule(mod: WebAssembly.Module, shared: boolean): WebAssembly.Module {
  if (shared) {
    cachedSharedWasmModule = mod;
  } else {
    cachedWasmModule = mod;
  }
  return mod;
}

export function getCompiledWasmModuleImpl(shared = false): WebAssembly.Module | undefined {
  const existing = shared ? cachedSharedWasmModule : cachedWasmModule;
  if (existing || !cachedWasmBytes) {
    return existing;
  }
  try {
    return cacheCompiledModule(
      new WebAssembly.Module(
        patchWasmMemoryImport(cachedWasmBytes, shared, WASM_DEFAULT_MAXIMUM_PAGES),
      ),
      shared,
    );
  } catch {
    // Browser main threads disallow synchronous compilation > 4 KiB; use await compileWasmModule().
    return undefined;
  }
}

export interface InstantiatedWasmResult {
  readonly exports: RawWasmExports;
  readonly memory: WebAssembly.Memory;
}

function tryInstantiateCompatModule(
  memory: WebAssembly.Memory,
  wantShared: boolean,
  options?: WasmMemoryOptions,
): InstantiatedWasmResult | undefined {
  const customLimits = shouldUseCustomImportLimits(options);
  const explicit = options?.shared !== undefined || customLimits;
  if (!explicit || !cachedWasmBytes) {
    return undefined;
  }
  const importMaxPages = resolveImportMaxPages(options);
  try {
    const compatModule = new WebAssembly.Module(
      patchWasmMemoryImport(cachedWasmBytes, wantShared, importMaxPages),
    );
    const instance = new WebAssembly.Instance(compatModule, { env: { memory } });
    if (!customLimits) {
      cacheCompiledModule(compatModule, wantShared);
    }
    return { exports: instance.exports as RawWasmExports, memory };
  } catch {
    return undefined;
  }
}

function tryInstantiateAltMemory(
  module: WebAssembly.Module,
  wantShared: boolean,
  options?: WasmMemoryOptions,
): InstantiatedWasmResult | undefined {
  if (options?.memory !== undefined) {
    return undefined;
  }
  try {
    const altMemory = createWasmMemoryImpl({
      ...(options?.initialPages !== undefined ? { initialPages: options.initialPages } : {}),
      ...(options?.maximumPages !== undefined ? { maximumPages: options.maximumPages } : {}),
      shared: !wantShared,
    });
    const instance = new WebAssembly.Instance(module, { env: { memory: altMemory } });
    if (!hasHighMaximumPages(options)) {
      cacheCompiledModule(module, isSharedBuffer(altMemory.buffer));
    }
    return { exports: instance.exports as RawWasmExports, memory: altMemory };
  } catch {
    return undefined;
  }
}

export function isBrowserMainThreadImpl(): boolean {
  return (
    typeof globalThis !== "undefined" &&
    typeof (globalThis as { window?: unknown }).window === "object" &&
    (globalThis as { window?: unknown }).window !== null &&
    typeof (globalThis as { document?: unknown }).document === "object" &&
    (globalThis as { document?: unknown }).document !== null
  );
}

export function instantiateWasmImpl(
  module: WebAssembly.Module,
  options?: WasmMemoryOptions,
): InstantiatedWasmResult {
  if (isBrowserMainThreadImpl()) {
    throw new DnamError(
      "ERR_DNAM_VALIDATION",
      "Synchronous WebAssembly.Instance instantiation is forbidden on the browser main thread; use await initWasm() or instantiateWasmDriverAsync()",
    );
  }
  const memory = createWasmMemoryImpl(options);
  const wantShared = isSharedBuffer(memory.buffer);
  try {
    const instance = new WebAssembly.Instance(module, { env: { memory } });
    if (!hasHighMaximumPages(options)) {
      cacheCompiledModule(module, wantShared);
    }
    return { exports: instance.exports as RawWasmExports, memory };
  } catch (err) {
    const compat = tryInstantiateCompatModule(memory, wantShared, options);
    if (compat) {
      return compat;
    }
    const alt = tryInstantiateAltMemory(module, wantShared, options);
    if (alt) {
      return alt;
    }
    throw err;
  }
}

async function tryInstantiateCompatModuleAsync(
  memory: WebAssembly.Memory,
  wantShared: boolean,
  options?: WasmMemoryOptions,
): Promise<InstantiatedWasmResult | undefined> {
  const customLimits = shouldUseCustomImportLimits(options);
  const explicit = options?.shared !== undefined || customLimits;
  if (!explicit || !cachedWasmBytes) {
    return undefined;
  }
  const importMaxPages = resolveImportMaxPages(options);
  try {
    const compatModule = await WebAssembly.compile(
      patchWasmMemoryImport(cachedWasmBytes, wantShared, importMaxPages),
    );
    const instance = await WebAssembly.instantiate(compatModule, { env: { memory } });
    if (!customLimits) {
      cacheCompiledModule(compatModule, wantShared);
    }
    return { exports: instance.exports as RawWasmExports, memory };
  } catch {
    return undefined;
  }
}

async function tryInstantiateAltMemoryAsync(
  module: WebAssembly.Module,
  wantShared: boolean,
  options?: WasmMemoryOptions,
): Promise<InstantiatedWasmResult | undefined> {
  if (options?.memory !== undefined) {
    return undefined;
  }
  try {
    const altMemory = createWasmMemoryImpl({
      ...(options?.initialPages !== undefined ? { initialPages: options.initialPages } : {}),
      ...(options?.maximumPages !== undefined ? { maximumPages: options.maximumPages } : {}),
      shared: !wantShared,
    });
    const instance = await WebAssembly.instantiate(module, { env: { memory: altMemory } });
    if (!hasHighMaximumPages(options)) {
      cacheCompiledModule(module, isSharedBuffer(altMemory.buffer));
    }
    return { exports: instance.exports as RawWasmExports, memory: altMemory };
  } catch {
    return undefined;
  }
}

export async function instantiateWasmImplAsync(
  module: WebAssembly.Module,
  options?: WasmMemoryOptions,
): Promise<InstantiatedWasmResult> {
  const memory = createWasmMemoryImpl(options);
  const wantShared = isSharedBuffer(memory.buffer);
  try {
    const instance = await WebAssembly.instantiate(module, { env: { memory } });
    if (!hasHighMaximumPages(options)) {
      cacheCompiledModule(module, wantShared);
    }
    return { exports: instance.exports as RawWasmExports, memory };
  } catch (err) {
    const compat = await tryInstantiateCompatModuleAsync(memory, wantShared, options);
    if (compat) {
      return compat;
    }
    const alt = await tryInstantiateAltMemoryAsync(module, wantShared, options);
    if (alt) {
      return alt;
    }
    throw err;
  }
}

function resolveDefaultWasmUrl(callerMetaUrl: string): URL {
  if (callerMetaUrl.includes("/src/internal/native/")) {
    return new URL(/* @vite-ignore */ "../../../dist/wasm/debug/dnam.wasm", callerMetaUrl);
  }
  return new URL(/* @vite-ignore */ "./wasm/release/dnam.wasm", callerMetaUrl);
}

async function compileAndCacheRawBytes(
  rawBytes: Uint8Array,
  wantShared: boolean,
  importMaxPages: number | null,
  skipDefaultCache: boolean,
): Promise<WebAssembly.Module> {
  const mod = await WebAssembly.compile(
    patchWasmMemoryImport(rawBytes, wantShared, importMaxPages),
  );
  setCachedWasmBytesImpl(rawBytes);
  return skipDefaultCache ? mod : cacheCompiledModule(mod, wantShared);
}

export async function compileWasmModuleImpl(
  callerMetaUrl: string,
  options?: InitWasmOptions,
): Promise<WebAssembly.Module> {
  const wantShared = shouldRequestSharedMemory(options);
  const customLimits = shouldUseCustomImportLimits(options);
  const importMaxPages = resolveImportMaxPages(options);

  if (options?.module instanceof WebAssembly.Module) {
    return hasHighMaximumPages(options)
      ? options.module
      : cacheCompiledModule(options.module, wantShared);
  }
  if (options?.bytes !== undefined) {
    return compileAndCacheRawBytes(
      coerceBytes(options.bytes as Uint8Array | ArrayBuffer),
      wantShared,
      importMaxPages,
      customLimits,
    );
  }
  if (options?.url === undefined) {
    const existing = customLimits
      ? undefined
      : wantShared
        ? cachedSharedWasmModule
        : cachedWasmModule;
    if (existing) {
      return existing;
    }
    if (cachedWasmBytes) {
      const mod = await WebAssembly.compile(
        patchWasmMemoryImport(cachedWasmBytes, wantShared, importMaxPages),
      );
      return customLimits ? mod : cacheCompiledModule(mod, wantShared);
    }
  }
  if (typeof fetch !== "function") {
    throw new DnamError(
      "ERR_DNAM_CONTAINER",
      "Unable to fetch dnam.wasm in this environment; pass { module } or { bytes } to initWasm()",
    );
  }
  const targetUrl = options?.url ?? resolveDefaultWasmUrl(callerMetaUrl);
  const resp = await fetch(targetUrl);
  if ("ok" in resp && resp.ok === false) {
    throw new DnamError(
      "ERR_DNAM_CONTAINER",
      `Failed to fetch dnam.wasm from ${String(targetUrl)} (HTTP ${String(resp.status)})`,
    );
  }
  const canStreamCompile =
    !wantShared &&
    !customLimits &&
    typeof WebAssembly.compileStreaming === "function" &&
    typeof Response !== "undefined" &&
    resp instanceof Response &&
    resp.headers.get("content-type")?.includes("application/wasm") === true;
  if (canStreamCompile) {
    try {
      const streamedMod = await WebAssembly.compileStreaming(resp.clone());
      setCachedWasmBytesImpl(new Uint8Array(await resp.arrayBuffer()));
      return cacheCompiledModule(streamedMod, false);
    } catch {
      // Fall through to Section 2 memory-import patching when streaming limits differ.
    }
  }
  return compileAndCacheRawBytes(
    new Uint8Array(await resp.arrayBuffer()),
    wantShared,
    importMaxPages,
    customLimits,
  );
}
