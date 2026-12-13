/**
 * Universal CPU-WASM SIMD128 worker trainer runtime wrapping `dnam_capture_worker.wasm`
 * inside an isolated private `<= 512 MiB` (`8,192`-page) `WebAssembly.Memory`
 * (`ref[sdk.ts.web-audio.realtime-bridge]`). Zero `node:*` imports.
 *
 * @module
 */

import { DnamError, fromNativeError } from "../errors.js";
import { patchWasmMemoryImport } from "../internal/native/wasm/memory.js";
import {
  DNPR_WIRE_BYTES,
  TRAINER_WASM_INITIAL_PAGES,
  TRAINER_WASM_MAXIMUM_PAGES,
} from "./shared-progress.js";

const UTF8_ENCODER = typeof TextEncoder !== "undefined" ? new TextEncoder() : undefined;
const UTF8_DECODER = typeof TextDecoder !== "undefined" ? new TextDecoder() : undefined;

function encodeUtf8(str: string): Uint8Array {
  return UTF8_ENCODER ? UTF8_ENCODER.encode(str) : Uint8Array.from(str, (c) => c.charCodeAt(0));
}

function decodeUtf8(bytes: Uint8Array): string {
  if (!UTF8_DECODER) {
    let out = "";
    for (let i = 0; i < bytes.length; i += 1) {
      out += String.fromCharCode(bytes[i] ?? 0);
    }
    return out;
  }
  return UTF8_DECODER.decode(bytes);
}

export interface RawWorkerTrainerExports extends WebAssembly.Exports {
  readonly memory: WebAssembly.Memory;
  dnam_wasm_alloc(size: number, align: number): number;
  dnam_wasm_dealloc(ptr: number, size: number, align: number): void;
  dnam_wasm_last_error_ptr(): number;
  dnam_wasm_last_error_len(): number;
  dnam_wasm_result_ptr(): number;
  dnam_wasm_result_len(): number;
  dnam_wasm_arena_ptr(): number;
  dnam_wasm_arena_len(): number;

  dnam_wasm_trainer_abi_version(): number;
  dnam_wasm_trainer_is_busy(): number;
  dnam_wasm_trainer_reset_busy(): void;
  dnam_wasm_trainer_progress_256b(outPtr: number, outLen: number): number;
  dnam_wasm_trainer_solve_varpro_uplo_u(
    gramPtr: number,
    gramLen: number,
    rhsPtr: number,
    rhsLen: number,
    dim: number,
    channels: number,
    ridge: number,
    outPtr: number,
    outLen: number,
  ): number;
  dnam_wasm_trainer_reconstruct_ozaki_and_solve_varpro(
    split64Ptr: number,
    split64Len: number,
    colScalesPtr: number,
    colScalesLen: number,
    dim: number,
    channels: number,
    ridge: number,
    outPtr: number,
    outLen: number,
  ): number;
  dnam_wasm_trainer_eval_dnam_bin_loss(
    dbinPtr: number,
    dbinLen: number,
    dryLPtr: number,
    dryRPtr: number,
    wetLPtr: number,
    wetRPtr: number,
    numFrames: number,
    sampleRateHz: number,
    outLossPtr: number,
  ): number;
  dnam_wasm_trainer_run_stage_a(
    dryLPtr: number,
    dryRPtr: number,
    wetLPtr: number,
    wetRPtr: number,
    numFrames: number,
    sampleRateHz: number,
  ): number;
  dnam_wasm_trainer_solve_batch(
    specJsonPtr: number,
    specJsonLen: number,
    audioPtr: number,
    audioLen: number,
  ): number;
  dnam_wasm_trainer_eval_booster_shard(
    dbinPtr: number,
    dbinLen: number,
    tier: number,
    isStereo: number,
    chunkFrames: number,
    sampleRateHz: number,
    dryLPtr: number,
    dryRPtr: number,
    wetLPtr: number,
    wetRPtr: number,
    numFrames: number,
  ): number;
  dnam_wasm_trainer_eval_gra_shard(
    dbinPtr: number,
    dbinLen: number,
    tier: number,
    isStereo: number,
    sampleRateHz: number,
    xiPtr: number,
    xiLen: number,
    dryLPtr: number,
    dryRPtr: number,
    wetLPtr: number,
    wetRPtr: number,
    numFrames: number,
  ): number;
  dnam_wasm_trainer_apply_canonical_step(
    dbinPtr: number,
    dbinLen: number,
    tier: number,
    isStereo: number,
    stepSize: number,
    gradsPtr: number,
    gradsLen: number,
  ): number;
}

export interface LoadWorkerTrainerOptions {
  readonly module?: WebAssembly.Module | undefined;
  readonly bytes?: Uint8Array | ArrayBuffer | undefined;
  readonly url?: string | URL | undefined;
  readonly initialPages?: number | undefined;
  readonly maximumPages?: number | undefined;
}

export interface StageAResult {
  readonly elapsedMs: number;
  readonly preservedBackbone: boolean;
  readonly crossoverHz: number;
  readonly earlyFirEnergy: number;
  readonly kautzPolesLifted: number;
  readonly phase2RailWarning: string | null;
  readonly dnamBinBytes: Uint8Array;
}

export interface WorkerBatchStemSpec {
  readonly stemId: string;
  readonly numFrames: number;
  readonly isStereo: boolean;
  readonly controlValues: readonly number[];
  readonly dryLOffset: number;
  readonly dryROffset?: number | undefined;
  readonly wetLOffset: number;
  readonly wetROffset?: number | undefined;
}

export interface WorkerBatchSolveSpecInput {
  readonly sampleRateHz: number;
  readonly fastMode: boolean;
  readonly maxPolishIters?: number | undefined;
  readonly targetSlackMilliDb?: number | undefined;
  readonly stems: readonly WorkerBatchStemSpec[];
}

export interface WorkerBatchSolveOutput {
  readonly runtimeDnamBytes: Uint8Array;
  readonly projBytes: Uint8Array;
}

export function resolveDefaultWorkerTrainerWasmUrl(callerMetaUrl: string): URL {
  if (callerMetaUrl.includes("/src/trainer/")) {
    return new URL(
      /* @vite-ignore */ "../../dist/wasm/debug/dnam_capture_worker.wasm",
      callerMetaUrl,
    );
  }
  return new URL(/* @vite-ignore */ "../wasm/release/dnam_capture_worker.wasm", callerMetaUrl);
}

/**
 * Instantiates `dnam_capture_worker.wasm` asynchronously with an isolated non-shared
 * `WebAssembly.Memory` (`maximum: 8,192` pages = `512 MiB`).
 */
export async function instantiateWorkerTrainerWasm(
  options?: LoadWorkerTrainerOptions,
): Promise<WorkerTrainerWasm> {
  const initialPages = Math.max(
    TRAINER_WASM_INITIAL_PAGES,
    Math.trunc(options?.initialPages ?? TRAINER_WASM_INITIAL_PAGES),
  );
  const maximumPages = Math.max(
    initialPages,
    Math.trunc(options?.maximumPages ?? TRAINER_WASM_MAXIMUM_PAGES),
  );
  const memory = new WebAssembly.Memory({
    initial: initialPages,
    maximum: maximumPages,
  });
  const imports = { env: { memory } };

  if (options?.module instanceof WebAssembly.Module) {
    const instance = await WebAssembly.instantiate(options.module, imports);
    return new WorkerTrainerWasm(
      instance.exports as RawWorkerTrainerExports,
      memory,
      options.module,
    );
  }

  let rawBytes: Uint8Array;
  if (options?.bytes !== undefined) {
    rawBytes = options.bytes instanceof ArrayBuffer ? new Uint8Array(options.bytes) : options.bytes;
  } else {
    if (typeof fetch !== "function") {
      throw new DnamError(
        "ERR_DNAM_CONTAINER",
        "Unable to fetch dnam_capture_worker.wasm; pass { module } or { bytes }",
      );
    }
    const targetUrl = options?.url ?? resolveDefaultWorkerTrainerWasmUrl(import.meta.url);
    const resp = await fetch(targetUrl);
    if ("ok" in resp && resp.ok === false) {
      throw new DnamError(
        "ERR_DNAM_CONTAINER",
        `Failed to fetch dnam_capture_worker.wasm from ${String(targetUrl)} (HTTP ${String(resp.status)})`,
      );
    }
    const canStream =
      typeof WebAssembly.instantiateStreaming === "function" &&
      resp instanceof Response &&
      resp.headers.get("content-type")?.includes("application/wasm") === true;
    if (canStream) {
      try {
        const streamed = await WebAssembly.instantiateStreaming(resp.clone(), imports);
        return new WorkerTrainerWasm(
          streamed.instance.exports as RawWorkerTrainerExports,
          memory,
          streamed.module,
        );
      } catch {
        // Fall through to memory-limit patching when binary header maxPages differs.
      }
    }
    rawBytes = new Uint8Array(await resp.arrayBuffer());
  }

  const patched = patchWasmMemoryImport(rawBytes, false, maximumPages);
  const compiled = await WebAssembly.compile(patched);
  const instance = await WebAssembly.instantiate(compiled, imports);
  return new WorkerTrainerWasm(instance.exports as RawWorkerTrainerExports, memory, compiled);
}

/**
 * Safe isolated wrapper around `dnam_capture_worker.wasm` C-ABI exports with `try / finally`
 * linear-memory slot cleanup.
 */
export class WorkerTrainerWasm {
  readonly exports: RawWorkerTrainerExports;
  readonly memory: WebAssembly.Memory;
  readonly module: WebAssembly.Module;
  #poisoned = false;

  constructor(
    exports: RawWorkerTrainerExports,
    memory: WebAssembly.Memory,
    module: WebAssembly.Module,
  ) {
    this.exports = exports;
    this.memory = memory;
    this.module = module;
  }

  get isPoisoned(): boolean {
    return this.#poisoned;
  }

  private u8(): Uint8Array {
    return new Uint8Array(this.memory.buffer);
  }

  private f32(): Float32Array {
    return new Float32Array(this.memory.buffer);
  }

  private f64(): Float64Array {
    return new Float64Array(this.memory.buffer);
  }

  private u32(): Uint32Array {
    return new Uint32Array(this.memory.buffer);
  }

  private alloc(byteLen: number): number {
    const ptr = this.exports.dnam_wasm_alloc(Math.max(1, byteLen), 64);
    if (ptr === 0) {
      this.throwLastError();
    }
    return ptr;
  }

  private throwLastError(): never {
    const ptr = this.exports.dnam_wasm_last_error_ptr();
    const len = this.exports.dnam_wasm_last_error_len();
    const msg =
      len > 0
        ? decodeUtf8(this.u8().subarray(ptr, ptr + len))
        : "[DNAM-VALIDATION] Worker trainer WASM call failed";
    throw fromNativeError(new Error(msg));
  }

  private checkRc(rc: number): number {
    if (rc < 0) {
      this.throwLastError();
    }
    return rc;
  }

  private withBytes<T>(bytes: Uint8Array, fn: (ptr: number, len: number) => T): T {
    if (bytes.byteLength === 0) {
      return fn(0, 0);
    }
    const ptr = this.alloc(bytes.byteLength);
    let trapped = false;
    try {
      this.u8().set(bytes, ptr);
      return fn(ptr, bytes.byteLength);
    } catch (err) {
      if (err instanceof WebAssembly.RuntimeError) {
        this.#poisoned = true;
        trapped = true;
      }
      throw err;
    } finally {
      if (!trapped) {
        try {
          this.exports.dnam_wasm_dealloc(ptr, bytes.byteLength, 64);
        } catch {
          this.#poisoned = true;
        }
      }
    }
  }

  private withF32<T>(data: Float32Array, fn: (ptr: number, len: number) => T): T {
    if (data.length === 0) {
      return fn(0, 0);
    }
    const ptr = this.alloc(data.byteLength);
    let trapped = false;
    try {
      this.f32().set(data, ptr >>> 2);
      return fn(ptr, data.length);
    } catch (err) {
      if (err instanceof WebAssembly.RuntimeError) {
        this.#poisoned = true;
        trapped = true;
      }
      throw err;
    } finally {
      if (!trapped) {
        try {
          this.exports.dnam_wasm_dealloc(ptr, data.byteLength, 64);
        } catch {
          this.#poisoned = true;
        }
      }
    }
  }

  private withF64<T>(data: Float64Array, fn: (ptr: number, len: number) => T): T {
    if (data.length === 0) {
      return fn(0, 0);
    }
    const ptr = this.alloc(data.byteLength);
    let trapped = false;
    try {
      this.f64().set(data, ptr >>> 3);
      return fn(ptr, data.length);
    } catch (err) {
      if (err instanceof WebAssembly.RuntimeError) {
        this.#poisoned = true;
        trapped = true;
      }
      throw err;
    } finally {
      if (!trapped) {
        try {
          this.exports.dnam_wasm_dealloc(ptr, data.byteLength, 64);
        } catch {
          this.#poisoned = true;
        }
      }
    }
  }

  private withU32<T>(data: Uint32Array, fn: (ptr: number, len: number) => T): T {
    if (data.length === 0) {
      return fn(0, 0);
    }
    const ptr = this.alloc(data.byteLength);
    let trapped = false;
    try {
      this.u32().set(data, ptr >>> 2);
      return fn(ptr, data.length);
    } catch (err) {
      if (err instanceof WebAssembly.RuntimeError) {
        this.#poisoned = true;
        trapped = true;
      }
      throw err;
    } finally {
      if (!trapped) {
        try {
          this.exports.dnam_wasm_dealloc(ptr, data.byteLength, 64);
        } catch {
          this.#poisoned = true;
        }
      }
    }
  }

  private withF64Out(len: number, fn: (outPtr: number) => number): Float64Array {
    const byteLen = Math.max(8, len * 8);
    const ptr = this.alloc(byteLen);
    let trapped = false;
    try {
      this.checkRc(fn(ptr));
      const start = ptr >>> 3;
      return this.f64().slice(start, start + len);
    } catch (err) {
      if (err instanceof WebAssembly.RuntimeError) {
        this.#poisoned = true;
        trapped = true;
      }
      throw err;
    } finally {
      if (!trapped) {
        try {
          this.exports.dnam_wasm_dealloc(ptr, byteLen, 64);
        } catch {
          this.#poisoned = true;
        }
      }
    }
  }

  abiVersion(): number {
    return this.exports.dnam_wasm_trainer_abi_version();
  }

  isBusy(): boolean {
    return this.exports.dnam_wasm_trainer_is_busy() !== 0;
  }

  resetBusy(): void {
    try {
      this.exports.dnam_wasm_trainer_reset_busy();
    } catch (err) {
      this.#poisoned = true;
      throw err;
    }
  }

  readProgress256b(): Uint8Array<ArrayBuffer> {
    const ptr = this.alloc(DNPR_WIRE_BYTES);
    try {
      this.checkRc(this.exports.dnam_wasm_trainer_progress_256b(ptr, DNPR_WIRE_BYTES));
      return this.u8().slice(ptr, ptr + DNPR_WIRE_BYTES);
    } finally {
      this.exports.dnam_wasm_dealloc(ptr, DNPR_WIRE_BYTES, 64);
    }
  }

  solveVarproUploU(
    gramU: Float64Array,
    rhs: Float64Array,
    dim: number,
    channels: 1 | 2,
    ridge = 1.0e-12,
  ): Float64Array {
    const outLen = dim * channels;
    return this.withF64(gramU, (gPtr, gLen) =>
      this.withF64(rhs, (rPtr, rLen) =>
        this.withF64Out(outLen, (outPtr) =>
          this.exports.dnam_wasm_trainer_solve_varpro_uplo_u(
            gPtr,
            gLen,
            rPtr,
            rLen,
            dim,
            channels,
            ridge,
            outPtr,
            outLen,
          ),
        ),
      ),
    );
  }

  reconstructOzakiAndSolveVarpro(
    split64Words: Uint32Array,
    colScalesFlat: Float32Array,
    dim: number,
    channels: 1 | 2,
    ridge = 1.0e-12,
  ): Float64Array {
    const outLen = dim * channels;
    return this.withU32(split64Words, (sPtr, sLen) =>
      this.withF32(colScalesFlat, (cPtr, cLen) =>
        this.withF64Out(outLen, (outPtr) =>
          this.exports.dnam_wasm_trainer_reconstruct_ozaki_and_solve_varpro(
            sPtr,
            sLen,
            cPtr,
            cLen,
            dim,
            channels,
            ridge,
            outPtr,
            outLen,
          ),
        ),
      ),
    );
  }

  evalDnamBinLoss(
    dbinBytes: Uint8Array,
    dryL: Float32Array,
    dryR: Float32Array,
    wetL: Float32Array,
    wetR: Float32Array,
    sampleRateHz: number,
  ): number {
    const n = Math.min(dryL.length, dryR.length, wetL.length, wetR.length);
    const out = this.withBytes(dbinBytes, (dPtr, dLen) =>
      this.withF32(dryL.subarray(0, n), (dlPtr) =>
        this.withF32(dryR.subarray(0, n), (drPtr) =>
          this.withF32(wetL.subarray(0, n), (wlPtr) =>
            this.withF32(wetR.subarray(0, n), (wrPtr) =>
              this.withF64Out(1, (outPtr) =>
                this.exports.dnam_wasm_trainer_eval_dnam_bin_loss(
                  dPtr,
                  dLen,
                  dlPtr,
                  drPtr,
                  wlPtr,
                  wrPtr,
                  n,
                  sampleRateHz,
                  outPtr,
                ),
              ),
            ),
          ),
        ),
      ),
    );
    return out[0] ?? Number.NaN;
  }

  runStageA(
    dryL: Float32Array,
    dryR: Float32Array,
    wetL: Float32Array,
    wetR: Float32Array,
    sampleRateHz: number,
  ): StageAResult {
    const n = Math.min(dryL.length, dryR.length, wetL.length, wetR.length);
    let threw = false;
    try {
      this.withF32(dryL.subarray(0, n), (dlPtr) =>
        this.withF32(dryR.subarray(0, n), (drPtr) =>
          this.withF32(wetL.subarray(0, n), (wlPtr) =>
            this.withF32(wetR.subarray(0, n), (wrPtr) =>
              this.checkRc(
                this.exports.dnam_wasm_trainer_run_stage_a(
                  dlPtr,
                  drPtr,
                  wlPtr,
                  wrPtr,
                  n,
                  sampleRateHz,
                ),
              ),
            ),
          ),
        ),
      );
      const resPtr = this.exports.dnam_wasm_result_ptr();
      const resLen = this.exports.dnam_wasm_result_len();
      const report = JSON.parse(decodeUtf8(this.u8().subarray(resPtr, resPtr + resLen))) as Omit<
        StageAResult,
        "dnamBinBytes"
      >;
      const arenaPtr = this.exports.dnam_wasm_arena_ptr();
      const arenaLen = this.exports.dnam_wasm_arena_len();
      return {
        ...report,
        dnamBinBytes: this.u8().slice(arenaPtr, arenaPtr + arenaLen),
      };
    } catch (err) {
      threw = true;
      if (err instanceof WebAssembly.RuntimeError) {
        this.#poisoned = true;
      }
      throw err;
    } finally {
      if (!this.#poisoned) {
        if (threw) {
          try {
            this.resetBusy();
          } catch {
            this.#poisoned = true;
          }
        } else {
          this.resetBusy();
        }
      }
    }
  }

  solveBatch(spec: WorkerBatchSolveSpecInput, audio: Float32Array): WorkerBatchSolveOutput {
    const jsonBytes = encodeUtf8(JSON.stringify(spec));
    let threw = false;
    try {
      this.withBytes(jsonBytes, (jPtr, jLen) =>
        this.withF32(audio, (aPtr, aLen) =>
          this.checkRc(this.exports.dnam_wasm_trainer_solve_batch(jPtr, jLen, aPtr, aLen)),
        ),
      );
      const resPtr = this.exports.dnam_wasm_result_ptr();
      const resLen = this.exports.dnam_wasm_result_len();
      const arenaPtr = this.exports.dnam_wasm_arena_ptr();
      const arenaLen = this.exports.dnam_wasm_arena_len();
      return {
        runtimeDnamBytes: this.u8().slice(resPtr, resPtr + resLen),
        projBytes: this.u8().slice(arenaPtr, arenaPtr + arenaLen),
      };
    } catch (err) {
      threw = true;
      if (err instanceof WebAssembly.RuntimeError) {
        this.#poisoned = true;
      }
      throw err;
    } finally {
      if (!this.#poisoned) {
        if (threw) {
          try {
            this.resetBusy();
          } catch {
            this.#poisoned = true;
          }
        } else {
          this.resetBusy();
        }
      }
    }
  }

  private readResultF64Array(): Float64Array {
    const resPtr = this.exports.dnam_wasm_result_ptr();
    const resLen = this.exports.dnam_wasm_result_len();
    const raw = this.u8().slice(resPtr, resPtr + resLen);
    const count = Math.floor(raw.byteLength / 8);
    const view = new DataView(raw.buffer, raw.byteOffset, count * 8);
    const out = new Float64Array(count);
    for (let i = 0; i < count; i += 1) {
      out[i] = view.getFloat64(i * 8, true);
    }
    return out;
  }

  /**
   * Evaluates one Constructive Strip Booster / anchor stem / micro-candidate shard inside this
   * worker's isolated `<= 512 MiB` WASM memory, returning `{ loss, grads }`.
   */
  evalBoosterShard(options: {
    readonly dbinBytes: Uint8Array;
    readonly tier: 0 | 1 | 2 | 3;
    readonly isStereo: boolean;
    readonly chunkFrames?: number | undefined;
    readonly sampleRateHz: number;
    readonly dryL: Float32Array;
    readonly dryR: Float32Array;
    readonly wetL: Float32Array;
    readonly wetR: Float32Array;
  }): { readonly loss: number; readonly grads: Float64Array } {
    const n = Math.min(
      options.dryL.length,
      options.dryR.length,
      options.wetL.length,
      options.wetR.length,
    );
    const vals = this.withBytes(options.dbinBytes, (dPtr, dLen) =>
      this.withF32(options.dryL.subarray(0, n), (dlPtr) =>
        this.withF32(options.dryR.subarray(0, n), (drPtr) =>
          this.withF32(options.wetL.subarray(0, n), (wlPtr) =>
            this.withF32(options.wetR.subarray(0, n), (wrPtr) => {
              this.checkRc(
                this.exports.dnam_wasm_trainer_eval_booster_shard(
                  dPtr,
                  dLen,
                  options.tier,
                  options.isStereo ? 1 : 0,
                  options.chunkFrames ?? 0,
                  options.sampleRateHz,
                  dlPtr,
                  drPtr,
                  wlPtr,
                  wrPtr,
                  n,
                ),
              );
              return this.readResultF64Array();
            }),
          ),
        ),
      ),
    );
    return {
      loss: vals[0] ?? Number.NaN,
      grads: vals.slice(1),
    };
  }

  /**
   * Evaluates one stationary `GRA(u)` hypernetwork adjoint shard (`30..90` stems), returning
   * `{ loss, adjGra81 }`.
   */
  evalGraShard(options: {
    readonly dbinBytes: Uint8Array;
    readonly tier: 0 | 1 | 2 | 3;
    readonly isStereo: boolean;
    readonly sampleRateHz: number;
    readonly xi: Float64Array;
    readonly dryL: Float32Array;
    readonly dryR: Float32Array;
    readonly wetL: Float32Array;
    readonly wetR: Float32Array;
  }): { readonly loss: number; readonly adjGra81: Float64Array } {
    const n = Math.min(
      options.dryL.length,
      options.dryR.length,
      options.wetL.length,
      options.wetR.length,
    );
    const vals = this.withBytes(options.dbinBytes, (dPtr, dLen) =>
      this.withF64(options.xi, (xPtr, xLen) =>
        this.withF32(options.dryL.subarray(0, n), (dlPtr) =>
          this.withF32(options.dryR.subarray(0, n), (drPtr) =>
            this.withF32(options.wetL.subarray(0, n), (wlPtr) =>
              this.withF32(options.wetR.subarray(0, n), (wrPtr) => {
                this.checkRc(
                  this.exports.dnam_wasm_trainer_eval_gra_shard(
                    dPtr,
                    dLen,
                    options.tier,
                    options.isStereo ? 1 : 0,
                    options.sampleRateHz,
                    xPtr,
                    xLen,
                    dlPtr,
                    drPtr,
                    wlPtr,
                    wrPtr,
                    n,
                  ),
                );
                return this.readResultF64Array();
              }),
            ),
          ),
        ),
      ),
    );
    return {
      loss: vals[0] ?? Number.NaN,
      adjGra81: vals.slice(1),
    };
  }

  /**
   * Applies canonically reduced `f64` tier gradients onto `dbinBytes` and returns deterministic
   * updated SONA v5.0 `.dnam-bin` bytes (`0-ULP` identical across `1` vs. `N` workers).
   */
  applyCanonicalStep(options: {
    readonly dbinBytes: Uint8Array;
    readonly tier: 0 | 1 | 2 | 3;
    readonly isStereo: boolean;
    readonly stepSize: number;
    readonly reducedGrads: Float64Array;
  }): Uint8Array {
    return this.withBytes(options.dbinBytes, (dPtr, dLen) =>
      this.withF64(options.reducedGrads, (gPtr, gLen) => {
        this.checkRc(
          this.exports.dnam_wasm_trainer_apply_canonical_step(
            dPtr,
            dLen,
            options.tier,
            options.isStereo ? 1 : 0,
            options.stepSize,
            gPtr,
            gLen,
          ),
        );
        const resPtr = this.exports.dnam_wasm_result_ptr();
        const resLen = this.exports.dnam_wasm_result_len();
        return this.u8().slice(resPtr, resPtr + resLen);
      }),
    );
  }
}
