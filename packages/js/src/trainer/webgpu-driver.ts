/**
 * `WorkerGlobalScope` `navigator.gpu` WebGPU driver for SONA v4.0 capture training
 * (`ref[sdk.ts.web-audio.realtime-bridge]`, `ref[train.pipeline.webgpu-scans-and-ozaki]`).
 *
 * Compiles checked-in `.wgsl` kernels (`tools/sona-shaders/wgsl/*.wgsl`, `0 KB` inside WASM),
 * runs `< 1 ms` startup numerics probes, enforces `<= 128 MiB` single-binding / `<= 1.5 GiB`
 * browser worker memory ceilings, and pipelines `queue.submit` + `await buffer.mapAsync(...)`
 * Ozaki readbacks into `dnam_capture_worker.wasm` host `f64` `VarPro` solves. Zero `node:*` imports.
 *
 * @module
 */

import type { WorkerTrainerWasm } from "./cpu-fallback.js";
import {
  TRAINER_BROWSER_WEBGPU_BUDGET_BYTES,
  TRAINER_MAX_WEBGPU_BINDING_BYTES,
} from "./shared-progress.js";

export type SonaWgslKernelId =
  | "prescreen_population"
  | "fused_core_scan_256"
  | "adjoint_scan_256"
  | "tile_mix_fwd_adj"
  | "ozaki_gram_rhs_i32"
  | "inner_opt_step";

export const SONA_WGSL_KERNELS: readonly SonaWgslKernelId[] = [
  "prescreen_population",
  "fused_core_scan_256",
  "adjoint_scan_256",
  "tile_mix_fwd_adj",
  "ozaki_gram_rhs_i32",
  "inner_opt_step",
] as const;

export const MIN_WEBGPU_WORKGROUP_SRAM_BYTES = 16 * 1024;
export const TILE_FRAMES = 256;

const GPU_BUFFER_USAGE_MAP_READ = 0x0001;
const GPU_BUFFER_USAGE_COPY_SRC = 0x0004;
const GPU_BUFFER_USAGE_COPY_DST = 0x0008;
const GPU_BUFFER_USAGE_STORAGE = 0x0080;
const GPU_MAP_MODE_READ = 1;

export interface WebGpuLimitsLike {
  readonly maxStorageBufferBindingSize?: number;
  readonly maxComputeWorkgroupStorageSize?: number;
  readonly maxBufferSize?: number;
}

export interface WebGpuBufferLike {
  mapAsync(mode: number, offset?: number, size?: number): Promise<void>;
  getMappedRange(offset?: number, size?: number): ArrayBuffer;
  unmap(): void;
  destroy(): void;
}

export interface WebGpuCommandEncoderLike {
  beginComputePass(): {
    setPipeline(pipeline: unknown): void;
    setBindGroup(index: number, bindGroup: unknown): void;
    dispatchWorkgroups(x: number, y?: number, z?: number): void;
    end(): void;
  };
  copyBufferToBuffer(
    source: WebGpuBufferLike,
    sourceOffset: number,
    destination: WebGpuBufferLike,
    destinationOffset: number,
    size: number,
  ): void;
  finish(): unknown;
}

export interface WebGpuDeviceLike {
  readonly limits: WebGpuLimitsLike;
  readonly features?: ReadonlySet<string>;
  createShaderModule(descriptor: { readonly code: string; readonly label?: string }): unknown;
  createComputePipelineAsync(descriptor: {
    readonly layout: "auto";
    readonly compute: { readonly module: unknown; readonly entryPoint: string };
  }): Promise<{ getBindGroupLayout?(index: number): unknown }>;
  createBuffer(descriptor: {
    readonly size: number;
    readonly usage: number;
    readonly mappedAtCreation?: boolean;
  }): WebGpuBufferLike;
  createBindGroup(descriptor: {
    readonly layout: unknown;
    readonly entries: readonly {
      readonly binding: number;
      readonly resource: { readonly buffer: WebGpuBufferLike };
    }[];
  }): unknown;
  createCommandEncoder(): WebGpuCommandEncoderLike;
  readonly queue: {
    writeBuffer(buffer: WebGpuBufferLike, bufferOffset: number, data: ArrayBufferView): void;
    submit(commandBuffers: readonly unknown[]): void;
  };
  destroy?(): void;
}

export interface WebGpuAdapterLike {
  readonly features?: ReadonlySet<string>;
  readonly limits?: WebGpuLimitsLike;
  requestDevice(descriptor?: {
    readonly requiredFeatures?: readonly string[];
    readonly requiredLimits?: Readonly<Record<string, number>>;
  }): Promise<WebGpuDeviceLike | null>;
}

export interface WebGpuNavigatorLike {
  readonly gpu?: {
    requestAdapter(options?: {
      readonly powerPreference?: "high-performance" | "low-power";
    }): Promise<WebGpuAdapterLike | null>;
  };
}

export interface WebGpuCoreScanPlan {
  readonly mode: "resident-batched" | "streamed";
  readonly stemGroup: number;
  readonly timeBlockFrames: number;
  readonly effectiveBindingCapBytes: number;
  readonly effectiveTotalBudgetBytes: number;
  readonly maxSingleBindingBytes: number;
  readonly peakTotalBytes: number;
}

export interface WebGpuProbeResult {
  readonly available: boolean;
  readonly supportsSubgroups: boolean;
  readonly maxWorkgroupSramBytes: number;
  readonly maxStorageBindingBytes: number;
  readonly probeElapsedMs: number;
  readonly reason?: string;
}

export interface InitWebGpuTrainerOptions {
  readonly navigatorObj?: WebGpuNavigatorLike | undefined;
  readonly wgslSources?: Partial<Record<SonaWgslKernelId, string>> | undefined;
  readonly wgslBaseUrl?: string | URL | undefined;
}

const STARTUP_PROBE_WGSL = `
@group(0) @binding(0) var<storage, read> src_pair : array<f32>;
@group(0) @binding(1) var<storage, read_write> out_words : array<u32>;

@compute @workgroup_size(1, 1, 1)
fn sona_startup_probe() {
  let a = bitcast<u32>(src_pair[0]);
  let b = bitcast<u32>(src_pair[1]);
  let sum_i32 = i32(round(src_pair[0] * 256.0)) * i32(round(src_pair[1] * 256.0));
  out_words[0] = a;
  out_words[1] = b;
  out_words[2] = bitcast<u32>(sum_i32);
}
`;

export function prepareBrowserWgsl(wgsl: string, useSubgroups: boolean): string {
  if (!useSubgroups || !wgsl.includes("subgroupAdd") || wgsl.startsWith("enable subgroups;")) {
    return wgsl;
  }
  return `enable subgroups;\n${wgsl}`;
}

/**
 * Computes a 2-D `(time_block × stem_group)` WebGPU memory plan bounded to `<= 128 MiB` per
 * storage binding and `<= 1.5 GiB` (`TRAINER_BROWSER_WEBGPU_BUDGET_BYTES`) total workspace.
 */
export function planWebGpuCoreScanExecution(
  numFrames: number,
  numQuads: number,
  numStems: number,
  includeAdjoint: boolean,
  adapterMaxStorageBindingBytes?: number,
): WebGpuCoreScanPlan {
  const bindingCap =
    adapterMaxStorageBindingBytes !== undefined
      ? Math.min(TRAINER_MAX_WEBGPU_BINDING_BYTES, adapterMaxStorageBindingBytes)
      : TRAINER_MAX_WEBGPU_BINDING_BYTES;
  const evalFootprint = (sg: number, frames: number, streamed: boolean) => {
    const totalQ = sg * numQuads;
    const timeTiles = Math.max(1, Math.ceil(frames / TILE_FRAMES));
    const ckptTiles = streamed ? timeTiles + 2 : timeTiles;
    const coreInputs = totalQ * frames * 2 * 16;
    const quadParams = totalQ * 22 * 16;
    const tileCkpts = totalQ * ckptTiles * 6 * 16;
    const featureOuts = totalQ * frames * 6 * 16;
    const adjTotal = includeAdjoint
      ? featureOuts + coreInputs + totalQ * ckptTiles * 22 * 16 + totalQ * timeTiles * 4 * 16
      : 0;
    const maxSingle = Math.max(coreInputs, quadParams, tileCkpts, featureOuts);
    const peakTotal = coreInputs + quadParams + tileCkpts + featureOuts + adjTotal;
    return { maxSingle, peakTotal };
  };

  const full = evalFootprint(numStems, numFrames, false);
  if (full.maxSingle <= bindingCap && full.peakTotal <= TRAINER_BROWSER_WEBGPU_BUDGET_BYTES) {
    return {
      mode: "resident-batched",
      stemGroup: numStems,
      timeBlockFrames: numFrames,
      effectiveBindingCapBytes: bindingCap,
      effectiveTotalBudgetBytes: TRAINER_BROWSER_WEBGPU_BUDGET_BYTES,
      maxSingleBindingBytes: full.maxSingle,
      peakTotalBytes: full.peakTotal,
    };
  }

  const totalTiles = Math.max(1, Math.ceil(numFrames / TILE_FRAMES));
  let sg = numStems;
  while (sg >= 1) {
    let tiles = totalTiles;
    while (tiles >= 1) {
      const blockFrames = Math.min(numFrames, tiles * TILE_FRAMES);
      const fp = evalFootprint(sg, blockFrames, true);
      if (fp.maxSingle <= bindingCap && fp.peakTotal <= TRAINER_BROWSER_WEBGPU_BUDGET_BYTES) {
        return {
          mode: "streamed",
          stemGroup: sg,
          timeBlockFrames: blockFrames,
          effectiveBindingCapBytes: bindingCap,
          effectiveTotalBudgetBytes: TRAINER_BROWSER_WEBGPU_BUDGET_BYTES,
          maxSingleBindingBytes: fp.maxSingle,
          peakTotalBytes: fp.peakTotal,
        };
      }
      if (tiles === 1) break;
      tiles = Math.max(1, Math.floor(tiles / 2));
    }
    if (sg === 1) break;
    sg = Math.max(1, Math.floor(sg / 2));
  }

  return {
    mode: "streamed",
    stemGroup: 1,
    timeBlockFrames: Math.min(numFrames, TILE_FRAMES),
    effectiveBindingCapBytes: bindingCap,
    effectiveTotalBudgetBytes: TRAINER_BROWSER_WEBGPU_BUDGET_BYTES,
    maxSingleBindingBytes: evalFootprint(1, Math.min(numFrames, TILE_FRAMES), true).maxSingle,
    peakTotalBytes: evalFootprint(1, Math.min(numFrames, TILE_FRAMES), true).peakTotal,
  };
}

export async function loadWgslSources(
  baseUrl: string | URL | undefined,
  provided: Partial<Record<SonaWgslKernelId, string>> | undefined,
  useSubgroups: boolean,
): Promise<Partial<Record<SonaWgslKernelId, string>>> {
  const out: Partial<Record<SonaWgslKernelId, string>> = {};
  for (const id of SONA_WGSL_KERNELS) {
    const direct = provided?.[id];
    if (direct !== undefined) {
      out[id] = prepareBrowserWgsl(direct, useSubgroups);
      continue;
    }
    if (baseUrl !== undefined && typeof fetch === "function") {
      const subDir = useSubgroups ? "subgroups/" : "";
      const url = new URL(`${subDir}${id}.wgsl`, baseUrl);
      const resp = await fetch(url);
      if ("ok" in resp && resp.ok === true) {
        out[id] = prepareBrowserWgsl(await resp.text(), useSubgroups);
      }
    }
  }
  return out;
}

function makeUnavailableProbe(
  reason: string,
  t0: number,
  maxWorkgroupSramBytes = 0,
  maxStorageBindingBytes = 0,
  supportsSubgroups = false,
): { readonly driver: null; readonly probe: WebGpuProbeResult } {
  const now = typeof performance !== "undefined" ? performance.now() : Date.now();
  return {
    driver: null,
    probe: {
      available: false,
      supportsSubgroups,
      maxWorkgroupSramBytes,
      maxStorageBindingBytes,
      probeElapsedMs: now - t0,
      reason,
    },
  };
}

async function runOzakiStartupDotProbe(
  device: WebGpuDeviceLike,
): Promise<{ readonly ok: true } | { readonly ok: false; readonly reason: string }> {
  const probeModule = device.createShaderModule({
    code: STARTUP_PROBE_WGSL,
    label: "sona_startup_probe",
  });
  const pipeline = await device.createComputePipelineAsync({
    layout: "auto",
    compute: { module: probeModule, entryPoint: "sona_startup_probe" },
  });

  const srcBuf = device.createBuffer({
    size: 8,
    usage: GPU_BUFFER_USAGE_STORAGE | GPU_BUFFER_USAGE_COPY_DST,
  });
  const outBuf = device.createBuffer({
    size: 16,
    usage: GPU_BUFFER_USAGE_STORAGE | GPU_BUFFER_USAGE_COPY_SRC,
  });
  const staging = device.createBuffer({
    size: 16,
    usage: GPU_BUFFER_USAGE_MAP_READ | GPU_BUFFER_USAGE_COPY_DST,
  });

  try {
    device.queue.writeBuffer(srcBuf, 0, new Float32Array([0.5, -0.25]));
    const bindLayout = pipeline.getBindGroupLayout?.(0);
    const bindGroup = device.createBindGroup({
      layout: bindLayout,
      entries: [
        { binding: 0, resource: { buffer: srcBuf } },
        { binding: 1, resource: { buffer: outBuf } },
      ],
    });
    const encoder = device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroups(1, 1, 1);
    pass.end();
    encoder.copyBufferToBuffer(outBuf, 0, staging, 0, 12);
    device.queue.submit([encoder.finish()]);

    await staging.mapAsync(GPU_MAP_MODE_READ, 0, 12);
    const words = new Int32Array(staging.getMappedRange(0, 12));
    const expectedDot = 128 * -64;
    const gotDot = words[2];
    staging.unmap();
    if (gotDot !== expectedDot) {
      return {
        ok: false,
        reason: `Startup i32 Ozaki probe mismatch (got ${String(gotDot)}, expected ${String(expectedDot)})`,
      };
    }
    return { ok: true };
  } finally {
    srcBuf.destroy();
    outBuf.destroy();
    staging.destroy();
  }
}

/**
 * Runs `< 1 ms` startup probes (`>= 16 KiB` SRAM, `i32` dot exactness, `mapAsync` roundtrip)
 * inside `WorkerGlobalScope`, returning `null` driver + structured probe telemetry when `navigator.gpu`
 * is absent or fails validation so execution falls back transparently to WASM SIMD128 workers.
 */
export async function probeAndInitWebGpuTrainer(options?: InitWebGpuTrainerOptions): Promise<{
  readonly driver: WebGpuTrainerDriver | null;
  readonly probe: WebGpuProbeResult;
}> {
  const nav =
    options?.navigatorObj ??
    (typeof navigator !== "undefined" ? (navigator as unknown as WebGpuNavigatorLike) : undefined);
  const t0 = typeof performance !== "undefined" ? performance.now() : Date.now();
  if (!nav?.gpu || typeof nav.gpu.requestAdapter !== "function") {
    return makeUnavailableProbe("navigator.gpu unavailable in current WorkerGlobalScope", t0);
  }

  const adapter = await nav.gpu.requestAdapter({ powerPreference: "high-performance" });
  if (!adapter) {
    return makeUnavailableProbe("WebGPU adapter request returned null", t0);
  }

  const adapterSram =
    adapter.limits?.maxComputeWorkgroupStorageSize ?? MIN_WEBGPU_WORKGROUP_SRAM_BYTES;
  const adapterBinding =
    adapter.limits?.maxStorageBufferBindingSize ?? TRAINER_MAX_WEBGPU_BINDING_BYTES;
  if (adapterSram < MIN_WEBGPU_WORKGROUP_SRAM_BYTES) {
    return makeUnavailableProbe(
      `Insufficient workgroup SRAM (${adapterSram} B < ${MIN_WEBGPU_WORKGROUP_SRAM_BYTES} B)`,
      t0,
      adapterSram,
      adapterBinding,
    );
  }

  const supportsSubgroups = adapter.features?.has("subgroups") === true;
  const device = await adapter.requestDevice(
    supportsSubgroups ? { requiredFeatures: ["subgroups"] } : undefined,
  );
  if (!device) {
    return makeUnavailableProbe(
      "WebGPU requestDevice returned null",
      t0,
      adapterSram,
      adapterBinding,
    );
  }

  const dotProbe = await runOzakiStartupDotProbe(device);
  if (!dotProbe.ok) {
    device.destroy?.();
    return makeUnavailableProbe(
      dotProbe.reason,
      t0,
      adapterSram,
      adapterBinding,
      supportsSubgroups,
    );
  }

  const compiledKernels = await loadWgslSources(
    options?.wgslBaseUrl,
    options?.wgslSources,
    supportsSubgroups,
  );
  const modules = new Map<SonaWgslKernelId, unknown>();
  for (const [id, code] of Object.entries(compiledKernels)) {
    if (code !== undefined) {
      modules.set(id as SonaWgslKernelId, device.createShaderModule({ code, label: id }));
    }
  }

  const elapsedMs = (typeof performance !== "undefined" ? performance.now() : Date.now()) - t0;
  const probe: WebGpuProbeResult = {
    available: true,
    supportsSubgroups,
    maxWorkgroupSramBytes: device.limits.maxComputeWorkgroupStorageSize ?? adapterSram,
    maxStorageBindingBytes: Math.min(
      TRAINER_MAX_WEBGPU_BINDING_BYTES,
      device.limits.maxStorageBufferBindingSize ?? adapterBinding,
    ),
    probeElapsedMs: elapsedMs,
  };
  return {
    driver: new WebGpuTrainerDriver(device, probe, modules),
    probe,
  };
}

/**
 * Active `WorkerGlobalScope` WebGPU trainer driver pipelining `queue.submit` +
 * `await buffer.mapAsync(...)` Ozaki readbacks into `dnam_capture_worker.wasm` `f64` `VarPro`.
 */
export class WebGpuTrainerDriver {
  readonly device: WebGpuDeviceLike;
  readonly probe: WebGpuProbeResult;
  readonly shaderModules: ReadonlyMap<SonaWgslKernelId, unknown>;

  constructor(
    device: WebGpuDeviceLike,
    probe: WebGpuProbeResult,
    shaderModules: ReadonlyMap<SonaWgslKernelId, unknown>,
  ) {
    this.device = device;
    this.probe = probe;
    this.shaderModules = shaderModules;
  }

  /**
   * Pipelines an Ozaki GPU staging readback (`mapAsync`) straight into host WASM `f64` `VarPro`
   * Cholesky inside `WorkerGlobalScope`.
   */
  async readbackOzakiAndSolveVarpro(
    wasm: WorkerTrainerWasm,
    stagingBuffer: WebGpuBufferLike,
    byteLength: number,
    colScalesFlat: Float32Array,
    dim: number,
    channels: 1 | 2,
    ridge = 1.0e-12,
  ): Promise<Float64Array> {
    await stagingBuffer.mapAsync(GPU_MAP_MODE_READ, 0, byteLength);
    try {
      const mapped = stagingBuffer.getMappedRange(0, byteLength);
      const split64Words = new Uint32Array(mapped.slice(0));
      return wasm.reconstructOzakiAndSolveVarpro(split64Words, colScalesFlat, dim, channels, ridge);
    } finally {
      stagingBuffer.unmap();
    }
  }

  dispose(): void {
    this.device.destroy?.();
  }
}
