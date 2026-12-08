/**
 * Unit tests for `src/trainer/webgpu-driver.ts` (planner bounds, `< 1 ms` startup probes,
 * graceful fallback when `navigator.gpu` is missing/broken, and pipelined Ozaki -> WASM `VarPro`).
 */

import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
import { instantiateWorkerTrainerWasm } from "./cpu-fallback.js";
import {
  TRAINER_BROWSER_WEBGPU_BUDGET_BYTES,
  TRAINER_MAX_WEBGPU_BINDING_BYTES,
} from "./shared-progress.js";
import {
  MIN_WEBGPU_WORKGROUP_SRAM_BYTES,
  planWebGpuCoreScanExecution,
  prepareBrowserWgsl,
  probeAndInitWebGpuTrainer,
  type WebGpuBufferLike,
  type WebGpuDeviceLike,
  type WebGpuNavigatorLike,
} from "./webgpu-driver.js";

function readWorkerTrainerWasmBytes(): Uint8Array {
  const mode = process.env["DNAM_BUILD_PROFILE"] === "release" ? "release" : "debug";
  const path = resolve(import.meta.dirname, `../../dist/wasm/${mode}/dnam_capture_worker.wasm`);
  return new Uint8Array(readFileSync(path));
}

function makeMockBuffer(data?: ArrayBuffer): WebGpuBufferLike {
  const backing = data ?? new ArrayBuffer(64);
  return {
    async mapAsync() {},
    getMappedRange(offset = 0, size = backing.byteLength - offset) {
      return backing.slice(offset, offset + size);
    },
    unmap() {},
    destroy() {},
  };
}

describe("trainer/webgpu-driver planner, probes & Ozaki VarPro pipeline", () => {
  it("enforces <= 128 MiB binding and <= 1.5 GiB WebGPU worker memory plans", () => {
    const small = planWebGpuCoreScanExecution(600, 4, 2, false);
    expect(small.mode).toBe("resident-batched");
    expect(small.peakTotalBytes).toBeLessThanOrEqual(TRAINER_BROWSER_WEBGPU_BUDGET_BYTES);

    const large = planWebGpuCoreScanExecution(192_000, 8, 16, true);
    expect(large.mode).toBe("streamed");
    expect(large.maxSingleBindingBytes).toBeLessThanOrEqual(TRAINER_MAX_WEBGPU_BINDING_BYTES);
    expect(large.peakTotalBytes).toBeLessThanOrEqual(TRAINER_BROWSER_WEBGPU_BUDGET_BYTES);

    expect(prepareBrowserWgsl("fn x() { subgroupAdd(1.0); }", true)).toContain(
      "enable subgroups;\n",
    );
    expect(prepareBrowserWgsl("fn x() {}", true)).toBe("fn x() {}");
  });

  it("handles absent navigator.gpu, low SRAM, and probe failures gracefully", async () => {
    const missing = await probeAndInitWebGpuTrainer({ navigatorObj: {} });
    expect(missing.driver).toBeNull();
    expect(missing.probe.available).toBe(false);

    const nullAdapter = await probeAndInitWebGpuTrainer({
      navigatorObj: {
        gpu: {
          async requestAdapter() {
            return null;
          },
        },
      },
    });
    expect(nullAdapter.driver).toBeNull();

    const lowSram = await probeAndInitWebGpuTrainer({
      navigatorObj: {
        gpu: {
          async requestAdapter() {
            return {
              limits: { maxComputeWorkgroupStorageSize: MIN_WEBGPU_WORKGROUP_SRAM_BYTES - 1 },
              async requestDevice() {
                return null;
              },
            };
          },
        },
      },
    });
    expect(lowSram.driver).toBeNull();
    expect(lowSram.probe.reason).toContain("Insufficient workgroup SRAM");

    // Failing Ozaki i32 probe triggers clean fallback.
    const badWords = new Int32Array([0, 0, 999]).buffer;
    const badDevice: WebGpuDeviceLike = {
      limits: {
        maxComputeWorkgroupStorageSize: 32_768,
        maxStorageBufferBindingSize: TRAINER_MAX_WEBGPU_BINDING_BYTES,
      },
      createShaderModule() {
        return {};
      },
      async createComputePipelineAsync() {
        return { getBindGroupLayout: () => ({}) };
      },
      createBuffer() {
        return makeMockBuffer(badWords);
      },
      createBindGroup() {
        return {};
      },
      createCommandEncoder() {
        return {
          beginComputePass() {
            return {
              setPipeline() {},
              setBindGroup() {},
              dispatchWorkgroups() {},
              end() {},
            };
          },
          copyBufferToBuffer() {},
          finish() {
            return {};
          },
        };
      },
      queue: { writeBuffer() {}, submit() {} },
    };
    const badProbe = await probeAndInitWebGpuTrainer({
      navigatorObj: {
        gpu: {
          async requestAdapter() {
            return {
              limits: badDevice.limits,
              async requestDevice() {
                return badDevice;
              },
            };
          },
        },
      },
    });
    expect(badProbe.driver).toBeNull();
    expect(badProbe.probe.reason).toContain("Startup i32 Ozaki probe mismatch");
  });

  it("pipelines WebGPU staging Ozaki readback into dnam_capture_worker.wasm f64 VarPro", async () => {
    const expectedWords = new Int32Array([0, 0, 128 * -64]).buffer;
    const mockDevice: WebGpuDeviceLike = {
      limits: {
        maxComputeWorkgroupStorageSize: 32_768,
        maxStorageBufferBindingSize: TRAINER_MAX_WEBGPU_BINDING_BYTES,
      },
      createShaderModule() {
        return {};
      },
      async createComputePipelineAsync() {
        return { getBindGroupLayout: () => ({}) };
      },
      createBuffer() {
        return makeMockBuffer(expectedWords);
      },
      createBindGroup() {
        return {};
      },
      createCommandEncoder() {
        return {
          beginComputePass() {
            return {
              setPipeline() {},
              setBindGroup() {},
              dispatchWorkgroups() {},
              end() {},
            };
          },
          copyBufferToBuffer() {},
          finish() {
            return {};
          },
        };
      },
      queue: { writeBuffer() {}, submit() {} },
      destroy() {},
    };

    const nav: WebGpuNavigatorLike = {
      gpu: {
        async requestAdapter() {
          return {
            features: new Set(["subgroups"]),
            limits: mockDevice.limits,
            async requestDevice() {
              return mockDevice;
            },
          };
        },
      },
    };

    const { driver, probe } = await probeAndInitWebGpuTrainer({
      navigatorObj: nav,
      wgslSources: { ozaki_gram_rhs_i32: "fn dummy() { subgroupAdd(1.0); }" },
    });
    expect(probe.available).toBe(true);
    expect(probe.supportsSubgroups).toBe(true);
    expect(driver).not.toBeNull();

    if (driver) {
      const wasm = await instantiateWorkerTrainerWasm({ bytes: readWorkerTrainerWasmBytes() });
      const scaleP48 = 2 ** 48;
      const encodeVal = (v: number): readonly [number, number, number, number] => {
        const scaled = BigInt(Math.round(v * scaleP48));
        const hi = scaled >> 16n;
        const lo = scaled - (hi << 16n);
        const mask32 = 0xffff_ffffn;
        return [
          Number(hi & mask32),
          Number((hi >> 32n) & mask32),
          Number(lo & mask32),
          Number((lo >> 32n) & mask32),
        ];
      };
      const packed = new Uint32Array([
        ...encodeVal(4.0),
        ...encodeVal(1.0),
        ...encodeVal(3.0),
        ...encodeVal(6.0),
        ...encodeVal(5.0),
      ]);
      const staging = makeMockBuffer(packed.buffer.slice(0));
      const weights = await driver.readbackOzakiAndSolveVarpro(
        wasm,
        staging,
        packed.byteLength,
        new Float32Array([1, 1, 1, 1, 1, 1]),
        2,
        1,
        1e-12,
      );
      expect(weights[0]).toBeCloseTo(13 / 11, 8);
      expect(weights[1]).toBeCloseTo(14 / 11, 8);
      driver.dispose();
    }

    const nullDevice = await probeAndInitWebGpuTrainer({
      navigatorObj: {
        gpu: {
          async requestAdapter() {
            return {
              limits: mockDevice.limits,
              async requestDevice() {
                return null;
              },
            };
          },
        },
      },
    });
    expect(nullDevice.driver).toBeNull();
    expect(nullDevice.probe.reason).toContain("requestDevice returned null");

    const prevFetch = globalThis.fetch;
    try {
      globalThis.fetch = (async () =>
        new Response("fn kernel() { subgroupAdd(1.0); }", { status: 200 })) as typeof fetch;
      const fetchedGpu = await probeAndInitWebGpuTrainer({
        navigatorObj: nav,
        wgslBaseUrl: "https://studio.local/sona-wgsl/",
      });
      expect(fetchedGpu.probe.available).toBe(true);
      expect(fetchedGpu.driver?.shaderModules.size).toBeGreaterThan(0);
      fetchedGpu.driver?.dispose();
    } finally {
      globalThis.fetch = prevFetch;
    }
  });
});
