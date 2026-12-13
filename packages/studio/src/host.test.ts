import { describe, expect, it, vi } from "vitest";
import { TauriNativeAudioHost } from "./host.js";
import { StudioIpcClient } from "./ipc.js";

describe("TauriNativeAudioHost", () => {
  it("synchronizes parameters, switches, and telemetry over StudioIpcClient", () => {
    const transport = vi.fn(async (command: string, args: Record<string, unknown>) => ({
      ok: true,
      data: { command, args },
    }));
    const client = new StudioIpcClient(transport);
    const host = new TauriNativeAudioHost({
      backend: "arm-sme",
      sampleRateHz: 48_000,
      ipcClient: client,
    });

    expect(host.kind).toBe("tauri-native");
    expect(host.getParameter("drive")).toBe(5.0);
    expect(host.getSwitchIndex("voice")).toBe(0);

    const seenR2: number[] = [];
    const unsub = host.subscribe((snap) => {
      seenR2.push(snap.mahalanobisR2);
    });

    host.setParameter("drive", 8.0);
    host.setParameter("drive", Number.NaN);
    host.setSwitchIndex("voice", 2);
    expect(host.getSwitchIndex("voice")).toBe(2);
    expect(host.getTier()).toBe("full");
    expect(host.getMaxSupportedTier()).toBe("ultra");
    host.setMaxSupportedTier("pro");
    host.setTier("ultra");
    expect(host.getTier()).toBe("pro");
    host.setOfflineBounce(true);
    expect(host.getOfflineBounce()).toBe(true);
    expect(host.getRenderMode()).toBe("master");
    expect(host.getTelemetry().latencySamples).toBe(38);
    expect(host.getTelemetry().effectiveTier).toBe("pro");
    host.setRenderMode("live");
    expect(host.getOfflineBounce()).toBe(false);
    expect(host.getRenderMode()).toBe("live");
    expect(host.getTelemetry().latencySamples).toBe(20);
    host.setMaximizeTierOnBounce(false);
    expect(host.getMaximizeTierOnBounce()).toBe(false);
    expect(seenR2.length).toBeGreaterThanOrEqual(2);
    expect(host.getTelemetry().sampleRateHz).toBe(48_000);

    const trainerListeners = new Set<
      (snap: {
        readonly activeBackend: "WASM SIMD128 Worker (SharedArrayBuffer)";
        readonly crossOriginIsolated: boolean;
        readonly sharedArrayBufferActive: boolean;
        readonly computeWorkerCount: number;
        readonly webgpuAvailable: boolean;
        readonly crashRespawnCount: number;
      }) => void
    >();
    const snap = {
      activeBackend: "WASM SIMD128 Worker (SharedArrayBuffer)" as const,
      crossOriginIsolated: true,
      sharedArrayBufferActive: true,
      computeWorkerCount: 4,
      webgpuAvailable: false,
      crashRespawnCount: 0,
    };
    const detach = host.attachTrainerSession({
      getTelemetry: () => snap,
      subscribeTelemetry: (listener) => {
        trainerListeners.add(listener);
        return () => {
          trainerListeners.delete(listener);
        };
      },
    });
    expect(host.getTelemetry().trainerBackend).toBe("WASM SIMD128 Worker (SharedArrayBuffer)");
    expect(host.getTelemetry().trainerWorkerCount).toBe(4);
    for (const listener of trainerListeners) {
      listener({ ...snap, computeWorkerCount: 2 });
    }
    expect(host.getTelemetry().trainerWorkerCount).toBe(2);
    detach();
    unsub();

    // Clamps > f32::MAX, sanitizes NaN switch index, and suppresses rejected IPC promises cleanly
    const failingClient = new StudioIpcClient(async () => {
      throw new Error("simulated IPC failure");
    });
    const resilientHost = new TauriNativeAudioHost({ ipcClient: failingClient });
    resilientHost.setParameter("drive", 1e300);
    expect(resilientHost.getParameter("drive")).toBeLessThanOrEqual(3.4028234663852886e38);
    resilientHost.setSwitchIndex("voice", Number.NaN);
    expect(resilientHost.getSwitchIndex("voice")).toBe(0);
  });
});
