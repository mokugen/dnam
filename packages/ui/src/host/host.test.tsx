import { describe, expect, it, vi } from "vitest";
import { page, userEvent } from "vitest/browser";
import { render } from "vitest-browser-react";
import { DnamAudioHostProvider, useDnamAudioHost } from "./context.js";
import {
  computeSonaV5PdcSamples,
  type DnamTrainerTelemetrySnapshot,
  describeSonaV5FidelityChain,
  SONA_V5_TIER_CAPABILITIES,
} from "./types.js";
import { WebAudioWorkletHost } from "./web_worklet_host.js";

function HostProbe() {
  const { host, telemetry, setParameter, setSwitchIndex } = useDnamAudioHost();
  return (
    <div>
      <span data-testid="host-kind">{host.kind}</span>
      <span data-testid="host-sr">{telemetry.sampleRateHz}</span>
      <span data-testid="host-bypass">{telemetry.bypassActive ? "bypassed" : "active"}</span>
      <button
        type="button"
        onClick={() => {
          setParameter("drive", 7.25);
          setSwitchIndex("voice", 1);
        }}
      >
        Mutate Host
      </button>
    </div>
  );
}

describe("WebAudioWorkletHost and DnamAudioHostProvider", () => {
  it("manages parameters, switches, telemetry snapshots, and listener unsubscription", () => {
    const onParam = vi.fn();
    const onSwitch = vi.fn();
    const host = new WebAudioWorkletHost({
      initialParameters: { drive: 5.0 },
      initialSwitches: { voice: 1 },
      onParameterChange: onParam,
      onSwitchChange: onSwitch,
    });

    expect(host.getParameter("drive")).toBe(5.0);
    expect(host.getParameter("unknown")).toBe(0.5);
    expect(host.getSwitchIndex("voice")).toBe(1);
    expect(host.getSwitchIndex("unknown")).toBe(0);
    expect(host.getTier()).toBe("full");
    expect(host.getMaxSupportedTier()).toBe("ultra");
    expect(host.getOfflineBounce()).toBe(false);
    expect(host.getRenderMode()).toBe("live");
    expect(host.getTelemetry().latencySamples).toBe(20);
    expect(host.getMaximizeTierOnBounce()).toBe(true);
    expect(SONA_V5_TIER_CAPABILITIES.lite).toMatchObject({
      strips: 1,
      stereoLanes: 8,
      varproCols: 30,
      coupledBiquadsPerCh: 24,
      postS3ModalBiquadsPerCh: 8,
      tReflectionTaps: 16,
      transportLines: 4,
    });
    expect(SONA_V5_TIER_CAPABILITIES.full).toMatchObject({
      strips: 2,
      stereoLanes: 16,
      varproCols: 58,
      coupledBiquadsPerCh: 48,
      postS3ModalBiquadsPerCh: 16,
      tReflectionTaps: 32,
      transportLines: 8,
    });
    expect(SONA_V5_TIER_CAPABILITIES.pro).toMatchObject({
      strips: 4,
      stereoLanes: 32,
      varproCols: 114,
      coupledBiquadsPerCh: 96,
      postS3ModalBiquadsPerCh: 32,
      tReflectionTaps: 48,
      transportLines: 12,
    });
    expect(SONA_V5_TIER_CAPABILITIES.ultra).toMatchObject({
      strips: 8,
      stereoLanes: 64,
      varproCols: 226,
      coupledBiquadsPerCh: 192,
      postS3ModalBiquadsPerCh: 64,
      tReflectionTaps: 64,
      transportLines: 16,
    });
    expect(computeSonaV5PdcSamples(48_000, "live")).toBe(20);
    expect(computeSonaV5PdcSamples(48_000, "master")).toBe(38);
    expect(computeSonaV5PdcSamples(192_000, "live")).toBe(20);
    expect(computeSonaV5PdcSamples(192_000, "master")).toBe(32);
    expect(computeSonaV5PdcSamples(384_000, "live")).toBe(3);
    expect(computeSonaV5PdcSamples(384_000, "master")).toBe(3);
    expect(describeSonaV5FidelityChain(48_000, "live")).toContain("HB31_LIVE");
    expect(describeSonaV5FidelityChain(48_000, "master")).toContain("DECIM63_MASTER");
    expect(describeSonaV5FidelityChain(192_000, "live")).toContain("DECIM47_LIVE");
    expect(describeSonaV5FidelityChain(384_000, "live")).toContain("352.8/384 kHz");

    host.setMaxSupportedTier("pro");
    host.setTier("ultra");
    expect(host.getTier()).toBe("pro");
    host.setOfflineBounce(true);
    expect(host.getRenderMode()).toBe("master");
    expect(host.getTelemetry().latencySamples).toBe(38);
    expect(host.getTelemetry().effectiveTier).toBe("pro");
    host.setRenderMode("live");
    expect(host.getOfflineBounce()).toBe(false);
    expect(host.getTelemetry().latencySamples).toBe(20);
    host.setMaximizeTierOnBounce(false);
    expect(host.getMaximizeTierOnBounce()).toBe(false);

    const snapshots: number[] = [];
    const unsubscribe = host.subscribe((snap) => {
      snapshots.push(snap.mahalanobisR2);
    });

    host.setParameter("drive", 8.0);
    host.setParameter("nanParam", Number.NaN);
    host.setSwitchIndex("voice", 2);
    expect(onParam).toHaveBeenCalledWith("drive", 8.0);
    expect(onSwitch).toHaveBeenCalledWith("voice", 2);
    expect(snapshots.length).toBeGreaterThanOrEqual(2);

    unsubscribe();
    const prevCount = snapshots.length;
    host.updateTelemetry({ bypassActive: true });
    expect(snapshots.length).toBe(prevCount);
    expect(host.getTelemetry().bypassActive).toBe(true);

    // Attach a TrainerSession-like telemetry emitter and verify live forwarding + unsubscribe.
    const trainerListeners = new Set<(snap: DnamTrainerTelemetrySnapshot) => void>();
    let currentTrainer: DnamTrainerTelemetrySnapshot = {
      activeBackend: "WASM SIMD128 Worker (SharedArrayBuffer)",
      crossOriginIsolated: true,
      sharedArrayBufferActive: true,
      computeWorkerCount: 4,
      webgpuAvailable: false,
      crashRespawnCount: 0,
    };
    const detachTrainer = host.attachTrainerSession({
      getTelemetry: () => currentTrainer,
      subscribeTelemetry: (listener) => {
        trainerListeners.add(listener);
        return () => {
          trainerListeners.delete(listener);
        };
      },
    });
    expect(host.getTelemetry().trainerBackend).toBe("WASM SIMD128 Worker (SharedArrayBuffer)");
    expect(host.getTelemetry().crossOriginIsolated).toBe(true);
    expect(host.getTelemetry().sharedArrayBufferActive).toBe(true);
    expect(host.getTelemetry().trainerWorkerCount).toBe(4);

    currentTrainer = {
      activeBackend: "Desktop WebGPU Worker",
      crossOriginIsolated: true,
      sharedArrayBufferActive: true,
      computeWorkerCount: 2,
      webgpuAvailable: true,
      crashRespawnCount: 1,
    };
    for (const listener of trainerListeners) {
      listener(currentTrainer);
    }
    expect(host.getTelemetry().trainerBackend).toBe("Desktop WebGPU Worker");
    expect(host.getTelemetry().trainerWebGpuAvailable).toBe(true);
    expect(host.getTelemetry().trainerCrashRespawnCount).toBe(1);
    detachTrainer();
    expect(trainerListeners.size).toBe(0);
  });

  it("mounts DnamAudioHostProvider and reacts to live telemetry updates", async () => {
    const customHost = new WebAudioWorkletHost({ sampleRateHz: 96_000 });
    await render(
      <DnamAudioHostProvider host={customHost}>
        <HostProbe />
      </DnamAudioHostProvider>,
    );

    await expect.element(page.getByTestId("host-sr")).toHaveTextContent("96000");
    await expect.element(page.getByTestId("host-bypass")).toHaveTextContent("active");

    await userEvent.click(page.getByRole("button", { name: "Mutate Host" }));
    expect(customHost.getParameter("drive")).toBe(7.25);
    expect(customHost.getSwitchIndex("voice")).toBe(1);

    customHost.updateTelemetry({ bypassActive: true });
    await expect.element(page.getByTestId("host-bypass")).toHaveTextContent("bypassed");
  });

  it("falls back to default WebAudioWorkletHost when provider omits host prop", async () => {
    await render(
      <DnamAudioHostProvider>
        <HostProbe />
      </DnamAudioHostProvider>,
    );
    await expect.element(page.getByTestId("host-sr")).toHaveTextContent("48000");
  });
});
