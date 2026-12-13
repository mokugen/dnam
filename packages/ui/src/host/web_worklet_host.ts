import { clampNumber } from "../lib/utils.js";
import {
  clampTierToMaxSupported,
  computeSonaV5PdcSamples,
  type DnamAudioHost,
  type DnamBackendAcceleration,
  type DnamModelTier,
  type DnamRenderMode,
  type DnamTelemetrySnapshot,
  type DnamTrainerBackendLabel,
  type DnamTrainerSessionLike,
  type DnamTrainerTelemetrySnapshot,
} from "./types.js";

function isBrowserCrossOriginIsolated(): boolean {
  return (
    typeof globalThis !== "undefined" &&
    "crossOriginIsolated" in globalThis &&
    (globalThis as { crossOriginIsolated?: boolean }).crossOriginIsolated === true
  );
}

export interface WebAudioWorkletHostOptions {
  readonly sampleRateHz?: number | undefined;
  readonly controlRateHz?: number | undefined;
  readonly backend?: DnamBackendAcceleration | undefined;
  readonly initialTier?: DnamModelTier | undefined;
  readonly maxSupportedTier?: DnamModelTier | undefined;
  readonly offlineBounce?: boolean | undefined;
  readonly renderMode?: DnamRenderMode | undefined;
  readonly maximizeTierOnBounce?: boolean | undefined;
  readonly trainerBackend?: DnamTrainerBackendLabel | undefined;
  readonly initialParameters?: Readonly<Record<string, number>> | undefined;
  readonly initialSwitches?: Readonly<Record<string, number>> | undefined;
  readonly onParameterChange?: ((id: string, value: number) => void) | undefined;
  readonly onSwitchChange?: ((id: string, index: number) => void) | undefined;
}

/**
 * Browser / WebAudio `AudioWorklet` host implementation backed by WASM SIMD128.
 * Also serves as a deterministic in-memory host for testing and interactive documentation.
 */
export class WebAudioWorkletHost implements DnamAudioHost {
  public readonly kind = "web-worklet" as const;
  public readonly backend: DnamBackendAcceleration;
  private readonly parameters = new Map<string, number>();
  private readonly switches = new Map<string, number>();
  private readonly listeners = new Set<(snapshot: DnamTelemetrySnapshot) => void>();
  private readonly onParameterChange?: ((id: string, value: number) => void) | undefined;
  private readonly onSwitchChange?: ((id: string, index: number) => void) | undefined;
  private activeTier: DnamModelTier;
  private maxSupportedTier: DnamModelTier;
  private offlineBounce: boolean;
  private maximizeTierOnBounce: boolean;
  private telemetryState: DnamTelemetrySnapshot;

  public constructor(options: WebAudioWorkletHostOptions = {}) {
    this.backend = options.backend ?? "wasm-simd128";
    this.onParameterChange = options.onParameterChange;
    this.onSwitchChange = options.onSwitchChange;
    this.maxSupportedTier = options.maxSupportedTier ?? "ultra";
    this.activeTier = clampTierToMaxSupported(options.initialTier ?? "full", this.maxSupportedTier);
    const initialMode: DnamRenderMode =
      options.renderMode ?? (options.offlineBounce === true ? "master" : "live");
    this.offlineBounce = initialMode === "master";
    this.maximizeTierOnBounce = options.maximizeTierOnBounce ?? true;
    if (options.initialParameters) {
      for (const [key, val] of Object.entries(options.initialParameters)) {
        this.parameters.set(key, val);
      }
    }
    if (options.initialSwitches) {
      for (const [key, val] of Object.entries(options.initialSwitches)) {
        this.switches.set(key, Math.max(0, Math.trunc(val)));
      }
    }
    const isolated = isBrowserCrossOriginIsolated();
    const sampleRateHz = options.sampleRateHz ?? 48_000;
    this.telemetryState = {
      sampleRateHz,
      controlRateHz: options.controlRateHz ?? 3_000,
      backend: this.backend,
      dspLoadPercent: 8.4,
      inputRmsDbL: -18.0,
      inputRmsDbR: -18.0,
      outputRmsDbL: -12.5,
      outputRmsDbR: -12.5,
      maxPoleRadius: 0.962,
      loopStabilityMargin: 0.048,
      mahalanobisR2: 0.42,
      activeTrustRegionAlpha: 1.0,
      bypassActive: false,
      activeTier: this.activeTier,
      effectiveTier:
        this.offlineBounce && this.maximizeTierOnBounce ? this.maxSupportedTier : this.activeTier,
      maxSupportedTier: this.maxSupportedTier,
      offlineBounce: this.offlineBounce,
      renderMode: initialMode,
      latencySamples: computeSonaV5PdcSamples(sampleRateHz, initialMode),
      maximizeTierOnBounce: this.maximizeTierOnBounce,
      trainerBackend:
        options.trainerBackend ??
        (isolated ? "WASM SIMD128 Worker (SharedArrayBuffer)" : "WASM Single-Thread Fallback"),
      crossOriginIsolated: isolated,
      sharedArrayBufferActive: isolated && typeof SharedArrayBuffer !== "undefined",
      trainerWorkerCount: 0,
      trainerWebGpuAvailable: false,
      trainerCrashRespawnCount: 0,
    };
  }

  private computeEffectiveTier(): DnamModelTier {
    if (this.offlineBounce && this.maximizeTierOnBounce) {
      return this.maxSupportedTier;
    }
    return this.activeTier;
  }

  private syncTierTelemetry(): void {
    const mode: DnamRenderMode = this.offlineBounce ? "master" : "live";
    this.updateTelemetry({
      activeTier: this.activeTier,
      effectiveTier: this.computeEffectiveTier(),
      maxSupportedTier: this.maxSupportedTier,
      offlineBounce: this.offlineBounce,
      renderMode: mode,
      latencySamples: computeSonaV5PdcSamples(this.telemetryState.sampleRateHz, mode),
      maximizeTierOnBounce: this.maximizeTierOnBounce,
    });
  }

  public getTier(): DnamModelTier {
    return this.activeTier;
  }

  public setTier(tier: DnamModelTier): void {
    this.activeTier = clampTierToMaxSupported(tier, this.maxSupportedTier);
    this.syncTierTelemetry();
  }

  public getMaxSupportedTier(): DnamModelTier {
    return this.maxSupportedTier;
  }

  public setMaxSupportedTier(tier: DnamModelTier): void {
    this.maxSupportedTier = tier;
    this.activeTier = clampTierToMaxSupported(this.activeTier, this.maxSupportedTier);
    this.syncTierTelemetry();
  }

  public getOfflineBounce(): boolean {
    return this.offlineBounce;
  }

  public setOfflineBounce(enabled: boolean): void {
    this.offlineBounce = enabled;
    this.syncTierTelemetry();
  }

  public getRenderMode(): DnamRenderMode {
    return this.offlineBounce ? "master" : "live";
  }

  public setRenderMode(mode: DnamRenderMode): void {
    this.offlineBounce = mode === "master";
    this.syncTierTelemetry();
  }

  public getMaximizeTierOnBounce(): boolean {
    return this.maximizeTierOnBounce;
  }

  public setMaximizeTierOnBounce(enabled: boolean): void {
    this.maximizeTierOnBounce = enabled;
    this.syncTierTelemetry();
  }

  public getParameter(id: string): number {
    return this.parameters.get(id) ?? 0.5;
  }

  public setParameter(id: string, value: number): void {
    const safeValue = Number.isFinite(value) ? value : 0.0;
    this.parameters.set(id, safeValue);
    this.onParameterChange?.(id, safeValue);

    const paramValues = [...this.parameters.values()];
    const avgNorm =
      paramValues.length > 0
        ? paramValues.reduce((acc, v) => acc + Math.abs(v), 0) / paramValues.length
        : 0.5;
    const r2 = clampNumber(avgNorm * 0.85, 0.0, 9.0);
    const alpha = 1.0 / Math.sqrt(1.0 + r2 / 4.0);
    this.updateTelemetry({
      mahalanobisR2: r2,
      activeTrustRegionAlpha: alpha,
      outputRmsDbL: clampNumber(-18.0 + avgNorm * 6.0, -60.0, 0.0),
      outputRmsDbR: clampNumber(-18.0 + avgNorm * 6.0, -60.0, 0.0),
    });
  }

  public getSwitchIndex(id: string): number {
    return this.switches.get(id) ?? 0;
  }

  public setSwitchIndex(id: string, index: number): void {
    const clampedIndex = Math.max(0, Math.trunc(index));
    this.switches.set(id, clampedIndex);
    this.onSwitchChange?.(id, clampedIndex);
    this.telemetryState = { ...this.telemetryState };
    this.notifyListeners();
  }

  public attachTrainerSession(session: DnamTrainerSessionLike): () => void {
    this.updateTrainerTelemetry(session.getTelemetry());
    return session.subscribeTelemetry((snapshot) => {
      this.updateTrainerTelemetry(snapshot);
    });
  }

  public updateTrainerTelemetry(trainer: DnamTrainerTelemetrySnapshot): void {
    this.updateTelemetry({
      trainerBackend: trainer.activeBackend,
      crossOriginIsolated: trainer.crossOriginIsolated,
      sharedArrayBufferActive: trainer.sharedArrayBufferActive,
      trainerWorkerCount: trainer.computeWorkerCount,
      trainerWebGpuAvailable: trainer.webgpuAvailable,
      trainerCrashRespawnCount: trainer.crashRespawnCount,
    });
  }

  public getTelemetry(): DnamTelemetrySnapshot {
    return this.telemetryState;
  }

  public updateTelemetry(patch: Partial<DnamTelemetrySnapshot>): void {
    this.telemetryState = {
      ...this.telemetryState,
      ...patch,
    };
    this.notifyListeners();
  }

  public subscribe(listener: (snapshot: DnamTelemetrySnapshot) => void): () => void {
    this.listeners.add(listener);
    return () => {
      this.listeners.delete(listener);
    };
  }

  private notifyListeners(): void {
    for (const listener of this.listeners) {
      listener(this.telemetryState);
    }
  }
}
