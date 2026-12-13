/**
 * Pluggable real-time audio & telemetry bridge shared across:
 * 1. `packages/js` & `docs/` (`WebAudioWorkletHost` -> WebAssembly SIMD128 `AudioWorklet`)
 * 2. `packages/studio` (`TauriNativeAudioHost` -> Native Rust `dnam-engine` ARM SME / NEON / AVX2+FMA)
 */

export type DnamBackendAcceleration =
  | "arm-sme"
  | "arm64-neon"
  | "x86-avx2-fma"
  | "wasm-simd128"
  | "scalar-reference";

export type DnamModelTier = "lite" | "full" | "pro" | "ultra";

export type DnamRenderMode = "live" | "master";

export interface DnamTierCapabilities {
  readonly tier: DnamModelTier;
  readonly label: string;
  readonly strips: 1 | 2 | 4 | 8;
  readonly tDenseTaps: 32 | 48 | 96 | 128;
  readonly lModalBiquads: 8 | 16 | 24 | 32;
  readonly tSparseErTaps: 8 | 16 | 24 | 32;
  readonly tankLines: 4 | 8 | 12 | 16;
}

export type DnamTrainerBackendLabel =
  | "Desktop WebGPU Worker"
  | "WASM SIMD128 Worker (SharedArrayBuffer)"
  | "WASM Single-Thread Fallback"
  | "WASM Async Fallback"
  | "Native Host SIMD";

export interface DnamTrainerTelemetrySnapshot {
  readonly activeBackend: DnamTrainerBackendLabel;
  readonly crossOriginIsolated: boolean;
  readonly sharedArrayBufferActive: boolean;
  readonly computeWorkerCount: number;
  readonly webgpuAvailable: boolean;
  readonly crashRespawnCount: number;
}

export interface DnamTrainerSessionLike {
  getTelemetry(): DnamTrainerTelemetrySnapshot;
  subscribeTelemetry(listener: (telemetry: DnamTrainerTelemetrySnapshot) => void): () => void;
}

export const DNAM_MODEL_TIERS: readonly DnamModelTier[] = ["lite", "full", "pro", "ultra"] as const;

export const DNAM_MODEL_TIER_LABELS: Readonly<Record<DnamModelTier, string>> = {
  lite: "Lite",
  full: "Full",
  pro: "Pro",
  ultra: "Ultra",
} as const;

export const SONA_V5_TIER_CAPABILITIES: Readonly<Record<DnamModelTier, DnamTierCapabilities>> = {
  lite: {
    tier: "lite",
    label: "Lite",
    strips: 1,
    tDenseTaps: 32,
    lModalBiquads: 8,
    tSparseErTaps: 8,
    tankLines: 4,
  },
  full: {
    tier: "full",
    label: "Full",
    strips: 2,
    tDenseTaps: 48,
    lModalBiquads: 16,
    tSparseErTaps: 16,
    tankLines: 8,
  },
  pro: {
    tier: "pro",
    label: "Pro",
    strips: 4,
    tDenseTaps: 96,
    lModalBiquads: 24,
    tSparseErTaps: 24,
    tankLines: 12,
  },
  ultra: {
    tier: "ultra",
    label: "Ultra",
    strips: 8,
    tDenseTaps: 128,
    lModalBiquads: 32,
    tSparseErTaps: 32,
    tankLines: 16,
  },
} as const;

/**
 * Computes exact SONA v5.0 plugin delay compensation (`PDC`) in host samples across
 * `44.1..384 kHz` for `Live` (`20 / 20 / 3`) and `Master` (`38 / 32 / 3`) render modes.
 */
export function computeSonaV5PdcSamples(sampleRateHz: number, mode: DnamRenderMode): number {
  if (sampleRateHz <= 96_000) {
    return mode === "master" ? 38 : 20;
  }
  if (sampleRateHz <= 192_000) {
    return mode === "master" ? 32 : 20;
  }
  return 3;
}

/**
 * Returns the concise mode-matched SONA v5.0 multirate filter chain label for UI badges.
 */
export function describeSonaV5FidelityChain(sampleRateHz: number, mode: DnamRenderMode): string {
  if (sampleRateHz <= 96_000) {
    return mode === "master"
      ? "Master 4x (HB63+23+Box2 + DECIM63_MASTER)"
      : "Live 2x (HB31_LIVE + DECIM47_LIVE)";
  }
  if (sampleRateHz <= 192_000) {
    return mode === "master"
      ? "Master 2x (HB63 + DECIM63_MASTER)"
      : "Live 1x (Direct + DECIM47_LIVE)";
  }
  return mode === "master" ? "Master 1x (Direct 352.8/384 kHz)" : "Live 1x (Direct 352.8/384 kHz)";
}

export function tierOrderIndex(tier: DnamModelTier): number {
  return DNAM_MODEL_TIERS.indexOf(tier);
}

export function clampTierToMaxSupported(
  tier: DnamModelTier,
  maxSupported: DnamModelTier,
): DnamModelTier {
  return tierOrderIndex(tier) <= tierOrderIndex(maxSupported) ? tier : maxSupported;
}

export interface DnamTelemetrySnapshot {
  readonly sampleRateHz: number;
  readonly controlRateHz: number;
  readonly backend: DnamBackendAcceleration;
  readonly dspLoadPercent: number;
  readonly inputRmsDbL: number;
  readonly inputRmsDbR: number;
  readonly outputRmsDbL: number;
  readonly outputRmsDbR: number;
  readonly maxPoleRadius: number;
  readonly loopStabilityMargin: number;
  readonly mahalanobisR2: number;
  readonly activeTrustRegionAlpha: number;
  readonly bypassActive: boolean;
  readonly activeTier?: DnamModelTier | undefined;
  readonly effectiveTier?: DnamModelTier | undefined;
  readonly maxSupportedTier?: DnamModelTier | undefined;
  readonly offlineBounce?: boolean | undefined;
  readonly renderMode?: DnamRenderMode | undefined;
  readonly latencySamples?: number | undefined;
  readonly maximizeTierOnBounce?: boolean | undefined;
  readonly trainerBackend?: DnamTrainerBackendLabel | undefined;
  readonly crossOriginIsolated?: boolean | undefined;
  readonly sharedArrayBufferActive?: boolean | undefined;
  readonly trainerWorkerCount?: number | undefined;
  readonly trainerWebGpuAvailable?: boolean | undefined;
  readonly trainerCrashRespawnCount?: number | undefined;
}

export interface DnamAudioHost {
  readonly kind: "web-worklet" | "tauri-native" | "mock";
  readonly backend: DnamBackendAcceleration;
  getParameter(id: string): number;
  setParameter(id: string, value: number): void;
  getSwitchIndex(id: string): number;
  setSwitchIndex(id: string, index: number): void;
  getTier?(): DnamModelTier;
  setTier?(tier: DnamModelTier): void;
  getMaxSupportedTier?(): DnamModelTier;
  setMaxSupportedTier?(tier: DnamModelTier): void;
  getOfflineBounce?(): boolean;
  setOfflineBounce?(enabled: boolean): void;
  getRenderMode?(): DnamRenderMode;
  setRenderMode?(mode: DnamRenderMode): void;
  getMaximizeTierOnBounce?(): boolean;
  setMaximizeTierOnBounce?(enabled: boolean): void;
  attachTrainerSession?(session: DnamTrainerSessionLike): () => void;
  getTelemetry(): DnamTelemetrySnapshot;
  subscribe(listener: (snapshot: DnamTelemetrySnapshot) => void): () => void;
}
