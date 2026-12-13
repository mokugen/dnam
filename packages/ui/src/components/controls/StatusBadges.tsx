import { Cpu, ShieldAlert, ShieldCheck, Waves } from "lucide-react";
import {
  computeSonaV5PdcSamples,
  type DnamBackendAcceleration,
  type DnamRenderMode,
  describeSonaV5FidelityChain,
} from "../../host/types.js";
import { Badge } from "../base/badge.js";

export interface AccelerationBadgeProps {
  readonly backend: DnamBackendAcceleration;
}

export function formatBackendLabel(backend: DnamBackendAcceleration): string {
  switch (backend) {
    case "arm-sme":
      return "ARM SME (Apple M4/M5)";
    case "arm64-neon":
      return "ARM64 NEON";
    case "x86-avx2-fma":
      return "x86_64 AVX2+FMA";
    case "scalar-reference":
      return "Scalar Reference";
    default:
      return "WASM SIMD128";
  }
}

export function AccelerationBadge({ backend }: AccelerationBadgeProps) {
  const variant =
    backend === "arm-sme" || backend === "arm64-neon" || backend === "x86-avx2-fma"
      ? "core1"
      : "core2";
  return (
    <Badge variant={variant}>
      <Cpu className="size-3" />
      <span>{formatBackendLabel(backend)}</span>
    </Badge>
  );
}

export interface StabilityAuditBadgeProps {
  readonly maxPoleRadius: number;
  readonly loopStabilityMargin: number;
  readonly mahalanobisR2: number;
}

export function StabilityAuditBadge({
  maxPoleRadius,
  loopStabilityMargin,
  mahalanobisR2,
}: StabilityAuditBadgeProps) {
  const polesSafe = maxPoleRadius <= 0.9999;
  const lyapunovSafe = loopStabilityMargin > 0;
  const trustSafe = mahalanobisR2 <= 4.0;
  const allSafe = polesSafe && lyapunovSafe && trustSafe;

  return (
    <Badge variant={allSafe ? "safe" : "warn"}>
      {allSafe ? <ShieldCheck className="size-3" /> : <ShieldAlert className="size-3" />}
      <span>
        {allSafe
          ? `3-Phase Audit Verified (r_pole=${maxPoleRadius.toFixed(4)})`
          : `Trust Region Active (R²=${mahalanobisR2.toFixed(2)})`}
      </span>
    </Badge>
  );
}

export interface FidelityModeBadgeProps {
  readonly sampleRateHz: number;
  readonly renderMode: DnamRenderMode;
  readonly latencySamples?: number | undefined;
}

export function FidelityModeBadge({
  sampleRateHz,
  renderMode,
  latencySamples,
}: FidelityModeBadgeProps) {
  const pdc = latencySamples ?? computeSonaV5PdcSamples(sampleRateHz, renderMode);
  const chainLabel = describeSonaV5FidelityChain(sampleRateHz, renderMode);
  return (
    <Badge data-testid="fidelity-mode-badge" variant={renderMode === "master" ? "core1" : "core2"}>
      <Waves className="size-3" />
      <span>
        {chainLabel} · PDC {pdc}
      </span>
    </Badge>
  );
}
