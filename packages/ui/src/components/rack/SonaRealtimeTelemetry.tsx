import { Activity, Gauge, Radio } from "lucide-react";
import {
  computeSonaV5PdcSamples,
  type DnamTelemetrySnapshot,
  SONA_V5_TIER_CAPABILITIES,
} from "../../host/types.js";
import { clampNumber, formatDecibels } from "../../lib/utils.js";
import { Card, CardContent, CardHeader, CardTitle } from "../base/card.js";
import { Progress } from "../base/progress.js";

export interface SonaRealtimeTelemetryProps {
  readonly telemetry: DnamTelemetrySnapshot;
}

export function dbToMeterPercent(db: number): number {
  return clampNumber(((db + 60.0) / 60.0) * 100.0, 0.0, 100.0);
}

export function SonaRealtimeTelemetry({ telemetry }: SonaRealtimeTelemetryProps) {
  const inLPct = dbToMeterPercent(telemetry.inputRmsDbL);
  const inRPct = dbToMeterPercent(telemetry.inputRmsDbR);
  const outLPct = dbToMeterPercent(telemetry.outputRmsDbL);
  const outRPct = dbToMeterPercent(telemetry.outputRmsDbR);
  const effectiveTier = telemetry.effectiveTier ?? telemetry.activeTier ?? "full";
  const caps = SONA_V5_TIER_CAPABILITIES[effectiveTier];
  const renderMode = telemetry.renderMode ?? (telemetry.offlineBounce ? "master" : "live");
  const pdc =
    telemetry.latencySamples ?? computeSonaV5PdcSamples(telemetry.sampleRateHz, renderMode);

  return (
    <Card data-testid="sona-realtime-telemetry">
      <CardHeader className="flex flex-row items-center justify-between py-2.5">
        <div className="flex items-center gap-2">
          <Activity className="size-4 text-cyan-400" />
          <CardTitle>SONA v5.0 Real-Time Telemetry</CardTitle>
        </div>
        <span className="font-mono text-xs text-slate-400">
          {caps.label} ({caps.strips} {caps.strips === 1 ? "strip" : "strips"}) · PDC {pdc} smp ·{" "}
          {telemetry.sampleRateHz / 1000} kHz / {telemetry.controlRateHz / 1000} kHz
        </span>
      </CardHeader>

      <CardContent className="grid grid-cols-1 gap-3 md:grid-cols-3">
        <div className="flex flex-col gap-2 rounded border border-slate-800 bg-slate-950/60 p-2.5">
          <div className="flex items-center justify-between text-xs text-slate-300">
            <span className="inline-flex items-center gap-1 font-medium">
              <Radio className="size-3.5 text-amber-400" />
              Stereo I/O RMS
            </span>
            <span className="font-mono text-xs text-slate-400">
              In {formatDecibels(telemetry.inputRmsDbL)} / Out{" "}
              {formatDecibels(telemetry.outputRmsDbL)}
            </span>
          </div>
          <div className="flex flex-col gap-1">
            <div className="flex items-center gap-2 font-mono text-xs text-slate-400">
              <span className="w-8">IN L/R</span>
              <Progress value={(inLPct + inRPct) * 0.5} className="h-1.5" />
            </div>
            <div className="flex items-center gap-2 font-mono text-xs text-slate-400">
              <span className="w-8">OUT L/R</span>
              <Progress
                value={(outLPct + outRPct) * 0.5}
                indicatorClassName="bg-amber-400"
                className="h-1.5"
              />
            </div>
          </div>
        </div>

        <div className="flex flex-col gap-1.5 rounded border border-slate-800 bg-slate-950/60 p-2.5 font-mono text-xs">
          <div className="flex items-center justify-between">
            <span className="text-slate-400">Op-N Max Pole Radius</span>
            <span className="text-amber-300">{telemetry.maxPoleRadius.toFixed(4)}</span>
          </div>
          <div className="flex items-center justify-between">
            <span className="text-slate-400">Op-T Loop Margin</span>
            <span className="text-cyan-300">+{telemetry.loopStabilityMargin.toFixed(4)}</span>
          </div>
          <div className="flex items-center justify-between">
            <span className="text-slate-400">Mahalanobis R² / α</span>
            <span className="text-violet-300">
              {telemetry.mahalanobisR2.toFixed(2)} / {telemetry.activeTrustRegionAlpha.toFixed(3)}
            </span>
          </div>
        </div>

        <div className="flex flex-col justify-between rounded border border-slate-800 bg-slate-950/60 p-2.5">
          <div className="flex items-center justify-between text-xs">
            <span className="inline-flex items-center gap-1 font-medium text-slate-300">
              <Gauge className="size-3.5 text-emerald-400" />
              SIMD DSP Load
            </span>
            <span className="font-mono text-emerald-300">
              {telemetry.dspLoadPercent.toFixed(1)}%
            </span>
          </div>
          <Progress
            value={telemetry.dspLoadPercent}
            indicatorClassName="bg-emerald-400"
            className="mt-2 h-2"
          />
          <span className="mt-1 font-mono text-xs text-slate-400">
            Zero FSQRT / FDIV in 48 kHz &amp; 3 kHz loops
          </span>
        </div>
      </CardContent>
    </Card>
  );
}
