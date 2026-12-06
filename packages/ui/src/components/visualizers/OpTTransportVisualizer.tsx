import { Badge } from "../base/badge.js";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "../base/card.js";
import { computeOpTCrossfadeWeights } from "./models.js";

export interface OpTTransportVisualizerProps {
  readonly sampleIndex?: number | undefined;
  readonly onSampleIndexChange?: ((sampleIndex: number) => void) | undefined;
}

export function OpTTransportVisualizer({
  sampleIndex = 64,
  onSampleIndexChange,
}: OpTTransportVisualizerProps) {
  const metrics = computeOpTCrossfadeWeights(sampleIndex);

  return (
    <Card data-testid="visualizer-op-t-transport">
      <CardHeader className="flex flex-col gap-1.5 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <CardTitle>Op-T: Time-Varying Transport &amp; Modulated Delay</CardTitle>
          <CardDescription>
            128-Sample Raised-Cosine Switch Crossfade &amp; Unity-Slope Loop Stability Law
          </CardDescription>
        </div>
        <Badge variant="core2">
          {"S'(0) = "}
          {metrics.unitySlopeAtOrigin.toFixed(4)}
        </Badge>
      </CardHeader>

      <CardContent className="flex flex-col gap-3">
        <label className="flex flex-col gap-1 text-xs text-slate-300">
          <span>Switch Crossfade Sample Index: {sampleIndex} / 128</span>
          <input
            type="range"
            aria-label="Op-T Crossfade Sample"
            min={0}
            max={128}
            step={4}
            value={sampleIndex}
            onChange={(e) => onSampleIndexChange?.(Number.parseInt(e.currentTarget.value, 10))}
            className="accent-cyan-400"
          />
        </label>

        <div className="grid grid-cols-2 gap-2 font-mono text-xs">
          <div className="rounded border border-slate-800 bg-slate-950/60 p-2">
            <div className="text-xs text-slate-400">Pointer A Weight</div>
            <div className="mt-0.5 text-cyan-300">{metrics.fadeOutWeight.toFixed(4)}</div>
          </div>
          <div className="rounded border border-slate-800 bg-slate-950/60 p-2">
            <div className="text-xs text-slate-400">Pointer B Weight</div>
            <div className="mt-0.5 text-emerald-300">{metrics.fadeInWeight.toFixed(4)}</div>
          </div>
        </div>
      </CardContent>
    </Card>
  );
}
