import { Badge } from "@dnam-project/ui/base/badge";
import { Button } from "@dnam-project/ui/base/button";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@dnam-project/ui/base/card";
import { useDnamAudioHost } from "@dnam-project/ui/host/context";
import { Database, RefreshCw } from "lucide-react";
import type { StudioVaultStemItem } from "./studio_store.js";

export interface VaultControlPanelProps {
  readonly stems: readonly StudioVaultStemItem[];
  readonly lastVaultSummary?: string | undefined;
  readonly onToggleVaultStem?: ((stemId: string, enabled: boolean) => void) | undefined;
  readonly onResolveVaultStat?: (() => void) | undefined;
}

/**
 * Interactive `.dnam-proj` v5.0 `STAT` (`< 0.2 ms`) & `GRAS` (`< 10 ms`) Capture Vault panel
 * displaying async Worker Pool diagnostics and zero-WAV stem toggles.
 */
export function VaultControlPanel({
  stems,
  lastVaultSummary,
  onToggleVaultStem,
  onResolveVaultStat,
}: VaultControlPanelProps) {
  const { telemetry } = useDnamAudioHost();
  const enabledStemCount = stems.filter((s) => s.enabled).length;

  return (
    <Card data-testid="studio-vault-panel">
      <CardHeader className="flex flex-col gap-2 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <div className="flex items-center gap-2">
            <Database className="size-4 text-emerald-400" />
            <CardTitle>SONA v5.0 Capture Vault (STAT / GRAS Zero-WAV)</CardTitle>
          </div>
          <CardDescription>
            {lastVaultSummary ??
              `${enabledStemCount} / ${stems.length} stems enabled · Zero-WAV STAT (< 0.2 ms) & AFARS GRAS (7,104 B, < 10 ms) instant re-solve`}
          </CardDescription>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <Badge variant="control" data-testid="studio-worker-pool-badge">
            {telemetry.trainerBackend ?? "Native Host SIMD"}
            {telemetry.trainerWorkerCount ? ` · ${telemetry.trainerWorkerCount} workers` : ""}
          </Badge>
          {onResolveVaultStat ? (
            <Button
              size="sm"
              variant="secondary"
              data-testid="studio-resolve-stat-btn"
              onClick={onResolveVaultStat}
            >
              <RefreshCw className="size-3.5" />
              Instant STAT Re-Solve
            </Button>
          ) : null}
        </div>
      </CardHeader>

      <CardContent className="flex flex-col gap-2">
        {stems.map((stem) => {
          const isLastEnabledStem = stem.enabled && enabledStemCount <= 1;
          return (
            <div
              key={stem.stemId}
              className="flex flex-wrap items-center justify-between gap-2 rounded border border-slate-800 bg-slate-950/70 px-3 py-2 font-mono text-xs"
            >
              <div className="flex items-center gap-2">
                <span className="text-slate-200">{stem.label}</span>
                <Badge
                  variant={stem.isReferencePivot ? "core1" : "core2"}
                  data-testid={`vault-stem-badge-${stem.stemId}`}
                >
                  {stem.isReferencePivot ? "STAT Reference Pivot" : "GRAS Stem"}
                </Badge>
              </div>
              <div className="flex items-center gap-2">
                <span className="text-slate-400">
                  {stem.isReferencePivot ? "< 0.2 ms STAT" : "< 10 ms GRAS"}
                </span>
                <Button
                  size="sm"
                  variant={stem.enabled ? "secondary" : "outline"}
                  disabled={isLastEnabledStem}
                  aria-pressed={stem.enabled}
                  title={
                    isLastEnabledStem
                      ? "At least one enabled stem must remain active"
                      : stem.isReferencePivot
                        ? "Disable reference pivot and promote next enabled stem"
                        : undefined
                  }
                  data-testid={`vault-stem-toggle-${stem.stemId}`}
                  onClick={() => {
                    onToggleVaultStem?.(stem.stemId, !stem.enabled);
                  }}
                >
                  {isLastEnabledStem ? "Pinned" : stem.enabled ? "Enabled" : "Muted"}
                </Button>
              </div>
            </div>
          );
        })}
      </CardContent>
    </Card>
  );
}
