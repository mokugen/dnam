import type {
  FidelityAdvisoryCallout,
  FidelityAdvisoryReport,
  FidelityAdvisorySeverity,
  TierFidelityProfile,
} from "@dnam-project/dnam/schema";
import { ChevronDown, ChevronRight, Headphones, Info, Sparkles } from "lucide-react";
import { useId, useState } from "react";
import { cn } from "../../lib/utils.js";
import { Badge } from "../base/badge.js";
import { Button } from "../base/button.js";

export interface FidelityAdvisoryPanelProps {
  readonly report: FidelityAdvisoryReport;
  readonly onAuditionCompare?: (() => void) | undefined;
  readonly onExportAnyway?: (() => void) | undefined;
}

const SEVERITY_BADGE_VARIANT: Readonly<
  Record<FidelityAdvisorySeverity, "default" | "warn" | "outline">
> = {
  info: "default",
  notice: "outline",
  advisory: "warn",
};

const SEVERITY_LABELS: Readonly<Record<FidelityAdvisorySeverity, string>> = {
  info: "Note",
  notice: "Subtle",
  advisory: "Listen",
};

interface DomainRow {
  readonly id: string;
  readonly label: string;
  readonly summary: string;
}

function buildDomainRows(profile: TierFidelityProfile): readonly DomainRow[] {
  const phaseSummary =
    profile.repeatability.phaseCoherence <= 0.15 || profile.phaseLockDb <= -119.5
      ? "Auto-relaxed for natural hardware drift"
      : `${profile.phaseLockDb.toFixed(1)} dB residual`;

  const aliasSummary =
    profile.artifacts.aliasZwickerDb > 0.1 && profile.artifacts.aliasPeakHz > 0
      ? `+${profile.artifacts.aliasZwickerDb.toFixed(1)} dB near ${Math.round(profile.artifacts.aliasPeakHz)} Hz`
      : "Clean across audible range";

  return [
    {
      id: "tone",
      label: "Tone & Level Balance",
      summary: `Max ${profile.tone.ltasMaxDb.toFixed(2)} dB · Quiet/Loud zone ${profile.tone.zoneWorstDb.toFixed(2)} dB`,
    },
    {
      id: "waveshape",
      label: "Harmonics & Wave Shape",
      summary: `Harmonics ${profile.waveshape.harmFineDb.toFixed(2)} dB · Shape asym ${profile.waveshape.skewAmpErr.toFixed(2)}`,
    },
    {
      id: "dynamics",
      label: "Dynamics & Punch",
      summary: `Envelope ${profile.dynamics.envRmsDb.toFixed(2)} dB · Peak crest ${profile.dynamics.crestErrDb.toFixed(2)} dB`,
    },
    {
      id: "modulation_am",
      label: "Modulation & Texture",
      summary: `Slow ${profile.modulationAm.amSlowDb.toFixed(2)} dB · Grit ${profile.modulationAm.amRoughDb.toFixed(2)} dB`,
    },
    {
      id: "pitch_motion",
      label: "Pitch & Sweep Motion",
      summary: `Vibrato ${profile.pitchMotion.fmVibCents.toFixed(1)} c · Detune ${profile.pitchMotion.fmDetuneCents.toFixed(1)} c`,
    },
    {
      id: "stereo",
      label: "Stereo Field",
      summary: `Width ${profile.stereo.icErr.toFixed(2)} · Tail ${profile.stereo.tailIcErr.toFixed(2)} · Motion ${profile.stereo.ildModDb.toFixed(1)} dB`,
    },
    {
      id: "phase_lock",
      label: "Waveform Phase Lock",
      summary: phaseSummary,
    },
    {
      id: "artifacts",
      label: "Cleanliness & High-Band",
      summary: aliasSummary,
    },
  ];
}

function AdvisoryCalloutRow({ callout }: { readonly callout: FidelityAdvisoryCallout }) {
  return (
    <li className="flex flex-col gap-1 rounded border border-slate-800/80 bg-slate-900/60 p-2.5 text-xs">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <span className="font-medium text-slate-100">{callout.title}</span>
        <Badge variant={SEVERITY_BADGE_VARIANT[callout.severity]}>
          {SEVERITY_LABELS[callout.severity]}
        </Badge>
      </div>
      <p className="text-slate-300">{callout.message}</p>
      {callout.actionHint ? <p className="text-cyan-300">{callout.actionHint}</p> : null}
    </li>
  );
}

/**
 * Progressive plain-English perceptual advisory panel (`r[qual.advisory.non-blocking]`).
 *
 * Surfaces diverged domains and natural hardware variation notes while always allowing
 * the creator to audition A/B and export or publish anyway.
 */
export function FidelityAdvisoryPanel({
  report,
  onAuditionCompare,
  onExportAnyway,
}: FidelityAdvisoryPanelProps) {
  const [expanded, setExpanded] = useState(false);
  const breakdownId = useId();
  const domainRows = report.domains ? buildDomainRows(report.domains) : null;

  return (
    <section
      aria-label="Creator listening notes"
      data-testid="fidelity-advisory-panel"
      className="flex flex-col gap-2.5 rounded-md border border-slate-800 bg-slate-900/50 p-3"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <Sparkles className="size-3.5 text-cyan-300" />
          <h4 className="text-xs font-semibold text-slate-100">
            {report.meetsReferenceProfile ? "Reference Tone Match" : "Listening Notes (Advisory)"}
          </h4>
        </div>
        <Badge variant={report.meetsReferenceProfile ? "safe" : "warn"}>
          {report.meetsReferenceProfile ? "Matched" : "Ready to Export"}
        </Badge>
      </div>

      {report.hasHardwareRepeatabilityNotice ? (
        <div className="flex items-start gap-2 rounded border border-cyan-500/30 bg-cyan-500/10 p-2 text-xs text-cyan-100">
          <Info className="mt-0.5 size-3.5 shrink-0 text-cyan-300" />
          <p>
            Target hardware showed natural cycle-to-cycle variation (such as chaotic fuzz or
            free-running modulation). Phase lock was relaxed automatically so tone, dynamics,
            texture, and stereo feel could fit directly.
          </p>
        </div>
      ) : null}

      {report.callouts.length > 0 ? (
        <ul className="flex flex-col gap-2">
          {report.callouts.map((callout, idx) => (
            <AdvisoryCalloutRow key={`${callout.domain}-${String(idx)}`} callout={callout} />
          ))}
        </ul>
      ) : (
        <p className="text-xs text-slate-300">
          Sound matches the captured hardware closely across tone, dynamics, texture, and stereo
          depth.
        </p>
      )}

      {domainRows ? (
        <div className="flex flex-col gap-2">
          <button
            type="button"
            aria-controls={breakdownId}
            aria-expanded={expanded}
            onClick={() => setExpanded((prev) => !prev)}
            className={cn(
              "inline-flex w-fit items-center gap-1.5 rounded px-1.5 py-1 text-xs font-medium",
              "text-slate-300 transition hover:bg-slate-800 hover:text-slate-100",
              "focus-visible:ring-1 focus-visible:ring-cyan-400 focus-visible:outline-none",
            )}
          >
            {expanded ? (
              <ChevronDown className="size-3.5" />
            ) : (
              <ChevronRight className="size-3.5" />
            )}
            <span>8-Domain Breakdown</span>
          </button>

          {expanded ? (
            <div
              id={breakdownId}
              data-testid="fidelity-advisory-breakdown"
              className="grid grid-cols-1 gap-1.5 sm:grid-cols-2"
            >
              {domainRows.map((row) => (
                <div
                  key={row.id}
                  className="flex flex-col gap-0.5 rounded border border-slate-800/80 bg-slate-950/60 px-2.5 py-1.5 text-xs"
                >
                  <span className="font-medium text-slate-200">{row.label}</span>
                  <span className="text-slate-300">{row.summary}</span>
                </div>
              ))}
            </div>
          ) : null}
        </div>
      ) : null}

      <div className="flex flex-wrap items-center justify-end gap-2 pt-1">
        <Button size="sm" variant="outline" onClick={() => onAuditionCompare?.()}>
          <Headphones className="size-3.5" />
          Audition Target vs. Model A/B
        </Button>
        <Button size="sm" variant="default" onClick={() => onExportAnyway?.()}>
          Export / Publish Anyway
        </Button>
      </div>
    </section>
  );
}
