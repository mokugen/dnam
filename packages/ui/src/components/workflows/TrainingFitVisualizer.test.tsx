import type { FidelityAdvisoryReport } from "@dnam-project/dnam/schema";
import { describe, expect, it, vi } from "vitest";
import { page, userEvent } from "vitest/browser";
import { render } from "vitest-browser-react";
import { expectZeroAxeViolations } from "../../../tests/setup.js";
import type { TrainerProgressFrame } from "../../host/trainer-progress.js";
import { TrainingFitVisualizer } from "./TrainingFitVisualizer.js";

const FORBIDDEN_SOLVER_JARGON_PATTERN =
  /\b(?:ESR|bESR|MR-IIR|LTAS|VarPro|Kautz|RG-LRU|UFDN|Kronecker|r_max)\b|\|\|U\|\|_2/;

function makeLiveFitFrame(): TrainerProgressFrame {
  const targetWaveI8 = Array.from({ length: 64 }, (_, i) => Math.round(80 * Math.sin(i * 0.3)));
  const modelWaveI8 = Array.from({ length: 64 }, (_, i) => Math.round(78 * Math.sin(i * 0.3)));
  const ltasErrorQ20 = Array.from({ length: 32 }, (_, i) => (i % 5) - 2);
  return {
    seq: 16,
    status: "running",
    phase: "stage_4_spatial_cascade",
    activeTier: "pro",
    clampedControls: 2,
    hasVisualFrame: true,
    progressPermille: 760,
    step: 19,
    totalSteps: 25,
    stageStep: 3,
    stageTotalSteps: 4,
    bestLoss: 0.001,
    dynEnvDb: 0.012,
    tierPhaseLockDb: [-19.2, -24.1, -28.0, Number.NaN],
    tierLtasDb: [0.5, 0.25, 0.11, Number.NaN],
    targetWave: targetWaveI8.map((v) => v / 127),
    modelWave: modelWaveI8.map((v) => v / 127),
    targetWaveI8,
    modelWaveI8,
    ltasErrorQ20,
    ltasErrorDb: ltasErrorQ20.map((q) => q * 0.05),
    kautzPoles: [],
  };
}

describe("TrainingFitVisualizer", () => {
  it("renders Tone Lock, waveform match, EQ lock, and tier badges without solver jargon", async () => {
    const screen = await render(
      <div className="flex flex-col gap-4">
        <TrainingFitVisualizer frame={makeLiveFitFrame()} />
        <TrainingFitVisualizer status="completed" progressFraction={1} />
        <TrainingFitVisualizer status="idle" progressFraction={0} />
      </div>,
    );

    await expect.element(page.getByText("Matching Room & Air")).toBeVisible();
    await expect.element(page.getByText("Tone Locked")).toBeVisible();
    await expect.element(page.getByText("Ready to Listen")).toBeVisible();

    const text = screen.container.textContent ?? "";
    expect(text).not.toMatch(FORBIDDEN_SOLVER_JARGON_PATTERN);
    await expectZeroAxeViolations(screen.container);
  });

  it("renders non-blocking FidelityAdvisoryPanel with plain-English notes, 8-domain breakdown, and A/B + export actions", async () => {
    // verify[qual.advisory.non-blocking]
    const onAuditionCompare = vi.fn();
    const onExportAnyway = vi.fn();
    const advisory: FidelityAdvisoryReport = {
      schemaVersion: 1,
      meetsReferenceProfile: false,
      hasHardwareRepeatabilityNotice: true,
      callouts: [
        {
          domain: "tone",
          severity: "advisory",
          title: "Quiet breakup edge differs slightly",
          message:
            "Quiet playing differs by 2.1 dB near 2.8 kHz; nominal playing matches within 0.4 dB.",
          metricValue: 2.1,
          referenceValue: 0.9,
          actionHint: "Compare quiet picking in A/B audition before publishing.",
        },
        {
          domain: "artifacts",
          severity: "notice",
          title: "Faint upper-band shimmer detected",
          message: "Faint aliasing tone near 7.3 kHz; Master 4x render mode cleans it up.",
          metricValue: 13.4,
          referenceValue: 3.0,
          actionHint: null,
        },
      ],
      domains: {
        schemaVersion: 1,
        tone: {
          ltasMaxDb: 1.35,
          zoneWorstDb: 2.1,
          zoneRmsDb: [1.8, 2.1, 0.4, 0.5],
          worstErbHz: 2800,
        },
        waveshape: {
          harmFineDb: 1.9,
          skewAmpErr: 0.73,
          skewSlopeErr: 0.21,
        },
        dynamics: {
          envRmsDb: 0.9,
          crestErrDb: 0.45,
        },
        modulationAm: {
          amSlowDb: 0.3,
          amRoughDb: 1.8,
        },
        pitchMotion: {
          fmVibCents: 22,
          fmDetuneCents: 1.5,
          spin2dDb: 0.12,
        },
        stereo: {
          icErr: 0.04,
          tailIcErr: 0.17,
          ipdErr: 0.03,
          ildStatDb: 0.2,
          ildModDb: 5.6,
        },
        phaseLockDb: -120,
        artifacts: {
          subsonicDb: 0,
          aliasZwickerDb: 13.4,
          aliasPeakHz: 7300,
          ultrasonicDb: 0,
        },
        repeatability: {
          phaseCoherence: 0.12,
          envRepeatDb: 1.4,
        },
        meetsReferenceProfile: false,
      },
    };

    const screen = await render(
      <TrainingFitVisualizer
        status="completed"
        progressFraction={1}
        advisory={advisory}
        onAuditionCompare={onAuditionCompare}
        onExportAnyway={onExportAnyway}
      />,
    );

    await expect.element(page.getByTestId("fidelity-advisory-panel")).toBeVisible();
    await expect.element(page.getByText("Listening Notes (Advisory)")).toBeVisible();
    await expect.element(page.getByText("Ready to Export")).toBeVisible();
    await expect.element(page.getByText(/natural cycle-to-cycle variation/i)).toBeVisible();
    await expect.element(page.getByText("Quiet breakup edge differs slightly")).toBeVisible();

    await userEvent.click(page.getByRole("button", { name: "8-Domain Breakdown" }));
    await expect.element(page.getByTestId("fidelity-advisory-breakdown")).toBeVisible();
    await expect.element(page.getByText("Tone & Level Balance")).toBeVisible();
    await expect.element(page.getByText("Harmonics & Wave Shape")).toBeVisible();
    await expect.element(page.getByText("Auto-relaxed for natural hardware drift")).toBeVisible();

    await userEvent.click(page.getByRole("button", { name: "Audition Target vs. Model A/B" }));
    await userEvent.click(page.getByRole("button", { name: "Export / Publish Anyway" }));
    expect(onAuditionCompare).toHaveBeenCalledOnce();
    expect(onExportAnyway).toHaveBeenCalledOnce();

    const text = screen.container.textContent ?? "";
    expect(text).not.toMatch(FORBIDDEN_SOLVER_JARGON_PATTERN);
    await expectZeroAxeViolations(screen.container);
  });

  it("renders matched reference FidelityAdvisoryPanel without domains or notice, and coherent clean-band breakdown", async () => {
    const matchedMinimal: FidelityAdvisoryReport = {
      schemaVersion: 1,
      meetsReferenceProfile: true,
      hasHardwareRepeatabilityNotice: false,
      callouts: [],
      domains: null,
    };

    const matchedWithDomains: FidelityAdvisoryReport = {
      schemaVersion: 1,
      meetsReferenceProfile: true,
      hasHardwareRepeatabilityNotice: false,
      callouts: [
        {
          domain: "phase_lock",
          severity: "info",
          title: "Consistent phase lock",
          message: "Hardware responded deterministically across repeats.",
          metricValue: -34.2,
          referenceValue: -30.0,
          actionHint: null,
        },
      ],
      domains: {
        schemaVersion: 1,
        tone: {
          ltasMaxDb: 0.12,
          zoneWorstDb: 0.19,
          zoneRmsDb: [0.1, 0.15, 0.19, 0.08],
          worstErbHz: 1100,
        },
        waveshape: {
          harmFineDb: 0.22,
          skewAmpErr: 0.03,
          skewSlopeErr: 0.04,
        },
        dynamics: {
          envRmsDb: 0.14,
          crestErrDb: 0.11,
        },
        modulationAm: {
          amSlowDb: 0.05,
          amRoughDb: 0.09,
        },
        pitchMotion: {
          fmVibCents: 0.4,
          fmDetuneCents: 0.2,
          spin2dDb: 0.01,
        },
        stereo: {
          icErr: 0.01,
          tailIcErr: 0.02,
          ipdErr: 0.01,
          ildStatDb: 0.04,
          ildModDb: 0.1,
        },
        phaseLockDb: -34.2,
        artifacts: {
          subsonicDb: 0,
          aliasZwickerDb: 0.05,
          aliasPeakHz: 0,
          ultrasonicDb: 0,
        },
        repeatability: {
          phaseCoherence: 0.98,
          envRepeatDb: 0.02,
        },
        meetsReferenceProfile: true,
      },
    };

    const minimalScreen = await render(
      <TrainingFitVisualizer status="completed" progressFraction={1} advisory={matchedMinimal} />,
    );
    await expect.element(page.getByText("Reference Tone Match")).toBeVisible();
    await expect.element(page.getByText("Matched")).toBeVisible();
    await expect
      .element(page.getByText(/Sound matches the captured hardware closely/i))
      .toBeVisible();
    await userEvent.click(page.getByRole("button", { name: "Audition Target vs. Model A/B" }));
    await userEvent.click(page.getByRole("button", { name: "Export / Publish Anyway" }));
    await expectZeroAxeViolations(minimalScreen.container);
    await minimalScreen.unmount();

    const screen = await render(
      <TrainingFitVisualizer
        status="completed"
        progressFraction={1}
        advisory={matchedWithDomains}
      />,
    );

    await expect.element(page.getByText("Reference Tone Match")).toBeVisible();
    await expect.element(page.getByText("Matched")).toBeVisible();
    await expect.element(page.getByText("Consistent phase lock")).toBeVisible();

    await userEvent.click(page.getByRole("button", { name: "8-Domain Breakdown" }));
    await expect.element(page.getByText("-34.2 dB residual")).toBeVisible();
    await expect.element(page.getByText("Clean across audible range")).toBeVisible();

    await userEvent.click(page.getByRole("button", { name: "8-Domain Breakdown" }));
    await expect.element(page.getByTestId("fidelity-advisory-breakdown")).not.toBeInTheDocument();

    const text = screen.container.textContent ?? "";
    expect(text).not.toMatch(FORBIDDEN_SOLVER_JARGON_PATTERN);
    await expectZeroAxeViolations(screen.container);
  });
});
