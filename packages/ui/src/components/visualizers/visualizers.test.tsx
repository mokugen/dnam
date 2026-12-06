import { describe, expect, it, vi } from "vitest";
import { page, userEvent } from "vitest/browser";
import { render } from "vitest-browser-react";
import { expectZeroAxeViolations, setRangeInputValue } from "../../../tests/setup.js";
import { AlgAdaaVisualizer } from "./AlgAdaaVisualizer.js";
import { ClampAuditVisualizer } from "./ClampAuditVisualizer.js";
import { ControlBusVisualizer } from "./ControlBusVisualizer.js";
import { KroneckerResumeVisualizer } from "./KroneckerResumeVisualizer.js";
import {
  computeAlgAdaaMetrics,
  computeLobattoDegree,
  computeOpTCrossfadeWeights,
  computeParaLruInterpolation,
  computeSurrogateDelayBasin,
  computeTrustRegionDamping,
  computeZohPoleRescaling,
} from "./models.js";
import { OpTTransportVisualizer } from "./OpTTransportVisualizer.js";
import { ParaLruPoleVisualizer } from "./ParaLruPoleVisualizer.js";
import { ZohRescalerVisualizer } from "./ZohRescalerVisualizer.js";

describe("SONA v4.0 visualizer mathematical models", () => {
  it("computes AlgADAA1, ParaLRU, Op-T, Lobatto, STAT, Trust-Region, and ZOH metrics", () => {
    const adaa = computeAlgAdaaMetrics(4.0, 2000);
    expect(adaa.samplePairWeights).toEqual([0.875, 0.125]);
    expect(adaa.adaaSuppressionDb).toBeGreaterThan(30);

    const paralru = computeParaLruInterpolation(0.995, 1.2, 0.5);
    expect(paralru.radialPolarRadius).toBeCloseTo(0.995, 5);
    expect(paralru.cartesianRadius).toBeLessThan(paralru.radialPolarRadius);
    expect(paralru.cartesianGainDropDb).toBeLessThan(0);

    const paralruZero = computeParaLruInterpolation(0.0, 0.0, 0.5);
    expect(paralruZero.cartesianGainDropDb).toBe(0);

    const optStart = computeOpTCrossfadeWeights(0);
    const optEnd = computeOpTCrossfadeWeights(128);
    expect(optStart.fadeOutWeight).toBeCloseTo(1.0, 6);
    expect(optEnd.fadeInWeight).toBeCloseTo(1.0, 6);

    expect(computeLobattoDegree(1).degreeKp).toBe(0);
    expect(computeLobattoDegree(3).degreeKp).toBe(2);
    expect(computeLobattoDegree(6).degreeKp).toBe(3);

    const basin = computeSurrogateDelayBasin(0);
    expect(basin.envelopeLoss).toBe(0);
    expect(basin.oldStemDriftDb).toBe(0);

    const trustIn = computeTrustRegionDamping(1.0, 4.0);
    const trustOut = computeTrustRegionDamping(8.0, 4.0);
    expect(trustIn.isOutOfDistribution).toBe(false);
    expect(trustOut.isOutOfDistribution).toBe(true);

    const zoh96 = computeZohPoleRescaling(0.99, 1000, 96_000);
    expect(zoh96.rescaledRadius).toBeCloseTo(Math.sqrt(0.99), 6);
  });
});

describe("SONA v4.0 interactive visualizer components", () => {
  it("renders AlgAdaaVisualizer and ParaLruPoleVisualizer and handles slider input", async () => {
    const onDrive = vi.fn();
    const onFreq = vi.fn();
    const onBlend = vi.fn();

    const screen = await render(
      <div>
        <AlgAdaaVisualizer onDriveChange={onDrive} onFreqChange={onFreq} />
        <ParaLruPoleVisualizer onBlendChange={onBlend} />
      </div>,
    );

    setRangeInputValue(
      screen.container.querySelector('input[aria-label="AlgADAA1 Drive"]') as HTMLInputElement,
      6.5,
    );
    setRangeInputValue(
      screen.container.querySelector('input[aria-label="AlgADAA1 Frequency"]') as HTMLInputElement,
      3200,
    );
    setRangeInputValue(
      screen.container.querySelector('input[aria-label="ParaLRU Blend"]') as HTMLInputElement,
      0.75,
    );

    expect(onDrive).toHaveBeenCalledWith(6.5);
    expect(onFreq).toHaveBeenCalledWith(3200);
    expect(onBlend).toHaveBeenCalledWith(0.75);
    await expectZeroAxeViolations(screen.container);
  });

  it("renders OpTTransportVisualizer, ControlBusVisualizer, and KroneckerResumeVisualizer", async () => {
    const onSample = vi.fn();
    const onNodes = vi.fn();
    const onLag = vi.fn();

    const screen = await render(
      <div>
        <OpTTransportVisualizer onSampleIndexChange={onSample} />
        <ControlBusVisualizer onNodesChange={onNodes} />
        <KroneckerResumeVisualizer onLagErrorChange={onLag} />
      </div>,
    );

    setRangeInputValue(
      screen.container.querySelector(
        'input[aria-label="Op-T Crossfade Sample"]',
      ) as HTMLInputElement,
      32,
    );
    setRangeInputValue(
      screen.container.querySelector(
        'input[aria-label="Lobatto Unique Nodes"]',
      ) as HTMLInputElement,
      5,
    );
    setRangeInputValue(
      screen.container.querySelector('input[aria-label="Delay Lag Error"]') as HTMLInputElement,
      8,
    );

    expect(onSample).toHaveBeenCalledWith(32);
    expect(onNodes).toHaveBeenCalledWith(5);
    expect(onLag).toHaveBeenCalledWith(8);
    await expectZeroAxeViolations(screen.container);
  });

  it("renders ClampAuditVisualizer and ZohRescalerVisualizer and switches sample rates", async () => {
    const onR2 = vi.fn();
    const onRate = vi.fn();

    const screen = await render(
      <div>
        <ClampAuditVisualizer onR2Change={onR2} r2={6.0} />
        <ClampAuditVisualizer r2={1.5} />
        <ZohRescalerVisualizer onSampleRateChange={onRate} />
      </div>,
    );

    const r2Slider = screen.container.querySelector(
      'input[aria-label="Mahalanobis R2"]',
    ) as HTMLInputElement;
    setRangeInputValue(r2Slider, 4.4);
    expect(onR2).toHaveBeenCalledWith(4.4);

    await userEvent.click(page.getByRole("button", { name: "48.0 kHz" }));
    expect(onRate).toHaveBeenCalledWith(48_000);
    await expectZeroAxeViolations(screen.container);
  });
});
