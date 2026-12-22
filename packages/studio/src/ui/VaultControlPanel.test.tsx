import { DnamAudioHostProvider } from "@dnam-project/ui/host/context";
import { useState } from "react";
import { describe, expect, it, vi } from "vitest";
import { page, userEvent } from "vitest/browser";
import { render } from "vitest-browser-react";
import { expectZeroAxeViolations } from "../../tests/setup.js";
import { TauriNativeAudioHost } from "../host.js";
import {
  DEFAULT_STUDIO_VIEW_MODEL,
  type StudioVaultStemItem,
  toggleVaultStemWithPivotPromotion,
} from "./studio_store.js";
import { VaultControlPanel } from "./VaultControlPanel.js";

function StatefulVaultHarness({
  initialStems,
}: {
  readonly initialStems: readonly StudioVaultStemItem[];
}) {
  const [stems, setStems] = useState(initialStems);
  return (
    <VaultControlPanel
      stems={stems}
      onToggleVaultStem={(stemId, enabled) => {
        setStems((prev) => toggleVaultStemWithPivotPromotion(prev, stemId, enabled));
      }}
    />
  );
}

describe("VaultControlPanel STAT/CTLC Capture Vault UI", () => {
  it("renders Reference Pivot badge, allows toggling pivot and CTLC stems, resolves STAT, and passes axe audit", async () => {
    const onToggle = vi.fn();
    const onResolve = vi.fn();
    const host = new TauriNativeAudioHost({
      backend: "arm-sme",
      trainerBackend: "WASM SIMD128 Worker (SharedArrayBuffer)",
      trainerWorkerCount: 4,
    });

    const screen = await render(
      <DnamAudioHostProvider host={host}>
        <VaultControlPanel
          stems={DEFAULT_STUDIO_VIEW_MODEL.vaultStems}
          onToggleVaultStem={onToggle}
          onResolveVaultStat={onResolve}
        />
      </DnamAudioHostProvider>,
    );

    await expect
      .element(page.getByTestId("studio-worker-pool-badge"))
      .toHaveTextContent("WASM SIMD128 Worker (SharedArrayBuffer) · 4 workers");
    await expect
      .element(page.getByTestId("vault-stem-badge-stem_00_reference_pivot"))
      .toHaveTextContent("STAT Reference Pivot");

    const pivotToggle = page.getByTestId("vault-stem-toggle-stem_00_reference_pivot");
    await expect.element(pivotToggle).not.toBeDisabled();
    await userEvent.click(pivotToggle);
    expect(onToggle).toHaveBeenCalledWith("stem_00_reference_pivot", false);

    await userEvent.click(page.getByTestId("vault-stem-toggle-stem_axis_drive_max"));
    expect(onToggle).toHaveBeenCalledWith("stem_axis_drive_max", false);

    await userEvent.click(page.getByTestId("studio-resolve-stat-btn"));
    expect(onResolve).toHaveBeenCalledTimes(1);

    await expectZeroAxeViolations(screen.container);
  });

  it("auto-promotes next enabled stem when muting active Reference Pivot and locks last enabled stem", async () => {
    const host = new TauriNativeAudioHost({ backend: "arm-sme" });
    const screen = await render(
      <DnamAudioHostProvider host={host}>
        <StatefulVaultHarness initialStems={DEFAULT_STUDIO_VIEW_MODEL.vaultStems} />
      </DnamAudioHostProvider>,
    );

    // Muting active Reference Pivot with 3 enabled stems promotes stem_axis_drive_max
    await userEvent.click(page.getByTestId("vault-stem-toggle-stem_00_reference_pivot"));
    await expect
      .element(page.getByTestId("vault-stem-badge-stem_00_reference_pivot"))
      .toHaveTextContent("CTLC Stem");
    await expect
      .element(page.getByTestId("vault-stem-toggle-stem_00_reference_pivot"))
      .toHaveTextContent("Muted");
    await expect
      .element(page.getByTestId("vault-stem-badge-stem_axis_drive_max"))
      .toHaveTextContent("STAT Reference Pivot");

    // Muting stem_axis_presence_bright leaves 1 enabled stem (stem_axis_drive_max), which becomes locked
    await userEvent.click(page.getByTestId("vault-stem-toggle-stem_axis_presence_bright"));
    const lastToggle = page.getByTestId("vault-stem-toggle-stem_axis_drive_max");
    await expect.element(lastToggle).toBeDisabled();
    await expect.element(lastToggle).toHaveTextContent("Pinned");

    // Re-enabling a muted stem unlocks the active Reference Pivot again
    await userEvent.click(page.getByTestId("vault-stem-toggle-stem_00_reference_pivot"));
    await expect.element(lastToggle).not.toBeDisabled();
    await expect.element(lastToggle).toHaveTextContent("Enabled");

    await expectZeroAxeViolations(screen.container);
  });

  it("covers toggleVaultStemWithPivotPromotion edge cases cleanly", () => {
    const stems = DEFAULT_STUDIO_VIEW_MODEL.vaultStems;
    // Unknown stemId is a no-op
    expect(toggleVaultStemWithPivotPromotion(stems, "missing_stem", false)).toBe(stems);

    // Refuses to mute the last remaining enabled stem
    const singleEnabled: readonly StudioVaultStemItem[] = [
      {
        stemId: "stem_only",
        label: "stem_only",
        isReferencePivot: true,
        enabled: true,
      },
    ];
    expect(toggleVaultStemWithPivotPromotion(singleEnabled, "stem_only", false)).toBe(
      singleEnabled,
    );

    // Re-enabling a stem when no active pivot exists promotes it to Reference Pivot
    const noActivePivot: readonly StudioVaultStemItem[] = [
      {
        stemId: "stem_a",
        label: "stem_a",
        isReferencePivot: false,
        enabled: false,
      },
      {
        stemId: "stem_b",
        label: "stem_b",
        isReferencePivot: false,
        enabled: true,
      },
    ];
    const promoted = toggleVaultStemWithPivotPromotion(noActivePivot, "stem_a", true);
    expect(promoted[0]?.enabled).toBe(true);
    expect(promoted[0]?.isReferencePivot).toBe(true);
    expect(promoted[1]?.isReferencePivot).toBe(false);
  });
});
