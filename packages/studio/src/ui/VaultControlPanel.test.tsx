import { DnamAudioHostProvider } from "@dnam-project/ui/host/context";
import { describe, expect, it, vi } from "vitest";
import { page, userEvent } from "vitest/browser";
import { render } from "vitest-browser-react";
import { expectZeroAxeViolations } from "../../tests/setup.js";
import { TauriNativeAudioHost } from "../host.js";
import { DEFAULT_STUDIO_VIEW_MODEL } from "./studio_store.js";
import { VaultControlPanel } from "./VaultControlPanel.js";

describe("VaultControlPanel STAT/GRAS Capture Vault UI", () => {
  it("renders StarCenter pinned stem, toggles GRAS stem, resolves STAT, and passes axe audit", async () => {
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

    const starToggle = page.getByTestId("vault-stem-toggle-stem_00_star_center");
    await expect.element(starToggle).toBeDisabled();

    await userEvent.click(page.getByTestId("vault-stem-toggle-stem_axis_drive_max"));
    expect(onToggle).toHaveBeenCalledWith("stem_axis_drive_max", false);

    await userEvent.click(page.getByTestId("studio-resolve-stat-btn"));
    expect(onResolve).toHaveBeenCalledTimes(1);

    await expectZeroAxeViolations(screen.container);
  });
});
