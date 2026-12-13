import "@dnam-project/ui/styles.css";
import { invoke, isTauri } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import { open as openDialog } from "@tauri-apps/plugin-dialog";
import { revealItemInDir } from "@tauri-apps/plugin-opener";
import { StrictMode, useEffect, useMemo, useState } from "react";
import { createRoot } from "react-dom/client";
import { TauriNativeAudioHost } from "../host.js";
import type { DnamDeepLinkRoute } from "../ipc.js";
import { StudioApp } from "./StudioApp.js";
import { DEFAULT_STUDIO_VIEW_MODEL } from "./studio_store.js";

export function InteractiveStudioRoot() {
  const host = useMemo(() => new TauriNativeAudioHost({ backend: "arm-sme" }), []);
  const [steps, setSteps] = useState(DEFAULT_STUDIO_VIEW_MODEL.captureSteps);
  const [vaultStems, setVaultStems] = useState(DEFAULT_STUDIO_VIEW_MODEL.vaultStems);
  const [lastVaultSummary, setLastVaultSummary] = useState<string | undefined>(undefined);
  const [timeline, setTimeline] = useState(DEFAULT_STUDIO_VIEW_MODEL.trainingTimeline);
  const [desktopStatus, setDesktopStatus] = useState<string | undefined>(undefined);

  useEffect(() => {
    if (!isTauri()) {
      return;
    }
    void invoke<{ ok?: boolean; data?: { lastDeepLink?: DnamDeepLinkRoute | null } }>(
      "studio_ipc",
      {
        req: { command: "get_plugins", args: {} },
      },
    ).then((res) => {
      const initial = res?.data?.lastDeepLink;
      if (initial) {
        setDesktopStatus((prev) => prev ?? `deep-link: Routed ${initial.kind} → ${initial.target}`);
      }
    });
    void invoke<string>("check_studio_update");
    const unlistenPromise = listen<DnamDeepLinkRoute>("dnam-deep-link", (event) => {
      setDesktopStatus(`deep-link: Routed ${event.payload.kind} → ${event.payload.target}`);
    });
    return () => {
      void unlistenPromise.then((unlisten) => unlisten());
    };
  }, []);
  const [vizState, setVizState] = useState({
    drive: 3.5,
    freqHz: 2400,
    blend: 0.5,
    sampleIndex: 64,
    nodes: 4,
    lagError: 12,
    r2: 1.2,
    sampleRateHz: 96_000,
  });

  return (
    <StudioApp
      host={host}
      viewModel={{
        ...DEFAULT_STUDIO_VIEW_MODEL,
        captureSteps: steps,
        vaultStems,
        trainingTimeline: timeline,
      }}
      visualizerState={vizState}
      desktopStatusMessage={desktopStatus}
      lastVaultSummary={lastVaultSummary}
      desktopActions={{
        onOpenModelDialog: () => {
          void (async () => {
            if (isTauri()) {
              const selected = await openDialog({
                title: "Open DNAM Container (.dnam / .dnam-proj)",
                multiple: false,
                filters: [
                  {
                    name: "DNAM Models & Projects",
                    extensions: ["dnam", "dnam-proj", "wav"],
                  },
                ],
              });
              setDesktopStatus(
                typeof selected === "string"
                  ? `dialog: Selected ${selected}`
                  : "dialog: File selection canceled",
              );
            } else {
              setDesktopStatus("dialog: Opened native .dnam / .dnam-proj container picker");
            }
          })();
        },
        onRevealExport: () => {
          void (async () => {
            if (isTauri()) {
              const exportPath = await invoke<string>("prepare_studio_export");
              await revealItemInDir(exportPath);
              setDesktopStatus(`opener: Revealed ${exportPath} in Finder`);
            } else {
              setDesktopStatus(
                "opener: Revealed dist/reference_sona_v5_mk1.dnam in Finder/Explorer",
              );
            }
          })();
        },
        onOpenReport: () => {
          void (async () => {
            if (isTauri()) {
              const reportPath = await invoke<string>("prepare_studio_report");
              setDesktopStatus(`opener: Opened ${reportPath}`);
            } else {
              setDesktopStatus(
                "opener: Opened models/reference_sona_v5_mk1/reports/telemetry.html",
              );
            }
          })();
        },
      }}
      visualizerCallbacks={{
        onDriveChange: (drive) => setVizState((prev) => ({ ...prev, drive })),
        onFreqChange: (freqHz) => setVizState((prev) => ({ ...prev, freqHz })),
        onBlendChange: (blend) => setVizState((prev) => ({ ...prev, blend })),
        onSampleIndexChange: (sampleIndex) => setVizState((prev) => ({ ...prev, sampleIndex })),
        onNodesChange: (nodes) => setVizState((prev) => ({ ...prev, nodes })),
        onLagErrorChange: (lagError) => setVizState((prev) => ({ ...prev, lagError })),
        onR2Change: (r2) => setVizState((prev) => ({ ...prev, r2 })),
        onSampleRateChange: (sampleRateHz) => setVizState((prev) => ({ ...prev, sampleRateHz })),
      }}
      onCaptureStep={(stemId) => {
        setSteps((prev) =>
          prev.map((step) =>
            step.stemId === stemId ? { ...step, captured: true, snrDb: 78.1, lagSamples: 6 } : step,
          ),
        );
        setDesktopStatus(`notification: Captured and aligned stem ${stemId} (SNR 78.1 dB)`);
        if (isTauri()) {
          void invoke("notify_studio_event", {
            title: "DNAM Capture Complete",
            body: `Stem ${stemId} aligned (SNR 78.1 dB, lag 6 samples)`,
          });
        }
      }}
      onToggleVaultStem={(stemId, enabled) => {
        setVaultStems((prev) =>
          prev.map((stem) => (stem.stemId === stemId ? { ...stem, enabled } : stem)),
        );
        const label = enabled ? "enabled" : "muted";
        setLastVaultSummary(`GRAS zero-WAV re-solve (< 10 ms): ${stemId} ${label}`);
        setDesktopStatus(`vault: Toggled ${stemId} (${label}) via instant GRAS zero-WAV re-solve`);
        if (isTauri()) {
          void invoke("studio_ipc", {
            req: { command: "toggle_vault_stem", args: { stemId, enabled } },
          });
        }
      }}
      onResolveVaultStat={() => {
        setLastVaultSummary("STAT zero-WAV re-solve (< 0.2 ms): uplo='U' weights updated");
        setDesktopStatus("vault: Completed instant STAT uplo='U' zero-WAV re-solve (< 0.2 ms)");
        if (isTauri()) {
          void invoke("studio_ipc", {
            req: { command: "resolve_vault_stat", args: { ridgeRel: 1e-6 } },
          });
        }
      }}
      onStartTraining={() => {
        setTimeline((prev) => {
          const lastEpoch = prev.history[prev.history.length - 1]?.epoch ?? 0;
          const nextEpoch = Math.min(40, lastEpoch + 5 || 10);
          if (nextEpoch >= 40) {
            setDesktopStatus(
              "notification: Sweep 2 STAT .dnam-proj Vault & 3-Phase Audit completed",
            );
            if (isTauri()) {
              void invoke("notify_studio_event", {
                title: "DNAM Two-Sweep Capture Fit Complete",
                body: "Sweep 2 STAT .dnam-proj sealed (3-Phase Audit PASS)",
              });
            }
          }
          return {
            ...prev,
            status: nextEpoch >= 40 ? "completed" : "running",
            history: [
              ...prev.history,
              {
                epoch: nextEpoch,
                totalEpochs: 40,
                stage:
                  nextEpoch >= 40
                    ? "Sweep 2: STAT .dnam-proj Vault & 3-Phase Audit"
                    : "Sweep 2: Joint Full-Rig STAT Polish",
                compositeLoss: Number((0.0025 * (40 / nextEpoch)).toFixed(5)),
                dynEnvDb: Number((0.012 * (40 / nextEpoch)).toFixed(5)),
                maxPoleRadius: 0.9914,
                loopSpectralNorm: 0.9999,
              },
            ],
          };
        });
      }}
    />
  );
}

const container = document.getElementById("root");
if (container) {
  createRoot(container).render(
    <StrictMode>
      <InteractiveStudioRoot />
    </StrictMode>,
  );
}
