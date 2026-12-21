import type { TrainerProgressFrame } from "@dnam-project/ui/host/trainer-progress";
import type { DnamPluginRackModel } from "@dnam-project/ui/rack/models";
import type { CapturePlanStepView, TrainingTimelineView } from "@dnam-project/ui/workflows/models";

export interface StudioVaultStemItem {
  readonly stemId: string;
  readonly label: string;
  readonly isReferencePivot: boolean;
  readonly enabled: boolean;
}

/**
 * Toggles `stemId` in the Capture Vault stem list and promotes the first remaining enabled stem
 * to `isReferencePivot` whenever the active Reference Pivot is muted (`>= 2` enabled stems).
 * Refuses to mute the last remaining enabled stem.
 */
export function toggleVaultStemWithPivotPromotion(
  stems: readonly StudioVaultStemItem[],
  stemId: string,
  enabled: boolean,
): readonly StudioVaultStemItem[] {
  const targetIndex = stems.findIndex((stem) => stem.stemId === stemId);
  if (targetIndex < 0) {
    return stems;
  }
  const target = stems[targetIndex];
  if (!target) {
    return stems;
  }
  const enabledCount = stems.filter((stem) => stem.enabled).length;
  if (!enabled && target.enabled && enabledCount <= 1) {
    return stems;
  }

  const updated = stems.map((stem, idx) =>
    idx === targetIndex ? { ...stem, enabled } : { ...stem },
  );
  const wasActivePivot = target.isReferencePivot && target.enabled;
  if (wasActivePivot && !enabled) {
    const promotedIndex = updated.findIndex((stem) => stem.enabled);
    return updated.map((stem, idx) => ({
      ...stem,
      isReferencePivot: idx === promotedIndex,
    }));
  }
  if (enabled) {
    const hasOtherActivePivot = updated.some(
      (stem, idx) => idx !== targetIndex && stem.enabled && stem.isReferencePivot,
    );
    if (target.isReferencePivot || !hasOtherActivePivot) {
      return updated.map((stem, idx) => ({
        ...stem,
        isReferencePivot: idx === targetIndex,
      }));
    }
  }
  return updated;
}

export interface StudioWorkspaceViewModel {
  readonly workspaceName: string;
  readonly rackModel: DnamPluginRackModel;
  readonly captureSteps: readonly CapturePlanStepView[];
  readonly vaultStems: readonly StudioVaultStemItem[];
  readonly trainingTimeline: TrainingTimelineView;
  readonly trainerProgress?: TrainerProgressFrame | undefined;
}

export const DEFAULT_STUDIO_VIEW_MODEL: StudioWorkspaceViewModel = {
  workspaceName: "DNAM Desktop Studio Workspace",
  rackModel: {
    modelId: "Sona_v5_Master_MK1",
    title: "SONA v5.0 Reference Master MK1",
    subtitle: "SONA v5.0 PolyADAA1 + ParaLRU + Op-T Transport",
    parameters: [
      {
        id: "drive",
        label: "Input Drive",
        min: 0,
        max: 10,
        defaultValue: 6.2,
        observedMin: 1.0,
        observedMax: 9.0,
        unit: "dB",
        domain: "core1",
      },
      {
        id: "presence",
        label: "Presence",
        min: 0,
        max: 10,
        defaultValue: 5.5,
        domain: "core1",
      },
      {
        id: "space",
        label: "Op-T Space",
        min: 0,
        max: 10,
        defaultValue: 4.0,
        domain: "core2",
      },
      {
        id: "mod_depth",
        label: "LFO Mod",
        min: 0,
        max: 10,
        defaultValue: 3.0,
        domain: "control",
      },
    ],
    switches: [
      {
        id: "voice",
        label: "Amp Voicing",
        defaultIndex: 1,
        options: [
          { index: 0, label: "Clean", observed: true },
          { index: 1, label: "Crunch", observed: true },
          { index: 2, label: "Ultra", observed: false },
        ],
      },
    ],
  },
  captureSteps: [
    {
      stemId: "stem_00_reference_pivot",
      tier: "reference_pivot",
      prompt: "Set Input Drive=5.0, Presence=5.0, Op-T Space=4.0, Amp Voicing=Crunch",
      rangeCoordinates: { drive: 0.5, presence: 0.5, space: 0.4, mod_depth: 0.3 },
      switchIndices: { voice: 1 },
      captured: true,
      snrDb: 76.4,
      lagSamples: 6,
    },
    {
      stemId: "stem_axis_drive_max",
      tier: "star_axis",
      prompt: "Set Input Drive=9.0, Presence=5.0, Op-T Space=4.0, Amp Voicing=Crunch",
      rangeCoordinates: { drive: 0.9, presence: 0.5, space: 0.4, mod_depth: 0.3 },
      switchIndices: { voice: 1 },
      captured: false,
    },
  ],
  vaultStems: [
    {
      stemId: "stem_00_reference_pivot",
      label: "stem_00_reference_pivot (Drive=5.0, Crunch)",
      isReferencePivot: true,
      enabled: true,
    },
    {
      stemId: "stem_axis_drive_max",
      label: "stem_axis_drive_max (Drive=9.0, Crunch)",
      isReferencePivot: false,
      enabled: true,
    },
    {
      stemId: "stem_axis_presence_bright",
      label: "stem_axis_presence_bright (Presence=8.5, Crunch)",
      isReferencePivot: false,
      enabled: true,
    },
  ],
  trainingTimeline: {
    modelId: "Sona_v5_Master_MK1",
    status: "completed",
    backendDevice: "Rust Host SIMD (f64 STAT / AFARS GRAS .dnam-proj v5.0)",
    clampedParameterCount: 2,
    history: [
      {
        epoch: 40,
        totalEpochs: 40,
        stage: "Sweep 2: STAT / AFARS GRAS .dnam-proj v5.0 Vault & 3-Phase Audit",
        compositeLoss: 0.00294,
        dynEnvDb: 0.0142,
        maxPoleRadius: 0.9912,
        loopSpectralNorm: 0.9999,
      },
    ],
  },
};
